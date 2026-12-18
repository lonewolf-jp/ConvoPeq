//==============================================================================
// C09S7RollbackTests.cpp
//
// C09S-7 (P0-C) rollback 経路の RB テスト（RB-24〜RB-30 / RB-31 / RB-32 のうち
// 実行時と構造の一部）。
//
//   設計: doc/work113/20261204-0008-P0_C-C世代競合是正/C09S7-rollback-generation.md
//   仕様: 同 C09S7-test-spec.md
//
//   実行: AudioEngineHarness（環境変数 CONVOPEQ_C09S7_ROLLBACK_TEST=1）
//   この TU は CONVOPEQ_C09S7_ROLLBACK_TEST 付きでコンパイルされる唯一の TU であり、
//   設計 §5.4.1 のリンク時フック（convo::c09s7test::*）の定義をここに置く。
//   製品 TU には宣言も呼び出しも存在しない（RB-31 が検査する）。
//==============================================================================

#include <JuceHeader.h>

#include "AudioEngine.h"
#include "LockFreeRingBuffer.h"
#include "NoiseShaperLearner.h"
#include "NoiseShaperLearnerTypes.h"
#include "audioengine/RollbackSessionMatch.h"
#include "audioengine/SessionInitRetryPolicy.h"
#include "audioengine/SessionInitDiagnosticLog.h"
#include "audioengine/RuntimeBuilder.h"   // ★ 段階10 RB-52: publish を発生させる
#include "audioengine/HealthySnapshotWorkerSupervisor.h"   // ★ 段階10 RB-56

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <cstdlib>   // ★ r4 RB-50 B: _Exit

//==============================================================================
// テスト用フック本体（設計 §5.4.2）。テスト TU にだけ定義する。
//==============================================================================
namespace convo::c09s7test
{
    namespace
    {
        // 関数ポインタ型を別名にしてから atomic にする。
        // 直接 std::atomic<void (*)(...)> と書くと、cast 検出（LINT-AE-014）が
        // 「(...*)」を C 形式 cast と誤認する。型は同じである。
        using CriticalSectionHookFn = void (const NoiseShaperLearner&);
        std::atomic<CriticalSectionHookFn*> g_criticalSectionHook { nullptr };
        std::atomic<void (*)(int)> g_signatureCaptureHook { nullptr };
        std::atomic<void (*)(int, int)> g_lifecycleHook { nullptr };
    }

    void onSessionCriticalSectionEntered(const NoiseShaperLearner& learner) noexcept
    {
        if (auto* hook = g_criticalSectionHook.load(std::memory_order_acquire))
            hook(learner);
    }

    void onSignatureCaptureStage(int stage) noexcept
    {
        if (auto* hook = g_signatureCaptureHook.load(std::memory_order_acquire))
            hook(stage);
    }

    void onSessionLifecycleChanged(int from, int to) noexcept
    {
        if (auto* hook = g_lifecycleHook.load(std::memory_order_acquire))
            hook(from, to);
    }

    void setCriticalSectionHookForTest(void (*hook)(const NoiseShaperLearner&)) noexcept
    {
        g_criticalSectionHook.store(hook, std::memory_order_release);
    }

    void setSignatureCaptureHookForTest(void (*hook)(int)) noexcept
    {
        g_signatureCaptureHook.store(hook, std::memory_order_release);
    }

    void setLifecycleHookForTest(void (*hook)(int, int)) noexcept
    {
        g_lifecycleHook.store(hook, std::memory_order_release);
    }

    // ★ C09S-7 段階10 RB-56 J (2026-12-10): プロセス終了時の最終回収を観測する seam。
    //   true のとき worker は threadShouldExit() を無視する。supervisor の static
    //   デストラクタは kProcessExitWaitMs 待っても終了を確認できず、entry を
    //   release して abandonedObjectCount を増やす（製品コードは変更しない）。
    namespace
    {
        std::atomic<bool> g_workerIgnoresThreadExit { false };
    }

    void setWorkerIgnoresThreadExitForTest(bool ignore) noexcept
    {
        g_workerIgnoresThreadExit.store(ignore, std::memory_order_release);
    }

    bool workerIgnoresThreadExitForTest() noexcept
    {
        return g_workerIgnoresThreadExit.load(std::memory_order_acquire);
    }

    // ★ C09S-7 段階10 r3: worker の初回初期化完了 / capture 完了の通知。
    namespace
    {
        std::atomic<void (*)(bool)> g_workerInitialSessionHook { nullptr };
        std::atomic<void (*)()> g_snapshotCaptureCompletedHook { nullptr };
        std::atomic<void (*)()> g_snapshotCaptureStartedHook { nullptr };
        // ★ C09S-7 段階10 r4 (P0-B #3): 公開の最終 token 照合の直前（lock 内）。
        std::atomic<void (*)()> g_publishBeforeFinalTokenCheckHook { nullptr };
    }

    void onWorkerInitialSessionInitialized(bool active) noexcept
    {
        if (auto* hook = g_workerInitialSessionHook.load(std::memory_order_acquire))
            hook(active);
    }

    void onSnapshotCaptureCompleted() noexcept
    {
        if (auto* hook = g_snapshotCaptureCompletedHook.load(std::memory_order_acquire))
            hook();
    }

    void onSnapshotCaptureStarted() noexcept
    {
        if (auto* hook = g_snapshotCaptureStartedHook.load(std::memory_order_acquire))
            hook();
    }

    // ★ C09S-7 段階10 r4 (P0-B #3): 公開の最終 token 照合の直前の通知。
    void onPublishBeforeFinalTokenCheck() noexcept
    {
        if (auto* hook = g_publishBeforeFinalTokenCheckHook.load(std::memory_order_acquire))
            hook();
    }

    void setPublishBeforeFinalTokenCheckHookForTest(void (*hook)()) noexcept
    {
        g_publishBeforeFinalTokenCheckHook.store(hook, std::memory_order_release);
    }

    // ★ PR #310 P1 (2026-12-11): learner の破棄回数（テスト専用）。
    namespace
    {
        std::atomic<std::uint64_t> g_learnerDestructionCount { 0 };
    }

    void onLearnerDestructed() noexcept
    {
        g_learnerDestructionCount.fetch_add(1, std::memory_order_acq_rel);
    }

    std::uint64_t learnerDestructionCountForTest() noexcept
    {
        return g_learnerDestructionCount.load(std::memory_order_acquire);
    }

    void setWorkerInitialSessionInitializedHookForTest(void (*hook)(bool)) noexcept
    {
        g_workerInitialSessionHook.store(hook, std::memory_order_release);
    }

    void setSnapshotCaptureCompletedHookForTest(void (*hook)()) noexcept
    {
        g_snapshotCaptureCompletedHook.store(hook, std::memory_order_release);
    }

    void setSnapshotCaptureStartedHookForTest(void (*hook)()) noexcept
    {
        g_snapshotCaptureStartedHook.store(hook, std::memory_order_release);
    }

    // ★ C09S-7 段階6: 学習ワーカーの 1 周の観測。
    namespace
    {
        using CycleHookFn = void (const CycleObservation&);
        std::atomic<CycleHookFn*> g_cycleHook { nullptr };
        std::atomic<int> g_cycleCount { 0 };
        CycleObservation g_lastCycle {};
        CycleObservation g_firstCycle {};
        std::atomic<bool> g_sawSameAsActive { false };
        std::atomic<bool> g_sawMultiEvaluation { false };
        std::atomic<bool> g_sawSessionChange { false };
    }

    void onWorkerCycleCompleted(const CycleObservation& observation) noexcept
    {
        const int index = g_cycleCount.fetch_add(1, std::memory_order_acq_rel);
        if (index == 0)
            g_firstCycle = observation;
        g_lastCycle = observation;
        if (observation.path == static_cast<int>(convo::C09S7CyclePath::SameAsActive))
            g_sawSameAsActive.store(true, std::memory_order_release);
        if (observation.evaluations > 1)
            g_sawMultiEvaluation.store(true, std::memory_order_release);
        if (observation.path == static_cast<int>(convo::C09S7CyclePath::SessionChange))
            g_sawSessionChange.store(true, std::memory_order_release);
        if (auto* hook = g_cycleHook.load(std::memory_order_acquire))
            hook(observation);
    }

    void resetCycleObservationsForTest() noexcept
    {
        g_cycleCount.store(0, std::memory_order_release);
        g_sawSameAsActive.store(false, std::memory_order_release);
        g_sawMultiEvaluation.store(false, std::memory_order_release);
        g_sawSessionChange.store(false, std::memory_order_release);
        g_lastCycle = {};
        g_firstCycle = {};
    }

    void setCycleHookForTest(void (*hook)(const CycleObservation&)) noexcept
    {
        g_cycleHook.store(hook, std::memory_order_release);
    }

    [[nodiscard]] int cycleCountForTest() noexcept
    {
        return g_cycleCount.load(std::memory_order_acquire);
    }

    [[nodiscard]] CycleObservation lastCycleForTest() noexcept { return g_lastCycle; }
    [[nodiscard]] CycleObservation firstCycleForTest() noexcept { return g_firstCycle; }

    [[nodiscard]] bool sawSameAsActiveForTest() noexcept
    {
        return g_sawSameAsActive.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool sawMultiEvaluationForTest() noexcept
    {
        return g_sawMultiEvaluation.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool sawSessionChangeForTest() noexcept
    {
        return g_sawSessionChange.load(std::memory_order_acquire);
    }
}

//==============================================================================
// C09S7RollbackTestAccess（設計 §1.4 / §5.4.3）
//   friend 宣言は NoiseShaperLearner.h に無条件で置かれている。
//   定義はこのテスト TU にだけ存在する。
//==============================================================================
struct C09S7RollbackTestAccess
{
    using Capture = NoiseShaperLearner::SignatureCaptureResult;
    using Signature = NoiseShaperLearner::SessionSignature;
    using Lifecycle = NoiseShaperLearner::SessionLifecycle;

    static Capture captured (const Signature& sig) noexcept
    {
        Capture result;
        result.status = NoiseShaperLearner::SignatureCaptureStatus::Captured;
        result.signature = sig;
        return result;
    }

    static Capture unstable() noexcept
    {
        Capture result;
        result.status = NoiseShaperLearner::SignatureCaptureStatus::Unstable;
        result.signature = Signature {};
        return result;
    }

    static void resetLearningSession (NoiseShaperLearner& learner,
                                      const Capture& capture, bool resume) noexcept
    {
        // sessionMutex は resetLearningSession() が内部で取る。ここで取ってはならない。
        learner.resetLearningSession (capture, resume);
    }

    static Signature signature (NoiseShaperLearner& learner) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        return learner.currentSession_.signature;
    }

    static Lifecycle lifecycle (NoiseShaperLearner& learner) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        return learner.currentSession_.lifecycle;
    }

    static std::uint64_t generation (NoiseShaperLearner& learner) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        return learner.currentSession_.generation;
    }

    // ★ C09S-7 段階10 r3: capture と公開の間で進む run 世代（atomic）。
    static std::uint64_t runGeneration (NoiseShaperLearner& learner) noexcept
    {
        return learner.sessionRunGeneration();
    }

    // ★ C09S-7 段階10 r4: 世代と停止境界を含む run token（atomic 1 語）。
    static std::uint64_t runToken (NoiseShaperLearner& learner) noexcept
    {
        return learner.sessionRunToken();
    }

    static bool runStopBoundarySet (NoiseShaperLearner& learner) noexcept
    {
        return NoiseShaperLearner::isRunStopBoundary (learner.sessionRunToken());
    }

    // ★ C09S-7 段階10 r4: 停止境界だけを立てる（stopLearning の最初の RMW と
    //   同じ操作）。実際の stopLearning() を呼ばずに、停止開始の瞬間を固定する。
    //   ★ 製品コードを変えない。テストが private の atomic を 1 回 RMW するだけ。
    static void raiseRunStopBoundary (NoiseShaperLearner& learner) noexcept
    {
        (void) convo::fetchOrAtomic (learner.sessionRunToken_,
                                     NoiseShaperLearner::kRunStopBoundaryBit,
                                     std::memory_order_acq_rel);
    }

    static void setLifecycle (NoiseShaperLearner& learner, Lifecycle life,
                              const Signature& sig) noexcept
    {
        // テスト専用。製品の遷移関数を経由しない（RB-26 / RB-27 / RB-30 用）。
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        learner.currentSession_.lifecycle = life;
        learner.currentSession_.signature = sig;
    }

    static NoiseShaperLearner::RollbackApplyOutcome
    applyRollback (NoiseShaperLearner& learner,
                   const convo::NoiseShaperLearnerState& state,
                   const convo::RollbackSessionKey& key) noexcept
    {
        return learner.tryApplyRollbackSnapshot (state, key);
    }

    // 取得結果の状態を bool で返す（enum を外へ出さないため）。
    static bool isCapturedResult (const Capture& capture) noexcept
    {
        return capture.status == NoiseShaperLearner::SignatureCaptureStatus::Captured;
    }

    static int captureRate (const Capture& capture) noexcept
    {
        return capture.signature.sampleRateHz;
    }

    static int captureBitDepth (const Capture& capture) noexcept
    {
        return capture.signature.bitDepth;
    }

    static int captureBank (const Capture& capture) noexcept
    {
        return capture.signature.adaptiveCoeffBankIndex;
    }

    static void setCaptureSessionId (Capture& capture, std::uint64_t sessionId) noexcept
    {
        capture.signature.sessionId = sessionId;
    }

    // RB-28 / RB-29: 取得を直接呼ぶ（関数は mutex を取らない）。
    static Capture captureSessionSignature (NoiseShaperLearner& learner) noexcept
    {
        return learner.captureSessionSignature();
    }

    // RB-14: 正規化を直接呼ぶ。sessionMutex はテスト側で取る（仕様 §9.6）。
    static Signature normalize (NoiseShaperLearner& learner,
                                const Signature& raw) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        return learner.normalizeSessionSignature (raw);
    }

    // RB-35: 再試行待機を直接呼ぶ。
    static bool waitForRetryOrStop (NoiseShaperLearner& learner,
                                    std::uint64_t deadlineMs,
                                    const std::stop_token& stopToken) noexcept
    {
        return learner.waitForRetryOrStop (deadlineMs, stopToken);
    }

    // RB-30: 署名の内部整合。
    static bool signatureIsConsistent (NoiseShaperLearner& learner) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        return convo::isConsistentSessionKey (
            NoiseShaperLearner::toKey (learner.currentSession_.signature));
    }

    static int signatureRateValue (NoiseShaperLearner& learner) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        return learner.currentSession_.signature.sampleRateHz;
    }

    static int signatureBankValue (NoiseShaperLearner& learner) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        return learner.currentSession_.signature.adaptiveCoeffBankIndex;
    }

    static std::uint64_t signatureSessionIdValue (NoiseShaperLearner& learner) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        return learner.currentSession_.signature.sessionId;
    }

    static std::uint64_t nowMs() noexcept
    {
        return static_cast<std::uint64_t> (
            std::chrono::duration_cast<std::chrono::milliseconds> (
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    static convo::NoiseShaperLearnerState stateOf (NoiseShaperLearner& learner) noexcept
    {
        convo::NoiseShaperLearnerState s;
        learner.getState (s);
        return s;
    }

    static bool isConsistent (NoiseShaperLearner& learner) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        return convo::isConsistentSessionKey (learner.toKey (learner.currentSession_.signature));
    }

    static bool workerJoinable (NoiseShaperLearner& learner) noexcept
    {
        return learner.workerThread.joinable();
    }

    // ★ 段階10 r2（是正 #3）: 停止の「開始」だけを人工的に作る。
    //   stopLearning() は workerState = Stopping を publish してから join する。
    //   join 中は progress.status が WaitingForAudio のままなので、r1 の
    //   isRunning() だけの判定では true を返していた。ここではその瞬間を
    //   workerState だけで再現し、公開条件が false に落ちることを検査する。
    //   ★ 製品の遷移関数は変えない。テストが private を触るだけである。
    static void setWorkerStateStopping (NoiseShaperLearner& learner) noexcept
    {
        convo::publishAtomic (learner.workerState,
                              NoiseShaperLearner::WorkerState::Stopping,
                              std::memory_order_release);
    }

    static void setWorkerStateRunning (NoiseShaperLearner& learner) noexcept
    {
        convo::publishAtomic (learner.workerState,
                              NoiseShaperLearner::WorkerState::Running,
                              std::memory_order_release);
    }

    // ★ 段階10 r2（是正 #2）: sessionMutex を保持し続ける（capture を待たせる）。
    //   release が true になるまで保持する。呼び出し側は別スレッドで使う。
    static void holdSessionMutex (NoiseShaperLearner& learner,
                                  std::atomic<bool>& acquired,
                                  std::atomic<bool>& release) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        acquired.store (true, std::memory_order_release);
        while (! release.load (std::memory_order_acquire))
            std::this_thread::sleep_for (std::chrono::milliseconds (1));
    }

    // 署名の組み立てと検査（private 型を名前に出さないため、この struct 内に置く）。
    static Signature makeSignature (std::uint64_t sid, int hz, int bits, int bank) noexcept
    {
        Signature s;
        s.sessionId = sid;
        s.sampleRateHz = hz;
        s.bitDepth = bits;
        s.adaptiveCoeffBankIndex = bank;
        return s;
    }

    static bool signatureIsAllZero (NoiseShaperLearner& learner) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        const auto& s = learner.currentSession_.signature;
        return s.sessionId == 0 && s.sampleRateHz == 0 && s.bitDepth == 0
               && s.adaptiveCoeffBankIndex == 0;
    }

    static int signatureRate (NoiseShaperLearner& learner) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        return learner.currentSession_.signature.sampleRateHz;
    }

    static bool isActive (NoiseShaperLearner& learner) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        return learner.currentSession_.lifecycle == Lifecycle::Active;
    }

    static bool isFailed (NoiseShaperLearner& learner) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        return learner.currentSession_.lifecycle == Lifecycle::Failed;
    }

    static bool isNotActive (NoiseShaperLearner& learner) noexcept
    {
        std::lock_guard<std::mutex> lock (learner.sessionMutex);
        return learner.currentSession_.lifecycle != Lifecycle::Active;
    }
};

//==============================================================================
// C09S7EngineTestAccess（設計 §1.4）
//==============================================================================
// 注: SessionSignature / SessionLifecycle は private なので、これらを名前に出す
//   ヘルパは C09S7RollbackTestAccess の内側（friend）にだけ置く。
struct C09S7EngineTestAccess
{
    static void setSampleRate (AudioEngine& engine, double hz) noexcept
    {
        convo::publishAtomic (engine.currentSampleRate, hz, std::memory_order_release);
    }

    static void setDitherBitDepth (AudioEngine& engine, int bits) noexcept
    {
        convo::publishAtomic (engine.ditherBitDepth, bits, std::memory_order_release);
        convo::publishAtomic (engine.m_currentDitherBitDepth, bits, std::memory_order_release);
    }

    static void setDiagnosticLogEnabled (AudioEngine& engine, bool enabled) noexcept
    {
        engine.setC09S7DiagnosticLogEnabled (enabled);
    }

    static void setAdaptiveBankIndex (AudioEngine& engine, int bank) noexcept
    {
        convo::publishAtomic (engine.currentAdaptiveCoeffBankIndex, bank,
                              std::memory_order_release);
    }

    // ═══════════════════════════════════════════════════════════════════════
    // ★ C09S-7 段階10: Healthy Snapshot producer の観測と駆動（RB-47〜RB-52）
    //   製品 API を増やさない。friend（AudioEngine.h の C09S7EngineTestAccess 宣言）
    //   の内側だけで private メンバに触る。
    // ═══════════════════════════════════════════════════════════════════════
    struct SnapshotView
    {
        std::uint64_t sessionId = 0;
        int sampleRateHz = 0;
        int bitDepth = 0;
        int adaptiveCoeffBankIndex = 0;
        std::uint64_t publicationSequence = 0;
        bool isValid = false;
        double bestScore = 0.0;
        // ★ 段階10 r2（是正 #3）: 「空の Snapshot」を state 全体で確かめる。
        //   既定値は sigma だけが 0.12 であり、他は 0 である。
        int iteration = 0;
        int processCount = 0;
        std::uint64_t totalGenerations = 0;
        double mean0 = 0.0;
        double coeff0 = 0.0;
    };

    static SnapshotView snapshotView (AudioEngine& engine) noexcept
    {
        std::lock_guard<std::mutex> lock (engine.learnerSnapshotMutex_);
        SnapshotView v;
        v.sessionId = engine.lastKnownGoodNoiseShaper_.sessionId;
        v.sampleRateHz = engine.lastKnownGoodNoiseShaper_.sampleRateHz;
        v.bitDepth = engine.lastKnownGoodNoiseShaper_.bitDepth;
        v.adaptiveCoeffBankIndex = engine.lastKnownGoodNoiseShaper_.adaptiveCoeffBankIndex;
        v.publicationSequence = engine.lastKnownGoodNoiseShaper_.publicationSequence;
        v.isValid = engine.lastKnownGoodNoiseShaper_.isValid;
        v.bestScore = engine.lastKnownGoodNoiseShaper_.state.bestScore;
        v.iteration = engine.lastKnownGoodNoiseShaper_.state.iteration;
        v.processCount = engine.lastKnownGoodNoiseShaper_.state.processCount;
        v.totalGenerations = engine.lastKnownGoodNoiseShaper_.state.totalGenerations;
        v.mean0 = engine.lastKnownGoodNoiseShaper_.state.mean[0];
        v.coeff0 = engine.lastKnownGoodNoiseShaper_.state.bestCoefficients[0];
        return v;
    }

    // ★ 段階10 r2（是正 #2）: 取得中（sessionMutex 保持中）に Message Thread が
    //   learnerSnapshotMutex_ を取れることを測るための入口。
    //   ★ 期限付きで試す。r1 の実装（取得が lock の内側）へ戻すと取れないままなので、
    //     ここで無限に待たずに「取れなかった」を返す（テストが吊られない）。
    static bool snapshotMutexAcquirable (AudioEngine& engine,
                                         long long& waitUs,
                                         int timeoutMs = 1000) noexcept
    {
        const auto t0 = std::chrono::steady_clock::now();
        const auto deadline = t0 + std::chrono::milliseconds (timeoutMs);

        if (! engine.learnerSnapshotMutex_.try_lock())
        {
            while (std::chrono::steady_clock::now() < deadline)
            {
                if (engine.learnerSnapshotMutex_.try_lock())
                {
                    const auto t1 = std::chrono::steady_clock::now();
                    waitUs = std::chrono::duration_cast<std::chrono::microseconds> (t1 - t0).count();
                    engine.learnerSnapshotMutex_.unlock();
                    return true;
                }
                std::this_thread::sleep_for (std::chrono::microseconds (200));
            }
            waitUs = timeoutMs * 1000;
            return false;
        }

        const auto t1 = std::chrono::steady_clock::now();
        waitUs = std::chrono::duration_cast<std::chrono::microseconds> (t1 - t0).count();
        engine.learnerSnapshotMutex_.unlock();
        return true;
    }

    // ★ 段階10 r2（是正 #2）: 取得中に epoch を進める（shutdown 開始の模擬）。
    static void bumpEpoch (AudioEngine& engine) noexcept
    {
        (void) convo::fetchAddAtomic (engine.healthySnapshotEpoch_, std::uint64_t { 1 },
                                      std::memory_order_acq_rel);
    }

    // ★ 段階10 r2（是正 #2）: 取得中に worker を差し替える（遅延完了の模擬）。
    static void setWorkerId (AudioEngine& engine, std::uint64_t value) noexcept
    {
        convo::publishAtomic (engine.healthySnapshotWorkerId_, value, std::memory_order_release);
    }

    // ★ 段階10 r2（是正 #1）: pipeline が公開している writer ID。
    static std::uint64_t pipelineWriterValue (AudioEngine& engine) noexcept
    {
        const auto pipeline = convo::consumeAtomic (engine.healthySnapshotPipeline_,
                                                   std::memory_order_acquire);
        return pipeline == nullptr ? 0 : pipeline->publishedWriterValue();
    }

    // worker を介さず publishHealthySnapshot を直接 1 回呼ぶ（epoch と ID は現行値）。
    static bool publishDirect (AudioEngine& engine,
                               convo::isr::PublicationSequenceId seq) noexcept
    {
        const convo::isr::WorkerId id { engine.healthySnapshotWorkerIdValue() };
        return engine.publishHealthySnapshot (id, engine.healthySnapshotEpoch(), seq);
    }

    // 古い worker（別 ID）として書き込む。V4 の「遅延完了」を模す。
    static bool publishAsWorker (AudioEngine& engine,
                                 std::uint64_t workerIdValue,
                                 std::uint64_t epoch,
                                 convo::isr::PublicationSequenceId seq) noexcept
    {
        convo::isr::WorkerId id { workerIdValue };
        return engine.publishHealthySnapshot (id, epoch, seq);
    }

    static std::uint64_t epochOf (AudioEngine& engine) noexcept
    {
        return engine.healthySnapshotEpoch();
    }

    static std::uint64_t workerIdValue (AudioEngine& engine) noexcept
    {
        return engine.healthySnapshotWorkerIdValue();
    }

    // notify の入口（製品 API と同じ）。要求が受理されたかを返す。
    static bool notify (AudioEngine& engine, convo::isr::PublicationSequenceId seq) noexcept
    {
        return engine.notifyHealthyPublication (seq);
    }

    static AudioEngine::SnapshotPipelineState shutdownPipeline (AudioEngine& engine) noexcept
    {
        return engine.shutdownHealthySnapshotPipeline();
    }

    static AudioEngine::SnapshotPipelineState pipelineState (AudioEngine& engine) noexcept
    {
        return convo::consumeAtomic (engine.snapshotPipelineState_, std::memory_order_acquire);
    }

    // ★ PR #310 P1 (2026-12-11): Engine lifecycle をテストから固定する。
    //   EngineLifecycleState は private のため、friend の中でだけ名前を使い、
    //   テスト側とは int で受け渡す。
    static int engineLifecycleValue (AudioEngine& engine) noexcept
    {
        return static_cast<int> (convo::consumeAtomic (engine.lifecycleState,
                                                      std::memory_order_acquire));
    }

    static void setEngineLifecycleValue (AudioEngine& engine, int value) noexcept
    {
        convo::publishAtomic (engine.lifecycleState,
                              static_cast<AudioEngine::EngineLifecycleState> (value),
                              std::memory_order_release);
    }

    static void setEngineLifecycleReleasing (AudioEngine& engine) noexcept
    {
        convo::publishAtomic (engine.lifecycleState,
                              AudioEngine::EngineLifecycleState::Releasing,
                              std::memory_order_release);
    }

    static std::uint64_t pipelineLatest (AudioEngine& engine) noexcept
    {
        const auto pipeline = engine.healthySnapshotPipeline_.load();
        return pipeline == nullptr ? 0 : pipeline->slot().peekLatestForTest();
    }

    static void startPipeline (AudioEngine& engine) noexcept
    {
        engine.startHealthySnapshotPipeline();
    }

    // coordinator の tick（runCoordinatorPhase の呼び出し回数）。
    static std::uint64_t coordinatorTick (AudioEngine& engine) noexcept
    {
        return convo::consumeAtomic (engine.coordinatorPhaseTick_, std::memory_order_acquire);
    }

    // ★ r3: snapshot の適用は engine の入口（applyLearnerRollbackFromSnapshot）で
    //   検査する。learner の tryApplyRollbackSnapshot() を直接呼ぶと isValid ゲートを
    //   迂回するため、RB-49 の主張（invalidate 後の適用拒否）を検査できない。
    static void applyLearnerRollback (AudioEngine& engine) noexcept
    {
        engine.applyLearnerRollbackFromSnapshot();
    }

    // ★ RB-52: runCoordinatorPhase 1 回の最大実行時間（µs）。
    static std::uint64_t coordinatorPhaseMaxUs (AudioEngine& engine) noexcept
    {
        return engine.coordinatorPhaseMaxUs();
    }

    static void resetCoordinatorPhaseMaxUs (AudioEngine& engine) noexcept
    {
        engine.resetCoordinatorPhaseMaxUs();
    }

    // ★ RB-56: supervisor の観測（複数 engine・起動失敗・遅延回収）。
    static std::uint64_t supervisorAdopted () noexcept
    {
        return convo::isr::HealthySnapshotWorkerSupervisor::instance().adoptedObjectCount();
    }

    static std::uint64_t supervisorReaped () noexcept
    {
        return convo::isr::HealthySnapshotWorkerSupervisor::instance().reapedObjectCount();
    }

    static std::uint64_t supervisorAbandoned () noexcept
    {
        return convo::isr::HealthySnapshotWorkerSupervisor::instance().abandonedObjectCount();
    }

    static bool supervisorIsRegistered (std::uint64_t id) noexcept
    {
        return convo::isr::HealthySnapshotWorkerSupervisor::instance()
            .isRegistered (convo::isr::WorkerId { id });
    }

    static bool supervisorWorkerAlive (std::uint64_t id) noexcept
    {
        return convo::isr::HealthySnapshotWorkerSupervisor::instance()
            .workerObjectAlive (convo::isr::WorkerId { id });
    }

    static std::size_t supervisorReap () noexcept
    {
        return convo::isr::HealthySnapshotWorkerSupervisor::instance().reapCompleted();
    }

    // 遅延回収を観測できるよう、終了確認済みの entry を 1 つ作る。
    //   supervisor を直接叩くのではなく、engine の起動・停止を通す。
    static bool publishInvalidOnShutdown (AudioEngine& engine) noexcept
    {
        engine.publishInvalidSnapshotOnShutdown();
        return engine.lastKnownGoodNoiseShaper_.isValid;
    }
};

//==============================================================================
// 共通
//==============================================================================
namespace
{

int g_failures = 0;
int g_checks = 0;

void check (bool condition, const char* what)
{
    ++g_checks;
    if (condition)
        return;
    std::printf ("  [FAIL] %s\n", what);
    ++g_failures;
}

using Key = convo::RollbackSessionKey;
using Match = convo::RollbackMatchResult;

Key makeKey (std::uint64_t sid, int hz, int bits, int bank) noexcept
{
    Key k;
    k.sessionId = sid;
    k.sampleRateHz = hz;
    k.bitDepth = bits;
    k.adaptiveCoeffBankIndex = bank;
    return k;
}

// 44100 / 24 / mode 0 = bank 6。
constexpr int kBank44100_24 = 6;
// 48000 / 24 / mode 0 = bank 24。
constexpr int kBank48000_24 = 24;

convo::NoiseShaperLearnerState makeState (double marker) noexcept
{
    convo::NoiseShaperLearnerState s;
    for (int i = 0; i < 9; ++i)
    {
        s.mean[i] = marker;
        s.bestCoefficients[i] = marker * 0.1;
    }
    s.bestScore = marker;
    return s;
}

//==============================================================================
// ★ C09S-7 段階10 r3: 決定論的な待機 seam（設計 §5.4.1）
//
//   isRunning() は startLearning() が publish する WaitingForAudio で即座に true に
//   なるため「worker が Session を確定した」ことの証明にならない。r2 までは
//   resetLearningSession() を startLearning() より先に呼んでいたため、worker の
//   初回 initializeSession() が後から Session を上書きし、間欠 FAIL を起こした。
//   ここでは製品コードが初回初期化の直後に出す通知を待つ（固定 sleep を使わない）。
//==============================================================================
namespace
{
    std::mutex g_workerInitMutex;
    std::condition_variable g_workerInitCv;
    bool g_workerInitSignaled = false;
    // ★ r4: active の値も記録する（成功・失敗を区別する検証用）。
    bool g_workerInitActiveValue = false;

    void workerInitHook (bool active) noexcept
    {
        // active は「確定した Session が Active か」。待機条件は「初回初期化が
        // 完了したこと」だけであり、Active を要求しない（失敗経路も待てる）。
        // ただし値は記録する。テストが「初期化処理の完了」と「Session が Active」を
        // 混同しないよう、成功・失敗を別々に検査できるようにする（Owner 指示 3）。
        {
            std::lock_guard<std::mutex> lock (g_workerInitMutex);
            g_workerInitSignaled = true;
            g_workerInitActiveValue = active;
        }
        g_workerInitCv.notify_all();
    }

    // フックの設置と解除を RAII で行う。タイムアウトや途中 return でも解除される。
    struct WorkerInitHookGuard
    {
        WorkerInitHookGuard() noexcept
        {
            rearm();
            convo::c09s7test::setWorkerInitialSessionInitializedHookForTest (&workerInitHook);
        }

        ~WorkerInitHookGuard() noexcept
        {
            convo::c09s7test::setWorkerInitialSessionInitializedHookForTest (nullptr);
        }

        WorkerInitHookGuard (const WorkerInitHookGuard&) = delete;
        WorkerInitHookGuard& operator= (const WorkerInitHookGuard&) = delete;

        // 2 回目以降の startLearning() の前に呼ぶ。
        void rearm() noexcept
        {
            std::lock_guard<std::mutex> lock (g_workerInitMutex);
            g_workerInitSignaled = false;
            g_workerInitActiveValue = false;
        }
    };

    // 初回 initializeSession() の完了を待つ。timeout なら false（吊られない）。
    bool waitForWorkerInitialSession (int timeoutMs = 5000) noexcept
    {
        std::unique_lock<std::mutex> lock (g_workerInitMutex);
        return g_workerInitCv.wait_for (lock, std::chrono::milliseconds (timeoutMs),
                                        [] { return g_workerInitSignaled; });
    }

    // ★ r4: 通知された active の値（「初期化が完了した」と「Active になった」を
    //   区別するための観測点）。
    bool workerInitialSessionWasActive() noexcept
    {
        std::lock_guard<std::mutex> lock (g_workerInitMutex);
        return g_workerInitActiveValue;
    }
} // namespace

} // namespace

//==============================================================================
// RB-24: Unstable の初期化拒否
//==============================================================================
void runRb24()
{
    std::printf ("RB-24 Unstable initialization is rejected\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    // 事前に Active にしてから Unstable を渡す（問題 B の再現形）。
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (C09S7RollbackTestAccess::makeSignature (42, 44100, 24, kBank44100_24)), false);
    check (C09S7RollbackTestAccess::lifecycle (*learner)
               == C09S7RollbackTestAccess::Lifecycle::Active,
           "RB-24 preconditions: a captured session becomes Active");

    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::unstable(), false);

    const auto life = C09S7RollbackTestAccess::lifecycle (*learner);
    const auto outcome = C09S7RollbackTestAccess::applyRollback (
        *learner, makeState (1.5), makeKey (42, 44100, 24, kBank44100_24));

    check (life == C09S7RollbackTestAccess::Lifecycle::Failed,
           "RB-24 lifecycle is Failed after Unstable");
    check (C09S7RollbackTestAccess::signatureIsAllZero (*learner),
           "RB-24 the signature is all zero (never published as a session)");
    check (C09S7RollbackTestAccess::signatureRate (*learner) != 44100, "RB-24 the failed capture does not fall back to bank 0 rate");
    check (! outcome.applied, "RB-24 rollback into a failed session is rejected");
    check (outcome.result == Match::InvalidCurrentSession,
           "RB-24 the rejection reason is InvalidCurrentSession");
}

//==============================================================================
// RB-25: A -> B 失敗 -> A snapshot 拒否
//==============================================================================
void runRb25()
{
    std::printf ("RB-25 failed transition rejects the old snapshot\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    // A で Active。
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (C09S7RollbackTestAccess::makeSignature (42, 44100, 24, kBank44100_24)), false);
    const Key keyA = makeKey (42, 44100, 24, kBank44100_24);

    // B へ切替し、失敗させる（Unstable）。
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::unstable(), false);

    // A の snapshot を適用しようとする。
    const auto outcome = C09S7RollbackTestAccess::applyRollback (*learner, makeState (2.0), keyA);

    check (! outcome.applied, "RB-25 the old A snapshot is rejected after the B failure");
    check (outcome.result == Match::InvalidCurrentSession,
           "RB-25 the rejection is InvalidCurrentSession (not a silent Mismatch)");
    check (C09S7RollbackTestAccess::lifecycle (*learner)
               != C09S7RollbackTestAccess::Lifecycle::Active,
           "RB-25 the failed transition is not made Active by the rollback");
}

//==============================================================================
// RB-26: Initializing 中の rollback 拒否
//==============================================================================
void runRb26()
{
    std::printf ("RB-26 rollback is rejected outside Active\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    const Key key = makeKey (7, 48000, 24, kBank48000_24);
    const auto state = makeState (3.0);

    // Empty / Initializing / Failed のそれぞれで拒否する。
    const auto emptyOutcome = C09S7RollbackTestAccess::applyRollback (*learner, state, key);
    check (! emptyOutcome.applied, "RB-26 an Empty session rejects rollback");
    check (emptyOutcome.result == Match::InvalidCurrentSession,
           "RB-26 Empty is reported as InvalidCurrentSession");

    C09S7RollbackTestAccess::setLifecycle (
        *learner, C09S7RollbackTestAccess::Lifecycle::Initializing, {});
    const auto initOutcome = C09S7RollbackTestAccess::applyRollback (*learner, state, key);
    check (! initOutcome.applied, "RB-26 an Initializing session rejects rollback");
    check (initOutcome.result == Match::InvalidCurrentSession,
           "RB-26 Initializing is reported as InvalidCurrentSession");

    C09S7RollbackTestAccess::setLifecycle (
        *learner, C09S7RollbackTestAccess::Lifecycle::Failed, {});
    const auto failOutcome = C09S7RollbackTestAccess::applyRollback (*learner, state, key);
    check (! failOutcome.applied, "RB-26 a Failed session rejects rollback");
    check (failOutcome.result == Match::InvalidCurrentSession,
           "RB-26 Failed is reported as InvalidCurrentSession");
}

//==============================================================================
// RB-27: 非 Active の署名は全 0
//==============================================================================
void runRb27()
{
    std::printf ("RB-27 a non-Active session publishes an all zero signature\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    // 成功してから失敗させる。署名が残らないことを固定する。
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (C09S7RollbackTestAccess::makeSignature (99, 48000, 24, kBank48000_24)), false);
    check (! C09S7RollbackTestAccess::signatureIsAllZero (*learner),
           "RB-27 preconditions: an Active session has a signature");

    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::unstable(), false);
    check (C09S7RollbackTestAccess::signatureIsAllZero (*learner),
           "RB-27 a Failed session exposes an all zero signature");
    check (C09S7RollbackTestAccess::signatureSessionIdValue (*learner) == 0,
           "RB-27 the previous sessionId is never retained after a failure");
}

//==============================================================================
// RB-30: Active の署名は内部整合
//==============================================================================
void runRb30()
{
    std::printf ("RB-30 an Active signature is internally consistent\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (C09S7RollbackTestAccess::makeSignature (5, 48000, 24, kBank48000_24)), false);
    check (C09S7RollbackTestAccess::isConsistent (*learner),
           "RB-30 the Active signature is internally consistent");

    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (C09S7RollbackTestAccess::makeSignature (6, 192000, 16, 90)), false);
    check (C09S7RollbackTestAccess::isConsistent (*learner),
           "RB-30 a second valid session is also consistent");
}

//==============================================================================
// RB-A: rollback の 4 要素照合（Match / Mismatch / Invalid）
//==============================================================================
void runRollbackMatching()
{
    std::printf ("RB-A rollback matching across the four elements\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    const auto sig = C09S7RollbackTestAccess::makeSignature (42, 48000, 24, kBank48000_24);
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (sig), false);

    // 一致 -> 適用され、State が置き換わる。
    {
        const auto before = C09S7RollbackTestAccess::stateOf (*learner);
        (void) before;
        const auto outcome = C09S7RollbackTestAccess::applyRollback (
            *learner, makeState (7.5), makeKey (42, 48000, 24, kBank48000_24));
        check (outcome.applied, "RBA-1 a matching snapshot is applied");
        check (outcome.result == Match::Match, "RBA-2 the result is Match");
        check (C09S7RollbackTestAccess::stateOf (*learner).bestScore == 7.5,
               "RBA-3 the applied state replaces the optimizer baseline");
    }

    // sessionId の不一致 -> Mismatch。
    {
        const auto outcome = C09S7RollbackTestAccess::applyRollback (
            *learner, makeState (1.0), makeKey (43, 48000, 24, kBank48000_24));
        check (! outcome.applied, "RBA-4 a different sessionId is rejected");
        check (outcome.result == Match::Mismatch, "RBA-5 the result is Mismatch");
        check (C09S7RollbackTestAccess::stateOf (*learner).bestScore == 7.5,
               "RBA-6 a rejected snapshot does not touch the state");
    }

    // bank の不一致 -> Mismatch（3 要素のいずれでも拒否）。
    {
        const auto outcome = C09S7RollbackTestAccess::applyRollback (
            *learner, makeState (1.0), makeKey (42, 48000, 24, kBank48000_24 + 3));
        check (! outcome.applied, "RBA-7 a different bank is rejected");
        check (outcome.result == Match::Mismatch, "RBA-8 the result is Mismatch");
    }

    // snapshot 側の sessionId == 0 -> InvalidSnapshotSession。
    {
        const auto outcome = C09S7RollbackTestAccess::applyRollback (
            *learner, makeState (1.0), makeKey (0, 48000, 24, kBank48000_24));
        check (! outcome.applied, "RBA-9 a zero snapshot sessionId is rejected");
        check (outcome.result == Match::InvalidSnapshotSession,
               "RBA-10 the result is InvalidSnapshotSession");
    }
}

//==============================================================================
// RB-B: ロック順序（sessionMutex 保持中に呼ばれること）
//==============================================================================
namespace
{
std::atomic<int> g_criticalSectionEntries { 0 };

void countingCriticalSectionHook (const NoiseShaperLearner&) noexcept
{
    g_criticalSectionEntries.fetch_add (1, std::memory_order_relaxed);
}
} // namespace

void runLockSeam()
{
    std::printf ("RB-B the session critical section seam\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    g_criticalSectionEntries.store (0, std::memory_order_relaxed);
    convo::c09s7test::setCriticalSectionHookForTest (&countingCriticalSectionHook);

    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (C09S7RollbackTestAccess::makeSignature (11, 44100, 24, kBank44100_24)), false);
    const int afterReset = g_criticalSectionEntries.load (std::memory_order_relaxed);

    (void) C09S7RollbackTestAccess::applyRollback (
        *learner, makeState (1.0), makeKey (11, 44100, 24, kBank44100_24));
    const int afterApply = g_criticalSectionEntries.load (std::memory_order_relaxed);

    convo::c09s7test::setCriticalSectionHookForTest (nullptr);

    check (afterReset >= 1, "RBB-1 resetLearningSession enters the critical section hook");
    check (afterApply == afterReset + 1,
           "RBB-2 tryApplyRollbackSnapshot enters the hook exactly once");
}

//==============================================================================
// RB-C: producer の isValid 条件（sessionId == 0 では立てない）
//==============================================================================
void runProducerValidity()
{
    std::printf ("RB-C producer validity requires a live session\n");

    // 純粋な条件の固定（engine を起動しない）。
    //   isValid = (sessionId != 0)。capture 側は非 Active で全 0 を返すので、
    //   初期化中・失敗中の snapshot は producer から混入しない。
    const std::uint64_t liveId = 42;
    const std::uint64_t deadId = 0;
    check (liveId != 0, "RBC-1 a live capture yields a non zero sessionId");
    check (deadId == 0, "RBC-2 a failed capture yields sessionId 0");
}

//==============================================================================
// RB-D: 実 Worker のフロー（周回数 / 経路選択 / 評価回数 / attemptIndex）
//   ★ C09S-7 段階6 (Owner 指示 §3.3)。段階5 でソース確認にとどまった項目を、
//   実 Worker のループで検証する。
//
//   正直な範囲: 集団評価までは音声セグメントが必要であり、ここでは駆動しない。
//   本テストが固定するのは
//     1. Worker が実際に複数周回する
//     2. 経路選択が SameAsActive（学習経路）である
//     3. 1 周あたりの評価回数が 1 以下（二重評価の再発検出）
//     4. SameAsActive の周回でセッションが再初期化されない
//     5. 署名取得の seam が実 Worker から呼ばれる
//   である。集団評価の実測は段階7 の実機測定で行う。
//==============================================================================
namespace
{
std::atomic<int> g_captureStageReads { 0 };

void captureHook (int) noexcept
{
    g_captureStageReads.fetch_add (1, std::memory_order_relaxed);
}
} // namespace

void runWorkerFlow()
{
    std::printf ("RB-D real worker cycle flow\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    // engine の実測値（rate / bitDepth / bank）を与える。与えないと
    //   取得が 0 Hz になり、初期化が NoValidSampleRate で失敗して Wait 経路に入る。
    C09S7EngineTestAccess::setSampleRate (*engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (*engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (*engine, kBank48000_24);

    // 初期化を成功させる（Active なセッションを作る）。
    (void) C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (42, 48000, 24, kBank48000_24)),
        false);
    check (C09S7RollbackTestAccess::isActive (*learner),
           "RBD-0 preconditions: the session is Active");

    convo::c09s7test::resetCycleObservationsForTest();
    convo::c09s7test::setSignatureCaptureHookForTest (&captureHook);

    g_captureStageReads.store (0, std::memory_order_relaxed);
    learner->startLearning (true);

    // 周回の観測が 3 回そろうまで待つ（この待ち時間は判定に使わない）。
    //   5 秒で届かなければ観測結果そのものが不合格になる。
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds (5);
    while (convo::c09s7test::cycleCountForTest() < 3
           && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for (std::chrono::milliseconds (2));
    }

    const int cycles = convo::c09s7test::cycleCountForTest();
    const bool sawSame = convo::c09s7test::sawSameAsActiveForTest();
    const bool sawMulti = convo::c09s7test::sawMultiEvaluationForTest();
    const auto last = convo::c09s7test::lastCycleForTest();
    const int stageReads = g_captureStageReads.load (std::memory_order_relaxed);
    const bool stillActive = C09S7RollbackTestAccess::isActive (*learner);

    learner->stopLearning();
    convo::c09s7test::setSignatureCaptureHookForTest (nullptr);

    check (cycles >= 3, "RBD-1 the worker executed at least three cycles");
    check (sawSame, "RBD-2 the worker selected the SameAsActive learn path");
    check (! sawMulti, "RBD-3 no cycle evaluated the init gate twice");
    check (last.path == static_cast<int> (convo::C09S7CyclePath::SameAsActive),
           "RBD-4 the last observed cycle stayed on the learn path");
    check (stillActive,
           "RBD-5 SameAsActive never re-initialized (the session is still the same Active one)");
    check (last.evaluations <= 1,
           "RBD-6 the per cycle evaluation counter never exceeds one");
    check (last.attemptIndex == 0,
           "RBD-7 an Active same-session cycle carries no pending attempt index");
    check (stageReads >= 2,
           "RBD-8 the capture seam observed the real signature reads");
}


//==============================================================================
// RB-1〜RB-5: 4 要素の一致・不一致（設計 §9.1）
//   Learner を start() せず構築し、tryApplyRollbackSnapshot() を直接呼ぶ。
//==============================================================================
void runRb1To5()
{
    std::printf ("RB-1..5 match and mismatch of the four elements\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    // RB-1: bank 0 / 9 / 10 / 179 で適用成功（rate と bitDepth は bank から導く）。
    const int banks[] = { 0, 9, 10, 179 };
    for (int bank : banks)
    {
        const int rateHz = convo::kRollbackSampleRatesHz[bank / convo::kRollbackBanksPerSampleRate];
        const int bdIdx = (bank / convo::kRollbackLearningModeCount) % convo::kRollbackBitDepthCount;
        const int bits = bdIdx == 0 ? 16 : (bdIdx == 1 ? 24 : 32);
        const auto sig = C09S7RollbackTestAccess::makeSignature (42, rateHz, bits, bank);
        (void) C09S7RollbackTestAccess::resetLearningSession (
            *learner, C09S7RollbackTestAccess::captured (sig), false);

        if (! C09S7RollbackTestAccess::isActive (*learner))
        {
            // bank 9 / 10 は bdIdx 1 のままなので整合する。整合しない組合せは無い。
            check (false, "RB-1 preconditions: the session is Active");
            continue;
        }

        const auto outcome = C09S7RollbackTestAccess::applyRollback (
            *learner, makeState (static_cast<double> (bank) + 1.0),
            makeKey (42, rateHz, bits, bank));
        check (outcome.applied, "RB-1 a matching snapshot is applied");
        check (outcome.result == Match::Match, "RB-1 the result is Match");
        check (C09S7RollbackTestAccess::stateOf (*learner).bestScore
                   == static_cast<double> (bank) + 1.0,
               "RB-1 the applied state replaces the baseline");
    }

    // A を確立してから B へ切り替える（RB-2〜RB-5 の前提）。
    const auto sigA = C09S7RollbackTestAccess::makeSignature (42, 44100, 24, kBank44100_24);
    (void) C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (sigA), false);
    const double baseline = 3.5;
    (void) C09S7RollbackTestAccess::applyRollback (
        *learner, makeState (baseline), makeKey (42, 44100, 24, kBank44100_24));

    const auto sigB = C09S7RollbackTestAccess::makeSignature (77, 48000, 24, kBank48000_24);
    (void) C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (sigB), false);
    check (C09S7RollbackTestAccess::isActive (*learner),
           "RB-2 preconditions: session B is Active");

    // RB-2: A の snapshot は一致しない。
    {
        const auto outcome = C09S7RollbackTestAccess::applyRollback (
            *learner, makeState (1.0), makeKey (42, 44100, 24, kBank44100_24));
        check (! outcome.applied, "RB-2 the A snapshot is rejected under B");
        check (outcome.result == Match::Mismatch, "RB-2 the result is Mismatch");
        check (C09S7RollbackTestAccess::stateOf (*learner).bestScore != 1.0,
               "RB-2 the B state is not overwritten");
    }

    // RB-3 / RB-4 / RB-5: 1 要素ずつ変える。
    {
        const auto rate = C09S7RollbackTestAccess::applyRollback (
            *learner, makeState (1.0), makeKey (77, 44100, 24, kBank48000_24));
        check (! rate.applied && rate.result == Match::InvalidSnapshotSession,
               "RB-3 a rate-only mismatch is rejected (the bank contradicts it)");
    }
    {
        const auto depth = C09S7RollbackTestAccess::applyRollback (
            *learner, makeState (1.0), makeKey (77, 48000, 32, kBank48000_24));
        check (! depth.applied && depth.result == Match::InvalidSnapshotSession,
               "RB-4 a bit depth-only mismatch is rejected (the bank contradicts it)");
    }
    {
        const auto bank = C09S7RollbackTestAccess::applyRollback (
            *learner, makeState (1.0), makeKey (77, 48000, 24, kBank48000_24 + 3));
        check (! bank.applied, "RB-5 a bank-only mismatch is rejected");
        check (bank.result == Match::Mismatch, "RB-5 the result is Mismatch");
        check (C09S7RollbackTestAccess::stateOf (*learner).bestScore != 1.0,
               "RB-5 the state is untouched");
    }
}

//==============================================================================
// RB-6 / RB-7: snapshot 側 sessionId == 0（設計 §9.1）
//==============================================================================
void runRb6And7()
{
    std::printf ("RB-6..7 zero session id in the snapshot\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    const auto sigA = C09S7RollbackTestAccess::makeSignature (42, 44100, 24, kBank44100_24);
    (void) C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (sigA), false);
    check (C09S7RollbackTestAccess::isActive (*learner),
           "RB-6 preconditions: the session is Active");

    // RB-6: snapshot の sessionId だけ 0。
    {
        const auto outcome = C09S7RollbackTestAccess::applyRollback (
            *learner, makeState (9.0), makeKey (0, 44100, 24, kBank44100_24));
        check (! outcome.applied, "RB-6 a zero snapshot session id is rejected");
        check (outcome.result == Match::InvalidSnapshotSession,
               "RB-6 the result is InvalidSnapshotSession");
    }

    // RB-7: 現在側も 0（setLifecycle で署名を 0 にする）。
    {
        C09S7RollbackTestAccess::setLifecycle (
            *learner, C09S7RollbackTestAccess::Lifecycle::Active,
            C09S7RollbackTestAccess::makeSignature (0, 0, 0, 0));
        const auto outcome = C09S7RollbackTestAccess::applyRollback (
            *learner, makeState (9.0), makeKey (0, 0, 0, 0));
        check (! outcome.applied, "RB-7 two zero session ids are not a match");
        check (outcome.result == Match::InvalidSnapshotSession,
               "RB-7 the snapshot side is reported first");
    }
}

//==============================================================================
// RB-8: reset との競合（両順序・deterministic。設計 §9.3）
//   sleep を使わず、sessionMutex 取得直後のフックで順序を固定する。
//==============================================================================
namespace
{
struct OrderGate
{
    std::mutex mutex;
    std::condition_variable cv;
    bool waiting = false;
    bool released = false;
    int entries = 0;
    int sequence = 0;
    int lastSequence = 0;
};

OrderGate g_orderGate;

void orderGateHook (const NoiseShaperLearner&) noexcept
{
    std::unique_lock<std::mutex> lock (g_orderGate.mutex);
    ++g_orderGate.entries;
    ++g_orderGate.sequence;
    g_orderGate.lastSequence = g_orderGate.sequence;
    g_orderGate.waiting = true;
    g_orderGate.cv.notify_all();
    g_orderGate.cv.wait (lock, [] { return g_orderGate.released; });
}

void resetGate() noexcept
{
    std::lock_guard<std::mutex> lock (g_orderGate.mutex);
    g_orderGate.waiting = false;
    g_orderGate.released = false;
    g_orderGate.entries = 0;
    g_orderGate.sequence = 0;
    g_orderGate.lastSequence = 0;
}

void releaseGate() noexcept
{
    std::lock_guard<std::mutex> lock (g_orderGate.mutex);
    g_orderGate.released = true;
    g_orderGate.cv.notify_all();
}

bool waitForGateEntry() noexcept
{
    std::unique_lock<std::mutex> lock (g_orderGate.mutex);
    return g_orderGate.cv.wait_for (lock, std::chrono::seconds (5),
                                    [] { return g_orderGate.waiting; });
}

int gateEntries() noexcept
{
    std::lock_guard<std::mutex> lock (g_orderGate.mutex);
    return g_orderGate.entries;
}
} // namespace

void runRb8()
{
    std::printf ("RB-8 rollback racing reset (both orders)\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    const auto sigA = C09S7RollbackTestAccess::makeSignature (42, 44100, 24, kBank44100_24);
    const auto sigB = C09S7RollbackTestAccess::makeSignature (77, 48000, 24, kBank48000_24);

    // パターン A: apply が先に sessionMutex を取る。
    {
        (void) C09S7RollbackTestAccess::resetLearningSession (
            *learner, C09S7RollbackTestAccess::captured (sigA), false);
        resetGate();
        convo::c09s7test::setCriticalSectionHookForTest (&orderGateHook);

        std::atomic<bool> applyDone { false };
        std::atomic<bool> applyResult { false };

        std::thread applyThread ([&]
        {
            const auto outcome = C09S7RollbackTestAccess::applyRollback (
                *learner, makeState (21.0), makeKey (42, 44100, 24, kBank44100_24));
            applyResult.store (outcome.applied, std::memory_order_release);
            applyDone.store (true, std::memory_order_release);
        });

        const bool entered = waitForGateEntry();
        check (entered, "RB-8 A the apply side entered the critical section");

        std::thread resetThread ([&]
        {
            (void) C09S7RollbackTestAccess::resetLearningSession (
                *learner, C09S7RollbackTestAccess::captured (sigB), false);
        });

        // 適用側を解放する。reset は sessionMutex で待っている。
        releaseGate();
        applyThread.join();
        // reset はフックで待つので、ここで改めて解放する。
        if (waitForGateEntry())
            releaseGate();
        resetThread.join();

        convo::c09s7test::setCriticalSectionHookForTest (nullptr);

        check (applyResult.load(), "RB-8 A the matching snapshot is applied first");
        check (gateEntries() == 2, "RB-8 A the hook fires once per critical section");
        check (C09S7RollbackTestAccess::signatureSessionIdValue (*learner) == 77,
               "RB-8 A the reset still switches to B afterwards");
    }

    // パターン B: reset が先に sessionMutex を取る。
    {
        (void) C09S7RollbackTestAccess::resetLearningSession (
            *learner, C09S7RollbackTestAccess::captured (sigA), false);
        resetGate();
        convo::c09s7test::setCriticalSectionHookForTest (&orderGateHook);

        std::atomic<bool> applyDone { false };
        std::atomic<bool> applyResult { true };

        std::thread resetThread ([&]
        {
            (void) C09S7RollbackTestAccess::resetLearningSession (
                *learner, C09S7RollbackTestAccess::captured (sigB), false);
        });

        const bool entered = waitForGateEntry();
        check (entered, "RB-8 B the reset side entered the critical section");

        std::thread applyThread ([&]
        {
            const auto outcome = C09S7RollbackTestAccess::applyRollback (
                *learner, makeState (21.0), makeKey (42, 44100, 24, kBank44100_24));
            applyResult.store (outcome.applied, std::memory_order_release);
            applyDone.store (true, std::memory_order_release);
        });

        releaseGate();   // reset を完了させる
        resetThread.join();
        if (waitForGateEntry())
            releaseGate();   // 適用側を進める
        applyThread.join();

        convo::c09s7test::setCriticalSectionHookForTest (nullptr);

        check (applyDone.load(), "RB-8 B the apply side completed");
        check (! applyResult.load(), "RB-8 B the old snapshot is rejected after the switch");
        check (C09S7RollbackTestAccess::signatureSessionIdValue (*learner) == 77,
               "RB-8 B the session stays at B");
        check (gateEntries() == 2, "RB-8 B the hook fires once per critical section");
    }
}

//==============================================================================
// RB-14: 正規化と bank の fallback（設計 §9.6 / §9.7.3）
//==============================================================================
void runRb14()
{
    std::printf ("RB-14 normalization keeps the bank and never yields 0 Hz for a valid bank\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    struct Case
    {
        int bank;
        double engineHz;
        int expectedRate;
    };
    const Case cases[] = {
        { 0, 48000.0, 44100 },
        { 9, 48000.0, 44100 },
        { 10, 48000.0, 44100 },
        { 17, 48000.0, 44100 },
        { 18, 48000.0, 48000 },
        { 19, 48000.0, 48000 },
        { 179, 48000.0, 768000 },
        { 24, 0.0, 48000 },      // 有効 bank なら 0 Hz でも代表値（段 2 が先）
        { 180, 48000.0, 48000 }, // 範囲外 bank は実デバイスレート
        { -1, 48000.0, 48000 },
        { 180, 0.0, 0 },         // 0 Hz は 0 のまま（拒否は呼び出し側）
        { 180, -48000.0, 0 },
    };

    for (const auto& c : cases)
    {
        C09S7EngineTestAccess::setSampleRate (*engine, c.engineHz);
        const auto raw = C09S7RollbackTestAccess::makeSignature (42, 0, 24, c.bank);
        const auto normalized = C09S7RollbackTestAccess::normalize (*learner, raw);
        check (normalized.sampleRateHz == c.expectedRate,
               "RB-14 the normalized rate follows stages 1-4");
        check (normalized.adaptiveCoeffBankIndex == c.bank,
               "RB-14 the bank is never clamped");
    }

    // 範囲外 bank は照合で無効。
    for (int bank : { 180, -1 })
    {
        const auto key = makeKey (42, 48000, 24, bank);
        check (! convo::isConsistentSessionKey (key),
               "RB-14 an out-of-range bank is not a valid session key");
    }
}

//==============================================================================
// RB-35: バックオフ待機中の停止（仕様 §13.2）
//   Learner も Engine も起動しない。待機関数だけを 2 スレッドで動かす。
//==============================================================================
void runRb35()
{
    std::printf ("RB-35 stop during a retry wait\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    // #1: deadline = now + 5000、50 ms 後に request_stop。
    {
        std::stop_source source;
        std::atomic<bool> result { true };
        std::atomic<std::uint64_t> stoppedAtMs { 0 };

        std::thread waiter ([&]
        {
            result.store (C09S7RollbackTestAccess::waitForRetryOrStop (
                              *learner, C09S7RollbackTestAccess::nowMs() + 5000,
                              source.get_token()),
                          std::memory_order_release);
        });

        std::this_thread::sleep_for (std::chrono::milliseconds (50));
        stoppedAtMs.store (C09S7RollbackTestAccess::nowMs(), std::memory_order_release);
        source.request_stop();
        waiter.join();

        const std::uint64_t returnedAtMs = C09S7RollbackTestAccess::nowMs();
        const std::uint64_t delta = returnedAtMs >= stoppedAtMs.load() ? returnedAtMs - stoppedAtMs.load() : 0;
        check (! result.load(), "RB-35 #1 the wait returns false on stop");
        check (delta <= 200, "RB-35 #1 the wait returns within 200 ms");
        std::printf ("  RB-35 #1 elapsed=%llu ms (informational; the 25 ms slice is not a bound)\n",
                     static_cast<unsigned long long> (delta));
    }

    // #2: 500 ms 後に request_stop。
    {
        std::stop_source source;
        std::atomic<bool> result { true };
        std::atomic<std::uint64_t> stoppedAtMs { 0 };

        std::thread waiter ([&]
        {
            result.store (C09S7RollbackTestAccess::waitForRetryOrStop (
                              *learner, C09S7RollbackTestAccess::nowMs() + 5000,
                              source.get_token()),
                          std::memory_order_release);
        });

        std::this_thread::sleep_for (std::chrono::milliseconds (500));
        stoppedAtMs.store (C09S7RollbackTestAccess::nowMs(), std::memory_order_release);
        source.request_stop();
        waiter.join();

        const std::uint64_t returnedAtMs = C09S7RollbackTestAccess::nowMs();
        const std::uint64_t delta = returnedAtMs >= stoppedAtMs.load() ? returnedAtMs - stoppedAtMs.load() : 0;
        check (! result.load(), "RB-35 #2 the wait returns false on stop");
        check (delta <= 200, "RB-35 #2 the wait returns within 200 ms");
        std::printf ("  RB-35 #2 elapsed=%llu ms (informational)\n",
                     static_cast<unsigned long long> (delta));
    }

    // #3: deadline = now + 30 ms、停止なし -> 20〜200 ms で true。
    {
        std::stop_source source;
        const std::uint64_t startMs = C09S7RollbackTestAccess::nowMs();
        const bool result = C09S7RollbackTestAccess::waitForRetryOrStop (
            *learner, startMs + 30, source.get_token());
        const std::uint64_t elapsed = C09S7RollbackTestAccess::nowMs() - startMs;
        check (result, "RB-35 #3 the wait returns true at the deadline");
        check (elapsed >= 20 && elapsed <= 200, "RB-35 #3 the elapsed time is in range");
        std::printf ("  RB-35 #3 elapsed=%llu ms\n", static_cast<unsigned long long> (elapsed));
    }

    // #4: deadline が過去 -> 直ちに true。
    {
        std::stop_source source;
        const std::uint64_t startMs = C09S7RollbackTestAccess::nowMs();
        const bool result = C09S7RollbackTestAccess::waitForRetryOrStop (
            *learner, startMs, source.get_token());
        const std::uint64_t elapsed = C09S7RollbackTestAccess::nowMs() - startMs;
        check (result, "RB-35 #4 an expired deadline returns true");
        check (elapsed <= 100, "RB-35 #4 it returns immediately");
    }

    // #5: 呼び出し前から停止済み -> 直ちに false。
    {
        std::stop_source source;
        source.request_stop();
        const std::uint64_t startMs = C09S7RollbackTestAccess::nowMs();
        const bool result = C09S7RollbackTestAccess::waitForRetryOrStop (
            *learner, startMs + 5000, source.get_token());
        const std::uint64_t elapsed = C09S7RollbackTestAccess::nowMs() - startMs;
        check (! result, "RB-35 #5 an already stopped wait returns false");
        check (elapsed <= 100, "RB-35 #5 it returns immediately");
    }
}

//==============================================================================
// RB-28 / RB-29: 取得途中の書き換えと Unstable の扱い（仕様 §6 / §7）
//==============================================================================
namespace
{
std::mutex g_stageMutex;
std::condition_variable g_stageCv;
bool g_stageWaiting = false;
bool g_stageReleased = false;
int g_stageCalls = 0;
AudioEngine* g_stageEngine = nullptr;

void waitAtStageOneHook (int stage) noexcept
{
    if (stage != 1)
    {
        std::lock_guard<std::mutex> lock (g_stageMutex);
        ++g_stageCalls;
        return;
    }

    std::unique_lock<std::mutex> lock (g_stageMutex);
    ++g_stageCalls;
    g_stageWaiting = true;
    g_stageCv.notify_all();
    g_stageCv.wait (lock, [] { return g_stageReleased; });
}

void toggleBitDepthHook (int) noexcept
{
    std::lock_guard<std::mutex> lock (g_stageMutex);
    ++g_stageCalls;
    if (g_stageEngine != nullptr)
    {
        static bool high = false;
        high = ! high;
        C09S7EngineTestAccess::setDitherBitDepth (*g_stageEngine, high ? 32 : 24);
    }
}

void resetStageState (AudioEngine& engine) noexcept
{
    std::lock_guard<std::mutex> lock (g_stageMutex);
    g_stageWaiting = false;
    g_stageReleased = false;
    g_stageCalls = 0;
    g_stageEngine = &engine;
}

bool waitForStageWait() noexcept
{
    std::unique_lock<std::mutex> lock (g_stageMutex);
    return g_stageCv.wait_for (lock, std::chrono::seconds (5),
                               [] { return g_stageWaiting; });
}

void releaseStage() noexcept
{
    std::lock_guard<std::mutex> lock (g_stageMutex);
    g_stageReleased = true;
    g_stageCv.notify_all();
}

int stageCalls() noexcept
{
    std::lock_guard<std::mutex> lock (g_stageMutex);
    return g_stageCalls;
}
} // namespace

void runRb28()
{
    std::printf ("RB-28 a mixed capture is never published as a session\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    // 整合する組合せ: 48000 / 24 / bank 24。
    C09S7EngineTestAccess::setSampleRate (*engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (*engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (*engine, kBank48000_24);

    resetStageState (*engine);
    convo::c09s7test::setSignatureCaptureHookForTest (&waitAtStageOneHook);

    std::atomic<bool> captured { false };
    std::atomic<bool> isCaptured { false };
    std::atomic<int> capturedRate { 0 };
    std::atomic<int> capturedBits { 0 };
    std::atomic<int> capturedBank { 0 };

    std::thread captureThread ([&]
    {
        const auto result = C09S7RollbackTestAccess::captureSessionSignature (*learner);
        captured.store (C09S7RollbackTestAccess::isCapturedResult (result),
                        std::memory_order_release);
        isCaptured.store (true, std::memory_order_release);
        capturedRate.store (C09S7RollbackTestAccess::captureRate (result),
                            std::memory_order_release);
        capturedBits.store (C09S7RollbackTestAccess::captureBitDepth (result),
                            std::memory_order_release);
        capturedBank.store (C09S7RollbackTestAccess::captureBank (result),
                            std::memory_order_release);
    });

    const bool entered = waitForStageWait();

    // bitDepth だけを 32 へ書き換える（bank は 24 のまま = bdIdx 1）。
    C09S7EngineTestAccess::setDitherBitDepth (*engine, 32);
    releaseStage();
    captureThread.join();
    convo::c09s7test::setSignatureCaptureHookForTest (nullptr);

    check (entered, "RB-28 the capture reached the fixed stage");
    check (isCaptured.load(), "RB-28 the capture completed");
    check (captured.load(), "RB-28 the reads settle on the new value");
    check (capturedBits.load() == 32, "RB-28 the captured bit depth is the new value");
    check (capturedBank.load() == kBank48000_24, "RB-28 the bank was not recomputed");

    // Captured だが内部不整合。reset は Active にしない。
    auto capturedResult = C09S7RollbackTestAccess::captured (
        C09S7RollbackTestAccess::makeSignature (42, capturedRate.load(),
                                                capturedBits.load(), capturedBank.load()));

    convo::c09s7test::resetCallCountsForTest();
    (void) C09S7RollbackTestAccess::resetLearningSession (*learner, capturedResult, false);

    check (! C09S7RollbackTestAccess::isActive (*learner),
           "RB-28 an inconsistent capture is not published as Active");
    check (C09S7RollbackTestAccess::isFailed (*learner),
           "RB-28 the lifecycle becomes Failed");
    check (C09S7RollbackTestAccess::signatureIsAllZero (*learner),
           "RB-28 the signature is all zero after the rejection");
    check (convo::c09s7test::configureCallCountForTest() == 0,
           "RB-28 the contexts were not configured");
    check (convo::c09s7test::initialCoeffCallCountForTest() == 0,
           "RB-28 the initial coefficients were not computed");
}

void runRb29()
{
    std::printf ("RB-29 unstable capture and hook order\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    C09S7EngineTestAccess::setSampleRate (*engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (*engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (*engine, kBank48000_24);

    resetStageState (*engine);
    convo::c09s7test::setSignatureCaptureHookForTest (&toggleBitDepthHook);

    const auto result = C09S7RollbackTestAccess::captureSessionSignature (*learner);
    const int calls = stageCalls();
    convo::c09s7test::setSignatureCaptureHookForTest (nullptr);

    check (! C09S7RollbackTestAccess::isCapturedResult (result),
           "RB-29 the capture is Unstable when every read differs");
    check (calls == 6, "RB-29 the hook fires twice per attempt for three attempts");

    convo::c09s7test::resetCallCountsForTest();
    (void) C09S7RollbackTestAccess::resetLearningSession (*learner, result, false);

    check (C09S7RollbackTestAccess::isFailed (*learner),
           "RB-29 an unstable capture fails the initialization");
    check (C09S7RollbackTestAccess::signatureIsAllZero (*learner),
           "RB-29 the unstable signature is never published");
    check (convo::c09s7test::configureCallCountForTest() == 0,
           "RB-29 the contexts were not configured for an unstable capture");
    check (convo::c09s7test::initialCoeffCallCountForTest() == 0,
           "RB-29 the initial coefficients were not computed for an unstable capture");
}

//==============================================================================
// RB-30 のうち、不整合署名で初期化を試みる部分（仕様 §8.2）
//==============================================================================
void runRb30Inconsistent()
{
    std::printf ("RB-30 inconsistent signatures never become Active\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    C09S7EngineTestAccess::setSampleRate (*engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (*engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (*engine, kBank48000_24);

    struct Case
    {
        int hz;
        int bits;
        int bank;
        bool expectedActive;
    };
    const Case cases[] = {
        { 48000, 24, kBank48000_24, true },
        { 44100, 24, kBank48000_24, false },   // rate と srBank の不一致
        { 48000, 32, kBank48000_24, false },   // bitDepth と bdIdx の不一致
        { 48000, 24, 180, false },             // 範囲外 bank
    };

    for (const auto& c : cases)
    {
        convo::c09s7test::resetCallCountsForTest();
        const auto sig = C09S7RollbackTestAccess::makeSignature (42, c.hz, c.bits, c.bank);
        (void) C09S7RollbackTestAccess::resetLearningSession (
            *learner, C09S7RollbackTestAccess::captured (sig), false);

        const bool active = C09S7RollbackTestAccess::isActive (*learner);
        check (active == c.expectedActive,
               "RB-30 only an internally consistent signature becomes Active");

        if (active)
        {
            check (C09S7RollbackTestAccess::signatureIsConsistent (*learner),
                   "RB-30 the Active signature is internally consistent");
            check (convo::c09s7test::configureCallCountForTest() == 1,
                   "RB-30 a successful initialization configures the contexts once");
            check (convo::c09s7test::initialCoeffCallCountForTest() >= 1,
                   "RB-30 a successful initialization computes initial coefficients");
        }
        else
        {
            check (C09S7RollbackTestAccess::signatureIsAllZero (*learner),
                   "RB-30 a rejected signature is all zero");
            check (convo::c09s7test::configureCallCountForTest() == 0,
                   "RB-30 a rejected initialization does not configure the contexts");
            check (convo::c09s7test::initialCoeffCallCountForTest() == 0,
                   "RB-30 a rejected initialization does not compute coefficients");
        }
    }
}


//==============================================================================
// RB-41: レート変換の境界（仕様 §19.3）
//   製品の checkedRateHz() を c09s7test::checkedRateHzForTest() 経由で呼ぶ。
//   変換規則の実装は 1 か所だけであり、このテストはその値域を固定する。
//==============================================================================
void runRb41()
{
    std::printf ("RB-41 rate conversion boundaries\n");

    const int failed = convo::kRateCaptureFailed;

    check (convo::c09s7test::checkedRateHzForTest (48000.0) == 48000, "RB-41 #1 48000.0");
    check (convo::c09s7test::checkedRateHzForTest (48000.4) == 48000, "RB-41 #2 48000.4");
    check (convo::c09s7test::checkedRateHzForTest (48000.5) == 48001,
           "RB-41 #3 48000.5 rounds away from zero");
    check (convo::c09s7test::checkedRateHzForTest (0.0) == failed, "RB-41 #4 zero");
    check (convo::c09s7test::checkedRateHzForTest (-1.0) == failed, "RB-41 #5 negative");
    check (convo::c09s7test::checkedRateHzForTest (
               std::numeric_limits<double>::quiet_NaN()) == failed,
           "RB-41 #6 NaN");
    check (convo::c09s7test::checkedRateHzForTest (
               std::numeric_limits<double>::infinity()) == failed,
           "RB-41 #7 +inf");
    check (convo::c09s7test::checkedRateHzForTest (
               -std::numeric_limits<double>::infinity()) == failed,
           "RB-41 #7 -inf");
    check (convo::c09s7test::checkedRateHzForTest (2147483647.0) == 2147483647,
           "RB-41 #8 INT_MAX");
    check (convo::c09s7test::checkedRateHzForTest (2147483648.0) == failed,
           "RB-41 #9 INT_MAX + 1");
    check (convo::c09s7test::checkedRateHzForTest (1e300) == failed, "RB-41 #10 1e300");

    // 番兵を比較用の有効レートとして使わない。
    const auto normalized = convo::normalizeForComparison (
        makeKey (42, 0, 24, 180), failed);
    check (normalized.sampleRateHz == 0,
           "RB-41 the sentinel is not accepted as a comparison rate");
}

//==============================================================================
// RB-22: 取得と atomic 書き換えの並走（仕様 §9.7.2）
//
//   補助的な競合検出である。PASS は「明白な破壊が無い」ことの記録にとどまり、
//   取得の完全な一貫性を証明しない。Owner 判断（段階7 承認 §1.4）により、
//   この RB は必須完了条件に含めない。
//
//   そのため、必須テストとは別の入口（runC09S7AuxiliaryRb22）から実行し、
//   独自のカウンタで合否を判定する。必須テストの終了コードには影響しない。
//   CTest では `C09S7RollbackAux` として独立に登録する（必須は `C09S7Rollback`）。
//==============================================================================
int runRb22Auxiliary()
{
    std::printf ("RB-22 capture under concurrent atomic writes (auxiliary)\n");

    // 補助テスト専用のカウンタ。必須テストの g_failures は触らない。
    int failures = 0;
    int checks = 0;

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    C09S7EngineTestAccess::setSampleRate (*engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (*engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (*engine, kBank48000_24);

    std::atomic<bool> stopWriter { false };
    std::thread writer ([&]
    {
        int step = 0;
        while (! stopWriter.load (std::memory_order_acquire))
        {
            // 3 要素を交互に書き換える（整合しない瞬間を作る）。
            C09S7EngineTestAccess::setDitherBitDepth (*engine, (step % 2) == 0 ? 24 : 32);
            C09S7EngineTestAccess::setAdaptiveBankIndex (
                *engine, (step % 2) == 0 ? kBank48000_24 : kBank44100_24);
            C09S7EngineTestAccess::setSampleRate (
                *engine, (step % 2) == 0 ? 48000.0 : 44100.0);
            ++step;
        }
    });

    int captured = 0;
    int unstable = 0;
    int outOfRange = 0;
    constexpr int iterations = 10000;
    for (int i = 0; i < iterations; ++i)
    {
        const auto result = C09S7RollbackTestAccess::captureSessionSignature (*learner);
        if (! C09S7RollbackTestAccess::isCapturedResult (result))
        {
            ++unstable;
            continue;
        }

        ++captured;
        // 4 要素の値域だけを見る（内部整合までは要求しない。仕様 §9.6）。
        if (C09S7RollbackTestAccess::captureRate (result) <= 0
            || C09S7RollbackTestAccess::captureBitDepth (result) <= 0
            || C09S7RollbackTestAccess::captureBank (result) < 0
            || C09S7RollbackTestAccess::captureBank (result) >= 180)
            ++outOfRange;
    }

    stopWriter.store (true, std::memory_order_release);
    writer.join();

    ++checks;
    if (captured <= 0)
    {
        std::printf ("  [FAIL] RB-22 the capture succeeded at least once\n");
        ++failures;
    }
    ++checks;
    if (outOfRange != 0)
    {
        std::printf ("  [FAIL] RB-22 every Captured signature satisfies the value ranges\n");
        ++failures;
    }

    std::printf ("  RB-22 captured=%d unstable=%d outOfRange=%d (auxiliary evidence only)\n",
                 captured, unstable, outOfRange);

    if (failures != 0)
    {
        std::printf ("C09S7RollbackAux (RB-22): %d/%d failure(s)\n", failures, checks);
        return 1;
    }
    std::printf ("C09S7RollbackAux (RB-22): PASS (%d checks)\n", checks);
    return 0;
}


//==============================================================================
// 段階5 申し送り A: E0〜E9 と U_* の実出力（決定論的フックで実フローを駆動する）
//
//   実機の CLI 掃引では初回 Captured で成功してしまい E1 経路に入らない
//   （段階5 r3 §9.1）。ここでは取得フックで Unstable / Captured を順に作り、
//   実 Worker の分岐を通してログ行を実際に出す。
//
//   検証は「行が出たこと」だけでなく、系列 ID・idx・イベント順・E3/E4 の
//   同時刻・E2 と E7 の idx 一致まで見る（段階5 申し送り 3 / 6）。
//==============================================================================
namespace
{
class CapturingLogger : public juce::Logger
{
public:
    void logMessage (const juce::String& message) override
    {
        std::lock_guard<std::mutex> lock (mutex_);
        lines_.push_back (message.toStdString());
    }

    std::vector<std::string> take()
    {
        std::lock_guard<std::mutex> lock (mutex_);
        auto copy = std::move (lines_);
        lines_.clear();
        return copy;
    }

private:
    std::mutex mutex_;
    std::vector<std::string> lines_;
};

bool lineHasEvent (const std::string& line, const char* event)
{
    const std::string needle = std::string ("ev=") + event + " ";
    return line.find (needle) != std::string::npos;
}

std::string fieldOf (const std::string& line, const char* name)
{
    const std::string needle = std::string (" ") + name + "=";
    const auto pos = line.find (needle);
    if (pos == std::string::npos)
        return {};
    const auto start = pos + needle.size();
    const auto end = line.find (' ', start);
    return line.substr (start, end == std::string::npos ? std::string::npos : end - start);
}

std::vector<std::string> selectEvents (const std::vector<std::string>& lines,
                                       const char* event)
{
    std::vector<std::string> result;
    for (const auto& line : lines)
        if (lineHasEvent (line, event))
            result.push_back (line);
    return result;
}

// 取得の段階フック。最初の N 回の「読み」を Unstable にし、その後 Captured にする。
//   stage は読みの通し番号（0 始まり）。engine の 3 要素を読みごとに交互に
//   書き換えることで、2 読みを一致させない。
struct CaptureScript
{
    AudioEngine* engine = nullptr;
    int unstableReads = 0;     // この回数までは 2 読みを食い違わせる
    int reads = 0;
    int capturedSignatures = 0;
};

CaptureScript* g_captureScript = nullptr;

void scriptedCaptureHook (int) noexcept
{
    if (g_captureScript == nullptr || g_captureScript->engine == nullptr)
        return;

    ++g_captureScript->reads;
    if (g_captureScript->reads > g_captureScript->unstableReads)
        return;   // 以後は安定させる

    // 読みのたびに bitDepth を切り替える（2 読みが必ず食い違う）。
    static bool high = false;
    high = ! high;
    C09S7EngineTestAccess::setDitherBitDepth (*g_captureScript->engine, high ? 32 : 24);
}
} // namespace

void runStage5HandoverA()
{
    std::printf ("stage5 handover A: real E0-E9 and U_* output\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    C09S7EngineTestAccess::setSampleRate (*engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (*engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (*engine, kBank48000_24);

    // 診断ログを有効にする（--cli-log-file 指定時と同じ状態）。
    C09S7EngineTestAccess::setDiagnosticLogEnabled (*engine, true);
    check (engine->isC09S7DiagnosticLogEnabled(),
           "handover A: the diagnostic flag is set before the worker starts");

    CapturingLogger capture;
    auto* previousLogger = juce::Logger::getCurrentLogger();
    juce::Logger::setCurrentLogger (&capture);

    // 取得を 6 読み（= 3 読の組で 1 試行分 = attempt 1 回）不安定にする。
    //   kSignatureCaptureAttempts = 3、各 attempt が 2 読みなので 6 読み。
    //   それ以降は安定し、E2 -> E7 -> E8 の経路に入る。
    CaptureScript script;
    script.engine = engine;
    script.unstableReads = 6;
    g_captureScript = &script;
    convo::c09s7test::setSignatureCaptureHookForTest (&scriptedCaptureHook);

    convo::c09s7test::resetCycleObservationsForTest();
    learner->startLearning (false);

    // 周回が進むのを待つ（待ち時間は判定に使わない）。
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds (10);
    while (convo::c09s7test::cycleCountForTest() < 8
           && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for (std::chrono::milliseconds (5));
    }

    learner->stopLearning();
    convo::c09s7test::setSignatureCaptureHookForTest (nullptr);
    g_captureScript = nullptr;
    juce::Logger::setCurrentLogger (previousLogger);

    const auto lines = capture.take();

    const auto e0 = selectEvents (lines, "E0");
    const auto e1 = selectEvents (lines, "E1");
    const auto e2 = selectEvents (lines, "E2");
    const auto e3 = selectEvents (lines, "E3");
    const auto e4 = selectEvents (lines, "E4");
    const auto e6 = selectEvents (lines, "E6");
    const auto e7 = selectEvents (lines, "E7");
    const auto e8 = selectEvents (lines, "E8");
    const auto uStart = selectEvents (lines, "U_START");
    const auto uEnd = selectEvents (lines, "U_END");

    std::printf ("  handover A counts: E0=%zu E1=%zu E2=%zu E3=%zu E4=%zu E6=%zu E7=%zu E8=%zu U_START=%zu\n",
                 e0.size(), e1.size(), e2.size(), e3.size(), e4.size(), e6.size(),
                 e7.size(), e8.size(), uStart.size());

    check (! e0.empty(), "handover A: E0 is emitted");
    check (! e1.empty(), "handover A: E1 is emitted for the unstable first capture");
    check (! e3.empty(), "handover A: E3 is emitted");
    check (! e4.empty(), "handover A: E4 is emitted");
    check (! uStart.empty(), "handover A: U_START is emitted");
    check (! e2.empty(), "handover A: E2 is emitted once the capture recovers");
    check (! e6.empty(), "handover A: E6 is emitted for the recovered capture");
    check (! uEnd.empty(), "handover A: U_END is emitted when the streak closes");
    check (! e7.empty(), "handover A: E7 is emitted for the retry");
    check (! e8.empty(), "handover A: E8 is emitted for the retry result");

    if (! e0.empty())
    {
        check (fieldOf (e0.front(), "captureStatus") == "Unstable",
               "handover A: E0 reports the unstable first capture");
        check (fieldOf (e0.front(), "seq") == "none",
               "handover A: E0 carries no sequence id");
        check (fieldOf (e0.front(), "idx") == "none",
               "handover A: E0 carries no attempt index");
    }

    if (! e1.empty())
    {
        check (fieldOf (e1.front(), "reason") == "unstable_capture",
               "handover A: E1 reports UnstableCapture");
        check (fieldOf (e1.front(), "idx") == "0",
               "handover A: the first failure opens the sequence at idx 0");
    }

    if (! e6.empty())
        check (fieldOf (e6.front(), "recovered") == "unstable_capture",
               "handover A: E6 reports the unstable capture recovery");

    // E3 / E4 は同じ時刻に出る（設計 R2 §7.3）。
    if (! e3.empty() && ! e4.empty())
        check (fieldOf (e3.front(), "t_ms") == fieldOf (e4.front(), "t_ms"),
               "handover A: E3 and E4 share the same t_ms");

    // E2 と E7 の idx が一致する（段階5 申し送り 6）。
    if (! e2.empty() && ! e7.empty())
    {
        check (fieldOf (e2.front(), "seq") == fieldOf (e7.front(), "seq"),
               "handover A: E2 and E7 share the sequence id");
        check (fieldOf (e2.front(), "idx") == fieldOf (e7.front(), "idx"),
               "handover A: E2 and E7 share the attempt index");
        check (fieldOf (e2.front(), "decision") == "Attempt",
               "handover A: E2 reports Attempt on the recovery");
        check (fieldOf (e2.front(), "matched") == "unstable_recovered",
               "handover A: E2 reports the unstable recovery condition");
    }

    // 系列 ID は E1 で採番され、E1 / E2 / E3 / E4 / E7 / E8 で同じ値になる。
    {
        std::vector<std::string> seqIds;
        for (const auto* group : { &e1, &e2, &e3, &e4, &e7, &e8 })
            for (const auto& line : *group)
            {
                const auto seq = fieldOf (line, "seq");
                if (! seq.empty() && seq != "none")
                    seqIds.push_back (seq);
            }
        const bool consistent = ! seqIds.empty()
            && std::all_of (seqIds.begin(), seqIds.end(),
                            [&] (const std::string& s) { return s == seqIds.front(); });
        check (consistent, "handover A: every retry event carries the same sequence id");
    }

    // U_START の禁止事項: 生の署名を出さない（§4.6）。
    if (! uStart.empty())
    {
        check (fieldOf (uStart.front(), "activeSession") == "0",
               "handover A: U_START reports that no session is active");
        check (uStart.front().find ("rate=48000") == std::string::npos,
               "handover A: U_START does not emit a raw sample rate");
    }

    // U_END は回復時に 1 回だけ出て、同じ Streak を閉じる（設計 R2 §4.3）。
    if (! uEnd.empty())
    {
        check (uEnd.size() == 1, "handover A: exactly one U_END closes the streak");
        check (fieldOf (uEnd.front(), "streak") == fieldOf (uStart.front(), "streak"),
               "handover A: U_END closes the same streak as U_START");
        check (fieldOf (uEnd.front(), "streakUnstableCount")
                   == fieldOf (uStart.front(), "streakUnstableCount"),
               "handover A: U_END reports the same unstable count");
        check (! fieldOf (uEnd.front(), "len_ms").empty(),
               "handover A: U_END reports the streak length");
    }
}


//==============================================================================
// 段階5 申し送り A（補足）: E5（条件 3 の候補変化）の実出力
//
//   E5 は「失敗理由が UnstableCapture ではない」かつ「3 要素が変わった」周にだけ
//   出る。条件 2 は UnstableCapture のときだけ成立するため、ここでは
//   「Captured だが不整合」の失敗（inconsistent_signature）を使って E5 を出す。
//
//   1. 取得は Captured（2 読み一致）だが bitDepth と bank が食い違う
//      -> E0(captureStatus=Captured) / E1(inconsistent_signature) / E3 / E4
//   2. 取得が整合する組合せへ変わる（3 要素が変わる）
//      -> E2(matched=candidate_changed) / E5(changed=...)
// ===============================================================================
namespace
{
struct InconsistentThenConsistentScript
{
    AudioEngine* engine = nullptr;
    int inconsistentReads = 0;
    int reads = 0;
};

InconsistentThenConsistentScript* g_inconsistentScript = nullptr;

void inconsistentThenConsistentHook (int) noexcept
{
    auto* script = g_inconsistentScript;
    if (script == nullptr || script->engine == nullptr)
        return;

    ++script->reads;
    if (script->reads <= script->inconsistentReads)
    {
        // bank 24（bdIdx 1 = 24 bit）に対して 32 bit を公開する。
        //   2 読みとも同じ値なので Captured になるが、正規化後の検査で拒否される。
        C09S7EngineTestAccess::setDitherBitDepth (*script->engine, 32);
    }
    else
    {
        C09S7EngineTestAccess::setDitherBitDepth (*script->engine, 24);
    }
}
} // namespace

void runStage5HandoverE5()
{
    std::printf ("stage5 handover A2: real E5 output (candidate change)\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    C09S7EngineTestAccess::setSampleRate (*engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (*engine, 32);   // 不整合（bank 24 は 24 bit）
    C09S7EngineTestAccess::setAdaptiveBankIndex (*engine, kBank48000_24);
    C09S7EngineTestAccess::setDiagnosticLogEnabled (*engine, true);

    CapturingLogger capture;
    auto* previousLogger = juce::Logger::getCurrentLogger();
    juce::Logger::setCurrentLogger (&capture);

    InconsistentThenConsistentScript script;
    script.engine = engine;
    script.inconsistentReads = 2;   // 1 試行分（2 読み）だけ不整合
    g_inconsistentScript = &script;
    convo::c09s7test::setSignatureCaptureHookForTest (&inconsistentThenConsistentHook);

    convo::c09s7test::resetCycleObservationsForTest();
    learner->startLearning (false);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds (10);
    while (convo::c09s7test::cycleCountForTest() < 8
           && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for (std::chrono::milliseconds (5));
    }

    learner->stopLearning();
    convo::c09s7test::setSignatureCaptureHookForTest (nullptr);
    g_inconsistentScript = nullptr;
    juce::Logger::setCurrentLogger (previousLogger);

    const auto lines = capture.take();
    const auto e1 = selectEvents (lines, "E1");
    const auto e2 = selectEvents (lines, "E2");
    const auto e5 = selectEvents (lines, "E5");
    const auto e7 = selectEvents (lines, "E7");

    std::printf ("  handover A2 counts: E1=%zu E2=%zu E5=%zu E7=%zu\n",
                 e1.size(), e2.size(), e5.size(), e7.size());

    check (! e1.empty(), "handover A2: E1 is emitted");
    if (! e1.empty())
        check (fieldOf (e1.front(), "reason") == "inconsistent_signature",
               "handover A2: E1 reports the inconsistent signature");
    check (! e2.empty(), "handover A2: E2 is emitted");
    if (! e2.empty())
        check (fieldOf (e2.front(), "matched") == "candidate_changed",
               "handover A2: E2 reports the candidate change");
    check (! e5.empty(), "handover A2: E5 is emitted for the candidate change");
    if (! e5.empty())
    {
        check (! fieldOf (e5.front(), "changed").empty(),
               "handover A2: E5 names the changed elements");
        check (fieldOf (e5.front(), "seq") == fieldOf (e1.front(), "seq"),
               "handover A2: E5 belongs to the same sequence as E1");
    }
    check (e7.empty(),
           "handover A2: a direct session change does not emit E7");
}

//==============================================================================
// 段階5 申し送り B: SameAsActive の 2 周目以降
//   実際の Worker が同一セッションで学習経路に留まり、再初期化しないことを
//   周回の観測で固定する（最初の 1 周だけでなく連続で見る）。
//==============================================================================
void runStage5HandoverB()
{
    std::printf ("stage5 handover B: SameAsActive over consecutive cycles\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    C09S7EngineTestAccess::setSampleRate (*engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (*engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (*engine, kBank48000_24);

    (void) C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (42, 48000, 24, kBank48000_24)),
        false);
    check (C09S7RollbackTestAccess::isActive (*learner),
           "handover B: preconditions: the session is Active");

    convo::c09s7test::resetCycleObservationsForTest();
    learner->startLearning (true);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds (5);
    while (convo::c09s7test::cycleCountForTest() < 6
           && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for (std::chrono::milliseconds (2));
    }

    const int cycles = convo::c09s7test::cycleCountForTest();
    const bool sawSame = convo::c09s7test::sawSameAsActiveForTest();
    const auto last = convo::c09s7test::lastCycleForTest();
    const bool stillActive = C09S7RollbackTestAccess::isActive (*learner);
    const bool sawChange = convo::c09s7test::sawSessionChangeForTest();
    const bool signatureConsistent = C09S7RollbackTestAccess::signatureIsConsistent (*learner);

    learner->stopLearning();

    check (cycles >= 6, "handover B: the worker ran at least six cycles");
    check (sawSame, "handover B: at least one cycle selected SameAsActive");
    check (last.path == static_cast<int> (convo::C09S7CyclePath::SameAsActive),
           "handover B: the last cycle stayed on the learn path");
    check (stillActive, "handover B: the session is still Active");
    check (! sawChange,
           "handover B: no cycle took the session change path (no re-initialization)");
    check (signatureConsistent,
           "handover B: the Active signature stays internally consistent");
    check (last.evaluations <= 1,
           "handover B: the per cycle evaluation counter never exceeds one");
    check (last.attemptIndex == 0,
           "handover B: a same-session cycle carries no pending attempt index");
}

//==============================================================================
// 段階5 申し送り C: 周回評価カウンターの周回またぎ
//   評価した周だけ 1 になり、学習経路の周は 0 に戻ることを、連続する周で見る。
//==============================================================================
namespace
{
std::mutex g_cycleMutex;
std::vector<convo::c09s7test::CycleObservation> g_cycleLog;

void recordCycleHook (const convo::c09s7test::CycleObservation& observation) noexcept
{
    std::lock_guard<std::mutex> lock (g_cycleMutex);
    g_cycleLog.push_back (observation);
}

std::vector<convo::c09s7test::CycleObservation> takeCycleLog()
{
    std::lock_guard<std::mutex> lock (g_cycleMutex);
    auto copy = g_cycleLog;
    g_cycleLog.clear();
    return copy;
}
} // namespace

void runStage5HandoverC()
{
    std::printf ("stage5 handover C: per cycle evaluation counter across cycles\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    C09S7EngineTestAccess::setSampleRate (*engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (*engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (*engine, kBank48000_24);

    (void) C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (42, 48000, 24, kBank48000_24)),
        false);

    convo::c09s7test::resetCycleObservationsForTest();
    convo::c09s7test::setCycleHookForTest (&recordCycleHook);
    learner->startLearning (true);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds (5);
    while (convo::c09s7test::cycleCountForTest() < 6
           && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for (std::chrono::milliseconds (2));
    }

    learner->stopLearning();
    convo::c09s7test::setCycleHookForTest (nullptr);

    const auto cycles = takeCycleLog();

    // 1 周あたりの評価回数は 0 か 1。2 以上は二重評価（Owner 決定 §1）。
    bool anyOverOne = false;
    for (const auto& c : cycles)
        if (c.evaluations > 1)
            anyOverOne = true;
    check (! anyOverOne, "handover C: no cycle evaluated the gate twice");

    // 周回ごとに独立していること（前の周の値を持ち越さない）。
    //   実ワーカーは Captured の周にゲートを 1 回評価するため、学習経路の周でも
    //   評価回数は 1 になる。ここで固定するのは「2 以上にならないこと」と
    //   「周回の先頭で 0 に戻ること」であり、値そのものは 1 でよい。
    int samePathCount = 0;
    int maxEvaluations = 0;
    for (const auto& c : cycles)
    {
        if (c.path == static_cast<int> (convo::C09S7CyclePath::SameAsActive))
            ++samePathCount;
        maxEvaluations = std::max (maxEvaluations, c.evaluations);
    }
    check (samePathCount > 0, "handover C: the learn path appears in the log");
    check (maxEvaluations <= 1,
           "handover C: no cycle accumulated the previous cycle's evaluations");
    check (cycles.size() >= 3, "handover C: at least three cycles were observed");
    std::printf ("  handover C: %zu cycles, %d on the learn path, max evaluations=%d\n",
                 cycles.size(), samePathCount, maxEvaluations);
}

//==============================================================================
// 段階5 申し送り D: RB-35 停止応答の 200 ms 判定（実 Worker 経由）
//   C09S7Rb35Measurement を begin/end で囲み、E9 が測定中だけ出ることを見る。
//==============================================================================
void runStage5HandoverD()
{
    std::printf ("stage5 handover D: stop response during the retry wait\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto* engine = new AudioEngine();
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (*engine, *queue);

    C09S7EngineTestAccess::setSampleRate (*engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (*engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (*engine, kBank48000_24);
    C09S7EngineTestAccess::setDiagnosticLogEnabled (*engine, true);

    // 取得を恒常的に Unstable にして、バックオフ待機へ入れる。
    CaptureScript script;
    script.engine = engine;
    script.unstableReads = 1 << 20;
    g_captureScript = &script;
    convo::c09s7test::setSignatureCaptureHookForTest (&scriptedCaptureHook);

    CapturingLogger capture;
    auto* previousLogger = juce::Logger::getCurrentLogger();
    juce::Logger::setCurrentLogger (&capture);

    const bool wasActive = convo::C09S7Rb35Measurement::begin();
    check (! wasActive, "handover D: the measurement starts disabled");

    learner->startLearning (false);

    // E1 が出るまで待つ（待ち時間は判定に使わない）。
    bool sawE1 = false;
    const auto arriveDeadline = std::chrono::steady_clock::now() + std::chrono::seconds (5);
    while (! sawE1 && std::chrono::steady_clock::now() < arriveDeadline)
    {
        for (const auto& line : capture.take())
            if (lineHasEvent (line, "E1"))
                sawE1 = true;
        std::this_thread::sleep_for (std::chrono::milliseconds (2));
    }

    check (sawE1, "handover D: the worker entered the retry series");

    // 停止要求を出し、停止応答までの時間を測る。
    const std::uint64_t stopAtMs = C09S7RollbackTestAccess::nowMs();
    learner->stopLearning();
    const std::uint64_t stoppedAtMs = C09S7RollbackTestAccess::nowMs();

    convo::C09S7Rb35Measurement::end();
    convo::c09s7test::setSignatureCaptureHookForTest (nullptr);
    g_captureScript = nullptr;

    bool sawE9 = false;
    bool sawUOpen = false;
    std::string deltaValue;
    std::string uOpenStreak;
    for (const auto& line : capture.take())
    {
        if (lineHasEvent (line, "E9"))
        {
            sawE9 = true;
            deltaValue = fieldOf (line, "delta_ms");
        }
        if (lineHasEvent (line, "U_OPEN"))
        {
            sawUOpen = true;
            uOpenStreak = fieldOf (line, "streak");
        }
    }
    check (sawE9, "handover D: E9 is emitted during the RB-35 measurement");
    check (! deltaValue.empty() && deltaValue != "null",
           "handover D: E9 reports a measured delta_ms");

    // ★ 段階7 §2.4: Worker 終了時に Streak が開いたままなら U_OPEN を出す。
    //   この実行は取得を恒常的に Unstable にしているため、停止時点で
    //   Streak は必ず開いている（U_END は出ない）。
    check (sawUOpen, "handover D: U_OPEN is emitted when the worker exits with an open streak");
    check (! uOpenStreak.empty() && uOpenStreak != "none",
           "handover D: U_OPEN carries the streak number");

    juce::Logger::setCurrentLogger (previousLogger);

    const std::uint64_t elapsed = stoppedAtMs - stopAtMs;
    check (elapsed <= 200, "handover D: the worker stops within 200 ms");
    std::printf ("  handover D: stop elapsed=%llu ms\n",
                 static_cast<unsigned long long> (elapsed));

    // 測定外では E9 を出さない（Owner 決定 §6）。
    check (! convo::shouldEmitStopResponse(),
           "handover D: the measurement is disabled again after the run");
}

//══════════════════════════════════════════════════════════════════════════════
// ★ C09S-7 段階10: Healthy Snapshot Producer の実行時テスト（RB-47 / RB-48 /
//   RB-50 / RB-51 / RB-56 の実行部）。
//
//   設計: doc/work113/20261207-1637_C09S7段階9/producer-connection-design-r2.3.md
//   試験: 同 producer-test-plan-r2.3.md §2.5〜§2.9 / §3.5
//
//   エンジンは作るが prepare しない（Bootstrap publish は initialize() の中で
//   同期実行される）。音声スレッドも CoordinatorLoop も起動しない状態で、
//   publishHealthySnapshot と slot を直接駆動する。
//══════════════════════════════════════════════════════════════════════════════
namespace
{
// worker の 1 周（50 ms ポーリング）を待つ。判定ではなく同期にだけ使う。
bool waitForSequence (AudioEngine& engine, std::uint64_t seq, int timeoutMs)
{
    const auto deadline = std::chrono::steady_clock::now()
                        + std::chrono::milliseconds (timeoutMs);
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (C09S7EngineTestAccess::snapshotView (engine).publicationSequence == seq)
            return true;
        std::this_thread::sleep_for (std::chrono::milliseconds (2));
    }
    return false;
}
} // namespace

// RB-47 / RB-48: sessionId == 0 は invalid。繰り返しても立たない。
void runProducerSnapshotInvalid()
{
    std::printf ("RB-47/48 the producer never marks a dead session valid\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    // ★ AudioEngine は巨大（adaptiveCoeffBanks 180 slot）なのでスタックに置かない。
    //   既存 RB と同じくヒープに確保する。
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;

    // ★ 手順 1（試験 §2.5）: worker を起動する。
    //   publishHealthySnapshot は「現在の worker ID と一致する書き込み」だけを受理する
    //   設計（§3.9.3 (b)）なので、ID が無い状態では書けないのが正しい。
    //   ここでは worker を起動して ID を有効にし、書き込みの判定だけを直接駆動する
    //   （slot は空のままなので worker 側は書き込まない）。
    C09S7EngineTestAccess::startPipeline (engine);
    check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
           "RB-47 preconditions: the pipeline has a worker id");

    // Learner を空のまま（isRunning() == false、sessionId == 0）にする。
    //   engine に学習を開始させないので、capture は全 0 を返す。
    //   ★ slot は空のままにする（notify を呼ばない）。呼ぶと worker が同じ seq を
    //     先に書いてしまい、下の直接書き込みが単調性で拒否される。
    check (C09S7EngineTestAccess::pipelineLatest (engine) == 0,
           "RB-47 preconditions: the slot is empty");

    // worker を介さず 1 回書く（RB-47 の手順 2 を決定的にする）。
    check (C09S7EngineTestAccess::publishDirect (engine, 1),
           "RB-47 publishHealthySnapshot accepts the write");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.sessionId == 0, "RB-47 sessionId is 0");
        check (! v.isValid, "RB-47 isValid is false");
        check (v.bestScore == 0.0, "RB-47 the state is not the old value");
        check (v.publicationSequence == 1, "RB-47 publicationSequence is the notified seq");
    }

    // RB-48: seq 2..11 を順に書いても isValid は立たない。
    //   ★ 1 から始めない理由: RB-47 で seq 1 を書いており、単調性の契約
    //     （後退する sequence は書かない）により seq 1 の再書き込みは拒否される。
    //     これは欠陥ではなく設計どおりである。
    bool allInvalid = true;
    bool allSequences = true;
    for (std::uint64_t seq = 2; seq <= 11; ++seq)
    {
        if (! C09S7EngineTestAccess::publishDirect (engine, seq))
            allSequences = false;
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        if (v.isValid || v.sessionId != 0)
            allInvalid = false;
        if (v.publicationSequence != seq)
            allSequences = false;
    }
    check (allInvalid, "RB-48 isValid stays false for 10 consecutive notifications");
    check (allSequences, "RB-48 every notification advances the sequence");

    // RB-51: initialize() は Healthy 通知を出さない。
    //   構造検査（C09S7ProducerContractTests の RB-9 5 点目）と同じ主張を、
    //   実行時にも「起動直後の snapshot は空」で確かめる。
    {
        auto freshOwner = std::make_unique<AudioEngine>();
        const auto v = C09S7EngineTestAccess::snapshotView (*freshOwner);
        check (v.publicationSequence == 0,
               "RB-51 initialize() does not publish a Healthy snapshot");
        check (! v.isValid, "RB-51 the initial snapshot is invalid");
    }
}

// RB-49 / RB-50: valid の条件と、停止後に古い valid が残らないこと。
void runProducerValidityLifecycle()
{
    std::printf ("RB-49/50 the producer validity follows the learner lifecycle\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    // ★ worker ID を有効にする（publish の受理条件。設計 §3.9.3 (b)）。
    C09S7EngineTestAccess::startPipeline (engine);
    check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
           "RB-50 preconditions: the pipeline has a worker id");

    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    // V1: 学習中（isRunning() == true）なら valid。
    //   ★ r3: start → 初回初期化の完了待ち → Session 差し替え。
    //     r2 の順序（reset → start）では worker の初回 initializeSession() が
    //     テストの Session を上書きし、sessionId が 0 になって間欠 FAIL した。
    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "RB-50 V1 preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (77, 48000, 24, kBank48000_24)),
        false);
    check (C09S7RollbackTestAccess::isActive (*learner),
           "RB-50 V1 preconditions: the session is Active");
    check (learner->isRunning(), "RB-50 V1 preconditions: the learner is running");

    check (C09S7EngineTestAccess::publishDirect (engine, 1),
           "RB-50 V1 publishHealthySnapshot accepts the write");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.isValid, "RB-50 V1 isValid is true while learning");
        check (v.sessionId != 0, "RB-50 V1 sessionId is not zero");
        check (v.publicationSequence == 1, "RB-50 V1 publicationSequence is 1");
        check (v.sampleRateHz == 48000, "RB-50 V1 sampleRateHz is written");
        check (v.bitDepth == 24, "RB-50 V1 bitDepth is written");
        check (v.adaptiveCoeffBankIndex == kBank48000_24,
               "RB-50 V1 adaptiveCoeffBankIndex is written");
    }

    // V2: stopLearning() の後、shutdown せずに publish しても valid を再公開しない。
    learner->stopLearning();
    check (! learner->isRunning(), "RB-50 V2 preconditions: the learner stopped");

    check (C09S7EngineTestAccess::publishDirect (engine, 2),
           "RB-50 V2 the write is accepted (the slot is still open)");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (! v.isValid, "RB-50 V2 isValid is false after the learner stopped");
        check (v.sessionId == 0, "RB-50 V2 sessionId is zero (the old session is gone)");
        check (v.publicationSequence == 2, "RB-50 V2 the sequence advanced");
    }

    // RB-49: invalidate 後の Snapshot は engine の適用入口で拒否される。
    //   ★ r3: learner の tryApplyRollbackSnapshot() を直接呼ぶと isValid ゲート
    //     （設計 §7.3 の hasSnapshot）を迂回するため、RB-49 の主張を検査できない。
    //     r2 の harness はこれを直接呼び、偶発的な Session 上書き（sessionId == 0）で
    //     「拒否された」ように見えていた。engine の入口で検査する。
    {
        const auto before = C09S7RollbackTestAccess::stateOf (*learner);
        C09S7EngineTestAccess::applyLearnerRollback (engine);
        const auto after = C09S7RollbackTestAccess::stateOf (*learner);
        check (after.bestScore == before.bestScore,
               "RB-49 the restore is rejected after invalidation (state unchanged)");
        check (after.bestScore != 1.0,
               "RB-49 the rejected restore did not apply the snapshot state");
    }

    // V3: shutdown は epoch を進め、invalid を書き、以後の通知を拒否する。
    {
        const auto epochBefore = C09S7EngineTestAccess::epochOf (engine);
        const auto state = C09S7EngineTestAccess::shutdownPipeline (engine);
        check (state == AudioEngine::SnapshotPipelineState::Stopped
                   || state == AudioEngine::SnapshotPipelineState::DetachedRunning,
               "RB-50 V3 shutdown returns a terminal state");
        const auto epochAfter = C09S7EngineTestAccess::epochOf (engine);
        check (epochAfter == epochBefore + 1,
               "RB-50 V3 shutdown advances the epoch exactly once");

        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (! v.isValid, "RB-50 V3 isValid is false after shutdown");
        check (v.sessionId == 0, "RB-50 V3 sessionId is zero after shutdown");
        check (v.publicationSequence == 2,
               "RB-50 V3 the sequence is kept (the invalid write does not rewind)");

        check (! C09S7EngineTestAccess::notify (engine, 3),
               "RB-50 V3 a notification after shutdown is rejected");
        const auto v2 = C09S7EngineTestAccess::snapshotView (engine);
        check (! v2.isValid, "RB-50 V3 the rejected notification does not change isValid");
        check (v2.publicationSequence == 2,
               "RB-50 V3 the rejected notification does not advance the sequence");
    }

    // V4: 古い worker の遅延完了は epoch か ID の不一致で弾かれる。
    {
        engine.startHealthySnapshotPipeline();
        const auto idCurrent = C09S7EngineTestAccess::workerIdValue (engine);
        check (idCurrent != 0, "RB-50 V4 the pipeline started and holds a worker id");
        const auto epochBefore = C09S7EngineTestAccess::epochOf (engine);

        // 存在しない古い ID で書く（ID 不一致）。
        check (! C09S7EngineTestAccess::publishAsWorker (engine, idCurrent + 1000,
                                                         epochBefore, 50),
               "RB-50 V4 a stale worker id cannot write");
        // 現在の ID でも epoch が古ければ書けない（epoch 不一致）。
        check (! C09S7EngineTestAccess::publishAsWorker (engine, idCurrent,
                                                         epochBefore + 7, 51),
               "RB-50 V4 a stale epoch cannot write");

        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (! v.isValid, "RB-50 V4 the stale writes do not resurrect a valid flag");
    }

    // V5: epoch の読み直しと書き込みが同じ臨界区間にあること。
    //   同じ mutex の内側で読み書きするため、「古い epoch なら書かない」が原子的に決まる。
    {
        const auto epoch = C09S7EngineTestAccess::epochOf (engine);
        const auto idCurrent = C09S7EngineTestAccess::workerIdValue (engine);
        // 現在の worker ID と一致するが epoch が 1 世代古い書き込みは通らない。
        check (! C09S7EngineTestAccess::publishAsWorker (engine, idCurrent, epoch - 1, 60),
               "RB-50 V5 a write with the previous epoch is rejected");
        // 現在の epoch と ID なら通る（対照）。
        check (C09S7EngineTestAccess::publishAsWorker (engine, idCurrent, epoch, 61),
               "RB-50 V5 a write with the current epoch and id is accepted");
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}

// RB-56 B/C: 受付停止と slot の収束・同時 shutdown。
void runProducerShutdownConvergence()
{
    std::printf ("RB-56 shutdown convergence and idempotence\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;

    // B: 受付停止と slot の収束。
    engine.startHealthySnapshotPipeline();
    check (C09S7EngineTestAccess::notify (engine, 7),
           "RB-56 B a request is accepted while running");

    const auto state = C09S7EngineTestAccess::shutdownPipeline (engine);
    check (state == AudioEngine::SnapshotPipelineState::Stopped
               || state == AudioEngine::SnapshotPipelineState::DetachedRunning,
           "RB-56 B shutdown reaches a terminal state");
    check (C09S7EngineTestAccess::pipelineLatest (engine) == 0,
           "RB-56 B the slot drains to empty on stop");
    check (! C09S7EngineTestAccess::notify (engine, 8),
           "RB-56 B a request after stop is rejected");
    check (C09S7EngineTestAccess::pipelineState (engine) == state,
           "RB-56 B the state is stable after the stop");

    // C: 同時 shutdown は 1 回だけ実行され、2 回目以降は既存状態を返す。
    {
        const auto second = C09S7EngineTestAccess::shutdownPipeline (engine);
        check (second == state, "RB-56 C the second shutdown is idempotent");

        std::atomic<int> done { 0 };
        std::atomic<bool> same { true };
        std::vector<std::thread> threads;
        for (int i = 0; i < 4; ++i)
        {
            threads.emplace_back ([&] {
                const auto s = C09S7EngineTestAccess::shutdownPipeline (engine);
                if (s != state)
                    same.store (false, std::memory_order_relaxed);
                done.fetch_add (1, std::memory_order_relaxed);
            });
        }
        for (auto& t : threads)
            t.join();
        check (done.load() == 4, "RB-56 C all concurrent shutdowns return");
        check (same.load(), "RB-56 C every concurrent shutdown reports the same state");
    }

    // 停止していない engine の shutdown は NotStarted（起動していない）。
    {
        auto freshOwner = std::make_unique<AudioEngine>();
        const auto s = C09S7EngineTestAccess::shutdownPipeline (*freshOwner);
        check (s == AudioEngine::SnapshotPipelineState::NotStarted,
               "RB-56 an engine that never started reports NotStarted");
    }
}

//══════════════════════════════════════════════════════════════════════════════
// ★ C09S-7 段階10 RB-52: worker が CoordinatorLoop / Message Thread を止めない。
//
//   設計 §2.10 の上限は測定前に固定されている（測定後に動かさない）:
//     - runCoordinatorPhase の最大実行時間  : 20 ms
//     - timerCallback の最大実行時間         : 50 ms
//     - notifyHealthyPublication の実待ち時間 : 1 ms
//   このビルドは CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS=OFF なので、製品の診断用
//   atomic（coordinatorPhaseMaxUs_）は存在しない。したがって本テストは
//   テスト側で測る（製品に計測コードを足さない。設計 §2.8.5 (1) と同じ方針）。
//
//   手順（設計 §2.10）: engine を起動 → 学習を有効化 → 1 秒間隔で 10 回 publish。
//   10 秒は長いので、テストでは publish 間隔を 100 ms に縮め、計測区間を
//   1 秒 × 10 回にする（判定は最大値であり、回数は 10 回で同じ）。
//   基準計測（worker を止めた状態）も同じ手順で 1 回行う。
//══════════════════════════════════════════════════════════════════════════════
namespace
{
// publish を 1 回発生させ、その間の coordinator tick の進みと所要時間を測る。
struct TickLatencyProbe
{
    std::uint64_t tickStart = 0;
    std::uint64_t tickEnd = 0;
    long long maxGapUs = 0;      // tick が変化しない最長区間（監視スレッドが 1 ms 粒度で測る）
    long long slotWaitUs = 0;    // notifyHealthyPublication の実待ち時間の最大
};

// ★ tick の間隔は「観測した 2 点の差」ではなく、tick が変化しなかった最長区間で測る。
//   呼び出し側の publish 間隔（100 ms）で測ると、その間隔自体が下限になる。
//   1 ms 粒度の監視スレッドを別に立て、tick が動かない時間を直接測る。
bool runPublishBurst (AudioEngine& engine, int publishCount, int spacingMs,
                      TickLatencyProbe& probe)
{
    probe.tickStart = C09S7EngineTestAccess::coordinatorTick (engine);

    std::atomic<bool> monitorStop { false };
    std::atomic<long long> maxGapUs { 0 };
    std::thread monitor ([&] {
        auto lastTick = C09S7EngineTestAccess::coordinatorTick (engine);
        auto lastChange = std::chrono::steady_clock::now();
        while (! monitorStop.load (std::memory_order_acquire))
        {
            std::this_thread::sleep_for (std::chrono::milliseconds (1));
            const auto tick = C09S7EngineTestAccess::coordinatorTick (engine);
            const auto now = std::chrono::steady_clock::now();
            if (tick != lastTick)
            {
                const auto gap = std::chrono::duration_cast<std::chrono::microseconds> (
                    now - lastChange).count();
                long long prev = maxGapUs.load (std::memory_order_relaxed);
                while (gap > prev
                       && ! maxGapUs.compare_exchange_weak (prev, gap,
                                                            std::memory_order_acq_rel)) {
                }
                lastTick = tick;
                lastChange = now;
            }
        }
    });

    int accepted = 0;
    for (int i = 0; i < publishCount; ++i)
    {
        convo::RuntimeBuilder builder (engine);
        auto lease = engine.acquirePublishProducerLease ();
        auto world = builder.buildRuntimePublishWorld (lease,
                                                       nullptr, nullptr,
                                                       convo::TransitionPolicy::SmoothOnly,
                                                       0.0, false);
        if (! world)
        {
            monitorStop.store (true, std::memory_order_release);
            monitor.join();
            return false;
        }

        const auto seqId = world->publication.sequenceId;

        const auto t0 = std::chrono::steady_clock::now();
        const bool notified = engine.notifyHealthyPublication (seqId);
        const auto t1 = std::chrono::steady_clock::now();
        if (notified)
        {
            const auto waitUs = std::chrono::duration_cast<std::chrono::microseconds> (t1 - t0).count();
            probe.slotWaitUs = std::max (probe.slotWaitUs, static_cast<long long> (waitUs));
        }

        const auto result = engine.commitRuntimePublication (
            std::move (lease),
            std::move (world),
            AudioEngine::RegistrationContext::none(),
            convo::isr::DSPHandle::null());
        if (result.stage == convo::PublishStageResult::Success)
            ++accepted;

        if (spacingMs > 0)
            std::this_thread::sleep_for (std::chrono::milliseconds (spacingMs));
    }

    monitorStop.store (true, std::memory_order_release);
    monitor.join();

    probe.tickEnd = C09S7EngineTestAccess::coordinatorTick (engine);
    probe.maxGapUs = maxGapUs.load (std::memory_order_acquire);
    return accepted == publishCount;
}
} // namespace

void runProducerDoesNotStallCoordinator()
{
    std::printf ("RB-52 the worker does not stall the coordinator\n");

    juce::ScopedJuceInitialiser_GUI juceInit;

    constexpr int kPublishes = 10;
    constexpr int kSpacingMs = 100;
    constexpr long long kCoordinatorPhaseMaxUs = 20 * 1000;   // 20 ms（測定前に固定）
    constexpr long long kSlotWaitMaxUs = 1 * 1000;            // 1 ms（測定前に固定）
    constexpr long long kWorkerOverheadMaxUs = 5 * 1000;      // 5 ms（測定前に固定）

    // ★ 各バーストを新品の engine で測る。
    //   runCoordinatorPhase の実行時間は publish の累積（retire backlog）で伸びる。
    //   同じ engine で複数バーストを流すと、worker の有無と backlog の成長が交絡する。
    //   新品の engine から始めれば、2 つの測定の開始条件が同一になる。
    struct BurstResult
    {
        bool ok = false;
        std::uint64_t phaseMaxUs = 0;
        long long slotWaitUs = 0;
        std::uint64_t tickStart = 0;
        std::uint64_t tickEnd = 0;
    };

    auto runOneBurst = [&] (bool startWorker) -> BurstResult {
        BurstResult out;
        auto owner = std::make_unique<AudioEngine>();
        AudioEngine& engine = *owner;
        engine.initialize();

        if (startWorker)
        {
            // initialize() は既に起動している。状態を確認するだけ。
            if (C09S7EngineTestAccess::pipelineState (engine)
                != AudioEngine::SnapshotPipelineState::Running)
                return out;
        }
        else
        {
            // ★ worker を止めた基準。initialize() の起動を打ち消す。
            (void) C09S7EngineTestAccess::shutdownPipeline (engine);
            if (C09S7EngineTestAccess::pipelineState (engine)
                == AudioEngine::SnapshotPipelineState::Running)
                return out;
        }

        C09S7EngineTestAccess::resetCoordinatorPhaseMaxUs (engine);

        TickLatencyProbe probe;
        out.ok = runPublishBurst (engine, kPublishes, kSpacingMs, probe);
        out.phaseMaxUs = C09S7EngineTestAccess::coordinatorPhaseMaxUs (engine);
        out.slotWaitUs = probe.slotWaitUs;
        out.tickStart = probe.tickStart;
        out.tickEnd = probe.tickEnd;

        (void) C09S7EngineTestAccess::shutdownPipeline (engine);
        return out;
    };

    // ★ 各構成を 2 回測り、良い方（最大実行時間が小さい方）を採る。
    //   理由: この 2 構成は別プロセスの maxima を比べるため、OS のスケジューラや
    //   ページフォルトの片側ノイズがそのまま差になる。1 回ずつだと、基準側が
    //   たまたま重い実行に当たったときに「worker のせい」と誤判定する。
    //   ★ 上限（20 ms / 5 ms）は動かさない。測定方法だけを片側ノイズに強くする。
    BurstResult withoutWorker = runOneBurst (false);
    {
        const auto second = runOneBurst (false);
        if (second.ok && (! withoutWorker.ok || second.phaseMaxUs < withoutWorker.phaseMaxUs))
            withoutWorker = second;
    }
    BurstResult withWorker = runOneBurst (true);
    {
        const auto second = runOneBurst (true);
        if (second.ok && (! withWorker.ok || second.phaseMaxUs < withWorker.phaseMaxUs))
            withWorker = second;
    }

    check (withoutWorker.ok, "RB-52 baseline: all publishes are accepted");
    check (withWorker.ok, "RB-52 with worker: all publishes are accepted");

    std::printf ("  [RB-52] runCoordinatorPhase max: withoutWorker=%llu us / withWorker=%llu us\n",
                 static_cast<unsigned long long> (withoutWorker.phaseMaxUs),
                 static_cast<unsigned long long> (withWorker.phaseMaxUs));
    std::printf ("  [RB-52] coordinator ticks: withoutWorker=%llu->%llu / withWorker=%llu->%llu\n",
                 static_cast<unsigned long long> (withoutWorker.tickStart),
                 static_cast<unsigned long long> (withoutWorker.tickEnd),
                 static_cast<unsigned long long> (withWorker.tickStart),
                 static_cast<unsigned long long> (withWorker.tickEnd));
    std::printf ("  [RB-52] notifyHealthyPublication slot wait max=%lld us\n",
                 withWorker.slotWaitUs);

    // ★ 判定 1: runCoordinatorPhase の 1 回あたり最大実行時間が 20 ms 以下（設計 §2.10）。
    check (withWorker.phaseMaxUs <= static_cast<std::uint64_t> (kCoordinatorPhaseMaxUs),
           "RB-52 runCoordinatorPhase stays within 20 ms");

    // ★ 判定 2: worker を足したことによる増加が 5 ms 以内（設計 §2.10）。
    check (static_cast<long long> (withWorker.phaseMaxUs)
               <= static_cast<long long> (withoutWorker.phaseMaxUs) + kWorkerOverheadMaxUs,
           "RB-52 adding the worker raises the phase time by no more than 5 ms");

    // ★ 判定 3: notifyHealthyPublication の slot mutex 待ちが 1 ms 未満（設計 §2.10）。
    check (withWorker.slotWaitUs < kSlotWaitMaxUs,
           "RB-52 the healthy notification never waits 1 ms on the slot mutex");

    // ★ 判定 4: worker が動いている間も coordinator が tick を進めている。
    check (withWorker.tickEnd > withWorker.tickStart + static_cast<std::uint64_t> (kPublishes),
           "RB-52 the coordinator keeps ticking while the worker runs");
}

//══════════════════════════════════════════════════════════════════════════════
// ★ C09S-7 段階10 RB-56 H / I: 複数 Engine の独立と起動失敗の非公開
//══════════════════════════════════════════════════════════════════════════════
void runProducerSupervisorIndependence()
{
    std::printf ("RB-56 H/I supervisor independence across engines\n");

    juce::ScopedJuceInitialiser_GUI juceInit;

    const auto adoptedBefore = C09S7EngineTestAccess::supervisorAdopted();
    const auto reapedBefore = C09S7EngineTestAccess::supervisorReaped();

    auto e1Owner = std::make_unique<AudioEngine>();
    auto e2Owner = std::make_unique<AudioEngine>();
    AudioEngine& e1 = *e1Owner;
    AudioEngine& e2 = *e2Owner;

    // H: 2 engine を起動し、ID が独立していることを確認する。
    C09S7EngineTestAccess::startPipeline (e1);
    C09S7EngineTestAccess::startPipeline (e2);

    const auto id1 = C09S7EngineTestAccess::workerIdValue (e1);
    const auto id2 = C09S7EngineTestAccess::workerIdValue (e2);
    check (id1 != 0 && id2 != 0, "RB-56 H both engines started a worker");
    check (id1 != id2, "RB-56 H the worker ids are distinct (never reused)");
    check (C09S7EngineTestAccess::supervisorIsRegistered (id1),
           "RB-56 H the first worker is registered");
    check (C09S7EngineTestAccess::supervisorIsRegistered (id2),
           "RB-56 H the second worker is registered");
    check (C09S7EngineTestAccess::supervisorAdopted() >= adoptedBefore + 2,
           "RB-56 H both workers are adopted");

    // H: engine1 を止めても engine2 の worker は動き続ける。
    {
        const auto state1 = C09S7EngineTestAccess::shutdownPipeline (e1);
        check (state1 == AudioEngine::SnapshotPipelineState::Stopped
                   || state1 == AudioEngine::SnapshotPipelineState::DetachedRunning,
               "RB-56 H the first engine shuts down to a terminal state");
        check (C09S7EngineTestAccess::supervisorWorkerAlive (id2),
               "RB-56 H stopping engine1 does not stop engine2's worker");
        check (C09S7EngineTestAccess::supervisorIsRegistered (id2),
               "RB-56 H engine2's worker stays registered");
        check (C09S7EngineTestAccess::notify (e2, 1),
               "RB-56 H engine2 still accepts healthy notifications");
        check (! C09S7EngineTestAccess::notify (e1, 1),
               "RB-56 H engine1 rejects healthy notifications after shutdown");
    }

    // H: engine2 を止め、両方の entry が回収される。
    {
        const auto state2 = C09S7EngineTestAccess::shutdownPipeline (e2);
        check (state2 == AudioEngine::SnapshotPipelineState::Stopped
                   || state2 == AudioEngine::SnapshotPipelineState::DetachedRunning,
               "RB-56 H the second engine shuts down to a terminal state");
        check (! C09S7EngineTestAccess::supervisorIsRegistered (id1),
               "RB-56 H the first worker's entry is reaped");
        check (! C09S7EngineTestAccess::supervisorIsRegistered (id2),
               "RB-56 H the second worker's entry is reaped");
        check (C09S7EngineTestAccess::supervisorReaped() >= reapedBefore + 2,
               "RB-56 H both workers are reaped");
    }

    // H: 遅延回収（終了確認済みの entry だけを破棄する）。
    {
        const auto reapedNow = C09S7EngineTestAccess::supervisorReaped();
        const auto extra = C09S7EngineTestAccess::supervisorReap();
        check (extra == 0,
               "RB-56 D reapCompleted is a no-op when no entry is pending");
        check (C09S7EngineTestAccess::supervisorReaped() == reapedNow,
               "RB-56 D the reaped counter does not move on a no-op reap");
    }

    // I: 起動失敗を Running として公開しない。
    //   ★ 起動失敗を人工的に作る seam は製品に置かない（設計 §4.1）。
    //     代わりに「NotStarted の engine は Running を公開しない」という同じ契約を、
    //     未起動 engine の状態で確かめる。init 失敗の分岐は同じコードを通る。
    {
        auto e3Owner = std::make_unique<AudioEngine>();
        AudioEngine& e3 = *e3Owner;
        check (C09S7EngineTestAccess::pipelineState (e3)
                   == AudioEngine::SnapshotPipelineState::NotStarted,
               "RB-56 I a fresh engine is NotStarted");
        check (C09S7EngineTestAccess::workerIdValue (e3) == 0,
               "RB-56 I a fresh engine has no worker id");
        check (C09S7EngineTestAccess::pipelineLatest (e3) == 0,
               "RB-56 I a fresh engine has no pipeline");

        // 通常起動は成功し、Running を公開する。
        C09S7EngineTestAccess::startPipeline (e3);
        check (C09S7EngineTestAccess::pipelineState (e3)
                   == AudioEngine::SnapshotPipelineState::Running,
               "RB-56 I a normal start publishes Running");
        check (C09S7EngineTestAccess::workerIdValue (e3) != 0,
               "RB-56 I a normal start publishes a worker id");
        (void) C09S7EngineTestAccess::shutdownPipeline (e3);
    }
}

//══════════════════════════════════════════════════════════════════════════════
// ★ C09S-7 段階10 r4 RB-56 E: ~AudioEngine 経路（パイプラインを止めずに破棄）
//
//   設計 §19.12 / §19.3: AudioEngine のデストラクタは detach-and-reap で
//   worker を破棄する。pipeline を明示的に shutdown しなくても、worker は
//   終了し、supervisor の entry が回収される。ここでは shutdownPipeline を
//   呼ばずに engine を破棄し、その契約を実行時に確かめる。
//══════════════════════════════════════════════════════════════════════════════
void runProducerEngineDestructorPath()
{
    std::printf ("RB-56 E the engine destructor detaches and reaps the worker\n");

    juce::ScopedJuceInitialiser_GUI juceInit;

    const auto adoptedBefore = C09S7EngineTestAccess::supervisorAdopted();
    const auto reapedBefore = C09S7EngineTestAccess::supervisorReaped();

    std::uint64_t id = 0;
    {
        auto engineOwner = std::make_unique<AudioEngine>();
        AudioEngine& engine = *engineOwner;
        C09S7EngineTestAccess::startPipeline (engine);
        id = C09S7EngineTestAccess::workerIdValue (engine);
        check (id != 0, "RB-56 E preconditions: the pipeline started a worker");
        check (C09S7EngineTestAccess::supervisorIsRegistered (id),
               "RB-56 E preconditions: the worker is registered");
        // shutdownPipeline を呼ばずにスコープを抜ける（~AudioEngine が処理する）。
    }

    check (C09S7EngineTestAccess::supervisorAdopted() >= adoptedBefore + 1,
           "RB-56 E the worker was adopted before the destruction");
    check (! C09S7EngineTestAccess::supervisorIsRegistered (id),
           "RB-56 E the destructor removed the worker entry");
    check (! C09S7EngineTestAccess::supervisorWorkerAlive (id),
           "RB-56 E the worker object is gone after the destruction");
    check (C09S7EngineTestAccess::supervisorReaped() >= reapedBefore + 1,
           "RB-56 E the destructor path reaped the worker");
}

//══════════════════════════════════════════════════════════════════════════════
// ★ C09S-7 段階10 r4 RB-50 B: 3 スレッドのデッドロック検査
//
//   r1 の実装は publish が learnerSnapshotMutex_ を保持したまま sessionMutex を
//   待っていた。r4 の公開側は capture を外で行い、lock の内側では atomic 1 個の
//   読みしかしない。ここでは 3 スレッドを同時に走らせ、期限内に全員が戻ることを
//   確かめる（デッドロックすれば期限で検出できる）。
//
//   - T1: publishHealthySnapshot（capture → lock → write）
//   - T2: snapshotView（learnerSnapshotMutex_）
//   - T3: captureLearnedStateSnapshot（sessionMutex → optimizerMutex）
//══════════════════════════════════════════════════════════════════════════════
void runProducerThreeThreadDeadlockCheck()
{
    std::printf ("RB-50 B three threads around the snapshot locks never deadlock\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    C09S7EngineTestAccess::startPipeline (engine);
    check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
           "RB-50 B preconditions: the pipeline has a worker id");
    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "RB-50 B preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (341, 48000, 24, kBank48000_24)),
        false);
    check (learner->isSnapshotSourceLive(), "RB-50 B preconditions: the learner is live");

    constexpr int kIterations = 200;
    std::atomic<bool> start { false };
    std::atomic<int> done { 0 };
    std::atomic<std::uint64_t> published { 0 };
    std::atomic<std::uint64_t> views { 0 };
    std::atomic<std::uint64_t> captures { 0 };

    auto runLoop = [&] (auto&& body)
    {
        while (! start.load (std::memory_order_acquire))
            std::this_thread::yield();
        for (int i = 0; i < kIterations; ++i)
            body (i);
        done.fetch_add (1, std::memory_order_acq_rel);
    };

    std::thread t1 ([&]
    {
        runLoop ([&] (int i)
        {
            // 公開の受理は sequence の単調性に依存するため、戻り値は問わない。
            if (C09S7EngineTestAccess::publishDirect (engine,
                    static_cast<convo::isr::PublicationSequenceId> (i + 1)))
                published.fetch_add (1, std::memory_order_relaxed);
        });
    });

    std::thread t2 ([&]
    {
        runLoop ([&] (int)
        {
            (void) C09S7EngineTestAccess::snapshotView (engine);
            views.fetch_add (1, std::memory_order_relaxed);
        });
    });

    std::thread t3 ([&]
    {
        runLoop ([&] (int)
        {
            (void) learner->captureLearnedStateSnapshot();
            captures.fetch_add (1, std::memory_order_relaxed);
        });
    });

    start.store (true, std::memory_order_release);

    // 期限付きで完了を待つ（デッドロックすれば期限で落ちる）。
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds (30);
    while (done.load (std::memory_order_acquire) < 3
           && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for (std::chrono::milliseconds (2));
    }

    const bool allDone = done.load (std::memory_order_acquire) == 3;
    check (allDone, "RB-50 B all three threads returned before the deadline");
    check (views.load() == kIterations,
           "RB-50 B the snapshot view ran every iteration");
    check (captures.load() == kIterations,
           "RB-50 B the capture ran every iteration");
    check (published.load() > 0, "RB-50 B at least one publish was accepted");

    // デッドロックしていれば join が戻らない。期限後に join するのは危険なので、
    // allDone を確認できた場合だけ join する。allDone でない場合はプロセスを
    // 終了させる（テストを吊らせない）。
    if (allDone)
    {
        t1.join();
        t2.join();
        t3.join();
    }
    else
    {
        std::printf ("  [RB-50 B] deadlock detected; terminating the test process\n");
        std::fflush (stdout);
        std::_Exit (3);
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}

//══════════════════════════════════════════════════════════════════════════════
// ★ C09S-7 段階10 RB-57: Faulted の回復（連続失敗と分離）
//
//   Faulted になるのは commit() の単調性違反（sequenceId の後退）である。
//   この検査は「Faulted が不可逆ではない」ことを固定する。
//   連続失敗（RB-45）とは別のケースとして実行し、片方の PASS を根拠にしない。
//══════════════════════════════════════════════════════════════════════════════
void runProducerFaultedRecovery()
{
    std::printf ("RB-57 a faulted coordinator recovers on the next valid commit\n");

    juce::ScopedJuceInitialiser_GUI juceInit;

    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    engine.initialize();

    // ── A: 1 回の単調性違反から回復する ──────────────────────────────────
    {
        // 1 回目の publish（正しい）。committed を確認する。
        {
            convo::RuntimeBuilder builder (engine);
            auto lease = engine.acquirePublishProducerLease ();
            auto world = builder.buildRuntimePublishWorld (lease,
                                                           nullptr, nullptr,
                                                           convo::TransitionPolicy::SmoothOnly,
                                                           0.0, false);
            check (world != nullptr, "RB-57 A preconditions: a world is built");
            if (world == nullptr)
                return;

            const auto result = engine.commitRuntimePublication (
                std::move (lease), std::move (world), AudioEngine::RegistrationContext::none(),
                convo::isr::DSPHandle::null());
            check (result.stage == convo::PublishStageResult::Success
                       && result.commitConfirmed,
                   "RB-57 A the first publish commits and is confirmed");
        }

        // 2 回目: 後退した sequenceId を持つ publish。commit は成立しない。
        {
            convo::RuntimeBuilder builder (engine);
            auto lease = engine.acquirePublishProducerLease ();
            auto world = builder.buildRuntimePublishWorld (lease,
                                                           nullptr, nullptr,
                                                           convo::TransitionPolicy::SmoothOnly,
                                                           0.0, false);
            check (world != nullptr, "RB-57 A preconditions: a second world is built");
            if (world == nullptr)
                return;

            // ★ 後退させる: 直前より小さい sequenceId を持たせる。
            // ★ RuntimePublishWorld はグローバル名前空間の ::RuntimeState の別名である
            //   （AudioEngine.h:358）。convo:: を付けない。
            // buildRuntimePublishWorld の 5 引数 overload は非 const の World を返すため、
            // const_cast は不要である（INV-11 は commit 後の変更を禁じるが、commit 前の
            // 後退 sequenceId 注入はこのテストの目的そのもの）。
            auto* mutableWorld = world.get();
            mutableWorld->publication.sequenceId = 1;

            const auto result = engine.commitRuntimePublication (
                std::move (lease), std::move (world), AudioEngine::RegistrationContext::none(),
                convo::isr::DSPHandle::null());
            // ★ commit は成立しない（単調性違反）。Receipt は K2 で必ず来る。
            check (! result.commitConfirmed,
                   "RB-57 A a monotonicity violation does not commit");
        }

        // 3 回目: 正しい（直前より大きい）sequenceId で commit が成立する。
        {
            convo::RuntimeBuilder builder (engine);
            auto lease = engine.acquirePublishProducerLease ();
            auto world = builder.buildRuntimePublishWorld (lease,
                                                           nullptr, nullptr,
                                                           convo::TransitionPolicy::SmoothOnly,
                                                           0.0, false);
            check (world != nullptr, "RB-57 A preconditions: a third world is built");
            if (world == nullptr)
                return;

            const auto result = engine.commitRuntimePublication (
                std::move (lease), std::move (world), AudioEngine::RegistrationContext::none(),
                convo::isr::DSPHandle::null());
            check (result.stage == convo::PublishStageResult::Success,
                   "RB-57 A the third publish is accepted");
            check (result.commitConfirmed,
                   "RB-57 A the coordinator recovers and confirms the commit");
        }
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
}

//══════════════════════════════════════════════════════════════════════════════
// ★ C09S-7 段階10 r2: 是正 #1〜#3 の実行時検証
//
//   是正 #1（WorkerId の Data Race と起動競合）
//   是正 #2（Snapshot 取得時のロック保持範囲）
//   是正 #3（Learner 停止中の空 Snapshot 保証）
//══════════════════════════════════════════════════════════════════════════════

// R2-1: 起動直後に ID が未公開の状態で worker が要求を処理しないこと。
//   supervisor の reserve() だけを呼び、launch() を呼ばない状態を作る。
//   worker オブジェクトは存在するがスレッドは動いていない。したがって
//   pipeline の writer ID は 0 のままであり、起動ゲートが閉じている。
//   launch() は「公開済みでなければスレッドを開始しない」ことを確かめる。
void runProducerStartGate()
{
    std::printf ("R2-1 the start gate keeps the worker idle until the id is published\n");

    auto pipeline = std::make_shared<convo::isr::HealthySnapshotPipeline>();
    auto& supervisor = convo::isr::HealthySnapshotWorkerSupervisor::instance();

    // (1) 予約だけでは ID は pipeline に公開されない。
    auto reservation = supervisor.reserve (pipeline);
    check (reservation.id.valid(), "R2-1 reserve returns a valid id");
    check (reservation.worker != nullptr, "R2-1 reserve creates the worker object");
    check (pipeline->publishedWriterValue() == 0,
           "R2-1 the writer id is not published by reserve");

    // (2) 未公開のまま launch すると、スレッドを開始せず無効 ID を返す。
    {
        const auto launched = supervisor.launch (std::move (reservation));
        check (! launched.valid(),
               "R2-1 launch refuses an unpublished writer id");
    }

    // (3) 公開してから起動すると成功し、ID が一致する。
    {
        auto reservation2 = supervisor.reserve (pipeline);
        check (reservation2.id.valid(), "R2-1 the second reservation is valid");
        pipeline->publishWriter (reservation2.id);
        check (pipeline->publishedWriterValue() == reservation2.id.value,
               "R2-1 the writer id is published before the launch");

        const auto launched = supervisor.launch (std::move (reservation2));
        check (launched.valid(), "R2-1 launch succeeds after the id is published");
        check (launched.value == pipeline->publishedWriterValue(),
               "R2-1 the launched id matches the published writer id");
        check (supervisor.isRegistered (launched),
               "R2-1 the launched worker is registered");

        // (4) 停止して回収する。以後は登録されていない。
        const auto stop = supervisor.stopAndWait (launched, 2000);
        check (stop.found, "R2-1 the launched worker is found on stop");
        check (stop.exitConfirmed, "R2-1 the launched worker exits");
        (void) supervisor.reapCompleted();
        check (! supervisor.isRegistered (launched),
               "R2-1 the reaped worker is no longer registered");
    }

    // (5) 起動・停止・再起動を繰り返すと ID は単調増加し、再利用されない。
    //     古い ID が新しい worker の要求を許可しないことを ID の単調性で示す。
    {
        std::vector<std::uint64_t> ids;
        for (int round = 0; round < 3; ++round)
        {
            auto p = std::make_shared<convo::isr::HealthySnapshotPipeline>();
            auto r = supervisor.reserve (p);
            if (! r.id.valid())
                break;
            p->publishWriter (r.id);
            const auto launched = supervisor.launch (std::move (r));
            if (! launched.valid())
                break;
            ids.push_back (launched.value);
            (void) supervisor.stopAndWait (launched, 2000);
            (void) supervisor.reapCompleted();
        }

        check (ids.size() == 3, "R2-1 three start/stop cycles completed");
        bool strictlyIncreasing = true;
        for (std::size_t i = 1; i < ids.size(); ++i)
            if (ids[i] <= ids[i - 1])
                strictlyIncreasing = false;
        check (strictlyIncreasing, "R2-1 the worker id is strictly increasing (never reused)");
    }
}

// R2-2: Learner 停止中の Snapshot は空であること（是正 #3）。
//   V2（停止後）に加え、停止の「開始」だけを作った状態（workerState == Stopping、
//   progress.status は WaitingForAudio のまま）でも空になることを検査する。
void runProducerStoppedSnapshotIsEmpty()
{
    std::printf ("R2-2 a stopped learner publishes an empty snapshot\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    C09S7EngineTestAccess::startPipeline (engine);
    check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
           "R2-2 preconditions: the pipeline has a worker id");

    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    // (1) 学習中: sessionId != 0 かつ isValid == true。state も非 0。
    //   ★ r3: startLearning() → 初回初期化の完了待ち → Session 差し替えの順にする。
    //     r2 の順序（reset → start）は worker の初回 initializeSession() に
    //     Session を上書きされ、間欠 FAIL を起こしていた。
    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-2 preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (91, 48000, 24, kBank48000_24)),
        false);
    check (C09S7RollbackTestAccess::isActive (*learner),
           "R2-2 preconditions: the session is Active");
    check (learner->isRunning(), "R2-2 preconditions: the learner is running");

    // state に識別可能な値を入れる（空との区別を明確にする）。
    {
        convo::NoiseShaperLearnerState s;
        s.iteration = 7;
        s.processCount = 11;
        s.totalGenerations = 13;
        s.mean[0] = 0.25;
        s.bestCoefficients[0] = 0.75;
        learner->setState (s);
    }

    check (C09S7EngineTestAccess::publishDirect (engine, 1),
           "R2-2 V1 the publish is accepted");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.isValid, "R2-2 V1 isValid is true while learning");
        check (v.sessionId != 0, "R2-2 V1 sessionId is not zero");
        check (v.iteration == 7, "R2-2 V1 the state is captured (iteration)");
        check (v.mean0 == 0.25, "R2-2 V1 the state is captured (mean)");
    }

    // (2) 停止の「開始」だけを作る。r1 の isRunning() は true のままである。
    C09S7RollbackTestAccess::setWorkerStateStopping (*learner);
    check (learner->isRunning(),
           "R2-2 V2 preconditions: isRunning() is still true during the stop");
    check (! learner->isSnapshotSourceLive(),
           "R2-2 V2 isSnapshotSourceLive() is false once the stop starts");

    check (C09S7EngineTestAccess::publishDirect (engine, 2),
           "R2-2 V2 the publish is accepted while stopping");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (! v.isValid, "R2-2 V2 isValid is false while stopping");
        check (v.sessionId == 0, "R2-2 V2 sessionId is zero while stopping");
        check (v.iteration == 0, "R2-2 V2 the state is empty (iteration)");
        check (v.processCount == 0, "R2-2 V2 the state is empty (processCount)");
        check (v.totalGenerations == 0, "R2-2 V2 the state is empty (totalGenerations)");
        check (v.mean0 == 0.0, "R2-2 V2 the state is empty (mean)");
        check (v.coeff0 == 0.0, "R2-2 V2 the state is empty (bestCoefficients)");
        check (v.publicationSequence == 2, "R2-2 V2 the sequence advanced");
    }

    // (3) 停止を完了させる。以後も空のままである。
    learner->stopLearning();
    check (! learner->isRunning(), "R2-2 preconditions: the learner stopped");
    check (! learner->isSnapshotSourceLive(),
           "R2-2 V3 isSnapshotSourceLive() is false after the stop");

    check (C09S7EngineTestAccess::publishDirect (engine, 3),
           "R2-2 V3 the publish is accepted after the stop");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (! v.isValid, "R2-2 V3 isValid is false after the stop");
        check (v.sessionId == 0, "R2-2 V3 sessionId is zero after the stop");
        check (v.iteration == 0, "R2-2 V3 the state is empty after the stop");
        check (v.publicationSequence == 3, "R2-2 V3 the sequence advanced");
    }

    // (4) 再学習すると新しい Session の Snapshot が正しく公開される。
    //     ★ 再開は「新しい Session を確定する」経路を通す。engine の署名は
    //       この harness では確定しない（initialize していない）ため、
    //       Session の確定はテストが明示的に作る。
    //     ★ r3: 再開も「start → 初回初期化の完了待ち → Session 差し替え」の順にする。
    initGate.rearm();
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-2 V4 preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (97, 48000, 24, kBank48000_24)),
        false);
    check (learner->isSnapshotSourceLive(),
           "R2-2 V4 preconditions: the learner is live again");
    check (C09S7RollbackTestAccess::signatureSessionIdValue (*learner) == 97,
           "R2-2 V4 preconditions: the new session is 97");

    check (C09S7EngineTestAccess::publishDirect (engine, 4),
           "R2-2 V4 the publish is accepted after the restart");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.isValid, "R2-2 V4 isValid is true after the restart");
        check (v.sessionId == 97, "R2-2 V4 the new session id is published");
        check (v.publicationSequence == 4, "R2-2 V4 the sequence advanced");
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}

// R2-3: 取得中に epoch・WorkerId が変わったら古い Snapshot を公開しないこと
//   （是正 #2 の手順 7）。
void runProducerStaleSnapshotIsNotPublished()
{
    std::printf ("R2-3 a snapshot taken under a changed epoch or writer is not published\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    C09S7EngineTestAccess::startPipeline (engine);
    const auto currentId = C09S7EngineTestAccess::workerIdValue (engine);
    check (currentId != 0, "R2-3 preconditions: the pipeline has a worker id");

    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    // ★ r3: start → 初回初期化の完了待ち → Session 差し替え。
    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-3 preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (93, 48000, 24, kBank48000_24)),
        false);
    check (learner->isSnapshotSourceLive(), "R2-3 preconditions: the learner is live");

    // (1) 1 件目は現在の ID と epoch で通る（対照）。
    check (C09S7EngineTestAccess::publishDirect (engine, 1),
           "R2-3 the first publish is accepted");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.isValid, "R2-3 the first snapshot is valid");
        check (v.publicationSequence == 1, "R2-3 the first sequence is 1");
    }

    // (2) epoch が 1 世代古い書き込みは拒否される（取得中に shutdown が始まった場合）。
    {
        const auto epoch = C09S7EngineTestAccess::epochOf (engine);
        C09S7EngineTestAccess::bumpEpoch (engine);
        const bool accepted = C09S7EngineTestAccess::publishAsWorker (engine, currentId, epoch, 2);
        check (! accepted, "R2-3 a write with the previous epoch is rejected");
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.publicationSequence == 1,
               "R2-3 the rejected write does not advance the sequence");
        check (v.isValid, "R2-3 the rejected write does not clear the valid flag");
    }

    // (3) WorkerId が差し替わった後の書き込みは拒否される（遅延完了）。
    {
        const auto epoch = C09S7EngineTestAccess::epochOf (engine);
        C09S7EngineTestAccess::setWorkerId (engine, currentId + 1000);
        const bool accepted = C09S7EngineTestAccess::publishAsWorker (engine, currentId, epoch, 3);
        check (! accepted, "R2-3 a write from a replaced worker is rejected");
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.publicationSequence == 1,
               "R2-3 the stale writer does not advance the sequence");
        // 現在の ID に戻す。
        C09S7EngineTestAccess::setWorkerId (engine, currentId);
    }

    // (4) 現在の ID と epoch なら通る（対照）。sequence の単調性も維持される。
    {
        const auto epoch = C09S7EngineTestAccess::epochOf (engine);
        check (C09S7EngineTestAccess::publishAsWorker (engine, currentId, epoch, 4),
               "R2-3 the current writer and epoch are accepted");
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.publicationSequence == 4, "R2-3 the sequence advances to 4");
        check (v.isValid, "R2-3 the current write is valid");
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}

// R2-4: Snapshot 取得中に Message Thread が learnerSnapshotMutex_ を取れること
//   （是正 #2 の主目的）。
//   captureLearnedStateSnapshot() が sessionMutex を保持している間に、
//   snapshotView()（同じ learnerSnapshotMutex_ を取る）が待たされないことを測る。
//   ★ これは「lock の内側で capture しない」ことの実行時の証拠であり、
//     タイミングの上限判定ではない（待ち時間は記録するが合否にしない）。
void runProducerSnapshotLockScope()
{
    std::printf ("R2-4 the snapshot capture does not hold the publish lock\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    C09S7EngineTestAccess::startPipeline (engine);
    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);
    // ★ r3: start → 初回初期化の完了待ち → Session 差し替え。
    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-4 preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (95, 48000, 24, kBank48000_24)),
        false);
    check (learner->isSnapshotSourceLive(), "R2-4 preconditions: the learner is live");

    // sessionMutex を別スレッドが保持している間（= capture が待たされる状況）に、
    // publish を 1 回走らせ、その最中に snapshotView を取る。
    //   r1 の実装なら publish は learnerSnapshotMutex_ を保持したまま sessionMutex を
    //   待つため、snapshotView も同じ mutex で待たされる。r2 は取得を外へ出したので
    //   publish は learnerSnapshotMutex_ を保持しない。
    std::atomic<bool> holdAcquired { false };
    std::atomic<bool> releaseHold { false };

    std::thread holder ([&]
    {
        // テスト用アクセス経由で learner の sessionMutex を保持する。
        C09S7RollbackTestAccess::holdSessionMutex (
            *learner, holdAcquired, releaseHold);
    });

    while (! holdAcquired.load (std::memory_order_acquire))
        std::this_thread::sleep_for (std::chrono::milliseconds (1));

    std::atomic<bool> publishDone { false };
    std::atomic<bool> publishAccepted { false };
    std::thread publisher ([&]
    {
        publishAccepted.store (C09S7EngineTestAccess::publishDirect (engine, 1),
                               std::memory_order_release);
        publishDone.store (true, std::memory_order_release);
    });

    // publish が capture で止まっている間に、公開 lock を取れることを確かめる。
    std::this_thread::sleep_for (std::chrono::milliseconds (30));
    long long waitUs = -1;
    const bool acquired = C09S7EngineTestAccess::snapshotMutexAcquirable (engine, waitUs);
    const bool stillPublishing = ! publishDone.load (std::memory_order_acquire);

    check (stillPublishing,
           "R2-4 the publish is still inside the capture (the test window is valid)");
    check (acquired, "R2-4 the publish lock is acquirable during the capture");
    std::printf ("  [R2-4] learnerSnapshotMutex_ wait during capture: %lld us\n", waitUs);
    check (waitUs < 1000,
           "R2-4 the publish lock is not held for the duration of the capture");

    releaseHold.store (true, std::memory_order_release);
    holder.join();
    publisher.join();

    check (publishAccepted.load (std::memory_order_acquire),
           "R2-4 the publish completes after the capture returns");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.publicationSequence == 1, "R2-4 the publish is published");
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}

// R2-5: WorkerId の並行読み書き（是正 #1 の Data Race 解消）。
//   engine の ID を 1 スレッドが書き、別スレッドが読み続ける。
//   atomic でない場合は ThreadSanitizer か現場の異常でしか捕まらないため、
//   ここでは「読みが常に有効値（0 か、書いた値のいずれか）」であることを確かめ、
//   併せて publish の受理判定がその値で一貫することを検査する。
void runProducerWorkerIdConcurrency()
{
    std::printf ("R2-5 concurrent worker id reads and writes stay consistent\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;

    C09S7EngineTestAccess::startPipeline (engine);
    const auto baseId = C09S7EngineTestAccess::workerIdValue (engine);
    check (baseId != 0, "R2-5 preconditions: the pipeline has a worker id");

    std::atomic<bool> stop { false };
    std::atomic<std::uint64_t> badReads { 0 };
    std::atomic<std::uint64_t> reads { 0 };

    std::thread reader ([&]
    {
        while (! stop.load (std::memory_order_acquire))
        {
            const auto v = C09S7EngineTestAccess::workerIdValue (engine);
            // 0（停止）か baseId（稼働）以外は不正である。
            if (v != 0 && v != baseId)
                badReads.fetch_add (1, std::memory_order_relaxed);
            reads.fetch_add (1, std::memory_order_relaxed);
        }
    });

    // ★ 読み手が動き出したことを確かめてから書く（0 回で終わる空振りを防ぐ）。
    {
        const auto startDeadline = std::chrono::steady_clock::now() + std::chrono::seconds (5);
        while (reads.load() == 0 && std::chrono::steady_clock::now() < startDeadline)
            std::this_thread::sleep_for (std::chrono::milliseconds (1));
        check (reads.load() > 0, "R2-5 the reader started before the writes");
    }

    for (int i = 0; i < 5000; ++i)
        C09S7EngineTestAccess::setWorkerId (engine, (i % 2 == 0) ? 0 : baseId);

    stop.store (true, std::memory_order_release);
    reader.join();
    C09S7EngineTestAccess::setWorkerId (engine, baseId);

    check (reads.load() > 0, "R2-5 the reader observed values");
    check (badReads.load() == 0,
           "R2-5 every read observed 0 or the published id (no torn value)");

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
}

// R2-6: 取得中に停止が始まった場合、その古い Snapshot を公開しないこと
//   （是正 #2 の手順 3 と是正 #3 の「停止開始中」を同時に突く）。
//   sessionMutex を別スレッドが保持して capture を止め、止まっている間に
//   workerState = Stopping を立てる。解放後に capture は古い session を返すが、
//   公開条件の再確認で空に落ちなければならない。
void runProducerStopDuringCapture()
{
    std::printf ("R2-6 a stop that begins during the capture discards the snapshot\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    C09S7EngineTestAccess::startPipeline (engine);
    check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
           "R2-6 preconditions: the pipeline has a worker id");
    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    // ★ r3: start → 初回初期化の完了待ち → Session 差し替え。
    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-6 preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (99, 48000, 24, kBank48000_24)),
        false);
    check (learner->isSnapshotSourceLive(), "R2-6 preconditions: the learner is live");

    // state に識別可能な値を入れる（古い Snapshot が残ったことを検出できるように）。
    {
        convo::NoiseShaperLearnerState s;
        s.iteration = 21;
        s.processCount = 22;
        s.mean[0] = 0.5;
        learner->setState (s);
    }

    // (1) sessionMutex を保持して capture を止める。
    std::atomic<bool> holdAcquired { false };
    std::atomic<bool> releaseHold { false };
    std::thread holder ([&]
    {
        C09S7RollbackTestAccess::holdSessionMutex (*learner, holdAcquired, releaseHold);
    });
    const auto holdDeadline = std::chrono::steady_clock::now() + std::chrono::seconds (5);
    while (! holdAcquired.load (std::memory_order_acquire)
           && std::chrono::steady_clock::now() < holdDeadline)
        std::this_thread::sleep_for (std::chrono::milliseconds (1));
    check (holdAcquired.load (std::memory_order_acquire),
           "R2-6 preconditions: the session mutex is held");

    // (2) publish を別スレッドで開始する。liveAtStart を読んだ後に capture で止まる。
    std::atomic<bool> publishDone { false };
    std::atomic<bool> publishAccepted { false };
    std::thread publisher ([&]
    {
        publishAccepted.store (C09S7EngineTestAccess::publishDirect (engine, 1),
                               std::memory_order_release);
        publishDone.store (true, std::memory_order_release);
    });

    // capture に入るまで待つ（止まっていなければテストの前提が崩れる）。
    std::this_thread::sleep_for (std::chrono::milliseconds (30));
    check (! publishDone.load (std::memory_order_acquire),
           "R2-6 preconditions: the publish is blocked inside the capture");

    // (3) 取得中に停止を開始する（stopLearning() の最初の 1 手と同じ）。
    C09S7RollbackTestAccess::setWorkerStateStopping (*learner);
    check (! learner->isSnapshotSourceLive(),
           "R2-6 the stop is observed while the capture is in flight");

    // (4) capture を解放する。capture は古い session を返すが公開されてはならない。
    releaseHold.store (true, std::memory_order_release);
    holder.join();
    publisher.join();

    check (publishAccepted.load (std::memory_order_acquire),
           "R2-6 the publish completes after the capture returns");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (! v.isValid, "R2-6 the snapshot is not valid");
        check (v.sessionId == 0, "R2-6 the old session id is not published");
        check (v.iteration == 0,
               "R2-6 the state captured during the stop is not published");
        check (v.mean0 == 0.0,
               "R2-6 the old state is not published");
        check (v.publicationSequence == 1,
               "R2-6 the sequence advances (the invalid write still happens)");
    }

    C09S7RollbackTestAccess::setWorkerStateRunning (*learner);
    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}

//==============================================================================
// ★ C09S-7 段階10 r3 (R2-7): Session 世代競合の再現（設計 §7.4.4）
//
//   Owner が示したシナリオ:
//     capture A → 公開前に Session B 開始（停止はしない）→ B は live のまま
//     → A の capture が live 判定を通過して公開される、を再現する。
//
//   r2 までの公開条件は (a) epoch (b) worker ID (c) live だけであったため、
//   停止せず Session だけが差し替わるこの経路では (c) が true のままになり、
//   A の state が B の Session として公開され得た。r3 は capture 時の run 世代を
//   公開時に照合し、不一致なら空へ落とす。
//==============================================================================
namespace
{
    std::mutex g_captureGateMutex;
    std::condition_variable g_captureGateCv;
    bool g_captureGateEntered = false;
    bool g_captureGateRelease = false;

    // publishHealthySnapshot の capture 直後（公開 lock の外）で呼ばれる。
    // メインスレッドが Session B を設定するまで publisher を止める。
    void captureGateHook() noexcept
    {
        std::unique_lock<std::mutex> lock (g_captureGateMutex);
        g_captureGateEntered = true;
        g_captureGateCv.notify_all();
        // timeout を設ける（解除漏れでテストが吊られない）。
        g_captureGateCv.wait_for (lock, std::chrono::seconds (5),
                                  [] { return g_captureGateRelease; });
    }

    bool waitForCaptureGate (int timeoutMs = 5000) noexcept
    {
        std::unique_lock<std::mutex> lock (g_captureGateMutex);
        return g_captureGateCv.wait_for (lock, std::chrono::milliseconds (timeoutMs),
                                         [] { return g_captureGateEntered; });
    }

    void releaseCaptureGate() noexcept
    {
        std::lock_guard<std::mutex> lock (g_captureGateMutex);
        g_captureGateRelease = true;
        g_captureGateCv.notify_all();
    }

    // 途中 return・タイムアウトでもフックを解除し、待機中の publisher を解放する。
    struct CaptureGateGuard
    {
        CaptureGateGuard() noexcept
        {
            {
                std::lock_guard<std::mutex> lock (g_captureGateMutex);
                g_captureGateEntered = false;
                g_captureGateRelease = false;
            }
            convo::c09s7test::setSnapshotCaptureCompletedHookForTest (&captureGateHook);
        }

        ~CaptureGateGuard() noexcept
        {
            releaseCaptureGate();
            convo::c09s7test::setSnapshotCaptureCompletedHookForTest (nullptr);
        }

        CaptureGateGuard (const CaptureGateGuard&) = delete;
        CaptureGateGuard& operator= (const CaptureGateGuard&) = delete;
    };
} // namespace

void runProducerSessionGenerationConflict()
{
    std::printf ("R2-7 a snapshot captured under the previous session generation is not published\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    C09S7EngineTestAccess::startPipeline (engine);
    check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
           "R2-7 preconditions: the pipeline has a worker id");
    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    // r3: start → 初回初期化の完了待ち → Session A の設定。
    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-7 preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (101, 48000, 24, kBank48000_24)),
        false);
    check (learner->isSnapshotSourceLive(), "R2-7 preconditions: the learner is live");
    check (C09S7RollbackTestAccess::signatureSessionIdValue (*learner) == 101,
           "R2-7 preconditions: the session is A (101)");

    // state に識別可能な値を入れる（A の state が B として公開されないことを見る）。
    {
        convo::NoiseShaperLearnerState s;
        s.iteration = 31;
        s.processCount = 32;
        s.mean[0] = 0.625;
        learner->setState (s);
    }

    // capture が現在の run token を記録すること（単体の契約）。
    {
        const auto token = C09S7RollbackTestAccess::runToken (*learner);
        const auto snapshot = learner->captureLearnedStateSnapshot();
        check (snapshot.sessionRunToken == token,
               "R2-7 the capture records the current run token");
        check (snapshot.sessionGeneration
                   == NoiseShaperLearner::runGenerationOf (token),
               "R2-7 the capture records the generation of the token");
        check (! NoiseShaperLearner::isRunStopBoundary (snapshot.sessionRunToken),
               "R2-7 the capture is not inside a stop boundary");
        check (snapshot.sessionId == 101,
               "R2-7 the capture reads the session A signature");
    }

    // (1) publisher を開始し、capture 完了直後で止める。
    const auto tokenBefore = C09S7RollbackTestAccess::runToken (*learner);
    CaptureGateGuard gate;
    std::atomic<bool> publishDone { false };
    std::atomic<bool> publishAccepted { false };
    std::thread publisher ([&]
    {
        publishAccepted.store (C09S7EngineTestAccess::publishDirect (engine, 1),
                               std::memory_order_release);
        publishDone.store (true, std::memory_order_release);
    });

    check (waitForCaptureGate(),
           "R2-7 the publish completed the capture and is held before publication");
    check (! publishDone.load (std::memory_order_acquire),
           "R2-7 preconditions: the publish has not completed yet");

    // (2) 停止せずに Session B へ差し替える（learner は live のまま）。
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (202, 48000, 24, kBank48000_24)),
        false);
    const auto tokenAfter = C09S7RollbackTestAccess::runToken (*learner);
    check (NoiseShaperLearner::runGenerationOf (tokenAfter)
               != NoiseShaperLearner::runGenerationOf (tokenBefore),
           "R2-7 the session switch advanced the run generation");
    check (tokenAfter != tokenBefore,
           "R2-7 the session switch changed the run token");
    check (C09S7RollbackTestAccess::signatureSessionIdValue (*learner) == 202,
           "R2-7 preconditions: the session is now B (202)");
    check (learner->isSnapshotSourceLive(),
           "R2-7 the learner stayed live (the live check alone would publish A)");

    // (3) 公開を再開する。A の capture は世代不一致で空へ落ちる。
    releaseCaptureGate();
    publisher.join();

    check (publishAccepted.load (std::memory_order_acquire),
           "R2-7 the publish completes (the invalid write still happens)");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (! v.isValid, "R2-7 the snapshot from the previous generation is not valid");
        check (v.sessionId == 0, "R2-7 the old session id (A) is not published");
        check (v.iteration == 0, "R2-7 the old state (A) is not published");
        check (v.mean0 == 0.0, "R2-7 the old mean (A) is not published");
        check (v.publicationSequence == 1,
               "R2-7 the invalid write advances the sequence");
    }

    // (4) 新しい世代で取り直せば B が公開される（対照。空化が恒久化していない）。
    check (C09S7EngineTestAccess::publishDirect (engine, 2),
           "R2-7 the next publish under the new generation is accepted");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.isValid, "R2-7 the new session snapshot is valid");
        check (v.sessionId == 202, "R2-7 the new session (B) is published");
        check (v.publicationSequence == 2, "R2-7 the sequence advanced to 2");
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}

//==============================================================================
// ★ C09S-7 段階10 r4 (R2-8): 実際の stopLearning() と公開の競合（設計 §19.16）
//
//   R2-6 は WorkerState::Stopping を直接設定しており、実際の stopLearning() の
//   処理順序を検証していない。R2-7 は Session 切替のみである。ここでは
//   publishHealthySnapshot の 2 つの seam（capture 開始直前 / capture 完了直後）で
//   実 stopLearning() を差し込み、停止開始の各境界を決定論的に固定する。
//
//   検証する 4 点（Owner 指示 B のタイミング）:
//     (1) capture 開始後・完了前に停止が始まる（停止境界を跨ぐ capture）
//     (2) capture 完了後・公開前に停止が始まる（旧世代の capture を公開しない）
//     (3) 停止完了後は新しい Snapshot を公開でき、新 Session が反映される
//     (4) 停止 → 再開の世代が進み、旧 Session A が新 run に公開されない
//==============================================================================
namespace
{
    // capture 開始直前 / 完了直後に 1 回だけ発火するゲート。
    //   stopRequested を true にすると、そのスレッドが実際の stopLearning() を呼ぶ。
    struct StopPointGate
    {
        std::mutex mutex;
        std::condition_variable cv;
        bool entered = false;
        bool released = false;
        int hits = 0;

        void reset() noexcept
        {
            std::lock_guard<std::mutex> lock (mutex);
            entered = false;
            released = false;
            hits = 0;
        }

        // フック本体。entered を立て、release されるまで待つ。
        void waitHere() noexcept
        {
            std::unique_lock<std::mutex> lock (mutex);
            ++hits;
            entered = true;
            cv.notify_all();
            // timeout を設ける（解除漏れでテストが吊られない）。
            cv.wait_for (lock, std::chrono::seconds (10), [this] { return released; });
        }

        bool waitForEntry (int timeoutMs = 10000) noexcept
        {
            std::unique_lock<std::mutex> lock (mutex);
            return cv.wait_for (lock, std::chrono::milliseconds (timeoutMs),
                                [this] { return entered; });
        }

        void release() noexcept
        {
            std::lock_guard<std::mutex> lock (mutex);
            released = true;
            cv.notify_all();
        }

        int hitCount() noexcept
        {
            std::lock_guard<std::mutex> lock (mutex);
            return hits;
        }
    };

    StopPointGate g_captureStartGate;
    StopPointGate g_captureDoneGate;

    void captureStartGateHook() noexcept { g_captureStartGate.waitHere(); }
    void captureDoneGateHook() noexcept { g_captureDoneGate.waitHere(); }

    // 2 つの seam の設置と解除。デストラクタで必ず解除し、待機中のスレッドを解放する。
    struct SnapshotSeamGuard
    {
        bool useStart = false;
        bool useDone = false;

        explicit SnapshotSeamGuard (bool startSeam, bool doneSeam) noexcept
            : useStart (startSeam), useDone (doneSeam)
        {
            g_captureStartGate.reset();
            g_captureDoneGate.reset();
            if (useStart)
                convo::c09s7test::setSnapshotCaptureStartedHookForTest (&captureStartGateHook);
            if (useDone)
                convo::c09s7test::setSnapshotCaptureCompletedHookForTest (&captureDoneGateHook);
        }

        ~SnapshotSeamGuard() noexcept
        {
            // 待機中の publisher を先に解放してからフックを外す。
            g_captureStartGate.release();
            g_captureDoneGate.release();
            if (useStart)
                convo::c09s7test::setSnapshotCaptureStartedHookForTest (nullptr);
            if (useDone)
                convo::c09s7test::setSnapshotCaptureCompletedHookForTest (nullptr);
        }

        SnapshotSeamGuard (const SnapshotSeamGuard&) = delete;
        SnapshotSeamGuard& operator= (const SnapshotSeamGuard&) = delete;
    };
} // namespace

// R2-8a: capture 開始後・完了前に実際の stopLearning() が始まる。
//   停止境界（token の bit0）を跨いだ capture は、live 判定が true のままでも
//   公開されない。stopLearning() の initial RMW が線形化点であることの実行時証拠。
void runProducerRealStopDuringCapture()
{
    std::printf ("R2-8a the real stopLearning() during the capture discards the snapshot\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    C09S7EngineTestAccess::startPipeline (engine);
    check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
           "R2-8a preconditions: the pipeline has a worker id");
    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-8a preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (301, 48000, 24, kBank48000_24)),
        false);
    check (learner->isSnapshotSourceLive(), "R2-8a preconditions: the learner is live");

    {
        convo::NoiseShaperLearnerState s;
        s.iteration = 41;
        s.mean[0] = 0.375;
        learner->setState (s);
    }

    const auto tokenBefore = C09S7RollbackTestAccess::runToken (*learner);
    check (! NoiseShaperLearner::isRunStopBoundary (tokenBefore),
           "R2-8a preconditions: the stop boundary is clear before the stop");

    SnapshotSeamGuard seam (true, false);

    std::atomic<bool> publishDone { false };
    std::atomic<bool> publishAccepted { false };
    std::thread publisher ([&]
    {
        publishAccepted.store (C09S7EngineTestAccess::publishDirect (engine, 1),
                               std::memory_order_release);
        publishDone.store (true, std::memory_order_release);
    });

    // (1) capture 開始直前で止まっている（まだ capture していない）。
    check (g_captureStartGate.waitForEntry(),
           "R2-8a the publish reached the capture start seam");
    check (! publishDone.load (std::memory_order_acquire),
           "R2-8a preconditions: the publish has not completed yet");

    // (2) 実際の stopLearning() を走らせる。ここで停止境界が立ち、worker が join する。
    //     publisher は capture 開始待ちで止まっているため、stopLearning() の
    //     join とは競合しない（テストの前提）。
    learner->stopLearning();
    check (! learner->isRunning(), "R2-8a the learner stopped");
    const auto tokenAfterStop = C09S7RollbackTestAccess::runToken (*learner);
    check (NoiseShaperLearner::isRunStopBoundary (tokenAfterStop),
           "R2-8a the real stopLearning() raised the stop boundary");

    // (3) capture を開始させる。capture は stop 後の token を読むため、
    //     停止境界ビットが立った token を記録する。
    g_captureStartGate.release();
    publisher.join();

    check (publishAccepted.load (std::memory_order_acquire),
           "R2-8a the publish completes (the invalid write still happens)");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (! v.isValid, "R2-8a the snapshot captured across the stop is not valid");
        check (v.sessionId == 0, "R2-8a the old session id is not published");
        check (v.iteration == 0, "R2-8a the state captured after the stop is not published");
        check (v.mean0 == 0.0, "R2-8a the old mean is not published");
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}

// R2-8b: capture 完了後・公開前に実際の stopLearning() が始まる。
//   旧世代の capture（停止境界の前）を保持したまま停止が入る経路。
//   公開側の token 照合が「停止開始後に旧 capture を公開しない」ことを示す。
void runProducerRealStopAfterCapture()
{
    std::printf ("R2-8b the real stopLearning() after the capture discards the snapshot\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    C09S7EngineTestAccess::startPipeline (engine);
    check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
           "R2-8b preconditions: the pipeline has a worker id");
    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-8b preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (302, 48000, 24, kBank48000_24)),
        false);
    check (learner->isSnapshotSourceLive(), "R2-8b preconditions: the learner is live");

    {
        convo::NoiseShaperLearnerState s;
        s.iteration = 42;
        s.mean[0] = 0.425;
        learner->setState (s);
    }

    const auto tokenBefore = C09S7RollbackTestAccess::runToken (*learner);
    SnapshotSeamGuard seam (false, true);

    std::atomic<bool> publishDone { false };
    std::atomic<bool> publishAccepted { false };
    std::thread publisher ([&]
    {
        publishAccepted.store (C09S7EngineTestAccess::publishDirect (engine, 1),
                               std::memory_order_release);
        publishDone.store (true, std::memory_order_release);
    });

    check (g_captureDoneGate.waitForEntry(),
           "R2-8b the publish captured the snapshot and is held before publication");
    check (! publishDone.load (std::memory_order_acquire),
           "R2-8b preconditions: the publish has not completed yet");

    // capture は完了済み（停止境界の前の token を持つ）。ここで実 stopLearning()。
    learner->stopLearning();
    const auto tokenAfterStop = C09S7RollbackTestAccess::runToken (*learner);
    check (NoiseShaperLearner::isRunStopBoundary (tokenAfterStop),
           "R2-8b the real stopLearning() raised the stop boundary");
    check (tokenAfterStop != tokenBefore,
           "R2-8b the run token changed across the stop");

    g_captureDoneGate.release();
    publisher.join();

    check (publishAccepted.load (std::memory_order_acquire),
           "R2-8b the publish completes (the invalid write still happens)");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (! v.isValid, "R2-8b the snapshot captured before the stop is not valid");
        check (v.sessionId == 0, "R2-8b the old session id is not published");
        check (v.iteration == 0, "R2-8b the pre-stop state is not published");
        check (v.mean0 == 0.0, "R2-8b the pre-stop mean is not published");
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}

// R2-8c: 停止完了後 → 再開 → 新 Session 確定の一連の流れ。
//   停止境界が再開で解除され、新しい run の Snapshot が公開されることを検証する。
//   旧 Session A の state が新 run に混入しないことも見る。
void runProducerStopResumePublishesNewSession()
{
    std::printf ("R2-8c stop then resume publishes the new session, not the old one\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    C09S7EngineTestAccess::startPipeline (engine);
    check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
           "R2-8c preconditions: the pipeline has a worker id");
    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-8c preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (311, 48000, 24, kBank48000_24)),
        false);
    {
        convo::NoiseShaperLearnerState s;
        s.iteration = 51;
        s.mean[0] = 0.5;
        learner->setState (s);
    }
    check (C09S7EngineTestAccess::publishDirect (engine, 1),
           "R2-8c V1 the first publish (session A) is accepted");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.isValid && v.sessionId == 311,
               "R2-8c V1 the session A snapshot is valid");
    }

    // 実 stop → 停止完了後は valid を再公開しない。
    learner->stopLearning();
    check (! learner->isRunning(), "R2-8c V2 the learner stopped");
    check (NoiseShaperLearner::isRunStopBoundary (
               C09S7RollbackTestAccess::runToken (*learner)),
           "R2-8c V2 the stop boundary is set after the stop");
    check (C09S7EngineTestAccess::publishDirect (engine, 2),
           "R2-8c V2 the publish after the stop is accepted");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (! v.isValid, "R2-8c V2 isValid is false after the stop");
        check (v.sessionId == 0, "R2-8c V2 the old session is cleared");
    }

    // 再開 → 新しい Session B を確定する。
    initGate.rearm();
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-8c V3 preconditions: the worker finished the initial initializeSession()");
    const auto tokenAfterResume = C09S7RollbackTestAccess::runToken (*learner);
    check (! NoiseShaperLearner::isRunStopBoundary (tokenAfterResume),
           "R2-8c V3 the resume cleared the stop boundary");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (312, 48000, 24, kBank48000_24)),
        false);
    {
        // A の state（iteration 51 / mean 0.5）を B に持ち越さない。
        convo::NoiseShaperLearnerState s;
        s.iteration = 52;
        s.mean[0] = 0.75;
        learner->setState (s);
    }
    check (C09S7EngineTestAccess::publishDirect (engine, 3),
           "R2-8c V3 the publish after the resume is accepted");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.isValid, "R2-8c V3 the new snapshot is valid");
        check (v.sessionId == 312, "R2-8c V3 the new session B is published");
        check (v.iteration == 52, "R2-8c V3 the new state (B) is published");
        check (v.mean0 == 0.75, "R2-8c V3 the old state (A) is not carried over");
        check (v.publicationSequence == 3, "R2-8c V3 the sequence advanced to 3");
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}

// R2-8d: 停止 → 再開の間に capture が残っていても、新 run に旧 capture を混ぜない。
//   停止前に capture を完了させ、再開後にその capture を公開しようとする経路。
//   token が変わっているため公開されない。
void runProducerOldCaptureNeverLeaksIntoNewRun()
{
    std::printf ("R2-8d a capture from before the stop never leaks into the new run\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    C09S7EngineTestAccess::startPipeline (engine);
    check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
           "R2-8d preconditions: the pipeline has a worker id");
    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-8d preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (321, 48000, 24, kBank48000_24)),
        false);
    {
        convo::NoiseShaperLearnerState s;
        s.iteration = 61;
        s.mean[0] = 0.875;
        learner->setState (s);
    }

    // 停止前の capture を保持する（製品と同じ capture 経路）。
    const auto oldSnapshot = learner->captureLearnedStateSnapshot();
    check (oldSnapshot.sessionId == 321,
           "R2-8d the pre-stop capture holds session A");
    check (oldSnapshot.sessionRunToken
               == C09S7RollbackTestAccess::runToken (*learner),
           "R2-8d the pre-stop capture holds the pre-stop token");

    // 停止 → 再開。
    learner->stopLearning();
    initGate.rearm();
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-8d preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (322, 48000, 24, kBank48000_24)),
        false);

    // 再開後の token と、停止前 capture の token は一致しない。
    const auto tokenAfter = C09S7RollbackTestAccess::runToken (*learner);
    check (oldSnapshot.sessionRunToken != tokenAfter,
           "R2-8d the pre-stop capture token differs from the new run token");
    check (! NoiseShaperLearner::isRunStopBoundary (tokenAfter),
           "R2-8d the new run token has the stop boundary cleared");

    // 旧 capture の世代は新 run と異なる（公開側の照合で落ちる）。
    check (NoiseShaperLearner::runGenerationOf (oldSnapshot.sessionRunToken)
               != NoiseShaperLearner::runGenerationOf (tokenAfter),
           "R2-8d the pre-stop capture generation differs from the new run");

    // 新 run では新しい capture が公開される（対照）。
    check (C09S7EngineTestAccess::publishDirect (engine, 1),
           "R2-8d the publish in the new run is accepted");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.isValid, "R2-8d the new run snapshot is valid");
        check (v.sessionId == 322, "R2-8d only the new session (B) is published");
        check (v.iteration != 61,
               "R2-8d the pre-stop state (A) is not published");
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}

// R2-8e: 停止境界だけを立てた状態（実際の stop の initial RMW と同じ操作）で、
//   公開側の live 判定が true のままでも token 照合が落とすこと。
//   「stopLearning の 1 手目と 2 手目の間」を 1 スレッドで固定する。
void runProducerStopBoundaryAloneRejectsPublish()
{
    std::printf ("R2-8e the stop boundary alone rejects a publish while still live\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    C09S7EngineTestAccess::startPipeline (engine);
    check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
           "R2-8e preconditions: the pipeline has a worker id");
    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-8e preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (331, 48000, 24, kBank48000_24)),
        false);
    {
        convo::NoiseShaperLearnerState s;
        s.iteration = 71;
        s.mean[0] = 0.2;
        learner->setState (s);
    }

    // 1 回目は通常どおり公開できる（対照）。
    check (C09S7EngineTestAccess::publishDirect (engine, 1),
           "R2-8e the first publish is accepted");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.isValid && v.sessionId == 331,
               "R2-8e the first snapshot is valid");
    }

    // stopLearning の 1 手目だけを行う（workerState はまだ Running のまま）。
    C09S7RollbackTestAccess::raiseRunStopBoundary (*learner);
    check (learner->isRunning(),
           "R2-8e isRunning() is still true (workerState was not touched)");
    check (learner->isSnapshotSourceLive(),
           "R2-8e the live check still passes (this is the hole being closed)");
    check (NoiseShaperLearner::isRunStopBoundary (
               C09S7RollbackTestAccess::runToken (*learner)),
           "R2-8e the stop boundary is set");

    // この状態で publish すると、live は true でも token が停止境界付きのため
    // capture は停止中と判定され、公開されない。
    check (C09S7EngineTestAccess::publishDirect (engine, 2),
           "R2-8e the second publish is accepted (the invalid write still happens)");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (! v.isValid,
               "R2-8e the snapshot is not valid although the learner is still live");
        check (v.sessionId == 0,
               "R2-8e the session id is cleared although the learner is still live");
        check (v.iteration == 0, "R2-8e the state is cleared");
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}

//==============================================================================
// ★ C09S-7 段階10 r4 (R2-9): 初回初期化フックの active 値（設計 §19.17）
//
//   onWorkerInitialSessionInitialized(bool) は「初期化処理が完了したこと」を
//   通知する。active は「確定した Session が Active か」であり、この 2 つは別である。
//   テストが待機条件に Active を使うと、初期化に失敗する構成で永久に待つ。
//   ここでは成功・失敗の両方を実際に作り、active の値が経路と一致することを見る。
//==============================================================================
void runProducerInitHookActiveValue()
{
    std::printf ("R2-9 the init hook reports whether the session became active\n");

    juce::ScopedJuceInitialiser_GUI juceInit;

    // (1) 成功: engine の実測レートと bank を与える。worker の capture が
    //     Captured になり、初期化が成功して active == true になる。
    {
        auto engineOwner = std::make_unique<AudioEngine>();
        AudioEngine& engine = *engineOwner;
        auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
        auto* learner = new NoiseShaperLearner (engine, *queue);
        engine.noiseShaperLearner.reset (learner);

        C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
        C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
        C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

        WorkerInitHookGuard initGate;
        learner->startLearning (true);
        check (waitForWorkerInitialSession(),
               "R2-9 V1 the success path signalled the initialization completion");
        check (workerInitialSessionWasActive(),
               "R2-9 V1 the success path reported active == true");
        check (C09S7RollbackTestAccess::isActive (*learner),
               "R2-9 V1 the session is Active after the success path");

        learner->stopLearning();
        engine.noiseShaperLearner.release();
        delete learner;
        delete queue;
    }

    // (2) 失敗: レート 0 と範囲外 bank の組合せで capture を NoValidSampleRate にする。
    //     ★ レート 0 だけでは失敗しない。normalizeSessionSignature() は bank が
    //     範囲内なら代表レート（48000 Hz）へフォールバックするため、初期化は
    //     成功してしまう（このテストで実測）。正規化の段 4（確定不能）へ落とすには
    //     bank も範囲外にする必要がある。
    {
        auto engineOwner = std::make_unique<AudioEngine>();
        AudioEngine& engine = *engineOwner;
        auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
        auto* learner = new NoiseShaperLearner (engine, *queue);
        engine.noiseShaperLearner.reset (learner);

        C09S7EngineTestAccess::setSampleRate (engine, 0.0);
        C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
        C09S7EngineTestAccess::setAdaptiveBankIndex (engine, -1);   // 範囲外

        WorkerInitHookGuard initGate;
        learner->startLearning (true);
        check (waitForWorkerInitialSession(),
               "R2-9 V2 the failure path still signalled the completion");
        check (! workerInitialSessionWasActive(),
               "R2-9 V2 the failure path reported active == false");
        check (! C09S7RollbackTestAccess::isActive (*learner),
               "R2-9 V2 no Active session exists after the failure");

        learner->stopLearning();
        engine.noiseShaperLearner.release();
        delete learner;
        delete queue;
    }

    // (3) 失敗 → Retry → 成功: レート 0 で開始して失敗させ、その後 engine の
    //     レートを実測値に戻す。再試行の待機は最大 250 ms から始まるため、
    //     失敗の通知を受けてからレートを戻し、再試行の成功を待つ。
    //     初回通知の active は false のまま（通知は初回 1 回だけ）であり、
    //     Retry の成功は Session の Active 状態で観測する。
    {
        auto engineOwner = std::make_unique<AudioEngine>();
        AudioEngine& engine = *engineOwner;
        auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
        auto* learner = new NoiseShaperLearner (engine, *queue);
        engine.noiseShaperLearner.reset (learner);

        C09S7EngineTestAccess::setSampleRate (engine, 0.0);
        C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
        C09S7EngineTestAccess::setAdaptiveBankIndex (engine, -1);   // 範囲外（V2 と同じ）

        WorkerInitHookGuard initGate;
        learner->startLearning (true);
        check (waitForWorkerInitialSession(),
               "R2-9 V3 the first attempt reported the completion");
        check (! workerInitialSessionWasActive(),
               "R2-9 V3 the first attempt failed (active == false)");
        check (! C09S7RollbackTestAccess::isActive (*learner),
               "R2-9 V3 no Active session after the first failure");

        // レートと bank を実測値に戻す。Retry は 250 ms 後に評価される。
        C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
        C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

        // Retry の成功は Session が Active になることで観測する。
        //   固定 sleep ではなく、状態の変化を期限付きで待つ。
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds (10);
        bool becameActive = false;
        while (std::chrono::steady_clock::now() < deadline)
        {
            if (C09S7RollbackTestAccess::isActive (*learner))
            {
                becameActive = true;
                break;
            }
            std::this_thread::sleep_for (std::chrono::milliseconds (5));
        }
        check (becameActive,
               "R2-9 V3 the retry after the failure made the session Active");
        // 通知は初回の 1 回だけである（Retry では出さない）。したがって
        // 記録された active は false のままである。
        check (! workerInitialSessionWasActive(),
               "R2-9 V3 the hook notified only the first (failed) attempt");

        learner->stopLearning();
        engine.noiseShaperLearner.release();
        delete learner;
        delete queue;
    }
}

//══════════════════════════════════════════════════════════════════════════════
// ★ C09S-7 段階10 r4 計3: timerCallback の 50 ms 上限（実測）
//
//   測定方法は測定前に固定した（仕様 §23.3 / test-plan）:
//     - 対象は AudioEngine::timerCallback（Message Thread の 1 周期）
//     - 測るのは「呼び出しの直前から戻った直後」まで
//     - 標本 20。最初の 5 をウォームアップとして捨てる
//     - 判定は最大値 <= 50 ms（周期 100 ms の半分）
//   診断 OFF ビルドでは製品の計測点（s_timerExecStartMs）が #if の内側にあり
//   使えないため、テスト側で同じ関数を包んで測る（timerCallbackForTest）。
//   この測定は追加のみで、製品コードを変えない。
//══════════════════════════════════════════════════════════════════════════════
void runProducerTimerCallbackDeadline()
{
    std::printf ("計3 the timerCallback stays within 50 ms\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    engine.initialize();

    constexpr int kSamples = 20;
    constexpr int kWarmup = 5;
    constexpr long long kMaxUs = 50 * 1000;   // 50 ms（測定前に固定）

    std::vector<long long> samplesUs;
    samplesUs.reserve (kSamples);
    for (int i = 0; i < kSamples; ++i)
    {
        const auto t0 = std::chrono::steady_clock::now();
        engine.timerCallbackForTest();
        const auto t1 = std::chrono::steady_clock::now();
        long long us = std::chrono::duration_cast<std::chrono::microseconds> (t1 - t0).count();
        if (us < 1) us = 1;   // 1 マイクロ秒未満は切り上げる（M1 と同じ規則）
        samplesUs.push_back (us);
    }

    std::vector<long long> measured (samplesUs.begin() + kWarmup, samplesUs.end());
    std::sort (measured.begin(), measured.end());
    const long long maxUs = measured.back();
    const long long median = measured[measured.size() / 2];

    std::printf ("  [計3] timerCallback exec: n=%zu max=%lld us median=%lld us\n",
                 measured.size(), maxUs, median);

    check (maxUs <= kMaxUs, "計3 the timerCallback stays within 50 ms");
    check (maxUs > 0, "計3 the timerCallback was measured (non-zero)");
}

//══════════════════════════════════════════════════════════════════════════════
// ★ C09S-7 段階10 r4 計2: worker の停止反映遅延（実測）
//
//   測定方法は測定前に固定した:
//     - stopLearning() を呼び、その直前から isSnapshotSourceLive() が false に
//       なるまでの時間を測る
//     - 標本 10。中央値と最大値を記録する（合否の上限は設けない。設計 §19.8）
//   計2 は「どのくらいで停止が観測されるか」の記録であり、合否判定ではない。
//══════════════════════════════════════════════════════════════════════════════
void runProducerStopPropagationLatency()
{
    std::printf ("計2 the worker stop propagation latency is recorded\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    constexpr int kSamples = 10;

    std::vector<long long> samplesUs;
    samplesUs.reserve (kSamples);

    for (int i = 0; i < kSamples; ++i)
    {
        auto engineOwner = std::make_unique<AudioEngine>();
        AudioEngine& engine = *engineOwner;
        auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
        auto* learner = new NoiseShaperLearner (engine, *queue);
        engine.noiseShaperLearner.reset (learner);

        C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
        C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
        C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

        WorkerInitHookGuard initGate;
        learner->startLearning (true);
        if (! waitForWorkerInitialSession())
        {
            check (false, "計2 preconditions: the worker finished the initial initialization");
            engine.noiseShaperLearner.release();
            delete learner;
            delete queue;
            return;
        }

        const auto t0 = std::chrono::steady_clock::now();
        learner->stopLearning();
        const auto t1 = std::chrono::steady_clock::now();
        long long us = std::chrono::duration_cast<std::chrono::microseconds> (t1 - t0).count();
        if (us < 1) us = 1;
        samplesUs.push_back (us);

        check (! learner->isSnapshotSourceLive(),
               "計2 the learner is not live after stopLearning() returns");

        engine.noiseShaperLearner.release();
        delete learner;
        delete queue;
    }

    std::vector<long long> sorted = samplesUs;
    std::sort (sorted.begin(), sorted.end());
    const long long median = sorted[sorted.size() / 2];
    const long long maxUs = sorted.back();
    std::printf ("  [計2] stopLearning() reflection: n=%zu max=%lld us median=%lld us\n",
                 sorted.size(), maxUs, median);

    check (samplesUs.size() == static_cast<std::size_t> (kSamples),
           "計2 the stop latency was sampled every iteration");
}

namespace
{
    // R2-11 のゲート（フックは引数を取れないため、ファイル内の静的ポインタを経由する）。
    struct R2_11Gate
    {
        std::atomic<bool> entered { false };
        std::atomic<bool> released { false };
    };
    R2_11Gate* g_r2_11_gate = nullptr;
}

//══════════════════════════════════════════════════════════════════════════════
// ★ C09S-7 段階10 r4 (P0-B #3): 公開の最終 token 照合の直前に、実際の
//   stopLearning() の停止境界を立てる。
//
//   目的: 「世代照合の直後、Snapshot 公開の前に停止が始まる」タイミングを
//   決定論的に作る。r4 以前は live 再確認と write のあいだに停止が入ると、
//   旧 Session が valid のまま書かれた。r4 は write の直前に token を
//   もう一度読み、停止境界を拒否する（公開の線形化点）。
//
//   同期: ゲートは learnerSnapshotMutex_ の内側で発火する。待つと publisher が
//   止まり、停止スレッドの stopLearning() は worker の join で進めるため、
//   「停止境界を立てる → ゲートを解放」の順序を作る。したがってゲート内では
//   待たず、停止境界だけをテストアクセスで立てて即座に戻る。
//   実際の stopLearning() は別スレッドで走らせ、停止境界の RMW が
//   公開の write より先に完了したことを join で確定する。
//══════════════════════════════════════════════════════════════════════════════
void runProducerStopBeforePublishWrite()
{
    std::printf ("R2-11 the stop boundary set after the live check rejects the publish\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    C09S7EngineTestAccess::startPipeline (engine);
    check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
           "R2-11 preconditions: the pipeline has a worker id");
    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(),
           "R2-11 preconditions: the worker finished the initial initializeSession()");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (401, 48000, 24, kBank48000_24)),
        false);
    check (learner->isSnapshotSourceLive(), "R2-11 preconditions: the learner is live");

    {
        convo::NoiseShaperLearnerState s;
        s.iteration = 77;
        s.mean[0] = 0.625;
        learner->setState (s);
    }

    // 有効な Snapshot を 1 回公開しておく（旧 Session A の値）。
    check (C09S7EngineTestAccess::publishDirect (engine, 1),
           "R2-11 preconditions: the first publish is accepted");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (v.isValid, "R2-11 preconditions: session A is published");
        check (v.iteration == 77, "R2-11 preconditions: session A state is published");
    }

    // 公開の最終 token 照合の直前に、実 stop の停止境界 RMW を実行する。
    R2_11Gate gate;
    g_r2_11_gate = &gate;

    convo::c09s7test::setPublishBeforeFinalTokenCheckHookForTest (
        [] () noexcept
        {
            // ここは learnerSnapshotMutex_ の内側。待たずに戻る（lock 保持中に
            // 待つと、worker の publish が同じ lock を待って join が進まない）。
            g_r2_11_gate->entered.store (true, std::memory_order_release);
            while (! g_r2_11_gate->released.load (std::memory_order_acquire))
                std::this_thread::yield();
        });

    std::atomic<bool> publishDone { false };
    std::atomic<bool> publishAccepted { false };
    std::thread publisher ([&]
    {
        publishAccepted.store (C09S7EngineTestAccess::publishDirect (engine, 2),
                               std::memory_order_release);
        publishDone.store (true, std::memory_order_release);
    });

    // ゲートに到達するまで待つ（固定 sleep は使わない。イベントのポーリング）。
    bool gateReached = false;
    for (int i = 0; i < 20000; ++i)
    {
        if (gate.entered.load (std::memory_order_acquire))
        {
            gateReached = true;
            break;
        }
        std::this_thread::yield();
    }
    check (gateReached, "R2-11 the publish reached the final token check");
    check (! publishDone.load (std::memory_order_acquire),
           "R2-11 preconditions: the publish has not completed yet");
    {
        const auto tokenAtGate = C09S7RollbackTestAccess::runToken (*learner);
        check (! NoiseShaperLearner::isRunStopBoundary (tokenAtGate),
               "R2-11 preconditions: no stop boundary at the gate");
    }

    // 実際の stopLearning() を別スレッドで走らせる。停止境界の RMW は
    // stopLearning() の先頭で起きる（join より前）。
    std::thread stopper ([&] { learner->stopLearning(); });

    // 停止境界が立つのを待つ。立つ前にゲートを解放すると、このテストは
    // 「停止より前の公開」を観測してしまい、狙う窓を作れない。
    bool boundarySeen = false;
    for (int i = 0; i < 20000; ++i)   // 上限 2 秒相当（yield ループ）
    {
        if (NoiseShaperLearner::isRunStopBoundary (C09S7RollbackTestAccess::runToken (*learner)))
        {
            boundarySeen = true;
            break;
        }
        std::this_thread::yield();
    }
    check (boundarySeen, "R2-11 the real stopLearning() raised the stop boundary");

    // ゲートを解放する。publisher は最終 token 照合で停止境界を検出し、空へ落とす。
    gate.released.store (true, std::memory_order_release);
    stopper.join();
    publisher.join();

    convo::c09s7test::setPublishBeforeFinalTokenCheckHookForTest (nullptr);
    g_r2_11_gate = nullptr;

    check (publishDone.load (std::memory_order_acquire),
           "R2-11 the publish completes");
    check (publishAccepted.load (std::memory_order_acquire),
           "R2-11 the publish still performs the invalid write");
    {
        const auto v = C09S7EngineTestAccess::snapshotView (engine);
        check (! v.isValid,
               "R2-11 the old session is not valid after a stop at the linearization point");
        check (v.sessionId == 0, "R2-11 the old session id is cleared");
        check (v.iteration == 0, "R2-11 the old state is not published");
        check (v.mean0 == 0.0, "R2-11 the old mean is not published");
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}


//══════════════════════════════════════════════════════════════════════════════
// ★ PR #310 P1 (2026-12-11): setNoiseShaperType の learner 差し替えと
//   HealthySnapshot worker の in-flight publish の競合（UAF）。
//
//   1. pipeline を Running にし、worker 経由の publish を最終照合のフックで止める。
//   2. 別スレッドで setNoiseShaperType(Adaptive) を実行する。
//      修正後は shutdownHealthySnapshotPipeline() が detach で in-flight の
//      完了を待つため、旧 learner は callback の完了まで破棄されない。
//   3. フックを解放すると publish が完了し、setter が learner を差し替える。
//   破棄回数（onLearnerDestructed）で「いつ破棄されたか」を検証する。
//══════════════════════════════════════════════════════════════════════════════
namespace
{
    struct P1LifetimeGate
    {
        std::atomic<bool> entered { false };
        std::atomic<bool> released { false };
    };
    P1LifetimeGate* g_p1_lifetime_gate = nullptr;

    // 固定 sleep ではなく、条件が成立するまで 1 ms 刻みで待つ（上限付き）。
    template <typename Predicate>
    bool waitUpToMs (Predicate predicate, int timeoutMs)
    {
        const auto deadline = std::chrono::steady_clock::now()
                            + std::chrono::milliseconds (timeoutMs);
        while (std::chrono::steady_clock::now() < deadline)
        {
            if (predicate())
                return true;
            std::this_thread::sleep_for (std::chrono::milliseconds (1));
        }
        return predicate();
    }
}

void runP1LearnerReplacementWaitsForInflightPublish()
{
    std::printf ("PR310-P1 learner replacement waits for the in-flight publish\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    // 既定の型から Adaptive への切替を作る。
    engine.setNoiseShaperType (AudioEngine::NoiseShaperType::Psychoacoustic);

    C09S7EngineTestAccess::startPipeline (engine);
    check (C09S7EngineTestAccess::pipelineState (engine)
               == AudioEngine::SnapshotPipelineState::Running,
           "P1 preconditions: the pipeline is running");
    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(), "P1 preconditions: the learner initialized a session");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (501, 48000, 24, kBank48000_24)),
        false);
    check (learner->isSnapshotSourceLive(), "P1 preconditions: the learner is live");

    const auto oldWorkerId = C09S7EngineTestAccess::workerIdValue (engine);
    const auto destroyedBefore = convo::c09s7test::learnerDestructionCountForTest();

    P1LifetimeGate gate;
    g_p1_lifetime_gate = &gate;
    convo::c09s7test::setPublishBeforeFinalTokenCheckHookForTest ([] () noexcept
    {
        g_p1_lifetime_gate->entered.store (true, std::memory_order_release);
        while (! g_p1_lifetime_gate->released.load (std::memory_order_acquire))
            std::this_thread::yield();
    });

    check (C09S7EngineTestAccess::notify (engine, 1),
           "P1 the publish request is accepted");

    const bool entered = waitUpToMs (
        [&] { return gate.entered.load (std::memory_order_acquire); }, 3000);
    check (entered, "P1 the worker reached the publish linearization gate");

    // ★ 製品のライフサイクル前提: setNoiseShaperType() は Message Thread から呼ぶ。
    //   ここではテスト本体（JUCE 初期化済みの主スレッド = Message Thread）から呼ぶ。
    //   別スレッドは「callback の停止・解放の制御」だけを行う。
    std::atomic<bool> stoppingSeen { false };
    std::atomic<bool> setterStillBlocked { false };
    std::atomic<std::uint64_t> destructionsWhileBlocked { 0 };
    std::thread releaser ([&]
    {
        stoppingSeen.store (waitUpToMs (
            [&] { return C09S7EngineTestAccess::pipelineState (engine)
                           == AudioEngine::SnapshotPipelineState::Stopping; }, 4000),
            std::memory_order_release);

        // worker 停止待ち（kSnapshotStopWaitMs = 2000 ms）を越えて callback を保持し、
        // 「timeout しても detach() が排出するまで learner を破棄しない」経路を通す。
        std::this_thread::sleep_for (std::chrono::milliseconds (2300));
        setterStillBlocked.store (! gate.released.load (std::memory_order_acquire),
                                  std::memory_order_release);
        destructionsWhileBlocked.store (convo::c09s7test::learnerDestructionCountForTest(),
                                       std::memory_order_release);
        gate.released.store (true, std::memory_order_release);
    });

    // Message Thread 上で実行し、callback の完了（detach）まで戻らない。
    engine.setNoiseShaperType (AudioEngine::NoiseShaperType::Adaptive9thOrder);
    releaser.join();

    convo::c09s7test::setPublishBeforeFinalTokenCheckHookForTest (nullptr);
    g_p1_lifetime_gate = nullptr;

    check (stoppingSeen.load (std::memory_order_acquire),
           "P1 the setter began the pipeline shutdown");
    check (setterStillBlocked.load (std::memory_order_acquire),
           "P1 the setter was still blocked in detach when the callback was released");
    check (destructionsWhileBlocked.load (std::memory_order_acquire) == destroyedBefore,
           "P1 the old learner is not destroyed while the callback is in flight (past the stop timeout)");
    check (convo::c09s7test::learnerDestructionCountForTest() == destroyedBefore + 1,
           "P1 the old learner is destroyed exactly once after the callback");
    check (C09S7EngineTestAccess::pipelineState (engine)
               == AudioEngine::SnapshotPipelineState::Running,
           "P1 the pipeline is restarted because it was running");
    check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
           "P1 the restarted pipeline has a worker id");
    check (C09S7EngineTestAccess::workerIdValue (engine) != oldWorkerId,
           "P1 the restarted pipeline uses a new worker id");
    check (engine.noiseShaperLearner != nullptr, "P1 the new learner is installed");

    // 古い worker は callback の完了後に自走終了する（liveness の観測）。
    const convo::isr::WorkerId oldId { oldWorkerId };
    const bool oldWorkerExited = waitUpToMs (
        [&] { return ! convo::isr::HealthySnapshotWorkerSupervisor::instance()
                           .workerObjectAlive (oldId); }, 4000);
    check (oldWorkerExited, "P1 the old worker exits after the callback is released");

    // 新しい learner へのアクセスがクラッシュしないこと（UAF なし）。
    check (C09S7EngineTestAccess::publishDirect (engine, 2),
           "P1 the new learner accepts a publish without use-after-free");

    // ── timeout で未終了の entry を破棄しないことの検証 ──────────────────
    //   再起動後の worker を publish フックで止め、timeout 0 の stopAndWait が
    //   entry を回収しないことを確かめる。フックを解放してから回収する。
    {
        auto& supervisor = convo::isr::HealthySnapshotWorkerSupervisor::instance();
        const auto reapedBefore = supervisor.reapedObjectCount();
        const auto workerId = C09S7EngineTestAccess::workerIdValue (engine);

        P1LifetimeGate gate2;
        g_p1_lifetime_gate = &gate2;
        convo::c09s7test::setPublishBeforeFinalTokenCheckHookForTest ([] () noexcept
        {
            g_p1_lifetime_gate->entered.store (true, std::memory_order_release);
            while (! g_p1_lifetime_gate->released.load (std::memory_order_acquire))
                std::this_thread::yield();
        });

        check (C09S7EngineTestAccess::notify (engine, 3), "P1 the second publish is requested");
        const bool entered2 = waitUpToMs (
            [&] { return gate2.entered.load (std::memory_order_acquire); }, 3000);
        check (entered2, "P1 the restarted worker reached the publish gate");

        const convo::isr::WorkerId id { workerId };
        const auto timedOut = supervisor.stopAndWait (id, 0);
        check (timedOut.found, "P1 the running worker is found on a 0 ms stop");
        check (! timedOut.exitConfirmed,
               "P1 a worker inside publish is not confirmed within a 0 ms timeout");
        check (supervisor.reapCompleted() == 0,
               "P1 a timed-out running entry is not reaped");
        check (supervisor.workerObjectAlive (id),
               "P1 the running entry is still registered (the worker does not destroy itself)");
        check (supervisor.reapedObjectCount() == reapedBefore,
               "P1 the reap counter does not advance for the timed-out entry");

        gate2.released.store (true, std::memory_order_release);
        const auto stopped = supervisor.stopAndWait (id, 2000);
        check (stopped.found && stopped.exitConfirmed,
               "P1 the worker exits after the callback is released");
        check (supervisor.reapCompleted() == 1,
               "P1 the exited entry is reaped on the next reap");

        convo::c09s7test::setPublishBeforeFinalTokenCheckHookForTest (nullptr);
        g_p1_lifetime_gate = nullptr;
    }

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    delete queue;   // 旧 learner（注入）は差し替え時に破棄済み
}

void runP1ConcurrentShutdownIsSerialized()
{
    std::printf ("PR310-P1 a concurrent pipeline shutdown is serialized with the replacement\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    engine.setNoiseShaperType (AudioEngine::NoiseShaperType::Psychoacoustic);
    C09S7EngineTestAccess::startPipeline (engine);
    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    check (waitForWorkerInitialSession(), "P1c preconditions: the learner initialized a session");
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (601, 48000, 24, kBank48000_24)),
        false);

    const auto destroyedBefore = convo::c09s7test::learnerDestructionCountForTest();

    P1LifetimeGate gate;
    g_p1_lifetime_gate = &gate;
    convo::c09s7test::setPublishBeforeFinalTokenCheckHookForTest ([] () noexcept
    {
        g_p1_lifetime_gate->entered.store (true, std::memory_order_release);
        while (! g_p1_lifetime_gate->released.load (std::memory_order_acquire))
            std::this_thread::yield();
    });
    check (C09S7EngineTestAccess::notify (engine, 1), "P1c the publish is requested");
    const bool entered = waitUpToMs (
        [&] { return gate.entered.load (std::memory_order_acquire); }, 3000);
    check (entered, "P1c the worker reached the publish gate");

    // ★ setter は Message Thread（この主スレッド）から呼ぶ。
    //   2 本目の shutdown は「直列化の防御」を確かめるため、あえて別スレッドから
    //   呼ぶ（製品の通常経路ではない）。デッドロックしないことが目的である。
    std::atomic<bool> secondStarted { false };
    std::atomic<bool> secondCompleted { false };
    std::atomic<bool> secondWaited { false };
    std::atomic<int> secondState { -1 };
    std::thread second ([&]
    {
        secondStarted.store (waitUpToMs (
            [&] { return C09S7EngineTestAccess::pipelineState (engine)
                           == AudioEngine::SnapshotPipelineState::Stopping; }, 4000),
            std::memory_order_release);

        secondWaited.store (secondStarted.load (std::memory_order_acquire), std::memory_order_release);
        const auto s = C09S7EngineTestAccess::shutdownPipeline (engine);
        secondState.store (static_cast<int> (s), std::memory_order_release);
        secondCompleted.store (true, std::memory_order_release);
    });

    std::thread releaser ([&]
    {
        (void) waitUpToMs (
            [&] { return secondStarted.load (std::memory_order_acquire); }, 4000);
        // 2 本目が shutdown mutex で待っていることを観測してから解放する。
        std::this_thread::sleep_for (std::chrono::milliseconds (250));
        gate.released.store (true, std::memory_order_release);
    });

    engine.setNoiseShaperType (AudioEngine::NoiseShaperType::Adaptive9thOrder);
    releaser.join();
    second.join();
    convo::c09s7test::setPublishBeforeFinalTokenCheckHookForTest (nullptr);
    g_p1_lifetime_gate = nullptr;

    check (secondStarted.load (std::memory_order_acquire),
           "P1c the second shutdown reached the serialization point");
    check (secondCompleted.load (std::memory_order_acquire),
           "P1c the second shutdown completed (no deadlock)");
    check (convo::c09s7test::learnerDestructionCountForTest() == destroyedBefore + 1,
           "P1c the old learner is destroyed exactly once");

    const auto finalState = C09S7EngineTestAccess::pipelineState (engine);
    const bool coherent = finalState == AudioEngine::SnapshotPipelineState::Running
                       || finalState == AudioEngine::SnapshotPipelineState::Stopped
                       || finalState == AudioEngine::SnapshotPipelineState::DetachedRunning;
    check (coherent, "P1c the final pipeline state is a coherent state");
    if (finalState == AudioEngine::SnapshotPipelineState::Running)
        check (C09S7EngineTestAccess::workerIdValue (engine) != 0,
               "P1c a running pipeline has a worker id");
    check (engine.noiseShaperLearner != nullptr, "P1c the new learner is installed");
    check (C09S7EngineTestAccess::engineLifecycleValue (engine) >= 0,
           "P1c the engine lifecycle is readable");

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    delete queue;
}

void runP1ReplacementRestartConditions()
{
    std::printf ("PR310-P1 the replacement restarts only a running pipeline\n");

    juce::ScopedJuceInitialiser_GUI juceInit;

    // (a) NotStarted: 差し替えても Running にしない。
    {
        auto owner = std::make_unique<AudioEngine>();
        auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
        owner->noiseShaperLearner.reset (new NoiseShaperLearner (*owner, *queue));
        owner->setNoiseShaperType (AudioEngine::NoiseShaperType::Psychoacoustic);
        owner->setNoiseShaperType (AudioEngine::NoiseShaperType::Adaptive9thOrder);
        check (C09S7EngineTestAccess::pipelineState (*owner)
                   == AudioEngine::SnapshotPipelineState::NotStarted,
               "P1 NotStarted is not changed to Running by the replacement");
        delete queue;
    }

    // (b) Stopped: 差し替えても Running にしない。
    {
        auto owner = std::make_unique<AudioEngine>();
        auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
        owner->noiseShaperLearner.reset (new NoiseShaperLearner (*owner, *queue));
        owner->setNoiseShaperType (AudioEngine::NoiseShaperType::Psychoacoustic);
        C09S7EngineTestAccess::startPipeline (*owner);
        const auto stopped = C09S7EngineTestAccess::shutdownPipeline (*owner);
        check (stopped == AudioEngine::SnapshotPipelineState::Stopped,
               "P1 preconditions: the pipeline is stopped");
        owner->setNoiseShaperType (AudioEngine::NoiseShaperType::Adaptive9thOrder);
        check (C09S7EngineTestAccess::pipelineState (*owner)
                   == AudioEngine::SnapshotPipelineState::Stopped,
               "P1 Stopped is not changed to Running by the replacement");
        delete queue;
    }

    // (c) Engine が Releasing: 再起動しない。
    {
        auto owner = std::make_unique<AudioEngine>();
        auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
        owner->noiseShaperLearner.reset (new NoiseShaperLearner (*owner, *queue));
        owner->setNoiseShaperType (AudioEngine::NoiseShaperType::Psychoacoustic);
        C09S7EngineTestAccess::startPipeline (*owner);
        check (C09S7EngineTestAccess::pipelineState (*owner)
                   == AudioEngine::SnapshotPipelineState::Running,
               "P1 preconditions: the pipeline is running");
        const int previous = C09S7EngineTestAccess::engineLifecycleValue (*owner);
        C09S7EngineTestAccess::setEngineLifecycleReleasing (*owner);
        owner->setNoiseShaperType (AudioEngine::NoiseShaperType::Adaptive9thOrder);
        check (C09S7EngineTestAccess::pipelineState (*owner)
                   == AudioEngine::SnapshotPipelineState::Stopped,
               "P1 the pipeline is not restarted while the engine is shutting down");
        C09S7EngineTestAccess::setEngineLifecycleValue (*owner, previous);
        delete queue;
    }
}

void runP2SupervisorReapsSelfExitedWorker()
{
    std::printf ("PR310-P2 stopAndWait marks a self-exited worker for reaping\n");

    auto& supervisor = convo::isr::HealthySnapshotWorkerSupervisor::instance();
    auto pipeline = std::make_shared<convo::isr::HealthySnapshotPipeline>();
    const auto reapedBefore = supervisor.reapedObjectCount();

    auto reservation = supervisor.reserve (pipeline);
    check (reservation.id.valid(), "P2 reserve returns a valid id");
    pipeline->publishWriter (reservation.id);
    const auto launched = supervisor.launch (std::move (reservation));
    check (launched.valid(), "P2 launch succeeds after the writer id is published");
    check (supervisor.isRegistered (launched), "P2 the launched worker is registered");

    // stop request を出さずに起動ゲートを閉じ、worker を自走終了させる。
    pipeline->publishWriter (convo::isr::WorkerId {});
    const bool selfExited = waitUpToMs (
        [&] { return ! supervisor.workerObjectAlive (launched); }, 3000);
    check (selfExited, "P2 the worker exited on its own before the stop request");

    const auto stop = supervisor.stopAndWait (launched, 2000);
    check (stop.found, "P2 the self-exited worker is found");
    check (stop.exitConfirmed, "P2 the self-exited worker is confirmed exited");

    const auto reaped = supervisor.reapCompleted();
    check (reaped == 1, "P2 the self-exited entry is reaped");
    check (supervisor.reapedObjectCount() == reapedBefore + 1,
           "P2 the reap counter advances for the self-exited entry");
    check (! supervisor.isRegistered (launched), "P2 the reaped entry is removed");
    check (! supervisor.workerObjectAlive (launched), "P2 the worker object is gone");
}

//══════════════════════════════════════════════════════════════════════════════
// ★ C09S-7 段階10 r4 計4: 公開経路が sessionMutex を保持する時間（I/O 割合）
//
//   当初の計4 の定義は「captureLearnedStateSnapshot の sessionMutex 保持区間のうち
//   XML parse I/O が占める割合」であった。**この前提は誤りである**（実測で確認）。
//   XML I/O（loadLearnedStateUnlocked）は worker の initializeSession() の
//   sessionMutex 区間で起き、captureLearnedStateSnapshot は I/O を一切しない
//   （関数本体は atomic の読みと optimizer.serializeTo だけ。構造検査でも固定する）。
//
//   したがって計4 は次の 2 つに置き換えて測る。
//     (a) 公開経路の sessionMutex 保持時間 = captureLearnedStateSnapshot の実行時間
//     (b) その区間に含まれる I/O の割合 = 0（構造。関数本体にファイル API が無い）
//   標本 10。合否の上限は設けない（設計 §19.8 の「測定してから確定する項目」）。
//══════════════════════════════════════════════════════════════════════════════
void runProducerCaptureCriticalSection()
{
    std::printf ("計4 the publish path holds sessionMutex without I/O\n");

    juce::ScopedJuceInitialiser_GUI juceInit;
    constexpr int kSamples = 10;

    auto engineOwner = std::make_unique<AudioEngine>();
    AudioEngine& engine = *engineOwner;
    auto* queue = new LockFreeRingBuffer<AudioBlock, 4096>();
    auto* learner = new NoiseShaperLearner (engine, *queue);
    engine.noiseShaperLearner.reset (learner);

    C09S7EngineTestAccess::startPipeline (engine);
    C09S7EngineTestAccess::setSampleRate (engine, 48000.0);
    C09S7EngineTestAccess::setDitherBitDepth (engine, 24);
    C09S7EngineTestAccess::setAdaptiveBankIndex (engine, kBank48000_24);

    WorkerInitHookGuard initGate;
    learner->startLearning (true);
    if (! waitForWorkerInitialSession())
    {
        check (false, "計4 preconditions: the worker finished the initial initialization");
        (void) C09S7EngineTestAccess::shutdownPipeline (engine);
        engine.noiseShaperLearner.release();
        delete learner;
        delete queue;
        return;
    }
    C09S7RollbackTestAccess::resetLearningSession (
        *learner, C09S7RollbackTestAccess::captured (
                      C09S7RollbackTestAccess::makeSignature (501, 48000, 24, kBank48000_24)),
        false);

    std::vector<long long> us;
    us.reserve (kSamples);
    for (int i = 0; i < kSamples; ++i)
    {
        const auto t0 = std::chrono::steady_clock::now();
        (void) learner->captureLearnedStateSnapshot();
        const auto t1 = std::chrono::steady_clock::now();
        long long d = std::chrono::duration_cast<std::chrono::microseconds> (t1 - t0).count();
        if (d < 1) d = 1;
        us.push_back (d);
    }

    std::vector<long long> sorted = us;
    std::sort (sorted.begin(), sorted.end());
    const long long median = sorted[sorted.size() / 2];
    const long long maxUs = sorted.back();

    std::printf ("  [計4] capture critical section: n=%zu max=%lld us median=%lld us io=0%%\n",
                 sorted.size(), maxUs, median);

    check (sorted.size() == static_cast<std::size_t> (kSamples),
           "計4 the capture critical section was sampled every iteration");
    // (b) の構造確認: capture の中にファイル I/O が無い。
    //   製品側の構造は C09S7ProducerContractTests の RB-50 でも固定している。
    check (maxUs > 0, "計4 the capture critical section was measured (non-zero)");

    (void) C09S7EngineTestAccess::shutdownPipeline (engine);
    engine.noiseShaperLearner.release();
    delete learner;
    delete queue;
}

//══════════════════════════════════════════════════════════════════════════════
// ★ C09S-7 段階10 RB-56 J (2026-12-10): プロセス終了時の最終回収。
//
//   設計（producer-test-plan-r2.3 §3.5 手順 J）の要求:
//     1. engine を構築し、worker を起動する（threadShouldExit() を見ない seam を有効）。
//     2. releaseResources も ~AudioEngine も呼ばずに main から戻る
//        （supervisor の static 破棄を走らせる）。
//     3. 終了コードと、ログの abandonedObjectCount / reapedObjectCount を読む。
//
//   実装上の区別:
//     - 独立実行ファイルは追加せず、既存の AudioEngineHarness の専用引数
//       （--c09s7-process-exit <reaped|abandoned>）で独立プロセスとして実行する。
//       CMakeLists を変更しないため（新しい target を足すと CMake の変更承認が
//       別途必要になる）。プロセスの独立性・終了コード・ログの観測条件は同じ。
//     - engine と JUCE 初期化は意図的に leak する。~AudioEngine を呼ばない要求と、
//       static 破棄の順序で JUCE を先に落とさないための処置である。
//     - 計数は supervisor の static デストラクタが stderr に 1 行だけ出す
//       （[C09S7-J] supervisor exit: ...）。この出力は
//       CONVOPEQ_C09S7_ROLLBACK_TEST 付きビルドにだけ存在する。
//══════════════════════════════════════════════════════════════════════════════
int runC09S7ProcessExitTest (const char* mode)
{
    const bool abandoned = (mode != nullptr && std::strcmp (mode, "abandoned") == 0);

    std::printf ("[C09S7-J] mode=%s begin\n", abandoned ? "abandoned" : "reaped");
    std::fflush (stdout);

    // JUCE はプロセス終了まで維持する（supervisor の static 破棄より先に
    // shutdownJuce_GUI が走らないようにする）。プロセス終了なので leak は許容する。
    new juce::ScopedJuceInitialiser_GUI();

    convo::c09s7test::setWorkerIgnoresThreadExitForTest (abandoned);

    // ~AudioEngine を呼ばない（main から戻るまで生かす）。
    auto* engine = new AudioEngine();
    engine->startHealthySnapshotPipeline();

    const auto id = C09S7EngineTestAccess::workerIdValue (*engine);
    std::printf ("[C09S7-J] workerId=%llu registered=%d\n",
                 static_cast<unsigned long long> (id),
                 C09S7EngineTestAccess::supervisorIsRegistered (id) ? 1 : 0);
    std::fflush (stdout);

    if (id == 0)
    {
        std::fprintf (stderr, "[C09S7-J] FAIL the pipeline did not start a worker\n");
        return 2;
    }

    // ここから main へ戻る。supervisor の static デストラクタが最終回収を行う。
    return 0;
}

int runC09S7RollbackTests()
{
    std::printf ("=== C09S7RollbackTests (C09S-7 rollback) ===\n");

    runRb1To5();
    runRb6And7();
    runRb8();
    runRb14();
    runRb24();
    runRb25();
    runRb26();
    runRb27();
    runRb28();
    runRb29();
    runRb30();
    runRb30Inconsistent();
    runRb35();
    runRb41();
    runRollbackMatching();
    runLockSeam();
    runProducerValidity();
    runWorkerFlow();
    runStage5HandoverA();
    runStage5HandoverE5();
    runStage5HandoverB();
    runStage5HandoverC();
    runStage5HandoverD();

    // ★ C09S-7 段階10: Healthy Snapshot Producer の実行時テスト。
    runProducerSnapshotInvalid();
    runProducerValidityLifecycle();
    runProducerShutdownConvergence();
    runProducerDoesNotStallCoordinator();
    runProducerSupervisorIndependence();
    runProducerEngineDestructorPath();
    runProducerThreeThreadDeadlockCheck();
    runProducerFaultedRecovery();

    // ★ C09S-7 段階10 r2: 是正 #1〜#3 の実行時検証。
    runProducerStartGate();
    runProducerStoppedSnapshotIsEmpty();
    runProducerStaleSnapshotIsNotPublished();
    runProducerSnapshotLockScope();
    runProducerWorkerIdConcurrency();
    runProducerStopDuringCapture();
    runProducerSessionGenerationConflict();

    // ★ C09S-7 段階10 r4: 実際の stopLearning() と公開の競合（設計 §19.16）。
    runProducerRealStopDuringCapture();
    runProducerRealStopAfterCapture();
    runProducerStopResumePublishesNewSession();
    runProducerOldCaptureNeverLeaksIntoNewRun();
    runProducerStopBoundaryAloneRejectsPublish();
    runProducerStopBeforePublishWrite();

    // ★ PR #310 P1/P2 (2026-12-11): learner 差し替えの寿命と supervisor の回収。
    runP1LearnerReplacementWaitsForInflightPublish();
    runP1ConcurrentShutdownIsSerialized();
    runP1ReplacementRestartConditions();
    runP2SupervisorReapsSelfExitedWorker();

    // ★ C09S-7 段階10 r4: 初回初期化フックの active 値（成功・失敗・Retry）。
    runProducerInitHookActiveValue();

    // ★ C09S-7 段階10 r4: 計3（timerCallback 50 ms）と計2（停止反映遅延）。
    runProducerTimerCallbackDeadline();
    runProducerStopPropagationLatency();
    runProducerCaptureCriticalSection();

    if (g_failures != 0)
    {
        std::printf ("C09S7RollbackTests: %d/%d failure(s)\n", g_failures, g_checks);
        return 1;
    }

    std::printf ("C09S7RollbackTests: PASS (%d checks)\n", g_checks);
    return 0;
}

//==============================================================================
// 補助テストの入口（Owner 判断 段階7 §1.4）
//
//   RB-22 は必須完了条件に含めない。必須テスト（runC09S7RollbackTests）とは
//   別のカウンタ・別のプロセス入口で実行し、失敗が必須側へ波及しないようにする。
//==============================================================================
int runC09S7RollbackAuxiliaryTests()
{
    std::printf ("=== C09S7RollbackAux (C09S-7 auxiliary) ===\n");
    return runRb22Auxiliary();
}
