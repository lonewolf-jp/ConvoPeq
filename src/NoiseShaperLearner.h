#pragma once

#include <JuceHeader.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <thread>

#include "AlignedAllocation.h"
#include "AudioSegmentBuffer.h"
#include "CmaEsOptimizer.h"
#include "LatticeNoiseShaper.h"
#include "MklFftEvaluator.h"
#include "NoiseShaperLearnerTypes.h"

#include "audioengine/AtomicAccess.h"
#include "audioengine/MultiStartGate.h"
#include "audioengine/RollbackSessionMatch.h"
#include "audioengine/SessionInitDiagnosticLog.h"
#include "audioengine/SessionInitRetryPolicy.h"
#include "core/RCUReader.h"
#include "core/OwnerLease.h"
#include "learner/LearnedStateMigration.h"

class AudioEngine;
struct AudioBlock;
template <typename T, size_t Capacity>
class LockFreeRingBuffer;

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324) // C4324: alignas による意図的なパディングの警告を抑制
#endif
struct alignas(64) AudioSegment
{
    static constexpr int kLength = MklFftEvaluator::kFftLength;
    double left[kLength] = {};
    double right[kLength] = {};
    std::array<double, MklFftEvaluator::kSpectrumBins> maskingThresholds {};
};
static_assert(alignof(AudioSegment) == 64, "AudioSegment must be 64-byte aligned");
static_assert(sizeof(AudioSegment) % 64 == 0, "AudioSegment size must be a multiple of 64 to prevent false sharing");
#ifdef _MSC_VER
#pragma warning(pop) // C4324 suppression scope end
#endif

enum class SpectralType {
    Broadband,
    Tonal,
    Transient
};

struct LeveledSegment
{
    AudioSegment segment;
    double targetRMS = 0.0;
    double appliedGain = 1.0;
    SpectralType type = SpectralType::Broadband;
};

// ★ B-07: 復元要求と公開値の同期テスト（Issue #278）専用のアクセサ。
//   private の epoch ゲートを、製品コードを変えずに固定するために使う。
class NoiseShaperLearner;
struct NoiseShaperRestoreSyncTestAccess
{
    static std::uint64_t epoch(const NoiseShaperLearner& learner) noexcept;
    static bool publish(NoiseShaperLearner& learner, const double* parcor, double score,
                        int evaluatedCandidates, std::uint64_t expectedEpoch,
                        double safetyMargin) noexcept;
    static double bestCoefficient(const NoiseShaperLearner& learner, int index) noexcept;
    static double bestScore(const NoiseShaperLearner& learner) noexcept;
};

// ★ C09S-7 (2026-12-04): RB-8 などが private の遷移関数と currentSession_ を使う。
//   friend 宣言のみで、データメンバーも実行時分岐も持たない（RB-31 が検査する）。
//   定義はテスト TU（src/tests/AudioEngineHarness/C09S7RollbackTests.cpp）にだけ置く。
struct C09S7RollbackTestAccess;

// ★ C09S-7 (2026-12-06): engine 側のテスト用アクセス（設計 §1.4 / §10）。
//   friend 宣言は無条件、定義はテスト TU のみ。製品 TU には存在しない（RB-31）。
struct C09S7EngineTestAccess;

#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
namespace convo::c09s7test
{
    // 定義は RB テスト TU に置く。テストターゲットで未定義ならリンクエラーにし、
    // フックを有効にしたまま定義を忘れる事故をリンク時に落とす（設計 §5.4.1）。
    // 取得ループの各読みの直前に呼ぶ。stage は 0 始まりの読みの通し番号。
    void onSignatureCaptureStage(int stage) noexcept;
    // lifecycle の遷移直後に呼ぶ。from / to は SessionLifecycle を int にした値。
    void onSessionLifecycleChanged(int from, int to) noexcept;
    // sessionMutex 取得直後（既存。設計 §5.4）。
    void onSessionCriticalSectionEntered(const NoiseShaperLearner& learner) noexcept;

    // ★ C09S-7 段階10 r3: Worker の初回 initializeSession() が完了した直後に呼ぶ。
    //   active は「確定した Session が Active か」。テストは isRunning() や固定 sleep
    //   に依存せず、初期化の完了を待ってから Session を差し替える（設計 §5.4.1）。
    void onWorkerInitialSessionInitialized(bool active) noexcept;
    // ★ C09S-7 段階10 r3: publishHealthySnapshot の capture 完了直後（公開 lock の
    //   外）に呼ぶ。テストは capture と公開の間に停止・Session 切替を差し込み、
    //   Session 世代の照合を決定論的に検証する（設計 §7.4.4）。
    void onSnapshotCaptureCompleted() noexcept;
    // ★ C09S-7 段階10 r4: capture を開始する直前（公開 lock の外）に呼ぶ。
    //   テストは「capture 開始 → 実際の stopLearning() → capture 完了」の
    //   順序を固定し、停止開始の境界を跨いだ取得が公開されないことを検証する
    //   （設計 §7.4.4.2 / §19.16）。
    void onSnapshotCaptureStarted() noexcept;
    // ★ C09S-7 段階10 r4 (P0-B #3): 公開の最終 token 照合の直前（learnerSnapshotMutex_
    //   の内側）に呼ぶ。テストはここで stopLearning() の停止境界だけを立て、
    //   「公開の線形化点より後に停止開始が入った」場合に旧 Session が公開されない
    //   ことを決定論的に検証する（設計 §19.16.7）。
    //   呼び出しは atomic 1 回の RMW だけであり、テストはブロックしない
    //   （ロック保持中に待つと publisher が止まり、テスト側の stopLearning() が
    //   join で固まる）。
    void onPublishBeforeFinalTokenCheck() noexcept;

    // ★ PR #310 P1 (2026-12-11): learner の破棄を観測する seam（テスト専用）。
    //   setNoiseShaperType の差し替えが in-flight publish の完了を待ってから
    //   旧 learner を破棄することを、破棄回数で決定論的に検証する。
    //   製品ビルドでは宣言・呼び出しとも存在しない。
    void onLearnerDestructed() noexcept;

    // ★ C09S-7 段階6: 学習ワーカーの 1 周の観測（設計 §9.10.1 の延長）。
    //   path は C09S7CyclePath の値、evaluations はその周の評価回数、
    //   attemptIndex は E2/E7 が出す値。ログを経由せずに実フローを検証する。
    struct CycleObservation
    {
        int path = 0;
        int evaluations = 0;
        int attemptIndex = 0;
        int unstable = 0;
    };
    void onWorkerCycleCompleted(const CycleObservation& observation) noexcept;

    // ★ C09S-7 段階6 (RB-41): 無名 namespace の checkedRateHz() を直接呼ぶ薄い
    //   ラッパー。定義はテスト TU だけに置き、NoiseShaperLearner.cpp の
    //   無名 namespace 内の関数をテストから呼べるようにする（設計 §9.15）。
    [[nodiscard]] int checkedRateHzForTest(double hz) noexcept;

    // ★ C09S-7 段階6 (RB-24 / RB-28 / RB-29 / RB-30): 初期化が
    //   configureEvaluationContexts() / 初期係数計算へ到達したかを観測する。
    //   カウンタの実体は NoiseShaperLearner.cpp の無名 namespace（#if 内）にあり、
    //   ここは読むだけである。製品ビルドでは宣言ごと存在しない（RB-31）。
    [[nodiscard]] int configureCallCountForTest() noexcept;
    [[nodiscard]] int initialCoeffCallCountForTest() noexcept;
    void resetCallCountsForTest() noexcept;
}
#endif

class NoiseShaperLearner
{
public:
    using Status = convo::NoiseShaperLearnerStatus;
    using LearningMode = convo::NoiseShaperLearningMode;
    using Progress = convo::NoiseShaperLearnerProgress;
    using State = convo::NoiseShaperLearnerState;
    using Settings = convo::NoiseShaperLearnerSettings;

    // ★ C-09 (2026-12-04): callback が owner の寿命をまたいで安全にアクセスするための lease。
    //   callback はこの shared state を値で保持し、withOwner() の中だけで owner を触る。
    //   破棄側はデストラクタ先頭の detach() で「以後の callback を no-op」にし、
    //   「実行中の callback の完了」を待つ。JUCE WeakReference は使わない。
    using OwnerLeasePtr = std::shared_ptr<convo::OwnerLease<NoiseShaperLearner>>;

    [[nodiscard]] OwnerLeasePtr ownerLease() const noexcept { return ownerLease_; }

    static constexpr int kOrder = LatticeNoiseShaper::kOrder;

    // ★ C-09 / C09S-1 (2026-12-04): 保存に必要な値を 1 つの値スナップショットに
    //   まとめる。保存ジョブはこの値を owner とは独立に持つため、I/O 中に
    //   learner のメンバーを参照しない。sessionMutex で session 情報と State を
    //   同じ critical section で取得する。
    struct LearnedStateSnapshot
    {
        State state;
        double sampleRate = 0.0;
        int bitDepth = 0;
        std::uint64_t sessionId = 0;
        // ★ C09S-7 (2026-12-06): rollback の 4 要素目（設計 §7.4）。
        //   保存ジョブは参照しない（XML 形式は変えない。設計 §10.2）。
        int adaptiveCoeffBankIndex = 0;
        // ★ C09S-7 段階10 r3: capture 時点の Session run 世代（設計 §7.4.4）。
        //   公開時に learner の現在値と照合し、一致しなければ空へ落とす。
        //   XML には書かない（保存形式は変えない。設計 §10.2）。
        //   ★ r4: 世代だけでなく停止境界ビットを含む token を記録する。
        //   token の完全一致を要求するため、「世代は同じだが停止境界を跨いだ」
        //   場合も不一致として落ちる（設計 §7.4.4.2）。
        std::uint64_t sessionRunToken = 0;
        // capture 時の世代番号（token から復元。診断と表明用）。
        std::uint64_t sessionGeneration = 0;
    };

    struct LearnedState
    {
        std::array<double, kOrder> bestCoefficients;
        std::vector<double> cmaMean;
        double bestScore = 0.0;
        double sampleRate = 0.0;
        int bitDepth = 0;
        int currentPhase = 1;
        double elapsedPlaybackSeconds = 0.0;
    };

    // ============================================================================
    // 追加: 学習設定（Multi-start / 安全マージン / 極配置チェック）
    // ============================================================================
    void setSettings(const Settings& newSettings) noexcept
    {
        settings = newSettings;
    }

    Settings getSettings() const noexcept
    {
        Settings s;
        s.cmaesRestarts = convo::consumeAtomic(settings.cmaesRestarts, std::memory_order_acquire);
        s.coeffSafetyMargin = convo::consumeAtomic(settings.coeffSafetyMargin, std::memory_order_acquire);
        s.enableStabilityCheck = convo::consumeAtomic(settings.enableStabilityCheck, std::memory_order_acquire);
        return s;
    }

    static constexpr int kMaxHistoryPoints = 256;
    static constexpr int kMaxParallelEvaluators = 6;

    // Multi-level normalization constants
    static constexpr int kNumLevels = 4;
    static constexpr double kTargetLevelsDB[kNumLevels] = { -40.0, -30.0, -20.0, -10.0 };
    static constexpr double kMinRMS = 1.0e-5; // -100dB
    static constexpr double kPeakHeadroom = 0.95;
    static constexpr int kMaxSegmentsPerLevel = 4;
    static constexpr int kMaxTrainingSegments = kNumLevels * kMaxSegmentsPerLevel;

    std::array<double, kNumLevels> currentLevelWeights = { 0.4, 0.3, 0.2, 0.1 };

    NoiseShaperLearner(AudioEngine& engineRef,
                       LockFreeRingBuffer<AudioBlock, 4096>& captureQueueRef);
    ~NoiseShaperLearner();

    void startLearning(bool resume = false);
    void stopLearning();
    bool isRunning() const noexcept;

    // ★ C09S-7 段階10 r2（是正 #3）: Snapshot の取得元として「生きている」か。
    //   isRunning() は progress.status だけを見るため、stopLearning() の join 中は
    //   true のままになる（停止は終わっていないが開始もしている）。ここでは
    //   workerState も見て、停止の「開始」と「完了」の両方で false を返す。
    //   atomic 2 個の読みだけであり、sessionMutex も optimizerMutex も取らない
    //   （learnerSnapshotMutex_ の外側から呼べる）。
    [[nodiscard]] bool isSnapshotSourceLive() const noexcept;

    // ★ C09S-7 段階10 r3: Session run の世代（設計 §7.4.4）。
    //   startLearning() / stopLearning() / beginSessionSwitch() で増加する。
    //   capture は取得時の値を LearnedStateSnapshot::sessionGeneration に記録し、
    //   公開側はこの値と現在値を照合する。atomic 1 個の読みであり、
    //   sessionMutex も optimizerMutex も取らない（ロック順序を変えない）。
    [[nodiscard]] std::uint64_t sessionRunGeneration() const noexcept;

    // ★ C09S-7 段階10 r4（設計 §7.4.4.2 / §19.16）: 世代と停止境界を 1 語にまとめた
    //   run token。bit0 が停止境界（1 = 停止開始済み）、bit1 以上が世代である。
    //   停止開始は「bit0 を 1 にする 1 回の RMW」だけであり、これが唯一の
    //   線形化点になる。capture は token をそのまま記録し、公開側は
    //   token の完全一致と bit0 == 0 を 1 回の読みで検査する。
    //   atomic 1 個の読み書きのみで、sessionMutex を取らない。
    //
    //   Stop boundary の意味（重要）:
    //     bit0 は「stopLearning() が始まった」ことを表す。startLearning() まで
    //     下りない。したがって capture が bit0 付きの token を読んだ場合、その
    //     capture は「停止開始後の取得」であり、公開してはならない。
    //     これは WorkerState::Stopping の publish より前に確定するため、
    //     「世代加算と Stopping 公開の間」という窓が存在しない。
    static constexpr std::uint64_t kRunStopBoundaryBit = 1;
    [[nodiscard]] static constexpr std::uint64_t
    runGenerationOf (std::uint64_t token) noexcept { return token >> 1; }
    [[nodiscard]] static constexpr bool
    isRunStopBoundary (std::uint64_t token) noexcept
    {
        return (token & kRunStopBoundaryBit) != 0;
    }
    [[nodiscard]] std::uint64_t sessionRunToken() const noexcept;

    // ★ C09S-7 段階10 r4 (Owner 是正 2026-12-09): Snapshot 公開の線形化点。
    //   `sessionRunToken_` に対する **atomic RMW**（no-op の fetch_or 0）を行い、
    //   変更前の token を返す。`sessionRunToken()` は atomic load であり、
    //   Modification Order に参加しないため、停止開始側の fetchOrAtomic() と
    //   「どちらが先か」を全順序で決められない（acquire load だけでは、
    //   RMW を必ず観測する保証にならない）。
    //
    //   RMW にすることで、この呼び出しと stopLearning() の fetchOrAtomic() は
    //   同じ atomic の Modification Order に並び、次のどちらかに必ずなる。
    //     - この RMW が先  → 返る token に停止境界は無い（公開は停止より前に線形化）
    //     - 停止 RMW が先  → 返る token の bit0 が立っている（公開は空へ落ちる）
    //
    //   mutex は取らない（atomic 1 個）。sessionMutex も learnerSnapshotMutex_ も
    //   追加取得しないため、ロック順序は変わらない。RT スレッドからは呼ばない。
    [[nodiscard]] std::uint64_t linearizeSnapshotPublish() noexcept;

    void setLearningMode(LearningMode mode) noexcept;

    const Progress& getProgress() const noexcept;
    void getState(State& outState) const noexcept;

    // ★ B-15: version 属性の無い learned_state.xml を読んだ場合に true。
    //   自動変換は行わない（明示操作のみ）。UI/ログで警告するためのフラグ。
    [[nodiscard]] bool wasLearnedStateLegacyUnknown() const noexcept
    {
        return convo::consumeAtomic(learnedStateLegacyUnknown_, std::memory_order_acquire);
    }

    void setState(const State& inState) noexcept;

    // ★ C09S-7 (2026-12-06): rollback snapshot の適用（設計 §5）。
    //   4 要素が現在の論理セッションと一致するときだけ State を適用する。
    //   照合と適用は 1 つの sessionMutex 臨界区間で行う（二段階方式の禁止）。
    //   ロック順序は sessionMutex → optimizerMutex（setState が後者を取る）。
    struct RollbackApplyOutcome
    {
        bool applied = false;
        convo::RollbackMatchResult result = convo::RollbackMatchResult::Mismatch;
    };

    [[nodiscard]] RollbackApplyOutcome
    tryApplyRollbackSnapshot (const State& state,
                              const convo::RollbackSessionKey& snapshotSession) noexcept;

    // ★ C09S-7: 拒否ログ用の現在側 4 要素（診断専用。状態を変更しない）。
    [[nodiscard]] convo::RollbackSessionKey currentRollbackSessionKey() const noexcept;

    int copyBestScoreHistory(double* destination, int maxPoints) noexcept;
    void onCoeffBankChanged(int newBankIndex) noexcept;

    double (*candidatePopulationMatrix() noexcept)[CmaEsOptimizer::kDim]
    {
        return reinterpret_cast<double (*)[CmaEsOptimizer::kDim]>(candidatePopulation.get());
    }

    const double (*candidatePopulationMatrix() const noexcept)[CmaEsOptimizer::kDim]
    {
        return reinterpret_cast<const double (*)[CmaEsOptimizer::kDim]>(candidatePopulation.get());
    }

    double* candidateFitnessData() noexcept
    {
        return candidateFitness.get();
    }

    const double* candidateFitnessData() const noexcept
    {
        return candidateFitness.get();
    }

    // ★ C-09 (2026-12-04): sessionMutex → optimizerMutex の順で取得し、session 情報と
    //   State を同一世代として切り出す。保存ジョブへはこの値を渡す。
    [[nodiscard]] LearnedStateSnapshot captureLearnedStateSnapshot() const noexcept;

    // 後方互換の薄いラッパー。内部は captureLearnedStateSnapshot() + 自由関数。
    bool saveLearnedState(const juce::File& file) const;

    // 公開 wrapper。sessionMutex を取得して Unlocked 版を呼ぶ。
    bool loadLearnedState(const juce::File& file);

    // UI 表示用：学習ワーカーが記録したエラーメッセージを返す。
    // エラーがなければ nullptr を返す。
    const char* getErrorMessage() const noexcept
    {
        return convo::consumeAtomic(errorMessage, std::memory_order_acquire);
    }

    void setErrorMessage(const char* msg) noexcept
    {
        convo::publishAtomic(errorMessage, msg, std::memory_order_release);
    }

private:
    // ★ B-07: Issue #278 の同期テスト（NoiseShaperRestoreSyncTests.cpp）だけに開く。
    friend struct NoiseShaperRestoreSyncTestAccess;
    // ★ C09S-7: RB-8 / RB-26 / RB-27 / RB-30 / RB-35 用。定義はテスト TU のみ。
    friend struct C09S7RollbackTestAccess;

    enum class WorkerState : uint8_t
    {
        Idle = 0,
        Starting,
        Running,
        Stopping
    };

    struct SessionSignature
    {
        int sampleRateHz = 0;
        int bitDepth = 0;
        int adaptiveCoeffBankIndex = 0;
        uint64_t sessionId = 0;
    };

    // ★ C09S-7 (2026-12-04): 取得結果を「取得できたか」と分離する（設計 §4.5.2）。
    //   Unstable は署名として表現しない。signature は Captured のときだけ読む。
    enum class SignatureCaptureStatus : std::uint8_t
    {
        Captured = 0,   // 3 要素が 2 回連続で一致した。signature は実測値
        Unstable        // 3 回とも 2 回連続で一致しなかった。signature は不定
    };

    struct SignatureCaptureResult
    {
        SignatureCaptureStatus status = SignatureCaptureStatus::Unstable;
        SessionSignature signature {};   // status == Captured のときだけ読んでよい
    };

    // ★ C09S-7 (2026-12-04): 署名とその有効性を 1 つの構造体で管理する（設計 §4.6）。
    //   signature を単独メンバーにしない。片方だけ更新される瞬間を作らない。
    enum class SessionLifecycle : std::uint8_t
    {
        Empty = 0,       // まだ一度も初期化していない
        Initializing,    // 切替開始。署名は無効。rollback 照合に使ってはならない
        Active,          // 初期化成功。signature が有効
        Failed           // 初期化失敗。署名は無効。次の切替まで維持する
    };

    struct SessionState
    {
        SessionLifecycle lifecycle = SessionLifecycle::Empty;
        SessionSignature signature {};   // lifecycle == Active のときだけ有効
        std::uint64_t generation = 0;    // 遷移ごとに +1（テストの観測用）
        convo::SessionInitFailureReason lastFailure = convo::SessionInitFailureReason::None;
    };

    // 取得の再試行回数。無限ループにしない（設計 §4.5.2）。
    static constexpr int kSignatureCaptureAttempts = 3;

    // ★ v8.3: NoiseShaper ドロップ理由の集計用 enum
    enum class DropReason {
        SampleRate,   // block.sampleRateHz と session.sampleRateHz の不一致
        Session,      // sessionId の不一致
        Reserved,     // 将来拡張用（旧 QueueFull）
        Disabled,     // NoiseShaper learner が無効状態
        Unknown,      // 上記以外
        Count         // 列挙子の個数（std::array サイズ指定用、常に最後）
    };

    struct DrainStats
    {
        int acceptedBlocks = 0;
        int droppedBySession = 0;
        int droppedBySampleRate = 0;
        int droppedByBank = 0;
        // ★ v8.3: DropReason ごとの詳細カウンタ（サマリと内訳の二重管理）
        std::array<int, static_cast<size_t>(DropReason::Count)> dropReasonCounts{};
    };

    struct EvaluationContext
    {
        MklFftEvaluator fftEvaluator;
        LatticeNoiseShaper shaper;
        double shapedLeft[AudioSegment::kLength] = {};
        double shapedRight[AudioSegment::kLength] = {};
        double errorLeft[AudioSegment::kLength] = {};
        double errorRight[AudioSegment::kLength] = {};
    };

    struct EvaluationWorkerSlot
    {
        EvaluationContext context;
        std::jthread thread;
    };

    void workerThreadMain(std::stop_token stopToken);
    void startEvaluationWorkers();
    void stopEvaluationWorkers() noexcept;
    // ★ Bug#8: 停止シーケンス共通化（request_stop + notify + join）
    //   workerState は変更しない。呼び出し側（stopLearning / デストラクタ）が管理する。
    void shutdownWorkerThread() noexcept;
    void configureEvaluationContexts(double sampleRateHz) noexcept;
    void evaluationWorkerMain(int workerIndex, std::stop_token stopToken) noexcept;
    void runEvaluationJobsForWorker(int workerIndex,
                                    int numSegments,
                                    int evaluationBitDepth,
                                    const std::stop_token* stopToken = nullptr) noexcept;
    int evaluatePopulation(int numSegments,
                           int evaluationBitDepth,
                           int& bestCandidateIndex,
                           double& bestCandidateScore,
                           const std::stop_token& stopToken,
                           double safetyMargin);
    void resetLearningSession(const SignatureCaptureResult& captured, bool resume) noexcept;

    // ★ C09S-7 段階10 r4: 新しい run を開始する（世代 +1、停止境界を解除）。
    //   token の 1 回の RMW で行い、停止境界と世代を同時に更新する。
    //   ロックは取らない（atomic 1 個）。
    void beginSessionRun() noexcept;

    // ★ C09S-7 (2026-12-04): 取得整合性と生存状態（設計 §4.5.2 / §4.6）。
    //   取得は 3 要素の二重読みで安定性だけを判定する。内容の妥当性は
    //   SessionLifecycle と照合で別に判定する。
    [[nodiscard]] SignatureCaptureResult captureSessionSignature() noexcept;
    [[nodiscard]] SessionSignature readSessionSignatureAtomics() noexcept;
    [[nodiscard]] static bool sameThreeFields(const SessionSignature& a,
                                              const SessionSignature& b) noexcept;

    // 正規化（設計 §6.2）。sessionMutex は取らない（呼び出し側の区間内で動く）。
    //   raw.sampleRateHz > 0 -> その値 / 範囲内 bank -> 代表値 / 実デバイスレート
    //   決まらなければ sampleRateHz = 0 を返す（呼び出し側が初期化を拒否する）。
    [[nodiscard]] SessionSignature normalizeSessionSignature(
        const SessionSignature& raw) const noexcept;

    // 遷移関数。sessionMutex を呼び出し側が保持している前提（非再帰 mutex の
    // 二重取得を避ける）。
    void beginSessionSwitch() noexcept;
    void commitSessionInitialized(const SessionSignature& normalized) noexcept;
    void abortSessionInitialization(convo::SessionInitFailureReason reason) noexcept;

    // 読み取りは各関数が sessionMutex を内部取得する。
    [[nodiscard]] bool isCurrentSessionActive() const noexcept;
    [[nodiscard]] bool currentActiveSignature(SessionSignature& out) const noexcept;
    [[nodiscard]] convo::SessionInitFailureReason lastInitFailureReason() const noexcept;

    // ★ C09S-7 段階5: 遷移後の SessionState::generation（観測ログの E8 用）。
    //   公開 API は増やさない。test access も不要（private のまま）。
    [[nodiscard]] std::uint64_t sessionGeneration() const noexcept;

    // 再試行待機（設計 §4.7.4）。25 ms 以下のスライスで停止要求を確認する。
    // 待機中にセッション条件を監視しない。停止要求があれば false。
    [[nodiscard]] bool waitForRetryOrStop(std::uint64_t deadlineMs,
                                          const std::stop_token& stopToken) const noexcept;

    [[nodiscard]] static convo::RollbackSessionKey toKey(
        const SessionSignature& signature) noexcept;

    // 初期化の成否は lifecycle で判定する（sampleRateHz != 0 では判定しない）。
    [[nodiscard]] bool initializeSession(const SignatureCaptureResult& captured,
                                         bool resume) noexcept;

    // 失敗記録の薄いラッパー。reason と resume を設定してから純粋関数へ渡す。
    [[nodiscard]] static convo::SessionInitRetryState advanceRetryAfterFailure(
        convo::SessionInitRetryState state,
        const convo::SessionInitRetryInput& input,
        const convo::RollbackSessionKey& normalizedCandidate,
        convo::SessionInitFailureReason reason) noexcept;

    [[nodiscard]] static convo::SessionInitRetryState makeInitialRetryState(
        const convo::SessionInitRetryInput& input,
        const SignatureCaptureResult& captured,
        convo::SessionInitFailureReason reason) noexcept;

    // 再試行入力の組み立て。toKey() だけを行い、正規化はしない（設計 §4.7.3）。
    [[nodiscard]] convo::SessionInitRetryInput makeSessionInitRetryInput(
        const AudioEngine& engineRef, const SignatureCaptureResult& captured,
        std::uint64_t nowMs, bool resume) const noexcept;

    // ★ C09S-7 段階5 (2026-12-06): 観測ログ 1 行の出力。
    //   有効フラグが偽なら何もしない（整形もしない）。
    //   学習ワーカーの非 RT 経路だけが呼ぶ。RT スレッドから呼ばない。
    void writeC09S7Log (const char* event, std::uint64_t tMs,
                        const std::string* sequenceId, const std::uint64_t* attemptIndex,
                        const std::string& body) const;

    // ★ C09S-7 段階5: E9（停止応答）。RB-35 測定時だけ出力する（Owner 決定 §2.3 / §6）。
    void logStopResponse (const convo::C09S7SequenceState& sequenceState,
                          const convo::SessionInitRetryState& retryState) const;

    // ★ C09S-7 段階5 r2: 直近の周の評価回数（テスト用の観測点）。
    //   二重評価が再発したら 2 以上になる。公開 API ではない。
    [[nodiscard]] std::uint32_t cycleEvaluationCountForTest() const noexcept
    {
        return convo::consumeAtomic(c09s7CycleEvaluationCount_, std::memory_order_acquire);
    }

    // ログへ出すプロセス ID（変更しない値なので 1 回だけ解決する）。
    [[nodiscard]] static int processIdForLog() noexcept;


    // Multi-start の本体。初回初期化に成功した後に 1 回だけ呼ぶ（設計 §4.7.5）。
    void runMultiStart(const SessionSignature& activeSession,
                       const std::stop_token& stopToken) noexcept;

    // ★ C-09 (2026-12-04): sessionMutex を保持したまま呼ぶ内部版。
    //   呼び出し側がロックを所有していることを前提とする（非再帰 mutex の
    //   二重取得を避ける）。
    bool loadLearnedStateUnlocked(const juce::File& file);

    // ★ C09S-7 (2026-12-04): Initializing 区間から呼ぶ版。比較対象は
    //   currentSession_ ではなく引数 target（Initializing 中は全 0 のため）。
    bool loadLearnedStateUnlocked(const juce::File& file,
                                  const SessionSignature& target) noexcept;

    // ★ C-09 / C09S-3: 学習ワーカーからの sessionSampleRate 読み取りも
    //   sessionMutex 下に置く（全読み書きの監査対象）。
    // ★ C09S-7: 正本は currentSession_.signature に移した。Active のときだけ
    //   署名のレートを返す（保存・表示用。初期化中の全 0 は「レート 0」で正しい）。
    [[nodiscard]] double currentSessionSampleRate() const noexcept
    {
        std::lock_guard<std::mutex> sessionLock(sessionMutex);
        if (currentSession_.lifecycle != SessionLifecycle::Active)
            return 0.0;
        return static_cast<double>(currentSession_.signature.sampleRateHz);
    }
    DrainStats drainCaptureQueue(const SessionSignature& session) noexcept;
    int buildTrainingSegments() noexcept;
    double evaluateCandidate(EvaluationContext& context,
                             const double* candidateCoefficients,
                             int numSegments,
                             int evaluationBitDepth,
                             double safetyMargin) noexcept;
    double evaluateCandidateMapped(EvaluationContext& context,
                                   const double* mappedCoefficients,
                                   int numSegments,
                                   int evaluationBitDepth) noexcept;
    void precomputeMaskingThresholds(LeveledSegment& seg, double sampleRate) noexcept;
    // 戻り値: 復元と競合せずに結果を確定できたか。
    [[nodiscard]] bool publishGenerationResult(const double* parcor, double score,
                                               int evaluatedCandidates,
                                               std::uint64_t expectedEpoch,
                                               double safetyMargin) noexcept;

    void appendHistoryPoint(double score) noexcept;

    int computePhase(LearningMode mode, double playbackSeconds) const noexcept;
    void applyPhaseParams(LearningMode mode, int phase) noexcept;
    void handleModeSwitch() noexcept;

    AudioEngine& engine;
    LockFreeRingBuffer<AudioBlock, 4096>& captureQueue;
    convo::RCUReader rcuReader;

    std::jthread workerThread;
    std::atomic<WorkerState> workerState { WorkerState::Idle };
    std::atomic<bool> stopRequested { false };
    std::atomic<bool> pendingResume { false };

    // ★ C09S-7 段階5 (2026-12-06): 観測ログ。
    //   diagnosticLogEnabled_ は Worker 起動時に AudioEngine の atomic から
    //   1 回だけコピーする（起動後に切り替わらない）。RT スレッドは読まない。
    std::atomic<bool> diagnosticLogEnabled_ { false };
    // 停止要求が発行された単調時刻（ms）。0 は未発行。
    //   E9（RB-35 測定時のみ）の stop_req_ms に使う。発行は非 RT スレッドのみ。
    std::atomic<std::uint64_t> stopRequestedAtMs_ { 0 };
    // ★ C09S-7 段階10 r3: Session run の世代（設計 §7.4.4）。
    //   capture と公開の間で停止・再開・Session 切替が起きたかを判定する。
    //   書き込みは startLearning() / stopLearning() / beginSessionSwitch() のみ。
    //   RT スレッドは読まない。
    //   ★ r4: bit0 は「停止境界」、bit1 以上が世代番号（設計 §7.4.4.2）。
    //   停止開始は bit0 の set 1 回で表現し、世代加算とは別の RMW にしない。
    //   これにより「停止開始」の線形化点が 1 語の 1 回の RMW に閉じる。
    std::atomic<std::uint64_t> sessionRunToken_ { 0 };
    // ★ C09S-7 段階5 r2: 1 周あたりの評価回数。二重評価の再発検出用。
    std::atomic<std::uint32_t> c09s7CycleEvaluationCount_ { 0 };

    Progress progress;
    Settings settings;
    std::atomic<const char*> errorMessage { nullptr };

    double accumulatedPlaybackSeconds = 0.0;           // Worker thread専用（非atomic）
                                                       // ★ B-07(a): setState() は書かない。
                                                       //   復元は progress へ publish し、worker が
                                                       //   世代境界で取り込む。
    // ★ C09S-7 (2026-12-04): session 情報の正本。sessionMutex が保護する。
    //   署名と有効性を 1 つの構造体で管理し、片方だけ更新される瞬間を作らない。
    SessionState currentSession_;
    std::chrono::steady_clock::time_point lastGenerationStart;
    double generationIntervalSeconds = 0.0;
    std::chrono::steady_clock::time_point lastSaveTime;
    static constexpr auto kSaveInterval = std::chrono::seconds(5);
    std::atomic<bool> modeSwitchRequested {false};
    LearningMode pendingMode {LearningMode::Short};
    LearningMode activeMode {LearningMode::Short};
    int currentPhase = 1;

    // ★ B-15: version 属性の無い learned_state.xml を読んだかどうか。
    std::atomic<bool> learnedStateLegacyUnknown_ { false };

    std::array<State, 6> savedStates {};

    std::unique_ptr<AudioSegmentBuffer> segmentBuffer;  // ★ P0-3: ヒープ専用化
    CmaEsOptimizer optimizer;
    // ★ C-03: the optimizer state (mean/covariance/sigma) is written by the worker
    //   thread and read from message-thread snapshots (getState) and state restore
    //   (setState). Serialize those accesses; audio/RT paths never touch it.
    mutable std::mutex optimizerMutex;
    // ★ C-09 / C09S-3 (2026-12-04): session 情報（currentSession_）の全読み書きを
    //   直列化する。ロック順序は sessionMutex → optimizerMutex に固定する。
    //   逆順の経路を作らない。
    //   （setState() / getState() は optimizerMutex だけを取り sessionMutex を
    //     取らない。この非対称性がデッドロックを防ぐ。）
    mutable std::mutex sessionMutex;
    // ★ review: increments whenever the optimizer state is replaced (setState / restored
    //   mean). The worker discards a generation whose sample was taken before the restore.
    std::atomic<std::uint64_t> optimizerStateEpoch { 0 };
    std::array<EvaluationWorkerSlot, kMaxParallelEvaluators> evaluationWorkers {};
    int activeEvaluationWorkerCount = 1;
    int activeAuxEvaluationWorkerCount = 0;
    std::mutex evaluationDispatchMutex;
    std::condition_variable evaluationDispatchCv;
    std::mutex intervalMutex_;
    std::condition_variable intervalCv_;
    int pendingEvaluationSegmentCount = 0;
    int pendingEvaluationBitDepth = 24;
    std::atomic<int> completedAuxEvaluationWorkers{0};
    std::atomic<uint32_t> evaluationDispatchSerial{0};
    bool evaluationWorkersShouldExit = false;
    std::atomic<int> nextEvaluationCandidateIndex { 0 };
    convo::ScopedAlignedPtr<double> candidatePopulation;
    convo::ScopedAlignedPtr<double> candidateFitness;

    // ★ B03: Generation 単位で共有する vdTanh 結果 (64バイトアライメント)
    convo::ScopedAlignedPtr<double> sharedMappedPopulation;

    std::array<LeveledSegment, kMaxSegmentsPerLevel> levelBuckets[kNumLevels] = {};
    int levelBucketCounts[kNumLevels] = {};

    std::array<std::atomic<double>, kOrder> bestCoefficients {};
    std::array<double, kMaxHistoryPoints> bestScoreHistory {};
    std::atomic<int> historyCount { 0 };
    // bestScoreHistory リングバッファの書き込み先インデックス（historyMutex 保護下で使用）
    int historyHead { 0 };
    std::mutex historyMutex;

    // ★ C-09 (2026-12-04): callback と破棄の排他を担う owner lease。
    //   dtor 先頭で detach() し、実行中の callback の完了を待つ。
    OwnerLeasePtr ownerLease_ { std::make_shared<convo::OwnerLease<NoiseShaperLearner>>() };
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(NoiseShaperLearner)
};
