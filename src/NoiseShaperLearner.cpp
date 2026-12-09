#include "NoiseShaperLearner.h"
#include "AppDataRoot.h"       // ★ Phase 4E: 設定ルートの単一解決点
#include "AudioEngine.h"
#include "InputInspection.h"               // ★ B-05: XML のサイズ・深さ検査
#include "learner/LearnedStateMigration.h"   // ★ B-15: 形式の世代
#include "learner/SegmentBufferAllocation.h"   // ★ #265: 確保失敗を例外にしない
#include "core/ThreadAffinityManager.h"
#include <JuceHeader.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>
#include <mkl_vml.h>
#include <xmmintrin.h>  // _MM_SET_FLUSH_ZERO_MODE
#include <pmmintrin.h>  // _MM_SET_DENORMALS_ZERO_MODE

// ★ C09S-7 (2026-12-04): 純粋ヘッダの定数が AudioEngine.h の実定数と一致することを
//   固定する。RollbackSessionMatch.h は RT 依存を避けるため AudioEngine.h を
//   include しないため、値の一致はここでコンパイル時に落とす（設計 §6.9）。
static_assert(convo::kRollbackCoeffBankCount == kNumAdaptiveCoeffBanks,
              "C09S-7: kRollbackCoeffBankCount must equal kNumAdaptiveCoeffBanks");
static_assert(convo::kRollbackSampleRateBankCount == kAdaptiveNoiseShaperSampleRateBankCount,
              "C09S-7: sample rate bank count mismatch");
static_assert(convo::kRollbackBitDepthCount == kAdaptiveBitDepthCount,
              "C09S-7: bit depth count mismatch");
static_assert(convo::kRollbackLearningModeCount == kLearningModeCount,
              "C09S-7: learning mode count mismatch");

namespace
{
    constexpr double kOutputHeadroom = 0.8912509381337456;
    constexpr int kSegmentHop = AudioSegment::kLength / 2;
    constexpr int kRecentSampleRequest = AudioSegment::kLength + (kSegmentHop * (NoiseShaperLearner::kMaxTrainingSegments - 1));
    juce::ThreadPool g_saveThreadPool(1);

    // ★ C09S-7 (2026-12-06): captureSessionSignature() と engineRateHz() が共有する
    //   唯一の変換規則。変換不能は「実測値 0」ではなく「取得失敗」として返す
    //   （設計 §6.2.4）。NaN / ±無限 / 0 以下 / int 範囲外を未定義動作にしない。
    [[nodiscard]] int checkedRateHz(double hz) noexcept
    {
        if (! std::isfinite(hz))
            return convo::kRateCaptureFailed;
        if (hz <= 0.0)
            return convo::kRateCaptureFailed;
        // llround の定義域へ入る前に、int で表せない大きさを弾く（2^31）。
        if (hz >= 2147483648.0)
            return convo::kRateCaptureFailed;
        const long long rounded = std::llround(hz);
        if (rounded <= 0 || rounded > static_cast<long long>(std::numeric_limits<int>::max()))
            return convo::kRateCaptureFailed;
        return static_cast<int>(rounded);
    }

    [[nodiscard]] int engineRateHz(const AudioEngine& engine) noexcept
    {
        return checkedRateHz(engine.getSampleRate());
    }

    [[nodiscard]] std::uint64_t steadyClockMs() noexcept
    {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    // テスト専用カウンタ（製品ビルドでは宣言も加算も存在しない。RB-31）。
    int g_configureCallCount = 0;
    int g_initialCoeffCallCount = 0;
#endif
}   // namespace (checkedRateHz を c09s7test から呼ぶため、ここで一度閉じる)

#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
namespace convo::c09s7test
{
    // ★ C09S-7 段階6 (RB-41): checkedRateHz() の薄いラッパー。
    //   変換規則の実装は 1 か所（上の無名 namespace）だけに置き、ここは呼ぶだけ
    //   である（RB-32 B-20 が「定義が 1 か所」であることを構造で検査する）。
    int checkedRateHzForTest(double hz) noexcept
    {
        return checkedRateHz(hz);
    }

    // ★ C09S-7 段階6: カウンタの読み取り・リセット（定義はこの TU のみ）。
    int configureCallCountForTest() noexcept { return g_configureCallCount; }
    int initialCoeffCallCountForTest() noexcept { return g_initialCoeffCallCount; }
    void resetCallCountsForTest() noexcept
    {
        g_configureCallCount = 0;
        g_initialCoeffCallCount = 0;
    }
}   // namespace convo::c09s7test
#endif

namespace
{

    uint64_t hashLearningSeed(uint64_t seed, uint64_t value) noexcept
    {
        seed ^= value + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2);
        return seed;
    }

    uint64_t makeDeterministicRestartSeed(int sampleRateHz,
                                          int bitDepth,
                                          int bankIndex,
                                          uint64_t sessionId,
                                          int restartIndex) noexcept
    {
        uint64_t seed = 0x4e4f495345534850ull;
        seed = hashLearningSeed(seed, static_cast<uint64_t>(sampleRateHz));
        seed = hashLearningSeed(seed, static_cast<uint64_t>(bitDepth));
        seed = hashLearningSeed(seed, static_cast<uint64_t>(bankIndex));
        seed = hashLearningSeed(seed, sessionId);
        seed = hashLearningSeed(seed, static_cast<uint64_t>(restartIndex));
        return seed;
    }
}

NoiseShaperLearner::NoiseShaperLearner(AudioEngine& engineRef,
                                       LockFreeRingBuffer<AudioBlock, 4096>& captureQueueRef)
    : engine(engineRef),
    // lastSaveTime の初期化（コンストラクタ本体で行う）
      captureQueue(captureQueueRef),
      rcuReader(engineRef.getRetireRouter(),
                convo::readerTagTable().resolve("NoiseShaperLearner"))
{
    // ★ C-09 (2026-12-04): callback 用の owner lease を確立する。
    if (ownerLease_ != nullptr)
        ownerLease_->attach(this);

    const size_t populationCount = static_cast<size_t>(CmaEsOptimizer::kPopulation * CmaEsOptimizer::kDim);
    const size_t fitnessCount = static_cast<size_t>(CmaEsOptimizer::kPopulation);

    // ★ C-28: makeAlignedArray() throws std::bad_alloc, so the nullptr checks below were
    //   dead code and the constructor threw out of the factory instead of reporting a
    //   status. The nothrow factory makes the graceful failure path reachable.
    auto populationBuffer = convo::makeAlignedArray_nothrow<double>(populationCount);
    auto fitnessBuffer = convo::makeAlignedArray_nothrow<double>(fitnessCount);
    jassert(populationBuffer.get() != nullptr && fitnessBuffer.get() != nullptr);
    if (populationBuffer.get() == nullptr || fitnessBuffer.get() == nullptr)
    {
        DBG_LOG("[NoiseShaperLearner] failed to allocate candidate buffers");
        convo::publishAtomic(errorMessage, "Failed to allocate candidate buffers", std::memory_order_release);
        convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
        return;
    }
    candidatePopulation = std::move(populationBuffer);
    candidateFitness = std::move(fitnessBuffer);

    // ★ P0-3: AudioSegmentBuffer をヒープに確保（Factory経由）
    // ★ #265: create() は失敗時に std::bad_alloc を送出する（B-1）。従来の nullptr 判定は
    //   到達しないデッドコードで、OOM 時は例外がコンストラクタの外へ抜けていた。
    //   境界で受けて nullptr に落とし、候補バッファ（nothrow）と同じ失敗時の意味論に揃える。
    segmentBuffer = convo::learner::createSegmentBufferNoThrow();
    if (!segmentBuffer)
    {
        DBG_LOG("[NoiseShaperLearner] failed to allocate AudioSegmentBuffer");
        convo::publishAtomic(errorMessage, "Failed to allocate AudioSegmentBuffer", std::memory_order_release);
        convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
        return;
    }

    for (auto& c : bestCoefficients)
        convo::publishAtomic(c, 0.0, std::memory_order_release);

    const unsigned int hardwareThreadCount = std::thread::hardware_concurrency();
    lastSaveTime = std::chrono::steady_clock::now();
    const int usableWorkerCount = hardwareThreadCount > 1
        ? static_cast<int>(hardwareThreadCount) - 1
        : 1;
    activeEvaluationWorkerCount = std::max(1, std::min(usableWorkerCount, kMaxParallelEvaluators));
    activeAuxEvaluationWorkerCount = std::max(0, activeEvaluationWorkerCount - 1);
}

NoiseShaperLearner::~NoiseShaperLearner()
{
    // ★ C-09 (2026-12-04): 保存 thread pool ジョブ / Message Thread 通知が
    //   owner を触り終えるまで待つ。以後の callback は withOwner() が no-op になる。
    if (ownerLease_ != nullptr)
        ownerLease_->detach();

    // ★ Bug#8: shutdownWorkerThread に一本化。デストラクタでは Idle に遷移しない。
    //   ★ C09S-7 段階10 r4 (Owner 指示 5): デストラクタ経由の停止でも、公開側の
    //   線形化 RMW (linearizeSnapshotPublish) が停止を観測できるよう、必ず
    //   停止境界 bit0 を立てる。ここを落とすと「~NoiseShaperLearner で Stopping に
    //   したが token は立っていない」窓ができ、b3 の RMW が停止前に線形化してしまう。
    //   stopLearning() と同じ 1 回の RMW であり、順序は既存のまま（RMW → publish）。
    (void) convo::fetchOrAtomic(sessionRunToken_, kRunStopBoundaryBit,
                                std::memory_order_acq_rel);
    convo::publishAtomic(workerState, WorkerState::Stopping, std::memory_order_release);
    shutdownWorkerThread();
}

void NoiseShaperLearner::startLearning(bool resume)
{
    juce::Logger::writeToLog("[NoiseShaperLearner] startLearning enter resume=" + juce::String(static_cast<int>(resume)));

    if (candidatePopulationMatrix() == nullptr || candidateFitnessData() == nullptr)
    {
        juce::Logger::writeToLog("[NoiseShaperLearner] startLearning aborted: candidate buffers unavailable"
            + juce::String(" pop=") + juce::String(candidatePopulationMatrix() == nullptr ? "null" : "ok")
            + juce::String(" fit=") + juce::String(candidateFitnessData() == nullptr ? "null" : "ok"));
        convo::publishAtomic(errorMessage, "Candidate buffers unavailable", std::memory_order_release);
        convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
        return;
    }

    // 前回セッション残骸のクリーンアップ
    // ★ Bug#8: stopLearning 内で join まで完結するため、個別の join は不要
    if (isRunning() || workerThread.joinable() || convo::consumeAtomic(workerState, std::memory_order_acquire) != WorkerState::Idle)
    {
        juce::Logger::writeToLog("[NoiseShaperLearner] startLearning: cleaning up previous session");
        stopLearning();
    }

    // 全フラグを明示リセット
    convo::publishAtomic(stopRequested, false, std::memory_order_release);
    convo::publishAtomic(errorMessage, nullptr, std::memory_order_release);

    WorkerState expectedState = WorkerState::Idle;
    // Transition:
    // Idle -> Starting
    if (!convo::compareExchangeAtomic(workerState,
                                      expectedState,
                                      WorkerState::Starting,
                                      std::memory_order_acq_rel,
                                      std::memory_order_acquire))
    {
        return;
    }

    convo::publishAtomic(pendingResume, resume, std::memory_order_release);

    // ★ C09S-7 段階10 r3: 新しい run の世代を開始する。この時点より前に
    //   capture した Snapshot は、以後の公開で世代不一致として捨てられる
    //   （設計 §7.4.4）。Starting を一律に拒否しない契約は変えない
    //   （isSnapshotSourceLive() は Starting を除外しない）。
    //   ★ r4: 停止境界ビットを落として世代を +1 する（1 回の RMW）。
    //   停止境界は「停止開始から次の start まで」を表す。新しい run の開始で
    //   境界を解除するため、再開後の capture は再び公開対象になる。
    beginSessionRun();

    convo::publishAtomic(progress.status, Status::WaitingForAudio, std::memory_order_release);
    convo::publishAtomic(progress.iteration, 0, std::memory_order_release);
    convo::publishAtomic(progress.segmentCount, 0, std::memory_order_release);
    convo::publishAtomic(progress.bestScore, 0.0, std::memory_order_release);
    convo::publishAtomic(progress.latestScore, 0.0, std::memory_order_release);
    convo::publishAtomic(progress.elapsedPlaybackSeconds, 0.0, std::memory_order_release);
    convo::publishAtomic(progress.currentPhase, 1, std::memory_order_release);
    accumulatedPlaybackSeconds = 0.0;
    currentPhase = 1;
    if (segmentBuffer) segmentBuffer->clear();
    convo::publishAtomic(historyCount, 0, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(historyMutex);
        bestScoreHistory.fill(0.0);
        historyHead = 0;
    }

    activeMode = pendingMode;
    convo::publishAtomic(progress.learningMode, static_cast<int>(activeMode), std::memory_order_release);
    lastGenerationStart = std::chrono::steady_clock::time_point{};
    applyPhaseParams(activeMode, currentPhase);

    try
    {
        juce::Logger::writeToLog("[NoiseShaperLearner] startLearning: spawning worker thread");
        workerThread = std::jthread([this](std::stop_token stopToken)
        {
            juce::Logger::writeToLog("[NoiseShaperLearner] worker thread started");
            workerThreadMain(stopToken);
            juce::Logger::writeToLog("[NoiseShaperLearner] worker thread exited");
        });
    }
    catch (const std::exception& e)
    {
        juce::Logger::writeToLog(juce::String("[NoiseShaperLearner] failed to start worker thread: ") + juce::String(e.what()));
        convo::publishAtomic(errorMessage, "Failed to start learning thread", std::memory_order_release);
        convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
        convo::publishAtomic(workerState, WorkerState::Idle, std::memory_order_release);
    }
    catch (...)
    {
        juce::Logger::writeToLog("[NoiseShaperLearner] failed to start worker thread: unknown error");
        convo::publishAtomic(errorMessage, "Unknown error starting worker thread", std::memory_order_release);
        convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
        convo::publishAtomic(workerState, WorkerState::Idle, std::memory_order_release);
    }
}

void NoiseShaperLearner::stopLearning()
{
    // ★ C09S-7 段階10 r3: 停止開始で run 世代を進める。この時点で capture 済みの
    //   Snapshot は、join 完了後に公開されても世代不一致になり空へ落ちる
    //   （設計 §7.4.4）。
    //   ★ r4: 停止開始は「token の bit0 を 1 にする 1 回の RMW」であり、
    //   これが唯一の線形化点である（設計 §7.4.4.2）。世代加算と Stopping 公開を
    //   別々の atomic に分けない。分けると、その間に始まった capture が
    //   「新世代 + 旧 Session」を組み合わせ、live 判定を通過し得る（Owner 指摘）。
    (void) convo::fetchOrAtomic(sessionRunToken_, kRunStopBoundaryBit,
                                std::memory_order_acq_rel);

    // ★ Bug#8: shutdownWorkerThread に一本化。joinable 判定は内部で行う。
    convo::publishAtomic(workerState, WorkerState::Stopping, std::memory_order_release);
    shutdownWorkerThread();

    // ★ shutdownWorkerThread が joinable=false で即座に戻った場合も Stopping のまま残らないよう遷移
    convo::publishAtomic(workerState, WorkerState::Idle, std::memory_order_release);
    convo::publishAtomic(pendingResume, false, std::memory_order_release);
    convo::publishAtomic(progress.status, Status::Idle, std::memory_order_release);
    convo::publishAtomic(errorMessage, nullptr, std::memory_order_release);
}

// ★ Bug#8: 停止シーケンス共通化ヘルパー
void NoiseShaperLearner::shutdownWorkerThread() noexcept
{
    if (!workerThread.joinable())
        return;  // 既に停止済み: 何もしない
    // self-join 防止
    jassert(std::this_thread::get_id() != workerThread.get_id());
    if (std::this_thread::get_id() == workerThread.get_id())
        std::terminate();
    convo::publishAtomic(stopRequested, true, std::memory_order_release);
    // ★ C09S-7 段階5: 停止要求の発行時刻（E9 の stop_req_ms）。0 は未発行。
    convo::publishAtomic(stopRequestedAtMs_,
                         static_cast<std::uint64_t>(
                             std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch()).count()),
                         std::memory_order_release);
    workerThread.request_stop();
    // 全 Condition Variable を通知
    evaluationDispatchCv.notify_all();
    intervalCv_.notify_all();
    workerThread.join();
}

void NoiseShaperLearner::setLearningMode(LearningMode mode) noexcept
{
    pendingMode = mode;
    convo::publishAtomic(modeSwitchRequested, true, std::memory_order_release);

    if (!isRunning())
    {
        activeMode = mode;
        convo::publishAtomic(progress.learningMode, static_cast<int>(activeMode), std::memory_order_release);
    }
}

int NoiseShaperLearner::computePhase(LearningMode mode, double playbackSeconds) const noexcept
{
    // Phase 1: 初期探索, Phase 2: 収束, Phase 3: 微調整
    switch (mode)
    {
        case LearningMode::Shortest:
            if (playbackSeconds < 5.0) return 1;
            if (playbackSeconds < 10.0) return 2;
            return 3;
        case LearningMode::Short:
            if (playbackSeconds < 10.0) return 1;
            if (playbackSeconds < 20.0) return 2;
            return 3;
        case LearningMode::Middle:
            if (playbackSeconds < 30.0) return 1;
            if (playbackSeconds < 60.0) return 2;
            return 3;
        case LearningMode::Long:
            if (playbackSeconds < 60.0) return 1;
            if (playbackSeconds < 120.0) return 2;
            return 3;
        case LearningMode::Ultra:
            if (playbackSeconds < 120.0) return 1;
            if (playbackSeconds < 240.0) return 2;
            return 3;
        case LearningMode::Continuous:
            if (playbackSeconds < 30.0) return 1;
            if (playbackSeconds < 60.0) return 2;
            return 3;
    }
    return 1;
}

void NoiseShaperLearner::applyPhaseParams(LearningMode mode, int phase) noexcept
{
    CmaEsOptimizer::Params optParams;

    // Phase params based on mode and phase
    switch (mode)
    {
        case LearningMode::Shortest:
            generationIntervalSeconds = (phase == 1) ? 0.25 : ((phase == 2) ? 0.5 : 1.0);
            optParams.covRetentionTarget = (phase == 1) ? 0.80 : ((phase == 2) ? 0.85 : 0.90);
            optParams.covRetentionStep = 0.02;
            break;
        case LearningMode::Short:
            generationIntervalSeconds = (phase == 1) ? 0.5 : ((phase == 2) ? 1.0 : 2.0);
            optParams.covRetentionTarget = (phase == 1) ? 0.85 : ((phase == 2) ? 0.90 : 0.95);
            optParams.covRetentionStep = 0.01;
            break;
        case LearningMode::Middle:
            generationIntervalSeconds = (phase == 1) ? 1.0 : ((phase == 2) ? 2.0 : 4.0);
            optParams.covRetentionTarget = (phase == 1) ? 0.90 : ((phase == 2) ? 0.95 : 0.98);
            optParams.covRetentionStep = 0.005;
            break;
        case LearningMode::Long:
            generationIntervalSeconds = (phase == 1) ? 2.0 : ((phase == 2) ? 4.0 : 8.0);
            optParams.covRetentionTarget = (phase == 1) ? 0.95 : ((phase == 2) ? 0.98 : 0.99);
            optParams.covRetentionStep = 0.002;
            break;
        case LearningMode::Ultra:
            generationIntervalSeconds = (phase == 1) ? 4.0 : ((phase == 2) ? 8.0 : 16.0);
            optParams.covRetentionTarget = (phase == 1) ? 0.98 : ((phase == 2) ? 0.99 : 0.995);
            optParams.covRetentionStep = 0.001;
            break;
        case LearningMode::Continuous:
            generationIntervalSeconds = (phase == 1) ? 1.0 : ((phase == 2) ? 2.0 : 4.0);
            optParams.covRetentionTarget = (phase == 1) ? 0.90 : ((phase == 2) ? 0.95 : 0.98);
            optParams.covRetentionStep = 0.005;
            break;
    }

    // Adjust level weights based on phase
    if (phase == 1)
    {
        // Phase 1: Focus on high-level signals for stability
        currentLevelWeights = { 0.1, 0.2, 0.3, 0.4 };
    }
    else if (phase == 2)
    {
        // Phase 2: Balanced evaluation
        currentLevelWeights = { 0.25, 0.25, 0.25, 0.25 };
    }
    else
    {
        // Phase 3: Focus on low-level signals for idle tone detection
        currentLevelWeights = { 0.5, 0.3, 0.1, 0.1 };
    }

    {
        std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
        optimizer.setParams(optParams);
    }
}

void NoiseShaperLearner::handleModeSwitch() noexcept
{
    if (!convo::consumeAtomic(modeSwitchRequested, std::memory_order_acquire))
        return;

    // Save current state to AudioEngine
    State currentState;
    getState(currentState);
    const double sr = engine.getSampleRate();
    const int bd = engine.getDitherBitDepth();
    int bankIndex = AudioEngine::getAdaptiveCoeffBankIndex(sr, bd, activeMode);
    engine.setAdaptiveNoiseShaperState(bankIndex, currentState);

    activeMode = pendingMode;
    convo::publishAtomic(progress.learningMode, static_cast<int>(activeMode), std::memory_order_release);

    // Load new state from AudioEngine
    bankIndex = AudioEngine::getAdaptiveCoeffBankIndex(sr, bd, activeMode);
    State newState;
    if (engine.getAdaptiveNoiseShaperState(bankIndex, newState) && newState.iteration > 0)
    {
        setState(newState);
        // ★ B-07(a): setState() no longer writes worker-owned fields. This call path IS the
        //   worker thread, so adopt the restored clock/phase here to keep the mode-switch
        //   semantics (phase recomputed from the restored elapsed time).
        accumulatedPlaybackSeconds =
            convo::consumeAtomic(progress.elapsedPlaybackSeconds, std::memory_order_acquire);
        currentPhase = convo::consumeAtomic(progress.currentPhase, std::memory_order_acquire);
    }
    else
    {
        // Initialize if no saved state
        double initialCoefficients[kOrder] = {};
        engine.getAdaptiveCoefficientsForSampleRateAndBitDepth(sr, bd, initialCoefficients, kOrder);
        {
            std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
            optimizer.initFromParcor(initialCoefficients);
        }

        for (int i = 0; i < kOrder; ++i)
            convo::publishAtomic(bestCoefficients[static_cast<size_t>(i)], initialCoefficients[i], std::memory_order_release);

        accumulatedPlaybackSeconds = 0.0;
        convo::publishAtomic(progress.iteration, 0, std::memory_order_release);
        convo::publishAtomic(progress.bestScore, 0.0, std::memory_order_release);
        convo::publishAtomic(progress.latestScore, 0.0, std::memory_order_release);
        convo::publishAtomic(progress.processCount, 0, std::memory_order_release);
        convo::publishAtomic(progress.totalGenerations, 0, std::memory_order_release);
    }

    // 現在の再生時間に基づいてフェーズを再計算し、パラメータを適用
    currentPhase = computePhase(activeMode, accumulatedPlaybackSeconds);
    convo::publishAtomic(progress.currentPhase, currentPhase, std::memory_order_release);
    applyPhaseParams(activeMode, currentPhase);

    convo::publishAtomic(modeSwitchRequested, false, std::memory_order_release);
}

bool NoiseShaperLearner::isRunning() const noexcept
{
    return convo::consumeAtomic(progress.status, std::memory_order_acquire) == Status::Running
        || convo::consumeAtomic(progress.status, std::memory_order_acquire) == Status::WaitingForAudio;
}

bool NoiseShaperLearner::isSnapshotSourceLive() const noexcept
{
    // ★ C09S-7 段階10 r2（是正 #3）: 停止の「開始」と「完了」の両方で false。
    //   - stopLearning() は最初に workerState = Stopping を publish し、join の後に
    //     progress.status = Idle を publish する。
    //   - progress.status だけを見ると、join 中（停止処理の途中）は WaitingForAudio の
    //     ままなので true を返し得る。これが r1 の穴だった。workerState を見れば
    //     停止開始時点で Stopping になり、以降は false に落ちる。
    //   - 停止完了後は progress.status が Idle になり、isRunning() が false を返す。
    //     したがって「Stopping でない」だけでは足りず、isRunning() との論理積を取る。
    //   - Starting は除外しない。startLearning() 直後は progress.status が
    //     WaitingForAudio になり、worker スレッドがセッションを確定する前でも
    //     既存のセッション（Active のまま残っている）は有効である。r2.3 の
    //     valid 契約（sessionId != 0 かつ学習中）を変えない。
    //   - atomic 2 個の読みであり、sessionMutex を取らない。呼び出し側は
    //     learnerSnapshotMutex_ の外でも内側でも呼べる。
    if (convo::consumeAtomic(workerState, std::memory_order_acquire) == WorkerState::Stopping)
        return false;

    return convo::consumeAtomic(progress.status, std::memory_order_acquire) == Status::Running
        || convo::consumeAtomic(progress.status, std::memory_order_acquire) == Status::WaitingForAudio;
}

const NoiseShaperLearner::Progress& NoiseShaperLearner::getProgress() const noexcept
{
    return progress;
}

void NoiseShaperLearner::getState(State& outState) const noexcept
{
    // ★ C-03: snapshot and worker update must not overlap.
    std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
    optimizer.serializeTo(outState.mean, outState.covarianceUpperTriangle, outState.sigma);
    for (int i = 0; i < kOrder; ++i)
        outState.bestCoefficients[i] = convo::consumeAtomic(bestCoefficients[i], std::memory_order_acquire);
    // ★ review: the save job runs on another thread. accumulatedPlaybackSeconds and
    //   currentPhase are plain worker-owned fields, so read the published copies instead.
    outState.elapsedPlaybackSeconds = convo::consumeAtomic(progress.elapsedPlaybackSeconds, std::memory_order_acquire);
    outState.currentPhase = convo::consumeAtomic(progress.currentPhase, std::memory_order_acquire);
    outState.iteration = convo::consumeAtomic(progress.iteration, std::memory_order_acquire);
    outState.bestScore = convo::consumeAtomic(progress.bestScore, std::memory_order_acquire);
    outState.processCount = convo::consumeAtomic(progress.processCount, std::memory_order_acquire);
    outState.totalGenerations = convo::consumeAtomic(progress.totalGenerations, std::memory_order_acquire);
}

void NoiseShaperLearner::setState(const State& inState) noexcept
{
    // ★ C-03: state restore must not overlap a worker update.
    std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
    optimizer.deserializeFrom(inState.mean, inState.covarianceUpperTriangle, inState.sigma);
    convo::fetchAddAtomic(optimizerStateEpoch, std::uint64_t{1}, std::memory_order_acq_rel);
    for (int i = 0; i < kOrder; ++i)
        convo::publishAtomic(bestCoefficients[i], inState.bestCoefficients[i], std::memory_order_release);
    // ★ B-07(a): accumulatedPlaybackSeconds / currentPhase are worker-owned plain fields.
    //   setState() is also called from the message thread (AudioEngine::Timer recovery), so
    //   writing them here would race with the worker loop. Publish the restored values and
    //   let the worker adopt them at the next generation boundary; the public view
    //   (progress) is already consistent with the restored state at return.
    convo::publishAtomic(progress.iteration, inState.iteration, std::memory_order_release);
    convo::publishAtomic(progress.bestScore, inState.bestScore, std::memory_order_release);
    convo::publishAtomic(progress.elapsedPlaybackSeconds, inState.elapsedPlaybackSeconds, std::memory_order_release);
    convo::publishAtomic(progress.currentPhase, inState.currentPhase, std::memory_order_release);
    convo::publishAtomic(progress.processCount, inState.processCount, std::memory_order_release);
    convo::publishAtomic(progress.totalGenerations, inState.totalGenerations, std::memory_order_release);
}

int NoiseShaperLearner::copyBestScoreHistory(double* destination, int maxPoints) noexcept
{
    if (destination == nullptr || maxPoints <= 0)
        return 0;

    const std::scoped_lock<std::mutex> lock(historyMutex);
    const int count = convo::consumeAtomic(historyCount, std::memory_order_acquire);
    const int available = std::min(count, maxPoints);
    if (available <= 0)
        return 0;

    if (count < kMaxHistoryPoints)
    {
        for (int i = 0; i < available; ++i)
            destination[i] = bestScoreHistory[static_cast<size_t>(i)];
    }
    else
    {
        for (int i = 0; i < available; ++i)
        {
            const int idx = (historyHead + i) % kMaxHistoryPoints;
            destination[i] = bestScoreHistory[static_cast<size_t>(idx)];
        }
    }

    return available;
}

void NoiseShaperLearner::onCoeffBankChanged(int newBankIndex) noexcept
{
    juce::ignoreUnused(newBankIndex);
    // The worker thread will detect the change via captureSessionSignature() and reset the session.
}

void NoiseShaperLearner::startEvaluationWorkers()
{
    if (activeAuxEvaluationWorkerCount <= 0)
        return;

    // 既存ワーカーを完全終了
    {
        const std::scoped_lock<std::mutex> lock(evaluationDispatchMutex);
        evaluationWorkersShouldExit = true;
    }
    evaluationDispatchCv.notify_all();

    for (int workerIndex = 1; workerIndex < activeEvaluationWorkerCount; ++workerIndex)
    {
        auto& slot = evaluationWorkers[static_cast<size_t>(workerIndex)];
        if (slot.thread.joinable())
            slot.thread.join();
    }

    {
        const std::scoped_lock<std::mutex> lock(evaluationDispatchMutex);
        evaluationWorkersShouldExit = false;
        convo::publishAtomic(completedAuxEvaluationWorkers, 0, std::memory_order_release);
        convo::publishAtomic(evaluationDispatchSerial, 0, std::memory_order_release);
    }

    for (int workerIndex = 1; workerIndex < activeEvaluationWorkerCount; ++workerIndex)
    {
        auto& slot = evaluationWorkers[static_cast<size_t>(workerIndex)];
        try
        {
            slot.thread = std::jthread([this, workerIndex](std::stop_token stopToken)
            {
                evaluationWorkerMain(workerIndex, stopToken);
            });
        }
        catch (const std::exception&)
        {
            DBG_LOG("[NoiseShaperLearner] failed to start evaluation worker");
            convo::publishAtomic(errorMessage, "Failed to start evaluation worker", std::memory_order_release);
            convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
            break;
        }
        catch (...)
        {
            convo::publishAtomic(errorMessage, "Unknown error starting evaluation worker", std::memory_order_release);
            convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
            break;
        }
    }
}

void NoiseShaperLearner::stopEvaluationWorkers() noexcept
{
    if (activeAuxEvaluationWorkerCount <= 0)
        return;

    {
        const std::scoped_lock<std::mutex> lock(evaluationDispatchMutex);
        evaluationWorkersShouldExit = true;
    }
    evaluationDispatchCv.notify_all();

    for (int workerIndex = 1; workerIndex < activeEvaluationWorkerCount; ++workerIndex)
    {
        auto& slot = evaluationWorkers[static_cast<size_t>(workerIndex)];
        if (slot.thread.joinable())
            slot.thread.join();
    }

    {
        const std::scoped_lock<std::mutex> lock(evaluationDispatchMutex);
        evaluationWorkersShouldExit = false;
        completedAuxEvaluationWorkers = 0;
        pendingEvaluationSegmentCount = 0;
        pendingEvaluationBitDepth = 24;
    }
}

void NoiseShaperLearner::configureEvaluationContexts(double sampleRateHz) noexcept
{
    for (int workerIndex = 0; workerIndex < activeEvaluationWorkerCount; ++workerIndex)
        evaluationWorkers[static_cast<size_t>(workerIndex)].context.fftEvaluator.configureForSampleRate(sampleRateHz);
}

void NoiseShaperLearner::evaluationWorkerMain(int workerIndex, std::stop_token stopToken) noexcept
{
    engine.getAffinityManager().applyCurrentThreadPolicy(ThreadType::LearnerEval, workerIndex);

    // FTZ/DAZ をスレッド開始時に設定する（スレッドローカルフラグ）。
    // 評価ワーカーは MKL DFTI および LatticeNoiseShaper を使用するため、
    // デノーマル数による CPU 速度低下を防ぐために必須。
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);

    uint32_t observedDispatchSerial = 0;

    for (;;)
    {
        try
        {
            int segmentCount = 0;
            int evaluationBitDepth = 24;

            {
                std::unique_lock<std::mutex> lock(evaluationDispatchMutex);
                evaluationDispatchCv.wait(lock, [&]
                {
                    return evaluationWorkersShouldExit
                        || stopToken.stop_requested()
                        || convo::consumeAtomic(evaluationDispatchSerial, std::memory_order_acquire) != observedDispatchSerial;
                });

                if (evaluationWorkersShouldExit || stopToken.stop_requested())
                    return;

                ++observedDispatchSerial;
                segmentCount = pendingEvaluationSegmentCount;
                evaluationBitDepth = pendingEvaluationBitDepth;
            }

            runEvaluationJobsForWorker(workerIndex,
                                       segmentCount,
                                       evaluationBitDepth,
                                       &stopToken);

            {
                const std::scoped_lock<std::mutex> lock(evaluationDispatchMutex);
                convo::fetchAddAtomic(completedAuxEvaluationWorkers, 1, std::memory_order_release);
            }
            evaluationDispatchCv.notify_all();
        }
        catch (const std::exception&)
        {
            DBG_LOG("[NoiseShaperLearner] evaluation worker exception");
            convo::publishAtomic(errorMessage, "Evaluation worker exception", std::memory_order_release);
            convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
            {
                const std::scoped_lock<std::mutex> lock(evaluationDispatchMutex);
                ++completedAuxEvaluationWorkers;
            }
            evaluationDispatchCv.notify_one();
            return;
        }
        catch (...)
        {
            convo::publishAtomic(errorMessage, "Error in evaluation worker", std::memory_order_release);
            convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
            {
                const std::scoped_lock<std::mutex> lock(evaluationDispatchMutex);
                ++completedAuxEvaluationWorkers;
            }
            evaluationDispatchCv.notify_one();
            return;
        }
    }
}

void NoiseShaperLearner::runEvaluationJobsForWorker(int workerIndex,
                                                    int numSegments,
                                                    int evaluationBitDepth,
                                                    const std::stop_token* stopToken) noexcept
{
    if (numSegments <= 0)
        return;

    auto& context = evaluationWorkers[static_cast<size_t>(workerIndex)].context;

    // ★ B03: sharedMappedPopulation は evaluatePopulation() が Generation ごとに1回計算済み
    //    Worker はここで再計算せず、共有バッファを読み取り専用で使用する。
    const double(*mappedPopulation)[CmaEsOptimizer::kDim] =
        reinterpret_cast<double(*)[CmaEsOptimizer::kDim]>(sharedMappedPopulation.get());

    while (!convo::consumeAtomic(stopRequested, std::memory_order_acquire)
        && (stopToken == nullptr || !stopToken->stop_requested()))
    {
        const int populationIndex = convo::fetchAddAtomic(nextEvaluationCandidateIndex, 1, std::memory_order_acq_rel);
        if (populationIndex >= CmaEsOptimizer::kPopulation)
            break;

        const double score = evaluateCandidateMapped(context,
                                                     mappedPopulation[populationIndex],
                                                     numSegments,
                                                     evaluationBitDepth);
        candidateFitnessData()[populationIndex] = score;
        convo::fetchAddAtomic(progress.processCount, 1, std::memory_order_release);
    }
}

int NoiseShaperLearner::evaluatePopulation(int numSegments,
                                           int evaluationBitDepth,
                                           int& bestCandidateIndex,
                                           double& bestCandidateScore,
                                           const std::stop_token& stopToken,
                                           double safetyMargin)
{
    if (convo::consumeAtomic(stopRequested, std::memory_order_acquire)
        || stopToken.stop_requested())
        return 0;

    convo::publishAtomic(nextEvaluationCandidateIndex, 0, std::memory_order_release);

    // ★ B03: Generation 開始時に vdTanh を1回だけ計算し、全 Worker で共有
    //    sharedMappedPopulation は evaluatePopulation 終了時まで有効。
    {
        constexpr int totalCoeffs = CmaEsOptimizer::kPopulation * CmaEsOptimizer::kDim;
        const size_t requiredSize = static_cast<size_t>(totalCoeffs);
        if (!sharedMappedPopulation)
        {
            auto newBuf = convo::makeAlignedArray<double>(requiredSize);
            sharedMappedPopulation = std::move(newBuf);
        }

        auto tanhBuffer = convo::makeAlignedArray<double>(static_cast<size_t>(totalCoeffs));
        const auto* population = candidatePopulationMatrix();
        vdTanh(totalCoeffs,
               reinterpret_cast<const double*>(population),
               tanhBuffer.get());

        // ★ review: use the generation's margin (captured once) so the score and the
        //   published coefficients always describe the same filter.
        for (int i = 0; i < totalCoeffs; ++i)
            sharedMappedPopulation[i] = LatticeNoiseShaper::clampCoeff(tanhBuffer[i], safetyMargin);
    }

    {
        const std::scoped_lock<std::mutex> lock(evaluationDispatchMutex);
        pendingEvaluationSegmentCount = numSegments;
        pendingEvaluationBitDepth = evaluationBitDepth;
        convo::publishAtomic(completedAuxEvaluationWorkers, 0, std::memory_order_release);
        convo::fetchAddAtomic(evaluationDispatchSerial, static_cast<uint32_t>(1), std::memory_order_release);
    }

    if (activeAuxEvaluationWorkerCount > 0)
        evaluationDispatchCv.notify_all();

    runEvaluationJobsForWorker(0, numSegments, evaluationBitDepth, &stopToken);

    if (activeAuxEvaluationWorkerCount > 0)
    {
        std::unique_lock<std::mutex> lock(evaluationDispatchMutex);
        evaluationDispatchCv.wait(lock, [this]
        {
            return convo::consumeAtomic(completedAuxEvaluationWorkers, std::memory_order_acquire) >= activeAuxEvaluationWorkerCount
                || convo::consumeAtomic(stopRequested, std::memory_order_acquire);
        });
    }

    const int evaluatedCandidates = std::min(convo::consumeAtomic(nextEvaluationCandidateIndex, std::memory_order_acquire),
                                             CmaEsOptimizer::kPopulation);

    bestCandidateIndex = 0;
    bestCandidateScore = std::numeric_limits<double>::max();

    // First pass: find top candidates
    std::vector<int> sortedIndices(evaluatedCandidates);
    std::iota(sortedIndices.begin(), sortedIndices.end(), 0);
    std::sort(sortedIndices.begin(), sortedIndices.end(), [this](int a, int b) {
        return candidateFitnessData()[a] < candidateFitnessData()[b];
    });

    // Elite Re-evaluation: Re-evaluate top 3 candidates to reduce noise/variance
    const int numElitesToReevaluate = std::min(3, evaluatedCandidates);
    for (int i = 0; i < numElitesToReevaluate; ++i)
    {
        if (convo::consumeAtomic(stopRequested, std::memory_order_acquire)
            || stopToken.stop_requested())
            break;

        const int idx = sortedIndices[i];
        // Use a different context or just re-run (if segments were randomized, this would be more effective)
        // For now, we just re-run to ensure stability.
        const auto* population = candidatePopulationMatrix();
        const double secondScore = evaluateCandidate(evaluationWorkers[0].context, population[idx],
                                                     numSegments, evaluationBitDepth, safetyMargin);
        candidateFitnessData()[idx] = (candidateFitnessData()[idx] + secondScore) * 0.5;
    }

    // Final pass to find the best
    for (int populationIndex = 0; populationIndex < evaluatedCandidates; ++populationIndex)
    {
        if (convo::consumeAtomic(stopRequested, std::memory_order_acquire)
            || stopToken.stop_requested())
            break;

        const double score = candidateFitnessData()[populationIndex];
        if (score < bestCandidateScore)
        {
            bestCandidateScore = score;
            bestCandidateIndex = populationIndex;
        }
    }

    return evaluatedCandidates;
}

void NoiseShaperLearner::workerThreadMain(std::stop_token stopToken)
{
    // Transition:
    // Starting -> Running
    convo::publishAtomic(workerState, WorkerState::Running, std::memory_order_release);
    engine.getAffinityManager().applyCurrentThreadPolicy(ThreadType::LearnerMain);

    // FTZ/DAZ をスレッド開始時に設定する。
    // これらのフラグはスレッドローカルであるため、スレッドごとに設定が必要。
    // 設定しない場合、LatticeNoiseShaper の状態変数や MKL DFTI の中間バッファで
    // デノーマル数が発生し、CPU が 100 倍以上の速度低下を起こす可能性がある。
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);

    try
    {
        convo::publishAtomic(progress.status, Status::WaitingForAudio, std::memory_order_release);

        try
        {
            startEvaluationWorkers();
        }
        catch (...)
        {
            // 後処理で一貫して終了させる
        }
        const bool initialResume =
            convo::exchangeAtomic(pendingResume, false, std::memory_order_acquire);

        // ★ C09S-7 段階5: ログ有効フラグをここで 1 回だけコピーする。
        //   学習開始より前に MainWindow が設定済み（--cli-log-file 指定時のみ true）。
        //   以後は切り替わらない。RT スレッドはこの値を読まない。
        convo::publishAtomic(diagnosticLogEnabled_,
                             engine.isC09S7DiagnosticLogEnabled(),
                             std::memory_order_release);
        // 前回 Worker の停止時刻を引き継がない（E9 の stop_req_ms）。
        convo::publishAtomic(stopRequestedAtMs_, static_cast<std::uint64_t>(0),
                             std::memory_order_release);
        // ★ C09S-7 段階5 r3 (Owner 決定 §3.3): 評価回数は「周回単位」で測る。
        //   0 に戻すのは各周回の開始であり、Worker 開始時ではない。
        //   初期化は 0 のままでよい（最初の周回開始で改めて 0 になる）。

        // ★ C09S-7 (2026-12-06): 初回の初期化。成功判定は lifecycle で行い、
        //   sampleRateHz != 0 では判定しない（問題 A-8）。
        const SignatureCaptureResult firstCapture = captureSessionSignature();
        bool multiStartPending = ! initialResume
            && convo::consumeAtomic(settings.cmaesRestarts, std::memory_order_acquire) > 1;
        std::optional<SessionSignature> activeSession;
        convo::SessionInitRetryState retryState;
        convo::DrainSessionState drainState {};

        // ★ C09S-7 段階5 (2026-12-06): 観測ログのシリアルと Unstable 集計。
        //   Worker ローカル。クラスメンバにしない。
        convo::C09S7SequenceState sequenceState;
        sequenceState.beginRun (juce::Time::getCurrentTime().formatted ("%Y%m%d").toRawUTF8(),
                                juce::Uuid().toString().toRawUTF8());
        convo::C09S7UnstableStreak unstableStreak;

        // 初回ワーカーログ（既存）。★ 段階5 §3.5: Captured のときだけ署名値を読む。
        //   Unstable の署名は SessionSignature{}（全 0）であり、実測値として出してはならない。
        {
            const bool capturedOk =
                firstCapture.status == SignatureCaptureStatus::Captured;
            const auto displayRate = capturedOk
                ? convo::formatRetryRate (firstCapture.signature.sampleRateHz)
                : std::string (convo::kC09S7Unavailable);
            const auto displayBank = capturedOk
                ? convo::formatRetryBank (firstCapture.signature.adaptiveCoeffBankIndex)
                : std::string (convo::kC09S7Unavailable);
            const auto displaySid = capturedOk
                ? convo::formatRetrySessionId (firstCapture.signature.sessionId)
                : std::string (convo::kC09S7Unavailable);

            juce::Logger::writeToLog("[NoiseShaperLearner] worker: resume=" + juce::String(static_cast<int>(initialResume))
                + " capture=" + juce::String(static_cast<int>(firstCapture.status))
                + " sampleRate=" + juce::String(displayRate)
                + " bank=" + juce::String(displayBank)
                + " sessionId=" + juce::String(displaySid));
        }

        // ★ C09S-7 段階5: E0（初回初期化の開始）。seq=none idx=none。
        {
            const std::uint64_t e0Ms = steadyClockMs();
            std::string body = "pid=" + std::to_string (processIdForLog());
            body += " runId=" + sequenceState.runId();
            body += " captureStatus=";
            body += (firstCapture.status == SignatureCaptureStatus::Captured) ? "Captured" : "Unstable";
            body += ' ';
            // Owner 決定 §4: Unstable の signature は全 0 であり、実測値として
            // 整形してはならない。4 要素すべて unavailable にする。
            body += convo::formatCapturedCandidate (
                toKey (firstCapture.signature),
                firstCapture.status == SignatureCaptureStatus::Captured);
            body += " resume=";
            body += initialResume ? "1" : "0";
            writeC09S7Log ("E0", e0Ms, nullptr, nullptr, body);
        }

        if (initializeSession(firstCapture, initialResume))
        {
            SessionSignature active;
            if (currentActiveSignature(active))
                activeSession = active;   // 正規化済み署名を保持
        }
        else
        {
            // 初回失敗。activeSession には何も入れない（nullopt のまま）。
            // 初回失敗時は Multi-start へ進まない（multiStartPending は維持する）。
            // ★ C09S-7 (2026-12-06) 修正1: 取得が Unstable でも時刻・resume・
            //   実デバイスレートは再試行状態に必要である。retryInput を
            //   Captured のときだけ作ると nowMs が 0 のままになり、
            //   次回のゲート評価が直ちに期限到達と誤認する。
            const convo::SessionInitRetryInput retryInput =
                makeSessionInitRetryInput(engine, firstCapture, steadyClockMs(), initialResume);

            retryState = makeInitialRetryState(retryInput, firstCapture,
                                              lastInitFailureReason());

            // ★ C09S-7 段階5: E1（初期化失敗）で新しい系列を開く。
            //   Owner 決定 §2.2: 系列開始は E1 だけ。E7 は開始契機にしない。
            const std::string seqId = sequenceState.openOnFailure (retryInput.candidate);
            const std::uint64_t e1Ms = steadyClockMs();
            const std::uint64_t e1Idx = sequenceState.attemptIndex();   // 0
            {
                std::string body = "pid=" + std::to_string (processIdForLog());
                body += " runId=" + sequenceState.runId();
                body += " reason=";
                body += convo::failureReasonName (retryState.reason);
                body += ' ';
                body += convo::formatCapturedCandidate (
                    retryInput.candidate,
                    firstCapture.status == SignatureCaptureStatus::Captured);
                writeC09S7Log ("E1", e1Ms, &seqId, &e1Idx, body);
            }

            // ★ C09S-7 段階5: E3 / E4（バックオフ決定と次回予定）。
            //   同じ計算の 2 出力なので t_ms は同一値になる（設計 R2 §7.3）。
            {
                const std::uint64_t e3Ms = steadyClockMs();
                std::string body3 = "pid=" + std::to_string (processIdForLog());
                body3 += " runId=" + sequenceState.runId();
                body3 += " backoff_ms=" + std::to_string (retryState.backoffMs);
                writeC09S7Log ("E3", e3Ms, &seqId, &e1Idx, body3);

                std::string body4 = "pid=" + std::to_string (processIdForLog());
                body4 += " runId=" + sequenceState.runId();
                body4 += " next_ms=" + std::to_string (retryState.nextAttemptMs);
                writeC09S7Log ("E4", e3Ms, &seqId, &e1Idx, body4);
            }

            // Unstable で失敗した場合は Streak の開始として記録する。
            if (firstCapture.status != SignatureCaptureStatus::Captured)
            {
                // 初回失敗で Unstable だったので、この時点で必ず新しい Streak が始まる
                // （直前まで Streak は無い）。戻り値は使わない。
                (void) unstableStreak.observeUnstable();
                unstableStreak.markStreakStartMs (e1Ms);
                std::string body = "pid=" + std::to_string (processIdForLog());
                body += " runId=" + sequenceState.runId();
                body += " streak=" + std::to_string (unstableStreak.streakNumber());
                body += " streakUnstableCount=" + std::to_string (unstableStreak.streakUnstableCount());
                body += " totalUnstableCount=" + std::to_string (unstableStreak.totalUnstableCount());
                body += " activeSession=0";
                writeC09S7Log ("U_START", e1Ms, nullptr, nullptr, body);
            }
        }

#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
        // ★ C09S-7 段階10 r3: 初回 initializeSession() の完了をテストへ通知する。
        //   activeSession は確定した Session を表す。テストはこの通知を待ってから
        //   resetLearningSession() で Session を差し替えるため、worker の初回
        //   初期化とテストの Session 設定の競合が消える（設計 §5.4.1）。
        //   製品ビルドでは宣言も呼び出しも存在しない（RB-31）。
        convo::c09s7test::onWorkerInitialSessionInitialized(activeSession.has_value());
#endif

        double parcor[CmaEsOptimizer::kDim] = {};
        double bestScore = std::numeric_limits<double>::max();
        // ★ review: local baseline must follow a restore (setState publishes progress.bestScore).
        std::uint64_t trackedOptimizerEpoch =
            convo::consumeAtomic(optimizerStateEpoch, std::memory_order_acquire);
        // ★ B-07(c): the generation counter continues from the restored value. Starting at 0
        //   would publish iteration=1 right after a resume, regressing the generation that
        //   setState()/getState() carry in the learner state.
        int generation = static_cast<int>(
            convo::consumeAtomic(progress.iteration, std::memory_order_acquire));
        DrainStats cumulativeDrainStats {};
        auto lastWaitingDiagnosticsLogTime = std::chrono::steady_clock::now();

        juce::Logger::writeToLog("[NoiseShaperLearner] worker: entering main loop");
        // Safety: force-reset stopRequested before main loop, in case a stale
        // Stop dispatch (e.g. from IRChanged during Idle state) set it before
        // the thread was created.
        convo::publishAtomic(stopRequested, false, std::memory_order_release);
        int mainLoopIter = 0;
        try
        {
        for (;;)
        {
            const bool sr = convo::consumeAtomic(stopRequested, std::memory_order_acquire);
            const bool st = stopToken.stop_requested();
            if (mainLoopIter <= 10 || mainLoopIter % 20 == 0)
                juce::Logger::writeToLog("[NoiseShaperLearner] worker: loop iter=" + juce::String(mainLoopIter)
                    + " stopReq=" + juce::String(static_cast<int>(sr))
                    + " stopTok=" + juce::String(static_cast<int>(st)));
            if (sr || st)
            {
                juce::Logger::writeToLog("[NoiseShaperLearner] worker: EXIT at iter=" + juce::String(mainLoopIter)
                    + " stopReq=" + juce::String(static_cast<int>(sr))
                    + " stopTok=" + juce::String(static_cast<int>(st)));
                DBG("[NoiseShaperLearner] worker: EXIT confirm");
                break;
            }
            ++mainLoopIter;

#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
            // ★ C09S-7 段階6: この周の観測（テスト専用）。
            //   continue / break の前に必ず 1 回だけ発火させるため、スコープガードで持つ。
            convo::C09S7CyclePath observedPath = convo::C09S7CyclePath::SameAsActive;
            int observedAttemptIndex = 0;
            struct CycleObservationGuard
            {
                const NoiseShaperLearner* self;
                const convo::C09S7CyclePath* path;
                const int* attemptIndex;
                ~CycleObservationGuard() noexcept
                {
                    convo::c09s7test::CycleObservation observation;
                    observation.path = static_cast<int>(*path);
                    observation.evaluations = static_cast<int>(
                        convo::consumeAtomic(self->c09s7CycleEvaluationCount_,
                                             std::memory_order_acquire));
                    observation.attemptIndex = *attemptIndex;
                    convo::c09s7test::onWorkerCycleCompleted(observation);
                }
            };
            const CycleObservationGuard cycleGuard { this, &observedPath, &observedAttemptIndex };
            const auto emitCycleObservation =
                [&observedPath, &observedAttemptIndex](convo::C09S7CyclePath p, int idx)
                {
                    observedPath = p;
                    observedAttemptIndex = idx;
                };
#else
            const auto emitCycleObservation = [](auto, int) {};
#endif

            // ★ C09S-7 (2026-12-06): Multi-start は「pending かつ有効セッション」の
            //   ときだけ 1 回実行対象になる。判断は純粋関数に集約する（RB-36）。
            {
                const convo::MultiStartDecision ms =
                    convo::decideMultiStartRun(multiStartPending, activeSession.has_value());
                multiStartPending = ms.nextPending;
                if (ms.shouldRun)
                    runMultiStart(*activeSession, stopToken);
            }
            const auto thisGenerationStart = std::chrono::steady_clock::now();

            // インターバル待機（start-to-start、condition_variable 使用）
            if (generationIntervalSeconds > 0.0 && lastGenerationStart != std::chrono::steady_clock::time_point{}) {
                auto next = lastGenerationStart + std::chrono::duration<double>(generationIntervalSeconds);
                std::unique_lock<std::mutex> lock(intervalMutex_);
                intervalCv_.wait_until(lock, next, [this, &stopToken]() -> bool {
                    return convo::consumeAtomic(stopRequested, std::memory_order_acquire)
                        || stopToken.stop_requested();
                });
            }
            lastGenerationStart = thisGenerationStart;

            handleModeSwitch();

            // 実再生時間ベースフェーズ判定
            const int newPhase = computePhase(activeMode, accumulatedPlaybackSeconds);
            if (newPhase != currentPhase) {
                currentPhase = newPhase;
                convo::publishAtomic(progress.currentPhase, currentPhase, std::memory_order_release);
                applyPhaseParams(activeMode, newPhase);
            }

            // ★ C09S-7 段階5 r3 (Owner 決定 §3.3): 周回の開始で評価回数を 0 に戻す。
            //   評価直前ではなく周回の開始で戻すことで、同一周回の
            //   二重評価（2 以上）を検出できる。次の周回で再び 0 から。
            convo::publishAtomic(c09s7CycleEvaluationCount_, std::uint32_t { 0 },
                                 std::memory_order_release);

            // ★ C09S-7 (2026-12-06): 1 周分の取得・比較・再試行判定。
            //   Unstable は署名として扱わない（問題 A）。正規化は
            //   evaluateSessionInitRetry() の内部で 1 回だけ行い、その戻り値
            //   normalizedCandidate を比較・HardReset 判定・失敗記録で共有する
            //   （是正 A / 二重正規化の禁止）。
            const SignatureCaptureResult captured = captureSessionSignature();

            // ★ C09S-7 段階5: Unstable の Streak 集計。毎周は出力しない。
            //   開始と終了の 2 点だけである（設計 R2 §4）。
            if (captured.status != SignatureCaptureStatus::Captured)
            {
                if (unstableStreak.observeUnstable())
                {
                    const std::uint64_t uStartMs = steadyClockMs();
                    unstableStreak.markStreakStartMs (uStartMs);
                    std::string body = "pid=" + std::to_string (processIdForLog());
                    body += " runId=" + sequenceState.runId();
                    body += " streak=" + std::to_string (unstableStreak.streakNumber());
                    body += " streakUnstableCount=" + std::to_string (unstableStreak.streakUnstableCount());
                    body += " totalUnstableCount=" + std::to_string (unstableStreak.totalUnstableCount());
                    body += " activeSession=";
                    body += activeSession.has_value() ? "1" : "0";
                    writeC09S7Log ("U_START", uStartMs, nullptr, nullptr, body);
                }
            }
            else if (unstableStreak.observeCaptured())
            {
                const std::uint64_t uEndMs = steadyClockMs();
                std::string body = "pid=" + std::to_string (processIdForLog());
                body += " runId=" + sequenceState.runId();
                body += " streak=" + std::to_string (unstableStreak.streakNumber());
                body += " len_ms=" + std::to_string (
                    uEndMs >= unstableStreak.streakStartMs()
                        ? uEndMs - unstableStreak.streakStartMs() : 0);
                body += " streakUnstableCount=" + std::to_string (unstableStreak.streakUnstableCount());
                body += " totalUnstableCount=" + std::to_string (unstableStreak.totalUnstableCount());
                writeC09S7Log ("U_END", uEndMs, nullptr, nullptr, body);
            }

            // ★ C09S-7 段階5 r2: 事前評価（preview）は削除した。
            //   1 周 1 回の評価・正規化という契約を守るため、
            //   以下の retryEval だけを使い、その normalizedCandidate を
            //   比較・系列管理・ログで共有する。

            convo::SessionInitRetryEvaluation retryEval {};
            convo::SessionInitRetryInput retryInput {};
            bool sameAsActive = false;

            if (captured.status == SignatureCaptureStatus::Captured)
            {
                // resume は「この試行が何を意味するか」で決める（§4.7.3.1）。
                const bool retryResume = convo::nextAttemptResume(
                    activeSession.has_value(), retryState, initialResume);

                // ★ 1 周 1 回の評価。この周期で何回評価したかを数える。
                //   二重評価（preview）が再発したら 2 以上になるため、
                //   テストから検出できる（Owner 決定 §1）。
                convo::fetchAddAtomic(c09s7CycleEvaluationCount_, std::uint32_t { 1 },
                                      std::memory_order_acq_rel);

                retryInput = makeSessionInitRetryInput(engine, captured,
                                                       steadyClockMs(), retryResume);
                retryEval = convo::evaluateSessionInitRetry(retryState, retryInput);

                sameAsActive = activeSession.has_value()
                    && convo::sameSessionForCompare(toKey(*activeSession),
                                                    retryEval.normalizedCandidate);

                // ★ C09S-7 段階5 r2 (Owner 決定 §2): 系列を閉じる前に、
                //   旧系列に属するイベント（E2 / E5 / E6）を確定・出力する。
                //   closeOnSessionChange() はこのブロックの後で行う。
                //
                //   E2 は armed == true のときだけ。未武装の初回評価（条件 1）は
                //   再試行判定ではない（Owner 決定 §2.4）。
                const std::string* e2Seq = nullptr;
                const std::uint64_t* e2Idx = nullptr;
                const std::uint64_t e2IdxValue = sequenceState.pendingAttemptIndex();
                const bool gateAllowsAttempt =
                    retryEval.decision == convo::SessionInitRetryDecision::Attempt;
                const convo::C09S7CyclePlan cyclePlan =
                    convo::planCycle (retryState.armed, sequenceState.opened(),
                                      activeSession.has_value(), sameAsActive,
                                      retryEval.matchedCondition, gateAllowsAttempt);
                const convo::C09S7CycleEvents& cycleEvents = cyclePlan.events;
                if (cycleEvents.emitE2)
                {
                    e2Seq = &sequenceState.currentId();
                    e2Idx = &e2IdxValue;

                    std::string body = "pid=" + std::to_string (processIdForLog());
                    body += " runId=" + sequenceState.runId();
                    body += " decision=";
                    body += convo::retryDecisionName (retryEval.decision);
                    body += " matched=";
                    body += convo::retryConditionName (retryEval.matchedCondition);
                    body += ' ';
                    body += convo::formatRetryCandidate (retryEval.normalizedCandidate);
                    writeC09S7Log ("E2", retryInput.nowMs, e2Seq, e2Idx, body);

                    // ★ 条件 3（侯補の変化）なら E5。
                    //   観測情報は 4 要素（sid を含む）、changed 判定は 3 要素。
                    if (cycleEvents.emitE5)
                    {
                        std::string body5 = "pid=" + std::to_string (processIdForLog());
                        body5 += " runId=" + sequenceState.runId();
                        body5 += " changed=";
                        body5 += convo::formatChangedElements (retryState.failedKey,
                                                               retryEval.normalizedCandidate);
                        body5 += ' ';
                        body5 += convo::formatRetryCandidateWithSession (retryEval.normalizedCandidate);
                        writeC09S7Log ("E5", retryInput.nowMs, e2Seq, e2Idx, body5);
                    }

                    // ★ 条件 2 / 4（回復）なら E6。
                    if (cycleEvents.emitE6)
                    {
                        std::string body6 = "pid=" + std::to_string (processIdForLog());
                        body6 += " runId=" + sequenceState.runId();
                        body6 += " recovered=";
                        body6 += (retryEval.matchedCondition == convo::SessionInitRetryCondition::UnstableRecovered)
                                     ? "unstable_capture" : "engine_rate";

                        // remaining_wait_ms = max(0, T_next - T_obs_recover)。
                        //   有効な next_ms が無いときは null（0 を入れない）。
                        if (retryState.nextAttemptMs > 0)
                        {
                            const std::uint64_t remaining =
                                retryState.nextAttemptMs > retryInput.nowMs
                                    ? retryState.nextAttemptMs - retryInput.nowMs : 0;
                            body6 += " remaining_wait_ms=" + std::to_string (remaining);
                        }
                        else
                        {
                            body6 += " remaining_wait_ms=null";
                        }
                        body6 += ' ';
                        body6 += convo::formatRetryCandidateWithSession (retryEval.normalizedCandidate);
                        writeC09S7Log ("E6", retryInput.nowMs, e2Seq, e2Idx, body6);
                    }
                }

                emitCycleObservation (cyclePlan.path, static_cast<int>(sequenceState.pendingAttemptIndex()));
                if (cyclePlan.path == convo::C09S7CyclePath::Wait)
                {
                    if (! waitForRetryOrStop(retryState.nextAttemptMs, stopToken))
                    {
                        logStopResponse (sequenceState, retryState);
                        break;
                    }
                    continue;
                }

                if (cyclePlan.path == convo::C09S7CyclePath::SessionChange)
                {
                    // ★ C09S-7 段階5 r2 (Owner 決定 §2): 旧系列はここで閉じる。
                    //   E2 / E5 / E6 はすでに旧系列の ID で出力済み。
                    //   この後、旧系列の ID や attemptIndex を使ってはならない。
                    if (cyclePlan.closesOldSequence)
                        sequenceState.closeOnSessionChange();

                    // ★ この直接初期化は「新しい論理セッションの初期化」であり、
                    //   旧系列の再試行（E7）ではない。E7 / E8 を出さない。
                    if (initializeSession(captured, retryResume))
                    {
                        SessionSignature active;
                        if (currentActiveSignature(active))
                            activeSession = active;
                        bestScore = std::numeric_limits<double>::max();
                        generation = 0;
                        drainState = {};   // 論理セッションが変わった

                        // 成功したので新しい再試行系列は作らない。
                        convo::clearSessionInitRetry(retryState);
                        continue;          // 次の周で Multi-start と学習へ
                    }

                    activeSession.reset();   // Failed。旧セッションも無効
                    bestScore = std::numeric_limits<double>::max();
                    generation = 0;
                    drainState = {};         // 学習対象が消えた

                    retryState = advanceRetryAfterFailure(
                        retryState, retryInput, retryEval.normalizedCandidate,
                        lastInitFailureReason());

                    // ★ C09S-7 段階5 r2 (Owner 決定 §3): 直接初期化の失敗は
                    //   E1 で新しい系列を開く。既に開いている場合は
                    //   重複して E1 を出さない（系列は維持する）。
                    //
                    //   期待する系列: E1(idx=0) -> E3(idx=0) -> E4(idx=0)
                    //                    -> 次の E2(idx=1) -> E7(idx=1)
                    std::uint64_t failedIdx = 0;
                    const std::string* failedSeq = nullptr;
                    // 判定は純粋関数に委ねる（テストと同じ関数を通る）。
                    const convo::C09S7DirectInitFailure failurePlan =
                        convo::planDirectInitFailure (sequenceState.opened());
                    if (failurePlan.reusesSequence)
                    {
                        // 既存系列の再失敗。新しい E1 は出さない。
                        failedIdx = sequenceState.attemptIndex();
                        failedSeq = &sequenceState.currentId();
                    }
                    else
                    {
                        (void) sequenceState.openOnFailure (retryEval.normalizedCandidate);
                        failedIdx = sequenceState.attemptIndex();   // 0
                        failedSeq = &sequenceState.currentId();

                        std::string body = "pid=" + std::to_string (processIdForLog());
                        body += " runId=" + sequenceState.runId();
                        body += " reason=";
                        body += convo::failureReasonName (retryState.reason);
                        body += ' ';
                        body += convo::formatCapturedCandidate (
                            retryEval.normalizedCandidate,
                            captured.status == SignatureCaptureStatus::Captured);
                        writeC09S7Log ("E1", steadyClockMs(), failedSeq, &failedIdx, body);
                    }

                    // 再失敗でも系列は維持する（counter を増やさない）。
                    sequenceState.bindIfUnbound (retryEval.normalizedCandidate);

                    // ★ E3 / E4。系列が開いていることが前提（Owner 決定 §3-5）。
                    const std::uint64_t e3Ms = steadyClockMs();
                    {
                        std::string body3 = "pid=" + std::to_string (processIdForLog());
                        body3 += " runId=" + sequenceState.runId();
                        body3 += " backoff_ms=" + std::to_string (retryState.backoffMs);
                        writeC09S7Log ("E3", e3Ms, failedSeq, &failedIdx, body3);

                        std::string body4 = "pid=" + std::to_string (processIdForLog());
                        body4 += " runId=" + sequenceState.runId();
                        body4 += " next_ms=" + std::to_string (retryState.nextAttemptMs);
                        writeC09S7Log ("E4", e3Ms, failedSeq, &failedIdx, body4);
                    }
                    continue;
                }

                // ★ C09S-7 段階5 r2: 有効セッションが無い状態での再試行。
                //   はじめて初期化に成功するまでは系列内の再試行であり、
                //   E7 / E8 を出す。（セッション変更の直接初期化とは別。）
                //
                // ★ r3 (Owner 決定 §3.1): RetrySequence のときだけ実行する。
                //   この条件がないと SameAsActive もここへ落ち、
                //   学習中のセッションを不要に再初期化する。
                if (cyclePlan.path == convo::C09S7CyclePath::RetrySequence)
                {
                    // E7 は「系列内の再試行」だけ。planCycle が path を見て決める。
                    const bool logRetry = cyclePlan.events.emitE7;
                    std::uint64_t e7Idx = 0;
                    std::uint64_t e8Idx = 0;
                    std::string e8Seq;
                    if (logRetry)
                    {
                        e7Idx = sequenceState.beginAttempt();
                        std::string body = "pid=" + std::to_string (processIdForLog());
                        body += " runId=" + sequenceState.runId();
                        body += " resume=";
                        body += retryResume ? "1" : "0";
                        writeC09S7Log ("E7", steadyClockMs(), &sequenceState.currentId(), &e7Idx, body);
                    }

                    if (initializeSession(captured, retryResume))
                    {
                        SessionSignature active;
                        if (currentActiveSignature(active))
                            activeSession = active;
                        bestScore = std::numeric_limits<double>::max();
                        generation = 0;
                        drainState = {};   // 論理セッションが変わった

                        if (logRetry)
                        {
                            e8Seq = sequenceState.currentId();
                            e8Idx = e7Idx;
                            std::string body = "pid=" + std::to_string (processIdForLog());
                            body += " runId=" + sequenceState.runId();
                            body += " result=success";
                            body += " generation=" + std::to_string (sessionGeneration());
                            writeC09S7Log ("E8", steadyClockMs(), &e8Seq, &e8Idx, body);
                        }

                        sequenceState.close();   // 成功で系列を閉じる
                        convo::clearSessionInitRetry(retryState);
                        continue;          // 次の周で Multi-start と学習へ
                    }

                    activeSession.reset();   // Failed。旧セッションも無効
                    bestScore = std::numeric_limits<double>::max();
                    generation = 0;
                    drainState = {};         // 学習対象が消えた

                    if (logRetry)
                    {
                        e8Seq = sequenceState.currentId();
                        e8Idx = e7Idx;
                        std::string body = "pid=" + std::to_string (processIdForLog());
                        body += " runId=" + sequenceState.runId();
                        body += " result=failed generation=null";
                        writeC09S7Log ("E8", steadyClockMs(), &e8Seq, &e8Idx, body);
                    }

                    retryState = advanceRetryAfterFailure(
                        retryState, retryInput, retryEval.normalizedCandidate,
                        lastInitFailureReason());

                    // 再失敗でも系列は維持する（counter を増やさない）。
                    sequenceState.bindIfUnbound (retryEval.normalizedCandidate);

                    // ★ E3 / E4。系列が開いていることが前提。
                    {
                        const std::uint64_t e3Ms = steadyClockMs();
                        const std::uint64_t backoffIdx = sequenceState.attemptIndex();
                        std::string body3 = "pid=" + std::to_string (processIdForLog());
                        body3 += " runId=" + sequenceState.runId();
                        body3 += " backoff_ms=" + std::to_string (retryState.backoffMs);
                        writeC09S7Log ("E3", e3Ms, &sequenceState.currentId(), &backoffIdx, body3);

                        std::string body4 = "pid=" + std::to_string (processIdForLog());
                        body4 += " runId=" + sequenceState.runId();
                        body4 += " next_ms=" + std::to_string (retryState.nextAttemptMs);
                        writeC09S7Log ("E4", e3Ms, &sequenceState.currentId(), &backoffIdx, body4);
                    }
                    continue;
                }
            }


            // ここへ到達するのは経路 A（Captured + 同一）または経路 B
            // （Unstable + activeSession あり）。Unstable では取得結果を
            // 正規化も参照もしない（I-2）。
            if (! activeSession.has_value())
            {
                // 経路 C: まだ初期化できていない。取得の回復を待つだけ。
                if (! waitForRetryOrStop(
                        steadyClockMs() + convo::kSessionInitRetryPollIntervalMs,
                        stopToken))
                {
                    logStopResponse (sequenceState, retryState);
                    break;
                }
                continue;
            }

            // HardReset 後の drain wildcard（§4.7.3.2）。状態は周をまたいで保持し、
            // activeSession は書き換えない。候補は Captured のときだけ参照される。
            const convo::DrainSessionDecision drainDecision =
                convo::advanceDrainSession(drainState, toKey(*activeSession),
                                           captured.status == SignatureCaptureStatus::Captured,
                                           retryEval.normalizedCandidate);
            drainState = drainDecision.nextState;

            SessionSignature drainSession = *activeSession;
            drainSession.sessionId = drainDecision.drainSessionId;

            const DrainStats latestDrainStats = drainCaptureQueue(drainSession);
            cumulativeDrainStats.acceptedBlocks += latestDrainStats.acceptedBlocks;
            cumulativeDrainStats.droppedBySession += latestDrainStats.droppedBySession;
            cumulativeDrainStats.droppedBySampleRate += latestDrainStats.droppedBySampleRate;
            cumulativeDrainStats.droppedByBank += latestDrainStats.droppedByBank;

            const int segmentCount = buildTrainingSegments();
            convo::publishAtomic(progress.segmentCount, segmentCount, std::memory_order_release);

            if (segmentCount < 2)
            {
                convo::publishAtomic(progress.status, Status::WaitingForAudio, std::memory_order_release);

                const auto now = std::chrono::steady_clock::now();
                if (now - lastWaitingDiagnosticsLogTime >= std::chrono::seconds(1))
                {
                    const int curGen = convo::consumeAtomic(progress.iteration, std::memory_order_relaxed);
                    juce::Logger::writeToLog("[NoiseShaperLearner] Waiting diagnostics: accepted="
                        + juce::String(cumulativeDrainStats.acceptedBlocks)
                        + " dropSession=" + juce::String(cumulativeDrainStats.droppedBySession)
                        + " dropSampleRate=" + juce::String(cumulativeDrainStats.droppedBySampleRate)
                        + " dropBank=" + juce::String(cumulativeDrainStats.droppedByBank)
                        + " bufferedSamples=" + juce::String(segmentBuffer ? segmentBuffer->getNumAvailableSamples() : -1)
                        + " sessionId=" + juce::String(static_cast<juce::int64>(drainSession.sessionId))
                        + " sampleRateHz=" + juce::String(drainSession.sampleRateHz)
                        + " bankIndex=" + juce::String(drainSession.adaptiveCoeffBankIndex)
                        + " generation=" + juce::String(curGen)
                        + " queueDepthBlocks=" + juce::String(static_cast<int>(captureQueue.size())));
                    cumulativeDrainStats = {};
                    lastWaitingDiagnosticsLogTime = now;
                }

                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }

            convo::publishAtomic(progress.status, Status::Running, std::memory_order_release);
            // ★ review: setState() は optimizerMutex の中で epoch を進めてから bestScore を
            //   公開する。epoch と baseline をこの mutex の外で別々に読むと、新しい epoch と
            //   古いスコアの組を掴み、以降の世代が復元後の基準を飛ばしてしまう。
            //   読み取りと sampling を同じ臨界区間に入れ、復元を丸ごと観測する。
            std::uint64_t optimizerEpochAtSample = 0;
            {
                std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
                optimizerEpochAtSample =
                    convo::consumeAtomic(optimizerStateEpoch, std::memory_order_acquire);
                if (optimizerEpochAtSample != trackedOptimizerEpoch)
                {
                    // 復元後は復元されたスコアを比較の基準にする（古い baseline を残さない）。
                    trackedOptimizerEpoch = optimizerEpochAtSample;
                    bestScore = convo::consumeAtomic(progress.bestScore, std::memory_order_acquire);
                    // ★ B-07(a): the restore request only publishes. Worker-owned plain
                    //   fields (playback clock, phase) and the generation counter are
                    //   adopted here, at the generation boundary, so the evaluated state
                    //   and the published values stay in the same generation.
                    accumulatedPlaybackSeconds =
                        convo::consumeAtomic(progress.elapsedPlaybackSeconds, std::memory_order_acquire);
                    currentPhase = convo::consumeAtomic(progress.currentPhase, std::memory_order_acquire);
                    generation = static_cast<int>(convo::consumeAtomic(progress.iteration, std::memory_order_acquire));
                }
                optimizer.sample(candidatePopulationMatrix());
            }

            int bestCandidateIndex = 0;
            double bestCandidateScore = std::numeric_limits<double>::max();
            const int evaluationBitDepth = engine.getDitherBitDepth() > 0 ? engine.getDitherBitDepth() : 24;
            // ★ review: one margin value per generation (score and publication must match).
            const double generationMargin =
                convo::consumeAtomic(settings.coeffSafetyMargin, std::memory_order_acquire);
            const int evaluatedCandidates = evaluatePopulation(segmentCount,
                                                               evaluationBitDepth,
                                                               bestCandidateIndex,
                                                               bestCandidateScore,
                                                               stopToken,
                                                               generationMargin);

            if (convo::consumeAtomic(stopRequested, std::memory_order_acquire) || stopToken.stop_requested())
                break;

            if (evaluatedCandidates < 1)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }

            for (int fi = evaluatedCandidates; fi < CmaEsOptimizer::kPopulation; ++fi)
                candidateFitnessData()[fi] = std::numeric_limits<double>::max();

            if (evaluatedCandidates < CmaEsOptimizer::kElite)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }

            bool optimizerUpdated = false;
            {
                std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
                if (convo::consumeAtomic(optimizerStateEpoch, std::memory_order_relaxed)
                    == optimizerEpochAtSample)
                {
                    optimizer.update(candidatePopulationMatrix(), candidateFitnessData());
                    optimizerUpdated = true;
                }
            }
            // ★ review: a restore replaced the optimizer state between the sample and the
            //   update; discard this generation instead of mixing old candidates with the
            //   restored distribution.
            if (!optimizerUpdated)
                continue;

            CmaEsOptimizer::toParcor(candidatePopulationMatrix()[bestCandidateIndex], parcor);
            bool committed = false;
            if (bestCandidateScore < bestScore && bestCandidateScore < std::numeric_limits<double>::max())
            {
                // ★ review: lower the local baseline only when the result was actually
                //   committed. A rejected generation must not make a later valid score look
                //   worse than the restored baseline.
                committed = publishGenerationResult(parcor, bestCandidateScore, evaluatedCandidates,
                                                    optimizerEpochAtSample, generationMargin);
                if (committed)
                    bestScore = bestCandidateScore;
            }

            // ★ review: "Latest score" は評価した最新の世代のスコアを出す。改善しなかった
            //   世代や、確定済みの基準を更新しなかった世代でも公開する（履歴は改善のみ）。
            //   復元で無効になった世代は公開しないため、epoch 照合と同じ臨界区間で書く。
            if (bestCandidateScore < std::numeric_limits<double>::max())
            {
                std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
                if (convo::consumeAtomic(optimizerStateEpoch, std::memory_order_relaxed)
                    == optimizerEpochAtSample)
                {
                    convo::publishAtomic(progress.latestScore, bestCandidateScore,
                                         std::memory_order_release);
                }
            }

            if (committed)
                appendHistoryPoint(bestCandidateScore);

            // ★ B-07: iteration も確定済み世代の通し番号なので、epoch 照合と同じ臨界区間で
            //   書く。mutex の外で書くと、復元が公開した iteration を、復元前の世代の
            //   公開が後から上書きし得る（getState / saveLearnedState に古い世代が残る）。
            bool generationCounted = false;
            {
                std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
                if (convo::consumeAtomic(optimizerStateEpoch, std::memory_order_relaxed)
                    == optimizerEpochAtSample)
                {
                    convo::publishAtomic(progress.iteration, generation + 1, std::memory_order_release);
                    convo::fetchAddAtomic(progress.totalGenerations, 1, std::memory_order_acq_rel);
                    generationCounted = true;
                }
            }
            // 復元で無効になった世代は数えない。次の sampling で復元値から取り込み直す。
            if (generationCounted)
                ++generation;

            // 終了条件の判定
            double targetSeconds = 0.0;
            switch (activeMode)
            {
                case LearningMode::Shortest:   targetSeconds = 10.0; break;
                case LearningMode::Short:      targetSeconds = 30.0; break;
                case LearningMode::Middle:     targetSeconds = 60.0; break;
                case LearningMode::Long:       targetSeconds = 120.0; break;
                case LearningMode::Ultra:      targetSeconds = 300.0; break;
                case LearningMode::Continuous: targetSeconds = std::numeric_limits<double>::max(); break;
            }

            if (accumulatedPlaybackSeconds >= targetSeconds)
            {
                convo::publishAtomic(progress.status, Status::Completed, std::memory_order_release);
                break;
            }

            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        } // end for(;;)
        juce::Logger::writeToLog("[NoiseShaperLearner] worker: AFTER MAIN LOOP (iter=" + juce::String(mainLoopIter) + ")");

        // ★ C09S-7 段階5: Worker 終了時に Streak が継続していれば U_OPEN を出す。
        //   Unstable の各周では出力していないので、ここが最後の記録になる。
        if (unstableStreak.closeOnWorkerExit())
        {
            const std::uint64_t uOpenMs = steadyClockMs();
            std::string body = "pid=" + std::to_string (processIdForLog());
            body += " runId=" + sequenceState.runId();
            body += " streak=" + std::to_string (unstableStreak.streakNumber());
            body += " open_ms=" + std::to_string (
                uOpenMs >= unstableStreak.streakStartMs()
                    ? uOpenMs - unstableStreak.streakStartMs() : 0);
            body += " streakUnstableCount=" + std::to_string (unstableStreak.streakUnstableCount());
            body += " totalUnstableCount=" + std::to_string (unstableStreak.totalUnstableCount());
            writeC09S7Log ("U_OPEN", uOpenMs, nullptr, nullptr, body);
        }

        // 系列は Worker 終了で閉じる（明示出力はしない。設計 R2 §6.3）。
        sequenceState.close();

        } // end inner try
        catch (const std::exception& e)
        {
            juce::Logger::writeToLog(juce::String("[NoiseShaperLearner] worker: INNER EXCEPTION: ") + juce::String(e.what()));
            convo::publishAtomic(errorMessage, "Inner worker exception", std::memory_order_release);
        }
        catch (...)
        {
            juce::Logger::writeToLog("[NoiseShaperLearner] worker: INNER UNKNOWN EXCEPTION");
            convo::publishAtomic(errorMessage, "Unknown inner exception", std::memory_order_release);
        }

        if (convo::consumeAtomic(progress.status, std::memory_order_acquire) != Status::Completed)
            convo::publishAtomic(progress.status, Status::Idle, std::memory_order_release);
    }
    catch (const std::exception& e)
    {
        juce::Logger::writeToLog(juce::String("[NoiseShaperLearner] worker: OUTER EXCEPTION: ") + juce::String(e.what()));
        convo::publishAtomic(errorMessage, "Worker thread exception", std::memory_order_release);
        convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
    }
    catch (...)
    {
        juce::Logger::writeToLog("[NoiseShaperLearner] worker: OUTER UNKNOWN EXCEPTION");
        convo::publishAtomic(errorMessage, "Error in worker thread", std::memory_order_release);
        convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
    }

    stopEvaluationWorkers();
    // Transition:
    // Running/Stopping -> Idle
    convo::publishAtomic(workerState, WorkerState::Idle, std::memory_order_release);
}

//==============================================================================
// ★ C09S-7 (2026-12-04): セッション署名の取得・正規化・遷移（設計 §4.5.2 / §4.6）
//==============================================================================

NoiseShaperLearner::SessionSignature NoiseShaperLearner::readSessionSignatureAtomics() noexcept
{
    SessionSignature session;
    // レートは checkedRateHz() に集約する（NaN / ±無限 / 0 以下 / int 範囲外を
    // 未定義動作にしない。設計 §6.2.4）。失敗は kRateCaptureFailed。
    session.sampleRateHz = checkedRateHz(engine.getSampleRate());
    session.bitDepth = engine.getDitherBitDepth();
    session.adaptiveCoeffBankIndex =
        convo::consumeAtomic(engine.currentAdaptiveCoeffBankIndex, std::memory_order_acquire);

    const auto ctx = convo::makeWorkerReaderContext(rcuReader, 0);
    const auto runtimeReadHandle = engine.makeRuntimeReadHandle(ctx);
    auto* dsp = engine.resolveActiveRuntimeDSPFromRuntimeWorldOnly(runtimeReadHandle);
    if (dsp != nullptr)
        session.sessionId = dsp->currentCaptureSessionId;
    return session;
}

bool NoiseShaperLearner::sameThreeFields(const SessionSignature& a,
                                         const SessionSignature& b) noexcept
{
    // sessionId は DSP の RCU 読みであり、DSP 差し替え中は 0 になり得る。
    // 取得の安定性判定には使わない（設計 §4.5.4 の 2）。
    return a.sampleRateHz == b.sampleRateHz
        && a.bitDepth == b.bitDepth
        && a.adaptiveCoeffBankIndex == b.adaptiveCoeffBankIndex;
}

NoiseShaperLearner::SignatureCaptureResult
NoiseShaperLearner::captureSessionSignature() noexcept
{
    for (int attempt = 0; attempt < kSignatureCaptureAttempts; ++attempt)
    {
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
        convo::c09s7test::onSignatureCaptureStage(attempt * 2);
#endif
        const SessionSignature first = readSessionSignatureAtomics();
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
        convo::c09s7test::onSignatureCaptureStage(attempt * 2 + 1);
#endif
        const SessionSignature second = readSessionSignatureAtomics();
        if (! sameThreeFields(first, second))
            continue;   // 読みの途中で更新された
        return { SignatureCaptureStatus::Captured, first };
    }
    return { SignatureCaptureStatus::Unstable, SessionSignature {} };
}

convo::SessionInitRetryInput NoiseShaperLearner::makeSessionInitRetryInput(
    const AudioEngine& engineRef, const SignatureCaptureResult& captured,
    std::uint64_t nowMs, bool resume) const noexcept
{
    convo::SessionInitRetryInput input;
    input.candidate = toKey(captured.signature);   // 実測のまま（正規化しない）
    input.engineRateHz = engineRateHz(engineRef);
    input.captureIsStable = captured.status == SignatureCaptureStatus::Captured;
    input.resume = resume;
    input.nowMs = nowMs;
    return input;
}

// ★ C09S-7 段階5 (2026-12-06): E9（停止応答）。
//   Owner 決定 §2.3 / §6 により RB-35 測定時だけ出力する。
//    汎用のロールバックテストマクロだけで判定しない。
//   RB-35 測定であることを C09S7Rb35Measurement で明示的に表し、
//   測定の開始と終了で必ず切り替える（残留させない）。
//   製品ビルドではマクロで閉じるため、フックも文字列も残らない。
void NoiseShaperLearner::logStopResponse (const convo::C09S7SequenceState& sequenceState,
                                          const convo::SessionInitRetryState& retryState) const
{
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    // RB-35 測定中でなければ出力しない（Owner 決定 §6-3 / §6-4）。
    if (! convo::shouldEmitStopResponse())
        return;

    if (! convo::consumeAtomic(diagnosticLogEnabled_, std::memory_order_acquire))
        return;

    const std::uint64_t nowMs = steadyClockMs();
    const std::uint64_t reqMs = convo::consumeAtomic(stopRequestedAtMs_, std::memory_order_acquire);

    std::string body = "pid=" + std::to_string (processIdForLog());
    body += " runId=" + sequenceState.runId();
    if (reqMs == 0)
    {
        body += " stop_req_ms=null stop_ret_ms=null delta_ms=null";
    }
    else
    {
        body += " stop_req_ms=" + std::to_string (reqMs);
        body += " stop_ret_ms=" + std::to_string (nowMs);
        body += " delta_ms=" + std::to_string (nowMs >= reqMs ? nowMs - reqMs : 0);
    }

    const std::string* seq = sequenceState.opened() ? &sequenceState.currentId() : nullptr;
    std::uint64_t idx = sequenceState.attemptIndex();
    writeC09S7Log ("E9", nowMs, seq, seq != nullptr ? &idx : nullptr, body);

    (void) retryState;   // 将来の拡張用。現在は使わない。
#else
    (void) sequenceState;
    (void) retryState;
#endif
}

// ★ C09S-7 段階5 (2026-12-06): 観測ログの出力口。
//   有効フラグが偽なら整形せずに戻る（通常 GUI と、--cli-log-file 無しの CLI）。
//   出力先は current logger（CLI 指定時は SizeCappedFileLogger）。
//   RT スレッドからは呼ばない。呼ぶのは学習ワーカーの非 RT 経路だけである。
void NoiseShaperLearner::writeC09S7Log (const char* event, std::uint64_t tMs,
                                        const std::string* sequenceId,
                                        const std::uint64_t* attemptIndex,
                                        const std::string& body) const
{
    if (! convo::consumeAtomic(diagnosticLogEnabled_, std::memory_order_acquire))
        return;

    convo::C09S7LineParts parts;
    parts.ev = event;
    parts.tMs = tMs;
    parts.seq = sequenceId;
    parts.idx = attemptIndex;
    parts.body = body;

    juce::Logger::writeToLog (juce::String (convo::makeC09S7Line (parts)));
}

// プロセス ID。ログの診断用であり runId には含めない（設計 R2 §5.3）。
int NoiseShaperLearner::processIdForLog() noexcept
{
#if JUCE_WINDOWS
    return static_cast<int> (::GetCurrentProcessId());
#else
    return static_cast<int> (::getpid());
#endif
}

void NoiseShaperLearner::runMultiStart(const SessionSignature& activeSession,
                                       const std::stop_token& stopToken) noexcept
{
    convo::publishAtomic(progress.status, Status::WaitingForAudio, std::memory_order_release);

    // 評価に必要なセグメントが溜まるまで待機
    while (segmentBuffer && segmentBuffer->getNumAvailableSamples() < kRecentSampleRequest
           && ! convo::consumeAtomic(stopRequested, std::memory_order_acquire)
           && ! stopToken.stop_requested())
    {
        drainCaptureQueue(activeSession);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    if (convo::consumeAtomic(stopRequested, std::memory_order_acquire) || stopToken.stop_requested())
        return;

    const int segmentCount = buildTrainingSegments();
    if (segmentCount < 2)
        return;

    double bestRestartScore = std::numeric_limits<double>::max();
    State bestRestartState;
    State initialState;
    getState(bestRestartState);
    initialState = bestRestartState;   // 初期状態を保存

    const int evaluationBitDepth = engine.getDitherBitDepth() > 0 ? engine.getDitherBitDepth() : 24;

    const int restarts = convo::consumeAtomic(settings.cmaesRestarts, std::memory_order_acquire);
    for (int restartIdx = 0; restartIdx < restarts; ++restartIdx)
    {
        if (convo::consumeAtomic(stopRequested) || stopToken.stop_requested()) break;

        // 初期状態に戻してからシードを変える
        setState(initialState);
        {
            std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
            optimizer.setSeed(makeDeterministicRestartSeed(activeSession.sampleRateHz,
                                                           activeSession.bitDepth,
                                                           activeSession.adaptiveCoeffBankIndex,
                                                           activeSession.sessionId,
                                                           restartIdx));
        }

        // 数世代だけ回して良し悪しを判断
        for (int g = 0; g < 3; ++g)
        {
            const std::uint64_t epochAtSample =
                convo::consumeAtomic(optimizerStateEpoch, std::memory_order_acquire);
            {
                std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
                optimizer.sample(candidatePopulationMatrix());
            }
            int dummyIdx = 0;
            double currentBestScore = 0.0;
            const double restartMargin =
                convo::consumeAtomic(settings.coeffSafetyMargin, std::memory_order_acquire);
            evaluatePopulation(segmentCount,
                               evaluationBitDepth,
                               dummyIdx,
                               currentBestScore,
                               stopToken,
                               restartMargin);
            bool restartUpdated = false;
            {
                std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
                if (convo::consumeAtomic(optimizerStateEpoch, std::memory_order_relaxed)
                    == epochAtSample)
                {
                    optimizer.update(candidatePopulationMatrix(), candidateFitnessData());
                    restartUpdated = true;
                }
            }
            // ★ review: a restore replaced the optimizer state between the
            //   sample and the update; discard this generation.
            if (! restartUpdated)
                continue;

            if (currentBestScore < bestRestartScore)
            {
                bestRestartScore = currentBestScore;
                getState(bestRestartState);
            }
        }
    }
    // 最も良かった状態に復元
    setState(bestRestartState);
}

NoiseShaperLearner::SessionSignature NoiseShaperLearner::normalizeSessionSignature(
    const SessionSignature& raw) const noexcept
{
    SessionSignature normalized = raw;

    // bitDepth の補完。現行 resetLearningSession() と同じ fallback を維持する。
    if (normalized.bitDepth <= 0)
        normalized.bitDepth = kAdaptiveBitDepthValues[0];

    // bank は変更しない（範囲外値はそのまま保持し、照合で無効と判定させる）。
    // クランプすると壊れた snapshot が別の有効バンクへ化ける（設計 §6.2）。
    if (raw.sampleRateHz > 0)
    {
        normalized.sampleRateHz = raw.sampleRateHz;   // 段 1
        return normalized;
    }

    if (raw.adaptiveCoeffBankIndex >= 0
        && raw.adaptiveCoeffBankIndex < kNumAdaptiveCoeffBanks)
    {
        // 段 2: 複合番号を成分分解し、srBank の代表値を渡す。
        //   現行コードは複合番号をそのまま getAdaptiveSampleRateBankHz() へ渡して
        //   内部 clamp により 768000 Hz になっていた（設計 §6.5 の指摘）。
        const int srBank = raw.adaptiveCoeffBankIndex / convo::kRollbackBanksPerSampleRate;
        normalized.sampleRateHz = convo::kRollbackSampleRatesHz[srBank];
        return normalized;
    }

    // 段 3: 実デバイスレート。releaseResources() 後は 0.0 になり得るため検査する。
    const int engineHz = checkedRateHz(engine.getSampleRate());
    if (engineHz > 0 && engineHz != convo::kRateCaptureFailed)
    {
        normalized.sampleRateHz = engineHz;
        return normalized;
    }

    normalized.sampleRateHz = 0;   // 段 4: 確定できない
    return normalized;
}

void NoiseShaperLearner::beginSessionSwitch() noexcept
{
    // ★ C09S-7 段階10 r3: Session 切替でも run 世代を進める。sessionMutex の
    //   内側だが、これは atomic の加算だけでありロック順序を変えない。
    //   capture は sessionMutex の内側で世代を読むため、切替と capture は
    //   この mutex で直列化される（設計 §7.4.4）。
    //   ★ r4: 停止境界ビットは落とさない（停止中の Session 切替でも
    //   停止は続いている）。世代だけ進める。
    (void) convo::fetchAddAtomic(sessionRunToken_, std::uint64_t { 2 },
                                 std::memory_order_acq_rel);

    const int from = static_cast<int>(currentSession_.lifecycle);
    currentSession_.lifecycle = SessionLifecycle::Initializing;
    currentSession_.signature = {};
    currentSession_.lastFailure = convo::SessionInitFailureReason::None;
    ++currentSession_.generation;
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    convo::c09s7test::onSessionLifecycleChanged(from, static_cast<int>(currentSession_.lifecycle));
#endif
}

void NoiseShaperLearner::commitSessionInitialized(const SessionSignature& normalized) noexcept
{
    const int from = static_cast<int>(currentSession_.lifecycle);
    currentSession_.lifecycle = SessionLifecycle::Active;
    currentSession_.signature = normalized;
    currentSession_.lastFailure = convo::SessionInitFailureReason::None;
    ++currentSession_.generation;
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    convo::c09s7test::onSessionLifecycleChanged(from, static_cast<int>(currentSession_.lifecycle));
#endif
}

void NoiseShaperLearner::abortSessionInitialization(
    convo::SessionInitFailureReason reason) noexcept
{
    const int from = static_cast<int>(currentSession_.lifecycle);
    currentSession_.lifecycle = SessionLifecycle::Failed;
    currentSession_.signature = {};
    currentSession_.lastFailure = reason;
    ++currentSession_.generation;
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    convo::c09s7test::onSessionLifecycleChanged(from, static_cast<int>(currentSession_.lifecycle));
#endif
}

bool NoiseShaperLearner::isCurrentSessionActive() const noexcept
{
    std::lock_guard<std::mutex> sessionLock(sessionMutex);
    return currentSession_.lifecycle == SessionLifecycle::Active;
}

bool NoiseShaperLearner::currentActiveSignature(SessionSignature& out) const noexcept
{
    std::lock_guard<std::mutex> sessionLock(sessionMutex);
    if (currentSession_.lifecycle != SessionLifecycle::Active)
        return false;
    out = currentSession_.signature;
    return true;
}

convo::SessionInitFailureReason NoiseShaperLearner::lastInitFailureReason() const noexcept
{
    std::lock_guard<std::mutex> sessionLock(sessionMutex);
    return currentSession_.lastFailure;
}

std::uint64_t NoiseShaperLearner::sessionGeneration() const noexcept
{
    std::lock_guard<std::mutex> sessionLock(sessionMutex);
    return currentSession_.generation;
}

void NoiseShaperLearner::beginSessionRun() noexcept
{
    // ★ C09S-7 段階10 r4: 1 回の CAS で「世代 +1」と「停止境界の解除」を同時に行う。
    //   token = (token & ~kRunStopBoundaryBit) + 2 を CAS で確定する。途中状態を
    //   観測させないため、2 回の RMW に分けない（設計 §7.4.4.2）。
    std::uint64_t observed = convo::consumeAtomic(sessionRunToken_,
                                                 std::memory_order_acquire);
    for (;;)
    {
        const std::uint64_t desired =
            (observed & ~kRunStopBoundaryBit) + std::uint64_t { 2 };
        if (convo::compareExchangeAtomic(sessionRunToken_, observed, desired,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire))
            return;
        // 失敗時は observed が最新値に更新されている。再試行する。
    }
}

std::uint64_t NoiseShaperLearner::sessionRunToken() const noexcept
{
    // ★ C09S-7 段階10 r4: 停止境界ビットと世代を 1 語で読む。公開側
    //   （AudioEngine::publishHealthySnapshot）が learnerSnapshotMutex_ の
    //   内側から呼ぶ。sessionMutex を取らない。
    return convo::consumeAtomic(sessionRunToken_, std::memory_order_acquire);
}

std::uint64_t NoiseShaperLearner::sessionRunGeneration() const noexcept
{
    // ★ C09S-7 段階10 r3: 公開側が learnerSnapshotMutex_ の内側から呼ぶ。
    //   sessionMutex を取らない。
    //   ★ r4: token から世代番号だけを取り出す（互換 accessor）。
    return runGenerationOf (convo::consumeAtomic(sessionRunToken_,
                                                 std::memory_order_acquire));
}

std::uint64_t NoiseShaperLearner::linearizeSnapshotPublish() noexcept
{
    // ★ C09S-7 段階10 r4 (Owner 是正): 公開の線形化点。**atomic RMW** である。
    //   `fetch_or(0)` は値を変えないが、Modification Order に 1 エントリを追加する。
    //   したがって stopLearning() の fetchOrAtomic(kRunStopBoundaryBit) と
    //   この RMW は同じ atomic 上で全順序になり、返る「変更前の値」で
    //   どちらが先かを判定できる（acquire load ではこの保証が無い）。
    //   acq_rel は「変更前の値を acquire で観測し、以降の release と同期する」
    //   既存の fetchOrAtomic と同じ指定である。
    //   mutex は取らない。sessionMutex も learnerSnapshotMutex_ も追加取得しない。
    return convo::fetchOrAtomic(sessionRunToken_, std::uint64_t { 0 },
                                std::memory_order_acq_rel);
}

convo::RollbackSessionKey NoiseShaperLearner::toKey(
    const SessionSignature& signature) noexcept
{
    convo::RollbackSessionKey key;
    key.sessionId = signature.sessionId;
    key.sampleRateHz = signature.sampleRateHz;
    key.bitDepth = signature.bitDepth;
    key.adaptiveCoeffBankIndex = signature.adaptiveCoeffBankIndex;
    return key;
}

bool NoiseShaperLearner::initializeSession(const SignatureCaptureResult& captured,
                                           bool resume) noexcept
{
    // resetLearningSession() の戻り値は void のまま（呼び出し元 2 箇所を変えない）。
    // 成功判定は直後の lifecycle で行い、sampleRateHz != 0 では判定しない（問題 A-8）。
    resetLearningSession(captured, resume);
    return isCurrentSessionActive();
}

bool NoiseShaperLearner::waitForRetryOrStop(std::uint64_t deadlineMs,
                                            const std::stop_token& stopToken) const noexcept
{
    // 25 ms 以下のスライスで停止要求だけを確認する。セッション条件
    // （取得の安定性・署名・engine rate）は監視しない（設計 §4.7.4）。
    // 25 ms は実装値であり、実時間の上限を保証しない（RB-35 は 200 ms で判定）。
    constexpr auto slice = std::chrono::milliseconds(
        static_cast<long long>(convo::kSessionInitRetryPollIntervalMs));

    for (;;)
    {
        if (convo::consumeAtomic(stopRequested, std::memory_order_acquire)
            || stopToken.stop_requested())
            return false;

        const std::uint64_t nowMs = steadyClockMs();
        if (nowMs >= deadlineMs)
            return true;

        const std::uint64_t remainingMs = deadlineMs - nowMs;
        const auto sleepMs = remainingMs < convo::kSessionInitRetryPollIntervalMs
            ? std::chrono::milliseconds(static_cast<long long>(remainingMs))
            : slice;
        std::this_thread::sleep_for(sleepMs);
    }
}

convo::SessionInitRetryState NoiseShaperLearner::advanceRetryAfterFailure(
    convo::SessionInitRetryState state,
    const convo::SessionInitRetryInput& input,
    const convo::RollbackSessionKey& normalizedCandidate,
    convo::SessionInitFailureReason reason) noexcept
{
    // ★ C09S-7 (2026-12-06) 修正2: recordSessionInitFailure() は
    //   「呼び出し前の state」だけで条件 2〜4 の回復を判定する。
    //   したがって新しい reason と resume は、記録処理の後で設定する。
    //   先に上書きすると NoValidSampleRate からの回復（条件 4）や
    //   UnstableCapture からの回復（条件 2）の判定が失われる。
    convo::recordSessionInitFailure(state, input, normalizedCandidate);
    state.resume = input.resume;
    state.reason = reason;
    return state;
}

convo::SessionInitRetryState NoiseShaperLearner::makeInitialRetryState(
    const convo::SessionInitRetryInput& input,
    const SignatureCaptureResult& captured,
    convo::SessionInitFailureReason reason) noexcept
{
    convo::SessionInitRetryState state;
    state.armed = true;
    state.resume = input.resume;
    state.reason = reason;
    state.failedEngineRateHz = input.engineRateHz;
    state.backoffMs = convo::kSessionInitRetryInitialDelayMs;
    state.nextAttemptMs = input.nowMs + convo::kSessionInitRetryInitialDelayMs;

    // ★ C09S-7 (2026-12-06) 修正1: failedKey は「比較に使える実測キー」だけを
    //   記録する。Unstable の取得結果には有効な candidate が無いため、
    //   正規化してはならない（全 0 の署名を bank 代表値で補うと、実在しない
    //   セッションを failedKey として捏造し、条件 3 の比較を狂わせる）。
    //   Unstable では failedKey を全 0（無効値）のまま残す。条件 2 は
    //   failedKey ではなく reason と取得の安定性で判定するため、この値で
    //   回復判定は失われない。
    if (captured.status == SignatureCaptureStatus::Captured)
        state.failedKey = convo::normalizeForComparison(input.candidate, input.engineRateHz);
    else
        state.failedKey = {};

    return state;
}

void NoiseShaperLearner::resetLearningSession(const SignatureCaptureResult& captured,
                                              bool resume) noexcept
{
    if (segmentBuffer) segmentBuffer->clear();

    if (!resume)
    {
        accumulatedPlaybackSeconds = 0.0;
        convo::publishAtomic(historyCount, 0, std::memory_order_release);
        {
            const std::scoped_lock<std::mutex> lock(historyMutex);
            bestScoreHistory.fill(0.0);
            historyHead = 0;
        }
        convo::publishAtomic(progress.iteration, 0, std::memory_order_release);
        convo::publishAtomic(progress.segmentCount, 0, std::memory_order_release);
        convo::publishAtomic(progress.bestScore, 0.0, std::memory_order_release);
        convo::publishAtomic(progress.latestScore, 0.0, std::memory_order_release);
    }

    convo::publishAtomic(progress.status, Status::WaitingForAudio, std::memory_order_release);

    // ★ C-09 / C09S-3 (2026-12-04): session 情報の確定から State の確定までを
    //   sessionMutex で囲む。ロック順序は sessionMutex → optimizerMutex
    //   （getState / setState / loadLearnedStateUnlocked の内側）。
    // ★ C09S-7: 遷移（begin / commit / abort）はこの 1 つの臨界区間で行い、
    //   途中で mutex を解放しない（設計 §4.6.1）。
    {
        std::lock_guard<std::mutex> sessionLock(sessionMutex);

#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
        // ★ C09S-7: テスト専用の順序固定 seam（設計 §5.4.1）。
        //   sessionMutex 取得直後・照合の前に呼ぶ。フックが返るまでこのスレッドは
        //   sessionMutex を保持している。製品ビルドでは宣言も呼び出しも存在しない。
        convo::c09s7test::onSessionCriticalSectionEntered(*this);
#endif

        // 1. 前セッションの署名を先に消す（取得結果の検査より前）。
        beginSessionSwitch();

        // 2. 取得結果の検査。Unstable は署名として扱わない（問題 A）。
        if (captured.status != SignatureCaptureStatus::Captured)
        {
            abortSessionInitialization(convo::SessionInitFailureReason::UnstableCapture);
            convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
            setErrorMessage("Learning session rejected: unstable session signature");
            return;
        }

        // 3. 正規化とレート確定（段 1〜3）。0 Hz を後続へ渡さない。
        const SessionSignature normalized = normalizeSessionSignature(captured.signature);
        if (! (normalized.sampleRateHz > 0)
            || normalized.sampleRateHz == convo::kRateCaptureFailed)
        {
            abortSessionInitialization(convo::SessionInitFailureReason::NoValidSampleRate);
            convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
            setErrorMessage("Learning session rejected: no valid sample rate");
            return;
        }

        // 4. 正規化後の署名が内部整合か（範囲外 bank / rate⇔srBank / bitDepth⇔bdIdx）。
        if (! convo::isConsistentSessionKey(toKey(normalized)))
        {
            abortSessionInitialization(convo::SessionInitFailureReason::InconsistentSignature);
            convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
            setErrorMessage("Learning session rejected: inconsistent session signature");
            return;
        }

        const double sessionSampleRateVal = static_cast<double>(normalized.sampleRateHz);
        const int sessionBitDepthVal = normalized.bitDepth;

        // ここまで到達したときだけ評価コンテキストを設定する（I-6 / I-7）。
        configureEvaluationContexts(sessionSampleRateVal);
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
        ++g_configureCallCount;
#endif

        // Try to load persistent state first
        // ★ Phase 4E: ルート解決は convo::appDataRoot() に一元化（CONVOPEQ_APPDATA_DIR 対応）。
        const auto appDataDir = convo::appDataRoot();
        const auto stateFile = appDataDir.getChildFile("learned_state.xml");
        const bool loaded = loadLearnedStateUnlocked(stateFile, normalized);

        // ★ C09S-7 (2026-12-06): 保存済み State を適用できなかった初期化は、
        //   sessionId だけが変わっても学習の母集団が旧セッションのままである。
        //   この事実を currentSession_ ではなく呼び出し元へ返せないため、
        //   resume が要求されたのに復元できなかったことをログに残す。
        //   挙動は変えない（従来どおり蓄積を維持する）。
        if (resume && ! loaded)
            juce::Logger::writeToLog("[NoiseShaperLearner] resume requested but no learned state was restored");

        // bank が有効な範囲のときだけ Engine 側 State の復元を試みる
        // （getAdaptiveCoeffBankForIndex の clamp に頼らない。設計 §6.5）。
        const bool bankUsable = normalized.adaptiveCoeffBankIndex >= 0
            && normalized.adaptiveCoeffBankIndex < kNumAdaptiveCoeffBanks;

        if (loaded)
        {
            // State loaded, but we might still want to resume from engine state if it's more recent
            State engineState;
            if (bankUsable
                && resume
                && engine.getAdaptiveNoiseShaperState(normalized.adaptiveCoeffBankIndex, engineState)
                && engineState.iteration > 0)
            {
                setState(engineState);
            }
        }
        else
        {
            State savedState;
            if (bankUsable
                && resume
                && engine.getAdaptiveNoiseShaperState(normalized.adaptiveCoeffBankIndex, savedState)
                && savedState.iteration > 0)
            {
                setState(savedState);
            }
            else
            {
                double initialCoefficients[kOrder] = {};
                engine.getAdaptiveCoefficientsForSampleRateAndBitDepth(sessionSampleRateVal, sessionBitDepthVal,
                                                                      initialCoefficients, kOrder);
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
                ++g_initialCoeffCallCount;
#endif
                {
                    std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
                    optimizer.initFromParcor(initialCoefficients);
                }

                for (int i = 0; i < kOrder; ++i)
                    convo::publishAtomic(bestCoefficients[static_cast<size_t>(i)], initialCoefficients[i], std::memory_order_release);
            }
        }

        // 6. すべて成功したら Active と署名を同時に公開する。
        commitSessionInitialized(normalized);
    }
}

NoiseShaperLearner::DrainStats NoiseShaperLearner::drainCaptureQueue(const SessionSignature& session) noexcept
{
    DrainStats stats {};
    AudioBlock block {};
    while (captureQueue.pop(block))
    {
        if (block.numSamples <= 0)
            continue;

        const bool sessionIdCompatible = (session.sessionId == 0u)
            || (block.sessionId == 0u)
            || (block.sessionId == session.sessionId);
        if (!sessionIdCompatible)
        {
            ++stats.droppedBySession;
            ++stats.dropReasonCounts[static_cast<size_t>(DropReason::Session)];
            continue;
        }

        const bool sampleRateCompatible = (session.sampleRateHz <= 0)
            || (block.sampleRateHz <= 0)
            || (block.sampleRateHz == session.sampleRateHz);

        if (!sampleRateCompatible)
        {
            ++stats.droppedBySampleRate;
            ++stats.dropReasonCounts[static_cast<size_t>(DropReason::SampleRate)];
            // ★ v8.3 DIAG: block.sampleRateHz と session.sampleRateHz の実値
            #if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
            juce::Logger::writeToLog(juce::String::formatted(
                "[NoiseShaperLearner] dropBySampleRate: block.sr=%d session.sr=%d sessionId=%llu",
                block.sampleRateHz, session.sampleRateHz,
                (unsigned long long)session.sessionId));
            #endif
            continue;
        }

        if (block.adaptiveCoeffBankIndex != session.adaptiveCoeffBankIndex)
        {
            ++stats.droppedByBank;
            ++stats.dropReasonCounts[static_cast<size_t>(DropReason::Unknown)];
            continue;
        }

        if (segmentBuffer) segmentBuffer->pushBlock(block.L, block.R, block.numSamples);
        const int playbackSampleRateHz = (session.sampleRateHz > 0)
            ? session.sampleRateHz
            : ((block.sampleRateHz > 0) ? block.sampleRateHz : 48000);
        accumulatedPlaybackSeconds += static_cast<double>(block.numSamples)
            / static_cast<double>(playbackSampleRateHz);
        ++stats.acceptedBlocks;
    }
    convo::publishAtomic(progress.elapsedPlaybackSeconds, accumulatedPlaybackSeconds, std::memory_order_release);
    return stats;
}

int NoiseShaperLearner::buildTrainingSegments() noexcept
{
    // Reset buckets
    for (int i = 0; i < kNumLevels; ++i)
        levelBucketCounts[i] = 0;

    // ★ ヒープ確保（スタック544KB→解放）. T9 (A05) の makeAlignedArrayZero を使用
    convo::ScopedAlignedArray<double> recentLeft;
    convo::ScopedAlignedArray<double> recentRight;
    try {
        recentLeft = convo::makeAlignedArrayZero<double>(kRecentSampleRequest);
        recentRight = convo::makeAlignedArrayZero<double>(kRecentSampleRequest);
    } catch (const std::bad_alloc&) {
        juce::Logger::writeToLog("[DIAG] buildTrainingSegments: bad_alloc, "
            "training skipped");
        return 0;
    }

    const int maxRequired = kRecentSampleRequest;
    const int copiedSamples = segmentBuffer ? segmentBuffer->copyLatest(recentLeft.get(), recentRight.get(), maxRequired) : 0;

    if (copiedSamples < AudioSegment::kLength)
        return 0;

    int totalSegments = 0;
    const int usableSamples = copiedSamples;

    for (int start = 0;
         start + AudioSegment::kLength <= usableSamples
         && totalSegments < kMaxTrainingSegments;
         start += kSegmentHop)
    {
        double sumSquares = 0.0;
        double maxPeak = 0.0;
        for (int sample = 0; sample < AudioSegment::kLength; ++sample)
        {
            const double l = recentLeft[start + sample];
            const double r = recentRight[start + sample];
            sumSquares += 0.5 * (l * l + r * r);
            maxPeak = std::max(maxPeak, std::max(std::abs(l), std::abs(r)));
        }

        const double rms = std::sqrt(sumSquares / static_cast<double>(AudioSegment::kLength));
        if (rms < kMinRMS)
            continue;

        // Spectral classification
        const double crestFactor = (rms > 1e-9) ? (maxPeak / rms) : 1.0;
        SpectralType type = SpectralType::Broadband;
        if (crestFactor > 5.0) type = SpectralType::Transient;
        else if (crestFactor < 1.6) type = SpectralType::Tonal;

        // For each target level, if the bucket is not full, add a normalized version
        for (int i = 0; i < kNumLevels; ++i)
        {
            if (levelBucketCounts[i] < kMaxSegmentsPerLevel)
            {
                const double targetRMS = std::pow(10.0, kTargetLevelsDB[i] / 20.0);

                // Calculate gain to reach target RMS, but limit by peak headroom
                double gain = targetRMS / rms;
                if (maxPeak * gain > kPeakHeadroom)
                    gain = kPeakHeadroom / maxPeak;

                auto& leveled = levelBuckets[i][levelBucketCounts[i]];
                leveled.targetRMS = targetRMS;
                leveled.appliedGain = gain;
                leveled.type = type;

                for (int sample = 0; sample < AudioSegment::kLength; ++sample)
                {
                    leveled.segment.left[sample] = recentLeft[start + sample] * gain;
                    leveled.segment.right[sample] = recentRight[start + sample] * gain;
                }

                // Precompute masking thresholds for this segment
                precomputeMaskingThresholds(leveled, currentSessionSampleRate());

                levelBucketCounts[i]++;
                totalSegments++;
            }
        }
    }

    return totalSegments;
}

double NoiseShaperLearner::evaluateCandidate(EvaluationContext& context,
                                             const double* candidateCoefficients,
                                             int numSegments,
                                             int evaluationBitDepth,
                                             double safetyMargin) noexcept
{
    juce::ScopedNoDenormals noDenormals;

    std::array<double, kOrder> mappedCoeffs;
    for (int i = 0; i < kOrder; ++i)
    {
        const double k = std::tanh(candidateCoefficients[i]);
        mappedCoeffs[static_cast<size_t>(i)] = LatticeNoiseShaper::clampCoeff(k, safetyMargin);
    }

    return evaluateCandidateMapped(context, mappedCoeffs.data(), numSegments, evaluationBitDepth);
}

double NoiseShaperLearner::evaluateCandidateMapped(EvaluationContext& context,
                                                   const double* mappedCoefficients,
                                                   int numSegments,
                                                   int evaluationBitDepth) noexcept
{
    juce::ScopedNoDenormals noDenormals;

    // 【追加】安定性チェック（有効な場合）
    if (convo::consumeAtomic(settings.enableStabilityCheck, std::memory_order_acquire))
    {
        if (!LatticeNoiseShaper::isStable(mappedCoefficients, kOrder))
            return 1e18; // 不安定な場合は巨大なペナルティを返す
    }

    context.shaper.prepare(evaluationBitDepth);
    context.shaper.setCoefficients(mappedCoefficients, kOrder);

    double totalWeightedScore = 0.0;
    double totalWeight = 0.0;

    for (int i = 0; i < kNumLevels; ++i)
    {
        const int count = levelBucketCounts[i];
        if (count == 0) continue;

        double levelScoreSum = 0.0;
        for (int j = 0; j < count; ++j)
        {
            if (convo::consumeAtomic(stopRequested, std::memory_order_acquire))
                break;

            const auto& leveled = levelBuckets[i][j];

            context.shaper.reset();
            juce::FloatVectorOperations::copy(context.shapedLeft, leveled.segment.left, AudioSegment::kLength);
            juce::FloatVectorOperations::copy(context.shapedRight, leveled.segment.right, AudioSegment::kLength);

            context.shaper.processStereoBlock(context.shapedLeft,
                                              context.shapedRight,
                                              AudioSegment::kLength,
                                              kOutputHeadroom);

            // Calculate error relative to headroom-scaled input
            // ローカル__restrictポインタでエイリアスなしを明示（コンパイラの自動ベクトル化促進）
            {   double* __restrict dstL = context.errorLeft;
                double* __restrict dstR = context.errorRight;
                const double* __restrict srcL = context.shapedLeft;
                const double* __restrict srcR = context.shapedRight;
                const double* __restrict refL = leveled.segment.left;
                const double* __restrict refR = leveled.segment.right;
                for (int k = 0; k < AudioSegment::kLength; ++k)
                {
                    dstL[k]  = srcL[k] - (refL[k] * kOutputHeadroom);
                    dstR[k]  = srcR[k] - (refR[k] * kOutputHeadroom);
                }
            }

            const auto result = context.fftEvaluator.evaluate(context.errorLeft, context.errorRight, &leveled.segment.maskingThresholds);

    // Hybrid score: blend time domain RMS and frequency domain composite score
            // Low level (-40/-30dBFS) -> more time domain weight (smaller alpha for freqScore)
            // High level (-20/-10dBFS) -> more freq domain weight (larger alpha for freqScore)
            double alpha = 0.5;
            if (kTargetLevelsDB[i] < -30.0) alpha = 0.3;
            else if (kTargetLevelsDB[i] > -15.0) alpha = 0.7;

            // Normalize scores to a similar scale for blending
            // result.timeDomainRms is sigma.
            // result.compositeScore is roughly N * sigma^2 * penalties.
            // We use a heuristic scaling to bring them into a comparable range (~0.0 to 1.0 for typical noise).
            const double timeScore = result.timeDomainRms * 1000.0;
            const double freqScore = std::sqrt(result.compositeScore / MklFftEvaluator::kFftLength) * 1000.0;

            levelScoreSum += (alpha * freqScore + (1.0 - alpha) * timeScore);
        }

        const double levelAverageScore = levelScoreSum / count;
        const double weight = currentLevelWeights[static_cast<size_t>(i)];
        totalWeightedScore += levelAverageScore * weight;
        totalWeight += weight;
    }

    if (totalWeight <= 0.0)
        return std::numeric_limits<double>::max();

    return totalWeightedScore / totalWeight;
}

void NoiseShaperLearner::precomputeMaskingThresholds(LeveledSegment& leveled, double sampleRate) noexcept
{
    auto& evaluator = evaluationWorkers[0].context.fftEvaluator;

    MklFftEvaluator::CcsComplex spectrumL[MklFftEvaluator::kSpectrumBins];  // ← 変更後
    MklFftEvaluator::CcsComplex spectrumR[MklFftEvaluator::kSpectrumBins];  // ← 変更後


    evaluator.computeFft(leveled.segment.left, leveled.segment.right, spectrumL, spectrumR);

    const double binWidth = (sampleRate * 0.5) / (MklFftEvaluator::kSpectrumBins - 1);

    for (int k = 0; k < MklFftEvaluator::kSpectrumBins; ++k)
    {
        const double magSqL = spectrumL[k].real * spectrumL[k].real + spectrumL[k].imag * spectrumL[k].imag;
        const double magSqR = spectrumR[k].real * spectrumR[k].real + spectrumR[k].imag * spectrumR[k].imag;
        const double avgMagSq = 0.5 * (magSqL + magSqR);
        const double freq = k * binWidth;

        leveled.segment.maskingThresholds[k] = evaluator.computeMaskingThreshold(avgMagSq, freq);
    }
}

//==============================================================================
// ★ C-09 / C09S-1 (2026-12-04): 保存 I/O を owner 非依存の自由関数へ移した。
//   以前は保存ジョブが owner lease の withOwner() の中で XML 構築とファイル
//   書き込みを行っていたため、detach() が I/O 全体の完了を待っていた。
//   現在は値スナップショットだけを受け取り、learner のメンバーへ触らない。
//==============================================================================
namespace convo
{
bool writeLearnedStateFile(const NoiseShaperLearner::LearnedStateSnapshot& snapshot,
                          const juce::File& file)
{
    juce::XmlElement xml("ConvoPeqLearnedState");
    // ★ B-15: 形式の世代を明示する。version 無しは legacyUnknown として扱われる。
    xml.setAttribute(convo::learnedstate::kVersionAttribute, convo::learnedstate::kCurrentVersion);
    xml.setAttribute(convo::learnedstate::kConversionAttribute, convo::learnedstate::kConversionParcor);
    xml.setAttribute("bestScore", snapshot.state.bestScore);
    xml.setAttribute("sampleRate", snapshot.sampleRate);
    xml.setAttribute("bitDepth", snapshot.bitDepth);
    xml.setAttribute("phase", snapshot.state.currentPhase);
    xml.setAttribute("elapsedPlaybackSeconds", snapshot.state.elapsedPlaybackSeconds);

    auto* coeffsXml = xml.createNewChildElement("BestCoefficients");
    for (int i = 0; i < NoiseShaperLearner::kOrder; ++i)
        coeffsXml->setAttribute("c" + juce::String(i), snapshot.state.bestCoefficients[i]);

    auto* cmaXml = xml.createNewChildElement("CmaMean");
    for (int i = 0; i < NoiseShaperLearner::kOrder; ++i)
        cmaXml->setAttribute("m" + juce::String(i), snapshot.state.mean[i]);

    return xml.writeTo(file);
}
} // namespace convo

// ★ C09S-7 (2026-12-06): rollback snapshot の適用（設計 §5.2）。
//   照合と適用を 1 つの sessionMutex 臨界区間で行う。二段階方式は禁止
//   （照合後・適用前に resetLearningSession() が走る TOCTOU を残すため）。
//   ロック順序は sessionMutex → optimizerMutex（setState が後者を取る）。
NoiseShaperLearner::RollbackApplyOutcome
NoiseShaperLearner::tryApplyRollbackSnapshot (const State& state,
                                              const convo::RollbackSessionKey& snapshotSession) noexcept
{
    std::lock_guard<std::mutex> sessionLock(sessionMutex);
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    convo::c09s7test::onSessionCriticalSectionEntered(*this);
#endif

    // 1. 現在のセッション生存状態を正本から取得する。
    //    Active でなければ署名は存在しないものとして拒否する（設計 §4.6.2）。
    const SessionState current = currentSession_;
    if (current.lifecycle != SessionLifecycle::Active)
        return { false, convo::RollbackMatchResult::InvalidCurrentSession };

    // 2. snapshot 側と現在側の 4 要素を照合する（純粋関数）。
    const auto result = convo::evaluateRollbackSessionMatch (
        snapshotSession, toKey (current.signature));
    if (result != convo::RollbackMatchResult::Match)
        return { false, result };   // State を部分適用しない

    // 3. 一致したときだけ適用する。setState() は optimizerMutex だけを取る。
    setState (state);

    // 4. 現在のセッション識別情報は書き換えない（設計 §8）。
    return { true, convo::RollbackMatchResult::Match };
}

// ★ C09S-7: 拒否ログ用の現在側 4 要素（診断専用）。Active でなければ全 0。
convo::RollbackSessionKey NoiseShaperLearner::currentRollbackSessionKey() const noexcept
{
    std::lock_guard<std::mutex> sessionLock(sessionMutex);
    if (currentSession_.lifecycle != SessionLifecycle::Active)
        return convo::RollbackSessionKey {};
    return toKey (currentSession_.signature);
}

NoiseShaperLearner::LearnedStateSnapshot
NoiseShaperLearner::captureLearnedStateSnapshot() const noexcept
{
    // ★ C-09 / C09S-3: session 情報と State を 1 つの世代として切り出す。
    //   ロック順序は sessionMutex → optimizerMutex。resetLearningSession() も
    //   同じ順序で session 情報を書き、getState() を呼ぶ。
    std::lock_guard<std::mutex> sessionLock(sessionMutex);
    LearnedStateSnapshot snapshot;
    // ★ r3/r4: token は状態より先に読む（設計 §7.4.4.2）。停止境界込みで
    //   記録し、公開側は完全一致を要求する。読むのは sessionMutex の内側。
    snapshot.sessionRunToken =
        convo::consumeAtomic(sessionRunToken_, std::memory_order_acquire);
    snapshot.sessionGeneration = runGenerationOf (snapshot.sessionRunToken);
    getState(snapshot.state);   // optimizerMutex を内側で取得
    // ★ C09S-7: 署名は Active のときだけ有効。非 Active では全 0 を返す
    //   （保存形式は変えない。sessionId は XML に書かない）。
    if (currentSession_.lifecycle == SessionLifecycle::Active)
    {
        snapshot.sampleRate = static_cast<double>(currentSession_.signature.sampleRateHz);
        snapshot.bitDepth = currentSession_.signature.bitDepth;
        snapshot.sessionId = currentSession_.signature.sessionId;
        // ★ C09S-7 段階6: rollback の 4 要素目。同じ臨界区間でそろえる
        //   （2 回の取得で世代がずれる余地を残さない。設計 §7.4）。
        snapshot.adaptiveCoeffBankIndex =
            currentSession_.signature.adaptiveCoeffBankIndex;
    }
    return snapshot;
}

bool NoiseShaperLearner::saveLearnedState(const juce::File& file) const
{
    // ★ C-09: 後方互換の薄いラッパー。XML 構築と I/O は owner 非依存の自由関数。
    return convo::writeLearnedStateFile(captureLearnedStateSnapshot(), file);
}

bool NoiseShaperLearner::loadLearnedState(const juce::File& file)
{
    // ★ C-09 (2026-12-04): session 情報の照合を sessionMutex 下で行う。
    //   非再帰 mutex なので、resetLearningSession() からは Unlocked 版を呼ぶ。
    std::lock_guard<std::mutex> sessionLock(sessionMutex);
    return loadLearnedStateUnlocked(file);
}

bool NoiseShaperLearner::loadLearnedStateUnlocked(const juce::File& file)
{
    // 呼び出し側が sessionMutex を保持していること（公開 wrapper）。
    // Active のときだけ「現在のセッション」と比較する。Initializing 中の
    // 暗黙読み込みは行わない（設計 §6.3）。
    if (currentSession_.lifecycle != SessionLifecycle::Active)
        return false;
    return loadLearnedStateUnlocked(file, currentSession_.signature);
}

bool NoiseShaperLearner::loadLearnedStateUnlocked(const juce::File& file,
                                                  const SessionSignature& target) noexcept
{
    // 呼び出し側が sessionMutex を保持していること（resetLearningSession の
    // Initializing 区間）。比較対象は currentSession_ ではなく target
    // （Initializing 中は全 0 のため）。
    auto xml = convo::safeinput::parseXmlFile(file);
    if (xml == nullptr || !xml->hasTagName("ConvoPeqLearnedState"))
        return false;

    // ★ B-15: 形式の世代を確認する。
    //   - version 無し: 旧形式（二重 tanh）か新形式かを値から決められないため
    //     legacyUnknown として扱い、値を変更しない（自動変換は行わない）。
    //   - version 1: 旧形式。これも自動変換しない。
    //   - version 2: 現行形式。
    //   - version 3 以上: 未知。状態を壊さないよう読み込みを拒否する。
    const auto versionInfo = convo::learnedstate::readVersion(*xml);
    if (versionInfo.version > convo::learnedstate::kCurrentVersion)
    {
        juce::Logger::writeToLog("[NoiseShaperLearner] loadLearnedState refused: unknown version "
                                 + juce::String(versionInfo.version));
        return false;
    }

    const bool legacyUnknown = versionInfo.legacyUnknown || versionInfo.legacyV1;
    convo::publishAtomic(learnedStateLegacyUnknown_, legacyUnknown, std::memory_order_release);
    if (legacyUnknown)
    {
        juce::Logger::writeToLog("[NoiseShaperLearner] learned_state.xml has no version or version 1; "
                                 "loaded as-is (legacyUnknown). Run --migrate-learned-state to convert explicitly.");
    }

    const double savedSampleRate = xml->getDoubleAttribute("sampleRate");
    const int savedBitDepth = xml->getIntAttribute("bitDepth");

    // Only load if sample rate and bit depth match
    if (std::abs(savedSampleRate - static_cast<double>(target.sampleRateHz)) > 0.1
        || savedBitDepth != target.bitDepth)
        return false;

    // ★ C-08: the XML is external input. Every attribute is range-checked before it is
    //   published; a NaN/Inf or out-of-range value would otherwise reach the adaptive
    //   filter coefficients and the progress readouts. Rejected fields keep the current
    //   value instead of being zeroed, so one bad attribute does not reset the rest.
    const double savedBestScore = xml->getDoubleAttribute("bestScore");
    if (std::isfinite(savedBestScore) && savedBestScore >= 0.0)
        convo::publishAtomic(progress.bestScore, savedBestScore, std::memory_order_release);

    const int savedPhase = xml->getIntAttribute("phase");
    if (savedPhase >= 1 && savedPhase <= 3)
        convo::publishAtomic(progress.currentPhase, savedPhase, std::memory_order_release);

    const double savedElapsed = xml->getDoubleAttribute("elapsedPlaybackSeconds");
    if (std::isfinite(savedElapsed) && savedElapsed >= 0.0)
        convo::publishAtomic(progress.elapsedPlaybackSeconds, savedElapsed, std::memory_order_release);

    if (auto* coeffsXml = xml->getChildByName("BestCoefficients"))
    {
        const double margin = convo::consumeAtomic(settings.coeffSafetyMargin, std::memory_order_acquire);
        for (int i = 0; i < kOrder; ++i)
        {
            const double raw = coeffsXml->getDoubleAttribute("c" + juce::String(i));
            convo::publishAtomic(bestCoefficients[i],
                                 LatticeNoiseShaper::clampCoeff(raw, margin),
                                 std::memory_order_release);
        }
    }

    if (auto* cmaXml = xml->getChildByName("CmaMean"))
    {
        // ★ review: the CMA mean lives in unconstrained space, not in reflection space.
        //   Clamping it to ±0.999999 distorted a valid mean (e.g. 2.0). Keep finite values
        //   and only bound the range where tanh has already saturated.
        double mean[kOrder] = {};
        for (int i = 0; i < kOrder; ++i)
        {
            const double raw = cmaXml->getDoubleAttribute("m" + juce::String(i));
            mean[i] = std::isfinite(raw) ? juce::jlimit(-50.0, 50.0, raw) : 0.0;
        }

        // We only restore the mean, keeping other CMA state as literature defaults or engine state
        // unless we want full CMA state persistence. For now, mean + bestCoeffs is a good warm start.
        {
            std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
            optimizer.setMean(mean);
            convo::fetchAddAtomic(optimizerStateEpoch, std::uint64_t{1}, std::memory_order_acq_rel);
        }
    }

    return true;
}

bool NoiseShaperLearner::publishGenerationResult(const double* parcor, double score,
                                                 int evaluatedCandidates,
                                                 std::uint64_t expectedEpoch,
                                                 double safetyMargin) noexcept
{
    // ★ C-02: parcor is already mapped through tanh by CmaEsOptimizer::toParcor().
    //   Do not apply tanh again.
    // ★ review: commit the result under the optimizer mutex, and only if no restore landed
    //   since the sample. A restore that happens after the update must win; otherwise the
    //   restored coefficients and score are overwritten by the older generation.
    std::array<double, kOrder> mappedCoeffs;
    {
        std::lock_guard<std::mutex> optimizerLock(optimizerMutex);
        if (convo::consumeAtomic(optimizerStateEpoch, std::memory_order_relaxed) != expectedEpoch)
            return false;

        for (int i = 0; i < kOrder; ++i)
        {
            const double k = LatticeNoiseShaper::clampCoeff(parcor[i], safetyMargin);
            mappedCoeffs[static_cast<size_t>(i)] = k;
            convo::publishAtomic(bestCoefficients[static_cast<size_t>(i)], k, std::memory_order_release);
        }

        convo::publishAtomic(progress.bestScore, score, std::memory_order_release);
    }

    // 非同期保存（間隔制限付き）
    const auto now = std::chrono::steady_clock::now();
    if (now - lastSaveTime >= kSaveInterval)
    {
        lastSaveTime = now;

        const auto appDataDir = convo::appDataRoot();
        const auto stateFile = appDataDir.getChildFile("learned_state.xml");
        const auto filePath = stateFile.getFullPathName();

        // ★ C-09 / C09S-1 (2026-12-04): 保存に必要な値を値スナップショットとして
        //   切り出し、I/O は owner lease の外で行う。detach() が待つのは失敗通知の
        //   短い callback だけになり、XML 構築とファイル書き込みは待たない。
        const auto snapshot = captureLearnedStateSnapshot();
        const auto saveFile = juce::File(filePath);
        auto lease = ownerLease_;
        g_saveThreadPool.addJob([snapshot, saveFile, lease]()
        {
            if (convo::writeLearnedStateFile(snapshot, saveFile))
                return;

            // 失敗通知だけ owner lease を使う（I/O は owner の外）。
            lease->withOwner([](NoiseShaperLearner& self)
            {
                convo::publishAtomic(self.errorMessage, "Failed to save learned state", std::memory_order_release);
            });
        });
    }

    // Capture state on worker thread
    // 注: 以下の currentState はスナップショットとは別に取得（非同期保存用のスナップショットは上で取得済み）
    State currentState;
    getState(currentState);

    // Capture bank info
    const double sr = engine.getSampleRate();
    const int bd = engine.getDitherBitDepth();
    const auto currentMode = static_cast<LearningMode>(convo::consumeAtomic(progress.learningMode, std::memory_order_acquire));
    const int bankIndex = AudioEngine::getAdaptiveCoeffBankIndex(sr, bd, currentMode);

    // ★ C-09 (2026-12-04): WeakReference ではなく owner lease。
    auto lease = ownerLease_;
    juce::MessageManager::callAsync([lease, mappedCoeffs, currentState, bankIndex, expectedEpoch]()
    {
        lease->withOwner([&](NoiseShaperLearner& self)
        {
            // ★ review: the bank write is the last step of the result's lifetime. The epoch
            //   check and both engine writes share the optimizer mutex with setState, so a
            //   restore cannot slip between them. requestAdaptiveAutosave() runs afterwards
            //   because its callback may call back into this learner.
            {
                std::lock_guard<std::mutex> optimizerLock(self.optimizerMutex);
                if (convo::consumeAtomic(self.optimizerStateEpoch, std::memory_order_relaxed) != expectedEpoch)
                    return;

                // ★ 2026-06-24 [Phase C'] submitRebuildIntent 無効化（実験ブランチ用）。
                //   RuntimeWorld非依存確定済み（setAdaptiveNoiseShaperState/requestAdaptiveAutosave
                //   は bank 直接書込 + ファイル保存 callback のみ。world 介在なし）。
                //   storeLearnedCoeffs → bank.generation++ により RT パスの generation tracking が
                //   係数反映を検出する。rebuild (~530ms) があっても rebuild なしでも係数は反映される。
                //   検証項目: rebuild=0回, adaptive switch継続, autosave正常, 30〜60分音飛びゼロ。
                // self->engine.submitRebuildIntent(convo::RebuildKind::Structural,
                //                                  AudioEngine::RebuildTelemetryReason::EnqueueSnapshotCommand,
                //                                  AudioEngine::RebuildTelemetryClass::Snapshot,
                //                                  AudioEngine::RebuildTelemetryPolicy::Replaceable);
                self.engine.storeLearnedCoeffs(mappedCoeffs.data());
                self.engine.setAdaptiveNoiseShaperState(bankIndex, currentState);
            }
            self.engine.requestAdaptiveAutosave();
        });
    });

    return true;
}

void NoiseShaperLearner::appendHistoryPoint(double score) noexcept
{
    const std::scoped_lock<std::mutex> lock(historyMutex);
    const int count = convo::consumeAtomic(historyCount, std::memory_order_acquire);
    if (count < kMaxHistoryPoints)
    {
        bestScoreHistory[static_cast<size_t>(historyHead)] = score;
        historyHead = (historyHead + 1) % kMaxHistoryPoints;
        convo::publishAtomic(historyCount, count + 1, std::memory_order_release);
    }
    else
    {
        bestScoreHistory[static_cast<size_t>(historyHead)] = score;
        historyHead = (historyHead + 1) % kMaxHistoryPoints;
        convo::publishAtomic(historyCount, kMaxHistoryPoints, std::memory_order_release);
    }
}
