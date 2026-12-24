//==============================================================================
// IdlePublishAttemptHarnessTests.cpp
// PR-2 harness integration tests:
//   PR2-T10 / PR2-T28 / PR2-T68 (baseline exhaustion / FrozenRetained)
//   PR2-T63 / PR2-T64 (enqueue success bind rejection)
//   PR2-T66 / PR2-T71 9 cases (Gate/owner/Reserved drain guard)
//   PR2-T67 (helper entry / reserve-after shutdown race)
//   PR2-T69 (22-Outcome telemetry table verification)
//==============================================================================

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <mutex>
#include <thread>

#include "AudioEngineHarness.h"
#include "DeferredPublicationTestAccess.h"
#include "audioengine/AtomicAccess.h"
#include "audioengine/RuntimeBuilder.h"

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
#include "IdlePublishDrainTestSeam.h"
#include "IdlePublishAttemptTestSeam.h"
#endif

namespace {

using Seq = convo::isr::PublicationSequenceId;
using Outcome = AudioEngine::IdlePublishAttemptOutcome;
using Result = AudioEngine::IdlePublishAttemptResult;

int g_idleFailures = 0;
int g_idleChecks = 0;

void checkIdle(bool cond, const char* what)
{
    ++g_idleChecks;
    if (!cond)
    {
        ++g_idleFailures;
        std::printf("  FAIL: %s\n", what);
    }
}

bool waitMs(int timeoutMs, const std::function<bool()>& pred)
{
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::milliseconds(timeoutMs);
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (pred())
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return pred();
}

void stabilizeEngine(AudioEngine& e)
{
    Seq last = DeferredPublicationTestAccess::observedWorldSequence(e);
    auto lastChange = std::chrono::steady_clock::now();
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < std::chrono::seconds(10))
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const Seq cur = DeferredPublicationTestAccess::observedWorldSequence(e);
        if (cur != last)
        {
            last = cur;
            lastChange = std::chrono::steady_clock::now();
        }
        if (std::chrono::steady_clock::now() - lastChange >= std::chrono::milliseconds(250))
            break;
    }
    (void)waitMs(5000, [&] {
        DeferredPublicationTestAccess::driveFullTimerTick(e);
        return e.pendingPublishPinCountForTest() == 0;
    });
}

bool createDeferredRequest(AudioEngine& e)
{
    DeferredPublicationTestAccess::setFadingRuntimePresent(e, true);
    e.requestStructuredRebuildIntent(convo::RebuildKind::Structural);
    const bool deferred = waitMs(30000, [&] {
        return DeferredPublicationTestAccess::orchestrator(e).hasDeferredRequest();
    });
    DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
    return deferred;
}

// PR-3 / R5 用: RebuildThread による deferred 消費・merge 吸収と競合せず、
// wrapper の hasDeferredRequest / isDeferredRequestStale 前提を保持する。
// fading 前提（test-only）を保持中は deferred 再投入が継続するため、
// wrapper 実行中に deferred 要求が消えたり古い sequence のまま供給されない。
struct ScopedDeferredRequestHold {
    AudioEngine& engine;

    explicit ScopedDeferredRequestHold(AudioEngine& e) : engine(e)
    {
        DeferredPublicationTestAccess::setFadingRuntimePresent(engine, true);
    }

    ~ScopedDeferredRequestHold()
    {
        DeferredPublicationTestAccess::setFadingRuntimePresent(engine, false);
    }

    bool waitUntilLive(int timeoutMs = 10000) const
    {
        auto& orch = DeferredPublicationTestAccess::orchestrator(engine);
        const auto deadline = std::chrono::steady_clock::now()
            + std::chrono::milliseconds(timeoutMs);
        while (std::chrono::steady_clock::now() < deadline)
        {
            if (orch.hasDeferredRequest() && ! orch.isDeferredRequestStale())
                return true;
            engine.requestStructuredRebuildIntent(convo::RebuildKind::Structural);
            // submitRebuildIntent の latest-wins window (既定 20ms) を跨いでから再投入する。
            // 連続投入すると Replaceable merge が window を更新し続け受理されない。
            for (int i = 0; i < 25 && std::chrono::steady_clock::now() < deadline; ++i)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                if (orch.hasDeferredRequest() && ! orch.isDeferredRequestStale())
                    return true;
            }
        }
        return orch.hasDeferredRequest() && ! orch.isDeferredRequestStale();
    }
};

template <typename TimerWorldViewT>
AudioEngine::IdlePublishAttemptResult runWrapperWithLiveDeferred(
    AudioEngine& e, const TimerWorldViewT& view, ScopedDeferredRequestHold& hold)
{
    AudioEngine::IdlePublishAttemptResult last {
        Outcome::RejectedNoDeferredRequest, 0 };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (std::chrono::steady_clock::now() < deadline)
    {
        auto& orch = DeferredPublicationTestAccess::orchestrator(e);
        if (! orch.hasDeferredRequest() || orch.isDeferredRequestStale())
        {
            if (! hold.waitUntilLive(100))
                continue;
        }
        last = DeferredPublicationTestAccess::runTimerIdleWrapperForTest(e, view);
        if (last.outcome != Outcome::RejectedDeferredStale
            && last.outcome != Outcome::RejectedNoDeferredRequest)
            return last;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return last;
}

void setActiveBaselineForTest(AudioEngine& e, std::uint64_t id)
{
    DeferredPublicationTestAccess::setIdlePublishBaselineFrozenForTest(e, false);
    DeferredPublicationTestAccess::setIdlePublishBaselinesForTest(
        e, AudioEngine::IdlePublishAttemptBaseline { true, id },
        AudioEngine::IdlePublishWakeBaseline {});
}

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
struct ReceiptGateState {
    std::mutex mutex;
    std::condition_variable cv;
    bool release = false;
    std::atomic<bool> timedOut { false };
};

void receiptGateHook(void* raw, std::uint64_t) noexcept
{
    auto* state = static_cast<ReceiptGateState*>(raw);
    if (state == nullptr)
        return;
    std::unique_lock<std::mutex> lock(state->mutex);
    if (!state->cv.wait_for(lock, std::chrono::seconds(15), [&] { return state->release; }))
        state->timedOut.store(true, std::memory_order_release);
}

class ScopedReceiptGate {
public:
    ScopedReceiptGate() noexcept
    {
        convo::IdlePublishAttemptTestSeam::setBeforeReceiptCompleteHook(&receiptGateHook, &state_);
    }

    ~ScopedReceiptGate()
    {
        releaseAndClear();
    }

    ScopedReceiptGate(const ScopedReceiptGate&) = delete;
    ScopedReceiptGate& operator=(const ScopedReceiptGate&) = delete;

    void releaseAndClear() noexcept
    {
        if (!active_)
            return;
        {
            std::lock_guard<std::mutex> lock(state_.mutex);
            state_.release = true;
        }
        state_.cv.notify_all();
        convo::IdlePublishAttemptTestSeam::clearBeforeReceiptCompleteHook();
        active_ = false;
    }

    [[nodiscard]] bool timedOut() const noexcept
    {
        return state_.timedOut.load(std::memory_order_acquire);
    }

private:
    ReceiptGateState state_;
    bool active_ = true;
};
#endif

bool createCompletedPin(AudioEngine& e, std::uint64_t baselineId, Seq& seqOut)
{
    setActiveBaselineForTest(e, baselineId);
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    ScopedReceiptGate gate;
#endif
    const auto result = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    const bool gateTimedOut = gate.timedOut();
    gate.releaseAndClear();
    if (gateTimedOut)
        return false;
#endif
    if (result.outcome != Outcome::EnqueuedNew || result.sequenceId == 0)
        return false;
    seqOut = result.sequenceId;
    return waitMs(15000, [&] {
        return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, seqOut);
    });
}

// ---------------------------------------------------------------------------
// PR2-T28: finalize continuation when baselineId allocation is exhausted.
// Dynamic crossfade completion timing is hardware/audio-thread dependent; this
// test verifies the allocation-failure state transition directly and checks the
// finalize source contract that capture/complete/retire/baseline/wrapper calls
// remain in order with no early return on allocation failure.
void testT28FinalizeContinuationOnAllocationFailure()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
    {
        checkIdle(false, "T28 harness started");
        return;
    }
    AudioEngine& e = h.engine();
    const char* root = std::getenv("CONVOPEQ_SOURCE_ROOT");
    checkIdle(root != nullptr && *root != '\0', "T28 CONVOPEQ_SOURCE_ROOT is set");

    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    DeferredPublicationTestAccess::setNextIdlePublishBaselineIdForTest(e, 0);
    DeferredPublicationTestAccess::setIdlePublishBaselineFrozenForTest(e, false);
    DeferredPublicationTestAccess::setIdlePublishBaselinesForTest(
        e, AudioEngine::IdlePublishAttemptBaseline { true, 999 },
        AudioEngine::IdlePublishWakeBaseline {});
    const auto attemptCompletedBefore = e.idlePublishAttemptCompletedCountForTest();
    const auto onCompletionBefore = e.dspCrossfadeTelemetry().idlePublishOnCompletion;

    DeferredPublicationTestAccess::noteIdlePublishCompletionBaselineForTest(
        e, 88, 0x555ULL, 0x666ULL);
    const auto attempt = DeferredPublicationTestAccess::idlePublishAttemptBaselineForTest(e);
    const auto wake = DeferredPublicationTestAccess::idlePublishWakeBaselineForTest(e);
    checkIdle(DeferredPublicationTestAccess::idlePublishBaselineFrozenForTest(e)
                  && DeferredPublicationTestAccess::nextIdlePublishBaselineIdForTest(e) == 0,
              "T28 allocation failure latches frozen without consuming id");
    checkIdle(attempt.active && attempt.baselineId == 999,
              "T28 attempt baseline remains FrozenRetained");
    checkIdle(wake.active && wake.attachedBaselineId == 0 && wake.fadingRuntimeUuid == 0x555ULL
                  && wake.fadingDspAddress == 0x666ULL && wake.fadingWorldSequence == 88,
              "T28 wake baseline updated with new fading info and attached 0");
    const auto rejected = DeferredPublicationTestAccess::reserveIdlePublishAttemptForTest(
        e, AudioEngine::IdlePublishAttemptKey {
               AudioEngine::IdlePublishAttemptKeyKind::ActiveBaseline, 1000 });
    checkIdle(!rejected.reserved()
                  && rejected.result.outcome == Outcome::RejectedBaselineIdentityExhausted,
              "T28 new attempt rejected after freeze");
    checkIdle(e.idlePublishAttemptCompletedCountForTest() == attemptCompletedBefore
                  && e.dspCrossfadeTelemetry().idlePublishOnCompletion == onCompletionBefore,
              "T28 allocation failure does not add completion telemetry");

    if (root != nullptr && *root != '\0')
    {
        std::ifstream file(std::string(root) + "/src/audioengine/AudioEngine.Timer.cpp",
                           std::ios::binary);
        std::ostringstream ss;
        ss << file.rdbuf();
        const std::string timer = ss.str();
        const auto fnPos = timer.find("void AudioEngine::finalizeDspCrossfadeCompletionNonRt(");
        const auto fnEnd = timer.find("void AudioEngine::retryPendingDspCompletionRegisterNonRt(", fnPos);
        const std::string body = fnPos == std::string::npos || fnEnd == std::string::npos
            ? std::string {} : timer.substr(fnPos, fnEnd - fnPos);
        const auto capturePos = body.find("const auto fadingUuid = view.fadingRuntimeUuid;");
        const auto completePos = body.find("crossfadeRuntime_.complete();");
        const auto completedCounterPos = body.find("convo::fetchAddAtomic(dspCrossfadeCompletedCount_");
        const auto registerPos = body.find("pendingDspRetires_.tryRegister(fadingDsp, fadingHandle");
        const auto retireLatchPos = body.find("pendingDspCompletionRetire_.active = true;");
        const auto baselinePos = body.find("noteIdlePublishCompletionBaseline(view.publicationSequenceId, fadingUuid, fadingAddress);");
        const auto wrapperPos = body.find("publishIdleWorldForDeferredNonRt(view);");
        checkIdle(! body.empty() && capturePos != std::string::npos
                      && completePos != std::string::npos
                      && completedCounterPos != std::string::npos
                      && registerPos != std::string::npos
                      && retireLatchPos != std::string::npos
                      && baselinePos != std::string::npos
                      && wrapperPos != std::string::npos
                      && capturePos < completePos && completePos < completedCounterPos
                      && completedCounterPos < registerPos && registerPos < retireLatchPos
                      && retireLatchPos < baselinePos && baselinePos < wrapperPos,
                  "T28 finalize continues capture/complete/counter/retire/latch/baseline/wrapper order");
    }
    h.stop();
}

// ---------------------------------------------------------------------------
// PR2-T10 / PR2-T68: baselineId UINT64_MAX boundary + full sequence
// ---------------------------------------------------------------------------
void testBaselineExhaustionSequence()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T10 harness started");
    if (g_idleFailures != 0 && g_idleChecks == 0)
        return;
    AudioEngine& e = h.engine();
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    DeferredPublicationTestAccess::setNextIdlePublishBaselineIdForTest(
        e, std::numeric_limits<std::uint64_t>::max());
    DeferredPublicationTestAccess::setIdlePublishBaselineFrozenForTest(e, false);
    DeferredPublicationTestAccess::setIdlePublishBaselinesForTest(
        e, AudioEngine::IdlePublishAttemptBaseline {},
        AudioEngine::IdlePublishWakeBaseline {});

    DeferredPublicationTestAccess::noteIdlePublishCompletionBaselineForTest(
        e, 77, 0x111ULL, 0x222ULL);
    const auto attempt1 = DeferredPublicationTestAccess::idlePublishAttemptBaselineForTest(e);
    const auto wake1 = DeferredPublicationTestAccess::idlePublishWakeBaselineForTest(e);
    checkIdle(DeferredPublicationTestAccess::nextIdlePublishBaselineIdForTest(e) == 0,
              "T10 UINT64_MAX allocation sets next to 0");
    checkIdle(!DeferredPublicationTestAccess::idlePublishBaselineFrozenForTest(e),
              "T10 frozen latch remains false after UINT64_MAX allocation");
    checkIdle(attempt1.active && attempt1.baselineId == std::numeric_limits<std::uint64_t>::max(),
              "T10 attempt baseline assigned UINT64_MAX");
    checkIdle(wake1.active && wake1.attachedBaselineId == std::numeric_limits<std::uint64_t>::max()
                  && wake1.fadingWorldSequence == 77 && wake1.fadingRuntimeUuid == 0x111ULL
                  && wake1.fadingDspAddress == 0x222ULL,
              "T10 wake baseline attached UINT64_MAX");

    const AudioEngine::IdlePublishAttemptKey maxKey {
        AudioEngine::IdlePublishAttemptKeyKind::ActiveBaseline,
        std::numeric_limits<std::uint64_t>::max() };
    const auto reserve = DeferredPublicationTestAccess::reserveIdlePublishAttemptForTest(e, maxKey);
    checkIdle(reserve.reserved(), "T10 first reservation on UINT64_MAX baseline succeeds");
    checkIdle(!DeferredPublicationTestAccess::idlePublishBaselineFrozenForTest(e),
              "T10 first reservation does not freeze latch");
    checkIdle(DeferredPublicationTestAccess::bindIdlePublishAttemptForTest(
                  e, reserve.reservation, 500) == AudioEngine::IdlePublishAttemptTable::BindOutcome::Bound,
              "T10 first reservation binds Pending(500)");
    const auto dup = DeferredPublicationTestAccess::reserveIdlePublishAttemptForTest(e, maxKey);
    checkIdle(!dup.reserved() && dup.result.outcome == Outcome::AlreadyPendingBaseline
                  && dup.result.sequenceId == 500,
              "T10 duplicate on UINT64_MAX baseline returns existing seq");

    // Next allocation request fails and latches frozen.
    DeferredPublicationTestAccess::noteIdlePublishCompletionBaselineForTest(
        e, 78, 0x333ULL, 0x444ULL);
    const auto attempt2 = DeferredPublicationTestAccess::idlePublishAttemptBaselineForTest(e);
    const auto wake2 = DeferredPublicationTestAccess::idlePublishWakeBaselineForTest(e);
    checkIdle(DeferredPublicationTestAccess::idlePublishBaselineFrozenForTest(e),
              "T68 next allocation failure latches frozen");
    checkIdle(DeferredPublicationTestAccess::nextIdlePublishBaselineIdForTest(e) == 0,
              "T68 no wrap to non-zero id");
    checkIdle(attempt2.active && attempt2.baselineId == std::numeric_limits<std::uint64_t>::max(),
              "T68 frozen retains previous attempt baseline");
    checkIdle(wake2.active && wake2.attachedBaselineId == 0
                  && wake2.fadingRuntimeUuid == 0x333ULL
                  && wake2.fadingWorldSequence == 78,
              "T68 wake baseline updated with attached 0");

    const auto newActive = DeferredPublicationTestAccess::reserveIdlePublishAttemptForTest(
        e, AudioEngine::IdlePublishAttemptKey {
               AudioEngine::IdlePublishAttemptKeyKind::ActiveBaseline, 5 });
    checkIdle(!newActive.reserved()
                  && newActive.result.outcome == Outcome::RejectedBaselineIdentityExhausted
                  && newActive.result.sequenceId == 0,
              "T68 frozen rejects new ActiveBaseline reservation");
    const auto newInactive = DeferredPublicationTestAccess::reserveIdlePublishAttemptForTest(
        e, AudioEngine::IdlePublishAttemptKey {
               AudioEngine::IdlePublishAttemptKeyKind::InactiveWorld, 9 });
    checkIdle(!newInactive.reserved()
                  && newInactive.result.outcome == Outcome::RejectedBaselineIdentityExhausted,
              "T68 frozen rejects new InactiveWorld reservation");
    const auto dupFrozen = DeferredPublicationTestAccess::reserveIdlePublishAttemptForTest(e, maxKey);
    checkIdle(!dupFrozen.reserved()
                  && dupFrozen.result.outcome == Outcome::AlreadyPendingBaseline
                  && dupFrozen.result.sequenceId == 500,
              "T68 duplicate is returned before frozen rejection");

    const auto completedBefore = e.idlePublishAttemptCompletedCountForTest();
    DeferredPublicationTestAccess::noteIdlePublishAttemptCompletedForTest(e, 500);
    checkIdle(e.idlePublishAttemptCompletedCountForTest() == completedBefore + 1,
              "T68 existing Pending completes after freeze");
    checkIdle(DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0,
              "T68 Pending removed after freeze completion");
    const auto afterComplete = DeferredPublicationTestAccess::reserveIdlePublishAttemptForTest(e, maxKey);
    checkIdle(!afterComplete.reserved()
                  && afterComplete.result.outcome == Outcome::RejectedBaselineIdentityExhausted,
              "T68 new reservation still rejected after Pending completion");

    h.stop();
}

// PR2-T20: normal path1 idle publish -> Pending -> Receipt -> Timer drain.
void testT20NormalPath1Publish()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
    {
        checkIdle(false, "T20 harness started");
        return;
    }
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    setActiveBaselineForTest(e, 20);
    const auto pinsBefore = e.pendingPublishPinCountersForTest();
    const auto attemptBefore = e.idlePublishAttemptCompletedCountForTest();
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    ScopedReceiptGate gate;
#endif
    const auto result = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    const bool gateTimedOut = gate.timedOut();
    gate.releaseAndClear();
    checkIdle(!gateTimedOut, "T20 receipt gate did not time out");
#endif
    checkIdle(result.outcome == Outcome::EnqueuedNew && result.sequenceId != 0,
              "T20 path1 helper returns EnqueuedNew with seq");
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    // T26: Receipt 未完了で helper が戻った場合は Pending/Pin を保持し、次回 Timer tick に委ねる。
    const auto snapPending = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapPending.pendingCount == 1
                  && snapPending.entries[0].publishSequence == result.sequenceId,
              "T20 Attempt Pending holds enqueued sequence");
    checkIdle(e.pendingPublishPinCountForTest() == 1
                  && e.pendingPublishPinCountersForTest().inserted == pinsBefore.inserted + 1,
              "T20 Pin owned by Registry");
#else
    // hooks OFF では受信完了と helper 復帰の順序が実行時に決まるため、直後の中間状態は
    // 一意に固定せず、下の最終状態（Pending 0 / Pin 0 / 完了通知 1 回）を検証する。
#endif
    checkIdle(waitMs(15000, [&] {
                  return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, result.sequenceId);
              }),
              "T20 Receipt completed");
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    checkIdle(DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).pendingCount == 0
                  && e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsBefore.releasedByReceipt + 1
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore + 1,
              "T20 Timer drain removes Pending, releases Pin, increments attemptCompleted");
    h.stop();
}

// PR2-T31: normal publish/rebuild/prepare/reprepare non-interference with Pending attempt.
void testT31NormalPublishPrepareNonInterference()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
    {
        checkIdle(false, "T31 harness started");
        return;
    }
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    DeferredPublicationTestAccess::setIdlePublishBaselineFrozenForTest(e, false);
    DeferredPublicationTestAccess::setIdlePublishBaselinesForTest(
        e, AudioEngine::IdlePublishAttemptBaseline {}, AudioEngine::IdlePublishWakeBaseline {});
    const auto view = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    const std::uint64_t worldSeq = static_cast<std::uint64_t>(view.publicationSequenceId);
    const Seq fixedSeq = 4242;
    const AudioEngine::IdlePublishAttemptKey fixedKey {
        AudioEngine::IdlePublishAttemptKeyKind::InactiveWorld, worldSeq };
    checkIdle(DeferredPublicationTestAccess::injectPendingIdlePublishAttemptForTest(
                  e, fixedKey, fixedSeq),
              "T31 fixed Pending(InactiveWorld(W), S_fixed) injected");
    const auto pinsBefore = e.pendingPublishPinCountersForTest();
    const auto onCompletionBefore = e.dspCrossfadeTelemetry().idlePublishOnCompletion;
    checkIdle(e.pendingPublishPinCountForTest() == 0,
              "T31 fixed Pending injection creates no real Pin");
    const auto helper = DeferredPublicationTestAccess::runTimerIdleHelperWithViewForTest(e, view);
    checkIdle(helper.outcome == Outcome::AlreadyPendingInactiveWorld
                  && helper.sequenceId == fixedSeq,
              "T31 same view helper returns AlreadyPendingInactiveWorld(S_fixed)");
    checkIdle(e.dspCrossfadeTelemetry().idlePublishOnCompletion == onCompletionBefore
                  && e.pendingPublishPinCountForTest() == 0,
              "T31 duplicate helper adds no Pin/onCompletion");
    const auto snapAfterDup = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapAfterDup.pendingCount == 1
                  && snapAfterDup.entries[0].key == fixedKey
                  && snapAfterDup.entries[0].publishSequence == fixedSeq,
              "T31 Pending unchanged after helper duplicate");

    // Normal structural publish via Producer Lease/RuntimeBuilder/commit facade.
    auto lease = e.acquirePublishProducerLease();
    checkIdle(lease.active(), "T31 normal producer Lease acquired");
    convo::RuntimeBuilder builder(e);
    auto world = builder.buildRuntimePublishWorld(
        lease, nullptr, nullptr, convo::TransitionPolicy::SmoothOnly, 0.0, false);
    checkIdle(static_cast<bool>(world), "T31 normal structural World built");
    if (world)
    {
        const auto commit = e.commitRuntimePublication(
            std::move(lease), std::move(world),
            AudioEngine::RegistrationContext::none(), convo::isr::DSPHandle::null());
        checkIdle(commit.stage == convo::PublishStageResult::Success
                      && commit.ownership == AudioEngine::OwnershipDisposition::Transferred
                      && commit.commitConfirmed,
                  "T31 normal publish succeeded");
    }
    const auto snapAfterPublish = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapAfterPublish.pendingCount == 1
                  && snapAfterPublish.entries[0].publishSequence == fixedSeq
                  && e.pendingPublishPinCountForTest() == 0
                  && e.dspCrossfadeTelemetry().idlePublishOnCompletion == onCompletionBefore,
              "T31 normal publish does not alter idle Pending/Pin/counter");

    // prepareToPlay / reprepareUiConvolverForProcessingGeometry under Pending.
    h.stopAudioOnly();
    e.prepareToPlay(512, 48000.0);
    e.reprepareUiConvolverForProcessingGeometry(48000.0, 512);
    const auto snapAfterPrepare = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapAfterPrepare.pendingCount == 1
                  && snapAfterPrepare.entries[0].publishSequence == fixedSeq
                  && e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().inserted == pinsBefore.inserted,
              "T31 prepare/reprepare do not alter idle Pending/Pin");

    const auto attemptBefore = e.idlePublishAttemptCompletedCountForTest();
    DeferredPublicationTestAccess::noteIdlePublishAttemptCompletedForTest(e, fixedSeq);
    checkIdle(DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore + 1,
              "T31 completeOnReceipt(S_fixed) frees Pending and increments attemptCompleted");
    h.stop();
}

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS)
struct HookGateCtx {
    AudioEngine* engine = nullptr;
    std::thread::id expectedThread {};
    std::atomic<bool> armed { false };
    std::atomic<int> callCount { 0 };
    std::atomic<int> guardResult { -1 };
    std::atomic<bool> sawReserved { false };
    std::atomic<std::size_t> pinCountDuring { 99 };
    std::mutex m;
    std::condition_variable cv;
    bool receiptReady = false;
};
#endif

// ---------------------------------------------------------------------------
// PR2-T71 drain gate test seam helpers
// ---------------------------------------------------------------------------
struct DrainSeamState {
    std::mutex m;
    std::condition_variable cv;
    bool entered = false;
    bool release = false;
    bool timedOut = false;
    bool done = false;
    std::function<void()> insideHook;
    std::function<void()> afterWait;
};

void drainTestSeamHook(void* raw)
{
    auto* s = static_cast<DrainSeamState*>(raw);
    if (s == nullptr)
        return;
    // Run the observation callback before publishing entered=true, so that
    // waitDrainEntered() returning guarantees insideHook's observations are
    // visible (deterministic T71-3/T71-6 barrier; no scheduling race).
    if (s->insideHook)
        s->insideHook();
    {
        std::lock_guard<std::mutex> lk(s->m);
        s->entered = true;
    }
    s->cv.notify_all();
    {
        std::unique_lock<std::mutex> lk(s->m);
        if (!s->cv.wait_for(lk, std::chrono::seconds(15), [&] { return s->release; }))
            s->timedOut = true;
        s->done = true;
    }
    s->cv.notify_all();
    if (s->afterWait)
        s->afterWait();
}

bool waitDrainEntered(DrainSeamState& s, int timeoutMs)
{
    std::unique_lock<std::mutex> lk(s.m);
    return s.cv.wait_for(lk, std::chrono::milliseconds(timeoutMs), [&] { return s.entered; });
}

void releaseDrain(DrainSeamState& s)
{
    {
        std::lock_guard<std::mutex> lk(s.m);
        s.release = true;
    }
    s.cv.notify_all();
}

struct BeforeReserveCtx {
    std::mutex m;
    std::condition_variable cv;
    bool reached = false;
};

void beforeReserveHook(void* raw)
{
    auto* c = static_cast<BeforeReserveCtx*>(raw);
    if (c == nullptr)
        return;
    {
        std::lock_guard<std::mutex> lk(c->m);
        c->reached = true;
    }
    c->cv.notify_all();
}

bool waitBeforeReserve(BeforeReserveCtx& c, int timeoutMs)
{
    std::unique_lock<std::mutex> lk(c.m);
    return c.cv.wait_for(lk, std::chrono::milliseconds(timeoutMs), [&] { return c.reached; });
}

// T71-1: H helper reservation is blocked while D holds Gate; no Reserved before unlock.
void testT71_1ReservationBlockedDuringDrain()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T71-1 harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    setActiveBaselineForTest(e, 101);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    const auto pinsBefore = e.pendingPublishPinCountForTest();

    DrainSeamState dState;
    convo::IdlePublishDrainTestSeam::set(&drainTestSeamHook, &dState);
    std::atomic<std::size_t> dResult { 999 };
    std::thread dThread([&] {
        convo::publishAtomic(dResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e), std::memory_order_release);
    });
    checkIdle(waitDrainEntered(dState, 10000), "T71-1 D entered drain seam hook");
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                  == dThread.get_id(),
              "T71-1 owner is registered to D inside hook");

    BeforeReserveCtx hState;
    convo::IdlePublishAttemptTestSeam::setBeforeReserveHook(&beforeReserveHook, &hState);
    ScopedReceiptGate receiptGate;
    Result hResult {};
    std::atomic<bool> hDone { false };
    std::thread hThread([&] {
        hResult = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
        convo::publishAtomic(hDone, true, std::memory_order_release);
    });
    checkIdle(waitBeforeReserve(hState, 10000), "T71-1 H reached helper before-reserve gate");
    checkIdle(!convo::consumeAtomic(hDone, std::memory_order_acquire),
              "T71-1 H did not reserve while D held Gate");
    const auto snapPaused = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapPaused.reservedCount == 0 && snapPaused.pendingCount == 0,
              "T71-1 table Reserved stays 0 while D paused");
    checkIdle(e.pendingPublishPinCountForTest() == pinsBefore,
              "T71-1 Pin count unchanged while D paused");

    releaseDrain(dState);
    dThread.join();
    checkIdle(!dState.timedOut, "T71-1 D seam did not time out");
    checkIdle(convo::consumeAtomic(dResult, std::memory_order_acquire) == 0, "T71-1 D drain returns 0 (no pins)");
    checkIdle(convo::consumeAtomic(hDone, std::memory_order_acquire) || waitMs(15000, [&] {
                  return convo::consumeAtomic(hDone, std::memory_order_acquire);
              }),
              "T71-1 H reservation completes after D unlock");
    hThread.join();
    checkIdle(hResult.outcome == Outcome::EnqueuedNew && hResult.sequenceId > 0,
              "T71-1 H outcome is EnqueuedNew with seq > 0");
    const auto snapFinal = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapFinal.pendingCount == 1 && snapFinal.reservedCount == 0
                  && snapFinal.entries[0].publishSequence == hResult.sequenceId,
              "T71-1 final table Pending(seqH)");
    checkIdle(e.pendingPublishPinCountForTest() == pinsBefore + 1,
              "T71-1 only H's Pin exists");

    receiptGate.releaseAndClear();
    convo::IdlePublishDrainTestSeam::clear();
    convo::IdlePublishAttemptTestSeam::clearBeforeReserveHook();
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    h.stop();
}

// T71-2: Drain holds Gate across Reserved check -> Pin drain; H reservation blocked.
void testT71_2DrainDoesNotCreateReservedAndBlockedHelper()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T71-2 harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    const auto countersBefore = e.pendingPublishPinCountersForTest();
    Seq oldPinSeq = 0;
    const bool pinReady = createCompletedPin(e, 102, oldPinSeq);
    checkIdle(pinReady, "T71-2 completed Pin prepared");
    checkIdle(e.pendingPublishPinCountForTest() == 1, "T71-2 one completed Pin pending");
    checkIdle(DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).pendingCount == 1,
              "T71-2 old Attempt Pending");
    setActiveBaselineForTest(e, 103);

    DrainSeamState dState;
    convo::IdlePublishDrainTestSeam::set(&drainTestSeamHook, &dState);
    std::atomic<std::size_t> dResult { 999 };
    std::thread dThread([&] {
        convo::publishAtomic(dResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e), std::memory_order_release);
    });
    checkIdle(waitDrainEntered(dState, 10000), "T71-2 D entered drain seam hook");
    checkIdle(e.pendingPublishPinCountForTest() == 1
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == countersBefore.releasedByReceipt,
              "T71-2 completed Pin is not released while D paused");
    checkIdle(DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).pendingCount == 1,
              "T71-2 Pending remains while D paused");

    BeforeReserveCtx hState;
    convo::IdlePublishAttemptTestSeam::setBeforeReserveHook(&beforeReserveHook, &hState);
    ScopedReceiptGate receiptGate;
    Result hResult {};
    std::atomic<bool> hDone { false };
    std::thread hThread([&] {
        hResult = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
        convo::publishAtomic(hDone, true, std::memory_order_release);
    });
    checkIdle(waitBeforeReserve(hState, 10000), "T71-2 H reached before-reserve gate");
    const auto snapPaused = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapPaused.reservedCount == 0,
              "T71-2 no Reserved is created while D holds Gate");
    checkIdle(!convo::consumeAtomic(hDone, std::memory_order_acquire),
              "T71-2 H cannot complete reservation while D holds Gate");

    releaseDrain(dState);
    dThread.join();
    checkIdle(!dState.timedOut, "T71-2 D seam did not time out");
    checkIdle(convo::consumeAtomic(dResult, std::memory_order_acquire) == 1,
              "T71-2 D releases exactly one completed Pin");
    checkIdle(waitMs(15000, [&] { return convo::consumeAtomic(hDone, std::memory_order_acquire); }),
              "T71-2 H completes after D unlock");
    hThread.join();
    checkIdle(hResult.outcome == Outcome::EnqueuedNew && hResult.sequenceId != 0,
              "T71-2 H outcome EnqueuedNew with seqH");

    const auto snapFinal = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapFinal.pendingCount == 1 && snapFinal.entries[0].publishSequence == hResult.sequenceId,
              "T71-2 final Pending is H's seq (old Pending completed)");
    const auto countersAfter = e.pendingPublishPinCountersForTest();
    checkIdle(e.pendingPublishPinCountForTest() == 1,
              "T71-2 final Pin count is 1 (H's Pin only)");
    checkIdle(countersAfter.releasedByReceipt == countersBefore.releasedByReceipt + 1
                  && countersAfter.inserted == countersBefore.inserted + 2,
              "T71-2 old Pin released once, H Pin inserted");

    receiptGate.releaseAndClear();
    convo::IdlePublishDrainTestSeam::clear();
    convo::IdlePublishAttemptTestSeam::clearBeforeReserveHook();
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    h.stop();
}

// T71-3: same Engine same thread drain reentry returns 0 without touching Gate.
void testT71_3SameEngineSameThreadReentry()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T71-3 harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    setActiveBaselineForTest(e, 104);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);

    DrainSeamState dState;
    std::atomic<std::size_t> innerResult { 999 };
    std::atomic<std::thread::id> ownerInside {};
    std::atomic<std::thread::id> ownerAfterInner {};
    dState.insideHook = [&] {
        convo::publishAtomic(ownerInside, DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e));
        convo::publishAtomic(innerResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e), std::memory_order_release);
        convo::publishAtomic(ownerAfterInner, DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e));
    };
    convo::IdlePublishDrainTestSeam::set(&drainTestSeamHook, &dState);
    std::atomic<std::size_t> outerResult { 999 };
    std::thread dThread([&] {
        convo::publishAtomic(outerResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e), std::memory_order_release);
    });
    const auto dTid = dThread.get_id();
    checkIdle(waitDrainEntered(dState, 10000), "T71-3 outer drain entered hook");
    releaseDrain(dState);
    dThread.join();
    checkIdle(!dState.timedOut, "T71-3 seam did not time out");
    checkIdle(convo::consumeAtomic(innerResult, std::memory_order_acquire) == 0,
              "T71-3 inner same-engine same-thread reentry returns 0");
    checkIdle(convo::consumeAtomic(ownerInside, std::memory_order_acquire) == dTid
                  && convo::consumeAtomic(ownerAfterInner, std::memory_order_acquire) == dTid,
              "T71-3 owner stays D during outer drain and inner reentry");
    checkIdle(convo::consumeAtomic(outerResult, std::memory_order_acquire) == 0, "T71-3 outer drain returns 0");
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                  == std::thread::id {},
              "T71-3 owner cleared after outer drain");
    checkIdle(DeferredPublicationTestAccess::tryLockIdlePublishDrainGateForTest(e),
              "T71-3 Gate is free after outer drain");
    convo::IdlePublishDrainTestSeam::clear();
    h.stop();
}

// T71-4: Engine A -> Engine B -> Engine A nested reentry.
struct NestedT71Ctx
{
    AudioEngine* a = nullptr;
    AudioEngine* b = nullptr;
    std::atomic<int> stage { 0 };
    std::atomic<std::size_t> innerAResult { 999 };
    std::atomic<std::size_t> bResult { 999 };
    std::atomic<std::thread::id> ownerAInB {};
};

void nestedT71SeamHook(void* raw)
{
    auto* c = static_cast<NestedT71Ctx*>(raw);
    if (c == nullptr)
        return;
    const int stage = convo::consumeAtomic(c->stage, std::memory_order_acquire);
    if (stage == 0)
    {
        // A outer drain is stopped inside its seam hook. Execute B drain on the same
        // thread; B's hook performs the inner A reentry while A is still ownerA.
        convo::publishAtomic(c->stage, 1, std::memory_order_release);
        convo::publishAtomic(c->bResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(*c->b), std::memory_order_release);
        return;
    }
    if (stage == 1)
    {
        // B drain is now stopped in its seam hook; reenter A.
        convo::publishAtomic(c->stage, 2, std::memory_order_release);
        convo::publishAtomic(c->ownerAInB, DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(*c->a), std::memory_order_release);
        convo::publishAtomic(c->innerAResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(*c->a), std::memory_order_release);
        return;
    }
}

void testT71_4EngineANestedAB()
{
    AudioEngineHarness hA;
    AudioEngineHarness hB;
    checkIdle(hA.start(48000.0, 512), "T71-4 A harness started");
    checkIdle(hB.start(48000.0, 512), "T71-4 B harness started");
    AudioEngine& a = hA.engine();
    AudioEngine& b = hB.engine();
    stabilizeEngine(a);
    stabilizeEngine(b);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(a);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(b);

    Seq seqA = 0;
    Seq seqB = 0;
    checkIdle(createCompletedPin(a, 110, seqA), "T71-4 A completed Pin prepared");
    checkIdle(createCompletedPin(b, 210, seqB), "T71-4 B completed Pin prepared");
    const auto pinsA0 = a.pendingPublishPinCountersForTest();
    const auto pinsB0 = b.pendingPublishPinCountersForTest();

    NestedT71Ctx ctx;
    ctx.a = &a;
    ctx.b = &b;
    convo::IdlePublishDrainTestSeam::set(&nestedT71SeamHook, &ctx);
    std::atomic<std::size_t> aResult { 999 };
    std::thread aThread([&] {
        convo::publishAtomic(aResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(a), std::memory_order_release);
    });
    const auto aTid = aThread.get_id();
    aThread.join();
    convo::IdlePublishDrainTestSeam::clear();

    checkIdle(convo::consumeAtomic(aResult, std::memory_order_acquire) == 1,
              "T71-4 outer A drain releases its Pin");
    checkIdle(convo::consumeAtomic(ctx.bResult, std::memory_order_acquire) == 1,
              "T71-4 nested B drain releases its Pin");
    checkIdle(convo::consumeAtomic(ctx.innerAResult, std::memory_order_acquire) == 0,
              "T71-4 inner A reentry returns 0");
    checkIdle(convo::consumeAtomic(ctx.ownerAInB, std::memory_order_acquire) == aTid,
              "T71-4 A owner remains D while B executes");
    checkIdle(a.pendingPublishPinCountForTest() == 0
                  && b.pendingPublishPinCountForTest() == 0,
              "T71-4 both Engines release their Pins exactly once");
    checkIdle(a.pendingPublishPinCountersForTest().releasedByReceipt
                  == pinsA0.releasedByReceipt + 1
                  && b.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsB0.releasedByReceipt + 1,
              "T71-4 releasedByReceipt +1 on both Engines");
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(a)
                      == std::thread::id {}
                  && DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(b)
                         == std::thread::id {},
              "T71-4 both owners empty after nested drains");
    checkIdle(DeferredPublicationTestAccess::tryLockIdlePublishDrainGateForTest(a)
                  && DeferredPublicationTestAccess::tryLockIdlePublishDrainGateForTest(b),
              "T71-4 both Gates free after nested drains");
    hA.stop();
    hB.stop();
}

// T71-5: different thread try_lock failure returns 0 while D holds Gate.
void testT71_5OtherThreadTryLockFailure()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T71-5 harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    Seq seq = 0;
    checkIdle(createCompletedPin(e, 120, seq), "T71-5 completed Pin prepared");
    const auto countersBefore = e.pendingPublishPinCountersForTest();

    DrainSeamState dState;
    convo::IdlePublishDrainTestSeam::set(&drainTestSeamHook, &dState);
    std::atomic<std::size_t> dResult { 999 };
    std::thread dThread([&] {
        convo::publishAtomic(dResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e), std::memory_order_release);
    });
    checkIdle(waitDrainEntered(dState, 10000), "T71-5 D entered hook");
    const auto dId = dThread.get_id();
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e) == dId,
              "T71-5 owner is D");

    std::atomic<std::size_t> eResult { 999 };
    std::atomic<bool> eDone { false };
    std::thread eThread([&] {
        convo::publishAtomic(eResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e), std::memory_order_release);
        convo::publishAtomic(eDone, true, std::memory_order_release);
    });
    checkIdle(waitMs(5000, [&] { return convo::consumeAtomic(eDone, std::memory_order_acquire); }),
              "T71-5 E returns without waiting while D holds Gate");
    eThread.join();
    checkIdle(convo::consumeAtomic(eResult, std::memory_order_acquire) == 0, "T71-5 E drain returns 0");
    checkIdle(e.pendingPublishPinCountForTest() == 1
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == countersBefore.releasedByReceipt,
              "T71-5 E releases no Pin");
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e) == dId,
              "T71-5 owner remains D after E failure");

    releaseDrain(dState);
    dThread.join();
    checkIdle(!dState.timedOut && convo::consumeAtomic(dResult, std::memory_order_acquire) == 1,
              "T71-5 D releases its completed Pin after resume");
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                  == std::thread::id {},
              "T71-5 owner cleared after D completion");
    convo::IdlePublishDrainTestSeam::clear();
    h.stop();
}

// T71-6: owner registered/unregistered; direct Gate holder has owner empty.
void testT71_6OwnerRegistrationAndDirectGateHolder()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T71-6 harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    Seq seq = 0;
    checkIdle(createCompletedPin(e, 130, seq), "T71-6 completed Pin prepared");
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                  == std::thread::id {},
              "T71-6 (6-a) owner empty before drain");

    std::atomic<std::thread::id> observedOwner {};
    DrainSeamState dState;
    dState.insideHook = [&] {
        convo::publishAtomic(observedOwner, DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e));
    };
    convo::IdlePublishDrainTestSeam::set(&drainTestSeamHook, &dState);
    std::atomic<std::size_t> dResult { 999 };
    std::thread dThread([&] {
        convo::publishAtomic(dResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e), std::memory_order_release);
    });
    checkIdle(waitDrainEntered(dState, 10000), "T71-6 (6-a) D entered hook");
    const auto dId = dThread.get_id();
    checkIdle(convo::consumeAtomic(observedOwner, std::memory_order_acquire) == dId,
              "T71-6 (6-a) owner == D thread id inside drain");
    releaseDrain(dState);
    dThread.join();
    checkIdle(convo::consumeAtomic(dResult, std::memory_order_acquire) == 1,
              "T71-6 (6-a) D drain released Pin");
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                  == std::thread::id {},
              "T71-6 (6-a) owner empty after drain");
    convo::IdlePublishDrainTestSeam::clear();

    // (6-b) direct Gate holder H (main test thread) is not a drain: O stays empty.
    Seq seq2 = 0;
    checkIdle(createCompletedPin(e, 131, seq2), "T71-6 (6-b) completed Pin prepared");
    DeferredPublicationTestAccess::lockIdlePublishDrainGateForTest(e);
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                  == std::thread::id {},
              "T71-6 (6-b) owner stays empty while H directly holds Gate");
    std::atomic<std::size_t> d2Result { 999 };
    std::thread d2([&] {
        convo::publishAtomic(d2Result, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e), std::memory_order_release);
    });
    d2.join();
    checkIdle(convo::consumeAtomic(d2Result, std::memory_order_acquire) == 0,
              "T71-6 (6-b) D drain returns 0 when Gate held directly");
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                  == std::thread::id {},
              "T71-6 (6-b) failed D does not register owner");
    checkIdle(e.pendingPublishPinCountForTest() == 1,
              "T71-6 (6-b) Pin remains while H holds Gate");
    DeferredPublicationTestAccess::unlockIdlePublishDrainGateForTest(e);
    const auto nextDrain = DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e);
    checkIdle(nextDrain == 1 && DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                                    == std::thread::id {},
              "T71-6 (6-b) drain succeeds after direct Gate unlock");
    h.stop();
}

// T71-7: early return restoration (Reserved / Gate failure / zero pins).
void testT71_7EarlyReturnRestoration()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T71-7 harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    setActiveBaselineForTest(e, 140);

    // (a) Reserved exists -> early return 0, no Pin drain.
    const auto reserved = DeferredPublicationTestAccess::reserveIdlePublishAttemptForTest(
        e, AudioEngine::IdlePublishAttemptKey {
               AudioEngine::IdlePublishAttemptKeyKind::ActiveBaseline, 140 });
    checkIdle(reserved.reserved(), "T71-7 (a) Reserved prepared");
    const auto drainWithReserved =
        DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e);
    checkIdle(drainWithReserved == 0, "T71-7 (a) Reserved early return 0");
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                  == std::thread::id {},
              "T71-7 (a) owner empty after Reserved early return");
    checkIdle(DeferredPublicationTestAccess::tryLockIdlePublishDrainGateForTest(e),
              "T71-7 (a) Gate is free after Reserved early return");
    checkIdle(DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).reservedCount == 1,
              "T71-7 (a) Reserved intact");
    DeferredPublicationTestAccess::cancelReservedIdlePublishAttemptsForTest(e);

    // (b) H directly holds Gate (owner empty); another thread E try_lock fails.
    const auto snapBeforeB = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    DeferredPublicationTestAccess::lockIdlePublishDrainGateForTest(e);
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                  == std::thread::id {},
              "T71-7 (b) owner stays empty while H holds Gate directly");
    std::atomic<std::size_t> eFailResult { 999 };
    std::thread eFailThread([&] {
        convo::publishAtomic(eFailResult,
                             DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e),
                             std::memory_order_release);
    });
    eFailThread.join();
    checkIdle(convo::consumeAtomic(eFailResult, std::memory_order_acquire) == 0,
              "T71-7 (b) E drain returns 0 on try_lock failure");
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                  == std::thread::id {},
              "T71-7 (b) failed drain leaves owner empty");
    const auto snapAfterB = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapAfterB.occupiedCount == snapBeforeB.occupiedCount
                  && e.pendingPublishPinCountForTest() == 0,
              "T71-7 (b) table/Pin state unchanged after failure");
    DeferredPublicationTestAccess::unlockIdlePublishDrainGateForTest(e);
    checkIdle(DeferredPublicationTestAccess::tryLockIdlePublishDrainGateForTest(e),
              "T71-7 (b) Gate free after H unlock");

    // (c) zero Pins -> returns 0, owner empty/Gate free, counters unchanged.
    const auto before = e.pendingPublishPinCountersForTest();
    const auto drainZero = DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e);
    checkIdle(drainZero == 0
                  && DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                         == std::thread::id {},
              "T71-7 (c) zero Pin drain restores owner");
    checkIdle(DeferredPublicationTestAccess::tryLockIdlePublishDrainGateForTest(e),
              "T71-7 (c) Gate free after zero Pin drain");
    checkIdle(e.pendingPublishPinCountersForTest().releasedByReceipt
                  == before.releasedByReceipt,
              "T71-7 (c) counters unchanged");
    h.stop();
}

// T71-9: completed Pin 1; H holds Gate; E fails; F after unlock releases 1.
void testT71_9FailureDoesNotBlockNextDrain()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T71-9 harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    Seq seq = 0;
    checkIdle(createCompletedPin(e, 150, seq), "T71-9 completed Pin prepared");
    const auto before = e.pendingPublishPinCountersForTest();

    DeferredPublicationTestAccess::lockIdlePublishDrainGateForTest(e);
    std::atomic<std::size_t> eResult { 999 };
    std::thread eThread([&] {
        convo::publishAtomic(eResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e), std::memory_order_release);
    });
    eThread.join();
    checkIdle(convo::consumeAtomic(eResult, std::memory_order_acquire) == 0, "T71-9 E returns 0 on Gate failure");
    checkIdle(e.pendingPublishPinCountForTest() == 1
                  && DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                         == std::thread::id {},
              "T71-9 E leaves Pin and owner unchanged");
    DeferredPublicationTestAccess::unlockIdlePublishDrainGateForTest(e);

    const auto fResult = DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e);
    checkIdle(fResult == 1, "T71-9 F releases exactly one completed Pin");
    checkIdle(e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == before.releasedByReceipt + 1,
              "T71-9 F releasedByReceipt +1 and Pin 0");
    checkIdle(DeferredPublicationTestAccess::idlePublishDrainOwnerThreadForTest(e)
                  == std::thread::id {},
              "T71-9 F clears owner");
    checkIdle(DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).pendingCount == 0,
              "T71-9 F completes Pending via callback");
    h.stop();
}

// PR2-T66 / T71-8: Reserved-held hook reentry skips drain and prevents Zombie Pending.
struct BeforeBuildHookCtx {
    AudioEngine* engine = nullptr;
    std::thread::id expectedThread {};
    std::atomic<bool> armed { false };
    std::atomic<int> calls { 0 };
    std::atomic<std::size_t> guardResult { 999 };
    std::atomic<bool> reservedSeen { false };
    std::atomic<std::size_t> pinDuring { 0 };
    std::atomic<bool> noteKeptReserved { false };
    std::atomic<bool> noteCreatedPending { false };
};

void beforeBuildReentryHook(void* raw, int path)
{
    auto* c = static_cast<BeforeBuildHookCtx*>(raw);
    if (c == nullptr || !convo::consumeAtomic(c->armed, std::memory_order_acquire) || path != 1
        || std::this_thread::get_id() != c->expectedThread)
        return;
    convo::fetchAddAtomic(c->calls, 1, std::memory_order_acq_rel);
    const auto snapBeforeNote =
        DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(*c->engine);
    convo::publishAtomic(c->reservedSeen, snapBeforeNote.reservedCount == 1, std::memory_order_release);
    convo::publishAtomic(c->pinDuring, c->engine->pendingPublishPinCountForTest(),
                         std::memory_order_release);
    // PR2-T66: direct completion notification while Reserved must be a no-op.
    DeferredPublicationTestAccess::noteIdlePublishAttemptCompletedForTest(*c->engine, 999999);
    const auto snapAfterNote =
        DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(*c->engine);
    convo::publishAtomic(c->noteKeptReserved,
                         snapAfterNote.reservedCount == snapBeforeNote.reservedCount
                             && snapAfterNote.reservedCount == 1,
                         std::memory_order_release);
    convo::publishAtomic(c->noteCreatedPending,
                         snapAfterNote.pendingCount != snapBeforeNote.pendingCount,
                         std::memory_order_release);
    convo::publishAtomic(c->guardResult,
                         DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(*c->engine),
                         std::memory_order_release);
}

void testT66T71_8BeforeBuildHookReentry()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T66-before-build harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    Seq existingSeq = 0;
    checkIdle(createCompletedPin(e, 160, existingSeq), "T66 before-build existing completed Pin");
    const auto countersBefore = e.pendingPublishPinCountersForTest();

    BeforeBuildHookCtx ctx;
    ctx.engine = &e;
    ctx.expectedThread = std::this_thread::get_id();
    convo::publishAtomic(ctx.armed, true, std::memory_order_release);
    e.setIdlePublishBeforeBuildHookForTest(&beforeBuildReentryHook, &ctx);
    setActiveBaselineForTest(e, 161);
    ScopedReceiptGate receiptGate;
    const auto result = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    const bool gateTimedOut = receiptGate.timedOut();
    convo::publishAtomic(ctx.armed, false, std::memory_order_release);
    e.setIdlePublishBeforeBuildHookForTest(nullptr, nullptr);

    checkIdle(convo::consumeAtomic(ctx.calls, std::memory_order_acquire) == 1,
              "T66 before-build hook fired once");
    checkIdle(convo::consumeAtomic(ctx.reservedSeen, std::memory_order_acquire),
              "T66 Reserved is held during before-build hook");
    checkIdle(convo::consumeAtomic(ctx.noteKeptReserved, std::memory_order_acquire)
                  && !convo::consumeAtomic(ctx.noteCreatedPending, std::memory_order_acquire),
              "T66 direct completion note during Reserved is a no-op");
    checkIdle(convo::consumeAtomic(ctx.guardResult, std::memory_order_acquire) == 0,
              "T66 reentrant drain in before-build hook returns 0");
    checkIdle(convo::consumeAtomic(ctx.pinDuring, std::memory_order_acquire) == 1
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == countersBefore.releasedByReceipt,
              "T66 drain does not release existing completed Pin while Reserved");
    checkIdle(result.outcome == Outcome::EnqueuedNew && result.sequenceId != 0,
              "T66 helper completes and binds Pending after hook");
    checkIdle(!gateTimedOut, "T66 receipt gate did not time out");

    const auto snap = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snap.pendingCount == 2 && snap.reservedCount == 0,
              "T66 no Zombie/extra Reserved; old+new Pending exist while receipt gated");
    checkIdle(e.pendingPublishPinCountForTest() == 2
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == countersBefore.releasedByReceipt,
              "T66 old+new Pins retained while new receipt incomplete");
    receiptGate.releaseAndClear();
    checkIdle(waitMs(15000, [&] {
                  return DeferredPublicationTestAccess::publishReceiptCompletedForTest(
                      e, result.sequenceId);
              }),
              "T66 new helper receipt completed after gate release");
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    const auto countersAfter = e.pendingPublishPinCountersForTest();
    checkIdle(countersAfter.releasedByReceipt == countersBefore.releasedByReceipt + 2
                  && e.pendingPublishPinCountForTest() == 0
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0,
              "T66 next timer tick releases both completed Pins");
    h.stop();
}

struct LeaseReentryHookCtx {
    AudioEngine* engine = nullptr;
    std::thread::id expectedThread {};
    std::atomic<bool> armed { false };
    std::atomic<int> phase1Calls { 0 };
    std::atomic<int> phase2Calls { 0 };
    std::atomic<std::size_t> phase1GuardResult { 999 };
    std::atomic<std::size_t> phase2GuardResult { 999 };
    std::atomic<bool> reservedAtPhase1 { false };
    std::atomic<bool> reservedAtPhase2 { false };
    std::atomic<std::uint64_t> phase2Seq { 0 };
    std::atomic<bool> phase2ReceiptCompleted { false };
    std::atomic<std::size_t> pinDuringPhase2 { 0 };
    std::atomic<bool> hookTimedOut { false };
};

void leaseReentryHook(void* raw, int phase)
{
    auto* c = static_cast<LeaseReentryHookCtx*>(raw);
    if (c == nullptr || !convo::consumeAtomic(c->armed, std::memory_order_acquire)
        || std::this_thread::get_id() != c->expectedThread)
        return;
    if (phase == 1)
    {
        convo::fetchAddAtomic(c->phase1Calls, 1, std::memory_order_acq_rel);
        convo::publishAtomic(c->reservedAtPhase1, DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(*c->engine).reservedCount == 1, std::memory_order_release);
        convo::publishAtomic(c->phase1GuardResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(*c->engine), std::memory_order_release);
    }
    else if (phase == 2)
    {
        convo::fetchAddAtomic(c->phase2Calls, 1, std::memory_order_acq_rel);
        convo::publishAtomic(c->reservedAtPhase2, DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(*c->engine).reservedCount == 1, std::memory_order_release);
        const auto seq = DeferredPublicationTestAccess::publicationSequenceCounterForTest(*c->engine);
        convo::publishAtomic(c->phase2Seq, seq, std::memory_order_release);
        const bool receiptDone = waitMs(10000, [&] {
            return seq != 0
                && DeferredPublicationTestAccess::publishReceiptCompletedForTest(*c->engine, seq);
        });
        convo::publishAtomic(c->phase2ReceiptCompleted, receiptDone, std::memory_order_release);
        convo::publishAtomic(c->pinDuringPhase2, c->engine->pendingPublishPinCountForTest(), std::memory_order_release);
        convo::publishAtomic(c->phase2GuardResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(*c->engine), std::memory_order_release);
    }
}

void testT66LeasePhase1AndPhase2Success()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T66-lease-success harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    Seq existingSeq = 0;
    checkIdle(createCompletedPin(e, 170, existingSeq), "T66-lease phase1/2 existing completed Pin");
    const auto countersBefore = e.pendingPublishPinCountersForTest();
    const auto attemptCompletedBefore = e.idlePublishAttemptCompletedCountForTest();

    LeaseReentryHookCtx ctx;
    ctx.engine = &e;
    ctx.expectedThread = std::this_thread::get_id();
    convo::publishAtomic(ctx.armed, true, std::memory_order_release);
    e.setPublishProducerLeaseHookForTest(&leaseReentryHook, &ctx);
    setActiveBaselineForTest(e, 171);
    const auto result = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    convo::publishAtomic(ctx.armed, false, std::memory_order_release);
    e.setPublishProducerLeaseHookForTest(nullptr, nullptr);

    checkIdle(convo::consumeAtomic(ctx.phase1Calls, std::memory_order_acquire) == 1, "T66 lease phase1 fired once");
    checkIdle(convo::consumeAtomic(ctx.reservedAtPhase1, std::memory_order_acquire)
                  && convo::consumeAtomic(ctx.phase1GuardResult, std::memory_order_acquire) == 0,
              "T66 lease phase1 drain reentry returns 0 with Reserved held");
    checkIdle(convo::consumeAtomic(ctx.phase2Calls, std::memory_order_acquire) == 1, "T66 lease phase2 fired once");
    checkIdle(convo::consumeAtomic(ctx.reservedAtPhase2, std::memory_order_acquire)
                  && convo::consumeAtomic(ctx.phase2GuardResult, std::memory_order_acquire) == 0,
              "T66 lease phase2 drain reentry returns 0 with Reserved held");
    checkIdle(convo::consumeAtomic(ctx.phase2ReceiptCompleted, std::memory_order_acquire),
              "T23/T66 receipt completed while Attempt still Reserved before bind");
    checkIdle(convo::consumeAtomic(ctx.pinDuringPhase2, std::memory_order_acquire) == 2,
              "T66 phase2 Pin count includes old completed Pin and new Pin");
    checkIdle(result.outcome == Outcome::EnqueuedNew && result.sequenceId != 0,
              "T66/T71-8 helper completes after phase2 hook");
    // PR-3 / T26: bind 時に Receipt 完了済みのため、helper 内の即時再確認が Attempt 完了通知と
    //   guarded drain を行い、旧完了 Pin と新 Pin の両方を 1 回ずつ解放する。
    const auto snapAfterHelper = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapAfterHelper.pendingCount == 0 && snapAfterHelper.reservedCount == 0
                  && snapAfterHelper.occupiedCount == 0,
              "T23/T66 bind-after-completed receipt leaves Immediate Attempt Free");
    checkIdle(e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == countersBefore.releasedByReceipt + 2
                  && e.idlePublishAttemptCompletedCountForTest() == attemptCompletedBefore + 2,
              "T26 immediate recheck releases old+new Pins once and completes both Pending attempts");

    checkIdle(waitMs(15000, [&] {
                  return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, existingSeq)
                      && DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, result.sequenceId);
              }),
              "T66 both receipts completed");
    const auto releasedAfterImmediate = e.pendingPublishPinCountersForTest().releasedByReceipt;
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    checkIdle(e.pendingPublishPinCountersForTest().releasedByReceipt == releasedAfterImmediate
                  && e.pendingPublishPinCountForTest() == 0,
              "T66 next tick is idempotent after immediate drain");
    const auto snap = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snap.pendingCount == 0 && snap.reservedCount == 0 && snap.occupiedCount == 0,
              "T66 post-tick table is Free with no Reserved/Zombie state");
    h.stop();
}

// T66 phase2 success without phase1 hook interference (phase2 only).
void testT66LeasePhase2SuccessOnly()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T66-phase2 harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    const auto countersBefore = e.pendingPublishPinCountersForTest();
    const auto attemptCompletedBefore = e.idlePublishAttemptCompletedCountForTest();

    LeaseReentryHookCtx ctx;
    ctx.engine = &e;
    ctx.expectedThread = std::this_thread::get_id();
    convo::publishAtomic(ctx.armed, true, std::memory_order_release);
    e.setPublishProducerLeaseHookForTest(&leaseReentryHook, &ctx);
    setActiveBaselineForTest(e, 180);
    const auto result = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    convo::publishAtomic(ctx.armed, false, std::memory_order_release);
    e.setPublishProducerLeaseHookForTest(nullptr, nullptr);

    checkIdle(result.outcome == Outcome::EnqueuedNew && result.sequenceId != 0,
              "T66 phase2 helper EnqueuedNew");
    checkIdle(convo::consumeAtomic(ctx.phase2ReceiptCompleted, std::memory_order_acquire)
                  && convo::consumeAtomic(ctx.phase2GuardResult, std::memory_order_acquire) == 0,
              "T66 phase2 receipt completed and drain skipped while Reserved");
    checkIdle(convo::consumeAtomic(ctx.pinDuringPhase2, std::memory_order_acquire) == 1,
              "T66 phase2 target Pin retained while Reserved");
    // PR-3 / T26: bind 成功直後の即時 Receipt 再確認により Attempt 完了通知と guarded drain が走る。
    checkIdle(e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == countersBefore.releasedByReceipt + 1
                  && e.idlePublishAttemptCompletedCountForTest() == attemptCompletedBefore + 1
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).pendingCount == 0,
              "T26 phase2 immediate recheck removes Pending and releases Pin once");
    const auto releasedAfterImmediate = e.pendingPublishPinCountersForTest().releasedByReceipt;
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    checkIdle(e.pendingPublishPinCountForTest() == 0
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).pendingCount == 0
                  && e.pendingPublishPinCountersForTest().releasedByReceipt == releasedAfterImmediate,
              "T66 phase2 next tick is idempotent after immediate drain");
    h.stop();
}

// T66 phase2 enqueue failure: cleanup then lease.release phase2 hook sees Reserved,
// existing completed Pin not released until helper cancel + next tick.
struct Phase2FailureCtx {
    AudioEngine* engine = nullptr;
    std::thread::id expectedThread {};
    std::atomic<bool> armed { false };
    std::atomic<int> phase2Calls { 0 };
    std::atomic<std::size_t> guardResult { 999 };
    std::atomic<bool> reservedSeen { false };
    std::atomic<std::size_t> pinDuring { 0 };
};

void phase2FailureHook(void* raw, int phase)
{
    auto* c = static_cast<Phase2FailureCtx*>(raw);
    if (c == nullptr || phase != 2 || !convo::consumeAtomic(c->armed, std::memory_order_acquire)
        || std::this_thread::get_id() != c->expectedThread)
        return;
    convo::fetchAddAtomic(c->phase2Calls, 1, std::memory_order_acq_rel);
    convo::publishAtomic(c->reservedSeen, DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(*c->engine).reservedCount == 1, std::memory_order_release);
    convo::publishAtomic(c->pinDuring, c->engine->pendingPublishPinCountForTest(), std::memory_order_release);
    convo::publishAtomic(c->guardResult, DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(*c->engine), std::memory_order_release);
}

void testT66LeasePhase2EnqueueFailure()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T66-failure harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    Seq existingSeq = 0;
    checkIdle(createCompletedPin(e, 190, existingSeq), "T66 failure existing completed Pin");
    const auto countersBefore = e.pendingPublishPinCountersForTest();

    e.isrShutdownRuntime().closeAdmission();
    Phase2FailureCtx ctx;
    ctx.engine = &e;
    ctx.expectedThread = std::this_thread::get_id();
    convo::publishAtomic(ctx.armed, true, std::memory_order_release);
    e.setPublishProducerLeaseHookForTest(&phase2FailureHook, &ctx);
    setActiveBaselineForTest(e, 191);
    const auto result = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    convo::publishAtomic(ctx.armed, false, std::memory_order_release);
    e.setPublishProducerLeaseHookForTest(nullptr, nullptr);

    checkIdle(result.outcome == Outcome::RejectedEnqueueFailed && result.sequenceId == 0,
              "T66 failure helper returns RejectedEnqueueFailed");
    checkIdle(convo::consumeAtomic(ctx.phase2Calls, std::memory_order_acquire) == 1
                  && convo::consumeAtomic(ctx.reservedSeen, std::memory_order_acquire)
                  && convo::consumeAtomic(ctx.guardResult, std::memory_order_acquire) == 0,
              "T66 failure phase2 hook observes Reserved and drain skips");
    checkIdle(convo::consumeAtomic(ctx.pinDuring, std::memory_order_acquire) == 1
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == countersBefore.releasedByReceipt,
              "T66 failure hook does not release existing completed Pin");
    checkIdle(DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).reservedCount == 0,
              "T66 failure helper cancels Reserved after hook");
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    checkIdle(e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == countersBefore.releasedByReceipt + 1,
              "T66 failure next tick releases existing completed Pin once");
    h.stop();
}

// T66 normal case: no Reserved -> guard runs normal drain.
void testT66NormalDrainWithoutReserved()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T66-normal harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    Seq seq = 0;
    checkIdle(createCompletedPin(e, 195, seq), "T66 normal completed Pin prepared");
    const auto before = e.pendingPublishPinCountersForTest();
    const auto result = DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e);
    checkIdle(result == 1 && e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == before.releasedByReceipt + 1,
              "T66 normal drain releases completed Pin");
    h.stop();
}

// PR2-T67: helper entry shutdown and reserve-after shutdown race.
struct AfterReserveShutdownCtx {
    AudioEngine* engine = nullptr;
    std::atomic<bool> called { false };
    std::atomic<bool> saved { false };
};

void afterReserveShutdownHook(void* raw, AudioEngine& e)
{
    auto* c = static_cast<AfterReserveShutdownCtx*>(raw);
    if (c == nullptr || &e != c->engine)
        return;
    if (!convo::consumeAtomic(c->saved, std::memory_order_acquire))
    {
        convo::publishAtomic(c->saved, true, std::memory_order_release);
    }
    convo::publishAtomic(c->called, true, std::memory_order_release);
    DeferredPublicationTestAccess::setReleasingStateForTest(e);
}

void testT67ShutdownEntryAndReserveRace()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T67 harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    setActiveBaselineForTest(e, 200);
    const int savedLifecycle = DeferredPublicationTestAccess::lifecycleStateForTest(e);
    const auto skippedBefore = e.idlePublishSkippedCountForTest();
    const auto enqueueFailBefore = e.idlePublishEnqueueFailureCountForTest();
    const auto countersBefore = e.pendingPublishPinCountersForTest();

    DeferredPublicationTestAccess::setReleasingStateForTest(e);
    const auto knownResult = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(knownResult.outcome == Outcome::RejectedShutdown && knownResult.sequenceId == 0,
              "T67 helper entry returns RejectedShutdown");
    checkIdle(e.idlePublishSkippedCountForTest() == skippedBefore
                  && e.idlePublishEnqueueFailureCountForTest() == enqueueFailBefore,
              "T67 known shutdown increments no existing telemetry");
    const auto snapKnown = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapKnown.reservedCount == 0 && snapKnown.pendingCount == 0
                  && !snapKnown.terminalShutdown,
              "T67 known shutdown performs no reserve/cancel");
    checkIdle(e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().inserted == countersBefore.inserted,
              "T67 known shutdown creates no Pin");
    const auto wrapped = DeferredPublicationTestAccess::runTimerIdleWrapperForTest(
        e, DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e));
    checkIdle(wrapped.outcome == Outcome::RejectedShutdown && wrapped.sequenceId == 0,
              "T67 wrapper shutdown returns RejectedShutdown");
    DeferredPublicationTestAccess::restoreLifecycleStateForTest(e, savedLifecycle);

    // Reserve-after-shutdown race with deliberately mismatched view identity.
    AfterReserveShutdownCtx ctx;
    ctx.engine = &e;
    convo::IdlePublishAttemptTestSeam::setAfterReserveHook(&afterReserveShutdownHook, &ctx);
    auto badView = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    badView.runtimeUuid ^= 1u;
    const auto raceResult = DeferredPublicationTestAccess::runTimerIdleHelperWithViewForTest(
        e, badView);
    convo::IdlePublishAttemptTestSeam::clearAfterReserveHook();
    checkIdle(convo::consumeAtomic(ctx.called, std::memory_order_acquire),
              "T67 reserve-after seam fired");
    checkIdle(raceResult.outcome == Outcome::RejectedShutdown && raceResult.sequenceId == 0,
              "T67 reserve-after shutdown race returns RejectedShutdown");
    checkIdle(e.idlePublishSkippedCountForTest() == skippedBefore
                  && e.idlePublishEnqueueFailureCountForTest() == enqueueFailBefore,
              "T67 reserve-after shutdown race adds no telemetry");
    const auto snapRace = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapRace.reservedCount == 0 && snapRace.pendingCount == 0,
              "T67 reserve-after race cancels Reserved to Free");
    checkIdle(e.pendingPublishPinCountForTest() == 0,
              "T67 reserve-after race creates no Pin");
    DeferredPublicationTestAccess::restoreLifecycleStateForTest(e, savedLifecycle);

    // Defensive bind seq==0 via helper seam is covered by table test T60 plus
    // table bindPending seq 0 rejection here.
    const auto tableReserve = DeferredPublicationTestAccess::reserveIdlePublishAttemptForTest(
        e, AudioEngine::IdlePublishAttemptKey {
               AudioEngine::IdlePublishAttemptKeyKind::ActiveBaseline, 201 });
    checkIdle(tableReserve.reserved(), "T67/T60 defensive table seed reserve");
    checkIdle(DeferredPublicationTestAccess::bindIdlePublishAttemptForTest(
                  e, tableReserve.reservation, 0)
                  == AudioEngine::IdlePublishAttemptTable::BindOutcome::InvalidSequence,
              "T67/T60 defensive bind seq0 returns InvalidSequence");
    DeferredPublicationTestAccess::cancelReservedIdlePublishAttemptsForTest(e);
    checkIdle(DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0,
              "T67/T60 defensive reservation cancelled");
    h.stop();
}

// PR2-T63 / PR2-T64: bind rejection after enqueue success (wrapper path).
void terminalDiscardPhase2Hook(void* raw, int phase)
{
    auto* ctx = static_cast<Phase2FailureCtx*>(raw);
    if (ctx == nullptr || phase != 2 || !convo::consumeAtomic(ctx->armed, std::memory_order_acquire)
        || std::this_thread::get_id() != ctx->expectedThread)
        return;
    convo::fetchAddAtomic(ctx->phase2Calls, 1, std::memory_order_acq_rel);
    DeferredPublicationTestAccess::terminalDiscardIdlePublishAttemptsForTest(*ctx->engine);
}

void cancelReservedPhase2Hook(void* raw, int phase)
{
    auto* ctx = static_cast<Phase2FailureCtx*>(raw);
    if (ctx == nullptr || phase != 2 || !convo::consumeAtomic(ctx->armed, std::memory_order_acquire)
        || std::this_thread::get_id() != ctx->expectedThread)
        return;
    convo::fetchAddAtomic(ctx->phase2Calls, 1, std::memory_order_acq_rel);
    DeferredPublicationTestAccess::cancelReservedIdlePublishAttemptsForTest(*ctx->engine);
}

void testT63TerminalBindRejectedWrapper()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T63 harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    setActiveBaselineForTest(e, 210);
    checkIdle(createDeferredRequest(e), "T63 deferred request prepared");
    const auto onCompletionBefore = e.dspCrossfadeTelemetry().idlePublishOnCompletion;
    const auto attemptCompletedBefore = e.idlePublishAttemptCompletedCountForTest();
    const auto pinsBefore = e.pendingPublishPinCountersForTest();
    DeferredPublicationTestAccess::seedPendingDspCompletionRetireForTest(e, 0xABCULL);
    checkIdle(DeferredPublicationTestAccess::registerPendingDspRetireForTest(
                  e, reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x7110)),
                  {}, 0x7111ULL, 0),
              "T63 U09 req0 retire entry E1 registered");
    checkIdle(DeferredPublicationTestAccess::registerPendingDspRetireForTest(
                  e, reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x7120)),
                  {}, 0x7121ULL, 0x1234ULL),
              "T63 U09 nonzero retire entry E2 registered");

    Phase2FailureCtx ctx;
    ctx.engine = &e;
    ctx.expectedThread = std::this_thread::get_id();
    convo::publishAtomic(ctx.armed, true, std::memory_order_release);
    e.setPublishProducerLeaseHookForTest(&terminalDiscardPhase2Hook, &ctx);
    const auto view = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    const auto result = DeferredPublicationTestAccess::runTimerIdleWrapperForTest(e, view);
    convo::publishAtomic(ctx.armed, false, std::memory_order_release);
    e.setPublishProducerLeaseHookForTest(nullptr, nullptr);
    checkIdle(convo::consumeAtomic(ctx.phase2Calls, std::memory_order_acquire) == 1, "T63 phase2 terminal discard fired");
    checkIdle(result.outcome == Outcome::EnqueuedNewBindRejected && result.sequenceId != 0,
              "T63 result is EnqueuedNewBindRejected with seq>0");
    const auto seq = result.sequenceId;
    checkIdle(e.dspCrossfadeTelemetry().idlePublishOnCompletion == onCompletionBefore + 1,
              "T63 wrapper onCompletion +1");
    checkIdle(e.idlePublishAttemptCompletedCountForTest() == attemptCompletedBefore,
              "T63 attemptCompleted unchanged");
    checkIdle(DeferredPublicationTestAccess::pendingDspCompletionRetireRequiredSequenceForTest(e) == seq,
              "T63 wrapper propagates seq to pendingDspCompletionRetire");
    DeferredPublicationTestAccess::clearPendingDspCompletionRetireForTest(e);
    checkIdle(DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 0).requiredSequence == seq
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 1).requiredSequence
                         == 0x1234ULL,
              "T63 U09 EnqueuedNewBindRejected propagates req0 E1 and preserves nonzero E2");
    const auto snap = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snap.terminalShutdown && snap.reservedCount == 0 && snap.pendingCount == 0,
              "T63 table Terminal/Free with no Pending");
    checkIdle(e.pendingPublishPinCountForTest() == 1,
              "T63 helper does not release Pin after bind rejection");
    // 偽 DSP エントリを残したまま Drive tick / shutdown を走らせないよう、参照確認後にクリアする。
    DeferredPublicationTestAccess::clearPendingDspRetiresForTest(e);
    checkIdle(waitMs(15000, [&] {
                  return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, seq);
              }),
              "T63 enqueued sequence receipt completes");
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    checkIdle(e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsBefore.releasedByReceipt + 1
                  && e.pendingPublishPinCountersForTest().removedByEnqueueFailure
                         == pinsBefore.removedByEnqueueFailure,
              "T63 next tick releases Pin once by receipt, no double release");
    const auto afterTerminal = DeferredPublicationTestAccess::reserveIdlePublishAttemptForTest(
        e, AudioEngine::IdlePublishAttemptKey {
               AudioEngine::IdlePublishAttemptKeyKind::ActiveBaseline, 999 });
    checkIdle(!afterTerminal.reserved() && afterTerminal.result.outcome == Outcome::RejectedShutdown,
              "T63 subsequent reservation is RejectedShutdown");
    h.stop();
}

void testT64NonTerminalBindRejectedAndRetry()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T64 harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    setActiveBaselineForTest(e, 220);
    checkIdle(createDeferredRequest(e), "T64 deferred request prepared");
    const auto onCompletionBefore = e.dspCrossfadeTelemetry().idlePublishOnCompletion;
    const auto attemptCompletedBefore = e.idlePublishAttemptCompletedCountForTest();
    const auto pinsBefore = e.pendingPublishPinCountersForTest();

    Phase2FailureCtx ctx;
    ctx.engine = &e;
    ctx.expectedThread = std::this_thread::get_id();
    convo::publishAtomic(ctx.armed, true, std::memory_order_release);
    e.setPublishProducerLeaseHookForTest(&cancelReservedPhase2Hook, &ctx);
    const auto view = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    const auto result = DeferredPublicationTestAccess::runTimerIdleWrapperForTest(e, view);
    convo::publishAtomic(ctx.armed, false, std::memory_order_release);
    e.setPublishProducerLeaseHookForTest(nullptr, nullptr);
    checkIdle(convo::consumeAtomic(ctx.phase2Calls, std::memory_order_acquire) == 1,
              "T64 phase2 stale reservation injection fired");
    checkIdle(result.outcome == Outcome::EnqueuedNewBindRejected && result.sequenceId != 0,
              "T64 result is EnqueuedNewBindRejected with seq>0");
    const auto seq1 = result.sequenceId;
    checkIdle(e.dspCrossfadeTelemetry().idlePublishOnCompletion == onCompletionBefore + 1
                  && e.idlePublishAttemptCompletedCountForTest() == attemptCompletedBefore,
              "T64 wrapper propagation counters (onCompletion +1, attemptCompleted +0)");
    const auto snap1 = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(!snap1.terminalShutdown && snap1.reservedCount == 0 && snap1.pendingCount == 0,
              "T64 table Open/Free after non-terminal bind rejection");
    checkIdle(e.pendingPublishPinCountForTest() == 1,
              "T64 old Pin retained in Registry");

    // Immediate retry before old receipt completion: same canonical ActiveBaseline(220)
    // key is Free again; helper direct retry succeeds EnqueuedNew with seq2 > seq1.
    setActiveBaselineForTest(e, 220);
    ScopedReceiptGate retryGate;
    const auto retry = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    const bool retryGateTimedOut = retryGate.timedOut();
    checkIdle(retry.outcome == Outcome::EnqueuedNew && retry.sequenceId > seq1,
              "T64 immediate retry before old Receipt completion EnqueuedNew seq2>seq1");
    const auto seq2 = retry.sequenceId;
    checkIdle(!retryGateTimedOut, "T64 retry receipt gate did not time out");
    checkIdle(e.pendingPublishPinCountForTest() == 2,
              "T64 retry registers independent second Pin");
    const auto snap2 = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snap2.pendingCount == 1 && snap2.entries[0].publishSequence == seq2,
              "T64 retry Pending holds new seq2");
    retryGate.releaseAndClear();

    checkIdle(waitMs(15000, [&] {
                  return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, seq1)
                      && DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, seq2);
              }),
              "T64 both enqueued sequences complete their receipts");
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    const auto pinsAfter = e.pendingPublishPinCountersForTest();
    checkIdle(e.pendingPublishPinCountForTest() == 0
                  && pinsAfter.inserted >= pinsBefore.inserted + 2
                  && pinsAfter.releasedByReceipt == pinsBefore.releasedByReceipt + 2
                  && pinsAfter.removedByEnqueueFailure == pinsBefore.removedByEnqueueFailure,
              "T64 both Pins released once by receipts, no double release");
    checkIdle(DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).pendingCount == 0,
              "T64 no Zombie Pending after drain");

    // Retry after Receipt completion still succeeds (same canonical key).
    setActiveBaselineForTest(e, 220);
    const auto retryAfter = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(retryAfter.outcome == Outcome::EnqueuedNew && retryAfter.sequenceId > seq2,
              "T64 retry after Receipt completion EnqueuedNew seq3>seq2");
    h.stop();
}

// PR2-T65 forced Pin insert outcomes via test seam.
void testT65ForcedPinOutcomeMappings()
{
    struct Case {
        AudioEngine::TryInsertOutcome injected;
        Outcome expected;
    };
    const Case cases[] = {
        { AudioEngine::TryInsertOutcome::InvalidArgument, Outcome::RejectedInvalidPin },
        { AudioEngine::TryInsertOutcome::RejectedFull, Outcome::RejectedPinRegistryFull },
        { AudioEngine::TryInsertOutcome::RejectedAdmissionClosed, Outcome::RejectedPinRegistryClosed },
        { AudioEngine::TryInsertOutcome::RejectedGenerationExhausted, Outcome::RejectedPinRegistryExhausted },
        { AudioEngine::TryInsertOutcome::RejectedEpochUnavailable, Outcome::RejectedPinRegistryExhausted },
    };
    int idx = 0;
    for (const auto& c : cases)
    {
        ++idx;
        AudioEngineHarness h;
        checkIdle(h.start(48000.0, 512), "T65 harness started");
        AudioEngine& e = h.engine();
        stabilizeEngine(e);
        DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
        setActiveBaselineForTest(e, static_cast<std::uint64_t>(300 + idx));
        const auto pinRejectedBefore = e.idlePublishPinRegistryRejectedCountForTest();
        const auto pinsBefore = e.pendingPublishPinCountersForTest();
        convo::IdlePublishAttemptTestSeam::setForcedPinInsertOutcome(static_cast<int>(c.injected));
        const auto result = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
        convo::IdlePublishAttemptTestSeam::clearForcedPinInsertOutcome();
        checkIdle(result.outcome == c.expected && result.sequenceId == 0,
                  "T65 forced tryInsert outcome maps to expected Outcome");
        checkIdle(e.idlePublishPinRegistryRejectedCountForTest() == pinRejectedBefore + 1,
                  "T65 pinRegistryRejected counter +1");
        checkIdle(e.pendingPublishPinCountForTest() == 0
                      && e.pendingPublishPinCountersForTest().inserted == pinsBefore.inserted,
                  "T65 Pin not registered and caller released it once");
        checkIdle(DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0,
                  "T65 Reserved cancelled to Free");
        h.stop();
    }
}

// PR2-T32: failure resource preservation matrix (capacity/Pin Registry/build/identity/lease).
void testT32ResourcePreservationMatrix()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
    {
        checkIdle(false, "T32 harness started");
        return;
    }
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    DeferredPublicationTestAccess::setIdlePublishBaselineFrozenForTest(e, false);

    // Capacity full: existing Pending entries untouched; no Pin allocated.
    for (std::size_t i = 0; i < AudioEngine::IdlePublishAttemptTable::kCapacity; ++i)
    {
        DeferredPublicationTestAccess::injectPendingIdlePublishAttemptForTest(
            e, AudioEngine::IdlePublishAttemptKey {
                   AudioEngine::IdlePublishAttemptKeyKind::ActiveBaseline, 800 + i },
            static_cast<Seq>(8000 + i));
    }
    const auto snapFullBefore = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    setActiveBaselineForTest(e, 899);
    const auto full = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    const auto snapFullAfter = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(full.outcome == Outcome::RejectedCapacityFull
                  && snapFullAfter.pendingCount == snapFullBefore.pendingCount
                  && snapFullAfter.entries[0].key == snapFullBefore.entries[0].key
                  && e.pendingPublishPinCountForTest() == 0,
              "T32 table capacity failure preserves existing Pending and resources");
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);

    // Pin Registry rejection: caller releases Pin, Reserved cancelled, Lease released.
    setActiveBaselineForTest(e, 810);
    const auto pinsBefore = e.pendingPublishPinCountersForTest();
    convo::IdlePublishAttemptTestSeam::setForcedPinInsertOutcome(
        static_cast<int>(AudioEngine::TryInsertOutcome::RejectedFull));
    const auto pinReject = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(pinReject.outcome == Outcome::RejectedPinRegistryFull
                  && pinReject.sequenceId == 0
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0
                  && e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().inserted == pinsBefore.inserted,
              "T32 Pin Registry full releases caller Pin and cancels Reserved");
    {
        auto probe = e.acquirePublishProducerLease();
        checkIdle(probe.active(), "T32 Pin Registry full released Lease");
        probe.release();
    }

    // Build failure: Pin/Lease/Rserved cleanup, no Pending/Pin left.
    setActiveBaselineForTest(e, 811);
    convo::IdlePublishAttemptTestSeam::setForceBuildFailed(true);
    const auto buildFail = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(buildFail.outcome == Outcome::RejectedBuildFailed
                  && buildFail.sequenceId == 0
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0
                  && e.pendingPublishPinCountForTest() == 0,
              "T32 build failure cleans Pin/Reserved");
    {
        auto probe = e.acquirePublishProducerLease();
        checkIdle(probe.active(), "T32 build failure released Lease");
        probe.release();
    }

    // Identity mismatch: no Pin/Lease/build, Reserved cancelled.
    setActiveBaselineForTest(e, 812);
    auto badView = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    badView.runtimeUuid ^= 0x33u;
    const auto skippedBefore = e.idlePublishSkippedCountForTest();
    const auto mismatch = DeferredPublicationTestAccess::runTimerIdleHelperWithViewForTest(e, badView);
    checkIdle(mismatch.outcome == Outcome::RejectedIdentityMismatch
                  && mismatch.sequenceId == 0
                  && e.idlePublishSkippedCountForTest() == skippedBefore + 1
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0
                  && e.pendingPublishPinCountForTest() == 0,
              "T32 identity mismatch cleans Reserved and reports skipped");
    h.stop();
}

// PR2-T69: exhaustive 22-Outcome telemetry table (helper/wrapper/forced-seam paths).
void testT69OutcomeTelemetryCoverage()
{
    // ===== Part 1: helper outcomes that do not require a deferred request =====
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
    {
        checkIdle(false, "T69 harness started");
        return;
    }
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    DeferredPublicationTestAccess::setIdlePublishBaselineFrozenForTest(e, false);
    DeferredPublicationTestAccess::setIdlePublishBaselinesForTest(
        e, AudioEngine::IdlePublishAttemptBaseline {},
        AudioEngine::IdlePublishWakeBaseline {});

    // 10. RejectedNoDeferredRequest.
    const auto onBefore = e.dspCrossfadeTelemetry().idlePublishOnCompletion;
    const auto attemptBeforeAll = e.idlePublishAttemptCompletedCountForTest();
    const auto noDeferred = DeferredPublicationTestAccess::runTimerIdleWrapperForTest(
        e, DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e));
    checkIdle(noDeferred.outcome == Outcome::RejectedNoDeferredRequest
                  && noDeferred.sequenceId == 0
                  && e.dspCrossfadeTelemetry().idlePublishOnCompletion == onBefore,
              "T69 RejectedNoDeferredRequest no counter change");

    // 12. RejectedInvalidWorldSequence.
    auto zeroView = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    zeroView.publicationSequenceId = 0;
    const auto invalidView = DeferredPublicationTestAccess::runTimerIdleHelperWithViewForTest(
        e, zeroView);
    checkIdle(invalidView.outcome == Outcome::RejectedInvalidWorldSequence
                  && invalidView.sequenceId == 0
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0,
              "T69 RejectedInvalidWorldSequence outcome");

    // 14. RejectedIdentityMismatch (skipped +1).
    const auto skippedBefore = e.idlePublishSkippedCountForTest();
    auto badView = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    badView.runtimeUuid ^= 0x55u;
    const auto mismatch = DeferredPublicationTestAccess::runTimerIdleHelperWithViewForTest(
        e, badView);
    checkIdle(mismatch.outcome == Outcome::RejectedIdentityMismatch
                  && e.idlePublishSkippedCountForTest() == skippedBefore + 1
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0,
              "T69 RejectedIdentityMismatch increments skipped only");

    // 16. RejectedLeaseUnavailable (enqueueFailure +1).
    const auto enqueueFailBefore = e.idlePublishEnqueueFailureCountForTest();
    auto heldLease = e.acquirePublishProducerLease();
    checkIdle(heldLease.active(), "T69 lease hold acquired");
    const auto leaseFail = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(leaseFail.outcome == Outcome::RejectedLeaseUnavailable
                  && leaseFail.sequenceId == 0
                  && e.idlePublishEnqueueFailureCountForTest() == enqueueFailBefore + 1,
              "T69 RejectedLeaseUnavailable increments enqueueFailure");
    checkIdle(DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).reservedCount == 0,
              "T69 lease failure cancels Reserved");
    heldLease.release();

    // 8. RejectedBaselineIdentityExhausted.
    DeferredPublicationTestAccess::setIdlePublishBaselineFrozenForTest(e, true);
    const auto frozen = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(frozen.outcome == Outcome::RejectedBaselineIdentityExhausted
                  && frozen.sequenceId == 0,
              "T69 RejectedBaselineIdentityExhausted outcome");
    DeferredPublicationTestAccess::setIdlePublishBaselineFrozenForTest(e, false);

    // 5. RejectedReentrantInProgress.
    setActiveBaselineForTest(e, 401);
    const auto reserve = DeferredPublicationTestAccess::reserveIdlePublishAttemptForTest(
        e, AudioEngine::IdlePublishAttemptKey {
               AudioEngine::IdlePublishAttemptKeyKind::ActiveBaseline, 401 });
    checkIdle(reserve.reserved(), "T69 reserved seed");
    const auto reentrant = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(reentrant.outcome == Outcome::RejectedReentrantInProgress
                  && reentrant.sequenceId == 0,
              "T69 RejectedReentrantInProgress outcome");
    DeferredPublicationTestAccess::cancelReservedIdlePublishAttemptsForTest(e);

    // 13. RejectedCapacityFull.
    for (std::size_t i = 0; i < AudioEngine::IdlePublishAttemptTable::kCapacity; ++i)
    {
        DeferredPublicationTestAccess::injectPendingIdlePublishAttemptForTest(
            e,
            AudioEngine::IdlePublishAttemptKey {
                AudioEngine::IdlePublishAttemptKeyKind::ActiveBaseline, 500 + i },
            static_cast<Seq>(5000 + i));
    }
    setActiveBaselineForTest(e, 999);
    const auto full = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(full.outcome == Outcome::RejectedCapacityFull && full.sequenceId == 0,
              "T69 RejectedCapacityFull outcome");
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);

    // 6. RejectedIdentityConflict (ActiveBaseline baselineId==0).
    DeferredPublicationTestAccess::setIdlePublishBaselinesForTest(
        e, AudioEngine::IdlePublishAttemptBaseline { true, 0 },
        AudioEngine::IdlePublishWakeBaseline {});
    const auto conflict = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(conflict.outcome == Outcome::RejectedIdentityConflict
                  && conflict.sequenceId == 0
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0,
              "T69 RejectedIdentityConflict outcome for baselineId 0");

    // 15. RejectedPinUnavailable (pinFailure +1).
    setActiveBaselineForTest(e, 402);
    const auto pinFailBefore = e.idlePublishPinFailureCountForTest();
    convo::IdlePublishAttemptTestSeam::setForcePinUnavailable(true);
    const auto pinFail = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(pinFail.outcome == Outcome::RejectedPinUnavailable && pinFail.sequenceId == 0
                  && e.idlePublishPinFailureCountForTest() == pinFailBefore + 1
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0
                  && e.pendingPublishPinCountForTest() == 0,
              "T69 RejectedPinUnavailable increments pinFailure and cleans Reserved");

    // 17. RejectedBuildFailed (buildFailure +1; Lease released).
    setActiveBaselineForTest(e, 403);
    const auto buildFailBefore = e.idlePublishBuildFailureCountForTest();
    convo::IdlePublishAttemptTestSeam::setForceBuildFailed(true);
    const auto buildFail = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(buildFail.outcome == Outcome::RejectedBuildFailed && buildFail.sequenceId == 0
                  && e.idlePublishBuildFailureCountForTest() == buildFailBefore + 1
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0
                  && e.pendingPublishPinCountForTest() == 0,
              "T69 RejectedBuildFailed increments buildFailure and cleans resources");
    {
        auto probe = e.acquirePublishProducerLease();
        checkIdle(probe.active(), "T69 build failure released Producer Lease");
        probe.release();
    }

    // 7. RejectedSequenceConflict (no failure counter increment).
    setActiveBaselineForTest(e, 404);
    const auto pinRegRejBefore = e.idlePublishPinRegistryRejectedCountForTest();
    convo::IdlePublishAttemptTestSeam::setForceSequenceConflict(true);
    const auto seqConflict = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(seqConflict.outcome == Outcome::RejectedSequenceConflict
                  && seqConflict.sequenceId == 0
                  && e.idlePublishPinRegistryRejectedCountForTest() == pinRegRejBefore
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0
                  && e.pendingPublishPinCountForTest() == 0,
              "T69 RejectedSequenceConflict increments no telemetry and cleans resources");

    // 18-21. RejectedInvalidPin / PinRegistryFull / Closed / Exhausted.
    {
        struct PinRejectCase {
            AudioEngine::TryInsertOutcome injected;
            Outcome expected;
            const char* label;
        };
        const PinRejectCase cases[] = {
            { AudioEngine::TryInsertOutcome::InvalidArgument, Outcome::RejectedInvalidPin, "InvalidPin" },
            { AudioEngine::TryInsertOutcome::RejectedFull, Outcome::RejectedPinRegistryFull, "PinRegistryFull" },
            { AudioEngine::TryInsertOutcome::RejectedAdmissionClosed, Outcome::RejectedPinRegistryClosed, "PinRegistryClosed" },
            { AudioEngine::TryInsertOutcome::RejectedGenerationExhausted, Outcome::RejectedPinRegistryExhausted, "PinRegistryExhausted(gen)" },
            { AudioEngine::TryInsertOutcome::RejectedEpochUnavailable, Outcome::RejectedPinRegistryExhausted, "PinRegistryExhausted(epoch)" },
        };
        std::uint64_t baselineId = 410;
        for (const auto& c : cases)
        {
            setActiveBaselineForTest(e, baselineId++);
            const auto rejBefore = e.idlePublishPinRegistryRejectedCountForTest();
            convo::IdlePublishAttemptTestSeam::setForcedPinInsertOutcome(static_cast<int>(c.injected));
            const auto result = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
            checkIdle(result.outcome == c.expected && result.sequenceId == 0
                          && e.idlePublishPinRegistryRejectedCountForTest() == rejBefore + 1
                          && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0
                          && e.pendingPublishPinCountForTest() == 0,
                      c.label);
        }
    }

    // 3. AlreadyPendingBaseline duplicate (all counters unchanged).
    setActiveBaselineForTest(e, 420);
    const auto dupReserve = DeferredPublicationTestAccess::reserveIdlePublishAttemptForTest(
        e, AudioEngine::IdlePublishAttemptKey {
               AudioEngine::IdlePublishAttemptKeyKind::ActiveBaseline, 420 });
    checkIdle(dupReserve.reserved()
                  && DeferredPublicationTestAccess::bindIdlePublishAttemptForTest(
                         e, dupReserve.reservation, 777)
                         == AudioEngine::IdlePublishAttemptTable::BindOutcome::Bound,
              "T69 duplicate seed Pending");
    const auto onBeforeDup = e.dspCrossfadeTelemetry().idlePublishOnCompletion;
    const auto attemptBeforeDup = e.idlePublishAttemptCompletedCountForTest();
    const auto dup = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(dup.outcome == Outcome::AlreadyPendingBaseline && dup.sequenceId == 777
                  && e.dspCrossfadeTelemetry().idlePublishOnCompletion == onBeforeDup
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBeforeDup,
              "T69 AlreadyPendingBaseline duplicate leaves counters unchanged");
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);

    // 4. AlreadyPendingInactiveWorld duplicate on a fixed view.
    DeferredPublicationTestAccess::setIdlePublishBaselinesForTest(
        e, AudioEngine::IdlePublishAttemptBaseline {}, AudioEngine::IdlePublishWakeBaseline {});
    const auto fixedView = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    ScopedReceiptGate inactiveGate;
    const auto firstHelper = DeferredPublicationTestAccess::runTimerIdleHelperWithViewForTest(
        e, fixedView);
    const bool inactiveGateTimedOut = inactiveGate.timedOut();
    checkIdle(firstHelper.outcome == Outcome::EnqueuedNew && firstHelper.sequenceId != 0
                  && e.pendingPublishPinCountForTest() == 1,
              "T69 inactive first helper EnqueuedNew with Pin");
    checkIdle(!inactiveGateTimedOut, "T69 inactive first helper receipt gate did not time out");
    const auto duplicateInactive = DeferredPublicationTestAccess::runTimerIdleHelperWithViewForTest(
        e, fixedView);
    checkIdle(duplicateInactive.outcome == Outcome::AlreadyPendingInactiveWorld
                  && duplicateInactive.sequenceId == firstHelper.sequenceId,
              "T69 AlreadyPendingInactiveWorld duplicate returns existing seq");
    checkIdle(e.pendingPublishPinCountForTest() == 1,
              "T69 inactive duplicate does not add Pin");
    inactiveGate.releaseAndClear();
    checkIdle(waitMs(15000, [&] {
                  return DeferredPublicationTestAccess::publishReceiptCompletedForTest(
                      e, firstHelper.sequenceId);
              }),
              "T69 inactive helper receipt completed");
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    checkIdle(e.pendingPublishPinCountForTest() == 0,
              "T69 inactive helper Pin released by drain after Pending clear");

    // 9. RejectedShutdown via lifecycle Releasing (restore after).
    {
        const int savedLifecycle = DeferredPublicationTestAccess::lifecycleStateForTest(e);
        const auto onBeforeShutdown = e.dspCrossfadeTelemetry().idlePublishOnCompletion;
        DeferredPublicationTestAccess::setReleasingStateForTest(e);
        const auto shutdown = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
        checkIdle(shutdown.outcome == Outcome::RejectedShutdown && shutdown.sequenceId == 0
                      && e.dspCrossfadeTelemetry().idlePublishOnCompletion == onBeforeShutdown,
                  "T69 RejectedShutdown outcome");
        DeferredPublicationTestAccess::restoreLifecycleStateForTest(e, savedLifecycle);
    }

    // 22. RejectedEnqueueFailed (admission closed -> enqueue failure + cleanup).
    setActiveBaselineForTest(e, 440);
    const auto pinsBeforeEnqFail = e.pendingPublishPinCountersForTest();
    const auto enqFailBefore2 = e.idlePublishEnqueueFailureCountForTest();
    e.isrShutdownRuntime().closeAdmission();
    const auto enqFail = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    checkIdle(enqFail.outcome == Outcome::RejectedEnqueueFailed && enqFail.sequenceId == 0
                  && e.idlePublishEnqueueFailureCountForTest() == enqFailBefore2 + 1
                  && e.pendingPublishPinCountersForTest().removedByEnqueueFailure
                         == pinsBeforeEnqFail.removedByEnqueueFailure + 1
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0,
              "T69 RejectedEnqueueFailed increments enqueueFailure and removes Pin");
    checkIdle(e.dspCrossfadeTelemetry().idlePublishOnCompletion == onBefore
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBeforeAll,
              "T69 helper rejection outcomes leave onCompletion/attemptCompleted unchanged");
    h.stop();

    // ===== Part 2: wrapper EnqueuedNew / duplicate / RejectedDeferredStale =====
    {
        AudioEngineHarness h2;
        if (!h2.start(48000.0, 512))
        {
            checkIdle(false, "T69 wrapper harness started");
            return;
        }
        AudioEngine& e2 = h2.engine();
        stabilizeEngine(e2);
        DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e2);
        setActiveBaselineForTest(e2, 600);
        checkIdle(createDeferredRequest(e2), "T69 deferred request prepared");
        const auto onBeforeEnq = e2.dspCrossfadeTelemetry().idlePublishOnCompletion;
        const auto attemptBefore = e2.idlePublishAttemptCompletedCountForTest();
        const auto view2 = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e2);
        ScopedReceiptGate wrapperGate;
        const auto enq = DeferredPublicationTestAccess::runTimerIdleWrapperForTest(e2, view2);
        const bool wrapperGateTimedOut = wrapperGate.timedOut();
        checkIdle(enq.outcome == Outcome::EnqueuedNew && enq.sequenceId != 0
                      && e2.dspCrossfadeTelemetry().idlePublishOnCompletion == onBeforeEnq + 1
                      && e2.idlePublishAttemptCompletedCountForTest() == attemptBefore,
                  "T69 EnqueuedNew onCompletion +1 and attemptCompleted +0");
        checkIdle(!wrapperGateTimedOut, "T69 wrapper receipt gate did not time out");
        const auto dupAfter = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e2);
        checkIdle(dupAfter.outcome == Outcome::AlreadyPendingBaseline
                      && dupAfter.sequenceId == enq.sequenceId
                      && e2.dspCrossfadeTelemetry().idlePublishOnCompletion == onBeforeEnq + 1,
                  "T69 post-publish duplicate deterministically returns AlreadyPendingBaseline");
        wrapperGate.releaseAndClear();

        checkIdle(waitMs(15000, [&] {
                      return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e2, enq.sequenceId);
                  }),
                  "T69 EnqueuedNew receipt completed");
        DeferredPublicationTestAccess::driveFullTimerTick(e2);
        checkIdle(e2.pendingPublishPinCountForTest() == 0
                      && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e2).pendingCount == 0
                      && e2.idlePublishAttemptCompletedCountForTest() == attemptBefore + 1,
                  "T69 EnqueuedNew drain completes Pending and increments attemptCompleted");

        h2.stop();
    }

    // ===== Part 2b: RejectedDeferredStale (fresh harness for deterministic deferral) =====
    {
        AudioEngineHarness hStale;
        if (!hStale.start(48000.0, 512))
        {
            checkIdle(false, "T69 stale harness started");
            return;
        }
        AudioEngine& es = hStale.engine();
        stabilizeEngine(es);
        DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(es);
        setActiveBaselineForTest(es, 650);
        checkIdle(createDeferredRequest(es), "T69 stale deferred request prepared");
        DeferredPublicationTestAccess::bumpRebuildGeneration(es);
        const auto onBeforeStale = es.dspCrossfadeTelemetry().idlePublishOnCompletion;
        const auto stale = DeferredPublicationTestAccess::runTimerIdleWrapperForTest(
            es, DeferredPublicationTestAccess::sampleTimerWorldViewForTest(es));
        checkIdle(stale.outcome == Outcome::RejectedDeferredStale && stale.sequenceId == 0
                      && es.dspCrossfadeTelemetry().idlePublishOnCompletion == onBeforeStale,
                  "T69 RejectedDeferredStale outcome leaves counters unchanged");
        hStale.stop();
    }

    // ===== Part 3: wrapper EnqueuedNewBindRejected =====
    {
        AudioEngineHarness h3;
        if (!h3.start(48000.0, 512))
        {
            checkIdle(false, "T69 bind-reject harness started");
            return;
        }
        AudioEngine& e3 = h3.engine();
        stabilizeEngine(e3);
        DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e3);
        setActiveBaselineForTest(e3, 700);
        checkIdle(createDeferredRequest(e3), "T69 bind-reject deferred prepared");
        Phase2FailureCtx ctx;
        ctx.engine = &e3;
        ctx.expectedThread = std::this_thread::get_id();
        convo::publishAtomic(ctx.armed, true, std::memory_order_release);
        e3.setPublishProducerLeaseHookForTest(&terminalDiscardPhase2Hook, &ctx);
        const auto view3 = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e3);
        const auto onBeforeBindRej = e3.dspCrossfadeTelemetry().idlePublishOnCompletion;
        const auto attemptBeforeBindRej = e3.idlePublishAttemptCompletedCountForTest();
        const auto bindRej = DeferredPublicationTestAccess::runTimerIdleWrapperForTest(e3, view3);
        convo::publishAtomic(ctx.armed, false, std::memory_order_release);
        e3.setPublishProducerLeaseHookForTest(nullptr, nullptr);
        checkIdle(bindRej.outcome == Outcome::EnqueuedNewBindRejected && bindRej.sequenceId != 0
                      && e3.dspCrossfadeTelemetry().idlePublishOnCompletion == onBeforeBindRej + 1
                      && e3.idlePublishAttemptCompletedCountForTest() == attemptBeforeBindRej
                      && e3.pendingPublishPinCountForTest() == 1,
                  "T69 EnqueuedNewBindRejected wrapper telemetry and Pin ownership");
        checkIdle(waitMs(15000, [&] {
                      return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e3, bindRej.sequenceId);
                  }),
                  "T69 bind-reject receipt completed");
        DeferredPublicationTestAccess::driveFullTimerTick(e3);
        checkIdle(e3.pendingPublishPinCountForTest() == 0
                      && e3.idlePublishAttemptCompletedCountForTest() == attemptBeforeBindRej,
                  "T69 bind-reject Pin released by receipt without attemptCompleted increment");
        h3.stop();
    }
}

// ============================================================================
// PR-3 / R5 T26: bind 後の即時 Receipt 再確認（全ロック外・best-effort）
// ============================================================================
struct GateHoldCtx {
    AudioEngine* engine = nullptr;
    std::mutex m;
    std::condition_variable cv;
    std::atomic<bool> request { false };
    std::atomic<bool> held { false };
    std::atomic<bool> release { false };
};

void gateHolderThread(GateHoldCtx* ctx)
{
    if (ctx == nullptr || ctx->engine == nullptr)
        return;
    std::unique_lock<std::mutex> lk(ctx->m);
    ctx->cv.wait(lk, [&] { return ctx->request.load(std::memory_order_acquire); });
    lk.unlock();
    DeferredPublicationTestAccess::lockIdlePublishDrainGateForTest(*ctx->engine);
    lk.lock();
    ctx->held.store(true, std::memory_order_release);
    ctx->cv.notify_all();
    ctx->cv.wait(lk, [&] { return ctx->release.load(std::memory_order_acquire); });
    lk.unlock();
    DeferredPublicationTestAccess::unlockIdlePublishDrainGateForTest(*ctx->engine);
}

struct AfterBindHookCtx {
    enum class Mode {
        RecordOnly,
        WaitReceiptDrain,
        WaitReceiptReserveOther,
        WaitReceiptLockGate
    };

    AudioEngine* engine = nullptr;
    std::thread::id expectedThread {};
    Mode mode = Mode::RecordOnly;
    GateHoldCtx* gate = nullptr;
    std::atomic<int> calls { 0 };
    std::atomic<Seq> observedSeq { 0 };
    std::atomic<bool> receiptReady { false };
    std::atomic<std::size_t> drainResult { 999 };
    std::atomic<bool> otherReserved { false };
};

void afterBindHook(void* raw, AudioEngine& e, std::uint64_t seq)
{
    auto* c = static_cast<AfterBindHookCtx*>(raw);
    if (c == nullptr || c->engine != &e
        || std::this_thread::get_id() != c->expectedThread)
        return;
    c->calls.fetch_add(1, std::memory_order_acq_rel);
    c->observedSeq.store(seq, std::memory_order_release);
    if (c->mode == AfterBindHookCtx::Mode::RecordOnly)
        return;

    const bool ready = waitMs(15000, [&] {
        return DeferredPublicationTestAccess::publishReceiptCompletedForTest(
            e, static_cast<Seq>(seq));
    });
    c->receiptReady.store(ready, std::memory_order_release);
    if (!ready)
        return;

    if (c->mode == AfterBindHookCtx::Mode::WaitReceiptDrain)
    {
        c->drainResult.store(
            DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e),
            std::memory_order_release);
    }
    else if (c->mode == AfterBindHookCtx::Mode::WaitReceiptReserveOther)
    {
        const auto reserved = DeferredPublicationTestAccess::reserveIdlePublishAttemptForTest(
            e, AudioEngine::IdlePublishAttemptKey {
                   AudioEngine::IdlePublishAttemptKeyKind::ActiveBaseline, 990 });
        c->otherReserved.store(reserved.reserved(), std::memory_order_release);
    }
    else if (c->mode == AfterBindHookCtx::Mode::WaitReceiptLockGate
             && c->gate != nullptr)
    {
        std::unique_lock<std::mutex> lk(c->gate->m);
        c->gate->request.store(true, std::memory_order_release);
        c->gate->cv.notify_all();
        c->gate->cv.wait(lk, [&] { return c->gate->held.load(std::memory_order_acquire); });
    }
}

void testT26ReceiptIncompleteDefersToTimer()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T26 incomplete harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    setActiveBaselineForTest(e, 900);
    const auto pinsBefore = e.pendingPublishPinCountersForTest();
    const auto attemptBefore = e.idlePublishAttemptCompletedCountForTest();

    ScopedReceiptGate receiptGate;
    AfterBindHookCtx ctx;
    ctx.engine = &e;
    ctx.expectedThread = std::this_thread::get_id();
    ctx.mode = AfterBindHookCtx::Mode::RecordOnly;
    convo::IdlePublishAttemptTestSeam::setAfterBindBeforeReceiptRecheckHook(&afterBindHook, &ctx);
    const auto result = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    convo::IdlePublishAttemptTestSeam::clearAfterBindBeforeReceiptRecheckHook();
    const bool gateTimedOut = receiptGate.timedOut();

    checkIdle(result.outcome == Outcome::EnqueuedNew && result.sequenceId != 0,
              "T26 receipt-incomplete helper EnqueuedNew");
    checkIdle(ctx.calls.load(std::memory_order_acquire) == 1
                  && ctx.observedSeq.load(std::memory_order_acquire) == result.sequenceId,
              "T26 after-bind hook fires once before recheck");
    checkIdle(!gateTimedOut, "T26 receipt-incomplete gate did not time out");
    const auto snapBefore = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapBefore.pendingCount == 1
                  && snapBefore.entries[0].publishSequence == result.sequenceId
                  && e.pendingPublishPinCountForTest() == 1
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsBefore.releasedByReceipt
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore,
              "T26 receipt-incomplete leaves Pending/Pin for next drain");

    receiptGate.releaseAndClear();
    checkIdle(waitMs(15000, [&] {
                  return DeferredPublicationTestAccess::publishReceiptCompletedForTest(
                      e, result.sequenceId);
              }),
              "T26 receipt-incomplete receipt later completes");
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    checkIdle(e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsBefore.releasedByReceipt + 1
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore + 1
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).pendingCount == 0,
              "T26 receipt-incomplete next drain completes once");
    h.stop();
}

void testT26GateConflictDefersPinRelease()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T26 gate-conflict harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    setActiveBaselineForTest(e, 901);
    const auto pinsBefore = e.pendingPublishPinCountersForTest();
    const auto attemptBefore = e.idlePublishAttemptCompletedCountForTest();

    GateHoldCtx gate;
    gate.engine = &e;
    std::thread holder(gateHolderThread, &gate);

    AfterBindHookCtx ctx;
    ctx.engine = &e;
    ctx.expectedThread = std::this_thread::get_id();
    ctx.mode = AfterBindHookCtx::Mode::WaitReceiptLockGate;
    ctx.gate = &gate;
    convo::IdlePublishAttemptTestSeam::setAfterBindBeforeReceiptRecheckHook(&afterBindHook, &ctx);
    const auto result = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    convo::IdlePublishAttemptTestSeam::clearAfterBindBeforeReceiptRecheckHook();

    {
        std::lock_guard<std::mutex> lk(gate.m);
        gate.request.store(true, std::memory_order_release);
        gate.release.store(true, std::memory_order_release);
    }
    gate.cv.notify_all();
    holder.join();

    checkIdle(result.outcome == Outcome::EnqueuedNew && result.sequenceId != 0,
              "T26 gate-conflict helper EnqueuedNew");
    checkIdle(ctx.calls.load(std::memory_order_acquire) == 1
                  && ctx.receiptReady.load(std::memory_order_acquire),
              "T26 gate-conflict receives Receipt before Guard attempt");
    const auto snap = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snap.pendingCount == 0 && snap.reservedCount == 0
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore + 1
                  && e.pendingPublishPinCountForTest() == 1
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsBefore.releasedByReceipt,
              "T26 gate-conflict completes Attempt but leaves Pin for next drain");
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    checkIdle(e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsBefore.releasedByReceipt + 1
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore + 1,
              "T26 gate-conflict next drain releases Pin once");
    h.stop();
}

void testT26OtherReservedDefersPinRelease()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T26 other-reserved harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    setActiveBaselineForTest(e, 902);
    const auto pinsBefore = e.pendingPublishPinCountersForTest();
    const auto attemptBefore = e.idlePublishAttemptCompletedCountForTest();

    AfterBindHookCtx ctx;
    ctx.engine = &e;
    ctx.expectedThread = std::this_thread::get_id();
    ctx.mode = AfterBindHookCtx::Mode::WaitReceiptReserveOther;
    convo::IdlePublishAttemptTestSeam::setAfterBindBeforeReceiptRecheckHook(&afterBindHook, &ctx);
    const auto result = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    convo::IdlePublishAttemptTestSeam::clearAfterBindBeforeReceiptRecheckHook();

    checkIdle(result.outcome == Outcome::EnqueuedNew && result.sequenceId != 0,
              "T26 other-Reserved helper EnqueuedNew");
    checkIdle(ctx.calls.load(std::memory_order_acquire) == 1
                  && ctx.receiptReady.load(std::memory_order_acquire)
                  && ctx.otherReserved.load(std::memory_order_acquire),
              "T26 other-Reserved hook completes Receipt and creates a Reserve");
    const auto snap = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snap.reservedCount == 1 && snap.pendingCount == 0
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore + 1
                  && e.pendingPublishPinCountForTest() == 1
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsBefore.releasedByReceipt,
              "T26 other-Reserved completes Attempt and defers Pin release");
    DeferredPublicationTestAccess::cancelReservedIdlePublishAttemptsForTest(e);
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    checkIdle(e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsBefore.releasedByReceipt + 1
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore + 1,
              "T26 other-Reserved next drain releases Pin once");
    h.stop();
}

void testT26ConcurrentDrainBeforeRecheckIdempotent()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T26 concurrent-drain harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    setActiveBaselineForTest(e, 903);
    const auto pinsBefore = e.pendingPublishPinCountersForTest();
    const auto attemptBefore = e.idlePublishAttemptCompletedCountForTest();

    AfterBindHookCtx ctx;
    ctx.engine = &e;
    ctx.expectedThread = std::this_thread::get_id();
    ctx.mode = AfterBindHookCtx::Mode::WaitReceiptDrain;
    convo::IdlePublishAttemptTestSeam::setAfterBindBeforeReceiptRecheckHook(&afterBindHook, &ctx);
    const auto result = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    convo::IdlePublishAttemptTestSeam::clearAfterBindBeforeReceiptRecheckHook();

    checkIdle(result.outcome == Outcome::EnqueuedNew && result.sequenceId != 0,
              "T26 concurrent-drain helper EnqueuedNew");
    checkIdle(ctx.calls.load(std::memory_order_acquire) == 1
                  && ctx.receiptReady.load(std::memory_order_acquire)
                  && ctx.drainResult.load(std::memory_order_acquire) == 1,
              "T26 concurrent drain completes own Pending/Pin before helper recheck");
    const auto snap = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snap.pendingCount == 0 && snap.reservedCount == 0
                  && e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsBefore.releasedByReceipt + 1
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore + 1,
              "T26 immediate recheck after concurrent drain is idempotent");
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    checkIdle(e.pendingPublishPinCountersForTest().releasedByReceipt
                      == pinsBefore.releasedByReceipt + 1
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore + 1,
              "T26 concurrent-drain tick adds no double completion/release");
    h.stop();
}

// ============================================================================
// PR-3 / D-PR3-11 / T26: EnqueuedNewBindRejected は即時 Receipt 再確認の対象外。
// Receipt が bind 拒否前に完了していても、Attempt 完了通知と Pin 即時解放を行わない。
// ============================================================================
struct BindRejectReceiptHookCtx {
    AudioEngine* engine = nullptr;
    std::thread::id expectedThread {};
    std::atomic<int> calls { 0 };
    std::atomic<Seq> observedSeq { 0 };
    std::atomic<bool> receiptReady { false };
};

void bindRejectReceiptPhase2Hook(void* raw, int phase)
{
    auto* c = static_cast<BindRejectReceiptHookCtx*>(raw);
    if (c == nullptr || c->engine == nullptr || phase != 2
        || std::this_thread::get_id() != c->expectedThread)
        return;
    c->calls.fetch_add(1, std::memory_order_acq_rel);
    const Seq seq = DeferredPublicationTestAccess::publicationSequenceCounterForTest(*c->engine);
    c->observedSeq.store(seq, std::memory_order_release);
    const bool ready = waitMs(15000, [&] {
        return DeferredPublicationTestAccess::publishReceiptCompletedForTest(*c->engine, seq);
    });
    c->receiptReady.store(ready, std::memory_order_release);
    DeferredPublicationTestAccess::cancelReservedIdlePublishAttemptsForTest(*c->engine);
}

void testT26BindRejectedExcludedFromImmediateRecheck()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "T26 bind-rejected harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    setActiveBaselineForTest(e, 0x261);
    const auto pinsBefore = e.pendingPublishPinCountersForTest();
    const auto attemptBefore = e.idlePublishAttemptCompletedCountForTest();

    BindRejectReceiptHookCtx ctx;
    ctx.engine = &e;
    ctx.expectedThread = std::this_thread::get_id();
    e.setPublishProducerLeaseHookForTest(&bindRejectReceiptPhase2Hook, &ctx);
    const auto result = DeferredPublicationTestAccess::runTimerIdleHelperResultForTest(e);
    e.setPublishProducerLeaseHookForTest(nullptr, nullptr);

    checkIdle(ctx.calls.load(std::memory_order_acquire) == 1,
              "T26 bind-rejected phase2 hook fired once");
    checkIdle(result.outcome == Outcome::EnqueuedNewBindRejected && result.sequenceId != 0,
              "T26 bind-rejected helper returns EnqueuedNewBindRejected");
    checkIdle(ctx.observedSeq.load(std::memory_order_acquire) == result.sequenceId
                  && ctx.receiptReady.load(std::memory_order_acquire),
              "T26 bind-rejected receipt completed before helper returned");
    checkIdle(e.idlePublishAttemptCompletedCountForTest() == attemptBefore
                  && e.pendingPublishPinCountForTest() == 1
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsBefore.releasedByReceipt
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0,
              "T26 bind-rejected skips immediate completion/drain; Pin retained until next tick");
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    checkIdle(e.pendingPublishPinCountForTest() == 0
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsBefore.releasedByReceipt + 1
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore,
              "T26 bind-rejected next tick releases Pin once without Attempt completion");
    h.stop();
}

// ============================================================================
// PR-3 / R5 T17 / T22 / U-09: requiredSequence 暫定契約
// ============================================================================
struct IdleCompetitorHookCtx {
    AudioEngine* engine = nullptr;
    std::thread::id expectedThread {};
    std::atomic<bool> ran { false };
    std::atomic<bool> competitorOk { false };
    std::atomic<Seq> competitorSeq { 0 };
    std::unique_ptr<ScopedReceiptGate> receiptGate;
};

void idleCompetitorCommitHook(void* raw, int path)
{
    auto* c = static_cast<IdleCompetitorHookCtx*>(raw);
    if (c == nullptr || c->engine == nullptr || path != 1
        || std::this_thread::get_id() != c->expectedThread)
        return;
    c->ran.store(true, std::memory_order_release);
    AudioEngine& e = *c->engine;
    const auto* world = e.observePublishedWorld();
    auto* current = (world != nullptr)
        ? static_cast<AudioEngine::DSPCore*>(world->engine.current)
        : nullptr;
    const auto activeHandle = e.dspHandleRuntime().getActiveRuntimeDSPHandle();
    if (current == nullptr || activeHandle.isNull())
        return;
    auto lease = e.acquirePublishProducerLease();
    if (!lease.active())
        return;
    convo::RuntimeBuilder builder(e);
    auto newer = builder.buildRuntimePublishWorld(
        lease, current, nullptr, convo::TransitionPolicy::SmoothOnly, 0.0, false);
    if (!newer)
    {
        lease.release();
        return;
    }
    const Seq competitorSeq = newer->publication.sequenceId;
    const auto result = e.commitRuntimePublication(
        std::move(lease), std::move(newer),
        AudioEngine::RegistrationContext::alreadyRegistered(activeHandle),
        convo::isr::DSPHandle::null(), 0, false);
    c->competitorSeq.store(competitorSeq, std::memory_order_release);
    const bool ok = result.stage == convo::PublishStageResult::Success
                 && result.commitConfirmed;
    c->competitorOk.store(ok, std::memory_order_release);
    if (ok)
        c->receiptGate = std::make_unique<ScopedReceiptGate>();
}

void testR5T17InactiveSameWorldPropagation()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "R5 T17 harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    DeferredPublicationTestAccess::setIdlePublishBaselineFrozenForTest(e, false);
    DeferredPublicationTestAccess::setIdlePublishBaselinesForTest(
        e, AudioEngine::IdlePublishAttemptBaseline {}, AudioEngine::IdlePublishWakeBaseline {});
    ScopedDeferredRequestHold deferredHold(e);
    checkIdle(deferredHold.waitUntilLive(), "R5 T17 inactive deferred prepared");
    const auto fixedView = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    const auto pinsBefore = e.pendingPublishPinCountersForTest();
    const auto onBefore = e.dspCrossfadeTelemetry().idlePublishOnCompletion;
    const auto attemptBefore = e.idlePublishAttemptCompletedCountForTest();

    auto* e1 = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x5100));
    auto* e2 = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x5200));
    checkIdle(DeferredPublicationTestAccess::registerPendingDspRetireForTest(
                  e, e1, {}, 0x5101ULL, 0),
              "R5 T17 E1(req0) registered before S1");
    ScopedReceiptGate s1Gate;
    const auto s1 = runWrapperWithLiveDeferred(e, fixedView, deferredHold);
    const bool s1GateTimedOut = s1Gate.timedOut();
    checkIdle(s1.outcome == Outcome::EnqueuedNew && s1.sequenceId != 0,
              "R5 T17 S1 EnqueuedNew on inactive baseline");
    checkIdle(e.dspCrossfadeTelemetry().idlePublishOnCompletion == onBefore + 1,
              "R5 T17 S1 onCompletion +1");
    const Seq s1Seq = s1.sequenceId;
    checkIdle(DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 0).requiredSequence == s1Seq,
              "R5 T17 S1 EnqueuedNew propagates S1 to E1(req0)");
    const auto snapKey = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    checkIdle(snapKey.pendingCount == 1
                  && snapKey.entries[0].key
                         == AudioEngine::IdlePublishAttemptKey {
                                AudioEngine::IdlePublishAttemptKeyKind::InactiveWorld,
                                static_cast<std::uint64_t>(fixedView.publicationSequenceId) },
              "R5 T17 baseline inactive uses InactiveWorld(W) key");

    checkIdle(DeferredPublicationTestAccess::registerPendingDspRetireForTest(
                  e, e2, {}, 0x5201ULL, 0),
              "R5 T17 E2(req0) registered after S1 EnqueuedNew and before duplicate");
    checkIdle(DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 0).dsp == e1
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 1).dsp == e2
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 1).requiredSequence == 0,
              "R5 T17/T22 E1 then E2 registration order preserved, E2 still req0");

    checkIdle(deferredHold.waitUntilLive(), "R5 T17 duplicate deferred precondition");
    const auto dup = runWrapperWithLiveDeferred(e, fixedView, deferredHold);
    checkIdle(dup.outcome == Outcome::AlreadyPendingInactiveWorld
                  && dup.sequenceId == s1Seq,
              "R5 T17 S1 duplicate returns existing S1 seq");
    checkIdle(e.dspCrossfadeTelemetry().idlePublishOnCompletion == onBefore + 1
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 0).requiredSequence == s1Seq
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 1).requiredSequence == 0,
              "R5 T17 S1 duplicate does not propagate S1 to E2 and preserves E1");
    checkIdle(!s1GateTimedOut, "R5 T17 S1 receipt gate did not time out");
    s1Gate.releaseAndClear();

    checkIdle(waitMs(15000, [&] {
                  return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, s1Seq);
              }),
              "R5 T17 S1 Receipt completed");
    const auto drain1 = DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e);
    checkIdle(drain1 == 1
                  && e.pendingPublishPinCountForTest() == 0
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore + 1
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsBefore.releasedByReceipt + 1
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0,
              "R5 T17 S1 drain removes Attempt and releases Pin once before S2");

    checkIdle(deferredHold.waitUntilLive(), "R5 T17 S2 deferred precondition");
    const auto s2 = runWrapperWithLiveDeferred(e, fixedView, deferredHold);
    checkIdle(s2.outcome == Outcome::EnqueuedNew && s2.sequenceId > s1Seq,
              "R5 T17 S2 EnqueuedNew for same inactive W after S1 completion");
    checkIdle(e.dspCrossfadeTelemetry().idlePublishOnCompletion == onBefore + 2
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 0).requiredSequence == s1Seq
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 1).requiredSequence == s2.sequenceId,
              "R5 T17 S2 propagates S2 to E2(req0), preserves E1(S1)");
    checkIdle(waitMs(15000, [&] {
                  return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, s2.sequenceId);
              }),
              "R5 T17 S2 Receipt completed");
    (void) DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e);
    DeferredPublicationTestAccess::clearPendingDspRetiresForTest(e);
    h.stop();
}

void testR5T17S1CommitFailureAuxiliary()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "R5 T17 commit-failure harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    DeferredPublicationTestAccess::setIdlePublishBaselineFrozenForTest(e, false);
    DeferredPublicationTestAccess::setIdlePublishBaselinesForTest(
        e, AudioEngine::IdlePublishAttemptBaseline {}, AudioEngine::IdlePublishWakeBaseline {});
    ScopedDeferredRequestHold deferredHold(e);
    checkIdle(deferredHold.waitUntilLive(), "R5 T17 failure deferred prepared");
    const auto fixedView = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    const auto pinsBefore = e.pendingPublishPinCountersForTest();
    const auto onBefore = e.dspCrossfadeTelemetry().idlePublishOnCompletion;
    const auto attemptBefore = e.idlePublishAttemptCompletedCountForTest();
    const auto staleBefore = e.staleIdleBasisRejectCountForTest();

    auto* e1 = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x5300));
    auto* e2 = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x5400));
    checkIdle(DeferredPublicationTestAccess::registerPendingDspRetireForTest(
                  e, e1, {}, 0x5301ULL, 0),
              "R5 T17 failure E1(req0) registered before S1");
    IdleCompetitorHookCtx competitor;
    competitor.engine = &e;
    competitor.expectedThread = std::this_thread::get_id();
    e.setIdlePublishBeforeBuildHookForTest(&idleCompetitorCommitHook, &competitor);
    const auto s1 = runWrapperWithLiveDeferred(e, fixedView, deferredHold);
    e.setIdlePublishBeforeBuildHookForTest(nullptr, nullptr);
    const bool competitorOk = competitor.competitorOk.load(std::memory_order_acquire);
    const Seq competitorSeq = competitor.competitorSeq.load(std::memory_order_acquire);

    checkIdle(competitor.ran.load(std::memory_order_acquire) && competitorOk,
              "R5 T17 S1 commit-failure: competitor Publisher committed first");
    checkIdle(s1.outcome == Outcome::EnqueuedNew && s1.sequenceId > competitorSeq,
              "R5 T17 S1 EnqueuedNew before later stale-basis commit failure");
    const Seq s1Seq = s1.sequenceId;
    checkIdle(competitor.receiptGate != nullptr,
              "R5 T17 S1 commit-failure: S1 Receipt gate armed after competitor");
    if (competitor.receiptGate == nullptr)
    {
        DeferredPublicationTestAccess::clearPendingDspRetiresForTest(e);
        h.stop();
        return;
    }
    checkIdle(DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 0).requiredSequence == s1Seq,
              "R5 T17 failure S1 EnqueuedNew propagates S1 to E1");
    checkIdle(DeferredPublicationTestAccess::registerPendingDspRetireForTest(
                  e, e2, {}, 0x5401ULL, 0),
              "R5 T17 failure E2(req0) registered after S1 before duplicate");

    checkIdle(deferredHold.waitUntilLive(), "R5 T17 failure duplicate deferred precondition");
    const auto dupFail = runWrapperWithLiveDeferred(e, fixedView, deferredHold);
    checkIdle(dupFail.outcome == Outcome::AlreadyPendingInactiveWorld
                  && dupFail.sequenceId == s1Seq
                  && e.dspCrossfadeTelemetry().idlePublishOnCompletion == onBefore + 1
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 1).requiredSequence == 0,
              "R5 T17 failure S1 duplicate does not propagate to E2");
    competitor.receiptGate->releaseAndClear();
    competitor.receiptGate.reset();

    checkIdle(waitMs(15000, [&] {
                  return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, s1Seq);
              }),
              "R5 T17 failure S1 Receipt completed despite commit failure");
    checkIdle(waitMs(15000, [&] {
                  return e.staleIdleBasisRejectCountForTest() > staleBefore;
              }),
              "R5 T17 failure S1 commit rejected by staleIdleBasis");
    const auto drain1 = DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e);
    checkIdle(drain1 == 1
                  && e.pendingPublishPinCountersForTest().releasedByReceipt
                         == pinsBefore.releasedByReceipt + 1
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore + 1
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0,
              "R5 T17 failure S1 receipt drains Attempt/Pin once");
    checkIdle(DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 0).requiredSequence == s1Seq
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 1).requiredSequence == 0,
              "R5 T17 failure preserves E1(S1) and E2(req0) after S1 drain");

    checkIdle(deferredHold.waitUntilLive(), "R5 T17 failure S2 deferred precondition");
    const auto s2 = runWrapperWithLiveDeferred(e, fixedView, deferredHold);
    checkIdle(s2.outcome == Outcome::EnqueuedNew && s2.sequenceId > s1Seq
                  && e.dspCrossfadeTelemetry().idlePublishOnCompletion == onBefore + 2,
              "R5 T17 failure S2 EnqueuedNew after failed S1");
    checkIdle(DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 0).requiredSequence == s1Seq
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 1).requiredSequence == s2.sequenceId,
              "R5 T17 failure S2 propagates S2 to E2(req0), preserves E1(S1)");
    checkIdle(waitMs(15000, [&] {
                  return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, s2.sequenceId);
              }),
              "R5 T17 failure S2 Receipt completed");
    (void) DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e);
    DeferredPublicationTestAccess::clearPendingDspRetiresForTest(e);
    h.stop();
}

void testR5T22EntryOrderAndNonzeroInvariant()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "R5 T22 harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    setActiveBaselineForTest(e, 0x220);
    ScopedDeferredRequestHold deferredHold(e);
    checkIdle(deferredHold.waitUntilLive(), "R5 T22 deferred prepared");
    const auto view = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    const auto onBefore = e.dspCrossfadeTelemetry().idlePublishOnCompletion;
    DeferredPublicationTestAccess::seedPendingDspCompletionRetireForTest(e, 0x5599ULL);

    auto* e1 = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x5500));
    auto* e2 = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x5600));
    auto* e3 = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x5700));
    checkIdle(DeferredPublicationTestAccess::registerPendingDspRetireForTest(
                  e, e1, {}, 0x5501ULL, 0),
              "R5 T22 E1(req0) registered before S1");
    ScopedReceiptGate s1Gate;
    const auto s1 = runWrapperWithLiveDeferred(e, view, deferredHold);
    checkIdle(s1.outcome == Outcome::EnqueuedNew && s1.sequenceId != 0,
              "R5 T22 S1 EnqueuedNew");
    const Seq s1Seq = s1.sequenceId;
    checkIdle(DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 0).requiredSequence == s1Seq,
              "R5 T22 E1 receives S1");
    checkIdle(DeferredPublicationTestAccess::pendingDspCompletionRetireRequiredSequenceForTest(e) == s1Seq,
              "R5 T22 S1 EnqueuedNew propagates S1 to pendingDspCompletionRetire");

    checkIdle(DeferredPublicationTestAccess::registerPendingDspRetireForTest(
                  e, e2, {}, 0x5601ULL, 0),
              "R5 T22 E2(req0) registered after S1");
    checkIdle(DeferredPublicationTestAccess::registerPendingDspRetireForTest(
                  e, e3, {}, 0x5701ULL, 0x7777ULL),
              "R5 T22 E3(nonzero) registered after S1");
    checkIdle(DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 0).dsp == e1
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 1).dsp == e2
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 2).dsp == e3,
              "R5 T22 E1/E2/E3 registration order preserved");
    // duplicate 時に latch が req0 でも非伝播（伝播対象は EnqueuedNew/BindRejected のみ）。
    DeferredPublicationTestAccess::seedPendingDspCompletionRetireForTest(e, 0x55AAULL);
    checkIdle(deferredHold.waitUntilLive(), "R5 T22 duplicate deferred precondition");
    const auto dup = runWrapperWithLiveDeferred(e, view, deferredHold);
    checkIdle(dup.outcome == Outcome::AlreadyPendingBaseline && dup.sequenceId == s1Seq
                  && e.dspCrossfadeTelemetry().idlePublishOnCompletion == onBefore + 1
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 0).requiredSequence == s1Seq
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 1).requiredSequence == 0
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 2).requiredSequence == 0x7777ULL
                  && DeferredPublicationTestAccess::pendingDspCompletionRetireRequiredSequenceForTest(e) == 0,
              "R5 T22 duplicate non-propagates to latch; existing nonzero E3 unchanged");
    s1Gate.releaseAndClear();
    checkIdle(waitMs(15000, [&] {
                  return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, s1Seq);
              }),
              "R5 T22 S1 Receipt completed");
    (void) DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e);
    checkIdle(DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 1).requiredSequence == 0,
              "R5 T22 drain does not alter req0 E2");
    // 既存の非ゼロ latch は次の EnqueuedNew でも上書きしない。
    DeferredPublicationTestAccess::seedPendingDspCompletionRetireForTest(e, 0x55BBULL, 0x8888ULL);

    checkIdle(deferredHold.waitUntilLive(), "R5 T22 S2 deferred precondition");
    const auto s2 = runWrapperWithLiveDeferred(e, view, deferredHold);
    checkIdle(s2.outcome == Outcome::EnqueuedNew && s2.sequenceId > s1Seq
                  && e.dspCrossfadeTelemetry().idlePublishOnCompletion == onBefore + 2,
              "R5 T22 S2 EnqueuedNew");
    checkIdle(DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 0).requiredSequence == s1Seq
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 1).requiredSequence == s2.sequenceId
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 2).requiredSequence == 0x7777ULL
                  && DeferredPublicationTestAccess::pendingDspCompletionRetireRequiredSequenceForTest(e) == 0x8888ULL,
              "R5 T22 S2 updates only req0 E2; E1(S1), E3(nonzero), latch non-zero invariant");
    checkIdle(waitMs(15000, [&] {
                  return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, s2.sequenceId);
              }),
              "R5 T22 S2 Receipt completed");
    (void) DeferredPublicationTestAccess::invokeDrainCompletedPinsGuardedForTest(e);
    DeferredPublicationTestAccess::clearPendingDspCompletionRetireForTest(e);
    DeferredPublicationTestAccess::clearPendingDspRetiresForTest(e);
    h.stop();
}

void testR5U09FailureNonPropagation()
{
    AudioEngineHarness h;
    checkIdle(h.start(48000.0, 512), "R5 U09 failure harness started");
    AudioEngine& e = h.engine();
    stabilizeEngine(e);
    DeferredPublicationTestAccess::clearIdlePublishAttemptsForTest(e);
    setActiveBaselineForTest(e, 0x240);
    ScopedDeferredRequestHold deferredHold(e);
    checkIdle(deferredHold.waitUntilLive(), "R5 U09 failure deferred prepared");
    const auto view = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    const auto onBefore = e.dspCrossfadeTelemetry().idlePublishOnCompletion;
    const auto attemptBefore = e.idlePublishAttemptCompletedCountForTest();
    DeferredPublicationTestAccess::seedPendingDspCompletionRetireForTest(e, 0x5801ULL);
    auto* e1 = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x5800));
    checkIdle(DeferredPublicationTestAccess::registerPendingDspRetireForTest(
                  e, e1, {}, 0x5801ULL, 0),
              "R5 U09 failure req0 retire entry registered");

    auto heldLease = e.acquirePublishProducerLease();
    checkIdle(heldLease.active(), "R5 U09 failure holds Producer Lease");
    const auto rejected = runWrapperWithLiveDeferred(e, view, deferredHold);
    heldLease.release();
    checkIdle(rejected.outcome == Outcome::RejectedLeaseUnavailable && rejected.sequenceId == 0,
              "R5 U09 failure wrapper returns RejectedLeaseUnavailable");
    checkIdle(e.dspCrossfadeTelemetry().idlePublishOnCompletion == onBefore
                  && e.idlePublishAttemptCompletedCountForTest() == attemptBefore
                  && DeferredPublicationTestAccess::pendingDspCompletionRetireRequiredSequenceForTest(e) == 0
                  && DeferredPublicationTestAccess::pendingDspRetireEntryForTest(e, 0).requiredSequence == 0
                  && e.pendingPublishPinCountForTest() == 0
                  && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).occupiedCount == 0,
              "R5 U09 failure does not propagate requiredSequence or change telemetry");
    DeferredPublicationTestAccess::clearPendingDspCompletionRetireForTest(e);
    DeferredPublicationTestAccess::clearPendingDspRetiresForTest(e);
    h.stop();
}

#endif // CONVOPEQ_ENABLE_TEST_HOOKS

} // namespace

int runIdlePublishAttemptHarnessTests()
{
    std::printf("== PR-2 IdlePublishAttempt harness tests ==\n");
    g_idleFailures = 0;
    g_idleChecks = 0;

    testBaselineExhaustionSequence();
    testT28FinalizeContinuationOnAllocationFailure();
    testT20NormalPath1Publish();
    testT31NormalPublishPrepareNonInterference();

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    testT71_1ReservationBlockedDuringDrain();
    testT71_2DrainDoesNotCreateReservedAndBlockedHelper();
    testT71_3SameEngineSameThreadReentry();
    testT71_4EngineANestedAB();
    testT71_5OtherThreadTryLockFailure();
    testT71_6OwnerRegistrationAndDirectGateHolder();
    testT71_7EarlyReturnRestoration();
    testT71_9FailureDoesNotBlockNextDrain();
    testT66T71_8BeforeBuildHookReentry();
    testT66LeasePhase1AndPhase2Success();
    testT66LeasePhase2SuccessOnly();
    testT66LeasePhase2EnqueueFailure();
    testT66NormalDrainWithoutReserved();
    testT67ShutdownEntryAndReserveRace();
    testT63TerminalBindRejectedWrapper();
    testT64NonTerminalBindRejectedAndRetry();
    testT65ForcedPinOutcomeMappings();
    testT32ResourcePreservationMatrix();
    testT69OutcomeTelemetryCoverage();
    testT26ReceiptIncompleteDefersToTimer();
    testT26GateConflictDefersPinRelease();
    testT26OtherReservedDefersPinRelease();
    testT26ConcurrentDrainBeforeRecheckIdempotent();
    testT26BindRejectedExcludedFromImmediateRecheck();
    testR5T17InactiveSameWorldPropagation();
    testR5T17S1CommitFailureAuxiliary();
    testR5T22EntryOrderAndNonzeroInvariant();
    testR5U09FailureNonPropagation();
#else
    std::printf("  [SKIP] hook-dependent PR2-T63/T64/T66/T67/T69/T71 tests require CONVOPEQ_ENABLE_TEST_HOOKS=ON\n");
#endif

    std::printf("== PR-2 harness summary: checks=%d failures=%d ==\n",
                g_idleChecks, g_idleFailures);
    return g_idleFailures == 0 ? 0 : 1;
}
