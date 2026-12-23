// Issue328ReceiptOrderTests.cpp
// Issue #328 候補1A (2026-12-17 Owner 承認) 実 Producer 回帰テスト（test-only）
//
// 検証対象:
//   - Producer Lease による採番→build→Pin登録→Enqueue の直列化 (PL-1..PL-4)
//   - generation / worldId / publicationSequence の単調性
//   - Enqueue 順と Receipt 完了順の一致、low seq Pin の早期解放防止
//   - Enqueue 失敗時の Pin / handle / Registry / OwnerChannel / Lease cleanup
//   - 欠番 (discarded preliminary build 相当) と Receipt 待機契約
//   - Shutdown 中の Lease 保持 Producer と Shutdown の進行
//   - Timer basis 陳腐化の既存 staleIdleBasis 判定による棄却
//   - Orchestrator の Lease 待ち中に変化した Admission の再評価
//
// 実行: CONVOPEQ_ISSUE328_ONLY=1 で AudioEngineHarness を起動（opt-in）。
// 同期点は CONVOPEQ_ENABLE_TEST_HOOKS 限定の Phase 1 hook / Observer と
// 条件変数・atomic のみを使い、負荷依存 timing test は行わない。

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "AudioEngineHarness.h"
#include "DeferredPublicationTestAccess.h"
#include "IdlePublishAttemptTestSeam.h"
#include "audioengine/RuntimeBuilder.h"

namespace {

using Seq = convo::isr::PublicationSequenceId;

int g_issue328Failures = 0;
int g_issue328Observed = 0;

void check328(bool cond, const char* what)
{
    std::printf("  %s: %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond)
        ++g_issue328Failures;
}

void observed328(bool cond, const char* what)
{
    std::printf("  [OBSERVED %s] %s\n", cond ? "YES" : "NO ", what);
    if (cond)
        ++g_issue328Observed;
}

bool waitUntilMs(int timeoutMs, const std::function<bool()>& pred)
{
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::milliseconds(timeoutMs);
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (pred())
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return pred();
}

void stabilizeHarness(AudioEngine& e)
{
    // 背景 rebuild / prepare publish の完了を待つ（順序条件の生成ではない）。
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
    // 既存 idle publish の Pin を Timer tick で drain しておく。
    (void)waitUntilMs(3000, [&] {
        DeferredPublicationTestAccess::driveFullTimerTick(e);
        return e.pendingPublishPinCountForTest() == 0;
    });
}

// ============================================================================
// Test 1: Lease 境界の直列化、tuple 単調性、Enqueue 順 == 完了順
//   必須項目 1,2,3,4,5
// ============================================================================
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
struct LeaseOrderState {
    std::atomic<int> phase0Count { 0 };
    std::atomic<int> phase1Count { 0 };
    std::atomic<bool> aHeldReady { false };
    std::atomic<bool> releaseA { false };
    std::atomic<bool> bBeforeLock { false };
    std::atomic<bool> bAfterLock { false };
    std::atomic<bool> hookTimeout { false };
    std::atomic<Seq> aSeq { 0 };
    std::atomic<Seq> bSeq { 0 };
    std::atomic<std::uint64_t> aGen { 0 };
    std::atomic<std::uint64_t> aWorld { 0 };
    std::atomic<std::uint64_t> bGen { 0 };
    std::atomic<std::uint64_t> bWorld { 0 };
    std::atomic<bool> aOk { false };
    std::atomic<bool> bOk { false };
};

void leaseOrderHook(void* ctx, int phase)
{
    auto* s = static_cast<LeaseOrderState*>(ctx);
    if (s == nullptr)
        return;
    if (phase == 0)
    {
        s->phase0Count.fetch_add(1, std::memory_order_acq_rel);
        if (s->aHeldReady.load(std::memory_order_acquire))
            s->bBeforeLock.store(true, std::memory_order_release);
    }
    else if (phase == 1)
    {
        const int n = s->phase1Count.fetch_add(1, std::memory_order_acq_rel);
        if (n == 0)
        {
            s->aHeldReady.store(true, std::memory_order_release);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
            while (!s->releaseA.load(std::memory_order_acquire))
            {
                if (std::chrono::steady_clock::now() >= deadline)
                {
                    s->hookTimeout.store(true, std::memory_order_release);
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        else
        {
            s->bAfterLock.store(true, std::memory_order_release);
        }
    }
}

struct CompletionOrderState {
    std::mutex m;
    std::vector<Seq> order;
};

void completionObserver(void* ctx, Seq seq)
{
    auto* s = static_cast<CompletionOrderState*>(ctx);
    if (s == nullptr)
        return;
    std::lock_guard<std::mutex> lk(s->m);
    s->order.push_back(seq);
}

std::size_t completionIndex(CompletionOrderState& s, Seq seq)
{
    std::lock_guard<std::mutex> lk(s.m);
    for (std::size_t i = 0; i < s.order.size(); ++i)
        if (s.order[i] == seq)
            return i;
    return static_cast<std::size_t>(-1);
}

// ★ PR-2 / order-2 §2: deterministic barrier before receipt completion.
//   The CoordinatorLoop thread pauses before publishReceiptWaiter_.complete(seq),
//   so Test 2-A's duplicate call is guaranteed to run before seq1's receipt completes.
struct ReceiptGateState {
    std::mutex m;
    std::condition_variable cv;
    bool block = true;
    bool hookEntered = false;
    bool released = false;
    bool timedOut = false;
    Seq seq = 0;
};

void receiptGateHook(void* raw, std::uint64_t seq)
{
    auto* s = static_cast<ReceiptGateState*>(raw);
    if (s == nullptr)
        return;
    try
    {
        std::unique_lock<std::mutex> lk(s->m);
        s->seq = static_cast<Seq>(seq);
        s->hookEntered = true;
        s->cv.notify_all();
        const bool ok = s->cv.wait_for(lk, std::chrono::seconds(15),
                                       [&] { return !s->block; });
        if (!ok)
            s->timedOut = true;
        s->released = true;
        s->cv.notify_all();
    }
    catch (...)
    {
        s->timedOut = true;
    }
}

bool waitReceiptGate(ReceiptGateState& s, int timeoutMs, bool wantReleased)
{
    std::unique_lock<std::mutex> lk(s.m);
    return s.cv.wait_for(lk, std::chrono::milliseconds(timeoutMs), [&] {
        return wantReleased ? s.released
                            : (s.hookEntered && s.seq != 0);
    });
}

void releaseReceiptGate(ReceiptGateState& s)
{
    {
        std::lock_guard<std::mutex> lk(s.m);
        s.block = false;
    }
    s.cv.notify_all();
}

void testLeaseSerializationAndTupleMonotonicity()
{
    std::printf("== Issue #328 Test 1: Lease serialization / tuple / completion order ==\n");
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
    {
        check328(false, "T1 harness started");
        return;
    }
    AudioEngine& e = h.engine();
    stabilizeHarness(e);

    LeaseOrderState st;
    CompletionOrderState completion;
    e.setPublishReceiptObserverForTest(&completionObserver, &completion);
    e.setPublishProducerLeaseHookForTest(&leaseOrderHook, &st);

    auto producerBody = [&e, &st](bool isA) {
        auto lease = e.acquirePublishProducerLease();
        if (!lease.active())
            return;
        convo::RuntimeBuilder builder(e);
        auto world = builder.buildRuntimePublishWorld(
            lease, nullptr, nullptr, convo::TransitionPolicy::SmoothOnly, 0.0, false);
        if (!world)
        {
            lease.release();
            return;
        }
        const Seq seq = world->publication.sequenceId;
        const std::uint64_t gen = world->generation;
        const std::uint64_t wid = world->worldId;
        auto result = e.commitRuntimePublication(
            std::move(lease), std::move(world),
            AudioEngine::RegistrationContext::none(),
            convo::isr::DSPHandle::null());
        const bool ok = result.stage == convo::PublishStageResult::Success
            && result.ownership == AudioEngine::OwnershipDisposition::Transferred
            && result.commitConfirmed;
        if (isA)
        {
            st.aSeq.store(seq, std::memory_order_release);
            st.aGen.store(gen, std::memory_order_release);
            st.aWorld.store(wid, std::memory_order_release);
            st.aOk.store(ok, std::memory_order_release);
        }
        else
        {
            st.bSeq.store(seq, std::memory_order_release);
            st.bGen.store(gen, std::memory_order_release);
            st.bWorld.store(wid, std::memory_order_release);
            st.bOk.store(ok, std::memory_order_release);
        }
    };

    std::thread producerA([&] { producerBody(true); });
    const bool aHeld = waitUntilMs(15000, [&] { return st.aHeldReady.load(std::memory_order_acquire); });
    check328(aHeld, "T1 Producer A acquired Lease and paused inside Lease");

    std::thread producerB([&] { producerBody(false); });
    const bool bBefore = waitUntilMs(15000, [&] {
        return st.bBeforeLock.load(std::memory_order_acquire);
    });
    check328(bBefore, "T1 Producer B reached mutex wait (before-lock hook)");
    check328(!st.bAfterLock.load(std::memory_order_acquire),
             "T1 Producer B did not pass Lease acquisition while A held Lease");
    check328(st.bSeq.load(std::memory_order_acquire) == 0,
             "T1 Producer B has no sequence while blocked on Lease");

    st.releaseA.store(true, std::memory_order_release);
    producerA.join();
    producerB.join();
    e.setPublishProducerLeaseHookForTest(nullptr, nullptr);

    const Seq aSeq = st.aSeq.load(std::memory_order_acquire);
    const Seq bSeq = st.bSeq.load(std::memory_order_acquire);
    check328(!st.hookTimeout.load(std::memory_order_acquire), "T1 hook gate released without timeout");
    check328(st.aOk.load(std::memory_order_acquire), "T1 Producer A publish + commitConfirmed succeeded");
    check328(st.bOk.load(std::memory_order_acquire), "T1 Producer B publish + commitConfirmed succeeded");
    check328(aSeq != 0 && bSeq != 0 && aSeq < bSeq,
             "T1 A sequence < B sequence (Lease serialized numbering/enqueue)");
    check328(st.aGen.load() < st.bGen.load() && st.aWorld.load() < st.bWorld.load(),
             "T1 generation / worldId are monotonic in the same order as sequence");
    check328(st.bAfterLock.load(std::memory_order_acquire),
             "T1 Producer B acquired Lease only after A released it");

    const std::size_t aIdx = completionIndex(completion, aSeq);
    const std::size_t bIdx = completionIndex(completion, bSeq);
    check328(aIdx != static_cast<std::size_t>(-1) && bIdx != static_cast<std::size_t>(-1),
             "T1 completion observer recorded both sequences");
    check328(aIdx < bIdx, "T1 completion order == enqueue order (low before high)");
    check328(DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, aSeq)
                 && DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, bSeq),
             "T1 both low and high waitForPublishReceipt are true after completion");

    e.setPublishReceiptObserverForTest(nullptr, nullptr);
    observed328(aSeq < bSeq && aIdx < bIdx, "T1 serialized real Producer order observed");
    h.stop();
}

// ============================================================================
// Test 2: 実 Timer helper の連続 idle publish と Pin Registry 完了順
//   必須項目 4,5
// ============================================================================
void testRealTimerPinsCompletionOrder()
{
    std::printf("== Issue #328 Test 2: real Timer helper duplicate + completion order ==\n");
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
    {
        check328(false, "T2 harness started");
        return;
    }
    AudioEngine& e = h.engine();
    stabilizeHarness(e);

    const auto pinsBefore = e.pendingPublishPinCountersForTest();
    const auto attemptCompletedBefore = e.idlePublishAttemptCompletedCountForTest();
    CompletionOrderState completion;
    e.setPublishReceiptObserverForTest(&completionObserver, &completion);

    // ---- Test 2-A: 同一固定 view の duplicate（Receipt 完了前） ----
    ReceiptGateState gate;
    const auto fixedView =
        DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    convo::IdlePublishAttemptTestSeam::setBeforeReceiptCompleteHook(&receiptGateHook, &gate);
    const auto first = DeferredPublicationTestAccess::runTimerIdleHelperWithViewForTest(
        e, fixedView);
    const Seq seq1 = first.sequenceId;
    check328(first.outcome == AudioEngine::IdlePublishAttemptOutcome::EnqueuedNew
                 && seq1 != 0,
             "T2-A fixed-view first helper call enqueued new idle World");
    const std::uint64_t onCompletionAfterFirst = e.dspCrossfadeTelemetry().idlePublishOnCompletion;
    const std::uint64_t seqCounterAfterFirst =
        DeferredPublicationTestAccess::publicationSequenceCounterForTest(e);
    const auto pinsAfterFirst = e.pendingPublishPinCountersForTest();
    check328(pinsAfterFirst.inserted >= pinsBefore.inserted + 1,
             "T2-A first helper registers one Pin in Registry");

    const bool gateEntered = waitReceiptGate(gate, 10000, false);
    check328(gateEntered && gate.seq == seq1,
             "T2-A coordinator paused before seq1 receipt completion");
    check328(!DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, seq1),
             "T2-A seq1 receipt is not complete before duplicate call");

    const auto second = DeferredPublicationTestAccess::runTimerIdleHelperWithViewForTest(
        e, fixedView);
    check328(second.outcome == AudioEngine::IdlePublishAttemptOutcome::AlreadyPendingInactiveWorld
                 && second.sequenceId == seq1,
             "T2-A same fixed view duplicate returns existing seq1");
    check328(e.pendingPublishPinCountForTest() == 1,
             "T2-A duplicate does not add a Pin");
    const auto snapAfterDuplicate =
        DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
    check328(snapAfterDuplicate.pendingCount == 1
                 && snapAfterDuplicate.reservedCount == 0,
             "T2-A duplicate leaves Pending(seq1) intact");
    check328(e.dspCrossfadeTelemetry().idlePublishOnCompletion == onCompletionAfterFirst,
             "T2-A duplicate does not increment onCompletion");
    check328(DeferredPublicationTestAccess::publicationSequenceCounterForTest(e)
                 == seqCounterAfterFirst,
             "T2-A duplicate does not consume a publication sequence");
    const auto pinsAfterDuplicate = e.pendingPublishPinCountersForTest();
    check328(pinsAfterDuplicate.inserted == pinsAfterFirst.inserted
                 && pinsAfterDuplicate.releasedByReceipt == pinsAfterFirst.releasedByReceipt,
             "T2-A duplicate leaves Pin Registry inserted/releasedByReceipt unchanged");
    releaseReceiptGate(gate);
    const bool gateReleased = waitReceiptGate(gate, 10000, true);
    check328(gateReleased && !gate.timedOut,
             "T2-A seq1 receipt completion released after duplicate check");
    convo::IdlePublishAttemptTestSeam::clearBeforeReceiptCompleteHook();

    // ---- Test 2-B: 1回目 Receipt 完了・drain 後の新 view 連続 publish ----
    const bool firstCompleted = waitUntilMs(10000, [&] {
        return completionIndex(completion, seq1) != static_cast<std::size_t>(-1);
    });
    check328(firstCompleted, "T2-B first publish completed in CoordinatorLoop");
    const bool firstDrained = waitUntilMs(5000, [&] {
        DeferredPublicationTestAccess::driveFullTimerTick(e);
        const auto snap = DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e);
        return e.pendingPublishPinCountForTest() == 0 && snap.pendingCount == 0;
    });
    check328(firstDrained, "T2-B first idle attempt completed and Pin drained");
    check328(e.idlePublishAttemptCompletedCountForTest() > attemptCompletedBefore,
             "T2-B attemptCompleted counter advanced after receipt drain");

    const bool viewAdvanced = waitUntilMs(5000, [&] {
        return DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e)
                   .publicationSequenceId != fixedView.publicationSequenceId;
    });
    check328(viewAdvanced, "T2-B published World advanced after first idle publish");
    const auto newView = DeferredPublicationTestAccess::sampleTimerWorldViewForTest(e);
    const auto third = DeferredPublicationTestAccess::runTimerIdleHelperWithViewForTest(
        e, newView);
    const Seq seq2 = third.sequenceId;
    check328(third.outcome == AudioEngine::IdlePublishAttemptOutcome::EnqueuedNew
                 && seq2 != 0 && seq1 < seq2,
             "T2-B new view after receipt completion enqueues seq2 > seq1");
    check328(e.pendingPublishPinCountForTest() == 1,
             "T2-B second publish owns one Pin");

    const bool bothCompleted = waitUntilMs(10000, [&] {
        return completionIndex(completion, seq1) != static_cast<std::size_t>(-1)
            && completionIndex(completion, seq2) != static_cast<std::size_t>(-1);
    });
    check328(bothCompleted, "T2-B both publish sequences completed in CoordinatorLoop");
    const std::size_t idx1 = completionIndex(completion, seq1);
    const std::size_t idx2 = completionIndex(completion, seq2);
    check328(idx1 != static_cast<std::size_t>(-1) && idx2 != static_cast<std::size_t>(-1)
                 && idx1 < idx2,
             "T2-B Timer Pin world completion order matches enqueue order (low before high)");

    const bool drained = waitUntilMs(5000, [&] {
        DeferredPublicationTestAccess::driveFullTimerTick(e);
        return e.pendingPublishPinCountForTest() == 0
            && DeferredPublicationTestAccess::idlePublishAttemptSnapshotForTest(e).pendingCount == 0;
    });
    check328(drained, "T2-B Timer drain releases both Pins and Pending attempts");
    const auto pinsAfter = e.pendingPublishPinCountersForTest();
    check328(pinsBefore.removedByEnqueueFailure == 0u
                 && pinsAfter.inserted >= pinsBefore.inserted + 2
                 && pinsAfter.releasedByReceipt >= pinsBefore.releasedByReceipt + 2
                 && pinsAfter.removedByEnqueueFailure == 0u,
             "T2-B Pin Registry inserted/released advanced by 2 and removedByEnqueueFailure == 0");
    check328(e.pendingPublishPinCountForTest() == 0,
             "T2-B no Pins remain after real Timer drain");

    e.setPublishReceiptObserverForTest(nullptr, nullptr);
    observed328(idx1 < idx2 && firstDrained && drained,
                "T2 real Timer duplicate + completion order observed");
    h.stop();
}

// ============================================================================
// Test 4: Enqueue 失敗時の Pin / handle / Registry / OwnerChannel / Lease
//   必須項目 6
// ============================================================================
void testEnqueueFailureCleanup()
{
    std::printf("== Issue #328 Test 4: real Producer enqueue failure cleanup ==\n");
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
    {
        check328(false, "T4 harness started");
        return;
    }
    AudioEngine& e = h.engine();
    stabilizeHarness(e);

    const auto pinsBefore = e.pendingPublishPinCountersForTest();
    const std::uint64_t enqueueFailBefore = e.idlePublishEnqueueFailureCountForTest();
    const std::uint64_t seqBefore = DeferredPublicationTestAccess::publicationSequenceCounterForTest(e);

    // admission を閉じ、リアル Timer helper の build → Enqueue(tryAdmit失敗) を発生させる。
    e.isrShutdownRuntime().closeAdmission();
    const Seq returned = DeferredPublicationTestAccess::runTimerIdleHelperForTest(e);
    check328(returned == 0, "T4 real Timer helper reports failure when admission is closed");
    check328(e.idlePublishEnqueueFailureCountForTest() > enqueueFailBefore,
             "T4 idle enqueue failure counter advanced");
    check328(e.pendingPublishPinCountForTest() == 0,
             "T4 Pin removed inside Lease on Enqueue failure");
    const auto pinsAfter = e.pendingPublishPinCountersForTest();
    check328(pinsAfter.inserted >= pinsBefore.inserted + 1
                 && pinsAfter.removedByEnqueueFailure >= pinsBefore.removedByEnqueueFailure + 1,
             "T4 Pin Registry inserted then removed by enqueue failure");
    check328(DeferredPublicationTestAccess::ownerChannelSizeForTest(e) == 0,
             "T4 OwnerChannel has no residual owner");
    const std::uint64_t seqAfter = DeferredPublicationTestAccess::publicationSequenceCounterForTest(e);
    bool registryClean = true;
    for (std::uint64_t s = seqBefore + 1; s <= seqAfter; ++s)
    {
        if (DeferredPublicationTestAccess::pendingPublishRegistryHasForTest(e, s))
            registryClean = false;
    }
    check328(seqAfter >= seqBefore + 1, "T4 failed attempt consumed a sequence (gap allowed)");
    check328(registryClean, "T4 PendingPublishRegistry has no residual entry for failed sequence");

    // Lease が解放されていること（再取得可能）。
    auto probeLease = e.acquirePublishProducerLease();
    check328(probeLease.active(), "T4 Producer Lease was released after failure cleanup");
    probeLease.release();

    observed328(returned == 0 && e.pendingPublishPinCountForTest() == 0,
                "T4 failure cleanup observed");
    h.stop();
}

// ============================================================================
// Test 3: 欠番 (discarded preliminary build 相当) と Receipt 待機契約
//   必須項目 7
// ============================================================================
void testDiscardedBuildGapContract()
{
    std::printf("== Issue #328 Test 3: discarded build gap and Receipt contract ==\n");
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
    {
        check328(false, "T3 harness started");
        return;
    }
    AudioEngine& e = h.engine();
    stabilizeHarness(e);

    convo::RuntimeBuilder builder(e);
    auto lease = e.acquirePublishProducerLease();
    check328(lease.active(), "T3 acquired Producer Lease for gap test");
    Seq discardedSeq = 0;
    {
        // preliminary build 相当: 同一 Lease 内で採番・build して Enqueue せず破棄する。
        auto discarded = builder.buildRuntimePublishWorld(
            lease, nullptr, nullptr, convo::TransitionPolicy::SmoothOnly, 0.0, false);
        discardedSeq = discarded ? discarded->publication.sequenceId : 0;
        check328(discarded != nullptr && discardedSeq != 0,
                 "T3 first (discarded) World was numbered and built");
    }
    auto finalWorld = builder.buildRuntimePublishWorld(
        lease, nullptr, nullptr, convo::TransitionPolicy::SmoothOnly, 0.0, false);
    const Seq finalSeq = finalWorld ? finalWorld->publication.sequenceId : 0;
    check328(finalWorld != nullptr && finalSeq > discardedSeq,
             "T3 final World got a later sequence (gap exists)");
    const auto result = e.commitRuntimePublication(
        std::move(lease), std::move(finalWorld),
        AudioEngine::RegistrationContext::none(),
        convo::isr::DSPHandle::null());
    check328(result.stage == convo::PublishStageResult::Success
                 && result.commitConfirmed,
             "T3 final enqueued World published and commit confirmed");
    check328(DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, finalSeq),
             "T3 Receipt wait works for enqueued World after a gap");
    check328(DeferredPublicationTestAccess::observedWorldSequence(e) == finalSeq,
             "T3 published world sequence equals final enqueued sequence");
    check328(!DeferredPublicationTestAccess::pendingPublishRegistryHasForTest(e, discardedSeq)
                 && !DeferredPublicationTestAccess::pendingPublishRegistryHasForTest(e, finalSeq),
             "T3 discarded gap has no PendingPublishRegistry entry and final entry is unregistered");

    observed328(finalSeq > discardedSeq, "T3 sequence gap tolerated by dense receipt contract");
    h.stop();
}

// ============================================================================
// Test 5: Shutdown と Lease 保持 Producer の相互作用
//   必須項目 8
// ============================================================================
struct ShutdownLeaseState {
    std::atomic<int> phase0Count { 0 };
    std::atomic<int> phase1Count { 0 };
    std::atomic<bool> holderPaused { false };
    std::atomic<bool> releaseHolder { false };
    std::atomic<bool> shutdownLeaseWaitSeen { false };
    std::atomic<bool> hookTimeout { false };
    std::atomic<bool> producerSuccess { false };
};

void shutdownLeaseHook(void* ctx, int phase)
{
    auto* s = static_cast<ShutdownLeaseState*>(ctx);
    if (s == nullptr)
        return;
    if (phase == 0)
    {
        const int n = s->phase0Count.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (n >= 2)
            s->shutdownLeaseWaitSeen.store(true, std::memory_order_release);
    }
    else if (phase == 1)
    {
        const int n = s->phase1Count.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (n == 1)
        {
            s->holderPaused.store(true, std::memory_order_release);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            while (!s->releaseHolder.load(std::memory_order_acquire))
            {
                if (std::chrono::steady_clock::now() >= deadline)
                {
                    s->hookTimeout.store(true, std::memory_order_release);
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    }
}

void testShutdownWhileLeaseHeld()
{
    std::printf("== Issue #328 Test 5: Shutdown while Producer holds Lease ==\n");
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
    {
        check328(false, "T5 harness started");
        return;
    }
    AudioEngine& e = h.engine();
    stabilizeHarness(e);

    ShutdownLeaseState st;
    e.setPublishProducerLeaseHookForTest(&shutdownLeaseHook, &st);

    std::thread producer([&e, &st] {
        // hook phase1 で Lease を保持したまま paused する。
        auto lease = e.acquirePublishProducerLease();
        if (!lease.active())
            return;
        convo::RuntimeBuilder builder(e);
        auto world = builder.buildRuntimePublishWorld(
            lease, nullptr, nullptr, convo::TransitionPolicy::SmoothOnly, 0.0, false);
        if (!world)
        {
            lease.release();
            return;
        }
        const auto result = e.commitRuntimePublication(
            std::move(lease), std::move(world),
            AudioEngine::RegistrationContext::none(),
            convo::isr::DSPHandle::null());
        st.producerSuccess.store(
            result.stage == convo::PublishStageResult::Success,
            std::memory_order_release);
    });

    check328(waitUntilMs(15000, [&] {
        return st.holderPaused.load(std::memory_order_acquire);
    }), "T5 Producer paused while holding Lease");

    h.stopAudioOnly();
    e.requestTerminalRelease();
    std::atomic<bool> shutdownDone { false };
    std::thread shutdownThread([&e, &shutdownDone] {
        e.releaseResources();
        shutdownDone.store(true, std::memory_order_release);
    });

    check328(waitUntilMs(15000, [&] {
        return st.shutdownLeaseWaitSeen.load(std::memory_order_acquire);
    }), "T5 Shutdown reached Lease wait after closing admission");
    check328(!shutdownDone.load(std::memory_order_acquire),
             "T5 Shutdown did not complete while Producer held Lease");

    st.releaseHolder.store(true, std::memory_order_release);
    producer.join();
    const bool shutDone = waitUntilMs(20000, [&] {
        return shutdownDone.load(std::memory_order_acquire);
    });
    check328(shutDone, "T5 Shutdown completed after Producer released Lease");
    shutdownThread.join();
    e.setPublishProducerLeaseHookForTest(nullptr, nullptr);

    check328(!st.hookTimeout.load(std::memory_order_acquire), "T5 Lease hook released without timeout");
    check328(!st.producerSuccess.load(std::memory_order_acquire),
             "T5 Producer enqueue failed after admission closed during shutdown");
    check328(e.pendingPublishPinCountForTest() == 0,
             "T5 no Pins remain after shutdown/cleanup");
    check328(DeferredPublicationTestAccess::ownerChannelSizeForTest(e) == 0,
             "T5 OwnerChannel empty after shutdown residual drain");

    observed328(shutDone, "T5 Shutdown/Lease interaction completed without deadlock");
    // harness dtor: engine is unprepaired after terminal release -> stop() skip release.
}

// ============================================================================
// Test 6: Timer basis 陳腐化の既存 staleIdleBasis 判定による棄却
//   必須項目 9
// ============================================================================
struct TimerStaleHookState {
    AudioEngine* engine = nullptr;
    std::atomic<bool> hookRan { false };
    std::atomic<bool> competitorOk { false };
    std::atomic<Seq> competitorSeq { 0 };
};

void timerStaleHook(void* ctx, int path)
{
    auto* s = static_cast<TimerStaleHookState*>(ctx);
    if (s == nullptr || s->engine == nullptr || path != 1)
        return;
    s->hookRan.store(true, std::memory_order_release);
    AudioEngine& e = *s->engine;
    const auto* world = e.observePublishedWorld();
    auto* currentDSP = (world != nullptr)
        ? static_cast<AudioEngine::DSPCore*>(world->engine.current)
        : nullptr;
    const auto activeHandle = e.dspHandleRuntime().getActiveRuntimeDSPHandle();
    if (currentDSP == nullptr || activeHandle.isNull())
        return;
    auto lease = e.acquirePublishProducerLease();
    if (!lease.active())
        return;
    convo::RuntimeBuilder builder(e);
    auto newer = builder.buildRuntimePublishWorld(
        lease, currentDSP, nullptr, convo::TransitionPolicy::SmoothOnly, 0.0, false);
    if (!newer)
    {
        lease.release();
        return;
    }
    const Seq seq = newer->publication.sequenceId;
    const auto result = e.commitRuntimePublication(
        std::move(lease), std::move(newer),
        AudioEngine::RegistrationContext::alreadyRegistered(activeHandle),
        convo::isr::DSPHandle::null(), 0, false);
    s->competitorSeq.store(seq, std::memory_order_release);
    s->competitorOk.store(
        result.stage == convo::PublishStageResult::Success && result.commitConfirmed,
        std::memory_order_release);
}

void testTimerBasisStaleRejected()
{
    std::printf("== Issue #328 Test 6: Timer basis stale guard through real Producer ==\n");
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
    {
        check328(false, "T6 harness started");
        return;
    }
    AudioEngine& e = h.engine();
    stabilizeHarness(e);

    const Seq baseSeq = DeferredPublicationTestAccess::observedWorldSequence(e);
    const std::uint64_t staleBefore = e.staleIdleBasisRejectCountForTest();
    const auto pinsBefore = e.pendingPublishPinCountersForTest();

    TimerStaleHookState st;
    st.engine = &e;
    e.setIdlePublishBeforeBuildHookForTest(&timerStaleHook, &st);
    const Seq timerSeq = DeferredPublicationTestAccess::runTimerIdleHelperForTest(e);
    e.setIdlePublishBeforeBuildHookForTest(nullptr, nullptr);

    check328(st.hookRan.load(std::memory_order_acquire),
             "T6 Timer idle publish ran before-build hook");
    check328(st.competitorOk.load(std::memory_order_acquire),
             "T6 competing real Producer publish completed inside hook");
    const Seq competitorSeq = st.competitorSeq.load(std::memory_order_acquire);
    check328(competitorSeq > baseSeq && timerSeq > competitorSeq,
             "T6 Timer numbering happened after competing publish advanced sequence");
    const bool rejected = waitUntilMs(10000, [&] {
        DeferredPublicationTestAccess::driveFullTimerTick(e);
        return e.staleIdleBasisRejectCountForTest() > staleBefore
            && e.pendingPublishPinCountForTest() == 0;
    });
    check328(rejected, "T6 stale Timer World rejected by staleIdleBasis guard and Pin drained");
    check328(DeferredPublicationTestAccess::observedWorldSequence(e) == competitorSeq,
             "T6 stale Timer World did not replace the newer published world");
    const auto pinsAfter = e.pendingPublishPinCountersForTest();
    check328(pinsAfter.inserted > pinsBefore.inserted
                 && pinsAfter.releasedByReceipt > pinsBefore.releasedByReceipt,
             "T6 Timer Pin inserted then released by receipt after rejection");

    observed328(rejected, "T6 real Timer basis stale rejection observed");
    h.stop();
}

// ============================================================================
// Test 7: Orchestrator Admission 再評価（Lease 待ち中の fading 変化）
//   必須項目 10
// ============================================================================
struct AdmissionReevalHookState {
    std::atomic<int> phase0Count { 0 };
    std::atomic<bool> waitingForLease { false };
};

void admissionReevalLeaseHook(void* ctx, int phase)
{
    auto* s = static_cast<AdmissionReevalHookState*>(ctx);
    if (s == nullptr || phase != 0)
        return;
    if (s->phase0Count.fetch_add(1, std::memory_order_acq_rel) == 0)
        s->waitingForLease.store(true, std::memory_order_release);
}

void testAdmissionReevaluationWhileWaitingLease()
{
    std::printf("== Issue #328 Test 7: Orchestrator Admission re-evaluation after Lease wait ==\n");
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
    {
        check328(false, "T7 harness started");
        return;
    }
    AudioEngine& e = h.engine();
    stabilizeHarness(e);

    auto& orch = DeferredPublicationTestAccess::orchestrator(e);
    const Seq baseSeq = DeferredPublicationTestAccess::observedWorldSequence(e);
    const std::uint64_t seqCounterBefore =
        DeferredPublicationTestAccess::publicationSequenceCounterForTest(e);

    // メインスレッドが Lease を保持し、RebuildThread を Lease 待ちで停止させる。
    auto heldLease = e.acquirePublishProducerLease();
    check328(heldLease.active(), "T7 test holds Producer Lease");
    AdmissionReevalHookState st;
    e.setPublishProducerLeaseHookForTest(&admissionReevalLeaseHook, &st);

    e.requestRebuild(convo::RebuildKind::Structural);
    const bool waiting = waitUntilMs(30000, [&] {
        return st.waitingForLease.load(std::memory_order_acquire);
    });
    check328(waiting, "T7 RebuildThread passed initial admission and reached Lease wait");

    // Lease 待ちの間に admission 条件（fading）を変化させる。
    DeferredPublicationTestAccess::setFadingRuntimePresent(e, true);
    heldLease.release();
    e.setPublishProducerLeaseHookForTest(nullptr, nullptr);

    const bool deferred = waitUntilMs(15000, [&] {
        return orch.hasDeferredRequest();
    });
    check328(deferred, "T7 Lease acquisition re-evaluated admission and deferred request");
    check328(DeferredPublicationTestAccess::publicationSequenceCounterForTest(e) == seqCounterBefore,
             "T7 rejected/deferred re-evaluation did not number or build a World");

    // 条件解除 -> 実 deferred resubmit が通り、通常 publish が完了する。
    DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
    const bool recovered = waitUntilMs(60000, [&] {
        return !orch.hasDeferredRequest()
            && DeferredPublicationTestAccess::observedWorldSequence(e) > baseSeq;
    });
    check328(recovered, "T7 deferred request resubmitted and published after condition cleared");
    const Seq newSeq = DeferredPublicationTestAccess::observedWorldSequence(e);
    check328(newSeq > baseSeq, "T7 published sequence advanced after real resubmit");
    const bool receiptDone = waitUntilMs(10000, [&] {
        return DeferredPublicationTestAccess::publishReceiptCompletedForTest(e, newSeq);
    });
    check328(receiptDone, "T7 resubmitted World receipt completed and waitFor true");

    observed328(deferred && recovered, "T7 Admission re-evaluation on Lease wait observed");
    h.stop();
}

// ============================================================================
// Test 8: TLS を使わない Producer Lease 所有者/再入防止契約 (LINT-AE-011 是正)
//   必須項目: std::atomic<std::thread::id> の lock-free 実測、同一 Engine 再入拒否、
//   異なる Engine の同一スレッドネスト拒否（従来仕様維持）、解放後の再取得。
//   ★ Issue #328 4a: PublishProducerLease の copy/move 禁止を static_assert で確認する。
//   非所有者 release の実行時検証は本 T8 の対象外（4b 非採用のため death test なし）。
//   observed328 は使わない（既存 T1〜T7 の observed_yes=7 を維持）。
// ============================================================================
void testProducerLeaseThreadContract()
{
    std::printf("== Issue #328 Test 8: Producer Lease thread contract (no TLS, 4a) ==\n");

    static_assert(!std::is_copy_constructible_v<AudioEngine::PublishProducerLease>,
                  "T8 PublishProducerLease must not be copy-constructible");
    static_assert(!std::is_copy_assignable_v<AudioEngine::PublishProducerLease>,
                  "T8 PublishProducerLease must not be copy-assignable");
    static_assert(!std::is_move_constructible_v<AudioEngine::PublishProducerLease>,
                  "T8 PublishProducerLease must not be move-constructible");
    static_assert(!std::is_move_assignable_v<AudioEngine::PublishProducerLease>,
                  "T8 PublishProducerLease must not be move-assignable");

    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
    {
        check328(false, "T8 harness started");
        return;
    }
    AudioEngine& e = h.engine();
    stabilizeHarness(e);

    // 補助確認のみ: acquire の戻り値型が値型であること（decltype 単独で prvalue 性や
    // 非移動性の証明とは扱わない。prvalue 直接構築の成立はコンパイル成立と上記 static_assert で確認）。
    static_assert(std::is_same_v<decltype(e.acquirePublishProducerLease()),
                                 AudioEngine::PublishProducerLease>,
                  "T8 acquirePublishProducerLease must return PublishProducerLease by value");

    {
        std::atomic<std::thread::id> probe { std::thread::id{} };
        check328(probe.is_lock_free(), "T8 atomic<thread::id> is lock-free");
    }

    // 別 Engine は RAII で初期化・停止・破棄まで完結させる（リークなし、Registry も正常解除）。
    // 同一スレッドが Engine を問わず最大 1 Lease の契約を維持するため、first 取得前に起動する。
    AudioEngineHarness otherHarness;
    const bool otherStarted = otherHarness.start(48000.0, 512);
    check328(otherStarted, "T8 second engine harness started");
    if (otherStarted)
        stabilizeHarness(otherHarness.engine());

    // 同一 Engine・同一スレッドの再入は mutex 取得前に拒否され、元 Lease は有効のまま。
    auto first = e.acquirePublishProducerLease();
    check328(first.active(), "T8 initial lease active on owner thread");
    auto nestedSame = e.acquirePublishProducerLease();
    check328(!nestedSame.active(), "T8 same-engine same-thread nested acquire rejected");
    check328(first.active(), "T8 original lease stays active after nested rejection");

    // 異なる Engine を同一スレッドで扱う場合も、TLS 方式と同じくネスト取得は拒否。
    if (otherStarted)
    {
        auto nestedOther = otherHarness.engine().acquirePublishProducerLease();
        check328(!nestedOther.active(), "T8 different-engine same-thread nested acquire rejected");
    }

    first.release();
    check328(!first.active(), "T8 lease inactive after release");

    if (otherStarted)
    {
        auto otherLease = otherHarness.engine().acquirePublishProducerLease();
        check328(otherLease.active(), "T8 different-engine acquire succeeds after release");
        otherLease.release();
        check328(!otherLease.active(), "T8 second-engine lease released");
        otherHarness.stop();
    }

    auto reacquired = e.acquirePublishProducerLease();
    check328(reacquired.active(), "T8 same-engine reacquire succeeds after release");
    reacquired.release();

    h.stop();
}
#endif // CONVOPEQ_ENABLE_TEST_HOOKS

} // namespace

int runIssue328ReceiptOrderTests()
{
    std::printf("== Issue #328 candidate 1A real-Producer regression tests ==\n");
    g_issue328Failures = 0;
    g_issue328Observed = 0;

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    testLeaseSerializationAndTupleMonotonicity();
    testRealTimerPinsCompletionOrder();
    testDiscardedBuildGapContract();
    testEnqueueFailureCleanup();
    testShutdownWhileLeaseHeld();
    testTimerBasisStaleRejected();
    testAdmissionReevaluationWhileWaitingLease();
    testProducerLeaseThreadContract();
#else
    check328(false, "Issue #328 regression tests require CONVOPEQ_ENABLE_TEST_HOOKS=ON");
#endif

    std::printf("== Issue #328 summary: checks_failed=%d observed_yes=%d ==\n",
                g_issue328Failures, g_issue328Observed);
    return g_issue328Failures == 0 ? 0 : 1;
}
