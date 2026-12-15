// A2A3aQuarantineTests.cpp
// ★ A2 → A3-a (2026-11-01): 二重解放（V1）と誤状態処理（V2）の分離検証。
//
// 実行: A2A3A_TEST=1 AudioEngineHarness.exe
//   （既定スイートには影響しない opt-in 入口）

#include <JuceHeader.h>

#include "audioengine/ISRDSPHandle.h"
#include "audioengine/ISRDSPQuarantine.h"
#include "audioengine/ISRDSPQuarantineTransaction.h"
#include "audioengine/ISRRuntimePublicationCoordinator.h"
#include "audioengine/ISRRetire.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>

using convo::isr::DSPHandleRuntime;
using convo::isr::DSPQuarantineOutcome;
using convo::isr::DSPState;

namespace {

int g_failures = 0;

void expectTrue(bool condition, const char* what)
{
    if (condition)
    {
        std::printf("[A2A3A] ok   %s\n", what);
    }
    else
    {
        std::printf("[A2A3A] FAIL %s\n", what);
        ++g_failures;
    }
}

bool waitForFlag(const std::atomic<bool>& flag, int timeoutMs)
{
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::milliseconds(timeoutMs);
    while (!flag.load(std::memory_order_acquire))
    {
        if (std::chrono::steady_clock::now() >= deadline)
            return false;
        std::this_thread::yield();
    }
    return true;
}

// ★ Issue #321: rollback 最終遷移の決定論的観測点。
//   hook は transaction mutex + freeListMutex_ 保持中に呼ばれるため、
//   hook 内では atomic フラグ操作と待機だけを行う（runtime API を呼ばない）。
struct RollbackFinalGate
{
    std::atomic<bool> entered{false};
    std::atomic<bool> proceed{false};
    std::atomic<int> calls{0};
    std::atomic<std::uint32_t> slot{0};
    std::atomic<std::uint64_t> generation{0};
};

void rollbackFinalMutationObserver(std::uint32_t slot, std::uint64_t generation,
                                   void* raw)
{
    auto* gate = static_cast<RollbackFinalGate*>(raw);
    if (gate == nullptr)
        return;
    gate->calls.fetch_add(1, std::memory_order_acq_rel);
    gate->slot.store(slot, std::memory_order_release);
    gate->generation.store(generation, std::memory_order_release);
    gate->entered.store(true, std::memory_order_release);
    while (!gate->proceed.load(std::memory_order_acquire))
        std::this_thread::yield();
}

// ★ Issue #321: rollback 最終遷移の transaction 参加と 3 系統 quarantine の
//   直列化を A〜D の順序で決定論的に検証する（sleep による時間調整はしない）。
void runIssue321RollbackQuarantineTransactionChecks()
{
    using convo::isr::DSPQuarantineManager;
    using convo::isr::LifetimeState;
    using convo::isr::QuarantineReason;
    using convo::isr::QuarantineService;
    using convo::isr::RetireLane;

    // --- A: rollback 最終遷移 vs 3 系統 quarantine（rollback が先に確定） ---------
    {
        DSPHandleRuntime rt;
        DSPQuarantineManager mgr;
        LifetimeState lane;
        QuarantineService service;
        alignas(64) static int payloadA {};
        const auto h = rt.create(&payloadA);
        expectTrue(!h.isNull(), "I321-RB-A: create handle");
        const auto freeBeforeRollback = rt.freeSlotCountForTest();

        RollbackFinalGate gate;
        rt.setRollbackFinalMutationObserverForTest(&rollbackFinalMutationObserver, &gate);

        std::atomic<bool> rollbackOk{false};
        std::thread rollbackThread([&rt, h, &rollbackOk]
        {
            const bool ok = rt.rollbackRegistration(h);
            rollbackOk.store(ok, std::memory_order_release);
        });

        const bool entered = waitForFlag(gate.entered, 5000);
        bool txHeldByRollback = false;
        if (entered)
        {
            std::unique_lock<std::recursive_mutex> probe(
                convo::isr::dspQuarantineTransactionMutex(), std::try_to_lock);
            txHeldByRollback = !probe.owns_lock();
        }
        expectTrue(entered
                       && gate.slot.load(std::memory_order_acquire) == h.slot
                       && gate.generation.load(std::memory_order_acquire) == h.generation,
                   "I321-RB-A: rollback reached final mutation observer");
        expectTrue(txHeldByRollback,
                   "I321-RB-A: rollback final mutation holds transaction mutex");

        std::thread quarantineThread;
        std::atomic<bool> quarantineDone{false};
        std::atomic<bool> quarantineApplied{false};
        bool quarantineCompletedWhileHeld = false;
        if (entered)
        {
            quarantineThread = std::thread([&]
            {
                const auto r = service.executeQuarantine(
                    rt, mgr,
                    { h, QuarantineReason::PublishViolation, 30 },
                    &lane);
                quarantineApplied.store(r.stateChanged || r.auditLogged,
                                        std::memory_order_release);
                quarantineDone.store(true, std::memory_order_release);
            });
            quarantineCompletedWhileHeld = waitForFlag(quarantineDone, 100);
        }
        expectTrue(entered && !quarantineCompletedWhileHeld,
                   "I321-RB-A: quarantine blocks while rollback final mutation is paused");

        gate.proceed.store(true, std::memory_order_release);
        rollbackThread.join();
        if (quarantineThread.joinable())
            quarantineThread.join();
        rt.setRollbackFinalMutationObserverForTest(nullptr, nullptr);

        expectTrue(rollbackOk.load(std::memory_order_acquire)
                       && !quarantineApplied.load(std::memory_order_acquire),
                   "I321-RB-A: rollback wins and concurrent quarantine is rejected");
        const auto entry = mgr.getEntry(h.slot);
        expectTrue(rt.slotStateOf(h) == DSPState::Reclaimed
                       && !mgr.isActive(h.slot)
                       && !entry.has_value()
                       && lane.laneOf(h.slot) != RetireLane::Quarantine
                       && lane.getQuarantineResidentCount() == 0
                       && rt.freeSlotMultiplicityForTest(h.slot) == 1
                       && rt.freeSlotCountForTest() == freeBeforeRollback + 1,
                   "I321-RB-A: rollback leaves truth/runtime/lane consistent");
    }

    // --- B: quarantine が先に確定 → rollback / deferred retry は上書きしない ------
    {
        DSPHandleRuntime rt;
        DSPQuarantineManager mgr;
        LifetimeState lane;
        QuarantineService service;

        alignas(64) static int payloadB1 {};
        const auto h1 = rt.create(&payloadB1);
        const auto q1 = service.executeQuarantine(
            rt, mgr, { h1, QuarantineReason::PublishViolation, 31 }, &lane);
        expectTrue(q1.stateChanged && q1.auditLogged
                       && rt.slotStateOf(h1) == DSPState::Quarantined
                       && mgr.isActive(h1.slot)
                       && lane.laneOf(h1.slot) == RetireLane::Quarantine,
                   "I321-RB-B: quarantine commits all three systems");
        const auto laneCountB1 = lane.getQuarantineResidentCount();
        const auto freeCountB1 = rt.freeSlotCountForTest();
        const auto entryB1 = mgr.getEntry(h1.slot);
        expectTrue(!rt.rollbackRegistration(h1),
                   "I321-RB-B: rollback after quarantine rejected");
        expectTrue(rt.retryDeferredRollbackDestroy() == 0,
                   "I321-RB-B: deferred rollback retry after quarantine is no-op");
        const auto entryB1After = mgr.getEntry(h1.slot);
        expectTrue(rt.slotStateOf(h1) == DSPState::Quarantined
                       && mgr.isActive(h1.slot)
                       && entryB1.has_value() && entryB1After.has_value()
                       && entryB1After->generation == h1.generation
                       && lane.laneOf(h1.slot) == RetireLane::Quarantine
                       && lane.getQuarantineResidentCount() == laneCountB1
                       && rt.freeSlotCountForTest() == freeCountB1
                       && rt.freeSlotMultiplicityForTest(h1.slot) == 0,
                   "I321-RB-B: rejected rollback leaves all three systems unchanged");
        {
            std::lock_guard<std::recursive_mutex> transaction(
                convo::isr::dspQuarantineTransactionMutex());
            const bool destroyed = rt.destroyQuarantineSlot(h1.slot, h1.generation);
            const bool reclaimed = mgr.reclaimSlot(h1.slot, h1.generation);
            if (destroyed)
                lane.reclaim(h1.slot);
            expectTrue(destroyed && reclaimed
                           && rt.slotStateOf(h1) == DSPState::Reclaimed
                           && !mgr.isActive(h1.slot)
                           && lane.laneOf(h1.slot) != RetireLane::Quarantine
                           && rt.freeSlotMultiplicityForTest(h1.slot) == 1,
                       "I321-RB-B: 3-system cleanup releases runtime/truth/lane");
        }

        // B2: deferred marker が残った状態で quarantine が確定し、retry が負ける。
        alignas(64) static int payloadB2 {};
        const auto h2 = rt.create(&payloadB2);
        auto pin = rt.tryPin(h2);
        expectTrue(static_cast<bool>(pin), "I321-RB-B2: pin acquired");
        expectTrue(!rt.rollbackRegistration(h2),
                   "I321-RB-B2: pinned rollback deferred");
        expectTrue(rt.deferredRollbackGenerationOf(h2.slot) == h2.generation,
                   "I321-RB-B2: deferred marker records generation");
        pin = decltype(pin) {};
        const auto q2 = service.executeQuarantine(
            rt, mgr, { h2, QuarantineReason::PublishViolation, 32 }, &lane);
        expectTrue(q2.stateChanged && q2.auditLogged
                       && rt.slotStateOf(h2) == DSPState::Quarantined
                       && mgr.isActive(h2.slot)
                       && lane.laneOf(h2.slot) == RetireLane::Quarantine,
                   "I321-RB-B2: quarantine commits while rollback marker pending");
        const auto retried = rt.retryDeferredRollbackDestroy();
        const auto entryB2 = mgr.getEntry(h2.slot);
        expectTrue(retried == 0
                       && rt.deferredRollbackGenerationOf(h2.slot) == 0
                       && rt.deferredRollbackCount() == 0
                       && rt.slotStateOf(h2) == DSPState::Quarantined
                       && mgr.isActive(h2.slot)
                       && entryB2.has_value() && entryB2->generation == h2.generation
                       && lane.laneOf(h2.slot) == RetireLane::Quarantine
                       && rt.freeSlotMultiplicityForTest(h2.slot) == 0,
                   "I321-RB-B2: deferred retry clears marker without overriding quarantine");
        {
            std::lock_guard<std::recursive_mutex> transaction(
                convo::isr::dspQuarantineTransactionMutex());
            const bool destroyed = rt.destroyQuarantineSlot(h2.slot, h2.generation);
            const bool reclaimed = mgr.reclaimSlot(h2.slot, h2.generation);
            if (destroyed)
                lane.reclaim(h2.slot);
            expectTrue(destroyed && reclaimed
                           && rt.slotStateOf(h2) == DSPState::Reclaimed
                           && !mgr.isActive(h2.slot)
                           && lane.laneOf(h2.slot) != RetireLane::Quarantine
                           && rt.freeSlotMultiplicityForTest(h2.slot) == 1,
                       "I321-RB-B2: cleanup after deferred quarantine releases all three systems");
        }
    }

    // --- C: deferred rollback retry の最終遷移 vs 3 系統 quarantine ---------------
    {
        DSPHandleRuntime rt;
        DSPQuarantineManager mgr;
        LifetimeState lane;
        QuarantineService service;
        alignas(64) static int payloadC {};
        const auto h = rt.create(&payloadC);
        auto pin = rt.tryPin(h);
        expectTrue(static_cast<bool>(pin), "I321-RB-C: pin acquired");
        expectTrue(!rt.rollbackRegistration(h),
                   "I321-RB-C: rollback deferred while pinned");
        expectTrue(rt.deferredRollbackGenerationOf(h.slot) == h.generation,
                   "I321-RB-C: deferred marker recorded");
        pin = decltype(pin) {};
        const auto freeBeforeRetry = rt.freeSlotCountForTest();

        RollbackFinalGate gate;
        rt.setRollbackFinalMutationObserverForTest(&rollbackFinalMutationObserver, &gate);
        std::atomic<std::size_t> retriedResult{0};
        std::thread retryThread([&rt, &retriedResult]
        {
            retriedResult.store(rt.retryDeferredRollbackDestroy(),
                                std::memory_order_release);
        });
        const bool entered = waitForFlag(gate.entered, 5000);
        bool txHeldByRetry = false;
        if (entered)
        {
            std::unique_lock<std::recursive_mutex> probe(
                convo::isr::dspQuarantineTransactionMutex(), std::try_to_lock);
            txHeldByRetry = !probe.owns_lock();
        }
        expectTrue(entered
                       && gate.slot.load(std::memory_order_acquire) == h.slot
                       && gate.generation.load(std::memory_order_acquire) == h.generation,
                   "I321-RB-C: deferred retry reached final mutation observer");
        expectTrue(txHeldByRetry,
                   "I321-RB-C: deferred retry final mutation holds transaction mutex");

        std::thread quarantineThread;
        std::atomic<bool> quarantineDone{false};
        std::atomic<bool> quarantineApplied{false};
        bool quarantineCompletedWhileHeld = false;
        if (entered)
        {
            quarantineThread = std::thread([&]
            {
                const auto r = service.executeQuarantine(
                    rt, mgr,
                    { h, QuarantineReason::RetireDeferralTimeout, 33 },
                    &lane);
                quarantineApplied.store(r.stateChanged || r.auditLogged,
                                        std::memory_order_release);
                quarantineDone.store(true, std::memory_order_release);
            });
            quarantineCompletedWhileHeld = waitForFlag(quarantineDone, 100);
        }
        expectTrue(entered && !quarantineCompletedWhileHeld,
                   "I321-RB-C: quarantine blocks while deferred retry final mutation is paused");

        gate.proceed.store(true, std::memory_order_release);
        retryThread.join();
        if (quarantineThread.joinable())
            quarantineThread.join();
        rt.setRollbackFinalMutationObserverForTest(nullptr, nullptr);

        expectTrue(retriedResult.load(std::memory_order_acquire) == 1
                       && !quarantineApplied.load(std::memory_order_acquire)
                       && rt.deferredRollbackCount() == 0
                       && rt.slotStateOf(h) == DSPState::Reclaimed
                       && !mgr.isActive(h.slot)
                       && lane.laneOf(h.slot) != RetireLane::Quarantine
                       && lane.getQuarantineResidentCount() == 0
                       && rt.freeSlotMultiplicityForTest(h.slot) == 1
                       && rt.freeSlotCountForTest() == freeBeforeRetry + 1,
                   "I321-RB-C: deferred retry wins with consistent truth/runtime/lane");
    }

    // --- D: rollback 最終遷移 vs invalidateForDestroyBySlot（二重 push 防止） ----
    {
        DSPHandleRuntime rt;
        alignas(64) static int payloadD {};
        const auto h = rt.create(&payloadD);
        const auto freeAfterCreate = rt.freeSlotCountForTest();

        RollbackFinalGate gate;
        rt.setRollbackFinalMutationObserverForTest(&rollbackFinalMutationObserver, &gate);
        std::atomic<bool> rollbackOk{false};
        std::thread rollbackThread([&rt, h, &rollbackOk]
        {
            rollbackOk.store(rt.rollbackRegistration(h), std::memory_order_release);
        });
        const bool entered = waitForFlag(gate.entered, 5000);
        bool txHeldByRollback = false;
        if (entered)
        {
            std::unique_lock<std::recursive_mutex> probe(
                convo::isr::dspQuarantineTransactionMutex(), std::try_to_lock);
            txHeldByRollback = !probe.owns_lock();
        }
        expectTrue(entered && txHeldByRollback,
                   "I321-RB-D: rollback final mutation holds transaction mutex");

        std::thread invalidateThread;
        std::atomic<bool> invalidateDone{false};
        std::atomic<bool> invalidateResult{false};
        bool invalidateCompletedWhileHeld = false;
        if (entered)
        {
            invalidateThread = std::thread([&rt, h, &invalidateDone, &invalidateResult]
            {
                invalidateResult.store(
                    rt.invalidateForDestroyBySlot(h.slot, h.generation, 200),
                    std::memory_order_release);
                invalidateDone.store(true, std::memory_order_release);
            });
            invalidateCompletedWhileHeld = waitForFlag(invalidateDone, 100);
        }
        expectTrue(entered && !invalidateCompletedWhileHeld,
                   "I321-RB-D: invalidate cannot interleave rollback final mutation");

        gate.proceed.store(true, std::memory_order_release);
        rollbackThread.join();
        if (invalidateThread.joinable())
            invalidateThread.join();
        rt.setRollbackFinalMutationObserverForTest(nullptr, nullptr);

        expectTrue(rollbackOk.load(std::memory_order_acquire)
                       && invalidateResult.load(std::memory_order_acquire),
                   "I321-RB-D: rollback wins and invalidate observes Reclaimed");
        expectTrue(rt.slotStateOf(h) == DSPState::Reclaimed
                       && rt.freeSlotMultiplicityForTest(h.slot) == 1
                       && rt.freeSlotCountForTest() == freeAfterCreate + 1,
                   "I321-RB-D: exactly one free-list push (no double free)");

        // 逆順: invalidate が先に確定した場合、rollback は何も push しない。
        alignas(64) static int payloadD2 {};
        const auto h2 = rt.create(&payloadD2);
        const auto freeBeforeD2 = rt.freeSlotCountForTest();
        expectTrue(rt.invalidateForDestroyBySlot(h2.slot, h2.generation, 200),
                   "I321-RB-D2: invalidate first succeeds");
        expectTrue(!rt.rollbackRegistration(h2),
                   "I321-RB-D2: rollback after invalidate rejected");
        expectTrue(rt.slotStateOf(h2) == DSPState::Reclaimed
                       && rt.freeSlotMultiplicityForTest(h2.slot) == 1
                       && rt.freeSlotCountForTest() == freeBeforeD2 + 1,
                   "I321-RB-D2: invalidate-first leaves exactly one free-list entry");
    }
}

// ★ Issue #321: generation/state 検証と 3 系統 (truth/runtime/lane) の不変更契約。
void runIssue321QuarantineOwnershipChecks()
{
    // --- runtime: 未割当/free slot、generation 不一致、終端状態、再入 -----------
    {
        DSPHandleRuntime rt;
        const std::uint32_t freeSlot = 2;
        const auto freeBefore = rt.freeSlotCountForTest();
        const bool wasFree = rt.hasFreeSlotForTest(freeSlot)
            && rt.freeSlotMultiplicityForTest(freeSlot) == 1;

        expectTrue(rt.tryQuarantine({ freeSlot, 0 }) == DSPQuarantineOutcome::Rejected,
                   "I321: free slot generation 0 quarantine rejected");
        expectTrue(rt.tryQuarantine({ freeSlot, 2 }) == DSPQuarantineOutcome::Rejected,
                   "I321: unallocated slot nonzero generation quarantine rejected");
        expectTrue(!rt.quarantineSlot(freeSlot, 0),
                   "I321: quarantineSlot(free,0) rejected");
        expectTrue(!rt.quarantineSlot(freeSlot, 2),
                   "I321: quarantineSlot(free,2) rejected");
        expectTrue(wasFree && rt.hasFreeSlotForTest(freeSlot)
                       && rt.freeSlotMultiplicityForTest(freeSlot) == 1
                       && rt.freeSlotCountForTest() == freeBefore,
                   "I321: rejected free-slot quarantine leaves free list unchanged");

        alignas(64) static int payload321A {};
        const auto h = rt.create(&payload321A);
        expectTrue(!h.isNull(), "I321: create handle for mismatch test");
        const auto freeAfterCreate = rt.freeSlotCountForTest();
        expectTrue(rt.tryQuarantine({ h.slot, h.generation + 7 })
                       == DSPQuarantineOutcome::Rejected,
                   "I321: generation mismatch quarantine rejected");
        expectTrue(rt.slotStateOf(h) == DSPState::Constructing
                       && rt.freeSlotCountForTest() == freeAfterCreate,
                   "I321: generation mismatch leaves runtime state/free list unchanged");

        // Active / Retired は正当な generation なら許可。
        alignas(64) static int payload321Active {};
        const auto activeHandle = rt.create(&payload321Active);
        rt.activate(activeHandle);
        expectTrue(rt.slotStateOf(activeHandle) == DSPState::Active,
                   "I321: handle reaches Active");
        expectTrue(rt.tryQuarantine(activeHandle) == DSPQuarantineOutcome::Applied,
                   "I321: Active handle quarantine applied");
        expectTrue(rt.slotStateOf(activeHandle) == DSPState::Quarantined,
                   "I321: Active handle becomes Quarantined");

        // 以下は active pointer に紐づかない別ハンドルで再入/破棄を検証する。
        expectTrue(rt.tryQuarantine(h) == DSPQuarantineOutcome::Applied,
                   "I321: Constructing handle quarantine applied");
        expectTrue(rt.slotStateOf(h) == DSPState::Quarantined,
                   "I321: Constructing handle becomes Quarantined");

        // Quarantined 再入は冪等 no-op（状態・free list 不変）。
        const auto freeAtQuarantine = rt.freeSlotCountForTest();
        expectTrue(rt.tryQuarantine(h) == DSPQuarantineOutcome::AlreadyQuarantined,
                   "I321: Quarantined reentry is idempotent no-op");
        expectTrue(!rt.quarantineSlot(h.slot, h.generation),
                   "I321: quarantineSlot on Quarantined returns false (no transition)");
        expectTrue(rt.slotStateOf(h) == DSPState::Quarantined
                       && rt.freeSlotCountForTest() == freeAtQuarantine,
                   "I321: Quarantined reentry changes nothing");

        // destroy は generation 0 / 不一致を拒否し、state/free list を変えない。
        expectTrue(!rt.destroyQuarantineSlot(h.slot, 0),
                   "I321: destroyQuarantineSlot generation 0 rejected");
        expectTrue(!rt.destroyQuarantineSlot(h.slot, h.generation + 5),
                   "I321: destroyQuarantineSlot generation mismatch rejected");
        expectTrue(rt.slotStateOf(h) == DSPState::Quarantined
                       && rt.freeSlotCountForTest() == freeAtQuarantine
                       && !rt.hasFreeSlotForTest(h.slot),
                   "I321: rejected destroy leaves runtime state/free list unchanged");
        expectTrue(rt.destroyQuarantineSlot(h.slot, h.generation),
                   "I321: destroyQuarantineSlot with real generation succeeds");
        expectTrue(rt.slotStateOf(h) == DSPState::Reclaimed
                       && rt.freeSlotMultiplicityForTest(h.slot) == 1,
                   "I321: destroy returns slot exactly once to free list");
        expectTrue(rt.tryQuarantine(h) == DSPQuarantineOutcome::Rejected,
                   "I321: Reclaimed slot quarantine rejected");

        alignas(64) static int payload321B {};
        const auto retired = rt.create(&payload321B);
        rt.retire(retired);
        expectTrue(rt.slotStateOf(retired) == DSPState::Retired,
                   "I321: handle reaches Retired");
        expectTrue(rt.tryQuarantine(retired) == DSPQuarantineOutcome::Applied,
                   "I321: Retired handle quarantine applied");

        // deferred marker は実 generation を保持し、retry が同じ世代だけを終端する。
        alignas(64) static int payload321C {};
        const auto pinnedHandle = rt.create(&payload321C);
        expectTrue(rt.tryQuarantine(pinnedHandle) == DSPQuarantineOutcome::Applied,
                   "I321: pinned handle quarantine applied");
        {
            auto pin = rt.tryPin(pinnedHandle);
            expectTrue(static_cast<bool>(pin), "I321: pin acquired");
            expectTrue(!rt.destroyQuarantineSlot(pinnedHandle.slot, pinnedHandle.generation),
                       "I321: pinned destroy deferred");
            expectTrue(rt.deferredQuarantineGenerationOf(pinnedHandle.slot)
                           == pinnedHandle.generation,
                       "I321: deferred marker stores real generation");
        }
        expectTrue(rt.retryDeferredQuarantineDestroy() == 1
                       && !rt.isQuarantineDeferred(pinnedHandle.slot)
                       && rt.deferredQuarantineGenerationOf(pinnedHandle.slot) == 0
                       && rt.freeSlotMultiplicityForTest(pinnedHandle.slot) == 1,
                   "I321: deferred retry destroys same generation exactly once");
    }

    // --- 3 系統 (truth store / DSPHandleRuntime / lane projection) --------------
    {
        DSPHandleRuntime rt;
        convo::isr::DSPQuarantineManager mgr;
        convo::isr::LifetimeState lane;
        convo::isr::QuarantineService service;

        const std::uint32_t freeSlot = 2;
        const auto freeBefore = rt.freeSlotCountForTest();
        const auto laneBefore = lane.laneOf(freeSlot);
        const auto rejectedFree = service.executeQuarantine(
            rt, mgr,
            { { freeSlot, 2 }, convo::isr::QuarantineReason::RetireDeferralTimeout, 0 },
            &lane);
        expectTrue(!rejectedFree.stateChanged && !rejectedFree.auditLogged,
                   "I321-3: free slot quarantine rejected by service");
        expectTrue(!mgr.isActive(freeSlot) && mgr.residentCount() == 0
                       && lane.laneOf(freeSlot) == laneBefore
                       && lane.getQuarantineResidentCount() == 0
                       && rt.freeSlotCountForTest() == freeBefore
                       && rt.freeSlotMultiplicityForTest(freeSlot) == 1,
                   "I321-3: rejected free slot leaves truth/runtime/lane unchanged");

        alignas(64) static int payload321D {};
        const auto active = rt.create(&payload321D);
        rt.activate(active);
        const auto laneActiveBefore = lane.laneOf(active.slot);
        const auto rejectedMismatch = service.executeQuarantine(
            rt, mgr,
            { { active.slot, active.generation + 9 },
              convo::isr::QuarantineReason::GenerationMismatch, 0 },
            &lane);
        expectTrue(!rejectedMismatch.stateChanged && !rejectedMismatch.auditLogged
                       && rt.slotStateOf(active) == DSPState::Active
                       && !mgr.isActive(active.slot)
                       && lane.laneOf(active.slot) == laneActiveBefore
                       && lane.getQuarantineResidentCount() == 0,
                   "I321-3: generation mismatch leaves truth/runtime/lane unchanged");

        const auto applied = service.executeQuarantine(
            rt, mgr,
            { active, convo::isr::QuarantineReason::PublishViolation, 7 },
            &lane);
        const auto entry = mgr.getEntry(active.slot);
        expectTrue(applied.stateChanged && applied.auditLogged
                       && rt.slotStateOf(active) == DSPState::Quarantined
                       && mgr.isActive(active.slot)
                       && entry.has_value() && entry->generation == active.generation
                       && lane.laneOf(active.slot) == convo::isr::RetireLane::Quarantine
                       && lane.getQuarantineResidentCount() == 1,
                   "I321-3: valid Active quarantine updates all three systems");

        const auto countBeforeReentry = lane.getQuarantineResidentCount();
        const auto reentry = service.executeQuarantine(
            rt, mgr,
            { active, convo::isr::QuarantineReason::PublishViolation, 8 },
            &lane);
        expectTrue(!reentry.stateChanged && !reentry.auditLogged
                       && rt.slotStateOf(active) == DSPState::Quarantined
                       && mgr.isActive(active.slot)
                       && mgr.getEntry(active.slot).has_value()
                       && mgr.getEntry(active.slot)->generation == active.generation
                       && lane.laneOf(active.slot) == convo::isr::RetireLane::Quarantine
                       && lane.getQuarantineResidentCount() == countBeforeReentry,
                   "I321-3: Quarantined reentry is idempotent and changes no store");

        // cleanup も実 generation 必須。誤 generation は truth/runtime/lane を変えない。
        alignas(64) static int payload321Cleanup {};
        const auto cleanup = rt.create(&payload321Cleanup);
        const auto appliedCleanup = service.executeQuarantine(
            rt, mgr,
            { cleanup, convo::isr::QuarantineReason::PublishViolation, 8 },
            &lane);
        expectTrue(appliedCleanup.stateChanged && appliedCleanup.auditLogged,
                   "I321-3: cleanup fixture quarantined via service");
        const auto freeBeforeCleanup = rt.freeSlotCountForTest();
        expectTrue(rt.destroyQuarantineSlot(cleanup.slot, cleanup.generation),
                   "I321-3: cleanup destroys runtime with real generation");
        expectTrue(!mgr.reclaimSlot(cleanup.slot, cleanup.generation + 1),
                   "I321-3: manager rejects mismatched generation cleanup");
        expectTrue(mgr.isActive(cleanup.slot)
                       && lane.laneOf(cleanup.slot) == convo::isr::RetireLane::Quarantine
                       && rt.freeSlotCountForTest() == freeBeforeCleanup + 1
                       && rt.freeSlotMultiplicityForTest(cleanup.slot) == 1,
                   "I321-3: mismatched truth cleanup leaves truth/runtime/lane unchanged");
        expectTrue(mgr.reclaimSlot(cleanup.slot, cleanup.generation),
                   "I321-3: manager reclaims matching generation");
        lane.reclaim(cleanup.slot);
        expectTrue(!mgr.isActive(cleanup.slot)
                       && lane.laneOf(cleanup.slot) == convo::isr::RetireLane::Reclaim,
                   "I321-3: matching cleanup releases truth and lane");

        // DestroyPending 中の quarantine 拒否は 3 系統を変更しない（決定論的観測点）。
        alignas(64) static int payload321Pending {};
        const auto pendingDestroy = rt.create(&payload321Pending);
        const auto appliedPending = service.executeQuarantine(
            rt, mgr,
            { pendingDestroy, convo::isr::QuarantineReason::RetireDeferralTimeout, 9 },
            &lane);
        expectTrue(appliedPending.stateChanged && appliedPending.auditLogged,
                   "I321-3: DestroyPending fixture quarantined");

        struct PendingObserverContext
        {
            DSPHandleRuntime* rt = nullptr;
            convo::isr::DSPQuarantineManager* mgr = nullptr;
            convo::isr::LifetimeState* lane = nullptr;
            convo::isr::QuarantineService* service = nullptr;
            convo::isr::DSPHandle handle {};
            bool sawDestroyPending = false;
            bool tryQuarantineRejected = false;
            bool serviceRejectedUnchanged = false;
        };
        static PendingObserverContext pendingCtx;
        pendingCtx = PendingObserverContext{ &rt, &mgr, &lane, &service, pendingDestroy };
        rt.setQuarantineDestroyPendingObserverForTest(
            [](std::uint32_t, std::uint64_t, void* raw) noexcept
            {
                auto* c = static_cast<PendingObserverContext*>(raw);
                c->sawDestroyPending =
                    c->rt->slotStateOf(c->handle) == DSPState::DestroyPending;
                c->tryQuarantineRejected =
                    c->rt->tryQuarantine(c->handle) == DSPQuarantineOutcome::Rejected;
                const auto r = c->service->executeQuarantine(
                    *c->rt, *c->mgr,
                    { c->handle, convo::isr::QuarantineReason::RetireDeferralTimeout, 10 },
                    c->lane);
                const auto entry = c->mgr->getEntry(c->handle.slot);
                c->serviceRejectedUnchanged =
                    !r.stateChanged && !r.auditLogged
                    && c->mgr->isActive(c->handle.slot)
                    && entry.has_value()
                    && entry->generation == c->handle.generation
                    && c->lane->laneOf(c->handle.slot)
                        == convo::isr::RetireLane::Quarantine;
            },
            &pendingCtx);

        const bool pendingDestroyed =
            rt.destroyQuarantineSlot(pendingDestroy.slot, pendingDestroy.generation);
        rt.setQuarantineDestroyPendingObserverForTest(nullptr, nullptr);
        expectTrue(pendingDestroyed
                       && pendingCtx.sawDestroyPending
                       && pendingCtx.tryQuarantineRejected
                       && pendingCtx.serviceRejectedUnchanged,
                   "I321-3: DestroyPending rejects quarantine with no system changes");
        (void)mgr.reclaimSlot(pendingDestroy.slot, pendingDestroy.generation);
        lane.reclaim(pendingDestroy.slot);

        // Retired は coercion 許可、Reclaimed は拒否。
        alignas(64) static int payload321E {};
        const auto retired = rt.create(&payload321E);
        rt.retire(retired);
        const auto appliedRetired = service.executeQuarantine(
            rt, mgr,
            { retired, convo::isr::QuarantineReason::RetireDeferralTimeout, 9 },
            &lane);
        expectTrue(appliedRetired.stateChanged && appliedRetired.auditLogged
                       && rt.slotStateOf(retired) == DSPState::Quarantined
                       && mgr.isActive(retired.slot)
                       && lane.laneOf(retired.slot) == convo::isr::RetireLane::Quarantine,
                   "I321-3: valid Retired quarantine updates all three systems");

        alignas(64) static int payload321F {};
        const auto reclaimed = rt.create(&payload321F);
        expectTrue(rt.rollbackRegistration(reclaimed),
                   "I321-3: rollback creates Reclaimed handle");
        const auto laneReclaimedBefore = lane.laneOf(reclaimed.slot);
        const auto laneCountBeforeReclaimed = lane.getQuarantineResidentCount();
        const auto rejectedReclaimed = service.executeQuarantine(
            rt, mgr,
            { reclaimed, convo::isr::QuarantineReason::RetireDeferralTimeout, 10 },
            &lane);
        expectTrue(!rejectedReclaimed.stateChanged && !rejectedReclaimed.auditLogged
                       && rt.slotStateOf(reclaimed) == DSPState::Reclaimed
                       && mgr.getEntry(reclaimed.slot).has_value() == false
                       && lane.laneOf(reclaimed.slot) == laneReclaimedBefore
                       && lane.getQuarantineResidentCount() == laneCountBeforeReclaimed,
                   "I321-3: Reclaimed handle rejected with no system changes");
    }
}

} // namespace

int runA2A3aQuarantineTests()
{
    runIssue321QuarantineOwnershipChecks();
    runIssue321RollbackQuarantineTransactionChecks();

    DSPHandleRuntime rt;

    alignas(64) static int payloadA {};
    alignas(64) static int payloadB {};
    alignas(64) static int payloadC {};

    // ---- V2: pin 残留では破棄せず、スロット単位で deferred に記録する -------------
    const auto handleA = rt.create(&payloadA);
    const bool createdA = !handleA.isNull();
    expectTrue(createdA, "create returns a handle");

    rt.quarantine(handleA);
    {
        auto pin = rt.tryPin(handleA);
        const bool pinned = static_cast<bool>(pin);
        expectTrue(pinned, "a pin can be taken");

        const bool destroyedWhilePinned = rt.destroyQuarantineSlot(handleA.slot, handleA.generation);
        expectTrue(!destroyedWhilePinned, "destroy with a live pin returns false (deferred)");

        const bool marked = rt.isQuarantineDeferred(handleA.slot);
        expectTrue(marked, "the slot is marked deferred (A3-a per-slot mask)");

        const auto deferredWhilePinned = rt.deferredQuarantineDestroyCount();
        expectTrue(deferredWhilePinned == 1, "deferred count == 1 (gate contract preserved)");
    }

    // ---- V1: pin 解放後、retry が 1 回だけ回収する ------------------------------
    const auto reclaimedFirst = rt.retryDeferredQuarantineDestroy();
    expectTrue(reclaimedFirst == 1, "retry destroys the marked slot exactly once");

    const bool stillMarked = rt.isQuarantineDeferred(handleA.slot);
    expectTrue(!stillMarked, "the mark is cleared after reclaim");

    const auto deferredAfterReclaim = rt.deferredQuarantineDestroyCount();
    expectTrue(deferredAfterReclaim == 0, "deferred count returns to 0");

    // V1: 2 回目の retry で二重解放しない
    const auto reclaimedSecond = rt.retryDeferredQuarantineDestroy();
    expectTrue(reclaimedSecond == 0, "a second retry is a no-op (no double free)");

    const bool destroyedAgain = rt.destroyQuarantineSlot(handleA.slot, handleA.generation);
    expectTrue(!destroyedAgain, "destroy on a reclaimed slot returns false");

    // ---- A3-a: マークされていない Quarantined スロットは retry が触らない --------
    const auto handleB = rt.create(&payloadB);
    rt.quarantine(handleB);

    const auto deferredUnmarked = rt.deferredQuarantineDestroyCount();
    expectTrue(deferredUnmarked == 0,
               "an unmarked quarantine does not raise the deferred count");

    const auto reclaimedUnmarked = rt.retryDeferredQuarantineDestroy();
    expectTrue(reclaimedUnmarked == 0, "retry ignores unmarked slots");

    // ---- V1: 2 スレッド同時破棄で勝者が 1 人だけ ---------------------------------
    const auto handleC = rt.create(&payloadC);
    rt.quarantine(handleC);
    const auto slotC = handleC.slot;
    const auto genC = handleC.generation;

    std::atomic<int> winners { 0 };
    auto attempt = [&rt, slotC, genC, &winners]() {
        if (rt.destroyQuarantineSlot(slotC, genC))
            winners.fetch_add(1, std::memory_order_relaxed);
    };

    std::thread t1(attempt);
    std::thread t2(attempt);
    t1.join();
    t2.join();

    const int winCount = winners.load();
    expectTrue(winCount == 1, "concurrent destroy has exactly one winner");

    const auto deferredC = rt.deferredQuarantineDestroyCount();
    expectTrue(deferredC == 0, "no deferred residue after concurrent reclaim");

    std::printf("[A2A3A] RESULT failures=%d\n", g_failures);
    std::fflush(stdout);
    return g_failures == 0 ? 0 : 1;
}
