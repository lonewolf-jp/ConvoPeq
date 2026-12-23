//==============================================================================
// IdlePublishAttemptTests.cpp
// PR-2 IdlePublishAttemptTable contract tests (PR2-T01..T14, T60/T61, T65 mapping).
// Hook-independent standalone target: runs in both TEST_HOOKS=OFF and ON builds.
// Harness-dependent outcomes live in IdlePublishAttemptHarnessTests.cpp.
//==============================================================================

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <thread>

#include "audioengine/AudioEngine.h"

struct IdlePublishAttemptTestAccess
{
    using Table = AudioEngine::IdlePublishAttemptTable;
    using Key = AudioEngine::IdlePublishAttemptKey;
    using State = AudioEngine::IdlePublishAttemptState;

    static void injectPending(Table& table, const Key& key,
                              convo::isr::PublicationSequenceId seq) noexcept
    {
        const std::lock_guard<std::mutex> lock(table.mutex_);
        for (auto& entry : table.entries_)
        {
            if (entry.state == State::Free)
            {
                entry = AudioEngine::IdlePublishAttemptEntry {};
                entry.state = State::Pending;
                entry.key = key;
                entry.publishSequence = seq;
                entry.reservationGeneration = 1;
                return;
            }
        }
    }

    static void clearEntries(Table& table) noexcept
    {
        const std::lock_guard<std::mutex> lock(table.mutex_);
        for (auto& entry : table.entries_)
            entry = AudioEngine::IdlePublishAttemptEntry {};
        table.terminalShutdown_ = false;
    }
};

namespace
{
using Table = AudioEngine::IdlePublishAttemptTable;
using Key = AudioEngine::IdlePublishAttemptKey;
using KeyKind = AudioEngine::IdlePublishAttemptKeyKind;
using Outcome = AudioEngine::IdlePublishAttemptOutcome;
using Result = AudioEngine::IdlePublishAttemptResult;
using State = AudioEngine::IdlePublishAttemptState;
using Seq = convo::isr::PublicationSequenceId;

int g_failures = 0;
int g_checks = 0;

void check(bool cond, const char* what)
{
    ++g_checks;
    if (!cond)
    {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

Key activeKey(std::uint64_t id) noexcept
{
    return Key { KeyKind::ActiveBaseline, id };
}

Key inactiveKey(std::uint64_t seq) noexcept
{
    return Key { KeyKind::InactiveWorld, seq };
}

void testT01NormalCycle()
{
    Table t;
    const auto reserve = t.tryReserve(activeKey(1), false);
    check(reserve.reserved(), "T01 reserve succeeded");
    check(reserve.result.sequenceId == 0, "T01 reserve has seq 0");

    const auto snapReserved = t.snapshot();
    check(snapReserved.reservedCount == 1 && snapReserved.pendingCount == 0,
          "T01 snapshot Reserved state");
    check(snapReserved.entries[reserve.reservation.slot].state == State::Reserved,
          "T01 entry Reserved");
    check(snapReserved.entries[reserve.reservation.slot].publishSequence == 0,
          "T01 Reserved publishSequence 0");
    check(snapReserved.entries[reserve.reservation.slot].reservationGeneration > 0,
          "T01 Reserved generation > 0");

    const auto bind = t.bindPending(reserve.reservation, 77);
    check(bind == Table::BindOutcome::Bound, "T01 bind Bound");
    const auto snapPending = t.snapshot();
    check(snapPending.pendingCount == 1 && snapPending.reservedCount == 0,
          "T01 snapshot Pending state");
    check(snapPending.entries[reserve.reservation.slot].state == State::Pending,
          "T01 entry Pending");
    check(snapPending.entries[reserve.reservation.slot].publishSequence == 77,
          "T01 Pending seq 77");

    const auto complete = t.completeOnReceipt(77);
    check(complete == Table::CompletionOutcome::Completed, "T01 completeOnReceipt Completed");
    const auto snapFree = t.snapshot();
    check(snapFree.occupiedCount == 0 && snapFree.pendingCount == 0,
          "T01 Free after completion");
    check(t.completeOnReceipt(77) == Table::CompletionOutcome::NoMatch,
          "T01 duplicate complete no-op");
}

void testT02ReserveCancel()
{
    Table t;
    const auto reserve = t.tryReserve(activeKey(2), false);
    check(reserve.reserved(), "T02 reserve");
    t.cancelReservation(reserve.reservation);
    check(t.snapshot().occupiedCount == 0, "T02 cancel returns Free");
    check(t.completeOnReceipt(1) == Table::CompletionOutcome::NoMatch,
          "T02 cancelled attempt not completable");
}

void testT03T04Duplicate()
{
    Table t;
    const auto activeReserve = t.tryReserve(activeKey(5), false);
    check(t.bindPending(activeReserve.reservation, 10) == Table::BindOutcome::Bound,
          "T03 active seed bound");
    const auto dupActive = t.tryReserve(activeKey(5), false);
    check(! dupActive.reserved() && dupActive.result.outcome == Outcome::AlreadyPendingBaseline
              && dupActive.result.sequenceId == 10,
          "T03 active duplicate returns Existing seq");
    check(t.snapshot().occupiedCount == 1, "T03 duplicate creates no new slot");

    Table t2;
    const auto inactiveReserve = t2.tryReserve(inactiveKey(9), false);
    check(t2.bindPending(inactiveReserve.reservation, 11) == Table::BindOutcome::Bound,
          "T04 inactive seed bound");
    const auto dupInactive = t2.tryReserve(inactiveKey(9), false);
    check(! dupInactive.reserved()
              && dupInactive.result.outcome == Outcome::AlreadyPendingInactiveWorld
              && dupInactive.result.sequenceId == 11,
          "T04 inactive duplicate returns Existing seq");
    // Same numeric value but different kind must not match.
    const auto otherKind = t2.tryReserve(activeKey(9), false);
    check(otherKind.reserved(), "T04 active/inactive kind separation");
}

void testT05Coexistence()
{
    Table t;
    const auto a = t.tryReserve(activeKey(1), false);
    const auto b = t.tryReserve(activeKey(2), false);
    check(! b.reserved() && b.result.outcome == Outcome::RejectedReentrantInProgress,
          "T05 second reserve rejected while Reserved exists");
    check(t.bindPending(a.reservation, 21) == Table::BindOutcome::Bound, "T05 bind A");
    const auto c = t.tryReserve(activeKey(2), false);
    check(c.reserved(), "T05 second key can reserve while other Pending exists");
    check(t.bindPending(c.reservation, 22) == Table::BindOutcome::Bound, "T05 bind B");
    check(t.snapshot().pendingCount == 2, "T05 two Pending entries coexist");
}

void testT06Reentry()
{
    Table t;
    const auto r = t.tryReserve(inactiveKey(3), false);
    check(r.reserved(), "T06 seed reserve");
    const auto reenter = t.tryReserve(inactiveKey(4), false);
    check(! reenter.reserved() && reenter.result.outcome == Outcome::RejectedReentrantInProgress,
          "T06 different key rejected while Reserved exists");
    const auto same = t.tryReserve(inactiveKey(3), false);
    check(! same.reserved() && same.result.outcome == Outcome::RejectedReentrantInProgress,
          "T06 same key rejected while Reserved exists");
}

void testT07MultiplePendingIdentityConflict()
{
    Table t;
    IdlePublishAttemptTestAccess::injectPending(t, activeKey(7), 31);
    IdlePublishAttemptTestAccess::injectPending(t, activeKey(7), 32);
    const auto r = t.tryReserve(activeKey(7), false);
    check(! r.reserved() && r.result.outcome == Outcome::RejectedIdentityConflict
              && r.result.sequenceId == 0,
          "T07 multiple Pending same key rejected IdentityConflict");
    check(t.snapshot().pendingCount == 2, "T07 table not modified");
}

void testT08InvalidKeys()
{
    Table t;
    const auto inactiveZero = t.tryReserve(inactiveKey(0), false);
    check(! inactiveZero.reserved()
              && inactiveZero.result.outcome == Outcome::RejectedInvalidWorldSequence,
          "T08 inactive 0 invalid world sequence");
    const auto activeZero = t.tryReserve(activeKey(0), false);
    check(! activeZero.reserved()
              && activeZero.result.outcome == Outcome::RejectedIdentityConflict,
          "T08 active 0 identity conflict");
    const Key unknown { static_cast<KeyKind>(99), 5 };
    const auto unknownResult = t.tryReserve(unknown, false);
    check(! unknownResult.reserved()
              && unknownResult.result.outcome == Outcome::RejectedIdentityConflict,
          "T08 unknown kind identity conflict");
    check(t.snapshot().occupiedCount == 0, "T08 invalid keys do not change table");
}

void testT09CapacityBoundary()
{
    Table t;
    for (std::size_t i = 0; i < Table::kCapacity; ++i)
    {
        const auto r = t.tryReserve(activeKey(100 + i), false);
        check(r.reserved(), "T09 reserve fills a slot");
        check(t.bindPending(r.reservation, static_cast<Seq>(1000 + i))
                  == Table::BindOutcome::Bound,
              "T09 bind fills Pending");
        const auto snap = t.snapshot();
        check(snap.reservedCount == 0 && snap.pendingCount == i + 1,
              "T09 reserved returns 0 after each bind");
    }

    const auto snapFull = t.snapshot();
    check(snapFull.pendingCount == Table::kCapacity
              && snapFull.occupiedCount == Table::kCapacity,
          "T09 all slots Pending");

    const auto full = t.tryReserve(activeKey(999), false);
    check(! full.reserved() && full.result.outcome == Outcome::RejectedCapacityFull
              && full.result.sequenceId == 0,
          "T09 new key rejected CapacityFull");
    check(t.snapshot().pendingCount == Table::kCapacity, "T09 no eviction on full");

    const auto dup = t.tryReserve(activeKey(100), false);
    check(! dup.reserved() && dup.result.outcome == Outcome::AlreadyPendingBaseline
              && dup.result.sequenceId == 1000,
          "T09 duplicate checked before capacity");

    check(t.completeOnReceipt(1000) == Table::CompletionOutcome::Completed,
          "T09 complete frees one slot");
    const auto retry = t.tryReserve(activeKey(998), false);
    check(retry.reserved(), "T09 retry succeeds after free slot");
}

void testT11CompletionMismatchAndDuplicate()
{
    Table t;
    const auto r = t.tryReserve(inactiveKey(8), false);
    check(t.bindPending(r.reservation, 50) == Table::BindOutcome::Bound, "T11 seed bound");
    check(t.completeOnReceipt(49) == Table::CompletionOutcome::NoMatch,
          "T11 stale seq 49 no-op");
    check(t.snapshot().entries[r.reservation.slot].state == State::Pending,
          "T11 stale seq does not delete Pending");
    check(t.completeOnReceipt(50) == Table::CompletionOutcome::Completed,
          "T11 first matching completion completes");
    check(t.completeOnReceipt(50) == Table::CompletionOutcome::NoMatch,
          "T11 second duplicate completion no-op");
}

void testT12TerminalDiscard()
{
    Table t;
    const auto pending = t.tryReserve(activeKey(12), false);
    check(pending.reserved(), "T12 reserve pending seed");
    check(t.bindPending(pending.reservation, 60) == Table::BindOutcome::Bound,
          "T12 bind pending seed");
    const auto reserved = t.tryReserve(activeKey(13), false);
    check(reserved.reserved(), "T12 reserve reserved seed");
    t.terminalDiscardForShutdown();
    const auto snap = t.snapshot();
    check(snap.terminalShutdown && snap.occupiedCount == 0 && snap.reservedCount == 0
              && snap.pendingCount == 0,
          "T12 terminal discard clears all and latches");

    t.terminalDiscardForShutdown();
    check(t.snapshot().terminalShutdown && t.snapshot().occupiedCount == 0,
          "T12 terminal discard idempotent");

    const auto later = t.tryReserve(activeKey(14), false);
    check(! later.reserved() && later.result.outcome == Outcome::RejectedShutdown,
          "T12 reserve after terminal rejected shutdown");
    check(t.bindPending(pending.reservation, 61) == Table::BindOutcome::RejectedTerminal,
          "T12 bind after terminal rejected terminal");
    t.cancelReservation(reserved.reservation);
    check(t.snapshot().occupiedCount == 0, "T12 cancel after terminal no resurrection");
    check(t.completeOnReceipt(60) == Table::CompletionOutcome::NoMatch,
          "T12 complete after terminal no-op");
}

void testT13StaleTokenAndCancel()
{
    Table t;
    const auto first = t.tryReserve(activeKey(20), false);
    check(first.reserved(), "T13 reserve first");
    t.cancelReservation(first.reservation);
    check(t.bindPending(first.reservation, 70) == Table::BindOutcome::StaleReservation,
          "T13 old token after cancel StaleReservation");
    check(t.snapshot().occupiedCount == 0, "T13 old bind does not create Pending");

    const auto second = t.tryReserve(activeKey(20), false);
    check(second.reserved() && second.reservation.generation != first.reservation.generation,
          "T13 new reservation has new generation");
    t.cancelReservation(first.reservation);
    check(t.snapshot().entries[second.reservation.slot].state == State::Reserved,
          "T13 stale cancel does not cancel current Reservation");
    check(t.completeOnReceipt(70) == Table::CompletionOutcome::NoMatch,
          "T13 complete during Reserved is no-op");
    check(t.snapshot().entries[second.reservation.slot].state == State::Reserved,
          "T13 Reserved preserved after complete attempt");
    check(t.bindPending(second.reservation, 71) == Table::BindOutcome::Bound,
          "T13 current token binds");
    t.cancelReservation(second.reservation);
    check(t.snapshot().entries[second.reservation.slot].state == State::Pending,
          "T13 cancel does not touch Pending");
}

// PR2-T33: state invariant snapshot across normal/failure/terminal operations.
void testT33StateInvariants()
{
    Table t;
    const auto checkInvariants = [&t](const char* where)
    {
        const auto snap = t.snapshot();
        std::size_t reserved = 0;
        std::size_t pending = 0;
        const Key pendingKeys[Table::kCapacity] = {
            activeKey(0), activeKey(0), activeKey(0), activeKey(0),
            activeKey(0), activeKey(0), activeKey(0), activeKey(0) };
        (void) pendingKeys;
        bool ok = snap.occupiedCount <= Table::kCapacity;
        for (std::size_t i = 0; i < Table::kCapacity; ++i)
        {
            const auto& en = snap.entries[i];
            if (en.state == State::Reserved)
            {
                ++reserved;
                ok = ok && en.publishSequence == 0 && en.reservationGeneration > 0;
            }
            else if (en.state == State::Pending)
            {
                ++pending;
                ok = ok && en.publishSequence != 0 && en.key.value != 0;
                for (std::size_t j = 0; j < i; ++j)
                {
                    const auto& other = snap.entries[j];
                    if (other.state == State::Pending)
                    {
                        ok = ok && !(other.key == en.key);
                        ok = ok && other.publishSequence != en.publishSequence;
                    }
                }
            }
            else
            {
                ok = ok && en.publishSequence == 0 && en.reservationGeneration == 0
                    && en.key.value == 0;
            }
        }
        ok = ok && reserved == snap.reservedCount && reserved <= 1
            && pending == snap.pendingCount
            && snap.occupiedCount == reserved + pending;
        check(ok, where);
    };

    checkInvariants("T33 empty invariants");
    const auto r1 = t.tryReserve(activeKey(101), false);
    checkInvariants("T33 Reserved invariants");
    check(t.bindPending(r1.reservation, 9001) == Table::BindOutcome::Bound,
          "T33 bind first Pending");
    checkInvariants("T33 Pending invariants");
    const auto r2 = t.tryReserve(activeKey(101), false);
    check(! r2.reserved() && r2.result.outcome == Outcome::AlreadyPendingBaseline,
          "T33 duplicate rejected without state change");
    checkInvariants("T33 duplicate invariants");
    const auto r3 = t.tryReserve(activeKey(102), false);
    check(r3.reserved(), "T33 second key Reserved");
    checkInvariants("T33 Pending+Reserved invariants");
    t.cancelReservation(r3.reservation);
    checkInvariants("T33 cancel invariants");
    check(t.completeOnReceipt(9001) == Table::CompletionOutcome::Completed,
          "T33 complete Pending");
    checkInvariants("T33 after completion invariants");
    t.terminalDiscardForShutdown();
    const auto terminalSnap = t.snapshot();
    check(terminalSnap.terminalShutdown && terminalSnap.occupiedCount == 0,
          "T33 terminal shutdown all Free");
    checkInvariants("T33 terminal invariants");
}

// PR2-T40: terminalDiscard from an arbitrary NonRT thread (mutex serialized, idempotent).
void testT40TerminalDiscardFromNonRtThread()
{
    Table t;
    const auto pending = t.tryReserve(activeKey(40), false);
    check(pending.reserved(), "T40 Pending seed reserve");
    check(t.bindPending(pending.reservation, 4000) == Table::BindOutcome::Bound,
          "T40 Pending seed bind");
    const auto reserved = t.tryReserve(activeKey(41), false);
    check(reserved.reserved(), "T40 Reserved seed");

    std::mutex gateMutex;
    std::condition_variable gateCv;
    bool workerReady = false;
    bool mainGo = false;
    std::thread worker([&] {
        {
            std::lock_guard<std::mutex> lk(gateMutex);
            workerReady = true;
        }
        gateCv.notify_all();
        {
            std::unique_lock<std::mutex> lk(gateMutex);
            gateCv.wait(lk, [&] { return mainGo; });
        }
        t.terminalDiscardForShutdown();
        t.terminalDiscardForShutdown(); // idempotent second discard
    });
    {
        std::unique_lock<std::mutex> lk(gateMutex);
        gateCv.wait(lk, [&] { return workerReady; });
        mainGo = true;
    }
    gateCv.notify_all();
    worker.join();
    const auto snap = t.snapshot();
    check(snap.terminalShutdown && snap.occupiedCount == 0 && snap.reservedCount == 0
              && snap.pendingCount == 0,
          "T40 NonRT worker terminal discard clears all entries and is idempotent");
    check(t.completeOnReceipt(4000) == Table::CompletionOutcome::NoMatch,
          "T40 late completeOnReceipt after terminal is no-op");
    check(t.tryReserve(activeKey(42), false).result.outcome == Outcome::RejectedShutdown,
          "T40 reserve after terminal rejected Shutdown");
}

void testT14SnapshotIndependence()
{
    Table t;
    const auto r = t.tryReserve(activeKey(30), false);
    const auto snapshot = t.snapshot();
    check(t.bindPending(r.reservation, 80) == Table::BindOutcome::Bound, "T14 mutate after snapshot");
    check(snapshot.entries[r.reservation.slot].state == State::Reserved
              && snapshot.pendingCount == 0,
          "T14 snapshot is a value copy");
    const auto snapshot2 = t.snapshot();
    t.terminalDiscardForShutdown();
    check(! snapshot2.terminalShutdown && snapshot2.pendingCount == 1,
          "T14 second snapshot independent of later terminal discard");
}

void testT60ReservedToPendingAndDefensive()
{
    Table t;
    const auto r = t.tryReserve(inactiveKey(42), false);
    check(r.reserved(), "T60 reserve");
    auto badToken = r.reservation;
    badToken.generation += 1;
    check(t.bindPending(badToken, 90) == Table::BindOutcome::StaleReservation,
          "T60 bad token StaleReservation");
    check(t.bindPending(r.reservation, 0) == Table::BindOutcome::InvalidSequence,
          "T60 seq 0 InvalidSequence");
    check(t.snapshot().entries[r.reservation.slot].state == State::Reserved,
          "T60 invalid bind leaves Reserved");
    check(t.completeOnReceipt(90) == Table::CompletionOutcome::NoMatch,
          "T60 complete on Reserved no-op");
    check(t.bindPending(r.reservation, 91) == Table::BindOutcome::Bound, "T60 bind Bound");
    const auto snap = t.snapshot();
    check(snap.entries[r.reservation.slot].state == State::Pending
              && snap.entries[r.reservation.slot].publishSequence == 91,
          "T60 snapshot Pending seq 91");
    check(t.completeOnReceipt(91) == Table::CompletionOutcome::Completed,
          "T60 complete Completed");
    check(t.completeOnReceipt(91) == Table::CompletionOutcome::NoMatch,
          "T60 second complete NoMatch");

    // Defensive bind seq==0: table rejects and leaves token cancelable by helper guard.
    Table t2;
    const auto r2 = t2.tryReserve(inactiveKey(43), false);
    check(t2.bindPending(r2.reservation, 0) == Table::BindOutcome::InvalidSequence,
          "T60 defensive seq0 bind InvalidSequence");
    t2.cancelReservation(r2.reservation);
    check(t2.snapshot().occupiedCount == 0,
          "T60 defensive seq0 reservation can be cancelled");
}

void testT61SequenceConflict()
{
    Table t;
    const auto seed = t.tryReserve(activeKey(61), false);
    check(t.bindPending(seed.reservation, 123) == Table::BindOutcome::Bound, "T61 seed bound");
    const auto second = t.tryReserve(activeKey(62), false);
    check(second.reserved(), "T61 second reserve");
    check(t.bindPending(second.reservation, 123) == Table::BindOutcome::SequenceConflict,
          "T61 duplicate sequence rejected SequenceConflict");
    const auto snap = t.snapshot();
    check(snap.entries[seed.reservation.slot].state == State::Pending
              && snap.entries[second.reservation.slot].state == State::Reserved,
          "T61 sequence conflict leaves both slots unchanged");
    check(t.hasSequenceConflict(123), "T61 hasSequenceConflict detects existing Pending");
    check(! t.hasSequenceConflict(124), "T61 hasSequenceConflict ignores missing seq");
}

void testT65PinInsertOutcomeMapping()
{
    using TryInsertOutcome = AudioEngine::TryInsertOutcome;
    check(AudioEngine::idlePublishOutcomeForPinInsertOutcome(TryInsertOutcome::Inserted)
              == Outcome::EnqueuedNew, "T65 Inserted maps EnqueuedNew");
    check(AudioEngine::idlePublishOutcomeForPinInsertOutcome(TryInsertOutcome::InvalidArgument)
              == Outcome::RejectedInvalidPin, "T65 InvalidArgument maps RejectedInvalidPin");
    check(AudioEngine::idlePublishOutcomeForPinInsertOutcome(TryInsertOutcome::RejectedFull)
              == Outcome::RejectedPinRegistryFull, "T65 RejectedFull maps RejectedPinRegistryFull");
    check(AudioEngine::idlePublishOutcomeForPinInsertOutcome(TryInsertOutcome::RejectedAdmissionClosed)
              == Outcome::RejectedPinRegistryClosed,
          "T65 RejectedAdmissionClosed maps RejectedPinRegistryClosed");
    check(AudioEngine::idlePublishOutcomeForPinInsertOutcome(TryInsertOutcome::RejectedGenerationExhausted)
              == Outcome::RejectedPinRegistryExhausted,
          "T65 RejectedGenerationExhausted maps RejectedPinRegistryExhausted");
    check(AudioEngine::idlePublishOutcomeForPinInsertOutcome(TryInsertOutcome::RejectedEpochUnavailable)
              == Outcome::RejectedPinRegistryExhausted,
          "T65 RejectedEpochUnavailable maps RejectedPinRegistryExhausted");
    check(AudioEngine::isIdlePublishEnqueuedOutcome(Outcome::EnqueuedNew)
              && AudioEngine::isIdlePublishEnqueuedOutcome(Outcome::EnqueuedNewBindRejected)
              && ! AudioEngine::isIdlePublishEnqueuedOutcome(Outcome::AlreadyPendingBaseline),
          "T65 enqueue success outcome classification");
}
} // namespace

int main()
{
    testT01NormalCycle();
    testT02ReserveCancel();
    testT03T04Duplicate();
    testT05Coexistence();
    testT06Reentry();
    testT07MultiplePendingIdentityConflict();
    testT08InvalidKeys();
    testT09CapacityBoundary();
    testT11CompletionMismatchAndDuplicate();
    testT12TerminalDiscard();
    testT13StaleTokenAndCancel();
    testT33StateInvariants();
    testT40TerminalDiscardFromNonRtThread();
    testT14SnapshotIndependence();
    testT60ReservedToPendingAndDefensive();
    testT61SequenceConflict();
    testT65PinInsertOutcomeMapping();

    std::printf("IdlePublishAttemptTests: checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
