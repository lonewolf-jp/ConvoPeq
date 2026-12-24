//==============================================================================
// PendingPublishPinRegistryTests.cpp
//
// PR-1 (R5R2_43) PinToken / Registry contract tests.
//   R-01..R-11 : registry token, insertion, release, slot reuse, admission, drain
//   R-12       : rejection precedence classification (composite rejection cases)
//   C-01..C-05 : receipt / cleanup competition and stale-token effects
//   S-01..S-04 : admission/receipt/shutdown state separation and idempotence
//   S-05       : Registry-only joinFailurePinsRetained contract (PR-4 E2E is NOT verified here)
//   T-01..T-07 : source contract checks
//
// S-05..S-07 E2E safety is owned by PR-4. This test only checks the PR-1
// Registry connection point and does not claim that Coordinator join failure,
// CoordinatorLoop retention, AudioEngine retention, retry, or retention cells
// are implemented or verified.
//==============================================================================
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>
#include "audioengine/AudioEngine.h"
#ifndef CONVOPEQ_REPO_ROOT
#error "CONVOPEQ_REPO_ROOT must be defined by the build (repository root path)"
#endif
#if ! defined (CONVOPEQ_PENDING_PUBLISH_PIN_REGISTRY_TEST_ACCESS) \
    || ! CONVOPEQ_PENDING_PUBLISH_PIN_REGISTRY_TEST_ACCESS
#error "CONVOPEQ_PENDING_PUBLISH_PIN_REGISTRY_TEST_ACCESS=1 must be defined for this test target"
#endif
// Test-only constructor and proof/fault helpers are guarded by the dedicated
// test-access macro. This friend is intentionally outside the anonymous namespace
// so its name matches the friend declaration inside PendingPublishPinRegistry when
// that macro is enabled.
struct PendingPublishPinRegistryTestAccess
{
    using Registry = AudioEngine::PendingPublishPinRegistry;
    using Identity = Registry::PinRegistryIdentity;
    using Probe = Registry::PinRegistryEpochProbe;
    using State = Registry::LifecycleState;
    using JoinProof = Registry::JoinProofToken;
    using FinalOutcome = Registry::FinalDrainOutcome;
    static State lifecycleState (const Registry&) noexcept;
    static Registry make (std::uint64_t anchorId,
                          std::uint64_t registryEpoch,
                          bool epochAvailable,
                          std::uint64_t nextGeneration,
                          std::uint64_t highestIssuedGeneration,
                          bool generationExhausted,
                          Registry::LifecycleState state) noexcept
    {
        return Registry (Identity { anchorId, registryEpoch },
                         Probe {},
                         epochAvailable,
                         nextGeneration,
                         highestIssuedGeneration,
                         generationExhausted,
                         state);
    }
    static JoinProof issueJoinProof (const Registry&, std::uint64_t) noexcept;
    static JoinProof issueCurrentJoinProof (const Registry&) noexcept;
    static JoinProof issueWrongIssuerJoinProof (const Registry&, std::uint64_t) noexcept;
    static std::uint64_t shutdownAttemptId (const Registry&) noexcept;
    static bool setEntryToken (Registry&, std::size_t, const Registry::PinToken&) noexcept;
    static FinalOutcome finalDrainWithPreReleaseFailure (Registry&, const JoinProof&) noexcept;
};

namespace
{
int g_failures = 0;

void check (bool cond, const char* what)
{
    std::printf ("  %s: %s\n", cond ? "ok  " : "FAIL", what);

    if (! cond)
        ++g_failures;
}

using Registry = AudioEngine::PendingPublishPinRegistry;
using Waiter   = AudioEngine::PublishReceiptWaiter;
using Pin      = convo::isr::DSPHandlePin;
using Seq      = convo::isr::PublicationSequenceId;
using Token    = Registry::PinToken;
using ReleaseOutcome = Registry::ReleaseByTokenOutcome;
using InsertOutcome  = Registry::TryInsertOutcome;
using Reason         = Registry::ReleaseReason;

bool isZeroToken (const Token& token) noexcept
{
    return token.processAnchorId == 0
        && token.registryEpoch == 0
        && token.generation == 0;
}

bool isValidToken (const Token& token) noexcept
{
    return token.processAnchorId != 0
        && token.registryEpoch != 0
        && token.generation != 0;
}

bool countersEqual (const Registry::Counters& a, const Registry::Counters& b) noexcept
{
    return a.inserted == b.inserted
        && a.releasedByReceipt == b.releasedByReceipt
        && a.releasedByShutdown == b.releasedByShutdown
        && a.rejectedFull == b.rejectedFull
        && a.rejectedShutdown == b.rejectedShutdown
        && a.removedByEnqueueFailure == b.removedByEnqueueFailure
        && a.maxPending == b.maxPending;
}

// 実物の DSPHandleRuntime から pin を作る。DSP 本体は不要（pin は slot と世代だけを見る）。
// 宣言順序: pool → registry。registry が先に破棄され、runtime 破棄後に pin を触らない。
struct PinPool
{
    convo::isr::DSPHandleRuntime runtime;
    std::vector<convo::isr::DSPHandle> handles;

    explicit PinPool (int count)
    {
        handles.reserve (static_cast<std::size_t> (count));

        for (int i = 0; i < count; ++i)
        {
            void* const fake = reinterpret_cast<void*> (
                static_cast<std::uintptr_t> (0x10000u) + static_cast<std::uintptr_t> (i) * 0x100u);
            handles.push_back (runtime.create (fake));
        }
    }

    [[nodiscard]] Pin pin (int index) { return runtime.tryPin (handles[static_cast<std::size_t> (index)]); }

    [[nodiscard]] std::uint32_t pinned (int index) const
    {
        return runtime.pinnedCount (handles[static_cast<std::size_t> (index)].slot);
    }
};

// ---- R-01: token identity / type constraint / successful ownership transfer ----
void checkTokenIssueSuccess()
{
    static_assert (sizeof (Token) == 24, "PinToken must be 24 bytes");
    static_assert (std::is_trivially_copyable_v<Token>, "PinToken must be trivially copyable");

    PinPool pool (1);
    Registry registry;

    Pin pin = pool.pin (0);
    Token token {};

    check (static_cast<bool> (pin), "R-01 pin acquired from DSPHandleRuntime");
    check (registry.tryInsert (1, pin, token) == InsertOutcome::Inserted, "R-01 tryInsert(1) succeeds");
    check (isValidToken (token), "R-01 successful token has three nonzero fields");
    check (token.generation == 1u, "R-01 default registry starts generation at 1");
    check (! pin, "R-01 tryInsert moves the pin (caller no longer owns it)");
    check (registry.pendingCount() == 1u, "R-01 pendingCount == 1");
    check (pool.pinned (0) == 1u, "R-01 the DSP slot stays pinned exactly once");

    const auto counters = registry.counters();
    check (counters.inserted == 1u && counters.maxPending == 1u,
           "R-01 counters record inserted/maxPending");

    const Token tokenCopy = token;
    check (registry.releaseByToken (tokenCopy, Reason::EnqueueFailure) == ReleaseOutcome::Released,
           "R-01 token copy releases the matching active entry once");
    check (registry.pendingCount() == 0u && pool.pinned (0) == 0u,
           "R-01 Released clears entry and releases pin");
}

// ---- R-02: all failure paths keep outToken zero and pin/caller ownership ----
void checkInsertFailurePostconditions()
{
    PinPool pool (2);
    Registry registry;

    Pin validPin = pool.pin (0);
    Token token {};

    check (registry.tryInsert (0, validPin, token) == InsertOutcome::InvalidArgument,
           "R-02 seqId == 0 is InvalidArgument");
    check (isZeroToken (token), "R-02 InvalidArgument leaves outToken zero");
    check (static_cast<bool> (validPin), "R-02 InvalidArgument keeps pin owned by caller");
    check (registry.pendingCount() == 0u && registry.counters().inserted == 0u,
           "R-02 InvalidArgument has no registry side effect");

    Pin validPin2 = pool.pin (1);
    Token successToken {};
    check (registry.tryInsert (2, validPin2, successToken) == InsertOutcome::Inserted,
           "R-02 insertion succeeds after failed attempt");
    check (successToken.generation == 1u,
           "R-02 failed InvalidArgument did not consume generation");

    registry.closeNewEntryAdmission();
    Pin closedPin = pool.pin (0);
    Token closedToken {};
    if (closedPin)
    {
        check (registry.tryInsert (3, closedPin, closedToken) == InsertOutcome::RejectedAdmissionClosed,
               "R-02 admission closed rejects insertion");
        check (isZeroToken (closedToken), "R-02 rejected admission leaves outToken zero");
        check (static_cast<bool> (closedPin), "R-02 rejected admission keeps pin owned by caller");
        check (pool.pinned (0) == 2u, "R-02 rejected pin remains pinned by caller plus active entry");
    }
    else
    {
        check (false, "R-02 second slot pin acquired for admission-closed test");
    }

    check (registry.releaseByToken (successToken, Reason::ReceiptCompleted) == ReleaseOutcome::Released,
           "R-02 active token releases after rejection checks");
}

// ---- R-02 (capacity): full rejection keeps outToken zero and pin owned ----
void checkCapacityFailurePreservesOwnership()
{
    PinPool pool (9);
    Registry registry;

    Token tokens[8] {};
    for (int i = 0; i < 8; ++i)
    {
        Pin pin = pool.pin (i);
        check (registry.tryInsert (static_cast<Seq> (i + 1), pin, tokens[static_cast<std::size_t> (i)])
                   == InsertOutcome::Inserted,
               "R-02 capacity fill insert succeeds");
    }

    Pin ninth = pool.pin (8);
    Token ninthToken {};
    const auto before = registry.counters();
    check (registry.tryInsert (9, ninth, ninthToken) == InsertOutcome::RejectedFull,
           "R-02 ninth insert is RejectedFull");
    check (isZeroToken (ninthToken), "R-02 RejectedFull leaves outToken zero");
    check (static_cast<bool> (ninth), "R-02 RejectedFull keeps pin owned by caller");
    check (registry.pendingCount() == 8u && pool.pinned (8) == 1u,
           "R-02 RejectedFull adds no entry and keeps caller pin pinned");
    check (registry.counters().inserted == before.inserted
               && registry.counters().rejectedFull == before.rejectedFull + 1u,
           "R-02 RejectedFull only increments rejectedFull diagnostic");

    check (registry.releaseByToken (tokens[0], Reason::EnqueueFailure) == ReleaseOutcome::Released,
           "R-02 release one entry before retrying full rejection victim");
    check (registry.tryInsert (9, ninth, ninthToken) == InsertOutcome::Inserted,
           "R-02 ninth insert succeeds after capacity is freed");
    check (ninthToken.generation == 9u,
           "R-02 failed capacity attempt did not consume generation (next == 9)");
    check (! ninth, "R-02 successful retry moves caller pin into registry");

    registry.drainAllForShutdown();
    for (int i = 0; i < 9; ++i)
        check (pool.pinned (i) == 0u, "R-02 shutdown releases all pins after capacity test");
}

// ---- R-03: zero token is InvalidToken and has no side effects ----
void checkZeroTokenRelease()
{
    PinPool pool (1);
    Registry registry;

    Pin pin = pool.pin (0);
    Token token {};

    check (registry.tryInsert (7, pin, token) == InsertOutcome::Inserted,
           "R-03 token inserted for zero-token test");

    const auto beforeCounters = registry.counters();
    const Token zero {};

    check (registry.releaseByToken (zero, Reason::EnqueueFailure) == ReleaseOutcome::InvalidToken,
           "R-03 PinToken{} is InvalidToken");
    check (registry.pendingCount() == 1u && pool.pinned (0) == 1u,
           "R-03 zero token leaves entry and pin unchanged");
    check (countersEqual (registry.counters(), beforeCounters),
           "R-03 zero token leaves counters unchanged");

    check (registry.releaseByToken (token, Reason::EnqueueFailure) == ReleaseOutcome::Released,
           "R-03 valid token still releases after zero-token attempt");
}

// ---- R-04: stale token is idempotent and never touches another entry ----
void checkStaleTokenRelease()
{
    PinPool pool (2);
    Registry registry;

    Pin pinA = pool.pin (0);
    Token tokenA {};
    check (registry.tryInsert (10, pinA, tokenA) == InsertOutcome::Inserted,
           "R-04 first token inserted");

    check (registry.releaseByToken (tokenA, Reason::EnqueueFailure) == ReleaseOutcome::Released,
           "R-04 first release succeeds");
    const auto afterFirst = registry.counters();

    check (registry.releaseByToken (tokenA, Reason::ReceiptCompleted) == ReleaseOutcome::StaleToken,
           "R-04 second release of released token is StaleToken");
    check (registry.pendingCount() == 0u && pool.pinned (0) == 0u,
           "R-04 stale release does not disturb released pin/count");
    check (countersEqual (registry.counters(), afterFirst),
           "R-04 stale release leaves counters unchanged");

    Pin pinB = pool.pin (1);
    Token tokenB {};
    check (registry.tryInsert (11, pinB, tokenB) == InsertOutcome::Inserted,
           "R-04 a new entry is inserted after stale attempt");
    const auto beforeStaleB = registry.counters();
    check (registry.releaseByToken (tokenA, Reason::EnqueueFailure) == ReleaseOutcome::StaleToken,
           "R-04 stale token remains stale after a new entry exists");
    check (registry.pendingCount() == 1u && pool.pinned (1) == 1u,
           "R-04 stale token does not touch the new entry or pin");
    check (countersEqual (registry.counters(), beforeStaleB),
           "R-04 stale token does not change counters");
    check (registry.releaseByToken (tokenB, Reason::ReceiptCompleted) == ReleaseOutcome::Released,
           "R-04 second valid token releases cleanly");
}

// ---- R-05: invalid / cross-registry / unissued token classification ----
void checkInvalidCrossRegistryUnissued()
{
    PinPool pool (2);
    Registry registry;

    Pin pin = pool.pin (0);
    Token active {};
    check (registry.tryInsert (20, pin, active) == InsertOutcome::Inserted,
           "R-05 active token inserted");

    const auto beforeInvalid = registry.counters();

    Token partial = active;
    partial.registryEpoch = 0;
    check (registry.releaseByToken (partial, Reason::EnqueueFailure) == ReleaseOutcome::InvalidToken,
           "R-05 partial token with zero field is InvalidToken");

    Token wrongAnchor = active;
    wrongAnchor.processAnchorId += 1u;
    check (registry.releaseByToken (wrongAnchor, Reason::EnqueueFailure) == ReleaseOutcome::InvalidToken,
           "R-05 different process anchor is InvalidToken");

    Token unprovedEpoch = active;
    unprovedEpoch.registryEpoch = std::numeric_limits<std::uint64_t>::max();
    check (registry.releaseByToken (unprovedEpoch, Reason::EnqueueFailure) == ReleaseOutcome::InvalidToken,
           "R-05 unproved epoch is InvalidToken");
    check (countersEqual (registry.counters(), beforeInvalid),
           "R-05 invalid/cross/unissued attempts leave first registry counters unchanged");

    check (registry.releaseByToken (active, Reason::EnqueueFailure) == ReleaseOutcome::Released,
           "R-05 original registry token releases");
    const auto afterOriginalRelease = registry.counters();

    Registry otherRegistry;
    Pin otherPin = pool.pin (1);
    Token otherToken {};
    check (otherRegistry.tryInsert (21, otherPin, otherToken) == InsertOutcome::Inserted,
           "R-05 second registry token inserted");
    check (otherToken.registryEpoch != active.registryEpoch,
           "R-05 default registries receive distinct registryEpoch");
    check (registry.releaseByToken (otherToken, Reason::EnqueueFailure) == ReleaseOutcome::CrossRegistryToken,
           "R-05 other registry epoch is CrossRegistryToken");
    check (registry.pendingCount() == 0u && pool.pinned (1) == 1u,
           "R-05 CrossRegistryToken does not touch first registry or second pin");
    check (countersEqual (registry.counters(), afterOriginalRelease),
           "R-05 CrossRegistryToken leaves first registry counters unchanged");

    Registry fresh;
    Pin freshPin = pool.pin (0);
    Token freshToken {};
    check (fresh.tryInsert (22, freshPin, freshToken) == InsertOutcome::Inserted,
           "R-05 fresh registry token inserted");
    Token unissuedInFresh = freshToken;
    unissuedInFresh.generation = 99u;
    check (fresh.releaseByToken (unissuedInFresh, Reason::EnqueueFailure) == ReleaseOutcome::UnissuedGeneration,
           "R-05 fresh registry token generation above highest is UnissuedGeneration");
    check (fresh.pendingCount() == 1u && pool.pinned (0) == 1u,
           "R-05 UnissuedGeneration leaves active entry/pin unchanged");
    check (fresh.releaseByToken (freshToken, Reason::EnqueueFailure) == ReleaseOutcome::Released,
           "R-05 fresh registry active token releases");
    check (otherRegistry.releaseByToken (otherToken, Reason::EnqueueFailure) == ReleaseOutcome::Released,
           "R-05 second registry token releases cleanly");
}

// ---- R-06: generation exhaustion ----
void checkGenerationExhaustion()
{
    PinPool pool (2);
    Registry registry = PendingPublishPinRegistryTestAccess::make (
        0x51A0u, 7u, true,
        std::numeric_limits<std::uint64_t>::max(),
        std::numeric_limits<std::uint64_t>::max() - 1u,
        false, Registry::LifecycleState::AdmissionOpen);

    Pin pin0 = pool.pin (0);
    Token token0 {};
    check (registry.tryInsert (30, pin0, token0) == InsertOutcome::Inserted,
           "R-06 first insert consumes UINT64_MAX generation");
    check (token0.generation == std::numeric_limits<std::uint64_t>::max(),
           "R-06 token carries exhausted generation");

    Pin pin1 = pool.pin (1);
    Token token1 {};
    check (registry.tryInsert (31, pin1, token1) == InsertOutcome::RejectedGenerationExhausted,
           "R-06 next insert is rejected as generation exhausted");
    check (isZeroToken (token1), "R-06 rejected insert leaves outToken zero");
    check (static_cast<bool> (pin1), "R-06 rejected insert keeps pin owned by caller");
    check (registry.pendingCount() == 1u && pool.pinned (1) == 1u,
           "R-06 rejected insert does not add entry or pin");

    check (registry.releaseByToken (token0, Reason::ShutdownDrain) == ReleaseOutcome::Released,
           "R-06 active token at UINT64_MAX releases after exhaustion");
    check (registry.releaseByToken (token0, Reason::ShutdownDrain) == ReleaseOutcome::StaleToken,
           "R-06 released max-generation token is StaleToken");
    check (registry.pendingCount() == 0u && pool.pinned (0) == 0u,
           "R-06 released max-generation entry/pin is cleared");
    check (registry.tryInsert (32, pin1, token1) == InsertOutcome::RejectedGenerationExhausted,
           "R-06 registry remains exhausted after release");
}

// ---- R-07: double release of the same token ----
void checkDoubleRelease()
{
    PinPool pool (1);
    Registry registry;

    Pin pin = pool.pin (0);
    Token token {};
    check (registry.tryInsert (40, pin, token) == InsertOutcome::Inserted,
           "R-07 token inserted");

    check (registry.releaseByToken (token, Reason::EnqueueFailure) == ReleaseOutcome::Released,
           "R-07 first release succeeds");
    const auto counters = registry.counters();
    check (registry.releaseByToken (token, Reason::EnqueueFailure) == ReleaseOutcome::StaleToken,
           "R-07 second release is StaleToken");
    check (pool.pinned (0) == 0u, "R-07 pin released exactly once");
    check (countersEqual (registry.counters(), counters),
           "R-07 second release does not double count");
}

// ---- R-08: entry slot reuse cannot resurrect old token ----
void checkEntrySlotReuse()
{
    PinPool pool (3);
    Registry registry;

    Pin pinA = pool.pin (0);
    Token tokenA {};
    check (registry.tryInsert (50, pinA, tokenA) == InsertOutcome::Inserted,
           "R-08 entry A inserted");
    Pin pinB = pool.pin (1);
    Token tokenB {};
    check (registry.tryInsert (51, pinB, tokenB) == InsertOutcome::Inserted,
           "R-08 entry B inserted");

    check (registry.releaseByToken (tokenA, Reason::EnqueueFailure) == ReleaseOutcome::Released,
           "R-08 entry A released (slot becomes reusable)");

    Pin pinC = pool.pin (2);
    Token tokenC {};
    check (registry.tryInsert (52, pinC, tokenC) == InsertOutcome::Inserted,
           "R-08 entry C inserted into reused slot");
    check (registry.pendingCount() == 2u && pool.pinned (1) == 1u && pool.pinned (2) == 1u,
           "R-08 entries B/C remain pinned");

    check (registry.releaseByToken (tokenA, Reason::ReceiptCompleted) == ReleaseOutcome::StaleToken,
           "R-08 old token A is StaleToken after slot reuse");
    check (registry.pendingCount() == 2u && pool.pinned (2) == 1u,
           "R-08 old token does not release entry C pin");

    check (registry.releaseByToken (tokenB, Reason::ReceiptCompleted) == ReleaseOutcome::Released,
           "R-08 entry B releases");
    check (registry.releaseByToken (tokenC, Reason::ReceiptCompleted) == ReleaseOutcome::Released,
           "R-08 entry C releases");
}

// ---- R-09: admission closed rejects new insert but keeps existing entry behavior ----
void checkAdmissionClosedRejectsInsert()
{
    PinPool pool (2);
    Registry registry;

    check (! registry.admissionClosed() && ! registry.shutdownDrained(),
           "R-09 initial admissionClosed=false and shutdownDrained=false");

    Pin activePin = pool.pin (0);
    Token activeToken {};
    check (registry.tryInsert (60, activePin, activeToken) == InsertOutcome::Inserted,
           "R-09 existing entry inserted before admission close");

    registry.closeNewEntryAdmission();
    check (registry.admissionClosed(), "R-09 admissionClosed becomes true");
    check (! registry.shutdownDrained(), "R-09 closing admission does not set shutdownDrained");

    const auto countersBefore = registry.counters();
    Pin rejectedPin = pool.pin (1);
    Token rejectedToken {};
    check (registry.tryInsert (61, rejectedPin, rejectedToken) == InsertOutcome::RejectedAdmissionClosed,
           "R-09 new insert after admission close is rejected");
    check (isZeroToken (rejectedToken), "R-09 rejected insert leaves outToken zero");
    check (static_cast<bool> (rejectedPin), "R-09 rejected insert leaves pin with caller");
    check (registry.pendingCount() == 1u && pool.pinned (1) == 1u,
           "R-09 rejected insert does not add entry/pin");

    const auto countersAfter = registry.counters();
    check (countersAfter.inserted == countersBefore.inserted
               && countersAfter.rejectedShutdown == countersBefore.rejectedShutdown + 1u,
           "R-09 rejected insert increments only rejectedShutdown diagnostic");

    check (registry.releaseByToken (activeToken, Reason::ReceiptCompleted) == ReleaseOutcome::Released,
           "R-09 existing entry can still release after admission close");
    check (registry.pendingCount() == 0u && pool.pinned (0) == 0u,
           "R-09 existing entry release succeeds after admission close");
}

// ---- R-10: shutdownDrained is set only after actual drain completion ----
void checkShutdownDrainedUpdate()
{
    PinPool pool (2);
    Registry registry;

    Pin pin = pool.pin (0);
    Token token {};
    check (registry.tryInsert (70, pin, token) == InsertOutcome::Inserted,
           "R-10 entry inserted");

    check (! registry.shutdownDrained(), "R-10 shutdownDrained is false before drain");
    check (registry.drainCompletedNonRt ([](Seq) { return false; }) == 0u,
           "R-10 incomplete receipt predicate removes nothing");
    check (registry.pendingCount() == 1u && pool.pinned (0) == 1u,
           "R-10 incomplete drain retains entry and pin");
    check (! registry.shutdownDrained(), "R-10 incomplete drain leaves shutdownDrained false");

    registry.closeNewEntryAdmission();
    registry.drainAllForShutdown();
    check (registry.shutdownDrained(), "R-10 completed shutdown drain sets shutdownDrained true");
    check (registry.admissionClosed(), "R-10 shutdown drain keeps admissionClosed true");
    check (registry.pendingCount() == 0u && pool.pinned (0) == 0u,
           "R-10 completed shutdown drain empties entries/pins");

    const auto beforeSecond = registry.counters();
    registry.drainAllForShutdown();
    check (countersEqual (registry.counters(), beforeSecond),
           "R-10 second shutdown drain is idempotent");
    check (registry.releaseByToken (token, Reason::ShutdownDrain) == ReleaseOutcome::StaleToken,
           "R-10 drained token is StaleToken");
}

// ---- R-11: epoch unavailable ----
void checkEpochUnavailable()
{
    PinPool pool (1);
    Registry registry = PendingPublishPinRegistryTestAccess::make (
        0x51A1u, 0u, false, 1u, 0u, false, Registry::LifecycleState::AdmissionOpen);

    Pin pin = pool.pin (0);
    Token token {};
    check (registry.tryInsert (80, pin, token) == InsertOutcome::RejectedEpochUnavailable,
           "R-11 unavailable epoch rejects insertion");
    check (isZeroToken (token), "R-11 rejected epoch insert leaves outToken zero");
    check (static_cast<bool> (pin), "R-11 rejected epoch insert keeps pin owned by caller");
    check (registry.pendingCount() == 0u, "R-11 rejected epoch insert adds no entry");
}

// ---- C-01..C-05: receipt / cleanup competition and stale effects ----
void checkReceiptCleanupCompetition()
{
    {
        PinPool pool (1);
        Registry registry;
        Pin pin = pool.pin (0);
        Token token {};
        check (registry.tryInsert (101, pin, token) == InsertOutcome::Inserted,
               "C-01 entry inserted");
        check (registry.drainCompletedNonRt ([](Seq) { return true; }) == 1u,
               "C-01 receipt completion removes entry");
        const auto before = registry.counters();
        check (registry.releaseByToken (token, Reason::EnqueueFailure) == ReleaseOutcome::StaleToken,
               "C-01 cleanup after receipt is StaleToken");
        check (registry.pendingCount() == 0u && pool.pinned (0) == 0u,
               "C-01 cleanup after receipt does not double release");
        check (countersEqual (registry.counters(), before),
               "C-01 cleanup after receipt has no counter side effect");
    }

    {
        PinPool pool (1);
        Registry registry;
        Pin pin = pool.pin (0);
        Token token {};
        check (registry.tryInsert (102, pin, token) == InsertOutcome::Inserted,
               "C-02 entry inserted");
        check (registry.releaseByToken (token, Reason::EnqueueFailure) == ReleaseOutcome::Released,
               "C-02 cleanup releases entry");
        const auto before = registry.counters();
        check (registry.drainCompletedNonRt ([](Seq) { return true; }) == 0u,
               "C-02 receipt after cleanup removes nothing");
        check (registry.pendingCount() == 0u && pool.pinned (0) == 0u,
               "C-02 receipt after cleanup leaves no pin");
        check (countersEqual (registry.counters(), before),
               "C-02 receipt after cleanup has no counter side effect");
    }

    {
        PinPool pool (1);
        Registry registry;
        Pin pin = pool.pin (0);
        Token token {};
        check (registry.tryInsert (103, pin, token) == InsertOutcome::Inserted,
               "C-03 entry inserted for concurrent receipt/cleanup");

        std::atomic<bool> go { false };
        std::atomic<int> released { 0 };
        std::atomic<int> stale { 0 };
        int receiptRemoved = 0;
        ReleaseOutcome cleanupOutcome = ReleaseOutcome::InvalidToken;

        std::thread cleanupThread ([&]
        {
            while (! go.load (std::memory_order_acquire))
                std::this_thread::yield();
            cleanupOutcome = registry.releaseByToken (token, Reason::EnqueueFailure);
            if (cleanupOutcome == ReleaseOutcome::Released)
                released.fetch_add (1, std::memory_order_release);
            else if (cleanupOutcome == ReleaseOutcome::StaleToken)
                stale.fetch_add (1, std::memory_order_release);
        });

        std::thread receiptThread ([&]
        {
            while (! go.load (std::memory_order_acquire))
                std::this_thread::yield();
            receiptRemoved = static_cast<int> (
                registry.drainCompletedNonRt ([](Seq) { return true; }));
            if (receiptRemoved == 1)
                released.fetch_add (1, std::memory_order_release);
            else if (receiptRemoved == 0)
                stale.fetch_add (1, std::memory_order_release);
        });

        go.store (true, std::memory_order_release);
        cleanupThread.join();
        receiptThread.join();

        check (released.load (std::memory_order_acquire) == 1,
               "C-03 exactly one of receipt/cleanup releases the entry");
        check (stale.load (std::memory_order_acquire) == 1,
               "C-03 the losing path observes StaleToken/no-op");
        check (registry.pendingCount() == 0u && pool.pinned (0) == 0u,
               "C-03 concurrent receipt/cleanup leaves no entry or pin");
        const auto counters = registry.counters();
        check (counters.inserted == 1u
                   && counters.releasedByReceipt + counters.removedByEnqueueFailure == 1u,
               "C-03 concurrent receipt/cleanup counts exactly one release");
        (void) cleanupOutcome;
    }

    {
        PinPool pool (2);
        Registry registry;
        Pin pinA = pool.pin (0);
        Token tokenA {};
        check (registry.tryInsert (104, pinA, tokenA) == InsertOutcome::Inserted,
               "C-04 entry A inserted");
        check (registry.releaseByToken (tokenA, Reason::EnqueueFailure) == ReleaseOutcome::Released,
               "C-04 entry A released");

        Pin pinB = pool.pin (1);
        Token tokenB {};
        check (registry.tryInsert (105, pinB, tokenB) == InsertOutcome::Inserted,
               "C-04 entry B inserted");
        const auto before = registry.counters();
        check (registry.releaseByToken (tokenA, Reason::ReceiptCompleted) == ReleaseOutcome::StaleToken,
               "C-04 stale token returns StaleToken");
        check (registry.pendingCount() == 1u && pool.pinned (1) == 1u,
               "C-04 stale token has no effect on entry B pin");
        check (countersEqual (registry.counters(), before),
               "C-04 stale token has no counter effect");
        check (registry.releaseByToken (tokenB, Reason::ReceiptCompleted) == ReleaseOutcome::Released,
               "C-04 entry B release succeeds");
    }

    {
        PinPool pool (1);
        Registry registry;
        Pin pin = pool.pin (0);
        Token token {};
        check (registry.tryInsert (106, pin, token) == InsertOutcome::Inserted,
               "C-05 entry inserted");
        check (registry.releaseByToken (token, Reason::EnqueueFailure) == ReleaseOutcome::Released,
               "C-05 first release succeeds");
        const auto before = registry.counters();
        check (registry.releaseByToken (token, Reason::EnqueueFailure) == ReleaseOutcome::StaleToken,
               "C-05 second release is StaleToken");
        check (countersEqual (registry.counters(), before),
               "C-05 second release leaves counters unchanged");
        check (pool.pinned (0) == 0u, "C-05 pin released once");
    }
}

// ---- S-01..S-04: admission / receipt / shutdown state separation ----
void checkAdmissionClosedExistingReceipt()
{
    PinPool pool (2);
    Registry registry;

    Pin first = pool.pin (0);
    Token firstToken {};
    check (registry.tryInsert (201, first, firstToken) == InsertOutcome::Inserted,
           "S-01 entry inserted before admission close");
    registry.closeNewEntryAdmission();
    check (! registry.shutdownDrained(), "S-01 admission close alone leaves shutdownDrained false");

    Pin second = pool.pin (1);
    Token secondToken {};
    check (registry.tryInsert (202, second, secondToken) == InsertOutcome::RejectedAdmissionClosed,
           "S-01 admission close rejects new insert");
    check (static_cast<bool> (second), "S-01 rejected pin remains caller-owned");

    check (registry.drainCompletedNonRt ([](Seq) { return true; }) == 1u,
           "S-01 existing receipt drain still works after admission close");
    check (registry.pendingCount() == 0u && pool.pinned (0) == 0u,
           "S-01 existing receipt releases original entry");
    check (pool.pinned (1) == 1u && ! registry.shutdownDrained(),
           "S-01 rejected caller pin remains and shutdownDrained stays false");
}

void checkShutdownReceiptCompetition()
{
    PinPool pool (2);
    Registry registry;

    Pin pin0 = pool.pin (0);
    Token token0 {};
    Pin pin1 = pool.pin (1);
    Token token1 {};
    check (registry.tryInsert (211, pin0, token0) == InsertOutcome::Inserted,
           "S-02 entry 1 inserted");
    check (registry.tryInsert (212, pin1, token1) == InsertOutcome::Inserted,
           "S-02 entry 2 inserted");

    std::atomic<bool> go { false };
    int receiptRemoved = 0;

    std::thread receiptThread ([&]
    {
        while (! go.load (std::memory_order_acquire))
            std::this_thread::yield();
        receiptRemoved = static_cast<int> (
            registry.drainCompletedNonRt ([](Seq) { return true; }));
    });
    std::thread shutdownThread ([&]
    {
        while (! go.load (std::memory_order_acquire))
            std::this_thread::yield();
        registry.drainAllForShutdown();
    });

    go.store (true, std::memory_order_release);
    receiptThread.join();
    shutdownThread.join();

    (void) receiptRemoved;
    check (registry.pendingCount() == 0u && pool.pinned (0) == 0u && pool.pinned (1) == 0u,
           "S-02 shutdown/receipt competition leaves no entry or pin");
    check (registry.shutdownDrained(),
           "S-02 shutdown drain completed and set shutdownDrained true");
    const auto counters = registry.counters();
    check (counters.inserted == 2u
               && counters.releasedByReceipt + counters.releasedByShutdown == counters.inserted,
           "S-02 shutdown/receipt competition does not double release or lose a pin");
}

using Lifecycle = Registry::LifecycleState;
using MarkOutcome = Registry::MarkJoinFailureOutcome;
using FinalOutcome = Registry::FinalDrainOutcome;
using JoinProof = Registry::JoinProofToken;

void checkShutdownDrainIdempotence()
{
    PinPool pool (1);
    Registry registry;
    Pin pin = pool.pin (0);
    Token token {};
    check (registry.tryInsert (221, pin, token) == InsertOutcome::Inserted,
           "S-03 entry inserted");
    registry.drainAllForShutdown();

    const auto before = registry.counters();
    const auto pendingBefore = registry.pendingCount();
    registry.drainAllForShutdown();
    check (countersEqual (registry.counters(), before) && registry.pendingCount() == pendingBefore,
           "S-03 second drainAllForShutdown is idempotent");
    check (registry.shutdownDrained(), "S-03 shutdownDrained remains true after second call");
    check (registry.releaseByToken (token, Reason::ShutdownDrain) == ReleaseOutcome::StaleToken,
           "S-03 token released by shutdown is StaleToken");
}

void checkIncompleteDrainRetention()
{
    PinPool pool (1);
    Registry registry;
    Pin pin = pool.pin (0);
    Token token {};
    check (registry.tryInsert (231, pin, token) == InsertOutcome::Inserted,
           "S-04 entry inserted");
    registry.closeNewEntryAdmission();
    const auto before = registry.counters();
    check (registry.drainCompletedNonRt ([](Seq) { return false; }) == 0u,
           "S-04 incomplete receipt drain removes nothing");
    check (registry.pendingCount() == 1u && pool.pinned (0) == 1u,
           "S-04 incomplete drain retains entry and pin");
    check (! registry.shutdownDrained(),
           "S-04 incomplete drain keeps shutdownDrained false");
    check (countersEqual (registry.counters(), before),
           "S-04 incomplete drain leaves counters unchanged");
    registry.drainAllForShutdown();
    check (registry.shutdownDrained() && registry.pendingCount() == 0u && pool.pinned (0) == 0u,
           "S-04 later complete shutdown drain succeeds");
}

// ---- S-05 (Registry-only): joinFailurePinsRetained returns RetentionPending ----
void checkJoinFailurePinsRetainedRegistry()
{
    PinPool pool (2);
    Registry registry;

    // Make a stale token (issued and already released) before creating the active entry.
    Pin stalePin = pool.pin (0);
    Token staleToken {};
    check (registry.tryInsert (240, stalePin, staleToken) == InsertOutcome::Inserted,
           "S-05 stale-token fixture inserted");
    check (registry.releaseByToken (staleToken, Reason::EnqueueFailure) == ReleaseOutcome::Released,
           "S-05 stale-token fixture released");

    Pin pin = pool.pin (1);
    Token token {};
    check (registry.tryInsert (241, pin, token) == InsertOutcome::Inserted,
           "S-05 active entry inserted");
    const auto markOutcome = registry.markJoinFailurePinsRetained();
    check (markOutcome == MarkOutcome::Applied, "S-05 AdmissionOpen -> JoinFailedRetained returns Applied");
    check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::JoinFailedRetained,
           "S-05 lifecycleState is JoinFailedRetained");
    check (registry.admissionClosed(),
           "S-05 markJoinFailurePinsRetained closes admission (invariant)");
    check (registry.joinFailurePinsRetained(), "S-05 joinFailurePinsRetained is true");
    check (! registry.shutdownDrained(), "S-05 join failure does not set shutdownDrained");
    const auto alreadyRetained = registry.markJoinFailurePinsRetained();
    check (alreadyRetained == MarkOutcome::AlreadyRetained,
           "S-05 JoinFailedRetained re-mark returns AlreadyRetained");
    check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::JoinFailedRetained,
           "S-05 JoinFailedRetained re-mark is idempotent");

    const auto before = registry.counters();
    check (registry.releaseByToken (staleToken, Reason::EnqueueFailure) == ReleaseOutcome::StaleToken,
           "S-05 stale token is StaleToken even while join failure freeze is active");
    check (registry.pendingCount() == 1u && pool.pinned (1) == 1u,
           "S-05 stale token does not disturb active entry/pin during freeze");
    check (countersEqual (registry.counters(), before),
           "S-05 stale token leaves counters unchanged during freeze");

    check (registry.releaseByToken (token, Reason::EnqueueFailure) == ReleaseOutcome::RetentionPending,
           "S-05 active token under join failure returns RetentionPending");
    check (registry.pendingCount() == 1u && pool.pinned (1) == 1u,
           "S-05 RetentionPending keeps entry and pin unchanged");
    check (countersEqual (registry.counters(), before),
           "S-05 RetentionPending leaves counters unchanged");

    check (registry.drainCompletedNonRt ([](Seq) { return true; }) == 0u,
           "S-05 receipt drain does not release while join failure freeze is active");
    check (registry.pendingCount() == 1u && pool.pinned (1) == 1u,
           "S-05 frozen receipt leaves entry and pin");
    check (countersEqual (registry.counters(), before),
           "S-05 frozen receipt leaves counters unchanged");

    registry.drainAllForShutdown();
    check (! registry.shutdownDrained(), "S-05 frozen shutdown drain does not set shutdownDrained");
    check (registry.pendingCount() == 1u && pool.pinned (1) == 1u,
           "S-05 frozen shutdown drain keeps entry and pin");
    check (countersEqual (registry.counters(), before),
           "S-05 frozen shutdown drain leaves counters unchanged");

    // The test-access constructor takes one LifecycleState; old multi-bool
    // combinations are not part of the constructor API.
    Registry seamRegistry = PendingPublishPinRegistryTestAccess::make (
        0x51A2u, 7u, true, 1u, 0u, false, Registry::LifecycleState::JoinFailedRetained);
    check (PendingPublishPinRegistryTestAccess::lifecycleState (seamRegistry) == Lifecycle::JoinFailedRetained
               && seamRegistry.admissionClosed() && seamRegistry.joinFailurePinsRetained()
               && ! seamRegistry.shutdownDrained(),
           "S-05 test-init JoinFailedRetained derives admissionClosed/retained/drained flags");
    PinPool seamPool (1);
    Pin seamPin = seamPool.pin (0);
    Token seamToken {};
    check (seamRegistry.tryInsert (242, seamPin, seamToken) == InsertOutcome::RejectedAdmissionClosed,
           "S-05 JoinFailedRetained test-init state rejects new insert");
    check (isZeroToken (seamToken) && static_cast<bool> (seamPin),
           "S-05 JoinFailedRetained test-init insert keeps pin and zero token");

    // PR-4a verifies Registry-only final drain; Coordinator join failure,
    // CoordinatorLoop retention, Engine/Registry lifetime, retry and S-05..S-07
    // E2E remain PR-4b work and are not claimed here.
}

// ---- S-05b (Registry-only): AdmissionClosed -> JoinFailedRetained ----
void checkJoinFailurePinsRetainedFromAdmissionClosed()
{
    PinPool pool (1);
    Registry registry;

    Pin pin = pool.pin (0);
    Token activeToken {};
    check (registry.tryInsert (243, pin, activeToken) == InsertOutcome::Inserted,
           "S-05b active entry inserted before admission close");
    registry.closeNewEntryAdmission();
    check (registry.admissionClosed() && ! registry.shutdownDrained()
               && ! registry.joinFailurePinsRetained(),
           "S-05b fixture is AdmissionClosed");

    const auto before = registry.counters();
    const auto markOutcome = registry.markJoinFailurePinsRetained();
    check (markOutcome == MarkOutcome::Applied,
           "S-05b AdmissionClosed -> JoinFailedRetained returns Applied");

    check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::JoinFailedRetained,
           "S-05b lifecycleState is JoinFailedRetained");
    check (registry.admissionClosed(),
           "S-05b AdmissionClosed -> JoinFailedRetained keeps admissionClosed true");
    check (registry.joinFailurePinsRetained(),
           "S-05b AdmissionClosed -> JoinFailedRetained sets joinFailurePinsRetained true");
    check (! registry.shutdownDrained(),
           "S-05b AdmissionClosed -> JoinFailedRetained keeps shutdownDrained false");
    check (registry.pendingCount() == 1u && pool.pinned (0) == 1u,
           "S-05b transition keeps active entry and pin");
    check (countersEqual (registry.counters(), before),
           "S-05b transition leaves counters unchanged");

    check (registry.releaseByToken (activeToken, Reason::EnqueueFailure)
               == ReleaseOutcome::RetentionPending,
           "S-05b active token release returns RetentionPending");
    check (registry.pendingCount() == 1u && pool.pinned (0) == 1u,
           "S-05b RetentionPending keeps entry and pin");
    check (countersEqual (registry.counters(), before),
           "S-05b RetentionPending leaves counters unchanged");

    check (registry.drainCompletedNonRt ([](Seq) { return true; }) == 0u,
           "S-05b normal receipt drain does not run while retention is active");
    check (registry.pendingCount() == 1u && pool.pinned (0) == 1u,
           "S-05b receipt drain leaves entry and pin");
    check (countersEqual (registry.counters(), before),
           "S-05b receipt drain leaves counters unchanged");

    registry.drainAllForShutdown();
    check (! registry.shutdownDrained(),
           "S-05b final drain does not set shutdownDrained while retention is active");
    check (registry.pendingCount() == 1u && pool.pinned (0) == 1u,
           "S-05b final drain leaves entry and pin");
    check (countersEqual (registry.counters(), before),
           "S-05b final drain leaves counters unchanged");
}

void checkRejectionPrecedence()
{
    // Owner-confirmed tryInsert priority (2026-12-21):
    //   InvalidArgument > RejectedAdmissionClosed > RejectedFull >
    //   RejectedGenerationExhausted > RejectedEpochUnavailable.
    // Covered: generation+epoch (seam), admission+generation (seam),
    //   invalid+admission+generation (seam), epoch-only (seam),
    //   capacity+admissionClosed (public API), capacity+generationExhausted (seam),
    //   invalid+capacity (public API), invalid+admissionClosed (public API).
    // capacity+epochUnavailable is not constructible with current production API
    // or the existing test seam (an epoch-unavailable Registry cannot insert
    // entries), so it is intentionally omitted without changing production API.
    // Directly asserted side effects: each case checks pin retention and zero
    // outToken; counters are asserted per case (unchanged for invalid and
    // epoch-only/generation+epoch rejections, rejectedShutdown for admission
    // rejections, rejectedFull for capacity+generation). Generation
    // non-consumption is directly observed only in R-02 InvalidArgument and
    // R-02 RejectedFull; it is not directly observed for AdmissionClosed,
    // EpochUnavailable, invalid pin, or these composite rejections. R-06
    // validates generation-exhaustion behavior.
    auto fillEight = [] (Registry& registry, PinPool& pool, int firstSeq) -> bool
    {
        for (int i = 0; i < 8; ++i)
        {
            Pin pin = pool.pin (i);
            Token token {};
            if (registry.tryInsert (static_cast<Seq> (firstSeq + i), pin, token)
                != InsertOutcome::Inserted)
            {
                return false;
            }
        }
        return true;
    };

    {
        Registry registry = PendingPublishPinRegistryTestAccess::make (
            0x51A3u, 7u, false, 1u, 0u, true, Registry::LifecycleState::AdmissionOpen);
        PinPool pool (1);
        Pin pin = pool.pin (0);
        Token token {};
        const auto before = registry.counters();
        check (registry.tryInsert (250, pin, token) == InsertOutcome::RejectedGenerationExhausted,
               "R-12 generation exhaustion precedes epoch unavailable");
        check (isZeroToken (token) && static_cast<bool> (pin),
               "R-12 precedence rejection keeps pin and zero token");
        check (countersEqual (registry.counters(), before),
               "R-12 generation + epoch rejection leaves counters unchanged");
    }

    {
        Registry registry = PendingPublishPinRegistryTestAccess::make (
            0x51A4u, 7u, false, 0u, 0u, true, Registry::LifecycleState::AdmissionClosed);
        PinPool pool (1);
        Pin pin = pool.pin (0);
        Token token {};
        const auto before = registry.counters();
        check (registry.tryInsert (251, pin, token) == InsertOutcome::RejectedAdmissionClosed,
               "R-12 admission close precedes generation exhaustion");
        check (isZeroToken (token) && static_cast<bool> (pin),
               "R-12 admission precedence rejection keeps pin and zero token");
        auto expected = before;
        expected.rejectedShutdown += 1u;
        check (countersEqual (registry.counters(), expected),
               "R-12 admission + generation rejection increments only rejectedShutdown");
    }

    {
        Registry registry = PendingPublishPinRegistryTestAccess::make (
            0x51A5u, 7u, false, 0u, 0u, true, Registry::LifecycleState::AdmissionClosed);
        PinPool pool (1);
        Pin pin = pool.pin (0);
        Token token {};
        const auto before = registry.counters();
        check (registry.tryInsert (0, pin, token) == InsertOutcome::InvalidArgument,
               "R-12 invalid argument precedes admission/generation rejection");
        check (isZeroToken (token) && static_cast<bool> (pin),
               "R-12 invalid argument precedence keeps pin and zero token");
        check (countersEqual (registry.counters(), before),
               "R-12 invalid + admission + generation rejection leaves counters unchanged");
    }

    {
        Registry registry = PendingPublishPinRegistryTestAccess::make (
            0x51A6u, 7u, false, 1u, 0u, false, Registry::LifecycleState::AdmissionOpen);
        PinPool pool (1);
        Pin pin = pool.pin (0);
        Token token {};
        const auto before = registry.counters();
        check (registry.tryInsert (252, pin, token) == InsertOutcome::RejectedEpochUnavailable,
               "R-12 epoch unavailable remains classified when generation is available");
        check (isZeroToken (token) && static_cast<bool> (pin),
               "R-12 epoch rejection keeps pin and zero token");
        check (countersEqual (registry.counters(), before),
               "R-12 epoch-only rejection leaves counters unchanged");
    }

    {
        PinPool pool (9);
        Registry registry;
        const bool filled = fillEight (registry, pool, 340);
        check (filled, "R-12 capacity + admissionClosed fixture filled 8 entries");
        registry.closeNewEntryAdmission();
        const auto before = registry.counters();
        Pin pin = pool.pin (8);
        Token token {};
        check (registry.tryInsert (348, pin, token) == InsertOutcome::RejectedAdmissionClosed,
               "R-12 capacity + admissionClosed returns RejectedAdmissionClosed");
        check (isZeroToken (token) && static_cast<bool> (pin),
               "R-12 capacity + admissionClosed keeps pin and zero token");
        check (registry.pendingCount() == 8u,
               "R-12 capacity + admissionClosed leaves full capacity intact");
        auto expected = before;
        expected.rejectedShutdown += 1u;
        check (countersEqual (registry.counters(), expected),
               "R-12 capacity + admissionClosed increments only rejectedShutdown");
    }

    {
        PinPool pool (9);
        const auto maxGeneration = std::numeric_limits<std::uint64_t>::max();
        Registry registry = PendingPublishPinRegistryTestAccess::make (
            0x51B0u, 7u, true, maxGeneration - 7u, 0u, false, Registry::LifecycleState::AdmissionOpen);
        const bool filled = fillEight (registry, pool, 360);
        check (filled,
               "R-12 capacity + generationExhausted fixture filled 8 entries and exhausted generation");
        const auto before = registry.counters();
        Pin pin = pool.pin (8);
        Token token {};
        check (registry.tryInsert (368, pin, token) == InsertOutcome::RejectedFull,
               "R-12 capacity + generationExhausted returns RejectedFull");
        check (isZeroToken (token) && static_cast<bool> (pin),
               "R-12 capacity + generationExhausted keeps pin and zero token");
        auto expected = before;
        expected.rejectedFull += 1u;
        check (countersEqual (registry.counters(), expected),
               "R-12 capacity + generationExhausted increments only rejectedFull");
    }

    {
        PinPool pool (9);
        Registry registry;
        const bool filled = fillEight (registry, pool, 380);
        check (filled, "R-12 invalid + capacity fixture filled 8 entries");
        const auto before = registry.counters();
        Pin pin = pool.pin (8);
        Token token {};
        check (registry.tryInsert (0, pin, token) == InsertOutcome::InvalidArgument,
               "R-12 invalid + capacity returns InvalidArgument");
        check (isZeroToken (token) && static_cast<bool> (pin),
               "R-12 invalid + capacity keeps pin and zero token");
        check (countersEqual (registry.counters(), before),
               "R-12 invalid + capacity leaves counters unchanged");
    }

    {
        PinPool pool (1);
        Registry registry;
        registry.closeNewEntryAdmission();
        const auto before = registry.counters();
        Pin pin = pool.pin (0);
        Token token {};
        check (registry.tryInsert (0, pin, token) == InsertOutcome::InvalidArgument,
               "R-12 invalid + admissionClosed returns InvalidArgument");
        check (isZeroToken (token) && static_cast<bool> (pin),
               "R-12 invalid + admissionClosed keeps pin and zero token");
        check (countersEqual (registry.counters(), before),
               "R-12 invalid + admissionClosed leaves counters unchanged");
    }
}

// ---- PR-4a LifecycleState / JoinProofToken / final drain contract tests ----

void checkLifecycleStateTransitions()
{
    static_assert (! std::is_constructible_v<JoinProof,
                                             std::uint64_t,
                                             std::uint64_t,
                                             std::uint64_t,
                                             std::uint64_t,
                                             std::uint64_t>,
                   "JoinProofToken must not be constructible through a public value constructor");
    static_assert (std::is_default_constructible_v<JoinProof>,
                   "JoinProofToken default construction is the invalid/unissued proof");
    static_assert (std::is_invocable_v<decltype (&PendingPublishPinRegistryTestAccess::make),
                                       std::uint64_t,
                                       std::uint64_t,
                                       bool,
                                       std::uint64_t,
                                       std::uint64_t,
                                       bool,
                                       Lifecycle>,
                   "test-access constructor accepts one LifecycleState");
    static_assert (! std::is_invocable_v<decltype (&PendingPublishPinRegistryTestAccess::make),
                                         std::uint64_t,
                                         std::uint64_t,
                                         bool,
                                         std::uint64_t,
                                         std::uint64_t,
                                         bool,
                                         bool,
                                         bool,
                                         bool>,
                   "old multi-bool lifecycle state arguments must not be constructible");

    {
        Registry registry;
        check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::AdmissionOpen,
               "L-01 fresh registry is AdmissionOpen");
        check (! registry.admissionClosed() && ! registry.shutdownDrained()
                   && ! registry.joinFailurePinsRetained(),
               "L-01 AdmissionOpen derives all closed/retained/drained accessors false");

        registry.closeNewEntryAdmission();
        check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::AdmissionClosed,
               "L-02 AdmissionOpen -> AdmissionClosed");
        check (registry.admissionClosed() && ! registry.shutdownDrained()
                   && ! registry.joinFailurePinsRetained(),
               "L-02 AdmissionClosed derives admissionClosed only");

        const auto before = registry.counters();
        registry.closeNewEntryAdmission();
        check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::AdmissionClosed,
               "L-03 AdmissionClosed close is idempotent");
        check (registry.pendingCount() == 0u && countersEqual (registry.counters(), before),
               "L-03 AdmissionClosed close leaves state/counters unchanged");
    }

    {
        Registry registry;
        const auto mark = registry.markJoinFailurePinsRetained();
        check (mark == MarkOutcome::Applied,
               "L-04 AdmissionOpen -> JoinFailedRetained returns Applied");
        check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::JoinFailedRetained
                   && registry.admissionClosed() && registry.joinFailurePinsRetained()
                   && ! registry.shutdownDrained(),
               "L-04 AdmissionOpen -> JoinFailedRetained derivations");
    }

    {
        Registry registry;
        registry.closeNewEntryAdmission();
        const auto before = registry.counters();
        const auto mark = registry.markJoinFailurePinsRetained();
        check (mark == MarkOutcome::Applied,
               "L-05 AdmissionClosed -> JoinFailedRetained returns Applied");
        check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::JoinFailedRetained,
               "L-05 AdmissionClosed -> JoinFailedRetained state");
        check (registry.pendingCount() == 0u && countersEqual (registry.counters(), before),
               "L-05 AdmissionClosed -> JoinFailedRetained keeps counters unchanged");
    }

    {
        Registry registry;
        check (registry.markJoinFailurePinsRetained() == MarkOutcome::Applied,
               "L-06 first mark is Applied");
        const auto before = registry.counters();
        const auto again = registry.markJoinFailurePinsRetained();
        check (again == MarkOutcome::AlreadyRetained,
               "L-06 JoinFailedRetained -> JoinFailedRetained returns AlreadyRetained");
        check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::JoinFailedRetained
                   && registry.pendingCount() == 0u
                   && countersEqual (registry.counters(), before),
               "L-06 retained re-mark leaves state/pin/counter unchanged");
    }

    {
        PinPool pool (1);
        Registry registry;
        Pin pin = pool.pin (0);
        Token token {};
        check (registry.tryInsert (300, pin, token) == InsertOutcome::Inserted,
               "L-07 fixture inserted");
        registry.closeNewEntryAdmission();
        registry.drainAllForShutdown();
        check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::ShutdownDrained
                   && registry.shutdownDrained() && ! registry.joinFailurePinsRetained()
                   && registry.pendingCount() == 0u,
               "L-07 ShutdownDrained fixture is terminal and empty");

        const auto before = registry.counters();
        const auto mark = registry.markJoinFailurePinsRetained();
        check (mark == MarkOutcome::RejectedTerminal,
               "L-08 ShutdownDrained -> JoinFailedRetained returns RejectedTerminal");
        check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::ShutdownDrained,
               "L-08 RejectedTerminal keeps ShutdownDrained");
        check (registry.admissionClosed() && registry.shutdownDrained()
                   && ! registry.joinFailurePinsRetained(),
               "L-08 RejectedTerminal keeps derived flags unchanged");
        check (registry.pendingCount() == 0u && countersEqual (registry.counters(), before),
               "L-08 RejectedTerminal keeps pin count/counters unchanged");
        check (pool.pinned (0) == 0u, "L-08 RejectedTerminal does not release/resurrect pin");
    }

    {
        Registry open = PendingPublishPinRegistryTestAccess::make (
            0x51C0u, 7u, true, 1u, 0u, false, Lifecycle::AdmissionOpen);
        Registry closed = PendingPublishPinRegistryTestAccess::make (
            0x51C1u, 7u, true, 1u, 0u, false, Lifecycle::AdmissionClosed);
        Registry retained = PendingPublishPinRegistryTestAccess::make (
            0x51C2u, 7u, true, 1u, 0u, false, Lifecycle::JoinFailedRetained);
        Registry drained = PendingPublishPinRegistryTestAccess::make (
            0x51C3u, 7u, true, 1u, 0u, false, Lifecycle::ShutdownDrained);

        check (PendingPublishPinRegistryTestAccess::lifecycleState (open) == Lifecycle::AdmissionOpen
                   && PendingPublishPinRegistryTestAccess::lifecycleState (closed) == Lifecycle::AdmissionClosed
                   && PendingPublishPinRegistryTestAccess::lifecycleState (retained) == Lifecycle::JoinFailedRetained
                   && PendingPublishPinRegistryTestAccess::lifecycleState (drained) == Lifecycle::ShutdownDrained,
               "L-09 test-access constructor takes exactly one valid LifecycleState");
        check (PendingPublishPinRegistryTestAccess::shutdownAttemptId (retained) != 0u
                   && PendingPublishPinRegistryTestAccess::shutdownAttemptId (drained) != 0u,
               "L-09 test-access constructor assigns shutdownAttemptId for retained/drained states");
    }
}

void checkFinalDrainAndProofContract()
{
    PinPool pool (2);
    Registry registry;
    Pin pin0 = pool.pin (0);
    Pin pin1 = pool.pin (1);
    Token token0 {};
    Token token1 {};

    check (registry.tryInsert (310, pin0, token0) == InsertOutcome::Inserted
               && registry.tryInsert (311, pin1, token1) == InsertOutcome::Inserted,
           "F-01 final drain fixture inserted 2 entries");
    check (registry.markJoinFailurePinsRetained() == MarkOutcome::Applied,
           "F-01 fixture enters JoinFailedRetained");

    const auto before = registry.counters();
    check (registry.releaseByToken (token0, Reason::EnqueueFailure) == ReleaseOutcome::RetentionPending,
           "F-02 retention blocks normal releaseByToken");
    check (registry.drainCompletedNonRt ([](Seq) { return true; }) == 0u,
           "F-02 retention blocks receipt drain");
    registry.drainAllForShutdown();
    check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::JoinFailedRetained
               && registry.pendingCount() == 2u && pool.pinned (0) == 1u && pool.pinned (1) == 1u,
           "F-02 retention blocks drainAllForShutdown and keeps both pins");
    check (countersEqual (registry.counters(), before),
           "F-02 retention leaves counters unchanged");

    const auto attemptId = PendingPublishPinRegistryTestAccess::shutdownAttemptId (registry);
    check (attemptId != 0u, "F-03 JoinFailedRetained has a shutdown attempt id");
    JoinProof proof = PendingPublishPinRegistryTestAccess::issueCurrentJoinProof (registry);
    JoinProof proofCopy = proof;

    check (registry.finalDrainForShutdown (proof) == FinalOutcome::Drained,
           "F-03 valid test proof final drain completes");
    check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::ShutdownDrained
               && registry.shutdownDrained() && ! registry.joinFailurePinsRetained()
               && registry.admissionClosed(),
           "F-03 final drain transitions to ShutdownDrained");
    check (registry.pendingCount() == 0u && pool.pinned (0) == 0u && pool.pinned (1) == 0u,
           "F-03 final drain removes all entries and releases all pins");

    auto expected = before;
    expected.releasedByShutdown += 2u;
    check (countersEqual (registry.counters(), expected),
           "F-03 final drain counts exactly two ShutdownDrain releases");

    const auto afterDrain = registry.counters();
    check (registry.finalDrainForShutdown (proofCopy) == FinalOutcome::AlreadyDrained,
           "F-04 copied/reused proof on ShutdownDrained returns AlreadyDrained");
    check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::ShutdownDrained
               && registry.pendingCount() == 0u
               && pool.pinned (0) == 0u && pool.pinned (1) == 0u
               && countersEqual (registry.counters(), afterDrain),
           "F-04 second final drain is state/pin/counter no-op");
}

void checkJoinProofRejections()
{
    PinPool pool (2);
    Registry registry;
    Pin pin0 = pool.pin (0);
    Pin pin1 = pool.pin (1);
    Token token0 {};
    Token token1 {};
    check (registry.tryInsert (320, pin0, token0) == InsertOutcome::Inserted
               && registry.tryInsert (321, pin1, token1) == InsertOutcome::Inserted,
           "F-10 proof rejection fixture inserted 2 entries");
    check (registry.markJoinFailurePinsRetained() == MarkOutcome::Applied,
           "F-10 proof rejection fixture retained");

    auto rejectAndCheckUnchanged = [&] (const JoinProof& proof,
                                        FinalOutcome expected,
                                        const char* label)
    {
        const auto before = registry.counters();
        const auto stateBefore = PendingPublishPinRegistryTestAccess::lifecycleState (registry);
        const auto pendingBefore = registry.pendingCount();
        const auto outcome = registry.finalDrainForShutdown (proof);
        check (outcome == expected, label);
        check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == stateBefore
                   && registry.pendingCount() == pendingBefore
                   && countersEqual (registry.counters(), before)
                   && pool.pinned (0) == 1u && pool.pinned (1) == 1u,
               "F-10 rejected proof/final drain leaves state/pins/counters unchanged");
    };

    rejectAndCheckUnchanged (JoinProof {}, FinalOutcome::RejectedProof,
                             "F-11 unissued/default JoinProofToken is RejectedProof");

    const auto attemptId = PendingPublishPinRegistryTestAccess::shutdownAttemptId (registry);
    rejectAndCheckUnchanged (
        PendingPublishPinRegistryTestAccess::issueWrongIssuerJoinProof (registry, attemptId),
        FinalOutcome::RejectedProof,
        "F-12 wrong-issuer JoinProofToken is RejectedProof");
    rejectAndCheckUnchanged (
        PendingPublishPinRegistryTestAccess::issueJoinProof (registry, attemptId + 1u),
        FinalOutcome::RejectedProof,
        "F-13 different shutdown attempt proof is RejectedProof");

    Registry otherRegistry;
    rejectAndCheckUnchanged (
        PendingPublishPinRegistryTestAccess::issueJoinProof (otherRegistry, attemptId),
        FinalOutcome::RejectedProof,
        "F-14 proof from another Registry is RejectedProof");

    {
        Registry openRegistry;
        const auto openProof = PendingPublishPinRegistryTestAccess::issueCurrentJoinProof (openRegistry);
        const auto before = openRegistry.counters();
        check (openRegistry.finalDrainForShutdown (openProof) == FinalOutcome::RejectedState,
               "F-15 valid proof with AdmissionOpen state is RejectedState");
        check (PendingPublishPinRegistryTestAccess::lifecycleState (openRegistry) == Lifecycle::AdmissionOpen
                   && openRegistry.pendingCount() == 0u
                   && countersEqual (openRegistry.counters(), before),
               "F-15 RejectedState leaves state/pin/counter unchanged");
    }

    {
        Registry closedRegistry;
        closedRegistry.closeNewEntryAdmission();
        const auto closedProof = PendingPublishPinRegistryTestAccess::issueCurrentJoinProof (closedRegistry);
        const auto before = closedRegistry.counters();
        check (closedRegistry.finalDrainForShutdown (closedProof) == FinalOutcome::RejectedState,
               "F-16 valid proof with AdmissionClosed state is RejectedState");
        check (PendingPublishPinRegistryTestAccess::lifecycleState (closedRegistry) == Lifecycle::AdmissionClosed
                   && closedRegistry.pendingCount() == 0u
                   && countersEqual (closedRegistry.counters(), before),
               "F-16 RejectedState leaves state/pin/counter unchanged");
    }
}

void checkFinalDrainPrevalidationAndFaultInjection()
{
    {
        PinPool pool (2);
        Registry registry;
        Pin pin0 = pool.pin (0);
        Pin pin1 = pool.pin (1);
        Token token0 {};
        Token token1 {};
        check (registry.tryInsert (330, pin0, token0) == InsertOutcome::Inserted
                   && registry.tryInsert (331, pin1, token1) == InsertOutcome::Inserted,
               "F-20 prevalidation failure fixture inserted 2 entries");
        check (registry.markJoinFailurePinsRetained() == MarkOutcome::Applied,
               "F-20 fixture retained");

        const auto before = registry.counters();
        Token corruptedToken {};
        check (PendingPublishPinRegistryTestAccess::setEntryToken (registry, 1u, corruptedToken),
               "F-20 corrupt second entry token through test access");
        const auto proof = PendingPublishPinRegistryTestAccess::issueCurrentJoinProof (registry);

        check (registry.finalDrainForShutdown (proof) == FinalOutcome::Incomplete,
               "F-21 entry prevalidation failure returns Incomplete");
        check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::JoinFailedRetained
                   && ! registry.shutdownDrained(),
               "F-21 prevalidation failure does not transition to ShutdownDrained");
        check (registry.pendingCount() == 2u && pool.pinned (0) == 1u && pool.pinned (1) == 1u,
               "F-21 prevalidation failure releases no pin before validation completes");
        check (countersEqual (registry.counters(), before),
               "F-21 prevalidation failure leaves counters unchanged");
    }

    {
        PinPool pool (2);
        Registry registry;
        Pin pin0 = pool.pin (0);
        Pin pin1 = pool.pin (1);
        Token token0 {};
        Token token1 {};
        check (registry.tryInsert (340, pin0, token0) == InsertOutcome::Inserted
                   && registry.tryInsert (341, pin1, token1) == InsertOutcome::Inserted,
               "F-22 injected failure fixture inserted 2 entries");
        check (registry.markJoinFailurePinsRetained() == MarkOutcome::Applied,
               "F-22 fixture retained");
        const auto before = registry.counters();
        const auto proof = PendingPublishPinRegistryTestAccess::issueCurrentJoinProof (registry);

        check (PendingPublishPinRegistryTestAccess::finalDrainWithPreReleaseFailure (
                   registry, proof) == FinalOutcome::Incomplete,
               "F-23 pre-release failure inside final drain returns Incomplete");
        check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::JoinFailedRetained
                   && ! registry.shutdownDrained(),
               "F-23 final drain failure does not transition to ShutdownDrained");
        check (registry.pendingCount() == 2u && pool.pinned (0) == 1u && pool.pinned (1) == 1u,
               "F-23 final drain failure leaves both entries and pins unchanged");
        check (countersEqual (registry.counters(), before),
               "F-23 final drain failure leaves counters unchanged");

        check (registry.finalDrainForShutdown (proof) == FinalOutcome::Drained,
               "F-24 same join proof can complete final drain after pre-release failure");
        check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::ShutdownDrained
                   && registry.pendingCount() == 0u
                   && pool.pinned (0) == 0u && pool.pinned (1) == 0u,
               "F-24 recovery final drain reaches ShutdownDrained and releases both pins");
        auto expectedComplete = before;
        expectedComplete.releasedByShutdown += 2u;
        check (countersEqual (registry.counters(), expectedComplete),
               "F-24 recovery final drain counts exactly two shutdown releases");
        const auto afterComplete = registry.counters();
        check (registry.finalDrainForShutdown (proof) == FinalOutcome::AlreadyDrained
                   && countersEqual (registry.counters(), afterComplete),
               "F-24 terminal final drain is an idempotent no-op");
    }
}

void checkRetentionReleaseCompetition()
{
    PinPool pool (2);
    Registry registry;
    Pin pin0 = pool.pin (0);
    Pin pin1 = pool.pin (1);
    Token token0 {};
    Token token1 {};
    check (registry.tryInsert (350, pin0, token0) == InsertOutcome::Inserted
               && registry.tryInsert (351, pin1, token1) == InsertOutcome::Inserted,
           "F-30 retention competition fixture inserted 2 entries");
    check (registry.markJoinFailurePinsRetained() == MarkOutcome::Applied,
           "F-30 retention competition fixture retained");
    const auto proof = PendingPublishPinRegistryTestAccess::issueCurrentJoinProof (registry);

    std::atomic<bool> go { false };
    std::atomic<int> nonReleasedOutcomes { 0 };
    std::atomic<int> unexpectedNormalRelease { 0 };
    std::atomic<int> finalDrainOutcomes { 0 };

    std::thread normalReleaseThread ([&]
    {
        while (! go.load (std::memory_order_acquire))
            std::this_thread::yield();

        const auto outcome = registry.releaseByToken (token0, Reason::EnqueueFailure);
        if (outcome == ReleaseOutcome::RetentionPending
            || outcome == ReleaseOutcome::StaleToken)
            ++nonReleasedOutcomes;
        else
            ++unexpectedNormalRelease;

        const auto removed = registry.drainCompletedNonRt ([](Seq) { return true; });
        if (removed != 0u)
            ++unexpectedNormalRelease;

        registry.drainAllForShutdown();
    });

    std::thread finalDrainThread ([&]
    {
        while (! go.load (std::memory_order_acquire))
            std::this_thread::yield();

        const auto outcome = registry.finalDrainForShutdown (proof);
        if (outcome == FinalOutcome::Drained)
            ++finalDrainOutcomes;
    });

    go.store (true, std::memory_order_release);
    normalReleaseThread.join();
    finalDrainThread.join();

    check (nonReleasedOutcomes.load() == 1 && unexpectedNormalRelease.load() == 0,
           "F-31 concurrent normal release/receipt/shutdown drain never releases retained pin");
    check (finalDrainOutcomes.load() == 1,
           "F-31 concurrent final drain completes once with the valid proof");
    check (PendingPublishPinRegistryTestAccess::lifecycleState (registry) == Lifecycle::ShutdownDrained
               && registry.pendingCount() == 0u
               && pool.pinned (0) == 0u && pool.pinned (1) == 0u,
           "F-31 competition ends in ShutdownDrained with no retained pin");
    const auto finalCounters = registry.counters();
    check (finalCounters.inserted == 2u
               && finalCounters.releasedByShutdown == 2u
               && finalCounters.releasedByReceipt == 0u
               && finalCounters.removedByEnqueueFailure == 0u,
           "F-31 only final drain releases both entries under retention competition");
    const auto afterRace = registry.counters();
    check (registry.finalDrainForShutdown (proof) == FinalOutcome::AlreadyDrained
               && countersEqual (registry.counters(), afterRace),
           "F-31 repeated final drain after competition is a no-op");
}

// Placed after F-01-A fixed line numbers (626..765) to keep those lines unchanged.
#include <cstdlib>

// ---- Source contract helpers ----
std::string readSource (const char* relativePath)
{
    const char* overrideRoot = std::getenv ("CONVOPEQ_CONTRACT_SOURCE_ROOT");
    const std::string root = (overrideRoot != nullptr && *overrideRoot != '\0')
        ? std::string (overrideRoot)
        : std::string (CONVOPEQ_REPO_ROOT);
    const std::string path = root + "/" + relativePath;
    std::FILE* file = std::fopen (path.c_str(), "rb");

    if (file == nullptr)
        return {};

    std::string text;
    char buffer[4096];
    std::size_t read = 0;

    while ((read = std::fread (buffer, 1, sizeof (buffer), file)) > 0)
        text.append (buffer, read);

    std::fclose (file);
    return text;
}

static bool isContractIdentChar (char ch) noexcept
{
    const unsigned char c = static_cast<unsigned char> (ch);
    return std::isalnum (c) != 0 || ch == '_';
}

// コメント・通常文字列・文字リテラル・raw string literal を空白へ潰す（長さと改行は保持）。
std::string stripCommentsAndStrings (const std::string& text)
{
    std::string out = text;
    const auto blankRange = [&out] (std::size_t start, std::size_t end)
    {
        for (std::size_t k = start; k < end && k < out.size(); ++k)
        {
            if (out[k] != '\n' && out[k] != '\r')
                out[k] = ' ';
        }
    };
    const auto isDigitSeparator = [&out] (std::size_t at) -> bool
    {
        if (at == 0)
            return false;

        std::size_t start = at;
        while (start > 0)
        {
            const char prev = out[start - 1];
            const unsigned char p = static_cast<unsigned char> (prev);
            if (std::isalnum (p) == 0 && prev != '_' && prev != '\'')
                break;
            --start;
        }

        return start < at && std::isdigit (static_cast<unsigned char> (out[start])) != 0;
    };

    std::size_t i = 0;

    while (i < out.size())
    {
        if (out[i] == '/' && i + 1 < out.size() && out[i + 1] == '/')
        {
            const std::size_t start = i;
            while (i < out.size() && out[i] != '\n')
                ++i;
            blankRange (start, i);
            continue;
        }

        if (out[i] == '/' && i + 1 < out.size() && out[i + 1] == '*')
        {
            const std::size_t start = i;
            i += 2;
            while (i + 1 < out.size() && ! (out[i] == '*' && out[i + 1] == '/'))
                ++i;
            i = (i + 1 < out.size()) ? i + 2 : out.size();
            blankRange (start, i);
            continue;
        }

        // C++ raw string literal R"delim(...)delim"（カスタム delimiter を含む）。
        if (out[i] == 'R' && i + 1 < out.size() && out[i + 1] == '"')
        {
            const std::size_t start = i;
            const std::size_t paren = out.find ('(', i + 2);
            if (paren != std::string::npos)
            {
                const std::string delim = out.substr (i + 2, paren - (i + 2));
                const std::string terminator = ")" + delim + "\"";
                const std::size_t found = out.find (terminator, paren + 1);
                const std::size_t stop = (found == std::string::npos)
                    ? out.size()
                    : found + terminator.size();
                blankRange (start, stop);
                i = stop;
                continue;
            }
        }

        if (out[i] == '\'' && isDigitSeparator (i))
        {
            ++i;
            continue;
        }

        if (out[i] == '"' || out[i] == '\'')
        {
            const char quote = out[i];
            const std::size_t start = i;
            ++i;

            while (i < out.size())
            {
                if (out[i] == '\\' && i + 1 < out.size())
                {
                    i += 2;
                    continue;
                }

                if (out[i] == quote)
                {
                    ++i;
                    break;
                }

                if (out[i] == '\n')
                    break;

                ++i;
            }

            blankRange (start, i);
            continue;
        }

        ++i;
    }

    return out;
}

// 完全修飾名/シグネチャの定義候補をトークン境界で一意に特定し、brace 対応で本体を返す。
// 宣言のみ・呼出し・コメント・文字列・二重定義・未閉じ brace は空を返す。
std::string extractFunctionBody (const std::string& rawSource, const char* signature)
{
    if (signature == nullptr || *signature == '\0')
        return {};

    const std::string source = stripCommentsAndStrings (rawSource);
    const std::string sig (signature);
    const std::size_t sigLen = sig.size();
    std::size_t searchFrom = 0;
    std::size_t candidates = 0;
    std::string body;

    while (searchFrom < source.size())
    {
        const std::size_t at = source.find (sig, searchFrom);
        if (at == std::string::npos)
            break;
        searchFrom = at + 1;

        if (isContractIdentChar (sig.front()) && at > 0
            && isContractIdentChar (source[at - 1]))
            continue;
        const std::size_t sigEnd = at + sigLen;
        if (isContractIdentChar (sig.back()) && sigEnd < source.size()
            && isContractIdentChar (source[sigEnd]))
            continue;

        std::size_t j = sigEnd;
        const auto skipSpace = [&source] (std::size_t p)
        {
            while (p < source.size()
                   && (source[p] == ' ' || source[p] == '\t'
                       || source[p] == '\r' || source[p] == '\n'))
                ++p;
            return p;
        };

        j = skipSpace (j);

        // シグネチャがパラメータ括弧を含まない場合は、直後の (...) を読み飛ばす。
        if (j < source.size() && source[j] == '(')
        {
            int depth = 0;
            bool closed = false;
            for (; j < source.size(); ++j)
            {
                if (source[j] == '(')
                    ++depth;
                else if (source[j] == ')')
                {
                    --depth;
                    if (depth == 0)
                    {
                        ++j;
                        closed = true;
                        break;
                    }
                }
            }
            if (! closed)
                continue;
        }

        bool isDefinition = false;
        int parenDepth = 0;

        for (; j < source.size(); ++j)
        {
            const char ch = source[j];

            if (ch == '(')
            {
                ++parenDepth;
                continue;
            }
            if (ch == ')')
            {
                if (parenDepth == 0)
                    break;
                --parenDepth;
                continue;
            }
            if (parenDepth > 0)
                continue;

            if (ch == ';' || ch == '=' || ch == ',')
                break;

            if (ch == '{')
            {
                isDefinition = true;
                break;
            }
        }

        if (! isDefinition)
            continue;

        int depth = 0;
        std::size_t end = std::string::npos;

        for (std::size_t k = j; k < source.size(); ++k)
        {
            if (source[k] == '{')
                ++depth;
            else if (source[k] == '}')
            {
                --depth;
                if (depth == 0)
                {
                    end = k;
                    break;
                }
            }
        }

        if (end == std::string::npos)
            return {};

        ++candidates;
        if (candidates > 1)
            return {};

        body = source.substr (j, end - j + 1);
    }

    return candidates == 1 ? body : std::string {};
}

std::size_t position (const std::string& text, const char* needle)
{
    return text.find (needle);
}

std::size_t countOccurrences (const std::string& text, const char* needle)
{
    if (needle == nullptr || *needle == '\0')
        return 0;

    std::size_t count = 0;
    std::size_t at = 0;

    while ((at = text.find (needle, at)) != std::string::npos)
    {
        ++count;
        at += std::char_traits<char>::length (needle);
    }

    return count;
}

// ---- Source-contract helpers for T-01/T-05 (token-based, npos-checked) ----
std::string normalizeTokenText (const std::string& text)
{
    std::string out;
    out.reserve (text.size());

    for (const char ch : text)
    {
        if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n')
            out.push_back (ch);
    }

    return out;
}

std::string normalizedSourceText (const std::string& rawSource)
{
    return normalizeTokenText (stripCommentsAndStrings (rawSource));
}

std::vector<std::string> tokenizeSource (const std::string& rawSource)
{
    const std::string source = stripCommentsAndStrings (rawSource);
    std::vector<std::string> tokens;
    std::size_t i = 0;

    while (i < source.size())
    {
        const unsigned char c = static_cast<unsigned char> (source[i]);

        if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
        {
            ++i;
            continue;
        }

        if (std::isalpha (c) || c == '_')
        {
            const std::size_t start = i++;
            while (i < source.size())
            {
                const unsigned char d = static_cast<unsigned char> (source[i]);
                if (! std::isalnum (d) && d != '_')
                    break;
                ++i;
            }
            tokens.emplace_back (source.substr (start, i - start));
            continue;
        }

        if (std::isdigit (c))
        {
            const std::size_t start = i++;
            while (i < source.size() && std::isdigit (static_cast<unsigned char> (source[i])))
                ++i;
            tokens.emplace_back (source.substr (start, i - start));
            continue;
        }

        if (i + 1 < source.size())
        {
            const std::string two = source.substr (i, 2);
            if (two == "::" || two == "->" || two == "&&" || two == "||"
                || two == "==" || two == "!=" || two == "<=" || two == ">="
                || two == "++" || two == "--" || two == "+=" || two == "-="
                || two == "*=" || two == "/=")
            {
                tokens.push_back (two);
                i += 2;
                continue;
            }
        }

        tokens.emplace_back (1, source[i]);
        ++i;
    }

    return tokens;
}

struct OldPinRemoveApiPresence
{
    bool declaration = false;
    bool definition = false;
};

OldPinRemoveApiPresence scanOldPinRemoveApiPresence (const std::string& rawSource)
{
    const auto tokens = tokenizeSource (rawSource);
    static const char* const typeTokens[] = {
        "convo", "::", "isr", "::", "PublicationSequenceId"
    };

    OldPinRemoveApiPresence presence;

    for (std::size_t i = 0; i + 7 <= tokens.size(); ++i)
    {
        if (tokens[i] != "remove" || tokens[i + 1] != "(")
            continue;

        bool match = true;
        for (std::size_t j = 0; j < 5; ++j)
        {
            if (tokens[i + 2 + j] != typeTokens[j])
            {
                match = false;
                break;
            }
        }
        if (! match)
            continue;

        int depth = 0;
        std::size_t closeAt = std::string::npos;
        for (std::size_t j = i + 1; j < tokens.size(); ++j)
        {
            if (tokens[j] == "(")
                ++depth;
            else if (tokens[j] == ")")
            {
                --depth;
                if (depth == 0)
                {
                    closeAt = j;
                    break;
                }
            }
        }
        if (closeAt == std::string::npos)
            continue;

        for (std::size_t j = closeAt + 1; j < tokens.size() && j <= closeAt + 10; ++j)
        {
            if (tokens[j] == "{")
            {
                presence.definition = true;
                break;
            }
            if (tokens[j] == ";")
            {
                presence.declaration = true;
                break;
            }
        }
    }

    return presence;
}

bool containsOldPinRemoveDeclaration (const std::string& rawSource)
{
    return scanOldPinRemoveApiPresence (rawSource).declaration;
}

bool containsOldPinRemoveDefinition (const std::string& rawSource)
{
    return scanOldPinRemoveApiPresence (rawSource).definition;
}

bool isIdentifierText (const std::string& text)
{
    if (text.empty())
        return false;

    for (const char ch : text)
    {
        const unsigned char c = static_cast<unsigned char> (ch);
        if (! std::isalnum (c) && c != '_')
            return false;
    }

    return true;
}

// T-01 lexical registry-receiver tracker.
// Supported syntax:
//   - direct old API call: pendingPublishPins_.remove(...)
//   - reference/pointer aliases declared with auto from pendingPublishPins_
//     (iteratively: auto& a = pendingPublishPins_; auto& b = a;)
//   - multiple auto declarators in one declaration and parenthesized receivers
//   - lambda init-captures: [&alias = pendingPublishPins_] and aliases declared
//     in an enclosing scope and used inside a lambda body
//   - variables/fields/parameters explicitly declared as
//     PendingPublishPinRegistry, PendingPublishPinRegistry*, or
//     PendingPublishPinRegistry& (including cleanup-context struct fields)
//   - member-access alias initializers such as auto* r = fieldProbe.registry
//   - calls through those aliases/fields, including inside lambdas
//   - qualified PendingPublishPinRegistry::remove(...) call expressions
// Not supported (documented limitation):
//   - references returned from functions or produced by arbitrary expressions
//   - casts, subscripting, pointer arithmetic, templates in alias expressions
//   - type aliases that hide the PendingPublishPinRegistry spelling
//   - cross-file declaration or field-type resolution (each source is scanned
//     as text; the known member name pendingPublishPins_ is fixed by T-06)
//   - member-access receiver disambiguation uses type/field information tracked
//     in this source only. For an unknown receiver type, only the fixed Registry
//     member spelling pendingPublishPins_ is treated as Registry evidence; a
//     generic member name such as registry is not enough. Unknown types/fields
//     can therefore cause false negatives; this is not a full C++ name resolver
//   - preprocessor/macro expansion
//   - template-dependent declarations and multi-declarator non-auto shadowing
// Scope handling:
//   - registry aliases and blocked names use lexical brace scopes; an inner
//     non-registry declaration with the same name shadows an outer alias
//   - type-body fields are recorded separately for member-access receivers
//   - parameters and lambda init-captures are attached to the next body scope
//   - every non-registry simple declaration recorded as blocked only affects
//     lookups of that name; it does not resolve arbitrary C++ types.
struct PinRegistryScopeBindings
{
    std::set<std::string> registryAliases;
    std::set<std::string> blockedNames;
};

struct PinRegistryPendingBinding
{
    std::string name;
    bool registryAlias = false;
};

bool containsOldPinRemoveCall (const std::string& rawSource)
{
    const auto tokens = tokenizeSource (rawSource);
    const std::string registryType = "PendingPublishPinRegistry";
    const std::string registryMember = "pendingPublishPins_";

    std::vector<PinRegistryScopeBindings> scopes (1);
    std::map<std::string, std::string> variableTypeNames;
    std::map<std::string, std::map<std::string, bool>> structFieldIsRegistry;
    std::vector<bool> braceIsTypeBody;
    std::vector<std::string> braceTypeNames;
    std::vector<PinRegistryPendingBinding> pendingBindings;
    bool pendingTypeDefinition = false;
    std::string pendingTypeName;
    int parenDepth = 0;
    int bracketDepth = 0;

    static const std::set<std::string> nonTypeKeywords = {
        "alignas", "alignof", "asm", "auto", "break", "case", "catch", "class",
        "concept", "const", "consteval", "constexpr", "constinit", "const_cast",
        "continue", "co_await", "co_return", "co_yield", "decltype", "default",
        "delete", "do", "dynamic_cast", "else", "enum", "explicit", "export",
        "extern", "false", "final", "for", "friend", "goto", "if", "inline",
        "mutable", "namespace", "new", "noexcept", "nullptr", "operator",
        "override", "private", "protected", "public", "register",
        "reinterpret_cast", "requires", "return", "sizeof", "static",
        "static_assert", "static_cast", "struct", "switch", "template", "this",
        "thread_local", "throw", "true", "try", "typedef", "typeid", "typename",
        "union", "using", "virtual", "volatile", "while"
    };

    const auto isNonTypeKeyword = [&] (const std::string& text) -> bool
    {
        return nonTypeKeywords.find (text) != nonTypeKeywords.end();
    };

    const auto lookupStructField = [&] (const std::string& typeName,
                                        const std::string& fieldName) -> int
    {
        const auto typeIt = structFieldIsRegistry.find (typeName);
        if (typeIt == structFieldIsRegistry.end())
            return -1;
        const auto fieldIt = typeIt->second.find (fieldName);
        if (fieldIt == typeIt->second.end())
            return -1;
        return fieldIt->second ? 1 : 0;
    };

    const auto resolveMemberReceiver = [&] (const std::string& base,
                                            const std::string& op,
                                            const std::string& field) -> bool
    {
        if (op == "::")
        {
            // Qualified/static member access is resolved only when the declaring
            // type and field type were seen in this source; unknown qualified
            // receivers are not guessed from a same-named field elsewhere.
            return lookupStructField (base, field) == 1;
        }

        if (base == "this")
        {
            // Only the fixed Registry member spelling is registry-specific
            // evidence. A generic member name such as registry is not enough.
            return field == registryMember;
        }

        const auto variableIt = variableTypeNames.find (base);
        if (variableIt != variableTypeNames.end())
        {
            // Type information is authoritative when the base type is known.
            // If the field is not found in that type, do not guess from names.
            const int fieldResolution = lookupStructField (variableIt->second, field);
            return fieldResolution == 1;
        }

        // Unknown receiver type: only the fixed Registry member spelling is
        // Registry-specific evidence. Generic field names are not inferred.
        return field == registryMember;
    };

    const auto findMatching = [&] (std::size_t openIndex,
                                   const std::string& openToken,
                                   const std::string& closeToken) -> std::size_t
    {
        if (openIndex >= tokens.size() || tokens[openIndex] != openToken)
            return std::string::npos;

        int depth = 0;
        for (std::size_t i = openIndex; i < tokens.size(); ++i)
        {
            if (tokens[i] == openToken)
                ++depth;
            else if (tokens[i] == closeToken)
            {
                --depth;
                if (depth == 0)
                    return i;
            }
        }

        return std::string::npos;
    };

    const auto isKnownAlias = [&] (const std::string& name) -> bool
    {
        for (auto it = scopes.rbegin(); it != scopes.rend(); ++it)
        {
            if (it->registryAliases.find (name) != it->registryAliases.end())
                return true;
            if (it->blockedNames.find (name) != it->blockedNames.end())
                return false;
        }

        return name == registryMember;
    };

    const auto applyBinding = [&] (PinRegistryScopeBindings& scope,
                                   const std::string& name,
                                   bool registryAlias)
    {
        if (! isIdentifierText (name))
            return;

        if (registryAlias)
        {
            scope.blockedNames.erase (name);
            scope.registryAliases.insert (name);
        }
        else
        {
            scope.registryAliases.erase (name);
            scope.blockedNames.insert (name);
        }
    };

    const auto addCurrentBinding = [&] (const std::string& name, bool registryAlias)
    {
        if (! scopes.empty())
            applyBinding (scopes.back(), name, registryAlias);
    };

    const auto addBindingForDeclaredName = [&] (const std::string& name, bool registryAlias)
    {
        if (parenDepth > 0)
            pendingBindings.push_back (PinRegistryPendingBinding { name, registryAlias });
        else
            addCurrentBinding (name, registryAlias);
    };

    const auto isMemberExpression = [&] (std::size_t begin, std::size_t end) -> bool
    {
        if (end <= begin || ! isIdentifierText (tokens[begin]))
            return false;

        std::size_t k = begin + 1;
        while (k < end)
        {
            if (k + 1 >= end
                || (tokens[k] != "." && tokens[k] != "->" && tokens[k] != "::")
                || ! isIdentifierText (tokens[k + 1]))
            {
                return false;
            }
            k += 2;
        }

        return true;
    };

    const auto isRegistryMemberExpression = [&] (std::size_t begin, std::size_t end) -> bool
    {
        if (end <= begin)
            return false;

        if (end - begin == 3 && isIdentifierText (tokens[begin])
            && (tokens[begin + 1] == "." || tokens[begin + 1] == "->"
                || tokens[begin + 1] == "::")
            && isIdentifierText (tokens[begin + 2]))
        {
            return resolveMemberReceiver (tokens[begin], tokens[begin + 1], tokens[begin + 2]);
        }

        if (isMemberExpression (begin, end) && end - begin > 3)
        {
            const std::string& member = tokens[end - 1];
            if (member == registryMember)
                return true;
        }

        return false;
    };

    const auto isSimpleRegistryAliasInitializer =
        [&] (std::size_t begin, std::size_t end) -> bool
    {
        for (;;)
        {
            bool changed = false;

            while (begin + 1 < end && tokens[begin] == "(" && tokens[end - 1] == ")")
            {
                const auto close = findMatching (begin, "(", ")");
                if (close != end - 1)
                    break;
                ++begin;
                --end;
                changed = true;
            }

            while (begin < end && (tokens[begin] == "&" || tokens[begin] == "*"))
            {
                ++begin;
                changed = true;
            }

            if (begin + 4 < end && tokens[begin] == "std"
                && tokens[begin + 1] == "::"
                && tokens[begin + 2] == "addressof"
                && tokens[begin + 3] == "("
                && tokens[end - 1] == ")")
            {
                const auto close = findMatching (begin + 3, "(", ")");
                if (close == end - 1)
                {
                    begin += 4;
                    --end;
                    changed = true;
                }
            }

            if (! changed)
                break;
        }

        if (end <= begin)
            return false;

        if (end - begin == 1 && isIdentifierText (tokens[begin]))
            return isKnownAlias (tokens[begin]);

        if (isRegistryMemberExpression (begin, end))
            return true;

        return false;
    };

    const auto isKnownReceiverExpression = [&] (std::size_t begin, std::size_t end) -> bool
    {
        while (end > begin + 1 && tokens[begin] == "(" && tokens[end - 1] == ")")
        {
            const auto close = findMatching (begin, "(", ")");
            if (close != end - 1)
                break;
            ++begin;
            --end;
        }

        while (begin < end && (tokens[begin] == "*" || tokens[begin] == "&"))
            ++begin;

        if (begin >= end)
            return false;

        if (end - begin == 1 && isIdentifierText (tokens[begin]))
            return isKnownAlias (tokens[begin]);

        if (isRegistryMemberExpression (begin, end))
            return true;

        return false;
    };

    const auto parseCaptureSegment = [&] (std::size_t segBegin, std::size_t segEnd)
    {
        if (segEnd <= segBegin)
            return;

        std::size_t eqAt = std::string::npos;
        int localParen = 0;
        int localBracket = 0;
        int localBrace = 0;

        for (std::size_t k = segBegin; k < segEnd; ++k)
        {
            const std::string& t = tokens[k];
            if (t == "(")
                ++localParen;
            else if (t == ")")
                --localParen;
            else if (t == "[")
                ++localBracket;
            else if (t == "]")
                --localBracket;
            else if (t == "{")
                ++localBrace;
            else if (t == "}")
                --localBrace;
            else if (t == "=" && localParen == 0 && localBracket == 0 && localBrace == 0)
            {
                eqAt = k;
                break;
            }
        }

        if (eqAt == std::string::npos || eqAt <= segBegin)
            return;

        const std::size_t nameIndex = eqAt - 1;
        if (! isIdentifierText (tokens[nameIndex]))
            return;

        if (nameIndex > segBegin)
        {
            if (nameIndex - segBegin != 1 || tokens[segBegin] != "&")
                return;
        }

        if (tokens[nameIndex] == registryMember || tokens[nameIndex] == "this")
            return;

        const bool registryAlias =
            isSimpleRegistryAliasInitializer (eqAt + 1, segEnd);
        pendingBindings.push_back (
            PinRegistryPendingBinding { tokens[nameIndex], registryAlias });
    };

    const auto parseLambdaCaptureList = [&] (std::size_t openIndex, std::size_t closeIndex)
    {
        if (closeIndex <= openIndex + 1)
            return;

        const std::string& after = (closeIndex + 1 < tokens.size())
                                       ? tokens[closeIndex + 1]
                                       : std::string {};
        const bool looksLikeLambda = after == "(" || after == "{" || after == "mutable"
            || after == "noexcept" || after == "->" || after == "constexpr"
            || after == "consteval" || after == "<";
        if (! looksLikeLambda)
            return;

        std::size_t segBegin = openIndex + 1;
        int localParen = 0;
        int localBracket = 0;
        int localBrace = 0;

        for (std::size_t k = openIndex + 1; k < closeIndex; ++k)
        {
            const std::string& t = tokens[k];
            if (t == "(")
                ++localParen;
            else if (t == ")")
                --localParen;
            else if (t == "[")
                ++localBracket;
            else if (t == "]")
                --localBracket;
            else if (t == "{")
                ++localBrace;
            else if (t == "}")
                --localBrace;
            else if (t == "," && localParen == 0 && localBracket == 0 && localBrace == 0)
            {
                parseCaptureSegment (segBegin, k);
                segBegin = k + 1;
            }
        }

        parseCaptureSegment (segBegin, closeIndex);
    };

    const auto tryRecordShadowDeclaration = [&] (std::size_t nameIndex)
    {
        if (nameIndex + 1 >= tokens.size()
            || ! isIdentifierText (tokens[nameIndex])
            || isNonTypeKeyword (tokens[nameIndex])
            || tokens[nameIndex] == registryType
            || tokens[nameIndex] == registryMember)
        {
            return;
        }

        const std::string& follow = tokens[nameIndex + 1];
        const bool declarationFollow = follow == "=" || follow == ";" || follow == ","
            || follow == ")" || follow == "[" || follow == "{";
        if (! declarationFollow)
            return;

        std::size_t k = nameIndex;
        while (k > 0)
        {
            const std::string& prev = tokens[k - 1];
            if (prev == "(" || prev == ")" || prev == "[")
                break;
            if (prev == "const" || prev == "volatile" || prev == "static"
                || prev == "constexpr" || prev == "mutable" || prev == "extern"
                || prev == "typename" || prev == "struct" || prev == "class"
                || prev == "enum" || prev == "*" || prev == "&" || prev == "&&")
            {
                --k;
                continue;
            }
            break;
        }

        // Skip a trailing template argument list: Wrapper<int> x;
        while (k > 0 && tokens[k - 1] == ">")
        {
            int angleDepth = 0;
            std::size_t probe = k;
            bool matched = false;

            while (probe > 0)
            {
                --probe;
                if (tokens[probe] == ">")
                    ++angleDepth;
                else if (tokens[probe] == "<")
                {
                    --angleDepth;
                    if (angleDepth == 0)
                    {
                        matched = true;
                        break;
                    }
                }
            }

            if (! matched)
                break;
            k = probe; // index of '<'; type name sits immediately before it
        }

        if (k == 0)
            return;

        const std::string& typeToken = tokens[k - 1];
        if (! isIdentifierText (typeToken) || isNonTypeKeyword (typeToken))
            return;

        std::size_t typeStart = k - 1;
        while (typeStart >= 2 && tokens[typeStart - 1] == "::"
               && isIdentifierText (tokens[typeStart - 2]))
        {
            typeStart -= 2;
        }

        bool hasRegistryType = false;
        for (std::size_t t = typeStart; t < k; ++t)
        {
            if (tokens[t] == registryType)
            {
                hasRegistryType = true;
                break;
            }
        }

        const bool insideTypeBody =
            ! braceIsTypeBody.empty() && braceIsTypeBody.back();
        const std::string currentTypeName =
            ! braceTypeNames.empty() ? braceTypeNames.back() : std::string {};

        if (hasRegistryType)
        {
            if (insideTypeBody && parenDepth == 0 && bracketDepth == 0
                && ! currentTypeName.empty())
            {
                structFieldIsRegistry[currentTypeName][tokens[nameIndex]] = true;
            }
            return; // explicit registry-type declaration path handles the binding/field
        }

        if (typeStart > 0)
        {
            const std::string& boundary = tokens[typeStart - 1];
            const bool validBoundary =
                boundary == "{" || boundary == "}" || boundary == ";" || boundary == "("
                || boundary == "," || boundary == ":" || boundary == "else"
                || boundary == "do" || boundary == "const" || boundary == "volatile"
                || boundary == "static" || boundary == "constexpr" || boundary == "mutable"
                || boundary == "extern" || boundary == "typename" || boundary == "struct"
                || boundary == "class" || boundary == "enum" || boundary == "unsigned"
                || boundary == "signed" || boundary == "long" || boundary == "short";
            if (! validBoundary)
                return;
        }

        if (insideTypeBody && parenDepth == 0 && bracketDepth == 0)
        {
            if (! currentTypeName.empty())
                structFieldIsRegistry[currentTypeName][tokens[nameIndex]] = false;
            return; // class/struct field is not a local shadow
        }

        variableTypeNames[tokens[nameIndex]] = typeToken;
        addBindingForDeclaredName (tokens[nameIndex], false);
    };

    const auto tryRecordAutoDeclarators = [&] (std::size_t autoIndex)
    {
        std::size_t j = autoIndex + 1;
        while (j < tokens.size() && (tokens[j] == "const" || tokens[j] == "volatile"))
            ++j;

        for (;;)
        {
            while (j < tokens.size() && (tokens[j] == "&" || tokens[j] == "*"
                                          || tokens[j] == "&&"))
            {
                ++j;
            }

            if (j >= tokens.size() || ! isIdentifierText (tokens[j])
                || tokens[j] == registryType)
            {
                return;
            }

            const std::string declaredName = tokens[j];
            ++j;

            if (j >= tokens.size() || tokens[j] != "=")
            {
                addBindingForDeclaredName (declaredName, false);
                return;
            }
            ++j;

            const std::size_t initializerBegin = j;
            int localParen = 0;
            int localBracket = 0;
            int localBrace = 0;

            for (; j < tokens.size(); ++j)
            {
                const std::string& t = tokens[j];
                if (t == "(")
                    ++localParen;
                else if (t == ")")
                {
                    if (localParen == 0)
                        break;
                    --localParen;
                }
                else if (t == "[")
                    ++localBracket;
                else if (t == "]")
                {
                    if (localBracket == 0)
                        break;
                    --localBracket;
                }
                else if (t == "{")
                    ++localBrace;
                else if (t == "}")
                {
                    if (localBrace == 0)
                        break;
                    --localBrace;
                }
                else if ((t == ";" || t == ",")
                         && localParen == 0 && localBracket == 0 && localBrace == 0)
                {
                    break;
                }
            }

            if (initializerBegin < j
                && (tokens[initializerBegin] == "static_cast"
                    || tokens[initializerBegin] == "reinterpret_cast"
                    || tokens[initializerBegin] == "dynamic_cast")
                && initializerBegin + 1 < j
                && tokens[initializerBegin + 1] == "<")
            {
                std::size_t q = initializerBegin + 2;
                while (q < j && (! isIdentifierText (tokens[q])
                                 || isNonTypeKeyword (tokens[q])))
                {
                    ++q;
                }
                if (q < j && isIdentifierText (tokens[q])
                    && ! isNonTypeKeyword (tokens[q]))
                {
                    variableTypeNames[declaredName] = tokens[q];
                }
            }

            const bool registryAlias =
                isSimpleRegistryAliasInitializer (initializerBegin, j);
            if (registryAlias)
                addBindingForDeclaredName (declaredName, true);
            else
                addBindingForDeclaredName (declaredName, false);

            if (j >= tokens.size() || tokens[j] != ",")
                return;

            ++j;
        }
    };

    for (std::size_t i = 0; i < tokens.size(); ++i)
    {
        const std::string& token = tokens[i];

        if (token == "struct" || token == "class")
        {
            const std::string previous = i > 0 ? tokens[i - 1] : std::string {};
            if (previous != "<" && previous != "," && previous != "enum")
            {
                pendingTypeDefinition = true;
                pendingTypeName =
                    (i + 1 < tokens.size() && isIdentifierText (tokens[i + 1])
                     && ! isNonTypeKeyword (tokens[i + 1]))
                        ? tokens[i + 1]
                        : std::string {};
            }
            else
            {
                pendingTypeDefinition = false;
                pendingTypeName.clear();
            }
        }
        else if (token == ";" && parenDepth == 0 && bracketDepth == 0)
        {
            pendingTypeDefinition = false;
            pendingTypeName.clear();
            pendingBindings.clear();
        }

        if (token == "(")
        {
            ++parenDepth;
        }
        else if (token == ")")
        {
            if (parenDepth > 0)
                --parenDepth;
        }
        else if (token == "[")
        {
            const auto close = findMatching (i, "[", "]");
            if (close != std::string::npos && close > i + 1)
                parseLambdaCaptureList (i, close);
            ++bracketDepth;
        }
        else if (token == "]")
        {
            if (bracketDepth > 0)
                --bracketDepth;
        }
        else if (token == "{")
        {
            const bool typeBody = pendingTypeDefinition;
            const std::string typeName = typeBody ? pendingTypeName : std::string {};
            pendingTypeDefinition = false;
            pendingTypeName.clear();
            scopes.emplace_back();

            for (const auto& binding : pendingBindings)
                applyBinding (scopes.back(), binding.name, binding.registryAlias);
            pendingBindings.clear();

            braceIsTypeBody.push_back (typeBody);
            braceTypeNames.push_back (typeName);
            continue;
        }
        else if (token == "}")
        {
            const bool closingTypeBody =
                ! braceIsTypeBody.empty() && braceIsTypeBody.back();
            const std::string closingTypeName =
                ! braceTypeNames.empty() ? braceTypeNames.back() : std::string {};

            if (! braceIsTypeBody.empty())
                braceIsTypeBody.pop_back();
            if (! braceTypeNames.empty())
                braceTypeNames.pop_back();
            if (scopes.size() > 1)
                scopes.pop_back();

            if (closingTypeBody)
            {
                const bool outerIsTypeBody =
                    ! braceIsTypeBody.empty() && braceIsTypeBody.back();
                const std::string outerTypeName =
                    ! braceTypeNames.empty() ? braceTypeNames.back() : std::string {};
                std::size_t j = i + 1;
                while (j < tokens.size() && isIdentifierText (tokens[j]))
                {
                    const std::string declaredName = tokens[j];
                    if (j + 1 >= tokens.size())
                        break;

                    const std::string& follow = tokens[j + 1];
                    if (follow != ";" && follow != "=" && follow != ","
                        && follow != "[" && follow != "{")
                    {
                        break;
                    }

                    if (outerIsTypeBody)
                    {
                        if (! outerTypeName.empty())
                        {
                            structFieldIsRegistry[outerTypeName][declaredName] =
                                (closingTypeName == registryType);
                        }
                    }
                    else if (declaredName != registryMember)
                    {
                        if (! closingTypeName.empty())
                            variableTypeNames[declaredName] = closingTypeName;
                        addBindingForDeclaredName (declaredName, false);
                    }

                    if (follow != ",")
                        break;

                    j += 2;
                    while (j < tokens.size() && (tokens[j] == "*" || tokens[j] == "&"
                                                  || tokens[j] == "&&"))
                    {
                        ++j;
                    }
                }
            }

            pendingTypeDefinition = false;
            pendingTypeName.clear();
            continue;
        }

        if (token == registryType)
        {
            const std::string previous = i > 0 ? tokens[i - 1] : std::string {};
            if (previous != "class" && previous != "struct" && previous != "using"
                && previous != "~")
            {
                std::size_t j = i + 1;
                while (j < tokens.size() && (tokens[j] == "const"
                                              || tokens[j] == "volatile"
                                              || tokens[j] == "*"
                                              || tokens[j] == "&"
                                              || tokens[j] == "&&"))
                {
                    ++j;
                }

                if (j + 1 < tokens.size() && isIdentifierText (tokens[j]))
                {
                    const std::string& follow = tokens[j + 1];
                    const bool declarationShape =
                        follow == "=" || follow == ";" || follow == ","
                        || follow == ")" || follow == "[" || follow == "{";

                    if (declarationShape)
                    {
                        const std::string declared = tokens[j];
                        const bool insideTypeBody =
                            ! braceIsTypeBody.empty() && braceIsTypeBody.back();

                        if (insideTypeBody && parenDepth == 0 && bracketDepth == 0)
                        {
                            if (! braceTypeNames.empty() && ! braceTypeNames.back().empty())
                            {
                                structFieldIsRegistry[braceTypeNames.back()][declared] = true;
                            }
                        }
                        else
                            addBindingForDeclaredName (declared, true);
                    }
                }
            }
        }

        if (token == "auto")
            tryRecordAutoDeclarators (i);

        if (isIdentifierText (token))
            tryRecordShadowDeclaration (i);

        if (i >= 2 && token == "remove"
            && (tokens[i - 1] == "." || tokens[i - 1] == "->")
            && i + 1 < tokens.size() && tokens[i + 1] == "(")
        {
            bool knownReceiver = false;

            if (i >= 3 && tokens[i - 2] == ")")
            {
                int depth = 0;
                std::size_t open = std::string::npos;
                for (std::size_t k = i - 1; k-- > 0; )
                {
                    if (tokens[k] == ")")
                        ++depth;
                    else if (tokens[k] == "(")
                    {
                        --depth;
                        if (depth == 0)
                        {
                            open = k;
                            break;
                        }
                    }
                    if (k == 0)
                        break;
                }

                if (open != std::string::npos)
                    knownReceiver = isKnownReceiverExpression (open + 1, i - 2);
            }
            else if (isIdentifierText (tokens[i - 2]))
            {
                const std::string& receiver = tokens[i - 2];
                const bool memberPrefix = i >= 4
                    && (tokens[i - 3] == "." || tokens[i - 3] == "->"
                        || tokens[i - 3] == "::")
                    && isIdentifierText (tokens[i - 4]);

                if (memberPrefix)
                {
                    knownReceiver =
                        resolveMemberReceiver (tokens[i - 4], tokens[i - 3], receiver);
                }
                else if (isKnownAlias (receiver))
                {
                    knownReceiver = true;
                }
            }

            if (knownReceiver)
                return true;
        }

        if (i + 3 < tokens.size() && token == registryType
            && tokens[i + 1] == "::" && tokens[i + 2] == "remove"
            && tokens[i + 3] == "(")
        {
            std::size_t chainStart = i;
            while (chainStart >= 2 && tokens[chainStart - 1] == "::"
                   && isIdentifierText (tokens[chainStart - 2]))
            {
                chainStart -= 2;
            }

            // A return type of `void` means this is an out-of-line declaration/
            // definition rather than a qualified call expression.
            const bool qualifiedDefinition =
                chainStart > 0 && tokens[chainStart - 1] == "void";
            if (! qualifiedDefinition)
                return true;
        }
    }

    return false;
}

bool hasTokenizedEnqueueFailureCleanup (const std::string& functionBody)
{
    if (functionBody.empty())
        return false;

    const auto normalized = normalizedSourceText (functionBody);
    return normalized.find ("PinTokenpinToken{};") != std::string::npos
        && normalized.find ("PinTokentoken{};") != std::string::npos
        && normalized.find ("cleanupCtx{&pendingPublishPins_,pinToken}") != std::string::npos
        && normalized.find ("releaseByToken(c->token,ReleaseReason::EnqueueFailure)")
               != std::string::npos;
}

bool containsForbiddenPinRelease (const std::string& normalizedText)
{
    return normalizedText.find ("releaseByToken") != std::string::npos
        || normalizedText.find ("releaseEntryByTokenLocked") != std::string::npos
        || normalizedText.find (".remove(") != std::string::npos
        || normalizedText.find ("->remove(") != std::string::npos
        || normalizedText.find ("drainCompletedNonRt") != std::string::npos;
}

bool containsPinRelease (const std::string& normalizedText)
{
    return containsForbiddenPinRelease (normalizedText)
        || normalizedText.find ("drainAllForShutdown") != std::string::npos;
}

struct TokenSpan
{
    std::size_t begin = 0;
    std::size_t end = 0;
};

std::size_t findMatchingToken (const std::vector<std::string>& tokens,
                               std::size_t openIndex,
                               const char* openToken,
                               const char* closeToken)
{
    if (openIndex >= tokens.size() || tokens[openIndex] != openToken)
        return std::string::npos;

    int depth = 0;
    for (std::size_t i = openIndex; i < tokens.size(); ++i)
    {
        if (tokens[i] == openToken)
            ++depth;
        else if (tokens[i] == closeToken)
        {
            --depth;
            if (depth == 0)
                return i;
        }
    }

    return std::string::npos;
}

// Returns the first token index after one C++ statement starting at start.
// It recognises blocks, if/else, for/while/switch, and do/while; other
// statements end at the first top-level semicolon. This is a source-contract
// parser, not a full C++ parser.
std::size_t findStatementEnd (const std::vector<std::string>& tokens,
                              std::size_t start,
                              std::size_t limit)
{
    if (start >= limit)
        return limit;

    std::size_t i = start;
    while (i < limit && tokens[i] == ";")
        ++i;

    if (i >= limit)
        return limit;

    const std::string& first = tokens[i];

    if (first == "{")
    {
        const auto close = findMatchingToken (tokens, i, "{", "}");
        return close == std::string::npos || close >= limit ? limit : close + 1;
    }

    if (first == "if")
    {
        std::size_t j = i + 1;
        if (j < limit && tokens[j] == "constexpr")
            ++j;

        if (j >= limit || tokens[j] != "(")
            return limit;

        const auto close = findMatchingToken (tokens, j, "(", ")");
        if (close == std::string::npos || close >= limit)
            return limit;

        std::size_t end = findStatementEnd (tokens, close + 1, limit);
        if (end < limit && tokens[end] == "else")
            end = findStatementEnd (tokens, end + 1, limit);
        return end;
    }

    if (first == "for" || first == "while" || first == "switch")
    {
        std::size_t j = i + 1;
        if (j >= limit || tokens[j] != "(")
            return limit;

        const auto close = findMatchingToken (tokens, j, "(", ")");
        if (close == std::string::npos || close >= limit)
            return limit;

        return findStatementEnd (tokens, close + 1, limit);
    }

    if (first == "do")
    {
        std::size_t j = findStatementEnd (tokens, i + 1, limit);
        if (j < limit && tokens[j] == "while")
        {
            ++j;
            if (j < limit && tokens[j] == "(")
            {
                const auto close = findMatchingToken (tokens, j, "(", ")");
                if (close != std::string::npos && close < limit)
                    j = close + 1;
            }
            if (j < limit && tokens[j] == ";")
                ++j;
        }
        return j;
    }

    int parens = 0;
    int brackets = 0;
    int braces = 0;

    for (std::size_t j = i; j < limit; ++j)
    {
        const std::string& t = tokens[j];
        if (t == "(")
            ++parens;
        else if (t == ")")
        {
            if (parens > 0)
                --parens;
        }
        else if (t == "[")
            ++brackets;
        else if (t == "]")
        {
            if (brackets > 0)
                --brackets;
        }
        else if (t == "{")
            ++braces;
        else if (t == "}")
        {
            if (braces == 0)
                return j;
            --braces;
        }
        else if (t == ";" && parens == 0 && brackets == 0 && braces == 0)
        {
            return j + 1;
        }
    }

    return limit;
}

std::vector<TokenSpan> collectTopLevelStatements (const std::vector<std::string>& tokens,
                                                  std::size_t begin,
                                                  std::size_t end)
{
    std::vector<TokenSpan> statements;
    std::size_t p = begin;

    while (p < end)
    {
        if (tokens[p] == ";")
        {
            ++p;
            continue;
        }

        const auto statementEnd = findStatementEnd (tokens, p, end);
        if (statementEnd <= p)
            break;

        statements.push_back (TokenSpan { p, statementEnd });
        p = statementEnd;
    }

    return statements;
}

std::size_t countTokenSequence (const std::vector<std::string>& tokens,
                                std::size_t begin,
                                std::size_t end,
                                const std::vector<std::string>& pattern)
{
    if (pattern.empty() || end <= begin)
        return 0;

    std::size_t count = 0;

    for (std::size_t i = begin; i + pattern.size() <= end; ++i)
    {
        bool match = true;
        for (std::size_t k = 0; k < pattern.size(); ++k)
        {
            if (tokens[i + k] != pattern[k])
            {
                match = false;
                break;
            }
        }

        if (match)
        {
            ++count;
            i += pattern.size() - 1;
        }
    }

    return count;
}

std::size_t findTokenSequence (const std::vector<std::string>& tokens,
                               std::size_t begin,
                               std::size_t end,
                               const std::vector<std::string>& pattern)
{
    if (pattern.empty() || end <= begin)
        return std::string::npos;

    for (std::size_t i = begin; i + pattern.size() <= end; ++i)
    {
        bool match = true;
        for (std::size_t k = 0; k < pattern.size(); ++k)
        {
            if (tokens[i + k] != pattern[k])
            {
                match = false;
                break;
            }
        }

        if (match)
            return i;
    }

    return std::string::npos;
}

std::string joinTokenRange (const std::vector<std::string>& tokens,
                            std::size_t begin,
                            std::size_t end)
{
    std::string out;
    for (std::size_t i = begin; i < end && i < tokens.size(); ++i)
        out += tokens[i];
    return out;
}

bool extractBranchSpan (const std::vector<std::string>& tokens,
                        std::size_t start,
                        std::size_t limit,
                        TokenSpan& inner,
                        std::size_t& nextIndex)
{
    if (start >= limit)
        return false;

    if (tokens[start] == "{")
    {
        const auto close = findMatchingToken (tokens, start, "{", "}");
        if (close == std::string::npos || close >= limit)
            return false;

        inner = TokenSpan { start + 1, close };
        nextIndex = close + 1;
        return true;
    }

    const auto end = findStatementEnd (tokens, start, limit);
    if (end <= start)
        return false;

    inner = TokenSpan { start, end };
    nextIndex = end;
    return true;
}

struct IfStatementParts
{
    bool valid = false;
    std::size_t conditionOpen = 0;
    std::size_t conditionClose = 0;
    TokenSpan thenBranch;
    bool hasElse = false;
    TokenSpan elseBranch;
    std::size_t nextIndex = 0;
};

bool parseIfStatement (const std::vector<std::string>& tokens,
                       std::size_t start,
                       std::size_t limit,
                       IfStatementParts& parts)
{
    if (start >= limit || tokens[start] != "if")
        return false;

    std::size_t j = start + 1;
    if (j < limit && tokens[j] == "constexpr")
        ++j;
    if (j >= limit || tokens[j] != "(")
        return false;

    const auto close = findMatchingToken (tokens, j, "(", ")");
    if (close == std::string::npos || close >= limit)
        return false;

    parts.conditionOpen = j + 1;
    parts.conditionClose = close;

    std::size_t next = 0;
    if (! extractBranchSpan (tokens, close + 1, limit, parts.thenBranch, next))
        return false;

    parts.nextIndex = next;

    if (next < limit && tokens[next] == "else")
    {
        std::size_t nextAfterElse = 0;
        if (! extractBranchSpan (tokens, next + 1, limit,
                                 parts.elseBranch, nextAfterElse))
        {
            return false;
        }
        parts.hasElse = true;
        parts.nextIndex = nextAfterElse;
    }

    parts.valid = true;
    return true;
}

// Accepted existence-check forms for the CoordinatorLoop pointer:
//   coordinatorLoop_
//   coordinatorLoop_ != nullptr / nullptr != coordinatorLoop_
//   coordinatorLoop_.get()
//   coordinatorLoop_.get() != nullptr / nullptr != coordinatorLoop_.get()
// Negated or unrelated predicates are intentionally rejected.
bool isCoordinatorLoopPresenceCondition (const std::vector<std::string>& tokens,
                                         std::size_t begin,
                                         std::size_t end)
{
    while (end > begin + 1 && tokens[begin] == "(" && tokens[end - 1] == ")")
    {
        const auto close = findMatchingToken (tokens, begin, "(", ")");
        if (close != end - 1)
            break;
        ++begin;
        --end;
    }

    const std::string text = joinTokenRange (tokens, begin, end);
    return text == "coordinatorLoop_"
        || text == "coordinatorLoop_!=nullptr"
        || text == "nullptr!=coordinatorLoop_"
        || text == "coordinatorLoop_.get()"
        || text == "coordinatorLoop_.get()!=nullptr"
        || text == "nullptr!=coordinatorLoop_.get()";
}

bool findStopLoopTarget (const std::vector<std::string>& tokens,
                         std::size_t begin,
                         std::size_t end,
                         std::string& targetName)
{
    static const std::vector<std::string> stopPattern = {
        "coordinatorLoop_", "->", "stopLoop", "(", ")"
    };

    const auto at = findTokenSequence (tokens, begin, end, stopPattern);
    if (at == std::string::npos)
        return false;

    std::size_t assignmentEnd = at;

    // Accept redundant parentheses or brace initialization around the RHS:
    //   const bool joined = coordinatorLoop_->stopLoop();
    //   const bool joined = (coordinatorLoop_->stopLoop());
    //   const bool joined{coordinatorLoop_->stopLoop()};
    while (assignmentEnd > begin && tokens[assignmentEnd - 1] == "(")
        --assignmentEnd;

    if (assignmentEnd > begin && tokens[assignmentEnd - 1] == "{")
    {
        const std::size_t braceIndex = assignmentEnd - 1;
        if (braceIndex <= begin || ! isIdentifierText (tokens[braceIndex - 1]))
            return false;
        targetName = tokens[braceIndex - 1];
        return true;
    }

    if (assignmentEnd < begin + 2)
        return false;

    if (tokens[assignmentEnd - 1] != "="
        || ! isIdentifierText (tokens[assignmentEnd - 2]))
    {
        return false;
    }

    targetName = tokens[assignmentEnd - 2];
    return true;
}

bool hasSingleDirectTopLevelDrainStatement (const std::vector<std::string>& tokens,
                                            std::size_t begin,
                                            std::size_t end)
{
    static const std::vector<std::string> drainPattern = {
        "pendingPublishPins_", ".", "drainAllForShutdown", "(", ")"
    };

    const auto statements = collectTopLevelStatements (tokens, begin, end);
    std::size_t directDrainStatements = 0;

    for (const auto& statement : statements)
    {
        if (statement.end - statement.begin != drainPattern.size() + 1u)
            continue;

        bool match = true;
        for (std::size_t k = 0; k < drainPattern.size(); ++k)
        {
            if (tokens[statement.begin + k] != drainPattern[k])
            {
                match = false;
                break;
            }
        }

        if (match && tokens[statement.begin + drainPattern.size()] == ";")
            ++directDrainStatements;
    }

    return directDrainStatements == 1u;
}

// T-05 token-level shutdown contract.
// Confirmed by this parser:
//   - admission close is a top-level unconditional statement; preceding
//     statements must not conditionally skip it, transfer control, or touch the
//     registry/coordinator before admission is closed
//   - an outer top-level if checks coordinatorLoop_ presence (supported forms
//     listed in isCoordinatorLoopPresenceCondition), with an else branch
//   - stopLoop() is assigned once (parenthesized or brace-initialized RHS
//     accepted); join success/failure branches are explicit
//   - exactly one direct top-level drain statement in the success branch and
//     exactly one direct top-level drain statement in the outer else branch;
//     conditional/nested drains are rejected in both branches
//   - no drain or forbidden release API in the failure branch or elsewhere
//   - coordinatorLoop_.reset() appears once, after both join branches
// PR-4 / NR-02 handoff note: the single-reset requirement above describes the
// current PR-1 Runtime shape, including join failure. It is not a proof of
// future lifecycle safety. When PR-4 replaces join-failure handling with
// CoordinatorLoop/Registry/Engine retention and retry recovery, update this
// contract and add join-failure-to-recovery E2E tests.
// Not proven by this parser:
//   - full C++ parsing/name lookup, templates, macros, or overload resolution
//   - all runtime control-flow paths (e.g. an early return before a top-level
//     drain, exception paths, or a macro that expands to a conditional); this
//     is syntactic placement + token pattern checking
//   - alias/indirect release APIs other than the explicitly forbidden list
//   - close expression spelled through an alias or helper function
// Preprocessor directives are read as ordinary tokens; macro-expanded code is
// not analysed.
bool checkShutdownCoordinatorLoopContract (const std::string& rawBody)
{
    const auto tokens = tokenizeSource (rawBody);
    if (tokens.size() < 2 || tokens.front() != "{" || tokens.back() != "}")
        return false;

    const std::size_t bodyBegin = 1;
    const std::size_t bodyEnd = tokens.size() - 1;
    const auto topLevel = collectTopLevelStatements (tokens, bodyBegin, bodyEnd);
    if (topLevel.empty())
        return false;

    static const std::vector<std::string> closePattern = {
        "pendingPublishPins_", ".", "closeNewEntryAdmission", "(", ")", ";"
    };

    std::size_t closeStatementIndex = std::string::npos;

    for (std::size_t s = 0; s < topLevel.size(); ++s)
    {
        const auto& span = topLevel[s];
        if (span.end - span.begin != closePattern.size())
            continue;

        bool match = true;
        for (std::size_t k = 0; k < closePattern.size(); ++k)
        {
            if (tokens[span.begin + k] != closePattern[k])
            {
                match = false;
                break;
            }
        }

        if (! match)
            continue;

        if (closeStatementIndex != std::string::npos)
            return false;
        closeStatementIndex = s;
    }

    if (closeStatementIndex == std::string::npos)
        return false;

    // Statements before close must not conditionally skip it, transfer control,
    // or touch the registry/coordinator before admission is closed.
    for (std::size_t s = 0; s < closeStatementIndex; ++s)
    {
        const auto& span = topLevel[s];
        if (span.begin >= span.end)
            continue;

        const std::string& lead = tokens[span.begin];
        if (lead == "if" || lead == "for" || lead == "while" || lead == "switch"
            || lead == "do" || lead == "try" || lead == "return" || lead == "goto")
        {
            return false;
        }

        for (std::size_t k = span.begin; k < span.end; ++k)
        {
            const std::string& t = tokens[k];
            if (t == "return" || t == "goto" || t == "throw"
                || t == "pendingPublishPins_" || t == "coordinatorLoop_")
            {
                return false;
            }
        }
    }

    std::size_t closeTokenCount = 0;
    for (const auto& token : tokens)
    {
        if (token == "closeNewEntryAdmission")
            ++closeTokenCount;
    }
    if (closeTokenCount != 1u)
        return false;

    if (containsForbiddenPinRelease (normalizedSourceText (rawBody)))
        return false;

    for (const auto& token : tokens)
    {
        if (token == "markJoinFailurePinsRetained")
            return false;
    }

    bool foundOuterIf = false;
    IfStatementParts outerParts;

    for (std::size_t s = closeStatementIndex + 1; s < topLevel.size(); ++s)
    {
        const auto& span = topLevel[s];
        if (span.begin >= span.end || tokens[span.begin] != "if")
            continue;

        IfStatementParts candidate;
        if (! parseIfStatement (tokens, span.begin, span.end, candidate))
            continue;

        if (isCoordinatorLoopPresenceCondition (tokens, candidate.conditionOpen,
                                                candidate.conditionClose))
        {
            outerParts = candidate;
            foundOuterIf = true;
            break;
        }
    }

    if (! foundOuterIf || ! outerParts.hasElse)
        return false;

    static const std::vector<std::string> stopPattern = {
        "coordinatorLoop_", "->", "stopLoop", "(", ")"
    };
    if (countTokenSequence (tokens, bodyBegin, bodyEnd, stopPattern) != 1u)
        return false;

    const auto innerTop = collectTopLevelStatements (
        tokens, outerParts.thenBranch.begin, outerParts.thenBranch.end);
    if (innerTop.empty())
        return false;

    bool joinedIfFound = false;
    IfStatementParts joinedParts;

    // Form 1: if (const bool joined = coordinatorLoop_->stopLoop()) { ... }
    for (const auto& span : innerTop)
    {
        if (span.begin >= span.end || tokens[span.begin] != "if")
            continue;

        IfStatementParts candidate;
        if (! parseIfStatement (tokens, span.begin, span.end, candidate))
            continue;

        std::string targetName;
        if (findStopLoopTarget (tokens, candidate.conditionOpen,
                                candidate.conditionClose, targetName))
        {
            joinedParts = candidate;
            joinedIfFound = true;
            break;
        }
    }

    // Form 2: const bool joined = coordinatorLoop_->stopLoop(); if (joined) ...
    if (! joinedIfFound)
    {
        for (std::size_t s = 0; s < innerTop.size(); ++s)
        {
            const auto& span = innerTop[s];
            if (span.begin >= span.end || tokens[span.begin] == "if")
                continue;

            std::string targetName;
            if (! findStopLoopTarget (tokens, span.begin, span.end, targetName))
                continue;

            for (std::size_t t = s + 1; t < innerTop.size(); ++t)
            {
                const auto& ifSpan = innerTop[t];
                if (ifSpan.begin >= ifSpan.end || tokens[ifSpan.begin] != "if")
                    continue;

                IfStatementParts candidate;
                if (! parseIfStatement (tokens, ifSpan.begin, ifSpan.end, candidate))
                    continue;

                std::size_t cb = candidate.conditionOpen;
                std::size_t ce = candidate.conditionClose;
                while (ce > cb + 1 && tokens[cb] == "(" && tokens[ce - 1] == ")")
                {
                    ++cb;
                    --ce;
                }

                if (ce - cb == 1 && tokens[cb] == targetName)
                {
                    joinedParts = candidate;
                    joinedIfFound = true;
                    break;
                }
            }

            if (joinedIfFound)
                break;
        }
    }

    if (! joinedIfFound || ! joinedParts.hasElse)
        return false;

    const TokenSpan success = joinedParts.thenBranch;
    const TokenSpan failure = joinedParts.elseBranch;

    if (success.end <= success.begin || failure.end <= failure.begin)
        return false;

    static const std::vector<std::string> drainPattern = {
        "pendingPublishPins_", ".", "drainAllForShutdown", "(", ")"
    };

    const std::string successText = joinTokenRange (tokens, success.begin, success.end);
    const std::string failureText = joinTokenRange (tokens, failure.begin, failure.end);

    if (countTokenSequence (tokens, success.begin, success.end, drainPattern) != 1u)
        return false;

    // The final shutdown drain is required to run unconditionally on both the
    // join success path and the outer already-stopped path. Require exactly one
    // direct top-level drain statement in each branch; a drain nested in
    // if/loop/lambda/nested block is rejected.
    if (! hasSingleDirectTopLevelDrainStatement (tokens, success.begin, success.end))
        return false;

    if (containsForbiddenPinRelease (successText))
        return false;

    if (containsForbiddenPinRelease (failureText) || containsPinRelease (failureText))
        return false;

    if (successText.find ("coordinatorLoop_.reset()") != std::string::npos
        || failureText.find ("coordinatorLoop_.reset()") != std::string::npos)
    {
        return false;
    }

    static const std::vector<std::string> resetPattern = {
        "coordinatorLoop_", ".", "reset", "(", ")"
    };

    const auto resetAt = findTokenSequence (tokens, outerParts.thenBranch.begin,
                                            outerParts.thenBranch.end, resetPattern);
    if (resetAt == std::string::npos || resetAt < failure.end)
        return false;

    if (countTokenSequence (tokens, bodyBegin, bodyEnd, resetPattern) != 1u)
        return false;

    const TokenSpan outerElse = outerParts.elseBranch;
    if (outerElse.end <= outerElse.begin)
        return false;

    const std::string outerElseText = joinTokenRange (tokens, outerElse.begin,
                                                      outerElse.end);
    if (countTokenSequence (tokens, outerElse.begin, outerElse.end, drainPattern) != 1u)
        return false;
    if (! hasSingleDirectTopLevelDrainStatement (tokens, outerElse.begin, outerElse.end))
        return false;
    if (containsForbiddenPinRelease (outerElseText))
        return false;
    if (outerElseText.find ("coordinatorLoop_.reset()") != std::string::npos)
        return false;

    if (countTokenSequence (tokens, bodyBegin, bodyEnd, drainPattern) != 2u)
        return false;

    return true;
}

bool replaceOnce (std::string& text, const std::string& from, const std::string& to)
{
    const auto at = text.find (from);
    if (at == std::string::npos)
        return false;
    text.replace (at, from.size(), to);
    return true;
}

bool eraseOnce (std::string& text, const std::string& needle)
{
    return replaceOnce (text, needle, {});
}

bool insertAfterOnce (std::string& text, const std::string& marker, const std::string& insertion)
{
    const auto at = text.find (marker);
    if (at == std::string::npos)
        return false;
    text.insert (at + marker.size(), insertion);
    return true;
}

// ---- T-01..T-07: source contract tests ----
void checkSourceContracts()
{
    const auto header = readSource ("src/audioengine/AudioEngine.h");
    const auto timer = readSource ("src/audioengine/AudioEngine.Timer.cpp");
    const auto threading = readSource ("src/audioengine/AudioEngine.Threading.cpp");
    const auto cmake = readSource ("CMakeLists.txt");

    check (! header.empty(), "T-01 AudioEngine.h is readable");
    check (! timer.empty(), "T-01 AudioEngine.Timer.cpp is readable");
    check (! threading.empty(), "T-01 AudioEngine.Threading.cpp is readable");

    // T-01: old sequence-based release must not remain, independent of whitespace.
    check (! containsOldPinRemoveDeclaration (header)
               && ! containsOldPinRemoveDeclaration (timer)
               && ! containsOldPinRemoveDeclaration (threading),
           "T-01 old sequence-based remove declaration absent from header/Timer/Threading");
    check (! containsOldPinRemoveDefinition (header)
               && ! containsOldPinRemoveDefinition (timer)
               && ! containsOldPinRemoveDefinition (threading),
           "T-01 old sequence-based remove definition absent from header/Timer/Threading");
    check (! containsOldPinRemoveCall (header) && ! containsOldPinRemoveCall (timer)
               && ! containsOldPinRemoveCall (threading),
           "T-01 header/Timer/Threading have no old sequence-based remove cleanup calls");

    const std::string oldDeclarationUnspaced =
        "class PendingPublishPinRegistry { void remove(convo::isr::PublicationSequenceId seqId) noexcept; };";
    const std::string oldDeclarationSpaced =
        "class PendingPublishPinRegistry { void remove (\n convo :: isr :: PublicationSequenceId seqId ) noexcept ; };";
    const std::string oldInlineDefinition =
        "class PendingPublishPinRegistry { void remove(convo::isr::PublicationSequenceId seqId) noexcept { } };";
    const std::string oldOutOfLineDefinition =
        "void AudioEngine::PendingPublishPinRegistry::remove(convo::isr::PublicationSequenceId seqId) noexcept { }";
    check (containsOldPinRemoveDeclaration (oldDeclarationUnspaced)
               && containsOldPinRemoveDeclaration (oldDeclarationSpaced)
               && ! containsOldPinRemoveDefinition (oldDeclarationUnspaced)
               && ! containsOldPinRemoveDefinition (oldDeclarationSpaced),
           "T-01 detector distinguishes old remove declarations (synthetic mutation check)");
    check (containsOldPinRemoveDefinition (oldInlineDefinition)
               && containsOldPinRemoveDefinition (oldOutOfLineDefinition)
               && ! containsOldPinRemoveDeclaration (oldInlineDefinition)
               && ! containsOldPinRemoveDeclaration (oldOutOfLineDefinition)
               && ! containsOldPinRemoveCall (oldOutOfLineDefinition),
           "T-01 detector distinguishes old remove definitions (synthetic mutation check)");

    const std::string oldRegistryCall =
        "struct PinRegistryCleanup { PendingPublishPinRegistry* registry = nullptr; "
        "convo::isr::PublicationSequenceId seq = 0; } cleanupCtx { &pendingPublishPins_, seq };\n"
        "auto cleanupFn = [](void* ctx) noexcept { auto* c = static_cast<PinRegistryCleanup*>(ctx); "
        "if (c != nullptr && c->registry != nullptr) c->registry->remove(c->seq); };";
    const std::string oldRenamedRegistryContextCall =
        "struct RenamedCleanup { PendingPublishPinRegistry* reg = nullptr; "
        "convo::isr::PublicationSequenceId sequence = 0; } renamedCtx { &pendingPublishPins_, 0 };\n"
        "auto renamedFn = [](void* raw) noexcept { auto* any = static_cast<RenamedCleanup*>(raw); "
        "any->reg->remove(any->sequence); };";
    const std::string oldDirectCall = "pendingPublishPins_.remove(seq);";
    const std::string oldInlineCall =
        "if (insertOutcome != TryInsertOutcome::Inserted) pendingPublishPins_.remove(seq);";
    const std::string oldQualifiedCall =
        "auto cleanupFn = [](void* ctx) noexcept { AudioEngine::PendingPublishPinRegistry::remove(seq); };";
    const std::string oldRefAliasCall =
        "auto& pins = pendingPublishPins_; pins.remove(sequence);";
    const std::string oldRenamedAliasCall =
        "auto& q7 = pendingPublishPins_; q7.remove(anything);";
    const std::string oldLambdaAliasCall =
        "auto& pins = pendingPublishPins_; auto cleanupFn = [&]() noexcept { pins.remove(sequence); };";
    const std::string oldPointerAliasCall =
        "auto* pins = &pendingPublishPins_; pins->remove(c->seqId);";
    const std::string oldTypedPointerAliasCall =
        "PendingPublishPinRegistry* pins = &pendingPublishPins_; pins->remove(c->seqId);";
    const std::string oldLambdaInitCaptureCall =
        "auto fn = [&capPins = pendingPublishPins_]() noexcept { capPins.remove(anything); };";
    const std::string oldIterativeAliasCall =
        "auto& first = pendingPublishPins_; auto& second = first; second.remove(anything);";
    const std::string oldParenthesizedAliasCall =
        "auto* p = &pendingPublishPins_; (*p).remove(anything);";
    const std::string oldMultiDeclaratorAliasCall =
        "auto& first = pendingPublishPins_, &second = pendingPublishPins_; second.remove(anything);";
    const std::string oldMemberAccessAliasCall =
        "struct FieldProbe { PendingPublishPinRegistry* registry = nullptr; } fieldProbe; "
        "auto* r = fieldProbe.registry; r->remove(anything);";
    check (containsOldPinRemoveCall (oldRegistryCall)
               && containsOldPinRemoveCall (oldRenamedRegistryContextCall)
               && containsOldPinRemoveCall (oldDirectCall)
               && containsOldPinRemoveCall (oldInlineCall)
               && containsOldPinRemoveCall (oldQualifiedCall)
               && containsOldPinRemoveCall (oldRefAliasCall)
               && containsOldPinRemoveCall (oldRenamedAliasCall)
               && containsOldPinRemoveCall (oldLambdaAliasCall)
               && containsOldPinRemoveCall (oldLambdaInitCaptureCall)
               && containsOldPinRemoveCall (oldIterativeAliasCall)
               && containsOldPinRemoveCall (oldParenthesizedAliasCall)
               && containsOldPinRemoveCall (oldMultiDeclaratorAliasCall)
               && containsOldPinRemoveCall (oldMemberAccessAliasCall)
               && containsOldPinRemoveCall (oldPointerAliasCall)
               && containsOldPinRemoveCall (oldTypedPointerAliasCall),
           "T-01 detector rejects old remove call paths including aliases (synthetic mutation check)");

    const std::string shadowedUnrelatedCall =
        "auto& shadowPins = pendingPublishPins_; { struct ShadowOther { void remove(int) {} } "
        "shadowPins; int value = 0; shadowPins.remove(value); }";
    const std::string shadowedSimpleDeclarationCall =
        "struct ShadowOther { void remove(int) {} }; auto& shadowPins = pendingPublishPins_; "
        "{ ShadowOther shadowPins; shadowPins.remove(value); }";
    const std::string shadowedLambdaParameterCall =
        "auto& pins = pendingPublishPins_; auto probe = [](int pins) noexcept "
        "{ pins.remove(value); };";
    const std::string shadowedLambdaInitCaptureCall =
        "auto& capPins = pendingPublishPins_; struct Other { void remove(int) {} } otherCapture; "
        "auto fn = [&capPins = otherCapture]() noexcept { capPins.remove(0); };";
    const std::string memberNameCollisionCall =
        "struct MemberItem { void remove(int) {} }; "
        "struct MemberHolder { MemberItem* r = nullptr; } holder; "
        "auto& r = pendingPublishPins_; holder.r.remove(0);";
    const std::string shadowedTemplateTypeCall =
        "template <typename T> struct Wrapper { void remove(int) {} }; "
        "auto& shadowPins = pendingPublishPins_; "
        "{ Wrapper<int> shadowPins; shadowPins.remove(0); }";
    const std::string unrelatedHolderRegistryCall =
        "struct HolderItem { void remove(int) {} }; "
        "struct Holder { HolderItem* registry = nullptr; } holder; "
        "holder.registry->remove(0);";
    const std::string unrelatedHolderStaticRegistryCall =
        "struct HolderItem { void remove(int) {} }; "
        "struct Holder { static HolderItem* registry; }; "
        "void probe() { Holder::registry->remove(0); }";
    const std::string untrackedReceiverRegistryCall =
        "struct KnownRegistryField { PendingPublishPinRegistry* registry = nullptr; }; "
        "template <typename T> void probeUntracked(T* holder) { holder->registry->remove(0); }";
    const std::string unrelatedSameNameRegistryFieldCall =
        "struct UnrelatedItem { void remove(int) {} }; "
        "struct UnrelatedHolder { UnrelatedItem* registry = nullptr; } unrelatedHolder; "
        "void probeUnrelatedRegistry() { unrelatedHolder.registry->remove(0); }";
    const std::string unrelatedSameNameVariableCall =
        "struct UnrelatedRemover { void remove(int) {} }; "
        "void probeUnrelatedVariable() { UnrelatedRemover registry; registry.remove(0); }";
    check (! containsOldPinRemoveDeclaration ("void releaseByToken (PinToken token, ReleaseReason reason) noexcept;")
               && ! containsOldPinRemoveCall ("pendingPublishPins_.drainCompletedNonRt(isCompleted);")
               && ! containsOldPinRemoveCall ("pendingPublishPins_.releaseByToken(token, ReleaseReason::EnqueueFailure);")
               && ! containsOldPinRemoveCall ("c->registry->releaseByToken(c->token, ReleaseReason::EnqueueFailure);")
               && ! containsOldPinRemoveCall ("unrelated.remove(seqId);")
               && ! containsOldPinRemoveCall ("container.remove(item);")
               && ! containsOldPinRemoveCall ("cache->remove(entry);")
               && ! containsOldPinRemoveCall (shadowedUnrelatedCall)
               && ! containsOldPinRemoveCall (shadowedSimpleDeclarationCall)
               && ! containsOldPinRemoveCall (shadowedLambdaParameterCall)
               && ! containsOldPinRemoveCall (shadowedLambdaInitCaptureCall)
               && ! containsOldPinRemoveCall (memberNameCollisionCall)
               && ! containsOldPinRemoveCall (shadowedTemplateTypeCall)
               && ! containsOldPinRemoveCall (unrelatedHolderRegistryCall)
               && ! containsOldPinRemoveCall (unrelatedHolderStaticRegistryCall)
               && ! containsOldPinRemoveCall (untrackedReceiverRegistryCall)
               && ! containsOldPinRemoveCall (unrelatedSameNameRegistryFieldCall)
               && ! containsOldPinRemoveCall (unrelatedSameNameVariableCall),
           "T-01 detector does not flag tokenized, unrelated, or shadowed-inner remove APIs (negative mutation check)");

    const auto path1Body = extractFunctionBody (timer, "AudioEngine::tryPublishIdleWorldFireAndForget");
    const auto timerBody = extractFunctionBody (timer, "void AudioEngine::timerCallback()");
    check (hasTokenizedEnqueueFailureCleanup (path1Body)
               && hasTokenizedEnqueueFailureCleanup (timerBody),
           "T-01 both Timer idle-publish cleanup paths map PinToken cleanup to releaseByToken");
    check (! hasTokenizedEnqueueFailureCleanup (oldRegistryCall),
           "T-01 migration check rejects old sequence-based cleanup context (mutation check)");

    // T-02: token-only release path and no token-free cleanup path.
    const std::string timerStripped = stripCommentsAndStrings (timer);
    check (header.find ("releaseEntryByTokenLocked") != std::string::npos
               && header.find ("releaseByToken (const PinToken& token") != std::string::npos,
           "T-02 token helper and releaseByToken API exist");
    check (timerStripped.find ("releaseByToken") != std::string::npos
               && timerStripped.find ("ReleaseReason::EnqueueFailure") != std::string::npos,
           "T-02 Timer cleanup uses releaseByToken with EnqueueFailure reason");
    check (countOccurrences (timerStripped, "releaseByToken") == 2u,
           "T-02 Timer source has one releaseByToken cleanup site per path");

    // T-03: both path1 helper and path2 inline fade path use tryInsert + token cleanup.
    check (! path1Body.empty(), "T-03 path1 tryPublishIdleWorldFireAndForget body is found");
    check (! timerBody.empty(), "T-03 timerCallback body is found");
    check (path1Body.find ("tryInsert") != std::string::npos
               && path1Body.find ("releaseByToken") != std::string::npos,
           "T-03 path1 tryInsert/cleanup token path is present");
    check (timerBody.find ("tryInsert") != std::string::npos
               && timerBody.find ("releaseByToken") != std::string::npos,
           "T-03 path2 inline timerCallback tryInsert/cleanup token path is present");
    check (timerStripped.find ("tryInsert") != std::string::npos
               && countOccurrences (timerStripped, "tryInsert (seq, pin, pinToken)") == 2u,
           "T-03 both path1/path2 call tryInsert with token output");

    // ==================================================================
    // T-04 (PR-2): source contract checks 16 items (PR2_M §8.2 / PR2_N).
    // ==================================================================
    const std::string headerStripped = stripCommentsAndStrings (header);
    const std::string threadingStripped = stripCommentsAndStrings (threading);
    const std::string cmakeStripped = stripCommentsAndStrings (cmake);

    const auto noteBody =
        extractFunctionBody (timer, "AudioEngine::noteIdlePublishAttemptCompleted");
    const auto guardBody =
        extractFunctionBody (timer, "AudioEngine::drainCompletedPinsGuardedNonRt");
    const auto testTickBody =
        extractFunctionBody (timer, "void AudioEngine::driveDspCrossfadeTickForTestNonRt()");

    const auto classChunk = [&timerStripped] (const char* marker) -> std::string
    {
        const auto start = timerStripped.find (marker);
        if (start == std::string::npos)
            return {};
        const auto end = timerStripped.find ("};", start);
        if (end == std::string::npos)
            return {};
        return timerStripped.substr (start, end + 2 - start);
    };

    const auto matchesBrace = [&] (const std::string& text, std::size_t open,
                                   std::size_t& closeOut) -> bool
    {
        if (open >= text.size() || text[open] != '{')
            return false;
        int depth = 0;
        for (std::size_t i = open; i < text.size(); ++i)
        {
            if (text[i] == '{')
                ++depth;
            else if (text[i] == '}')
            {
                --depth;
                if (depth == 0)
                {
                    closeOut = i;
                    return true;
                }
            }
        }
        return false;
    };

    const auto isInsideTestHookIf = [&] (const std::string& source,
                                         std::size_t pos) -> bool
    {
        const std::size_t lineEnd = source.find ('\n', pos) == std::string::npos
            ? source.size()
            : source.find ('\n', pos);
        (void) lineEnd;
        std::vector<bool> stack;
        std::size_t lineStart = 0;
        while (lineStart < source.size() && lineStart <= pos)
        {
            const std::size_t nl = source.find ('\n', lineStart);
            const std::size_t lineStop = (nl == std::string::npos) ? source.size() : nl;
            std::string line = source.substr (lineStart, lineStop - lineStart);
            std::size_t p = 0;
            while (p < line.size() && (line[p] == ' ' || line[p] == '\t' || line[p] == '\r'))
                ++p;
            if (p < line.size() && line[p] == '#')
            {
                const bool isIf = line.compare (p, 3, "#if") == 0
                    && (p + 3 >= line.size() || ! std::isalpha (
                        static_cast<unsigned char> (line[p + 3])));
                if (isIf)
                {
                    stack.push_back (line.find ("CONVOPEQ_ENABLE_TEST_HOOKS") != std::string::npos);
                }
                else if (line.compare (p, 5, "#else") == 0)
                {
                    if (! stack.empty())
                        stack.back() = false;
                }
                else if (line.compare (p, 6, "#endif") == 0)
                {
                    if (! stack.empty())
                        stack.pop_back();
                }
            }
            if (pos >= lineStart && pos <= lineStop)
                break;
            lineStart = (nl == std::string::npos) ? source.size() : nl + 1;
        }
        for (const bool active : stack)
            if (active)
                return true;
        return false;
    };

    // T04-01: production tryReserve 一意性と G 複合文・shutdown 再確認順序。
    const std::size_t prodTryReserveCount =
        countOccurrences (timerStripped, "idlePublishAttempts_.tryReserve")
        + countOccurrences (headerStripped, "idlePublishAttempts_.tryReserve")
        + countOccurrences (threadingStripped, "idlePublishAttempts_.tryReserve");
    check (prodTryReserveCount == 1u,
           "T04-01 production idlePublishAttempts_.tryReserve call is unique");
    {
        const auto path1 = extractFunctionBody (timer, "AudioEngine::tryPublishIdleWorldFireAndForget");
        const auto lockPos = path1.find ("std::lock_guard<std::mutex> gate(idlePublishAttemptGateMutex_);");
        const auto tryPos = path1.find ("idlePublishAttempts_.tryReserve");
        const auto shutdownPos = lockPos == std::string::npos
            ? std::string::npos
            : path1.find ("isShutdownInProgress()", lockPos);
        const auto blockOpen = lockPos == std::string::npos ? std::string::npos
            : path1.rfind ('{', lockPos);
        std::size_t blockClose = std::string::npos;
        const bool blockClosed = blockOpen != std::string::npos
            && matchesBrace (path1, blockOpen, blockClose);
        check (lockPos != std::string::npos && tryPos != std::string::npos
                   && shutdownPos != std::string::npos
                   && blockOpen != std::string::npos && blockClosed
                   && blockOpen < lockPos && lockPos < shutdownPos
                   && shutdownPos < tryPos && tryPos < blockClose,
               "T04-01 tryReserve is inside Gate brace after shutdown recheck");
        check (timerStripped.find ("&idlePublishAttempts_") == std::string::npos,
               "T04-01 no pointer/alias escape of idlePublishAttempts_");
    }

    // T04-02: owner member non-conditional declaration in AudioEngine.h.
    const std::string ownerDecl = "std::atomic<std::thread::id> idlePublishDrainOwnerThread_";
    const auto ownerDeclPos = header.find (ownerDecl);
    check (ownerDeclPos != std::string::npos
               && header.find ("std::atomic<std::thread::id> idlePublishDrainOwnerThread_ { std::thread::id{} };") != std::string::npos,
           "T04-02 idlePublishDrainOwnerThread_ is a member with thread::id{} init");
    check (ownerDeclPos != std::string::npos && ! isInsideTestHookIf (header, ownerDeclPos),
           "T04-02 owner member is outside CONVOPEQ_ENABLE_TEST_HOOKS conditional");
    check (header.find ("tIdlePublishDrainOwner") == std::string::npos
               && header.find ("IdlePublishDrainReentryGuard") == std::string::npos
               && header.find ("IdlePublishDrainGateGuard") == std::string::npos
               && header.find ("IdlePublishDrainOwnerGuard") == std::string::npos
               && header.find ("IdlePublishDrainTestSeam") == std::string::npos,
           "T04-02 AudioEngine.h has no TLS/guard/seam member or type injection");

    // T04-03: atomic wrapper usage for owner member.
    check (timerStripped.find ("convo::consumeAtomic(idlePublishDrainOwnerThread_, std::memory_order_acquire)")
               != std::string::npos,
           "T04-03 owner is read via convo::consumeAtomic acquire");
    const std::vector<std::string> forbiddenOwnerOps = {
        "idlePublishDrainOwnerThread_.load", "idlePublishDrainOwnerThread_.store",
        "idlePublishDrainOwnerThread_.exchange", "idlePublishDrainOwnerThread_.compare_exchange",
        "idlePublishDrainOwnerThread_ =" };
    bool ownerDirectOp = false;
    for (const auto& op : forbiddenOwnerOps)
        if (timerStripped.find (op) != std::string::npos
            || headerStripped.find (op) != std::string::npos)
            ownerDirectOp = true;
    check (! ownerDirectOp, "T04-03 owner has no direct dot-call/assignment");
    {
        const auto ownerGuard = classChunk ("class IdlePublishDrainOwnerGuard");
        check (ownerGuard.find ("convo::publishAtomic(*owner_, tid_, std::memory_order_release)")
                   != std::string::npos
                   && ownerGuard.find ("convo::compareExchangeAtomic") != std::string::npos,
               "T04-03 owner guard uses publish/compareExchange wrappers");
    }

    // T04-04..T04-08: guard body / guard classes ordering and behavior.
    check (! guardBody.empty(), "T04-04 drainCompletedPinsGuardedNonRt body is found");
    {
        const auto consumePos = guardBody.find ("convo::consumeAtomic(idlePublishDrainOwnerThread_, std::memory_order_acquire)");
        const auto tidPos = consumePos == std::string::npos ? std::string::npos
            : guardBody.find ("std::this_thread::get_id()", consumePos);
        const auto earlyReturnPos = tidPos == std::string::npos ? std::string::npos
            : guardBody.find ("return 0;", tidPos);
        const auto gateDeclPos = guardBody.find ("IdlePublishDrainGateGuard gate(idlePublishAttemptGateMutex_)");
        check (consumePos != std::string::npos && tidPos != std::string::npos
                   && earlyReturnPos != std::string::npos && gateDeclPos != std::string::npos
                   && consumePos < tidPos && tidPos < earlyReturnPos
                   && earlyReturnPos < gateDeclPos,
               "T04-04 drain entry owner comparison returns 0 before Gate");
    }
    {
        const auto gateDeclPos = guardBody.find ("IdlePublishDrainGateGuard gate(idlePublishAttemptGateMutex_)");
        const auto ownsCheckPos = guardBody.find ("if (! gate.ownsLock())");
        const auto ownFailReturnPos = ownsCheckPos == std::string::npos ? std::string::npos
            : guardBody.find ("return 0;", ownsCheckPos);
        const auto gateClass = classChunk ("class IdlePublishDrainGateGuard");
        check (gateDeclPos != std::string::npos && ownsCheckPos != std::string::npos
                   && ownFailReturnPos != std::string::npos
                   && gateDeclPos < ownsCheckPos && ownsCheckPos < ownFailReturnPos,
               "T04-05 Gate uses try_lock guard and returns 0 on failure");
        check (gateClass.find ("std::unique_lock<std::mutex> lock_") != std::string::npos
                   && gateClass.find ("std::try_to_lock") != std::string::npos,
               "T04-05 Gate guard owns unique_lock with try_to_lock");
        check (guardBody.find ("std::lock_guard") == std::string::npos
                   && guardBody.find (".unlock()") == std::string::npos
                   && guardBody.find ("lock_.lock()") == std::string::npos,
               "T04-05 drain body has no blocking lock/manual unlock");
    }
    {
        const auto ownsCheckPos = guardBody.find ("if (! gate.ownsLock())");
        const auto ownerDeclPos = guardBody.find ("IdlePublishDrainOwnerGuard owner(");
        const auto ownerClass = classChunk ("class IdlePublishDrainOwnerGuard");
        const auto assertPos = ownerClass.find ("jassert(gate.ownsLock())");
        const auto publishPos = ownerClass.find ("convo::publishAtomic(*owner_, tid_, std::memory_order_release)");
        check (ownsCheckPos != std::string::npos && ownerDeclPos != std::string::npos
                   && ownsCheckPos < ownerDeclPos,
               "T04-06 owner guard declared after Gate ownership check");
        check (assertPos != std::string::npos && publishPos != std::string::npos
                   && assertPos < publishPos,
               "T04-06 owner guard asserts Gate ownership before release publish");
    }
    {
        const auto gateDeclPos = guardBody.find ("IdlePublishDrainGateGuard gate(");
        const auto ownerDeclPos = guardBody.find ("IdlePublishDrainOwnerGuard owner(");
        const auto ownerClass = classChunk ("class IdlePublishDrainOwnerGuard");
        check (gateDeclPos != std::string::npos && ownerDeclPos != std::string::npos
                   && gateDeclPos < ownerDeclPos,
               "T04-07 Gate guard declared before owner guard (reverse destruction)");
        check (ownerClass.find ("~IdlePublishDrainOwnerGuard") != std::string::npos
                   && ownerClass.find ("convo::compareExchangeAtomic") != std::string::npos
                   && ownerClass.find ("std::thread::id{}") != std::string::npos
                   && ownerClass.find ("jassertfalse") != std::string::npos
                   && ownerClass.find ("convo::publishAtomic(*owner_, std::thread::id{}, std::memory_order_release)")
                          != std::string::npos,
               "T04-07 owner guard clears with CAS and release fallback");
        check (guardBody.find (".unlock()") == std::string::npos
                   && guardBody.find ("publishAtomic(idlePublishDrainOwnerThread_") == std::string::npos,
               "T04-07 drain body has no manual unlock/owner clear before Gate");
    }
    {
        const auto ownerDeclPos = guardBody.find ("IdlePublishDrainOwnerGuard owner(");
        const auto reservedPos = guardBody.find ("idlePublishAttempts_.hasReservedEntry()");
        const auto drainPos = guardBody.find ("pendingPublishPins_.drainCompletedNonRt");
        check (ownerDeclPos != std::string::npos && reservedPos != std::string::npos
                   && drainPos != std::string::npos
                   && ownerDeclPos < reservedPos && reservedPos < drainPos,
               "T04-08 hasReservedEntry evaluated after owner guard and before Pin drain");
        const auto trueBranchReturnPos = reservedPos == std::string::npos ? std::string::npos
            : guardBody.find ("return 0;", reservedPos);
        check (trueBranchReturnPos != std::string::npos && trueBranchReturnPos < drainPos,
               "T04-08 Reserved true branch returns 0 without Pin drain");
        check (countOccurrences (guardBody, "pendingPublishPins_.drainCompletedNonRt") == 1u
                   && countOccurrences (timerStripped, "pendingPublishPins_.drainCompletedNonRt") == 1u,
               "T04-08 Pin drain direct call exists only once inside guard body");
        check (guardBody.find ("waitForPublishReceipt(seq, 0)") != std::string::npos
                   && guardBody.find ("noteIdlePublishAttemptCompleted(seq)") != std::string::npos,
               "T04-08 guard callback keeps receipt timeout 0 and completion notify");
    }

    // T04-09: timer/test tick delegate to guard.
    check (timerBody.find ("drainCompletedPinsGuardedNonRt()") != std::string::npos
               && timerBody.find ("pendingPublishPins_.drainCompletedNonRt") == std::string::npos,
           "T04-09 timerCallback calls guard and not direct Pin drain");
    check (testTickBody.find ("drainCompletedPinsGuardedNonRt()") != std::string::npos
               && testTickBody.find ("pendingPublishPins_.drainCompletedNonRt") == std::string::npos,
           "T04-09 test tick calls guard and not direct Pin drain");

    // T04-10: commitRuntimePublication non-reintroduction across 5 bodies + whole file.
    check (! path1Body.empty() && path1Body.find ("commitRuntimePublication") == std::string::npos
               && ! testTickBody.empty() && testTickBody.find ("commitRuntimePublication") == std::string::npos
               && ! timerBody.empty() && timerBody.find ("commitRuntimePublication") == std::string::npos
               && ! guardBody.empty() && guardBody.find ("commitRuntimePublication") == std::string::npos
               && ! noteBody.empty() && noteBody.find ("commitRuntimePublication") == std::string::npos
               && timerStripped.find ("commitRuntimePublication") == std::string::npos,
           "T04-10 commitRuntimePublication absent from 5 bodies and whole Timer.cpp");

    // T04-11: noteIdlePublishAttemptCompleted table-only.
    check (! noteBody.empty()
               && noteBody.find ("MessageManager::existsAndIsCurrentThread") == std::string::npos
               && noteBody.find ("dspCrossfadeIdlePublishBaseline_") == std::string::npos
               && noteBody.find ("idlePublishForDeferredAtWorldSequence_") == std::string::npos
               && noteBody.find ("idlePublishAttempts_.completeOnReceipt(seq)") != std::string::npos
               && noteBody.find ("idlePublishAttemptCompletedCount_") != std::string::npos,
           "T04-11 noteIdlePublishAttemptCompleted is table-only without MT assert/legacy scalar");

    // T04-12: waitForPublishReceipt(seq, 0) contract in guard callback.
    {
        const auto waitPos = guardBody.find ("const bool completed = waitForPublishReceipt(seq, 0);");
        const auto ifPos = waitPos == std::string::npos ? std::string::npos
            : guardBody.find ("if (completed)", waitPos);
        const auto notePos = ifPos == std::string::npos ? std::string::npos
            : guardBody.find ("noteIdlePublishAttemptCompleted(seq)", ifPos);
        check (waitPos != std::string::npos && ifPos != std::string::npos
                   && notePos != std::string::npos
                   && waitPos < ifPos && ifPos < notePos,
               "T04-12 guard callback uses waitForPublishReceipt(seq, 0) and notifies only when completed");
    }

    // T04-13: no thread_local in drain control; exactly 2 legacy NOLINT lines in Timer.cpp.
    check (countOccurrences (timer, "thread_local") == 2u
               && countOccurrences (timer, "NOLINT(thread-local)") == 2u
               && timer.find ("NOLINT(thread-local) RT-SAFE:") != std::string::npos
               && timer.find ("s_tickIndex") != std::string::npos
               && timer.find ("s_prevTickTs") != std::string::npos,
           "T04-13 only two legacy thread_local NOLINT lines remain in Timer.cpp");
    check (guardBody.find ("thread_local") == std::string::npos
               && timerStripped.find ("tIdlePublishDrainOwner") == std::string::npos
               && timerStripped.find ("IdlePublishDrainReentryGuard") == std::string::npos
               && headerStripped.find ("tIdlePublishDrainOwner") == std::string::npos
               && headerStripped.find ("IdlePublishDrainReentryGuard") == std::string::npos,
           "T04-13 no drain thread_local/TLS guard/TLS owner names remain");
    {
        const auto tickThreadLocals = countOccurrences (timer, "static thread_local");
        check (tickThreadLocals == 2u, "T04-13 Timer.cpp has exactly two static thread_local declarations");
    }

    // T04-14: new drain-gate seam is PRIVATE test-only and placed correctly.
    check (timerStripped.find ("#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS\n    convo::IdlePublishDrainTestSeam::invoke();\n#endif")
               != std::string::npos,
           "T04-14 drain seam invoke is inside CONVOPEQ_ENABLE_TEST_HOOKS #if");
    {
        const auto seamPos = guardBody.find ("IdlePublishDrainTestSeam::invoke()");
        const auto reservedPos = guardBody.find ("idlePublishAttempts_.hasReservedEntry()");
        const auto drainPos = guardBody.find ("pendingPublishPins_.drainCompletedNonRt");
        check (seamPos != std::string::npos && reservedPos != std::string::npos
                   && drainPos != std::string::npos
                   && reservedPos < seamPos && seamPos < drainPos,
               "T04-14 drain seam is after Reserved check and before Pin drain");
        const auto seamHeader = readSource ("src/tests/AudioEngineHarness/IdlePublishDrainTestSeam.h");
        check (! seamHeader.empty()
                   && seamHeader.find ("#if defined(CONVOPEQ_ENABLE_TEST_HOOKS)") != std::string::npos
                   && seamHeader.find ("CONVOPEQ_ENABLE_TEST_HOOKS") != std::string::npos,
               "T04-14 drain seam header exists under AudioEngineHarness and is test-hook gated");
        check (cmakeStripped.find ("$<$<BOOL:${CONVOPEQ_ENABLE_TEST_HOOKS}>:CONVOPEQ_ENABLE_TEST_HOOKS=1>")
                   != std::string::npos
                   && cmakeStripped.find ("target_compile_definitions(AudioEngineHarness PRIVATE")
                          != std::string::npos
                   && countOccurrences (cmakeStripped, "CONVOPEQ_ENABLE_TEST_HOOKS=1") == 1u,
               "T04-14 CMake keeps CONVOPEQ_ENABLE_TEST_HOOKS target-scoped to AudioEngineHarness only");
        check (header.find ("IdlePublishDrainTestSeam") == std::string::npos,
               "T04-14 AudioEngine.h does not contain drain seam member/type");
    }

    // T04-15: F-01-A 12 lines and Pin Registry API unchanged.
    {
        const auto selfSource = readSource ("src/tests/PendingPublishPinRegistryTests.cpp");
        std::vector<std::string> lines;
        std::size_t start = 0;
        while (start <= selfSource.size())
        {
            const auto nl = selfSource.find ('\n', start);
            lines.push_back (selfSource.substr (start, nl == std::string::npos
                                                          ? std::string::npos
                                                          : nl - start));
            if (nl == std::string::npos)
                break;
            start = nl + 1;
        }
        const auto lineAt = [&lines] (std::size_t oneBased) -> std::string
        {
            return oneBased >= 1 && oneBased <= lines.size()
                ? lines[oneBased - 1]
                : std::string {};
        };
        const bool f01aOk =
            lineAt (626).find ("go.load (std::memory_order_acquire)") != std::string::npos
            && lineAt (630).find ("released.fetch_add (1, std::memory_order_release)") != std::string::npos
            && lineAt (632).find ("stale.fetch_add (1, std::memory_order_release)") != std::string::npos
            && lineAt (637).find ("go.load (std::memory_order_acquire)") != std::string::npos
            && lineAt (642).find ("released.fetch_add (1, std::memory_order_release)") != std::string::npos
            && lineAt (644).find ("stale.fetch_add (1, std::memory_order_release)") != std::string::npos
            && lineAt (647).find ("go.store (true, std::memory_order_release)") != std::string::npos
            && lineAt (651).find ("released.load (std::memory_order_acquire) == 1") != std::string::npos
            && lineAt (653).find ("stale.load (std::memory_order_acquire) == 1") != std::string::npos
            && lineAt (753).find ("go.load (std::memory_order_acquire)") != std::string::npos
            && lineAt (760).find ("go.load (std::memory_order_acquire)") != std::string::npos
            && lineAt (765).find ("go.store (true, std::memory_order_release)") != std::string::npos;
        check (f01aOk, "T04-15 F-01-A 12 direct atomic dot-call lines are unchanged");
        check (headerStripped.find ("TryInsertOutcome tryInsert (convo::isr::PublicationSequenceId") != std::string::npos
                   && headerStripped.find ("releaseByToken (const PinToken& token") != std::string::npos
                   && headerStripped.find ("static_assert(sizeof(PinToken) == 24") != std::string::npos
                   && headerStripped.find ("PinOrigin") == std::string::npos
                   && timerStripped.find ("PinOrigin") == std::string::npos,
               "T04-15 Pin Registry 3-arg tryInsert/PinToken API unchanged and no PinOrigin");
    }

    // T04-16: test-access reservation helper holds G and contains the only test-side tryReserve.
    {
        const auto accessSource = readSource ("src/tests/AudioEngineHarness/DeferredPublicationTestAccess.h");
        const auto accessStripped = stripCommentsAndStrings (accessSource);
        const auto helperPos = accessStripped.find ("reserveIdlePublishAttemptForTest");
        const auto lockPos = helperPos == std::string::npos ? std::string::npos
            : accessStripped.find ("std::lock_guard<std::mutex> gate(e.idlePublishAttemptGateMutex_)", helperPos);
        const auto tryPos = helperPos == std::string::npos ? std::string::npos
            : accessStripped.find ("e.idlePublishAttempts_.tryReserve", helperPos);
        const auto blockOpen = lockPos == std::string::npos ? std::string::npos
            : accessStripped.rfind ('{', lockPos);
        std::size_t blockClose = std::string::npos;
        const bool blockClosed = blockOpen != std::string::npos
            && matchesBrace (accessStripped, blockOpen, blockClose);
        check (! accessStripped.empty() && helperPos != std::string::npos
                   && lockPos != std::string::npos && tryPos != std::string::npos
                   && blockClosed && blockOpen < lockPos && lockPos < tryPos
                   && tryPos < blockClose
                   && countOccurrences (accessStripped, "idlePublishAttempts_.tryReserve") == 1u,
               "T04-16 test-access reserve helper calls tryReserve inside G lock scope only once");
        for (const char* rel : { "src/tests/Issue328ReceiptOrderTests.cpp",
                                 "src/tests/AudioEngineHarness/Issue328ReceiptOrderTests.cpp",
                                 "src/tests/AudioEngineHarness/Phase5Gate3CrossfadeTests.cpp",
                                 "src/tests/AudioEngineHarness/IdlePublishAttemptHarnessTests.cpp",
                                 "src/tests/IdlePublishAttemptTests.cpp" })
        {
            const auto source = readSource (rel);
            if (source.empty())
                continue;
            const auto stripped = stripCommentsAndStrings (source);
            check (stripped.find ("idlePublishAttempts_.tryReserve") == std::string::npos,
                   "T04-16 test body has no direct engine table tryReserve");
        }
    }

    // T04 extraction self-tests (negative synthetic inputs; extractor must reject/limit).
    {
        const std::string nested =
            "void synth::f() { if (x) { y(); } auto l = [&] { return 1; }; }";
        const auto nestedBody = extractFunctionBody (nested, "void synth::f()");
        check (nestedBody.find ("auto l") != std::string::npos
                   && nestedBody.back() == '}', "T04-extract nested braces are matched");

        const std::string rawString =
            "void synth::f() { const char* s = R\"tag( } { )tag\"; int z = 1; }";
        const auto rawBody = extractFunctionBody (rawString, "void synth::f()");
        check (rawBody.find ("int z = 1;") != std::string::npos
                   && rawBody.back() == '}', "T04-extract raw string braces are masked");

        const std::string commented =
            "// void synth::f() { }\nconst char* s = \"void synth::f() { }\";\n"
            "void synth::f() { int z = 2; }";
        const auto commentedBody = extractFunctionBody (commented, "void synth::f()");
        check (commentedBody.find ("int z = 2;") != std::string::npos,
               "T04-extract comment/string signatures are ignored");

        const std::string digits =
            "void synth::f() { int n = 1'000'000; int m = 10'000; }";
        const auto digitsBody = extractFunctionBody (digits, "void synth::f()");
        check (digitsBody.find ("int m = 10'000;") != std::string::npos,
               "T04-extract digit separators do not open char literals");
        check (stripCommentsAndStrings ("1'000'000").find ("1'000'000") != std::string::npos,
               "T04-extract mask preserves digit separator pp-number");
        check (stripCommentsAndStrings ("R\"tag(abc)tag\"").find ("abc") == std::string::npos,
               "T04-extract mask blanks raw string content");

        check (extractFunctionBody ("void synth::f();", "void synth::f()").empty(),
               "T04-extract declaration-only is rejected");
        check (extractFunctionBody ("void synth::f() { }\nvoid synth::f() { }", "void synth::f()").empty(),
               "T04-extract duplicate definitions are rejected");
        check (extractFunctionBody ("void synth::f() { if (x) { }", "void synth::f()").empty(),
               "T04-extract unclosed braces are rejected");
        check (extractFunctionBody ("void g() { synth::f(); } auto* p = &synth::f;", "void synth::f()").empty(),
               "T04-extract call/pointer mention is rejected");
        check (extractFunctionBody ("void synth::f() { int a[] = {1, {2}}; }", "void synth::f()").find ("int a[]")
                   != std::string::npos,
               "T04-extract brace initializer is included in body");
    }

    // PR2-T50/T51/T53/T54: RT non-reach, bounded table, lock boundary, legacy symbols removed.
    {
        const auto audioBlock = stripCommentsAndStrings(
            readSource ("src/audioengine/AudioEngine.Processing.AudioBlock.cpp"));
        check (! audioBlock.empty()
                   && audioBlock.find ("idlePublishAttempts_") == std::string::npos
                   && audioBlock.find ("drainCompletedPinsGuardedNonRt") == std::string::npos
                   && audioBlock.find ("tryPublishIdleWorldFireAndForget") == std::string::npos
                   && audioBlock.find ("noteIdlePublishAttemptCompleted") == std::string::npos,
               "PR2-T50 AudioThread processing path has no idle attempt/table/drain references");
        const auto tablePos = headerStripped.find ("class IdlePublishAttemptTable");
        const auto tableEnd = headerStripped.find ("class IdlePublishReservationGuard", tablePos);
        const std::string tableSrc = (tablePos != std::string::npos && tableEnd != std::string::npos
                                          && tableEnd > tablePos)
            ? headerStripped.substr (tablePos, tableEnd - tablePos)
            : std::string {};
        check (! tableSrc.empty()
                   && tableSrc.find ("static constexpr std::size_t kCapacity = 8;") != std::string::npos
                   && tableSrc.find ("std::array<IdlePublishAttemptEntry, kCapacity> entries_")
                          != std::string::npos
                   && tableSrc.find ("std::vector") == std::string::npos
                   && tableSrc.find ("new ") == std::string::npos
                   && tableSrc.find ("malloc") == std::string::npos,
               "PR2-T51 IdlePublishAttemptTable uses fixed array and no allocation");
        check (! tableSrc.empty()
                   && tableSrc.find ("pendingPublishPins_") == std::string::npos
                   && tableSrc.find ("publishReceiptWaiter_") == std::string::npos
                   && tableSrc.find ("PublishProducerLease") == std::string::npos
                   && tableSrc.find ("Logger") == std::string::npos
                   && tableSrc.find (".waitFor(") == std::string::npos,
               "PR2-T53 table leaf methods do not call Pin/Receipt/Lease/logging/hooks");
        check (timerStripped.find ("dspCrossfadeIdlePublishBaseline_") == std::string::npos
                   && timerStripped.find ("idlePublishForDeferredAtWorldSequence_") == std::string::npos
                   && headerStripped.find ("dspCrossfadeIdlePublishBaseline_") == std::string::npos
                   && headerStripped.find ("idlePublishForDeferredAtWorldSequence_") == std::string::npos
                   && headerStripped.find ("DspCrossfadeIdlePublishBaseline") == std::string::npos,
               "PR2-T54 legacy idle publish baseline/sequence symbols removed from production source");
    }

    // T-05: shutdown entry closes admission, joined branch drains with same helper, false branch retains.
    const auto shutdownBody =
        extractFunctionBody (threading, "void AudioEngine::shutdownCoordinatorLoop()");
    check (! shutdownBody.empty(), "T-05 shutdownCoordinatorLoop body is found");
    check (checkShutdownCoordinatorLoopContract (shutdownBody),
           "T-05 shutdownCoordinatorLoop has close/join/drain/reset branch structure without false-positive drain");

    const std::string validShutdownSynthetic = R"({
        pendingPublishPins_.closeNewEntryAdmission();
        if (coordinatorLoop_) {
            const bool joined = coordinatorLoop_->stopLoop();
            if (joined)
                pendingPublishPins_.drainAllForShutdown();
            else
                juce::Logger::writeToLog("retained");
            coordinatorLoop_.reset();
            convo::publishAtomic(coordinatorLoopStopped, joined, std::memory_order_release);
        } else {
            pendingPublishPins_.drainAllForShutdown();
            convo::publishAtomic(coordinatorLoopStopped, true, std::memory_order_release);
        }
    })";
    check (checkShutdownCoordinatorLoopContract (validShutdownSynthetic),
           "T-05 valid synthetic shutdown body is accepted");

    const std::string validShutdownIfInitSynthetic = R"({
        pendingPublishPins_.closeNewEntryAdmission();
        if (coordinatorLoop_) {
            if (const bool joined = coordinatorLoop_->stopLoop()) {
                pendingPublishPins_.drainAllForShutdown();
                convo::publishAtomic(coordinatorLoopStopped, joined, std::memory_order_release);
            } else {
                juce::Logger::writeToLog("retained");
            }
            coordinatorLoop_.reset();
        } else {
            pendingPublishPins_.drainAllForShutdown();
            convo::publishAtomic(coordinatorLoopStopped, true, std::memory_order_release);
        }
    })";
    check (checkShutdownCoordinatorLoopContract (validShutdownIfInitSynthetic),
           "T-05 accepts join decision in if initializer form");

    const std::string drainCallText = "pendingPublishPins_.drainAllForShutdown();";
    const std::string closeCallText = "pendingPublishPins_.closeNewEntryAdmission();";
    const std::string resetCallText = "coordinatorLoop_.reset();";
    const std::string joinFailureLoggerText = "juce::Logger::writeToLog(\"retained\");";

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (
            mutated, closeCallText,
            "juce::Logger::writeToLog(\"before close\"); " + closeCallText);
        check (ready && checkShutdownCoordinatorLoopContract (mutated),
               "T-05 accepts preceding unconditional statement before top-level close");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (
            mutated, closeCallText,
            "if (someCondition) return; " + closeCallText);
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects conditional early return before admission close");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const auto innerElse = mutated.find ("else", mutated.find ("if (joined)"));
        const bool ready = innerElse != std::string::npos;
        if (ready)
            mutated.insert (innerElse + 4, " " + drainCallText);
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects drain placed in join-failure branch (mutation check)");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = eraseOnce (mutated, drainCallText);
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects missing join-success branch drain (mutation check)");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = eraseOnce (mutated, closeCallText);
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects missing admission close (mutation check)");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (mutated, joinFailureLoggerText, "{ " + drainCallText + " }");
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects braced drain in join-failure branch (mutation check)");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (
            mutated, joinFailureLoggerText,
            "{ juce::Logger::writeToLog(\"retained\"); "
            "pendingPublishPins_.releaseByToken(token, ReleaseReason::EnqueueFailure); }");
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects forbidden releaseByToken in join-failure branch");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const auto outerDrainAt = mutated.rfind (drainCallText);
        const bool ready = outerDrainAt != std::string::npos;
        if (ready)
            mutated.erase (outerDrainAt, drainCallText.size());
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects missing outer already-stopped drain (mutation check)");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = insertAfterOnce (mutated, resetCallText, " " + drainCallText);
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects drain placed after coordinatorLoop_.reset() (mutation check)");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = insertAfterOnce (
            mutated, resetCallText,
            " pendingPublishPins_.releaseByToken(token, ReleaseReason::EnqueueFailure);");
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects releaseByToken outside allowed drain branches (mutation check)");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = eraseOnce (mutated, resetCallText);
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects missing coordinatorLoop_.reset() (npos mutation check)");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const auto joinedIfAt = mutated.find ("if (joined)");
        const auto failureElseAt = (joinedIfAt == std::string::npos)
                                       ? std::string::npos
                                       : mutated.find ("else", joinedIfAt);
        const bool ready = failureElseAt != std::string::npos;
        if (ready)
            mutated.erase (failureElseAt, 4);
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects missing join-failure else branch (npos mutation check)");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready =
            replaceOnce (mutated,
                         "const bool joined = coordinatorLoop_->stopLoop();",
                         "const auto stopResult = coordinatorLoop_->stopLoop();")
            && replaceOnce (mutated, "if (joined)", "if (stopResult)")
            && replaceOnce (mutated, "coordinatorLoopStopped, joined", "coordinatorLoopStopped, stopResult");
        check (ready && checkShutdownCoordinatorLoopContract (mutated),
               "T-05 accepts renamed join variable and auto declaration (shape independence check)");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (
            mutated,
            "const bool joined = coordinatorLoop_->stopLoop();",
            "const bool joined = (coordinatorLoop_->stopLoop());");
        check (ready && checkShutdownCoordinatorLoopContract (mutated),
               "T-05 accepts parenthesized stopLoop RHS");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (
            mutated,
            "const bool joined = coordinatorLoop_->stopLoop();",
            "const bool joined{coordinatorLoop_->stopLoop()};");
        check (ready && checkShutdownCoordinatorLoopContract (mutated),
               "T-05 accepts brace-initialized stopLoop RHS");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const auto outerDrainAt = mutated.rfind (drainCallText);
        const bool ready = outerDrainAt != std::string::npos;
        if (ready)
        {
            mutated.replace (outerDrainAt, drainCallText.size(),
                             "if (alreadyStopped) " + drainCallText);
        }
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects conditional drain in outer else branch");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const auto outerDrainAt = mutated.rfind (drainCallText);
        const bool ready = outerDrainAt != std::string::npos;
        if (ready)
        {
            mutated.replace (outerDrainAt, drainCallText.size(),
                             "if (alreadyStopped) { for (int i = 0; i < 2; ++i) "
                             + drainCallText + " }");
        }
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects nested conditional drain in outer else branch");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const auto outerDrainAt = mutated.rfind (drainCallText);
        const bool ready = outerDrainAt != std::string::npos;
        if (ready)
        {
            mutated.replace (outerDrainAt, drainCallText.size(),
                             "juce::Logger::writeToLog(\"already stopped\"); " + drainCallText);
        }
        check (ready && checkShutdownCoordinatorLoopContract (mutated),
               "T-05 accepts direct unconditional drain in outer else branch");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (
            mutated,
            "if (joined)\n                pendingPublishPins_.drainAllForShutdown();",
            "if (joined) { if (someCondition) pendingPublishPins_.drainAllForShutdown(); }");
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects conditional drain in join-success branch");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (
            mutated,
            "if (joined)\n                pendingPublishPins_.drainAllForShutdown();",
            "if (joined) { if (outerCondition) { for (int i = 0; i < 1; ++i) "
            "{ pendingPublishPins_.drainAllForShutdown(); } } }");
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects nested conditional drain in join-success branch");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready =
            replaceOnce (mutated, "if (coordinatorLoop_)", "if (coordinatorLoop_ != nullptr)");
        check (ready && checkShutdownCoordinatorLoopContract (mutated),
               "T-05 accepts coordinatorLoop_ != nullptr presence check");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (
            mutated, "if (coordinatorLoop_)", "if (coordinatorLoop_.get() != nullptr)");
        check (ready && checkShutdownCoordinatorLoopContract (mutated),
               "T-05 accepts coordinatorLoop_.get() != nullptr presence check");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (
            mutated, closeCallText, "if (true) { " + closeCallText + " }");
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects admission close inside if (true) block");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (
            mutated, closeCallText, "{ " + closeCallText + " }");
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects admission close inside nested block");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (
            mutated, closeCallText, "if (someCondition) " + closeCallText);
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects admission close in unbraced conditional branch");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (
            mutated, closeCallText,
            "for (int i = 0; i < 1; ++i) { " + closeCallText + " }");
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects admission close inside loop");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool ready = replaceOnce (
            mutated, closeCallText,
            "auto closeProbe = [&]() noexcept { " + closeCallText + " }; (void) closeProbe;");
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects admission close inside lambda");
    }

    {
        std::string mutated = validShutdownSynthetic;
        const bool removed = eraseOnce (mutated, resetCallText);
        const bool ready = removed
            && insertAfterOnce (mutated,
                                "const bool joined = coordinatorLoop_->stopLoop();",
                                " " + resetCallText);
        check (ready && ! checkShutdownCoordinatorLoopContract (mutated),
               "T-05 rejects CoordinatorLoop reset before join branch/drain");
    }

    // T-06: member order remains PIN-4.
    const auto runtimeAtHeader = header.find ("convo::isr::DSPHandleRuntime dspHandleRuntime_;");
    const auto registryAtHeader = header.find ("PendingPublishPinRegistry pendingPublishPins_;");
    check (runtimeAtHeader != std::string::npos && registryAtHeader != std::string::npos
               && runtimeAtHeader < registryAtHeader,
           "T-06 pendingPublishPins_ remains declared after dspHandleRuntime_");
    check (header.find ("struct PinToken") != std::string::npos
               && header.find ("sizeof(PinToken) == 24") != std::string::npos
               && header.find ("std::is_trivially_copyable_v<PinToken>") != std::string::npos,
           "T-06 PinToken type constraints are compiled into AudioEngine.h");

    // T-07: static source-pattern checks only (not a full semantic proof).
    // Verify enum-based lifecycle, final drain/proof API and production non-connection.
    const auto tryInsertBody = extractFunctionBody (header, "TryInsertOutcome tryInsert");
    const auto releaseBody = extractFunctionBody (header, "ReleaseByTokenOutcome releaseByToken");
    check (! tryInsertBody.empty() && ! releaseBody.empty(),
           "T-07 tryInsert/releaseByToken bodies are found");
    check (tryInsertBody.find ("lifecycleState_") != std::string::npos
               && tryInsertBody.find ("LifecycleState::AdmissionOpen") != std::string::npos
               && tryInsertBody.find ("admissionClosed_") == std::string::npos
               && tryInsertBody.find ("shutdownDrained_") == std::string::npos,
           "T-07 tryInsert uses LifecycleState enum and legacy lifecycle bools are absent");
    check (releaseBody.find ("releaseEntryByTokenLocked") != std::string::npos,
           "T-07 releaseByToken delegates to the locked single helper");
    check (header.find ("enum class LifecycleState") != std::string::npos
               && header.find ("enum class MarkJoinFailureOutcome") != std::string::npos
               && header.find ("enum class FinalDrainOutcome") != std::string::npos
               && header.find ("class JoinProofToken") != std::string::npos
               && header.find ("MarkJoinFailureOutcome markJoinFailurePinsRetained() noexcept")
                      != std::string::npos
               && header.find ("FinalDrainOutcome finalDrainForShutdown (const JoinProofToken& joinProof)")
                      != std::string::npos
               && header.find ("JoinProofToken() noexcept = default;") != std::string::npos
               && header.find ("ReleaseByTokenOutcome::RetentionPending") != std::string::npos,
           "T-07 Registry has enum lifecycle, JoinProofToken final drain and RetentionPending contract");
    check (header.find ("admissionClosed_") == std::string::npos
               && header.find ("shutdownDrained_") == std::string::npos
               && header.find ("joinFailurePinsRetained_") == std::string::npos
               && header.find ("bool shutdownDrained,") == std::string::npos
               && header.find ("bool admissionClosed,") == std::string::npos
               && header.find ("bool joinFailurePinsRetained) noexcept") == std::string::npos,
           "T-07 legacy lifecycle bool fields and old multi-bool constructor parameters are absent");
    check (threading.find ("joinFailurePinsRetained") == std::string::npos
               && timer.find ("joinFailurePinsRetained") == std::string::npos
               && threading.find ("markJoinFailurePinsRetained") == std::string::npos
               && timer.find ("markJoinFailurePinsRetained") == std::string::npos
               && threading.find ("finalDrainForShutdown") == std::string::npos
               && timer.find ("finalDrainForShutdown") == std::string::npos
               && threading.find ("JoinProofToken") == std::string::npos
               && timer.find ("JoinProofToken") == std::string::npos,
           "T-07 PR-1 production callers do not connect PR-4a Registry lifecycle/final drain");
    const auto joinProofTokenAt = header.find ("class JoinProofToken");
    const auto joinProofTokenEnd = header.find ("static constexpr std::size_t kCapacity", joinProofTokenAt);
    const auto joinProofTokenText = (joinProofTokenAt != std::string::npos
                                     && joinProofTokenEnd != std::string::npos
                                     && joinProofTokenEnd > joinProofTokenAt)
                                        ? header.substr (joinProofTokenAt, joinProofTokenEnd - joinProofTokenAt)
                                        : std::string {};
    check (! joinProofTokenText.empty()
               && joinProofTokenText.find ("friend class AudioEngine") == std::string::npos
               && joinProofTokenText.find ("friend class PendingPublishPinRegistry") == std::string::npos
               && joinProofTokenText.find ("friend struct JoinProofIssuer") != std::string::npos,
           "T-07 JoinProofToken is mintable only through the guarded JoinProofIssuer");
    const std::string testAccessGuard =
        "#if defined(CONVOPEQ_PENDING_PUBLISH_PIN_REGISTRY_TEST_ACCESS) && CONVOPEQ_PENDING_PUBLISH_PIN_REGISTRY_TEST_ACCESS";
    const auto insideTestAccessGuard = [&] (const char* needle) -> bool
    {
        const auto at = header.find (needle);
        if (at == std::string::npos)
            return false;

        const auto guardAt = header.rfind (testAccessGuard, at);
        if (guardAt == std::string::npos)
            return false;

        const auto guardEnd = header.find ("#endif", guardAt);
        return guardEnd != std::string::npos && guardAt < at && at < guardEnd;
    };
    check (insideTestAccessGuard ("friend struct PendingPublishPinRegistryTestAccess;")
               && insideTestAccessGuard ("struct PinRegistryIdentity")
               && insideTestAccessGuard ("PendingPublishPinRegistry (PinRegistryIdentity identity")
               && insideTestAccessGuard ("LifecycleState lifecycleState")
               && insideTestAccessGuard ("struct JoinProofIssuer\n        {")
               && insideTestAccessGuard ("issueWrongIssuer")
               && insideTestAccessGuard ("setEntryTokenForTest")
               && insideTestAccessGuard ("finalDrainWithPreReleaseFailureForTest"),
           "T-07 test-init/proof/fault seams are guarded by the dedicated test-access macro");

    const auto pinRegistryTargetAt = cmake.find ("add_executable(PendingPublishPinRegistryTests");
    const auto pinRegistryTargetEnd = (pinRegistryTargetAt == std::string::npos)
                                          ? std::string::npos
                                          : cmake.find ("add_test(NAME PendingPublishPinRegistryTests",
                                                        pinRegistryTargetAt);
    const bool pinRegistryTargetValid =
        pinRegistryTargetAt != std::string::npos && pinRegistryTargetEnd != std::string::npos;
    const auto pinRegistryTargetText =
        pinRegistryTargetValid
            ? cmake.substr (pinRegistryTargetAt, pinRegistryTargetEnd - pinRegistryTargetAt)
            : std::string {};
    check (pinRegistryTargetValid
               && pinRegistryTargetText.find (
                      "target_compile_definitions(PendingPublishPinRegistryTests PRIVATE")
                      != std::string::npos
               && pinRegistryTargetText.find (
                      "CONVOPEQ_PENDING_PUBLISH_PIN_REGISTRY_TEST_ACCESS=1")
                      != std::string::npos,
           "T-07 PendingPublishPinRegistryTests target defines dedicated test-access macro PRIVATE");

    check (header.find ("<windows.h>") == std::string::npos
               && header.find ("thread_local") == std::string::npos,
           "T-07 header avoids windows.h and thread_local");
}

} // namespace

AudioEngine::PendingPublishPinRegistry::JoinProofToken
PendingPublishPinRegistryTestAccess::issueJoinProof (
    const PendingPublishPinRegistryTestAccess::Registry& registry,
    std::uint64_t shutdownAttemptIdValue) noexcept
{
    return PendingPublishPinRegistryTestAccess::Registry::JoinProofIssuer::issue (
        registry, shutdownAttemptIdValue);
}

AudioEngine::PendingPublishPinRegistry::JoinProofToken
PendingPublishPinRegistryTestAccess::issueCurrentJoinProof (
    const PendingPublishPinRegistryTestAccess::Registry& registry) noexcept
{
    return issueJoinProof (registry, registry.shutdownAttemptId_);
}

AudioEngine::PendingPublishPinRegistry::JoinProofToken
PendingPublishPinRegistryTestAccess::issueWrongIssuerJoinProof (
    const PendingPublishPinRegistryTestAccess::Registry& registry,
    std::uint64_t shutdownAttemptIdValue) noexcept
{
    return PendingPublishPinRegistryTestAccess::Registry::JoinProofIssuer::issueWrongIssuer (
        registry, shutdownAttemptIdValue);
}

PendingPublishPinRegistryTestAccess::State PendingPublishPinRegistryTestAccess::lifecycleState (
    const PendingPublishPinRegistryTestAccess::Registry& registry) noexcept
{
    return registry.lifecycleState();
}

std::uint64_t PendingPublishPinRegistryTestAccess::shutdownAttemptId (
    const PendingPublishPinRegistryTestAccess::Registry& registry) noexcept
{
    return registry.shutdownAttemptId_;
}

bool PendingPublishPinRegistryTestAccess::setEntryToken (
    PendingPublishPinRegistryTestAccess::Registry& registry,
    std::size_t index,
    const PendingPublishPinRegistryTestAccess::Registry::PinToken& token) noexcept
{
    return registry.setEntryTokenForTest (index, token);
}

AudioEngine::PendingPublishPinRegistry::FinalDrainOutcome
PendingPublishPinRegistryTestAccess::finalDrainWithPreReleaseFailure (
    PendingPublishPinRegistryTestAccess::Registry& registry,
    const PendingPublishPinRegistryTestAccess::JoinProof& proof) noexcept
{
    return registry.finalDrainWithPreReleaseFailureForTest (proof);
}

int main()
{
    std::printf ("== PendingPublishPinRegistryTests (PR-1 R5R2_43) ==\n");

    checkTokenIssueSuccess();                     // R-01
    checkInsertFailurePostconditions();           // R-02
    checkCapacityFailurePreservesOwnership();     // R-02 capacity
    checkZeroTokenRelease();                      // R-03
    checkStaleTokenRelease();                     // R-04
    checkInvalidCrossRegistryUnissued();          // R-05
    checkGenerationExhaustion();                  // R-06
    checkDoubleRelease();                         // R-07
    checkEntrySlotReuse();                        // R-08
    checkAdmissionClosedRejectsInsert();          // R-09
    checkShutdownDrainedUpdate();                 // R-10
    checkEpochUnavailable();                      // R-11
    checkRejectionPrecedence();                   // R-12 reject-order precedence

    checkReceiptCleanupCompetition();             // C-01..C-05
    checkAdmissionClosedExistingReceipt();        // S-01
    checkShutdownReceiptCompetition();            // S-02
    checkShutdownDrainIdempotence();              // S-03
    checkIncompleteDrainRetention();              // S-04
    checkJoinFailurePinsRetainedRegistry();       // S-05 Registry-only (PR-4b E2E pending)
    checkJoinFailurePinsRetainedFromAdmissionClosed(); // S-05b AdmissionClosed start
    checkLifecycleStateTransitions();             // PR-4a L-01..L-09
    checkFinalDrainAndProofContract();            // PR-4a F-01..F-04
    checkJoinProofRejections();                   // PR-4a F-10..F-16
    checkFinalDrainPrevalidationAndFaultInjection(); // PR-4a F-20..F-24
    checkRetentionReleaseCompetition();           // PR-4a F-30..F-31
    checkSourceContracts();                       // T-01..T-07

    if (g_failures != 0)
    {
        std::printf ("FAILED: %d check(s)\n", g_failures);
        return 1;
    }

    std::printf ("All PendingPublishPinRegistry checks passed.\n");
    return 0;
}
