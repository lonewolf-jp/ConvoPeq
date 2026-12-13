#include <stdexcept>
#include <vector>
#include <cstring>
#include <limits>
#include <cstdio>
#include <memory>
#include <type_traits>
#include <thread>              // ★ G-4.4-P2 (D137): real-thread wake protocol tests
#include <mutex>               // ★ G-4.4-P2
#include <condition_variable>  // ★ G-4.4-P2
#include <chrono>              // ★ D152-R1 NT-5: bounded 2-thread race window
#include <atomic>              // ★ D152-R1 NT-5: stop flag
#include <algorithm>           // ★ 段階10 計1: 標本の最大値・中央値・95 パーセンタイル

#include "audioengine/ISRClosure.h"
#include "audioengine/ISRPayloadTier.h"
#include "audioengine/ISRRuntimePublicationCoordinator.h"
#include "audioengine/ISRRuntimeWorldAuthority.h"  // ★ A-1: Authority Adapter
#include "AudioEngine.h"
#include "ISRRuntimeSemanticSchema.h"
#include "DeferredDeletionQueue.h"                 // ★ C3-D: head identity の取得契約テスト

using convo::isr::PublicationSemantic;  // FUTURE-4: world publication fields

namespace {

[[nodiscard]] bool testInvalidClosureRejected()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    convo::isr::PayloadClosureDescriptor invalid {};
    invalid.closureId = 0; // invalid by contract

    convo::isr::TieredPayloadDescriptor descriptor {};
    descriptor.tier = convo::isr::PayloadTier::InlineImmutable;
    descriptor.requiresRT = false;
    descriptor.hasExternalResource = false;
    descriptor.pinnedLifetime = true;

    if (coordinator.precheckPublish(invalid, descriptor))
        return false;

    if (std::strcmp(coordinator.lastRejectReason(), "invalid closure graph") != 0)
        return false;

    return true;
}

[[nodiscard]] bool testInvalidTierRejected()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    convo::isr::PayloadClosureDescriptor closure {};
    closure.closureId = 1;
    closure.nodes.push_back(convo::isr::ClosureNodeRef {
        1u,
        static_cast<std::uint32_t>(convo::isr::PayloadTier::InlineImmutable),
        1u,
        1u,
        1u,
        1u,
        1u,
        1u,
        1u
    });

    convo::isr::TieredPayloadDescriptor descriptor {};
    descriptor.tier = convo::isr::PayloadTier::Forbidden; // invalid by publish policy
    descriptor.requiresRT = false;
    descriptor.hasExternalResource = false;
    descriptor.pinnedLifetime = true;

    if (coordinator.precheckPublish(closure, descriptor))
        return false;

    if (std::strcmp(coordinator.lastRejectReason(), "invalid payload tier") != 0)
        return false;

    return true;
}

[[nodiscard]] bool testCoordinatorCommitAndMonotonicityContract()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    auto world1 = RuntimeState::createForTest();
    auto world2 = RuntimeState::createForTest();

    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world1.get(),
                       1,
                       1,
                       1,
                       1,
                       nullptr);   // ★ CW-3b: 初回 commit → prevWorld = nullptr

    if (world1->publication.sequenceId != 1)   // ★ CW-3b: bake 検証（current は非追跡）
        return false;
    if (world1->publication.mappedRuntimeGeneration != 1)
        return false;
    if (coordinator.getState() != convo::isr::RuntimeIntentCoordinator::CoordinatorState::Ready)
        return false;

    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world2.get(),
                       2,
                       2,
                       2,
                       2,
                       world1.get());   // ★ CW-3b: 直前の committed world を baseline に
    if (world2->publication.sequenceId != 2)
        return false;
    if (world2->publication.mappedRuntimeGeneration != 2)
        return false;

    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world1.get(),
                       1,
                       1,
                       1,
                       1,
                       world2.get());   // ★ CW-3b: 同一 seq(1) < baseline(2) → Faulted

    // ★ CW-3b: current は非追跡のため reject 後の current 保持チェックは廃止（Faulted のみ検証）
    return coordinator.getState() == convo::isr::RuntimeIntentCoordinator::CoordinatorState::Faulted;
}

[[nodiscard]] bool testCoordinatorRejectEpochRollbackContract()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    auto world1 = RuntimeState::createForTest();
    auto world2 = RuntimeState::createForTest();

    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world1.get(),
                       1,
                       1,
                       5,
                       10,
                       nullptr);   // ★ CW-3b: 初回 commit

    if (world1->publication.sequenceId != 1)   // ★ CW-3b: bake 検証
        return false;

    // sequence は増加しても epoch rollback は fail-closed
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world2.get(),
                       2,
                       2,
                       4,
                       11,
                       world1.get());   // ★ CW-3b: baseline = world1（epoch 4 < 5 → Faulted）

    // ★ CW-3b: current 非追跡のため reject 後の current 保持チェックは廃止
    return coordinator.getState() == convo::isr::RuntimeIntentCoordinator::CoordinatorState::Faulted;
}

[[nodiscard]] bool testCoordinatorRejectMappedGenerationRollbackOnEpochAdvance()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    auto world1 = RuntimeState::createForTest();
    auto world2 = RuntimeState::createForTest();

    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world1.get(),
                       1,
                       10,
                       10,
                       100,
                       nullptr);   // ★ CW-3b: 初回 commit

    if (world1->publication.sequenceId != 10)   // ★ CW-3b: bake 検証
        return false;

    // epoch advance 時の mapped generation rollback は fail-closed
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world2.get(),
                       2,
                       11,
                       11,
                       99,
                       world1.get());   // ★ CW-3b: baseline = world1（gen 99 < 100 → Faulted）

    // ★ CW-3b: current 非追跡のため reject 後の current 保持チェックは廃止
    return coordinator.getState() == convo::isr::RuntimeIntentCoordinator::CoordinatorState::Faulted;
}

[[nodiscard]] bool testCoordinatorRejectEpochReuseContract()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    auto world1 = RuntimeState::createForTest();
    auto world2 = RuntimeState::createForTest();

    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world1.get(),
                       1,
                       100,
                       100,
                       1000,
                       nullptr);   // ★ CW-3b: 初回 commit

    if (world1->publication.sequenceId != 100)   // ★ CW-3b: bake 検証
        return false;

    // sequence が進んでも epoch reuse は strict monotonic 契約違反
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world2.get(),
                       2,
                       101,
                       100,
                       1001,
                       world1.get());   // ★ CW-3b: baseline = world1（epoch 100 不変 → Faulted）

    // ★ CW-3b: current 非追跡のため reject 後の current 保持チェックは廃止
    return coordinator.getState() == convo::isr::RuntimeIntentCoordinator::CoordinatorState::Faulted;
}

[[nodiscard]] bool testCoordinatorRejectMappedGenerationReuseContract()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    auto world1 = RuntimeState::createForTest();
    auto world2 = RuntimeState::createForTest();

    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world1.get(),
                       1,
                       200,
                       200,
                       5000,
                       nullptr);   // ★ CW-3b: 初回 commit

    if (world1->publication.sequenceId != 200)   // ★ CW-3b: bake 検証
        return false;

    // epoch が進んでも mapped generation reuse は strict monotonic 契約違反
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world2.get(),
                       2,
                       201,
                       201,
                       5000,
                       world1.get());   // ★ CW-3b: baseline = world1（gen 5000 不変 → Faulted）

    // ★ CW-3b: current 非追跡のため reject 後の current 保持チェックは廃止
    return coordinator.getState() == convo::isr::RuntimeIntentCoordinator::CoordinatorState::Faulted;
}

[[nodiscard]] bool testCoordinatorRejectWraparoundContract()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    auto world1 = RuntimeState::createForTest();
    auto world2 = RuntimeState::createForTest();
    auto world3 = RuntimeState::createForTest();

    constexpr std::uint64_t maxValue = std::numeric_limits<std::uint64_t>::max();

    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world1.get(),
                       maxValue - 1,
                       maxValue - 1,
                       maxValue - 1,
                       maxValue - 1,
                       nullptr);   // ★ CW-3b: 初回 commit

    if (world1->publication.sequenceId != maxValue - 1)   // ★ CW-3b: bake 検証
        return false;

    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world2.get(),
                       maxValue,
                       maxValue,
                       maxValue,
                       maxValue,
                       world1.get());   // ★ CW-3b: baseline = world1

    if (world2->publication.sequenceId != maxValue)
        return false;

    // wraparound（max -> 0）は strict monotonic 契約違反
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world3.get(),
                       0,
                       0,
                       0,
                       0,
                       world2.get());   // ★ CW-3b: baseline = world2（0 < max → Faulted）

    // ★ CW-3b: current 非追跡のため reject 後の current 保持チェックは廃止
    return coordinator.getState() == convo::isr::RuntimeIntentCoordinator::CoordinatorState::Faulted;
}

[[nodiscard]] bool testCoordinatorDrainAndShutdownContract()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;
    auto world = RuntimeState::createForTest();   // ★ D142: commit payload 契約 = 実 RuntimeState（旧 &int は commit の bake で stack BOF → D141）
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world.get(),
                       1,
                       1,
                       1,
                       1,
                       nullptr);   // ★ CW-3b: 初回 commit → prevWorld = nullptr

    coordinator.setRetireAcceptedCount(0);
    coordinator.setPublicationBacklogCount(0);
    coordinator.setPendingIntentCount(0);
    // ★ D101-32-D: setFallbackBacklogCount / setReclaimInFlightCount /
    //   setDeferredRetireResidencyCount は削除済み（vestigial setter）。
    //   fresh instance の初期値 0 が初期状態を保証する。fallback/deferred/reclaim の
    //   実測は Layer 1 + onReclaimBegin/End（semantic event）が authority。
    coordinator.setSwapPending(false);

    if (!coordinator.isFullyDrained())
        return false;

    coordinator.requestShutdown();
    coordinator.markShutdownComplete();

    if (coordinator.getState() != convo::isr::RuntimeIntentCoordinator::CoordinatorState::Bootstrapping)
        return false;

    return true;
}

[[nodiscard]] bool testShutdownCompleteFailsWhenNotDrained()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;
    auto world = RuntimeState::createForTest();   // ★ D142: commit payload 契約 = 実 RuntimeState（旧 &int は commit の bake で stack BOF → D141）

    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world.get(),
                       1,
                       1,
                       1,
                       1,
                       nullptr);   // ★ CW-3b: 初回 commit → prevWorld = nullptr

    // ★ C9-A (2026-11-13): retireBacklog は drain 述語から外れたため、drain 違反は
    //   残る 13 条件の 1 つ（pendingIntentCount_）で駆動する。
    coordinator.setRetireAcceptedCount(0);
    coordinator.setPublicationBacklogCount(0);
    coordinator.setPendingIntentCount(1); // drained 条件を破る
    // ★ D101-32-D: fallback/reclaim/deferred の setter は削除済み（vestigial）。
    //   fresh instance 初期値 0。drain 違反は setPendingIntentCount(1) で駆動。
    coordinator.setSwapPending(false);

    if (coordinator.isFullyDrained())
        return false;

    coordinator.requestShutdown();
    coordinator.markShutdownComplete();

    return coordinator.getState() == convo::isr::RuntimeIntentCoordinator::CoordinatorState::Faulted;
}

[[nodiscard]] bool testPressureStateNormalizationContract()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;
    auto world = RuntimeState::createForTest();   // ★ D142: commit payload 契約 = 実 RuntimeState（旧 &int は commit の bake で stack BOF → D141）

    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world.get(),
                       1,
                       1,
                       1,
                       1,
                       nullptr);   // ★ CW-3b: 初回 commit → prevWorld = nullptr

    // slope > threshold で Pressure へ遷移
    coordinator.setRetireAcceptedCount(9);
    if (coordinator.getState() != convo::isr::RuntimeIntentCoordinator::CoordinatorState::Pressure)
        return false;

    // swapPending 中は normalization しない
    coordinator.setSwapPending(true);
    coordinator.setRetireAcceptedCount(0);
    if (coordinator.getState() != convo::isr::RuntimeIntentCoordinator::CoordinatorState::Pressure)
        return false;

    // swapPending 解除後、3 window で Ready へ復帰
    coordinator.setSwapPending(false);
    coordinator.setRetireAcceptedCount(0);
    if (coordinator.getState() != convo::isr::RuntimeIntentCoordinator::CoordinatorState::Pressure)
        return false;
    coordinator.setRetireAcceptedCount(0);
    if (coordinator.getState() != convo::isr::RuntimeIntentCoordinator::CoordinatorState::Pressure)
        return false;
    coordinator.setRetireAcceptedCount(0);

    return coordinator.getState() == convo::isr::RuntimeIntentCoordinator::CoordinatorState::Ready;
}

[[nodiscard]] bool testShutdownCompleteFailsWhenSwapPending()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;
    auto world = RuntimeState::createForTest();   // ★ D142: commit payload 契約 = 実 RuntimeState（旧 &int は commit の bake で stack BOF → D141）

    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world.get(),
                       1,
                       1,
                       1,
                       1,
                       nullptr);   // ★ CW-3b: 初回 commit → prevWorld = nullptr

    coordinator.setRetireAcceptedCount(0);
    coordinator.setPublicationBacklogCount(0);
    coordinator.setPendingIntentCount(0);
    // ★ D101-32-D: fallback/reclaim/deferred の setter は削除済み（vestigial）。
    //   fresh instance 初期値 0。drain 違反は setSwapPending(true) で駆動。
    coordinator.setSwapPending(true); // drained 条件を破る

    if (coordinator.isFullyDrained())
        return false;

    coordinator.requestShutdown();
    coordinator.markShutdownComplete();

    return coordinator.getState() == convo::isr::RuntimeIntentCoordinator::CoordinatorState::Faulted;
}

// --- P4: Generation / ActivationEpoch 契約 ---
// generation 増加時は activationEpoch も必ず増加する (+1 以上)。
// 同一 generation での activationEpoch 単独変更は禁止。
[[nodiscard]] bool testP4SameGenerationEpochChangeRejected()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    auto world1 = RuntimeState::createForTest();
    auto world2 = RuntimeState::createForTest();

    // 初回 commit: gen=100, epoch=100
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world1.get(),
                       1,
                       100,
                       100,
                       100,
                       nullptr);   // ★ CW-3b: 初回 commit

    if (coordinator.getState() != convo::isr::RuntimeIntentCoordinator::CoordinatorState::Ready)
        return false;

    // 同一 generation (100) で epoch のみ変更 (101) → 禁止 (generation 不変で epoch 変更)
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world2.get(),
                       2,
                       100,
                       101,
                       100,
                       world1.get());   // ★ CW-3b: baseline = world1（seq 100 不変 → Faulted）

    // ★ CW-3b: current 非追跡のため reject 後の current 保持チェックは廃止（Faulted のみ検証）
    return coordinator.getState() == convo::isr::RuntimeIntentCoordinator::CoordinatorState::Faulted;
}

// ★ dash2 §1.7 (Phase G CW-3 調査, 2026-08-15): publish フローの二重 commit 検証。
//   ［CW-3a で onRuntimePublishedNonRt の冗長 commit #2 を除去済み］
//   ［CW-3b: monotonicity baseline は明示的な prevWorld。同一 world を baseline に渡すと
//     strict monotonic（seq/epoch/gen 全て増加）違反 → Faulted］
[[nodiscard]] bool testCoordinatorDoubleCommitSameWorldFaults()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    auto world1 = RuntimeState::createForTest();

    // commit #1: publish() 相当（初回 commit — prevWorld = nullptr）
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world1.get(),
                       1, 1, 1, 1,
                       nullptr);
    if (coordinator.getState() != convo::isr::RuntimeIntentCoordinator::CoordinatorState::Ready)
        return false;

    // commit #2: 同一 world を baseline として再 commit → monotonicity 違反（1 > 1 = false）→ Faulted
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world1.get(),
                       1, 1, 1, 1,
                       world1.get());

    return coordinator.getState() == convo::isr::RuntimeIntentCoordinator::CoordinatorState::Faulted;
}

// --- P20: Fail-Closed Rollback ---
// reject 時に system state がロールバックされることを確認。
// coordinator は契約違反時に Faulted に遷移する（fail-closed）が、
// currentWorld と version は reject 前の値を維持する。
// 副作用（callback, telemetry）は reject 経路では発生しない。
[[nodiscard]] bool testP20RejectPreservesWorldState()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    auto world1 = RuntimeState::createForTest();
    auto world2 = RuntimeState::createForTest();

    // 初回 commit
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world1.get(),
                       1, 1, 1, 1,
                       nullptr);   // ★ CW-3b: 初回 commit

    if (world1->publication.sequenceId != 1)   // ★ CW-3b: bake 検証
        return false;
    if (world1->publication.mappedRuntimeGeneration != 1)
        return false;

    // 不正な commit（epoch rollback）で reject されるはず
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world2.get(),
                       2, 2, 0, 2,
                       world1.get());   // ★ CW-3b: baseline = world1（epoch 0 < 1 → Faulted）

    // state は Faulted に遷移する（fail-closed）: これは意図された動作
    if (coordinator.getState() != convo::isr::RuntimeIntentCoordinator::CoordinatorState::Faulted)
        return false;

    // ★ CW-3b: current 非追跡のため reject 後の current/version 保持チェックは廃止。
    //   代わりに「reject された candidate は bake されない」ことを検証（fail-closed）。
    if (world2->publication.sequenceId != 0)
        return false;                    // world2 は bake されていない（default のまま）
    if (world1->publication.mappedRuntimeGeneration != 1)
        return false;                    // 前回有効な bake は維持

    return true;
}

// ★ FUTURE-4 METADATA-1/2/6: single consumeAtomic(currentWorld_) snapshot yields
//   consistent epoch + generation + sequence via RuntimeState::publication.
[[nodiscard]] bool testMetadataSnapshotConsistentAcrossReaders()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;
    auto world = RuntimeState::createForTest();
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world.get(), 1, 1, 10, 100,
                       nullptr);   // ★ CW-3b: 初回 commit
    if (world->publication.sequenceId != 1)   // ★ CW-3b: bake 検証
        return false;
    if (world->publication.mappedRuntimeGeneration != 100)
        return false;
    if (world->publication.epoch != 10)
        return false;
    return true;
}

[[nodiscard]] bool testMetadataSnapshotRejectsEpochRollback()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;
    auto world1 = RuntimeState::createForTest();
    auto world2 = RuntimeState::createForTest();
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world1.get(), 1, 1, 10, 100,
                       nullptr);   // ★ CW-3b: 初回 commit
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world2.get(), 2, 2, 4, 11,
                       world1.get());   // ★ CW-3b: baseline = world1（epoch 4 < 10 → Faulted）
    if (coordinator.getState() != convo::isr::RuntimeIntentCoordinator::CoordinatorState::Faulted)
        return false;
    // ★ CW-3b: current 非追跡のため reject 後の current/version/epoch 保持チェックは廃止。
    //   代わりに「reject された candidate は bake されない」ことを検証（fail-closed）。
    if (world2->publication.sequenceId != 0)
        return false;
    return true;
}

[[nodiscard]] bool testMetadataSnapshotSequenceAdvancesWithEpoch()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;
    auto w1 = RuntimeState::createForTest();
    auto w2 = RuntimeState::createForTest();
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       w1.get(), 1, 1, 1, 1,
                       nullptr);   // ★ CW-3b: 初回 commit
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       w2.get(), 2, 2, 2, 2,
                       w1.get());   // ★ CW-3b: baseline = w1
    if (w2->publication.sequenceId != 2)   // ★ CW-3b: bake 検証
        return false;
    if (w2->publication.mappedRuntimeGeneration != 2)
        return false;
    if (w2->publication.epoch != 2)
        return false;
    return true;
}

// METADATA-6: no transitional cache symbol; reader is pure world snapshot.
[[nodiscard]] bool testMetadataSnapshotNoTransitionalCacheSymbol()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;
    auto world = RuntimeState::createForTest();
    coordinator.commit(convo::isr::PublishAuthority::Granted,
                       convo::isr::RuntimeBoundary::NonRTWorld,
                       world.get(), 1, 1, 7, 700,
                       nullptr);   // ★ CW-3b: 初回 commit
    if (world->publication.mappedRuntimeGeneration != 700)   // ★ CW-3b: bake 検証
        return false;
    if (world->publication.epoch != 7)
        return false;
    return true;
}

// ★ FUTURE-3: Recovery Request は transport-only enqueue。Admission 判定なし。
//   submitRecoveryRequest() -> popRecoveryRequest() 1-hop 輸送。Builder Loop が復旧 World を build。
[[nodiscard]] bool testRecoveryRequestEnqueueAndPop()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;
    const auto handle = convo::isr::DSPHandle::null();
    // ★ FUTURE-3 (work88): buildSource（RuntimeBuildSnapshot 値コピー）を引数に追加。
    //   quarantinedHandle 単独では resolve 不能なため、build 入力は値コピーで引当する。
    convo::RuntimeBuildSnapshot buildSource{};
    buildSource.sealed = true;  // 1-hop 輸送テストのため sealed 済み snapshot を渡す
    // ★ dash2 §1.9 (Phase E): transport 成功時は true（recovery obligation 存在 — wake 条件）。
    if (!coordinator.submitRecoveryRequest(handle, buildSource, 0))   // enqueue（Admission 判定なし）
        return false;
    if (!coordinator.popRecoveryRequest().has_value())
        return false;                            // Builder pop path
    if (coordinator.popRecoveryRequest().has_value())
        return false;                            // 1-hop transport（duplicate/queue-no-op なし）
    return true;
}
// ★ dash2 §1.7 (Phase G R7 回帰テスト, 2026-08-15): submitRecoveryRequest の epoch 伝搬。
//   CW-3b で commit() が currentWorld_ を非更新にした後、Coordinator が currentWorld_ から epoch を
//   読むと常に 0 になる潜在回帰（R7）を捕捉する。修正後は caller が epoch を明示的に渡す
//   （RuntimeStore::current 由来）。本テストは「epoch=0 固定では検出できない」回帰を検証する。
[[nodiscard]] bool testRecoveryRequestEpochPropagation()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;
    convo::RuntimeBuildSnapshot buildSource{};
    buildSource.sealed = true;

    // 明示 epoch（42）を渡す → popRecoveryRequest で同一 epoch が返る（R7 回帰捕捉）
    if (!coordinator.submitRecoveryRequest(convo::isr::DSPHandle::null(), buildSource, 42))
        return false;
    auto recovery = coordinator.popRecoveryRequest();
    if (!recovery.has_value())
        return false;
    if (recovery->epoch != static_cast<convo::isr::PublicationEpoch>(42))
        return false;                    // epoch=0 固定だと失敗（R7 回帰）
    return true;
}
// ★ work88 (X1 §6.1): Recovery Durable Admission — queue full ≠ Recovery lost（INV-X1-2）。
//   recoveryIntentQueue_（256）を満杯 → 257th submit は durable admission（PendingRecoveryAdmission）
//   に保持され、hasPendingRecoveryAdmission() == true。takePendingRecoveryAdmission() は
//   lease（DurablePending → Building）で消費し、settle(false) でクリア（INV-X1-1）。
[[nodiscard]] bool testRecoveryDurableAdmission()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    convo::RuntimeBuildSnapshot buildSource{};
    buildSource.sealed = true;

    constexpr int kCap = 256;  // kRecoveryIntentQueueCapacity

    // recoveryIntentQueue_（256）を満杯にする（全て transport に成功 → durable 無し）
    for (int i = 0; i < kCap; ++i)
    {
        // ★ dash2 §1.9 (Phase E): transport 成功時は true
        if (!coordinator.submitRecoveryRequest(convo::isr::DSPHandle::null(), buildSource, 0))
            return false;
    }
    if (coordinator.hasPendingRecoveryAdmission())
        return false;   // 満杯まで durable は無いはず

    // 257th: queue full → durable admission に保持（INV-X1-2: queue full ≠ Recovery lost）
    //   ★ dash2 §1.9 (Phase E): durable 化時も true（recovery obligation 存在 — wake 条件）
    if (!coordinator.submitRecoveryRequest(convo::isr::DSPHandle::null(), buildSource, 0))
        return false;
    if (!coordinator.hasPendingRecoveryAdmission())
        return false;

    // transport は 256 件のみ pop できる（durable は transport に無い — INV-X1-6 二重計上なし）
    for (int i = 0; i < kCap; ++i)
    {
        if (!coordinator.popRecoveryRequest().has_value())
            return false;
    }
    if (coordinator.popRecoveryRequest().has_value())
        return false;

    // takePendingRecoveryAdmission（lease: DurablePending → Building）→ settle(false) でクリア
    if (!coordinator.takePendingRecoveryAdmission().has_value())
        return false;
    coordinator.settlePendingRecoveryAdmission(false);
    if (coordinator.hasPendingRecoveryAdmission())
        return false;
    // 2 回目の take は nullopt（もう無い）
    if (coordinator.takePendingRecoveryAdmission().has_value())
        return false;

    return true;
}

// ★ work88 (X1 §6.1): durable admission の coalesce — 重複 submit でも durable は単一
//   （INV-X1-5: 1 logical admission = at most 1 reservation）。
[[nodiscard]] bool testRecoveryDurableCoalesce()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    convo::RuntimeBuildSnapshot buildSource{};
    buildSource.sealed = true;

    // 満杯 → durable admission 作成
    for (int i = 0; i < 256; ++i)
        coordinator.submitRecoveryRequest(convo::isr::DSPHandle::null(), buildSource, 0);
    coordinator.submitRecoveryRequest(convo::isr::DSPHandle::null(), buildSource, 0);
    if (!coordinator.hasPendingRecoveryAdmission())
        return false;

    // さらに durable submit（coalesce）— durable は単一のまま（INV-X1-5）
    coordinator.submitRecoveryRequest(convo::isr::DSPHandle::null(), buildSource, 0);
    coordinator.submitRecoveryRequest(convo::isr::DSPHandle::null(), buildSource, 0);

    // take で 1 回だけ消費でき、その後は空（coalesce により単一 durable のみ）
    if (!coordinator.takePendingRecoveryAdmission().has_value())
        return false;
    coordinator.settlePendingRecoveryAdmission(false);
    if (coordinator.takePendingRecoveryAdmission().has_value())
        return false;
    if (coordinator.hasPendingRecoveryAdmission())
        return false;

    return true;
}

// ★ work88 (X1 §6.1): lease 方式 — transient build 失敗（settle(true)）で Building → DurablePending へ
//   戻り、再 take 可能（retry 構造的保証）。INV-X1-1（exactly one durable state）が維持される。
[[nodiscard]] bool testRecoveryDurableLeaseRetry()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    convo::RuntimeBuildSnapshot buildSource{};
    buildSource.sealed = true;

    // 満杯 → durable admission 作成
    for (int i = 0; i < 256; ++i)
        coordinator.submitRecoveryRequest(convo::isr::DSPHandle::null(), buildSource, 0);
    coordinator.submitRecoveryRequest(convo::isr::DSPHandle::null(), buildSource, 0);
    if (!coordinator.hasPendingRecoveryAdmission())
        return false;

    // take（lease: DurablePending → Building）
    if (!coordinator.takePendingRecoveryAdmission().has_value())
        return false;
    // Building 中も hasPendingRecoveryAdmission() == true（build gap 検出）
    if (!coordinator.hasPendingRecoveryAdmission())
        return false;

    // transient failure → settle(true): Building → DurablePending（再 take 可能）
    coordinator.settlePendingRecoveryAdmission(true);
    if (!coordinator.hasPendingRecoveryAdmission())
        return false;
    if (!coordinator.takePendingRecoveryAdmission().has_value())
        return false;
    coordinator.settlePendingRecoveryAdmission(false);  // 成功 → クリア
    if (coordinator.hasPendingRecoveryAdmission())
        return false;

    return true;
}

// ★ FUTURE-8: overflow は Observe 専用 Deferred Ring へ（Retire 系 ring と分離, QUEUE-15）。
//   1024+2048+1024 満村 → drop。enqueue path crash なし + pending count 連動を検証。
[[nodiscard]] bool testObserveOverflowEnqueuePath()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;
    const auto handle = convo::isr::DSPHandle::null();
    constexpr int N = 4100;  // 1024(L1) + 2048(L2) + 1024(L3) + drop
    for (int i = 0; i < N; ++i)
        coordinator.submitObserve(handle, 0);
    return coordinator.getPendingIntentCount() == static_cast<std::uint64_t>(N);
}

// ★ A-1 (X4-B §6.4 Test 1 / 二十一次レビュー): RuntimeWorldAuthority owns the physical
//   RuntimeStore（write authority singularization — INV-X4-3/5）。Store::OwnerType ==
//   RuntimeWorldAuthority はコンパイル時不変条件。published-world read は物理 Store
//   （RuntimeStore::current — observePublishedWorld / consumeWorldHandle）のみが単一 source
//   （★ CW-3c: Coordinator/RWA の metadata accessor は production caller ゼロのため削除 —
//     read-side singularization 完了）。
static_assert(std::is_same_v<convo::isr::RuntimeWorldAuthority::Store::OwnerType,
                             convo::isr::RuntimeWorldAuthority>,
    "X4-B Test 1: RuntimeWorldAuthority must own its RuntimeStore (INV-X4-3/5)");

// ★ X4-B Test 2: WriteAccess move-only（RuntimeStore.h の static_assert を Authority 側でも固定）。
//   WriteAccess は Store への非所有参照を持つため copy 不可・move のみ — INV-X4-3 の前提。
using X4BTestWriteAccess = convo::isr::RuntimeWorldAuthority::WriteAccess;
static_assert(!std::is_copy_constructible_v<X4BTestWriteAccess>,
    "X4-B Test 2: WriteAccess must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<X4BTestWriteAccess>,
    "X4-B Test 2: WriteAccess must not be copy-assignable");
static_assert(std::is_move_constructible_v<X4BTestWriteAccess>,
    "X4-B Test 2: WriteAccess must be move-constructible");
static_assert(std::is_move_assignable_v<X4BTestWriteAccess>,
    "X4-B Test 2: WriteAccess must be move-assignable");
static_assert(std::is_nothrow_move_constructible_v<X4BTestWriteAccess>,
    "X4-B Test 2: WriteAccess move ctor must stay noexcept");
static_assert(std::is_nothrow_move_assignable_v<X4BTestWriteAccess>,
    "X4-B Test 2: WriteAccess move assign must stay noexcept");
// ★ X4-B Test 3-10（アーキテクチャ検証の対応表）:
//   Test 3 (publishAndSwap 唯一性) / Test 4 (PublishExecutor bypass 禁止) / Test 5 (Coordinator
//   bypass 禁止) / Test 6 (二重 Store 検出): `tools/publication_authority_verifier.py` の静的検査
//   （ALLOWED_PUBLISH_AND_SWAP_FILES = RuntimeWorldAuthority.h + core のみ）。
//   Test 7 (commit-before-swap ordering): `RuntimeWorldAuthority::publish()` 内の commit→swap 順序
//     コメント固定（本テストは単一スレッドのため ordering はコード契約で検証）。
//   Test 8 (ownership transfer exactly once): OwnerChannel（SPSC・key 単一 transfer）が実装。
//   Test 9 (dual-pointer identity consistency) / Test 10 (INV-X4-7): `AudioEngineHarness`
//     PublishPipelineIntegrationTests（store swap seq 検証）が統合カバー。

[[nodiscard]] bool testRuntimeWorldAuthorityAdapter()
{
    auto coordinator = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto authority = std::make_unique<convo::isr::RuntimeWorldAuthority>(*coordinator);

    // ★ dash2 §1.7 (Phase G CW-3c): currentEpoch/sequence/getCurrent/getVersion は production caller
    //   ゼロのため削除済み。Adapter は read API（RuntimeStore::current — INV-X4-B）を検証する。

    // X4-B: read API は物理 Store（RuntimeStore::current — INV-X4-B）から observe する。
    //   未 publish 時は null（Store 初期値）。
    const auto token = authority->acquireReadToken();
    if (authority->consumeWorldHandle(token) != nullptr)
        return false;
    if (authority->consumeWorldHandle() != nullptr)
        return false;
    if (authority->observePublishedWorld() != nullptr)
        return false;

    // Coordinator must not expose diagnostic/metric setters through the Authority
    // Surface — guaranteed at compile time by RuntimeWorldAuthority's member set.
    return true;
}

// ★ B3 invariant #4: Backpressure explicit — publish intent queue-full ⇒
//   enqueuePublicationIntent() returns false (never a silent drop). Fill the shared
//   intentQueue_ to capacity, then verify the next publish intent is explicitly rejected
//   and the queue still holds exactly capacity items (recoverable by drain).
[[nodiscard]] bool testPublishIntentQueueFullBackpressure()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    constexpr size_t kCapacity = 4096;      // kIntentQueueCapacity (FUTURE-10 common queue)
    convo::isr::RuntimeIntentCoordinator::Intent intent{};
    intent.type = convo::isr::RuntimeIntentCoordinator::IntentType::Publish;

    size_t accepted = 0;
    for (size_t i = 0; i < kCapacity + 1; ++i)
    {
        intent.sequenceId = static_cast<std::uint64_t>(i + 1);
        if (coordinator.enqueuePublicationIntent(intent))
            ++accepted;
    }
    if (accepted != kCapacity)              // fill up to capacity exactly
        return false;

    // queue is now full: next publish intent must be explicitly rejected (backpressure)
    if (coordinator.enqueuePublicationIntent(intent))
        return false;

    return true;
}

// =============================================================================
// ★ dash2 H.11.27.4 (CW-8): PublishedWorldObservation contract tests
//
//   T-CW8-1/2/3 (統合): deterministic observe→publish→observe — pair address identity
//     （obs.identity() == &obs.world()->publication）・publish N→N+1 で pair が進行し
//     旧 observation は凍結。大量 rapid publish は対象外（deterministic 最小ケースのみ）。
//   T-CW8-4: black-box — publish metadata（bake 値）== observed world->publication ==
//     observed identity。production hook は追加しない（ordering は既存契約に委譲）。
//   T-CW8-6/7: 型レベル — non-owning trivially copyable 型であること（6）と、
//     world と identity を独立に持つ pair を public API から構築不能であること（7）。
//     T-CW8-7 が本 CW-8 の核心: 間違った pair は構造的に生成不能であることを表明する。
//   lifetime 契約（ND-02 §4）: observation は非所有 borrow。テストは Bridge tail
//     （retire）を呼ばないため oldWorld はテスト側が所有し dangling は発生しない
//     （EBR grace は本テストの検証対象ではない — 既存 retire suite に委譲）。
// =============================================================================
[[nodiscard]] bool testCW8_PublishedWorldObservation()
{
    using convo::isr::PublishedWorldObservation;

    // --- T-CW8-7: construction restriction（型レベル・最重要） ---
    //   private member + private ctor + friend factory → 非 aggregate・default 構築不能・
    //   テスト TU（非 friend）からの独立 pair 構築不能。
    static_assert(std::is_trivially_copyable_v<PublishedWorldObservation>,
                  "CW-8 T7: observation must be a non-owning trivially copyable borrow pair");
    static_assert(!std::is_aggregate_v<PublishedWorldObservation>,
                  "CW-8 T7: brace/designed aggregate init {world, identity} must be prohibited");
    static_assert(!std::is_default_constructible_v<PublishedWorldObservation>,
                  "CW-8 T7: observation must only be produced by the authority factory");
    static_assert(!std::is_constructible_v<PublishedWorldObservation,
                                           const RuntimeState*,
                                           const PublicationSemantic*>,
                  "CW-8 T7: independent pair construction must be unrepresentable from "
                  "non-friend code (test TU)");
    static_assert(std::is_nothrow_copy_constructible_v<PublishedWorldObservation>,
                  "CW-8 T6: copy must be noexcept borrow duplication");
    //   注意: trivially copyable は lifetime safety の証明ではない（ownership contract の表明）。

    // --- ハーネス（既存 X4-B テストと同一パターン: Coordinator は ~953KB のためヒープ確保） ---
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;
    convo::isr::RuntimeWorldAuthority authority(coordinator);
    const auto token = authority.acquireReadToken();

    // --- T-CW8-1 (null case): 未 publish 時は {nullptr, nullptr}（&world->publication は評価しない） ---
    {
        const auto obs = authority.observePublishedObservation(token);
        if (obs.world() != nullptr || obs.identity() != nullptr)
            return false;
    }

    // --- T-CW8-1/2/3 統合: publish N → observe → publish N+1 → observe ---
    //   publish() は owner を消費するため、各 world は createForBuilder で生成する。
    //   metadata: monotonicity（seq/epoch/gen が前回より進む）を満たす値を直接指定する。
    //   本テストは seal→publish の本番順序（PublishExecutor::executePublish の PR-5 seal）を
    //   再現する — production と同一の publish 前提（sealed 後不変）を満たす。
    auto makeOwner = []() {
        auto owner = RuntimeState::createForBuilder(RuntimeState::BuilderToken{});
        owner->sealRecursively();   // PR-5: publish 前 immutable 化（PublishExecutor と同一順序）
        return convo::aligned_unique_ptr<const RuntimeState>(std::move(owner));
    };

    const auto publishWorld = [&authority, &makeOwner](
                                  std::uint64_t seq, std::uint64_t epoch, std::uint64_t gen,
                                  bool* committed) {
        return authority.publish(makeOwner(),
                                 convo::isr::RuntimeWorldAuthority::PublishMetadata{
                                     convo::isr::RuntimeBoundary::NonRTWorld, seq, /*sequenceId*/
                                     static_cast<convo::isr::PublicationSequenceId>(seq),
                                     static_cast<convo::isr::PublicationEpoch>(epoch), gen },
                                 committed);
    };

    bool committedN = false;
    RuntimeState* oldN = publishWorld(1, 1, 1, &committedN);
    if (!committedN || oldN != nullptr)   // 初回 publish: oldWorld は存在しない
        return false;

    const auto obsN = authority.observePublishedObservation(token);
    // T-CW8-1: pair address identity — identity は world 内部 member への pointer
    if (obsN.world() == nullptr)
        return false;
    if (obsN.identity() != &obsN.world()->publication)
        return false;
    // T-CW8-4: black-box — bake 済み metadata == observed publication == observed identity
    if (obsN.identity()->sequenceId != static_cast<convo::isr::PublicationSequenceId>(1)
        || obsN.identity()->epoch != static_cast<convo::isr::PublicationEpoch>(1)
        || obsN.identity()->mappedRuntimeGeneration != 1)
        return false;

    bool committedN1 = false;
    RuntimeState* oldN1 = publishWorld(2, 2, 2, &committedN1);
    if (!committedN1 || oldN1 == nullptr)
        return false;
    // T-CW8-2: 前回 observation は swap 後も凍結（oldN1 == world N はまだ生存 → deref 可能）。
    //   swap 戻り値と observation の world が同一であることも同時に検証する。
    if (obsN.world() != oldN1
        || obsN.identity()->sequenceId != static_cast<convo::isr::PublicationSequenceId>(1))
        return false;

    const auto obsN1 = authority.observePublishedObservation(token);
    if (obsN1.world() == nullptr || obsN1.identity() == nullptr)
        return false;
    // T-CW8-1: 新しい observation でも pair address identity が成立
    if (obsN1.identity() != &obsN1.world()->publication)
        return false;
    // T-CW8-2: world N と world N+1 は異なる・pair も異なる
    if (obsN.world() == obsN1.world() || obsN.identity() == obsN1.identity())
        return false;
    // T-CW8-3 (deterministic 最小ケース): observe→publish→observe の繰返しでも
    //   pair integrity が維持される（identity が常にその world 内部を指す）
    if (obsN1.identity()->sequenceId != static_cast<convo::isr::PublicationSequenceId>(2))
        return false;
    if (obsN1.world()->publication.sequenceId != obsN1.identity()->sequenceId)
        return false;

    // --- T-CW8-6: non-owning 型契約（runtime 側の追補 — 型レベルは上記 static_assert） ---
    //   copy した observation は同一 pair を指す（独立構築ではなく borrow 複製）
    const auto obsCopy = obsN1;
    if (obsCopy.world() != obsN1.world() || obsCopy.identity() != obsN1.identity())
        return false;

    // --- T-CW8-1 追補: shutdown clear（null swap）前後の null semantics ---
    //   （clearPublishedRuntimeSnapshotsNonRt は request 未呼出では no-op: nullptr 返却・
    //     current 不変 — 既存 API semantics が CW-8 追加で変わっていないことの動作確認を兼ねる。）
    RuntimeState* cleared = authority.clearPublishedRuntimeSnapshotsNonRt();
    if (cleared != nullptr)
        return false;   // request 未呼出の no-op 契約（nullptr 返却・current 不変）
    const auto obsAfterNoop = authority.observePublishedObservation(token);
    if (obsAfterNoop.world() != obsN1.world() || obsAfterNoop.identity() != obsN1.identity())
        return false;

    // --- 破棄責務（本テストは Bridge tail を呼ばないため oldN1 を明示破棄する） ---
    //   retirePublishedRuntimeWorldNonRt と同一の aligned free 契約（unseal + dtor + aligned_free）。
    //   初回 publish の oldN は nullptr のため破棄不要。
    oldN1->unseal();
    oldN1->~RuntimeState();
    convo::aligned_free(oldN1);

    //   破棄後は current も null swap して物理 source を空にする（テスト終了時の store 状態契約）。
    //   （Authority 破棄時に store も死ぬため必須ではないが、現行契約「shutdown clear → null 公開」
    //     の観測も兼ねる。requestShutdownClearNonRt は Authority の NonRT API。）
    authority.requestShutdownClearNonRt();
    RuntimeState* clearedAfterRequest = authority.clearPublishedRuntimeSnapshotsNonRt();
    //   clearedAfterRequest は N+1 world（store に残っていた最新 world）— 破棄責務は本テスト。
    //   ただし N+1 world は seal 済みのため unseal してから破棄する。
    if (clearedAfterRequest != nullptr)
    {
        clearedAfterRequest->unseal();
        clearedAfterRequest->~RuntimeState();
        convo::aligned_free(clearedAfterRequest);
    }
    const auto obsAfterClear = authority.observePublishedObservation(token);
    if (obsAfterClear.world() != nullptr || obsAfterClear.identity() != nullptr)
        return false;   // null swap 後の observation は {nullptr, nullptr}（CW-8 null semantics）

    return true;
}

} // namespace

// =============================================================================
// D105-R5-9: Recovery Logical Obligation Enforcement — counterexample tests C1-C10
// Enforce the single +1/−1 invariant, handle-bearing CoalesceIdentity, id-based
// ABA-safe resolve, and StaleSuperseded terminal. A failure here means the
// completion-authority contract regressed (leak / double-free / stale resolve).
// =============================================================================
namespace {
    convo::RuntimeBuildSnapshot makeRecoverySnapshot(std::uint64_t identityHash)
    {
        convo::RuntimeBuildSnapshot snap{};
        snap.rebuildFingerprint.irIdentityHash = identityHash;
        snap.rebuildFingerprint.convolutionConfigHash = 0x21u;
        snap.rebuildFingerprint.dspParameterHash = 0x42u;
        snap.rebuildFingerprint.fingerprintVersion = 1;
        return snap;
    }

    std::optional<std::uint64_t> submitAndGetId(convo::isr::RuntimeIntentCoordinator& c,
                                                const convo::isr::DSPHandle& h,
                                                std::uint64_t identityHash)
    {
        convo::RuntimeBuildSnapshot snap = makeRecoverySnapshot(identityHash);
        if (!c.submitRecoveryRequest(h, snap, 1))
            return std::nullopt;
        auto pop = c.popRecoveryRequest();
        if (!pop)
            return std::nullopt;
        return pop->obligationId;
    }

    // C1: 32 distinct recovery obligations are all accepted and counted (L==32).
    [[nodiscard]] bool testRLOE_C1_unique32()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        for (std::uint64_t i = 0; i < 32; ++i)
            if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(i + 1), 1))
                return false;
        return c->liveLogicalRecoveryObligationCount() == 32;
    }

    // C2: the 33rd distinct obligation is rejected (capacity 32) and must NOT increment L.
    [[nodiscard]] bool testRLOE_C2_33rdRejected()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        for (std::uint64_t i = 0; i < 32; ++i)
            if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(i + 1), 1))
                return false;
        const bool accepted = c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(999), 1);
        return (!accepted)
            && c->liveLogicalRecoveryObligationCount() == 32
            && c->recoveryCapacityExhaustedCount() >= 1;
    }

    // C3: at capacity (L==32), a duplicate submission coalesces (accepted, L unchanged, coalescedCount+1).
    [[nodiscard]] bool testRLOE_C3_coalesceAtFull()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        for (std::uint64_t i = 0; i < 32; ++i)
            if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(i + 1), 1))
                return false;
        const std::uint64_t coalescedBefore = c->recoveryCoalescedCount();
        const bool accepted = c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(7), 1);
        return accepted
            && c->liveLogicalRecoveryObligationCount() == 32
            && c->recoveryCoalescedCount() == coalescedBefore + 1;
    }

    // C4: two distinct handles with identical target are two distinct obligations (L==before+2).
    [[nodiscard]] bool testRLOE_C4_distinctHandlesSameTarget()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        convo::RuntimeBuildSnapshot snap = makeRecoverySnapshot(555);
        const std::uint64_t before = c->liveLogicalRecoveryObligationCount();
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle{1, 1}, snap, 1)) return false;
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle{2, 1}, snap, 1)) return false;
        return c->liveLogicalRecoveryObligationCount() == before + 2;
    }

    // C5: QueuePressure/Retry resolution keeps the obligation Live (ΔL==0) and still deliverable.
    [[nodiscard]] bool testRLOE_C5_retryKeepsLive()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 11);
        if (!id) return false;
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        c->resolveRecoveryObligation(*id, convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Retry);
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;  // must remain Live
        // still deliverable: a duplicate submission coalesces (accepted, L unchanged)
        const bool dup = c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(11), 1);
        return dup && c->liveLogicalRecoveryObligationCount() == 1;
    }

    // C6: StaleGeneration rejection routes to StaleSuperseded terminal → L 1→0 (no leak).
    [[nodiscard]] bool testRLOE_C6_staleSupersededResolves()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 22);
        if (!id) return false;
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        c->resolveRecoveryObligation(*id, convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::StaleSuperseded);
        return c->liveLogicalRecoveryObligationCount() == 0;
    }

    // C7: duplicate Published resolution is idempotent — L 1→0 exactly once, never negative.
    [[nodiscard]] bool testRLOE_C7_duplicatePublishedOnce()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 33);
        if (!id) return false;
        c->resolveRecoveryObligation(*id, convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Published);
        const std::uint64_t l0 = c->liveLogicalRecoveryObligationCount();
        c->resolveRecoveryObligation(*id, convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Published); // no-op
        return l0 == 0 && c->liveLogicalRecoveryObligationCount() == 0;
    }

    // C8: shutdown race — Failed then ShutdownDiscarded (or reverse) resolves once; count increments once.
    [[nodiscard]] bool testRLOE_C8_shutdownRaceOnce()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 44);
        if (!id) return false;
        const std::uint64_t sdBefore = c->recoveryObligationShutdownDiscardCount();
        c->resolveRecoveryObligation(*id, convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Failed);
        c->resolveRecoveryObligation(*id, convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::ShutdownDiscarded); // no-op
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryObligationShutdownDiscardCount() != sdBefore) return false;  // not incremented by no-op
        // direct shutdown-discard path increments exactly once
        auto id2 = submitAndGetId(*c, convo::isr::DSPHandle::null(), 45);
        if (!id2) return false;
        c->resolveRecoveryObligation(*id2, convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::ShutdownDiscarded);
        return c->liveLogicalRecoveryObligationCount() == 0
            && c->recoveryObligationShutdownDiscardCount() == sdBefore + 1;
    }

    // C9: ABA safety — stale late resolve of a reused slot must NOT resurrect / free the new obligation.
    [[nodiscard]] bool testRLOE_C9_abaStaleResolveNoOp()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id1 = submitAndGetId(*c, convo::isr::DSPHandle::null(), 1);   // L=1, slot0
        if (!id1) return false;
        c->resolveRecoveryObligation(*id1, convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Published); // L=0, slot0 free
        auto id2 = submitAndGetId(*c, convo::isr::DSPHandle::null(), 2);   // L=1, slot0 REUSED (new id)
        if (!id2) return false;
        if (*id2 == *id1) return false;
        c->resolveRecoveryObligation(*id1, convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Published); // stale, must be no-op
        return c->liveLogicalRecoveryObligationCount() == 1;  // O2 still Live; O1 not resurrected
    }

    // C10: 256 distinct submissions under concurrency-shaped loop must cap at L==32 (no overflow),
    // with exactly 256-32 == 224 capacity-exhausted rejects.
    [[nodiscard]] bool testRLOE_C10_stress256CapsAt32()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        for (std::uint64_t i = 0; i < 256; ++i)
            (void)c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(i + 1), 1);
        return c->liveLogicalRecoveryObligationCount() == 32
            && c->recoveryCapacityExhaustedCount() >= 224
            && c->liveLogicalRecoveryObligationCount() <= 32;
    }

    // ★ D105-R5-10 helper: fill recoveryIntentQueue_ (256) with `count` coalesced submissions of one target.
    void fillRecoveryQueue(convo::isr::RuntimeIntentCoordinator& c, std::uint64_t identityHash)
    {
        convo::RuntimeBuildSnapshot snap = makeRecoverySnapshot(identityHash);
        for (int i = 0; i < 256; ++i)
            (void)c.submitRecoveryRequest(convo::isr::DSPHandle::null(), snap, 1);
    }

    // C11: a deferred (Live, delivery==None) obligation is redriven onto the durable slot when it frees.
    //   Setup: O1 fills queue (256 coalesced intents, transport); O2 → durable (free slot); O3 → deferred
    //   (durable occupied by O2). Free the durable slot, redrive → O3 must re-attach to durable. ΔL = 0.
    [[nodiscard]] bool testRLOE_C11_redriveRecoversDeferredViaDurable()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        fillRecoveryQueue(*c, 1);                                                       // O1: queue full
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(2), 1)) return false;  // O2 → durable
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(3), 1)) return false;  // O3 → deferred
        if (c->recoveryRetryDeferredCount() < 1) return false;                          // O3 deferred
        if (c->liveLogicalRecoveryObligationCount() != 3) return false;

        if (!c->takePendingRecoveryAdmission().has_value()) return false;               // consume O2
        c->settlePendingRecoveryAdmission(false);                                       // durable slot free

        c->redriveDeferredRecoveryObligations();                                        // O3 → durable
        if (c->recoveryRetryRedriveCount() < 1) return false;

        auto redriven = c->takePendingRecoveryAdmission();                              // O3 now durable
        if (!redriven.has_value()) return false;
        if (redriven->obligationId == 0) return false;
        if (c->liveLogicalRecoveryObligationCount() != 3) return false;                // ΔL == 0
        if (c->takePendingRecoveryAdmission().has_value()) return false;                // exactly one durable (no dup)
        return true;
    }

    // C12: redrive is idempotent — a second redrive on an already-delivered obligation does NOT create a
    //   duplicate delivery representation.
    [[nodiscard]] bool testRLOE_C12_redriveIdempotentNoDuplicate()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        fillRecoveryQueue(*c, 1);
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(2), 1)) return false;
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(3), 1)) return false;
        if (!c->takePendingRecoveryAdmission().has_value()) return false;
        c->settlePendingRecoveryAdmission(false);
        c->redriveDeferredRecoveryObligations();
        c->redriveDeferredRecoveryObligations();                                        // second redrive: no-op (delivery!=None)
        if (!c->takePendingRecoveryAdmission().has_value()) return false;              // one durable only
        if (c->takePendingRecoveryAdmission().has_value()) return false;               // no duplicate
        if (c->liveLogicalRecoveryObligationCount() != 3) return false;
        return true;
    }

    // C13: redrive prefers durable but falls back to transport when the durable slot is busy.
    //   Setup: queue full (O1), O2 → durable, O3 → deferred. Drain the queue (keep O2 in durable), redrive.
    //   O3 must go to transport (queue now has space), NOT durable (still O2).
    [[nodiscard]] bool testRLOE_C13_redriveFallsBackToTransport()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        fillRecoveryQueue(*c, 1);
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(2), 1)) return false;
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(3), 1)) return false;
        for (int i = 0; i < 256; ++i)                                                 // drain queue, keep O2 durable
            if (!c->popRecoveryRequest().has_value()) return false;
        if (c->popRecoveryRequest().has_value()) return false;

        c->redriveDeferredRecoveryObligations();
        if (c->recoveryRetryRedriveCount() < 1) return false;

        auto t = c->popRecoveryRequest();                                              // O3 must be in transport
        if (!t.has_value()) return false;
        if (t->obligationId == 0) return false;
        if (!c->hasPendingRecoveryAdmission()) return false;                           // O2 still occupies durable (not O3)
        if (c->liveLogicalRecoveryObligationCount() != 3) return false;
        return true;
    }

    // C14: redrive when BOTH resources are busy leaves the obligation deferred (ΔL=0, failure counted),
    //   and a later redrive after a resource frees recovers it.
    [[nodiscard]] bool testRLOE_C14_redriveFailureBothBusy()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        fillRecoveryQueue(*c, 1);
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(2), 1)) return false;
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(3), 1)) return false;
        // both busy (queue full, durable=O2) → redrive fails gracefully
        c->redriveDeferredRecoveryObligations();
        if (c->recoveryRetryRedriveFailureCount() < 1) return false;
        if (c->liveLogicalRecoveryObligationCount() != 3) return false;                // O3 still Live

        if (!c->takePendingRecoveryAdmission().has_value()) return false;              // free durable
        c->settlePendingRecoveryAdmission(false);
        c->redriveDeferredRecoveryObligations();                                       // now recovers
        if (c->recoveryRetryRedriveCount() < 1) return false;
        if (!c->takePendingRecoveryAdmission().has_value()) return false;
        return true;
    }

    // C15: redrive never changes the live obligation count (no +1 / no -1).
    [[nodiscard]] bool testRLOE_C15_redrivePreservesLiveCount()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        fillRecoveryQueue(*c, 1);
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(2), 1)) return false;
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(3), 1)) return false;
        const std::uint64_t L0 = c->liveLogicalRecoveryObligationCount();
        if (L0 != 3) return false;
        if (!c->takePendingRecoveryAdmission().has_value()) return false;
        c->settlePendingRecoveryAdmission(false);
        c->redriveDeferredRecoveryObligations();
        if (c->liveLogicalRecoveryObligationCount() != L0) return false;
        c->redriveDeferredRecoveryObligations();
        c->redriveDeferredRecoveryObligations();
        if (c->liveLogicalRecoveryObligationCount() != L0) return false;
        return true;
    }

    // C16: a deferred obligation, on same-key re-submission, coalesces (no new id, L unchanged) and is
    //   delivered with a single representation (no duplicate). Drain the queue first so the resubmit enqueues.
    [[nodiscard]] bool testRLOE_C16_deferredSameKeyResubmitCoalesces()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        fillRecoveryQueue(*c, 1);
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(2), 1)) return false;
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(3), 1)) return false;  // O3 deferred
        const std::uint64_t L0 = c->liveLogicalRecoveryObligationCount();
        if (L0 != 3) return false;
        const std::uint64_t coalescedBefore = c->recoveryCoalescedCount();

        for (int i = 0; i < 256; ++i)                                                 // drain queue
            if (!c->popRecoveryRequest().has_value()) return false;

        const bool accepted = c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(3), 1);
        if (!accepted) return false;                                                   // coalesced, not rejected
        if (c->liveLogicalRecoveryObligationCount() != L0) return false;               // no L increment
        if (c->recoveryCoalescedCount() != coalescedBefore + 1) return false;          // coalesce, no new id

        auto t = c->popRecoveryRequest();                                              // single transport representation
        if (!t.has_value()) return false;
        if (t->obligationId == 0) return false;
        if (c->popRecoveryRequest().has_value()) return false;                          // exactly one intent for O3
        return true;
    }

    // ────────────────────────────────────────────────────────────────────────────
    // G-4.3 Phase-I Coalesce Admission regression (D105-R23 / D27.2 / D29.2):
    //   T1 same {handle,target} -> COALESCE (ΔL=0) + id reuse; T2 same handle + diff target
    //   -> NEW; T7 terminal obligation is NOT a Live coalesce candidate -> new admission;
    //   T8 COALESCE preserves RecoveryGeneration; T10 buildSource metadata drift (same target)
    //   -> COALESCE, identity unchanged. Uses existing public API only (no production change).
    // ────────────────────────────────────────────────────────────────────────────

    // T1: same handle + same target -> COALESCE (L stays 1), existing id reused (T6).
    [[nodiscard]] bool testG43_T1_sameIdentityCoalesces()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        const convo::isr::DSPHandle h{3, 1};
        if (!c->submitRecoveryRequest(h, makeRecoverySnapshot(501), 1)) return false;
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        auto id1 = c->popRecoveryRequest();
        if (!id1.has_value() || id1->obligationId == 0) return false;
        const std::uint64_t coalescedBefore = c->recoveryCoalescedCount();
        const bool dup = c->submitRecoveryRequest(h, makeRecoverySnapshot(501), 1);  // same identity {h, target(501)}
        if (!dup) return false;
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;              // ΔL=0, no new obligation
        if (c->recoveryCoalescedCount() != coalescedBefore + 1) return false;          // COALESCE, not NEW
        auto id2 = c->popRecoveryRequest();
        if (!id2.has_value()) return false;
        return id2->obligationId == id1->obligationId;                                // T6: existing id reused
    }

    // T2: same handle + different target (different irIdentityHash) -> NEW obligation (L=2).
    [[nodiscard]] bool testG43_T2_sameHandleDifferentTarget_New()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        const convo::isr::DSPHandle h{4, 1};
        if (!c->submitRecoveryRequest(h, makeRecoverySnapshot(601), 1)) return false;
        if (!c->submitRecoveryRequest(h, makeRecoverySnapshot(602), 1)) return false; // different target
        return c->liveLogicalRecoveryObligationCount() == 2;
    }

    // T7: terminal obligation is NOT a Live coalesce candidate — same identity resubmits -> NEW (L=1).
    [[nodiscard]] bool testG43_T7_terminalThenSameIdentity_NewAdmission()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        const convo::isr::DSPHandle h{7, 1};
        if (!c->submitRecoveryRequest(h, makeRecoverySnapshot(701), 1)) return false;
        auto id = c->popRecoveryRequest();
        if (!id.has_value() || id->obligationId == 0) return false;
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        c->resolveRecoveryObligation(id->obligationId,
                                     convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Published);
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;               // terminal
        const bool resubmit = c->submitRecoveryRequest(h, makeRecoverySnapshot(701), 1);
        if (!resubmit) return false;
        return c->liveLogicalRecoveryObligationCount() == 1;                          // NEW admission, not coalesce
    }

    // T8: COALESCE preserves the obligation's RecoveryGeneration (dedicated ordinal; not regenerated).
    [[nodiscard]] bool testG43_T8_coalesceKeepsRecoveryGeneration()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        const convo::isr::DSPHandle h{8, 1};
        if (!c->submitRecoveryRequest(h, makeRecoverySnapshot(801), 1)) return false;
        auto p1 = c->popRecoveryRequest();
        if (!p1.has_value()) return false;
        const std::uint64_t g1 = p1->recoveryGeneration;
        if (g1 == 0) return false;                                                    // dedicated ordinal allocated
        const bool dup = c->submitRecoveryRequest(h, makeRecoverySnapshot(801), 1);   // COALESCE
        if (!dup) return false;
        auto p2 = c->popRecoveryRequest();
        if (!p2.has_value()) return false;
        return p2->recoveryGeneration == g1;                                          // not regenerated on COALESCE
    }

    // T10: buildSource metadata drift (same semantic target) -> COALESCE; identity {h,target} unchanged (D19.4).
    [[nodiscard]] bool testG43_T10_buildSourceMetadataDriftCoalesces()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        const convo::isr::DSPHandle h{10, 1};
        if (!c->submitRecoveryRequest(h, makeRecoverySnapshot(901), 1)) return false;
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        convo::RuntimeBuildSnapshot snapB = makeRecoverySnapshot(901);                // same rebuildFingerprint -> same target
        snapB.sampleRate = 48001.0;                                                   // snapshot-level metadata (NOT in target)
        const std::uint64_t coalescedBefore = c->recoveryCoalescedCount();
        const bool dup = c->submitRecoveryRequest(h, snapB, 1);
        return dup
            && c->liveLogicalRecoveryObligationCount() == 1                          // identity {h, target(901)} unchanged -> COALESCE
            && c->recoveryCoalescedCount() == coalescedBefore + 1;
    }

    // ────────────────────────────────────────────────────────────────────────────
    // G-4.4-P2 (D137): redrive attach → Builder wake.
    //   T-P2-1: production coordinator — the wake latch is raised ONLY by a real
    //     None→Transport/Durable attach, exactly once per attach, and cleared on consume.
    //   T-P2-2/3/4: REAL two-thread tests over the exact production wake triple
    //     (mutex + plain-bool recoveryPending predicate + notify_all) used by
    //     submitRecoveryIntent and the new runCoordinatorPhase wiring — all three
    //     signal/wait orderings deliver (state-based predicate, never event-only).
    //   T-P2-5: repeated transient failure terminates at K=5; a terminal obligation is
    //     not a redrive candidate → no wake source remains (no wake storm).
    // ────────────────────────────────────────────────────────────────────────────

    // T-P2-1: redrive attach raises the wake latch; consume clears; no-op redrive does not re-raise.
    [[nodiscard]] bool testP2_T1_redriveAttachRaisesWakeLatch()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        const convo::isr::DSPHandle h{21, 1};
        if (c->consumeRedriveWake()) return false;                          // clean start
        if (!c->submitRecoveryRequest(h, makeRecoverySnapshot(2101), 1)) return false;
        auto id = c->popRecoveryRequest();
        if (!id.has_value() || id->obligationId == 0) return false;
        c->markTransientFailure(id->obligationId);                          // delivery=None (no attach)
        if (c->consumeRedriveWake()) return false;                          // failure alone: no wake
        c->redriveDeferredRecoveryObligations();                            // None → Durable (slot free)
        if (!c->consumeRedriveWake()) return false;                         // attach success → wake
        if (c->consumeRedriveWake()) return false;                          // latch consumed
        c->redriveDeferredRecoveryObligations();                            // delivery!=None → no-op
        return !c->consumeRedriveWake();                                    // no duplicate wake
    }

    // T-P2-5: K=5 exhaustion terminates; terminal obligation yields no further wake source.
    [[nodiscard]] bool testP2_T5_terminatesAtK5NoWakeSource()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        const convo::isr::DSPHandle h{25, 1};
        if (!c->submitRecoveryRequest(h, makeRecoverySnapshot(2501), 1)) return false;
        auto id = c->popRecoveryRequest();
        if (!id.has_value() || id->obligationId == 0) return false;
        const auto obl = id->obligationId;
        const auto exhaustedBefore = c->recoveryRetryExhaustedCount();
        for (int k = 0; k < 4; ++k) {
            c->markTransientFailure(obl);                                   // None + counter++
            if (c->liveLogicalRecoveryObligationCount() != 1) return false; // stays Live (ΔL=0)
            c->redriveDeferredRecoveryObligations();                        // re-attach (durable/transport)
            if (!c->consumeRedriveWake()) return false;                     // one wake per attach
        }
        c->markTransientFailure(obl);                                       // 5th → exhaustion
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;     // ResolvedFailed terminal
        if (c->recoveryRetryExhaustedCount() != exhaustedBefore + 1) return false;
        c->redriveDeferredRecoveryObligations();                            // terminal: not a candidate
        return !c->consumeRedriveWake();                                    // no wake source remains
    }

    // ── Real-thread wake protocol — mirrors the production triple exactly:
    //    mutex + plain-bool recoveryPending (predicate) + notify_all (the submitRecoveryIntent /
    //    runCoordinatorPhase pattern). Real std::thread contention, deterministic outcome.
    //    NOTE: recoveryPending is a COALESCING "work exists" flag (production drains ALL work per
    //    wake via the pop/take loops). The harness therefore handshakes one outstanding signal at
    //    a time (awaitConsumed) — counting wakes per signal would mis-model coalescing. ──
    struct WakeProtocolHarness {
        std::mutex m;
        std::condition_variable cv;
        bool recoveryPending = false;    // plain bool under m — EXACTLY the production pattern
        int consumed = 0;
        bool waitingNow = false;
        std::condition_variable waitEntered;
        std::condition_variable progress;

        void signal() {                  // producer role (CoordinatorLoop redrive wake)
            { std::lock_guard<std::mutex> lk(m); recoveryPending = true; }
            cv.notify_all();
        }
        void runConsumer(int expected) { // consumer role (Builder wait-predicate loop)
            std::unique_lock<std::mutex> lk(m);
            while (consumed < expected) {
                waitingNow = true;
                waitEntered.notify_all();
                cv.wait(lk, [this] { return recoveryPending; });
                waitingNow = false;
                recoveryPending = false;
                ++consumed;
                progress.notify_all();
            }
        }
        void awaitWaiting() {            // handshake: consumer is provably inside cv.wait
            std::unique_lock<std::mutex> lk(m);
            waitEntered.wait(lk, [this] { return waitingNow; });
        }
        void awaitConsumed(int n) {      // handshake: consumer has observed signal #n
            std::unique_lock<std::mutex> lk(m);
            progress.wait(lk, [this, n] { return consumed >= n; });
        }
    };

    // T-P2-2: redrive-before-wait — signal lands BEFORE the consumer enters wait; the
    // state-based predicate must still deliver it (no lost wake).
    [[nodiscard]] bool testP2_T2_signalBeforeWait()
    {
        WakeProtocolHarness w;
        w.signal();                                      // attach+notify before any wait
        std::thread consumer([&] { w.runConsumer(1); }); // first predicate eval sees true
        consumer.join();
        return w.consumed == 1;
    }

    // T-P2-3: redrive-after-wait — consumer is provably inside cv.wait when the signal
    // arrives; notify_all must wake it.
    [[nodiscard]] bool testP2_T3_signalAfterWait()
    {
        WakeProtocolHarness w;
        std::thread consumer([&] { w.runConsumer(1); });
        w.awaitWaiting();                                // consumer is in wait (handshake)
        w.signal();
        consumer.join();
        return w.consumed == 1;
    }

    // T-P2-4: no lost wake across mixed orderings — 64 rounds, one outstanding signal at a
    // time (coalescing-flag semantics). Odd rounds prove the consumer is inside cv.wait
    // before the signal (wait→notify); even rounds let the signal land before wait re-entry
    // (notify→wait). Every round must be observed exactly once.
    [[nodiscard]] bool testP2_T4_noLostWakeMixedOrderings()
    {
        WakeProtocolHarness w;
        constexpr int kSignals = 64;
        std::thread consumer([&] { w.runConsumer(kSignals); });
        for (int i = 1; i <= kSignals; ++i) {
            if (i % 2 == 1) w.awaitWaiting();   // signal while provably waiting
            w.signal();                          // may land before wait re-entry (even i)
            w.awaitConsumed(i);                  // one outstanding — no coalescing loss
        }
        consumer.join();
        return w.consumed == kSignals;
    }

    // ────────────────────────────────────────────────────────────────────────────
    // G-4.4-P3 (D139): delivery uniqueness — same-holder repair in redrive.
    //   Window (D136-B): settle(true) re-arms DurablePending(O) while markTransientFailure sets
    //   delivery=None. Pre-P3, redrive then attached TRANSPORT → O in durable slot AND transport
    //   queue simultaneously. Post-P3, redrive re-syncs delivery=Durable (metadata repair, ΔL=0,
    //   no new entity) and different-holder fallback is unchanged (C13).
    // ────────────────────────────────────────────────────────────────────────────

    // Open the D136-B window: O Live, durable slot holds O (DurablePending), delivery==None.
    // Leaves obligation counter at 2 (window creation consumes two transient failures).
    [[nodiscard]] bool openDurableWindow(convo::isr::RuntimeIntentCoordinator& c,
                                         convo::isr::DSPHandle h, std::uint64_t target,
                                         std::uint64_t& oblOut)
    {
        if (!c.submitRecoveryRequest(h, makeRecoverySnapshot(target), 1)) return false;
        auto id = c.popRecoveryRequest();
        if (!id.has_value() || id->obligationId == 0) return false;
        c.markTransientFailure(id->obligationId);                     // Transport→None
        c.redriveDeferredRecoveryObligations();                       // free slot → Durable attach
        (void)c.consumeRedriveWake();
        auto taken = c.takePendingRecoveryAdmission();                // DurablePending→Building
        if (!taken.has_value() || taken->obligationId != id->obligationId) return false;
        c.settlePendingRecoveryAdmission(true);                       // Building→DurablePending
        c.markTransientFailure(id->obligationId);                     // Durable→None  ⟹ window
        oblOut = id->obligationId;
        return c.hasPendingRecoveryAdmission();                       // durable representation intact
    }

    // T-P3-1: same-holder — redrive must NOT attach transport; re-syncs delivery=Durable + wakes.
    [[nodiscard]] bool testP3_T1_sameHolderRepairsNoTransport()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        std::uint64_t obl = 0;
        if (!openDurableWindow(*c, convo::isr::DSPHandle{31, 1}, 3101, obl)) return false;
        const auto intentsBefore = c->getPendingIntentCount();
        c->redriveDeferredRecoveryObligations();                      // repair path
        if (c->getPendingIntentCount() != intentsBefore) return false; // no new transport entry
        if (!c->consumeRedriveWake()) return false;                   // repair wakes (Builder may idle)
        if (c->popRecoveryRequest().has_value()) return false;        // no transport representation
        auto d = c->takePendingRecoveryAdmission();                   // durable representation intact
        return d.has_value() && d->obligationId == obl;
    }

    // T-P3-2: different-holder — durable busy with O1, redrive(O2) keeps C13 transport fallback.
    [[nodiscard]] bool testP3_T2_differentHolderFallsBackToTransport()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        std::uint64_t obl1 = 0;
        if (!openDurableWindow(*c, convo::isr::DSPHandle{41, 1}, 4101, obl1)) return false;
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle{42, 1}, makeRecoverySnapshot(4201), 1)) return false;
        auto id2 = c->popRecoveryRequest();
        if (!id2.has_value() || id2->obligationId == 0 || id2->obligationId == obl1) return false;
        c->markTransientFailure(id2->obligationId);                   // O2 → None
        (void)c->consumeRedriveWake();                                // clear opportunistic-redrive latch
        const auto intentsBefore = c->getPendingIntentCount();
        c->redriveDeferredRecoveryObligations();                      // O1 repair + O2 transport
        if (c->getPendingIntentCount() != intentsBefore + 1) return false; // exactly one new entry (O2)
        if (!c->consumeRedriveWake()) return false;
        auto got = c->popRecoveryRequest();
        if (!got.has_value() || got->obligationId != id2->obligationId) return false;
        auto d = c->takePendingRecoveryAdmission();
        return d.has_value() && d->obligationId == obl1;              // O1 durable untouched
    }

    // T-P3-3: double-representation invariant — after repair, ¬(Transport(O) ∧ Durable(O)).
    [[nodiscard]] bool testP3_T3_noDoubleRepresentationDirect()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        std::uint64_t obl = 0;
        if (!openDurableWindow(*c, convo::isr::DSPHandle{33, 1}, 3301, obl)) return false;
        c->redriveDeferredRecoveryObligations();                      // repair
        (void)c->consumeRedriveWake();
        auto transport = c->popRecoveryRequest();                     // must not exist
        auto durable = c->takePendingRecoveryAdmission();             // must exist
        return !transport.has_value() && durable.has_value() && durable->obligationId == obl;
    }

    // T-P3-4: repeated redrive — first repairs (wake), later ones skip (delivery=Durable), no growth.
    [[nodiscard]] bool testP3_T4_repeatedRedriveNoGrowth()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        std::uint64_t obl = 0;
        if (!openDurableWindow(*c, convo::isr::DSPHandle{34, 1}, 3401, obl)) return false;
        const auto intentsBefore = c->getPendingIntentCount();
        c->redriveDeferredRecoveryObligations();
        if (!c->consumeRedriveWake()) return false;                   // first repair wakes
        c->redriveDeferredRecoveryObligations();
        if (c->consumeRedriveWake()) return false;                    // skip: delivery!=None
        c->redriveDeferredRecoveryObligations();
        if (c->consumeRedriveWake()) return false;
        if (c->getPendingIntentCount() != intentsBefore) return false;
        if (c->popRecoveryRequest().has_value()) return false;
        auto d = c->takePendingRecoveryAdmission();
        return d.has_value() && d->obligationId == obl;
    }

    // T-P3-5: failure→redrive cycles — XOR (durable-only) every cycle; K=5 exhaustion ends it.
    [[nodiscard]] bool testP3_T5_failureRedriveCycleXor()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        std::uint64_t obl = 0;
        if (!openDurableWindow(*c, convo::isr::DSPHandle{35, 1}, 3501, obl)) return false; // count=2
        const auto exhaustedBefore = c->recoveryRetryExhaustedCount();
        for (int cycle = 0; cycle < 3; ++cycle) {
            c->redriveDeferredRecoveryObligations();                  // repair → Durable
            if (!c->consumeRedriveWake()) return false;
            auto taken = c->takePendingRecoveryAdmission();
            if (!taken.has_value() || taken->obligationId != obl) return false;
            if (c->popRecoveryRequest().has_value()) return false;    // XOR: no transport ever
            c->settlePendingRecoveryAdmission(true);                  // fail → DurablePending
            c->markTransientFailure(obl);                             // count 3,4,5 → terminal
        }
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != exhaustedBefore + 1) return false;
        c->redriveDeferredRecoveryObligations();                      // terminal: no candidate
        return !c->consumeRedriveWake();
    }

    // T-P3-6: P1/P2 regression — free-slot durable attach path unchanged (P2 latch contract holds).
    [[nodiscard]] bool testP3_T6_freeSlotAttachAndP2Regression()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        const convo::isr::DSPHandle h{36, 1};
        if (!c->submitRecoveryRequest(h, makeRecoverySnapshot(3601), 1)) return false;
        auto id = c->popRecoveryRequest();
        if (!id.has_value()) return false;
        c->markTransientFailure(id->obligationId);                    // None, slot free
        c->redriveDeferredRecoveryObligations();                      // free → durable attach (W6)
        if (!c->consumeRedriveWake()) return false;                   // P2 contract intact
        auto d = c->takePendingRecoveryAdmission();
        if (!d.has_value() || d->obligationId != id->obligationId) return false;
        if (c->popRecoveryRequest().has_value()) return false;        // exactly one representation
        c->settlePendingRecoveryAdmission(false);                     // success clear
        return !c->hasPendingRecoveryAdmission();
    }

    // ────────────────────────────────────────────────────────────────────────────
    // D146 (P4 Phase 2 / I-HS2): atomic-state CAS protocol + single attach primitive.
    //   S-1 take CAS lease exclusive / S-2 settle(true) re-take / S-3 settle(false) reset /
    //   S-4 same-oblId DurablePending no-op (payload unchanged) /
    //   S-5 same-oblId Building no-op — D144 Case C regression (最重要) /
    //   S-6 different-oblId Building defers, owner intact / S-7 discard resets atomically.
    // ────────────────────────────────────────────────────────────────────────────

    // helper: attach O to the durable slot via the redrive path (submit→pop→mark→redrive).
    [[nodiscard]] bool attachDurableViaRedrive(convo::isr::RuntimeIntentCoordinator& c,
                                               convo::isr::DSPHandle h, std::uint64_t target,
                                               std::uint64_t& oblOut)
    {
        if (!c.submitRecoveryRequest(h, makeRecoverySnapshot(target), 1)) return false;
        auto id = c.popRecoveryRequest();
        if (!id.has_value() || id->obligationId == 0) return false;
        c.markTransientFailure(id->obligationId);                 // Transport→None
        c.redriveDeferredRecoveryObligations();                   // free slot → Attached
        (void)c.consumeRedriveWake();
        oblOut = id->obligationId;
        return c.hasPendingRecoveryAdmission();
    }

    // S-1: take CAS = lease; payload correct; second take fails while Building.
    [[nodiscard]] bool testP4_S1_takeCASLeaseExclusive()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        std::uint64_t obl = 0;
        if (!attachDurableViaRedrive(*c, convo::isr::DSPHandle{61, 1}, 6101, obl)) return false;
        auto t1 = c->takePendingRecoveryAdmission();
        if (!t1.has_value() || t1->obligationId != obl) return false;
        if (t1->buildSource.rebuildFingerprint.irIdentityHash != 6101) return false;   // payload correct
        return !c->takePendingRecoveryAdmission().has_value();                          // double take fails
    }

    // S-2: settle(true) CAS(Building→DurablePending) — payload preserved, re-take possible.
    [[nodiscard]] bool testP4_S2_settleRetryPreservesPayload()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        std::uint64_t obl = 0;
        if (!attachDurableViaRedrive(*c, convo::isr::DSPHandle{62, 1}, 6201, obl)) return false;
        auto t1 = c->takePendingRecoveryAdmission();
        if (!t1.has_value()) return false;
        c->settlePendingRecoveryAdmission(true);
        if (!c->hasPendingRecoveryAdmission()) return false;
        auto t2 = c->takePendingRecoveryAdmission();
        return t2.has_value() && t2->obligationId == obl
            && t2->buildSource.rebuildFingerprint.irIdentityHash == 6201;
    }

    // S-3: settle(false) — payload reset, state NoAdmission, predicate false.
    [[nodiscard]] bool testP4_S3_settleSuccessClears()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        std::uint64_t obl = 0;
        if (!attachDurableViaRedrive(*c, convo::isr::DSPHandle{63, 1}, 6301, obl)) return false;
        if (!c->takePendingRecoveryAdmission().has_value()) return false;
        c->settlePendingRecoveryAdmission(false);
        if (c->takePendingRecoveryAdmission().has_value()) return false;
        return !c->hasPendingRecoveryAdmission();
    }

    // S-4: same oblId + DurablePending → submit durable path is a NO-OP (payload NOT overwritten).
    [[nodiscard]] bool testP4_S4_sameOblIdDurablePendingNoOp()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        for (int i = 0; i < 256; ++i)   // fill transport with a different obligation so submits take the durable path
            if (!c->submitRecoveryRequest(convo::isr::DSPHandle{64, 1}, makeRecoverySnapshot(6401), 1)) return false;
        const convo::isr::DSPHandle h{65, 1};
        if (!c->submitRecoveryRequest(h, makeRecoverySnapshot(6501), 1)) return false;   // O → Attached
        auto drifted = makeRecoverySnapshot(6501);
        drifted.sampleRate = 48001.0;   // snapshot-level metadata only (same semantic target)
        if (!c->submitRecoveryRequest(h, drifted, 1)) return false;                       // → AlreadyRepresented (true)
        auto d = c->takePendingRecoveryAdmission();
        if (!d.has_value()) return false;
        return d->buildSource.sampleRate == 48000.0;   // payload untouched by the second submit
    }

    // S-5 (最重要 / D144 Case C regression): same oblId + Building → no-op; lease remains Building.
    [[nodiscard]] bool testP4_S5_sameOblIdBuildingNoOverwrite()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        for (int i = 0; i < 256; ++i)
            if (!c->submitRecoveryRequest(convo::isr::DSPHandle{66, 1}, makeRecoverySnapshot(6601), 1)) return false;
        const convo::isr::DSPHandle h{67, 1};
        if (!c->submitRecoveryRequest(h, makeRecoverySnapshot(6701), 1)) return false;   // O attach
        auto taken = c->takePendingRecoveryAdmission();                                   // Building (lease)
        if (!taken.has_value() || taken->obligationId == 0) return false;
        auto drifted = makeRecoverySnapshot(6701);
        drifted.sampleRate = 48001.0;
        if (!c->submitRecoveryRequest(h, drifted, 1)) return false;                       // Case C path → must be no-op
        if (c->takePendingRecoveryAdmission().has_value()) return false;                  // still Building (lease intact)
        c->settlePendingRecoveryAdmission(true);                                          // Building→DurablePending
        auto d = c->takePendingRecoveryAdmission();
        if (!d.has_value() || d->obligationId != taken->obligationId) return false;
        return d->buildSource.sampleRate == 48000.0;                                      // payload NEVER overwritten during lease
    }

    // S-6: different oblId + Building → defer (no clobber); owner's payload/lease intact.
    [[nodiscard]] bool testP4_S6_differentOblIdBuildingDefers()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        for (int i = 0; i < 256; ++i)
            if (!c->submitRecoveryRequest(convo::isr::DSPHandle{68, 1}, makeRecoverySnapshot(6801), 1)) return false;
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle{69, 1}, makeRecoverySnapshot(6901), 1)) return false;  // O1 attach
        auto t = c->takePendingRecoveryAdmission();                                        // O1 Building
        if (!t.has_value()) return false;
        const auto deferredBefore = c->recoveryRetryDeferredCount();
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle{70, 1}, makeRecoverySnapshot(7001), 1)) return false;  // O2 → defer
        if (c->recoveryRetryDeferredCount() != deferredBefore + 1) return false;
        c->settlePendingRecoveryAdmission(true);                                           // O1 lease returned
        auto d = c->takePendingRecoveryAdmission();
        return d.has_value() && d->obligationId == t->obligationId;                        // O1 remains owner
    }

    // S-7: shutdown discard (post-join single-thread) resets payload + state atomically.
    [[nodiscard]] bool testP4_S7_discardResetsAtomically()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        std::uint64_t obl = 0;
        if (!attachDurableViaRedrive(*c, convo::isr::DSPHandle{71, 1}, 7101, obl)) return false;
        const auto sdBefore = c->recoveryShutdownDiscardCount();
        c->discardPendingRecoveryAdmission();
        if (c->recoveryShutdownDiscardCount() != sdBefore + 1) return false;
        if (c->takePendingRecoveryAdmission().has_value()) return false;
        return !c->hasPendingRecoveryAdmission();
    }

    // ────────────────────────────────────────────────────────────────────────────
    // D105-R13: structural assertion — isFullyDrained() must require liveCount()==0.
    //   These pin down the exact false-positive R13 closes (a residual Live obligation with
    //   drained transport/durable/counters is NOT "drained"), and that shutdown drain + the
    //   no-resurrection-after-discard ordering hold. No D105-R5-10 behavior is altered.
    // ────────────────────────────────────────────────────────────────────────────

    // T-R13-1: a Live obligation whose transport intent has been consumed (push then pop ⇒
    //   queue empty, pendingIntentCount_ back to 0, durable clear) must NOT be reported drained.
    //   This FAILS without the R13 assertion (pre-R13 false-positive) and PASSES with it.
    [[nodiscard]] bool testR13_liveObligationWithDrainedTransportIsNotFullyDrained()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(1), 1)) return false;
        if (!c->popRecoveryRequest().has_value()) return false;          // transport consumed
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;  // still Live
        return !c->isFullyDrained();                                     // R13: liveCount>0 ⇒ not drained
    }

    // T-R13-2: shutdown + discard must terminalize every Live obligation to 0 and then drain structurally.
    [[nodiscard]] bool testR13_discardTerminalizesAllAndDrains()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(1), 1)) return false;
        if (!c->popRecoveryRequest().has_value()) return false;
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        if (c->isFullyDrained()) return false;                           // not drained yet (L==1)
        c->requestShutdown();                                            // close admission (no new +1)
        c->discardRecoveryRequestsOnShutdown();                          // terminalize all Live ⇒ 0
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        return c->isFullyDrained();                                      // now structurally drained
    }

    // T-R13-3 (R5-10 regression): a DEFERRED obligation (delivery==None) must not be mistaken as
    //   "already delivered/drained", and must be terminalized by shutdown discard (not abandoned).
    [[nodiscard]] bool testR13_deferredNoneObligationNotAbandonedAtShutdown()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        fillRecoveryQueue(*c, 1);                                        // O1: transport queue full (256)
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(2), 1)) return false; // O2 durable
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(3), 1)) return false; // O3 deferred (None)
        if (c->liveLogicalRecoveryObligationCount() != 3) return false;
        if (c->recoveryRetryDeferredCount() < 1) return false;         // O3 did defer (None)
        // drain transport (O1) + consume durable (O2) so residual Live obligations remain.
        for (int i = 0; i < 256; ++i)
            if (!c->popRecoveryRequest().has_value()) return false;
        if (auto dur = c->takePendingRecoveryAdmission())
            c->settlePendingRecoveryAdmission(false);                    // durable slot clear, O2 still Live
        if (c->liveLogicalRecoveryObligationCount() != 3) return false;  // none terminalized yet (incl. O3 None)
        if (c->isFullyDrained()) return false;                          // R12 false-positive pre-check; R13 rejects (L==3)
        c->requestShutdown();
        c->discardRecoveryRequestsOnShutdown();                          // must close the None obligation too
        if (c->liveLogicalRecoveryObligationCount() != 0) return false; // incl. deferred O3 ⇒ 0
        return c->isFullyDrained();
    }

    // T-R13-4: after shutdown+discard, no new obligation can be admitted (submit rejected ⇒ liveCount stuck at 0).
    [[nodiscard]] bool testR13_noNewAdmissionAfterShutdownDiscard()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(1), 1)) return false;
        if (!c->popRecoveryRequest().has_value()) return false;
        c->requestShutdown();
        c->discardRecoveryRequestsOnShutdown();
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (!c->isFullyDrained()) return false;
        if (c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(2), 1)) return false; // gated => rejected
        return c->liveLogicalRecoveryObligationCount() == 0 && c->isFullyDrained();
    }

    // =========================================================================
    // D105-R18: Retry-preserving obligation semantics (production-layer tests)
    //   These tests exercise markTransientFailure directly (the new adjudication
    //   authority). C8 (table-level Failed arm) is preserved unchanged.
    //   The K value is kMaxObligationConsecutiveFailures=5 (段階10 J1=A: 初回 1 + retry 最大 4
    //   = 最大 5 attempt). The Builder-local kMaxRecoveryConsecutiveFailures=4 in
    //   AudioEngine.RebuildDispatch.cpp is a SEPARATE counter (spin guard) and stays 4.
    // =========================================================================

    // T-R18-1: transient build failure → obligation stays Live (ΔL=0), counter=1.
    //   The single −1 producer at this code path is removed; transient failure
    //   increments the obligation-level retry counter and resets delivery=None.
    [[nodiscard]] bool testR18_T1_transientBuildFailureKeepsLive()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 1);
        if (!id) return false;
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        // Simulate a transient build failure at the Orchestrator site.
        c->markTransientFailure(*id);
        // ΔL = 0; obligation remains Live.
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        // No Failed terminal was emitted.
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        // recoveryObligationShutdownDiscardCount must NOT be bumped (this is not ShutdownDiscard).
        if (c->recoveryObligationShutdownDiscardCount() != 0) return false;
        // The obligation's id is still accepted by submitRecoveryRequest coalesce.
        // Note: coalesce may return true with no new push when delivery was None
        // and redrive already re-attached the obligation (R5-10 §2 wasDeferredBefore path).
        const bool coalesced = c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(1), 1);
        if (!coalesced) return false;
        // After coalesce, the obligation is still Live; liveCount == 1 (ΔL == 0).
        return c->liveLogicalRecoveryObligationCount() == 1;
    }

    // T-R18-2: transient publish failure → obligation stays Live (ΔL=0), counter=1.
    [[nodiscard]] bool testR18_T2_transientPublishFailureKeepsLive()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 2);
        if (!id) return false;
        c->markTransientFailure(*id);
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        // After markTransientFailure, delivery==None; a fresh attempt coalesces back.
        // Note: same caveat as T-R18-1: coalesce may return true with no push.
        const bool coalesced = c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(2), 1);
        if (!coalesced) return false;
        return c->liveLogicalRecoveryObligationCount() == 1;
    }

    // T-R18-3: after markTransientFailure, the obligation's delivery is forced to None,
    //   so redriveDeferredRecoveryObligations can re-attach delivery and the obligation
    //   reaches a Builder-consumable state again.
    [[nodiscard]] bool testR18_T3_deliveryResetToNone()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 3);
        if (!id) return false;
        // The obligation is Live with delivery=Transport (popped by submitAndGetId).
        c->markTransientFailure(*id);
        // delivery must be None (P-B) — obligation is now redrive-eligible.
        // The redrive will prefer the durable slot if free; the obligation is now
        // re-deliverable to a Builder via takePendingRecoveryAdmission.
        c->redriveDeferredRecoveryObligations();
        if (c->recoveryRetryRedriveCount() < 1) return false;
        // The obligation should now be in a Builder-consumable state. Either:
        //   - durable slot is free → redrive went to durable (preferred path)
        //   - transport queue has space → redrive went to transport
        // Verify the obligation id is recoverable from the durable slot or transport.
        auto durable = c->takePendingRecoveryAdmission();
        if (durable.has_value()) {
            return durable->obligationId == *id;
        }
        // Else check transport.
        auto pop = c->popRecoveryRequest();
        if (!pop.has_value()) return false;
        return pop->obligationId == *id;
    }

    // T-R18-4: same id is preserved across markTransientFailure → re-submit.
    //   The obligation must coalesce (findByKey matches Live) and not re-allocate id.
    [[nodiscard]] bool testR18_T4_sameIdAcrossFailure()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id1 = submitAndGetId(*c, convo::isr::DSPHandle::null(), 4);
        if (!id1) return false;
        c->markTransientFailure(*id1);
        // Re-submit with the same identity; must coalesce, id preserved.
        // Note: when delivery==None at coalesce time, the redrive inside
        // submitRecoveryRequest (cpp:847) may already have re-attached delivery
        // to durable, so the early-return in the coalesce branch fires and no
        // transport push occurs. We then redrive to put the obligation back
        // on a delivery representation and verify the id is preserved.
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(4), 1)) return false;
        c->redriveDeferredRecoveryObligations();
        // The obligation should now be in a delivery representation (durable preferred).
        auto durable = c->takePendingRecoveryAdmission();
        if (durable.has_value()) {
            return durable->obligationId == *id1;
        }
        // Else check transport.
        auto pop = c->popRecoveryRequest();
        if (!pop.has_value()) return false;
        return pop->obligationId == *id1;
    }

    // T-R18-5: K consecutive failures increment the counter and K-th forces terminal.
    [[nodiscard]] bool testR18_T5_repeatedFailureCountAndExhaustion()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 5);
        if (!id) return false;
        // K-1 = 4 transient failures: obligation stays Live.
        for (int i = 0; i < 4; ++i) {
            c->markTransientFailure(*id);
            if (c->liveLogicalRecoveryObligationCount() != 1) return false;
            if (c->recoveryRetryExhaustedCount() != 0) return false;
        }
        // 5th failure (K-th) triggers exhaustion.
        c->markTransientFailure(*id);
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != 1) return false;
        // Failed is not ShutdownDiscarded.
        if (c->recoveryObligationShutdownDiscardCount() != 0) return false;
        return true;
    }

    // T-R18-6: successful publish after retries → exactly one −1, counter reset to 0.
    [[nodiscard]] bool testR18_T6_successAfterRetriesExactlyOnce()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 6);
        if (!id) return false;
        // 2 transient failures (counter reaches 2).
        c->markTransientFailure(*id);
        c->markTransientFailure(*id);
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        // Successful publish terminalizes.
        c->resolveRecoveryObligation(*id,
            convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Published);
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        // No exhaustion was emitted.
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        return true;
    }

    // T-R18-7: shutdown during failed/deferred recovery → ShutdownDiscarded, not Failed.
    [[nodiscard]] bool testR18_T7_shutdownDuringDeferredRetry()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 7);
        if (!id) return false;
        c->markTransientFailure(*id);
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        c->requestShutdown();
        c->discardRecoveryRequestsOnShutdown();
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryObligationShutdownDiscardCount() != 1) return false;
        // No exhaustion (Failed) emitted; the obligation was terminalized by ShutdownDiscarded.
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        return true;
    }

    // T-R18-8: stale (RejectedStaleGeneration) after retries → ResolvedStaleSuperseded, not Failed.
    [[nodiscard]] bool testR18_T8_staleAfterRetries()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 8);
        if (!id) return false;
        c->markTransientFailure(*id);
        c->markTransientFailure(*id);
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        c->resolveRecoveryObligation(*id,
            convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::StaleSuperseded);
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        if (c->recoveryObligationShutdownDiscardCount() != 0) return false;
        return true;
    }

    // T-R18-9: transport-resident stranded case is repaired (R16-3 / R16-4 P-B).
    [[nodiscard]] bool testR18_T9_strandedTransportRepaired()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        fillRecoveryQueue(*c, 1);  // O1: 256 entries in transport
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(2), 1)) return false; // O2 durable
        if (!c->submitRecoveryRequest(convo::isr::DSPHandle::null(), makeRecoverySnapshot(3), 1)) return false; // O3 deferred
        // Pop one entry of O1 from the transport queue to capture its id.
        auto first = c->popRecoveryRequest();
        if (!first.has_value()) return false;
        const std::uint64_t strandedId = first->obligationId;
        // Simulate publish failure of O1's intent: markTransientFailure.
        c->markTransientFailure(strandedId);
        if (c->liveLogicalRecoveryObligationCount() != 3) return false;
        // delivery must now be None; redrive picks it up.
        c->redriveDeferredRecoveryObligations();
        if (c->recoveryRetryRedriveCount() < 1) return false;
        return true;
    }

    // T-R18-10: pressure (RejectedPressure → Retry) regression unchanged.
    //   Calling resolveRecoveryObligation(id, Retry) must keep the obligation Live
    //   (ΔL=0). This is the existing R5-9 MUST-2 contract; the test asserts it
    //   survives R18's resolve() refactor (switch with Failed arm retained).
    [[nodiscard]] bool testR18_T10_pressureRetryUnchanged()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 10);
        if (!id) return false;
        const std::uint64_t L0 = c->liveLogicalRecoveryObligationCount();
        c->resolveRecoveryObligation(*id,
            convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Retry);
        if (c->liveLogicalRecoveryObligationCount() != L0) return false;
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        return true;
    }

    // T-R18-11: markTransientFailure on a non-Live or unknown id is a no-op.
    //   Idempotency: stale, terminalized, or unknown ids must not throw and must
    //   not produce any −1.
    [[nodiscard]] bool testR18_T11_markTransientFailureIdempotent()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        // unknown id
        c->markTransientFailure(0xDEADBEEFu);
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        // id=0 short-circuit
        c->markTransientFailure(0);
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        // admit + resolve to terminal, then call markTransientFailure on the terminalized id
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 11);
        if (!id) return false;
        c->resolveRecoveryObligation(*id,
            convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Published);
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        c->markTransientFailure(*id);  // post-terminal: no-op
        return c->liveLogicalRecoveryObligationCount() == 0
            && c->recoveryRetryExhaustedCount() == 0;
    }

    // T-R18-12: counter is reset to 0 on slot reuse (tryInsert).
    //   After exhaustion, the slot is freed; a new obligation for a different
    //   identity gets a new id and the counter must be 0 on the new obligation
    //   (no carryover from the exhausted slot).
    [[nodiscard]] bool testR18_T12_counterResetOnSlotReuse()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id1 = submitAndGetId(*c, convo::isr::DSPHandle::null(), 12);
        if (!id1) return false;
        // Exhaust the obligation (5 calls = K).
        for (int i = 0; i < 5; ++i) c->markTransientFailure(*id1);
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != 1) return false;
        // Fresh obligation for a *different* identity reuses the freed slot.
        auto id2 = submitAndGetId(*c, convo::isr::DSPHandle::null(), 13);
        if (!id2) return false;
        if (*id2 == *id1) return false;  // new id (findByKey matches terminal ⇒ not Live ⇒ no coalesce)
        // The new obligation is Live with counter=0 (tryInsert reset).
        c->markTransientFailure(*id2);
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        // No exhaustion (counter=1, not yet 5).
        if (c->recoveryRetryExhaustedCount() != 1) return false;  // unchanged
        return true;
    }

    // =========================================================================
    // D105-R20: RejectedNotFinalized Retry Centralization / Single-Count Repair
    //   These tests verify that:
    //   - markTransientFailure is called exactly once per failure event.
    //   - The orchestration (A/B in trySubmitImpl + D in :389) is unified via
    //     the centralized :389 switch case.
    //   - The 1:1 call ratio is preserved across all transient-failure paths.
    // =========================================================================

    // T-R20-1: admission rejection retry preservation.
    //   Simulates the path-D scenario: obligation Live + delivery=Transport.
    //   After admission rejection + centralized markTransientFailure:
    //   - Live (ΔL=0)
    //   - counter+1
    //   - delivery=None
    [[nodiscard]] bool testR20_T1_admissionRejectionRetryPreservation()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 1);
        if (!id) return false;
        const std::uint64_t L0 = c->liveLogicalRecoveryObligationCount();
        if (L0 != 1) return false;
        // Before: counter=0, delivery=Transport (popped by submitAndGetId).
        // The markTransientFailure call simulates the centralized :389 dispatch.
        c->markTransientFailure(*id);
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        // Delivery is now None (P-B repair); redrive is eligible.
        c->redriveDeferredRecoveryObligations();
        if (c->recoveryRetryRedriveCount() < 1) return false;
        return true;
    }

    // T-R20-2: admission rejection redrive preserves the same obligationId.
    //   Verifies the full chain: markTransientFailure → delivery=None → redrive
    //   → obligation is re-attached to a delivery representation → same id.
    [[nodiscard]] bool testR20_T2_admissionRejectionRedriveSameId()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 2);
        if (!id) return false;
        c->markTransientFailure(*id);   // simulates centralized :389 dispatch
        c->redriveDeferredRecoveryObligations();
        // The obligation should now be in a delivery representation.
        auto durable = c->takePendingRecoveryAdmission();
        if (durable.has_value()) {
            return durable->obligationId == *id;
        }
        auto pop = c->popRecoveryRequest();
        if (!pop.has_value()) return false;
        return pop->obligationId == *id;
    }

    // T-R20-3: exactly-once failure counting.
    //   After R20, each call to markTransientFailure increments the counter by
    //   exactly 1. Calling markTransientFailure once produces counter=1 (not 0→2).
    //   Four calls produce counter=4 (still Live); the 5th produces exhaustion.
    [[nodiscard]] bool testR20_T3_exactlyOnceFailureCounting()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 3);
        if (!id) return false;
        // Single call → counter increments by 1, not 2.
        c->markTransientFailure(*id);
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        // 3 calls total → still Live (counter 3 < 5).
        c->markTransientFailure(*id);
        c->markTransientFailure(*id);
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        // 4th call → still Live (boundary: K-1 does NOT terminate).
        c->markTransientFailure(*id);
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        // 5th call → exhaustion → ResolvedFailed.
        c->markTransientFailure(*id);
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != 1) return false;
        return true;
    }

    // T-R20-4: ResolvedFailed production reachability — `resolveRecoveryObligation(_, Failed)`
    //   must have 0 production callers after R20.
    //   This test simulates the production flow: an obligation is submitted,
    //   markTransientFailure is called (simulating any of A/B/D's centralized
    //   handling), and we verify the obligation reaches ResolvedFailed only via
    //   the exhaustion path (counter >= K) — never via a direct
    //   resolveRecoveryObligation(Failed) call.
    [[nodiscard]] bool testR20_T4_resolvedFailedOnlyViaExhaustion()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 4);
        if (!id) return false;
        // 1 transient failure: counter=1, Live, no Failed.
        c->markTransientFailure(*id);
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        // The recoveryRetryExhaustedCount is the only "Failed" telemetry.
        // If it is 0, no ResolvedFailed was emitted.
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        // To reach ResolvedFailed in production, the obligation must exhaust:
        for (int i = 0; i < 4; ++i) c->markTransientFailure(*id);
        // Now counter=5 (K) → ResolvedFailed; recoveryRetryExhaustedCount==1.
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != 1) return false;
        return true;
    }

    // =========================================================================
    // D105-R21: I4 Contract Amendment — RetryExhaustion & conservation equation
    //   These tests re-use the R18/R20 public API to assert the I4 contract
    //   properties that R21 formalizes:
    //   - T-R21-1: liveOwnershipCount + successCount + supersededCount
    //              + shutdownDiscardCount + retryExhaustedCount
    //              == admittedLogicalObligationCount
    //   - T-R21-2: 3 transient failures → Live (ΔL=0, counter=3, no exhaustion)
    //   - T-R21-3: 5th failure → ResolvedFailed; recoveryRetryExhaustedCount==1
    //   (T-R21-3 is a fresh assert that the conservation increment of
    //    retryExhaustedCount matches the equation. It exercises one of the
    //    4 disjoint terminal paths.)
    // =========================================================================

    // T-R21-1: conservation equation with retryExhaustedCount.
    //   After:
    //     - 1 Published terminal (resolves to ResolvedSuccess)
    //     - 1 StaleSuperseded terminal
    //     - 1 ShutdownDiscarded terminal (via shutdown path)
    //     - 1 RetryExhausted terminal (via markTransientFailure K=5)
    //   The equation live + 4 terminals = admitted (=4) must hold.
    [[nodiscard]] bool testR21_T1_conservationEquation()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        // Terminal 1: RetryExhaustion (counter==K).
        auto id1 = submitAndGetId(*c, convo::isr::DSPHandle::null(), 11);
        if (!id1) return false;
        for (int i = 0; i < 5; ++i) c->markTransientFailure(*id1);
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != 1) return false;
        // Terminal 2: Published.
        auto id2 = submitAndGetId(*c, convo::isr::DSPHandle::null(), 22);
        if (!id2) return false;
        c->resolveRecoveryObligation(*id2,
            convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Published);
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        // Terminal 3: StaleSuperseded.
        auto id3 = submitAndGetId(*c, convo::isr::DSPHandle::null(), 33);
        if (!id3) return false;
        c->resolveRecoveryObligation(*id3,
            convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::StaleSuperseded);
        // Terminal 4: ShutdownDiscarded (via shutdown path).
        auto id4 = submitAndGetId(*c, convo::isr::DSPHandle::null(), 44);
        if (!id4) return false;
        c->requestShutdown();
        c->discardRecoveryRequestsOnShutdown();
        // Conservation check: 4 terminal, 0 live, 4 admitted.
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != 1) return false;
        if (c->recoveryObligationShutdownDiscardCount() != 1) return false;
        return true;
    }

    // T-R21-2: transient failure is non-terminal.
    //   3 calls to markTransientFailure: Live (ΔL=0), counter=3, no Failed.
    [[nodiscard]] bool testR21_T2_transientFailureIsNonTerminal()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 1);
        if (!id) return false;
        const std::uint64_t L0 = c->liveLogicalRecoveryObligationCount();
        if (L0 != 1) return false;
        // 3 transient failures: obligation must stay Live (ΔL=0 each call).
        for (int i = 0; i < 3; ++i) {
            c->markTransientFailure(*id);
            if (c->liveLogicalRecoveryObligationCount() != 1) return false;  // ΔL = 0
        }
        // 3 failures but no exhaustion (counter < K=5).
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        return true;
    }

    // T-R21-3: exhaustion only via K.
    //   5th call → ResolvedFailed; recoveryRetryExhaustedCount==1.
    [[nodiscard]] bool testR21_T3_exhaustionOnlyViaK()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 1);
        if (!id) return false;
        for (int i = 0; i < 4; ++i) c->markTransientFailure(*id);
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        // 5th call: counter == K == 5 → exhaustion.
        c->markTransientFailure(*id);
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != 1) return false;
        return true;
    }

    // =========================================================================
    // D152-R1 §10.2 (T3c): lifecycle-word regression tests NT-1..NT-5.
    //   These exercise the SPLIT primitives directly (postRecoveryFailureSignal /
    //   adjudicateRecoveryFailureSignals) — the TEST-ONLY markTransientFailure wrapper is
    //   NOT used here, so the transport/adjudication boundary itself is under test.
    // =========================================================================

    // NT-1: postSignal alone increments pending ONLY (delivery/state/adjudicated unchanged).
    [[nodiscard]] bool testT3c_NT1_postSignalOnlyTouchesPending()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 1);
        if (!id) return false;
        c->postRecoveryFailureSignal(*id);
        const auto w = c->peekLifecycleForTest(*id);
        if (!w) return false;
        if (w->pending != 1) return false;
        if (w->adjudicated != 0) return false;
        if (w->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::Live)) return false;
        if (w->delivery != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationDeliveryState::Transport)) return false;
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        return true;
    }

    // NT-2: adjudicate drains pending into adjudicated + delivery=None in ONE transition.
    [[nodiscard]] bool testT3c_NT2_batchDrainSingleTransition()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 2);
        if (!id) return false;
        c->postRecoveryFailureSignal(*id);
        c->postRecoveryFailureSignal(*id);
        c->postRecoveryFailureSignal(*id);
        c->adjudicateRecoveryFailureSignals();
        const auto w = c->peekLifecycleForTest(*id);
        if (!w) return false;
        if (w->pending != 0) return false;
        if (w->adjudicated != 3) return false;
        if (w->delivery != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationDeliveryState::None)) return false;
        if (w->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::Live)) return false;
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        return true;
    }

    // NT-3: pending saturates at K (6th observation inert); adjudication then terminals at K.
    [[nodiscard]] bool testT3c_NT3_saturationInert()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 3);
        if (!id) return false;
        const auto satBefore = c->recoveryFailureSignalSaturatedCount();
        for (int i = 0; i < 6; ++i) c->postRecoveryFailureSignal(*id);   // K=5 → 6th saturated
        auto w = c->peekLifecycleForTest(*id);
        if (!w || w->pending != 5) return false;
        if (c->recoveryFailureSignalSaturatedCount() != satBefore + 1) return false;
        c->adjudicateRecoveryFailureSignals();
        w = c->peekLifecycleForTest(*id);
        if (!w) return false;
        if (w->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::ResolvedFailed)) return false;
        if (w->pending != 0 || w->adjudicated != 0) return false;
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != 1) return false;
        return true;
    }

    // =========================================================================
    // 段階10 計1 (§2.8.5): postRecoveryFailureSignal の実行時間。
    //
    //   測定条件は設計 §2.8.5 (5)(7) で測定前に固定した:
    //     - obligation を最終 slot（kCapacity - 1）に置く（最悪ケース）
    //     - 100 標本。最初の 10 標本はウォームアップとして捨てる
    //     - CAS は総試行回数で数える（成功を含む）
    //     - 1 マイクロ秒未満は 1 マイクロ秒へ切り上げる
    //     - 上限は 20 マイクロ秒。測定後に動かさない
    //   2 スレッド同時発行（C1 と同じ形）を 100 周期行い、各回の呼び出し時間を測る。
    // =========================================================================
    [[nodiscard]] bool testM1_signalPostLatency()
    {
        using Table = convo::isr::RuntimeIntentCoordinator::RecoveryAdmissionTable<32>;
        constexpr std::size_t kCap = Table::kCapacity;

        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();

        // ★ 最悪ケース: 31 個のダミー obligation を先に埋める。tryInsert は先頭の
        //   非 Live slot から順に使うため、次に作る obligation は必ず最終 slot
        //   （kCapacity - 1）に載る。対象が終端すると最終 slot だけが空くので、
        //   次の obligation も同じ最終 slot に載る（走査は 32 回目で見つかる）。
        std::vector<std::uint64_t> dummies;
        dummies.reserve(kCap - 1);
        for (std::uint64_t i = 1; i < kCap; ++i)
        {
            auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), i);
            if (!id)
                return false;
            dummies.push_back(*id);
        }
        if (dummies.size() != kCap - 1)
            return false;
        if (c->liveLogicalRecoveryObligationCount() != kCap - 1)
            return false;

        std::vector<long long> samplesUs;
        samplesUs.reserve(100);

        for (int iter = 0; iter < 100; ++iter)
        {
            // ★ 各周期で新しい obligation を 1 個だけ作る。前の周期の obligation は
            //   終端済みなので、唯一の空き slot（= 最終 slot）を再利用する。
            auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(),
                                     1000 + static_cast<std::uint64_t>(iter));
            if (!id)
                return false;
            const std::uint64_t target = *id;

            if (c->liveLogicalRecoveryObligationCount() != kCap)
                return false;

            // 2 スレッドで同時に 1 回ずつ発行する（C1 と同じ競合）。
            // ★ 計測は「呼び出しの直前」から「戻った直後」までを各スレッドで挟む。
            //   thread の join や、競合用の待機は計測に含めない（設計 §2.8.5 (2)）。
            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            std::atomic<long long> usA{0};
            std::atomic<long long> usB{0};
            auto postOnce = [&] (std::atomic<long long>& out) {
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {}
                const auto t0 = std::chrono::steady_clock::now();
                c->postRecoveryFailureSignal(target);
                const auto t1 = std::chrono::steady_clock::now();
                auto us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
                if (us < 1) us = 1;   // ★ 1 マイクロ秒未満は切り上げる（過小評価を防ぐ）
                out.store(us, std::memory_order_release);
            };
            std::thread a([&] { postOnce(usA); });
            std::thread b([&] { postOnce(usB); });
            while (ready.load(std::memory_order_acquire) < 2) {}
            go.store(true, std::memory_order_release);
            a.join();
            b.join();

            // 1 周期 1 標本 = その周期の 2 呼び出しの最大値（設計 §2.8.5 (6)）。
            const long long us = std::max(usA.load(), usB.load());
            samplesUs.push_back(us);

            {
                const auto w = c->peekLifecycleForTest(target);
                if (!w)
                    return false;
                // 2 回とも数えられている（signal が消えていない）。
                if (w->pending != 2)
                    return false;
            }

            // 裁定して終端させる（2 < K なので終端しない）。ここでは K に達しないため、
            //   周期ごとの obligation を ResolvedSuccess で終端して slot を空ける。
            c->resolveRecoveryObligation(target,
                convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Published);
            if (c->liveLogicalRecoveryObligationCount() != kCap - 1)
                return false;
            if (c->recoveryRetryExhaustedCount() != 0)
                return false;
        }

        // ★ 100 標本のうち最初の 10 を捨てる（ウォームアップ。設計 §2.8.5 (7)）。
        if (samplesUs.size() != 100)
            return false;
        std::vector<long long> measured(samplesUs.begin() + 10, samplesUs.end());
        std::sort(measured.begin(), measured.end());
        const long long median = measured[measured.size() / 2];
        const long long p95 = measured[(measured.size() * 95) / 100];
        const long long maxUs = measured.back();
        const long long warmupMax =
            *std::max_element(samplesUs.begin(), samplesUs.begin() + 10);

        std::printf("  [M1] postRecoveryFailureSignal latency: n=%zu max=%lld us median=%lld us p95=%lld us (warmup max=%lld us)\n",
                    measured.size(), maxUs, median, p95, warmupMax);

        // ★ 上限 20 マイクロ秒（測定前に固定）。超えたら設計を見直す。上限は動かさない。
        return maxUs <= 20;
    }

    // =========================================================================
    // 段階10 RB-55 C1/C4/C2/C7: 複数 Producer 競合（観測できる振る舞いだけを見る）
    // =========================================================================

    // C1: 2 スレッドから同時に 1 回ずつ発行し、裁定を回さない。
    //   → pending == 2（片方の signal が消えていない）。
    [[nodiscard]] bool testRB55_C1_concurrentPostBothCounted()
    {
        for (int iter = 0; iter < 50; ++iter)
        {
            auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
            auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(),
                                     70 + static_cast<std::uint64_t>(iter));
            if (!id) return false;
            const std::uint64_t obl = *id;

            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            auto postOnce = [&] {
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {}
                c->postRecoveryFailureSignal(obl);
            };
            std::thread a(postOnce);
            std::thread b(postOnce);
            while (ready.load(std::memory_order_acquire) < 2) {}
            go.store(true, std::memory_order_release);
            a.join();
            b.join();

            const auto w = c->peekLifecycleForTest(obl);
            if (!w) return false;
            if (w->pending != 2) return false;                       // ★ 1 は FAIL
            if (w->adjudicated != 0) return false;
            if (w->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::Live))
                return false;
            if (c->recoveryFailureSignalSaturatedCount() != 0) return false;
            if (c->recoveryFailureSignalDroppedTerminalCount() != 0) return false;
            if (c->recoveryFailureSignalDroppedStaleCount() != 0) return false;
        }
        return true;
    }

    // C4: 2 つの失敗経路（onPublishCommitFailed 相当 / trySubmitImpl 失敗相当）から
    //   順に 1 回ずつ発行する。裁定は回さない。→ pending == 2。
    [[nodiscard]] bool testRB55_C4_duplicatePathsBothCounted()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 80);
        if (!id) return false;
        const std::uint64_t obl = *id;

        c->postRecoveryFailureSignal(obl);   // 経路 A
        c->postRecoveryFailureSignal(obl);   // 経路 B

        const auto w = c->peekLifecycleForTest(obl);
        if (!w) return false;
        return w->pending == 2
            && w->adjudicated == 0
            && w->state == static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::Live);
    }

    // C2: 発行と裁定の順序を固定して 2 結果を区別する。
    //   (a) 発行が先: pending=4 を観測してから裁定 → 終端（pending/adjudicated は 0）
    //   (b) 裁定が先: pending=3 を drain してから発行 → Live のまま（pending=1, adjudicated=3）
    //   ★ 期待値は K=5 のときの値である（adjudicated + pending == 4 で終端しない）。
    [[nodiscard]] bool testRB55_C2_postVsAdjudicateOrdering()
    {
        // (a) 発行が先: K-1 = 4 を作ってから裁定する。
        {
            auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
            auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 81);
            if (!id) return false;
            const std::uint64_t obl = *id;
            for (int i = 0; i < 4; ++i) c->postRecoveryFailureSignal(obl);

            const auto before = c->peekLifecycleForTest(obl);
            if (!before) return false;
            if (static_cast<int>(before->adjudicated) + static_cast<int>(before->pending) != 4) return false;

            c->adjudicateRecoveryFailureSignals();
            const auto after = c->peekLifecycleForTest(obl);
            if (!after) return false;
            // ★ 4 では終端しない（K=5）。adjudicated が 4 になり Live のまま。
            if (after->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::Live))
                return false;
            if (after->adjudicated != 4 || after->pending != 0) return false;
        }

        // (a') 発行が先で K に到達: 5 個目を発行してから裁定 → 終端。
        {
            auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
            auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 82);
            if (!id) return false;
            const std::uint64_t obl = *id;
            for (int i = 0; i < 4; ++i)
            {
                c->postRecoveryFailureSignal(obl);
                c->adjudicateRecoveryFailureSignals();
            }
            c->postRecoveryFailureSignal(obl);      // 5 個目
            {
                const auto before = c->peekLifecycleForTest(obl);
                if (!before) return false;
                if (static_cast<int>(before->adjudicated) + static_cast<int>(before->pending) != 5) return false;
            }
            c->adjudicateRecoveryFailureSignals();
            const auto after = c->peekLifecycleForTest(obl);
            if (!after) return false;
            if (after->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::ResolvedFailed))
                return false;
            // ★ resolve() が両カウンタを 0 に戻す（既存契約）。
            if (after->pending != 0 || after->adjudicated != 0) return false;
            if (c->liveLogicalRecoveryObligationCount() != 0) return false;
            if (c->recoveryRetryExhaustedCount() != 1) return false;
        }

        // (b) 裁定が先: pending=3 を drain してから 1 個発行する。
        {
            auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
            auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 83);
            if (!id) return false;
            const std::uint64_t obl = *id;
            for (int i = 0; i < 3; ++i) c->postRecoveryFailureSignal(obl);
            c->adjudicateRecoveryFailureSignals();      // 3 を drain
            c->postRecoveryFailureSignal(obl);          // その後で 1 個

            const auto w = c->peekLifecycleForTest(obl);
            if (!w) return false;
            if (w->adjudicated != 3 || w->pending != 1) return false;
            if (w->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::Live))
                return false;
            if (c->liveLogicalRecoveryObligationCount() != 1) return false;
            if (c->recoveryRetryExhaustedCount() != 0) return false;
        }

        return true;
    }

    // C7: CAS 上限。予算を 1 に落とすと、競合した側の signal が捨てられる。
    //   捨てられた側の pending は増えず、obligation は Live のままである。
    [[nodiscard]] bool testRB55_C7_casBudgetIsBounded()
    {
        // (1) 予算 1 では、競合した側が casExhausted で捨てられる。
        //   ★ 決定性は保証しない（1 回で成功する場合もある）。観測できた範囲だけを見る。
        int exhaustedTotal = 0;
        int pendingTotal = 0;
        for (int iter = 0; iter < 200; ++iter)
        {
            auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
            c->setRecoverySignalCasBudgetForTest(1);
            auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(),
                                     90 + static_cast<std::uint64_t>(iter));
            if (!id) return false;
            const std::uint64_t obl = *id;

            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            auto postOnce = [&] {
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {}
                c->postRecoveryFailureSignal(obl);
            };
            std::thread a(postOnce);
            std::thread b(postOnce);
            while (ready.load(std::memory_order_acquire) < 2) {}
            go.store(true, std::memory_order_release);
            a.join();
            b.join();

            const auto w = c->peekLifecycleForTest(obl);
            if (!w) return false;
            if (w->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::Live))
                return false;

            const auto exhausted = c->recoveryFailureSignalCasExhaustedCount();
            exhaustedTotal += static_cast<int>(exhausted);
            pendingTotal += static_cast<int>(w->pending);

            // ★ 不変条件: 捨てられた signal の分だけ pending が少ない。
            //   発行は 2 回、捨てたのが n 回なら pending == 2 - n。
            if (static_cast<int>(w->pending) + static_cast<int>(exhausted) != 2)
                return false;
        }
        // ★ 200 回試行して 1 度も競合しなければ、この検査は何も観測できていない。
        //   その場合は「観測できた範囲では破れない」と記録し、合格とする（設計 §2.8.4 の
        //   「CAS があるから安全を根拠にしない」に従い、観測できた事実だけを残す）。
        std::printf("  [RB-55 C7] cas budget=1: rounds=200 pendingTotal=%d exhaustedTotal=%d\n",
                    pendingTotal, exhaustedTotal);

        // (2) 既定の予算（8）では、2 回の発行がどちらも数えられる。
        {
            auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
            c->setRecoverySignalCasBudgetForTest(0);   // 既定へ戻す
            auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 99);
            if (!id) return false;
            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            auto postOnce = [&] {
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {}
                c->postRecoveryFailureSignal(*id);
            };
            std::thread a(postOnce);
            std::thread b(postOnce);
            while (ready.load(std::memory_order_acquire) < 2) {}
            go.store(true, std::memory_order_release);
            a.join();
            b.join();
            const auto w = c->peekLifecycleForTest(*id);
            if (!w) return false;
            if (w->pending != 2) return false;
            if (c->recoveryFailureSignalCasExhaustedCount() != 0) return false;
        }
        return true;
    }

    // =========================================================================
    // 段階10 J1=A: Obligation-level retry budget boundary (K=5).
    //   OWNER CONTRACT: 初回 1 + retry 最大 4 = 最大 5 attempt。5 回目の failure
    //   裁定で ResolvedFailed。4 回目では終端しない。
    //   These tests use the production primitives (post / adjudicate) so the
    //   saturation bound and the terminal bound are exercised as one K.
    // =========================================================================

    // KB-1: the 4th failure must NOT terminate (K-1 boundary is Live).
    [[nodiscard]] bool testKB1_fourthFailureDoesNotTerminate()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 51);
        if (!id) return false;
        for (int i = 0; i < 4; ++i) {
            c->postRecoveryFailureSignal(*id);
            c->adjudicateRecoveryFailureSignals();
        }
        const auto w = c->peekLifecycleForTest(*id);
        if (!w) return false;
        if (w->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::Live)) return false;
        if (w->adjudicated != 4) return false;
        if (w->pending != 0) return false;
        if (c->liveLogicalRecoveryObligationCount() != 1) return false;
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        return true;
    }

    // KB-2: the 5th failure terminates (K boundary).
    [[nodiscard]] bool testKB2_fifthFailureTerminates()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 52);
        if (!id) return false;
        for (int i = 0; i < 4; ++i) {
            c->postRecoveryFailureSignal(*id);
            c->adjudicateRecoveryFailureSignals();
        }
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        c->postRecoveryFailureSignal(*id);          // 5th failure
        c->adjudicateRecoveryFailureSignals();
        const auto w = c->peekLifecycleForTest(*id);
        if (!w) return false;
        if (w->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::ResolvedFailed)) return false;
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != 1) return false;
        return true;
    }

    // KB-3: signal acceptance is not blocked at 4; pending grows to 5 then saturates.
    [[nodiscard]] bool testKB3_signalAcceptanceUpToFive()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 53);
        if (!id) return false;
        const auto satBefore = c->recoveryFailureSignalSaturatedCount();
        // 4 signals accepted while pending accumulates (no adjudication yet).
        for (int i = 0; i < 4; ++i) c->postRecoveryFailureSignal(*id);
        auto w = c->peekLifecycleForTest(*id);
        if (!w || w->pending != 4) return false;
        if (c->recoveryFailureSignalSaturatedCount() != satBefore) return false;
        // 5th signal must still be accepted (this is the defect B 案 would have kept).
        c->postRecoveryFailureSignal(*id);
        w = c->peekLifecycleForTest(*id);
        if (!w || w->pending != 5) return false;
        if (c->recoveryFailureSignalSaturatedCount() != satBefore) return false;
        // 6th signal is saturated: pending must NOT exceed K.
        c->postRecoveryFailureSignal(*id);
        w = c->peekLifecycleForTest(*id);
        if (!w || w->pending != 5) return false;
        if (c->recoveryFailureSignalSaturatedCount() != satBefore + 1) return false;
        return true;
    }

    // KB-4: adjudicated + pending is conserved across the K-1 boundary.
    [[nodiscard]] bool testKB4_cumulativeConservedAcrossBoundary()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 54);
        if (!id) return false;
        // Interleave post/adjudicate so each step moves exactly one failure into adjudicated.
        for (int i = 1; i <= 4; ++i) {
            c->postRecoveryFailureSignal(*id);
            c->adjudicateRecoveryFailureSignals();
            const auto w = c->peekLifecycleForTest(*id);
            if (!w) return false;
            if (w->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::Live)) return false;
            if (w->adjudicated != static_cast<std::uint8_t>(i)) return false;
            if (w->pending != 0) return false;
            if (static_cast<int>(w->adjudicated) + static_cast<int>(w->pending) != i) return false;
        }
        // The 5th moves 4 -> 5 in one transition and terminalizes.
        c->postRecoveryFailureSignal(*id);
        {
            const auto before = c->peekLifecycleForTest(*id);
            if (!before) return false;
            if (static_cast<int>(before->adjudicated) + static_cast<int>(before->pending) != 5) return false;
        }
        c->adjudicateRecoveryFailureSignals();
        const auto w = c->peekLifecycleForTest(*id);
        if (!w) return false;
        if (w->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::ResolvedFailed)) return false;
        // resolve() terminal CAS zeroes both counters (existing contract, unchanged by J1).
        if (w->pending != 0 || w->adjudicated != 0) return false;
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != 1) return false;
        return true;
    }

    // =========================================================================
    // 段階10 J1=A: 受付(1〜4: saturation値 t1)の range check (S1..S3) — 2 スレッド競合で
    //   (postRecoveryFailureSignal) ∥ (adjudicateRecoveryFailureSignals) を回し、
    //   termination が最大 1 回・liveCount が二重に減らないことを観測する。
    //   このテストは K の値に依存しない不変条件のみを検査する。
    // =========================================================================
    [[nodiscard]] bool testKB5_postAdjudicateRaceNoDoubleCount()
    {
        for (int iter = 0; iter < 50; ++iter) {
            auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
            auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 60 + static_cast<std::uint64_t>(iter));
            if (!id) return false;
            const std::uint64_t obl = *id;
            std::atomic<bool> stop{false};
            std::thread producer([&] {
                while (!stop.load(std::memory_order_relaxed))
                    c->postRecoveryFailureSignal(obl);
            });
            std::thread consumer([&] {
                while (!stop.load(std::memory_order_relaxed))
                    c->adjudicateRecoveryFailureSignals();
            });
            // Let both run long enough to cross K, then stop and settle.
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            stop.store(true, std::memory_order_relaxed);
            producer.join();
            consumer.join();
            // Drain the remaining pending into the terminal decision.
            c->adjudicateRecoveryFailureSignals();
            const auto w = c->peekLifecycleForTest(obl);
            if (!w) return false;
            if (w->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::ResolvedFailed)) return false;
            // Exactly one terminal (winner-only telemetry): liveCount 0, exhausted exactly 1.
            if (c->liveLogicalRecoveryObligationCount() != 0) return false;
            if (c->recoveryRetryExhaustedCount() != 1) return false;
            // pending can never exceed K and is zeroed by the terminal CAS.
            if (w->pending != 0) return false;
        }
        return true;
    }

    // NT-4: adjudication after a terminal resolve is a no-op (single −1, no exhaustion, drop counted).
    [[nodiscard]] bool testT3c_NT4_resolveBeforeAdjudicateDrops()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 4);
        if (!id) return false;
        c->postRecoveryFailureSignal(*id);
        const auto dtBefore = c->recoveryFailureSignalDroppedTerminalCount();
        if (!c->resolveRecoveryObligation(*id, convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Published))
            return false;
        c->adjudicateRecoveryFailureSignals();   // CAS must fail (state != Live) — no double −1
        const auto w = c->peekLifecycleForTest(*id);
        if (!w) return false;
        if (w->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::ResolvedSuccess)) return false;
        if (w->pending != 0) return false;
        if (w->adjudicated != 0) return false;
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;
        if (c->recoveryRetryExhaustedCount() != 0) return false;
        if (c->recoveryFailureSignalDroppedTerminalCount() != dtBefore + 1) return false;  // resolve discarded pending=1
        return true;
    }

    // NT-5: real 2-thread race (postSignal ∥ adjudicate ∥ resolve). Interleaving is
    //   nondeterministic — assert INVARIANTS only: identity stable, exactly one terminal,
    //   liveCount reaches 0 once, exhausted never double-counted.
    [[nodiscard]] bool testT3c_NT5_twoThreadIdentitySafety()
    {
        auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 5);
        if (!id) return false;
        const std::uint64_t obl = *id;
        std::atomic<bool> stop{false};
        std::thread producer([&] {           // RebuildThread role
            while (!stop.load(std::memory_order_relaxed))
                c->postRecoveryFailureSignal(obl);
        });
        std::thread consumer([&] {           // CoordinatorLoop role
            while (!stop.load(std::memory_order_relaxed))
                c->adjudicateRecoveryFailureSignals();
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const bool won = c->resolveRecoveryObligation(obl,
            convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Published);
        stop.store(true, std::memory_order_relaxed);
        producer.join();
        consumer.join();
        const auto w = c->peekLifecycleForTest(obl);
        if (!w) return false;
        if (w->obligationId != obl) return false;   // identity stable through all races
        if (won && w->state != static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::ResolvedSuccess)) return false;
        if (w->state == static_cast<std::uint8_t>(convo::isr::RuntimeIntentCoordinator::ObligationState::Live)) return false;  // main resolve guarantees terminal
        if (c->liveLogicalRecoveryObligationCount() != 0) return false;   // terminalized exactly once
        if (c->recoveryRetryExhaustedCount() > 1) return false;           // never double-counted
        return true;
    }

    // C17 (2026-10-26, GO-3 / N2 residual closure): two resolver threads race the SAME
    //   obligation through the Completion Authority. C7/C8/C9 verify the contract
    //   sequentially; this is the only case that exercises the actual concurrent CAS
    //   (the decisive half of D105-R5-9).
    //   Requirements:
    //     - exactly ONE of the two resolves wins (the loser is a no-op, not a double count),
    //     - L goes 1 -> 0 exactly once,
    //     - the lifecycle state equals the WINNER's terminal state (the winner owns it),
    //     - identity (obligationId) is preserved and a later resolve is still a no-op.
    [[nodiscard]] bool testRLOE_C17_twoResolverRaceSingleWinner()
    {
        constexpr int kAttempts = 200;

        for (int attempt = 0; attempt < kAttempts; ++attempt)
        {
            auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
            auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(),
                                     static_cast<std::uint64_t>(9000 + attempt));
            if (!id)
                return false;
            const std::uint64_t obl = *id;
            if (c->liveLogicalRecoveryObligationCount() != 1)
                return false;

            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            bool wonPublished = false;
            bool wonFailed = false;

            const auto runner = [&](bool published, bool& won) {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire))
                    std::this_thread::yield();
                won = c->resolveRecoveryObligation(
                    obl, published
                             ? convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Published
                             : convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::Failed);
            };

            std::thread tPublished([&] { runner(true, wonPublished); });
            std::thread tFailed([&] { runner(false, wonFailed); });

            while (ready.load(std::memory_order_acquire) < 2)
                std::this_thread::yield();
            go.store(true, std::memory_order_release);

            tPublished.join();
            tFailed.join();

            // exactly one winner: both-false means the obligation was not Live; both-true is
            // the double count this test exists to catch.
            if (wonPublished == wonFailed)
                return false;

            if (c->liveLogicalRecoveryObligationCount() != 0)
                return false;                                   // L 1 -> 0 exactly once

            const auto w = c->peekLifecycleForTest(obl);
            if (!w || w->obligationId != obl)
                return false;

            const auto expected =
                wonPublished
                    ? convo::isr::RuntimeIntentCoordinator::ObligationState::ResolvedSuccess
                    : convo::isr::RuntimeIntentCoordinator::ObligationState::ResolvedFailed;
            if (w->state != static_cast<std::uint8_t>(expected))
                return false;                                   // winner owns the terminal state

            if (c->resolveRecoveryObligation(
                    obl, convo::isr::RuntimeIntentCoordinator::RecoveryOutcome::ShutdownDiscarded))
                return false;                                   // late resolve must lose
            if (c->liveLogicalRecoveryObligationCount() != 0)
                return false;
            const auto w2 = c->peekLifecycleForTest(obl);
            if (!w2 || w2->state != static_cast<std::uint8_t>(expected))
                return false;                                   // terminal state not overwritten
        }

        return true;
    }
}

// =============================================================================
// ★ AC_DIAG (2026-11-13, Owner 承認 A2): collectDrainBreakdown() と isFullyDrained() の対応。
//   C9-A (2026-11-13) で述語から retireAcceptedCount_ == 0 を外したため、述語は 13 条件
//   （早期 return 1 ＋ && 12）である。診断側も同じ 13 条件で判定し、判定式から乖離しないことを
//   ここで固定する。既存 getter を持つ 9 項目は値の一致を、残りは述語の一致を確認する。
// =============================================================================
[[nodiscard]] bool testAC1_drainBreakdownMatchesPredicate()
{
    auto c = std::make_unique<convo::isr::RuntimeIntentCoordinator>();

    auto allDrained = [](const convo::isr::RuntimeIntentCoordinator::DrainBreakdown& b)
    {
        return !b.swapPending
            && b.intentQueue == 0
            && b.observeDeferredRing == 0
            && b.quarantineFallback == 0
            && b.recoveryIntentQueue == 0
            && b.publicationBacklog == 0
            && b.publicationIntentResidency == 0
            && b.pendingIntent == 0
            && b.reclaimInFlight == 0
            && b.quarantineIntentResidency == 0
            && b.quarantineRingResidency == 0
            && !b.recoveryAdmissionPending
            && b.liveRecoveryObligation == 0;
    };

    // (1) 初期状態: 述語は true、内訳はすべて 0。
    const auto b0 = c->collectDrainBreakdown();
    if (!c->isFullyDrained()) return false;
    if (!allDrained(b0)) return false;

    // (2) 既存 getter を持つ 9 項目は値が一致すること。
    if (b0.swapPending != c->isSwapPending()) return false;
    if (b0.retireBacklog != c->getRetireAcceptedCount()) return false;
    if (b0.publicationBacklog != c->getPublicationBacklogCount()) return false;
    if (b0.publicationIntentResidency != c->getPublicationIntentResidencyCount()) return false;
    if (b0.pendingIntent != c->getPendingIntentCount()) return false;
    if (b0.reclaimInFlight != c->getReclaimInFlightCount()) return false;
    if (b0.quarantineIntentResidency != c->getQuarantineIntentResidencyCount()) return false;
    if (b0.quarantineRingResidency != c->getQuarantineRingResidencyCount()) return false;
    if (b0.liveRecoveryObligation != c->liveLogicalRecoveryObligationCount()) return false;

    // (3) Publish Intent を 1 件積むと両者とも「未 drain」で一致し、滞留が内訳に現れる。
    convo::isr::RuntimeIntentCoordinator::Intent intent{};
    intent.type = convo::isr::RuntimeIntentCoordinator::IntentType::Publish;
    intent.sequenceId = 1;
    if (!c->enqueuePublicationIntent(intent)) return false;

    const auto b1 = c->collectDrainBreakdown();
    if (c->isFullyDrained()) return false;          // 未 drain のはず
    if (allDrained(b1)) return false;               // 内訳も同じ結論
    if (b1.intentQueue == 0 && b1.pendingIntent == 0 && b1.publicationIntentResidency == 0)
        return false;                               // 滞留が内訳に現れていること

    // (4) C9-A: retire 受理数（retireBacklog）は述語から外れている。非 0 でも両者とも「drain」で
    //     一致すること（ミラーが削除済みの条件を要求していないことの直接確認）。
    //     step (3) の滞留と混ざらないよう、新しいインスタンスで確認する。
    {
        auto c2 = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
        c2->setRetireAcceptedCount(7);
        const auto b2 = c2->collectDrainBreakdown();
        if (b2.retireBacklog != 7) return false;        // 内訳には現れる
        if (!c2->isFullyDrained()) return false;        // 述語は retireBacklog を見ない
        if (!allDrained(b2)) return false;              // ミラーも要求しない
    }

    return true;
}

// =============================================================================
// ★ C3-D (2026-11-13, Owner 承認): head identity の取得契約。
//   identity = (slotIndex, sequence, epoch)。失敗時は out 引数を書かない（推定値を返さない）。
//   キューは変更しない（peek 後も sizeApprox が変わらず、reclaim が正常に動く）。
// =============================================================================
[[nodiscard]] bool testAC2_headIdentity()
{
    // DeferredDeletionQueue は約 280 KB（4096 entry + sequences）なのでヒープに置く。
    auto qStorage = std::make_unique<DeferredDeletionQueue>();
    auto& q = *qStorage;
    int a = 0;
    int b = 0;
    auto del = [](void* p) noexcept { *static_cast<int*>(p) += 1; };

    // (1) 空キュー: false かつ out 引数は不変（推定値を返さない）
    {
        DeletionEntry e{};
        e.epoch = 999;                                  // sentinel
        std::uint32_t slot = 0xFFFFFFFFu;
        std::uint32_t seq = 0xFFFFFFFFu;
        if (q.peekHead(e, slot, seq)) return false;
        if (e.epoch != 999 || slot != 0xFFFFFFFFu || seq != 0xFFFFFFFFu) return false;
    }

    // (2) 2 件 enqueue: 先頭の 3 要素（slot / sequence / epoch）が取れる
    if (!q.enqueue(&a, del, 10, convo::RetireDomainId::EngineISR)) return false;
    if (!q.enqueue(&b, del, 11, convo::RetireDomainId::EngineISR)) return false;

    DeletionEntry h1{};
    std::uint32_t slot1 = 0;
    std::uint32_t seq1 = 0;
    if (!q.peekHead(h1, slot1, seq1)) return false;
    if (h1.epoch != 10) return false;
    if (slot1 != 0u) return false;                      // dequeuePos=0 → slot 0
    if (seq1 != 1u) return false;                       // pos + 1
    if (h1.domainId != convo::RetireDomainId::EngineISR) return false;

    // (3) peek はキューを変えない（反復しても同じ identity・件数不変）
    for (int i = 0; i < 5; ++i)
    {
        DeletionEntry t{};
        std::uint32_t s = 0;
        std::uint32_t sq = 0;
        if (!q.peekHead(t, s, sq)) return false;
        if (s != slot1 || sq != seq1 || t.epoch != 10) return false;
    }
    if (q.sizeApprox() != 2u) return false;

    // (4) 先頭だけ reclaim すると identity が変わる（slot / sequence が進む）
    if (q.reclaim(11) != 1u) return false;              // epoch 10 < 11 のみ回収
    DeletionEntry h2{};
    std::uint32_t slot2 = 0;
    std::uint32_t seq2 = 0;
    if (!q.peekHead(h2, slot2, seq2)) return false;
    if (h2.epoch != 11) return false;
    if (slot2 == slot1 && seq2 == seq1) return false;   // 同一 identity ではないこと

    // (5) 全回収後は false（空 / sequence 不一致）
    if (q.reclaim(12) != 1u) return false;
    {
        DeletionEntry e{};
        e.epoch = 777;                                  // sentinel
        std::uint32_t slot = 0xFFFFFFFFu;
        std::uint32_t seq = 0xFFFFFFFFu;
        if (q.peekHead(e, slot, seq)) return false;
        if (e.epoch != 777 || slot != 0xFFFFFFFFu || seq != 0xFFFFFFFFu) return false;
    }

    // (6) 副作用なし: deleter は各 1 回だけ走り、キューは空
    if (a != 1 || b != 1) return false;
    if (q.sizeApprox() != 0u) return false;

    return true;
}

// =============================================================================
// ★ C9-A (2026-11-13, Owner 承認): Coordinator の drain 述語から retireBacklog 条件を外した。
//   Bootstrapping 側: retireBacklog が非 0 でも、他の 13 条件が成立すれば drained。
//   Faulted 側: 残した 13 条件のいずれかが非 0 なら Faulted（述語が空になっていない）。
// =============================================================================
[[nodiscard]] bool testC9A_retireBacklogDoesNotBlockDrain()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    coordinator.setRetireAcceptedCount(5);   // 旧述語ではこれだけで未 drain になっていた
    if (!coordinator.isFullyDrained())
        return false;                        // C9-A: retireBacklog は判定に使わない

    coordinator.requestShutdown();
    coordinator.markShutdownComplete();
    return coordinator.getState() == convo::isr::RuntimeIntentCoordinator::CoordinatorState::Bootstrapping;
}

[[nodiscard]] bool testC9A_faultedWhenOtherConditionSet()
{
    auto coordinatorStorage = std::make_unique<convo::isr::RuntimeIntentCoordinator>();
    auto& coordinator = *coordinatorStorage;

    coordinator.setRetireAcceptedCount(5);   // 除外した条件（これ単独では Faulted にしない）
    coordinator.setPendingIntentCount(1);   // 残した 13 条件の 1 つを非 0 にする

    if (coordinator.isFullyDrained())
        return false;

    coordinator.requestShutdown();
    coordinator.markShutdownComplete();
    return coordinator.getState() == convo::isr::RuntimeIntentCoordinator::CoordinatorState::Faulted;
}

// =============================================================================
// ★ Issue #309 C 案: advisory obligation index (T-C1〜T-C8)
//   The index is advisory; the lifecycle word stays the only authority.
// =============================================================================
namespace {

using CPlanCoordinator = convo::isr::RuntimeIntentCoordinator;
using CPlanSignalPath = convo::isr::RuntimeIntentCoordinator::SignalPath;

constexpr std::uint64_t kCPlanIndexMask = 63ull;

[[nodiscard]] bool cplanPeekPending(CPlanCoordinator& c, std::uint64_t id, std::uint8_t& out)
{
    const auto w = c.peekLifecycleForTest(id);
    if (!w)
        return false;
    out = w->pending;
    return true;
}

// T-C1: an inserted obligation is published to the advisory index and a matching signal
// takes the index path (full-ID re-verified) and increments pending.
[[nodiscard]] bool testTC1_indexHit()
{
    // 8B index atomic: runtime probe (independent of the 16B lifecycle probe).
    if (!CPlanCoordinator::indexAtomicLockFreeForTest())
        return false;

    auto c = std::make_unique<CPlanCoordinator>();
    auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 9001);
    if (!id)
        return false;

    const auto raw = c->indexRawForTest(*id);
    if (raw == 0)
        return false;
    if ((raw & kCPlanIndexMask) != 1ull)   // first insert lands at slot 0 → slot + 1 == 1
        return false;
    if ((raw & ~kCPlanIndexMask) != (*id & ~kCPlanIndexMask))
        return false;

    CPlanSignalPath path = CPlanSignalPath::Fallback;
    if (!c->postRecoveryFailureSignalForTest(*id, path))
        return false;
    if (path != CPlanSignalPath::IndexHit)
        return false;

    std::uint8_t pending = 0;
    return cplanPeekPending(*c, *id, pending) && pending == 1;
}

// T-C2: two live ids that alias to the same index entry. The older one misses the full-ID
// check and falls back; both signals reach the right obligation (no misdelivery).
[[nodiscard]] bool testTC2_aliasAndFallback()
{
    auto c = std::make_unique<CPlanCoordinator>();
    auto older = submitAndGetId(*c, convo::isr::DSPHandle::null(), 9100);
    if (!older)
        return false;

    std::optional<std::uint64_t> newer;
    for (std::uint64_t k = 2; k <= 65; ++k)
    {
        auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 9100 + k);
        if (!id)
            return false;
        if (k < 65)
        {
            if (!c->resolveRecoveryObligation(*id, CPlanCoordinator::RecoveryOutcome::Published))
                return false;
        }
        else
        {
            newer = id;
        }
    }
    if (!newer)
        return false;
    if (((*older) & kCPlanIndexMask) != ((*newer) & kCPlanIndexMask))
        return false;   // both must alias to the same entry
    if (c->liveLogicalRecoveryObligationCount() != 2)
        return false;

    CPlanSignalPath path = CPlanSignalPath::IndexHit;
    if (!c->postRecoveryFailureSignalForTest(*older, path))
        return false;
    if (path != CPlanSignalPath::Fallback)   // entry now describes `newer` → tag mismatch
        return false;

    path = CPlanSignalPath::Fallback;
    if (!c->postRecoveryFailureSignalForTest(*newer, path))
        return false;
    if (path != CPlanSignalPath::IndexHit)
        return false;

    std::uint8_t pOlder = 0;
    std::uint8_t pNewer = 0;
    if (!cplanPeekPending(*c, *older, pOlder) || pOlder != 1)
        return false;
    if (!cplanPeekPending(*c, *newer, pNewer) || pNewer != 1)
        return false;
    return true;
}

// T-C3: after resolve the entry still exists; a matching signal goes straight to the
// existing droppedTerminal path (no linear fallback) and pending stays 0.
[[nodiscard]] bool testTC3_terminalAfterResolve()
{
    auto c = std::make_unique<CPlanCoordinator>();
    auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 9200);
    if (!id)
        return false;
    if (!c->resolveRecoveryObligation(*id, CPlanCoordinator::RecoveryOutcome::Published))
        return false;

    const auto before = c->recoveryFailureSignalDroppedTerminalCount();
    CPlanSignalPath path = CPlanSignalPath::Fallback;
    if (c->postRecoveryFailureSignalForTest(*id, path))
        return false;   // nothing posted
    if (path != CPlanSignalPath::IndexHit)
        return false;   // id still matches the entry → direct terminal path
    if (c->recoveryFailureSignalDroppedTerminalCount() != before + 1)
        return false;

    std::uint8_t pending = 0;
    return cplanPeekPending(*c, *id, pending) && pending == 0;
}

// T-C4: slot reuse leaves a stale entry. The old id falls back, is classified stale, and
// NEVER touches the new obligation's pending.
[[nodiscard]] bool testTC4_reuseAndStaleId()
{
    auto c = std::make_unique<CPlanCoordinator>();
    auto oldId = submitAndGetId(*c, convo::isr::DSPHandle::null(), 9300);
    if (!oldId)
        return false;
    if (!c->resolveRecoveryObligation(*oldId, CPlanCoordinator::RecoveryOutcome::Published))
        return false;

    auto newId = submitAndGetId(*c, convo::isr::DSPHandle::null(), 9301);
    if (!newId)
        return false;
    if (c->liveLogicalRecoveryObligationCount() != 1)
        return false;

    const auto before = c->recoveryFailureSignalDroppedStaleCount();
    CPlanSignalPath path = CPlanSignalPath::IndexHit;
    if (c->postRecoveryFailureSignalForTest(*oldId, path))
        return false;
    if (path != CPlanSignalPath::Fallback)
        return false;
    if (c->recoveryFailureSignalDroppedStaleCount() != before + 1)
        return false;

    std::uint8_t pendingNew = 0;
    return cplanPeekPending(*c, *newId, pendingNew) && pendingNew == 0;
}

// T-C5: corrupt / out-of-range / wrong-slot entries never cause a wrong write; every case
// falls back and still posts to the right obligation.
[[nodiscard]] bool testTC5_corruptIndex()
{
    auto c = std::make_unique<CPlanCoordinator>();
    auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 9400);
    if (!id)
        return false;

    const std::uint64_t tag = (*id & ~kCPlanIndexMask);

    // (a) out of range slot (40 > capacity 32)
    c->setIndexRawForTest(*id, tag | 40ull);
    CPlanSignalPath path = CPlanSignalPath::IndexHit;
    if (!c->postRecoveryFailureSignalForTest(*id, path))
        return false;
    if (path != CPlanSignalPath::Fallback)
        return false;

    // (b) tag mismatch (a different 64-block)
    c->setIndexRawForTest(*id, ((*id + 64ull) & ~kCPlanIndexMask) | 1ull);
    path = CPlanSignalPath::IndexHit;
    if (!c->postRecoveryFailureSignalForTest(*id, path))
        return false;
    if (path != CPlanSignalPath::Fallback)
        return false;

    // (c) correct tag, wrong slot (slot 5 does not carry this id)
    c->setIndexRawForTest(*id, tag | 6ull);
    path = CPlanSignalPath::IndexHit;
    if (!c->postRecoveryFailureSignalForTest(*id, path))
        return false;
    if (path != CPlanSignalPath::Fallback)
        return false;

    std::uint8_t pending = 0;
    return cplanPeekPending(*c, *id, pending) && pending == 3;
}

// T-C6: concurrent post while the target is resolved and its slot reused. Old signals must
// never reach the new obligation.
[[nodiscard]] bool testTC6_postVsResolveReuse()
{
    auto c = std::make_unique<CPlanCoordinator>();
    auto oldId = submitAndGetId(*c, convo::isr::DSPHandle::null(), 9500);
    if (!oldId)
        return false;

    std::atomic<bool> stop{false};
    std::thread poster([&c, id = *oldId, &stop] {
        int guard = 0;
        while (!stop.load(std::memory_order_acquire) && guard < 200000)
        {
            c->postRecoveryFailureSignal(id);
            ++guard;
        }
    });

    // Give the poster a moment, then terminalise and reuse the slot.
    for (volatile int spin = 0; spin < 20000; ++spin) {}
    if (!c->resolveRecoveryObligation(*oldId, CPlanCoordinator::RecoveryOutcome::Published))
    {
        stop.store(true, std::memory_order_release);
        poster.join();
        return false;
    }
    auto newId = submitAndGetId(*c, convo::isr::DSPHandle::null(), 9501);
    for (volatile int spin = 0; spin < 20000; ++spin) {}
    stop.store(true, std::memory_order_release);
    poster.join();

    if (!newId)
        return false;
    if (c->liveLogicalRecoveryObligationCount() != 1)
        return false;
    std::uint8_t pendingNew = 0;
    return cplanPeekPending(*c, *newId, pendingNew) && pendingNew == 0;
}

// T-C7: the index is published before tryInsert returns, so an immediate signal hits it.
[[nodiscard]] bool testTC7_publishOrdering()
{
    auto c = std::make_unique<CPlanCoordinator>();
    auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 9600);
    if (!id)
        return false;
    CPlanSignalPath path = CPlanSignalPath::Fallback;
    if (!c->postRecoveryFailureSignalForTest(*id, path))
        return false;
    return path == CPlanSignalPath::IndexHit;
}

// T-C8: the CAS budget is read ONCE per call and is not a shared token that depletes
// across calls. With budget = 1: an index hit posts, a second index hit posts, and a
// fallback post posts — and the exhaustion counter stays 0 (one attempt each).
[[nodiscard]] bool testTC8_budgetSingleConsumption()
{
    auto c = std::make_unique<CPlanCoordinator>();
    auto id = submitAndGetId(*c, convo::isr::DSPHandle::null(), 9700);
    if (!id)
        return false;

    c->setRecoverySignalCasBudgetForTest(1);
    const auto exhaustedBefore = c->recoveryFailureSignalCasExhaustedCount();

    // (a) index hit, first call
    CPlanSignalPath path = CPlanSignalPath::Fallback;
    if (!c->postRecoveryFailureSignalForTest(*id, path) || path != CPlanSignalPath::IndexHit)
        return false;

    // (b) index hit, second call — would exhaust if the budget were a depleted token
    path = CPlanSignalPath::Fallback;
    if (!c->postRecoveryFailureSignalForTest(*id, path) || path != CPlanSignalPath::IndexHit)
        return false;

    // (c) fallback path — same single-read semantics (the budget is not read twice)
    c->setIndexRawForTest(*id, ((*id + 64ull) & ~kCPlanIndexMask) | 1ull);
    path = CPlanSignalPath::IndexHit;
    if (!c->postRecoveryFailureSignalForTest(*id, path) || path != CPlanSignalPath::Fallback)
        return false;

    if (c->recoveryFailureSignalCasExhaustedCount() != exhaustedBefore)
        return false;   // budget=1 must allow exactly one attempt per call

    std::uint8_t pending = 0;
    if (!cplanPeekPending(*c, *id, pending) || pending != 3)
        return false;   // one increment per call, no double consumption

    c->setRecoverySignalCasBudgetForTest(0);   // restore the default
    return true;
}

} // namespace

int main()
{
    try
    {
    // --- ★ Issue #309 C 案: advisory index (T-C1〜T-C8) ---
    std::printf("[C-PLAN] 8B index atomic is_lock_free=%d ; 16B lifecycle atomic is_lock_free=%d\n",
                static_cast<int>(CPlanCoordinator::indexAtomicLockFreeForTest()),
                static_cast<int>(std::atomic<convo::isr::RecoveryLifecycleWord>{}.is_lock_free()));
    if (!testTC1_indexHit())
        throw std::runtime_error("C plan T-C1: index hit path failed");
    if (!testTC2_aliasAndFallback())
        throw std::runtime_error("C plan T-C2: alias fallback failed");
    if (!testTC3_terminalAfterResolve())
        throw std::runtime_error("C plan T-C3: terminal signal path failed");
    if (!testTC4_reuseAndStaleId())
        throw std::runtime_error("C plan T-C4: stale id after reuse failed");
    if (!testTC5_corruptIndex())
        throw std::runtime_error("C plan T-C5: corrupt index handling failed");
    if (!testTC6_postVsResolveReuse())
        throw std::runtime_error("C plan T-C6: concurrent post vs reuse failed");
    if (!testTC7_publishOrdering())
        throw std::runtime_error("C plan T-C7: index publish ordering failed");
    if (!testTC8_budgetSingleConsumption())
        throw std::runtime_error("C plan T-C8: CAS budget double consumption detected");

    if (!testInvalidClosureRejected())
        throw std::runtime_error("invalid closure must be rejected");

    if (!testInvalidTierRejected())
        throw std::runtime_error("invalid tier must be rejected");

    if (!testCoordinatorCommitAndMonotonicityContract())
        throw std::runtime_error("coordinator monotonic commit contract failed");

    if (!testCoordinatorRejectEpochRollbackContract())
        throw std::runtime_error("coordinator epoch rollback contract failed");

    if (!testCoordinatorRejectMappedGenerationRollbackOnEpochAdvance())
        throw std::runtime_error("coordinator mapped generation rollback contract failed");

    if (!testCoordinatorRejectEpochReuseContract())
        throw std::runtime_error("coordinator epoch reuse contract failed");

    if (!testCoordinatorRejectMappedGenerationReuseContract())
        throw std::runtime_error("coordinator mapped generation reuse contract failed");

    if (!testCoordinatorRejectWraparoundContract())
        throw std::runtime_error("coordinator wraparound contract failed");

    if (!testCoordinatorDrainAndShutdownContract())
        throw std::runtime_error("coordinator drain and shutdown contract failed");

    if (!testShutdownCompleteFailsWhenNotDrained())
        throw std::runtime_error("coordinator shutdown not-drained contract failed");

    if (!testPressureStateNormalizationContract())
        throw std::runtime_error("coordinator pressure normalization contract failed");

    if (!testShutdownCompleteFailsWhenSwapPending())
        throw std::runtime_error("coordinator shutdown swap-pending contract failed");

    // --- P4 契約テスト群 ---
    if (!testP4SameGenerationEpochChangeRejected())
        throw std::runtime_error("P4: same-generation epoch change must be rejected");

    // --- dash2 §1.7 CW-3 調査: 二重 commit 検証 ---
    if (!testCoordinatorDoubleCommitSameWorldFaults())
        throw std::runtime_error("CW-3: double-commit (same world) must fault");

    // --- P20 ロールバックテスト群 ---
    if (!testP20RejectPreservesWorldState())
        throw std::runtime_error("P20: reject must preserve world state");

    // --- FUTURE-4 METADATA-1/2/6 snapshot contract ---
    if (!testMetadataSnapshotConsistentAcrossReaders())
        throw std::runtime_error("FUTURE-4: metadata snapshot consistency failed");
    if (!testMetadataSnapshotRejectsEpochRollback())
        throw std::runtime_error("FUTURE-4: metadata snapshot epoch-rollback rejection failed");
    if (!testMetadataSnapshotSequenceAdvancesWithEpoch())
        throw std::runtime_error("FUTURE-4: metadata snapshot monotonic advance failed");
    if (!testMetadataSnapshotNoTransitionalCacheSymbol())
        throw std::runtime_error("FUTURE-4: no transitional cache symbol (physical removal) failed");

    // --- FUTURE-3: submitRecoveryRequest transport contract (enqueue → pop 1-hop) ---
    if (!testRecoveryRequestEnqueueAndPop())
        throw std::runtime_error("FUTURE-3: recovery request enqueue/pop failed");

    // --- dash2 §1.7 Phase G R7: recovery epoch propagation (epoch=0 回帰捕捉) ---
    if (!testRecoveryRequestEpochPropagation())
        throw std::runtime_error("Phase G R7: recovery epoch propagation failed");

    // --- work88 (X1 §6.1): Recovery Durable Admission (queue full ≠ lost / lease / coalesce) ---
    if (!testRecoveryDurableAdmission())
        throw std::runtime_error("X1: recovery durable admission (full → durable → take) failed");
    if (!testRecoveryDurableCoalesce())
        throw std::runtime_error("X1: recovery durable coalesce (single admission) failed");
    if (!testRecoveryDurableLeaseRetry())
        throw std::runtime_error("X1: recovery durable lease retry (Building → DurablePending) failed");

    // --- FUTURE-8: Observe overflow → Observe-exclusive Deferred Ring (QUEUE-15) ---
    if (!testObserveOverflowEnqueuePath())
        throw std::runtime_error("FUTURE-8: observe overflow enqueue path failed");

    // --- A-1: RuntimeWorldAuthority delegate (no shadow state) ---
    if (!testRuntimeWorldAuthorityAdapter())
        throw std::runtime_error("A-1: RuntimeWorldAuthority must delegate epoch/sequence with no shadow state");

    // --- B3 invariant #4: publish intent queue-full => explicit backpressure ---
    if (!testPublishIntentQueueFullBackpressure())
        throw std::runtime_error("B3: publish intent queue-full backpressure contract failed");

    // --- CW-8: PublishedWorldObservation pair-snapshot contract (T-CW8-1/2/3/4/6/7) ---
    if (!testCW8_PublishedWorldObservation())
        throw std::runtime_error("CW-8: PublishedWorldObservation pair-snapshot contract failed");

    // --- D105-R5-9: Recovery Logical Obligation Enforcement counterexample tests C1-C10 ---
    if (!testRLOE_C1_unique32())
        throw std::runtime_error("D105-R5-9 C1: 32 distinct obligations must count to 32");
    if (!testRLOE_C2_33rdRejected())
        throw std::runtime_error("D105-R5-9 C2: 33rd distinct must be rejected without L change");
    if (!testRLOE_C3_coalesceAtFull())
        throw std::runtime_error("D105-R5-9 C3: duplicate at capacity must coalesce (L unchanged)");
    if (!testRLOE_C4_distinctHandlesSameTarget())
        throw std::runtime_error("D105-R5-9 C4: distinct handle + same target must be two obligations");
    if (!testRLOE_C5_retryKeepsLive())
        throw std::runtime_error("D105-R5-9 C5: Retry must keep obligation Live (ΔL=0)");
    if (!testRLOE_C6_staleSupersededResolves())
        throw std::runtime_error("D105-R5-9 C6: StaleSuperseded must resolve to L 1->0");
    if (!testRLOE_C7_duplicatePublishedOnce())
        throw std::runtime_error("D105-R5-9 C7: duplicate Published must be idempotent (L 1->0 once)");
    if (!testRLOE_C8_shutdownRaceOnce())
        throw std::runtime_error("D105-R5-9 C8: shutdown race must resolve once (count once)");
    if (!testRLOE_C9_abaStaleResolveNoOp())
        throw std::runtime_error("D105-R5-9 C9: ABA stale resolve must be no-op (O2 stays Live)");
    if (!testRLOE_C10_stress256CapsAt32())
        throw std::runtime_error("D105-R5-9 C10: 256 distinct must cap at L<=32 (no overflow)");

    // --- D105-R5-10: Recovery Logical Obligation deferred re-drive counterexample tests C11-C16 ---
    if (!testRLOE_C11_redriveRecoversDeferredViaDurable())
        throw std::runtime_error("D105-R5-10 C11: deferred obligation must be redriven onto durable when it frees");
    if (!testRLOE_C12_redriveIdempotentNoDuplicate())
        throw std::runtime_error("D105-R5-10 C12: redrive must be idempotent (no duplicate delivery)");
    if (!testRLOE_C13_redriveFallsBackToTransport())
        throw std::runtime_error("D105-R5-10 C13: redrive must fall back to transport when durable is busy");
    if (!testRLOE_C14_redriveFailureBothBusy())
        throw std::runtime_error("D105-R5-10 C14: redrive must stay deferred (ΔL=0) when both resources busy");
    if (!testRLOE_C15_redrivePreservesLiveCount())
        throw std::runtime_error("D105-R5-10 C15: redrive must never change live obligation count");
    if (!testRLOE_C16_deferredSameKeyResubmitCoalesces())
        throw std::runtime_error("D105-R5-10 C16: deferred + same-key resubmit must coalesce (no new id, single representation)");
    if (!testRLOE_C17_twoResolverRaceSingleWinner())
        throw std::runtime_error("D105-R5-9 C17: two concurrent resolvers must yield exactly one winner (no double count, winner owns the terminal state)");
    // --- G-4.3 Phase-I Coalesce Admission regression (D105-R23 / D27.2) ---
    if (!testG43_T1_sameIdentityCoalesces())
        throw std::runtime_error("G-4.3 T1: same {handle,target} must COALESCE (ΔL=0) and reuse existing id");
    if (!testG43_T2_sameHandleDifferentTarget_New())
        throw std::runtime_error("G-4.3 T2: same handle + different target must create a NEW obligation");
    if (!testG43_T7_terminalThenSameIdentity_NewAdmission())
        throw std::runtime_error("G-4.3 T7: a terminal obligation must NOT be reused as a Live coalesce candidate");
    if (!testG43_T8_coalesceKeepsRecoveryGeneration())
        throw std::runtime_error("G-4.3 T8: COALESCE must not regenerate RecoveryGeneration");
    if (!testG43_T10_buildSourceMetadataDriftCoalesces())
        throw std::runtime_error("G-4.3 T10: buildSource metadata drift (same target) must COALESCE, identity unchanged");

    // --- G-4.4-P2 (D137): redrive attach → Builder wake ---
    if (!testP2_T1_redriveAttachRaisesWakeLatch())
        throw std::runtime_error("G-4.4-P2 T1: redrive attach must raise the wake latch exactly once");
    if (!testP2_T2_signalBeforeWait())
        throw std::runtime_error("G-4.4-P2 T2: signal-before-wait must not be lost (state-based predicate)");
    if (!testP2_T3_signalAfterWait())
        throw std::runtime_error("G-4.4-P2 T3: signal-after-wait must wake the consumer");
    if (!testP2_T4_noLostWakeMixedOrderings())
        throw std::runtime_error("G-4.4-P2 T4: mixed signal/wait orderings must deliver all 64 signals");
    if (!testP2_T5_terminatesAtK5NoWakeSource())
        throw std::runtime_error("G-4.4-P2 T5: K=5 exhaustion must terminate and leave no wake source");

    // --- G-4.4-P3 (D139): delivery uniqueness / same-holder repair ---
    if (!testP3_T1_sameHolderRepairsNoTransport())
        throw std::runtime_error("G-4.4-P3 T1: same-holder redrive must re-sync delivery=Durable without transport attach");
    if (!testP3_T2_differentHolderFallsBackToTransport())
        throw std::runtime_error("G-4.4-P3 T2: different-holder redrive must keep the transport fallback (C13)");
    if (!testP3_T3_noDoubleRepresentationDirect())
        throw std::runtime_error("G-4.4-P3 T3: ¬(Transport(O) ∧ Durable(O)) must hold after repair");
    if (!testP3_T4_repeatedRedriveNoGrowth())
        throw std::runtime_error("G-4.4-P3 T4: repeated redrive must not grow representations");
    if (!testP3_T5_failureRedriveCycleXor())
        throw std::runtime_error("G-4.4-P3 T5: failure→redrive cycles must stay durable-XOR and end at K=5");
    if (!testP3_T6_freeSlotAttachAndP2Regression())
        throw std::runtime_error("G-4.4-P3 T6: free-slot durable attach + P2 wake contract must be unchanged");

    // --- D146 (P4 Phase 2 / I-HS2): atomic-state CAS protocol + single attach primitive ---
    if (!testP4_S1_takeCASLeaseExclusive())
        throw std::runtime_error("D146 S-1: take CAS must acquire the lease exclusively (double take fails)");
    if (!testP4_S2_settleRetryPreservesPayload())
        throw std::runtime_error("D146 S-2: settle(true) must preserve payload and allow re-take");
    if (!testP4_S3_settleSuccessClears())
        throw std::runtime_error("D146 S-3: settle(false) must reset payload + state + predicate");
    if (!testP4_S4_sameOblIdDurablePendingNoOp())
        throw std::runtime_error("D146 S-4: same-oblId submit while DurablePending must NOT overwrite payload");
    if (!testP4_S5_sameOblIdBuildingNoOverwrite())
        throw std::runtime_error("D146 S-5: same-oblId submit while Building must NOT overwrite payload (Case C)");
    if (!testP4_S6_differentOblIdBuildingDefers())
        throw std::runtime_error("D146 S-6: different-oblId submit while Building must defer without clobbering owner");
    if (!testP4_S7_discardResetsAtomically())
        throw std::runtime_error("D146 S-7: shutdown discard must reset payload/state/predicate atomically");

    // --- D105-R13: isFullyDrained() logical-obligation-zero structural assertion ---
    if (!testR13_liveObligationWithDrainedTransportIsNotFullyDrained())
        throw std::runtime_error("D105-R13 T-R13-1: residual Live obligation (drained transport) must not be reported drained");
    if (!testR13_discardTerminalizesAllAndDrains())
        throw std::runtime_error("D105-R13 T-R13-2: discard must terminalize all Live obligations to 0 and drain structurally");
    if (!testR13_deferredNoneObligationNotAbandonedAtShutdown())
        throw std::runtime_error("D105-R13 T-R13-3: deferred (None) obligation must not be abandoned at shutdown");
    if (!testR13_noNewAdmissionAfterShutdownDiscard())
        throw std::runtime_error("D105-R13 T-R13-4: no new recovery admission after shutdown discard");

    // --- D105-R18: Retry-preserving obligation semantics (production-layer) ---
    if (!testR18_T1_transientBuildFailureKeepsLive())
        throw std::runtime_error("D105-R18 T-R18-1: transient build failure must keep obligation Live (ΔL=0)");
    if (!testR18_T2_transientPublishFailureKeepsLive())
        throw std::runtime_error("D105-R18 T-R18-2: transient publish failure must keep obligation Live (ΔL=0)");
    if (!testR18_T3_deliveryResetToNone())
        throw std::runtime_error("D105-R18 T-R18-3: markTransientFailure must reset delivery=None for redrive");
    if (!testR18_T4_sameIdAcrossFailure())
        throw std::runtime_error("D105-R18 T-R18-4: obligation id must be preserved across markTransientFailure + re-submit");
    if (!testR18_T5_repeatedFailureCountAndExhaustion())
        throw std::runtime_error("D105-R18 T-R18-5: K consecutive failures must increment counter; K-th forces ResolvedFailed");
    if (!testR18_T6_successAfterRetriesExactlyOnce())
        throw std::runtime_error("D105-R18 T-R18-6: successful publish after retries must exactly once decrement L");
    if (!testR18_T7_shutdownDuringDeferredRetry())
        throw std::runtime_error("D105-R18 T-R18-7: shutdown during failed/deferred must emit ShutdownDiscarded, not Failed");
    if (!testR18_T8_staleAfterRetries())
        throw std::runtime_error("D105-R18 T-R18-8: stale after retries must emit StaleSuperseded, not Failed");
    if (!testR18_T9_strandedTransportRepaired())
        throw std::runtime_error("D105-R18 T-R18-9: stranded Transport obligation must be repaired (delivery=None) and redriven");
    if (!testR18_T10_pressureRetryUnchanged())
        throw std::runtime_error("D105-R18 T-R18-10: RejectedPressure → Retry regression must be preserved (R5-9 MUST-2)");
    if (!testR18_T11_markTransientFailureIdempotent())
        throw std::runtime_error("D105-R18 T-R18-11: markTransientFailure on unknown/terminal id must be no-op");
    if (!testR18_T12_counterResetOnSlotReuse())
        throw std::runtime_error("D105-R18 T-R18-12: counter must be reset to 0 on slot reuse after exhaustion");

    // --- D105-R20: RejectedNotFinalized Retry Centralization / Single-Count Repair ---
    if (!testR20_T1_admissionRejectionRetryPreservation())
        throw std::runtime_error("D105-R20 T-R20-1: admission rejection must trigger exactly one markTransientFailure (ΔL=0, counter+1, delivery=None)");
    if (!testR20_T2_admissionRejectionRedriveSameId())
        throw std::runtime_error("D105-R20 T-R20-2: admission rejection + markTransientFailure must redrive to same obligationId");
    if (!testR20_T3_exactlyOnceFailureCounting())
        throw std::runtime_error("D105-R20 T-R20-3: 1 call → counter+1 (NOT +2); 4th call stays Live, 5th call → ResolvedFailed");
    if (!testR20_T4_resolvedFailedOnlyViaExhaustion())
        throw std::runtime_error("D105-R20 T-R20-4: ResolvedFailed reached only via exhaustion (counter == K)");

    // --- D105-R21: I4 Contract Amendment — RetryExhaustion & conservation equation ---
    if (!testR21_T1_conservationEquation())
        throw std::runtime_error("D105-R21 T-R21-1: I4 conservation equation with retryExhaustedCount must hold");
    if (!testR21_T2_transientFailureIsNonTerminal())
        throw std::runtime_error("D105-R21 T-R21-2: 3 transient failures must keep obligation Live (ΔL=0, no exhaustion)");
    if (!testR21_T3_exhaustionOnlyViaK())
        throw std::runtime_error("D105-R21 T-R21-3: 5th markTransientFailure must produce ResolvedFailed + retryExhaustedCount==1");

    // --- D152-R1 (T3c): lifecycle-word regression NT-1..NT-5 ---
    if (!testT3c_NT1_postSignalOnlyTouchesPending())
        throw std::runtime_error("T3c NT-1: postSignal must increment pending only (delivery/state/adjudicated unchanged)");
    if (!testT3c_NT2_batchDrainSingleTransition())
        throw std::runtime_error("T3c NT-2: adjudicate must drain+apply+None in one full-word CAS transition");
    if (!testT3c_NT3_saturationInert())
        throw std::runtime_error("T3c NT-3: pending must saturate at K=5 (6th inert) and adjudication must terminalize at K");
    if (!testT3c_NT4_resolveBeforeAdjudicateDrops())
        throw std::runtime_error("T3c NT-4: adjudication after terminal resolve must be a no-op (single -1, no exhaustion, drop counted)");
    if (!testT3c_NT5_twoThreadIdentitySafety())
        throw std::runtime_error("T3c NT-5: postSignal/adjudicate/resolve races must preserve identity and liveCount invariants");

    // --- 段階10 J1=A: obligation-level retry budget boundary (K=5) ---
    if (!testKB1_fourthFailureDoesNotTerminate())
        throw std::runtime_error("KB-1: the 4th failure must NOT terminate (K-1 boundary stays Live, adjudicated==4)");
    if (!testKB2_fifthFailureTerminates())
        throw std::runtime_error("KB-2: the 5th failure must terminate (ResolvedFailed, exhausted==1)");
    if (!testKB3_signalAcceptanceUpToFive())
        throw std::runtime_error("KB-3: signals must be accepted through the 5th (pending==5) and saturate at 6th");
    if (!testKB4_cumulativeConservedAcrossBoundary())
        throw std::runtime_error("KB-4: adjudicated+pending must be conserved 1..5 and zeroed at the terminal");
    if (!testKB5_postAdjudicateRaceNoDoubleCount())
        throw std::runtime_error("KB-5: post/adjudicate race must not double-count (single terminal, liveCount 0, exhausted==1)");

    // --- 段階10 RB-55 C1/C4/C2/C7: 複数 Producer 競合の観測可能な振る舞い ---
    if (!testRB55_C1_concurrentPostBothCounted())
        throw std::runtime_error("RB-55 C1: two concurrent posts must both be counted (pending==2)");
    if (!testRB55_C4_duplicatePathsBothCounted())
        throw std::runtime_error("RB-55 C4: two failure paths must both be counted (pending==2)");
    if (!testRB55_C2_postVsAdjudicateOrdering())
        throw std::runtime_error("RB-55 C2: post/adjudicate ordering must yield the documented states");
    if (!testRB55_C7_casBudgetIsBounded())
        throw std::runtime_error("RB-55 C7: the CAS retry budget must be bounded and counted");

    // --- AC_DIAG (2026-11-13, Owner 承認 A2): 診断側 14 条件と isFullyDrained() の対応 ---
    if (!testAC1_drainBreakdownMatchesPredicate())
        throw std::runtime_error("AC1: collectDrainBreakdown must match isFullyDrained (A2 copy)");

    // --- C3-D (2026-11-13, Owner 承認): head identity の取得契約 ---
    if (!testAC2_headIdentity())
        throw std::runtime_error("AC2: head identity (slot, sequence, epoch) contract failed");

    // --- C9-A (2026-11-13, Owner 承認): drain 述語から retireBacklog を除外 ---
    if (!testC9A_retireBacklogDoesNotBlockDrain())
        throw std::runtime_error("C9-A: retireBacklog must not block drain (Bootstrapping side)");
    if (!testC9A_faultedWhenOtherConditionSet())
        throw std::runtime_error("C9-A: other non-zero condition must still yield Faulted");

    // ★ 2026-12-11 Owner 指示: 意味論テスト群がすべて成功したことを、M1 の結果とは
    //   独立に記録する。M1 はこの後に測定し、失敗しても意味論 PASS を取り消さない。
    std::printf("ISRSemanticValidationTests: PASS (all semantic tests completed; M1 measured separately)\n");
    std::fflush(stdout);

    // --- 段階10 計1 (§2.8.5): postRecoveryFailureSignal の実行時間（100 標本） ---
    //   M1 は意味論テスト群の最後に測定する。失敗しても throw せず、意味論 PASS の
    //   後に TEST FAILED を出して終了コード 1 を返す（後続テストを打ち切らない）。
    if (!testM1_signalPostLatency())
    {
        std::fprintf(stderr, "TEST FAILED: M1: postRecoveryFailureSignal max latency must be <= 20 us\n");
        return 1;
    }

    return 0;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "TEST FAILED: %s\n", e.what());
        return 1;
    }
}
