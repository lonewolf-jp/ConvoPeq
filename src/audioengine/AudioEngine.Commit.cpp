#include <JuceHeader.h>
#include "AudioEngine.h"
#include "DiagnosticsConfig.h"
#include "RuntimePublicationOrchestrator.h"

#include <filesystem>
#include <fstream>  // ★ A-7: epoch_reclaim_audit.json 出力用
#include <system_error>  // ★ A-7: std::error_code

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

namespace {
void diagLog(const juce::String& message)
{
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    DBG(message);
    juce::Logger::writeToLog(message);
#else
    juce::ignoreUnused(message);
#endif
}

[[nodiscard]] inline bool validateSemanticCompleteness(const RuntimePublishWorld& world) noexcept
{
    if (world.schemaVersion != convo::isr::kRuntimeSemanticSchemaVersion)
        return false;

    if (world.metadata.schemaVersion != world.schemaVersion)
        return false;

    if (world.metadata.publicationSequence != world.publication.sequenceId)
        return false;

    if (!RuntimeState::validateDescriptorSet()
        || !convo::isr::PublicationSemantic::validateDescriptorSet())
        return false;

    if (world.generation == 0
        || world.generationSemantic.runtimeGeneration == 0
        || world.publication.sequenceId == 0
        || world.publication.epoch == 0
        || world.publication.mappedRuntimeGeneration == 0)
        return false;

    if (world.generationSemantic.runtimeGeneration != world.generation
        || world.publication.mappedRuntimeGeneration != world.generation)
        return false;

    if (world.projectionFreshness.projectionGeneration != world.publication.mappedRuntimeGeneration)
        return false;

    if (world.projectionFreshness.projectionGeneration != world.generation
        || world.projectionFreshness.projectionRevision != world.generation)
        return false;

    return true;
}

[[nodiscard]] inline bool validateRuntimeGraphAuthorityContract(const RuntimePublishWorld& world) noexcept
{
    // 3.2.9: RuntimeGraph の Authoritative フィールドは RuntimeWorld の
    // Semantic 構造体に移管されたため、graph との一致検証は不要。
    // RuntimeGraph は Projection + Diagnostic のみを保持する。
    if (!convo::RuntimeGraph::validateDescriptorSet())
        return false;

    if (!convo::RuntimeGraph::validateDecisionCoverageContract())
        return false;

    const bool hasGraphActiveNode = (world.graph.activeNode != nullptr);
    const bool hasGraphFadingNode = (world.graph.fadingNode != nullptr);
    const bool hasTopologyUuid = (world.topology.runtimeUuid != 0);

    if (hasGraphActiveNode != hasTopologyUuid)
    {
        juce::Logger::writeToLog("[AUTH_CONTRACT] FAIL activeNode=" + juce::String(static_cast<int64_t>(reinterpret_cast<intptr_t>(world.graph.activeNode)))
            + " topologyUuid=" + juce::String(static_cast<juce::int64>(world.topology.runtimeUuid))
            + " hasGraphActiveNode=" + juce::String(static_cast<int>(hasGraphActiveNode))
            + " hasTopologyUuid=" + juce::String(static_cast<int>(hasTopologyUuid)));
        return false;
    }

    // ★ v8.3: hasFadingRuntime 削除 — topology.fadingRuntimeUuid から導出
    const bool hasFadingByUuid = (world.topology.fadingRuntimeUuid != 0);
    if (hasGraphFadingNode != hasFadingByUuid)
    {
        juce::Logger::writeToLog("[AUTH_CONTRACT] FAIL fadingNode=" + juce::String(static_cast<int64_t>(reinterpret_cast<intptr_t>(world.graph.fadingNode)))
            + " hasFadingByUuid=" + juce::String(static_cast<int>(hasFadingByUuid)));
        return false;
    }

    if (world.execution.transitionActive != hasFadingByUuid)
    {
        juce::Logger::writeToLog("[AUTH_CONTRACT] FAIL transitionActive=" + juce::String(static_cast<int>(world.execution.transitionActive))
            + " hasFadingByUuid=" + juce::String(static_cast<int>(hasFadingByUuid)));
        return false;
    }

    return true;
}

[[nodiscard]] inline bool hasEquivalentTransitionSemantic(const RuntimePublishWorld& world) noexcept
{
    // ★ v8.3: hasFadingRuntime 削除 — fadingRuntimeUuid から導出
    return world.execution.transitionActive == (world.topology.fadingRuntimeUuid != 0);
}

inline void forceSemanticTransactionState(std::atomic<std::uint8_t>& state,
                                          convo::isr::SemanticTransactionState next) noexcept
{
    convo::publishAtomic(state,
                         static_cast<std::uint8_t>(next),
                         std::memory_order_release);
}

[[nodiscard]] inline bool transitionSemanticTransactionState(std::atomic<std::uint8_t>& state,
                                                             convo::isr::SemanticTransactionState next) noexcept
{
    auto observedRaw = convo::consumeAtomic(state, std::memory_order_acquire);
    for (;;)
    {
        const auto from = static_cast<convo::isr::SemanticTransactionState>(observedRaw);
        if (!convo::isr::isValidSemanticTransactionTransition(from, next))
            return false;

        const auto desiredRaw = static_cast<std::uint8_t>(next);
        if (convo::compareExchangeAtomic(state,
                                         observedRaw,
                                         desiredRaw,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire))
            return true;
    }
}
}  // namespace

[[nodiscard]] bool AudioEngine::runPublicationPrecheckNonRt(const RuntimePublishWorld& world) noexcept
{
    // ★ v9.7 P6-b: PreCommit DIAG — validate 直前の World 状態を出力
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    diagLog("[DIAG_AUTH] PreCommit gen=" + juce::String(static_cast<juce::int64>(world.generation))
        + " seq=" + juce::String(static_cast<juce::int64>(world.publication.sequenceId))
        + " graph.fadingNode=" + juce::String(static_cast<juce::int64>(reinterpret_cast<intptr_t>(world.graph.fadingNode)))
        + " fadingRuntimeUuid=" + juce::String(static_cast<juce::int64>(world.topology.fadingRuntimeUuid))
        + " transitionActive=" + juce::String(static_cast<int>(world.execution.transitionActive)));
#endif
    // ★ P2-2: Validator の重複呼び出しを削除。
    //   Validator の検証は Bridge 層 (validatePublicationNonRt) で既に実行済み。
    //   Precheck は Semantic Transaction State / Authority Contract / Shutdown 等の
    //   エンジン固有チェックに専念する。
    //   ref: Validator=Authoritative Semantic, Precheck=Projection Integrity の責務分離

    forceSemanticTransactionState(semanticTransactionState_, convo::isr::SemanticTransactionState::Building);

    const auto rejectWithEvidence = [this, &world](const char* reason) noexcept {
        diagLog("[DIAG] runPublicationPrecheckNonRt: reject reason="
            + juce::String(reason != nullptr ? reason : "unknown")
            + " generation=" + juce::String(static_cast<juce::int64>(world.generation))
            + " seq=" + juce::String(static_cast<juce::int64>(world.publication.sequenceId))
            + " runtimeUuid=" + juce::String(static_cast<juce::int64>(world.topology.runtimeUuid)));
        if (!transitionSemanticTransactionState(semanticTransactionState_, convo::isr::SemanticTransactionState::Rejected))
        {
            forceSemanticTransactionState(semanticTransactionState_, convo::isr::SemanticTransactionState::Rejected);
        }
        convo::fetchAddAtomic(publicationRejectCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
        debugRuntime_.validateOwnershipClosure();
        emitEvidenceTickNonRt(true);
        return false;
    };

    // Stage 1: semantic completeness.
    if (!validateSemanticCompleteness(world))
        return rejectWithEvidence("semantic_completeness");

    // Stage 1.5: RuntimeGraph authority contract (fail-closed).
    if (!validateRuntimeGraphAuthorityContract(world))
        return rejectWithEvidence("runtime_graph_authority_contract");

    if (!transitionSemanticTransactionState(semanticTransactionState_, convo::isr::SemanticTransactionState::Validated))
        return rejectWithEvidence("semantic_state_validated_transition");

    // Stage 2: semantic validity.
    if (!convo::isr::isValidRoutingSemantic(world.routing)
        || !convo::isr::isValidExecutionSemantic(world.execution))
        return rejectWithEvidence("routing_or_execution_semantic_invalid");

    if (world.publication.previousSequenceId >= world.publication.sequenceId)
        return rejectWithEvidence("publication_sequence_non_monotonic");

    // Stage 3: runtime admission — shutdown check (consolidated from acceptsRuntimePublication)
    if (isShutdownInProgress())
        return rejectWithEvidence("publish_shutdown_in_progress");

    if (!hasEquivalentTransitionSemantic(world))
        return rejectWithEvidence("transition_semantic_mismatch");

    const auto lastCommittedGeneration = convo::consumeAtomic(lastCommittedRuntimeGeneration_, std::memory_order_acquire);
    const auto lastCommittedSequence = convo::consumeAtomic(lastCommittedPublicationSequence_, std::memory_order_acquire);
    if (lastCommittedGeneration != 0 && world.generation <= lastCommittedGeneration)
    {
        convo::publishAtomic(lastDroppedGeneration_, world.generation, std::memory_order_release);
        return rejectWithEvidence("generation_not_monotonic");
    }

    if (lastCommittedSequence != 0 && world.publication.sequenceId <= lastCommittedSequence)
    {
        convo::publishAtomic(lastDroppedGeneration_, world.generation, std::memory_order_release);
        return rejectWithEvidence("sequence_not_monotonic");
    }

    // ★ v8.3: hasFadingRuntime 削除 — fadingRuntimeUuid != 0 で代替
    if (world.topology.fadingRuntimeUuid != 0)
    {
        if (world.topology.fadingRuntimeUuid == world.topology.runtimeUuid)
            return rejectWithEvidence("invalid_fading_topology_identity");
    }
    // ★ BUG-055: else if (fadingRuntimeUuid != 0) は到達不能のデッドコード。
    //   外側 if が !0 をチェックしており、else 側は常に ==0。hasFadingRuntime フラグ
    //   削除時の機械的置換の残骸。削除する。

    // ★ v8.3: hasFadingRuntime 削除 — fadingRuntimeUuid から導出
    const bool hasTransitionNext = (world.topology.fadingRuntimeUuid != 0);
    if (hasTransitionNext)
    {
        if (world.execution.crossfadeStartDelayBlocks < 0
            || world.execution.crossfadeDryHoldSamples < 0)
            return rejectWithEvidence("invalid_crossfade_delay_values");
    }

    if (world.overlap.fadeTimeSec < 0.0
        || world.overlap.dryScaleTarget < 0.0)
        return rejectWithEvidence("invalid_overlap_values");

    if (!hasTransitionNext
        && world.overlap.firstIrDryCrossfadePending)
        return rejectWithEvidence("dry_crossfade_pending_without_transition");

    if (!world.isFrozen())
    {
        return rejectWithEvidence("world_not_frozen");
    }

    if (!world.isSealedRecursively())
    {
        return rejectWithEvidence("world_not_sealed_recursively");
    }

    const bool hasActive = (world.topology.runtimeUuid != 0);
    // ★ v8.3: hasFadingRuntime 削除
    const bool hasFading = (world.topology.fadingRuntimeUuid != 0);

    if (!hasActive && !hasFading && !hasTransitionNext)
        return true;

    convo::isr::PayloadClosureDescriptor closure{};
    closure.closureId = static_cast<uint32_t>((world.generation != 0)
        ? world.generation
        : 1u);

    std::uint32_t nextNodeId = 1;
    std::uint32_t activeNodeId = 0;
    std::uint32_t fadingNodeId = 0;
    std::uint32_t transitionNodeId = 0;

    const auto makeClosureNode = [](std::uint32_t nodeId, convo::isr::PayloadTier tier) {
        convo::isr::ClosureNodeRef ref{};
        ref.nodeId = nodeId;
        ref.payloadTier = static_cast<std::uint32_t>(tier);
        ref.kind = 1u;        // DSP node
        ref.ownership = 2u;   // Engine-owned shared runtime object
        ref.mutability = 1u;  // immutable payload
        ref.lifetime = 2u;    // runtime publication lifetime
        ref.hbDomain = 1u;    // publication HB domain
        ref.authority = 1u;   // NonRT publication authority
        ref.allocator = 1u;   // engine allocator domain
        return ref;
    };

    if (hasActive) {
        activeNodeId = nextNodeId++;
        closure.nodes.push_back(makeClosureNode(activeNodeId, convo::isr::PayloadTier::InlineImmutable));
    }

    if (hasFading && world.topology.fadingRuntimeUuid != world.topology.runtimeUuid) {
        fadingNodeId = nextNodeId++;
        closure.nodes.push_back(makeClosureNode(fadingNodeId, convo::isr::PayloadTier::ImmutableShared));
    }

    if (hasTransitionNext) {
        transitionNodeId = nextNodeId++;
        closure.nodes.push_back(makeClosureNode(transitionNodeId, convo::isr::PayloadTier::ImmutableShared));
    }

    if (activeNodeId != 0 && transitionNodeId != 0) {
        closure.edges.push_back(activeNodeId);
        closure.edges.push_back(transitionNodeId);
    }

    if (activeNodeId != 0 && fadingNodeId != 0) {
        closure.edges.push_back(activeNodeId);
        closure.edges.push_back(fadingNodeId);
    }

    convo::isr::TieredPayloadDescriptor descriptor{};
    descriptor.tier = hasTransitionNext
        ? convo::isr::PayloadTier::ImmutableShared
        : convo::isr::PayloadTier::InlineImmutable;
    descriptor.requiresRT = false;
    descriptor.hasExternalResource = false;
    descriptor.pinnedLifetime = true;

    const bool closureValid = closureGraphWalker_.validateGraph(closure);
    const bool precheckValid = precheckRuntimePublication(closure, descriptor);
    if (!closureValid || !precheckValid) {
        return rejectWithEvidence("closure_or_precheck_invalid");
    }

    if (!transitionSemanticTransactionState(semanticTransactionState_, convo::isr::SemanticTransactionState::Committed))
        return rejectWithEvidence("semantic_state_committed_transition");

    return true;
}

// buildRuntimePublishWorld() implementation removed from Bridge (#5/#7 Sprint-2)
// Build authority belongs to RuntimeBuilder, not Bridge
// Callers should use RuntimeBuilder directly to build RuntimePublishWorld

void AudioEngine::onRuntimePublishedNonRt(const RuntimePublishWorld& world) noexcept
{
    // ★ P3-B: World 発行を監査記録
    worldLifecycleAudit_.onWorldPublished(
        world.worldId,
        world.publication.epoch,
        convo::isr::CorrelationId{engineInstanceId_, world.publication.sequenceId});

    if (!transitionSemanticTransactionState(semanticTransactionState_, convo::isr::SemanticTransactionState::Published))
    {
        forceSemanticTransactionState(semanticTransactionState_, convo::isr::SemanticTransactionState::Published);
    }

    const auto updateMinMetric = [](std::atomic<std::uint64_t>& dst, std::uint64_t value) noexcept
    {
        auto observed = convo::consumeAtomic(dst, std::memory_order_acquire);
        while ((observed == 0 || value < observed)
               && !convo::compareExchangeAtomic(dst,
                                                observed,
                                                value,
                                                std::memory_order_acq_rel,
                                                std::memory_order_acquire))
        {
        }
    };

    const auto updateMaxMetric = [](std::atomic<std::uint64_t>& dst, std::uint64_t value) noexcept
    {
        auto observed = convo::consumeAtomic(dst, std::memory_order_acquire);
        while (value > observed
               && !convo::compareExchangeAtomic(dst,
                                                observed,
                                                value,
                                                std::memory_order_acq_rel,
                                                std::memory_order_acquire))
        {
        }
    };

    debugRuntime_.recordShadowCompareObservation(world.publication.sequenceId, world.semanticHash);

    const bool observeRollbackRequested = convo::exchangeAtomic(observeMonotonicRollbackRequested_, false, std::memory_order_acq_rel);
    const bool shadowEscalated = debugRuntime_.escalationCount() > 0;
    const bool monotonicViolated = debugRuntime_.monotonicViolationCount() > 0;
    if (observeRollbackRequested
        || shadowEscalated
        || monotonicViolated
        || world.publication.sequenceId <= world.publication.previousSequenceId)
    {
        worldAuthority_.lifetime().requestRollback();
    }

    debugRuntime_.recordHBEdge(100u,
                               200u,
                               static_cast<std::uint64_t>(world.generation),
                               static_cast<std::uint64_t>(world.runtimeVersion),
                               static_cast<int>(std::memory_order_release));

    // ★ dash2 §1.7 (Phase G CW-3a, 2026-08-15): 冗長 commit #2 を除去（潜在バグ修正）。
    //   publish() 内の commit #1（RuntimeWorldAuthority::publish → coordinator_.commit）が
    //   publication bake + state_ Ready を既に完了している（単一 authority instance —
    //   worldAuthority_.coordinator_ == runtimePublicationBridge_。bake 対象は
    //   RuntimeStore::current の publication identity — CW-3c で currentWorld_ 削除済み）。
    //   本コールバック（onRuntimePublishedNonRt）で同一 world（同一 seq/epoch/gen）の commit を
    //   再実行すると monotonicity 契約（全て strict increase）違反で state_ = Faulted になる
    //   （実証: testCoordinatorDoubleCommitSameWorldFaults）。commit #2 は fault 前に return する
    //   ため bake / state_ に何も寄与しない — 除去して問題なし。
    //   以降の bookkeeping（audit / rollback 検出 / diagnostics / metrics / telemetry）は
    //   commit と独立に維持する。
    convo::publishAtomic(lastCommittedRuntimeGeneration_, world.generation, std::memory_order_release);
    convo::publishAtomic(lastCommittedPublicationSequence_, world.publication.sequenceId, std::memory_order_release);
    convo::fetchAddAtomic(publishedWorldCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    // ★ T1 (D86): retirement obligation 生成（publish 成功）→ acquireObserved++。
    //   atomic observation counter・CoordinatorLoop Non-RT（D83 #8）・authority でない（D76.4）。
    worldRetirementTelemetry_.onAcquireObserved();
    // ★ T1 (D98): reference observer に acquire event を通知（event-driven・publish LP 一致・D97 固定点 4）。
    worldRetirementReference_.onAcquire();
    updateMinMetric(oldestPublishedGeneration_, world.generation);
    updateMaxMetric(youngestPublishedGeneration_, world.generation);

    // ★ WORK113 Phase 2-2: bypass Active mirror を committed World の derived projection として同期。
    //   意味論（固定）: eqBypassRequested/convBypassRequested = intent、World.routing = committed
    //   authority、eqBypassActive/convBypassActive = committed-state compatibility mirror
    //   （authority ではない）。World は Publish 後 immutable のため本同期は単方向 copy のみで
    //   World mutation を行わない。本 mirror の writer は本箇所（committed projection）と
    //   PrepareToPlay（World 不存在時の bootstrap initialization）の 2 箇所のみ。
    //   host-facing reader: Processing.Latency.cpp（conv レイテンシ込み/除外判定）・
    //   isEQBypassed()/isConvolverBypassed()・fallback snapshot（eqBypassed/convBypassed）。
    //   publish（RT swap）から本 callback（CoordinatorLoop Non-RT）実行までの間、mirror は旧値を
    //   保持し得る（compatibility mirror として許容される短時間の eventual consistency）。
    convo::publishAtomic(eqBypassActive,
                         world.routing.eqBypassed,
                         std::memory_order_release);

    convo::publishAtomic(convBypassActive,
                         world.routing.convBypassed,
                         std::memory_order_release);

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    {
        const auto memInfo = getProcessMemoryInfo();
        if (memInfo.privateUsageMB > 0)
        {
            diagLog("[MEM] publish gen=" + juce::String(static_cast<juce::int64>(world.generation))
                + " Private=" + juce::String(static_cast<juce::int64>(memInfo.privateUsageMB)) + "MB"
                + " WS=" + juce::String(static_cast<juce::int64>(memInfo.workingSetMB)) + "MB");
        }
    }
#endif

    // ★ work88（監査・Debug フル soak の低スループット対策）: emitCIArtifacts / emitHBTrace は
    //   毎 publish に evidence ファイル（atomic_dotcall_scan / ownership_closure_check /
    //   shadow_compare_cadence / hb_graph_trace）を全書き換えするため、publishBlock が 5〜24ms に
    //   膨れ、Debug フル soak（S1=100,000）が 42〜90 分に達していた。emitEvidenceTickNonRt と同じ
    //   1 秒周期（rtAuxMutable_.lastEvidenceEmitHighResTicks）に間引くことで、毎 publish の診断 I/O を
    //   排除する。各 emit は累積状態（hb_graph_trace は全イベント、shadow_compare は累積カウンタ）を
    //   書き出すため、間引きによるデータ欠落はない。監査記録は emitEvidenceTickNonRt（1 秒周期）が
    //   引き続き担う。
    const std::int64_t diagNowTicks = juce::Time::getHighResolutionTicks();
    const std::int64_t diagIntervalTicks = juce::Time::secondsToHighResolutionTicks(1.0);
    const std::int64_t diagLastTicks = convo::consumeAtomic(rtAuxMutable_.lastEvidenceEmitHighResTicks, std::memory_order_acquire);
    const bool diagTickDue = (diagLastTicks == 0 || (diagNowTicks - diagLastTicks) >= diagIntervalTicks);
    if (diagTickDue)
    {
        debugRuntime_.emitCIArtifacts();
        debugRuntime_.emitHBTrace();
    }
    emitEvidenceTickNonRt(false);
}

void AudioEngine::onRuntimeRetiredNonRt(const RuntimePublishWorld* world) noexcept
{
    ASSERT_NON_RT_THREAD();

    if (world == nullptr)
        return;

    // ★ P3-B: World 退役を監査記録
    worldLifecycleAudit_.onWorldRetired(world->worldId, world->publication.epoch);

    // ★ C-2: Pipeline Ledger 復旧 — World 退役を Orchestrator に通知
    if (runtimeOrchestrator_) {
        runtimeOrchestrator_->notifyWorldRetired(world->worldId);
    }

    debugRuntime_.recordHBEdge(200u,
                               300u,
                               static_cast<std::uint64_t>(world->runtimeVersion),
                               static_cast<std::uint64_t>(world->generation),
                               static_cast<int>(std::memory_order_acq_rel));

    if (shutdownRuntime_.isShutdownInProgress())
        shutdownRuntime_.markPostStopEnqueue();

    runtimePublicationBridge_.retire(convo::isr::RetireAuthority::Granted,
                                     convo::isr::RuntimeBoundary::NonRTWorld,
                                     world);

    const std::uint32_t slot = static_cast<std::uint32_t>(world->generation % 256u);
    // ★ B-1.6: truncation 削除（uint64_t 化により情報損失ゼロ）
    std::uint64_t generation = world->generation;
    if (generation == 0u)
        generation = 1u;

    convo::isr::RetireIntent intent{};
    intent.dspSlot = slot;
    intent.generation = generation;
    intent.retireEpoch = static_cast<std::uint64_t>(world->generation);

    worldAuthority_.lifetime().emitRetireIntentNonRT(intent);
    // ★ work88 (P2-1 §1.1.5): setPendingIntentCount による RetireIntent 混入は廃止。
    //   pendingIntentCount_ は Observe/Quarantine/Recovery の transport residency 専用
    //   （reservation ベースで Coordinator 内部が維持）。
    // ★ dash2 §1.4 (B0): setRetireBacklogCount による Coordinator へのスナップショット上書きを撤去。
    //   RetireIntent 滞留（lifetime().pendingIntentCount()）は AudioEngine::isFullyDrained（Layer 1）が
    //   直接参照して判定する（dash2 §1.4 設計方針 — isFullyDrained は実測値を直接判定）。
    const auto pendingIntents = worldAuthority_.lifetime().dequeuePendingRetireIntents();
    convo::publishAtomic(pendingRetireGenerationCount_, static_cast<std::uint64_t>(pendingIntents.size()), std::memory_order_release);

    const auto updateMinMetric = [](std::atomic<std::uint64_t>& dst, std::uint64_t value) noexcept
    {
        auto observed = convo::consumeAtomic(dst, std::memory_order_acquire);
        while ((observed == 0 || value < observed)
               && !convo::compareExchangeAtomic(dst,
                                                observed,
                                                value,
                                                std::memory_order_acq_rel,
                                                std::memory_order_acquire))
        {
        }
    };

    const auto updateMaxMetric = [](std::atomic<std::uint64_t>& dst, std::uint64_t value) noexcept
    {
        auto observed = convo::consumeAtomic(dst, std::memory_order_acquire);
        while (value > observed
               && !convo::compareExchangeAtomic(dst,
                                                observed,
                                                value,
                                                std::memory_order_acq_rel,
                                                std::memory_order_acquire))
        {
        }
    };

    std::uint64_t pendingMinGeneration = 0;
    std::uint64_t pendingMaxGeneration = 0;
    for (const auto& pending : pendingIntents)
    {
        if (pending.dspSlot == UINT32_MAX)
            continue;

        const auto generationValue = static_cast<std::uint64_t>(pending.generation);
        if (pendingMinGeneration == 0 || generationValue < pendingMinGeneration)
            pendingMinGeneration = generationValue;
        if (generationValue > pendingMaxGeneration)
            pendingMaxGeneration = generationValue;
    }

    if (pendingMinGeneration != 0)
    {
        updateMinMetric(oldestPendingGeneration_, pendingMinGeneration);
        updateMinMetric(oldestRetirePendingGeneration_, pendingMinGeneration);
    }
    if (pendingMaxGeneration != 0)
        updateMaxMetric(newestPendingGeneration_, pendingMaxGeneration);

    const double nowMs = juce::Time::getMillisecondCounterHiRes();
    if (!pendingIntents.empty())
    {
        auto firstSeen = convo::consumeAtomic(oldestPendingFirstSeenMs_, std::memory_order_acquire);
        if (firstSeen <= 0.0)
        {
            convo::publishAtomic(oldestPendingFirstSeenMs_, nowMs, std::memory_order_release);
            firstSeen = nowMs;
        }
        convo::publishAtomic(oldestPendingAge_, std::max(0.0, nowMs - firstSeen), std::memory_order_release);
    }
    else
    {
        convo::publishAtomic(oldestPendingFirstSeenMs_, 0.0, std::memory_order_release);
        convo::publishAtomic(oldestPendingAge_, 0.0, std::memory_order_release);
    }

    const double oldestPendingAgeMs = convo::consumeAtomic(oldestPendingAge_, std::memory_order_acquire);
    const std::uint64_t maxRetireDeferralEpochs = convo::consumeAtomic(maxRetireDeferralEpochs_, std::memory_order_acquire);
    const double maxRetireWallClockMs = convo::consumeAtomic(maxRetireWallClockMs_, std::memory_order_acquire);
    const bool transitionSemanticMismatch = !hasEquivalentTransitionSemantic(*world);
    if (transitionSemanticMismatch)
    {
        diagLog("[ISR][Leak-04-Guard] transition semantic mismatch on retire path: execution.transitionActive="
            + juce::String(world->execution.transitionActive ? 1 : 0)
            + " topology.fadingRuntimeUuid="
            + juce::String(static_cast<juce::int64>(world->topology.fadingRuntimeUuid)));
        worldAuthority_.lifetime().requestRollback();
    }

    const bool hasAnyPendingTransition = (world->topology.fadingRuntimeUuid != 0) || !pendingIntents.empty();

    for (const auto& pending : pendingIntents)
    {
        if (pending.dspSlot == UINT32_MAX)
            continue;

        const auto pendingGeneration = static_cast<std::uint64_t>(pending.generation);
        const auto maxObservedGeneration = convo::consumeAtomic(youngestObservedGeneration_, std::memory_order_acquire);
        const auto callbackActiveCount = convo::consumeAtomic(rtLocalState_.audioCallbackActiveCount, std::memory_order_acquire);
        const bool graceCompleted = worldAuthority_.lifetime().isGracePeriodCompleted(pendingGeneration,
                                             maxObservedGeneration,
                                             callbackActiveCount);
        const bool pendingIntentOwned = (pending.dspSlot != UINT32_MAX);
        const auto* currentPublished = worldAuthority_.consumeWorldHandle();
        const bool authoritativeOwnershipReleased = (currentPublished != world);
        const std::uint64_t retireDeferralEpochs = (maxObservedGeneration > pendingGeneration)
            ? (maxObservedGeneration - pendingGeneration)
            : 0u;
        const bool exceededDeferralThresholds = worldAuthority_.lifetime().hasExceededDeferralThresholds(retireDeferralEpochs,
                                                                                                oldestPendingAgeMs,
                                                                                                maxRetireDeferralEpochs,
                                                                                                maxRetireWallClockMs);

        const auto pendingSlot = static_cast<std::uint32_t>(pending.dspSlot & 0xFFu);
        worldAuthority_.lifetime().acknowledgeRetireCoordination(pending);
        worldAuthority_.lifetime().emitIntent(pendingSlot, pending.generation);
        worldAuthority_.lifetime().enqueueRetire(pendingSlot);
        worldAuthority_.lifetime().settleEpoch(pendingSlot);
        if (exceededDeferralThresholds)
        {
            convo::fetchAddAtomic(retireEscalationCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
            quarantineSlot(pendingSlot, generation, convo::isr::QuarantineReason::RetireDeferralTimeout);

            const bool noReader = graceCompleted;
            const bool noExecutorReference = authoritativeOwnershipReleased;
            const bool noPendingTransition = !hasAnyPendingTransition;
            if (worldAuthority_.lifetime().canReclaimAfterEscalation(noReader,
                                                           noExecutorReference,
                                                           noPendingTransition))
            {
                worldAuthority_.lifetime().reclaim(pendingSlot);
            }
        }
        else if (worldAuthority_.lifetime().canTransitionRetirePendingToFree(graceCompleted,
                                                                    pendingIntentOwned,
                                                                    authoritativeOwnershipReleased))
        {
            worldAuthority_.lifetime().reclaim(pendingSlot);
        }
        else
        {
            quarantineSlot(pendingSlot, generation, convo::isr::QuarantineReason::RetireDeferralTimeout);
        }
    }

    convo::fetchAddAtomic(retiredWorldCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    updateMinMetric(oldestRetiredGeneration_, world->generation);

    // ★ work88 (P2-1 §1.1.5): setPendingIntentCount による RetireIntent 混入は廃止（同上）。
    // ★ dash2 §1.4 (B0): setRetireBacklogCount による Coordinator へのスナップショット上書きを撤去。
    //   RetireIntent 滞留は Layer 1（AudioEngine::isFullyDrained）が実測で判定する。
    emitEvidenceTickNonRt(false);

    // ★★★ PR1: Quarantineスロット再評価 — 前回Case Cで隔離されたスロットの解放条件を再確認
    {
        const auto maxObservedGeneration = convo::consumeAtomic(
            youngestObservedGeneration_, std::memory_order_acquire);
        const auto callbackActiveCount = convo::consumeAtomic(
            rtLocalState_.audioCallbackActiveCount, std::memory_order_acquire);

        for (uint32_t qslot = 0; qslot < convo::isr::DSPHandleRuntime::MAX_DSP_SLOTS; ++qslot) {
            if (!dspQuarantineManager_.isActive(qslot))
                continue;
            if (worldAuthority_.lifetime().laneOf(qslot) != convo::isr::RetireLane::Quarantine)
                continue;

            // 条件: Grace完了（このworldより新しい世代が観測されている、またはコールバック停止）
            const bool graceCompleted = worldAuthority_.lifetime().isGracePeriodCompleted(
                static_cast<uint64_t>(world->generation),
                maxObservedGeneration,
                callbackActiveCount);
            if (!graceCompleted)
                continue;

            // 3系統解放（quarantineSlot の逆順）
            // F-2 (2026-10-25): destroy the handle slot first. If a pin is still held,
            // destroyQuarantineSlot() changes NOTHING (state stays Quarantined), so the
            // whole 3-store teardown must be retried on a later tick. Reclaiming the
            // world lane or clearing the quarantine flag here would make the
            // grace/lane guard skip this slot forever (permanent leak).
            if (!dspHandleRuntime_.destroyQuarantineSlot(qslot, 0))
                continue;
            worldAuthority_.lifetime().reclaim(qslot);                          // 系統③: レーン解放
            dspQuarantineManager_.reclaimSlot(qslot, 0);              // 系統②: フラグ解放
        }
    }
}

void AudioEngine::emitEvidenceTickNonRt(bool force) noexcept
{
    const std::int64_t nowTicks = juce::Time::getHighResolutionTicks();
    const std::int64_t minIntervalTicks = juce::Time::secondsToHighResolutionTicks(1.0);
    const std::int64_t lastTicks = convo::consumeAtomic(rtAuxMutable_.lastEvidenceEmitHighResTicks, std::memory_order_acquire);

    if (!force && lastTicks != 0 && (nowTicks - lastTicks) < minIntervalTicks)
        return;

    convo::publishAtomic(rtAuxMutable_.lastEvidenceEmitHighResTicks, nowTicks, std::memory_order_release);

    const auto evidenceRoot = std::filesystem::current_path() / "evidence";

    // ★ C-4: Orchestrator 健全性スナップショット (1秒周期)
    if (runtimeOrchestrator_) {
        const uint64_t reclaimed = m_retireRouter
            ? m_retireRouter->reclaimSuccessCount() : 0;
        runtimeOrchestrator_->publishHealthSnapshot(reclaimed);
    }

    // ★ A-7: EBR Queue Visibility 統計を epoch_reclaim_audit.json に出力 (tmp+rename)
    {
        const auto audit = collectDrainAudit();
        const auto evidencePath = evidenceRoot / "epoch_reclaim_audit.json";
        const auto tmpPath = evidenceRoot / "epoch_reclaim_audit.json.tmp";
        std::error_code ec;
        std::filesystem::create_directories(evidenceRoot, ec);
        if (!ec) {
            std::ofstream file(tmpPath, std::ios::binary | std::ios::trunc);
            if (file.is_open()) {
                file << "{\n";
                file << "  \"reclaimAttemptCount\": " << audit.reclaimAttemptCount << ",\n";
                file << "  \"reclaimSuccessCount\": " << audit.reclaimSuccessCount << ",\n";
                file << "  \"overflowCount\": " << audit.overflowCount << "\n";
                file << "}\n";
                file.close();
                if (!file.fail()) {
                    std::filesystem::rename(tmpPath, evidencePath, ec);
                }
            }
        }
        std::filesystem::remove(tmpPath, ec);
    }

    worldAuthority_.lifetime().emitRetireTimeline(evidenceRoot / "retire_timeline.json");

    // ★ B-11 A-4: テレメトリ snapshot を非 RT の証跡 tick（1 秒周期）で取り、Exporter へ渡す。
    //   RT 経路にはロックも確保も追加しない。Snapshot が取れない構成では nullptr を渡し、
    //   Exporter が「未測定（理由つき）」を書く。
    convo::isr::TelemetryRecorder::TelemetrySnapshot telemetrySnapshot {};
    const convo::isr::TelemetryRecorder::TelemetrySnapshot* telemetryPtr = nullptr;
    if (runtimeOrchestrator_ != nullptr)
    {
        telemetrySnapshot = runtimeOrchestrator_->telemetryRecorder().captureSnapshot();
        telemetryPtr = &telemetrySnapshot;
    }

    // ★ B-11 A-3: 強制証跡モードでは Release でも全 artifact を書く（live 検証の run だけ）。
    evidenceExporter_.exportEvidence(telemetryPtr, 0, convo::isr::isForceEvidenceEmission());
    worldLifecycleAudit_.tryDumpPeriodic();

    // ★ T1 (D86): World retirement observation telemetry の export（window-tagged・1 秒周期）。
    //   observedOutstandingEstimate / Max / window tag を evidence に書き出す（観測値のみ・authority 非依存・D83 #7）。
    //   ★ T1 (D91): Closed window snapshot を immutable 読み取りで出力（D91 基準 10・export race 対策・監視項目 4）。
    {
        auto& telemetry = worldRetirementTelemetry();
        const auto estimate = telemetry.observedOutstandingEstimate();
        const auto maxObserved = telemetry.observedOutstandingMax();
        const auto tag = static_cast<int>(telemetry.windowTag());
        const auto snap = telemetry.lastClosedSnapshot();
        // ★ T1 (D98): reference observer（T_w = reference max・event-driven・D94）を取得（O_w と同一 windowId で比較）。
        const auto refMax = worldRetirementReference_.referenceMax();
        const auto refAcquire = worldRetirementReference_.referenceAcquireCount();
        const auto refRelease = worldRetirementReference_.referenceReleaseCount();
        const auto evidencePath = evidenceRoot / "world_retirement_telemetry.json";
        const auto tmpPath = evidenceRoot / "world_retirement_telemetry.json.tmp";
        std::error_code ec;
        std::filesystem::create_directories(evidenceRoot, ec);
        if (!ec) {
            std::ofstream file(tmpPath, std::ios::binary | std::ios::trunc);
            if (file.is_open()) {
                file << "{\n";
                file << "  \"acquireObserved\": " << telemetry.acquireObserved() << ",\n";
                file << "  \"releaseObserved\": " << telemetry.releaseObserved() << ",\n";
                file << "  \"observedOutstandingEstimate\": " << estimate << ",\n";
                file << "  \"observedOutstandingMax\": " << maxObserved << ",\n";   // accumulated（D91 基準 8）
                file << "  \"windowTag\": " << tag << ",\n";
                file << "  \"windowTagName\": \"" << convo::isr::windowTagName(tag) << "\",\n";
                file << "  \"measurementWindow\": ";
                if (snap.valid != 0) {
                    file << "{\n";
                    file << "    \"windowId\": " << snap.windowId << ",\n";
                    file << "    \"startAcquire\": " << snap.startAcquire << ",\n";
                    file << "    \"startRelease\": " << snap.startRelease << ",\n";
                    file << "    \"endAcquire\": " << snap.endAcquire << ",\n";
                    file << "    \"endRelease\": " << snap.endRelease << ",\n";
                    file << "    \"finalEstimate\": " << snap.finalEstimate << ",\n";
                    file << "    \"windowMax\": " << snap.windowMax << ",\n";       // bounded（D91 基準 8）
                    file << "    \"windowStartTimestampUs\": " << snap.windowStartTimestampUs << ",\n";
                    file << "    \"windowEndTimestampUs\": " << snap.windowEndTimestampUs << ",\n";
                    file << "    \"sampleCount\": " << snap.sampleCount << ",\n";
                    file << "    \"maxSamplingGapUs\": " << snap.maxSamplingGapUs << ",\n";
                    file << "    \"missedTickCount\": " << snap.missedTickCount << ",\n";
                    file << "    \"counterWrapped\": " << snap.counterWrapped << "\n";   // 診断のみ（D91 基準 9）
                    file << "  },\n";
                } else {
                    file << "null,\n";
                }
                // ★ T1 (D98): reference observer（T_w・event-driven・D94）。E_w = T_w - O_w は診断のみ（M の安全側根拠にしない）。
                file << "  \"referenceObserver\": {\n";
                file << "    \"referenceAcquireCount\": " << refAcquire << ",\n";
                file << "    \"referenceReleaseCount\": " << refRelease << ",\n";
                file << "    \"referenceOutstanding\": " << (static_cast<std::int64_t>(refAcquire) - static_cast<std::int64_t>(refRelease)) << ",\n";
                file << "    \"referenceMax\": " << refMax << ",\n";                    // T_w
                file << "    \"Ew\": " << (refMax - maxObserved) << "\n";               // E_w = T_w - O_w（診断のみ）
                file << "  }\n";
                file << "}\n";
                file.close();
                if (!file.fail()) {
                    std::filesystem::rename(tmpPath, evidencePath, ec);
                }
            }
        }
        std::filesystem::remove(tmpPath, ec);
    }
}

// [PR-3/3A] Orchestrator 経路のみ。Deferred は submitPublishRequest が自動 enqueue する。
// Phase2: DSPHandle 事前登録 (Execution Path Handle Normalization)
void AudioEngine::enqueuePublicationIntentForRuntimeCommit(DSPCore* newDSP,
                                                           int generation,
                                                           const convo::RuntimeBuildSnapshot& sealedSnapshot,
                                                           const convo::BuildAnalysis& buildAnalysis,
                                                           const convo::OversamplingResult& oversamplingResult,
                                                           const convo::BuildDiagnostics& buildDiagnostics,
                                                           std::uint64_t recoveryObligationId)
{
    if (newDSP == nullptr)
        return;

    // ★ work88 (六次レビュー — Recovery 発行経路の配線漏れ修正):
    //   quarantine 検出時の Recovery buildSource 引当用に、最新の publish 構成 snapshot を保持。
    //   publish 成功/失敗に関わらず「最新の build 要求」として記録（Recovery semantic =
    //   現在のユーザー構成を再 build + quarantined 除外。失敗時は Recovery build も失敗し、
    //   次回 publish 成功で復旧する — 正常動作）。
    {
        std::lock_guard<std::mutex> lock(currentBuildSnapshotMutex_);
        currentBuildSnapshot_ = sealedSnapshot;
    }

    // Phase2: commit 時に DSPHandle を事前登録する
    auto handle = registerDSPHandleForRuntime(newDSP);

    convo::isr::PublicationAdmission::PublishRequest req;
    req.newDSP = handle;
    req.generation = generation;
    req.sealedSnapshot = sealedSnapshot;
    req.buildAnalysis = buildAnalysis;
    req.oversamplingResult = oversamplingResult;
    req.buildDiagnostics = buildDiagnostics;
    req.recoveryObligationId = recoveryObligationId;   // ★ D105-R5-8: carry obligation id to completion
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    {
        diagLog("[D133] enqueue gen=" + juce::String(req.generation)
            + " irLoaded=" + juce::String(static_cast<int>(req.sealedSnapshot.irLoaded))
            + " irFinalized=" + juce::String(static_cast<int>(req.sealedSnapshot.irFinalized))
            + " sealed=" + juce::String(static_cast<int>(req.sealedSnapshot.sealed)));
    }
#endif

    // ★ D162-1R-B: generation stamp + retained 時点の実測 footprint 再取得。
    //   NUC / irData は DSPCore::prepare 後の rebuildAllIRsSynchronous（RebuildThread）で
    //   構築されるため、construct 時の値では NUC=0。ここ（enqueue 時点）で全 generation
    //   （published / non-published 両方）の実測値を上書き保存する。非 publish DSP は
    //   retire/destroy されないため、この保存値が [DSP_DESTROY_FOOTPRINT] と突合される。
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    {
        newDSP->diagGeneration.store(static_cast<std::uint64_t>(generation), std::memory_order_relaxed);
        newDSP->diagFootprint = newDSP->diagCaptureFootprint();
        newDSP->diagFootprintCaptured = true;
        // ★ WORK113 変更1: enqueue 時点の実測値で識別レジストリを更新する（NUC / irData 反映）。
        convo::diag::registry().coreMeasured(
            newDSP->runtimeUuid, newDSP->diagFootprint.total(),
            static_cast<std::uint64_t>(generation));
        const auto& fp = newDSP->diagFootprint;
        diagLog(juce::String::formatted(
            "[DSP_ALLOC] dsp=%p gen=%llu kind=convolver bytes=%zu", (void*)newDSP,
            (unsigned long long)generation, fp.convolver));
        diagLog(juce::String::formatted(
            "[DSP_ALLOC] dsp=%p gen=%llu kind=irData bytes=%zu", (void*)newDSP,
            (unsigned long long)generation, fp.irData));
        diagLog(juce::String::formatted(
            "[DSP_ALLOC] dsp=%p gen=%llu kind=nuc bytes=%zu", (void*)newDSP,
            (unsigned long long)generation, fp.nuc));
        diagLog(juce::String::formatted(
            "[DSP_ALLOC] dsp=%p gen=%llu kind=ipp bytes=%zu", (void*)newDSP,
            (unsigned long long)generation, fp.ipp));
        diagLog(juce::String::formatted(
            "[DSP_ALLOC] dsp=%p gen=%llu kind=latency bytes=%zu", (void*)newDSP,
            (unsigned long long)generation, fp.latency));
        diagLog(juce::String::formatted(
            "[DSP_ALLOC] dsp=%p gen=%llu kind=eq bytes=%zu", (void*)newDSP,
            (unsigned long long)generation, fp.eq));
        diagLog(juce::String::formatted(
            "[DSP_FOOTPRINT] dsp=%p gen=%llu phase=retained convolver=%zu irData=%zu nuc=%zu ipp=%zu latency=%zu eq=%zu oversampler=UNMEASURED loudness=UNMEASURED truePeak=UNMEASURED other=%zu TOTAL=%zu",
            (void*)newDSP,
            (unsigned long long)generation,
            fp.convolver, fp.irData, fp.nuc, fp.ipp, fp.latency, fp.eq,
            fp.other, fp.total()));
    }
#endif
    runtimeOrchestrator_->submitPublishRequest(req);

    // DSP commit 完了時に DSPReady を常に enqueue する。
    // processLearningCommands の DSPReady ハンドラが
    // learningRuntimeState に応じて適切に処理する。
    // (WaitingForDSP の場合は学習再開、Idle/Running の場合は何もしない)
    const LearningCommand dspReadyCmd {
        LearningCommand::Type::DSPReady,
        false,
        convo::consumeAtomic(pendingLearningMode, std::memory_order_acquire),
        pendingIRGeneration
    };
    enqueueLearningCommand(dspReadyCmd);
}
