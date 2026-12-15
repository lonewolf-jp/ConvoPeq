#include <JuceHeader.h>
#include "AudioEngine.h"
#include "DiagnosticsConfig.h"
#include "RuntimePublicationOrchestrator.h"
#include "ISRDSPQuarantineTransaction.h"

#include <filesystem>
#include <fstream>  // ★ A-7: epoch_reclaim_audit.json 出力用
#include <system_error>  // ★ A-7: std::error_code
#include <thread>         // ★ 段階2: flush guard の timeout 待ち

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
        emitOwnershipClosureEvidenceNonRt();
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
    {
        // ★ 段階4: トポロジが無い publish は tier 評価の対象外。descriptor を作らず、
        //   評価成功として数えない（skippedEmptyTopology だけを増やす）。
        convo::isr::PayloadTierAggregateObservation emptyObservation;
        emptyObservation.emptyTopology = true;
        payloadTierRecorder_.recordAggregate (emptyObservation);
        return true;
    }

    // ★ 段階2: descriptor の構築は makeClosureDescriptorFromWorld に集約する
    //   （precheck と publish 後の証跡が同じ関数を使う。内容は従来と同一）。
    const convo::isr::PayloadClosureDescriptor closure = makeClosureDescriptorFromWorld (world);

    convo::isr::TieredPayloadDescriptor descriptor{};
    descriptor.tier = hasTransitionNext
        ? convo::isr::PayloadTier::ImmutableShared
        : convo::isr::PayloadTier::InlineImmutable;
    descriptor.requiresRT = false;
    descriptor.hasExternalResource = false;
    descriptor.pinnedLifetime = true;

    const bool closureValid = closureGraphWalker_.validateGraph(closure);

    // ★ 段階4: aggregate precheck の内訳を受け取る（判定は 1 回だけ）。
    convo::isr::RuntimeIntentCoordinator::PrecheckResult precheckResult;
    const bool precheckValid = precheckRuntimePublicationDetailed (closure, descriptor, precheckResult);

    // ★ 段階4: aggregate validator の実測を記録する。family 別の判定ではない。
    convo::isr::PayloadTierAggregateObservation aggregateObservation;
    aggregateObservation.descriptorBuilt = true;
    aggregateObservation.closureValidated = precheckResult.closureValidated;
    aggregateObservation.closureValid = precheckResult.closureValid;
    aggregateObservation.tierEvaluated = precheckResult.tierEvaluated;
    aggregateObservation.tierRejectReason = precheckResult.tierRejectReason;
    aggregateObservation.allowed = precheckValid;
    payloadTierRecorder_.recordAggregate (aggregateObservation);

    // walker と precheck 内 ClosureValidator は同じ closure を同じ判定器に通す。
    // 食い違ったら観測の前提が壊れているので、観測失敗として数える（設計 §4.2）。
    if (closureValid != precheckResult.closureValid)
        payloadTierRecorder_.recordObservationFailure();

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
    // ★ 段階3修正2 (3-1): 記録は上で完了。出力は non RT のこの経路で、root を gate で守って行う。
    flushShadowCompareCadenceNonRt();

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
    // ★ Phase 5 IRFix-R: 公開 World の convolver 投影を「committed」として記録する。
    //   これらは従来 reset だけで、commit 時に更新されていなかった。未更新だと
    //   convolverParamsChanged が常に needsStructuralRebuild=true と判断し、
    //   失敗した IR ロードの通知でも rebuild 要求が出る（STG-6-D1 違反の原因）。
    convo::publishAtomic(lastCommittedConvolverHasIr_, world.dspProjection.irLoaded, std::memory_order_release);
    convo::publishAtomic(lastCommittedConvolverStructuralHash_, world.dspProjection.structuralHash, std::memory_order_release);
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
        // ★ 段階3修正 (Major 2C): root は evidenceRoot_。gate 保持中に DebugRuntime へ渡す。
        emitDebugEvidenceArtifactsNonRt();
    }
    // ★ 段階2: 証跡の登録は emit より前（emit の中の exporter が最新 ticket を見るため）。
    const auto closureReg = noteClosurePublishBeginNonRt (world);

    emitEvidenceTickNonRt(false);

    // ★ 段階2: descriptor の構築は emit の後（publish callback 内で I/O をしない）。
    noteClosureEvidenceDescriptorNonRt (world, closureReg);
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

    // ★ Issue #321: world lifetime と DSP handle lifetime を分離する。
    //   world retire の 256 レーン index は world generation から導くが、これは
    //   DSPHandleRuntime の slot ではない。実 DSP handle を持たない world retire は
    //   hasDspHandle=false とし、DSPHandleRuntime / DSPQuarantineManager の quarantine を
    //   一切起動しない（world lane のみ進める）。
    const std::uint32_t worldLaneSlot = static_cast<std::uint32_t>(world->generation % 256u);
    // ★ B-1.6: truncation 削除（uint64_t 化により情報損失ゼロ）
    std::uint64_t worldGeneration = world->generation;
    if (worldGeneration == 0u)
        worldGeneration = 1u;

    convo::isr::RetireIntent intent{};
    intent.dspSlot = worldLaneSlot;
    intent.generation = worldGeneration;
    intent.retireEpoch = static_cast<std::uint64_t>(world->generation);
    intent.hasDspHandle = false;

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
            if (pending.hasDspHandle)
            {
                // ★ Issue #321: generation は外側の world generation ではなく、
                //   この pending handle に対応する generation を使う。
                (void)quarantineSlot(pendingSlot, pendingGeneration,
                                     convo::isr::QuarantineReason::RetireDeferralTimeout);
            }
            else
            {
                // world lane only（DSP handle lifetime には触れない）。
                worldAuthority_.lifetime().quarantine(pendingSlot);
            }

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
            if (pending.hasDspHandle)
            {
                (void)quarantineSlot(pendingSlot, pendingGeneration,
                                     convo::isr::QuarantineReason::RetireDeferralTimeout);
            }
            else
            {
                // world lane only（DSP handle lifetime には触れない）。
                worldAuthority_.lifetime().quarantine(pendingSlot);
            }
        }
    }

    convo::fetchAddAtomic(retiredWorldCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    updateMinMetric(oldestRetiredGeneration_, world->generation);

    // ★ work88 (P2-1 §1.1.5): setPendingIntentCount による RetireIntent 混入は廃止（同上）。
    // ★ dash2 §1.4 (B0): setRetireBacklogCount による Coordinator へのスナップショット上書きを撤去。
    //   RetireIntent 滞留は Layer 1（AudioEngine::isFullyDrained）が実測で判定する。
    emitEvidenceTickNonRt(false);

    // ★★★ PR1 / Issue #321: Quarantineスロット再評価 — 前回Case Cで隔離されたスロットの解放条件を再確認
    {
        std::lock_guard<std::recursive_mutex> transaction(
            convo::isr::dspQuarantineTransactionMutex());
        const auto maxObservedGeneration = convo::consumeAtomic(
            youngestObservedGeneration_, std::memory_order_acquire);
        const auto callbackActiveCount = convo::consumeAtomic(
            rtLocalState_.audioCallbackActiveCount, std::memory_order_acquire);

        for (uint32_t qslot = 0; qslot < convo::isr::DSPHandleRuntime::MAX_DSP_SLOTS; ++qslot) {
            const auto lane = worldAuthority_.lifetime().laneOf(qslot);
            if (dspQuarantineManager_.isActive(qslot)) {
                if (lane != convo::isr::RetireLane::Quarantine)
                    continue;

                // 条件: Grace完了（このworldより新しい世代が観測されている、またはコールバック停止）
                const bool graceCompleted = worldAuthority_.lifetime().isGracePeriodCompleted(
                    static_cast<uint64_t>(world->generation),
                    maxObservedGeneration,
                    callbackActiveCount);
                if (!graceCompleted)
                    continue;

                // ★ Issue #321: cleanup は truth store に記録された実 generation を渡す。
                //   expectedGeneration=0 の無条件許容は廃止。destroy が失敗したら
                //   3系統（truth/runtime/lane）のいずれも解放しない。
                const auto entry = dspQuarantineManager_.getEntry(qslot);
                if (!entry.has_value() || entry->generation == 0)
                    continue;
                const std::uint64_t expectedGeneration = entry->generation;

                if (!dspHandleRuntime_.destroyQuarantineSlot(qslot, expectedGeneration))
                {
                    // retry / invalidate が先に runtime だけ終端済みなら、
                    // 同じ generation の Reclaimed を確認して lane/truth を回収する。
                    if (!dspHandleRuntime_.isReclaimed({ qslot, expectedGeneration }))
                        continue;
                }
                worldAuthority_.lifetime().reclaim(qslot);                          // 系統③: レーン解放
                (void)dspQuarantineManager_.reclaimSlot(qslot, expectedGeneration); // 系統②: フラグ解放
                continue;
            }

            // ★ Issue #321: truth store が active でない lane Quarantine は world retire の
            //   256 レーン（DSP handle ではない）。DSP runtime には触れず、grace 完了後に
            //   world lane のみ回収する。
            if (lane == convo::isr::RetireLane::Quarantine)
            {
                const bool graceCompleted = worldAuthority_.lifetime().isGracePeriodCompleted(
                    static_cast<uint64_t>(world->generation),
                    maxObservedGeneration,
                    callbackActiveCount);
                if (graceCompleted)
                    worldAuthority_.lifetime().reclaim(qslot);
            }
        }
    }
}


//=== 段階2: closure evidence（実測化）の実装 ===//

void AudioEngine::bumpRootSwitchFailure() noexcept
{
    convo::fetchAddAtomic (closureEvidenceRootSwitchFailureCount_, std::uint64_t { 1 },
                           std::memory_order_relaxed);
}

void AudioEngine::bumpSlotExhausted() noexcept
{
    convo::fetchAddAtomic (closureEvidenceSlotExhaustedCount_, std::uint64_t { 1 },
                           std::memory_order_relaxed);
}

void AudioEngine::bumpReopenFailure() noexcept
{
    convo::fetchAddAtomic (closureEvidenceReopenFailureCount_, std::uint64_t { 1 },
                           std::memory_order_relaxed);
}

void AudioEngine::bumpGateFailure() noexcept
{
    evidenceRootGate_.noteGateFailure();
}

convo::isr::PayloadClosureDescriptor
AudioEngine::makeClosureDescriptorFromWorld (const RuntimePublishWorld& world) const
{
    // precheck（runPublicationPrecheckNonRt）と publish 後の証跡構築が共有する。
    // 内容は従来の precheck 内構築と同一（node 順・edges 順・closureId の導出）。
    convo::isr::PayloadClosureDescriptor closure {};
    closure.closureId = static_cast<std::uint32_t>((world.generation != 0)
        ? world.generation
        : 1u);

    const bool hasActive = (world.topology.runtimeUuid != 0);
    const bool hasFading = (world.topology.fadingRuntimeUuid != 0);
    const bool hasTransitionNext = (world.topology.fadingRuntimeUuid != 0);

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

    return closure;
}

AudioEngine::ClosurePublishRegistration
AudioEngine::noteClosurePublishBeginNonRt (const RuntimePublishWorld& world) noexcept
{
    if (! convo::consumeAtomic (closureEvidenceEnabled_, std::memory_order_relaxed))
        return {};

    if (! evidenceRootGate_.enterPublish())
        return {};

    // 早期 return でも active_ を戻す。noteInFlight_ は登録を返すときだけ descriptor 側が戻す。
    PublishGateLeave gateLeave { evidenceRootGate_ };

    // closure topology が空の publish は登録しない（§7.11）。終了処理の idle publish が
    // これに当たり、直前まで測れていた artifact を measured=false にしない。
    const bool hasClosureTopology = (world.topology.runtimeUuid != 0u
                                     || world.topology.fadingRuntimeUuid != 0u);
    if (! hasClosureTopology)
    {
        convo::fetchAddAtomic (closureEvidenceEmptyTopologyPublishCount_, std::uint64_t { 1 },
                               std::memory_order_relaxed);
        evidenceRootGate_.noteEnd();               // 登録しないので noteInFlight も戻す
        return {};
    }

    const std::uint64_t ticket = convo::isr::acquireEvidenceTicket();
    convo::isr::ClosureArtifactStore::instance().notePublishedTicket (closureEvidenceSlot_, ticket);

    waitAtPublishPausePoint (1);                   // テスト専用（マクロの内側）

    ClosurePublishRegistration reg;
    reg.ticket = ticket;
    reg.scopeId = convo::isr::currentEvidenceScopeId();
    reg.counted = true;
    return reg;
}

void AudioEngine::noteClosureEvidenceDescriptorNonRt (const RuntimePublishWorld& world,
                                                      ClosurePublishRegistration reg) noexcept
{
    // 早期 return でも例外でも noteInFlight を戻す。
    NoteEnd noteEnd { *this, reg.counted };

    if (reg.ticket == 0)
    {
        // ★ 段階4: closure evidence の登録が無かったトポロジ付き publish は、
        //   payload tier の観測機会を失ったものとして数える（測定失敗にはしない）。
        if (world.topology.runtimeUuid != 0u || world.topology.fadingRuntimeUuid != 0u)
            payloadTierRecorder_.recordObservationSkipped();

        return;
    }

    waitAtPublishPausePoint (2);                   // テスト専用（マクロの内側）

    try
    {
        auto descriptor = makeClosureDescriptorFromWorld (world);
        if (descriptor.nodes.empty())
        {
            convo::fetchAddAtomic (closureEvidenceEmptyDescriptorCount_, std::uint64_t { 1 },
                                   std::memory_order_relaxed);
            payloadTierRecorder_.recordObservationFailure();
            return;
        }

        // ★ 段階4: family role と node tier は descriptor 構築直後に 1 回だけ記録する。
        //   pending slot は単一で後続 publish に上書きされるため、flush 時に集計しない。
        payloadTierRecorder_.recordPublishedClosure (
            makePayloadTierPublishedObservation (world, descriptor));

        const std::uint32_t closureId = descriptor.closureId;

        if (! lockClosureEvidence())
        {
            convo::fetchAddAtomic (closureEvidenceLockFailureCount_, std::uint64_t { 1 },
                                   std::memory_order_relaxed);
            return;
        }

        // lock 保持中の例外でも unlock する。
        struct UnlockOnExit
        {
            std::mutex& mutex;
            ~UnlockOnExit() noexcept { mutex.unlock(); }
        } unlockOnExit { closureEvidenceMutex_ };

        if (closureEvidencePending_.present)
            convo::isr::ClosureArtifactStore::instance().recordPendingOverwrite();

        closureEvidencePending_.descriptor = std::move (descriptor);
        closureEvidencePending_.generation = world.generation;
        closureEvidencePending_.sequenceId = world.publication.sequenceId;
        closureEvidencePending_.closureId = closureId;
        closureEvidencePending_.ticket = reg.ticket;
        closureEvidencePending_.scopeId = reg.scopeId;
        closureEvidencePending_.present = true;
    }
    catch (...)
    {
        convo::fetchAddAtomic (closureEvidenceBuildFailureCount_, std::uint64_t { 1 },
                               std::memory_order_relaxed);
        payloadTierRecorder_.recordObservationFailure();
    }
}

convo::isr::PayloadTierPublishedObservation
AudioEngine::makePayloadTierPublishedObservation (const RuntimePublishWorld& world,
                                                  const convo::isr::PayloadClosureDescriptor& descriptor) const noexcept
{
    convo::isr::PayloadTierPublishedObservation observation;

    observation.hasActive = (world.topology.runtimeUuid != 0u);
    observation.hasFading = (world.topology.fadingRuntimeUuid != 0u
                             && world.topology.fadingRuntimeUuid != world.topology.runtimeUuid);
    observation.hasTransitionNext = (world.topology.fadingRuntimeUuid != 0u);
    observation.fadingAndTransitionNextShareRuntimeUuid =
        observation.hasFading && observation.hasTransitionNext;

    const std::size_t expectedNodes = (observation.hasActive ? 1u : 0u)
                                      + (observation.hasFading ? 1u : 0u)
                                      + (observation.hasTransitionNext ? 1u : 0u);
    observation.rolesResolved = (descriptor.nodes.size() == expectedNodes);

    for (const auto& node : descriptor.nodes)
    {
        ++observation.nodeCount;

        switch (convo::isr::payloadTierFromValue (node.payloadTier))
        {
            case convo::isr::PayloadTier::ExternalPinned: ++observation.externalPinnedCount; break;
            case convo::isr::PayloadTier::RTLocalOnly:    ++observation.rtLocalOnlyCount;    break;
            case convo::isr::PayloadTier::Forbidden:      ++observation.forbiddenCount;      break;
            case convo::isr::PayloadTier::Invalid:        ++observation.invalidCount;        break;
            case convo::isr::PayloadTier::InlineImmutable:
            case convo::isr::PayloadTier::ImmutableShared:
                break;
        }
    }

    if (! observation.rolesResolved)
        return observation;   // role が確定できない。tier を推測して割り当てない。

    // builder の append 順（active → fading → transitionNext）に対応させる。
    std::size_t nodeIndex = 0;

    if (observation.hasActive)
        observation.activeTier =
            convo::isr::payloadTierFromValue (descriptor.nodes[nodeIndex++].payloadTier);

    if (observation.hasFading)
        observation.fadingTier =
            convo::isr::payloadTierFromValue (descriptor.nodes[nodeIndex++].payloadTier);

    if (observation.hasTransitionNext)
        observation.transitionNextTier =
            convo::isr::payloadTierFromValue (descriptor.nodes[nodeIndex++].payloadTier);

    return observation;
}

bool AudioEngine::lockClosureEvidence() const noexcept
{
    try
    {
        closureEvidenceMutex_.lock();
        return true;
    }
    catch (...)
    {
        return false;                              // std::system_error を含む
    }
}

bool AudioEngine::tryAcquireClosureFlushGuard (std::chrono::milliseconds timeout) noexcept
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;

    for (;;)
    {
        bool expected = false;
        if (convo::compareExchangeAtomic (closureEvidenceFlushGuard_, expected, true,
                                          std::memory_order_acq_rel,
                                          std::memory_order_acquire))
            return true;

        if (std::chrono::steady_clock::now() >= deadline)
            return false;

        std::this_thread::sleep_for (std::chrono::milliseconds (1));
    }
}

void AudioEngine::flushClosureEvidenceNonRt (bool force) noexcept
{
    // 通常の tick / dtor は非待機。root 切り替えだけが timeout 付きで待つ。
    if (! tryAcquireClosureFlushGuard (std::chrono::milliseconds (0)))
        return;                                    // 別スレッドが flush 中

    FlushGuardRelease guardRelease { *this };
    flushClosureEvidenceLocked (force);
}

void AudioEngine::flushClosureEvidenceLocked (bool force) noexcept
{
    // (1) 1 回目の lock。失敗しても pending / inFlight は無傷。
    if (! lockClosureEvidence())
    {
        convo::fetchAddAtomic (closureEvidenceLockFailureCount_, std::uint64_t { 1 },
                               std::memory_order_relaxed);
        return;
    }

    // (2) 前回の inFlight を回収する（2 回目の lock が失敗した場合の保険）。
    if (closureEvidenceInFlightActive_)
    {
        if (! closureEvidencePending_.present
            || closureEvidencePending_.sequenceId <= closureEvidenceInFlight_.sequenceId)
        {
            std::swap (closureEvidencePending_, closureEvidenceInFlight_);
            closureEvidencePending_.present = true;
        }

        closureEvidenceInFlight_ = PendingClosureEvidence {};
        closureEvidenceInFlightActive_ = false;
    }

    if (! closureEvidencePending_.present)
    {
        closureEvidenceMutex_.unlock();
        return;
    }

    if (! force)
    {
        const auto now = juce::Time::getHighResolutionTicks();
        if (closureEvidenceLastFlushTicks_ != 0
            && (now - closureEvidenceLastFlushTicks_)
                   < juce::Time::secondsToHighResolutionTicks (1.0))
        {
            closureEvidenceMutex_.unlock();
            return;                                // 1 秒間引き。pending は保持する
        }

        closureEvidenceLastFlushTicks_ = now;
    }
    else
    {
        closureEvidenceLastFlushTicks_ = juce::Time::getHighResolutionTicks();
    }

    std::swap (closureEvidenceInFlight_, closureEvidencePending_);
    closureEvidenceInFlightActive_ = true;
    closureEvidenceMutex_.unlock();

    // (3) lock 無し。inFlight_ は flush guard が守る。出力先は guard 保持中に読む。
    const std::filesystem::path outputPathCopy = closureEvidenceOutputPath_;
    convo::isr::ClosureWriteOutcome outcome = convo::isr::ClosureWriteOutcome::Failed;
    const auto validation = convo::isr::validateClosureGraphNoAlloc (closureEvidenceInFlight_.descriptor);

    if (validation.status == convo::isr::ClosureValidationStatus::Valid
        || validation.status == convo::isr::ClosureValidationStatus::Invalid)
    {
        outcome = writeClosureEvidence (closureEvidenceInFlight_, validation, outputPathCopy);
    }
    else
    {
        // 上限超過は「検証していない」ため、invalid と偽らずに書かない（§5.5）。
        convo::fetchAddAtomic (closureEvidenceValidationUnsupportedCount_, std::uint64_t { 1 },
                               std::memory_order_relaxed);
    }

    // (4) 2 回目の lock。失敗しても inFlight は残り、次回の (2) が回収する。
    if (! lockClosureEvidence())
    {
        convo::fetchAddAtomic (closureEvidenceLockFailureCount_, std::uint64_t { 1 },
                               std::memory_order_relaxed);
        return;
    }

    if (outcome == convo::isr::ClosureWriteOutcome::Written
        || outcome == convo::isr::ClosureWriteOutcome::SkippedByNewerTicket)
    {
        closureEvidenceInFlight_ = PendingClosureEvidence {};
        closureEvidenceInFlightActive_ = false;
    }
    else
    {
        const bool newerPendingExists = closureEvidencePending_.present
                                     && closureEvidencePending_.sequenceId
                                            > closureEvidenceInFlight_.sequenceId;
        if (newerPendingExists)
        {
            closureEvidenceInFlight_ = PendingClosureEvidence {};
            closureEvidenceInFlightActive_ = false;
            convo::fetchAddAtomic (closureEvidenceRestoreSkippedCount_, std::uint64_t { 1 },
                                   std::memory_order_relaxed);
        }
        else
        {
            std::swap (closureEvidencePending_, closureEvidenceInFlight_);
            closureEvidencePending_.present = true;
            closureEvidenceInFlight_ = PendingClosureEvidence {};
            closureEvidenceInFlightActive_ = false;
            convo::fetchAddAtomic (closureEvidenceRestoreCount_, std::uint64_t { 1 },
                                   std::memory_order_relaxed);
        }
    }

    closureEvidenceMutex_.unlock();
}

convo::isr::ClosureWriteOutcome
AudioEngine::writeClosureEvidence (const PendingClosureEvidence& pending,
                                   const convo::isr::ClosureValidationResult& validation,
                                   const std::filesystem::path& outputPath) noexcept
{
    try
    {
        convo::isr::ClosureArtifactMetadata metadata;      // 所有文字列（§10.3）
        metadata.runId = convo::isr::runtimeEvidenceRunId();
        metadata.runToken = convo::isr::evidenceRunTokenForScope (pending.scopeId);
        metadata.generatedAtNs = convo::isr::evidenceWallClockNs();   // ★ P1-A: epoch ns
        metadata.publishTicket = pending.ticket;

        const bool valid = (validation.status == convo::isr::ClosureValidationStatus::Valid);
        const std::string json = closureGraphWalker_.renderClosureArtifact (
            pending.descriptor, valid, validation.reason, metadata);

        convo::isr::ClosureArtifactExpectation expected;
        expected.runId = metadata.runId;
        expected.runToken = metadata.runToken;
        expected.generatedAtNs = metadata.generatedAtNs;
        expected.publishTicket = metadata.publishTicket;
        expected.closureId = pending.descriptor.closureId;
        expected.nodeCount = static_cast<std::uint32_t> (pending.descriptor.nodes.size());
        expected.edgeCount = static_cast<std::uint32_t> (pending.descriptor.edges.size() / 2u);
        expected.externalMutableDependencies = pending.descriptor.externalMutableDependencies;
        expected.valid = valid;

        return convo::isr::ClosureArtifactStore::instance()
                   .writeMeasured (json, expected, closureEvidenceSlot_, outputPath);
    }
    catch (...)
    {
        return convo::isr::ClosureWriteOutcome::Failed;
    }
}

bool AudioEngine::setEvidenceRootForTest (const std::filesystem::path& root,
                                          std::chrono::milliseconds timeout)
{
    // (1) flush を排除する（既存の guard）
    if (! tryAcquireClosureFlushGuard (timeout))
    {
        bumpRootSwitchFailure();
        return false;
    }
    FlushGuardRelease guardRelease { *this };

    // gate は閉じたまま本体を実行し、最後に 1 回だけ開く。
    const bool switched = [&]() -> bool
    {
        // (2) 新規受付を閉じ、emit と publish 証跡登録が 0 になるまで待つ
        if (! evidenceRootGate_.closeAndDrain (timeout))
        {
            bumpRootSwitchFailure();
            return false;
        }

        // (3) begin 済みの publish 証跡を旧 root へ書き切る（guard 保持前提の flush 本体）
        flushClosureEvidenceLocked (true);

        // (4) pending と inFlight が空でなければ中止（root は変えない）
        if (! lockClosureEvidence())
        {
            bumpRootSwitchFailure();
            return false;
        }

        const bool empty = ! closureEvidencePending_.present && ! closureEvidenceInFlightActive_;
        closureEvidenceMutex_.unlock();

        if (! empty)
        {
            bumpRootSwitchFailure();
            return false;
        }

        // (5) 新 root・新 path・新 slot をローカルで作る。ここで失敗しても状態は不変。
        std::filesystem::path newRoot;
        std::filesystem::path newOutputPath;
        std::uint32_t newSlot = convo::isr::kNoClosureSlot;

        try
        {
            newRoot = root;
            newOutputPath = root / "closure_graph.json";
            newSlot = convo::isr::ClosureArtifactStore::instance().registerPath (newOutputPath);
        }
        catch (...)
        {
            bumpRootSwitchFailure();
            return false;                          // 3 つとも変更しない
        }

        if (newSlot == convo::isr::kNoClosureSlot) // slot 容量超過も失敗として扱う
        {
            bumpSlotExhausted();
            bumpRootSwitchFailure();
            return false;                          // 3 つとも変更しない
        }

        // (6) 例外を投げない一括更新（path の swap は noexcept）
        evidenceRoot_.swap (newRoot);
        closureEvidenceOutputPath_.swap (newOutputPath);
        closureEvidenceSlot_ = newSlot;
        // ★ 段階3修正2 (Critical 1): DebugRuntime の root も同じ区間で追随させる。
        //   gate は閉じているので writer は存在しない。
        (void) debugRuntime_.setEvidenceRoot (evidenceRoot_);
        return true;
    }();

    // (7) 再開は 1 回だけ。失敗したら 2 つのカウンタへ 1 回ずつ計上する（open は数えない）。
    if (! evidenceRootGate_.open())
    {
        bumpGateFailure();
        bumpReopenFailure();
    }

    return switched;                               // 「3 メンバを差し替えたか」
}

void AudioEngine::waitAtPublishPausePoint (int stage) noexcept
{
#if defined(CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS)
    if (! convo::consumeAtomic (pausePublishRequested_, std::memory_order_acquire))
        return;

    if (convo::consumeAtomic (pausePublishStage_, std::memory_order_acquire) != stage)
        return;

    convo::publishAtomic (pausePublishReached_, true, std::memory_order_release);

    while (! convo::consumeAtomic (pausePublishRelease_, std::memory_order_acquire))
        std::this_thread::sleep_for (std::chrono::milliseconds (1));

    convo::publishAtomic (pausePublishRequested_, false, std::memory_order_release);
    convo::publishAtomic (pausePublishReached_, false, std::memory_order_release);
#else
    juce::ignoreUnused (stage);
#endif
}

void AudioEngine::waitAtEmitPausePoint() noexcept
{
#if defined(CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS)
    if (! convo::consumeAtomic (pauseEmitRequested_, std::memory_order_acquire))
        return;

    convo::publishAtomic (pauseEmitReached_, true, std::memory_order_release);

    while (! convo::consumeAtomic (pauseEmitRelease_, std::memory_order_acquire))
        std::this_thread::sleep_for (std::chrono::milliseconds (1));

    convo::publishAtomic (pauseEmitRequested_, false, std::memory_order_release);
    convo::publishAtomic (pauseEmitReached_, false, std::memory_order_release);
#endif
}

//=== テスト専用 seam（production からは呼ばない） ===//

std::filesystem::path AudioEngine::closureEvidenceOutputPathForTest()
{
    if (! evidenceRootGate_.enter())
        return closureEvidenceOutputPath_;

    GateLeave gateLeave { evidenceRootGate_ };
    return closureEvidenceOutputPath_;
}

std::filesystem::path AudioEngine::evidenceRootSnapshotForTest()
{
    if (! evidenceRootGate_.enter())
        return evidenceRoot_;

    GateLeave gateLeave { evidenceRootGate_ };
    return evidenceRoot_;
}

void AudioEngine::resetEvidenceEmitThrottleForTest() noexcept
{
    convo::publishAtomic (rtAuxMutable_.lastEvidenceEmitHighResTicks, std::int64_t { 0 },
                          std::memory_order_release);
}

void AudioEngine::timerCallbackForTest()
{
    timerCallback();
}

void AudioEngine::noteWorldForTest (const RuntimePublishWorld& world) noexcept
{
    const auto reg = noteClosurePublishBeginNonRt (world);
    noteClosureEvidenceDescriptorNonRt (world, reg);
}

convo::isr::PayloadClosureDescriptor
AudioEngine::makeDescriptorForTest (const RuntimePublishWorld& world) const
{
    return makeClosureDescriptorFromWorld (world);
}

AudioEngine::ClosurePublishRegistration
AudioEngine::notePublishBeginForTest (const RuntimePublishWorld& world) noexcept
{
    return noteClosurePublishBeginNonRt (world);
}

void AudioEngine::notePublishDescriptorForTest (const RuntimePublishWorld& world,
                                                ClosurePublishRegistration reg) noexcept
{
    noteClosureEvidenceDescriptorNonRt (world, reg);
}

#if defined(CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS)
std::uint64_t AudioEngine::latestIssuedTicketForTest() const noexcept
{
    return convo::isr::ClosureArtifactStore::instance()
        .latestIssuedForTest (closureEvidenceSlot_);
}
#endif

void AudioEngine::gateCycleForTest() noexcept
{
    if (! evidenceRootGate_.enterPublish())
        return;

    PublishGateLeave gateLeave { evidenceRootGate_ };
    evidenceRootGate_.noteEnd();
}

void AudioEngine::dumpWorldLifecycleAuditForTest() noexcept
{
    // 60 秒間引きを待たずに、root 隔離の対象経路（world_lifecycle_audit.json）を 1 回書く。
    if (! evidenceRootGate_.enter())
        return;

    GateLeave gateLeave { evidenceRootGate_ };
    worldLifecycleAudit_.emitSnapshot (evidenceRoot_);
}

std::uint64_t AudioEngine::injectPendingForTest (const convo::isr::PayloadClosureDescriptor& descriptor,
                                                 std::uint64_t generation,
                                                 std::uint64_t sequenceId) noexcept
{
    const auto ticket = convo::isr::acquireEvidenceTicket();
    convo::isr::ClosureArtifactStore::instance().notePublishedTicket (closureEvidenceSlot_, ticket);

    if (! lockClosureEvidence())
        return ticket;

    closureEvidencePending_ = PendingClosureEvidence {};
    closureEvidencePending_.descriptor = descriptor;
    closureEvidencePending_.generation = generation;
    closureEvidencePending_.sequenceId = sequenceId;
    closureEvidencePending_.closureId = descriptor.closureId;
    closureEvidencePending_.ticket = ticket;
    closureEvidencePending_.scopeId = convo::isr::currentEvidenceScopeId();
    closureEvidencePending_.present = true;

    closureEvidenceMutex_.unlock();
    return ticket;
}

bool AudioEngine::hasPendingForTest() const noexcept
{
    // closureEvidenceMutex_ は mutable、lockClosureEvidence() は const なので、
    // 観測のためのロックに const_cast は要らない。
    if (! lockClosureEvidence())
        return false;

    const bool present = closureEvidencePending_.present || closureEvidenceInFlightActive_;
    closureEvidenceMutex_.unlock();
    return present;
}

void AudioEngine::setEnabledForTest (bool enabled) noexcept
{
    convo::publishAtomic (closureEvidenceEnabled_, enabled, std::memory_order_release);
}

void AudioEngine::throttleTimerFlushForTest() noexcept
{
    // テスト専用: 次の timer 経路の flush を 1 秒止める（flush guard 保持中に呼ぶ）。
    closureEvidenceLastFlushTicks_ = juce::Time::getHighResolutionTicks();
}

void AudioEngine::resetTimerFlushThrottleForTest() noexcept
{
    // テスト専用: 1 秒間引きを解除し、次の timer 経路で flush を必ず走らせる（M6 の測定用）。
    closureEvidenceLastFlushTicks_ = 0;
}

bool AudioEngine::runPrecheckForTest (const RuntimePublishWorld& world) noexcept
{
    return runPublicationPrecheckNonRt (world);
}

void AudioEngine::holdFlushGuardForTest() noexcept
{
    for (;;)
    {
        bool expected = false;
        if (convo::compareExchangeAtomic (closureEvidenceFlushGuard_, expected, true,
                                          std::memory_order_acq_rel,
                                          std::memory_order_acquire))
            return;

        std::this_thread::sleep_for (std::chrono::milliseconds (1));
    }
}

void AudioEngine::releaseFlushGuardForTest() noexcept
{
    convo::publishAtomic (closureEvidenceFlushGuard_, false, std::memory_order_release);
}

std::uint64_t AudioEngine::rootSwitchFailureCountForTest() const noexcept
{
    return convo::consumeAtomic (closureEvidenceRootSwitchFailureCount_, std::memory_order_relaxed);
}

std::uint64_t AudioEngine::slotExhaustedCountForTest() const noexcept
{
    return convo::consumeAtomic (closureEvidenceSlotExhaustedCount_, std::memory_order_relaxed);
}

std::uint64_t AudioEngine::reopenFailureCountForTest() const noexcept
{
    return convo::consumeAtomic (closureEvidenceReopenFailureCount_, std::memory_order_relaxed);
}

std::uint64_t AudioEngine::gateFailureCountForTest() const noexcept
{
    return evidenceRootGate_.gateFailureCount();
}

AudioEngine::ClosureEvidenceCountersForTest AudioEngine::countersForTest() const noexcept
{
    ClosureEvidenceCountersForTest out;
    out.rootSwitchFailure = convo::consumeAtomic (closureEvidenceRootSwitchFailureCount_, std::memory_order_relaxed);
    out.slotExhausted = convo::consumeAtomic (closureEvidenceSlotExhaustedCount_, std::memory_order_relaxed);
    out.reopenFailure = convo::consumeAtomic (closureEvidenceReopenFailureCount_, std::memory_order_relaxed);
    out.gateFailure = evidenceRootGate_.gateFailureCount();
    out.lockFailure = convo::consumeAtomic (closureEvidenceLockFailureCount_, std::memory_order_relaxed);
    out.buildFailure = convo::consumeAtomic (closureEvidenceBuildFailureCount_, std::memory_order_relaxed);
    out.emptyDescriptor = convo::consumeAtomic (closureEvidenceEmptyDescriptorCount_, std::memory_order_relaxed);
    out.emptyTopologyPublish = convo::consumeAtomic (closureEvidenceEmptyTopologyPublishCount_, std::memory_order_relaxed);
    out.validationUnsupported = convo::consumeAtomic (closureEvidenceValidationUnsupportedCount_, std::memory_order_relaxed);
    out.restore = convo::consumeAtomic (closureEvidenceRestoreCount_, std::memory_order_relaxed);
    out.restoreSkipped = convo::consumeAtomic (closureEvidenceRestoreSkippedCount_, std::memory_order_relaxed);
    out.store = convo::isr::ClosureArtifactStore::instance().counters();
    return out;
}

#if defined(CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS)
void AudioEngine::pauseEmitInsideIoForTest() noexcept
{
    convo::publishAtomic (pauseEmitRelease_, false, std::memory_order_release);
    convo::publishAtomic (pauseEmitReached_, false, std::memory_order_release);
    convo::publishAtomic (pauseEmitRequested_, true, std::memory_order_release);
}

void AudioEngine::resumeEmitInsideIoForTest() noexcept
{
    convo::publishAtomic (pauseEmitRelease_, true, std::memory_order_release);
}

bool AudioEngine::pauseEmitReachedForTest() const noexcept
{
    return convo::consumeAtomic (pauseEmitReached_, std::memory_order_acquire);
}

void AudioEngine::pausePublishBetweenBeginAndDescriptorForTest() noexcept
{
    convo::publishAtomic (pausePublishRelease_, false, std::memory_order_release);
    convo::publishAtomic (pausePublishReached_, false, std::memory_order_release);
    convo::publishAtomic (pausePublishStage_, 2, std::memory_order_release);
    convo::publishAtomic (pausePublishRequested_, true, std::memory_order_release);
}

void AudioEngine::pausePublishAfterTicketRegistrationForTest() noexcept
{
    convo::publishAtomic (pausePublishRelease_, false, std::memory_order_release);
    convo::publishAtomic (pausePublishReached_, false, std::memory_order_release);
    convo::publishAtomic (pausePublishStage_, 1, std::memory_order_release);
    convo::publishAtomic (pausePublishRequested_, true, std::memory_order_release);
}

void AudioEngine::resumePublishEvidenceForTest() noexcept
{
    convo::publishAtomic (pausePublishRelease_, true, std::memory_order_release);
}

bool AudioEngine::pausePublishReachedForTest() const noexcept
{
    return convo::consumeAtomic (pausePublishReached_, std::memory_order_acquire);
}
#endif

void AudioEngine::emitEvidenceTickNonRt(bool force) noexcept
{
    const std::int64_t nowTicks = juce::Time::getHighResolutionTicks();
    const std::int64_t minIntervalTicks = juce::Time::secondsToHighResolutionTicks(1.0);
    const std::int64_t lastTicks = convo::consumeAtomic(rtAuxMutable_.lastEvidenceEmitHighResTicks, std::memory_order_acquire);

    if (!force && lastTicks != 0 && (nowTicks - lastTicks) < minIntervalTicks)
        return;

    convo::publishAtomic(rtAuxMutable_.lastEvidenceEmitHighResTicks, nowTicks, std::memory_order_release);

    // 切り替え中は tick ごと行わない（新規受付を閉じている）。
    if (! evidenceRootGate_.enter())
        return;

    // gate を保持したまま全 writer の完了まで待たせる。root を読む区間ずっと保持する。
    GateLeave gateLeave { evidenceRootGate_ };

    // gate が排他するので直接読める（切り替えは gate を閉じて 0 を待ってから swap する）。
    const std::filesystem::path& evidenceRoot = evidenceRoot_;

    waitAtEmitPausePoint();                        // テスト専用（マクロの内側）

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
    evidenceExporter_.exportEvidence(telemetryPtr, 0, convo::isr::isForceEvidenceEmission(), evidenceRoot);
    worldLifecycleAudit_.tryDumpPeriodic(evidenceRoot);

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

// ★ 段階3修正2 (Critical 1 / 3-1): DebugRuntime の証跡書込みを evidenceRoot_ に揃え、
//   root 切替（setEvidenceRootForTest）との競合を gate で排他する。
//   root はインスタンスが保持する（proof-scope の引数なし契約を守るため）。
void AudioEngine::emitDebugEvidenceArtifactsNonRt() noexcept
{
    if (! evidenceRootGate_.enter())
        return;

    GateLeave gateLeave { evidenceRootGate_ };

    // 既存挙動の維持: atomic dot-call scan は証跡モードに関係なく毎秒 1 ファイル書く。
    // 証跡モードでは emitCIArtifacts が同じ処理を含むため、二重に書かない。
    if (convo::isr::isEvidenceEmissionEnabledNow())
    {
        debugRuntime_.emitCIArtifacts();
        // ★ 段階4: payload tier report の定期出力（証跡モードのときだけ）。
        writePayloadTierEvidenceNonRt();
    }
    else
    {
        debugRuntime_.runAtomicDotCallScan();
    }
}

// ★ 段階3修正2 (3-1): Shadow Compare の累積カウンタを publish ごとに書く。
//   記録（recordShadowCompareObservation）と出力を分離し、出力だけを gate の内側で行う。
void AudioEngine::flushShadowCompareCadenceNonRt() noexcept
{
    if (! evidenceRootGate_.enter())
        return;

    GateLeave gateLeave { evidenceRootGate_ };
    debugRuntime_.emitShadowCompareCadenceReport();
}

// ★ 段階3修正 (Major 2C): 最終 retire report を engine の root に書き、
//   HB report の有無に依存させない。書込みは gate で排他する。
void AudioEngine::emitFinalRetireEvidenceNonRt() noexcept
{
    if (! convo::isr::isEvidenceEmissionEnabledNow())
        return;

    if (! evidenceRootGate_.enter())
        return;

    GateLeave gateLeave { evidenceRootGate_ };
    debugRuntime_.emitFinalViolationReport();
}

// ★ 段階4: payload tier report の実測出力。gate 保持中に、累積カウンタから report を
//   組み立てて atomic write する。通常 Release では述語で早期 return する。
void AudioEngine::writePayloadTierEvidenceNonRt() noexcept
{
    if (! convo::isr::isEvidenceEmissionEnabledNow())
        return;

    try
    {
        convo::isr::PayloadTierReportInput input;
        input.snapshot = payloadTierRecorder_.snapshot();
        input.runId = convo::isr::runtimeEvidenceRunId();
        input.processToken = convo::isr::evidenceProcessToken();
        input.generatedAtNs = convo::isr::evidenceWallClockNs();      // ★ P1-A: epoch ns

        const auto json = convo::isr::buildPayloadTierReportJson (input);
        (void) convo::isr::writePayloadTierReportAtomic (
            evidenceRoot_ / "payload_tier_report.json", json);
    }
    catch (...)
    {
        // 生成・書込みに失敗した report は残さない（manifest 側で measured=false になる）。
    }
}

// ★ 段階4: 最終 payload tier report を engine の root に書き、最終 manifest より前に
//   確定させる（retire report と同じ形。gate はこの関数が取る）。
void AudioEngine::emitFinalPayloadTierEvidenceNonRt() noexcept
{
    if (! convo::isr::isEvidenceEmissionEnabledNow())
        return;

    if (! evidenceRootGate_.enter())
        return;

    GateLeave gateLeave { evidenceRootGate_ };
    writePayloadTierEvidenceNonRt();
}

// ★ 段階3修正 (Major 2C): reject 経路の ownership closure も evidenceRoot_ に書く。
//   既存挙動どおり証跡モードに依存せず 1 ファイル書き、gate を取れないときは何もしない
//   （current_path へ逃げない）。
void AudioEngine::emitOwnershipClosureEvidenceNonRt() noexcept
{
    if (! evidenceRootGate_.enter())
        return;

    GateLeave gateLeave { evidenceRootGate_ };
    debugRuntime_.validateOwnershipClosure();
}

// ★ 段階3修正2 (Major 4): 最終状態の manifest を 1 エンジン 1 回だけ出力する。
//   retire report（emitFinalRetireEvidenceNonRt）と、その後の終了処理で書かれた
//   artifact を同じ root で評価する。通常 Release では呼ばれない（述語で早期 return）。
//   成否は exporter の戻り値で判定し、成功したときだけ成功状態にする。
void AudioEngine::exportFinalEvidenceManifestNonRt() noexcept
{
    if (! convo::isr::isEvidenceEmissionEnabledNow())
        return;

    if (! evidenceRootGate_.enter())
    {
        // ★ 段階3修正3 (Major 2): gate を取得できなかったことを「未試行・失敗」として
        //   記録する。root は読まない（gate 無しで evidenceRoot_ を触ると同期契約を破る）。
        //   エンジン ID で記録するので、別エンジンの成功結果には触れない。
        convo::isr::FinalManifestOutcome outcome;
        outcome.engineInstanceId = engineInstanceId_;
        outcome.attempted = false;
        outcome.written = false;
        outcome.failure = "gate_unavailable";

        try
        {
            outcome.runId = convo::isr::runtimeEvidenceRunId();
        }
        catch (...)
        {
            outcome.runId.clear();
        }

        convo::publishAtomic (finalEvidenceManifestWritten_, false, std::memory_order_release);
        convo::isr::recordFinalManifestOutcome (outcome);
        return;
    }

    GateLeave gateLeave { evidenceRootGate_ };

    convo::isr::TelemetryRecorder::TelemetrySnapshot telemetrySnapshot {};
    const convo::isr::TelemetryRecorder::TelemetrySnapshot* telemetryPtr = nullptr;

    if (runtimeOrchestrator_ != nullptr)
    {
        telemetrySnapshot = runtimeOrchestrator_->telemetryRecorder().captureSnapshot();
        telemetryPtr = &telemetrySnapshot;
    }

    evidenceExporter_.exportEvidence (telemetryPtr, 0,
                                      convo::isr::isForceEvidenceEmission(),
                                      evidenceRoot_);

    // ★ 段階3修正2 (Major 4): 成否は exporter が記録した manifest 書込み結果で判定する
    //   （temp 書込み・サイズ検査・rename・最終サイズのすべてが成功したときだけ true）。
    const bool written = evidenceExporter_.lastManifestWriteSucceeded();

    convo::publishAtomic (finalEvidenceManifestWritten_, written, std::memory_order_release);

    // ★ 段階3修正3 (Major 1): エンジン識別子・runId・root に結び付けて記録する。
    //   参照は MainApplication が「終了させたエンジン」の ID を指定して行う。
    convo::isr::FinalManifestOutcome outcome;
    outcome.engineInstanceId = engineInstanceId_;
    outcome.root = evidenceRoot_;

    try
    {
        outcome.runId = convo::isr::runtimeEvidenceRunId();
    }
    catch (...)
    {
        outcome.runId.clear();   // runId を取れない結果は成功扱いにしない（照合で落ちる）
    }

    outcome.attempted = true;
    outcome.written = written;
    outcome.failure = written ? std::string {} : std::string ("write_failed");
    convo::isr::recordFinalManifestOutcome (outcome);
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

    // ★ C09S7-9 段階0 (案A): publish 経路に投入する DSP に capture 世代 ID を付与する。
    //   登録に失敗した DSP には払い出さない（sessionId == 0 のまま = 未確定）。
    //   counter は既存の globalCaptureSessionId（初期値 1）を再利用し、+1 して
    //   最初の採番が 2 になるようにする。0 は払い出さない。欠番は許容し、
    //   採番済み ID を再利用しない。登録失敗時の制御フローは変更しない。
    if (! handle.isNull())
        newDSP->currentCaptureSessionId =
            convo::fetchAddAtomic(globalCaptureSessionId, std::uint64_t { 1 },
                                  std::memory_order_relaxed) + 1;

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
