#include <JuceHeader.h>
#include <algorithm>
#include "AtomicAccess.h"
#include "AudioEngine.h"
#include "DiagnosticsConfig.h"             // ★ D162-1R-B: footprint 破壊側ログ
#include "ISRDSPQuarantine.h"
#include "ISRDSPQuarantineTransaction.h"
#include "RuntimeDrainAudit.h"
#include "RuntimePublicationOrchestrator.h"
#include "ISRRetireOverflowRing.h"         // ★ Phase1: RetireOverflowRing 完全型
#include "DSPLifetimeManager.h"            // ★ FUTURE-9: runCoordinatorPhase
#include "ISRCoordinatorLoop.h"            // ★ FUTURE-9: coordinatorLoop_ complete type
#include "RetireScanThreadScope.h"         // ★ Phase 4B: scanThread の保存・復元
#include "RtMeasureRing.h"                 // R-06 / U2: 1 秒ごとの非 RT 集計

#if defined(CONVOPEQ_ENABLE_DRAIN_TEST_FACTORY)
    #include "core/DrainTestObservation.h"   // ★ WORK113 DQ-V2 v2: テスト専用の破棄観測
#endif

//==============================================================================
// [P0-15] AudioEngine.Threading.cpp — 3PR分割済み.
// 共通定数は AudioEngine.Retire.cpp に移動.
// 本ファイルには非3PR関数のみ残す.
//==============================================================================

// ★ F1'-b (2026-10-25): 破棄結果を返す版。pin が残っていれば Deferred を返し、
//   **解放しない**（所有権は呼び出し側に残る）。void 版は後方互換のラッパー。
DestroyOutcome AudioEngine::destroyDSPCoreNodeRetryable(void* p) noexcept
{
#if defined(CONVOPEQ_ENABLE_DRAIN_TEST_FACTORY)
    // ★ WORK113 DQ-V2 v2: 再試行の入口を観測する（対象ポインタのみ計数）。
    convo::testobs::noteEntry (p);
#endif
    if (p == nullptr)
        return DestroyOutcome::Destroyed;

    // ★ R-51 (2026-10-30): pin 保護の判定は「登録時に記録した slot」で行う。
    //   台帳（runtimeDSPHandleMap_）の erase 時期・instance の可視性・
    //   s_handleInvalidationOwner の存否に依存しない。
    DestroyIndexEntry entry{};
    const bool indexed = lookupDestroyIndex(p, entry);

    AudioEngine* owner = indexed ? entry.owner
                                 : convo::consumeAtomic(s_handleInvalidationOwner, std::memory_order_acquire);

    if (owner != nullptr)
    {
        const bool canFree = indexed
            ? owner->invalidateHandleBeforeDestroyBySlot(entry.slot, entry.generation)
            : owner->invalidateHandleBeforeDestroy(p);

        if (!canFree)
        {
            // pin 残留: 解放しない。**所有権はここでエンジンの再試行リストに移す**
            //   （呼び出し側が void deleter でも、この関数を直接呼んでも同じ）。
            //   これが無いと「破棄されないまま所有権だけ消える」= 指摘のリークになる。
            // ★ WORK113 DQ-V2: Deferred の記録は、リストに戻す前に実行する。
            //   直後に pin が外れると別の再試行が破棄に成功し、
            //   観測対象が解除されて deferred が計上されないことがある。
#if defined(CONVOPEQ_ENABLE_DRAIN_TEST_FACTORY)
            convo::testobs::noteDeferred (p);
#endif
            owner->deferDestroyRetry(static_cast<DSPCore*>(p));
            juce::Logger::writeToLog(juce::String::formatted(
                "[F1_DESTROY_DEFERRED] dsp=%p pins still held: ownership retained by retry list", p));
            return DestroyOutcome::Deferred;
        }
    }

    eraseDestroyIndex(p);

    auto* core = static_cast<DSPCore*>(p);
    core->~DSPCore();
#if defined(CONVOPEQ_ENABLE_DRAIN_TEST_FACTORY)
    // ★ WORK113 DQ-V2 v2: 破棄完了と解放経路の到達を、まだ有効なポインタで記録する。
    //   解放後の値は識別に使わない。
    // ★ Issue #317 (2026-12-15): noteReleaseImminent は一致した対象の ID を返す
    //   （不一致は 0）。aligned_free の後は、この ID だけで完了を記録する
    //   （解放後のポインタ・DSPCore は参照しない）。
    convo::testobs::noteDestroyed (core);
    const std::uint64_t releasedTargetId = convo::testobs::noteReleaseImminent (core);
#endif
    convo::aligned_free(core);
#if defined(CONVOPEQ_ENABLE_DRAIN_TEST_FACTORY)
    convo::testobs::noteFreeCompleted (releasedTargetId);
#endif
    return DestroyOutcome::Destroyed;
}

void AudioEngine::destroyDSPCoreNode(void* p) noexcept
{
    // ★ F1'-b: D/Q/E の deleter は void(void*) のため戻り値を受け取れない。
    //   Retryable 版が Deferred 時に自ら再試行リストへ登録するので、ここは委譲するだけ。
    (void)destroyDSPCoreNodeRetryable(p);
}

// ★ F1'-b: 再試行リストへの登録（重複は無視）。所有権はこのリストが保持する。
void AudioEngine::deferDestroyRetry(DSPCore* core) noexcept
{
    if (core == nullptr)
        return;
    std::lock_guard<std::mutex> lock(deferredDestroyMutex_);
    for (DSPCore* existing : deferredDestroy_)
    {
        if (existing == core)
            return;   // 既に保持している（二重登録しない）
    }
    deferredDestroy_.push_back(core);
    convo::fetchAddAtomic(deferredDestroyCount_, std::uint64_t{1}, std::memory_order_acq_rel);
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // ★ WORK113 変更1: 遅延破棄への遷移を識別レジストリへ記録。
    convo::diag::registry().coreDeferred(core->runtimeUuid);
#endif
    // ★ F1'-b 監査対応: ロックフリー在住数（早期 return 判定用）を更新。
    convo::publishAtomic(deferredDestroyResidentAtomic_,
                         static_cast<std::uint32_t>(deferredDestroy_.size()),
                         std::memory_order_release);
}

// ★ F1'-b: 延期された破棄の再試行。Destroyed になったものだけリストから外す。
std::size_t AudioEngine::retryDeferredDestroys() noexcept
{
    // F1'-b audit fix (defect D / double free):
    //   Called from TWO threads: tryReclaimResources (Message Thread / Timer) and
    //   drainDeferredRetireQueues (CoordinatorLoop). The old implementation copied a
    //   snapshot under the lock and destroyed OUTSIDE the lock, so both threads could
    //   snapshot the same pointer and each call destroyDSPCoreNodeRetryable() on it ->
    //   double free (0xC0000005 / 0xC0000374).
    //
    //   Fix: take ownership by SWAPPING the list out. Only the thread that receives the
    //   entries destroys them; a concurrent caller gets an empty list and does nothing.
    //   Deferred entries are re-registered by destroyDSPCoreNodeRetryable() itself
    //   (deferDestroyRetry), so no re-registration is needed here.
    std::vector<DSPCore*> snapshot;
    {
        std::lock_guard<std::mutex> lock(deferredDestroyMutex_);
        snapshot.swap(deferredDestroy_);
        convo::publishAtomic(deferredDestroyResidentAtomic_,
                             static_cast<std::uint32_t>(0),
                             std::memory_order_release);
    }
    if (snapshot.empty())
        return 0;

    std::size_t destroyed = 0;
    for (DSPCore* p : snapshot)
    {
        // Destroyed -> freed, not re-registered.
        // Deferred  -> destroyDSPCoreNodeRetryable() re-registers it internally.
        if (destroyDSPCoreNodeRetryable(p) == DestroyOutcome::Destroyed)
            ++destroyed;
    }

    // Re-sync the resident count for the early-return guards.
    {
        std::lock_guard<std::mutex> lock(deferredDestroyMutex_);
        convo::publishAtomic(deferredDestroyResidentAtomic_,
                             static_cast<std::uint32_t>(deferredDestroy_.size()),
                             std::memory_order_release);
    }
    return destroyed;
}

std::size_t AudioEngine::deferredDestroyResidentCount() const noexcept
{
    std::lock_guard<std::mutex> lock(deferredDestroyMutex_);
    return deferredDestroy_.size();
}

bool AudioEngine::shouldRejectRebuildAdmissionForPressure() const noexcept
{
    // 既存: retire queue pressure チェック
    if (convo::consumeAtomic(retirePressureAdmissionStrict_, std::memory_order_acquire))
        return true;

    // ★ S-2: HealthState Critical の場合も Rebuild を拒否
    if (m_healthMonitor.getHealthState() == convo::ISRHealthState::Critical)
        return true;

    return false;
}

// ★ A-1.6 / Issue #321: 3系統の隔離を1トランザクションとして実行（1 truth + 2 projections）
//   拒否条件（未割当 / generation 0 / 不一致 / Reclaimed / DestroyPending / 既に隔離済み）では
//   truth store・DSPHandleRuntime・lane projection のいずれも変更しない。
bool AudioEngine::quarantineSlot(uint32_t slot, uint64_t generation,
                                  convo::isr::QuarantineReason reason) noexcept
{
    ASSERT_NON_RT_THREAD();

    if (slot == 0 || slot >= convo::isr::DSPHandleRuntime::MAX_DSP_SLOTS || generation == 0)
        return false;

    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());

    const convo::isr::DSPHandle handle{slot, generation};

    // Step 1: 所有権・generation・許可状態の事前検証（副作用なし）。
    //   Quarantined 再入は冪等 no-op（3 系統は既に整合している前提で何も変更しない）。
    const auto precheck = dspHandleRuntime_.validateQuarantine(handle);
    if (precheck != convo::isr::DSPQuarantineOutcome::Applied)
        return false;

    // truth store が既に active の場合は不整合を作らない（同一トランザクション内で確認）。
    if (dspQuarantineManager_.isActive(slot))
        return false;

    // ★ B18: State 遷移前に resolve() する。
    //   Retired は resolve() が意図的に valid=false を返すが quarantine は正当なため、
    //   非 Retired で resolve 不能（instance なし等）のときだけ拒否する。
    const auto resolved = dspHandleRuntime_.resolve(handle);
    DSPCore* dsp = static_cast<DSPCore*>(resolved.instance);
    const bool retired = dspHandleRuntime_.isRetired(handle);
    if (dsp == nullptr && !retired)
        return false;   // resolve 無効かつ Retired でない = 状態不整合。3 系統を変更しない

    // Step 2: 3系統を同一トランザクションで更新。
    //   transaction mutex 保持中かつ事前条件を確認済みなので runtime 遷移は成功する。
    const auto previousState = dspHandleRuntime_.slotStateOf(handle);
    const auto outcome = dspHandleRuntime_.tryQuarantine(handle);
    if (outcome != convo::isr::DSPQuarantineOutcome::Applied)
        return false;

    // Step 2a: Truth store 更新（唯一の隔離判定）。同一 lock 下で active=false を確認済み。
    //   万一失敗した場合は runtime 側だけを直前状態へ戻し、部分更新を残さない
    //   （transaction mutex 保持中なのでロールバック CAS は他操作と競合しない）。
    const bool applied = dspQuarantineManager_.quarantineHandle(slot, generation, reason);
    if (!applied)
    {
        (void)dspHandleRuntime_.rollbackQuarantine(handle, previousState);
        return false;
    }

    // Step 3: Projection 更新（truth を反映）。
    worldAuthority_.lifetime().quarantine(slot);

    // Step 4: DSPCore の物理 lifetime を retire に委譲する。
    //   runtime state は既に Quarantined なので、retireDSPHandleForRuntime 内部の
    //   retire/reclaim が Quarantined を上書き・Reclaimed 化することはない。
    if (dsp != nullptr) {
        // ★ D162-2-B (C′): quarantine も DSPCore の到達不能脱落点だった（D162-2-A §1 #14）。
        //   EBR は epoch gate 付きのため、quarantine 直前まで RT 参照があった場合も
        //   reader grace 経過後にのみ破壊される（INV-D162-5 準拠）。
        DSPLifetimeManager lifetimeMgr(*this);
        lifetimeMgr.retire(dsp);
    }

    return true;
}

// ★ Issue #321: deferred quarantine cleanup は runtime だけでなく truth store と
//   lane projection も同一トランザクションで回収する。slot 再利用と競合しないよう
//   transaction mutex を保持したまま destroy → truth reclaim → lane reclaim を行う。
std::size_t AudioEngine::retryDeferredQuarantineCleanupNonRt() noexcept
{
    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());

    std::size_t destroyed = 0;
    for (uint32_t slot = 1; slot < convo::isr::DSPHandleRuntime::MAX_DSP_SLOTS; ++slot)
    {
        const std::uint64_t deferredGeneration =
            dspHandleRuntime_.deferredQuarantineGenerationOf(slot);
        if (deferredGeneration == 0)
            continue;

        if (!dspHandleRuntime_.destroyQuarantineSlot(slot, deferredGeneration))
            continue;

        ++destroyed;
        const auto entry = dspQuarantineManager_.getEntry(slot);
        if (entry.has_value() && entry->generation == deferredGeneration)
            (void)dspQuarantineManager_.reclaimSlot(slot, deferredGeneration);
        if (worldAuthority_.lifetime().laneOf(slot) == convo::isr::RetireLane::Quarantine)
            worldAuthority_.lifetime().reclaim(slot);
    }

    // すでに他経路で終端済みの stale marker を掃除する（成功分は marker 解除済み）。
    (void)dspHandleRuntime_.retryDeferredQuarantineDestroy();
    return destroyed;
}

// ★ A-2.5: collectDrainAudit — shutdown 完了条件の監査構造体を収集
convo::isr::RuntimeDrainAudit AudioEngine::collectDrainAudit() noexcept
{
    // ★ detectStuckReaders は1回だけ呼び出し、2つのフィールドで再利用（二重呼出の改善①）
    const auto readerStuckInfo = m_retireRouter
        ? m_retireRouter->detectStuckReaders(10)
        : convo::StuckReaderInfo{};

    return convo::isr::RuntimeDrainAudit{
        .pendingPublication = runtimePublicationBridge_.getPublicationBacklogCount(),
        .pendingRetire = worldAuthority_.lifetime().pendingIntentCount(),
        .activeCrossfadeCount = crossfadeRuntime_.isPending() ? 1u : 0u,
        .routerPendingRetire = static_cast<uint64_t>(m_retireRouter->pendingRetireCount())
            + convo::consumeAtomic(fallbackQueueDepth_, std::memory_order_acquire),  // ★ P1-9: ring+fallback 合計
        .maxDeferredAgeMs = runtimeOrchestrator_
            ? runtimeOrchestrator_->getMaxDeferredAgeMs() : 0u,
        .deferredPublish = (runtimeOrchestrator_
            && runtimeOrchestrator_->hasDeferredRequest()) ? 1u : 0u,
        .quarantineResident = dspQuarantineManager_.residentCount(),
        .oldestPendingAgeMs = static_cast<uint64_t>(
            std::max(0.0, convo::consumeAtomic(oldestPendingAge_, std::memory_order_acquire))),
        .maxQuarantineAgeSec = dspQuarantineManager_.getMaxEntryAgeSec(),
        // ★ C-1: WorldLifecycleAudit から World カウンタ取得
        .activeWorldCount = worldLifecycleAudit_.activeWorldCount(),
        .publishedCount = worldLifecycleAudit_.publishedCount(),
        .retiredCount = worldLifecycleAudit_.retiredCount(),
        // ★ A-2/A-3: Reader 状態収集（detectStuckReaders は1回のみ）
        .activeReaderCount = m_retireRouter ? m_retireRouter->activeReaderCount() : 0u,
        .stuckReaderCount = readerStuckInfo.isStuck ? 1u : 0u,
        .maxReaderResidencyUs = readerStuckInfo.residencyTimeUs,
        // ★ B-2: HealthState 診断情報
        .healthState = m_healthMonitor.getHealthState(),
        // ★ A-2: EBR Queue Visibility 統計
        .reclaimAttemptCount = m_retireRouter
            ? m_retireRouter->reclaimAttemptCount() : 0,
        .reclaimSuccessCount = m_retireRouter
            ? m_retireRouter->reclaimSuccessCount() : 0,
        .overflowCount = m_retireRouter
            ? m_retireRouter->overflowCount() : 0,
        // ★ Phase2: OverflowRing 滞留数
        .overflowRingResident = worldAuthority_.lifetime().getOverflowRing()
            ? worldAuthority_.lifetime().getOverflowRing()->residentCount() : 0,
        // ★ C-C: rollback deferred 残存（pin 残留で終端できなかった slot）。監査のみ。
        .deferredRollbackResident = static_cast<uint64_t>(dspHandleRuntime_.deferredRollbackCount())
    };
}

bool AudioEngine::isFullyDrained() noexcept
{
    const bool hasDeferredCommit = (runtimeOrchestrator_ != nullptr && runtimeOrchestrator_->hasDeferredRequest());
    // ★ work88 (P2-1 §1.1.5): setPendingIntentCount / setPublicationBacklogCount の絶対値上書きは廃止。
    //   pendingIntentCount_ は reservation ベース（push 成功 fetchAdd / pop 成功 fetchSub）で
    //   正確に維持され、ここでの hasDeferredCommit 混入は RetireIntent を誤って pending に
    //   計上していた（混入の温床）。publicationBacklogCount_ も同様に Coordinator 内部で
    //   実測維持される。
    //   戻り値の !hasDeferredCommit は維持（deferred commit が残っている間は drain 完了としない）。

    // ★ dash2 §1.4 (B0-4): external setter（setFallbackBacklogCount / setRetireBacklogCount /
    //   setDeferredRetireResidencyCount）による Coordinator への絶対値上書きを廃止。
    //   retire バックログは router の実測値（pendingRetireCount）を Layer 1 で直接判定する。
    //   RetireIntent 滞留（lifetime().pendingIntentCount() — Commit が emit する RetireIntent）も
    //   実測で直接判定する（旧 setRetireBacklogCount スナップショットが担っていた契約を Layer 1 で維持）。
    //   fallback / deferred retire は Layer 2（Coordinator）の queue emptiness + 内部
    //   semantic カウンタが担当（dash2 §1.4 設計方針 — isFullyDrained は実測値を直接判定）。
    const std::uint64_t retireDepth = (m_retireRouter != nullptr)
        ? static_cast<std::uint64_t>(m_retireRouter->pendingRetireCount()) : 0u;
    const std::uint64_t lifetimeRetireIntentPending = worldAuthority_.lifetime().pendingIntentCount();

    // ★ work88 (X6 §6.6): quarantineResidentCount_ の aggregate 上書き（ringResident + dspQuarantine）
    //   は廃止（INV-X6-4 — 混在禁止）。実在 quarantine DSP 数は DSPQuarantineManager::residentCount()
    //   が唯一の source of truth。overflow ring（retire 系）・DSPQuarantine・RetireQuarantineStore の
    //   3 semantic を個別に直接判定する（いずれも shutdown では waitForDrain 前に drain 済み）。
    const auto ringResident = worldAuthority_.lifetime().getOverflowRing()
        ? worldAuthority_.lifetime().getOverflowRing()->residentCount() : size_t{0};
    const auto dspQuarantineResident = dspQuarantineManager_.residentCount();
    const auto retireQuarantineResident = (m_retireRouter != nullptr)
        ? static_cast<std::uint64_t>(m_retireRouter->quarantineResidentCount()) : 0u;

    // ★ 15-P-5: TerminalReclaimAuthority 滞留も直接判定する（P-4 追加の最終退避層）。
    //   quarantineResidentCount() は Q + EmergencyQ のみで Terminal を含まないため、
    //   ここを追加しないと「Terminal に World が残っているのに isFullyDrained()==true」と
    //   誤判定し、waitForDrain が premature に成功を返す（shutdown 中の World リーク経路）。
    //   Terminal は epoch-gated drain（drainTerminalReclaim）と強制 drain（drainAll）の
    //   両方で空になるため、この判定は shutdown 完了の正しい必要条件である。
    const auto terminalReclaimResident = (m_retireRouter != nullptr)
        ? static_cast<std::uint64_t>(m_retireRouter->terminalReclaimResidentCount()) : 0u;

    // ★ work88 (X3 §6.3 / INV-X3-5): pendingReclaimHandles_ が reclaim pending の source of truth。
    //   reclaimInFlightCount_（+1/0 リセットの近似 counter）だけでは複数 pending reclaim を正確に
    //   数えられない（A pending + B pending で A 成功 → count=0 なのに B が残る状態を作り得る）。
    //   したがって pendingReclaimHandles_.empty() を追加する（二十六次レビュー必須修正2 / INV-X3-5）。
    //   評価は waitForDrain 時点（reclaim producer join 済み）のため、観測直後の push はない（AC-X3-14）。
    bool pendingReclaimEmpty = false;
    {
        std::lock_guard<std::mutex> lock(pendingReclaimHandlesMutex_);
        pendingReclaimEmpty = pendingReclaimHandles_.empty();
    }

    return !hasDeferredCommit
        && pendingReclaimEmpty
        && retireDepth == 0
        && lifetimeRetireIntentPending == 0
        && ringResident == 0
        && dspQuarantineResident == 0
        && retireQuarantineResident == 0
        && terminalReclaimResident == 0
        && runtimePublicationBridge_.isFullyDrained();
}

bool AudioEngine::waitForDrain(int timeoutMs, int pollIntervalMs) noexcept
{
    // ★ Phase 4B (v3.2.2 §6.3): 走査主体を記録し、抜けるときに呼出し前の値へ戻す。
    //   early return（タイムアウト）でも dtor が復元する。
    const convo::isr::RetireScanThreadScope scanThreadScope { convo::isr::PerEntryScanThread::WaitForDrain };

    ASSERT_NON_RT_THREAD();
    // ★ P1-4: waitForDrain は AudioStopped 以降でのみ呼ばれる。
    //   新しい ShutdownPhase が追加された場合はここに追加すること。
    [[maybe_unused]] const auto phase = shutdownRuntime_.getPhase();
    jassert(phase == convo::isr::ShutdownPhase::AudioStopped
         || phase == convo::isr::ShutdownPhase::ObserverDrained
         || phase == convo::isr::ShutdownPhase::RetireClosed
         || phase == convo::isr::ShutdownPhase::EpochSettled
         || phase == convo::isr::ShutdownPhase::ReclaimComplete
         || phase == convo::isr::ShutdownPhase::EmergencyDrain     // ★ C-2
         || phase == convo::isr::ShutdownPhase::TimedOut
         || phase == convo::isr::ShutdownPhase::Failed
         || phase == convo::isr::ShutdownPhase::ShutdownComplete);

    const int boundedTimeoutMs = juce::jlimit(1, 10000, timeoutMs);
    const int boundedPollIntervalMs = juce::jlimit(1, 5, pollIntervalMs);

    const double startMs = juce::Time::getMillisecondCounterHiRes();

    // ★ C3-D (2026-11-13, Owner 承認): 待機ループ内で epoch を前進させてから drain する。
    //   設計 §2.7: 前進は waitForDrain に限定し、drainDeferredRetireQueues の内部には置かない
    //   （同関数は shutdown の他 2 経路からも呼ばれるため）。waitForDrain の呼出し元は
    //   releaseResources の 2 箇所（100ms / 2000ms）だけで、いずれも shutdown 待機経路。
    //   設計 §2.3/§2.4: 同一 head identity (slot, sequence, epoch) への前進は最大 1 回。
    //   epoch 前進は minReaderEpoch を変えないため、Reader の安全条件
    //   （retireEpoch < minReaderEpoch）はそのまま維持される（INV-C3-3 / INV-C3-7）。
    bool     advancedOnce = false;
    uint32_t advancedSlot = 0xFFFFFFFFu;
    uint32_t advancedSequence = 0xFFFFFFFFu;
    uint64_t advancedEpoch = 0;

    while (!isFullyDrained())
    {
        // (1) epoch 前進（同一 identity につき 1 回だけ）
        {
            const auto head = m_epochDomain.inspectRetireHead();
            if (head.valid && !head.epochOlderThanMinReader)
            {
                const bool sameIdentity = advancedOnce
                    && head.headSlotIndex == advancedSlot
                    && head.headSequence == advancedSequence
                    && head.headEpoch == advancedEpoch;
                if (!sameIdentity)
                {
                    (void) advanceRetireEpoch();
                    advancedSlot = head.headSlotIndex;
                    advancedSequence = head.headSequence;
                    advancedEpoch = head.headEpoch;
                    advancedOnce = true;
                }
            }
        }

        // (2) drain（必ず前進の後）
        drainDeferredRetireQueues(true);

        const double elapsedMs = juce::Time::getMillisecondCounterHiRes() - startMs;
        if (elapsedMs >= static_cast<double>(boundedTimeoutMs))
        {
            return false;
        }

        juce::Thread::sleep(boundedPollIntervalMs);
    }

    return true;
}

void AudioEngine::processDeferredReleases()
{
    drainDeferredRetireQueues(false);
}

// ★ E-1.9-B: Event-driven drain wake with fallback timeout.
//   Delegates to ISRRetireRouter's CV wait. The predicate is the E-1.9-A atomic
//   counters (pendingRetireCount / residentCountAtomic) — Semantic Single Source,
//   no drainSignaled_ state. Non-RT only (CoordinatorLoop context).
void AudioEngine::waitForDrainSignalOrTimeout(int timeoutMs) noexcept
{
    if (m_retireRouter != nullptr)
        m_retireRouter->waitForDrainSignalOrTimeout(timeoutMs);
    else
        juce::Thread::sleep(timeoutMs);  // fallback if router not initialized
}

//==============================================================================
// ★ FUTURE-9: Dedicated Coordinator Worker — Scheduling Authority lifecycle.
//   The periodic Coordinator cadence (processIntent / overflow drain / deferred
//   resubmit) is relocated here from AudioEngine::timerCallback so the
//   MessageThread Timer becomes observe-only (submitObserve). The worker is a
//   plain juce::Thread (NonRT); the ISR invariants below are unchanged:
//     • runtimePublicationBridge_.processIntent / drainOverflowRing operate on
//       lock-free queues + atomic counters (safe off-MessageThread).
//     • Deferred resubmit is MessageManager-free: runtimeOrchestrator_
    //       submitPublishRequest / processDeferredAdmission (atomic hasDeferred_).
//==============================================================================
void AudioEngine::startCoordinatorLoop() noexcept
{
    jassert(coordinatorLoop_ == nullptr);
    coordinatorLoop_ = std::make_unique<convo::isr::CoordinatorLoop>(*this);
    // ★ Q2: producer が動き始めた時点で「停止済み」を撤回する。
    convo::publishAtomic(coordinatorLoopStopped, false, std::memory_order_release);
    coordinatorLoop_->startLoop();
}

void AudioEngine::shutdownCoordinatorLoop() noexcept
{
    pendingPublishPins_.closeNewEntryAdmission();

    if (coordinatorLoop_)
    {
        // ★ Q2: join の成否を観測可能にする（Q2 は join 成功のみを producer 不在とみなす）。
        const bool joined = coordinatorLoop_->stopLoop();
        // ★ Phase 5 Gate 2B: join 成功だけが「以後 commit は来ない」線形化点である。
        //   ここで pending publish pin を全件回収する。join 失敗時は commit が続く可能性を
        //   排除できないため解放しない（UAF を選ばず、終了時リークを選ぶ）。
        if (joined)
            pendingPublishPins_.drainAllForShutdown();
        else
            juce::Logger::writeToLog("[PINS] coordinator join failed: pending publish pins retained");
        coordinatorLoop_.reset();
        convo::publishAtomic(coordinatorLoopStopped, joined, std::memory_order_release);
    }
    else
    {
        // loop を起動していない = producer 不在（停止済みとして扱う）。
        // ★ Phase 5 Gate 2B: releaseResources が先に join 済みの経路も含むため、
        //   冪等に全件回収する（drainAllForShutdown は 2 回目以降 no-op）。
        pendingPublishPins_.drainAllForShutdown();
        convo::publishAtomic(coordinatorLoopStopped, true, std::memory_order_release);
    }
}

namespace
{
// ★ WORK113 変更 2 (DIAG): フェーズ完了時に tick を偶数へ戻すスコープガード。
struct DiagPhaseTickGuard
{
    std::atomic<std::uint64_t>& tick;
    ~DiagPhaseTickGuard()
    {
        convo::fetchAddAtomic(tick, 1, std::memory_order_acq_rel);
    }
};
} // namespace

// ★ Phase 3A (P0-A): Coordinator thread で RCU reader の slot を登録する。
//   CoordinatorLoop::run() の先頭（= closeReaderRegistration より前）で 1 回だけ呼ぶ。
//   enter/exit は空の保護区間で、登録だけが目的である。
void AudioEngine::primeCoordinatorReader() noexcept
{
    if (coordinatorThreadRcuReader.enter())
        coordinatorThreadRcuReader.exit();
}

// ★ Phase 3A (P0-A): 保留 retire があるときだけ retire epoch を前進させ、EQ ドメインを回収する。
//   呼出し元: CoordinatorLoop（Non-RT）。RT 経路には何も追加しない。
//   不変条件:
//     1) 同じ head (slot, sequence, epoch) への publishEpoch は 1 回だけ（publishes_ ring 保護）。
//     2) epoch 前進が失敗したら記録しない（次 tick で再試行でき、進行性を失わない）。
//     3) 回収条件は entry.epoch < minReaderEpoch のまま（reader 保護中は解放しない）。
//     4) reader slot を取得できないときは何もしない（fail-safe）。
void AudioEngine::driveRetireReclaimFromCoordinator() noexcept
{
    if (isShutdownInProgress())
        return;

    // ★ Phase 4B (v3.2.2 §6.3): scanThread は runCoordinatorPhase の scope が設定する。
    //   この関数は runCoordinatorPhase からのみ呼ばれるため、ここでは設定しない
    //   （直接 set/Unknown すると呼出し前の値を壊す）。

    // (1) EQ ドメイン。駆動対象は 3 種で、いずれも「誰が所有し、いつまで生きるか」が
    //   CoordinatorLoop から参照できる形で保証されているものに限る。
    //   (a) uiEqEditor: AudioEngine のメンバ。破棄は AudioEngine のメンバ破棄（CoordinatorLoop
    //       join の後）。UI 編集（setBand* / setState）は自身の EQ ドメインに retire を積むが、
    //       process() を持たず prepare/release の flush まで駆動されないため、ここで駆動する。
    //   (b) active DSP: publish 済み World の current。read handle が World の寿命を保護する。
    //   (c) fading DSP: publish 済み World の fading。active と同じ handle で保護され、
    //       crossfade 中に active の走査対象から外れた retire をここで回収する。
    //       （ハンドル外でポインタを保持しない。毎 tick 引き直す。）
    uiEqEditor.driveRetireReclaimFromCoordinatorNonRt();

    {
        // ObserveChannel はスレッドではなく監査主体を表す。CoordinatorLoop は Message /
        // Publication と別の主体であり、逆行検出スロットを共有すると他スレッドの観測と
        // 交錯して偽の rollback 要求を出し得るため、予約済みの Worker1 を専用に使う。
        const auto coordinatorCtx = convo::makeWorkerReaderContext (coordinatorThreadRcuReader, 1);
        const auto handle = makeRuntimeReadHandle(coordinatorCtx);

        if (coordinatorThreadRcuReader.rootEnterSucceeded())
        {
            if (auto* activeDsp = resolveActiveRuntimeDSPFromRuntimeWorldOnly(handle))
                activeDsp->eqRt().driveRetireReclaimFromCoordinatorNonRt();

            if (auto* fadingDsp = resolveFadingRuntimeDSPFromRuntimeWorldOnly(handle))
                fadingDsp->eqRt().driveRetireReclaimFromCoordinatorNonRt();
        }
    }

    // (2) Engine ドメイン: 先頭 entry が未だ epoch 安全でないときだけ前進する。
    //   reader 保護は持たない（depth==0 の slot は minReaderEpoch から除外される）。
    const auto head = m_epochDomain.inspectRetireHead();
    if (! head.valid || head.epochOlderThanMinReader)
        return;

    const convo::isr::RetireHeadIdentity identity{ true, head.headSlotIndex,
                                                   head.headSequence, head.headEpoch };
    if (! coordinatorRetireAdvanceGate_.shouldAdvance(identity))
        return;

    const auto before = m_epochDomain.currentEpoch();
    (void) advanceRetireEpoch();
    if (m_epochDomain.currentEpoch() != before)
        coordinatorRetireAdvanceGate_.record(identity);
}

void AudioEngine::runCoordinatorPhase() noexcept
{
    // ★ C09S-7 段階10 RB-52（設計 §2.10）: フェーズ 1 回の実行時間を測る。
    //   診断ガードの内側だけに置く。計測は入口と出口の 2 点だけであり、
    //   early return でもスコープガードで記録する。
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS || defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    struct CoordinatorPhaseTimer {
        std::chrono::steady_clock::time_point start;
        std::atomic<std::uint64_t>& maxUs;
        ~CoordinatorPhaseTimer() {
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start).count();
            std::uint64_t us = elapsed < 1 ? 1u : static_cast<std::uint64_t>(elapsed);
            std::uint64_t prev = convo::consumeAtomic(maxUs, std::memory_order_acquire);
            // ★ compareExchangeAtomic は expected を参照で受け取り、失敗時に更新する。
            //   ループのたびに prev が最新値へ更新される（insert 不要な max の CAS）。
            std::uint64_t desired = us;
            while (desired > prev
                   && !convo::compareExchangeAtomic(maxUs, prev, desired,
                                                    std::memory_order_acq_rel,
                                                    std::memory_order_acquire)) {
            }
        }
    } phaseTimer { std::chrono::steady_clock::now(), coordinatorPhaseMaxUs_ };
#endif

    // ★ Phase 4B (v3.2.2 §6.3): フェーズ全体の走査主体を記録する。
    //   early return（shutdown / diag budget）でも dtor が呼出し前の値へ戻す。
    const convo::isr::RetireScanThreadScope scanThreadScope { convo::isr::PerEntryScanThread::CoordinatorLoop };

    // ★ WORK113 変更 2 (DIAG): フェーズの開始（奇数）と完了（偶数）。
    //   完了側はスコープガードで保証する。
    std::unique_lock<std::timed_mutex> diagPhaseLock(diagPhaseMutex_, std::defer_lock);
    DiagPhaseTickGuard diagTickGuard { coordinatorPhaseTick_ };
    convo::fetchAddAtomic(coordinatorPhaseTick_, std::uint64_t{1}, std::memory_order_acq_rel);

    // ★ WORK113 変更 2 (DIAG): 2 ms 反復・100 ms 目標予算の有界取得。
    //   取得前・取得後に shutdown と期限を確認する。
    {
        using DiagClock = std::chrono::steady_clock;
        const auto diagDeadline = DiagClock::now() + std::chrono::milliseconds(100);

        for (;;)
        {
            if (isShutdownInProgress())
                return;

            const auto now = DiagClock::now();
            if (now >= diagDeadline)
            {
                const std::uint32_t count = convo::fetchAddAtomic(diagBudgetLogCount_, std::uint32_t{1},
                                                                  std::memory_order_acq_rel) + 1;
                if (count == 1 || (count % 100) == 0)
                    juce::Logger::writeToLog("[DIAG][WORK113] diag_phase_lock_budget_exhausted count="
                                             + juce::String(static_cast<int>(count)));
                return;
            }

            const auto remaining = diagDeadline - now; // DiagClock::duration
            const auto maxSlice = std::chrono::duration_cast<DiagClock::duration>(
                std::chrono::milliseconds(2));
            const auto slice = std::min(maxSlice, remaining);

            if (diagPhaseLock.try_lock_for(slice))
                break;
        }

        if (DiagClock::now() >= diagDeadline)
        {
            diagPhaseLock.unlock();
            return;
        }
        if (isShutdownInProgress())
        {
            diagPhaseLock.unlock();
            return;
        }
    }

    // R-06 / U2: 1 秒ごとの非 RT 集計（計画書 §6）。CoordinatorLoop は非 RT スレッドであり、
    //   この関数の中でリングの drain・統計・`[RTM]` 出力を行う。計測 OFF のときは即 false を返す。
    (void) convo::rtmeasure::pollIfDue();

    // ★ ISR: Coordinator — processIntent (relocated from AudioEngine::timerCallback)
    {
        DSPLifetimeManager lifetimeMgr(*this);
        runtimePublicationBridge_.processIntent(*this, lifetimeMgr);
    }

    // ★ D152 T2 (D152-R1): adjudicate recovery failure signals — CoordinatorLoop-only consumer.
    //   Runs AFTER processIntent (obligations admitted/terminalized this tick are visible) and
    //   BEFORE redrive, so a failure→None transition becomes redrive-eligible in the SAME tick
    //   (D148 §1-D placement). Adjudication commits only via full-word lifecycle CAS; exhausted
    //   telemetry and liveCount −1 are CAS-winner-gated. CL-only placement is a determinism
    //   convention — no thread-id assert (D152 §8; TEST-ONLY wrapper runs elsewhere).
    runtimePublicationBridge_.adjudicateRecoveryFailureSignals();

    // ★ D105-R5-10: re-drive any deferred Live recovery obligations each Coordinator tick (option C).
    //   Runs on the CoordinatorLoop (producer) thread — SPSC-safe. Complements the opportunistic trigger
    //   in submitRecoveryRequest: ensures deferred obligations are redispatched once a delivery resource
    //   frees, even when no new recovery submissions occur.
    runtimePublicationBridge_.redriveDeferredRecoveryObligations();

    // ★ G-4.4-P2 (D137): redrive attach → Builder wake. If any deferred obligation re-acquired a
    //   delivery representation (None → Transport/Durable) — including the opportunistic redrive run
    //   inside processIntent's submitRecoveryRequest this same phase — raise the EXISTING
    //   recoveryPending predicate + notify, exactly the submitRecoveryIntent wake protocol
    //   (AudioEngine.h). Event-driven: zero wakes when nothing attached (no per-tick notify —
    //   preserves F6-5). The latch is CoordinatorLoop-only (same thread set/consume — no new
    //   cross-thread ordering; recoveryPending remains rebuildMutex-guarded).
    if (runtimePublicationBridge_.consumeRedriveWake())
    {
        {
            std::lock_guard<std::mutex> lock(rebuildMutex);
            recoveryPending = true;
        }
        rebuildCV.notify_all();
    }

    // [PR-3] Deferred publish resubmit — Coordinator は Decision/Routing のみに徹する。
    //   ★ ISR Builder/Coordinator 分離: Coordinator は world build / publish を実行しない。
    //     deferred がある場合、publishRetryReady フラグを立てて RebuildThread を起床させるだけ。
    //     RebuildThread が processDeferredAdmission() を実行する（peek → evaluate → consume/discard → finishView → submitPublishRequest）
    //     （Builder 責務は RebuildThread に一元化）。
    //   ★ ビジーループ防止: predicate に hasDeferredRequest() を直接入れず、フラグ駆動にする。
    //     Deferred が継続しても RebuildThread は休眠し、Coordinator が次 1ms tick で再通知するまで
    //     再試行しない。これにより crossfade 終了まで CPU スピンすることはない。
    // ★ F6-5: watchdog 化 — 現行は毎 tick publishRetryReady を立てていた（= 実質 1ms polling）。
    //   F6 では fade-complete wake（P3, Timer.cpp）が正常経路となり、本 poll は lost-wake 自己修復
    //   専用として kDeferredWakeWatchdogTicks ごとにのみ発火する。publishRetryReady の意味・
    //   rebuildMutex→flag→unlock→notify の順序・hasDeferred_ を predicate にしない方針は不変。
    if (!isShutdownInProgress()
        && runtimeOrchestrator_ != nullptr
        && runtimeOrchestrator_->hasDeferredRequest())
    {
        if (++coordinatorDeferredWatchdogTicks_ >= kDeferredWakeWatchdogTicks)
        {
            coordinatorDeferredWatchdogTicks_ = 0;
            {
                std::lock_guard<std::mutex> lock(rebuildMutex);
                publishRetryReady = true;
            }
            rebuildCV.notify_one();
        }
    }
    else
    {
        coordinatorDeferredWatchdogTicks_ = 0;
    }

    // ★ Phase1: OverflowRing drain (relocated from timerCallback).
    {
        if (worldAuthority_.lifetime().getOverflowRing())
        {
            const auto drainResult = runtimePublicationBridge_.drainOverflowRing(
                *worldAuthority_.lifetime().getOverflowRing(), worldAuthority_.lifetime(), false);
            if (drainResult.reinjectedCount > 0)
                m_retireRouter->tryReclaim();
        }
    }

    // ★ E-1.9-B Phase2: Deferred retire drain (Q/E/T).
    //   Event-driven: CoordinatorLoop wakes via drainCv_ when Q/E/T receives entries
    //   (signalDrainWakeup() from enqueueWithRetry). The 1ms timeout fallback in
    //   waitForDrainSignalOrTimeout ensures periodic polling even without signals.
    //   E-1.9-A empty-guard inside drainDeferredRetireQueues(false) prevents
    //   wasted work on spurious wakes. Non-shutdown only (allowDuringShutdown=false).
    //   ★ B-I5: Inserted at END of runCoordinatorPhase, AFTER all existing phases —
    //   preserves existing phase ordering (processIntent → deferred resubmit → overflow drain).
    //   Q/E/T drain is the final step, ensuring epoch advances from overflow drain
    //   are visible before draining retirement stores.
    // ★ Phase 3A (P0-A): 保留 retire があるときだけ epoch を前進させ、その後 drain する。
    //   同一 head への前進は 1 回だけ（CoordinatorRetireAdvanceGate）。
    driveRetireReclaimFromCoordinator();

    drainDeferredRetireQueues(false);
}
