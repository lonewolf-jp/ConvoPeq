// DeferredPublicationTestAccess.h
// AudioEngineHarness 統合テスト専用の Friend Test Access。
//
// AudioEngine は private メンバ（runtimeOrchestrator_ / testFadingRuntimePresent_）を
// 持つため、テストから Orchestrator へ到達するには friend 宣言（AudioEngine.h:3515）
// が必要。本クラスは DeferredFlowIntegrationTests / DeferredPublishViewStateMachineTests
// の双方から共有する（グローバル名前空間・AudioEngine.h:122 の前方宣言に合わせる）。
//
// ★ Testing Principle（第13回レビュー反映・design-D4 修正）:
//   RebuildThread ownership（jassert ガード付き）を強制するオブジェクト
//   （DeferredPublishView / RuntimePublicationOrchestrator の deferred 系）は
//   AudioEngineHarness 上の Integration Test で検証する。
//   Standalone 単体テスト（main() + add_executable/add_test）は純粋 Policy
//   （PublicationAdmission::evaluateDeferred 等）にのみ予約する。

#pragma once

#include "audioengine/AudioEngine.h"
#include "audioengine/RuntimePublicationOrchestrator.h"
#include "audioengine/AtomicAccess.h"

class DeferredPublicationTestAccess final
{
public:
    static convo::isr::RuntimePublicationOrchestrator& orchestrator(AudioEngine& e) noexcept
    {
        return *e.runtimeOrchestrator_;
    }

    // Option-2 hook: DeferredFadingActive の「前提条件」（published world に
    // fading runtime が存在）を決定論的に作る。Production の Decision 判定
    // ロジックは一切変更しない（PublicationAdmission.cpp evaluate の
    // if (hasFading) → DeferredFadingActive 分岐はそのまま）。
    static void setFadingRuntimePresent(AudioEngine& e, bool on) noexcept
    {
        convo::publishAtomic(e.testFadingRuntimePresent_, on, std::memory_order_release);
    }

    // ★ Phase 5 IRFix-R: Harness には message loop が無く JUCE Timer が発火しないため、
    //   Timer の該当区間（view 写像 → Pin drain → DSP crossfade poll）を 1 tick 分駆動する。
    //   production の関数をそのまま呼ぶ（テスト専用の別経路は作らない）。
    static void driveDspCrossfadeTick(AudioEngine& e) noexcept
    {
        e.driveDspCrossfadeTickForTestNonRt();
    }

    // ★ Phase 5 IRFix-R: full Timer tick。deferred structural / finalize-aware の期限処理も
    //   含めて 1 tick 分駆動する（Harness の message pump だけでは tick が遅れ、
    //   STG-6-D1 の settle 中に deferred rebuild が残るため）。
    static void driveFullTimerTick(AudioEngine& e) noexcept
    {
        e.timerCallback();
    }

    // ★ R-51 診断: 破棄経路が参照する static owner が「このエンジン」を指しているか。
    //   destroyDSPCoreNodeRetryable は owner が nullptr だと pin 判定を行わずに解放するため、
    //   失敗時にどちらの分岐かを切り分けるための観測専用アクセサ。
    static bool handleInvalidationOwnerIsThis(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(AudioEngine::s_handleInvalidationOwner,
                                    std::memory_order_acquire) == &e;
    }

    // ★ STG-8: Coordinator 観測（liveLogicalRecoveryObligationCount /
    //   recoveryRetryRedriveCount）。AudioEngine の friend のため private 到達可能。
    static convo::isr::RuntimeIntentCoordinator& coordinator(AudioEngine& e) noexcept
    {
        return e.runtimePublicationBridge_;
    }

    // ★ STG-8-D3: retire-pressure throttle の test-only 設定。
    //   PublicationAdmission::evaluate の Pressure 分岐（:40-48）を決定論的に発火させる。
    static void setRetirePressureThrottle(AudioEngine& e, bool on) noexcept
    {
        convo::publishAtomic(e.retirePressurePublicationThrottleActive_, on, std::memory_order_release);
    }

    // ★ P0-A/案C (2026-11-29): SequenceStale discard 通知の test-only 注入。
    //   本番は Orchestrator の discard 分岐（discardCause==SequenceStale）が同じ関数を呼ぶ。
    //   harness では wake が committed sequence の更新より先に走り、deferred が Ready に
    //   なるため（P0-C の窓）、通知だけを注入して再評価経路を決定的に検証する。
    static void noteSequenceStaleDiscard(AudioEngine& e, int generation,
                                         std::uint64_t structuralHash) noexcept
    {
        e.noteDeferredSequenceStaleDiscard(generation, structuralHash);
    }

    // ★ P0-A/案C: commit 済み convolver projection の観測（再評価の冪等判定用）。
    [[nodiscard]] static std::uint64_t committedConvolverStructuralHash(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.lastCommittedConvolverStructuralHash_, std::memory_order_acquire);
    }

    [[nodiscard]] static bool committedConvolverHasIr(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.lastCommittedConvolverHasIr_, std::memory_order_acquire);
    }

    // ★ P0-A/案C: 現在の rebuild generation（通知の世代照合に使う）。
    [[nodiscard]] static int rebuildGeneration(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.rebuildRequestGeneration, std::memory_order_acquire);
    }

    // ★ P0-C (C3): sequence 観測の契約テスト用アクセサ（すべて観測専用・状態を変えない）。
    //   本番と同じ関数を呼ぶ（テスト用の別実装は作らない）。
    [[nodiscard]] static convo::isr::PublicationSequenceId observedWorldSequence(AudioEngine& e) noexcept
    {
        return e.runtimeOrchestrator_->observePublishedWorldSequenceNonRt();
    }

    // ★ Issue #321 PR2: 対象 publication の Receipt 完了を sequence 単位で直接確認する
    //   （観測のみ・状態変更なし）。AudioEngine::waitForPublishReceipt(seq, 0) は
    //   PublishReceiptWaiter::waitFor(seq, 0) を呼び、modular な watermark
    //   isCompleted(seq, lastCompleted_) で当該 sequence の完了を判定する。
    //   DeferredPublicationTestAccess は AudioEngine の friend なので既存 API をそのまま使う。
    [[nodiscard]] static bool publishReceiptCompletedForTest(
        AudioEngine& e, convo::isr::PublicationSequenceId seq) noexcept
    {
        return seq != 0 && e.waitForPublishReceipt(seq, 0);
    }

    [[nodiscard]] static convo::isr::PublicationSequenceId effectiveDeferredSequence(AudioEngine& e) noexcept
    {
        return e.runtimeOrchestrator_->effectiveDeferredSequenceNonRt();
    }

    [[nodiscard]] static convo::isr::PublicationSequenceId admissionSnapshotSequence(AudioEngine& e) noexcept
    {
        return e.runtimeOrchestrator_->buildDeferredAdmissionSnapshot().lastSequence;
    }

    // ★ P0-C (C3): P0-C の窓（World 公開済み・committed 未更新）を決定論的に作るための
    //   test-only 設定。RT 経路には存在しない。呼出し側が必ず元の値へ戻すこと。
    static void setLastCommittedPublicationSequence(AudioEngine& e,
                                                    convo::isr::PublicationSequenceId value) noexcept
    {
        convo::publishAtomic(e.lastCommittedPublicationSequence_, value, std::memory_order_release);
    }

    // ★ 案C: SequenceStale 通知の latch 状態（IR ロード中の保持を検証する）。
    [[nodiscard]] static bool deferredDiscardNoticePending(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.deferredDiscardNoticePending_, std::memory_order_acquire);
    }

    // ★ 案C: Shutdown 中の通知拒否を、実際の `isShutdownInProgress()` で確認するための seam。
    //   releaseResources は最後に Unprepared へ戻すため、停止後のエンジンは
    //   「shutdown 中」ではない。Releasing を一時的に設定して判定を検証する。
    //   呼出し側が必ず元の値へ戻すこと（停止済みエンジンでのみ使う）。
    static void setReleasingStateForTest(AudioEngine& e) noexcept
    {
        convo::publishAtomic(e.lifecycleState,
                             AudioEngine::EngineLifecycleState::Releasing,
                             std::memory_order_release);
    }

    [[nodiscard]] static int lifecycleStateForTest(AudioEngine& e) noexcept
    {
        return static_cast<int>(convo::consumeAtomic(e.lifecycleState, std::memory_order_acquire));
    }

    static void restoreLifecycleStateForTest(AudioEngine& e, int state) noexcept
    {
        convo::publishAtomic(e.lifecycleState,
                             static_cast<AudioEngine::EngineLifecycleState>(state),
                             std::memory_order_release);
    }

    // ★ STG-8-D1: rebuild generation の test-only  bump。
    //   新規 build の submit を伴わないため、deferred slot の generation-stale Discard を
    //   決定論的に発火させる（evaluateDeferred :82-84）。
    static void bumpRebuildGeneration(AudioEngine& e) noexcept
    {
        e.rebuildRequestGeneration.fetch_add(1, std::memory_order_acq_rel);
    }

    // ===== STG-9-D1 / RC-1: reclaim accounting 観測（production 変更ゼロ）=====
    //   AudioEngine は既に friend のため private へ到達可能。テスト専用 accessor のみで、
    //   production ヘッダ・production ロジック・可視性は一切変更しない。

    // outstanding deferred reclaim identity 数（RC-1 INV-1 の左辺）。
    static std::size_t pendingReclaimCount(AudioEngine& e) noexcept
    {
        std::lock_guard<std::mutex> lock(e.pendingReclaimHandlesMutex_);
        return e.pendingReclaimHandles_.size();
    }

    // reclaimInFlightCount_（Coordinator の近似カウンタ。RC-1 INV-1 の右辺）。
    static std::uint64_t reclaimInFlightCount(AudioEngine& e) noexcept
    {
        return e.runtimePublicationBridge_.getReclaimInFlightCount();
    }

    // DSPHandleRuntime へのテスト専用参照。STG-9-D1 の terminal sink
    // （AudioEngine::quarantineSlot の Step 3 と同じ DSPHandleRuntime::quarantineSlot）に
    // 生産コードと同一の経路で到達するために使う。
    static convo::isr::DSPHandleRuntime& handleRuntime(AudioEngine& e) noexcept
    {
        return e.dspHandleRuntime_;
    }

    // ★ Issue #321: 3系統 (truth store / DSPHandleRuntime / lane) 回帰テスト用観測点。
    static convo::isr::DSPQuarantineManager& quarantineManager(AudioEngine& e) noexcept
    {
        return e.dspQuarantineManager_;
    }

    static convo::isr::LifetimeState& retirementLifetime(AudioEngine& e) noexcept
    {
        return e.worldAuthority_.lifetime();
    }

    static bool engineQuarantineSlot(AudioEngine& e, std::uint32_t slot,
                                     std::uint64_t generation,
                                     convo::isr::QuarantineReason reason) noexcept
    {
        return e.quarantineSlot(slot, generation, reason);
    }

    // onRuntimeRetiredNonRt の監査カウンタを単体テストで釣り合わせる（test-only）。
    static void noteWorldPublishedForTest(AudioEngine& e, std::uint64_t worldId) noexcept
    {
        e.worldLifecycleAudit_.onWorldPublished(worldId, 0, {});
    }

    static void onRuntimeRetired(AudioEngine& e,
                                 const RuntimePublishWorld* world) noexcept
    {
        e.onRuntimeRetiredNonRt(world);
    }

    // ===== HD-1 (V-11 handle lifetime): production destroy path, no handle retire =====
    //   Production frees a DSPCore only after retiring its handle (DSPLifetimeManager) or
    //   after proving shutdown quiescence. This hook runs the same destroy function without
    //   retiring, which is the state the 2026-10-25 crash dump showed (slot Active, memory
    //   freed). Used only by V11EngineRetireProtectionTests (HD-1).
    static void destroyCoreNodeWithoutRetire(void* core) noexcept
    {
        AudioEngine::destroyDSPCoreNode(core);
    }

    // ===== F1' (pin) observation =====
    //   pinnedCount はスロットの pin 数を返す。F1-2 / F1-3 が
    //   「lease 保持中は 0 でない」「解除後は 0」を直接観測するために使う。
    static std::uint32_t pinnedCount(AudioEngine& e, std::uint32_t slot) noexcept
    {
        return e.dspHandleRuntime_.pinnedCount(slot);
    }

    //   pin 受付を閉じる（破棄側の第 1 段階をテストから単独実行するため）。
    static bool closePins(AudioEngine& e, const convo::isr::DSPHandle& h) noexcept
    {
        return e.dspHandleRuntime_.closePinsForDestroy(h.slot, h.generation);
    }

    //   期限付きで pin の消滅を待つ（破棄側の第 3 段階）。false = 待ちきれず **未解放**。
    static bool invalidateHandleBeforeDestroy(AudioEngine& e, void* core) noexcept
    {
        return e.invalidateHandleBeforeDestroy(core);
    }

    // F1'-b (deferred destroy) observation
    static std::size_t deferredDestroyResidentCount(AudioEngine& e) noexcept
    {
        return e.deferredDestroyResidentCount();
    }
    // F1'-b: cumulative deferral count (monotonic, not racy with the retry swap).
    static std::uint64_t deferredDestroyCount(AudioEngine& e) noexcept
    {
        return e.deferredDestroyCount();
    }
    // F1'-b production-path test: the D queue only destroys entries whose epoch is OLDER
    // than the min-reader epoch, so a retire issued at the current epoch is parked and no
    // deleter runs. The test must advance the publication epoch (exactly what the audio
    // thread does with EpochDomain::publishEpoch) to make the real drain attempt the destroy.
    static std::uint64_t publishEpochForTest(AudioEngine& e) noexcept
    {
        return e.m_retireRouter->publishEpoch();
    }
    static std::uint64_t currentEpochForTest(AudioEngine& e) noexcept
    {
        return e.m_retireRouter->currentEpoch();
    }
    static std::uint64_t minReaderEpochForTest(AudioEngine& e) noexcept
    {
        return e.m_retireRouter->minReaderEpoch();
    }
    static std::size_t pendingRetireCountForTest(AudioEngine& e) noexcept
    {
        return e.m_retireRouter->pendingRetireCount();
    }
    static std::uint32_t residentAtomicForTest(AudioEngine& e) noexcept
    {
        return e.m_retireRouter->residentCountAtomic();
    }
    // F-2 (2026-10-25): quarantine-slot destruction honours the pin contract.
    static bool destroyQuarantineSlotForTest(AudioEngine& e, std::uint32_t slot,
                                             std::uint64_t generation) noexcept
    {
        return e.dspHandleRuntime_.destroyQuarantineSlot(slot, generation);
    }
    // ★ F2 決定論化 (2026-12-07): Free List への登録を直接観測する。
    //   「Deferred が 0 になった」＝「Free List に返った」ではないため、
    //   回収完了の判定はこの 3 つで行う。
    static bool hasFreeSlotForTest(AudioEngine& e, std::uint32_t slot) noexcept
    {
        return e.dspHandleRuntime_.hasFreeSlotForTest(slot);
    }
    static std::size_t freeSlotCountForTest(AudioEngine& e) noexcept
    {
        return e.dspHandleRuntime_.freeSlotCountForTest();
    }
    static std::size_t freeSlotMultiplicityForTest(AudioEngine& e, std::uint32_t slot) noexcept
    {
        return e.dspHandleRuntime_.freeSlotMultiplicityForTest(slot);
    }
    static bool isQuarantineDeferredForTest(AudioEngine& e, std::uint32_t slot) noexcept
    {
        return e.dspHandleRuntime_.isQuarantineDeferred(slot);
    }
    static bool quarantineSlotForTest(AudioEngine& e, std::uint32_t slot,
                                      std::uint64_t generation) noexcept
    {
        return e.dspHandleRuntime_.quarantineSlot(slot, generation);
    }
    static std::size_t retryDeferredQuarantineForTest(AudioEngine& e) noexcept
    {
        return e.dspHandleRuntime_.retryDeferredQuarantineDestroy();
    }
    static std::uint32_t deferredQuarantineCountForTest(AudioEngine& e) noexcept
    {
        return e.deferredQuarantineDestroyCount();
    }
    // G (2026-10-25): drive the deferred-reclaim queue deterministically.
    static void drainDeferredRetireQueuesForTest(AudioEngine& e) noexcept
    {
        e.drainDeferredRetireQueues(true);
    }

    // ===== C-C (2026-12-04): rollback deferred の shutdown 接続 =====
    //   rollback の deferred 終端は production では
    //     (a) 通常 tick: tryReclaimResources -> retryDeferredRollbackDestroy
    //     (b) shutdown: releaseResources の最終 retry
    //   の 2 経路で行う。ここでは production と同じ関数をテストから直接駆動し、
    //   「pin 残留 → 何もしない」「pin 解放後 → 1 回だけ終端」を観測する。
    static bool rollbackRegistrationForTest(AudioEngine& e,
                                            const convo::isr::DSPHandle& h) noexcept
    {
        return e.rollbackDSPHandleRegistration(h);
    }
    static std::uint32_t deferredRollbackCountForTest(AudioEngine& e) noexcept
    {
        return e.dspHandleRuntime_.deferredRollbackCount();
    }
    static std::uint64_t deferredRollbackGenerationForTest(
        AudioEngine& e, std::uint32_t slot) noexcept
    {
        return e.dspHandleRuntime_.deferredRollbackGenerationOf(slot);
    }
    static std::size_t retryDeferredRollbackForTest(AudioEngine& e) noexcept
    {
        return e.dspHandleRuntime_.retryDeferredRollbackDestroy();
    }
    static std::uint64_t deferredRollbackResidentForTest(AudioEngine& e) noexcept
    {
        return e.collectDrainAudit().deferredRollbackResident;
    }
    // retry が marker を取得した回数を数える（shutdown drain が rollback retry に
    // 到達したことの観測。既定は nullptr）。
    static void setRollbackRetryObserverForTest(
        AudioEngine& e,
        convo::isr::DSPHandleRuntime::DeferredRollbackRetryObserver observer,
        void* context) noexcept
    {
        e.dspHandleRuntime_.setDeferredRollbackRetryObserverForTest(observer, context);
    }
    // rollback で終端した handle の台帳エントリを掃除する（テスト後始末専用）。
    static void eraseHandleMapForTest(AudioEngine& e,
                                      const convo::isr::DSPHandle& h) noexcept
    {
        static_cast<void>(e.eraseByHandle(h));
    }

    // G (2026-10-26): retirement epoch of the oldest pending reclaim identity. The safety
    // predicate is isOlder(retireEpoch, minReaderEpoch); exposing it lets a test assert the
    // PROPERTY (reclaim only after min passed the retire epoch) instead of assuming that no
    // other reader exists in the process.
    static std::uint64_t pendingRetireEpochForTest(AudioEngine& e) noexcept
    {
        std::lock_guard<std::mutex> lock(e.pendingReclaimHandlesMutex_);
        return e.pendingReclaimHandles_.empty()
            ? 0 : e.pendingReclaimHandles_.front().retireSequence;
    }
    static std::size_t retryDeferredDestroys(AudioEngine& e) noexcept
    {
        return e.retryDeferredDestroys();
    }

    // F1'-b 監査対応: 通常 tick（早期 return を含む）をテストから叩く。
    static void tickReclaimForTest(AudioEngine& e) noexcept
    {
        e.tryReclaimResources();
    }
    static std::uint32_t deferredResidentAtomic(AudioEngine& e) noexcept
    {
        return e.deferredDestroyResidentAtomic();
    }
    // ★ R-51: 破棄専用索引の滞留数（索引リークの検出用）。
    static std::size_t destroyIndexResidentCount(AudioEngine&) noexcept
    {
        return AudioEngine::destroyIndexResidentForTest();
    }
    static std::size_t terminalDeferredResidentCount(AudioEngine& e) noexcept
    {
        return e.m_retireRouter->terminalDeferredResidentCount();
    }
    static std::size_t terminalRetryableResidentCount(AudioEngine& e) noexcept
    {
        return e.m_retireRouter->terminalRetryableResidentCount();
    }
    // E (2026-10-25): Deferred ownership transfers to the callee.
    static std::uint64_t terminalOwnershipTransferredCount(AudioEngine& e) noexcept
    {
        return e.m_retireRouter->terminalOwnershipTransferredCount();
    }

    // F1'-b: TerminalReclaimAuthority の drain をテストから駆動する
    //   （drainTerminalReclaim は private のため、公開 tryReclaim 経由で呼ぶ）。
    static void drainTerminalForTest(AudioEngine& e) noexcept
    {
        e.tryReclaimResources();
    }

    // F1'-b: drainAll() をテストから駆動する（shutdown 相当の強制 drain）。
    static void drainAllTerminalForTest(AudioEngine& e) noexcept
    {
        e.m_retireRouter->drainAllTerminalForTest();
    }
    // 再試行可能な破棄を直接駆動する（D/Q/E を経由せず、T の契約だけを見る）。
    // ★ 監査 B-1 対応: ルータの terminalReclaimRetryable は「Deferred を格納しない」
    //   契約に変わった（所有権の一元化）。Terminal 単体の Deferred 保持を検証するには
    //   storeRetryable を直接叩く必要がある。
    static bool storeRetryableDirectForTest(AudioEngine& e, void* ptr,
                                            RetryableDeleter retryable,
                                            std::uint64_t epoch) noexcept
    {
        return e.m_retireRouter->storeRetryableDirectForTest(ptr, retryable, epoch);
    }

    // ルータ API 経由（所有権一元化の検証用）。
    static bool storeRetryableForTest(AudioEngine& e, void* ptr,
                                      RetryableDeleter retryable,
                                      std::uint64_t epoch) noexcept
    {
        return e.m_retireRouter->terminalReclaimRetryable(
            ptr, retryable, epoch, DeletionEntryType::Generic, "f1b-test");
    }

    // R8-4: control the shutdown-in-progress predicate so the clear path can be exercised
    // in the ShutdownDiscarded branch, and restore the original state afterwards.
    // EngineLifecycleState: 0 Unprepared, 1 Preparing, 2 Prepared, 3 Releasing, 4 Destroyed
    // (isShutdownInProgress() is true for 3 and 4).
    static int getLifecycleStateRaw(AudioEngine& e) noexcept
    {
        return static_cast<int>(convo::consumeAtomic(e.lifecycleState, std::memory_order_acquire));
    }

    static void setLifecycleStateRaw(AudioEngine& e, int v) noexcept
    {
        convo::publishAtomic(e.lifecycleState,
                             static_cast<AudioEngine::EngineLifecycleState>(v),
                             std::memory_order_release);
    }

    // pendingReclaimHandles_ 内に指定 handle と一致する entry があるか。
    // STG-9-D1 の test-induced identity の presence / terminal-drop を直接検証する。
    // （slot 世代再利用により stale entry が同居し得るため、global 件数だけでは
    //   test-induced identity の終端を特定できない。）
    static bool pendingContains(AudioEngine& e, const convo::isr::DSPHandle& h) noexcept
    {
        std::lock_guard<std::mutex> lock(e.pendingReclaimHandlesMutex_);
        for (const auto& id : e.pendingReclaimHandles_)
        {
            if (id.handle == h)
                return true;
        }
        return false;
    }

    // ===== STG-11-D3: affinity failure observation（production 変更ゼロ）=====
    //   AudioEngine の friend のため private 到達可能。record/report は
    //   production の private member であり、test からのみ friend 経由で呼ぶ。
    //   RT 側の record は OS 呼び出しを伴わないため、合成値で直接検証できる。

    // RT-side record と同一の記録を実行する（synthetic kind/mask/err）。
    //   OS failure injection を行わずに transport 両端を検証するため、
    //   production と同じ private 関数を合成値で駆動する。
    static void recordAffinityFailure(AudioEngine& e, std::uint32_t kind, std::uint64_t mask,
                                      std::uint32_t err) noexcept
    {
        e.recordAffinityFailure(kind, static_cast<DWORD_PTR>(mask), static_cast<DWORD>(err));
    }

    // NonRT diagnosis を実行する（timerCallback と同一の入口）。
    static void reportAffinityFailure(AudioEngine& e) noexcept
    {
        e.reportAffinityFailureIfRecorded();
    }

    static bool affinityFailureObserved(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.affinityFailureObserved_, std::memory_order_acquire);
    }

    static std::uint64_t affinityFailureCount(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.affinityFailureCount_, std::memory_order_acquire);
    }

    static std::uint64_t affinityFailureLastMask(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.affinityFailureLastMask_, std::memory_order_acquire);
    }

    static std::uint32_t affinityFailureLastError(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.affinityFailureLastError_, std::memory_order_acquire);
    }

    static std::uint32_t affinityFailureLastKind(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.affinityFailureLastKind_, std::memory_order_acquire);
    }

    static std::uint64_t affinityFailureReportedCount(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.affinityFailureReportedCount_, std::memory_order_acquire);
    }

    // ===== STG-11-D4: success observation（production 変更ゼロ）=====
    //   D3 と同一の friend 経路。record/report は production の private member。
    //   RT 側の record は OS 呼び出しを伴わないため、合成値で直接検証できる。

    // RT-side record と同一の記録を実行する（synthetic kind/a/b/c）。
    static void recordSuccessObserved(AudioEngine& e, std::uint32_t kind,
                                      std::uint64_t a, std::uint64_t b,
                                      std::uint64_t c) noexcept
    {
        e.recordSuccessObserved(kind, a, b, c);
    }

    // NonRT diagnosis を実行する（timerCallback と同一の入口）。
    static void reportSuccess(AudioEngine& e) noexcept
    {
        e.reportSuccessIfRecorded();
    }

    static bool successObserved(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.successObserved_, std::memory_order_acquire);
    }

    static std::uint64_t successCount(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.successCount_, std::memory_order_acquire);
    }

    static std::uint32_t successKind(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.successKind_, std::memory_order_acquire);
    }

    static std::uint64_t successA(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.successA_, std::memory_order_acquire);
    }

    static std::uint64_t successB(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.successB_, std::memory_order_acquire);
    }

    static std::uint64_t successC(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.successC_, std::memory_order_acquire);
    }

    static std::uint64_t successReportedCount(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.successReportedCount_, std::memory_order_acquire);
    }

    // ===== STG-11-D5: MMCSS event observation（production 変更ゼロ）=====
    //   D3/D4 と同一の friend 経路。record/report は production の private member。

    static void recordMmcssEvent(AudioEngine& e, std::uint32_t kind,
                                 std::uint64_t a, std::uint64_t b,
                                 std::uint64_t c, std::uint64_t d) noexcept
    {
        e.recordMmcssEventObserved(kind, a, b, c, d);
    }

    // NonRT diagnosis を実行する（timerCallback と同一の入口）。
    static void reportMmcssEvent(AudioEngine& e) noexcept
    {
        e.reportMmcssEventIfRecorded();
    }

    static bool mmcssObserved(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.mmcssObserved_, std::memory_order_acquire);
    }

    static std::uint64_t mmcssCount(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.mmcssCount_, std::memory_order_acquire);
    }

    static std::uint32_t mmcssKind(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.mmcssKind_, std::memory_order_acquire);
    }

    static std::uint64_t mmcssA(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.mmcssA_, std::memory_order_acquire);
    }

    static std::uint64_t mmcssB(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.mmcssB_, std::memory_order_acquire);
    }

    static std::uint64_t mmcssC(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.mmcssC_, std::memory_order_acquire);
    }

    static std::uint64_t mmcssD(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.mmcssD_, std::memory_order_acquire);
    }

    static std::uint64_t mmcssReportedCount(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.mmcssReportedCount_, std::memory_order_acquire);
    }

    // ===== R8 (P1): RebuildThread lifecycle + ownership, for the C1 ordering and
    //   Release-enforcement tests (production change: none).
    static bool rebuildThreadShouldExitOf(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.rebuildThreadShouldExit, std::memory_order_acquire);
    }

    static bool rebuildThreadStoppedOf(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.rebuildThreadStopped, std::memory_order_acquire);
    }

    static bool isRebuildThreadOf(AudioEngine& e) noexcept
    {
        return e.isRebuildThread();
    }

    static bool rebuildThreadIdIsEmpty(AudioEngine& e) noexcept
    {
        return e.rebuildThreadId() == std::thread::id{};
    }

    // ★ R8 (P1): the ownership token the worker publishes on entry and clears on exit.
    static std::uint64_t rebuildThreadTokenOf(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.rebuildThreadToken_, std::memory_order_acquire);
    }

    // ===== D8-2-B-1 T10-c: the PRODUCTION provider used by SnapshotCoordinator =====
    //   AudioEngine constructs SnapshotCoordinator with m_epochDomain
    //   (AudioEngine.CtorDtor.cpp:28), NOT with the retire router. That distinction decides
    //   T10's RT-boundary question: EpochDomain::enqueueRetire is the lock-free MPSC ring
    //   (DeferredDeletionQueue::enqueue), while ISRRetireRouter::enqueueRetire may escalate to
    //   tryReclaim() -> deleter -> free on queue pressure. T10-c must therefore be observed
    //   against EpochDomain.
    static convo::EpochDomain& epochDomain(AudioEngine& e) noexcept
    {
        return e.m_epochDomain;
    }

    // ===== D8-2-B-1 T9: DSP delete-count observability =====
    //   destroyDSPCoreNodeRetryable() is the ONLY place that destroys a DSPCore
    //   (`core->~DSPCore(); convo::aligned_free(core);`, AudioEngine.Threading.cpp:39-42),
    //   and it reports whether the object was actually destroyed (Destroyed) or retained
    //   because a pin was still held (Deferred). Exposing it here lets a test count REAL DSP
    //   destructions through the production funnel without adding a production counter:
    //   DSPLifetimeManager hardcodes &AudioEngine::destroyDSPCoreNode as the deleter, so a
    //   counting deleter cannot be injected from outside (T9 option (a) is not available as
    //   written; this accessor is the test-only equivalent).
    static DestroyOutcome destroyCoreNodeRetryable(void* core) noexcept
    {
        return AudioEngine::destroyDSPCoreNodeRetryable(core);
    }

    // ★ Issue #328 候補1A: Producer Lease / Enqueue cleanup の決定論的検証用アクセサ。
    [[nodiscard]] static std::uint64_t publicationSequenceCounterForTest(AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.publicationSequenceCounter_, std::memory_order_acquire);
    }

    [[nodiscard]] static std::size_t ownerChannelSizeForTest(AudioEngine& e) noexcept
    {
        return e.worldAuthority_.ownerChannel().size();
    }

    [[nodiscard]] static bool pendingPublishRegistryHasForTest(
        AudioEngine& e, convo::isr::PublicationSequenceId seq) noexcept
    {
        return e.worldAuthority_.registry().lookup(seq) != nullptr;
    }

    // 実 Timer helper 経路（tryPublishIdleWorldFireAndForget）を 1 回駆動する。
    [[nodiscard]] static AudioEngine::IdlePublishAttemptResult runTimerIdleHelperResultForTest(
        AudioEngine& e) noexcept
    {
        const auto view = e.sampleTimerWorldViewNonRt();
        return e.tryPublishIdleWorldFireAndForget(
            view, convo::ObserveChannel::Message, e.mtTimerFadeTagId_);
    }

    [[nodiscard]] static convo::isr::PublicationSequenceId runTimerIdleHelperForTest(
        AudioEngine& e) noexcept
    {
        return runTimerIdleHelperResultForTest(e).sequenceId;
    }

    // ★ PR-2: 固定 view での helper 呼出し（Issue #328 Test 2 / PR2-T70 duplicate 用）。
    [[nodiscard]] static AudioEngine::TimerWorldView sampleTimerWorldViewForTest(
        AudioEngine& e) noexcept
    {
        return e.sampleTimerWorldViewNonRt();
    }

    [[nodiscard]] static AudioEngine::IdlePublishAttemptResult runTimerIdleHelperWithViewForTest(
        AudioEngine& e, const AudioEngine::TimerWorldView& view) noexcept
    {
        return e.tryPublishIdleWorldFireAndForget(
            view, convo::ObserveChannel::Message, e.mtTimerFadeTagId_);
    }

    [[nodiscard]] static AudioEngine::IdlePublishAttemptResult runTimerIdleWrapperForTest(
        AudioEngine& e, const AudioEngine::TimerWorldView& view) noexcept
    {
        return e.publishIdleWorldForDeferredNonRt(view);
    }

    [[nodiscard]] static AudioEngine::IdlePublishAttemptTable::BindOutcome
    bindIdlePublishAttemptForTest(
        AudioEngine& e,
        const AudioEngine::IdlePublishAttemptReservation& reservation,
        convo::isr::PublicationSequenceId seq) noexcept
    {
        return e.idlePublishAttempts_.bindPending(reservation, seq);
    }

    [[nodiscard]] static bool tryLockIdlePublishDrainGateForTest(AudioEngine& e) noexcept
    {
        if (! e.idlePublishAttemptGateMutex_.try_lock())
            return false;
        e.idlePublishAttemptGateMutex_.unlock();
        return true;
    }

    static void seedPendingDspCompletionRetireForTest(
        AudioEngine& e, std::uint64_t runtimeUuid,
        convo::isr::PublicationSequenceId requiredSequence = 0) noexcept
    {
        e.pendingDspCompletionRetire_.active = true;
        e.pendingDspCompletionRetire_.requiredSequence = requiredSequence;
        e.pendingDspCompletionRetire_.runtimeUuid = runtimeUuid;
    }

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    [[nodiscard]] static bool registerPendingDspRetireForTest(
        AudioEngine& e,
        AudioEngine::DSPCore* dsp,
        convo::isr::DSPHandle handle,
        std::uint64_t runtimeUuid,
        convo::isr::PublicationSequenceId requiredSequence) noexcept
    {
        return e.pendingDspRetires_.tryRegister(
            dsp, handle, convo::isr::CrossfadeId {}, runtimeUuid, requiredSequence);
    }

    [[nodiscard]] static AudioEngine::PendingDSPRetireRegistry::Entry
    pendingDspRetireEntryForTest(AudioEngine& e, std::size_t index) noexcept
    {
        AudioEngine::PendingDSPRetireRegistry::Entry entries[AudioEngine::PendingDSPRetireRegistry::kCapacity] {};
        const auto count = e.pendingDspRetires_.snapshot(
            entries, AudioEngine::PendingDSPRetireRegistry::kCapacity);
        return index < count ? entries[index] : AudioEngine::PendingDSPRetireRegistry::Entry {};
    }

    static void clearPendingDspRetiresForTest(AudioEngine& e) noexcept
    {
        for (std::size_t i = 0; i < AudioEngine::PendingDSPRetireRegistry::kCapacity; ++i)
            e.pendingDspRetires_.atForTest(i) = AudioEngine::PendingDSPRetireRegistry::Entry {};
    }
#endif

    [[nodiscard]] static bool pendingDspCompletionRetireActiveForTest(
        const AudioEngine& e) noexcept
    {
        return e.pendingDspCompletionRetire_.active;
    }

    [[nodiscard]] static convo::isr::PublicationSequenceId
    pendingDspCompletionRetireRequiredSequenceForTest(const AudioEngine& e) noexcept
    {
        return e.pendingDspCompletionRetire_.requiredSequence;
    }

    static void clearPendingDspCompletionRetireForTest(AudioEngine& e) noexcept
    {
        e.pendingDspCompletionRetire_ = AudioEngine::PendingDspCompletionRetire {};
    }

    // ★ PR-2: table snapshot / テスト専用注入 / 観測。
    [[nodiscard]] static AudioEngine::IdlePublishAttemptTable::Snapshot
    idlePublishAttemptSnapshotForTest(AudioEngine& e) noexcept
    {
        return e.idlePublishAttempts_.snapshot();
    }

    // ★ PR-2 R6: テストからの直接予約も production と同じ G 複合文内で行う唯一の helper。
    [[nodiscard]] static AudioEngine::IdlePublishAttemptTable::ReserveResult
    reserveIdlePublishAttemptForTest(
        AudioEngine& e, const AudioEngine::IdlePublishAttemptKey& key) noexcept
    {
        std::lock_guard<std::mutex> gate(e.idlePublishAttemptGateMutex_);
        return e.idlePublishAttempts_.tryReserve(key, e.idlePublishBaselineFrozen_);
    }

    static bool injectPendingIdlePublishAttemptForTest(
        AudioEngine& e,
        const AudioEngine::IdlePublishAttemptKey& key,
        convo::isr::PublicationSequenceId seq) noexcept
    {
        if (seq == 0)
            return false;

        auto& table = e.idlePublishAttempts_;
        const std::lock_guard<std::mutex> lock(table.mutex_);

        for (auto& entry : table.entries_)
        {
            if (entry.state == AudioEngine::IdlePublishAttemptState::Free)
            {
                entry = AudioEngine::IdlePublishAttemptEntry {};
                entry.state = AudioEngine::IdlePublishAttemptState::Pending;
                entry.key = key;
                entry.publishSequence = seq;
                entry.reservationGeneration = 1;
                return true;
            }
        }

        return false;
    }

    static void clearIdlePublishAttemptsForTest(AudioEngine& e) noexcept
    {
        auto& table = e.idlePublishAttempts_;
        const std::lock_guard<std::mutex> lock(table.mutex_);

        for (auto& entry : table.entries_)
            entry = AudioEngine::IdlePublishAttemptEntry {};

        table.terminalShutdown_ = false;
    }

    static std::size_t cancelReservedIdlePublishAttemptsForTest(AudioEngine& e) noexcept
    {
        auto& table = e.idlePublishAttempts_;
        const std::lock_guard<std::mutex> lock(table.mutex_);
        std::size_t cancelled = 0;

        for (auto& entry : table.entries_)
        {
            if (entry.state == AudioEngine::IdlePublishAttemptState::Reserved)
            {
                entry = AudioEngine::IdlePublishAttemptEntry {};
                ++cancelled;
            }
        }

        return cancelled;
    }

    static void terminalDiscardIdlePublishAttemptsForTest(AudioEngine& e) noexcept
    {
        e.idlePublishAttempts_.terminalDiscardForShutdown();
    }

    static void noteIdlePublishAttemptCompletedForTest(
        AudioEngine& e, convo::isr::PublicationSequenceId seq) noexcept
    {
        e.noteIdlePublishAttemptCompleted(seq);
    }

    [[nodiscard]] static std::size_t invokeDrainCompletedPinsGuardedForTest(
        AudioEngine& e) noexcept
    {
        return e.drainCompletedPinsGuardedNonRt();
    }

    // memory_order: owner 登録は release（IdlePublishDrainOwnerGuard ctor）、
    //   観測は acquire。PR2_M §5.1 / §5.3 の HB 対を test-only で観測する。
    [[nodiscard]] static std::thread::id idlePublishDrainOwnerThreadForTest(
        const AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.idlePublishDrainOwnerThread_, std::memory_order_acquire);
    }

    static void lockIdlePublishDrainGateForTest(AudioEngine& e) noexcept
    {
        e.idlePublishAttemptGateMutex_.lock();
    }

    static void unlockIdlePublishDrainGateForTest(AudioEngine& e) noexcept
    {
        e.idlePublishAttemptGateMutex_.unlock();
    }

    static void setNextIdlePublishBaselineIdForTest(
        AudioEngine& e, std::uint64_t value) noexcept
    {
        e.nextIdlePublishBaselineId_ = value;
    }

    static void setIdlePublishBaselineFrozenForTest(AudioEngine& e, bool frozen) noexcept
    {
        e.idlePublishBaselineFrozen_ = frozen;
    }

    [[nodiscard]] static bool idlePublishBaselineFrozenForTest(const AudioEngine& e) noexcept
    {
        return e.idlePublishBaselineFrozen_;
    }

    [[nodiscard]] static std::uint64_t nextIdlePublishBaselineIdForTest(
        const AudioEngine& e) noexcept
    {
        return e.nextIdlePublishBaselineId_;
    }

    [[nodiscard]] static AudioEngine::IdlePublishAttemptBaseline
    idlePublishAttemptBaselineForTest(const AudioEngine& e) noexcept
    {
        return e.idlePublishAttemptBaseline_;
    }

    [[nodiscard]] static AudioEngine::IdlePublishWakeBaseline
    idlePublishWakeBaselineForTest(const AudioEngine& e) noexcept
    {
        return e.idlePublishWakeBaseline_;
    }

    static void setIdlePublishBaselinesForTest(
        AudioEngine& e,
        AudioEngine::IdlePublishAttemptBaseline attemptBaseline,
        AudioEngine::IdlePublishWakeBaseline wakeBaseline) noexcept
    {
        e.idlePublishAttemptBaseline_ = attemptBaseline;
        e.idlePublishWakeBaseline_ = wakeBaseline;
    }

    [[nodiscard]] static AudioEngine::IdlePublishBaselineAllocation
    allocateIdlePublishBaselineIdForTest(AudioEngine& e) noexcept
    {
        return e.allocateIdlePublishBaselineId();
    }

    static void noteIdlePublishCompletionBaselineForTest(
        AudioEngine& e,
        convo::isr::PublicationSequenceId viewSequence,
        std::uint64_t fadingRuntimeUuid,
        std::uintptr_t fadingDspAddress) noexcept
    {
        e.noteIdlePublishCompletionBaseline(viewSequence, fadingRuntimeUuid, fadingDspAddress);
    }

    // ★ Issue #328 候補1A 是正 (LINT-AE-011): TLS 置換後の所有者管理の検証用アクセサ。
    [[nodiscard]] static std::thread::id publicationProducerLeaseOwnerThreadForTest(
        const AudioEngine& e) noexcept
    {
        return convo::consumeAtomic(e.publicationProducerLeaseOwnerThread_, std::memory_order_acquire);
    }

    [[nodiscard]] static bool publicationProducerLeaseThreadRegisteredForTest(
        const std::thread::id& tid) noexcept
    {
        return AudioEngine::isPublishProducerLeaseThreadRegistered(tid);
    }
};
