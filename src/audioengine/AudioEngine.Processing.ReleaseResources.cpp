#include <JuceHeader.h>
#include "AudioEngine.h"
#include "core/RuntimeReaderContext.h"
#include "DSPLifetimeManager.h"
#include "RuntimeBuilder.h"
#include "NoiseShaperLearner.h"
#include "RuntimePublicationOrchestrator.h"  // ★ work37: clearDeferredForShutdown 完全型必要
#include "ISRRetireOverflowRing.h"           // ★ Phase2: RetireOverflowEntry 完全型
#include "ISRDSPQuarantineTransaction.h"     // ★ Issue #321: 3系統 quarantine transaction lock

namespace {

#include <debugapi.h>

static juce::String captureCallStack()
{
    void* stack[32];
    WORD frames = CaptureStackBackTrace(1, 32, stack, nullptr);
    juce::String result;
    for (WORD i = 0; i < frames; ++i)
    {
        if (i > 0) result += "\n";
        result += juce::String::toHexString(reinterpret_cast<uintptr_t>(stack[i]));
    }
    return result;
}

void diagLog(const juce::String& message)
{
    DBG(message);
    juce::Logger::writeToLog(message);
}
}

void AudioEngine::releaseResources()
{
    ASSERT_NON_RT_THREAD();
    diagLog("[DIAG] releaseResources: enter");

    // ★ D167-2: terminal / reconfigure 境界（D166 Option 1 最小增量）。
    //   JUCE 契約上 releaseResources() は reconfigure（device switch / SR・BS 変更 /
    //   device 再列挙）と terminal shutdown の両方で同一入口から呼ばれる（D166 §3）。
    //   callee 側から terminal 性は判定できないため、caller が requestTerminalRelease()
    //   を呼んだ場合のみ terminal pipeline を実行する。それ以外は reconfigure pass
    //   （releaseResourcesForReconfigure — DSP buffer / device-dependent resource のみ解放・
    //   admission Open 維持）に委譲する。
    //   terminal intent は consume-once: 受領した pass が消費する。
    //   - terminal pass: 交換して true を取得 → 従来 pipeline を無変更で実行（D167-4）。
    //   - reconfigure pass: フラグは保持される（誤って JUCE が先に release を呼んだ場合も
    //     terminal intent は失われず、次の requestTerminalRelease 付き pass で消化される）。
    const bool terminalRelease = convo::exchangeAtomic(terminalReleaseRequested_,
                                                       false,
                                                       std::memory_order_acq_rel);
    if (!terminalRelease)
    {
        diagLog("[DIAG] releaseResources: reconfigure pass (terminal intent not set)");
        releaseResourcesForReconfigure();
        return;
    }
    diagLog("[DIAG] releaseResources: terminal pass (terminal intent consumed)");

    auto previousState = convo::consumeAtomic(lifecycleState, std::memory_order_acquire);
    for (;;)
    {
        if (previousState == EngineLifecycleState::Destroyed)
        {
            diagLog("[DIAG] releaseResources: ignored in Destroyed state");
            return;
        }

        if (previousState == EngineLifecycleState::Unprepared)
        {
            auto cs = captureCallStack();
            diagLog("[DIAG] releaseResources: duplicate release ignored (already Unprepared)\n"
                    "Callstack:\n" + cs);
            return;
        }

        if (previousState == EngineLifecycleState::Releasing)
        {
            diagLog("[DIAG] releaseResources: already Releasing");
            return;
        }

        if (convo::compareExchangeAtomic(lifecycleState,
                         previousState,
                         EngineLifecycleState::Releasing,
                         std::memory_order_acq_rel,
                         std::memory_order_acquire))
            break;
    }

    // P0-A0: LifecycleIsolationRuntime integration - enter release phase
    auto lifecycleToken = lifecycleRuntime_.enterRelease();

    setShutdownPhase(ShutdownPhase::StopAcceptingWork, "releaseResources");
    shutdownRuntime_.transitionTo(convo::isr::ShutdownPhase::AudioStopped);
    runtimePublicationBridge_.requestShutdown();

    // ★ D101-33-C (D101-33-B A′ design): Early Close Convergence.
    //   closeAdmission() を requestShutdown() 直後へ前倒し（旧位置: shutdownCoordinatorLoop/
    //   stopRebuildThread 後の :198 付近）。これにより admission authority（packedState_）と
    //   transport gate の閉鎖時刻が収束し、「admission は開いているが transport gate は
    //   閉じている」不整合区間が消滅する。
    //   - この時点以降の tryAdmit は Closing/Closed を読んで拒否（副作用ゼロ）。
    //   - 先行して tryAdmit 済みの producer は outstanding()>0 として観測され、
    //     下段の joinProducers retry loop（:198 付近・維持）が durable release + drain を待つ。
    //   - joinProducers() 自体は count==0 && Closing を要求するため、ここでは呼ばない
    //     （producer join 後に下段で実行）。
    shutdownRuntime_.closeAdmission();

    // ★ [work70 v9.11] MMCSS シャットダウン: フラグ経由で Audio Thread に委譲。
    //    Message Thread はフラグのみセットし、実際の AvRevert は次回コールバックで実行される。
    //    NativeRT モード（useMmcssPriority=false）の復元は finalizeMmcssShutdown() で行う。
    {
        const auto mmcssPolicy = getCurrentMmcssPolicy();
        if (mmcssPolicy == MmcssPolicy::SelfManagedProAudio
            || mmcssPolicy == MmcssPolicy::SelfManagedPlayback)
        {
            convo::publishAtomic(mmcssShutdownRequested, true, std::memory_order_release);
        }
        // JuceManaged / None → JUCE manages shutdown. NativeRT は finalizeMmcssShutdown で復元。
    }
    finalizeMmcssShutdown();

    // 非MT起点の pending rebuild 要求と AsyncUpdater キューをシャットダウン直後に廃棄する。
    // stopRebuildThread より先に実行して handleAsyncUpdate が後から rebuild を発火しないようにする。
    clearRebuildReason(RebuildReason::StructuralFromNonMT);
    clearRebuildReason(RebuildReason::DeferredStructural);
    clearRebuildReason(RebuildReason::DeferredFinalizeAware);
    convo::publishAtomic(deferredFinalizeFirstSeenTicks_, 0, std::memory_order_release);
    cancelPendingUpdate();
    crossfadeRuntime_.reset();
    // ★ D135-3 Gate 2 Rev.2 §1-1 (S1): releaseResources lifecycle — crossfadeRuntime_ reset と
    //   episode 会計 reset の対称性（teardown で初期状態へ）。
    if (runtimeOrchestrator_)
        runtimeOrchestrator_->resetRedriveBudget();
    convo::publishAtomic(latencyResetPending, false, std::memory_order_release);
    convo::publishAtomic(lastIssuedConvolverStructuralHash_, 0, std::memory_order_release);
    convo::publishAtomic(lastCommittedConvolverStructuralHash_, 0, std::memory_order_release);
    convo::publishAtomic(lastCommittedConvolverHasIr_, false, std::memory_order_release);
    // ★ P0-A/案C: shutdown / release では再評価通知も破棄する（再投入禁止）。
    clearDeferredDiscardNotice();
    convo::publishAtomic(currentSampleRate, 0.0, std::memory_order_release);

    convo::publishAtomic(inputLevelLinear, 0.0f, std::memory_order_release);
    convo::publishAtomic(outputLevelLinear, 0.0f, std::memory_order_release);

    // ★ C09S-7 段階10 (設計 §2.5.3 項目 4 / §3.7): Learner を止める前に Snapshot worker を止める。
    //   順序は shutdown → waitForThreadToExit → detach → stopLearning である（項目 9）。
    //   detach が in-flight を待つため、stopLearning の workerThread.join() と交差しない。
    //   ★ ここで learnerSnapshotMutex_ も sessionMutex も保持していない
    //     （保持したまま呼ぶと相互待ちになる。設計 §2.5.6）。
    (void)shutdownHealthySnapshotPipeline();

    if (noiseShaperLearner)
    {
        juce::Logger::writeToLog("[AudioEngine] releaseResources: stopping learner");
        noiseShaperLearner->stopLearning();
    }

    resetLearningControlState();
    setShutdownPhase(ShutdownPhase::StopAudio, "releaseResources");

    // ★ D169-1R (RC-D169-1-2): activeRuntimeDSPSlot / fadingRuntimeDSPSlot は placeholder 専用
    //   レガシースロット（h:2265 comment 参照 — rebuild publish は pointer slot を更新しない）であり、
    //   下記 capture は topology observation 用にのみ使用する（ownership authority に昇格させない）。
    //   ★ D169-1R (RC-D169-1-1): pointer-value retirement は廃止。旧 :352-359 の
    //   lifetimeForShutdown.retire(activeToRelease 等) は retireDSPHandleForRuntime の
    //   raw-pointer map key lookup（address reuse で生存 DSP を誤 lookup し二重破壊・
    //   D169-1 probe8/9 実測 0xC0000005）であり、D162-2-E (E-2) が dtor から廃止済みの
    //   pattern の残存だった。registered DSP の terminal disposition は本 pass 下段の
    //   handle-based 経路（getActive/FadingRuntimeDSPHandle → dspHandleRuntime_.retire →
    //   tryShutdownQuiescentReclaim → V-D-b authority retire）に一本化する。
    //   capture 値自体は handle 経路で全て disposition 済みのため観測専用（juce::ignoreUnused）。
    DSPCore* activeToRelease = nullptr;
    DSPCore* fadingToRelease = nullptr;

    {
        std::lock_guard<std::mutex> lk(rebuildMutex);
        const convo::RuntimeReaderContext messageCtx{ messageThreadRcuReader, convo::ObserveChannel::Message,
                                                      mtReleaseTagId_ };
        const auto runtimeReadHandle = makeRuntimeReadHandle(messageCtx);
        validateDistinctRuntimeSlots("releaseResources.beforeClear",
                 getActiveRuntimeDSP(),
                 resolveFadingRuntimeDSPFromRuntimeWorldOnly(runtimeReadHandle),
                         nullptr);

        convo::fetchAddAtomic(rebuildRequestGeneration, 1, std::memory_order_acq_rel);
        {
            // ★ BUG-051: sentinel (uintptr_t)-1 は書き込まれない（常に nullptr or 有効 ptr）。
            //   死んだ再解釈チェックを除去。
            activeToRelease = getActiveRuntimeDSP();
        }
        setActiveRuntimeDSP(nullptr);

        {
            // ★ B-1: CAS-based fading slot clear
            DSPCore* current = convo::consumeAtomic(fadingRuntimeDSPSlot, std::memory_order_acquire);
            if (current != nullptr
                && convo::compareExchangeAtomic(fadingRuntimeDSPSlot, current,
                                                 static_cast<DSPCore*>(nullptr),
                                                 std::memory_order_acq_rel,
                                                 std::memory_order_acquire))
                fadingToRelease = current;
            else
                fadingToRelease = nullptr;
        }
        crossfadeRuntime_.reset();
        // ★ D135-3 Gate 2 Rev.2 §1-1 (S2): releaseResources fading clear — S1 同型の対称 reset。
        if (runtimeOrchestrator_)
            runtimeOrchestrator_->resetRedriveBudget();
        refreshCrossfadePreparedSnapshotFromAtomics();

        if (hasPendingTask)
        {
            // ★ BUG-051: sentinel (uintptr_t)-1 は書き込まれない（常に nullptr or 有効 ptr）。
            //   ★ D169-1R: currentDSP の非 null writer は現行 source に存在しないため
            //   （D170-1 preflight 実測）、capture 変数は廃止し slot 衛生（clear）のみ維持。
            pendingTask.currentDSP = nullptr;
            hasPendingTask = false;
            publishRetryReady = false;
        }

        // Migrated to publishWorld() with pre-built RuntimePublishWorld (Sprint-2 P1-A)
        {
            // ★ Issue #328 候補1A: Lease 内で build/Enqueue を行い、Receipt 待機は
            //   Lease 解放後。terminal pass は closeAdmission 済みのため通常は Enqueue 失敗。
            auto lease = acquirePublishProducerLease();
            auto worldBuilder = convo::RuntimeBuilder(*this);
            auto worldOwner = worldBuilder.buildRuntimePublishWorld(lease,
                                                                     nullptr,
                                                                     nullptr,
                                                                     convo::TransitionPolicy::HardReset,
                                                                     0.0,
                                                                     false);
            // ★ B4: idle publish (#4) — 登録なし・oldHandle は null 固定
            //   ★ WORK113 (D167 freeze): shutdown clear 経路のため idleMirror ガード対象外。
            const auto pubResult = commitRuntimePublication(std::move(lease),
                                     std::move(worldOwner),
                                     RegistrationContext::none(),
                                     convo::isr::DSPHandle::null());
            juce::ignoreUnused(pubResult);
        }

        validateDistinctRuntimeSlots("releaseResources.afterClear",
                 getActiveRuntimeDSP(),
                 resolveFadingRuntimeDSPFromRuntimeWorldOnly(runtimeReadHandle),
                         nullptr);
    }

    diagLog("[DIAG] releaseResources: before stopRebuildThread");
    setShutdownPhase(ShutdownPhase::StopWorkers, "releaseResources");
    shutdownCoordinatorLoop();  // ★ FUTURE-9: join Coordinator Worker before drains
    stopRebuildThread();

    // ★ 段階2: publish が止まった後に残った closure 証跡を書き切る（以降の emit が実測を見る）。
    flushClosureEvidenceNonRt(true);

    // ★★★ Phase 9-A: Q1/Q7 Admission Closure ★★★
    //   ★ D101-33-C: closeAdmission() は上段（requestShutdown 直後）へ移動済み
    //     （Early Close Convergence）。本位置では Closing 状態で producer join 待ちのみ行う。
    // Producers are joined (Q2: CoordinatorLoop + RebuildThread), so no new work can be
    // generated. joinProducers(): Closing→Closed (satisfies Q1 AdmissionClosed — requires
    // state==Closing).
    //   D101-31-B B-7: Retry loop — joinProducers() returns false if outstanding() > 0.
    //   All reservation holders (Publication[Path A/B]/Recovery/Build) must release before
    //   Closed. D101-33-C により Path B（commitRuntimePublication 直接 producer）も token
    //   を保持するため、outstanding()==0 が全 publication transaction の完遂を証明する。
    while (!shutdownRuntime_.joinProducers())
    {
        // Outstanding reservations exist — drain wait (follows 5000ms drain pattern above).
        const bool drainedWithinBudget = waitForDrain(100, 1);
        if (!drainedWithinBudget)
            break;
    }
    // joinProducers() succeeded OR drain budget exhausted — transition proceeds.

    shutdownRuntime_.transitionTo(convo::isr::ShutdownPhase::ObserverDrained);
    diagLog("[DIAG] releaseResources: after stopRebuildThread");

    setShutdownPhase(ShutdownPhase::ForceEpochAdvance, "releaseResources");
    advanceRetireEpoch();
    shutdownRuntime_.transitionTo(convo::isr::ShutdownPhase::RetireClosed);
    shutdownRuntime_.transitionTo(convo::isr::ShutdownPhase::EpochSettled);

    setShutdownPhase(ShutdownPhase::DrainRetire, "releaseResources");

    // ★ work88 (X3 §6.3 / INV-X3-4 / INV-ISR-04): CloseReaderRegistration — graceful drain の前に
    //   reader 新規登録を永久に封じる。graceful drain は activeReaderCount()==0 を待つが、
    //   reader 登録を封じないと「0 に達した後に新しい reader が登録される」可能性がある。
    //   先に readerRegistrationClosed を確立すれば、graceful drain 完了時点で再登録が構造的に不可能。
    //   （登録済み slot の enter/exit は継続可能 — 既存 Reader の epoch 安全性は維持）
    m_epochDomain.closeReaderRegistration();

    // ★ Phase5: Shutdown 時、全保留Intentを Critical に昇格（優先度ベースの早期回収）
    worldAuthority_.lifetime().escalateAllRetires(convo::isr::RetirePriority::Critical);

    // ★ Practical-7: Graceful Drain Phase（最大5秒間のポーリング待機 + OverflowRing 再注入）
    {
        constexpr int kGracefulDrainMaxMs = 5000;
        constexpr int kGracefulDrainPollMs = 10;
        constexpr uint32_t kMaxReinjectPerCycle = 128;  // ★ Phase2: 1ループ当たりの再注入上限
        int waitedMs = 0;
        while (waitedMs < kGracefulDrainMaxMs)
        {
            if (m_retireRouter->pendingRetireCount() == 0
                && m_retireRouter->activeReaderCount() == 0)
                break;

            // ★ Phase2: OverflowRing 再注入（DSPQuarantine エントリを最後まで再注入機会あり）
            {
                uint32_t reinjectBudget = kMaxReinjectPerCycle;
                convo::isr::RetireOverflowEntry entry;
                while (reinjectBudget > 0 && worldAuthority_.lifetime().getOverflowRing()
                       && worldAuthority_.lifetime().getOverflowRing()->pop(entry))
                {
                    worldAuthority_.lifetime().emitRetireIntent(entry.intent);
                    --reinjectBudget;
                }
            }

            std::this_thread::sleep_for(std::chrono::milliseconds(kGracefulDrainPollMs));
            waitedMs += kGracefulDrainPollMs;
            m_retireRouter->publishEpoch();
            m_retireRouter->tryReclaim();

            // ★ work88 (X6 §6.6): coordinator の quarantineResidentCount_ aggregate 上書きは廃止
            //   （INV-X6-4 — ring と DSP を混ぜない）。drain 判定は AudioEngine::isFullyDrained が
            //   DSPQuarantineManager / overflowRing / RetireQuarantineStore を直接判定する（X6）。
        }

        // ★ Phase2 5.5: Timeout到達 → 最終Drain（1回限定）
        if (waitedMs >= kGracefulDrainMaxMs)
        {
            diagLog("[AUDIT] releaseResources: graceful drain timeout after "
                + juce::String(kGracefulDrainMaxMs)
                + "ms, pendingRetireCount="
                + juce::String(static_cast<int>(m_retireRouter->pendingRetireCount()))
                + " -- performing final drain");

            // a. ForceEpochAdvance
            m_retireRouter->publishEpoch();

            // b. OverflowRing 全件Drain（unlimited）
            if (worldAuthority_.lifetime().getOverflowRing())
            {
                convo::isr::RetireOverflowEntry entry;
                while (worldAuthority_.lifetime().getOverflowRing()->pop(entry))
                {
                    worldAuthority_.lifetime().emitRetireIntent(entry.intent);
                }
            }

            // c. 最終Reclaim
            m_retireRouter->tryReclaim();

            // d. 最終DeferredDrain
            drainDeferredRetireQueues(false);

            if (m_retireRouter->pendingRetireCount() == 0
                && m_retireRouter->activeReaderCount() == 0)
            {
                diagLog("[AUDIT] releaseResources: final drain succeeded");
            }
            else
            {
                diagLog("[AUDIT] releaseResources: final drain incomplete -- pendingRetire="
                    + juce::String(static_cast<int>(m_retireRouter->pendingRetireCount()))
                    + " activeReaders="
                    + juce::String(static_cast<int>(m_retireRouter->activeReaderCount())));
            }
        }
        else
        {
            // ★ Phase2: タイムアウト前に完了した場合も coordinator カウントを最終更新
            // ★ dash2 §1.4 (B0-6): setQuarantineResidentCount（ringResident → quarantine カウンタへの
            //   domain mixing）を撤去。overflow ring resident（retire 系）を quarantine カウンタに
            //   混ぜるのは INV-X6-4 違反。実在 quarantine DSP 数は Layer 1（AudioEngine::isFullyDrained）
            //   が DSPQuarantineManager::residentCount() を直接判定する（dash2 §1.4 設計方針）。
        }
    }

    // [P1 Phase1-B] drainPublicationLogForShutdown removed

    // ★ D169-1R (RC-D169-1-1): pointer-value retirement 廃止 — 旧 :352-359 の
    //   lifetimeForShutdown.retire(activeToRelease/fadingToRelease/pendingNew/pendingCurrent) は削除。
    //   terminal disposition は下段 handle 経路（VerifyDrained: dspHandleRuntime_.retire +
    //   tryShutdownQuiescentReclaim、V-D-b: DSPLifetimeManager::retire authority）に一本化。
    juce::ignoreUnused(activeToRelease);
    juce::ignoreUnused(fadingToRelease);

    // ★ WORK113 Queue/Gate/Drain: 最終 retire は drain より前に 1 回だけ実行する（v4.13 の順序）。
    const auto finalizeCounts = m_coordinator.finalizeRetireOnce();

    // shutdown/release シーケンスでは明示的に deferred retire queue をドレインする。
    // 通常タイマー経路は Releasing 中に early-return するため、ここで最終回収を保証する。
    drainDeferredRetireQueues(true);

    // ★ WORK113: 最終 retire は 1 回だけ実行し、計数は ~AudioEngine の checked drain で使う。
    juce::ignoreUnused(finalizeCounts);
    shutdownRuntime_.transitionTo(convo::isr::ShutdownPhase::ReclaimComplete);

    // ★ C-2: EmergencyDrain -- Optional 最終手段（デフォルトはスキップ）
    //   常に EmergencyDrain フェーズを経由（ReclaimComplete+1=EmergencyDrain のため単一遷移）
    //   [work37 Phase 8.2] コンパイル時マクロから実行時判定に変更。
    //   PolicyEngine が requestEmergencyDrain() を設定した場合のみ有効な処理を実行。
    //   Reader slot の epoch/depth 強制書き換えは一切禁止。
    shutdownRuntime_.transitionTo(convo::isr::ShutdownPhase::EmergencyDrain);
    if (m_healthMonitor.isEmergencyDrainRequested())
    {
        diagLog("[DIAG] releaseResources: EmergencyDrain phase enter (runtime)");

        [[maybe_unused]] constexpr int kEmergencyDrainMaxMs = 500;
        const auto emergencyStartMs = juce::Time::getMillisecondCounterHiRes();

        // Deferred publish クリア
        if (runtimeOrchestrator_)
            runtimeOrchestrator_->clearDeferredForShutdown();
        diagLog("[DIAG] releaseResources: EmergencyDrain -- cleared deferred publish");

        // 安全な tryReclaim（drainAll 禁止）
        {
            const auto preReclaimPending = m_retireRouter->pendingRetireCount();
            m_epochDomain.tryReclaim();
            const auto postReclaimPending = m_retireRouter->pendingRetireCount();
            diagLog("[DIAG] releaseResources: EmergencyDrain -- tryReclaim done (pending "
                + juce::String(static_cast<int>(preReclaimPending)) + " → "
                + juce::String(static_cast<int>(postReclaimPending)) + ")");
        }

        // Crossfade timeout recovery の強制実行
        if (crossfadeRuntime_.isPending())
        {
            diagLog("[DIAG] releaseResources: EmergencyDrain -- forcing crossfade recovery");
            crossfadeRuntime_.reset();
        }

        const auto emergencyElapsedMs = juce::Time::getMillisecondCounterHiRes() - emergencyStartMs;
        diagLog("[DIAG] releaseResources: EmergencyDrain phase completed in "
            + juce::String(emergencyElapsedMs, 1) + "ms");
        emitEvidenceTickNonRt(true);
    }
    else
    {
        // DiagnosticMode: evidence 出力のみ（EmergencyDrain 未要求時）
        const auto audit = collectDrainAudit();
        if (!audit.isAllZero() || audit.stuckReaderCount > 0)
        {
            diagLog("[DIAG] releaseResources: EmergencyDrain (diagnostic only) -- "
                "pendingPub=" + juce::String(static_cast<int64>(audit.pendingPublication)) +
                " pendingRetire=" + juce::String(static_cast<int64>(audit.pendingRetire)) +
                " stuckReaders=" + juce::String(static_cast<int64>(audit.stuckReaderCount)));
        }
    }

    // ★★★ PR2: Quarantine 全スロット強制解放（シャットダウン専用）
    //    ★ WORK113 R1: 直前の GracefulDrain がタイムアウトした場合、この時点で reader が
    //    残っている可能性がある。Q/E/T の強制解放は epoch 非依存なので、参照中の World / DSP を
    //    解放し得る。Owner 指示（2026-11-18）の fail-closed（所有権を保持し、解放しない）に
    //    合わせ、reader の活動が 0 のときだけ解放する。
    //    ★ 活動数だけでは足りない。予約済みで未 enter の slot は depth 0・活動数 0 だが、
    //      チェックの後に enter してくる。admission（実行中・予約済み）も idle であることを
    //      readerActivityZeroNonRt() でまとめて確認する。
    // ★ 強制解放の admission 待ちは 2 回のパスで合計する。予約が残っている場合に
    //   同じ待ちを二度しないよう、期限を共有する。
    const auto drainAdmissionDeadline = std::chrono::steady_clock::now()
        + std::chrono::milliseconds (convo::consumeAtomic (shutdownWaitTimeoutMs_,
                                                           std::memory_order_acquire));

    {
        // ★ Phase 3: EpochDomain の Reader quarantine を全解除
        m_retireRouter->unquarantineAllReaders();

        // ★ BUG-015/027 (work88): RetireQuarantineStore の全強制解放（Audio Thread 停止後 — drainAllUnsafe 契約）
        //   retire enqueue 失敗で退避されたエントリを shutdown 時に確定解放する。
        const auto quarantinedRetireResident = m_retireRouter->quarantineResidentCount();
        if (quarantinedRetireResident > 0) {
            RetireDrainExclusionScope drainExclusion (m_epochDomain);
            (void) m_epochDomain.waitForReaderAdmissionsUntil (drainAdmissionDeadline);
            if (readerActivityZeroNonRt()) {
                diagLog("[DIAG] releaseResources: retireQuarantineStore resident="
                        + juce::String(static_cast<int64>(quarantinedRetireResident))
                        + " -- performing shutdown drain");
                m_retireRouter->drainAllQuarantineStore();
            } else {
                // fail-closed: reader の活動または admission が残るため所有権を保持する。
                diagLog("[DIAG] releaseResources: retireQuarantineStore resident="
                        + juce::String(static_cast<int64>(quarantinedRetireResident))
                        + " -- readers or admissions remain (activity="
                        + juce::String(static_cast<int>(m_retireRouter->activeReaderCount()))
                        + " pendingSlots="
                        + juce::String(static_cast<int>(m_epochDomain.admissionPendingSlots()))
                        + " admissions="
                        + juce::String(static_cast<int>(m_epochDomain.readerAdmissionsActive()))
                        + " drainExclusion="
                        + juce::String(static_cast<int>(m_epochDomain.retireDrainExclusionActive() ? 1 : 0))
                        + "), skipping shutdown drain (fail-closed)");
            }
        }

        // F-2 (2026-10-25): last chance to finish quarantine-slot destruction that was
        // deferred while a pin was held. Owner: the slot (still Quarantined).
        {
            const auto retried = retryDeferredQuarantineCleanupNonRt();
            if (retried > 0)
                diagLog("[F1_C_QUARANTINE_SHUTDOWN] retried="
                        + juce::String(static_cast<int>(retried))
                        + " slot(s) destroyed after pin drain");
        }

        // ★ C-C: rollback deferred の同期的な最終回収。
        //   ここに到達する前提（releaseResources の実行順）:
        //     1. closeAdmission()（:109）で新規登録の発生源を閉鎖済み。
        //     2. shutdownCoordinatorLoop() + stopRebuildThread()（:240-241）で
        //        Coordinator / Rebuild の producer を join 済み。
        //     3. joinProducers()（:256）で publication transaction の reservation が 0。
        //     4. この時点は DrainRetire フェーズで、音声スレッドは停止済み。
        //   したがって「rollback deferred を新たに作る producer」は存在しない。
        //   pin が残っている slot は retry が触らない（C-C-5）。所有権は slot に残り、
        //   無理な解放はしない（UAF を選ばず、リークを選ぶ）。
        {
            const auto before = dspHandleRuntime_.deferredRollbackCount();
            const auto retried = dspHandleRuntime_.retryDeferredRollbackDestroy();
            const auto after = dspHandleRuntime_.deferredRollbackCount();
            if (before != 0 || retried != 0)
                diagLog("[C_C_ROLLBACK_SHUTDOWN] deferredBefore="
                        + juce::String(static_cast<int>(before))
                        + " destroyed=" + juce::String(static_cast<int>(retried))
                        + " remaining=" + juce::String(static_cast<int>(after))
                        + (after != 0
                               ? " (pins still held: slots retained, not freed)"
                               : ""));
        }

        const auto residentBefore = dspQuarantineManager_.residentCount();
        if (residentBefore > 0) {
            diagLog("[DIAG] releaseResources: quarantinedSlots="
                    + juce::String(static_cast<int>(residentBefore))
                    + " -- performing shutdown cleanup");

            for (uint32_t slot = 0; slot < convo::isr::DSPHandleRuntime::MAX_DSP_SLOTS; ++slot) {
                std::lock_guard<std::recursive_mutex> transaction(
                    convo::isr::dspQuarantineTransactionMutex());
                if (!dspQuarantineManager_.isActive(slot))
                    continue;
                const auto entry = dspQuarantineManager_.getEntry(slot);
                if (!entry.has_value() || entry->generation == 0)
                    continue;
                const std::uint64_t expectedGeneration = entry->generation;

                // ★ Issue #321: truth store を先に消さず、実 generation で runtime を終端する。
                //   失敗時（pin 残留等）は 3 系統のいずれも解放せず保持する。
                if (!dspHandleRuntime_.destroyQuarantineSlot(slot, expectedGeneration))
                {
                    if (!dspHandleRuntime_.isReclaimed({ slot, expectedGeneration }))
                    {
                        // F-2: a pin is still held at shutdown. Do NOT recycle the slot
                        // and do NOT free: keep truth/runtime/lane intact and record the
                        // residue (leaked, not UAF) instead of forcing the release.
                        diagLog("[F1_C_QUARANTINE_SHUTDOWN] slot="
                                + juce::String(static_cast<int>(slot))
                                + " pinned: slot not recycled (leaked, not UAF)");
                        continue;
                    }
                }
                // 系統③: レーン解放 + quarantineResidentCount--
                worldAuthority_.lifetime().reclaim(slot);
                // 系統②: truth store 解放（同じ generation のときだけ）
                (void)dspQuarantineManager_.reclaimSlot(slot, expectedGeneration);
            }

            // バッチ compaction（ループ内個別 compaction より効率的）
            dspQuarantineManager_.compactAuditLog();

            const auto residentAfter = dspQuarantineManager_.residentCount();
            diagLog("[DIAG] releaseResources: quarantine cleanup done "
                    + juce::String(static_cast<int>(residentBefore))
                    + " -> " + juce::String(static_cast<int>(residentAfter)));
        }
    }

    // ★ P3: VerifyDrained — 最終監査フェーズ
    shutdownRuntime_.transitionTo(convo::isr::ShutdownPhase::VerifyDrained);
    diagLog("[DIAG] releaseResources: VerifyDrained -- collecting drain audit");

    const auto activeHandle = dspHandleRuntime_.getActiveRuntimeDSPHandle();
    const auto fadingHandle = dspHandleRuntime_.getFadingRuntimeDSPHandle();
    // ★ work88 (X3 §6.3 / R4 Phase 4): shutdownReclaim bypass を廃止し、Reclaim Authority
    //   （ShutdownQuiescent モード）に一本化。retire → reclaim の順序は維持（retire は冪等 —
    //   AC-X3-16 二重 retire なし）。
    // ★ dash2 §2.2 (Phase A2 — Step 11): caller-side shutdown 判断（readerRegistrationClosed()）
    //   を撤去し、tryShutdownQuiescentReclaim（ShutdownRuntime が Proof → Permit → reclaim）に
    //   委譲（AC-2: caller-side shutdown 判断 0 件）。retire は事前実行（冪等 — 既存契約）。
    // ★ D162-2-B (C′): 最終 active/fading DSPCore の物理破壊が現行経路に存在しなかった
    //   （slot 状態遷移のみ → D162-1P: 最終 published DSP が destroy されず残留）。
    //   slot 状態遷移の前に実体を resolve し、既存の slot 遷移（冪等）を維持した上で破壊する。
    //   ★ 実装ノート（D162-2-B 実行時確定）: ここでの破壊は T2 direct destroy
    //   （destroyDSPCoreNode 直接呼び）。理由: (1) tryShutdownQuiescentReclaim の Permit が
    //   quiescence（reader registration closed + readers zero + epoch settled + no resurrection）
    //   を証明済み = epoch 安全は ShutdownRuntime authority が保証（reclaimShutdownQuiescent と
    //   同根の安全性根拠）。(2) 実測で EBR 経由（DSPLifetimeManager::retire → enqueueWithRetry）に
    //   すると destroy が shutdown teardown 境界を跨いで遅延し、~AudioEngine 後半の member teardown
    //   で mkl_free 不正ポインタ AV (0xC0000005) を誘発した（分離試験で確定）。
    //   二重破壊禁止（INV-D162-3）: resolve は Retired/Reclaimed で nullptr を返すため、
    //   既に disposition 済みの DSP は何もしない。DSPHandle slot は既に Reclaimed 済みのため
    //   以後の resolve も nullptr（map の 二重 erase/二重 destroy は構造的に不可能）。
    // ★ F1' (2026-10-25): ここでは **pin を取らない**。
    //   直後の tryShutdownQuiescentReclaim / lifetimeMgr.retire が
    //   destroyDSPCoreNode → invalidateForDestroy を同一スレッドで呼ぶため、
    //   pin を保持していると自分自身の解放が待ちタイムアウトする。
    //   shutdown 経路は quiescence（activeReaderCount==0）を証明済みで、
    //   音声スレッドも停止しているため、ポインタ値を retire に渡すだけで安全。
    //   （逆参照はしない。retire はハンドル台帳操作のみ。）
    // V-11 §10.6-2 (2026-10-26): 生ポインタの resolve は行わない。
    //   以前は slot が Reclaimed になる前に DSPCore* を確保する必要があったが、
    //   所有権は runtimeDSPHandleMap_（handle 完全一致・世代検査つき）が保持しているため、
    //   破棄の直前に handle から取り出せば足りる。下の retireDetachedCoreForShutdown を参照。
    if (!activeHandle.isNull())
    {
        dspHandleRuntime_.retire(activeHandle);
        // ★ C4834 対応: reclaim の戻り値（Proof/Permit 認可結果）を確認。
        //   releaseResources は DrainRetire フェーズで quiescence 成立済みのため true が期待。
        const bool reclaimed = tryShutdownQuiescentReclaim(activeHandle);
        if (!reclaimed)
        {
            // ★ 2026-11-08: Q2/Q5/Q6 を含む Proof が成立しなかった、または Permit が
            //   reject された。jassert は Release で消えるため、失敗回数を ShutdownRuntime に
            //   記録して shutdown trace から観測できるようにする（動作は従来どおり継続 —
            //   物理破棄は retireDetachedCoreForShutdown が handle 台帳経由で行う）。
            shutdownRuntime_.noteReclaimProofFailure();
            diagLog("[DIAG] releaseResources: quiescence proof rejected reclaim (active)");
        }
    }
    if (!fadingHandle.isNull() && fadingHandle != activeHandle)
    {
        dspHandleRuntime_.retire(fadingHandle);
        const bool reclaimed = tryShutdownQuiescentReclaim(fadingHandle);
        if (!reclaimed)
        {
            shutdownRuntime_.noteReclaimProofFailure();
            diagLog("[DIAG] releaseResources: quiescence proof rejected reclaim (fading)");
        }
    }

    // ★ Phase 5 IRFix-R: 完了時の Registry 登録に失敗した個体（再試行ラッチ）を回収する。
    //   登録失敗時も fading slot と handle は保持しているため、同一の quiescence 証明区間で
    //   handle 台帳経由に退役できる。handle が無い場合は退役しない（リークを選ぶ）。
    if (pendingDspCompletionRetire_.active)
    {
        const auto pending = pendingDspCompletionRetire_;
        pendingDspCompletionRetire_ = PendingDspCompletionRetire {};

        if (pending.handle.isNull())
        {
            pendingDspRetires_.noteRetainedAtShutdown();
            diagLog("[DIAG] releaseResources: completion retry retained (null handle)");
        }
        else if (pending.handle == activeHandle || pending.handle == fadingHandle)
        {
            // 上の active/fading 経路が所有権を持つ。
        }
        else
        {
            diagLog("[XFADE] shutdown retire (completion retry): slot="
                    + juce::String(static_cast<int>(pending.handle.slot))
                    + " generation=" + juce::String(static_cast<juce::int64>(pending.handle.generation))
                    + " runtimeUuid=" + juce::String(static_cast<juce::int64>(pending.runtimeUuid)));

            dspHandleRuntime_.retire(pending.handle);
            const bool reclaimed = tryShutdownQuiescentReclaim(pending.handle);
            if (! reclaimed)
            {
                shutdownRuntime_.noteReclaimProofFailure();
                pendingDspRetires_.noteRetainedAtShutdown();
                diagLog("[DIAG] releaseResources: quiescence proof rejected reclaim (completion retry)");
            }
            else
            {
                pendingDspRetires_.noteRetired();
            }
        }
    }

    // ★ Phase 5 Gate 3: Pending DSP Retire Registry の保留個体を shutdown で回収する。
    //   quiescence（reader 登録 closed + activeReaderCount==0）を証明済みのこの時点でのみ、
    //   handle 台帳経由で retire → reclaim する。失敗時は物理破棄しない（UAF を選ばずリークを選ぶ）。
    {
        PendingDSPRetireRegistry::Entry pendingEntries[PendingDSPRetireRegistry::kCapacity] {};
        const auto pendingCount = pendingDspRetires_.snapshot(pendingEntries,
                                                              PendingDSPRetireRegistry::kCapacity);
        for (std::size_t i = 0; i < pendingCount; ++i)
        {
            const auto pending = pendingEntries[i];
            if (pending.dsp == nullptr)
                continue;

            if (pending.handle.isNull())
            {
                // 識別子が無い個体は退役できない（破棄すると World 参照中なら UAF）。
                pendingDspRetires_.noteRetainedAtShutdown();
                diagLog("[DIAG] releaseResources: pending dsp retire retained (null handle)");
                continue;
            }

            diagLog("[XFADE] shutdown retire: slot="
                    + juce::String(static_cast<int>(pending.handle.slot))
                    + " generation=" + juce::String(static_cast<juce::int64>(pending.handle.generation))
                    + " runtimeUuid=" + juce::String(static_cast<juce::int64>(pending.runtimeUuid)));

            if (! pendingDspRetires_.removeIfMatches(pending))
                continue;

            if (pending.handle == activeHandle || pending.handle == fadingHandle)
            {
                // 上の active/fading 経路が所有権を持つ。
                continue;
            }

            dspHandleRuntime_.retire(pending.handle);
            const bool reclaimed = tryShutdownQuiescentReclaim(pending.handle);
            if (! reclaimed)
            {
                shutdownRuntime_.noteReclaimProofFailure();
                pendingDspRetires_.noteRetainedAtShutdown();
                diagLog("[DIAG] releaseResources: quiescence proof rejected reclaim (pending dsp retire)");
                continue;
            }

            pendingDspRetires_.noteRetired();
        }
    }

    // ★ Phase 5 IRFix-R: 観測専用サマリ（1 run 1 行）。判定には使わない。
    logDspCrossfadeTelemetry();

    diagLog("[DIAG] releaseResources: before ui processor release");
    diagLog("[DIAG] releaseResources: before uiConvolverProcessor.releaseResources");
    uiConvolverProcessor.releaseResources();
    diagLog("[DIAG] releaseResources: after uiConvolverProcessor.releaseResources");

    diagLog("[DIAG] releaseResources: before uiEqEditor.releaseResources");
    uiEqEditor.releaseResources();
    diagLog("[DIAG] releaseResources: after uiEqEditor.releaseResources");

    diagLog("[DIAG] releaseResources: after ui processor release");

    diagLog("[DIAG] releaseResources: skip deferred reclaim (reconfigure phase)");

    // ★ work88 (X4-B §6.4 / X4-B-7): shutdown clear を RuntimeWorldAuthority 経由に一本化
    //   （一時生成 makeRuntimePublishAuthority() は X4-B-8 で廃止）。clear は publish() と統合せず
    //   null 公開（world クリア）として別 API を authority 配下に置く（二十次レビュー §15）。
    //   戻り値の oldWorld は従来 bridge.retireRuntimePublishWorldNonRt(world, true) で retire していた。
    //   shutdown 中は shutdownReclaim（TerminalReclaimAuthority 経由）へ ownership が移転する
    //   （AudioEngine.h:4469-4478）。enqueueDeferredDeleteNonRt は bool を返し、Shutdown は
    //   WithResult 側の契約上の戻り値（growable store により実際には Success）。
    worldAuthority_.requestShutdownClearNonRt();
    auto* clearedWorld = worldAuthority_.clearPublishedRuntimeSnapshotsNonRt();
    if (clearedWorld != nullptr)
    {
        RuntimePublicationBridge clearBridge{ *this, runtimePublicationValidator_ };
        clearBridge.retirePublishedRuntimeWorldNonRt(clearedWorld, true);
    }

    // ★ DRAIN_DIAG (2026-11-13): clear→retire 経路の診断（読み取りのみ・処理は変更しない）。
    //   各値が示すもの（混同禁止）:
    //     cleared        = clearPublishedRuntimeSnapshotsNonRt が引き渡し対象 World を返したか（1/0）。
    //                      retire の成否ではない。
    //     retireResult   = 定数 "void"。retirePublishedRuntimeWorldNonRt は void を返すため、
    //                      retire 成功/失敗は本経路では判定できない（未確認として扱う）。
    //     publishedAudit = WorldLifecycleAudit の累計 publish 件数（起動からの累積）。
    //     retiredAudit   = WorldLifecycleAudit の累計 retire 件数（起動からの累積）。
    //     activeAudit    = WorldLifecycleAudit の現在 active World 件数。
    //     terminalAfterRetire = clear→retire 直後に TerminalReclaimAuthority が保持している件数。
    //                      直後の drainAllQuarantineStore() より前の値である。
    //   1 shutdown あたり 1 行。
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    diagLog("[DRAIN_DIAG] worldClear cleared=" + juce::String(clearedWorld != nullptr ? 1 : 0)
            + " retireResult=void"
            + " publishedAudit=" + juce::String(static_cast<juce::int64>(worldLifecycleAudit_.publishedCount()))
            + " retiredAudit=" + juce::String(static_cast<juce::int64>(worldLifecycleAudit_.retiredCount()))
            + " activeAudit=" + juce::String(static_cast<juce::int64>(worldLifecycleAudit_.activeWorldCount()))
            + " terminalAfterRetire=" + juce::String(m_retireRouter != nullptr
                ? static_cast<juce::int64>(m_retireRouter->terminalReclaimResidentCount()) : juce::int64{0}));
#endif

    // ★ 15-P-5: clear 後の最終強制 drain（quiescence 確立時のみ）。
    //   clearPublishedRuntimeSnapshotsNonRt が返した oldWorld は enqueueDeferredDeleteNonRt →
    //   shutdownReclaim → terminalReclaim 経由で、epoch safe なら即時破棄、epoch unsafe
    //   （stuck reader が残る場合）なら TerminalReclaimAuthority に保持される。
    //   drainAllQuarantineStore()（PR2）はこの clear より前に実行済みのため、ここで保持された
    //   World はそこでは対象外。quiescence（activeReaderCount==0）を確認してから Q + E + Terminal
    //   を強制 drain し、Terminal 残留 World のリークを防ぐ。stuck reader が残る場合は
    //   UAF 回避のため強制 drain をスキップし、epoch-gated drain（waitForDrain 内の
    //   drainTerminalReclaim）に委ねる。
    //   ★ 活動数だけでなく admission（実行中・予約済み）も idle であることを要求する。
    //   ★ 除外中は新しい再入場が始まらないため、確認した集合が解放まで増えない。
    // ★ 対象が空なら待たない。admission の予約を持った reader が止まっていると、
    //   待つ対象が無いのに予算（既定 5 秒）を使い切ることになる。
    const bool anyQuarantineResident =
        m_retireRouter->quarantineResidentCount() > 0
        || m_retireRouter->emergencyQuarantineResidentCount() > 0
        || m_retireRouter->terminalReclaimResidentCount() > 0
        || m_retireRouter->terminalDeferredResidentCount() > 0
        || m_retireRouter->terminalRetryableResidentCount() > 0;
    if (anyQuarantineResident)
    {
        RetireDrainExclusionScope drainExclusion (m_epochDomain);
        // ★ 期限は先の強制解放と共有する。残りが 0 なら待たずに再確認だけ行う。
        if (std::chrono::steady_clock::now() < drainAdmissionDeadline)
            (void) m_epochDomain.waitForReaderAdmissionsUntil (drainAdmissionDeadline);
        if (readerActivityZeroNonRt())
        {
            m_retireRouter->drainAllQuarantineStore();
        }
        else
        {
            // ★ #227: 非静止で保持したことを必ず残す（ここでは Q/E が空でも
            //   world clear 後の Terminal に World が残り得る）。
            diagLog("[DIAG] releaseResources: final quarantine drain skipped (fail-closed) -- activity="
                    + juce::String(static_cast<int>(m_retireRouter->activeReaderCount()))
                    + " admissions="
                    + juce::String(static_cast<int>(m_epochDomain.readerAdmissionsActive()))
                    + " pendingSlots="
                    + juce::String(static_cast<int>(m_epochDomain.admissionPendingSlots()))
                    + " terminalResident="
                    + juce::String(static_cast<int64>(m_retireRouter->terminalReclaimResidentCount())));
        }
    }

    // ★ D162-2-B: 最終 active/fading DSPCore の破壊は published world clear の後に行う。
    //   world (dspProjection/topology) が DSPCore* を保持したまま先に破壊すると、
    //   world 開放経路から解放済み DSPCore が観測される（実測: exit 時 0xC0000005）。
    //   ★ D162-2-G2 (V-D-b staged re-enable): 破壊を direct destroy（destroyRolledBackDSP）
    //   から authority（DSPLifetimeManager::retire = map erase + registry Retired +
    //   requestReclaim + EBR enqueue）に統一する。B-era の AV は D0 で allocator mismatch
    //   （D162-2-F で修正済み）による churn 顕在化と確定しており、direct destroy 選択の
    //   根拠は消失。retire 経由により stale map entry（V-D-a の latent 二重破壊経路・
    //   D162-2-G0 N-1）も構造的に排除される。resolve は Retired/Reclaimed で nullptr を
    //   返すため、既に disposition 済みの DSP は何もしない（INV-D162-3・二重 retire 不可）。
    //   EBR destroy は dtor body 内 D5/D8 drain で digest される（INV-D162-8 適合）。
    {
        // V-11 §10.6-2 (2026-10-26): handle ベースの所有権移転。
        //   slot の状態は上の tryShutdownQuiescentReclaim の結果で分かれる。
        //     - permit が通った場合: 既に Reclaimed（free list に返却済み）。
        //     - reject された場合: Retired のまま。この後の
        //       destroyDSPCoreNode → invalidateForDestroy が DestroyPending 経由で Reclaimed にし、
        //       free list へ返す（ここで reclaim() を呼ぶと二重 push になる）。
        //   どちらの場合も retire()/reclaim() をここでは呼ばない。
        DSPLifetimeManager lifetimeMgrForFinalDSP(*this);
        if (!activeHandle.isNull())
        {
            const bool moved = lifetimeMgrForFinalDSP.retireDetachedCoreForShutdown(activeHandle);
            jassert(moved);
            juce::ignoreUnused(moved);
        }
        if (!fadingHandle.isNull() && fadingHandle != activeHandle)
        {
            const bool moved = lifetimeMgrForFinalDSP.retireDetachedCoreForShutdown(fadingHandle);
            jassert(moved);
            juce::ignoreUnused(moved);
        }
    }

    // ★ D162-2-I1 修復（R0 Candidate A′）: shutdown 時 deferred slot の無条件 terminal
    //   disposition。S3（clearDeferredForShutdown）の既存呼出経路は EmergencyDrain
    //   （isEmergencyDrainRequested 条件付き）/ Timer midrun（C2/C3/C4 trigger 条件）/
    //    C1 fallback のいずれも条件付き trigger のため、短時間 shutdown では slot 残留
    //    DSP が無処分になる（Profile B-1 実測: residual=1・149MB）。
    //    本位置は (i) RebuildThread join 後（単一 writer 契約成立）・(ii) world clear 後
    //   （world topology 参照解消済み）であり、slot 保持 DSP を authority（EBR）経由で
    //    処分する。slot 空の場合は no-op（EmergencyDrain で先に clear された場合も冪等）。
    //    EBR entry は下記 waitForDrain と ~AudioEngine D5/D8 drain で消化（INV-D162-8 準拠）。
    if (runtimeOrchestrator_)
        runtimeOrchestrator_->clearDeferredForShutdown();
    // ★ D135-3 Gate 2 Rev.2 §1-1 (S3): unconditional shutdown final clear — episode 会計の
    //   shutdown 終端。本位置のみが RebuildThread join 後に shutdown で必ず通る唯一の clear
    //   境界（EmergencyDrain / C1 fallback / mid-run drain は条件付き・共有 primitive のため
    //   本体経由 reset は禁止 — Gate 3 rev2 BLOCKER 修正。呼出は本点に固定）。
    if (runtimeOrchestrator_)
        runtimeOrchestrator_->resetRedriveBudget();

    // ★ work88 (SHUTDOWN-7 五次レビュー): SHUTDOWN-ORDER 契約の防御的検証。
    //   順序不変条件: requestShutdown(:75) → shutdownCoordinatorLoop(:189, join) →
    //   stopRebuildThread(:190, join で Builder 完全終了) → drain wait(:430)。
    //   drain wait 時点で Builder（rebuildThreadIsRunning）は必ず false のはず。
    //   jassert で契約破れ（順序変更・追加経路）を即時検出する。
    jassert(!convo::consumeAtomic(rebuildThreadIsRunning, std::memory_order_acquire));

    const bool drainedWithinBudget = waitForDrain(2000, 2);
    const bool timedOut = !drainedWithinBudget;

    // ★ 15-P-4-5-FIX: Drain residual RetireIntents (slot-state System 1) after graceful drain.
    //   OverflowRing may still hold entries that drainOverflowRing() couldn't process because
    //   dequeuePendingRetireIntents() is ONLY called in RT commit path (now stopped).
    //   This is idempotent and safe — reclaim() is a no-op on already-Reclaimed slots.
    drainPendingRetireIntentsForShutdown();

    if (timedOut) {
        // ★ A-3: VerifyDrained で Reader 異常を検出 → markTimedOut に ReaderActive を伝達
        auto audit = collectDrainAudit();
        auto reason = convo::isr::ShutdownBlockingReason::Unknown;
        if (audit.stuckReaderCount > 0)
            reason = convo::isr::ShutdownBlockingReason::ReaderActive;
        else if (convo::consumeAtomic(rebuildThreadIsRunning, std::memory_order_acquire))
            reason = convo::isr::ShutdownBlockingReason::ActiveBuilder;   // ★ SHUTDOWN-7: Builder が Build Session 進行中
        shutdownRuntime_.markTimedOut(reason);

        // ★ DRAIN_DIAG (2026-11-13): タイムアウト時点の isFullyDrained() 9 条件を 1 回だけ記録する。
        //   - 値は isFullyDrained()（AudioEngine.Threading.cpp:243-303）が評価する式と同一にする。
        //     audit.routerPendingRetire は fallbackQueueDepth_ を含む合算のため c3 には使わない（近似禁止）。
        //   - c1/c4/c5/c6 は collectDrainAudit() の既存結果を再利用（式が同一）。
        //     c1=deferredPublish / c4=pendingRetire / c5=overflowRingResident / c6=quarantineResident。
        //   - c2/c3/c7/c8/c9 は同じアクセサを直接読む（読み取りのみ）。
        //   - drain / reclaim / epoch 前進 / retire は追加しない。処理順序・同期・ロック範囲も変更しない。
        //   - ポーリングごとではなく、タイムアウトした shutdown 1 回につき 1 行。
        //   - domain=EngineISR はコード上の前提（AudioEngine.h:5456 / AudioEngine.CtorDtor.cpp:62）。
        //     実行時にドメインを推定する処理は行わない。
        const std::uint64_t c3RetireDepth = (m_retireRouter != nullptr)
            ? static_cast<std::uint64_t>(m_retireRouter->pendingRetireCount()) : 0u;
        const std::uint64_t c7RetireQuarantine = (m_retireRouter != nullptr)
            ? static_cast<std::uint64_t>(m_retireRouter->quarantineResidentCount()) : 0u;
        const std::uint64_t c8TerminalReclaim = (m_retireRouter != nullptr)
            ? static_cast<std::uint64_t>(m_retireRouter->terminalReclaimResidentCount()) : 0u;
        const std::size_t c2PendingReclaim = pendingReclaimHandleCount();

        // ★ AC_DIAG (2026-11-13, Owner 承認 A/C): c9 の 14 条件と、退役キュー先頭の epoch 安全条件。
        //   A2: isFullyDrained() は変更せず、同じ式を診断側（collectDrainBreakdown）に複写している。
        //   head は peekHead が sequence を前後で確認できたときだけ present になる。
        const auto c9 = runtimePublicationBridge_.collectDrainBreakdown();
        // ★ CI-SHUTDOWN-006 (2026-11-14): 診断のために isFullyDrained() の callsite を増やさない。
        //   policy は runtimePublicationBridge_.isFullyDrained() を AudioEngine.Threading.cpp の
        //   単一 drain authority に限定している（ReleaseResources から呼ぶと second authority）。
        //   総合判定は、上で取得済みの collectDrainBreakdown() から述語と同じ 13 条件で求める。
        //   retireBacklog は C9-A (2026-11-13) で述語から外れているため含めない（診断表示のみ）。
        const bool c9BridgeDrained =
            !c9.swapPending
            && c9.intentQueue == 0
            && c9.observeDeferredRing == 0
            && c9.quarantineFallback == 0
            && c9.recoveryIntentQueue == 0
            && c9.publicationBacklog == 0
            && c9.publicationIntentResidency == 0
            && c9.pendingIntent == 0
            && c9.reclaimInFlight == 0
            && c9.quarantineIntentResidency == 0
            && c9.quarantineRingResidency == 0
            && !c9.recoveryAdmissionPending
            && c9.liveRecoveryObligation == 0;
        const auto head = m_epochDomain.inspectRetireHead();
        auto u64OrNa = [](bool ok, juce::uint64 v)
        {
            return ok ? juce::String(static_cast<juce::int64>(v)) : juce::String("na");
        };

        juce::String failed;
        auto addFailed = [&failed](const char* name)
        {
            if (failed.isNotEmpty()) failed += ",";
            failed += name;
        };
        if (audit.deferredPublish != 0) addFailed("c1");
        if (c2PendingReclaim != 0) addFailed("c2");
        if (c3RetireDepth != 0) addFailed("c3");
        if (audit.pendingRetire != 0) addFailed("c4");
        if (audit.overflowRingResident != 0) addFailed("c5");
        if (audit.quarantineResident != 0) addFailed("c6");
        if (c7RetireQuarantine != 0) addFailed("c7");
        if (c8TerminalReclaim != 0) addFailed("c8");
        if (!c9BridgeDrained) addFailed("c9");
        if (failed.isEmpty()) failed = "none";

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        diagLog("[DRAIN_DIAG] timedOut=1 domain=EngineISR failed=" + failed
                + " c1_deferredPublish=" + juce::String(static_cast<juce::int64>(audit.deferredPublish))
                + " c2_pendingReclaim=" + juce::String(static_cast<juce::int64>(c2PendingReclaim))
                + " c3_retireDepth=" + juce::String(static_cast<juce::int64>(c3RetireDepth))
                + " c4_lifetimeIntent=" + juce::String(static_cast<juce::int64>(audit.pendingRetire))
                + " c5_overflowRing=" + juce::String(static_cast<juce::int64>(audit.overflowRingResident))
                + " c6_dspQuarantine=" + juce::String(static_cast<juce::int64>(audit.quarantineResident))
                + " c7_retireQuarantine=" + juce::String(static_cast<juce::int64>(c7RetireQuarantine))
                + " c8_terminalReclaim=" + juce::String(static_cast<juce::int64>(c8TerminalReclaim))
                + " c9_bridgeDrained=" + juce::String(c9BridgeDrained ? 1 : 0)
                + " readers=" + juce::String(static_cast<juce::int64>(audit.activeReaderCount))
                + " reclaimAttempts=" + juce::String(static_cast<juce::int64>(audit.reclaimAttemptCount))
                + " reclaimSuccess=" + juce::String(static_cast<juce::int64>(audit.reclaimSuccessCount))
                + " fallbackDepth=" + juce::String(static_cast<juce::int64>(
                      convo::consumeAtomic(fallbackQueueDepth_, std::memory_order_acquire)))
                + " published=" + juce::String(static_cast<juce::int64>(audit.publishedCount))
                + " retired=" + juce::String(static_cast<juce::int64>(audit.retiredCount))
                + " activeWorld=" + juce::String(static_cast<juce::int64>(audit.activeWorldCount))
                + " c9_swap=" + juce::String(c9.swapPending ? 1 : 0)
                + " c9_iq=" + juce::String(static_cast<juce::int64>(c9.intentQueue))
                + " c9_oring=" + juce::String(static_cast<juce::int64>(c9.observeDeferredRing))
                + " c9_qfb=" + juce::String(static_cast<juce::int64>(c9.quarantineFallback))
                + " c9_rq=" + juce::String(static_cast<juce::int64>(c9.recoveryIntentQueue))
                + " c9_rbl=" + juce::String(static_cast<juce::int64>(c9.retireBacklog))
                + " c9_pbl=" + juce::String(static_cast<juce::int64>(c9.publicationBacklog))
                + " c9_pir=" + juce::String(static_cast<juce::int64>(c9.publicationIntentResidency))
                + " c9_pi=" + juce::String(static_cast<juce::int64>(c9.pendingIntent))
                + " c9_rif=" + juce::String(static_cast<juce::int64>(c9.reclaimInFlight))
                + " c9_qir=" + juce::String(static_cast<juce::int64>(c9.quarantineIntentResidency))
                + " c9_qrr=" + juce::String(static_cast<juce::int64>(c9.quarantineRingResidency))
                + " c9_rap=" + juce::String(c9.recoveryAdmissionPending ? 1 : 0)
                + " c9_lo=" + juce::String(static_cast<juce::int64>(c9.liveRecoveryObligation))
                + " head=" + juce::String(head.valid ? "present" : "unavailable")
                + " headSlot=" + (head.valid ? juce::String(static_cast<juce::int64>(head.headSlotIndex)) : juce::String("na"))
                + " headSeq=" + (head.valid ? juce::String(static_cast<juce::int64>(head.headSequence)) : juce::String("na"))
                + " headRetireEpoch=" + u64OrNa(head.valid, head.headEpoch)
                + " headType=" + (head.valid ? juce::String(static_cast<int>(head.type)) : juce::String("na"))
                + " headDomain=" + (head.valid ? juce::String(static_cast<int>(head.domainId)) : juce::String("na"))
                + " headScanned=" + (head.valid ? juce::String(head.scanned ? 1 : 0) : juce::String("na"))
                + " headScanAgeMs=" + ((head.valid && head.scanned)
                      ? juce::String(static_cast<juce::int64>(head.firstScanAgeMs)) : juce::String("na"))
                + " headOwner=" + ((head.valid && head.metaAvailable)
                      ? juce::String(static_cast<juce::int64>(head.ownerId)) : juce::String("na"))
                + " headBytes=" + ((head.valid && head.metaAvailable)
                      ? juce::String(static_cast<juce::int64>(head.measuredBytes)) : juce::String("na"))
                + " headMeta=" + ((head.valid && head.metaAvailable) ? juce::String(1) : juce::String(0))
                + " minReaderEpoch=" + juce::String(static_cast<juce::int64>(head.minReaderEpoch))
                + " currentEpoch=" + juce::String(static_cast<juce::int64>(head.currentEpoch))
                + " retireEpochLtMinReader=" + (head.valid
                      ? juce::String(head.epochOlderThanMinReader ? 1 : 0) : juce::String("na")));
#endif
    }

    // ★ 改善③: World Consistency 診断は VerifyDrained では常に実行（タイムアウト有無に依存しない）
    {
        const auto audit = collectDrainAudit();
        const auto cs = audit.verifyWorldConsistency();
        if (cs != convo::isr::RuntimeDrainAudit::ConsistencyState::Consistent) {
            diagLog("[AUDIT] VerifyDrained: world consistency="
                + juce::String(static_cast<int>(cs))
                + " published=" + juce::String(static_cast<juce::int64>(audit.publishedCount))
                + " retired=" + juce::String(static_cast<juce::int64>(audit.retiredCount))
                + " active=" + juce::String(static_cast<juce::int64>(audit.activeWorldCount)));
            // ★ B-2: HealthState を診断情報として出力
            diagLog("[AUDIT] VerifyDrained: healthState="
                + juce::String(static_cast<int>(audit.healthState))
                + " activeReaders=" + juce::String(static_cast<juce::int64>(audit.activeReaderCount))
                + " stuckReaders=" + juce::String(static_cast<juce::int64>(audit.stuckReaderCount)));
            emitEvidenceTickNonRt(true);
        }
    }

    if (!drainedWithinBudget || !isFullyDrained())
    {
        if (timedOut)
            diagLog("[DIAG] releaseResources: drain timeout reached, performing safe tryReclaim (drainAll skipped)");

        // [P1 Phase1-B] drainPublicationLogForShutdown removed
        drainDeferredRetireQueues(true);
        m_epochDomain.tryReclaim();  // ★ P1-2: drainAll 禁止 → 安全な tryReclaim
    }

    m_coordinator.finalizeShutdown(timedOut);  // ★ P1-2: 二段構えの正常系

    // ★ 15-P-CROSS-IMPLEMENTATION-1: GAP-CROSS-1 fix — terminal drain of residual OwnerChannel owners.
    //   finalizeShutdown 直後: producer/consumer は既に停止済み (shutdownCoordinatorLoop join,
    //   stopRebuildThread join)。quiescence は確認済み (advanceRetireEpoch, drainAllQuarantineStore).
    //   drainAllNonRt は consume->publish(nullptr,release) single-transfer — owner==nullptr で
    //   empty slot を検出するため re-drain は no-op。
    //   ★ Phase I-T1-D101-1F: OwnerChannel residual = pre-publication transport residue.
    //   publishAndSwap LP を通過していないため W ∉ PublishedDomain — DeletionEntryType::Generic
    //   （destruction only・no World retirement observation）として既存 DeferredDeletionQueue →
    //   reclaim → deleter chain へ移譲する。
    //   enqueueRetire は Success/QueuePressure/QueueFull/Shutdown を返し得る（ISRAuthorityClass.h:28-34）。
    //   Shutdown は dead code ではなく、shutdown 時の所有権保持・後続ドレインで扱われる。
    //   callback は既存 authority chain へ ownership を確実に移転する。
    const auto drainedResidual = worldAuthority_.ownerChannel().drainAllNonRt(
        [this](const RuntimeState* raw) noexcept {
            // const RuntimeState* -> void*: existing World deleter
            // (retirePublishedRuntimeWorldNonRt, AudioEngine.h:3525) が
            // static_cast<RuntimePublishWorld*>(p) で const_cast を行う。
            enqueueDeferredDeleteNonRtWithResult(
                // NOLINTNEXTLINE(LINT-AE-013): const_cast required for deferred deleter chain
                // (Phase I-T1-D101-1F) — RuntimeState* → void* ownership transfer
                const_cast<RuntimeState*>(raw),
                [](void* p) noexcept {
                    auto* ptr = static_cast<RuntimePublishWorld*>(p);
                    ptr->unseal();
                    ptr->~RuntimePublishWorld();
                    convo::aligned_free(ptr);
                },
                DeletionEntryType::Generic);
        });
    if (drainedResidual > 0)
        diagLog("[AUDIT] drainAllNonRt residual: reclaimed "
            + juce::String(static_cast<juce::int64>(drainedResidual))
            + " residual OwnerChannel owners -> terminal retire chain");

    // ★ A-2.7: ReleaseResources の DrainAudit 統合
    const auto currentShutdownPhase = shutdownRuntime_.getPhase();
    const bool traceSafe = (currentShutdownPhase >= convo::isr::ShutdownPhase::EpochSettled);
    const auto audit = collectDrainAudit();
    if (!drainedWithinBudget || !audit.isAllZero()) {
        diagLog("[ISR][Shutdown] Drain incomplete: "
                "pendingPub=" + juce::String(static_cast<int64>(audit.pendingPublication)) +
                " pendingRetire=" + juce::String(static_cast<int64>(audit.pendingRetire)) +
                " crossfade=" + juce::String(static_cast<int64>(audit.activeCrossfadeCount)) +
                " routerPendingRetire=" + juce::String(static_cast<int64>(audit.routerPendingRetire)) +
                " maxDeferredAgeMs=" + juce::String(static_cast<int64>(audit.maxDeferredAgeMs)) +
                " deferred=" + juce::String(static_cast<int64>(audit.deferredPublish)) +
                " quarantine=" + juce::String(static_cast<int64>(audit.quarantineResident)) +
                " oldestAgeMs=" + juce::String(static_cast<int64>(audit.oldestPendingAgeMs)) +
                " (observation only)");
        if (traceSafe) {
            const auto evidenceRoot = std::filesystem::current_path() / "evidence";
            worldAuthority_.lifetime().emitRetireTrace(evidenceRoot / "retire_trace_shutdown_last.json");
        }
    }
    if (audit.quarantineResident > 0) {
        diagLog("[ISR][Shutdown] Drain complete but quarantine residents remain: "
                + juce::String(static_cast<int64>(audit.quarantineResident)));
    }
    // ★ C-C: rollback deferred の最終残存。pin を保持したまま shutdown した場合に
    //   ここへ来る。所有権は slot に残っており、UAF ではなくリークとして観測する。
    if (audit.deferredRollbackResident > 0) {
        diagLog("[C_C_ROLLBACK_SHUTDOWN] deferred rollback remains="
                + juce::String(static_cast<int64>(audit.deferredRollbackResident))
                + " (slots retained with pins; not freed — leak, not UAF)");
    }

    runtimePublicationBridge_.markShutdownComplete();

    const auto pendingRetireCount = [&]() noexcept -> uint32_t
    {
        return m_retireRouter->pendingRetireCount();
    }();

    const auto activeCrossfadeCount = crossfadeRuntime_.isPending() ? 1u : 0u;
    shutdownRuntime_.setBoundedTeardownCounters(
        convo::consumeAtomic(rtLocalState_.audioCallbackActiveCount, std::memory_order_acquire),
        activeCrossfadeCount,
        pendingRetireCount,
        activeEpochObserverCount());

    debugRuntime_.recordHBEdge(300u,
                               400u,
                               static_cast<std::uint64_t>(pendingRetireCount),
                               static_cast<std::uint64_t>(activeCrossfadeCount),
                               static_cast<int>(std::memory_order_acq_rel));

    shutdownRuntime_.transitionTo(convo::isr::ShutdownPhase::ShutdownComplete);
    shutdownRuntime_.emitShutdownTrace();

    emitEvidenceTickNonRt(true);

    convo::publishAtomic(lifecycleState, EngineLifecycleState::Unprepared, std::memory_order_release);
    diagLog("[DIAG] releaseResources: ABOUT_TO_EXIT_SCOPE");

    // P0-A0: LifecycleIsolationRuntime integration - leave release phase
    lifecycleRuntime_.leaveRelease(lifecycleToken);
}

// ★ D167-3: reconfigure pass — device switch / SR・BS 変更 / device 再列挙で JUCE が
//   呼ぶ releaseResources から terminal pipeline を完全に分離する（D166 §10 Option 1）。
//
//   実行しない（terminal pass 専用 — D167-4 の既存 pipeline をここで踏まない）:
//     closeAdmission / transitionTo(terminal 系) / requestShutdown / joinProducers /
//     shutdown drain / shutdown trace emission / markShutdownComplete / DSP retire /
//     world clear / rebuild thread 停止 / reader registration close / MMCSS shutdown /
//     lifecycleState → Unprepared。
//
//   実行する（reconfigure に本来必要な device-dependent resource release）:
//     audio session 停止に伴う transient 状態の解放。admission は Open 維持、
//     公開 world / active DSP は device switch を跨いで生存し、rebuild thread は
//     停止しない（prepareToPlay が正常系として re-prepare する）。
//
//   前提（呼び出し契約）: Message Thread / RT audio thread 停止済み（JUCE
//   audioDeviceStopped 後）/ lifecycleState == Prepared（caller が確認）。
//   lifecycleState は変更しない — isEnginePrepared() を true のまま維持することで
//   AudioEngineProcessor の duplicate-release guard 意味論と JUCE 契約を保全する。
void AudioEngine::releaseResourcesForReconfigure() noexcept
{
    diagLog("[DIAG] releaseResources: reconfigure pass enter (terminal pipeline skipped)");

    // learner: 現行 release が停止する挙動を維持（post-prepare 状態を terminal 系と揃える・
    //   prepareToPlay に restart logic はないため停止のまま）。device 依存ではないが、
    //   audio session 単位の解析コンポーネントのため session 停止時に解放する。
    if (noiseShaperLearner)
    {
        juce::Logger::writeToLog("[AudioEngine] releaseResources(reconfigure): stopping learner");
        noiseShaperLearner->stopLearning();
    }
    resetLearningControlState();

    // RT transient 指標のリセット（次回 prepareToPlay が再初期化するものと整合）。
    //   currentSampleRate / crossfadeRuntime / pendingTask 等は触らない — 触ると
    //   device switch を跨ぐ publication 継続（D166 §10 リスク登録項目）を破壊する。
    convo::publishAtomic(inputLevelLinear, 0.0f, std::memory_order_release);
    convo::publishAtomic(outputLevelLinear, 0.0f, std::memory_order_release);

    diagLog("[DIAG] releaseResources: reconfigure pass complete (admission stays Open, state="
            + juce::String(static_cast<int>(shutdownRuntime_.admissionState())) + ")");
}

// ★ 15-P-4-5-FIX: EmergencyDrain-safe drain of RetireIntent (slot-state) system.
//   Drains OverflowRing → emitRetireIntent → MPSC queue → processIntent → reclaim().
//   This is the *slot-state* drain (System 1), separate from DeferredDeletionQueue (System 2/pointer-lifetime).
//   Idempotent: reclaim() is a state-transition no-op on already-Reclaimed slots; recomputeIntentPending()
//   handles zero-count correctly. Must be called with no active RT audio thread (post-stopRebuildThread).
void AudioEngine::drainPendingRetireIntentsForShutdown() noexcept
{
    try {
        auto& lifetime = worldAuthority_.lifetime();

        // Step 1: Drain OverflowRing (SPSC lock-free) — pop all entries, emitRetireIntent each
        {
            auto* overflowRing = lifetime.getOverflowRing();
            if (overflowRing != nullptr)
            {
                convo::isr::RetireOverflowEntry entry;
                while (overflowRing->pop(entry))
                {
                    lifetime.emitRetireIntent(entry.intent);
                }
                // Safety: clear in case partial pop occurred
                overflowRing->clear();
            }
        }

        // Step 2: Drain LifetimeState MPSC queue + fallback queue (mutex-protected)
        //   dequeueOne() pops from lock-free slots_[256] MPSC queue
        //   dequeueFallback() pops mutex-protected fallbackQueue_
        {
            convo::isr::RetireIntent intent;
            constexpr int kMaxIntentDrain = 65536;  // safety bound — should never hit in practice
            int drained = 0;

            while (drained < kMaxIntentDrain)
            {
                // Try MPSC queue first (lock-free, noexcept)
                if (lifetime.dequeueOne(intent))
                {
                    lifetime.reclaim(intent.dspSlot);
                    ++drained;
                    continue;
                }
                // Try fallback queue (mutex-protected, noexcept)
                if (lifetime.dequeueFallback(intent))
                {
                    lifetime.reclaim(intent.dspSlot);
                    ++drained;
                    continue;
                }
                // Both queues empty — done
                break;
            }
        }

        // Step 3: If any intents were re-injected into OverflowRing (e.g. by reclaim → enqueueRetire),
        //   drain again (bounded 3 iterations — overflow ring should not refill during shutdown
        //   since no RT thread is pushing).
        for (int iter = 0; iter < 3; ++iter)
        {
            auto* overflowRing2 = lifetime.getOverflowRing();
            if (overflowRing2 == nullptr) break;

            convo::isr::RetireOverflowEntry entry2;
            bool refilled = false;
            while (overflowRing2->pop(entry2))
            {
                lifetime.emitRetireIntent(entry2.intent);
                refilled = true;
            }
            if (refilled)
            {
                overflowRing2->clear();
                // Drain the re-injected intents
                convo::isr::RetireIntent intent2;
                while (lifetime.dequeueOne(intent2) || lifetime.dequeueFallback(intent2))
                {
                    lifetime.reclaim(intent2.dspSlot);
                }
            }
            else
            {
                break;  // No refill — fully drained
            }
        }
    }
    catch (...) {
        // noexcept context — swallow any unexpected exception
        // (reclaim/dequeueOne/dequeueFallback are effectively noexcept: atomics + mutex only)
    }
}
