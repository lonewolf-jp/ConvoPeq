#include <JuceHeader.h>
#include "AudioEngine.h"
#include "core/RuntimeReaderContext.h"
#include "RuntimeBuilder.h"
#include "RuntimePublicationOrchestrator.h"
#include "DSPLifetimeManager.h"  // ★ D162-2-I2: destroyRolledBackDSP (CallerDestroy 履行)

namespace {
void diagLog(const juce::String& message)
{
    DBG(message);
    juce::Logger::writeToLog(message);
}
}

void AudioEngine::prepareToPlay (int samplesPerBlockExpected, double sampleRate)
{
    ASSERT_NON_RT_THREAD();
    // P0-A0: LifecycleIsolationRuntime integration
    // ★ C-13 3.1: 引数は (sampleRate, blockSize) の順。旧コードは逆順で渡しており、
    //   duplicate-prepare collapse の SR/BS 一致判定が常に外れていた。
    auto lifecycleToken = lifecycleRuntime_.enterPrepare(static_cast<int>(sampleRate), samplesPerBlockExpected);

    // ★ D169-2-4 (RC-D169-2-1/3/5): duplicate-prepare collapse = no-op。
    //   enterPrepare() が expectedPhase == Prepared の token を返すのは collapse 経路のみ
    //   （phase==Prepared && 同一 SR/BS — ISRLifecycle.cpp:27-36・通常経路は常に Preparing）。
    //   collapse は「prepare transaction の開始」ではなく「duplicate request の既存
    //   Prepared state への吸収」のため、prepare body を一切実行せず早期 return する
    //   （RC-D169-2-5: generation reset / pendingTask reset / publish / buffer realloc /
    //   placeholder / submitRebuildIntent 等の全 side effect 不実行）。
    //   本 return は leavePrepare() 呼出より前にあるため collapsed token は
    //   leavePrepare に到達しない（RC-D169-2-3・leavePrepare の phase==Preparing 前提は無変更）。
    //   D169-2-1: 本分岐が無いと同一 SR/BS の device restart（JUCE 冪等 re-prepare）で
    //   leavePrepare の前提違反 → std::abort() に至る。
    if (lifecycleToken.collapsed)
    {
        diagLog("[DIAG] prepareToPlay: duplicate-prepare collapsed (same SR/BS, already Prepared)");
        return;
    }

    diagLog("[DIAG] prepareToPlay: enter spb=" + juce::String(samplesPerBlockExpected) + " sr=" + juce::String(sampleRate, 2));
    diagLog("[DIAG] prepareToPlay: lifecycleToken acquired");

    // ★ [work70 v9.11] Unified MMCSS Layer: prepareToPlay は Message Thread のため
    //    MMCSS 登録は行わない（Audio callback 初回で tryApplyMmcssForSelfManagedThread が実行）。
    //    WASAPI: JUCE managed (JuceManaged) → nothing to do here.
    //    ASIO/DS: Self-managed → callback で thread_local 登録。

    const auto rollbackPrepareFailure = [this]() noexcept
    {
        if (latencyBufOldL) { convo::aligned_free(latencyBufOldL); latencyBufOldL = nullptr; }
        if (latencyBufOldR) { convo::aligned_free(latencyBufOldR); latencyBufOldR = nullptr; }
        if (latencyBufNewL) { convo::aligned_free(latencyBufNewL); latencyBufNewL = nullptr; }
        if (latencyBufNewR) { convo::aligned_free(latencyBufNewR); latencyBufNewR = nullptr; }
        latencyBufSize = 0;
        latencyWritePos = 0;
        // ★ SR-03 (SR03-C1): latencyDelay 書込を唯一の publish 関口へ収束
        //   （rollback では latencyBufSize=0 が先行 → cap=0 → (0,0) 固定。旧直接 publishAtomic 廃止）。
        publishLatencyDelayAtomics(0, 0);
        convo::publishAtomic(latencyResetPending, false, std::memory_order_release);
        crossfadeRuntime_.reset();
        refreshCrossfadePreparedSnapshotFromAtomics();
        convo::publishAtomic(lifecycleState, EngineLifecycleState::Unprepared, std::memory_order_release);
    };

    // ★ C-4: prepareToPlay 開始時に HealthState をリセット
    //   （releaseResources 直後には呼ばない — Shutdown 診断情報を観測する前に消えるのを防ぐため）
    m_healthMonitor.reset();

    auto previousState = convo::consumeAtomic(lifecycleState, std::memory_order_acquire);
    for (;;)
    {
        if (previousState == EngineLifecycleState::Releasing
            || previousState == EngineLifecycleState::Destroyed
            || previousState == EngineLifecycleState::Preparing)
        {
            diagLog("[DIAG] prepareToPlay: blocked by lifecycle state=" + juce::String(static_cast<int>(previousState)));
            // ★ C-13 3.3 A: リソース未変更の早期 return。LifecyclePhase を開始前へ戻し、
            //   EngineLifecycleState と一致させる（Preparing 残留で次回 prepare が abort しない）。
            (void) lifecycleRuntime_.abortPrepare(lifecycleToken, true);
            return;
        }

        if (convo::compareExchangeAtomic(lifecycleState,
                         previousState,
                         EngineLifecycleState::Preparing,
                         std::memory_order_acq_rel,
                         std::memory_order_acquire))
            break;
    }

    if (previousState == EngineLifecycleState::Prepared)
        diagLog("[DIAG] prepareToPlay: re-prepare requested without release; proceeding with safe reinitialization");

    diagLog("[DIAG] prepareToPlay: lifecycle state set to Preparing");
    setShutdownPhase(ShutdownPhase::Running, "prepareToPlay");
    diagLog("[DIAG] prepareToPlay: shutdownPhase set to Running");

    // releaseResources() で停止済みの場合に備えて、必要なら rebuild thread を再起動する。
    if (!rebuildThread.joinable())
    {
        {
            std::lock_guard<std::mutex> lock(rebuildMutex);
            convo::publishAtomic(rebuildThreadShouldExit, false, std::memory_order_release);
            // ★ R8 (P1): the C1 synchronous-clear predicate is rebuildThreadStopped. It is
            //   published after join() in stopRebuildThread(), so a restart MUST clear it
            //   here; otherwise requestDeferredClear() would take the inline branch while
            //   this new RebuildThread is running (exactly the race R8 removes).
            convo::publishAtomic(rebuildThreadStopped, false, std::memory_order_release);
            hasPendingTask = false;
            publishRetryReady = false;
            pendingTask = RebuildTask{};
        }
        rebuildThread = std::thread(&AudioEngine::rebuildThreadLoop, this);
        diagLog("[DIAG] prepareToPlay: rebuild thread started");
    }

    // ★ Release-only crash fix #2: rebuildRequestGeneration をリセットして、新規 rebuild の
    //   publish が世代不一致で拒否されるのを防ぐ。
    //   closeAudioDevice() 経由の releaseResources() が rebuildRequestGeneration を
    //   インクリメントするため、prepareToPlay 後に submit される最初の rebuild intent が
    //   古い世代番号を持ち、admission の staleness check で常に RejectedStaleGeneration と
    //   なってしまう問題を修正する。
    convo::publishAtomic(rebuildRequestGeneration, 0, std::memory_order_release);
    diagLog("[DIAG] prepareToPlay: rebuild request generation reset to 0");

    // ★ P1-6: 出版停滞監視のタイムスタンプを再初期化
    if (runtimeOrchestrator_) {
        runtimeOrchestrator_->resetProgressObservation();
    }

    // --- AudioEngine::prepareToPlay ---
    // ※本関数は「AudioThread停止中のみ呼ぶ」ことがJUCE AudioSource仕様上の前提です。
    //   これを破るとバッファfree競合・data raceの危険があります。

    // パラメータ検証 (Parameter Validation)
    double safeSampleRate = sampleRate;
    if (safeSampleRate <= 0.0 || safeSampleRate > SAFE_MAX_SAMPLE_RATE || !std::isfinite(safeSampleRate)) {
        jassertfalse;
        safeSampleRate = 48000.0;
    }
    if (samplesPerBlockExpected <= 0) {
        jassertfalse;
        samplesPerBlockExpected = 512;
    }
    const int bufferSize = samplesPerBlockExpected;

    // サンプルレート・ブロックサイズ変更検知
    const bool rateChanged = (std::abs(convo::consumeAtomic(currentSampleRate, std::memory_order_acquire) - safeSampleRate) > 1e-6);
    const bool blockSizeChanged = (convo::consumeAtomic(maxSamplesPerBlock, std::memory_order_acquire) != bufferSize);

    convo::publishAtomic(maxSamplesPerBlock, bufferSize, std::memory_order_release);
    convo::publishAtomic(currentSampleRate, safeSampleRate, std::memory_order_release);
    {
        const int irFadeSamples = juce::jmax(0, convo::consumeAtomic(m_irFadeSamples, std::memory_order_acquire));
        const double irFadeSec = (irFadeSamples > 0)
            ? (static_cast<double>(irFadeSamples) / safeSampleRate)
            : 0.001;
        convo::publishAtomic(m_irFadeTimeSec, irFadeSec, std::memory_order_release);
    }
    crossfadeRuntime_.reset();
    crossfadeRuntime_.getGain().reset(safeSampleRate, 0.03);
    crossfadeRuntime_.getGain().setCurrentAndTargetValue(1.0);
    // ★ Phase 5 A-1 (2026-11-28 Owner 承認): Reader は「最初の World 読み取り → build → commit」に限定する。
    //   World 由来ポインタ（currentForPublish / fadingForPublish）をこのスコープの外へ持ち出さない。
    //   後続の判定は、同じ World から得た値のコピー（hadCurrentRuntime）だけを使う。
    bool hadCurrentRuntime = false;
    // ★ WORK113 (D167 freeze): idle mirror の basis は World 由来 pointer の解決より前に取る。
    //   pointer 解決 → basis 取得の順だと、その間に commit が成立した場合「古い pointer +
    //   新しい basis」の world が作られ、executor の basis ガードを通過してしまう。
    //   basis を先に取れば、その間の commit は basis 不一致として棄却される（安全側）。
    const auto idleBasisSequence = getLastCommittedPublicationSequence();
    {
        const convo::RuntimeReaderContext messageCtx{ messageThreadRcuReader, convo::ObserveChannel::Message,
                                                      mtPrepareTagId_ };
        const auto runtimeReadHandle = makeRuntimeReadHandle(messageCtx);
        {
            auto* currentForPublish = resolveActiveRuntimeDSPFromRuntimeWorldOnly(runtimeReadHandle);
            auto* fadingForPublish = resolveFadingRuntimeDSPFromRuntimeWorldOnly(runtimeReadHandle);
            hadCurrentRuntime = (currentForPublish != nullptr);
            const bool hasAnyRuntime = (currentForPublish != nullptr) || (fadingForPublish != nullptr);
            if (hasAnyRuntime)
            {
                const auto policy = getTransitionPolicyFromRuntimeWorld(runtimeReadHandle, convo::TransitionPolicy::SmoothOnly);
                const auto fadeTimeSec = getOverlapFadeTimeFromRuntimeWorld(runtimeReadHandle, 0.0);
                const bool transitionActive = hasFadingRuntimeInWorld(runtimeReadHandle);

                // Migrated to publishWorld() with pre-built RuntimePublishWorld (Sprint-2 P1-A)
                // ★ Issue #328 候補1A: Lease 取得 → build → Lease 内 Enqueue → Lease 解放後 Wait。
                auto lease = acquirePublishProducerLease();
                auto worldBuilder = convo::RuntimeBuilder(*this);
                auto worldOwner = worldBuilder.buildRuntimePublishWorld(lease,
                                                                         currentForPublish,
                                                                         fadingForPublish,
                                                                         policy,
                                                                         fadeTimeSec,
                                                                         transitionActive);
                if (worldOwner)
                {
                    // ★ WORK113 (D167 freeze): pointer 解決前の basis を明示的に焼き込む。
                    worldOwner->publication.previousSequenceId = idleBasisSequence;
                    // ★ B4: idle publish (#2) — oldHandle は null 固定（old DSP retire 意図なし）
                    const auto pubResult1 = commitRuntimePublication(std::move(lease),
                                             std::move(worldOwner),
                                             RegistrationContext::needsRegistration(currentForPublish),
                                             convo::isr::DSPHandle::null(),
                                             0,
                                             /*idleMirror=*/true);
                    juce::ignoreUnused(pubResult1);
                }
                else
                {
                    lease.release();
                }
            }
        }
    }   // ← ここで Reader 解放。以降は World 由来ポインタを使わない。

    selectAdaptiveCoeffBankForCurrentSettings();

    dspCrossfadeFloatBuffer.setSize(2, std::max(SAFE_MAX_BLOCK_SIZE, bufferSize), false, false, true);
    dspCrossfadeDoubleBuffer.setSize(2, std::max(SAFE_MAX_BLOCK_SIZE, bufferSize), false, false, true);

    analyzerFifo.prepare(2, FIFO_SIZE);
    convo::publishAtomic(inputLevelLinear, 0.0f, std::memory_order_release);
    convo::publishAtomic(outputLevelLinear, 0.0f, std::memory_order_release);

    // ★ WORK113 Phase 2-2: Prepare-time write = bootstrap initialization のみ
    //   （World がまだ存在しない状態での mirror 初期化）。World 存在下の committed 同期は
    //   onRuntimePublishedNonRt()（AudioEngine.Commit.cpp）が担う。本 2 行は残置（置換ではない）。
    convo::publishAtomic(eqBypassActive, convo::consumeAtomic(eqBypassRequested, std::memory_order_acquire), std::memory_order_release);
    convo::publishAtomic(convBypassActive, convo::consumeAtomic(convBypassRequested, std::memory_order_acquire), std::memory_order_release);

    // --- レイテンシ整合バッファの再確保 ---
    // ※本関数はAudioThread停止中のみ呼ぶこと！
    // 最大遅延（2秒上限・kMaxLatencySamples制限）
    // +blockSizeはwrap安全余裕（リングバッファwrap時の読み出し安全域）
    const int maxDelay = std::min(kMaxLatencySamples, static_cast<int>(safeSampleRate * 2.0));
    const int requiredLatencyBufSize = maxDelay + bufferSize + 2;
    const bool needsLatencyReallocation = (latencyBufSize != requiredLatencyBufSize)
        || (latencyBufOldL == nullptr)
        || (latencyBufOldR == nullptr)
        || (latencyBufNewL == nullptr)
        || (latencyBufNewR == nullptr);

    if (needsLatencyReallocation)
    {
        if (latencyBufOldL) { convo::aligned_free(latencyBufOldL); latencyBufOldL = nullptr; }
        if (latencyBufOldR) { convo::aligned_free(latencyBufOldR); latencyBufOldR = nullptr; }
        if (latencyBufNewL) { convo::aligned_free(latencyBufNewL); latencyBufNewL = nullptr; }
        if (latencyBufNewR) { convo::aligned_free(latencyBufNewR); latencyBufNewR = nullptr; }

        latencyBufSize = requiredLatencyBufSize;
        latencyBufOldL = convo::makeAlignedArray<double>(static_cast<size_t>(latencyBufSize)).release();
        latencyBufOldR = convo::makeAlignedArray<double>(static_cast<size_t>(latencyBufSize)).release();
        latencyBufNewL = convo::makeAlignedArray<double>(static_cast<size_t>(latencyBufSize)).release();
        latencyBufNewR = convo::makeAlignedArray<double>(static_cast<size_t>(latencyBufSize)).release();

        // malloc失敗時は安全フェイル
        if (!latencyBufOldL || !latencyBufOldR || !latencyBufNewL || !latencyBufNewR) {
            rollbackPrepareFailure();
            // ★ C-13 3.3 B: buffer を解放済み。EngineLifecycleState は Unprepared。
            //   LifecyclePhase も資源状態に整合させる（Prepared へは戻さない）。
            (void) lifecycleRuntime_.abortPrepare(lifecycleToken, false);
            return;
        }
    }

    std::memset(latencyBufOldL, 0, sizeof(double) * latencyBufSize);
    std::memset(latencyBufOldR, 0, sizeof(double) * latencyBufSize);
    std::memset(latencyBufNewL, 0, sizeof(double) * latencyBufSize);
    std::memset(latencyBufNewR, 0, sizeof(double) * latencyBufSize);

    latencyWritePos = 0;
    publishLatencyDelayAtomics(0, 0);
    convo::publishAtomic(latencyResetPending, false, std::memory_order_release);
    refreshCrossfadePreparedSnapshotFromAtomics();

    resetLatencyDelayRtState();

    // Runtime publication admission は lifecycle=Prepared を前提にしているため、
    // 初期 placeholder publish / startup rebuild intent の前に Prepared を公開する。
    // JUCE 契約上 prepareToPlay 実行中は Audio Thread callback が走らないため、
    // ここでの状態公開は安全。
    diagLog("[DIAG] prepareToPlay: latency buffers ready");
    // work60: 期待callback間隔を事前計算
    rtLocalState_.expectedCallbackIntervalUs =
        (sampleRate > 0.0 && samplesPerBlockExpected > 0)
        ? static_cast<uint64_t>(static_cast<double>(samplesPerBlockExpected) / sampleRate * 1e6)
        : 0;
    // ★ work61: Audio Thread ThreadID をキャッシュ（以降はAPI呼び出し不要）
    rtLocalState_.cachedThreadId = ::GetCurrentThreadId();
    convo::publishAtomic(lifecycleState, EngineLifecycleState::Prepared, std::memory_order_release);
    diagLog("[DIAG] prepareToPlay: lifecycleState set to Prepared");

    // 初回IRロード前でも currentDSP を常に有効にし、DSP->DSP クロスフェードへ統一する。
    const bool hasPublishedCurrent = hadCurrentRuntime;   // ★ Phase 5 A-1: Reader 内で取得した値のコピー
    diagLog("[DIAG] prepareToPlay: hasPublishedCurrent=" + juce::String(static_cast<int>(hasPublishedCurrent)));
    if (!hasPublishedCurrent && !hasActiveRuntimeDSP())
    {
        diagLog("[DIAG] prepareToPlay: creating placeholderDSP");
        convo::aligned_unique_ptr<DSPCore> placeholderDSP;
        try
        {
            placeholderDSP = convo::aligned_make_unique<DSPCore>();
            diagLog("[DIAG] prepareToPlay: placeholderDSP created");
            placeholderDSP->convolverRt().setVisualizationEnabled(false);
            diagLog("[DIAG] prepareToPlay: calling placeholderDSP->prepare");
            placeholderDSP->prepare(safeSampleRate,
                                    bufferSize,
                                    convo::consumeAtomic(ditherBitDepth, std::memory_order_acquire),
                                    convo::consumeAtomic(manualOversamplingFactor, std::memory_order_acquire),
                                    convo::consumeAtomic(oversamplingType, std::memory_order_acquire),
                                    convo::consumeAtomic(noiseShaperType, std::memory_order_acquire),
                                    this);
            placeholderDSP->convolverRt().setBypass(true);

            int predictedLatency = juce::nextPowerOfTwo(std::max(bufferSize, 64));
            predictedLatency = juce::jlimit(0, latencyBufSize - 1, predictedLatency);
            placeholderDSP->setFixedLatencySamples(predictedLatency);
        }
        catch (...)
        {
            rollbackPrepareFailure();
            // ★ C-13 3.3 B: rollback 後は資源が無い。LifecyclePhase を資源状態へ整合させる。
            (void) lifecycleRuntime_.abortPrepare(lifecycleToken, false);
            return;
        }

        // ★ D162-2-I2 (ownership repair / A 案): 所有権を unique_ptr から放棄した後も
        //   caller が末代 owner として terminal destruction を履行できるよう
        //   release 値を明示保持する（identity を getActiveRuntimeDSP() 再取得に依存させない）。
        //   activeRuntimeDSPSlot は非所有 topology mirror（h:2245）であり所有権を運ばない。
        DSPCore* placeholderRaw = placeholderDSP.release();
        setActiveRuntimeDSP(placeholderRaw);
        convo::publishAtomic(lastCommittedConvolverHasIr_, false, std::memory_order_release);
        convo::publishAtomic(lastCommittedConvolverStructuralHash_, 0, std::memory_order_release);

        // Migrated to publishWorld() with pre-built RuntimePublishWorld (Sprint-2 P1-A)
        {
            // ★ Issue #328 候補1A: Lease 取得 → build → Lease 内 Enqueue。
            //   Enqueue 失敗時の DSP 最終処分 (destroyRolledBackDSP) は Lease 解放後。
            auto lease = acquirePublishProducerLease();
            auto worldBuilder = convo::RuntimeBuilder(*this);
            auto worldOwner = worldBuilder.buildRuntimePublishWorld(lease,
                                                                     placeholderRaw,
                                                                     nullptr,
                                                                     convo::TransitionPolicy::HardReset,
                                                                     0.0,
                                                                     false);
            if (worldOwner)
            {
                // ★ B4: idle publish (#3) — oldHandle は null 固定
                //   ★ WORK113 (D167 freeze): 本 publish は新規 placeholder の所有権を運ぶため
                //   idleMirror ガードの対象外（commit 拒否時は CallerDestroy の履行が別途必要）。
                //   対象は既存 current の再掲のみ（#2/#6）。
                const auto pubResult2 = commitRuntimePublication(std::move(lease),
                                         std::move(worldOwner),
                                         RegistrationContext::needsRegistration(placeholderRaw),
                                         convo::isr::DSPHandle::null());
                // ★ D162-2-I2: CallerDestroy 契約（h:3632-3641「rollback 完了、呼び出し元が
                //   物理解放すべき（destroyRolledBackDSP 経由）」）の履行。tryAdmit 失敗
                //   （admission Closed = INV-LIFE-9）では registration に到達せず未登録のまま
                //   帰るため、本 caller が唯一の owner — 破壊しないと ~108MB が
                //   terminal disposition なしで process-exit 回収になる（Profile D 実測 6/6）。
                //   registration 済みで帰る失敗点（OwnerChannel / queue full）は ScopeExit の
                //   rollback 完了後に CallerDestroy となるため同一履行で正しい（Orchestrator
                //   :291-292 前例と同型）。Transferred（成功）では破壊しない。
                //   ※ reconfigure 後も admission Closed のまま publication が復活しない
                //     （Active=0・bypass 継続）問題は I2 の scope 外（D162-2-I1-D-R0 §5/§7-C/D）。
                if (!PublishStageResultTraits::isCommitted(pubResult2.stage)
                    && pubResult2.ownership == OwnershipDisposition::CallerDestroy)
                {
                    DSPLifetimeManager lifetimeMgr(*this);
                    lifetimeMgr.destroyRolledBackDSP(placeholderRaw);
                    setActiveRuntimeDSP(nullptr);
                }
            }
            else
            {
                lease.release();
                DSPLifetimeManager lifetimeMgr(*this);
                lifetimeMgr.destroyRolledBackDSP(placeholderRaw);
                setActiveRuntimeDSP(nullptr);
            }
        }
    }

    // --- DSP再ビルド判定・同期 ---
    // ★ WORK105/F1: UI convolver は processing geometry で prepare する。
    //   従来の host geometry では LoaderThread が host rate で IR を build し、
    //   DSP world（processing rate）へ transfer されて rate mismatch を起こし、
    //   無警告ガベージの原因になっていた（WORK104 実行時確定）。
    //   PDC/表示は公開 world 由来の base-rate 換算のため影響なし（Latency.cpp）。
    reprepareUiConvolverForProcessingGeometry(safeSampleRate, bufferSize);
    if (rateChanged)
        uiConvolverProcessor.invalidatePendingLoads();
    const bool hasCurrentRuntime = hadCurrentRuntime;   // ★ Phase 5 A-1: Reader 内で取得した値のコピー
    if (rateChanged || blockSizeChanged || !hasCurrentRuntime) {
        if (juce::MessageManager::getInstance()->isThisTheMessageThread()) {
            submitRebuildIntent(convo::RebuildKind::Structural,
                                RebuildTelemetryReason::RequestRebuildKindEntry,
                                RebuildTelemetryClass::Structural,
                                RebuildTelemetryPolicy::Replaceable);
        } else {
            submitRebuildIntent(convo::RebuildKind::Structural,
                                RebuildTelemetryReason::PrepareToPlayNonMt,
                                RebuildTelemetryClass::Structural,
                                RebuildTelemetryPolicy::Replaceable);
        }
    }
    diagLog("[DIAG] prepareToPlay: exit currentSR=" + juce::String(convo::consumeAtomic(currentSampleRate, std::memory_order_acquire), 2) + " maxSPB=" + juce::String(convo::consumeAtomic(maxSamplesPerBlock, std::memory_order_acquire)));

    // P0-A0: LifecycleIsolationRuntime integration - leave prepare phase
    lifecycleRuntime_.leavePrepare(lifecycleToken);
}
