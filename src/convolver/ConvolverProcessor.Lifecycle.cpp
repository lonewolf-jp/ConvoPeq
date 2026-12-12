#include <JuceHeader.h>
#include "ConvolverProcessor.h"
#include "audioengine/AudioEngine.h"
#include "CacheManager.h"
#include "ProgressiveUpgradeThread.h"
#include "convolver/ConvolverProcessor.Internal.h"
#include "core/ThreadAffinityManager.h"
#include "AlignedAllocation.h"
#include "DiagnosticsConfig.h" // ★ D162-1R-B: diagFootprintLog（DIAG 構成のみ有効）
#include <mkl.h>

#include "audioengine/AtomicAccess.h"
#include "audioengine/DiagObjectRegistry.h"   // ★ WORK113 変更1: 識別レジストリ（DIAG 専用）

// ★ work70: StereoConvolver::liveCount 静的定義
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
std::atomic<uint32_t> ConvolverProcessor::StereoConvolver::liveCount { 0 };
#endif

#if defined(CONVOPEQ_ENABLE_CONVOLVER_SPLIT_LIFECYCLE)

const ConvolverProcessor::IRState* ConvolverProcessor::acquireIRState() const noexcept
{
    return convo::consumeAtomic(currentIRState, std::memory_order_acquire); // acquire: updateIRState/releaseResources の exchangeAtomic acq_rel と HB
}

void ConvolverProcessor::releaseIRState(const IRState* /*state*/) const noexcept
{
    // IRState lifetime is managed by deferred retirement.
}

void ConvolverProcessor::updateIRState(const juce::AudioBuffer<double>& newIR, double newSR, float additionalAttenuationDb, float irFreqPeakGainDb, int irBlockSize)
{
    auto uniqueIR = std::make_unique<juce::AudioBuffer<double>>(newIR);

    auto newState = convo::aligned_make_unique<IRState>();
    newState->irOwner = std::move(uniqueIR);
    newState->ir = newState->irOwner.get();
    newState->sampleRate = newSR;
    newState->blockSize = irBlockSize;
    newState->additionalAttenuationDb = additionalAttenuationDb;
    newState->irFreqPeakGainDb = irFreqPeakGainDb;
    if (auto* provider = getRcuProvider(); provider != nullptr)
        newState->generation = provider->snapshotRcuEpoch();
    else
        newState->generation = 1;
    std::atomic_thread_fence(std::memory_order_release); // release: 直後の currentIRState 交換公開前に newState 初期化を順序化

    auto* oldState = convo::exchangeAtomic(currentIRState, newState.release(), std::memory_order_acq_rel); // acq_rel: acquire で旧ポインタ観測と HB; release で acquireIRState/load 側と HB
    if (oldState != nullptr)
    {
        auto deleter = [](void* p)
        {
            auto* state = static_cast<IRState*>(p);
            state->~IRState();
            mkl_free(state);
        };

        if (auto* provider = getRcuProvider(); provider != nullptr)
            provider->enqueueDeferredDeleteNonRt(oldState, deleter);
        else
            deleter(oldState);
    }
}

void ConvolverProcessor::StereoConvolver::retireStereoConvolver(StereoConvolver* sc, AudioEngine* provider) noexcept
{
    if (!sc || convo::exchangeAtomic(sc->retired, true, std::memory_order_acq_rel)) // acq_rel: 二重 retire 防止の可視化を双方向で保証
        return;

    if (provider != nullptr)
    {
        provider->enqueueDeferredDeleteNonRt(sc, destroyStereoConvolver);
        return;
    }

    destroyStereoConvolver(sc);
}

void ConvolverProcessor::retireStereoConvolver(StereoConvolver* conv, uint64_t /*retireEpoch*/)
{
    StereoConvolver::retireStereoConvolver(conv, getRcuProvider());
}

// ────────────────────────────────────────────────────────────────
// Constructor
// ────────────────────────────────────────────────────────────────
ConvolverProcessor::ConvolverProcessor()
    : mixSmoother(1.0)
{
    // ★ C-09 追加残存課題: UI 通知 callback の owner lease を確立する。
    //   callback は owner を WeakReference で参照せず、この state の mutex 越しに
    //   だけ owner を触る。デストラクタ先頭の detachOwner() が実行中 callback の
    //   完了を待つため、owner 破棄との競合が成立しない。
    if (latencyUiState_ != nullptr)
        latencyUiState_->attachOwner(this);

    // ★ C-09 (2026-12-04): 汎用 callback 用の owner lease。callback は owner ではなく
    //   この shared state を保持し、withOwner() の中だけで owner を触る。
    if (ownerLease_ != nullptr)
        ownerLease_->attach(this);

    irConverter = convo::aligned_make_unique<IRConverter>();

    cacheManager = convo::aligned_make_unique<CacheManager>();
    cacheManager->setSafeDeleteChecker([this](uint64_t key, int fftSize)
    {
        return this->isCacheEntrySafeToDelete(key, fftSize);
    });

    updateLatencyCache();
    debugCheckAtomicLockFree();

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // ★ WORK113 変更1: 生成を識別レジストリへ登録（Convolver は registry が採番）。
    diagInstanceId_ = convo::diag::registry().nextConvolverId();
    convo::diag::registry().convolverCreated(diagInstanceId_);
#endif
}

// ────────────────────────────────────────────────────────────────
// Destructor
// ────────────────────────────────────────────────────────────────
ConvolverProcessor::~ConvolverProcessor()
{
    // ★ C-09 (2026-12-04): callback と破棄の排他を確立する。
    //   ownerLease_->detach() は
    //     (1) 以後の withOwner() をすべて no-op にし、
    //     (2) 実行中の withOwner() が完了するまで待つ。
    //   したがって、これ以降 callback が *this のメンバへ触れることはなく、
    //   JUCE WeakReference の get()/clear() を別スレッドで並行させる問題も無い。
    //   まだ detach していない callback がメンバを触り終えるまで待ってから
    //   スレッド停止・リソース解放へ進む。
    if (ownerLease_ != nullptr)
        ownerLease_->detach();

    // ★ C-09 追加残存課題: UI 通知 callback の owner lease も先に外す。
    //   detachOwner() は mutex を取るため、実行中の callback（consumeIfAttached 内）が
    //   完了するまで待つ。以後の callback は owner に触れない。
    if (latencyUiState_ != nullptr)
        latencyUiState_->detachOwner();

    // ★ 2026-11-08: 旧 loaderGeneration_ の加算は削除した（読み出しが無く、owner-validity を
    //   何も保証していなかった）。loader の停止は stopUpgradeThread() / forceCleanup()
    //   （stopThread + 破棄）が担い、stale completion は convolverStateGeneration の
    //   commit 直前ガードが破棄する。callAsync は ownerLease_ の detach 後は no-op になる。

    stopUpgradeThread();
    stopTimer();
    forceCleanup();
    // スレッドを停止
    activeLoader.reset();

    // Destructor runs after AudioEngine destructor body.
    // Do not enqueue to global deferred queue here because final reclaim may have already happened.
    auto* oldConv = exchangeActiveEngine(nullptr, std::memory_order_acq_rel); // acq_rel: acquire で旧 active engine 取得; release で null 公開
    // NOTE:
    // Destructor phase must not depend on rcuProvider/AudioEngine lifetime.
    // Force local retirement path to avoid touching potentially destroyed owner state.
    StereoConvolver::retireStereoConvolver(oldConv, nullptr);

    auto* oldIrState = convo::exchangeAtomic(currentIRState, nullptr, std::memory_order_acq_rel); // acq_rel: acquire で旧 IRState 取得; release で null 公開
    if (oldIrState != nullptr)
    {
        oldIrState->~IRState();
        mkl_free(oldIrState);
    }

    // Clean up latency snapshot pointer
    // ★ P0-7 (C-09): dtor は deferred queue に積まない（final reclaim 後であり、
    //   enqueue 先の寿命を保証できない）。ここは全 Reader が停止済みの前提で即時破棄する。
    // ★ P0-7 残存課題: enqueue 失敗でレーンに残った snapshot も同じ前提の下で
    //   Engine に依存せず解放する（終端処理）。
    auto* oldSnap = convo::exchangeAtomic(cachedLatency, nullptr, std::memory_order_acq_rel); // acq_rel: acquire で旧 snapshot 取得; release で null 公開
    delete oldSnap;
    latencyRetireLane_.releaseAll([](LatencySnapshot* p) noexcept { delete p; });

    if (fftHandle.get() != nullptr) {
        fftHandle.reset();
    }

    // Note: final deferred reclaim is owned by AudioEngine shutdown sequence.

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // ★ WORK113 変更1: 物理破棄を識別レジストリへ通知（NonRT・dtor）。
    convo::diag::registry().convolverDestroyed(diagInstanceId_);
#endif
}

// ────────────────────────────────────────────────────────────────
// Timer Callback
// ────────────────────────────────────────────────────────────────
void ConvolverProcessor::timerCallback()
{
    // ★ C-6: RCU reader guard — engine ポインタの有効性を保護
    struct GlobalGuard {
        const ConvolverProcessor& cp;
        GlobalGuard(const ConvolverProcessor& cp_) : cp(cp_) { cp.enterGlobalReader(3); }
        ~GlobalGuard() { cp.exitGlobalReader(3); }
    } guard(*this);

    const int currentClampCount = convo::consumeAtomic(latencyClampCounter(), std::memory_order_acquire); // acquire: Runtime 側 fetchAddAtomic acq_rel と HB
    if (currentClampCount != lastReportedClampCount_)
    {
        juce::Logger::writeToLog("ConvolverProcessor: Latency clamp triggered (total: "
                                 + juce::String(currentClampCount) + " times)");
        lastReportedClampCount_ = currentClampCount;
    }

    // ★ M-04 (G-3): oversized containment reporter（SR-03 clamp reporting と同一パターン。
    //   timerCallback = NonRT。RT 側ログ禁止の原則を維持）
    const int currentOversizedCount = convo::consumeAtomic(oversizedBlockCounter(), std::memory_order_acquire); // acquire: Runtime 側 fetchAddAtomic acq_rel と HB
    if (currentOversizedCount != lastReportedOversizedCount_)
    {
        juce::Logger::writeToLog("ConvolverProcessor: M-04 oversized block containment triggered (total: "
                                 + juce::String(currentOversizedCount) + " blocks)");
        lastReportedOversizedCount_ = currentOversizedCount;
    }

    // ★ M-02 (C-1): wet scrub telemetry reporter（SR-03/M-04 reporting と同一パターン。
    //   timerCallback = NonRT。検出のみ・recovery 動作なし（D-1=(a)・doc/work98 §3）。
    //   本 reporter の production 駆動配線は別 work（§2-(d) 記録・startTimer 追加禁止）。
    const int currentNonFiniteCount = convo::consumeAtomic(nonFiniteBlockCounter(), std::memory_order_acquire); // acquire: Runtime 側 fetchAddAtomic acq_rel と HB
    if (currentNonFiniteCount != lastReportedNonFiniteCount_)
    {
        juce::Logger::writeToLog("ConvolverProcessor: M-02 non-finite wet scrub fired (total: "
                                 + juce::String(currentNonFiniteCount) + " blocks)");
        lastReportedNonFiniteCount_ = currentNonFiniteCount;
    }

    // ── リングバッファオーバーフロー診断 (NUC ringOverflowCount の確認) ──
    {
        auto* conv = loadActiveEngine(std::memory_order_acquire); // acquire: exchangeActiveEngine acq_rel/release と HB
        if (conv != nullptr)
        {
            for (int ch = 0; ch < 2; ++ch)
            {
                if (conv->nucConvolvers[ch] != nullptr)
                {
                    const int ov = conv->nucConvolvers[ch]->getRingOverflowCount();
                    if (ov > 0)
                    {
                        juce::Logger::writeToLog("ConvolverProcessor: NUC ring overflow detected (ch="
                                                 + juce::String(ch) + ", count=" + juce::String(ov) + ")");
                        conv->nucConvolvers[ch]->resetRingOverflowCount();
                    }
                }
            }
        }
    }

    // ★ リングバッファオーバーフローによるリビルド要求を処理 (Audio Thread からは呼ばれない)
    if (convo::consumeAtomic(rebuildPendingAfterLoad, std::memory_order_acquire)) // acquire: LoadPipeline 側 publishAtomic/exchangeAtomic と HB
    {
        if (!convo::consumeAtomic(isLoading, std::memory_order_acquire) &&      // acquire: load/rebuild 側 publishAtomic release と HB
            !convo::consumeAtomic(isRebuilding, std::memory_order_acquire))      // acquire: load/rebuild 側 publishAtomic release と HB
        {
            juce::File irFile;
            {
                const juce::ScopedLock sl(irFileLock);
                irFile = currentIrFile;
            }
            if (irFile.existsAsFile())
            {
                convo::publishAtomic(rebuildPendingAfterLoad, false, std::memory_order_release); // release: timer/loader 側 acquire と HB
                loadImpulseResponse(irFile, false);
            }
        }
    }

    auto* provider = getRcuProvider();
    if (provider)
        provider->tryReclaimResources();

    cleanup();
}

// ────────────────────────────────────────────────────────────────
// prepareToPlay
// ────────────────────────────────────────────────────────────────
void ConvolverProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    struct GlobalGuard {
        const ConvolverProcessor& cp;
        GlobalGuard(const ConvolverProcessor& cp_) : cp(cp_) { cp.enterGlobalReader(2); }
        ~GlobalGuard() { cp.exitGlobalReader(2); }
    } guard(*this);

    convo::publishAtomic(isPrepared, false, std::memory_order_release); // release: Runtime 側 isPrepared acquire と HB

    if (fftHandle.get() != nullptr) {
        fftHandle.reset();
        fftHandleSize = 0;
    }

    const bool rateChanged = (std::abs(convo::consumeAtomic(currentSampleRate, std::memory_order_acquire) - sampleRate) > 1e-6); // acquire: 先行 publishAtomic release と HB
    const bool blockChanged = (convo::consumeAtomic(currentBufferSize, std::memory_order_acquire) != samplesPerBlock);           // acquire: 先行 publishAtomic release と HB

    convo::publishAtomic(currentBufferSize, samplesPerBlock, std::memory_order_release); // release: loader/runtime 側 acquire と HB
    convo::publishAtomic(currentSampleRate, sampleRate, std::memory_order_release);      // release: loader/runtime 側 acquire と HB

    juce::dsp::ProcessSpec spec;
    spec.sampleRate = sampleRate;
    spec.maximumBlockSize = static_cast<juce::uint32>(MAX_BLOCK_SIZE);
    spec.numChannels = 2;

    currentSpec = spec;

    auto* conv = loadActiveEngine(std::memory_order_acquire); // acquire: exchangeActiveEngine acq_rel/release と HB
    if (conv) {
        const int internalBlockSize = juce::nextPowerOfTwo(samplesPerBlock);

        // ★ WORK105: M-1 再利用の形状契約。旧 engine の IR 時間軸（storedSampleRate /
        //   storedKnownBlockSize）が新しい処理形状と一致しない場合、旧 IR 配列の
        //   無リサンプル再利用は無警告ガベージを生むため行わない（旧 engine を維持し、
        //   呼び出し元 rebuildThreadLoop の rebuildAllIRsSynchronous による完成を待つ）。
        //   RT 側への検証持込みはなし（本関数は NonRT のみ）。
        const bool storedGeometryMatches =
            (std::abs(conv->storedSampleRate - sampleRate) <= 1.0e-9)
            && (conv->storedKnownBlockSize == internalBlockSize);
        if ((rateChanged || blockChanged) && conv->irDataLength > 0 && !storedGeometryMatches)
        {
            juce::Logger::writeToLog("ConvolverProcessor::prepareToPlay: skipping M-1 reuse (stored "
                + juce::String(conv->storedSampleRate, 1) + "Hz/" + juce::String(conv->storedKnownBlockSize)
                + " vs new " + juce::String(sampleRate, 1) + "Hz/" + juce::String(internalBlockSize)
                + "); awaiting rebuildAllIRsSynchronous completion.");
        }
        else if ((rateChanged || blockChanged) && conv->irDataLength > 0)
        {
            // ★ [M-1] 責務: この分岐は IR サンプル配列をリサンプリングせず再利用するため、
            // 生成された engine は未完成状態（IR 時間軸が processingRate 変化に対応していない）。
            // 呼び出し元（rebuildThreadLoop）はこの直後に必ず rebuildAllIRsSynchronous() を呼び、
            // ソース IR（IRState）から正しいリサンプリングを行って engine を完成させること。
            // この engine を単独で commit / publish してはならない。
            StereoConvolver* newConv = nullptr;
            try
            {
                auto newConvHolder = convo::aligned_make_unique<StereoConvolver>();
                newConv = newConvHolder.get();
                const BuildSnapshot buildSnapshot = captureBuildSnapshot();

                auto irL = convo::makeAlignedArray<double>(static_cast<size_t>(conv->irDataLength));
                auto irR = convo::makeAlignedArray<double>(static_cast<size_t>(conv->irDataLength));
                std::memcpy(irL.get(), conv->irData[0], static_cast<size_t>(conv->irDataLength) * sizeof(double));
                std::memcpy(irR.get(), conv->irData[1], static_cast<size_t>(conv->irDataLength) * sizeof(double));

                convo::FilterSpec tailSpec;
                tailSpec.sampleRate = sampleRate;
                {
                    tailSpec.hcMode = static_cast<convo::HCMode>(buildSnapshot.nucHCMode);
                    tailSpec.lcMode = static_cast<convo::LCMode>(buildSnapshot.nucLCMode);
                    tailSpec.tailMode = juce::jlimit(static_cast<int>(TailMode::AirAbsorption),
                                                     static_cast<int>(TailMode::Bypass),
                                                     buildSnapshot.tailMode);
                    tailSpec.tailEnabled = (tailSpec.tailMode != static_cast<int>(TailMode::Bypass));
                    tailSpec.tailStartSeconds = static_cast<double>(buildSnapshot.tailStartSec);
                    tailSpec.tailStrength = static_cast<double>(buildSnapshot.tailStrength);
                    tailSpec.tailL1L2Multiplier = buildSnapshot.tailL1L2Multiplier;
                }

                if (newConv->init(irL.release(), irR.release(),
                                  conv->irDataLength, sampleRate, conv->irLatency, internalBlockSize, samplesPerBlock, conv->storedScale,
                                  getExperimentalDirectHeadEnabled(),
                                  &tailSpec, this))
                {
                    newConv = newConvHolder.release();
                    const uint64_t retireEpoch = (getRcuProvider() != nullptr) ? getRcuProvider()->snapshotRcuEpoch() : 1;
                    auto* oldConv = exchangeActiveEngine(newConv, std::memory_order_acq_rel); // acq_rel: acquire で旧 engine 取得; release で新 engine 公開
                    if (oldConv)
                        retireStereoConvolver(oldConv, retireEpoch);
                    updateLatencyCache();
                }
                else
                {
                    juce::Logger::writeToLog("ConvolverProcessor::prepareToPlay: NUC re-init failed (MKL alloc?). Keeping existing engine.");
                }
            }
            catch (const std::bad_alloc&)
            {
                juce::Logger::writeToLog("ConvolverProcessor::prepareToPlay: NUC re-init failed (std::bad_alloc). Keeping existing engine.");
            }
        }
    }

    // DelayLine準備
    if (delayBufferCapacity < DELAY_BUFFER_SIZE)
    {
        auto newL = convo::makeAlignedArray<double>(static_cast<size_t>(DELAY_BUFFER_SIZE));
        auto newR = convo::makeAlignedArray<double>(static_cast<size_t>(DELAY_BUFFER_SIZE));
        delayBuffer[0] = std::move(newL);
        delayBuffer[1] = std::move(newR);
        delayBufferCapacity = DELAY_BUFFER_SIZE;
    }
    juce::FloatVectorOperations::clear(delayBuffer[0].get(), DELAY_BUFFER_SIZE);
    juce::FloatVectorOperations::clear(delayBuffer[1].get(), DELAY_BUFFER_SIZE);
    delayWritePos = 0;

    // Dry/Wet/Smoothing/Oldバッファ確保 (まとめて処理)
    auto allocateIfNeeded = [](convo::ScopedAlignedPtr<double>* storage, int& capacity, const char* name) {
        if (capacity < MAX_BLOCK_SIZE)
        {
            auto newL = convo::makeAlignedArray<double>(static_cast<size_t>(MAX_BLOCK_SIZE));
            auto newR = convo::makeAlignedArray<double>(static_cast<size_t>(MAX_BLOCK_SIZE));
            storage[0] = std::move(newL);
            storage[1] = std::move(newR);
            capacity = MAX_BLOCK_SIZE;
        }
        return true;
    };

    if (!allocateIfNeeded(dryBufferStorage, dryBufferCapacity, "dry buffers")) return;
    if (!allocateIfNeeded(smoothingBufferStorage, smoothingBufferCapacity, "smoothing buffers")) return;
    if (!allocateIfNeeded(oldDryBufferStorage, oldDryBufferCapacity, "old dry buffers")) return;

    // Set buffer references
    double* dryChs[2] = { dryBufferStorage[0].get(), dryBufferStorage[1].get() };
    dryBuffer.setDataToReferTo(dryChs, 2, MAX_BLOCK_SIZE);
    dryBuffer.clear();

    double* smoothChs[2] = { smoothingBufferStorage[0].get(), smoothingBufferStorage[1].get() };
    smoothingBuffer.setDataToReferTo(smoothChs, 2, MAX_BLOCK_SIZE);
    smoothingBuffer.clear();

    double* oldDryChs[2] = { oldDryBufferStorage[0].get(), oldDryBufferStorage[1].get() };
    oldDryBuffer.setDataToReferTo(oldDryChs, 2, MAX_BLOCK_SIZE);
    oldDryBuffer.clear();

    // Wet buffers (simple array, not referable buffer)
    if (wetBufferCapacity < MAX_BLOCK_SIZE)
    {
        auto newL = convo::makeAlignedArray<double>(static_cast<size_t>(MAX_BLOCK_SIZE));
        auto newR = convo::makeAlignedArray<double>(static_cast<size_t>(MAX_BLOCK_SIZE));
        wetBufferStorage[0] = std::move(newL);
        wetBufferStorage[1] = std::move(newR);
        wetBufferCapacity = MAX_BLOCK_SIZE;
    }
    juce::FloatVectorOperations::clear(wetBufferStorage[0].get(), MAX_BLOCK_SIZE);

    // ★ M-05: delayFadeRamp バッファ確保 (prepareToPlayで事前確保)
    {
        const int neededFadeSamples = MAX_BLOCK_SIZE;
        if (delayFadeRampCapacity < neededFadeSamples)
        {
            delayFadeRampBuffer.reset(
                static_cast<double*>(convo::aligned_malloc(
                    static_cast<size_t>(neededFadeSamples) * sizeof(double), 64)));
            delayFadeRampCapacity = (delayFadeRampBuffer.get() != nullptr) ? neededFadeSamples : 0;
        }
    }
    juce::FloatVectorOperations::clear(wetBufferStorage[1].get(), MAX_BLOCK_SIZE);

    // スムージング時間の設定 (H3: pendingOverride が唯一の Source of Truth)
    {
        const juce::ScopedLock lock(pendingOverrideLock);
        mixSmoother.reset(sampleRate, static_cast<double>(pendingOverride.smoothingTimeSec));
        mixSmoother.setCurrentAndTargetValue(static_cast<double>(pendingOverride.mix));
    }

    // N1: prepare 直後は「未遷移」として扱う。バイパス中に prepare された場合も、
    //     最初のブロックで専用 20 ms のフェードを開始できるようにする。
    m_lastBypassedState = false;
    m_bypassCrossfadeActive = false;

    // レイテンシー補正の初期化
    latencySmoother.reset(sampleRate, 0.1);
    crossfadeGain.reset(sampleRate, 0.02);
    crossfadeGain.setCurrentAndTargetValue(1.0);

    if (conv)
    {
        const int initialLatency = juce::jmin(conv->latency + conv->irLatency, MAX_TOTAL_DELAY);
        latencySmoother.setCurrentAndTargetValue(static_cast<double>(initialLatency));
    }
    else
    {
        latencySmoother.setCurrentAndTargetValue(0.0);
    }
    oldDelay = latencySmoother.getTargetValue();

    if (!deferredFreeThread)
    {
        ThreadAffinityManager* affinityMgr = nullptr;
        if (auto* provider = getRcuProvider(); provider != nullptr)
            affinityMgr = &provider->getAffinityManager();

        deferredFreeThread = convo::aligned_make_unique<convo::DeferredFreeThread>(rcuSwapper, affinityMgr);
    }

    // 世代カウンターをインクリメント (NonRT → RT 通知)
    convo::fetchAddAtomic(firstProcessCallGen, static_cast<uint64_t>(1), std::memory_order_acq_rel); // acq_rel: Runtime 側 acquire と HB

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // ★ D162-1R-B: ConvolverProcessor 固定バッファの実ヒープサイズを記録（heap allocations
    //   owned by this ConvolverProcessor のみ。sizeof(ConvolverProcessor) は計上しない）。
    //   NonRT（prepareToPlay 呼び出しスレッド）からのみ出力。
    {
        const auto fp = diagFixedBufferFootprint();
        size_t nucBytes = 0, ippBytes = 0, irDataBytes = 0;
        diagActiveEngineFootprint(nucBytes, ippBytes, irDataBytes);
        diagFootprintLog(juce::String::formatted(
            "[CONV_FOOTPRINT] id=%llu conv=%p delay=%zu dry=%zu smoothing=%zu oldDry=%zu wet=%zu fadeRamp=%zu TOTAL=%zu",
            (unsigned long long)diagInstanceId_,
            (void*)this, fp.delay, fp.dry, fp.smoothing, fp.oldDry, fp.wet, fp.fadeRamp, fp.total()));
        // ★ WORK113 変更1: 固定バッファ実測を識別レジストリへ記録する。
        convo::diag::registry().convolverMeasured(diagInstanceId_, fp.total());
    }
#endif

    convo::publishAtomic(isPrepared, true, std::memory_order_release); // release: Runtime 側 isPrepared acquire と HB
    updateLatencyCache();
    requestHostDisplayUpdate();
}

// ────────────────────────────────────────────────────────────────
// releaseResources
// ────────────────────────────────────────────────────────────────
void ConvolverProcessor::releaseResources()
{
    // Clean up thread-based loaders
    stopUpgradeThread();
    forceCleanup();
    activeLoader.reset();

    // バッファの解放
    delayBuffer[0].reset();
    delayBuffer[1].reset();
    delayBufferCapacity = 0;

    dryBufferStorage[0].reset();
    dryBufferStorage[1].reset();
    dryBufferCapacity = 0;

    oldDryBufferStorage[0].reset();
    oldDryBufferStorage[1].reset();
    oldDryBufferCapacity = 0;

    smoothingBufferStorage[0].reset();
    smoothingBufferStorage[1].reset();
    smoothingBufferCapacity = 0;

    cachedFFTBuffer.reset();
    cachedFFTBufferCapacity = 0;

    if (fftHandle.get() != nullptr) {
        fftHandle.reset();
        fftHandleSize = 0;
    }

    // Release active convolution engine
    const uint64_t retireEpoch = (getRcuProvider() != nullptr) ? getRcuProvider()->snapshotRcuEpoch() : 1;
    auto* oldConv = exchangeActiveEngine(nullptr, std::memory_order_acq_rel); // acq_rel: acquire で旧 engine 取得; release で null 公開
    if (oldConv)
        retireStereoConvolver(oldConv, retireEpoch);

    auto* oldIrState = convo::exchangeAtomic(currentIRState, nullptr, std::memory_order_acq_rel); // acq_rel: acquire で旧 IRState 取得; release で null 公開
    if (oldIrState != nullptr)
    {
        oldIrState->~IRState();
        mkl_free(oldIrState);
    }

    if (deferredFreeThread)
        deferredFreeThread->shutdownAndDrain();
    deferredFreeThread.reset();

    while (auto* ptr = rcuSwapper.tryReclaim(std::numeric_limits<uint64_t>::max()))
        std::unique_ptr<convo::ConvolverState>{ptr}; // RAII delete

    convo::publishAtomic(isPrepared, false, std::memory_order_release); // release: Runtime 側 isPrepared acquire と HB
}

// ────────────────────────────────────────────────────────────────
// reset
// ────────────────────────────────────────────────────────────────
void ConvolverProcessor::reset()
{
    // H8: reset() は Audio Thread 停止後にのみ呼び出すこと（design constraint）
    jassert(juce::MessageManager::getInstance()->isThisTheMessageThread());

    struct GlobalGuard {
        const ConvolverProcessor& cp;
        GlobalGuard(const ConvolverProcessor& cp_) : cp(cp_) { cp.enterGlobalReader(2); }
        ~GlobalGuard() { cp.exitGlobalReader(2); }
    } guard(*this);

    auto* conv = loadActiveEngine(std::memory_order_acquire); // acquire: exchangeActiveEngine acq_rel/release と HB
    if (conv)
        conv->reset();

    if (delayBuffer[0]) juce::FloatVectorOperations::clear(delayBuffer[0].get(), DELAY_BUFFER_SIZE);
    if (delayBuffer[1]) juce::FloatVectorOperations::clear(delayBuffer[1].get(), DELAY_BUFFER_SIZE);
    delayWritePos = 0;

    dryBuffer.clear();
    smoothingBuffer.clear();
    convo::fetchAddAtomic(mixSmootherResetPendingGen, static_cast<uint64_t>(1), std::memory_order_acq_rel); // acq_rel: Runtime 側 acquire と HB
    convo::publishAtomic(pendingLatencyValue, latencySmoother.getTargetValue(), std::memory_order_release);  // release: Runtime 側 pendingLatencyValue acquire と HB
    convo::fetchAddAtomic(latencyResetPendingGen, static_cast<uint64_t>(1), std::memory_order_acq_rel);      // acq_rel: Runtime 側 acquire と HB
}

#endif // CONVOPEQ_ENABLE_CONVOLVER_SPLIT_LIFECYCLE
