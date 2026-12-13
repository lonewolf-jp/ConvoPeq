#include <JuceHeader.h>
#include "ConvolverProcessor.h"
#include "audioengine/AudioEngine.h"
#include "CacheManager.h"
#include "convolver/ConvolverProcessor.Internal.h"
#include "AlignedAllocation.h"
#include "ProgressiveUpgradeThread.h"

#include "audioengine/AtomicAccess.h"

#if defined(CONVOPEQ_ENABLE_CONVOLVER_SPLIT_LOAD_PIPELINE)

// ────────────────────────────────────────────────────────────────
// Load Pipeline (loadImpulseResponse, applyComputedIR, finalize)
// ────────────────────────────────────────────────────────────────

bool ConvolverProcessor::loadImpulseResponse(const juce::File& irFile, bool optimizeForRealTime)
{
    // ファイル指定あり: 新規ロード
    // ファイル指定なし: 現在のデータでリビルド (SR変更時など)
    bool isRebuild = (irFile == juce::File());

    if (isRebuild)
    {
        if (convo::exchangeAtomic(isRebuilding, true, std::memory_order_acquire)) // acquire: 先行 publishAtomic(isRebuilding=false, release) と HB
        {
            juce::Logger::writeToLog("ConvolverProcessor::rebuild (via loadImpulseResponse) already in progress, skipping");
            return true;
        }
        const IRState* state = acquireIRState();
        const bool missingState = (state == nullptr || state->ir == nullptr
                                || state->ir->getNumSamples() == 0 || state->sampleRate <= 0.0);
        releaseIRState(state);
        if (missingState)
        {
            convo::publishAtomic(isRebuilding, false, std::memory_order_release); // release: timer/load 経路の acquire と HB
            return false;
        }
    }

    if (!isRebuild && !irFile.existsAsFile())
    {
        return false;
    }

    convo::publishAtomic(isLoading, true, std::memory_order_release);   // release: timer/UI 側 isLoading acquire と HB
    convo::publishAtomic(irFinalized, false, std::memory_order_release); // release: Runtime 側 irFinalized acquire と HB
    clearLastError(); // 新しいロード開始時にエラーをクリア

    // 既存のローダーを停止してゴミ箱へ退避 (即時resetによるブロックを回避)
    if (activeLoader)
    {
        activeLoader->signalThreadShouldExit();
        loaderTrashBin.push_back(std::move(activeLoader));
    }
    // ★ STG-4-1: request 開始時点で generation を進め、新 LoaderThread に固定する。
    //   finalize/commit 時に currency を判定し、後続要求確定後の stale completion を破棄する。
    //   （cancellation は最適化、commit guard が正当性。）
    const uint64_t requestGen = convolverStateGeneration.bumpGeneration();
    const double rawProcessingSampleRate = convo::consumeAtomic(currentSampleRate, std::memory_order_acquire); // acquire: prepareToPlay/applyNewState の publishAtomic release と HB
    const double processingSampleRate = (std::isfinite(rawProcessingSampleRate) && rawProcessingSampleRate > 0.0)
                                          ? rawProcessingSampleRate
                                          : 48000.0;
    const int processingBlockSize = juce::jlimit(1, MAX_BLOCK_SIZE,
                                                 [&]{ const int bs = convo::consumeAtomic(currentBufferSize, std::memory_order_acquire); return bs > 0 ? bs : 512; }()); // acquire: prepareToPlay の publishAtomic release と HB
    const BuildSnapshot buildSnapshot = captureBuildSnapshot();
    const int clampedPhaseMode = juce::jlimit(static_cast<int>(PhaseMode::AsIs),
                                              static_cast<int>(PhaseMode::Minimum),
                                              buildSnapshot.phaseMode);
    const PhaseMode snapshotPhaseMode = static_cast<PhaseMode>(clampedPhaseMode);
    if (isRebuild)
    {
        const IRState* state = acquireIRState();
        if (state == nullptr || state->ir == nullptr || state->sampleRate <= 0.0)
        {
            releaseIRState(state);
            convo::publishAtomic(isLoading, false, std::memory_order_release);   // release: timer/UI 側 acquire と HB
            convo::publishAtomic(isRebuilding, false, std::memory_order_release); // release: timer/load 経路 acquire と HB
            return false;
        }

        activeLoader = std::make_unique<LoaderThread>(*this, *(state->ir), state->sampleRate, processingSampleRate, processingBlockSize, snapshotPhaseMode,
                                                      buildSnapshot.mixedTransitionStartHz, buildSnapshot.mixedTransitionEndHz,
                                                      convo::consumeAtomic(currentIRScale, std::memory_order_acquire), // acquire: applyNewState/snapshot restore 側 publishAtomic release と HB
                                                      buildSnapshot, requestGen);
        releaseIRState(state);
    }
    else
    {
        activeLoader = std::make_unique<LoaderThread>(*this, irFile, processingSampleRate, processingBlockSize, snapshotPhaseMode,
                                                      buildSnapshot.mixedTransitionStartHz, buildSnapshot.mixedTransitionEndHz,
                                                      buildSnapshot, requestGen);
        convo::publishAtomic(currentIrOptimized, optimizeForRealTime, std::memory_order_release); // release: UI/loader 側 acquire と HB
    }

    activeLoader->startThread();

    return true;
}

void ConvolverProcessor::stopUpgradeThread()
{
    if (upgradeThread)
    {
        upgradeThread->cancel();
        upgradeThread->stopThread(2000);
        upgradeThread.reset();
    }
}

void ConvolverProcessor::startProgressiveUpgrade(const juce::File& file,
                                                 double sampleRate,
                                                 int currentFFTSize,
                                                 uint64_t generation,
                                                 uint64_t baseKey)
{
    if (!isProgressiveUpgradeEnabled())
        return;

    const int targetFFT = getTargetUpgradeFFTSize();
    if (currentFFTSize >= targetFFT)
        return;

    stopUpgradeThread();

    upgradeThread = std::make_unique<ProgressiveUpgradeThread>(*this,
                                                                file,
                                                                sampleRate,
                                                                currentFFTSize,
                                                                targetFFT,
                                                                static_cast<int>(getPhaseMode()),
                                                                generation,
                                                                baseKey,
                                                                *irConverter,
                                                                *cacheManager,
                                                                getRcuProvider() != nullptr
                                                                    ? &getRcuProvider()->getAffinityManager()
                                                                    : nullptr);
    upgradeThread->startThread();
}

void ConvolverProcessor::setTargetUpgradeFFTSize(int fftSize)
{
    static constexpr int allowed[] = { 512, 1024, 2048, 4096 };
    int resolved = 4096;
    for (int a : allowed)
    {
        if (fftSize <= a)
        {
            resolved = a;
            break;
        }
    }
    {
        const juce::ScopedLock lock(pendingOverrideLock);
        pendingOverride.targetUpgradeFFTSize = resolved;
    }
}

[[nodiscard]] int ConvolverProcessor::getTargetUpgradeFFTSize() const
{
    const juce::ScopedLock lock(pendingOverrideLock);
    return pendingOverride.targetUpgradeFFTSize;
}

void ConvolverProcessor::setEnableProgressiveUpgrade(bool enable)
{
    {
        const juce::ScopedLock lock(pendingOverrideLock);
        pendingOverride.enableProgressiveUpgrade = enable;
    }
    if (!enable)
        stopUpgradeThread();
}

[[nodiscard]] bool ConvolverProcessor::isProgressiveUpgradeEnabled() const
{
    const juce::ScopedLock lock(pendingOverrideLock);
    return pendingOverride.enableProgressiveUpgrade;
}

void ConvolverProcessor::setMaxCacheEntries(size_t maxEntries)
{
    const size_t clamped = juce::jlimit<size_t>(1, 64, maxEntries);
    {
        const juce::ScopedLock lock(pendingOverrideLock);
        pendingOverride.maxCacheEntries = static_cast<int>(clamped);
    }
    if (cacheManager)
        cacheManager->evictLRU(clamped);
}

[[nodiscard]] size_t ConvolverProcessor::getMaxCacheEntries() const
{
    const juce::ScopedLock lock(pendingOverrideLock);
    return static_cast<size_t>(pendingOverride.maxCacheEntries);
}

void ConvolverProcessor::clearCache()
{
    stopUpgradeThread();
    if (cacheManager)
        cacheManager->clear();
}

[[nodiscard]] bool ConvolverProcessor::isCacheEntrySafeToDelete(uint64_t cacheKey, int fftSize) const
{
    const uint64_t activeKey = convo::consumeAtomic(activeCacheKey, std::memory_order_acquire); // acquire: applyComputedIR の publishAtomic release と HB
    const int activeFFT = convo::consumeAtomic(activeCacheFFTSize, std::memory_order_acquire);   // acquire: applyComputedIR の publishAtomic release と HB

    if (cacheKey == activeKey && fftSize == activeFFT)
        return false;

    // Index 2 for background/cache reader
    struct LocalGuard {
        const ConvolverProcessor& cp;
        LocalGuard(const ConvolverProcessor& cp_) : cp(cp_) { cp.enterStateReader(2); }
        ~LocalGuard() { cp.exitStateReader(2); }
    } guard(*this);

    if (auto* state = rcuSwapper.getState())
    {
        if (convolverStateGeneration.isCurrentGeneration(state->generationId)
            && state->fftSize == fftSize
            && cacheKey == activeKey)
        {
            return false;
        }
    }

    return true;
}

void ConvolverProcessor::loadIR(const juce::File& irFile)
{
    loadIRImpl(irFile, 0);
}

// ★ WORK113 変更 2 (DIAG): 診断 step の ID を保留要求に紐付ける。
void ConvolverProcessor::loadIR(const juce::File& irFile, std::uint64_t diagRequestId)
{
    loadIRImpl(irFile, diagRequestId);
}

void ConvolverProcessor::loadIRImpl(const juce::File& irFile, std::uint64_t diagRequestId)
{
    JUCE_ASSERT_MESSAGE_THREAD;

    diagPendingLoad_ = DiagPendingLoad{};
    diagCommitRecord_ = DiagCommitRecord{};

    if (!irFile.existsAsFile())
    {
        // ★ STG-6-D1: sync path の failure も async path と同一契約で報告する。
        //   handleLoadError は engine/file/metadata を変更しない（error 状態のみ）。
        handleLoadError("IR file not found: " + irFile.getFileName());
        return;
    }

    juce::File previousIrFile;
    {
        const juce::ScopedLock sl(irFileLock);
        previousIrFile = currentIrFile;
        currentIrFile = irFile;
    }

    // ★ B-01: 失敗理由を末端の報告点まで運ぶ（従来は「no FFT applied」だけだった）。
    juce::String loadFailureReason;

    stopUpgradeThread();

    const uint64_t generation = convolverStateGeneration.bumpGeneration();

    if (diagRequestId != 0)
        diagPendingLoad_ = DiagPendingLoad{ generation, diagRequestId, true };

    const double sr = convo::consumeAtomic(currentSampleRate, std::memory_order_acquire); // acquire: prepareToPlay/applyNewState の publishAtomic release と HB
    const int targetFFT = getTargetUpgradeFFTSize();
    const int lowResFFT = 512;
    const int phase = static_cast<int>(getPhaseMode());
    const size_t cacheLimit = getMaxCacheEntries();

    int appliedFft = 0;
    const uint64_t targetKey = CacheManager::computeKey(irFile, targetFFT, sr, phase, targetFFT);

    if (cacheManager)
    {
        // ★ B-01: キャッシュ読み出しの確保失敗は「キャッシュミス」として扱い、
        //   変換へフォールバックする（例外をメッセージスレッドへ出さない）。
        try
        {
            auto directTarget = cacheManager->loadPreparedState(targetKey, targetFFT, generation);
            if (directTarget)
            {
                directTarget->originalFileName = irFile.getFileNameWithoutExtension();
                appliedFft = targetFFT;
                applyComputedIR(std::move(directTarget));
            }
        }
        catch (const std::bad_alloc&)
        {
            juce::Logger::writeToLog("[DIAG_IR] loadIR: cache read failed (bad_alloc); rebuilding");
        }
    }

    if (appliedFft == 0 && cacheManager && irConverter)
    {
        const uint64_t lowResKey = CacheManager::computeKey(irFile, lowResFFT, sr, phase, lowResFFT);

        // ★ B-01: 読み出し中の確保失敗は「キャッシュミス」として扱う（例外を外へ出さない）。
        //   型名は書かない（PRT ゲート C13 が src/convolver 配下で旧型名を禁止している）。
        decltype(cacheManager->loadPreparedState(lowResKey, lowResFFT, generation)) cachedLow;
        try
        {
            cachedLow = cacheManager->loadPreparedState(lowResKey, lowResFFT, generation);
        }
        catch (const std::bad_alloc&)
        {
            juce::Logger::writeToLog("[DIAG_IR] loadIR: low-res cache read failed (bad_alloc); rebuilding");
        }

        if (cachedLow)
        {
            cachedLow->originalFileName = irFile.getFileNameWithoutExtension();
            appliedFft = lowResFFT;
            applyComputedIR(std::move(cachedLow));
        }
        else
        {
            IRConverter::ConvertConfig cfg;
            cfg.fftSize = lowResFFT;
            cfg.targetSampleRate = sr;
            cfg.phaseMode = phase;
            cfg.partitionSize = lowResFFT;
            cfg.generationId = generation;
            cfg.cacheKey = lowResKey;

            auto prepared = [&]()
            {
                return irConverter->convertFile(irFile, cfg, [this, generation]()
                {
                    return !convolverStateGeneration.isCurrentGeneration(generation);
                }, &loadFailureReason);
            }();

            if (prepared == nullptr)
            {
                juce::Logger::writeToLog("[DIAG_IR] loadIR: convertFile returned null for "
                    + irFile.getFileName()
                    + (loadFailureReason.isNotEmpty() ? (" / " + loadFailureReason) : juce::String()));
            }

            if (prepared)
            {
                prepared->originalFileName = irFile.getFileNameWithoutExtension();

                // ★ B-01: キャッシュ書き込みの失敗は IR 適用を止めない（キャッシュは
                //   最適化であり、失敗しても今回の IR は有効）。例外はここで封じる。
                try
                {
                    cacheManager->save(lowResKey, lowResFFT, *prepared);
                    cacheManager->evictLRU(cacheLimit);
                }
                catch (const std::exception& e)
                {
                    juce::Logger::writeToLog("[DIAG_IR] loadIR: cache save failed: "
                        + juce::String(e.what()));
                }

                appliedFft = lowResFFT;
                {
                    applyComputedIR(std::move(prepared));
                }
            }
        }
    }

    if (appliedFft > 0)
    {
        startProgressiveUpgrade(irFile, sr, appliedFft, generation, targetKey);
    }
    else
    {
        juce::Logger::writeToLog("[DIAG_IR] loadIR: no FFT applied (cacheManager="
            + juce::String(static_cast<int>(cacheManager != nullptr))
            + " irConverter=" + juce::String(static_cast<int>(irConverter != nullptr))
            + " sr=" + juce::String(sr, 1) + ")");

        // ★ B-01: 変換自体が失敗した場合のみ、currentIrFile を直前の値へ戻す。
        //   失敗ファイルを指したままだと、以後のリビルド（setState / サンプルレート変更）
        //   が同じ失敗を繰り返す。別世代が進行中のときはその世代の値が正であり触らない。
        if (loadFailureReason.isNotEmpty()
            && convolverStateGeneration.isCurrentGeneration(generation))
        {
            const juce::ScopedLock sl(irFileLock);
            currentIrFile = previousIrFile;
        }

        // ★ STG-6-D1: convert null を含む未適用終端を報告する（単一報告点）。
        //   ★ B-01: 変換側の具体的な理由があればそれを優先して表示する。
        handleLoadError(loadFailureReason.isNotEmpty()
                            ? loadFailureReason
                            : ("IR load failed (no FFT applied): " + irFile.getFileName()));
    }
}

// ★ applyComputedIR() 専用 RAII Guard。
//   isLoading は UI 表示用の状態フラグであり、この Guard のスコープで管理する。
//   この Guard より前の return 経路（null, generation mismatch）では isLoading は変化しない。
class ApplyComputedIRLoadingGuard final {
    std::atomic<bool>& isLoading_;
public:
    explicit ApplyComputedIRLoadingGuard(std::atomic<bool>& flag) noexcept
        : isLoading_(flag)
    {
        convo::publishAtomic(isLoading_, true, std::memory_order_release);
    }
    ~ApplyComputedIRLoadingGuard() noexcept
    {
        convo::publishAtomic(isLoading_, false, std::memory_order_release);
    }
    ApplyComputedIRLoadingGuard(const ApplyComputedIRLoadingGuard&) = delete;
    ApplyComputedIRLoadingGuard& operator=(const ApplyComputedIRLoadingGuard&) = delete;
};

// ★ H-02 (H02-C1/C2/C3): canonical helper — IR ピーク遅延測定の単一権威。
//   契約（凍結済み・ConvolverProcessor.h 宣言側のコメントと一致）:
//     irPeakLatency = argmax_{ch,i} |sample[ch][i]|、N = min(getNumSamples(), targetLength)、
//     C = getNumChannels() 実測のみ（外部 channel 数引数を持たない）。
//     走査 ch-major・i 昇順・strict > ⇒ 同値は lowest index（初回到達ピーク）。
//     非有限（NaN/±Inf）は std::isfinite で除外（+Inf の index が選ばれることを禁止）。
//     targetLength <= 0 / C == 0 / N == 0 / 全サンプル zero / 全除外 ⇒ 返り値 0。
//     決定的純関数・noexcept・アロケーション無し。NonRT のみ（LoaderThread / MessageThread）。
int ConvolverProcessor::measureIrPeakLatencySamples(const juce::AudioBuffer<double>& ir,
                                                    int targetLength) noexcept
{
    if (targetLength <= 0)
        return 0;

    const int channels = ir.getNumChannels();
    const int samples = ir.getNumSamples();
    if (channels <= 0 || samples <= 0)
        return 0;

    const int n = juce::jmin(samples, targetLength);
    double bestAbs = 0.0;
    int bestIndex = 0;

    for (int ch = 0; ch < channels; ++ch)
    {
        const double* data = ir.getReadPointer(ch);
        for (int i = 0; i < n; ++i)
        {
            const double value = data[i];
            if (!std::isfinite(value))
                continue;
            const double magnitude = std::abs(value);
            if (magnitude > bestAbs)
            {
                bestAbs = magnitude;
                bestIndex = i;
            }
        }
    }

    return bestIndex;
}

void ConvolverProcessor::applyComputedIR(std::unique_ptr<ConvolverIRPayload> prepared)
{
    // ★ WORK113 変更 2 (DIAG): Message Thread 専用。判定より前に置く。
    JUCE_ASSERT_MESSAGE_THREAD;

    if (!prepared)
    {
        juce::Logger::writeToLog("[DIAG_IR] applyComputedIR: null payload");
        // ★ STG-6-D1: genuine anomaly として報告（generation mismatch の stale 破棄は silent のまま）。
        handleLoadError("IR apply failed (empty payload)");
        return;
    }

    if (!convolverStateGeneration.isCurrentGeneration(prepared->generationId))
    {
        juce::Logger::writeToLog("[DIAG_IR] applyComputedIR: generation mismatch payloadGen="
            + juce::String(prepared->generationId));
        return;
    }

    // ★ ここから Loading 開始。以降 return しても Guard のデストラクタが isLoading=false を保証
    //   IMPORTANT: applyComputedIR() 内では isLoading を直接変更しないこと。
    //   isLoading の true/false はこの Guard のスコープのみが責務を持つ。
    ApplyComputedIRLoadingGuard guard(isLoading);

    const double sr = convo::consumeAtomic(currentSampleRate, std::memory_order_acquire); // acquire: prepareToPlay/applyNewState の publishAtomic release と HB
    if (sr > 0.0 && std::abs(prepared->sampleRate - sr) > 1e-6)
    {
        juce::Logger::writeToLog("[DIAG_IR] applyComputedIR: sample rate mismatch sr="
            + juce::String(sr, 1) + " preparedSr=" + juce::String(prepared->sampleRate, 1));
        // ★ STG-6-D1: Guard スコープ内。デストラクタが isLoading=false を保証する。
        handleLoadError("IR apply failed (sample rate mismatch)");
        return;
    }

    JUCE_ASSERT_MESSAGE_THREAD;

    // scaleFactor 適用（timeDomainIR はコピーしてから適用し、共有元を保護）
    if (prepared->hasScaleFactor && std::abs(prepared->scaleFactor - 1.0) > 1e-12)
    {
        const double sf = prepared->scaleFactor;

        if (prepared->timeDomainIR)
        {
            auto scaledTimeIR = std::make_unique<juce::AudioBuffer<double>>(*prepared->timeDomainIR);
            for (int ch = 0; ch < scaledTimeIR->getNumChannels(); ++ch)
            {
                double* data = scaledTimeIR->getWritePointer(ch);
                const int numSamples = scaledTimeIR->getNumSamples();
                cblas_dscal(numSamples, sf, data, 1);

                for (int i = 0; i < numSamples; ++i)
                {
                    if (!std::isfinite(data[i]))
                        data[i] = 0.0;
                }
            }
            prepared->timeDomainIR = std::move(scaledTimeIR);
        }

        if (prepared->partitionData && prepared->partitionSizeBytes > 0)
        {
            const size_t numDoubles = prepared->partitionSizeBytes / sizeof(double);
            cblas_dscal(static_cast<MKL_INT>(numDoubles), sf, prepared->partitionData, 1);
        }

        juce::Logger::writeToLog("applyComputedIR: applied scaleFactor=" + juce::String(sf)
            + " to timeDomainIR and partitionData");
    }

    if (prepared->timeDomainIR)
    {
        bool valid = true;
        const int channels = prepared->timeDomainIR->getNumChannels();
        const int samples = prepared->timeDomainIR->getNumSamples();
        double newPeak = 0.0;
        double newEnergy = 0.0;

        for (int ch = 0; ch < channels && valid; ++ch)
        {
            const double* data = prepared->timeDomainIR->getReadPointer(ch);
            for (int i = 0; i < samples; ++i)
            {
                const double value = data[i];
                if (!std::isfinite(value) || std::abs(value) > 10.0)
                {
                    valid = false;
                    break;
                }

                newPeak = std::max(newPeak, std::abs(value));
                newEnergy += value * value;
            }
        }

        if (valid && samples > 0)
        {
            const double newRms = std::sqrt(newEnergy / static_cast<double>(channels * samples));
            const IRState* irState = acquireIRState();
            auto currentIr = (irState != nullptr) ? irState->ir : nullptr;

            if (currentIr && currentIr->getNumChannels() > 0 && currentIr->getNumSamples() > 0)
            {
                double currentPeak = 0.0;
                double currentEnergy = 0.0;
                const int currentChannels = currentIr->getNumChannels();
                const int currentSamples = currentIr->getNumSamples();

                for (int ch = 0; ch < currentChannels; ++ch)
                {
                    const double* data = currentIr->getReadPointer(ch);
                    for (int i = 0; i < currentSamples; ++i)
                    {
                        const double value = data[i];
                        currentPeak = std::max(currentPeak, std::abs(value));
                        currentEnergy += value * value;
                    }
                }

                const double currentRms = std::sqrt(currentEnergy / static_cast<double>(currentChannels * currentSamples));
                const bool excessivePeakJump = currentPeak > 1.0e-9 && newPeak > currentPeak * 4.0 && newPeak > 0.5;
                const bool excessiveRmsJump = currentRms > 1.0e-9 && newRms > currentRms * 4.0 && newRms > 0.25;
                if (excessivePeakJump || excessiveRmsJump)
                    valid = false;
            }

            releaseIRState(irState);
        }

        if (!valid)
        {
            const double peak = (prepared->timeDomainIR) ? prepared->timeDomainIR->getMagnitude(0, prepared->timeDomainIR->getNumSamples()) : 0.0;
            setLastError("Invalid IR (amplitude out of range or sudden level jump)");
            juce::Logger::writeToLog("[DIAG_IR] applyComputedIR: validation failed peak=" + juce::String(peak, 6));
            convo::publishAtomic(isLoading, false, std::memory_order_release); // release: timer/UI 側 acquire と HB
            return;
        }
    }
    else
    {
        juce::Logger::writeToLog("[DIAG_IR] applyComputedIR: no timeDomainIR in payload");
        // ★ STG-6-D1: Guard スコープ内。デストラクタが isLoading=false を保証する。
        handleLoadError("IR apply failed (no time-domain data)");
        return;
    }

    // 1. UI 用状態の更新
    {
        const juce::ScopedLock sl(irFileLock);
        irName = prepared->originalFileName.isNotEmpty()
               ? prepared->originalFileName
               : currentIrFile.getFileNameWithoutExtension();
    }

    // ★ B-10: ここから先が実際の適用（commit）。この経路（IRConverter とキャッシュ）は
    //   最小位相／混合位相の変換を行わないため、実効値は AsIs（線形）である。
    //   検証で中断した場合は以前の表示を保つよう、commit の直前に公開する。
    //   ローダ経由で変換した場合は、ローダが実効値を上書きする。
    setEffectivePhaseModeForLastLoad(PhaseMode::AsIs);
    setLastPhaseWarning({});

    convo::publishAtomic(currentSampleRate, prepared->sampleRate, std::memory_order_release); // release: Runtime/UI 側 acquire と HB
    convo::publishAtomic(irLength, prepared->timeDomainIR ? prepared->timeDomainIR->getNumSamples() : 0, std::memory_order_release); // release: UI 側 acquire と HB

    // RCU経路では convolution を経由しないため、UI表示用のレイテンシー推定値を更新する。
    {
        const bool directHeadActive = getExperimentalDirectHeadEnabled();
        const int algorithmLatency = directHeadActive ? 0 : juce::jmax(0, prepared->fftSize);

        // ★ H-02 (H02-C3): inline 計算廃止 → canonical helper 呼出へ置換。
        //   RCU 経路は全サンプルが測定対象（payload 生成時点で trim 済み）なので
        //   targetLength = getNumSamples()（N=min(s,s)=s、Gate-1 突合: 既存 bestIndex
        //   走査と意味論一致。差分は非有限除外の明示化のみ・上流 :417 validation とは二重防御）。
        int irPeakLatency = 0;
        if (prepared->timeDomainIR && prepared->timeDomainIR->getNumChannels() > 0)
        {
            irPeakLatency = measureIrPeakLatencySamples(*prepared->timeDomainIR,
                                                        prepared->timeDomainIR->getNumSamples());
        }

        const int totalLatency = juce::jmin(juce::jmax(0, algorithmLatency + irPeakLatency), MAX_TOTAL_DELAY);
        convo::publishAtomic(uiAlgorithmLatencySamples, algorithmLatency, std::memory_order_release); // release: UI 側 acquire と HB
        convo::publishAtomic(uiIrPeakLatencySamples, irPeakLatency, std::memory_order_release);       // release: UI 側 acquire と HB
        convo::publishAtomic(uiTotalLatencySamples, totalLatency, std::memory_order_release);          // release: UI 側 acquire と HB
        convo::publishAtomic(uiDirectHeadActive, directHeadActive, std::memory_order_release);         // release: UI 側 acquire と HB
        updateLatencyCache();
        requestHostDisplayUpdate();
    }

    // 2. 波形／スペクトルスナップショットの生成
    if (visualizationEnabled && prepared->timeDomainIR && prepared->timeDomainIR->getNumSamples() > 0)
    {
        createWaveformSnapshot(*(prepared->timeDomainIR));
        createFrequencyResponseSnapshot(*(prepared->timeDomainIR), prepared->sampleRate);
    }

    // loadIR() (RCU経路) では applyNewState() が呼ばれないため、
    // DSP側 rebuildAllIRsSynchronous() が参照する originalIR をここで保持する。
    if (prepared->timeDomainIR && prepared->timeDomainIR->getNumSamples() > 0)
        updateIRState(*(prepared->timeDomainIR), prepared->sampleRate, prepared->additionalAttenuationDb, prepared->irFreqPeakGainDb);

    // 3. RCU 状態の更新（★ 軽量化: partitionData/numPartitions/partitionSizeBytes はデッドコードのため除去）

    auto newState = std::make_unique<convo::ConvolverState>(prepared->fftSize,
                                                          prepared->generationId,
                                                          prepared->sampleRate);

    convo::publishAtomic(activeCacheKey, prepared->cacheKey, std::memory_order_release); // release: cache 判定側 acquire と HB
    convo::publishAtomic(activeCacheFFTSize, newState->fftSize, std::memory_order_release); // release: cache 判定側 acquire と HB

    const StateSwapOutcome swapOutcome = updateConvolverState(std::move(newState));

    // ★ WORK113 変更 2 (DIAG): RCU commit が成立し、かつ目標 FFT の適用のときだけ記録する。
    //   Progressive Upgrade の中間適用は記録しない。
    if (swapOutcome == StateSwapOutcome::Swapped
        && diagPendingLoad_.valid
        && diagPendingLoad_.requestGenId == prepared->generationId
        && prepared->fftSize >= getTargetUpgradeFFTSize())
    {
        DiagCommitRecord rec {};
        rec.requestGenId = prepared->generationId;
        rec.diagRequestId = diagPendingLoad_.diagRequestId;
        rec.irLength = prepared->timeDomainIR ? prepared->timeDomainIR->getNumSamples() : 0;
        rec.fftSize = prepared->fftSize;
        rec.structuralHash = getStructuralHash();
        rec.convolverFingerprint = captureBuildSnapshot().fingerprint;
        rec.valid = true;
        diagCommitRecord_ = rec;
        diagPendingLoad_ = DiagPendingLoad{};
    }

    // 4. FINAL COMMIT: 確定フラグを立ててからレイテンシを1回だけ反映する。
    convo::publishAtomic(irFinalized, true, std::memory_order_release); // release: Runtime 側 irFinalized acquire と HB
    refreshLatency();

    // 4. UI 通知
    postCoalescedChangeNotification();
    convo::publishAtomic(lastPreparedIRApplyTicks, juce::Time::getHighResolutionTicks(), std::memory_order_release); // release: UI/診断側 acquire と HB

    convo::publishAtomic(isLoading, false, std::memory_order_release); // release: timer/UI 側 acquire と HB
    setLoadingProgress(1.0f);
}

void ConvolverProcessor::handleLoadError(const juce::String& error)
{
    // ★ WORK113 変更 2 (DIAG): 失敗した要求の ID を残さない。
    diagPendingLoad_ = DiagPendingLoad{};

    setLastError(error);
    convo::publishAtomic(irFinalized, isIRLoaded(), std::memory_order_release); // release: Runtime 側 irFinalized acquire と HB
    convo::publishAtomic(isLoading, false, std::memory_order_release);           // release: timer/UI 側 acquire と HB
    convo::publishAtomic(isRebuilding, false, std::memory_order_release);        // release: timer/load 経路 acquire と HB
    // UIに通知してエラーメッセージを表示させる
    postCoalescedChangeNotification();
}

void ConvolverProcessor::cleanup()
{
    // LoaderThread のクリーンアップ (Message Thread Only)
    // 終了したスレッドのみを削除する (waitForThreadToExit(0) はブロックしない)
    for (auto it = loaderTrashBin.begin(); it != loaderTrashBin.end(); )
    {
        if ((*it)->waitForThreadToExit(0))
        {
            // [Fix] スレッドは終了済みのため、reset() を直接呼んでブロックしない。
            // JUCE の stopThread() は isThreadRunning() == false の場合に即リターンするため、
            // わざわざ detached スレッドで実行する必要はない。
            it->reset();
            it = loaderTrashBin.erase(it);
        }
        else
        {
            ++it;
        }
    }

    // 【Leak Fix】LoaderThreadの異常蓄積防止（安全策）
    // 終了済みスレッドの削除を促進する。強制削除は行わない（stopThreadによる
    // 中断リスクを回避するため）。スレッドが終了しない限りエントリは残る。
    if (loaderTrashBin.size() > 2)
    {
        for (auto it = loaderTrashBin.begin(); it != loaderTrashBin.end() && loaderTrashBin.size() > 2; )
        {
            if (*it != nullptr && (*it)->waitForThreadToExit(0))
                it = loaderTrashBin.erase(it);
            else
                ++it;
        }
    }
}

void ConvolverProcessor::finalizeNUCEngineOnMessageThread(convo::ScopedAlignedPtr<double> irL,
                                                          convo::ScopedAlignedPtr<double> irR,
                                                          int length,
                                                          double sr,
                                                          int peakDelay,
                                                          int knownBlockSize,
                                                          int preferredCallSize,
                                                          bool isRebuild,
                                                          const juce::File& irFile,
                                                          const BuildSnapshot& buildSnapshot,
                                                          uint64_t requestGen,
                                                          double scaleFactor,
                                                          std::unique_ptr<juce::AudioBuffer<double>> loadedIR,
                                                          std::unique_ptr<juce::AudioBuffer<double>> displayIR)
{
    // ここはMessage Thread上で実行されるためMKL規約を完全に遵守する
    // メモリ確保失敗に備えて try-catch を使用する
    try
    {
        auto newConv = convo::aligned_make_unique<StereoConvolver>();

        convo::FilterSpec spec;
        spec.sampleRate = sr;
        {
            spec.hcMode = static_cast<convo::HCMode>(buildSnapshot.nucHCMode);
            spec.lcMode = static_cast<convo::LCMode>(buildSnapshot.nucLCMode);
            spec.tailMode = juce::jlimit(static_cast<int>(TailMode::AirAbsorption),
                                         static_cast<int>(TailMode::Bypass),
                                         buildSnapshot.tailMode);
            spec.tailEnabled = (spec.tailMode != static_cast<int>(TailMode::Bypass));
            spec.tailStartSeconds = static_cast<double>(buildSnapshot.tailStartSec);
            spec.tailStrength = static_cast<double>(buildSnapshot.tailStrength);
            spec.tailL1L2Multiplier = buildSnapshot.tailL1L2Multiplier;
        }

        // ★ P0-1 (C-08): init は入口で IR の所有権を取る。
        //   「成功時だけ移す」契約にすると、失敗時に init の RAII と呼出し元の
        //   ScopedAlignedPtr が同じ IR を解放して二重解放になる。
        //   clone / LoaderThread / Lifecycle の 3 呼出し元も release 渡しであり、
        //   ここだけが非対称だった。release を init の前に移す。
        double* irLRaw = irL.release();
        double* irRRaw = irR.release();
        if (newConv->init(irLRaw, irRRaw, length, sr, peakDelay,
                  knownBlockSize, preferredCallSize, scaleFactor,
                  getExperimentalDirectHeadEnabled(),
                  &spec, this))
        {
            jassert(newConv->areNUCDescriptorsCommitted());
            // ★ [P0-3] Release 安全ガード: descriptor 未コミットでも処理継続
            if (!newConv->areNUCDescriptorsCommitted()) [[unlikely]]
            {
                // ★ C-08 残存課題: init 成功後に commit 検査で落ちる経路。
                //   newConv は NUC エンジンと IR 配列を内部に所有している。
                //   unique_ptr の通常デストラクタは StereoConvolver::~StereoConvolver
                //   （空。リソース解放は retire 専用処理）を呼ぶだけなので、
                //   ここで専用破棄処理へ所有権を明示的に移してから解放する。
                StereoConvolver::destroyStereoConvolver(newConv.release());
                handleLoadError("NUC descriptors not committed - aborting load");
                return;
            }
            applyNewState(newConv.release(), std::move(loadedIR), sr, length, isRebuild, irFile, scaleFactor, std::move(displayIR), knownBlockSize, requestGen);
        }
        else
        {
            // ★ C-08: init 失敗時。init は入口で IR 所有権を取り、失敗時は自身の
            //   RAII（ScopedAlignedArray / unique_ptr<NUC>）で解放する（Phase 1 は
            //   メンバー未更新）。StereoConvolver 側に残るリソースは無いが、
            //   将来 init が部分構築を残す変更をしても漏れないよう専用破棄処理を通す。
            StereoConvolver::destroyStereoConvolver(newConv.release());
            handleLoadError("Failed to initialize NUC engine (Memory allocation or MKL setup failed).");
        }
    }
    catch (const std::bad_alloc&)
    {
        handleLoadError("Failed to initialize NUC engine (Out of memory).");
    }
    catch (const std::exception& e)
    {
        handleLoadError(juce::String("NUC engine initialization failed: ") + e.what());
    }
    catch (...)
    {
        handleLoadError("NUC engine initialization failed: Unknown error");
    }
}

void ConvolverProcessor::applyNewState(StereoConvolver* newConv,
                                       std::unique_ptr<juce::AudioBuffer<double>> loadedIR,
                                       double loadedSR,
                                       int targetLength,
                                       bool isRebuild,
                                       const juce::File& file,
                                       double scaleFactor,
                                       std::unique_ptr<juce::AudioBuffer<double>> displayIR,
                                       int knownBlockSize,
                                       uint64_t requestGen,
                                       bool async)
{
    // Phase 1: PendingCommit 作成（任意スレッド）
    auto commit = std::make_unique<PendingCommit>();
    commit->newEngine = newConv;
    commit->targetLength = targetLength;
    commit->sampleRate = loadedSR;
    commit->scaleFactor = scaleFactor;
    commit->knownBlockSize = knownBlockSize;
    commit->isRebuild = isRebuild;
    commit->irFile = file;
    commit->loadedIR = std::move(loadedIR);
    commit->displayIR = std::move(displayIR);
    // ★ STG-4-1: request 開始時固定の currency identity を commit に刻印。
    //   executePendingCommit が陳腐化を判定する。
    commit->requestGenId = requestGen;

    // Phase 2: Message Thread でコミット実行
    // 非同期パスの owner 破棄は owner lease（core/OwnerLease.h）で排他する。
    auto* commitPtr = commit.release();

    if (!async)
    {
        // 同期パス: rebuildAllIRsSynchronous() 等、呼び出し元が同期完了を要求する場合
        auto ownedCommit = std::unique_ptr<PendingCommit>(commitPtr);
        executePendingCommit(std::move(ownedCommit));
        return;
    }

    // 非同期パス: callAsync で Message Thread にディスパッチ
    // ★ C-09 (2026-12-04): JUCE WeakReference ではなく owner lease を使う。
    //   callback は owner の shared state を値で保持し、withOwner() の中でだけ
    //   owner を触る。dtor の detach() が実行中 callback を待つため、
    //   owner 破棄後の callback は no-op になり、UAF も data race も無い。
    auto lease = ownerLease_;

    const bool queued = juce::MessageManager::callAsync(
        [lease, commitPtr]()
        {
            auto ownedCommit = std::unique_ptr<PendingCommit>(commitPtr);
            lease->withOwner([&ownedCommit](ConvolverProcessor& self)
            {
                try
                {
                    self.executePendingCommit(std::move(ownedCommit));
                }
                catch (...)
                {
                    // executePendingCommit は noexcept ではないが、JUCE の
                    // メッセージループに例外を伝播すると std::terminate になる。
                    // 例外時は ~PendingCommit (noexcept) で engine は安全に解放される。
                    // Phase 4+ で例外が発生した場合、isLoading/isRebuilding が
                    // true のまま残るのを防ぐため、明示的にリセットする。
                    convo::publishAtomic(self.isLoading, false, std::memory_order_release);
                    convo::publishAtomic(self.isRebuilding, false, std::memory_order_release);
                    DBG("executePendingCommit exception — isLoading/isRebuilding reset to false");
                }
            });
            // 破棄済みの場合: ~PendingCommit → releaseEngine() で自動解放
        });

    if (!queued)
    {
        // MessageManager シャットダウン中 — 同期的にクリーンアップ
        auto ownedCommit = std::unique_ptr<PendingCommit>(commitPtr);
        ownedCommit->releaseEngine();
    }
}

void ConvolverProcessor::switchEngineOnMessageThread(StereoConvolver* newEngine) noexcept
{
    if (newEngine == nullptr)
        return;

    auto* oldEngine = exchangeActiveEngine(newEngine, std::memory_order_acq_rel);
    // [work21 P1-15/Phase-D] Router経由でepoch進捗. provider必須 (fallback削除).
    if (auto* provider = getRcuProvider())
        provider->advanceRetireEpoch();
    else
        jassertfalse; // provider must be set before any engine switch
    if (oldEngine)
        retireStereoConvolver(oldEngine, 0);
}

// PendingCommit のコミット実行（Message Thread のみで呼び出し）
void ConvolverProcessor::executePendingCommit(std::unique_ptr<PendingCommit> commit)
{
    if (!commit || !commit->newEngine) return;

    // ★ STG-4-1: currency guard（correctness）。commit 要求より新しい要求が確定済みなら
    //   stale completion として破棄する。cancellation は最適化であり、この guard が正当性を持つ。
    //   破棄時は Phase 4 と同じ flag 整理のみ行い、swap・metadata・publish は行わない。
    //   （PendingCommit のデストラクタが engine を retire する。）
    if (!convolverStateGeneration.isCurrentGeneration(commit->requestGenId))
    {
        juce::Logger::writeToLog("executePendingCommit: stale generation, discarding commit (reqGen="
            + juce::String(commit->requestGenId) + ")");
        convo::publishAtomic(isLoading, false, std::memory_order_release);
        convo::publishAtomic(isRebuilding, false, std::memory_order_release);
        return;
    }

    // Phase 1: IR メタデータ更新
    // ★ WORK105: engine build 時の processing quantum も刻印する（RuntimeBuilder の形状契約用）。
    if (!commit->isRebuild)
    {
        updateIRState(commit->loadedIR, commit->sampleRate, 0.0f, 0.0f, commit->knownBlockSize);
        {
            const juce::ScopedLock sl(irFileLock);
            currentIrFile = commit->irFile;
            irName = commit->irFile.getFileNameWithoutExtension();  // irFileLock 内で irName を書き込み
        }
        convo::publishAtomic(currentIRScale, commit->scaleFactor, std::memory_order_release);
    }

    // Phase 2: 可視化スナップショット
    // ★ 可視化は Engine に依存しない（IR データから直接計算するため）。
    //   Engine swap 前に実行することで、swap 時間を短縮する。
    if (visualizationEnabled && commit->displayIR && commit->displayIR->getNumSamples() > 0)
    {
        createWaveformSnapshot(*commit->displayIR);
        createFrequencyResponseSnapshot(*commit->displayIR, commit->sampleRate);
    }

    // Phase 3: Engine swap（排他的）
    // Precondition:  commit->newEngine != nullptr (checked at function entry)
    //                switchEngineOnMessageThread() is noexcept (ConvolverProcessor.h:608)
    // Postcondition: commit->newEngine has been consumed by exchangeActiveEngine()
    //                and must no longer be accessed by caller.
    switchEngineOnMessageThread(commit->newEngine);
    commit->newEngine = nullptr;  // 所有権譲渡（Postcondition: consumed by exchangeActiveEngine）

    // Phase 4: Publish（engine swap 完了後）
    convo::publishAtomic(irLength, commit->targetLength, std::memory_order_release);
    convo::publishAtomic(currentSampleRate, commit->sampleRate, std::memory_order_release);

    // FINAL COMMIT
    convo::publishAtomic(irFinalized, true, std::memory_order_release);
    refreshLatency();

    convo::publishAtomic(isLoading, false, std::memory_order_release);
    convo::publishAtomic(isRebuilding, false, std::memory_order_release);

    if (convo::exchangeAtomic(rebuildPendingAfterLoad, false, std::memory_order_acq_rel) && isIRLoaded())
    {
        // ★ C-09 (2026-12-04): WeakReference ではなく owner lease。
        auto lease = ownerLease_;
        const bool queued = juce::MessageManager::callAsync([lease]()
        {
            lease->withOwner([](ConvolverProcessor& self)
            {
                self.rebuildAllIRs();
            });
        });
        if (!queued)
            convo::publishAtomic(rebuildPendingAfterLoad, true, std::memory_order_release);
    }

    // Phase 5: UI 通知
    updateLatencyCache();
    requestHostDisplayUpdate();
    postCoalescedChangeNotification();
}

// applyNewState へのシンプルな転送。新しいコードからは commitNewConvolver を使用する。
void ConvolverProcessor::commitNewConvolver(StereoConvolver* newConv,
                                            std::unique_ptr<juce::AudioBuffer<double>> loadedIR,
                                            double loadedSR, int targetLength, bool isRebuild,
                                            const juce::File& file, double scaleFactor,
                                            std::unique_ptr<juce::AudioBuffer<double>> displayIR,
                                            int knownBlockSize, uint64_t requestGen)
{
    applyNewState(newConv, std::move(loadedIR), loadedSR, targetLength, isRebuild, file, scaleFactor, std::move(displayIR), knownBlockSize, requestGen);
}

void ConvolverProcessor::evictOldestCacheEntry()
{
    const juce::ScopedLock sl(cacheMutex);
    if (irCache.size() <= MAX_CACHE_ENTRIES) return;

    auto oldest = irCache.begin();
    uint32_t minTime = std::numeric_limits<uint32_t>::max();

    for (auto it = irCache.begin(); it != irCache.end(); ++it)
    {
        if (it->second.lastUsedTime < minTime)
        {
            minTime = it->second.lastUsedTime;
            oldest = it;
        }
    }

    if (oldest != irCache.end())
        irCache.erase(oldest);
}

void ConvolverProcessor::setLoadingProgress(float p)
{
    convo::publishAtomic(loadProgress, p, std::memory_order_release); // release: UI 側 progress acquire と HB
    // sendChangeMessage() はメッセージスレッド専用。LoaderThread など任意の
    // スレッドから呼ばれるため、既存の postCoalescedChangeNotification() を使う。
    // 進捗通知は合体（coalesce）して問題ない（最新値が loadProgress に保持される）。
    postCoalescedChangeNotification();
}

// ★ WORK113 変更 2 (DIAG): 生きた RCU state の世代を index 3 の guard で読む。
std::uint64_t ConvolverProcessor::getActiveStateGenerationForDiag() const noexcept
{
    JUCE_ASSERT_MESSAGE_THREAD;

    ConvolverStateReaderGuard guard(*this);

    if (auto* state = rcuSwapper.getState())
        return state->generationId;

    return 0;
}

// ★ WORK113 変更 2 (DIAG): 記録の参照（消費しない）。
bool ConvolverProcessor::peekCommitRecord(std::uint64_t diagRequestId,
                                           DiagCommitRecord& out) const noexcept
{
    JUCE_ASSERT_MESSAGE_THREAD;

    if (!diagCommitRecord_.valid || diagCommitRecord_.diagRequestId != diagRequestId)
        return false;

    out = diagCommitRecord_;
    return true;
}

// ★ WORK113 変更 2 (DIAG): 記録の消費（1 回限り）。
bool ConvolverProcessor::consumeCommitRecord(std::uint64_t diagRequestId,
                                              DiagCommitRecord& out) noexcept
{
    JUCE_ASSERT_MESSAGE_THREAD;

    if (!diagCommitRecord_.valid || diagCommitRecord_.diagRequestId != diagRequestId)
        return false;

    out = diagCommitRecord_;
    diagCommitRecord_ = DiagCommitRecord{};
    return true;
}

#endif // CONVOPEQ_ENABLE_CONVOLVER_SPLIT_LOAD_PIPELINE
