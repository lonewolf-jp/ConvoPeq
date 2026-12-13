#include "ProgressiveUpgradeThread.h"

#include "ConvolverProcessor.h"
#include "IRConverter.h"
#include "CacheManager.h"
#include "PreparedIRState.h"
#include "core/ThreadAffinityManager.h"

#include <cmath>
#include <new>
#include <xmmintrin.h>   // _MM_SET_FLUSH_ZERO_MODE
#include <pmmintrin.h>   // _MM_SET_DENORMALS_ZERO_MODE

#include "audioengine/AtomicAccess.h"

ProgressiveUpgradeThread::ProgressiveUpgradeThread(ConvolverProcessor& p,
                                                   const juce::File& file,
                                                   double sr,
                                                   int currentFft,
                                                   int targetFft,
                                                   int phase,
                                                   uint64_t baseGeneration,
                                                   uint64_t key,
                                                   IRConverter& conv,
                                                   CacheManager& cache,
                                                   ThreadAffinityManager* affinityMgr)
    : juce::Thread("ConvolverProgressiveUpgrade"),
      ownerLease(p.ownerLease()),
      irFile(file),
            sampleRate(sr),
            currentFFTSize(currentFft),
            targetFFTSize(targetFft),
            phaseMode(phase),
      taskGeneration(baseGeneration),
            baseCacheKey(key),
      converter(conv),
    cacheManager(cache),
    affinityManager(affinityMgr)
{
        static constexpr int kStepTable[] = { 1024, 2048, 4096 };
        for (int step : kStepTable)
        {
                if (step > currentFFTSize && step <= targetFFTSize)
                        upgradeSteps.push_back(step);
        }
}

ProgressiveUpgradeThread::~ProgressiveUpgradeThread()
{
    cancel();
    stopThread(2000);
}

void ProgressiveUpgradeThread::cancel()
{
    convo::publishAtomic(cancelled, true, std::memory_order_release);
    signalThreadShouldExit();
}

bool ProgressiveUpgradeThread::isGenerationValid() const
{
    if (convo::consumeAtomic(cancelled, std::memory_order_acquire))
        return false;

    // ★ C-09 (2026-12-04): owner へのアクセスは lease の中だけで行う。
    //   detach 済みなら false（= 世代無効として停止）。
    bool valid = false;
    ownerLease->withOwner([this, &valid](ConvolverProcessor& p)
    {
        valid = p.isConvolverGenerationCurrent(taskGeneration);
    });
    return valid;
}

bool ProgressiveUpgradeThread::checkAndCancel()
{
    if (!isGenerationValid())
    {
        convo::publishAtomic(cancelled, true, std::memory_order_release);
        return true;
    }
    return false;
}

void ProgressiveUpgradeThread::run()
{
    // ★ Bug#4: FTZ/DAZ 有効化（専用スレッド: 設定のみ、RAII 保存＋復元は不要）
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);

    if (affinityManager != nullptr)
        affinityManager->applyCurrentThreadPolicy(ThreadType::HeavyBackground);

    // JUCE のクロスプラットフォーム優先度設定
    setPriority(Priority::low);

    if (checkAndCancel())
        return;

    for (int step : upgradeSteps)
    {
        if (!isGenerationValid())
            return;

        if (!upgradeStep(step))
            return;
    }
}

bool ProgressiveUpgradeThread::upgradeStep(int nextFFTSize)
{
    if (!isGenerationValid())
        return false;

    const uint64_t stepKey = CacheManager::computeKey(irFile,
                                                      nextFFTSize,
                                                      sampleRate,
                                                      phaseMode,
                                                      nextFFTSize);

    auto prepared = cacheManager.loadPreparedState(stepKey, nextFFTSize, taskGeneration);
    if (!prepared)
    {
        // ★ C-09 (2026-12-04): owner は JUCE WeakReference ではなく lease で参照する。
        //   convertToHighRes は同期的に実行されるため、lease のコピーはこのスタック
        //   フレーム内でのみ使われる。detach 済みなら cancel（true）を返す。
        auto lease = ownerLease;
        std::atomic<bool>& cancelledRef = cancelled;
        const uint64_t expectedGeneration = taskGeneration;

        {
            prepared = converter.convertToHighRes(irFile,
                                                  sampleRate,
                                                  nextFFTSize,
                                                  taskGeneration,
                                                  stepKey,
                                                  [lease, &cancelledRef, expectedGeneration]()
                                                  {
                                                      if (juce::Thread::currentThreadShouldExit())
                                                          return true;
                                                      if (convo::consumeAtomic(cancelledRef, std::memory_order_acquire))
                                                          return true;

                                                      bool stale = true; // detached も cancel 扱い
                                                      lease->withOwner([&stale, expectedGeneration](ConvolverProcessor& owner)
                                                      {
                                                          stale = !owner.isConvolverGenerationCurrent(expectedGeneration);
                                                      });
                                                      return stale;
                                                  });
        }
        if (!prepared)
            return false;

        if (!isGenerationValid())
            return false;

        // ★ B-01: キャッシュ保存の確保失敗は当該ステップの失敗として扱う。
        //   例外を juce::Thread::run の外へ出さない（未捕捉例外はプロセス終了になる）。
        try
        {
            cacheManager.save(stepKey, nextFFTSize, *prepared);
            // ★ C-09: owner アクセスは lease の中だけで行う。
            size_t maxEntries = 0;
            const bool attached = ownerLease->withOwner([&maxEntries](ConvolverProcessor& p)
            {
                maxEntries = p.getMaxCacheEntries();
            });
            if (attached)
                cacheManager.evictLRU(maxEntries);
        }
        catch (const std::bad_alloc&)
        {
            juce::Logger::writeToLog("[DIAG_IR] progressive upgrade: cache save failed (bad_alloc)");
            return false;
        }
    }

    if (prepared)
        prepared->originalFileName = irFile.getFileNameWithoutExtension();

    if (!isGenerationValid())
        return false;

    if (prepared && prepared->timeDomainIR)
    {
        double peak = 0.0;
        const int channels = prepared->timeDomainIR->getNumChannels();
        const int samples = prepared->timeDomainIR->getNumSamples();

        for (int ch = 0; ch < channels; ++ch)
        {
            const double* data = prepared->timeDomainIR->getReadPointer(ch);
            for (int i = 0; i < samples; ++i)
            {
                const double value = data[i];
                if (!std::isfinite(value))
                    return false;
                peak = std::max(peak, std::abs(value));
            }
        }

        if (peak > 2.0)
        {
            DBG("ProgressiveUpgradeThread: generated IR has excessive peak, skipping");
            return false;
        }
    }

    // 中間ステップの engine swap は音切れ・CPU スパイクの原因となるため、
    // 最終 FFT サイズ到達時のみ publish する。
    // 中間ステップの結果はキャッシュに保存済みなので処理は無駄にならない。
    const bool isFinalStep = (nextFFTSize >= targetFFTSize);
    if (isFinalStep)
    {
        // ★ C-09 (2026-12-04): owner lease。callback は owner ではなく lease を保持する。
        auto lease = ownerLease;
        const uint64_t expectedGeneration = taskGeneration;
        auto* preparedRaw = prepared.release();
        juce::MessageManager::callAsync([lease, expectedGeneration, preparedRaw]()
        {
            std::unique_ptr<PreparedIRState> prepared(preparedRaw);
            lease->withOwner([&prepared, expectedGeneration](ConvolverProcessor& owner)
            {
                if (!owner.isConvolverGenerationCurrent(expectedGeneration))
                    return;

                owner.applyComputedIR(std::move(prepared));
            });
        });
    }

    return true;
}
