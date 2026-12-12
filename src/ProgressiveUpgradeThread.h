#pragma once

#include <atomic>
#include <memory>
#include <vector>

#include <JuceHeader.h>

#include "core/OwnerLease.h"

class ConvolverProcessor;
class IRConverter;
class CacheManager;
class ThreadAffinityManager;

class ProgressiveUpgradeThread : public juce::Thread
{
public:
    ProgressiveUpgradeThread(ConvolverProcessor& processor,
                             const juce::File& irFile,
                             double sampleRate,
                             int currentFFTSize,
                             int targetFFTSize,
                             int phaseMode,
                             uint64_t baseGeneration,
                             uint64_t baseCacheKey,
                             IRConverter& converter,
                             CacheManager& cacheManager,
                             ThreadAffinityManager* affinityManager);

    ~ProgressiveUpgradeThread() override;

    void run() override;
    void cancel();

private:
    bool isGenerationValid() const;
    bool checkAndCancel();
    bool upgradeStep(int nextFFTSize);

    // ★ C-09 (2026-12-04): owner は WeakReference ではなく lease で参照する。
    //   upgrade thread の owner アクセスはすべて withOwner() の中で行い、
    //   ConvolverProcessor のデストラクタは detach() で実行中のアクセスを待つ。
    std::shared_ptr<convo::OwnerLease<ConvolverProcessor>> ownerLease;
    juce::File irFile;
    double sampleRate = 0.0;
    int currentFFTSize = 0;
    int targetFFTSize = 0;
    int phaseMode = 0;
    uint64_t taskGeneration = 0;
    [[maybe_unused]] uint64_t baseCacheKey = 0;
    std::vector<int> upgradeSteps;
    std::atomic<bool> cancelled{false};

    IRConverter& converter;
    CacheManager& cacheManager;
    ThreadAffinityManager* affinityManager = nullptr;
};
