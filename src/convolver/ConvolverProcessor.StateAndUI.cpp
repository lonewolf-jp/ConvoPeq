#include <JuceHeader.h>
#include "ConvolverProcessor.h"
#include "audioengine/AudioEngine.h"
#include "convolver/ConvolverProcessor.Internal.h"
#include "convolver/IRLoadAdmission.h"
#include "AlignedAllocation.h"
#include "DftiHandle.h"

#include "audioengine/AtomicAccess.h"

#if defined(CONVOPEQ_ENABLE_CONVOLVER_SPLIT_STATE_UI)

using namespace ConvolverProcessorInternal;

namespace {

inline void hashCombineUInt64(std::uint64_t& seed, std::uint64_t value) noexcept
{
    seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

inline std::uint32_t floatBits(float value) noexcept
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

std::uint64_t computeBuildSnapshotFingerprint(const ConvolverProcessor::BuildSnapshot& snapshot) noexcept
{
    // NOTE:
    //   ここで算出する fingerprint は getStructuralHash() とは用途が異なる。
    //   BuildSnapshot の同一性確認/診断向けに、同期対象メタデータも含めて広くハッシュする。
    std::uint64_t hash = 0x9e3779b97f4a7c15ULL;

    // ---- コンボルバー同期対象パラメータ ----
    hashCombineUInt64(hash, static_cast<std::uint64_t>(floatBits(snapshot.mix)));
    hashCombineUInt64(hash, snapshot.bypassed ? 1ULL : 0ULL);
    hashCombineUInt64(hash, static_cast<std::uint64_t>(snapshot.phaseMode));
    hashCombineUInt64(hash, static_cast<std::uint64_t>(snapshot.resamplingPhaseMode));
    hashCombineUInt64(hash, static_cast<std::uint64_t>(floatBits(snapshot.smoothingTimeSec)));
    hashCombineUInt64(hash, static_cast<std::uint64_t>(floatBits(snapshot.targetIRLengthSec)));
    hashCombineUInt64(hash, static_cast<std::uint64_t>(floatBits(snapshot.mixedTransitionStartHz)));
    hashCombineUInt64(hash, static_cast<std::uint64_t>(floatBits(snapshot.mixedTransitionEndHz)));
    hashCombineUInt64(hash, static_cast<std::uint64_t>(snapshot.rebuildDebounceMs));
    hashCombineUInt64(hash, snapshot.experimentalDirectHeadEnabled ? 1ULL : 0ULL);
    hashCombineUInt64(hash, static_cast<std::uint64_t>(snapshot.tailMode));
    hashCombineUInt64(hash, static_cast<std::uint64_t>(floatBits(snapshot.tailStartSec)));
    hashCombineUInt64(hash, static_cast<std::uint64_t>(floatBits(snapshot.tailStrength)));
    hashCombineUInt64(hash, static_cast<std::uint64_t>(snapshot.tailL1L2Multiplier));
    hashCombineUInt64(hash, static_cast<std::uint64_t>(snapshot.targetUpgradeFFTSize));
    hashCombineUInt64(hash, snapshot.enableProgressiveUpgrade ? 1ULL : 0ULL);
    hashCombineUInt64(hash, static_cast<std::uint64_t>(snapshot.maxCacheEntries));

    // ---- NUC フィルターモード ----
    hashCombineUInt64(hash, static_cast<std::uint64_t>(snapshot.nucHCMode));
    hashCombineUInt64(hash, static_cast<std::uint64_t>(snapshot.nucLCMode));

    // ---- メタデータ（snapshot 同一性確認用）----
    hashCombineUInt64(hash, static_cast<std::uint64_t>(snapshot.irLength));

    std::uint64_t scaleBits = 0;
    static_assert(sizeof(scaleBits) == sizeof(snapshot.currentIRScale));
    std::memcpy(&scaleBits, &snapshot.currentIRScale, sizeof(scaleBits));
    hashCombineUInt64(hash, scaleBits);

    const auto pathUtf8 = snapshot.irFile.getFullPathName().toRawUTF8();
    for (const char* ch = pathUtf8; ch != nullptr && *ch != '\0'; ++ch)
        hashCombineUInt64(hash, static_cast<std::uint64_t>(static_cast<unsigned char>(*ch)));

    const auto nameUtf8 = snapshot.irName.toRawUTF8();
    for (const char* ch = nameUtf8; ch != nullptr && *ch != '\0'; ++ch)
        hashCombineUInt64(hash, static_cast<std::uint64_t>(static_cast<unsigned char>(*ch)));

    return hash;
}

} // namespace

// ────────────────────────────────────────────────────────────────
// State Management and UI Updates
// ────────────────────────────────────────────────────────────────

namespace {
void applySmoothing(const float* magnitudes, float* smoothed, int numBins)
{
    if (magnitudes == nullptr || smoothed == nullptr || numBins <= 0) return;

    smoothed[0] = magnitudes[0];
    const float bandwidth = 1.0f / 6.0f;
    const float factor = std::pow(2.0f, bandwidth * 0.5f);

    for (int i = 1; i < numBins; ++i)
    {
        float sum = 0.0f;
        int count = 0;

        int startBin = static_cast<int>(static_cast<float>(i) / factor);
        int endBin = static_cast<int>(static_cast<float>(i) * factor);

        startBin = (std::max)(1, startBin);
        endBin = (std::min)(numBins - 1, endBin);

        for (int j = startBin; j <= endBin; ++j)
        {
            sum += magnitudes[j];
            count++;
        }

        if (count > 0)
            smoothed[i] = sum / static_cast<float>(count);
        else
            smoothed[i] = magnitudes[i];
    }
}
}

void ConvolverProcessor::copyPendingToSnapshotUnlocked(BuildSnapshot& snapshot) const noexcept
{
    // [更新ガイド]
    // - ここでの代入順は BuildSnapshot の定義順に揃える。
    // - 項目追加時は copySnapshotToPendingUnlocked() も同時更新する。
    // - fingerprint / structural hash の対象可否を同時に見直す。
    snapshot.mix = pendingOverride.mix;
    snapshot.bypassed = pendingOverride.bypassed;
    snapshot.phaseMode = pendingOverride.phaseMode;
    snapshot.resamplingPhaseMode = pendingOverride.resamplingPhaseMode;
    snapshot.smoothingTimeSec = pendingOverride.smoothingTimeSec;
    snapshot.targetIRLengthSec = pendingOverride.targetIRLengthSec;
    snapshot.autoDetectedIRLengthSec = pendingOverride.autoDetectedIRLengthSec;
    snapshot.irLengthManualOverride = pendingOverride.irLengthManualOverride;
    snapshot.mixedTransitionStartHz = pendingOverride.mixedTransitionStartHz;
    snapshot.mixedTransitionEndHz = pendingOverride.mixedTransitionEndHz;
    snapshot.rebuildDebounceMs = pendingOverride.rebuildDebounceMs;
    snapshot.experimentalDirectHeadEnabled = pendingOverride.experimentalDirectHeadEnabled;
    snapshot.tailMode = pendingOverride.tailMode;
    snapshot.tailStartSec = pendingOverride.tailStartSec;
    snapshot.tailStrength = pendingOverride.tailStrength;
    snapshot.tailL1L2Multiplier = pendingOverride.tailL1L2Multiplier;
    snapshot.targetUpgradeFFTSize = pendingOverride.targetUpgradeFFTSize;
    snapshot.enableProgressiveUpgrade = pendingOverride.enableProgressiveUpgrade;
    snapshot.maxCacheEntries = pendingOverride.maxCacheEntries;
    snapshot.nucHCMode = pendingOverride.nucHCMode;
    snapshot.nucLCMode = pendingOverride.nucLCMode;
}

void ConvolverProcessor::copySnapshotToPendingUnlocked(const BuildSnapshot& snapshot) noexcept
{
    // [更新ガイド]
    // - copyPendingToSnapshotUnlocked() と対称性を維持する。
    // - 片方向のみ更新すると snapshot 同期の欠落を招くため注意。
    pendingOverride.mix = juce::jlimit(MIX_MIN, MIX_MAX, snapshot.mix);
    pendingOverride.bypassed = snapshot.bypassed;
    pendingOverride.phaseMode = juce::jlimit(static_cast<int>(PhaseMode::AsIs),
                                             static_cast<int>(PhaseMode::Minimum),
                                             snapshot.phaseMode);
    pendingOverride.resamplingPhaseMode = juce::jlimit(static_cast<int>(ResamplingPhaseMode::Linear),
                                                       static_cast<int>(ResamplingPhaseMode::Minimum),
                                                       snapshot.resamplingPhaseMode);
    pendingOverride.smoothingTimeSec = juce::jlimit(SMOOTHING_TIME_MIN_SEC,
                                                    SMOOTHING_TIME_MAX_SEC,
                                                    snapshot.smoothingTimeSec);
    // ★ SR-01 (C-1): IR length 秒パラメータの上限は SR 依存 hardMax（契約凍結 2026-09-14）。
    //   従来は静的 IR_LENGTH_MAX_SEC=3.0 クランプで、processing SR > 699,050 Hz のとき
    //   BuildSnapshot 経由の要求が素通しされ computeTargetIRLength のサンプル数上限で無音切断していた。
    //   setTargetIRLength / applyAutoDetectedIRLength / setState と同一の権威式へ統一する。
    //   hardMaxSec(sr) = MAX_IR_LATENCY / sr（sr<=0 → 3.0 フォールバック）、3.0 との min は取らない
    //   （48k "Load as-is" >3s の現行互換維持）。
    const float irHardMaxSec = getMaximumAllowedIRLengthSec(convo::consumeAtomic(currentSampleRate, std::memory_order_acquire)); // acquire: prepareToPlay/applyNewState の publishAtomic release と HB
    pendingOverride.targetIRLengthSec = juce::jlimit(IR_LENGTH_MIN_SEC,
                                                     irHardMaxSec,
                                                     snapshot.targetIRLengthSec);
    pendingOverride.autoDetectedIRLengthSec = juce::jlimit(IR_LENGTH_MIN_SEC,
                                                           irHardMaxSec,
                                                           snapshot.autoDetectedIRLengthSec);
    pendingOverride.irLengthManualOverride = snapshot.irLengthManualOverride;
    pendingOverride.mixedTransitionStartHz = juce::jlimit(MIXED_F1_MIN_HZ,
                                                          MIXED_F1_MAX_HZ,
                                                          snapshot.mixedTransitionStartHz);
    pendingOverride.mixedTransitionEndHz = juce::jlimit((std::max)(MIXED_F2_MIN_HZ, pendingOverride.mixedTransitionStartHz + 10.0f),
                                                        MIXED_F2_MAX_HZ,
                                                        snapshot.mixedTransitionEndHz);
    pendingOverride.rebuildDebounceMs = juce::jlimit(REBUILD_DEBOUNCE_MIN_MS,
                                                     REBUILD_DEBOUNCE_MAX_MS,
                                                     snapshot.rebuildDebounceMs);
    pendingOverride.experimentalDirectHeadEnabled = snapshot.experimentalDirectHeadEnabled;
    pendingOverride.tailMode = juce::jlimit(static_cast<int>(TailMode::AirAbsorption),
                                            static_cast<int>(TailMode::Bypass),
                                            snapshot.tailMode);
    pendingOverride.tailStartSec = juce::jlimit(TAIL_START_MIN_SEC,
                                                TAIL_START_MAX_SEC,
                                                snapshot.tailStartSec);
    pendingOverride.tailStrength = juce::jlimit(TAIL_STRENGTH_MIN,
                                                TAIL_STRENGTH_MAX,
                                                snapshot.tailStrength);
    pendingOverride.tailL1L2Multiplier = juce::jlimit(TAIL_L1L2_MULT_MIN,
                                                      TAIL_L1L2_MULT_MAX,
                                                      snapshot.tailL1L2Multiplier);
    pendingOverride.targetUpgradeFFTSize = juce::jlimit(0, 4096, snapshot.targetUpgradeFFTSize);
    pendingOverride.enableProgressiveUpgrade = snapshot.enableProgressiveUpgrade;
    pendingOverride.maxCacheEntries = juce::jlimit(0, 64, snapshot.maxCacheEntries);
    pendingOverride.nucHCMode = juce::jlimit(static_cast<int>(convo::HCMode::Sharp),
                                             static_cast<int>(convo::HCMode::Soft),
                                             snapshot.nucHCMode);
    pendingOverride.nucLCMode = juce::jlimit(static_cast<int>(convo::LCMode::Natural),
                                             static_cast<int>(convo::LCMode::Soft),
                                             snapshot.nucLCMode);
}

[[nodiscard]] juce::ValueTree ConvolverProcessor::getState() const
{
    juce::ValueTree v ("Convolver");
    v.setProperty ("phaseMode", static_cast<int>(getPhaseMode()), nullptr);
    v.setProperty ("useMinPhase", getUseMinPhase(), nullptr);
    float mix, smoothingTime, irLen, autoIRL, mixF1, mixF2;
    int tailMode, tailMult;
    float tailStart, tailStrength;
    bool bypassedState, irManual;
    {
        const juce::ScopedLock lock(pendingOverrideLock);
        mix     = pendingOverride.mix;
        bypassedState = pendingOverride.bypassed;
        smoothingTime = pendingOverride.smoothingTimeSec;
        irLen   = pendingOverride.targetIRLengthSec;
        autoIRL = pendingOverride.autoDetectedIRLengthSec;
        irManual = pendingOverride.irLengthManualOverride;
        mixF1   = pendingOverride.mixedTransitionStartHz;
        mixF2   = pendingOverride.mixedTransitionEndHz;
        tailMode = pendingOverride.tailMode;
        tailStart = pendingOverride.tailStartSec;
        tailStrength = pendingOverride.tailStrength;
        tailMult = pendingOverride.tailL1L2Multiplier;
    }
    v.setProperty ("mix", mix, nullptr);
    v.setProperty ("bypassed", bypassedState, nullptr);
    v.setProperty ("smoothingTime", smoothingTime, nullptr);
    v.setProperty ("irLength", irLen, nullptr);
    v.setProperty ("autoDetectedIRLength", autoIRL, nullptr);
    v.setProperty ("irLengthManualOverride", irManual, nullptr);
    v.setProperty ("mixedF1Hz", mixF1, nullptr);
    v.setProperty ("mixedF2Hz", mixF2, nullptr);
    v.setProperty ("rebuildDebounceMs", getRebuildDebounceMs(), nullptr);
    v.setProperty ("experimentalDirectHeadEnabled", getExperimentalDirectHeadEnabled(), nullptr);
    v.setProperty ("tailMode", tailMode, nullptr);
    v.setProperty ("tailStartSec", tailStart, nullptr);
    v.setProperty ("tailStrength", tailStrength, nullptr);
    v.setProperty ("tailL1L2Multiplier", tailMult, nullptr);
    v.setProperty ("targetUpgradeFFTSize", getTargetUpgradeFFTSize(), nullptr);
    v.setProperty ("enableProgressiveUpgrade", isProgressiveUpgradeEnabled(), nullptr);
    v.setProperty ("maxCacheEntries", static_cast<int>(getMaxCacheEntries()), nullptr);
    // ★ work92 A-1 (big 1-1): NUC フィルターモードのセッション永続化。
    //   runtime 側は snapshot 同期 (:142-143)・jlimit 正規化 (:194-199)・ハッシュ (:55-56) に
    //   含まれるが ValueTree 往復のみ欠落していた。読み出しは pendingOverride 一元
    //   （H3 フェーズ 2c 統一化・正規化は setState 側の jlimit 1 箇所のみ）。
    int nucHc, nucLc;
    {
        const juce::ScopedLock lock(pendingOverrideLock);
        nucHc = pendingOverride.nucHCMode;
        nucLc = pendingOverride.nucLCMode;
    }
    v.setProperty ("nucHCMode", nucHc, nullptr);
    v.setProperty ("nucLCMode", nucLc, nullptr);
    {
        const juce::ScopedLock sl(irFileLock);
        v.setProperty ("irPath", currentIrFile.getFullPathName(), nullptr);
    }
    return v;
}

[[nodiscard]] ConvolverProcessor::BuildSnapshot ConvolverProcessor::captureBuildSnapshot() const
{
    BuildSnapshot snapshot;

    // pending override から値を読む（H3 フェーズ 2c 統一化）
    {
        const juce::ScopedLock lock(pendingOverrideLock);
        copyPendingToSnapshotUnlocked(snapshot);
    }

    snapshot.irLength = convo::consumeAtomic(irLength, std::memory_order_acquire); // acquire: applyBuildSnapshot の publishAtomic release と HB
    snapshot.currentIRScale = convo::consumeAtomic(currentIRScale, std::memory_order_acquire); // acquire: applyBuildSnapshot の publishAtomic release と HB
    {
        const juce::ScopedLock sl(irFileLock);
        snapshot.irFile = currentIrFile;
        snapshot.irName = irName;  // irFileLock 内で irName を読み取り
    }
    snapshot.fingerprint = computeBuildSnapshotFingerprint(snapshot);
    return snapshot;
}

void ConvolverProcessor::applyBuildSnapshot(const BuildSnapshot& snapshot)
{
    {
        const juce::ScopedLock lock(pendingOverrideLock);
        copySnapshotToPendingUnlocked(snapshot);
    }

    {
        const juce::ScopedLock sl(irFileLock);
        currentIrFile = snapshot.irFile;
        irName = snapshot.irName;  // irFileLock 内で irName を書き込み
    }
    convo::publishAtomic(irLength, snapshot.irLength, std::memory_order_release); // release: captureBuildSnapshot の acquire と HB
    convo::publishAtomic(currentIRScale, snapshot.currentIRScale, std::memory_order_release); // release: captureBuildSnapshot の acquire と HB

    publishRuntimeProcessSnapshot();
}

void ConvolverProcessor::setState(const juce::ValueTree& v)
{
    if (v.hasProperty ("mix")) setMix (v.getProperty ("mix"));
    if (v.hasProperty ("bypassed")) setBypass (v.getProperty ("bypassed"));
    if (v.hasProperty ("phaseMode"))
    {
        const int modeRaw = static_cast<int>(v.getProperty("phaseMode"));
        const int modeClamped = juce::jlimit(static_cast<int>(PhaseMode::AsIs), static_cast<int>(PhaseMode::Minimum), modeRaw);
        setPhaseMode(static_cast<PhaseMode>(modeClamped));
    }
    else if (v.hasProperty ("useMinPhase"))
    {
        setUseMinPhase (v.getProperty ("useMinPhase"));
    }
    if (v.hasProperty ("smoothingTime")) setSmoothingTime (v.getProperty ("smoothingTime"));

    const bool hasSavedAutoLength = v.hasProperty ("autoDetectedIRLength");
    const bool hasSavedManualOverride = v.hasProperty ("irLengthManualOverride");

    if (hasSavedManualOverride)
    {
        const bool isManual = static_cast<bool>(v.getProperty ("irLengthManualOverride"));

        if (isManual)
        {
            if (hasSavedAutoLength)
            {
                const float autoLength = static_cast<float>(v.getProperty ("autoDetectedIRLength"));
                // STG-11-D8: 非有限値は格納しない（jlimit は NaN を素通しするため）。
                if (std::isfinite(autoLength))
                {
                    const float clampedAutoLength = juce::jlimit(IR_LENGTH_MIN_SEC,
                                                                 getMaximumAllowedIRLengthSec(convo::consumeAtomic(currentSampleRate, std::memory_order_acquire)), // acquire: prepareToPlay/applyNewState の publishAtomic release と HB
                                                                 autoLength);
                    {
                        const juce::ScopedLock lock(pendingOverrideLock);
                        pendingOverride.autoDetectedIRLengthSec = clampedAutoLength;
                    }
                }
            }

            if (v.hasProperty ("irLength"))
                setTargetIRLength (v.getProperty ("irLength"));

            setIRLengthManualOverride (true);
        }
        else
        {
            if (hasSavedAutoLength)
                applyAutoDetectedIRLength (v.getProperty ("autoDetectedIRLength"));
            else if (v.hasProperty ("irLength"))
                applyAutoDetectedIRLength (v.getProperty ("irLength"));

            setIRLengthManualOverride (false);
        }
    }
    else if (v.hasProperty ("irLength"))
    {
        setTargetIRLength (v.getProperty ("irLength"));
    }

    if (v.hasProperty ("mixedF1Hz")) setMixedTransitionStartHz (v.getProperty ("mixedF1Hz"));
    if (v.hasProperty ("mixedF2Hz")) setMixedTransitionEndHz (v.getProperty ("mixedF2Hz"));
    if (v.hasProperty ("rebuildDebounceMs")) setRebuildDebounceMs (static_cast<int>(v.getProperty("rebuildDebounceMs")));
    if (v.hasProperty ("experimentalDirectHeadEnabled")) setExperimentalDirectHeadEnabled (v.getProperty ("experimentalDirectHeadEnabled"));

    if (v.hasProperty ("tailMode"))
        setTailMode(static_cast<TailMode>(juce::jlimit(static_cast<int>(TailMode::AirAbsorption),
                                   static_cast<int>(TailMode::Bypass),
                                                       static_cast<int>(v.getProperty("tailMode")))));

    if (v.hasProperty ("tailStartSec")) setTailStartSec (static_cast<float>(v.getProperty("tailStartSec")));
    if (v.hasProperty ("tailStrength")) setTailStrength (static_cast<float>(v.getProperty("tailStrength")));
    if (v.hasProperty ("tailL1L2Multiplier")) setTailL1L2Multiplier (static_cast<int>(v.getProperty("tailL1L2Multiplier")));

    if (v.hasProperty ("targetUpgradeFFTSize")) setTargetUpgradeFFTSize (static_cast<int>(v.getProperty("targetUpgradeFFTSize")));
    if (v.hasProperty ("enableProgressiveUpgrade")) setEnableProgressiveUpgrade (static_cast<bool>(v.getProperty("enableProgressiveUpgrade")));
    if (v.hasProperty ("maxCacheEntries")) setMaxCacheEntries (static_cast<size_t>(static_cast<int>(v.getProperty("maxCacheEntries"))));

    // ★ work92 A-1 (big 1-1): NUC フィルターモードの復元。
    //   両プロパティ揃って存在するときのみ適用（旧セッション後方互換: 不在時は現状維持）。
    //   範囲正規化はここで 1 箇所のみ実施（tailMode と同一の idiom）。
    //   実測: setNUCFilterModes() 自体はクランプを持たず、jlimit は AudioEngine.Snapshot.cpp:194-199
    //   （snapshot 同期経路）にあるため、ValueTree 経路の正規化点を本関数に固定する。
    if (v.hasProperty ("nucHCMode") && v.hasProperty ("nucLCMode"))
        setNUCFilterModes (static_cast<convo::HCMode>(juce::jlimit(static_cast<int>(convo::HCMode::Sharp),
                                                                  static_cast<int>(convo::HCMode::Soft),
                                                                  static_cast<int>(v.getProperty("nucHCMode")))),
                           static_cast<convo::LCMode>(juce::jlimit(static_cast<int>(convo::LCMode::Natural),
                                                                  static_cast<int>(convo::LCMode::Soft),
                                                                  static_cast<int>(v.getProperty("nucLCMode")))));

    if (v.hasProperty ("irPath"))
    {
        juce::File fileToLoad;
        juce::String path = v.getProperty ("irPath").toString();
        if (path.isNotEmpty())
        {
            juce::File f (path);
            if (f.existsAsFile())
            {
                const juce::ScopedLock sl(irFileLock);
                if (f != currentIrFile)
                    fileToLoad = f;
            }
            else
            {
                setLastError("IR not found: " + f.getFileName());
                postCoalescedChangeNotification();
            }
        }

        if (fileToLoad.existsAsFile())
            loadIR(fileToLoad);
    }
}

void ConvolverProcessor::shareConvolutionEngineFrom(const ConvolverProcessor& other)
{
    struct GlobalGuard {
        const ConvolverProcessor& cp;
        GlobalGuard(const ConvolverProcessor& cp_) : cp(cp_) { cp.enterGlobalReader(2); }
        ~GlobalGuard() { cp.exitGlobalReader(2); }
    } guard(other);

    auto* otherConv = other.loadActiveEngine(std::memory_order_acquire); // acquire: other.exchangeActiveEngine acq_rel と HB
    if (otherConv == nullptr)
        return;

    auto* clonedConv = otherConv->clone();
    if (clonedConv == nullptr)
        return;

    const uint64_t retireEpoch = (getRcuProvider() != nullptr) ? getRcuProvider()->snapshotRcuEpoch() : 1;
    auto* oldConv = exchangeActiveEngine(clonedConv, std::memory_order_acq_rel); // acq_rel: acquire で旧 engine 取得; release で新 engine 公開
    if (oldConv)
        retireStereoConvolver(oldConv, retireEpoch);

    // ★ P0-7 (C-09): 読み出しは関数先頭の GlobalGuard(other)（index 2）が保護している。
    //   ここで読んだスナップショットは guard の外で使わない（コピーを作るだけ）。
    // ★ P0-7 残存課題: 自インスタンスの Writer を直列化してから exchange する。
    {
        const LatencyCacheWriterGuard writerGuard(latencyCacheWriterBusy_);
        auto* otherSnap = convo::consumeAtomic(other.cachedLatency, std::memory_order_acquire); // acquire: other.updateLatencyCache の exchangeAtomic acq_rel と HB
        auto* newSnap = otherSnap ? new LatencySnapshot(*otherSnap) : new LatencySnapshot();
        // ★ P0-7 残存課題: 公開中の snapshot は laneNext==nullptr が不変条件。
        //   コピーで持ち込まないよう明示的に切る（防御）。
        if (newSnap != nullptr)
            newSnap->laneNext = nullptr;
        auto* oldSnap = convo::exchangeAtomic(cachedLatency, newSnap, std::memory_order_acq_rel); // acq_rel: acquire で旧 snapshot 取得; release で新 snapshot 公開
        // ★ P0-7 (C-09): 旧スナップショットは即時 delete しない（Reader が load 済みの
        //   ポインタを逆参照する窓がある）。deferred delete で epoch 保護の下に置く。
        if (oldSnap != nullptr)
            this->retireLatencySnapshot(oldSnap);
    }

    convo::publishAtomic(irLength, convo::consumeAtomic(other.irLength, std::memory_order_acquire), std::memory_order_release); // acquire: other.applyBuildSnapshot の publishAtomic release と HB; release: captureBuildSnapshot の acquire と HB
    convo::publishAtomic(uiAlgorithmLatencySamples, convo::consumeAtomic(other.uiAlgorithmLatencySamples, std::memory_order_acquire), std::memory_order_release); // acquire: other.refreshLatency の publishAtomic release と HB; release: UI の acquire と HB
    convo::publishAtomic(uiIrPeakLatencySamples, convo::consumeAtomic(other.uiIrPeakLatencySamples, std::memory_order_acquire), std::memory_order_release); // acquire: other.refreshLatency の publishAtomic release と HB; release: UI の acquire と HB
    convo::publishAtomic(uiTotalLatencySamples, convo::consumeAtomic(other.uiTotalLatencySamples, std::memory_order_acquire), std::memory_order_release); // acquire: other.refreshLatency の publishAtomic release と HB; release: UI の acquire と HB
    convo::publishAtomic(uiDirectHeadActive, convo::consumeAtomic(other.uiDirectHeadActive, std::memory_order_acquire), std::memory_order_release); // acquire: other.refreshLatency の publishAtomic release と HB; release: UI の acquire と HB
    requestHostDisplayUpdate();
}

[[nodiscard]] ConvolverProcessor::IRLoadPreview ConvolverProcessor::analyzeImpulseResponseFile(const juce::File& irFile, double processingSampleRate)
{
    IRLoadPreview preview;
    preview.recommendedMaxSec = IR_LENGTH_MAX_SEC;
    preview.hardMaxSec = getMaximumAllowedIRLengthSecForSampleRate(processingSampleRate);

    // ★ WORK102-PREV-01 (FC-3): 本関数が preview 経路で唯一の no-throw 境界である。
    //   JUCE ThreadPool::runNextJob は job の例外を catch(...) で握り潰して後続の
    //   callAsync（completion）を実行させない（juce_ThreadPool.cpp:387-394）ため、
    //   ここですべての例外を IRLoadPreview.errorMessage に変換し、caller（worker lambda）
    //   が必ず preview を受け取れるようにする。文言は main loader performLoad
    //   （LoaderThread.cpp:129-143）の失敗語彙に整合させる。UI 側
    //   （startAsyncIRLoadPreview / finishAsyncIRLoadPreview / requestId 機構）は本 work
    //   で変更しない。
    try
    {
        juce::AudioBuffer<double> loadedIR;
        double loadedSampleRate = 0.0;
        if (!loadImpulseResponsePreviewFile(irFile, loadedIR, loadedSampleRate, preview.errorMessage))
            return preview;

        const auto neverCancel = []() { return false; };

        if (loadedIR.getNumSamples() > 0)
        {
            const int numSamples = loadedIR.getNumSamples();
            const int numChannels = loadedIR.getNumChannels();
            const double threshold = 1.0e-15;
            int newLength = 0;

            if (numChannels > 0)
            {
                const double* ch0Ptr = loadedIR.getReadPointer(0);
                const double* ch1Ptr = (numChannels > 1) ? loadedIR.getReadPointer(1) : nullptr;

                for (int j = numSamples - 1; j >= 0; --j)
                {
                    if (std::abs(ch0Ptr[j]) > threshold || (ch1Ptr && std::abs(ch1Ptr[j]) > threshold))
                    {
                        newLength = j + 1;
                        break;
                    }
                }
            }

            if (newLength < numSamples)
            {
                loadedIR.setSize(numChannels, juce::jmax(1, newLength), true);
                shrinkToFit(loadedIR);
            }
        }

        // ★ WORK102-PREV-01 (FC-4): FC-FORM-5 は **trim 後**の長さに対してのみ評価する（R2-D4）。
        //   raw fileLength で評価すると、無音テール付きファイルを「UI は実効長で受理するのに
        //   preview/loader が拒否する」回帰になる。resampler 構築（r8b getMaxOutLen の (int) 変換）
        //   より前でなければならない点は main loader（LoaderThread.cpp FC-INV-10）と同一契約。
        {
            const int64 trimmedLength = loadedIR.getNumSamples();
            if (!convo::irload::admitResampleOutput(trimmedLength, loadedSampleRate, processingSampleRate))
            {
                preview.errorMessage = convo::irload::diagnosticResampleLimit(trimmedLength,
                                                                             loadedSampleRate,
                                                                             processingSampleRate);
                return preview;
            }
        }

        if (loadedSampleRate > 0.0 && processingSampleRate > 0.0 && std::abs(loadedSampleRate - processingSampleRate) > 1e-6)
        {
            auto resampleOut = resampleIR(loadedIR, loadedSampleRate, processingSampleRate,
                                          r8b::fprLinearPhase, neverCancel);
            if (resampleOut.result != ResampleResult::Success ||
                resampleOut.buffer.getNumSamples() == 0)
            {
                preview.errorMessage = "Resampling failed (unknown error).";
                return preview;
            }

            loadedIR = std::move(resampleOut.buffer);
            loadedSampleRate = processingSampleRate;
        }

        if (loadedSampleRate > 0.0 && loadedIR.getNumSamples() > 0)
        {
            for (int ch = 0; ch < loadedIR.getNumChannels(); ++ch)
            {
                convo::UltraHighRateDCBlocker dcBlocker;
                dcBlocker.init(loadedSampleRate, 1.0);
                dcBlocker.process(loadedIR.getWritePointer(ch), loadedIR.getNumSamples());
            }
        }

        if (loadedIR.getNumSamples() > 0)
        {
            const int numSamples = loadedIR.getNumSamples();
            for (int ch = 0; ch < loadedIR.getNumChannels(); ++ch)
            {
                if (!applyAsymmetricTukey(loadedIR.getWritePointer(ch), numSamples))
                {
                    preview.errorMessage = "Failed to allocate Tukey window buffer (Out of Memory).";
                    return preview;
                }
            }
        }

        const int detectedSamples = estimateEffectiveIRLengthSamples(loadedIR, loadedSampleRate);
        preview.autoDetectedLengthSamples = detectedSamples;
        preview.autoDetectedLengthSec = (loadedSampleRate > 0.0)
                                      ? static_cast<float>(static_cast<double>(detectedSamples) / loadedSampleRate)
                                      : IR_LENGTH_DEFAULT_SEC;
        preview.exceedsRecommended = preview.autoDetectedLengthSec > preview.recommendedMaxSec;
        preview.exceedsHardLimit = preview.autoDetectedLengthSec > preview.hardMaxSec;
        preview.success = true;
        return preview;
    }
    catch (const std::bad_alloc&)
    {
        preview.errorMessage = "IR too large (Out of Memory)";
        juce::Logger::writeToLog("analyzeImpulseResponseFile: " + preview.errorMessage);
        return preview;
    }
    catch (const std::exception& e)
    {
        preview.errorMessage = "Error analyzing IR: " + juce::String(e.what());
        juce::Logger::writeToLog("analyzeImpulseResponseFile: " + preview.errorMessage);
        return preview;
    }
    catch (...)
    {
        preview.errorMessage = "Unknown error analyzing IR";
        juce::Logger::writeToLog("analyzeImpulseResponseFile: " + preview.errorMessage);
        return preview;
    }
}

[[nodiscard]] std::vector<float> ConvolverProcessor::getIRWaveform()
{
    const juce::ScopedLock sl(visualizationDataLock);
    return irWaveform;
}

[[nodiscard]] std::vector<float> ConvolverProcessor::getIRMagnitudeSpectrum()
{
    const juce::ScopedLock sl(visualizationDataLock);
    return irMagnitudeSpectrum;
}

[[nodiscard]] double ConvolverProcessor::getIRSpectrumSampleRate()
{
    const juce::ScopedLock sl(visualizationDataLock);
    return irSpectrumSampleRate;
}

void ConvolverProcessor::createWaveformSnapshot(const juce::AudioBuffer<double>& irBuffer)
{
    const juce::ScopedLock sl(visualizationDataLock);

    irWaveform.assign(WAVEFORM_POINTS, 0.0f);

    const int numSamples = irBuffer.getNumSamples();
    const int numChannels = irBuffer.getNumChannels();

    if (numSamples <= 0 || numChannels <= 0)
        return;

    const int samplesPerPoint = (std::max)(1, numSamples / WAVEFORM_POINTS);

    float maxAbs = 0.0f;

    for (int i = 0; i < WAVEFORM_POINTS; ++i)
    {
        float peak = 0.0f;
        int startSample = i * samplesPerPoint;
        int endSample = (std::min)(numSamples, startSample + samplesPerPoint);

        for (int ch = 0; ch < numChannels; ++ch)
            for (int j = startSample; j < endSample; ++j)
                peak = (std::max)(peak, static_cast<float>(std::abs(irBuffer.getReadPointer(ch)[j])));

        irWaveform[i] = peak;
        maxAbs = (std::max)(maxAbs, peak);
    }

    if (maxAbs > 0.0f)
        for (float& val : irWaveform) val /= maxAbs;
}

void ConvolverProcessor::createFrequencyResponseSnapshot(const juce::AudioBuffer<double>& irBuffer, double sampleRate)
{
    const juce::ScopedLock sl(visualizationDataLock);

    irSpectrumSampleRate = sampleRate;
    irMagnitudeSpectrum.clear();

    const int numSamples = irBuffer.getNumSamples();
    if (numSamples <= 0 || irBuffer.getNumChannels() < 1) return;

    int fftSize = juce::nextPowerOfTwo(numSamples);
    const int maxFFTSize = 65536;
    if (fftSize > maxFFTSize) fftSize = maxFFTSize;
    if (fftSize < 512) fftSize = 512;

    if (cachedFFTBufferCapacity < fftSize * 2)
    {
        cachedFFTBuffer = convo::makeAlignedArray<float>(static_cast<size_t>(fftSize) * 2u);
        cachedFFTBufferCapacity = fftSize * 2;
    }

    juce::FloatVectorOperations::clear(cachedFFTBuffer.get(), fftSize * 2);

    const double* src = irBuffer.getReadPointer(0);
    const int copyLen = (std::min)(numSamples, fftSize);
    float* dst = cachedFFTBuffer.get();

    if (fftHandle.get() != nullptr && fftHandleSize != fftSize)
    {
        fftHandle.reset();
        fftHandleSize = 0;
    }

    if (fftHandle.get() == nullptr)
    {
        convo::ScopedDftiDescriptor localDfti;
        if (DftiCreateDescriptor(localDfti.put(), DFTI_SINGLE, DFTI_COMPLEX, 1, fftSize) != DFTI_NO_ERROR) return;
        if (DftiSetValue(localDfti.handle, DFTI_PLACEMENT, DFTI_INPLACE) != DFTI_NO_ERROR) return;
        if (DftiCommitDescriptor(localDfti.handle) != DFTI_NO_ERROR) return;
        fftHandle.reset(localDfti.release());
        fftHandleSize = fftSize;
    }

    for (int i = 0; i < copyLen; ++i) {
        dst[2 * i] = static_cast<float>(src[i]);
        dst[2 * i + 1] = 0.0f;
    }
    for (int i = copyLen; i < fftSize; ++i) {
        dst[2 * i] = 0.0f;
        dst[2 * i + 1] = 0.0f;
    }

    if (DftiComputeForward(fftHandle.get(), dst) != DFTI_NO_ERROR) return;

    const int numBins = fftSize / 2 + 1;
    float* magBuf = dst + fftSize + 16;
    vcAbs(numBins, reinterpret_cast<const MKL_Complex8*>(dst), magBuf);
    std::memcpy(dst, magBuf, numBins * sizeof(float));

    if (cachedMagnitudeBufferCapacity < numBins)
    {
        cachedLinearMagsBuffer = convo::makeAlignedArray<float>(static_cast<size_t>(numBins));
        cachedSmoothedMagsBuffer = convo::makeAlignedArray<float>(static_cast<size_t>(numBins));
        if (!cachedLinearMagsBuffer || !cachedSmoothedMagsBuffer)
        {
            cachedMagnitudeBufferCapacity = 0;
            return;
        }
        cachedMagnitudeBufferCapacity = numBins;
    }

    std::memcpy(cachedLinearMagsBuffer.get(), cachedFFTBuffer.get(), static_cast<size_t>(numBins) * sizeof(float));
    applySmoothing(cachedLinearMagsBuffer.get(), cachedSmoothedMagsBuffer.get(), numBins);

    irMagnitudeSpectrum.resize(numBins);

    for (int i = 0; i < numBins; ++i)
    {
        float mag = cachedSmoothedMagsBuffer[i];
        irMagnitudeSpectrum[i] = (mag > 1e-9f) ? juce::Decibels::gainToDecibels(mag) : -100.0f;
    }
}

[[nodiscard]] ConvolverProcessor::LatencyBreakdown ConvolverProcessor::getLatencyBreakdown() const
{
    struct GlobalGuard {
        const ConvolverProcessor& cp;
        GlobalGuard(const ConvolverProcessor& cp_) : cp(cp_) { cp.enterGlobalReader(2); }
        ~GlobalGuard() { cp.exitGlobalReader(2); }
    } guard(*this);

    LatencyBreakdown breakdown;
    if (auto* conv = loadActiveEngine(std::memory_order_acquire)) // acquire: exchangeActiveEngine acq_rel と HB
    {
        const bool directHeadActive = conv->storedDirectHeadEnabled;
        breakdown.directHeadActive = directHeadActive;
        breakdown.algorithmLatencySamples = directHeadActive ? 0 : juce::jmax(0, conv->latency);
        breakdown.irPeakLatencySamples = juce::jmax(0, conv->irLatency);
        breakdown.totalLatencySamples = juce::jmax(0,
            breakdown.algorithmLatencySamples + breakdown.irPeakLatencySamples);

        if (breakdown.algorithmLatencySamples == 0 &&
            breakdown.irPeakLatencySamples == 0 &&
            breakdown.totalLatencySamples == 0)
        {
            const int snapTotal = convo::consumeAtomic(uiTotalLatencySamples, std::memory_order_acquire); // acquire: refreshLatency の publishAtomic release と HB
            if (snapTotal > 0)
            {
                breakdown.algorithmLatencySamples = convo::consumeAtomic(uiAlgorithmLatencySamples, std::memory_order_acquire); // acquire: refreshLatency の publishAtomic release と HB
                breakdown.irPeakLatencySamples = convo::consumeAtomic(uiIrPeakLatencySamples, std::memory_order_acquire); // acquire: refreshLatency の publishAtomic release と HB
                breakdown.totalLatencySamples = snapTotal;
                breakdown.directHeadActive = convo::consumeAtomic(uiDirectHeadActive, std::memory_order_acquire); // acquire: refreshLatency の publishAtomic release と HB
            }
        }
    }

    if (breakdown.algorithmLatencySamples == 0 &&
        breakdown.irPeakLatencySamples == 0 &&
        breakdown.totalLatencySamples == 0)
    {
        const int snapTotal = convo::consumeAtomic(uiTotalLatencySamples, std::memory_order_acquire); // acquire: refreshLatency の publishAtomic release と HB
        if (snapTotal > 0)
        {
            breakdown.algorithmLatencySamples = convo::consumeAtomic(uiAlgorithmLatencySamples, std::memory_order_acquire); // acquire: refreshLatency の publishAtomic release と HB
            breakdown.irPeakLatencySamples = convo::consumeAtomic(uiIrPeakLatencySamples, std::memory_order_acquire); // acquire: refreshLatency の publishAtomic release と HB
            breakdown.totalLatencySamples = snapTotal;
            breakdown.directHeadActive = convo::consumeAtomic(uiDirectHeadActive, std::memory_order_acquire); // acquire: refreshLatency の publishAtomic release と HB
        }
    }

    return breakdown;
}

[[nodiscard]] int ConvolverProcessor::getLatencySamples() const
{
    // ★ P0-7 (C-09): 旧スナップショットの解放は deferred。Reader は guard で参加し、
    //   自分の epoch が reclaimer の minReaderEpoch に反映される間だけポインタを使う。
    LatencyReaderGuard guard(*this);
    auto snap = convo::consumeAtomic(cachedLatency, std::memory_order_acquire); // acquire: updateLatencyCache の exchangeAtomic acq_rel と HB
    return snap ? snap->totalLatencySamples : 0;
}

[[nodiscard]] int ConvolverProcessor::getTotalLatencySamples() const
{
    // ★ P0-7 (C-09): getLatencySamples と同じ契約（deferred delete + reader guard）。
    LatencyReaderGuard guard(*this);
    auto snap = convo::consumeAtomic(cachedLatency, std::memory_order_acquire); // acquire: updateLatencyCache の exchangeAtomic acq_rel と HB
    return snap ? snap->totalLatencySamples : 0;
}

void ConvolverProcessor::updateLatencyCache() noexcept
{
    // ★ P0-7 残存課題: まず直列化する。coalescing の読出しが Writer の
    //   exchange と並行すると、読んだ直後に'ref'が退役・解放され得る。
    const LatencyCacheWriterGuard writerGuard(latencyCacheWriterBusy_);

    LatencySnapshot snap;
    const auto breakdown = getLatencyBreakdown();
    snap.algorithmLatencySamples = breakdown.algorithmLatencySamples;
    snap.irPeakLatencySamples = breakdown.irPeakLatencySamples;
    snap.totalLatencySamples = breakdown.totalLatencySamples;
    snap.hasParallelDryPath = breakdown.directHeadActive;

    // ★ P0-7 (C-09): 内容が変わらないときは交換しない。
    //   refreshLatency は IR ロードや rebuild のたびに呼ばれるため、毎回新しい
    //   snapshot を作ると retire キューに不要な entry が積まれ、retire 圧力を
    //   押し上げる（テスト用 throttle と干渉する）。同一内容なら交換を省く。
    // ★ P0-7 残存課題: 読出しは Reader guard でも保護する。Writer 直列化に
    //   依存せず、retire 済みポインタの逆参照を排除する（防御の二重化）。
    bool unchanged = false;
    {
        LatencyReaderGuard guard(*this);
        auto* current = convo::consumeAtomic(cachedLatency, std::memory_order_acquire);
        unchanged = current != nullptr
                    && current->algorithmLatencySamples == snap.algorithmLatencySamples
                    && current->irPeakLatencySamples == snap.irPeakLatencySamples
                    && current->totalLatencySamples == snap.totalLatencySamples
                    && current->hasParallelDryPath == snap.hasParallelDryPath;
    }
    if (unchanged)
        return;

    // ★ P0-7 残存課題: noexcept 内の new で std::bad_alloc が外へ出ると terminate
    //   する。確保失敗時は今回の更新を諦め、旧 snapshot を維持する（次の
    //   refreshLatency で再試行される）。
    auto* newSnap = new (std::nothrow) LatencySnapshot(snap);
    if (newSnap == nullptr)
        return;

    auto* oldSnap = convo::exchangeAtomic(cachedLatency, newSnap, std::memory_order_acq_rel); // acq_rel: acquire で旧 snapshot 取得; release で新 snapshot 公開
    // ★ P0-7 (C-09): 旧スナップショットは即時 delete しない。
    //   getLatencySamples / getTotalLatencySamples / requestHostDisplayUpdate の
    //   callAsync が load 済みのポインタを逆参照する間に解放すると UAF になる。
    if (oldSnap != nullptr)
        retireLatencySnapshot(oldSnap);
}

void ConvolverProcessor::flushRetainedLatencySnapshots() const noexcept
{
    if (auto* provider = getRcuProvider(); provider != nullptr)
    {
        (void) latencyRetireLane_.flush([provider](LatencySnapshot* p) noexcept
        {
            const auto result = provider->enqueueDeferredDeleteNonRtWithResult(
                p, [](void* q) { delete static_cast<LatencySnapshot*>(q); });
            return result != convo::isr::RetireEnqueueResult::Shutdown
                && result != convo::isr::RetireEnqueueResult::QueueFull;
        });
    }
}

void ConvolverProcessor::retireLatencySnapshot(LatencySnapshot* snap) const noexcept
{
    if (snap == nullptr)
        return;

    // ★ P0-7 残存課題: provider がある場合だけ epoch 保護下の deferred delete に載せる。
    //   Reader は LatencyReaderGuard（enterGlobalReader）で参加しているため、
    //   enqueueDeferredDeleteNonRt が minReaderEpoch を見て安全になってから解放する。
    //   provider 不在（単一スレッド構成）では並行 Reader が存在しないため即時破棄する。
    if (auto* provider = getRcuProvider(); provider != nullptr)
    {
        // ★ P0-7 残存課題: 戻り値を必ず判定する。false（QueueFull / Shutdown）は
        //   「所有権は呼出し側に残る」の契約なので、即時 delete せずレーンに保持し、
        //   次の retire で再試行する。レーンは無制限（侵入型）なので容量超過で
        //   所有権を失わない。二重登録は exchange の一意性と offer の直列化で防ぐ。
        (void) latencyRetireLane_.offer(snap, [provider](LatencySnapshot* p) noexcept
        {
            const auto result = provider->enqueueDeferredDeleteNonRtWithResult(
                p, [](void* q) { delete static_cast<LatencySnapshot*>(q); });
            return result != convo::isr::RetireEnqueueResult::Shutdown
                && result != convo::isr::RetireEnqueueResult::QueueFull;
        });
        return;
    }

    delete snap;
}

void ConvolverProcessor::requestHostDisplayUpdate()
{
    // ★ P0-7 (C-09): Reader guard は load とスカラー取り出しの間だけ保持する
    //   （callAsync の登録中に reader を滞留させない）。
    int total = 0;
    {
        LatencyReaderGuard guard(*this);
        auto snap = convo::consumeAtomic(cachedLatency, std::memory_order_acquire); // acquire: updateLatencyCache の exchangeAtomic acq_rel と HB
        total = snap ? snap->totalLatencySamples : 0;
    }

    auto state = latencyUiState_;   // shared_ptr のコピー（owner は保持しない）

    if (state == nullptr)
        return;

    // ★ P0-7 残存課題: pending 中の更新を捨てない。request() は「最新値の記録」と
    //   「通知予約の獲得」を分離し、既に予約済みなら 0 を返す。予約済みの
    //   consumer が complete() で最新値（total2）を読み直すため、total1 の
    //   lambda が後から走っても最新値が通知される。
    auto ticket = state->notifier().request(total);
    if (ticket == convo::LatencyDisplayNotifier::kNoTicket)
        return;

    // ★ 予約獲得ごとに 1 回だけ consumer を登録する。callAsync が失敗した場合は
    //   cancelPending(ticket) が「自分が獲得した予約」だけを解放し、
    //   未通知が残っていれば新しい ticket を返す（lost update を残さない）。
    //   連続失敗はシャットダウン中にしか起きないため、有限回で打ち切って
    //   abandonNotifications() により「通知しない」を明示的な終端にする
    //   （未通知のまま放置しない）。
    constexpr int kMaxQueueAttempts = 4;
    for (int attempt = 0; attempt < kMaxQueueAttempts; ++attempt)
    {
        // ★ C-09 追加残存課題: lambda は owner の弱参照を使わない。
        //   JUCE の弱参照はスレッドセーフではなく、owner 読み出しと破棄側の
        //   クリアが別スレッドで並行すると同期保証が無い。
        //   lambda が保持するのは shared state だけで、owner へは state の
        //   mutex 越しにだけ触る（detachOwner が実行中 callback の完了を待つ）。
        //   値は登録前に guard 内で取得済みで、lambda は Engine へ再入場しない。
        const bool queued = juce::MessageManager::callAsync([state]
        {
            (void) state->consumeIfAttached(
                [](ConvolverProcessor* self, convo::LatencyDisplayNotifier& notifier) noexcept
                {
                    if (notifier.complete())
                        self->postCoalescedChangeNotification();
                });
        });

        if (queued)
            return;

        ticket = state->notifier().cancelPending(ticket);
        if (ticket == convo::LatencyDisplayNotifier::kNoTicket)
            return;   // 未通知は無い、他者の予約が責任を持つ、または自分の予約ではない
    }

    // 再試行を使い切った（MessageManager が終了中）。この値は通知しない。
    state->notifier().abandonNotifications();
}

void ConvolverProcessor::setPhaseMode(PhaseMode mode)
{
    const int newMode = static_cast<int>(mode);
    int oldMode;
    {
        const juce::ScopedLock lock(pendingOverrideLock);
        oldMode = pendingOverride.phaseMode;
    }
    if (oldMode != newMode)
    {
        // Pending override に値を記録（snapshot ベースのデータフロー）
        {
            const juce::ScopedLock lock(pendingOverrideLock);
            pendingOverride.phaseMode = newMode;
        }
        postCoalescedChangeNotification();
    }
}

[[nodiscard]] ConvolverProcessor::PhaseMode ConvolverProcessor::getPhaseMode() const
{
    const BuildSnapshot snapshot = captureBuildSnapshot();
    const int mode = juce::jlimit(static_cast<int>(PhaseMode::AsIs),
                                  static_cast<int>(PhaseMode::Minimum),
                                  snapshot.phaseMode);
    return static_cast<PhaseMode>(mode);
}

void ConvolverProcessor::setUseMinPhase(bool shouldUseMinPhase)
{
    setPhaseMode(shouldUseMinPhase ? PhaseMode::Minimum : PhaseMode::AsIs);
}

void ConvolverProcessor::setNUCFilterModes(convo::HCMode hcMode, convo::LCMode lcMode)
{
    const int newHC = static_cast<int>(hcMode);
    const int newLC = static_cast<int>(lcMode);

    int oldHC, oldLC;
    {
        const juce::ScopedLock lock(pendingOverrideLock);
        oldHC = pendingOverride.nucHCMode;
        oldLC = pendingOverride.nucLCMode;
    }

    const bool changed = (oldHC != newHC) || (oldLC != newLC);

    if (changed)
    {
        {
            const juce::ScopedLock lock(pendingOverrideLock);
            pendingOverride.nucHCMode = newHC;
            pendingOverride.nucLCMode = newLC;
        }
        postCoalescedChangeNotification();
    }
}

[[nodiscard]] uint64_t ConvolverProcessor::getStructuralHash() const noexcept
{
    uint64_t hash = 0x9e3779b97f4a7c15ULL;
    const BuildSnapshot snapshot = captureBuildSnapshot();

    auto hashCombine = [&hash](uint64_t value) {
        hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    };

    hashCombine(convo::consumeAtomic(activeCacheKey, std::memory_order_acquire)); // acquire: applyComputedIR/applyNewState の publishAtomic release と HB
    hashCombine(static_cast<uint64_t>(convo::consumeAtomic(irLength, std::memory_order_acquire))); // acquire: applyBuildSnapshot/applyComputedIR の publishAtomic release と HB
    hashCombine(static_cast<uint64_t>(juce::jlimit(static_cast<int>(PhaseMode::AsIs),
                                                   static_cast<int>(PhaseMode::Minimum),
                                                   snapshot.phaseMode)));

    auto floatBits = [](float f) -> uint32_t {
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        return bits;
    };
    hashCombine(floatBits(snapshot.mixedTransitionStartHz));
    hashCombine(floatBits(snapshot.mixedTransitionEndHz));

    hashCombine(snapshot.experimentalDirectHeadEnabled ? 1ULL : 0ULL);
    // [WORK113-13 Phase 1] nucHCMode/nucLCMode を structural hash から除外。
    //   根拠: doc/work113/filter_application_implementation_plan_20260918.md §6 / §10
    //   HC/LC の単一 Authority は conv 出力段の OutputFilter ① へ移行し、IR は mode 非依存になる。
    //   よって mode 変更は IR の structural change ではない（rebuild / crossfade を要求しない）。
    //   受入: hash 除外後、mode 変更で REBUILD_TELEMETRY が発行されないこと（0 回）。
    hashCombine(static_cast<uint64_t>(snapshot.tailMode));
    hashCombine(floatBits(snapshot.tailStartSec));
    hashCombine(floatBits(snapshot.tailStrength));
    hashCombine(static_cast<uint64_t>(snapshot.tailL1L2Multiplier));

    return hash;
}

[[nodiscard]] uint64_t ConvolverProcessor::getActiveCacheKey() const noexcept
{
    return convo::consumeAtomic(activeCacheKey, std::memory_order_acquire); // acquire: applyComputedIR/applyNewState の publishAtomic release と HB
}

[[nodiscard]] int ConvolverProcessor::getActiveCacheFFTSize() const noexcept
{
    return convo::consumeAtomic(activeCacheFFTSize, std::memory_order_acquire); // acquire: applyComputedIR/applyNewState の publishAtomic release と HB
}

[[nodiscard]] int ConvolverProcessor::getNUCHCMode() const noexcept
{
    const BuildSnapshot snapshot = captureBuildSnapshot();
    return snapshot.nucHCMode;
}

[[nodiscard]] int ConvolverProcessor::getNUCLCMode() const noexcept
{
    const BuildSnapshot snapshot = captureBuildSnapshot();
    return snapshot.nucLCMode;
}

void ConvolverProcessor::setResamplingPhaseMode(ResamplingPhaseMode mode)
{
    bool changed = false;
    {
        const juce::ScopedLock lock(pendingOverrideLock);
        const int newMode = static_cast<int>(mode);
        changed = (pendingOverride.resamplingPhaseMode != newMode);
        pendingOverride.resamplingPhaseMode = newMode;
    }
    if (changed)
        postCoalescedChangeNotification();
}

[[nodiscard]] ConvolverProcessor::ResamplingPhaseMode ConvolverProcessor::getResamplingPhaseMode() const
{
    const BuildSnapshot snapshot = captureBuildSnapshot();
    const int mode = juce::jlimit(static_cast<int>(ResamplingPhaseMode::Linear),
                                  static_cast<int>(ResamplingPhaseMode::Minimum),
                                  snapshot.resamplingPhaseMode);
    return static_cast<ResamplingPhaseMode>(mode);
}

[[nodiscard]] bool ConvolverProcessor::getExperimentalDirectHeadEnabled() const
{
    const BuildSnapshot snapshot = captureBuildSnapshot();
    return snapshot.experimentalDirectHeadEnabled;
}

[[nodiscard]] float ConvolverProcessor::getMaximumAllowedIRLengthSecForSampleRate(double sampleRate)
{
    if (sampleRate <= 0.0)
        return IR_LENGTH_MAX_SEC;

    return static_cast<float>(static_cast<double>(MAX_IR_LATENCY) / sampleRate);
}

[[nodiscard]] float ConvolverProcessor::getMaximumAllowedIRLengthSec(double sampleRate) const
{
    const double sr = (sampleRate > 0.0)
                    ? sampleRate
                    : convo::consumeAtomic(currentSampleRate, std::memory_order_acquire); // acquire: prepareToPlay/applyNewState の publishAtomic release と HB

    return getMaximumAllowedIRLengthSecForSampleRate(sr);
}

int ConvolverProcessor::computeTargetIRLength(double sampleRate, int originalLength) const
{
    juce::ignoreUnused(originalLength);
    const double targetIRTimeSec = [this]() -> double {
        const juce::ScopedLock lock(pendingOverrideLock);
        return static_cast<double>(pendingOverride.targetIRLengthSec);
    }();
    static constexpr int kMaxIRCap = MAX_IR_LATENCY;

    int target = static_cast<int>(sampleRate * targetIRTimeSec);

    if (target > kMaxIRCap)
    {
        // ★ SR-01 (C-3): cap 発動の可視化（契約凍結 2026-09-14）。従来は無音の fade trim だった。
        //   到達経路: pendingOverride が hardMax(sr) 未反映の状態で確定したケースのみ
        //   （典型: 未 prepare =currentSampleRate 0 の setState 復元後に高 SR で prepare/load）。
        //   本関数は LoaderThread / rebuild（NonRT）専用。戻り値・呼び出し契約は不変。
        juce::Logger::writeToLog("[SR-01] IR length request " + juce::String(targetIRTimeSec, 3)
            + " s @ " + juce::String(sampleRate, 1) + " Hz exceeds MAX_IR_LATENCY ("
            + juce::String(kMaxIRCap) + " samples); tail trimmed to hard max");
    }

    target = (std::min)(target, kMaxIRCap);
    target = (std::max)(target, 1);

    return target;
}

void ConvolverProcessor::debugCheckAtomicLockFree() const
{
   #if JUCE_DEBUG
    if (!std::atomic<LatencySnapshot>{}.is_lock_free())
    {
        DBG("[ConvolverProcessor] std::atomic<LatencySnapshot> is not lock-free on this build; continuing with implementation-provided atomic semantics.");
    }
   #endif
}

void ConvolverProcessor::forceCleanup()
{
    if (rebuildJob)
    {
        rebuildJob->reset();
        rebuildJob.reset();
    }

    std::deque<std::unique_ptr<LoaderThread>> loadersToDelete;
    loadersToDelete.swap(loaderTrashBin);
    if (activeLoader)
        loadersToDelete.push_back(std::move(activeLoader));

    for (auto& loader : loadersToDelete)
    {
        if (loader)
        {
            loader->stopThread(500);
        }
    }
    loadersToDelete.clear();
}

ConvolverProcessor::StateSwapOutcome
ConvolverProcessor::updateConvolverState(convo::ConvolverState* newState)
{
    JUCE_ASSERT_MESSAGE_THREAD;
    jassert(newState != nullptr);
    if (!newState) return StateSwapOutcome::StaleGeneration;

    // CAS for writerActive: false→true の遷移を排他的に保証
    // （compareExchangeAtomic により、Release ビルドでも二重取得を防止）
    bool expected = false;
    if (!convo::compareExchangeAtomic(writerActive, expected, true,
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire))
    {
        // ロック取得失敗 — 別のライターが進行中。世代IDをログに記録して安全に廃棄。
        // 現行設計では、GenerationManager による世代チェックを通過した newState を
        // 廃棄しても問題ない（先着のライターがより新しい状態を swap 済み）。
        juce::Logger::writeToLog("[ConvolverProcessor] updateConvolverState: writerActive contention, "
            "discarding state gen=" + juce::String((int)newState->generationId));
        std::unique_ptr<convo::ConvolverState> discard{newState};
        return StateSwapOutcome::WriterBusy;
    }

    if (!convolverStateGeneration.isCurrentGeneration(newState->generationId))
    {
        juce::Logger::writeToLog("ConvolverProcessor::updateConvolverState: stale generation, discarding state (gen="
            + juce::String((int)newState->generationId) + ")");
        std::unique_ptr<convo::ConvolverState> owned{newState}; // RAII delete (stale discard)
        convo::publishAtomic(writerActive, false, std::memory_order_release); // release: writerActive=false 公開
        return StateSwapOutcome::StaleGeneration;
    }

    rcuSwapper.swap(newState);
    convo::publishAtomic(convolverState, newState, std::memory_order_release); // release: convolverState 公開
    // [work21 P1-15/Phase-D] Router経由でepoch進捗. provider必須.
    if (auto* provider = getRcuProvider())
        provider->advanceRetireEpoch();
    else
        jassertfalse; // provider must be set before state update

    convo::publishAtomic(writerActive, false, std::memory_order_release); // release: writerActive=false 公開
    return StateSwapOutcome::Swapped;
}

ConvolverProcessor::StateSwapOutcome
ConvolverProcessor::updateConvolverState(std::unique_ptr<convo::ConvolverState> newState)
{
    return updateConvolverState(newState.release());
}

#endif // CONVOPEQ_ENABLE_CONVOLVER_SPLIT_STATE_UI
