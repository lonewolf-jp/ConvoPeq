//============================================================================
#pragma once
// ConvolverProcessor.h  ── v0.3 (JUCE 8.0.12対応 / MKL NUC 統合)
//
// FFTベースコンボリューションプロセッサー
//
// ■ 信号処理フロー:
//   Input → [Convolver <-> EQ] → Output
//
// ■ 用途:
//   - ルームリバーブ（ホール、スタジオ等の空間シミュレーション）
//   - スピーカーキャビネット/マイク特性の畳み込み
//   - 位相補正/周波数特性補正
//
// ■ スレッド安全設計:
//   - loadImpulseResponse(): Message Thread で実行。バックグラウンドスレッドで読み込みを行い、完了後に atomic に差し替えます (RCU)。ロード中も音切れなく古いIRで処理を継続します。
//   - process(): Audio Thread で実行。MKLNonUniformConvolver を使用してパーティション分割畳み込みを行います。
//   - パラメータ: std::atomic でスレッドセーフ。Audio Thread内でのメモリ確保やIR再ロードは行いません。
//
// ■ エンジン:
//   Intel MKL Non-Uniform Partitioned Convolution (NUC) エンジンを使用します。
//============================================================================

#include <JuceHeader.h>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>
#include <array>

// ★ B-2: 診断 sink（非所有バンドル）。定義は AudioEngine.h。
struct DiagSink;
#include <functional>
#include <deque>
#include <map>
#include <cmath>
#include <optional>
#include "AlignedAllocation.h"
#include "MKLNonUniformConvolver.h"
#include "AllpassDesigner.h"
#include "IRConverter.h"
#include "InputBitDepthTransform.h"
#include "UltraHighRateDCBlocker.h"
#include "convolver/ConvolverProcessor.Internal.h"
#include "core/RCUReader.h"

// ── Phase 0: Epoch-based RCU 基盤ヘッダー ──
#include "GenerationManager.h"
#include "ConvolverState.h"
#include "DeferredFreeThread.h"
#include "core/ConvolverRuntimeCompatTypes.h"
#include "DeferredDeletionQueue.h"
#include "core/EpochDomain.h"
#include "core/RetainedRetireLane.h"
#include "core/LatencyDisplayNotifier.h"
#include "core/OwnerLease.h"
#include "DspNumericPolicy.h"
#include "DftiHandle.h"
#include "audioengine/AtomicAccess.h"

class AudioEngine;
namespace convo::isr { class RuntimeIntentCoordinator; }
class CacheManager;
class ProgressiveUpgradeThread;

#pragma warning(push) // C4324 suppression scope begin: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
#pragma warning(disable : 4324) // Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
class ConvolverProcessor : public juce::ChangeBroadcaster,
                           private juce::Timer
{
public:
    // BuildSnapshot: 同期/シリアライズ/ハッシュ用の輸送スナップショット。
    // authoritative source-of-truth は pendingOverride store。
    struct BuildSnapshot
    {
        // ---- Structural hash 対象（rebuild / crossfade 要否に影響）----
        float mix = 1.0f;
        bool bypassed = false;
        int phaseMode = static_cast<int>(PhaseMode::AsIs);
        int resamplingPhaseMode = static_cast<int>(ResamplingPhaseMode::Linear);
        float smoothingTimeSec = SMOOTHING_TIME_DEFAULT_SEC;
        float targetIRLengthSec = IR_LENGTH_DEFAULT_SEC;
        float autoDetectedIRLengthSec = IR_LENGTH_DEFAULT_SEC;
        bool irLengthManualOverride = false;
        float mixedTransitionStartHz = MIXED_F1_DEFAULT_HZ;
        float mixedTransitionEndHz = MIXED_F2_DEFAULT_HZ;
        int rebuildDebounceMs = REBUILD_DEBOUNCE_DEFAULT_MS;
        bool experimentalDirectHeadEnabled = false;
        int tailMode = static_cast<int>(TailMode::LayerTailContouring);
        float tailStartSec = TAIL_START_DEFAULT_SEC;
        float tailStrength = TAIL_STRENGTH_DEFAULT;
        int tailL1L2Multiplier = TAIL_L1L2_MULT_DEFAULT;
        int targetUpgradeFFTSize = 0;
        bool enableProgressiveUpgrade = false;
        int maxCacheEntries = 0;

        // ---- Structural hash 非対象（同期/表示/復元用メタデータ）----
        juce::File irFile;
        juce::String irName;
        int irLength = 0;
        double currentIRScale = 1.0;

        // ---- Structural hash 対象（NUC フィルターモード）----
        int nucHCMode = static_cast<int>(convo::HCMode::Natural);
        int nucLCMode = static_cast<int>(convo::LCMode::Natural);

        // capture 時点のスナップショット整合確認用（比較/診断向け）
        std::uint64_t fingerprint = 0;
    };

    struct IRLoadPreview
    {
        bool success = false;
        juce::String errorMessage;
        float autoDetectedLengthSec = 1.0f;
        int autoDetectedLengthSamples = 0;
        float recommendedMaxSec = 3.0f;
        float hardMaxSec = 0.0f;
        bool exceedsRecommended = false;
        bool exceedsHardLimit = false;
    };

    enum class PhaseMode : int
    {
        AsIs = 0,
        Mixed = 1,
        Minimum = 2
    };

    // リサンプリング時の位相モード（r8brain CDSPResampler24IR 用）
    // Linear : 科学的に正確な線形位相（測定・ミキシング用途）
    // Minimum: アタック保持・自然な聴感（音楽用途）
    enum class ResamplingPhaseMode {
        Linear,   // デフォルト: 位相的に正確
        Minimum   // Minimum phase: トランジェント保持
    };

    enum class TailMode : int
    {
        AirAbsorption = 0,
        LayerTailContouring = 1,
        Bypass = 2
    };

    void setResamplingPhaseMode(ResamplingPhaseMode mode);
    [[nodiscard]] ResamplingPhaseMode getResamplingPhaseMode() const;

    // ★ work70 P1-c: liveCount 公開アクセサ（StereoConvolver が private nested type のため）
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    [[nodiscard]] static uint32_t getStereoLiveCount() noexcept {
        return StereoConvolver::liveCount.load(std::memory_order_relaxed);
    }

    // ★ D162-1R-B: 固定バッファの実ヒープサイズ（bytes）— DIAG 専用・NonRT からのみ呼ぶこと。
    //   prepareToPlay で確保される delay/dry/smoothing/oldDry/wet/fadeRamp の
    //   現在の capacity × sizeof(double) × ch を実測値として返す（推定値を含まない）。
    struct DiagFixedBufferFootprint
    {
        size_t delay = 0;       // delayBuffer[2] × DELAY_BUFFER_SIZE
        size_t dry = 0;         // dryBufferStorage[2] × MAX_BLOCK_SIZE
        size_t smoothing = 0;   // smoothingBufferStorage[2] × MAX_BLOCK_SIZE
        size_t oldDry = 0;      // oldDryBufferStorage[2] × MAX_BLOCK_SIZE
        size_t wet = 0;         // wetBufferStorage[2] × MAX_BLOCK_SIZE
        size_t fadeRamp = 0;    // delayFadeRampBuffer × MAX_BLOCK_SIZE
        [[nodiscard]] size_t total() const noexcept { return delay + dry + smoothing + oldDry + wet + fadeRamp; }
    };

    [[nodiscard]] DiagFixedBufferFootprint diagFixedBufferFootprint() const noexcept
    {
        DiagFixedBufferFootprint fp{};
        constexpr size_t sampleBytes = sizeof(double);
        if (delayBuffer[0].get() != nullptr) fp.delay = static_cast<size_t>(delayBufferCapacity) * sampleBytes * 2;
        if (dryBufferStorage[0].get() != nullptr) fp.dry = static_cast<size_t>(dryBufferCapacity) * sampleBytes * 2;
        if (smoothingBufferStorage[0].get() != nullptr) fp.smoothing = static_cast<size_t>(smoothingBufferCapacity) * sampleBytes * 2;
        if (oldDryBufferStorage[0].get() != nullptr) fp.oldDry = static_cast<size_t>(oldDryBufferCapacity) * sampleBytes * 2;
        if (wetBufferStorage[0].get() != nullptr) fp.wet = static_cast<size_t>(wetBufferCapacity) * sampleBytes * 2;
        if (delayFadeRampBuffer.get() != nullptr) fp.fadeRamp = static_cast<size_t>(delayFadeRampCapacity) * sampleBytes;
        return fp;
    }

    // ★ D162-1R-B: アクティブ StereoConvolver の NUC 実サイズ合計（MKL バッファ + IPP spec/work）
    //   と irData 実サイズを DIAG 専用で取得。既存所有権モデルを参照するのみ（新規テーブルなし）。
    //   呼び出しは NonRT（prepare 直後の同一スレッド or Message Thread）からのみ。
    //   engine 未構築時は 0 を返す。NUC の実サイズは NUC 側 diagFootprintBytes()（allocSizes 実測）。
    void diagActiveEngineFootprint(size_t& nucBytesInOut, size_t& ippBytesInOut, size_t& irDataBytesInOut) const noexcept
    {
        auto* engine = loadActiveEngine(std::memory_order_acquire);
        if (engine == nullptr)
            return;
        for (int i = 0; i < 2; ++i)
        {
            if (engine->nucConvolvers[i] != nullptr)
            {
                size_t persistent = 0, scratch = 0, ipp = 0;
                engine->nucConvolvers[i]->diagFootprintBytes(persistent, scratch, ipp);
                nucBytesInOut += persistent + scratch;
                ippBytesInOut += ipp;
            }
        }
        if (engine->irData[0] != nullptr)
            irDataBytesInOut += static_cast<size_t>(engine->irDataLength) * sizeof(double);
        if (engine->irData[1] != nullptr)
            irDataBytesInOut += static_cast<size_t>(engine->irDataLength) * sizeof(double);
    }
#endif

    class Listener
    {
    public:
        virtual ~Listener() = default;
        virtual void convolverParamsChanged(ConvolverProcessor* processor) = 0;
    };

    void addListener(Listener* listener) { listeners.add(listener); }
    void removeListener(Listener* listener) { listeners.remove(listener); }

    // 波形表示の解像度
    static constexpr int WAVEFORM_POINTS = 512;

    // IR処理定数
    static constexpr int MIN_PARTITION_SIZE = 256;
    static constexpr float IR_SILENCE_THRESHOLD = 1.0e-6f;
    static constexpr float MIX_MIN = 0.0f;
    static constexpr float MIX_MAX = 1.0f;
    static constexpr float SMOOTHING_TIME_MIN_SEC = 0.01f;   // 10ms
    static constexpr float SMOOTHING_TIME_MAX_SEC = 0.5f;    // 500ms
    static constexpr float SMOOTHING_TIME_DEFAULT_SEC = 0.1f; // 100ms
    // N1: バイパス切替の専用フェード時定数（利用者の smoothingTimeSec に依存させない）
    static constexpr double kBypassCrossfadeTimeSec = 0.020; // 20ms
    static constexpr float IR_LENGTH_MIN_SEC = 0.5f;
    static constexpr float IR_LENGTH_MAX_SEC = 3.0f;
    static constexpr float IR_LENGTH_DEFAULT_SEC = 1.0f;
    static constexpr float MIXED_F1_MIN_HZ = 100.0f;
    static constexpr float MIXED_F1_MAX_HZ = 400.0f;
    static constexpr float MIXED_F1_DEFAULT_HZ = 200.0f;
    static constexpr float MIXED_F2_MIN_HZ = 700.0f;
    static constexpr float MIXED_F2_MAX_HZ = 1300.0f;
    static constexpr float MIXED_F2_DEFAULT_HZ = 1000.0f;
    static constexpr int REBUILD_DEBOUNCE_MIN_MS = 10;
    static constexpr int REBUILD_DEBOUNCE_MAX_MS = 3000;
    static constexpr int REBUILD_DEBOUNCE_DEFAULT_MS = 20;
    static constexpr float TAIL_START_MIN_SEC = 0.01f;
    static constexpr float TAIL_START_MAX_SEC = 0.80f;
    static constexpr float TAIL_START_DEFAULT_SEC = 0.085f;
    static constexpr float TAIL_STRENGTH_MIN = 0.0f;
    static constexpr float TAIL_STRENGTH_MAX = 2.0f;
    static constexpr float TAIL_STRENGTH_DEFAULT = 1.0f;
    static constexpr int TAIL_L1L2_MULT_MIN = 2;
    static constexpr int TAIL_L1L2_MULT_MAX = 16;
    static constexpr int TAIL_L1L2_MULT_DEFAULT = 8;
    static constexpr float TAIL_EXTENDED_START_MIN_SEC = 0.12f;
    static constexpr float TAIL_EXTENDED_STRENGTH_MIN = 1.25f;
    static constexpr int TAIL_EXTENDED_L1L2_MULT_MIN = 12;

    // DelayLine用定数 (Audio Threadでのメモリ確保防止)
    // IRの最大長(kMaxIRCap)と最大ブロックサイズをカバーする値を設定
    // 3s @ 192kHz = 576000 samples. Next power of 2 is 1048576.
    static constexpr int MAX_IR_LATENCY = 2097152; // 2^21 (3.0s @ 384kHz = ~1.15M samples をカバー)
    // 最適なFFTパフォーマンスのために、この値は2の累乗である必要があります。
    // また、MIN_PARTITION_SIZE以上である必要があります。
    // MAX_PARTITION_SIZEもまた、maxBlockSize * oversamplingFactor以上である必要があります。
    static constexpr int MAX_BLOCK_SIZE = 524288;  // 65536 * 8 (Safe for 8x oversampling of max input block)
    static constexpr int MAX_TOTAL_DELAY = MAX_IR_LATENCY + MAX_BLOCK_SIZE;
    // リングバッファのラップアラウンドをビットマスクで高速化するため、2の累乗サイズを使用
    static constexpr int DELAY_BUFFER_SIZE = 4194304; // 2^22 (approx 4M samples > MAX_TOTAL_DELAY)
    static constexpr int DELAY_BUFFER_MASK = DELAY_BUFFER_SIZE - 1;
    static_assert((DELAY_BUFFER_SIZE & (DELAY_BUFFER_SIZE - 1)) == 0,
                  "DELAY_BUFFER_SIZE must be a power of 2 for bitmask optimization");
    static constexpr double CONVOLUTION_HEADROOM_GAIN = 1.0; // 0.0 dB (Unity Gain - Headroom is baked into IR)

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // ★ WORK113 変更1: 識別レジストリのインスタンス ID（DIAG 専用）。
    std::uint64_t diagInstanceId_ { 0 };
#endif

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // ★ WORK113 変更1: 識別レジストリ上のインスタンス ID（DIAG 専用・0 は未登録）。
    [[nodiscard]] std::uint64_t diagInstanceId() const noexcept { return diagInstanceId_; }
#endif

    ConvolverProcessor();
    ~ConvolverProcessor();

    void setRcuProvider(AudioEngine& engine) noexcept { rcuProvider = engine; }
    void setRetireCoordinator(convo::isr::RuntimeIntentCoordinator* coordinator) noexcept
    {
        rcuSwapper.setRetireCoordinator(coordinator);
    }

    // RCU リーダー (Audio Thread のみ)


    //----------------------------------------------------------
    // 準備（Audio Thread開始前）
    //----------------------------------------------------------
    void prepareToPlay(double sampleRate, int samplesPerBlock);
    void releaseResources();

    //----------------------------------------------------------
    // インパルス応答読み込み（Message Thread）
    //
    // 対応形式: WAV, AIFF, FLAC
    // @return true=読み込み開始成功（非同期）, false=開始失敗
    //----------------------------------------------------------
    bool loadImpulseResponse(const juce::File& irFile, bool optimizeForRealTime = false);
    void loadIR(const juce::File& irFile);
    // ★ WORK113 変更2 (DIAG): 診断 step の ID を保留要求に紐付ける。
    void loadIR(const juce::File& irFile, std::uint64_t diagRequestId);
    void loadIRImpl(const juce::File& irFile, std::uint64_t diagRequestId);
    void applyComputedIR(std::unique_ptr<ConvolverIRPayload> payload);
    // acquire: applyComputedIR の release と HB し、IR 適用時刻を取得。
    [[nodiscard]] int64_t getLastPreparedIRApplyTicks() const noexcept { return convo::consumeAtomic(lastPreparedIRApplyTicks, std::memory_order_acquire); } // acquire: applyComputedIR の release と HB
    void stopUpgradeThread();
    void startProgressiveUpgrade(const juce::File& file,
                                 double sampleRate,
                                 int currentFFTSize,
                                 uint64_t generation,
                                 uint64_t baseKey);

    void setTargetUpgradeFFTSize(int fftSize);
    [[nodiscard]] int getTargetUpgradeFFTSize() const;
    void setEnableProgressiveUpgrade(bool enable);
    [[nodiscard]] bool isProgressiveUpgradeEnabled() const;
    void setMaxCacheEntries(size_t maxEntries);
    [[nodiscard]] size_t getMaxCacheEntries() const;
    void clearCache();
    [[nodiscard]] bool isCacheEntrySafeToDelete(uint64_t cacheKey, int fftSize) const;

    // メイン処理（Audio Thread）
    //
    //----------------------------------------------------------
    // ★ B-2 (2026-11-01): 診断 sink は呼び出し側（DSPCore）が渡す。nullptr なら push しない。
    void process(juce::dsp::AudioBlock<double>& block, const DiagSink* sink = nullptr);

    //----------------------------------------------------------
    // バイパス制御
    //----------------------------------------------------------
    void setBypass(bool shouldBypass);
    [[nodiscard]] bool isBypassed() { const juce::ScopedLock lock(pendingOverrideLock); return pendingOverride.bypassed; }
    // acquire: LoaderThread/executeCommit の publishNewConvolverState release と HB し、有効な state を取得。
    [[nodiscard]] const convo::ConvolverState* getConvolverState() const { return convo::consumeAtomic(convolverState, std::memory_order_acquire); } // acquire: publishNewConvolverState の release と HB
    void enterStateReader(int readerIndex) const noexcept
    {
        rcuSwapper.enterReader(readerIndex);
    }
    void exitStateReader(int readerIndex) const noexcept
    {
        rcuSwapper.exitReader(readerIndex);
    }

    // ★ WORK113 変更2 (DIAG): 診断専用の RCU Reader index（3）。
    //   index 1（UI スナップショット）と index 2（cache 安全判定）とは共有しない。
    static constexpr int kDiagStateReaderIndex = 3;

    class ConvolverStateReaderGuard
    {
    public:
        explicit ConvolverStateReaderGuard(const ConvolverProcessor& cp) noexcept
            : cp_(cp)
        {
            cp_.enterStateReader(kDiagStateReaderIndex);
        }
        ~ConvolverStateReaderGuard() noexcept
        {
            cp_.exitStateReader(kDiagStateReaderIndex);
        }
    private:
        const ConvolverProcessor& cp_;
    };

    void enterGlobalReader(int /*readerIndex*/) const noexcept;
    void exitGlobalReader(int /*readerIndex*/) const noexcept;

    //----------------------------------------------------------
    // Dry/Wet Mix (0.0 = Dry only, 1.0 = Wet only)
    //----------------------------------------------------------
    void setMix(float mixAmount);
    [[nodiscard]] float getMix() const;

    //----------------------------------------------------------
    // IR Phase Mode
    //----------------------------------------------------------
    void setPhaseMode(PhaseMode mode);
    [[nodiscard]] PhaseMode getPhaseMode() const;

    // 後方互換API
    void setUseMinPhase(bool useMinPhase);
    [[nodiscard]] bool getUseMinPhase() const { return getPhaseMode() == PhaseMode::Minimum; }

    //------------------------------------------------------------------
    // NUC 出力周波数フィルターモード設定
    //
    // [Mem-Fix] フィルターは SetImpulse() 内で SoA (irFreqReal/irFreqImag) に直接適用される。
    // AoS (irFreqDomain) は FFT出力→deinterleave の中継スクラッチのみ。
    // モード変更時は内部で rebuildAllIRs() を呼んで NUC を再構築する。
    // Message Thread からのみ呼ぶこと。
    //------------------------------------------------------------------
    void setNUCFilterModes(convo::HCMode hcMode, convo::LCMode lcMode);

    //------------------------------------------------------------------
    // NUC テール処理パラメータ
    // Tail Mode / Start / Strength / L1-L2 Mult は pendingOverride に保持し、
    // rebuild 時に FilterSpec 経由で NUC 構成へ反映する。
    //------------------------------------------------------------------

    //----------------------------------------------------------
    // Experimental Direct Head Flag
    // 段階導入用の機能フラグ。変更時はIRを再構築する。
    //----------------------------------------------------------
    void setExperimentalDirectHeadEnabled(bool enabled);
    [[nodiscard]] bool getExperimentalDirectHeadEnabled() const;

    //----------------------------------------------------------
    // Smoothing Time
    //----------------------------------------------------------
    void setSmoothingTime(float timeSec);
    [[nodiscard]] float getSmoothingTime() const;

    //----------------------------------------------------------
    // RT-safe setters (Audio Thread dispatch 専用)
    // listeners.call() / 直接rebuild要求 を呼ばない。
    // （現行経路では通常使用しない。互換用途として保持）
    //----------------------------------------------------------
    // setMixRT / setSmoothingTimeRT: H3 修正により廃止 (shadow atomic 除去)

    //----------------------------------------------------------
    // Mixed Phase Parameters (f1/f2)
    //   契約: 非有限値（NaN/±Inf）は格納せず以前値を維持する（B-03）。
    //   jlimit は NaN を素通しするため、setter 側で明示的に拒否する。
    //----------------------------------------------------------
    void setMixedTransitionStartHz(float hz);
    [[nodiscard]] float getMixedTransitionStartHz() const;
    void setMixedTransitionEndHz(float hz);
    [[nodiscard]] float getMixedTransitionEndHz() const;

    //----------------------------------------------------------
    // Rebuild Debounce Time (Message/Worker burst control)
    //----------------------------------------------------------
    void setRebuildDebounceMs(int ms);
    [[nodiscard]] int getRebuildDebounceMs() const;

    //----------------------------------------------------------
    // Tail Parameters
    //----------------------------------------------------------
    void setTailMode(TailMode mode);
    [[nodiscard]] TailMode getTailMode() const;
    void setTailStartSec(float sec);
    [[nodiscard]] float getTailStartSec() const;
    void setTailStrength(float strength);
    [[nodiscard]] float getTailStrength() const;
    void setTailL1L2Multiplier(int multiplier);
    [[nodiscard]] int getTailL1L2Multiplier() const;

    //----------------------------------------------------------
    // IR Length
    //----------------------------------------------------------
    void setTargetIRLength(float timeSec);
    [[nodiscard]] float getTargetIRLength() const;
    void applyAutoDetectedIRLength(float timeSec);
    void setIRLengthManualOverride(bool isManual);
    [[nodiscard]] bool hasManualIRLengthOverride() const;
    [[nodiscard]] float getAutoDetectedIRLength() const;
    [[nodiscard]] static float getMaximumAllowedIRLengthSecForSampleRate(double sampleRate);
    [[nodiscard]] float getMaximumAllowedIRLengthSec(double sampleRate = 0.0) const;
    [[nodiscard]] static IRLoadPreview analyzeImpulseResponseFile(const juce::File& irFile, double processingSampleRate);

    //----------------------------------------------------------
    // 状態リセット
    //----------------------------------------------------------
    void reset();

    //----------------------------------------------------------
    // 状態取得
    //----------------------------------------------------------
    [[nodiscard]] bool isIRLoaded() const
    {
        // acquire: LoaderThread/executeCommit の release と HB し、state/engine/metadata を取得。
        const bool hasPublishedState = (convo::consumeAtomic(convolverState, std::memory_order_acquire) != nullptr);
        const bool hasActiveEngine = (loadActiveEngine(std::memory_order_acquire) != nullptr);
        const bool hasIRMetadata = (convo::consumeAtomic(currentIRState, std::memory_order_acquire) != nullptr)
            || (convo::consumeAtomic(irLength, std::memory_order_acquire) > 0);
        return hasPublishedState || (hasActiveEngine && hasIRMetadata);
    }
    // acquire: LoaderThread の release と HB し、loading flag を観測。
    // acquire: LoaderThread の release と HB し、ロード中フラグを観測。
    [[nodiscard]] bool isLoadingIR() const { return convo::consumeAtomic(isLoading, std::memory_order_acquire); } // acquire: LoaderThread の release と HB
    // acquire: LoaderThread の release と HB し、最終化フラグを観測。
    [[nodiscard]] bool isIRFinalized() const noexcept { return convo::consumeAtomic(irFinalized, std::memory_order_acquire); } // acquire: LoaderThread の release と HB
    [[nodiscard]] juce::String getIRName() const
    {
        const juce::ScopedLock sl(irFileLock);
        return irName;
    }
    // acquire: LoaderThread/applyComputedIR の release と HB し、IR長を取得。
    [[nodiscard]] int getIRLength() const { return convo::consumeAtomic(irLength, std::memory_order_acquire); } // acquire: apply/load 側 release と HB
    [[nodiscard]] juce::String getLastError() const {
        const std::lock_guard<std::mutex> lock(lastErrorMutex_);
        return lastError;
    }
    void setLastError(const juce::String& msg) {
        const std::lock_guard<std::mutex> lock(lastErrorMutex_);
        lastError = msg;
    }
    void clearLastError() {
        const std::lock_guard<std::mutex> lock(lastErrorMutex_);
        lastError.clear();
    }

    // ★ B-10: 直近のロードで実際に適用した位相モード（-1 = 未確定）。
    //   最小位相変換が FFT 上限でスキップされた場合、要求値ではなく AsIs を返す。
    [[nodiscard]] int getEffectivePhaseModeForLastLoad() const noexcept
    {
        return convo::consumeAtomic(effectivePhaseModeForLastLoad, std::memory_order_acquire);
    }
    void setEffectivePhaseModeForLastLoad (PhaseMode mode) noexcept
    {
        convo::publishAtomic(effectivePhaseModeForLastLoad, static_cast<int>(mode),
                             std::memory_order_release);
    }

    // ★ B-10: 要求した位相モードと実効値が食い違ったときの警告（UI 表示用）。
    [[nodiscard]] juce::String getLastPhaseWarning() const
    {
        const std::lock_guard<std::mutex> lock(lastErrorMutex_);
        return lastPhaseWarning;
    }
    void setLastPhaseWarning (const juce::String& msg)
    {
        const std::lock_guard<std::mutex> lock(lastErrorMutex_);
        lastPhaseWarning = msg;
    }
    // acquire: setLoadingProgress の release と HB し、ロード進捗値を取得。
    [[nodiscard]] float getLoadProgress() const { return convo::consumeAtomic(loadProgress, std::memory_order_acquire); } // acquire: setLoadingProgress の release と HB
    // acquire: setMixedPhaseState の release と HB し、混合フェーズ状態を取得。
    [[nodiscard]] int getMixedPhaseState() const noexcept { return convo::consumeAtomic(mixedPhaseState, std::memory_order_acquire); } // acquire: setMixedPhaseState の release と HB
    // release: getMixedPhaseState の acquire と HB し、混合フェーズ状態を公開。
    void setMixedPhaseState(int state) noexcept { convo::publishAtomic(mixedPhaseState, juce::jlimit(0, 2, state), std::memory_order_release); } // release: getMixedPhaseState の acquire と HB
    void setLoadingProgress(float p);
    // acquire: setCurrentBufferSize の release と HB し、有効なバッファサイズを取得。
    [[nodiscard]] int getCurrentBufferSize() const { return convo::consumeAtomic(currentBufferSize, std::memory_order_acquire); } // acquire: setCurrentBufferSize の release と HB
    struct LatencyBreakdown
    {
        int algorithmLatencySamples = 0;
        int irPeakLatencySamples = 0;
        int totalLatencySamples = 0;
        bool directHeadActive = false;
    };

    struct LatencySnapshot
    {
        int32_t algorithmLatencySamples = 0;
        int32_t irPeakLatencySamples = 0;
        int32_t totalLatencySamples = 0;
        bool hasParallelDryPath = false;
        // ★ P0-7 (C-09): enqueue 失敗時に RetainedRetireLane が使う侵入型リンク。
        //   公開中は常に nullptr（所有権は lane にだけ存在する）。
        LatencySnapshot* laneNext = nullptr;
    };

    [[nodiscard]] LatencyBreakdown getLatencyBreakdown() const;
    [[nodiscard]] int getLatencySamples() const;
    [[nodiscard]] int getTotalLatencySamples() const;

    struct RebuildAutomationDiagnostics
    {
        std::uint64_t requestCount = 0;
        std::uint64_t deferredAfterLoadCount = 0;
        std::uint64_t scheduledCount = 0;
        std::uint64_t triggeredCount = 0;
    };

    [[nodiscard]] RebuildAutomationDiagnostics getRebuildAutomationDiagnostics() const noexcept
    {
        // acquire: rebuild automation の各カウント更新（release）と HB し、診断値を取得。
        return {
            convo::consumeAtomic(debugDebouncedRebuildRequestCount, std::memory_order_acquire),
            convo::consumeAtomic(debugDebouncedRebuildDeferredAfterLoadCount, std::memory_order_acquire),
            convo::consumeAtomic(debugDebouncedRebuildScheduledCount, std::memory_order_acquire),
            convo::consumeAtomic(debugDebouncedRebuildTriggeredCount, std::memory_order_acquire)
        };
    }

    //----------------------------------------------------------
    // 波形表示用データ取得
    //----------------------------------------------------------
    [[nodiscard]] std::vector<float> getIRWaveform();

    //----------------------------------------------------------
    // 周波数特性表示用データ取得
    //----------------------------------------------------------
    [[nodiscard]] std::vector<float> getIRMagnitudeSpectrum();
    [[nodiscard]] double getIRSpectrumSampleRate();

    //----------------------------------------------------------
    // State Management
    //----------------------------------------------------------
    [[nodiscard]] juce::ValueTree getState() const;
    void setState (const juce::ValueTree& state);
    [[nodiscard]] BuildSnapshot captureBuildSnapshot() const;
    void applyBuildSnapshot(const BuildSnapshot& snapshot);

    //----------------------------------------------------------
    // リビルド (サンプルレート変更時など)
    //----------------------------------------------------------
    enum class IncrementalRebuildSliceResult
    {
        InProgress,
        Completed,
        Failed
    };

    void rebuildAllIRs();
    void rebuildAllIRsSynchronous(std::function<bool()> shouldCancel = nullptr);
    bool beginIncrementalRebuild(std::function<bool()> shouldCancel = nullptr);
    IncrementalRebuildSliceResult advanceIncrementalRebuild() noexcept;
    void resetIncrementalRebuild() noexcept;
    void setUseIncrementalRebuild(bool enable) noexcept;
    [[nodiscard]] bool isIncrementalRebuildEnabled() const noexcept;
    void invalidatePendingLoads();

        // 構造的パラメータのハッシュ値を返す（クロスフェード要否判定用）
        [[nodiscard]] uint64_t getStructuralHash() const noexcept;

        // 構造変更検出用 getter（不足分のみ追加）
        [[nodiscard]] uint64_t getActiveCacheKey() const noexcept;
        [[nodiscard]] int getActiveCacheFFTSize() const noexcept;
        [[nodiscard]] int getNUCHCMode() const noexcept;
        [[nodiscard]] int getNUCLCMode() const noexcept;

    void shareConvolutionEngineFrom(const ConvolverProcessor& other);
    void refreshLatency();

    // 【NUCエンジン構築専用エントリポイント】
    // LoaderThreadからIRデータを受け取り、メッセージスレッド上で
    // SetImpulse / DftiCommitDescriptor / mkl_malloc を安全に実行する
    void finalizeNUCEngineOnMessageThread(convo::ScopedAlignedPtr<double> irL, // This is called from LoaderThread
                                          convo::ScopedAlignedPtr<double> irR,
                                          int length,
                                          double sr,
                                          int peakDelay,
                                          int knownBlockSize,
                                          int preferredCallSize,
                                          bool isRebuild,
                                          const juce::File& irFile,
                                          const BuildSnapshot& buildSnapshot,
                                          uint64_t requestGen, // ★ STG-4-1: request 開始時固定の currency identity
                                          double scaleFactor, // This is for newConv->init
                                          std::unique_ptr<juce::AudioBuffer<double>> loadedIR,
                                          std::unique_ptr<juce::AudioBuffer<double>> displayIR);

    // 可視化データ生成の制御 (DSP用インスタンスでは無効化してメモリを節約)
    void setVisualizationEnabled(bool enabled) { visualizationEnabled = enabled; }
    [[nodiscard]] bool isVisualizationEnabled() const { return visualizationEnabled; }

    // ガベージコレクション (Message Threadから定期的に呼ぶ)
    void cleanup();
    void forceCleanup();

    // 診断用：すべての NUC オブジェクトのガードチェックを一括実行（デバッグビルドのみ）
    #ifdef NUC_DEBUG_GUARDS
    void debugCheckNucGuards() const noexcept
    {
        auto* engine = loadActiveEngine(std::memory_order_acquire);
        if (engine)
        {
            for (int i = 0; i < 2; ++i)
                if (engine->nucConvolvers[i])
                    engine->nucConvolvers[i]->checkGuards();
        }
    }
    #endif


    // ── Phase 0: Epoch-based RCU 状態更新 ──
    // Message Thread から呼ぶ。新しい ConvolverState を atomic にスワップし、
    // 旧状態を DeferredFreeThread に委ねる。
    // GenerationManager で陳腐化チェックを行い、古いタスク結果は破棄する。
    //
    // ★ WORK113 変更2 (DIAG): RCU swap の結果。Swapped のときだけ commit 記録を書く。
    enum class StateSwapOutcome : std::uint8_t
    {
        Swapped = 0,
        WriterBusy,
        StaleGeneration
    };

    // @param newState  新しい状態（所有権を移譲）。世代チェックに失敗した場合は即削除。
    StateSwapOutcome updateConvolverState(convo::ConvolverState* newState);
    StateSwapOutcome updateConvolverState(std::unique_ptr<convo::ConvolverState> newState);

    // ★ WORK113 変更2 (DIAG): 保留ロード要求（Message Thread 専用）。
    struct DiagPendingLoad
    {
        std::uint64_t requestGenId = 0;
        std::uint64_t diagRequestId = 0;
        bool valid = false;
    };

    // ★ WORK113 変更2 (DIAG): RCU commit 記録（Message Thread 専用・1 件）。
    struct DiagCommitRecord
    {
        std::uint64_t requestGenId = 0;
        std::uint64_t diagRequestId = 0;
        int irLength = 0;
        int fftSize = 0;
        std::uint64_t structuralHash = 0;
        std::uint64_t convolverFingerprint = 0;
        bool valid = false;
    };

    // ★ WORK113 変更2 (DIAG): 生きた RCU state の世代（index 3 の guard で読む）。
    [[nodiscard]] std::uint64_t getActiveStateGenerationForDiag() const noexcept;
    // ★ WORK113 変更2 (DIAG): 記録の参照（消費しない）。
    [[nodiscard]] bool peekCommitRecord(std::uint64_t diagRequestId, DiagCommitRecord& out) const noexcept;
    // ★ WORK113 変更2 (DIAG): 記録の消費（要求 ID が一致したときだけ、1 回限り）。
    bool consumeCommitRecord(std::uint64_t diagRequestId, DiagCommitRecord& out) noexcept;

    [[nodiscard]] bool isConvolverGenerationCurrent(uint64_t generation) const
    {
        return convolverStateGeneration.isCurrentGeneration(generation);
    }

    // ★ C-09 (2026-12-04): callback が owner の寿命をまたいで安全にアクセスするための lease。
    //   callback はこの shared state を値で保持し、withOwner() の中だけで owner を触る。
    //   破棄側はデストラクタ先頭の detach() で「以後の callback を no-op」にし、
    //   「実行中の callback の完了」を待つ。JUCE WeakReference は使わない。
    using OwnerLeasePtr = std::shared_ptr<convo::OwnerLease<ConvolverProcessor>>;

    [[nodiscard]] OwnerLeasePtr ownerLease() const noexcept { return ownerLease_; }

private:
    static std::atomic<int> latencyClampCounterStorage_;
    static std::atomic<int>& latencyClampCounter() noexcept;

    // ★ M-04 (G-3): oversized containment telemetry（SR-03 counter と同一パターン。
    //   RT 増分は fetchAddAtomic acq_rel、reporter は timerCallback の consumeAtomic acquire）
    static std::atomic<int> oversizedBlockCounterStorage_;
    static std::atomic<int>& oversizedBlockCounter() noexcept;

    // ★ M-02 (C-1): wet scrub telemetry（doc/work98 契約凍結 2026-09-15。SR-03/M-04 と同一文法・
    //   wrapper 必須）。単位契約: counter 増分 = scrub 発火 chunk 数（+1/発火）、
    //   sanitizeFiniteChunk の返却「置換サンプル数」は検出判定専用 — 単位混同禁止。
    static std::atomic<int> nonFiniteBlockCounterStorage_;
    static std::atomic<int>& nonFiniteBlockCounter() noexcept;

    // ★ H-01 (H01-C2): internal dry alignment 遅延基準のコンパイル時フラグ。
    //   true  = legacy: dry 遅延 = algorithmLatency + irPeak（smoother 報告値をそのまま使用）
    //   false = H-01 是正: dry 遅延 = irPeak のみ（dry 読出側で algorithmLatency を減算）
    //   ※ 意味を絶対に逆転させないこと（テスト契約 T-H01-1 がこの語義に依存）。
    //   根拠: wet OLS 出力は配列遅延 0（NUC ringWrite = fftOutBuf+partSize 後半／
    //   M1 Null −309dB・M2 outputPlacementError==0 実測）。algorithmLatency
    //   （= NUC m_latency = L0.partSize）はブロック周期（グループ遅延）の申告概念であり、
    //   wet 側に実配列遅延として存在しないため、dry 加算は mix 中間でコム/エコーを生む。
    //   host PDC / UI breakdown / smoother retarget 判定（totalLatency=algo+peak）は
    //   このフラグと無関係に不変（契約 H01-C1・方案 C）。
    static constexpr bool kDryDelayUsesAlgorithmLatency = false;

    // ★ H-02 (H02-C1/C2/C3): canonical IR ピーク遅延測定（両呼出点の単一権威）。
    //   argmax_{ch∈[0,C), i∈[0,N)} |sample[ch][i]|、N = min(ir.getNumSamples(), targetLength)、
    //   C = ir.getNumChannels() 実測のみ。走査 ch-major・i 昇順・strict > 比較のため
    //   同値タイブレークは lowest index（初回到達ピーク）。非有限サンプル（NaN/±Inf）は
    //   std::isfinite で比較から除外（全除外時 0）。targetLength <= 0 / C == 0 / N == 0 ⇒ 0。
    //   決定的純関数・noexcept・アロケーション無し。職掌は測定のみ（IR validation /
    //   scaleFactor / publishAtomic / ownership は非関与）。
    //   定義: ConvolverProcessor.LoadPipeline.cpp
    //   呼出点: LoaderThread::buildConvolverFromTrimmed / applyComputedIR (RCU)
    static int measureIrPeakLatencySamples(const juce::AudioBuffer<double>& ir,
                                           int targetLength) noexcept;

    // ODR (2026-10-26): unconditional. Gating these friend declarations on
    // CONVOPEQ_UNIT_TESTS made the class definition differ between the engine TUs
    // (macro defined) and the plugin TUs (macro absent). Friends cost no storage.
    // ★ H-02 T4 テストシーム: private helper 直接検証用（本番 API を増やさない）。
    //   本体は src/tests/AudioEngineHarness/ConvolverStateRoundTripTests.cpp に定義。
    //   Production ビルド（CONVOPEQ_UNIT_TESTS 未定義）では宣言ごと存在せずバイナリ無変更。
    friend struct IRPeakLatencyTestAccess;
    // ★ M-04 (T-M04-1/2/3/5) テストシーム: oversized counter 読み取りと reporter 駆動専用
    //   （本体は src/tests/AudioEngineHarness/ConvolverStateRoundTripTests.cpp。production 影响なし）
    friend struct M04OversizedTestAccess;
    // ★ M-02 (T-M02-1..5) テストシーム: non-finite scrub counter 読み取りと reporter 駆動専用
    //   （本体は src/tests/AudioEngineHarness/ConvolverStateRoundTripTests.cpp。production 影响なし）
    friend struct M02NonFiniteTestAccess;
    friend struct N1CrossfadeTestAccess;
    // ★ C-08 (2026-12-04): StereoConvolver の部分構築破棄の所有権テスト用シーム。
    //   init 成功後・descriptor 未コミット相当の状態を作り、destroyStereoConvolver が
    //   IR 配列 / NUC エンジン / descriptor を二重解放もリークもせず破棄することを
    //   実測する（本体は src/tests/AudioEngineConvolverOwnershipTests.cpp）。
    friend struct C08StereoConvolverTestAccess;

    struct StereoConvolver;
#include "convolver/ConvolverProcessor.LoaderThreadInline.h"

    struct IncrementalRebuildJob
    {
        enum class Stage
        {
            Idle,
            Prepared,
            Building,
            FinalizingPrepare,
            FinalizingApply,
            Done
        };

        Stage stage { Stage::Idle };
        std::unique_ptr<juce::AudioBuffer<double>> preparedIR;
        double preparedSampleRate = 0.0;
        std::function<bool()> shouldCancel;
        // LoaderThread ステートマシン (incremental 経路専用)
        std::unique_ptr<LoaderThread> incrementalLoader;
        bool loaderInitialized = false;
        StereoConvolver* pendingConv = nullptr;
        juce::AudioBuffer<double> pendingLoadedIR;
        double pendingLoadedSR = 0.0;
        int pendingTargetLength = 0;
        juce::AudioBuffer<double> pendingDisplayIR;
        double pendingScaleFactor = 1.0;
        juce::File pendingFile;
        bool pendingIsRebuild = false;
        int finalizeApplyStep = 0;
        bool finalizeApplied = false;
        juce::String lastError;

        void reset() noexcept;
    };

    void timerCallback() override;
    void processBypassWithLatencyCompensation(juce::dsp::AudioBlock<double>& block,
                                              const StereoConvolver& conv) noexcept;
    void postCoalescedChangeNotification();
    void updateLatencyCache() noexcept;
    void requestHostDisplayUpdate();
    void debugCheckAtomicLockFree() const;

    // ★ P0-7 (C-09): cachedLatency の旧スナップショットを寿命安全に破棄する。
    //   旧実装は exchange 直後に unique_ptr で delete していたため、Reader が
    //   load 済みのポインタを逆参照する窓が残った（UAF）。
    //   provider がある場合は deferred delete に載せ、Reader の退出（epoch）まで
    //   解放しない。provider 不在（単一スレッド構成）のときだけ即時破棄する。
    void retireLatencySnapshot(LatencySnapshot* snap) noexcept;
    // ★ P0-7 残存課題: 保持中の snapshot の enqueue を再試行する（Non-RT）。
    void flushRetainedLatencySnapshots() noexcept;

    // ★ P0-7 (C-09): cachedLatency の Reader 用 guard。
    //   index 2 は getLatencyBreakdown / shareConvolutionEngineFrom と同じ
    //   「cache 安全判定」ドメイン。enterGlobalReader は provider 不在なら no-op。
    struct LatencyReaderGuard
    {
        const ConvolverProcessor& cp;
        explicit LatencyReaderGuard(const ConvolverProcessor& cp_) noexcept : cp(cp_)
        {
            cp.enterGlobalReader(2);
        }
        ~LatencyReaderGuard() noexcept
        {
            cp.exitGlobalReader(2);
        }
        LatencyReaderGuard(const LatencyReaderGuard&) = delete;
        LatencyReaderGuard& operator=(const LatencyReaderGuard&) = delete;
    };
    bool runIncrementalBuildStep(IncrementalRebuildJob& job);
    bool runIncrementalFinalizeStep(IncrementalRebuildJob& job);

    void commitNewConvolver(StereoConvolver* newConv,
                            std::unique_ptr<juce::AudioBuffer<double>> loadedIR,
                            double loadedSR, int targetLength, bool isRebuild,
                            const juce::File& file, double scaleFactor,
                            std::unique_ptr<juce::AudioBuffer<double>> displayIR,
                            int knownBlockSize, uint64_t requestGen);

    void switchEngineOnMessageThread(StereoConvolver* newEngine) noexcept;

    void applyNewStateBindStep(std::unique_ptr<juce::AudioBuffer<double>> loadedIR,
                               double loadedSR,
                               bool isRebuild,
                               const juce::File& file,
                               double scaleFactor);
    void applyNewStateUpdateStep(std::unique_ptr<juce::AudioBuffer<double>> displayIR,
                                 double loadedSR);
    void applyNewStatePublishStep(StereoConvolver* newConv,
                                  int targetLength,
                                  double loadedSR);
    void applyNewStateNotifyStep();

    // H3保守性: BuildSnapshot と pendingOverride store の相互マッピングを一元化
    // 呼び出し側で pendingOverrideLock を保持している前提。
    // [更新ガイド]
    // - BuildSnapshot または pendingOverride store に項目を追加/削除したら、
    //   2関数を同時に更新すること。
    // - 併せて captureBuildSnapshot() の fingerprint 対象、
    //   getStructuralHash() の対象可否も必ず見直すこと。
    void copyPendingToSnapshotUnlocked(BuildSnapshot& snapshot) const noexcept;
    void copySnapshotToPendingUnlocked(const BuildSnapshot& snapshot) noexcept;

    struct PendingCommit;  // forward declaration (defined after StereoConvolver)
    void applyNewState(StereoConvolver* newConv, std::unique_ptr<juce::AudioBuffer<double>> loadedIR, double loadedSR, int targetLength, bool isRebuild, const juce::File& file, double scaleFactor, std::unique_ptr<juce::AudioBuffer<double>> displayIR, int knownBlockSize, uint64_t requestGen, bool async = true);
    void executePendingCommit(std::unique_ptr<PendingCommit> commit);
    void handleLoadError(const juce::String& error);
    void createWaveformSnapshot (const juce::AudioBuffer<double>& irBuffer);
    void createFrequencyResponseSnapshot (const juce::AudioBuffer<double>& irBuffer, double sampleRate);
    int computeTargetIRLength(double sampleRate, int originalLength) const;

    // Stereo processing wrapper
    struct StereoConvolver
    {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        static std::atomic<uint32_t> liveCount;
#endif

        double* irData[2] = { nullptr, nullptr };

        std::array<convo::MKLNonUniformConvolver*, 2> nucConvolvers { nullptr, nullptr };
        int irDataLength = 0;

        int latency = 0;
        int irLatency = 0; // IR由来の遅延 (ピーク位置)
        int callQuantumSamples = 0;    // Audio Thread でのNUC呼び出し量子

        // Clone用に初期化パラメータを保存
        double storedSampleRate = 0.0;
        int storedKnownBlockSize = 0;
        double storedScale = 1.0;
        bool storedDirectHeadEnabled = false;
        convo::FilterSpec storedFilterSpec{};
        bool hasStoredFilterSpec = false;       // filterSpec==nullptr と {} を区別

        StereoConvolver()
        {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
            convo::fetchAddAtomic(liveCount, 1u, std::memory_order_relaxed);
#endif
        }

        static void destroyNUCConvolver(convo::MKLNonUniformConvolver*& ptr) noexcept
        {
            if (ptr != nullptr)
            {
                ptr->~MKLNonUniformConvolver();
                convo::aligned_free(ptr);
                ptr = nullptr;
            }
        }

        // 二重 retire 防止フラグ
        std::atomic<bool> retired { false };

        // リソース解放を一括で行う静的関数（retire コールバック用）
        static void destroyStereoConvolver(void* p) noexcept
        {
            auto* sc = static_cast<StereoConvolver*>(p);
            if (!sc) return;
            destroyNUCConvolver(sc->nucConvolvers[0]);
            destroyNUCConvolver(sc->nucConvolvers[1]);
            if (sc->irData[0]) { convo::aligned_free(sc->irData[0]); sc->irData[0] = nullptr; }
            if (sc->irData[1]) { convo::aligned_free(sc->irData[1]); sc->irData[1] = nullptr; }
            sc->~StereoConvolver();
            convo::aligned_free(sc);
        }

        // 外部から安全に破棄するためのエントリポイント
        static void retireStereoConvolver(StereoConvolver* sc, AudioEngine* provider = nullptr) noexcept;

        // デストラクタは空（実際の解放は retire 経由）
        ~StereoConvolver() {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
            const uint32_t oldLive = convo::fetchSubAtomic(liveCount, 1u, std::memory_order_relaxed);
            (void)oldLive;
            jassert(oldLive > 0);
#endif
            // 直接 delete は禁止だが、retire 経由の正規破棄ではデストラクタ自体は呼ばれる。
            // ここでは「未解放リソースを抱えたまま破棄されていないか」のみを検証する。
            #if JUCE_DEBUG
            jassert(nucConvolvers[0] == nullptr && nucConvolvers[1] == nullptr);
            jassert(irData[0] == nullptr && irData[1] == nullptr);
            #endif
        }

        // コピーコンストラクタは禁止 (NUCエンジンは複製コストが高く、状態を持つため)
        StereoConvolver(const StereoConvolver& other) = delete;

        // 代入演算子は禁止 (使用しないため)
        StereoConvolver& operator=(const StereoConvolver&) = delete;

        bool init(double* irL, double* irR, int length, double sr, int peakDelay, int knownBlockSize, int preferredCallSize, double scale = 1.0,
              bool enableDirectHead = false,
              const convo::FilterSpec* filterSpec = nullptr,
              ConvolverProcessor* ownerProcessor = nullptr)
        {
            // ============================================================
            // ★ Bug H: Strong Exception Guarantee 実現
            //   Phase 1: すべてローカル変数で初期化を実行（メンバー未更新）
            //   Phase 2: 全成功後にのみメンバーを一括更新（commit）
            // ============================================================

            // Phase 1: ローカル変数で初期化
            // ScopedAlignedArray は POD 配列用の RAII ラッパー
            convo::ScopedAlignedArray<double> newIrL(irL);
            convo::ScopedAlignedArray<double> newIrR(irR);

            auto newNuc0 = convo::aligned_make_unique<convo::MKLNonUniformConvolver>();
            auto newNuc1 = convo::aligned_make_unique<convo::MKLNonUniformConvolver>();

            if (!newNuc0->SetImpulse(newIrL.get(), length, knownBlockSize, scale, enableDirectHead, filterSpec))
            {
                DBG("Convolver: init failed - SetImpulse ch0 failed");
                return false;
            }
            if (!newNuc1->SetImpulse(newIrR.get(), length, knownBlockSize, scale, enableDirectHead, filterSpec))
            {
                DBG("Convolver: init failed - SetImpulse ch1 failed");
                return false;
            }

            // ★ P0-1 (C-08): descriptor 未コミットのまま成功を返さない。
            //   init の成功は「Audio Thread が FFT plan を使える」ことを意味する。
            //   m_ready だけが立って plan が invalid という状態を作らない。
            //   ここで false を返すと、IR は newIrL/newIrR の RAII が 1 回だけ解放し、
            //   NUC は unique_ptr が破棄する。呼出し元は IR を所有しない（入口で移譲済み）。
            if (!newNuc0->areFftDescriptorsCommitted() || !newNuc1->areFftDescriptorsCommitted())
            {
                DBG("Convolver: init failed - FFT descriptors not committed");
                return false;
            }

            // ============================================================
            // Phase 2: 全成功 — メンバーを一括更新（commit）
            //
            // ★ noexcept 根拠:
            //   - destroyNUCConvolver: ~MKLNonUniformConvolver() (noexcept 前提) + mkl_free (C関数)
            //   - ScopedAlignedArray::release: aligned_free (mkl_free wrapper, noexcept)
            //   - std::move(unique_ptr): noexcept
            //   - unique_ptr::release: noexcept
            //   - メンバー代入: noexcept
            // ============================================================

            // getLatency は commit 前に取得（将来変更への耐性）
            const int newLatency = newNuc0->getLatency();

            // 既存リソースを解放
            destroyNUCConvolver(nucConvolvers[0]);
            destroyNUCConvolver(nucConvolvers[1]);
            if (irData[0]) { convo::aligned_free(irData[0]); irData[0] = nullptr; }
            if (irData[1]) { convo::aligned_free(irData[1]); irData[1] = nullptr; }

            // 一括コミット
            irData[0] = newIrL.release();
            irData[1] = newIrR.release();
            nucConvolvers[0] = newNuc0.release();
            nucConvolvers[1] = newNuc1.release();

            irDataLength = length;
            this->irLatency = peakDelay;
            latency = newLatency;
            callQuantumSamples = juce::jmax(1, preferredCallSize);
            storedSampleRate = sr;
            storedKnownBlockSize = knownBlockSize;
            storedScale = scale;
            storedDirectHeadEnabled = enableDirectHead;
            if (filterSpec != nullptr) {
                storedFilterSpec = *filterSpec;
                hasStoredFilterSpec = true;
            } else {
                hasStoredFilterSpec = false;
            }

            DBG("Convolver: NUC Engine Active. Latency: " << latency << " samples");
            return true;
        }

        // Deep Copyを作成する。
        // 失敗時 (MKLメモリ確保失敗等) は nullptr を返す。呼び出し元で必ずチェックすること。
        [[nodiscard]] StereoConvolver* clone() const
        {
            try
            {
                auto newConv = convo::aligned_make_unique<StereoConvolver>();

                if (irDataLength > 0 && irData[0] && irData[1])
                {
                    auto l = convo::makeAlignedArray<double>(static_cast<size_t>(irDataLength));
                    auto r = convo::makeAlignedArray<double>(static_cast<size_t>(irDataLength));

                    std::memcpy(l.get(), irData[0], static_cast<size_t>(irDataLength) * sizeof(double));
                    std::memcpy(r.get(), irData[1], static_cast<size_t>(irDataLength) * sizeof(double));

                    if (!newConv->init(l.release(), r.release(), irDataLength, storedSampleRate, irLatency, storedKnownBlockSize, callQuantumSamples, storedScale, storedDirectHeadEnabled, hasStoredFilterSpec ? &storedFilterSpec : nullptr))
                        return nullptr;
                }
                return newConv.release();
            }
            catch (const std::bad_alloc&)
            {
                return nullptr;
            }
        }

        [[nodiscard]] bool areNUCDescriptorsCommitted() const noexcept
        {
            for (const auto& conv : nucConvolvers)
            {
                if (!conv || !conv->areFftDescriptorsCommitted())
                    return false;
            }
            return true;
        }

        void reset();
        void process(int channel, const double* in, double* out, int numSamples);
    };

    // PendingCommit: applyNewState のコミット段階で保持するデータ。
    // Data Holder としての責務のみを持ち、コミット実行は ConvolverProcessor 側が行う。
    // ISR Runtime の Owner → Publish → Retire ライフサイクルと整合。
    struct PendingCommit final
    {
        StereoConvolver* newEngine = nullptr;
        std::unique_ptr<juce::AudioBuffer<double>> loadedIR;
        std::unique_ptr<juce::AudioBuffer<double>> displayIR;
        int targetLength = 0;
        double sampleRate = 0.0;
        double scaleFactor = 1.0;
        // ★ WORK105: engine build 時の processing quantum（SetImpulse blockSize）。
        //   executePendingCommit が IRState.blockSize へ刻印する。0=不明。
        int knownBlockSize = 0;
        bool isRebuild = false;
        juce::File irFile;
        // ★ STG-4-1: request 開始時固定の currency identity。
        //   executePendingCommit が現在世代と照合し、stale completion を破棄する。
        uint64_t requestGenId = 0;

        void releaseEngine() noexcept
        {
            if (newEngine)
            {
                StereoConvolver::retireStereoConvolver(newEngine, nullptr);
                newEngine = nullptr;
            }
        }
        ~PendingCommit() noexcept { releaseEngine(); }
    };

    std::atomic<std::uintptr_t> m_activeEngineBits { 0 }; // uintptr_t-backed lock-free handle
    std::atomic<bool> isLoading { false };
    // ★ 2026-11-08: loaderGeneration_（owner-validity generation）は削除した。
    //   加算するだけで読み出しが 1 箇所も無く、stale completion の拒否には寄与していなかった。
    //   実際の契約は次の 2 系統で成立している:
    //   - currency（古い結果の破棄）: convolverStateGeneration（要求開始で bump /
    //     finalize・commit 直前で isCurrentGeneration 判定）
    //   - owner lifetime: ownerLease_ の detach + forceCleanup() の stopThread
    //   詳細は doc の作業報告（2026-11-08 loaderGeneration 調査）を参照。
    std::atomic<bool> isRebuilding { false };
    std::atomic<bool> irFinalized { false };
    std::atomic<bool> useIncrementalRebuild { false };
    std::unique_ptr<IncrementalRebuildJob> rebuildJob;
    std::unique_ptr<LoaderThread> activeLoader;
    std::deque<std::unique_ptr<LoaderThread>> loaderTrashBin;
    std::atomic<float> loadProgress { 0.0f };
    std::atomic<int> mixedPhaseState { 0 }; // 0=WaitingIR, 1=Optimizing, 2=Completed
    mutable std::mutex lastErrorMutex_;
    juce::String lastError;

    // ★ B-10: 実効位相モードと警告（silent skip の禁止）
    std::atomic<int> effectivePhaseModeForLastLoad { -1 };
    juce::String lastPhaseWarning;

    juce::dsp::ProcessSpec currentSpec = { 48000.0, 512, 2 };

    juce::ListenerList<Listener> listeners;

    //----------------------------------------------------------
    // レイテンシー補正用ディレイ
    //----------------------------------------------------------
    // juce::dsp::DelayLine<double> delayLine; // Replaced with custom AVX2 ring buffer
    convo::ScopedAlignedPtr<double> delayBuffer[2]; // L/R separate buffers
    int delayBufferCapacity = 0;
    // ★ bug3-6: API 契約: reset() は Audio Thread 停止後にのみ呼び出すこと。
    //   Audio Thread 実行中に reset() を呼び出すとデータレースが発生する。
    int delayWritePos = 0;
    convo::LinearRamp latencySmoother;
    // [Issue 2 fix] latencySmoother のスレッドセーフティ向上のためのペンディングフラグ。
    // refreshLatency() (Message/Rebuild Thread) は直接 SmoothedValue を触らず、
    // このフラグと値を使用して Audio Thread に更新を委譲する。
    // 世代カウンター方式: NonRT が fetch_add(1), RT が load+比較のみ (atomic write 禁止)
    std::atomic<uint64_t> latencyResetPendingGen { 0 };
    std::atomic<double> pendingLatencyValue { 0.0 };
    // IR切り替え時の遅延ジャンプをクロスフェードに統合するためのフラグ。
    // refreshLatency() がセットし、process() がクロスフェード開始前に消費する。
    std::atomic<uint64_t> latencyChangeRequestedGen { 0 };
    // リサンプリング位相モード（r8brain CDSPResampler24IR に渡す）
    // Message Thread からのみ更新、LoaderThread が読む（memory_order_acquire）
    // pendingOverride に統合済み
    // RCU経路でもUIがレイテンシー表示できるように、直近の内訳を保持する。
    std::atomic<int> uiAlgorithmLatencySamples { 0 };
    std::atomic<int> uiIrPeakLatencySamples { 0 };
    std::atomic<int> uiTotalLatencySamples { 0 };
    std::atomic<bool> uiDirectHeadActive { false };

    std::atomic<LatencySnapshot*> cachedLatency { new LatencySnapshot() };
    // ★ P0-7 (C-09): 旧スナップショットの遅延解放（deferred delete）。
    //   cachedLatency の Writer は Non-RT で直列、Reader は LatencyReaderGuard で
    //   epoch に参加する。交換で外した旧ポインタは enqueueDeferredDeleteNonRt で
    //   epoch 保護下に置き、Reader が退出するまで解放しない。
    //   refreshLatency は IR ロード/rebuild ごとに呼ばれるため、内容が変わらない
    //   ときは交換自体を行わない（不要な retire entry を積まない）。
    //
    // ★ P0-7 残存課題: enqueue が QueueFull / Shutdown で false を返した場合、
    //   所有権は呼出し側に残る。旧実装は戻り値を無視してポインタを失った。
    //   失敗したポインタはこのレーンが保持し、次の retire 時に再試行する。
    //   dtor では Reader 停止済みの契約の下で解放する（Engine 寿命に依存しない）。
    convo::RetainedRetireLane<LatencySnapshot> latencyRetireLane_;
    // ★ P0-7 残存課題: coalescing の読出しと exchange を直列化する。
    //   並行し得る Writer（updateLatencyCache / shareConvolutionEngineFrom）が
    //   同じフラグを取る。Non-RT のみ。dtor は全スレッド停止済みの終端契約なので
    //   取らない（他スレッドが生存したままの破棄は既存契約違反）。
    std::atomic<bool> latencyCacheWriterBusy_ { false };
    struct LatencyCacheWriterGuard
    {
        std::atomic<bool>& busy;
        explicit LatencyCacheWriterGuard (std::atomic<bool>& b) noexcept : busy (b)
        {
            while (convo::exchangeAtomic (busy, true, std::memory_order_acquire))
            {
            }
        }
        ~LatencyCacheWriterGuard() noexcept
        {
            convo::publishAtomic (busy, false, std::memory_order_release);
        }
        LatencyCacheWriterGuard (const LatencyCacheWriterGuard&) = delete;
        LatencyCacheWriterGuard& operator= (const LatencyCacheWriterGuard&) = delete;
    };

    // ★ P0-7 残存課題: UI 通知の lost update を防ぐ状態機械（seq_cst handshake）。
    // ★ C-09 追加残存課題: owner の寿命は WeakReference ではなく明示的な
    //   owner lease（shared state + detach）で守る。callback は owner を保持せず、
    //   shared state だけを保持する。detach は実行中 callback の終了を待つ。
    std::shared_ptr<convo::LatencyUiState<ConvolverProcessor>> latencyUiState_
        { std::make_shared<convo::LatencyUiState<ConvolverProcessor>>() };
    // ★ C-09: WeakReference の代わりに使う owner lease。callback は owner ではなく
    //   この shared state を保持する。dtor 先頭の detach() が callback を静止させる。
    OwnerLeasePtr ownerLease_ { std::make_shared<convo::OwnerLease<ConvolverProcessor>>() };
    int lastReportedClampCount_ = 0;
    int lastReportedOversizedCount_ = 0;   // ★ M-04 (G-3) reporter ヒステリシス
    int lastReportedNonFiniteCount_ = 0;   // ★ M-02 (C-1) reporter ヒステリシス（M-04 と同一方式）

    // ドップラー効果対策: クロスフェード用
    convo::LinearRamp crossfadeGain;
    double oldDelay = 0.0;

    //----------------------------------------------------------
    // パラメータ（atomic）
    //----------------------------------------------------------
    // 【False Sharing 防止】頻繁な UI 更新変数を独立キャッシュラインへ配置
    // H3: bypassed / mixTarget shadow atomics 廃止済み。pendingOverride が唯一の Source of Truth。

    convo::RuntimeStateSwapper rcuSwapper;
    convo::LinearRamp mixSmoother; // オーディオスレッドでの平滑化用

    struct RuntimeProcessSnapshot
    {
        bool bypassed { false };
        float mixTarget { 1.0f };
        float smoothingTimeSec { SMOOTHING_TIME_DEFAULT_SEC };
        double currentSampleRate { 0.0 };
    };

    // H3: UI/Message Thread 側の authoritative parameter store。
    // BuildSnapshot はシリアライズ/輸送用として維持し、
    // pending state はこの専用構造体で責務分離する。
    struct PendingOverrideStore
    {
        float mix = 1.0f;
        bool bypassed = false;
        int phaseMode = static_cast<int>(PhaseMode::AsIs);
        int resamplingPhaseMode = static_cast<int>(ResamplingPhaseMode::Linear);
        float smoothingTimeSec = SMOOTHING_TIME_DEFAULT_SEC;
        float targetIRLengthSec = IR_LENGTH_DEFAULT_SEC;
        float autoDetectedIRLengthSec = IR_LENGTH_DEFAULT_SEC;
        bool irLengthManualOverride = false;
        float mixedTransitionStartHz = MIXED_F1_DEFAULT_HZ;
        float mixedTransitionEndHz = MIXED_F2_DEFAULT_HZ;
        int rebuildDebounceMs = REBUILD_DEBOUNCE_DEFAULT_MS;
        bool experimentalDirectHeadEnabled = false;
        int tailMode = static_cast<int>(TailMode::LayerTailContouring);
        float tailStartSec = TAIL_START_DEFAULT_SEC;
        float tailStrength = TAIL_STRENGTH_DEFAULT;
        int tailL1L2Multiplier = TAIL_L1L2_MULT_DEFAULT;
        int targetUpgradeFFTSize = 0;
        bool enableProgressiveUpgrade = false;
        int maxCacheEntries = 0;
        int nucHCMode = static_cast<int>(convo::HCMode::Natural);
        int nucLCMode = static_cast<int>(convo::LCMode::Natural);
    };

    alignas(64) RuntimeProcessSnapshot runtimeProcessSnapshots[2] {};
    std::atomic<uint32_t> runtimeProcessSnapshotIndex { 0 };

    static StereoConvolver* fromEngineBits(std::uintptr_t bits) noexcept
    {
        return reinterpret_cast<StereoConvolver*>(bits);
    }

    static std::uintptr_t toEngineBits(StereoConvolver* ptr) noexcept
    {
        return static_cast<std::uintptr_t>(reinterpret_cast<std::uintptr_t>(ptr));
    }

    // acquire: publishActiveEngine/exchangeActiveEngine の release/acq_rel と HB し、アクティブエンジンを取得。
    [[nodiscard]] StereoConvolver* loadActiveEngine(std::memory_order order = std::memory_order_acquire) const noexcept // default acquire: publish/exchange 側 release/acq_rel と HB
    {
        return fromEngineBits(convo::consumeAtomic(m_activeEngineBits, static_cast<std::memory_order>(order)));
    }

    // acq_rel: 旧エンジンを acquire で取得、新エンジンを release で公開。loadActiveEngine と双方向 HB。
    StereoConvolver* exchangeActiveEngine(StereoConvolver* value,
                                          std::memory_order order = std::memory_order_acq_rel) noexcept // default acq_rel: 旧値取得(acquire)+新値公開(release)
    {
        return fromEngineBits(convo::exchangeAtomic(m_activeEngineBits,
                                                    toEngineBits(value),
                                                    static_cast<std::memory_order>(order)));
    }

    // release: loadActiveEngine の acquire と HB し、アクティブエンジンを公開。
    void publishActiveEngine(StereoConvolver* value,
                             std::memory_order order = std::memory_order_release) noexcept // default release: loadActiveEngine acquire 側へ公開
    {
        convo::publishAtomic(m_activeEngineBits,
                             toEngineBits(value),
                             static_cast<std::memory_order>(order));
    }

    // acquire: publishRuntimeProcessSnapshot の release と HB し、有効なsnapshot indexを取得。
    [[nodiscard]] RuntimeProcessSnapshot captureRuntimeProcessSnapshot() const noexcept
    {
        const uint32_t index = convo::consumeAtomic(runtimeProcessSnapshotIndex, std::memory_order_acquire) & 1u;
        return runtimeProcessSnapshots[index];
    }

    void publishRuntimeProcessSnapshot() noexcept
    {
        // 書き込み側自身の前回値読み取りのため HB 不要。relaxed で十分。
        const uint32_t current = convo::consumeAtomic(runtimeProcessSnapshotIndex, std::memory_order_relaxed) & 1u;
        const uint32_t next = current ^ 1u;

        // H3: shadow atomic を廃止し pendingOverride（唯一の Source of Truth）から読む
        {
            const juce::ScopedLock lock(pendingOverrideLock);
            runtimeProcessSnapshots[next].bypassed       = pendingOverride.bypassed;
            runtimeProcessSnapshots[next].mixTarget      = pendingOverride.mix;
            runtimeProcessSnapshots[next].smoothingTimeSec = pendingOverride.smoothingTimeSec;
        }
        // acquire: Message Thread の release と HB し、有効なsample rateを取得してsnapshot更新。
        runtimeProcessSnapshots[next].currentSampleRate = convo::consumeAtomic(currentSampleRate, std::memory_order_acquire);

        // release: captureRuntimeProcessSnapshot の acquire と HB し、新snapshot indexを公開。
        convo::publishAtomic(runtimeProcessSnapshotIndex, next, std::memory_order_release);
    }



    std::atomic<std::uint64_t> rebuildDebounceToken { 0 };
    std::atomic<std::uint64_t> debugDebouncedRebuildRequestCount { 0 };
    std::atomic<std::uint64_t> debugDebouncedRebuildDeferredAfterLoadCount { 0 };
    std::atomic<std::uint64_t> debugDebouncedRebuildScheduledCount { 0 };
    std::atomic<std::uint64_t> debugDebouncedRebuildTriggeredCount { 0 };
    std::atomic<bool> changeNotificationPending { false };
    std::atomic<bool> rebuildPendingAfterLoad { false };
    // リングバッファオーバーフローフラグ:
    //   Audio Thread から store(true)、process() 先頭で exchange(false) して rebuildPendingAfterLoad に転送。
    // overflowRequested は削除: RT 側で値を使用せず dead code だったため除去

    // H3: smoothingTimeSec shadow atomic 廃止済み。pendingOverride.smoothingTimeSec が唯一の Source of Truth。

    // 【案 B】Smoothing Time 変更フラグ（Audio Thread 委譲用）
    // 世代カウンター方式
    std::atomic<uint64_t> smoothingTimeChangePendingGen { 0 };
    std::atomic<uint64_t> mixSmootherResetPendingGen { 0 };

    // [H3] Pending parameter override for snapshot-based setter transition
    // Setters write parameters here instead of directly publishing atomics.
    // This pending override is captured by rebuild requests.
    PendingOverrideStore pendingOverride;
    juce::CriticalSection pendingOverrideLock;

    //----------------------------------------------------------
    // IR情報
    //----------------------------------------------------------
    juce::String irName;
    std::atomic<int> irLength { 0 };  // rebuildThread(read) と Message Thread(write) 間のデータレース防止

    // ★ WORK113 変更2 (DIAG): 診断 step の保留要求と commit 記録（Message Thread 専用）。
    DiagPendingLoad diagPendingLoad_ {};
    DiagCommitRecord diagCommitRecord_ {};
    // --- Visualization Data (accessed by worker and message threads) ---
    std::vector<float> irWaveform;
    std::vector<float> irMagnitudeSpectrum;
    double irSpectrumSampleRate = 0.0;
    juce::CriticalSection visualizationDataLock;

    juce::File currentIrFile;
    juce::CriticalSection irFileLock;
    std::atomic<bool> currentIrOptimized { false };
    std::atomic<int64_t> lastPreparedIRApplyTicks { 0 };
    struct IRState {
        std::unique_ptr<juce::AudioBuffer<double>> irOwner;
        const juce::AudioBuffer<double>* ir = nullptr;
        double sampleRate = 0.0;
        // ★ WORK105: IR build 時の processing quantum（SetImpulse blockSize）。
        //   RuntimeBuilder が world の processing quantum と照合する。
        //   0 = 不明（旧経路・RCU経路）。不明時は拒否せず loud log（後方互換）。
        int blockSize = 0;
        uint64_t generation = 0;
        float additionalAttenuationDb = 0.0f;  // ★ v14.0: IRAnalyzer による追加減衰量 [dB]
        float irFreqPeakGainDb = 0.0f;         // ★ v14.2: IRAnalyzer による周波数ピークゲイン [dB]
    };
    std::atomic<IRState*> currentIRState { nullptr };
    // C4: rcuProvider は所有権を持たない。AudioEngine が ConvolverProcessor より必ず長生きする設計が前提
    // （ISR Runtime の Authority Single Source 思想に適合。weak_ptr 化は不要）
    std::optional<std::reference_wrapper<AudioEngine>> rcuProvider;

    [[nodiscard]] AudioEngine* getRcuProvider() noexcept { return rcuProvider ? &rcuProvider->get() : nullptr; }
    [[nodiscard]] AudioEngine* getRcuProvider() const noexcept { return rcuProvider ? &rcuProvider->get() : nullptr; }

    [[nodiscard]] const IRState* acquireIRState() const noexcept;
    void releaseIRState(const IRState* state) const noexcept;
    void updateIRState(const juce::AudioBuffer<double>& newIR, double newSR, float additionalAttenuationDb = 0.0f, float irFreqPeakGainDb = 0.0f, int irBlockSize = 0);
    void updateIRState(const std::unique_ptr<juce::AudioBuffer<double>>& newIR, double newSR, float additionalAttenuationDb = 0.0f, float irFreqPeakGainDb = 0.0f, int irBlockSize = 0)
    {
        if (newIR)
            updateIRState(*newIR, newSR, additionalAttenuationDb, irFreqPeakGainDb, irBlockSize);
    }

    // ★ v14.0: IRState から追加減衰量を読み取り
public:
    [[nodiscard]] float getIrAdditionalAttenuationDb() const noexcept
    {
        auto* state = acquireIRState();
        return (state != nullptr) ? state->additionalAttenuationDb : 0.0f;
    }

    // ★ v14.2: IRState から周波数ピークゲインを読み取り
    [[nodiscard]] float getIrFreqPeakGainDb() const noexcept
    {
        auto* state = acquireIRState();
        return (state != nullptr) ? state->irFreqPeakGainDb : 0.0f;
    }

    // ★ WORK105: IR形状の追跡読み取り（NonRT専用・RuntimeBuilder検証用）。
    //   hasIR=false の場合は rate/block/gen は無効。block==0 は旧経路（不明）の意味。
    struct IRGeometry {
        bool hasIR = false;
        double sampleRate = 0.0;
        int blockSize = 0;
        std::uint64_t generation = 0;
    };
    [[nodiscard]] IRGeometry getIRGeometry() const noexcept
    {
        IRGeometry g;
        auto* state = acquireIRState();
        if (state != nullptr && state->ir != nullptr && state->ir->getNumSamples() > 0)
        {
            g.hasIR = true;
            g.sampleRate = state->sampleRate;
            g.blockSize = state->blockSize;
            g.generation = state->generation;
        }
        return g;
    }

    // ★ WORK105: prepare済み処理形状の読み取り（NonRT専用・検証用）。
    [[nodiscard]] double getPreparedSampleRate() const noexcept
    {
        return convo::consumeAtomic(currentSampleRate, std::memory_order_acquire);
    }
    [[nodiscard]] int getPreparedBlockSize() const noexcept
    {
        return convo::consumeAtomic(currentBufferSize, std::memory_order_acquire);
    }

    // MKL/AVX-512用に64byteアライメントを保証するアロケータを使用
public: // Added for AudioEngine access
    // Thread-safe IR state transfer from source convolver (copies the AudioBuffer)
    // Must be called before rebuildAllIRsSynchronous() on this instance.
    void transferIRStateFrom(const ConvolverProcessor& source)
    {
        const IRState* srcState = source.acquireIRState();
        if (srcState && srcState->ir && srcState->ir->getNumSamples() > 0 && srcState->sampleRate > 0.0)
        {
            const int channels = srcState->ir->getNumChannels();
            const int length   = srcState->ir->getNumSamples();
            updateIRState(*srcState->ir, srcState->sampleRate, srcState->additionalAttenuationDb, srcState->irFreqPeakGainDb, srcState->blockSize);
            juce::Logger::writeToLog("[CONV_IR] transferIRStateFrom: IR transferred ch="
                + juce::String(channels) + " len=" + juce::String(length)
                + " sr=" + juce::String(srcState->sampleRate, 1)
                + " block=" + juce::String(srcState->blockSize)
                + " gen=" + juce::String(static_cast<juce::int64>(srcState->generation)));
        }
        else
        {
            juce::Logger::writeToLog("[CONV_IR] transferIRStateFrom: no IR data to transfer");
        }
        source.releaseIRState(srcState);
    }

    [[nodiscard]] double getCurrentIRScale() const noexcept { return convo::consumeAtomic(currentIRScale, std::memory_order_acquire); } // acquire: apply/load 側 release と HB
    std::atomic<double> currentIRScale { 1.0 }; // IRのスケールファクター (Auto Makeup + Safety Margin)
    convo::ScopedAlignedPtr<float> cachedFFTBuffer; // FFT計算用キャッシュ (Message Thread)
    int cachedFFTBufferCapacity = 0;
    convo::ScopedAlignedPtr<float> cachedLinearMagsBuffer; // スムージング入力用キャッシュ
    convo::ScopedAlignedPtr<float> cachedSmoothedMagsBuffer; // スムージング出力用キャッシュ
    int cachedMagnitudeBufferCapacity = 0;
    std::atomic<double> currentSampleRate { 0.0 };
    // work60: 現在のcallbackSeq/Cpu（AudioBlockからdsp->process()直前に設定）
    std::atomic<uint64_t> currentCallbackSeq { 0 };
    std::atomic<uint32_t> currentCpu { UINT32_MAX };

    convo::ScopedDftiDescriptor fftHandle;
    int fftHandleSize = 0;

    //----------------------------------------------------------
    // Dry信号バッファ（Mix用）
    //----------------------------------------------------------
    juce::AudioBuffer<double> dryBuffer;
    convo::ScopedAlignedPtr<double> dryBufferStorage[2]; // Aligned storage for dryBuffer
    int dryBufferCapacity = 0;
    juce::AudioBuffer<double> smoothingBuffer; // スムーシングゲイン計算用 (Audio Threadでのメモリ確保回避)
    convo::ScopedAlignedPtr<double> smoothingBufferStorage[2]; // Aligned storage for smoothingBuffer
    int smoothingBufferCapacity = 0;

    // クロスフェード用バッファ
    juce::AudioBuffer<double> oldDryBuffer;
    convo::ScopedAlignedPtr<double> oldDryBufferStorage[2];
    int oldDryBufferCapacity = 0;

    // Wet信号用一時バッファ (StereoConvolver::process用)
    convo::ScopedAlignedPtr<double> wetBufferStorage[2];
    int wetBufferCapacity = 0;

    // ★ M-05: レイテンシクロスフェード用ゲインランプバッファ (wetBuf[0]流用の解消)
    convo::ScopedAlignedPtr<double> delayFadeRampBuffer;
    int delayFadeRampCapacity = 0;

    //----------------------------------------------------------
    // 準備完了フラグ
    //----------------------------------------------------------
    std::atomic<bool> isPrepared { false };
    bool visualizationEnabled = true; // Default true (for UI instance)
    std::atomic<int> currentBufferSize { 0 }; // prepareToPlay (Message Thread) で書き込み、Rebuild Worker Thread から読まれるためアトミック

    //----------------------------------------------------------
    // Phase 3: IR Cache
    //----------------------------------------------------------
    struct IRCacheKey {
        uint64_t fileHash;
        double sampleRate;
        PhaseMode phaseMode;
        float f1, f2;
        int targetLength;

        bool operator<(const IRCacheKey& other) const {
            if (fileHash != other.fileHash) return fileHash < other.fileHash;
            if (sampleRate != other.sampleRate) return sampleRate < other.sampleRate;
            if (phaseMode != other.phaseMode) return phaseMode < other.phaseMode;
            if (f1 != other.f1) return f1 < other.f1;
            if (f2 != other.f2) return f2 < other.f2;
            return targetLength < other.targetLength;
        }
    };



    struct CacheEntry {
        std::unique_ptr<juce::AudioBuffer<double>> ir;
        std::vector<convo::SecondOrderAllpass> allpassSections;
        uint32_t lastUsedTime;
    };

    std::map<IRCacheKey, CacheEntry> irCache;
    juce::CriticalSection cacheMutex;
    static constexpr size_t MAX_CACHE_ENTRIES = 8;
    void evictOldestCacheEntry();

    static juce::AudioBuffer<double> convertToMixedPhase(ConvolverProcessor* owner,
                                                         uint64_t fileHash,
                                                         const juce::AudioBuffer<double>& linearIR,
                                                         const juce::AudioBuffer<double>& minimumIR,
                                                         double sampleRate,
                                                         double transitionLoHz,
                                                         double transitionHiHz,
                                                         double tau,
                                                         const std::function<bool()>& shouldExit,
                                                         bool* wasCancelled,
                                                         std::function<void(float)> progressCallback = nullptr);

    static juce::AudioBuffer<double> convertToMixedPhaseAllpass(ConvolverProcessor* owner,
                                                                 uint64_t fileHash,
                                                                 const juce::AudioBuffer<double>& linearIR,
                                                                 const juce::AudioBuffer<double>& minimumIR,
                                                                 double sampleRate,
                                                                 double transitionLoHz,
                                                                 double transitionHiHz,
                                                                 double tau,
                                                                 const std::function<bool()>& shouldExit,
                                                                 bool* wasCancelled,
                                                                 std::function<void(float)> progressCallback = nullptr);

    static juce::AudioBuffer<double> convertToMixedPhaseFallback(const juce::AudioBuffer<double>& linearIR,
                                                                 const juce::AudioBuffer<double>& minimumIR,
                                                                 double sampleRate,
                                                                 double transitionLoHz,
                                                                 double transitionHiHz,
                                                                 double tau,
                                                                 const std::function<bool()>& shouldExit,
                                                                 bool* wasCancelled);

    convo::aligned_unique_ptr<IRConverter> irConverter;
    convo::aligned_unique_ptr<CacheManager> cacheManager;
    std::unique_ptr<ProgressiveUpgradeThread> upgradeThread;
    std::atomic<bool> writerActive { false };
    std::atomic<uint64_t> activeCacheKey { 0 };
    std::atomic<int> activeCacheFFTSize { 0 };

    // RCU 管理 (StereoConvolver 用)
    // 世代カウンター (init=1: 初回 prepare 後の最初の process() でブロックをクリアするため)
    std::atomic<uint64_t> firstProcessCallGen { 1 };
    // RT-local 世代追跡 (非atomic, RT スレッドのみアクセス)
    uint64_t m_firstProcessCallGenSeen       { 0 };
    uint64_t m_latencyResetPendingGenSeen    { 0 };
    uint64_t m_latencyChangeRequestedGenSeen { 0 };
    uint64_t m_smoothingTimeChangePendingGenSeen { 0 };
    uint64_t m_mixSmootherResetPendingGenSeen { 0 };
    // N1: バイパス切替フェードの状態（Audio Thread のみが触る）
    bool m_lastBypassedState { false };
    bool m_bypassCrossfadeActive { false };
    // [P1-15] 内部 epoch 管理用 (Convolver 独自ドメイン)
    // ★ domain tag (v2.9): reader 専用。退役キューは使わないため「意図的に未特定」。
    convo::EpochDomain m_epochDomain { convo::RetireDomainId::Unknown };
    // DSP_THREAD_STATE: Audio Thread process() で使用するRCU reader。
    // ★ Phase 4A (v3.2.2 §16.8.4): タグは "ConvolverRuntime" を ctor で解決する。
    convo::RCUReader runtimeRcuReader { m_epochDomain,
                                        convo::readerTagTable().resolve ("ConvolverRuntime") };

    void retireStereoConvolver(StereoConvolver* conv, uint64_t retireEpoch);

    // ── Phase 0: Epoch-based RCU メンバー ──
    std::atomic<convo::ConvolverState*> convolverState { nullptr };
    // DeferredFreeThread: 旧 ConvolverState を Audio Thread 外で安全に解放する専用スレッド
    // prepareToPlay() で生成、releaseResources() で停止・破棄する。
    convo::aligned_unique_ptr<convo::DeferredFreeThread> deferredFreeThread;
    // GenerationManager: IR ロードタスクの世代管理（陳腐化チェック用）
    GenerationManager convolverStateGeneration;

    // ★ C-09 (2026-12-04): JUCE_DECLARE_WEAK_REFERENCEABLE を削除した。
    //   juce::WeakReference はスレッドセーフではなく、get() と clear() が別スレッドで
    //   並行すると data race / UAF になる。callback の owner アクセスは
    //   ownerLease_（core/OwnerLease.h）へ一本化した。ConvolverProcessor を指す
    //   juce::WeakReference を使うコードは存在しない（ScopedEpochReaderStructuralTests が検査する）。
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(ConvolverProcessor)

};
#pragma warning(pop) // C4324 suppression scope end: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
