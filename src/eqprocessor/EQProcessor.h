//============================================================================
#pragma once
// EQProcessor.h ── v0.2 (JUCE 8.0.12対応)
//
// 20バンドパラメトリックイコライザー処理クラス
//
// ■ スレッドセーフ設計 (Lock-free Parameter Update):
//   - パラメータ変更: UIスレッドから setBandXxx() を呼び出し、内部で新しい BandNode を作成して atomic に差し替えます (RCUパターン)。
//   - 係数更新: Audio Thread 側は atomic load で最新の BandNode を取得して処理します。ロックフリーで安全に更新が反映されます。
//   - パラメータ読み取り: std::atomic なので Audio Thread から安全に読み取れます。
//
// ■ フィルタ実装:
//   - TPT (Topology-Preserving Transform) SVF を使用
//   - 時間変化に強く、係数変調時のノイズが少ない
//   - SVF係数: Vadim Zavalishin "The Art of VA Filter Design" の式を元に計算
//   - Biquad係数(UI描画用): Audio EQ Cookbook (RBJ) の式で計算
//
// ■ サンプルレート変更時:
//   - prepareToPlay() で検知し、フィルタ状態をリセットする
//   - 古いサンプルレートで計算された係数を使い続けると
//     音が不安定になる
//============================================================================

#include <JuceHeader.h>
#include <atomic>
#include <cstdint>
#include <complex>
#include <array>
#include <vector>
#include <memory>
#include <cmath>
#include <cstring>
#include <mutex>
#include "core/EQParameters.h"
#include "core/EpochDomain.h"
#include "core/RCUReader.h"
#include "core/ScopedEpochReader.h"
#include "audioengine/ISRRetireRouter.h"
#include "AlignedAllocation.h"
#include "DspNumericPolicy.h"

namespace convo::isr { class RuntimeIntentCoordinator; }
namespace convo::isr { class ISRRetireRouter; }

//--------------------------------------------------------------
// バンドタイプ列挙型
//--------------------------------------------------------------
enum class EQBandType
{
    LowShelf,   // ロー・シェルフ
    Peaking,    // ピーキング（中域山形）
    HighShelf,  // ハイ・シェルフ
    LowPass,    // ローパス
    HighPass    // ハイパス
};

//--------------------------------------------------------------
// チャンネルモード列挙型
//--------------------------------------------------------------
enum class EQChannelMode
{
    Stereo, // ステレオ（両方）
    Left,   // 左チャンネルのみ
    Right,  // 右チャンネルのみ
    Mid,    // Mid成分のみ（M/S処理時）
    Side    // Side成分のみ（M/S処理時）
};

//--------------------------------------------------------------
// 単一バンドのパラメータ
// 各フィールドが個別に atomic → オーディオスレッドで読み取り安全
//--------------------------------------------------------------
struct EQBandParams
{
    float frequency{ 1000.0f }; // 中心周波数 [Hz]
    float gain    { 0.0f   }; // ゲイン [dB]
    float q       { 0.707f }; // Q値
    bool  enabled { true   }; // 有効/無効

    EQBandParams() = default;

    EQBandParams(const EQBandParams& other)
        : frequency(other.frequency),
          gain(other.gain),
          q(other.q),
          enabled(other.enabled)
    {
    }

    EQBandParams& operator=(const EQBandParams&) = default;
};

//--------------------------------------------------------------
// EQフィルタ係数 (SVF: Audio Processing)
//--------------------------------------------------------------
struct EQCoeffsSVF
{
    // Vadim Zavalishin "The Art of VA Filter Design" に基づくトポロジー保存変換係数。
    double g = 0.0, k = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    double m0 = 1.0, m1 = 0.0, m2 = 0.0;
};

//--------------------------------------------------------------
// EQフィルタ係数 (Biquad: 解析/描画用)
//--------------------------------------------------------------
struct EQCoeffsBiquad
{
    // 周波数応答曲線の計算（getMagnitude）に使用する。
    double b0 = 1.0, b1 = 0.0, b2 = 0.0;
    double a0 = 1.0, a1 = 0.0, a2 = 0.0;
};

#include "audioengine/AtomicAccess.h"
#include "audioengine/RuntimeBuildTypes.h"

//--------------------------------------------------------------
// EQCoeffCache: 係数キャッシュ（DSPHandle管理）
// v20.2.6: RefCountedDeferred → DSPHandleRuntime 移行 (P0-2)
//
// 複数のスナップショット間で同一EQパラメータの係数を共有し、
// CPU/メモリ効率を向上させる不変キャッシュ
// ライフサイクル管理は DSPHandleRuntime が担当する。
//--------------------------------------------------------------
//--------------------------------------------------------------
// EQCoeffKey: 係数キャッシュの同一性判定キー
//   float は符号を保持した canonical bits（±0 は 0、NaN は単一表現）で持つ。
//   係数生成に影響する値だけを含み、比較とハッシュの両方で同じ表現を使う。
//--------------------------------------------------------------
struct EQCoeffKey
{
    std::array<std::uint32_t, 20> frequencyBits {};
    std::array<std::uint32_t, 20> gainBits {};
    std::array<std::uint32_t, 20> qBits {};
    std::array<std::uint8_t, 20> enabled {};
    std::array<std::uint8_t, 20> type {};
    std::array<std::uint8_t, 20> channelMode {};
    std::uint32_t totalGainBits = 0;
    std::uint32_t saturationBits = 0;
    std::uint8_t agcEnabled = 0;
    std::uint8_t filterStructure = 0;
    std::uint64_t sampleRateBits = 0;
    std::int32_t maxBlockSize = 0;

    bool operator==(const EQCoeffKey&) const noexcept = default;
};

#pragma warning(push)
#pragma warning(disable : 4324) // C4324を抑制 - struct padding due to alignment
struct alignas(64) EQCoeffCache
{
    EQCoeffsSVF coeffs[20];              // SVF係数 (20バンド)
    bool bandActive[20] = {};            // バンド有効フラグ
    int channelModes[20] = {};           // チャンネルモード (0:Stereo, 1:Left, 2:Right)
    int filterStructure = 0;             // 0:Serial, 1:Parallel

    // メタデータ
    uint64_t paramsHash = 0;             // パラメータハッシュ値
    EQCoeffKey key {};                   // 係数生成に用いたパラメータの正規化キー
    double sampleRate = 0.0;             // サンプリングレート
    int maxBlockSize = 0;                // 最大ブロックサイズ
    uint64_t generation = 0;             // 世代番号

    EQCoeffCache() = default;
    ~EQCoeffCache() = default;
    EQCoeffCache(const EQCoeffCache&) = delete;
    EQCoeffCache& operator=(const EQCoeffCache&) = delete;
};
#pragma warning(pop)

//--------------------------------------------------------------
// EQプロセッサークラス
//--------------------------------------------------------------
class EQProcessor : public juce::ChangeBroadcaster
{
public:
    enum class FilterStructure
    {
        Serial,
        Parallel
    };

    static constexpr int NUM_BANDS        = 20;  // 20バンドパラメトリックEQ
    static constexpr int MAX_CHANNELS     = 2;   // ステレオ対応
    static constexpr int kFilterChannels  = 4;   // L=0, R=1, Mid=2, Side=3

    // ── デフォルト値 ──
    static constexpr float DEFAULT_FREQS[NUM_BANDS] = {
        25.0f, 40.0f, 63.0f, 100.0f, 160.0f,
        250.0f, 400.0f, 630.0f, 1000.0f, 1600.0f,
        2500.0f, 4000.0f, 6300.0f, 10000.0f, 11000.0f,
        12500.0f, 14000.0f, 16500.0f, 18000.0f, 19500.0f
    };
    static constexpr float DEFAULT_Q = 0.707f;

    // ── AGC定数 ──
    static constexpr double AGC_ATTACK_TIME_SEC   = 0.2; // エンベロープ追従アタック時定数 (0.2s) - 200msに延長（ブロックRMSリップル抑制のため）
    static constexpr double AGC_RELEASE_TIME_SEC  = 2.0; // エンベロープ追従リリース時定数 (2.0s) - 緩やかなリリースでポンピング抑制
    static constexpr double AGC_SMOOTH_TIME_SEC   = 0.2; // ゲイン変化スムーシング時定数 (0.2s)
    static constexpr float AGC_MIN_GAIN    = 0.06f; // 最小ゲイン制限 (~ -24dB)
    static constexpr float AGC_MAX_GAIN    = 16.0f; // 最大ゲイン制限 (~ +24dB)

    // ── DSPパラメータ制限 ──
    static constexpr float DSP_MIN_FREQ = 20.0f;
    static constexpr float DSP_MAX_FREQ = 20000.0f;
    static constexpr float DSP_MAX_FREQ_NYQUIST_RATIO = 0.95f;
    static constexpr float DSP_MIN_Q = 0.01f;
    static constexpr float DSP_MAX_Q = 20.0f;
    static constexpr float DSP_MIN_GAIN_DB = -48.0f;
    static constexpr float DSP_MAX_GAIN_DB = 48.0f;

    EQProcessor();
    ~EQProcessor();

        //----------------------------------------------------------
        // prepareToPlay: サンプルレート・バッファサイズ変更時に呼ぶ
        // フィルタ状態をリセットし、係数再計算を強制する
        //----------------------------------------------------------
    void prepareToPlay(double sampleRate, int newMaxInternalBlockSize);

    // ★ Gate 1: RCU 入場に失敗して状態参照をスキップした回数（診断用）
    [[nodiscard]] std::uint32_t unprotectedReadCount() const noexcept
    {
        return unprotectedReadCount_.load(std::memory_order_relaxed);
    }

    //----------------------------------------------------------
    // process: オーディオスレッドから呼ばれる
    // ロック・new・I/O・待機（IR再ロード等）禁止
    //----------------------------------------------------------
    void process(juce::dsp::AudioBlock<double>& block);
    void process(juce::dsp::AudioBlock<double>& block,
                 const convo::EQParameters& eqParams,
                 const EQCoeffCache* coeffCache);
    void releaseResources();

    //----------------------------------------------------------
    // ★ 段階① (2026-11-11, Owner 承認): EQ ドメイン reclaim ドライバ
    //   - 呼出し元は AudioEngine::timerCallback（100 ms 周期）のみ。
    //   - **Message Thread 専用**。Audio Thread から呼ばない（呼ばれたら何もせず拒否する）。
    //   - `m_epochAdvancePending` が true のときだけ epoch を前進させる。
    //   - pending が false でも、D/Q/E/T に滞留があれば reclaim のみ実行する。
    //   - 滞留判定は lock-free API（pendingRetireCount / residentCountAtomic）のみ。
    //   - 新規 timer / thread / authority は追加しない。既存 flush の挙動は変えない。
    //----------------------------------------------------------
    // ★ 段階① v2 (2026-11-11, Owner 承認「案 2」): publish 理由は**引数で明示**する。
    //   デフォルト引数は設けない（指定漏れをコンパイルで検出する）。タグ共有は廃止。
    enum class PublishReason : std::uint8_t
    {
        Prepare      = 0,   // prepareToPlay による呼出し
        Release      = 1,   // releaseResources による呼出し（終了処理を意味しない）
        TimerPending = 2,   // タイマードライバが pending を消費（flush は呼ばない）
        Explicit     = 3    // 上記以外の明示的な直接呼出し
    };

    void driveRetireReclaimNonRt() noexcept;

    // ★ Phase 3A (P0-A): CoordinatorLoop 専用の Non-RT 入口。
    //   呼出し可能なスレッドは CoordinatorLoop（非 RT）だけ。Message Thread の assertion と
    //   m_driverOffThreadRejects の計数は既存入口に残したまま、この入口では行わない。
    //   前提: reader 保護区間内で呼ぶ（epoch 前進は reclaim の安全条件を弱めない）。
    void driveRetireReclaimFromCoordinatorNonRt() noexcept;

private:
    // 両入口の共通本体（pending 時は epoch 前進 + reclaim、滞留時は reclaim のみ）。
    void driveRetireReclaimCore() noexcept;

public:

    // ドライバの診断スナップショット（読み取り専用・Message Thread 専用）。
    struct RetireDriverStats
    {
        std::uint32_t publishTimerPending = 0;   // publish 理由: タイマー経由の pending 消費
        std::uint32_t publishPrepare      = 0;   // publish 理由: prepareToPlay 経由
        std::uint32_t publishRelease      = 0;   // publish 理由: releaseResources 経由
        std::uint32_t publishExplicit     = 0;   // publish 理由: 明示的な直接呼出し
        std::uint32_t reclaimOnlyRuns     = 0;   // pending なし・滞留ありで reclaim のみ実行
        std::uint32_t idleTicks           = 0;   // pending なし・滞留なし（何もしない）
        std::uint32_t offThreadRejects    = 0;   // Message Thread 以外から呼ばれて拒否した回数
        std::uint64_t currentEpoch        = 0;   // 現在の EQ ドメイン epoch
        std::uint32_t pendingRetire       = 0;   // D キュー滞留（lock-free）
        std::uint32_t resident            = 0;   // Q+E+T 滞留（lock-free）
    };
    [[nodiscard]] RetireDriverStats retireDriverStats() const noexcept;

    // [WORK113-17 Phase 2-1] NonRT: World 投影の totalGainDb を既存 publish 機構へ反映する。
    //   （INV-EQ-GAIN-001/002/004/005。dB→linear 変換は本関数内＝NonRT のみ。
    //    RT は従来どおり totalGainTarget linear 値の参照のみ。）
    void applyTotalGainDbNonRt(float gainDb) noexcept
    {
        ASSERT_NON_RT_THREAD();
        storeTotalGainDb(gainDb);
    }

    // バイパス制御
    void setBypass(bool shouldBypass) { convo::publishAtomic(bypassRequested, shouldBypass, std::memory_order_release); } // release: prepareToPlay/process の bypassRequested acquire と HB
    bool isBypassed() const { return convo::consumeAtomic(bypassRequested, std::memory_order_acquire); }               // acquire: setBypass の release と HB し最新バイパス状態を観測
    // RT スレッド専用バイパスセッター（atomic write 禁止のため shadow に直書き）
    void setBypassFromRT(bool b) noexcept { m_rtBypassShadow = b; }

    //----------------------------------------------------------
    // パラメータ変更 (UIスレッドから呼ぶ)
    //----------------------------------------------------------
    void setBandFrequency(int band, float freq);
    void setBandGain    (int band, float gainDb);
    void setBandQ       (int band, float q);
    void setBandEnabled (int band, bool enabled);

    // トータルゲイン・AGC
    void setTotalGain(float gainDb);
    float getTotalGain() const;
    void setAGCEnabled(bool enabled);
    bool getAGCEnabled() const;
    const double* getAgcAttackCoeffTable() const noexcept { return agcAttackCoeffTable.get(); }
    const double* getAgcReleaseCoeffTable() const noexcept { return agcReleaseCoeffTable.get(); }
    const double* getAgcSmoothCoeffTable() const noexcept { return agcSmoothCoeffTable.get(); }
    int getAgcCoeffTableCapacity() const noexcept { return agcCoeffTableCapacity; }

#if defined(CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS) && CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // ★ D162-1R-B: EQ バッファの実ヒープサイズ（bytes）を DIAG 専用で返す。
    //   prepareToPlay で確保された capacity メンバの実測値の合算（推定値を含まない）。
    //   挙動変更なし・読み取りのみ。DIAG 構成でのみコンパイルされる。
    [[nodiscard]] size_t diagFootprintBytes() const noexcept
    {
        constexpr size_t sampleBytes = sizeof(double);
        size_t total = 0;
        if (scratchBuffer.get() != nullptr) total += static_cast<size_t>(scratchCapacity) * sampleBytes;
        if (dryBypassBuffer.get() != nullptr) total += static_cast<size_t>(dryBypassCapacity) * sampleBytes;
        if (parallelInputBuffer.get() != nullptr) total += static_cast<size_t>(parallelBufferCapacity) * sampleBytes;
        if (parallelWorkBuffer.get() != nullptr) total += static_cast<size_t>(parallelBufferCapacity) * sampleBytes;
        if (parallelAccumBuffer.get() != nullptr) total += static_cast<size_t>(parallelBufferCapacity) * sampleBytes;
        if (structureOldOutBuffer.get() != nullptr) total += static_cast<size_t>(structureXfadeBufferCapacity) * sampleBytes;
        if (structureNewOutBuffer.get() != nullptr) total += static_cast<size_t>(structureXfadeBufferCapacity) * sampleBytes;
        if (msWorkBuffer.get() != nullptr) total += static_cast<size_t>(msWorkCapacity) * sampleBytes;
        if (agcAttackCoeffTable.get() != nullptr) total += static_cast<size_t>(agcCoeffTableCapacity) * sampleBytes;
        if (agcReleaseCoeffTable.get() != nullptr) total += static_cast<size_t>(agcCoeffTableCapacity) * sampleBytes;
        if (agcSmoothCoeffTable.get() != nullptr) total += static_cast<size_t>(agcCoeffTableCapacity) * sampleBytes;
        return total;
    }
#endif

    // ★ STG-11-D1: EQ-owned retire router の test/diagnostic observation。
    //   Logic-neutral（読み取りのみ）。production の判定はこれらに依存しない。
    //   diagFootprintBytes() と同一の診断ゲッター規約。
    [[nodiscard]] std::uint32_t eqOwnedPendingRetire() const noexcept
    {
        return m_ownedRetireRouter.pendingRetireCount();
    }
    [[nodiscard]] std::size_t eqOwnedQuarantineResident() const noexcept
    {
        return m_ownedRetireRouter.quarantineResidentCount();
    }
    [[nodiscard]] std::size_t eqOwnedEmergencyResident() const noexcept
    {
        return m_ownedRetireRouter.emergencyQuarantineResidentCount();
    }
    [[nodiscard]] std::size_t eqOwnedTerminalResident() const noexcept
    {
        return m_ownedRetireRouter.terminalReclaimResidentCount();
    }
    [[nodiscard]] std::uint64_t eqRetireDropCount() const noexcept
    {
        return convo::consumeAtomic(m_retireDropCount, std::memory_order_acquire);
    }
    [[nodiscard]] std::uint64_t eqPrivateEpoch() const noexcept
    {
        return m_epochDomain->currentEpoch();
    }
    [[nodiscard]] std::uint64_t eqOwnedRouterEpoch() const noexcept
    {
        return m_ownedRetireRouter.currentEpoch();
    }

    // フィルタータイプ変更
    void setBandType(int band, EQBandType type);
    EQBandType getBandType(int band) const;

    // チャンネルモード変更
    void setBandChannelMode(int band, EQChannelMode mode);
    EQChannelMode getBandChannelMode(int band) const;

    // 追加DSP設定
    void setNonlinearSaturation(float value) noexcept;
    float getNonlinearSaturation() const noexcept;
    void setFilterStructure(FilterStructure mode) noexcept;
    FilterStructure getFilterStructure() const noexcept;

    //----------------------------------------------------------
    // v2.3 EQCoeffCache 生成インターフェース
    //----------------------------------------------------------
    static uint64_t computeParamsHash(const convo::EQParameters& params,
                                      double sampleRate,
                                      int maxBlockSize) noexcept;
    static EQCoeffCache* createCoeffCache(
        const convo::EQParameters& eqParams,
        double sampleRate,
        int maxBlockSize,
        uint64_t generation) noexcept;

    // 係数キャッシュの同一性判定（符号保持・±0/NaN 正規化）
    static std::uint32_t canonicalFloatBits(float value) noexcept;
    static EQCoeffKey makeCacheKey(const convo::EQParameters& params,
                                   double sampleRate,
                                   int maxBlockSize) noexcept;
    static std::uint64_t hashCacheKey(const EQCoeffKey& key) noexcept;
    static bool cacheKeyMatches(const EQCoeffCache& cache, const EQCoeffKey& key) noexcept;
    static std::uint64_t probeCacheHash(std::uint64_t baseHash, int probe) noexcept;

    //----------------------------------------------------------
    // パラメータ読み取り (UIスレッドで表示に使用)
    //----------------------------------------------------------
    EQBandParams getBandParams(int band) const;

    //----------------------------------------------------------
    // 状態リセット
    //----------------------------------------------------------
    void reset();

    //----------------------------------------------------------
    // デフォルト値リセット
    //----------------------------------------------------------
    void resetToDefaults();

    //----------------------------------------------------------
    // 状態構造体
    //----------------------------------------------------------
    struct BandNode
    {
        EQCoeffsSVF coeffs;
        bool active;
        EQChannelMode mode;
    };

    struct EQState
    {
        std::array<EQBandParams, NUM_BANDS> bands;
        std::array<EQBandType, NUM_BANDS> bandTypes;
        std::array<EQChannelMode, NUM_BANDS> bandChannelModes;
        float totalGainDb = 0.0f;
        bool agcEnabled = false;
        float nonlinearSaturation = 0.2f;
        int filterStructure = 0; // 0: Serial, 1: Parallel

        convo::EQParameters toEQParameters() const;

        // Explicitly define the copy constructor
        EQState() = default;

        EQState(const EQState& other)
            : bands(other.bands),
              bandTypes(other.bandTypes),
              bandChannelModes(other.bandChannelModes),
              totalGainDb(other.totalGainDb),
              agcEnabled(other.agcEnabled),
              nonlinearSaturation(other.nonlinearSaturation),
              filterStructure(other.filterStructure)
        {
        }

        // Explicitly define the move constructor
        EQState(EQState&& other)
            : bands(std::move(other.bands)),
              bandTypes(std::move(other.bandTypes)),
              bandChannelModes(std::move(other.bandChannelModes)),
              totalGainDb(other.totalGainDb),
              agcEnabled(other.agcEnabled),
              nonlinearSaturation(other.nonlinearSaturation),
              filterStructure(other.filterStructure)
        {
        }

        EQState& operator=(const EQState& other)
        {
            if (this != &other)
            {
                bands             = other.bands;
                bandTypes         = other.bandTypes;
                bandChannelModes  = other.bandChannelModes;
                totalGainDb       = other.totalGainDb;
                agcEnabled        = other.agcEnabled;
                nonlinearSaturation = other.nonlinearSaturation;
                filterStructure   = other.filterStructure;
            }
            return *this;
        }

        EQState& operator=(EQState&& other)
        {
            if (this != &other)
            {
                bands             = std::move(other.bands);
                bandTypes         = std::move(other.bandTypes);
                bandChannelModes  = std::move(other.bandChannelModes);
                totalGainDb       = other.totalGainDb;
                agcEnabled        = other.agcEnabled;
                nonlinearSaturation = other.nonlinearSaturation;
                filterStructure   = other.filterStructure;
            }
            return *this;
        }
    };

    //----------------------------------------------------------
    // 状態スナップショット取得 (AudioEngine用)
    //----------------------------------------------------------
    EQState* getEQState() const;  // 生ポインタ (所有権は共有せず、ライフタイムは currentStateBits に依存)
    const EQState* getEQStateSnapshot() const { return getEQState(); }

    // ── A-closure (reader safety): non-RT reader scope ────────────────────────
    //   getEQState() が返す生ポインタを *dereference する* 呼び出し側は、
    //   この guard を取得してから load し、deref が終わるまで保持すること。
    //   理由: メッセージ/ワーカースレッドが EBR reader slot を持たないまま
    //   「unlink 前に publish された値」を load し、その後に reclaim が走ると
    //   deref 中に delete され得る（getMinReaderEpoch が読者不在と誤認する）。
    //   guard が slot を保持している間は retireEpoch < minReaderEpoch が成立
    //   しないため、当該オブジェクトは解放されない。
    //   active()==false（shutdown 後・slot 枯渇）なら deref せず安全側に倒すこと。
    [[nodiscard]] convo::ScopedEpochReader acquireReadGuard(const char* tag = nullptr) const noexcept
    {
        // ★ Phase 4A (v3.2.2 §16.8.3): 文字列入口は非 RT 専用。
        ASSERT_NON_RT_THREAD();
        // The epoch domain is a synchronization primitive: entering a reader slot does not
        // mutate the observable EQ state. A const unique_ptr still yields a non-const T&,
        // so neither mutable (LINT-AE-011) nor const_cast (LINT-AE-013) is needed.
        return convo::ScopedEpochReader (*m_epochDomain, tag);
    }

    // ★ Phase 4A (v3.2.2 §16.8.4): RT 可の ID 入口。文字列・ハッシュ・テーブルに触らない。
    [[nodiscard]] convo::ScopedEpochReader acquireReadGuardById(std::uint32_t tagId) const noexcept
    {
        return convo::ScopedEpochReader::fromTagId (*m_epochDomain, tagId);
    }
    bool getAndClearPendingAGCChange() noexcept
    {
        return convo::exchangeAtomic(m_pendingAGCChange, false, std::memory_order_acq_rel); // acq_rel: acquire で setAGCEnabled の publishAtomic release と HB; release で次回呼び出しの acquire と HB
    }

    //----------------------------------------------------------
    // プリセット読み込み (AudioEngine::prepareToPlayから呼ばれる)
    //----------------------------------------------------------
    void loadPreset(int index);

    //----------------------------------------------------------
    // テキストファイルからプリセット読み込み
    //----------------------------------------------------------
    bool loadFromTextFile(const juce::File& file);

    //----------------------------------------------------------
    // 状態管理 (ZLEqualizerスタイル)
    //----------------------------------------------------------
    juce::ValueTree getState() const;
    void setState (const juce::ValueTree& state);

    void cleanup();

    //----------------------------------------------------------
    // 係数計算ヘルパー (static public)
    // 外部からの応答曲線計算などに使用
    //----------------------------------------------------------
    static EQCoeffsSVF    calcSVFCoeffs   (EQBandType type, float freq, float gainDb, float q, double sr) noexcept;
    static EQCoeffsBiquad calcBiquadCoeffs(EQBandType type, float freq, float gainDb, float q, double sr) noexcept;

    static void validateAndClampParameters(float& freq, float& gainDb, float& q, double sr) noexcept;
    static float getMagnitudeSquared(const EQCoeffsBiquad& coeffs, float freq, float sampleRate) noexcept;
    static float getMagnitudeSquared(const EQCoeffsBiquad& coeffs, const std::complex<double>& z) noexcept;


    static EQCoeffsBiquad svfToDisplayBiquad(const EQCoeffsSVF& svf) noexcept;

    //==============================================================================
    // ★ v14.35: SampleOrigin — 評価点の origin（粗探索/適応サンプリングの区別）。デバッグ用
    //==============================================================================
    struct SampleOrigin {
        enum Type : uint8_t { Unknown = 0, Coarse = 1, Adaptive = 2, Union = 3 };
        Type type = Unknown;
        int bandIndex = -1;        // ★ v14.39: バンドインデックス。Union 型の場合は -1
        int sampleIndex = -1;      // ★ v14.42: 配列内インデックス（Coarse=0..599, Adaptive/Union=0..N-1）
    };

    //==============================================================================
    // ★ v14.7: PeakInfo — ピーク情報（ゲイン、周波数、origin）
    //==============================================================================
    struct PeakInfo {
        float gainDb = 0.0f;      // ゲイン（dB）
        float freqHz = 0.0f;      // 当該ゲインが現れる周波数
        SampleOrigin origin;       // 評価点の origin
    };

    //==============================================================================
    // ★ v14.7: EQAnalysisResult — EQ 最大ゲイン推定の戻り値（二層構造）
    //==============================================================================
    struct EQAnalysisResult {
        PeakInfo measured;               // 実測最大ピーク（粗探索＋放物線補間の最大値）
        float measuredRawGainDb = 0.0f;  // ★ v14.47: 放物線補間前の measured 生値（dB）
        PeakInfo upperBound;             // 安全側上界の最大値（Π(1+|Hi-1|) の dB 値）
        float maxActiveQ = 0.0f;         // ブースト対象バンド（isBoosting()==true）中の最大Q値
        convo::EqGainAlgorithm algorithm = convo::EqGainAlgorithm::TriangleProductV1;
    };

    // ★ v14.30: 複素応答を使用した推定最大ゲイン計算（旧 computeEstimatedMaxGainDb を置換）
    //   processingRate = sr * resolvedOsFactor（呼出し側（Builder）の責務）
    [[nodiscard]] EQAnalysisResult computeEstimatedMaxGainComplex(
        const EQState& state, double processingRate) const;

    // Retire authority: set coordinator for unified retire path
    void setRetireCoordinator(convo::isr::RuntimeIntentCoordinator* coordinator) noexcept
    {
        m_retireCoordinator = coordinator;
    }

    // [work21] ISRRetireRouter: unified retire API (Phase-C)
    void setRetireRouter(convo::isr::ISRRetireRouter* router) noexcept
    {
        m_retireRouter = router;
    }

private:
    //----------------------------------------------------------
    // プライベートヘルパー関数
    //----------------------------------------------------------

    // 【Fix Bug #7】totalGainDbTargetとtotalGainTargetを一括で更新するヘルパー。
    // Message Thread側でdB→linear変換(std::pow)を行い、Audio Threadは linear値のみ参照する。
    inline void storeTotalGainDb(float gainDb) noexcept
    {
        convo::publishAtomic(totalGainDbTarget, gainDb, std::memory_order_release);  // release: getState の acquire と HB しゲイン設定を公知
        convo::publishAtomic(totalGainTarget, juce::Decibels::decibelsToGain<double>(static_cast<double>(gainDb)), std::memory_order_release); // release: process() の totalGainTarget acquire と HB — RT はこの linear 値のみ参照
    }

    // サイレンス検出
    bool isBufferSilent(const juce::AudioBuffer<double>& buffer, int numSamples) const noexcept;
    bool isAudioBlockSilent(const juce::dsp::AudioBlock<double>& block, int numChannels, int numSamples) const noexcept;

    // 係数計算
    BandNode* createBandNode(int bandIndex, const EQState& state) const;
    void updateBandNode(int bandIndex);

    // スムージング処理
    //   const getter も EBR reader slot を enter/exit する必要がある。const な
    //   unique_ptr でも *ptr は非 const 参照を返すため、mutable (LINT-AE-011) も
    //   const_cast (LINT-AE-013) も使わずに済む。router より前に宣言し、
    //   初期化順で *m_epochDomain が router の参照先として有効になるようにする。
    // ★ domain tag (v2.9): EQ の epoch ドメイン
    std::unique_ptr<convo::EpochDomain> m_epochDomain { std::make_unique<convo::EpochDomain>(convo::RetireDomainId::EQ) };
    // ★ STG-11-D1 (Candidate B): EQ-owned retire router, bound to *m_epochDomain
    //   従来の stack-local router は関数 return で Q/E/T の ownership を失った。
    //   member lifetime により drain / destruction まで保持する。
    //   m_epochDomain より後に宣言し、provider が router より長生きする。
    //   ISRRetireRouter.* 自体は変更しない（D → Q → E → T の chain 維持）。
    convo::isr::ISRRetireRouter m_ownedRetireRouter { *m_epochDomain };
    // [P1-14] 遅延epoch進捗フラグ: パラメータ変更毎に advanceEpoch を呼ばず,
    //         フラグを立てて flushPendingEpochAdvance() で一括進捗する.
    std::atomic<bool> m_epochAdvancePending { false };
    // ★ 段階① (2026-11-11, Owner 承認): publish 理由と理由別カウンタ（診断・Message Thread 専用）。
    //   Audio Thread は触らない。カウンタは uint32 atomic（lock-free は static_assert 済み）。
    std::atomic<std::uint32_t> m_publishTimerPendingCount { 0 };
    std::atomic<std::uint32_t> m_publishPrepareCount { 0 };
    std::atomic<std::uint32_t> m_publishReleaseCount { 0 };
    std::atomic<std::uint32_t> m_publishExplicitCount { 0 };
    std::atomic<std::uint32_t> m_reclaimOnlyRuns { 0 };
    std::atomic<std::uint32_t> m_driverIdleTicks { 0 };
    std::atomic<std::uint32_t> m_driverOffThreadRejects { 0 };
    convo::isr::RuntimeIntentCoordinator* m_retireCoordinator{nullptr};
    // [work21] ISRRetireRouter: unified retire API (Phase-C)
    convo::isr::ISRRetireRouter* m_retireRouter{nullptr};
    std::atomic<std::uintptr_t> currentStateBits { 0 }; // uintptr_t-backed lock-free handle
    // DSP_THREAD_STATE: audio threadでのみ使用するRCU reader。
    // ★ Gate 1 (2026-11-11, Owner 承認): テスト専用アクセス（製品 API は追加しない）
    friend struct EQProcessorGate1TestAccess;

    // ★ Phase 4A (v3.2.2 §16.8.4): ScopedEpochReader / RCUReader のタグ ID。
    //   ctor 相当（メンバ初期化子）で非 RT 解決する。宣言順は reader より前。
    const std::uint32_t resetReadTagId_ { convo::readerTagTable().resolve ("Core:301") };
    const std::uint32_t getStateReadTagId_ { convo::readerTagTable().resolve ("Core:555") };
    const std::uint32_t prepareReadTagId_ { convo::readerTagTable().resolve ("Core:707") };
    const std::uint32_t getTotalGainReadTagId_ { convo::readerTagTable().resolve ("Core:825") };
    const std::uint32_t getBandTypeReadTagId_ { convo::readerTagTable().resolve ("Core:837") };
    const std::uint32_t getBandChannelModeReadTagId_ { convo::readerTagTable().resolve ("Core:849") };
    const std::uint32_t getBandParamsReadTagId_ { convo::readerTagTable().resolve ("Core:867") };
    const std::uint32_t coefficientsReadTagId_ { convo::readerTagTable().resolve ("Coefficients:70") };
    const std::uint32_t eqRcuReaderTagId_ { convo::readerTagTable().resolve ("EQProcess") };

    convo::RCUReader rcuReader { *m_epochDomain, eqRcuReaderTagId_ };
    std::atomic<std::uint32_t> unprotectedReadCount_ { 0 };   // ★ Gate 1 診断
    // ★ Gate 1: RT（Audio Thread）から fetch_add するため、lock-free であることを
    //   実行時ではなくコンパイル時に保証する（「atomic だから lock-free」とはみなさない）。
    static_assert(std::atomic<std::uint32_t>::is_always_lock_free,
                  "Gate1: unprotectedReadCount_ must be lock-free for RT use");
    // [work88 BUG-010] retire失敗時のドロップカウンタ（診断用）
    std::atomic<uint64_t> m_retireDropCount{0};

    bool enqueueDeferredDeleteWithFallback(void* ptr,
                                           void (*deleter)(void*),
                                           uint64_t epoch) noexcept;
    // [work37 Phase 1.4] 戻り値 bool に変更 (enqueueDeferredDeleteWithFallback 結果を伝播)
    bool retireEQStateDeferred(EQState* state) noexcept;
    bool retireBandNodeDeferred(BandNode* node) noexcept;
    // ★ [work85 T7] Shutdown 専用: Epoch 経由せず即時解放（Runtime 停止完了後のみ）
    void retireImmediateDuringShutdown(EQState* state) noexcept;
    void retireImmediateDuringShutdown(BandNode* node) noexcept;
    // [P1-14] 保留中の advanceEpoch を一括実行（理由必須・デフォルト引数なし）
    void flushPendingEpochAdvance(PublishReason reason) noexcept;

    void countPublishReason(PublishReason reason) noexcept;

    // ── 状態リセット要求 (Message Thread publish / Audio Thread consume-only) ──
    // high 32-bit: serial, low 32-bit: mask
    // [work89 R-3c・DOCUMENTED LIMITATION] serial は順序比較ではなく変更世代識別であり、
    // consumer は != 等価比較のみで検知するため、単純な 32bit wraparound（0xFFFFFFFF→0）
    // は順序判定を壊さない。ただし consumer が同一値を保持したまま 2^32 回以上の
    // publication が発生すると同一 serial 値が再利用され（ABA）、変更を見逃す理論的
    // 可能性が残る — 排除には publication 総数/consumer 停滞時間の有限上限証明が別途
    // 必要で未証明（REMEDIATION_PLAN_R123_20260910 §1.7）。publication source を大幅に
    // 拡張する（automation/MIDI/batch 等）場合は 64bit serial 化を前提条件とすること。
    std::atomic<std::uint64_t> bandResetPacked { 0 };
    std::atomic<std::uint64_t> agcResetSerial { 0 };

    static constexpr std::uint64_t makeBandResetPacked(std::uint32_t serial, std::uint32_t mask) noexcept
    {
        return (static_cast<std::uint64_t>(serial) << 32)
            | static_cast<std::uint64_t>(mask);
    }

    static constexpr std::uint32_t bandResetSerialFromPacked(std::uint64_t packed) noexcept
    {
        return static_cast<std::uint32_t>(packed >> 32);
    }

    static constexpr std::uint32_t bandResetMaskFromPacked(std::uint64_t packed) noexcept
    {
        return static_cast<std::uint32_t>(packed & static_cast<std::uint64_t>(0xFFFFFFFFu));
    }

    inline void requestBandReset(uint32_t mask) noexcept
    {
        if (mask == 0u)
            return;

        std::uint64_t expected = convo::consumeAtomic(bandResetPacked, std::memory_order_acquire); // acquire: 前回 CAS acq_rel と HB し最新 packed 値を観測
        for (;;)
        {
            const std::uint32_t currentSerial = bandResetSerialFromPacked(expected);
            const std::uint32_t currentMask = bandResetMaskFromPacked(expected);
            const std::uint32_t nextSerial = static_cast<std::uint32_t>(currentSerial + 1u);
            const std::uint32_t nextMask = static_cast<std::uint32_t>(currentMask | mask);
            const std::uint64_t desired = makeBandResetPacked(nextSerial, nextMask);

            if (convo::compareExchangeAtomic(bandResetPacked,
                                             expected,
                                             desired,
                                             std::memory_order_acq_rel,  // 成功: acq_rel — acquire で前回 CAS と HB; release で Processing.cpp の acquire と HB
                                             std::memory_order_acquire)) // 失敗: acquire — 最新 packed 値を再観測して retry
            {
                break;
            }
        }
    }

    inline void requestAllBandReset() noexcept
    {
        requestBandReset(0xFFFFFFFFu);
    }

    inline void requestAgcReset() noexcept
    {
        convo::fetchAddAtomic(agcResetSerial, static_cast<std::uint64_t>(1), std::memory_order_acq_rel); // acq_rel: acquire で前回の fetchAdd と HB; release で Processing.cpp の agcResetSerial acquire と HB
    }

    std::atomic<bool> agcEnabled { false };
    std::atomic<bool> m_pendingAGCChange { false };
    // ★ work89 R-4 (D-2): agcCurrentGain / agcEnvInput / agcEnvOutput の atomic を削除。
    //   Audio Thread は rtAgc*Shadow のみを使用し、AGC リセットは agcResetSerial
    //   （requestAgcReset / prepareToPlay / reset の fetchAdd）検知後の shadow 自己更新で
    //   完結する（P-D2-1 全参照分類・活性 Read 0 件 / P-D2-2 機能同値性 —
    //   doc/work89/DESIGN_R4_D2D3_20260910.md §1.1/§1.6）。
    std::atomic<double> agcAttackCoeff { 0.0 };
    std::atomic<double> agcReleaseCoeff { 0.0 };
    std::atomic<double> agcSmoothCoeff { 0.0 };
    double cachedInputRMS = 0.0; // AGC用の入力レベルキャッシュ
    convo::ScopedAlignedPtr<double> agcAttackCoeffTable;
    convo::ScopedAlignedPtr<double> agcReleaseCoeffTable;
    convo::ScopedAlignedPtr<double> agcSmoothCoeffTable;
    int agcCoeffTableCapacity = 0;

    // ── パラメータ補間 (Smoothing) ──
    std::atomic<float>  totalGainDbTarget { 0.0f };
    // 【Fix Bug #7】totalGainDbTargetのlinear値をMessage Threadで事前計算してAudio Threadに渡す。
    // Audio Thread内でのjuce::Decibels::decibelsToGain()(= std::pow/libm)呼び出しを排除する。
    std::atomic<double> totalGainTarget   { 1.0 }; // linear gain, default 0dB = 1.0
    convo::LinearRamp smoothTotalGain { 1.0 };
    static constexpr double SMOOTHING_TIME_SEC = 0.05; // 50ms
    static constexpr double BYPASS_FADE_TIME_SEC = 0.005; // 5ms

    // ── 係数管理 (Atomic Swap) ──
    std::array<std::atomic<std::uintptr_t>, NUM_BANDS> bandNodeBits {}; // uintptr_t-backed lock-free handles (single ownership via epoch retire)
    std::array<convo::NonOwningPtr<BandNode>, NUM_BANDS> activeBandNodes { convo::NonOwningPtr<BandNode> { nullptr } }; // Message Thread mirror only (non-owning)

    static EQState* fromStateBits(std::uintptr_t bits) noexcept
    {
        return reinterpret_cast<EQState*>(bits);
    }

    static std::uintptr_t toStateBits(EQState* ptr) noexcept
    {
        return static_cast<std::uintptr_t>(reinterpret_cast<std::uintptr_t>(ptr));
    }

    static BandNode* fromBandNodeBits(std::uintptr_t bits) noexcept
    {
        return reinterpret_cast<BandNode*>(bits);
    }

    static std::uintptr_t toBandNodeBits(BandNode* ptr) noexcept
    {
        return static_cast<std::uintptr_t>(reinterpret_cast<std::uintptr_t>(ptr));
    }

    EQState* loadCurrentState(std::memory_order order = std::memory_order_acquire) const noexcept // default acquire: publishCurrentState/exchangeCurrentState の release/acq_rel と HB
    {
        return fromStateBits(convo::consumeAtomic(currentStateBits, static_cast<std::memory_order>(order))); // acquire(デフォルト): exchangeCurrentState/publishCurrentState の release/acq_rel と HB し最新 EQState を観測
    }

    EQState* exchangeCurrentState(EQState* value,
                                  std::memory_order order = std::memory_order_acq_rel) noexcept // default acq_rel: 旧状態取得(acquire)+新状態公開(release)
    {
        return fromStateBits(convo::exchangeAtomic(currentStateBits,
                                                   toStateBits(value),
                                                   static_cast<std::memory_order>(order))); // acq_rel(デフォルト): acquire で先行 publishCurrentState release と HB; release で次回 loadCurrentState acquire と HB
    }

    void publishCurrentState(EQState* value,
                             std::memory_order order = std::memory_order_release) noexcept // default release: loadCurrentState acquire 側へ新状態を公開
    {
        convo::publishAtomic(currentStateBits,
                             toStateBits(value),
                             static_cast<std::memory_order>(order)); // release(デフォルト): loadCurrentState の acquire と HB し新状態を公知
    }

    BandNode* loadBandNode(int bandIndex,
                           std::memory_order order = std::memory_order_acquire) const noexcept // default acquire: publishBandNode/exchangeBandNode の release/acq_rel と HB
    {
        return fromBandNodeBits(convo::consumeAtomic(bandNodeBits[bandIndex], static_cast<std::memory_order>(order))); // acquire(デフォルト): exchangeBandNode/publishBandNode の acq_rel/release と HB し最新 BandNode を観測
    }

    BandNode* exchangeBandNode(int bandIndex,
                               BandNode* value,
                               std::memory_order order = std::memory_order_acq_rel) noexcept // default acq_rel: 旧ノード取得(acquire)+新ノード公開(release)
    {
        return fromBandNodeBits(convo::exchangeAtomic(bandNodeBits[bandIndex],
                                                      toBandNodeBits(value),
                                                      static_cast<std::memory_order>(order))); // acq_rel(デフォルト): acquire で先行 publishBandNode release と HB; release で次回 loadBandNode acquire と HB
    }

    void publishBandNode(int bandIndex,
                         BandNode* value,
                         std::memory_order order = std::memory_order_release) noexcept // default release: loadBandNode acquire 側へ新ノードを公開
    {
        convo::publishAtomic(bandNodeBits[bandIndex],
                             toBandNodeBits(value),
                             static_cast<std::memory_order>(order)); // release(デフォルト): loadBandNode の acquire と HB し新 BandNode を公知
    }

    // ── フィルタ状態 [チャンネル][バンド][z1/z2] ──
    // SVFの2つの積分器状態 (ic1eq, ic2eq)
    std::array<std::array<std::array<double, 2>, NUM_BANDS>, kFilterChannels> filterState{};
    std::atomic<bool> bypassRequested { false };
    std::atomic<bool> bypassed { false }; // 実効バイパス状態（フェード完了後に更新）
    bool m_rtBypassShadow = false;       // RT-local bypass shadow（非atomic、RT スレッドのみ書き込み）
    convo::LinearRamp bypassFadeGain { 1.0 };

    // ── 現在のサンプルレート ──
    // prepareToPlay で更新。Audio Thread で係数再計算に使用。
    // 【修正】スレッド間アクセスのため std::atomic に変更
    std::atomic<double> currentSampleRate{ 0.0 };

    // ==================================================================
    // 内部最大サイズ (Audio Thread安全ガード用)
    // ==================================================================
    int maxInternalBlockSize = 0;

    // ── M/S処理用スクラッチバッファ ──
    convo::ScopedAlignedPtr<double> msWorkBuffer;
    int msWorkCapacity = 0;

    // ── AGC適用 (Audio Thread 内で呼ばれる) ──
    void processAGC(juce::dsp::AudioBlock <double > & block);
    double calculateAGCGain(double inputEnv, double outputEnv) const noexcept;

    // ── SVF係数計算 (Private Helpers) ──
    static EQCoeffsSVF calcLowShelfSVF (double freq, double gainDb, double q, double sr) noexcept;
    static EQCoeffsSVF calcPeakingSVF  (double freq, double gainDb, double q, double sr) noexcept;
    static EQCoeffsSVF calcHighShelfSVF(double freq, double gainDb, double q, double sr) noexcept;
    static EQCoeffsSVF calcLowPassSVF  (double freq, double q, double sr) noexcept;
    static EQCoeffsSVF calcHighPassSVF (double freq, double q, double sr) noexcept;

    // ── Biquad係数計算 (Private Helpers) ──
    static EQCoeffsBiquad calcLowShelfBiquad (double freq, double gainDb, double q, double sr) noexcept;
    static EQCoeffsBiquad calcPeakingBiquad  (double freq, double gainDb, double q, double sr) noexcept;
    static EQCoeffsBiquad calcHighShelfBiquad(double freq, double gainDb, double q, double sr) noexcept;
    static EQCoeffsBiquad calcLowPassBiquad  (double freq, double q, double sr) noexcept;
    static EQCoeffsBiquad calcHighPassBiquad (double freq, double q, double sr) noexcept;

    convo::ScopedAlignedPtr<double> scratchBuffer;
    int scratchCapacity = 0;
    convo::ScopedAlignedPtr<double> dryBypassBuffer;
    int dryBypassCapacity = 0;

    convo::ScopedAlignedPtr<double> parallelInputBuffer;
    convo::ScopedAlignedPtr<double> parallelWorkBuffer;
    convo::ScopedAlignedPtr<double> parallelAccumBuffer;
    convo::ScopedAlignedPtr<double> structureOldOutBuffer;
    convo::ScopedAlignedPtr<double> structureNewOutBuffer;
    int parallelBufferCapacity = 0;
    int structureXfadeBufferCapacity = 0;

    std::atomic<float> nonlinearSaturation { 0.2f };
    std::atomic<FilterStructure> requestedStructure { FilterStructure::Serial };
    std::atomic<FilterStructure> activeStructure { FilterStructure::Serial };

    // ---- RT Shadow values (transient copies of authoritative state) ----
    //
    // These values must never become independent sources of truth.
    //
    // ★ work89 R-1: shadow ownership 契約（work92 B-7a 後の確定版）。
    //   shadow の唯一の書込主体は **Audio Thread**（EQProcessor.Processing.cpp の
    //   process 内）。旧「Source of Truth → Worker syncStateFrom() → shadow 上書き」
    //   同期プロトコルは、syncStateFrom()/syncGlobalStateFrom() が現行直接呼出し 0 の
    //   休眠コード（dormant・dead_code_callers_verifier の DORMANT_EDGE 監視下）と
    //   なったため撤退済み。将来これらの関数を活性化する場合も shadow への Non-RT
    //   書込は禁止 — serial は Non-RT 側の fetchAddAtomic 前進 + Audio Thread の
    //   自己更新に一任する（REMEDIATION_PLAN_R123_20260910 §1.1/§2 R-1）。
    //
    // Individual atomicization (memory_order_relaxed) suffices because
    // each value is semantically independent — no cross-value snapshot
    // consistency is required.
    // [work87 P0-1] Data Race fix.
    // -----------------------------------------------------------------
    std::atomic<double> rtAgcCurrentGainShadow { 1.0 };
    std::atomic<double> rtAgcEnvInputShadow { 0.0 };
    std::atomic<double> rtAgcEnvOutputShadow { 0.0 };
    std::atomic<bool> rtBypassedShadow { false };
    std::atomic<FilterStructure> rtActiveStructureShadow { FilterStructure::Serial };
    // ★ work89 R-1: bandResetPacked（Source of Truth・CAS 蓄積）は Non-RT が serial
    //   前進のみを行い、rtDeferredBandResetMask / rtSeen*Serial は Audio Thread が
    //   検知後に自己更新する。旧「Worker が snapshot を上書きする」記述は休眠
    //   プロトコルの名残として撤回済み（上記 ownership 契約参照）。
    std::atomic<std::uint32_t> rtDeferredBandResetMask { 0 };
    std::uint64_t rtSeenBandResetSerial = 0;   // Audio Thread 専有（Non-RT 書込禁止）
    std::uint64_t rtSeenAgcResetSerial = 0;    // Audio Thread 専有（Non-RT 書込禁止）

};

//--------------------------------------------------------------
// 係数キャッシュ・キーの実装（header-only: 単体テストから直接検証できる）
//--------------------------------------------------------------
inline std::uint32_t EQProcessor::canonicalFloatBits(float value) noexcept
{
    // すべての NaN を単一表現へ寄せ、±0 を 0 に揃える。それ以外は符号を含めて保持する。
    if (std::isnan(value))
        return 0x7FC00000u;
    if (value == 0.0f)
        return 0u;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

inline EQCoeffKey EQProcessor::makeCacheKey(const convo::EQParameters& params,
                                            double sampleRate,
                                            int maxBlockSize) noexcept
{
    EQCoeffKey key;
    const float nyquist = static_cast<float>(sampleRate * 0.5);
    const float maxFrequency = (std::min)(DSP_MAX_FREQ, nyquist * DSP_MAX_FREQ_NYQUIST_RATIO);
    const bool frequencyRangeValid = std::isfinite(maxFrequency) && maxFrequency >= DSP_MIN_FREQ;

    for (int i = 0; i < NUM_BANDS; ++i)
    {
        const auto& band = params.bands[i];
        if (band.enabled)
        {
            float frequency = band.frequency;
            if (frequencyRangeValid)
                frequency = juce::jlimit(DSP_MIN_FREQ, maxFrequency, frequency);
            const float gain = juce::jlimit(DSP_MIN_GAIN_DB, DSP_MAX_GAIN_DB, band.gain);
            const float q = juce::jlimit(DSP_MIN_Q, DSP_MAX_Q, band.q);

            key.frequencyBits[static_cast<std::size_t>(i)] = canonicalFloatBits(frequency);
            key.gainBits[static_cast<std::size_t>(i)] = canonicalFloatBits(gain);
            key.qBits[static_cast<std::size_t>(i)] = canonicalFloatBits(q);
        }
        else
        {
            // 無効バンドの値は係数にも処理にも使われない（createCoeffCache はバイパス、
            // 処理側は bandActive を先に確認する）。キーでは 0 に正規化し、同じ有効設定が
            // 同じキャッシュを再利用できるようにする。
            key.frequencyBits[static_cast<std::size_t>(i)] = 0u;
            key.gainBits[static_cast<std::size_t>(i)] = 0u;
            key.qBits[static_cast<std::size_t>(i)] = 0u;
        }
        key.enabled[static_cast<std::size_t>(i)] = band.enabled ? 1u : 0u;
        key.type[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(band.type);
        key.channelMode[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(band.channelMode);
    }

    key.totalGainBits = canonicalFloatBits(juce::jlimit(DSP_MIN_GAIN_DB, DSP_MAX_GAIN_DB, params.totalGainDb));
    key.saturationBits = canonicalFloatBits(juce::jlimit(0.0f, 1.0f, params.nonlinearSaturation));
    key.agcEnabled = params.agcEnabled ? 1u : 0u;
    key.filterStructure = static_cast<std::uint8_t>(params.filterStructure);

    if (std::isnan(sampleRate))
        key.sampleRateBits = 0x7FF8000000000000ull;
    else if (sampleRate == 0.0)
        key.sampleRateBits = 0ull;
    else
        std::memcpy(&key.sampleRateBits, &sampleRate, sizeof(key.sampleRateBits));

    key.maxBlockSize = maxBlockSize;
    return key;
}

inline std::uint64_t EQProcessor::hashCacheKey(const EQCoeffKey& key) noexcept
{
    std::uint64_t hash = 0x9E3779B97F4A7C15ull;
    const auto mix = [&hash](std::uint64_t value) noexcept
    {
        hash ^= value + 0x9E3779B97F4A7C15ull + (hash << 6) + (hash >> 2);
    };

    for (int i = 0; i < NUM_BANDS; ++i)
    {
        const auto index = static_cast<std::size_t>(i);
        mix(key.frequencyBits[index]);
        mix(key.gainBits[index]);
        mix(key.qBits[index]);
        mix(key.enabled[index]);
        mix(key.type[index]);
        mix(key.channelMode[index]);
    }

    mix(key.totalGainBits);
    mix(key.saturationBits);
    mix(key.agcEnabled);
    mix(key.filterStructure);
    mix(key.sampleRateBits);
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(key.maxBlockSize)));

    // 0 は「キャッシュなし」の番兵として使われるため避ける。
    return hash != 0ull ? hash : 1ull;
}

inline bool EQProcessor::cacheKeyMatches(const EQCoeffCache& cache, const EQCoeffKey& key) noexcept
{
    return cache.key == key;
}

inline std::uint64_t EQProcessor::probeCacheHash(std::uint64_t baseHash, int probe) noexcept
{
    std::uint64_t hash = baseHash + 0x9E3779B97F4A7C15ull * static_cast<std::uint64_t>(probe + 1);
    hash ^= hash >> 30;
    hash *= 0xBF58476D1CE4E5B9ull;
    hash ^= hash >> 27;
    hash *= 0x94D049BB133111EBull;
    hash ^= hash >> 31;
    return hash != 0ull ? hash : 1ull;
}
