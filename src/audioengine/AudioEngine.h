
//============================================================================
#pragma once
//============================================================================

#include <cstdint>
#include <cmath>

static constexpr int kAdaptiveNoiseShaperOrder = 9;
static constexpr int kAdaptiveNoiseShaperSampleRateBankCount = 10;

// BitDepth も一緒に管理するための拡張（16/24/32 の3段階）
static constexpr int kAdaptiveBitDepthCount = 3;
inline constexpr int kAdaptiveBitDepthValues[kAdaptiveBitDepthCount] = {16, 24, 32};
static constexpr int kLearningModeCount = 6;

// 総バンク数（10 SR × 3 bit-depth × 6 mode = 180）
static constexpr int kNumAdaptiveCoeffBanks =
    kAdaptiveNoiseShaperSampleRateBankCount
    * kAdaptiveBitDepthCount
    * kLearningModeCount;

// ストリーミング信号キャプチャ用 AudioBlock（2ch, 256サンプル）
struct AudioBlock {
    double L[256];
    double R[256];
    int numSamples = 0;
    int sampleRateHz = 0;
    int bitDepth = 0;
    int adaptiveCoeffBankIndex = 0;
    std::uint64_t sessionId = 0;
};

// RT/Worker間ダブルバッファ係数連携（RCU）
struct CoeffSet {
    static constexpr int kDim = kAdaptiveNoiseShaperOrder;
    double k[kDim] = {};
};

#include "RetrySchedulerTypes.h"
#include "WorldLifetimeRecorder.h"   // ★ Item2: RuntimeWorld 寿命の記録
#include <JuceHeader.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <array>
#include <functional>
#include <limits>
#include <memory>
#include <unordered_map>
#include <type_traits>
#include <vector>
#include <utility>
#include <juce_dsp/juce_dsp.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <immintrin.h>

#include "AlignedAllocation.h"
#include "CustomInputOversampler.h"
#include "ConvolverProcessor.h"
#include "EQProcessor.h"
#include "core/RCUReader.h"
#include "core/RuntimeReaderContext.h"
#include "core/OwnerLease.h"
#include "EQEditProcessor.h"
#include "PsychoacousticDither.h"
#include "FixedNoiseShaper.h"
#include "Fixed15TapNoiseShaper.h"
#include "LatticeNoiseShaper.h"
#include "OutputFilter.h"
#include "DspNumericPolicy.h"
#include "UltraHighRateDCBlocker.h"
#include "LockFreeRingBuffer.h"
#include "LockFreeAudioRingBuffer.h"
#include "NoiseShaperLearnerTypes.h"
#include "GenerationManager.h"
#include "RuntimeBuildTypes.h"
#include "RuntimeTransition.h"
#include "AtomicAccess.h"
#include "RollbackSessionMatch.h"   // ★ C09S-7: rollback の照合型（軽量。AudioEngine.h を増やさない）
// ★ C09S-7 段階10: Healthy Snapshot の Producer 接続。
//   pipeline は AudioEngine を前方宣言でしか知らない（循環 include を作らない）。
//   WorkerId は juce::Thread を引き込まない軽量ヘッダ。
#include "HealthySnapshotPipeline.h"
#include "HealthySnapshotWorkerId.h"
#include "DiagObjectRegistry.h"   // ★ WORK113 変更1: DIAG 専用オブジェクト識別レジストリ
#include "CrossfadeRuntime.h"
#include "core/Types.h"
#include "core/SnapshotCoordinator.h"
#include "core/EpochDomain.h"
#include "core/RuntimePublicationCoordinator.h"
#include "core/CommandBuffer.h"
#include "core/ThreadAffinityManager.h"
#include "core/WorkerThread.h"
#include "core/RebuildTypes.h"
#include "TruePeakDetector.h"
#include "LoudnessMeter.h"
#include "SimplePeakLimiter.h" // ★ [P1-1] Simple Peak Limiter
#include "ISRLifecycle.h"
#include "ISRRTExecution.h"
#include "ISRDSPHandle.h"
#include "ISRDSPQuarantineTransaction.h"  // ★ Issue #321: 3系統 transaction lock
#include "DSPHandleTable.h"   // ★ FUTURE-6 (work88): DSPCore* → DSPHandle O(1) 前方ハッシュテーブル
#include "ISRClosure.h"
#include "ISRClosureArtifactStore.h"
#include "ISREvidenceRunIdentity.h"
#include <filesystem>
#include "ISRAuthorityClass.h"
// RuntimePublicationOrchestrator は前方宣言 + unique_ptr で管理 (循環依存回避)
namespace convo::isr { class RuntimePublicationOrchestrator; }
namespace convo::isr { class PublicationAdmission; }
    namespace convo::isr { class ISRRetireRouter; }
    namespace convo::isr { struct PublishExecutor; }
#include "ISRCoordinatorLoop.h"  // ★ FUTURE-9: Dedicated Coordinator Worker (complete type for coordinatorLoop_)
class DSPLifetimeManager;
class RetryScheduler; // ★ D101-24 Step 1: forward-declared (unique_ptr ownership, AudioEngine owns RetryScheduler)
#include "ISRRuntimeSemanticSchema.h"
#include "SequenceArithmetic.h"  // ★ dash2 §1.6.1 (Phase H): modular sequence arithmetic（PublishReceiptWaiter）
#include "ISRRuntimeIdentityGenerators.h"
#include "ISRPayloadTier.h"
#include "ISRPayloadTierEvidence.h"
#include "ISRRetire.h"
#include "ISRShutdown.h"
#include "ISRRuntimePublicationCoordinator.h"
#include "ISRRuntimeWorldAuthority.h"  // ★ A-1/A2: RuntimeWorldAuthority owning Publication + Lifetime state
#include "ISRDSPQuarantine.h"
#include "ISRClosureGraphWalker.h"
#include "ISRDebugRuntime.h"
#include "ISRRetireRuntimeEx.h"
#include "RuntimeDrainAudit.h"
// ISRRetireRouter forward-declared below (reduce include chain for C1060)
#include "ISREvidenceExporter.h"
#include "ISRWorldRetirementTelemetry.h"   // ★ T1: World retirement observation telemetry（観測値のみ・D86）
#include "ISRWorldRetirementReference.h"
#include "RetireLatencyTeardownReporter.h"   // ★ W-2: postTeardown 段の捕捉   // ★ T1: reference observer（event-driven・measurement only・D94/D98）
#include "CoordinatorRetireAdvanceGate.h"   // ★ Phase 3A (P0-A): CoordinatorLoop の epoch 前進ゲート
#include "RuntimeHealthMonitor.h"
#include "RuntimePublicationValidator.h"
#include "WorldLifecycleAudit.h"

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
// ★ PR-2 test-only seam hooks (PRIVATE header; not compiled into production target).
#include "../tests/AudioEngineHarness/IdlePublishAttemptTestSeam.h"
#endif

class NoiseShaperLearner;
class AudioEngine;
// ★ C09S-7 (2026-12-06): rollback 検証用のテストアクセス（定義はテスト TU のみ）。
struct C09S7EngineTestAccess;
// ★ PR-2: IdlePublishAttemptTable のテスト専用アクセス（定義はテスト TU のみ）。
class DeferredPublicationTestAccess;
struct IdlePublishAttemptTestAccess;
namespace convo { class RuntimeBuilder; }

// デバッグビルド時のみログを出力するマクロ
#if defined(JUCE_DEBUG) && !defined(NDEBUG)
    #define DBG_LOG(msg) juce::Logger::writeToLog(msg)
#else
    #define DBG_LOG(msg) ((void)0)
#endif

inline double absNoLibm(double x) noexcept
{
    // ISR: std::bit_cast の中間変数形式（union UB 排除）
    auto bits = std::bit_cast<std::uint64_t>(x);
    bits &= 0x7FFFFFFFFFFFFFFFULL;
    return std::bit_cast<double>(bits);
}

struct RuntimeState : convo::isr::SealedObject<RuntimeState>
{
#pragma warning(push)
#pragma warning(disable : 4996) // [[deprecated]] EngineRuntime — transitional, verifier-enforced
    struct BuilderToken
    {
        // ★ FUTURE-4 (test-only): ctor exposed so RuntimeState::createForTest() can mint a token.
        constexpr BuilderToken() noexcept = default;
    };

    RuntimeState() = delete;
    explicit RuntimeState(BuilderToken) noexcept
    {
    }

    RuntimeState(const RuntimeState&) = delete;
    RuntimeState& operator=(const RuntimeState&) = delete;
    RuntimeState(RuntimeState&&) = delete;
    RuntimeState& operator=(RuntimeState&&) = delete;

    [[nodiscard]] static convo::aligned_unique_ptr<RuntimeState> createForBuilder(BuilderToken token) noexcept
    {
        return convo::aligned_make_unique<RuntimeState>(token);
    }
    // ★ FUTURE-4 (test-only): construct a RuntimeState without a live AudioEngine/Builder.
    [[nodiscard]] static std::unique_ptr<RuntimeState> createForTest() noexcept
    {
        return std::make_unique<RuntimeState>(BuilderToken{});
    }

    // AuthorityClass::Authoritative (ISR: worldId identifies specific RuntimeWorld builds, must be Authoritative)
    std::uint64_t worldId = 0;
    // AuthorityClass::Derived
    convo::EngineRuntime engine {};
    // AuthorityClass::Derived
    convo::RuntimeGraph graph {};
    // AuthorityClass::Authoritative
    std::uint64_t generation = 0;
    // AuthorityClass::Diagnostic (must not drive runtime branching)
    std::uint64_t runtimeVersion = 0;  // Diagnostic mirror (authoritative source is generation)
    // AuthorityClass::Diagnostic (trace/correlation only)
    std::uint64_t transitionId = 0;    // Unique identifier per crossfade

    // AuthorityClass::Authoritative (schema governance)
    std::uint32_t schemaVersion = convo::isr::kRuntimeSemanticSchemaVersion;
    // AuthorityClass::Authoritative (schema governance)
    convo::isr::RuntimeMetadata metadata {};

    // AuthorityClass::Derived (canonical source is `generation`)
    convo::isr::GenerationSemantic generationSemantic {};
    // AuthorityClass::Authoritative
    convo::isr::TopologySemantic topology {};
    // AuthorityClass::Authoritative
    convo::isr::RoutingSemantic routing {};
    // AuthorityClass::Authoritative
    convo::isr::ExecutionSemantic execution {};
    // AuthorityClass::Authoritative
    convo::isr::PublicationSemantic publication {};
    // AuthorityClass::Authoritative
    convo::isr::OverlapSemantic overlap {};
    // AuthorityClass::Authoritative
    convo::isr::RetireSemantic retire {};

    // AuthorityClass::Authoritative
    convo::isr::TimingSemantic timing {};
    // AuthorityClass::Authoritative
    convo::isr::LatencySemantic latency {};
    // SchedulingSemantic is deprecated (#16 Sprint-1) - fields are derived from ExecutionSemantic
    // Retained for backward compatibility during migration period
    // convo::isr::SchedulingSemantic scheduling {};  // Deprecated: use execution.* instead

    // AuthorityClass::Derived
    convo::isr::ResourceSemantic resource {};
    // AuthorityClass::Diagnostic
    convo::isr::AffinitySemantic affinity {};
    // AuthorityClass::Derived
    convo::isr::AutomationSemantic automation {};
    // AuthorityClass::Derived
    convo::isr::CoefficientSemantic coefficient {};

    // AuthorityClass::Derived (DSPCore → RuntimeWorld projection for crossfade/admission decisions)
    struct DSPSemanticProjection {
        bool irLoaded = false;
        bool irFinalized = false;
        uint64_t structuralHash = 0;
        int oversamplingFactor = 1;
        double sampleRate = 48000.0;
        int baseLatencySamples = 0;

        // ★ WORK113 変更2 (DIAG): 公開 world へ運ぶ診断値（provenance 専用）。
        //   実行時の DSP 判断・互換性判定・hash・buildInputHash には使わない。
        int irLength = 0;
        uint64_t convolverFingerprint = 0;
        uint64_t diagRequestId = 0;
        bool diagProjectionSealed = false;
    } dspProjection;

    // AuthorityClass::Diagnostic (projection freshness metadata)
    convo::isr::ProjectionFreshness projectionFreshness {};
    // AuthorityClass::Diagnostic (hash is fingerprint only; non-authoritative)
    convo::isr::RuntimeSemanticHash semanticHash {};

    static constexpr std::array<convo::isr::RuntimeFieldDescriptor, 21> kFieldDescriptors {{
        {"worldId", convo::isr::SemanticCategory::Diagnostic, convo::isr::OwnershipClass::DiagnosticOnly, convo::isr::MutabilityClass::DiagnosticMutable, convo::isr::VisibilityClass::DiagnosticBoundary, convo::isr::LifetimeClass::DiagnosticLifetime},
        {"generation", convo::isr::SemanticCategory::Authority, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::PublicationBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"generationSemantic", convo::isr::SemanticCategory::Derived, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::PublicationBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"topology", convo::isr::SemanticCategory::Authority, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::PublicationBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"routing", convo::isr::SemanticCategory::Authority, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::PublicationBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"execution", convo::isr::SemanticCategory::Authority, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::PublicationBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"publication", convo::isr::SemanticCategory::Authority, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::PublicationBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"overlap", convo::isr::SemanticCategory::Authority, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::PublicationBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"metadata", convo::isr::SemanticCategory::Authority, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::PublicationBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"retire", convo::isr::SemanticCategory::Authority, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::PublicationBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"timing", convo::isr::SemanticCategory::Authority, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::PublicationBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"latency", convo::isr::SemanticCategory::Authority, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::PublicationBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        // "scheduling" deprecated (#16 Sprint-1) - fields are derived from execution.*
        {"graph", convo::isr::SemanticCategory::Derived, convo::isr::OwnershipClass::RuntimeGraph, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::ObserveBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"engine", convo::isr::SemanticCategory::Derived, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::ObserveBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"resource", convo::isr::SemanticCategory::Derived, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::ObserveBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"affinity", convo::isr::SemanticCategory::Diagnostic, convo::isr::OwnershipClass::DiagnosticOnly, convo::isr::MutabilityClass::DiagnosticMutable, convo::isr::VisibilityClass::DiagnosticBoundary, convo::isr::LifetimeClass::DiagnosticLifetime},
        {"automation", convo::isr::SemanticCategory::Derived, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::ObserveBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"coefficient", convo::isr::SemanticCategory::Derived, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::ObserveBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"dspProjection", convo::isr::SemanticCategory::Derived, convo::isr::OwnershipClass::RuntimeWorld, convo::isr::MutabilityClass::MutablePrePublish, convo::isr::VisibilityClass::ObserveBoundary, convo::isr::LifetimeClass::RuntimeWorldLifetime},
        {"projectionFreshness", convo::isr::SemanticCategory::Diagnostic, convo::isr::OwnershipClass::DiagnosticOnly, convo::isr::MutabilityClass::DiagnosticMutable, convo::isr::VisibilityClass::DiagnosticBoundary, convo::isr::LifetimeClass::DiagnosticLifetime},
        {"semanticHash", convo::isr::SemanticCategory::Diagnostic, convo::isr::OwnershipClass::DiagnosticOnly, convo::isr::MutabilityClass::DiagnosticMutable, convo::isr::VisibilityClass::DiagnosticBoundary, convo::isr::LifetimeClass::DiagnosticLifetime}
    }};

    static constexpr std::array<convo::isr::RuntimeAuthorityInventoryEntry, 21> kRuntimeAuthorityInventory {{
        {"worldId", convo::isr::RuntimeAuthorityClass::Authoritative}, // ISR: worldId identifies specific RuntimeWorld builds
        {"generation", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"generationSemantic", convo::isr::RuntimeAuthorityClass::Derived},
        {"topology", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"routing", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"execution", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"publication", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"overlap", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"metadata", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"retire", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"timing", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"latency", convo::isr::RuntimeAuthorityClass::Authoritative},
        // "scheduling" deprecated (#16 Sprint-1) - fields are derived from execution.*
        {"graph", convo::isr::RuntimeAuthorityClass::Derived},
        {"engine", convo::isr::RuntimeAuthorityClass::Derived},
        {"resource", convo::isr::RuntimeAuthorityClass::Derived},
        {"affinity", convo::isr::RuntimeAuthorityClass::Diagnostic},
        {"automation", convo::isr::RuntimeAuthorityClass::Derived},
        {"coefficient", convo::isr::RuntimeAuthorityClass::Derived},
        {"dspProjection", convo::isr::RuntimeAuthorityClass::Derived},
        {"projectionFreshness", convo::isr::RuntimeAuthorityClass::Diagnostic},
        {"semanticHash", convo::isr::RuntimeAuthorityClass::Diagnostic}
    }};

    static constexpr const auto& kAuthorityInventory = kRuntimeAuthorityInventory;

    static constexpr std::array<convo::isr::RuntimeAuthorityInventoryEntry, 10> kRuntimeReadAuthorityInventory {{
        {"topology", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"routing", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"execution", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"publication", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"overlap", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"latency", convo::isr::RuntimeAuthorityClass::Authoritative},
        {"engine", convo::isr::RuntimeAuthorityClass::Derived},
        {"automation", convo::isr::RuntimeAuthorityClass::Derived},
        {"coefficient", convo::isr::RuntimeAuthorityClass::Derived},
        {"dspProjection", convo::isr::RuntimeAuthorityClass::Derived}
    }};

    [[nodiscard]] static constexpr bool validateDescriptorSet() noexcept
    {
        return convo::isr::validateFieldDescriptorSet(kFieldDescriptors)
            && convo::isr::validateAuthorityInventorySet(kRuntimeAuthorityInventory)
            && convo::isr::validateAuthorityInventoryAgainstDescriptors(kRuntimeAuthorityInventory, kFieldDescriptors)
            && convo::isr::validateReadAuthorityInventorySet(kRuntimeReadAuthorityInventory)
            && convo::isr::validateReadAuthorityInventoryAgainstDescriptors(kRuntimeReadAuthorityInventory, kFieldDescriptors)
            && convo::isr::PublicationSemantic::validateDescriptorSet();
    }
};

// ★ Phase4 (ALTERNATIVE DESIGN — Builder/Runtime 二段階モデル):
//   Coordinator テンプレート World = RuntimeState (維持、エイリアス置換しない)
//   詳細設計: doc/work59/PHASE4_TWO_STAGE_DESIGN.md
//
//   設計方針:
//   1. Coordinator World パラメータを RuntimeState のまま維持
//      → consumeWorldHandle が const RuntimeState* を返す
//      → world->field は全261箇所で変更不要
//   2. Builder: RuntimeState (mutable, 従来通り)
//   3. Retire時: bridge の retireRuntimePublishWorldNonRt が
//      ptr->unseal() を呼び出し frozen 状態を解放
//   4. FrozenRuntimeWorld: builder 境界の RAII wrapper
//      (coordinator の World パラメータとしては使用しない)
//
//   この方式により、C++ operator-> 制約の問題を回避しつつ、
//   publish 後の不変性をランタイム保証する。
using RuntimePublishWorld = RuntimeState;
static_assert(!std::is_default_constructible_v<RuntimePublishWorld>,
              "RuntimePublishWorld must not be default-constructible outside builder path");

//============================================================================
// ★ work60: Numeric-Only DiagEvent — RTスレッドから String 構築と Logger を排除
//   RT側: DiagEvent を生成し LockFreeRingBuffer に push() するだけ
//   Timer側: pop() → String フォーマット → diagLog() で出力
//============================================================================

// 診断イベントカテゴリ
enum class DiagCategory : uint8_t {
    None = 0,
    CpuMig = 1,           // CPU_MIG
    CallbackSequence = 2, // CB_SEQ
    DspTiming = 3,        // DSP_TIMING
    CallbackStage = 4,    // CALLBACK_STAGE
    EqTime = 5,           // EQ_TIME
    ConvTime = 6,         // CONV_TIME
    StereoConvTime = 7,   // STCONV_TIME
    CallbackArrival = 8,  // CB_ARRIVAL（work61: callback到着時刻）
    AnsSwitchTime = 9,    // ANS_SWITCH（work65: adaptive noise shaper bank switch）
    AutoGainClamped = 10, // AUTO_GAIN_CLAMPED（v14: Auto Gain makeup clamp 発生）
    Count                 // カテゴリ総数（センチネル、11）
};

// カテゴリ固有データ構造（POD, trivially copyable）
struct CpuMigData {
    uint64_t pubSeq;
    uint64_t generation;
    uint32_t cpu;
    uint32_t prevCpu;
};

struct CallbackSequenceData {
    uint64_t generation;
    uint64_t seq;
    uint64_t prevSeq;
};

enum class PublicationDirection : uint8_t {
    None = 0,
    Forward = 1,
    Rollback = 2,
    Replay = 3
};

struct DspTimingData {
    uint64_t dspSeq;
    uint64_t generation;
    uint64_t worldId;
    PublicationDirection direction;
    uint64_t observeLatencyUs;
    uint64_t pubToObserveUs;
    uint64_t callbacksUntilObserve;
    uint64_t publishCallbackIdx;
};

struct CallbackStageData {
    uint32_t cpu;
    uint64_t generation;
    uint64_t expectedUs;
    int64_t  driftUs;
    uint64_t inputUs;
    uint64_t dspUs;
    uint64_t outputUs;
    uint64_t totalUs;
    uint16_t budgetPermille;
};

struct EqTimeData {
    uint32_t cpu;
    uint64_t us;
    uint8_t  activeBands;
    uint8_t  order;
    uint32_t budgetPercent;
};

struct ConvTimeData {
    uint32_t cpu;
    uint64_t us;
    uint32_t blockSamples;
    uint16_t budgetPercent;
    uint32_t expectedUs;
    uint32_t callQuantumSamples;
    uint32_t latency;
};

struct StereoConvTimeData {
    uint32_t cpu;
    uint64_t us;
    uint32_t chunkSamples;
    uint8_t  channels;
    uint16_t budgetPercent;
};

// ★ [work65] AnsSwitchTime — Adaptive Noise Shaper bank switch timing
struct AnsSwitchData {
    uint64_t elapsedUs;       // バンク切替に要した時間 (μs)
};

// ★ v14.0: AutoGainClamped — Auto Gain の makeup クランプ発生時
struct AutoGainClampedData {
    float eqBoostDb;        // EQ 最大ブースト [dB]
    float convBoostDb;      // IR 周波数ピークゲイン [dB]
    float qMarginDb;        // 経験的安全マージン [dB]
    float rawMakeupDb;      // クランプ前の makeup [dB]
    float clampedMakeupDb;  // クランプ後の makeup [dB]
};

// ★ work61: CallbackArrival — callback到着時刻記録（20byte）
struct CallbackArrivalData {
    uint64_t timestampUs;     // callback entry 時刻（getCurrentTimeUs）
    uint32_t expectedUs;      // 期待間隔（numSamples/sampleRate*1e6、lround使用）
    uint16_t cpu;             // 実行CPU番号
    uint16_t reserved;        // alignment padding
    uint32_t threadId;        // スレッドID（optional、32bit完全値）
};
static_assert(sizeof(CallbackArrivalData) <= 24, "CallbackArrivalData size check");

// メイン DiagEvent 構造体
struct DiagEvent {
    DiagCategory category;
    uint64_t eventIndex;  // グローバルコールバック通し番号

    union {
        CpuMigData cpuMig;
        CallbackSequenceData callbackSequence;
        DspTimingData dspTiming;
        CallbackStageData callbackStage;
        EqTimeData eqTime;
        ConvTimeData convTime;
        StereoConvTimeData stereoConvTime;
        CallbackArrivalData callbackArrival; // ★ work61
        AnsSwitchData ansSwitchTime;          // ★ [work65] ANS_SWITCH
        AutoGainClampedData autoGainClamped;  // ★ v14.0: Auto Gain clamp
    } data;
};

static_assert(std::is_trivially_copyable_v<DiagEvent>,
    "DiagEvent must be trivially copyable for LockFreeRingBuffer");
static_assert(std::is_standard_layout_v<DiagEvent>,
    "DiagEvent must be standard layout for memcpy safety");
static_assert(std::is_trivial_v<DiagEvent>,
    "DiagEvent must be trivial (trivially_copyable + default_constructible)");
static_assert(std::is_trivially_destructible_v<DiagEvent>,
    "DiagEvent must be trivially destructible; check data members");
static_assert(alignof(DiagEvent) == alignof(uint64_t),
    "DiagEvent alignment mismatch; check struct members");
static_assert(offsetof(DiagEvent, data) % alignof(uint64_t) == 0,
    "DiagEvent.data must be uint64_t-aligned for efficient union access");
// ★ [work62] sizeof(DiagEvent) == 88 確定（static_assert で常時検証済み）
// ★ v14.0: AutoGainClampedData 追加後も 88 byte 以内（5 floats = 20 byte、union 内に収まる）
static constexpr size_t kDiagEventSizeMax = 88;
static_assert(sizeof(DiagEvent) == kDiagEventSizeMax, "DiagEvent layout changed; review struct members");

// 診断リングバッファ実行時定数
struct DiagRuntimeLimits {
    static constexpr size_t BufferCapacity = 512;  // 2^9, ~45KB
    static constexpr size_t MaxDrainPerTick = 16;  // ★ [work62] 64→16: asyncSink導入に伴い減少
};

// per-tick統計カウンタ（alignas(64)で他オブジェクトとの境界分離）
#pragma warning(push)
#pragma warning(disable : 4324) // C4324: alignasによるパディングは意図的
struct alignas(64) DiagPerTickCounter {
    std::atomic<uint64_t> value { 0 };
};
#pragma warning(pop)

// ★ B-2 (2026-11-01): 診断 sink の非所有バンドル。
//   バッファ本体・カウンタの所有権は AudioEngine に残す。ここは参照だけを持つ。
//   RT から見えるのはこのポインタ 1 本で、push は固定長リングと relaxed カウンタのみ。
struct DiagSink {
    using Buffer = LockFreeRingBuffer<DiagEvent, DiagRuntimeLimits::BufferCapacity>;

    Buffer* buffer = nullptr;
    DiagPerTickCounter* tickPushed = nullptr;
    DiagPerTickCounter* tickDropped = nullptr;
    std::atomic<uint64_t>* totalPushed = nullptr;

    [[nodiscard]] bool valid() const noexcept { return buffer != nullptr; }

    // RT-safe: 固定長リングへの push と relaxed カウンタ更新のみ（確保・ロック・I/O なし）。
    bool push(const DiagEvent& event) const noexcept
    {
        if (buffer == nullptr)
            return false;

        if (buffer->push(event))
        {
            if (tickPushed != nullptr)
                tickPushed->value.fetch_add(1, std::memory_order_relaxed);
            if (totalPushed != nullptr)
                totalPushed->fetch_add(1, std::memory_order_relaxed);
            return true;
        }

        if (tickDropped != nullptr)
            tickDropped->value.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
};

// ★ B-2 (2026-11-01): 旧グローバル（eqDiagBuffer / convDiagBuffer）と setter は撤去した。
//   診断の受け渡しは DiagSink（非所有バンドル）を DSPCore から引数で渡す方式に統一する。

// ★ work61: CallbackArrival 記録ヘルパー（inline、RT-safe）
//   BlockDouble.cpp / AudioBlock.cpp の両方から呼ばれる。
//   関数の冒頭（RuntimeScopeより前）で呼び出すこと。
inline void recordCallbackArrival(
    LockFreeRingBuffer<DiagEvent, DiagRuntimeLimits::BufferCapacity>& diagBuffer,
    uint64_t thisCallbackIndex,
    int numSamples,
    double sampleRate,
    uint32_t cachedThreadId,
    std::atomic<uint64_t>& writtenCounter,
    std::atomic<uint64_t>& droppedCounter,
    std::atomic<uint64_t>& consecutiveDrops) noexcept
{
    DiagEvent event{};
    event.category = DiagCategory::CallbackArrival;
    event.eventIndex = thisCallbackIndex;
    event.data.callbackArrival.timestampUs = convo::getCurrentTimeUs();
    event.data.callbackArrival.cpu = static_cast<uint16_t>(::GetCurrentProcessorNumber());
    event.data.callbackArrival.threadId = cachedThreadId;
    event.data.callbackArrival.expectedUs = (sampleRate > 0.0 && numSamples > 0)
        ? static_cast<uint32_t>(std::lround(static_cast<double>(numSamples) / sampleRate * 1e6)) : 0;
    if (!diagBuffer.push(event)) {
        droppedCounter.fetch_add(1, std::memory_order_relaxed);
        consecutiveDrops.fetch_add(1, std::memory_order_relaxed);
    } else {
        writtenCounter.fetch_add(1, std::memory_order_relaxed);
        consecutiveDrops.store(0, std::memory_order_relaxed);
    }
}

//============================================================================
namespace convo::isr {
    class PublicationExecutor;
    class DSPTransition;
    struct CrossfadePolicy;  // ★ 前方宣言（完全型は CrossfadeAuthority.h）
}

// AudioEngine.h  ── v0.2 (JUCE 8.0.12対応)
//
// オーディオエンジン - AudioSource実装
//
// ■ JUCE AudioSource仕様:
//   - getNextAudioBlock(...) : オーディオ処理コールバック
//   - prepareToPlay(...) : 再生準備（バッファ確保など）
//   - releaseResources() : リソース解放（再生停止時）
//
// ■ スレッド安全性とリアルタイム制約:
//   - getNextAudioBlock: Audio Threadで実行されます。
//     - リアルタイム制約があります（ブロック不可、ロック不可、メモリ割り当て不可、IR再ロード不可）。
//   - prepareToPlay / releaseResources: Audio Thread の開始前/終了後に Message Thread から呼ばれます。
//   - パラメータ設定: Message Thread から呼ばれます。std::atomic を使用して Audio Thread と安全に同期します (RCUパターン)。
//   - readFromFifo: Message Thread (Timer) から呼ばれます。FIFOバッファからデータを取得します。
//============================================================================


// ★ C4324 suppression: alignas(64) メンバによる意図的なパディングの警告を抑制
#pragma warning(push)
#pragma warning(disable : 4324)
class AudioEngine : public juce::AudioSource,
                                     public juce::ChangeBroadcaster,
                                     private juce::ChangeListener,
                                     private ConvolverProcessor::Listener,
                                     private juce::Timer,
                                     private juce::AsyncUpdater
{
public:
    // ★ W-2 (2026-11-10, Owner 限定承認): このクラスの**最初の非 static データメンバ**。
    //   C++ のメンバ破棄は宣言の逆順であるため、このデストラクタが最後に走る
    //   （= 他のメンバがすべて破棄された後の postTeardown 段を記録できる）。
    //   基底クラス 6 つは退役を発生させないことを監査済み
    //   （doc/work113/20261110-2330_C2実装と計測/w2_post_teardown_design_v2.md §2）。
    convo::isr::RetireLatencyTeardownReporter m_teardownReporter;

    friend class convo::RuntimeBuilder;
    using SampleType = double; // 内部DSP精度 (JUCE推奨)

    using ProcessingOrder = convo::ProcessingOrder;
    using OversamplingType = convo::OversamplingType;   // ここに追加
    using NoiseShaperType = convo::NoiseShaperType;     // ここに追加

    // ★ C-09 (2026-12-04): callback が owner の寿命をまたいで安全にアクセスするための lease。
    //   callback はこの shared state を値で保持し、withOwner() の中だけで owner を触る。
    //   破棄側はデストラクタ先頭の detach() で「以後の callback を no-op」にし、
    //   「実行中の callback の完了」を待つ。JUCE WeakReference は使わない。
    using OwnerLeasePtr = std::shared_ptr<convo::OwnerLease<AudioEngine>>;

    [[nodiscard]] OwnerLeasePtr ownerLease() const noexcept { return ownerLease_; }

    enum class AnalyzerSource
    {
        Input,
        Output
    };

    struct EngineParameterSnapshot
    {
        bool eqBypassed = false;
        bool convBypassed = false;
        ProcessingOrder order = ProcessingOrder::ConvolverThenEQ;
        AnalyzerSource analyzerSource = AnalyzerSource::Output;
        bool analyzerEnabled = false;
        bool softClipEnabled = false;
        float saturationAmount = 0.0f;
        double inputHeadroomGain = 1.0;
        double outputMakeupGain = 1.0;
        double convolverInputTrimGain = 1.0;
        convo::HCMode convHCMode = convo::HCMode::Natural;
        convo::LCMode convLCMode = convo::LCMode::Natural;
        convo::HCMode eqLPFMode = convo::HCMode::Natural;
        int adaptiveCoeffBankIndex = 0;
        const CoeffSet* adaptiveCoeffSet = nullptr;
        uint32_t adaptiveCoeffGeneration = 0;
        bool adaptiveCaptureEnabled = false;
        const convo::EQParameters* snapshotEqParams = nullptr;
        uint64_t snapshotEqCoeffHash = 0;
    };

    //----------------------------------------------------------
     // DSPコア (Audio Threadで実行される処理のコンテナ)
    //----------------------------------------------------------
    struct DSPCore
    {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        static std::atomic<uint32_t> liveCount;
        // ★ WORK113 変更1: UUID 枯渇フラグ（DIAG 専用・プロセス寿命）。
        [[nodiscard]] static bool uuidExhausted() noexcept;
#endif

        struct DCBlockerRuntimeState
        {
            convo::UltraHighRateDCBlocker outputL, outputR;
            convo::UltraHighRateDCBlocker inputL, inputR;
            convo::UltraHighRateDCBlocker oversampledL, oversampledR;

            void init(double sampleRate, double processingRate) noexcept
            {
                outputL.init(sampleRate, 3.0);
                outputR.init(sampleRate, 3.0);
                inputL.init(sampleRate, 3.0);
                inputR.init(sampleRate, 3.0);
                oversampledL.init(processingRate, 1.0);
                oversampledR.init(processingRate, 1.0);
            }

            void reset() noexcept
            {
                outputL.reset();
                outputR.reset();
                inputL.reset();
                inputR.reset();
                oversampledL.reset();
                oversampledR.reset();
            }
        };

        struct ConvolverRuntimeState
        {
            ConvolverProcessor* processor = nullptr;

            void bind(ConvolverProcessor& value) noexcept
            {
                processor = &value;
            }

            ConvolverProcessor& ref() noexcept
            {
                jassert(processor != nullptr);
                return *processor;
            }

            const ConvolverProcessor& ref() const noexcept
            {
                jassert(processor != nullptr);
                return *processor;
            }

            void prepare(AudioEngine* ownerEngine, double processingRate, int processingBlockSize) noexcept
            {
                auto& proc = ref();
                jassert(ownerEngine != nullptr);
                proc.setRcuProvider(*ownerEngine);
                proc.prepareToPlay(processingRate, processingBlockSize);
            }

            void resetForRuntime() noexcept
            {
                ref().reset();
            }

            void cleanupForRuntime() noexcept
            {
                ref().cleanup();
            }
        };

        struct EQRuntimeState
        {
            EQProcessor* processor = nullptr;

            void bind(EQProcessor& value) noexcept
            {
                processor = &value;
            }

            EQProcessor& ref() noexcept
            {
                jassert(processor != nullptr);
                return *processor;
            }

            const EQProcessor& ref() const noexcept
            {
                jassert(processor != nullptr);
                return *processor;
            }

            void prepare(double processingRate, int internalMaxBlock) noexcept
            {
                ref().prepareToPlay(processingRate, internalMaxBlock);
            }

            void resetForRuntime() noexcept
            {
                ref().reset();
            }

            void cleanupForRuntime() noexcept
            {
                ref().cleanup();
            }
        };

        struct RampRuntimeState
        {
            int fadeInSamplesLeft = 0;
            convo::LinearRamp bypassFadeGainDouble;
            bool bypassedDouble = false;
            // ★ B01: Float 版 bypass blend 用メンバ (Double 版と同一構造)
            convo::LinearRamp bypassFadeGainFloat;
            bool bypassedFloat = false;

            void prepare(double sampleRate) noexcept
            {
                bypassFadeGainDouble.reset(sampleRate, 0.005);
                bypassFadeGainDouble.setCurrentAndTargetValue(1.0);
                bypassedDouble = false;
                // ★ B01: Float 版も同じフェード時間で初期化
                bypassFadeGainFloat.reset(sampleRate, 0.005);
                bypassFadeGainFloat.setCurrentAndTargetValue(1.0);
                bypassedFloat = false;
                fadeInSamplesLeft = 0;
            }

            void resetForRuntime() noexcept
            {
                bypassFadeGainDouble.setCurrentAndTargetValue(1.0);
                bypassedDouble = false;
                // ★ B01: Float 版もリセット
                bypassFadeGainFloat.setCurrentAndTargetValue(1.0);
                bypassedFloat = false;
                fadeInSamplesLeft = 0;
            }
        };

        struct HistoryRuntimeState
        {
            convo::ScopedAlignedPtr<double> fixedLatencyBufferL;
            convo::ScopedAlignedPtr<double> fixedLatencyBufferR;
            int fixedLatencyBufferSize = 0;
            int fixedLatencyWritePos = 0;
            int fixedLatencySamples = 0;
            double softClipPrevSample[2] = {0.0, 0.0};

            void clearSoftClipHistory() noexcept
            {
                softClipPrevSample[0] = 0.0;
                softClipPrevSample[1] = 0.0;
            }

            void configureFixedLatencySamples(int samples, int maxInternalBlockSize) noexcept
            {
                const int clamped = std::max(0, samples);
                fixedLatencySamples = clamped;
                fixedLatencyWritePos = 0;

                const int requiredSize = clamped + std::max(1, maxInternalBlockSize) + 2;
                if (requiredSize > fixedLatencyBufferSize || !fixedLatencyBufferL || !fixedLatencyBufferR)
                {
                    auto newDelayL = convo::makeAlignedArray<double>(static_cast<size_t>(requiredSize));
                    auto newDelayR = convo::makeAlignedArray<double>(static_cast<size_t>(requiredSize));

                    juce::FloatVectorOperations::clear(newDelayL.get(), requiredSize);
                    juce::FloatVectorOperations::clear(newDelayR.get(), requiredSize);

                    fixedLatencyBufferL = std::move(newDelayL);
                    fixedLatencyBufferR = std::move(newDelayR);
                    fixedLatencyBufferSize = requiredSize;
                }
                else if (fixedLatencyBufferSize > 0)
                {
                    juce::FloatVectorOperations::clear(fixedLatencyBufferL.get(), fixedLatencyBufferSize);
                    juce::FloatVectorOperations::clear(fixedLatencyBufferR.get(), fixedLatencyBufferSize);
                }
            }

            void resetForRuntime() noexcept
            {
                fixedLatencyWritePos = 0;
                if (fixedLatencyBufferL && fixedLatencyBufferSize > 0)
                    juce::FloatVectorOperations::clear(fixedLatencyBufferL.get(), fixedLatencyBufferSize);
                if (fixedLatencyBufferR && fixedLatencyBufferSize > 0)
                    juce::FloatVectorOperations::clear(fixedLatencyBufferR.get(), fixedLatencyBufferSize);
                clearSoftClipHistory();
            }
        };

        struct ProcessingState
        {
            bool eqBypassed;
            bool convBypassed;
            ProcessingOrder order;
            AnalyzerSource analyzerSource;
            bool analyzerEnabled;
            bool softClipEnabled;
            float saturationAmount;
            double inputHeadroomGain;
            double outputMakeupGain;
            double convolverInputTrimGain; // EQThenConvolver 時のコンボルバー入力トリム
            // 出力周波数フィルターモード
            convo::HCMode convHCMode;  // ① ハイカットモード
            convo::LCMode convLCMode;  // ① ローカットモード
            convo::HCMode eqLPFMode;   // ② EQローパスモード
            int adaptiveCoeffBankIndex;
            const CoeffSet* adaptiveCoeffSet;
            uint32_t adaptiveCoeffGeneration;
            int adaptiveCaptureSampleRateHz;
            int adaptiveCaptureBitDepth;
            uint64_t captureSessionId;
            LockFreeRingBuffer<AudioBlock, 4096>* adaptiveCaptureQueue;
            const convo::EQParameters* eqParams;
            const EQCoeffCache* eqCache;
            uint64_t eqCoeffHash;
        };

        DSPCore();
        DSPCore(const DSPCore&) = delete;
        DSPCore& operator=(const DSPCore&) = delete;

    ~DSPCore()
    {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        const uint32_t oldLive = liveCount.fetch_sub(1, std::memory_order_relaxed);
        (void)oldLive;
        jassert(oldLive > 0);
        // ★ WORK113 変更1: 識別レジストリへ物理破棄を通知（NonRT・全破棄経路を覆う）。
        convo::diag::registry().coreDestroyed(runtimeUuid);
#endif
        // Explicitly clean up convolver resources to ensure no WDL memory is leaked,
        // especially for instances that are destroyed from the trash bin.
        convolver.forceCleanup();
    }

    void prepare(double sampleRate, int samplesPerBlock, int bitDepth, int manualOversamplingFactor, OversamplingType oversamplingType, NoiseShaperType selectedNoiseShaperType, AudioEngine* owner);
    void setFixedLatencySamples(int samples);
    void reset();
        void process(const juce::AudioSourceChannelInfo& bufferToFill, LockFreeAudioRingBuffer& analyzerFifo,
             std::atomic<float>* inputLevelLinear,
             std::atomic<float>* outputLevelLinear, const ProcessingState& state);
    void processToBuffer(const juce::AudioSourceChannelInfo& source,
                         juce::AudioBuffer<float>& destination,
                 LockFreeAudioRingBuffer& analyzerFifo,
                 std::atomic<float>* inputLevelLinear,
                 std::atomic<float>* outputLevelLinear,
                         const ProcessingState& state);
    void processDouble(juce::AudioBuffer<double>& buffer,
                   LockFreeAudioRingBuffer& analyzerFifo,
                   std::atomic<float>* inputLevelLinear,
                   std::atomic<float>* outputLevelLinear,
                       const ProcessingState& state);
    void processDoubleToBuffer(const juce::AudioBuffer<double>& source,
                               juce::AudioBuffer<double>& destination,
                       LockFreeAudioRingBuffer& analyzerFifo,
                       std::atomic<float>* inputLevelLinear,
                       std::atomic<float>* outputLevelLinear,
                               const ProcessingState& state);
        ConvolverProcessor convolver;
        EQProcessor eq;
        // DC blocker state is detached from DSP graph members.
        std::unique_ptr<DCBlockerRuntimeState> dcBlockerState;
        std::unique_ptr<ConvolverRuntimeState> convolverState;
        std::unique_ptr<EQRuntimeState> eqState;
        std::unique_ptr<RampRuntimeState> rampState;
        std::unique_ptr<HistoryRuntimeState> historyState;

        DCBlockerRuntimeState& dcBlockers() noexcept
        {
            jassert(dcBlockerState != nullptr);
            return *dcBlockerState;
        }

        const DCBlockerRuntimeState& dcBlockers() const noexcept
        {
            jassert(dcBlockerState != nullptr);
            return *dcBlockerState;
        }

        ConvolverProcessor& convolverRt() noexcept
        {
            jassert(convolverState != nullptr);
            return convolverState->ref();
        }

        const ConvolverProcessor& convolverRt() const noexcept
        {
            jassert(convolverState != nullptr);
            return convolverState->ref();
        }

        EQProcessor& eqRt() noexcept
        {
            jassert(eqState != nullptr);
            return eqState->ref();
        }

        const EQProcessor& eqRt() const noexcept
        {
            jassert(eqState != nullptr);
            return eqState->ref();
        }

        RampRuntimeState& ramps() noexcept
        {
            jassert(rampState != nullptr);
            return *rampState;
        }

        const RampRuntimeState& ramps() const noexcept
        {
            jassert(rampState != nullptr);
            return *rampState;
        }

        HistoryRuntimeState& histories() noexcept
        {
            jassert(historyState != nullptr);
            return *historyState;
        }

        const HistoryRuntimeState& histories() const noexcept
        {
            jassert(historyState != nullptr);
            return *historyState;
        }

        ::convo::PsychoacousticDither dither;
        ::convo::FixedNoiseShaper fixedNoiseShaper;
        ::convo::Fixed15TapNoiseShaper fixed15TapNoiseShaper;
        LatticeNoiseShaper adaptiveNoiseShaper;
        // 出力周波数フィルター (① ハイカット/ローカット / ② ローパス/ハイパス)
        convo::OutputFilter outputFilter;

        CustomInputOversampler oversampling;
        CustomInputOversampler softClipOS; // 局所2倍OS（SoftClip用、prepareSingleStageで構築）
        size_t oversamplingFactor = 1;
        OversamplingType activeOversamplingType = OversamplingType::IIR;
        // ★ [P1-1] Simple Peak Limiter (Release-only, LookAhead なし)
        ::SimplePeakLimiter peakLimiter;

        int ditherBitDepth = 0; // DSPCore内でディザリング判定に使用
        NoiseShaperType noiseShaperType = NoiseShaperType::Psychoacoustic;
        uint32_t activeAdaptiveCoeffGeneration = 0;
        int activeAdaptiveCoeffBankIndex = -1;
        // ISR-safe switch counter (atom, RT-path). Read by Message Thread for diagnostics.
        std::atomic<uint64_t> adaptiveBankSwitchCount { 0 };
        uint64_t currentCaptureSessionId = 0;
        std::uint64_t runtimeUuid = 0;
        double sampleRate = 0.0;

        // TruePeak検出器（BS.1770-4/5準拠）
        ::TruePeakDetector truePeakDetector;
        // LUFSラウドネスメーター（BS.1770-4/5 + EBU R128）
        ::LoudnessMeter loudnessMeter;

    // 【パッチ3】MKL用rawアライメントバッファ（vector完全排除・ガイドライン厳守）
        convo::ScopedAlignedPtr<double> alignedL;
        convo::ScopedAlignedPtr<double> alignedR;
        int alignedCapacity = 0;                  // 現在確保済み容量（再確保判定用）

        int maxSamplesPerBlock = 0;               // ホスト指定の入力ブロック上限（DSPCore::prepare() で設定）
        // work60: dsp->process()直前にAudioBlockから設定、logEqTimeで読取
        uint64_t currentCallbackSeq { 0 };
        uint32_t currentCpu { UINT32_MAX };

        // ─────────────────────────────────────────────────────────────
        // 【Issue 3 修正】内部処理用最大バッファサイズ
        // 理由: Oversampling有効時（最大8x）、processSamplesUp() 後の
        //      ブロックサイズが PrepareBlockSizingPolicy::apply() の値 × 8
        //      まで拡大しうるため。固定で ×8 確保することで RCU 再構築時の
        //      resize を回避する。
        //      ★ v8.3: SAFE_MAX_BLOCK_SIZE(65536) floor は廃止。
        //        prepare() 時は kMinimumPrepareBlock(256) または actual
        //        samplesPerBlock が使用される。
        // ─────────────────────────────────────────────────────────────
        int maxInternalBlockSize = 0;             // OS考慮後の最大サイズ（prepare samplesPerBlock × 8）
        static constexpr int FADE_IN_SAMPLES = 2048; // 42ms @ 48kHz
        // B2: processDouble 用のバイパスフェード状態
        convo::ScopedAlignedPtr<double> dryBypassBufferDoubleL;
        convo::ScopedAlignedPtr<double> dryBypassBufferDoubleR;
        int dryBypassCapacityDouble = 0;

        // Helpers
        float measureLevel (const juce::dsp::AudioBlock<const double>& block) const noexcept;
        void applyFixedLatencyDelay(double* dataL, double* dataR, int numSamples) noexcept;
        void pushToFifo(const juce::dsp::AudioBlock<const double>& block,
                        LockFreeAudioRingBuffer& analyzerFifo) const noexcept;
        // analyzerInputTap=true の場合、ヘッドルームゲイン適用前の raw 入力を
        // analyzerFifo にプッシュする。
        // これにより、インプットスペアナ/レベルメーターがヘッドルーム非適用の
        // "入力されたデータそのもの" を表示できる。
        float processInput(const juce::AudioSourceChannelInfo& bufferToFill, int numSamples,
                           double headroomGain,
                           bool analyzerInputTap,
                       LockFreeAudioRingBuffer& analyzerFifo) noexcept;
        void processOutput(const juce::AudioSourceChannelInfo& bufferToFill,
                           int numSamples,
                           const ProcessingState& state) noexcept;
        float processInputDouble(const juce::AudioBuffer<double>& buffer, int numSamples,
                                 double headroomGain,
                                 bool analyzerInputTap,
                           LockFreeAudioRingBuffer& analyzerFifo) noexcept;
        void processOutputDouble(juce::AudioBuffer<double>& buffer,
                                 int numSamples,
                                 const ProcessingState& state) noexcept;
        // ★ v8.3: TrackedMemoryStatistics — 診断用メモリ追跡統計
        //   「正確な物理メモリ使用量」ではなく「診断目的の追跡対象アロケーション統計」
        //   ASSERT_NON_RT_THREAD() 必須 — RT スレッドからの呼び出しは禁止
        struct TrackedMemoryStatistics {
            size_t oversampling = 0;       // Oversampling work buffers
            size_t softClip = 0;           // SoftClip OS work buffers
            size_t eqProcessor = 0;        // EQ scratch/dry/parallel/structure/msWorkBuffer
            size_t alignedBuffers = 0;     // alignedL/R + dryBypassL/R
            size_t latencyBuffers = 0;     // fixedLatency × 4
            size_t truePeakDetector = 0;   // TruePeakDetector internal
            size_t convolver = 0;          // Convolver internal (no IR = minimal)
            size_t crossfade = 0;          // JUCE crossfade buffers
            size_t misc = 0;               // DCBlocker/LoudnessMeter/PeakLimiter/NoiseShaper
            size_t otherTracked = 0;       // tracked だが特定カテゴリに分類されないもの
            // totalTracked はメンバとして保持せず、SUM(categories) で算出

            [[nodiscard]] size_t totalTracked() const noexcept {
                return oversampling + softClip + eqProcessor + alignedBuffers
                     + latencyBuffers + truePeakDetector + convolver + crossfade
                     + misc + otherTracked;
            }
        };

        // ★ v8.3: NonRT 専用 — 診断メモリ統計収集
        //   ASSERT_NON_RT_THREAD() 必須
        [[nodiscard]] TrackedMemoryStatistics collectTrackedMemoryStatistics() const noexcept;

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        // ★ D162-1R-B: DSP 単位 footprint 診断（DIAG 専用・挙動変更なし）。
        //   実測値のみを保持する（推定値・残差押し込みは禁止）。未計測カテゴリ
        //   (oversampler/loudness/truePeak) は 0 のまま＝計上対象外（UNMEASURED）。
        struct DiagFootprint
        {
            size_t convolver = 0;   // ConvolverProcessor 固定バッファ（delay/dry/smoothing/oldDry/wet/fadeRamp）
            size_t irData = 0;      // StereoConvolver::irData[2]
            size_t nuc = 0;         // NUC ×2 MKL バッファ合計
            size_t ipp = 0;         // NUC ×2 IPP spec+work 合計
            size_t latency = 0;     // HistoryRuntimeState::fixedLatencyBufferL/R
            size_t eq = 0;          // EQProcessor バッファ
            size_t other = 0;       // 実測だが分類外のもの（現行 0 固定）
            [[nodiscard]] size_t total() const noexcept { return convolver + irData + nuc + ipp + latency + eq + other; }
        };

        // capture 時点の generation（enqueuePublicationIntentForRuntimeCommit が唯一の stamp 経路）。
        std::atomic<std::uint64_t> diagGeneration { 0 };
        DiagFootprint diagFootprint {};             // 非 RT 前提（capture/stamp/destroy は全て NonRT）
        bool diagFootprintCaptured { false };       // 非 RT 前提（diagFootprint と同系・write-only marker）

        // NonRT 専用: 実測 footprint の取得（publish 前の DSPCore を capture 時点の
        // 構築スレッドまたは Message Thread から呼ぶこと）。
        [[nodiscard]] DiagFootprint diagCaptureFootprint() noexcept;
#endif

        // ★ B-2 (2026-11-01): 診断 sink の所有者契約。
        //   - バッファ本体は AudioEngine が所有する。ここは非所有ポインタのみ。
        //   - ownerId は識別情報であり逆参照しない（0 は未束縛の予約値）。
        //   - bind は NonRT（prepare）のみ。RT は acquire load で読むだけ。
        [[nodiscard]] std::uint64_t diagOwnerId() const noexcept { return diagOwnerId_; }
        [[nodiscard]] DiagSink* diagSink() const noexcept
        {
            return convo::consumeAtomic(diagSink_, std::memory_order_acquire);
        }
        void attachDiagSink(DiagSink* sink, std::uint64_t ownerId) noexcept;
        void detachDiagSink() noexcept;

        std::uint64_t diagOwnerId_ { 0 };
        std::atomic<DiagSink*> diagSink_ { nullptr };

    private:
        static std::atomic<std::uint64_t> runtimeUuidCounterStorage_;
        static std::atomic<std::uint64_t>& runtimeUuidCounter() noexcept;
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        // ★ WORK113 変更1: 採番の枯渇を示すフラグ（カウンタと同じ static storage）。
        static std::atomic<bool> uuidExhaustedStorage_;
#endif
        [[nodiscard]] static std::uint64_t reserveNextRuntimeUuid() noexcept;
        static double musicalSoftClip(double x, double threshold, double knee, double asymmetry) noexcept;
    };

    class Listener
    {
    public:
        virtual ~Listener() = default;
        virtual void eqSettingsChanged() = 0;
    };

    // FIFO設定
    static constexpr int FIFO_SIZE = 1048576;  // Lock-free FIFO サイズ (2^20, SAFE_MAX_BLOCK_SIZE * 8x OS をカバー)

    // EQ応答曲線計算用の定数
    static constexpr int   NUM_DISPLAY_BARS = 128;
    static constexpr float EQ_GAIN_EPSILON = 0.01f;          // ゲインがこれ以下なら無視
    static constexpr float EQ_UNITY_GAIN_EPSILON = 1.0e-5f;  // 1.0との比較用

    // ── 安全性制限 ──
    static constexpr double SAFE_MIN_SAMPLE_RATE = 8000.0;
    static constexpr double SAFE_MAX_SAMPLE_RATE = 768000.0;
    static constexpr int    SAFE_MAX_BLOCK_SIZE  = 65536; // 8x Oversampling対応のため拡張
    // ★ v8.3: PrepareBlockSizingPolicy — prepare 時のブロックサイズ決定ポリシー
    //   （Allocator/AllocationPolicy ではなく、あくまで「初期ブロックサイズの下限決定」）
    struct PrepareBlockSizingPolicy {
        static constexpr int kMinimumPrepareBlock = 256; // 最低確保ブロックサイズ
        [[nodiscard]] static constexpr int apply(int samplesPerBlock) noexcept {
            jassert(samplesPerBlock > 0);
            return std::max(kMinimumPrepareBlock, samplesPerBlock);
        }
    };

    //----------------------------------------------------------
    // コンストラクタ
    //----------------------------------------------------------
    AudioEngine();
    ~AudioEngine() override;
    void initialize();

    //----------------------------------------------------------
    // AudioSource インターフェース
    //----------------------------------------------------------
    void prepareToPlay (int samplesPerBlockExpected, double sampleRate) override;
    void releaseResources() override;
    void getNextAudioBlock (const juce::AudioSourceChannelInfo& bufferToFill) override;

    /** Returns true if the engine is in a prepared state and needs releaseResources(). */
    [[nodiscard]] bool isEnginePrepared() const noexcept
    {
        return convo::consumeAtomic(lifecycleState, std::memory_order_relaxed)
               == EngineLifecycleState::Prepared;
    }

    // ★ D167-2: terminal-release intent — releaseResources の reconfigure / terminal 境界の
    //   明示信号。JUCE 契約上 releaseResources() は reconfigure（device switch / SR・BS 変更 /
    //   device 再列挙）と terminal shutdown の両方で同一入口から呼ばれ、callee 側からは
    //   terminal 性を判定できない（D166 §3 caller matrix — DS-F2 root cause）。
    //   terminal teardown を意図する caller（MainApplication::shutdown / test harness stop）
    //   は releaseResources() を呼ぶ前に本 API で意図を明示する。
    //   - consume-once: releaseResources() の terminal branch が受領時に消費する。
    //   - reconfigure pass は本フラグを消費しない（terminal intent は次の pass まで保持）。
    //   - ShutdownRuntime への reopen API は存在しない（INV-LIFE-9 不変）。本信号は
    //     「どちらの pass を実行するか」の選択のみを提供し、admission FSM を変更しない。
    void requestTerminalRelease() noexcept
    {
        convo::publishAtomic(terminalReleaseRequested_, true, std::memory_order_release);
    }

    [[nodiscard]] bool isTerminalReleaseRequested() const noexcept
    {
        return convo::consumeAtomic(terminalReleaseRequested_, std::memory_order_acquire);
    }

    // ==================================================================
    // EBR (Epoch-Based Reclamation) 基盤
    // ==================================================================
    void tryReclaimResources() noexcept;

    // RCU Reader Support
    [[nodiscard]] uint64_t snapshotRcuEpoch() noexcept;
    void enterRcuReader(int readerIndex) noexcept;
    void exitRcuReader(int readerIndex) noexcept;
    [[nodiscard]] uint64_t markRetireEpoch() noexcept;
    [[nodiscard]] uint64_t currentRetireEpoch() const noexcept;
    uint64_t advanceRetireEpoch() noexcept;
    [[nodiscard]] bool enqueueRetireEpochBounded(void* ptr, void (*deleter)(void*), uint64_t epoch) noexcept;
    [[nodiscard]] uint32_t activeEpochObserverCount() const noexcept;

    // ★ HW-1: 最新の publicationEpoch を取得
    //   ★ dash2 §1.7 (Phase G CW-1): read-source singularization — published-world epoch は
    //     RuntimeStore::current（RuntimeWorldAuthority::observePublishedWorld）が単一 source。
    //     ［swap 点（publishAndSwap）で公開された authoritative world の epoch。旧 currentWorld_
    //       は CW-3c で削除済み — 単一 linearization 点（swap）］
    [[nodiscard]] convo::isr::PublicationEpoch currentPublicationEpoch() const noexcept {
        const auto* world = worldAuthority_.observePublishedWorld();
        return world ? world->publication.epoch : convo::isr::PublicationEpoch{0};
    }

    // ★ FIX-D1: 順序付き epoch 差分（ordered difference）。事前条件: a >= b。
    static uint64_t publicationEpochDistance(uint64_t a, uint64_t b) noexcept {
        return (a >= b) ? (a - b) : 0;  // a<b は事前条件違反（epoch 単調増加）
    }

    // ── HW-1: Publication Metadata Propagation ──
    // storeReceipt: DSPTransition から publication epoch を預かる。
    // ★ 状態遷移: [empty] → [has_receipt]
    // ★ 同期: pendingReceipt_ 書込み → receiptReady_.store(true, release)
    // ★ P1-2: PublishReceipt に DSPHandle を保持（逆引き回避）
    void storeReceipt(convo::isr::DSPHandle handle,
                      convo::isr::PublicationEpoch epoch) noexcept {
        if (fatal_.load(std::memory_order_relaxed) || receiptReady_.load(std::memory_order_relaxed)) {
            assert(false && "storeReceipt: not in Empty state");
            return;
        }
        pendingReceipt_.emplace(PublishReceipt{handle, epoch, 0});
        convo::publishAtomic(receiptReady_, true, std::memory_order_release);
    }

    // retirePublishedDSP: Timer CAS retire パスで呼ばれる。
    // pendingReceipt_ から epoch を取り出し、DSPLifetimeManager 経由で retire に伝搬する。
    // Precondition: current は fadingRuntimeDSPSlot の CAS 成功で取得済み。
    void retirePublishedDSP(DSPCore* current, DSPLifetimeManager& lifetimeMgr) noexcept;

    // ★ D132 (M2): fading DSP の唯一の ownership terminalization primitive。
    //   completion / timeout / overlap claim-fail の全経路がここに収束する
    //   （INV-XFADE-COMP-2: terminal transition は exactly-once — CAS + 冪等 retire）。
    //   identity は CAS 取得の DSPCore*（一次）+ receipt.handle の resolve 交叉検証。
    void terminalizeFadingDSP() noexcept;

    // ★ P1-2: resetReceipt — pendingReceipt_ を安全に解放する。
    //   Normal Retire: receipt 一致後、リセット。
    //   Emergency/Stale: quarantine Intent を発行後、リセット。
    //   ISR: Coordinator の ACK を待ってから pendingReceipt_ を解放する。
    void resetReceipt() noexcept;

    // ★ P0-4A OBSERVE-7: ACK(reclaim complete) — Coordinator からの解放通知
    //   processIntent() 完了後に Coordinator が呼び出す。
    //   pendingReceipt_ を安全に解放し、Timer が次回処理できるようにする。
    void markReceiptReclaimComplete() noexcept {
        pendingReceipt_.reset();
        convo::publishAtomic(receiptReady_, false, std::memory_order_release);
    }

    // ★ S-2: HealthState 参照を公開（Admission / Builder / Crossfade / Transition から参照）
    [[nodiscard]] const std::atomic<convo::ISRHealthState>* getHealthStateRef() const noexcept {
        return m_healthMonitor.getHealthStateRef();
    }

    // ★ Phase-2: NonRT(MessageThread) → Policy 生成時に acquire で読み取り
    //   書き込み元: prepareToPlay() (MessageThread) :: release
    //   実装は AudioEngine.Publication.cpp (CrossfadeAuthority.h 完全型が必要)
    [[nodiscard]] convo::isr::CrossfadePolicy makeCrossfadePolicy() const noexcept;

    // ★ B4: Producer 共通の Decision snapshot 生成（Decision + Handle を一括生成）。
    //   oldHandle が null の Producer（idle publish #4/#5/#6）は crossfade 判定をスキップし、
    //   old DSP retire 意図なしとして固定する。Rebuild (#7) のみ current active DSP handle を渡す
    //   （old DSP を retire する意図を表現）。判定ロジックは Orchestrator の 3-step
    //   (evaluate → null fallback → HealthState Critical 抑制) と同一。
    //   実装は AudioEngine.Publication.cpp（CrossfadeAuthority.h 完全型が必要）。
    [[nodiscard]] convo::isr::RuntimeIntentCoordinator::PublishDecisionSnapshot makePublishDecisionSnapshot(
        const RuntimePublishWorld* newWorld,
        const convo::isr::DSPHandle& newHandle,
        const convo::isr::DSPHandle& oldHandle,
        bool idleMirror = false) noexcept;

    // ★ Phase-2.5: DSPTransition 等から HealthEvent を非同期投入
    //   DSPTransition は Non-RT スレッドで動作するため、onHealthEvent を直接呼び出しても安全。
    //   Timer 経由の async 化（SPSC queue → Timer tick → onHealthEvent）は将来の最適化対象。
    void enqueueHealthEvent(const convo::HealthEvent& event) noexcept {
        onHealthEvent(event);
    }

    void processBlockDouble (juce::AudioBuffer<double>& buffer);

    // ★ [P1-4] template 統合用エントリポイント（準備のみ。未使用）
    struct AudioCallbackAuthorityView; // 前方宣言 (L1977 で完全定義)

    void changeListenerCallback(juce::ChangeBroadcaster* source) override;
    void convolverParamsChanged(ConvolverProcessor* processor) override;
    void timerCallback() override;
    // ★ T1 (G2-1): worldReclaimCount delta → releaseObserved transfer（production/test 共通 step）。
    //   timerCallback と driveWorldRetirementSamplerForMeasurement の双方から呼ばれ semantic drift を防ぐ。
    //   実装は AudioEngine.Timer.cpp。releaseObserved の authoritative writer 経路はこの step のみ（D86 案B）。
    void transferWorldReclaimDeltaForTelemetry() noexcept;
    // ★ T1 (G2-2): production / test 共通 measurement step（transfer + estimate/max + tag + samplerTick + reference 同期）。
    //   production 順序契約: 1.transfer 2.estimate 3.max 4.tag 5.samplerTick 6.reference 同期（変更禁止）。
    //   timerCallback と driveWorldRetirementSamplerForMeasurement の双方から呼ばれる唯一の measurement 実装。
    void runWorldRetirementMeasurementStep() noexcept;

    //----------------------------------------------------------
    // 外部インターフェース (Message Thread)
    //----------------------------------------------------------
    ConvolverProcessor& getConvolverProcessor() { return uiConvolverProcessor; }
    [[nodiscard]] const ConvolverProcessor& getConvolverProcessor() const { return uiConvolverProcessor; }

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    // テスト専用: 係数キャッシュの衝突スロットでキー照合と退避を検証する。
    bool debugRunEqCacheCollisionProbe() { return eqCacheManager.debugRunCollisionProbe(); }
    // テスト専用: 無効バンドのキー正規化で同一キャッシュが再利用されることを検証する。
    bool debugRunEqDisabledBandKeyProbe() { return eqCacheManager.debugRunDisabledBandKeyProbe(); }
    // テスト専用: 40 段の衝突連鎖でも探索が成功することを検証する。
    bool debugRunEqCacheProbeDepthProbe() { return eqCacheManager.debugRunProbeDepthProbe(); }
    // ★ Issue #314 / #317: idle publish の build 直前 hook。path 引数は呼び出し経路を表す:
    //     1 = helper 経路（tryPublishIdleWorldFireAndForget）
    //     2 = GlobalSnapshot fade 完了の inline 経路（timerCallback の tryCompleteFade ブロック）
    //   null を渡すと解除する。Message Thread からのみ設定・解除する。
    void setIdlePublishBeforeBuildHookForTest(void (*fn)(void*, int), void* ctx) noexcept
    {
        convo::publishAtomic(idlePublishBeforeBuildHookCtx, ctx, std::memory_order_release);
        convo::publishAtomic(idlePublishBeforeBuildHook, fn, std::memory_order_release);
    }

    // ★ Issue #328 候補1A: Producer Lease 境界の test-only hook。
    //   phase 0 = mutex wait 前、1 = mutex 取得後（Lease active）、2 = release 直前。
    using PublishProducerLeaseHookFn = void (*)(void*, int);
    void setPublishProducerLeaseHookForTest(PublishProducerLeaseHookFn fn, void* ctx) noexcept
    {
        convo::publishAtomic(publishProducerLeaseHookCtxForTest, ctx, std::memory_order_release);
        convo::publishAtomic(publishProducerLeaseHookForTest, fn, std::memory_order_release);
    }

    // ★ Issue #328 候補1A: CoordinatorLoop の Receipt 完了通知順を観測する test-only observer。
    using PublishReceiptObserverFn = void (*)(void*, convo::isr::PublicationSequenceId);
    void setPublishReceiptObserverForTest(PublishReceiptObserverFn fn, void* ctx) noexcept
    {
        convo::publishAtomic(publishReceiptObserverCtxForTest, ctx, std::memory_order_release);
        convo::publishAtomic(publishReceiptObserverForTest, fn, std::memory_order_release);
    }
    void noteStaleIdleBasisRejectForTest() noexcept
    {
        convo::fetchAddAtomic(staleIdleBasisRejectCount_, std::uint64_t{1},
                              std::memory_order_acq_rel);
    }
    void noteIdleCurrentMismatchRejectForTest() noexcept
    {
        convo::fetchAddAtomic(idleCurrentMismatchRejectCount_, std::uint64_t{1},
                              std::memory_order_acq_rel);
    }
    [[nodiscard]] std::uint64_t staleIdleBasisRejectCountForTest() const noexcept
    {
        return convo::consumeAtomic(staleIdleBasisRejectCount_, std::memory_order_acquire);
    }
    [[nodiscard]] std::uint64_t idleCurrentMismatchRejectCountForTest() const noexcept
    {
        return convo::consumeAtomic(idleCurrentMismatchRejectCount_, std::memory_order_acquire);
    }
#endif
    EQEditProcessor& getEQProcessor() { return uiEqEditor; }
    ThreadAffinityManager& getAffinityManager() noexcept { return affinityManager; }
    [[nodiscard]] const ThreadAffinityManager& getAffinityManager() const noexcept { return affinityManager; }

    // ========================================================
    // EQ Parameter Wrappers (Thread-safe delegation to uiEqEditor)
    // ========================================================
    void setEQBandGain(int band, float gainDb) { uiEqEditor.setBandGain(band, gainDb); }
    void setEQBandFrequency(int band, float freq) { uiEqEditor.setBandFrequency(band, freq); }
    void setEQBandQ(int band, float q) { uiEqEditor.setBandQ(band, q); }
    void setEQBandEnabled(int band, bool enabled) { uiEqEditor.setBandEnabled(band, enabled); }
    void setEQBandType(int band, EQBandType type) { uiEqEditor.setBandType(band, type); }
    void setEQBandChannelMode(int band, EQChannelMode mode) { uiEqEditor.setBandChannelMode(band, mode); }
    void setEQTotalGain(float gainDb) { uiEqEditor.setTotalGain(gainDb); }
    void setEQAGCEnabled(bool enabled) { uiEqEditor.setAGCEnabled(enabled); }
    void setEQNonlinearSaturation(float value) noexcept { uiEqEditor.setNonlinearSaturation(value); }
    void setEQFilterStructure(EQProcessor::FilterStructure mode) noexcept { uiEqEditor.setFilterStructure(mode); }

    [[nodiscard]] EQBandParams getEQBandParams(int band) const { return uiEqEditor.getBandParams(band); }
    [[nodiscard]] EQBandType getEQBandType(int band) const { return uiEqEditor.getBandType(band); }
    [[nodiscard]] EQChannelMode getEQBandChannelMode(int band) const { return uiEqEditor.getBandChannelMode(band); }
    [[nodiscard]] float getEQTotalGain() const { return uiEqEditor.getTotalGain(); }
    [[nodiscard]] bool isEQAGCEnabled() const { return uiEqEditor.getAGCEnabled(); }
    [[nodiscard]] float getEQNonlinearSaturation() const noexcept { return uiEqEditor.getNonlinearSaturation(); }
    [[nodiscard]] EQProcessor::FilterStructure getEQFilterStructure() const noexcept { return uiEqEditor.getFilterStructure(); }
    [[nodiscard]] const void* getEQStateSnapshot() const { return uiEqEditor.getEQStateSnapshot(); }
    void resetEQToDefaults() { uiEqEditor.resetToDefaults(); }

    // acquire: prepareToPlay/releaseResources の release と HB し、有効なサンプルレートを取得。
    [[nodiscard]] double getSampleRate() const { return consumeAtomic(currentSampleRate, std::memory_order_acquire); }
    [[nodiscard]] double getProcessingSampleRate() const;
    struct LatencyBreakdown
    {
        int oversamplingLatencyBaseRateSamples = 0;
        int convolverAlgorithmLatencyBaseRateSamples = 0;
        int convolverIRPeakLatencyBaseRateSamples = 0;
        int convolverTotalLatencyBaseRateSamples = 0;
        int softClipLatencyBaseRateSamples = 0; // 局所2倍OS (SoftClip用)
        int totalLatencyBaseRateSamples = 0;
    };

    [[nodiscard]] LatencyBreakdown getCurrentLatencyBreakdown() const;
    [[nodiscard]] int getCurrentLatencySamples() const;
    [[nodiscard]] int getTotalLatencySamples() const;  // PDC 用エイリアス (getCurrentLatencySamples と同値)

    // 【Fix Bug #8】gainToDecibels (std::log10 / libm) を Audio Thread から排除。
    // Audio Thread は linear gain を inputLevelLinear / outputLevelLinear に格納し、
    // getter (UI Thread) で dB 変換する。
    // acquire: Audio Thread の release publishAtomic (inputLevelLinear/outputLevelLinear) と HB
    //          し、最新のレベル値を UI Thread から安全に取得する。
    [[nodiscard]] float getInputLevel() const
    {
        const float linear = consumeAtomic(inputLevelLinear, std::memory_order_acquire);
        return (linear > LEVEL_METER_MIN_MAG)
               ? juce::Decibels::gainToDecibels(linear)
               : LEVEL_METER_MIN_DB;
    }
    [[nodiscard]] float getOutputLevel() const
    {
        const float linear = consumeAtomic(outputLevelLinear, std::memory_order_acquire);
        return (linear > LEVEL_METER_MIN_MAG)
               ? juce::Decibels::gainToDecibels(linear)
               : LEVEL_METER_MIN_DB;
    }




    [[nodiscard]] int getFifoNumReady() const { return analyzerFifo.getAvailableSamples(); }
    void readFromFifo(float* dest, int numSamples);
    void skipFifo(int numSamples);

    void calcEQResponseCurve(float* outMagnitudesL, float* outMagnitudesR, const std::complex<double>* zArray, int numPoints, double sampleRate);

    // パラメータ設定 (Thread-safe)
    void setEqBypassRequested (bool shouldBypass);
    void setConvolverBypassRequested (bool shouldBypass);
    // 以下 4 getter は acquire: 対応 setter の release publishAtomic/compareExchange と HB し、
    // Message Thread から bypass 状態の最新値を安全に観測する。
    [[nodiscard]] bool isEqBypassRequested() const noexcept { return consumeAtomic(eqBypassRequested, std::memory_order_acquire); }
    [[nodiscard]] bool isConvolverBypassRequested() const noexcept { return consumeAtomic(convBypassRequested, std::memory_order_acquire); }
    [[nodiscard]] bool isEQBypassed() const noexcept { return consumeAtomic(eqBypassActive, std::memory_order_acquire); }
    [[nodiscard]] bool isConvolverBypassed() const noexcept { return consumeAtomic(convBypassActive, std::memory_order_acquire); }

    void setConvolverPhaseMode(ConvolverProcessor::PhaseMode mode);
    [[nodiscard]] ConvolverProcessor::PhaseMode getConvolverPhaseMode() const;

    void requestEqPreset (int presetIndex);
    void requestEqPresetFromText(const juce::File& file);
    void requestConvolverPreset (const juce::File& irFile);
    // ★ WORK113 変更2 (DIAG): 診断 step の ID を付けて IR を読み込む。
    void requestConvolverPreset (const juce::File& irFile, std::uint64_t diagRequestId);

    void requestLoadState (const juce::ValueTree& state);
    [[nodiscard]] juce::ValueTree getCurrentState() const;
    void beginBulkParameterRestore() noexcept;
    void endBulkParameterRestore(bool requestRebuildNow = true) noexcept;

    void setProcessingOrder(ProcessingOrder order);
    // acquire: setProcessingOrder の release と HB し、最新の ProcessingOrder を観測。
    [[nodiscard]] ProcessingOrder getProcessingOrder() const { return consumeAtomic(currentProcessingOrder, std::memory_order_acquire); }

    // release: UI スレッドからの設定を Audio Thread が acquire で観測できるよう公開。
    // acquire: 対応 setter の release と HB し、最新値を取得。
    void setAnalyzerSource(AnalyzerSource source) { publishAtomic(currentAnalyzerSource, source, std::memory_order_release); }
    [[nodiscard]] AnalyzerSource getAnalyzerSource() const { return consumeAtomic(currentAnalyzerSource, std::memory_order_acquire); }
    void setAnalyzerEnabled(bool enabled) noexcept { publishAtomic(analyzerEnabled, enabled, std::memory_order_release); }
    [[nodiscard]] bool isAnalyzerEnabled() const noexcept { return consumeAtomic(analyzerEnabled, std::memory_order_acquire); }

    [[nodiscard]] inline const convo::RuntimeGraph* getRuntimeGraph() const noexcept
    {
        const auto readToken = worldAuthority_.acquireReadToken();
        const auto* world = worldAuthority_.consumeWorldHandle(readToken);
        return (world != nullptr) ? &world->graph : nullptr;
    }

    void setInputHeadroomDb(float db);
    [[nodiscard]] float getInputHeadroomDb() const;

    void setOutputMakeupDb(float db);
    [[nodiscard]] float getOutputMakeupDb() const;

    void setConvolverInputTrimDb(float db);
    [[nodiscard]] float getConvolverInputTrimDb() const;

    // ★ v14.0: Auto Gain Staging
    void setAutoGainStagingEnabled(bool enabled) noexcept
    {
        const bool current = convo::consumeAtomic(autoGainStagingEnabled, std::memory_order_acquire);
        if (current == enabled)
            return;
        convo::publishAtomic(autoGainStagingEnabled, enabled, std::memory_order_release);
        // ★ Bug#4: Auto Gain 有効時は EQ AGC を無効化（二重ゲイン補正防止）
        //   Engine → UI の直接依存を避けるため、パラメータ atomic を介して
        //   Listener 経由で UI が自動反映される設計とする。
        getEQProcessor().setAGCEnabled(!enabled);
        // ★ BUG-10: Auto OFF 時も rebuild が必要。ON/OFF 切り替えで ProcessingPart の
        //   手動値と AutoGainPlanner 計算値の選択が変わるため。
        submitRebuildIntent(convo::RebuildKind::Structural,
                            RebuildTelemetryReason::EnqueueSnapshotCommand,
                            RebuildTelemetryClass::Snapshot,
                            RebuildTelemetryPolicy::Replaceable);
    }
    [[nodiscard]] bool isAutoGainStagingEnabled() const noexcept
    {
        return convo::consumeAtomic(autoGainStagingEnabled, std::memory_order_acquire);
    }

    // Audio Thread command queue 経路を廃止し、
    // Message Thread 上の UI staging -> snapshot/rebuild 経路に統一する。
    void setConvolverMix(float value) noexcept
    {
        ASSERT_NON_RT_THREAD();
        uiConvolverProcessor.setMix(value);
        submitRebuildIntent(convo::RebuildKind::Structural,
                            RebuildTelemetryReason::EnqueueSnapshotCommand,
                            RebuildTelemetryClass::Snapshot,
                            RebuildTelemetryPolicy::Replaceable);
    }

    void setConvolverSmoothingTime(float timeSec) noexcept
    {
        ASSERT_NON_RT_THREAD();
        uiConvolverProcessor.setSmoothingTime(timeSec);
        submitRebuildIntent(convo::RebuildKind::Structural,
                            RebuildTelemetryReason::EnqueueSnapshotCommand,
                            RebuildTelemetryClass::Snapshot,
                            RebuildTelemetryPolicy::Replaceable);
    }

    void setConvolverTargetIRLength(float timeSec, bool manualOverride = false) noexcept;
    void setConvolverMixedTransitionStartHz(float hz) noexcept;
    void setConvolverMixedTransitionEndHz(float hz) noexcept;
    void setConvolverRebuildDebounceMs(int ms) noexcept;
    void setConvolverTailMode(ConvolverProcessor::TailMode mode) noexcept;
    void setConvolverTailStartSec(float sec) noexcept;
    void setConvolverTailStrength(float strength) noexcept;
    void setConvolverTailL1L2Multiplier(int multiplier) noexcept;

    // Convolver State Tree & Cache Settings
    [[nodiscard]] juce::ValueTree getConvolverStateTree() const;
    void setConvolverStateTree(const juce::ValueTree& state);
    [[nodiscard]] int getConvolverTargetUpgradeFFTSize() const;
    void setConvolverTargetUpgradeFFTSize(int fftSize);
    [[nodiscard]] bool isConvolverProgressiveUpgradeEnabled() const;
    void setConvolverEnableProgressiveUpgrade(bool enabled);
    [[nodiscard]] int getConvolverMaxCacheEntries() const;
    void setConvolverMaxCacheEntries(int maxEntries);
    void clearConvolverCache();

    void setDitherBitDepth(int bitDepth);
    [[nodiscard]] int getDitherBitDepth() const;

    void setNoiseShaperType(NoiseShaperType type);
    [[nodiscard]] NoiseShaperType getNoiseShaperType() const;
    void requestRebuild(convo::RebuildKind kind) noexcept;

    // ★ WORK113 変更2 (DIAG): 診断 rebuild の受理結果。
    enum class RebuildDispatchOutcome : std::uint8_t
    {
        Accepted = 0,
        SuppressedWrongThread,
        ShutdownInProgress,
        PressureRejected,
        AdmissionClosed,
        InvalidSrBs,
        DuplicateSuppressed,
        DiagSlotBusy,
        StaleAdmission,
        DiagWindow,
        NotQuiescent,
        NoCommitRecord,
        UpgradeIncomplete
    };

    // ★ WORK113 変更2 (DIAG): 静止確認のスナップショット（A/B 比較用）。
    struct DiagConditionsSnapshot
    {
        bool hasPendingTask = true;
        bool workerBusy = true;
        bool swapPending = true;
        std::uint64_t publicationResidency = 1;
        bool deferredAdmission = true;
        bool recoveryPending = true;
        std::uint64_t liveRecoveryObligations = 1;
        bool recoveryAdmissionPending = true;
        bool publishRetryReady = true;
        bool pendingDiagTask = true;
        std::uint64_t phaseTick = 0;
        std::uint64_t workerActivitySeq = 0;
    };

    void diagSnapshotConditions(DiagConditionsSnapshot& out) noexcept;
    [[nodiscard]] static bool diagConditionsMet(const DiagConditionsSnapshot& s) noexcept;
    [[nodiscard]] RebuildDispatchOutcome beginDiagWindow() noexcept;
    void endDiagWindow() noexcept;
    [[nodiscard]] RebuildDispatchOutcome requestRebuildForDiag(std::uint64_t diagRequestId) noexcept;
    [[nodiscard]] std::timed_mutex& diagPhaseMutex() noexcept { return diagPhaseMutex_; }
    void requestStructuredRebuildIntent(convo::RebuildKind kind) noexcept
    {
        submitRebuildIntent(kind,
                            RebuildTelemetryReason::RequestRebuildKindEntry,
                            RebuildTelemetryClass::Structural,
                            RebuildTelemetryPolicy::Replaceable);
    }
    void setFixedNoiseLogIntervalMs(int intervalMs) noexcept;
    [[nodiscard]] int getFixedNoiseLogIntervalMs() const noexcept;
    void setFixedNoiseWindowSamples(int windowSamples) noexcept;
    [[nodiscard]] int getFixedNoiseWindowSamples() const noexcept;

    void setIRFadeSamples(int samples) noexcept
    {
        const int clamped = juce::jlimit(0, 96000, samples);
        // release: m_irFadeSamples の更新を Audio Thread が acquire で観測できるよう公開。
        publishAtomic(m_irFadeSamples, clamped, std::memory_order_release);

        // acquire: prepareToPlay release と HB し、有効な currentSampleRate を取得。
        const double sr = consumeAtomic(currentSampleRate, std::memory_order_acquire);
        if (sr > 0.0)
        {
            const double fadeSec = (clamped > 0)
                ? (static_cast<double>(clamped) / sr)
                : 0.001;
            // release: m_irFadeTimeSec の更新を Audio Thread が acquire で観測できるよう公開。
            publishAtomic(m_irFadeTimeSec, fadeSec, std::memory_order_release);
        }
    }
    // release: 各 setXxx の release と HB する getter は Audio Thread が acquire で観測。
    void setEQFadeSamples(int samples) noexcept { publishAtomic(m_eqFadeSamples, samples, std::memory_order_release); }
    [[nodiscard]] int getIRFadeSamples() const noexcept { return consumeAtomic(m_irFadeSamples, std::memory_order_acquire); }
    [[nodiscard]] int getEQFadeSamples() const noexcept { return consumeAtomic(m_eqFadeSamples, std::memory_order_acquire); }
    [[nodiscard]] bool isFading() const noexcept { return m_coordinator.isFading(); }
    // release: IR 変更フラグを Audio Thread の acquire で観測できるよう公開。
    // ★ D125-A: caller-tag 診断（observation-only・macro-gated）。production 挙動は不変。
    void setIRChangeFlag(const char* callerTag = "unknown") noexcept
    {
        publishAtomic(m_pendingIRChange, true, std::memory_order_release);
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        juce::Logger::writeToLog(juce::String::formatted(
            "[D125_IRFLAG_SET] caller=%hs pendingIRGen=%llu thread=%p",
            callerTag ? callerTag : "unknown",
            (unsigned long long) pendingIRGeneration,
            juce::Thread::getCurrentThreadId()));
#endif
    }

    // acquire: Audio Thread の release (debugLastCreatedEqHash publish) と HB し、診断ハッシュを取得。
    [[nodiscard]] uint64_t getLastCreatedEqHashForDebug() const noexcept { return consumeAtomic(rtAuxMutable_.debugLastCreatedEqHash, std::memory_order_acquire); }

    // [WORK113-16 Phase 1] NonRT build path 専用: EQ cache の取得/生成（A1 契約）。
    //   RuntimeBuilder が EQ projection（eqParams 値 + eqCoeffHash）を構築するために
    //   使用する。RT からは呼ばない（getOrCreate は writeMutex を使用する）。
    [[nodiscard]] EQCoeffCache* getOrCreateEQCoeffCacheForBuild(const convo::EQParameters& params,
                                                               double sampleRate,
                                                               int maxBlockSize,
                                                               uint64_t generation)
    {
        ASSERT_NON_RT_THREAD();
        return eqCacheManager.getOrCreate(params, sampleRate, maxBlockSize, generation);
    }

    // [WORK113-16 Phase 1] E1 telemetry: EQ projection 構築失敗（NonRT build path 専用）。
    void noteEQProjectionMissingForBuild() noexcept
    {
        fetchAddAtomic(rtAuxMutable_.eqProjectionMissingCountNonRt,
                       static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    }

    // [WORK113-16 Phase 1] old-overload world build 用（Message Thread）: EQ shadow 値と
    //   cache key 入力（sr/block）を値で返す。Builder が uiEqEditor を直接読まないための境界。
    struct EQWorldProjectionForBuild
    {
        convo::EQParameters params {};
        double sampleRate = 48000.0;
        int maxBlockSize = 0;
    };
    [[nodiscard]] EQWorldProjectionForBuild getEQWorldProjectionForBuild() const
    {
        EQWorldProjectionForBuild p;
        if (const auto* eqState = uiEqEditor.getEQStateSnapshot())
            p.params = eqState->toEQParameters();
        p.sampleRate = consumeAtomic(currentSampleRate, std::memory_order_acquire);
        p.maxBlockSize = static_cast<int>(consumeAtomic(maxSamplesPerBlock, std::memory_order_acquire));
        return p;
    }

    void setSoftClipEnabled(bool enabled);
    [[nodiscard]] bool isSoftClipEnabled() const;

    void setSaturationAmount(float amount);
    [[nodiscard]] float getSaturationAmount() const;

    [[nodiscard]] bool isShutdownInProgress() const noexcept
    {
        // ★ A-2.1: OR 判定を永久維持（EngineLifecycleState + ShutdownPhase の二重保護）
        //   EngineLifecycleState と ShutdownPhase は異なるライフサイクル視点であり、
        //   移行期間に乖離が発生し得る。OR 判定により「どちらかが shutdown 状態なら
        //   shutdown とみなす」安全側の判定を恒久的に維持する。
        //   ShutdownRuntime のみへの完全委譲は行わない。
        const auto state = consumeAtomic(lifecycleState, std::memory_order_acquire);
        const bool lifecycleShutdown = (state == EngineLifecycleState::Releasing
                                     || state == EngineLifecycleState::Destroyed);
        return lifecycleShutdown || shutdownRuntime_.isShutdownInProgress();
    }

    // D101-31-B: NonRT admission-control accessor for orchestrators that hold AudioEngine&.
    // Used by RuntimePublicationOrchestrator for tryAdmit/release on the Publication path.
    [[nodiscard]] convo::isr::ShutdownRuntime& isrShutdownRuntime() noexcept
    { return shutdownRuntime_; }

    // [[deprecated("Use PublicationAdmission::evaluate() instead")]]
    // [[nodiscard]] bool acceptsRuntimePublication() const noexcept;
    [[nodiscard]] bool isFullyDrained() noexcept;
    [[nodiscard]] bool waitForDrain(int timeoutMs = 2000, int pollIntervalMs = 2) noexcept;

    // ★ A-2.5: シャットダウン完了条件の監査構造体を収集
    [[nodiscard]] convo::isr::RuntimeDrainAudit collectDrainAudit() noexcept;

    // ★ DRAIN_DIAG (2026-11-13): 診断専用 — pending reclaim の件数。
    //   isFullyDrained() の条件2（pendingReclaimHandles_.empty()）と同じ mutex で保護して読む。
    //   値の取得のみで状態は変えない（ロックなしの size() 読み取りは禁止）。
    [[nodiscard]] std::size_t pendingReclaimHandleCount() const noexcept
    {
        const std::lock_guard<std::mutex> lock (pendingReclaimHandlesMutex_);
        return pendingReclaimHandles_.size();
    }

    // ★ A-1.6: 3系統の隔離を1トランザクションとして実行
    bool quarantineSlot(uint32_t slot, uint64_t generation,
                        convo::isr::QuarantineReason reason) noexcept;

    // ★ Issue #321: pin 解放後の deferred quarantine cleanup を 3 系統一括で実行。
    [[nodiscard]] std::size_t retryDeferredQuarantineCleanupNonRt() noexcept;

    void drainDeferredRetireQueues(bool allowDuringShutdown) noexcept;

    // ★ 15-P-4-5-FIX: Drain RetireIntent (slot-state) system during shutdown.
    //   Drains OverflowRing → emitRetireIntent → MPSC queue → processIntent → reclaim().
    //   Called from both releaseResources() and ~AudioEngine() with correct ordering.
    void drainPendingRetireIntentsForShutdown() noexcept;

    void setOversamplingFactor(int factor);
    [[nodiscard]] int getOversamplingFactor() const;

    void setOversamplingType(OversamplingType type);
    [[nodiscard]] OversamplingType getOversamplingType() const;

    // ★ WORK105/F1: UI convolver を現 processing geometry に追従させる（NonRT専用）。
    //   LoaderThread／IRState の snapshot 元。hostSr/hostBs（ホスト域）を与えると
    //   OversamplingPolicy で解決した processing 形状で prepare し直す。
    //   解決不可時は host 形状のまま（従来動作）＋ loud log。
    void reprepareUiConvolverForProcessingGeometry(double hostSr, int hostBs) noexcept;

    // ────────────────────────────────────────────────────────────────
    // 出力周波数フィルター設定 (Thread-safe)
    //
    // convHCMode / convLCMode: ① コンボルバー最終段の場合に使用
    // eqLPFMode              : ② EQ最終段の場合に使用
    // ────────────────────────────────────────────────────────────────
    void setConvHCFilterMode(convo::HCMode mode) noexcept;
    [[nodiscard]] convo::HCMode getConvHCFilterMode() const noexcept;

    void setConvLCFilterMode(convo::LCMode mode) noexcept;
    [[nodiscard]] convo::LCMode getConvLCFilterMode() const noexcept;

    void setEqLPFFilterMode(convo::HCMode mode) noexcept;
    [[nodiscard]] convo::HCMode getEqLPFFilterMode() const noexcept;

    // --- Adaptiveノイズシェイパー学習サポート ---
    void startNoiseShaperLearning(convo::NoiseShaperLearningMode mode, bool resume = false);
    void stopNoiseShaperLearning();
    void setNoiseShaperLearningMode(convo::NoiseShaperLearningMode mode);

    // [work37 Phase 9.16] 正常 publish 完了時に呼び出し — RollbackToLastHealthyWorld 用
    //   実装は .cpp に移動（NoiseShaperLearner 完全型が必要）
    // ★ C09S-7 段階10 (設計 §3.5): 引数を worldId から publicationSequence に変えた。
    //   commit が成立した publish の sequence を 1 個だけ slot へ渡す。
    //   入口では isRunning() も sessionId も見ない（判定は worker の責務）。
    //   停止判定と slot 更新の線形化点は slot().request() の内側 1 か所である（§4.3）。
    //   ★ 呼び出し元は RuntimePublicationOrchestrator::onPublishCommitted の 1 か所だけ。
    [[nodiscard]] bool notifyHealthyPublication(convo::isr::PublicationSequenceId publishedSequence) noexcept;

    // ★ C09S-7 段階10: commit が成立した事実を記録する（onPublishCommitted だけが呼ぶ）。
    void noteCommitObserved(convo::isr::PublicationSequenceId publishedSequence) noexcept
    {
        convo::publishAtomic(lastCommitObservedSequence_, publishedSequence,
                             std::memory_order_release);
    }

    // ★ C09S-7 段階10 (設計 §2.5.6): shutdown の状態機械。
    //   NotStarted      : worker が一度も起動していない（起動失敗も含む）
    //   Running         : worker が動いている
    //   Stopping        : 停止処理を実行中（1 スレッドだけが入る）
    //   Stopped         : 停止完了・detach 済み。以後 request は false
    //   DetachedRunning : timeout で終了しなかった。detach 済み。worker は supervisor が保持
    enum class SnapshotPipelineState : std::uint8_t
    {
        NotStarted = 0,
        Running,
        Stopping,
        Stopped,
        DetachedRunning
    };

    // ★ C09S-7 段階10 (設計 §3.7): worker と pipeline の起動・停止。
    //   initialize() の末尾（startCoordinatorLoop の後）で起動する。
    //   releaseResources の stopLearning() より前と、~AudioEngine の
    //   requestShutdown() 直後で停止する（2 回目以降は冪等）。
    void startHealthySnapshotPipeline() noexcept;
    [[nodiscard]] SnapshotPipelineState shutdownHealthySnapshotPipeline() noexcept;

    // ★ C09S-7 段階10 (設計 §3.9.3 契約 1): 停止の世代。
    [[nodiscard]] std::uint64_t healthySnapshotEpoch() const noexcept
    {
        return convo::consumeAtomic(healthySnapshotEpoch_, std::memory_order_acquire);
    }

    // ★ 段階10 r2（是正 #1）: 現在の worker ID（0 は無効）。
    //   atomic の読みは convo::consumeAtomic に一本化する（audioengine-lint）。
    [[nodiscard]] std::uint64_t healthySnapshotWorkerIdValue() const noexcept
    {
        return convo::consumeAtomic(healthySnapshotWorkerId_, std::memory_order_acquire);
    }

    // ★ C09S-7 段階10 (設計 §3.9.3 契約 2): worker から呼ばれる。
    //   ★ 段階10 r2（是正 #2）: learnerSnapshotMutex_ を保持する区間を
    //     「公開条件の再確認とメモリコピー」だけに縮めた。Snapshot の取得
    //     （sessionMutex / optimizerMutex / XML I/O を含み得る）は mutex の外で行う。
    //     詳細は実装（AudioEngine.CtorDtor.cpp）のコメントを参照。
    [[nodiscard]] bool publishHealthySnapshot(convo::isr::WorkerId writerId,
                                              std::uint64_t epochAtTake,
                                              convo::isr::PublicationSequenceId publishedSequence) noexcept;

    // ★ C09S-7 段階10 (設計 §3.9.3 契約 3): shutdown が 1 回だけ書く invalid。
    //   writer の照合は通さない（shutdown 自身が書く）。epoch は既に進んでいる。
    void publishInvalidSnapshotOnShutdown() noexcept;

    // ★ 設計 §2.5.6 T2: worker 1 本の終了待ちの上限。全体の上限ではない
    //   （T3 の detach に上限を置かないため、shutdown 全体にも上限を置かない）。
    static constexpr int kSnapshotStopWaitMs = 2000;

    // ★ C09S-7 (2026-12-06): snapshot を Learner へ適用する（設計 §7.3）。
    //   Timer の Restore から呼ぶ。learnerSnapshotMutex_ を解放してから
    //   tryApplyRollbackSnapshot() を呼ぶ（双方向の入れ子を作らない）。
    void applyLearnerRollbackFromSnapshot() noexcept;

    [[nodiscard]] uint64_t getLastHealthyWorldId() const noexcept {
        return convo::consumeAtomic(lastHealthyWorldId_, std::memory_order_acquire);
    }
    // acquire: setNoiseShaperLearningMode の release と HB し、最新の LearningMode を取得。
    [[nodiscard]] convo::NoiseShaperLearningMode getNoiseShaperLearningMode() const { return consumeAtomic(pendingLearningMode, std::memory_order_acquire); }
    [[nodiscard]] bool isNoiseShaperLearning() const;
    [[nodiscard]] const convo::NoiseShaperLearnerProgress& getNoiseShaperLearningProgress() const;
    [[nodiscard]] int copyNoiseShaperLearningHistory(double* outScores, int maxPoints) const noexcept;
    // 学習ワーカーが記録したエラーメッセージを返す（UI 表示用）。エラーなしは nullptr。
    [[nodiscard]] const char* getNoiseShaperLearningError() const noexcept;
    [[nodiscard]] static int getAdaptiveSampleRateBankCount() noexcept;

    struct RuntimeLifecycleDiagnostics
    {
        std::uint64_t publishCount = 0;
        std::uint64_t retireCount = 0;
        std::uint64_t reclaimCount = 0;
        std::uint64_t lastCommittedGeneration = 0;
        std::uint64_t lastCommittedPublicationSequence = 0;
        std::uint64_t lastDroppedGeneration = 0;
    };

    struct RuntimeBackpressureTelemetry
    {
        std::uint64_t retireQueueDepth = 0;
        std::uint64_t fallbackQueueDepth = 0;
        std::uint64_t quarantineResident = 0;
        std::uint64_t quarantineFallbackDropCount = 0;  // ★ work88: Quarantine intent 全層溢れ drop 数（Critical 昇格の根拠）
        std::uint64_t recoveryIntentDropCount = 0;  // ★ work88 (六次レビュー): Recovery Intent push 失敗 drop 数（Critical 昇格の根拠）
        std::uint64_t quarantineAbsorptionCount = 0;  // ★ dash2 §1.9 (Phase E): initial quarantine silent absorb 数（無駄な wake 抑制の観測）
        std::uint64_t publicationBacklog = 0; // Phase1-B: kept for ABI compat (always 0)
        std::uint64_t rebuildBacklog = 0;
        std::uint64_t saturationEnterCount = 0;
        std::uint64_t saturationExitCount = 0;
        std::uint64_t publicationRejectCount = 0;
        std::uint64_t rebuildCollapseCount = 0;
        int retirePressureLevel = 0;
        std::uint64_t retireEscalationCount = 0;
        std::uint64_t retireProtectiveModeEnterCount = 0;
        std::uint64_t maxRetireDeferralEpochs = 0;
        double maxRetireWallClockMs = 0.0;
        double reclaimLatency = 0.0;
        // ★ Step 5-I: Terminal telemetry (for K_terminal sizing — Phase 9-B Step 5)
        std::uint64_t terminalStoreCount = 0;    // cumulative entries stored in Terminal
        std::uint64_t terminalDrainAllCount = 0; // cumulative drainAll() invocations
        std::uint64_t terminalDrainEntryCount = 0; // cumulative entries drained by drainAll()
        uint32_t terminalPeakResident = 0;       // peak Terminal resident count
        std::size_t terminalResident = 0;        // current Terminal resident count (snapshot)
        // ★ Step 5-III-A: Observation snapshot fields (for T1-T6 correlated capture)
        //   These extend RuntimeBackpressureTelemetry as a single-snapshot observation contract.
        //   NOT modifying HealthMonitor's TrendSnapshot (per instructions).
        uint32_t activeReaderCount = 0;          // ISRRetireRouter::activeReaderCount()
        std::uint64_t minReaderEpoch = 0;        // ISRRetireRouter::minReaderEpoch()
        uint32_t pendingRetireCount = 0;         // ISRRetireRouter::pendingRetireCount() (D queue)
        std::uint64_t emergencyQuarantineResident = 0;  // ISRRetireRouter::emergencyQuarantineResidentCount() (E only)
    };

    // ★ 計測ログ追加: RT-safe XRUN イベント（trivially copyable → LockFreeRingBuffer 対応）
    struct XRunEvent
    {
        uint64_t timestampTicks = 0;            // HighResolutionTicks（Audio Threadで取得）
        double callbackMs = 0.0;                // 今回のcallback処理時間
        double intervalMs = 0.0;                // 前回callbackからの経過時間
        double expectedMs = 0.0;                // 期待されるブロック時間
        int generation = 0;                     // XRUN検出時点の publish 世代
        uint64_t retireQueueDepth = 0;          // XRUN発生時点のRetire滞留数（atomic load）
        uint64_t sequenceNumber = 0;            // XRUN連番（単調増加カウンタ、ログ突き合わせ用）
        int64_t driftUs = 0;                    // callback受信ジッター(us, A計測)
    };
    static_assert(std::is_trivially_copyable_v<XRunEvent>,
        "XRunEvent must be trivially copyable for LockFreeRingBuffer");

    enum class ResidencyAuthority : uint8_t
    {
        PublicationCoordinator = 0,
        DeferredDeleteFallback,
        EpochRetire,
        ShutdownDrain
    };

    [[nodiscard]] RuntimeLifecycleDiagnostics getRuntimeLifecycleDiagnostics() const noexcept
    {
        return {
            consumeAtomic(rtAuxMutable_.runtimePublishCount),
            consumeAtomic(rtAuxMutable_.runtimeRetireCount),
            consumeAtomic(rtAuxMutable_.runtimeReclaimCount),
            consumeAtomic(lastCommittedRuntimeGeneration_),
            consumeAtomic(lastCommittedPublicationSequence_),
            consumeAtomic(lastDroppedGeneration_)
        };
    }

    [[nodiscard]] convo::isr::PublicationSequenceId getLastCommittedPublicationSequence() const noexcept
    {
        return consumeAtomic(lastCommittedPublicationSequence_, std::memory_order_acquire);
    }
    // ★ Phase-1: Single Thread Owner 契約の実行時検証アクセサ (design-D4 D-13.6 (1)・ADR-C4:100-105)。
    //   Deferred Publish の peek/consume/discard は RebuildThread 専用。Coordinator/
    //   Timer/Recovery-worker が呼ぶと hasDeferred_(atomic)→deferredSlot_(non-atomic)
    //   の handshake が崩壊する。rebuildThread_（設計書仮名）は実際はこの std::thread メンバ
    //   の id に由来する。jassert(std::this_thread::get_id() == engine_.rebuildThreadId())。
    [[nodiscard]] std::thread::id rebuildThreadId() const noexcept { return rebuildThread.get_id(); }
    // ★ R8 (P1): Release-active RebuildThread ownership test.
    //   The jassert above is compiled out under NDEBUG, which left the "plain
    //   deferredSlot_ is only touched by the RebuildThread" contract documentation-only in
    //   Release. This predicate is the mechanical form: it compares the caller's
    //   acquireUniqueThreadId() (monotonic, never reused) with the token the worker
    //   publishes on entry and clears on exit. Unlike std::thread::get_id(), reading it does
    //   not race with join().
    [[nodiscard]] bool isRebuildThread() const noexcept
    {
        const auto owner = convo::consumeAtomic(rebuildThreadToken_, std::memory_order_acquire);
        return owner != 0 && owner == convo::acquireUniqueThreadId();
    }

    // ★ Phase-1: current build generation (isRebuildObsolete の引数用)。Atomic int そのまま読み取り。
    [[nodiscard]] int currentBuildGeneration() const noexcept { return consumeAtomic(rebuildRequestGeneration, std::memory_order_acquire); }

    // ★ dash2 §1.9 (Phase E): initial quarantine の silent absorb 回数（診断テレメトリ）。
    [[nodiscard]] std::uint64_t quarantineAbsorptionCount() const noexcept {
        return consumeAtomic(quarantineAbsorptionCount_, std::memory_order_acquire);
    }

    [[nodiscard]] RuntimeBackpressureTelemetry getRuntimeBackpressureTelemetry() const noexcept
    {
        // ★ BUG-015/027 (work88): quarantineResident に RetireQuarantineStore 滞留を統合。
        //   退避ストアの high watermark 監視（backpressure テレメトリ）を維持する。
        const auto retireQuarantineResident = (m_retireRouter != nullptr)
            ? static_cast<std::uint64_t>(m_retireRouter->quarantineResidentCount()) : 0u;
        // ★ Step 5-I: Terminal telemetry snapshot
        const auto terminalResident = (m_retireRouter != nullptr)
            ? m_retireRouter->terminalReclaimResidentCount() : static_cast<std::size_t>(0);
        // ★ Step 5-III-A: Q/E/D observation snapshot (single-call consistency)
        // ★ WORK113 R1: ここは slot 占有の観測なので depth のみを使う
        //   （activity は exit 中の reader を含み、実人数と一致しない）。
        const auto readerCount = (m_retireRouter != nullptr)
            ? m_retireRouter->activeDepthReaderCount() : 0u;
        const auto minReader = (m_retireRouter != nullptr)
            ? m_retireRouter->minReaderEpoch() : std::uint64_t{0};
        const auto pendingRetire = (m_retireRouter != nullptr)
            ? m_retireRouter->pendingRetireCount() : 0u;
        const auto emergencyResident = (m_retireRouter != nullptr)
            ? static_cast<std::uint64_t>(m_retireRouter->emergencyQuarantineResidentCount()) : 0u;
        return {
            consumeAtomic(retireQueueDepth_, std::memory_order_acquire),
            consumeAtomic(fallbackQueueDepth_, std::memory_order_acquire),
            (consumeAtomic(quarantineResident_, std::memory_order_acquire) + retireQuarantineResident),
            runtimePublicationBridge_.quarantineFallbackDropCount(),
            runtimePublicationBridge_.recoveryIntentDropCount(),
            consumeAtomic(quarantineAbsorptionCount_, std::memory_order_acquire),
            static_cast<std::uint64_t>(0), // publicationBacklog_ removed in Phase1-B
            consumeAtomic(rebuildBacklog_, std::memory_order_acquire),
            consumeAtomic(saturationEnterCount_, std::memory_order_acquire),
            consumeAtomic(saturationExitCount_, std::memory_order_acquire),
            consumeAtomic(publicationRejectCount_, std::memory_order_acquire),
            consumeAtomic(rebuildCollapseCount_, std::memory_order_acquire),
            consumeAtomic(retirePressureLevel_, std::memory_order_acquire),
            consumeAtomic(retireEscalationCount_, std::memory_order_acquire),
            consumeAtomic(retireProtectiveModeEnterCount_, std::memory_order_acquire),
            consumeAtomic(maxRetireDeferralEpochs_, std::memory_order_acquire),
            consumeAtomic(maxRetireWallClockMs_, std::memory_order_acquire),
            consumeAtomic(reclaimLatency_, std::memory_order_acquire),
            // ★ Step 5-I: Terminal telemetry fields
            (m_retireRouter != nullptr) ? m_retireRouter->terminalStoreCount() : 0,
            (m_retireRouter != nullptr) ? m_retireRouter->terminalDrainAllCount() : 0,
            (m_retireRouter != nullptr) ? m_retireRouter->terminalDrainEntryCount() : 0,
            (m_retireRouter != nullptr) ? m_retireRouter->terminalPeakResident() : 0,
            terminalResident,
            // ★ Step 5-III-A: Q/E/D observation snapshot fields
            readerCount,
            minReader,
            pendingRetire,
            emergencyResident
        };
    }

    struct CliProcessingTelemetrySnapshot
    {
        bool enabled = false;
        std::uint64_t callbackCount = 0;
        double lastProcessTimeUs = 0.0;
        double avgProcessTimeUs = 0.0;
        double maxProcessTimeUs = 0.0;
        int lastBlockSamples = 0;
        double sampleRateHz = 0.0;
    };

    // ★ PublishTimingEntry: Publish完了時刻をDSP側へ伝える固定長Historyの1エントリ
    struct PublishTimingEntry
    {
        uint64_t sequence = 0;
        uint64_t publishStartUs = 0;
        uint64_t publishEndUs = 0;
        uint64_t gen = 0;
        uint64_t worldId = 0;
        uint64_t publishCallbackIndex = 0;  // publish完了時のcallbackIndex
    };

    struct RTLocalState
    {
        std::atomic<uint64_t> audioCallbackEpochCounter { 0 };
        std::atomic<uint64_t> audioSampleCursorCounter { 0 };
        std::atomic<uint32_t> audioCallbackActiveCount { 0 };
        std::atomic<uint64_t> audioThreadRetireEnqueueDropped { 0 };
        // ★ 計測ログ追加: XRUN/ACTIVATE 追跡用（RT-safe, atomic）
        std::atomic<uint64_t> lastCallbackEndTicks { 0 };       // 前回コールバック終了の HighResolutionTicks
        std::atomic<uint64_t> xrunSequenceCounter { 0 };        // XRUN連番カウンタ
        std::atomic<uint64_t> lastActivatedGeneration { 0 };    // ACTIVATE 追跡用（直前の generation）

        // ★ PublishTimingHistory: Fixed-size history (writer=NonRT, reader=RT, lookup-only)
        //    NOT a ring buffer — no pop/consume, reader searches by sequence match.
        std::atomic<uint64_t> publishTimingWriteCount { 0 };
        static constexpr size_t kPublishTimingSlots = 16;
        PublishTimingEntry publishTimingHistory[kPublishTimingSlots];

        // ★ v3rd-observation 診断計測: callback受信時刻 / drift / CPU migration / pub seq / CB履歴
        std::atomic<uint64_t> lastCallbackEntryUs { 0 };        // A: callback受信時刻(us)
        std::atomic<int64_t>  lastCallbackDriftUs { 0 };        // A: callbackジッター(us)
        std::atomic<uint32_t> lastCallbackProcessor { UINT32_MAX }; // G: 直前CPU番号
        std::atomic<uint64_t> cpuMigrationCount { 0 };          // G: CPU migration累計
        std::atomic<uint64_t> lastCallbackPublicationSeq { 0 }; // H: 直前publicationSequence

        // B: callback処理時間履歴（固定長ring buffer, commit seq方式）
        static constexpr size_t kCallbackTimingSlots = 32;
        struct CallbackTimingEntry {
            uint64_t callbackIndex = 0;
            uint64_t processTimeUs = 0;
            int64_t driftUs = 0;
            uint32_t cpu = UINT32_MAX;
            uint16_t budgetPermille = 0;
            uint32_t expectedIntervalUs = 0;
            std::atomic<uint64_t> sequence{0};  // commit seq
        };
        // ★ [work66-新規A] CallbackTimingEntry は 1 cache line に収まること
#if defined(__cpp_lib_hardware_interference_size)
        static_assert(sizeof(CallbackTimingEntry) <= std::hardware_destructive_interference_size,
            "CallbackTimingEntry must fit in one cache line");
#else
        static_assert(sizeof(CallbackTimingEntry) <= 64,
            "CallbackTimingEntry must fit in one cache line (64 bytes)");
#endif
        CallbackTimingEntry callbackTimingHistory[kCallbackTimingSlots];
        std::atomic<uint64_t> callbackTimingWriteCount{0};

        // ★ work60 診断拡張: prepareToPlay 時に事前計算した期待callback間隔(us)
        //   非atomic（prepareToPlay/device restart時のみ更新、callback内は読取専用）
        uint64_t expectedCallbackIntervalUs { 0 };

        // ★ work61: ThreadID キャッシュ（開始時1回取得、以降はAPI呼び出しせず流用）
        uint32_t cachedThreadId { 0 };
    };

    // ★ work60: 共通callbackSeq取得ヘルパー（BlockDouble/BlockFloat用）
    //   AudioBlock.cpp では既存の thisCallbackIndex を流用する（二度読みしない）。
    static inline uint64_t currentCallbackSeq(const RTLocalState& rls) noexcept
    {
        return convo::consumeAtomic(rls.audioCallbackEpochCounter, std::memory_order_relaxed);
    }

    struct RTAuxMutable
#pragma warning(push)
#pragma warning(disable : 4324) // C4324: alignasメンバによるパディングは意図的
    {
        uint64_t debugLastReportedCreatedEqHash { std::numeric_limits<uint64_t>::max() };
        int debugLastReportedDspReady { -1 };
        int debugLastReportedTransitionActive { -1 };
        int debugLastReportedTransitionPolicy { -1 };
        uint64_t debugLastReportedTransitionCurrentPtr { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedTransitionNextPtr { std::numeric_limits<uint64_t>::max() };
        double debugLastReportedTransitionFadeSec { -1.0 };
        int debugLastReportedTransitionLatencyDeltaSamples { std::numeric_limits<int>::max() };
        uint64_t debugLastReportedRuntimeSnapshotRevision { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRuntimePublishCurrentUuid { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRuntimePublishFadingUuid { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRuntimePublishTransitionCurrentUuid { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRuntimePublishTransitionNextUuid { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRuntimePublishCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRuntimeRetireCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRuntimeReclaimCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRebuildRequestCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRebuildQueuedCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRebuildBlockedPendingDuplicateCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRebuildBlockedRecentDuplicateCount { std::numeric_limits<uint64_t>::max() };
        uint64_t lastCbHistDumpedWriteCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRebuildRuntimeQueueFullCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRebuildDrainedCommandCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRebuildMatchedRuntimeCommandCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRebuildTaskSnapshotFallbackCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedConvolverRebuildRequestCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedConvolverRebuildDeferredAfterLoadCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedConvolverRebuildScheduledCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedConvolverRebuildTriggeredCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedEqCacheSnapshotCreateMissCount { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedEqCacheRuntimeLookupMissCount { std::numeric_limits<uint64_t>::max() };
        int debugLastReportedShutdownPhase { -1 };
        bool debugEqCacheLookupMissLatched { false };
        uint64_t debugEqCacheLookupMissLatchedHash { 0 };
        uint32 fixedNoiseLastLogMs { 0 };
        int64_t lastQueuedTaskTicks { 0 };
        std::atomic<std::uint64_t> rebuildTelemetryNextIntentId { 1 };
        std::atomic<std::int64_t> lastEvidenceEmitHighResTicks { 0 };
        std::atomic<std::uint64_t> runtimePublishCount { 0 };
        std::atomic<std::uint64_t> runtimeRetireCount { 0 };
        std::atomic<std::uint64_t> runtimeReclaimCount { 0 };
        std::atomic<uint64_t> lastRejectedGenerationNonRt { 0 };
        std::atomic<std::uint64_t> debugRebuildDispatchRequestCount { 0 };
        std::atomic<std::uint64_t> debugRebuildDispatchQueuedCount { 0 };
        std::atomic<std::uint64_t> debugRebuildDispatchBlockedPendingDuplicateCount { 0 };
        std::atomic<std::uint64_t> debugRebuildDispatchBlockedRecentDuplicateCount { 0 };
        std::atomic<std::uint64_t> debugRebuildDispatchRuntimeQueueFullCount { 0 };
        std::atomic<std::uint64_t> debugRebuildDispatchDrainedCommandCount { 0 };
        std::atomic<std::uint64_t> debugRebuildDispatchMatchedRuntimeCommandCount { 0 };
        std::atomic<std::uint64_t> debugRebuildDispatchTaskSnapshotFallbackCount { 0 };
        std::atomic<std::uint64_t> eqCacheSnapshotCreateMissCountNonRt { 0 };
        std::atomic<std::uint64_t> eqCacheRuntimeLookupMissCountNonRt { 0 };
        std::atomic<std::uint64_t> eqProjectionMissingCountNonRt { 0 }; // [WORK113-16 Phase 1] E1: EQ projection 構築失敗（getOrCreate 失敗）
        std::atomic<uint64_t> debugLastCreatedEqHash { 0 };
        std::atomic<uint64_t> lastEnqueuedSnapshotDebounceKey { 0 };
        std::atomic<bool> hasLastEnqueuedSnapshotDebounceKey { false };
        std::atomic<bool> cliProcessingTelemetryEnabled { false };
        // ★ C09S-7 段階5: 観測ログの有効・無効（既定 OFF）。
        //   ワーカーローカルの logEnabled へコピーしてから使う（RT からは読まない）。
        std::atomic<bool> c09s7DiagnosticLogEnabled { false };
        std::atomic<std::uint64_t> cliTelemetryCallbackCount { 0 };
        std::atomic<double> cliTelemetryAccumulatedUs { 0.0 };
        std::atomic<double> cliTelemetryMaxUs { 0.0 };
        std::atomic<double> cliTelemetryLastUs { 0.0 };
        std::atomic<int> cliTelemetryLastBlockSamples { 0 };
        // Adaptive coeff authority divergence tracking (worldGen vs bankGen)
        int debugLastReportedWorldGen { -1 };
        int debugLastReportedBankGen { -1 };
        int debugLastReportedCoeffBankIdx { -1 };
        // Adaptive bank switch count tracker (read from the runtime DSP atomic on Message Thread)
        uint64_t debugLastReportedBankSwitchCount { std::numeric_limits<uint64_t>::max() };

        // ★ 計測ログ追加: Retire/Backpressure tracking
        uint64_t debugLastReportedRetireQueueDepth { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedFallbackQueueDepth { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedQuarantineResident { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedMaxPendingRetireObserved { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedRebuildBacklog { std::numeric_limits<uint64_t>::max() };
        int debugLastReportedRetirePressureLevel { -1 };

        // ★ 計測ログ追加: Memory tracking
        uint64_t debugLastReportedPrivateUsageMB { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedWorkingSetMB { std::numeric_limits<uint64_t>::max() };
        uint64_t debugLastReportedPageFaultCount { std::numeric_limits<uint64_t>::max() };

        // ★ 計測ログ追加: World count tracking
        int debugLastReportedWorldActiveCount { -1 };
        int debugLastReportedWorldFadingCount { -1 };

        // ★ 計測ログ追加: XRUN drop カウンタ
        // Audio Thread から atomic increment される。Timer Thread が消費時に読み取り・リセット。
        std::atomic<uint64_t> xRunDropCount { 0 };

        // ★ work60: DiagEvent 運用統計カウンタ
        //   per-tick: exchangeAtomic でリセット
        DiagPerTickCounter diagTickPushed;   // push成功数
        DiagPerTickCounter diagTickPopped;   // pop成功数
        DiagPerTickCounter diagTickDropped;  // drop数
        //   モノトニック（一度もリセットしない）
        alignas(64) std::atomic<uint64_t> diagTotalPushed { 0 };
        alignas(64) std::atomic<uint64_t> diagTotalPopped { 0 };

        // ★ work61: CallbackArrival 専用統計
        //   周期カウンタは Timer 側で collect & exchange
        alignas(64) std::atomic<uint64_t> cbArrivalWritten { 0 };
        alignas(64) std::atomic<uint64_t> cbArrivalDropped { 0 };
        alignas(64) std::atomic<uint64_t> cbArrivalConsecutiveDrops { 0 };
    };
#pragma warning(pop) // C4324 suppression end

    void setCliProcessingTelemetryEnabled(bool enabled) noexcept
    {
        publishAtomic(rtAuxMutable_.cliProcessingTelemetryEnabled, enabled, std::memory_order_release);
        if (!enabled)
        {
            exchangeAtomic(rtAuxMutable_.cliTelemetryCallbackCount, static_cast<std::uint64_t>(0), std::memory_order_acq_rel);
            exchangeAtomic(rtAuxMutable_.cliTelemetryAccumulatedUs, 0.0, std::memory_order_acq_rel);
            exchangeAtomic(rtAuxMutable_.cliTelemetryMaxUs, 0.0, std::memory_order_acq_rel);
            exchangeAtomic(rtAuxMutable_.cliTelemetryLastUs, 0.0, std::memory_order_acq_rel);
            exchangeAtomic(rtAuxMutable_.cliTelemetryLastBlockSamples, 0, std::memory_order_acq_rel);
        }
    }

    [[nodiscard]] bool isCliProcessingTelemetryEnabled() const noexcept
    {
        return consumeAtomic(rtAuxMutable_.cliProcessingTelemetryEnabled, std::memory_order_acquire);
    }

    // ★ C09S-7 段階5 (2026-12-06): 観測ログの有効・無効。
    //   `--cli-log-file` が指定されたときだけ true になる（MainWindow が設定）。
    //   通常 GUI は false のまま。学習ワーカーだけが読む（RT スレッドは読まない）。
    void setC09S7DiagnosticLogEnabled(bool enabled) noexcept
    {
        publishAtomic(rtAuxMutable_.c09s7DiagnosticLogEnabled, enabled, std::memory_order_release);
    }

    [[nodiscard]] bool isC09S7DiagnosticLogEnabled() const noexcept
    {
        return consumeAtomic(rtAuxMutable_.c09s7DiagnosticLogEnabled, std::memory_order_acquire);
    }

    [[nodiscard]] CliProcessingTelemetrySnapshot consumeCliProcessingTelemetrySnapshot() noexcept
    {
        CliProcessingTelemetrySnapshot snapshot {};
        snapshot.enabled = isCliProcessingTelemetryEnabled();
        snapshot.callbackCount = exchangeAtomic(rtAuxMutable_.cliTelemetryCallbackCount, static_cast<std::uint64_t>(0), std::memory_order_acq_rel);
        const double accumulatedUs = exchangeAtomic(rtAuxMutable_.cliTelemetryAccumulatedUs, 0.0, std::memory_order_acq_rel);
        snapshot.maxProcessTimeUs = exchangeAtomic(rtAuxMutable_.cliTelemetryMaxUs, 0.0, std::memory_order_acq_rel);
        snapshot.lastProcessTimeUs = consumeAtomic(rtAuxMutable_.cliTelemetryLastUs, std::memory_order_acquire);
        snapshot.lastBlockSamples = consumeAtomic(rtAuxMutable_.cliTelemetryLastBlockSamples, std::memory_order_acquire);
        snapshot.sampleRateHz = consumeAtomic(currentSampleRate, std::memory_order_acquire);
        if (snapshot.callbackCount > 0)
            snapshot.avgProcessTimeUs = accumulatedUs / static_cast<double>(snapshot.callbackCount);
        return snapshot;
    }

    // ★ Live evidence: 実行中 Runtime の単調カウンタ（加算は RT のみ。ここでは読むだけ）。
    //   消費しない（リセットしない）ため、shutdown 時点でも実行全体の値が読める。
    [[nodiscard]] std::uint64_t audioCallbackCount() const noexcept
    {
        return consumeAtomic(rtLocalState_.audioCallbackEpochCounter, std::memory_order_acquire);
    }

    struct RebuildDispatchDiagnostics
    {
        std::uint64_t requestCount = 0;
        std::uint64_t queuedCount = 0;
        std::uint64_t blockedPendingDuplicateCount = 0;
        std::uint64_t blockedRecentDuplicateCount = 0;
        std::uint64_t runtimeQueueFullCount = 0;
        std::uint64_t drainedCommandCount = 0;
        std::uint64_t matchedRuntimeCommandCount = 0;
        std::uint64_t taskSnapshotFallbackCount = 0;
    };
    struct EqCacheMissDiagnostics
    {
        std::uint64_t snapshotCreateMissCount = 0;
        std::uint64_t runtimeLookupMissCount = 0;
    };

    [[nodiscard]] RebuildDispatchDiagnostics getRebuildDispatchDiagnostics() const noexcept
    {
        return {
            consumeAtomic(rtAuxMutable_.debugRebuildDispatchRequestCount),
            consumeAtomic(rtAuxMutable_.debugRebuildDispatchQueuedCount),
            consumeAtomic(rtAuxMutable_.debugRebuildDispatchBlockedPendingDuplicateCount),
            consumeAtomic(rtAuxMutable_.debugRebuildDispatchBlockedRecentDuplicateCount),
            consumeAtomic(rtAuxMutable_.debugRebuildDispatchRuntimeQueueFullCount),
            consumeAtomic(rtAuxMutable_.debugRebuildDispatchDrainedCommandCount),
            consumeAtomic(rtAuxMutable_.debugRebuildDispatchMatchedRuntimeCommandCount),
            consumeAtomic(rtAuxMutable_.debugRebuildDispatchTaskSnapshotFallbackCount)
        };
    }
    // ★ P3-5-R16: worker ownership-take counter の read-only reader。
    //   queue成功数 (queuedCount) とは別イベント。scalar 1個のみ・所有権非露出、
    [[nodiscard]] std::uint64_t getRebuildTakeCount() const noexcept
    {
        return convo::consumeAtomic(rebuildTakeCount_, std::memory_order_acquire);
    }
    // ★ P3-5-R19: B2 build-result counter の read-only reader。
    //   usable runtime 到達のみ計数。validation／commit／publish では加算しない。
    [[nodiscard]] std::uint64_t getRebuildBuildResultCount() const noexcept
    {
        return convo::consumeAtomic(rebuildBuildResultCount_, std::memory_order_acquire);
    }
    // ★ P3-5-R22: commit-enqueue counter の read-only reader。
    //   main-site 到達のみ計数。recovery enqueue は含めない。
    [[nodiscard]] std::uint64_t getRebuildCommitEnqueueCount() const noexcept
    {
        return convo::consumeAtomic(rebuildCommitEnqueueCount_, std::memory_order_acquire);
    }
    // ★ P3-5-R27: Coordinator Main-origin take counter の read-only reader（R26-A path A）。
    //   Coordinator pop で origin==Main（recoveryObligationId==0）の場合のみ計数。Recovery take は含めない。
    //   注意： Main bucket＝obligationId==0 全体であり、idle／bootstrap 等の non-recovery publish も
    //   計数する（R23 §10 の既知混在）。cmt（main-site rebuild のみ）との対応は R28 で相関させる。
    //   本体は RuntimeIntentCoordinator が所有（residency と対称）。scalar 1個のみ・所有権非露出。
    [[nodiscard]] std::uint64_t getCoordinatorTakeCount() const noexcept
    {
        return runtimePublicationBridge_.getCoordinatorTakeCount();
    }
    [[nodiscard]] EqCacheMissDiagnostics getEqCacheMissDiagnostics() const noexcept
    {
        return {
            consumeAtomic(rtAuxMutable_.eqCacheSnapshotCreateMissCountNonRt, std::memory_order_acquire),
            consumeAtomic(rtAuxMutable_.eqCacheRuntimeLookupMissCountNonRt, std::memory_order_acquire)
        };
    }

    EqCacheMissDiagnostics consumeEqCacheMissDiagnostics() noexcept
    {
        EqCacheMissDiagnostics snapshot {};
        snapshot.snapshotCreateMissCount = exchangeAtomic(rtAuxMutable_.eqCacheSnapshotCreateMissCountNonRt,
                                                          static_cast<std::uint64_t>(0),
                                                          std::memory_order_acq_rel);
        snapshot.runtimeLookupMissCount = exchangeAtomic(rtAuxMutable_.eqCacheRuntimeLookupMissCountNonRt,
                                                         static_cast<std::uint64_t>(0),
                                                         std::memory_order_acq_rel);
        return snapshot;
    }

    // --- NoiseShaperLearner Settings ---
    [[nodiscard]] convo::NoiseShaperLearnerSettings getNoiseShaperLearnerSettings() const;
    void setNoiseShaperLearnerSettings(const convo::NoiseShaperLearnerSettings& settings);

    [[nodiscard]] static double getAdaptiveSampleRateBankHz(int bankIndex) noexcept;
    void getCurrentAdaptiveCoefficients(double* outCoeffs, int maxCoefficients) const noexcept;
    void getAdaptiveCoefficientsForSampleRate(double sampleRate, double* outCoeffs, int maxCoefficients) const noexcept;
    void setAdaptiveCoefficientsForSampleRate(double sampleRate, const double* coeffs, int numCoefficients);
    void getAdaptiveCoefficientsForSampleRateAndBitDepth(double sampleRate, int bitDepth, double* outCoeffs, int maxCoefficients) const noexcept;
    void setAdaptiveCoefficientsForSampleRateAndBitDepth(double sampleRate, int bitDepth, const double* coeffs, int numCoefficients);
    void setAdaptiveAutosaveCallback(std::function<void()> callback);
    void requestAdaptiveAutosave();
    // NoiseShaperLearner から学習済み係数を受け取るコールバック (Worker Thread)
    void storeLearnedCoeffs(const double* coeffs);

    // --- Adaptive ノイズシェイパー係数インデックス計算（UI スレッドからアクセス可能） ---
    [[nodiscard]] static int getAdaptiveCoeffBankIndex(double sampleRate, int bitDepth, convo::NoiseShaperLearningMode mode) noexcept;

    [[nodiscard]] bool getAdaptiveNoiseShaperState(int bankIndex, convo::NoiseShaperLearnerState& outState) const noexcept;
    void setAdaptiveNoiseShaperState(int bankIndex, const convo::NoiseShaperLearnerState& inState) noexcept;

private:
    void recordAudioCallbackProcessingStats(int numSamples, double processTimeUs) noexcept
    {
        if (!consumeAtomic(rtAuxMutable_.cliProcessingTelemetryEnabled, std::memory_order_relaxed))
            return;

        convo::fetchAddAtomic(rtAuxMutable_.cliTelemetryCallbackCount, static_cast<std::uint64_t>(1), std::memory_order_relaxed);
        publishAtomic(rtAuxMutable_.cliTelemetryLastBlockSamples, numSamples, std::memory_order_relaxed);
        publishAtomic(rtAuxMutable_.cliTelemetryLastUs, processTimeUs, std::memory_order_relaxed);

        double expectedAccum = consumeAtomic(rtAuxMutable_.cliTelemetryAccumulatedUs, std::memory_order_relaxed);
        while (!convo::compareExchangeAtomic(rtAuxMutable_.cliTelemetryAccumulatedUs,
                             expectedAccum,
                             expectedAccum + processTimeUs,
                             std::memory_order_relaxed,
                             std::memory_order_relaxed))
        {
        }

        double expectedMax = consumeAtomic(rtAuxMutable_.cliTelemetryMaxUs, std::memory_order_relaxed);
         while (processTimeUs > expectedMax
             && !convo::compareExchangeAtomic(rtAuxMutable_.cliTelemetryMaxUs,
                                  expectedMax,
                                  processTimeUs,
                                  std::memory_order_relaxed,
                                  std::memory_order_relaxed))
        {
        }
    }

    //==================================================
    // クロスフェード用レイテンシ整合バッファ（最大2秒@48kHz, double精度, L/R独立）
    // 64byte aligned double* buffers (RT外確保)
    // ===== 遅延整合バッファ・スレッド安全 =====
    double* latencyBufOldL = nullptr;
    double* latencyBufOldR = nullptr;
    double* latencyBufNewL = nullptr;
    double* latencyBufNewR = nullptr;
    int latencyBufSize = 0;
    // AudioThread専用（atomic不要）
    int latencyWritePos = 0;
    // 遅延値はatomicで管理（MessageThread→AudioThread）
    std::atomic<int> latencyDelayOld { 0 };
    std::atomic<int> latencyDelayNew { 0 };
    // ★ SR-03 (SR03-C1): publish 時 clamp 発動の telemetry（NonRT 書込 / NonRT 観測）。
    std::atomic<uint64_t> latencyDelayClampCount_ { 0 };
    int dspCrossfadeStartDelayBlocks_RT = 0;
    bool dspCrossfadeArmed_RT = false;
    // ★ Phase 5 Gate 3: arm した crossfade の execution generation。
    //   ramp 完了 ack に同じ値を載せる（stale な ack を Timer が受理しないため）。
    uint64_t dspCrossfadeGenerationAtArm_RT = 0;
    // バッファリセット要求（MessageThread→AudioThread）
    std::atomic<bool> latencyResetPending { false };
    static constexpr int kMaxLatencySamples = 1536000; // 最大2秒@768kHz対応
    static constexpr int MAX_LATENCY_ALIGN_SAMPLES = 96000 * 2; // 2秒@48kHz
    class EQCacheManager
    {
    public:
        explicit EQCacheManager(AudioEngine& ownerIn) noexcept;

        // キー衝突時の再探索の上限。NonRT（スナップショット構築）専用で、
        // RT 側は pinByHash の単発参照のみを使う。
        static constexpr int kMaxCollisionProbes = 64;

        EQCoeffCache* getOrCreate(const convo::EQParameters& params,
                                  double sampleRate,
                                  int maxBlockSize,
                                  uint64_t generation);
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
        // テスト専用: 別キーのキャッシュを同一ハッシュへ置き、誤ヒットしないことを検証する。
        bool debugRunCollisionProbe();
        // テスト専用: 無効バンドの値だけが異なる 2 設定で同一キャッシュが返ることを検証する。
        bool debugRunDisabledBandKeyProbe();
        // テスト専用: 40 段の衝突連鎖でも探索が成功する（fail-closed しない）ことを検証する。
        bool debugRunProbeDepthProbe();
#endif
        // V-11 §10.6-3 (2026-10-26): NonRT ONLY. Borrowed raw pointer, no lease.
        //   - RT (audio thread) callers MUST NOT use this; use pinByHash(), whose
        //     DSPHandlePin keeps the cache entry alive for the lease duration.
        //   - The returned pointer must not be retained across a NonRT boundary that can
        //     retire the entry (drainForShutdown / rebuild).
        //   - Call sites are enumerated in the V-11 §10.6-3 audit record; adding an RT
        //     caller here is a contract violation.
        EQCoeffCache* get(uint64_t hash) noexcept;

        // ★ F1' (2026-10-25): RT 経路用の寿命 lease。`get()` は生ポインタを返すため、
        //   音声コールバックが取得後に使うと解放と競合する（レビュー指摘 C）。
        //   `pinByHash` は DSPHandlePin を返し、lease の生存中は当該キャッシュが解放されない。
        //   RT 可（tryPin はロック・確保・待機なし）。
        [[nodiscard]] convo::isr::DSPHandlePin pinByHash(uint64_t hash) noexcept;
        [[nodiscard]] bool containsNonRt(uint64_t hash) noexcept;
        // ★ D162-2-E (E-1 / INV-D162-6): member teardown 前に全 CacheMap エントリを処分する。
        //   ~AudioEngine body 内（全 engine member 生存中）から呼ぶこと。
        //   呼び出し後は cacheMapPtr == nullptr かつ enqueueFallbackMaps == 空が保証され、
        //   ~CacheMap は engine member 非依存の no-op となる。
        void drainForShutdown() noexcept;
        ~EQCacheManager();

    private:
        // ★ P0-2: DSPHandle ベースのキャッシュマップ
        //   RefCountedDeferred → DSPHandleRuntime 移行。
        //   マップは DSPHandle を保持し、resolve() でポインタ取得する。
        struct CacheMap
        {
            explicit CacheMap(AudioEngine& ownerIn) noexcept
                : owner(&ownerIn)
            {
            }

            // ★ P0-2: コピーコンストラクタ — DSPHandle はコピー可能（addRef 不要）
            CacheMap(const CacheMap& other)
                : owner(other.owner), map(other.map)
            {
            }

            // ★ D113-A (read-only comment correction; production logic unchanged):
            //   CacheMap dtor is invoked from two paths:
            //     (a) ~EQCacheManager (AudioEngine.Cache.cpp:161) — direct delete under writeMutex,
            //         after cacheMapPtr is exchanged to nullptr. AudioEngine 寿命内.
            //     (b) deleter registered via owner->enqueueDeferredDeleteNonRt(...) — invoked by
            //         m_retireRouter on a consumer thread, epoch-gated; see
            //         AudioEngine.h enqueueDeferredDeleteNonRt (定義 4219), ISRRetireRouter.h:382
            //         TerminalReclaimAuthority::shutdownReclaim(), and ISRRetireRouter.h:247
            //         drainAllQuarantineStore (shutdown drain: ReleaseResources.cpp:444, 555).
            //         directDelete は禁忌 (REPAIR_PLAN.md:2412).
            //
            //   Within the dtor, owner==nullptr ガード + dspHandleRuntime_ への参照は
            //   AudioEngine 寿命に依存 (UAF 防止の前提). m_retireRouter への直接参照は
            //   本 dtor には無く、所有権系は owner->dspHandleRuntime_ 経由.
            //
            //   実コードの順序 (shutdownPhase >= Destroy branch — 本 dtor の if ブロック。
            //   行番号参照はコメント挿入でずれるため branch 識別で行う):
            //     1. tryShutdownQuiescentReclaim(entry.second)  (Reclaim Authority, Permit-gated)
            //     2. rt.resolve(entry.second)
            //     3. delete EQCoeffCache
            //   reclaim 失敗時は物理解放をスキップ (object 消滅 + handle 未回収の組合せを回避).
            //
            //   通常パス (shutdownPhase < Destroy — 本 dtor の else ブロック):
            //     retire のみ。deferred delete queue (enqueueDeferredDeleteNonRt) は別 thread で
            //     epoch-gated drain される (ISRRetireRouter) ため、CacheMap 自体の delete は
            //     ここでは行わない (RT 参照中の UAF 防止).
            ~CacheMap()
            {
                // ★ D162-2-E (E-1 / INV-D162-6): CacheMap dtor は engine member に一切触れない。
                //   member teardown 時点で shutdownRuntime_ / m_retireRouter / dspHandleRuntime_ 等は
                //   破壊済み（宣言降順破壊のため shutdownRuntime_(:5022) は eqCacheManager(:2444) より
                //   先に破壊される）のため、tryShutdownQuiescentReclaim / resolve / retire は UAF となる。
                //   事前 drain は EQCacheManager::drainForShutdown()（~AudioEngine body 内・
                //   AudioEngine.Cache.cpp の実装）で完了し、本 dtor 時点で map は空か、
                //   異常系のみ非空（その場合は EQCoeffCache を leak する — UAF より安全）。
                //   ★ Step 13 (destruction ordering) の契約は drainForShutdown 側に移管。
                map.clear();
            }

            AudioEngine* owner = nullptr;
            std::unordered_map<uint64_t, convo::isr::DSPHandle> map;
        };

        const CacheMap* loadMap() noexcept
        {
            return AudioEngine::consumeAtomicPtr(cacheMapPtr);
        }

        void storeNewMap(CacheMap* newMap) noexcept;
        void drainDeferredMapsUnderLock() noexcept;
        [[nodiscard]] bool tryEnqueueDeferredMap(CacheMap* map) noexcept;

        AudioEngine& owner;
        std::mutex writeMutex;
        std::atomic<CacheMap*> cacheMapPtr { nullptr };
        std::vector<CacheMap*> enqueueFallbackMaps;
    };

    static double estimateOversamplingLatencySamples(int oversamplingFactor,
                                                     OversamplingType oversamplingType,
                                                     double baseSampleRate) noexcept;

public:
    //----------------------------------------------------------
    // 処理チェーンコンポーネント
    //----------------------------------------------------------
     // UI/State管理用のインスタンス (Audio Threadでは使用しない)
    ConvolverProcessor  uiConvolverProcessor;
    EQEditProcessor uiEqEditor;

    LockFreeAudioRingBuffer analyzerFifo;

    //----------------------------------------------------------
    // 状態管理
    //----------------------------------------------------------
    // active runtime DSP slot: 現行 DSP のアトミックスロット。
    //            実際の解放は retireDSPHandleForRuntime() → deferred delete / retire queue で行う。
    std::atomic<DSPCore*> activeRuntimeDSPSlot{nullptr};
    // fading runtime DSP slot: フェード中 DSP のアトミックスロット。
    //               寿命は publish/retire の順序に従い、active runtime slot と独立して非所有で管理する。
    std::atomic<DSPCore*> fadingRuntimeDSPSlot{nullptr};

    inline DSPCore* exchangeFadingRuntimeDSP(DSPCore* value) noexcept
    {
        return convo::exchangeAtomic(fadingRuntimeDSPSlot, value, std::memory_order_acq_rel);
    }

    // ★ B-1: CAS-only fading slot ownership claim.
    //   exchange() 不要 — CAS 成功時点で slot = desired となり所有権確定。
    //   呼び出し元が唯一の fading slot 所有者となる（DSP 全体の所有権ではない）。
    inline bool claimFadingRuntimeDSP(DSPCore* desired) noexcept
    {
        DSPCore* expected = nullptr;
        return convo::compareExchangeAtomic(fadingRuntimeDSPSlot, expected, desired,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire);
    }

    [[nodiscard]] inline DSPCore* getActiveRuntimeDSP() const noexcept
    {
        return convo::consumeAtomic(activeRuntimeDSPSlot, std::memory_order_acquire);
    }

    inline void setActiveRuntimeDSP(DSPCore* value) noexcept
    {
        convo::publishAtomic(activeRuntimeDSPSlot, value, std::memory_order_release);
    }

    [[nodiscard]] inline bool hasActiveRuntimeDSP() const noexcept
    {
        return getActiveRuntimeDSP() != nullptr;
    }

    // ★ ISR Bridge Runtime: published runtime world に current DSP が存在するか。
    //   getActiveRuntimeDSP()（activeRuntimeDSPSlot）は placeholder 専用の非所有 legacy
    //   mirror である。slot が値を持つのは placeholder bootstrap path のみ
    //   （prepareToPlay で hasPublishedCurrent==false && !hasActiveRuntimeDSP() の場合に
    //   placeholder を生成して setActiveRuntimeDSP() する経路 — PrepareToPlay.cpp:283-287）
    //   であり、通常の published RuntimeWorld が存在する rebuild path では pointer slot は
    //   rebuild current DSP を表さない（rebuild publish は slot を更新しない — RC-D169-1-2）。
    //   したがって UI/レイテンシー表示は published RuntimeWorld（本関数 / RT 処理パスと同じ
    //   runtime world 解決）を情報源にする。slot を dereference する新規経路の追加は禁止
    //   （D172-1/D172-2 契約 — MEM_SNAP は RuntimeWorld resolver 経由に統一済み）。
    [[nodiscard]] inline bool hasPublishedRuntimeDSP() const noexcept
    {
        const auto readToken = worldAuthority_.acquireReadToken();
        const auto* world = worldAuthority_.consumeWorldHandle(readToken);
        return (world != nullptr) && (world->engine.current != nullptr);
    }

    // ★ P3-5-R10: active world snapshot (read-only diagnostics value object).
    //   所有権・handle・pointer を返さない。RCU read は本 scope 内で完結する。
    //   no-world 時は zero-initialized を返す（caller は generation/worldId/
    //   publicationSequence の全ゼロで無効判定する。新 validity state なし）。
    struct RuntimeActiveSnapshot
    {
        std::uint64_t generation = 0;
        std::uint64_t worldId = 0;
        convo::isr::PublicationSequenceId publicationSequence = 0;
        int processingOrder = 0;
        bool eqBypassed = false;
        bool convBypassed = false;
        bool softClipEnabled = false;
        double saturationAmount = 0.0;
        double inputHeadroomGain = 1.0;
        double outputMakeupGain = 1.0;
        double convolverInputTrimGain = 1.0;
        int oversamplingFactor = 1;
        bool irLoaded = false;
        bool irFinalized = false;
        std::uint64_t structuralHash = 0;
        double fadeTimeSec = 0.0;

        // ★ WORK113 変更2 (DIAG): 公開 world から値コピーする診断値。
        int irLength = 0;
        std::uint64_t convolverFingerprint = 0;
        std::uint64_t diagRequestId = 0;
        bool diagProjectionSealed = false;
    };

    [[nodiscard]] inline RuntimeActiveSnapshot getActiveRuntimeSnapshot() const noexcept
    {
        RuntimeActiveSnapshot out {};
        const auto readToken = worldAuthority_.acquireReadToken();
        const auto* world = worldAuthority_.consumeWorldHandle(readToken);
        if (world == nullptr)
            return out;
        out.generation = world->generation;
        out.worldId = world->worldId;
        out.publicationSequence = world->publication.sequenceId;
        out.processingOrder = world->routing.processingOrder;
        out.eqBypassed = world->routing.eqBypassed;
        out.convBypassed = world->routing.convBypassed;
        out.softClipEnabled = world->automation.softClipEnabled;
        out.saturationAmount = world->automation.saturationAmount;
        out.inputHeadroomGain = world->automation.inputHeadroomGain;
        out.outputMakeupGain = world->automation.outputMakeupGain;
        out.convolverInputTrimGain = world->automation.convolverInputTrimGain;
        out.oversamplingFactor = world->dspProjection.oversamplingFactor;
        out.irLoaded = world->dspProjection.irLoaded;
        out.irFinalized = world->dspProjection.irFinalized;
        out.structuralHash = world->dspProjection.structuralHash;

        // ★ WORK113 変更2 (DIAG)
        out.irLength = world->dspProjection.irLength;
        out.convolverFingerprint = world->dspProjection.convolverFingerprint;
        out.diagRequestId = world->dspProjection.diagRequestId;
        out.diagProjectionSealed = world->dspProjection.diagProjectionSealed;
        out.fadeTimeSec = world->overlap.fadeTimeSec;
        return out;
    }

    inline DSPCore* releaseActiveRuntimeDSP() noexcept
    {
        return convo::exchangeAtomic(activeRuntimeDSPSlot, nullptr, std::memory_order_acq_rel);
    }

    struct RuntimeReadHandle
    {
    public:
        RuntimeReadHandle(const RuntimeReadHandle&) = delete;
        RuntimeReadHandle& operator=(const RuntimeReadHandle&) = delete;
        RuntimeReadHandle(RuntimeReadHandle&&) noexcept = default;
        RuntimeReadHandle& operator=(RuntimeReadHandle&&) noexcept = delete;

        [[nodiscard]] const RuntimePublishWorld* runtimeWorldPtr() const noexcept
        {
            return runtimeWorld_;
        }

        [[nodiscard]] const convo::GlobalSnapshot* observedSnapshotPtr() const noexcept
        {
            return observedSnapshot_.get();
        }

    private:
        friend class AudioEngine;

        RuntimeReadHandle(convo::ObservedRuntime&& observedSnapshotIn,
                          const RuntimePublishWorld* runtimeWorldIn) noexcept
            : observedSnapshot_(std::move(observedSnapshotIn))
            , runtimeWorld_(runtimeWorldIn)
        {
        }

        convo::ObservedRuntime observedSnapshot_;
        const RuntimePublishWorld* runtimeWorld_ = nullptr;
    };

    struct CrossfadePreparedSnapshot
    {
        bool pending = false;
        bool useDryAsOld = false;
        bool firstIrDryCrossfadePending = false;
        double fadeTimeSec = 0.0;
        int latencyDelayOld = 0;
        int latencyDelayNew = 0;
        int startDelayBlocks = 0;
        int dryHoldSamples = 0;
        bool latencyResetPending = false;
        double dryScaleTarget = 1.0;       // dry-as-old crossfade の IR スケール目標値
    };

    struct AudioCallbackAuthorityView
    {
        explicit AudioCallbackAuthorityView(CrossfadePreparedSnapshot preparedCrossfadeIn) noexcept
            : preparedCrossfade(preparedCrossfadeIn)
        {
        }

        CrossfadePreparedSnapshot preparedCrossfade {};
    };

    class RuntimePublicationBridge;

    convo::isr::RuntimeWorldIdGenerator runtimeWorldIdGenerator_ {};
    convo::isr::RuntimeGenerationGenerator runtimeGenerationGenerator_ {};
    std::atomic<convo::isr::PublicationSequenceId> publicationSequenceCounter_ { 0 };
    std::atomic<std::uint64_t> lastCommittedRuntimeGeneration_ { 0 };
    // ★ work88 (X2 §6.2 / INV-ISR-05): Committed state — commit(seq) 成功時に Commit.cpp:398 で更新。
    //   PublishReceiptWaiter::lastCompleted_（Completion watermark）とは別 semantic（committed ≠ completed）。
    std::atomic<convo::isr::PublicationSequenceId> lastCommittedPublicationSequence_ { 0 };
    std::atomic<std::uint64_t> lastDroppedGeneration_ { 0 };
    std::atomic<std::uint64_t> publishedWorldCount_ { 0 };
    std::atomic<std::uint64_t> retiredWorldCount_ { 0 };
    std::atomic<std::uint64_t> lastSampledWorldReclaimCount_ { 0 };   // ★ T1: sampler が worldReclaimCount の前回読取値（releaseObserved 反映用・Non-RT sampler のみ）
    std::atomic<std::uint64_t> oldestPublishedGeneration_ { 0 };
    std::atomic<std::uint64_t> youngestPublishedGeneration_ { 0 };
    std::atomic<std::uint64_t> oldestObservedGeneration_ { 0 };
    std::atomic<std::uint64_t> youngestObservedGeneration_ { 0 };
    std::atomic<std::uint64_t> oldestRetiredGeneration_ { 0 };
    std::atomic<std::uint64_t> oldestPendingGeneration_ { 0 };
    std::atomic<std::uint64_t> newestPendingGeneration_ { 0 };
    std::atomic<std::uint64_t> oldestRetirePendingGeneration_ { 0 };
    std::atomic<std::uint64_t> pendingRetireGenerationCount_ { 0 };
    std::atomic<double> oldestPendingAge_ { 0.0 };
    std::atomic<double> oldestPendingFirstSeenMs_ { 0.0 };
    // [work37 Phase 9.16] RollbackToLastHealthyWorld 用の最終健全 World 追跡
    std::atomic<uint64_t> lastHealthyWorldId_{0};
    std::atomic<uint64_t> lastHealthyPublicationTimestampUs_{0};
    // [work37 Phase 9.54 P2] SafeMode 状態追跡
    std::atomic<bool> safeModeActive_{false};
    std::atomic<uint64_t> safeModeEnteredUs_{0};
    std::array<CrossfadePreparedSnapshot, 2> crossfadePreparedSnapshots_ {};
    std::atomic<int> crossfadePreparedSnapshotIndex_ { 0 };

        // モード別フェード時間（秒）
        std::atomic<double> m_irFadeTimeSec { 0.080 };
        std::atomic<double> m_irLengthFadeTimeSec { 0.050 };
        std::atomic<double> m_phaseFadeTimeSec { 0.060 };
        std::atomic<double> m_directHeadFadeTimeSec { 0.010 };
        std::atomic<double> m_nucFilterFadeTimeSec { 0.030 };
        std::atomic<double> m_tailFadeTimeSec { 0.030 };
        std::atomic<double> m_osFadeTimeSec { 0.030 };
        std::atomic<int> m_crossfadeStartDelayBlocks { 1 };

    convo::isr::CrossfadeRuntime crossfadeRuntime_;
    juce::AudioBuffer<float> dspCrossfadeFloatBuffer;
    juce::AudioBuffer<double> dspCrossfadeDoubleBuffer;

    // ★ [P1-4] template 統合用ヘルパー
    template<typename SampleType>
    juce::AudioBuffer<SampleType>& getCrossfadeBufferRef() noexcept
    {
        if constexpr (std::is_same_v<SampleType, double>)
            return dspCrossfadeDoubleBuffer;
        else
            return dspCrossfadeFloatBuffer;
    }

    std::atomic<double> currentSampleRate{48000.0};
    // 【Fix Bug #8】linear gain を格納 (dB変換はgetInputLevel/getOutputLevelで行う)
    std::atomic<float> inputLevelLinear{0.0f};
    std::atomic<float> outputLevelLinear{0.0f};
    std::atomic<int>   maxSamplesPerBlock{4096};

    // ---- Audio callback 1秒サマリ用（CBSUMMARY） ----
    // CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS に依存しない（常時定義、未使用時は最適化で除去）
    std::atomic<uint32_t> callbackMaxUs_{0};    // 1秒間のcallback実行時間最大値(μs)
    std::atomic<uint32_t> intervalMaxUs_{0};    // 1秒間のcallback間隔最大値(μs) ★主指標
    std::atomic<uint32_t> callbackCount_{0};    // 1秒間のcallback実行回数(参考値)
    // ★ Bug#2-a: 前回 Timer 観測時の overflowCount（deltaOverflow 算出用）
    //   インスタンス固有の状態として保持。（static ローカル変数だと複数インスタンス間で共有）
    uint64_t lastOverflowCount_{0};
    // ★ v14.0: 前回 Timer 観測時の zeroAllocSizeCount（deltaZero 算出用、インスタンス固有状態）
    uint32_t lastZeroAllocCount_{0};
    // ★ Timer 診断: PageFault 差分計算用 前回値（インスタンス固有状態）
    uint64_t pageFaultPrev_{0};
    // ★ Timer 診断: PageFault EWMA 統計（インスタンス固有状態）
    double pfEwmaAvg_{0.0};
    int pfSampleCount_{0};

    // ---- Timer周期 ----
    // startTimer(100) で設定される。将来の周期変更に追従可能。
    int timerPeriodMs_ = 100;  // Timerスレッドのみ読み書き。複数スレッド読み取りが必要な場合はatomic化

    std::atomic<bool> eqBypassRequested { false };
    std::atomic<bool> convBypassRequested { false };
    std::atomic<bool> eqBypassActive   { false };
    std::atomic<bool> convBypassActive { false };

    enum class RebuildReason : uint32_t
    {
        None = 0u,
        StructuralFromNonMT = 1u << 0,
        DeferredStructural = 1u << 1,
        DeferredFinalizeAware = 1u << 2
    };

    std::atomic<uint32_t> rebuildReasonFlags_ { 0u };
    std::atomic<int64_t> deferredStructuralRebuildDueTicks_ { 0 };
    std::atomic<int64_t> deferredFinalizeFirstSeenTicks_ { 0 };
    std::atomic<bool> pendingChangeNotification { false };
    // 同一IR構造に対する Structural rebuild の多重発火を抑止する。
    // 値は「直近で rebuild を要求した UI 側 Convolver 構造ハッシュ」。
    std::atomic<uint64_t> lastIssuedConvolverStructuralHash_{ 0 };
    // active runtime slot 実体を直接読まずに判定するための、commit済み Convolver 構造スナップショット。
    std::atomic<uint64_t> lastCommittedConvolverStructuralHash_{ 0 };
    std::atomic<bool> lastCommittedConvolverHasIr_{ false };
    EQCacheManager eqCacheManager;
    std::atomic<ProcessingOrder> currentProcessingOrder{ProcessingOrder::ConvolverThenEQ};
    std::atomic<AnalyzerSource> currentAnalyzerSource { AnalyzerSource::Output };
    std::atomic<bool> analyzerEnabled { false };
    std::atomic<int> ditherBitDepth { 0 }; // 0 = 未初期化 (DeviceSettingsで最大値に設定される)
    std::atomic<NoiseShaperType> noiseShaperType { NoiseShaperType::Psychoacoustic };

    // 【False Sharing 防止】頻繁な UI 更新変数を独立キャッシュラインへ配置
    struct LearningCommand
    {
        enum class Type : uint8_t { Start, Stop, IRChanged, DSPReady };

        Type type = Type::Stop;
        bool resume = false;
        convo::NoiseShaperLearningMode mode = convo::NoiseShaperLearningMode::Short;
        uint64_t irGeneration = 0;
    };

    struct LearnerDispatchAction
    {
        enum class Type : uint8_t { Start, Stop };

        Type type = Type::Stop;
        bool resume = false;
        convo::NoiseShaperLearningMode mode = convo::NoiseShaperLearningMode::Short;
    };

    enum class LearningRuntimeState : uint8_t { Idle, WaitingForDSP, Running };

    static constexpr uint32_t learningCommandBufferSize = 128;
    static constexpr uint32_t learningCommandBufferMask = learningCommandBufferSize - 1;
    static constexpr uint32_t learnerDispatchBufferSize = 32;
    static constexpr uint32_t learnerDispatchBufferMask = learnerDispatchBufferSize - 1;

    #pragma warning(push) // C4324 suppression scope begin: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
    #pragma warning(disable : 4324) // Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
    alignas(64) std::atomic<convo::NoiseShaperLearningMode> pendingLearningMode { convo::NoiseShaperLearningMode::Short };
    alignas(64) std::atomic<bool> adaptiveCaptureActiveRt { false };
    alignas(64) std::atomic<uint64_t> globalCaptureSessionId { 1 };
    #pragma warning(pop) // C4324 suppression scope end: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容

    LearningCommand learningCommandBuffer[learningCommandBufferSize] {};
    LearnerDispatchAction learnerDispatchBuffer[learnerDispatchBufferSize] {};
    std::atomic<bool> learnerDispatchOverflow { false };
#if defined(CONVOPEQ_TSAN_PORTABILITY)
    // Linux TSan test-only: clang/libstdc++ requires an explicitly initialized
    // atomic for this aggregate; the Windows build keeps the original form.
    std::atomic<LearnerDispatchAction> lastFailedAction { LearnerDispatchAction{} };
#else
    std::atomic<LearnerDispatchAction> lastFailedAction {};
#endif

    #pragma warning(push) // C4324 suppression scope begin: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
    #pragma warning(disable : 4324) // Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
    alignas(64) std::atomic<uint32_t> learningCommandWrite { 0 };  // Message/UI thread only
    alignas(64) std::atomic<uint32_t> learningCommandRead { 0 };   // Audio thread only
    alignas(64) std::atomic<uint32_t> learnerDispatchWrite { 0 };  // Audio thread only
    alignas(64) std::atomic<uint32_t> learnerDispatchRead { 0 };   // Message thread only
    #pragma warning(pop) // C4324 suppression scope end: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容

    LearningRuntimeState learningRuntimeState = LearningRuntimeState::Idle;
    convo::NoiseShaperLearningMode requestedLearningMode = convo::NoiseShaperLearningMode::Short;
    bool requestedLearningResume = false;
    uint64_t requestedLearningGeneration = 0;
    uint64_t currentIRGeneration = 0; // Audio thread only
    uint64_t pendingIRGeneration = 0; // Message/UI thread only

    std::atomic<int> fixedNoiseLogIntervalMs { 2000 };
    std::atomic<int> fixedNoiseWindowSamples { 8192 };
    std::atomic<bool> softClipEnabled { true };
    std::atomic<bool> useMmcssPriority { true }; // true=Unified MMCSS Layer, false=NativeRT
    // ★ [work70 v9.11] Unified MMCSS Layer — Authority Singularization:
    //   WASAPI(enum JuceManaged): JUCE manages → ConvoPeq does nothing.
    //   ASIO (enum SelfManagedProAudio): Driver may or may not manage → Host recovers.
    //   DirectSound(enum SelfManagedPlayback): Host manages → Playback/HIGH.
    //   See AudioEngine.Mmcss.cpp for implementation.
    //
    // ★ BUG-014 (work88): enum の atomic 化 — juce::String CoW race を構造的に排除。
    //   RT パスが保持するのは MmcssPolicy enum（trivially copyable, 1 byte atomic load）のみ。
    //   文字列比較は NonRT の setter 内で完結する（ポインタ寿命・CoW 参照カウント問題が消える）。
    enum class MmcssPolicy : uint8_t {
        JuceManaged,           // WASAPI — JUCE has Authority
        SelfManagedProAudio,   // ASIO — Driver has Authority, Host recovers
        SelfManagedPlayback,   // DirectSound — Host manages
        None                   // Unknown / other
    };
    // std::atomic<enum> の lock-free 性は enum が trivially copyable であることに依存（BUG-014 五次レビュー）。
    static_assert(std::is_trivially_copyable_v<MmcssPolicy>,
        "BUG-014: MmcssPolicy must be trivially copyable (plain enum class : uint8_t).");
    static_assert(std::atomic<MmcssPolicy>::is_always_lock_free,
        "BUG-014: MmcssPolicy must be lock-free (trivially copyable enum). RT path does a plain atomic load.");

    // ★ [work70 v9.11] 現在の MMCSS ポリシー（Message Thread が publish、Audio/Message Thread が load）。
    //    setAudioDeviceTypeName() 経由で Message Thread からのみ書き込む（通常セッション開始時に1度だけ）。
    //    BUG-014: 文字列を保持せず、setter 内で enum 変換して atomic publish する（RT は atomic load のみ）。
    void setAudioDeviceTypeName(const juce::String& type) noexcept
    {
        // BUG-014: NonRT thread contract の文明化（AudioEngine.Init.cpp:146 / RebuildDispatch.cpp:510 と同型）
        jassert(juce::MessageManager::getInstance()->isThisTheMessageThread());

        MmcssPolicy p = MmcssPolicy::None;
        if (type.containsIgnoreCase("WASAPI") || type.containsIgnoreCase("Windows Audio"))
            p = MmcssPolicy::JuceManaged;
        else if (type.containsIgnoreCase("ASIO"))
            p = MmcssPolicy::SelfManagedProAudio;
        else if (type.containsIgnoreCase("DirectSound"))
            p = MmcssPolicy::SelfManagedPlayback;
        convo::publishAtomic(currentMmcssPolicy_, p, std::memory_order_release);
    }

    // ★ [work70 v9.11] MMCSS shutdown flag — Message Thread → Audio Thread notification.
    //    Message Thread sets flag, Audio Thread performs actual AvRevert.
    alignas(64) std::atomic<bool> mmcssShutdownRequested{false};

    // STG-11-D3: affinity failure observation (RT to NonRT diagnostic transport).
    //   RT-safe: lock-free atomics only. lossy-coalescing (last-wins + monotonic count).
    //   No mutex / allocation / logging backend on RT. No new authority.
    //   Readout and diagnosis by NonRT reportAffinityFailureIfRecorded().
    std::atomic<bool> affinityFailureObserved_{false};
    std::atomic<std::uint64_t> affinityFailureCount_{0};
    std::atomic<std::uint64_t> affinityFailureLastMask_{0};
    std::atomic<std::uint32_t> affinityFailureLastError_{0};
    std::atomic<std::uint32_t> affinityFailureLastKind_{0}; // 0=affinity, 1=SetPriorityClass, 2=SetThreadPriority
    std::atomic<std::uint64_t> affinityFailureReportedCount_{0};

    // STG-11-D4: success observation (RT to NonRT diagnostic transport).
    //   RT-safe: lock-free atomics only. lossy-coalescing (last-wins + monotonic count).
    //   No mutex / allocation / logging backend on RT. No new authority.
    //   Readout and diagnosis by NonRT reportSuccessIfRecorded().
    //   kind: 1=NativeRT applied, 2=AudioThread pinned, 3=P/E cores skipped.
    //   payload: kind 1: A=win32Prio, B=procClass, C=savedClass;
    //            kind 2: A=audioMask, B=prevMask, C=unused(0); kind 3: all unused(0).
    std::atomic<bool> successObserved_{false};
    std::atomic<std::uint64_t> successCount_{0};
    std::atomic<std::uint32_t> successKind_{0};
    std::atomic<std::uint64_t> successA_{0};
    std::atomic<std::uint64_t> successB_{0};
    std::atomic<std::uint64_t> successC_{0};
    std::atomic<std::uint64_t> successReportedCount_{0};

    // STG-11-D5: MMCSS registration/revert observation (RT to NonRT diagnostic transport).
    //   RT-safe: lock-free atomics only. lossy-coalescing (last-wins + monotonic count).
    //   No mutex / allocation / logging backend on RT. No new authority.
    //   Readout and diagnosis by NonRT reportMmcssEventIfRecorded() (Mmcss.cpp).
    //   kind: 1=registered, 2=already-registered, 3=fallback, 4=FAILED, 5=reverted.
    //   payload: A=policy (0=ProAudio, 1=Playback); B=task selector (0=primary, 1=fb1, 2=fb2);
    //            C=priority (success) or err (kind 2/4); D=taskIndex (success only).
    std::atomic<bool> mmcssObserved_{false};
    std::atomic<std::uint64_t> mmcssCount_{0};
    std::atomic<std::uint32_t> mmcssKind_{0};
    std::atomic<std::uint64_t> mmcssA_{0};
    std::atomic<std::uint64_t> mmcssB_{0};
    std::atomic<std::uint64_t> mmcssC_{0};
    std::atomic<std::uint64_t> mmcssD_{0};
    std::atomic<std::uint64_t> mmcssReportedCount_{0};

    // ★ BUG-014: MMCSS ポリシー atomic キャッシュ（Message Thread が publish、Audio Thread が acquire load）。
    //    alignas(64) で他ホット atomic（mmcssShutdownRequested 等）とキャッシュライン分離（既存パターン踏襲）。
    alignas(64) std::atomic<MmcssPolicy> currentMmcssPolicy_{MmcssPolicy::None};

    //    savedProcessPriorityClass: NativeRT復元用（プロセス単位APIのため任意スレッドからアクセス可）
    DWORD savedProcessPriorityClass = HIGH_PRIORITY_CLASS;


    #pragma warning(push) // C4324 suppression scope begin: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
    #pragma warning(disable : 4324) // Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
    alignas(64) std::atomic<float> saturationAmount { 0.1f };
    #pragma warning(pop) // C4324 suppression scope end: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容

    std::atomic<int> manualOversamplingFactor { 0 }; // 0=Auto, 1=1x, 2=2x, 4=4x, 8=8x
    std::atomic<OversamplingType> oversamplingType { OversamplingType::IIR };

    #pragma warning(push) // C4324 suppression scope begin: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
    #pragma warning(disable : 4324) // Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
    alignas(64) std::atomic<float> inputHeadroomDb { -6.0f };
    alignas(64) std::atomic<double> inputHeadroomGain { 0.5011872336272722 }; // -6dB
    alignas(64) std::atomic<float> outputMakeupDb { 12.0f };
    alignas(64) std::atomic<double> outputMakeupGain { 3.981071705534972 }; // +12dB

    // ★ v14.0: Auto Gain Staging フラグ
    std::atomic<bool> autoGainStagingEnabled { true };
    #pragma warning(pop) // C4324 suppression scope end: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容

    std::atomic<int> rebuildRequestGeneration { 0 }; // 非同期リビルドの競合防止用
    std::atomic<int> lastCommittedRebuildGeneration { 0 }; // commit 完了済み世代

    #pragma warning(push) // C4324 suppression scope begin: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
    #pragma warning(disable : 4324) // Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
    alignas(64) std::atomic<float> convolverInputTrimDb { 0.0f };
    alignas(64) std::atomic<double> convolverInputTrimGain { 1.0 }; // 0 dB
    #pragma warning(pop) // C4324 suppression scope end: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容

    bool m_isRestoringState { false }; // requestLoadState 中はデフォルトリセットを抑制 (Message Thread のみ)
    // 出力周波数フィルターモード (Thread-safe)
    std::atomic<convo::HCMode> convHCFilterMode { convo::HCMode::Natural }; // ① ハイカット
    std::atomic<convo::LCMode> convLCFilterMode { convo::LCMode::Natural }; // ① ローカット
    std::atomic<convo::HCMode> eqLPFFilterMode  { convo::HCMode::Natural }; // ② EQローパス

    // dB変換時の下限値
    static constexpr float LEVEL_METER_MIN_DB  = -120.0f;
    static constexpr float LEVEL_METER_MIN_MAG = 1e-6f;

    // EQ応答曲線計算用ワークバッファ (Message Thread/UI Threadで再利用)
    std::array<float, NUM_DISPLAY_BARS> eqTotalMagSqLBuffer;
    std::array<float, NUM_DISPLAY_BARS> eqTotalMagSqRBuffer;
    std::array<float, NUM_DISPLAY_BARS> eqBandMagSqBuffer;

    //----------------------------------------------------------
    // プライベートヘルパー (Message Thread のみ)
    //----------------------------------------------------------
    void applyDefaultsForCurrentMode();
    // ★ STG-2: mode 遷移時の staging re-clamp（publish のみ・rebuild なし）。
    //   呼出し元の mode setter が既存の単一 rebuild intent を担う。
    void revalidateInputHeadroomForCurrentMode();

    //----------------------------------------------------------
    // ヘルパー関数
    //----------------------------------------------------------
    // Note: This function performs memory allocation (including MKL) and other blocking operations
    // such as IR resampling. It MUST only be called from the message thread.
    // prepareToPlay() routes to the message thread before invoking this helper.
    void requestRebuild(double sampleRate, int samplesPerBlock, bool forceMustExecute = false);
    // ★ WORK113 変更2 (DIAG): 受理点を 1 箇所に集約した実装。diagRequestId != 0 は診断専用スロットへ積む。
    [[nodiscard]] RebuildDispatchOutcome requestRebuildImpl(double sampleRate, int samplesPerBlock,
                                                            bool forceMustExecute,
                                                            std::uint64_t admissionEpoch,
                                                            std::uint64_t diagRequestId) noexcept;
    // [P1 Phase1-B] PublicationIntent/PublicationLog 完全削除。
    // 直接 commitNewDSP を呼び出す単一スロットの pending commit を使用。
    void enqueuePublicationIntentForRuntimeCommit(DSPCore* newDSP, int generation, const convo::RuntimeBuildSnapshot& sealedSnapshot, const convo::BuildAnalysis& buildAnalysis = {}, const convo::OversamplingResult& oversamplingResult = {}, const convo::BuildDiagnostics& buildDiagnostics = {}, std::uint64_t recoveryObligationId = 0);
    // acquire: requestRebuild の rebuildRequestGeneration 更新 release と HB し、
    //          リビルド世代が古いか否かを各スレッドから安全に判定。
    [[nodiscard]] bool isRebuildObsolete(int generation) const { return generation != consumeAtomic(rebuildRequestGeneration, std::memory_order_acquire); }
    bool enqueueLearningCommand(const LearningCommand& cmd) noexcept;
    [[nodiscard]] bool dequeueLearningCommand(LearningCommand& cmd) noexcept;
    bool enqueueLearnerDispatch(const LearnerDispatchAction& action) noexcept;
    [[nodiscard]] bool dequeueLearnerDispatch(LearnerDispatchAction& action) noexcept;
    void processLearningCommands() noexcept;
    void processDeferredLearningActions();
    void resetLearningControlState() noexcept;
    void processWithSnapshot(const juce::AudioSourceChannelInfo& bufferToFill,
                             const convo::GlobalSnapshot* snap,
                             bool isFadingTarget);
    [[nodiscard]] int evaluateRetirePressureLevelNoRt(std::uint64_t retireDepth,
                                                      int highWatermark) const noexcept;
    void applyRetirePressurePolicyNoRt(int retirePressureLevel,
                                       std::uint64_t retireDepth) noexcept;
    [[nodiscard]] bool shouldRejectRebuildAdmissionForPressure() const noexcept;
    void handleAsyncUpdate() override;

    // ★ P0-A/案C (2026-11-29): Deferred sequence-stale discard の再評価。
    //   note: RebuildThread（Orchestrator の discard 分岐）から呼ぶ。最新 1 件の latch。
    //   reevaluate: Message Thread で通知を消費し、現在の UI 状態と committed を比較して
    //              必要なら **新しい** Structural rebuild 要求を発行する（payload は再利用しない）。
    //   clear: shutdown / release で通知と再評価カウンタを破棄する。
    void noteDeferredSequenceStaleDiscard(int generation, std::uint64_t structuralHash) noexcept;
    void reevaluateDeferredDiscardNoticeNonRt() noexcept;
    void clearDeferredDiscardNotice() noexcept;

    void createSnapshotFromCurrentState(uint64_t generation);
    void initWorkerThread();

    // ★ [work70 v9.11] Unified MMCSS Layer
    //    - WASAPI: JUCE managed → getCurrentMmcssPolicy() returns JuceManaged
    //    - ASIO:   Self-managed Pro Audio/CRITICAL → tryApplyMmcssForSelfManagedThread()
    //    - DirectSound: Self-managed Playback/HIGH → tryApplyMmcssForSelfManagedThread()
    //    All logging guarded by #if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS.
    [[nodiscard]] MmcssPolicy getCurrentMmcssPolicy() const noexcept;
    [[nodiscard]] bool tryApplyMmcssForSelfManagedThread() noexcept;
    void revertMmcssOnAudioThread() noexcept;
    // ★ [work62/work70 v9.11] CPU affinity + NativeRT priority setting (always called once).
    //    MMCSS registration is handled by tryApplyMmcssForSelfManagedThread() separately.
    bool applyMmcssPriority() noexcept;
    // STG-11-D3: RT-side failure recorder (Timer.cpp) + NonRT diagnosis hook.
    //   record: lock-free atomic record only. report: existing diagLog backend on NonRT.
    void recordAffinityFailure(std::uint32_t kind, DWORD_PTR audioMask, DWORD error) noexcept;
    void reportAffinityFailureIfRecorded() noexcept;
    // STG-11-D4: RT-side success recorder (Timer.cpp) + NonRT diagnosis hook.
    //   record: lock-free atomic record only. report: existing diagLog backend on NonRT.
    void recordSuccessObserved(std::uint32_t kind, std::uint64_t a, std::uint64_t b, std::uint64_t c) noexcept;
    void reportSuccessIfRecorded() noexcept;
    // STG-11-D5: RT-side MMCSS event recorder (Mmcss.cpp) + NonRT diagnosis hook.
    //   record: lock-free atomic record only. report: existing diagLog backend on NonRT.
    void recordMmcssEventObserved(std::uint32_t kind, std::uint64_t a, std::uint64_t b, std::uint64_t c, std::uint64_t d) noexcept;
    void reportMmcssEventIfRecorded() noexcept;
    // ★ [work63] Audio Thread 上で MMCSS を解除（同一スレッド必須のため）— legacy alias
    void revertMmcssPriorityOnAudioThread() noexcept;
    // ★ [work63] シャットダウン完了処理（releaseResources から呼ばれる安全網）— legacy alias
    void finalizeMmcssShutdown() noexcept;
    // ★ ADR-006: Floating-point execution environment の初期化（スレッド起動時1回のみ）
    //   現在: FTZ + DAZ（デノーマル演算の高性能化）
    //   将来拡張: MXCSR RoundMode, ExceptionMask, FENV 全体をここで管理
    //   設計条件: オーディオスレッドでは外部ライブラリ（MKL/IPP/VML等）が MXCSR を書き換えないこと
    void ensureThreadFloatingPointEnvironment() noexcept;
    void shutdownWorkerThread();

    // ★ [work63] Audio Thread 優先度モード設定／解除
    void setAudioThreadPriorityMode(bool useMmcss);
    [[nodiscard]] bool isAudioThreadPriorityMmcss() const noexcept;
    void revertThreadPriority() noexcept;

    enum class EngineLifecycleState : int
    {
        Unprepared = 0,
        Preparing,
        Prepared,
        Releasing,
        Destroyed
    };

    enum class ShutdownPhase : int
    {
        Running = 0,
        StopAcceptingWork,
        StopAudio,
        StopWorkers,
        ForceEpochAdvance,
        DrainRetire,
        Destroy
    };

    static const char* shutdownPhaseToString(ShutdownPhase phase) noexcept
    {
        switch (phase)
        {
            case ShutdownPhase::Running: return "RUNNING";
            case ShutdownPhase::StopAcceptingWork: return "STOP_ACCEPTING_WORK";
            case ShutdownPhase::StopAudio: return "STOP_AUDIO";
            case ShutdownPhase::StopWorkers: return "STOP_WORKERS";
            case ShutdownPhase::ForceEpochAdvance: return "FORCE_EPOCH_ADVANCE";
            case ShutdownPhase::DrainRetire: return "DRAIN_RETIRE";
            case ShutdownPhase::Destroy: return "DESTROY";
        }
        return "UNKNOWN";
    }

    void setShutdownPhase(ShutdownPhase nextPhase, const char* origin) noexcept
    {
        // acq_rel: 取得側 acquire で前フェーズの操作を観測し、
        //          解放側 release で新フェーズを全スレッドに公開。
        const ShutdownPhase previous = exchangeAtomic(shutdownPhase, nextPhase, std::memory_order_acq_rel);
        if (previous == nextPhase)
            return;

        const juce::String log = "[DIAG] shutdown phase: "
            + juce::String(shutdownPhaseToString(previous))
            + " -> "
            + juce::String(shutdownPhaseToString(nextPhase))
            + " at "
            + juce::String(origin != nullptr ? origin : "unknown");
        DBG(log);
        juce::Logger::writeToLog(log);
    }

    // Worker thread for rebuilds
    void rebuildThreadLoop();
    void stopRebuildThread();
    // ★ D167-3: reconfigure pass — JUCE reconfigure（device switch / SR・BS 変更 / 再列挙）で
    //   呼ばれる releaseResources から terminal pipeline を分離した軽量 pass。
    //   closeAdmission / transitionTo(terminal) / requestShutdown / joinProducers / drain /
    //   shutdown trace / rebuild thread 停止 / DSP retire / world clear は一切実行しない
    //   （admission Open 維持 — INV-LIFE-9 不変）。lifecycleState は Prepared のまま。
    void releaseResourcesForReconfigure() noexcept;
    std::thread rebuildThread;
    std::mutex rebuildMutex;

    // ★ WORK113 変更2 (DIAG): 診断 rebuild の同期と状態（Message Thread / CoordinatorLoop 専用）。
    std::timed_mutex diagPhaseMutex_;
    std::atomic<std::uint64_t> coordinatorPhaseTick_ { 0 };
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS || defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    // ★ C09S-7 段階10 RB-52（設計 §2.10）: runCoordinatorPhase 1 回の最大実行時間。
    //   診断ガードの内側だけに置く（製品 Release では宣言ごと存在しない）。
    //   測定点は関数の入口と出口であり、worker の取得（T_fetch）は含まない。
    //   ★ CONVOPEQ_C09S7_ROLLBACK_TEST は AudioEngineHarness にだけ定義される。
    //     製品ターゲットでは両方とも未定義であり、この atomic は存在しない（RB-31）。
    std::atomic<std::uint64_t> coordinatorPhaseMaxUs_ { 0 };
    [[nodiscard]] std::uint64_t coordinatorPhaseMaxUs() const noexcept
    {
        return convo::consumeAtomic(coordinatorPhaseMaxUs_, std::memory_order_acquire);
    }
    void resetCoordinatorPhaseMaxUs() noexcept
    {
        convo::publishAtomic(coordinatorPhaseMaxUs_, std::uint64_t{0}, std::memory_order_release);
    }
#endif
    std::atomic<std::uint64_t> rebuildWorkerActivitySeq_ { 0 };
    std::atomic<bool> rebuildWorkerBusy_ { false };
    std::atomic<std::uint64_t> pendingStructuralAdmission_ { 0 };
    std::atomic<std::uint32_t> nextAdmissionSeq_ { 1 };
    std::atomic<bool> ticketSeqExhausted_ { false };
    std::atomic<std::uint64_t> diagWindowEpoch_ { 0 };
    std::atomic<bool> diagWindowEpochExhausted_ { false };
    std::atomic<bool> diagWindowActive_ { false };
    std::atomic<std::uint32_t> diagBudgetLogCount_ { 0 };
    // ★ STG-11-D15-1: OwnerChannel producer serialization (NonRT only).
    //   OwnerChannel is SPSC by design ("Single Producer"), but three NonRT threads
    //   reach worldAuthority_.ownerChannel().enqueue through the single facade
    //   enqueueRuntimePublicationFireAndForget: Message thread (prepare/release/
    //   timer idle publish), RebuildThread (trySubmitImpl), CoordinatorLoop worker
    //   (deferred resubmit). Without serialization, two producers in enqueue()
    //   on the same free slot race on Slot::key (non-atomic) and lose an owner
    //   (leak) or commit a key/owner mismatch (wrong world). This mutex makes the
    //   channel observe a single logical producer, so the SPSC contract stays
    //   valid. RT / audio thread never touches this mutex: the facade is NonRT-only
    //   (ASSERT_NON_RT_THREAD at its entry), the consumer take() stays lock-free,
    //   and shutdown drain runs with producers quiescent.
    std::mutex ownerChannelProducerMutex_;
    // ★ Issue #328 候補1A: Non-RT Producer 直列化 (PublishProducerLease)。
    //   Identity 採番 (build) から Enqueue 完了/失敗時 rollback までを保護する。
    //   Receipt 待機前に解放する。Audio/RT スレッドは取得しない。
    //   Declaration order: dspHandleRuntime_ / pendingPublishPins_ / worldAuthority_ /
    //   runtimeOrchestrator_ より前に置き、逆順破棄で本 mutex が後に残るようにする。
    //   ★ 暫定受容する順序と残存制約: Timer は Pin 取得後に Producer Lease を待ち、
    //     別 Producer は Lease 保持中に TX 取得を待ち、TX 保持者が Pin drain を待つ
    //     有界な順序逆転は依然として起こり得る（今回の Lease では解消しない）。
    //     kPinDrainTimeoutMs = 50 は待機期限の設定値であり、処理全体の実時間最大
    //     ブロック時間が 50ms である保証ではない。
    std::mutex publicationProducerMutex_;
    std::atomic<std::uint64_t> publicationProducerLeaseCounter_ { 0 };
    // ★ Issue #328 候補1A 是正 (LINT-AE-011): TLS を使わない Producer Lease 所有者管理。
    //   - publicationProducerLeaseOwnerThread_: この Engine の Lease を保持するスレッド ID。
    //     acquire では mutex 保持下で設定、release では owner clear → mutex unlock の順。
    //   - 再入防止レジストリ: 従来の TLS 方式は「同一スレッドで任意の Engine の Lease を
    //     ネスト取得できない」契約だった。この契約を変えないため、プロセス共有レジストリで
    //     任意 Engine の Lease を保持中のスレッド ID を管理する（1 スレッド最大 1 Lease）。
    std::atomic<std::thread::id> publicationProducerLeaseOwnerThread_ { std::thread::id{} };

    struct PublishProducerLeaseThreadRegistry
    {
        std::mutex mutex;
        std::vector<std::thread::id> activeThreads;
    };

    [[nodiscard]] static PublishProducerLeaseThreadRegistry& publishProducerLeaseThreadRegistry() noexcept
    {
        static PublishProducerLeaseThreadRegistry registry;
        return registry;
    }

    [[nodiscard]] static bool registerPublishProducerLeaseThread(const std::thread::id& tid) noexcept
    {
        try
        {
            auto& registry = publishProducerLeaseThreadRegistry();
            std::lock_guard<std::mutex> lock(registry.mutex);
            for (const auto& active : registry.activeThreads)
                if (active == tid)
                    return false;
            registry.activeThreads.push_back(tid);
            return true;
        }
        catch (...)
        {
            return false;
        }
    }

    static void unregisterPublishProducerLeaseThread(const std::thread::id& tid) noexcept
    {
        try
        {
            auto& registry = publishProducerLeaseThreadRegistry();
            std::lock_guard<std::mutex> lock(registry.mutex);
            for (auto it = registry.activeThreads.begin(); it != registry.activeThreads.end(); ++it)
            {
                if (*it == tid)
                {
                    registry.activeThreads.erase(it);
                    return;
                }
            }
        }
        catch (...)
        {
        }
    }

    [[nodiscard]] static bool isPublishProducerLeaseThreadRegistered(const std::thread::id& tid) noexcept
    {
        try
        {
            auto& registry = publishProducerLeaseThreadRegistry();
            std::lock_guard<std::mutex> lock(registry.mutex);
            for (const auto& active : registry.activeThreads)
                if (active == tid)
                    return true;
        }
        catch (...)
        {
        }
        return false;
    }
    std::condition_variable rebuildCV;
    std::atomic<bool> rebuildThreadShouldExit { false };
    std::atomic<bool> rebuildThreadIsRunning { false };
    // ★ R8 (P1): published true only AFTER rebuildThread.join() returns.
    //   rebuildThreadShouldExit is published BEFORE join(), so it does not prove the thread
    //   has stopped - the RebuildThread may still be inside processDeferredAdmission().
    //   Only this flag may gate the C1 synchronous clear (see requestDeferredClear()).
    std::atomic<bool> rebuildThreadStopped { false };
    // ★ R8 (P1): ownership token of the running RebuildThread (0 = none). Published by
    //   rebuildThreadLoop() on entry and cleared on exit; compared against
    //   acquireUniqueThreadId() by isRebuildThread().
    std::atomic<std::uint64_t> rebuildThreadToken_ { 0 };
    std::atomic<ShutdownPhase> shutdownPhase { ShutdownPhase::Running };
    std::atomic<EngineLifecycleState> lifecycleState { EngineLifecycleState::Unprepared };
    // ★ D167-2: terminal-release intent（requestTerminalRelease が writer・releaseResources の
    //   terminal branch が唯一の consumer — consume-once）。NonRT Message Thread 専用。
    std::atomic<bool> terminalReleaseRequested_ { false };
    bool hasPendingTask = false;
    // ★ 監査指摘 (work88): Recovery Intent を Builder Work Queue に投入したことを rebuild
    //   スレッドへ通知するフラグ（hasPendingTask と同じ rebuildMutex で保護）。
    //   RecoveryIntentHandler → submitRecoveryIntent が set + notify、rebuild スレッドが
    //   Recovery 処理開始時にクリアする。これがないとアイドル時に Recovery が処理されない
    //   （配線漏れ解消）。
    bool recoveryPending = false;
    // ★ ISR Builder/Coordinator 分離: CoordinatorLoop が deferred publish を RebuildThread へ
    //   ハンドオフするためのイベント駆動フラグ。hasPendingTask と同じ rebuildMutex で保護する
    //   （atomic にはしない）。CoordinatorLoop が 1ms tick ごとに set + notify_one、RebuildThread が
    //   起床時にクリアし、processDeferredAdmission()（peek → evaluateDeferred →
    //   consume/discard → releaseSlot → submitPublishRequest）を実行する。
    //   predicate に hasDeferredRequest() を直接入れないことで、Deferred 継続中のビジーループを防ぐ。
    bool publishRetryReady = false;
    // ★ F6-5: deferred wake watchdog — CoordinatorLoop thread 専用（single-owner、atomic 不要）。
    //   現行 P1（coordinator poll）は毎 tick publishRetryReady を立てていたが、F6 では
    //   fade-complete wake（P3）が正常経路、本カウンタ到達時のみ発火する poll が lost-wake
    //   自己修復（watchdog）となる。周期は fallback tuning 値であり設計契約ではない（F5-6:
    //   「100ms が仕様」として固定しない。named constant として実装者が調整可能）。
    static constexpr std::uint32_t kDeferredWakeWatchdogTicks = 100;  // ~100ms @1ms tick（tunable fallback）
    std::uint32_t coordinatorDeferredWatchdogTicks_ = 0;
    // D135-8: Recovery crossfade-timeout wake provenance.
    // This is provenance only; it is not part of the rebuildCV wake predicate.
    std::atomic<bool> recoveryRetryReady { false };
    // ★ D101-24 Step 1: production-owned delayed intent scheduler (AudioEngine owns, RetryScheduler non-owning back-ptr)
    std::unique_ptr<RetryScheduler> retryScheduler_;

    struct RebuildTask {
        DSPCore* currentDSP = nullptr;
        convo::BuildInput buildInput {};
        ConvolverProcessor::BuildSnapshot convolverBuildSnapshot {};
        convo::RuntimeBuildSnapshot runtimeBuildSnapshot {};
        convo::BuildAnalysis buildAnalysis {};       // ★ v14.0
        convo::OversamplingResult oversamplingResult {}; // ★ v14.38
        convo::BuildDiagnostics buildDiagnostics {};     // ★ v14.37
        int generation = 0;
    };
    RebuildTask pendingTask;
    RebuildTask lastQueuedTaskSignature;

    // ★ WORK113 変更2 (DIAG): 診断専用スロット（rebuildMutex 下）。通常要求は触れない。
    RebuildTask pendingDiagTask;
    bool hasPendingDiagTask = false;

    // --- Adaptiveノイズシェイパー学習用メンバー ---
    struct AdaptiveCoeffBankSlot
    {
        double sampleRateHz = 0.0;
        CoeffSet coeffSetA {};
        CoeffSet coeffSetB {};
        std::atomic<int> activeIndex { 0 };   // 0 = A, 1 = B
        std::atomic<uint32_t> generation { 1u };
        convo::NoiseShaperLearnerState state {};
        mutable std::mutex stateMutex;   // ★ BUG-1: const getter からも lock する
        std::atomic<bool> writeLock { false };  // CAS用書き込みロック
    };

    LockFreeRingBuffer<AudioBlock, 4096> audioCaptureQueue;
    // ★ 計測ログ追加: XRUN リングバッファ（Audio Thread write, Timer Thread read）
    static constexpr size_t kXRunBufferCapacity = 64;
    LockFreeRingBuffer<XRunEvent, kXRunBufferCapacity> xRunBuffer;
    // ★ work60: DiagEvent リングバッファ（Audio Thread write, Timer Thread read）
    LockFreeRingBuffer<DiagEvent, DiagRuntimeLimits::BufferCapacity> diagBuffer;

    // ★ B-2 (2026-11-01): 診断 sink（非所有バンドル）。バッファ本体は diagBuffer 等が所有する。
    //   DSPCore へは prepare（NonRT）で attach し、teardown と破棄時に detach する。
    DiagSink diagSink_ {};
    [[nodiscard]] DiagSink& diagnosticsSink() noexcept { return diagSink_; }
    [[nodiscard]] const DiagSink& diagnosticsSink() const noexcept { return diagSink_; }
    // ★ B-2: owner 識別子はエンジン生成時に一度だけ採番する（0 は未束縛の予約値）。
    [[nodiscard]] std::uint64_t diagnosticsEngineId() const noexcept { return engineInstanceId_; }
    std::unique_ptr<NoiseShaperLearner> noiseShaperLearner;
    // [work37 Phase 9.44] LearnerRollback — 最終安定 Learner 状態のスナップショット
    struct LearnerStateSnapshot {
        convo::NoiseShaperLearnerState state;
        // ★ C09S-7 (2026-12-06): rollback の 4 要素（設計 §7.1）。
        //   素の整数で持ち、照合時に RollbackSessionKey へ詰め替える
        //   （AudioEngine.h の include を増やさない）。
        std::uint64_t sessionId{0};
        int sampleRateHz{0};
        int bitDepth{0};
        int adaptiveCoeffBankIndex{0};
        uint64_t timestampUs{0};
        uint64_t publicationSequence{0};
        bool isValid{false};
    };
    LearnerStateSnapshot lastKnownGoodNoiseShaper_;
    // ★ C09S-7: lastKnownGoodNoiseShaper_ だけを保護する。
    //   他のメンバーをこの mutex の内側で触らない（設計 §7.1）。
    //   ★ 段階10: publishHealthySnapshot は本 mutex を線形化点として使い、
    //     その内側で epoch の読み直し・worker ID の照合・isValid の決定・書き込みを
    //     すべて行う（設計 §3.9.3 の契約 2）。
    mutable std::mutex learnerSnapshotMutex_;
    // ★ C09S-7: 不一致ログの頻度制限（設計 §8）。learnerSnapshotMutex_ の下で読み書き。
    std::uint64_t learnerRollbackLoggedGeneration_{0};
    convo::RollbackMatchResult learnerRollbackLoggedReason_{convo::RollbackMatchResult::Match};

    // ★ 段階10 (設計 §3.9.3 契約 1): 停止の世代。shutdown ごとに +1 する。
    //   0 は「shutdown が一度も起きていない」。巻き戻さない。
    std::atomic<std::uint64_t> healthySnapshotEpoch_{0};

    // ★ 段階10 r2（是正 #1）: worker の ID は atomic で持つ。
    //   ★ r1 は非 atomic の WorkerId を learnerSnapshotMutex_ の下で読み書きし、
    //     shutdown 側は snapshotShutdownMutex_ の下で触っていた。**異なる mutex は
    //     相互排他にならない**ため Data Race だった（独立検証の指摘 1）。
    //   0 は無効（未起動・起動失敗・停止済み）。値は supervisor が単調増加で払い出し、
    //   再利用しない。したがって shutdown・再起動・worker 交換の後も、古い ID が
    //   新しい worker の要求を許可することはない。
    //   ★ 読み書きは convo::consumeAtomic / publishAtomic だけを使う
    //     （直接の .load() / .store() は audioengine-lint の検査対象）。
    std::atomic<std::uint64_t> healthySnapshotWorkerId_{0};

    // ★ 段階10 (設計 §2.5.5): pipeline は atomic shared_ptr。
    //   Healthy 通知の入口（CoordinatorLoop）の load と shutdown の exchange が
    //   同じ shared_ptr オブジェクトへ並行アクセスしないようにする。
    std::atomic<std::shared_ptr<convo::isr::HealthySnapshotPipeline>> healthySnapshotPipeline_{nullptr};

    // ★ 段階10 (設計 §2.5.6): shutdown の状態機械と直列化。
    std::atomic<SnapshotPipelineState> snapshotPipelineState_{SnapshotPipelineState::NotStarted};
    mutable std::mutex snapshotShutdownMutex_;

    // ★ C09S-7 段階10 (設計 §3.4.2 (a)): onPublishCommitted が観測した commit の
    //   最後の sequence。enqueue の成功では動かない（commit の事実だけを記録する）。
    //   commitRuntimePublication は receipt 待ちの後にこの値で commitConfirmed を決める。
    //   ★ orchestrator のアクセサを inline 関数から呼ばない理由: AudioEngine.h は
    //     RuntimePublicationOrchestrator を前方宣言でしか持たないため。
    std::atomic<convo::isr::PublicationSequenceId> lastCommitObservedSequence_{0};


    // ★ C09S-7: LearnerStateSnapshot の 4 要素を照合型へ詰め替える（設計 §5.3.1）。
    [[nodiscard]] static convo::RollbackSessionKey toRollbackSessionKey(
        const LearnerStateSnapshot& snapshot) noexcept;
    ThreadAffinityManager affinityManager;
    bool hasHeterogeneousCores_ = false; // ★ [work64] P/E混在フラグ（initialize時に設定）
    std::array<AdaptiveCoeffBankSlot, kAdaptiveNoiseShaperSampleRateBankCount * kAdaptiveBitDepthCount * kLearningModeCount> adaptiveCoeffBanks {};
    std::atomic<int> currentAdaptiveCoeffBankIndex { 1 };
    std::mutex adaptiveAutosaveCallbackMutex;
    std::function<void()> adaptiveAutosaveCallback;

    // [PR-3] Old pending commit slot removed. Orchestrator handles deferred commits.

    static int resolveAdaptiveCoeffBankIndex(double sampleRate) noexcept;
    static int getAdaptiveBitDepthIndex(int bitDepth) noexcept;
    AdaptiveCoeffBankSlot& getAdaptiveCoeffBankForIndex(int bankIndex) noexcept;
    [[nodiscard]] const AdaptiveCoeffBankSlot& getAdaptiveCoeffBankForIndex(int bankIndex) const noexcept;
    void selectAdaptiveCoeffBankForCurrentSettings() noexcept;
    void storeLearnedCoeffsToBank(int bankIndex, const double* coeffs);

    static constexpr uint32_t rebuildReasonMask(RebuildReason reason) noexcept
    {
        return static_cast<uint32_t>(reason);
    }

    [[nodiscard]] bool hasRebuildReason(RebuildReason reason) const noexcept
    {
        // acquire: setRebuildReason の acq_rel release-side と HB し、最新の flags を観測。
        const uint32_t flags = convo::consumeAtomic(rebuildReasonFlags_, std::memory_order_acquire);
        return (flags & rebuildReasonMask(reason)) != 0u;
    }

    bool setRebuildReason(RebuildReason reason) noexcept
    {
        // acq_rel: 取得側 acquire で直前の clearRebuildReason を観測し、
        //          解放側 release で新 flag を hasRebuildReason の acquire に公開。
        const uint32_t oldFlags = convo::fetchOrAtomic(rebuildReasonFlags_, rebuildReasonMask(reason), std::memory_order_acq_rel);
        return (oldFlags & rebuildReasonMask(reason)) == 0u;
    }

    bool clearRebuildReason(RebuildReason reason) noexcept
    {
        // acq_rel: 取得側 acquire で直前の setRebuildReason を観測し、
        //          解放側 release でクリア後の状態を hasRebuildReason acquire に公開。
        const uint32_t oldFlags = convo::fetchAndAtomic(rebuildReasonFlags_, static_cast<uint32_t>(~rebuildReasonMask(reason)), std::memory_order_acq_rel);
        return (oldFlags & rebuildReasonMask(reason)) != 0u;
    }

    [[nodiscard]] uint64_t nextRebuildTelemetryIntentId() noexcept
    {
        return convo::fetchAddAtomic(rtAuxMutable_.rebuildTelemetryNextIntentId, static_cast<uint64_t>(1), std::memory_order_acq_rel);
    }

    enum class RebuildTelemetryEvent : uint8_t
    {
        Requested,
        Merged,
        Suppressed,
        Deferred,
        ForcedDispatch,
        Dispatched
    };

    // ★ D-5-2 Step 1: 3 telemetry enums extracted to RetrySchedulerTypes.h
    //   (RebuildKind remains in core/RebuildTypes.h; global enums exposed via using-declarations)
    using RebuildTelemetryReason = ::RebuildTelemetryReason;
    using RebuildTelemetryClass = ::RebuildTelemetryClass;
    using RebuildTelemetryPolicy = ::RebuildTelemetryPolicy;

    enum class RebuildTelemetryDecision : uint8_t
    {
        Accepted,
        Suppressed,
        Deferred,
        Dispatched,
        Merged,
        Dropped,
        Released
    };

    static const char* toTelemetryEventString(RebuildTelemetryEvent value) noexcept
    {
        switch (value)
        {
            case RebuildTelemetryEvent::Requested: return "REBUILD_REQUESTED";
            case RebuildTelemetryEvent::Merged: return "REBUILD_MERGED";
            case RebuildTelemetryEvent::Suppressed: return "REBUILD_SUPPRESSED";
            case RebuildTelemetryEvent::Deferred: return "REBUILD_DEFERRED";
            case RebuildTelemetryEvent::ForcedDispatch: return "REBUILD_FORCED_DISPATCH";
            case RebuildTelemetryEvent::Dispatched: return "REBUILD_DISPATCHED";
        }
        return "REBUILD_UNKNOWN";
    }

    static const char* toTelemetryReasonString(RebuildTelemetryReason value) noexcept
    {
        switch (value)
        {
            case RebuildTelemetryReason::ConvolverParamsChanged: return "convolver_params_changed";
            case RebuildTelemetryReason::MixedPhaseIntermediate: return "mixed_phase_intermediate";
            case RebuildTelemetryReason::HashDedup: return "hash_dedup";
            case RebuildTelemetryReason::PreparedIRApplyWindow: return "prepared_ir_apply_window";
            case RebuildTelemetryReason::SnapshotEnqueueFailed: return "snapshot_enqueue_failed";
            case RebuildTelemetryReason::SnapshotEnqueued: return "snapshot_enqueued";
            case RebuildTelemetryReason::RequestRebuildKindEntry: return "requestRebuild_kind_entry";
            case RebuildTelemetryReason::UiEqEditorChangeListener: return "ui_eq_editor_change_listener";
            case RebuildTelemetryReason::PrepareToPlayNonMt: return "prepare_to_play_non_mt";
            case RebuildTelemetryReason::RebuildThreadWarmupRetry: return "rebuild_thread_warmup_retry";
            case RebuildTelemetryReason::ShutdownInProgress: return "shutdown_in_progress";
            case RebuildTelemetryReason::KindFiltered: return "kind_filtered";
            case RebuildTelemetryReason::DelegateRequestRebuildSrBs: return "delegate_requestRebuild_sr_bs";
            case RebuildTelemetryReason::MissingSrBs: return "missing_sr_bs";
            case RebuildTelemetryReason::NonMtTriggerAsync: return "non_mt_trigger_async";
            case RebuildTelemetryReason::NonMtAlreadyPending: return "non_mt_already_pending";
            case RebuildTelemetryReason::AsyncBridgeConsume: return "async_bridge_consume";
            case RebuildTelemetryReason::AsyncBridgeDelegateSrBs: return "async_bridge_delegate_sr_bs";
            case RebuildTelemetryReason::AsyncBridgeMissingSrBs: return "async_bridge_missing_sr_bs";
            case RebuildTelemetryReason::RequestRebuildSrBs: return "requestRebuild_sr_bs";
            case RebuildTelemetryReason::DeferredStructuralWindow: return "deferred_structural_window";
            case RebuildTelemetryReason::TaskQueued: return "task_queued";
            case RebuildTelemetryReason::RecentDuplicate: return "recent_duplicate";
            case RebuildTelemetryReason::PendingDuplicate: return "pending_duplicate";
            case RebuildTelemetryReason::DeferredStructuralDue: return "deferred_structural_due";
            case RebuildTelemetryReason::DeferredStructuralRebuildRequested: return "deferred_structural_rebuild_requested";
            case RebuildTelemetryReason::DeferredFinalizeReady: return "deferred_finalize_ready";
            case RebuildTelemetryReason::DeferredFinalizeRebuildRequested: return "deferred_finalize_rebuild_requested";
            case RebuildTelemetryReason::EnqueueSnapshotCommand: return "enqueue_snapshot_command";
            case RebuildTelemetryReason::SnapshotIntentDebounced: return "snapshot_intent_debounced";
            case RebuildTelemetryReason::SnapshotCommandBufferFull: return "snapshot_command_buffer_full";
            case RebuildTelemetryReason::SnapshotCommandQueued: return "snapshot_command_queued";
            case RebuildTelemetryReason::SnapshotCommandBufferFullNonMt: return "snapshot_command_buffer_full_non_mt";
            case RebuildTelemetryReason::SnapshotCommandQueuedNonMt: return "snapshot_command_queued_non_mt";
            case RebuildTelemetryReason::RetirePressureSevere: return "retire_pressure_severe";
            case RebuildTelemetryReason::SameAsPendingWouldMerge: return "same_as_pending_would_merge";
            case RebuildTelemetryReason::AdmissionClosed: return "admission_closed"; // ★ D167-5
        }
        return "unknown_reason";
    }

    static const char* toTelemetryClassString(RebuildTelemetryClass value) noexcept
    {
        switch (value)
        {
            case RebuildTelemetryClass::NA: return "N/A";
            case RebuildTelemetryClass::Structural: return "Structural";
            case RebuildTelemetryClass::FinalizeAware: return "FinalizeAware";
            case RebuildTelemetryClass::Snapshot: return "Snapshot";
        }
        return "N/A";
    }

    static const char* toTelemetryPolicyString(RebuildTelemetryPolicy value) noexcept
    {
        switch (value)
        {
            case RebuildTelemetryPolicy::NA: return "N/A";
            case RebuildTelemetryPolicy::Replaceable: return "Replaceable";
            case RebuildTelemetryPolicy::MustExecute: return "MustExecute";
        }
        return "N/A";
    }

    static const char* toTelemetryDecisionString(RebuildTelemetryDecision value) noexcept
    {
        switch (value)
        {
            case RebuildTelemetryDecision::Accepted: return "accepted";
            case RebuildTelemetryDecision::Suppressed: return "suppressed";
            case RebuildTelemetryDecision::Deferred: return "deferred";
            case RebuildTelemetryDecision::Dispatched: return "dispatched";
            case RebuildTelemetryDecision::Merged: return "merged";
            case RebuildTelemetryDecision::Dropped: return "dropped";
            case RebuildTelemetryDecision::Released: return "released";
        }
        return "unknown";
    }

    void emitRebuildTelemetry(RebuildTelemetryEvent eventName,
                              uint64_t intentId,
                              RebuildTelemetryReason reason,
                              RebuildTelemetryDecision decision,
                              uint64_t hash = 0,
                              uint64_t fingerprint = 0,
                              RebuildTelemetryClass rebuildClass = RebuildTelemetryClass::NA,
                              RebuildTelemetryPolicy collapsePolicy = RebuildTelemetryPolicy::NA,
                              const char* finalizeState = "N/A",
                              double latencyMs = -1.0) const noexcept
    {
        juce::String log = "[REBUILD_TELEMETRY] event=";
        log += juce::String(toTelemetryEventString(eventName));
        log += " intentId=" + juce::String(static_cast<juce::int64>(intentId));
        log += " reason=" + juce::String(toTelemetryReasonString(reason));
        log += " class=" + juce::String(toTelemetryClassString(rebuildClass));
        log += " policy=" + juce::String(toTelemetryPolicyString(collapsePolicy));
        log += " hash=0x" + juce::String::toHexString(static_cast<juce::int64>(hash));
        log += " fingerprint=0x" + juce::String::toHexString(static_cast<juce::int64>(fingerprint));
        log += " finalizeState=" + juce::String(finalizeState != nullptr ? finalizeState : "N/A");
        log += " decision=" + juce::String(toTelemetryDecisionString(decision));
        if (latencyMs >= 0.0)
            log += " latencyMs=" + juce::String(latencyMs, 3);

        DBG(log);
        juce::Logger::writeToLog(log);
    }

    void submitRebuildIntent(convo::RebuildKind kind,
                             RebuildTelemetryReason reason,
                             RebuildTelemetryClass rebuildClass = RebuildTelemetryClass::NA,
                             RebuildTelemetryPolicy collapsePolicy = RebuildTelemetryPolicy::NA) noexcept;

    struct RebuildAdmissionIntentState
    {
        bool valid = false;
        convo::RebuildKind kind = convo::RebuildKind::None;
        RebuildTelemetryClass rebuildClass = RebuildTelemetryClass::NA;
        RebuildTelemetryPolicy collapsePolicy = RebuildTelemetryPolicy::NA;
        std::uint32_t fingerprintVersion = 1u;
        uint64_t structuralHash = 0;
        uint64_t fingerprint = 0;
        bool deferCategory = false;
        int64_t lastIntentTicks = 0;
    };



    void debugAssertNotAudioThread() const;
    void debugAssertAudioThread() const;

    inline convo::EngineRuntime makeEngineRuntimeState(DSPCore* current,
                                                        DSPCore* next,
                                                        convo::TransitionPolicy policy,
                                                        double fadeTimeSec,
                                                        bool active,
                                                        const RuntimePublishWorld* runtimeWorld) noexcept
    {
        // IR-7 (Chapter 8): State transition precondition validation.
        // NOTE: EngineRuntime is deprecated. Projection values should be sourced
        // from RuntimeSemanticSchema fields (world->routing, world->automation, etc.)
        // instead of this struct. See 3.2.7 for migration plan.
        jassert(current != nullptr); // Current DSP must always be valid at publish time.
        jassert(fadeTimeSec >= 0.0);
        jassert(runtimeWorld != nullptr); // Bootstrap World ensures non-null at first publish (#3.2.5)

        // Safety guard: when runtimeWorld is null (e.g. after releaseResources cleared the
        // published world but before prepareToPlay publishes a new one), produce a minimal
        // EngineRuntime from atomics so caller never dereferences a null world.
        if (runtimeWorld == nullptr)
        {
            convo::EngineRuntime fallback {};
            fallback.current = current;
            fallback.currentRuntimeUuid = (current != nullptr) ? current->runtimeUuid : 0;
            fallback.transition.current = current;
            fallback.transition.next = next;
            fallback.transitionCurrentRuntimeUuid = (current != nullptr) ? current->runtimeUuid : 0;
            fallback.transitionNextRuntimeUuid = (next != nullptr) ? next->runtimeUuid : 0;
            fallback.transition.policy = policy;
            fallback.transition.fadeTimeSec = fadeTimeSec;
            fallback.transition.active = active;
            fallback.latencyDelayOld = consumeAtomic(latencyDelayOld, std::memory_order_acquire);
            fallback.latencyDelayNew = consumeAtomic(latencyDelayNew, std::memory_order_acquire);
            fallback.latencyResetPending = consumeAtomic(latencyResetPending, std::memory_order_acquire);
            fallback.dspCrossfadePending = crossfadeRuntime_.isPending();
            fallback.dspCrossfadeUseDryAsOld = crossfadeRuntime_.useDryAsOld();
            fallback.firstIrDryCrossfadePending = crossfadeRuntime_.isFirstIrDryPending();
            fallback.processingOrder = static_cast<int>(consumeAtomic(currentProcessingOrder, std::memory_order_acquire));
            fallback.eqBypassed = consumeAtomic(eqBypassActive, std::memory_order_acquire);
            fallback.convBypassed = consumeAtomic(convBypassActive, std::memory_order_acquire);
            fallback.softClipEnabled = consumeAtomic(softClipEnabled, std::memory_order_acquire);
            fallback.saturationAmount = consumeAtomic(saturationAmount, std::memory_order_acquire);
            fallback.inputHeadroomGain = consumeAtomic(inputHeadroomGain, std::memory_order_acquire);
            fallback.outputMakeupGain = consumeAtomic(outputMakeupGain, std::memory_order_acquire);
            fallback.convolverInputTrimGain = consumeAtomic(convolverInputTrimGain, std::memory_order_acquire);
            fallback.retireBacklog = 0;
            fallback.deferredResidency = 0;
            fallback.rebuildWorkerRunning = false;
            fallback.adaptiveCoeffBankIndex = -1;
            fallback.adaptiveCoeffGeneration = 0;
            fallback.eqCoeffHash = 0;
            fallback.queuedFadeTimeSec = crossfadeRuntime_.getQueuedFadeTimeSec();
            fallback.dspCrossfadeStartDelayBlocks = crossfadeRuntime_.getStartDelayBlocks();
            fallback.dspCrossfadeDryHoldSamples = crossfadeRuntime_.getDryHoldSamples();
            fallback.dryScaleTarget = crossfadeRuntime_.getDryScaleTarget();
            return fallback;
        }

        // ★ Phase 5 Gate 3: DSP crossfade の実行要求は「この World の transition が
        //   SmoothOnly の fade を要求しているか」で決まる。前の World の値を引き継ぐと、
        //   IR structural rebuild の World が fading を持っても false のままになり、
        //   RT が ramp を Arm しない（Gate 3 の直接原因の一つ）。
        const bool crossfadePending = (policy == convo::TransitionPolicy::SmoothOnly)
            && ((active && next != nullptr)
                || runtimeWorld->overlap.firstIrDryCrossfadePending);
        const bool crossfadeUseDryAsOld = runtimeWorld->overlap.useDryAsOld;
        const bool firstLoadDryPending = runtimeWorld->overlap.firstIrDryCrossfadePending;
        const double queuedFadeTime = runtimeWorld->overlap.fadeTimeSec;
        const int delayOld = runtimeWorld->latency.latencyDelayOld;
        const int delayNew = runtimeWorld->latency.latencyDelayNew;
        const int startDelayBlocks = runtimeWorld->execution.crossfadeStartDelayBlocks;
        const int dryHoldSamples = runtimeWorld->execution.crossfadeDryHoldSamples;
        const bool resetLatencyPending = runtimeWorld->engine.latencyResetPending;
        const double dryScaleTarget = runtimeWorld->overlap.dryScaleTarget;

        // IR-7: Crossfade parameter sanity checks (invariant enforcement).
        jassert(queuedFadeTime >= 0.0);
        jassert(delayOld >= 0 && delayNew >= 0);
        jassert(startDelayBlocks >= 0);
        jassert(dryHoldSamples >= 0);

        convo::EngineRuntime runtime {};
        const auto getRuntimeUuid = [](DSPCore* dsp) noexcept -> std::uint64_t
        {
            return dsp != nullptr ? dsp->runtimeUuid : 0;
        };

        const bool transitionActive = active && next != nullptr;
        DSPCore* fading = transitionActive ? next : nullptr;

        runtime.current = current;
        runtime.currentRuntimeUuid = getRuntimeUuid(current);
        runtime.transition.current = current;
        runtime.transition.next = next;
        runtime.transitionCurrentRuntimeUuid = getRuntimeUuid(current);
        runtime.transitionNextRuntimeUuid = getRuntimeUuid(next);
        runtime.latencyDelayOld = delayOld;
        runtime.latencyDelayNew = delayNew;
        runtime.transition.policy = policy;
        runtime.transition.fadeTimeSec = fadeTimeSec;
        runtime.transition.latencyDeltaSamples = runtime.latencyDelayOld - runtime.latencyDelayNew;
        runtime.transition.active = transitionActive;
        runtime.fading = fading;
        runtime.fadingRuntimeUuid = getRuntimeUuid(fading);
        runtime.latencyResetPending = resetLatencyPending;
        runtime.dspCrossfadePending = crossfadePending;
        runtime.dspCrossfadeUseDryAsOld = crossfadeUseDryAsOld;
        runtime.firstIrDryCrossfadePending = firstLoadDryPending;
        runtime.processingOrder = runtimeWorld->routing.processingOrder;
        runtime.eqBypassed = runtimeWorld->routing.eqBypassed;
        runtime.convBypassed = runtimeWorld->routing.convBypassed;
        runtime.softClipEnabled = runtimeWorld->automation.softClipEnabled;
        runtime.saturationAmount = runtimeWorld->automation.saturationAmount;
        runtime.inputHeadroomGain = runtimeWorld->automation.inputHeadroomGain;
        runtime.outputMakeupGain = runtimeWorld->automation.outputMakeupGain;
        runtime.convolverInputTrimGain = runtimeWorld->automation.convolverInputTrimGain;
        runtime.retireBacklog = runtimeWorld->retire.retireBacklog;
        runtime.deferredResidency = runtimeWorld->retire.deferredResidency;
        runtime.rebuildWorkerRunning = runtimeWorld->affinity.rebuildWorkerRunning;
        runtime.adaptiveCoeffBankIndex = runtimeWorld->coefficient.adaptiveCoeffBankIndex;
        runtime.adaptiveCoeffGeneration = runtimeWorld->coefficient.adaptiveCoeffGeneration;
        runtime.eqCoeffHash = runtimeWorld->coefficient.eqCoeffHash;
        runtime.queuedFadeTimeSec = queuedFadeTime;
        runtime.dspCrossfadeStartDelayBlocks = startDelayBlocks;
        runtime.dspCrossfadeDryHoldSamples = dryHoldSamples;
        runtime.dryScaleTarget = dryScaleTarget;
        return runtime;
    }

    [[nodiscard]] inline CrossfadePreparedSnapshot consumeCrossfadePreparedSnapshot() const noexcept
    {
        // acquire: publishCrossfadePreparedSnapshot の release と HB し、
        //          最新のクロスフェードスナップショットスロットを取得。
        const int slot = static_cast<int>(convo::consumeAtomic(crossfadePreparedSnapshotIndex_, std::memory_order_acquire) & 1u);
        return crossfadePreparedSnapshots_[slot];
    }

    inline void publishCrossfadePreparedSnapshot(const CrossfadePreparedSnapshot& snapshot) noexcept
    {
        // acquire: 現スロットの読み出しは直前の公開を観測。
        const int currentSlot = convo::consumeAtomic(crossfadePreparedSnapshotIndex_, std::memory_order_acquire) & 1;
        const int nextSlot = currentSlot ^ 1;
        crossfadePreparedSnapshots_[nextSlot] = snapshot;
        // release: 新スロット書き込み完了を consumeCrossfadePreparedSnapshot の acquire に公開。
        convo::publishAtomic(crossfadePreparedSnapshotIndex_, nextSlot, std::memory_order_release);
    }

    inline void refreshCrossfadePreparedSnapshotFromAtomics() noexcept
    {
        // ★ CrossfadeRuntime 経由で crossfade 状態を読み取る
        //   latency 系フィールドは AudioEngine 直下の atomic から読み取る
        const CrossfadePreparedSnapshot snapshot {
            .pending = crossfadeRuntime_.isPending(),
            .useDryAsOld = crossfadeRuntime_.useDryAsOld(),
            .firstIrDryCrossfadePending = crossfadeRuntime_.isFirstIrDryPending(),
            .fadeTimeSec = crossfadeRuntime_.getQueuedFadeTimeSec(),
            .latencyDelayOld = consumeAtomic(latencyDelayOld),
            .latencyDelayNew = consumeAtomic(latencyDelayNew),
            .startDelayBlocks = crossfadeRuntime_.getStartDelayBlocks(),
            .dryHoldSamples = crossfadeRuntime_.getDryHoldSamples(),
            .latencyResetPending = consumeAtomic(latencyResetPending),
            .dryScaleTarget = crossfadeRuntime_.getDryScaleTarget()
        };

        publishCrossfadePreparedSnapshot(snapshot);
    }

    // ★ A-4: Idle world publish 統一関数
    //   責務は publishWorld のみ。setDryHoldSamples/resfreshSnapshot は含まない。
    //   currentAfterFade: 呼び出し側で解決して渡す
    //   idlePolicy: 呼び出し側で明示指定（SmoothOnly / HardReset）
    //   Returns: true=publish 実行, false=shutdown guard または nullptr で skip
    [[nodiscard]] bool publishIdleWorldOnly(
        AudioEngine::DSPCore* currentAfterFade,
        convo::TransitionPolicy idlePolicy) noexcept;

    // ★ SR-03 (SG-1 案A / SR03-C1): latencyDelayOld/New の唯一 publish 関口（publish 権威収束）。
    //   契約: 入力域は RT 消費前提条件ではなく publish 時点で保証する（RT 側 clamp 禁止）。
    //     cap = (latencyBufSize > 0) ? latencyBufSize - 1 : 0
    //     published = jlimit(0, cap, raw)
    //     latencyBufSize == 0（未確保）は (0,0) 固定 ＝ 明示的安全契約。
    //     oldDelay / newDelay は独立に超過判定し、超過値ごとに latencyDelayClampCount_ 1 増 + NonRT ログ。
    //   线程契约: NonRT のみ（initialize / prepareToPlay / rollbackPrepareFailure の現 3 caller・
    //     MessageThread・audio 停止域）。違反caller追加 = 契約STOP。
    //   ★ 区別（ゲート凍結留保）: 「現 live で安全」（全 caller (0,0)・RT の readOld/readNew は
    //   wrapIdx でリング内に閉じる）と「将来の実遅延配線でも安全」（本 clamp 契約によってのみ成立）
    //   は別命題。RT 側 wrapIdx / runLatencyAlignedCrossfadeMixLoop は不動（F1 を RT へ逃がさない）。
    inline void publishLatencyDelayAtomics(int oldDelay,
                                           int newDelay) noexcept
    {
        const int cap = (latencyBufSize > 0) ? latencyBufSize - 1 : 0;

        const int pubOld = juce::jlimit(0, cap, oldDelay);
        const int pubNew = juce::jlimit(0, cap, newDelay);

        if (pubOld != oldDelay)
        {
            convo::fetchAddAtomic(latencyDelayClampCount_, static_cast<uint64_t>(1), std::memory_order_acq_rel);
            juce::Logger::writeToLog("[SR03] publishLatencyDelayAtomics: oldDelay clamped raw="
                                     + juce::String(oldDelay) + " cap=" + juce::String(cap));
        }
        if (pubNew != newDelay)
        {
            convo::fetchAddAtomic(latencyDelayClampCount_, static_cast<uint64_t>(1), std::memory_order_acq_rel);
            juce::Logger::writeToLog("[SR03] publishLatencyDelayAtomics: newDelay clamped raw="
                                     + juce::String(newDelay) + " cap=" + juce::String(cap));
        }

        convo::publishAtomic(latencyDelayOld, pubOld, std::memory_order_release); // release: audio thread の latency read と HB
        convo::publishAtomic(latencyDelayNew, pubNew, std::memory_order_release); // release: audio thread の latency read と HB
    }

    inline void resetLatencyDelayRtState() noexcept
    {
    }

    // getRetireRouter: RCUReader 生成用の IReaderEpochProvider を返す。
    // 戻り値は抽象インターフェース（IReaderEpochProvider）であり、具象型 ISRRetireRouter には依存しない。
    // これにより将来 RetireRouter の差し替え時に影響範囲を Reader 生成箇所のみに限定できる。
    // 注意: このメソッドが返すポインタの寿命は AudioEngine 全体の寿命と一致する。
    // AudioEngine より長生きする RCUReader を生成してはならない。
#if CONVOPEQ_ENABLE_TEST_HOOKS
    // ★ V-11 verification seam (compiled only when CONVOPEQ_ENABLE_TEST_HOOKS=1).
    //   getNextAudioBlock invokes it right after the RCU reader guard is established and
    //   BEFORE the published-world pointer is obtained, so a test can observe the world
    //   lifetime predicate with the real audio guard held. Lock-free (function pointer +
    //   context, both atomic): the audio thread never allocates or takes a lock here.
    using AudioBlockTestHookFn = void (*)(void*);
    std::atomic<AudioBlockTestHookFn> audioBlockTestHook { nullptr };
    std::atomic<void*> audioBlockTestHookCtx { nullptr };
    // ★ Issue #314: idle publish の build 直前に呼ばれる test-only hook。
    //   path = 1: helper（publishIdleWorldForDeferredNonRt）。
    using IdlePublishBeforeBuildHookFn = void (*)(void*, int);
    std::atomic<IdlePublishBeforeBuildHookFn> idlePublishBeforeBuildHook { nullptr };
    std::atomic<void*> idlePublishBeforeBuildHookCtx { nullptr };
    using PublishProducerLeaseHookFn = void (*)(void*, int);
    std::atomic<PublishProducerLeaseHookFn> publishProducerLeaseHookForTest { nullptr };
    std::atomic<void*> publishProducerLeaseHookCtxForTest { nullptr };
    std::atomic<PublishReceiptObserverFn> publishReceiptObserverForTest { nullptr };
    std::atomic<void*> publishReceiptObserverCtxForTest { nullptr };
    std::atomic<std::uint64_t> staleIdleBasisRejectCount_ { 0 };
    std::atomic<std::uint64_t> idleCurrentMismatchRejectCount_ { 0 };
#endif

    inline void invokePublishProducerLeaseHookForTest(int phase) noexcept
    {
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
        if (auto* fn = convo::consumeAtomic(publishProducerLeaseHookForTest,
                                            std::memory_order_acquire))
        {
            void* const ctx = convo::consumeAtomic(publishProducerLeaseHookCtxForTest,
                                                   std::memory_order_acquire);
            fn(ctx, phase);
        }
#else
        juce::ignoreUnused(phase);
#endif
    }
    [[nodiscard]] convo::IReaderEpochProvider& getRetireRouter() noexcept
    {
        jassert(m_retireRouter != nullptr);
        return *m_retireRouter;
    }

    // [P3-R21] Audio callback observe view — 単一入口
    [[nodiscard]] inline auto readAudioRuntimeView() noexcept {
        const convo::RuntimeReaderContext audioCtx{ audioThreadRcuReader, convo::ObserveChannel::Audio };
        return makeRuntimeReadHandle(audioCtx);
    }

    [[nodiscard]] inline RuntimeReadHandle makeRuntimeReadHandle(
        const convo::RuntimeReaderContext& ctx) noexcept
    {
        switch (ctx.channel)
        {
        case convo::ObserveChannel::Audio:
            debugAssertAudioThread();
            break;
        case convo::ObserveChannel::Message:
        case convo::ObserveChannel::Publication:
            debugAssertNotAudioThread();
            break;
        default:
            // Worker: the dedicated thread role is not implemented yet, but the worker
            // is never the audio thread. RES2-18: assert the invariant that holds today
            // (debug builds only; jassert compiles out in Release).
            debugAssertNotAudioThread();
            break;
        }

        // ★ R-13 (reader memory safety): enter the reader BEFORE the first world load.
        //   The epoch captured at enter bounds every retirement this scope can observe;
        //   loading first leaves the load→deref window unregistered (the exact window
        //   ScopedEpochReader documents). Fail-closed: no world pointer is exposed when
        //   the guard could not be established.
        auto observed = m_coordinator.observeCurrentRuntime(ctx.reader, ctx.tagId);
        const bool readerProtected = observed.guard.rootEnterSucceeded();

        const auto readToken = worldAuthority_.acquireReadToken();
        const auto* world = readerProtected
            ? worldAuthority_.consumeWorldHandle(readToken)
            : nullptr;
        if (world != nullptr)
        {
            const int slot = juce::jlimit(0, convo::kObserveChannelCount - 1,
                                          static_cast<int>(ctx.channel));

            const auto currentGeneration = world->generation;
            const auto currentSequence = world->publication.sequenceId;
            const auto previousGeneration = consumeAtomic(observeLastSeenGeneration_[slot], std::memory_order_acquire);
            const auto previousSequence = consumeAtomic(observeLastSeenSequenceId_[slot], std::memory_order_acquire);

            const bool generationBackward = (previousGeneration != 0 && currentGeneration < previousGeneration);
            const bool sequenceBackward = (previousSequence != 0 && currentSequence < previousSequence);

            if (generationBackward || sequenceBackward)
            {
                fetchAddAtomic(observeMonotonicViolationCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
                publishAtomic(observeMonotonicRollbackRequested_, true, std::memory_order_release);
            }

            if (currentGeneration > previousGeneration)
                publishAtomic(observeLastSeenGeneration_[slot], currentGeneration, std::memory_order_release);
            if (currentSequence > previousSequence)
                publishAtomic(observeLastSeenSequenceId_[slot], currentSequence, std::memory_order_release);

            auto updateMinMetric = [](std::atomic<std::uint64_t>& dst, std::uint64_t value) noexcept
            {
                auto observed = convo::consumeAtomic(dst, std::memory_order_acquire);
                while ((observed == 0 || value < observed)
                       && !convo::compareExchangeAtomic(dst,
                                                        observed,
                                                        value,
                                                        std::memory_order_acq_rel,
                                                        std::memory_order_acquire))
                {
                }
            };

            auto updateMaxMetric = [](std::atomic<std::uint64_t>& dst, std::uint64_t value) noexcept
            {
                auto observed = convo::consumeAtomic(dst, std::memory_order_acquire);
                while (value > observed
                       && !convo::compareExchangeAtomic(dst,
                                                        observed,
                                                        value,
                                                        std::memory_order_acq_rel,
                                                        std::memory_order_acquire))
                {
                }
            };

            updateMinMetric(oldestObservedGeneration_, currentGeneration);
            updateMaxMetric(youngestObservedGeneration_, currentGeneration);
        }

        return RuntimeReadHandle {
            std::move(observed),
            world
        };
    }

    [[nodiscard]] static inline CrossfadePreparedSnapshot makeCrossfadePreparedSnapshotFromWorld(const RuntimePublishWorld& world) noexcept
    {
        CrossfadePreparedSnapshot snapshot {};
        snapshot.pending = world.engine.dspCrossfadePending;
        snapshot.useDryAsOld = world.overlap.useDryAsOld;
        snapshot.firstIrDryCrossfadePending = world.overlap.firstIrDryCrossfadePending;
        snapshot.fadeTimeSec = world.overlap.fadeTimeSec;
        snapshot.latencyDelayOld = world.latency.latencyDelayOld;
        snapshot.latencyDelayNew = world.latency.latencyDelayNew;
        snapshot.startDelayBlocks = world.execution.crossfadeStartDelayBlocks;
        snapshot.dryHoldSamples = world.execution.crossfadeDryHoldSamples;
        snapshot.latencyResetPending = world.engine.latencyResetPending;
        snapshot.dryScaleTarget = world.overlap.dryScaleTarget;
        return snapshot;
    }

    [[nodiscard]] static inline const RuntimePublishWorld* getRuntimeWorldFromReadHandle(const RuntimeReadHandle& runtimeReadHandle) noexcept
    {
        return runtimeReadHandle.runtimeWorldPtr();
    }

    [[nodiscard]] static inline convo::TransitionPolicy getTransitionPolicyFromRuntimeWorld(const RuntimeReadHandle& runtimeReadHandle,
                                                                                             convo::TransitionPolicy fallback = convo::TransitionPolicy::SmoothOnly) noexcept
    {
        const auto* runtimeWorld = getRuntimeWorldFromReadHandle(runtimeReadHandle);
        return (runtimeWorld != nullptr)
            ? static_cast<convo::TransitionPolicy>(runtimeWorld->execution.transitionPolicy)
            : fallback;
    }

    [[nodiscard]] static inline double getOverlapFadeTimeFromRuntimeWorld(const RuntimeReadHandle& runtimeReadHandle,
                                                                           double fallback = 0.0) noexcept
    {
        const auto* runtimeWorld = getRuntimeWorldFromReadHandle(runtimeReadHandle);
        return (runtimeWorld != nullptr)
            ? runtimeWorld->overlap.fadeTimeSec
            : fallback;
    }

    // ★ v8.3: hasFadingRuntime 削除 — fadingRuntimeUuid から導出
    [[nodiscard]] static inline bool hasFadingRuntimeInWorld(const RuntimeReadHandle& runtimeReadHandle) noexcept
    {
        const auto* runtimeWorld = getRuntimeWorldFromReadHandle(runtimeReadHandle);
        return (runtimeWorld != nullptr) && (runtimeWorld->topology.fadingRuntimeUuid != 0);
    }

    [[nodiscard]] static inline bool hasPendingCrossfadeInWorld(const RuntimeReadHandle& runtimeReadHandle) noexcept
    {
        const auto* runtimeWorld = getRuntimeWorldFromReadHandle(runtimeReadHandle);
        return (runtimeWorld != nullptr) && runtimeWorld->engine.dspCrossfadePending;
    }

    [[nodiscard]] static inline bool shouldUseDryAsOldInWorld(const RuntimeReadHandle& runtimeReadHandle) noexcept
    {
        const auto* runtimeWorld = getRuntimeWorldFromReadHandle(runtimeReadHandle);
        return (runtimeWorld != nullptr)
            && (runtimeWorld->overlap.firstIrDryCrossfadePending
                || runtimeWorld->overlap.useDryAsOld);
    }

    [[nodiscard]] static inline double getRuntimeSampleRateHzFromWorld(const RuntimeReadHandle& runtimeReadHandle,
                                                                        double fallback = 0.0) noexcept
    {
        const auto* runtimeWorld = getRuntimeWorldFromReadHandle(runtimeReadHandle);
        return (runtimeWorld != nullptr)
            ? runtimeWorld->timing.sampleRateHz
            : fallback;
    }

    [[nodiscard]] static inline const convo::RuntimeGraph* getRuntimeGraph(const RuntimeReadHandle& runtimeReadHandle) noexcept
    {
        const auto* runtimeWorld = getRuntimeWorldFromReadHandle(runtimeReadHandle);
        return (runtimeWorld != nullptr) ? &runtimeWorld->graph : nullptr;
    }

    [[nodiscard]] static inline const convo::GlobalSnapshot* getRuntimeSnapshotFromReadHandle(const RuntimeReadHandle& runtimeReadHandle) noexcept
    {
        return runtimeReadHandle.observedSnapshotPtr();
    }

    [[nodiscard]] inline DSPCore* resolveFadingRuntimeDSPFromRuntimeWorldOnly(const RuntimeReadHandle& runtimeReadHandle) const noexcept
    {
        const auto* runtimeWorld = getRuntimeWorldFromReadHandle(runtimeReadHandle);
        if (runtimeWorld == nullptr
            || runtimeWorld->topology.fadingRuntimeUuid == 0)
            return nullptr;

        return static_cast<DSPCore*>(runtimeWorld->engine.fading);
    }

    [[nodiscard]] inline DSPCore* resolveActiveRuntimeDSPFromRuntimeWorldOnly(const RuntimeReadHandle& runtimeReadHandle) const noexcept
    {
        const auto* runtimeWorld = getRuntimeWorldFromReadHandle(runtimeReadHandle);
        return (runtimeWorld != nullptr)
            ? static_cast<DSPCore*>(runtimeWorld->engine.current)
            : nullptr;
    }

    inline convo::RuntimeGraph makeRuntimeGraphState(const convo::EngineRuntime& state) noexcept
    {
        // 3.2.9: RuntimeGraph は Projection + Diagnostic のみに縮退。
        // Authoritative フィールド（runtimeUuid, eqBypassed 等）は
        // RuntimeWorld の対応する Semantic 構造体から参照する。
        convo::RuntimeGraph graph {};
        graph.activeNode = state.current;
        graph.fadingNode = state.fading;

        auto* current = static_cast<DSPCore*>(state.current);
        // V-11 candidate (2): defensive reset - validate current is live before
        //   accessing eqRt(). eqState is a unique_ptr; if it is null, the DSPCore
        //   has been (or is being) destroyed. This is a best-effort guard; it does
        //   not prevent UAF if current itself is dangling (use-after-free of the
        //   DSPCore object). Candidate (1) + EBR or (3) is needed for full protection.
        if (current != nullptr && current->eqState != nullptr)
        {
            auto& eq = current->eqRt();
            graph.eqAgcAttackCoeffTable = eq.getAgcAttackCoeffTable();
            graph.eqAgcReleaseCoeffTable = eq.getAgcReleaseCoeffTable();
            graph.eqAgcSmoothCoeffTable = eq.getAgcSmoothCoeffTable();
            graph.eqAgcCoeffTableCapacity = eq.getAgcCoeffTableCapacity();
        }

        return graph;
    }

    template <typename T>
    static inline void publishAtomicPtr(std::atomic<T*>& dst, T* value) noexcept
    {
        // release: pointer を consumeAtomicPtr acquire に公開。
        convo::publishAtomic(dst, value, std::memory_order_release);
    }

    template <typename T>
    [[nodiscard]] static inline T* consumeAtomicPtr(const std::atomic<T*>& src) noexcept
    {
        // acquire: publishAtomicPtr release と HB し、最新の pointer を取得。
        return convo::consumeAtomic(src, std::memory_order_acquire);
    }

    template <typename T, typename U,
              typename = std::enable_if_t<std::is_convertible_v<U, T*>>>
    static inline T* exchangeAtomicPtr(std::atomic<T*>& dst, U&& value) noexcept
    {
        // acq_rel: 旧 pointer を acquire で取得し、新 pointer を release で公開。
        return convo::exchangeAtomic(dst, static_cast<T*>(std::forward<U>(value)), std::memory_order_acq_rel);
    }

    template <typename T>
    static inline void publishAtomic(std::atomic<T>& dst,
                                     T value,
                                     std::memory_order order = std::memory_order_release) noexcept
    {
        // order (release/relaxed): callerの consumeAtomic acquire と HB し、値を公開。
        convo::publishAtomic(dst, value, order);
    }

    template <typename T>
    static inline T consumeAtomic(const std::atomic<T>& src,
                                  std::memory_order order = std::memory_order_acquire) noexcept
    {
        // order (acquire/relaxed): callerの publishAtomic release と HB し、値を取得。
        return convo::consumeAtomic(src, order);
    }

    template <typename T>
    static inline T exchangeAtomic(std::atomic<T>& dst,
                                   T value,
                                   std::memory_order order = std::memory_order_acq_rel) noexcept
    {
        // order (acq_rel): 旧値を acquire で取得し、新値を release で公開。
        return convo::exchangeAtomic(dst, value, order);
    }

    template <typename T, typename U,
              typename = std::enable_if_t<std::is_integral_v<T> && std::is_convertible_v<U, T>>>
    static inline T fetchAddAtomic(std::atomic<T>& dst,
                                   U value,
                                   std::memory_order order = std::memory_order_acq_rel) noexcept
    {
        // order (acq_rel): 旧値を acquire で辻取り、新値を release で公開。世代カウンター advance、etc.に使用。
        return convo::fetchAddAtomic(dst, value, order);
    }

    [[nodiscard]] inline std::uint64_t reserveNextRuntimeGraphGeneration() noexcept
    {
        // acq_rel: publish count を increment し、runtime world 公開イベント数を追跡。
        const auto nextGraphGeneration = runtimeGenerationGenerator_.next();
        convo::fetchAddAtomic(rtAuxMutable_.runtimePublishCount,
                              static_cast<std::uint64_t>(1),
                              std::memory_order_acq_rel);
        return nextGraphGeneration;
    }

    struct RuntimePublishComputation
    {
        convo::EngineRuntime engineState {};
        convo::RuntimeGraph graphState {};
        convo::isr::PublicationSequenceId previousCommittedSequence = 0;
    };

    [[nodiscard]] inline RuntimePublishComputation computeRuntimePublishComputation(DSPCore* current,
                                                                                     DSPCore* next,
                                                                                     convo::TransitionPolicy policy,
                                                                                     double fadeTimeSec,
                                                                                     bool active,
                                                                                     std::uint64_t generation) noexcept
    {
        RuntimePublishComputation computation {};
        const auto readToken = worldAuthority_.acquireReadToken();
        const auto* runtimeWorld = worldAuthority_.consumeWorldHandle(readToken);

        jassert(runtimeWorld != nullptr); // Bootstrap World guarantees non-null (#3.2.5)

        computation.engineState = makeEngineRuntimeState(current,
                                                         next,
                                                         policy,
                                                         fadeTimeSec,
                                                         active,
                                                         runtimeWorld);
        computation.engineState.revision = generation;
        computation.graphState = makeRuntimeGraphState(computation.engineState);
        computation.previousCommittedSequence = getLastCommittedPublicationSequence();
        return computation;
    }

    struct RuntimePublicationIdentity
    {
        std::uint64_t generation = 0;
        std::uint64_t worldId = 0;
        convo::isr::PublicationSequenceId publicationSequence = 0;
    };

    [[nodiscard]] inline RuntimePublicationIdentity reserveRuntimePublicationIdentity() noexcept
    {
        // ★ Issue #328 候補1A (PL-1): 採番は有効な Producer Lease 保持下でのみ実行できる。
        //   Lease 未取得・別 Engine の Lease 保持のままの採番経路を構造的に拒否する。
        if (convo::consumeAtomic(publicationProducerLeaseOwnerThread_, std::memory_order_acquire)
            != std::this_thread::get_id())
        {
            jassertfalse;
            return {};
        }
        RuntimePublicationIdentity identity {};
        identity.generation = reserveNextRuntimeGraphGeneration();
        identity.worldId = runtimeWorldIdGenerator_.next();
        identity.publicationSequence = convo::fetchAddAtomic(publicationSequenceCounter_,
                                                             static_cast<convo::isr::PublicationSequenceId>(1),
                                                             std::memory_order_acq_rel) + 1;
        return identity;
    }

    //=== RuntimePublishAuthority NonRT helper API ===//
    // AudioEngine 内部の publish/retire helper（NonRT 専用）。

    [[nodiscard]] bool runPublicationPrecheckNonRt(const RuntimePublishWorld& world) noexcept;
    void onRuntimePublishedNonRt(const RuntimePublishWorld& world) noexcept;
    void onRuntimeRetiredNonRt(const RuntimePublishWorld* world) noexcept;
    void emitEvidenceTickNonRt(bool force) noexcept;

    //=== 段階3修正 (Major 2B/2C): 証跡 root の一元化 ===//
    //   DebugRuntime の書込みは evidenceRoot_ を gate 保持中に行う（root は DebugRuntime が
    //   インスタンスとして保持し、Engine が setEvidenceRoot で設定する）。
    //   最終 retire report の更新と manifest の再生成も同じ root で行う。
    void emitDebugEvidenceArtifactsNonRt() noexcept;
    void flushShadowCompareCadenceNonRt() noexcept;
    void emitFinalRetireEvidenceNonRt() noexcept;
    // ★ 段階4: payload tier report の最終出力（retire report と同じ形。gate を自分で取る）。
    void emitFinalPayloadTierEvidenceNonRt() noexcept;
    // gate 保持中に payload tier report を書く（呼出し側が gate を持つ）。
    void writePayloadTierEvidenceNonRt() noexcept;
    void emitOwnershipClosureEvidenceNonRt() noexcept;
    void exportFinalEvidenceManifestNonRt() noexcept;

    // ★ 段階3修正3 (Major 1): このエンジンの最終 manifest 出力が成功したか。
    //   プロセス全体のラッチではなく、エンジン（run）単位の状態である。
    [[nodiscard]] bool finalEvidenceManifestWritten() const noexcept
    {
        return convo::consumeAtomic (finalEvidenceManifestWritten_, std::memory_order_acquire);
    }

    // ★ 段階3修正3 (Major 1): エンジン識別子。MainApplication が「終了させたエンジン」の
    //   manifest 結果を引くために使う（run の識別。診断用 ID と同一の採番）。
    [[nodiscard]] std::uint64_t evidenceEngineInstanceId() const noexcept { return engineInstanceId_; }

    //=== 段階2: closure evidence（実測化） ===//
    //   publish 成功 → 登録（emit より前）→ emit → descriptor 構築（関数の末尾）。
    //   flush は MessageThread（timer）と shutdown（releaseResources / dtor）だけが呼ぶ。
    //   書き込みは convo::isr::ClosureArtifactStore が単独で所有する（walker は書かない）。

    struct ClosurePublishRegistration
    {
        std::uint64_t ticket = 0;      // 0 = 登録なし
        std::uint64_t scopeId = 0;     // scope は uint64
        bool counted = false;          // enterPublish で noteInFlight を +1 した
    };

    struct PendingClosureEvidence
    {
        bool present = false;
        std::uint64_t sequenceId = 0;      // Engine 内の publication.sequenceId（Engine 内比較専用）
        std::uint64_t generation = 0;
        std::uint32_t closureId = 0;
        std::uint64_t ticket = 0;          // プロセス全体の書き込み順序（唯一の Engine 横断キー）
        std::uint64_t scopeId = 0;         // 記録時の evidence scope
        convo::isr::PayloadClosureDescriptor descriptor {};
    };

    // evidence root の排他。emit の実行と publish 証跡の登録を数え、切り替えは 0 になるまで待つ。
    // 待ちはすべて timeout 付き（無限待ちの経路を作らない）。
    class EvidenceRootGate
    {
    public:
        // begin 用。active_ と noteInFlight_ を同じ区間で立てる。
        [[nodiscard]] bool enterPublish() noexcept
        {
            try
            {
                std::lock_guard<std::mutex> lock (mutex_);
                if (closing_)
                    return false;

                ++active_;
                ++noteInFlight_;
                return true;
            }
            catch (...)
            {
                bumpGateFailure();
                return false;
            }
        }

        // begin の終端。noteInFlight_ は descriptor まで残す。
        void leavePublish() noexcept
        {
            try
            {
                {
                    std::lock_guard<std::mutex> lock (mutex_);
                    if (active_ > 0) --active_;
                    else bumpGateFailure();
                }
                condition_.notify_all();
            }
            catch (...) { bumpGateFailure(); }
        }

        // emit 用。
        [[nodiscard]] bool enter() noexcept
        {
#if defined(CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS)
            // テスト用: gate 取得失敗の実経路（enter が false を返す）を通す。
            if (consumeFailNextEnterForTest())
                return false;
#endif
            try
            {
                std::lock_guard<std::mutex> lock (mutex_);
                if (closing_)
                    return false;

                ++active_;
                return true;
            }
            catch (...)
            {
                bumpGateFailure();
                return false;
            }
        }

        void leave() noexcept
        {
            try
            {
                {
                    std::lock_guard<std::mutex> lock (mutex_);
                    if (active_ > 0) --active_;
                    else bumpGateFailure();
                }
                condition_.notify_all();
            }
            catch (...) { bumpGateFailure(); }
        }

        void noteEnd() noexcept
        {
            try
            {
                {
                    std::lock_guard<std::mutex> lock (mutex_);
                    if (noteInFlight_ > 0) --noteInFlight_;
                    else bumpGateFailure();
                }
                condition_.notify_all();
            }
            catch (...) { bumpGateFailure(); }
        }

        [[nodiscard]] bool closeAndDrain (std::chrono::milliseconds timeout) noexcept
        {
            try
            {
                std::unique_lock<std::mutex> lock (mutex_);
                closing_ = true;
                return condition_.wait_for (lock, timeout, [this]
                {
                    return active_ == 0 && noteInFlight_ == 0;
                });
            }
            catch (...)
            {
                bumpGateFailure();
                try
                {
                    std::lock_guard<std::mutex> lock (mutex_);
                    closing_ = false;
                }
                catch (...) { /* 閉じたまま。以後の切り替えは timeout で失敗する */ }
                return false;
            }
        }

        // 失敗の計上は呼出し側が 1 回だけ行う（open 自身は数えない）。
        [[nodiscard]] bool open() noexcept
        {
            if (consumeFailNextOpenForTest())
                return false;                        // closing_ は変えない

            try
            {
                {
                    std::lock_guard<std::mutex> lock (mutex_);
                    closing_ = false;
                }
                condition_.notify_all();
                return true;
            }
            catch (...)
            {
                return false;                        // 閉じたまま（fail-closed）。計上しない
            }
        }

        [[nodiscard]] int activeCountForTest() const noexcept
        {
            try
            {
                std::lock_guard<std::mutex> lock (mutex_);
                return active_;
            }
            catch (...) { return -1; }
        }

        [[nodiscard]] int noteInFlightCountForTest() const noexcept
        {
            try
            {
                std::lock_guard<std::mutex> lock (mutex_);
                return noteInFlight_;
            }
            catch (...) { return -1; }
        }

        [[nodiscard]] bool isClosedForTest() const noexcept
        {
            try
            {
                std::lock_guard<std::mutex> lock (mutex_);
                return closing_;
            }
            catch (...) { return true; }
        }

        [[nodiscard]] std::uint64_t gateFailureCount() const noexcept
        {
            return convo::consumeAtomic (gateFailure_, std::memory_order_relaxed);
        }

        // open() の失敗を呼出し側が 1 回だけ計上する（open 自身は数えない）。
        void noteGateFailure() noexcept
        {
            bumpGateFailure();
        }

    private:
        void bumpGateFailure() noexcept
        {
            convo::fetchAddAtomic (gateFailure_, std::uint64_t { 1 }, std::memory_order_relaxed);
        }

        [[nodiscard]] bool consumeFailNextOpenForTest() noexcept
        {
#if defined(CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS)
            return convo::exchangeAtomic (failNextOpenForTest_, false, std::memory_order_acq_rel);
#else
            return false;
#endif
        }

        mutable std::mutex mutex_;
        std::condition_variable condition_;          // テスト用の切り替えでだけ待つ
        std::atomic<std::uint64_t> gateFailure_ { 0 };
        bool closing_ = false;
        int active_ = 0;                             // emit と begin の実行中
        int noteInFlight_ = 0;                       // begin 済みで descriptor 未完の publish 証跡

#if defined(CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS)
    public:
        void failNextOpenForTest() noexcept
        {
            convo::publishAtomic (failNextOpenForTest_, true, std::memory_order_release);
        }
        // ★ 段階3修正3 (Major 2): 次の count 回の enter() を失敗させる
        //   （gate 取得失敗の実経路を通す）。終了処理は retire report と manifest で
        //   enter() を 2 回呼ぶため、回数指定にする。
        void failEnterForTest (int count) noexcept
        {
            convo::publishAtomic (failNextEnterCount_, count, std::memory_order_release);
        }
    private:
        [[nodiscard]] bool consumeFailNextEnterForTest() noexcept
        {
            auto remaining = convo::consumeAtomic (failNextEnterCount_, std::memory_order_acquire);

            while (remaining > 0)
            {
                if (convo::compareExchangeAtomic (failNextEnterCount_, remaining, remaining - 1,
                                                  std::memory_order_acq_rel,
                                                  std::memory_order_acquire))
                    return true;

                remaining = convo::consumeAtomic (failNextEnterCount_, std::memory_order_acquire);
            }

            return false;
        }

    private:
        std::atomic<bool> failNextOpenForTest_ { false };   // failNextOpenForTest() 用
        std::atomic<int> failNextEnterCount_ { 0 };
#endif
    };

    class GateLeave
    {
    public:
        explicit GateLeave (EvidenceRootGate& gate) noexcept : gate_(gate) {}
        ~GateLeave() noexcept { gate_.leave(); }
        GateLeave (const GateLeave&) = delete;
        GateLeave& operator= (const GateLeave&) = delete;

    private:
        EvidenceRootGate& gate_;
    };

    class PublishGateLeave
    {
    public:
        explicit PublishGateLeave (EvidenceRootGate& gate) noexcept : gate_(gate) {}
        ~PublishGateLeave() noexcept { gate_.leavePublish(); }
        PublishGateLeave (const PublishGateLeave&) = delete;
        PublishGateLeave& operator= (const PublishGateLeave&) = delete;

    private:
        EvidenceRootGate& gate_;
    };

    class FlushGuardRelease
    {
    public:
        explicit FlushGuardRelease (AudioEngine& engine) noexcept : engine_(engine) {}
        ~FlushGuardRelease() noexcept
        {
            convo::publishAtomic (engine_.closureEvidenceFlushGuard_, false, std::memory_order_release);
        }
        FlushGuardRelease (const FlushGuardRelease&) = delete;
        FlushGuardRelease& operator= (const FlushGuardRelease&) = delete;

    private:
        AudioEngine& engine_;
    };

    class NoteEnd
    {
    public:
        NoteEnd (AudioEngine& engine, bool counted) noexcept : engine_(engine), counted_(counted) {}
        ~NoteEnd() noexcept
        {
            if (counted_)
                engine_.evidenceRootGate_.noteEnd();
        }
        NoteEnd (const NoteEnd&) = delete;
        NoteEnd& operator= (const NoteEnd&) = delete;

    private:
        AudioEngine& engine_;
        bool counted_ = false;
    };

    [[nodiscard]] ClosurePublishRegistration
        noteClosurePublishBeginNonRt (const RuntimePublishWorld& world) noexcept;
    void noteClosureEvidenceDescriptorNonRt (const RuntimePublishWorld& world,
                                             ClosurePublishRegistration reg) noexcept;
    // ★ 段階4: publish 成功後の closure descriptor から family role と node tier を読む。
    [[nodiscard]] convo::isr::PayloadTierPublishedObservation
        makePayloadTierPublishedObservation (const RuntimePublishWorld& world,
                                             const convo::isr::PayloadClosureDescriptor& descriptor) const noexcept;
    void flushClosureEvidenceNonRt (bool force) noexcept;
    void flushClosureEvidenceLocked (bool force) noexcept;
    [[nodiscard]] bool tryAcquireClosureFlushGuard (std::chrono::milliseconds timeout) noexcept;
    // const: 取得するのは mutable な closureEvidenceMutex_ だけで、論理状態を変えない。
    // const な観測メンバ（hasPendingForTest など）から const_cast 無しで使えるようにする。
    [[nodiscard]] bool lockClosureEvidence() const noexcept;
    [[nodiscard]] convo::isr::ClosureWriteOutcome
        writeClosureEvidence (const PendingClosureEvidence& pending,
                              const convo::isr::ClosureValidationResult& validation,
                              const std::filesystem::path& outputPath) noexcept;
    [[nodiscard]] convo::isr::PayloadClosureDescriptor
        makeClosureDescriptorFromWorld (const RuntimePublishWorld& world) const;
    void bumpRootSwitchFailure() noexcept;
    void bumpSlotExhausted() noexcept;
    void bumpReopenFailure() noexcept;
    void bumpGateFailure() noexcept;
    void waitAtPublishPausePoint (int stage) noexcept;
    void waitAtEmitPausePoint() noexcept;

    void onHealthEvent(const convo::HealthEvent& event) noexcept;  // ★ P1-8: HealthMonitor コールバック
    // [work37 Phase 4.1] PolicyEngine RecoveryAction コールバック
    void executeRecoveryAction(convo::RecoveryAction action) noexcept;

    // [work39 Phase 6] Suppression Probe — CAS reserve/commit/rollback
    //   Returns true if probe budget was reserved (caller should attempt publication)
    [[nodiscard]] bool tryReserveProbeBudget() noexcept;
    //   Call after publication attempt to commit or rollback the probe
    void commitOrRollbackProbe(bool publishSucceeded, uint64_t seqAfter) noexcept;

    // ★ P1-6/8: Publication backlog の公開（RuntimeHealthMonitor → Orchestrator → AudioEngine → bridge）
    [[nodiscard]] uint64_t getPublicationBacklogCount() const noexcept {
        return runtimePublicationBridge_.getPublicationBacklogCount();
    }
    // ★ P1-6/8: Retire pending intent の公開
    [[nodiscard]] uint64_t getRetirePendingIntentCount() const noexcept {
        return worldAuthority_.lifetime().pendingIntentCount();
    }

    //=== End RuntimePublishAuthority NonRT helper API ===//

    class RuntimePublicationBridge final
    {
    public:
        explicit RuntimePublicationBridge(AudioEngine& engine, iso::audio_engine::RuntimePublicationValidator& validator) noexcept
            : engine_(&engine), validator_(&validator)
        {
        }

        // buildRuntimePublishWorld() removed from Bridge (#5/#7 Sprint-2)
        // Build authority belongs to RuntimeBuilder, not Bridge
        // Bridge responsibility: validate / didPublish / willRetire only

        [[nodiscard]] bool validatePublicationNonRt(const RuntimePublishWorld& world) noexcept
        {
            // Delegation to independent validator (#21 Sprint-4)
            const auto result = validator_->validatePublication(world);
            if (!result.isValid) {
                // ★ P0-3: Validator 失敗理由を HealthMonitor 経由で非同期通知
                //   （runPublicationPrecheckNonRt の重複 Validator を削除したため、
                //    ここで emitValidationEvent を行う）
                engine_->m_healthMonitor.emitValidationEvent(result.failureReason);
                return false;
            }
            // Additional engine-specific checks (if any) can be added here
            return engine_->runPublicationPrecheckNonRt(world);
        }

        void didPublishRuntimeNonRt(const RuntimePublishWorld& world) noexcept
        {
            engine_->onRuntimePublishedNonRt(world);
        }

        void willRetireRuntimeNonRt(const RuntimePublishWorld* world) noexcept
        {
            if (world == nullptr)
                return;

            if (engine_->isShutdownInProgress())
                return;

            engine_->onRuntimeRetiredNonRt(world);
        }

        void retirePublishedRuntimeWorldNonRt(RuntimePublishWorld* world, bool resetRevision) noexcept
        {
            // PRECONDITION: W ∈ PublishedDomain (must have passed publishAndSwap LP)
            if (world == nullptr)
                return;

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
            // ★ WORK113 変更1: world 退役は識別子だけを残す（サイズ帰属は DSPCore 側で行う）。
            juce::Logger::writeToLog(juce::String::formatted(
                "[WORLD_RETIRE] gen=%llu runtimeUuid=%llu type=World ptr=%p",
                (unsigned long long) world->generation,
                (unsigned long long) world->topology.runtimeUuid,
                (void*) world));
#endif

            engine_->enqueueDeferredDeleteNonRt(world, [](void* p)
            {
                auto* ptr = static_cast<RuntimePublishWorld*>(p);
                convo::isr::WorldLifetimeRecorder::instance().recordDestroy(ptr);   // ★ Item2: 物理破棄
                ptr->unseal();
                ptr->~RuntimePublishWorld();
                convo::aligned_free(ptr);
            }, DeletionEntryType::World);
            (void)resetRevision;
        }

        void retireRejectedRuntimeWorldNonRt(RuntimePublishWorld* world) noexcept
        {
            // PRECONDITION: W ∉ PublishedDomain (rejected/unpublished)
            if (world == nullptr)
                return;

            // ★ Item2: 拒否された world は commit に到達しないため、拒否時点を起点として記録する。
            convo::isr::WorldLifetimeRecorder::instance().recordCommit(
                world,
                static_cast<std::uint64_t>(world->worldId),
                convo::isr::WorldLifetimeRecorder::Path::Rejected);

            engine_->enqueueDeferredDeleteNonRt(world, [](void* p)
            {
                auto* ptr = static_cast<RuntimePublishWorld*>(p);
                convo::isr::WorldLifetimeRecorder::instance().recordDestroy(ptr);   // ★ Item2: 物理破棄
                ptr->unseal();
                ptr->~RuntimePublishWorld();
                convo::aligned_free(ptr);
            }, DeletionEntryType::Generic);
        }

    private:
        AudioEngine* engine_ = nullptr;
        iso::audio_engine::RuntimePublicationValidator* validator_ = nullptr;
    };

    // ★ work88 (X4-B §6.4 / INV-X4-3, INV-X4-5): 旧 `RuntimePublishAuthority` エイリアス（一時生成
    //   factory）と `RuntimePublishStore` / `runtimeStore` メンバは X4-B にて削除。RuntimeStore の
    //   write capability は RuntimeWorldAuthority::WriteAccess（Authority が value 所有）に一本化。
    //   read path は worldAuthority() の read API（observePublishedWorld / acquireReadToken /
    //   consumeWorldHandle）に移行。`convo::RuntimePublishAuthority`（core テンプレート）自体は
    //   テスト用抽象として残す。

    // ★ work70: PublishCommitResult — commitRuntimePublication() の戻り値
    //   stage のみを保持（committed は PublishStageResultTraits::isCommitted で導出）
    // ★ work70 Phase2: OwnershipDisposition を追加 — publish 失敗後の DSPCore
    //   所有権状態を呼び出し元に通知し、リークを防止する。
    //   Transferred: publish 成功、所有権移譲済み
    //   CallerDestroy: publish 失敗、rollback 完了、呼び出し元が物理解放すべき
    //     （実際の破棄は DSPLifetimeManager::destroyRolledBackDSP() 経由）
    enum class OwnershipDisposition : uint8_t {
        None,
        Transferred,
        CallerDestroy
    };

    // ★ Issue #328 候補1A: Enqueue 失敗時に facade が DSP handle 登録をどう処分したか。
    //   NotApplicable      : 登録対象が無い / 未登録のまま（tryAdmit 前など）
    //   RolledBackByFacade : facade が rollbackDSPHandleRegistration() を完了した
    //   RetainedRegistered : 呼び出し側が事前登録した handle 等が登録状態のまま残る
    //   Orchestrator は Lease 解放後の最終処分をこの値で分岐する（二重処分防止）。
    enum class HandleRegistrationDisposition : uint8_t {
        NotApplicable,
        RolledBackByFacade,
        RetainedRegistered
    };

    struct PublishCommitResult {
        convo::PublishStageResult stage;        // enqueue の結果（既存の意味を変えない）
        OwnershipDisposition ownership = OwnershipDisposition::None;
        // ★ C09S-7 段階10 (設計 §3.4.2 (a)): commit が成立したことを確認したか。
        //   stage == Success は「enqueue に成功した」であり、commit の成立ではない。
        //   receipt の到着で埋めない（receipt は「intent を処理し終えた」である）。
        //   orchestrator が観測した commit の事実だけを入れる。
        bool commitConfirmed = false;
        HandleRegistrationDisposition handleRegistration = HandleRegistrationDisposition::NotApplicable;
    };

    // ★ work70: commit point 判定 — Coordinator 実装から分離
    struct PublishStageResultTraits {
        [[nodiscard]] static bool isCommitted(convo::PublishStageResult stage) noexcept {
            return stage == convo::PublishStageResult::Success;
        }
    };

    // ★ Issue #328 候補1A (C2): Producer Lease の共有状態。
    //   Lease 本体が unique_lock を所有し、World は shared state を束縛して
    //   Enqueue 時に「同じ有効 Lease」かを照合する。Lease 解放後は active=false に
    //   なるため、旧 World を別 Lease で Enqueue することはできない（PL-2/PL-3）。
    struct PublishProducerLeaseState {
        AudioEngine* engine = nullptr;
        std::thread::id owner {};
        std::uint64_t id = 0;
        std::atomic<bool> active { false };
    };

    // ★ Issue #328 候補1A (C2): Non-RT Producer 間の直列化 Lease。
    //   取得は AudioEngine::acquirePublishProducerLease() のみ。
    //   release() は active=false → mutex unlock の順（待機側が旧 token を拒否できる）。
    // ★ Issue #328 4a: copy/move を全削除し、通常の Lease オブジェクト移送を型で禁止する。
    //   本 prvalue 直接構築のため、acquire 成功経路は C++20 の guaranteed copy elision に依存する。
    //   ただし生ポインタ・参照を介したスレッド越境誤用までは防止しない。
    //   非所有者 release の jassertfalse + fail-closed 分岐は現行どおり維持する。
    class PublishProducerLease {
    public:
        PublishProducerLease() noexcept = default;
        PublishProducerLease(const PublishProducerLease&) = delete;
        PublishProducerLease& operator=(const PublishProducerLease&) = delete;
        PublishProducerLease(PublishProducerLease&&) = delete;
        PublishProducerLease& operator=(PublishProducerLease&&) = delete;

        ~PublishProducerLease() noexcept { release(); }

        // Producer Lease を明示的に解放する（Receipt 待機前に必ず呼ばれる）。
        // ★ 非所有者からの release は fail-closed: 状態・所有者 ID・レジストリ・ロックを
        //   変更せず、所有権を移さない（不正な unlock を避けるため lock_ は detach して残す）。
        void release() noexcept
        {
            if (!state_)
                return;
            const auto tid = std::this_thread::get_id();
            if (state_->owner != tid)
            {
                jassertfalse;
                if (lock_.owns_lock())
                    (void)lock_.release();
                return;
            }
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
            if (state_->engine != nullptr)
                state_->engine->invokePublishProducerLeaseHookForTest(2);
#endif
            convo::publishAtomic(state_->active, false, std::memory_order_release);
            if (state_->engine != nullptr)
            {
                auto expected = tid;
                const bool cleared = convo::compareExchangeAtomic(
                    state_->engine->publicationProducerLeaseOwnerThread_,
                    expected,
                    std::thread::id{},
                    std::memory_order_acq_rel,
                    std::memory_order_acquire);
                if (!cleared)
                    jassertfalse;
                AudioEngine::unregisterPublishProducerLeaseThread(tid);
            }
            if (lock_.owns_lock())
                lock_.unlock();
            state_.reset();
        }

        [[nodiscard]] bool active() const noexcept
        {
            return state_ != nullptr && lock_.owns_lock()
                && convo::consumeAtomic(state_->active, std::memory_order_acquire);
        }

        [[nodiscard]] bool isActiveFor(const AudioEngine& engine) const noexcept
        {
            return active() && state_->engine == &engine
                && state_->owner == std::this_thread::get_id()
                && convo::consumeAtomic(engine.publicationProducerLeaseOwnerThread_,
                                        std::memory_order_acquire) == state_->owner;
        }

    private:
        friend class ::AudioEngine;
        friend class ::convo::RuntimeBuilder;

        PublishProducerLease(std::shared_ptr<PublishProducerLeaseState> state,
                             std::unique_lock<std::mutex>&& lock) noexcept
            : state_(std::move(state)), lock_(std::move(lock))
        {
            // ★ Issue #328 4a: acquire 成功経路は本コンストラクタの prvalue を直接返す。
            //   Lease active（mutex 所有・Registry 登録・owner atomic・active=true）は
            //   acquire 側で確立済み。テスト hook phase 1 は従来どおり active 後に呼ぶ。
            if (state_ != nullptr && state_->engine != nullptr)
                state_->engine->invokePublishProducerLeaseHookForTest(1);
        }

        std::shared_ptr<PublishProducerLeaseState> state_;
        std::unique_lock<std::mutex> lock_;
    };

    // ★ Issue #328 候補1A (C2): Lease に束縛された World。
    //   Builder のみが生成できる move-only 型。生の aligned_unique_ptr を Enqueue API に
    //   渡す公開経路は廃止した。World の所有権は Enqueue 成功時に OwnerChannel へ移る。
    class LeasedPublishWorld {
    public:
        LeasedPublishWorld() noexcept = default;
        LeasedPublishWorld(const LeasedPublishWorld&) = delete;
        LeasedPublishWorld& operator=(const LeasedPublishWorld&) = delete;
        LeasedPublishWorld(LeasedPublishWorld&& other) noexcept
            : world_(std::move(other.world_)), leaseState_(std::move(other.leaseState_)) {}
        LeasedPublishWorld& operator=(LeasedPublishWorld&& other) noexcept
        {
            if (this != &other)
            {
                world_ = std::move(other.world_);
                leaseState_ = std::move(other.leaseState_);
            }
            return *this;
        }
        ~LeasedPublishWorld() noexcept = default;

        [[nodiscard]] explicit operator bool() const noexcept { return world_ != nullptr; }
        [[nodiscard]] RuntimePublishWorld* operator->() noexcept { return world_.get(); }
        [[nodiscard]] const RuntimePublishWorld* operator->() const noexcept { return world_.get(); }
        [[nodiscard]] RuntimePublishWorld& operator*() noexcept { return *world_; }
        [[nodiscard]] const RuntimePublishWorld& operator*() const noexcept { return *world_; }
        [[nodiscard]] RuntimePublishWorld* get() noexcept { return world_.get(); }
        [[nodiscard]] const RuntimePublishWorld* get() const noexcept { return world_.get(); }

        [[nodiscard]] convo::isr::PublicationSequenceId sequenceId() const noexcept
        {
            return (world_ != nullptr) ? world_->publication.sequenceId : 0;
        }

        friend bool operator==(const LeasedPublishWorld& world, std::nullptr_t) noexcept
        {
            return !world.world_;
        }
        friend bool operator!=(const LeasedPublishWorld& world, std::nullptr_t) noexcept
        {
            return world.world_ != nullptr;
        }

    private:
        friend class ::AudioEngine;
        friend class ::convo::RuntimeBuilder;

        LeasedPublishWorld(convo::aligned_unique_ptr<RuntimePublishWorld> world,
                           std::shared_ptr<PublishProducerLeaseState> leaseState) noexcept
            : world_(std::move(world)), leaseState_(std::move(leaseState)) {}

        [[nodiscard]] bool boundToLease(const PublishProducerLease& lease,
                                        const AudioEngine& engine) const noexcept
        {
            return world_ != nullptr && leaseState_ != nullptr
                && lease.state_ == leaseState_
                && lease.isActiveFor(engine)
                && convo::consumeAtomic(leaseState_->active, std::memory_order_acquire)
                && leaseState_->engine == &engine
                && leaseState_->owner == std::this_thread::get_id();
        }

        convo::aligned_unique_ptr<RuntimePublishWorld> world_;
        std::shared_ptr<PublishProducerLeaseState> leaseState_;
    };

    // ★ Issue #328 候補1A (C2): Enqueue 完了と Receipt 待機を分離する。
    //   Enqueue API は LeasedPublishWorld と PublishProducerLease を消費し、
    //   Lease を解放してからこの PublishAttempt を返す。Wait 側には Lease が存在しない。
    class PublishAttempt {
    public:
        PublishAttempt() noexcept = default;
        PublishAttempt(const PublishAttempt&) = delete;
        PublishAttempt& operator=(const PublishAttempt&) = delete;
        PublishAttempt(PublishAttempt&&) noexcept = default;
        PublishAttempt& operator=(PublishAttempt&&) noexcept = default;
        ~PublishAttempt() noexcept = default;

        [[nodiscard]] convo::PublishStageResult stage() const noexcept { return result_.stage; }
        [[nodiscard]] OwnershipDisposition ownership() const noexcept { return result_.ownership; }
        [[nodiscard]] HandleRegistrationDisposition handleRegistration() const noexcept
        {
            return result_.handleRegistration;
        }
        [[nodiscard]] convo::isr::PublicationSequenceId sequenceId() const noexcept
        {
            return sequenceId_;
        }
        [[nodiscard]] bool enqueued() const noexcept
        {
            return PublishStageResultTraits::isCommitted(result_.stage)
                && result_.ownership == OwnershipDisposition::Transferred
                && sequenceId_ != 0;
        }

        // Phase B: Receipt 待機。Lease を保持した状態で呼ばれた場合は fail-closed で
        //   待機せず commitConfirmed=false のまま返す（PL-4 違反を検出）。
        [[nodiscard]] PublishCommitResult waitForReceipt(int timeoutMs = 250) const noexcept
        {
            if (engine_ == nullptr || sequenceId_ == 0
                || !PublishStageResultTraits::isCommitted(result_.stage))
                return result_;

            if (engine_->isPublishProducerLeaseHeldByCurrentThread())
            {
                jassertfalse;  // PL-4: Receipt 待機中は Producer Lease を保持しない
                return result_;
            }

            if (!engine_->waitForPublishReceipt(sequenceId_, timeoutMs))
            {
                juce::Logger::writeToLog("[DIAG] commitRuntimePublication: receipt timeout seq="
                    + juce::String(static_cast<juce::int64>(sequenceId_)));
            }

            // ★ C09S-7 段階10 (設計 §3.4.2 (a)): commit の成否は receipt ではなく、
            //   onPublishCommitted が記録した commit の事実から読む。対象は World 移譲前に
            //   保持した正確な sequenceId_（グローバル最新 sequence を代用しない）。
            PublishCommitResult result = result_;
            result.commitConfirmed =
                convo::consumeAtomic(engine_->lastCommitObservedSequence_, std::memory_order_acquire)
                == sequenceId_;
            return result;
        }

    private:
        friend class ::AudioEngine;

        PublishAttempt(AudioEngine* engine,
                       PublishCommitResult result,
                       convo::isr::PublicationSequenceId sequenceId) noexcept
            : engine_(engine), result_(result), sequenceId_(sequenceId) {}

        AudioEngine* engine_ = nullptr;
        PublishCommitResult result_ { convo::PublishStageResult::Failed };
        convo::isr::PublicationSequenceId sequenceId_ = 0;
    };

    iso::audio_engine::RuntimePublicationValidator runtimePublicationValidator_;

    // ★ P0-4 (X4-B 後): RuntimeWorldAuthority（worldAuthority_）の Store から現在 world を
    //   observe する getter ラッパー。read API は世界Authority 経由（INV-X4-B）。
    [[nodiscard]] const RuntimePublishWorld* observePublishedWorld() const noexcept {
        return worldAuthority_.observePublishedWorld();
    }

    // ★ dash2 §1.9 (Phase E): authoritative published runtime の有無（RecoveryAdmissionPolicy）。
    //   observePublishedWorld() != nullptr で判定（Amendment 4 — runtimePublishWorld_ は非存在）。
    //   ［初回 publish 前は nullptr → initial quarantine の Recovery を silent absorb する］
    [[nodiscard]] bool hasAuthoritativePublishedRuntime() const noexcept {
        return observePublishedWorld() != nullptr;
    }

    // RuntimePublicationOrchestrator: 前方宣言 + unique_ptr (循環依存回避)
    // 実体は AudioEngine.cpp のコンストラクタで初期化
    std::unique_ptr<convo::isr::RuntimePublicationOrchestrator> runtimeOrchestrator_;

private:
    // ★ P0-2/3: Coordinator生成は friend 宣言されたクラスに限定
    friend class convo::isr::RuntimePublicationOrchestrator;

    // ★ Issue #328 候補1A (Bootstrap B1): Lease 内で生成した Bootstrap World を
    //   通常 Enqueue を迂回して直接 publish するための private 消費 API。
    //   一般公開せず、validate / reject / retire / publish は initialize() が
    //   同一 Bootstrap Lease 保持中に完了する。
    [[nodiscard]] inline convo::aligned_unique_ptr<RuntimePublishWorld> consumeLeasedWorldForBootstrap(
        const PublishProducerLease& lease, LeasedPublishWorld&& world) noexcept
    {
        if (!world.boundToLease(lease, *this))
        {
            jassertfalse;
            return {};
        }
        return std::move(world.world_);
    }
    // ODR (2026-10-25): unconditional on purpose. This block used to be gated by
    // `#if defined(CONVOPEQ_UNIT_TESTS)` and contained a DATA MEMBER, so translation
    // units compiled with and without the macro disagreed about sizeof(AudioEngine)
    // inside one program (silent ODR/layout violation; the linker cannot catch it).
    // Friends cost nothing and the flag is one byte, so both are always present.

    // テスト専用 Friend Test Access（本番 API は増やさない。Authority 境界を汚染しない）
    friend class DeferredPublicationTestAccess;
    friend struct IdlePublishAttemptTestAccess;
#if CONVOPEQ_ENABLE_TEST_HOOKS
    // ★ Issue #317-A: GlobalSnapshot fade を実 startFade 経路で開始し、Timer の
    //   inline idle publish 経路を E2E で駆動するためのテスト専用アクセス
    //   （本体は Phase5Gate3CrossfadeTests.cpp。検証ビルドのみ）。
    friend class P17InlineTestAccess;
#endif
    // ★ WORK113: terminal shutdown の fail-closed 経路（reader admission 保留中）を実 dtor で
    //   検証するためのテスト専用アクセス。本体は
    //   src/tests/AudioEngineHarness/V11EngineRetireProtectionTests.cpp に定義する。
    //   Production ビルドでは宣言のみで、追加メンバも評価分岐も存在しない。
    friend class ShutdownHoldTestAccess;
    // ★ SR-03 T-SR03: clamp / 単一 publish 関口検証用テストシーム。
    //   本体は src/tests/AudioEngineHarness/ConvolverStateRoundTripTests.cpp に定義。
    //   Production ビルドでは宣言ごと非存在・バイナリ無変更。
    friend class LatencyDelayWiringTestAccess;
    // ★ C09S-7 (2026-12-06): rollback の producer/consumer 検証用テストシーム。
    //   本体は src/tests/AudioEngineHarness/C09S7RollbackTests.cpp に定義。
    //   friend 宣言は型検査にのみ影響し、sizeof もレイアウトも変えない。
    friend struct C09S7EngineTestAccess;
    // テストビルドでのみ evaluate()（PublicationAdmission）が
    // testFadingRuntimePresent() に到達できるようにする（Production ビルドでは
    // この friend 宣言・メンバ・評価分岐がすべて存在せず、バイナリ無変更）。
    friend class convo::isr::PublicationAdmission;
    // テスト専用 precondition override（Option-2 hook）:
    //   DeferredFadingActive の前提「published world に fading runtime が存在」を
    //   決定論的に作る。Production の Decision 判定ロジック（if hasFading →
    //   DeferredFadingActive）は一切変更しない。Production ビルドではこの
    //   メンバと評価分岐は両方ともコンパイルされず、バイナリは無変更。
    std::atomic<bool> testFadingRuntimePresent_ { false };
    [[nodiscard]] bool testFadingRuntimePresent() const noexcept
    {
        return convo::consumeAtomic(testFadingRuntimePresent_, std::memory_order_acquire);
    }
    friend class convo::isr::PublicationExecutor;
    friend struct convo::isr::PublishExecutor;
    friend class convo::isr::DSPTransition;
    friend class DSPLifetimeManager;

    // ★ B4: RegistrationContext は公開 API commitRuntimePublication() のパラメータ型。
    //   ハーネス/Producer が直接利用できるよう public セクションに置く。
    //   work70: RegistrationContext — commitRuntimePublication の registration コンテキスト。
    //   dsp != nullptr: commitRuntimePublication が新規登録
    //   handle != null (dsp==nullptr): 呼び出し元が事前登録済み
    //   両方 null: 登録不要（Bootstrap world / Hard reset）
public:
    struct RegistrationContext {
        DSPCore* dsp = nullptr;
        convo::isr::DSPHandle handle;

        static RegistrationContext needsRegistration(DSPCore* dsp_) noexcept { return { dsp_, convo::isr::DSPHandle::null() }; }
        static RegistrationContext alreadyRegistered(convo::isr::DSPHandle handle_) noexcept { return { nullptr, handle_ }; }
        static RegistrationContext none() noexcept { return { nullptr, convo::isr::DSPHandle::null() }; }
    };

private:

    // ★ work70: ScopeExit — RAII によるスコープ終了処理
    template <typename F>
    struct ScopeExit {
        F f;
        ~ScopeExit() { f(); }
    };
    template <typename F> ScopeExit(F) -> ScopeExit<F>;

    // ★ Phase 5 Gate 2B: 以下の 2 つの入れ子型は AudioEngine の内部実装だが、
    //   Pin の所有権・寿命の契約試験（PendingPublishPinRegistryTests）が実物を直接検証できるよう
    //   public に置く。製品 API としての利用は想定しない（engine 内部の状態機械）。
public:
    // ★ B3/C2: per-receipt publish completion — Producer は自分の seqId の完了のみを待つ（キュー全体 drain ではない）。
    //   complete() は executePublish 成功時の onPublishCommitted から呼ばれる。waitFor() は B4 で Producer が使用。
    //   executePublish は intentQueue_ を FIFO で処理するため seqId は単調増加で完了する（順序性前提）。
    //
    // ★ work88 (X2 §6.2): Publish completion sequence monotonicity の契約固定。
    //   INV-X2-5: PublishExecutor が sole completion writer（唯一の complete() 呼び出し元）。
    //     complete() は CoordinatorLoop の単一スレッド（PublishExecutor::executePublish →
    //     onPublishCommitted → notifyPublishReceipt）からのみ呼ばれる。
    //   INV-X2-6: completion order == publication sequence order（contiguous completion 前提）。
    //     Intent FIFO → PublishExecutor FIFO → commit FIFO → completion FIFO が不変条件。
    //     したがって waitFor(seq) := seq <= lastCompleted_ が正しい（watermark が seq を超えれば
    //     1..seq は全て完了済み — contiguous）。比較は modular（SequenceArithmetic.h — dash2
    //     §1.6.1・wraparound-safe）で仕様化。将来 MPSC completion / parallel publish を許す場合は
    //     sparse completion（completedThrough_ + completedOutOfOrder_）への拡張が必要（現状は不要）。
    //   ★ H-0 事前監査（2026-08-19, evidence/phase-h-0-publish-receipt-waiter-sparse-completion-audit.md）:
    //     判定 = NO-GO（現状では実装しない）。現行は O(1) watermark（dense scan なし）で sparse 化は
    //     状態・計算量を増加させるのみ。単一 completion writer（INV-X2-5）+ FIFO（INV-X2-6）が構造的に
    //     保証され全 invariant 成立。条件付き GO: 第2 completion writer / parallel publish の設計確定時
    //     （completedThrough_ + completedOutOfOrder_ 導入 + waitFor 併用 + out-of-order/duplicate/wraparound 統合テスト）。
    //   INV-X2-4: stale completion cannot overwrite newer completion（mutex 下の isAfter 判定 —
    //     seqId が lastCompleted_ より後でなければ更新しない）。
    //   INV-ISR-05: committed ≠ completed。lastCommittedPublicationSequence_（Committed state）と
    //     本 watermark（Completion）は別 semantic。本構造は「案1 最小変更」で維持する（X2 §6.2）。
    struct PublishReceiptWaiter {
        void complete(convo::isr::PublicationSequenceId seqId) noexcept
        {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                // ★ dash2 §1.6.1 (Phase H): modular comparison（wraparound-safe）。
                //   isAfter(seqId, lastCompleted_) == (seqId > lastCompleted_)（非 wrap 値）。
                if (convo::isr::isAfter(seqId, lastCompleted_)) { lastCompleted_ = seqId; }
            }
            cv_.notify_all();
        }

        [[nodiscard]] bool waitFor(convo::isr::PublicationSequenceId seqId, int timeoutMs) noexcept
        {
            std::unique_lock<std::mutex> lock(mutex_);
            const auto deadline = std::chrono::steady_clock::now()
                + std::chrono::milliseconds(timeoutMs < 0 ? 0 : timeoutMs);
            // ★ dash2 §1.6.1 (Phase H): isCompleted(seq, watermark) == (seq <= lastCompleted_)
            //   （modular at-or-before・wraparound-safe）。
            cv_.wait_until(lock, deadline, [&] { return convo::isr::isCompleted(seqId, lastCompleted_); });
            return convo::isr::isCompleted(seqId, lastCompleted_);
        }

        std::mutex mutex_;
        std::condition_variable cv_;
        convo::isr::PublicationSequenceId lastCompleted_ = 0;
    };

    // ★ Phase 5 Gate 3 (2026-11-28): 個体単位の Pending DSP Retire Registry。
    //   クロスフェード完了（AudioThread の明示 ack）から、公開 World が対象個体を参照しなくなり、
    //   publication sequence が整合し、crossfade record も閉じるまでの間、退役を保留する。
    //   - 主識別: DSPHandle(slot/generation) と runtimeUuid。DSPCore* は slot CAS の補助に限定。
    //   - Non-RT 専用（Timer / shutdown のみ）。固定容量・動的確保なし。
    //   - 同一個体の重複要求は 1 件へ coalesce（退役要求の非重複）。
    //   - 満杯時は登録を拒否する（退役しない = 安全側。次 tick で再試行）。
    //   - shutdown では本 registry から退役させない。既存の active/fading 明示 retire 経路が
    //     所有権を持ち、本 registry は slot/handle を保持したまま破棄順に任せる（UAF を選ばない）。
    class PendingDSPRetireRegistry
    {
    public:
        static constexpr std::size_t kCapacity = 4;

        struct Entry
        {
            DSPCore* dsp = nullptr;
            convo::isr::DSPHandle handle {};
            convo::isr::CrossfadeId crossfadeId {};
            std::uint64_t runtimeUuid = 0;
            convo::isr::PublicationSequenceId requiredSequence = 0;
            std::uint32_t ticksWaiting = 0;
        };

        struct Counters
        {
            std::uint64_t inserted = 0;
            std::uint64_t coalesced = 0;
            std::uint64_t retired = 0;
            std::uint64_t retiredByTimer = 0;
            std::uint64_t rejectedFull = 0;
            std::uint64_t registrationDeferred = 0;
            std::uint64_t deferredNotReady = 0;
            std::uint64_t retainedAtShutdown = 0;
        };

        // 登録元は MessageThread（Timer）と CoordinatorLoop（DSPTransition）の 2 本だが、
        // どちらも NonRT である。固定容量の排他区間を mutex で保護する。
        // AudioThread からは決して呼ばない（RT 制約に影響しない）。
        [[nodiscard]] bool tryRegister(DSPCore* dsp,
                                       convo::isr::DSPHandle handle,
                                       convo::isr::CrossfadeId crossfadeId,
                                       std::uint64_t runtimeUuid,
                                       convo::isr::PublicationSequenceId requiredSequence) noexcept
        {
            std::lock_guard<std::mutex> lock(mutex_);
            return tryRegisterLocked(dsp, handle, crossfadeId, runtimeUuid, requiredSequence);
        }

        [[nodiscard]] std::size_t pendingCount() const noexcept
        {
            std::lock_guard<std::mutex> lock(mutex_);
            return pendingCountLocked();
        }

        [[nodiscard]] Counters counters() const noexcept
        {
            std::lock_guard<std::mutex> lock(mutex_);
            return counters_;
        }

        // 反復用スナップショット（lock の外で外部関数を呼ぶため）。
        std::size_t snapshot(Entry* out, std::size_t capacity) const noexcept
        {
            std::lock_guard<std::mutex> lock(mutex_);
            std::size_t count = 0;
            for (const auto& entry : entries_)
            {
                if (entry.dsp == nullptr)
                    continue;
                if (count >= capacity)
                    break;
                out[count++] = entry;
            }
            return count;
        }

        // ticksWaiting を 1 進める（key 一致時のみ）。戻り値は更新後の値。
        std::uint32_t bumpTicks(const Entry& key) noexcept
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (auto* entry = findLocked(key))
                return ++entry->ticksWaiting;
            return 0;
        }

        bool setRequiredSequence(const Entry& key, convo::isr::PublicationSequenceId seq) noexcept
        {
            std::lock_guard<std::mutex> lock(mutex_);
            // 識別は個体（dsp）を主とする。handle は補助で、null は「制約なし」として扱う。
            //   coalesce は dsp 一致でも成立するため、findLocked（dsp && handle）だけでは
            //   登録直後の entry に sequence を付与できない場合がある。
            for (auto& entry : entries_)
            {
                if (entry.dsp == nullptr || entry.dsp != key.dsp)
                    continue;
                if (! key.handle.isNull() && ! entry.handle.isNull() && ! (entry.handle == key.handle))
                    continue;
                entry.requiredSequence = seq;
                return true;
            }
            return false;
        }

        // key 一致時のみ entry を取り除く（退役要求の非重複）。
        bool removeIfMatches(const Entry& key) noexcept
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (auto* entry = findLocked(key))
            {
                *entry = Entry {};
                return true;
            }
            return false;
        }

        void noteDeferred() noexcept
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++counters_.deferredNotReady;
        }
        void noteRetired() noexcept
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++counters_.retired;
        }
        void noteRetiredByTimer() noexcept
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++counters_.retired;
            ++counters_.retiredByTimer;
        }
        void noteRegistrationDeferred() noexcept
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++counters_.registrationDeferred;
        }
        void noteRetainedAtShutdown() noexcept
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++counters_.retainedAtShutdown;
        }

        // テスト専用（単一スレッド前提）。ロックを取らない。
        [[nodiscard]] Entry& atForTest(std::size_t index) noexcept { return entries_[index]; }
        // テスト専用: 登録失敗（満杯）を決定的に注入する。製品では常に false。
        void setForceRegistrationFailureForTest(bool on) noexcept { forceRegistrationFailureForTest_ = on; }

    private:
        [[nodiscard]] bool tryRegisterLocked(DSPCore* dsp,
                                             convo::isr::DSPHandle handle,
                                             convo::isr::CrossfadeId crossfadeId,
                                             std::uint64_t runtimeUuid,
                                             convo::isr::PublicationSequenceId requiredSequence) noexcept
        {
            if (dsp == nullptr)
                return false;

            if (forceRegistrationFailureForTest_)
            {
                ++counters_.rejectedFull;
                return false;
            }

            for (auto& entry : entries_)
            {
                if (entry.dsp == nullptr)
                    continue;
                if (entry.dsp == dsp || (! handle.isNull() && entry.handle == handle))
                {
                    entry.requiredSequence = std::max(entry.requiredSequence, requiredSequence);
                    if (entry.runtimeUuid == 0)
                        entry.runtimeUuid = runtimeUuid;
                    if (entry.crossfadeId == convo::isr::CrossfadeId {} && crossfadeId != convo::isr::CrossfadeId {})
                        entry.crossfadeId = crossfadeId;
                    ++counters_.coalesced;
                    return true;
                }
            }

            for (auto& entry : entries_)
            {
                if (entry.dsp != nullptr)
                    continue;
                entry = Entry {};
                entry.dsp = dsp;
                entry.handle = handle;
                entry.crossfadeId = crossfadeId;
                entry.runtimeUuid = runtimeUuid;
                entry.requiredSequence = requiredSequence;
                ++counters_.inserted;
                return true;
            }

            ++counters_.rejectedFull;
            return false;
        }

        [[nodiscard]] std::size_t pendingCountLocked() const noexcept
        {
            std::size_t count = 0;
            for (const auto& entry : entries_)
                if (entry.dsp != nullptr)
                    ++count;
            return count;
        }

        [[nodiscard]] Entry* findLocked(const Entry& key) noexcept
        {
            for (auto& entry : entries_)
            {
                if (entry.dsp == nullptr)
                    continue;
                if (entry.dsp == key.dsp && entry.handle == key.handle)
                    return &entry;
            }
            return nullptr;
        }

        mutable std::mutex mutex_;
        Entry entries_[kCapacity] {};
        Counters counters_ {};
        bool forceRegistrationFailureForTest_ = false;
    };

    // ★ PR-2: IdlePublishAttemptTable — idle publish attempt の metadata 所有権。
    //   key/状態/sequence/reservation token だけを保持し、Pin/World/Lease/Receipt は所有しない。
    //   NonRT 専用。全遷移はリーフロック mutex_ で保護し、mutex_ 内から外部呼出しをしない。
    // IR-2: idle publish attempt の identity/Reserved/Pending/terminal latch はこの table の
    //   mutex 下でのみ遷移し、Pin・World・Receipt の所有権境界を越えない。
    enum class IdlePublishAttemptState : std::uint8_t
    {
        Free,
        Reserved,
        Pending,
    };

    enum class IdlePublishAttemptKeyKind : std::uint8_t
    {
        ActiveBaseline,
        InactiveWorld,
    };

    struct IdlePublishAttemptKey
    {
        IdlePublishAttemptKeyKind kind = IdlePublishAttemptKeyKind::InactiveWorld;
        std::uint64_t value = 0;

        [[nodiscard]] bool operator== (const IdlePublishAttemptKey& other) const noexcept
        {
            return kind == other.kind && value == other.value;
        }
    };

    enum class IdlePublishAttemptOutcome : std::uint8_t
    {
        EnqueuedNew,
        EnqueuedNewBindRejected,
        AlreadyPendingBaseline,
        AlreadyPendingInactiveWorld,
        RejectedReentrantInProgress,
        RejectedIdentityConflict,
        RejectedSequenceConflict,
        RejectedBaselineIdentityExhausted,
        RejectedShutdown,
        RejectedNoDeferredRequest,
        RejectedDeferredStale,
        RejectedInvalidWorldSequence,
        RejectedCapacityFull,
        RejectedIdentityMismatch,
        RejectedPinUnavailable,
        RejectedLeaseUnavailable,
        RejectedBuildFailed,
        RejectedInvalidPin,
        RejectedPinRegistryFull,
        RejectedPinRegistryClosed,
        RejectedPinRegistryExhausted,
        RejectedEnqueueFailed,
    };

    struct IdlePublishAttemptResult
    {
        IdlePublishAttemptOutcome outcome = IdlePublishAttemptOutcome::RejectedShutdown;
        convo::isr::PublicationSequenceId sequenceId = 0;
    };

    struct IdlePublishAttemptEntry
    {
        IdlePublishAttemptState state = IdlePublishAttemptState::Free;
        IdlePublishAttemptKey key {};
        convo::isr::PublicationSequenceId publishSequence = 0;
        std::uint64_t reservationGeneration = 0;
    };

    struct IdlePublishAttemptReservation
    {
        std::size_t slot = 0;
        std::uint64_t generation = 0;
        IdlePublishAttemptKey key {};
    };

    struct IdlePublishAttemptBaseline
    {
        bool active = false;
        std::uint64_t baselineId = 0;
    };

    struct IdlePublishWakeBaseline
    {
        bool active = false;
        std::uint64_t fadingRuntimeUuid = 0;
        std::uintptr_t fadingDspAddress = 0;
        convo::isr::PublicationSequenceId fadingWorldSequence = 0;
        std::uint64_t attachedBaselineId = 0;
    };

    // ★ PR-2: C7 採番結果。UINT64_MAX は有効な最終 ID として一度だけ割り当てる。
    struct IdlePublishBaselineAllocation
    {
        bool allocated = false;
        std::uint64_t id = 0;
    };

    class IdlePublishAttemptTable
    {
    public:
        static constexpr std::size_t kCapacity = 8;

        enum class BindOutcome : std::uint8_t
        {
            Bound,
            RejectedTerminal,
            StaleReservation,
            InvalidSequence,
            SequenceConflict,
        };

        enum class CompletionOutcome : std::uint8_t
        {
            Completed,
            NoMatch,
        };

        struct ReserveResult
        {
            IdlePublishAttemptResult result {};
            IdlePublishAttemptReservation reservation {};
            bool reservedFlag = false;

            [[nodiscard]] bool reserved() const noexcept { return reservedFlag; }
        };

        struct Snapshot
        {
            bool terminalShutdown = false;
            std::array<IdlePublishAttemptEntry, kCapacity> entries {};
            std::size_t reservedCount = 0;
            std::size_t pendingCount = 0;
            std::size_t occupiedCount = 0;
        };

        // 判定順: terminal → Reserved 存在 → key 有効性 → 同一 key Pending duplicate
        //        → baseline 凍結ラッチ → 容量。eviction は行わない。
        [[nodiscard]] ReserveResult tryReserve (const IdlePublishAttemptKey& key,
                                                bool baselineFrozen) noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            ReserveResult out {};

            if (terminalShutdown_)
            {
                out.result = { IdlePublishAttemptOutcome::RejectedShutdown, 0 };
                return out;
            }

            for (const auto& entry : entries_)
            {
                if (entry.state == IdlePublishAttemptState::Reserved)
                {
                    out.result = { IdlePublishAttemptOutcome::RejectedReentrantInProgress, 0 };
                    return out;
                }
            }

            IdlePublishAttemptOutcome keyRejection = IdlePublishAttemptOutcome::RejectedIdentityConflict;

            if (! keyIsValid (key, keyRejection))
            {
                out.result = { keyRejection, 0 };
                return out;
            }

            std::size_t duplicateCount = 0;
            convo::isr::PublicationSequenceId duplicateSeq = 0;

            for (const auto& entry : entries_)
            {
                if (entry.state == IdlePublishAttemptState::Pending && entry.key == key)
                {
                    ++duplicateCount;
                    duplicateSeq = entry.publishSequence;
                }
            }

            if (duplicateCount > 1)
            {
                out.result = { IdlePublishAttemptOutcome::RejectedIdentityConflict, 0 };
                return out;
            }

            if (duplicateCount == 1)
            {
                const auto outcome = (key.kind == IdlePublishAttemptKeyKind::ActiveBaseline)
                    ? IdlePublishAttemptOutcome::AlreadyPendingBaseline
                    : IdlePublishAttemptOutcome::AlreadyPendingInactiveWorld;
                out.result = { outcome, duplicateSeq };
                return out;
            }

            if (baselineFrozen)
            {
                out.result = { IdlePublishAttemptOutcome::RejectedBaselineIdentityExhausted, 0 };
                return out;
            }

            std::size_t freeSlot = kCapacity;
            std::size_t occupied = 0;

            for (std::size_t i = 0; i < kCapacity; ++i)
            {
                if (entries_[i].state != IdlePublishAttemptState::Free)
                    ++occupied;
                else if (freeSlot == kCapacity)
                    freeSlot = i;
            }

            if (occupied >= kCapacity || freeSlot == kCapacity)
            {
                out.result = { IdlePublishAttemptOutcome::RejectedCapacityFull, 0 };
                return out;
            }

            if (nextReservationGeneration_ == 0)
            {
                out.result = { IdlePublishAttemptOutcome::RejectedIdentityConflict, 0 };
                return out;
            }

            const std::uint64_t generation = nextReservationGeneration_;
            nextReservationGeneration_ = (generation == std::numeric_limits<std::uint64_t>::max())
                ? 0
                : generation + 1;

            auto& slot = entries_[freeSlot];
            slot = IdlePublishAttemptEntry {};
            slot.state = IdlePublishAttemptState::Reserved;
            slot.key = key;
            slot.publishSequence = 0;
            slot.reservationGeneration = generation;

            out.reservation = { freeSlot, generation, key };
            out.result = { IdlePublishAttemptOutcome::EnqueuedNew, 0 };
            out.reservedFlag = true;
            return out;
        }

        [[nodiscard]] BindOutcome bindPending (const IdlePublishAttemptReservation& token,
                                               convo::isr::PublicationSequenceId seq) noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);

            if (terminalShutdown_)
                return BindOutcome::RejectedTerminal;

            if (seq == 0)
                return BindOutcome::InvalidSequence;

            if (token.slot >= kCapacity)
                return BindOutcome::StaleReservation;

            auto& slot = entries_[token.slot];

            if (slot.state != IdlePublishAttemptState::Reserved
                || slot.reservationGeneration != token.generation
                || ! (slot.key == token.key))
                return BindOutcome::StaleReservation;

            for (const auto& entry : entries_)
            {
                if (entry.state == IdlePublishAttemptState::Pending
                    && entry.publishSequence == seq)
                    return BindOutcome::SequenceConflict;
            }

            slot.state = IdlePublishAttemptState::Pending;
            slot.publishSequence = seq;
            return BindOutcome::Bound;
        }

        void cancelReservation (const IdlePublishAttemptReservation& token) noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);

            if (token.slot >= kCapacity)
                return;

            auto& slot = entries_[token.slot];

            if (slot.state == IdlePublishAttemptState::Reserved
                && slot.reservationGeneration == token.generation
                && slot.key == token.key)
                slot = IdlePublishAttemptEntry {};
        }

        [[nodiscard]] CompletionOutcome completeOnReceipt (
            convo::isr::PublicationSequenceId seq) noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);

            if (terminalShutdown_ || seq == 0)
                return CompletionOutcome::NoMatch;

            std::size_t matchCount = 0;
            std::size_t matchIndex = 0;

            for (std::size_t i = 0; i < kCapacity; ++i)
            {
                if (entries_[i].state == IdlePublishAttemptState::Pending
                    && entries_[i].publishSequence == seq)
                {
                    ++matchCount;
                    matchIndex = i;
                }
            }

            if (matchCount != 1)
                return CompletionOutcome::NoMatch;

            entries_[matchIndex] = IdlePublishAttemptEntry {};
            return CompletionOutcome::Completed;
        }

        void terminalDiscardForShutdown() noexcept
        {
            // Transition:
            // Open -> TerminalShutdown (idempotent, irreversible)
            const std::lock_guard<std::mutex> lock (mutex_);
            terminalShutdown_ = true;

            for (auto& entry : entries_)
                entry = IdlePublishAttemptEntry {};
        }

        [[nodiscard]] bool hasReservedEntry() const noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);

            for (const auto& entry : entries_)
                if (entry.state == IdlePublishAttemptState::Reserved)
                    return true;

            return false;
        }

        // PR2_J §1: 統一 API 名 hasSequenceConflict(candidateSeq)。table を変更せず、
        //   Pending の publishSequence が候補 seq と衝突するかをリーフロックで照会する。
        [[nodiscard]] bool hasSequenceConflict (
            convo::isr::PublicationSequenceId candidateSeq) const noexcept
        {
            if (candidateSeq == 0)
                return false;

            const std::lock_guard<std::mutex> lock (mutex_);

            for (const auto& entry : entries_)
                if (entry.state == IdlePublishAttemptState::Pending
                    && entry.publishSequence == candidateSeq)
                    return true;

            return false;
        }

        [[nodiscard]] Snapshot snapshot() const noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            Snapshot out {};
            out.terminalShutdown = terminalShutdown_;
            out.entries = entries_;

            for (const auto& entry : entries_)
            {
                if (entry.state == IdlePublishAttemptState::Reserved)
                    ++out.reservedCount;
                else if (entry.state == IdlePublishAttemptState::Pending)
                    ++out.pendingCount;
                if (entry.state != IdlePublishAttemptState::Free)
                    ++out.occupiedCount;
            }

            return out;
        }

    private:
        friend class ::DeferredPublicationTestAccess;
        friend struct ::IdlePublishAttemptTestAccess;

        [[nodiscard]] static bool keyIsValid (
            const IdlePublishAttemptKey& key,
            IdlePublishAttemptOutcome& rejection) noexcept
        {
            if (key.kind == IdlePublishAttemptKeyKind::ActiveBaseline)
            {
                if (key.value == 0)
                {
                    rejection = IdlePublishAttemptOutcome::RejectedIdentityConflict;
                    return false;
                }
                return true;
            }

            if (key.kind == IdlePublishAttemptKeyKind::InactiveWorld)
            {
                if (key.value == 0)
                {
                    rejection = IdlePublishAttemptOutcome::RejectedInvalidWorldSequence;
                    return false;
                }
                return true;
            }

            rejection = IdlePublishAttemptOutcome::RejectedIdentityConflict;
            return false;
        }

        mutable std::mutex mutex_;
        std::array<IdlePublishAttemptEntry, kCapacity> entries_ {};
        bool terminalShutdown_ = false;
        std::uint64_t nextReservationGeneration_ = 1;
    };

    // ★ PR-2: 予約後の Reserved を全終了経路で確実に返却する RAII ガード。
    //   bind 成功時は commit()。G/T は保持しない（外部呼出しとデッドロックしない）。
    // IR-2: Reserved は bind 成功で Pending へ確定するまでこの guard が所有し、
    //   失敗時の cancel は自分の token に一致する Reserved だけを Free にする。
    class IdlePublishReservationGuard
    {
    public:
        IdlePublishReservationGuard (IdlePublishAttemptTable& table,
                                     const IdlePublishAttemptReservation& token) noexcept
            : table_ (&table), token_ (token), active_ (true) {}

        IdlePublishReservationGuard (const IdlePublishReservationGuard&) = delete;
        IdlePublishReservationGuard& operator= (const IdlePublishReservationGuard&) = delete;

        void commit() noexcept { active_ = false; }

        ~IdlePublishReservationGuard() noexcept
        {
            if (active_ && table_ != nullptr)
                table_->cancelReservation (token_);
        }

    private:
        IdlePublishAttemptTable* table_ = nullptr;
        IdlePublishAttemptReservation token_ {};
        bool active_ = false;
    };

    // ★ PR-2: enqueue 成功 Outcome 判定（wrapper の伝播はこの 2 値だけ）。
    [[nodiscard]] static constexpr bool isIdlePublishEnqueuedOutcome (
        IdlePublishAttemptOutcome outcome) noexcept
    {
        return outcome == IdlePublishAttemptOutcome::EnqueuedNew
            || outcome == IdlePublishAttemptOutcome::EnqueuedNewBindRejected;
    }

    // ★ PR-1 (R5R2_43): PinToken の値型。プロセス内 anchor、Registry epoch、
    //   entry generation の 3 フィールドを値で保持する。token 全体の atomic CAS は行わない。
    struct PinToken
    {
        std::uint64_t processAnchorId = 0;
        std::uint64_t registryEpoch = 0;
        std::uint64_t generation = 0;

        [[nodiscard]] bool operator== (const PinToken&) const noexcept = default;
    };

    static_assert(sizeof(PinToken) == 24,
                  "PinToken must be exactly 24 bytes (three uint64_t fields)");
    static_assert(std::is_trivially_copyable_v<PinToken>,
                  "PinToken must be trivially copyable");

    enum class ReleaseByTokenOutcome : std::uint8_t
    {
        Released,
        StaleToken,
        InvalidToken,
        CrossRegistryToken,
        UnissuedGeneration,
        RetentionPending
    };

    enum class TryInsertOutcome : std::uint8_t
    {
        Inserted,
        InvalidArgument,
        RejectedAdmissionClosed,
        RejectedFull,
        RejectedGenerationExhausted,
        RejectedEpochUnavailable
    };

    enum class ReleaseReason : std::uint8_t
    {
        EnqueueFailure,
        ReceiptCompleted,
        ShutdownDrain
    };

    // ★ PR-2: Pin Registry 拒否戻り値の一意な Outcome 写像。
    [[nodiscard]] static constexpr IdlePublishAttemptOutcome idlePublishOutcomeForPinInsertOutcome (
        TryInsertOutcome outcome) noexcept
    {
        switch (outcome)
        {
            case TryInsertOutcome::Inserted:
                return IdlePublishAttemptOutcome::EnqueuedNew;
            case TryInsertOutcome::InvalidArgument:
                return IdlePublishAttemptOutcome::RejectedInvalidPin;
            case TryInsertOutcome::RejectedFull:
                return IdlePublishAttemptOutcome::RejectedPinRegistryFull;
            case TryInsertOutcome::RejectedAdmissionClosed:
                return IdlePublishAttemptOutcome::RejectedPinRegistryClosed;
            case TryInsertOutcome::RejectedGenerationExhausted:
            case TryInsertOutcome::RejectedEpochUnavailable:
                return IdlePublishAttemptOutcome::RejectedPinRegistryExhausted;
        }

        return IdlePublishAttemptOutcome::RejectedInvalidPin;
    }

private:
    // プロセス内 anchor は C++20 inline 関数内 local static で 1 個だけ生成する。
    // OS handle、file、共有 mapping は使わない。
    // Standards 例外の承認状態: static mutable 例外は Owner 判断待ち（未承認）。
    // 範囲・条件・承認状態は R5R2_43 §10.3 を参照。
    struct PinRegistryAnchor
    {
        std::mutex mutex;
        std::uint64_t anchorId = 0;
        std::uint64_t nextEpoch = 1;
        std::uint64_t highestIssuedEpoch = 0;

        PinRegistryAnchor() noexcept
            : anchorId (static_cast<std::uint64_t> (
                  reinterpret_cast<std::uintptr_t> (this)))
        {
            if (anchorId == 0)
                anchorId = 1;
        }

        PinRegistryAnchor (const PinRegistryAnchor&) = delete;
        PinRegistryAnchor& operator= (const PinRegistryAnchor&) = delete;
    };

    static PinRegistryAnchor& processPinRegistryAnchor() noexcept
    {
        static PinRegistryAnchor anchor;
        return anchor;
    }

    static bool processAnchorEpochWasIssued (std::uint64_t epoch) noexcept
    {
        auto& anchor = processPinRegistryAnchor();
        const std::lock_guard<std::mutex> lock (anchor.mutex);
        return epoch != 0 && epoch <= anchor.highestIssuedEpoch;
    }

public:
    // ★ PR-1 (R5R2_43): Pending Publish Pin Registry。
    //   idle World の enqueue から commit（Receipt watermark 到達）まで DSPCore の寿命を保持する。
    //   Receipt timeout は解放条件にしない。解放は token の active entry 一致と
    //   LifecycleState（AdmissionOpen / AdmissionClosed / JoinFailedRetained / ShutdownDrained）で管理する。
    //   Non-RT 専用（Timer と shutdown が競合するため mutex で排他する）。
    //   ★ メンバ宣言は dspHandleRuntime_ より後（PIN-4: 破棄順で registry が先）。
    class PendingPublishPinRegistry
    {
    private:
        struct PinRegistryEpochProbe
        {
            bool (*wasIssued)(std::uint64_t) noexcept = nullptr;
        };

    public:
        using PinToken = AudioEngine::PinToken;
        using ReleaseByTokenOutcome = AudioEngine::ReleaseByTokenOutcome;
        using TryInsertOutcome = AudioEngine::TryInsertOutcome;
        using ReleaseReason = AudioEngine::ReleaseReason;

        enum class LifecycleState : std::uint8_t
        {
            AdmissionOpen = 0,
            AdmissionClosed,
            JoinFailedRetained,
            ShutdownDrained
        };

        enum class MarkJoinFailureOutcome : std::uint8_t
        {
            Applied = 0,
            AlreadyRetained,
            RejectedTerminal
        };

        enum class FinalDrainOutcome : std::uint8_t
        {
            Drained = 0,
            AlreadyDrained,
            RejectedState,
            RejectedProof,
            Incomplete
        };

    private:
        // PR-4a: test-access issuer. Production build では前方宣言のみで定義されない。
        struct JoinProofIssuer;

    public:
        // PR-4a: final drain capability value type. 有効な token はテスト用 issuer だけが
        // 発行する。PR-4b で production join proof issuer を接続し、producer join 確認の
        // 責任も PR-4b 側で持つ。同一 Registry / shutdown attempt 内の再利用は許可し、
        // final drain 自体の冪等性で二回目以降の no-op を保証する。
        class JoinProofToken
        {
        public:
            JoinProofToken() noexcept = default;
            JoinProofToken (const JoinProofToken&) noexcept = default;
            JoinProofToken& operator= (const JoinProofToken&) noexcept = default;

            [[nodiscard]] bool matches (std::uint64_t expectedRegistryInstanceId,
                                        std::uint64_t expectedProcessAnchorId,
                                        std::uint64_t expectedRegistryEpoch,
                                        std::uint64_t expectedShutdownAttemptId) const noexcept
            {
                return issuerId_ != 0
                    && issuerId_ == expectedIssuerId()
                    && registryInstanceId_ != 0
                    && registryInstanceId_ == expectedRegistryInstanceId
                    && processAnchorId_ == expectedProcessAnchorId
                    && registryEpoch_ == expectedRegistryEpoch
                    && shutdownAttemptId_ == expectedShutdownAttemptId;
            }

        private:
            friend struct JoinProofIssuer;

            struct Binding
            {
                std::uint64_t issuerId = 0;
                std::uint64_t registryInstanceId = 0;
                std::uint64_t processAnchorId = 0;
                std::uint64_t registryEpoch = 0;
                std::uint64_t shutdownAttemptId = 0;
            };

            explicit JoinProofToken (Binding binding) noexcept
                : issuerId_ (binding.issuerId)
                , registryInstanceId_ (binding.registryInstanceId)
                , processAnchorId_ (binding.processAnchorId)
                , registryEpoch_ (binding.registryEpoch)
                , shutdownAttemptId_ (binding.shutdownAttemptId)
            {
            }

            [[nodiscard]] static std::uint64_t expectedIssuerId() noexcept
            {
                static const std::uint8_t issuerIdentity = 0;
                return static_cast<std::uint64_t> (
                    reinterpret_cast<std::uintptr_t> (&issuerIdentity));
            }

            std::uint64_t issuerId_ = 0;
            std::uint64_t registryInstanceId_ = 0;
            std::uint64_t processAnchorId_ = 0;
            std::uint64_t registryEpoch_ = 0;
            std::uint64_t shutdownAttemptId_ = 0;
        };

        static constexpr std::size_t kCapacity = 8;

        struct Counters
        {
            std::uint64_t inserted = 0;
            std::uint64_t releasedByReceipt = 0;
            std::uint64_t releasedByShutdown = 0;
            std::uint64_t rejectedFull = 0;
            std::uint64_t rejectedShutdown = 0;
            std::uint64_t removedByEnqueueFailure = 0;
            std::uint64_t maxPending = 0;
        };

        PendingPublishPinRegistry() noexcept
        {
            auto& anchor = processPinRegistryAnchor();
            const std::lock_guard<std::mutex> lock (anchor.mutex);

            processAnchorId_ = anchor.anchorId;

            if (anchor.nextEpoch == 0)
            {
                registryEpoch_ = 0;
                epochAvailable_ = false;
            }
            else
            {
                registryEpoch_ = anchor.nextEpoch;
                epochAvailable_ = true;
                anchor.highestIssuedEpoch = registryEpoch_;

                if (registryEpoch_ == std::numeric_limits<std::uint64_t>::max())
                    anchor.nextEpoch = 0;
                else
                    anchor.nextEpoch = registryEpoch_ + 1;
            }

            epochProbe_.wasIssued = &AudioEngine::processAnchorEpochWasIssued;
            initialiseRegistryInstanceId();
        }

#if defined(CONVOPEQ_PENDING_PUBLISH_PIN_REGISTRY_TEST_ACCESS) && CONVOPEQ_PENDING_PUBLISH_PIN_REGISTRY_TEST_ACCESS
        friend struct PendingPublishPinRegistryTestAccess;
#endif

    private:
#if defined(CONVOPEQ_PENDING_PUBLISH_PIN_REGISTRY_TEST_ACCESS) && CONVOPEQ_PENDING_PUBLISH_PIN_REGISTRY_TEST_ACCESS
        struct PinRegistryIdentity
        {
            std::uint64_t anchorId = 0;
            std::uint64_t registryEpoch = 0;
        };

        PendingPublishPinRegistry (PinRegistryIdentity identity,
                                   PinRegistryEpochProbe epochProbe,
                                   bool epochAvailable,
                                   std::uint64_t nextGeneration,
                                   std::uint64_t highestIssuedGeneration,
                                   bool generationExhausted,
                                   LifecycleState lifecycleState) noexcept
            : processAnchorId_ (identity.anchorId)
            , registryEpoch_ (identity.registryEpoch)
            , epochProbe_ (epochProbe)
            , epochAvailable_ (epochAvailable)
            , nextGeneration_ (nextGeneration)
            , highestIssuedGeneration_ (highestIssuedGeneration)
            , generationExhausted_ (generationExhausted)
            , lifecycleState_ (lifecycleState)
        {
            initialiseRegistryInstanceId();

            if (lifecycleState_ == LifecycleState::JoinFailedRetained
                || lifecycleState_ == LifecycleState::ShutdownDrained)
            {
                shutdownAttemptId_ = 1u;
                nextShutdownAttemptId_ = 2u;
            }
        }

        struct JoinProofIssuer
        {
            [[nodiscard]] static JoinProofToken make (const PendingPublishPinRegistry& registry,
                                                      std::uint64_t shutdownAttemptId,
                                                      bool wrongIssuer) noexcept
            {
                JoinProofToken::Binding binding {};
                const auto expectedIssuer = JoinProofToken::expectedIssuerId();
                binding.issuerId = wrongIssuer ? (expectedIssuer ^ 1u) : expectedIssuer;
                binding.registryInstanceId = registry.registryInstanceId_;
                binding.processAnchorId = registry.processAnchorId_;
                binding.registryEpoch = registry.registryEpoch_;
                binding.shutdownAttemptId = shutdownAttemptId;
                return JoinProofToken { binding };
            }

            [[nodiscard]] static JoinProofToken issue (
                const PendingPublishPinRegistry& registry,
                std::uint64_t shutdownAttemptId) noexcept
            {
                return make (registry, shutdownAttemptId, false);
            }

            [[nodiscard]] static JoinProofToken issueWrongIssuer (
                const PendingPublishPinRegistry& registry,
                std::uint64_t shutdownAttemptId) noexcept
            {
                return make (registry, shutdownAttemptId, true);
            }
        };

        bool setEntryTokenForTest (std::size_t index, const PinToken& token) noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            if (index >= count_)
                return false;

            entries_[index].token = token;
            return true;
        }

        // 事前検証は完了したが、production では失敗不能な解放開始前に Incomplete を
        // 返す test-access 専用 seam。pin は 1 件も解放しない。
        [[nodiscard]] FinalDrainOutcome finalDrainWithPreReleaseFailureForTest (
            const JoinProofToken& joinProof) noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            return finalDrainForShutdownLocked<true> (joinProof);
        }
#endif

    public:

        // 成功時だけ pin を entry へ move し、有効 token を outToken へ書く。
        // 失敗時は outToken = PinToken{}、pin 非 move、generation 未消費。
        [[nodiscard]] TryInsertOutcome tryInsert (convo::isr::PublicationSequenceId seqId,
                                                  convo::isr::DSPHandlePin& pin,
                                                  PinToken& outToken) noexcept
        {
            outToken = PinToken {};

            if (seqId == 0 || ! pin)
                return TryInsertOutcome::InvalidArgument;

            const std::lock_guard<std::mutex> lock (mutex_);

            if (lifecycleState_ != LifecycleState::AdmissionOpen)
            {
                ++counters_.rejectedShutdown;
                return TryInsertOutcome::RejectedAdmissionClosed;
            }

            if (count_ >= kCapacity)
            {
                ++counters_.rejectedFull;
                return TryInsertOutcome::RejectedFull;
            }

            if (generationExhausted_ || nextGeneration_ == 0)
                return TryInsertOutcome::RejectedGenerationExhausted;

            if (! epochAvailable_ || registryEpoch_ == 0 || processAnchorId_ == 0)
                return TryInsertOutcome::RejectedEpochUnavailable;

            const std::uint64_t generation = nextGeneration_;
            const PinToken token { processAnchorId_, registryEpoch_, generation };

            entries_[count_].seqId = seqId;
            entries_[count_].token = token;
            entries_[count_].pin = std::move (pin);
            ++count_;

            nextGeneration_ = (generation == std::numeric_limits<std::uint64_t>::max())
                                  ? 0
                                  : generation + 1;
            generationExhausted_ =
                (generation == std::numeric_limits<std::uint64_t>::max());
            if (generation > highestIssuedGeneration_)
                highestIssuedGeneration_ = generation;

            outToken = token;
            ++counters_.inserted;
            if (count_ > counters_.maxPending)
                counters_.maxPending = count_;

            return TryInsertOutcome::Inserted;
        }

        [[nodiscard]] ReleaseByTokenOutcome releaseByToken (const PinToken& token,
                                                            ReleaseReason reason) noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            return releaseEntryByTokenLocked (token, reason);
        }

        // Transition:
        // AdmissionOpen -> AdmissionClosed
        // AdmissionClosed / JoinFailedRetained / ShutdownDrained -> unchanged (idempotent)
        void closeNewEntryAdmission() noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            if (lifecycleState_ == LifecycleState::AdmissionOpen)
                lifecycleState_ = LifecycleState::AdmissionClosed;
        }

        // Transition:
        // AdmissionOpen -> JoinFailedRetained (Applied)
        // AdmissionClosed -> JoinFailedRetained (Applied)
        // JoinFailedRetained -> JoinFailedRetained (AlreadyRetained, no-op)
        // ShutdownDrained -> ShutdownDrained (RejectedTerminal, no-op)
        // RejectedTerminal is a normal outcome; it is not an assertion.
        [[nodiscard]] MarkJoinFailureOutcome markJoinFailurePinsRetained() noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);

            switch (lifecycleState_)
            {
                case LifecycleState::AdmissionOpen:
                case LifecycleState::AdmissionClosed:
                    lifecycleState_ = LifecycleState::JoinFailedRetained;
                    shutdownAttemptId_ = nextShutdownAttemptId_;
                    ++nextShutdownAttemptId_;
                    return MarkJoinFailureOutcome::Applied;

                case LifecycleState::JoinFailedRetained:
                    return MarkJoinFailureOutcome::AlreadyRetained;

                case LifecycleState::ShutdownDrained:
                    return MarkJoinFailureOutcome::RejectedTerminal;
            }

            return MarkJoinFailureOutcome::RejectedTerminal;
        }

        // 完了済み（isCompleted(seqId) == true）の entry だけを token helper で解放する。
        // isCompleted は Non-RT の述語（Timer から waitForPublishReceipt(seq, 0) を渡す）。
        // ロック順: registry mutex -> Receipt waiter mutex の一方向のみ。
        template <typename IsCompleted>
        std::size_t drainCompletedNonRt (IsCompleted&& isCompleted) noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);

            if (lifecycleState_ == LifecycleState::JoinFailedRetained)
                return 0;

            std::size_t removed = 0;

            for (std::size_t i = 0; i < count_; )
            {
                if (! isCompleted (entries_[i].seqId))
                {
                    ++i;
                    continue;
                }

                const PinToken token = entries_[i].token;
                const auto outcome =
                    releaseEntryByTokenLocked (token, ReleaseReason::ReceiptCompleted);

                if (outcome == ReleaseByTokenOutcome::Released)
                    ++removed;
                else
                    ++i;
            }

            return removed;
        }

        // Shutdown 専用。全件を同じ token helper で解放し、drain 完了後にだけ
        // ShutdownDrained へ遷移する。JoinFailedRetained 中は解放しない。
        // Transition:
        // AdmissionOpen -> AdmissionClosed -> ShutdownDrained (after all active entries are released and count_ == 0)
        // AdmissionClosed -> ShutdownDrained (same; requires count_ == 0)
        // JoinFailedRetained -> JoinFailedRetained (returns without release; no ShutdownDrained transition)
        // ShutdownDrained -> ShutdownDrained (idempotent no-op)
        void drainAllForShutdown() noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);

            if (lifecycleState_ == LifecycleState::AdmissionOpen)
                lifecycleState_ = LifecycleState::AdmissionClosed;

            if (lifecycleState_ == LifecycleState::ShutdownDrained
                || lifecycleState_ == LifecycleState::JoinFailedRetained)
                return;

            while (count_ > 0)
            {
                const PinToken token = entries_[0].token;
                const auto outcome =
                    releaseEntryByTokenLocked (token, ReleaseReason::ShutdownDrain);

                if (outcome != ReleaseByTokenOutcome::Released)
                    return;
            }

            // count_ == 0 confirmation after all entries are removed.
            // cppcheck-suppress knownConditionTrueFalse
            if (count_ != 0)
                return;

            lifecycleState_ = LifecycleState::ShutdownDrained;
        }

        // Join 成功証明を必須とする final drain。検証・全 entry 事前検証・解放・
        // count_==0 確認・遷移を同一 mutex 区間で行う。token は同一 Registry /
        // shutdown attempt に対して再利用可能で、二回目は AlreadyDrained no-op。
        [[nodiscard]] FinalDrainOutcome finalDrainForShutdown (const JoinProofToken& joinProof) noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            return finalDrainForShutdownLocked<false> (joinProof);
        }

        [[nodiscard]] std::size_t pendingCount() const noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            return count_;
        }

        [[nodiscard]] Counters counters() const noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            return counters_;
        }

        [[nodiscard]] bool admissionClosed() const noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            return lifecycleState_ != LifecycleState::AdmissionOpen;
        }

        [[nodiscard]] bool shutdownDrained() const noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            return lifecycleState_ == LifecycleState::ShutdownDrained;
        }

        [[nodiscard]] bool joinFailurePinsRetained() const noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            return lifecycleState_ == LifecycleState::JoinFailedRetained;
        }

    private:
        [[nodiscard]] LifecycleState lifecycleState() const noexcept
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            return lifecycleState_;
        }

        struct Entry
        {
            convo::isr::PublicationSequenceId seqId = 0;
            PinToken token {};

            convo::isr::DSPHandlePin pin;
        };

        // 呼出し側が Registry mutex を保持している前提の共通 helper。
        [[nodiscard]] ReleaseByTokenOutcome releaseEntryByTokenLocked (
            const PinToken& token, ReleaseReason reason) noexcept
        {
            if (token.processAnchorId == 0
                || token.registryEpoch == 0
                || token.generation == 0
                || token.processAnchorId != processAnchorId_)
            {
                return ReleaseByTokenOutcome::InvalidToken;
            }

            if (token.registryEpoch != registryEpoch_)
            {
                const bool issued = epochProbe_.wasIssued != nullptr
                                 && epochProbe_.wasIssued (token.registryEpoch);
                return issued ? ReleaseByTokenOutcome::CrossRegistryToken
                              : ReleaseByTokenOutcome::InvalidToken;
            }

            for (std::size_t i = 0; i < count_; ++i)
            {
                if (! (entries_[i].token == token))
                    continue;

                if (lifecycleState_ == LifecycleState::JoinFailedRetained)
                    return ReleaseByTokenOutcome::RetentionPending;

                releaseEntryAtLocked (i, reason);
                return ReleaseByTokenOutcome::Released;
            }

            if (token.generation > highestIssuedGeneration_)
                return ReleaseByTokenOutcome::UnissuedGeneration;

            return ReleaseByTokenOutcome::StaleToken;
        }

        // 事前検証済みの entry を 1 件だけ解放する失敗不能 helper。
        // pin/token/seq の消去と圧縮、count_ 減算、理由別 counter 更新だけを行う。
        void releaseEntryAtLocked (std::size_t index, ReleaseReason reason) noexcept
        {
            entries_[index].pin = convo::isr::DSPHandlePin {};
            entries_[index].token = PinToken {};
            entries_[index].seqId = 0;

            if (index != count_ - 1)
                entries_[index] = std::move (entries_[count_ - 1]);

            entries_[count_ - 1] = Entry {};
            --count_;

            switch (reason)
            {
                case ReleaseReason::EnqueueFailure:
                    ++counters_.removedByEnqueueFailure;
                    break;
                case ReleaseReason::ReceiptCompleted:
                    ++counters_.releasedByReceipt;
                    break;
                case ReleaseReason::ShutdownDrain:
                    ++counters_.releasedByShutdown;
                    break;
                default:
                    break;
            }
        }

        void initialiseRegistryInstanceId() noexcept
        {
            registryInstanceId_ = static_cast<std::uint64_t> (
                reinterpret_cast<std::uintptr_t> (this));
        }

        [[nodiscard]] bool isValidJoinProofLocked (const JoinProofToken& joinProof) const noexcept
        {
            return joinProof.matches (registryInstanceId_, processAnchorId_,
                                      registryEpoch_, shutdownAttemptId_);
        }

        // 最初の pin を解放する前に全 entry を検証する。ここで失敗した場合は
        // pin・entry・counter・状態を一切変更しない。
        [[nodiscard]] bool allEntriesValidForFinalDrainLocked() const noexcept
        {
            if (count_ > kCapacity)
                return false;

            for (std::size_t i = 0; i < count_; ++i)
            {
                const auto& entry = entries_[i];
                if (entry.seqId == 0 || ! static_cast<bool> (entry.pin))
                    return false;

                if (entry.token.processAnchorId == 0
                    || entry.token.registryEpoch == 0
                    || entry.token.generation == 0)
                    return false;

                if (entry.token.processAnchorId != processAnchorId_
                    || entry.token.registryEpoch != registryEpoch_
                    || entry.token.generation > highestIssuedGeneration_)
                    return false;

                if (nextGeneration_ != 0 && entry.token.generation >= nextGeneration_)
                    return false;

                for (std::size_t j = 0; j < i; ++j)
                {
                    // cppcheck-suppress useStlAlgorithm
                    if (entries_[j].token == entry.token)
                        return false;
                }
            }

            return true;
        }

        // 呼出し側が Registry mutex を保持している前提。
        // 事前検証後は失敗不能な releaseEntryAtLocked だけを実行する。
        // TestFailAfterPrevalidation は test-access の事前検証後・初回解放前の
        // 失敗確認専用で、production は false のみをインスタンス化する。
        template <bool TestFailAfterPrevalidation = false>
        [[nodiscard]] FinalDrainOutcome finalDrainForShutdownLocked (
            const JoinProofToken& joinProof) noexcept
        {
            if (! isValidJoinProofLocked (joinProof))
                return FinalDrainOutcome::RejectedProof;

            if (lifecycleState_ == LifecycleState::ShutdownDrained)
                return FinalDrainOutcome::AlreadyDrained;

            if (lifecycleState_ != LifecycleState::JoinFailedRetained)
                return FinalDrainOutcome::RejectedState;

            if (! allEntriesValidForFinalDrainLocked())
                return FinalDrainOutcome::Incomplete;

#if defined(CONVOPEQ_PENDING_PUBLISH_PIN_REGISTRY_TEST_ACCESS) && CONVOPEQ_PENDING_PUBLISH_PIN_REGISTRY_TEST_ACCESS
            if constexpr (TestFailAfterPrevalidation)
                return FinalDrainOutcome::Incomplete;
#endif
            while (count_ > 0)
                releaseEntryAtLocked (0, ReleaseReason::ShutdownDrain);

            // count_ == 0 confirmation after all entries are removed.
            // cppcheck-suppress knownConditionTrueFalse
            if (count_ != 0)
                return FinalDrainOutcome::Incomplete;

            lifecycleState_ = LifecycleState::ShutdownDrained;
            return FinalDrainOutcome::Drained;
        }

        std::uint64_t processAnchorId_ = 0;
        std::uint64_t registryEpoch_ = 0;
        PinRegistryEpochProbe epochProbe_ {};
        bool epochAvailable_ = false;
        std::uint64_t nextGeneration_ = 1;
        std::uint64_t highestIssuedGeneration_ = 0;
        bool generationExhausted_ = false;
        LifecycleState lifecycleState_ = LifecycleState::AdmissionOpen;
        std::uint64_t registryInstanceId_ = 0;
        std::uint64_t shutdownAttemptId_ = 0;
        std::uint64_t nextShutdownAttemptId_ = 1;

        mutable std::mutex mutex_;
        std::array<Entry, kCapacity> entries_ {};
        std::size_t count_ = 0;
        Counters counters_ {};
    };

private:
    PublishReceiptWaiter publishReceiptWaiter_;

    void notifyPublishReceipt(convo::isr::PublicationSequenceId seqId) noexcept
    {
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
        // PRIVATE test-only barrier before completion; null in production/test default.
        convo::IdlePublishAttemptTestSeam::invokeBeforePublishReceiptComplete(
            static_cast<std::uint64_t>(seqId));
#endif
        publishReceiptWaiter_.complete(seqId);
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
        if (auto* fn = convo::consumeAtomic(publishReceiptObserverForTest,
                                            std::memory_order_acquire))
        {
            void* const ctx = convo::consumeAtomic(publishReceiptObserverCtxForTest,
                                                   std::memory_order_acquire);
            fn(ctx, seqId);
        }
#endif
    }

    [[nodiscard]] bool waitForPublishReceipt(convo::isr::PublicationSequenceId seqId, int timeoutMs) noexcept
    {
        return publishReceiptWaiter_.waitFor(seqId, timeoutMs);
    }

    // ★ Phase 5 Gate 2B: Guard A が 1 つの Reader 区間で写し取る Timer 用の値スナップショット。
    //   World ポインタ・DSP ポインタを Reader 外へ持ち出さないため、アドレスは uintptr_t、
    //   個数・世代・UUID は値で保持する。P2 / P5 / P7 の診断はこの view だけを読む。
    struct TimerWorldView
    {
        bool worldPresent = false;
        std::uintptr_t worldAddress = 0;
        std::uint64_t generation = 0;
        bool transitionActive = false;
        bool snapshotPresent = false;
        std::uint64_t snapshotEqHash = 0;
        int transitionPolicy = 0;
        double fadeTimeSec = 0.0;
        int latencyCompensationSamples = 0;
        std::uint64_t runtimeUuid = 0;
        std::uint64_t fadingRuntimeUuid = 0;
        std::uint32_t adaptiveCoeffGeneration = 0;
        convo::isr::PublicationSequenceId publicationSequenceId = 0;
        convo::isr::PublicationEpoch publicationEpoch = 0;
        bool eqDriverRan = false;
        std::uintptr_t activeDspAddress = 0;
        std::uintptr_t fadingDspAddress = 0;
        bool currentDspPresent = false;
        bool fadingDspPresent = false;
        std::uint64_t adaptiveBankSwitchCount = 0;
        std::uint64_t activeDspUuid = 0;
        bool crossfadePending = false;
        bool useDryAsOld = false;
    };

    // ★ Phase 5 IRFix-R (2026-11-28): Registry 登録失敗時の所有権保持。
    //   完了 ack は complete() で消えるため、登録失敗を「次 tick の完了処理」で拾い直すことは
    //   できない。fading slot / handle はそのまま残るので、捕捉した識別子をここに保持し、
    //   登録が成功するまで毎 tick 再試行する（即時退役はしない）。
    struct PendingDspCompletionRetire
    {
        bool active = false;
        DSPCore* dsp = nullptr;
        convo::isr::DSPHandle handle {};
        std::uint64_t runtimeUuid = 0;
        convo::isr::PublicationSequenceId requiredSequence = 0;
    };

    // ★ PR-2: 完了時に attempt baseline と wake baseline を分離して更新する。
    [[nodiscard]] IdlePublishBaselineAllocation allocateIdlePublishBaselineId() noexcept;
    void noteIdlePublishCompletionBaseline(convo::isr::PublicationSequenceId viewSequence,
                                           std::uint64_t fadingRuntimeUuid,
                                           std::uintptr_t fadingDspAddress) noexcept;

    // ★ Phase 5 Gate 3: DSP クロスフェード完了と退役保留（Message Thread 専用）。
    //   完了権威は CrossfadeRuntime の AudioThread ack（ramp 完了 / 安全中断）。
    //   GlobalSnapshot の fade（m_coordinator.tryCompleteFade）とは独立に評価する。
    [[nodiscard]] TimerWorldView sampleTimerWorldViewNonRt() noexcept;
    void pollDspCrossfadeCompletionNonRt(const TimerWorldView& view) noexcept;
    void finalizeDspCrossfadeCompletionNonRt(const TimerWorldView& view) noexcept;
    void finalizePendingDspRetiresNonRt(const TimerWorldView& view) noexcept;
    void retryPendingDspCompletionRegisterNonRt() noexcept;
    void maybeWakeDeferredAfterIdleWorldNonRt() noexcept;
    // ★ PR-2: deferred rebuild が実際に存在するときだけ idle World を publish する。
    //   Outcome と enqueue 済み sequence を返す（旧 scalar による duplicate 判定は table に移管）。
    [[nodiscard]] IdlePublishAttemptResult publishIdleWorldForDeferredNonRt(
        const TimerWorldView& view) noexcept;
    // ★ PR-2: Pending の Receipt 完了通知（table-only、任意 NonRT スレッド呼出し可）。
    void noteIdlePublishAttemptCompleted(convo::isr::PublicationSequenceId seq) noexcept;
    // ★ PR-2: Timer 本番・テスト共通の drain ガード。
    //   owner 再入判定 → G try_lock → owner 登録 → Reserved 確認 → 必要時のみ Pin drain。
    [[nodiscard]] std::size_t drainCompletedPinsGuardedNonRt() noexcept;
    // ★ Phase 5 IRFix-R: Timer 1 tick 分をテストから駆動する（Harness には message loop が無く
    //   JUCE Timer が発火しないため。呼出し内容は timerCallback の該当区間と同一）。
    void driveDspCrossfadeTickForTestNonRt() noexcept;

    // ★ Phase 5 Gate 3 / PR-2: idle World を fire-and-forget で publish する（Gate 2B の Pin 経路）。
    //   Reader を保持したまま receipt を待たない。Outcome と enqueue 済み sequence を返す。
    [[nodiscard]] IdlePublishAttemptResult tryPublishIdleWorldFireAndForget(
        const TimerWorldView& view,
        convo::ObserveChannel channel,
        std::uint32_t tagId) noexcept;

    // ★ Phase 5 Gate 3: DSPTransition / legacy 経路から退役要求を登録する（退役は行わない）。
    void notePendingDspRetireNonRt(DSPCore* dsp,
                                   convo::isr::DSPHandle handle,
                                   convo::isr::CrossfadeId crossfadeId,
                                   convo::isr::PublicationSequenceId requiredSequence) noexcept
    {
        (void) pendingDspRetires_.tryRegister(dsp, handle, crossfadeId, 0, requiredSequence);
    }

    // ★ work88 (X4-B §6.4 / X4-B-8): 旧一時生成 publish factory（make...PublishAuthority）を
    //   production path から削除。publish は RuntimeWorldAuthority::publish()（sole physical publish
    //   gateway — INV-X4-2）に一本化。publishWorld() ラッパーも廃止（案A）。
    //   Bridge（validate/didPublish/willRetire/retire）は残る。

public:
    [[nodiscard]] inline bool precheckRuntimePublication(const convo::isr::PayloadClosureDescriptor& closure,
                                                         const convo::isr::TieredPayloadDescriptor& descriptor) noexcept
    {
        auto& runtimePublicationCoordinator = runtimePublicationBridge_;
        return runtimePublicationCoordinator.precheckPublish(closure, descriptor);
    }

    // ★ 段階4: 同じ判定を 1 回だけ実行し、closure / tier の内訳を受け取る。
    [[nodiscard]] inline bool precheckRuntimePublicationDetailed(
        const convo::isr::PayloadClosureDescriptor& closure,
        const convo::isr::TieredPayloadDescriptor& descriptor,
        convo::isr::RuntimeIntentCoordinator::PrecheckResult& result) noexcept
    {
        auto& runtimePublicationCoordinator = runtimePublicationBridge_;
        return runtimePublicationCoordinator.precheckPublishDetailed(closure, descriptor, result);
    }

    inline void logUnexpectedRuntimeTransition(const char* origin,
                                               DSPCore* current,
                                               DSPCore* candidate) const noexcept
    {
        const auto currentUuid = (current != nullptr) ? current->runtimeUuid : 0;
        const auto candidateUuid = (candidate != nullptr) ? candidate->runtimeUuid : 0;
        const juce::String message = "[DIAG] runtime transition anomaly origin="
            + juce::String(origin != nullptr ? origin : "unknown")
            + " currentUuid=" + juce::String(static_cast<juce::int64>(currentUuid))
            + " candidateUuid=" + juce::String(static_cast<juce::int64>(candidateUuid));
        DBG(message);
        juce::Logger::writeToLog(message);
    }

    // ★ D172-3 契約（dormant diagnostic — production caller 0 件）:
    //   本関数は legacy activeRuntimeDSPSlot（getActiveRuntimeDSP）を dereference する。
    //   slot は non-owning mirror であり置換 destroy 後に dangling になり得る（D172-1）。
    //   復活・再利用時は resolveActiveRuntimeDSPFromRuntimeWorldOnly（RuntimeWorld
    //   read-handle authority 経由）に統一すること — slot dereference の新規追加禁止。
    inline void logRuntimeTransitionEvent(const char* origin,
                                          DSPCore* primary,
                                          DSPCore* secondary = nullptr) const noexcept
    {
        const auto getUuid = [](DSPCore* dsp) noexcept -> std::uint64_t
        {
            return (dsp != nullptr) ? dsp->runtimeUuid : 0;
        };

        DSPCore* current = getActiveRuntimeDSP();
        const auto readToken = worldAuthority_.acquireReadToken();
        const auto* publishedWorld = worldAuthority_.consumeWorldHandle(readToken);
        const auto& transition = (publishedWorld != nullptr) ? publishedWorld->engine.transition : convo::TransitionState{};
        const bool transitionActive = (publishedWorld != nullptr) && publishedWorld->topology.fadingRuntimeUuid != 0;
        auto* fading = (transitionActive && transition.next != nullptr)
            ? static_cast<DSPCore*>(transition.next)
            : nullptr;
        const auto revision = (publishedWorld != nullptr) ? publishedWorld->generation : static_cast<std::uint64_t>(0);
        const auto publishedCurrentUuid = (transition.current != nullptr)
            ? static_cast<DSPCore*>(transition.current)->runtimeUuid
            : 0;
        const auto publishedFadingUuid = (transitionActive && transition.next != nullptr)
            ? static_cast<DSPCore*>(transition.next)->runtimeUuid
            : 0;
        const bool publishedWorldIsNull = (publishedWorld == nullptr);
        const bool transitionCurrentIsNull = (transition.current == nullptr);

        const juce::String message = "[DIAG] runtime transition event origin="
            + juce::String(origin != nullptr ? origin : "unknown")
            + " primaryUuid=" + juce::String(static_cast<juce::int64>(getUuid(primary)))
            + " secondaryUuid=" + juce::String(static_cast<juce::int64>(getUuid(secondary)))
            + " currentUuid=" + juce::String(static_cast<juce::int64>(getUuid(current)))
            + " fadingUuid=" + juce::String(static_cast<juce::int64>(getUuid(fading)))
            + " publishRev=" + juce::String(static_cast<juce::int64>(revision))
            + " publishCurrentUuid=" + juce::String(static_cast<juce::int64>(publishedCurrentUuid))
            + " publishFadingUuid=" + juce::String(static_cast<juce::int64>(publishedFadingUuid))
            + " worldNull=" + juce::String(static_cast<int>(publishedWorldIsNull))
            + " transCurNull=" + juce::String(static_cast<int>(transitionCurrentIsNull));
        DBG(message);
        juce::Logger::writeToLog(message);
    }

    inline bool validateDistinctRuntimeSlots(const char* origin,
                                             DSPCore* active,
                                             DSPCore* fading,
                                             DSPCore* queued) const noexcept
    {
        const bool activeEqualsFading = (active != nullptr && active == fading);
        const bool activeEqualsQueued = (active != nullptr && active == queued);
        const bool fadingEqualsQueued = (fading != nullptr && fading == queued);

        if (!activeEqualsFading && !activeEqualsQueued && !fadingEqualsQueued)
            return true;

        const auto getUuid = [](DSPCore* dsp) noexcept -> std::uint64_t
        {
            return (dsp != nullptr) ? dsp->runtimeUuid : 0;
        };

        const juce::String message = "[DIAG] runtime slot overlap origin="
            + juce::String(origin != nullptr ? origin : "unknown")
            + " activeUuid=" + juce::String(static_cast<juce::int64>(getUuid(active)))
            + " fadingUuid=" + juce::String(static_cast<juce::int64>(getUuid(fading)))
            + " queuedUuid=" + juce::String(static_cast<juce::int64>(getUuid(queued)));
        DBG(message);
        juce::Logger::writeToLog(message);
        jassert(!activeEqualsFading && !activeEqualsQueued && !fadingEqualsQueued);
        return false;
    }

    // Audio Thread でも使えるように、ログ出力を行わない軽量版。
    inline bool validateDistinctRuntimeSlotsRT(DSPCore* active,
                                               DSPCore* fading,
                                               DSPCore* queued) const noexcept
    {
        const bool activeEqualsFading = (active != nullptr && active == fading);
        const bool activeEqualsQueued = (active != nullptr && active == queued);
        const bool fadingEqualsQueued = (fading != nullptr && fading == queued);

        jassert(!activeEqualsFading && !activeEqualsQueued && !fadingEqualsQueued);
        return !activeEqualsFading && !activeEqualsQueued && !fadingEqualsQueued;
    }

    inline EngineParameterSnapshot captureAudioThreadParameterSnapshot(const convo::GlobalSnapshot* snap,
                                                                       bool isFadingTarget = false) const noexcept
    {
        EngineParameterSnapshot snapshot {};
        // acquire: setXxx の release を観測しパラメータ最新値を取得。
        snapshot.eqBypassed = (snap != nullptr) ? snap->eqBypass : consumeAtomic(eqBypassRequested, std::memory_order_acquire);
        snapshot.convBypassed = (snap != nullptr) ? snap->convBypass : consumeAtomic(convBypassRequested, std::memory_order_acquire);
        snapshot.order = (snap != nullptr) ? snap->processingOrder : consumeAtomic(currentProcessingOrder, std::memory_order_acquire);
        snapshot.softClipEnabled = (snap != nullptr) ? snap->softClipEnabled : consumeAtomic(softClipEnabled, std::memory_order_acquire);
        snapshot.saturationAmount = (snap != nullptr) ? snap->saturationAmount : consumeAtomic(saturationAmount, std::memory_order_acquire);
        snapshot.inputHeadroomGain = (snap != nullptr) ? snap->inputHeadroomGain : consumeAtomic(inputHeadroomGain, std::memory_order_acquire);
        snapshot.outputMakeupGain = (snap != nullptr) ? snap->outputMakeupGain : consumeAtomic(outputMakeupGain, std::memory_order_acquire);
        snapshot.convolverInputTrimGain = (snap != nullptr) ? snap->convInputTrimGain : consumeAtomic(convolverInputTrimGain, std::memory_order_acquire);
        snapshot.analyzerSource = consumeAtomic(currentAnalyzerSource, std::memory_order_acquire);
        snapshot.analyzerEnabled = isFadingTarget ? false : consumeAtomic(analyzerEnabled, std::memory_order_acquire);
        snapshot.convHCMode = consumeAtomic(convHCFilterMode, std::memory_order_acquire);
        snapshot.convLCMode = consumeAtomic(convLCFilterMode, std::memory_order_acquire);
        snapshot.eqLPFMode = consumeAtomic(eqLPFFilterMode, std::memory_order_acquire);
        snapshot.adaptiveCoeffBankIndex = consumeAtomic(currentAdaptiveCoeffBankIndex, std::memory_order_acquire);
        const auto& adaptiveCoeffBank = getAdaptiveCoeffBankForIndex(snapshot.adaptiveCoeffBankIndex);
        // ★ 2026-06-23: bankのlive generationを読み、storeLearnedCoeffsToBank による
        //   activeIndex flip + generation increment を検出できるようにする。
        //   これにより rebuild なしで係数反映が可能となり、学習中の音飛びを防止する。
        snapshot.adaptiveCoeffGeneration = consumeAtomic(adaptiveCoeffBank.generation, std::memory_order_acquire);
        snapshot.adaptiveCoeffSet = getActiveCoeffSet(adaptiveCoeffBank);
        snapshot.adaptiveCaptureEnabled = consumeAtomic(adaptiveCaptureActiveRt, std::memory_order_acquire);
        if (snap != nullptr)
        {
            snapshot.snapshotEqParams = &snap->eqParams;
            snapshot.snapshotEqCoeffHash = snap->eqCoeffHash;
        }
        return snapshot;
    }

    inline EngineParameterSnapshot captureAudioThreadParameterSnapshot(const RuntimePublishWorld* world,
                                                                       bool isFadingTarget = false) const noexcept
    {
        EngineParameterSnapshot snapshot {};

        if (world != nullptr)
        {
            const auto processingOrder = world->routing.processingOrder;
            snapshot.eqBypassed = world->routing.eqBypassed;
            snapshot.convBypassed = world->routing.convBypassed;
            snapshot.order = (processingOrder == static_cast<int>(ProcessingOrder::EQThenConvolver))
                ? ProcessingOrder::EQThenConvolver
                : ProcessingOrder::ConvolverThenEQ;
            snapshot.softClipEnabled = world->automation.softClipEnabled;
            snapshot.saturationAmount = static_cast<float>(world->automation.saturationAmount);
            snapshot.inputHeadroomGain = world->automation.inputHeadroomGain;
            snapshot.outputMakeupGain = world->automation.outputMakeupGain;
            snapshot.convolverInputTrimGain = world->automation.convolverInputTrimGain;
            snapshot.adaptiveCoeffBankIndex = world->coefficient.adaptiveCoeffBankIndex;
            const auto& adaptiveCoeffBank = getAdaptiveCoeffBankForIndex(snapshot.adaptiveCoeffBankIndex);
            // ★ 2026-06-24 [P1]: bankのlive generationを読み、storeLearnedCoeffsToBank による
            //   activeIndex flip + generation increment を検出できるようにする。
            //   world->coefficient.adaptiveCoeffGeneration は P1 により投影値を持つが、
            //   バンクのlive generation を直接読むことで、Publish以降の Learner 更新も
            //   確実に検出する（Audio Thread は常に最新値を使用する）。
            snapshot.adaptiveCoeffGeneration = consumeAtomic(adaptiveCoeffBank.generation, std::memory_order_acquire);
            snapshot.adaptiveCoeffSet = getActiveCoeffSet(adaptiveCoeffBank);
            snapshot.snapshotEqCoeffHash = world->coefficient.eqCoeffHash;
            // [WORK113-16 Phase 1] EQ World projection — eqParams は不変 world 内の値
            //   （寿命 = RuntimeReadHandle の reader epoch scope。RT は既存 fail-closed のまま）。
            snapshot.snapshotEqParams = &world->coefficient.eqParams;
        }
        else
        {
            snapshot.eqBypassed = consumeAtomic(eqBypassRequested, std::memory_order_acquire);
            snapshot.convBypassed = consumeAtomic(convBypassRequested, std::memory_order_acquire);
            snapshot.order = consumeAtomic(currentProcessingOrder, std::memory_order_acquire);
            snapshot.softClipEnabled = consumeAtomic(softClipEnabled, std::memory_order_acquire);
            snapshot.saturationAmount = consumeAtomic(saturationAmount, std::memory_order_acquire);
            snapshot.inputHeadroomGain = consumeAtomic(inputHeadroomGain, std::memory_order_acquire);
            snapshot.outputMakeupGain = consumeAtomic(outputMakeupGain, std::memory_order_acquire);
            snapshot.convolverInputTrimGain = consumeAtomic(convolverInputTrimGain, std::memory_order_acquire);
        }

        snapshot.analyzerSource = consumeAtomic(currentAnalyzerSource, std::memory_order_acquire);
        snapshot.analyzerEnabled = isFadingTarget ? false : consumeAtomic(analyzerEnabled, std::memory_order_acquire);
        snapshot.convHCMode = consumeAtomic(convHCFilterMode, std::memory_order_acquire);
        snapshot.convLCMode = consumeAtomic(convLCFilterMode, std::memory_order_acquire);
        snapshot.eqLPFMode = consumeAtomic(eqLPFFilterMode, std::memory_order_acquire);
        snapshot.adaptiveCoeffBankIndex = consumeAtomic(currentAdaptiveCoeffBankIndex, std::memory_order_acquire);
        const auto& adaptiveCoeffBank = getAdaptiveCoeffBankForIndex(snapshot.adaptiveCoeffBankIndex);
        // ★ 2026-06-23: bankのlive generationを読み、storeLearnedCoeffsToBank による
        //   activeIndex flip + generation increment を検出できるようにする。
        //   これにより rebuild なしで係数反映が可能となり、学習中の音飛びを防止する。
        snapshot.adaptiveCoeffGeneration = consumeAtomic(adaptiveCoeffBank.generation, std::memory_order_acquire);
        snapshot.adaptiveCoeffSet = getActiveCoeffSet(adaptiveCoeffBank);
        snapshot.adaptiveCaptureEnabled = consumeAtomic(adaptiveCaptureActiveRt, std::memory_order_acquire);
        return snapshot;
    }

    // ★ F1' (2026-10-25): EQ キャッシュも pin で保護する（レビュー指摘 C）。
    //   `pin` は戻り値と同時に呼び出し側へ move され、音声ブロックの処理が終わるまで
    //   生存する。したがって `state.eqCache` が指す先は、そのブロックの間は解放されない。
    struct ProcessingStateWithPin
    {
        DSPCore::ProcessingState state;
        convo::isr::DSPHandlePin eqPin;   // state.eqCache の寿命を保持
    };

    inline ProcessingStateWithPin buildAudioThreadProcessingState(DSPCore* dsp,
                                                                  const EngineParameterSnapshot& snapshot) noexcept
    {
        const convo::EQParameters* eqParams = snapshot.snapshotEqParams;
        uint64_t eqCoeffHash = snapshot.snapshotEqCoeffHash;

        // ★ F1': 生ポインタを直接取らず、lease を取ってから get() する。
        convo::isr::DSPHandlePin eqPin = (eqParams != nullptr && eqCoeffHash != 0)
            ? eqCacheManager.pinByHash(eqCoeffHash)
            : convo::isr::DSPHandlePin{};
        const EQCoeffCache* eqCache = static_cast<const EQCoeffCache*>(eqPin.get());
        // ISR厳密化: hash から cache を解決できない場合は EQ を fail-close で bypass する。
        // 非snapshot系フォールバックへ降りるより、公開済み不変状態を維持することを優先する。
        const bool eqBypassedFailClosed = snapshot.eqBypassed || (eqParams == nullptr) || (eqCache == nullptr);

        return ProcessingStateWithPin{ DSPCore::ProcessingState {
            .eqBypassed = eqBypassedFailClosed,
            .convBypassed = snapshot.convBypassed,
            .order = snapshot.order,
            .analyzerSource = snapshot.analyzerSource,
            .analyzerEnabled = snapshot.analyzerEnabled,
            .softClipEnabled = snapshot.softClipEnabled,
            .saturationAmount = snapshot.saturationAmount,
            .inputHeadroomGain = snapshot.inputHeadroomGain,
            .outputMakeupGain = snapshot.outputMakeupGain,
            .convolverInputTrimGain = snapshot.convolverInputTrimGain,
            .convHCMode = snapshot.convHCMode,
            .convLCMode = snapshot.convLCMode,
            .eqLPFMode = snapshot.eqLPFMode,
            .adaptiveCoeffBankIndex = snapshot.adaptiveCoeffBankIndex,
            .adaptiveCoeffSet = snapshot.adaptiveCoeffSet,
            .adaptiveCoeffGeneration = snapshot.adaptiveCoeffGeneration,
            .adaptiveCaptureSampleRateHz = static_cast<int>(dsp->sampleRate + 0.5),
            .adaptiveCaptureBitDepth = dsp->ditherBitDepth,
            .captureSessionId = dsp->currentCaptureSessionId,
            .adaptiveCaptureQueue = snapshot.adaptiveCaptureEnabled ? &audioCaptureQueue : nullptr,
            .eqParams = eqParams,
            .eqCache = eqCache,
            .eqCoeffHash = eqCoeffHash
        }, std::move(eqPin) };
    }

    // ★ [DELETED] 2026-07-28: updateAudioThreadSnapshotFade は Dead Code のため削除。
    //   advanceFade は AudioBlock.cpp:475 で継続使用中（LIVE）。
    //   updateFade は削除対象（呼び出し元なし）。
    //   必要時は Git 履歴から復元可能。

    // ★ Phase 5 Gate 3: AudioThread の安全中断 ack。
    //   Watchdog（RuntimeHealthMonitor の 30 秒）は時間経過で「完了」を宣言しない。
    //   abort requested generation を観測した block で、fading DSP を使わない状態へ戻し
    //   （gain を即時 1.0 = 非 smoothing）、その block で明示 ack を発行する。
    //   以降の block は canCrossfade=false となり fading を参照しない。
    //   RT 制約: atomic の read/write と LinearRamp の RT 専用書換のみ。確保・待機・ログなし。
    inline bool acknowledgeCrossfadeAbortIfRequestedRT() noexcept
    {
        const auto generation = crossfadeRuntime_.getCrossfadeGeneration();
        if (generation == 0 || ! crossfadeRuntime_.isAbortRequestedFor(generation))
            return false;

        crossfadeRuntime_.getGain().applyImmediateValueRT(1.0);
        crossfadeRuntime_.getDryScaleGain().applyImmediateValueRT(1.0);
        dspCrossfadeArmed_RT = false;
        dspCrossfadeStartDelayBlocks_RT = 0;
        dspCrossfadeGenerationAtArm_RT = 0;
        crossfadeRuntime_.acknowledgeAbort(generation);
        return true;
    }

    inline void armCrossfadeIfPending(bool hasFading,
                                      bool& useDryAsOld,
                                      const CrossfadePreparedSnapshot& prepared) noexcept
    {
        // ★ Phase-2.5: 無限再Arm防止 — Emergency Override で crossfadeRuntime_.complete() が
        //   呼ばれても、古いWorldスナップショットが pending=true を返すため毎回再Armされる。
        //   crossfadeRuntime_.isPending() のAND条件により「Worldは要求しているがRuntimeは既に完了」
        //   を検出し、Armを抑制する。
        // ★ Phase 5 Gate 3: pending は World が明示的に運ぶ（RuntimeBuilder が
        //   SmoothOnly の transition で true を立てる）。fading の有無だけでは判定しない。
        const bool hasPendingCrossfade = prepared.pending && crossfadeRuntime_.isPending();

        if (!hasPendingCrossfade)
        {
            dspCrossfadeArmed_RT = false;
            dspCrossfadeStartDelayBlocks_RT = 0;
            dspCrossfadeGenerationAtArm_RT = 0;
            return;
        }

        const bool firstLoadDryPending = prepared.firstIrDryCrossfadePending;

        if ((hasFading || firstLoadDryPending)
            && !dspCrossfadeArmed_RT)
        {
            dspCrossfadeArmed_RT = true;
            dspCrossfadeStartDelayBlocks_RT = prepared.startDelayBlocks;
            dspCrossfadeGenerationAtArm_RT = crossfadeRuntime_.getCrossfadeGeneration();

            // ★ BUG-028 fix (work88 監査): start() から gain_.setCurrentAndTargetValue(0.0) を
            //   削除したため、新規クロスフェード arm 時に gain_.current を 0 へリセットする機構が
            //   失われていた（Init/PrepareToPlay で current=1.0 のまま → setTargetValue(1.0) が
            //   no-op → isSmoothing()=false → canCrossfade=false → 等電力クロスフェード不発）。
            //   ここで RT スレッドから applyImmediateValueRT(0.0)（RT 専用・current/target/step/
            //   remaining を 0 に）を呼び、続いて setTargetValue(1.0) で 0→1 ランプを開始する。
            //   これにより RT-only LinearRamp ownership（INV-2）を維持したままフェードが復旧する。
            crossfadeRuntime_.getGain().applyImmediateValueRT(0.0);  // RT-safe reset（BUG-028 arm 時）
            crossfadeRuntime_.getGain().setTargetValue(1.0);

            if (firstLoadDryPending)
            {
                useDryAsOld = true;
                crossfadeRuntime_.getDryScaleGain().setTargetValue(prepared.dryScaleTarget);
            }
        }
    }

    template <typename ProcessFn>
    inline bool processCrossfadeDelayGateIfPending(DSPCore* fading,
                                                   bool useDryAsOld,
                                                   const CrossfadePreparedSnapshot& prepared,
                                                   ProcessFn processFn) noexcept
    {
        if (fading != nullptr
            && !useDryAsOld
            && prepared.pending
            && dspCrossfadeStartDelayBlocks_RT > 0)
        {
            --dspCrossfadeStartDelayBlocks_RT;
            processFn();
            return true;
        }

        return false;
    }

    inline void finalizeCrossfadeMixPath(DSPCore* current,
                                         DSPCore* fading,
                                         bool resetDryScaleGain) noexcept
    {
        if (!crossfadeRuntime_.getGain().isSmoothing())
        {
            validateDistinctRuntimeSlotsRT(current, fading, nullptr);

            if (resetDryScaleGain)
            {
                crossfadeRuntime_.getDryScaleGain().current = 1.0;
                crossfadeRuntime_.getDryScaleGain().target = 1.0;
                crossfadeRuntime_.getDryScaleGain().step = 0.0;
                crossfadeRuntime_.getDryScaleGain().remaining = 0;
            }
        }
    }

    inline void cleanupCrossfadeDirectPath(DSPCore* current,
                                           DSPCore* fading) noexcept
    {
        if (fading != nullptr && !crossfadeRuntime_.getGain().isSmoothing())
        {
            validateDistinctRuntimeSlotsRT(current, fading, nullptr);
        }
    }

    inline void resetLatencyBuffersIfPending(int bufferSize,
                                             int& writePos,
                                             bool runtimeResetPending) noexcept
    {
        if (runtimeResetPending)
        {
            if (latencyBufOldL) std::memset(latencyBufOldL, 0, sizeof(double) * bufferSize);
            if (latencyBufOldR) std::memset(latencyBufOldR, 0, sizeof(double) * bufferSize);
            if (latencyBufNewL) std::memset(latencyBufNewL, 0, sizeof(double) * bufferSize);
            if (latencyBufNewR) std::memset(latencyBufNewR, 0, sizeof(double) * bufferSize);
            writePos = 0;
        }
    }

    inline int estimateRuntimeLatencyBaseRateSamples(const DSPCore* dsp,
                                                     bool convolverBypassed) const noexcept
    {
        if (dsp == nullptr)
            return 0;

        const double cachedSampleRate = consumeAtomic(currentSampleRate, std::memory_order_acquire);
        const double baseSampleRate = cachedSampleRate > 0.0
            ? cachedSampleRate
            : dsp->sampleRate;

        const int osFactor = std::max(1, static_cast<int>(dsp->oversamplingFactor));
        const auto toBaseRateSamples = [osFactor](int processingRateSamples) -> int
        {
            return juce::jmax(0,
                static_cast<int>(std::lround(static_cast<double>(processingRateSamples)
                    / static_cast<double>(osFactor))));
        };

        int totalLatency = juce::jmax(0,
            static_cast<int>(std::lround(estimateOversamplingLatencySamples(
                osFactor,
                dsp->activeOversamplingType,
                baseSampleRate))));

        if (!convolverBypassed)
        {
            const auto convBreakdown = dsp->convolver.getLatencyBreakdown();
            totalLatency += toBaseRateSamples(convBreakdown.totalLatencySamples);
        }

        return juce::jmax(0, totalLatency);
    }

    template <typename SampleType, typename MixFn>
    inline void runLatencyAlignedCrossfadeMixLoop(SampleType* dstL,
                                                  SampleType* dstR,
                                                  const SampleType* oldL,
                                                  const SampleType* oldR,
                                                  int numSamples,
                                                  int delayOld,
                                                  int delayNew,
                                                  bool runtimeResetPending,
                                                  MixFn mixFn) noexcept
    {
        const int bufferSize = latencyBufSize;
        int writePos = latencyWritePos;

        resetLatencyBuffersIfPending(bufferSize, writePos, runtimeResetPending);

        for (int i = 0; i < numSamples; ++i)
        {
            latencyBufOldL[writePos] = (oldL != nullptr) ? static_cast<double>(oldL[i]) : 0.0;
            latencyBufOldR[writePos] = (oldR != nullptr) ? static_cast<double>(oldR[i]) : 0.0;
            latencyBufNewL[writePos] = (dstL != nullptr) ? static_cast<double>(dstL[i]) : 0.0;
            latencyBufNewR[writePos] = (dstR != nullptr) ? static_cast<double>(dstR[i]) : 0.0;

            auto wrapIdx = [](int idx, int sz) { while (idx < 0) idx += sz; while (idx >= sz) idx -= sz; return idx; };
            const int readOld = wrapIdx(writePos - delayOld, bufferSize);
            const int readNew = wrapIdx(writePos - delayNew, bufferSize);

            const double alignedOldL = latencyBufOldL[readOld];
            const double alignedOldR = latencyBufOldR[readOld];
            const double alignedNewL = latencyBufNewL[readNew];
            const double alignedNewR = latencyBufNewR[readNew];

            const double gNew = crossfadeRuntime_.getGain().getNextValue();
            mixFn(dstL, dstR, i, gNew, alignedOldL, alignedOldR, alignedNewL, alignedNewR);

            ++writePos;
            if (writePos >= bufferSize)
                writePos = 0;
        }

        latencyWritePos = writePos;
    }

    friend class NoiseShaperLearner;
    friend class EQEditProcessor;
    // RuntimePublishAuthority は AudioEngine のネストクラスであるため
    // C++11 以降は自動的にプライベートメンバへアクセス可能。friend 宣言は不要。

//==============================================================================
// インラインヘルパー関数（Adaptive 係数アクセス）
//==============================================================================

// Audio Thread 用：現在アクティブな係数セットを取得（ロックフリー）
[[nodiscard]] static inline const CoeffSet* getActiveCoeffSet(const AdaptiveCoeffBankSlot& slot) noexcept
{
    // acquire: CoeffSetWriteLockGuard::commit の publishAtomic release と HB し、アクティブインデックスを確定取得。
    const int activeIdx = consumeAtomic(slot.activeIndex, std::memory_order_acquire);
    // Memory barrier ensures coeffSetA/coeffSetB contents are fully visible
    std::atomic_thread_fence(std::memory_order_acquire);
    return (activeIdx == 0)
           ? &slot.coeffSetA
           : &slot.coeffSetB;
}

// 書き込み側用：非アクティブバッファの予約（CAS）
static inline bool reserveInactiveCoeffSet(AdaptiveCoeffBankSlot& slot) noexcept
{
    bool expected = false;
    // acquire: writeLock acquire CAS で直前のロック解放を観測し、CAS成功側で排他制御を確立。
    return convo::compareExchangeAtomic(slot.writeLock,
                                        expected,
                                        true,
                                        std::memory_order_acquire,
                                        std::memory_order_acquire);
}

// 書き込み側用：予約した非アクティブセットへのポインタ取得
[[nodiscard]] static inline CoeffSet* getReservedInactiveCoeffSet(AdaptiveCoeffBankSlot& slot) noexcept
{
    // acquire: reserveInactiveCoeffSet CAS success の acquire と HB し、ロック下での確定インデックスを取得。
    int active = consumeAtomic(slot.activeIndex, std::memory_order_acquire);
    return (active == 0) ? &slot.coeffSetB : &slot.coeffSetA;
}

inline bool enqueueDeferredDeleteNonRt(void* ptr, void (*deleter)(void*),
                                       DeletionEntryType type = DeletionEntryType::Generic) noexcept
{
    const auto result = enqueueDeferredDeleteNonRtWithResult(ptr, deleter, type);
    return result != convo::isr::RetireEnqueueResult::Shutdown
        && result != convo::isr::RetireEnqueueResult::QueueFull;
}

inline convo::isr::RetireEnqueueResult enqueueDeferredDeleteNonRtWithResult(void* ptr, void (*deleter)(void*),
                                                                           DeletionEntryType type = DeletionEntryType::Generic) noexcept
{
    if (ptr == nullptr || deleter == nullptr)
        return convo::isr::RetireEnqueueResult::Success;

    if (isShutdownInProgress())
    {
        // ★ P-4: shutdown 中も ownership transfer を維持する。
        //   ptr を捨てず、ShutdownReclaimAuthority（TerminalReclaimAuthority 経由）へ移送する。
        //   shutdown 中は Audio Thread 停止済みのため epoch は安全 → 即時破棄される。
        //   invariant: 「caller → authority への ownership transfer が成立してから return」
        const uint64_t epoch = markRetireEpoch();

        // ★ D1-shutdown (2026-11-10): この分岐は enqueueRetire を通らないため、要求記録が
        //   欠落していた（完了だけが terminalReclaim の完了フックで記録され unmatched になる）。
        //   移送の直前に要求を記録し、完了フックと同じ recorder・同じ object で対応させる。
        //   移送が失敗した場合に限り、この分岐が作成した記録だけを取り消す（既存記録は触らない）。
        bool requestCreated = false;
        const std::uint64_t requestId =
            convo::isr::RetireLatencyRecorder::instance().recordRequest (
                ptr, epoch, 0u, 0xFFFFFFFFu, &requestCreated);

        const bool transferred = m_retireRouter->shutdownReclaim(ptr, deleter, epoch, type);

        if (! transferred && requestCreated && requestId != 0u)
            convo::isr::RetireLatencyRecorder::instance().cancelRequestById (ptr, requestId);

        return transferred ? convo::isr::RetireEnqueueResult::Success
                           : convo::isr::RetireEnqueueResult::Shutdown;
    }

    const uint64_t epoch = markRetireEpoch();

    // [Bug2 Phase1] Router の enqueueWithRetry に委譲（リトライロジックは Router に集約）
    auto result = m_retireRouter->enqueueWithRetry(ptr, deleter, epoch, type);
    if (result == convo::isr::RetireEnqueueResult::Success)
    {
        // ★ dash2 §1.4 (B0-7): setRetireBacklogCount による Coordinator へのスナップショット
        //   上書きを撤去。retire バックログは AudioEngine::isFullyDrained（Layer 1）が
        //   m_retireRouter->pendingRetireCount() を直接参照して判定する（dash2 §1.4 設計方針）。
        return convo::isr::RetireEnqueueResult::Success;
    }

    // enqueueWithRetry 内でリトライ・tryReclaim・QueuePressure 通知は完結している。
    // ここでは backlog 情報の更新と best-effort drain を行い、結果を呼び出し元に返す。
    drainDeferredRetireQueues(false);
    const std::uint64_t retireDepth = static_cast<std::uint64_t>(m_retireRouter->pendingRetireCount());
    convo::publishAtomic(retireQueueDepth_, retireDepth, std::memory_order_release);
    // ★ dash2 §1.4 (B0-7): setRetireBacklogCount 上書きを撤去（上記コメント参照）。
    return result;
}

// ★ R-2: retireDSP() 削除 — 呼び出し元不在のデッドコード。
//   DSP の退役は DSPLifetimeManager 経由に一本化済み。
//
// ★★★ D162-2-B (C′) — retireDSPHandleForRuntime の契約明確化 ★★★
//   retireDSPHandleForRuntime() は「物理破壊まで行う retire」ではなく、
//   **handle registry disposition の primitive**（runtimeDSPHandleMap_ からの台帳解除 +
//   DSPHandleRuntime slot の Retired 遷移 + requestReclaim による slot reclaim）である。
//   DSPCore の物理破壊（destroyDSPCoreNode）は、この関数自体は行わない。
//   物理破壊まで行う完全な terminal disposition は
//   **DSPLifetimeManager::retire()**（台帳解除 + ISRRetireRouter::enqueueWithRetry による
//   EBR 破壊権取得 → epoch 安全確認後に destroyDSPCoreNode）である。
//   ★ 使用規則（INV-D162-1/3・D162-2-A §5）:
//     - registered DSPCore を手放す全経路 → DSPLifetimeManager::retire() を使うこと。
//       retireDSPHandleForRuntime を単独で terminal disposition として使用すると、
//       台帳解除のみで DSPCore が orphan 化する（D162-1P: 49 件残留の根本原因）。
//     - 未登録 DSPCore（handle map 不在・publish されない）→ DSPGuard 契約の
//       destroyDSPCoreNode 直接破壊（EBR epoch 保護不要）。
//     - publish 実行失敗で rollback → destroyRolledBackDSP()（registry rollback済み）。
//   本関数の正当な直接呼び出し元は DSPLifetimeManager（retire/retireByHandle 内部）と
//   診断用 lookup のみを想定する。API rename は D162-2-B では行わない（既存契約の注記のみ）。

inline convo::isr::DSPHandle registerDSPHandleForRuntime(DSPCore* dsp) noexcept
{
    if (dsp == nullptr)
        return convo::isr::DSPHandle::null();

    // ★ Issue #321: lock order は transaction -> runtimeDSPHandleMapMutex_。
    //   quarantineSlot が transaction 保持中に lifetimeMgr.retire 経由で map mutex を
    //   取るため、逆順取得で deadlock しないようここで先に transaction を取る。
    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());
    std::lock_guard<std::mutex> lock(runtimeDSPHandleMapMutex_);

    convo::isr::DSPHandle existing;
    if (runtimeDSPHandleMap_.find(dsp, existing))
        return existing;

    const auto handle = dspHandleRuntime_.create(dsp);
    runtimeDSPHandleMap_.insert(dsp, handle);
    if (!handle.isNull())
        registerDestroyIndex(dsp, DestroyIndexEntry{ this, handle.slot, handle.generation });
    return handle;
}

// ★ F1' (2026-10-25): 寿命 lease を取得する。**生ポインタを返さない**。
//   戻り値が真（operator bool）の間だけ、対象 DSPCore は解放されない。
//   呼び出し側は lease を「ポインタを使い終わるスコープ全体」に置くこと（規約 R2）。
//   RT 可（tryPin はロック・確保・待機なし）。
[[nodiscard]] inline convo::isr::DSPHandlePin tryPinDSPHandle(convo::isr::DSPHandle handle) noexcept
{
    return dspHandleRuntime_.tryPin(handle);
}

// resolveDSPHandle: DSPHandle → DSPCore* 解決 (Phase2: Execution Path Handle Normalization)
// DSPHandleRuntime::resolve() は ResolvedDSP を返すため、後方互換のために DSPCore* に単純化する。
// 解決失敗時は nullptr を返す（caller が適切に処理する）。
//
// ★ F1' (2026-10-25): この関数は **寿命保護を与えない**（戻り値は pin を持たない）。
//   逆参照する呼び出しは tryPinDSPHandle() へ移行すること。残存呼び出しは
//   「ポインタ値をログ/比較に使うだけで逆参照しない」箇所に限る。
inline DSPCore* resolveDSPHandle(convo::isr::DSPHandle handle) noexcept
{
    if (handle.isNull())
        return nullptr;

    const auto resolved = dspHandleRuntime_.resolve(handle);
#if defined(JUCE_DEBUG) || defined(CONVO_CI_BUILD)
    if (!resolved.valid) {
        DBG("[DIAG] resolveDSPHandle: invalid handle slot=" << (int)handle.slot
            << " gen=" << (int)handle.generation << " isStale=" << (resolved.isStale ? 1 : 0));
    }
#endif
    if (!resolved.valid || resolved.isStale)
        return nullptr;

    return static_cast<DSPCore*>(resolved.instance);
}

// ★ F2' (2026-10-25): DSPCore のメモリ解放の直前に、そのインスタンスを指すハンドルを
//   解決不能にする。AudioEngine::destroyDSPCoreNode（DSPCore 解放の唯一の漏斗）から呼ぶ。
//   - 台帳（runtimeDSPHandleMap_）から先に identity を外し、その後スロットを無効化する。
//     2 つの mutex を入れ子にしない（register は map→freeList の順なので、ここも同じ順）。
//   - 戻り値: true = 解放してよい / false = pin が残っており **解放してはならない**。
//     （未登録インスタンスは true。rebuild-obsolete / recovery の直接破棄経路がこれに当たる。）
//   - ★ F1' (2026-10-25): 台帳を外す**前に** pin の受付を閉じる。順序を逆にすると、
//     「台帳から消えたが pin は取れる」窓ができる。
// ★ R-51 (2026-10-30): pin の消滅待ちの上限（破棄は NonRT）。
//   タイムアウトは「解放してよい」ではなく「延期（defer）」を意味する。
static constexpr int kPinDrainTimeoutMs = 50;

inline bool invalidateHandleBeforeDestroy(void* core) noexcept
{
    if (core == nullptr)
        return true;

    // 1) pin の受付を閉じ、既存 pin の消滅を待つ（NonRT）。タイムアウトなら false。
    //    ★ F1'-c (2026-10-25): 待機は短くする。破棄は D キューの deleter から呼ばれる
    //      ことがあり、その間 D キューの mutex を保持したまま秒単位で待つと
    //      retire 経路全体が停止する。短い待機で済まない場合は「延期」して
    //      後続の再試行に委ねる（安全側・非ブロッキング）。
    if (!dspHandleRuntime_.invalidateForDestroy(core, kPinDrainTimeoutMs))
        return false;

    // 2) ここで初めて台帳から外す（以後 register は同一ポインタを新規として扱えるが、
    //    F3' により破棄済みスロットとは一致しない）。
    {
        std::lock_guard<std::mutex> lock(runtimeDSPHandleMapMutex_);
        runtimeDSPHandleMap_.erase(static_cast<DSPCore*>(core));
    }
    return true;
}

// ★ R-51 (2026-10-30): 破棄専用索引（core → slot）を使う版。
//   台帳・instance・s_handleInvalidationOwner の可視性に依存しない。
//   戻り値: true = 解放してよい / false = pin 残留（defer）。タイムアウトは defer。
inline bool invalidateHandleBeforeDestroyBySlot(std::uint32_t slot, std::uint64_t generation) noexcept
{
    return dspHandleRuntime_.invalidateForDestroyBySlot(slot, generation, kPinDrainTimeoutMs);
}

inline bool retireDSPHandleForRuntime(DSPCore* dsp) noexcept
{
    if (dsp == nullptr)
        return false;

    // ★ Issue #321: lock order は transaction -> runtimeDSPHandleMapMutex_。
    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());
    std::lock_guard<std::mutex> lock(runtimeDSPHandleMapMutex_);
    convo::isr::DSPHandle handle;
    if (!runtimeDSPHandleMap_.find(dsp, handle))
        return false;

    runtimeDSPHandleMap_.erase(dsp);
    if (!handle.isNull())
    {
        // ★ P0-4B DELETE-1: reclaim は Coordinator 専用。
        //   work88 (Phase 3): shutdownReclaim transitional 措置を撤廃し、
        //   Coordinator::requestReclaim（retire → waitReaders(epoch 安全確認) → reclaim）
        //   に一本化。DELETE-2/3 の順序契約（epoch 安全確認後のみ reclaim）を守る。
        //   DSPCore* の物理削除は呼び出し元（DSPLifetimeManager::retire / retireByHandle）が
        //   enqueueWithRetry で行う（失敗時は RetireQuarantineStore へ移送済み — 二重移送なし）。
        //
        //   requestReclaim は RT Reader が古い epoch を参照中の間、reclaim を遅延する
        //   （reclaimInFlightCount_ を増やして即時復帰）。単発呼び出しでは再試行されないため、
        //   epoch 安全でない場合（reclaim が保留された場合）は pendingReclaimHandles_ に登録し、
        //   drainDeferredRetireQueues で再試行する（slot リーク防止）。
        //   retire を先に行うことで、遅延中も handle は Retired 状態（resolve() は
        //   Retired でも instance を返す = RT が参照済みなら安全）となる。
        dspHandleRuntime_.retire(handle);
        requestReclaimHandle(handle);
    }

    return true;
}

// ★ work88 (Phase 3): handle の epoch 安全確認付き reclaim（requestReclaim 一本化ヘルパー）。
//   retireDSPHandleForRuntime と DSPLifetimeManager::retireByHandle（Observe 経路）の両方から
//   呼ばれる共通ロジック。DELETE-2/3 の順序契約（epoch 安全確認後のみ reclaim）を守る。
//   - requestReclaim が true  : retire → epoch 安全確認 → reclaim を即時実行
//   - requestReclaim が false : epoch deferred。保留リストへ登録し drainDeferredRetireQueues で再試行
//     （slot リーク防止）
//   注意: requestReclaim は retire を冪等実行するため、呼び出し元が既に Retired へ遷移済みでも
//   同じ結果になる。
//   ★ STG-9-D1 / RC-1: epoch の判断は ReclaimAuthority（RuntimeIntentCoordinator::reclaimNormal）
//     へ一本化する。本関数は caller-side の epoch 事前判定を持たない。
//     旧実装の caller-side pre-check は「caller が safe と判断 → reclaimNormal が再確認して
//     unsafe」と反転する TOCTOU window を残し、その deferred 通知に対する
//     reclaimInFlightCount_ の +1（reclaimNormal のみが +, Coordinator.cpp:705）と
//     pendingReclaimHandles_ の登録が 1:1 で対応しない分岐を生んでいた。
//     RC-1 後は「deferred 通知 1 回 = pending entry 1 件 = counter +1 1 回」が構造的に成立する。
//     （既存 AC-2「caller-side 判断 0 件」と同一の方針。shutdown 経路で既に適用済み）
inline void requestReclaimHandle(convo::isr::DSPHandle handle) noexcept
{
    if (handle.isNull())
        return;
    const auto retireEpoch = m_retireRouter->currentEpoch();
    if (!runtimePublicationBridge_.requestReclaim(handle, dspHandleRuntime_, *m_retireRouter,
                                                  retireEpoch))
    {
        // deferred（epoch unsafe）通知。deferred 1 通知 = pending entry 1 件 =
        // reclaimInFlightCount_ +1 1 回（Coordinator.cpp:705 が唯一の +1 を持つため 1:1）。
        std::lock_guard<std::mutex> lock(pendingReclaimHandlesMutex_);
        // ★ dash2 §2.2 (G14): ReclaimIdentity（handle + retireSequence）として登録。
        //   retireSequence は deterministic ordering（INV-FIFO-1 secondary）。
        pendingReclaimHandles_.push_back(
            convo::isr::ReclaimIdentity{ handle, retireEpoch });
    }
}

// ★ Q5 (2026-11-08): EpochQuiescenceEvidence の観測点。
//   epoch / reader registration / active reader を同一の非 RT 点で取得する。
//   shutdown 経路では producer は join 済み・reader 登録は閉鎖済みのため、
//   この観測後に新規 reader は増えない（activeReaders は単調減少）。
//   m_retireRouter が無い場合は captured=false のまま返し、Q5 を成立させない
//   （観測できない状態を quiescence とみなさない — Q4 の null 既定より厳しくする）。
[[nodiscard]] convo::isr::EpochQuiescenceEvidence
captureEpochQuiescenceEvidence() const noexcept
{
    convo::isr::EpochQuiescenceEvidence evidence;
    evidence.epoch = m_epochDomain.currentEpoch();
    evidence.epochGeneration = m_epochDomain.epochGeneration();
    evidence.readerRegistrationGeneration = m_epochDomain.readerRegistrationGeneration();
    evidence.readerRegistrationClosed = m_epochDomain.readerRegistrationClosed();
    if (m_retireRouter != nullptr)
    {
        // ★ WORK113 R1: 保守的な活動数（exit 処理中を含む）。
        //   0 は「この domain を触っている reader が居ない」。
        //   ただし 0 だけでは静止とは言えない。予約済みで未 enter の slot は
        //   depth 0 でここに入らないが、後から入場できる。静止判定には
        //   readerActivityZeroNonRt()（admission と予約 slot も見る）を使うこと。
        evidence.activeReaders = m_retireRouter->activeReaderCount();
        evidence.minReaderEpoch = m_retireRouter->minReaderEpoch();
        evidence.captured = true;
    }
    return evidence;
}
// ★ dash2 §2.2 (Phase A2 — Step 12): Shutdown 時の Proof → Permit → reclaim 供給ヘルパー。
//   CacheMap / ReleaseResources は「caller-side shutdown 判断」を自身から撤去し（AC-2）、
//   本ヘルパーに handle を渡すだけで、ShutdownRuntime が Proof 生成 → Permit 発行 →
//   reclaimShutdownQuiescent（Permit consume）を一括実行する（H.11.11.9.4: CacheMap は対象を
//   ReclaimAuthority へ渡すだけ）。
//   - Proof 生成: Q0〜Q7 を観測値から検証（tryMakeQuiescenceProof）
//   - Permit 発行: tryMakeReclaimPermit（Proof.identity 束縛）
//   - reclaim: reclaimShutdownQuiescent（Permit consume — single-use）
//   - 戻り値: reclaim 成功時 true（Permit 消費済み）。Proof 不成立 / Permit なし / 二重使用は false。
//   ［NonRT のみ。AC-ISR-1: Audio Thread からは呼ばない］
// ★ WORK113 R1: shutdown の強制解放を「新しい入場が始まらない」状態で実行するための一時的な除外。
//   fence と違い解除するので、V11 E1（releaseResources 後に close 前登録の reader は
//   再入場できる）を壊さない。二重に囲んでも外側が解除するまで維持される。
struct RetireDrainExclusionScope
{
    explicit RetireDrainExclusionScope (convo::EpochDomain& d) noexcept
        : domain (d), engaged (! d.retireDrainExclusionActive())
    {
        if (engaged)
            domain.beginRetireDrainExclusion();
    }
    ~RetireDrainExclusionScope()
    {
        if (engaged)
            domain.endRetireDrainExclusion();
    }
    RetireDrainExclusionScope (const RetireDrainExclusionScope&) = delete;
    RetireDrainExclusionScope& operator= (const RetireDrainExclusionScope&) = delete;

    convo::EpochDomain& domain;
    const bool engaged;
};

inline bool tryShutdownQuiescentReclaim(convo::isr::DSPHandle handle) noexcept
{
    if (handle.isNull())
        return false;

    // ★ WORK113 R1: Q4 の観察から reclaim まで、新しい reader の再入場を排除する。
    //   closeReaderRegistration() 後でも reacquireReaderSlot() は通るため、この間に
    //   入場した reader は Q4 に計上されない。
    RetireDrainExclusionScope drainExclusion (m_epochDomain);

    // Q0〜Q7 の観測値（EpochDomain / RetireRouter / ShutdownRuntime から収集）
    convo::isr::ShutdownRuntime::QuiescenceObservation obs;
    obs.admissionReservationsZero = (shutdownRuntime_.outstanding() == 0);  // Q0
    // D101-31-B B-6: outstanding() is the authority. AudioEngine must NOT access packedState_ directly.
    // ★ Q2 (2026-11-08): 実測。CoordinatorLoop と RebuildThread の join 完了のみを true とする
    //   （rebuildThreadStopped は join 後に publish — R8。coordinatorLoopStopped は
    //     stopLoop の join 成功時のみ publish）。ShutdownRuntime 側でも joinProducers() 成功と
    //     AND されるため、ここが true でも join 未実施なら Proof は成立しない。
    obs.allProducersJoined = convo::consumeAtomic(rebuildThreadStopped, std::memory_order_acquire)
                          && convo::consumeAtomic(coordinatorLoopStopped, std::memory_order_acquire);
    obs.readerRegistrationClosed = m_epochDomain.readerRegistrationClosed();  // Q3
    // ★ WORK113 R1: Q4 も単一判定を使う（exit 処理中は 0 にならない）。
    obs.activeReadersZero = readerActivityZeroNonRt();                        // Q4
    // ★ Q5 (2026-11-08): EpochQuiescenceEvidence（H.11.13.3）。bool ではなく観測束で渡し、
    //   ShutdownRuntime が quiescent() と generation 一致を検証する。
    obs.epochEvidence = captureEpochQuiescenceEvidence();
    obs.noResurrection = !shutdownRuntime_.isAdmissionOpen();                 // Q7
    // ★ G19/G20: identity に束縛する generation は evidence と同じスナップショットを使う
    //   （別々に読み直すと、同一 transaction 内でも値がずれ得る）。
    obs.epochGeneration = obs.epochEvidence.epochGeneration;                  // G19
    obs.readerRegistrationGeneration = obs.epochEvidence.readerRegistrationGeneration;  // G20

    auto proof = shutdownRuntime_.tryMakeQuiescenceProof(obs);
    if (!proof.has_value() || !proof->valid())
        return false;

    auto permit = shutdownRuntime_.tryMakeReclaimPermit(*proof);
    if (!permit.has_value())
        return false;

    // ★ dash2 §2.2 (Step 14 — Authority Singularization 完了): AudioEngine は identity を bind しない。
    //   binding authority は ShutdownRuntime のみ（tryMakeQuiescenceProof 内で ReclaimAuthority の
    //   bindShutdownIdentity を呼ぶ — friend 経由）。ReclaimAuthority の wiring も constructor 固定注入
    //   （setReclaimAuthority 廃止）— AudioEngine は transport only（Permit を渡すだけ）。
    //   ReclaimAuthority が自身の shutdown identity と permit.identity を照合する
    //   （reclaimShutdownQuiescent 内部で cross-runtime / stale reject）。
    return runtimePublicationBridge_.reclaimShutdownQuiescent(
        handle, dspHandleRuntime_, *m_retireRouter, std::move(*permit));
}

// ★ WORK113 R1 (2026-11-19 Owner 承認): reader 静止の単一判定。
//   値は EpochDomain::activeReaderCount()（depth > 0 のスロット数＋exitReader 実行中の件数）。
//   Q4（proof の入力）と checked drain の前提が同じ判定を使う。
[[nodiscard]] bool readerActivityZeroNonRt() noexcept
{
    // ★ 順序固定: admission（予約〜enter）を先に読み、活動数を最後に読む。
    //   逆順だと「活動数 0 を読む → admission の reader が enter → admission 0」の
    //   並びで、入場中の reader を見落とす。
    if (m_epochDomain.readerAdmissionsActive() != 0)
        return false;
    if (m_epochDomain.admissionPendingSlots() != 0)
        return false;
    return m_epochDomain.activeReaderCount() == 0;
}

// ★ WORK113 Queue/Gate/Drain（v4.13 §3/§4）: shutdown の最終 drain。
//   順序: reader fence → publish gate 閉鎖 + 5 秒待ち → 最終 retire → proof → capability
//         → queue 取り出し → checked drain → 結果（非成功は隔離して deleter を実行しない）。
//   NonRT（Message Thread）専用。
inline bool finalizeAndDrainRetireQueueNonRt() noexcept
{
    // 前提: 呼び出し側が reader fence と publish gate を閉じ、最終 retire と
    //       D / Q / E / T の drain を済ませていること（terminal shutdown の停止状態は解除しない）。
    // 静止条件: active reader 0・admission（予約〜enter）0・admission 中の slot 0。
    //   admission は fence 閉鎖後に開始できないため、ここが 0 なら以後の入場は起きない。
    // ★ 順序固定: admission を先に読み、活動数を最後に読む（enter 完了の取りこぼし防止）。
    const std::uint32_t readerAdmissions = m_epochDomain.readerAdmissionsActive();
    const std::uint32_t pendingAdmissionSlots = m_epochDomain.admissionPendingSlots();
    if (readerAdmissions != 0 || pendingAdmissionSlots != 0 || ! readerActivityZeroNonRt())
    {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        juce::Logger::writeToLog("[DRAIN_DIAG] checkedDrain skipped=readers_not_quiescent");
#endif
        return false;
    }

    // 最終 retire は 1 回だけ（drain より前に済んでいること）。未実行ならここで 1 回だけ実行する。
    auto counts = m_coordinator.finalizeRetireCounts();
    if (counts.calls == 0)
        counts = m_coordinator.finalizeRetireOnce();

    convo::isr::ShutdownRuntime::QuiescenceObservation obs;
    obs.admissionReservationsZero = (shutdownRuntime_.outstanding() == 0);
    obs.allProducersJoined = convo::consumeAtomic(rebuildThreadStopped, std::memory_order_acquire)
                          && convo::consumeAtomic(coordinatorLoopStopped, std::memory_order_acquire);
    obs.readerRegistrationClosed = m_epochDomain.readerRegistrationClosed();
    obs.activeReadersZero = readerActivityZeroNonRt();
    obs.epochEvidence = captureEpochQuiescenceEvidence();
    obs.noResurrection = !shutdownRuntime_.isAdmissionOpen();
    obs.epochGeneration = obs.epochEvidence.epochGeneration;
    obs.readerRegistrationGeneration = obs.epochEvidence.readerRegistrationGeneration;

    auto proof = shutdownRuntime_.tryMakeQuiescenceProof(obs);
    if (! proof.has_value() || ! proof->valid())
    {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        juce::Logger::writeToLog("[FAULT] shutdown_proof_unavailable (checked drain skipped)");
#endif
        return false;
    }

    auto cap = shutdownRuntime_.tryMakeDrainCapability(
        *proof, counts.calls, counts.requests, counts.denqueues + counts.fallbackTransfers);
    if (! cap.has_value())
    {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        juce::Logger::writeToLog(juce::String::formatted(
            "[FAULT] drain_capability_unavailable calls=%llu requests=%llu transfers=%llu",
            static_cast<unsigned long long>(counts.calls),
            static_cast<unsigned long long>(counts.requests),
            static_cast<unsigned long long>(counts.denqueues + counts.fallbackTransfers)));
#endif
        return false;
    }

    auto local = m_epochDomain.takeForShutdown();
    if (! local)
        return true;   // 既に取り出し済み（二重 shutdown 防御）

    const auto result = m_epochDomain.drainQueue(*local, std::move(*cap));
    const bool completed = (result == convo::EpochDomain::DrainResult::Completed);

    if (! completed)
    {
        // deleter を実行せず、プロセス寿命の隔離リストへ移す（UAF を選ばない）。
        (void) m_epochDomain.quarantineQueue(local);
    }
    local.reset();

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    juce::Logger::writeToLog(juce::String::formatted(
        "[DRAIN_DIAG] checkedDrain=%d completed=%d finalizeCalls=%llu requests=%llu "
        "denqueues=%llu fallback=%llu remaining=%llu readerFailures=%llu "
        "readerAdmissions=%u admissionPending=%u "
        "quarantineCount=%llu quarantinePending=%llu "
        "pendingAfter=%u qResident=%zu eResident=%zu tResident=%zu",
        static_cast<int>(result), completed ? 1 : 0,
        static_cast<unsigned long long>(counts.calls),
        static_cast<unsigned long long>(counts.requests),
        static_cast<unsigned long long>(counts.denqueues),
        static_cast<unsigned long long>(counts.fallbackTransfers),
        static_cast<unsigned long long>(m_epochDomain.drainRemainingAfter()),
        static_cast<unsigned long long>(m_epochDomain.drainReaderFailures()),
        static_cast<unsigned>(m_epochDomain.readerAdmissionsActive()),
        static_cast<unsigned>(m_epochDomain.admissionPendingSlots()),
        static_cast<unsigned long long>(convo::EpochDomain::quarantineCount()),
        static_cast<unsigned long long>(convo::EpochDomain::quarantinePendingEntries()),
        static_cast<unsigned>((m_retireRouter != nullptr) ? m_retireRouter->pendingRetireCount() : 0u),
        static_cast<std::size_t>((m_retireRouter != nullptr) ? m_retireRouter->quarantineResidentCount() : 0u),
        static_cast<std::size_t>((m_retireRouter != nullptr) ? m_retireRouter->emergencyQuarantineResidentCount() : 0u),
        static_cast<std::size_t>((m_retireRouter != nullptr) ? m_retireRouter->terminalReclaimResidentCount() : 0u)));

    if (! completed)
    {
        auto evidence = juce::File::getCurrentWorkingDirectory()
                            .getChildFile("evidence/queue_quarantine.json");
        evidence.getParentDirectory().createDirectory();
        juce::String js;
        js << "{\n  \"schema\": \"queue_quarantine_v1\",\n"
           << "  \"drainResult\": " << static_cast<int>(result) << ",\n"
           << "  \"quarantineCount\": " << static_cast<juce::int64>(convo::EpochDomain::quarantineCount()) << ",\n"
           << "  \"pendingEntries\": " << static_cast<juce::int64>(convo::EpochDomain::quarantinePendingEntries()) << ",\n"
           << "  \"retainedBytes\": " << static_cast<juce::int64>(convo::EpochDomain::quarantineRetainedBytes()) << "\n}\n";
        evidence.replaceWithText(js);
    }
#endif

    return completed;
}

// ★ WORK113 (2026-11-18 Owner 指示): admission timeout 時の reader 基盤の寿命延長。
//   reader が参照する provider（ISRRetireRouter）と admission の所有者（EpochDomain）を
//   プロセス寿命へ移す。~AudioEngine は残りのメンバーを破棄するが、停止中の reader が再開して
//   provider を触っても破棄済みメモリにはならない（deleter も実行しない）。
//   破棄される engine メンバー（reference observer）への参照は先に切る。
//   NonRT（Message Thread）専用。
inline void abandonReaderSubstrateForShutdownNonRt() noexcept
{
    // ★ observer ポインタは書き換えない。参照はコンストラクタで 1 回だけ設定し、以後は
    //   読み取り専用である。切断すると、publisher が idle でない場合に残る書き込み経路
    //   （Q / E / T / D の drain・reclaim）と競合する。指す先を生かすことで競合を作らない。
    auto* router = m_retireRouter.get();
    auto* domain = epochDomainOwner_.get();
    auto* observer = worldRetirementReferenceOwner_.get();
    auto* telemetry = worldRetirementTelemetryOwner_.get();
    auto* audioReader = audioThreadRcuReaderOwner_.get();
    auto* messageReader = messageThreadRcuReaderOwner_.get();

    // 移譲先（プロセス寿命テーブル）へ記録してから所有権を手放す。固定容量・確保なしなので
    // 記録に失敗する経路は無く、所有権を失ったまま記録だけが欠ける状態にならない。
    // 書き手は Message Thread の 1 スレッドだけ（engine の破棄は Message Thread 専用）。
    // スロットを書いてから件数を publish する（読み手が未書き込みスロットを見ない）。
    const int index = convo::consumeAtomic (s_abandonedReaderSubstrates_, std::memory_order_acquire);
    if (index >= 0 && index < kMaxAbandonedReaderSubstrates)
    {
        s_abandonedSubstrates_[index] = AbandonedReaderSubstrate {
            router, domain, observer, telemetry, audioReader, messageReader };
        convo::publishAtomic (s_abandonedReaderSubstrates_, index + 1, std::memory_order_release);
    }
    else
    {
        // 診断索引の容量超過。所有権は下の release でプロセス寿命へ移るため、実体は生存する。
        (void) convo::fetchAddAtomic (s_abandonedSubstrateOverflow_, 1, std::memory_order_acq_rel);
    }

    (void) m_retireRouter.release();
    (void) epochDomainOwner_.release();
    (void) worldRetirementReferenceOwner_.release();
    (void) worldRetirementTelemetryOwner_.release();
    (void) audioThreadRcuReaderOwner_.release();
    (void) messageThreadRcuReaderOwner_.release();
}

// ★ WORK113 (2026-11-18 Owner 指示): reader admission の idle を確認できない terminal shutdown の
//   fail-closed 経路。D queue の所有権を隔離（自己参照）して deleter を実行せず、Q / E / T は
//   drain しない（各 store は destructor で deleter を実行しない）。安全を証明できない対象は
//   強制解放せず保持する（リークを選び、UAF を選ばない）。NonRT（Message Thread）専用。
inline void holdRetireQueuesForShutdownNonRt (const char* reason,
                                              bool publishersIdle,
                                              bool readerAdmissionsIdle,
                                              bool activeReadersIdle,
                                              bool engineReadersIdle) noexcept
{
    auto held = m_epochDomain.takeForShutdown();
    if (held == nullptr)
    {
        return;
    }

    const auto pending = static_cast<juce::int64>(held->sizeApprox());
    const auto result = m_epochDomain.quarantineQueue(held);
    held.reset();
    juce::ignoreUnused (pending, result, reason, publishersIdle, readerAdmissionsIdle,
                        activeReadersIdle, engineReadersIdle);   // DIAG OFF では診断出力が無い

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    {
        juce::Logger::writeToLog(juce::String::formatted(
            "[WORK113] shutdown hold: reason=%hs publishersIdle=%d readerAdmissionsIdle=%d "
            "activeReaders=%u engineReadersIdle=%d - D queue kept "
            "result=%d pending=%lld quarantineCount=%llu quarantinePending=%llu",
            reason != nullptr ? reason : "unknown",
            publishersIdle ? 1 : 0,
            readerAdmissionsIdle ? 1 : 0,
            static_cast<unsigned>(m_retireRouter != nullptr ? m_retireRouter->activeReaderCount() : 0u),
            engineReadersIdle ? 1 : 0,
            static_cast<int>(result),
            pending,
            static_cast<unsigned long long>(convo::EpochDomain::quarantineCount()),
            static_cast<unsigned long long>(convo::EpochDomain::quarantinePendingEntries())));

        auto evidence = juce::File::getCurrentWorkingDirectory()
                            .getChildFile("evidence/shutdown_hold.json");
        evidence.getParentDirectory().createDirectory();
        juce::String js;
        js << "{\n  \"schema\": \"shutdown_hold_v1\",\n"
           << "  \"reason\": \"" << (reason != nullptr ? reason : "unknown") << "\",\n"
           << "  \"publishersIdle\": " << (publishersIdle ? "true" : "false") << ",\n"
           << "  \"readerAdmissionsIdle\": " << (readerAdmissionsIdle ? "true" : "false") << ",\n"
           << "  \"activeReaders\": "
           << juce::String(static_cast<int>(m_retireRouter != nullptr ? m_retireRouter->activeReaderCount() : 0u)) << ",\n"
           << "  \"engineReadersIdle\": " << (engineReadersIdle ? "true" : "false") << ",\n"
           << "  \"quarantineResult\": " << static_cast<int>(result) << ",\n"
           << "  \"pendingEntries\": " << pending << ",\n"
           << "  \"quarantineCount\": "
           << static_cast<juce::int64>(convo::EpochDomain::quarantineCount()) << ",\n"
           << "  \"quarantinePending\": "
           << static_cast<juce::int64>(convo::EpochDomain::quarantinePendingEntries()) << ",\n"
           << "  \"readerAdmissions\": "
           << juce::String(static_cast<int>(m_epochDomain.readerAdmissionsActive())) << ",\n"
           << "  \"admissionPendingSlots\": "
           << juce::String(static_cast<int>(m_epochDomain.admissionPendingSlots())) << "\n}\n";
        evidence.replaceWithText(js);
    }
#endif
}

// ★ work88 (六次レビュー — Recovery 発行経路の配線漏れ修正):
//   quarantine 検出時に Recovery buildSource として使う「現在の publish 構成 snapshot」を返す。//   QuarantineIntentHandler がこの値を submitRecoveryIntent へ渡す（Recovery = 現在の構成の再 build）。
[[nodiscard]] inline convo::RuntimeBuildSnapshot getCurrentBuildSnapshotForRecovery() const noexcept
{
    std::lock_guard<std::mutex> lock(currentBuildSnapshotMutex_);
    return currentBuildSnapshot_;
}

// ★ work88 (FUTURE-10 / Phase 7): RecoveryIntentHandler からの Builder Work Queue enqueue。
//   enqueue-only（HANDLER-1: Decision/World 書換禁止）。循環防止: intentQueue_ へは返さない
//   （pop 元と異なる recoveryIntentQueue_ へ書く）。buildSource は値コピーで運ぶ。
inline void submitRecoveryIntent(convo::isr::DSPHandle quarantinedHandle,
                                 const convo::RuntimeBuildSnapshot& buildSource) noexcept
{
    // ★ dash2 §1.9 (Phase E — quarantine wake 最適化): RecoveryAdmissionPolicy。
    //   authoritative runtime（初回 publish 済み world）が存在しない場合、initial quarantine
    //   の Recovery 要求は silent absorb する（無駄な RebuildThread 起床の抑制 — Amendment 4）。
    //   ［absorb は quarantineAbsorptionCount_ で観測可能。recovery obligation を失わない
    //     （INV-X1-2: queue full ≠ Recovery lost — authoritative runtime 非存在時は再構築対象の
    //     published world が無いため recovery build は不要）］
    if (!hasAuthoritativePublishedRuntime())
    {
        quarantineAbsorptionCount_.fetch_add(1, std::memory_order_relaxed);
        return;   // absorb — enqueue も wake もしない
    }

    // HasAuthoritativeRuntime mode: current 3-path（transport / durable / shutdown）。
    //   ★ §1.9: recovery obligation が実際に存在する場合のみ wake（recoveryPending set + notify）。
    //   transport（push 成功）と durable（queue full → recoveryAdmissionPending_）は両方 wake
    //   （INV-X1-2: queue full ≠ Recovery lost）。shutdown discard（admitted=false）は wake 不要。
    //   ★ dash2 §1.7 (Phase G R7 修正, 2026-08-15): epoch は RuntimeStore::current（単一 source）
    //     から currentPublicationEpoch() で取得して明示的に渡す（Coordinator は currentWorld_ 非参照）。
    const bool admitted = runtimePublicationBridge_.submitRecoveryRequest(
        quarantinedHandle, buildSource, currentPublicationEpoch());
    if (!admitted)
        return;

    // D101-31-B B-9: tryAdmit(1) after CoordinatorState::ShuttingDown gate passed.
    // The recovery obligation survives in durable state after this point (transport/durable paths).
    // release(1) fires at function return — obligation is durable.
    if (!shutdownRuntime_.tryAdmit(1))
        return;

    // ★ 監査指摘 (work88): Recovery を Builder Work Queue に投入後、rebuild スレッドを起床させる。
    //   recoveryIntentQueue_ への push は rebuildCV を起こさないため、アイドル時に Recovery が
    //   処理されない配線漏れを解消（RecoveryIntentHandler からの enqueue-only 経路）。
    {
        std::lock_guard<std::mutex> lock(rebuildMutex);
        recoveryPending = true;
    }
    rebuildCV.notify_all();

    // D101-31-B B-9: Release admission reservation — recovery obligation is durable.
    shutdownRuntime_.release(1);
}

// ★ work70-FIX: lookupDSPHandleForRuntime — DSPCore* → DSPHandle 逆引き（const）
//   使用制限: DIAG ログ出力専用。Production コードでは参照禁止。
//   ★ work70-v5.44: private に変更。呼び出し元は DSPGuard DIAG jassert のみ。
//   activeRuntimeDSPHandle_ の更新は commitRuntimePublication() が唯一の Authority。
private:
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
[[nodiscard]] inline convo::isr::DSPHandle lookupDSPHandleForRuntime(DSPCore* dsp) const noexcept
{
    if (dsp == nullptr) return {};
    std::lock_guard<std::mutex> lock(runtimeDSPHandleMapMutex_);
    convo::isr::DSPHandle handle;
    if (!runtimeDSPHandleMap_.find(dsp, handle)) return {};
    return handle;
}
#endif

public:
// ★ work70: eraseByHandle — Handle による Map erase 内部ヘルパー（HandleRegistry 移行完了）
//   ★ FUTURE-6 (work88): DSPHandleTable::findAndEraseByHandle に委譲（固定 512 テーブルの O(n) 走査。
//   呼出し元は rollback パスのみで MAX_DSP_SLOTS=256 のため実質ボトルネックなし）。
[[nodiscard]] inline bool eraseByHandle(convo::isr::DSPHandle handle) noexcept
{
    std::lock_guard<std::mutex> lock(runtimeDSPHandleMapMutex_);
    void* unused = nullptr;
    static_cast<void>(runtimeDSPHandleMap_.findAndEraseByHandle(handle, unused));
    // Map に存在しなくても CAS 成功済みのため rollback は成功（INV-4/INV-7 対象外）
    return true;
}

// ★ work70: Handle 登録のロールバック（DSPHandle 版）。
//   古い DSPCore* 版より安全（Handle が確定しているため）。
//   重要: HandleRuntime の rollback を先に実行し、成功した場合のみ Map から削除する。
//   Runtime rollback（CAS）成功を最優先。Map cleanup は二次的。
//   ★ CAS が失敗した場合（Constructing→Reclaimed 遷移不可＝publish 成功済み）は false を返す。
//   ★ Production では CAS 成功後は常に true（Map 不整合は無視。DIAG で報告）。
inline bool rollbackDSPHandleRegistration(convo::isr::DSPHandle handle) noexcept
{
    if (handle.isNull()) return false;
    // ★ 順序①: HandleRuntime を先に rollback（CAS: Constructing→Reclaimed）— 最重要
    if (!dspHandleRuntime_.rollbackRegistration(handle))
        return false;
    // ★ 順序②: Map から削除（二次的。失敗しても Runtime rollback は完了済み）
    static_cast<void>(eraseByHandle(handle));
    // Production: CAS 成功後は常に成功。Map 不整合は DIAG のみで報告。
    return true;
}

// ★ B4: commitRuntimePublication — Producer が唯一利用する publish の入口（async facade）。
//   register → PendingPublishRegistry → OwnerChannel transfer → ISR Intent enqueue →
//   完了通知待ち の非同期 publish を実行する。publish の実行（authority.commit + store swap）
//   は CoordinatorLoop 上の PublishExecutor::executePublish が行い、完了は
//   onPublishCommitted → notifyPublishReceipt で通知される。
//   ★ B4: activate 責務は executePublish の Execution tail（DSPTransition::
//   onPublishCompleted → lifetime.activate）に一本化されたため、ここでは activate しない
//   （二重 activate 防止）。Bootstrap は CoordinatorLoop 起動前の同期例外（B4-a3）。
//   oldHandle: Producer ごとの retire 意図。idle publish (#4/#5/#6) は null 固定。
//   Rebuild (#7) のみ current active DSP handle を渡す（makePublishDecisionSnapshot 参照）。
// ★ SCOPE_EXIT は rollbackHandle を参照キャプチャする（コピーではない）。
// 内部コア: register → registry → OwnerChannel transfer → ISR Intent enqueue までを実行し、
// receipt は待たない（fire-and-forget）。CoordinatorLoop 上の deferred resubmit 専用。
// ★ 呼び出しスレッドが CoordinatorLoop 自身である場合、receipt は同スレッドの
//   processIntent でしか配送されないため、同期 wait は自己待ち（最大250msストール）になる。
//   → enqueue で所有権は既に移譲済みであり、次 tick で executePublish が commit するので、
//     ここでは wait しない。成功時 { Success, Transferred }（共有ロジックを
//     commitRuntimePublication と共通化）。
    // ★ Issue #328 候補1A (C2): Producer Lease 取得 (Non-RT only)。
    //   同一スレッドでのネスト取得は禁止（別 Producer を待つ間に待たせるため fail-closed）。
    [[nodiscard]] inline PublishProducerLease acquirePublishProducerLease() noexcept
    {
        ASSERT_NON_RT_THREAD();
        const auto tid = std::this_thread::get_id();
        // ★ Issue #328 候補1A 是正: 従来 TLS 方式の再入拒否仕様を維持する。
        //   同一スレッドは Engine を問わず最大 1 Lease のみ保持できる。
        //   (同一 Engine の再入は mutex 取得前に、別 Engine のネストも登録前に拒否する)
        if (isPublishProducerLeaseThreadRegistered(tid))
        {
            jassertfalse;
            return {};
        }
        try
        {
            invokePublishProducerLeaseHookForTest(0);
            if (!registerPublishProducerLeaseThread(tid))
            {
                jassertfalse;
                return {};
            }
            try
            {
                std::unique_lock<std::mutex> lock(publicationProducerMutex_);
                if (convo::consumeAtomic(publicationProducerLeaseOwnerThread_,
                                         std::memory_order_acquire) != std::thread::id{})
                {
                    jassertfalse;
                    unregisterPublishProducerLeaseThread(tid);
                    return {};
                }
                auto state = std::make_shared<PublishProducerLeaseState>();
                state->engine = this;
                state->owner = tid;
                state->id = convo::fetchAddAtomic(publicationProducerLeaseCounter_,
                                                   std::uint64_t{1},
                                                   std::memory_order_acq_rel) + 1;
                convo::publishAtomic(publicationProducerLeaseOwnerThread_, tid,
                                     std::memory_order_release);
                convo::publishAtomic(state->active, true, std::memory_order_release);
                // ★ Issue #328 4a: Lease は非移動（copy/move 削除）のため、prvalue 直接構築で返す。
                //   C++20 guaranteed copy elision により copy/move は要求されない。
                //   hook phase 1 は Lease コンストラクタ内（active 確立後）で呼ばれる。
                return PublishProducerLease(std::move(state), std::move(lock));
            }
            catch (...)
            {
                unregisterPublishProducerLeaseThread(tid);
                return {};
            }
        }
        catch (...)
        {
            return {};
        }
    }

    [[nodiscard]] inline bool isPublishProducerLeaseHeldByCurrentThread() const noexcept
    {
        return isPublishProducerLeaseThreadRegistered(std::this_thread::get_id());
    }

    using PublishEnqueueFailureCleanupFn = void (*)(void*) noexcept;

    // ★ Issue #328 候補1A (C2): Phase A (Lease 内 Enqueue)。
    //   Lease と Lease 束縛 World を消費し、Enqueue 完了または失敗時 rollback
    //   (OwnerChannel take-back / registry unregister / facade handle rollback /
    //    Timer Pin remove callback) を Lease 内で完了してから Lease を解放する。
    //   Receipt 待機は行わない（戻り値 PublishAttempt::waitForReceipt は Lease 解放後）。
    [[nodiscard]] inline PublishAttempt enqueueRuntimePublicationFireAndForget(
        PublishProducerLease&& lease,
        LeasedPublishWorld&& leasedWorld,
        const RegistrationContext& regCtx,
        const convo::isr::DSPHandle& oldHandle,
        std::uint64_t recoveryObligationId = 0,
        bool idleMirror = false,
        PublishEnqueueFailureCleanupFn onFailureCleanup = nullptr,
        void* onFailureCleanupCtx = nullptr) noexcept
    {
        // ★ STG-11-D15-1: NonRT-only の明示。
        ASSERT_NON_RT_THREAD();

        const auto seqIdPre = leasedWorld.sequenceId();

        auto finalizeFailure = [&](PublishCommitResult result) noexcept -> PublishAttempt
        {
            if (onFailureCleanup != nullptr)
                onFailureCleanup(onFailureCleanupCtx);
            lease.release();
            return PublishAttempt(this, result, seqIdPre);
        };

        auto finalizeSuccess = [&](convo::isr::PublicationSequenceId seqId) noexcept -> PublishAttempt
        {
            PublishCommitResult result { convo::PublishStageResult::Success,
                                         OwnershipDisposition::Transferred };
            result.handleRegistration = HandleRegistrationDisposition::NotApplicable;
            lease.release();
            return PublishAttempt(this, result, seqId);
        };

        // PL-2 / PL-3: World がこの Lease に束縛され、同一 Engine / 同一スレッドで
        //   Lease が active であることを検証する。旧 Lease の World を新 Lease で
        //   Enqueue することはできない。
        if (!lease.isActiveFor(*this) || !leasedWorld.boundToLease(lease, *this))
        {
            jassertfalse;
            PublishCommitResult result { convo::PublishStageResult::Failed,
                                         OwnershipDisposition::CallerDestroy };
            result.handleRegistration =
                (regCtx.dsp == nullptr && !regCtx.handle.isNull())
                    ? HandleRegistrationDisposition::RetainedRegistered
                    : HandleRegistrationDisposition::NotApplicable;
            return finalizeFailure(result);
        }

        // ★ D101-33-C (D101-33-B A′ design): Admission-first token.
        if (!shutdownRuntime_.tryAdmit(1))
        {
            PublishCommitResult result { convo::PublishStageResult::Failed,
                                         OwnershipDisposition::CallerDestroy };
            result.handleRegistration =
                (regCtx.dsp == nullptr && !regCtx.handle.isNull())
                    ? HandleRegistrationDisposition::RetainedRegistered
                    : HandleRegistrationDisposition::NotApplicable;
            return finalizeFailure(result);
        }

        // ★ D101-33-C: RAII TokenGuard.
        struct AdmissionTokenGuard {
            convo::isr::ShutdownRuntime& rt;
            bool active = true;
            ~AdmissionTokenGuard() { if (active) rt.release(1); }
        } admissionTokenGuard{ shutdownRuntime_ };

        convo::isr::DSPHandle rollbackHandle;
        bool rollbackResolved = false;
        HandleRegistrationDisposition rollbackDisposition = HandleRegistrationDisposition::NotApplicable;

        auto rollbackIfNeeded = [&]() noexcept -> HandleRegistrationDisposition
        {
            if (rollbackResolved)
                return rollbackDisposition;
            rollbackResolved = true;

            if (rollbackHandle.isNull())
            {
                rollbackDisposition =
                    (regCtx.dsp == nullptr && !regCtx.handle.isNull())
                        ? HandleRegistrationDisposition::RetainedRegistered
                        : HandleRegistrationDisposition::NotApplicable;
                return rollbackDisposition;
            }

            const auto handleToRollback = rollbackHandle;
            rollbackHandle = convo::isr::DSPHandle::null();
            rollbackDisposition = rollbackDSPHandleRegistration(handleToRollback)
                ? HandleRegistrationDisposition::RolledBackByFacade
                : HandleRegistrationDisposition::RetainedRegistered;
            return rollbackDisposition;
        };

        // 例外は noexcept 契約上ないが、return 経路を取りこぼしても rollback を残さない。
        ScopeExit rollbackGuard { [&]() noexcept {
            if (!rollbackHandle.isNull())
                (void)rollbackIfNeeded();
        }};

        auto fail = [&](OwnershipDisposition ownership) noexcept -> PublishAttempt
        {
            PublishCommitResult result { convo::PublishStageResult::Failed, ownership };
            result.handleRegistration = rollbackIfNeeded();
            return finalizeFailure(result);
        };

        if (regCtx.dsp != nullptr)
        {
            rollbackHandle = registerDSPHandleForRuntime(regCtx.dsp);
            if (rollbackHandle.isNull())
            {
                jassertfalse;
                return fail(OwnershipDisposition::None);
            }
        }
        else if (!regCtx.handle.isNull())
        {
            rollbackHandle = regCtx.handle;
        }

        // Lease 束縛を検証済みの World を所有権型へ移す（旧 World 生渡し API は廃止）。
        convo::aligned_unique_ptr<const RuntimePublishWorld> world(std::move(leasedWorld.world_));

        const auto* newWorld = world.get();
        if (newWorld == nullptr)
            return fail(OwnershipDisposition::None);

        const auto seqId = newWorld->publication.sequenceId;
        if (seqId == 0)
            return fail(OwnershipDisposition::None);
        const auto epoch = static_cast<std::uint32_t>(newWorld->publication.epoch);
        const auto mappedGen = static_cast<std::uint64_t>(newWorld->publication.mappedRuntimeGeneration);

        // B4: Decision + Handle を Producer 共通ヘルパーで生成（oldHandle = Producer ごとの retire 意図）
        const auto decision = makePublishDecisionSnapshot(newWorld, rollbackHandle, oldHandle, idleMirror);

        // 1. async enqueue→commit gap を PendingPublishRegistry で埋める（lookup の fallback）
        worldAuthority_.registry().registerPublish(seqId, static_cast<const void*>(newWorld));

        // 2. immutable world の所有権を OwnerChannel へ移譲（key = seq/epoch/mappedGen）。
        //    ★ STG-11-D15-1: producer-side OwnerChannel access の直列化。
        {
            std::lock_guard<std::mutex> ownerChannelProducerLock(ownerChannelProducerMutex_);
            if (!worldAuthority_.ownerChannel().enqueue(
                    convo::isr::OwnerChannelKey{ seqId, epoch, mappedGen }, std::move(world)))
            {
                worldAuthority_.registry().unregister(seqId);
                return fail(OwnershipDisposition::CallerDestroy);
            }

            // ★ Item2: commit（所有者移譲の完了）を記録する。D1 とは別系統。
            convo::isr::WorldLifetimeRecorder::instance().recordCommit(
                newWorld,
                static_cast<std::uint64_t>(newWorld->worldId),
                shutdownRuntime_.isShutdownInProgress()
                    ? convo::isr::WorldLifetimeRecorder::Path::Shutdown
                    : convo::isr::WorldLifetimeRecorder::Path::Publish);
        }

        // 3. ISR 共通 Intent Queue へ enqueue（Producer = enqueue, Consumer = CoordinatorLoop）
        convo::isr::RuntimeIntentCoordinator::Intent intent;
        intent.type = convo::isr::RuntimeIntentCoordinator::IntentType::Publish;
        intent.sequenceId = seqId;
        intent.payload.publish.handle = rollbackHandle;
        intent.payload.publish.newWorld = static_cast<const void*>(newWorld);
        intent.payload.publish.version = static_cast<std::uint64_t>(seqId);
        intent.payload.publish.epoch = newWorld->publication.epoch;
        intent.payload.publish.mappedGeneration = mappedGen;
        intent.payload.publish.boundary = convo::isr::RuntimeBoundary::NonRTWorld;
        intent.payload.publish.decision = decision;
        intent.payload.publish.recoveryObligationId = recoveryObligationId;
        if (!runtimePublicationBridge_.enqueuePublicationIntent(intent))
        {
            // キュー full: 移譲した Owner を取り戻し、registry をクリアして rollback に委ねる。
            {
                std::lock_guard<std::mutex> ownerChannelProducerLock(ownerChannelProducerMutex_);
                (void)worldAuthority_.ownerChannel().take(
                    convo::isr::OwnerChannelKey{ seqId, epoch, mappedGen });
            }
            worldAuthority_.registry().unregister(seqId);
            return fail(OwnershipDisposition::CallerDestroy);
        }

        // fire-and-forget: wait しない。所有権は移譲済み（executePublish が後続で commit する）。
        // rollback 義務は消滅（rollbackHandle を無効化して guard による rollback を防止）。
        // ★ D101-33-C: obligation durable 点 — ここで token を release する。
        admissionTokenGuard.active = false;
        shutdownRuntime_.release(1);
        rollbackHandle = convo::isr::DSPHandle::null();
        rollbackResolved = true;
        rollbackDisposition = HandleRegistrationDisposition::NotApplicable;
        return finalizeSuccess(seqId);
    }

    // ★ Issue #328 候補1A (C2): Enqueue + Receipt 待機の互換 wrapper。
    //   Lease は Enqueue 完了時に解放され、waitForReceipt は Lease 外で実行される。
    //   待機対象は World 移譲前に取得した正確な sequence のみ（グローバル最新値を代用しない）。
    [[nodiscard]] inline PublishCommitResult commitRuntimePublication(
        PublishProducerLease&& lease,
        LeasedPublishWorld&& world,
        const RegistrationContext& regCtx,
        const convo::isr::DSPHandle& oldHandle,
        std::uint64_t recoveryObligationId = 0,
        bool idleMirror = false) noexcept
    {
        static constexpr int kPublishReceiptWaitTimeoutMs = 250;
        auto attempt = enqueueRuntimePublicationFireAndForget(
            std::move(lease), std::move(world), regCtx, oldHandle,
            recoveryObligationId, idleMirror);
        return attempt.waitForReceipt(kPublishReceiptWaitTimeoutMs);
    }

//==============================================================================
// RAII ガードクラス（例外安全性確保＋commit() 最適化）
//==============================================================================
class CoeffSetWriteLockGuard
{
public:
    explicit CoeffSetWriteLockGuard(AdaptiveCoeffBankSlot& s) noexcept
        : slot(s), acquired(false), committed(false) {}

    ~CoeffSetWriteLockGuard() noexcept
    {
        // commit() が呼ばれていない場合のみ、ロックを解放
        if (acquired && !committed)
            publishAtomic(slot.writeLock, false, std::memory_order_release);
    }

    bool acquire() noexcept
    {
        bool expected = false;
        // acquire: writeLock acquire CAS で直前のロック解放を観測し、CAS成功側で排他制御を確立。
        acquired = convo::compareExchangeAtomic(slot.writeLock,
                            expected,
                            true,
                            std::memory_order_acquire,
                            std::memory_order_acquire);
        return acquired;
    }

    // commit() を呼ぶことで、デストラクタでのロック解放をスキップ
    void commit() noexcept
    {
        if (!acquired || committed)
            return;

        // acquire: acquire() の CAS success と HB し、ロック下での確定インデックスを取得。
        int oldActive = consumeAtomic(slot.activeIndex, std::memory_order_acquire);
        // release: 新インデックスをgetActiveCoeffSet acquire に公開し、バッファスイッチを原子化。
        publishAtomic(slot.activeIndex, 1 - oldActive, std::memory_order_release);
        // acq_rel: 世代を原子的に increment し、getActiveCoeffSet の generation 更新を release で公開。
        convo::fetchAddAtomic(slot.generation,
                             1u,
                             std::memory_order_acq_rel);
        // release: ロック解放を次の acquire() CAS failure に公開し、排他制御を終了。
        publishAtomic(slot.writeLock, false, std::memory_order_release);
        committed = true;
    }

    [[nodiscard]] bool isAcquired() const noexcept { return acquired; }
    [[nodiscard]] bool isCommitted() const noexcept { return committed; }

    CoeffSetWriteLockGuard(const CoeffSetWriteLockGuard&) = delete;
    CoeffSetWriteLockGuard& operator=(const CoeffSetWriteLockGuard&) = delete;

    private:
        AdaptiveCoeffBankSlot& slot;
        bool acquired;
        bool committed;
    };

    // リリースキューに溜まったエントリを解放可能なものから処理する
    void processDeferredReleases();
    static void destroyDSPCoreNode(void* p) noexcept;

    // ★ F1'-b (2026-10-25): 破棄結果を返す版。pin 残留なら Deferred を返し、解放しない。
    static DestroyOutcome destroyDSPCoreNodeRetryable(void* p) noexcept;

    // ★ F1'-b: D/Q/E の deleter は void(void*) のため戻り値を受け取れない。
    //   Deferred になったポインタをエンジンの再試行リストで保持し、所有権を失わない。
    void deferDestroyRetry(DSPCore* core) noexcept;
    [[nodiscard]] std::size_t retryDeferredDestroys() noexcept;
    [[nodiscard]] std::size_t deferredDestroyResidentCount() const noexcept;
    // ★ F1'-b (2026-10-25) 監査対応: ロックフリーの在住数。
    //   tryReclaimResources / drainDeferredRetireQueues の「空なら何もしない」判定に使う。
    //   これが無いと D/Q/E/T が空のとき早期 return して再試行に到達せず、
    //   延期エントリが永久に回収されない（監査で発見した欠陥 A）。
    [[nodiscard]] std::uint32_t deferredDestroyResidentAtomic() const noexcept
    {
        return convo::consumeAtomic(deferredDestroyResidentAtomic_, std::memory_order_acquire);
    }
    [[nodiscard]] std::uint64_t deferredDestroyCount() const noexcept
    {
        return convo::consumeAtomic(deferredDestroyCount_, std::memory_order_acquire);
    }
    // F-2 (2026-10-25): quarantine slots whose destruction is deferred by a live pin.
    [[nodiscard]] std::uint32_t deferredQuarantineDestroyCount() const noexcept
    {
        return dspHandleRuntime_.deferredQuarantineDestroyCount();
    }
    mutable std::mutex deferredDestroyMutex_;
    std::vector<DSPCore*> deferredDestroy_;
    std::atomic<std::uint64_t> deferredDestroyCount_{0};
    std::atomic<std::uint32_t> deferredDestroyResidentAtomic_{0};

    // ★ F2' (2026-10-25): DSPCore の解放は destroyDSPCoreNode（static・関数ポインタとして
    //   EBR キューに渡すため this を持てない）の一本道を通る。そこで「今生きているエンジン」を
    //   1 つだけ公開し、解放直前にそのエンジンのハンドルを無効化する。
    //   前提: プロセス内の AudioEngine は同時に 1 つ（製品構成）。テストは 1 エンジンずつ
    //   逐次生成するため同じ前提が成り立つ。該当スロットが無い場合は単なる no-op。
    static std::atomic<AudioEngine*> s_handleInvalidationOwner;

    // ★ R-51 (2026-10-30): 破棄専用索引。destroyDSPCoreNode は static（関数ポインタ）で
    //   this を持てないため、登録時の (owner, slot, generation) を core ポインタで引けるようにする。
    //   破棄が確定するまで消さない（pin 保護を instance の可視性から切り離す）。
    struct DestroyIndexEntry
    {
        AudioEngine* owner = nullptr;
        std::uint32_t slot = 0;
        std::uint64_t generation = 0;
    };

    static std::mutex s_destroyIndexMutex;
    static std::unordered_map<void*, DestroyIndexEntry> s_destroyIndex;

    static bool lookupDestroyIndex(void* core, DestroyIndexEntry& out) noexcept
    {
        std::lock_guard<std::mutex> lock(s_destroyIndexMutex);
        const auto it = s_destroyIndex.find(core);
        if (it == s_destroyIndex.end())
            return false;
        out = it->second;
        return true;
    }

    static void registerDestroyIndex(void* core, const DestroyIndexEntry& entry) noexcept
    {
        std::lock_guard<std::mutex> lock(s_destroyIndexMutex);
        s_destroyIndex[core] = entry;
    }

    static void eraseDestroyIndex(void* core) noexcept
    {
        std::lock_guard<std::mutex> lock(s_destroyIndexMutex);
        s_destroyIndex.erase(core);
    }

    static void eraseDestroyIndexForOwner(AudioEngine* owner) noexcept
    {
        std::lock_guard<std::mutex> lock(s_destroyIndexMutex);
        for (auto it = s_destroyIndex.begin(); it != s_destroyIndex.end();)
            it = (it->second.owner == owner) ? s_destroyIndex.erase(it) : std::next(it);
    }

    // ★ R-51: 索引の滞留数（テスト専用の観測点）。破棄が確定したコアのエントリが
    //   残っていないこと（＝ 索引リークが無いこと）を反復テストで確認するために使う。
    static std::size_t destroyIndexResidentForTest() noexcept
    {
        std::lock_guard<std::mutex> lock(s_destroyIndexMutex);
        return s_destroyIndex.size();
    }

    // スナップショット基盤（Phase 2）
    // ==================================================================
    // ★ domain tag (v2.9): Engine の epoch ドメイン（退役は EngineISR に帰属する）
    // ★ WORK113 (2026-11-18 Owner 指示): reader が参照する provider の寿命を engine の寿命から
    //   切り離せるよう、実体は heap に置き、m_epochDomain は参照のまま残す（既存の
    //   m_epochDomain. 呼出しは不変）。admission timeout 時は epochDomainOwner_ を release し、
    //   reader が入場を完了できるようプロセス寿命へ移す。
    std::unique_ptr<convo::EpochDomain> epochDomainOwner_ {
        std::make_unique<convo::EpochDomain> (convo::RetireDomainId::EngineISR) };
    convo::EpochDomain& m_epochDomain { *epochDomainOwner_ };
    // ★ T1 (D98): reference observer — m_retireRouter より前に宣言（初期化順: observer → m_retireRouter・
    //   破棄順: m_retireRouter → observer・D97 invariant を満たす）。measurement only・retirement authority でない。
    // ★ WORK113 (2026-11-18 Owner 指示): engine 破棄後も保持基盤（router / Q / E / T / D queue）が
    //   この observer を参照するため、実体を heap に置き、fail-closed 経路では所有権を移す。
    //   参照（ポインタ）の書き換えは行わない（書き換えると publisher timeout 中の読み取りと競合する）。
    std::unique_ptr<convo::isr::WorldRetirementReferenceObserver> worldRetirementReferenceOwner_ {
        std::make_unique<convo::isr::WorldRetirementReferenceObserver>() };
    convo::isr::WorldRetirementReferenceObserver& worldRetirementReference_ {
        *worldRetirementReferenceOwner_ };
    // [work21] ISRRetireRouter — 唯一のretire/publication API入口(unique_ptr, forward-declared)
    std::unique_ptr<convo::isr::ISRRetireRouter> m_retireRouter;
    // ★ Phase 4A (v3.2.2 §16.8.4): RCUReader のタグ ID。ctor で非 RT 解決する。
    //   宣言順は RCUReader メンバより前（初期化順序）。
    const std::uint32_t audioThreadReaderTagId_ { convo::readerTagTable().resolve ("AudioThread") };
    const std::uint32_t messageThreadReaderTagId_ { convo::readerTagTable().resolve ("MessageThread") };
    const std::uint32_t coordinatorReaderTagId_ { convo::readerTagTable().resolve ("CoordinatorLoop") };
    const std::uint32_t publishDecisionTagId_ { convo::readerTagTable().resolve ("PublishDecision") };
    const std::uint32_t eqResponseReadTagId_ { convo::readerTagTable().resolve ("EQResponse") };
    const std::uint32_t rebuildDispatchReadTagId_ { convo::readerTagTable().resolve ("RebuildDispatch") };
    // ★ Phase 4E (2026-11-28): MessageThread reader の箇所別タグ。
    //   Step 5 で最長 EngineISR entry の待ちが MessageThread の保持終了と一致したが、
    //   どの関数の保持かはタグが 1 種類しかなく特定できなかった。観測目的で分割する。
    //   解決は ctor（非 RT）。計測時は文字列生成をしない。
    const std::uint32_t mtTimerTagId_ { convo::readerTagTable().resolve ("MT:Timer") };
    // ★ Phase 5 Gate 2B: Timer の Guard 別タグ（E-1b の enterFailures を Guard 単位で観測する）。
    const std::uint32_t mtTimerFadeTagId_ { convo::readerTagTable().resolve ("MT:TimerFade") };
    const std::uint32_t mtTimerCleanupTagId_ { convo::readerTagTable().resolve ("MT:TimerCleanup") };
    const std::uint32_t mtTimerDiagTagId_ { convo::readerTagTable().resolve ("MT:TimerDiag") };
    const std::uint32_t mtHealthTagId_ { convo::readerTagTable().resolve ("MT:Health") };
    const std::uint32_t mtPrepareTagId_ { convo::readerTagTable().resolve ("MT:PrepareToPlay") };
    const std::uint32_t mtReleaseTagId_ { convo::readerTagTable().resolve ("MT:ReleaseResources") };
    const std::uint32_t mtSnapshotTagId_ { convo::readerTagTable().resolve ("MT:Snapshot") };
    const std::uint32_t mtLearningTagId_ { convo::readerTagTable().resolve ("MT:Learning") };
    const std::uint32_t mtCtorDtorTagId_ { convo::readerTagTable().resolve ("MT:CtorDtor") };
    // DSP_THREAD_STATE: AudioEngine process系で使うaudio-thread専用RCU reader。
    // ★ WORK113 (2026-11-18 Owner 指示): reader オブジェクト自体も shutdown の保持対象にする。
    //   固定アドレスとし、fail-closed 経路では所有権をプロセス寿命へ移す（reader の exit() が
    //   破棄後に走っても自分のメンバーに触れるため）。
    std::unique_ptr<convo::RCUReader> audioThreadRcuReaderOwner_ {
        std::make_unique<convo::RCUReader> (m_epochDomain, audioThreadReaderTagId_) };
    convo::RCUReader& audioThreadRcuReader { *audioThreadRcuReaderOwner_ };
    // Message Thread + JUCE Timer 専用 RCU reader。
    std::unique_ptr<convo::RCUReader> messageThreadRcuReaderOwner_ {
        std::make_unique<convo::RCUReader> (m_epochDomain, messageThreadReaderTagId_) };
    convo::RCUReader& messageThreadRcuReader { *messageThreadRcuReaderOwner_ };
    // ★ Phase 3A (P0-A): CoordinatorLoop 専用 RCU reader。
    //   slot の所有権は最初に enter したスレッドに固定されるため、Coordinator thread だけが使う。
    //   登録は CoordinatorLoop の起動直後（closeReaderRegistration より前）に行う。
    std::unique_ptr<convo::RCUReader> coordinatorThreadRcuReaderOwner_ {
        std::make_unique<convo::RCUReader> (m_epochDomain, coordinatorReaderTagId_) };
    convo::RCUReader& coordinatorThreadRcuReader { *coordinatorThreadRcuReaderOwner_ };
    // CoordinatorLoop が最後に epoch を進めた head の識別情報（Coordinator thread 専用）。
    // publishes_ ring（容量 128）を 1 ms 周期で消費しないためのゲート。
    convo::isr::CoordinatorRetireAdvanceGate coordinatorRetireAdvanceGate_;
    RTLocalState rtLocalState_ {};
    RTAuxMutable rtAuxMutable_ {};
    convo::SnapshotCoordinator m_coordinator;
    GenerationManager m_generationManager;

    // ==================================================================
    // Phase 3: コマンドバッファ + ワーカースレッド
    // ==================================================================
    convo::CommandBuffer m_commandBuffer;
    convo::WorkerThread m_workerThread;
    // ★ FUTURE-9: Dedicated Coordinator Worker (NonRT). Replaces the Timer-driven
    //   processIntent / drainOverflowRing / deferred-resubmit cadence with a
    //   dedicated Worker so Scheduling Authority = Coordinator. nullptr until
    //   startCoordinatorLoop(); joined at shutdown via shutdownCoordinatorLoop().
    friend class convo::isr::CoordinatorLoop;
    void startCoordinatorLoop() noexcept;
    void shutdownCoordinatorLoop() noexcept;
    void runCoordinatorPhase() noexcept;
    // ★ Phase 3A (P0-A)
    void primeCoordinatorReader() noexcept;              // Coordinator thread で reader slot を登録
    void driveRetireReclaimFromCoordinator() noexcept;   // 保留があるときだけ epoch 前進 + reclaim
    // ★ E-1.9-B: Event-driven drain wake with fallback timeout.
    //   Delegates to ISRRetireRouter::waitForDrainSignalOrTimeout.
    //   Non-RT only (called from CoordinatorLoop::run).
    void waitForDrainSignalOrTimeout(int timeoutMs) noexcept;
    std::unique_ptr<convo::isr::CoordinatorLoop> coordinatorLoop_;
    // ★ Q2 (2026-11-08): CoordinatorLoop の join 完了（stopLoop の stopThread 成功）でのみ true。
    //   startCoordinatorLoop() で false、shutdownCoordinatorLoop() で join 結果を publish する。
    //   loop を起動していない場合は「停止済み」として true（producer 不在）。
    std::atomic<bool> coordinatorLoopStopped { true };
    std::mutex rebuildAdmissionIntentMutex_;
    RebuildAdmissionIntentState rebuildAdmissionPendingIntent_ {};

    std::atomic<float> m_currentInputHeadroomDb { -6.0f };
    std::atomic<float> m_currentOutputMakeupDb { 12.0f };
    std::atomic<float> m_currentConvInputTrimDb { 0.0f };
    std::atomic<bool> m_currentEqBypass { false };
    std::atomic<bool> m_currentConvBypass { false };
    std::atomic<convo::ProcessingOrder> m_currentProcessingOrder { convo::ProcessingOrder::ConvolverThenEQ };
    std::atomic<bool> m_currentSoftClipEnabled { true };
    std::atomic<float> m_currentSaturationAmount { 0.1f };

    std::atomic<std::uint64_t> retireQueueDepth_ { 0 };
    std::atomic<std::uint64_t> maxPendingRetireObserved_ { 0 };  // ★ Practical-1
    std::atomic<std::uint64_t> fallbackQueueDepth_ { 0 };
    std::atomic<std::uint64_t> quarantineResident_ { 0 };
    // publicationBacklog_ removed in Phase1-B; kept as always-0 legacy slot
    std::atomic<std::uint64_t> rebuildBacklog_ { 0 };
    // ★ P3-5-R16: worker ownership-take counter (take直後のみ加算・queue時は加算しない)。
    //   process lifetime 累積・reset なし。差分運用。queued==taken の再同一視をしないこと。
    std::atomic<std::uint64_t> rebuildTakeCount_ { 0 };
    // ★ P3-5-R19: B2 build-result counter（usable runtime 到達のみ加算）。
    //   validation／commit／publish では加算しない。process lifetime 累積・reset なし。
    std::atomic<std::uint64_t> rebuildBuildResultCount_ { 0 };
    // ★ P3-5-R22: commit-enqueue counter（main-site 到達のみ加算）。
    //   recovery enqueue・queue・consume・build・commit・publish では加算しない。
    //   process lifetime 累積・reset なし。差分運用。
    std::atomic<std::uint64_t> rebuildCommitEnqueueCount_ { 0 };
    std::atomic<std::uint64_t> saturationEnterCount_ { 0 };
    std::atomic<std::uint64_t> saturationExitCount_ { 0 };
    std::atomic<std::uint64_t> publicationRejectCount_ { 0 };
    std::atomic<std::uint8_t> semanticTransactionState_ {
        static_cast<std::uint8_t>(convo::isr::SemanticTransactionState::Building)
    };
    std::atomic<std::uint64_t> rebuildCollapseCount_ { 0 };
    std::atomic<int> retirePressureLevel_ { 0 };
    std::atomic<bool> retirePressureCoalescingActive_ { false };
    std::atomic<bool> retirePressurePublicationThrottleActive_ { false };
    std::atomic<bool> retirePressureAdmissionStrict_ { false };
    // [work39 Phase 1] Restore 世代識別子
    std::atomic<uint64_t> m_restoreGeneration_{0};
    std::atomic<convo::RestorePhase> m_restorePhase_{convo::RestorePhase::None};
    // [work39 Phase 6] HardReset publish 排他用世代番号
    std::atomic<uint64_t> m_lastHardResetGeneration_{0};
    // [work39 Phase 6] Suppression Probe
    std::atomic<uint32_t> m_probeBudget_{0};
    std::atomic<uint64_t> m_lastProbeUs_{0};
    std::atomic<bool>     m_suppressionActive_{false};
    // ProbeState 状態機械（問題E: 二重返却防止）
    struct ProbeState {
        uint64_t publishSeqBefore{0};
        uint64_t pendingRetireBefore{0};
        uint64_t retireAgeBefore{0};
        uint64_t startedUs{0};
        enum class ReserveState : uint8_t { Idle, Reserved, Committed, RolledBack };
        ReserveState reserveState{ReserveState::Idle};
        uint32_t failureCount{0};
    };
    ProbeState m_probeState_;
    // [work37 Phase 9.41] Suppression開始時刻 — RebuildSuppressionTTL監視用
    std::atomic<uint64_t> suppressionStartUs_ { 0 };
    std::atomic<bool> retireProtectiveModeActive_ { false };
    std::atomic<std::uint64_t> prevDroppedSnapshot_ { 0 };
    std::atomic<std::uint64_t> prevQuarantineFallbackDropSnapshot_ { 0 };  // ★ work88: Quarantine fallback drop 監視（前回 snapshot）
    std::atomic<std::uint64_t> prevRecoveryIntentDropSnapshot_ { 0 };  // ★ work88 (六次レビュー): Recovery Intent drop 監視（前回 snapshot）
    std::atomic<std::uint64_t> retireEscalationCount_ { 0 };
    std::atomic<std::uint64_t> retireProtectiveModeEnterCount_ { 0 };

    // ★ work88 (Phase 3): requestReclaim が epoch 安全でない場合の保留 reclaim handle。
    //   requestReclaim は RT Reader が古い epoch を参照中の間、reclaim を遅延する。
    //   この遅延は次ブロックサイクルで解消するが、単発呼び出しでは再試行されないため、
    //   保留リストに登録し、drainDeferredRetireQueues（定期的に minReaderEpoch が進んだ後に
    //   実行）で再試行する。これにより slot リークを防ぐ（DELETED-2/3 の epoch 契約は維持）。
    //   スレッド安全性: retireDSPHandleForRuntime（複数スレッド）と drainDeferredRetireQueues
    //   （Timer）からアクセスされるため mutex で保護。
    // ★ dash2 §2.2 (Phase A2 — G14): DSPHandle → ReclaimIdentity（handle + retireSequence）に昇格。
    //   reclaim obligation の identity を実体 authority として確立（H.11.11.6）。
    //   empty() は isFullyDrained（Layer 1）の reclaim completion 判定に使用（INV-X3-5）。
    // ★ STG-9-D1 / RC-1: 本リストは reclaim accounting の owner でもある。
    //   「entry 1 件 = reclaimInFlightCount_ +1 1 回」を不変条件として維持する。
    //   entry は必ず requestReclaim の deferred 戻り（= reclaimNormal の唯一の +1・
    //   Coordinator.cpp:705）と同時に登録され、消滅時は必ず onReclaimEnd（-1）と対になる:
    //     success consume → reclaimNormal の既存 -1（Coordinator.cpp:716）
    //     terminal drop   → drainDeferredRetireQueues の !isRetired 分岐
    //   ［ReclaimIdentity は NonRT ReclaimAuthority 専用（AC-ISR-1 / 第七者 #12）］
    std::vector<convo::isr::ReclaimIdentity> pendingReclaimHandles_;
    mutable std::mutex pendingReclaimHandlesMutex_;

    // ★ work88 (六次レビュー — Recovery 発行経路の配線漏れ修正):
    //   quarantine 検出時に Recovery を発行するため、現在 publish された構成の snapshot を保持。
    //   enqueuePublicationIntentForRuntimeCommit が sealedSnapshot を受け取る時点で更新し、
    //   QuarantineIntentHandler が submitRecoveryIntent(handle, currentBuildSnapshot_) を呼ぶ。
    //   Recovery semantic = 現在のユーザー構成を再 build + quarantined 除外（計画書:608-610）。
    //   アクセスは NonRT（publish / quarantine / coordinator）のみ → mutex 保護で十分。
    convo::RuntimeBuildSnapshot currentBuildSnapshot_{};
    mutable std::mutex currentBuildSnapshotMutex_;
    std::atomic<std::uint64_t> maxRetireDeferralEpochs_ { 256 };
    std::atomic<double> maxRetireWallClockMs_ { 5000.0 };
    std::atomic<double> reclaimLatency_ { 0.0 };
    std::atomic<int> retireHighWatermark_ { 3072 };
    std::atomic<int> retireLowWatermark_ { 1024 };
    std::atomic<bool> retireSaturationActive_ { false };
    std::atomic<bool> retireSaturationRecoveryPending_ { false };
    // ★ dash2 §1.9 (Phase E): authoritative runtime 非存在時の initial quarantine を silent absorb
    //   した回数（無駄な RebuildThread 起床の抑制 — quarantineAbsorption テレメトリ）。
    std::atomic<std::uint64_t> quarantineAbsorptionCount_ { 0 };
    std::atomic<std::uint64_t> retireSaturationRecoveryBaselinePublishCount_ { 0 };
    std::atomic<std::int64_t> emergencyReclaimWindowStartTicks_ { 0 };
    std::atomic<std::int64_t> emergencyReclaimLastBoostTicks_ { 0 };
    std::atomic<int> emergencyReclaimBoostCount_ { 0 };
    std::atomic<int> m_currentOversamplingFactor { 0 };
    std::atomic<convo::OversamplingType> m_currentOversamplingType { convo::OversamplingType::IIR };
    std::atomic<int> m_currentDitherBitDepth { 24 };
    std::atomic<convo::NoiseShaperType> m_currentNoiseShaperType { convo::NoiseShaperType::Psychoacoustic };

    static constexpr int DEFAULT_IR_FADE_SAMPLES = 2048;
    static constexpr int DEFAULT_EQ_FADE_SAMPLES = 256;
    static constexpr int DEFAULT_NS_FADE_SAMPLES = 1024;
    static constexpr int DEFAULT_AGC_FADE_SAMPLES = 128;
    std::atomic<int> m_irFadeSamples{ DEFAULT_IR_FADE_SAMPLES };
    std::atomic<int> m_eqFadeSamples{ DEFAULT_EQ_FADE_SAMPLES };
    std::atomic<int> m_nsFadeSamples{ DEFAULT_NS_FADE_SAMPLES };
    std::atomic<int> m_agcFadeSamples{ DEFAULT_AGC_FADE_SAMPLES };
    std::atomic<bool> m_pendingIRChange{ false };
    std::atomic<bool> m_pendingNSChange{ false };
    std::atomic<bool> m_pendingAGCChange{ false };
    // Audio Thread -> Message Thread 反映確認用 (RT安全: atomic store/fetch_add のみ)
    // Non-RT diagnostics: most recently rejected rebuild generation in commitNewDSP.
    juce::AudioBuffer<float> m_fadeFloatBuffer;
    juce::AudioBuffer<double> m_fadeDoubleBuffer;

    // ==================================================================
    // ISR Phase 0: Lifecycle Isolation Runtime（P0-A0）
    // ==================================================================

    convo::isr::LifecycleIsolationRuntime lifecycleRuntime_;
    convo::isr::LifecycleBarrierRuntime lifecycleBarrierRuntime_{ lifecycleRuntime_ };

    // ===================== ISR Phase 1-9: Core Runtimes =====================
    convo::isr::RuntimeIntentCoordinator runtimePublicationBridge_;
    // ★ A-1/A2: RuntimeWorldAuthority — single owner of Publication + Lifetime (formerly Retire) state.
    convo::isr::RuntimeWorldAuthority worldAuthority_;

    // ── HW-1: Publication Metadata Propagation ──
    // PublishReceipt: Publication 時に発行される DSP + Epoch の組。
    // Timer の CAS retire パスで epoch を伝搬するために使用される。
    struct PublishReceipt {
        convo::isr::DSPHandle handle{};  // ★ P0-2b: 唯一の識別子（DSPCore* 削除）
        convo::isr::PublicationEpoch publicationEpoch{0};
        convo::isr::PublicationGeneration generation{0};
    };
    static_assert(std::is_nothrow_move_assignable_v<PublishReceipt>,
        "PublishReceipt must be nothrow move assignable");

    // ★ Semantic State: optional が Receipt 有無の唯一の状態（単一情報源）
    std::optional<PublishReceipt> pendingReceipt_;
    // ★ Synchronization primitive only（状態ではない）
    std::atomic<bool> receiptReady_{false};
    // ★ Fatal: Coordinator ライフサイクル状態
    std::atomic<bool> fatal_{false};
    // ★ 不一致カウンタ
    std::atomic<uint32_t> mismatchCount_{0};
    static constexpr uint32_t kMaxMismatch = 5;  // ★ FIX-D1: deprecated → kMaxEpochDrift へ移行
    static constexpr uint64_t kMaxEpochDrift = 10;  // ★ FIX-D1: epoch 差分ベース閾値

    // ★ Retire 分類診断カウンタ（増加のみ。relaxed で十分）
    std::atomic<uint64_t> normalRetireCount_{0};      // Normal Retire: receipt 一致
    std::atomic<uint64_t> fallbackRetireCount_{0};    // Fallback Retire: receipt なし
    std::atomic<uint64_t> emergencyRetireCount_{0};   // Emergency Retire: 不一致/fatal

    convo::isr::DSPQuarantineManager dspQuarantineManager_;
    convo::isr::ClosureGraphWalker closureGraphWalker_;

    //=== 段階2: closure evidence の状態 ===//
    //   pending / inFlight は closureEvidenceMutex_ が守る。inFlight は flush guard 保持中だけ触る。
    //   evidenceRoot_ は evidenceRootGate_ が排他し、切り替えは flush guard 保持中に行う。
    mutable std::mutex closureEvidenceMutex_;
    std::atomic<bool> closureEvidenceFlushGuard_ { false };
    PendingClosureEvidence closureEvidencePending_ {};
    PendingClosureEvidence closureEvidenceInFlight_ {};
    bool closureEvidenceInFlightActive_ = false;
    std::int64_t closureEvidenceLastFlushTicks_ = 0;
    std::filesystem::path closureEvidenceOutputPath_ {};
    std::uint32_t closureEvidenceSlot_ = convo::isr::kNoClosureSlot;
    std::filesystem::path evidenceRoot_ {};
    EvidenceRootGate evidenceRootGate_;
    // ★ 段階3修正2 (Major 4): このエンジンの最終 manifest 出力結果（Engine 単位）。
    std::atomic<bool> finalEvidenceManifestWritten_ { false };
    std::atomic<bool> closureEvidenceEnabled_ { true };
    std::atomic<std::uint64_t> closureEvidenceRootSwitchFailureCount_ { 0 };
    std::atomic<std::uint64_t> closureEvidenceSlotExhaustedCount_ { 0 };
    std::atomic<std::uint64_t> closureEvidenceReopenFailureCount_ { 0 };
    std::atomic<std::uint64_t> closureEvidenceLockFailureCount_ { 0 };
    std::atomic<std::uint64_t> closureEvidenceBuildFailureCount_ { 0 };
    std::atomic<std::uint64_t> closureEvidenceEmptyDescriptorCount_ { 0 };
    std::atomic<std::uint64_t> closureEvidenceEmptyTopologyPublishCount_ { 0 };
    std::atomic<std::uint64_t> closureEvidenceValidationUnsupportedCount_ { 0 };
    std::atomic<std::uint64_t> closureEvidenceRestoreCount_ { 0 };
    std::atomic<std::uint64_t> closureEvidenceRestoreSkippedCount_ { 0 };
#if defined(CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS)
    // テスト専用の停止点（T21e / T21f / T21g / T21j）。Production ビルドには存在しない。
    std::atomic<bool> pauseEmitRequested_ { false };
    std::atomic<bool> pauseEmitReached_ { false };
    std::atomic<bool> pauseEmitRelease_ { false };
    std::atomic<bool> pausePublishRequested_ { false };
    std::atomic<bool> pausePublishReached_ { false };
    std::atomic<bool> pausePublishRelease_ { false };
    std::atomic<int> pausePublishStage_ { 0 };
#endif

    convo::isr::DebugRuntime debugRuntime_;
    // ★ 段階4: payload tier の観測記録（engine 単位・累積カウンタ + 固定長履歴）。
    convo::isr::PayloadTierEvidenceRecorder payloadTierRecorder_;
    // ★ A2: retireRuntime_ / retireRuntimeEx_ moved into RuntimeWorldAuthority::lifetime_
    //   (sole owner). AudioEngine reaches them only via worldAuthority_.lifetime().
    convo::isr::ShutdownRuntime shutdownRuntime_;
    convo::isr::EvidenceExporter evidenceExporter_;
    // ★ WORK113: observer が指す telemetry も engine 破棄後に参照され得るため heap に置く。
    std::unique_ptr<convo::isr::WorldRetirementTelemetry> worldRetirementTelemetryOwner_ {
        std::make_unique<convo::isr::WorldRetirementTelemetry>() };
    convo::isr::WorldRetirementTelemetry& worldRetirementTelemetry_ {
        *worldRetirementTelemetryOwner_ };   // ★ T1: world retirement 観測 telemetry（観測値のみ・authority でない・D86）
    convo::isr::WorldLifecycleAudit worldLifecycleAudit_;
    convo::isr::BudgetManager budgetManager_;
    convo::isr::FailureHandler failureHandler_;
    convo::isr::IntrospectionConsole introspectionConsole_;
    convo::RuntimeHealthMonitor m_healthMonitor;  // ★ P1-8: Pull型監視エンジン

    std::array<std::atomic<std::uint64_t>, convo::kObserveChannelCount> observeLastSeenGeneration_ {};
    std::array<std::atomic<std::uint64_t>, convo::kObserveChannelCount> observeLastSeenSequenceId_ {};
    std::atomic<std::uint64_t> observeMonotonicViolationCount_ { 0 };
    std::atomic<bool> observeMonotonicRollbackRequested_ { false };

    // ★ Engine インスタンス識別子 (全局一意。再生成後もユニーク)
    static std::atomic<uint64_t> s_nextEngineInstanceId_;

    // ★ 2026-10-30 (別変更単位 / 診断のみ): プロセス内で生存している AudioEngine の件数。
    //   目的は「複数インスタンスが存在した事実を観測すること」だけ。生成の禁止・例外化・assert は行わない。
    //   インクリメントはコンストラクタの末尾（正常に成立した実例だけ）、デクリメントはデストラクタの末尾で行う。
    static std::atomic<int> s_engineInstanceCount_;

    // ★ テスト専用の読み取りアクセサ（実行時の件数を確認するため）。
    [[nodiscard]] static int engineInstanceCountForTest() noexcept
    {
        return convo::consumeAtomic(s_engineInstanceCount_, std::memory_order_acquire);
    }

    // ★ WORK113: プロセス寿命へ移した reader 基盤（provider）の累計（テスト・診断用）。
    static std::atomic<int> s_abandonedReaderSubstrates_;
    [[nodiscard]] static int abandonedReaderSubstratesForTest() noexcept
    {
        return convo::consumeAtomic(s_abandonedReaderSubstrates_, std::memory_order_acquire);
    }

    // ★ WORK113 (2026-11-18 Owner 指示): 移譲先の到達可能性を明示するための固定容量テーブル。
    //   abandon した基盤の 4 つの実体を記録し、テスト・診断から同一性を確認できるようにする。
    //   確保を伴わない（失敗経路が無い）ため、記録に失敗して所有権を失うことはない。
    struct AbandonedReaderSubstrate
    {
        const void* router;
        const void* domain;
        const void* observer;
        const void* telemetry;
        const void* audioReader;
        const void* messageReader;
    };
    static constexpr int kMaxAbandonedReaderSubstrates = 8;
    // static storage なのでゼロ初期化される（NSDMI は enclosing class 内では使えない）。
    inline static AbandonedReaderSubstrate
        s_abandonedSubstrates_[kMaxAbandonedReaderSubstrates];

    // ★ WORK113: 診断用索引の容量超過（9 件目以降）。所有権の根拠ではなく診断の取りこぼしを数える。
    static std::atomic<int> s_abandonedSubstrateOverflow_;
    [[nodiscard]] static int abandonedSubstrateOverflowForTest() noexcept
    {
        return convo::consumeAtomic (s_abandonedSubstrateOverflow_, std::memory_order_acquire);
    }

    // ★ WORK113: shutdown の静止判定の実測（テスト・診断用）。
    //   publishers idle の失敗と reader admission idle の失敗を別々に数える。
    static std::atomic<int> s_shutdownPublisherIdleFailures_;
    static std::atomic<int> s_shutdownReaderAdmissionIdleFailures_;
    static std::atomic<int> s_shutdownEngineReaderBusy_;
    // ★ WORK113: 直近の shutdown で hold に入った理由（quiescent なら nullptr）。
    static std::atomic<const char*> s_lastShutdownHoldReason_;
    [[nodiscard]] static const char* lastShutdownHoldReasonForTest() noexcept
    {
        return convo::consumeAtomic (s_lastShutdownHoldReason_, std::memory_order_acquire);
    }
    [[nodiscard]] static int shutdownPublisherIdleFailuresForTest() noexcept
    {
        return convo::consumeAtomic (s_shutdownPublisherIdleFailures_, std::memory_order_acquire);
    }
    [[nodiscard]] static int shutdownReaderAdmissionIdleFailuresForTest() noexcept
    {
        return convo::consumeAtomic (s_shutdownReaderAdmissionIdleFailures_, std::memory_order_acquire);
    }
    [[nodiscard]] static int shutdownEngineReaderBusyForTest() noexcept
    {
        return convo::consumeAtomic (s_shutdownEngineReaderBusy_, std::memory_order_acquire);
    }

    [[nodiscard]] static bool abandonedSubstrateContainsReadersForTest (const void* router,
                                                                        const void* audioReader,
                                                                        const void* messageReader) noexcept
    {
        int n = convo::consumeAtomic (s_abandonedReaderSubstrates_, std::memory_order_acquire);
        if (n > kMaxAbandonedReaderSubstrates)
            n = kMaxAbandonedReaderSubstrates;
        for (int i = 0; i < n; ++i)
        {
            if (s_abandonedSubstrates_[i].router == router
                && s_abandonedSubstrates_[i].audioReader == audioReader
                && s_abandonedSubstrates_[i].messageReader == messageReader)
                return true;
        }
        return false;
    }

    [[nodiscard]] static bool abandonedSubstrateContainsForTest (const void* router,
                                                                 const void* domain) noexcept
    {
        int n = convo::consumeAtomic (s_abandonedReaderSubstrates_, std::memory_order_acquire);
        if (n > kMaxAbandonedReaderSubstrates)
            n = kMaxAbandonedReaderSubstrates;
        for (int i = 0; i < n; ++i)
        {
            if (s_abandonedSubstrates_[i].router == router
                && s_abandonedSubstrates_[i].domain == domain)
                return true;
        }
        return false;
    }

    // ★ WORK113 テスト専用: terminal shutdown の待機時間（既定 5000 ms）。
    //   待つ/待たないの判断（同期契約）は変えず、時間だけを差し替える。
    //   設定経路は friend のテストアクセスだけで、製品コードからは設定できない。
    std::atomic<int> shutdownWaitTimeoutMs_ { 5000 };
    // ★ テスト専用: publisher idle の待ちだけを差し替える（0 = shutdownWaitTimeoutMs_ と同じ）。
    //   admission の待ち（意図的に短くする対象）と一緒に延ばさないために分ける。
    std::atomic<int> shutdownPublisherWaitTimeoutMs_ { 0 };
    // ★ C-09 (2026-12-04): callback と破棄の排他を担う owner lease。
    //   dtor 先頭で detach() し、実行中の callback の完了を待つ。
    OwnerLeasePtr ownerLease_ { std::make_shared<convo::OwnerLease<AudioEngine>>() };
    uint64_t engineInstanceId_{0};

    // ==================================================================
    // ISR Phase 1: RT Execution Frame Separation（P0-A1）
    // ==================================================================
        convo::isr::RTCapabilityFirewall rtCapabilityFirewall_;
        convo::isr::RTAllocatorFirewall rtAllocatorFirewall_;
        convo::isr::RTTraceRelay rtTraceRelay_;

        // Current fade accumulator (RCU-managed, updated during crossfade)
        convo::isr::FadeAccumulator currentFade_{ 0.0, 0.0, false };

        // ==================================================================
        // ISR Phase 2: DSPHandle Runtime（P0-A2）
        // ==================================================================
        convo::isr::DSPHandleRuntime dspHandleRuntime_;
        // ★ Phase 5 Gate 2B: Pending Pin Registry（PIN-4: dspHandleRuntime_ より後に宣言する）。
        //   破棄順は registry → dspHandleRuntime_ となり、Pin の release が生きた runtime に届く。
        PendingPublishPinRegistry pendingPublishPins_;
        // ★ Phase 5 Gate 3: 個体単位の Pending DSP Retire Registry（Timer / shutdown 専用）。
        PendingDSPRetireRegistry pendingDspRetires_;
        // ★ Phase 5 IRFix-R: Registry 登録失敗時の再試行ラッチ（MessageThread 専用）。
        PendingDspCompletionRetire pendingDspCompletionRetire_;
        // ★ PR-2: idle publish attempt table と baseline / wake 分離状態。
        IdlePublishAttemptTable idlePublishAttempts_;
        IdlePublishAttemptBaseline idlePublishAttemptBaseline_;
        IdlePublishWakeBaseline idlePublishWakeBaseline_;
        std::uint64_t nextIdlePublishBaselineId_ = 1;
        bool idlePublishBaselineFrozen_ = false;
        // ★ PR-2: helper の予約区間と drain が共有する NonRT 専用 Gate（G）。
        //   全構成で同一レイアウト（テスト用マクロで出し分けない）。
        std::mutex idlePublishAttemptGateMutex_;
        // ★ PR-2: drain 実行中スレッド ID（O）。再入判定専用で、排他は G が担保する。
        std::atomic<std::thread::id> idlePublishDrainOwnerThread_ { std::thread::id{} };
        // ★ Phase 5 IRFix-R: 観測専用カウンタ（Crossfade 完了判定・退役判定・Admission 判定には使わない）。
        std::atomic<std::uint64_t> dspCrossfadeCompletedCount_ { 0 };
        std::atomic<std::uint64_t> idlePublishOnCompletionCount_ { 0 };
        std::atomic<std::uint64_t> idlePublishAttemptCompletedCount_ { 0 };
        std::atomic<std::uint64_t> idlePublishObservedOnCompletionCount_ { 0 };
        std::atomic<std::uint64_t> dspCrossfadeRegisterDeferredCount_ { 0 };
        std::atomic<std::uint64_t> deferredWakeAfterIdlePublishCount_ { 0 };
        std::atomic<std::uint64_t> deferredFadingActiveCount_ { 0 };
        std::atomic<std::uint64_t> deferredStaleDiscardCount_ { 0 };
        // ★ P0-A/案C (2026-11-29): SequenceStale discard の再評価通知（RebuildThread → Message）。
        //   最新 1 件の latch。payload（handle / DSP）は保持しない（要求の再構築は Message 側で行う）。
        struct DeferredDiscardNotice
        {
            bool valid = false;
            int generation = 0;
            std::uint64_t structuralHash = 0;
            std::int64_t discardedAtUs = 0;
        };
        // 再評価の期限と上限（Admission の 30 秒 TTL とは独立の停止条件）。
        static constexpr std::int64_t kDeferredDiscardReevalDeadlineUs = 30'000'000;
        static constexpr int kDeferredDiscardMaxReevaluations = 2;
        mutable std::mutex deferredDiscardNoticeMutex_;
        DeferredDiscardNotice deferredDiscardNotice_ {};
        std::atomic<bool> deferredDiscardNoticePending_ { false };
        std::atomic<std::uint64_t> deferredDiscardNoticeCount_ { 0 };
        std::atomic<std::uint64_t> deferredDiscardReevalCount_ { 0 };
        std::atomic<std::uint64_t> deferredDiscardReevalLimitCount_ { 0 };
        std::atomic<std::uint64_t> deferredDiscardReevalHash_ { 0 };
        // ★ P0 (2026-11-29): 再評価キーの有効性。hash の 0 は「IR なし」と「未初期化」で
        //   衝突するため、hash 単独ではなく (valid, hasIr, hash) で同一性を判定する。
        std::atomic<bool> deferredDiscardReevalKeyValid_ { false };
        std::atomic<bool> deferredDiscardReevalKeyHasIr_ { false };
        std::atomic<int> deferredDiscardReevalAttempts_ { 0 };
        // 直近に Timer 経路で退役させた個体の runtimeUuid（照合用・観測専用）。
        std::atomic<std::uint64_t> lastTimerRetiredRuntimeUuid_ { 0 };
        // ★ Phase 5 Gate 2B: idle publish の失敗計数（診断）。0 が正常。
        std::atomic<std::uint64_t> idlePublishSkippedCount_ { 0 };
        std::atomic<std::uint64_t> idlePublishPinFailureCount_ { 0 };
        std::atomic<std::uint64_t> idlePublishBuildFailureCount_ { 0 };
        std::atomic<std::uint64_t> idlePublishPinRegistryRejectedCount_ { 0 };
        std::atomic<std::uint64_t> idlePublishEnqueueFailureCount_ { 0 };
        // ★ Phase 5 Gate 3: Watchdog が AudioThread へ要求した安全中断の回数（診断）。
        std::atomic<std::uint64_t> crossfadeAbortRequestCount_ { 0 };
        convo::isr::CrossfadeAuthorityRuntime crossfadeAuthorityRuntime_;
        mutable std::mutex runtimeDSPHandleMapMutex_;
        // ★ FUTURE-6 (work88): std::unordered_map → DSPHandleTable（固定容量 open addressing,
        //   O(1) 前方 find/insert/erase。ヒープ確保なし）
        convo::isr::DSPHandleTable runtimeDSPHandleMap_;
        // ==================================================================
    public:
        // ★ A3 Step 4: QuarantineIntentHandler sources DSPHandleRuntime / DSPQuarantineManager
        //   through HandlerContext.engine (Step-4-scoped boundary). Step 6 removes Engine dependency.
        convo::isr::DSPHandleRuntime& dspHandleRuntime() noexcept { return dspHandleRuntime_; }
        // ★ Phase 5 Gate 2B: Pending Pin の観測（テスト・診断専用。状態は変更しない）。
        [[nodiscard]] std::size_t pendingPublishPinCountForTest() const noexcept
        {
            return pendingPublishPins_.pendingCount();
        }
        [[nodiscard]] PendingPublishPinRegistry::Counters pendingPublishPinCountersForTest() const noexcept
        {
            return pendingPublishPins_.counters();
        }
        [[nodiscard]] std::uint64_t idlePublishSkippedCountForTest() const noexcept
        {
            return convo::consumeAtomic(idlePublishSkippedCount_, std::memory_order_acquire);
        }
        [[nodiscard]] std::uint64_t idlePublishPinFailureCountForTest() const noexcept
        {
            return convo::consumeAtomic(idlePublishPinFailureCount_, std::memory_order_acquire);
        }
        [[nodiscard]] std::uint64_t idlePublishBuildFailureCountForTest() const noexcept
        {
            return convo::consumeAtomic(idlePublishBuildFailureCount_, std::memory_order_acquire);
        }
        [[nodiscard]] std::uint64_t idlePublishPinRegistryRejectedCountForTest() const noexcept
        {
            return convo::consumeAtomic(idlePublishPinRegistryRejectedCount_, std::memory_order_acquire);
        }
        [[nodiscard]] std::uint64_t idlePublishEnqueueFailureCountForTest() const noexcept
        {
            return convo::consumeAtomic(idlePublishEnqueueFailureCount_, std::memory_order_acquire);
        }
        [[nodiscard]] std::uint64_t idlePublishAttemptCompletedCountForTest() const noexcept
        {
            return convo::consumeAtomic(idlePublishAttemptCompletedCount_, std::memory_order_acquire);
        }
        [[nodiscard]] std::uint64_t crossfadeAbortRequestCountForTest() const noexcept
        {
            return convo::consumeAtomic(crossfadeAbortRequestCount_, std::memory_order_acquire);
        }
        // ★ Phase 5 Gate 3: Pending DSP Retire の観測（テスト・診断専用。状態は変更しない）。
        [[nodiscard]] std::size_t pendingDspRetireCountForTest() const noexcept
        {
            return pendingDspRetires_.pendingCount();
        }
        [[nodiscard]] PendingDSPRetireRegistry::Counters pendingDspRetireCountersForTest() const noexcept
        {
            return pendingDspRetires_.counters();
        }
        // ★ Phase 5 IRFix-R: DSP crossfade 完了・idle publish・退役・deferred の観測値。
        //   観測専用（判定には使わない）。CLI サマリと Harness が同じ値を読む。
        struct DspCrossfadeTelemetry
        {
            std::uint64_t dspCrossfadeCompleted = 0;
            std::uint64_t idlePublishOnCompletion = 0;
            std::uint64_t idlePublishObservedOnCompletion = 0;
            std::uint64_t pendingRetiredByTimer = 0;
            std::uint64_t pendingRetireRegistrationDeferred = 0;
            std::uint64_t retainedAtShutdown = 0;
            std::uint64_t deferredFadingActive = 0;
            std::uint64_t staleDiscard = 0;
            std::uint64_t deferredWakeAfterIdlePublish = 0;
            // ★ P0-A/案C: SequenceStale discard の通知 / 再評価 / 上限停止（観測専用）。
            std::uint64_t deferredSequenceStaleNotice = 0;
            std::uint64_t deferredSequenceStaleReeval = 0;
            std::uint64_t deferredSequenceStaleReevalLimited = 0;
            std::uint64_t pendingDspRetire = 0;
            std::uint64_t lastRetiredRuntimeUuid = 0;
        };

        [[nodiscard]] DspCrossfadeTelemetry dspCrossfadeTelemetry() const noexcept
        {
            const auto counters = pendingDspRetires_.counters();
            DspCrossfadeTelemetry t {};
            t.dspCrossfadeCompleted =
                convo::consumeAtomic(dspCrossfadeCompletedCount_, std::memory_order_acquire);
            t.idlePublishOnCompletion =
                convo::consumeAtomic(idlePublishOnCompletionCount_, std::memory_order_acquire);
            t.idlePublishObservedOnCompletion =
                convo::consumeAtomic(idlePublishObservedOnCompletionCount_, std::memory_order_acquire);
            t.pendingRetiredByTimer = counters.retiredByTimer;
            t.pendingRetireRegistrationDeferred = counters.registrationDeferred;
            t.retainedAtShutdown = counters.retainedAtShutdown;
            t.deferredFadingActive =
                convo::consumeAtomic(deferredFadingActiveCount_, std::memory_order_acquire);
            t.staleDiscard =
                convo::consumeAtomic(deferredStaleDiscardCount_, std::memory_order_acquire);
            t.deferredWakeAfterIdlePublish =
                convo::consumeAtomic(deferredWakeAfterIdlePublishCount_, std::memory_order_acquire);
            t.deferredSequenceStaleNotice =
                convo::consumeAtomic(deferredDiscardNoticeCount_, std::memory_order_acquire);
            t.deferredSequenceStaleReeval =
                convo::consumeAtomic(deferredDiscardReevalCount_, std::memory_order_acquire);
            t.deferredSequenceStaleReevalLimited =
                convo::consumeAtomic(deferredDiscardReevalLimitCount_, std::memory_order_acquire);
            t.pendingDspRetire = pendingDspRetires_.pendingCount();
            t.lastRetiredRuntimeUuid =
                convo::consumeAtomic(lastTimerRetiredRuntimeUuid_, std::memory_order_acquire);
            return t;
        }

        // サマリ 1 行（Logger）。shutdown 経路で 1 回だけ出力する。
        void logDspCrossfadeTelemetry() const noexcept
        {
            const auto t = dspCrossfadeTelemetry();
            juce::Logger::writeToLog(juce::String::formatted(
                "[XFADE_SUMMARY] completed=%llu idlePublishOnCompletion=%llu "
                "idlePublishObservedOnCompletion=%llu pendingRetireTimer=%llu "
                "registerDeferred=%llu retainedAtShutdown=%llu deferredFadingActive=%llu "
                "staleDiscard=%llu deferredWake=%llu pending=%llu lastRetiredUuid=%llu",
                static_cast<unsigned long long>(t.dspCrossfadeCompleted),
                static_cast<unsigned long long>(t.idlePublishOnCompletion),
                static_cast<unsigned long long>(t.idlePublishObservedOnCompletion),
                static_cast<unsigned long long>(t.pendingRetiredByTimer),
                static_cast<unsigned long long>(t.pendingRetireRegistrationDeferred),
                static_cast<unsigned long long>(t.retainedAtShutdown),
                static_cast<unsigned long long>(t.deferredFadingActive),
                static_cast<unsigned long long>(t.staleDiscard),
                static_cast<unsigned long long>(t.deferredWakeAfterIdlePublish),
                static_cast<unsigned long long>(t.pendingDspRetire),
                static_cast<unsigned long long>(t.lastRetiredRuntimeUuid)));
        }

        // テスト専用: Registry 登録失敗の決定的注入。
        void setPendingDspRetireForceRegistrationFailureForTest(bool on) noexcept
        {
            pendingDspRetires_.setForceRegistrationFailureForTest(on);
        }
        [[nodiscard]] bool pendingDspCompletionRetireActiveForTest() const noexcept
        {
            return pendingDspCompletionRetire_.active;
        }
        [[nodiscard]] const void* fadingDspAddressForTest() const noexcept
        {
            return convo::consumeAtomic(fadingRuntimeDSPSlot, std::memory_order_acquire);
        }
        convo::isr::DSPQuarantineManager& dspQuarantineManager() noexcept { return dspQuarantineManager_; }
        // ★ A3 Step 5-2: PublishExecutor reaches the sole commit() Authority (HANDLER-1: no bypass).
        convo::isr::RuntimeWorldAuthority& worldAuthority() noexcept { return worldAuthority_; }
        const convo::isr::RuntimeWorldAuthority& worldAuthority() const noexcept { return worldAuthority_; }
        // ★ T1 (D86): World retirement observation telemetry（sampler / export が読み取り・観測値のみ）。
        convo::isr::WorldRetirementTelemetry& worldRetirementTelemetry() noexcept { return worldRetirementTelemetry_; }
        const convo::isr::WorldRetirementTelemetry& worldRetirementTelemetry() const noexcept { return worldRetirementTelemetry_; }
        // ★ T1 (D99): World retirement reference observer（event-driven・measurement only・D94/D99）。
        convo::isr::WorldRetirementReferenceObserver& worldRetirementReference() noexcept { return worldRetirementReference_; }
        const convo::isr::WorldRetirementReferenceObserver& worldRetirementReference() const noexcept { return worldRetirementReference_; }
        // ★ T1 (D91): window-reset measurement request API（Non-RT 限定・D91 基準 1・2）。
        //   Start/End request は atomic CAS（Idle→StartRequested・Running→EndRequested・D91.1 上書き・重複要求契約）。
        //   実測ツール / テストから呼ぶ。window transition は sampler（timerCallback）が唯一実行する（D91 基準 3）。
        void requestWorldRetirementMeasurementStart() noexcept
        {
            worldRetirementTelemetry_.requestMeasurementStart();
        }
        void requestWorldRetirementMeasurementEnd() noexcept
        {
            worldRetirementTelemetry_.requestMeasurementEnd();
        }
        // ★ T1 (D100): テスト用 — world retirement sampler を手動駆動（JUCE Timer がヘッドレスで動かない場合）。
        //   ★ T1 (G2-2): production timerCallback と同一の measurement step（transfer + estimate/max +
        //   tag + samplerTick + reference 同期）を実行する。observedOutstandingMax / windowTag も
        //   production と同一経路で更新される（Telemetry API の直接操作はしない）。
        void driveWorldRetirementSamplerForMeasurement() noexcept
        {
            runWorldRetirementMeasurementStep();
        }
        // ★ T1 (G2-1): テスト用 — storage 側の物理 World 破壊数（authoritative release observation の一次情報源・D86）。
        //   読み取り専用。measurement authority は変更しない（R1 regression guard の期待値計算に使用）。
        [[nodiscard]] std::uint64_t worldReclaimCountForMeasurement() const noexcept
        {
            return m_retireRouter ? m_retireRouter->worldReclaimCount() : 0;
        }
        // ★ T1 (D100.4): テスト用 — world retirement reclaim を手動駆動（JUCE Timer がヘッドレスで動かない場合）。
        //   production では timerCallback が tryReclaimResources() を定期実行するが、ヘッドレスでは動かないため、
        //   epoch を進行させてから tryReclaim を実行し、type==World の terminal deleter（onRelease）を発生させる。
        //   publish 時に markRetireEpoch() で epoch は進行済みだが、enqueue 時点の epoch は「現在 epoch」のため、
        //   もう一度 publishEpoch() で進めてから tryReclaim しないと isOlder(entry.epoch, minReaderEpoch) が偽になる。
        void driveWorldRetirementReclaimForMeasurement() noexcept
        {
            m_retireRouter->publishEpoch();
            tryReclaimResources();
        }


public:
    //=== 段階2: closure evidence テスト専用 seam（production からは呼ばない） ===//
    [[nodiscard]] bool setEvidenceRootForTest (const std::filesystem::path& root,
                                               std::chrono::milliseconds timeout);
    [[nodiscard]] std::filesystem::path closureEvidenceOutputPathForTest();
    [[nodiscard]] std::filesystem::path evidenceRootSnapshotForTest();
    void resetEvidenceEmitThrottleForTest() noexcept;
    void flushNowForTest (bool force) noexcept { flushClosureEvidenceNonRt (force); }
    void timerCallbackForTest();
    void noteWorldForTest (const RuntimePublishWorld& world) noexcept;
    // 登録（begin）と構築（descriptor）を分けて呼ぶ（T19: 登録が emit より前であること）。
    [[nodiscard]] ClosurePublishRegistration
        notePublishBeginForTest (const RuntimePublishWorld& world) noexcept;
    void notePublishDescriptorForTest (const RuntimePublishWorld& world,
                                       ClosurePublishRegistration reg) noexcept;
    void dumpWorldLifecycleAuditForTest() noexcept;
    // M8: gate の 1 サイクル（enterPublish + noteEnd + leavePublish）を回す。
    void gateCycleForTest() noexcept;
    // 注入した pending の ticket を返す（M5 の期待値照合に使う）。
    [[nodiscard]] std::uint64_t injectPendingForTest (const convo::isr::PayloadClosureDescriptor& descriptor,
                                                      std::uint64_t generation,
                                                      std::uint64_t sequenceId) noexcept;
    [[nodiscard]] bool hasPendingForTest() const noexcept;
    void setEnabledForTest (bool enabled) noexcept;
    void throttleTimerFlushForTest() noexcept;
    void resetTimerFlushThrottleForTest() noexcept;
    [[nodiscard]] convo::isr::PayloadClosureDescriptor
        makeDescriptorForTest (const RuntimePublishWorld& world) const;
    [[nodiscard]] bool runPrecheckForTest (const RuntimePublishWorld& world) noexcept;
    void emitEvidenceNowForTest (bool force) noexcept { emitEvidenceTickNonRt (force); }
    // ★ 段階4: payload tier recorder の snapshot / 初期化（テスト専用）。
    [[nodiscard]] convo::isr::PayloadTierEvidenceSnapshot payloadTierEvidenceSnapshotForTest() const noexcept
    {
        return payloadTierRecorder_.snapshot();
    }
    void resetPayloadTierEvidenceForTest() noexcept { payloadTierRecorder_.resetForTest(); }
    void holdFlushGuardForTest() noexcept;
    void releaseFlushGuardForTest() noexcept;
    [[nodiscard]] std::uint32_t closureEvidenceSlotForTest() const noexcept { return closureEvidenceSlot_; }
    [[nodiscard]] std::uint64_t rootSwitchFailureCountForTest() const noexcept;
    [[nodiscard]] std::uint64_t slotExhaustedCountForTest() const noexcept;
    [[nodiscard]] std::uint64_t reopenFailureCountForTest() const noexcept;
    [[nodiscard]] std::uint64_t gateFailureCountForTest() const noexcept;
    [[nodiscard]] bool isGateClosedForTest() const noexcept { return evidenceRootGate_.isClosedForTest(); }
    [[nodiscard]] int gateActiveCountForTest() const noexcept { return evidenceRootGate_.activeCountForTest(); }
    [[nodiscard]] int gateNoteInFlightForTest() const noexcept { return evidenceRootGate_.noteInFlightCountForTest(); }

    struct ClosureEvidenceCountersForTest
    {
        std::uint64_t rootSwitchFailure = 0;
        std::uint64_t slotExhausted = 0;
        std::uint64_t reopenFailure = 0;
        std::uint64_t gateFailure = 0;
        std::uint64_t lockFailure = 0;
        std::uint64_t buildFailure = 0;
        std::uint64_t emptyDescriptor = 0;
        std::uint64_t emptyTopologyPublish = 0;
        std::uint64_t validationUnsupported = 0;
        std::uint64_t restore = 0;
        std::uint64_t restoreSkipped = 0;
        convo::isr::ClosureEvidenceCounters store {};
    };

    [[nodiscard]] ClosureEvidenceCountersForTest countersForTest() const noexcept;

#if defined(CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS)
    [[nodiscard]] std::uint64_t latestIssuedTicketForTest() const noexcept;
    void failNextGateOpenForTest() noexcept { evidenceRootGate_.failNextOpenForTest(); }
    // ★ 段階3修正3 (Major 2): 次の gate 取得を count 回失敗させる（終了時 manifest の経路）。
    void failNextEvidenceGateEnterForTest (int count = 1) noexcept
    {
        evidenceRootGate_.failEnterForTest (count);
    }
    void pauseEmitInsideIoForTest() noexcept;
    void resumeEmitInsideIoForTest() noexcept;
    [[nodiscard]] bool pauseEmitReachedForTest() const noexcept;
    void pausePublishBetweenBeginAndDescriptorForTest() noexcept;
    void pausePublishAfterTicketRegistrationForTest() noexcept;
    void resumePublishEvidenceForTest() noexcept;
    [[nodiscard]] bool pausePublishReachedForTest() const noexcept;
#endif

};

#pragma warning(pop) // C4324 suppression end
#pragma warning(pop) // EngineRuntime deprecation — transitional

inline bool AudioEngine::enqueueLearningCommand(const LearningCommand& cmd) noexcept
{
    // acquire: processLearningCommands publishAtomic release と HB し、learningCommandRead/Write 最新値を取得。
    const uint32_t currentWrite = consumeAtomic(learningCommandWrite, std::memory_order_acquire);
    const uint32_t currentRead = consumeAtomic(learningCommandRead, std::memory_order_acquire);
    const uint32_t next = (currentWrite + 1u) & learningCommandBufferMask;
    if (next == currentRead)
    {
        jassertfalse;
        return false;
    }

    learningCommandBuffer[currentWrite] = cmd;
    // release: バッファ重の書込みを dequeueLearningCommand acquire fence に公開。
    std::atomic_thread_fence(std::memory_order_release);
    // release: キュー埋まりを dequeueLearningCommand consumeAtomic acquire に公開。
    publishAtomic(learningCommandWrite, next, std::memory_order_release);
    return true;
}

[[nodiscard]] inline bool AudioEngine::dequeueLearningCommand(LearningCommand& cmd) noexcept
{
    // acquire: enqueueLearningCommand publishAtomic release と HB し、learningCommandRead/Write 最新値を取得。
    const uint32_t currentRead = consumeAtomic(learningCommandRead, std::memory_order_acquire);
    const uint32_t currentWrite = consumeAtomic(learningCommandWrite, std::memory_order_acquire);
    if (currentRead == currentWrite)
        return false;

    std::atomic_thread_fence(std::memory_order_acquire);
    // acquire: fence でバッファ重の設定を後続のインストラクション下鉅に収所。
    cmd = learningCommandBuffer[currentRead];
    // release: キュー出しを enqueueLearningCommand consumeAtomic acquire に公開。
    publishAtomic(learningCommandRead, (currentRead + 1u) & learningCommandBufferMask, std::memory_order_release);
    return true;
}

inline bool AudioEngine::enqueueLearnerDispatch(const LearnerDispatchAction& action) noexcept
{
    // acquire: processDeferredLearningActions publishAtomic release と HB し、learnerDispatchRead/Write 最新値を取得。
    const uint32_t currentWrite = consumeAtomic(learnerDispatchWrite, std::memory_order_acquire);
    const uint32_t currentRead = consumeAtomic(learnerDispatchRead, std::memory_order_acquire);
    const uint32_t next = (currentWrite + 1u) & learnerDispatchBufferMask;
    if (next == currentRead)
    {
        // release: overflow フラグを processDeferredLearningActions consume acquire に公開。
        publishAtomic(lastFailedAction, action, std::memory_order_release);
        publishAtomic(learnerDispatchOverflow, true, std::memory_order_release);
        return false;
    }

    learnerDispatchBuffer[currentWrite] = action;
    // release: バッファ重の書込みを dequeueLearnerDispatch acquire fence に公開。
    std::atomic_thread_fence(std::memory_order_release);
    // release: キュー埋まりを dequeueLearnerDispatch consumeAtomic acquire に公開。
    publishAtomic(learnerDispatchWrite, next, std::memory_order_release);
    // release: overflow クリアを processDeferredLearningActions consume acquire に公開。
    publishAtomic(learnerDispatchOverflow, false, std::memory_order_release);
    return true;
}

[[nodiscard]] inline bool AudioEngine::dequeueLearnerDispatch(LearnerDispatchAction& action) noexcept
{
    // acquire: enqueueLearnerDispatch publishAtomic release と HB し、learnerDispatchRead/Write 最新値を取得。
    const uint32_t currentRead = consumeAtomic(learnerDispatchRead, std::memory_order_acquire);
    const uint32_t currentWrite = consumeAtomic(learnerDispatchWrite, std::memory_order_acquire);
    if (currentRead == currentWrite)
        return false;

    std::atomic_thread_fence(std::memory_order_acquire);
    // acquire: fence でバッファ重の設定を後続のインストラクション下鉅に収所。
    action = learnerDispatchBuffer[currentRead];
    // release: キュー出しを enqueueLearnerDispatch consumeAtomic acquire に公開。
    publishAtomic(learnerDispatchRead, (currentRead + 1u) & learnerDispatchBufferMask, std::memory_order_release);
    return true;
}


