#include <JuceHeader.h>
#include <bit>
#include "AudioEngine.h"
#include "BuildErrorPolicy.h"   // ★ D101-24 Step 3: classifyBuildError caller-side policy (scheduler には持ち込まない)
#include "RetryScheduler.h"     // ★ D101-24 Step 3: RetryScheduleRequest / schedule (4-field only)
#include "DiagnosticsConfig.h"
#include "NoiseShaperLearner.h"
#include "RuntimeBuilder.h"
#include "DSPLifetimeManager.h"
#include "RuntimePublicationOrchestrator.h"  // ★ ISR: deferred publish consume/submit (Builder role)
#include "OversamplingPolicy.h"
#include "core/TimeUtils.h"                  // ★ P0-A/案C: getCurrentTimeUs()

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

namespace {
void diagLog(const juce::String& message)
{
    DBG(message);
    juce::Logger::writeToLog(message);
}

struct BuildParameterSnapshot
{
    int ditherDepth = 0;
    int oversamplingFactor = 0;
    AudioEngine::OversamplingType oversamplingType = AudioEngine::OversamplingType::IIR;
    AudioEngine::NoiseShaperType noiseShaperType = AudioEngine::NoiseShaperType::Psychoacoustic;
    convo::ProcessingOrder processingOrder = convo::ProcessingOrder::ConvolverThenEQ;
    bool eqBypassed = false;
    bool convBypassed = false;
    bool softClipEnabled = false;
    double saturationAmount = 0.0;
    double inputHeadroomGain = 1.0;
    double outputMakeupGain = 1.0;
    double convolverInputTrimGain = 1.0;
    bool autoGainStagingEnabled = false;  // ★ v14.0
};

BuildParameterSnapshot captureBuildParameterSnapshot(const AudioEngine& engine) noexcept
{
    BuildParameterSnapshot snapshot {};
    snapshot.ditherDepth = convo::consumeAtomic(engine.ditherBitDepth, std::memory_order_acquire);
    snapshot.oversamplingFactor = convo::consumeAtomic(engine.manualOversamplingFactor, std::memory_order_acquire);
    snapshot.oversamplingType = convo::consumeAtomic(engine.oversamplingType, std::memory_order_acquire);
    snapshot.noiseShaperType = convo::consumeAtomic(engine.noiseShaperType, std::memory_order_acquire);
    snapshot.processingOrder = convo::consumeAtomic(engine.currentProcessingOrder, std::memory_order_acquire);
    snapshot.eqBypassed = convo::consumeAtomic(engine.eqBypassRequested, std::memory_order_acquire);
    snapshot.convBypassed = convo::consumeAtomic(engine.convBypassRequested, std::memory_order_acquire);
    snapshot.softClipEnabled = convo::consumeAtomic(engine.softClipEnabled, std::memory_order_acquire);
    snapshot.saturationAmount = static_cast<double>(convo::consumeAtomic(engine.saturationAmount, std::memory_order_acquire));
    snapshot.inputHeadroomGain = convo::consumeAtomic(engine.inputHeadroomGain, std::memory_order_acquire);
    snapshot.outputMakeupGain = convo::consumeAtomic(engine.outputMakeupGain, std::memory_order_acquire);
    snapshot.convolverInputTrimGain = convo::consumeAtomic(engine.convolverInputTrimGain, std::memory_order_acquire);
    snapshot.autoGainStagingEnabled = convo::consumeAtomic(engine.autoGainStagingEnabled, std::memory_order_acquire);
    return snapshot;
}

bool equalsBuildParameterSnapshot(const BuildParameterSnapshot& lhs,
                                  const BuildParameterSnapshot& rhs) noexcept
{
    return lhs.ditherDepth == rhs.ditherDepth
        && lhs.oversamplingFactor == rhs.oversamplingFactor
        && lhs.oversamplingType == rhs.oversamplingType
        && lhs.noiseShaperType == rhs.noiseShaperType
        && lhs.processingOrder == rhs.processingOrder
        && lhs.eqBypassed == rhs.eqBypassed
        && lhs.convBypassed == rhs.convBypassed
        && lhs.softClipEnabled == rhs.softClipEnabled
        && lhs.saturationAmount == rhs.saturationAmount
        && lhs.inputHeadroomGain == rhs.inputHeadroomGain
        && lhs.outputMakeupGain == rhs.outputMakeupGain
        && lhs.convolverInputTrimGain == rhs.convolverInputTrimGain
        && lhs.autoGainStagingEnabled == rhs.autoGainStagingEnabled;
}

bool shouldRetryWarmupFailure(const AudioEngine::DSPCore& dsp) noexcept
{
    return dsp.convolverRt().isLoadingIR();
}

namespace
{
constexpr std::uint32_t kMaxAdmissionSeq = 0xFFFFFFFEu;

inline std::uint64_t packAdmissionTicket(std::uint32_t epoch, std::uint32_t seq) noexcept
{
    return (static_cast<std::uint64_t>(epoch) << 32) | static_cast<std::uint64_t>(seq);
}
inline std::uint32_t admissionTicketEpoch(std::uint64_t ticket) noexcept
{
    return static_cast<std::uint32_t>(ticket >> 32);
}
inline std::uint32_t admissionTicketSeq(std::uint64_t ticket) noexcept
{
    return static_cast<std::uint32_t>(ticket & 0xFFFFFFFFull);
}

struct DiagBusyGuard
{
    std::atomic<bool>& flag;
    ~DiagBusyGuard() { convo::publishAtomic(flag, false, std::memory_order_release); }
};
} // namespace

convo::RuntimeBuildSnapshot captureRuntimeBuildSnapshot(const convo::BuildInput& buildInput,
                                                        const ConvolverProcessor::BuildSnapshot& convolverSnapshot,
                                                        int generation,
                                                        std::uint64_t structuralHash,
                                                        bool irLoaded,
                                                        bool irFinalized) noexcept
{
    convo::RuntimeBuildSnapshot snapshot {};
    snapshot.generation = generation;
    snapshot.buildInput = buildInput;
    snapshot.convolverFingerprint = convolverSnapshot.fingerprint;
    snapshot.rebuildFingerprint.fingerprintVersion = convo::RuntimeBuildFingerprint{}.fingerprintVersion;
    snapshot.rebuildFingerprint.irIdentityHash = structuralHash;
    snapshot.rebuildFingerprint.convolutionConfigHash = convolverSnapshot.fingerprint;
    snapshot.rebuildFingerprint.sampleRate = buildInput.sampleRate;
    snapshot.rebuildFingerprint.blockSize = buildInput.blockSize;
    // [PR-2] DSP semantic projection snapshot values
    snapshot.irLoaded = irLoaded;
    snapshot.irFinalized = irFinalized;
    snapshot.structuralHash = structuralHash;
    snapshot.oversamplingFactor = buildInput.oversamplingFactor;
    snapshot.sampleRate = buildInput.sampleRate;
    // ★ WORK113 変更 2 (DIAG): 診断値（比較・hash には含めない）。
    snapshot.diagRequestId = buildInput.diagRequestId;
    snapshot.irLength = convolverSnapshot.irLength;
    return snapshot;
}

convo::RuntimeBuildSnapshot finalizeRuntimeBuildSnapshot(convo::RuntimeBuildSnapshot snapshot) noexcept
{
    // finalize: semantic input のみで正規化し、非決定的入力を取り込まない。
    snapshot.buildInput.sampleRate = std::max(0.0, snapshot.buildInput.sampleRate);
    snapshot.buildInput.blockSize = std::max(0, snapshot.buildInput.blockSize);
    snapshot.buildInput.oversamplingFactor = std::max(0, snapshot.buildInput.oversamplingFactor);
    snapshot.rebuildFingerprint.sampleRate = snapshot.buildInput.sampleRate;
    snapshot.rebuildFingerprint.blockSize = snapshot.buildInput.blockSize;

    std::uint64_t paramHash = 1469598103934665603ull;
    const auto mixHash = [&paramHash](std::uint64_t value) noexcept {
        paramHash ^= value;
        paramHash *= 1099511628211ull;
    };

    mixHash(static_cast<std::uint64_t>(snapshot.buildInput.ditherBitDepth));
    mixHash(static_cast<std::uint64_t>(snapshot.buildInput.oversamplingFactor));
    mixHash(static_cast<std::uint64_t>(snapshot.buildInput.oversamplingType));
    mixHash(static_cast<std::uint64_t>(snapshot.buildInput.noiseShaperType));
    mixHash(static_cast<std::uint64_t>(snapshot.buildInput.processingOrder));
    mixHash(static_cast<std::uint64_t>(snapshot.buildInput.eqBypassed));
    mixHash(static_cast<std::uint64_t>(snapshot.buildInput.convBypassed));
    mixHash(static_cast<std::uint64_t>(snapshot.buildInput.softClipEnabled));
    mixHash(static_cast<std::uint64_t>(snapshot.buildInput.blockSize));
    mixHash(std::bit_cast<std::uint64_t>(snapshot.buildInput.saturationAmount));
    mixHash(std::bit_cast<std::uint64_t>(snapshot.buildInput.inputHeadroomGain));
    mixHash(std::bit_cast<std::uint64_t>(snapshot.buildInput.outputMakeupGain));
    mixHash(std::bit_cast<std::uint64_t>(snapshot.buildInput.convolverInputTrimGain));
    mixHash(static_cast<std::uint64_t>(snapshot.convolverFingerprint));
    snapshot.rebuildFingerprint.dspParameterHash = paramHash;

    return snapshot;
}

convo::RuntimeBuildSnapshot sealRuntimeBuildSnapshot(convo::RuntimeBuildSnapshot snapshot) noexcept
{
    snapshot.sealed = true;
    return snapshot;
}
}

void AudioEngine::submitRebuildIntent(convo::RebuildKind kind,
                                      RebuildTelemetryReason reason,
                                      RebuildTelemetryClass rebuildClass,
                                      RebuildTelemetryPolicy collapsePolicy) noexcept
{
    constexpr const char* kPhase5TagReduce = "phase5_reduce_target";
    constexpr const char* kPhase5TagKeep = "phase5_keep_target";

    const int64_t nowTicks = juce::Time::getHighResolutionTicks();
    const std::uint32_t fingerprintVersion = convo::RuntimeBuildFingerprint {}.fingerprintVersion;
    uint64_t structuralHash = 0;
    uint64_t fingerprint = 0;
    bool isMessageThread = false;
    if (auto* mm = juce::MessageManager::getInstanceWithoutCreating(); mm != nullptr)
        isMessageThread = mm->isThisTheMessageThread();

    if (kind == convo::RebuildKind::Structural && isMessageThread)
    {
        if (uiConvolverProcessor.isIRLoaded())
            structuralHash = uiConvolverProcessor.getStructuralHash();
        fingerprint = uiConvolverProcessor.captureBuildSnapshot().fingerprint;
    }

    const double srSnapshot = convo::consumeAtomic(currentSampleRate, std::memory_order_acquire);
    const int bsSnapshot = convo::consumeAtomic(maxSamplesPerBlock, std::memory_order_acquire);
    const bool deferCategory = (kind == convo::RebuildKind::Structural) && !(srSnapshot > 0.0 && bsSnapshot > 0);
    const int queuedGenerationSnapshot = convo::consumeAtomic(rebuildRequestGeneration, std::memory_order_acquire);
    const int committedGenerationSnapshot = convo::consumeAtomic(lastCommittedRebuildGeneration, std::memory_order_acquire);
    const bool rebuildOutstanding = queuedGenerationSnapshot > committedGenerationSnapshot;

    bool sameAsPendingWouldMerge = false;
    bool shouldApplyLatestWinsMerge = false;
    int64_t latestWinsWindowTicks = 0;
    int latestWinsWindowMs = 0;

    if (collapsePolicy == RebuildTelemetryPolicy::Replaceable)
    {
        // UI burst 吸収専用。MustExecute では抑止しない。
        latestWinsWindowMs = (kind == convo::RebuildKind::Structural)
            ? std::max(1, uiConvolverProcessor.getRebuildDebounceMs())
            : 50;
        latestWinsWindowTicks = (juce::Time::getHighResolutionTicksPerSecond() * latestWinsWindowMs) / 1000;
    }

    {
        std::lock_guard<std::mutex> lock(rebuildAdmissionIntentMutex_);
        if (!rebuildOutstanding)
            rebuildAdmissionPendingIntent_.valid = false;

        const auto& pending = rebuildAdmissionPendingIntent_;
        sameAsPendingWouldMerge = rebuildOutstanding
            && pending.valid
            && pending.kind == kind
            && pending.rebuildClass == rebuildClass
            && pending.collapsePolicy == collapsePolicy
            && pending.fingerprintVersion == fingerprintVersion
            && pending.structuralHash == structuralHash
            && pending.fingerprint == fingerprint
            && pending.deferCategory == deferCategory;

        if (sameAsPendingWouldMerge
            && collapsePolicy == RebuildTelemetryPolicy::Replaceable
            && pending.lastIntentTicks > 0
            && latestWinsWindowTicks > 0)
        {
            const int64_t elapsed = nowTicks - pending.lastIntentTicks;
            shouldApplyLatestWinsMerge = (elapsed >= 0 && elapsed <= latestWinsWindowTicks);
        }

        rebuildAdmissionPendingIntent_.valid = true;
        rebuildAdmissionPendingIntent_.kind = kind;
        rebuildAdmissionPendingIntent_.rebuildClass = rebuildClass;
        rebuildAdmissionPendingIntent_.collapsePolicy = collapsePolicy;
        rebuildAdmissionPendingIntent_.fingerprintVersion = fingerprintVersion;
        rebuildAdmissionPendingIntent_.structuralHash = structuralHash;
        rebuildAdmissionPendingIntent_.fingerprint = fingerprint;
        rebuildAdmissionPendingIntent_.deferCategory = deferCategory;
        rebuildAdmissionPendingIntent_.lastIntentTicks = nowTicks;
    }

    const uint64_t intentId = nextRebuildTelemetryIntentId();
    emitRebuildTelemetry(RebuildTelemetryEvent::Requested,
                         intentId,
                         reason,
                         RebuildTelemetryDecision::Accepted,
                         structuralHash,
                         fingerprint,
                         rebuildClass,
                         collapsePolicy);

    if (isShutdownInProgress())
    {
        convo::fetchAddAtomic(publicationRejectCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
        emitRebuildTelemetry(RebuildTelemetryEvent::Suppressed,
                             intentId,
                             RebuildTelemetryReason::ShutdownInProgress,
                             RebuildTelemetryDecision::Suppressed,
                             structuralHash,
                             fingerprint,
                             rebuildClass,
                             collapsePolicy,
                             kPhase5TagKeep);
        return;
    }

    if (shouldRejectRebuildAdmissionForPressure())
    {
        convo::fetchAddAtomic(publicationRejectCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
        emitRebuildTelemetry(RebuildTelemetryEvent::Suppressed,
                             intentId,
                             RebuildTelemetryReason::RetirePressureSevere,
                             RebuildTelemetryDecision::Suppressed,
                             structuralHash,
                             fingerprint,
                             rebuildClass,
                             collapsePolicy,
                             kPhase5TagKeep);
        return;
    }

    if (sameAsPendingWouldMerge && shouldApplyLatestWinsMerge)
    {
        emitRebuildTelemetry(RebuildTelemetryEvent::Merged,
                             intentId,
                             RebuildTelemetryReason::SameAsPendingWouldMerge,
                             RebuildTelemetryDecision::Merged,
                             structuralHash,
                             fingerprint,
                             rebuildClass,
                             collapsePolicy,
                             kPhase5TagReduce,
                             static_cast<double>(latestWinsWindowMs));
        convo::fetchAddAtomic(rebuildCollapseCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
        return;
    }

    if (isShutdownInProgress())
    {
        emitRebuildTelemetry(RebuildTelemetryEvent::Suppressed,
                     intentId,
                     RebuildTelemetryReason::ShutdownInProgress,
                     RebuildTelemetryDecision::Suppressed,
                     0,
                     0,
                     RebuildTelemetryClass::Structural,
                     collapsePolicy,
                     kPhase5TagKeep);
        return;
    }

    if (kind == convo::RebuildKind::None || kind == convo::RebuildKind::Runtime)
    {
        emitRebuildTelemetry(RebuildTelemetryEvent::Suppressed,
                     intentId,
                     RebuildTelemetryReason::KindFiltered,
                     RebuildTelemetryDecision::Suppressed,
                     0,
                     0,
                     rebuildClass,
                     collapsePolicy,
                     kPhase5TagKeep);
        return;
    }

    // Message Thread かつ実行コンテキスト有効時は直接 rebuild 実行へ進む
    // D101-31-B B-10: tryAdmit(1) after isShutdownInProgress() check passed.
    // Intent will be stored (requestRebuild or triggerAsyncUpdate → rebuildAdmissionPendingIntent_).
    // release(1) fires at function exit — obligation survives in durable state.
    // ★ D167-5: tryAdmit 失敗（admission Closing/Closed）は無出力 return せず、
    //   REQUESTED(accepted) との会計を成立させる（D166 §5 — Build 経路のみ telemetry 皆無の
    //   observability defect）。terminal shutdown と競合した request は
    //   Suppressed(AdmissionClosed) として追跡可能になる。event vocabulary 変更なし
    //   （既存 Suppressed event + 新 reason 1 件のみ）。
    if (!shutdownRuntime_.tryAdmit(1))
    {
        convo::fetchAddAtomic(publicationRejectCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
        emitRebuildTelemetry(RebuildTelemetryEvent::Suppressed,
                             intentId,
                             RebuildTelemetryReason::AdmissionClosed,
                             RebuildTelemetryDecision::Suppressed,
                             structuralHash,
                             fingerprint,
                             rebuildClass,
                             collapsePolicy,
                             kPhase5TagKeep);
        return;
    }
    struct RebuildReservationGuard {
        convo::isr::ShutdownRuntime& rt;
        bool active = true;
        ~RebuildReservationGuard() { if (active) rt.release(1); }
    } rebuildGuard{ shutdownRuntime_ };
    if (kind == convo::RebuildKind::Structural)
    {
        if (isMessageThread)
        {
            clearRebuildReason(RebuildReason::StructuralFromNonMT);

            const double sr = srSnapshot;
            const int bs = bsSnapshot;
            if (sr > 0.0 && bs > 0)
            {
                emitRebuildTelemetry(RebuildTelemetryEvent::Dispatched,
                                     intentId,
                                     RebuildTelemetryReason::DelegateRequestRebuildSrBs,
                                     RebuildTelemetryDecision::Dispatched,
                                     structuralHash,
                                     fingerprint,
                                     RebuildTelemetryClass::Structural,
                                     collapsePolicy);
                requestRebuild(sr, bs, collapsePolicy == RebuildTelemetryPolicy::MustExecute);
                return;
            }

            setRebuildReason(RebuildReason::DeferredFinalizeAware);
            emitRebuildTelemetry(RebuildTelemetryEvent::Deferred,
                                 intentId,
                                 RebuildTelemetryReason::MissingSrBs,
                                 RebuildTelemetryDecision::Deferred,
                                 0,
                                 0,
                                 RebuildTelemetryClass::FinalizeAware,
                                 collapsePolicy);
            return;
        }
    }

    // ★ WORK113 変更2 (DIAG): 非MTパス。admission ticket を設置し、無条件に trigger する。
    //   ticket は (epoch, seq)。seq の大小が新旧を表し、古い ticket は新しい ticket を上書きしない。
    const std::uint32_t epoch = static_cast<std::uint32_t>(
        convo::consumeAtomic(diagWindowEpoch_, std::memory_order_acquire));

    std::uint32_t mySeq = 0;
    std::uint32_t curSeq = convo::consumeAtomic(nextAdmissionSeq_, std::memory_order_acquire);
    for (;;)
    {
        if (curSeq > kMaxAdmissionSeq)
        {
            convo::publishAtomic(ticketSeqExhausted_, true, std::memory_order_release);
            break;
        }
        if (convo::compareExchangeAtomic(nextAdmissionSeq_, curSeq, curSeq + 1))
        {
            mySeq = curSeq;
            break;
        }
    }

    if (mySeq != 0)
    {
        const std::uint64_t ticket = packAdmissionTicket(epoch, mySeq);
        std::uint64_t curTicket = convo::consumeAtomic(pendingStructuralAdmission_, std::memory_order_acquire);
        for (;;)
        {
            if (admissionTicketSeq(curTicket) >= mySeq)
                break;
            if (convo::compareExchangeAtomic(pendingStructuralAdmission_, curTicket, ticket))
                break;
        }
    }

    (void) setRebuildReason(RebuildReason::StructuralFromNonMT);

    emitRebuildTelemetry(RebuildTelemetryEvent::Dispatched,
                         intentId,
                         RebuildTelemetryReason::NonMtTriggerAsync,
                         RebuildTelemetryDecision::Dispatched,
                         0,
                         0,
                         RebuildTelemetryClass::Structural,
                         collapsePolicy);

    // ★ wasNewlyPending に依存せず必ず trigger する（新しい要求の取りこぼし防止）。
    triggerAsyncUpdate();
}

void AudioEngine::noteDeferredSequenceStaleDiscard(int generation,
                                                   std::uint64_t structuralHash) noexcept
{
    // ★ P0-A/案C (2026-11-29): SequenceStale で discard された要求を、Message Thread で
    //   現在の UI 状態から作り直すための通知。payload（DSPHandle / DSPCore）は渡さない。
    //   shutdown 開始後は新規要求を作らない（再投入禁止）。
    if (isShutdownInProgress())
        return;

    {
        std::lock_guard<std::mutex> lock(deferredDiscardNoticeMutex_);
        deferredDiscardNotice_.valid = true;
        deferredDiscardNotice_.generation = generation;
        deferredDiscardNotice_.structuralHash = structuralHash;
        deferredDiscardNotice_.discardedAtUs = static_cast<std::int64_t>(convo::getCurrentTimeUs());
    }

    convo::fetchAddAtomic(deferredDiscardNoticeCount_, std::uint64_t{1}, std::memory_order_acq_rel);
    convo::publishAtomic(deferredDiscardNoticePending_, true, std::memory_order_release);

    // 既存の Message Thread dispatch（AudioEngine は juce::AsyncUpdater）。
    triggerAsyncUpdate();
}

void AudioEngine::clearDeferredDiscardNotice() noexcept
{
    convo::publishAtomic(deferredDiscardNoticePending_, false, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lock(deferredDiscardNoticeMutex_);
        deferredDiscardNotice_ = DeferredDiscardNotice {};
    }

    convo::publishAtomic(deferredDiscardReevalHash_, std::uint64_t{0}, std::memory_order_release);
    convo::publishAtomic(deferredDiscardReevalKeyValid_, false, std::memory_order_release);
    convo::publishAtomic(deferredDiscardReevalKeyHasIr_, false, std::memory_order_release);
    convo::publishAtomic(deferredDiscardReevalAttempts_, 0, std::memory_order_release);
}

void AudioEngine::reevaluateDeferredDiscardNoticeNonRt() noexcept
{
    // ★ P0 (2026-11-29): pending を **消費する前に** 前提条件を判定する。
    //   IR ロード中に exchange で消費すると通知が捨てられ、ロード終了が
    //   postCoalescedChangeNotification を伴わない経路（applyComputedIR の検証失敗・
    //   stale generation の commit 破棄）では再評価の機会が失われる。
    //   ここで pending を保持すれば、timerCallback（Message Thread・100 ms）と
    //   ロード完了通知のどちらでも同じ判定に到達する（消費は exchange で冪等）。
    if (! convo::consumeAtomic(deferredDiscardNoticePending_, std::memory_order_acquire))
        return;

    if (isShutdownInProgress())
    {
        clearDeferredDiscardNotice();
        return;
    }

    // IR ロード中は判定しない（hash / loaded が暫定値）。pending は保持する。
    // ロード完了時は postCoalescedChangeNotification → convolverParamsChanged が、
    // 通知を伴わない終了では次回 timerCallback が本関数を呼ぶ。
    if (uiConvolverProcessor.isLoadingIR())
        return;

    if (! convo::exchangeAtomic(deferredDiscardNoticePending_, false, std::memory_order_acq_rel))
        return;

    DeferredDiscardNotice notice;
    {
        std::lock_guard<std::mutex> lock(deferredDiscardNoticeMutex_);
        notice = deferredDiscardNotice_;
        // ★ valid は落とさない: 消費中に新しい notice が来た場合、pending=true が残り、
        //   次回の消費で最新の内容を処理できる（latch の取りこぼし防止）。
    }

    if (! notice.valid)
        return;

    // 新しい build が始まっていれば、この通知は既に用済み（generation 不一致は再評価しない）。
    if (notice.generation != convo::consumeAtomic(rebuildRequestGeneration, std::memory_order_acquire))
        return;

    const auto nowUs = static_cast<std::int64_t>(convo::getCurrentTimeUs());
    if (notice.discardedAtUs <= 0 || nowUs - notice.discardedAtUs > kDeferredDiscardReevalDeadlineUs)
        return;

    // IR ロード中かどうかは pending 消費前に判定済み（この区間で新たにロードが始まる
    // 可能性はあるが、その場合も通知が捨てられるだけで、timerCallback が再評価する）。
    const bool uiHasIr = uiConvolverProcessor.isIRLoaded();
    const bool committedHasIr = convo::consumeAtomic(lastCommittedConvolverHasIr_, std::memory_order_acquire);
    const std::uint64_t uiHash = uiHasIr ? uiConvolverProcessor.getStructuralHash() : 0;

    bool needsRebuild = (uiHasIr != committedHasIr);
    if (! needsRebuild && uiHasIr)
        needsRebuild = (uiHash != convo::consumeAtomic(lastCommittedConvolverStructuralHash_,
                                                       std::memory_order_acquire));

    if (! needsRebuild)
    {
        // 既に committed。重複通知はここで冪等に落ちる（再投入しない）。
        convo::publishAtomic(deferredDiscardReevalHash_, std::uint64_t{0}, std::memory_order_release);
        convo::publishAtomic(deferredDiscardReevalKeyValid_, false, std::memory_order_release);
        convo::publishAtomic(deferredDiscardReevalKeyHasIr_, false, std::memory_order_release);
        convo::publishAtomic(deferredDiscardReevalAttempts_, 0, std::memory_order_release);
        return;
    }

    // 同一状態（hasIr + structuralHash）に対する再評価回数の上限（無限 build 連鎖の防止）。
    // ★ P0 (2026-11-29): hash の 0 は「IR なし」と「キー未初期化」で衝突するため、
    //   valid フラグと hasIr を含めた 3 値で同一性を判定する。
    const std::uint64_t prevHash = convo::consumeAtomic(deferredDiscardReevalHash_, std::memory_order_acquire);
    const bool prevValid = convo::consumeAtomic(deferredDiscardReevalKeyValid_, std::memory_order_acquire);
    const bool prevHasIr = convo::consumeAtomic(deferredDiscardReevalKeyHasIr_, std::memory_order_acquire);
    int attempts = convo::consumeAtomic(deferredDiscardReevalAttempts_, std::memory_order_acquire);
    if (! prevValid || prevHasIr != uiHasIr || prevHash != uiHash)
    {
        attempts = 0;
        convo::publishAtomic(deferredDiscardReevalHash_, uiHash, std::memory_order_release);
        convo::publishAtomic(deferredDiscardReevalKeyHasIr_, uiHasIr, std::memory_order_release);
        convo::publishAtomic(deferredDiscardReevalKeyValid_, true, std::memory_order_release);
    }

    if (attempts >= kDeferredDiscardMaxReevaluations)
    {
        convo::fetchAddAtomic(deferredDiscardReevalLimitCount_, std::uint64_t{1}, std::memory_order_acq_rel);
        diagLog("[DEFERRED-REEVAL] limit reached hash="
                + juce::String::toHexString(static_cast<juce::int64>(uiHash)));
        return;
    }

    convo::publishAtomic(deferredDiscardReevalAttempts_, attempts + 1, std::memory_order_release);
    convo::fetchAddAtomic(deferredDiscardReevalCount_, std::uint64_t{1}, std::memory_order_acq_rel);

    diagLog("[DEFERRED-REEVAL] SequenceStale discard -> new Structural request hash="
            + juce::String::toHexString(static_cast<juce::int64>(uiHash))
            + " attempt=" + juce::String(attempts + 1));

    // 新しい要求は現在の UI 状態から作る（discard 済み payload の再利用・restamp は行わない）。
    submitRebuildIntent(convo::RebuildKind::Structural,
                        RebuildTelemetryReason::DeferredStructuralRebuildRequested,
                        RebuildTelemetryClass::Structural,
                        RebuildTelemetryPolicy::Replaceable);
}

void AudioEngine::handleAsyncUpdate()
{
    if (isShutdownInProgress())
        return;

    // ★ P0-A/案C: SequenceStale discard の再評価（Message Thread・pending が無ければ no-op）。
    reevaluateDeferredDiscardNoticeNonRt();

    // [PR-3] Old pending commit path removed. Orchestrator handles deferred commits.

    // ★ WORK113 変更2 (DIAG): ticket を 1 回だけ消費する（bit ではなく ticket が権威）。
    const std::uint64_t diagTicket = convo::exchangeAtomic(pendingStructuralAdmission_,
                                                           std::uint64_t{0},
                                                           std::memory_order_acq_rel);
    const bool hadStructuralReason = clearRebuildReason(RebuildReason::StructuralFromNonMT);

    // 非MT起点の Structural rebuild 要求を消費して実行する
    if (diagTicket != 0 || hadStructuralReason)
    {
        const std::uint64_t ticketEpoch = diagTicket != 0
            ? admissionTicketEpoch(diagTicket)
            : convo::consumeAtomic(diagWindowEpoch_, std::memory_order_acquire);

        RebuildTelemetryPolicy collapsePolicy = RebuildTelemetryPolicy::NA;
        {
            std::lock_guard<std::mutex> lock(rebuildAdmissionIntentMutex_);
            const auto& pending = rebuildAdmissionPendingIntent_;
            if (pending.valid && pending.kind == convo::RebuildKind::Structural)
                collapsePolicy = pending.collapsePolicy;
        }

        const uint64_t intentId = nextRebuildTelemetryIntentId();
        emitRebuildTelemetry(RebuildTelemetryEvent::Requested,
                     intentId,
                     RebuildTelemetryReason::AsyncBridgeConsume,
                     RebuildTelemetryDecision::Accepted,
                     0,
                     0,
                     RebuildTelemetryClass::Structural,
                     collapsePolicy);

        const double sr = convo::consumeAtomic(currentSampleRate, std::memory_order_acquire);
        const int bs = convo::consumeAtomic(maxSamplesPerBlock, std::memory_order_acquire);
        if (sr > 0.0 && bs > 0)
        {
            emitRebuildTelemetry(RebuildTelemetryEvent::Dispatched,
                                 intentId,
                                 RebuildTelemetryReason::AsyncBridgeDelegateSrBs,
                                 RebuildTelemetryDecision::Dispatched,
                                 0,
                                 0,
                                 RebuildTelemetryClass::Structural,
                                 collapsePolicy);
            (void) requestRebuildImpl(sr, bs,
                                      collapsePolicy == RebuildTelemetryPolicy::MustExecute,
                                      ticketEpoch, 0);
        }
        else
        {
            setRebuildReason(RebuildReason::DeferredFinalizeAware);
            emitRebuildTelemetry(RebuildTelemetryEvent::Deferred,
                                 intentId,
                                 RebuildTelemetryReason::AsyncBridgeMissingSrBs,
                                 RebuildTelemetryDecision::Deferred,
                                 0,
                                 0,
                                 RebuildTelemetryClass::FinalizeAware,
                                 collapsePolicy);
        }
    }

    // ★ WORK113 変更2 (DIAG): 処理中に新しい ticket が来たら再通知する。
    if (convo::consumeAtomic(pendingStructuralAdmission_, std::memory_order_acquire) != 0)
        triggerAsyncUpdate();
}

void AudioEngine::requestRebuild(convo::RebuildKind kind) noexcept
{
    if (isShutdownInProgress())
    {
        convo::fetchAddAtomic(publicationRejectCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
        return;
    }

    if (shouldRejectRebuildAdmissionForPressure())
    {
        convo::fetchAddAtomic(publicationRejectCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
        return;
    }

    submitRebuildIntent(kind,
                        RebuildTelemetryReason::RequestRebuildKindEntry,
                        RebuildTelemetryClass::Structural,
                        RebuildTelemetryPolicy::Replaceable);
}


//--------------------------------------------------------------
// requestRebuild - DSPグラフの再構築 (Message Thread)
//--------------------------------------------------------------
void AudioEngine::requestRebuild(double sampleRate, int samplesPerBlock, bool forceMustExecute)
{
    // ★ WORK113 変更 2 (DIAG): 最初の実行文で MT を実行時判定する（fail-closed）。
    if (auto* mm = juce::MessageManager::getInstanceWithoutCreating();
        mm == nullptr || !mm->isThisTheMessageThread())
        return;

    (void) requestRebuildImpl(sampleRate, samplesPerBlock, forceMustExecute,
                              convo::consumeAtomic(diagWindowEpoch_, std::memory_order_acquire),
                              0);
}

AudioEngine::RebuildDispatchOutcome
AudioEngine::requestRebuildImpl(double sampleRate, int samplesPerBlock, bool forceMustExecute,
                                std::uint64_t admissionEpoch, std::uint64_t diagRequestId) noexcept
{
    // ★ WORK113 変更 2 (DIAG): 二重防御の MT 判定。
    if (auto* mm = juce::MessageManager::getInstanceWithoutCreating();
        mm == nullptr || !mm->isThisTheMessageThread())
        return RebuildDispatchOutcome::SuppressedWrongThread;

    // ★ WORK113 変更 2 (DIAG): stale の事前判定（telemetry・カウンタ・UI アクセスより前）。
    if (diagRequestId == 0)
    {
        if (convo::consumeAtomic(diagWindowActive_, std::memory_order_acquire))
            return RebuildDispatchOutcome::DiagWindow;

        const std::uint64_t currentEpoch = convo::consumeAtomic(diagWindowEpoch_, std::memory_order_acquire);
        if (admissionEpoch != currentEpoch)
        {
            // ウィンドウが閉じている場合だけ、現在の epoch で 1 回だけ再発行する。
            // （開いている場合は上の分岐で破棄済み。ここは 1 回限りで繰り返さない。）
            admissionEpoch = currentEpoch;
        }
    }

    constexpr const char* kPhase5TagKeep = "phase5_keep_target";

    // forceMustExecute=true は、重複抑止より実行優先を選ぶ明示的な回避経路。
    const auto collapsePolicy = forceMustExecute
        ? RebuildTelemetryPolicy::MustExecute
        : RebuildTelemetryPolicy::Replaceable;

    const uint64_t intentId = nextRebuildTelemetryIntentId();
    const double requestStartMs = juce::Time::getMillisecondCounterHiRes();
    emitRebuildTelemetry(RebuildTelemetryEvent::Requested,
                         intentId,
                         RebuildTelemetryReason::RequestRebuildSrBs,
                         RebuildTelemetryDecision::Accepted,
                         0,
                         0,
                         RebuildTelemetryClass::Structural,
                         collapsePolicy);

    if (isShutdownInProgress())
    {
        convo::fetchAddAtomic(publicationRejectCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
        emitRebuildTelemetry(RebuildTelemetryEvent::Suppressed,
                             intentId,
                             RebuildTelemetryReason::ShutdownInProgress,
                             RebuildTelemetryDecision::Suppressed,
                             0,
                             0,
                             RebuildTelemetryClass::Structural,
                             collapsePolicy,
                             kPhase5TagKeep);
        return RebuildDispatchOutcome::ShutdownInProgress;
    }

    if (shouldRejectRebuildAdmissionForPressure())
    {
        convo::fetchAddAtomic(publicationRejectCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
        emitRebuildTelemetry(RebuildTelemetryEvent::Suppressed,
                             intentId,
                             RebuildTelemetryReason::RetirePressureSevere,
                             RebuildTelemetryDecision::Suppressed,
                             0,
                             0,
                             RebuildTelemetryClass::Structural,
                             collapsePolicy,
                             kPhase5TagKeep);
        return RebuildDispatchOutcome::PressureRejected;
    }

    convo::fetchAddAtomic(rtAuxMutable_.debugRebuildDispatchRequestCount, 1, std::memory_order_acq_rel);

    // UIコンポーネントへのアクセスを行うため、必ずMessage Threadで実行すること
    jassert (juce::MessageManager::getInstance()->isThisTheMessageThread());

    // シャットダウン中のリクエストは早期に切る
    if (isShutdownInProgress())
    {
        // Phase5: 維持対象（グローバル安全ガード）
        diagLog("[DIAG][PHASE5-KEEP] requestRebuild(sr,bs): ignored during shutdown");
        emitRebuildTelemetry(RebuildTelemetryEvent::Suppressed,
                     intentId,
                     RebuildTelemetryReason::ShutdownInProgress,
                     RebuildTelemetryDecision::Suppressed,
                     0,
                     0,
                     RebuildTelemetryClass::Structural,
                     collapsePolicy,
                     kPhase5TagKeep);
        return RebuildDispatchOutcome::ShutdownInProgress;
    }

    // Phase5: 縮退対象（deferred window suppress）は削除済み。
    // DeferredStructural が立っていても、ここでは suppress せず通常の queue 判定へ進める。

    const int publishedFftSize = uiConvolverProcessor.getActiveCacheFFTSize();
    const int targetFftSize = uiConvolverProcessor.getTargetUpgradeFFTSize();
    const bool suppressIntermediateMixedPhasePublish =
        uiConvolverProcessor.isProgressiveUpgradeEnabled()
        && uiConvolverProcessor.getPhaseMode() == ConvolverProcessor::PhaseMode::Mixed
        && publishedFftSize > 0
        && publishedFftSize < targetFftSize;

    if (suppressIntermediateMixedPhasePublish)
    {
        // Phase5: 維持対象（中間状態 publish 防止の安全ガード）
        diagLog("[DIAG][PHASE5-KEEP] requestRebuild(sr,bs): SUPPRESSED intermediate progressive mixed-phase publish fft="
                + juce::String(publishedFftSize)
                + " targetFFT=" + juce::String(targetFftSize)
                + " SR=" + juce::String(sampleRate, 2));
        emitRebuildTelemetry(RebuildTelemetryEvent::Suppressed,
                     intentId,
                     RebuildTelemetryReason::MixedPhaseIntermediate,
                     RebuildTelemetryDecision::Suppressed,
                     0,
                     0,
                     RebuildTelemetryClass::Structural,
                 collapsePolicy,
                 kPhase5TagKeep);
        return RebuildDispatchOutcome::DuplicateSuppressed;
    }

    // NOTE: 意図的に learner を停止しない。rebuild 中も learner は稼働を継続し、
    // DSP commit 後に captureSessionSignature() で自然なセッション再設定を行う。
    // rebuild 完了時に DSPReady が enqueue され、processLearningCommands が
    // learningRuntimeState に応じて適切に再開を処理する。
    // ここで stopLearning() を呼ぶと learningRuntimeState が Running のまま
    // ワーカーだけが停止し、DSPReady が WaitingForDSP 以外では再開しないため、
    // 学習が永久に停止する不具合の原因となる。

    // rebuild 開始時のパラメータを凍結し、
    // task 作成・重複判定・runtime command で同一 snapshot を使う。
    const BuildParameterSnapshot paramSnapshot = captureBuildParameterSnapshot(*this);
    int generation = 0;

    RebuildTask task;
    task.currentDSP = nullptr;
    task.buildInput.sampleRate = sampleRate;
    task.buildInput.blockSize = samplesPerBlock;
    task.buildInput.ditherBitDepth = paramSnapshot.ditherDepth;
    task.buildInput.oversamplingFactor = paramSnapshot.oversamplingFactor;
    task.buildInput.oversamplingType = static_cast<int>(paramSnapshot.oversamplingType);
    task.buildInput.noiseShaperType = static_cast<int>(paramSnapshot.noiseShaperType);
    task.buildInput.processingOrder = static_cast<int>(paramSnapshot.processingOrder);
    task.buildInput.eqBypassed = paramSnapshot.eqBypassed;
    task.buildInput.convBypassed = paramSnapshot.convBypassed;
    task.buildInput.softClipEnabled = paramSnapshot.softClipEnabled;
    task.buildInput.saturationAmount = paramSnapshot.saturationAmount;
    task.buildInput.inputHeadroomGain = paramSnapshot.inputHeadroomGain;
    task.buildInput.outputMakeupGain = paramSnapshot.outputMakeupGain;
    task.buildInput.convolverInputTrimGain = paramSnapshot.convolverInputTrimGain;
    task.buildInput.autoGainStagingEnabled = paramSnapshot.autoGainStagingEnabled;
    // ★ WORK113 変更2 (DIAG): captureRuntimeBuildSnapshot より前に設定する。
    //   後から設定すると sealed snapshot に乗らない（公開 world へ伝搬しない）。
    task.buildInput.diagRequestId = diagRequestId;
    // [WORK113-16 Phase 1] EQ World projection — Message Thread で EQ shadow を値 capture
    //   （uiConvolverProcessor.captureBuildSnapshot() と同一の capture コンテキスト）。
    if (const auto* eqState = uiEqEditor.getEQStateSnapshot())
        task.buildInput.eqParams = eqState->toEQParameters();
    task.convolverBuildSnapshot = uiConvolverProcessor.captureBuildSnapshot();
    const uint64_t structuralHash = uiConvolverProcessor.isIRLoaded() ? uiConvolverProcessor.getStructuralHash() : 0;

    DSPCore* currentToRelease = nullptr;
    bool queued = false;
    bool blockedAsDuplicate = false;
    bool blockedByDiagWindow = false;
    const bool allowDuplicateSuppression = !forceMustExecute;
    {
        std::lock_guard<std::mutex> lock(rebuildMutex);

        if (hasPendingTask && diagRequestId == 0)
        {
            if (allowDuplicateSuppression)
            {
                BuildParameterSnapshot pendingSnapshot {};
                pendingSnapshot.ditherDepth = pendingTask.buildInput.ditherBitDepth;
                pendingSnapshot.oversamplingFactor = pendingTask.buildInput.oversamplingFactor;
                pendingSnapshot.oversamplingType = static_cast<OversamplingType>(pendingTask.buildInput.oversamplingType);
                pendingSnapshot.noiseShaperType = static_cast<NoiseShaperType>(pendingTask.buildInput.noiseShaperType);
                pendingSnapshot.processingOrder = static_cast<ProcessingOrder>(pendingTask.buildInput.processingOrder);
                pendingSnapshot.eqBypassed = pendingTask.buildInput.eqBypassed;
                pendingSnapshot.convBypassed = pendingTask.buildInput.convBypassed;
                pendingSnapshot.softClipEnabled = pendingTask.buildInput.softClipEnabled;
                pendingSnapshot.saturationAmount = pendingTask.buildInput.saturationAmount;
                pendingSnapshot.inputHeadroomGain = pendingTask.buildInput.inputHeadroomGain;
                pendingSnapshot.outputMakeupGain = pendingTask.buildInput.outputMakeupGain;
                pendingSnapshot.convolverInputTrimGain = pendingTask.buildInput.convolverInputTrimGain;
                pendingSnapshot.autoGainStagingEnabled = pendingTask.buildInput.autoGainStagingEnabled;

                const bool sameAsPending =
                    std::abs(pendingTask.buildInput.sampleRate - sampleRate) <= 1.0e-6
                    && pendingTask.buildInput.blockSize == samplesPerBlock
                    && equalsBuildParameterSnapshot(pendingSnapshot, paramSnapshot)
                    && pendingTask.convolverBuildSnapshot.fingerprint == task.convolverBuildSnapshot.fingerprint
                    && convo::isRuntimeBuildSnapshotSealedAndCompatible(pendingTask.runtimeBuildSnapshot,
                                                                        task.runtimeBuildSnapshot);

                if (sameAsPending)
                {
                    blockedAsDuplicate = true;
                }
                else
                {
                    currentToRelease = pendingTask.currentDSP;
                }
            }
            else
            {
                currentToRelease = pendingTask.currentDSP;
            }
        }

        // ★ WORK113 変更 2 (DIAG): 受理点での権威判定。ウィンドウが開いているか、epoch が古い場合は納入しない。
        if (!blockedAsDuplicate && diagRequestId == 0)
        {
            if (convo::consumeAtomic(diagWindowActive_, std::memory_order_acquire)
                || admissionEpoch != convo::consumeAtomic(diagWindowEpoch_, std::memory_order_acquire))
            {
                blockedByDiagWindow = true;
            }
        }

        if (!blockedAsDuplicate && !blockedByDiagWindow)
        {
            generation = ++rebuildRequestGeneration;
            task.generation = generation;
            task.runtimeBuildSnapshot = sealRuntimeBuildSnapshot(finalizeRuntimeBuildSnapshot(
                captureRuntimeBuildSnapshot(task.buildInput,
                                            task.convolverBuildSnapshot,
                                            generation,
                                            structuralHash,
                                            uiConvolverProcessor.isIRLoaded(),
                                             uiConvolverProcessor.isIRFinalized())));
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
            {
                diagLog("[D133] queue snapshot gen=" + juce::String(generation)
                    + " irLoaded=" + juce::String(static_cast<int>(task.runtimeBuildSnapshot.irLoaded))
                    + " irFinalized=" + juce::String(static_cast<int>(task.runtimeBuildSnapshot.irFinalized))
                    + " sealed=" + juce::String(static_cast<int>(task.runtimeBuildSnapshot.sealed)));
            }
#endif
            // ★ v14.0: BuildAnalysis を生成（Worker Thread で解析）
            // ★ v14.38: OversamplingPolicy::resolve() を使用して processingRate を解決
            {
                const auto osResult = convo::OversamplingPolicy::resolve(task.buildInput);

                convo::BuildAnalysis analysis;
                analysis.generation = generation;

                if (!paramSnapshot.eqBypassed)
                {
                    const double processingRate = sampleRate * static_cast<double>(osResult.resolvedOsFactor);
                    // A-closure (reader safety): hold the EBR reader slot across the
                    // getEQState() dereference below (fail-closed when unavailable).
                    auto eqReadGuard = getEQProcessor().acquireReadGuardById(rebuildDispatchReadTagId_);   // ★ Phase 4A: ID 入口
                    auto* eqState = eqReadGuard.active() ? getEQProcessor().getEQState() : nullptr;
                    if (eqState)
                    {
                        const auto eqResult = getEQProcessor().computeEstimatedMaxGainComplex(
                            *eqState, processingRate);

                        // ★ v14.42: Builder collapse — max(measured, upperBound)
                        convo::BuildDiagnostics diag;
                        diag.analysisVersion = convo::AnalysisVersionPolicy::kCurrent;
                        diag.eqGainAlgorithm = eqResult.algorithm;
                        diag.boundMethod = convo::BoundMethod::TriangleProduct;
                        diag.eqMeasuredGainDb = eqResult.measured.gainDb;
                        diag.eqMeasuredRawGainDb = eqResult.measuredRawGainDb;
                        diag.eqUpperBoundGainDb = eqResult.upperBound.gainDb;
                        diag.eqMeasuredFreqHz = eqResult.measured.freqHz;
                        diag.eqUpperBoundFreqHz = eqResult.upperBound.freqHz;
                        diag.boundExcessDb = std::max(0.0f, eqResult.upperBound.gainDb - eqResult.measured.gainDb);
                        diagLog("[AUTO_GAIN_ANALYSIS] eqMeasuredGainDb=" + juce::String(diag.eqMeasuredGainDb, 2)
                            + " eqUpperBoundGainDb=" + juce::String(diag.eqUpperBoundGainDb, 2)
                            + " boundExcessDb=" + juce::String(diag.boundExcessDb, 3)
                            + " eqMaxQ=" + juce::String(eqResult.maxActiveQ, 4)
                            + " algorithm=" + juce::String(static_cast<int>(eqResult.algorithm)));
                        // ★ v14.45: totalMaxQ — 全有効バンド中の最大Q値。診断専用。
                        //   maxActiveQ はブーストバンド中の最大Q。totalMaxQ は全バンド（LPF/HPF 含む）の最大Q。
                        diag.totalMaxQ = eqResult.maxActiveQ;  // 現状は maxActiveQ で代用。全バンド maxQ は将来拡張可能

                        // selectedEstimate
                        diag.selectedEstimate = (eqResult.measured.gainDb >= eqResult.upperBound.gainDb)
                            ? convo::SelectedEstimate::Measured
                            : convo::SelectedEstimate::UpperBound;

                        analysis.eqMaxGainDb = std::max(eqResult.measured.gainDb, eqResult.upperBound.gainDb);
                        analysis.eqMaxQ = eqResult.maxActiveQ;

                        // 診断情報を task に保存（RuntimeBuilder に渡す）
                        // ★ v14.38: OversamplingResult も保存
                        task.oversamplingResult = osResult;
                        task.buildDiagnostics = diag;
                    }
                }

                if (!paramSnapshot.convBypassed)
                {
                    analysis.irFreqPeakGainDb = uiConvolverProcessor.getIrFreqPeakGainDb();
                    analysis.additionalAttenuationDb = uiConvolverProcessor.getIrAdditionalAttenuationDb();
                }

                task.buildAnalysis = convo::sealBuildAnalysis(analysis, &task.runtimeBuildSnapshot);
            }
            if (diagRequestId != 0)
            {
                pendingDiagTask = task;
                hasPendingDiagTask = true;
            }
            else
            {
                pendingTask = task;
                hasPendingTask = true;
            }
            convo::publishAtomic(rebuildBacklog_, static_cast<std::uint64_t>(1), std::memory_order_release);
            lastQueuedTaskSignature = task;
            rtAuxMutable_.lastQueuedTaskTicks = juce::Time::getHighResolutionTicks();
            queued = true;
        }
    }

    if (queued)
    {
        convo::fetchAddAtomic(rtAuxMutable_.debugRebuildDispatchQueuedCount, 1, std::memory_order_acq_rel);
        rebuildCV.notify_all();
        diagLog("[DIAG] requestRebuild(sr,bs): task queued generation=" + juce::String(generation)
            + " SR=" + juce::String(sampleRate, 2));
        const double latencyMs = juce::Time::getMillisecondCounterHiRes() - requestStartMs;
        emitRebuildTelemetry(RebuildTelemetryEvent::Dispatched,
                     intentId,
                     RebuildTelemetryReason::TaskQueued,
                     RebuildTelemetryDecision::Dispatched,
                             structuralHash,
                             task.convolverBuildSnapshot.fingerprint,
                     RebuildTelemetryClass::Structural,
                 collapsePolicy,
                     "N/A",
                     latencyMs);
    }
    else if (blockedByDiagWindow)
    {
        // ★ WORK113 変更 2 (DIAG): 診断ウィンドウによる抑止。
        //   専用 reason を増やさないため telemetry は出さず、DIAG ログのみとする。
        diagLog("[DIAG][WORK113] requestRebuild(sr,bs): suppressed by diag window SR="
                + juce::String(sampleRate, 2));
    }
    else
    {
        // Phase5: PendingDuplicate は維持対象（pending queue の過負荷抑止ガード）。
        // 直近縮退（RecentDuplicate / DeferredStructuralWindow）後も、
        // 同一 pending の無限置換を防ぐため merge 扱いを維持する。
        convo::fetchAddAtomic(rtAuxMutable_.debugRebuildDispatchBlockedPendingDuplicateCount, 1, std::memory_order_acq_rel);
        diagLog("[DIAG][PHASE5-KEEP] requestRebuild(sr,bs): BLOCKED duplicate pending task SR="
            + juce::String(sampleRate, 2));
        emitRebuildTelemetry(RebuildTelemetryEvent::Merged,
                             intentId,
                             RebuildTelemetryReason::PendingDuplicate,
                             RebuildTelemetryDecision::Merged,
                             structuralHash,
                             task.convolverBuildSnapshot.fingerprint,
                             RebuildTelemetryClass::Structural,
                             collapsePolicy,
                             kPhase5TagKeep);
                    convo::fetchAddAtomic(rebuildCollapseCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    }

    // Destroy orphaned DSP objects outside the lock.
    if (currentToRelease)
    {
        DSPLifetimeManager lifetimeMgr(*this);
        lifetimeMgr.retire(currentToRelease);
    }

    return queued ? RebuildDispatchOutcome::Accepted
                  : RebuildDispatchOutcome::DuplicateSuppressed;
}



void AudioEngine::stopRebuildThread()
{
    setShutdownPhase(ShutdownPhase::StopWorkers, "stopRebuildThread");

    // exit フラグを立てる（predicate が次に評価された時に break する）
    convo::publishAtomic(rebuildThreadShouldExit, true, std::memory_order_release);

    // 待機中のスレッドを確実に起こす
    rebuildCV.notify_all();

    if (rebuildThread.joinable())
        rebuildThread.join();

    // ★ R8 (P1): publish "stopped" only after join() returned. From here no RebuildThread
    //   code can run, so the C1 synchronous clear (requestDeferredClear) is the only writer
    //   of the plain deferred members. rebuildThreadShouldExit (published before join) is
    //   NOT a sufficient proof and must not be used for that decision.
    convo::publishAtomic(rebuildThreadStopped, true, std::memory_order_release);

    // ★ work88 (P2-4 監査補正 — Step C): shutdown 時に recoveryIntentQueue_ の残留 Recovery を
    //   明示 discard（ShutdownDiscard — silent loss 禁止 INV-5）。Builder join 後であり、
    //   Producer（CoordinatorLoop）は shutdownCoordinatorLoop() で join 済みのため決定的に
    //   残留を回収できる。popRecoveryRequest() が pendingIntentCount_ を fetchSub するため
    //   counter は整合し、waitForDrain の isFullyDrained（P2-4 queue-empty + counter==0）が
    //   正しく成立する（shutdown 時の 2 秒 drain timeout 誤検知を解消）。
    runtimePublicationBridge_.discardRecoveryRequestsOnShutdown();

    // ★ work88 (X1 §6.1 — RecoveryAdmissionClosed): durable Recovery admission も明示 discard。
    //   Builder join 後に durable state（PendingRecoveryAdmission）を破棄し、
    //   recoveryAdmissionPending_ = false とする（INV-X1-1 / isFullyDrained の !recoveryAdmissionPending）。
    //   shutdown 中は publish/commit が実行されないため、durable admission を保持しても意味がない
    //   （§6.1 case B）。discard は ShutdownDiscard として recoveryShutdownDiscardCount_ に記録
    //   （INV-5 — silent loss ではなく意図的な lifecycle discard — dash §8.1）。
    runtimePublicationBridge_.discardPendingRecoveryAdmission();

}



void AudioEngine::rebuildThreadLoop()
{
    affinityManager.applyCurrentThreadPolicy(ThreadType::HeavyBackground);

    // ★ CR-α (ND-07 §1/§6): Site 3 warmup retry state — rebuildThreadLoop 関数スコープ
    //   （RebuildThread 単一所有・mutex/atomic 不要）。generation 紐付け: task.generation が
    //   変わるたびに counter/exhausted を rebind（新規明示 request = retry state 再開）。
    //   RetryScheduler には持たせない（scheduler は time/ordering のみ — D101-24 契約）。
    //   ★ recovery の obligation-level K=5（Site 1/2）とは別ドメイン — kMaxWarmupConsecutiveRetries=3。
    //     ★ 段階10 J1=A: obligation-level K は 4→5。Builder-local の spin guard 4 は不変。
    int warmupRetryBoundGeneration = -1;   // sentinel（task.generation は非負 int）
    std::uint32_t warmupRetryCount = 0;    // warmup failure 回数（1..3 = retry #1..#3 / 4 = exhausted）
    bool warmupRetryExhausted = false;     // exhaustion terminal telemetry の one-shot flag

    // Set denormal handling modes for this thread. This is crucial for performance
    // in MKL VML and AVX/SSE operations, which can be significantly slowed down
    // by subnormal numbers. This setting is thread-local.
    vmlSetMode(VML_FTZDAZ_ON | VML_ERRMODE_IGNORE);
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);

    convo::publishAtomic(rebuildThreadIsRunning, true, std::memory_order_release);
    // ★ R8 (P1): publish this thread's unique ownership token. acquireUniqueThreadId() is
    //   monotonic and never reused, so a foreign thread cannot collide, and unlike
    //   std::thread::get_id() it is safe to read while the owner may be joining.
    convo::publishAtomic(rebuildThreadToken_, convo::acquireUniqueThreadId(),
                         std::memory_order_release);

    while (true)
    {
        try
        {
            // ★ WORK113 変更2 (DIAG): 周回末で busy を解除するスコープガード。
            DiagBusyGuard diagBusyGuard { rebuildWorkerBusy_ };

            RebuildTask task;
            bool doDeferredPublish = false;  // ★ CoordinatorLoop からの deferred publish ハンドオフ
            bool wokeByPendingTask = false;  // ★ D132 (M3-A): wakeup 要因（mutex 保護下で確定）
            // ★ D135-8 Step 6 (P2): recovery-wake provenance. Declared in the outer loop scope so
            //   it survives the lock release (scope closes at the '}' below) and reaches the
            //   processDeferredAdmission call. Assigned once under lock (exchange), read once
            //   after unlock — effective const-ness. PROVENANCE-ONLY: not part of rebuildCV predicate.
            bool wasRecoveryWake = false;
            {
                std::unique_lock<std::mutex> lock(rebuildMutex);
                // ★ ISR Builder/Coordinator 分離: CoordinatorLoop が publishRetryReady を立てた時に
                //   起床する。hasDeferredRequest() は predicate に入れない（Deferred 継続中ビジーループ防止）。
                //   RebuildThread は「rebuild タスク」と「deferred publish ハンドオフ」の2種を待つ。
                rebuildCV.wait(lock, [this] {
                    return hasPendingTask
                        || hasPendingDiagTask          // ★ WORK113 変更2 (DIAG)
                        || publishRetryReady
                        || recoveryPending  // ★ 監査指摘 (work88): Recovery Intent 到着で起床
                        || convo::consumeAtomic(rebuildThreadShouldExit, std::memory_order_acquire);
                });

                // ★ WORK113 変更2 (DIAG): 起床を活動として記録する（終了・shutdown 判定より前）。
                convo::fetchAddAtomic(rebuildWorkerActivitySeq_, std::uint64_t{1}, std::memory_order_acq_rel);
                convo::publishAtomic(rebuildWorkerBusy_, true, std::memory_order_release);

                if (convo::consumeAtomic(rebuildThreadShouldExit, std::memory_order_acquire)) break;
                if (isShutdownInProgress())
                {
                    hasPendingTask = false;
                    pendingTask.currentDSP = nullptr;
                    hasPendingDiagTask = false;
                    pendingDiagTask.currentDSP = nullptr;
                    publishRetryReady = false;
                    break;
                }

                // ★ D132 (M3-A): wake reason を mutex 保護下で確定してから所有権 transfer。
                wokeByPendingTask = hasPendingTask;

                if (hasPendingDiagTask)
                {
                    // ★ WORK113 変更2 (DIAG): 診断スロットを優先して取り出す。
                    task = pendingDiagTask;
                    pendingDiagTask.currentDSP = nullptr;
                    hasPendingDiagTask = false;
                    wokeByPendingTask = true;
                    convo::fetchAddAtomic(rebuildTakeCount_, static_cast<std::uint64_t>(1),
                                          std::memory_order_acq_rel);
                }
                else if (wokeByPendingTask)
                {
                    // Copy task and clear pendingTask pointers to transfer ownership
                    task = pendingTask;
                    pendingTask.currentDSP = nullptr;
                    hasPendingTask = false;
                    // ★ P3-5-R16: ownership transfer 完了直後のみ加算する take counter。
                    //   queue成功・wake・backlog clear・build・commit・publish では加算しない。
                    convo::fetchAddAtomic(rebuildTakeCount_, static_cast<std::uint64_t>(1),
                                          std::memory_order_acq_rel);
                }
                // ★ M3-C: !wokeByPendingTask の場合 pendingTask は未変更 — stale task の
                //   currentDSP ownership を失わない（build も行わない、下記 guard で continue）。

                // ★ deferred publish ハンドオフを消費（ビジーループ防止のため先にクリア）
                // ★ D135-8 Step 6 (P2): consume recovery-wake provenance BEFORE publishRetryReady.
                //   recoveryRetryReady is provenance-only (not in rebuildCV predicate); exchange
                //   read-and-clear returns the value the recovery handler stamped (true) iff THIS
                //   wake was provoked by the crossfade-timeout recovery path.
                wasRecoveryWake = convo::exchangeAtomic(recoveryRetryReady, false, std::memory_order_acq_rel);
                doDeferredPublish = publishRetryReady;
                publishRetryReady = false;
                convo::publishAtomic(rebuildBacklog_, static_cast<std::uint64_t>(0), std::memory_order_release);
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
                // ★ D129-3B/D132: TASK_WAKE（M3 適用版 — wake reason と task transfer を正確に記録）
                diagLog(juce::String::formatted(
                    "[D129_TASK_WAKE] wokeByPendingTask=%d wokeByRetryReady=%d taskTransferred=%d taskGen=%d sealed=%d",
                    wokeByPendingTask ? 1 : 0, doDeferredPublish ? 1 : 0,
                    wokeByPendingTask ? 1 : 0,
                    task.generation, task.runtimeBuildSnapshot.sealed ? 1 : 0));
#endif
            }

            // ★ D135-8 Step 9 (Option C): drain a deferred-clear latch that
            //   requestDeferredClear() may have set while this loop was busy.
            //   Predicate-ineligible persistent latch; consumed on every wake → no lost clear.
            if (runtimeOrchestrator_ != nullptr)
                runtimeOrchestrator_->drainDeferredClearIfRequested();

            // ★ ISR Builder/Coordinator 分離: CoordinatorLoop からの deferred publish ハンドオフ。
            //   Builder（RebuildThread）が consume → submit（同期）を実行する。
            //   - processDeferredAdmission() は hasDeferred_ を false に（View.consume/discard → owner_->finishView()）、submit が再 Deferred なら
            //     enqueueDeferred で hasDeferred_ を true に戻す（→ 次 1ms tick で Coordinator が再通知）。
            //   - submitPublishRequest は同期（receipt は CoordinatorLoop の processIntent が配送する
            //     ため自己待ちにならない）。
            if (doDeferredPublish && runtimeOrchestrator_ != nullptr)
            {
                // ★ Phase-1: Atomic Admission flow (design-D4 D-13 ④ / ADR-C4:113)。
                //   processDeferredAdmission() へ一本化（peek → evaluateDeferred →
                //   consume/discard → finishView → submitPublishRequest）。
                //   submitPublishRequest は必要なら再 enqueue（hasDeferred_=true）。
                runtimeOrchestrator_->processDeferredAdmission(wasRecoveryWake);
            }

            struct DSPGuard
            {
                AudioEngine* owner;
                DSPCore* ptr;
                ~DSPGuard()
                {
                    if (owner != nullptr && ptr != nullptr)
                    {
                        // ★ work70-FIX(rebuild-obsolete): retireDSPHandleForRuntime が
                        //   false を返す場合（未登録DSPCore）、EBR経由ではなく直接破棄する。
                        //   rebuild-obsolete な DSPCore は publish されず RuntimeWorld に
                        //   公開されていないため、EBR epoch 保護は不要。
                        //   destroyDSPCoreNode を直接呼び出すことでメモリリークを防止。
                        //
                        // ★ CAVEAT: retireDSPHandleForRuntime を2回呼ばないよう注意。
                        //   前回の #work70-v5.43 ではフォーマッタにより destroyDSPCoreNode が
                        //   重複して記述され、二重解放 → 0xC0000005 アクセス違反を引き起こした。
                        //   今後このブロックを編集する際は if-else の構造を壊さないこと。
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
                        // DIAG invariant: DSPCore は未登録であることを確認（読み取り専用）。
                        // lookupDSPHandleForRuntime → isNull() を jassert で表明。
                        // 将来のコード変更で registerDSPHandleForRuntime の呼び出し位置が
                        // 変わった場合にこの表明が失敗し、開発者に知らせる。
                        [[maybe_unused]] const auto diagHandle = owner->lookupDSPHandleForRuntime(ptr);
                        jassert(diagHandle.isNull());
#endif
                        if (!owner->retireDSPHandleForRuntime(ptr))
                        {
                            owner->destroyDSPCoreNode(ptr);
                        }
                    }
                }
            } dspGuard { this, nullptr };

            convo::RuntimeBuilder runtimeBuilder(*this);
            // ★ S-2: HealthState 参照を RuntimeBuilder に設定

            // ★ FUTURE-3 (work88): Recovery build 消費 — Builder Work Queue (recoveryIntentQueue_) を pop。
            //   Recovery = quarantined DSP を除外した現在の authoritative configuration の再構築
            //   （RECOVERY-SEMANTIC-001 / INV-4。過去 World の rollback ではない）。
            //   buildSource（RuntimeBuildSnapshot 値コピー）は build 入力の metadata/fingerprint を
            //   輸送する（IR data は内包しない）。IR 実体は runtimeBuilder.build() が
            //   engine.getConvolverProcessor()（現在の UI processor）から transferIRStateFrom で転送する。
            //   Recovery は Builder Work Queue 分離のため Dispatcher 経由で再 enqueue されない（循環構造的排除）。
            //   NOTE: 起床は recoveryPending フラグ（submitRecoveryIntent が set + notify）で配線済み。
            //   消費開始時に recoveryPending をクリアし、処理中に到着した新規 Recovery は
            //   submitRecoveryIntent が再度 set して次サイクルで処理される（lost-wakeup 防止）。
            if (!convo::consumeAtomic(rebuildThreadShouldExit, std::memory_order_acquire))
            {
                {
                    std::lock_guard<std::mutex> lock(rebuildMutex);
                    recoveryPending = false;
                }
                const auto isRecoveryAborted = [&] {
                    return convo::consumeAtomic(rebuildThreadShouldExit, std::memory_order_acquire);
                };

                while (auto recovery = runtimePublicationBridge_.popRecoveryRequest())
                {
                    const auto& qHandle = recovery->handle;
                    // RECOVERY-6: 消費時点で quarantinedHandle の実在性を検証（無効ハンドルは無視）。
                    //   resolve() は Quarantined/Reclaimed を {nullptr,false,false} で拒否するため、
                    //   build 入力は payload 内 buildSource の値コピーから引当（epoch 逆引き不要）。
                    if (qHandle.isNull() || !recovery->buildSource.sealed)
                        continue;

                    // 案 i (五次レビュー): convolverBuildSnapshot は build 時に現在の
                    //   uiConvolverProcessor から取得（BuildSnapshot は juce::File/String を含み
                    //   POD でないため RecoveryIntent に内包しない）。
                    auto convolverSnapshot = uiConvolverProcessor.captureBuildSnapshot();

                    convo::BuildResult recoveryResult = runtimeBuilder.build(
                        recovery->buildSource.buildInput, convolverSnapshot);
                    if (recoveryResult.runtime == nullptr)
                    {
                        diagLog("[DIAG] rebuildThreadLoop: recovery build failed error="
                            + juce::String(convo::toString(recoveryResult.error)));
                        // ★ G-4.4-P1 (D136-A): transport recovery build 失敗 — intent は pop 済み
                        //   （transport 表現は消費された）。markTransientFailure なしだと obligation は
                        //   Live+delivery=Transport のまま redrive 候補（delivery==None のみ）から
                        //   恒久除外され、recovery が決定論的に stranded する（durable 側
                        //   RebuildDispatch:1075-1084 と非対称だった）。retry 可能状態へ戻す:
                        //   delivery=None + obligation-level retry counter（枯渇→ResolvedFailed）。
                        runtimePublicationBridge_.postRecoveryFailureSignal(recovery->obligationId);
                        continue;
                    }
                    dspGuard.ptr = recoveryResult.runtime;
                    auto* recoveryDSP = recoveryResult.runtime;

                    if (recoveryDSP->convolverRt().getIRLength() > 0)
                        recoveryDSP->convolverRt().rebuildAllIRsSynchronous(isRecoveryAborted);

                    const auto recoveryWarmup = runtimeBuilder.validateWarmup(*recoveryDSP);
                    if (recoveryWarmup != convo::BuildError::None)
                    {
                        diagLog("[DIAG] rebuildThreadLoop: recovery warmup failed error="
                            + juce::String(convo::toString(recoveryWarmup)));
                        // ★ 監査指摘 (work88): 未コミットの recovery DSP を破棄してから continue。
                        //   このままでは dspGuard.ptr が次の recovery 反復（または主タスク）の
                        //   dspGuard.ptr = ... で上書きされ、未コミット DSP が二度と解放されず
                        //   リークする。未登録（publish されていない）DSPCore は EBR 保護不要のため
                        //   直接破棄する（DSPGuard デストラクタと同契約）。
                        if (dspGuard.ptr != nullptr)
                        {
                            AudioEngine::destroyDSPCoreNode(dspGuard.ptr);
                            dspGuard.ptr = nullptr;
                        }
                        // ★ G-4.4-P1 (D136-A): warmup 失敗も transient failure — build 失敗と同様に
                        //   obligation を retry 可能状態（delivery=None + retry counter）へ戻す。
                        //   未コミット DSP は上記で破棄済み（continue 前に呼ぶ — guard 解除後）。
                        runtimePublicationBridge_.postRecoveryFailureSignal(recovery->obligationId);
                        continue;
                    }

                    recoveryDSP->convolverRt().refreshLatency();
                    recoveryDSP->ramps().fadeInSamplesLeft = DSPCore::FADE_IN_SAMPLES;

                    // publish（通常経路と同一 — Immutable Publish で新 World 公開）。
                    //   quarantined DSP は active/fading slot から除去済みのため、新 World には
                    //   含まれない（spec 除外は暗黙的に成立 — RECOVERY-2 と整合）。
                    DSPCore* dspToCommit = dspGuard.ptr;
                    dspGuard.ptr = nullptr;
                    // generation は現在の rebuildRequestGeneration を使用（isRebuildObsolete 誤判定回避）。
                    const int recoveryGeneration =
                        convo::consumeAtomic(rebuildRequestGeneration, std::memory_order_acquire);
                    auto recoverySnapshot = recovery->buildSource;
                    recoverySnapshot.generation = recoveryGeneration;
                    recoverySnapshot.sealed = true;
                    enqueuePublicationIntentForRuntimeCommit(dspToCommit, recoveryGeneration, recoverySnapshot, {}, {}, {}, recovery->obligationId);
                }

                // ★ work88 (X1 §6.1 — lease 方式): durable Recovery admission の残余を消費。
                //   recoveryIntentQueue_（transport）には無いが durable state（PendingRecoveryAdmission）
                //   に存在する Recovery を処理する（INV-X1-2: queue full ≠ Recovery lost）。
                //   takePendingRecoveryAdmission() は DurablePending → Building の lease（クリアしない）。
                //   build 成功 → settle(false) でクリア / transient failure → settle(true) で
                //   Building → DurablePending へ戻す（retry を構造的に保証 — 二十六次レビュー必須修正1）。
                //   lost-wakeup: durable 消費中に新規 Recovery が来ても submitRecoveryIntent が
                //   recoveryPending を再 set + notify するため次サイクルで再処理される（既存機構）。
                // ★ work88（監査軽微指摘4）: 永続 build/warmup failure による rebuild スレッドの
                //   スピン防止 — 連続 transient failure が上限を超えたら break して次サイクルへ
                //   委譲。durable admission は settle(true) 済みで DurablePending に残るため失われない
                //   （次回 rebuild wake / 新規 Recovery で再処理）。Discard（settle(false)）と成功は
                //   カウントしない。
                // ★ 段階10 J1=A の境界を明示する。これは Builder-local の spin guard であり、
                //   obligation-level kMaxObligationConsecutiveFailures (=5) とは別ドメイン・別カウンタ。
                //   J1=A に便乗して 5 へ変更してはならない（Owner 指示 §1 の明示禁止）。
                constexpr int kMaxRecoveryConsecutiveFailures = 4;
                int recoveryConsecutiveFailures = 0;
                while (auto recovery = runtimePublicationBridge_.takePendingRecoveryAdmission())
                {
                    const auto& qHandle = recovery->handle;
                    // RECOVERY-6: 消費時点で quarantinedHandle の実在性を検証（無効 → Discarded）
                    if (qHandle.isNull() || !recovery->buildSource.sealed)
                    {
                        runtimePublicationBridge_.settlePendingRecoveryAdmission(false);
                        continue;
                    }
                    auto convolverSnapshot = uiConvolverProcessor.captureBuildSnapshot();
                    convo::BuildResult recoveryResult = runtimeBuilder.build(
                        recovery->buildSource.buildInput, convolverSnapshot);
                    if (recoveryResult.runtime == nullptr)
                    {
                        diagLog("[DIAG] rebuildThreadLoop: durable recovery build failed error="
                            + juce::String(convo::toString(recoveryResult.error)));
                        // transient failure → DurablePending へ戻す（次サイクルで再 take — retry）
                        runtimePublicationBridge_.settlePendingRecoveryAdmission(true);
                        // ★ D105-R18: also drive the obligation-level retry counter (separate
                        //   concern from the Builder-local spin-prevention counter). Dual-LP
                        //   per R17-7 Row 5: durable-slot sub-state and obligation counter are
                        //   independent linearizations on different fields.
                        runtimePublicationBridge_.postRecoveryFailureSignal(recovery->obligationId);
                        // ★ 監査軽微指摘4: 連続失敗が上限を超えたらスピン回避のため次サイクルへ委譲
                        if (++recoveryConsecutiveFailures >= kMaxRecoveryConsecutiveFailures)
                            break;
                        continue;
                    }
                    dspGuard.ptr = recoveryResult.runtime;
                    auto* recoveryDSP = recoveryResult.runtime;
                    if (recoveryDSP->convolverRt().getIRLength() > 0)
                        recoveryDSP->convolverRt().rebuildAllIRsSynchronous(isRecoveryAborted);
                    const auto recoveryWarmup = runtimeBuilder.validateWarmup(*recoveryDSP);
                    if (recoveryWarmup != convo::BuildError::None)
                    {
                        diagLog("[DIAG] rebuildThreadLoop: durable recovery warmup failed error="
                            + juce::String(convo::toString(recoveryWarmup)));
                        // ★ 監査指摘 (work88): 未コミット DSP を破棄してから retry。
                        if (dspGuard.ptr != nullptr)
                        {
                            AudioEngine::destroyDSPCoreNode(dspGuard.ptr);
                            dspGuard.ptr = nullptr;
                        }
                        // transient failure → DurablePending へ戻す（retry）
                        runtimePublicationBridge_.settlePendingRecoveryAdmission(true);
                        // ★ D105-R18: also drive the obligation-level retry counter.
                        runtimePublicationBridge_.postRecoveryFailureSignal(recovery->obligationId);
                        // ★ 監査軽微指摘4: 連続失敗が上限を超えたらスピン回避のため次サイクルへ委譲
                        if (++recoveryConsecutiveFailures >= kMaxRecoveryConsecutiveFailures)
                            break;
                        continue;
                    }
                    recoveryDSP->convolverRt().refreshLatency();
                    recoveryDSP->ramps().fadeInSamplesLeft = DSPCore::FADE_IN_SAMPLES;
                    DSPCore* dspToCommit = dspGuard.ptr;
                    dspGuard.ptr = nullptr;
                    // generation は現在の rebuildRequestGeneration（isRebuildObsolete 誤判定回避）
                    const int recoveryGeneration =
                        convo::consumeAtomic(rebuildRequestGeneration, std::memory_order_acquire);
                    auto recoverySnapshot = recovery->buildSource;
                    recoverySnapshot.generation = recoveryGeneration;
                    recoverySnapshot.sealed = true;
                    enqueuePublicationIntentForRuntimeCommit(dspToCommit, recoveryGeneration, recoverySnapshot, {}, {}, {}, recovery->obligationId);
                    // build success → durable admission をクリア（NoAdmission + recoveryAdmissionPending_ = false）
                    runtimePublicationBridge_.settlePendingRecoveryAdmission(false);
                    recoveryConsecutiveFailures = 0;   // ★ 監査軽微指摘4: 成功で連続失敗カウンタをリセット
                }
            }

            // ★ D132 (M3): stale task re-build prevention。
            //   publishRetryReady のみで起床した場合（pendingTask 未 transfer）、task は
            //   前回の stale copy であり、isRebuildObsolete は等号を obsolete と見なさないため
            //   同一世代の再 build が無限に発生する（D123 storm 実測: gen 9 = 73 回）。
            //   deferred publish ハンドオフと recovery は上記で処理済みのため、ここで
            //   build を skip して次の wakeup を待つ（INV-REBUILD-WAKE-1）。
            if (!wokeByPendingTask)
                continue;

            // Helper to check obsolescence
            const auto isObsolete = [&] {
                return isRebuildObsolete(task.generation) || convo::consumeAtomic(rebuildThreadShouldExit, std::memory_order_acquire);
            };

            if (isObsolete()) {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
                const uint64_t pubGen = convo::consumeAtomic(lastCommittedRuntimeGeneration_, std::memory_order_relaxed);
                diagLog("[DIAG] rebuildThreadLoop: obsolete before prepare gen="
                    + juce::String(task.generation)
                    + " currentGen=" + juce::String(static_cast<juce::int64>(pubGen)));
#endif
                continue;
            }

            if (!task.runtimeBuildSnapshot.sealed)
                continue;

            // ★ CR-α (ND-07 §6): retry budget は generation ごとに独立 — task.generation が
            //   変わるたびに counter/exhausted を rebind（新規明示 request = retry state 再開）。
            //   exhaustion は永続 mask ではない（次の明示的 rebuild request で再開）。
            if (task.generation != warmupRetryBoundGeneration)
            {
                warmupRetryBoundGeneration = task.generation;
                warmupRetryCount = 0;
                warmupRetryExhausted = false;
            }

            // 1. Prepare (メモリ確保)
            const double buildStartMs = juce::Time::getMillisecondCounterHiRes();
            convo::BuildResult buildResult = runtimeBuilder.build(task.runtimeBuildSnapshot.buildInput,
                                                                  task.convolverBuildSnapshot);
            const double buildElapsedMs = juce::Time::getMillisecondCounterHiRes() - buildStartMs;

            if (buildResult.runtime == nullptr)
            {
                // ★ dash2 §1.8 (Phase D — 1.8.8.2 return-code 配線): build() の戻り値 error を
                //   FailureClassification / RetryDisposition に分類（H.11.2）。
                //   catch-based アプローチは不採用（1.8.8.1 — work32 Step 3 破棄）。
                //   ［現行: 分類をログに記録。retry 方針の実適用（backoff 等）は D-5
                //     RetryBackoffPolicy tuning と併せて将来拡張 — 1.8.9 実装手順］
                const auto outcome = convo::classifyBuildError(buildResult.error);
                diagLog("[DIAG] rebuildThreadLoop: RuntimeBuilder build failed generation="
                        + juce::String(task.generation)
                        + " error=" + juce::String(convo::toString(buildResult.error))
                        + " classification="
                        + juce::String(static_cast<int>(outcome.classification))
                        + " retry=" + juce::String(static_cast<int>(outcome.retry))
                        + " source=task-snapshot");
                continue;
            }

            // ★ P3-5-R19: B2 build-result counter（usable runtime 到達のみ加算）。
            //   validation／commit／publish では加算しない（R18 §6・§11）。
            convo::fetchAddAtomic(rebuildBuildResultCount_, static_cast<std::uint64_t>(1),
                                  std::memory_order_acq_rel);

            dspGuard.ptr = buildResult.runtime;
            auto* newDSP = buildResult.runtime;

            if (isObsolete()) {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
                const double wastedMs = juce::Time::getMillisecondCounterHiRes() - buildStartMs;
                const uint64_t pubGen = convo::consumeAtomic(lastCommittedRuntimeGeneration_, std::memory_order_relaxed);
                diagLog("[DIAG] rebuild obsolete phase=prepare gen="
                    + juce::String(task.generation)
                    + " currentGen=" + juce::String(static_cast<juce::int64>(pubGen))
                    + " wasted=" + juce::String(wastedMs, 1) + "ms");
#endif
                continue;
            }

            // 2. Rebuild IR if needed (Heavy operation)
            double rebuildIrElapsedMs = 0.0;
            if (newDSP->convolverRt().getIRLength() > 0)
            {
                if (isObsolete()) {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
                    const double wastedMs = juce::Time::getMillisecondCounterHiRes() - buildStartMs;
                    const uint64_t pubGen = convo::consumeAtomic(lastCommittedRuntimeGeneration_, std::memory_order_relaxed);
                    diagLog("[DIAG] rebuild obsolete phase=rebuildIR gen="
                        + juce::String(task.generation)
                        + " currentGen=" + juce::String(static_cast<juce::int64>(pubGen))
                        + " wasted=" + juce::String(wastedMs, 1) + "ms");
#endif
                    continue;
                }
                const double rebuildIrStartMs = juce::Time::getMillisecondCounterHiRes();
                newDSP->convolverRt().rebuildAllIRsSynchronous(isObsolete);
                rebuildIrElapsedMs = juce::Time::getMillisecondCounterHiRes() - rebuildIrStartMs;
            }
            diagLog("[DIAG] rebuildThreadLoop: generation=" + juce::String(task.generation)
                + " build=" + juce::String(buildElapsedMs, 1) + "ms"
                + " rebuildIR=" + juce::String(rebuildIrElapsedMs, 1) + "ms");

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
            // ★ フェーズ別メモリ: build後
            const auto memAfterBuild = getProcessMemoryInfo();
#endif

            const auto warmupError = runtimeBuilder.validateWarmup(*newDSP);
            if (warmupError != convo::BuildError::None)
            {
                const bool retryable = shouldRetryWarmupFailure(*newDSP);
                diagLog("[DIAG] rebuildThreadLoop: RuntimeBuilder warmup failed generation="
                    + juce::String(task.generation)
                    + " error=" + juce::String(convo::toString(warmupError))
                    + " retryable=" + juce::String(static_cast<int>(retryable))
                    + " irLoaded=" + juce::String(static_cast<int>(newDSP->convolverRt().isIRLoaded()))
                    + " irFinalized=" + juce::String(static_cast<int>(newDSP->convolverRt().isIRFinalized()))
                    + " irLoading=" + juce::String(static_cast<int>(newDSP->convolverRt().isLoadingIR())));

                // ★ CR-α (ND-07 §2/§5 — Site 3 bounded warmup retry):
                //   counter 意味論 = warmup failure 回数（schedule 前に ++）。
                //   counter 1..3 → retry #1..#3 / 4 回目の failure → Exhausted（schedule しない +
                //   terminal diagLog 1 回 — 同 generation で以後 telemetry なし・5 回目以後 nothing）。
                //   decision は純関数（BuildErrorPolicy.h）: contextRetryable AND !obsolete AND
                //   attempt <= max AND disposition != NoRetry — RetryImmediate も無条件 retry ではない。
                //   ★ schedule() は void: reject（capacity 満杯 / shutdown）時は attempt 消費の
                //     retry drop として扱う（巻き戻ししない — ND-07 §7 契約）。
                //   ★ Recovery 系（Site 1/2）の obligation-level K=5 / Builder-local spin guard 4
                //     とは別ドメイン（max=3）。段階10 J1=A で obligation-level のみ 5 へ変わった。
                ++warmupRetryCount;
                const auto outcome = convo::classifyBuildError(warmupError);
                const auto decision = convo::warmupRetryDecision(
                    warmupRetryCount, convo::kMaxWarmupConsecutiveRetries,
                    retryable, isObsolete(), outcome.retry,
                    convo::kDefaultWarmupRetryBackoff);

                if (decision.action == convo::WarmupRetryAction::Value::Schedule)
                {
                    const RetryScheduleRequest req{
                        convo::RebuildKind::Structural,
                        RebuildTelemetryReason::RebuildThreadWarmupRetry,
                        RebuildTelemetryClass::Structural,
                        RebuildTelemetryPolicy::Replaceable
                    };
                    diagLog("[DIAG] rebuildThreadLoop: warmup retry scheduled generation="
                        + juce::String(task.generation)
                        + " attempt=" + juce::String(static_cast<int>(warmupRetryCount))
                        + " limit=" + juce::String(static_cast<int>(convo::kMaxWarmupConsecutiveRetries))
                        + " delayMs=" + juce::String(static_cast<int>(decision.delayMs))
                        + " error=" + juce::String(convo::toString(warmupError)));
                    if (retryScheduler_ != nullptr)
                        retryScheduler_->schedule(req, std::chrono::milliseconds(decision.delayMs));
                    else
                    {
                        // ★ fallback: scheduler 未生成の異常系（テスト/単体ビルド）では従来経路を維持
                        submitRebuildIntent(convo::RebuildKind::Structural,
                                            RebuildTelemetryReason::RebuildThreadWarmupRetry,
                                            RebuildTelemetryClass::Structural,
                                            RebuildTelemetryPolicy::Replaceable);
                    }
                }
                else if (decision.action == convo::WarmupRetryAction::Value::Exhausted
                         && !warmupRetryExhausted)
                {
                    // ★ terminal telemetry 1 回（同 generation で以後再発火しない — exhausted flag）。
                    warmupRetryExhausted = true;
                    diagLog("[DIAG] rebuildThreadLoop: warmup retry exhausted generation="
                        + juce::String(task.generation)
                        + " attempts=" + juce::String(static_cast<int>(warmupRetryCount - 1))
                        + " limit=" + juce::String(static_cast<int>(convo::kMaxWarmupConsecutiveRetries))
                        + " error=" + juce::String(convo::toString(warmupError))
                        + " (no further retry until generation changes)");
                }
                // NoRetry / exhausted 重複後は telemetry なし（nothing）。

                continue;
            }

            if (isObsolete()) {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
                const double wastedMs = juce::Time::getMillisecondCounterHiRes() - buildStartMs;
                const uint64_t pubGen = convo::consumeAtomic(lastCommittedRuntimeGeneration_, std::memory_order_relaxed);
                diagLog("[DIAG] rebuild obsolete phase=warmup gen="
                    + juce::String(task.generation)
                    + " currentGen=" + juce::String(static_cast<juce::int64>(pubGen))
                    + " wasted=" + juce::String(wastedMs, 1) + "ms");
#endif
                continue;
            }

            // 4. Refresh Latency (Prevent pitch slide during fade-in)
            newDSP->convolverRt().refreshLatency();

            // 5. Fade In
            newDSP->ramps().fadeInSamplesLeft = DSPCore::FADE_IN_SAMPLES;

            // Log convolver pipeline status before commit
            {
                const auto& buildInput = task.runtimeBuildSnapshot.buildInput;
                juce::Logger::writeToLog("[CONV_STATUS] rebuildThreadLoop: generation="
                    + juce::String(task.generation)
                    + " irLoaded=" + juce::String(static_cast<int>(newDSP->convolverRt().isIRLoaded()))
                    + " irLen=" + juce::String(newDSP->convolverRt().getIRLength())
                    + " convBypass=" + juce::String(static_cast<int>(buildInput.convBypassed))
                    + " sr=" + juce::String(buildInput.sampleRate, 1)
                    + " osFactor=" + juce::String(buildInput.oversamplingFactor)
                    + " processingRate=" + juce::String(newDSP->sampleRate * static_cast<double>(newDSP->oversamplingFactor), 1));
            }

            // ★ Phase2: DSP構築完了後の RuntimeBuildSnapshot 投影値更新
            // PR-2 設計: snapshot 投影値は DSPCore の実値を持つべき。
            // buildInput.oversamplingFactor (=0 for Auto) を DSP 解決値で上書きする。
            // これにより dspProjection.oversamplingFactor が正しい値を持つ。
            //
            // NOTE: 現在は oversamplingFactor のみ修正。他の PR-2 投影フィールド
            // (irLoaded/irFinalized/structuralHash/sampleRate/baseLatencySamples) は
            // 以下の理由により意図的に deferred:
            // - irLoaded/irFinalized/structuralHash: UI ConvolverProcessor 由来だが
            //   CrossfadeAuthority の実用上問題ない
            // - sampleRate: buildInput 値が実質的に DSP 値と一致
            // - baseLatencySamples: 生産コードで未消費
            task.runtimeBuildSnapshot.oversamplingFactor = static_cast<int>(newDSP->oversamplingFactor);

            // 6. Commit on Message Thread
            // Release ownership from guard, pass to commitNewDSP
            DSPCore* dspToCommit = dspGuard.ptr;
            dspGuard.ptr = nullptr;
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
            {
                const double e2eElapsedMs = juce::Time::getMillisecondCounterHiRes() - buildStartMs;
                // ★ フェーズ別メモリ: rebuildIR後とcommit前
                const auto memAfterIR = getProcessMemoryInfo();
                diagLog("[BUILD_PHASE] generation=" + juce::String(task.generation)
                    + " build=" + juce::String(buildElapsedMs, 1) + "ms"
                    + " rebuildIR=" + juce::String(rebuildIrElapsedMs, 1) + "ms"
                    + " e2e=" + juce::String(e2eElapsedMs, 1) + "ms"
                    + " memBuild=Private=" + juce::String(static_cast<juce::int64>(memAfterBuild.privateUsageMB)) + "MB"
                    + ",WS=" + juce::String(static_cast<juce::int64>(memAfterBuild.workingSetMB)) + "MB"
                    + ",PF=" + juce::String(static_cast<juce::int64>(memAfterBuild.pageFaultCount))
                    + " memIR=Private=" + juce::String(static_cast<juce::int64>(memAfterIR.privateUsageMB)) + "MB"
                    + ",WS=" + juce::String(static_cast<juce::int64>(memAfterIR.workingSetMB)) + "MB"
                    + ",PF=" + juce::String(static_cast<juce::int64>(memAfterIR.pageFaultCount)));
            }
#endif
            // ★ P3-5-R22: main-site commit-enqueue 到達のみ加算する counter。
            //   recovery enqueue（:1085／:1165）は含めない。queue／take／build／
            //   commit／publish では加算しない。
            convo::fetchAddAtomic(rebuildCommitEnqueueCount_, static_cast<std::uint64_t>(1),
                                  std::memory_order_acq_rel);
            enqueuePublicationIntentForRuntimeCommit(dspToCommit, task.generation, task.runtimeBuildSnapshot, task.buildAnalysis, task.oversamplingResult, task.buildDiagnostics);
        }
        catch (const std::exception& e)
        {
            DBG("AudioEngine::rebuildThreadLoop exception: " << e.what());
            juce::ignoreUnused(e);
        }
        catch (...)
        {
            DBG("AudioEngine::rebuildThreadLoop unknown exception");
        }
    }

    convo::publishAtomic(rebuildThreadIsRunning, false, std::memory_order_release);
    // ★ R8 (P1): the worker is leaving; drop ownership so no thread can claim it.
    convo::publishAtomic(rebuildThreadToken_, static_cast<std::uint64_t>(0),
                         std::memory_order_release);
}

// ★ WORK113 変更 2 (DIAG): 静止確認のスナップショット。
void AudioEngine::diagSnapshotConditions(DiagConditionsSnapshot& out) noexcept
{
    std::lock_guard<std::mutex> lock(rebuildMutex);

    out.hasPendingTask = hasPendingTask;
    out.workerBusy = convo::consumeAtomic(rebuildWorkerBusy_, std::memory_order_acquire);
    out.publishRetryReady = publishRetryReady;
    out.recoveryPending = recoveryPending;
    out.pendingDiagTask = hasPendingDiagTask;
    out.phaseTick = convo::consumeAtomic(coordinatorPhaseTick_, std::memory_order_acquire);
    out.workerActivitySeq = convo::consumeAtomic(rebuildWorkerActivitySeq_, std::memory_order_acquire);

    out.swapPending = runtimePublicationBridge_.isSwapPending();
    out.publicationResidency = runtimePublicationBridge_.getPublicationIntentResidencyCount();
    out.deferredAdmission = runtimeOrchestrator_ != nullptr
                            && runtimeOrchestrator_->hasDeferredRequest();
    out.liveRecoveryObligations = runtimePublicationBridge_.liveLogicalRecoveryObligationCount();
    out.recoveryAdmissionPending =
        runtimePublicationBridge_.collectDrainBreakdown().recoveryAdmissionPending;
}

// ★ WORK113 変更 2 (DIAG): 10 条件の判定。
bool AudioEngine::diagConditionsMet(const DiagConditionsSnapshot& s) noexcept
{
    return !s.hasPendingTask
        && !s.workerBusy
        && !s.swapPending
        && s.publicationResidency == 0
        && !s.deferredAdmission
        && !s.recoveryPending
        && s.liveRecoveryObligations == 0
        && !s.recoveryAdmissionPending
        && !s.publishRetryReady
        && !s.pendingDiagTask;
}

// ★ WORK113 変更 2 (DIAG): ウィンドを開き、静止と 2 フェーズ完了を待つ。
AudioEngine::RebuildDispatchOutcome AudioEngine::beginDiagWindow() noexcept
{
    if (auto* mm = juce::MessageManager::getInstanceWithoutCreating();
        mm == nullptr || !mm->isThisTheMessageThread())
        return RebuildDispatchOutcome::SuppressedWrongThread;

    if (isShutdownInProgress())
        return RebuildDispatchOutcome::ShutdownInProgress;

    bool expected = false;
    if (!convo::compareExchangeAtomic(diagWindowActive_, expected, true))
        return RebuildDispatchOutcome::DiagSlotBusy;

    const std::uint64_t epoch = convo::consumeAtomic(diagWindowEpoch_, std::memory_order_acquire);
    if (epoch >= 0xFFFFFFFEull)
    {
        convo::publishAtomic(diagWindowEpochExhausted_, true, std::memory_order_release);
        convo::publishAtomic(diagWindowActive_, false, std::memory_order_release);
        return RebuildDispatchOutcome::NotQuiescent;
    }
    convo::publishAtomic(diagWindowEpoch_, epoch + 1, std::memory_order_release);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);

    for (;;)
    {
        DiagConditionsSnapshot snap {};
        diagSnapshotConditions(snap);
        if (diagConditionsMet(snap) && (snap.phaseTick % 2) == 0)
            break;

        if (std::chrono::steady_clock::now() >= deadline)
        {
            endDiagWindow();
            return RebuildDispatchOutcome::NotQuiescent;
        }
        juce::Thread::sleep(10);
    }

    std::uint64_t t0 = 0;
    for (;;)
    {
        const std::uint64_t t = convo::consumeAtomic(coordinatorPhaseTick_, std::memory_order_acquire);
        if ((t % 2) == 0)
        {
            t0 = t;
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline)
        {
            endDiagWindow();
            return RebuildDispatchOutcome::NotQuiescent;
        }
        juce::Thread::sleep(1);
    }

    for (;;)
    {
        const std::uint64_t t = convo::consumeAtomic(coordinatorPhaseTick_, std::memory_order_acquire);
        if (t >= t0 + 4 && (t % 2) == 0)
            break;

        if (std::chrono::steady_clock::now() >= deadline)
        {
            endDiagWindow();
            return RebuildDispatchOutcome::NotQuiescent;
        }
        juce::Thread::sleep(1);
    }

    DiagConditionsSnapshot again {};
    diagSnapshotConditions(again);
    if (!diagConditionsMet(again))
    {
        endDiagWindow();
        return RebuildDispatchOutcome::NotQuiescent;
    }

    return RebuildDispatchOutcome::Accepted;
}

// ★ WORK113 変更 2 (DIAG): ウィンドを閉じる（epoch をもう 1 つ進める）。
void AudioEngine::endDiagWindow() noexcept
{
    bool expected = true;
    if (!convo::compareExchangeAtomic(diagWindowActive_, expected, false))
        return;

    const std::uint64_t epoch = convo::consumeAtomic(diagWindowEpoch_, std::memory_order_acquire);
    if (epoch < 0xFFFFFFFFull)
        convo::publishAtomic(diagWindowEpoch_, epoch + 1, std::memory_order_release);
    else
        convo::publishAtomic(diagWindowEpochExhausted_, true, std::memory_order_release);
}

// ★ WORK113 変更 2 (DIAG): 記録を照合・消費し、診断タスクを受理する（1 回限り）。
AudioEngine::RebuildDispatchOutcome
AudioEngine::requestRebuildForDiag(std::uint64_t diagRequestId) noexcept
{
    if (auto* mm = juce::MessageManager::getInstanceWithoutCreating();
        mm == nullptr || !mm->isThisTheMessageThread())
        return RebuildDispatchOutcome::SuppressedWrongThread;

    if (diagRequestId == 0)
        return RebuildDispatchOutcome::NoCommitRecord;

    if (!convo::consumeAtomic(diagWindowActive_, std::memory_order_acquire))
        return RebuildDispatchOutcome::DiagWindow;

    if (isShutdownInProgress())
        return RebuildDispatchOutcome::ShutdownInProgress;

    ConvolverProcessor::DiagCommitRecord rec {};
    if (!uiConvolverProcessor.peekCommitRecord(diagRequestId, rec))
        return RebuildDispatchOutcome::NoCommitRecord;

    if (rec.requestGenId != uiConvolverProcessor.getActiveStateGenerationForDiag())
        return RebuildDispatchOutcome::StaleAdmission;

    if (!uiConvolverProcessor.isConvolverGenerationCurrent(rec.requestGenId))
        return RebuildDispatchOutcome::StaleAdmission;

    if (rec.fftSize < uiConvolverProcessor.getTargetUpgradeFFTSize())
        return RebuildDispatchOutcome::UpgradeIncomplete;

    if (!uiConvolverProcessor.consumeCommitRecord(diagRequestId, rec))
        return RebuildDispatchOutcome::NoCommitRecord;

    const double sr = convo::consumeAtomic(currentSampleRate, std::memory_order_acquire);
    const int bs = convo::consumeAtomic(maxSamplesPerBlock, std::memory_order_acquire);
    if (!(sr > 0.0 && bs > 0))
        return RebuildDispatchOutcome::InvalidSrBs;

    return requestRebuildImpl(sr, bs, true,
                              convo::consumeAtomic(diagWindowEpoch_, std::memory_order_acquire),
                              diagRequestId);
}
