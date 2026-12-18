#include "PublicationExecutor.h"
#include "AudioEngine.h"
#include "RuntimeBuilder.h"
#include "core/TimeUtils.h"

namespace convo::isr {

PublishExecutionOutcome PublicationExecutor::publish(
    AudioEngine& engine,
    AudioEngine::PublishProducerLease&& lease,
    AudioEngine::LeasedPublishWorld&& world,
    convo::isr::DSPHandle existingHandle,
    convo::isr::DSPHandle oldHandle,
    std::uint64_t recoveryObligationId) noexcept
{
    return publishImpl(engine, std::move(lease), std::move(world), existingHandle, oldHandle,
                       /*waitForReceipt=*/true, recoveryObligationId);
}

PublishExecutionOutcome PublicationExecutor::publishImpl(
    AudioEngine& engine,
    AudioEngine::PublishProducerLease&& lease,
    AudioEngine::LeasedPublishWorld&& world,
    convo::isr::DSPHandle existingHandle,
    convo::isr::DSPHandle oldHandle,
    bool waitForReceipt,
    std::uint64_t recoveryObligationId) noexcept
{
    PublishExecutionOutcome outcome {};
    if (!world)
    {
        outcome.result = PublishResult::PublishFailed;
        lease.release();
        return outcome;
    }

    const uint64_t publishStartUs = convo::getCurrentTimeUs();

    // ★ publish発行時のcallbackIndex（Worker→audio側の最新値）
    const uint64_t publishCallbackIdx = convo::consumeAtomic(
        engine.rtLocalState_.audioCallbackEpochCounter, std::memory_order_acquire);

    // ★ Issue #328 候補1A: World のタイミング用メタデータを移譲前に値で保持する。
    const uint64_t worldGen = world->generation;
    const uint64_t worldId = world->worldId;
    const auto requestedSeq = world.sequenceId();

    // ★ work70 P1-a / Issue #328: Lease 内で facade Enqueue を実行し、Lease は
    //   enqueue 関数内で解放される。Receipt 待機は戻ってきた PublishAttempt に対して
    //   Lease 外で行う（PL-4）。
    auto attempt = engine.enqueueRuntimePublicationFireAndForget(
        std::move(lease),
        std::move(world),
        AudioEngine::RegistrationContext::alreadyRegistered(existingHandle),
        oldHandle,
        recoveryObligationId);

    outcome.ownership = attempt.ownership();
    outcome.handleRegistration = attempt.handleRegistration();
    outcome.sequenceId = attempt.sequenceId();

    const uint64_t publishEndUs = convo::getCurrentTimeUs();

    if (!AudioEngine::PublishStageResultTraits::isCommitted(attempt.stage()))
    {
        juce::Logger::writeToLog("[PUBLISH] commitRuntimePublication FAILED gen="
            + juce::String(static_cast<juce::int64>(worldGen))
            + " ownership=" + juce::String(static_cast<int>(outcome.ownership)));
        outcome.result = PublishResult::PublishFailed;
        return outcome;
    }

    if (waitForReceipt && requestedSeq != 0)
    {
        const auto commitResult = attempt.waitForReceipt(250);
        outcome.commitConfirmed = commitResult.commitConfirmed;
    }

    const auto seq = attempt.sequenceId();
    // ★ PublishTimingHistory に書き込み（NonRT writer → RT reader lookup）
    const uint64_t wc = convo::fetchAddAtomic(
        engine.rtLocalState_.publishTimingWriteCount,
        uint64_t{1}, std::memory_order_acq_rel);
    const uint64_t slot = wc % engine.rtLocalState_.kPublishTimingSlots;
    engine.rtLocalState_.publishTimingHistory[slot] = {
        .sequence = static_cast<uint64_t>(seq),
        .publishStartUs = publishStartUs,
        .publishEndUs = publishEndUs,
        .gen = worldGen,
        .worldId = worldId,
        .publishCallbackIndex = publishCallbackIdx
    };

    // [PUBLISH] ログ
    const juce::String publishLog = juce::String("[PUBLISH] seq=")
        + juce::String(static_cast<juce::int64>(seq))
        + " gen=" + juce::String(static_cast<juce::int64>(worldGen))
        + " worldId=" + juce::String(static_cast<juce::int64>(worldId))
        + " publishDurationUs=" + juce::String(static_cast<juce::int64>(publishEndUs - publishStartUs))
        + " publishCallbackIdx=" + juce::String(static_cast<juce::int64>(publishCallbackIdx));
    DBG(publishLog);
    juce::Logger::writeToLog(publishLog);
    outcome.result = PublishResult::Success;
    return outcome;
}

} // namespace convo::isr
