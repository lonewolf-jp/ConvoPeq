#pragma once

#include "AudioEngine.h"
#include "AlignedAllocation.h"
#include "FrozenRuntimeWorld.h"

namespace convo::isr {

// PublishResult: PublicationExecutor::publish() の結果
enum class PublishResult {
    Success,
    ValidationFailed,
    PublishFailed,
    BridgeFailed
};

// ★ Issue #328 候補1A: Enqueue 結果と失敗時の所有権情報を呼び出し側へ引き継ぐ。
//   handleRegistration は Orchestrator が Lease 解放後に DSP を最終処分する判断材料。
struct PublishExecutionOutcome {
    PublishResult result = PublishResult::PublishFailed;
    AudioEngine::OwnershipDisposition ownership = AudioEngine::OwnershipDisposition::None;
    AudioEngine::HandleRegistrationDisposition handleRegistration =
        AudioEngine::HandleRegistrationDisposition::NotApplicable;
    convo::isr::PublicationSequenceId sequenceId = 0;
    bool commitConfirmed = false;
};

// PublicationExecutor: validate → publishAndSwap → retire old を実行する。
// ★ Issue #328 候補1A: FrozenRuntimeWorld ではなく Lease 束縛 World を受け取り、
//   Enqueue (Lease 内) と Receipt 待機 (Lease 解放後) を分離する。
class PublicationExecutor {
public:
    PublicationExecutor() noexcept = default;

    [[nodiscard]] PublishExecutionOutcome publish(
        AudioEngine& engine,
        AudioEngine::PublishProducerLease&& lease,
        AudioEngine::LeasedPublishWorld&& world,
        convo::isr::DSPHandle existingHandle,
        convo::isr::DSPHandle oldHandle,
        std::uint64_t recoveryObligationId = 0) noexcept;

    void advanceEpoch() noexcept {}

private:
    [[nodiscard]] PublishExecutionOutcome publishImpl(
        AudioEngine& engine,
        AudioEngine::PublishProducerLease&& lease,
        AudioEngine::LeasedPublishWorld&& world,
        convo::isr::DSPHandle existingHandle,
        convo::isr::DSPHandle oldHandle,
        bool waitForReceipt,
        std::uint64_t recoveryObligationId = 0) noexcept;
};

} // namespace convo::isr
