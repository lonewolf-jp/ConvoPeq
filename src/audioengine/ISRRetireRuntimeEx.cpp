#include "ISRRetireRuntimeEx.h"
#include "AtomicAccess.h"
#include "DspNumericPolicy.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace convo::isr {

namespace {
constexpr std::uint32_t toRaw(RetireLane lane) noexcept
{
    return static_cast<std::uint32_t>(lane);
}

constexpr std::uint32_t toRaw(EpochMode mode) noexcept
{
    return static_cast<std::uint32_t>(mode);
}

RetireLane fromRaw(std::uint32_t raw) noexcept
{
    switch (static_cast<RetireLane>(raw)) {
    case RetireLane::RTIntent:
    case RetireLane::Coordination:
    case RetireLane::Epoch:
    case RetireLane::Reclaim:
    case RetireLane::Quarantine:
        return static_cast<RetireLane>(raw);
    default:
        return RetireLane::RTIntent;
    }
}

EpochMode epochModeFromRaw(std::uint32_t raw) noexcept
{
    switch (raw) {
    case static_cast<std::uint32_t>(EpochMode::Shared):
        return EpochMode::Shared;
    case static_cast<std::uint32_t>(EpochMode::Split):
        return EpochMode::Split;
    case static_cast<std::uint32_t>(EpochMode::Hybrid):
        return EpochMode::Hybrid;
    default:
        return EpochMode::Shared;
    }
}

const char* epochModeName(EpochMode mode) noexcept
{
    switch (mode) {
    case EpochMode::Shared: return "shared";
    case EpochMode::Split: return "split";
    case EpochMode::Hybrid: return "hybrid";
    default: return "shared";
    }
}

bool readEnvFlag(const char* name, bool defaultValue) noexcept
{
    if (name == nullptr || name[0] == '\0') {
        return defaultValue;
    }

    if (const char* raw = std::getenv(name); raw != nullptr) {
        const char first = raw[0];
        if (first == '1' || first == 't' || first == 'T' || first == 'y' || first == 'Y') {
            return true;
        }
        if (first == '0' || first == 'f' || first == 'F' || first == 'n' || first == 'N') {
            return false;
        }
    }

    return defaultValue;
}

constexpr std::uint32_t toRaw(RetireLifecycleState state) noexcept
{
    return static_cast<std::uint32_t>(state);
}

RetireLifecycleState lifecycleFromRaw(std::uint32_t raw) noexcept
{
    switch (static_cast<RetireLifecycleState>(raw)) {
    case RetireLifecycleState::Visible:
    case RetireLifecycleState::CompareEligible:
    case RetireLifecycleState::TelemetryRetained:
    case RetireLifecycleState::ReplayRetainedOptional:
    case RetireLifecycleState::ReclaimEligible:
    case RetireLifecycleState::Reclaimed:
        return static_cast<RetireLifecycleState>(raw);
    default:
        return RetireLifecycleState::Visible;
    }
}

const char* lifecycleStateName(RetireLifecycleState state) noexcept
{
    switch (state) {
    case RetireLifecycleState::Visible: return "visible";
    case RetireLifecycleState::CompareEligible: return "compareEligible";
    case RetireLifecycleState::TelemetryRetained: return "telemetryRetained";
    case RetireLifecycleState::ReplayRetainedOptional: return "replayRetainedOptional";
    case RetireLifecycleState::ReclaimEligible: return "reclaimEligible";
    case RetireLifecycleState::Reclaimed: return "reclaimed";
    default: return "visible";
    }
}

const char* laneName(RetireLane lane) noexcept
{
    switch (lane) {
    case RetireLane::RTIntent: return "rtIntent";
    case RetireLane::Coordination: return "coordination";
    case RetireLane::Epoch: return "epoch";
    case RetireLane::Reclaim: return "reclaim";
    case RetireLane::Quarantine: return "quarantine";
    default: return "unknown";
    }
}

template <std::size_t N>
void transitionLifecycle(std::array<std::atomic<std::uint32_t>, N>& states,
                         std::array<std::atomic<std::uint64_t>, 6>& counters,
                         std::uint32_t slot,
                         RetireLifecycleState next) noexcept
{
    const auto current = lifecycleFromRaw(convo::consumeAtomic(states[slot], std::memory_order_acquire));
    if (current == next)
        return;

    convo::publishAtomic(states[slot], toRaw(next), std::memory_order_release);
    (void)convo::fetchAddAtomic(counters[static_cast<std::size_t>(next)], static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
}
} // namespace

EpochControl::EpochControl()
{
    for (auto& lane : laneBySlot_) {
        convo::publishAtomic(lane, toRaw(RetireLane::RTIntent), std::memory_order_relaxed);
    }

    for (auto& counter : laneCounters_) {
        convo::publishAtomic(counter, static_cast<std::uint64_t>(0), std::memory_order_relaxed);
    }

    for (auto& state : lifecycleStateBySlot_) {
        convo::publishAtomic(state, toRaw(RetireLifecycleState::Visible), std::memory_order_relaxed);
    }

    for (auto& counter : lifecycleCounters_) {
        convo::publishAtomic(counter, static_cast<std::uint64_t>(0), std::memory_order_relaxed);
    }

    const bool globalEnabled = readEnvFlag("ISR_ROLLBACK_GLOBAL", true);
    const bool publicationOnlyEnabled = readEnvFlag("ISR_ROLLBACK_PUBLICATION_ONLY", false);
    const bool crossfadeOnlyEnabled = readEnvFlag("ISR_ROLLBACK_CROSSFADE_ONLY", false);
    const bool retirePathOnlyEnabled = readEnvFlag("ISR_ROLLBACK_RETIRE_PATH_ONLY", true);

    convo::publishAtomic(totalTransitions_, static_cast<std::uint64_t>(0), std::memory_order_relaxed);
    convo::publishAtomic(rollbackModeRaw_, toRaw(EpochMode::Shared), std::memory_order_relaxed);
    convo::publishAtomic(rollbackGlobalEnabled_, globalEnabled, std::memory_order_relaxed);
    convo::publishAtomic(rollbackPublicationOnlyEnabled_, publicationOnlyEnabled, std::memory_order_relaxed);
    convo::publishAtomic(rollbackCrossfadeOnlyEnabled_, crossfadeOnlyEnabled, std::memory_order_relaxed);
    convo::publishAtomic(rollbackRetirePathOnlyEnabled_, retirePathOnlyEnabled, std::memory_order_relaxed);
    convo::publishAtomic(rollbackReady_, (globalEnabled && retirePathOnlyEnabled), std::memory_order_relaxed);
    convo::publishAtomic(quarantineResidentCount_, static_cast<std::uint64_t>(0), std::memory_order_relaxed);
}

void EpochControl::emitIntent(std::uint32_t slot, std::uint64_t generation) {
    if (slot >= laneBySlot_.size()) {
        return;
    }

    const auto lane = (generation == 0ull) ? RetireLane::Quarantine : RetireLane::RTIntent;
    convo::publishAtomic(laneBySlot_[slot], toRaw(lane), std::memory_order_release);
    transitionLifecycle(lifecycleStateBySlot_, lifecycleCounters_, slot, RetireLifecycleState::Visible);
    (void)convo::fetchAddAtomic(laneCounters_[static_cast<std::size_t>(lane)], static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    (void)convo::fetchAddAtomic(totalTransitions_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
}

void EpochControl::enqueueRetire(std::uint32_t slot) {
    ASSERT_NON_RT_THREAD();
    if (slot >= laneBySlot_.size()) {
        return;
    }
    convo::publishAtomic(laneBySlot_[slot], toRaw(RetireLane::Coordination), std::memory_order_release);
    transitionLifecycle(lifecycleStateBySlot_, lifecycleCounters_, slot, RetireLifecycleState::CompareEligible);
    (void)convo::fetchAddAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::Coordination)], static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    (void)convo::fetchAddAtomic(totalTransitions_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
}

void EpochControl::settleEpoch(std::uint32_t slot) {
    if (slot >= laneBySlot_.size()) {
        return;
    }
    convo::publishAtomic(laneBySlot_[slot], toRaw(RetireLane::Epoch), std::memory_order_release);
    transitionLifecycle(lifecycleStateBySlot_, lifecycleCounters_, slot, RetireLifecycleState::TelemetryRetained);
    (void)convo::fetchAddAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::Epoch)], static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    (void)convo::fetchAddAtomic(totalTransitions_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
}

void EpochControl::reclaim(std::uint32_t slot) {
    if (slot >= laneBySlot_.size()) {
        return;
    }
    const RetireLane previousLane = laneOf(slot);
    transitionLifecycle(lifecycleStateBySlot_, lifecycleCounters_, slot, RetireLifecycleState::ReclaimEligible);
    convo::publishAtomic(laneBySlot_[slot], toRaw(RetireLane::Reclaim), std::memory_order_release);
    (void)convo::fetchAddAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::Reclaim)], static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    (void)convo::fetchAddAtomic(totalTransitions_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    transitionLifecycle(lifecycleStateBySlot_, lifecycleCounters_, slot, RetireLifecycleState::Reclaimed);
    if (previousLane == RetireLane::Quarantine)
    {
        // BUG-060: TOCTOU 排除 — check-then-act ではなく fetchSub 単一アトミック + 回復
        const auto previous = convo::fetchSubAtomic(
            quarantineResidentCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
        if (previous == 0) {
            // 減らしすぎた（既に 0）ので元に戻す（UINT64_MAX ラップ防止）
            convo::fetchAddAtomic(quarantineResidentCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
        }
    }
}

void EpochControl::quarantine(std::uint32_t slot) {
    if (slot >= laneBySlot_.size()) {
        return;
    }
    const RetireLane previousLane = laneOf(slot);
    transitionLifecycle(lifecycleStateBySlot_, lifecycleCounters_, slot, RetireLifecycleState::ReplayRetainedOptional);
    convo::publishAtomic(laneBySlot_[slot], toRaw(RetireLane::Quarantine), std::memory_order_release);
    (void)convo::fetchAddAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::Quarantine)], static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    (void)convo::fetchAddAtomic(totalTransitions_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    if (previousLane != RetireLane::Quarantine)
        convo::fetchAddAtomic(quarantineResidentCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
}

void EpochControl::setEpochMode(EpochMode mode) noexcept {
    convo::publishAtomic(epochModeRaw_, static_cast<std::uint32_t>(mode), std::memory_order_release);
}

EpochMode EpochControl::getEpochMode() const noexcept {
    return epochModeFromRaw(convo::consumeAtomic(epochModeRaw_, std::memory_order_acquire));
}

void EpochControl::setRollbackMode(EpochMode mode) noexcept {
    convo::publishAtomic(rollbackModeRaw_, toRaw(mode), std::memory_order_release);
}

EpochMode EpochControl::getRollbackMode() const noexcept {
    return epochModeFromRaw(convo::consumeAtomic(rollbackModeRaw_, std::memory_order_acquire));
}

void EpochControl::setRollbackFlags(bool globalEnabled,
                                       bool publicationOnlyEnabled,
                                       bool crossfadeOnlyEnabled,
                                       bool retirePathOnlyEnabled) noexcept
{
    convo::publishAtomic(rollbackGlobalEnabled_, globalEnabled, std::memory_order_release);
    convo::publishAtomic(rollbackPublicationOnlyEnabled_, publicationOnlyEnabled, std::memory_order_release);
    convo::publishAtomic(rollbackCrossfadeOnlyEnabled_, crossfadeOnlyEnabled, std::memory_order_release);
    convo::publishAtomic(rollbackRetirePathOnlyEnabled_, retirePathOnlyEnabled, std::memory_order_release);
    convo::publishAtomic(rollbackReady_, (globalEnabled && retirePathOnlyEnabled), std::memory_order_release);
}

RollbackFlagDescriptor EpochControl::describeRollbackFlags() const noexcept
{
    return RollbackFlagDescriptor{
        .globalEnabled = convo::consumeAtomic(rollbackGlobalEnabled_, std::memory_order_acquire),
        .publicationOnlyEnabled = convo::consumeAtomic(rollbackPublicationOnlyEnabled_, std::memory_order_acquire),
        .crossfadeOnlyEnabled = convo::consumeAtomic(rollbackCrossfadeOnlyEnabled_, std::memory_order_acquire),
        .retirePathOnlyEnabled = convo::consumeAtomic(rollbackRetirePathOnlyEnabled_, std::memory_order_acquire)
    };
}

bool EpochControl::canRollback() const noexcept {
    return convo::consumeAtomic(rollbackReady_, std::memory_order_acquire)
        && convo::consumeAtomic(rollbackGlobalEnabled_, std::memory_order_acquire)
        && convo::consumeAtomic(rollbackRetirePathOnlyEnabled_, std::memory_order_acquire);
}

void EpochControl::requestRollback() noexcept {
    if (!canRollback()) {
        return;
    }

    setEpochMode(getRollbackMode());
}

EpochStrategyDescriptor EpochControl::describeEpochStrategy() const noexcept {
    return EpochStrategyDescriptor{
        .activeMode = getEpochMode(),
        .rollbackMode = getRollbackMode(),
        .rollbackReady = canRollback()
    };
}

std::uint64_t EpochControl::getQuarantineResidentCount() const noexcept {
    return convo::consumeAtomic(quarantineResidentCount_, std::memory_order_acquire);
}

RetireLifecycleState EpochControl::lifecycleStateOf(std::uint32_t slot) const noexcept {
    if (slot >= lifecycleStateBySlot_.size()) {
        return RetireLifecycleState::Visible;
    }

    return lifecycleFromRaw(convo::consumeAtomic(lifecycleStateBySlot_[slot], std::memory_order_acquire));
}

RetireLane EpochControl::laneOf(std::uint32_t slot) const noexcept {
    if (slot >= laneBySlot_.size()) {
        return RetireLane::Quarantine;
    }
    return fromRaw(convo::consumeAtomic(laneBySlot_[slot], std::memory_order_acquire));
}

convo::RetireBoundaryTelemetry EpochControl::snapshotBoundaryTelemetry() const noexcept
{
    return convo::RetireBoundaryTelemetry {
        .pendingBacklog = convo::consumeAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::Coordination)], std::memory_order_acquire),
        .quarantineResidents = convo::consumeAtomic(quarantineResidentCount_, std::memory_order_acquire),
        .totalTransitions = convo::consumeAtomic(totalTransitions_, std::memory_order_acquire),
        .boundaryActive = true
    };
}

void EpochControl::emitRetireTimeline(const std::filesystem::path& outputPath) const {
    std::error_code ec;
    std::filesystem::create_directories(outputPath.parent_path(), ec);

    std::ofstream file(outputPath, std::ios::binary | std::ios::trunc);
    if (!file.is_open()) {
        return;
    }

    const auto strategy = describeEpochStrategy();
    const auto rollbackFlags = describeRollbackFlags();

    file << "{\n";
    file << "  \"schema\": \"retire_timeline_v2\",\n";
    // ★ B-11 A-1: 実行中のカウンタから書いた timeline であることを生成主体が名乗る。
    file << "  \"provenance\": \"runtime\",\n";
    file << "  \"epochMode\": \"" << epochModeName(strategy.activeMode) << "\",\n";
    file << "  \"rollbackMode\": \"" << epochModeName(strategy.rollbackMode) << "\",\n";
    file << "  \"rollbackReady\": " << (strategy.rollbackReady ? "true" : "false") << ",\n";
    file << "  \"rollbackFlags\": {\n";
    file << "    \"global\": " << (rollbackFlags.globalEnabled ? "true" : "false") << ",\n";
    file << "    \"publicationOnly\": " << (rollbackFlags.publicationOnlyEnabled ? "true" : "false") << ",\n";
    file << "    \"crossfadeOnly\": " << (rollbackFlags.crossfadeOnlyEnabled ? "true" : "false") << ",\n";
    file << "    \"retirePathOnly\": " << (rollbackFlags.retirePathOnlyEnabled ? "true" : "false") << "\n";
    file << "  },\n";
    file << "  \"totalTransitions\": "
         << convo::consumeAtomic(totalTransitions_, std::memory_order_acquire) << ",\n";
    file << "  \"laneCounters\": {\n";
    file << "    \"rtIntent\": " << convo::consumeAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::RTIntent)], std::memory_order_acquire) << ",\n";
    file << "    \"coordination\": " << convo::consumeAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::Coordination)], std::memory_order_acquire) << ",\n";
    file << "    \"epoch\": " << convo::consumeAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::Epoch)], std::memory_order_acquire) << ",\n";
    file << "    \"reclaim\": " << convo::consumeAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::Reclaim)], std::memory_order_acquire) << ",\n";
    file << "    \"quarantine\": " << convo::consumeAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::Quarantine)], std::memory_order_acquire) << "\n";
    file << "  },\n";
    file << "  \"lifecycleCounters\": {\n";
    file << "    \"visible\": " << convo::consumeAtomic(lifecycleCounters_[static_cast<std::size_t>(RetireLifecycleState::Visible)], std::memory_order_acquire) << ",\n";
    file << "    \"compareEligible\": " << convo::consumeAtomic(lifecycleCounters_[static_cast<std::size_t>(RetireLifecycleState::CompareEligible)], std::memory_order_acquire) << ",\n";
    file << "    \"telemetryRetained\": " << convo::consumeAtomic(lifecycleCounters_[static_cast<std::size_t>(RetireLifecycleState::TelemetryRetained)], std::memory_order_acquire) << ",\n";
    file << "    \"replayRetainedOptional\": " << convo::consumeAtomic(lifecycleCounters_[static_cast<std::size_t>(RetireLifecycleState::ReplayRetainedOptional)], std::memory_order_acquire) << ",\n";
    file << "    \"reclaimEligible\": " << convo::consumeAtomic(lifecycleCounters_[static_cast<std::size_t>(RetireLifecycleState::ReclaimEligible)], std::memory_order_acquire) << ",\n";
    file << "    \"reclaimed\": " << convo::consumeAtomic(lifecycleCounters_[static_cast<std::size_t>(RetireLifecycleState::Reclaimed)], std::memory_order_acquire) << "\n";
    file << "  },\n";
    file << "  \"lifecycleSample\": [\n";
    for (std::size_t i = 0; i < 8; ++i) {
        const auto state = lifecycleStateOf(static_cast<std::uint32_t>(i));
        file << "    {\"slot\": " << i << ", \"state\": \"" << lifecycleStateName(state) << "\"}";
        if (i + 1 < 8) {
            file << ",";
        }
        file << "\n";
    }
    file << "  ]\n";
    file << "}\n";
}

// ★ B-2.1: emitRetireTrace — 全 slot の現在状態を JSON 出力
void EpochControl::emitRetireTrace(const std::filesystem::path& outputPath) const noexcept
{
    std::error_code ec;
    std::filesystem::create_directories(outputPath.parent_path(), ec);

    std::ofstream file(outputPath, std::ios::binary | std::ios::trunc);
    if (!file.is_open())
        return;

    file << "{\n  \"schema\": \"retire_trace_v1\",\n";
    file << "  \"totalSlots\": " << kMaxSlots << ",\n";
    file << "  \"slots\": [\n";

    bool first = true;
    for (std::size_t i = 0; i < kMaxSlots; ++i) {
        const auto lane = laneOf(static_cast<uint32_t>(i));
        const auto lifecycle = lifecycleStateOf(static_cast<uint32_t>(i));

        // RTIntent 以外（何らかの処理中）のスロットのみ出力
        if (lane == RetireLane::RTIntent && lifecycle == RetireLifecycleState::Visible)
            continue;

        if (!first)
            file << ",\n";
        first = false;

        file << "    { \"slot\": " << i
             << ", \"lane\": \"" << laneName(lane)
             << "\", \"lifecycle\": \"" << lifecycleStateName(lifecycle)
             << "\" }";
    }

    file << "\n  ],\n";
    file << "  \"counts\": {\n";
    file << "    \"laneRTIntent\": "
         << convo::consumeAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::RTIntent)], std::memory_order_acquire) << ",\n";
    file << "    \"laneCoordination\": "
         << convo::consumeAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::Coordination)], std::memory_order_acquire) << ",\n";
    file << "    \"laneEpoch\": "
         << convo::consumeAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::Epoch)], std::memory_order_acquire) << ",\n";
    file << "    \"laneReclaim\": "
         << convo::consumeAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::Reclaim)], std::memory_order_acquire) << ",\n";
    file << "    \"laneQuarantine\": "
         << convo::consumeAtomic(laneCounters_[static_cast<std::size_t>(RetireLane::Quarantine)], std::memory_order_acquire) << ",\n";
    file << "    \"lifecycleVisible\": "
         << convo::consumeAtomic(lifecycleCounters_[static_cast<std::size_t>(RetireLifecycleState::Visible)], std::memory_order_acquire) << ",\n";
    file << "    \"lifecycleCompareEligible\": "
         << convo::consumeAtomic(lifecycleCounters_[static_cast<std::size_t>(RetireLifecycleState::CompareEligible)], std::memory_order_acquire) << ",\n";
    file << "    \"lifecycleTelemetryRetained\": "
         << convo::consumeAtomic(lifecycleCounters_[static_cast<std::size_t>(RetireLifecycleState::TelemetryRetained)], std::memory_order_acquire) << ",\n";
    file << "    \"lifecycleReplayRetainedOptional\": "
         << convo::consumeAtomic(lifecycleCounters_[static_cast<std::size_t>(RetireLifecycleState::ReplayRetainedOptional)], std::memory_order_acquire) << ",\n";
    file << "    \"lifecycleReclaimEligible\": "
         << convo::consumeAtomic(lifecycleCounters_[static_cast<std::size_t>(RetireLifecycleState::ReclaimEligible)], std::memory_order_acquire) << ",\n";
    file << "    \"lifecycleReclaimed\": "
         << convo::consumeAtomic(lifecycleCounters_[static_cast<std::size_t>(RetireLifecycleState::Reclaimed)], std::memory_order_acquire) << "\n";
    file << "  }\n}\n";
}

} // namespace convo::isr
