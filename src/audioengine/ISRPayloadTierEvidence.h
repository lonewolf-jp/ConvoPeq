#pragma once

#include "ISRPayloadTier.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace convo::isr {

/**
 * 段階4: payload_tier_report.json の実測 producer。
 *
 * 記録は 2 種類に分ける。
 *   1. aggregate precheck（RuntimeIntentCoordinator::precheckPublishDetailed の結果）
 *   2. publish 成功後の closure descriptor から読んだ family role と node tier
 *
 * family 別の validator 結果は作らない。aggregate descriptor に対する validator の
 * 判定（1 publish につき 1 回）と、公開 closure に含まれた role / tier の観測を
 * 別々に数える。closure node の payloadTier は ClosureValidator が見ない値なので、
 * 「node 単位で lifetime まで検証済み」とは扱わない。
 *
 * 記録 API は atomic の加算だけで、ロックも動的確保もしない。RT callback から呼ばない。
 * 集計値は固定長履歴リングとは独立した累積カウンタから作る（overflow で失わない）。
 */

enum class PayloadTierFamily : std::uint8_t
{
    ActiveNode = 0,
    FadingNode = 1,
    TransitionNext = 2,
    Count = 3
};

inline constexpr std::size_t kPayloadTierFamilyCount = 3;
inline constexpr std::size_t kPayloadTierRejectReasonCount = 5;
inline constexpr std::size_t kPayloadTierHistoryCapacity = 512;

// 未観測を表す tier 値（PayloadTier::Invalid と同じ 0xFFFFFFFF）。
inline constexpr std::uint32_t kPayloadTierUnsetValue = 0xFFFFFFFFu;

[[nodiscard]] const char* payloadTierFamilyName (PayloadTierFamily family) noexcept;
[[nodiscard]] const char* payloadTierName (PayloadTier tier) noexcept;
[[nodiscard]] const char* payloadTierRejectReasonName (TierRejectReason reason) noexcept;

// 未知の数値は Invalid に落とす（範囲外を別 tier として扱わない）。
[[nodiscard]] PayloadTier payloadTierFromValue (std::uint32_t value) noexcept;

// aggregate precheck 1 回分。emptyTopology のときは descriptor を作っていない。
struct PayloadTierAggregateObservation
{
    bool emptyTopology = false;
    bool descriptorBuilt = false;
    bool closureValidated = false;
    bool closureValid = false;
    bool tierEvaluated = false;
    TierRejectReason tierRejectReason = TierRejectReason::None;
    bool allowed = false;
};

// publish 成功後 1 回分。node 数と role 数が一致しないときは rolesResolved=false とし、
// tier を role に割り当てない（推測しない）。
struct PayloadTierPublishedObservation
{
    bool rolesResolved = true;
    bool hasActive = false;
    bool hasFading = false;
    bool hasTransitionNext = false;
    bool fadingAndTransitionNextShareRuntimeUuid = false;

    std::uint32_t nodeCount = 0;
    std::uint32_t externalPinnedCount = 0;
    std::uint32_t rtLocalOnlyCount = 0;
    std::uint32_t forbiddenCount = 0;
    std::uint32_t invalidCount = 0;

    PayloadTier activeTier = PayloadTier::Invalid;
    PayloadTier fadingTier = PayloadTier::Invalid;
    PayloadTier transitionNextTier = PayloadTier::Invalid;
};

struct PayloadTierEvidenceSnapshot
{
    std::uint64_t precheckCalls = 0;
    std::uint64_t skippedEmptyTopology = 0;
    std::uint64_t descriptorCount = 0;
    std::uint64_t evaluated = 0;
    std::uint64_t notEvaluated = 0;
    std::uint64_t accepted = 0;
    std::uint64_t rejected = 0;
    std::array<std::uint64_t, kPayloadTierRejectReasonCount> rejectedByReason {};

    std::uint64_t publishedObservations = 0;
    std::uint64_t observationSkipped = 0;
    std::uint64_t observationFailures = 0;
    std::uint64_t familyTierConflicts = 0;

    std::array<std::uint64_t, kPayloadTierFamilyCount> familyObservations {};
    std::array<std::uint32_t, kPayloadTierFamilyCount> familyTiers {
        kPayloadTierUnsetValue, kPayloadTierUnsetValue, kPayloadTierUnsetValue
    };

    bool transitionObserved = false;
    bool fadingAndTransitionNextShareRuntimeUuid = false;

    std::uint64_t nodeCount = 0;
    std::uint64_t externalPinnedCount = 0;
    std::uint64_t rtLocalOnlyCount = 0;
    std::uint64_t forbiddenCount = 0;
    std::uint64_t invalidCount = 0;

    std::uint64_t historyRetained = 0;
    std::uint64_t historyOverflow = 0;
};

class PayloadTierEvidenceRecorder
{
public:
    PayloadTierEvidenceRecorder() noexcept = default;

    PayloadTierEvidenceRecorder (const PayloadTierEvidenceRecorder&) = delete;
    PayloadTierEvidenceRecorder& operator= (const PayloadTierEvidenceRecorder&) = delete;

    void recordAggregate (const PayloadTierAggregateObservation& observation) noexcept;
    void recordPublishedClosure (const PayloadTierPublishedObservation& observation) noexcept;

    // closure evidence の登録が行われなかったトポロジ付き publish（測定失敗にはしない）。
    void recordObservationSkipped() noexcept;
    // descriptor 構築例外、role 解決不能、walker との判定不一致（測定失敗）。
    void recordObservationFailure() noexcept;

    [[nodiscard]] PayloadTierEvidenceSnapshot snapshot() const noexcept;

    // テスト専用。呼出し側が静止していることを前提にする。
    void resetForTest() noexcept;

private:
    void mergeFamilyTier (PayloadTierFamily family, PayloadTier tier) noexcept;
    void recordHistory (const PayloadTierPublishedObservation& observation) noexcept;

    struct HistoryEntry
    {
        std::uint32_t nodeCount = 0;
        std::uint32_t rtLocalOnly = 0;
        std::uint32_t forbidden = 0;
        std::uint32_t invalid = 0;
        std::uint32_t externalPinned = 0;
    };

    std::atomic<std::uint64_t> precheckCalls_ { 0 };
    std::atomic<std::uint64_t> skippedEmptyTopology_ { 0 };
    std::atomic<std::uint64_t> descriptorCount_ { 0 };
    std::atomic<std::uint64_t> evaluated_ { 0 };
    std::atomic<std::uint64_t> notEvaluated_ { 0 };
    std::atomic<std::uint64_t> accepted_ { 0 };
    std::atomic<std::uint64_t> rejected_ { 0 };
    std::array<std::atomic<std::uint64_t>, kPayloadTierRejectReasonCount> rejectedByReason_ {};

    std::atomic<std::uint64_t> publishedObservations_ { 0 };
    std::atomic<std::uint64_t> observationSkipped_ { 0 };
    std::atomic<std::uint64_t> observationFailures_ { 0 };
    std::atomic<std::uint64_t> familyTierConflicts_ { 0 };

    std::array<std::atomic<std::uint64_t>, kPayloadTierFamilyCount> familyObservations_ {};
    std::array<std::atomic<std::uint32_t>, kPayloadTierFamilyCount> familyTiers_ {
        std::atomic<std::uint32_t> { kPayloadTierUnsetValue },
        std::atomic<std::uint32_t> { kPayloadTierUnsetValue },
        std::atomic<std::uint32_t> { kPayloadTierUnsetValue }
    };

    std::atomic<bool> transitionObserved_ { false };
    std::atomic<bool> fadingShareObserved_ { false };

    std::atomic<std::uint64_t> nodeCount_ { 0 };
    std::atomic<std::uint64_t> externalPinnedCount_ { 0 };
    std::atomic<std::uint64_t> rtLocalOnlyCount_ { 0 };
    std::atomic<std::uint64_t> forbiddenCount_ { 0 };
    std::atomic<std::uint64_t> invalidCount_ { 0 };

    std::atomic<std::uint64_t> historyRetained_ { 0 };
    std::atomic<std::uint64_t> historyOverflow_ { 0 };
    std::atomic<std::uint32_t> historyWriteIndex_ { 0 };
    std::array<HistoryEntry, kPayloadTierHistoryCapacity> history_ {};
};

struct PayloadTierReportInput
{
    PayloadTierEvidenceSnapshot snapshot {};
    std::string runId;
    std::string processToken;
    std::uint64_t generatedAtNs = 0;
};

// 保存則（§3.4 の 1〜7）がすべて成立するか。
[[nodiscard]] bool payloadTierEvidenceCountersConsistent (const PayloadTierEvidenceSnapshot& snapshot) noexcept;

// schema payload_tier_report_v1 の JSON を組み立てる。
// topology publish が 0 件、または観測が不完全なときは status=not_measured とし、
// 0 値の合格にしない。
[[nodiscard]] std::string buildPayloadTierReportJson (const PayloadTierReportInput& input);

// temp file → size check → atomic rename。失敗時は temp と既存 artifact を削除し、
// stale なレポートを今回の実測として残さない（fail-closed）。
bool writePayloadTierReportAtomic (const std::filesystem::path& path, std::string_view json);

} // namespace convo::isr
