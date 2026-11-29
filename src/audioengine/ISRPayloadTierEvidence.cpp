#include "ISRPayloadTierEvidence.h"

#include "AtomicAccess.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <system_error>
#include <utility>

namespace convo::isr {

namespace {

constexpr std::memory_order kRelaxed = std::memory_order_relaxed;
constexpr std::memory_order kPublish = std::memory_order_release;
constexpr std::memory_order kConsume = std::memory_order_acquire;

// TierRejectReason の拒否理由を 0..4 の添字へ写す。None は拒否ではない。
int rejectReasonIndex (TierRejectReason reason) noexcept
{
    switch (reason)
    {
        case TierRejectReason::InvalidTier:                            return 0;
        case TierRejectReason::ForbiddenTier:                          return 1;
        case TierRejectReason::RTLocalLeak:                            return 2;
        case TierRejectReason::ExternalPinnedWithoutLifetime:          return 3;
        case TierRejectReason::InlineImmutableWithExternalResource:    return 4;
        case TierRejectReason::None:                                   return -1;
    }

    return -1;
}

void appendEscaped (std::ostringstream& out, std::string_view value)
{
    for (const unsigned char c : value)
    {
        switch (c)
        {
            case '"':  out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b";  break;
            case '\f': out << "\\f";  break;
            case '\n': out << "\\n";  break;
            case '\r': out << "\\r";  break;
            case '\t': out << "\\t";  break;
            default:
                if (c < 0x20)
                {
                    char buffer[8];
                    std::snprintf (buffer, sizeof (buffer), "\\u%04x", static_cast<unsigned> (c));
                    out << buffer;
                }
                else
                {
                    out << static_cast<char> (c);
                }
        }
    }
}

// rename は同一ディレクトリ内で行う（同一ボリュームを保証する）。
[[nodiscard]] std::filesystem::path tmpPathFor (const std::filesystem::path& path)
{
    auto tmp = path;
    tmp += ".tmp";
    return tmp;
}

std::uint64_t sumRejectReasons (const PayloadTierEvidenceSnapshot& snapshot) noexcept
{
    std::uint64_t total = 0;
    for (const auto count : snapshot.rejectedByReason)
        total += count;

    return total;
}

std::uint64_t rejectReasonCount (const PayloadTierEvidenceSnapshot& snapshot,
                                 std::size_t index) noexcept
{
    return index < snapshot.rejectedByReason.size() ? snapshot.rejectedByReason[index] : 0u;
}

std::uint64_t sumFamilyObservations (const PayloadTierEvidenceSnapshot& snapshot) noexcept
{
    std::uint64_t total = 0;
    for (const auto count : snapshot.familyObservations)
        total += count;

    return total;
}

bool familyCountsMatchNodeCount (const PayloadTierEvidenceSnapshot& snapshot) noexcept
{
    return snapshot.nodeCount == sumFamilyObservations (snapshot);
}

bool transitionFamilyShapeConsistent (const PayloadTierEvidenceSnapshot& snapshot) noexcept
{
    const auto fading = snapshot.familyObservations[static_cast<std::size_t> (PayloadTierFamily::FadingNode)];
    const auto transition = snapshot.familyObservations[static_cast<std::size_t> (PayloadTierFamily::TransitionNext)];

    if (snapshot.transitionObserved)
        return fading > 0u && transition > 0u;   // 観測した publish では両方が出る

    return fading == 0u && transition == 0u;     // 観測していない family は出さない
}

} // namespace

const char* payloadTierFamilyName (PayloadTierFamily family) noexcept
{
    switch (family)
    {
        case PayloadTierFamily::ActiveNode:     return "activeNode";
        case PayloadTierFamily::FadingNode:     return "fadingNode";
        case PayloadTierFamily::TransitionNext: return "transitionNext";
        case PayloadTierFamily::Count:          break;
    }

    return "unknown";
}

const char* payloadTierName (PayloadTier tier) noexcept
{
    switch (tier)
    {
        case PayloadTier::InlineImmutable:   return "InlineImmutable";
        case PayloadTier::ImmutableShared:   return "ImmutableShared";
        case PayloadTier::ExternalPinned:    return "ExternalPinned";
        case PayloadTier::RTLocalOnly:       return "RTLocalOnly";
        case PayloadTier::Forbidden:         return "Forbidden";
        case PayloadTier::Invalid:           return "Invalid";
    }

    return "Invalid";
}

const char* payloadTierRejectReasonName (TierRejectReason reason) noexcept
{
    switch (reason)
    {
        case TierRejectReason::None:                                  return "none";
        case TierRejectReason::InvalidTier:                           return "invalid_tier";
        case TierRejectReason::ForbiddenTier:                         return "forbidden_tier";
        case TierRejectReason::RTLocalLeak:                           return "rt_local_leak";
        case TierRejectReason::ExternalPinnedWithoutLifetime:         return "external_pinned_without_lifetime";
        case TierRejectReason::InlineImmutableWithExternalResource:   return "inline_immutable_with_external_resource";
    }

    return "unknown";
}

PayloadTier payloadTierFromValue (std::uint32_t value) noexcept
{
    switch (static_cast<PayloadTier> (value))
    {
        case PayloadTier::InlineImmutable:
        case PayloadTier::ImmutableShared:
        case PayloadTier::ExternalPinned:
        case PayloadTier::RTLocalOnly:
        case PayloadTier::Forbidden:
        case PayloadTier::Invalid:
            return static_cast<PayloadTier> (value);
    }

    return PayloadTier::Invalid;
}

void PayloadTierEvidenceRecorder::recordAggregate (const PayloadTierAggregateObservation& observation) noexcept
{
    convo::fetchAddAtomic (precheckCalls_, std::uint64_t { 1 }, kRelaxed);

    if (observation.emptyTopology)
    {
        convo::fetchAddAtomic (skippedEmptyTopology_, std::uint64_t { 1 }, kRelaxed);
        return;
    }

    if (! observation.descriptorBuilt)
        return;   // 呼出し側の誤り。保存則で検出する（precheckCalls と内訳が合わない）。

    convo::fetchAddAtomic (descriptorCount_, std::uint64_t { 1 }, kRelaxed);

    if (! observation.tierEvaluated)
    {
        // closure 不正で tier 評価へ到達していない。tier 違反として数えない。
        convo::fetchAddAtomic (notEvaluated_, std::uint64_t { 1 }, kRelaxed);
        return;
    }

    convo::fetchAddAtomic (evaluated_, std::uint64_t { 1 }, kRelaxed);

    if (observation.allowed)
    {
        convo::fetchAddAtomic (accepted_, std::uint64_t { 1 }, kRelaxed);
        return;
    }

    convo::fetchAddAtomic (rejected_, std::uint64_t { 1 }, kRelaxed);

    const int index = rejectReasonIndex (observation.tierRejectReason);
    if (index >= 0)
    {
        convo::fetchAddAtomic (rejectedByReason_[static_cast<std::size_t> (index)],
                               std::uint64_t { 1 }, kRelaxed);
    }
}

void PayloadTierEvidenceRecorder::recordPublishedClosure (const PayloadTierPublishedObservation& observation) noexcept
{
    if (! observation.rolesResolved || observation.nodeCount == 0u)
    {
        recordObservationFailure();
        return;
    }

    convo::fetchAddAtomic (publishedObservations_, std::uint64_t { 1 }, kRelaxed);
    convo::fetchAddAtomic (nodeCount_, std::uint64_t { observation.nodeCount }, kRelaxed);
    convo::fetchAddAtomic (externalPinnedCount_, std::uint64_t { observation.externalPinnedCount }, kRelaxed);
    convo::fetchAddAtomic (rtLocalOnlyCount_, std::uint64_t { observation.rtLocalOnlyCount }, kRelaxed);
    convo::fetchAddAtomic (forbiddenCount_, std::uint64_t { observation.forbiddenCount }, kRelaxed);
    convo::fetchAddAtomic (invalidCount_, std::uint64_t { observation.invalidCount }, kRelaxed);

    const auto bumpFamily = [this] (PayloadTierFamily family) noexcept
    {
        convo::fetchAddAtomic (familyObservations_[static_cast<std::size_t> (family)],
                               std::uint64_t { 1 }, kRelaxed);
    };

    if (observation.hasActive)
    {
        bumpFamily (PayloadTierFamily::ActiveNode);
        mergeFamilyTier (PayloadTierFamily::ActiveNode, observation.activeTier);
    }

    if (observation.hasFading)
    {
        bumpFamily (PayloadTierFamily::FadingNode);
        mergeFamilyTier (PayloadTierFamily::FadingNode, observation.fadingTier);
    }

    if (observation.hasTransitionNext)
    {
        bumpFamily (PayloadTierFamily::TransitionNext);
        mergeFamilyTier (PayloadTierFamily::TransitionNext, observation.transitionNextTier);

        if (! convo::consumeAtomic (transitionObserved_, kConsume))
            convo::publishAtomic (transitionObserved_, true, kPublish);
    }

    if (observation.fadingAndTransitionNextShareRuntimeUuid
        && ! convo::consumeAtomic (fadingShareObserved_, kConsume))
    {
        convo::publishAtomic (fadingShareObserved_, true, kPublish);
    }

    recordHistory (observation);
}

void PayloadTierEvidenceRecorder::recordObservationSkipped() noexcept
{
    convo::fetchAddAtomic (observationSkipped_, std::uint64_t { 1 }, kRelaxed);
}

void PayloadTierEvidenceRecorder::recordObservationFailure() noexcept
{
    convo::fetchAddAtomic (observationFailures_, std::uint64_t { 1 }, kRelaxed);
}

void PayloadTierEvidenceRecorder::mergeFamilyTier (PayloadTierFamily family, PayloadTier tier) noexcept
{
    const auto index = static_cast<std::size_t> (family);
    std::uint32_t expected = kPayloadTierUnsetValue;

    if (convo::compareExchangeAtomic (familyTiers_[index], expected,
                                      static_cast<std::uint32_t> (tier), kPublish, kConsume))
    {
        return;
    }

    if (expected != static_cast<std::uint32_t> (tier))
    {
        // 同じ role に異なる tier を観測した。集計の前提が壊れている。
        convo::fetchAddAtomic (familyTierConflicts_, std::uint64_t { 1 }, kRelaxed);
    }
}

void PayloadTierEvidenceRecorder::recordHistory (const PayloadTierPublishedObservation& observation) noexcept
{
    const auto index = convo::fetchAddAtomic (historyWriteIndex_, std::uint32_t { 1 }, kRelaxed);

    if (index >= static_cast<std::uint32_t> (kPayloadTierHistoryCapacity))
    {
        // 飽和時は既存記録を上書きしない。累積カウンタは影響を受けない。
        convo::fetchAddAtomic (historyOverflow_, std::uint64_t { 1 }, kRelaxed);
        return;
    }

    auto& entry = history_[static_cast<std::size_t> (index)];
    entry.nodeCount = observation.nodeCount;
    entry.rtLocalOnly = observation.rtLocalOnlyCount;
    entry.forbidden = observation.forbiddenCount;
    entry.invalid = observation.invalidCount;
    entry.externalPinned = observation.externalPinnedCount;

    convo::fetchAddAtomic (historyRetained_, std::uint64_t { 1 }, kRelaxed);
}

PayloadTierEvidenceSnapshot PayloadTierEvidenceRecorder::snapshot() const noexcept
{
    PayloadTierEvidenceSnapshot result;

    result.precheckCalls = convo::consumeAtomic (precheckCalls_, kRelaxed);
    result.skippedEmptyTopology = convo::consumeAtomic (skippedEmptyTopology_, kRelaxed);
    result.descriptorCount = convo::consumeAtomic (descriptorCount_, kRelaxed);
    result.evaluated = convo::consumeAtomic (evaluated_, kRelaxed);
    result.notEvaluated = convo::consumeAtomic (notEvaluated_, kRelaxed);
    result.accepted = convo::consumeAtomic (accepted_, kRelaxed);
    result.rejected = convo::consumeAtomic (rejected_, kRelaxed);

    for (std::size_t i = 0; i < kPayloadTierRejectReasonCount; ++i)
        result.rejectedByReason[i] = convo::consumeAtomic (rejectedByReason_[i], kRelaxed);

    result.publishedObservations = convo::consumeAtomic (publishedObservations_, kRelaxed);
    result.observationSkipped = convo::consumeAtomic (observationSkipped_, kRelaxed);
    result.observationFailures = convo::consumeAtomic (observationFailures_, kRelaxed);
    result.familyTierConflicts = convo::consumeAtomic (familyTierConflicts_, kRelaxed);

    for (std::size_t i = 0; i < kPayloadTierFamilyCount; ++i)
    {
        result.familyObservations[i] = convo::consumeAtomic (familyObservations_[i], kRelaxed);
        result.familyTiers[i] = convo::consumeAtomic (familyTiers_[i], kRelaxed);
    }

    result.transitionObserved = convo::consumeAtomic (transitionObserved_, kConsume);
    result.fadingAndTransitionNextShareRuntimeUuid = convo::consumeAtomic (fadingShareObserved_, kConsume);

    result.nodeCount = convo::consumeAtomic (nodeCount_, kRelaxed);
    result.externalPinnedCount = convo::consumeAtomic (externalPinnedCount_, kRelaxed);
    result.rtLocalOnlyCount = convo::consumeAtomic (rtLocalOnlyCount_, kRelaxed);
    result.forbiddenCount = convo::consumeAtomic (forbiddenCount_, kRelaxed);
    result.invalidCount = convo::consumeAtomic (invalidCount_, kRelaxed);

    result.historyRetained = convo::consumeAtomic (historyRetained_, kRelaxed);
    result.historyOverflow = convo::consumeAtomic (historyOverflow_, kRelaxed);

    return result;
}

void PayloadTierEvidenceRecorder::resetForTest() noexcept
{
    // 呼出し側が静止していること（テストの初期化だけ）。
    convo::publishAtomic (precheckCalls_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (skippedEmptyTopology_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (descriptorCount_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (evaluated_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (notEvaluated_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (accepted_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (rejected_, std::uint64_t { 0 }, kRelaxed);

    for (std::size_t i = 0; i < kPayloadTierRejectReasonCount; ++i)
        convo::publishAtomic (rejectedByReason_[i], std::uint64_t { 0 }, kRelaxed);

    convo::publishAtomic (publishedObservations_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (observationSkipped_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (observationFailures_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (familyTierConflicts_, std::uint64_t { 0 }, kRelaxed);

    for (std::size_t i = 0; i < kPayloadTierFamilyCount; ++i)
    {
        convo::publishAtomic (familyObservations_[i], std::uint64_t { 0 }, kRelaxed);
        convo::publishAtomic (familyTiers_[i], kPayloadTierUnsetValue, kRelaxed);
    }

    convo::publishAtomic (transitionObserved_, false, kRelaxed);
    convo::publishAtomic (fadingShareObserved_, false, kRelaxed);

    convo::publishAtomic (nodeCount_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (externalPinnedCount_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (rtLocalOnlyCount_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (forbiddenCount_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (invalidCount_, std::uint64_t { 0 }, kRelaxed);

    convo::publishAtomic (historyRetained_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (historyOverflow_, std::uint64_t { 0 }, kRelaxed);
    convo::publishAtomic (historyWriteIndex_, std::uint32_t { 0 }, kRelaxed);
}

bool payloadTierEvidenceCountersConsistent (const PayloadTierEvidenceSnapshot& snapshot) noexcept
{
    if (snapshot.precheckCalls != snapshot.descriptorCount + snapshot.skippedEmptyTopology)
        return false;

    if (snapshot.descriptorCount != snapshot.evaluated + snapshot.notEvaluated)
        return false;

    if (snapshot.evaluated != snapshot.accepted + snapshot.rejected)
        return false;

    if (snapshot.rejected != sumRejectReasons (snapshot))
        return false;

    if (! familyCountsMatchNodeCount (snapshot))
        return false;

    if (snapshot.observationFailures != 0u)
        return false;

    if (snapshot.familyTierConflicts != 0u)
        return false;

    return transitionFamilyShapeConsistent (snapshot);
}

std::string buildPayloadTierReportJson (const PayloadTierReportInput& input)
{
    const auto& snapshot = input.snapshot;
    const bool countersConsistent = payloadTierEvidenceCountersConsistent (snapshot);
    const bool measured = countersConsistent && snapshot.publishedObservations > 0u;

    const char* status = measured ? "generated" : "not_measured";
    // 未測定の理由は「トポロジが無い」か「観測が不完全」の 2 種類に限る。
    const char* reason = measured ? ""
                        : (countersConsistent ? "no_topology_published" : "observation_incomplete");
    // measurementComplete は「測定が成立し、保存則も成立した」ときだけ true。
    const bool measurementComplete = measured;

    // 集計式（設計 §2.3）。カウンタが壊れていても式は定義どおりに出す。
    const std::uint64_t rtLocalLeaks = rejectReasonCount (snapshot, 2) + snapshot.rtLocalOnlyCount;
    const std::uint64_t violations = snapshot.rejected
                                     + snapshot.forbiddenCount
                                     + snapshot.invalidCount
                                     + snapshot.rtLocalOnlyCount;

    std::ostringstream json;
    json << "{\n";
    json << "  \"artifact\": \"payload_tier_report.json\",\n";
    json << "  \"schema\": \"payload_tier_report_v1\",\n";
    json << "  \"status\": \"" << status << "\",\n";
    json << "  \"provenance\": \"runtime\",\n";
    json << "  \"runId\": \"";
    appendEscaped (json, input.runId);
    json << "\",\n";
    json << "  \"processToken\": \"";
    appendEscaped (json, input.processToken);
    json << "\",\n";
    json << "  \"generatedAtNs\": " << input.generatedAtNs << ",\n";
    json << "  \"clockDomain\": \"unix-epoch-ns\",\n";   // ★ P1-A
    json << "  \"transitionObserved\": " << (snapshot.transitionObserved ? "true" : "false") << ",\n";
    json << "  \"topologyPublishCount\": " << snapshot.publishedObservations << ",\n";
    json << "  \"measurementComplete\": " << (measurementComplete ? "true" : "false") << ",\n";
    json << "  \"reason\": \"" << reason << "\",\n";

    json << "  \"families\": [\n";
    bool firstFamily = true;
    for (std::size_t i = 0; i < kPayloadTierFamilyCount; ++i)
    {
        if (snapshot.familyObservations[i] == 0u)
            continue;

        if (! firstFamily)
            json << ",\n";

        json << "    {\"name\": \"" << payloadTierFamilyName (static_cast<PayloadTierFamily> (i))
             << "\", \"tier\": \""
             << payloadTierName (payloadTierFromValue (snapshot.familyTiers[i]))
             << "\", \"observations\": " << snapshot.familyObservations[i] << "}";
        firstFamily = false;
    }

    if (! firstFamily)
        json << "\n";

    json << "  ],\n";

    json << "  \"familyObservations\": {\n";
    json << "    \"activeNode\": "
         << snapshot.familyObservations[static_cast<std::size_t> (PayloadTierFamily::ActiveNode)] << ",\n";
    json << "    \"fadingNode\": "
         << snapshot.familyObservations[static_cast<std::size_t> (PayloadTierFamily::FadingNode)] << ",\n";
    json << "    \"transitionNext\": "
         << snapshot.familyObservations[static_cast<std::size_t> (PayloadTierFamily::TransitionNext)] << ",\n";
    json << "    \"fadingAndTransitionNextShareRuntimeUuid\": "
         << (snapshot.fadingAndTransitionNextShareRuntimeUuid ? "true" : "false") << "\n";
    json << "  },\n";

    json << "  \"aggregateValidation\": {\n";
    json << "    \"descriptorCount\": " << snapshot.descriptorCount << ",\n";
    json << "    \"evaluated\": " << snapshot.evaluated << ",\n";
    json << "    \"notEvaluated\": " << snapshot.notEvaluated << ",\n";
    json << "    \"accepted\": " << snapshot.accepted << ",\n";
    json << "    \"rejected\": " << snapshot.rejected << ",\n";
    json << "    \"skippedEmptyTopology\": " << snapshot.skippedEmptyTopology << ",\n";
    json << "    \"rejectedInvalidTier\": "
         << snapshot.rejectedByReason[0] << ",\n";
    json << "    \"rejectedForbiddenTier\": "
         << snapshot.rejectedByReason[1] << ",\n";
    json << "    \"rejectedRtLocalLeak\": "
         << snapshot.rejectedByReason[2] << ",\n";
    json << "    \"rejectedExternalPinnedWithoutLifetime\": "
         << snapshot.rejectedByReason[3] << ",\n";
    json << "    \"rejectedInlineImmutableWithExternalResource\": "
         << snapshot.rejectedByReason[4] << "\n";
    json << "  },\n";

    json << "  \"nodeTierScan\": {\n";
    json << "    \"nodeCount\": " << snapshot.nodeCount << ",\n";
    json << "    \"rtLocalOnlyCount\": " << snapshot.rtLocalOnlyCount << ",\n";
    json << "    \"forbiddenCount\": " << snapshot.forbiddenCount << ",\n";
    json << "    \"invalidCount\": " << snapshot.invalidCount << ",\n";
    json << "    \"externalPinnedCount\": " << snapshot.externalPinnedCount << "\n";
    json << "  },\n";

    json << "  \"historyOverflowCount\": " << snapshot.historyOverflow << ",\n";
    json << "  \"historyRetained\": " << snapshot.historyRetained << ",\n";
    json << "  \"violations\": " << violations << ",\n";
    json << "  \"rtLocalLeaks\": " << rtLocalLeaks << "\n";
    json << "}\n";

    return json.str();
}

bool writePayloadTierReportAtomic (const std::filesystem::path& path, std::string_view json)
{
    // 失敗時は temp と既存 artifact の両方を消す。前回 run の値や今回 run の古い値を
    // 「今回の実測」として残さない（manifest の measured 判定を fail-closed に保つ）。
    const auto fail = [&path]() noexcept
    {
        std::error_code ignored;
        std::filesystem::remove (tmpPathFor (path), ignored);
        std::filesystem::remove (path, ignored);
        return false;
    };

    std::error_code ec;
    if (! path.parent_path().empty())
        std::filesystem::create_directories (path.parent_path(), ec);

    const auto tmpPath = tmpPathFor (path);

    {
        std::ofstream file (tmpPath, std::ios::binary | std::ios::trunc);
        if (! file.is_open())
            return fail();

        file.write (json.data(), static_cast<std::streamsize> (json.size()));
        file.flush();
        const bool ok = file.good();
        file.close();

        if (! ok || file.fail())
            return fail();
    }

    {
        std::error_code sizeEc;
        const auto written = std::filesystem::file_size (tmpPath, sizeEc);
        if (sizeEc || written != static_cast<std::uintmax_t> (json.size()))
            return fail();
    }

    std::filesystem::rename (tmpPath, path, ec);
    if (ec)
        return fail();

    return true;
}

} // namespace convo::isr
