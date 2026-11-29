// PayloadTierEvidenceTests.cpp
// ★ 段階4: payload_tier_report.json の実測 producer 契約（P1〜P10）。
//
// 実行: AudioEngineHarness.exe --payload-tier-evidence
//   エンジン・スレッド・デバイスを起動しない軽量テスト。recorder はローカルに作り、
//   engine 統合（P9）だけ実 AudioEngine を使う。
//
// この test は「集計の保存則」「family role の観測」「未測定の扱い」「producer 所有の出力」を
//   分けて検査する。実測できていない状態を 0 値の合格にしない。

#include "audioengine/ISRDebugRuntime.h"
#include "audioengine/ISRPayloadTierEvidence.h"
#include "audioengine/ISRRuntimePublicationCoordinator.h"
#include "AudioEngineHarness.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>

namespace {

using convo::isr::PayloadTier;
using convo::isr::PayloadTierAggregateObservation;
using convo::isr::PayloadTierEvidenceRecorder;
using convo::isr::PayloadTierFamily;
using convo::isr::PayloadTierPublishedObservation;
using convo::isr::PayloadTierReportInput;

int gChecks = 0;
int gFailures = 0;

void check (bool ok, const char* id, const std::string& detail = {})
{
    ++gChecks;

    if (ok)
    {
        std::printf ("[P] PASS %s%s%s\n", id, detail.empty() ? "" : " ", detail.c_str());
    }
    else
    {
        ++gFailures;
        std::printf ("[P] FAIL %s%s%s\n", id, detail.empty() ? "" : " ", detail.c_str());
    }

    std::fflush (stdout);
}

std::string readText (const std::filesystem::path& path)
{
    std::ifstream in (path, std::ios::binary);
    if (! in.is_open())
        return {};

    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

bool writeText (const std::filesystem::path& path, const std::string& text)
{
    std::error_code ec;
    std::filesystem::create_directories (path.parent_path(), ec);

    std::ofstream out (path, std::ios::binary | std::ios::trunc);
    if (! out.is_open())
        return false;

    out << text;
    return out.good();
}

std::string tokenAfterKey (const std::string& json, std::size_t keyPos)
{
    const auto colon = json.find (':', keyPos);
    if (colon == std::string::npos)
        return {};

    std::size_t pos = colon + 1u;
    while (pos < json.size() && std::isspace (static_cast<unsigned char> (json[pos])) != 0)
        ++pos;

    if (pos >= json.size())
        return {};

    if (json[pos] == '"')
    {
        const auto end = json.find ('"', pos + 1u);
        if (end == std::string::npos)
            return {};

        return json.substr (pos + 1u, end - pos - 1u);
    }

    const auto end = json.find_first_of (",}\n\r", pos);
    return json.substr (pos, (end == std::string::npos ? json.size() : end) - pos);
}

std::string jsonString (const std::string& json, const std::string& key)
{
    const auto pos = json.find ("\"" + key + "\"");
    return pos == std::string::npos ? std::string {} : tokenAfterKey (json, pos);
}

long long jsonInt (const std::string& json, const std::string& key)
{
    const auto token = jsonString (json, key);
    if (token.empty())
        return -1;

    try
    {
        return std::stoll (token);
    }
    catch (...)
    {
        return -1;
    }
}

bool containsKey (const std::string& json, const std::string& key)
{
    return json.find ("\"" + key + "\"") != std::string::npos;
}

struct TempDir
{
    explicit TempDir (const char* name)
    {
        std::error_code ec;
        static std::atomic<int> counter { 0 };
        path = std::filesystem::temp_directory_path()
               / ("convopeq-payload-"
                  + std::to_string (static_cast<long long> (
                        std::chrono::steady_clock::now().time_since_epoch().count() % 1000000))
                  + "-" + name + "-"
                  + std::to_string (counter.fetch_add (1, std::memory_order_relaxed)));
        std::filesystem::remove_all (path, ec);
        std::filesystem::create_directories (path, ec);
    }

    ~TempDir()
    {
        std::error_code ec;
        std::filesystem::remove_all (path, ec);
    }

    TempDir (const TempDir&) = delete;
    TempDir& operator= (const TempDir&) = delete;

    std::filesystem::path path;
};

struct ScopedEnvVar
{
    ScopedEnvVar (const char* nameIn, const char* value) : name (nameIn)
    {
        if (const char* current = std::getenv (name.c_str()); current != nullptr)
        {
            hadPrevious = true;
            previous = current;
        }

        _putenv_s (name.c_str(), value != nullptr ? value : "");
    }

    ~ScopedEnvVar()
    {
        _putenv_s (name.c_str(), hadPrevious ? previous.c_str() : "");
    }

    ScopedEnvVar (const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator= (const ScopedEnvVar&) = delete;

    std::string name;
    std::string previous;
    bool hadPrevious = false;
};

struct ScopedForceEvidence
{
    explicit ScopedForceEvidence (bool enabled)
        : previous (convo::isr::isForceEvidenceEmission())
    {
        convo::isr::setForceEvidenceEmission (enabled);
    }

    ~ScopedForceEvidence()
    {
        convo::isr::setForceEvidenceEmission (previous);
    }

    ScopedForceEvidence (const ScopedForceEvidence&) = delete;
    ScopedForceEvidence& operator= (const ScopedForceEvidence&) = delete;

    bool previous = false;
};

std::unique_ptr<RuntimeState> makeWorld (std::uint64_t activeUuid,
                                         std::uint64_t fadingUuid,
                                         std::uint64_t generation,
                                         std::uint64_t sequenceId)
{
    auto world = RuntimeState::createForTest();
    world->topology.runtimeUuid = activeUuid;
    world->topology.fadingRuntimeUuid = fadingUuid;
    world->generation = generation;
    world->publication.sequenceId = sequenceId;
    world->metadata.publicationSequence = sequenceId;
    return world;
}

// precheckPublishDetailed の判定材料（構造は ISRSemanticValidationTests と同じ）。
convo::isr::PayloadClosureDescriptor makeValidClosure()
{
    convo::isr::PayloadClosureDescriptor closure {};
    closure.closureId = 1;
    closure.nodes.push_back (convo::isr::ClosureNodeRef {
        1u,
        static_cast<std::uint32_t> (PayloadTier::InlineImmutable),
        1u, 1u, 1u, 1u, 1u, 1u, 1u
    });
    return closure;
}

convo::isr::TieredPayloadDescriptor makeTierDescriptor (PayloadTier tier)
{
    convo::isr::TieredPayloadDescriptor descriptor {};
    descriptor.tier = tier;
    descriptor.requiresRT = false;
    descriptor.hasExternalResource = false;
    descriptor.pinnedLifetime = true;
    return descriptor;
}

PayloadTierAggregateObservation makeAggregate (bool allowed, convo::isr::TierRejectReason reason)
{
    PayloadTierAggregateObservation observation;
    observation.descriptorBuilt = true;
    observation.closureValidated = true;
    observation.closureValid = true;
    observation.tierEvaluated = true;
    observation.tierRejectReason = reason;
    observation.allowed = allowed;
    return observation;
}

PayloadTierPublishedObservation makePublishedActive (PayloadTier tier = PayloadTier::InlineImmutable)
{
    PayloadTierPublishedObservation observation;
    observation.hasActive = true;
    observation.nodeCount = 1;
    observation.activeTier = tier;

    if (tier == PayloadTier::Forbidden)
        observation.forbiddenCount = 1;
    else if (tier == PayloadTier::RTLocalOnly)
        observation.rtLocalOnlyCount = 1;
    else if (tier == PayloadTier::Invalid)
        observation.invalidCount = 1;
    else if (tier == PayloadTier::ExternalPinned)
        observation.externalPinnedCount = 1;

    return observation;
}

PayloadTierPublishedObservation makePublishedTransition()
{
    PayloadTierPublishedObservation observation;
    observation.hasActive = true;
    observation.hasFading = true;
    observation.hasTransitionNext = true;
    observation.fadingAndTransitionNextShareRuntimeUuid = true;
    observation.nodeCount = 3;
    observation.activeTier = PayloadTier::InlineImmutable;
    observation.fadingTier = PayloadTier::ImmutableShared;
    observation.transitionNextTier = PayloadTier::ImmutableShared;
    return observation;
}

PayloadTierReportInput makeInput (const PayloadTierEvidenceRecorder& recorder)
{
    PayloadTierReportInput input;
    input.snapshot = recorder.snapshot();
    input.runId = "payload-tier-tests";
    input.processToken = convo::isr::evidenceProcessToken();
    input.generatedAtNs = convo::isr::evidenceWallClockNs();
    return input;
}

// ── P1: aggregate の保存則（空トポロジと closure 不正を tier 違反にしない） ─────────
void testP1AggregateAccounting()
{
    PayloadTierEvidenceRecorder recorder;

    const auto empty = recorder.snapshot();
    check (empty.precheckCalls == 0u && empty.publishedObservations == 0u,
           "P1 fresh recorder is empty");

    PayloadTierAggregateObservation noTopology;
    noTopology.emptyTopology = true;
    recorder.recordAggregate (noTopology);
    recorder.recordAggregate (noTopology);

    PayloadTierAggregateObservation invalidClosure;
    invalidClosure.descriptorBuilt = true;
    invalidClosure.closureValidated = true;
    invalidClosure.closureValid = false;
    invalidClosure.tierEvaluated = false;
    invalidClosure.allowed = false;
    recorder.recordAggregate (invalidClosure);

    recorder.recordAggregate (makeAggregate (true, convo::isr::TierRejectReason::None));

    const auto snapshot = recorder.snapshot();
    check (snapshot.precheckCalls == 4u, "P1 precheck calls counted");
    check (snapshot.skippedEmptyTopology == 2u, "P1 empty topology is separate");
    check (snapshot.descriptorCount == 2u, "P1 descriptors counted");
    check (snapshot.notEvaluated == 1u, "P1 closure-invalid is notEvaluated");
    check (snapshot.evaluated == 1u, "P1 tier evaluation counted");
    check (snapshot.accepted == 1u, "P1 acceptance counted");
    check (snapshot.rejected == 0u, "P1 closure-invalid is not a tier rejection");
    check (snapshot.notEvaluated != snapshot.skippedEmptyTopology,
           "P1 empty topology is not mixed into notEvaluated");
    check (convo::isr::payloadTierEvidenceCountersConsistent (snapshot),
           "P1 aggregate accounting is closed");
}

// ── P2: 拒否理由の内訳と計数式（violations / rtLocalLeaks） ─────────────────────
void testP2RejectReasons()
{
    PayloadTierEvidenceRecorder recorder;

    recorder.recordAggregate (makeAggregate (false, convo::isr::TierRejectReason::InvalidTier));
    recorder.recordAggregate (makeAggregate (false, convo::isr::TierRejectReason::ForbiddenTier));
    recorder.recordAggregate (makeAggregate (false, convo::isr::TierRejectReason::RTLocalLeak));
    recorder.recordAggregate (makeAggregate (false, convo::isr::TierRejectReason::ExternalPinnedWithoutLifetime));
    recorder.recordAggregate (makeAggregate (false, convo::isr::TierRejectReason::InlineImmutableWithExternalResource));

    const auto rejectedSnapshot = recorder.snapshot();
    check (rejectedSnapshot.rejected == 5u, "P2 five rejections counted");
    check (rejectedSnapshot.evaluated == 5u, "P2 rejections are evaluated");
    check (rejectedSnapshot.rejectedByReason[0] == 1u && rejectedSnapshot.rejectedByReason[1] == 1u
               && rejectedSnapshot.rejectedByReason[2] == 1u && rejectedSnapshot.rejectedByReason[3] == 1u
               && rejectedSnapshot.rejectedByReason[4] == 1u,
           "P2 each reject reason counted once");
    check (convo::isr::payloadTierEvidenceCountersConsistent (rejectedSnapshot),
           "P2 reject accounting is closed");

    // 公開 closure に RTLocalOnly が 1 node あると、rtLocalLeaks は
    //   rejectedRtLocalLeak(1) + nodeTierScan.rtLocalOnlyCount(1) = 2 になる。
    recorder.recordPublishedClosure (makePublishedActive (PayloadTier::RTLocalOnly));

    const auto report = convo::isr::buildPayloadTierReportJson (makeInput (recorder));
    check (jsonInt (report, "rtLocalLeaks") == 2,
           "P2 rtLocalLeaks = rejectedRtLocalLeak + nodeTierScan.rtLocalOnlyCount",
           std::to_string (jsonInt (report, "rtLocalLeaks")));
    check (jsonInt (report, "violations") == 6,
           "P2 violations = rejected + forbidden + invalid + rtLocalOnly",
           std::to_string (jsonInt (report, "violations")));
    check (jsonInt (report, "nodeCount") == 1, "P2 node scan counted");
}

// ── P3: family role の観測（active / transition、二重計上なし） ──────────────────
void testP3FamiliesAndNodes()
{
    PayloadTierEvidenceRecorder recorder;

    recorder.recordPublishedClosure (makePublishedActive());
    recorder.recordPublishedClosure (makePublishedTransition());

    const auto snapshot = recorder.snapshot();
    check (snapshot.publishedObservations == 2u, "P3 two topology publishes counted");
    check (snapshot.familyObservations[static_cast<std::size_t> (PayloadTierFamily::ActiveNode)] == 2u,
           "P3 activeNode counts publishes, not nodes");
    check (snapshot.familyObservations[static_cast<std::size_t> (PayloadTierFamily::FadingNode)] == 1u,
           "P3 fadingNode observed once");
    check (snapshot.familyObservations[static_cast<std::size_t> (PayloadTierFamily::TransitionNext)] == 1u,
           "P3 transitionNext observed once");
    check (snapshot.nodeCount == 4u, "P3 node count is the sum of roles");
    check (snapshot.transitionObserved, "P3 transition flag set");
    check (snapshot.fadingAndTransitionNextShareRuntimeUuid,
           "P3 fading/transition share the runtime uuid");
    check (snapshot.familyTiers[static_cast<std::size_t> (PayloadTierFamily::ActiveNode)]
               == static_cast<std::uint32_t> (PayloadTier::InlineImmutable),
           "P3 active tier is InlineImmutable");
    check (snapshot.familyTiers[static_cast<std::size_t> (PayloadTierFamily::TransitionNext)]
               == static_cast<std::uint32_t> (PayloadTier::ImmutableShared),
           "P3 transition tier is ImmutableShared");
    check (convo::isr::payloadTierEvidenceCountersConsistent (snapshot),
           "P3 family accounting is closed");

    const auto report = convo::isr::buildPayloadTierReportJson (makeInput (recorder));
    check (jsonString (report, "status") == "generated", "P3 measured report is generated");
    check (report.find ("\"name\": \"activeNode\"") != std::string::npos
               && report.find ("\"name\": \"fadingNode\"") != std::string::npos
               && report.find ("\"name\": \"transitionNext\"") != std::string::npos,
           "P3 three families are written");
    check (jsonInt (report, "observations") == 2,
           "P3 family observations are the publish counts");
}

// ── P4: topology 0 件は not_measured（0 値の合格にしない） ───────────────────────
void testP4NotMeasured()
{
    PayloadTierEvidenceRecorder recorder;

    PayloadTierAggregateObservation noTopology;
    noTopology.emptyTopology = true;
    recorder.recordAggregate (noTopology);

    const auto report = convo::isr::buildPayloadTierReportJson (makeInput (recorder));
    check (jsonString (report, "status") == "not_measured", "P4 zero topology is not_measured");
    check (jsonString (report, "reason") == "no_topology_published", "P4 reason is explicit");
    check (jsonString (report, "measurementComplete") == "false",
           "P4 incomplete measurement is explicit");
    check (jsonInt (report, "topologyPublishCount") == 0, "P4 publish count is zero");
    check (report.find ("\"name\":") == std::string::npos, "P4 no family is invented");
    check (jsonString (report, "provenance") == "runtime", "P4 provenance stays runtime");
    check (report.find ("\"status\": \"generated\"") == std::string::npos,
           "P4 zero topology is never generated");
}

// ── P5: 不完全は fail-closed（観測失敗・不変条件破綻・role 未解決） ──────────────
void testP5Completeness()
{
    // (a) role が解決できない観測は失敗として数える。
    {
        PayloadTierEvidenceRecorder recorder;
        PayloadTierPublishedObservation broken = makePublishedTransition();
        broken.rolesResolved = false;
        recorder.recordPublishedClosure (broken);

        const auto snapshot = recorder.snapshot();
        check (snapshot.observationFailures == 1u, "P5 unresolved roles are an observation failure");
        check (! convo::isr::payloadTierEvidenceCountersConsistent (snapshot),
               "P5 unresolved roles break completeness");

        const auto report = convo::isr::buildPayloadTierReportJson (makeInput (recorder));
        check (jsonString (report, "status") == "not_measured", "P5 failure is not_measured");
        check (jsonString (report, "reason") == "observation_incomplete",
               "P5 reason names incompleteness");
        check (jsonString (report, "measurementComplete") == "false", "P5 completeness is false");
    }

    // (b) 同じ role に異なる tier を観測したら不整合。
    {
        PayloadTierEvidenceRecorder recorder;
        recorder.recordPublishedClosure (makePublishedActive());
        recorder.recordPublishedClosure (makePublishedActive (PayloadTier::ImmutableShared));

        const auto snapshot = recorder.snapshot();
        check (snapshot.familyTierConflicts == 1u, "P5 tier conflict is counted");
        check (! convo::isr::payloadTierEvidenceCountersConsistent (snapshot),
               "P5 tier conflict breaks completeness");
    }

    // (c) descriptor を作ったのに評価も空トポロジも数えていない記録は保存則を破る。
    {
        PayloadTierEvidenceRecorder recorder;
        PayloadTierAggregateObservation malformed;
        malformed.descriptorBuilt = false;
        malformed.emptyTopology = false;
        recorder.recordAggregate (malformed);

        const auto snapshot = recorder.snapshot();
        check (snapshot.precheckCalls == 1u && snapshot.descriptorCount == 0u
                   && snapshot.skippedEmptyTopology == 0u,
               "P5 malformed record leaves the accounting open");
        check (! convo::isr::payloadTierEvidenceCountersConsistent (snapshot),
               "P5 open accounting is detected");
    }

    // (d) node 数と role 数の不一致は nodeCount の保存則を破る。
    {
        PayloadTierEvidenceRecorder recorder;
        PayloadTierPublishedObservation extra = makePublishedActive();
        extra.nodeCount = 2;   // role は active だけなのに node が 2 つ
        recorder.recordPublishedClosure (extra);

        const auto snapshot = recorder.snapshot();
        check (! convo::isr::payloadTierEvidenceCountersConsistent (snapshot),
               "P5 node/role mismatch breaks completeness");
    }
}

// ── P6: 履歴リングの飽和は累積カウンタを失わせない ──────────────────────────────
void testP6HistoryOverflow()
{
    PayloadTierEvidenceRecorder recorder;

    constexpr std::uint64_t kPublishes = convo::isr::kPayloadTierHistoryCapacity + 88u;
    for (std::uint64_t i = 0; i < kPublishes; ++i)
        recorder.recordPublishedClosure (makePublishedActive());

    const auto snapshot = recorder.snapshot();
    check (snapshot.publishedObservations == kPublishes, "P6 counters survive ring saturation");
    check (snapshot.familyObservations[static_cast<std::size_t> (PayloadTierFamily::ActiveNode)]
               == kPublishes,
           "P6 family counter survives ring saturation");
    check (snapshot.historyRetained == convo::isr::kPayloadTierHistoryCapacity,
           "P6 history stops at capacity");
    check (snapshot.historyOverflow == 88u, "P6 overflow is counted");
    check (convo::isr::payloadTierEvidenceCountersConsistent (snapshot),
           "P6 overflow does not break completeness");

    const auto report = convo::isr::buildPayloadTierReportJson (makeInput (recorder));
    check (jsonString (report, "status") == "generated",
           "P6 overflow alone does not make the report unmeasured");
    check (jsonString (report, "measurementComplete") == "true",
           "P6 completeness is kept");
    check (jsonInt (report, "historyOverflowCount") == 88, "P6 overflow is reported");
    check (jsonInt (report, "violations") == 0, "P6 overflow is not a violation");
}

// ── P7: report 契約（旧 family を出さない・必須フィールドが揃う） ─────────────────
void testP7JsonContract()
{
    PayloadTierEvidenceRecorder recorder;
    recorder.recordAggregate (makeAggregate (true, convo::isr::TierRejectReason::None));

    PayloadTierAggregateObservation noTopology;
    noTopology.emptyTopology = true;
    recorder.recordAggregate (noTopology);

    recorder.recordPublishedClosure (makePublishedActive());

    const auto report = convo::isr::buildPayloadTierReportJson (makeInput (recorder));

    check (jsonString (report, "schema") == "payload_tier_report_v1", "P7 schema v1");
    check (jsonString (report, "artifact") == "payload_tier_report.json", "P7 artifact name");
    check (report.find ("\"retireSlot\"") == std::string::npos, "P7 retireSlot is not emitted");
    check (report.find ("\"MutableAuthority\"") == std::string::npos,
           "P7 MutableAuthority is not emitted");

    for (const char* key : { "runId", "processToken", "generatedAtNs", "transitionObserved",
                             "topologyPublishCount", "measurementComplete", "reason", "families",
                             "familyObservations", "aggregateValidation", "nodeTierScan",
                             "historyOverflowCount", "violations", "rtLocalLeaks" })
    {
        check (containsKey (report, key), "P7 required field present", key);
    }

    check (jsonString (report, "runId") == "payload-tier-tests", "P7 runId is echoed");
    check (! jsonString (report, "processToken").empty(), "P7 processToken is written");
    check (jsonInt (report, "generatedAtNs") > 0, "P7 generatedAtNs is positive");

    check (jsonInt (report, "descriptorCount") == 1, "P7 descriptorCount counted");
    check (jsonInt (report, "evaluated") == 1, "P7 evaluated counted");
    check (jsonInt (report, "notEvaluated") == 0, "P7 notEvaluated counted");
    check (jsonInt (report, "accepted") == 1, "P7 accepted counted");
    check (jsonInt (report, "rejected") == 0, "P7 rejected counted");
    check (jsonInt (report, "skippedEmptyTopology") == 1, "P7 empty topology counted separately");
    check (jsonInt (report, "rejectedInvalidTier") == 0
               && jsonInt (report, "rejectedForbiddenTier") == 0
               && jsonInt (report, "rejectedRtLocalLeak") == 0
               && jsonInt (report, "rejectedExternalPinnedWithoutLifetime") == 0
               && jsonInt (report, "rejectedInlineImmutableWithExternalResource") == 0,
           "P7 reject reason counters are present");
    check (jsonInt (report, "descriptorCount") == jsonInt (report, "evaluated") + jsonInt (report, "notEvaluated"),
           "P7 descriptorCount invariant");
    check (jsonInt (report, "evaluated") == jsonInt (report, "accepted") + jsonInt (report, "rejected"),
           "P7 evaluated invariant");
    check (jsonInt (report, "rtLocalLeaks") == 0 && jsonInt (report, "violations") == 0,
           "P7 clean counters produce no violation");
}

// ── P8: atomic write（上書き・失敗時に stale を残さない） ────────────────────────
void testP8AtomicWrite()
{
    TempDir dir ("p8");
    const auto path = dir.path / "payload_tier_report.json";

    check (convo::isr::writePayloadTierReportAtomic (path, "{\"a\":1}\n"), "P8 first write succeeds");
    check (readText (path) == "{\"a\":1}\n", "P8 content is written");

    check (convo::isr::writePayloadTierReportAtomic (path, "{\"a\":2}\n"), "P8 overwrite succeeds");
    check (readText (path) == "{\"a\":2}\n", "P8 overwrite replaces the content");

    // 既存 target をディレクトリで塞ぐと rename が失敗する。失敗時は既存 artifact も消す。
    const auto blocked = dir.path / "blocked" / "payload_tier_report.json";
    std::error_code ec;
    std::filesystem::create_directories (blocked, ec);
    check (! convo::isr::writePayloadTierReportAtomic (blocked, "{\"b\":1}\n"),
           "P8 blocked target is not success");
    check (! std::filesystem::exists (blocked, ec), "P8 blocked target leaves nothing");

    // 親がファイルのときは temp も作れない。
    const auto blocker = dir.path / "not-a-dir";
    check (writeText (blocker, "x"), "P8 blocker written");
    check (! convo::isr::writePayloadTierReportAtomic (blocker / "x.json", "{\"c\":1}\n"),
           "P8 missing parent is not success");
}

// ── P9: engine 統合（観測 → teardown で report → manifest の measured） ──────────
void testP9EngineIntegration()
{
    TempDir root ("p9");

    std::uint64_t engineId = 0;
    {
        AudioEngineHarness harness;
        auto& engine = harness.engine();
        engineId = engine.evidenceEngineInstanceId();
        engine.resetPayloadTierEvidenceForTest();

        const bool rootAccepted =
            engine.setEvidenceRootForTest (root.path, std::chrono::milliseconds (5000));
        check (rootAccepted, "P9 engine accepted the evidence root");

        // (a) 空トポロジの precheck は descriptor を作らない（記録されるときだけ skip）。
        {
            auto empty = makeWorld (0u, 0u, 1u, 1u);
            (void) engine.runPrecheckForTest (*empty);

            const auto snapshot = engine.payloadTierEvidenceSnapshotForTest();
            check (snapshot.precheckCalls == snapshot.descriptorCount + snapshot.skippedEmptyTopology,
                   "P9 aggregate accounting stays closed after an empty topology precheck");
            check (snapshot.descriptorCount == 0u,
                   "P9 empty topology builds no descriptor");
        }

        // (b) トポロジ付き precheck。
        {
            auto active = makeWorld (7u, 0u, 2u, 2u);
            (void) engine.runPrecheckForTest (*active);

            const auto snapshot = engine.payloadTierEvidenceSnapshotForTest();
            check (snapshot.precheckCalls == snapshot.descriptorCount + snapshot.skippedEmptyTopology,
                   "P9 aggregate accounting stays closed after an active precheck");
        }

        // (c) publish 成功後の観測（active のみ）。
        {
            auto world = makeWorld (7u, 0u, 3u, 3u);
            engine.noteWorldForTest (*world);

            const auto snapshot = engine.payloadTierEvidenceSnapshotForTest();
            check (snapshot.publishedObservations == 1u, "P9 active publish observed");
            check (snapshot.familyObservations[static_cast<std::size_t> (PayloadTierFamily::ActiveNode)] == 1u,
                   "P9 activeNode observed from the real descriptor");
            check (snapshot.nodeCount == 1u, "P9 node scan counted the descriptor node");
            check (snapshot.familyTiers[static_cast<std::size_t> (PayloadTierFamily::ActiveNode)]
                       == static_cast<std::uint32_t> (PayloadTier::InlineImmutable),
                   "P9 active tier read from the descriptor");
            check (convo::isr::payloadTierEvidenceCountersConsistent (snapshot),
                   "P9 engine accounting is closed");
        }

        // (d) transition ありの publish。
        {
            auto world = makeWorld (7u, 8u, 4u, 4u);
            engine.noteWorldForTest (*world);

            const auto snapshot = engine.payloadTierEvidenceSnapshotForTest();
            check (snapshot.publishedObservations == 2u, "P9 transition publish observed");
            check (snapshot.familyObservations[static_cast<std::size_t> (PayloadTierFamily::FadingNode)] == 1u
                       && snapshot.familyObservations[static_cast<std::size_t> (PayloadTierFamily::TransitionNext)] == 1u,
                   "P9 fading/transition observed");
            check (snapshot.transitionObserved, "P9 transition flag is set");
            check (snapshot.nodeCount == 4u, "P9 node count accumulates");
        }
    }

    check (engineId != 0, "P9 engine has an instance id");

    std::error_code ec;
    const auto reportPath = root.path / "payload_tier_report.json";
    check (std::filesystem::exists (reportPath, ec), "P9 teardown wrote the report");

    const auto report = readText (reportPath);
    check (jsonString (report, "status") == "generated", "P9 teardown report is generated");
    check (jsonString (report, "measurementComplete") == "true", "P9 teardown report is complete");
    check (jsonInt (report, "topologyPublishCount") == 2, "P9 publish count in the report");
    check (jsonString (report, "transitionObserved") == "true", "P9 transition flag in the report");
    check (jsonInt (report, "violations") == 0 && jsonInt (report, "rtLocalLeaks") == 0,
           "P9 clean run reports no violation");
    check (report.find ("\"retireSlot\"") == std::string::npos
               && report.find ("\"MutableAuthority\"") == std::string::npos,
           "P9 report has no obsolete family");

    const auto manifest = readText (root.path / "evidence_manifest.json");
    const auto detailPos = manifest.find ("{\"name\":\"payload_tier_report.json\"");
    const auto detail = detailPos == std::string::npos ? std::string {}
                                                       : manifest.substr (detailPos, 260);
    check (! detail.empty(), "P9 manifest lists the payload report");
    check (detail.find ("\"measured\":true") != std::string::npos,
           "P9 manifest measures the producer-owned report", detail);
    check (detail.find ("\"source\":\"runtime\"") != std::string::npos,
           "P9 manifest source is runtime");
}

// ── P10: 出力ポリシー（Release 通常経路では書かない） ───────────────────────────
void testP10EmissionPolicy()
{
    check (! convo::isr::isEvidenceEmissionEnabledForMode ("Release", false),
           "P10 Release without force does not emit evidence");
    check (convo::isr::isEvidenceEmissionEnabledForMode ("Release", true),
           "P10 Release with force emits evidence");
    check (convo::isr::isEvidenceEmissionEnabledForMode ("CI", false),
           "P10 CI emits evidence");

    // force 無効かつ現在のモードが証跡無効なら、teardown でも report を書かない。
    TempDir root ("p10");

    ScopedForceEvidence forcedOff (false);
    const bool enabledNow = convo::isr::isEvidenceEmissionEnabledNow();

    {
        AudioEngineHarness harness;
        auto& engine = harness.engine();
        check (engine.setEvidenceRootForTest (root.path, std::chrono::milliseconds (5000)),
               "P10 engine accepted the evidence root");
    }

    std::error_code ec;
    const bool exists = std::filesystem::exists (root.path / "payload_tier_report.json", ec);

    if (enabledNow)
    {
        check (exists, "P10 evidence-enabled build writes the report");
    }
    else
    {
        check (! exists, "P10 Release normal path writes no report");
    }
}

} // namespace

// PublishPipelineIntegrationTests.cpp の main から呼ばれる。
int runPayloadTierEvidenceTests()
{
    std::printf ("[P] payload tier evidence producer tests (stage 4)\n");
    std::fflush (stdout);

    // runId を固定し、manifest と report の runId 一致を検査できるようにする。
    ScopedEnvVar runId ("CONVO_ISR_RUNTIME_RUN_ID", "payload-tier-tests");

    // 証跡は Release では既定で無効なので、契約テストは強制証跡モードで行う。
    // 通常 Release の無書込みは P10 が述語と実測で確認する。
    ScopedForceEvidence forceEvidence (true);

    testP1AggregateAccounting();
    testP2RejectReasons();
    testP3FamiliesAndNodes();
    testP4NotMeasured();
    testP5Completeness();
    testP6HistoryOverflow();
    testP7JsonContract();
    testP8AtomicWrite();
    testP9EngineIntegration();
    testP10EmissionPolicy();

    std::printf ("[P] checks=%d failures=%d\n", gChecks, gFailures);
    std::fflush (stdout);

    return gFailures == 0 ? 0 : 1;
}
