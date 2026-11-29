#include "ISREvidenceExporter.h"
#include "ISRClosureArtifactStore.h"
#include "ISRSealedObject.h"
#include "ISREvidenceRunIdentity.h"   // ★ 段階3修正: processToken / runId の同一性判定
#include "AtomicAccess.h"             // ★ 段階3修正: 最終 manifest フラグ（atomic dot-call 回避）

#include <array>
#include <atomic>
#include <map>
#include <mutex>
#include <optional>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace convo::isr {

std::filesystem::path artifactRoot()
{
    return std::filesystem::current_path() / "evidence";
}

namespace {

// R3: escapeJson の前方宣言（定義は匿名名前空間末尾）
std::string escapeJson(std::string_view s);

// ★ B-11 A-1: assessArtifact から使う JSON フィールド抽出（定義は匿名名前空間末尾）。
std::string jsonFieldToken(std::string_view json, std::string_view key);

bool writeTextFile(const std::filesystem::path& path, std::string_view content)
{
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);

    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file.is_open())
        return false;

    file << content;
    return file.good();
}

// ★ 段階3修正2 (Major 4): manifest の atomic 置換。
//   一時ファイル → サイズ検査 → rename（MSVC は MoveFileExW(REPLACE_EXISTING)）。
//   失敗時は一時ファイルと既存 target の両方を消す（古い manifest を「今回の成功」に
//   見せない）。成功判定は置換後のファイルサイズ一致まで含める。
bool writeTextFileAtomic(const std::filesystem::path& path, std::string_view content)
{
    auto tmp = path;
    tmp += ".tmp";

    const auto fail = [&path, &tmp]() noexcept
    {
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        std::filesystem::remove(path, ignored);
        return false;
    };

    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);

    {
        std::ofstream file(tmp, std::ios::binary | std::ios::trunc);
        if (!file.is_open())
            return fail();

        file.write(content.data(), static_cast<std::streamsize>(content.size()));
        file.flush();
        const bool ok = file.good();
        file.close();

        if (!ok || file.fail())
            return fail();
    }

    {
        std::error_code sizeEc;
        const auto written = std::filesystem::file_size(tmp, sizeEc);
        if (sizeEc || written != static_cast<std::uintmax_t>(content.size()))
            return fail();
    }

    std::filesystem::rename(tmp, path, ec);
    if (ec)
        return fail();

    std::error_code finalEc;
    const auto finalSize = std::filesystem::file_size(path, finalEc);
    return !finalEc && finalSize == static_cast<std::uintmax_t>(content.size());
}

std::string readTextFile(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open())
        return {};

    std::ostringstream oss;
    oss << file.rdbuf();
    return oss.str();
}

bool fileExistsAndNonEmpty(const std::filesystem::path& path)
{
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec)
        return false;

    return std::filesystem::file_size(path, ec) > 0 && !ec;
}

std::string buildModeName() noexcept
{
#if defined(NDEBUG)
    return "Release";
#elif defined(JUCE_DEBUG)
    return "Debug";
#else
    return "CI";
#endif
}

std::string proofLevelForBuildMode(const std::string& mode, bool evidenceForced)
{
    // ★ B-11 A-3/A-5: 強制証跡モードでは Release でも実測 artifact を書くため、
    //   その run は full proof として自己申告する。通常の Release は off のまま。
    //   判定材料は呼出側が渡す（エクスポータは DebugRuntime に依存しない）。
    if (evidenceForced) {
        return "full";
    }

    if (mode == "Release") {
        return "off";
    }

    if (mode == "Debug") {
        return "partial";
    }

    return "full";
}

std::string runtimeRunId()
{
    if (const char* envRunId = std::getenv("CONVO_ISR_RUNTIME_RUN_ID"); envRunId != nullptr && envRunId[0] != '\0') {
        return std::string(envRunId);
    }

    return "runtime-local";
}

std::string withRuntimeMetadata(std::string_view rawJson,
                                std::string_view runId,
                                std::uint64_t generatedAtNs,
                                bool authoredByExporter)
{
    std::string json(rawJson);
    if (json.empty()) {
        return json;
    }

    const bool hasProvenance = (json.find("\"provenance\"") != std::string::npos);
    const bool hasRunId = (json.find("\"runId\"") != std::string::npos);
    const bool hasGeneratedAtNs = (json.find("\"generatedAtNs\"") != std::string::npos);
    const bool hasClockDomain = (json.find("\"clockDomain\"") != std::string::npos);
    if (hasProvenance && hasRunId && hasGeneratedAtNs && hasClockDomain) {
        return json;
    }

    const auto lastBrace = json.rfind('}');
    if (lastBrace == std::string::npos) {
        return json;
    }

    std::string metadata;
    if (!hasProvenance) {
        // ★ B-11 A-1: provenance は「誰が測ったか」の主張であり、エクスポータが
        //   既存ファイルへ勝手に付けてはいけない。自分で書いた placeholder だけを
        //   runtime と名乗り、他所から来たファイルは unattributed（＝未測定）にする。
        metadata += authoredByExporter ? ",\"provenance\":\"runtime\""
                                       : ",\"provenance\":\"unattributed\"";
    }
    if (!hasRunId) {
        metadata += ",\"runId\":\"" + escapeJson(runId) + "\"";
    }
    if (!hasGeneratedAtNs) {
        metadata += ",\"generatedAtNs\":";
        metadata += std::to_string(generatedAtNs);
    }
    // ★ Phase 3A (P1-A): generatedAtNs を補ったときだけ clockDomain も補う。
    //   既存 artifact の generatedAtNs は書き換えない（domain 不明の値を epoch と誤認しない）。
    if (!hasGeneratedAtNs && !hasClockDomain) {
        metadata += ",\"clockDomain\":\"";
        metadata += evidenceClockDomainName();
        metadata += "\"";
    }

    if (!metadata.empty()) {
        json.insert(lastBrace, metadata);
    }

    return json;
}

void ensureArtifactRuntimeMetadata(const std::filesystem::path& path,
                                   std::string_view runId,
                                   std::uint64_t generatedAtNs)
{
    const auto existing = readTextFile(path);
    if (existing.empty()) {
        return;
    }

    // ★ B-11 A-1: 既存 artifact には runId / generatedAtNs だけを補う。provenance は
    //   生成主体（各 emitter）が名乗るものなので、ここでは unattributed として残し、
    //   実測判定（assessArtifact）で fail-closed に落とす。
    const auto enriched = withRuntimeMetadata(existing, runId, generatedAtNs, /*authoredByExporter=*/false);
    if (enriched != existing) {
        writeTextFile(path, enriched);
    }
}

// ★ B-11 A-1: artifactDetail[].measured の根拠。
//   「ファイルが存在する」と「実測由来である」を分離し、provenance / status と
//   必須メタデータの有無から判定する。判定に迷う入力はすべて未測定へ倒す（fail-closed）。
struct ArtifactAssessment
{
    bool exists = false;
    bool measured = false;
    std::string provenance = "missing";
    std::string status = "missing";
    std::string reason = "not_written_in_this_run";
};

bool looksLikeJsonObject(std::string_view text)
{
    std::size_t first = 0;
    while (first < text.size() && (text[first] == ' ' || text[first] == '\t'
                                   || text[first] == '\r' || text[first] == '\n'))
        ++first;
    std::size_t last = text.size();
    while (last > first && (text[last - 1] == ' ' || text[last - 1] == '\t'
                            || text[last - 1] == '\r' || text[last - 1] == '\n'))
        --last;
    if (last <= first || text[first] != '{' || text[last - 1] != '}')
        return false;

    // 括弧の対応だけを見る（文字列リテラル内の括弧は数えない）。
    int depth = 0;
    bool inString = false;
    bool escaped = false;
    for (std::size_t i = first; i < last; ++i) {
        const char c = text[i];
        if (inString) {
            if (escaped) { escaped = false; }
            else if (c == '\\') { escaped = true; }
            else if (c == '"') { inString = false; }
            continue;
        }
        if (c == '"') { inString = true; }
        else if (c == '{') { ++depth; }
        else if (c == '}') { if (--depth < 0) return false; }
    }
    return depth == 0 && !inString;
}

bool parsesAsPositiveInteger(std::string_view token)
{
    if (token.empty())
        return false;
    for (char c : token)
        if (c < '0' || c > '9')
            return false;
    return token != std::string(static_cast<std::size_t>(token.size()), '0');
}

ArtifactAssessment assessArtifact(const std::filesystem::path& path, bool existedBeforeExport)
{
    // exists は「エクスポート前から存在したか」を表す。実測判定は、エクスポータが
    // この run で書いた placeholder も含めて、いま置かれている内容で行う
    // （mutation_fault_trace のように、エクスポータ自身が実測値を書く artifact がある）。
    ArtifactAssessment result;
    result.exists = existedBeforeExport;

    const auto text = readTextFile(path);
    if (text.empty()) {
        result.reason = existedBeforeExport ? "empty_file" : "not_written_in_this_run";
        return result;
    }

    if (!looksLikeJsonObject(text)) {
        result.reason = "malformed_json";
        return result;
    }

    result.provenance = jsonFieldToken(text, "provenance");
    result.status = jsonFieldToken(text, "status");
    const auto runId = jsonFieldToken(text, "runId");
    const auto generatedAtNs = jsonFieldToken(text, "generatedAtNs");

    if (result.provenance.empty()) {
        result.provenance = "missing";
        result.reason = "provenance_missing";
        return result;
    }

    if (result.provenance != "runtime") {
        result.reason = "provenance_" + result.provenance;
        return result;
    }

    if (runId.empty() || generatedAtNs.empty() || !parsesAsPositiveInteger(generatedAtNs)) {
        result.reason = "runtime_metadata_missing";
        return result;
    }

    if (result.status == "not_measured") {
        result.reason = "status_not_measured";
        return result;
    }

    result.measured = true;
    result.reason.clear();
    return result;
}

// ★ 段階3修正 (Minor 1): cross-run stale の判定。
//   producer は processToken を書く。別プロセスの artifact は今回 run の測定ではない。
//   processToken を持たない旧 artifact は runId の一致で判定し、runId も無いものは
//   fail-closed（未測定）にする。runId が既定値 runtime-local 同士の旧 artifact だけは
//   判別材料が無いため許容する（限界として報告に明記する）。
// ★ 段階4: payload_tier_report.json も同じ producer 所有契約なので、この判定を共有する。
ArtifactAssessment assessProducerOwnedArtifact (const std::filesystem::path& path,
                                                bool existedBeforeExport,
                                                std::string_view expectedRunId,
                                                std::string_view expectedProcessToken)
{
    auto result = assessArtifact (path, existedBeforeExport);
    if (! result.measured)
        return result;

    const auto text = readTextFile (path);
    const auto processToken = jsonFieldToken (text, "processToken");
    const auto runId = jsonFieldToken (text, "runId");

    // ★ 段階3修正2 (Major 5): processToken だけで判定しない。同一プロセスでも runId が
    //   違えば別 run の測定である。token / runId の両方を独立に検査する。
    //   token 欠落は旧世代 artifact として runId だけで判定し、runId 欠落は fail-closed。
    if (! processToken.empty() && processToken != expectedProcessToken)
    {
        result.measured = false;
        result.reason = "stale_process_token";
        return result;
    }

    if (runId.empty())
    {
        result.measured = false;
        result.reason = "run_id_missing";
        return result;
    }

    if (runId != expectedRunId)
    {
        result.measured = false;
        result.reason = "run_id_mismatch";
    }

    return result;
}

// ── テレメトリJSON生成ヘルパー (P1-5) ──

std::string buildFailureLogJson(const TelemetryRecorder::TelemetrySnapshot& snap)
{
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"artifact\": \"publication_failure_log.json\",\n";
    oss << "  \"status\": \"measured\",\n";
    oss << "  \"failureRecordCount\": " << snap.failureRecordCount << ",\n";
    oss << "  \"failureSnapshotCount\": " << snap.failureSnapshotCount << ",\n";

    oss << "  \"failureRecords\": [\n";
    const auto maxFail = (std::min)(snap.failureRecordCount, snap.failureRecords.size());
    for (size_t i = 0; i < maxFail; ++i) {
        const auto& r = snap.failureRecords[i];
        if (i > 0) oss << ",\n";
        oss << "    {\"correlationId\":" << r.correlationIdShort
            << ",\"stage\":" << static_cast<int>(r.stage)
            << ",\"reason\":" << static_cast<int>(r.reason)
            << ",\"origin\":\"" << escapeJson(r.origin ? r.origin : "null")
            << "\",\"timestampUs\":" << r.timestampUs << "}";
    }
    oss << "\n  ],\n";

    oss << "  \"failureSnapshots\": [\n";
    const auto maxSnap = (std::min)(snap.failureSnapshotCount, snap.failureSnapshots.size());
    for (size_t i = 0; i < maxSnap; ++i) {
        const auto& s = snap.failureSnapshots[i];
        if (i > 0) oss << ",\n";
        oss << "    {\"correlationId\":" << s.correlationIdShort
            << ",\"seqId\":" << s.publicationSequenceId
            << ",\"generation\":" << s.generation
            << ",\"stage\":" << static_cast<int>(s.stage)
            << ",\"reason\":" << static_cast<int>(s.reason)
            << ",\"origin\":\"" << escapeJson(s.origin ? s.origin : "null")
            << "\",\"readerCount\":" << s.activeReaderCount
            << ",\"timestampUs\":" << s.timestampUs << "}";
    }
    oss << "\n  ]\n";
    oss << "}\n";
    return oss.str();
}

std::string buildProgressLogJson(const TelemetryRecorder::TelemetrySnapshot& snap)
{
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"artifact\": \"publication_progress_log.json\",\n";
    oss << "  \"status\": \"measured\",\n";
    oss << "  \"progressRecordCount\": " << snap.progressRecordCount << ",\n";
    oss << "  \"progressOverwriteCount\": " << snap.progressOverwriteCount << ",\n";

    const auto& hs = snap.lastHealthSnapshot;
    oss << "  \"healthSnapshot\": {\n";
    oss << "    \"submitted\":" << hs.submittedCount
        << ",\"published\":" << hs.publishedCount
        << ",\"retired\":" << hs.retiredCount
        << ",\"reclaimed\":" << hs.reclaimedCount
        << ",\"queueDepth\":" << hs.executorQueueDepth
        << ",\"stuckStage\":" << static_cast<int>(hs.stuckStage)
        << ",\"timestampUs\":" << hs.timestampUs << "\n";
    oss << "  },\n";

    oss << "  \"progressRecords\": [\n";
    const auto maxProg = (std::min)(snap.progressRecordCount, snap.progressRecords.size());
    for (size_t i = 0; i < maxProg; ++i) {
        const auto& p = snap.progressRecords[i];
        if (i > 0) oss << ",\n";
        oss << "    {\"correlationId\":" << p.correlationIdShort
            << ",\"generation\":" << p.generation
            << ",\"stage\":" << static_cast<int>(p.stage)
            << ",\"timestampUs\":" << p.timestampUs << "}";
    }
    oss << "\n  ]\n";
    oss << "}\n";
    return oss.str();
}

std::string buildDeferredHealthJson(const TelemetryRecorder::TelemetrySnapshot& snap)
{
    const auto& dh = snap.lastDeferredHealth;
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"artifact\": \"deferred_health.json\",\n";
    oss << "  \"status\": \"measured\",\n";
    oss << "  \"deferredCount\": " << dh.deferredCount << ",\n";
    oss << "  \"oldestDeferredAgeMs\": " << dh.oldestDeferredAgeMs << ",\n";
    oss << "  \"overwriteCount\": " << dh.overwriteCount << ",\n";
    oss << "  \"lastDiscardReason\": " << static_cast<int>(dh.lastDiscardReason) << ",\n";
    oss << "  \"lastDiscardTimestampUs\": " << dh.lastDiscardTimestampUs << "\n";
    oss << "}\n";
    return oss.str();
}

// R3: JSON仕様に従い0x00〜0x1Fの制御文字をすべてエスケープ
std::string escapeJson(std::string_view s)
{
    std::string out;
    out.reserve(s.size() + s.size() / 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

const char* artifactSource(const char* name) noexcept
{
    // ★ B-11: 実測生成元がある artifact は "runtime"、CI シナリオ側で測るものは "ci"。
    struct Entry { const char* name; const char* source; };
    static constexpr Entry table[] = {
        {"closure_graph.json", "runtime"},
        {"mutation_fault_trace.json", "runtime"},
        {"hb_graph_trace.json", "runtime"},
        {"hb_violation_report.json", "runtime"},
        {"retire_timeline.json", "runtime"},
        {"shutdown_trace.json", "runtime"},
        {"publication_failure_log.json", "runtime"},
        {"publication_progress_log.json", "runtime"},
        {"deferred_health.json", "runtime"},
        {"payload_tier_report.json", "runtime"},
        {"retire_latency_report.json", "runtime"},
    };

    for (const auto& e : table)
        if (std::string_view(e.name) == std::string_view(name))
            return e.source;

    return "unknown";
}


// ★ B-11: 生成済み JSON から 1 フィールドの生トークンを取り出す。
//   値が文字列なら引用符を外し、真偽値・数値はそのまま返す。
std::string jsonFieldToken(std::string_view json, std::string_view key)
{
    const std::string quotedKey = "\"" + std::string(key) + "\"";
    auto pos = json.find(quotedKey);
    if (pos == std::string_view::npos) return {};
    pos = json.find(':', pos + quotedKey.size());
    if (pos == std::string_view::npos) return {};
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t'
                                 || json[pos] == '\n' || json[pos] == '\r'))
        ++pos;
    if (pos >= json.size()) return {};
    if (json[pos] == '"') {
        const auto endQuote = json.find('"', pos + 1);
        if (endQuote == std::string_view::npos) return {};
        return std::string(json.substr(pos + 1, endQuote - pos - 1));
    }
    const auto endToken = json.find_first_of(",}\n\r", pos);
    return std::string(json.substr(pos, (endToken == std::string_view::npos ? json.size() : endToken) - pos));
}

// ★ 段階3修正 (Minor 2): Debug ビルドで manifest に収録する artifact の一覧。
//   retire_latency_report.json は app が測る artifact なので、Debug でも
//   measured / not_measured の状態を manifest に出す（測定契機は変えない）。
bool debugEvidenceArtifactListed (const char* name) noexcept
{
    static constexpr const char* kDebugArtifacts[] = {
        "closure_graph.json",
        "mutation_fault_trace.json",
        "hb_graph_trace.json",
        "shutdown_trace.json",
        "retire_timeline.json",
        "retire_latency_report.json",
        // ★ 段階4: payload tier report も engine producer が測る artifact。
        "payload_tier_report.json",
        "publication_failure_log.json",
        "publication_progress_log.json",
        "deferred_health.json"
    };

    for (const auto* allowed : kDebugArtifacts)
        if (std::string_view (allowed) == std::string_view (name))
            return true;

    return false;
}


} // namespace

void EvidenceExporter::exportEvidence(const TelemetryRecorder::TelemetrySnapshot* snapshot,
                                      uint64_t monotonicViolationCount,
                                      bool forceFullEvidence,
                                      const std::filesystem::path& root)
{
    const auto buildMode = buildModeName();
    // ★ B-11 A-3: 強制証跡モード（CI / live 検証）では Release の最小化を解除する。
    const bool evidenceForced = forceFullEvidence;
    const auto proofLevel = proofLevelForBuildMode(buildMode, evidenceForced);
    const auto runId = runtimeRunId();
    const auto generatedAtNs = convo::isr::evidenceWallClockNs();   // ★ P1-A: epoch ns
    const bool isRelease = (buildMode == "Release") && ! evidenceForced;
    const bool isDebug = (buildMode == "Debug");

    // ★ P1-9: monotonic violation count を Evidence に含める
    const auto mutationFaultTrace = std::string("{\"artifact\":\"mutation_fault_trace.json\",\"schema\":\"mutation_fault_trace_v1\",\"status\":\"generated\",\"violations\":")
        + std::to_string(convo::isr::sealViolationCountValue())
        + ",\"monotonicViolationCount\":" + std::to_string(monotonicViolationCount)
        + "}";

    // ★ P1-5: テレメトリエビデンスデータ
    // ★ B-11 A-4: snapshot が無い run は「空の実測」ではなく「未測定（理由つき）」を書く。
    const auto notMeasuredTelemetry = [](const char* name) -> std::string
    {
        return std::string("{\"artifact\":\"") + name
             + "\",\"status\":\"not_measured\",\"reason\":\"no telemetry snapshot was provided to the exporter\"}";
    };
    const auto failureLogJson = snapshot ? buildFailureLogJson(*snapshot)
                                         : notMeasuredTelemetry("publication_failure_log.json");
    const auto progressLogJson = snapshot ? buildProgressLogJson(*snapshot)
                                          : notMeasuredTelemetry("publication_progress_log.json");
    const auto deferredHealthJson = snapshot ? buildDeferredHealthJson(*snapshot)
                                             : notMeasuredTelemetry("deferred_health.json");

    const std::array<std::pair<const char*, const char*>, 11> artifacts{{
        {"closure_graph.json", "{\"artifact\":\"closure_graph.json\",\"schema\":\"closure_graph_v1\",\"status\":\"not_measured\",\"nodeCount\":0,\"edgeCount\":0,\"descriptorCoverageComplete\":false,\"externalMutableDependencies\":0,\"reason\":\"closure walker produced no report in this run\"}"},
        {"mutation_fault_trace.json", mutationFaultTrace.c_str()},
        {"hb_graph_trace.json", "{\"artifact\":\"hb_graph_trace.json\",\"schema\":\"hb_trace_v1\",\"status\":\"not_measured\",\"eventCount\":0,\"events\":[],\"reason\":\"no HB events were recorded in this run\"}"},
        {"hb_violation_report.json", "{\"artifact\":\"hb_violation_report.json\",\"schema\":\"hb_violation_report_v1\",\"status\":\"not_measured\",\"violations\":[],\"scenarioResults\":[],\"reason\":\"HB verifier produced no report in this run\"}"},
        // ★ work88（CI runtime evidence 整合）: retire_timeline schema を v1 → v2 に更新
        //   （isr-seed-evidence.ps1 / isr-verify-evidence-provenance.ps1 の期待 v2 に追従）。
        //   v2 追加フィールド（laneCounters / lifecycleCounters / lifecycleSample）は runtime 初期値 0。
        {"retire_timeline.json", "{\"artifact\":\"retire_timeline.json\",\"schema\":\"retire_timeline_v2\",\"status\":\"not_measured\",\"epochMode\":\"shared\",\"rollbackMode\":\"shared\",\"rollbackReady\":false,\"rollbackFlags\":{\"global\":true,\"publicationOnly\":false,\"crossfadeOnly\":false,\"retirePathOnly\":true},\"totalTransitions\":0,\"laneCounters\":{\"rtIntent\":0,\"coordination\":0,\"epoch\":0,\"reclaim\":0,\"quarantine\":0},\"lifecycleCounters\":{\"visible\":0,\"compareEligible\":0,\"telemetryRetained\":0,\"replayRetainedOptional\":0,\"reclaimEligible\":0,\"reclaimed\":0},\"lifecycleSample\":[],\"reason\":\"retire timeline was not emitted in this run\"}"},
        {"shutdown_trace.json", "{\"artifact\":\"shutdown_trace.json\",\"schema\":\"shutdown_trace_v1\",\"status\":\"not_measured\",\"phase\":0,\"verified\":false,\"sh1_callbackCount\":0,\"sh2_activeCrossfade\":0,\"sh3_pendingRetire\":0,\"sh4_observerCount\":0,\"sh5_lateCallbackCount\":0,\"sh6_postStopEnqueueCount\":0,\"reason\":\"shutdown FSM produced no trace in this run\"}"},
        {"retire_latency_report.json", "{\"artifact\":\"retire_latency_report.json\",\"schema\":\"retire_latency_report_v1\",\"status\":\"not_measured\",\"thresholdNs\":50000000,\"requiredObservations\":59,\"observations\":0,\"maxLatencyNs\":0,\"withinThreshold\":false,\"passed\":false,\"paths\":[],\"completeness\":{\"stage\":{\"valid\":false,\"source\":\"unavailable\"}},\"reason\":\"the runtime produced no retire latency report in this run\"}"},
        // ★ 段階4: payload tier report は engine の producer が所有する。exporter は
        //   実測値を生成せず、未測定の placeholder（新 schema）だけを置く。
        {"payload_tier_report.json", "{\"artifact\":\"payload_tier_report.json\",\"schema\":\"payload_tier_report_v1\",\"status\":\"not_measured\",\"provenance\":\"runtime\",\"transitionObserved\":false,\"topologyPublishCount\":0,\"measurementComplete\":false,\"reason\":\"the engine producer wrote no payload tier report in this run\",\"families\":[],\"familyObservations\":{\"activeNode\":0,\"fadingNode\":0,\"transitionNext\":0,\"fadingAndTransitionNextShareRuntimeUuid\":false},\"aggregateValidation\":{\"descriptorCount\":0,\"evaluated\":0,\"notEvaluated\":0,\"accepted\":0,\"rejected\":0,\"skippedEmptyTopology\":0,\"rejectedInvalidTier\":0,\"rejectedForbiddenTier\":0,\"rejectedRtLocalLeak\":0,\"rejectedExternalPinnedWithoutLifetime\":0,\"rejectedInlineImmutableWithExternalResource\":0},\"nodeTierScan\":{\"nodeCount\":0,\"rtLocalOnlyCount\":0,\"forbiddenCount\":0,\"invalidCount\":0,\"externalPinnedCount\":0},\"historyOverflowCount\":0,\"historyRetained\":0,\"violations\":0,\"rtLocalLeaks\":0}"},
        {"publication_failure_log.json", failureLogJson.c_str()},
        {"publication_progress_log.json", progressLogJson.c_str()},
        {"deferred_health.json", deferredHealthJson.c_str()}
    }};

    std::string manifest = "{\n";
    manifest += "  \"schema\": \"evidence_manifest_v1\",\n";
    manifest += "  \"generationMode\": \"runtime\",\n";
    manifest += "  \"runtimeRunId\": \"" + escapeJson(runId) + "\",\n";
    manifest += "  \"runId\": \"" + escapeJson(runId) + "\",\n";
    manifest += "  \"buildMode\": \"" + escapeJson(buildMode) + "\",\n";
    manifest += "  \"proofLevel\": \"" + escapeJson(proofLevel) + "\",\n";
    manifest += "  \"generatedAtNs\": " + std::to_string(generatedAtNs) + ",\n";
    manifest += "  \"clockDomain\": \"unix-epoch-ns\",\n";   // ★ P1-A
    manifest += "  \"artifacts\": [\n";

    if (isRelease) {
        manifest += "  ],\n";
        manifest += "  \"minimalEvidence\": true\n";
        manifest += "}\n";

        lastManifestWriteSucceeded_ = writeTextFileAtomic (root / "evidence_manifest.json", manifest);
        return;
    }

    bool first = true;
    std::string detail;
    bool firstDetail = true;

    for (std::size_t i = 0; i < artifacts.size(); ++i) {
        const auto& [name, content] = artifacts[i];

        if (isDebug && !debugEvidenceArtifactListed (name)) {
            continue;
        }

        const auto path = root / name;

        // ★ 段階2: closure_graph.json は ClosureArtifactStore が単独で所有する。
        //   実測 artifact を placeholder に戻さず、metadata も補完しない（§11.4）。
        if (std::string_view (name) == "closure_graph.json")
        {
            const auto placeholder = withRuntimeMetadata (content, runId, generatedAtNs,
                                                          /*authoredByExporter=*/true);
            const auto snapshot = ClosureArtifactStore::instance()
                                      .inspectAndEnsurePlaceholder (path, placeholder);

            if (!first)
                manifest += ",\n";

            manifest += "    \"";
            manifest += name;
            manifest += "\"";
            first = false;

            if (!firstDetail)
                detail += ",\n";

            detail += std::string ("    {\"name\":\"") + name + "\",\"source\":\""
                    + artifactSource (name) + "\",\"exists\":"
                    + (snapshot.exists ? "true" : "false")
                    + ",\"measured\":" + (snapshot.measured ? "true" : "false")
                    + ",\"provenance\":\"" + escapeJson (snapshot.provenance) + "\""
                    + ",\"status\":\"" + escapeJson (snapshot.status) + "\""
                    + ",\"reason\":\"" + escapeJson (snapshot.reason) + "\"}";
            firstDetail = false;
            continue;
        }

        const bool exists = fileExistsAndNonEmpty(path);
        // ★ 段階4: producer 所有 artifact。exporter は既存ファイルの metadata を補わない。
        const bool isProducerOwned = (std::string_view (name) == "retire_latency_report.json"
                                      || std::string_view (name) == "payload_tier_report.json");

        if (!exists) {
            const auto contentWithMetadata = withRuntimeMetadata(content, runId, generatedAtNs,
                                                                 /*authoredByExporter=*/true);
            writeTextFile(path, contentWithMetadata);
        } else if (!isProducerOwned) {
            ensureArtifactRuntimeMetadata(path, runId, generatedAtNs);
        }
        // ★ 段階3修正 (Minor 1) / 段階4: retire report と payload tier report は producer が
        //   所有する。exporter が runId / generatedAtNs / provenance を補うと、前回 run の
        //   stale artifact を今回 run のものに見せてしまうため、既存ファイルには触れない。

        if (!first) {
            manifest += ",\n";
        }

        manifest += "    \"";
        manifest += name;
        manifest += "\"";
        first = false;

        // ★ B-11 A-1: 各 artifact が実測か placeholder かを明示する
        //   （生成が成功したことは ISR 安全性の一般保証ではない）。
        //   measured は「ファイルが存在する」ではなく「実測由来である」を意味する。
        // ★ 段階3修正 (Minor 1) / 段階4: producer 所有 artifact は processToken / runId の
        //   一致も要求する（別プロセス・別 run の証跡を今回の実測として見せない）。
        const auto assessment = isProducerOwned
            ? assessProducerOwnedArtifact (path, exists, runId, convo::isr::evidenceProcessToken())
            : assessArtifact(path, exists);
        if (!firstDetail) {
            detail += ",\n";
        }
        detail += std::string("    {\"name\":\"") + name + "\",\"source\":\""
                + artifactSource(name) + "\",\"exists\":" + (assessment.exists ? "true" : "false")
                + ",\"measured\":" + (assessment.measured ? "true" : "false")
                + ",\"provenance\":\"" + escapeJson(assessment.provenance) + "\""
                + ",\"status\":\"" + escapeJson(assessment.status) + "\""
                + ",\"reason\":\"" + escapeJson(assessment.reason) + "\"}";
        firstDetail = false;
    }

    manifest += "\n  ],\n";
    manifest += "  \"artifactDetail\": [\n";
    manifest += detail;
    manifest += "\n  ]\n";
    manifest += "}\n";

    lastManifestWriteSucceeded_ = writeTextFileAtomic (root / "evidence_manifest.json", manifest);

    // ★ 段階3修正2 (3-2): 補助 artifact も呼出し側が指定した root に書く。
    //   従来は artifactRoot() 固定で、Engine の evidenceRoot_ と食い違っていた。
    if (!isDebug) {
        BudgetManager{}.budgetCheck(root);
        FailureHandler{}.handleFailure(root);
        IntrospectionConsole{}.introspect(root);
    }
}

void BudgetManager::budgetCheck(const std::filesystem::path& root)
{
    std::uint64_t totalBytes = 0;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
        if (ec) break;
        if (!entry.is_regular_file())
            continue;
        totalBytes += entry.file_size(ec);
        if (ec) {
            ec.clear();
        }
    }

    std::ostringstream oss;
    oss << "{\n"
        << "  \"artifact\": \"runtime_budget_report.json\",\n"
        << "  \"schema\": \"runtime_budget_report_v1\",\n"
        << "  \"buildMode\": \"" << buildModeName() << "\",\n"
        << "  \"generatedAtNs\": " << convo::isr::evidenceWallClockNs() << ",\n"
        << "  \"clockDomain\": \"unix-epoch-ns\",\n"
        << "  \"artifactTotalBytes\": " << totalBytes << ",\n"
        << "  \"limits\": {\n"
        << "    \"closureTraversal\": \"O(N) bounded\",\n"
        << "    \"publishValidationLatency\": \"bounded\",\n"
        << "    \"rtInstrumentation\": \"zero alloc / lock-free\",\n"
        << "    \"artifactSize\": \"bounded\",\n"
        << "    \"retireLatencyOverhead\": \"bounded\",\n"
        << "    \"metadataGrowth\": \"bounded\"\n"
        << "  },\n"
        << "  \"validatorPolicy\": [\"RB-1\", \"RB-2\", \"RB-3\"]\n"
        << "}\n";

    writeTextFile(root / "runtime_budget_report.json", oss.str());
}

void FailureHandler::handleFailure(const std::filesystem::path& root)
{
    // ★ B-11: 存在ではなく内容（status / verified）で判断する。従来はファイルの
    //   存在だけで Quarantine を選ぶため、同じ run で "status":"ok" と Quarantine が
    //   併存していた。不明な内容は安全側（violation 扱い）に倒す。
    bool hbViolation = false;
    {
        const auto text = readTextFile(root / "hb_violation_report.json");

        if (! text.empty())
        {
            const auto status = jsonFieldToken(text, "status");
            hbViolation = (status != "ok");
        }
    }

    bool shutdownViolation = fileExistsAndNonEmpty(root / "shutdown_violation_report.json");
    {
        const auto text = readTextFile(root / "shutdown_trace.json");

        if (! text.empty())
        {
            const auto verified = jsonFieldToken(text, "verified");

            if (verified == "false")
                shutdownViolation = true;
        }
    }

    std::ostringstream oss;
    oss << "{\n"
        << "  \"artifact\": \"recovery_trace.json\",\n"
        << "  \"generatedAtNs\": " << convo::isr::evidenceWallClockNs() << ",\n"
        << "  \"clockDomain\": \"unix-epoch-ns\",\n"
        << "  \"recoveryActions\": [\n"
        << "    {\"failure\":\"closure invalid\", \"action\":\"RejectPublish\"},\n"
        << "    {\"failure\":\"tier violation\", \"action\":\"RejectPublish\"},\n"
        << "    {\"failure\":\"HB violation\", \"action\":\"" << (hbViolation ? "Quarantine" : "Continue") << "\"},\n"
        << "    {\"failure\":\"retire timeout\", \"action\":\"DelayedReclaim\"},\n"
        << "    {\"failure\":\"seal violation\", \"action\":\"Abort\"},\n"
        << "    {\"failure\":\"shutdown violation\", \"action\":\"" << (shutdownViolation ? "SafeMode" : "Continue") << "\"}\n"
        << "  ],\n"
        << "  \"policy\": \"unsafe continuation prohibited\"\n"
        << "}\n";

    writeTextFile(root / "recovery_trace.json", oss.str());
}

void IntrospectionConsole::introspect(const std::filesystem::path& root)
{
    std::ostringstream oss;
    oss << "{\n"
        << "  \"artifact\": \"runtime_snapshot.json\",\n"
        << "  \"buildMode\": \"" << buildModeName() << "\",\n"
        << "  \"generatedAtNs\": " << convo::isr::evidenceWallClockNs() << ",\n"
        << "  \"clockDomain\": \"unix-epoch-ns\",\n"
        << "  \"summary\": {\n"
        << "    \"runtime\": \"minimal operational state\",\n"
        << "    \"retire\": \"summary only\",\n"
        << "    \"shutdown\": \"current + recent transitions\"\n"
        << "  },\n"
        << "  \"visibility\": \"Debug/CI or on-demand\"\n"
        << "}\n";

    writeTextFile(root / "runtime_snapshot.json", oss.str());
}


// ★ A(D1): 既存 artifact の runtime metadata を再付与する公開ラッパー
void reapplyRuntimeMetadata(const std::filesystem::path& path,
                            std::string_view runId,
                            std::uint64_t generatedAtNs)
{
    ensureArtifactRuntimeMetadata(path, runId, generatedAtNs);
}

// ★ 段階3修正 (Minor 2): Debug フィルタの述語（テスト可能にするため公開）。
bool isDebugEvidenceArtifact (const char* name) noexcept
{
    return debugEvidenceArtifactListed (name);
}

// ★ 段階3修正3 (Major 1): 最終 manifest の結果は engineInstanceId 単位で保持する。
//   プロセスの「直近の結果」を Engine 固有の結果として扱わない。並行終了でも 1 エンジン
//   1 エントリなので上書き・誤取得が起きない。参照も消去も ID 指定の 1 件だけを対象にする。
namespace
{
std::mutex g_finalManifestMutex;
std::map<std::uint64_t, FinalManifestOutcome> g_finalManifestOutcomes;
} // namespace

void recordFinalManifestOutcome (const FinalManifestOutcome& outcome) noexcept
{
    if (outcome.engineInstanceId == 0)
        return;   // 未採番のエンジンは記録しない（ID で照合できないため）

    try
    {
        std::lock_guard<std::mutex> lock (g_finalManifestMutex);
        g_finalManifestOutcomes[outcome.engineInstanceId] = outcome;
    }
    catch (...)
    {
        // 記録できないときは何もしない（成功を主張しない）。
    }
}

std::optional<FinalManifestOutcome> peekFinalManifestOutcome (std::uint64_t engineInstanceId)
{
    try
    {
        std::lock_guard<std::mutex> lock (g_finalManifestMutex);
        const auto it = g_finalManifestOutcomes.find (engineInstanceId);

        if (it == g_finalManifestOutcomes.end())
            return std::nullopt;

        return it->second;
    }
    catch (...)
    {
        return std::nullopt;
    }
}

std::optional<FinalManifestOutcome> takeFinalManifestOutcome (std::uint64_t engineInstanceId) noexcept
{
    try
    {
        std::lock_guard<std::mutex> lock (g_finalManifestMutex);
        const auto it = g_finalManifestOutcomes.find (engineInstanceId);

        if (it == g_finalManifestOutcomes.end())
            return std::nullopt;

        const auto outcome = it->second;
        g_finalManifestOutcomes.erase (it);
        return outcome;
    }
    catch (...)
    {
        return std::nullopt;
    }
}

void clearFinalManifestOutcomesForTest() noexcept
{
    try
    {
        std::lock_guard<std::mutex> lock (g_finalManifestMutex);
        g_finalManifestOutcomes.clear();
    }
    catch (...)
    {
    }
}

// ★ Live Runtime 証拠: 実行中のプロセスが観測した値を書く（値の生成はしない）。
bool writeLiveRuntimeEvidence(const LiveRuntimeObservation& observation,
                              std::string* errorOut,
                              const std::filesystem::path& root)
{
    const auto fail = [errorOut](const std::string& reason) noexcept
    {
        if (errorOut != nullptr)
            *errorOut = reason;
        return false;
    };

    if (observation.runId.empty())
        return fail("runId is empty (CONVO_ISR_RUNTIME_RUN_ID is required)");

    if (observation.startedAtNs == 0 || observation.emittedAtNs < observation.startedAtNs)
        return fail("invalid steady-clock timestamps (startedAtNs/emittedAtNs)");

    std::error_code ec;
    std::filesystem::create_directories(root, ec);
    if (ec)
        return fail("failed to create evidence directory: " + ec.message());

    // 観測値（audioCallbackCount / sampleRateHz / blockSamples）から導出する参考値。
    // 「観測」と「導出」を JSON 上で分離し、観測値と混同しない。
    const double rateHz = (observation.sampleRateHz > 0.0) ? observation.sampleRateHz : 0.0;
    const double audioSecondsProcessed =
        (rateHz > 0.0 && observation.blockSamples > 0)
            ? (static_cast<double>(observation.audioCallbackCount)
               * static_cast<double>(observation.blockSamples)) / rateHz
            : 0.0;
    const double wallSeconds =
        (observation.emittedAtNs > observation.startedAtNs)
            ? static_cast<double>(observation.emittedAtNs - observation.startedAtNs) / 1.0e9
            : 0.0;
    const double dutyRatio = (wallSeconds > 0.0) ? (audioSecondsProcessed / wallSeconds) : 0.0;

    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"schema\": \"live_runtime_evidence_v1\",\n";
    oss << "  \"generationMode\": \"runtime-live\",\n";
    oss << "  \"evidenceSource\": \"process\",\n";
    // ★ B-11 A-1/A-2: manifest の assessed 判定と検証器が同じ語彙で読めるようにする。
    //   このファイルは実行中プロセスの観測値そのものなので provenance=runtime。
    oss << "  \"provenance\": \"runtime\",\n";
    oss << "  \"status\": \"measured\",\n";
    oss << "  \"generatedAtNs\": " << convo::isr::evidenceWallClockNs() << ",\n";   // ★ P1-A: epoch ns
    oss << "  \"clockDomain\": \"unix-epoch-ns\",\n";
    oss << "  \"runId\": \"" << escapeJson(observation.runId) << "\",\n";
    oss << "  \"processId\": " << observation.processId << ",\n";
    oss << "  \"startedAtNs\": " << observation.startedAtNs << ",\n";
    oss << "  \"emittedAtNs\": " << observation.emittedAtNs << ",\n";
    oss << "  \"runtime\": {\n";
    oss << "    \"engineInitialized\": " << (observation.engineInitialized ? "true" : "false") << ",\n";
    oss << "    \"audioCallbackCount\": " << observation.audioCallbackCount << ",\n";
    oss << "    \"sampleRateHz\": " << observation.sampleRateHz << ",\n";
    oss << "    \"blockSamples\": " << observation.blockSamples << ",\n";
    oss << "    \"irLoaded\": " << (observation.irLoaded ? "true" : "false") << ",\n";
    oss << "    \"irLength\": " << observation.irLength << ",\n";
    oss << "    \"deviceType\": \"" << escapeJson(observation.deviceType) << "\",\n";
    oss << "    \"deviceName\": \"" << escapeJson(observation.deviceName) << "\"\n";
    oss << "  },\n";
    oss << "  \"derived\": {\n";
    oss << "    \"audioSecondsProcessed\": " << audioSecondsProcessed << ",\n";
    oss << "    \"wallSeconds\": " << wallSeconds << ",\n";
    oss << "    \"dutyRatio\": " << dutyRatio << "\n";
    oss << "  }\n";
    oss << "}\n";

    const auto path = root / "live_runtime_evidence.json";
    const auto tmpPath = root / "live_runtime_evidence.json.tmp";

    {
        std::ofstream file(tmpPath, std::ios::binary | std::ios::trunc);
        if (! file.is_open())
            return fail("failed to open temp file: " + tmpPath.string());

        file << oss.str();
        file.close();
        if (file.fail())
        {
            std::filesystem::remove(tmpPath, ec);
            return fail("failed to write temp file: " + tmpPath.string());
        }
    }

    std::filesystem::rename(tmpPath, path, ec);
    if (ec)
    {
        std::filesystem::remove(tmpPath, ec);
        return fail("failed to publish live evidence: " + path.string());
    }

    return true;
}

} // namespace convo::isr
