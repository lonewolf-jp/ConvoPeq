//==============================================================================
// ISREvidenceExporterTests.cpp — B-11 A-1: artifactDetail[].measured の意味
//
// 目的:
//   measured が「ファイルが存在する」ではなく「その run の実測由来である」を
//   意味することを固定する。provenance / status / 必須メタデータのどれが欠けても
//   未測定へ倒れること（fail-closed）を確かめる。
//
// 検証:
//   1. provenance=runtime かつ runId / generatedAtNs / status が揃う artifact → 実測
//   2. provenance=seed → 未測定
//   3. status=not_measured → 未測定
//   4. ファイルが無い（placeholder を書いた）→ 未測定
//   5. JSON 不正・provenance 欠落・未知の provenance → 未測定
//   6. 既存 artifact の runId / generatedAtNs を書き換えない
//
// 実行: ISREvidenceExporterTests（ctest 登録・単体実行）
//==============================================================================

#include "ISREvidenceExporter.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

namespace {

int gFailures = 0;

void check(bool ok, const char* id, const std::string& detail = {})
{
    if (!ok) {
        ++gFailures;
        std::fprintf(stderr, "[FAIL] %s %s\n", id, detail.c_str());
    } else {
        std::printf("[ OK ] %s %s\n", id, detail.c_str());
    }
}

bool writeFile(const std::filesystem::path& path, std::string_view content)
{
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file.is_open())
        return false;
    file << content;
    return file.good();
}

std::string readFile(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open())
        return {};
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

// artifactDetail の 1 行（{"name":"x",...}）を取り出す。
std::string detailFor(const std::string& manifest, const std::string& artifactName)
{
    const std::string needle = "{\"name\":\"" + artifactName + "\"";
    const auto pos = manifest.find(needle);
    if (pos == std::string::npos)
        return {};
    const auto end = manifest.find('}', pos);
    if (end == std::string::npos)
        return {};
    return manifest.substr(pos, end - pos + 1);
}

bool detailHas(const std::string& detail, const std::string& fragment)
{
    return detail.find(fragment) != std::string::npos;
}

std::string fieldOf(const std::string& detail, const std::string& key)
{
    const std::string needle = "\"" + key + "\":";
    const auto pos = detail.find(needle);
    if (pos == std::string::npos)
        return {};
    auto begin = pos + needle.size();
    if (begin < detail.size() && detail[begin] == '"') {
        const auto end = detail.find('"', begin + 1);
        return detail.substr(begin + 1, end - begin - 1);
    }
    const auto end = detail.find_first_of(",}", begin);
    return detail.substr(begin, end - begin);
}

} // namespace

int main()
{
    const auto root = std::filesystem::temp_directory_path()
                      / ("convopeq-evidence-test-" + std::to_string(::rand()));
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root / "evidence", ec);
    std::filesystem::current_path(root);

#ifdef _WIN32
    _putenv_s("CONVO_ISR_RUNTIME_RUN_ID", "run-a1-test");
#else
    setenv("CONVO_ISR_RUNTIME_RUN_ID", "run-a1-test", 1);
#endif

    const auto evidence = root / "evidence";

    // 1. 実測由来（provenance=runtime・メタデータあり）
    writeFile(evidence / "closure_graph.json",
              "{\"schema\":\"closure_graph_v1\",\"provenance\":\"runtime\","
              "\"runId\":\"run-a1-test\",\"generatedAtNs\":123456789,"
              "\"status\":\"valid\",\"nodeCount\":3}");

    // 2. seed（実測ではない）
    writeFile(evidence / "hb_graph_trace.json",
              "{\"schema\":\"hb_trace_v1\",\"provenance\":\"seed\","
              "\"runId\":\"run-a1-test\",\"generatedAtNs\":123456789,"
              "\"status\":\"ok\",\"eventCount\":0,\"events\":[]}");

    // 3. status=not_measured（placeholder 相当）
    writeFile(evidence / "retire_timeline.json",
              "{\"schema\":\"retire_timeline_v2\",\"provenance\":\"runtime\","
              "\"runId\":\"run-a1-test\",\"generatedAtNs\":123456789,"
              "\"status\":\"not_measured\"}");

    // 5a. JSON 不正
    writeFile(evidence / "hb_violation_report.json",
              "{\"schema\":\"hb_violation_report_v1\",\"provenance\":\"runtime\"");

    // 5b. provenance 欠落（エクスポータが unattributed を補う）
    writeFile(evidence / "deferred_health.json",
              "{\"deferredCount\":0,\"runId\":\"run-a1-test\",\"generatedAtNs\":123456789}");

    // 5c. 未知の provenance
    writeFile(evidence / "payload_tier_report.json",
              "{\"schema\":\"payload_tier_report_v1\",\"provenance\":\"synthetic-x\","
              "\"runId\":\"run-a1-test\",\"generatedAtNs\":123456789}");

    // 6. runId を書き換えないことの確認用（別 runId を持つ既存 artifact）
    writeFile(evidence / "retire_latency_report.json",
              "{\"schema\":\"retire_latency_report_v1\",\"provenance\":\"runtime\","
              "\"runId\":\"run-other\",\"generatedAtNs\":987654321,\"status\":\"ok\"}");

    convo::isr::EvidenceExporter exporter;
    exporter.exportEvidence(nullptr, 0, /*forceFullEvidence=*/true);

    const auto manifest = readFile(evidence / "evidence_manifest.json");
    check(!manifest.empty(), "M-0 manifest written");
    check(manifest.find("\"generationMode\": \"runtime\"") != std::string::npos,
          "M-1 generationMode runtime");

    const auto closure = detailFor(manifest, "closure_graph.json");
    check(fieldOf(closure, "measured") == "true", "A-1 runtime artifact is measured",
          fieldOf(closure, "measured"));
    check(fieldOf(closure, "provenance") == "runtime", "A-1b provenance reported",
          fieldOf(closure, "provenance"));
    check(fieldOf(closure, "exists") == "true", "A-1c exists reported");

    const auto hbTrace = detailFor(manifest, "hb_graph_trace.json");
    check(fieldOf(hbTrace, "measured") == "false", "A-2 seed is not measured");
    check(fieldOf(hbTrace, "reason") == "provenance_seed", "A-2b reason=provenance_seed",
          fieldOf(hbTrace, "reason"));

    const auto retire = detailFor(manifest, "retire_timeline.json");
    check(fieldOf(retire, "measured") == "false", "A-3 not_measured status is not measured");
    check(fieldOf(retire, "reason") == "status_not_measured", "A-3b reason=status_not_measured",
          fieldOf(retire, "reason"));

    const auto shutdown = detailFor(manifest, "shutdown_trace.json");
    check(fieldOf(shutdown, "measured") == "false", "A-4 placeholder (absent) is not measured");
    check(fieldOf(shutdown, "exists") == "false", "A-4b exists=false for placeholder");
    check(fieldOf(shutdown, "reason") == "status_not_measured", "A-4c reason=status_not_measured",
          fieldOf(shutdown, "reason"));

    const auto hbViolation = detailFor(manifest, "hb_violation_report.json");
    check(fieldOf(hbViolation, "measured") == "false", "A-5 malformed JSON is not measured");
    check(fieldOf(hbViolation, "reason") == "malformed_json", "A-5b reason=malformed_json",
          fieldOf(hbViolation, "reason"));

    const auto deferred = detailFor(manifest, "deferred_health.json");
    check(fieldOf(deferred, "measured") == "false", "A-5c missing provenance is not measured");
    check(fieldOf(deferred, "provenance") == "unattributed",
          "A-5d missing provenance becomes unattributed", fieldOf(deferred, "provenance"));

    const auto payload = detailFor(manifest, "payload_tier_report.json");
    check(fieldOf(payload, "measured") == "false", "A-5e unknown provenance is not measured");
    check(fieldOf(payload, "reason") == "provenance_synthetic-x", "A-5f reason carries provenance",
          fieldOf(payload, "reason"));

    const auto latency = detailFor(manifest, "retire_latency_report.json");
    check(fieldOf(latency, "measured") == "true", "A-6 pre-existing runtime artifact measured");
    const auto latencyFile = readFile(evidence / "retire_latency_report.json");
    check(latencyFile.find("\"runId\":\"run-other\"") != std::string::npos,
          "A-6b existing runId is not overwritten");
    check(latencyFile.find("987654321") != std::string::npos,
          "A-6c existing generatedAtNs is not overwritten");

    const auto mutation = detailFor(manifest, "mutation_fault_trace.json");
    check(fieldOf(mutation, "measured") == "true", "A-7 exporter-authored trace is measured");

    std::filesystem::current_path(std::filesystem::temp_directory_path());
    std::filesystem::remove_all(root, ec);

    if (gFailures == 0) {
        std::printf("\n=== ALL TESTS PASSED ===\n");
        return EXIT_SUCCESS;
    }
    std::printf("\n=== %d TEST(S) FAILED ===\n", gFailures);
    return EXIT_FAILURE;
}
