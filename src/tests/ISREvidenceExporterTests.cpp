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
#include "ISRClosureArtifactStore.h"
#include "ISREvidenceRunIdentity.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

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
    while (begin < detail.size()
           && (detail[begin] == ' ' || detail[begin] == '\t'))
        ++begin;
    if (begin < detail.size() && detail[begin] == '"') {
        const auto end = detail.find('"', begin + 1);
        return detail.substr(begin + 1, end - begin - 1);
    }
    const auto end = detail.find_first_of(",}", begin);
    return detail.substr(begin, end - begin);
}


// ── 段階2: closure artifact の生成と Store の直接検証 ─────────────────────────

std::uint64_t fileSizeOf(const std::filesystem::path& path)
{
    std::error_code ec;
    return static_cast<std::uint64_t>(std::filesystem::file_size(path, ec));
}

std::string renderClosureJson(const convo::isr::ClosureArtifactExpectation& expected,
                              std::string_view generatedAtNsToken = {},
                              std::string_view publishTicketToken = {})
{
    const std::string generated = generatedAtNsToken.empty()
        ? std::to_string(expected.generatedAtNs) : std::string(generatedAtNsToken);
    const std::string ticket = publishTicketToken.empty()
        ? std::to_string(expected.publishTicket) : std::string(publishTicketToken);

    std::string json = "{\"schema\":\"closure_graph_v1\",\"provenance\":\"runtime\",";
    json += "\"runId\":\"" + expected.runId + "\",";
    json += "\"runToken\":\"" + expected.runToken + "\",";
    json += "\"generatedAtNs\":" + generated + ",";
    json += "\"publishTicket\":" + ticket + ",";
    json += "\"status\":\"" + std::string(expected.valid ? "valid" : "invalid") + "\",";
    json += "\"closureId\":" + std::to_string(expected.closureId) + ",";
    json += "\"nodeCount\":" + std::to_string(expected.nodeCount) + ",";
    json += "\"edgeCount\":" + std::to_string(expected.edgeCount) + ",";
    json += "\"descriptorCoverageComplete\":true,";
    json += "\"externalMutableDependencies\":" + std::to_string(expected.externalMutableDependencies) + ",";
    json += "\"validationErrors\":[";
    if (!expected.valid)
        json += "\"test\"";
    json += "]}";
    return json;
}

convo::isr::ClosureArtifactExpectation makeExpectation(std::uint64_t ticket,
                                                       std::uint32_t closureId = 7u)
{
    convo::isr::ClosureArtifactExpectation expected;
    expected.runId = convo::isr::runtimeEvidenceRunId();
    expected.runToken = convo::isr::evidenceRunTokenForScope(convo::isr::currentEvidenceScopeId());
    expected.generatedAtNs = convo::isr::evidenceWallClockNs();
    expected.publishTicket = ticket;
    expected.closureId = closureId;
    expected.nodeCount = 2u;
    expected.edgeCount = 1u;
    expected.externalMutableDependencies = 0u;
    expected.valid = true;
    return expected;
}

// 指定 path を Store に登録し、ticket を最新として登録する。
std::uint32_t prepareSlot(const std::filesystem::path& outputPath, std::uint64_t ticket)
{
    const auto slot = convo::isr::ClosureArtifactStore::instance().registerPath(outputPath);
    convo::isr::ClosureArtifactStore::instance().notePublishedTicket(slot, ticket);
    return slot;
}

std::uint64_t detailUInt(const std::string& detail, const std::string& key)
{
    const auto token = fieldOf(detail, key);
    return token.empty() ? 0u : static_cast<std::uint64_t>(std::strtoull(token.c_str(), nullptr, 10));
}

// T12a: Store 直接の書き込み順（G1）。
void testT12aWriteOrder(const std::filesystem::path& dir)
{
    const auto path = dir / "closure_graph.json";
    const auto t1 = convo::isr::acquireEvidenceTicket();
    const auto t2 = convo::isr::acquireEvidenceTicket();
    const auto slot = prepareSlot(path, t2);

    const auto e1 = makeExpectation(t1, 101u);
    const auto e2 = makeExpectation(t2, 202u);

    const auto o1 = convo::isr::ClosureArtifactStore::instance()
                        .writeMeasured(renderClosureJson(e1), e1, slot, path);
    const auto o2 = convo::isr::ClosureArtifactStore::instance()
                        .writeMeasured(renderClosureJson(e2), e2, slot, path);
    const auto o3 = convo::isr::ClosureArtifactStore::instance()
                        .writeMeasured(renderClosureJson(makeExpectation(t1, 303u)),
                                       makeExpectation(t1, 303u), slot, path);

    check(o1 == convo::isr::ClosureWriteOutcome::Written, "T12a first write");
    check(o2 == convo::isr::ClosureWriteOutcome::Written, "T12a second write");
    check(o3 == convo::isr::ClosureWriteOutcome::SkippedByNewerTicket, "T12a older ticket skipped");

    const auto text = readFile(path);
    check(text.find("\"closureId\":202") != std::string::npos, "T12a file keeps t2 content");
}

// T16: 書き込みと読み取りの交錯。
void testT16Interleaved(const std::filesystem::path& dir)
{
    const auto path = dir / "closure_graph.json";
    auto ticket = convo::isr::acquireEvidenceTicket();
    const auto slot = prepareSlot(path, ticket);

    std::atomic<bool> stop { false };
    std::atomic<int> malformed { 0 };
    std::atomic<int> reads { 0 };

    std::thread reader ([&]
    {
        while (! stop.load(std::memory_order_relaxed))
        {
            const auto snapshot = convo::isr::ClosureArtifactStore::instance()
                                      .inspectAndEnsurePlaceholder(path, std::string_view {});
            if (snapshot.exists && snapshot.reason == "malformed_json")
                malformed.fetch_add(1, std::memory_order_relaxed);

            reads.fetch_add(1, std::memory_order_relaxed);
        }
    });

    std::uint64_t lastTicket = ticket;
    for (int i = 0; i < 200; ++i)
    {
        lastTicket = convo::isr::acquireEvidenceTicket();
        convo::isr::ClosureArtifactStore::instance().notePublishedTicket(slot, lastTicket);

        const auto expected = makeExpectation(lastTicket, static_cast<std::uint32_t>(1000 + i));
        convo::isr::ClosureArtifactStore::instance()
            .writeMeasured(renderClosureJson(expected), expected, slot, path);
    }

    stop.store(true, std::memory_order_relaxed);
    reader.join();

    const auto text = readFile(path);
    check(malformed.load() == 0, "T16 no malformed JSON observed");
    check(reads.load() > 0, "T16 reader ran");
    check(text.find("\"publishTicket\":" + std::to_string(lastTicket)) != std::string::npos,
          "T16 final artifact is the max ticket");
}

// T17: generatedAtNs の検証（書き込み側と評価側の両方）。
void testT17GeneratedAt(const std::filesystem::path& dir)
{
    const auto path = dir / "closure_graph.json";
    const auto ticket = convo::isr::acquireEvidenceTicket();
    const auto slot = prepareSlot(path, ticket);

    const auto before = convo::isr::ClosureArtifactStore::instance().counters();

    // (a) 欠落
    {
        auto expected = makeExpectation(ticket);
        auto json = renderClosureJson(expected);
        const auto pos = json.find("\"generatedAtNs\":");
        const auto end = json.find(',', pos);
        json.erase(pos, end - pos + 1);
        const auto outcome = convo::isr::ClosureArtifactStore::instance().writeMeasured(json, expected, slot, path);
        check(outcome == convo::isr::ClosureWriteOutcome::Failed, "T17a missing generatedAtNs is rejected");
    }

    // (b) 0 / (c) 負 / (d) 文字列
    for (const auto& token : { std::string("0"), std::string("-5"), std::string("\"123\"") })
    {
        auto expected = makeExpectation(ticket);
        const auto json = renderClosureJson(expected, token);
        const auto outcome = convo::isr::ClosureArtifactStore::instance().writeMeasured(json, expected, slot, path);
        check(outcome == convo::isr::ClosureWriteOutcome::Failed,
              "T17 invalid generatedAtNs is rejected", token);
    }

    // (e) 正しい値
    {
        auto expected = makeExpectation(ticket);
        const auto outcome = convo::isr::ClosureArtifactStore::instance()
                                 .writeMeasured(renderClosureJson(expected), expected, slot, path);
        check(outcome == convo::isr::ClosureWriteOutcome::Written, "T17e valid generatedAtNs is written");
    }

    const auto after = convo::isr::ClosureArtifactStore::instance().counters();
    check(after.expectationMismatch >= before.expectationMismatch + 4,
          "T17 rejected writes are counted as expectation_mismatch");

    // 評価側: 欠落・0 はどちらも generated_at_missing（内訳はカウンタ）
    const auto assessmentPath = dir / "assess" / "closure_graph.json";
    const auto assessmentTicket = convo::isr::acquireEvidenceTicket();
    prepareSlot(assessmentPath, assessmentTicket);

    const auto assessTicketBefore = convo::isr::ClosureArtifactStore::instance().counters();

    writeFile(assessmentPath,
              "{\"schema\":\"closure_graph_v1\",\"provenance\":\"runtime\","
              "\"runId\":\"" + convo::isr::runtimeEvidenceRunId() + "\","
              "\"runToken\":\"" + convo::isr::evidenceRunTokenForScope(convo::isr::currentEvidenceScopeId()) + "\","
              "\"publishTicket\":" + std::to_string(assessmentTicket) + ",\"status\":\"valid\"}");
    const auto missing = convo::isr::ClosureArtifactStore::instance()
                             .inspectAndEnsurePlaceholder(assessmentPath, std::string_view {});
    check(!missing.measured && missing.reason == "generated_at_missing",
          "T17 assess missing generatedAtNs", missing.reason);

    writeFile(assessmentPath,
              "{\"schema\":\"closure_graph_v1\",\"provenance\":\"runtime\","
              "\"runId\":\"" + convo::isr::runtimeEvidenceRunId() + "\","
              "\"runToken\":\"" + convo::isr::evidenceRunTokenForScope(convo::isr::currentEvidenceScopeId()) + "\","
              "\"generatedAtNs\":0,\"publishTicket\":" + std::to_string(assessmentTicket) + ",\"status\":\"valid\"}");
    const auto invalid = convo::isr::ClosureArtifactStore::instance()
                             .inspectAndEnsurePlaceholder(assessmentPath, std::string_view {});
    check(!invalid.measured && invalid.reason == "generated_at_missing",
          "T17 assess zero generatedAtNs", invalid.reason);

    const auto assessTicketAfter = convo::isr::ClosureArtifactStore::instance().counters();
    check(assessTicketAfter.generatedAtMissing >= assessTicketBefore.generatedAtMissing + 1,
          "T17 generatedAtMissing counter");
    check(assessTicketAfter.generatedAtInvalid >= assessTicketBefore.generatedAtInvalid + 1,
          "T17 generatedAtInvalid counter");
}

// T20: 2 スレッドが同じ Store に書いても tmp を取り違えない。
void testT20TmpIsolation(const std::filesystem::path& dir)
{
    const auto pathA = dir / "a" / "closure_graph.json";
    const auto pathB = dir / "b" / "closure_graph.json";

    const auto ticketA = convo::isr::acquireEvidenceTicket();
    const auto ticketB = convo::isr::acquireEvidenceTicket();
    const auto slotA = prepareSlot(pathA, ticketA);
    const auto slotB = prepareSlot(pathB, ticketB);

    const auto storeBefore = convo::isr::ClosureArtifactStore::instance().counters();

    std::thread writerA ([&]
    {
        for (int i = 0; i < 500; ++i)
        {
            const auto ticket = convo::isr::acquireEvidenceTicket();
            auto expected = makeExpectation(ticket, static_cast<std::uint32_t>(i + 1));
            convo::isr::ClosureArtifactStore::instance()
                .writeMeasured("{ this is not json", expected, slotA, pathA);
        }
    });

    std::thread writerB ([&]
    {
        for (int i = 0; i < 500; ++i)
        {
            const auto ticket = convo::isr::acquireEvidenceTicket();
            convo::isr::ClosureArtifactStore::instance().notePublishedTicket(slotB, ticket);
            const auto expected = makeExpectation(ticket, static_cast<std::uint32_t>(i + 1));
            convo::isr::ClosureArtifactStore::instance()
                .writeMeasured(renderClosureJson(expected), expected, slotB, pathB);
        }
    });

    writerA.join();
    writerB.join();

    const auto textB = readFile(pathB);
    check(!textB.empty(), "T20 writer B artifact exists");
    check(textB.find("\"schema\":\"closure_graph_v1\"") != std::string::npos,
          "T20 writer B artifact is complete JSON");
    check(textB.find("this is not json") == std::string::npos, "T20 contents do not mix");
    check(!std::filesystem::exists(pathA.string() + ".tmp"), "T20 no tmp left for A");
    check(!std::filesystem::exists(pathB.string() + ".tmp"), "T20 no tmp left for B");

    const auto storeAfter = convo::isr::ClosureArtifactStore::instance().counters();
    check(storeAfter.storeException == storeBefore.storeException, "T20 storeException unchanged");
    check(storeAfter.parseFailure >= storeBefore.parseFailure + 500, "T20 A failures are parse_failure");
}

} // namespace

int main()
{
    // T21b: プロセス開始時の既定 root（process 全体の可変な上書きを持たないため、
    //   前のケースの影響を受けない）。
    {
        const auto defaultRoot = convo::isr::artifactRoot();
        const auto expectedRoot = std::filesystem::current_path() / "evidence";
        check(defaultRoot == expectedRoot, "T21b default artifactRoot",
              defaultRoot.string() + " vs " + expectedRoot.string());
    }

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

    // 1. 実測由来（provenance=runtime・メタデータあり）。
    //    ★ 段階2: closure は Store が所有するため、runToken と publishTicket も必要で、
    //    ticket は slot の latestIssued と一致していなければならない。
    const auto closureTicket = convo::isr::acquireEvidenceTicket();
    const auto closureSlot = prepareSlot(evidence / "closure_graph.json", closureTicket);
    convo::isr::ClosureArtifactExpectation closureExpected;
    closureExpected.runId = convo::isr::runtimeEvidenceRunId();
    closureExpected.runToken = convo::isr::evidenceRunTokenForScope(convo::isr::currentEvidenceScopeId());
    closureExpected.generatedAtNs = 123456789;
    closureExpected.publishTicket = closureTicket;
    closureExpected.closureId = 3u;
    closureExpected.nodeCount = 3u;
    closureExpected.edgeCount = 2u;
    closureExpected.externalMutableDependencies = 0u;
    closureExpected.valid = true;
    writeFile(evidence / "closure_graph.json", renderClosureJson(closureExpected));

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

    // ★ 段階3修正 (Minor 1): retire report は producer が所有し、processToken / runId が
    //   一致するときだけ実測。別 run の artifact を今回 run の実測として扱わない。
    const auto latency = detailFor(manifest, "retire_latency_report.json");
    check(fieldOf(latency, "measured") == "false",
          "A-6 artifact from another run is not measured", fieldOf(latency, "reason"));
    check(fieldOf(latency, "reason") == "run_id_mismatch",
          "A-6b reason=run_id_mismatch", fieldOf(latency, "reason"));
    const auto latencyFile = readFile(evidence / "retire_latency_report.json");
    check(latencyFile.find("\"runId\":\"run-other\"") != std::string::npos,
          "A-6c existing runId is not overwritten");
    check(latencyFile.find("987654321") != std::string::npos,
          "A-6d existing generatedAtNs is not overwritten");

    // 同一 run・同一 process token なら実測として扱う（限界の明示）。
    {
        const auto sameDir = root / "a6";
        std::error_code mkEc;
        std::filesystem::create_directories(sameDir, mkEc);
        writeFile(sameDir / "retire_latency_report.json",
                  "{\"schema\":\"retire_latency_report_v1\",\"provenance\":\"runtime\","
                  "\"runId\":\"" + convo::isr::runtimeEvidenceRunId() + "\","
                  "\"processToken\":\"" + convo::isr::evidenceProcessToken() + "\","
                  "\"generatedAtNs\":987654321,\"status\":\"measured\"}");
        convo::isr::EvidenceExporter sameRunExporter;
        sameRunExporter.exportEvidence(nullptr, 0, /*forceFullEvidence=*/true, sameDir);
        const auto sameManifest = readFile(sameDir / "evidence_manifest.json");
        check(fieldOf(detailFor(sameManifest, "retire_latency_report.json"), "measured") == "true",
              "A-6e same run and same process token is measured");
    }

    // ★ 段階4: payload tier report も producer 所有。processToken / runId を独立に照合する。
    {
        const auto payloadDir = root / "a6p";
        std::error_code mkEc;
        std::filesystem::create_directories(payloadDir, mkEc);

        const auto payloadBody = [](const std::string& runId, const std::string& token) {
            return std::string("{\"artifact\":\"payload_tier_report.json\","
                               "\"schema\":\"payload_tier_report_v1\",\"provenance\":\"runtime\","
                               "\"status\":\"generated\",\"violations\":0,\"rtLocalLeaks\":0,"
                               "\"measurementComplete\":true,\"transitionObserved\":false,"
                               "\"topologyPublishCount\":1,\"families\":[],"
                               "\"runId\":\"" + runId + "\","
                               "\"processToken\":\"" + token + "\","
                               "\"generatedAtNs\":987654321}");
        };

        writeFile(payloadDir / "payload_tier_report.json",
                  payloadBody(convo::isr::runtimeEvidenceRunId(), convo::isr::evidenceProcessToken()));

        convo::isr::EvidenceExporter payloadExporter;
        payloadExporter.exportEvidence(nullptr, 0, /*forceFullEvidence=*/true, payloadDir);
        const auto payloadManifest = readFile(payloadDir / "evidence_manifest.json");
        const auto sameRunPayload = detailFor(payloadManifest, "payload_tier_report.json");
        check(fieldOf(sameRunPayload, "measured") == "true",
              "A-6f payload report of this run is measured", fieldOf(sameRunPayload, "reason"));
        check(fieldOf(sameRunPayload, "source") == "runtime",
              "A-6g payload report source is runtime", fieldOf(sameRunPayload, "source"));

        // (a) 別プロセスの token は stale。
        writeFile(payloadDir / "payload_tier_report.json",
                  payloadBody(convo::isr::runtimeEvidenceRunId(), "1-deadbeefdeadbeef"));
        payloadExporter.exportEvidence(nullptr, 0, /*forceFullEvidence=*/true, payloadDir);
        const auto stalePayload = detailFor(readFile(payloadDir / "evidence_manifest.json"),
                                            "payload_tier_report.json");
        check(fieldOf(stalePayload, "measured") == "false",
              "A-6h stale payload process token is not measured");
        check(fieldOf(stalePayload, "reason") == "stale_process_token",
              "A-6i stale payload reason", fieldOf(stalePayload, "reason"));

        // (b) 別 run の runId は実測にしない。metadata も書き換えない。
        writeFile(payloadDir / "payload_tier_report.json",
                  payloadBody("run-other", convo::isr::evidenceProcessToken()));
        payloadExporter.exportEvidence(nullptr, 0, /*forceFullEvidence=*/true, payloadDir);
        const auto otherRunPayload = detailFor(readFile(payloadDir / "evidence_manifest.json"),
                                               "payload_tier_report.json");
        check(fieldOf(otherRunPayload, "measured") == "false",
              "A-6j payload report of another run is not measured");
        check(fieldOf(otherRunPayload, "reason") == "run_id_mismatch",
              "A-6k payload run id mismatch reason", fieldOf(otherRunPayload, "reason"));
        const auto otherRunFile = readFile(payloadDir / "payload_tier_report.json");
        check(otherRunFile.find("\"runId\":\"run-other\"") != std::string::npos,
              "A-6l payload runId is not overwritten");

        // (c) producer 所有: runId / generatedAtNs の無い既存ファイルに metadata を足さない。
        writeFile(payloadDir / "payload_tier_report.json",
                  "{\"artifact\":\"payload_tier_report.json\","
                  "\"schema\":\"payload_tier_report_v1\",\"provenance\":\"runtime\","
                  "\"status\":\"generated\",\"violations\":0}");
        payloadExporter.exportEvidence(nullptr, 0, /*forceFullEvidence=*/true, payloadDir);
        const auto barePayload = detailFor(readFile(payloadDir / "evidence_manifest.json"),
                                           "payload_tier_report.json");
        check(fieldOf(barePayload, "measured") == "false",
              "A-6m payload without run identity is not measured");
        const auto bareFile = readFile(payloadDir / "payload_tier_report.json");
        check(bareFile.find("runId") == std::string::npos,
              "A-6n exporter does not attach runId to the producer-owned payload report");
        check(bareFile.find("generatedAtNs") == std::string::npos,
              "A-6o exporter does not attach generatedAtNs to the payload report");
    }

    const auto mutation = detailFor(manifest, "mutation_fault_trace.json");
    check(fieldOf(mutation, "measured") == "true", "A-7 exporter-authored trace is measured");

    // ── 段階2: closure artifact の鮮度判定と Store の契約 ─────────────────────

    // T2c: exporter は実測 artifact を壊さない（内容 byte 一致・measured 維持）。
    {
        const auto before = readFile(evidence / "closure_graph.json");
        exporter.exportEvidence(nullptr, 0, /*forceFullEvidence=*/true);
        const auto after = readFile(evidence / "closure_graph.json");
        const auto manifest2 = readFile(evidence / "evidence_manifest.json");
        const auto detail = detailFor(manifest2, "closure_graph.json");
        check(before == after, "T2c measured artifact is byte-identical after export");
        check(fieldOf(detail, "measured") == "true", "T2c measured stays true");
        check(fileSizeOf(evidence / "closure_graph.json") == before.size(),
              "T2c artifact size unchanged");
    }

    // T5c: 別 token の artifact は stale（run_token_mismatch）で、内容も mtime も変えない。
    {
        const auto staleDir = root / "t5c";
        const auto stalePath = staleDir / "closure_graph.json";
        const auto ticket = convo::isr::acquireEvidenceTicket();
        prepareSlot(stalePath, ticket);

        const std::string stale =
            "{\"schema\":\"closure_graph_v1\",\"provenance\":\"runtime\","
            "\"runId\":\"" + convo::isr::runtimeEvidenceRunId() + "\","
            "\"runToken\":\"other-process#0\","
            "\"generatedAtNs\":123456789,\"publishTicket\":" + std::to_string(ticket) + ","
            "\"status\":\"valid\",\"closureId\":1,\"nodeCount\":1,\"edgeCount\":0}";
        writeFile(stalePath, stale);

        const auto snapshot = convo::isr::ClosureArtifactStore::instance()
                                  .inspectAndEnsurePlaceholder(stalePath, std::string_view {});
        check(!snapshot.measured, "T5c stale token is not measured");
        check(snapshot.reason == "run_token_mismatch", "T5c reason", snapshot.reason);
        check(readFile(stalePath) == stale, "T5c stale artifact is unchanged");
    }

    // T7b〜T7e: 鮮度判定の各段（欠落・不一致）。
    {
        const auto dir = root / "t7";
        const auto path = dir / "closure_graph.json";
        const auto ticket = convo::isr::acquireEvidenceTicket();
        prepareSlot(path, ticket);

        const auto runId = convo::isr::runtimeEvidenceRunId();
        const auto token = convo::isr::evidenceRunTokenForScope(convo::isr::currentEvidenceScopeId());

        struct Case { const char* id; std::string body; const char* reason; };
        const std::vector<Case> cases {
            { "T7b malformed", "{ not json", "malformed_json" },
            { "T7c unattributed",
              "{\"schema\":\"closure_graph_v1\",\"provenance\":\"unattributed\","
              "\"runId\":\"" + runId + "\",\"runToken\":\"" + token + "\","
              "\"generatedAtNs\":123456789,\"publishTicket\":" + std::to_string(ticket) + ","
              "\"status\":\"valid\"}", "provenance_unattributed" },
            { "T7d runId missing",
              "{\"schema\":\"closure_graph_v1\",\"provenance\":\"runtime\","
              "\"runToken\":\"" + token + "\",\"generatedAtNs\":123456789,"
              "\"publishTicket\":" + std::to_string(ticket) + ",\"status\":\"valid\"}",
              "run_id_missing" },
            { "T7e runId mismatch",
              "{\"schema\":\"closure_graph_v1\",\"provenance\":\"runtime\","
              "\"runId\":\"other-run\",\"runToken\":\"" + token + "\","
              "\"generatedAtNs\":123456789,\"publishTicket\":" + std::to_string(ticket) + ","
              "\"status\":\"valid\"}", "run_id_mismatch" },
        };

        for (const auto& c : cases)
        {
            writeFile(path, c.body);
            const auto snapshot = convo::isr::ClosureArtifactStore::instance()
                                      .inspectAndEnsurePlaceholder(path, std::string_view {});
            check(!snapshot.measured && snapshot.reason == c.reason, c.id, snapshot.reason);
        }
    }

    testT12aWriteOrder(root / "t12a");
    testT16Interleaved(root / "t16");
    testT17GeneratedAt(root / "t17");
    testT20TmpIsolation(root / "t20");

    std::filesystem::current_path(std::filesystem::temp_directory_path());
    std::filesystem::remove_all(root, ec);

    if (gFailures == 0) {
        std::printf("\n=== ALL TESTS PASSED ===\n");
        return EXIT_SUCCESS;
    }
    std::printf("\n=== %d TEST(S) FAILED ===\n", gFailures);
    return EXIT_FAILURE;
}
