// RetireLatencyReportTests.cpp
// ★ B-11 段階3: retire_latency_report.json の実測 producer 契約（R3-01〜R3-12）。
//
// 実行: AudioEngineHarness.exe --retire-latency-report
//   エンジン・スレッド・デバイスを起動しない。recorder はこのプロセスの singleton を
//   reset() して直接駆動する（RT も publish も走らない静止状態なので reset 契約を満たす）。
//
// この test は「測定の正しさ」と「性能の合否」を分けて検査する。
//   measured / withinThreshold=true は 59 観測以上・pending 0・overflow 0・最大 50ms 以下
//   のときだけ。測定不能（記録 0 件）は not_measured とし、0 値の合格にしない。

#include "audioengine/ISRDebugRuntime.h"
#include "audioengine/ISREvidenceExporter.h"
#include "audioengine/ISREvidenceRunIdentity.h"
#include "audioengine/ISRHB.h"
#include "audioengine/ISRRetireLatency.h"
#include "audioengine/ISRRetireLatencyReport.h"
#include "AudioEngineHarness.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined (_WIN32)
#include <windows.h>
#endif

namespace {

int g_checks = 0;
int g_failures = 0;

void check (bool ok, const char* id, const std::string& detail = {})
{
    ++g_checks;

    if (ok)
    {
        std::printf ("[R3] PASS %s%s%s\n", id, detail.empty() ? "" : " ", detail.c_str());
    }
    else
    {
        ++g_failures;
        std::printf ("[R3] FAIL %s%s%s\n", id, detail.empty() ? "" : " ", detail.c_str());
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

// keyPos は key の開き引用符の位置。その直後の値を生トークンで返す。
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

std::string jsonString (const std::string& json, const std::string& key, std::size_t from = 0)
{
    const auto pos = json.find ("\"" + key + "\"", from);
    return pos == std::string::npos ? std::string {} : tokenAfterKey (json, pos);
}

long long jsonInt (const std::string& json, const std::string& key, std::size_t from = 0)
{
    const auto token = jsonString (json, key, from);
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

bool jsonBool (const std::string& json, const std::string& key, std::size_t from = 0)
{
    return jsonString (json, key, from) == "true";
}

// 同じ name を持つ最初の entry（manifest の artifactDetail / HB の scenarioResults）の位置。
std::size_t findNamedEntry (const std::string& json, const std::string& name)
{
    const std::string quoted = "\"name\"";
    std::size_t pos = 0;

    while ((pos = json.find (quoted, pos)) != std::string::npos)
    {
        if (tokenAfterKey (json, pos) == name)
            return pos;

        pos += quoted.size();
    }

    return std::string::npos;
}

struct TempDir
{
    explicit TempDir (const char* tag)
    {
        std::error_code ec;
        const auto base = std::filesystem::temp_directory_path (ec);
        const auto stamp = static_cast<unsigned long long> (
            convo::isr::evidenceNowNs() % 1000000000ull);

        for (int attempt = 0; attempt < 32; ++attempt)
        {
            const auto candidate = base / ("convopeq-" + std::string (tag) + "-"
                                           + std::to_string (stamp) + "-"
                                           + std::to_string (attempt));
            std::error_code mkEc;
            if (std::filesystem::create_directories (candidate, mkEc) && ! mkEc)
            {
                path = candidate;
                break;
            }
        }
    }

    ~TempDir()
    {
        // 証跡を目視確認したいときだけ残す（既定は削除）。
        if (std::getenv ("CONVOPEQ_R3_KEEP_DIRS") != nullptr)
        {
            std::printf ("[R3] kept %s\n", path.string().c_str());
            std::fflush (stdout);
            return;
        }

        std::error_code ec;
        if (! path.empty())
            std::filesystem::remove_all (path, ec);
    }

    TempDir (const TempDir&) = delete;
    TempDir& operator= (const TempDir&) = delete;

    std::filesystem::path path;
};

// emitViolationReport / exporter の一部は current_path()/evidence に書く（既存仕様）。
// テストがリポジトリの evidence/ を汚さないよう、実行中だけ作業ディレクトリを移す。
// ★ 段階3修正 (Major 3): 移動できなかったことを握り潰さない。moved が false のまま
//   テスト本体を実行すると、リポジトリの evidence/ を書き換えてしまうため、
//   呼出し側は moved を確認して中断する（fail-closed）。復元も明示的に検証できるよう
//   restoreNow() を持つ。
struct ScopedWorkingDirectory
{
    explicit ScopedWorkingDirectory (const std::filesystem::path& next)
    {
        // 異常系（移動失敗）で中断することを実測するための試験用の縫い目。
        if (std::getenv ("CONVOPEQ_R3_CWD_FAILURE") != nullptr)
            return;

        std::error_code ec;
        saved = std::filesystem::current_path (ec);
        if (ec)
            return;

        if (next.empty())
            return;

        std::error_code mkEc;
        if (! std::filesystem::is_directory (next, mkEc) || mkEc)
            return;

        std::filesystem::current_path (next, ec);
        moved = ! ec;
    }

    // 復元できたかを返す（失敗検出）。移動していない場合は何もしない（成功扱い）。
    bool restoreNow() noexcept
    {
        if (! moved)
            return true;

        std::error_code ec;
        std::filesystem::current_path (saved, ec);
        if (ec)
            return false;

        moved = false;
        return true;
    }

    ~ScopedWorkingDirectory()
    {
        (void) restoreNow();
    }

    ScopedWorkingDirectory (const ScopedWorkingDirectory&) = delete;
    ScopedWorkingDirectory& operator= (const ScopedWorkingDirectory&) = delete;

    std::filesystem::path saved;
    bool moved = false;
};

// ★ 段階3修正 (Major 3): runId の環境変数も RAII で戻す（早期 return で残留させない）。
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

using Recorder = convo::isr::RetireLatencyRecorder;

struct SlotProbe
{
    unsigned char pad = 0;
};

void resetRecorder()
{
    Recorder::instance().reset();
}

// ★ 段階3修正 (Major 3): 強制証跡モードと recorder の後始末も RAII にする。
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

struct ScopedRecorderReset
{
    ~ScopedRecorderReset()
    {
        resetRecorder();
    }
};

#if defined (_WIN32)
// ★ 段階3修正 (Major 4): rename が「置換」であって「削除して作り直し」でないことを
//   実測するための creation time。MoveFileEx(REPLACE_EXISTING) は置換先の作成時刻を保つ。
bool fileCreationTime (const std::filesystem::path& path, std::uint64_t& out) noexcept
{
    HANDLE handle = ::CreateFileW (path.wstring().c_str(), FILE_READ_ATTRIBUTES,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                   nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        return false;

    BY_HANDLE_FILE_INFORMATION info {};
    const bool ok = ::GetFileInformationByHandle (handle, &info) != 0;
    if (ok)
    {
        out = (static_cast<std::uint64_t> (info.ftCreationTime.dwHighDateTime) << 32)
              | static_cast<std::uint64_t> (info.ftCreationTime.dwLowDateTime);
    }

    ::CloseHandle (handle);
    return ok;
}
#endif

// 1 要求を記録して即完了する（遅延は record→complete の実時間）。
void recordAndComplete (Recorder& recorder, SlotProbe& probe, Recorder::Path path)
{
    recorder.recordRequest (&probe, 1u);
    recorder.recordComplete (&probe, path, convo::RetireDomainId::EngineISR);
}

std::filesystem::path reportPath (const TempDir& dir)
{
    return dir.path / "retire_latency_report.json";
}

// ★ 段階3修正2 (Critical 1): 出力先は DebugRuntime が保持する（proof-scope の引数なし契約）。
//   テストでは root を設定してから引数なしの producer を呼ぶ。
bool emitRetire (convo::isr::DebugRuntime& runtime, const std::filesystem::path& root)
{
    (void) runtime.setEvidenceRoot (root);
    return runtime.emitRetireLatencyReport();
}

void emitFinal (convo::isr::DebugRuntime& runtime, const std::filesystem::path& root)
{
    (void) runtime.setEvidenceRoot (root);
    runtime.emitFinalViolationReport();
}

// ── R3-01: 59 以上の正常観測・最大 50ms 以下・pending 0 ───────────────────────
void testR301()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    std::array<SlotProbe, 60> probes;
    for (auto& p : probes)
        recorder.recordRequest (&p, 1u);
    for (auto& p : probes)
        recorder.recordComplete (&p, Recorder::Path::Queue, convo::RetireDomainId::EngineISR);

    recorder.markShutdownPhase();

    TempDir dir ("r301");
    convo::isr::DebugRuntime runtime;
    const bool written = emitRetire (runtime, dir.path);
    check (written, "R3-01 producer wrote the artifact");

    const auto json = readText (reportPath (dir));
    check (jsonString (json, "status") == "measured", "R3-01 status=measured",
           jsonString (json, "status"));
    check (jsonBool (json, "withinThreshold"), "R3-01 withinThreshold=true");
    check (jsonBool (json, "passed"), "R3-01 passed=true");
    check (jsonInt (json, "observations") >= 59, "R3-01 observations>=59",
           std::to_string (jsonInt (json, "observations")));
    check (jsonInt (json, "maxLatencyNs") <= 50000000, "R3-01 maxLatencyNs<=50ms",
           std::to_string (jsonInt (json, "maxLatencyNs")));
    check (jsonInt (json, "thresholdNs") == 50000000, "R3-01 threshold is 50ms (unchanged)");
    check (jsonInt (json, "requiredObservations") == 59, "R3-01 required is 59 (unchanged)");
    check (jsonString (json, "provenance") == "runtime", "R3-01 provenance=runtime");
    check (jsonString (json, "runId") == convo::isr::runtimeEvidenceRunId(), "R3-01 runId");
    check (jsonInt (json, "pending") == 0, "R3-01 completeness.pending=0");
    check (jsonString (json, "valid") == "true", "R3-01 completeness.stage.valid=true",
           jsonString (json, "valid"));
    check (jsonString (json, "source") == "runtime_stage", "R3-01 stage source=runtime_stage");
}

// ── R3-02: 59 以上の観測・最大 50ms 超（閾値は変えない）────────────────────
void testR302()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    std::array<SlotProbe, 60> probes;
    for (auto& p : probes)
        recorder.recordRequest (&p, 1u);

    std::this_thread::sleep_for (std::chrono::milliseconds (60));

    for (auto& p : probes)
        recorder.recordComplete (&p, Recorder::Path::Queue, convo::RetireDomainId::EngineISR);

    recorder.markShutdownPhase();

    TempDir dir ("r302");
    convo::isr::DebugRuntime runtime;
    check (emitRetire (runtime, dir.path), "R3-02 producer wrote the artifact");

    const auto json = readText (reportPath (dir));
    check (jsonString (json, "status") == "measured", "R3-02 status=measured (measured, not failed)");
    check (! jsonBool (json, "withinThreshold"), "R3-02 withinThreshold=false");
    check (! jsonBool (json, "passed"), "R3-02 passed=false");
    check (jsonString (json, "reason") == "latency_exceeds_threshold", "R3-02 reason",
           jsonString (json, "reason"));
    check (jsonInt (json, "maxLatencyNs") > 50000000, "R3-02 maxLatencyNs>50ms",
           std::to_string (jsonInt (json, "maxLatencyNs")));
    check (jsonInt (json, "thresholdNs") == 50000000, "R3-02 threshold unchanged");
    check (jsonInt (json, "observations") >= 59, "R3-02 observations>=59",
           std::to_string (jsonInt (json, "observations")));
}

// ── R3-03: 観測 58 以下 → insufficient_observations（合格にしない）───────────
void testR303()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    std::array<SlotProbe, 10> probes;
    for (auto& p : probes)
        recordAndComplete (recorder, p, Recorder::Path::Sync);

    recorder.markShutdownPhase();

    TempDir dir ("r303");
    convo::isr::DebugRuntime runtime;
    check (emitRetire (runtime, dir.path), "R3-03 producer wrote the artifact");

    const auto json = readText (reportPath (dir));
    check (jsonString (json, "status") == "measured", "R3-03 status=measured");
    check (jsonString (json, "reason") == "insufficient_observations", "R3-03 reason",
           jsonString (json, "reason"));
    check (! jsonBool (json, "withinThreshold"), "R3-03 withinThreshold=false");
    check (! jsonBool (json, "passed"), "R3-03 passed=false");
    check (jsonInt (json, "observations") == 10, "R3-03 observations=10",
           std::to_string (jsonInt (json, "observations")));
}

// ── R3-04: pending > 0 → incomplete_requests ────────────────────────────────
void testR304()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    std::array<SlotProbe, 60> probes;
    for (auto& p : probes)
        recorder.recordRequest (&p, 1u);

    for (std::size_t i = 0; i + 1u < probes.size(); ++i)
        recorder.recordComplete (&probes[i], Recorder::Path::Drain, convo::RetireDomainId::EngineISR);

    recorder.markShutdownPhase();

    TempDir dir ("r304");
    convo::isr::DebugRuntime runtime;
    check (emitRetire (runtime, dir.path), "R3-04 producer wrote the artifact");

    const auto json = readText (reportPath (dir));
    check (jsonString (json, "reason") == "incomplete_requests", "R3-04 reason",
           jsonString (json, "reason"));
    check (jsonInt (json, "pending") == 1, "R3-04 completeness.pending=1",
           std::to_string (jsonInt (json, "pending")));
    check (! jsonBool (json, "withinThreshold"), "R3-04 withinThreshold=false");
    check (! jsonBool (json, "passed"), "R3-04 passed=false");
}

// ── R3-05: overflow > 0 → observation_overflow ──────────────────────────────
void testR305()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    // kSlots(512) を埋めて 1 件あふれさせる。あふれた要求は観測に含めない。
    std::array<SlotProbe, Recorder::kSlots + 4u> probes;
    std::size_t accepted = 0;

    for (auto& p : probes)
    {
        if (recorder.recordRequest (&p, 1u) != 0u)
            ++accepted;
    }

    for (auto& p : probes)
        recorder.recordComplete (&p, Recorder::Path::Quarantine, convo::RetireDomainId::EngineISR);

    recorder.markShutdownPhase();

    TempDir dir ("r305");
    convo::isr::DebugRuntime runtime;
    check (emitRetire (runtime, dir.path), "R3-05 producer wrote the artifact");

    const auto json = readText (reportPath (dir));
    check (accepted == Recorder::kSlots, "R3-05 recorder accepted exactly kSlots",
           std::to_string (accepted));
    check (jsonInt (json, "overflow") > 0, "R3-05 completeness.overflow>0",
           std::to_string (jsonInt (json, "overflow")));
    check (jsonString (json, "reason") == "observation_overflow", "R3-05 reason",
           jsonString (json, "reason"));
    check (! jsonBool (json, "withinThreshold"), "R3-05 withinThreshold=false");
    check (! jsonBool (json, "passed"), "R3-05 passed=false");
}

// ── R3-06: DrainAll だけが遅い → 通常経路へ混入しない ───────────────────────
void testR306()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    std::array<SlotProbe, 60> probes;
    for (auto& p : probes)
        recordAndComplete (recorder, p, Recorder::Path::Queue);

    SlotProbe drainAllProbe;
    recorder.recordRequest (&drainAllProbe, 1u);
    std::this_thread::sleep_for (std::chrono::milliseconds (60));
    recorder.recordComplete (&drainAllProbe, Recorder::Path::DrainAll,
                             convo::RetireDomainId::EngineISR);

    recorder.markShutdownPhase();

    const auto stage = recorder.runtimeStage();
    const auto drainAllIndex = static_cast<std::size_t> (Recorder::Path::DrainAll);

    TempDir dir ("r306");
    convo::isr::DebugRuntime runtime;
    check (emitRetire (runtime, dir.path), "R3-06 producer wrote the artifact");

    const auto json = readText (reportPath (dir));
    check (stage.paths[drainAllIndex].count == 1, "R3-06 raw stage has one DrainAll sample");
    check (stage.paths[drainAllIndex].maxNs > 50000000, "R3-06 raw DrainAll sample is slow",
           std::to_string (stage.paths[drainAllIndex].maxNs));
    check (json.find ("drainAll") == std::string::npos, "R3-06 drainAll is not listed in paths");
    check (json.find ("queueOverflow") == std::string::npos, "R3-06 queueOverflow is not listed");
    check (jsonInt (json, "observations") == 60, "R3-06 observations exclude DrainAll",
           std::to_string (jsonInt (json, "observations")));
    check (jsonInt (json, "maxLatencyNs") <= 50000000, "R3-06 max excludes DrainAll",
           std::to_string (jsonInt (json, "maxLatencyNs")));
}

// ── R3-07: 経路別 count / max / overThreshold が同じ stage と一致 ───────────
void testR307()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    struct Group
    {
        Recorder::Path path;
        const char* name;
        int count;
    };

    const Group groups[] = {
        {Recorder::Path::Sync, "sync", 10},
        {Recorder::Path::Drain, "drain", 15},
        {Recorder::Path::Queue, "queue", 20},
        {Recorder::Path::Quarantine, "quarantine", 14}
    };

    std::array<SlotProbe, 64> probes;
    std::size_t used = 0;

    for (const auto& group : groups)
    {
        for (int i = 0; i < group.count; ++i)
        {
            auto& probe = probes[used++];
            recorder.recordRequest (&probe, 1u);
            recorder.recordComplete (&probe, group.path, convo::RetireDomainId::EngineISR);
        }
    }

    recorder.markShutdownPhase();

    const auto stage = recorder.runtimeStage();
    std::uint64_t expectedMax = 0;
    for (const auto& group : groups)
        expectedMax = (std::max) (expectedMax, stage.paths[static_cast<std::size_t> (group.path)].maxNs);

    TempDir dir ("r307");
    convo::isr::DebugRuntime runtime;
    check (emitRetire (runtime, dir.path), "R3-07 producer wrote the artifact");

    const auto json = readText (reportPath (dir));

    for (const auto& group : groups)
    {
        const auto index = static_cast<std::size_t> (group.path);
        const auto entryPos = findNamedEntry (json, group.name);
        const bool found = entryPos != std::string::npos;
        check (found, (std::string ("R3-07 path entry ") + group.name).c_str());

        if (! found)
            continue;

        check (jsonInt (json, "count", entryPos) == static_cast<long long> (stage.paths[index].count),
               (std::string ("R3-07 count ") + group.name).c_str(),
               std::to_string (jsonInt (json, "count", entryPos)));
        check (jsonInt (json, "overThreshold", entryPos)
                   == static_cast<long long> (stage.paths[index].overThreshold),
               (std::string ("R3-07 overThreshold ") + group.name).c_str());
        check (jsonInt (json, "maxNs", entryPos) == static_cast<long long> (stage.paths[index].maxNs),
               (std::string ("R3-07 maxNs ") + group.name).c_str());
    }

    check (jsonInt (json, "observations") == 59, "R3-07 observations is the normal-path sum",
           std::to_string (jsonInt (json, "observations")));
    check (jsonInt (json, "maxLatencyNs") == static_cast<long long> (expectedMax),
           "R3-07 maxLatencyNs matches the stage max");

    // HB レポートの経路別集計と同じ値を参照していること（同一 snapshot）。
    TempDir hbDir ("r307hb");
    convo::isr::HBVerifierRuntime verifier;
    verifier.emitViolationReport (hbDir.path / "hb_violation_report.json");
    const auto hb = readText (hbDir.path / "hb_violation_report.json");
    const auto hbRuntimePos = hb.find ("\"runtime\": {");
    check (hbRuntimePos != std::string::npos, "R3-07 HB report has the runtime stage section");
}

// ── R3-08: 記録 0 件 → not_measured（0 値で PASS しない）────────────────────
void testR308()
{
    resetRecorder();

    TempDir dir ("r308");
    convo::isr::DebugRuntime runtime;
    check (emitRetire (runtime, dir.path), "R3-08 producer wrote the artifact");

    const auto json = readText (reportPath (dir));
    check (jsonString (json, "status") == "not_measured", "R3-08 status=not_measured",
           jsonString (json, "status"));
    check (jsonString (json, "reason") == "recorder_no_requests", "R3-08 reason",
           jsonString (json, "reason"));
    check (! jsonBool (json, "withinThreshold"), "R3-08 withinThreshold=false");
    check (! jsonBool (json, "passed"), "R3-08 passed=false");
    check (jsonInt (json, "observations") == 0, "R3-08 observations=0");
    check (jsonString (json, "source") == "unavailable", "R3-08 stage source=unavailable");

    // manifest も実測として扱わない。
    convo::isr::EvidenceExporter exporter;
    exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, dir.path);
    const auto manifest = readText (dir.path / "evidence_manifest.json");
    const auto entryPos = findNamedEntry (manifest, "retire_latency_report.json");
    check (entryPos != std::string::npos, "R3-08 manifest has the artifact entry");
    check (! jsonBool (manifest, "measured", entryPos), "R3-08 manifest measured=false",
           jsonString (manifest, "reason", entryPos));
}

// ── R3-09: Debug / CI / force-evidence → 生成 + manifest detail が実測 ──────
void testR309()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    std::array<SlotProbe, 60> probes;
    for (auto& p : probes)
        recorder.recordRequest (&p, 1u);
    for (auto& p : probes)
        recorder.recordComplete (&p, Recorder::Path::Sync, convo::RetireDomainId::EngineISR);
    recorder.markShutdownPhase();

    TempDir dir ("r309");
    convo::isr::DebugRuntime runtime;
    check (emitRetire (runtime, dir.path), "R3-09 producer wrote the artifact");

    convo::isr::EvidenceExporter exporter;
    exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, dir.path);

    const auto manifest = readText (dir.path / "evidence_manifest.json");
    const auto entryPos = findNamedEntry (manifest, "retire_latency_report.json");
    check (entryPos != std::string::npos, "R3-09 manifest has the artifact entry");

    check (jsonString (manifest, "exists", entryPos) == "true", "R3-09 manifest exists=true");
    check (jsonBool (manifest, "measured", entryPos), "R3-09 manifest measured=true",
           jsonString (manifest, "reason", entryPos));
    check (jsonString (manifest, "provenance", entryPos) == "runtime",
           "R3-09 manifest provenance=runtime");
    check (jsonString (manifest, "status", entryPos) == "measured",
           "R3-09 manifest status=measured");

    const auto artifact = readText (reportPath (dir));
    check (jsonString (artifact, "runId") == jsonString (manifest, "runId"),
           "R3-09 artifact runId equals the manifest runId",
           jsonString (artifact, "runId"));

    // exporter は実測 artifact を書き換えない（byte 一致）。
    const auto fingerprint = artifact;
    exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, dir.path);
    check (readText (reportPath (dir)) == fingerprint, "R3-09 exporter keeps the artifact intact");
}

// ── R3-10: 通常 Release（force 無効）は証跡 I/O をしない ────────────────────
void testR310()
{
    check (! convo::isr::isEvidenceEmissionEnabledForMode ("Release", false),
           "R3-10 normal Release does not emit evidence");
    check (convo::isr::isEvidenceEmissionEnabledForMode ("Release", true),
           "R3-10 force-evidence Release does emit");
    check (convo::isr::isEvidenceEmissionEnabledForMode ("Debug", false),
           "R3-10 Debug emits evidence");
    check (convo::isr::isEvidenceEmissionEnabledForMode ("CI", false),
           "R3-10 CI emits evidence");

    // この binary が Release 構成のときは、force 無効で実際に書かないことも確認する。
    convo::isr::DebugRuntime runtime;
    const std::string buildMode = runtime.evidenceBuildModeName();

    if (buildMode != "Release")
    {
        check (convo::isr::isEvidenceEmissionEnabledForMode (buildMode, false),
               "R3-10 this build emits evidence without force", buildMode);
        return;
    }

    convo::isr::setForceEvidenceEmission (false);

    TempDir dir ("r310");
    const bool written = emitRetire (runtime, dir.path);
    std::error_code ec;
    const bool exists = std::filesystem::exists (reportPath (dir), ec);

    convo::isr::setForceEvidenceEmission (true);

    check (! written, "R3-10 normal Release producer does not write");
    check (! exists, "R3-10 normal Release leaves no retire_latency_report.json");
}

// ── R3-11: 書込み失敗 → stale を実測扱いしない ──────────────────────────────
void testR311()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    std::array<SlotProbe, 60> probes;
    for (auto& p : probes)
        recorder.recordRequest (&p, 1u);
    for (auto& p : probes)
        recorder.recordComplete (&p, Recorder::Path::Queue, convo::RetireDomainId::EngineISR);
    recorder.markShutdownPhase();

    TempDir dir ("r311");
    const auto target = reportPath (dir);

    // 前回 run の「measured」を装った stale artifact を置く。
    const auto stale = std::string ("{\"artifact\":\"retire_latency_report.json\",")
        + "\"schema\":\"retire_latency_report_v1\",\"status\":\"measured\","
        + "\"provenance\":\"runtime\",\"runId\":\"previous-run\",\"generatedAtNs\":123,"
        + "\"thresholdNs\":50000000,\"requiredObservations\":59,\"observations\":99,"
        + "\"maxLatencyNs\":1,\"withinThreshold\":true,\"passed\":true,\"reason\":\"\"}";
    check (writeText (target, stale), "R3-11 stale artifact planted");

    // temp のパスをディレクトリで塞ぎ、書込みを失敗させる。
    std::error_code ec;
    std::filesystem::create_directories (std::filesystem::path (target.string() + ".tmp"), ec);

    convo::isr::DebugRuntime runtime;
    const bool written = emitRetire (runtime, dir.path);
    check (! written, "R3-11 producer reports failure");
    check (! std::filesystem::exists (target, ec), "R3-11 stale artifact is removed",
           std::filesystem::exists (target, ec) ? "still exists" : "");

    // manifest は実測成功として扱わない（exporter が placeholder を書く）。
    convo::isr::EvidenceExporter exporter;
    exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, dir.path);
    const auto manifest = readText (dir.path / "evidence_manifest.json");
    const auto entryPos = findNamedEntry (manifest, "retire_latency_report.json");
    check (entryPos != std::string::npos, "R3-11 manifest has the artifact entry");
    check (! jsonBool (manifest, "measured", entryPos), "R3-11 manifest measured=false",
           jsonString (manifest, "reason", entryPos));
}

// ── R3-12: HB レポートと retire レポートの一致 ──────────────────────────────
void testR312()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    std::array<SlotProbe, 60> probes;
    for (auto& p : probes)
        recorder.recordRequest (&p, 1u);

    std::this_thread::sleep_for (std::chrono::milliseconds (60));

    for (auto& p : probes)
        recorder.recordComplete (&p, Recorder::Path::Queue, convo::RetireDomainId::EngineISR);

    recorder.markShutdownPhase();

    TempDir dir ("r312");
    convo::isr::HBVerifierRuntime verifier;
    verifier.emitViolationReport (dir.path / "hb_violation_report.json");

    convo::isr::DebugRuntime runtime;
    check (emitRetire (runtime, dir.path), "R3-12 producer wrote the artifact");

    const auto hb = readText (dir.path / "hb_violation_report.json");
    const auto retire = readText (reportPath (dir));
    const auto scenarioPos = findNamedEntry (hb, "retire_delay");
    check (scenarioPos != std::string::npos, "R3-12 HB report has retire_delay");

    check (jsonInt (retire, "thresholdNs") == jsonInt (hb, "thresholdNs"),
           "R3-12 threshold matches",
           std::to_string (jsonInt (retire, "thresholdNs")));
    check (jsonInt (retire, "requiredObservations") == jsonInt (hb, "required"),
           "R3-12 required matches",
           std::to_string (jsonInt (retire, "requiredObservations")));
    check (jsonInt (retire, "observations") == jsonInt (hb, "observations", scenarioPos),
           "R3-12 observations match",
           std::to_string (jsonInt (retire, "observations")));
    check (jsonInt (retire, "maxLatencyNs") == jsonInt (hb, "maxLatencyNs", scenarioPos),
           "R3-12 maxLatency matches",
           std::to_string (jsonInt (retire, "maxLatencyNs")));

    const auto hbResult = jsonString (hb, "result", scenarioPos);
    check ((hbResult == "pass") == jsonBool (retire, "passed"), "R3-12 passed matches",
           hbResult);
    check (jsonString (retire, "reason") == jsonString (hb, "reason", scenarioPos),
           "R3-12 reason matches",
           jsonString (retire, "reason"));

    // Stage B 相当の遅延は「測定成功・性能不合格」として出る。
    check (jsonString (retire, "status") == "measured", "R3-12 status=measured");
    check (! jsonBool (retire, "withinThreshold"), "R3-12 withinThreshold=false is intended");
}

// ── R3-13: stage が valid でも記録 0 件なら not_measured（Major 1 の回帰） ────
//   markShutdownPhase() は記録が 0 件でも runtime stage を valid にする。この状態を
//   「計測できた」と誤認すると、0 値が insufficient_observations として測定扱いになる。
void testR313()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    // 記録を 1 件も作らずに runtime stage だけを確定させる。
    recorder.markShutdownPhase();

    TempDir dir ("r313");
    convo::isr::DebugRuntime runtime;
    check (emitRetire (runtime, dir.path), "R3-13 producer wrote the artifact");

    const auto json = readText (reportPath (dir));
    check (jsonString (json, "status") == "not_measured", "R3-13 stage valid but no records is not_measured",
           jsonString (json, "status"));
    check (jsonString (json, "reason") == "recorder_no_requests", "R3-13 reason=recorder_no_requests",
           jsonString (json, "reason"));
    // 前提: recorder 側の stage は valid（0 件でも valid になる）。ここを根拠にすると
    // 0 件 run が「測定済み」になってしまうのが Major 1 の欠陥だった。
    check (Recorder::instance().runtimeStage().valid,
           "R3-13 premise: recorder stage is valid even with 0 records");
    check (! jsonBool (json, "valid"), "R3-13 report does not claim a runtime stage measurement");
    check (jsonString (json, "source") == "unavailable", "R3-13 report stage source=unavailable",
           jsonString (json, "source"));
    check (jsonInt (json, "observations") == 0, "R3-13 observations=0");
    check (! jsonBool (json, "withinThreshold"), "R3-13 withinThreshold=false");
    check (! jsonBool (json, "passed"), "R3-13 passed=false");

    convo::isr::EvidenceExporter exporter;
    exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, dir.path);
    const auto manifest = readText (dir.path / "evidence_manifest.json");
    const auto entryPos = findNamedEntry (manifest, "retire_latency_report.json");
    check (entryPos != std::string::npos, "R3-13 manifest has the artifact entry");
    check (! jsonBool (manifest, "measured", entryPos), "R3-13 manifest measured=false",
           jsonString (manifest, "reason", entryPos));
}

// ── R3-14: HB レポートが無くても最終 retire レポートを書く（Major 2A） ───────
void testR314()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    std::array<SlotProbe, 60> probes;
    for (auto& p : probes)
        recorder.recordRequest (&p, 1u);
    for (auto& p : probes)
        recorder.recordComplete (&p, Recorder::Path::Queue, convo::RetireDomainId::EngineISR);
    recorder.markShutdownPhase();

    TempDir dir ("r314");
    convo::isr::DebugRuntime runtime;
    emitFinal (runtime, dir.path);

    std::error_code ec;
    check (std::filesystem::exists (reportPath (dir), ec),
           "R3-14 final emitter writes the retire report without an HB report");
    check (! std::filesystem::exists (dir.path / "hb_violation_report.json", ec),
           "R3-14 final emitter does not invent an HB report");

    const auto json = readText (reportPath (dir));
    check (jsonString (json, "status") == "measured", "R3-14 status=measured", jsonString (json, "status"));
    check (jsonBool (json, "withinThreshold"), "R3-14 withinThreshold=true for 60 fast observations");
    check (jsonString (json, "runId") == convo::isr::runtimeEvidenceRunId(),
           "R3-14 runId is this run's id", jsonString (json, "runId"));
}

// ── R3-15: 出力先は渡した root。current_path()/evidence を使わない（Major 2C） ─
void testR315()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    std::array<SlotProbe, 30> probes;
    for (auto& p : probes)
        recorder.recordRequest (&p, 1u);
    for (auto& p : probes)
        recorder.recordComplete (&p, Recorder::Path::Sync, convo::RetireDomainId::EngineISR);
    recorder.markShutdownPhase();

    TempDir first ("r315a");
    TempDir second ("r315b");

    convo::isr::DebugRuntime runtime;
    check (emitRetire (runtime, first.path), "R3-15 first root written");
    const auto firstContent = readText (reportPath (first));
    check (emitRetire (runtime, second.path), "R3-15 second root written");

    std::error_code ec;
    check (std::filesystem::exists (reportPath (first), ec), "R3-15 artifact exists in the first root");
    check (std::filesystem::exists (reportPath (second), ec), "R3-15 artifact exists in the second root");

    const auto cwdEvidence = std::filesystem::current_path() / "evidence" / "retire_latency_report.json";
    check (! std::filesystem::exists (cwdEvidence, ec),
           "R3-15 current_path()/evidence is not used");

    // 2 回目の出力で 1 回目の内容が書き換わらない（root ごとに独立）。
    check (! firstContent.empty() && readText (reportPath (first)) == firstContent,
           "R3-15 first root content is not rewritten by the second root");
}

// ── R3-16: 別プロセス / 別 run の artifact を今回 run の実測にしない（修正4） ──
void testR316()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    std::array<SlotProbe, 60> probes;
    for (auto& p : probes)
        recorder.recordRequest (&p, 1u);
    for (auto& p : probes)
        recorder.recordComplete (&p, Recorder::Path::Sync, convo::RetireDomainId::EngineISR);
    recorder.markShutdownPhase();

    const auto runId = convo::isr::runtimeEvidenceRunId();
    const auto token = convo::isr::evidenceProcessToken();

    // runIdIn が空なら runId 自体を書かない（欠落ケース）。tokenIn も同様。
    const auto makeArtifact = [](const std::string& runIdIn, const std::string& tokenIn)
    {
        std::string json = "{\"artifact\":\"retire_latency_report.json\","
            "\"schema\":\"retire_latency_report_v1\",\"status\":\"measured\","
            "\"provenance\":\"runtime\",";
        if (! runIdIn.empty())
            json += "\"runId\":\"" + runIdIn + "\",";
        if (! tokenIn.empty())
            json += "\"processToken\":\"" + tokenIn + "\",";
        json += "\"generatedAtNs\":987654321,\"thresholdNs\":50000000,\"requiredObservations\":59,"
                "\"observations\":99,\"maxLatencyNs\":1,\"withinThreshold\":true,\"passed\":true,"
                "\"reason\":\"\"}";
        return json;
    };

    // (a) runId は同じだが別プロセスが書いた artifact → stale。
    {
        TempDir dir ("r316a");
        const auto planted = makeArtifact (runId, "other-process-token");
        check (writeText (reportPath (dir), planted), "R3-16a planted another process's artifact");

        convo::isr::EvidenceExporter exporter;
        exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, dir.path);

        const auto manifest = readText (dir.path / "evidence_manifest.json");
        const auto entryPos = findNamedEntry (manifest, "retire_latency_report.json");
        check (entryPos != std::string::npos, "R3-16a manifest has the artifact entry");
        check (! jsonBool (manifest, "measured", entryPos), "R3-16a another process's artifact is not measured",
               jsonString (manifest, "reason", entryPos));
        check (jsonString (manifest, "reason", entryPos) == "stale_process_token",
               "R3-16a reason=stale_process_token", jsonString (manifest, "reason", entryPos));
        check (readText (reportPath (dir)) == planted,
               "R3-16a exporter does not rewrite the stale artifact");
    }

    // (b) processToken を持たない旧 artifact で runId が違う → 別 run。
    {
        TempDir dir ("r316b");
        const auto planted = makeArtifact ("previous-run", "");
        check (writeText (reportPath (dir), planted), "R3-16b planted a previous run's artifact");

        convo::isr::EvidenceExporter exporter;
        exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, dir.path);

        const auto manifest = readText (dir.path / "evidence_manifest.json");
        const auto entryPos = findNamedEntry (manifest, "retire_latency_report.json");
        check (! jsonBool (manifest, "measured", entryPos), "R3-16b previous run's artifact is not measured",
               jsonString (manifest, "reason", entryPos));
        check (jsonString (manifest, "reason", entryPos) == "run_id_mismatch",
               "R3-16b reason=run_id_mismatch", jsonString (manifest, "reason", entryPos));
    }

    // (c) 同一プロセス・同一 run の artifact は measured。
    {
        TempDir dir ("r316c");
        const auto planted = makeArtifact (runId, token);
        check (writeText (reportPath (dir), planted), "R3-16c planted this process's artifact");

        convo::isr::EvidenceExporter exporter;
        exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, dir.path);

        const auto manifest = readText (dir.path / "evidence_manifest.json");
        const auto entryPos = findNamedEntry (manifest, "retire_latency_report.json");
        check (jsonBool (manifest, "measured", entryPos),
               "R3-16c same process and same run stays measured",
               jsonString (manifest, "reason", entryPos));
    }

    // (d) 同一プロセスだが runId が違う → 別 run（token が一致しても実測にしない）。
    {
        TempDir dir ("r316d");
        const auto planted = makeArtifact ("another-run", token);
        check (writeText (reportPath (dir), planted), "R3-16d planted another run's artifact");

        convo::isr::EvidenceExporter exporter;
        exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, dir.path);

        const auto manifest = readText (dir.path / "evidence_manifest.json");
        const auto entryPos = findNamedEntry (manifest, "retire_latency_report.json");
        check (! jsonBool (manifest, "measured", entryPos),
               "R3-16d same process but another runId is not measured",
               jsonString (manifest, "reason", entryPos));
        check (jsonString (manifest, "reason", entryPos) == "run_id_mismatch",
               "R3-16d reason=run_id_mismatch", jsonString (manifest, "reason", entryPos));
    }

    // (e) processToken も runId も違う → stale（token を先に判定する）。
    {
        TempDir dir ("r316e");
        const auto planted = makeArtifact ("another-run", "other-process-token");
        check (writeText (reportPath (dir), planted), "R3-16e planted another process and run");

        convo::isr::EvidenceExporter exporter;
        exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, dir.path);

        const auto manifest = readText (dir.path / "evidence_manifest.json");
        const auto entryPos = findNamedEntry (manifest, "retire_latency_report.json");
        check (! jsonBool (manifest, "measured", entryPos),
               "R3-16e another process and run is not measured");
        check (jsonString (manifest, "reason", entryPos) == "stale_process_token",
               "R3-16e reason=stale_process_token", jsonString (manifest, "reason", entryPos));
    }

    // (f) runId が欠落 → fail-closed（measured にしない）。
    {
        TempDir dir ("r316f");
        const auto planted = makeArtifact ("", token);
        check (writeText (reportPath (dir), planted), "R3-16f planted an artifact without runId");

        convo::isr::EvidenceExporter exporter;
        exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, dir.path);

        const auto manifest = readText (dir.path / "evidence_manifest.json");
        const auto entryPos = findNamedEntry (manifest, "retire_latency_report.json");
        check (! jsonBool (manifest, "measured", entryPos),
               "R3-16f missing runId is not measured",
               jsonString (manifest, "reason", entryPos));
        check (jsonString (manifest, "reason", entryPos) == "runtime_metadata_missing",
               "R3-16f reason=runtime_metadata_missing", jsonString (manifest, "reason", entryPos));
    }
}

// ── R3-17: 最終 artifact と manifest の status / measured / runId が一致 ─────
void testR317()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    std::array<SlotProbe, 60> probes;
    for (auto& p : probes)
        recorder.recordRequest (&p, 1u);
    for (auto& p : probes)
        recorder.recordComplete (&p, Recorder::Path::Queue, convo::RetireDomainId::EngineISR);
    recorder.markShutdownPhase();

    TempDir dir ("r317");
    convo::isr::DebugRuntime runtime;
    emitFinal (runtime, dir.path);          // 最終（HB 無し）

    // 最終 artifact を書いた後に manifest を作る（engine の終了処理と同じ順序）。
    convo::isr::EvidenceExporter exporter;
    exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, dir.path);

    const auto artifact = readText (reportPath (dir));
    const auto manifest = readText (dir.path / "evidence_manifest.json");
    const auto entryPos = findNamedEntry (manifest, "retire_latency_report.json");
    check (entryPos != std::string::npos, "R3-17 manifest has the artifact entry");

    check (jsonString (manifest, "status", entryPos) == jsonString (artifact, "status"),
           "R3-17 manifest status matches the final artifact",
           jsonString (manifest, "status", entryPos));
    check (jsonBool (manifest, "measured", entryPos)
               == (jsonString (artifact, "status") == "measured"),
           "R3-17 manifest measured matches the final artifact");
    check (jsonString (manifest, "runId") == jsonString (artifact, "runId"),
           "R3-17 manifest runId matches the final artifact",
           jsonString (manifest, "runId"));
    check (jsonInt (manifest, "generatedAtNs") >= jsonInt (artifact, "generatedAtNs"),
           "R3-17 manifest is not older than the final artifact",
           std::to_string (jsonInt (manifest, "generatedAtNs")));
}

// ── R3-18: Debug フィルタ（producer report を含む・含まないものは含まない） ─────
void testR318()
{
    const char* included[] = {
        "closure_graph.json",
        "mutation_fault_trace.json",
        "hb_graph_trace.json",
        "shutdown_trace.json",
        "retire_timeline.json",
        "retire_latency_report.json",
        // ★ 段階4: payload tier report も producer が測る artifact として収録する。
        "payload_tier_report.json",
        "publication_failure_log.json",
        "publication_progress_log.json",
        "deferred_health.json"
    };

    for (const auto* name : included)
        check (convo::isr::isDebugEvidenceArtifact (name), "R3-18 debug filter includes", name);

    check (! convo::isr::isDebugEvidenceArtifact ("epoch_reclaim_audit.json"),
           "R3-18 debug filter excludes epoch_reclaim_audit.json");
    check (! convo::isr::isDebugEvidenceArtifact (""),
           "R3-18 debug filter rejects an empty name");
}

// ── R3-19: 原子書込み（初回 / 上書き / 置換 / 失敗時の stale 排除） ───────────
void testR319()
{
    TempDir dir ("r319");
    const auto target = dir.path / "atomic.json";
    const auto tmp = std::filesystem::path (target.string() + ".tmp");

    check (convo::isr::writeRetireLatencyReportAtomic (target, "{\"v\":1}\n"),
           "R3-19 initial write succeeds");
    check (readText (target) == "{\"v\":1}\n", "R3-19 initial content");
    check (! std::filesystem::exists (tmp), "R3-19 initial write leaves no temp file");

    std::uint64_t createdBefore = 0;
    const bool hadCreatedBefore = fileCreationTime (target, createdBefore);

    check (convo::isr::writeRetireLatencyReportAtomic (target, "{\"v\":2,\"longer\":true}\n"),
           "R3-19 overwrite succeeds");
    check (readText (target) == "{\"v\":2,\"longer\":true}\n",
           "R3-19 overwrite replaces the content");
    check (! std::filesystem::exists (tmp), "R3-19 overwrite leaves no temp file");

    std::uint64_t createdAfter = 0;
    const bool hadCreatedAfter = fileCreationTime (target, createdAfter);
    check (hadCreatedBefore && hadCreatedAfter && createdBefore == createdAfter,
           "R3-19 overwrite replaces the existing target (creation time preserved)");

    // rename 失敗: target をディレクトリで塞ぐ。temp も target も残さない。
    const auto blocked = dir.path / "blocked.json";
    std::error_code ec;
    std::filesystem::create_directories (blocked, ec);
    check (! convo::isr::writeRetireLatencyReportAtomic (blocked, "{\"v\":3}\n"),
           "R3-19 rename failure returns false");
    check (! std::filesystem::exists (std::filesystem::path (blocked.string() + ".tmp"), ec),
           "R3-19 rename failure removes the temp file");

    // 書込み失敗: 親がファイル。artifact を作らない。
    const auto parentIsFile = dir.path / "not-a-directory";
    check (writeText (parentIsFile, "x"), "R3-19 blocker file written");
    const auto nested = parentIsFile / "retire_latency_report.json";
    check (! convo::isr::writeRetireLatencyReportAtomic (nested, "{}"),
           "R3-19 write failure returns false");
    check (! std::filesystem::exists (nested, ec), "R3-19 write failure leaves no artifact");
}

// ── R3-20: cwd 移動失敗は検出する（テスト本体は中断する） ────────────────────
void testR320()
{
    const auto before = std::filesystem::current_path();
    const auto missing = std::filesystem::temp_directory_path()
                         / "convopeq-r3-cwd-does-not-exist";

    std::error_code ec;
    std::filesystem::remove_all (missing, ec);

    {
        ScopedWorkingDirectory probe (missing);
        check (! probe.moved, "R3-20 moving to a missing directory fails");
        check (probe.restoreNow(), "R3-20 nothing to restore after a failed move");
    }

    check (std::filesystem::current_path() == before,
           "R3-20 current directory is unchanged after a failed move");
}

// ── R3-21: HB と retire の runId を 1 箇所から取り、古い runId を引き継がない ──
void testR321()
{
    resetRecorder();
    auto& recorder = Recorder::instance();

    std::array<SlotProbe, 60> probes;
    for (auto& p : probes)
        recorder.recordRequest (&p, 1u);
    for (auto& p : probes)
        recorder.recordComplete (&p, Recorder::Path::Queue, convo::RetireDomainId::EngineISR);
    recorder.markShutdownPhase();

    TempDir dir ("r321");

    // 前回 run の metadata を持つ HB レポートを置く（再生成の材料）。
    const auto hbPath = dir.path / "hb_violation_report.json";
    check (writeText (hbPath,
                      "{\"artifact\":\"hb_violation_report.json\",\"schema\":\"hb_violation_report_v1\","
                      "\"status\":\"measured\",\"provenance\":\"runtime\",\"runId\":\"previous-run\","
                      "\"generatedAtNs\":111111111}\n"),
           "R3-21 planted a previous run's HB report");

    convo::isr::DebugRuntime runtime;
    emitFinal (runtime, dir.path);

    const auto hb = readText (hbPath);
    const auto retire = readText (reportPath (dir));
    const auto runId = convo::isr::runtimeEvidenceRunId();

    check (jsonString (hb, "runId") == runId, "R3-21 HB report uses this run's id",
           jsonString (hb, "runId"));
    check (jsonString (retire, "runId") == runId, "R3-21 retire report uses this run's id",
           jsonString (retire, "runId"));
    check (jsonString (retire, "runId") == jsonString (hb, "runId"),
           "R3-21 HB and retire report share the same runId");
    check (jsonInt (hb, "generatedAtNs") != 111111111,
           "R3-21 previous run's generatedAtNs is not inherited");
}

// ── R3-22: proof-scope 契約（3 関数は引数なしシグネチャを維持） ───────────────
void testR322()
{
    using DR = convo::isr::DebugRuntime;

    // isr-verify-proof-scope.ps1 は `void DebugRuntime::emitCIArtifacts()` 等の
    // 引数なし定義を前提に本文を解決する。引数を足すと契約から外れるため、
    // ここでコンパイル時に型を固定する。
    void (DR::*emitCi)() = &DR::emitCIArtifacts;
    void (DR::*emitTrace)() = &DR::emitHBTrace;
    void (DR::*emitFinal)() = &DR::emitFinalViolationReport;

    check (emitCi != nullptr && emitTrace != nullptr && emitFinal != nullptr,
           "R3-22 proof-scope contract: three emitters keep the no-argument signature");
}

// ── R3-23: Shadow Compare は記録と出力を分離し、出力先は設定した root ──────────
void testR323()
{
    TempDir dir ("r323");
    convo::isr::DebugRuntime runtime;
    check (runtime.setEvidenceRoot (dir.path), "R3-23 evidence root accepted");

    convo::isr::RuntimeSemanticHash hash {};
    runtime.recordShadowCompareObservation (1u, hash);
    runtime.recordShadowCompareObservation (2u, hash);

    const auto report = dir.path / "shadow_compare_cadence.json";
    std::error_code ec;
    check (! std::filesystem::exists (report, ec),
           "R3-23 recording alone does not write the report (no I/O on the publish path)");

    runtime.emitShadowCompareCadenceReport();
    check (std::filesystem::exists (report, ec), "R3-23 report written to the configured root");

    const auto json = readText (report);
    check (jsonInt (json, "totalObservations") == 2, "R3-23 totalObservations=2",
           std::to_string (jsonInt (json, "totalObservations")));

    const auto cwdEvidence = std::filesystem::current_path() / "evidence" / "shadow_compare_cadence.json";
    check (! std::filesystem::exists (cwdEvidence, ec),
           "R3-23 current_path()/evidence is not used");
}

// ── R3-24: exporter の補助 artifact も指定 root に出力する（3-2） ─────────────
void testR324()
{
    TempDir first ("r324a");
    TempDir second ("r324b");

    convo::isr::EvidenceExporter exporter;
    exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, first.path);

    std::error_code ec;
    check (exporter.lastManifestWriteSucceeded(), "R3-24 manifest write reported as success");
    check (std::filesystem::exists (first.path / "evidence_manifest.json", ec),
           "R3-24 manifest in the first root");
    check (std::filesystem::exists (first.path / "runtime_budget_report.json", ec),
           "R3-24 runtime_budget_report in the first root");
    check (std::filesystem::exists (first.path / "recovery_trace.json", ec),
           "R3-24 recovery_trace in the first root");
    check (std::filesystem::exists (first.path / "runtime_snapshot.json", ec),
           "R3-24 runtime_snapshot in the first root");

    // current_path()/evidence には作らない。
    const auto cwdEvidence = std::filesystem::current_path() / "evidence";
    check (! std::filesystem::exists (cwdEvidence / "runtime_budget_report.json", ec),
           "R3-24 no runtime_budget_report under current_path()/evidence");
    check (! std::filesystem::exists (cwdEvidence / "recovery_trace.json", ec),
           "R3-24 no recovery_trace under current_path()/evidence");
    check (! std::filesystem::exists (cwdEvidence / "runtime_snapshot.json", ec),
           "R3-24 no runtime_snapshot under current_path()/evidence");

    // root を変えたら変更後の root に書く。
    const auto firstBudget = readText (first.path / "runtime_budget_report.json");
    exporter.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, second.path);
    check (std::filesystem::exists (second.path / "evidence_manifest.json", ec),
           "R3-24 manifest in the second root");
    check (std::filesystem::exists (second.path / "runtime_budget_report.json", ec),
           "R3-24 runtime_budget_report in the second root");
    check (readText (first.path / "runtime_budget_report.json") == firstBudget,
           "R3-24 first root is not rewritten by the second export");
}

// ── R3-25: manifest 出力失敗を成功扱いせず、stale manifest を残さない ──────────
void testR325()
{
    TempDir dir ("r325");

    // (a) 親がファイル → 書込み失敗。
    const auto blocker = dir.path / "not-a-dir";
    check (writeText (blocker, "x"), "R3-25 blocker written");
    const auto badRoot = blocker / "evidence";

    convo::isr::EvidenceExporter failing;
    failing.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, badRoot);

    std::error_code ec;
    check (! failing.lastManifestWriteSucceeded(), "R3-25 failed manifest is not reported as success");
    check (! std::filesystem::exists (badRoot / "evidence_manifest.json", ec),
           "R3-25 failed export leaves no manifest");

    // (b) 既存 manifest をディレクトリで塞いで置換を失敗させ、stale を残さない。
    TempDir dir2 ("r325b");
    check (writeText (dir2.path / "evidence_manifest.json", "{\"stale\":true}\n"),
           "R3-25 stale manifest planted");
    std::filesystem::create_directories (dir2.path / "evidence_manifest.json.tmp", ec);

    convo::isr::EvidenceExporter blocked;
    blocked.exportEvidence (nullptr, 0, /*forceFullEvidence=*/true, dir2.path);

    check (! blocked.lastManifestWriteSucceeded(), "R3-25 blocked replace is not success");
    check (! std::filesystem::exists (dir2.path / "evidence_manifest.json", ec),
           "R3-25 stale manifest removed on failure");
}

// ── R3-26: outcome は engine ID 単位で保持され、A 成功 → B 失敗で混同しない ────
void testR326()
{
    convo::isr::clearFinalManifestOutcomesForTest();

    TempDir rootA ("r326a");
    TempDir rootB ("r326b");
    const auto runId = convo::isr::runtimeEvidenceRunId();

    const auto record = [&runId](std::uint64_t id, const std::filesystem::path& root, bool written)
    {
        convo::isr::FinalManifestOutcome outcome;
        outcome.engineInstanceId = id;
        outcome.runId = runId;
        outcome.root = root;
        outcome.attempted = true;
        outcome.written = written;
        outcome.failure = written ? std::string {} : std::string ("write_failed");
        convo::isr::recordFinalManifestOutcome (outcome);
    };

    record (9001u, rootA.path, true);
    record (9002u, rootB.path, false);

    const auto a = convo::isr::peekFinalManifestOutcome (9001u);
    const auto b = convo::isr::peekFinalManifestOutcome (9002u);

    check (a.has_value() && a->engineInstanceId == 9001u && a->written,
           "R3-26 A: success recorded under A's id");
    check (a.has_value() && a->root == rootA.path, "R3-26 A: root recorded");
    check (b.has_value() && b->engineInstanceId == 9002u && ! b->written,
           "R3-26 B: failure recorded under B's id");
    check (b.has_value() && b->root == rootB.path, "R3-26 B: root recorded");
    check (a.has_value() && a->written, "R3-26 A's success is unchanged by B's failure");

    convo::isr::clearFinalManifestOutcomesForTest();
    check (! convo::isr::peekFinalManifestOutcome (9001u).has_value(), "R3-26 cleared");
}

// ── R3-27: 実エンジン A/B で最終 manifest の成否が混同されない ────────────────
void testR327()
{
    TempDir rootA ("r327a");
    TempDir rootB ("r327b");

    const auto blocker = rootB.path / "not-a-dir";
    check (writeText (blocker, "x"), "R3-27 blocker written");
    const auto badRoot = blocker / "evidence";

    convo::isr::clearFinalManifestOutcomesForTest();

    // Engine A: 正常な root。dtor が最終 manifest を書く。
    std::uint64_t idA = 0;
    {
        AudioEngineHarness harness;
        idA = harness.engine().evidenceEngineInstanceId();
        check (idA != 0, "R3-27 engine A has an instance id");
        check (harness.engine().setEvidenceRootForTest (rootA.path, std::chrono::milliseconds (5000)),
               "R3-27 engine A accepted the evidence root");
    }

    const auto outcomeA = convo::isr::peekFinalManifestOutcome (idA);
    std::error_code ec;
    check (outcomeA.has_value() && outcomeA->attempted, "R3-27 engine A attempted the final manifest");
    check (outcomeA.has_value() && outcomeA->written, "R3-27 engine A wrote the final manifest");
    check (outcomeA.has_value() && outcomeA->root == rootA.path, "R3-27 engine A outcome root");
    check (std::filesystem::exists (rootA.path / "evidence_manifest.json", ec),
           "R3-27 manifest exists in A's root");
    check (std::filesystem::exists (rootA.path / "retire_latency_report.json", ec),
           "R3-27 final retire report exists in A's root");
    check (jsonString (readText (rootA.path / "retire_latency_report.json"), "runId")
               == convo::isr::runtimeEvidenceRunId(),
           "R3-27 final retire report uses this run's id");

    // Engine B: 書けない root。A の成功を持ち越さない。
    std::uint64_t idB = 0;
    {
        AudioEngineHarness harness;
        idB = harness.engine().evidenceEngineInstanceId();
        check (idB != idA, "R3-27 engine B has a different instance id");
        check (harness.engine().setEvidenceRootForTest (badRoot, std::chrono::milliseconds (5000)),
               "R3-27 engine B accepted the failing evidence root");
    }

    const auto outcomeB = convo::isr::peekFinalManifestOutcome (idB);
    check (outcomeB.has_value() && outcomeB->attempted, "R3-27 engine B attempted the final manifest");
    check (outcomeB.has_value() && ! outcomeB->written, "R3-27 engine B did not claim success");
    check (outcomeB.has_value() && outcomeB->root == badRoot, "R3-27 engine B outcome root");
    check (! std::filesystem::exists (badRoot / "evidence_manifest.json", ec),
           "R3-27 B leaves no manifest");
    check (convo::isr::peekFinalManifestOutcome (idA).has_value()
               && convo::isr::peekFinalManifestOutcome (idA)->written,
           "R3-27 A's outcome survives B's failure");

    convo::isr::clearFinalManifestOutcomesForTest();
}

// ── R3-28: Engine A 成功後に Engine B 失敗（B の fallback を抑止しない） ───────
void testR328()
{
    TempDir rootA ("r328a");
    TempDir rootB ("r328b");

    const auto blocker = rootB.path / "not-a-dir";
    check (writeText (blocker, "x"), "R3-28 blocker written");
    const auto badRoot = blocker / "evidence";

    convo::isr::clearFinalManifestOutcomesForTest();

    std::uint64_t idA = 0;
    {
        AudioEngineHarness harness;
        idA = harness.engine().evidenceEngineInstanceId();
        check (harness.engine().setEvidenceRootForTest (rootA.path, std::chrono::milliseconds (5000)),
               "R3-28 A accepted the evidence root");
    }
    const auto aBefore = convo::isr::peekFinalManifestOutcome (idA);
    check (aBefore.has_value() && aBefore->written, "R3-28 A succeeded");

    std::uint64_t idB = 0;
    {
        AudioEngineHarness harness;
        idB = harness.engine().evidenceEngineInstanceId();
        check (harness.engine().setEvidenceRootForTest (badRoot, std::chrono::milliseconds (5000)),
               "R3-28 B accepted the failing root");
    }

    const auto b = convo::isr::peekFinalManifestOutcome (idB);
    check (b.has_value() && ! b->written, "R3-28 B failed");
    // MainApplication 相当の判定: B の outcome が成功でないので fallback を実行できる。
    check (! (b.has_value() && b->written), "R3-28 B's fallback is not suppressed by A");
    const auto aAfter = convo::isr::peekFinalManifestOutcome (idA);
    check (aAfter.has_value() && aAfter->written && aAfter->root == aBefore->root
               && aAfter->runId == aBefore->runId && aAfter->engineInstanceId == idA,
           "R3-28 A's outcome is unchanged by B");

    convo::isr::clearFinalManifestOutcomesForTest();
}

// ── R3-29: Engine A / B の並行終了（root は別・片方だけ成功） ──────────────────
void testR329()
{
    TempDir rootA ("r329a");
    TempDir rootB ("r329b");

    const auto blocker = rootB.path / "not-a-dir";
    check (writeText (blocker, "x"), "R3-29 blocker written");
    const auto badRoot = blocker / "evidence";

    convo::isr::clearFinalManifestOutcomesForTest();

    auto a = std::make_unique<AudioEngineHarness>();
    auto b = std::make_unique<AudioEngineHarness>();

    const auto idA = a->engine().evidenceEngineInstanceId();
    const auto idB = b->engine().evidenceEngineInstanceId();
    check (idA != 0 && idB != 0 && idA != idB, "R3-29 engines have distinct ids");

    check (a->engine().setEvidenceRootForTest (rootA.path, std::chrono::milliseconds (5000)),
           "R3-29 A accepted the evidence root");
    check (b->engine().setEvidenceRootForTest (badRoot, std::chrono::milliseconds (5000)),
           "R3-29 B accepted the failing root");

    // 2 つの終了処理を同時に走らせる（互いの開始を待ってから破棄する）。
    std::atomic<int> ready { 0 };
    const auto waitForBoth = [&ready]()
    {
        ++ready;
        while (ready.load (std::memory_order_acquire) < 2)
            std::this_thread::yield();
    };

    std::thread threadA ([&]() { waitForBoth(); a.reset(); });
    std::thread threadB ([&]() { waitForBoth(); b.reset(); });
    threadA.join();
    threadB.join();

    const auto outcomeA = convo::isr::peekFinalManifestOutcome (idA);
    const auto outcomeB = convo::isr::peekFinalManifestOutcome (idB);

    check (outcomeA.has_value() && outcomeA->engineInstanceId == idA && outcomeA->written,
           "R3-29 A succeeded in parallel teardown");
    check (outcomeA.has_value() && outcomeA->root == rootA.path, "R3-29 A outcome keeps its own root");
    check (outcomeB.has_value() && outcomeB->engineInstanceId == idB && ! outcomeB->written,
           "R3-29 B failed in parallel teardown");
    check (outcomeB.has_value() && outcomeB->root == badRoot, "R3-29 B outcome keeps its own root");

    std::error_code ec;
    check (std::filesystem::exists (rootA.path / "evidence_manifest.json", ec),
           "R3-29 only A's root has a manifest");
    check (! std::filesystem::exists (badRoot / "evidence_manifest.json", ec),
           "R3-29 B's root has no manifest");

    convo::isr::clearFinalManifestOutcomesForTest();
}

// ── R3-30: gate 取得失敗を明示的な失敗として記録する（Major 2） ────────────────
void testR330()
{
    TempDir rootA ("r330a");
    TempDir rootC ("r330c");

    convo::isr::clearFinalManifestOutcomesForTest();

    std::uint64_t idA = 0;
    {
        AudioEngineHarness harness;
        idA = harness.engine().evidenceEngineInstanceId();
        check (harness.engine().setEvidenceRootForTest (rootA.path, std::chrono::milliseconds (5000)),
               "R3-30 A accepted the evidence root");
    }
    const auto aBefore = convo::isr::peekFinalManifestOutcome (idA);
    check (aBefore.has_value() && aBefore->written, "R3-30 A succeeded");

    std::uint64_t idC = 0;
    {
        AudioEngineHarness harness;
        idC = harness.engine().evidenceEngineInstanceId();
        check (harness.engine().setEvidenceRootForTest (rootC.path, std::chrono::milliseconds (5000)),
               "R3-30 C accepted the evidence root");
        // 終了処理は retire report / payload tier report / manifest で enter() を 3 回呼ぶ。
        //   3 回とも失敗させ、manifest が gate 無しで書かれないことを固定する。
        harness.engine().failNextEvidenceGateEnterForTest (3);
    }

    const auto c = convo::isr::peekFinalManifestOutcome (idC);
    check (c.has_value(), "R3-30 gate failure is recorded as an outcome");
    check (c.has_value() && ! c->attempted, "R3-30 gate failure is not an attempted write");
    check (c.has_value() && ! c->written, "R3-30 gate failure is not a success");
    check (c.has_value() && c->failure == "gate_unavailable", "R3-30 failure reason recorded",
           c.has_value() ? c->failure : std::string ("no_outcome"));
    check (c.has_value() && c->root.empty(), "R3-30 root is not read without the gate");

    std::error_code ec;
    check (! std::filesystem::exists (rootC.path / "evidence_manifest.json", ec),
           "R3-30 blocked engine leaves no manifest");
    check (! (c.has_value() && c->written), "R3-30 C's fallback is allowed");

    const auto aAfter = convo::isr::peekFinalManifestOutcome (idA);
    check (aAfter.has_value() && aAfter->written, "R3-30 A's success is unchanged by C's gate failure");

    convo::isr::clearFinalManifestOutcomesForTest();
}

// ── R3-31: runId / root が違えば成功扱いにしない ─────────────────────────────
void testR331()
{
    TempDir rootA ("r331a");
    TempDir rootB ("r331b");

    convo::isr::clearFinalManifestOutcomesForTest();

    std::uint64_t idA = 0;
    {
        ScopedEnvVar runIdA ("CONVO_ISR_RUNTIME_RUN_ID", "r331-run-a");
        AudioEngineHarness harness;
        idA = harness.engine().evidenceEngineInstanceId();
        check (harness.engine().setEvidenceRootForTest (rootA.path, std::chrono::milliseconds (5000)),
               "R3-31 A accepted the evidence root");
    }

    std::uint64_t idB = 0;
    {
        ScopedEnvVar runIdB ("CONVO_ISR_RUNTIME_RUN_ID", "r331-run-b");
        AudioEngineHarness harness;
        idB = harness.engine().evidenceEngineInstanceId();
        check (harness.engine().setEvidenceRootForTest (rootB.path, std::chrono::milliseconds (5000)),
               "R3-31 B accepted the evidence root");
    }

    const auto a = convo::isr::peekFinalManifestOutcome (idA);
    const auto b = convo::isr::peekFinalManifestOutcome (idB);

    check (a.has_value() && a->runId == "r331-run-a", "R3-31 A keeps run A's id",
           a.has_value() ? a->runId : std::string ("no_outcome"));
    check (b.has_value() && b->runId == "r331-run-b", "R3-31 B keeps run B's id",
           b.has_value() ? b->runId : std::string ("no_outcome"));
    check (a.has_value() && b.has_value() && a->runId != b->runId,
           "R3-31 different runs do not share an outcome");
    check (convo::isr::peekFinalManifestOutcome (idB).has_value()
               && convo::isr::peekFinalManifestOutcome (idB)->root == rootB.path,
           "R3-31 B's root is not A's");

    // MainApplication 相当: A の outcome を B の run / root として採用しない。
    const auto currentRun = convo::isr::runtimeEvidenceRunId();
    check (! a.has_value() || a->runId != currentRun,
           "R3-31 A's outcome does not match the current run");
    check (a.has_value() && a->root != rootB.path, "R3-31 A's outcome does not match B's root");

    convo::isr::clearFinalManifestOutcomesForTest();
}

// ── R3-32: outcome の取得・消去は engine ID 単位で独立している ────────────────
void testR332()
{
    convo::isr::clearFinalManifestOutcomesForTest();

    TempDir dir ("r332");
    const auto runId = convo::isr::runtimeEvidenceRunId();

    const auto record = [&runId, &dir](std::uint64_t id)
    {
        convo::isr::FinalManifestOutcome outcome;
        outcome.engineInstanceId = id;
        outcome.runId = runId;
        outcome.root = dir.path;
        outcome.attempted = true;
        outcome.written = true;
        convo::isr::recordFinalManifestOutcome (outcome);
    };

    record (9101u);
    record (9102u);

    const auto takenA = convo::isr::takeFinalManifestOutcome (9101u);
    check (takenA.has_value() && takenA->engineInstanceId == 9101u, "R3-32 A taken");
    check (! convo::isr::peekFinalManifestOutcome (9101u).has_value(), "R3-32 A is gone after take");

    const auto keptB = convo::isr::peekFinalManifestOutcome (9102u);
    check (keptB.has_value() && keptB->engineInstanceId == 9102u,
           "R3-32 B is kept when A is taken");

    const auto takenB = convo::isr::takeFinalManifestOutcome (9102u);
    check (takenB.has_value() && takenB->engineInstanceId == 9102u, "R3-32 B taken independently");
    check (! convo::isr::takeFinalManifestOutcome (9101u).has_value(), "R3-32 A is not restored by B's take");
    check (! convo::isr::peekFinalManifestOutcome (9102u).has_value(), "R3-32 B is gone after take");

    convo::isr::clearFinalManifestOutcomesForTest();
}

} // namespace

// PublishPipelineIntegrationTests.cpp の main から呼ばれる。
int runRetireLatencyReportTests()
{
    std::printf ("[R3] retire latency report producer tests (stage 3)\n");
    std::fflush (stdout);

    // ★ 段階3修正 (Major 3): runId・強制証跡モード・recorder は RAII で後始末する。
    //   runId を固定して manifest との一致を検査できるようにする（プロセス終了で破棄）。
    ScopedEnvVar runId ("CONVO_ISR_RUNTIME_RUN_ID", "r3-retire-latency-report");

    // 証明書 I/O は Release では既定で無効なので、契約テストは強制証跡モードで行う
    // （live 検証と同じ条件）。R3-10 だけが force 無効の挙動を検査する。
    ScopedForceEvidence forceEvidence (true);

    ScopedRecorderReset recorderReset;

    // 既存 emitter は current_path()/evidence に書く経路があるため、リポジトリの evidence/ を
    // 汚さないようテスト中だけ作業ディレクトリを移す。
    TempDir workDir ("r3-cwd");
    ScopedWorkingDirectory scopedCwd (workDir.path);

    // ★ 段階3修正 (Major 3): 移動できていなければテスト本体を実行しない（fail-closed）。
    //   実行するとリポジトリの evidence/ を書き換えてしまう。
    if (workDir.path.empty() || ! scopedCwd.moved)
    {
        check (false, "R3 setup: working directory moved to a temp dir",
               workDir.path.empty() ? "temp dir was not created" : "current_path() move failed");
        std::printf ("[R3] ABORTED before running any case (setup failed)\n");
        std::printf ("[R3] checks=%d failures=%d\n", g_checks, g_failures);
        std::fflush (stdout);
        return 1;
    }

    check (true, "R3 setup: working directory moved to a temp dir");

    testR301();
    testR302();
    testR303();
    testR304();
    testR305();
    testR306();
    testR307();
    testR308();
    testR309();
    testR310();
    testR311();
    testR312();
    testR313();
    testR314();
    testR315();
    testR316();
    testR317();
    testR318();
    testR319();
    testR320();
    testR321();
    testR322();
    testR323();
    testR324();
    testR325();
    testR326();
    testR327();
    testR328();
    testR329();
    testR330();
    testR331();
    testR332();

    // ★ 段階3修正 (Major 3): 復元できたことを検査する（失敗を握り潰さない）。
    check (scopedCwd.restoreNow(), "R3 teardown: working directory restored");

    std::printf ("[R3] checks=%d failures=%d\n", g_checks, g_failures);
    std::fflush (stdout);

    return g_failures == 0 ? 0 : 1;
}
