#include "ISRRetireLatencyReport.h"

#include "ISRHB.h"
#include "ISRRetireLatency.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <system_error>
#include <utility>

namespace convo::isr {

// 判定条件は HB / recorder 側と共有する（この unit で数値を再定義しない）。
static_assert (kRetireLatencyThresholdNs == RetireLatencyRecorder::kThresholdNs,
               "retire latency threshold must match RetireLatencyRecorder::kThresholdNs");
static_assert (kRetireLatencyRequiredObservations == kRetireDelayRequiredObservations,
               "required observations must match HBVerifierRuntime's N_req");

namespace {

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

const char* nonNull (const char* text) noexcept
{
    return text != nullptr ? text : "";
}

// rename は同一ディレクトリ内で行う（同一ボリュームを保証する）。
[[nodiscard]] std::filesystem::path tmpPathFor (const std::filesystem::path& path)
{
    auto tmp = path;
    tmp += ".tmp";
    return tmp;
}

} // namespace

const char* retireLatencyStageSourceName (RetireLatencyStageSource source) noexcept
{
    switch (source)
    {
        case RetireLatencyStageSource::RuntimeStage:    return "runtime_stage";
        case RetireLatencyStageSource::SnapshotFallback: return "snapshot_fallback";
        case RetireLatencyStageSource::Unavailable:     return "unavailable";
    }

    return "unavailable";
}

std::string buildRetireLatencyReportJson (const RetireLatencyReportInput& input)
{
    const bool measured = (input.stageSource != RetireLatencyStageSource::Unavailable);
    const bool stageValid = (input.stageSource == RetireLatencyStageSource::RuntimeStage);

    std::ostringstream json;
    json << "{\n";
    json << "  \"artifact\": \"retire_latency_report.json\",\n";
    json << "  \"schema\": \"retire_latency_report_v1\",\n";
    json << "  \"status\": \"" << (measured ? "measured" : "not_measured") << "\",\n";
    json << "  \"provenance\": \"runtime\",\n";
    json << "  \"generatedAtNs\": " << input.generatedAtNs << ",\n";
    json << "  \"clockDomain\": \"unix-epoch-ns\",\n";   // ★ P1-A
    json << "  \"runId\": \"";
    appendEscaped (json, input.runId);
    json << "\",\n";
    json << "  \"processToken\": \"";
    appendEscaped (json, input.processToken);
    json << "\",\n";
    json << "  \"thresholdNs\": " << kRetireLatencyThresholdNs << ",\n";
    json << "  \"requiredObservations\": " << kRetireLatencyRequiredObservations << ",\n";
    json << "  \"observations\": " << input.observations << ",\n";
    json << "  \"maxLatencyNs\": " << input.maxLatencyNs << ",\n";
    json << "  \"withinThreshold\": " << (input.withinThreshold ? "true" : "false") << ",\n";
    json << "  \"passed\": " << (input.passed ? "true" : "false") << ",\n";
    json << "  \"reason\": \"";
    appendEscaped (json, measured ? nonNull (input.reason) : nonNull (input.unavailableReason));
    json << "\",\n";

    json << "  \"paths\": [\n";
    for (std::size_t i = 0; i < input.paths.size(); ++i)
    {
        const auto& path = input.paths[i];
        json << "    {\"name\": \"";
        appendEscaped (json, nonNull (path.name));
        json << "\", \"count\": " << path.count
             << ", \"overThreshold\": " << path.overThreshold
             << ", \"maxNs\": " << path.maxNs << "}";
        json << (i + 1u < input.paths.size() ? ",\n" : "\n");
    }
    json << "  ],\n";

    json << "  \"completeness\": {\n";
    json << "    \"stage\": {\"valid\": " << (stageValid ? "true" : "false")
         << ", \"source\": \"" << retireLatencyStageSourceName (input.stageSource) << "\"},\n";
    json << "    \"requests\": " << input.requests << ",\n";
    json << "    \"completions\": " << input.completions << ",\n";
    json << "    \"pending\": " << input.pending << ",\n";
    json << "    \"overflow\": " << input.overflow << ",\n";
    json << "    \"idExhausted\": " << input.idExhausted << ",\n";
    json << "    \"unmatchedCompletions\": " << input.unmatchedCompletions << ",\n";
    json << "    \"recordMisses\": " << input.recordMisses << ",\n";
    json << "    \"postShutdownRequests\": " << input.postShutdownRequests << ",\n";
    json << "    \"postShutdownCompletions\": " << input.postShutdownCompletions << "\n";
    json << "  }\n";
    json << "}\n";

    return json.str();
}

bool writeRetireLatencyReportAtomic (const std::filesystem::path& path, std::string_view json)
{
    // 失敗時は temp と既存 artifact の両方を消す。前回 run の値や、今回 run の古い値を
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

    // Windows の std::filesystem::rename は MSVC 実装で MoveFileExW(MOVEFILE_REPLACE_EXISTING)
    // を使っており、既存 target を置換する（target を先に消して空白期間を作らない）。
    // 置換の成功は R3-20（初回書込み / 上書き / 失敗時 stale 排除）で実測する。
    std::filesystem::rename (tmpPath, path, ec);
    if (ec)
        return fail();

    return true;
}

} // namespace convo::isr
