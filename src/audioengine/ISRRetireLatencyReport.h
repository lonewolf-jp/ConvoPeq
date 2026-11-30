#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace convo::isr {

/**
 * B-11 段階3: retire_latency_report.json の producer（純粋な描画 + 原子的書込み）。
 *
 * この unit は測定を行わない。値は呼出側（DebugRuntime）が
 * HBVerifierRuntime::evaluateRetireDelayEvidence() の結果から写す。
 * 閾値・必要観測数・対象経路の意味は RetireLatencyRecorder / HBVerifierRuntime と同一で、
 * ここでは判定をやり直さない（二重実装の禁止）。
 */

// RetireLatencyRecorder::kThresholdNs と一致することを .cpp の static_assert で固定する。
inline constexpr std::uint64_t kRetireLatencyThresholdNs = 50'000'000ull;   // 50 ms（変更しない）
// HBVerifierRuntime::evaluateRetireDelay() の kNReq と一致することを .cpp の static_assert で固定する。
inline constexpr std::uint64_t kRetireLatencyRequiredObservations = 59ull;

// 判定に使った stage の出所。Unavailable は「計測できる状態になかった」を表す。
enum class RetireLatencyStageSource
{
    RuntimeStage = 0,      // 最終 drain 直前に capture された runtime stage
    SnapshotFallback,      // runtime stage 未 capture。live snapshot から組み立てた
    Unavailable            // 記録が 1 件も無い（計測不能）
};

[[nodiscard]] const char* retireLatencyStageSourceName (RetireLatencyStageSource source) noexcept;

// 通常経路（Sync / Drain / Queue / Quarantine）の 1 行。DrainAll / QueueOverflow は含めない。
struct RetireLatencyPathEntry
{
    const char* name = nullptr;
    std::uint64_t count = 0;
    std::uint64_t overThreshold = 0;
    std::uint64_t maxNs = 0;
};

struct RetireLatencyReportInput
{
    RetireLatencyStageSource stageSource = RetireLatencyStageSource::Unavailable;
    const char* unavailableReason = nullptr;   // stageSource==Unavailable のときだけ使う

    // completeness（recordRequest / recordComplete の累積。判定には使わない）
    std::uint64_t requests = 0;
    std::uint64_t completions = 0;
    std::uint64_t pending = 0;
    std::uint64_t overflow = 0;
    std::uint64_t idExhausted = 0;
    std::uint64_t unmatchedCompletions = 0;
    std::uint64_t recordMisses = 0;
    std::uint64_t postShutdownRequests = 0;
    std::uint64_t postShutdownCompletions = 0;

    // 通常経路 4 種（この順で出力する）
    std::array<RetireLatencyPathEntry, 4> paths{};

    // HB 判定（evaluateRetireDelayEvidence().result）をそのまま写す
    std::uint64_t observations = 0;
    std::uint64_t maxLatencyNs = 0;
    bool withinThreshold = false;
    bool passed = false;
    const char* reason = nullptr;   // 合格時は nullptr（空文字で出力する）

    std::string runId;
    // ★ 段階3修正 (Minor 1): 同一 evidence ディレクトリを再利用したときの cross-run stale を
    //   manifest 側で判別するためのプロセス識別子（evidenceProcessToken()）。
    //   runId が既定値 "runtime-local" でもプロセスが違えば stale と判定できる。
    std::string processToken;
    std::uint64_t generatedAtNs = 0;
};

// schema retire_latency_report_v1 の JSON を組み立てる。
// stageSource==Unavailable のときは status=not_measured とし、0 値の合格にしない。
[[nodiscard]] std::string buildRetireLatencyReportJson (const RetireLatencyReportInput& input);

// temp file → close / size check → atomic rename。失敗時は temp と既存 artifact を削除し、
// stale なレポートを今回の実測として残さない（fail-closed）。
bool writeRetireLatencyReportAtomic (const std::filesystem::path& path, std::string_view json);

} // namespace convo::isr
