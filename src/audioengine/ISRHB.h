#pragma once

#include <atomic>
#include <array>
#include <cstdint>
#include <vector>
#include <filesystem>
#include <mutex>

#include "ISRRetireLatency.h"   // ★ 段階3: RetireDelayEvidence が StageStats を保持する

namespace convo {
namespace isr {

// N_req = ceil(ln(0.05)/ln(0.95)) = 59（95% 信頼で超過率 5% 未満、超過 0 件の場合）。
// 値は変更しない。retire_latency_report はこの定数と一致することを static_assert で固定する。
inline constexpr std::uint64_t kRetireDelayRequiredObservations = 59;

/**
 * ISR 10層 Architecture Layer 6: Happens-Before Graph
 * RT/NonRT boundary の memory order guarantee を記述・検証
 */

/**
 * HB edge の方向性（from -> to）
 */
struct HBNode
{
    uint32_t nodeId;
    uint64_t epochId;
};

/**
 * HB edge（transition の memory order）
 */
struct HBEdge
{
    HBNode fromNode;
    HBNode toNode;
    int memoryOrder;  // std::memory_order value
};

/**
 * HB trace event
 */
struct HBTraceEvent
{
    uint64_t timestamp;
    HBEdge edge;
    bool isRelease;
    bool isAcquire;
};

/**
 * HB trace runtime（artifact emission）
 */
class HBTraceRuntime
{
public:
    // Record HB edge
    void recordEdge(const HBEdge& edge) noexcept;

    // Emit HB trace to file
    void emitTrace(const std::filesystem::path& outputPath);
    bool validateMonotonicTimestamps() noexcept;
    std::vector<HBTraceEvent> snapshotEvents();

private:
    std::vector<HBTraceEvent> traceEvents_;
    // ★ C-25: the diagnostic trace is written by many threads and never drained during a
    //   run. Cap it so a long diagnostic session cannot exhaust memory; when full, the
    //   older half is discarded and the newest events are kept.
    static constexpr std::size_t kMaxTraceEvents = 200000;
    std::mutex traceMutex_;
    std::atomic<uint64_t> eventCount_{0};
};

/**
 * HB runtime core (verification)
 */
class HBRuntimeCore
{
public:
    // Verify HB guarantee between two nodes
    bool verifyHBGuarantee(const HBNode& from, const HBNode& to) const noexcept;
    void registerEdge(const HBEdge& edge);

private:
    std::vector<HBEdge> edges_;
};

enum class HBReorderScenario : uint8_t
{
    ForcedReorder = 0,
    EpochLag,
    RetireDelay,
    ObserveRace
};

struct HBScenarioResult
{
    const char* name = nullptr;
    bool passed = false;
    bool insufficient = false;          // 観測不足（pass に読み替えない）
    const char* reason = nullptr;       // 不合格・観測不足の理由
    std::uint64_t observations = 0;     // 有効観測数 N_valid
    std::uint64_t required = 0;         // 必要観測数 N_req
    std::uint64_t maxLatencyNs = 0;     // 有効観測の最大遅延
};

// ★ 段階3: retire_delay の判定に使った stage を判定結果と一緒に返す。
//   retire_latency_report の producer はこの 1 回の評価結果だけを写し、
//   判定ロジックも測定値も二重に実装しない（HB レポートと同じ測定根拠）。
struct RetireDelayEvidence
{
    HBScenarioResult result;
    convo::isr::RetireLatencyRecorder::StageStats stage;
    bool stageFromRuntime = false;          // runtimeStage() が captured 済みか
    bool measurementAvailable = false;      // 記録が 1 件でもあるか
    const char* unavailableReason = nullptr;  // measurementAvailable==false のときだけ非 null
};

/**
 * HB verifier (CI/Debug build only)
 */
class HBVerifierRuntime
{
public:
    // Full validation of HB graph consistency
    bool validateHBGraph() const noexcept;
    void emitViolationReport(const std::filesystem::path& outputPath) const;
    bool simulateReorderScenario(HBReorderScenario scenario) const noexcept;
    std::array<HBScenarioResult, 4> runScenarioSuite() const noexcept;

    // ★ 段階3: retire_delay の判定と、その判定に使った stage をまとめて返す。
    //   evaluateRetireDelay() はこの結果の result を返す（判定は 1 箇所だけ）。
    RetireDelayEvidence evaluateRetireDelayEvidence() const noexcept;

    void setTraceRuntime(HBTraceRuntime* traceRuntime) noexcept;

private:
    bool hasTraceRuntimeBound() const noexcept;
    bool hasAnyEvent() const noexcept;
    bool checkEpochOrder() const noexcept;
    bool checkBoundedEpochLag(std::uint64_t maxLag) const noexcept;
    HBScenarioResult evaluateRetireDelay() const noexcept;
    bool checkObserveRaceFree() const noexcept;

    HBTraceRuntime* traceRuntime_ = nullptr;
};

}  // namespace isr
}  // namespace convo
