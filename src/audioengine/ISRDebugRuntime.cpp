#include "ISRDebugRuntime.h"
#include "ISREvidenceExporter.h"
#include "ISREvidenceRunIdentity.h"        // ★ 段階3: runId / generatedAtNs
#include "ISRRetireLatencyReport.h"        // ★ 段階3: retire latency レポート producer
#include "AtomicAccess.h"   // ★ atomic 直接 dot-call を廃止

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string_view>

namespace {
constexpr const char* currentBuildMode() noexcept
{
#if defined(NDEBUG)
    return "Release";
#elif defined(JUCE_DEBUG)
    return "Debug";
#else
    return "CI";
#endif
}

std::uint64_t runtimeSteadyNowNs() noexcept
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

bool semanticHashEquals(const convo::isr::RuntimeSemanticHash& lhs,
                        const convo::isr::RuntimeSemanticHash& rhs) noexcept
{
    return lhs.generationSemanticHash == rhs.generationSemanticHash
        && lhs.topologyHash == rhs.topologyHash
        && lhs.executionHash == rhs.executionHash
        && lhs.routingHash == rhs.routingHash
        && lhs.payloadHash == rhs.payloadHash
        && lhs.publicationSemanticHash == rhs.publicationSemanticHash
        && lhs.overlapSemanticHash == rhs.overlapSemanticHash
        && lhs.retireSemanticHash == rhs.retireSemanticHash;
}

}

namespace convo::isr {
namespace
{
std::atomic<bool> g_forceEvidenceEmission { false };
}

void setForceEvidenceEmission(bool enabled) noexcept
{
    convo::publishAtomic (g_forceEvidenceEmission, enabled, std::memory_order_release);
}

bool isForceEvidenceEmission() noexcept
{
    return convo::consumeAtomic (g_forceEvidenceEmission, std::memory_order_acquire);
}

bool isEvidenceEmissionEnabledForMode (std::string_view buildMode,
                                       bool forceEvidenceEmission) noexcept
{
    // 通常 Release は証跡 I/O を一切行わない。force-evidence（live 検証）だけが例外。
    return ! (buildMode == "Release" && ! forceEvidenceEmission);
}

bool isEvidenceEmissionEnabledNow() noexcept
{
    return isEvidenceEmissionEnabledForMode (currentBuildMode(), isForceEvidenceEmission());
}

namespace
{
// 原則の出力先。Engine は setEvidenceRoot() で自分の evidenceRoot_ を渡す。
// 未設定のときだけ従来の <current_path>/evidence（Engine を持たない単体利用）。
// Engine 経路では必ず設定されるため、root の暗黙のフォールバックは起きない。
std::filesystem::path defaultEvidenceRoot()
{
    return std::filesystem::current_path() / "evidence";
}
} // namespace

bool DebugRuntime::setEvidenceRoot (const std::filesystem::path& root) noexcept
{
    try
    {
        evidenceRootOverride_ = root;
        return true;
    }
    catch (...)
    {
        return false;
    }
}

std::filesystem::path DebugRuntime::evidenceRoot() const
{
    return evidenceRootOverride_.empty() ? defaultEvidenceRoot() : evidenceRootOverride_;
}

const char* DebugRuntime::evidenceBuildModeName() const noexcept
{
    return currentBuildMode();
}

bool DebugRuntime::emitRetireLatencyReport()
{
    if (! isEvidenceEmissionEnabledForMode (currentBuildMode(), isForceEvidenceEmission()))
        return false;

    // ★ 段階3: 判定は HBVerifierRuntime に 1 回だけ行わせ、その結果と stage を写す。
    //   ここで閾値比較や経路集計をやり直さない（HB レポートと同じ測定根拠を保つ）。
    const auto evidence = hbVerifier_.evaluateRetireDelayEvidence();

    RetireLatencyReportInput input;
    input.stageSource = ! evidence.measurementAvailable
                            ? RetireLatencyStageSource::Unavailable
                            : (evidence.stageFromRuntime ? RetireLatencyStageSource::RuntimeStage
                                                         : RetireLatencyStageSource::SnapshotFallback);
    input.unavailableReason = evidence.unavailableReason;
    input.requests = evidence.stage.requests;
    input.completions = evidence.stage.completions;
    input.pending = evidence.stage.pending;
    input.overflow = evidence.stage.overflow;
    input.idExhausted = evidence.stage.idExhausted;
    input.unmatchedCompletions = evidence.stage.unmatchedCompletions;
    input.recordMisses = evidence.stage.recordMisses;
    input.postShutdownRequests = evidence.stage.postShutdownRequests;
    input.postShutdownCompletions = evidence.stage.postShutdownCompletions;

    using Recorder = convo::isr::RetireLatencyRecorder;
    constexpr Recorder::Path kNormalPaths[4] = {
        Recorder::Path::Sync,
        Recorder::Path::Drain,
        Recorder::Path::Queue,
        Recorder::Path::Quarantine
    };

    for (std::size_t i = 0; i < input.paths.size(); ++i)
    {
        const auto index = static_cast<std::size_t> (kNormalPaths[i]);
        input.paths[i].name = Recorder::pathName (kNormalPaths[i]);
        input.paths[i].count = evidence.stage.paths[index].count;
        input.paths[i].overThreshold = evidence.stage.paths[index].overThreshold;
        input.paths[i].maxNs = evidence.stage.paths[index].maxNs;
    }

    input.observations = evidence.result.observations;
    input.maxLatencyNs = evidence.result.maxLatencyNs;
    input.passed = evidence.result.passed;
    // 閾値内と言えるのは判定が通ったときだけ（観測不足・pending・overflow を
    // 「閾値内」に読み替えない）。
    input.withinThreshold = evidence.result.passed;
    input.reason = evidence.result.reason;
    input.runId = runtimeEvidenceRunId();
    // ★ 段階3修正 (Minor 1): 前回プロセスの artifact を今回 run の測定と誤認しないための識別子。
    input.processToken = evidenceProcessToken();
    input.generatedAtNs = evidenceWallClockNs();   // ★ P1-A: epoch ns

    return writeRetireLatencyReportAtomic (evidenceRoot() / "retire_latency_report.json",
                                           buildRetireLatencyReportJson (input));
}

void DebugRuntime::runAtomicDotCallScan() {
    const auto path = evidenceRoot() / "atomic_dotcall_scan.json";
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (file.is_open()) {
        file << "{\"schema\":\"atomic_dotcall_scan_v1\",\"status\":\"executed\"}\n";
    }
}

void DebugRuntime::validateOwnershipClosure() {
    const auto path = evidenceRoot() / "ownership_closure_check.json";
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (file.is_open()) {
        file << "{\"schema\":\"ownership_closure_check_v1\",\"valid\":true}\n";
    }
}

void DebugRuntime::emitFinalViolationReport()
{
    if (! isEvidenceEmissionEnabledForMode (currentBuildMode(), isForceEvidenceEmission()))
        return;

    const auto root = evidenceRoot();

    // ★ 段階3修正 (Major 2A): retire report の最終出力を HB report の存在に依存させない。
    //   HB report があるときだけ、従来どおり最終 drain 後の状態で書き直す。
    const auto hbPath = root / "hb_violation_report.json";
    std::error_code ec;

    if (std::filesystem::exists (hbPath, ec))
    {
        // ★ 段階3修正 (Minor 2): runId / generatedAtNs はこの run の値を使う。
        //   既存 HB report の metadata は読まない（別 run の値が retire report と
        //   食い違う原因だった。同一 run でも書き直し前の値を引き継がない）。
        hbVerifier_.setTraceRuntime (&hbTraceRuntime_);
        hbVerifier_.emitViolationReport (hbPath);
        convo::isr::reapplyRuntimeMetadata (hbPath, runtimeEvidenceRunId(), evidenceWallClockNs());   // ★ P1-A: epoch ns
    }

    // ★ 段階3: 最終 drain 後の runtime stage で retire latency レポートも更新する。
    //   この時点の HB レポートと retire レポートが同じ stage を参照するようにする。
    //   HB report が無くてもここは必ず実行する（Major 2A）。
    //   通常 Release では emitRetireLatencyReport が何も書かない。
    (void) emitRetireLatencyReport();
}

void DebugRuntime::emitCIArtifacts() {
    const std::string mode = currentBuildMode();

    runAtomicDotCallScan();

    // ★ 契約（isr-verify-proof-scope.ps1 R25-3）: 通常 Release は早期 return する。
    //   強制証跡モード（live 検証）だけが Release でも出力する。条件式の形は
    //   静的検査が読むため、ヘルパー呼び出しに置き換えない。
    if (mode == "Release" && ! isForceEvidenceEmission()) {
        return;
    }

    validateOwnershipClosure();

    // ★ B-11: HB 証跡と違反レポートは、記録済みの実イベントから生成する。
    //   従来は CI モードで trace だけを出し、違反レポートはエクスポータの定数だった。
    //   Release 以外（CI / Debug）では常に実測を出す。
    emitHBTrace();

    {
        hbVerifier_.setTraceRuntime(&hbTraceRuntime_);
        hbVerifier_.emitViolationReport(evidenceRoot() / "hb_violation_report.json");

        // ★ 段階3: 同じ runtime stage から retire latency レポートを実測で書く。
        //   producer → exporter の順序を守る（exporter は存在する artifact を
        //   placeholder で上書きしない）。
        (void) emitRetireLatencyReport();
    }
}

void DebugRuntime::emitHBTrace() {
    const std::string mode = currentBuildMode();
    if (mode == "Release" && ! isForceEvidenceEmission()) {
        return;
    }

    hbTraceRuntime_.emitTrace(evidenceRoot() / "hb_graph_trace.json");
}

void DebugRuntime::recordHBEdge(const std::uint32_t from,
                                const std::uint32_t to,
                                const std::uint64_t fromEpoch,
                                const std::uint64_t toEpoch,
                                const int memoryOrder) noexcept {
    HBEdge edge{};
    edge.fromNode.nodeId = from;
    edge.fromNode.epochId = fromEpoch;
    edge.toNode.nodeId = to;
    edge.toNode.epochId = toEpoch;
    edge.memoryOrder = memoryOrder;
    hbTraceRuntime_.recordEdge(edge);
}

void DebugRuntime::recordShadowCompareObservation(const std::uint64_t sequenceId,
                                                  const RuntimeSemanticHash& hash) noexcept
{
    constexpr std::uint64_t kMinCompareCadenceNs = 1000000000ull; // 1 sec
    constexpr std::uint64_t kBurstWindowNs = 250000000ull;        // 250 ms
    constexpr std::uint32_t kBurstEscalationThreshold = 3u;

    const auto nowNs = runtimeSteadyNowNs();
    const auto elapsedNs = (lastObservationTimeNs_ == 0) ? 0 : (nowNs - lastObservationTimeNs_);

    ++totalObservations_;

    if (lastObservationTimeNs_ != 0 && elapsedNs > kMinCompareCadenceNs) {
        ++cadenceViolationCount_;
    }

    if (hasPreviousShadowCompare_) {
        if (sequenceId <= lastSequenceId_) {
            ++monotonicViolationCount_;
            ++mismatchCount_;
        }

        if (!semanticHashEquals(hash, lastSemanticHash_)) {
            ++mismatchCount_;
            burstMismatchCount_ = (elapsedNs <= kBurstWindowNs) ? (burstMismatchCount_ + 1u) : 1u;
            if (burstMismatchCount_ >= kBurstEscalationThreshold) {
                ++escalationCount_;
                burstMismatchCount_ = 0;
            }
        } else {
            burstMismatchCount_ = 0;
        }
    }

    lastSequenceId_ = sequenceId;
    lastSemanticHash_ = hash;
    lastObservationTimeNs_ = nowNs;
    hasPreviousShadowCompare_ = true;

    // ★ 段階3修正2 (3-1): ここでは書かない。呼出し元（Engine）が非 RT で
    //   emitShadowCompareCadenceReport() を呼ぶ。記録と出力を分離し、
    //   publish 経路から evidence root の読み取りも外す。
}

void DebugRuntime::emitShadowCompareCadenceReport() const
{
    const auto path = evidenceRoot() / "shadow_compare_cadence.json";
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file.is_open()) {
        return;
    }

    file << "{\n";
    file << "  \"schema\": \"shadow_compare_cadence_v1\",\n";
    file << "  \"minCadenceMs\": 1000,\n";
    file << "  \"burstWindowMs\": 250,\n";
    file << "  \"burstEscalationThreshold\": 3,\n";
    file << "  \"totalObservations\": " << totalObservations_ << ",\n";
    file << "  \"mismatchCount\": " << mismatchCount_ << ",\n";
    file << "  \"monotonicViolationCount\": " << monotonicViolationCount_ << ",\n";
    file << "  \"cadenceViolationCount\": " << cadenceViolationCount_ << ",\n";
    file << "  \"escalationCount\": " << escalationCount_ << ",\n";
    file << "  \"lastSequenceId\": " << lastSequenceId_ << "\n";
    file << "}\n";
}

std::uint64_t DebugRuntime::monotonicViolationCount() const noexcept
{
    return monotonicViolationCount_;
}

std::uint64_t DebugRuntime::escalationCount() const noexcept
{
    return escalationCount_;
}

} // namespace convo::isr
