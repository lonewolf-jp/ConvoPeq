#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>
#include "ISRRuntimeSemanticSchema.h"
#include "ISRHB.h"

namespace convo::isr {

// ★ B-11: 実測証跡モード。Release ビルドでも HB 証跡と違反レポートを発行させる。
//   既定は false（本番の Release では従来どおり発行しない）。
void setForceEvidenceEmission(bool enabled) noexcept;
bool isForceEvidenceEmission() noexcept;

// ★ 段階3: 証跡 I/O を出してよいビルドかを 1 箇所で決める。
//   通常 Release（force 無効）は false。Release でも force-evidence / live 検証では true。
[[nodiscard]] bool isEvidenceEmissionEnabledForMode (std::string_view buildMode,
                                                    bool forceEvidenceEmission) noexcept;

// ★ 段階3修正 (Major 2B): いまのビルドと強制モードで証跡 I/O を出してよいか。
//   Engine の終了処理が最終 manifest を書くかを同じ判定で決める。
[[nodiscard]] bool isEvidenceEmissionEnabledNow() noexcept;

class DebugRuntime {
public:
    // ★ 段階3: 実行中のビルド区分（"Debug" / "CI" / "Release"）。
    //   証跡 I/O の可否とテストの前提を同じ値で判定するために公開する。
    [[nodiscard]] const char* evidenceBuildModeName() const noexcept;
    // ★ 段階3修正2 (Critical 1): 証跡の出力先は引数ではなくインスタンスが保持する。
    //   理由: `isr-verify-proof-scope.ps1` は `emitCIArtifacts()` / `emitHBTrace()` /
    //   `emitFinalViolationReport()` を「引数なし定義」として解決し、Release 早期 return と
    //   `emitHBTrace();` 呼び出しを静的契約として検査する。引数を足すと契約から外れる。
    //   設定は Engine が evidenceRootGate_ を保持している区間で行う（切替と競合しない）。
    //   未設定のときだけ artifactRoot()（<current_path>/evidence）に落ちる。詳しくは .cpp。
    bool setEvidenceRoot (const std::filesystem::path& root) noexcept;
    [[nodiscard]] std::filesystem::path evidenceRoot() const;

    void runAtomicDotCallScan();
    void validateOwnershipClosure();
    void emitCIArtifacts();
    void emitFinalViolationReport();   // ★ A(D1): 最終 drain 後の状態で違反レポートを更新
    void emitHBTrace();
    // ★ 段階3: retire_latency_report.json の実測 producer。
    //   HB と同じ runtime stage を根拠に書き、判定は HBVerifierRuntime に委譲する。
    //   通常 Release では何も書かない（isEvidenceEmissionEnabledForMode）。
    //   戻り値: 実際に書き込んだときだけ true。
    bool emitRetireLatencyReport();
    void recordHBEdge(std::uint32_t from,
                      std::uint32_t to,
                      std::uint64_t fromEpoch,
                      std::uint64_t toEpoch,
                      int memoryOrder) noexcept;
    // ★ 段階3修正2 (3-1): 記録だけを行う（ファイル I/O をしない）。
    //   publish 経路から呼ばれるため、ここで evidence root も読まない。
    void recordShadowCompareObservation(std::uint64_t sequenceId,
                                        const RuntimeSemanticHash& hash) noexcept;
    // 累積カウンタを 1 ファイルに書く。Engine が非 RT で呼ぶ。
    void emitShadowCompareCadenceReport() const;
    [[nodiscard]] std::uint64_t monotonicViolationCount() const noexcept;
    [[nodiscard]] std::uint64_t escalationCount() const noexcept;

private:
    HBTraceRuntime hbTraceRuntime_;
    // ★ 段階3修正2 (Critical 1): 証跡の出力先。Engine が設定する。
    //   設定は evidenceRootGate_ の内側（closing 中）で行い、writer と競合させない。
    std::filesystem::path evidenceRootOverride_;
    // ★ B-11: HB 違反レポート（status/violations/scenarioResults）の実測生成器。
    //   従来は未接続で、エクスポータが status:"ok" の定数を書いていた。
    //   参照元は emitFinalViolationReport() と emitCIArtifacts() の 2 つだけで、いずれも
    //   非 const メンバ。const メンバから触る経路が無いため mutable は不要（LINT-AE-011）。
    HBVerifierRuntime hbVerifier_;
    bool hasPreviousShadowCompare_{false};
    std::uint64_t lastSequenceId_{0};
    RuntimeSemanticHash lastSemanticHash_{};
    std::uint64_t lastObservationTimeNs_{0};
    std::uint64_t totalObservations_{0};
    std::uint64_t mismatchCount_{0};
    std::uint64_t monotonicViolationCount_{0};
    std::uint64_t cadenceViolationCount_{0};
    std::uint64_t escalationCount_{0};
    std::uint32_t burstMismatchCount_{0};
};

} // namespace convo::isr
