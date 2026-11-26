#pragma once
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include "AtomicAccess.h"
#include "TelemetryRecorder.h"
#include "LiveRuntimeEvidence.h"

namespace convo::isr {

// ★ 段階2: 既定の evidence root（<process cwd>/evidence）。
//   Engine の `evidenceRoot_` と exporter の引数はどちらもこの値を既定にする。
//   evidence tick の外で動く診断出力（停止経路・Debug）はこの関数を使わない。
[[nodiscard]] std::filesystem::path artifactRoot();

// ★ 段階3修正 (Minor 2): Debug ビルド時の manifest 収録対象か。
//   exportEvidence の Debug フィルタと 1 箇所で共有する（テスト可能にするため公開）。
[[nodiscard]] bool isDebugEvidenceArtifact (const char* name) noexcept;

// ★ 段階3修正3 (Major 1): エンジン終了時の最終 manifest 出力結果。
//   「プロセスの直近の結果」ではなく、エンジン識別子・runId・出力先 root に結び付けて
//   1 エンジン 1 件で保持する。並行終了でも上書きされず、参照は engineInstanceId で行う。
//   root が空のときは「gate を取得できず root を読めなかった」ことを表す（未試行・失敗）。
struct FinalManifestOutcome
{
    std::uint64_t engineInstanceId = 0;
    std::string runId {};
    std::filesystem::path root {};   // gate 取得失敗時は空（未取得で evidenceRoot_ を読まない）
    bool attempted = false;          // manifest の書込みを試みたか
    bool written = false;            // 実際に書けたか
    std::string failure {};          // "" 成功 / "gate_unavailable" / "write_failed"
};

// 記録は engineInstanceId 単位で上書きする（同一エンジンの再試行だけが自分を更新する）。
void recordFinalManifestOutcome (const FinalManifestOutcome& outcome) noexcept;

// 参照（消さない）。終了したエンジンの結果を、そのエンジン ID を指定して読む。
[[nodiscard]] std::optional<FinalManifestOutcome> peekFinalManifestOutcome (std::uint64_t engineInstanceId);

// 取得と消去（指定 ID の 1 件だけ。他のエンジンの状態に触れない）。
[[nodiscard]] std::optional<FinalManifestOutcome> takeFinalManifestOutcome (std::uint64_t engineInstanceId) noexcept;

// テストと異常系の後始末用（全件消去）。
void clearFinalManifestOutcomesForTest() noexcept;

class EvidenceExporter {
public:
    // exportEvidence: テレメトリデータを含むエビデンスを出力する。
    // forceFullEvidence: Release ビルドでも全 artifact を書き出す（実測証跡モード用）。
    //   既定 false。commit 経路は isForceEvidenceEmission() を渡し、live 検証の終了処理は
    //   true を渡す（B-11 A-3）。通常の Release 起動では常に false。
    //   snapshot: nullptr のときテレメトリ系は「未測定（理由つき）」を書く（B-11 A-4）。
    //   root: 出力先。既定は artifactRoot()。Engine は自分の evidenceRoot_ を渡す。
    //   ★ 段階3修正2 (Major 4): manifest は temp → サイズ検査 → rename で置換し、
    //   成否を lastManifestWriteSucceeded() に残す（出力失敗を成功扱いしない）。
    void exportEvidence(const TelemetryRecorder::TelemetrySnapshot* snapshot = nullptr,
                        uint64_t monotonicViolationCount = 0,
                        bool forceFullEvidence = false,
                        const std::filesystem::path& root = artifactRoot());

    // ★ 段階3修正2 (Major 4): 直近の exportEvidence が manifest を書けたか。
    [[nodiscard]] bool lastManifestWriteSucceeded() const noexcept
    {
        return convo::consumeAtomic (lastManifestWriteSucceeded_, std::memory_order_acquire);
    }

private:
    std::atomic<bool> lastManifestWriteSucceeded_ { false };
};

// ★ Live Runtime 証拠: 実行中のプロセス（AudioEngine）が観測した値を JSON に書く。
//   本関数は「受け取った値を書くだけ」で、Runtime の実行・値の生成・補完は行わない。
//   evidence/live_runtime_evidence.json を tmp + rename で書く。
//   戻り値: 書き込みに成功したら true。runId 空・時刻不整合・I/O 失敗は false（fail-closed）。
bool writeLiveRuntimeEvidence(const LiveRuntimeObservation& observation,
                              std::string* errorOut = nullptr,
                              const std::filesystem::path& root = artifactRoot());

class BudgetManager {
public:
    // ★ 段階3修正2 (3-2): 出力先は呼出し側の Evidence root（既定は従来の artifactRoot()）。
    void budgetCheck(const std::filesystem::path& root = artifactRoot());
};

class FailureHandler {
public:
    void handleFailure(const std::filesystem::path& root = artifactRoot());
};

class IntrospectionConsole {
public:
    void introspect(const std::filesystem::path& root = artifactRoot());
};

// ★ A(D1): 既存 artifact に runtime metadata（provenance/runId/generatedAtNs）を付与する。
void reapplyRuntimeMetadata(const std::filesystem::path& path,
                                   std::string_view runId,
                                   std::uint64_t generatedAtNs);

} // namespace convo::isr
