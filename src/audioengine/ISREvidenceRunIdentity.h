#pragma once

#include <cstdint>
#include <string>

namespace convo::isr {

/**
 * 段階2: evidence の identity と順序（closure evidence の実測化で使う）。
 *
 * 4 層の識別:
 *   processToken  … プロセスをまたぐ stale の検出（<pid>-<開始 steady ns の 16 進>）
 *   runId         … runtime evidence run（CONVO_ISR_RUNTIME_RUN_ID、未設定なら runtime-local）
 *   scopeId       … 同一プロセス内の stale の検出（テストケースごとに進める。production は 0）
 *   publishTicket … プロセス全体で単調増加。closure artifact の鮮度（G2）の判定に使う
 *
 * runToken = processToken + "#" + scopeId。
 *
 * いずれも RT 経路から呼ばない。ticket の採番は relaxed な atomic 加算だけで、
 * 確保もロックもしない（publish callback から呼べる）。
 */

// 1 から採番する。0 は「登録なし」を表すため使わない。
[[nodiscard]] std::uint64_t acquireEvidenceTicket() noexcept;

// 最後に発行した ticket（診断用）。
[[nodiscard]] std::uint64_t lastIssuedEvidenceTicket() noexcept;

// CONVO_ISR_RUNTIME_RUN_ID があればその値、無ければ "runtime-local"。
[[nodiscard]] std::string runtimeEvidenceRunId();

// <pid>-<開始 steady ns の 16 進>。1 回だけ生成して以後は同じ値を返す。
[[nodiscard]] std::string evidenceProcessToken();

// テストケースの scope を 1 進め、新しい値を返す。production は呼ばない（0 のまま）。
[[nodiscard]] std::uint64_t beginEvidenceScope() noexcept;

// 現在の scope（production は 0）。
[[nodiscard]] std::uint64_t currentEvidenceScopeId() noexcept;

// processToken + "#" + scopeId。
[[nodiscard]] std::string evidenceRunTokenForScope (std::uint64_t scopeId);

// steady clock の ns（経過時間・順序付け用。証跡の生成時刻には使わない）。
[[nodiscard]] std::uint64_t evidenceNowNs() noexcept;

// ★ Phase 3A (P1-A): Unix epoch の ns。証跡の generatedAtNs はこの値を使う。
//   steady clock を epoch として扱ってはならない（duration には使わない）。
[[nodiscard]] std::uint64_t evidenceWallClockNs() noexcept;

// 証跡の generatedAtNs が従う clock domain 名（"unix-epoch-ns"）。
[[nodiscard]] const char* evidenceClockDomainName() noexcept;

}  // namespace convo::isr
