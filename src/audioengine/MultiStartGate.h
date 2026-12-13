#pragma once

//==============================================================================
// MultiStartGate.h
//
// C09S-7 (P0-C): Multi-start の実行可否と pending 状態遷移（設計 §4.7.5）。
//
//   multiStartPending は「まだ 1 回も試していない」ことだけを表す。
//   shouldRun == true は「runMultiStart() を呼んでよい」ことだけを意味し、
//   Multi-start の内部が成功したことは保証しない（RB-36）。
//
//   ワーカーのローカル変数だけを扱う。クラスのレイアウトを変えない。
//==============================================================================

namespace convo
{

struct MultiStartDecision
{
    bool shouldRun = false;      // この周で Multi-start を実行するか
    bool nextPending = false;    // 実行後の multiStartPending
};

// 副作用なし。同じ入力に対して常に同じ結果を返す。
[[nodiscard]] constexpr MultiStartDecision decideMultiStartRun(
    bool multiStartPending, bool hasActiveSession) noexcept
{
    const bool run = multiStartPending && hasActiveSession;
    return { run, run ? false : multiStartPending };
}

} // namespace convo
