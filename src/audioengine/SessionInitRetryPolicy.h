#pragma once

//==============================================================================
// SessionInitRetryPolicy.h
//
// C09S-7 (P0-C): 学習セッション初期化の失敗を記録し、再試行の可否を判定する
// 純粋な型と関数。スレッドも Learner も AudioEngine も参照しない。
//
//   設計: doc/work113/20261204-0008-P0_C-C世代競合是正/C09S7-rollback-generation.md
//         §4.6（SessionInitFailureReason）/ §4.7.3.1（正規化と resume）/
//         §4.7.3.2（DrainSessionState）/ §4.7.4（再試行制御）
//   仕様: doc/work113/20261204-0008-P0_C-C世代競合是正/C09S7-test-spec.md
//         §1.6（型）/ §11（RB-33）/ §12（RB-34）/ §17（RB-39）/ §18（RB-40）/
//         §20（RB-42）/ §21（RB-43）
//
//   方針:
//     - ヘッダオンリー。新しい .cpp を作らない（ビルド構成を変えない）。
//     - 依存は <cstdint> と <limits>、および RollbackSessionMatch.h だけ。
//     - 判定は値で固定できる形にし、Worker 側は結果を受け取るだけにする。
//==============================================================================

#include <cstdint>
#include <limits>

#include "RollbackSessionMatch.h"

namespace convo
{

// バックオフの初期間隔・上限・停止確認のスライス幅（設計 §4.7.4）。
// PollInterval は待機を刻む実装値であり、実時間の上限を意味しない（RB-35 は
// 200 ms で判定する。25 ms を待機許容やバックオフ最大時間の根拠にしない）。
inline constexpr std::uint64_t kSessionInitRetryInitialDelayMs = 250;
inline constexpr std::uint64_t kSessionInitRetryMaxDelayMs = 5000;
inline constexpr std::uint64_t kSessionInitRetryPollIntervalMs = 25;

// レート変換不能を表す番兵。0 を「有効なレート」と誤解させない（設計 §6.2.4）。
inline constexpr int kRateCaptureFailed = std::numeric_limits<int>::min();

// bitDepth 未確定時の補完値。kAdaptiveBitDepthValues[0] と同じ 16。
inline constexpr int kSessionInitFallbackBitDepth = 16;

enum class SessionInitFailureReason : std::uint8_t
{
    None = 0,
    UnstableCapture,        // 取得が Unstable
    NoValidSampleRate,      // レートを確定できない
    InconsistentSignature   // 値域または内部整合性の違反
};

struct SessionInitRetryState
{
    bool armed = false;
    bool resume = false;                  // 直前に失敗した試行で使った resume
    RollbackSessionKey failedKey {};      // 比較用に正規化済み
    SessionInitFailureReason reason = SessionInitFailureReason::None;
    int failedEngineRateHz = 0;           // 外部 fallback 入力
    std::uint64_t backoffMs = 0;
    std::uint64_t nextAttemptMs = 0;      // steady_clock の ms
};

struct SessionInitRetryInput
{
    RollbackSessionKey candidate {};      // 実測のまま（正規化は評価側が行う）
    int engineRateHz = 0;                 // kRateCaptureFailed は「外部レート不明」
    bool captureIsStable = false;         // Captured のとき true
    bool resume = false;                  // この試行で実際に使った resume
    std::uint64_t nowMs = 0;
};

enum class SessionInitRetryDecision : std::uint8_t { Attempt = 0, Wait };

// 判定の根拠になった条件（設計 §4.7.4）。段階5 の E5 / E6 の出し分けに使う。
//   観測ログ専用の情報であり、判定そのものには影響しない。
enum class SessionInitRetryCondition : std::uint8_t
{
    None = 0,               // 条件が成立していない（Wait）
    NotArmed,               // 条件 1: 未武装。再試行判定ではない（E2 を出さない）
    UnstableRecovered,      // 条件 2: 取得の安定性が回復した
    CandidateChanged,       // 条件 3: 3 要素が失敗時と異なる
    EngineRateRecovered,    // 条件 4: 外部レートが回復した
    BackoffElapsed          // 条件 5: バックオフ満了
};

// 1 回の評価結果。判定と、その判定で使った正規化済み candidate を 1 つの値で返す。
// ワーカーは normalizedCandidate を sameAsActive の比較・HardReset 判定・
// 失敗記録で共有する（再正規化しない）。
// matchedCondition は末尾に置き、既定値を持つ（既存の `SessionInitRetryEvaluation
// retryEval {};` と `SessionInitRetryEvaluation result;` の両方を壊さない）。
struct SessionInitRetryEvaluation
{
    SessionInitRetryDecision decision = SessionInitRetryDecision::Wait;
    RollbackSessionKey normalizedCandidate {};
    SessionInitRetryCondition matchedCondition = SessionInitRetryCondition::None;
};

// 比較用の正規化（設計 §6.2）。規則は Learner 側の normalizeSessionSignature() と
// 同一で、レートの確定と bitDepth の補完だけを行う。bank は変更しない。
//   段 1: raw.sampleRateHz > 0 ならその値
//   段 2: bank が [0, 180) ならその srBank の代表値
//   段 3: engineRateHz が有効（> 0 かつ != kRateCaptureFailed）ならその値
//   段 4: 決まらない -> sampleRateHz = 0（呼び出し側が初期化を拒否する）
// 冪等: 正規化済みのキーへ再適用しても値は変わらない（RB-33 #19）。
[[nodiscard]] constexpr RollbackSessionKey normalizeForComparison(
    const RollbackSessionKey& raw, int engineRateHz) noexcept
{
    RollbackSessionKey normalized = raw;

    if (normalized.bitDepth <= 0)
        normalized.bitDepth = kSessionInitFallbackBitDepth;

    if (raw.sampleRateHz > 0)
    {
        // 段 1: 署名が既に持つ値。最も優先する。
        normalized.sampleRateHz = raw.sampleRateHz;
        return normalized;
    }

    if (raw.adaptiveCoeffBankIndex >= 0
        && raw.adaptiveCoeffBankIndex < kRollbackCoeffBankCount)
    {
        // 段 2: 範囲内 bank の代表値（整数 Hz で有限・正数が保証される）。
        const int srBank = raw.adaptiveCoeffBankIndex / kRollbackBanksPerSampleRate;
        normalized.sampleRateHz = kRollbackSampleRatesHz[srBank];
        return normalized;
    }

    if (engineRateHz > 0 && engineRateHz != kRateCaptureFailed)
    {
        // 段 3: 実デバイスレート。
        normalized.sampleRateHz = engineRateHz;
        return normalized;
    }

    // 段 4: 確定できない。0 は「レート不明」を表す。
    normalized.sampleRateHz = 0;
    return normalized;
}

// 正規化済みキー同士の比較。正規化は再適用しない（設計 §4.7.3.1）。
// sessionId は見ない（DSP 差し替えで 0 になり得るため）。
[[nodiscard]] constexpr bool isSameRetryCandidate(
    const RollbackSessionKey& failedKey, const RollbackSessionKey& candidate) noexcept
{
    return failedKey.sampleRateHz == candidate.sampleRateHz
        && failedKey.bitDepth == candidate.bitDepth
        && failedKey.adaptiveCoeffBankIndex == candidate.adaptiveCoeffBankIndex;
}

// 比較不能な failedKey（全 0）か。UnstableCapture の契約をテストからも確認できる。
[[nodiscard]] constexpr bool isZeroRetryKey(const RollbackSessionKey& key) noexcept
{
    return key.sessionId == 0 && key.sampleRateHz == 0
        && key.bitDepth == 0 && key.adaptiveCoeffBankIndex == 0;
}

// ★ PR #310 Task 1A: 不変条件
//   state.reason == UnstableCapture なら failedKey は全 0。
//   初期化・失敗記録・reason 遷移のすべての出口でこれを維持する。
constexpr void enforceUnstableFailedKeyInvariant(SessionInitRetryState& state) noexcept
{
    if (state.reason == SessionInitFailureReason::UnstableCapture)
    {
        state.failedKey = {};
    }
}

// activeSession との同一性比較に使う 3 要素比較。sessionId は見ない。
[[nodiscard]] constexpr bool sameSessionForCompare(
    const RollbackSessionKey& a, const RollbackSessionKey& b) noexcept
{
    return a.sampleRateHz == b.sampleRateHz
        && a.bitDepth == b.bitDepth
        && a.adaptiveCoeffBankIndex == b.adaptiveCoeffBankIndex;
}

// 再試行で使う resume を決める（設計 §4.7.3.1）。状態を変更しない。
//   セッション変更（Active あり）      : true（復元を試みる）
//   失敗系列の再試行（armed）          : 直前に失敗した試行と同じ値
//   初回試行                           : initialResume
[[nodiscard]] constexpr bool nextAttemptResume(
    bool hasActiveSession, const SessionInitRetryState& state,
    bool initialResume) noexcept
{
    if (hasActiveSession)
        return true;
    if (state.armed)
        return state.resume;
    return initialResume;
}

// 再試行ゲートの判定（設計 §4.7.4）。正規化は入口で 1 回だけ行い、
// 全経路で normalizedCandidate を返す。
//   条件 1: 未武装 -> Attempt
//   条件 2: UnstableCapture から取得が安定し、正規化後レートも有効 -> Attempt
//   条件 3: 3 要素（rate / bitDepth / bank）が失敗時と異なる -> Attempt
//   条件 4: NoValidSampleRate から外部レートが回復 -> Attempt
//   条件 5: バックオフ満了 -> Attempt / それ以外 -> Wait
[[nodiscard]] constexpr SessionInitRetryEvaluation evaluateSessionInitRetry(
    const SessionInitRetryState& state, const SessionInitRetryInput& input) noexcept
{
    SessionInitRetryEvaluation result;
    result.normalizedCandidate =
        normalizeForComparison(input.candidate, input.engineRateHz);

    if (!state.armed)
    {
        result.decision = SessionInitRetryDecision::Attempt;   // 条件 1
        result.matchedCondition = SessionInitRetryCondition::NotArmed;
        return result;
    }

    const RollbackSessionKey& candidate = result.normalizedCandidate;

    if (state.reason == SessionInitFailureReason::UnstableCapture
        && input.captureIsStable
        && candidate.sampleRateHz > 0
        && candidate.sampleRateHz != kRateCaptureFailed)
    {
        result.decision = SessionInitRetryDecision::Attempt;   // 条件 2
        result.matchedCondition = SessionInitRetryCondition::UnstableRecovered;
        return result;
    }

    // ★ PR #310 Task 1A (2026-12-12): UnstableCapture が継続している間は
    //   候補値の比較（条件 3）を行わない。Unstable の failedKey は無効値
    //   （全 0）のまま保持する契約なので、正規化後の candidate と必ず不一致に
    //   なり、条件 3 が毎回成立して 250 ms の backoff を迂回してしまう。
    //   安定回復（条件 2）は上で評価済みであり、この抑止は影響しない。
    const bool unstableStillUnstable =
        state.reason == SessionInitFailureReason::UnstableCapture
        && !input.captureIsStable;

    if (!unstableStillUnstable
        && !isSameRetryCandidate(state.failedKey, candidate))
    {
        result.decision = SessionInitRetryDecision::Attempt;   // 条件 3
        result.matchedCondition = SessionInitRetryCondition::CandidateChanged;
        return result;
    }

    if (state.reason == SessionInitFailureReason::NoValidSampleRate
        && input.engineRateHz != kRateCaptureFailed
        && input.engineRateHz > 0
        && input.engineRateHz != state.failedEngineRateHz)
    {
        result.decision = SessionInitRetryDecision::Attempt;   // 条件 4
        result.matchedCondition = SessionInitRetryCondition::EngineRateRecovered;
        return result;
    }

    // 条件 5
    if (input.nowMs >= state.nextAttemptMs)
    {
        result.decision = SessionInitRetryDecision::Attempt;
        result.matchedCondition = SessionInitRetryCondition::BackoffElapsed;
    }
    else
    {
        result.decision = SessionInitRetryDecision::Wait;
        result.matchedCondition = SessionInitRetryCondition::None;
    }
    return result;
}

// 失敗を記録してバックオフを進める（設計 §4.7.4 の責務表）。
//   armed / failedKey / failedEngineRateHz / backoffMs / nextAttemptMs を更新する。
//   reason と resume は変更しない（Learner 側が設定する）。
//   failedKey には評価済みの normalizedCandidate をそのまま記録する（再正規化しない）。
//   バックオフは、条件 2〜4 で許可された試行（取得の安定性の回復・署名の変化・
//   外部レートの回復）では 250 に戻し、同一条件の連続失敗（条件 5 のみ）では
//   倍にして 5,000 で頭打ちにする（RB-34 #1〜#8）。
constexpr void recordSessionInitFailure(
    SessionInitRetryState& state, const SessionInitRetryInput& input,
    const RollbackSessionKey& normalizedCandidate,
    SessionInitFailureReason nextReason) noexcept
{
    // 旧 reason は「許可された試行の失敗か」の判定にだけ使う（C-4 の順序）。
    // 新しい reason は「次の状態で failedKey を有効にしてよいか」を決める。
    const bool oldUnstable =
        state.reason == SessionInitFailureReason::UnstableCapture;
    const bool nextUnstable =
        nextReason == SessionInitFailureReason::UnstableCapture;
    const bool unstableContinues = oldUnstable && nextUnstable;

    // 条件 2: 旧 reason が Unstable で、今回の失敗が Unstable ではない。
    //   failedKey を無効値のまま保持しているため、候補比較では回復を判定できない。
    const bool permittedByUnstableRecovery =
        oldUnstable && !nextUnstable && input.captureIsStable
        && normalizedCandidate.sampleRateHz > 0
        && normalizedCandidate.sampleRateHz != kRateCaptureFailed;

    // 条件 3: Unstable の継続中は failedKey が全 0 であり、候補比較を行わない。
    const bool keyChanged =
        !state.armed
        || (!unstableContinues
            && !isSameRetryCandidate(state.failedKey, normalizedCandidate));

    // 条件 4: 外部レートの回復。次の失敗が Unstable なら回復として扱わない。
    const bool recoveredEngineRate =
        state.reason == SessionInitFailureReason::NoValidSampleRate
        && !nextUnstable
        && input.engineRateHz != kRateCaptureFailed
        && input.engineRateHz > 0
        && input.engineRateHz != state.failedEngineRateHz;

    if (permittedByUnstableRecovery || keyChanged || recoveredEngineRate)
        state.backoffMs = kSessionInitRetryInitialDelayMs;
    else
        state.backoffMs = state.backoffMs * 2;

    if (state.backoffMs > kSessionInitRetryMaxDelayMs)
        state.backoffMs = kSessionInitRetryMaxDelayMs;

    state.armed = true;

    // ★ Task 1A: 最終 reason が Unstable なら failedKey は全 0。
    //   Unstable 以外では、評価済みの normalizedCandidate をそのまま記録する。
    if (nextUnstable)
        state.failedKey = {};
    else
        state.failedKey = normalizedCandidate;

    state.failedEngineRateHz = input.engineRateHz;
    state.nextAttemptMs = input.nowMs + state.backoffMs;
}

// 既存の 3 引数呼出し（純粋関数テスト）は「次の reason = 現在の reason」として扱う。
constexpr void recordSessionInitFailure(
    SessionInitRetryState& state, const SessionInitRetryInput& input,
    const RollbackSessionKey& normalizedCandidate) noexcept
{
    recordSessionInitFailure(state, input, normalizedCandidate, state.reason);
}

// ★ PR #310 P1 (2026-12-11): 製品とテストが同じ実装を通るための純粋関数。
//   これまで NoiseShaperLearner の private static にあった組み立てをここへ移し、
//   Learner 側は薄いラッパーにする。テストはこの関数を直接呼ぶため、
//   製品側の規則が変わればテストも同じ関数の変更として検出できる。
[[nodiscard]] inline SessionInitRetryInput makeSessionInitRetryInput(
    const RollbackSessionKey& candidate, int engineRateHz,
    bool capturedIsStable, std::uint64_t nowMs, bool resume) noexcept
{
    SessionInitRetryInput input;
    input.candidate = candidate;
    input.engineRateHz = engineRateHz;
    input.captureIsStable = capturedIsStable;
    input.resume = resume;
    input.nowMs = nowMs;
    return input;
}

[[nodiscard]] inline SessionInitRetryState makeInitialRetryState(
    const SessionInitRetryInput& input, bool capturedIsStable,
    SessionInitFailureReason reason) noexcept
{
    SessionInitRetryState state;
    state.armed = true;
    state.resume = input.resume;
    state.reason = reason;
    state.failedEngineRateHz = input.engineRateHz;
    state.backoffMs = kSessionInitRetryInitialDelayMs;
    state.nextAttemptMs = input.nowMs + kSessionInitRetryInitialDelayMs;

    // ★ PR #310 Task 1A: 最終 reason が UnstableCapture なら failedKey は全 0。
    //   capturedIsStable だけで決めず、reason を基準にする。Unstable 以外で
    //   取得が安定している場合だけ正規化した candidate を記録する。
    if (reason == SessionInitFailureReason::UnstableCapture)
        state.failedKey = {};
    else if (capturedIsStable)
        state.failedKey = normalizeForComparison(input.candidate, input.engineRateHz);
    else
        state.failedKey = {};

    enforceUnstableFailedKeyInvariant(state);
    return state;
}

[[nodiscard]] inline SessionInitRetryState advanceRetryAfterFailure(
    SessionInitRetryState state, const SessionInitRetryInput& input,
    const RollbackSessionKey& normalizedCandidate,
    SessionInitFailureReason reason) noexcept
{
    // 記録処理は「呼び出し前の state」と「新しい reason」の両方を見る。
    // 旧 reason は条件 2/4 の回復判定に、新 reason は failedKey の有効性に使う。
    recordSessionInitFailure(state, input, normalizedCandidate, reason);
    state.resume = input.resume;
    state.reason = reason;
    enforceUnstableFailedKeyInvariant(state);
    return state;
}

// 成功時にゲートをクリアする。resume は保持する（RB-34 #12）。
// 値の誤用は nextAttemptResume() が防ぐ（armed == false かつ Active ありなら true）。
constexpr void clearSessionInitRetry(SessionInitRetryState& state) noexcept
{
    state.armed = false;
    state.backoffMs = 0;
    state.nextAttemptMs = 0;
    enforceUnstableFailedKeyInvariant(state);
}

// HardReset 後の drain wildcard（設計 §4.7.3.2）。
struct DrainSessionState
{
    bool wildcard = false;                    // false のとき active の ID を使う
    std::uint64_t lastObservedSessionId = 0;  // wildcard 中に観測した新 DSP の ID
    std::uint32_t hardResetGeneration = 0;    // 同一 activeSession 中の HardReset 回数
};

struct DrainSessionDecision
{
    std::uint64_t drainSessionId = 0;         // drainCaptureQueue に渡す sessionId
    DrainSessionState nextState {};
};

// 1 回分の drain 用キーを決める（RB-40）。正規化はしない。
//   Captured・3 要素同一・候補 ID が非 0・active と異なる -> sessionId = 0
//   それ以外 -> activeKey をそのまま返す（sessionId を 0 にしない）
[[nodiscard]] constexpr RollbackSessionKey makeDrainSession(
    const RollbackSessionKey& activeKey,
    bool capturedIsStable,
    const RollbackSessionKey& normalizedCandidate) noexcept
{
    RollbackSessionKey drain = activeKey;

    if (! capturedIsStable)
        return drain;

    if (normalizedCandidate.sessionId != 0
        && normalizedCandidate.sessionId != activeKey.sessionId
        && sameSessionForCompare(activeKey, normalizedCandidate))
    {
        drain.sessionId = 0;   // 任意の sessionId を受け入れるワイルドカード
    }

    return drain;
}

// drain 用の sessionId と状態を 1 周分進める（RB-42）。正規化はしない。
// Unstable（capturedIsStable == false）では候補を参照せず、状態を失わない。
[[nodiscard]] constexpr DrainSessionDecision advanceDrainSession(
    const DrainSessionState& state,
    const RollbackSessionKey& activeKey,
    bool capturedIsStable,
    const RollbackSessionKey& normalizedCandidate) noexcept
{
    DrainSessionDecision decision;
    decision.nextState = state;
    decision.drainSessionId = state.wildcard ? 0 : activeKey.sessionId;

    if (! capturedIsStable)
        return decision;   // Unstable: 状態も ID も変えない

    if (activeKey.sessionId == 0)
    {
        // 既に任意受理。検出する意味がない。
        decision.nextState = {};
        decision.drainSessionId = 0;
        return decision;
    }

    if (! sameSessionForCompare(activeKey, normalizedCandidate))
    {
        // 論理セッションが変わった。旧ブロックを受け入れない。
        decision.nextState = {};
        decision.drainSessionId = activeKey.sessionId;
        return decision;
    }

    if (normalizedCandidate.sessionId == 0)
    {
        // 新しい ID を観測していない。ワイルドカードを開始しない。
        return decision;
    }

    // ★ PR #310 Task 1B (2026-12-12): wildcard 中に候補の sessionId が
    //   active と同じ値へ戻った場合は、wildcard を解除して通常の drain に戻す。
    //   ID が一致しているため active の ID で drain しても同じ DSP のブロックを
    //   取りこぼさない（3 要素が同一であることは上で確認済み）。
    //   hardResetGeneration は「同一 activeSession 中の HardReset 回数」の履歴
    //   なので、解除だけを理由にゼロクリアしない。
    if (state.wildcard && normalizedCandidate.sessionId == activeKey.sessionId)
    {
        decision.nextState = {};
        decision.nextState.hardResetGeneration = state.hardResetGeneration;
        decision.drainSessionId = activeKey.sessionId;
        return decision;
    }

    // 開始判定は makeDrainSession() と同じ条件を 1 か所で使う。
    if (makeDrainSession(activeKey, true, normalizedCandidate).sessionId == 0)
    {
        decision.nextState.wildcard = true;
        if (state.wildcard && state.lastObservedSessionId == normalizedCandidate.sessionId)
        {
            // 同じ新 DSP。維持（世代は進めない）。
            decision.nextState.lastObservedSessionId = state.lastObservedSessionId;
            decision.nextState.hardResetGeneration = state.hardResetGeneration;
        }
        else
        {
            // 最初の HardReset、または wildcard 中に別の ID を観測した次の HardReset。
            decision.nextState.lastObservedSessionId = normalizedCandidate.sessionId;
            decision.nextState.hardResetGeneration = state.hardResetGeneration + 1;
        }
        decision.drainSessionId = 0;
    }

    return decision;
}

} // namespace convo
