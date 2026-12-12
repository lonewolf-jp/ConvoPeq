//==============================================================================
// C09S7RetryPathRegressionTests.cpp
//
// C09S-7 (P0-C) 追加レビューで指摘された 2 件の不具合に対する回帰テスト。
//
//   不具合1: 初回取得が Unstable のとき retryInput がデフォルトのままになり、
//            resume / nowMs / engineRateHz が失われ、未取得 candidate が
//            failedKey として正規化されていた。
//   不具合2: advanceRetryAfterFailure() が state.reason を先に上書きするため、
//            recordSessionInitFailure() が回復前の理由を見られず、
//            条件2 / 条件4 で許可された試行の失敗時にバックオフが
//            リセットされなかった。
//
//   ★ PR #310 P1 (2026-12-11): 再試行入力・初期状態・失敗後遷移は
//   SessionInitRetryPolicy.h の製品関数（convo::makeSessionInitRetryInput /
//   makeInitialRetryState / advanceRetryAfterFailure）を直接呼ぶ。
//   テスト側に製品規則の写しを置かない。workerThreadMain() から同じ関数へ
//   至る呼び出し関係は製品側で維持される（本ファイルはその規則を検証する）。
//
//   実行: CMake ターゲット `C09S7RetryPathRegressionTests`。
//==============================================================================

#include "audioengine/RollbackSessionMatch.h"
#include "audioengine/SessionInitRetryPolicy.h"

#include <cstdio>
#include <cstdint>

namespace
{

int g_failures = 0;
int g_checks = 0;

void check (bool condition, const char* what)
{
    ++g_checks;
    if (condition)
        return;
    std::printf ("  [FAIL] %s\n", what);
    ++g_failures;
}

using convo::RollbackSessionKey;
using convo::SessionInitFailureReason;
using convo::SessionInitRetryState;
using convo::SessionInitRetryInput;

RollbackSessionKey key (std::uint64_t sessionId, int sampleRateHz, int bitDepth,
                        int bankIndex)
{
    return RollbackSessionKey { sessionId, sampleRateHz, bitDepth, bankIndex };
}

// 44100 Hz / 24 bit / mode 0 = bank 6（srBank 0, bdIdx 1）。
constexpr int kBank44100_24 = 6;
// 48000 Hz / 24 bit / mode 0 = bank 24（srBank 1, bdIdx 1）。
constexpr int kBank48000_24 = 24;

//------------------------------------------------------------------------------
// 製品コードの makeSessionInitRetryInput() と同じ組み立て。
//   captured は SignatureCaptureResult 相当（status と signature）。
//------------------------------------------------------------------------------
struct Capture
{
    bool captured = false;              // Captured のとき true
    RollbackSessionKey signature {};
};

SessionInitRetryInput inputFromCapture (const Capture& capture, int engineRateHz,
                                 std::uint64_t nowMs, bool resume)
{
    // 製品関数をそのまま呼ぶ（規則の写しを持たない）。
    return convo::makeSessionInitRetryInput (capture.signature, engineRateHz,
                                             capture.captured, nowMs, resume);
}

//------------------------------------------------------------------------------
// 製品コードの makeInitialRetryState() をそのまま呼ぶ（修正1 適用後）。
//   Captured のときだけ failedKey を正規化する。
//------------------------------------------------------------------------------
SessionInitRetryState initialRetryState (const SessionInitRetryInput& input,
                                             const Capture& capture,
                                             SessionInitFailureReason reason)
{
    // 製品関数をそのまま呼ぶ（規則の写しを持たない）。
    return convo::makeInitialRetryState (input, capture.captured, reason);
}

//------------------------------------------------------------------------------
// 製品コードの advanceRetryAfterFailure() をそのまま呼ぶ（修正2 適用後）。
//   記録処理 → resume → reason の順。
//------------------------------------------------------------------------------
SessionInitRetryState advanceAfterFailure (SessionInitRetryState state,
                                                const SessionInitRetryInput& input,
                                                const RollbackSessionKey& normalizedCandidate,
                                                SessionInitFailureReason reason)
{
    // 製品関数をそのまま呼ぶ（規則の写しを持たない）。
    return convo::advanceRetryAfterFailure (state, input, normalizedCandidate, reason);
}

//------------------------------------------------------------------------------
// A. 初回 Unstable: retryInput の欠落（不具合1）
//------------------------------------------------------------------------------
void runInitialUnstable()
{
    std::printf ("A. initial Unstable retry input\n");

    const Capture unstable { false, {} };     // 未取得（signature は全 0）
    const std::uint64_t firstNowMs = 123456;
    const int engineRateHz = 48000;
    const bool initialResume = true;

    const SessionInitRetryInput input =
        inputFromCapture (unstable, engineRateHz, firstNowMs, initialResume);

    // resume / nowMs / engineRateHz が実入力で埋まること。
    check (input.resume == initialResume, "A-1 resume is carried from the first attempt");
    check (input.nowMs == firstNowMs, "A-2 nowMs is the measured time, not 0");
    check (input.engineRateHz == engineRateHz, "A-3 engineRateHz is measured");
    check (! input.captureIsStable, "A-4 capture is marked unstable");

    const SessionInitRetryState state =
        initialRetryState (input, unstable, SessionInitFailureReason::UnstableCapture);

    check (state.armed, "A-5 the gate is armed after the initial failure");
    check (state.reason == SessionInitFailureReason::UnstableCapture, "A-6 reason is UnstableCapture");
    check (state.resume == initialResume, "A-7 resume is preserved in the retry state");
    check (state.nextAttemptMs == firstNowMs + convo::kSessionInitRetryInitialDelayMs,
           "A-8 the deadline is measured now + initial delay");
    check (state.backoffMs == convo::kSessionInitRetryInitialDelayMs, "A-9 backoff starts at the initial delay");
    check (state.failedEngineRateHz == engineRateHz, "A-10 engine rate is recorded");

    // 未取得 candidate を有効な failedKey として正規化していないこと。
    check (state.failedKey.sessionId == 0 && state.failedKey.sampleRateHz == 0
               && state.failedKey.bitDepth == 0 && state.failedKey.adaptiveCoeffBankIndex == 0,
           "A-11 an unstabilized candidate is not normalized into failedKey");

    // 押し出された failedKey が bank 代表値で埋まっていないこと（具体値で確認）。
    check (state.failedKey.sampleRateHz != 44100,
           "A-12 failedKey is not fabricated from the bank representative rate");

    // 初回 Unstable の後、条件2（取得回復）で再試行できること。
    const Capture recovered { true, key (2, 48000, 24, kBank48000_24) };
    const SessionInitRetryInput retryInput =
        inputFromCapture (recovered, engineRateHz, firstNowMs + 10, false);
    const auto evaluation = convo::evaluateSessionInitRetry (state, retryInput);
    check (evaluation.decision == convo::SessionInitRetryDecision::Attempt,
           "A-13 recovery from the initial Unstable is allowed by condition 2");
}

//------------------------------------------------------------------------------
// B. NoValidSampleRate からの回復（不具合2）
//------------------------------------------------------------------------------
void runNoValidRateRecovery()
{
    std::printf ("B. NoValidSampleRate recovery\n");

    // 初期失敗: レート不明。
    SessionInitRetryState state;
    state.armed = true;
    state.reason = SessionInitFailureReason::NoValidSampleRate;
    state.failedKey = key (0, 0, 24, 180);   // 範囲外 bank（段2 不成立）
    state.failedEngineRateHz = 0;
    state.backoffMs = 4000;
    state.nextAttemptMs = 4000;

    // 条件4: engine rate が 0 -> 48000 に回復。
    const SessionInitRetryInput retryInput =
        inputFromCapture (Capture { true, key (0, 0, 24, 180) }, 48000, 5000, false);
    const auto evaluation = convo::evaluateSessionInitRetry (state, retryInput);
    check (evaluation.decision == convo::SessionInitRetryDecision::Attempt,
           "B-1 condition 4 allows the retry after engine rate recovery");

    // その再試行が失敗した場合、バックオフは初期値へ戻る。
    const SessionInitRetryState next =
        advanceAfterFailure (state, retryInput, evaluation.normalizedCandidate,
                                  SessionInitFailureReason::InconsistentSignature);
    check (next.backoffMs == convo::kSessionInitRetryInitialDelayMs,
           "B-2 the backoff resets after a condition-4 permitted retry fails");
    check (next.nextAttemptMs == 5000 + convo::kSessionInitRetryInitialDelayMs,
           "B-3 the next deadline is measured now + initial delay");
    check (next.reason == SessionInitFailureReason::InconsistentSignature,
           "B-4 the new reason is recorded");
    check (next.failedEngineRateHz == 48000, "B-5 the recovered engine rate is recorded");

    // 更新順序によって回復判定が失われないこと:
    // reason を先に上書きする旧実装では、ここが 8000（倍）になっていた。
    check (next.backoffMs != 8000,
           "B-6 the backoff does not double when the recovery reason was overwritten first");

    // 条件4 が成立しない（engine rate 変化なし）連続失敗では倍になる。
    // failedKey は正規化済み（段3 で 48000 になった値）を持つ。
    SessionInitRetryState same = state;
    same.failedKey = key (0, 48000, 24, 180);
    same.failedEngineRateHz = 48000;
    const SessionInitRetryInput sameInput =
        inputFromCapture (Capture { true, key (0, 0, 24, 180) }, 48000, 5000, false);
    const auto sameEvaluation = convo::evaluateSessionInitRetry (same, sameInput);
    const SessionInitRetryState doubled =
        advanceAfterFailure (same, sameInput, sameEvaluation.normalizedCandidate,
                                  SessionInitFailureReason::NoValidSampleRate);
    check (doubled.backoffMs == convo::kSessionInitRetryMaxDelayMs,
           "B-7 an unchanged failed condition doubles the backoff up to the cap");
}

//------------------------------------------------------------------------------
// C. 条件2・3・4 の経路横断（許可された試行の失敗でバックオフが戻る）
//------------------------------------------------------------------------------
void runConditionPaths()
{
    std::printf ("C. condition paths 2/3/4\n");

    // 共通の基準: バックオフを 2000 まで進めた状態。
    SessionInitRetryState base;
    base.armed = true;
    base.backoffMs = 2000;
    base.nextAttemptMs = 2000;
    base.failedKey = key (0, 44100, 24, kBank44100_24);
    base.failedEngineRateHz = 44100;

    // --- 条件3: 署名（bank）が変わった ---
    {
        auto state = base;
        state.reason = SessionInitFailureReason::InconsistentSignature;
        const SessionInitRetryInput input =
            inputFromCapture (Capture { true, key (0, 44100, 24, kBank44100_24 + 1) }, 44100, 3000, false);
        const auto evaluation = convo::evaluateSessionInitRetry (state, input);
        check (evaluation.decision == convo::SessionInitRetryDecision::Attempt,
               "C-1 condition 3 allows the retry after a signature change");
        const auto next = advanceAfterFailure (state, input, evaluation.normalizedCandidate,
                                                    SessionInitFailureReason::InconsistentSignature);
        check (next.backoffMs == convo::kSessionInitRetryInitialDelayMs,
               "C-2 the backoff resets after a condition-3 permitted retry fails");
    }

    // --- 条件2: UnstableCapture からの取得回復 ---
    {
        auto state = base;
        state.reason = SessionInitFailureReason::UnstableCapture;
        const SessionInitRetryInput input =
            inputFromCapture (Capture { true, key (0, 44100, 24, kBank44100_24) }, 44100, 3000, false);
        const auto evaluation = convo::evaluateSessionInitRetry (state, input);
        check (evaluation.decision == convo::SessionInitRetryDecision::Attempt,
               "C-3 condition 2 allows the retry after a stable capture");
        const auto next = advanceAfterFailure (state, input, evaluation.normalizedCandidate,
                                                    SessionInitFailureReason::InconsistentSignature);
        check (next.backoffMs == convo::kSessionInitRetryInitialDelayMs,
               "C-4 the backoff resets after a condition-2 permitted retry fails");
        check (next.backoffMs != 4000,
               "C-5 the condition-2 reset is not skipped by the reason update order");
    }

    // --- 条件4: 外部レートの回復 ---
    {
        auto state = base;
        state.reason = SessionInitFailureReason::NoValidSampleRate;
        state.failedKey = key (0, 0, 24, 180);
        state.failedEngineRateHz = 0;
        const SessionInitRetryInput input =
            inputFromCapture (Capture { true, key (0, 0, 24, 180) }, 48000, 3000, false);
        const auto evaluation = convo::evaluateSessionInitRetry (state, input);
        check (evaluation.decision == convo::SessionInitRetryDecision::Attempt,
               "C-6 condition 4 allows the retry after engine rate recovery");
        const auto next = advanceAfterFailure (state, input, evaluation.normalizedCandidate,
                                                    SessionInitFailureReason::NoValidSampleRate);
        check (next.backoffMs == convo::kSessionInitRetryInitialDelayMs,
               "C-7 the backoff resets after a condition-4 permitted retry fails");
    }

    // --- 条件5 のみ（条件変化なし）では倍になる ---
    {
        auto state = base;
        state.reason = SessionInitFailureReason::InconsistentSignature;
        const SessionInitRetryInput input =
            inputFromCapture (Capture { true, key (0, 44100, 24, kBank44100_24) }, 44100, 3000, false);
        const auto evaluation = convo::evaluateSessionInitRetry (state, input);
        check (evaluation.decision == convo::SessionInitRetryDecision::Attempt,
               "C-8 condition 5 allows the retry at the deadline");
        const auto next = advanceAfterFailure (state, input, evaluation.normalizedCandidate,
                                                    SessionInitFailureReason::InconsistentSignature);
        check (next.backoffMs == 4000,
               "C-9 a condition-5-only retry doubles the backoff");
    }

    // --- reason を先に上書きすると壊れることの明示（旧実装の再現） ---
    //   ここでは「署名は同一で、条件4（engine rate の回復）だけが成立する」入力を使う。
    //   署名が変わると条件3 でもリセットされるため、順序の影響を分離できない。
    {
        auto state = base;
        state.reason = SessionInitFailureReason::NoValidSampleRate;
        state.failedKey = key (0, 44100, 24, kBank44100_24);
        state.failedEngineRateHz = 0;
        const SessionInitRetryInput input =
            inputFromCapture (Capture { true, key (0, 44100, 24, kBank44100_24) }, 48000, 3000, false);
        const auto evaluation = convo::evaluateSessionInitRetry (state, input);

        // 旧順序: reason を先に上書きしてから記録する。
        auto oldOrder = state;
        oldOrder.reason = SessionInitFailureReason::InconsistentSignature;
        oldOrder.resume = input.resume;
        convo::recordSessionInitFailure (oldOrder, input, evaluation.normalizedCandidate);

        // 新順序: 記録してから reason を上書きする。
        const auto newOrder = advanceAfterFailure (state, input,
                                                        evaluation.normalizedCandidate,
                                                        SessionInitFailureReason::InconsistentSignature);

        check (newOrder.backoffMs == convo::kSessionInitRetryInitialDelayMs,
               "C-10 the new order resets the backoff for condition 4");
        check (oldOrder.backoffMs == 4000,
               "C-11 the old order doubles it (reproduces the reported defect)");
        check (newOrder.backoffMs != oldOrder.backoffMs,
               "C-12 the two orders are observably different");
    }
}

//------------------------------------------------------------------------------
// D. 不具合1 の未取得 candidate が条件3 の比較を壊さないこと
//------------------------------------------------------------------------------
void runFabricatedKeyGuard()
{
    std::printf ("D. fabricated failedKey guard\n");

    // 初回 Unstable（failedKey は全 0）。
    const Capture unstable { false, {} };
    const auto state = initialRetryState (
        inputFromCapture (unstable, 44100, 1000, false), unstable,
        SessionInitFailureReason::UnstableCapture);

    // その後 Captured で同じ 3 要素が得られた場合、条件3（署名変化）で
    // Attempt になるのは正しい（403 でも failedKey は無効値のまま）。
    // ここで確認するのは「実在しない 44100/24/bank0 が failedKey として
    // 捏造されていないこと」であり、A-11 / A-12 と同じ契約を再掲する。
    check (state.failedKey.sampleRateHz == 0 && state.failedKey.bitDepth == 0
               && state.failedKey.adaptiveCoeffBankIndex == 0,
           "D-1 the initial Unstable failure keeps failedKey empty");

    // 同じ state に対して、正規化後 44100/24/bank6 の候補は条件3 で Attempt。
    const SessionInitRetryInput input =
        inputFromCapture (Capture { true, key (0, 44100, 24, kBank44100_24) }, 44100, 1010, false);
    const auto evaluation = convo::evaluateSessionInitRetry (state, input);
    check (evaluation.decision == convo::SessionInitRetryDecision::Attempt,
           "D-2 condition 3 allows the retry for a newly captured candidate");
}

//------------------------------------------------------------------------------
// E. ★ PR #310 Task 1A: UnstableCapture が継続している間、候補値が毎回変わっても
//    条件 3（候補値の変化）で再試行せず、backoff もリセットしない。
//    候補は毎回変える（単一値の繰り返しでは不具合を検出できない）。
//------------------------------------------------------------------------------
void runUnstableContinuousBackoff()
{
    std::printf ("E. unstable backoff is not bypassed by changing candidates\n");

    const Capture unstable { false, {} };
    SessionInitRetryState state =
        initialRetryState (inputFromCapture (unstable, 44100, 1000, true), unstable,
                           SessionInitFailureReason::UnstableCapture);

    check (state.backoffMs == convo::kSessionInitRetryInitialDelayMs,
           "E-1 the initial backoff is 250 ms");
    check (state.nextAttemptMs == 1250, "E-1 the deadline is now + 250 ms");
    check (state.failedKey.sampleRateHz == 0 && state.failedKey.bitDepth == 0
               && state.failedKey.adaptiveCoeffBankIndex == 0,
           "E-2 the initial Unstable failure keeps failedKey invalid");

    // 期限前: 候補値が変わっていても Attempt にならない（条件 3 の抑止）。
    const SessionInitRetryInput early = inputFromCapture (
        Capture { false, key (7, 0, 24, kBank48000_24) }, 44100,
        state.nextAttemptMs - 10, true);
    const auto earlyEval = convo::evaluateSessionInitRetry (state, early);
    check (earlyEval.decision == convo::SessionInitRetryDecision::Wait,
           "E-3 a changed unstable candidate does not bypass the backoff");
    check (earlyEval.matchedCondition == convo::SessionInitRetryCondition::None,
           "E-3 the early evaluation matches no condition");

    // 期限ごとに候補を変えながら失敗させる。backoff は 250 -> 500 -> 1000 -> ...
    const long long expected[] = { 500, 1000, 2000, 4000 };
    for (int i = 0; i < 4; ++i)
    {
        const auto bank = (i % 2 == 0) ? kBank44100_24 : kBank48000_24;
        const SessionInitRetryInput in = inputFromCapture (
            Capture { false, key (10 + static_cast<std::uint64_t> (i), 0, 24, bank) },
            44100, state.nextAttemptMs, true);
        const auto eval = convo::evaluateSessionInitRetry (state, in);
        check (eval.decision == convo::SessionInitRetryDecision::Attempt
                   && eval.matchedCondition == convo::SessionInitRetryCondition::BackoffElapsed,
               "E-4 the retry is allowed only by the elapsed backoff");
        state = advanceAfterFailure (state, in, eval.normalizedCandidate,
                                     SessionInitFailureReason::UnstableCapture);
        check (state.backoffMs == expected[i], "E-5 the backoff doubles on each unstable failure");
        check (state.failedKey.sampleRateHz == 0,
               "E-6 an unstable failure does not overwrite failedKey with a candidate");
    }

    // 上限 5000 ms で頭打ち。
    {
        const SessionInitRetryInput in = inputFromCapture (
            Capture { false, key (21, 0, 24, kBank44100_24) }, 44100,
            state.nextAttemptMs, true);
        const auto eval = convo::evaluateSessionInitRetry (state, in);
        check (eval.decision == convo::SessionInitRetryDecision::Attempt,
               "E-7 the retry at the cap is allowed");
        state = advanceAfterFailure (state, in, eval.normalizedCandidate,
                                     SessionInitFailureReason::UnstableCapture);
        check (state.backoffMs == convo::kSessionInitRetryMaxDelayMs,
               "E-7 the backoff is capped at 5000 ms");
    }

    // 安定回復: 条件 2 は維持され、backoff は初期値へ戻る。
    {
        const SessionInitRetryInput healed = inputFromCapture (
            Capture { true, key (0, 44100, 24, kBank44100_24) }, 44100,
            state.nextAttemptMs, true);
        const auto eval = convo::evaluateSessionInitRetry (state, healed);
        check (eval.decision == convo::SessionInitRetryDecision::Attempt
                   && eval.matchedCondition == convo::SessionInitRetryCondition::UnstableRecovered,
               "E-8 a stable capture still recovers through condition 2");
        state = advanceAfterFailure (state, healed, eval.normalizedCandidate,
                                     SessionInitFailureReason::InconsistentSignature);
        check (state.backoffMs == convo::kSessionInitRetryInitialDelayMs,
               "E-9 the backoff resets after the condition-2 permitted retry fails");
        check (state.failedKey.sampleRateHz > 0,
               "E-9 the recovered failure records a comparable failedKey");
    }

    // 安定回復後は通常の候補値変化（条件 3）が再び効く。
    {
        const SessionInitRetryInput changed = inputFromCapture (
            Capture { true, key (0, 48000, 24, kBank48000_24) }, 44100,
            state.nextAttemptMs - 1, true);
        const auto eval = convo::evaluateSessionInitRetry (state, changed);
        check (eval.decision == convo::SessionInitRetryDecision::Attempt
                   && eval.matchedCondition == convo::SessionInitRetryCondition::CandidateChanged,
               "E-10 a candidate change after recovery still allows the retry");
    }
}

//------------------------------------------------------------------------------
// F. ★ PR #310 Task 1B: drain wildcard の解除（製品関数 advanceDrainSession）。
//    Pure Policy 側の RB-42 と同じ遷移を、Retry/Drain 経路の回帰スイートからも
//    実際の製品関数を通して確認する。
//------------------------------------------------------------------------------
void runDrainWildcardReturnsToActive()
{
    std::printf ("F. drain wildcard returns to the active session\n");

    const RollbackSessionKey active = key (42, 44100, 24, kBank44100_24);
    const RollbackSessionKey newDsp = key (99, 44100, 24, kBank44100_24);

    // 1. 通常状態 -> wildcard 開始。
    const auto d1 = convo::advanceDrainSession ({}, active, true, newDsp);
    check (d1.drainSessionId == 0 && d1.nextState.wildcard,
           "F-1 a new dsp starts the wildcard");
    check (d1.nextState.lastObservedSessionId == 99
               && d1.nextState.hardResetGeneration == 1,
           "F-1 the new id and the first generation are recorded");

    // 2. 同じ新 DSP を継続観測 -> 維持（世代は進めない）。
    const auto d2 = convo::advanceDrainSession (d1.nextState, active, true, newDsp);
    check (d2.drainSessionId == 0 && d2.nextState.lastObservedSessionId == 99
               && d2.nextState.hardResetGeneration == 1,
           "F-2 the same new dsp keeps the wildcard and the generation");

    // 3. 別の新 DSP -> 次の HardReset（世代 +1）。
    const auto d3 = convo::advanceDrainSession (d2.nextState, active, true,
                                                key (123, 44100, 24, kBank44100_24));
    check (d3.drainSessionId == 0 && d3.nextState.lastObservedSessionId == 123
               && d3.nextState.hardResetGeneration == 2,
           "F-3 a different new dsp advances the generation");

    // 4. active の ID へ戻る -> wildcard 解除、active の ID で drain。
    const auto d4 = convo::advanceDrainSession (d3.nextState, active, true,
                                                key (42, 44100, 24, kBank44100_24));
    check (d4.drainSessionId == 42 && ! d4.nextState.wildcard,
           "F-4 returning to the active id clears the wildcard");
    check (d4.nextState.lastObservedSessionId == 0
               && d4.nextState.hardResetGeneration == 2,
           "F-4 the generation is kept as history when the wildcard is cleared");

    // 5. 解除後の新しい DSP は、保持した履歴から次の世代になる。
    const auto d5 = convo::advanceDrainSession (d4.nextState, active, true,
                                                key (77, 44100, 24, kBank44100_24));
    check (d5.drainSessionId == 0 && d5.nextState.wildcard
               && d5.nextState.hardResetGeneration == 3,
           "F-5 a new dsp after the clear advances from the preserved history");

    // 6. Unstable は状態を保持する。
    const auto d6 = convo::advanceDrainSession (d5.nextState, active, false,
                                                key (88, 44100, 24, kBank44100_24));
    check (d6.drainSessionId == 0 && d6.nextState.wildcard
               && d6.nextState.lastObservedSessionId == 77
               && d6.nextState.hardResetGeneration == 3,
           "F-6 an unstable capture keeps the wildcard state");

    // 7. 論理セッションの変更は既存どおり全解除。
    const auto d7 = convo::advanceDrainSession (d6.nextState, active, true,
                                                key (99, 48000, 24, kBank48000_24));
    check (d7.drainSessionId == 42 && ! d7.nextState.wildcard
               && d7.nextState.hardResetGeneration == 0,
           "F-7 a logical session change still clears the wildcard");
}

} // namespace

int main()
{
    std::printf ("=== C09S7RetryPathRegressionTests (C09S-7 fixes) ===\n");

    runInitialUnstable();
    runNoValidRateRecovery();
    runConditionPaths();
    runFabricatedKeyGuard();
    runUnstableContinuousBackoff();
    runDrainWildcardReturnsToActive();

    if (g_failures != 0)
    {
        std::printf ("C09S7RetryPathRegressionTests: %d/%d failure(s)\n", g_failures, g_checks);
        return 1;
    }

    std::printf ("C09S7RetryPathRegressionTests: PASS (%d checks)\n", g_checks);
    return 0;
}
