//==============================================================================
// C09S7PurePolicyTests.cpp
//
// C09S-7 (P0-C) の pure テスト（RB-10〜RB-12 / RB-15〜RB-21 / RB-33 / RB-34 /
// RB-36〜RB-40 / RB-42 / RB-43）。Learner もエンジンもスレッドも起動しない。
//
//   設計: doc/work113/20261204-0008-P0_C-C世代競合是正/C09S7-rollback-generation.md
//   仕様: 同 C09S7-test-spec.md
//
//   実行: CMake ターゲット `C09S7PurePolicyTests`（JUCE 非依存）。
//   製品と同じ純粋ヘッダを直接呼ぶ。テスト側に判定の写しを作らない。
//==============================================================================

#include "audioengine/MultiStartGate.h"
#include "audioengine/RollbackSessionMatch.h"
#include "audioengine/SessionInitRetryPolicy.h"

#include <cmath>
#include <iterator>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace
{

int g_failures = 0;
int g_checks = 0;
int g_caseFailures = 0;

void check (bool condition, const char* what)
{
    ++g_checks;
    if (condition)
        return;
    std::printf ("  [FAIL] %s\n", what);
    ++g_failures;
}

void beginCase (const char* name)
{
    std::printf ("%s\n", name);
    g_caseFailures = g_failures;
}

void endCase()
{
    if (g_failures == g_caseFailures)
        std::printf ("  PASS\n");
}

using convo::RollbackSessionKey;
using convo::RollbackMatchResult;
using convo::SessionInitFailureReason;
using convo::SessionInitRetryCondition;
using convo::SessionInitRetryDecision;
using convo::SessionInitRetryEvaluation;
using convo::SessionInitRetryInput;
using convo::SessionInitRetryState;

RollbackSessionKey makeKey (std::uint64_t sessionId, int sampleRateHz, int bitDepth,
                            int bankIndex) noexcept
{
    return RollbackSessionKey { sessionId, sampleRateHz, bitDepth, bankIndex };
}

// bank の複合番号から、内部整合する sampleRateHz と bitDepth を求める。
int bankRateHz (int bank) noexcept
{
    return convo::kRollbackSampleRatesHz[bank / convo::kRollbackBanksPerSampleRate];
}

int bankBitDepth (int bank) noexcept
{
    const int bdIdx = (bank / convo::kRollbackLearningModeCount) % convo::kRollbackBitDepthCount;
    return bdIdx == 0 ? 16 : (bdIdx == 1 ? 24 : 32);
}

RollbackSessionKey makeBankKey (std::uint64_t sessionId, int bank) noexcept
{
    return makeKey (sessionId, bankRateHz (bank), bankBitDepth (bank), bank);
}

constexpr int kBank44100_16 = 0;
constexpr int kBank44100_24_mode0 = 6;
constexpr int kBank44100_24_mode4 = 10;
constexpr int kBank48000_24 = 24;
constexpr int kBank768000_32 = 179;

//==============================================================================
// RB-10〜RB-12: 複合バンク番号の範囲（設計 §9.5）
//==============================================================================
void runRb10To12()
{
    beginCase ("RB-10..12 compound bank boundaries");

    // RB-10: 正常な複合バンク番号を誤って拒否しない（第 3 版の誤りの検出器）。
    const int validBanks[] = { 0, 9, 10, 179 };
    for (int bank : validBanks)
    {
        const auto key = makeBankKey (42, bank);
        check (convo::evaluateRollbackSessionMatch (key, key) == RollbackMatchResult::Match,
               "RB-10 a valid compound bank matches itself");
        check (convo::isConsistentSessionKey (key),
               "RB-10 a valid compound bank is internally consistent");
    }

    // RB-11 / RB-12: 範囲外は snapshot 側で拒否する（clamp の不在）。
    //   現在側は有効な 48000/24/bank 24 に固定する。
    const auto current = makeKey (42, 48000, 24, kBank48000_24);
    const int tooLargeBanks[] = { 180, 181, 1000 };
    for (int bank : tooLargeBanks)
    {
        const auto snapshot = makeKey (42, 48000, 24, bank);
        check (convo::evaluateRollbackSessionMatch (snapshot, current)
                   == RollbackMatchResult::InvalidSnapshotSession,
               "RB-11 a bank above the upper bound is invalid");
    }

    const int negativeBanks[] = { -1, -100 };
    for (int bank : negativeBanks)
    {
        const auto snapshot = makeKey (42, 48000, 24, bank);
        check (convo::evaluateRollbackSessionMatch (snapshot, current)
                   == RollbackMatchResult::InvalidSnapshotSession,
               "RB-12 a negative bank is invalid");
    }
}

//==============================================================================
// RB-15〜RB-20: 内部整合性（設計 §9.7.1）
//   正しい署名: sessionId 42 / 48000 / 24 / bank 24
//==============================================================================
void runRb15To20()
{
    beginCase ("RB-15..20 internal consistency of both sides");

    const auto good = makeKey (42, 48000, 24, kBank48000_24);
    check (convo::evaluateRollbackSessionMatch (good, good) == RollbackMatchResult::Match,
           "RB-15..20 preconditions: the reference signature matches itself");

    check (convo::evaluateRollbackSessionMatch (makeKey (42, 44100, 24, kBank48000_24), good)
               == RollbackMatchResult::InvalidSnapshotSession,
           "RB-15 a snapshot rate that contradicts the bank is invalid");
    check (convo::evaluateRollbackSessionMatch (good, makeKey (42, 44100, 24, kBank48000_24))
               == RollbackMatchResult::InvalidCurrentSession,
           "RB-16 a current rate that contradicts the bank is invalid");
    check (convo::evaluateRollbackSessionMatch (makeKey (42, 48000, 32, kBank48000_24), good)
               == RollbackMatchResult::InvalidSnapshotSession,
           "RB-17 a snapshot bit depth that contradicts the bank is invalid");
    check (convo::evaluateRollbackSessionMatch (good, makeKey (42, 48000, 32, kBank48000_24))
               == RollbackMatchResult::InvalidCurrentSession,
           "RB-18 a current bit depth that contradicts the bank is invalid");

    // RB-19: 両側が同じ不整合値でも Match にしない（4 要素比較だけの実装を検出）。
    const auto brokenSame = makeKey (42, 44100, 24, kBank48000_24);
    check (convo::evaluateRollbackSessionMatch (brokenSame, brokenSame)
               == RollbackMatchResult::InvalidSnapshotSession,
           "RB-19 two identical broken signatures are not a match");

    // RB-20: 両側とも不整合でも snapshot 側の理由を優先する（判定順の固定）。
    check (convo::evaluateRollbackSessionMatch (makeKey (42, 44100, 24, kBank48000_24),
                                               makeKey (42, 48000, 32, kBank48000_24))
               == RollbackMatchResult::InvalidSnapshotSession,
           "RB-20 the snapshot side is judged first");
}

//==============================================================================
// RB-21: 最近傍 bank の境界（設計 §9.7.2）
//==============================================================================
void runRb21()
{
    beginCase ("RB-21 nearest bank at every midpoint");

    constexpr int pairs = convo::kRollbackSampleRateBankCount - 1;
    for (int i = 0; i < pairs; ++i)
    {
        const int lower = convo::kRollbackSampleRatesHz[i];
        const int upper = convo::kRollbackSampleRatesHz[i + 1];
        const int midpoint = (lower + upper) / 2;

        check (convo::nearestBankOf (lower) == i, "RB-21 the lower endpoint maps to its bank");
        check (convo::nearestBankOf (midpoint - 1) == i,
               "RB-21 just below the midpoint maps to the lower bank");
        check (convo::nearestBankOf (midpoint) == i,
               "RB-21 the midpoint maps to the lower bank");
        check (convo::nearestBankOf (midpoint + 1) == i + 1,
               "RB-21 just above the midpoint maps to the upper bank");
        check (convo::nearestBankOf (upper) == i + 1,
               "RB-21 the upper endpoint maps to its bank");
    }

    // 代表値で、srBank と判定が一致することを固定する（表の再掲）。
    check (convo::nearestBankOf (46049) == 0, "RB-21 46049 is bank 0");
    check (convo::nearestBankOf (46050) == 0, "RB-21 46050 (equal distance) is bank 0");
    check (convo::nearestBankOf (46051) == 1, "RB-21 46051 is bank 1");
}

//==============================================================================
// RB-33: 再試行ゲートの判定（仕様 §11.3）
//==============================================================================
SessionInitRetryState armedState (SessionInitFailureReason reason,
                                  const RollbackSessionKey& failedKey,
                                  int failedEngineRateHz,
                                  std::uint64_t nextAttemptMs)
{
    SessionInitRetryState state;
    state.armed = true;
    state.reason = reason;
    state.failedKey = failedKey;
    state.failedEngineRateHz = failedEngineRateHz;
    state.backoffMs = convo::kSessionInitRetryInitialDelayMs;
    state.nextAttemptMs = nextAttemptMs;
    return state;
}

SessionInitRetryInput makeInput (const RollbackSessionKey& candidate, int engineRateHz,
                                 bool captureIsStable, std::uint64_t nowMs,
                                 bool resume = false)
{
    SessionInitRetryInput input;
    input.candidate = candidate;
    input.engineRateHz = engineRateHz;
    input.captureIsStable = captureIsStable;
    input.resume = resume;
    input.nowMs = nowMs;
    return input;
}

void runRb33()
{
    beginCase ("RB-33 retry gate decisions");

    const auto failedKey = makeKey (42, 44100, 24, kBank44100_24_mode0);

    // #1 未武装 -> Attempt（条件 1）。正規化は早期 return でも行う。
    {
        const SessionInitRetryState state;
        const auto result = convo::evaluateSessionInitRetry (
            state, makeInput (makeKey (0, 0, 24, kBank44100_16), 44100, true, 100));
        check (result.decision == SessionInitRetryDecision::Attempt, "RB-33 #1 is Attempt");
        check (result.matchedCondition == SessionInitRetryCondition::NotArmed,
               "RB-33 #1 is the not-armed condition");
        check (result.normalizedCandidate.sampleRateHz == 44100,
               "RB-33 #21 an unarmed evaluation still normalizes the candidate");
    }

    const auto inconsistent = armedState (SessionInitFailureReason::InconsistentSignature,
                                          failedKey, 44100, 250);

    // #2 t=100 同一候補 -> Wait
    {
        const auto r = convo::evaluateSessionInitRetry (
            inconsistent, makeInput (failedKey, 44100, true, 100));
        check (r.decision == SessionInitRetryDecision::Wait, "RB-33 #2 is Wait");
        check (r.normalizedCandidate.sampleRateHz == 44100
                   && r.normalizedCandidate.bitDepth == 24
                   && r.normalizedCandidate.adaptiveCoeffBankIndex == kBank44100_24_mode0,
               "RB-33 #22 the normalized candidate equals the failed key");
    }
    // #3 t=250 満了 -> Attempt
    {
        const auto r = convo::evaluateSessionInitRetry (
            inconsistent, makeInput (failedKey, 44100, true, 250));
        check (r.decision == SessionInitRetryDecision::Attempt, "RB-33 #3 is Attempt");
        check (r.matchedCondition == SessionInitRetryCondition::BackoffElapsed,
               "RB-33 #3 is the backoff elapsed condition");
    }
    // #4 rate だけ違う / #5 bitDepth だけ違う / #6 bank だけ違う -> Attempt
    {
        const auto rate = convo::evaluateSessionInitRetry (
            inconsistent, makeInput (makeKey (42, 48000, 24, kBank44100_24_mode0), 44100, true, 100));
        check (rate.decision == SessionInitRetryDecision::Attempt, "RB-33 #4 is Attempt");
        check (rate.matchedCondition == SessionInitRetryCondition::CandidateChanged,
               "RB-33 #4 is the candidate changed condition");

        const auto depth = convo::evaluateSessionInitRetry (
            inconsistent, makeInput (makeKey (42, 44100, 32, kBank44100_24_mode0), 44100, true, 100));
        check (depth.decision == SessionInitRetryDecision::Attempt, "RB-33 #5 is Attempt");

        const auto bank = convo::evaluateSessionInitRetry (
            inconsistent, makeInput (makeKey (42, 44100, 24, kBank44100_16), 44100, true, 100));
        check (bank.decision == SessionInitRetryDecision::Attempt, "RB-33 #6 is Attempt");
    }
    // #7 UnstableCapture から取得が安定 -> Attempt（条件 2）
    {
        const auto unstable = armedState (SessionInitFailureReason::UnstableCapture,
                                          failedKey, 44100, 250);
        const auto r = convo::evaluateSessionInitRetry (
            unstable, makeInput (failedKey, 44100, true, 1));
        check (r.decision == SessionInitRetryDecision::Attempt, "RB-33 #7 is Attempt");
        check (r.matchedCondition == SessionInitRetryCondition::UnstableRecovered,
               "RB-33 #7 is the unstable recovered condition");
    }
    // #8 / #9 NoValidSampleRate から engine rate が回復するか
    {
        const auto noRate = armedState (SessionInitFailureReason::NoValidSampleRate,
                                        failedKey, 0, 250);
        const auto recovered = convo::evaluateSessionInitRetry (
            noRate, makeInput (failedKey, 44100, true, 1));
        check (recovered.decision == SessionInitRetryDecision::Attempt, "RB-33 #8 is Attempt");
        check (recovered.matchedCondition == SessionInitRetryCondition::EngineRateRecovered,
               "RB-33 #8 is the engine rate recovered condition");

        const auto stillZero = convo::evaluateSessionInitRetry (
            noRate, makeInput (failedKey, 0, true, 1));
        check (stillZero.decision == SessionInitRetryDecision::Wait, "RB-33 #9 is Wait");
    }
    // #10 sessionId だけ違う -> Wait（sessionId は比較しない）
    {
        const auto r = convo::evaluateSessionInitRetry (
            inconsistent, makeInput (makeKey (99, 44100, 24, kBank44100_24_mode0), 44100, true, 100));
        check (r.decision == SessionInitRetryDecision::Wait, "RB-33 #10 is Wait");
    }
    // #11 0 Hz + 有効 bank は段 2 で 44100 に正規化される -> Wait
    {
        const auto r = convo::evaluateSessionInitRetry (
            inconsistent, makeInput (makeKey (77, 0, 24, kBank44100_24_mode0), 44100, true, 100));
        check (r.decision == SessionInitRetryDecision::Wait,
               "RB-33 #11 normalizes 0 Hz with a valid bank before comparing");
        check (r.normalizedCandidate.sampleRateHz == 44100,
               "RB-33 #11 the normalized rate is the bank representative");
    }
    // #12 engine rate が違っても段 2 が先 -> Wait
    {
        const auto r = convo::evaluateSessionInitRetry (
            inconsistent, makeInput (makeKey (42, 0, 24, kBank44100_24_mode0), 48000, true, 100));
        check (r.decision == SessionInitRetryDecision::Wait,
               "RB-33 #12 stage 2 wins over stage 3");
        check (r.normalizedCandidate.sampleRateHz == 44100,
               "RB-33 #12 the normalized rate does not become the engine rate");
    }
    // #12a 段 2 が不成立のときだけ段 3 が比較値を変える -> Attempt
    {
        const auto noRate = armedState (SessionInitFailureReason::NoValidSampleRate,
                                        makeKey (42, 0, 24, 180), 0, 250);
        const auto r = convo::evaluateSessionInitRetry (
            noRate, makeInput (makeKey (42, 0, 24, 180), 48000, true, 1));
        check (r.decision == SessionInitRetryDecision::Attempt, "RB-33 #12a is Attempt");
        check (r.normalizedCandidate.sampleRateHz == 48000,
               "RB-33 #12a stage 3 supplies the engine rate");
    }
    // #13 bitDepth を比較対象に含める
    {
        const auto r = convo::evaluateSessionInitRetry (
            inconsistent, makeInput (makeKey (42, 44100, 32, kBank44100_24_mode0), 44100, true, 100));
        check (r.decision == SessionInitRetryDecision::Attempt, "RB-33 #13 is Attempt");
    }
    // #14〜#18 sameSessionForCompare
    {
        const auto a = makeKey (42, 44100, 24, kBank44100_24_mode0);
        check (convo::sameSessionForCompare (a, a), "RB-33 #14 identical keys compare equal");
        check (! convo::sameSessionForCompare (a, makeKey (42, 44100, 32, kBank44100_24_mode0)),
               "RB-33 #15 a bit depth change is visible");
        check (! convo::sameSessionForCompare (a, makeKey (42, 48000, 24, kBank44100_24_mode0)),
               "RB-33 #16 a rate change is visible");
        check (! convo::sameSessionForCompare (a, makeKey (42, 44100, 24, kBank44100_16)),
               "RB-33 #17 a bank change is visible");
        check (convo::sameSessionForCompare (makeKey (42, 44100, 24, kBank44100_24_mode0),
                                             makeKey (0, 44100, 24, kBank44100_24_mode0)),
               "RB-33 #18 the session id is not compared");
    }
    // #19 正規化の冪等性
    {
        const auto once = convo::normalizeForComparison (
            makeKey (42, 44100, 24, kBank44100_24_mode0), 44100);
        const auto twice = convo::normalizeForComparison (once, 44100);
        check (twice.sampleRateHz == 44100
                   && twice.bitDepth == 24
                   && twice.adaptiveCoeffBankIndex == kBank44100_24_mode0,
               "RB-33 #19 normalization is idempotent");
    }
    // #20 stability だけでは条件 2 にならない
    {
        const auto unstable = armedState (SessionInitFailureReason::UnstableCapture,
                                          makeKey (42, 0, 24, 180), 0, 250);
        const auto r = convo::evaluateSessionInitRetry (
            unstable, makeInput (makeKey (42, 0, 24, 180),
                                 convo::kRateCaptureFailed, true, 100));
        check (r.decision == SessionInitRetryDecision::Wait,
               "RB-33 #20 stability alone does not satisfy condition 2");
        check (r.normalizedCandidate.sampleRateHz == 0,
               "RB-33 #20 the rate stays undetermined");
    }
}

//==============================================================================
// RB-34: バックオフの間隔とリセット（仕様 §12.3 / §12.4）
//==============================================================================
void runRb34()
{
    beginCase ("RB-34 backoff schedule and responsibilities");

    const auto key = makeKey (42, 44100, 24, kBank44100_24_mode0);

    struct Step
    {
        std::uint64_t nowMs;
        std::uint64_t expectedBackoffMs;
        std::uint64_t expectedNextMs;
    };
    const Step steps[] = {
        { 0, 250, 250 },
        { 250, 500, 750 },
        { 750, 1000, 1750 },
        { 1750, 2000, 3750 },
        { 3750, 4000, 7750 },
        { 7750, 5000, 12750 },
        { 12750, 5000, 17750 },
    };

    SessionInitRetryState state;
    state.reason = SessionInitFailureReason::InconsistentSignature;
    for (int i = 0; i < static_cast<int> (std::size (steps)); ++i)
    {
        if (i > 0)
            check (steps[i].nowMs == state.nextAttemptMs,
                   "RB-34 the schedule feeds the next attempt time");

        const auto evaluation = convo::evaluateSessionInitRetry (
            state, makeInput (key, 44100, true, steps[i].nowMs));
        if (i > 0)
            check (evaluation.decision == SessionInitRetryDecision::Attempt,
                   "RB-34 the evaluation is due at each step");

        convo::recordSessionInitFailure (state, makeInput (key, 44100, true, steps[i].nowMs),
                                         evaluation.normalizedCandidate);
        check (state.backoffMs == steps[i].expectedBackoffMs,
               "RB-34 the backoff matches the schedule");
        check (state.nextAttemptMs == steps[i].expectedNextMs,
               "RB-34 the next attempt time matches the schedule");
    }

    // #8 条件変化（key 変更）後の失敗は 250 に戻る。
    {
        SessionInitRetryState changed = state;
        const auto next = makeKey (42, 44100, 24, kBank44100_16);
        convo::recordSessionInitFailure (changed, makeInput (next, 44100, true, 20000), next);
        check (changed.backoffMs == 250, "RB-34 #8 a candidate change resets the backoff");
        check (changed.nextAttemptMs == 20250, "RB-34 #8 the next attempt is 250 ms later");
    }

    // #9 成功でクリアする。
    {
        SessionInitRetryState cleared = state;
        convo::clearSessionInitRetry (cleared);
        check (! cleared.armed, "RB-34 #9 a success disarms the gate");
        check (cleared.backoffMs == 0, "RB-34 #9 a success clears the backoff");
        check (cleared.nextAttemptMs == 0, "RB-34 #9 a success clears the next attempt time");
    }

    // #10 / #11 純粋関数は reason も resume も変更しない。
    {
        SessionInitRetryState kept;
        kept.reason = SessionInitFailureReason::InconsistentSignature;
        kept.resume = false;
        convo::recordSessionInitFailure (kept, makeInput (key, 44100, true, 0), key);
        check (kept.reason == SessionInitFailureReason::InconsistentSignature,
               "RB-34 #10 the pure function does not rewrite the reason");
        check (! kept.resume, "RB-34 #11 the pure function does not rewrite resume");
    }

    // #12 クリアは resume を保持する。
    {
        SessionInitRetryState kept = state;
        kept.resume = true;
        convo::clearSessionInitRetry (kept);
        check (kept.resume, "RB-34 #12 clearing keeps the last resume");
    }

    // #13〜#16 nextAttemptResume
    {
        SessionInitRetryState s;
        check (! convo::nextAttemptResume (false, s, false), "RB-34 #13 a first attempt is not a resume");

        s.armed = false;
        check (convo::nextAttemptResume (true, s, false),
               "RB-34 #14 a session change always resumes");

        s.armed = true;
        s.resume = true;
        check (convo::nextAttemptResume (false, s, false),
               "RB-34 #15 a failed series keeps its resume");

        s.resume = false;
        check (! convo::nextAttemptResume (false, s, true),
               "RB-34 #16 the first value does not overwrite a failed series");
    }

    // #17 failedKey には評価結果をそのまま記録する（再正規化しない）。
    {
        SessionInitRetryState fresh;
        const auto raw = makeKey (42, 0, 24, kBank44100_16);
        const auto evaluation = convo::evaluateSessionInitRetry (
            fresh, makeInput (raw, 44100, true, 0));
        convo::recordSessionInitFailure (fresh, makeInput (raw, 44100, true, 0),
                                         evaluation.normalizedCandidate);
        check (fresh.failedKey.sampleRateHz == evaluation.normalizedCandidate.sampleRateHz,
               "RB-34 #17 the failed key is the evaluated candidate");
        check (fresh.failedKey.adaptiveCoeffBankIndex
                   == evaluation.normalizedCandidate.adaptiveCoeffBankIndex,
               "RB-34 #17 the bank is recorded as evaluated");
    }
}

//==============================================================================
// RB-36: Multi-start の実行可否と pending 遷移（仕様 §14.3 / §14.4）
//==============================================================================
void runRb36()
{
    beginCase ("RB-36 multi-start gate");

    struct Row
    {
        bool pending;
        bool hasActive;
        bool expectedRun;
        bool expectedNext;
    };
    const Row rows[] = {
        { true, false, false, true },
        { true, true, true, false },
        { false, true, false, false },
        { false, false, false, false },
    };

    for (const auto& row : rows)
    {
        const auto d = convo::decideMultiStartRun (row.pending, row.hasActive);
        check (d.shouldRun == row.expectedRun, "RB-36 the run decision matches the table");
        check (d.nextPending == row.expectedNext, "RB-36 the pending decision matches the table");

        // 副作用が無い（同じ入力で同じ結果）。
        const auto again = convo::decideMultiStartRun (row.pending, row.hasActive);
        check (again.shouldRun == d.shouldRun && again.nextPending == d.nextPending,
               "RB-36 the decision is pure");
    }

    // シーケンス: 戻り値を次の入力へ引き継ぐ。
    {
        bool pending = true;
        const bool hasActiveAfterInitialFailure = false;
        auto d = convo::decideMultiStartRun (pending, hasActiveAfterInitialFailure);
        check (! d.shouldRun && d.nextPending, "RB-36 stage 2 keeps pending after a failure");
        pending = d.nextPending;

        d = convo::decideMultiStartRun (pending, true);
        check (d.shouldRun, "RB-36 stage 3 runs once after the first success");
        pending = d.nextPending;
        check (! pending, "RB-36 stage 3 consumes the pending flag");

        d = convo::decideMultiStartRun (pending, true);
        check (! d.shouldRun, "RB-36 stage 4 does not run again");
        d = convo::decideMultiStartRun (d.nextPending, true);
        check (! d.shouldRun, "RB-36 stage 5 does not run again");
    }
}

//==============================================================================
// RB-37: Unstable / Captured の連続シーケンス（仕様 §15）
//   テストモデルである。実ワーカーの分岐は RB-32 D が構造で検査する。
//==============================================================================
enum class WorkerPath
{
    Learn,
    WaitRetry,
    DirectInit,
    PollCapture
};

// 設計書 §4.7.3 の分岐をテスト側で写したもの（判定の値ではなく分岐の選択）。
WorkerPath modelPath (bool captured, bool hasActive, bool sameAsActive)
{
    if (! captured)
        return hasActive ? WorkerPath::Learn : WorkerPath::PollCapture;
    return sameAsActive ? WorkerPath::Learn : WorkerPath::DirectInit;
}

void runRb37()
{
    beginCase ("RB-37 unstable/captured sequences");

    // A: activeSession あり。Unstable が挟まっても学習を続け、ゲートを評価しない。
    {
        SessionInitRetryState state;
        bool hasActive = true;
        const bool captured[] = { true, false, true, false, true };
        int waits = 0;
        int evaluations = 0;

        for (bool isCaptured : captured)
        {
            // 取得が Unstable の周は比較しない。Captured の周は同一セッション。
            const auto path = modelPath (isCaptured, hasActive, true);
            check (path == WorkerPath::Learn,
                   "RB-37 A an active session always reaches the learn path");
            if (! isCaptured)
            {
                // Unstable + activeSession あり: ゲート評価も待機もしない。
                check (! state.armed, "RB-37 A the retry state is untouched by the oscillation");
            }
            else
            {
                ++evaluations;
            }
        }

        (void) evaluations;
        check (waits == 0, "RB-37 A no retry wait happens while a session is active");
        check (! state.armed, "RB-37 A the oscillation never arms the gate");
    }

    // B: 初期化失敗後で activeSession が無い（InconsistentSignature）。
    {
        const auto keyA = makeKey (42, 44100, 24, kBank44100_24_mode0);
        SessionInitRetryState state;
        state.reason = SessionInitFailureReason::InconsistentSignature;
        convo::recordSessionInitFailure (state,
                                         makeInput (keyA, 44100, true, 0),
                                         keyA);
        check (state.armed && state.backoffMs == 250 && state.nextAttemptMs == 250,
               "RB-37 B stage 1 arms the gate at 250 ms");

        // 段 2: t=100 Unstable -> ゲートを評価せず取得の回復を待つ。
        check (modelPath (false, false, false) == WorkerPath::PollCapture,
               "RB-37 B stage 2 polls for a stable capture");
        check (state.backoffMs == 250, "RB-37 B stage 2 does not change the backoff");

        // 段 3: t=110 Captured（同一署名）-> Wait（UnstableCapture ではない）。
        auto evaluation = convo::evaluateSessionInitRetry (
            state, makeInput (keyA, 44100, true, 110));
        check (evaluation.decision == SessionInitRetryDecision::Wait,
               "RB-37 B stage 3 is Wait right after the capture recovers");
        check (evaluation.matchedCondition == SessionInitRetryCondition::None,
               "RB-37 B stage 3 matches no recovery condition");

        // 段 4: t=300 満了 -> Attempt。
        evaluation = convo::evaluateSessionInitRetry (
            state, makeInput (keyA, 44100, true, 300));
        check (evaluation.decision == SessionInitRetryDecision::Attempt,
               "RB-37 B stage 4 is Attempt when the backoff elapses");

        // 段 5: 同じ条件で再び失敗 -> 500 / 800。
        convo::recordSessionInitFailure (state, makeInput (keyA, 44100, true, 300),
                                         evaluation.normalizedCandidate);
        check (state.backoffMs == 500 && state.nextAttemptMs == 800,
               "RB-37 B stage 5 doubles the backoff");

        // 段 6: t=400 Unstable -> 待機、状態は不変。
        check (modelPath (false, false, false) == WorkerPath::PollCapture,
               "RB-37 B stage 6 polls again");
        check (state.backoffMs == 500, "RB-37 B stage 6 keeps the backoff");

        // 段 7: t=410 Captured -> Wait（取得の回復だけでは戻らない）。
        evaluation = convo::evaluateSessionInitRetry (
            state, makeInput (keyA, 44100, true, 410));
        check (evaluation.decision == SessionInitRetryDecision::Wait,
               "RB-37 B stage 7 is Wait");

        // 段 8: t=810 満了 -> Attempt。
        evaluation = convo::evaluateSessionInitRetry (
            state, makeInput (keyA, 44100, true, 810));
        check (evaluation.decision == SessionInitRetryDecision::Attempt,
               "RB-37 B stage 8 is Attempt");
    }

    // B-2: 段 3 が満了後なら Attempt（条件 5）。
    {
        const auto keyA = makeKey (42, 44100, 24, kBank44100_24_mode0);
        SessionInitRetryState state;
        state.reason = SessionInitFailureReason::InconsistentSignature;
        convo::recordSessionInitFailure (state, makeInput (keyA, 44100, true, 0), keyA);
        const auto evaluation = convo::evaluateSessionInitRetry (
            state, makeInput (keyA, 44100, true, 300));
        check (evaluation.decision == SessionInitRetryDecision::Attempt,
               "RB-37 B-2 the elapsed backoff allows the attempt");
    }

    // 失敗理由ごとの条件 2 の成立差（仕様 §15.5）。
    {
        const auto keyA = makeKey (42, 44100, 24, kBank44100_24_mode0);
        auto makeArmed = [&] (SessionInitFailureReason reason)
        {
            SessionInitRetryState s;
            s.armed = true;
            s.reason = reason;
            s.failedKey = keyA;
            s.failedEngineRateHz = 44100;   // 変化なしと比較する基準
            s.backoffMs = 500;
            s.nextAttemptMs = 1000;
            return s;
        };

        check (convo::evaluateSessionInitRetry (
                   makeArmed (SessionInitFailureReason::UnstableCapture),
                   makeInput (keyA, 44100, true, 100)).decision
                   == SessionInitRetryDecision::Attempt,
               "RB-37 an unstable failure recovers as soon as the capture is stable");
        check (convo::evaluateSessionInitRetry (
                   makeArmed (SessionInitFailureReason::InconsistentSignature),
                   makeInput (keyA, 44100, true, 100)).decision
                   == SessionInitRetryDecision::Wait,
               "RB-37 an inconsistent failure does not recover with the capture alone");
        check (convo::evaluateSessionInitRetry (
                   makeArmed (SessionInitFailureReason::NoValidSampleRate),
                   makeInput (keyA, 44100, true, 100)).decision
                   == SessionInitRetryDecision::Wait,
               "RB-37 a rate failure does not recover when the engine rate is unchanged");
    }
}

//==============================================================================
// RB-38: 待機中に条件変化を監視しないこと（pure 部・仕様 §16.3 #1/#2/#5）
//==============================================================================
void runRb38Pure()
{
    beginCase ("RB-38 pure: the gate reads only the given input");

    const auto keyA = makeKey (42, 44100, 24, kBank44100_24_mode0);
    const auto keyB = makeKey (42, 44100, 24, kBank44100_16);

    SessionInitRetryState state;
    state.armed = true;
    state.reason = SessionInitFailureReason::InconsistentSignature;
    state.failedKey = keyA;
    state.backoffMs = 5000;
    state.nextAttemptMs = 5000;

    // #2 時刻は引数で受け取る（同じ状態でも nowMs で結果が決まる）。
    check (convo::evaluateSessionInitRetry (state, makeInput (keyA, 44100, true, 100)).decision
               == SessionInitRetryDecision::Wait,
           "RB-38 #2 the evaluation takes the time from the input");
    check (convo::evaluateSessionInitRetry (state, makeInput (keyA, 44100, true, 5000)).decision
               == SessionInitRetryDecision::Attempt,
           "RB-38 #2 the same state attempts at the deadline");

    // #5 条件が変わっても、次の評価まで Wait のまま（状態は内部で更新されない）。
    check (convo::evaluateSessionInitRetry (state, makeInput (keyB, 44100, true, 100)).decision
               == SessionInitRetryDecision::Attempt,
           "RB-38 #5 a changed condition is only visible at the next evaluation");
    check (convo::evaluateSessionInitRetry (state, makeInput (keyA, 44100, true, 100)).decision
               == SessionInitRetryDecision::Wait,
           "RB-38 #5 the previous evaluation did not mutate the state");
    check (state.failedKey.adaptiveCoeffBankIndex == kBank44100_24_mode0
               && state.nextAttemptMs == 5000,
           "RB-38 #5 the gate state is unchanged after evaluating");
}

//==============================================================================
// RB-39: 失敗系列で resume が維持されること（仕様 §17.3 / §17.4）
//==============================================================================
void runRb39()
{
    beginCase ("RB-39 resume across a failed series");

    const bool initialResume = false;
    const auto keyA = makeKey (42, 44100, 24, kBank44100_24_mode0);
    const auto keyB = makeKey (42, 48000, 24, kBank48000_24);

    SessionInitRetryState state;

    // 段 1: 初回試行（新規）。activeSession なし・未武装。
    check (! convo::nextAttemptResume (false, state, initialResume),
           "RB-39 stage 1 a new start is not a resume");

    // 段 2: A の初期化成功（activeSession あり）。
    check (convo::nextAttemptResume (true, state, initialResume),
           "RB-39 stage 2 a session change resumes");

    // 段 3: 設定変更で B を検出。A が Active なので resume = true。
    const bool stage3Resume = convo::nextAttemptResume (true, state, initialResume);
    check (stage3Resume, "RB-39 stage 3 the B attempt resumes");

    // 段 4: B の再初期化失敗。失敗系列の resume が true になる。
    state = convo::SessionInitRetryState {};
    state.reason = SessionInitFailureReason::InconsistentSignature;
    state.resume = stage3Resume;
    convo::recordSessionInitFailure (state, makeInput (keyB, 48000, true, 0), keyB);
    check (state.armed && state.resume, "RB-39 stage 4 the failed series keeps resume");

    // 段 5: 次の周の再試行（activeSession なし）。初回値へ戻らない。
    const bool stage5Resume = convo::nextAttemptResume (false, state, initialResume);
    check (stage5Resume, "RB-39 stage 5 the retry keeps resume after the session is gone");

    // 段 6: 再試行に失敗しても resume は true のまま。
    convo::recordSessionInitFailure (state, makeInput (keyB, 48000, true, 5000), keyB);
    check (state.resume, "RB-39 stage 6 a repeated failure keeps resume");

    // 段 7: 条件が回復して成功。ゲートはクリアされるが resume は保持。
    convo::clearSessionInitRetry (state);
    check (! state.armed && state.resume,
           "RB-39 stage 7 a success clears the gate but keeps resume");

    // 段 8: 以後のセッション変更は再開として扱う。
    check (convo::nextAttemptResume (true, state, initialResume),
           "RB-39 stage 8 the next session change resumes");

    // 経路別の値（仕様 §17.4 #1〜#7）。
    {
        SessionInitRetryState s;
        check (! convo::nextAttemptResume (false, s, false), "RB-39 path 1 is false");
        check (convo::nextAttemptResume (false, s, true), "RB-39 path 2 is true");

        s.armed = true;
        s.resume = false;
        check (! convo::nextAttemptResume (false, s, false), "RB-39 path 3 is false");

        s.resume = true;
        check (convo::nextAttemptResume (false, s, true), "RB-39 path 4 is true");

        SessionInitRetryState unarmed;
        check (convo::nextAttemptResume (true, unarmed, false), "RB-39 path 5 is true");

        unarmed.armed = true;
        unarmed.resume = true;
        check (convo::nextAttemptResume (false, unarmed, false), "RB-39 path 6 is true");

        unarmed.armed = false;
        check (convo::nextAttemptResume (true, unarmed, false), "RB-39 path 7 is true");
    }
}

//==============================================================================
// RB-40: HardReset の sessionId = 0 互換（仕様 §18.4）
//==============================================================================
void runRb40()
{
    beginCase ("RB-40 drain session start rule");

    const auto active = makeKey (42, 44100, 24, kBank44100_24_mode0);

    // #1 同一セッション。
    check (convo::makeDrainSession (active, true, active).sessionId == 42,
           "RB-40 #1 an unchanged session drains its own id");

    // #2 sessionId だけ違う -> ワイルドカード。
    check (convo::makeDrainSession (active, true,
                                    makeKey (99, 44100, 24, kBank44100_24_mode0)).sessionId == 0,
           "RB-40 #2 a HardReset drains any session id");

    // #4 rate も違う -> activeKey のまま。
    check (convo::makeDrainSession (active, true,
                                    makeKey (99, 48000, 24, kBank48000_24)).sessionId == 42,
           "RB-40 #4 a rate change does not start a wildcard");

    // #5 active 側が 0 -> 0 のまま。
    check (convo::makeDrainSession (makeKey (0, 44100, 24, kBank44100_24_mode0), true,
                                    makeKey (99, 44100, 24, kBank44100_24_mode0)).sessionId == 0,
           "RB-40 #5 an already wildcarded session stays at 0");

    // #6 Unstable -> activeKey のまま。
    check (convo::makeDrainSession (active, false,
                                    makeKey (99, 44100, 24, kBank44100_24_mode0)).sessionId == 42,
           "RB-40 #6 an unstable capture does not start a wildcard");

    // #7 候補の ID が 0 -> activeKey のまま。
    check (convo::makeDrainSession (active, true,
                                    makeKey (0, 44100, 24, kBank44100_24_mode0)).sessionId == 42,
           "RB-40 #7 a zero candidate id is not a new session");

    // 入力は変更しない。
    const auto before = active;
    (void) convo::makeDrainSession (active, true, makeKey (99, 44100, 24, kBank44100_24_mode0));
    check (active.sessionId == before.sessionId
               && active.sampleRateHz == before.sampleRateHz
               && active.bitDepth == before.bitDepth
               && active.adaptiveCoeffBankIndex == before.adaptiveCoeffBankIndex,
           "RB-40 the active key is never rewritten");
}

//==============================================================================
// RB-42: HardReset 後の drain wildcard 維持（仕様 §20.4）
//==============================================================================
void runRb42()
{
    beginCase ("RB-42 drain wildcard across cycles");

    const auto active = makeKey (42, 44100, 24, kBank44100_24_mode0);
    const auto newDsp = makeKey (99, 44100, 24, kBank44100_24_mode0);
    const auto newerDsp = makeKey (123, 44100, 24, kBank44100_24_mode0);

    // #1 未検出 -> 開始。
    const auto d1 = convo::advanceDrainSession ({}, active, true, newDsp);
    check (d1.drainSessionId == 0, "RB-42 #1 the first HardReset drains any id");
    check (d1.nextState.wildcard, "RB-42 #1 the wildcard is recorded");
    check (d1.nextState.lastObservedSessionId == 99, "RB-42 #1 the new id is observed");
    check (d1.nextState.hardResetGeneration == 1, "RB-42 #1 the generation becomes 1");

    // #2 Unstable は候補を参照しない。
    const auto d2 = convo::advanceDrainSession (d1.nextState, active, false, newerDsp);
    check (d2.drainSessionId == 0, "RB-42 #2 an unstable cycle keeps the wildcard");
    check (d2.nextState.wildcard
               && d2.nextState.lastObservedSessionId == d1.nextState.lastObservedSessionId
               && d2.nextState.hardResetGeneration == d1.nextState.hardResetGeneration,
           "RB-42 #2 the state is untouched");

    // #3 Unstable が 3 周続いても失わない。
    {
        convo::DrainSessionState s = d1.nextState;
        for (int i = 0; i < 3; ++i)
        {
            const auto d = convo::advanceDrainSession (s, active, false, newerDsp);
            check (d.drainSessionId == 0, "RB-42 #3 the wildcard survives repeated instability");
            s = d.nextState;
            check (s.wildcard && s.lastObservedSessionId == 99 && s.hardResetGeneration == 1,
                   "RB-42 #3 the state stays at the first detection");
        }
    }

    // #4 同じ新 DSP -> 維持。
    const auto d4 = convo::advanceDrainSession (d1.nextState, active, true, newDsp);
    check (d4.drainSessionId == 0, "RB-42 #4 the same new dsp keeps draining");
    check (d4.nextState.wildcard
               && d4.nextState.lastObservedSessionId == 99
               && d4.nextState.hardResetGeneration == 1,
           "RB-42 #4 the generation does not advance");

    // #5 別の ID -> 次の HardReset。
    const auto d5 = convo::advanceDrainSession (d4.nextState, active, true, newerDsp);
    check (d5.drainSessionId == 0, "RB-42 #5 a second HardReset also drains any id");
    check (d5.nextState.wildcard
               && d5.nextState.lastObservedSessionId == 123
               && d5.nextState.hardResetGeneration == 2,
           "RB-42 #5 the generation advances");

    // #6a〜#6c 3 要素の変更で解除する。
    {
        const auto d = convo::advanceDrainSession (d1.nextState, active, true,
                                                   makeKey (99, 48000, 24, kBank48000_24));
        check (d.drainSessionId == 42, "RB-42 #6a a rate change restores the active id");
        check (! d.nextState.wildcard && d.nextState.lastObservedSessionId == 0
                   && d.nextState.hardResetGeneration == 0,
               "RB-42 #6a the wildcard is cleared");

        const auto e = convo::advanceDrainSession (d1.nextState, active, true,
                                                   makeKey (99, 44100, 32, kBank44100_24_mode0));
        check (e.drainSessionId == 42 && ! e.nextState.wildcard,
               "RB-42 #6b a bit depth change clears the wildcard");

        const auto f = convo::advanceDrainSession (d1.nextState, active, true,
                                                   makeKey (99, 44100, 24, kBank44100_16));
        check (f.drainSessionId == 42 && ! f.nextState.wildcard,
               "RB-42 #6c a bank change clears the wildcard");
    }

    // #6d wildcard 中に active の ID へ戻る -> 解除して active の ID で drain。
    //   ★ PR #310 Task 1B: 同一 active session への復帰。ID が一致しているため、
    //   active の ID で drain しても同じ DSP のブロックを取りこぼさない。
    {
        const auto d = convo::advanceDrainSession (d1.nextState, active, true,
                                                   makeKey (42, 44100, 24, kBank44100_24_mode0));
        check (d.drainSessionId == 42,
               "RB-42 #6d returning to the active id drains the active id");
        check (! d.nextState.wildcard && d.nextState.lastObservedSessionId == 0,
               "RB-42 #6d the wildcard is cleared");
        check (d.nextState.hardResetGeneration == d1.nextState.hardResetGeneration,
               "RB-42 #6d the generation is kept as history (not zeroed for the clear)");

        // 解除後に別の新 DSP を観測すると、新しい HardReset として数える。
        const auto e = convo::advanceDrainSession (d.nextState, active, true,
                                                   makeKey (77, 44100, 24, kBank44100_24_mode0));
        check (e.drainSessionId == 0 && e.nextState.wildcard,
               "RB-42 #6e a new dsp after the clear starts a new wildcard");
        check (e.nextState.hardResetGeneration == d1.nextState.hardResetGeneration + 1,
               "RB-42 #6e the generation advances from the preserved history");
    }

    // #8 候補の ID が 0 -> 解除しない。
    {
        const auto d = convo::advanceDrainSession (d1.nextState, active, true,
                                                   makeKey (0, 44100, 24, kBank44100_24_mode0));
        check (d.drainSessionId == 0, "RB-42 #8 an unobserved id keeps the wildcard");
        check (d.nextState.wildcard
                   && d.nextState.lastObservedSessionId == 99
                   && d.nextState.hardResetGeneration == 1,
               "RB-42 #8 the state is unchanged");
    }

    // #9 active の ID が 0 -> 状態を持たない。
    {
        const auto d = convo::advanceDrainSession ({}, makeKey (0, 44100, 24, kBank44100_24_mode0),
                                                   true, newerDsp);
        check (d.drainSessionId == 0, "RB-42 #9 an already wildcarded active id drains everything");
        check (! d.nextState.wildcard && d.nextState.lastObservedSessionId == 0
                   && d.nextState.hardResetGeneration == 0,
               "RB-42 #9 no state is kept");
    }

    // #10 Unstable では 3 要素を判定しない。
    {
        const auto d = convo::advanceDrainSession (d1.nextState, active, false,
                                                   makeKey (123, 48000, 24, kBank48000_24));
        check (d.drainSessionId == 0, "RB-42 #10 an unstable cycle keeps the wildcard");
        check (d.nextState.wildcard
                   && d.nextState.lastObservedSessionId == 99
                   && d.nextState.hardResetGeneration == 1,
               "RB-42 #10 a mismatching candidate is not read while unstable");
    }
}

//==============================================================================
// RB-43: 正規化済み candidate の共有（仕様 §21.4）
//==============================================================================
void runRb43()
{
    beginCase ("RB-43 shared normalized candidate");

    const auto active = makeKey (42, 44100, 24, kBank44100_24_mode0);
    const int engineRate = 44100;

    // #1 実測値がそのまま正規化を通る。
    {
        const auto normalized = convo::normalizeForComparison (active, engineRate);
        check (convo::sameSessionForCompare (active, normalized),
               "RB-43 #1 the measured key compares equal");
        check (convo::makeDrainSession (active, true, normalized).sessionId == 42,
               "RB-43 #1 the same id does not start a wildcard");
    }
    // #2 0 Hz + 有効 bank -> 代表値で比較も drain も一致する。
    {
        const auto raw = makeKey (99, 0, 24, kBank44100_24_mode0);
        const auto normalized = convo::normalizeForComparison (raw, engineRate);
        check (normalized.sampleRateHz == 44100, "RB-43 #2 the bank supplies the rate");
        check (convo::sameSessionForCompare (active, normalized),
               "RB-43 #2 the comparison sees the same session");
        check (convo::makeDrainSession (active, true, normalized).sessionId == 0,
               "RB-43 #2 the drain sees a HardReset");
    }
    // #3 bitDepth の fallback は同一視しない。
    {
        const auto raw = makeKey (99, 0, 0, kBank44100_24_mode0);
        const auto normalized = convo::normalizeForComparison (raw, engineRate);
        check (normalized.bitDepth == convo::kSessionInitFallbackBitDepth,
               "RB-43 #3 the bit depth falls back to 16");
        check (! convo::sameSessionForCompare (active, normalized),
               "RB-43 #3 a different bit depth is not the same session");
    }
    // #4 正規化せずに渡すと開始しない（正規化の共有が必要であること）。
    {
        const auto raw = makeKey (99, 0, 24, kBank44100_24_mode0);
        check (convo::makeDrainSession (active, true, raw).sessionId == 42,
               "RB-43 #4 an unnormalized key does not start a wildcard");
    }
    // #5 評価の戻り値を比較と drain で共有する。
    {
        const SessionInitRetryState unarmed;
        const auto evaluation = convo::evaluateSessionInitRetry (
            unarmed, makeInput (makeKey (99, 0, 24, kBank44100_24_mode0), engineRate, true, 0));
        check (convo::sameSessionForCompare (active, evaluation.normalizedCandidate),
               "RB-43 #5 the shared candidate compares equal");
        check (convo::makeDrainSession (active, true, evaluation.normalizedCandidate).sessionId == 0,
               "RB-43 #5 the shared candidate starts the wildcard");
    }
    // #6 レートを確定できない candidate は active と同一視しない。
    {
        const auto raw = makeKey (99, 0, 24, 180);
        const auto normalized = convo::normalizeForComparison (raw, convo::kRateCaptureFailed);
        check (normalized.sampleRateHz == 0, "RB-43 #6 the rate stays undetermined");
        check (! convo::sameSessionForCompare (active, normalized),
               "RB-43 #6 an undetermined rate is not the active session");
        check (convo::makeDrainSession (active, true, normalized).sessionId == 42,
               "RB-43 #6 the drain keeps the active id");
    }
}

bool isZeroFailedKey (const RollbackSessionKey& key) noexcept
{
    return key.sessionId == 0 && key.sampleRateHz == 0
        && key.bitDepth == 0 && key.adaptiveCoeffBankIndex == 0;
}

//==============================================================================
// RB-44: reason 遷移と failedKey の不変条件（★ PR #310 Task 1A）
//   state.reason == UnstableCapture なら failedKey は全 0。
//   初期化・失敗記録・reason 遷移のすべてで維持する。
//==============================================================================
void runRb44FailedKeyInvariant()
{
    beginCase ("RB-44 failedKey invariant across reason transitions");

    const auto valid = makeKey (42, 44100, 24, kBank44100_24_mode0);
    const auto changed = makeKey (43, 48000, 24, kBank48000_24);

    // #1 初期化: 最終 reason が Unstable なら capturedIsStable が true でも全 0。
    {
        const auto input = makeInput (valid, 44100, true, 1000);
        const auto state = convo::makeInitialRetryState (
            input, true, SessionInitFailureReason::UnstableCapture);
        check (isZeroFailedKey (state.failedKey),
               "RB-44 #1 initialization clears failedKey when the final reason is Unstable");
        check (state.reason == SessionInitFailureReason::UnstableCapture,
               "RB-44 #1 the final reason is UnstableCapture");
        check (state.failedEngineRateHz == 44100,
               "RB-44 #1 the engine rate is still recorded");
    }

    // #1b 初期化: Unstable 以外で安定していれば failedKey は有効。
    {
        const auto input = makeInput (valid, 44100, true, 1000);
        const auto state = convo::makeInitialRetryState (
            input, true, SessionInitFailureReason::InconsistentSignature);
        check (! isZeroFailedKey (state.failedKey),
               "RB-44 #1b a non-Unstable initial failure keeps a valid failedKey");
        check (state.failedKey.sampleRateHz == 44100
                   && state.failedKey.bitDepth == 24
                   && state.failedKey.adaptiveCoeffBankIndex == kBank44100_24_mode0,
               "RB-44 #1b the normalized candidate is recorded");
    }

    // #2 旧 Inconsistent（有効 failedKey） -> 新 Unstable。
    {
        SessionInitRetryState state = armedState (
            SessionInitFailureReason::InconsistentSignature, valid, 44100, 1000);
        state.backoffMs = 2000;
        state.nextAttemptMs = 2000;
        const auto input = makeInput (changed, 48000, false, 3000);
        const auto evaluation = convo::evaluateSessionInitRetry (state, input);
        const auto next = convo::advanceRetryAfterFailure (
            state, input, evaluation.normalizedCandidate,
            SessionInitFailureReason::UnstableCapture);
        check (isZeroFailedKey (next.failedKey),
               "RB-44 #2 a transition into UnstableCapture clears failedKey");
        check (next.reason == SessionInitFailureReason::UnstableCapture,
               "RB-44 #2 the new reason is UnstableCapture");
        check (next.failedEngineRateHz == 48000,
               "RB-44 #2 the new engine rate is recorded");
        check (next.backoffMs == convo::kSessionInitRetryInitialDelayMs,
               "RB-44 #2 the candidate-change reset is preserved for this transition");
    }

    // #3 旧 Unstable -> 新 Unstable。
    {
        SessionInitRetryState state = armedState (
            SessionInitFailureReason::UnstableCapture, {}, 44100, 1250);
        state.backoffMs = 250;
        state.nextAttemptMs = 1250;
        const auto input = makeInput (changed, 48000, false, 1250);
        const auto evaluation = convo::evaluateSessionInitRetry (state, input);
        check (evaluation.decision == SessionInitRetryDecision::Attempt,
               "RB-44 #3 the deadline permits the retry");
        const auto next = convo::advanceRetryAfterFailure (
            state, input, evaluation.normalizedCandidate,
            SessionInitFailureReason::UnstableCapture);
        check (isZeroFailedKey (next.failedKey),
               "RB-44 #3 consecutive Unstable failures keep failedKey zero");
        check (next.backoffMs == 500,
               "RB-44 #3 consecutive Unstable failures double the backoff");
        check (next.nextAttemptMs == 1750,
               "RB-44 #3 the next deadline uses the doubled backoff");
    }

    // #4 旧 Unstable -> 新 Inconsistent（条件 2 の安定回復）。
    {
        SessionInitRetryState state = armedState (
            SessionInitFailureReason::UnstableCapture, {}, 44100, 1250);
        state.backoffMs = 250;
        state.nextAttemptMs = 1250;
        const auto input = makeInput (valid, 44100, true, 1250);
        const auto evaluation = convo::evaluateSessionInitRetry (state, input);
        check (evaluation.decision == SessionInitRetryDecision::Attempt
                   && evaluation.matchedCondition == SessionInitRetryCondition::UnstableRecovered,
               "RB-44 #4 condition 2 still permits the retry");
        const auto next = convo::advanceRetryAfterFailure (
            state, input, evaluation.normalizedCandidate,
            SessionInitFailureReason::InconsistentSignature);
        check (! isZeroFailedKey (next.failedKey),
               "RB-44 #4 a transition out of Unstable records a valid failedKey");
        check (next.failedKey.sampleRateHz == evaluation.normalizedCandidate.sampleRateHz
                   && next.failedKey.bitDepth == evaluation.normalizedCandidate.bitDepth
                   && next.failedKey.adaptiveCoeffBankIndex
                          == evaluation.normalizedCandidate.adaptiveCoeffBankIndex,
               "RB-44 #4 the shared normalized candidate is recorded");
        check (next.backoffMs == convo::kSessionInitRetryInitialDelayMs,
               "RB-44 #4 condition 2 still resets the backoff");
        check (next.reason == SessionInitFailureReason::InconsistentSignature,
               "RB-44 #4 the new reason is applied after the recording");
    }

    // #5 旧 Inconsistent -> 新 Inconsistent（同一候補、条件 5 のみ）。
    {
        SessionInitRetryState state = armedState (
            SessionInitFailureReason::InconsistentSignature, valid, 44100, 1000);
        state.backoffMs = 1000;
        state.nextAttemptMs = 1000;
        const auto input = makeInput (valid, 44100, true, 1000);
        const auto evaluation = convo::evaluateSessionInitRetry (state, input);
        check (evaluation.decision == SessionInitRetryDecision::Attempt,
               "RB-44 #5 the deadline permits the retry");
        const auto next = convo::advanceRetryAfterFailure (
            state, input, evaluation.normalizedCandidate,
            SessionInitFailureReason::InconsistentSignature);
        check (! isZeroFailedKey (next.failedKey)
                   && next.failedKey.sampleRateHz == 44100,
               "RB-44 #5 a non-Unstable failure keeps the comparable failedKey");
        check (next.backoffMs == 2000,
               "RB-44 #5 a condition-5-only retry still doubles the backoff");
    }

    // #6 3 引数の純粋関数でも Unstable の failedKey を残さない。
    {
        SessionInitRetryState state = armedState (
            SessionInitFailureReason::UnstableCapture, {}, 44100, 1250);
        state.backoffMs = 250;
        state.nextAttemptMs = 1250;
        const auto normalized = convo::normalizeForComparison (valid, 44100);
        convo::recordSessionInitFailure (
            state, makeInput (valid, 44100, true, 1250), normalized);
        check (isZeroFailedKey (state.failedKey),
               "RB-44 #6 the 3-argument pure function also enforces the invariant");
        check (state.reason == SessionInitFailureReason::UnstableCapture,
               "RB-44 #6 the pure function still leaves the reason unchanged");
    }

    // #7 成功時のクリアでも不変条件を維持する。
    {
        SessionInitRetryState state;
        state.reason = SessionInitFailureReason::UnstableCapture;
        state.failedKey = valid;   // 防御的に不正な状態を作る
        convo::clearSessionInitRetry (state);
        check (isZeroFailedKey (state.failedKey),
               "RB-44 #7 clearing a state with an Unstable reason also clears failedKey");
    }
}

} // namespace

int main()
{
    std::printf ("=== C09S7PurePolicyTests (C09S-7 pure RB) ===\n");

    runRb10To12();
    runRb15To20();
    runRb21();
    runRb33();
    runRb34();
    runRb36();
    runRb37();
    runRb38Pure();
    runRb39();
    runRb40();
    runRb42();
    runRb43();
    runRb44FailedKeyInvariant();

    if (g_failures != 0)
    {
        std::printf ("C09S7PurePolicyTests: %d/%d failure(s)\n", g_failures, g_checks);
        return 1;
    }

    std::printf ("C09S7PurePolicyTests: PASS (%d checks)\n", g_checks);
    return 0;
}
