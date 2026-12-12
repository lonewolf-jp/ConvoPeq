//==============================================================================
// C09S7DiagnosticLogTests.cpp
//
// C09S-7 段階5（観測ログ）の検証。
//
//   設計: doc/work113/20261206-0036_C09S7是正2点/stage5-log-design-r2.md
//   測定契約: measurement-plan-r4r3.md（R4 R3）
//
//   段階0〜4 の回帰テストは Learner の呼び出し関係をテスト内に写していた。
//   本テストは、製品の学習ワーカーが実際に呼ぶ関数（SessionInitDiagnosticLog.h
//   の純粋ヘッダ）を直接呼ぶ。整形・系列管理・Streak 集約・条件判定の
//   ロジックは製品コードと同じものを通る。
//
//   実行: CMake ターゲット `C09S7DiagnosticLogTests`。
//==============================================================================

#include "audioengine/RollbackSessionMatch.h"
#include "audioengine/SessionInitDiagnosticLog.h"
#include "audioengine/SessionInitRetryPolicy.h"

#include <cstdio>
#include <cstdint>
#include <string>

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
using convo::SessionInitRetryState;
using convo::SessionInitRetryInput;
using convo::SessionInitRetryCondition;

RollbackSessionKey key (std::uint64_t sessionId, int sampleRateHz, int bitDepth, int bankIndex)
{
    return RollbackSessionKey { sessionId, sampleRateHz, bitDepth, bankIndex };
}

// 44100 Hz / 24 bit / mode 0 = bank 6。
constexpr int kBank44100_24 = 6;
// 48000 Hz / 24 bit / mode 0 = bank 24。
constexpr int kBank48000_24 = 24;

SessionInitRetryInput makeInput (const RollbackSessionKey& candidate, int engineRateHz,
                                 std::uint64_t nowMs, bool stable, bool resume)
{
    SessionInitRetryInput input;
    input.candidate = candidate;
    input.engineRateHz = engineRateHz;
    input.captureIsStable = stable;
    input.resume = resume;
    input.nowMs = nowMs;
    return input;
}

//------------------------------------------------------------------------------
// A. 値の表記（kRateCaptureFailed を実値として出さない）
//------------------------------------------------------------------------------
void runValueFormatting()
{
    std::printf ("A. value formatting\n");

    // A-1〜A-3: kRateCaptureFailed は数値にならない。
    check (convo::formatRetryRate (convo::kRateCaptureFailed) == "unavailable",
           "A-1 kRateCaptureFailed is not printed as a number");
    check (convo::formatRetryRate (0) == "unavailable",
           "A-2 zero rate is unavailable");
    check (convo::formatRetryRate (-48000) == "unavailable",
           "A-3 negative rate is unavailable");

    // A-4: 有効なレートは数値。
    check (convo::formatRetryRate (192000) == "192000",
           "A-4 a valid rate is printed");

    // A-5〜A-6: bitDepth 0 以下は unavailable。
    check (convo::formatRetryDepth (0) == "unavailable", "A-5 zero depth is unavailable");
    check (convo::formatRetryDepth (24) == "24", "A-6 a valid depth is printed");

    // A-7〜A-8: bank。0 は有効、範囲外は unavailable。
    check (convo::formatRetryBank (0) == "0", "A-7 bank 0 is a valid bank");
    check (convo::formatRetryBank (-1) == "unavailable", "A-8 negative bank is unavailable");
    check (convo::formatRetryBank (convo::kRollbackCoeffBankCount) == "unavailable",
           "A-9 out of range bank is unavailable");

    // A-10〜A-11: sessionId。0 は DSP 未確定。
    check (convo::formatRetrySessionId (0) == "unavailable",
           "A-10 sessionId 0 is unavailable");
    check (convo::formatRetrySessionId (7) == "7", "A-11 a valid sessionId is printed");

    // A-12: 3 要素の表記に sid を含めない。
    const auto three = convo::formatRetryCandidate (key (7, 192000, 24, 90));
    check (three == "rate=192000 depth=24 bank=90",
           "A-12 the candidate text has exactly the 3 elements");

    // A-13: 4 要素の表記は sid を含む（E5 の観測情報）。
    const auto four = convo::formatRetryCandidateWithSession (key (7, 192000, 24, 90));
    check (four == "rate=192000 depth=24 bank=90 sid=7",
           "A-13 the E5 text adds sessionId at the end");

    // A-14: 全 0 の候補はすべて unavailable（未取得を数値で出さない）。
    const auto empty = convo::formatRetryCandidate (RollbackSessionKey {});
    check (empty == "rate=unavailable depth=unavailable bank=0",
           "A-14 an all zero candidate never shows a real rate");
}

//------------------------------------------------------------------------------
// B. 条件の識別（E5 / E6 の出し分け）
//------------------------------------------------------------------------------
void runMatchedCondition()
{
    std::printf ("B. matched condition\n");

    SessionInitRetryState armed;
    armed.armed = true;
    armed.reason = convo::SessionInitFailureReason::UnstableCapture;
    armed.failedKey = convo::normalizeForComparison (key (0, 44100, 24, kBank44100_24), 44100);
    armed.failedEngineRateHz = 44100;
    armed.backoffMs = convo::kSessionInitRetryInitialDelayMs;
    armed.nextAttemptMs = 1000;

    // B-1: 条件 1（未武装）は NotArmed。再試行判定ではない。
    {
        SessionInitRetryState unarmed;
        const auto eval = convo::evaluateSessionInitRetry (
            unarmed, makeInput (key (0, 44100, 24, kBank44100_24), 44100, 10, true, false));
        check (eval.matchedCondition == SessionInitRetryCondition::NotArmed,
               "B-1 an unarmed evaluation reports NotArmed");
        check (eval.decision == convo::SessionInitRetryDecision::Attempt,
               "B-2 NotArmed still allows the initial attempt");
    }

    // B-3: 条件 2（Unstable からの回復）。
    {
        const auto eval = convo::evaluateSessionInitRetry (
            armed, makeInput (key (0, 44100, 24, kBank44100_24), 44100, 500, true, false));
        check (eval.matchedCondition == SessionInitRetryCondition::UnstableRecovered,
               "B-3 a stable capture after Unstable reports UnstableRecovered");
    }

    // B-4: 条件 3（候補の変化）。
    //   ★ PR #310 Task 1A (2026-12-12): UnstableCapture の継続中は条件 3 を
    //   評価しない（failedKey が無効値のままで、候補との比較が成立しないため）。
    //   条件 3 自体の報告は、署名不一致の失敗状態で確認する。
    {
        SessionInitRetryState changed = armed;
        changed.reason = convo::SessionInitFailureReason::InconsistentSignature;
        const auto eval = convo::evaluateSessionInitRetry (
            changed, makeInput (key (0, 48000, 24, kBank48000_24), 48000, 500, true, false));
        check (eval.matchedCondition == SessionInitRetryCondition::CandidateChanged,
               "B-4 a different candidate reports CandidateChanged");
    }

    // B-4b: Unstable の継続中は、候補が変わっても条件 3 を報告しない。
    {
        const auto eval = convo::evaluateSessionInitRetry (
            armed, makeInput (key (0, 48000, 24, kBank48000_24), 48000, 500, false, false));
        check (eval.decision == convo::SessionInitRetryDecision::Wait
                   && eval.matchedCondition == SessionInitRetryCondition::None,
               "B-4b an unstable candidate change does not report CandidateChanged");
    }

    // B-5: 条件 4（外部レートの回復）。
    {
        SessionInitRetryState noRate;
        noRate.armed = true;
        noRate.reason = convo::SessionInitFailureReason::NoValidSampleRate;
        noRate.failedKey = convo::normalizeForComparison (RollbackSessionKey {}, 44100);
        noRate.failedEngineRateHz = 44100;
        noRate.nextAttemptMs = 1'000'000;

        const auto eval = convo::evaluateSessionInitRetry (
            noRate, makeInput (RollbackSessionKey {}, 48000, 500, true, false));
        check (eval.matchedCondition == SessionInitRetryCondition::EngineRateRecovered,
               "B-5 a recovered engine rate reports EngineRateRecovered");
    }

    // B-6: 条件 5（バックオフ満了）。
    {
        const auto eval = convo::evaluateSessionInitRetry (
            armed, makeInput (key (0, 44100, 24, kBank44100_24), 44100, 2000, false, false));
        check (eval.matchedCondition == SessionInitRetryCondition::BackoffElapsed,
               "B-6 an expired deadline reports BackoffElapsed");
    }

    // B-7: 条件 5 の Wait は None。
    {
        const auto eval = convo::evaluateSessionInitRetry (
            armed, makeInput (key (0, 44100, 24, kBank44100_24), 44100, 10, false, false));
        check (eval.decision == convo::SessionInitRetryDecision::Wait,
               "B-7 a deadline in the future waits");
        check (eval.matchedCondition == SessionInitRetryCondition::None,
               "B-8 a Wait has no matched condition");
    }

    // B-9: matchedCondition の既定値は None（既存の `{}` 初期化を壊さない）。
    {
        const convo::SessionInitRetryEvaluation eval {};
        check (eval.matchedCondition == SessionInitRetryCondition::None,
               "B-9 a value initialized with {} is None");
        check (eval.decision == convo::SessionInitRetryDecision::Wait,
               "B-10 a value initialized with {} waits");
    }
}

//------------------------------------------------------------------------------
// C. changed 要素の判定（3 要素のみ。sessionId は含めない）
//------------------------------------------------------------------------------
void runChangedElements()
{
    std::printf ("C. changed elements\n");

    const RollbackSessionKey base = key (1, 44100, 24, kBank44100_24);

    // C-1: 変化なし。
    check (convo::formatChangedElements (base, base) == "none",
           "C-1 no change reports none");

    // C-2〜C-4: 3 要素のそれぞれ。
    //   bank はレートバンクを含む複合番号なので、bank を変えれば rate も変わる。
    //   ここでは rate だけを変える（bank は据え置き）。
    check (convo::formatChangedElements (base, key (1, 48000, 24, kBank44100_24)) == "rate",
           "C-2 a rate change reports rate");
    check (convo::formatChangedElements (base, key (1, 44100, 16, kBank44100_24)) == "depth",
           "C-3 a depth change reports depth");
    check (convo::formatChangedElements (base, key (1, 44100, 24, kBank44100_24 + 1)) == "bank",
           "C-4 a bank change reports bank");

    // C-5: 複合。
    check (convo::formatChangedElements (base, key (1, 48000, 16, kBank48000_24)) == "rate,depth,bank",
           "C-5 multiple changes are comma separated");

    // C-6: sessionId だけの変化は条件 3 の変化として扱わない（Owner 決定 §2.1）。
    check (convo::formatChangedElements (base, key (99, 44100, 24, kBank44100_24)) == "none",
           "C-6 a sessionId only change is not a candidate change");
}

//------------------------------------------------------------------------------
// D. retrySequenceId の系列管理
//------------------------------------------------------------------------------
void runSequenceLifecycle()
{
    std::printf ("D. retry sequence lifecycle\n");

    convo::C09S7SequenceState seq;
    seq.beginRun ("20261206", "3f2a91c4d7e84b1fa90c23d5e6f70819");

    // D-1: runId の形式。
    check (seq.runId() == "20261206-3f2a91c4d7e84b1fa90c23d5e6f70819",
           "D-1 runId is the local date plus the 32 hex uuid");

    // D-2: 系列開始前は開いていない。
    check (! seq.opened(), "D-2 no sequence is open before the first failure");

    // D-3〜D-5: E1 で系列が開き、counter 1、idx 0。
    const std::string first = seq.openOnFailure (key (0, 44100, 24, kBank44100_24));
    check (seq.opened(), "D-3 E1 opens a sequence");
    check (first == seq.runId() + "-000001", "D-4 the first sequence id ends with 000001");
    check (seq.attemptIndex() == 0, "D-5 the failed initial attempt is index 0");

    // D-6: E7 で +1。
    check (seq.beginAttempt() == 1, "D-6 the first retry is index 1");

    // D-7: Wait の繰り返しでは増えない。
    //   E7(idx=1) を消費した後なので、次の E2 は「これから行う 2 回目」を指す。
    //   同じ再試行を待ち続ける限り、この値は動かない。
    check (seq.pendingAttemptIndex() == 2, "D-7 waiting does not advance the index");
    check (seq.pendingAttemptIndex() == 2, "D-8 repeated waiting still does not advance");

    // D-9: 再失敗しても系列と counter は維持。
    check (seq.currentId() == first, "D-9 a repeated failure keeps the sequence id");
    check (seq.counter() == 1, "D-10 a repeated failure does not advance the counter");

    // D-11: 2 回目の再試行は idx 2。
    check (seq.beginAttempt() == 2, "D-11 the second retry is index 2");

    // D-12〜D-13: 成功で閉じる。counter は戻さない。
    seq.close();
    check (! seq.opened(), "D-12 success closes the sequence");
    check (seq.counter() == 1, "D-13 closing does not rewind the counter");

    // D-14〜D-15: 閉じた後の新しい失敗は新規採番（counter 2）。
    const std::string second = seq.openOnFailure (key (0, 44100, 24, kBank44100_24));
    check (second == seq.runId() + "-000002", "D-14 a new failure gets counter 2");
    check (second != first, "D-15 the new sequence id differs from the old one");
    check (seq.attemptIndex() == 0, "D-16 the new sequence restarts the index at 0");

    // D-17: 3 要素の論理セッション変更で系列を閉じる。
    seq.closeOnSessionChange();
    check (! seq.opened(), "D-17 a 3 element session change closes the sequence");
    check (seq.counter() == 2, "D-18 closing on a session change keeps the counter");

    // D-19: Unstable で開いた系列は、有効な候補を得た時点で束縛する。
    convo::C09S7SequenceState unbound;
    unbound.beginRun ("20261206", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    (void) unbound.openOnFailure (RollbackSessionKey {});   // 全 0（未取得）
    check (! unbound.isDifferentSession (key (0, 48000, 24, kBank48000_24)),
           "D-19 an all zero candidate does not bind the sequence");
    unbound.bindIfUnbound (key (0, 48000, 24, kBank48000_24));
    check (! unbound.isDifferentSession (key (5, 48000, 24, kBank48000_24)),
           "D-20 binding uses the 3 elements, not sessionId");
    check (unbound.isDifferentSession (key (0, 44100, 24, kBank44100_24)),
           "D-21 a different rate is a different session");

    // D-22: 桁あふれしない（6 桁ゼロ詰めのまま 7 桁に伸びる）。
    convo::C09S7SequenceState many;
    many.beginRun ("20261206", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
    std::string last;
    for (int i = 0; i < 1000; ++i)
    {
        last = many.openOnFailure (key (0, 44100, 24, kBank44100_24));
        many.close();
    }
    check (last == many.runId() + "-001000", "D-22 the counter grows past 999 without wrapping");
}

//------------------------------------------------------------------------------
// E. Unstable の Streak 集約
//------------------------------------------------------------------------------
void runUnstableStreak()
{
    std::printf ("E. unstable streak\n");

    convo::C09S7UnstableStreak streak;

    // E-1〜E-2: 最初の Unstable で Streak が始まる。
    check (streak.observeUnstable(), "E-1 the first Unstable starts a streak");
    check (streak.streakNumber() == 1, "E-2 the streak number starts at 1");

    // E-3〜E-5: 100 回続いても U_START は 1 回だけ。
    int starts = 1;
    for (int i = 0; i < 99; ++i)
        if (streak.observeUnstable())
            ++starts;
    check (starts == 1, "E-3 a continuing streak never re-emits the start");
    check (streak.streakUnstableCount() == 100, "E-4 the streak counts all occurrences");
    check (streak.totalUnstableCount() == 100, "E-5 the total equals the streak for the first streak");

    // E-6: Captured で終了。
    check (streak.observeCaptured(), "E-6 a captured capture closes the streak");
    check (! streak.isOpen(), "E-7 the streak is closed");

    // E-8: 閉じた後の Captured では何も出さない。
    check (! streak.observeCaptured(), "E-8 a captured capture with no open streak is silent");

    // E-9〜E-11: 2 回目の Streak。streak 単位と累積を区別する。
    check (streak.observeUnstable(), "E-9 a later Unstable starts a new streak");
    check (streak.streakNumber() == 2, "E-10 the streak number advances");
    check (streak.streakUnstableCount() == 1, "E-11 the per streak count restarts");
    check (streak.totalUnstableCount() == 101, "E-12 the cumulative count keeps growing");

    // E-13: Worker 終了時に継続していれば U_OPEN。
    check (streak.closeOnWorkerExit(), "E-13 worker exit reports an open streak");
    check (! streak.isOpen(), "E-14 the streak is closed after worker exit");

    // E-15: 継続していなければ何も出さない。
    check (! streak.closeOnWorkerExit(), "E-15 worker exit with no open streak is silent");

    // E-16: 出力行数の上限。N 回の Unstable でも 2 行（開始と終了）。
    convo::C09S7UnstableStreak lines;
    int emitted = 0;
    for (int i = 0; i < 50; ++i)
        if (lines.observeUnstable())
            ++emitted;
    if (lines.observeCaptured())
        ++emitted;
    check (emitted == 2, "E-16 50 Unstable observations emit exactly 2 lines");
}

//------------------------------------------------------------------------------
// F. 行の整形
//------------------------------------------------------------------------------
void runLineFormatting()
{
    std::printf ("F. line formatting\n");

    // F-1: E0 は seq=none idx=none。
    {
        convo::C09S7LineParts parts;
        parts.ev = "E0";
        parts.tMs = 1204;
        parts.body = "captureStatus=Captured";
        const auto line = convo::makeC09S7Line (parts);
        check (line == "[C09S7] ev=E0 t_ms=1204 seq=none idx=none captureStatus=Captured",
               "F-1 E0 has no sequence id and no attempt index");
    }

    // F-2: 系列内の行は seq と idx を持つ。
    {
        const std::string seqId = "20261206-abc-000001";
        const std::uint64_t idx = 3;
        convo::C09S7LineParts parts;
        parts.ev = "E7";
        parts.tMs = 5000;
        parts.seq = &seqId;
        parts.idx = &idx;
        parts.body = "resume=0";
        const auto line = convo::makeC09S7Line (parts);
        check (line == "[C09S7] ev=E7 t_ms=5000 seq=20261206-abc-000001 idx=3 resume=0",
               "F-2 a sequenced line carries both ids");
    }

    // F-3: 本体が空でも壊れない。
    {
        const std::string seqId = "s";
        convo::C09S7LineParts parts;
        parts.ev = "E9";
        parts.tMs = 1;
        parts.seq = &seqId;
        check (convo::makeC09S7Line (parts) == "[C09S7] ev=E9 t_ms=1 seq=s idx=none",
               "F-3 an empty body leaves no trailing space");
    }

    // F-4: 1 イベント 1 行（改行を埋め込まない）。
    {
        convo::C09S7LineParts parts;
        parts.ev = "E1";
        parts.tMs = 7;
        const auto line = convo::makeC09S7Line (parts);
        check (line.find ('\n') == std::string::npos, "F-4 a formatted line contains no newline");
    }
}

//------------------------------------------------------------------------------
// G. 出力条件（通常学習中に毎周ログを出さない）
//------------------------------------------------------------------------------
void runEmissionPolicy()
{
    std::printf ("G. emission policy\n");

    // G-1: 未武装（初回評価）は E2 を出さない。Owner 決定 §2.4。
    {
        const auto e = convo::decideCycleEvents (false, false,
                                                 SessionInitRetryCondition::NotArmed, true);
        check (! e.emitE2, "G-1 an unarmed evaluation does not emit E2");
        check (! e.emitE5, "G-2 an unarmed evaluation does not emit E5");
        check (! e.emitE6, "G-3 an unarmed evaluation does not emit E6");
        check (! e.emitE7, "G-4 an unarmed evaluation does not emit E7");
    }

    // G-5: 武装済みでも系列が無ければ出さない（系列照合に使えないため）。
    {
        const auto e = convo::decideCycleEvents (true, false,
                                                 SessionInitRetryCondition::BackoffElapsed, true);
        check (! e.emitE2, "G-5 no sequence means no E2");
    }

    // G-6〜G-7: 通常の Wait 周（同じ条件で待っている）は E2 だけ。
    {
        const auto e = convo::decideCycleEvents (true, true,
                                                 SessionInitRetryCondition::None, false);
        check (e.emitE2, "G-6 a wait cycle emits E2");
        check (! e.emitE5 && ! e.emitE6 && ! e.emitE7,
               "G-7 a wait cycle emits nothing else");
    }

    // G-8〜G-10: 条件 3 は E5、条件 2 / 4 は E6。
    {
        const auto e5 = convo::decideCycleEvents (true, true,
                                                  SessionInitRetryCondition::CandidateChanged, true);
        check (e5.emitE5 && ! e5.emitE6, "G-8 condition 3 emits E5 only");
        const auto e6a = convo::decideCycleEvents (true, true,
                                                   SessionInitRetryCondition::UnstableRecovered, true);
        check (e6a.emitE6 && ! e6a.emitE5, "G-9 condition 2 emits E6 only");
        const auto e6b = convo::decideCycleEvents (true, true,
                                                   SessionInitRetryCondition::EngineRateRecovered, true);
        check (e6b.emitE6 && ! e6b.emitE5, "G-10 condition 4 emits E6 only");
    }

    // G-11: E7 は実際に再試行を開始する周だけ。
    {
        const auto wait = convo::decideCycleEvents (true, true,
                                                    SessionInitRetryCondition::BackoffElapsed, false);
        check (! wait.emitE7, "G-11 a granted gate with no retry start emits no E7");
        const auto run = convo::decideCycleEvents (true, true,
                                                   SessionInitRetryCondition::BackoffElapsed, true);
        check (run.emitE7, "G-12 a retry start emits E7");
    }

    // G-13: Unstable の各周では何も出さない（毎周出力の禁止）。
    check (! convo::emitsEventOnEveryUnstableCycle(),
           "G-13 unstable cycles never emit an event");
}

//------------------------------------------------------------------------------
// H. 1 周分の分岐（Owner 決定 §2 / §3）
//------------------------------------------------------------------------------
void runCyclePlan()
{
    std::printf ("H. cycle plan\n");

    // H-1: 経路 A（同一セッション）。系列にも触れない。
    {
        const auto p = convo::planCycle (true, true, true, true,
                                         SessionInitRetryCondition::None, false);
        check (p.path == convo::C09S7CyclePath::SameAsActive,
               "H-1 a same session cycle takes the learn path");
        check (! p.events.emitE2 && ! p.closesOldSequence,
               "H-2 a same session cycle emits nothing and closes nothing");
    }

    // H-3: 折り返し待機。E2 だけ。
    {
        const auto p = convo::planCycle (true, true, false, false,
                                         SessionInitRetryCondition::None, false);
        check (p.path == convo::C09S7CyclePath::Wait, "H-3 a non granted cycle waits");
        check (p.events.emitE2 && ! p.closesOldSequence,
               "H-4 a wait cycle emits E2 and keeps the sequence");
    }

    // H-5〜H-6: セッション変更。E2/E5 を出してから旧系列を閉じる。
    {
        const auto p = convo::planCycle (true, true, true, false,
                                         SessionInitRetryCondition::CandidateChanged, true);
        check (p.path == convo::C09S7CyclePath::SessionChange,
               "H-5 a session change takes the direct init path");
        check (p.events.emitE2 && p.events.emitE5,
               "H-6 a candidate change emits E2 and E5 for the old sequence");
        check (p.closesOldSequence, "H-7 the old sequence is closed after E2/E5");
        check (! p.events.emitE7, "H-8 a direct init does not emit E7");
        check (p.opensNewSequenceOnFailure, "H-9 a failed direct init opens a new sequence");
    }

    // H-10〜H-11: 有効セッション無しの再試行は E7 を出す（系列内）。
    {
        const auto p = convo::planCycle (true, true, false, false,
                                         SessionInitRetryCondition::BackoffElapsed, true);
        check (p.path == convo::C09S7CyclePath::RetrySequence,
               "H-10 a retry without an active session stays in the sequence");
        check (p.events.emitE7, "H-11 that retry emits E7");
        check (! p.closesOldSequence, "H-12 the sequence is not closed by a retry");
        check (! p.opensNewSequenceOnFailure,
               "H-13 a retry failure reuses the existing sequence");
    }

    // H-14: 未武装（系列なし）は E2 も E7 も出さない。
    {
        const auto p = convo::planCycle (false, false, false, false,
                                         SessionInitRetryCondition::NotArmed, true);
        check (! p.events.emitE2 && ! p.events.emitE7,
               "H-14 an unarmed direct init emits no retry events");
        check (p.path == convo::C09S7CyclePath::SessionChange,
               "H-15 an unarmed attempt without a sequence is a direct init");
        check (p.opensNewSequenceOnFailure,
               "H-16 a failed first init opens a sequence");
    }

    // H-17〜H-18: 直接初期化の失敗処理。
    {
        const auto open = convo::planDirectInitFailure (false);
        check (open.opensSequence && ! open.reusesSequence,
               "H-17 a failed direct init without a sequence opens one");
        const auto reuse = convo::planDirectInitFailure (true);
        check (reuse.reusesSequence && ! reuse.opensSequence,
               "H-18 a failed direct init with an open sequence reuses it");
    }

    // H-18〜H-20: 1 周 1 回の評価（候補の共有）。同じ plan から作った
    //   E2 / E5 の候補が同一であることを、正規化済み候補の比較で確かめる。
    {
        SessionInitRetryState armed;
        armed.armed = true;
        armed.reason = convo::SessionInitFailureReason::UnstableCapture;
        armed.failedKey = convo::normalizeForComparison (
            key (0, 44100, 24, kBank44100_24), 44100);
        armed.failedEngineRateHz = 44100;
        armed.nextAttemptMs = 1;

        // 1 回だけ評価する（製品の 1 周と同じ）。
        //   条件 2 が先に成立しないよう、reason は UnstableCapture 以外にする。
        //   ここで見たいのは「1 回の評価結果を E2 と E5 が共有する」ことだけ。
        SessionInitRetryState changedOnly;
        changedOnly.armed = true;
        changedOnly.reason = convo::SessionInitFailureReason::InconsistentSignature;
        changedOnly.failedKey = convo::normalizeForComparison (
            key (0, 44100, 24, kBank44100_24), 44100);
        changedOnly.failedEngineRateHz = 44100;
        changedOnly.nextAttemptMs = 1;

        const SessionInitRetryInput input = makeInput (
            key (3, 48000, 24, kBank48000_24), 48000, 500, true, false);
        const auto evalOnce = convo::evaluateSessionInitRetry (changedOnly, input);

        const auto plan = convo::planCycle (changedOnly.armed, true, true, false,
                                            evalOnce.matchedCondition, true);
        check (plan.events.emitE2 && plan.events.emitE5,
               "H-18 the single evaluation drives both E2 and E5");
        check (evalOnce.matchedCondition == SessionInitRetryCondition::CandidateChanged,
               "H-19 the shared candidate reports CandidateChanged");

        // E5 の changed は同じ normalizedCandidate で計算できること。
        const auto changed = convo::formatChangedElements (changedOnly.failedKey,
                                                           evalOnce.normalizedCandidate);
        check (changed == "rate,bank",
               "H-20 the changed elements use the shared candidate");
    }
}

//------------------------------------------------------------------------------
// I. captureStatus に応じた 4 要素の表記（Owner 決定 §4）
//------------------------------------------------------------------------------
void runCapturedFormatting()
{
    std::printf ("I. capture status formatting\n");

    // I-1〜I-2: Unstable は 4 要素すべて unavailable。全 0 を実測値にしない。
    const auto unstable = convo::formatCapturedCandidate (RollbackSessionKey {}, false);
    check (unstable == "rate=unavailable depth=unavailable bank=unavailable sid=unavailable",
           "I-1 an unstable capture prints all four elements as unavailable");
    check (unstable.find ("bank=0") == std::string::npos,
           "I-2 an unstable capture never prints bank=0");

    // I-3: 全 0 でも captured=true なら個別判定（bank 0 は有効値）。
    const auto capturedZero = convo::formatCapturedCandidate (RollbackSessionKey {}, true);
    check (capturedZero == "rate=unavailable depth=unavailable bank=0 sid=unavailable",
           "I-3 a captured zero key keeps the per field judgement");

    // I-4: Captured の実測値。
    const auto captured = convo::formatCapturedCandidate (key (7, 192000, 24, 90), true);
    check (captured == "rate=192000 depth=24 bank=90 sid=7",
           "I-4 a captured key prints the measured values");

    // I-5: kRateCaptureFailed は unavailable のまま。
    const auto failed = convo::formatCapturedCandidate (
        key (7, convo::kRateCaptureFailed, 24, 90), true);
    check (failed.find ("rate=unavailable") == 0,
           "I-5 a failed rate stays unavailable even when captured");
}

//------------------------------------------------------------------------------
// J. bindIfUnbound() の不変条件（Owner 決定 §5）
//------------------------------------------------------------------------------
void runBindGuards()
{
    std::printf ("J. bind guards\n");

    // J-1: 全 0 では束縛しない。
    {
        convo::C09S7SequenceState s;
        s.beginRun ("20261206", "0123456789abcdef0123456789abcdef");
        (void) s.openOnFailure (RollbackSessionKey {});
        s.bindIfUnbound (RollbackSessionKey {});
        check (! s.isDifferentSession (key (0, 44100, 24, kBank44100_24)),
               "J-1 an all zero candidate never binds");
    }

    // J-2: 無効な sampleRate では束縛しない。
    {
        convo::C09S7SequenceState s;
        s.beginRun ("20261206", "0123456789abcdef0123456789abcdef");
        (void) s.openOnFailure (RollbackSessionKey {});
        s.bindIfUnbound (key (0, 0, 24, kBank44100_24));
        s.bindIfUnbound (key (0, convo::kRateCaptureFailed, 24, kBank44100_24));
        s.bindIfUnbound (key (0, -48000, 24, kBank44100_24));
        check (! s.isDifferentSession (key (0, 44100, 24, kBank44100_24)),
               "J-2 an invalid rate never binds");
    }

    // J-3: 有効候補では束縛する。
    {
        convo::C09S7SequenceState s;
        s.beginRun ("20261206", "0123456789abcdef0123456789abcdef");
        (void) s.openOnFailure (RollbackSessionKey {});
        s.bindIfUnbound (key (0, 48000, 24, kBank48000_24));
        check (s.isDifferentSession (key (0, 44100, 24, kBank44100_24)),
               "J-3 a usable candidate binds the sequence");
    }

    // J-4: 一度束縛したら上書きしない。
    {
        convo::C09S7SequenceState s;
        s.beginRun ("20261206", "0123456789abcdef0123456789abcdef");
        (void) s.openOnFailure (RollbackSessionKey {});
        s.bindIfUnbound (key (0, 48000, 24, kBank48000_24));
        s.bindIfUnbound (key (0, 44100, 24, kBank44100_24));   // 上書きされないこと
        check (! s.isDifferentSession (key (0, 48000, 24, kBank48000_24)),
               "J-4 an already bound sequence is not overwritten");
        check (s.isDifferentSession (key (0, 44100, 24, kBank44100_24)),
               "J-5 the original binding is kept");
    }

    // J-6: Unstable から Captured への移行で正しく束縛される。
    {
        convo::C09S7SequenceState s;
        s.beginRun ("20261206", "0123456789abcdef0123456789abcdef");
        (void) s.openOnFailure (RollbackSessionKey {});          // Unstable
        s.bindIfUnbound (RollbackSessionKey {});                  // まだ束縛しない
        check (! s.isDifferentSession (key (0, 48000, 24, kBank48000_24)),
               "J-6 the Unstable start does not bind a phantom session");
        s.bindIfUnbound (key (0, 48000, 24, kBank48000_24));      // Captured で束縛
        check (! s.isDifferentSession (key (9, 48000, 24, kBank48000_24)),
               "J-7 the later captured candidate binds with 3 elements only");
    }
}

//------------------------------------------------------------------------------
// K. E9 の RB-35 限定条件（Owner 決定 §6）
//------------------------------------------------------------------------------
void runRb35Gate()
{
    std::printf ("K. RB-35 gate\n");

    // K-1: 既定では E9 を出さない。
    convo::C09S7Rb35Measurement::end();
    check (! convo::shouldEmitStopResponse(), "K-1 E9 is off by default");
    check (! convo::C09S7Rb35Measurement::isActive(), "K-2 the measurement state is off");

    // K-3: 測定開始で有効。
    const bool previous = convo::C09S7Rb35Measurement::begin();
    check (! previous, "K-3 begin reports the previous state as off");
    check (convo::shouldEmitStopResponse(), "K-4 E9 is enabled during the RB-35 measurement");

    // K-5: 終了で必ず戻る（残留しない）。
    convo::C09S7Rb35Measurement::end();
    check (! convo::shouldEmitStopResponse(), "K-5 E9 is disabled after the measurement ends");
    check (! convo::C09S7Rb35Measurement::isActive(), "K-6 no residual measurement state");

    // K-7: 二重 begin でも終了 1 回で戻る（残留しない）。
    (void) convo::C09S7Rb35Measurement::begin();
    (void) convo::C09S7Rb35Measurement::begin();
    convo::C09S7Rb35Measurement::end();
    check (! convo::shouldEmitStopResponse(), "K-7 a single end clears a doubly started gate");
}

//------------------------------------------------------------------------------
// L. 段階5 r3 の是正（Owner 指摘 5 件）
//------------------------------------------------------------------------------
void runR3Corrections()
{
    std::printf ("L. r3 corrections\n");

    // L-1〜L-4: SameAsActive が学習経路を維持し、他へ落ちないこと（§3.1）。
    {
        // 武装・系列あり・条件 5 でも、同一セッションなら学習継続。
        const auto p1 = convo::planCycle (true, true, true, true,
                                          SessionInitRetryCondition::BackoffElapsed, true);
        check (p1.path == convo::C09S7CyclePath::SameAsActive,
               "L-1 a same session learning cycle stays on the learn path");
        check (! p1.events.emitE7, "L-2 it does not start a retry");
        check (! p1.closesOldSequence, "L-3 it does not close the sequence");
        check (! p1.opensNewSequenceOnFailure, "L-4 it does not prepare a new sequence");

        // ゲートが Attempt を返さなくても、同一セッションなら学習継続。
        const auto p2 = convo::planCycle (true, true, true, true,
                                          SessionInitRetryCondition::None, false);
        check (p2.path == convo::C09S7CyclePath::SameAsActive,
               "L-5 a same session cycle ignores a blocking gate");
    }

    // L-6〜L-10: CandidateChanged と hasActiveSession == false の組み合わせ（§3.2）。
    {
        const auto p = convo::planCycle (true, true, /*hasActive*/ false, false,
                                         SessionInitRetryCondition::CandidateChanged, true);
        check (p.path == convo::C09S7CyclePath::SessionChange,
               "L-6 a candidate change without an active session is a session change");
        check (p.closesOldSequence,
               "L-7 the old sequence is closed even with no active session");
        check (p.opensNewSequenceOnFailure,
               "L-8 a failed direct init starts a new sequence");
        check (! p.events.emitE7,
               "L-9 a candidate change does not emit E7");
        check (p.events.emitE2 && p.events.emitE5,
               "L-10 E2 and E5 are still emitted for the old sequence");
    }

    // L-11〜L-13: 系列も無い場合の直接初期化。
    {
        const auto p = convo::planCycle (true, false, false, false,
                                         SessionInitRetryCondition::NotArmed, true);
        check (p.path == convo::C09S7CyclePath::SessionChange,
               "L-11 no sequence means a direct init");
        check (! p.closesOldSequence, "L-12 nothing to close");
        check (p.opensNewSequenceOnFailure, "L-13 a failure opens the first sequence");
    }

    // L-14〜L-15: ゲートが Attempt でなければ、どの組み合わせでも Wait。
    {
        const auto withActive = convo::planCycle (true, true, true, false,
                                                  SessionInitRetryCondition::None, false);
        check (withActive.path == convo::C09S7CyclePath::Wait,
               "L-14 a blocking gate waits even with an active session");
        const auto candidate = convo::planCycle (true, true, false, false,
                                                 SessionInitRetryCondition::CandidateChanged, false);
        check (candidate.path == convo::C09S7CyclePath::Wait,
               "L-15 a blocking gate waits even on a candidate change");
    }

    // L-16: 同一系列の再試行は RetrySequence のまま（優先順位 4）。
    {
        const auto p = convo::planCycle (true, true, false, false,
                                         SessionInitRetryCondition::BackoffElapsed, true);
        check (p.path == convo::C09S7CyclePath::RetrySequence,
               "L-16 a plain retry without an active session stays in the sequence");
        check (p.events.emitE7, "L-17 that retry emits E7");
    }

    // L-18〜L-22: attemptIndex（§3.5）。E1 が idx=0、最初の E2/E7 が idx=1。
    {
        convo::C09S7SequenceState s;
        s.beginRun ("20261206", "0123456789abcdef0123456789abcdef");
        (void) s.openOnFailure (key (0, 44100, 24, kBank44100_24));

        // E1 の直後。
        check (s.attemptIndex() == 0, "L-18 E1 carries index 0");

        // 最初の E2 は「これから行う 1 回目の再試行」を指す。
        check (s.pendingAttemptIndex() == 1,
               "L-19 the first E2 after E1 carries index 1");

        // Wait を繰り返しても E2 の idx は変わらない。
        check (s.pendingAttemptIndex() == 1, "L-20 repeated waiting keeps index 1");
        check (s.pendingAttemptIndex() == 1, "L-21 still index 1");

        // E7 で 1 になり、E2 と一致する。
        check (s.beginAttempt() == 1, "L-22 the first E7 carries index 1");
        check (s.attemptIndex() == 1, "L-23 the state advanced to 1");

        // 次の E2 は 2 を指し、次の E7 も 2。
        check (s.pendingAttemptIndex() == 2, "L-24 the next E2 carries index 2");
        check (s.beginAttempt() == 2, "L-25 the next E7 carries index 2");
    }

    // L-26: 系列が閉じているときは 0（E1 がまだ無い）。
    {
        convo::C09S7SequenceState s;
        s.beginRun ("20261206", "0123456789abcdef0123456789abcdef");
        check (s.pendingAttemptIndex() == 0,
               "L-26 no open sequence means index 0");
    }

    // L-27〜L-28: RB-35 の測定状態は atomic で、開始/終了が対称（§3.4）。
    {
        using convo::C09S7Rb35Measurement;
        C09S7Rb35Measurement::end();
        check (! C09S7Rb35Measurement::isActive(), "L-27 the gate starts off");
        const bool previous = C09S7Rb35Measurement::begin();
        check (! previous, "L-28 begin reports the previous state");
        check (C09S7Rb35Measurement::isActive(), "L-29 the gate is on during measurement");
        C09S7Rb35Measurement::end();
        check (! C09S7Rb35Measurement::isActive(), "L-30 the gate is off after measurement");
    }
}

} // namespace

int main()
{
    std::printf ("=== C09S7DiagnosticLogTests (C09S-7 stage 5) ===\n");

    runValueFormatting();
    runMatchedCondition();
    runChangedElements();
    runSequenceLifecycle();
    runUnstableStreak();
    runLineFormatting();
    runEmissionPolicy();
    runCyclePlan();
    runCapturedFormatting();
    runBindGuards();
    runRb35Gate();
    runR3Corrections();

    if (g_failures != 0)
    {
        std::printf ("C09S7DiagnosticLogTests: %d/%d failure(s)\n", g_failures, g_checks);
        return 1;
    }

    std::printf ("C09S7DiagnosticLogTests: PASS (%d checks)\n", g_checks);
    return 0;
}
