//==============================================================================
// OverflowRateStateTests.cpp — BUG-3: Overflow Rate 状態機械の単体テスト
//
// 対象: src/audioengine/OverflowRateStateMachine.h の evaluateOverflowRate。
//   製品コードとテストが同じ純粋関数を使う。判定ロジックをテスト側へ複製しない。
//
// ケース: T3-1〜T3-16（sleep なしの決定論的テスト）。
//   T3-17 は「時刻 0 をセンチネルとして使わない」前提の確認であり、
//   PASS/FAIL ケースとしては数えない（テストコードの前提コメントで固定）。
//
// 実行:
//   OverflowRateStateTests（CTest target）
//==============================================================================

#include "audioengine/OverflowRateStateMachine.h"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace
{

int g_failures = 0;

void check (bool cond, const char* what)
{
    if (cond)
    {
        std::printf ("  [PASS] %s\n", what);
    }
    else
    {
        std::printf ("  [FAIL] %s\n", what);
        ++g_failures;
    }
}

using convo::MonitorState;
using convo::OverflowRateDecision;
using convo::OverflowRateTransition;
using convo::evaluateOverflowRate;

constexpr std::uint64_t kSecond = 1'000'000;
constexpr std::uint64_t kT0 = 1'000'000;   // 0 はセンチネルなので実時刻に使わない

constexpr std::uint64_t kRateN = 0;
constexpr std::uint64_t kRateW = 1;
constexpr std::uint64_t kRateW2 = 2;
constexpr std::uint64_t kRateE = 6;

struct Step
{
    MonitorState state;
    std::uint64_t stableSince;
    OverflowRateTransition transition;
};

// tick 列を実行し、各 tick の結果を返す。
std::vector<Step> run (MonitorState initial, std::uint64_t initialStable,
                       const std::vector<std::pair<int, std::uint64_t>>& ticks)
{
    std::vector<Step> out;
    MonitorState state = initial;
    std::uint64_t stable = initialStable;
    for (const auto& [t, rate] : ticks)
    {
        const auto d = evaluateOverflowRate (state, stable, rate, kT0 + static_cast<std::uint64_t> (t) * kSecond);
        state = d.nextState;
        stable = d.nextStableSinceUs;
        out.push_back ({ state, stable, d.transition });
    }
    return out;
}

std::vector<std::pair<int, std::uint64_t>> constant (int from, int to, std::uint64_t rate)
{
    std::vector<std::pair<int, std::uint64_t>> v;
    for (int t = from; t <= to; ++t)
        v.emplace_back (t, rate);
    return v;
}

void testNormal ()
{
    // T3-1: Normal 維持。
    const auto r = run (MonitorState::Normal, 0, constant (0, 4, kRateN));
    check (r.back().state == MonitorState::Normal, "T3-1 Normal stays Normal");
    check (r.back().stableSince == 0, "T3-1 stableSince stays 0");
    check (r.back().transition == OverflowRateTransition::None, "T3-1 no transition");
}

void testErrorToWarningNormalBand ()
{
    // T3-2: Error で rate 0 が 10 秒 -> Warning（Normal へ直行しない）。
    const auto r = run (MonitorState::Error, 0, constant (0, 10, kRateN));
    for (int i = 0; i <= 9; ++i)
        check (r[static_cast<size_t> (i)].state == MonitorState::Error,
               (std::string ("T3-2 Error holds at t=") + std::to_string (i)).c_str());
    check (r[10].state == MonitorState::Warning, "T3-2 t=10 becomes Warning");
    check (r[10].stableSince == kT0 + 10 * kSecond, "T3-2 Warning stableSince starts at degrade tick");
    check (r[10].transition == OverflowRateTransition::DownToWarning, "T3-2 DownToWarning emitted");
}

void testRising ()
{
    // T3-3: Normal -> Warning 即時。
    {
        const auto r = run (MonitorState::Normal, 0, {{0, kRateW}});
        check (r[0].state == MonitorState::Warning, "T3-3 Normal -> Warning immediate");
        check (r[0].stableSince == 0, "T3-3 stableSince cleared");
        check (r[0].transition == OverflowRateTransition::EnterWarning, "T3-3 EnterWarning");
    }

    // T3-4: Normal -> Error 即時。
    {
        const auto r = run (MonitorState::Normal, 0, {{0, kRateE}});
        check (r[0].state == MonitorState::Error, "T3-4 Normal -> Error immediate");
        check (r[0].transition == OverflowRateTransition::EnterError, "T3-4 EnterError");
    }
}

void testWarningToErrorAndBack ()
{
    // T3-5: Warning -> Error 即時。その後の Warning 帯は 10 秒で Warning。
    std::vector<std::pair<int, std::uint64_t>> ticks {{0, kRateE}};
    const auto rest = constant (1, 11, kRateW);
    ticks.insert (ticks.end(), rest.begin(), rest.end());
    const auto r = run (MonitorState::Warning, 0, ticks);
    check (r[0].state == MonitorState::Error, "T3-5 Warning -> Error immediate");
    for (int i = 1; i <= 10; ++i)
        check (r[static_cast<size_t> (i)].state == MonitorState::Error,
               (std::string ("T3-5 Error holds at t=") + std::to_string (i)).c_str());
    check (r[11].state == MonitorState::Warning, "T3-5 t=11 degrades to Warning");
    check (r[11].stableSince == 0, "T3-5 Warning band degrade clears stableSince");
}

void testErrorToWarningWarningBand ()
{
    // T3-6: Error で rate 1 が 10 秒 -> Warning（stableSince=0）。
    const auto r = run (MonitorState::Error, 0, constant (0, 10, kRateW));
    check (r[9].state == MonitorState::Error, "T3-6 t=9 Error holds");
    check (r[10].state == MonitorState::Warning, "T3-6 t=10 becomes Warning");
    check (r[10].stableSince == 0, "T3-6 Warning-band degrade gives stableSince=0");
}

void testErrorTimerReset ()
{
    // T3-7: 途中で Error 帯に戻ると 10 秒を数え直す。
    std::vector<std::pair<int, std::uint64_t>> ticks = constant (0, 9, kRateN);
    ticks.emplace_back (10, kRateE);
    const auto tail = constant (11, 21, kRateN);
    ticks.insert (ticks.end(), tail.begin(), tail.end());
    const auto r = run (MonitorState::Error, 0, ticks);
    check (r[9].state == MonitorState::Error, "T3-7 Error holds after 9 s");
    check (r[9].stableSince == kT0, "T3-7 start recorded at t0");
    check (r[10].state == MonitorState::Error, "T3-7 Error band at t=10 stays Error");
    check (r[10].stableSince == 0, "T3-7 timer reset at Error band");
    check (r[20].state == MonitorState::Error, "T3-7 9 s after restart still Error");
    check (r[21].state == MonitorState::Warning, "T3-7 t=21 degrades to Warning");
}

void testWarningHoldWithWarningBand ()
{
    // T3-8: Warning で rate=1 が 30 秒続いても Warning（Normal へ落ちない）。
    const auto r = run (MonitorState::Warning, 0, constant (0, 30, kRateW));
    for (size_t i = 0; i < r.size(); ++i)
        check (r[i].state == MonitorState::Warning,
               (std::string ("T3-8 Warning held at tick ") + std::to_string (i)).c_str());
    check (r.back().transition == OverflowRateTransition::None, "T3-8 no transition");
}

void testWarningToNormal ()
{
    // T3-9: Warning で rate 0 が 30 秒 -> Normal。
    const auto r = run (MonitorState::Warning, 0, constant (0, 30, kRateN));
    check (r[28].state == MonitorState::Warning, "T3-9 t=28 still Warning");
    check (r[29].state == MonitorState::Warning, "T3-9 t=29 still Warning");
    check (r[30].state == MonitorState::Normal, "T3-9 t=30 becomes Normal");
    check (r[30].transition == OverflowRateTransition::DownToNormal, "T3-9 DownToNormal");
    check (r[30].stableSince == 0, "T3-9 stableSince cleared on Normal");
}

void testWarningTimerReset ()
{
    // T3-10: 途中で Warning 帯を挟むと 30 秒を数え直す。
    std::vector<std::pair<int, std::uint64_t>> ticks = constant (0, 19, kRateN);
    ticks.emplace_back (20, kRateW);
    const auto tail = constant (21, 51, kRateN);
    ticks.insert (ticks.end(), tail.begin(), tail.end());
    const auto r = run (MonitorState::Warning, 0, ticks);
    check (r[19].state == MonitorState::Warning, "T3-10 t=19 still Warning");
    check (r[20].stableSince == 0, "T3-10 Warning band resets timer");
    check (r[50].state == MonitorState::Warning, "T3-10 t=50 still Warning (29 s)");
    check (r[51].state == MonitorState::Normal, "T3-10 t=51 becomes Normal");
}

void testStagedDegrade ()
{
    // T3-11: Error から rate 0 を継続 -> 10 秒で Warning、40 秒で Normal。
    const auto r = run (MonitorState::Error, 0, constant (0, 40, kRateN));
    check (r[10].state == MonitorState::Warning, "T3-11 t=10 becomes Warning");
    check (r[39].state == MonitorState::Warning, "T3-11 t=39 still Warning");
    check (r[40].state == MonitorState::Normal, "T3-11 t=40 becomes Normal");
    check (r[10].transition == OverflowRateTransition::DownToWarning, "T3-11 first step DownToWarning");
    check (r[40].transition == OverflowRateTransition::DownToNormal, "T3-11 second step DownToNormal");
}

void testErrorWarningThenNormalBand ()
{
    // T3-12: Error から Warning 帯で 10 秒 -> Warning。その後 Normal 帯で 30 秒 -> Normal。
    std::vector<std::pair<int, std::uint64_t>> ticks = constant (0, 10, kRateW2);
    const auto tail = constant (11, 41, kRateN);
    ticks.insert (ticks.end(), tail.begin(), tail.end());
    const auto r = run (MonitorState::Error, 0, ticks);
    check (r[10].state == MonitorState::Warning, "T3-12 t=10 becomes Warning");
    check (r[10].stableSince == 0, "T3-12 Warning band gives stableSince=0");
    check (r[40].state == MonitorState::Warning, "T3-12 t=40 still Warning (29 s of Normal band)");
    check (r[41].state == MonitorState::Normal, "T3-12 t=41 becomes Normal");
}

void testReDegradeAfterRise ()
{
    // T3-13: 上昇後の再降格はタイマーを新規計測。
    std::vector<std::pair<int, std::uint64_t>> ticks {{0, kRateW}, {1, kRateE}};
    const auto tail = constant (2, 12, kRateW);
    ticks.insert (ticks.end(), tail.begin(), tail.end());
    const auto r = run (MonitorState::Normal, 0, ticks);
    check (r[0].state == MonitorState::Warning, "T3-13 t=0 Warning");
    check (r[0].transition == OverflowRateTransition::EnterWarning, "T3-13 EnterWarning");
    check (r[1].state == MonitorState::Error, "T3-13 t=1 Error");
    check (r[11].state == MonitorState::Error, "T3-13 t=11 still Error (9 s after re-entry)");
    check (r[12].state == MonitorState::Warning, "T3-13 t=12 degrades to Warning");
    check (r[12].stableSince == 0, "T3-13 re-degrade clears stableSince");
}

void testWarningHoldThenNormalBand ()
{
    // T3-14: Warning 帯の滞在を Normal 復帰時間に算入しない。
    std::vector<std::pair<int, std::uint64_t>> ticks = constant (0, 9, kRateW);
    const auto tail = constant (10, 40, kRateN);
    ticks.insert (ticks.end(), tail.begin(), tail.end());
    const auto r = run (MonitorState::Warning, 0, ticks);
    check (r[9].stableSince == 0, "T3-14 Warning band does not start the timer");
    check (r[39].state == MonitorState::Warning, "T3-14 t=39 still Warning (29 s)");
    check (r[40].state == MonitorState::Normal, "T3-14 t=40 becomes Normal");
}

void testMicrosecondBoundary ()
{
    // T3-15: 10 秒判定は >=。1 us 手前では遷移しない。
    const std::uint64_t t0 = kT0;
    auto d = evaluateOverflowRate (MonitorState::Error, 0, kRateN, t0);
    check (d.nextState == MonitorState::Error && d.nextStableSinceUs == t0,
           "T3-15 t0 records start");

    d = evaluateOverflowRate (MonitorState::Error, t0, kRateN, t0 + 9'999'999);
    check (d.nextState == MonitorState::Error, "T3-15 10 s - 1 us stays Error");

    d = evaluateOverflowRate (MonitorState::Error, t0, kRateN, t0 + 10'000'000);
    check (d.nextState == MonitorState::Warning, "T3-15 exactly 10 s becomes Warning");
    check (d.nextStableSinceUs == t0 + 10'000'000, "T3-15 stableSince starts at boundary");
}

void testClockRewind ()
{
    // T3-16: now < stableSince（時計の巻き戻し）で即時降格しない。
    const std::uint64_t future = kT0 + 60 * kSecond;
    const std::uint64_t now = kT0 + kSecond;

    auto d = evaluateOverflowRate (MonitorState::Error, future, kRateN, now);
    check (d.nextState == MonitorState::Error, "T3-16 rewind does not degrade immediately");
    check (d.nextStableSinceUs == now, "T3-16 stableSince corrected to now");
    check (d.transition == OverflowRateTransition::None, "T3-16 no transition on correction");

    d = evaluateOverflowRate (MonitorState::Error, now, kRateN, now + 9'999'999);
    check (d.nextState == MonitorState::Error, "T3-16 9 s after correction stays Error");

    d = evaluateOverflowRate (MonitorState::Error, now, kRateN, now + 10'000'000);
    check (d.nextState == MonitorState::Warning, "T3-16 10 s after correction degrades");
}

// T3-17 は PASS/FAIL ケースではなくテスト前提の表明である（Owner 指示）。
//   stableSince=0 は「未計測」を表すセンチネルであり、実時刻 0 をテストに使わない。
//   前提そのものは T3-16 とこの関数の時刻定数で担保する。ここでは期待値を
//   出力せず、前提が成立していることだけを INFO として記録する。
void stateSentinelPremise ()
{
    const auto d = evaluateOverflowRate (MonitorState::Error, 0, kRateN, kT0);
    const bool premise = (d.nextState == MonitorState::Error)
                      && (d.nextStableSinceUs == kT0);
    std::printf ("  [INFO] T3-17 premise: stableSince=0 is the unmeasured sentinel, "
                 "no real time 0 is used (%s)\n",
                 premise ? "holds" : "VIOLATED");
}

} // namespace

int main()
{
    std::printf ("=== OverflowRateStateTests (BUG-3) ===\n");
    testNormal();
    testErrorToWarningNormalBand();
    testRising();
    testWarningToErrorAndBack();
    testErrorToWarningWarningBand();
    testErrorTimerReset();
    testWarningHoldWithWarningBand();
    testWarningToNormal();
    testWarningTimerReset();
    testStagedDegrade();
    testErrorWarningThenNormalBand();
    testReDegradeAfterRise();
    testWarningHoldThenNormalBand();
    testMicrosecondBoundary();
    testClockRewind();
    stateSentinelPremise();

    if (g_failures != 0)
    {
        std::printf ("OverflowRateStateTests: %d failure(s)\n", g_failures);
        return 1;
    }

    std::printf ("OverflowRateStateTests: PASS (T3-1..T3-16; T3-17 is a premise note)\n");
    return 0;
}
