//==============================================================================
// OverflowRateIntegrationTests.cpp — BUG-3: RuntimeHealthMonitor 統合テスト
//
// 対象: RuntimeHealthMonitor::checkOverflowRate() を実製品コードのまま通す。
//   純粋関数の単体テスト（OverflowRateStateTests）とは別の検証として記録する。
//
// ケース: R-1〜R-10（設計書 BUG3-overflow-rate-analysis.md §4.3.2）。
//   R-9 / R-10 はモニタレベルの時計巻き戻し（§3.3.2）。既存 R-1〜R-8 の
//   期待値・状態機械仕様・イベント契約は変更しない。
//   時刻は RuntimeHealthMonitorTierTestAccess 経由の時刻プロバイダーで注入し、
//   sleep を使わない。
//
// リンク: RuntimeHealthMonitorTierTests と同じ standalone 方式。tick() と
//   他 monitor は呼ばない。
//==============================================================================

#include "audioengine/RuntimeHealthMonitor.h"
#include "audioengine/OverflowRateStateMachine.h"
// リンクスタブに完全型が必要（RuntimeHealthMonitorTierTests と同じ）。
#include "audioengine/ISRRetire.h"
#include "audioengine/ISRRuntimePublicationCoordinator.h"
#include "audioengine/RuntimePublicationOrchestrator.h"

#include <atomic>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace
{
constexpr std::uint64_t kSecond = 1'000'000;
int g_failures = 0;
} // namespace

//==============================================================================
// Test access seam（RuntimeHealthMonitor.h の friend 宣言に対応）
//   convo 名前空間の実体として定義する（anonymous 内では friend が一致しない）。
//==============================================================================
namespace convo
{
struct RuntimeHealthMonitorTierTestAccess
{
    static void setTimeProvider (RuntimeHealthMonitor& m, std::function<std::uint64_t()> fn)
    {
        m.m_timeProviderForTest_ = std::move (fn);
    }
    static MonitorState prevState (const RuntimeHealthMonitor& m)
    {
        return m.m_prevOverflowRateState;
    }
    static std::uint64_t stableSince (const RuntimeHealthMonitor& m)
    {
        return m.m_overflowRateStableSinceUs;
    }
    static void setStableSince (RuntimeHealthMonitor& m, std::uint64_t v)
    {
        m.m_overflowRateStableSinceUs = v;
    }
    static void setLastCheck (RuntimeHealthMonitor& m, std::uint64_t v)
    {
        m.m_lastOverflowCheckTimeUs = v;
    }
    static void setLastCount (RuntimeHealthMonitor& m, std::uint64_t v)
    {
        m.m_lastOverflowCount = v;
    }
    static std::uint64_t lastCheck (const RuntimeHealthMonitor& m)
    {
        return m.m_lastOverflowCheckTimeUs;
    }
    static std::uint64_t lastCount (const RuntimeHealthMonitor& m)
    {
        return m.m_lastOverflowCount;
    }
    // checkOverflowRate() は private。friend 経由で製品コードをそのまま呼ぶ。
    static void checkOverflowRate (RuntimeHealthMonitor& m)
    {
        m.checkOverflowRate();
    }
};

//==============================================================================
// Link stubs（RuntimeHealthMonitorTierTests と同じ方式）:
//   tick() / checkPublicationStall / checkRetireStall などは呼ばない。それらの
//   関数が参照する out-of-line 定義だけをここで与え、テスト TU を standalone に
//   リンクする。製品コードは変更しない。
//==============================================================================
RuntimePolicyEngine::RuntimePolicyEngine() noexcept = default;

bool RecoveryBudget::isExhausted (std::uint64_t) const noexcept { return false; }
bool RecoveryBudget::isStormDetected (RecoveryAction, std::uint64_t) const noexcept { return false; }
void RecoveryBudget::record (RecoveryAction, std::uint64_t) noexcept {}
void RecoveryBudget::recordCycleCompletion (std::uint64_t) noexcept {}
void RecoveryBudget::recordHeavyReach (std::uint64_t) noexcept {}
void RecoveryBudget::reset() noexcept {}

PolicyDecision RuntimePolicyEngine::evaluateAggregate (MonitorState, MonitorState, MonitorState,
                                                       MonitorState, MonitorState,
                                                       MonitorState) noexcept
{
    return PolicyDecision {};
}
bool RuntimePolicyEngine::canExecute (RecoveryAction) const noexcept { return false; }
void RuntimePolicyEngine::markExecuted (RecoveryAction) noexcept {}
void RuntimePolicyEngine::reset() noexcept {}
void RuntimePolicyEngine::markForVerification (RecoveryAction, const TrendSnapshot&) noexcept {}
VerificationEntry& RuntimePolicyEngine::getEntry (RecoveryAction) noexcept
{
    static VerificationEntry e;
    return e;
}
const VerificationEntry& RuntimePolicyEngine::getEntry (RecoveryAction) const noexcept
{
    static VerificationEntry e;
    return e;
}
void RuntimePolicyEngine::resetVerification() noexcept {}
bool RuntimePolicyEngine::hasPendingVerification() const noexcept { return false; }
void RuntimePolicyEngine::markExecutedCritical (RecoveryAction) noexcept {}
struct RecoveryBudget& RuntimePolicyEngine::getBudget() noexcept
{
    static RecoveryBudget b;
    return b;
}
const struct RecoveryBudget& RuntimePolicyEngine::getBudget() const noexcept
{
    static RecoveryBudget b;
    return b;
}

std::uint64_t isr::LifetimeState::pendingIntentCount() const noexcept { return 0; }
std::uint64_t isr::RuntimeIntentCoordinator::getPublicationBacklogCount() const noexcept { return 0; }
std::uint64_t isr::RuntimePublicationOrchestrator::getMaxDeferredAgeMs() const noexcept { return 0; }

} // namespace convo

using convo::MonitorState;
using convo::RuntimeHealthMonitor;
using convo::RuntimeHealthMonitorTierTestAccess;

namespace
{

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

struct Recorder
{
    std::vector<convo::HealthEvent> events;

    void attach (RuntimeHealthMonitor& m)
    {
        m.setEventCallback ([this] (const convo::HealthEvent& e) { events.push_back (e); });
    }

    std::size_t count (std::uint32_t code) const
    {
        std::size_t n = 0;
        for (const auto& e : events)
            if (e.eventCode == code)
                ++n;
        return n;
    }

    const convo::HealthEvent* last() const
    {
        return events.empty() ? nullptr : &events.back();
    }

    void clear() { events.clear(); }
};

// 1 tick を実製品コードで駆動する。elapsed を 1 秒窓ちょうどにする。
void feed (RuntimeHealthMonitor& m, std::atomic<std::uint64_t>& counter,
           std::uint64_t nowUs, std::uint64_t totalCount)
{
    convo::publishAtomic (counter, totalCount, std::memory_order_release);
    RuntimeHealthMonitorTierTestAccess::setLastCheck (m, nowUs - kSecond);
    RuntimeHealthMonitorTierTestAccess::checkOverflowRate (m);
}

} // namespace

int main()
{
    std::printf ("=== OverflowRateIntegrationTests (BUG-3 R-1..R-8) ===\n");

    constexpr std::uint64_t t0 = 1'000'000;

    //--------------------------------------------------------------------------
    // R-1 / R-2: 状態と stableSince が純粋関数の戻り値どおり更新される。
    //--------------------------------------------------------------------------
    {
        RuntimeHealthMonitor m;
        Recorder rec;
        rec.attach (m);

        std::atomic<std::uint64_t> counter { 0 };
        m.setOverflowCountRef (&counter);

        std::uint64_t now = t0;
        RuntimeHealthMonitorTierTestAccess::setTimeProvider (m, [&now]() { return now; });
        RuntimeHealthMonitorTierTestAccess::setLastCheck (m, t0 - kSecond);
        RuntimeHealthMonitorTierTestAccess::setLastCount (m, 0);

        feed (m, counter, t0, 6);
        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Error,
               "R-1 setup: first tick raises to Error");
        check (RuntimeHealthMonitorTierTestAccess::stableSince (m) == 0,
               "R-2 rising clears stableSince");

        std::uint64_t total = 6;
        for (int i = 1; i <= 9; ++i)
        {
            now = t0 + static_cast<std::uint64_t> (i) * kSecond;
            feed (m, counter, now, total);
        }
        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Error,
               "R-1 Error maintained during the 9 s window");
        check (RuntimeHealthMonitorTierTestAccess::stableSince (m) == t0 + kSecond,
               "R-2 stableSince records the first low-band tick");

        // 低帯域の開始は t0+1s（上昇 tick の次）。10 秒完了は t0+11s。
        now = t0 + 10 * kSecond;
        feed (m, counter, now, total);
        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Error,
               "R-1 9 s after the window start is still Error");

        now = t0 + 11 * kSecond;
        feed (m, counter, now, total);
        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Warning,
               "R-1 10 s of Normal band degrades to Warning");
        check (RuntimeHealthMonitorTierTestAccess::stableSince (m) == now,
               "R-2 degrade tick becomes the next window start");
    }

    //--------------------------------------------------------------------------
    // R-3: 1 tick で 1 段だけ降格する（Error -> Normal 帯で Warning 止まり）。
    //--------------------------------------------------------------------------
    {
        RuntimeHealthMonitor m;
        Recorder rec;
        rec.attach (m);

        std::atomic<std::uint64_t> counter { 0 };
        m.setOverflowCountRef (&counter);

        std::uint64_t now = t0;
        RuntimeHealthMonitorTierTestAccess::setTimeProvider (m, [&now]() { return now; });
        RuntimeHealthMonitorTierTestAccess::setLastCheck (m, t0 - kSecond);
        RuntimeHealthMonitorTierTestAccess::setLastCount (m, 0);

        feed (m, counter, t0, 6);
        rec.clear();

        std::uint64_t total = 6;
        for (int i = 1; i <= 11; ++i)
        {
            now = t0 + static_cast<std::uint64_t> (i) * kSecond;
            feed (m, counter, now, total);
        }
        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Warning,
               "R-3 10 s of Normal band degrades exactly one step");
        check (RuntimeHealthMonitorTierTestAccess::prevState (m) != MonitorState::Normal,
               "R-3 never goes straight to Normal");
        check (rec.count (convo::EVENT_OVERFLOW_RATE_WARNING) == 1,
               "R-3 one degrade event emitted");
        check (rec.last() != nullptr
                   && rec.last()->severity == convo::HealthEvent::Severity::Info,
               "R-3 degrade severity is Info");
    }

    //--------------------------------------------------------------------------
    // R-4 / R-7: 上昇の severity / event code を維持し、enum を増やさない。
    //--------------------------------------------------------------------------
    {
        RuntimeHealthMonitor m;
        Recorder rec;
        rec.attach (m);

        std::atomic<std::uint64_t> counter { 0 };
        m.setOverflowCountRef (&counter);

        std::uint64_t now = t0;
        RuntimeHealthMonitorTierTestAccess::setTimeProvider (m, [&now]() { return now; });
        RuntimeHealthMonitorTierTestAccess::setLastCheck (m, t0 - kSecond);
        RuntimeHealthMonitorTierTestAccess::setLastCount (m, 0);

        feed (m, counter, t0, 1);
        check (rec.last() != nullptr
                   && rec.last()->severity == convo::HealthEvent::Severity::Warning
                   && rec.last()->eventCode == convo::EVENT_OVERFLOW_RATE_WARNING,
               "R-4 Warning rise uses (Warning, 1012)");
        check (convo::EVENT_OVERFLOW_RATE_WARNING == 1012, "R-7 warning code stays 1012");

        rec.clear();
        now = t0 + kSecond;
        feed (m, counter, now, 1 + 6);
        check (rec.last() != nullptr
                   && rec.last()->severity == convo::HealthEvent::Severity::Error
                   && rec.last()->eventCode == convo::EVENT_OVERFLOW_RATE_CRITICAL,
               "R-4 Error rise uses (Error, 1013)");
        check (convo::EVENT_OVERFLOW_RATE_CRITICAL == 1013, "R-7 critical code stays 1013");
    }

    //--------------------------------------------------------------------------
    // R-5: Error -> Warning の降格イベントが (Info, 1012) で発火する。
    //--------------------------------------------------------------------------
    {
        RuntimeHealthMonitor m;
        Recorder rec;
        rec.attach (m);

        std::atomic<std::uint64_t> counter { 0 };
        m.setOverflowCountRef (&counter);

        std::uint64_t now = t0;
        RuntimeHealthMonitorTierTestAccess::setTimeProvider (m, [&now]() { return now; });
        RuntimeHealthMonitorTierTestAccess::setLastCheck (m, t0 - kSecond);
        RuntimeHealthMonitorTierTestAccess::setLastCount (m, 0);

        feed (m, counter, t0, 6);
        rec.clear();

        std::uint64_t total = 6;
        for (int i = 1; i <= 11; ++i)
        {
            now = t0 + static_cast<std::uint64_t> (i) * kSecond;
            feed (m, counter, now, total);
        }
        check (rec.count (convo::EVENT_OVERFLOW_RATE_WARNING) == 1,
               "R-5 degrade fires exactly one warning event");
        check (rec.last() != nullptr
                   && rec.last()->severity == convo::HealthEvent::Severity::Info
                   && rec.last()->eventCode == convo::EVENT_OVERFLOW_RATE_WARNING,
               "R-5 degrade uses (Info, 1012)");
    }

    //--------------------------------------------------------------------------
    // R-6: Warning -> Normal の callback を抑制する（既存契約）。
    //--------------------------------------------------------------------------
    {
        RuntimeHealthMonitor m;
        Recorder rec;
        rec.attach (m);

        std::atomic<std::uint64_t> counter { 0 };
        m.setOverflowCountRef (&counter);

        std::uint64_t now = t0;
        RuntimeHealthMonitorTierTestAccess::setTimeProvider (m, [&now]() { return now; });
        RuntimeHealthMonitorTierTestAccess::setLastCheck (m, t0 - kSecond);
        RuntimeHealthMonitorTierTestAccess::setLastCount (m, 0);

        feed (m, counter, t0, 1);
        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Warning,
               "R-6 setup reached Warning");
        rec.clear();

        std::uint64_t total = 1;
        for (int i = 1; i <= 30; ++i)
        {
            now = t0 + static_cast<std::uint64_t> (i) * kSecond;
            feed (m, counter, now, total);
        }
        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Warning,
               "R-6 29 s after the window start is still Warning");

        now = t0 + 31 * kSecond;
        feed (m, counter, now, total);
        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Normal,
               "R-6 30 s of Normal band returns to Normal");
        check (rec.events.empty(), "R-6 Normal return emits no callback");
    }

    //--------------------------------------------------------------------------
    // R-8: 時計巻き戻し（stableSince が未来）で即時降格しない。
    //--------------------------------------------------------------------------
    {
        RuntimeHealthMonitor m;
        Recorder rec;
        rec.attach (m);

        std::atomic<std::uint64_t> counter { 0 };
        m.setOverflowCountRef (&counter);

        std::uint64_t now = t0;
        RuntimeHealthMonitorTierTestAccess::setTimeProvider (m, [&now]() { return now; });
        RuntimeHealthMonitorTierTestAccess::setLastCheck (m, t0 - kSecond);
        RuntimeHealthMonitorTierTestAccess::setLastCount (m, 0);

        feed (m, counter, t0, 6);
        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Error,
               "R-8 setup reached Error");

        RuntimeHealthMonitorTierTestAccess::setStableSince (m, t0 + 60 * kSecond);
        now = t0 + kSecond;
        const std::uint64_t total = 6;
        RuntimeHealthMonitorTierTestAccess::setLastCheck (m, now - kSecond);
        RuntimeHealthMonitorTierTestAccess::checkOverflowRate (m);

        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Error,
               "R-8 rewind does not degrade immediately");
        check (RuntimeHealthMonitorTierTestAccess::stableSince (m) == now,
               "R-8 stableSince corrected to now");
        check (rec.count (convo::EVENT_OVERFLOW_RATE_WARNING) == 0,
               "R-8 no degrade event on correction");

        now = now + 10 * kSecond;
        feed (m, counter, now, total);
        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Warning,
               "R-8 10 s after correction degrades");
    }

    //--------------------------------------------------------------------------
    // R-9: モニタレベルの時計巻き戻しで、時刻とカウントの両方の基準を再設定し、
    //      次の 1 秒区間で正しい rate を計算する。
    //      「lastCheck だけを更新する」1 行修正では lastCount が古いまま残り、
    //      次の区間で複数区間分の overflow を計上して rate を過大評価する。
    //--------------------------------------------------------------------------
    {
        RuntimeHealthMonitor m;
        Recorder rec;
        rec.attach (m);

        std::atomic<std::uint64_t> counter { 0 };
        m.setOverflowCountRef (&counter);

        const std::uint64_t base = 100 * kSecond;
        std::uint64_t now = base;
        RuntimeHealthMonitorTierTestAccess::setTimeProvider (m, [&now]() { return now; });
        RuntimeHealthMonitorTierTestAccess::setLastCheck (m, base);
        RuntimeHealthMonitorTierTestAccess::setLastCount (m, 0);
        convo::publishAtomic (counter, 0, std::memory_order_release);
        rec.clear();

        // 巻き戻し: 前回チェック時刻は未来（base）、現在時刻は 40 秒前。
        // その間に 50 件の overflow が積まれている（この区間は測定不能）。
        now = base - 40 * kSecond;
        convo::publishAtomic (counter, 50, std::memory_order_release);
        RuntimeHealthMonitorTierTestAccess::checkOverflowRate (m);

        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Normal,
               "R-9 rewind tick does not change state");
        check (rec.events.empty(), "R-9 rewind tick emits no event");
        check (RuntimeHealthMonitorTierTestAccess::lastCheck (m) == now,
               "R-9 rewind tick resets the time baseline to now");
        check (RuntimeHealthMonitorTierTestAccess::lastCount (m) == 50,
               "R-9 rewind tick resets the count baseline to the current count");

        // 次の 1 秒区間: 新たに 1 件だけ増える。rate = 1/sec -> Warning 上昇。
        // lastCount が 0 のままなら delta=51 で rate=51 -> Error になり、判別できる。
        now = base - 39 * kSecond;
        convo::publishAtomic (counter, 51, std::memory_order_release);
        RuntimeHealthMonitorTierTestAccess::checkOverflowRate (m);

        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Warning,
               "R-9 next window computes rate 1 (Warning), not an overcounted rate");
        check (rec.last() != nullptr
                   && rec.last()->eventCode == convo::EVENT_OVERFLOW_RATE_WARNING
                   && rec.last()->severity == convo::HealthEvent::Severity::Warning,
               "R-9 next window emits (Warning, 1012)");
        check (rec.last() != nullptr && rec.last()->value == 1,
               "R-9 next window rate value is exactly 1 per second");
    }

    //--------------------------------------------------------------------------
    // R-10: 巻き戻し tick では状態遷移判定そのものを行わない。
    //       旧実装は unsigned の経過時間が巨大値へ巻き戻り、rate が 0 と誤計算され、
    //       stableSince が十分古いと Warning -> Normal の誤降格が起きる。
    //--------------------------------------------------------------------------
    {
        RuntimeHealthMonitor m;
        Recorder rec;
        rec.attach (m);

        std::atomic<std::uint64_t> counter { 0 };
        m.setOverflowCountRef (&counter);

        const std::uint64_t base = 100 * kSecond;
        std::uint64_t now = base;
        RuntimeHealthMonitorTierTestAccess::setTimeProvider (m, [&now]() { return now; });
        RuntimeHealthMonitorTierTestAccess::setLastCheck (m, base - kSecond);
        RuntimeHealthMonitorTierTestAccess::setLastCount (m, 0);
        convo::publishAtomic (counter, 0, std::memory_order_release);

        // rate 1 -> Warning。
        convo::publishAtomic (counter, 1, std::memory_order_release);
        RuntimeHealthMonitorTierTestAccess::checkOverflowRate (m);
        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Warning,
               "R-10 setup reached Warning");

        // Normal 帯が base から 30 秒以上続いている状況を作る。
        RuntimeHealthMonitorTierTestAccess::setStableSince (m, base);
        rec.clear();

        // 巻き戻し: 前回チェックは現在より 60 秒未来。カウントは増えていない。
        //   旧実装: elapsed が巨大値へ巻き戻り rate=0、stableSince=base から 40 秒で
        //           Warning -> Normal に誤降格する。
        //   新実装: 巻き戻しを検出して基準を再設定し、判定せずに戻る。
        now = base + 40 * kSecond;
        RuntimeHealthMonitorTierTestAccess::setLastCheck (m, base + 100 * kSecond);
        RuntimeHealthMonitorTierTestAccess::setLastCount (m, 1);
        RuntimeHealthMonitorTierTestAccess::checkOverflowRate (m);

        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Warning,
               "R-10 rewind tick does not demote to Normal");
        check (RuntimeHealthMonitorTierTestAccess::stableSince (m) == base,
               "R-10 rewind tick does not run the state machine (stableSince untouched)");
        check (rec.events.empty(), "R-10 rewind tick emits no event");
        check (RuntimeHealthMonitorTierTestAccess::lastCheck (m) == now,
               "R-10 time baseline is reset to now");
        check (RuntimeHealthMonitorTierTestAccess::lastCount (m) == 1,
               "R-10 count baseline is refreshed to the current count");

        // 次の 1 秒区間は通常どおり判定する。カウント 1 -> 7 で rate 6 -> Error 上昇。
        now = now + kSecond;
        convo::publishAtomic (counter, 7, std::memory_order_release);
        RuntimeHealthMonitorTierTestAccess::checkOverflowRate (m);
        check (RuntimeHealthMonitorTierTestAccess::prevState (m) == MonitorState::Error,
               "R-10 window after rewind measures normally");
    }

    if (g_failures != 0)
    {
        std::printf ("OverflowRateIntegrationTests: %d failure(s)\n", g_failures);
        return 1;
    }

    std::printf ("OverflowRateIntegrationTests: PASS (R-1..R-10)\n");
    return 0;
}
