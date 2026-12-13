#pragma once

//==============================================================================
// OverflowRateStateMachine.h
// ★ BUG-3 (2026-12-04): Overflow Rate の状態遷移を純粋関数へ抽出する。
//
//   仕様:
//     stableSinceUs は「現在状態より低い desiredState が連続している開始時刻」。
//     0 は「未計測」を表すセンチネルで、実時刻 0 とは区別する。
//
//     上昇（desired > prev）    : 即時。stableSince = 0
//     維持（desired == prev）   : stableSince = 0
//     Error の下降              : rate < C が 10 秒連続したら Warning へ 1 段
//     Warning の下降            : rate < W が 30 秒連続したら Normal
//
//     Error → Normal の直接降格は禁止する。Error から Normal 帯へ入った場合は
//     10 秒で Warning、降格tickから 30 秒で Normal（合計 40 秒）。
//
//     時計の巻き戻し等で nowUs < stableSinceUs になった場合は、開始時刻を
//     nowUs に補正する。補正tickでは降格しない。
//
//   イベント発火は行わない。呼び出し側（RuntimeHealthMonitor）が transition を
//   見て emitOnTransition を呼ぶ。telemetry のイベント enum は変更しない。
//==============================================================================

#include "OverflowRateState.h"

#include <cstdint>

namespace convo
{

enum class OverflowRateTransition : std::uint8_t
{
    None = 0,
    EnterWarning,
    EnterError,
    DownToWarning,
    DownToNormal
};

struct OverflowRateDecision
{
    MonitorState nextState = MonitorState::Normal;
    std::uint64_t nextStableSinceUs = 0;
    OverflowRateTransition transition = OverflowRateTransition::None;
};

// 閾値（現行値を維持）。
inline constexpr std::uint64_t kOverflowRateCriticalThreshold = 5;
inline constexpr std::uint64_t kOverflowRateWarningThreshold = 1;
inline constexpr std::uint64_t kOverflowHysteresisCriticalToDegradedUs = 10'000'000;
inline constexpr std::uint64_t kOverflowHysteresisDegradedToHealthyUs = 30'000'000;

inline constexpr MonitorState classifyOverflowRate (std::uint64_t ratePerSec) noexcept
{
    if (ratePerSec >= kOverflowRateCriticalThreshold)
        return MonitorState::Error;
    if (ratePerSec >= kOverflowRateWarningThreshold)
        return MonitorState::Warning;
    return MonitorState::Normal;
}

inline OverflowRateDecision evaluateOverflowRate (MonitorState prevState,
                                                  std::uint64_t stableSinceUs,
                                                  std::uint64_t ratePerSec,
                                                  std::uint64_t nowUs) noexcept
{
    const MonitorState desired = classifyOverflowRate (ratePerSec);

    OverflowRateDecision d;
    d.nextState = prevState;
    d.nextStableSinceUs = stableSinceUs;
    d.transition = OverflowRateTransition::None;

    // 上昇: 即時。古い開始時刻を持ち越さない。
    if (static_cast<int> (desired) > static_cast<int> (prevState))
    {
        d.nextState = desired;
        d.nextStableSinceUs = 0;
        d.transition = (desired == MonitorState::Error) ? OverflowRateTransition::EnterError
                                                        : OverflowRateTransition::EnterWarning;
        return d;
    }

    // 維持: 安定クロックをリセットする。
    if (desired == prevState)
    {
        d.nextState = prevState;
        d.nextStableSinceUs = 0;
        d.transition = OverflowRateTransition::None;
        return d;
    }

    // 下降: 開始時刻を決める。時計の巻き戻しは now に補正する。
    std::uint64_t start = nowUs;
    if (stableSinceUs != 0 && nowUs >= stableSinceUs)
        start = stableSinceUs;

    if (prevState == MonitorState::Error)
    {
        if (nowUs >= start && (nowUs - start) >= kOverflowHysteresisCriticalToDegradedUs)
        {
            d.nextState = MonitorState::Warning;
            // Normal 帯から降格した場合は、このtickから 30 秒を開始する。
            // Warning 帯から降格した場合は Warning 維持なので 0。
            d.nextStableSinceUs = (desired == MonitorState::Normal) ? nowUs : 0;
            d.transition = OverflowRateTransition::DownToWarning;
            return d;
        }

        d.nextState = MonitorState::Error;
        d.nextStableSinceUs = start;
        d.transition = OverflowRateTransition::None;
        return d;
    }

    // prevState == Warning, desired == Normal
    if (nowUs >= start && (nowUs - start) >= kOverflowHysteresisDegradedToHealthyUs)
    {
        d.nextState = MonitorState::Normal;
        d.nextStableSinceUs = 0;
        d.transition = OverflowRateTransition::DownToNormal;
        return d;
    }

    d.nextState = MonitorState::Warning;
    d.nextStableSinceUs = start;
    d.transition = OverflowRateTransition::None;
    return d;
}

} // namespace convo
