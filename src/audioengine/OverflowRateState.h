#pragma once

//==============================================================================
// OverflowRateState.h
// ★ BUG-3 (2026-12-04): Overflow Rate 監視の状態型。
//
//   RuntimeHealthMonitor.h と純粋関数ヘッダの両方が同じ型を使うため、
//   依存の軽いこのヘッダへ切り出した。値と順序は従来どおり
//   Normal=0 < Warning=1 < Error=2 である（順序比較で「上昇」を判定する）。
//==============================================================================

#include <cstdint>

namespace convo
{

enum class MonitorState : std::uint8_t
{
    Normal = 0,
    Warning = 1,
    Error = 2
};

} // namespace convo
