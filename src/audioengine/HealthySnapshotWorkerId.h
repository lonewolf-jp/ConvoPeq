#pragma once

//==============================================================================
// HealthySnapshotWorkerId.h
//
// C09S-7 段階9 §2.5.4 項目 1 / 段階10 実装: worker の一意 ID。
//
//   supervisor が払い出す単調増加の識別子。0 は無効（未起動・起動失敗）。
//   再利用しない（ABA を構造で排除する）。
//
//   この型だけを独立したヘッダに置く理由:
//     AudioEngine.h が WorkerId を署名に使う一方、HealthySnapshotWorker.h は
//     juce::Thread を継承する。AudioEngine.h から juce::Thread を見せないため、
//     軽量な本ヘッダだけを共有する。
//==============================================================================

#include <cstdint>

namespace convo::isr
{

struct WorkerId
{
    std::uint64_t value = 0;   // 0 は無効。1 から単調増加。再利用しない。

    [[nodiscard]] constexpr bool valid() const noexcept { return value != 0; }
    [[nodiscard]] constexpr bool operator== (const WorkerId& other) const noexcept
    {
        return value == other.value;
    }
    [[nodiscard]] constexpr bool operator!= (const WorkerId& other) const noexcept
    {
        return value != other.value;
    }
};

} // namespace convo::isr
