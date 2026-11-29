#pragma once
/**
    CoordinatorRetireAdvanceGate.h  (Phase 3A / P0-A)

    CoordinatorLoop の retire epoch 前進ゲート（Non-RT 専用）。

    RetirePerEntryRecorder の publishes_ ring は容量 128 である。CoordinatorLoop は
    1 ms 周期で回るため、保留があるたびに publishEpoch() を呼ぶと ring を消費し尽くす。
    そこで「最後に epoch を進めた head の識別情報 (slot, sequence, epoch)」を保持し、
    同じ head に対しては最大 1 回だけ前進させる。

    契約:
      - record() は前進が実際に成功したときだけ呼ぶ。失敗時に呼ぶと、その head への
        前進が永久に止まる（進行性の喪失）。
      - head が変われば（slot / sequence / epoch のいずれかが違えば）再度前進できる。
      - 単一スレッド（CoordinatorLoop）からのみ使用する。ロックも atomic も持たない。
      - head.valid == false（キュー空）では前進しない。
*/
#include <cstdint>

namespace convo::isr {

struct RetireHeadIdentity
{
    bool          valid { false };
    std::uint32_t slot { 0xFFFFFFFFu };
    std::uint32_t sequence { 0xFFFFFFFFu };
    std::uint64_t epoch { 0 };
};

class CoordinatorRetireAdvanceGate
{
public:
    [[nodiscard]] bool shouldAdvance (const RetireHeadIdentity& head) const noexcept
    {
        if (! head.valid)
            return false;

        if (! recorded_)
            return true;

        return ! (head.slot == slot_
                  && head.sequence == sequence_
                  && head.epoch == epoch_);
    }

    void record (const RetireHeadIdentity& head) noexcept
    {
        if (! head.valid)
            return;

        slot_ = head.slot;
        sequence_ = head.sequence;
        epoch_ = head.epoch;
        recorded_ = true;
    }

    void reset() noexcept { recorded_ = false; }

    [[nodiscard]] bool hasRecord() const noexcept { return recorded_; }

private:
    std::uint32_t slot_ { 0 };
    std::uint32_t sequence_ { 0 };
    std::uint64_t epoch_ { 0 };
    bool recorded_ { false };
};

} // namespace convo::isr
