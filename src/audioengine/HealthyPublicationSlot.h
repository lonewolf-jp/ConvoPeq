#pragma once

//==============================================================================
// HealthyPublicationSlot.h
//
// C09S-7 段階9 §2.7 / 段階10 実装: 単一 latest スロット。
//
//   Healthy 通知（publish が commit した事実）を worker へ 1 個だけ受け渡す。
//   AudioEngine にも JUCE にも依存しない純粋クラスである（RB-46 / RB-56 B が
//   エンジンを起動せずに検査できる）。
//
//   線形化点は mutex_ 1 個。request / tryTake / stopAccepting / isStopping は
//   すべて同じ mutex_ を取る。これにより「停止完了後に latest_ != 0 になる経路が
//   無い」ことが構造で成立する（設計 §4.3 の R1〜R5 / S1〜S4）。
//
//   sequence 0 は sentinel（未要求）であり、要求として受理しない。
//   publish の sequence は 1 から始まる（reserveRuntimePublicationIdentity が
//   fetch_add(1) + 1 を返す）。
//==============================================================================

#include <atomic>
#include <cstdint>
#include <mutex>

#include "AtomicAccess.h"
#include "ISRRuntimeSemanticSchema.h"
#include "SequenceArithmetic.h"

namespace convo::isr
{

class HealthyPublicationSlot
{
public:
    // 受理したら true。false の理由は dropped* カウンタで区別する。
    [[nodiscard]] bool request (PublicationSequenceId seq) noexcept
    {
        const std::lock_guard<std::mutex> lock (mutex_);

        if (seq == 0)                              // ★ sentinel は受理しない
        {
            (void) convo::fetchAddAtomic (droppedZero_, std::uint64_t{1}, std::memory_order_relaxed);
            return false;
        }
        if (stopping_)
        {
            (void) convo::fetchAddAtomic (droppedStopping_, std::uint64_t{1}, std::memory_order_relaxed);
            return false;                          // 停止中は slot に触らない
        }
        // latest_ == 0 は初回。それ以外は latest_ より後の seq だけを受理する。
        if (latest_ != 0 && ! isAfter (seq, latest_))
        {
            (void) convo::fetchAddAtomic (droppedNotNewer_, std::uint64_t{1}, std::memory_order_relaxed);
            return false;                          // 同一 / 古い
        }
        latest_ = seq;
        return true;
    }

    // 取り出せたら true。out に seq を書く。latest_ は消さない。
    //   latest_ を消すと「取り出した後に古い seq が request で受理される」状態が
    //   生まれ、RB-46 手順 4（消費済みより古い要求を拒否し続ける）と矛盾する。
    //   latest_ が 0 になるのは stopAccepting() だけである。
    [[nodiscard]] bool tryTake (PublicationSequenceId lastHandled,
                                PublicationSequenceId& out) noexcept
    {
        const std::lock_guard<std::mutex> lock (mutex_);

        if (latest_ == 0)                          // 要求なし
            return false;
        if (lastHandled != 0 && ! isAfter (latest_, lastHandled))
            return false;                          // 消費済み / 古い
        out = latest_;
        return true;
    }

    // 停止。同じ mutex の中で stopping_ を立てて latest_ を 0 にする。
    void stopAccepting() noexcept
    {
        const std::lock_guard<std::mutex> lock (mutex_);
        stopping_ = true;
        latest_ = 0;
    }

    [[nodiscard]] bool isStopping() const noexcept
    {
        const std::lock_guard<std::mutex> lock (mutex_);
        return stopping_;
    }

    // 観測専用（テスト）。状態遷移の判断には使わない。
    [[nodiscard]] PublicationSequenceId peekLatestForTest() const noexcept
    {
        const std::lock_guard<std::mutex> lock (mutex_);
        return latest_;
    }

    [[nodiscard]] std::uint64_t droppedZeroCount() const noexcept
    {
        return convo::consumeAtomic (droppedZero_, std::memory_order_acquire);
    }
    [[nodiscard]] std::uint64_t droppedNotNewerCount() const noexcept
    {
        return convo::consumeAtomic (droppedNotNewer_, std::memory_order_acquire);
    }
    [[nodiscard]] std::uint64_t droppedStoppingCount() const noexcept
    {
        return convo::consumeAtomic (droppedStopping_, std::memory_order_acquire);
    }

private:
    mutable std::mutex mutex_;                     // request / tryTake / stopAccepting の直列化
    PublicationSequenceId latest_ = 0;             // 0 は空
    bool stopping_ = false;
    std::atomic<std::uint64_t> droppedZero_ { 0 };       // 診断専用（臨界区間の内側で加算）
    std::atomic<std::uint64_t> droppedNotNewer_ { 0 };
    std::atomic<std::uint64_t> droppedStopping_ { 0 };
};

} // namespace convo::isr
