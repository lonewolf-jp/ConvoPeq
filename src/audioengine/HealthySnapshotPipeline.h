#pragma once

//==============================================================================
// HealthySnapshotPipeline.h
//
// C09S-7 段階9 §3.6 / 段階10 実装: Healthy 通知の受け渡しと worker の寿命。
//
//   役割は 2 つだけである。
//     1. 単一 latest スロット（HealthyPublicationSlot）を持つ。
//     2. AudioEngine* を withOwner() の内側だけで露出し、detach() で
//        「以後の withOwner() を no-op にし、実行中の完了を待つ」。
//
//   worker は本クラスを shared_ptr で保持する。AudioEngine は shared_ptr を
//   atomic に保持する。したがって両方の参照が消えるまで pipeline は生存する。
//
//   AudioEngine への参照は owner_ だけであり、その寿命契約は
//   convo::OwnerLease と同一である（detach が in-flight 0 を待つ）。
//   本クラスは AudioEngine の完全型を要求しない（前方宣言で足りる）。
//==============================================================================

#include <condition_variable>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

#include "AtomicAccess.h"
#include "HealthyPublicationSlot.h"
#include "HealthySnapshotWorkerId.h"

class AudioEngine;

namespace convo::isr
{

class HealthySnapshotPipeline
{
public:
    HealthySnapshotPipeline() = default;

    void attach (AudioEngine* owner) noexcept
    {
        const std::lock_guard<std::mutex> lock (ownerMutex_);
        owner_ = owner;
    }

    // ★ 段階10 r2（是正 #1）: この pipeline を処理してよい worker の ID。
    //   engine が worker のスレッドを開始する前に公開する（起動ゲート）。
    //   worker は run() の先頭で自分の ID と一致するかを確かめ、一致しなければ
    //   1 件も処理せずに戻る（fail-closed）。0 は未公開。
    void publishWriter (WorkerId id) noexcept
    {
        convo::publishAtomic (writerId_, id.value, std::memory_order_release);
    }

    [[nodiscard]] std::uint64_t publishedWriterValue() const noexcept
    {
        return convo::consumeAtomic (writerId_, std::memory_order_acquire);
    }

    // 以後の withOwner() を no-op にし、実行中の withOwner() の完了を待つ。
    //   戻ったとき owner_ == nullptr かつ inFlight_ == 0 である。
    //   2 回目以降は in-flight が 0 なので即座に返る（冪等）。
    void detach() noexcept
    {
        std::unique_lock<std::mutex> lock (ownerMutex_);
        owner_ = nullptr;
        drained_.wait (lock, [this] { return inFlight_ == 0; });
    }

    [[nodiscard]] bool attached() const noexcept
    {
        const std::lock_guard<std::mutex> lock (ownerMutex_);
        return owner_ != nullptr;
    }

    // owner が attach されている間だけ fn(owner) を実行する。
    //   戻り値: true = 実行した / false = detach 済みで実行していない。
    //   fn の実行中は detach() がブロックする（owner は必ず生存している）。
    //   fn は owner のメンバを触ってよいが、fn の中で detach() を呼んではならない。
    template <typename Fn>
    bool withOwner (Fn&& fn)
    {
        AudioEngine* owner = nullptr;
        {
            const std::lock_guard<std::mutex> lock (ownerMutex_);
            if (owner_ == nullptr)
                return false;
            owner = owner_;
            ++inFlight_;
        }

        struct InFlightGuard
        {
            HealthySnapshotPipeline* self;
            ~InFlightGuard() { self->release(); }
        } guard { this };

        fn (*owner);
        return true;
    }

    [[nodiscard]] HealthyPublicationSlot& slot() noexcept { return slot_; }
    [[nodiscard]] const HealthyPublicationSlot& slot() const noexcept { return slot_; }

    // 観測専用（テスト）。状態機械の判断には使わない。
    [[nodiscard]] std::size_t inFlightForTest() const noexcept
    {
        const std::lock_guard<std::mutex> lock (ownerMutex_);
        return inFlight_;
    }

private:
    void release() noexcept
    {
        bool drained = false;
        {
            const std::lock_guard<std::mutex> lock (ownerMutex_);
            if (inFlight_ > 0)
                --inFlight_;
            drained = (inFlight_ == 0);
        }
        if (drained)
            drained_.notify_all();
    }

    mutable std::mutex ownerMutex_;
    std::condition_variable drained_;
    AudioEngine* owner_ = nullptr;
    std::size_t inFlight_ = 0;
    // ★ 段階10 r2（是正 #1）: 起動ゲート。engine が worker を起動する前に publish する。
    //   ownerMutex_ とは独立に読める（worker の run() 先頭で 1 回だけ読む）。
    std::atomic<std::uint64_t> writerId_ { 0 };
    HealthyPublicationSlot slot_;
};

} // namespace convo::isr
