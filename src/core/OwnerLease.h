#pragma once

// ★ C-09 (2026-12-04): callback と owner 破棄の排他を証明できる owner lease。
//
//   背景:
//     juce::WeakReference はスレッドセーフではない（juce_WeakReference.h の注記）。
//     get() は SharedPointer::owner（plain pointer）を読み、破棄側の clear() は
//     同じ pointer を書く。別スレッドで並行すると data race であり、get() が
//     非 null を返した直後に破棄されると use-after-free になる。
//
//   方式:
//     owner は独立した shared state（本クラス）を shared_ptr で保持し、
//     callback は owner ではなくこの state を値で保持する。owner へのアクセスは
//     withOwner() の中だけで行い、破棄側は detach() で
//       (1) 以後の withOwner() をすべて no-op にし、
//       (2) 実行中の withOwner() が完了するまで待つ
//     ことができる。したがって「callback 実行」と「owner 破棄」は排他される。
//
//   契約:
//     - attach() は owner の構築完了後（コンストラクタ本体）に 1 回だけ呼ぶ。
//     - detach() は owner のデストラクタ本体の先頭で呼ぶ。以後 owner のメンバへ
//       触れる callback は存在しない。
//     - withOwner() の fn は owner のメンバを触ってよいが、fn の中で owner を
//       同期的に破棄してはならない（detach が自分自身の完了を待ってしまう）。
//     - withOwner() は再入可能（fn 実行中は mutex を保持しない）。
//     - shared state 自体は shared_ptr で callback が保持するため、owner 破棄後も
//       安全に破棄される。
//
//   これは raw pointer への置き換えではない。owner の寿命を保証する独立した
//   shared state と、in-flight カウンタによる lease である。

#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <utility>

namespace convo
{

template <typename Owner>
class OwnerLease
{
public:
    using Ptr = std::shared_ptr<OwnerLease>;

    static Ptr create()
    {
        return std::make_shared<OwnerLease>();
    }

    OwnerLease() = default;
    OwnerLease (const OwnerLease&) = delete;
    OwnerLease& operator= (const OwnerLease&) = delete;

    void attach (Owner* owner) noexcept
    {
        const std::lock_guard<std::mutex> lock (mutex_);
        owner_ = owner;
    }

    // 以後の withOwner() を no-op にし、実行中の withOwner() の完了を待つ。
    // 何度呼んでも安全（2 回目以降は in-flight が 0 なので即座に返る）。
    void detach() noexcept
    {
        std::unique_lock<std::mutex> lock (mutex_);
        owner_ = nullptr;
        drained_.wait (lock, [this] { return inFlight_ == 0; });
    }

    [[nodiscard]] bool attached() const noexcept
    {
        const std::lock_guard<std::mutex> lock (mutex_);
        return owner_ != nullptr;
    }

    // owner が attach されている間だけ fn(owner) を実行する。
    // 戻り値: true = fn を実行した / false = detach 済みで実行していない。
    // fn の実行中は detach() がブロックする（owner は必ず生存している）。
    template <typename Fn>
    bool withOwner (Fn&& fn)
    {
        Owner* owner = nullptr;
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            if (owner_ == nullptr)
                return false;
            owner = owner_;
            ++inFlight_;
        }

        struct InFlightGuard
        {
            OwnerLease* self;
            ~InFlightGuard() { self->release(); }
        } guard { this };

        fn (*owner);
        return true;
    }

    // 観測専用（テスト）。状態機械の判断には使わない。
    [[nodiscard]] std::size_t inFlightForTest() const noexcept
    {
        const std::lock_guard<std::mutex> lock (mutex_);
        return inFlight_;
    }

private:
    void release() noexcept
    {
        bool drained = false;
        {
            const std::lock_guard<std::mutex> lock (mutex_);
            if (inFlight_ > 0)
                --inFlight_;
            drained = (inFlight_ == 0);
        }
        if (drained)
            drained_.notify_all();
    }

    mutable std::mutex mutex_;
    std::condition_variable drained_;
    Owner* owner_ = nullptr;
    std::size_t inFlight_ = 0;
};

} // namespace convo
