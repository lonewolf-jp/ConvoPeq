#pragma once

// ★ P0-7 (C-09): UI 通知の lost update を防ぐ状態機械。
//
//   旧実装は「pending 中に到着した新しい値」を捨てていた:
//     total1 で通知を予約 → pending=true → total2 発生 → 2 回目は pending を理由に
//     return → total1 の lambda が実行 → pending=false → total2 は通知されない。
//
//   本クラスは最新値と予約を 1 つの状態機械として扱う。すべての操作を seq_cst に
//   することで、[atomics.order]/4 の single total order S により
//   「producer が latest を書いて pending を読み、consumer が pending を書いて
//   古い latest を読む」という store-buffering 実行を禁止する。
//
//   予約は bool ではなく ticket（uint64）で識別する。
//     - request() は予約を獲得したときだけ 0 以外の ticket を返す。
//     - cancelPending(ticket) は「自分が獲得した予約」だけを解放する。
//       他者の予約を誤って解放しない（旧 bool 版はこれができなかった）。
//       解放後に未通知の更新が残っていれば、新しい ticket を獲得して返す。
//     - complete() は予約を解放し、最新値が未通知なら true を返す。
//
//   不変条件:
//     - 未通知の latest がある限り、pending（予約）または明示的な終端
//       （abandonNotifications）が存在する。
//     - pending が立ったまま consumer が存在しない状態を残さない。
//
// ★ C-09 残存課題 (WeakReference のスレッド安全性):
//   JUCE の WeakReference はスレッドセーフではない（juce_WeakReference.h の注記:
//   "WeakReference is not designed to be thread-safe"）。get() による owner 読み出しと
//   owner 破棄時の clearPointer() が別スレッドで並行すると同期保証が無い。
//   したがって「lambda が owner を触る」構造を廃止する。callback は owner ではなく
//   LatencyUiState を shared_ptr で保持し、owner へは state の mutex 越しにだけ触る。
//   破棄側は detachOwner() で owner を外し、実行中の callback の終了を待つ。

#include "audioengine/AtomicAccess.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>

namespace convo
{

class LatencyDisplayNotifier
{
public:
    using Hook = void (*) (void*);
    using Ticket = std::uint64_t;
    static constexpr Ticket kNoTicket = 0;

    // producer 側。0 以外 = 呼出し側が consumer を 1 つ予約する必要がある。
    // 0 = 既に予約済み（その consumer が最新値を拾う）か、通知不要。
    [[nodiscard]] Ticket request (int total) noexcept
    {
        convo::publishAtomic (latest_, total, std::memory_order_seq_cst); // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention

        if (total == lastNotified_.load (std::memory_order_relaxed))
            return kNoTicket;

        const Ticket next = nextTicket_.fetch_add (1, std::memory_order_relaxed) + 1;
        Ticket expected = kNoTicket;
        if (! convo::compareExchangeAtomic (pending_, expected, next,
                                            std::memory_order_seq_cst, // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention
                                            std::memory_order_seq_cst)) // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention
            return kNoTicket;   // 他者が予約済み

        return next;
    }

    // callAsync の予約に失敗したときに、自分が獲得した予約を解放する。
    //
    // ★ 単純な pending=false では 2 つの問題が残る:
    //   (a) A 予約成功 → A の callAsync 失敗 → B が total2 を書いて予約失敗 →
    //       A が pending=false → total2 を拾う consumer が存在しない（lost update）。
    //   (b) 他者が獲得した予約を誤って解放する。
    //   ticket を照合して自分の予約だけを解放し、未通知が残っていれば
    //   新しい ticket を獲得して返す。
    //
    // 戻り値: 0 以外 = 未通知の更新が残っており、呼出し側が consumer を再予約すること。
    //         0 = 未通知の更新は無い、他者が予約責任を持つ、または自分の予約ではない。
    [[nodiscard]] Ticket cancelPending (Ticket ticket) noexcept
    {
        if (ticket == kNoTicket)
            return kNoTicket;

        Ticket expected = ticket;
        if (! convo::compareExchangeAtomic (pending_, expected, kNoTicket,
                                            std::memory_order_seq_cst, // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention
                                            std::memory_order_seq_cst)) // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention
            return kNoTicket;   // 自分の予約ではない（complete 済み / 他者が解放済み）

        if (convo::consumeAtomic (latest_, std::memory_order_seq_cst) // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention
            == lastNotified_.load (std::memory_order_relaxed))
            return kNoTicket;   // 未通知の更新は無い

        const Ticket next = nextTicket_.fetch_add (1, std::memory_order_relaxed) + 1;
        expected = kNoTicket;
        if (! convo::compareExchangeAtomic (pending_, expected, next,
                                            std::memory_order_seq_cst, // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention
                                            std::memory_order_seq_cst)) // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention
            return kNoTicket;   // 他者が先に予約した

        return next;
    }

    // 明示的な終端状態。MessageManager が受け付けない（終了中）ときに、
    // 「未通知の latest が残ったまま pending も consumer も無い」状態を残さないため、
    // latest を通知済みとして畳む。以後の request は改めて予約を試みる。
    void abandonNotifications() noexcept
    {
        const int latest = convo::consumeAtomic (latest_, std::memory_order_seq_cst); // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention
        convo::publishAtomic (lastNotified_, latest, std::memory_order_seq_cst); // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention
        convo::publishAtomic (pending_, kNoTicket, std::memory_order_seq_cst); // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention
    }

    // consumer 側（Message thread）。true = UI へ変更通知を送るべき。
    // beforeRelease: pending 解放の直前、afterRelease: 直後で呼ばれる
    // （テストが更新を差し込むための seam。製品は nullptr）。
    //
    // ★ 予約の解放は無条件に行う。lambda がキューに登録された時点で、
    //   同じ producer の cancelPending は走らない（callAsync が true を返したら
    //   cancel しない契約）。したがって「キュー済み callback と cancel の共倒れ」は
    //   起こらない。他者の予約を解放しても、その callback は登録済みなので
    //   二重通知にはならない（lastNotified で抑制される）。
    [[nodiscard]] bool complete (Hook beforeRelease = nullptr,
                                 Hook afterRelease = nullptr,
                                 void* hookContext = nullptr) noexcept
    {
        const int latest = convo::consumeAtomic (latest_, std::memory_order_seq_cst); // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention
        bool changed = false;

        if (latest != lastNotified_.load (std::memory_order_relaxed))
        {
            lastNotified_.store (latest, std::memory_order_relaxed);
            changed = true;
        }

        if (beforeRelease != nullptr)
            beforeRelease (hookContext);

        convo::publishAtomic (pending_, kNoTicket, std::memory_order_seq_cst); // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention

        if (afterRelease != nullptr)
            afterRelease (hookContext);

        // ★ lost update の窓を閉じる: producer が pending を観測して値を書いた場合、
        //   その書き込みは上の pending 解放より S 順で前なので、この seq_cst load は
        //   必ずその値を観測する。
        const int after = convo::consumeAtomic (latest_, std::memory_order_seq_cst); // NOLINT(forbidden-seq-cst) C-09: single total order S; lost-update prevention
        if (after != latest)
        {
            lastNotified_.store (after, std::memory_order_relaxed);
            changed = true;
        }

        return changed;
    }

    // ★ 観測専用（診断・テスト）。状態機械の判断には使わない。
    //   relaxed のため、別スレッドの complete() 直後は一時的に古い値が見え得る。
    //   「通知済みか」の判断は latest_ と pending_（seq_cst）だけで行う。
    [[nodiscard]] int lastNotified() const noexcept
    {
        return lastNotified_.load (std::memory_order_relaxed);
    }

    [[nodiscard]] bool pending() const noexcept
    {
        return pending_.load (std::memory_order_relaxed) != kNoTicket;
    }

    [[nodiscard]] Ticket pendingTicket() const noexcept
    {
        return pending_.load (std::memory_order_relaxed);
    }

private:
    // ★ lastNotified_ は「同じ値なら予約を省く」ヒント。relaxed でよい理由:
    //   存在する store しか読めないため「未通知の値」を通知済みと誤認しない。
    //   古い値を読んだ場合は予約が 1 回増えるだけで、complete() が
    //   latest_ != lastNotified_ を再確認して no-op に落とす（二重通知なし）。
    //   危険方向の判断は latest_ / pending_ の seq_cst が担う。
    std::atomic<int>    latest_ { -1 };
    std::atomic<int>    lastNotified_ { -1 };
    std::atomic<Ticket> pending_ { kNoTicket };
    std::atomic<Ticket> nextTicket_ { kNoTicket };
};

//==============================================================================
// ★ C-09 残存課題: owner の寿命を callback から切り離す共有状態。
//
//   callback は LatencyUiState を shared_ptr で保持する（owner は保持しない）。
//   owner へのアクセスは mutex 越しのみ。detachOwner() は owner を外し、
//   実行中の callback の完了を待つ（mutex が直列化する）。detachOwner() の後は
//   consumeIfAttached() が false を返し、owner へ触らない。
//
//   契約:
//     - 構築直後に attachOwner(this) を 1 回だけ呼ぶ。
//     - デストラクタの先頭で detachOwner() を呼ぶ。以後 callback は no-op になる。
//     - callback の critical section は atomic 読みと ChangeBroadcaster の
//       非同期通知だけであり短い（detach の待ち時間はその区間のみ）。
//
//   template なのは owner 型をテストから差し替えるため（製品は ConvolverProcessor）。

template <typename Owner>
class LatencyUiState
{
public:
    LatencyUiState() noexcept = default;

    LatencyUiState (const LatencyUiState&) = delete;
    LatencyUiState& operator= (const LatencyUiState&) = delete;

    void attachOwner (Owner* owner) noexcept
    {
        const std::lock_guard<std::mutex> lock (mutex_);
        owner_ = owner;
    }

    void detachOwner() noexcept
    {
        const std::lock_guard<std::mutex> lock (mutex_);
        owner_ = nullptr;
    }

    [[nodiscard]] bool attached() const noexcept
    {
        const std::lock_guard<std::mutex> lock (mutex_);
        return owner_ != nullptr;
    }

    // owner が attach されている間だけ fn(owner, notifier) を実行する。
    // fn の実行中は detachOwner() がブロックするため、owner は必ず生存している。
    template <typename Fn>
    bool consumeIfAttached (Fn&& fn) noexcept
    {
        const std::lock_guard<std::mutex> lock (mutex_);
        if (owner_ == nullptr)
            return false;
        fn (owner_, notifier_);
        return true;
    }

    [[nodiscard]] LatencyDisplayNotifier& notifier() noexcept { return notifier_; }
    [[nodiscard]] const LatencyDisplayNotifier& notifier() const noexcept { return notifier_; }

    [[nodiscard]] int lastNotified() const noexcept { return notifier_.lastNotified(); }
    [[nodiscard]] bool pending() const noexcept { return notifier_.pending(); }

private:
    mutable std::mutex mutex_;
    Owner* owner_ = nullptr;
    LatencyDisplayNotifier notifier_;
};

} // namespace convo
