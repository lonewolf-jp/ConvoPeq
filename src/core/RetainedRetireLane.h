#pragma once

// ★ P0-7 (C-09): deferred delete の enqueue 失敗時の所有権保持。
//
//   AudioEngine::enqueueDeferredDeleteNonRtWithResult() は QueueFull / Shutdown の
//   とき false 相当を返し、所有権は呼出し側に残る。呼出し側が戻り値を無視すると
//   ポインタを失う（リーク）か、Reader が使用中でも解放してしまう（UAF）。
//
//   本クラスは「enqueue に失敗したポインタ」を Non-RT の所有物として保持し、
//   次の機会に enqueue を再試行する。ノードは侵入型（ノード自身の next を使う）
//   なので追加のヒープ確保は無く、noexcept 経路から安全に使える。
//
//   契約:
//     - offer() が true を返した場合、所有権は enqueue 先へ移転済み。
//       false を返した場合、所有権は本レーンに残る（呼出し側は触らない）。
//     - flush() は保持中の全ノードの enqueue を再試行する。
//     - releaseAll() は保持中の全ノードを deleter へ渡す（終端専用）。
//       呼出し側が「Reader は停止済み」を保証できる時だけ使う。
//     - すべての操作は Non-RT スレッドから呼ぶ。小さなスピンロックで直列化する。
//     - 同じノードを二重に offer してはならない（呼出し側の所有権契約）。

#include <atomic>
#include <cstddef>
#include <mutex>
#include <utility>

namespace convo
{

class RetainedRetireLaneLock
{
public:
    void lock() noexcept
    {
        while (flag_.test_and_set (std::memory_order_acquire)) // NOLINT(atomic-dot-call) atomic_flag: Non-RT deferred-delete lane; keep test_and_set(acquire)
        {
        }
    }

    void unlock() noexcept
    {
        flag_.clear (std::memory_order_release);
    }

private:
    std::atomic_flag flag_ = ATOMIC_FLAG_INIT; // NOLINT(forbidden-symbol) atomic_flag: Non-RT spinlock; std guarantees lock-free
};

// Node は `Node* laneNext` を持つこと。
template <typename Node>
class RetainedRetireLane
{
public:
    // enqueue(node) -> bool: true = 所有権移転、false = 呼出し側に残る。
    template <typename EnqueueFn>
    bool offer (Node* node, EnqueueFn&& enqueue) noexcept
    {
        if (node == nullptr)
            return true;

        const std::lock_guard<RetainedRetireLaneLock> guard (lock_);

        retryAllLocked (enqueue);

        if (enqueue (node))
            return true;

        node->laneNext = head_;
        head_ = node;
        ++count_;
        return false;
    }

    template <typename EnqueueFn>
    void flush (EnqueueFn&& enqueue) noexcept
    {
        const std::lock_guard<RetainedRetireLaneLock> guard (lock_);
        retryAllLocked (enqueue);
    }

    template <typename DeleterFn>
    void releaseAll (DeleterFn&& deleter) noexcept
    {
        Node* head = nullptr;
        {
            const std::lock_guard<RetainedRetireLaneLock> guard (lock_);
            head = head_;
            head_ = nullptr;
            count_ = 0;
        }

        while (head != nullptr)
        {
            Node* next = head->laneNext;
            head->laneNext = nullptr;
            deleter (head);
            head = next;
        }
    }

    [[nodiscard]] std::size_t size() noexcept
    {
        const std::lock_guard<RetainedRetireLaneLock> guard (lock_);
        return count_;
    }

private:
    template <typename EnqueueFn>
    void retryAllLocked (EnqueueFn&& enqueue) noexcept
    {
        // 保持中のノードを先頭から再試行する。成功したノードはリストから外し、
        // 失敗したノードはその場に残す（順序は問わない）。
        Node** link = &head_;
        while (*link != nullptr)
        {
            Node* node = *link;
            if (enqueue (node))
            {
                *link = node->laneNext;
                node->laneNext = nullptr;
                --count_;
            }
            else
            {
                link = &node->laneNext;
            }
        }
    }

    RetainedRetireLaneLock lock_;
    Node* head_ = nullptr;
    std::size_t count_ = 0;
};

} // namespace convo
