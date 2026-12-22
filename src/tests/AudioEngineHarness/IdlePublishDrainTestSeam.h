// IdlePublishDrainTestSeam.h
// PRIVATE test-only seam for PR-2 drain-gate interleaving tests.
// Compiled only into targets that define CONVOPEQ_ENABLE_TEST_HOOKS=1.
// memory_order: hook slot は set 側 release → invoke 側 consume acquire の HB 対。
//   Gate 保持中のテストスレッド（または同一 Engine 再入）からのみ呼ばれる
//   test-only seam（PR2_M §6.3 / PR2_N T04-14）。
#pragma once

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS

#include <atomic>
#include <cstddef>
#include "audioengine/AtomicAccess.h"

namespace convo
{
struct IdlePublishDrainTestSeam
{
    using HookFn = void (*)(void*);

    static void set(HookFn fn, void* ctx) noexcept
    {
        publishAtomic(ctxSlot(), ctx, std::memory_order_release);
        publishAtomic(fnSlot(), fn, std::memory_order_release);
    }

    static void clear() noexcept
    {
        publishAtomic(ctxSlot(), static_cast<void*>(nullptr), std::memory_order_release);
        publishAtomic(fnSlot(), static_cast<HookFn>(nullptr), std::memory_order_release);
    }

    static void invoke() noexcept
    {
        const auto fn = consumeAtomic(fnSlot(), std::memory_order_acquire);
        if (fn != nullptr)
            fn(consumeAtomic(ctxSlot(), std::memory_order_acquire));
    }

private:
    static std::atomic<HookFn>& fnSlot() noexcept
    {
        static std::atomic<HookFn> slot { nullptr };
        return slot;
    }

    static std::atomic<void*>& ctxSlot() noexcept
    {
        static std::atomic<void*> slot { nullptr };
        return slot;
    }
};
} // namespace convo

#endif // CONVOPEQ_ENABLE_TEST_HOOKS
