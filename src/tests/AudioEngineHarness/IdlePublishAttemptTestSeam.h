// IdlePublishAttemptTestSeam.h
// PRIVATE test-only seams for PR-2 IdlePublishAttemptTable interleaving tests.
// Compiled only into targets that define CONVOPEQ_ENABLE_TEST_HOOKS=1.
// AudioEngine のクラスレイアウトには一切追加しない（関数ローカル atomic のみ）。
// memory_order: テストスレッド間の設定可視化のため setter は release、取得側は
//   acquire（take 系は acq_rel exchange）。RT スレッドからは触れない test-only slot
//   （order-2 §2 の決定論的 barrier / PR2_I §4 のテスト専用注入）。
#pragma once

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS

#include <atomic>
#include <cstdint>
#include "audioengine/AtomicAccess.h"

class AudioEngine;

namespace convo
{
struct IdlePublishAttemptTestSeam
{
    // afterReserveBeforeIdentity hook: called after tryReserve succeeds and before
    // the post-reserve shutdown recheck / Reader identity check.
    using AfterReserveFn = void (*)(void*, AudioEngine&);

    static void setAfterReserveHook(AfterReserveFn fn, void* ctx) noexcept
    {
        publishAtomic(afterReserveCtxSlot(), ctx, std::memory_order_release);
        publishAtomic(afterReserveFnSlot(), fn, std::memory_order_release);
    }

    static void clearAfterReserveHook() noexcept
    {
        publishAtomic(afterReserveCtxSlot(), static_cast<void*>(nullptr), std::memory_order_release);
        publishAtomic(afterReserveFnSlot(), static_cast<AfterReserveFn>(nullptr), std::memory_order_release);
    }

    static void invokeAfterReserveBeforeIdentity(AudioEngine& engine) noexcept
    {
        const auto fn = consumeAtomic(afterReserveFnSlot(), std::memory_order_acquire);
        if (fn != nullptr)
            fn(consumeAtomic(afterReserveCtxSlot(), std::memory_order_acquire), engine);
    }

    // beforeReserve hook: called just before the helper's Gate lock_guard.
    using BeforeReserveFn = void (*)(void*);

    static void setBeforeReserveHook(BeforeReserveFn fn, void* ctx) noexcept
    {
        publishAtomic(beforeReserveCtxSlot(), ctx, std::memory_order_release);
        publishAtomic(beforeReserveFnSlot(), fn, std::memory_order_release);
    }

    static void clearBeforeReserveHook() noexcept
    {
        publishAtomic(beforeReserveCtxSlot(), static_cast<void*>(nullptr), std::memory_order_release);
        publishAtomic(beforeReserveFnSlot(), static_cast<BeforeReserveFn>(nullptr), std::memory_order_release);
    }

    static void invokeBeforeReserve() noexcept
    {
        const auto fn = consumeAtomic(beforeReserveFnSlot(), std::memory_order_acquire);
        if (fn != nullptr)
            fn(consumeAtomic(beforeReserveCtxSlot(), std::memory_order_acquire));
    }

    // Receipt completion barrier hook: invoked before publishReceiptWaiter_.complete(seq)
    // on CoordinatorLoop thread. Test-only deterministic synchronization point (order-2 §2).
    using BeforeReceiptCompleteFn = void (*)(void*, std::uint64_t);

    static void setBeforeReceiptCompleteHook(BeforeReceiptCompleteFn fn, void* ctx) noexcept
    {
        publishAtomic(beforeReceiptCtxSlot(), ctx, std::memory_order_release);
        publishAtomic(beforeReceiptFnSlot(), fn, std::memory_order_release);
    }

    static void clearBeforeReceiptCompleteHook() noexcept
    {
        publishAtomic(beforeReceiptCtxSlot(), static_cast<void*>(nullptr), std::memory_order_release);
        publishAtomic(beforeReceiptFnSlot(), static_cast<BeforeReceiptCompleteFn>(nullptr),
                      std::memory_order_release);
    }

    static void invokeBeforePublishReceiptComplete(std::uint64_t seq) noexcept
    {
        const auto fn = consumeAtomic(beforeReceiptFnSlot(), std::memory_order_acquire);
        if (fn != nullptr)
            fn(consumeAtomic(beforeReceiptCtxSlot(), std::memory_order_acquire), seq);
    }

    // PR-3 / T26: invoked after bindPending succeeds and reservationGuard.commit(),
    // before the immediate timeout-0 Receipt watermark recheck. No engine lock is held.
    using AfterBindBeforeReceiptRecheckFn = void (*)(void*, AudioEngine&, std::uint64_t);

    static void setAfterBindBeforeReceiptRecheckHook(AfterBindBeforeReceiptRecheckFn fn, void* ctx) noexcept
    {
        publishAtomic(afterBindCtxSlot(), ctx, std::memory_order_release);
        publishAtomic(afterBindFnSlot(), fn, std::memory_order_release);
    }

    static void clearAfterBindBeforeReceiptRecheckHook() noexcept
    {
        publishAtomic(afterBindCtxSlot(), static_cast<void*>(nullptr), std::memory_order_release);
        publishAtomic(afterBindFnSlot(), static_cast<AfterBindBeforeReceiptRecheckFn>(nullptr),
                      std::memory_order_release);
    }

    static void invokeAfterBindBeforeReceiptRecheck(AudioEngine& engine, std::uint64_t seq) noexcept
    {
        const auto fn = consumeAtomic(afterBindFnSlot(), std::memory_order_acquire);
        if (fn != nullptr)
            fn(consumeAtomic(afterBindCtxSlot(), std::memory_order_acquire), engine, seq);
    }

    // Forced helper failure paths (T69 exhaustive telemetry coverage; hook builds only).
    static void setForcePinUnavailable(bool on) noexcept
    {
        publishAtomic(forcePinUnavailableSlot(), on, std::memory_order_release);
    }

    static bool takeForcePinUnavailable() noexcept
    {
        return exchangeAtomic(forcePinUnavailableSlot(), false, std::memory_order_acq_rel);
    }

    static void setForceBuildFailed(bool on) noexcept
    {
        publishAtomic(forceBuildFailedSlot(), on, std::memory_order_release);
    }

    static bool takeForceBuildFailed() noexcept
    {
        return exchangeAtomic(forceBuildFailedSlot(), false, std::memory_order_acq_rel);
    }

    static void setForceSequenceConflict(bool on) noexcept
    {
        publishAtomic(forceSequenceConflictSlot(), on, std::memory_order_release);
    }

    static bool takeForceSequenceConflict() noexcept
    {
        return exchangeAtomic(forceSequenceConflictSlot(), false, std::memory_order_acq_rel);
    }

    // Forced TryInsertOutcome injection (-1 = no override).
    static void setForcedPinInsertOutcome(int outcome) noexcept
    {
        publishAtomic(pinInsertOutcomeSlot(), outcome, std::memory_order_release);
    }

    static void clearForcedPinInsertOutcome() noexcept
    {
        publishAtomic(pinInsertOutcomeSlot(), -1, std::memory_order_release);
    }

    static int takeForcedPinInsertOutcome() noexcept
    {
        const int value = consumeAtomic(pinInsertOutcomeSlot(), std::memory_order_acquire);
        if (value >= 0)
            publishAtomic(pinInsertOutcomeSlot(), -1, std::memory_order_release);
        return value;
    }

private:
    static std::atomic<AfterReserveFn>& afterReserveFnSlot() noexcept
    {
        static std::atomic<AfterReserveFn> slot { nullptr };
        return slot;
    }

    static std::atomic<void*>& afterReserveCtxSlot() noexcept
    {
        static std::atomic<void*> slot { nullptr };
        return slot;
    }

    static std::atomic<BeforeReserveFn>& beforeReserveFnSlot() noexcept
    {
        static std::atomic<BeforeReserveFn> slot { nullptr };
        return slot;
    }

    static std::atomic<void*>& beforeReserveCtxSlot() noexcept
    {
        static std::atomic<void*> slot { nullptr };
        return slot;
    }

    static std::atomic<int>& pinInsertOutcomeSlot() noexcept
    {
        static std::atomic<int> slot { -1 };
        return slot;
    }

    static std::atomic<BeforeReceiptCompleteFn>& beforeReceiptFnSlot() noexcept
    {
        static std::atomic<BeforeReceiptCompleteFn> slot { nullptr };
        return slot;
    }

    static std::atomic<void*>& beforeReceiptCtxSlot() noexcept
    {
        static std::atomic<void*> slot { nullptr };
        return slot;
    }

    static std::atomic<AfterBindBeforeReceiptRecheckFn>& afterBindFnSlot() noexcept
    {
        static std::atomic<AfterBindBeforeReceiptRecheckFn> slot { nullptr };
        return slot;
    }

    static std::atomic<void*>& afterBindCtxSlot() noexcept
    {
        static std::atomic<void*> slot { nullptr };
        return slot;
    }

    static std::atomic<bool>& forcePinUnavailableSlot() noexcept
    {
        static std::atomic<bool> slot { false };
        return slot;
    }

    static std::atomic<bool>& forceBuildFailedSlot() noexcept
    {
        static std::atomic<bool> slot { false };
        return slot;
    }

    static std::atomic<bool>& forceSequenceConflictSlot() noexcept
    {
        static std::atomic<bool> slot { false };
        return slot;
    }
};
} // namespace convo

#endif // CONVOPEQ_ENABLE_TEST_HOOKS
