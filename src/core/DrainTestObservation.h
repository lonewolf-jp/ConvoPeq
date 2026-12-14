#pragma once

// ★ WORK113 DQ-V2 v2 (2026-11-19 Owner 承認): テスト専用の破棄観測。
//
//   CONVOPEQ_ENABLE_DRAIN_TEST_FACTORY を定義するテストターゲットだけが include する。
//   製品ビルドでは include 自体が #if の内側にあるため、このヘッダは読まれない。
//
//   観測対象は「DSPCore の破棄が再試行されたか」である。ポインタの値は照合にだけ使い、
//   解放後の値を識別子として保存しない。識別子は setTarget() が発行する単調増加 ID で、
//   テストはその ID と計数だけを読む。
//
//   観測点は destroyDSPCoreNodeRetryable() の
//     - 入口（attempts）
//     - Deferred を返す直前（deferredAttempts）
//     - 破棄完了から aligned_free の直前（destroyedAttempts / released）
//     - aligned_free から戻った直後（freeCompleted / freeCompletedId） … ★ Issue #317
//   である。どの呼び出しも有効なポインタで行われる（解放後に触らない）。
//
//   ★ Issue #317 (2026-12-15): 同期と ID 対応
//     - target pointer / targetId の対応とカウンタの更新は同一 mutex で直列化する。
//     - noteReleaseImminent(p) は「一致した対象の ID」を返す。一致しなければ 0 を返し
//       状態を変更しない。呼び出し側は aligned_free の後に、その ID だけで
//       noteFreeCompleted(id) を呼ぶ（解放後のポインタは参照しない）。
//     - noteFreeCompleted(id) は id != 0 かつ id == targetId のときだけ完了を記録する。
//     - テストは個別フィールドを直接読まず snapshot() を使う（一括読み出し）。
//     - mutex 取得の例外は noexcept の外へ出さず observationFailures に記録して
//       観測失敗を明示する（成功扱いにしない）。
//     - freeCompleted は convo::aligned_free の呼び出しが戻ったことを意味する。
//       OS による物理ページ返却の完了を意味しない。

#include <atomic>
#include <cstdint>
#include <mutex>

#include "audioengine/AtomicAccess.h"

namespace convo::testobs
{

struct RetryableDestroyLog
{
    // 照合に使うポインタ。clearTarget() で必ず nullptr に戻す。
    std::atomic<const void*> target { nullptr };
    // setTarget() が発行する識別子（0 = 未設定）。ポインタ値の再利用に依存しない。
    std::atomic<std::uint64_t> targetId { 0 };
    std::atomic<std::uint32_t> attempts { 0 };          // 入口の呼び出し回数
    std::atomic<std::uint32_t> deferredAttempts { 0 };  // Deferred で戻った回数
    std::atomic<std::uint32_t> destroyedAttempts { 0 }; // Destroyed で戻った回数
    std::atomic<bool> released { false };               // 解放経路に到達した（解放直前）
    std::atomic<bool> freeCompleted { false };          // aligned_free から戻った
    std::atomic<std::uint64_t> freeCompletedId { 0 };   // freeCompleted の対象 ID
    std::atomic<std::uint64_t> observationFailures { 0 }; // 観測失敗（mutex 例外等）
    std::mutex mutex;                                   // テスト専用: 上記の対応を直列化
};

inline RetryableDestroyLog& log() noexcept
{
    static RetryableDestroyLog l;
    return l;
}

// 識別子の発行元（単調増加・プロセス寿命）。
inline std::atomic<std::uint64_t>& nextTargetId() noexcept
{
    static std::atomic<std::uint64_t> n { 1 };
    return n;
}

inline void noteObservationFailure() noexcept
{
    (void) convo::fetchAddAtomic (log().observationFailures, std::uint64_t{1},
                                  std::memory_order_acq_rel);
}

// 観測対象を設定し、計数を 0 に戻す。戻り値はこの対象の識別子（失敗時 0）。
inline std::uint64_t setTarget (const void* p) noexcept
{
    auto& l = log();
    try
    {
        const std::uint64_t id =
            convo::fetchAddAtomic (nextTargetId(), std::uint64_t{1}, std::memory_order_acq_rel) + 1;
        std::unique_lock<std::mutex> lock (l.mutex);
        convo::publishAtomic (l.attempts, std::uint32_t{0}, std::memory_order_relaxed);
        convo::publishAtomic (l.deferredAttempts, std::uint32_t{0}, std::memory_order_relaxed);
        convo::publishAtomic (l.destroyedAttempts, std::uint32_t{0}, std::memory_order_relaxed);
        convo::publishAtomic (l.released, false, std::memory_order_relaxed);
        convo::publishAtomic (l.freeCompleted, false, std::memory_order_relaxed);
        convo::publishAtomic (l.freeCompletedId, std::uint64_t{0}, std::memory_order_relaxed);
        convo::publishAtomic (l.targetId, id, std::memory_order_release);
        convo::publishAtomic (l.target, p, std::memory_order_release);
        return id;
    }
    catch (...)
    {
        noteObservationFailure();
        return 0;
    }
}

// 観測対象を解除する。ポインタを保持し続けない（解放・アドレス再利用の前に必ず呼ぶ）。
inline void clearTarget() noexcept
{
    auto& l = log();
    try
    {
        std::unique_lock<std::mutex> lock (l.mutex);
        convo::publishAtomic (l.target, static_cast<const void*>(nullptr), std::memory_order_release);
        convo::publishAtomic (l.targetId, std::uint64_t{0}, std::memory_order_release);
    }
    catch (...)
    {
        noteObservationFailure();
    }
}

inline bool hasTarget() noexcept
{
    auto& l = log();
    try
    {
        std::unique_lock<std::mutex> lock (l.mutex);
        return convo::consumeAtomic (l.target, std::memory_order_acquire) != nullptr;
    }
    catch (...)
    {
        noteObservationFailure();
        return false;
    }
}

inline std::uint64_t currentTargetId() noexcept
{
    auto& l = log();
    try
    {
        std::unique_lock<std::mutex> lock (l.mutex);
        return convo::consumeAtomic (l.targetId, std::memory_order_acquire);
    }
    catch (...)
    {
        noteObservationFailure();
        return 0;
    }
}

inline void noteEntry (const void* p) noexcept
{
    auto& l = log();
    try
    {
        std::unique_lock<std::mutex> lock (l.mutex);
        if (convo::consumeAtomic (l.target, std::memory_order_acquire) == p && p != nullptr)
            (void) convo::fetchAddAtomic (l.attempts, std::uint32_t{1}, std::memory_order_acq_rel);
    }
    catch (...)
    {
        noteObservationFailure();
    }
}

inline void noteDeferred (const void* p) noexcept
{
    auto& l = log();
    try
    {
        std::unique_lock<std::mutex> lock (l.mutex);
        if (convo::consumeAtomic (l.target, std::memory_order_acquire) == p && p != nullptr)
            (void) convo::fetchAddAtomic (l.deferredAttempts, std::uint32_t{1},
                                          std::memory_order_acq_rel);
    }
    catch (...)
    {
        noteObservationFailure();
    }
}

inline void noteDestroyed (const void* p) noexcept
{
    auto& l = log();
    try
    {
        std::unique_lock<std::mutex> lock (l.mutex);
        if (convo::consumeAtomic (l.target, std::memory_order_acquire) == p && p != nullptr)
            (void) convo::fetchAddAtomic (l.destroyedAttempts, std::uint32_t{1},
                                          std::memory_order_acq_rel);
    }
    catch (...)
    {
        noteObservationFailure();
    }
}

// 解放経路に到達したことの記録。aligned_free の直前に呼ぶ（ポインタはまだ有効）。
// 一致した場合のみ、その対象の ID を返し target を外す。
// 不一致（対象外・target 未設定）の場合は 0 を返し、状態を変更しない。
inline std::uint64_t noteReleaseImminent (const void* p) noexcept
{
    auto& l = log();
    try
    {
        std::unique_lock<std::mutex> lock (l.mutex);
        if (p == nullptr)
            return 0;
        if (convo::consumeAtomic (l.target, std::memory_order_acquire) != p)
            return 0;

        const std::uint64_t id = convo::consumeAtomic (l.targetId, std::memory_order_acquire);
        convo::publishAtomic (l.target, static_cast<const void*>(nullptr), std::memory_order_release);
        convo::publishAtomic (l.released, true, std::memory_order_release);
        return id;
    }
    catch (...)
    {
        noteObservationFailure();
        return 0;
    }
}

// aligned_free から戻った後の完了記録。解放後のポインタは参照しない（ID のみ）。
// id != 0 かつ id == targetId のときだけ記録する。
inline void noteFreeCompleted (std::uint64_t id) noexcept
{
    if (id == 0)
        return;
    auto& l = log();
    try
    {
        std::unique_lock<std::mutex> lock (l.mutex);
        if (convo::consumeAtomic (l.targetId, std::memory_order_acquire) != id)
            return;
        convo::publishAtomic (l.freeCompletedId, id, std::memory_order_release);
        convo::publishAtomic (l.freeCompleted, true, std::memory_order_release);
    }
    catch (...)
    {
        noteObservationFailure();
    }
}

// テスト用の一括スナップショット。個別フィールドを直接読まず本関数の結果を使う。
struct Snapshot
{
    std::uint64_t targetId = 0;
    std::uint32_t attempts = 0;
    std::uint32_t deferredAttempts = 0;
    std::uint32_t destroyedAttempts = 0;
    bool released = false;
    bool freeCompleted = false;
    std::uint64_t freeCompletedId = 0;
    std::uint64_t observationFailures = 0;
};

inline Snapshot snapshot() noexcept
{
    Snapshot s {};
    auto& l = log();
    try
    {
        std::unique_lock<std::mutex> lock (l.mutex);
        s.targetId = convo::consumeAtomic (l.targetId, std::memory_order_acquire);
        s.attempts = convo::consumeAtomic (l.attempts, std::memory_order_acquire);
        s.deferredAttempts = convo::consumeAtomic (l.deferredAttempts, std::memory_order_acquire);
        s.destroyedAttempts = convo::consumeAtomic (l.destroyedAttempts, std::memory_order_acquire);
        s.released = convo::consumeAtomic (l.released, std::memory_order_acquire);
        s.freeCompleted = convo::consumeAtomic (l.freeCompleted, std::memory_order_acquire);
        s.freeCompletedId = convo::consumeAtomic (l.freeCompletedId, std::memory_order_acquire);
        s.observationFailures = convo::consumeAtomic (l.observationFailures, std::memory_order_acquire);
    }
    catch (...)
    {
        noteObservationFailure();
        s.observationFailures = convo::consumeAtomic (l.observationFailures, std::memory_order_acquire);
    }
    return s;
}

} // namespace convo::testobs
