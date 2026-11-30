#pragma once

#include <cstdint>

//==============================================================================
// IReaderEpochProvider.h — Reader management + Epoch query abstract interface.
//
// [work21 Phase-D] Separated from IEpochProvider to prevent RCUReader from
// accessing retire/publish operations. This is the minimal interface needed
// by reader-side consumers (RCUReader, ObservedRuntime).
//
// Consumers in src/core/ depend only on this interface, not on EpochDomain
// or ISRRetireRouter directly.
//==============================================================================

namespace convo {

class IReaderEpochProvider
{
public:
    virtual ~IReaderEpochProvider() = default;

    // ── Reader slot management ──

    /** Allocate a new reader slot. Returns slot index or -1 on failure. */
    virtual int registerReaderThread() noexcept = 0;

    // ★ 計測 (2026-11-10 Owner 承認): 登録元を識別するタグ付き登録。
    //   既定は無タグ版へ委譲する（既存呼出しの挙動は変わらない）。
    virtual int registerReaderThreadWithTag(const char* /*tag*/) noexcept
    {
        return registerReaderThread();
    }

    /** ★ Phase 4A (v3.2.2 §16.6): 事前解決済みのタグ ID で Reader を登録する。

     *  RT 可（文字列・ハッシュ・テーブルを触らない）。
     *  既定は無タグ登録へ委譲する（ID 未対応の Provider は安全側でタグなし）。
     */
    virtual int registerReaderThreadWithTagId(std::uint32_t /*tagId*/) noexcept
    {
        return registerReaderThread();
    }

    /** ★ Phase 4A (v3.2.2 §16.8.8): 呼出し元が現在所有している slot のタグを更新する。

     *  RT 可。認可（tagOwnerThreadId と呼出し元の一致、slot が inactive でないこと）は
     *  Provider が判定する。既定は no-op（ID 未対応の Provider はタグ更新を無視する）。
     */
    virtual void setReaderSlotOwnerTag(int /*readerIndex*/, std::uint32_t /*tagId*/) noexcept {}

    /** Try to reserve a specific reader slot. Returns true if successful.
     *
     *  V-11: this path refuses once reader registration has been closed, which is
     *  correct for a *new* reader. A thread that already owns a slot must use
     *  reacquireReaderSlot() instead; otherwise it loses EBR protection and can
     *  observe a reclaimed object.
     */
    virtual bool reserveReaderThread(int readerIndex) noexcept = 0;

    /** V-11: re-acquire a reader slot that the calling thread already owns.
     *
     *  Contract:
     *   - succeeds only when readerIndex is a slot whose recorded owner is the
     *     calling thread (ownership is checked by the provider, not the caller);
     *   - succeeds after closeReaderRegistration(), i.e. it restores protection for
     *     an already registered reader without admitting a new one;
     *   - never creates a new registration (registrationClosed_ still governs
     *     registerReaderThread() and reserveReaderThread());
     *   - does not clear quarantine state; a quarantined-idle slot that is
     *     re-acquired must still be counted while its depth > 0 (see
     *     EpochDomain::getMinReaderEpoch).
     *
     *  Reservation is NOT protection: a re-acquired slot sits in the RESERVED state,
     *  which getMinReaderEpoch() ignores (it has no reader epoch yet). The caller must
     *  follow a successful re-acquire with enterReader() before dereferencing anything
     *  published. RCUReader::acquireThreadSlot() does exactly that in the same call.
     *  The reservation is single-shot: a second re-acquire without an intervening
     *  enter/exit is refused, so a forgotten enter can never be mistaken for a live
     *  read window.
     *
     *  Default implementation refuses, so providers that do not track slot
     *  ownership remain fail-closed.
     */
    virtual bool reacquireReaderSlot(int /*readerIndex*/) noexcept { return false; }

    /** Enter reader protection for the given slot. Audio-thread safe. */
    virtual void enterReader(int readerIndex) noexcept = 0;

    /** Exit reader protection for the given slot. Audio-thread safe. */
    virtual void exitReader(int readerIndex) noexcept = 0;

    // ── Epoch queries ──

    /** Get the current global epoch. */
    virtual uint64_t currentEpoch() const noexcept = 0;

    /** Conservative reader activity count.

     *  Number of slots with non-zero depth plus the readers whose exitReader() is still
     *  running (they have already decremented depth but still touch provider state).
     *  This is NOT the number of readers: a reader that is exiting can be counted twice.
     *  Use it only for quiescence decisions (zero or not).
     *
     *  A zero value alone does NOT establish quiescence. A slot that is reserved but not
     *  yet entered has depth 0 and is not counted here, yet it can still enter afterwards.
     *  Callers must (a) exclude new admissions for the interval they care about, and
     *  (b) require the in-flight admission count (admission gate) and the
     *  reserved-but-not-entered slot count to be zero as well. AudioEngine's
     *  readerActivityZeroNonRt() and the shutdown drain exclusion implement exactly this;
     *  a bare activeReaderCount() == 0 must not be used to authorise a release.
     */
    virtual uint32_t activeReaderCount() const noexcept = 0;

    /** Depth-only count of reader slots (excludes readers still in exitReader()).
     *  Use this for slot-occupancy telemetry. Quiescence must use activeReaderCount().
     *  Default implementation is the conservative activity count (fail-safe for
     *  providers that do not separate the two).
     */
    virtual uint32_t activeDepthReaderCount() const noexcept { return activeReaderCount(); }

    /** Maximum number of reader slots available. */
    virtual int readerCapacity() const noexcept = 0;

    /** Minimum epoch among all active readers. Used for safe-reclaim determination. */
    virtual uint64_t getMinReaderEpoch() const noexcept = 0;
};

} // namespace convo
