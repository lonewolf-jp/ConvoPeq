// =============================================================================
// ScopedEpochReaderTests.cpp — A-closure (reader safety) regression test.
//
// Defect class (proven by inspection, not by racing):
//   A non-RT reader that loads a published pointer with acquire and dereferences it
//   without holding an EBR reader slot can be preempted between load and dereference.
//   The publisher then unlinks the object, retires it at the current epoch, and a
//   reclaimer observes "no readers" (getMinReaderEpoch() == currentEpoch) and frees
//   the object under the reader -> use-after-free.
//
// Fix under test:
//   convo::ScopedEpochReader registers a reader slot BEFORE the load and keeps it
//   until after the last dereference, so `retireEpoch < minReaderEpoch` cannot hold
//   while the reader is inside. When no slot can be obtained it is fail-closed
//   (active() == false) and callers must not dereference.
//
// Determinism:
//   Single thread, no races. The oracle is "was the deleter called?" only; no
//   production internals and no debug assertions are used as the oracle.
//   T1/T2 include controls proving the object IS reclaimed once the reader exits,
//   so a PASS cannot come from "reclaim never happens".
// =============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

#include "core/EpochDomain.h"
#include "core/ReaderTagCell.h"
#include "core/ScopedEpochReader.h"

using convo::EpochDomain;
using convo::ScopedEpochReader;

namespace
{

struct Counter
{
    int frees = 0;
    int alive = 0;
};

Counter* g_counter = nullptr;

void countingDeleter (void* p) noexcept
{
    if (g_counter != nullptr)
    {
        ++g_counter->frees;
        --g_counter->alive;
    }

    std::free (p);
}

void* allocate()
{
    void* p = std::malloc (64);

    if (p == nullptr)
        throw std::runtime_error ("allocation failed");

    if (g_counter != nullptr)
        ++g_counter->alive;

    return p;
}

// ── T1: reader slot blocks reclamation across the read window ───────────────
bool testT1_readerSlotBlocksReclaim()
{
    EpochDomain domain(convo::RetireDomainId::Unknown);
    Counter counter;
    g_counter = &counter;

    void* object = allocate();
    const std::uint64_t retireEpoch = domain.currentEpoch();

    {
        ScopedEpochReader reader (domain);

        if (! reader.active())
            return false;

        // Retire at the epoch the reader is in, then advance and try to reclaim.
        if (! domain.enqueueRetire (object, countingDeleter, retireEpoch))
            return false;

        domain.publishEpoch();
        domain.tryReclaim();

        if (counter.frees != 0)          // freed while the reader is inside
            return false;
    }

    // Reader gone: the same reclaim must now free it (control).
    domain.publishEpoch();
    domain.tryReclaim();
    g_counter = nullptr;

    return counter.frees == 1 && counter.alive == 0;
}

// ── T2: nested readers keep the barrier until the outermost exit ────────────
bool testT2_nestedReadersKeepBarrier()
{
    EpochDomain domain(convo::RetireDomainId::Unknown);
    Counter counter;
    g_counter = &counter;

    void* object = allocate();
    const std::uint64_t retireEpoch = domain.currentEpoch();

    {
        ScopedEpochReader outer (domain);

        if (! outer.active())
            return false;

        {
            ScopedEpochReader inner (domain);

            if (! inner.active())
                return false;

            if (! domain.enqueueRetire (object, countingDeleter, retireEpoch))
                return false;

            domain.publishEpoch();
            domain.tryReclaim();

            if (counter.frees != 0)
                return false;
        }

        // Inner exited, outer still holds the slot: still must not free.
        domain.publishEpoch();
        domain.tryReclaim();

        if (counter.frees != 0)
            return false;
    }

    domain.publishEpoch();
    domain.tryReclaim();
    g_counter = nullptr;

    return counter.frees == 1;
}

// ── T3: no reader -> reclaimed on the first reclaim after publish (control) ─
bool testT3_noReaderReclaimsImmediately()
{
    EpochDomain domain(convo::RetireDomainId::Unknown);
    Counter counter;
    g_counter = &counter;

    void* object = allocate();
    const std::uint64_t retireEpoch = domain.currentEpoch();

    if (! domain.enqueueRetire (object, countingDeleter, retireEpoch))
        return false;

    domain.publishEpoch();
    domain.tryReclaim();
    g_counter = nullptr;

    return counter.frees == 1;
}

// ── T4: fail-closed after reader registration is closed ─────────────────────
bool testT4_failClosedAfterRegistrationClosed()
{
    EpochDomain domain(convo::RetireDomainId::Unknown);
    domain.closeReaderRegistration();

    ScopedEpochReader reader (domain);

    // No slot -> caller must not dereference (fail-closed contract).
    return ! reader.active();
}

//==============================================================================
// ★ Phase 4A (v3.2.2 §16.10): タグ ID 入口と MeasureRecord
//==============================================================================

// 呼出し経路を記録する Fake Provider（既定実装ではなく override が呼ばれることを見る）。
struct RecordingProvider : convo::IReaderEpochProvider
{
    int registerCalls = 0;
    int registerTagCalls = 0;
    int registerIdCalls = 0;
    int tagSetCalls = 0;
    int enterCalls = 0;
    int exitCalls = 0;
    std::uint32_t lastTagId = 0;
    std::uint32_t lastSetTag = 0;
    int lastSetIndex = -1;
    int nextSlot = 0;
    std::uint32_t depth = 0;

    int registerReaderThread() noexcept override
    {
        ++registerCalls;
        return nextSlot++;
    }

    int registerReaderThreadWithTag (const char*) noexcept override
    {
        ++registerTagCalls;
        return nextSlot++;
    }

    int registerReaderThreadWithTagId (std::uint32_t tagId) noexcept override
    {
        ++registerIdCalls;
        lastTagId = tagId;
        return nextSlot++;
    }

    void setReaderSlotOwnerTag (int readerIndex, std::uint32_t tagId) noexcept override
    {
        ++tagSetCalls;
        lastSetIndex = readerIndex;
        lastSetTag = tagId;
    }

    bool reserveReaderThread (int) noexcept override { return false; }
    bool reacquireReaderSlot (int) noexcept override { return false; }

    void enterReader (int) noexcept override
    {
        ++enterCalls;
        ++depth;
    }

    void exitReader (int) noexcept override
    {
        ++exitCalls;
        if (depth > 0)
            --depth;
    }

    std::uint64_t currentEpoch() const noexcept override { return 1; }
    std::uint32_t activeReaderCount() const noexcept override { return depth; }
    int readerCapacity() const noexcept override { return 64; }
    std::uint64_t getMinReaderEpoch() const noexcept override { return 1; }
};

// ── T76: fromTagId は ID 入口だけを通り、タグ設定は depth==1 だけ ──────────
bool testT76_idEntryUsesIdRegistration()
{
    RecordingProvider provider;

    {
        const auto guard = ScopedEpochReader::fromTagId (provider, 42u);

        if (! guard.active())
            return false;

        if (provider.registerIdCalls != 1 || provider.registerTagCalls != 0)
            return false;

        if (provider.lastTagId != 42u)
            return false;

        if (provider.tagSetCalls != 1 || provider.lastSetTag != 42u || provider.lastSetIndex != 0)
            return false;

        // nested はタグを設定しない。
        const auto nested = ScopedEpochReader::fromTagId (provider, 7u);

        if (! nested.active())
            return false;

        if (provider.tagSetCalls != 1)
            return false;
    }

    if (provider.exitCalls == 0)
        return false;

    // 文字列 ctor も同じ ID 経路を通る（registerReaderThreadWithTag を呼ばない）。
    {
        RecordingProvider textProvider;
        const auto guard = ScopedEpochReader (textProvider, "text-entry");

        if (! guard.active())
            return false;

        if (textProvider.registerIdCalls != 1 || textProvider.registerTagCalls != 0)
            return false;

        if (textProvider.lastTagId == 0)
            return false;

        if (guard.tagId() != textProvider.lastTagId)
            return false;
    }

    return true;
}

// ── T77: MeasureRecord は tagId を持ち、タグ文字列を持たない ───────────────
bool testT77_measureRecordUsesTagId()
{
    static_assert (std::is_same_v<decltype (ScopedEpochReader::MeasureRecord::tagId),
                                  std::atomic<std::uint32_t>>,
                   "MeasureRecord::tagId must be atomic uint32");
    static_assert (std::is_same_v<decltype (ScopedEpochReader::MeasureRecord::state),
                                  std::atomic<std::uint8_t>>,
                   "MeasureRecord::state must be atomic uint8");
    static_assert (std::is_same_v<decltype (ScopedEpochReader::MeasureRecord::seq),
                                  std::atomic<std::uint32_t>>,
                   "MeasureRecord::seq must be atomic uint32");

    const std::uint32_t tagId = convo::readerTagTable().resolve ("measure-t77");

    if (tagId == 0u)
        return false;

    const int idx = ScopedEpochReader::claimMeasureId (tagId, 0u, 1u, nullptr);

    if (idx < 0)
        return false;

    ScopedEpochReader::closeMeasure (idx);

    const std::uint32_t recorded = convo::consumeAtomic (
        ScopedEpochReader::measure_[idx].tagId, std::memory_order_acquire);

    return recorded == tagId;
}

// ── T78: HoldWitness のタグは ID の 1 store ────────────────────────────────
bool testT78_holdWitnessUsesTagId()
{
    static_assert (std::is_same_v<decltype (EpochDomain::HoldWitness::tagId),
                                  std::atomic<std::uint32_t>>,
                   "HoldWitness::tagId must be atomic uint32");

    return true;
}

} // namespace

int main()
{
    int failures = 0;

    try
    {
        if (! testT1_readerSlotBlocksReclaim())
        {
            std::fprintf (stderr, "FAIL: T1 reader slot must block reclaim across the read window\n");
            ++failures;
        }
        else
        {
            std::printf ("ScopedEpochReaderTests: T1 PASS (slot blocks reclaim; frees after exit)\n");
        }

        if (! testT2_nestedReadersKeepBarrier())
        {
            std::fprintf (stderr, "FAIL: T2 nested readers must keep the barrier until the outer exit\n");
            ++failures;
        }
        else
        {
            std::printf ("ScopedEpochReaderTests: T2 PASS (nesting keeps barrier)\n");
        }

        if (! testT3_noReaderReclaimsImmediately())
        {
            std::fprintf (stderr, "FAIL: T3 control - without a reader the object must be reclaimed\n");
            ++failures;
        }
        else
        {
            std::printf ("ScopedEpochReaderTests: T3 PASS (control: reclaim happens without a reader)\n");
        }

        if (! testT4_failClosedAfterRegistrationClosed())
        {
            std::fprintf (stderr, "FAIL: T4 closed registration must yield an inactive (fail-closed) guard\n");
            ++failures;
        }
        else
        {
            std::printf ("ScopedEpochReaderTests: T4 PASS (fail-closed after registration close)\n");
        }

        if (! testT76_idEntryUsesIdRegistration())
        {
            std::fprintf (stderr, "FAIL: T76 fromTagId must use only the ID entry and set the tag at depth 1\n");
            ++failures;
        }
        else
        {
            std::printf ("ScopedEpochReaderTests: T76 PASS (ID entry / tag set at depth 1)\n");
        }

        if (! testT77_measureRecordUsesTagId())
        {
            std::fprintf (stderr, "FAIL: T77 MeasureRecord must carry an atomic tagId\n");
            ++failures;
        }
        else
        {
            std::printf ("ScopedEpochReaderTests: T77 PASS (MeasureRecord tagId)\n");
        }

        if (! testT78_holdWitnessUsesTagId())
        {
            std::fprintf (stderr, "FAIL: T78 HoldWitness must carry an atomic tagId\n");
            ++failures;
        }
        else
        {
            std::printf ("ScopedEpochReaderTests: T78 PASS (HoldWitness tagId)\n");
        }
    }
    catch (const std::exception& e)
    {
        std::fprintf (stderr, "ScopedEpochReaderTests: exception: %s\n", e.what());
        return 1;
    }

    if (failures != 0)
    {
        std::fprintf (stderr, "ScopedEpochReaderTests: %d test(s) FAILED\n", failures);
        return 1;
    }

    std::printf ("ScopedEpochReaderTests: PASS (T1/T2/T3/T4/T76/T77/T78)\n");
    return 0;
}
