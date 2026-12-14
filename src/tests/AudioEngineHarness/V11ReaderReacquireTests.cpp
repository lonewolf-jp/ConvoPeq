// V11ReaderReacquireTests.cpp — V-11 P0 regression: reader protection must be
// re-establishable after reader registration is closed, without admitting a new reader.
//
// Bug: EpochDomain::reserveReaderThread() refuses once registrationClosed_ is set, even
// for the thread that already owns the slot. RCUReader::enter() then fails,
// rootEnterSucceeded() is false, no slot contributes to getMinReaderEpoch(), and an
// object retired at the previous epoch is reclaimed while the callback reads it (UAF).
//
// Fix under test: IReaderEpochProvider::reacquireReaderSlot() — ownership-checked
// re-acquisition that works after close and refuses foreign threads / new readers.
//
// Oracle: the real reclaim pair (RetireQuarantineStore::quarantine/drain with
// EpochDomain::isOlder) is driven directly, so "was it freed" is an observation of the
// production deleter being invoked, not an inference.
//
// No new CTest target: these run as sub-tests of the AudioEngineHarness exe.

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <algorithm>

#include "core/EpochDomain.h"
#include "core/RCUReader.h"
#include "audioengine/RetireQuarantineStore.h"

namespace {

constexpr uint64_t kV11ValidMagic = 0xC0FFEE11ULL;
constexpr uint64_t kV11FreedMagic = 0xDEADDEADULL;

int   g_v11DeleterCalls = 0;
void* g_v11LastDeleted  = nullptr;

// ★ Issue #318: v11_14 の計測専用。quarantine drain が実際に payload deleter を
//   呼んだ回数。物理 delete（V11Ledger::freeAll）とは別の観測量である。
std::atomic<long long> g_v11PayloadFrees{0};

void v11TestDeleter(void* p) noexcept
{
    ++g_v11DeleterCalls;
    g_v11LastDeleted = p;
}

void v11ResetCounters() noexcept
{
    g_v11DeleterCalls = 0;
    g_v11LastDeleted  = nullptr;
}

int v11FindActiveSlot(convo::EpochDomain& domain) noexcept
{
    for (int i = 0; i < domain.readerCapacity(); ++i)
    {
        if (domain.getReaderSlotDetail(i).depth > 0)
            return i;
    }
    return -1;
}

// v11_1: baseline re-entry while registration is open.
bool checkV11BaselineReentry()
{
    convo::EpochDomain domain(convo::RetireDomainId::Unknown);
    convo::RCUReader reader(domain);

    bool first = false, second = false;
    { convo::RCUReaderGuard g(reader); first = g.rootEnterSucceeded(); }
    { convo::RCUReaderGuard g(reader); second = g.rootEnterSucceeded(); }

    if (!first || !second)
    {
        std::printf("  v11_1: open reentry enter#1=%d enter#2=%d\n", first ? 1 : 0, second ? 1 : 0);
        return false;
    }
    return true;
}

// v11_2/3/4: after close, protection is re-established and the retired object survives
// until the guard is dropped.
bool checkV11ProtectionAfterClose()
{
    v11ResetCounters();
    convo::EpochDomain domain(convo::RetireDomainId::Unknown);
    convo::isr::RetireQuarantineStore store;
    convo::RCUReader reader(domain);

    { convo::RCUReaderGuard g(reader);
      if (!g.rootEnterSucceeded())
      {
          std::printf("  v11_2: initial enter failed\n");
          return false;
      } }

    domain.closeReaderRegistration();

    static int object = 0;
    void* obj = &object;

    bool enteredAfterClose = false;
    {
        convo::RCUReaderGuard g(reader);
        enteredAfterClose = g.rootEnterSucceeded();
        if (!enteredAfterClose)
        {
            std::printf("  v11_2: enter() refused after close (protection not re-established)\n");
            return false;
        }

        const uint64_t retireEpoch = domain.currentEpoch();
        store.quarantine(obj, v11TestDeleter, retireEpoch,
                         DeletionEntryType::Generic, "v11-harness");
        domain.publishEpoch();                       // new publication advances the epoch

        store.drain(domain.getMinReaderEpoch(), convo::EpochDomain::isOlder, convo::RetireDomainId::Unknown);
        if (g_v11DeleterCalls != 0)
        {
            std::printf("  v11_3: object freed while the guard was held (calls=%d)\n",
                        g_v11DeleterCalls);
            return false;
        }
    }

    store.drain(domain.getMinReaderEpoch(), convo::EpochDomain::isOlder, convo::RetireDomainId::Unknown);
    if (g_v11DeleterCalls != 1 || g_v11LastDeleted != obj)
    {
        std::printf("  v11_4: object not freed after the guard dropped (calls=%d)\n",
                    g_v11DeleterCalls);
        return false;
    }
    return true;
}

// v11_5: a thread that never registered must not obtain a slot after close.
bool checkV11NewThreadStillRefused()
{
    convo::EpochDomain domain(convo::RetireDomainId::Unknown);
    domain.closeReaderRegistration();

    std::atomic<int> outcome{99};
    std::thread t([&]
    {
        convo::RCUReader reader(domain);
        convo::RCUReaderGuard g(reader);
        outcome.store(g.rootEnterSucceeded() ? 1 : 0, std::memory_order_release);
    });
    t.join();

    const int got = outcome.load(std::memory_order_acquire);
    if (got != 0)
    {
        std::printf("  v11_5: new thread obtained a slot after close (enter=%d)\n", got);
        return false;
    }
    return true;
}

// v11_6: ownership — a foreign thread cannot re-acquire the owner's slot.
bool checkV11ForeignReacquireRefused()
{
    convo::EpochDomain domain(convo::RetireDomainId::Unknown);
    convo::RCUReader reader(domain);

    int slot = -1;
    { convo::RCUReaderGuard g(reader);
      if (!g.rootEnterSucceeded())
          return false;
      slot = v11FindActiveSlot(domain); }

    if (slot < 0)
    {
        std::printf("  v11_6: could not identify the held slot\n");
        return false;
    }

    domain.closeReaderRegistration();

    std::atomic<int> foreign{99};
    std::thread t([&] { foreign.store(domain.reacquireReaderSlot(slot) ? 1 : 0,
                                       std::memory_order_release); });
    t.join();

    const int got = foreign.load(std::memory_order_acquire);
    if (got != 0)
    {
        std::printf("  v11_6: foreign thread re-acquired slot %d\n", slot);
        return false;
    }

    if (!domain.reacquireReaderSlot(slot))
    {
        std::printf("  v11_6: owner could not re-acquire slot %d\n", slot);
        return false;
    }
    return true;
}

// ★ PR #310 Task 4 (2026-12-12): magic は atomic。旧実装は素の uint64_t を
//   reader が読み、deleter が同じフィールドへ書いていたため、テスト自身に
//   data race（C++ の UB）があった。deleter は release、reader は acquire。
//   seq は生成後に読み書きしないため持たない。
struct V11Payload
{
    std::atomic<uint64_t> magic{kV11ValidMagic};
};

void v11PayloadDeleter(void* p) noexcept
{
    if (p != nullptr)
    {
        static_cast<V11Payload*>(p)->magic.store(kV11FreedMagic, std::memory_order_release);
        g_v11PayloadFrees.fetch_add(1, std::memory_order_relaxed);
    }
}

// 有限時間の待機。固定 sleep ではなく条件成立を待ち、上限で false を返す。
bool v11WaitFor(const std::atomic<bool>& flag, int timeoutMs = 3000)
{
    const auto deadline = std::chrono::steady_clock::now()
                        + std::chrono::milliseconds(timeoutMs);
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (flag.load(std::memory_order_acquire))
            return true;
        std::this_thread::yield();
    }
    return flag.load(std::memory_order_acquire);
}

// 全 allocation を所有する台帳。物理 free は quarantine の drain 完了後だけ行う。
class V11Ledger
{
public:
    V11Payload* make()
    {
        auto* p = new V11Payload();
        items_.push_back(p);
        ++allocations_;
        return p;
    }

    [[nodiscard]] std::size_t allocations() const noexcept { return allocations_; }
    [[nodiscard]] std::size_t live() const noexcept { return items_.size(); }
    [[nodiscard]] std::size_t freed() const noexcept { return freed_; }

    // ちょうど 1 回ずつ delete する。返り値はこの呼出しで解放した数。
    std::size_t freeAll() noexcept
    {
        std::size_t deleted = 0;
        for (auto* p : items_)
        {
            delete p;
            ++freed_;
            ++deleted;
        }
        items_.clear();
        return deleted;
    }

    // quarantine に entry が残ったまま物理 free すると deleter が UAF する。
    // drain を確認できない場合だけ、意図的に leak して所有権を放棄する。
    void abandon() noexcept { releaseOnDestruct_ = false; }

    ~V11Ledger()
    {
        if (releaseOnDestruct_)
            freeAll();
    }

private:
    std::vector<V11Payload*> items_;
    std::size_t allocations_ = 0;
    std::size_t freed_ = 0;
    bool releaseOnDestruct_ = true;
};

// 早期 return でも「join 済みの reader → quarantine drain → 物理 free」の順を守る。
struct V11QuarantineCleanup
{
    convo::isr::RetireQuarantineStore& store;
    V11Ledger& ledger;
    bool done = false;

    ~V11QuarantineCleanup()
    {
        if (done)
            return;
        store.drainAllUnsafe(convo::RetireDomainId::Unknown);
        const std::size_t remaining = store.residentCount();
        if (remaining != 0)
        {
            ledger.abandon();
            std::fprintf(stderr,
                         "  v11 cleanup: quarantine still holds %zu entries; allocations are not freed\n",
                         remaining);
            return;
        }
        const std::size_t before = ledger.freed();
        ledger.freeAll();
        const std::size_t deleted = ledger.freed() - before;
        if (deleted != 0)
            std::fprintf(stderr,
                         "  v11 cleanup: freed %zu allocations after an early return\n",
                         deleted);
    }
};

struct V11WaveResult
{
    bool ok = false;
    bool readerEntered = false;
    bool readerSawRetired = false;
    bool writerRetired = false;
    bool reclaimedWhileProtected = false;
    bool reclaimedAfterRelease = false;
    bool handshakeTimeout = false;
    long long detections = 0;
    long long validMarkers = 0;
    long long enterFail = 0;
    long long reclaims = 0;
};

// 陽性ウェーブ: 保護の無い reader が P を取得した後、writer が P を retire/reclaim し、
//   reader が FREED marker を観測する。物理 delete はしない（論理 marker のみ）。
V11WaveResult v11RunPositiveWave(convo::EpochDomain& domain,
                                 convo::isr::RetireQuarantineStore& store,
                                 V11Ledger& ledger)
{
    V11WaveResult r;

    // 保護の無い reader: 登録を閉じてから起動する（guard は必ず失敗する）。
    domain.closeReaderRegistration();

    auto* first = ledger.make();
    std::atomic<V11Payload*> world{first};

    std::atomic<V11Payload*> probe{nullptr};
    std::atomic<bool> probeReady{false};
    std::atomic<bool> writerDone{false};
    std::atomic<bool> handshakeTimeout{false};

    std::thread reader([&]
    {
        convo::RCUReader rcu(domain);
        {
            // 登録は閉じているため enter は失敗する。これが「保護なし」の証明である。
            convo::RCUReaderGuard g(rcu);
            if (!g.rootEnterSucceeded())
                ++r.enterFail;
        }

        V11Payload* p = world.load(std::memory_order_acquire);
        probe.store(p, std::memory_order_release);
        probeReady.store(true, std::memory_order_release);

        if (!v11WaitFor(writerDone))
        {
            handshakeTimeout.store(true, std::memory_order_release);
            return;
        }

        if (p != nullptr)
        {
            const uint64_t m1 = p->magic.load(std::memory_order_acquire);
            std::this_thread::yield();
            const uint64_t m2 = p->magic.load(std::memory_order_acquire);
            if (m1 != kV11ValidMagic || m2 != kV11ValidMagic)
                ++r.detections;
            else
                ++r.validMarkers;
        }
    });

    if (!v11WaitFor(probeReady))
        handshakeTimeout.store(true, std::memory_order_release);
    V11Payload* const retired = probe.load(std::memory_order_acquire);
    r.readerEntered = (retired != nullptr);
    r.readerSawRetired = (retired == first);

    auto* second = ledger.make();
    world.store(second, std::memory_order_release);

    if (retired != nullptr)
    {
        const uint64_t retireEpoch = domain.currentEpoch();
        if (store.quarantine(retired, v11PayloadDeleter, retireEpoch,
                             DeletionEntryType::Generic, "v11-positive"))
        {
            r.writerRetired = true;
        }
        domain.publishEpoch();
        const std::size_t before = store.residentCount();
        store.drain(domain.getMinReaderEpoch(), convo::EpochDomain::isOlder,
                    convo::RetireDomainId::Unknown);
        const std::size_t after = store.residentCount();
        r.reclaims = static_cast<long long>(before - after);
    }

    writerDone.store(true, std::memory_order_release);
    reader.join();
    r.handshakeTimeout = handshakeTimeout.load(std::memory_order_acquire);
    world.store(nullptr, std::memory_order_release);

    r.ok = r.readerEntered && r.writerRetired && r.readerSawRetired
        && r.detections >= 1 && r.reclaims >= 1 && r.enterFail >= 1
        && !r.handshakeTimeout;
    return r;
}

// 陰性ウェーブ: reader が guard を保持している間は reclaim されず、VALID を観測する。
//   reader の退出後に同じ drain で reclaim される。
V11WaveResult v11RunNegativeWave(convo::EpochDomain& domain,
                                 convo::isr::RetireQuarantineStore& store,
                                 V11Ledger& ledger)
{
    V11WaveResult r;

    auto* first = ledger.make();
    std::atomic<V11Payload*> world{first};

    std::atomic<V11Payload*> probe{nullptr};
    std::atomic<bool> probeReady{false};
    std::atomic<bool> drained{false};
    std::atomic<bool> readDone{false};
    std::atomic<bool> allowExit{false};
    std::atomic<bool> handshakeTimeout{false};

    std::thread reader([&]
    {
        convo::RCUReader rcu(domain);
        {
            convo::RCUReaderGuard g(rcu);
            if (!g.rootEnterSucceeded())
            {
                ++r.enterFail;
                probeReady.store(true, std::memory_order_release);
                readDone.store(true, std::memory_order_release);
                return;
            }

            V11Payload* p = world.load(std::memory_order_acquire);
            probe.store(p, std::memory_order_release);
            probeReady.store(true, std::memory_order_release);

            if (!v11WaitFor(drained))
            {
                handshakeTimeout.store(true, std::memory_order_release);
                readDone.store(true, std::memory_order_release);
                return;
            }

            if (p != nullptr)
            {
                const uint64_t m1 = p->magic.load(std::memory_order_acquire);
                std::this_thread::yield();
                const uint64_t m2 = p->magic.load(std::memory_order_acquire);
                if (m1 != kV11ValidMagic || m2 != kV11ValidMagic)
                    ++r.detections;
                else
                    ++r.validMarkers;
            }
            readDone.store(true, std::memory_order_release);
            if (!v11WaitFor(allowExit))
                handshakeTimeout.store(true, std::memory_order_release);
        }
    });

    if (!v11WaitFor(probeReady))
        handshakeTimeout.store(true, std::memory_order_release);
    V11Payload* const retired = probe.load(std::memory_order_acquire);
    r.readerEntered = (retired != nullptr);
    r.readerSawRetired = (retired == first);

    auto* second = ledger.make();
    world.store(second, std::memory_order_release);

    if (retired != nullptr)
    {
        const uint64_t retireEpoch = domain.currentEpoch();
        if (store.quarantine(retired, v11PayloadDeleter, retireEpoch,
                             DeletionEntryType::Generic, "v11-negative"))
        {
            r.writerRetired = true;
        }
        domain.publishEpoch();
        const std::size_t before = store.residentCount();
        store.drain(domain.getMinReaderEpoch(), convo::EpochDomain::isOlder,
                    convo::RetireDomainId::Unknown);
        const std::size_t after = store.residentCount();
        r.reclaimedWhileProtected = (after < before);
    }

    drained.store(true, std::memory_order_release);
    if (!v11WaitFor(readDone))
        handshakeTimeout.store(true, std::memory_order_release);
    allowExit.store(true, std::memory_order_release);
    reader.join();
    r.handshakeTimeout = handshakeTimeout.load(std::memory_order_acquire);

    // guard 解放後は同じ drain で回収できる。
    const std::size_t before2 = store.residentCount();
    store.drain(domain.getMinReaderEpoch(), convo::EpochDomain::isOlder,
                convo::RetireDomainId::Unknown);
    const std::size_t after2 = store.residentCount();
    r.reclaimedAfterRelease = (after2 < before2);

    if (retired != nullptr)
        r.reclaims = static_cast<long long>(before2 - after2);

    world.store(nullptr, std::memory_order_release);

    r.ok = r.readerEntered && r.writerRetired && r.readerSawRetired
        && !r.reclaimedWhileProtected && r.reclaimedAfterRelease
        && r.detections == 0 && r.validMarkers >= 1 && r.enterFail == 0
        && !r.handshakeTimeout;
    return r;
}

// v11_7/v11_8: 保護の無い reader は reclaim を観測し、保護された reader は観測しない。
//   順序は handshake で固定する（確率・yield 頼みにしない）。
bool checkV11Concurrency()
{
    convo::EpochDomain domain(convo::RetireDomainId::Unknown);
    convo::isr::RetireQuarantineStore store;
    V11Ledger ledger;
    V11QuarantineCleanup cleanup{store, ledger};

    // ★ 順序: 保護された reader（negative）を先に実行する。登録を閉じるのは
    //   positive の役割であり、閉じた後に新しい reader の slot は取得できない。
    const V11WaveResult negative = v11RunNegativeWave(domain, store, ledger);
    const V11WaveResult positive = v11RunPositiveWave(domain, store, ledger);

    // 残留 entry を全て回収してから、ledger の各 allocation をちょうど 1 回 delete する。
    store.drainAllUnsafe(convo::RetireDomainId::Unknown);
    const std::size_t remaining = store.residentCount();
    const std::size_t allocations = ledger.allocations();
    std::size_t freed = 0;
    if (remaining == 0)
    {
        freed = ledger.freeAll();
        cleanup.done = true;
    }
    else
    {
        ledger.abandon();
    }

    if (!positive.ok)
    {
        std::printf("  v11_7: positive wave failed"
                    " (entered=%d retired=%d sawRetired=%d detections=%lld"
                    " reclaims=%lld enterFail=%lld timeout=%d"
                    " allocations=%zu freed=%zu quarantine=%zu)\n",
                    positive.readerEntered ? 1 : 0,
                    positive.writerRetired ? 1 : 0,
                    positive.readerSawRetired ? 1 : 0,
                    positive.detections, positive.reclaims, positive.enterFail,
                    positive.handshakeTimeout ? 1 : 0,
                    allocations, freed, remaining);
        return false;
    }
    if (!negative.ok)
    {
        std::printf("  v11_8: negative wave failed"
                    " (entered=%d retired=%d sawRetired=%d detections=%lld"
                    " valid=%lld reclaimedWhileProtected=%d reclaimedAfterRelease=%d"
                    " enterFail=%lld timeout=%d allocations=%zu freed=%zu quarantine=%zu)\n",
                    negative.readerEntered ? 1 : 0,
                    negative.writerRetired ? 1 : 0,
                    negative.readerSawRetired ? 1 : 0,
                    negative.detections, negative.validMarkers,
                    negative.reclaimedWhileProtected ? 1 : 0,
                    negative.reclaimedAfterRelease ? 1 : 0,
                    negative.enterFail, negative.handshakeTimeout ? 1 : 0,
                    allocations, freed, remaining);
        return false;
    }

    if (remaining != 0)
    {
        std::printf("  v11_7/v11_8: quarantine still holds %zu entries\n", remaining);
        return false;
    }
    if (freed != allocations || ledger.live() != 0)
    {
        std::printf("  v11_7/v11_8: allocation mismatch (allocations=%zu freed=%zu live=%zu)\n",
                    allocations, freed, ledger.live());
        return false;
    }

    std::printf("  v11_7/v11_8: positive detections=%lld reclaims=%lld,"
                " protected detections=%lld reclaims=%lld,"
                " allocations=%zu freed=%zu\n",
                positive.detections, positive.reclaims,
                negative.detections, negative.reclaims,
                allocations, freed);
    return true;
}

//------------------------------------------------------------------------------
// v11_13: close 後の同一 reader / 同一 owner thread による再取得と、その guard を
//   保持したままの並行 reclaim を、決定的な handshake で検証する。
//------------------------------------------------------------------------------
struct V11ReacquireResult
{
    bool ok = false;
    bool initialEnterOk = false;
    bool reacquireOk = false;
    bool readerHasP = false;
    bool writerClosed = false;
    bool writerRetired = false;
    bool reclaimedWhileProtected = false;
    bool reclaimedAfterRelease = false;
    bool validMarker = false;
    bool detection = false;
    bool markerFreedAfterRelease = false;
    bool identity = false;
    bool handshakeTimeout = false;
    long long reclaims = 0;
    std::size_t allocations = 0;
    std::size_t freed = 0;
    std::size_t quarantineResident = 0;
};

V11ReacquireResult v11RunReacquireAfterClose(
    int timeoutMs = 3000, bool dropCloseSignal = false,
    bool dropFirstRelease = false)
{
    convo::EpochDomain domain(convo::RetireDomainId::Unknown);
    convo::isr::RetireQuarantineStore store;
    V11Ledger ledger;
    V11QuarantineCleanup cleanup{store, ledger};

    V11ReacquireResult r;
    std::atomic<bool> firstReleased{false};
    std::atomic<bool> closeDone{false};
    std::atomic<bool> reacquireHeld{false};
    std::atomic<bool> probeReady{false};
    std::atomic<bool> drained{false};
    std::atomic<bool> readDone{false};
    std::atomic<bool> allowExit{false};
    std::atomic<bool> handshakeTimeout{false};
    std::atomic<V11Payload*> probe{nullptr};

    V11Payload* const first = ledger.make();
    std::atomic<V11Payload*> world{first};

    std::thread reader([&]
    {
        convo::RCUReader rcu(domain);

        // 1〜4: RCUReader を作り、最初の guard で slot を登録して解放する。
        {
            convo::RCUReaderGuard g(rcu);
            if (!g.rootEnterSucceeded())
            {
                firstReleased.store(true, std::memory_order_release);
                readDone.store(true, std::memory_order_release);
                return;
            }
            r.initialEnterOk = true;
        }

        if (dropFirstRelease)
        {
            // timeout 経路の検証: firstReleased を立てず、main の wait を
            // 実際にタイムアウトさせる。main の allowExit で終了する。
            if (!v11WaitFor(allowExit, timeoutMs))
                handshakeTimeout.store(true, std::memory_order_release);
            readDone.store(true, std::memory_order_release);
            return;
        }

        firstReleased.store(true, std::memory_order_release);

        // 5: writer が closeReaderRegistration() を終えるまで待つ。
        if (!v11WaitFor(closeDone, timeoutMs))
        {
            handshakeTimeout.store(true, std::memory_order_release);
            readDone.store(true, std::memory_order_release);
            return;
        }

        // 6〜8: 同じ reader・同じ owner thread で 2 回目の guard を取得する。
        {
            convo::RCUReaderGuard g(rcu);
            if (!g.rootEnterSucceeded())
            {
                r.reacquireOk = false;
                reacquireHeld.store(true, std::memory_order_release);
                readDone.store(true, std::memory_order_release);
                return;
            }
            r.reacquireOk = true;
            reacquireHeld.store(true, std::memory_order_release);

            V11Payload* p = world.load(std::memory_order_acquire);
            probe.store(p, std::memory_order_release);
            r.readerHasP = (p != nullptr);
            probeReady.store(true, std::memory_order_release);

            // 9〜10: writer の quarantine + publish + drain を待つ。
            if (!v11WaitFor(drained, timeoutMs))
            {
                handshakeTimeout.store(true, std::memory_order_release);
                readDone.store(true, std::memory_order_release);
                return;
            }

            if (p != nullptr)
            {
                const uint64_t m1 = p->magic.load(std::memory_order_acquire);
                std::this_thread::yield();
                const uint64_t m2 = p->magic.load(std::memory_order_acquire);
                r.validMarker = (m1 == kV11ValidMagic && m2 == kV11ValidMagic);
                r.detection = (m1 != kV11ValidMagic || m2 != kV11ValidMagic);
            }
            readDone.store(true, std::memory_order_release);

            // 11: writer が guard 解放を観測するまで保持する。
            if (!v11WaitFor(allowExit, timeoutMs))
                handshakeTimeout.store(true, std::memory_order_release);
        }
    });

    // A-2: firstReleased の wait が成功したときだけ initialEnterOk を読む。
    const bool firstReleasedOk = v11WaitFor(firstReleased, timeoutMs);
    if (!firstReleasedOk)
        handshakeTimeout.store(true, std::memory_order_release);

    bool initialEnterOk = false;
    if (firstReleasedOk)
        initialEnterOk = r.initialEnterOk;

    // 5: 最初の guard 解放後に close する。firstReleased を観測できない場合は
    // close の前提が崩れているため、close せずに reader の待機だけ解除する。
    if (initialEnterOk)
        domain.closeReaderRegistration();

    // A-4: dropCloseSignal のときだけ closeDone を立てず、reader の close wait を
    // 実際にタイムアウトさせる。それ以外は必ず解除する。
    if (!initialEnterOk || !dropCloseSignal)
        closeDone.store(true, std::memory_order_release);

    // A-3: reacquireHeld の wait が成功したときだけ reacquireOk を読む。
    bool reacquireOk = false;
    if (initialEnterOk)
    {
        r.writerClosed = true;
        const bool reacquireHeldOk = v11WaitFor(reacquireHeld, timeoutMs);
        if (!reacquireHeldOk)
            handshakeTimeout.store(true, std::memory_order_release);
        if (reacquireHeldOk)
            reacquireOk = r.reacquireOk;

        if (reacquireOk)
        {
            const bool probeReadyOk = v11WaitFor(probeReady, timeoutMs);
            if (!probeReadyOk)
                handshakeTimeout.store(true, std::memory_order_release);

            if (probeReadyOk)
            {
                V11Payload* const retired = probe.load(std::memory_order_acquire);
                if (retired != nullptr)
                {
                    // 8〜10: guard 保持中に quarantine + publish + drain。
                    const uint64_t retireEpoch = domain.currentEpoch();
                    if (store.quarantine(retired, v11PayloadDeleter, retireEpoch,
                                         DeletionEntryType::Generic,
                                         "v11-close-reacquire"))
                    {
                        r.writerRetired = true;
                    }
                    domain.publishEpoch();
                    const std::size_t before = store.residentCount();
                    store.drain(domain.getMinReaderEpoch(), convo::EpochDomain::isOlder,
                                convo::RetireDomainId::Unknown);
                    const std::size_t after = store.residentCount();
                    r.reclaimedWhileProtected = (after < before);
                }
            }
        }
    }

    // A-4: どの待機がタイムアウトしても reader を待機から解放し、join する。
    drained.store(true, std::memory_order_release);
    if (!v11WaitFor(readDone, timeoutMs))
        handshakeTimeout.store(true, std::memory_order_release);
    allowExit.store(true, std::memory_order_release);
    reader.join();

    // join 後は reader が書いた plain field を安全に読める。待機が成立しな
    // かった場合は、main が観測した値（false）で集約する。
    r.initialEnterOk = initialEnterOk;
    r.reacquireOk = reacquireOk;
    r.handshakeTimeout = handshakeTimeout.load(std::memory_order_acquire);

    if (r.initialEnterOk && r.reacquireOk)
    {
        const std::size_t before2 = store.residentCount();
        store.drain(domain.getMinReaderEpoch(), convo::EpochDomain::isOlder,
                    convo::RetireDomainId::Unknown);
        const std::size_t after2 = store.residentCount();
        r.reclaimedAfterRelease = (after2 < before2);
        r.reclaims = static_cast<long long>(before2 - after2);

        V11Payload* const retired = probe.load(std::memory_order_acquire);
        if (retired != nullptr)
            r.markerFreedAfterRelease =
                (retired->magic.load(std::memory_order_acquire) == kV11FreedMagic);
    }

    r.identity = (probe.load(std::memory_order_acquire) == first);
    world.store(nullptr, std::memory_order_release);

    store.drainAllUnsafe(convo::RetireDomainId::Unknown);
    r.quarantineResident = store.residentCount();
    r.allocations = ledger.allocations();
    if (r.quarantineResident == 0)
    {
        r.freed = ledger.freeAll();
        cleanup.done = true;
    }
    else
    {
        ledger.abandon();
        r.freed = ledger.freed();
    }

    r.ok = r.initialEnterOk && r.reacquireOk && r.readerHasP && r.writerClosed
        && r.writerRetired && !r.reclaimedWhileProtected && r.reclaimedAfterRelease
        && r.validMarker && !r.detection && r.markerFreedAfterRelease
        && r.identity && !r.handshakeTimeout
        && r.quarantineResident == 0 && r.freed == r.allocations
        && ledger.live() == 0;
    return r;
}

bool checkV11ReacquireAfterClose()
{
    const V11ReacquireResult r = v11RunReacquireAfterClose();
    if (!r.ok)
    {
        std::printf("  v11_13: close/reacquire reclaim test failed"
                    " (initialEnter=%d reacquire=%d hasP=%d closed=%d retired=%d"
                    " reclaimedWhileProtected=%d reclaimedAfterRelease=%d valid=%d"
                    " detection=%d markerFreed=%d identity=%d timeout=%d"
                    " quarantine=%zu allocations=%zu freed=%zu)\n",
                    r.initialEnterOk ? 1 : 0,
                    r.reacquireOk ? 1 : 0,
                    r.readerHasP ? 1 : 0,
                    r.writerClosed ? 1 : 0,
                    r.writerRetired ? 1 : 0,
                    r.reclaimedWhileProtected ? 1 : 0,
                    r.reclaimedAfterRelease ? 1 : 0,
                    r.validMarker ? 1 : 0,
                    r.detection ? 1 : 0,
                    r.markerFreedAfterRelease ? 1 : 0,
                    r.identity ? 1 : 0,
                    r.handshakeTimeout ? 1 : 0,
                    r.quarantineResident, r.allocations, r.freed);
        return false;
    }

    std::printf("  v11_13: close/reacquire reclaim test: reacquire=ok,"
                " protected reclaims=0, after-release reclaims=%lld,"
                " allocations=%zu freed=%zu, quarantine=0\n",
                r.reclaims, r.allocations, r.freed);
    return true;
}

bool checkV11TimeoutCleanup()
{
    // A-4: 2 つの timeout 経路を実際に発生させる（100 ms）。
    //   first: firstReleased の wait をタイムアウトさせる。
    //   close: reader の closeDone wait をタイムアウトさせる。
    const V11ReacquireResult first =
        v11RunReacquireAfterClose(100, false, true);
    const V11ReacquireResult close =
        v11RunReacquireAfterClose(100, true, false);

    const bool ok = ! first.ok && first.handshakeTimeout
        && first.quarantineResident == 0
        && first.freed == first.allocations
        && ! close.ok && close.handshakeTimeout
        && close.quarantineResident == 0
        && close.freed == close.allocations;

    if (! ok)
    {
        std::printf("  v11_15: timeout cleanup failed"
                    " (first: ok=%d timeout=%d alloc=%zu free=%zu q=%zu;"
                    " close: ok=%d timeout=%d alloc=%zu free=%zu q=%zu)\n",
                    first.ok ? 1 : 0, first.handshakeTimeout ? 1 : 0,
                    first.allocations, first.freed, first.quarantineResident,
                    close.ok ? 1 : 0, close.handshakeTimeout ? 1 : 0,
                    close.allocations, close.freed, close.quarantineResident);
        return false;
    }

    std::printf("  v11_15: timeout cleanup: firstRelease timeout=%d, close timeout=%d,"
                " allocations=%zu freed=%zu, quarantine=0\n",
                first.handshakeTimeout ? 1 : 0,
                close.handshakeTimeout ? 1 : 0,
                first.allocations + close.allocations,
                first.freed + close.freed);
    return true;
}

//------------------------------------------------------------------------------
// v11_14: 従来の反復ストレステスト。決定的 wave とは目的が異なるため、
//   同じ 50,000 回・同じ合格条件（unprotected detections > 0、
//   protected detections == 0、protected enterFail == 0、reclaims > 0）を維持する。
//   Issue #318 では、unprotected の初回観測が bounded wait 内に成立したことも必須条件とする。
//   magic は atomic 化し、payload は ledger で最後に物理解放する。
//------------------------------------------------------------------------------
struct V11StressResult
{
    long long reads = 0;
    long long detections = 0;
    long long enterFail = 0;
    long long reclaims = 0;
    bool handshakeTimeout = false;
    std::size_t allocations = 0;
    std::size_t freed = 0;
    std::size_t quarantineResident = 0;

    // ★ Issue #318: timing と進行状況の計測。合格条件には使わない。
    //   us は run 開始（t0）からの経過。readsBefore/After は writer 完了フラグで分けた
    //   read 回数、freedByDeleter は drain が deleter を呼んだ回数である。
    long long readsBeforeWriterDone = 0;
    long long readsAfterWriterDone = 0;
    long long freedByDeleter = 0;
    long long readerReadyWaitUs = 0;
    long long startWaitUs = 0;
    long long readerStartUs = -1;
    long long readerEndUs = -1;
    long long writerStartUs = -1;
    long long writerEndUs = -1;
    // ★ Issue #318: 最終 drainAllUnsafe の直前の quarantine resident（残留の有無）。
    std::size_t quarantineResidentBeforeFinalDrain = 0;
    // ★ Issue #318: 保護なし経路の初回観測（bounded wait）。-1 = 未実施。
    long long armWaitUs = -1;
    int armFreedObserved = 0;
};

V11StressResult v11RunStress(bool registeredBeforeClose, long long iterations)
{
    convo::EpochDomain domain(convo::RetireDomainId::Unknown);
    convo::isr::RetireQuarantineStore store;
    V11Ledger ledger;
    V11QuarantineCleanup cleanup{store, ledger};

    std::atomic<V11Payload*> world{nullptr};
    std::atomic<bool> start{false};
    std::atomic<bool> readerReady{false};
    std::atomic<bool> handshakeTimeout{false};
    std::atomic<long long> reads{0};
    std::atomic<long long> detections{0};
    std::atomic<long long> enterFail{0};
    std::atomic<long long> reclaims{0};

    // ★ Issue #318: 計測用。writerDone だけが reader の分岐に影響する（read の分類のみ）。
    std::atomic<bool> writerDone{false};
    std::atomic<long long> readsBeforeWriterDone{0};
    std::atomic<long long> readsAfterWriterDone{0};
    std::atomic<long long> startWaitUs{-1};
    std::atomic<long long> readerStartUs{-1};
    std::atomic<long long> readerEndUs{-1};
    std::atomic<long long> writerStartUs{-1};
    std::atomic<long long> writerEndUs{-1};
    // ★ Issue #318: 保護なし経路の初回観測（bounded wait）の実測。-1 = 未実施。
    std::atomic<long long> armWaitUs{-1};
    std::atomic<int> armFreedObserved{0};

    const auto t0 = std::chrono::steady_clock::now();
    const auto usSince = [&t0]() -> long long
    {
        return static_cast<long long>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count());
    };

    g_v11PayloadFrees.store(0, std::memory_order_relaxed);

    if (!registeredBeforeClose)
        domain.closeReaderRegistration();

    std::thread reader([&]
    {
        const auto threadBegin = std::chrono::steady_clock::now();
        convo::RCUReader rcu(domain);

        if (registeredBeforeClose)
        {
            convo::RCUReaderGuard g(rcu);
            if (!g.rootEnterSucceeded())
                enterFail.fetch_add(1, std::memory_order_relaxed);
        }

        readerReady.store(true, std::memory_order_release);
        if (!v11WaitFor(start))
        {
            handshakeTimeout.store(true, std::memory_order_release);
            startWaitUs.store(static_cast<long long>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - threadBegin).count()),
                std::memory_order_relaxed);
            readerEndUs.store(usSince(), std::memory_order_relaxed);
            return;
        }

        startWaitUs.store(static_cast<long long>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - threadBegin).count()),
            std::memory_order_relaxed);
        readerStartUs.store(usSince(), std::memory_order_relaxed);

        bool armedFirstObservation = false;
        for (long long i = 0; i < iterations; ++i)
        {
            convo::RCUReaderGuard g(rcu);
            if (!g.rootEnterSucceeded())
                enterFail.fetch_add(1, std::memory_order_relaxed);

            V11Payload* p = world.load(std::memory_order_acquire);
            if (p != nullptr)
            {
                reads.fetch_add(1, std::memory_order_relaxed);
                if (writerDone.load(std::memory_order_acquire))
                    readsAfterWriterDone.fetch_add(1, std::memory_order_relaxed);
                else
                    readsBeforeWriterDone.fetch_add(1, std::memory_order_relaxed);
                const uint64_t m1 = p->magic.load(std::memory_order_acquire);
                // ★ Issue #318: 保護なし経路の検出を確定的にする。この reader が
                //   保持している payload が実際に retire/drain（deleter 実行）される
                //   まで bounded wait し、その後の m2 で FREED marker を観測する。
                //   50,000 回の反復数と合格条件は変えない。yield だけでは
                //   SwitchToThread が別コアの writer に譲らないため、m1→m2 の窓が
                //   実質 1〜2 サイクルしかなく、検出率が 1e-4 程度に留まっていた。
                if (!armedFirstObservation && !registeredBeforeClose)
                {
                    const auto armBegin = std::chrono::steady_clock::now();
                    const auto armDeadline = armBegin + std::chrono::milliseconds(1000);
                    while (p->magic.load(std::memory_order_acquire) == kV11ValidMagic
                           && std::chrono::steady_clock::now() < armDeadline)
                    {
                        std::this_thread::yield();
                    }
                    const bool freed = p->magic.load(std::memory_order_acquire) != kV11ValidMagic;
                    armFreedObserved.store(freed ? 1 : 0, std::memory_order_relaxed);
                    armWaitUs.store(static_cast<long long>(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - armBegin).count()),
                        std::memory_order_relaxed);
                    armedFirstObservation = true;
                }
                std::this_thread::yield();     // widen the read window
                const uint64_t m2 = p->magic.load(std::memory_order_acquire);
                if (m1 != kV11ValidMagic || m2 != kV11ValidMagic)
                    detections.fetch_add(1, std::memory_order_relaxed);
            }
        }

        readerEndUs.store(usSince(), std::memory_order_relaxed);
    });

    const auto readyWaitBegin = std::chrono::steady_clock::now();
    if (!v11WaitFor(readerReady))
        handshakeTimeout.store(true, std::memory_order_release);
    const long long readerReadyWaitUs = static_cast<long long>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - readyWaitBegin).count());

    if (registeredBeforeClose)
        domain.closeReaderRegistration();

    world.store(ledger.make(), std::memory_order_release);
    start.store(true, std::memory_order_release);
    writerStartUs.store(usSince(), std::memory_order_relaxed);

    for (long long i = 0; i < iterations; ++i)
    {
        V11Payload* np = ledger.make();
        V11Payload* old = world.exchange(np, std::memory_order_acq_rel);

        const uint64_t retireEpoch = domain.currentEpoch();
        if (old != nullptr)
        {
            store.quarantine(old, v11PayloadDeleter, retireEpoch,
                             DeletionEntryType::Generic, "v11-harness-stress");
        }

        domain.publishEpoch();

        const std::size_t residentBefore = store.residentCount();
        store.drain(domain.getMinReaderEpoch(), convo::EpochDomain::isOlder,
                    convo::RetireDomainId::Unknown);
        const std::size_t residentAfter = store.residentCount();
        if (residentAfter < residentBefore)
            reclaims.fetch_add(static_cast<long long>(residentBefore - residentAfter),
                               std::memory_order_relaxed);
    }

    writerEndUs.store(usSince(), std::memory_order_relaxed);
    writerDone.store(true, std::memory_order_release);

    reader.join();

    const std::size_t residentBeforeFinalDrain = store.residentCount();
    store.drainAllUnsafe(convo::RetireDomainId::Unknown);

    V11StressResult r;
    r.reads = reads.load();
    r.detections = detections.load();
    r.enterFail = enterFail.load();
    r.reclaims = reclaims.load();
    r.handshakeTimeout = handshakeTimeout.load();
    r.quarantineResident = store.residentCount();
    r.allocations = ledger.allocations();
    r.readsBeforeWriterDone = readsBeforeWriterDone.load();
    r.readsAfterWriterDone = readsAfterWriterDone.load();
    r.freedByDeleter = g_v11PayloadFrees.load();
    r.readerReadyWaitUs = readerReadyWaitUs;
    r.startWaitUs = startWaitUs.load();
    r.readerStartUs = readerStartUs.load();
    r.readerEndUs = readerEndUs.load();
    r.writerStartUs = writerStartUs.load();
    r.writerEndUs = writerEndUs.load();
    r.quarantineResidentBeforeFinalDrain = residentBeforeFinalDrain;
    r.armWaitUs = armWaitUs.load();
    r.armFreedObserved = armFreedObserved.load();
    if (r.quarantineResident == 0)
    {
        r.freed = ledger.freeAll();
        cleanup.done = true;
    }
    else
    {
        ledger.abandon();
        r.freed = ledger.freed();
    }
    return r;
}

// ★ Issue #318: v11_14 の計測結果。合格条件の判定とは独立に出力する。
//   us は run 開始からの経過、span は各スレッドのループ区間、overlap は両区間の重なり。
void v11PrintStressMetrics(const char* label, const V11StressResult& r)
{
    const long long readerSpan = (r.readerStartUs >= 0 && r.readerEndUs >= 0)
                                     ? r.readerEndUs - r.readerStartUs : -1;
    const long long writerSpan = (r.writerStartUs >= 0 && r.writerEndUs >= 0)
                                     ? r.writerEndUs - r.writerStartUs : -1;
    const long long overlap = (readerSpan >= 0 && writerSpan >= 0)
                                  ? std::min(r.readerEndUs, r.writerEndUs)
                                        - std::max(r.readerStartUs, r.writerStartUs)
                                  : -1;
    const int writerFinishedFirst = (r.writerEndUs >= 0 && r.readerEndUs >= 0
                                     && r.writerEndUs < r.readerEndUs) ? 1 : 0;

    std::printf("  [V11_METRIC] %s reads=%lld det=%lld enterFail=%lld reclaims=%lld"
                " freedByDeleter=%lld qResident=%zu qBeforeFinalDrain=%zu alloc=%zu freed=%zu\n",
                label, r.reads, r.detections, r.enterFail, r.reclaims,
                r.freedByDeleter, r.quarantineResident,
                r.quarantineResidentBeforeFinalDrain, r.allocations, r.freed);
    std::printf("  [V11_METRIC] %s reader[start=%lld end=%lld span=%lld]"
                " writer[start=%lld end=%lld span=%lld] overlap=%lld"
                " readsBeforeWriterDone=%lld readsAfterWriterDone=%lld"
                " readyWaitUs=%lld startWaitUs=%lld writerFinishedFirst=%d"
                " armWaitUs=%lld armFreedObserved=%d\n",
                label, r.readerStartUs, r.readerEndUs, readerSpan,
                r.writerStartUs, r.writerEndUs, writerSpan, overlap,
                r.readsBeforeWriterDone, r.readsAfterWriterDone,
                r.readerReadyWaitUs, r.startWaitUs, writerFinishedFirst,
                r.armWaitUs, r.armFreedObserved);
}

bool checkV11StressConcurrency()
{
    constexpr long long kIters = 50000;   // 従来の反復数から変更しない

    const V11StressResult unprotected = v11RunStress(false, kIters);
    v11PrintStressMetrics("unprotected", unprotected);
    if (unprotected.detections <= 0 || unprotected.armFreedObserved != 1)
    {
        std::printf("  v11_14: unprotected first observation failed"
                    " (detections=%lld armFreedObserved=%d armWaitUs=%lld"
                    " reads=%lld timeout=%d)\n",
                    unprotected.detections,
                    unprotected.armFreedObserved,
                    unprotected.armWaitUs,
                    unprotected.reads,
                    unprotected.handshakeTimeout ? 1 : 0);
        return false;
    }

    const V11StressResult protectedRun = v11RunStress(true, kIters);
    v11PrintStressMetrics("protected", protectedRun);
    if (protectedRun.detections != 0 || protectedRun.enterFail != 0
        || protectedRun.reclaims <= 0 || protectedRun.handshakeTimeout)
    {
        std::printf("  v11_14: protected path failed"
                    " (detections=%lld enterFail=%lld reclaims=%lld timeout=%d)\n",
                    protectedRun.detections, protectedRun.enterFail,
                    protectedRun.reclaims, protectedRun.handshakeTimeout ? 1 : 0);
        return false;
    }

    if (unprotected.quarantineResident != 0 || unprotected.freed != unprotected.allocations
        || protectedRun.quarantineResident != 0
        || protectedRun.freed != protectedRun.allocations)
    {
        std::printf("  v11_14: allocation cleanup mismatch"
                    " (unprotected %zu/%zu q=%zu, protected %zu/%zu q=%zu)\n",
                    unprotected.freed, unprotected.allocations,
                    unprotected.quarantineResident,
                    protectedRun.freed, protectedRun.allocations,
                    protectedRun.quarantineResident);
        return false;
    }

    std::printf("  v11_14: stress 50k: unprotected detections=%lld,"
                " protected detections=0, protected reclaims=%lld,"
                " allocations=%zu freed=%zu\n",
                unprotected.detections, protectedRun.reclaims,
                unprotected.allocations + protectedRun.allocations,
                unprotected.freed + protectedRun.freed);
    return true;
}

// v11_9: quarantine is preserved across a re-acquire (invariant #3).
bool checkV11QuarantinePreserved()
{
    v11ResetCounters();
    convo::EpochDomain domain(convo::RetireDomainId::Unknown);
    convo::isr::RetireQuarantineStore store;
    convo::RCUReader reader(domain);

    int slot = -1;
    { convo::RCUReaderGuard g(reader);
      if (!g.rootEnterSucceeded())
          return false;
      slot = v11FindActiveSlot(domain); }

    if (slot < 0)
    {
        std::printf("  v11_9: could not identify the held slot\n");
        return false;
    }

    // Idle now: quarantine the slot, then close registration.
    const bool quarantined = domain.quarantineReader(slot);
    const int before = domain.quarantinedReaderCount();
    domain.closeReaderRegistration();

    static int object = 0;
    void* obj = &object;
    bool protectedWhileActive = false;

    {
        convo::RCUReaderGuard g(reader);
        if (!g.rootEnterSucceeded())
        {
            std::printf("  v11_9: enter refused for a quarantined-idle slot\n");
            return false;
        }

        const uint64_t retireEpoch = domain.currentEpoch();
        store.quarantine(obj, v11TestDeleter, retireEpoch,
                         DeletionEntryType::Generic, "v11-harness-q");
        domain.publishEpoch();
        store.drain(domain.getMinReaderEpoch(), convo::EpochDomain::isOlder, convo::RetireDomainId::Unknown);
        protectedWhileActive = (g_v11DeleterCalls == 0);

        if (domain.quarantinedReaderCount() != before)
        {
            std::printf("  v11_9: quarantine flag cleared by re-acquire (%d -> %d)\n",
                        before, domain.quarantinedReaderCount());
            return false;
        }
    }

    store.drain(domain.getMinReaderEpoch(), convo::EpochDomain::isOlder, convo::RetireDomainId::Unknown);
    const bool freed = (g_v11DeleterCalls == 1) && (g_v11LastDeleted == obj);
    const bool flagKept = domain.quarantinedReaderCount() == before;

    if (!quarantined || !protectedWhileActive || !freed || !flagKept)
    {
        std::printf("  v11_9: quarantined=%d protectedWhileActive=%d freed=%d flagKept=%d\n",
                    quarantined ? 1 : 0, protectedWhileActive ? 1 : 0, freed ? 1 : 0,
                    flagKept ? 1 : 0);
        return false;
    }
    return true;
}

// v11_10: the re-acquire is a single-shot reservation. A second call without an enter in
// between must be refused, which is what keeps "reserved but not entered" from being
// mistaken for protection. RCUReader always follows a successful re-acquire with
// enterReader() in the same call (acquireThreadSlot -> enterReader).
bool checkV11ReacquireIsSingleShot()
{
    convo::EpochDomain domain(convo::RetireDomainId::Unknown);
    convo::RCUReader reader(domain);

    int slot = -1;
    { convo::RCUReaderGuard g(reader);
      if (!g.rootEnterSucceeded())
          return false;
      slot = v11FindActiveSlot(domain); }

    if (slot < 0)
        return false;

    domain.closeReaderRegistration();

    const bool first  = domain.reacquireReaderSlot(slot);
    const bool second = domain.reacquireReaderSlot(slot);

    if (!first || second)
    {
        std::printf("  v11_10: first=%d second=%d (expected 1/0)\n",
                    first ? 1 : 0, second ? 1 : 0);
        return false;
    }
    return true;
}


// v11_11 (RA-6): quarantine requested while the slot is busy is a *pending* flag. It must
// not change the barrier accounting mid-block, must be promoted when the guard drops, and
// the resulting quarantined-idle slot must still be re-acquirable with protection.
bool checkV11QuarantinePendingTransition()
{
    v11ResetCounters();
    convo::EpochDomain domain(convo::RetireDomainId::Unknown);
    convo::isr::RetireQuarantineStore store;
    convo::RCUReader reader(domain);

    int slot = -1;
    bool requested = false;
    bool notCountedWhilePending = false;
    {
        convo::RCUReaderGuard g(reader);
        if (!g.rootEnterSucceeded())
            return false;
        slot = v11FindActiveSlot(domain);
        if (slot < 0)
            return false;

        // Contract: with depth > 0 the quarantine is deferred, so the call reports
        // false and the pending flag is the acknowledgement (EpochDomain.h:327-328,379).
        requested = !domain.quarantineReader(slot);
        notCountedWhilePending = (domain.quarantinedReaderCount() == 0);
    }                                                        // exit -> promote

    const bool promoted = (domain.quarantinedReaderCount() == 1);

    static int object = 0;
    void* obj = &object;
    bool protectedWhileActive = false;
    {
        convo::RCUReaderGuard g(reader);
        if (!g.rootEnterSucceeded())
        {
            std::printf("  v11_11: re-entry refused after pending quarantine\n");
            return false;
        }
        store.quarantine(obj, v11TestDeleter, domain.currentEpoch(),
                         DeletionEntryType::Generic, "v11-11");
        domain.publishEpoch();
        store.drain(domain.getMinReaderEpoch(), convo::EpochDomain::isOlder, convo::RetireDomainId::Unknown);
        protectedWhileActive = (g_v11DeleterCalls == 0);
    }

    store.drain(domain.getMinReaderEpoch(), convo::EpochDomain::isOlder, convo::RetireDomainId::Unknown);
    const bool freed = (g_v11DeleterCalls == 1) && (g_v11LastDeleted == obj);

    std::printf("  v11_11: deferred=%d notCountedWhilePending=%d promoted=%d "
                "protected=%d freed=%d\n",
                requested ? 1 : 0, notCountedWhilePending ? 1 : 0, promoted ? 1 : 0,
                protectedWhileActive ? 1 : 0, freed ? 1 : 0);

    if (!requested || !notCountedWhilePending || !promoted || !protectedWhileActive || !freed)
        return false;
    return true;
}

// v11_12 (RA-7): with every slot held, a further reader must be refused, and releasing one
// must let a reader re-enter - the refusal must not poison the slots that are already held.
bool checkV11CapacityRefusalRecovers()
{
    convo::EpochDomain domain(convo::RetireDomainId::Unknown);

    std::array<std::unique_ptr<convo::RCUReader>, convo::EpochDomain::kMaxReaders> readers;
    std::array<std::unique_ptr<convo::RCUReaderGuard>, convo::EpochDomain::kMaxReaders> guards;

    int held = 0;
    for (int i = 0; i < convo::EpochDomain::kMaxReaders; ++i)
    {
        readers[i] = std::make_unique<convo::RCUReader>(domain);
        guards[i] = std::make_unique<convo::RCUReaderGuard>(*readers[i]);
        if (guards[i]->rootEnterSucceeded())
            ++held;
    }

    convo::RCUReader extra(domain);
    convo::RCUReaderGuard extraGuard(extra);
    const bool overflowRefused = !extraGuard.rootEnterSucceeded();

    guards[0].reset();                       // release one slot
    convo::RCUReaderGuard reenter(*readers[0]);
    const bool recovered = reenter.rootEnterSucceeded();

    for (auto& g : guards)
        g.reset();

    std::printf("  v11_12: held=%d/%d overflowRefused=%d recovered=%d\n",
                held, convo::EpochDomain::kMaxReaders,
                overflowRefused ? 1 : 0, recovered ? 1 : 0);

    if (held != convo::EpochDomain::kMaxReaders || !overflowRefused || !recovered)
        return false;
    return true;
}

} // namespace

int runV11ReaderReacquireTests()
{
    bool ok = true;

    if (!checkV11BaselineReentry())
    {
        std::fprintf(stderr, "FAIL: checkV11BaselineReentry\n");
        ok = false;
    }
    if (!checkV11ProtectionAfterClose())
    {
        std::fprintf(stderr, "FAIL: checkV11ProtectionAfterClose\n");
        ok = false;
    }
    if (!checkV11NewThreadStillRefused())
    {
        std::fprintf(stderr, "FAIL: checkV11NewThreadStillRefused\n");
        ok = false;
    }
    if (!checkV11ForeignReacquireRefused())
    {
        std::fprintf(stderr, "FAIL: checkV11ForeignReacquireRefused\n");
        ok = false;
    }
    if (!checkV11Concurrency())
    {
        std::fprintf(stderr, "FAIL: checkV11Concurrency\n");
        ok = false;
    }
    if (!checkV11QuarantinePreserved())
    {
        std::fprintf(stderr, "FAIL: checkV11QuarantinePreserved\n");
        ok = false;
    }
    if (!checkV11ReacquireIsSingleShot())
    {
        std::fprintf(stderr, "FAIL: checkV11ReacquireIsSingleShot\n");
        ok = false;
    }
    if (!checkV11QuarantinePendingTransition())
    {
        std::fprintf(stderr, "FAIL: checkV11QuarantinePendingTransition\n");
        ok = false;
    }
    if (!checkV11CapacityRefusalRecovers())
    {
        std::fprintf(stderr, "FAIL: checkV11CapacityRefusalRecovers\n");
        ok = false;
    }
    if (!checkV11ReacquireAfterClose())
    {
        std::fprintf(stderr, "FAIL: checkV11ReacquireAfterClose\n");
        ok = false;
    }
    if (!checkV11StressConcurrency())
    {
        std::fprintf(stderr, "FAIL: checkV11StressConcurrency\n");
        ok = false;
    }
    if (!checkV11TimeoutCleanup())
    {
        std::fprintf(stderr, "FAIL: checkV11TimeoutCleanup\n");
        ok = false;
    }

    return ok ? 0 : 1;
}
