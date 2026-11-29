// Phase 3A (P0-A): Coordinator 専用 RCUReader と reader grace / idle 判定の契約テスト（JUCE 非依存）。
//
// 背景:
//   CoordinatorLoop は Message Thread ではないため、engine 所有の messageThreadRcuReader
//   （slot の所有者が登録スレッドに固定される）を使えない。専用の RCUReader を
//   closeReaderRegistration() より前に登録し、CoordinatorLoop join 後に破棄する。
//   shutdown の engineReadersIdle はこの reader の isInside() も含める。
//
// このテストが固定するもの:
//   1. 登録済み reader が保護中なら reclaim は止まり、idle になった後で回収される
//   2. 他スレッドは保護中の reader を奪えない（join 競合で idle 判定が壊れない）
//   3. closeReaderRegistration() 後も所有者スレッドは再入場できる（V-11）
//   4. closeReaderRegistration() 後の新規スレッドは登録できない（fail-closed）
//   5. 先頭 entry の identity は、epoch 前進後も回収されるまで不変（同一 head への前進 1 回の根拠）
#include "core/EpochDomain.h"
#include "core/RCUReader.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <thread>

namespace {

int g_failures = 0;

void check (bool condition, const char* what)
{
    if (! condition)
    {
        std::fprintf (stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

// 1) reader grace: 保護中は回収しない / idle 後に回収する。
void testReaderGrace()
{
    auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);
    convo::RCUReader reader (*domain);

    static std::atomic<int> deletes { 0 };
    static int sentinel = 0;
    auto deleter = [] (void*) noexcept { deletes.fetch_add (1, std::memory_order_relaxed); };
    deletes.store (0, std::memory_order_relaxed);

    const auto entryEpoch = domain->currentEpoch();
    check (domain->enqueueRetire (&sentinel, deleter, entryEpoch), "1: enqueue at the current epoch");

    check (reader.enter(), "1: reader enters");
    (void) domain->publishEpoch();          // entryEpoch -> entryEpoch + 1
    domain->tryReclaim();
    check (deletes.load (std::memory_order_relaxed) == 0, "1: active reader must block reclaim");

    reader.exit();
    domain->tryReclaim();
    check (deletes.load (std::memory_order_relaxed) == 1, "1: reclaim after the reader became idle");
}

// 2) join 競合: 保護中の reader を他スレッドは奪えない。isInside は保護者だけを映す。
void testForeignEnterDoesNotSteal()
{
    auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);
    convo::RCUReader reader (*domain);

    check (reader.enter(), "2: owner enters");

    std::atomic<bool> foreignEntered { true };
    std::thread foreign ([&] { foreignEntered.store (reader.enter(), std::memory_order_release); });
    foreign.join();

    check (! foreignEntered.load (std::memory_order_acquire), "2: foreign thread must not enter");
    check (reader.isInside(), "2: idle predicate must stay false while the owner is inside");

    reader.exit();
    check (! reader.isInside(), "2: idle predicate becomes true after the owner exits");
}

// 3) closeReaderRegistration() 後も所有者スレッドは再入場できる（V-11）。
void testOwnerReacquiresAfterClose()
{
    auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);
    convo::RCUReader reader (*domain);

    check (reader.enter(), "3: register the owner slot");
    reader.exit();

    domain->closeReaderRegistration();

    const bool reacquired = reader.enter();
    check (reacquired, "3: owner must re-acquire its slot after closeReaderRegistration");
    check (reader.isInside(), "3: owner is inside after re-acquire");
    reader.exit();
    check (! reader.isInside(), "3: owner is idle after exit");
}

// 4) closeReaderRegistration() 後、未登録スレッドは登録できない（fail-closed）。
void testNewThreadRejectedAfterClose()
{
    auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);
    convo::RCUReader fresh (*domain);
    domain->closeReaderRegistration();

    std::atomic<bool> entered { true };
    std::thread foreign ([&] { entered.store (fresh.enter(), std::memory_order_release); });
    foreign.join();

    check (! entered.load (std::memory_order_acquire), "4: unregistered thread must not register after close");
    check (! fresh.isInside(), "4: rejected reader stays idle");
}

// 5) 先頭 head の identity は epoch 前進後も回収まで不変。
//    CoordinatorLoop が 1 ms ごとに同じ head へ publishEpoch を繰り返さない根拠になる。
void testHeadIdentityStableUntilReclaim()
{
    auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);
    convo::RCUReader blocker (*domain);

    const auto empty = domain->inspectRetireHead();
    check (! empty.valid, "5: empty queue has no head (no advance without pending)");

    static int sentinel = 0;
    auto deleter = [] (void*) noexcept {};
    check (domain->enqueueRetire (&sentinel, deleter, domain->currentEpoch()), "5: enqueue head");

    check (blocker.enter(), "5: blocking reader enters");
    (void) domain->publishEpoch();

    const auto first = domain->inspectRetireHead();
    check (first.valid, "5: head is visible");
    check (first.headEpoch == first.minReaderEpoch, "5: head epoch equals minReaderEpoch (blocked)");
    check (! first.epochOlderThanMinReader, "5: blocked head is not older than the reader epoch");

    // 同じ head を何度読み直しても identity は変わらない（= 同一 head への前進は 1 回で足りる）。
    for (int i = 0; i < 64; ++i)
    {
        const auto again = domain->inspectRetireHead();
        check (again.valid
                   && again.headSlotIndex == first.headSlotIndex
                   && again.headSequence == first.headSequence
                   && again.headEpoch == first.headEpoch,
               "5: head identity is stable while reclaim is blocked");
    }

    blocker.exit();
    domain->tryReclaim();

    const auto after = domain->inspectRetireHead();
    check (! after.valid, "5: head disappears after reclaim");
}

} // namespace

int main()
{
    std::setvbuf (stdout, nullptr, _IONBF, 0);
    std::setvbuf (stderr, nullptr, _IONBF, 0);

    testReaderGrace();
    testForeignEnterDoesNotSteal();
    testOwnerReacquiresAfterClose();
    testNewThreadRejectedAfterClose();
    testHeadIdentityStableUntilReclaim();

    if (g_failures != 0)
    {
        std::fprintf (stderr, "CoordinatorReaderContractTests: FAIL (%d)\n", g_failures);
        return 1;
    }

    std::printf ("CoordinatorReaderContractTests: PASS (5 groups)\n");
    return 0;
}
