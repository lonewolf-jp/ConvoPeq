//==============================================================================
// DrainContractTests.cpp — WORK113 Queue/Gate/Drain の契約テスト（単一 TU・テスト専用）
//
//   - publish gate の期限判定（active 中の waitForIdle は false、close 後の入場拒否）
//   - reader fence / reader admission（register / reserve / reacquire の拒否と計数）
//   - reader admission と shutdown の競合（fence 閉鎖中に admission 中の reader がいる）
//   - drainQueue の判定（reader 非静止・capability 不正・epoch 不一致・完了）
//   - capability の single-use
//   - 隔離の一意化と自己参照保持（非空 queue・deleter は実行しない）
//   - checked drain の deleter exactly-once（非空 queue・失敗時は保持）
//
//   本ファイルは CONVOPEQ_ENABLE_DRAIN_TEST_FACTORY=1 でビルドされ、
//   DrainCapability::makeForTest() だけが本番ヘッダに現れる（本番ビルドには存在しない）。
//   makeForTest は EpochDomain の下位契約（drainQueue）の検証にだけ使う。
//   ShutdownRuntime の発行経路は invariant_INV3_INV5Tests が実 API で検証する。
//==============================================================================

#include "core/EpochDomain.h"
#include "core/DrainCapability.h"
#include "core/RetainedRetireLane.h"
#include "core/LatencyDisplayNotifier.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>

namespace
{

using namespace std::chrono_literals;

int g_failures = 0;
std::atomic<int> g_deleted { 0 };

void countingDeleter (void*) { g_deleted.fetch_add (1, std::memory_order_relaxed); }

void check (bool ok, const char* what)
{
    if (! ok)
    {
        std::fprintf (stderr, "[drain-test] FAIL: %s\n", what);
        ++g_failures;
    }
}

void waitUntil (const std::atomic<bool>& flag)
{
    while (! flag.load (std::memory_order_acquire))
        std::this_thread::yield();
}

// ★ 上限付きの待機。タイムアウトは false。
//   チェックポイントに到達しない回帰でテストがハングしないように使う。
bool waitUntilBounded (const std::atomic<bool>& flag, std::chrono::milliseconds timeout)
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (flag.load (std::memory_order_acquire))
            return true;
        std::this_thread::sleep_for (std::chrono::microseconds (100));
    }
    return flag.load (std::memory_order_acquire);
}

void testPublishGate()
{
    convo::EpochDomain::EpochPublishGate gate;

    check (gate.tryEnter(), "gate: tryEnter while open");
    gate.close();

    // active publisher が残っている間は、期限内の idle を観測できない。
    check (! gate.waitForIdle (std::chrono::milliseconds (50)),
           "gate: waitForIdle must time out while a publisher is active");

    // close 後の新規入場は拒否される。
    check (! gate.tryEnter(), "gate: tryEnter after close must fail");

    gate.exit();
    check (gate.waitForIdle (std::chrono::milliseconds (50)),
           "gate: waitForIdle must succeed after exit");
}

void testReaderFence (convo::EpochDomain& domain)
{
    domain.engageShutdownReaderFence();

    check (domain.registerReaderThread ("drain-test") == -1,
           "fence: registerReaderThread must be refused");
    check (! domain.reserveReaderThread (0),
           "fence: reserveReaderThread must be refused");
    check (! domain.reacquireReaderSlot (0),
           "fence: reacquireReaderSlot must be refused");
    check (domain.enterAfterFence() >= 2u, "fence: enterAfterFence counter");
    check (domain.reacquireAfterFence() >= 1u, "fence: reacquireAfterFence counter");

    // fence は reader の入場だけを止める。NonRT の enqueue は継続できる。
    static int sentinel = 0;
    auto noopDeleter = [] (void*) noexcept {};
    check (domain.enqueueRetire (&sentinel, noopDeleter, domain.currentEpoch()),
           "fence: enqueueRetire must still succeed");
    domain.drainAll();
}

//==============================================================================
// shutdown の強制解放除外（retire drain exclusion）
//   除外中は再入場を拒否し、解除後は従来どおり再入場できること。
//   fence（永久）とは異なり、V11 E1 の規則を壊さないことを固定する。
//==============================================================================
void testRetireDrainExclusion()
{
    auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);

    const int slot = domain->registerReaderThread ("drain-exclusion");
    check (slot >= 0, "exclusion: registerReaderThread must succeed before close");
    if (slot < 0)
        return;

    // registerReaderThread が予約（admission）を保持しているので、そのまま enter する。
    // 一度 exit すれば slot は inactive に戻り、reacquire 可能になる。
    domain->enterReader (slot);
    domain->exitReader (slot);

    // ★ 実際の shutdown と同じ状態にする：新規登録は閉じ、登録済み slot の再入場は可能。
    //   登録が開いたままだと、再入場が登録経由で成功しても差が出ない。
    domain->closeReaderRegistration();

    domain->beginRetireDrainExclusion();
    check (domain->retireDrainExclusionActive(), "exclusion: flag must be visible");
    check (! domain->reacquireReaderSlot (slot),
           "exclusion: reacquireReaderSlot must be refused during the exclusion");
    check (domain->reacquireDuringDrainExclusion() >= 1u,
           "exclusion: refusal must be counted");
    check (domain->readerAdmissionsActive() == 0u,
           "exclusion: a refused reacquire must not hold an admission");
    // ★ 拒否直後に予約が残っていないこと。後の enter が消すので、
    //   実行を待ってから確かめると見逃してしまう。
    check (domain->admissionPendingSlots() == 0u,
           "exclusion: a refused reacquire must not leave a pending slot");

    domain->endRetireDrainExclusion();
    check (! domain->retireDrainExclusionActive(), "exclusion: flag must clear");

    const bool reacquired = domain->reacquireReaderSlot (slot);
    check (reacquired, "exclusion: reacquireReaderSlot must succeed after the exclusion ends");
    if (reacquired)
    {
        // reacquire は slot を depth 0 で予約し、admission を保持したままである。
        // enter せずに exit すると、admission が残って下流の静止判定を壊す。
        domain->enterReader (slot);
        check (domain->activeDepthReaderCount() >= 1u,
               "exclusion: depth must be nonzero after enter");
        domain->exitReader (slot);
        check (domain->activeDepthReaderCount() == 0u,
               "exclusion: depth must return to 0 after exit");
        check (domain->readerAdmissionsActive() == 0u,
               "exclusion: no admission must remain after exit");
        check (domain->admissionPendingSlots() == 0u,
               "exclusion: no pending slot must remain after exit");
    }

    // 解除後も新規登録は拒否される（close は永久、再入場だけが復帰する）。
    check (domain->registerReaderThread ("drain-exclusion-2") == -1,
           "exclusion: new registration must stay refused after the exclusion ends");
}

//==============================================================================
// admission と shutdown の競合（決定論的 interleaving）
//   Reader が admission を取得した直後（fence 判定の前）に停止し、その間に
//   shutdown が fence / gate を閉じる。shutdown は入場処理の完了を待ち、
//   checked drain はその状態で成功しない。
//==============================================================================
struct SeamContext
{
    std::atomic<bool> reached { false };
    std::atomic<bool> release { false };
};

void admissionSeam (void* ctxPtr)
{
    auto* ctx = static_cast<SeamContext*> (ctxPtr);
    ctx->reached.store (true, std::memory_order_release);
    waitUntil (ctx->release);
}

void testAdmissionRace()
{
    auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);

    SeamContext ctx;
    std::atomic<int> slot { -1 };
    std::atomic<bool> registered { false };
    std::atomic<bool> reacquired { true };

    std::thread reader ([&]
    {
        const int idx = domain->registerReaderThread ("race");
        slot.store (idx, std::memory_order_release);
        registered.store (true, std::memory_order_release);
        if (idx < 0)
            return;

        domain->enterReader (idx);   // admission 終了（depth 1）
        domain->exitReader (idx);    // inactive（ownerThreadId は保持）

        domain->setReaderAdmissionSeam (&admissionSeam, &ctx);
        reacquired.store (domain->reacquireReaderSlot (idx), std::memory_order_release);
        domain->setReaderAdmissionSeam (nullptr, nullptr);
    });

    waitUntil (registered);
    waitUntil (ctx.reached);          // reader は admission 取得後・fence 判定前で停止

    // shutdown 側: fence / admission gate / publish gate を閉じる。
    domain->engageShutdownReaderFence();
    domain->closeReaderRegistration();

    // 入場処理中の reader が残っているため、静止確認は成立しない（待つ）。
    check (! domain->waitForReaderAdmissions (std::chrono::milliseconds (100)),
           "race: shutdown must wait for an in-flight reader admission");
    check (domain->readerAdmissionsActive() >= 1u, "race: in-flight admission is counted");
    check (domain->activeReaderCount() == 0, "race: in-flight admission is not an active reader");
    check (domain->closePublishersAndWaitIdle (std::chrono::milliseconds (50)),
           "race: publishers must become idle");

    auto queue = domain->borrow();
    check (queue != nullptr, "race: borrow");
    if (queue == nullptr)
    {
        ctx.release.store (true, std::memory_order_release);
        reader.join();
        return;
    }

    {
        auto cap = convo::DrainCapability::makeForTest (true, true, true, true,
                                                        domain->epochAtFence(), 1, 1);
        check (domain->drainQueue (*queue, std::move (cap))
                   == convo::EpochDomain::DrainResult::ReadersNotQuiescent,
               "race: checked drain must fail while a reader admission is in flight");
    }

    // reader を再開する。fence は閉じているため入場できない。
    ctx.release.store (true, std::memory_order_release);
    reader.join();

    check (! reacquired.load(), "race: reader must be refused after the fence closed");
    check (domain->reacquireAfterFence() >= 1u, "race: refused reacquire is counted");
    check (domain->waitForReaderAdmissions (std::chrono::milliseconds (500)),
           "race: admissions become idle after the reader is refused");
    check (domain->admissionPendingSlots() == 0, "race: no reserved slot remains");
    check (domain->registerReaderThread ("late") == -1,
           "race: new registration after the fence must be refused");
    check (domain->reacquireReaderSlot (slot.load()) == false,
           "race: later reacquire must still be refused");
    check (domain->activeReaderCount() == 0, "race: no active reader after the race");

    {
        auto cap = convo::DrainCapability::makeForTest (true, true, true, true,
                                                        domain->epochAtFence(), 1, 1);
        check (domain->drainQueue (*queue, std::move (cap))
                   == convo::EpochDomain::DrainResult::Completed,
               "race: checked drain succeeds after quiescence");
    }
}

//==============================================================================
// 予約〜enter の間（depth 0・slot 予約済み）に shutdown が入る場合。
//   admission として数えられるため shutdown は待ち、enter 後は active reader と
//   して drain が拒否される。
//==============================================================================
void testReservedNotEntered()
{
    auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);

    std::atomic<int> slot { -1 };
    std::atomic<bool> registered { false };
    std::atomic<bool> released { false };
    std::atomic<bool> entered { false };

    std::thread reader ([&]
    {
        const int idx = domain->registerReaderThread ("reserved");
        slot.store (idx, std::memory_order_release);
        registered.store (true, std::memory_order_release);
        if (idx < 0)
            return;

        waitUntil (released);        // 予約だけ保持（admission 中・depth 0）
        domain->enterReader (idx);
        entered.store (true, std::memory_order_release);
    });

    waitUntil (registered);
    check (slot.load() >= 0, "reserved: registration");
    check (domain->admissionPendingSlots() == 1u, "reserved: reservation is an admission");

    domain->engageShutdownReaderFence();
    domain->closeReaderRegistration();

    check (! domain->waitForReaderAdmissions (std::chrono::milliseconds (100)),
           "reserved: shutdown must wait for the reservation");
    check (domain->activeReaderCount() == 0, "reserved: reserved slot is not active");
    check (domain->closePublishersAndWaitIdle (std::chrono::milliseconds (50)),
           "reserved: publishers must become idle");

    auto queue = domain->borrow();
    check (queue != nullptr, "reserved: borrow");
    if (queue == nullptr)
    {
        released.store (true, std::memory_order_release);
        reader.join();
        return;
    }

    {
        auto cap = convo::DrainCapability::makeForTest (true, true, true, true,
                                                        domain->epochAtFence(), 1, 1);
        check (domain->drainQueue (*queue, std::move (cap))
                   == convo::EpochDomain::DrainResult::ReadersNotQuiescent,
               "reserved: checked drain must fail while a reservation is open");
    }

    released.store (true, std::memory_order_release);
    waitUntil (entered);

    check (domain->waitForReaderAdmissions (std::chrono::milliseconds (500)),
           "reserved: admission ends at enterReader");
    check (domain->admissionPendingSlots() == 0, "reserved: reservation flag cleared");
    check (domain->activeReaderCount() == 1, "reserved: entered reader is active");

    {
        auto cap = convo::DrainCapability::makeForTest (true, true, true, true,
                                                        domain->epochAtFence(), 1, 1);
        check (domain->drainQueue (*queue, std::move (cap))
                   == convo::EpochDomain::DrainResult::ReadersNotQuiescent,
               "reserved: checked drain must fail while the reader is active");
    }

    domain->exitReader (slot.load());
    reader.join();

    {
        auto cap = convo::DrainCapability::makeForTest (true, true, true, true,
                                                        domain->epochAtFence(), 1, 1);
        check (domain->drainQueue (*queue, std::move (cap))
                   == convo::EpochDomain::DrainResult::Completed,
               "reserved: checked drain succeeds after the reader exits");
    }
}

void testDrainContract()
{
    auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);
    auto queue = domain->borrow();
    check (queue != nullptr, "drain: borrow");

    if (! queue)
        return;

    // 非空 queue で deleter の exactly-once を確認する。
    static int sentinel = 0;
    g_deleted.store (0, std::memory_order_relaxed);
    check (domain->enqueueRetire (&sentinel, countingDeleter, domain->currentEpoch()),
           "drain: enqueue sentinel");

    // (1) reader 登録が開いたまま → ReadersNotQuiescent（drain しない・保持）。
    {
        auto cap = convo::DrainCapability::makeForTest (true, true, true, true,
                                                        domain->currentEpoch(), 1, 1);
        const auto r = domain->drainQueue (*queue, std::move (cap));
        check (r == convo::EpochDomain::DrainResult::ReadersNotQuiescent,
               "drain: open reader registration must be rejected");
        check (g_deleted.load() == 0, "drain: rejected drain must not run the deleter");
        check (queue->sizeApprox() == 1u, "drain: rejected drain must retain the entry");
    }

    // (2) fence + 登録遮断 + gate 閉鎖（idle 確認）→ Completed（deleter 1 回）。
    domain->engageShutdownReaderFence();
    domain->closeReaderRegistration();
    check (domain->closePublishersAndWaitIdle (std::chrono::milliseconds (50)),
           "drain: publishers must become idle");
    {
        auto cap = convo::DrainCapability::makeForTest (true, true, true, true,
                                                        domain->epochAtFence(), 1, 1);
        const auto r = domain->drainQueue (*queue, std::move (cap));
        check (r == convo::EpochDomain::DrainResult::Completed,
               "drain: quiescent state must complete");
        check (g_deleted.load() == 1, "drain: deleter must run exactly once");
        check (queue->sizeApprox() == 0u, "drain: queue must be empty after the drain");
    }

    // (3) capability の前提フラグが欠ける → CapabilityInvalid。
    {
        auto cap = convo::DrainCapability::makeForTest (false, true, true, true,
                                                        domain->epochAtFence(), 1, 1);
        const auto r = domain->drainQueue (*queue, std::move (cap));
        check (r == convo::EpochDomain::DrainResult::CapabilityInvalid,
               "drain: missing producers-joined flag must be rejected");
    }

    // (4) epoch 不一致 → ReadersNotQuiescent。
    {
        auto cap = convo::DrainCapability::makeForTest (true, true, true, true,
                                                        domain->epochAtFence() + 1000, 1, 1);
        const auto r = domain->drainQueue (*queue, std::move (cap));
        check (r == convo::EpochDomain::DrainResult::ReadersNotQuiescent,
               "drain: epoch mismatch must be rejected");
    }

    // (5) capability は single-use。
    {
        auto cap = convo::DrainCapability::makeForTest (true, true, true, true,
                                                        domain->epochAtFence(), 1, 1);
        check (cap.consume(), "drain: first consume");
        check (! cap.consume(), "drain: second consume must fail");
    }

    // (6) 二重 consume の capability では drain しない（AlreadyConsumed）。
    {
        auto cap = convo::DrainCapability::makeForTest (true, true, true, true,
                                                        domain->epochAtFence(), 1, 1);
        check (cap.consume(), "drain: consume before reuse");
        const auto r = domain->drainQueue (*queue, std::move (cap));
        check (r == convo::EpochDomain::DrainResult::AlreadyConsumed,
               "drain: reused capability must be rejected");
    }
}

void testQuarantine()
{
    auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);
    auto local = domain->borrow();
    check (local != nullptr, "quarantine: borrow");

    if (! local)
        return;

    static int sentinel = 0;
    g_deleted.store (0, std::memory_order_relaxed);
    check (domain->enqueueRetire (&sentinel, countingDeleter, domain->currentEpoch()),
           "quarantine: enqueue sentinel");

    const auto countBefore = convo::EpochDomain::quarantineCount();
    const auto pendingBefore = convo::EpochDomain::quarantinePendingEntries();
    const auto pendingInQueue = static_cast<std::uint64_t> (local->sizeApprox());
    check (pendingInQueue == 1u, "quarantine: queue must hold one entry");
    auto* raw = local.get();

    const auto first = domain->quarantineQueue (local);
    const auto second = domain->quarantineQueue (local);
    local.reset();

    check (first == convo::EpochDomain::QuarantineResult::Registered,
           "quarantine: first registration");
    check (second == convo::EpochDomain::QuarantineResult::AlreadyRegistered,
           "quarantine: second registration must be refused");
    check (convo::EpochDomain::quarantineCount() == countBefore + 1u,
           "quarantine: count must increase once");
    check (convo::EpochDomain::quarantinePendingEntries() == pendingBefore + pendingInQueue,
           "quarantine: pending entries must accumulate once");
    check (convo::EpochDomain::quarantinePendingEntries() > pendingBefore,
           "quarantine: pending increment must not be vacuous");
    check (g_deleted.load() == 0, "quarantine: deleter must not run");
    check (raw != nullptr && raw->sizeApprox() == static_cast<std::uint32_t> (pendingInQueue),
           "quarantine: queue must be retained by the self reference");
}

} // namespace

//==============================================================================
// ★ WORK113 R1 (2026-11-19 Owner 承認): exit 処理中（depth==0・provider 後処理が残る）に
//   drainQueue が静止を主張しないこと。
//   seam で depth デクリメント直後に止め、同じ構成で exit 完了後に
//   Completed になることを対照に取る（他の条件が成立していることの証拠）。
//==============================================================================
void testExitInProgressBlocksDrain()
{
    auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);

    struct Seam
    {
        std::atomic<bool> fired { false };      // 1 回だけ止めるためのフラグ
        std::atomic<bool> reached { false };
        std::atomic<bool> release { false };
    };

    static Seam seam;
    seam.fired.store (false);
    seam.reached.store (false);
    seam.release.store (false);

    convo::EpochDomain::setReaderExitSeam ([] (void* p) noexcept
    {
        // ★ 1 回だけ止める（他の exit を止めない）。
        //   seam 自体はここで解除しない（解除は join 後）。
        auto* s2 = static_cast<Seam*> (p);
        if (s2 == nullptr)
            return;
        bool expected = false;
        if (! s2->fired.compare_exchange_strong (expected, true))
            return;
        s2->reached.store (true, std::memory_order_release);
        while (! s2->release.load (std::memory_order_acquire))
            std::this_thread::yield();
    }, &seam);

    std::atomic<int> slot { -1 };
    std::atomic<bool> entered { false };
    std::atomic<bool> goExit { false };

    std::thread reader ([&]
    {
        const int idx = domain->registerReaderThread ("exit-window");
        slot.store (idx, std::memory_order_release);
        if (idx < 0)
            return;
        domain->enterReader (idx);
        entered.store (true, std::memory_order_release);
        waitUntil (goExit);
        domain->exitReader (idx);          // seam で depth デクリメント直後に止まる
    });

    // タイムアウト時は worker を解放して join し、seam を外してから FAIL にする。
    auto cleanupWorker = [&]
    {
        goExit.store (true, std::memory_order_release);
        seam.release.store (true, std::memory_order_release);
        if (reader.joinable())
            reader.join();
        // ★ 解除は join の後。実行中の exitReader が旧 fn と nullptr の ctx を
        //   組み合わせて呼ぶ経路を作らない。
        convo::EpochDomain::setReaderExitSeam (nullptr, nullptr);
    };

    if (! waitUntilBounded (entered, std::chrono::milliseconds (2000)))
    {
        check (false, "exit-window: reader did not enter (registration failed or enter stalled)");
        cleanupWorker();
        return;
    }
    check (slot.load() >= 0, "exit-window: registration");

    // shutdown 側の前提を整える（fence・登録閉鎖・bublisher idle）。
    domain->engageShutdownReaderFence();
    domain->closeReaderRegistration();
    // ★ CI の一時停止で 50 ms の期限が過ぎると、publisher がいなくても
    //   false になり、epochAtFence() が無効なまま drain を試してしまう。
    //   reader 側の確認と同じ 2 秒の予算を与え、失敗したら drain を試さずに後片付ける。
    const bool publishersIdle =
        domain->closePublishersAndWaitIdle (std::chrono::milliseconds (2000));
    check (publishersIdle, "exit-window: publishers must become idle");
    if (! publishersIdle)
    {
        cleanupWorker();
        return;
    }

    auto queue = domain->borrow();
    check (queue != nullptr, "exit-window: borrow");
    if (queue == nullptr)
    {
        cleanupWorker();
        return;
    }

    // 拒否が「entry を処理しない」ことの証拠として sentinel を 1 件積む。
    static int sentinel = 0;
    g_deleted.store (0, std::memory_order_relaxed);
    check (domain->enqueueRetire (&sentinel, countingDeleter, domain->currentEpoch()),
           "exit-window: enqueue sentinel");

    goExit.store (true, std::memory_order_release);
    if (! waitUntilBounded (seam.reached, std::chrono::milliseconds (2000)))
    {
        check (false, "exit-window: exit seam was not reached");
        cleanupWorker();
        return;
    }

    // 窓の観測：depth は 0、活動数は 1 以上、admission は idle。
    const std::uint32_t depthReaders = domain->activeDepthReaderCount();
    const std::uint32_t activity = domain->activeReaderCount();
    check (depthReaders == 0u, "exit-window: depth is 0 inside the window");
    check (activity >= 1u, "exit-window: exit-in-progress is counted as activity");
    check (domain->readerAdmissionsActive() == 0u, "exit-window: admission active is 0");
    check (domain->admissionPendingSlots() == 0u, "exit-window: no pending admission slot");

    {
        auto cap = convo::DrainCapability::makeForTest (true, true, true, true,
                                                        domain->epochAtFence(), 1, 1);
        check (domain->drainQueue (*queue, std::move (cap))
                   == convo::EpochDomain::DrainResult::ReadersNotQuiescent,
               "exit-window: checked drain must fail while exit is in progress");
    }
    check (g_deleted.load() == 0, "exit-window: rejected drain must not run the deleter");
    check (queue->sizeApprox() == 1u, "exit-window: rejected drain must retain the entry");

    // exit を完了させる。同じ構成で Completed になれば、上の拒否は exit カウンタが理由だ。
    seam.release.store (true, std::memory_order_release);
    reader.join();
    convo::EpochDomain::setReaderExitSeam (nullptr, nullptr);

    check (domain->activeReaderCount() == 0u, "exit-window: activity returns to 0 after exit");

    {
        auto cap = convo::DrainCapability::makeForTest (true, true, true, true,
                                                        domain->epochAtFence(), 1, 1);
        check (domain->drainQueue (*queue, std::move (cap))
                   == convo::EpochDomain::DrainResult::Completed,
               "exit-window: checked drain succeeds after exit completes");
    }
    check (g_deleted.load() == 1, "exit-window: completed drain must run the deleter exactly once");
    check (queue->sizeApprox() == 0u, "exit-window: queue must be empty after the drain");
}

//==============================================================================
// ★ WORK113 R1: exitReader の早期 return（previousDepth == 0 / > 1）でも
//   exit カウンタが元に戻ること。
//   差（activeReaderCount - activeDepthReaderCount）が exit 実行中の件数である。
//==============================================================================
void testExitCounterRestoredOnEarlyReturns()
{
    auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);

    const int idx = domain->registerReaderThread ("early-return");
    check (idx >= 0, "early: registration");
    if (idx < 0)
        return;

    auto exitInProgress = [&domain]() -> std::uint32_t
    {
        const std::uint32_t activity = domain->activeReaderCount();
        const std::uint32_t depthReaders = domain->activeDepthReaderCount();
        return activity > depthReaders ? activity - depthReaders : 0u;
    };

    domain->enterReader (idx);          // depth 1
    domain->enterReader (idx);          // depth 2（ネスト）
    check (domain->activeDepthReaderCount() == 1u, "early: nested reader counts once");

    domain->exitReader (idx);           // previousDepth == 2 → 早期 return
    check (exitInProgress() == 0u, "early: nested exit restores the counter");
    check (domain->activeReaderCount() == 1u, "early: nested exit keeps activity 1");

    domain->exitReader (idx);           // previousDepth == 1 → 通常終了
    check (exitInProgress() == 0u, "early: outer exit restores the counter");
    check (domain->activeReaderCount() == 0u, "early: activity returns to 0");

    domain->exitReader (idx);           // previousDepth == 0 → underflow の早期 return
    check (exitInProgress() == 0u, "early: underflow exit restores the counter");
    check (domain->activeReaderCount() == 0u, "early: activity stays 0 after underflow");
}

//==============================================================================
// ★ P0-7 残存課題 (C-09 A): enqueue 失敗時の所有権保持（RetainedRetireLane）
//==============================================================================
struct LaneNode
{
    LaneNode* laneNext = nullptr;
};

void testRetainedRetireLaneOwnership()
{
    convo::RetainedRetireLane<LaneNode> lane;

    LaneNode first;
    LaneNode second;
    int transferred = 0;
    bool reject = true;

    auto enqueue = [&] (LaneNode*) noexcept -> bool
    {
        if (reject)
            return false;
        ++transferred;
        return true;
    };

    // QueueFull: false の後も所有権はレーンに残る。
    check (! lane.offer (&first, enqueue), "lane: failed enqueue must be reported");
    check (lane.size() == 1, "lane: failed enqueue keeps ownership");
    check (transferred == 0, "lane: failed enqueue must not transfer");

    // 再試行で成功: 転送は 1 回だけ、レーンは空になる（二重登録なし）。
    reject = false;
    lane.flush (enqueue);
    check (lane.size() == 0, "lane: successful retry empties the lane");
    check (transferred == 1, "lane: successful retry transfers exactly once");

    // Shutdown: 再試行が成功しない場合は releaseAll で 1 回だけ解放する。
    reject = true;
    check (! lane.offer (&second, enqueue), "lane: shutdown path keeps ownership");
    check (lane.size() == 1, "lane: shutdown path retains the node");

    int deleted = 0;
    lane.releaseAll ([&] (LaneNode*) noexcept { ++deleted; });
    check (deleted == 1, "lane: releaseAll frees exactly once");
    check (lane.size() == 0, "lane: releaseAll empties the lane");
}

//==============================================================================
// ★ P0-7 残存課題 (C-09 A): Reader が存在する間は解放しない。
//   fake enqueue が失敗 → lane 保持 → retry で EpochDomain へ移送 →
//   Reader 退出まで tryReclaim が解放しないことを実測する。
//==============================================================================
void testRetainedLaneRespectsReaderGrace()
{
    auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);
    const int idx = domain->registerReaderThread ("lane-grace");
    check (idx >= 0, "lane-grace: registration");
    if (idx < 0)
        return;

    static std::atomic<int> deletes { 0 };
    static LaneNode sentinel;
    deletes.store (0, std::memory_order_relaxed);
    auto deleter = [] (void*) noexcept { deletes.fetch_add (1, std::memory_order_relaxed); };

    convo::RetainedRetireLane<LaneNode> lane;
    bool rejectOnce = true;
    bool enqueued = false;

    auto enqueue = [&] (LaneNode* node) noexcept -> bool
    {
        if (rejectOnce)
        {
            rejectOnce = false;
            return false;   // QueueFull
        }
        enqueued = domain->enqueueRetire (node, deleter, domain->currentEpoch());
        return enqueued;
    };

    check (! lane.offer (&sentinel, enqueue), "lane-grace: first enqueue is rejected");
    check (lane.size() == 1, "lane-grace: rejected node retained");

    domain->enterReader (idx);
    lane.flush (enqueue);
    check (enqueued, "lane-grace: retry transfers to the epoch domain");
    check (lane.size() == 0, "lane-grace: retry empties the lane");

    (void) domain->publishEpoch();
    domain->tryReclaim();
    check (deletes.load (std::memory_order_relaxed) == 0,
           "lane-grace: active reader blocks reclaim of the retried snapshot");

    domain->exitReader (idx);
    domain->tryReclaim();
    check (deletes.load (std::memory_order_relaxed) == 1,
           "lane-grace: reclaim happens after the reader exits");
}

//==============================================================================
// ★ P0-7 残存課題 (C-09 B/C): UI 通知 lost update の決定的 interleaving。
//==============================================================================
struct RequestHookContext
{
    convo::LatencyDisplayNotifier* notifier;
    int value;
    int* scheduled;
};

void requestFromHook (void* raw)
{
    auto* ctx = static_cast<RequestHookContext*> (raw);
    if (ctx->notifier->request (ctx->value) != convo::LatencyDisplayNotifier::kNoTicket)
        ++(*ctx->scheduled);
}

struct MultiRequestHookContext
{
    convo::LatencyDisplayNotifier* notifier;
    const int* values;
    int count;
    int scheduled;
};

void multiRequestFromHook (void* raw)
{
    auto* ctx = static_cast<MultiRequestHookContext*> (raw);
    for (int i = 0; i < ctx->count; ++i)
    {
        if (ctx->notifier->request (ctx->values[i]) != convo::LatencyDisplayNotifier::kNoTicket)
            ++ctx->scheduled;
    }
}

void testLatencyDisplayNotifier()
{
    using Notifier = convo::LatencyDisplayNotifier;
    Notifier notifier;

    // 1) 通知予約中の更新（従来の lost update そのもの）。
    auto t1 = notifier.request (100);
    check (t1 != Notifier::kNoTicket, "notify: first request schedules");
    check (notifier.request (200) == Notifier::kNoTicket,
           "notify: second request coalesces into the pending callback");
    check (notifier.complete(), "notify: callback reports a change");
    check (notifier.lastNotified() == 200, "notify: callback notifies the latest value (200, not 100)");
    check (! notifier.pending(), "notify: callback releases pending");
    check (! notifier.complete(), "notify: a second callback is a no-op");

    // 2) 通知実行中の更新（pending 解除の直前）。hook は pending を観測する。
    int scheduled = 0;
    auto t2 = notifier.request (300);
    check (t2 != Notifier::kNoTicket, "notify: request 300 schedules");
    RequestHookContext during { &notifier, 350, &scheduled };
    check (notifier.complete (requestFromHook, nullptr, &during), "notify: update during completion is notified");
    check (notifier.lastNotified() == 350, "notify: update during completion wins");
    check (scheduled == 0, "notify: update during completion does not schedule a second callback");
    check (! notifier.pending(), "notify: completion clears pending after the interleaving");

    // 3) pending 解除直後の更新。hook は予約に成功する。
    scheduled = 0;
    auto t3 = notifier.request (400);
    check (t3 != Notifier::kNoTicket, "notify: request 400 schedules");
    RequestHookContext afterRelease { &notifier, 450, &scheduled };
    check (notifier.complete (nullptr, requestFromHook, &afterRelease), "notify: post-release update is notified");
    check (notifier.lastNotified() == 450, "notify: post-release update wins");
    check (scheduled == 1, "notify: post-release update schedules the next callback");
    check (notifier.pending(), "notify: next callback is pending");
    check (! notifier.complete(), "notify: next callback sees no further change");
    check (! notifier.pending(), "notify: next callback clears pending");

    // 4) 連続する複数回の更新。最終値だけが通知される。
    const int values[] = { 500, 600, 700 };
    MultiRequestHookContext multi { &notifier, values, 3, 0 };
    check (notifier.request (460) != Notifier::kNoTicket, "notify: request before consecutive updates");
    check (notifier.complete (multiRequestFromHook, nullptr, &multi),
           "notify: consecutive updates are notified");
    check (notifier.lastNotified() == 700, "notify: final value of the burst is notified");
    check (multi.scheduled == 0, "notify: burst stays inside the pending callback");
    check (! notifier.pending(), "notify: burst leaves pending clear");

    // 5) ★ lost update の筋書き: A 予約成功 → callAsync 失敗 → B が total2 を書いて
    //    予約失敗 → A が cancel。cancel が total2 の予約責任を引き受ける。
    auto t5 = notifier.request (800);
    check (t5 != Notifier::kNoTicket, "notify: request before cancel");
    check (notifier.request (850) == Notifier::kNoTicket, "notify: B coalesces while A's reservation is pending");
    auto reacquired = notifier.cancelPending (t5);
    check (reacquired != Notifier::kNoTicket, "notify: cancel re-acquires the reservation for the lost update (total2)");
    check (notifier.pending(), "notify: cancel leaves exactly one reservation pending");
    check (notifier.complete(), "notify: re-acquired reservation notifies total2");
    check (notifier.lastNotified() == 850, "notify: total2 is not lost");
    check (! notifier.pending(), "notify: pending is clear after the re-acquired notification");

    // 6) 自分の予約ではない ticket の cancel は無効（他者の予約を解放しない）。
    auto t6a = notifier.request (900);
    check (t6a != Notifier::kNoTicket, "notify: request 900 schedules");
    auto t6b = notifier.request (950);
    check (t6b == Notifier::kNoTicket, "notify: second request coalesces");
    check (notifier.cancelPending (t6a + 100) == Notifier::kNoTicket,
           "notify: cancel with a foreign ticket is a no-op");
    check (notifier.pending(), "notify: foreign cancel keeps the reservation");
    check (notifier.complete(), "notify: original reservation still notifies");
    check (notifier.lastNotified() == 950, "notify: latest value is notified");

    // 7) abandon は未通知を畳み、pending を残さない。
    check (notifier.request (1000) != Notifier::kNoTicket, "notify: request before abandon");
    notifier.abandonNotifications();
    check (! notifier.pending(), "notify: abandon clears pending");
    check (notifier.lastNotified() == 1000, "notify: abandon folds the latest into last notified");
    check (notifier.request (1000) == Notifier::kNoTicket, "notify: nothing to notify after abandon");
    check (notifier.request (1100) != Notifier::kNoTicket, "notify: request after abandon schedules again");
    check (notifier.complete(), "notify: request after abandon notifies");
    check (notifier.lastNotified() == 1100, "notify: post-abandon value is notified");

    // 8) callAsync が連続失敗した相当: cancel → 再取得 → さらに cancel → 再取得…
    //    最後は abandon で終端する（pending も未通知も残さない）。
    auto t8 = notifier.request (1200);
    check (t8 != Notifier::kNoTicket, "notify: request for retry loop");
    auto r1 = notifier.cancelPending (t8);
    check (r1 != Notifier::kNoTicket, "notify: first cancel re-acquires");
    auto r2 = notifier.cancelPending (r1);
    check (r2 != Notifier::kNoTicket, "notify: second cancel re-acquires again");
    notifier.abandonNotifications();
    check (! notifier.pending(), "notify: abandon terminates the retry loop");
    check (notifier.lastNotified() == 1200,
           "notify: abandon folds the retry-loop value into last notified");
    check (notifier.request (1300) != Notifier::kNoTicket,
           "notify: the state machine accepts a new request after the terminal state");
    check (notifier.complete(), "notify: post-terminal request notifies");
    check (notifier.lastNotified() == 1300, "notify: post-terminal value is notified");
}

// ★ C-09 追加調査: lastNotified_ の memory order — A → B → A の値遷移。
//   「通知済みの値に戻る」場合に通知を省いてよいかを状態機械レベルで固定する。
//   ここでは単一スレッドで契約を検査する（relaxed の stale 読みは
//   プラットフォーム非依存に決定的再現できないため、§5 の分析で別途扱う）。
void testLastNotifiedValueTransitions()
{
    using Notifier = convo::LatencyDisplayNotifier;
    Notifier n;

    // A → B → A: 通知済みの A に戻ったら、その時点で「A を表示している」ので通知不要。
    check (n.request (100) != Notifier::kNoTicket, "A-B-A: schedule A");
    check (n.complete(), "A-B-A: A is notified");
    check (n.lastNotified() == 100, "A-B-A: lastNotified=A");
    check (n.request (200) != Notifier::kNoTicket, "A-B-A: schedule B");
    check (n.request (100) == Notifier::kNoTicket,
           "A-B-A: returning to the already-notified value coalesces");
    check (! n.complete(), "A-B-A: the pending callback sees no change (latest==lastNotified)");
    check (n.lastNotified() == 100, "A-B-A: lastNotified stays A");
    check (! n.pending(), "A-B-A: no reservation is left orphaned");

    // A → B → A → C: 最後に C が来たら通知される（抑制が続かない）。
    check (n.request (200) != Notifier::kNoTicket, "A-B-A-C: schedule B");
    check (n.request (100) == Notifier::kNoTicket, "A-B-A-C: A coalesces");
    check (! n.complete(), "A-B-A-C: nothing changed");
    check (n.request (300) != Notifier::kNoTicket, "A-B-A-C: C schedules a new callback");
    check (n.complete(), "A-B-A-C: C is notified");
    check (n.lastNotified() == 300, "A-B-A-C: lastNotified=C");

    // 0 と負値の境界（未通知の初期値 -1 と衝突しない）。
    Notifier n2;
    check (n2.request (0) != Notifier::kNoTicket, "value-0: initial request schedules");
    check (n2.complete(), "value-0: 0 is notified");
    check (n2.lastNotified() == 0, "value-0: lastNotified=0");
    check (n2.request (0) == Notifier::kNoTicket, "value-0: repeat 0 coalesces");
    check (n2.request (-1) != Notifier::kNoTicket, "value-0: -1 differs from 0");
    check (n2.complete(), "value-0: -1 is notified");
    check (n2.lastNotified() == -1, "value-0: lastNotified=-1");
}

// ★ C-09 追加残存課題: owner lease。callback と destructor の競合を決定的に作る。
struct OwnerProbe
{
    int touched = 0;
};

void testOwnerLeaseQuiescesCallbacks()
{
    convo::LatencyUiState<OwnerProbe> state;
    OwnerProbe owner;

    // 1) attach 前は callback が owner に触れない。
    bool ran = state.consumeIfAttached ([](OwnerProbe*, convo::LatencyDisplayNotifier&) noexcept {});
    check (! ran, "lease: callback before attach is a no-op");

    state.attachOwner (&owner);
    check (state.attached(), "lease: attached after attachOwner");

    // 2) attach 中の callback は owner を触れる。
    ran = state.consumeIfAttached ([](OwnerProbe* o, convo::LatencyDisplayNotifier&) noexcept { ++o->touched; });
    check (ran, "lease: callback runs while attached");
    check (owner.touched == 1, "lease: callback touched the owner exactly once");

    // 3) detach 後は callback が owner に触れない（destructor 後の実行を模擬）。
    state.detachOwner();
    check (! state.attached(), "lease: detached after detachOwner");
    ran = state.consumeIfAttached ([](OwnerProbe* o, convo::LatencyDisplayNotifier&) noexcept { ++o->touched; });
    check (! ran, "lease: callback after detach is a no-op");
    check (owner.touched == 1, "lease: callback after detach does not touch the owner");

    // 4) 登録済み callback が detach と競合する: 別スレッドで callback を走らせ、
    //    detach がその完了を待つ（owner の破棄と競合しない）ことを確認する。
    state.attachOwner (&owner);
    std::atomic<bool> entered { false };
    std::atomic<bool> finished { false };

    std::thread worker ([&]
    {
        (void) state.consumeIfAttached ([&](OwnerProbe* o, convo::LatencyDisplayNotifier&) noexcept
        {
            entered.store (true, std::memory_order_release);
            // detach が待つことを観測するための短い保持。
            while (! finished.load (std::memory_order_acquire))
                std::this_thread::yield();
            ++o->touched;
        });
    });

    while (! entered.load (std::memory_order_acquire))
        std::this_thread::yield();

    // detach は worker の critical section が終わるまで戻らないはず。
    std::atomic<bool> detached { false };
    std::thread detacher ([&]
    {
        state.detachOwner();
        detached.store (true, std::memory_order_release);
    });

    // detach がまだ戻っていないことを確認（owner が生存している間は戻らない）。
    std::this_thread::yield();
    check (! detached.load (std::memory_order_acquire),
           "lease: detach waits for the running callback");

    finished.store (true, std::memory_order_release);
    worker.join();
    detacher.join();

    check (detached.load (std::memory_order_acquire), "lease: detach completes after the callback");
    check (owner.touched == 2, "lease: the racing callback completed exactly once before detach returned");
    check (! state.consumeIfAttached ([](OwnerProbe*, convo::LatencyDisplayNotifier&) noexcept {}),
           "lease: no callback runs after the destructor-side detach");
}

// ★ C-09 追加残存課題: cancel/request の同時実行パターン。
//   「未通知の latest が存在する限り、通知予約または明示的な終端が存在する」を
//   複数順序で検査する。
void testCancelRequestInterleavings()
{
    using Notifier = convo::LatencyDisplayNotifier;

    for (int pattern = 0; pattern < 4; ++pattern)
    {
        Notifier notifier;

        if (pattern == 0)
        {
            // A 予約 → B 更新（予約失敗）→ A cancel（責任引受）→ consumer。
            const auto t1 = notifier.request (10);
            check (t1 != Notifier::kNoTicket, "interleave 0: A schedules");
            check (notifier.request (20) == Notifier::kNoTicket, "interleave 0: B coalesces");
            const auto t2 = notifier.cancelPending (t1);
            check (t2 != Notifier::kNoTicket, "interleave 0: cancel re-acquires for B");
            check (notifier.complete(), "interleave 0: consumer notifies");
            check (notifier.lastNotified() == 20, "interleave 0: B's value survives");
        }
        else if (pattern == 1)
        {
            // A 予約 → A cancel（未通知 10 の責任を引き受ける）→ consumer。
            // 2 回目の cancel は完了済み ticket なので無効。
            const auto t1 = notifier.request (10);
            check (t1 != Notifier::kNoTicket, "interleave 1: A schedules");
            const auto t2 = notifier.cancelPending (t1);
            check (t2 != Notifier::kNoTicket, "interleave 1: cancel re-acquires the un-notified value");
            check (notifier.cancelPending (t2) != Notifier::kNoTicket,
                   "interleave 1: cancelling the re-acquired reservation re-acquires again");
            const auto t3 = notifier.pendingTicket();
            check (notifier.complete(), "interleave 1: consumer notifies the pending value");
            check (notifier.lastNotified() == 10, "interleave 1: A's value survives");
            check (notifier.cancelPending (t3) == Notifier::kNoTicket,
                   "interleave 1: a ticket from a finished callback is stale");
        }
        else if (pattern == 2)
        {
            // 予約なしの cancel（他人の ticket / 完了済み ticket）→ B 更新（成功）。
            check (notifier.cancelPending (999) == Notifier::kNoTicket,
                   "interleave 2: a stray ticket is a no-op");
            check (! notifier.pending(), "interleave 2: stray cancel creates no reservation");
            const auto t = notifier.request (40);
            check (t != Notifier::kNoTicket, "interleave 2: B schedules");
            check (notifier.complete(), "interleave 2: consumer notifies");
            check (notifier.lastNotified() == 40, "interleave 2: B's value survives");
        }
        else
        {
            // A 予約 → A cancel（責任引受）→ B 更新（予約失敗）→ consumer。
            const auto t1 = notifier.request (10);
            check (t1 != Notifier::kNoTicket, "interleave 3: A schedules");
            check (notifier.request (50) == Notifier::kNoTicket, "interleave 3: B coalesces");
            const auto t2 = notifier.cancelPending (t1);
            check (t2 != Notifier::kNoTicket, "interleave 3: cancel re-acquires");
            check (notifier.request (60) == Notifier::kNoTicket,
                   "interleave 3: C coalesces into the re-acquired reservation");
            // 再取得した予約は cancel した側のものなので、consumer 登録は呼出し側の責任。
            check (notifier.complete(), "interleave 3: consumer notifies");
            check (notifier.lastNotified() == 60, "interleave 3: the last value survives");
        }

        check (! notifier.pending(), "interleave leaves no orphan pending");
    }
}

int main()
{
    testPublishGate();

    {
        auto domain = std::make_unique<convo::EpochDomain> (convo::RetireDomainId::Unknown);
        testReaderFence (*domain);
    }

    testAdmissionRace();
    testReservedNotEntered();
    testExitInProgressBlocksDrain();
    testExitCounterRestoredOnEarlyReturns();
    testRetireDrainExclusion();
    testDrainContract();
    testQuarantine();
    testRetainedRetireLaneOwnership();
    testRetainedLaneRespectsReaderGrace();
    testLatencyDisplayNotifier();
    testCancelRequestInterleavings();
    testLastNotifiedValueTransitions();
    testOwnerLeaseQuiescesCallbacks();

    if (g_failures != 0)
    {
        std::fprintf (stderr, "[drain-test] %d failure(s)\n", g_failures);
        return 1;
    }

    std::printf ("[drain-test] ALL PASS (gate / fence / admission / drain / capability / quarantine"
                 " / P0-7 lane-ownership / P0-7 reader-grace / P0-7 notifier-lost-update"
                 " / P0-7 cancel-interleavings / P0-7 owner-lease)\n");
    return 0;
}
