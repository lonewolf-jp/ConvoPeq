// OwnerLeaseTests.cpp
// ★ C-09 (2026-12-04): owner lease の排他契約テスト。
//
// 対象: src/core/OwnerLease.h
// 目的: 「callback 実行」と「owner 破棄（detach）」が排他されることを、
//       sleep ではなく順序（atomic フラグ）で決定論的に検証する。
//
//   L-1 attach 中の withOwner は owner を渡して 1 回実行する
//   L-2 detach 後の withOwner は no-op（owner に触れない）
//   L-3 detach は実行中の withOwner の完了を待つ（in-flight が 0 になるまで）
//   L-4 並行 withOwner の in-flight が漏れない（カウントが 0 に戻る）
//   L-5 withOwner は再入可能（fn の中から withOwner を呼べる）
//   L-6 detach は冪等（2 回呼んでも安全）

#include "core/OwnerLease.h"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

namespace
{
struct Owner
{
    int value = 7;
    int calls = 0;
};

int g_failures = 0;

void check (bool condition, const char* what)
{
    if (condition)
        std::printf ("  [PASS] %s\n", what);
    else
    {
        std::printf ("  [FAIL] %s\n", what);
        ++g_failures;
    }
}
} // namespace

int main()
{
    using convo::OwnerLease;

    // ---- L-1: attach 中の withOwner ----------------------------------------
    {
        auto lease = OwnerLease<Owner>::create();
        Owner owner;
        lease->attach (&owner);

        Owner* seen = nullptr;
        const bool ran = lease->withOwner ([&seen](Owner& o)
        {
            seen = &o;
            ++o.calls;
        });

        check (ran, "L-1 withOwner runs while attached");
        check (seen == &owner && owner.calls == 1, "L-1 fn receives the attached owner");
    }

    // ---- L-2: detach 後の withOwner ----------------------------------------
    {
        auto lease = OwnerLease<Owner>::create();
        Owner owner;
        lease->attach (&owner);
        lease->detach();

        int calls = 0;
        const bool ran = lease->withOwner ([&calls](Owner&) { ++calls; });
        check (! ran, "L-2 withOwner is a no-op after detach");
        check (calls == 0, "L-2 fn is not called after detach");
    }

    // ---- L-3: detach は in-flight の完了を待つ ------------------------------
    {
        auto lease = OwnerLease<Owner>::create();
        Owner owner;
        lease->attach (&owner);

        std::atomic<bool> entered { false };
        std::atomic<bool> inside { false };
        std::atomic<bool> release { false };
        std::atomic<bool> detachStarted { false };
        std::atomic<bool> detachFinished { false };
        std::atomic<bool> insideAtDetachReturn { false };

        std::thread worker ([&]
        {
            lease->withOwner ([&](Owner&)
            {
                inside.store (true, std::memory_order_seq_cst);
                entered.store (true, std::memory_order_seq_cst);
                while (! release.load (std::memory_order_acquire))
                    std::this_thread::yield();
                inside.store (false, std::memory_order_seq_cst);
            });
        });

        while (! entered.load (std::memory_order_seq_cst))
            std::this_thread::yield();

        check (lease->inFlightForTest() == 1, "L-3 callback is in flight");

        std::thread detacher ([&]
        {
            detachStarted.store (true, std::memory_order_seq_cst);
            lease->detach();
            insideAtDetachReturn.store (inside.load (std::memory_order_seq_cst),
                                        std::memory_order_seq_cst);
            detachFinished.store (true, std::memory_order_seq_cst);
        });

        while (! detachStarted.load (std::memory_order_seq_cst))
            std::this_thread::yield();

        // detach が in-flight を待つなら、この間 detachFinished は立たない。
        // 待たずに返る実装なら立ってしまうため、それを検出する。
        bool returnedEarly = false;
        for (int i = 0; i < 2'000'000; ++i)
        {
            if (detachFinished.load (std::memory_order_seq_cst))
            {
                returnedEarly = true;
                break;
            }
            std::this_thread::yield();
        }
        check (! returnedEarly, "L-3 detach does not return while a callback is in flight");
        check (lease->inFlightForTest() == 1, "L-3 in-flight count stays 1 while waiting");

        release.store (true, std::memory_order_seq_cst);
        worker.join();
        detacher.join();

        check (! detachFinished.load (std::memory_order_seq_cst)
                   || ! insideAtDetachReturn.load (std::memory_order_seq_cst),
               "L-3 detach returned only after the callback exited");
        check (lease->inFlightForTest() == 0, "L-3 in-flight is drained after detach");
    }

    // ---- L-4: 並行 withOwner の in-flight が漏れない ------------------------
    {
        auto lease = OwnerLease<Owner>::create();
        Owner owner;
        lease->attach (&owner);

        std::atomic<int> calls { 0 };
        constexpr int kThreads = 4;
        constexpr int kIters = 20000;

        std::vector<std::thread> threads;
        threads.reserve (kThreads);
        for (int t = 0; t < kThreads; ++t)
        {
            threads.emplace_back ([&]
            {
                for (int i = 0; i < kIters; ++i)
                {
                    lease->withOwner ([&calls](Owner&) {
                        calls.fetch_add (1, std::memory_order_relaxed);
                    });
                }
            });
        }
        for (auto& th : threads)
            th.join();

        check (calls.load() == kThreads * kIters, "L-4 every withOwner ran");
        check (lease->inFlightForTest() == 0, "L-4 in-flight returns to 0");
    }

    // ---- L-5: 再入 ---------------------------------------------------------
    {
        auto lease = OwnerLease<Owner>::create();
        Owner owner;
        lease->attach (&owner);

        int outer = 0;
        int inner = 0;
        const bool ran = lease->withOwner ([&](Owner& o)
        {
            ++outer;
            const bool nested = lease->withOwner ([&](Owner& o2)
            {
                ++inner;
                check (&o == &o2, "L-5 nested callback receives the same owner");
            });
            check (nested, "L-5 nested withOwner runs");
        });

        check (ran && outer == 1 && inner == 1, "L-5 withOwner is re-entrant");
        check (lease->inFlightForTest() == 0, "L-5 nested in-flight is fully released");
    }

    // ---- L-6: detach の冪等性 ----------------------------------------------
    {
        auto lease = OwnerLease<Owner>::create();
        Owner owner;
        lease->attach (&owner);
        lease->detach();
        lease->detach();
        check (! lease->attached(), "L-6 detach is idempotent");
        check (! lease->withOwner ([](Owner&) {}), "L-6 no callback after repeated detach");
    }

    if (g_failures != 0)
    {
        std::printf ("OwnerLeaseTests: %d failure(s)\n", g_failures);
        return 1;
    }

    std::printf ("OwnerLeaseTests: PASS (L-1..L-6)\n");
    return 0;
}
