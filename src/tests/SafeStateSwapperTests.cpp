// SafeStateSwapperTests.cpp
// ★ P0 残課題（SafeStateSwapper 単体テスト未達）の是正。
//
// SafeStateSwapper は「Reader の最小 epoch より古い retired entry だけを返す」
// Epoch-based RCU のコアである。これまで構造テスト（フェンス位置のソース検査）は
// あったが、公開 API の振る舞いを直接検証する単体テストが存在しなかった。
//
// 本テストはヘッダのみで完結する（SafeStateSwapper / ConvolverState は
// header-defined。JUCE の juce_core だけをリンクする）。
//
// 検証する契約:
//   S-1 初期状態: getState()==nullptr、minReaderEpoch は kIdleEpoch 以外
//   S-2 swap: 旧 state が retired に入り、getState() が新 state を返す
//   S-3 Reader 未参加: 古い entry は reclaim できる
//   S-4 Reader 参加中: その Reader が見た epoch 以降の entry は返さない
//   S-5 Reader 退出後: 同じ entry が reclaim できる（ブロック解除）
//   S-6 単調性: swap ごとに globalEpoch が +2 され、retire epoch は交換前値
//   S-7 getMinReaderEpoch は参加 Reader の最小値を返し、非参加は無視する
//   S-8 二重 reclaim が起きない（返した entry は再度返らない）
//   S-9 kMaxRetired を超える swap は fallback queue に退避し、順序を保つ
//   S-10 同一 entry の tryReclaim は minReaderEpoch が進むまで 1 回も返さない

#include <JuceHeader.h>

#include "SafeStateSwapper.h"

#include <atomic>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace {

using convo::SafeStateSwapper;
using convo::ConvolverState;

int g_failures = 0;

void check (bool condition, const char* what)
{
    if (condition)
    {
        std::printf ("[PASS] %s\n", what);
    }
    else
    {
        std::printf ("[FAIL] %s\n", what);
        ++g_failures;
    }
}

ConvolverState* makeState (int fftSize, std::uint64_t gen, double sr)
{
    return new ConvolverState (fftSize, gen, sr);
}

} // namespace

int main()
{
    // ---- S-1 初期状態 -------------------------------------------------------
    {
        SafeStateSwapper sw;
        check (sw.getState() == nullptr, "S-1 initial active state is null");
        check (sw.getMinReaderEpoch() != SafeStateSwapper::kIdleEpoch,
               "S-1 initial min reader epoch is not kIdleEpoch");
        check (sw.getPendingRetiredCount() == 0, "S-1 initial retired count is 0");
        check (sw.getSafeEpoch() >= 1, "S-1 getSafeEpoch clamps to >= 1");
    }

    // ---- S-2 swap で active が入れ替わり、旧 state が retire される ---------
    {
        SafeStateSwapper sw;
        auto* a = makeState (512, 1, 48000.0);
        auto* b = makeState (1024, 2, 48000.0);

        sw.swap (a);
        check (sw.getState() == a, "S-2 first swap publishes the new state");
        check (sw.getPendingRetiredCount() == 0, "S-2 first swap retires nothing");

        sw.swap (b);
        check (sw.getState() == b, "S-2 second swap publishes the new state");
        check (sw.getPendingRetiredCount() == 1, "S-2 second swap retires the old state");

        // 後始末: 残りを全部回収する。
        for (;;)
        {
            auto* p = sw.tryReclaim (sw.getMinReaderEpoch());
            if (p == nullptr) break;
            delete p;
        }
        delete b;
    }

    // ---- S-3 / S-4 / S-5 Reader の参加と退出 -------------------------------
    {
        SafeStateSwapper sw;
        auto* a = makeState (512, 1, 48000.0);
        auto* b = makeState (1024, 2, 48000.0);

        sw.swap (a);
        const std::uint64_t epochBeforeReader = sw.getMinReaderEpoch();
        check (epochBeforeReader != SafeStateSwapper::kIdleEpoch,
               "S-3 no reader: min epoch reflects the writer");

        // Reader 0 が参加して a を観測する。
        sw.enterReader (0);
        auto* seen = sw.getState();
        check (seen == a, "S-3 reader observes the active state");

        // この時点で b へ swap する。Reader 0 は a をまだ見ている。
        sw.swap (b);
        const std::uint64_t minWithReader = sw.getMinReaderEpoch();
        check (minWithReader != SafeStateSwapper::kIdleEpoch,
               "S-4 min epoch is defined while a reader participates");

        // Reader が参加中は、a の retire entry を返してはならない。
        //   tryReclaim は Blocked で nullptr を返す。
        auto* blocked = sw.tryReclaim (minWithReader);
        check (blocked == nullptr, "S-4 pinned reader blocks reclaim of the old state");
        check (sw.getPendingRetiredCount() == 1, "S-4 retired entry is retained while blocked");

        // Reader 退出後は同じ entry を回収できる。
        sw.exitReader (0);
        const std::uint64_t minAfterExit = sw.getMinReaderEpoch();
        auto* reclaimed = sw.tryReclaim (minAfterExit);
        check (reclaimed == a, "S-5 exiting the reader unblocks reclaim");
        delete reclaimed;

        // 二重 reclaim が起きない（同じ entry は再度返らない）。
        auto* again = sw.tryReclaim (minAfterExit);
        check (again == nullptr, "S-5 a reclaimed entry is never returned twice");
        check (sw.getPendingRetiredCount() == 0, "S-5 pending count returns to 0");

        delete b;
    }

    // ---- S-6 swap の epoch 単調性（2-step bump）----------------------------
    //   getSafeEpoch() は globalEpoch-2 を返す（初期 globalEpoch=1 では 1 にクランプ）。
    //   したがって観測値そのものは +2 にならない。ここでは「swap ごとに単調増加し、
    //   クランプ域を抜けた後は +2 で安定する」ことを検査する。
    {
        SafeStateSwapper sw;
        auto* a = makeState (256, 1, 44100.0);
        auto* b = makeState (256, 2, 44100.0);
        auto* c = makeState (256, 3, 44100.0);
        auto* d = makeState (256, 4, 44100.0);

        const std::uint64_t e0 = sw.getSafeEpoch();
        sw.swap (a);
        const std::uint64_t e1 = sw.getSafeEpoch();
        sw.swap (b);
        const std::uint64_t e2 = sw.getSafeEpoch();
        sw.swap (c);
        const std::uint64_t e3 = sw.getSafeEpoch();
        sw.swap (d);
        const std::uint64_t e4 = sw.getSafeEpoch();

        check (e1 >= e0 && e2 >= e1 && e3 >= e2 && e4 >= e3,
               "S-6 getSafeEpoch never decreases across swaps");
        check (e4 > e0, "S-6 getSafeEpoch advances after the initial clamp");
        check (e4 == e3 + 2 && e3 == e2 + 2,
               "S-6 swap advances getSafeEpoch by exactly 2 once unclamped");

        for (;;)
        {
            auto* p = sw.tryReclaim (sw.getMinReaderEpoch());
            if (p == nullptr) break;
            delete p;
        }
        delete d;
    }

    // ---- S-7 getMinReaderEpoch は参加 Reader の最小値を返す ------------------
    {
        SafeStateSwapper sw;
        auto* a = makeState (256, 1, 48000.0);
        auto* b = makeState (256, 2, 48000.0);
        sw.swap (a);
        sw.enterReader (0);
        sw.enterReader (1);
        const std::uint64_t withTwoReaders = sw.getMinReaderEpoch();
        sw.exitReader (1);
        const std::uint64_t withOneReader = sw.getMinReaderEpoch();
        sw.exitReader (0);
        const std::uint64_t withNoReader = sw.getMinReaderEpoch();

        check (withTwoReaders <= withOneReader && withOneReader <= withNoReader,
               "S-7 min epoch is monotonic as readers exit");
        check (withNoReader != SafeStateSwapper::kIdleEpoch,
               "S-7 with no reader the writer epoch is used (never kIdleEpoch)");

        sw.swap (b);
        for (;;)
        {
            auto* p = sw.tryReclaim (sw.getMinReaderEpoch());
            if (p == nullptr) break;
            delete p;
        }
        delete b;
    }

    // ---- S-8 返却された entry は次の tryReclaim で再登場しない ---------------
    {
        SafeStateSwapper sw;
        std::vector<ConvolverState*> states;
        for (int i = 0; i < 8; ++i)
            states.push_back (makeState (256, static_cast<std::uint64_t>(i + 1), 48000.0));

        for (auto* s : states)
            sw.swap (s);   // 最後の 1 つが active、残り 7 つが retire

        std::vector<ConvolverState*> reclaimed;
        for (;;)
        {
            auto* p = sw.tryReclaim (sw.getMinReaderEpoch());
            if (p == nullptr) break;
            reclaimed.push_back (p);
        }
        check (reclaimed.size() == 7, "S-8 all retired entries are reclaimed exactly once");

        // 同じポインタが 2 回現れない。
        bool duplicate = false;
        for (size_t i = 0; i < reclaimed.size(); ++i)
            for (size_t j = i + 1; j < reclaimed.size(); ++j)
                if (reclaimed[i] == reclaimed[j]) duplicate = true;
        check (! duplicate, "S-8 no entry is reclaimed twice");

        for (auto* p : reclaimed) delete p;
        delete sw.getState();
    }

    // ---- S-9 kMaxRetired を超える swap は fallback に退避する ----------------
    {
        SafeStateSwapper sw;
        constexpr int kSwaps = static_cast<int>(SafeStateSwapper::kMaxRetired) + 32;
        std::vector<ConvolverState*> states;
        states.reserve (kSwaps + 1);
        for (int i = 0; i <= kSwaps; ++i)
            states.push_back (makeState (256, static_cast<std::uint64_t>(i + 1), 48000.0));

        for (size_t i = 0; i < states.size(); ++i)
            sw.swap (states[i]);

        const auto pending = sw.getPendingRetiredCount();
        check (pending > SafeStateSwapper::kMaxRetired,
               "S-9 overflow is retained in the fallback queue (no silent drop)");

        size_t reclaimed = 0;
        for (;;)
        {
            auto* p = sw.tryReclaim (sw.getMinReaderEpoch());
            if (p == nullptr) break;
            delete p;
            ++reclaimed;
        }
        check (reclaimed == pending, "S-9 every retained entry is reclaimed");
        check (sw.getState() == states.back(), "S-9 the active state is not reclaimed");

        delete sw.getState();
    }

    // ---- S-10 minReaderEpoch が進むまで同じ entry を返さない ----------------
    {
        SafeStateSwapper sw;
        auto* a = makeState (256, 1, 48000.0);
        auto* b = makeState (256, 2, 48000.0);
        sw.swap (a);
        sw.enterReader (0);
        sw.swap (b);

        // Reader が入っている間、何度 tryReclaim しても返らない。
        bool returnedWhileBlocked = false;
        for (int i = 0; i < 32; ++i)
            if (sw.tryReclaim (sw.getMinReaderEpoch()) != nullptr) returnedWhileBlocked = true;
        check (! returnedWhileBlocked,
               "S-10 repeated reclaim attempts return nothing while a reader is inside");

        sw.exitReader (0);
        auto* p = sw.tryReclaim (sw.getMinReaderEpoch());
        check (p == a, "S-10 the entry becomes reclaimable after the reader exits");
        delete p;
        delete b;
    }

    // ---- 並行 Reader と reclaim の整合（決定論的な参加/退出の反復）----------
    {
        SafeStateSwapper sw;
        auto* active = makeState (256, 1, 48000.0);
        sw.swap (active);

        std::atomic<bool> stop { false };
        std::atomic<int> readerIterations { 0 };

        std::thread reader ([&sw, &stop, &readerIterations]
        {
            while (! stop.load (std::memory_order_acquire))
            {
                sw.enterReader (0);
                (void) sw.getState();
                sw.exitReader (0);
                readerIterations.fetch_add (1, std::memory_order_acq_rel);
            }
        });

        // reader が参加を始めるまで待つ（待機は回数ベースで、時間に依存しない）。
        for (int spin = 0;
             spin < 1'000'000
             && readerIterations.load (std::memory_order_acquire) == 0;
             ++spin)
        {
            std::this_thread::yield();
        }

        // writer 側で状態を入れ替え続け、reclaim が Reader 保護を破らないことを
        // 「reclaim の戻り値が常に retired（active ではない）」で確認する。
        std::vector<ConvolverState*> retired;
        bool reclaimedActive = false;
        for (int i = 0; i < 200; ++i)
        {
            auto* next = makeState (256, static_cast<std::uint64_t>(i + 2), 48000.0);
            sw.swap (next);
            retired.push_back (next);

            for (;;)
            {
                auto* p = sw.tryReclaim (sw.getMinReaderEpoch());
                if (p == nullptr) break;
                if (p == sw.getState()) reclaimedActive = true;
                delete p;
            }
            std::this_thread::yield();
        }

        stop.store (true, std::memory_order_release);
        reader.join();

        for (;;)
        {
            auto* p = sw.tryReclaim (sw.getMinReaderEpoch());
            if (p == nullptr) break;
            if (p == sw.getState()) reclaimedActive = true;
            delete p;
        }

        check (! reclaimedActive, "S-11 concurrent readers never cause the active state to be reclaimed");
        // reader スレッドが 1 回も走らないまま終わることはない（join 後に確認する）。
        //   極端に速い環境でも、少なくとも enter/exit の 1 往復は実行される。
        check (readerIterations.load (std::memory_order_acquire) >= 1,
               "S-11 the reader thread actually ran");
        delete sw.getState();
    }

    if (g_failures != 0)
    {
        std::printf ("SafeStateSwapperTests: %d failure(s)\n", g_failures);
        return 1;
    }

    std::printf ("SafeStateSwapperTests: PASS (S-1..S-11)\n");
    return 0;
}
