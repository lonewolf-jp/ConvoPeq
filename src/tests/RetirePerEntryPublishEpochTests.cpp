/*
    RetirePerEntryPublishEpochTests.cpp
    ---------------------------------------------------------------------------
    publishEpoch() の戻り値契約と、並行 publisher の記録の整合を検証する。

    検証する内容:
      1. 単一スレッド: 戻り値は加算前の値で、呼出し後の currentEpoch() は +1。
      2. 並行: N スレッド × M 回の publishEpoch で戻り値が重複しない。
      3. 記録: publish リングの (epochBefore, epochAfter) が必ず +1 の対で、
         epochBefore が重複しない（Owner レビュー #1 の再発防止）。
*/

#include "core/EpochDomain.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace
{
int g_failures = 0;

void check (bool cond, const char* what)
{
    if (! cond)
    {
        std::printf ("[FAIL] %s\n", what);
        ++g_failures;
    }
    else
    {
        std::printf ("[ok]   %s\n", what);
    }
}

std::atomic<int> g_freed { 0 };

#if defined(CONVOPEQ_PER_ENTRY_TEST_SEAMS)
std::atomic<bool> g_pauseArmed { false };
std::atomic<bool> g_paused { false };
std::atomic<bool> g_resume { false };

// 初回評価を確定した直後に consumer を停止させる（テスト専用の継ぎ目）。
void pauseAfterCapture()
{
    if (! g_pauseArmed.load (std::memory_order_acquire))
        return;

    g_paused.store (true, std::memory_order_release);
    while (! g_resume.load (std::memory_order_acquire))
        std::this_thread::yield();
}
#endif

void countedFree (void* p) noexcept
{
    delete static_cast<int*> (p);
    g_freed.fetch_add (1, std::memory_order_relaxed);
}

// new していない payload（静的変数・配列要素）用。解放はせず件数だけ数える。
void countOnlyFree (void*) noexcept
{
    g_freed.fetch_add (1, std::memory_order_relaxed);
}

void enableEnv()
{
#if defined(_WIN32)
    _putenv_s ("CONVOPEQ_RETIRE_RING", "1");
#else
    setenv ("CONVOPEQ_RETIRE_RING", "1", 1);
#endif
}
} // namespace

int main()
{
    using namespace convo;

    enableEnv();
    auto* rec = isr::RetirePerEntryRecorder::instance();
    check (rec != nullptr, "recorder enabled");
    if (rec == nullptr)
        return 1;

    check (rec->enableAndReset(), "enableAndReset succeeds");

    EpochDomain domain (RetireDomainId::EngineISR);

    // (1) 単一スレッド
    const std::uint64_t before = domain.currentEpoch();
    const std::uint64_t ret = domain.publishEpoch();
    check (ret == before, "publishEpoch returns the pre-increment epoch");
    check (domain.currentEpoch() == before + 1u, "currentEpoch advances by one");

    // (1b) 空の queue でも reclaim 呼出しごとに sample が 1 件記録される
    {
        const auto sampleTotal = [rec]() {
            std::uint64_t sum = 0;
            for (std::size_t i = 0; i < isr::RetirePerEntryRecorder::sampleRingCount(); ++i)
                sum += rec->sampleRingStat (i).totalWrites;
            return sum;
        };

        const auto beforeSamples = sampleTotal();
        for (int i = 0; i < 5; ++i)
            domain.tryReclaim();
        check (sampleTotal() == beforeSamples + 5u,
               "an empty reclaim still records one sample per call");
    }

    // (1a) 計測領域は構築では確保されず、prepare で初めて確保される（通常運転は 0 B）
    {
        DeferredDeletionQueue q;
        check (! q.perEntryMeasurementAllocated(),
               "per-entry storage is not allocated at construction");
        q.preparePerEntryMeasurement();
        check (q.perEntryMeasurementAllocated(),
               "prepare allocates the per-entry storage when measurement is enabled");
    }

    // (1c) 複数 consumer が同じ queue を同時に reclaim しても初回評価値が壊れない
    {
        constexpr int kItems = 64;
        g_freed.store (0, std::memory_order_relaxed);

        // epoch 0 は minReader（= currentEpoch）より古いので、publish なしで回収できる。
        for (int i = 0; i < kItems; ++i)
        {
            auto* p = new int (i);
            if (! domain.enqueueRetire (p, countedFree, 0))
            {
                delete p;
                check (false, "concurrent reclaim setup enqueues every entry");
            }
        }

        std::vector<std::thread> consumers;
        for (int c = 0; c < 4; ++c)
        {
            consumers.emplace_back ([&domain]() {
                for (int i = 0; i < 500; ++i)
                {
                    domain.tryReclaim();
                    std::this_thread::yield();
                }
            });
        }
        for (auto& th : consumers)
            th.join();

        check (domain.pendingRetireCount() == 0u,
               "concurrent reclaim leaves no pending entry");
        check (g_freed.load() == kItems,
               "concurrent reclaim frees every entry exactly once");
        check (rec->counters().writerOverflow == 0,
               "concurrent reclaim keeps the writer state consistent");
    }

    // (1d) 同じ head を 8 consumer が同時に評価しても、初回評価は 1 件につき 1 回だけ確定する
    {
        constexpr int kRounds = 300;
        constexpr int kConsumers = 8;
        std::uint64_t totalWins = 0;

        for (int round = 0; round < kRounds; ++round)
        {
            DeferredDeletionQueue q;
            q.preparePerEntryMeasurement();
            static int payload;
            (void) q.enqueueMeasured (&payload, countedFree, 1, DeletionEntryType::Generic,
                                      RetireDomainId::EQ);

            std::atomic<int> ready { 0 };
            std::atomic<bool> go { false };
            std::vector<std::thread> consumers;
            for (int c = 0; c < kConsumers; ++c)
            {
                consumers.emplace_back ([&q, &ready, &go]() {
                    ready.fetch_add (1, std::memory_order_acq_rel);
                    while (! go.load (std::memory_order_acquire))
                        std::this_thread::yield();
                    // minReaderEpoch = 0 なので epoch 1 は回収されない（head に留まる）。
                    (void) q.reclaim (0, 7, true, RetireDomainId::EQ);
                });
            }
            while (ready.load (std::memory_order_acquire) < kConsumers)
                std::this_thread::yield();
            go.store (true, std::memory_order_release);
            for (auto& th : consumers)
                th.join();

            totalWins += q.firstScanCaptureWins();
        }

        char winsMsg[192];
        std::snprintf (winsMsg, sizeof (winsMsg),
                       "the first-scan record is determined exactly once per head "
                       "(wins=%llu, heads=%d, 8 consumers)",
                       static_cast<unsigned long long> (totalWins), kRounds);
        check (totalWins == static_cast<std::uint64_t> (kRounds), winsMsg);
    }

    // (1e) consumer が評価中のとき、他の consumer は dequeue できず peek も観測しない
    {
        DeferredDeletionQueue q;
        q.preparePerEntryMeasurement();
        static int p1;
        g_freed.store (0, std::memory_order_relaxed);
        check (q.enqueueMeasured (&p1, countOnlyFree, 0, DeletionEntryType::Generic, RetireDomainId::EQ),
               "claim test enqueues the head");

        check (q.tryClaimConsumerForTest(), "the evaluating consumer holds the claim");

        const auto busyBefore = DeferredDeletionQueue::consumerClaimBusyCount();
        std::uint32_t freedDuringClaim = 99u;
        std::thread other ([&q, &freedDuringClaim]() {
            freedDuringClaim = q.reclaim (7, 9, true, RetireDomainId::EQ);
        });
        other.join();

        check (freedDuringClaim == 0u, "no other consumer dequeues while the claim is held");
        check (DeferredDeletionQueue::consumerClaimBusyCount() == busyBefore + 1u,
               "the refused consumer is counted as claim-busy");
        check (q.sizeApprox() == 1u, "the head stays in the queue while the claim is held");
        check (g_freed.load() == 0, "the deleter does not run while the claim is held");

        DeletionEntry h {};
        std::uint32_t slot = 0, seq = 0;
        check (! q.peekHead (h, slot, seq), "peekHead does not read the payload while the claim is held");

        q.releaseConsumerClaimForTest();
        check (q.reclaim (7, 9, true, RetireDomainId::EQ) == 1u,
               "the head is reclaimed after the claim is released");
        check (g_freed.load() == 1, "the deleter runs exactly once after the claim is released");
    }

    // (1f) スロット再利用を挟んでも、初回評価は occupant ごとに 1 回だけ確定する
    {
        constexpr int kEntries = 20000;
        DeferredDeletionQueue q;
        q.preparePerEntryMeasurement();
        static std::vector<int> payloads;
        payloads.assign (static_cast<std::size_t> (kEntries), 0);
        g_freed.store (0, std::memory_order_relaxed);

        std::thread producer ([&q]() {
            for (int i = 0; i < kEntries; ++i)
            {
                while (! q.enqueueMeasured (&payloads[static_cast<std::size_t> (i)], countOnlyFree, 0,
                                            DeletionEntryType::Generic, RetireDomainId::EQ))
                    std::this_thread::yield();
            }
        });

        std::vector<std::thread> consumers;
        for (int c = 0; c < 3; ++c)
        {
            consumers.emplace_back ([&q]() {
                while (g_freed.load (std::memory_order_acquire) < kEntries)
                {
                    (void) q.reclaim (7, 9, true, RetireDomainId::EQ);
                    std::this_thread::yield();
                }
            });
        }

        producer.join();
        for (auto& th : consumers)
            th.join();

        check (g_freed.load() == kEntries, "every entry is freed exactly once under reuse pressure");
        check (q.sizeApprox() == 0u, "the queue is empty after the reuse pressure");
        check (q.firstScanCaptureWins() == static_cast<std::uint64_t> (kEntries),
               "one first-scan record per occupant across slot reuse");
    }

#if defined(CONVOPEQ_PER_ENTRY_TEST_SEAMS)
    // (1g) 初回評価を確定した直後に A を停止させ、その間に B が dequeue できないことを確かめる
    {
        DeferredDeletionQueue q;
        q.preparePerEntryMeasurement();
        static int e1, e2;
        g_freed.store (0, std::memory_order_relaxed);

        check (q.enqueueMeasured (&e1, countOnlyFree, 0, DeletionEntryType::Generic, RetireDomainId::EQ),
               "reuse test enqueues the first occupant");

        DeferredDeletionQueue::setCapturePauseHookForTest (&pauseAfterCapture);
        g_pauseArmed.store (true, std::memory_order_release);
        g_paused.store (false, std::memory_order_relaxed);
        g_resume.store (false, std::memory_order_relaxed);

        std::uint32_t aReclaimed = 99u;
        std::thread a ([&q, &aReclaimed]() {
            aReclaimed = q.reclaim (7, 111, true, RetireDomainId::EQ);
        });

        for (int i = 0; i < 2'000'000 && ! g_paused.load (std::memory_order_acquire); ++i)
            std::this_thread::yield();
        check (g_paused.load (std::memory_order_acquire),
               "the first evaluator stops right after it publishes the capture");

        const auto bReclaimed = q.reclaim (7, 222, true, RetireDomainId::EQ);
        check (bReclaimed == 0u, "a second consumer cannot dequeue while the first evaluator is stopped");
        check (q.sizeApprox() == 1u, "the slot is not released while the first evaluator is stopped");
        check (g_freed.load() == 0, "the deleter does not run while the first evaluator is stopped");

        DeletionEntry head {};
        std::uint32_t slot = 0, seq = 0;
        check (! q.peekHead (head, slot, seq),
               "peekHead does not observe the payload while the first evaluator is stopped");

        g_resume.store (true, std::memory_order_release);
        a.join();
        check (aReclaimed == 1u, "the stopped consumer reclaims after it resumes");
        check (g_freed.load() == 1, "the first occupant is freed exactly once");

        g_pauseArmed.store (false, std::memory_order_release);
        DeferredDeletionQueue::setCapturePauseHookForTest (nullptr);

        DeferredDeletionQueue::FirstScanPairView firstPair {};
        check (q.readFirstScanPairForTest (0u, firstPair) && firstPair.confirmed,
               "the first occupant's pair is published in slot 0");
        check (firstPair.currentEpoch == 111u,
               "the first occupant's pair carries the first evaluation epoch");

        // 容量 1 周ぶんを流して、次の occupant を同じ slot 0 に載せる。
        static std::vector<int> filler;
        filler.assign (DeferredDeletionQueue::capacity(), 0);
        for (std::uint32_t i = 0; i + 1u < DeferredDeletionQueue::capacity(); ++i)
        {
            while (! q.enqueueMeasured (&filler[i], countOnlyFree, 0, DeletionEntryType::Generic,
                                        RetireDomainId::EQ))
                std::this_thread::yield();
            while (q.reclaim (7, 1, true, RetireDomainId::EQ) == 0u)
                std::this_thread::yield();
        }
        check (q.sizeApprox() == 0u, "the queue is empty after the filler round");

        const std::uint64_t winsBefore = q.firstScanCaptureWins();
        check (q.enqueueMeasured (&e2, countOnlyFree, 0, DeletionEntryType::Generic, RetireDomainId::EQ),
               "the second occupant is enqueued");
        DeletionEntry head2 {};
        std::uint32_t slot2 = 0, seq2 = 0;
        check (q.peekHead (head2, slot2, seq2), "the second occupant becomes the head");
        check (slot2 == 0u, "the second occupant reuses the first physical slot");

        check (q.reclaim (7, 222, true, RetireDomainId::EQ) == 1u, "the second occupant is reclaimed");

        DeferredDeletionQueue::FirstScanPairView secondPair {};
        check (q.readFirstScanPairForTest (0u, secondPair) && secondPair.confirmed,
               "the second occupant's pair is published in the same slot");
        check (secondPair.currentEpoch == 222u,
               "the reused slot carries the second occupant's pair, not the first one");
        check (secondPair.seq == seq2,
               "the published pair is keyed by the current occupant's sequence");
        check (secondPair.seq != firstPair.seq, "the occupant identity changed");
        check (q.firstScanCaptureWins() == winsBefore + 1u,
               "the second occupant is captured exactly once");
    }
#endif

    // (2)(3) 並行 publisher
    // publish リングは 4 本。main が 1 本持つので、並行に使えるのは 3 本である。
    // 容量は 1 本 128 件なので、全件が残る範囲で回す（超過は dump の dropped で見る）。
    constexpr int kThreads = 3;
    constexpr int kPerThread = 60;
    std::vector<std::vector<std::uint64_t>> returned (kThreads);
    std::vector<std::thread> threads;

    const std::uint64_t start = domain.currentEpoch();

    // 全スレッドが同時に publish を始めるようにする（先に終わったスレッドのリングを
    // 後のスレッドが再利用すると、1 本に集まって容量で切り捨てられる）。
    std::atomic<int> ready { 0 };
    std::atomic<bool> go { false };
    for (int t = 0; t < kThreads; ++t)
    {
        threads.emplace_back ([&domain, &returned, &ready, &go, t]() {
            returned[static_cast<std::size_t> (t)].reserve (kPerThread);
            ready.fetch_add (1);
            while (! go.load())
                std::this_thread::yield();
            for (int i = 0; i < kPerThread; ++i)
                returned[static_cast<std::size_t> (t)].push_back (domain.publishEpoch());
        });
    }
    while (ready.load() < kThreads)
        std::this_thread::yield();
    go.store (true);
    for (auto& th : threads)
        th.join();

    std::vector<std::uint64_t> all;
    for (const auto& v : returned)
        all.insert (all.end(), v.begin(), v.end());

    const std::uint64_t total = static_cast<std::uint64_t> (kThreads * kPerThread);
    check (domain.currentEpoch() == start + total, "every publish advanced the epoch exactly once");

    std::sort (all.begin(), all.end());
    check (std::adjacent_find (all.begin(), all.end()) == all.end(),
           "publishEpoch returned distinct values under concurrency");
    check (! all.empty() && all.front() >= start
               && all.back() < start + total + 1u,
           "returned values stay inside the published range");

    // 記録の検証
    const auto dir = std::filesystem::temp_directory_path() / "convopeq_publish_epoch_tests";
    std::error_code ec;
    std::filesystem::create_directories (dir, ec);
    const std::string path = (dir / "retire_entries.jsonl").string();

    check (rec->counters().writerOverflow == 0, "no writer overflow with 4 publish rings");
    check (rec->dumpAllTo (path.c_str()), "dump succeeds");

    const std::string publishPath = (dir / "retire_publishes.jsonl").string();
    std::ifstream in (publishPath.c_str());
    std::vector<std::uint64_t> befores;
    std::string line;
    std::uint64_t records = 0;
    bool pairOk = true;

    while (std::getline (in, line))
    {
        if (line.empty())
            continue;

        const auto readKey = [&line] (const char* key) -> std::uint64_t {
            const std::string k (key);
            const auto pos = line.find (k);
            if (pos == std::string::npos)
                return 0;
            const auto colon = line.find (':', pos + k.size());
            if (colon == std::string::npos)
                return 0;
            return std::strtoull (line.c_str() + colon + 1, nullptr, 10);
        };

        const std::uint64_t b = readKey ("\"epochBefore\"");
        const std::uint64_t a = readKey ("\"epochAfter\"");
        ++records;
        befores.push_back (b);
        if (a != b + 1u)
            pairOk = false;
    }

    check (records == total + 1u, "one publish record per publishEpoch call");
    check (rec->counters().skippedAtDump == 0, "no ring was skipped at dump");
    check (pairOk, "every publish record satisfies epochAfter == epochBefore + 1");

    std::sort (befores.begin(), befores.end());
    check (std::adjacent_find (befores.begin(), befores.end()) == befores.end(),
           "recorded epochBefore values are unique");

    std::printf ("%s (%d failure(s))\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
