// publish_driven_harness.cpp
//
// Phase 2 シナリオ B（公開駆動）用の測定ハーネス。
//
// 目的: 「entry が最初に評価された後、安全になる前に publish が起きた」状況を作り、
//       ebrPublishWait（publish 待ち）と ebrReaderWait（reader 待ち）の分離が
//       実際に測定できることを確かめる。
//
// 構成: 1 つの EpochDomain（EQ）に対して
//   - producer: 数 ms ごとに entry を enqueue（epoch は現在値）
//   - publisher: 数十 ms ごとに publishEpoch（epoch を進める）
//   - driver: 数十 ms ごとに tryReclaim（初回評価と回収）
// を並行に動かし、指定時間だけ回す。終了後に per-entry 記録を dump する。
//
// 使い方:
//   publish_driven_harness.exe <ms> <publishMs> <driverMs> <producerMs> <entries.jsonl>
//
// 既定: 20000 ms / publish 50 ms / driver 10 ms / producer 5 ms

#include "core/EpochDomain.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <cstdlib>
#define SETENV(k, v) _putenv_s(k, v)
#else
#define SETENV(k, v) setenv(k, v, 1)
#endif

namespace
{
std::atomic<std::uint64_t> g_freed { 0 };

void countOnlyFree (void*) noexcept
{
    g_freed.fetch_add (1, std::memory_order_relaxed);
}

void sleepMs (int ms)
{
    std::this_thread::sleep_for (std::chrono::milliseconds (ms));
}
} // namespace

int main (int argc, char** argv)
{
    const int totalMs = (argc > 1) ? std::atoi (argv[1]) : 20000;
    const int publishMs = (argc > 2) ? std::atoi (argv[2]) : 50;
    const int driverMs = (argc > 3) ? std::atoi (argv[3]) : 10;
    const int producerMs = (argc > 4) ? std::atoi (argv[4]) : 5;
    const char* outPath = (argc > 5) ? argv[5] : "retire_entries.jsonl";

    SETENV ("CONVOPEQ_RETIRE_RING", "1");
    SETENV ("CONVOPEQ_RETIRE_RING_OUT", outPath);

    auto* recorder = convo::isr::RetirePerEntryRecorder::instance();
    if (recorder == nullptr)
    {
        std::printf ("harness: per-entry recorder disabled\n");
        return 2;
    }

    convo::EpochDomain domain (convo::RetireDomainId::EQ);

    static std::vector<int> payloads;
    payloads.assign (4096, 0);

    std::atomic<bool> stop { false };
    std::atomic<std::uint64_t> enqueued { 0 };
    std::atomic<std::uint64_t> publishes { 0 };
    std::atomic<std::uint64_t> driverCalls { 0 };

    std::thread producer ([&]() {
        std::size_t i = 0;
        while (! stop.load (std::memory_order_acquire))
        {
            const std::uint64_t epoch = domain.currentEpoch();
            void* const ptr = &payloads[i % payloads.size()];

            // アプリの Router と同じく、enqueue 前に要求を記録する（完了側の照合に必要）。
            convo::isr::RetireLatencyRecorder::instance().recordRequest (
                ptr, epoch, domain.getMinReaderEpoch(), 0xFFFFFFFFu);

            if (domain.enqueueRetireTyped (ptr, countOnlyFree, epoch, DeletionEntryType::Generic))
            {
                ++i;
                enqueued.fetch_add (1, std::memory_order_relaxed);
            }
            sleepMs (producerMs);
        }
    });

    std::thread publisher ([&]() {
        while (! stop.load (std::memory_order_acquire))
        {
            (void) domain.publishEpoch();
            publishes.fetch_add (1, std::memory_order_relaxed);
            sleepMs (publishMs);
        }
    });

    std::thread driver ([&]() {
        while (! stop.load (std::memory_order_acquire))
        {
            (void) domain.tryReclaim();
            driverCalls.fetch_add (1, std::memory_order_relaxed);
            sleepMs (driverMs);
        }
    });

    sleepMs (totalMs);
    stop.store (true, std::memory_order_release);

    producer.join();
    publisher.join();
    driver.join();

    // 残りを回収する（安全側へ進めてから）。
    for (int i = 0; i < 4; ++i)
    {
        (void) domain.publishEpoch();
        (void) domain.tryReclaim();
    }

    const bool dumped = recorder->dumpAllTo (outPath);

    std::printf ("harness: ms=%d publishMs=%d driverMs=%d producerMs=%d enqueued=%llu publishes=%llu "
                 "driverCalls=%llu freed=%llu busy=%llu dump=%d\n",
                 totalMs, publishMs, driverMs, producerMs,
                 static_cast<unsigned long long> (enqueued.load()),
                 static_cast<unsigned long long> (publishes.load()),
                 static_cast<unsigned long long> (driverCalls.load()),
                 static_cast<unsigned long long> (g_freed.load()),
                 static_cast<unsigned long long> (DeferredDeletionQueue::consumerClaimBusyCount()),
                 dumped ? 1 : 0);

    return dumped ? 0 : 1;
}
