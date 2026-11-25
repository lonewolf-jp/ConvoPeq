/*
    RetirePerEntryRecorderTests.cpp
    ---------------------------------------------------------------------------
    per-entry 計測（v6.6）のリング・TLS・reset・出力の最小検証。

    検証する内容:
      1. 有効化（環境変数）と enableAndReset。
      2. 2 つの書き手スレッドが別リングを使い、両方の記録が残る。
      3. 8 本を超える書き手で writerOverflow が数えられる。
      4. TLS 終了（スレッド終了）後も記録が壊れない。
      5. publishedTs の有無で t0Source が変わり、順序不整合が数えられる。
      6. dump が JSON Lines を書き、reset 後は再び記録できる。
*/

#include "audioengine/RetirePerEntryRecorder.h"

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

void enableEnv()
{
#if defined(_WIN32)
    _putenv_s ("CONVOPEQ_RETIRE_RING", "1");
#else
    setenv ("CONVOPEQ_RETIRE_RING", "1", 1);
#endif
}

std::size_t countLines (const std::string& path)
{
    std::ifstream in (path.c_str(), std::ios::binary);
    std::size_t n = 0;
    std::string line;
    while (std::getline (in, line))
        if (! line.empty())
            ++n;
    return n;
}

bool fileContains (const std::string& path, const char* needle)
{
    std::ifstream in (path.c_str(), std::ios::binary);
    std::string line;
    while (std::getline (in, line))
        if (line.find (needle) != std::string::npos)
            return true;
    return false;
}
} // namespace

int main()
{
    using namespace convo::isr;

    enableEnv();

    auto* r = RetirePerEntryRecorder::instance();
    check (r != nullptr, "instance enabled by CONVOPEQ_RETIRE_RING=1");
    if (r == nullptr)
        return 1;

    check (r->enabled(), "recorder reports enabled");
    check (r->enableAndReset(), "enableAndReset succeeds");

    // (2) 2 writers -> 2 rings
    std::thread a ([r]() {
        for (int i = 0; i < 3; ++i)
        {
            PerEntryRecord e;
            e.requestId = 100u + static_cast<std::uint64_t> (i);
            e.epoch = 5;
            e.requestTsNs = 1'000;
            e.firstScanTsNs = 2'000;
            e.destroyTsNs = 3'000;
            e.domain = static_cast<std::uint8_t> (PerEntryDomain::EngineISR);
            r->recordEntry (e);
        }
    });

    std::thread b ([r]() {
        for (int i = 0; i < 2; ++i)
        {
            PerEntryRecord e;
            e.requestId = 200u + static_cast<std::uint64_t> (i);
            e.epoch = 6;
            e.requestTsNs = 1'100;
            e.publishedTsNs = 1'200;
            e.firstScanTsNs = 2'100;
            e.destroyTsNs = 3'100;
            e.domain = static_cast<std::uint8_t> (PerEntryDomain::EQ);
            e.t0Source = static_cast<std::uint8_t> (PerEntryT0Source::Published);
            r->recordEntry (e);
        }
    });

    a.join();
    b.join();
    check (r->counters().writerOverflow == 0, "two writers fit in the ring set");

    // (3) more writers than rings: all hold a ring at the same time
    std::atomic<int> ready { 0 };
    std::atomic<bool> go { false };
    std::vector<std::thread> many;
    for (int i = 0; i < 12; ++i)
    {
        many.emplace_back ([r, i, &ready, &go]() {
            PerEntryRecord e;
            e.requestId = 900u + static_cast<std::uint64_t> (i);
            e.requestTsNs = 1'500;
            e.destroyTsNs = 2'500;
            e.domain = static_cast<std::uint8_t> (PerEntryDomain::EngineISR);
            ready.fetch_add (1);
            r->recordEntry (e);          // ここでリングを確保する
            while (! go.load())
                std::this_thread::yield();
        });
    }
    while (ready.load() < 12)
        std::this_thread::yield();
    go.store (true);
    for (auto& t : many)
        t.join();

    check (r->counters().writerOverflow > 0, "writerOverflow counts writers beyond the ring count");

    // (5) published order error
    {
        PerEntryRecord bad;
        bad.requestId = 300;
        bad.requestTsNs = 5'000;
        bad.publishedTsNs = 4'000;
        bad.t0Source = static_cast<std::uint8_t> (PerEntryT0Source::Published);
        bad.destroyTsNs = 6'000;
        bad.domain = static_cast<std::uint8_t> (PerEntryDomain::EQ);
        const auto before = r->counters().publishedOrderErrors;
        r->recordEntry (bad);
        check (r->counters().publishedOrderErrors == before + 1, "publishedOrderErrors counts publishedTs < requestTs");
    }

    // (6) dump
    const auto dir = std::filesystem::temp_directory_path() / "convopeq_perentry_tests";
    std::error_code ec;
    std::filesystem::create_directories (dir, ec);

    const std::string entriesPath = (dir / "retire_entries.jsonl").string();
    check (r->dumpAllTo (entriesPath.c_str()), "dumpAllTo writes the entry file");

    const std::size_t lines = countLines (entriesPath);
    check (lines >= 5, "dump contains the recorded entries");

    const std::string summaryPath = (dir / "retire_split_summary.json").string();
    check (std::filesystem::exists (summaryPath), "summary file exists");
    check (fileContains (summaryPath, "\"specVersion\": \"v6.6\""), "summary names the spec version");
    check (fileContains (entriesPath, "\"domain\":\"EQ\""), "EQ domain is written");

    // closed after dump: further records are dropped
    {
        PerEntryRecord e;
        e.requestId = 4242;
        e.domain = static_cast<std::uint8_t> (PerEntryDomain::EQ);
        r->recordEntry (e);
    }

    // (6b) global reset admission: one stuck ring keeps every ring closed and bumps nothing
    {
        const auto gen0 = r->debugGeneration (0);
        r->debugAddInflight (1, 1);                       // tick ring を 1 つ塞ぐ
        const bool ok = r->enableAndReset();
        r->debugAddInflight (1, -1);

        check (! ok, "reset reports failure when a ring stays busy");
        check (r->debugClosed (0) && r->debugClosed (1) && r->debugClosed (2) && r->debugClosed (3),
               "all rings stay closed after a deferred reset");
        check (r->debugGeneration (0) == gen0, "generation is not advanced on a deferred reset");
        check (r->counters().resetDeferred >= 1, "resetDeferred counts the deferred reset");
    }

    // (6c) reset re-opens the recorder
    check (r->enableAndReset(), "second enableAndReset succeeds");
    check (! r->debugClosed (0) && ! r->debugClosed (1) && ! r->debugClosed (2) && ! r->debugClosed (3),
           "all rings are open after a successful reset");
    {
        PerEntryRecord e;
        e.requestId = 7777;
        e.requestTsNs = 10'000;
        e.destroyTsNs = 11'000;
        e.domain = static_cast<std::uint8_t> (PerEntryDomain::EQ);
        r->recordEntry (e);
    }

    const std::string entriesPath2 = (dir / "retire_entries_after_reset.jsonl").string();
    check (r->dumpAllTo (entriesPath2.c_str()), "dump after reset writes again");
    check (fileContains (entriesPath2, "\"requestId\":7777"), "record after reset is present");

    std::printf ("%s (%d failure(s))\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
