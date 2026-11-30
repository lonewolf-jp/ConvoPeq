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
#include <chrono>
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

std::string joinPath (const std::filesystem::path& dir, const char* name)
{
    return (dir / name).string();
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

    // (6a) EBR split: sample と publish を時刻順に統合し、最初の真の直前の偽から lag を出す
    {
        check (r->enableAndReset(), "reopen before the EBR synthesis");
        PerEntryRecord e;
        e.requestId = 5001;
        e.epoch = 5;
        e.requestTsNs = 900'000;
        e.publishedTsNs = 950'000;
        e.t0Source = static_cast<std::uint8_t> (PerEntryT0Source::Published);
        e.firstScanTsNs = 1'000'000;
        e.minReaderEpochAtScan = 5;          // 偽
        e.destroyTsNs = 2'000'000;
        e.domain = static_cast<std::uint8_t> (PerEntryDomain::EngineISR);
        e.path = 3;
        r->recordEntry (e);

        auto sample = [r] (std::uint64_t ts, std::uint64_t minReader) {
            PerSampleRecord s;
            s.tsNs = ts;
            s.minReaderEpoch = minReader;
            s.currentEpoch = 6;
            s.currentEpochValid = 1;
            s.domain = static_cast<std::uint8_t> (PerEntryDomain::EngineISR);
            r->recordSample (s);
        };
        sample (1'100'000, 5);   // 偽
        sample (1'300'000, 4);   // 真の後ろの偽（無視されること）

        auto publish = [r] (std::uint64_t ts, std::uint64_t after, std::uint64_t minReaderAfter) {
            PerPublishRecord p;
            p.publishIndex = 1;
            p.tsNs = ts;
            p.epochBefore = after - 1;
            p.epochAfter = after;
            p.minReaderEpochAfter = minReaderAfter;
            p.domain = static_cast<std::uint8_t> (PerEntryDomain::EngineISR);
            r->recordPublish (p);
        };
        publish (1'150'000, 6, 6);   // 最初の真（sample より前）

        const std::string path = (dir / "retire_entries_ebr.jsonl").string();
        check (r->dumpAllTo (path.c_str()), "dump for EBR split");

        std::ifstream in (path.c_str());
        std::string line;
        bool found = false;
        while (std::getline (in, line))
        {
            if (line.find ("\"requestId\":5001") == std::string::npos)
                continue;
            found = true;
            const auto value = [&line] (const char* key) -> unsigned long long {
                const std::string k (key);
                const auto pos = line.find (k);
                if (pos == std::string::npos)
                    return 0;
                const auto colon = line.find (':', pos + k.size());
                return std::strtoull (line.c_str() + colon + 1, nullptr, 10);
            };
            check (value ("\"ebrWaitNs\"") == 150'000ull, "ebrWait uses the first true observation (publish)");
            check (value ("\"safeObservationLagNs\"") == 50'000ull, "lag uses the last false before the first true");
            check (value ("\"ebrPublishWaitNs\"") == 150'000ull, "publish wait is measured from firstScan");
            check (value ("\"observationSparse\"") == 0ull, "observationSparse is false for a 50us lag");
        }
        check (found, "EBR entry found in dump");

        // (6a-2) 50 ms / 100 ms の境界は「超」（>）で数える
        {
            check (r->enableAndReset(), "reopen before the boundary check");
            auto addEntry = [r] (std::uint64_t id, std::uint64_t latency) {
                PerEntryRecord e;
                e.requestId = id;
                e.requestTsNs = 10'000'000;
                e.destroyTsNs = 10'000'000 + latency;
                e.domain = static_cast<std::uint8_t> (PerEntryDomain::EQ);
                e.path = 3;
                r->recordEntry (e);
            };
            addEntry (6001, 50'000'000ull);      // ちょうど 50 ms -> 超過ではない
            addEntry (6002, 50'000'001ull);      // 超過
            addEntry (6003, 100'000'000ull);     // ちょうど 100 ms -> 超過ではない
            addEntry (6004, 100'000'001ull);     // 超過

            const std::string boundaryPath = (dir / "retire_entries_boundary.jsonl").string();
            check (r->dumpAllTo (boundaryPath.c_str()), "dump for the boundary check");

            std::size_t gt50 = 0;
            std::size_t gt100 = 0;
            std::size_t eqQueue = 0;
            bool exact50Seen = false;
            bool exact100Seen = false;

            std::ifstream in2 (boundaryPath.c_str());
            std::string l;
            while (std::getline (in2, l))
            {
                if (l.find ("\"domain\":\"EQ\"") == std::string::npos
                    || l.find ("\"path\":3") == std::string::npos)
                    continue;
                const auto latPos = l.find ("\"latencyNs\":");
                if (latPos == std::string::npos)
                    continue;
                const auto colon = l.find (':', latPos);
                const auto latency = std::strtoull (l.c_str() + colon + 1, nullptr, 10);
                ++eqQueue;
                if (latency > 50'000'000ull)
                    ++gt50;
                if (latency > 100'000'000ull)
                    ++gt100;
                if (latency == 50'000'000ull)
                    exact50Seen = true;
                if (latency == 100'000'000ull)
                    exact100Seen = true;
            }

            check (exact50Seen && exact100Seen, "boundary entries are present in the dump");

            std::ifstream sum (joinPath (dir, "retire_split_summary.json").c_str());
            std::string sline ((std::istreambuf_iterator<char> (sum)),
                               std::istreambuf_iterator<char>());

            const auto readSummaryNumber = [&sline] (const char* key) -> unsigned long long {
                const std::string k (key);
                const auto pos = sline.find (k);
                if (pos == std::string::npos)
                    return 0;
                const auto colon = sline.find (':', pos + k.size());
                return std::strtoull (sline.c_str() + colon + 1, nullptr, 10);
            };

            check (readSummaryNumber ("\"queueCount\"") == eqQueue,
                   "summary queueCount matches the JSONL");
            check (readSummaryNumber ("\"queueOver50ms\"") == gt50,
                   "summary queueOver50ms counts strictly greater than 50 ms");
            check (readSummaryNumber ("\"queueOver100ms\"") == gt100,
                   "summary queueOver100ms counts strictly greater than 100 ms");
            check (readSummaryNumber ("\"sampleRingCapacity\"") == 262'144ull,
                   "sample ring capacity is 262144 per ring");
            check (readSummaryNumber ("\"safeObservationLagMeasuredCount\"") >= 1ull,
                   "measured lag count is reported");

            // (6a-3) 同時刻の偽・真は lag = 0 の有効値になる（v6.7 の同時刻規則）
            {
                check (r->enableAndReset(), "reopen before the zero-lag case");
                PerEntryRecord e;
                e.requestId = 7001;
                e.epoch = 9;
                e.requestTsNs = 20'000'000;
                e.publishedTsNs = 20'000'100;
                e.t0Source = static_cast<std::uint8_t> (PerEntryT0Source::Published);
                e.firstScanTsNs = 21'000'000;
                e.minReaderEpochAtScan = 9;      // 偽
                e.destroyTsNs = 22'000'000;
                e.domain = static_cast<std::uint8_t> (PerEntryDomain::EQ);
                e.path = 3;
                r->recordEntry (e);

                PerSampleRecord s;
                s.tsNs = 21'000'500;
                s.minReaderEpoch = 9;            // 偽（真と同時刻）
                s.domain = static_cast<std::uint8_t> (PerEntryDomain::EQ);
                r->recordSample (s);

                PerPublishRecord p;
                p.publishIndex = 2;
                p.tsNs = 21'000'500;             // 真（偽と同時刻）
                p.epochBefore = 9;
                p.epochAfter = 10;
                p.minReaderEpochAfter = 10;
                p.domain = static_cast<std::uint8_t> (PerEntryDomain::EQ);
                r->recordPublish (p);

                const std::string zeroPath = (dir / "retire_entries_zero_lag.jsonl").string();
                check (r->dumpAllTo (zeroPath.c_str()), "dump for the zero-lag case");

                bool zeroSeen = false;
                std::size_t lagValidCount = 0;
                std::ifstream zin (zeroPath.c_str());
                std::string zl;
                while (std::getline (zin, zl))
                {
                    if (zl.find ("\"safeObservationLagValid\":true") != std::string::npos)
                        ++lagValidCount;
                    if (zl.find ("\"requestId\":7001") == std::string::npos)
                        continue;
                    zeroSeen = true;
                    const auto lagPos = zl.find ("\"safeObservationLagNs\":");
                    const auto colon = zl.find (':', lagPos);
                    const auto lag = std::strtoull (zl.c_str() + colon + 1, nullptr, 10);
                    check (lag == 0ull, "same-timestamp false and true give a valid zero lag");
                }
                check (zeroSeen, "zero-lag entry found");

                std::ifstream zsum (joinPath (dir, "retire_split_summary.json").c_str());
                std::string zs ((std::istreambuf_iterator<char> (zsum)),
                                std::istreambuf_iterator<char>());
                const auto readSum = [&zs] (const char* key) -> unsigned long long {
                    const std::string k (key);
                    const auto pos = zs.find (k);
                    if (pos == std::string::npos)
                        return 0;
                    const auto c = zs.find (':', pos + k.size());
                    return std::strtoull (zs.c_str() + c + 1, nullptr, 10);
                };
                check (readSum ("\"safeObservationLagMeasuredCount\"") == lagValidCount,
                       "measured lag count equals the valid entries in the JSONL (zero included)");
                check (zs.find ("\"safeObservationLag\": {\"p50\": null") == std::string::npos,
                       "lag statistics are no longer null once a zero is measured");
            }
        }

        // dump は記録を閉じるので、以降のテストのために開き直す
        check (r->enableAndReset(), "reopen after EBR dump");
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

    // (6b-2) 全リングを塞いだときの待機は全体で 1 つの 50 ms 期限に収まる
    {
        for (int k = 0; k < 4; ++k)
            r->debugAddInflight (k, 1);

        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = r->enableAndReset();
        const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();

        for (int k = 0; k < 4; ++k)
            r->debugAddInflight (k, -1);

        check (! ok, "reset fails when every ring stays busy");
        check (elapsedMs >= 30 && elapsedMs < 150,
               "reset waits one shared 50 ms deadline, not 50 ms per ring");

        // 解放してから再開できる
        check (r->enableAndReset(), "reset succeeds after the rings become idle");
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
