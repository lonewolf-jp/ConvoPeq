/*
    RetirePerEntryDump.cpp
    ---------------------------------------------------------------------------
    per-entry 計測の出力（非 RT・shutdown 後に 1 回）。

    リングの記録そのものはヘッダ側の inline 実装にある。このファイルは
    「停止 → 読み出し → 導出 → JSON Lines / summary の書き出し」だけを持つ。
*/

#include "RetirePerEntryRecorder.h"
#include "../DeferredDeletionQueue.h"   // consumer claim の取得失敗回数（診断のみ）

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace convo::isr
{

namespace
{
constexpr const char* kOutEnv = "CONVOPEQ_RETIRE_RING_OUT";
constexpr const char* kDefaultOut = "evidence/retire_entries.jsonl";

std::string envOr (const char* name, const char* fallback)
{
    const char* v = std::getenv (name);
    return (v != nullptr && v[0] != '\0') ? std::string (v) : std::string (fallback);
}

std::string directoryOf (const std::string& path)
{
    const auto slash = path.find_last_of ("/\\");
    if (slash == std::string::npos)
        return std::string (".");
    if (slash == 0)
        return path.substr (0, 1);
    return path.substr (0, slash);
}

std::string joinPath (const std::string& dir, const char* name)
{
    if (dir.empty() || dir == ".")
        return std::string (name);
    const char last = dir.back();
    if (last == '/' || last == '\\')
        return dir + name;
    return dir + "/" + name;
}

void ensureDirectory (const std::string& dir)
{
    if (dir.empty() || dir == ".")
        return;

    std::string partial;
    for (std::size_t i = 0; i < dir.size(); ++i)
    {
        const char c = dir[i];
        partial.push_back (c);
        if (c != '/' && c != '\\')
            continue;
        if (partial.size() <= 1)
            continue;
#if defined(_WIN32)
        (void) std::system (("if not exist \"" + partial + "\" mkdir \"" + partial + "\" >NUL 2>NUL").c_str());
#else
        (void) std::system (("mkdir -p \"" + partial + "\" >/dev/null 2>&1").c_str());
#endif
    }
#if defined(_WIN32)
    (void) std::system (("if not exist \"" + dir + "\" mkdir \"" + dir + "\" >NUL 2>NUL").c_str());
#else
    (void) std::system (("mkdir -p \"" + dir + "\" >/dev/null 2>&1").c_str());
#endif
}

struct Stats
{
    std::vector<std::uint64_t> values;

    void add (std::uint64_t v) { values.push_back (v); }

    [[nodiscard]] std::uint64_t percentile (double q) const
    {
        if (values.empty())
            return 0;
        std::vector<std::uint64_t> copy = values;
        std::sort (copy.begin(), copy.end());
        const double pos = q * static_cast<double> (copy.size() - 1);
        const auto idx = static_cast<std::size_t> (pos + 0.5);
        return copy[std::min (idx, copy.size() - 1)];
    }

    [[nodiscard]] std::uint64_t max() const
    {
        if (values.empty())
            return 0;
        return *std::max_element (values.begin(), values.end());
    }
};

struct DomainAggregate
{
    std::uint64_t count = 0;
    std::uint64_t over50ms = 0;
    std::uint64_t over100ms = 0;
    std::uint64_t queueCount = 0;
    std::uint64_t queueOver50ms = 0;
    std::uint64_t queueOver100ms = 0;
    Stats latency;
    Stats enqueueDelay;
    Stats driverWait;
    Stats scanToDestroy;
    Stats queueLatency;
    Stats ebrWait;
    Stats ebrPublishWait;
    Stats ebrReaderWait;
    Stats execWait;
};

// キューと同じ wrap-safe 比較（epoch は周回する）
bool isOlderThan (std::uint64_t a, std::uint64_t b) noexcept
{
    return static_cast<std::int64_t> (a - b) < 0;
}

struct EbrViews
{
    std::vector<PerPublishRecord> publishes;
    std::vector<PerSampleRecord> samples;
};

struct EbrSplit
{
    std::uint64_t safeTs = 0;
    std::uint64_t tPub = 0;
    std::uint64_t ebrWait = 0;
    std::uint64_t ebrPublishWait = 0;
    std::uint64_t ebrReaderWait = 0;
    std::uint64_t execWait = 0;
    bool safeAtDestroyOnly = false;
    bool safeWithoutPublish = false;
    std::uint64_t safeObservationLag = 0;
    bool safeObservationLagValid = false;
    bool observationSparse = false;
};

// タイマー周期の設定値と許容（spec 5.1。出力にも書く）
constexpr std::uint64_t kTimerPeriodNs = 100'000'000ull;
constexpr std::uint64_t kTimerToleranceNs = 5'000'000ull;

// 5.5: 同じ domain の観測だけを使う。sample と publish を時刻順に統合し、
// 「最初に真を観測した時刻」と「その直前の偽観測」から lag を求める。
EbrSplit deriveEbr (const PerEntryRecord& e, const EbrViews& v)
{
    EbrSplit s;

    if (e.firstScanTsNs == 0u)
        return s;   // 未走査は分解しない

    struct Observation
    {
        std::uint64_t ts;
        bool isSafe;
    };

    std::vector<Observation> obs;
    obs.reserve (v.samples.size() + v.publishes.size() + 1);

    // 初回評価そのものも観測点
    obs.push_back ({ e.firstScanTsNs, isOlderThan (e.epoch, e.minReaderEpochAtScan) });

    for (const auto& sample : v.samples)
    {
        if (sample.domain != e.domain || sample.tsNs < e.firstScanTsNs)
            continue;
        obs.push_back ({ sample.tsNs, isOlderThan (e.epoch, sample.minReaderEpoch) });
    }

    for (const auto& p : v.publishes)
    {
        if (p.domain != e.domain || p.tsNs < e.firstScanTsNs)
            continue;
        obs.push_back ({ p.tsNs, isOlderThan (e.epoch, p.minReaderEpochAfter) });
    }

    std::sort (obs.begin(), obs.end(),
               [] (const Observation& a, const Observation& b) { return a.ts < b.ts; });

    // 2 段階で求める（同時刻の並び順に依存しないようにする）。
    //   1) 最初に真を観測した時刻 safeTs
    //   2) safeTs より前にある最後の偽観測
    std::uint64_t safeTs = 0;
    bool safeFound = false;
    for (const auto& o : obs)
    {
        if (o.isSafe && (! safeFound || o.ts < safeTs))
        {
            safeTs = o.ts;
            safeFound = true;
        }
    }

    std::uint64_t lastFalseTs = 0;
    bool lastFalseFound = false;
    if (safeFound)
    {
        for (const auto& o : obs)
        {
            // 同時刻の偽・真は「差 0」として有効値にする（v6.7 の同時刻規則）。
            // 真より後の偽は候補にしないため、上限は safeTs（同時刻を含む）。
            if (! o.isSafe && o.ts <= safeTs && (! lastFalseFound || o.ts > lastFalseTs))
            {
                lastFalseTs = o.ts;
                lastFalseFound = true;
            }
        }
    }

    if (! safeFound)
    {
        safeTs = e.destroyTsNs;   // 破棄時点では条件が真（過大評価）
        s.safeAtDestroyOnly = true;
    }

    // 直前に偽だった観測から安全成立までのずれ（観測の粗さ・spec 5.5）。
    if (safeFound && lastFalseFound && safeTs >= lastFalseTs)
    {
        s.safeObservationLag = safeTs - lastFalseTs;
        s.safeObservationLagValid = true;
        s.observationSparse = (s.safeObservationLag > kTimerPeriodNs + kTimerToleranceNs);
    }

    // 公開が必要だった場合の tPub
    std::uint64_t tPub = 0;
    bool pubFound = false;
    if (e.currentEpochValid != 0 && isOlderThan (e.epoch, e.currentEpochAtScan))
    {
        tPub = e.firstScanTsNs;
        pubFound = true;
    }

    for (const auto& p : v.publishes)
    {
        if (p.domain != e.domain || p.tsNs < e.firstScanTsNs)
            continue;
        if (! isOlderThan (e.epoch, p.epochAfter))
            continue;
        if (! pubFound || p.tsNs < tPub)
        {
            tPub = p.tsNs;
            pubFound = true;
        }
    }

    s.safeTs = safeTs;
    s.ebrWait = (safeTs >= e.firstScanTsNs) ? (safeTs - e.firstScanTsNs) : 0u;

    if (pubFound && tPub <= safeTs)
    {
        s.tPub = tPub;
        s.ebrPublishWait = (tPub >= e.firstScanTsNs) ? (tPub - e.firstScanTsNs) : 0u;
        s.ebrReaderWait = safeTs - tPub;
    }
    else
    {
        s.ebrPublishWait = 0u;
        s.ebrReaderWait = s.ebrWait;   // 公開を待たずに追い越した／取りこぼした
        s.safeWithoutPublish = true;
    }

    s.execWait = (e.destroyTsNs >= safeTs) ? (e.destroyTsNs - safeTs) : 0u;
    return s;
}

const char* domainName (std::uint8_t d)
{
    switch (static_cast<PerEntryDomain> (d))
    {
        case PerEntryDomain::EngineISR: return "EngineISR";
        case PerEntryDomain::EQ:        return "EQ";
        case PerEntryDomain::Unknown:   return "unknown";
        default:                        return "unstamped";
    }
}
} // namespace

bool RetirePerEntryRecorder::dumpAll() noexcept
{
    // 1 実行につき 1 回だけ書く（shutdown 経路が複数回呼ばれても上書きしない）。
    if (convo::consumeAtomic (dumpedRuns_, std::memory_order_acquire) != 0)
        return true;

    return dumpAllTo (envOr (kOutEnv, kDefaultOut).c_str());
}

bool RetirePerEntryRecorder::dumpAllTo (const char* entriesPath) noexcept
{
    if (resetCount_.load (std::memory_order_relaxed) == 0)
        return false;

    closeForDump();

    const std::string outPath = (entriesPath != nullptr && entriesPath[0] != '\0')
                                    ? std::string (entriesPath)
                                    : std::string (kDefaultOut);
    const std::string dir = directoryOf (outPath);
    ensureDirectory (dir);

    std::vector<PerEntryRecord> entryRecords;
    entryRecords.reserve (kEntryRings * 64);

    forEachEntry ([&entryRecords] (const PerEntryRecord& r, std::size_t) {
        entryRecords.push_back (r);
    });

    // 並び順: effectiveT0 → requestId（spec 4）
    std::sort (entryRecords.begin(), entryRecords.end(),
               [] (const PerEntryRecord& a, const PerEntryRecord& b) {
                   const std::uint64_t ta = (a.t0Source == static_cast<std::uint8_t> (PerEntryT0Source::Published))
                                                ? a.publishedTsNs : a.requestTsNs;
                   const std::uint64_t tb = (b.t0Source == static_cast<std::uint8_t> (PerEntryT0Source::Published))
                                                ? b.publishedTsNs : b.requestTsNs;
                   if (ta != tb)
                       return ta < tb;
                   return a.requestId < b.requestId;
               });

    std::ofstream entriesFile (outPath.c_str(), std::ios::binary | std::ios::trunc);
    if (! entriesFile)
        return false;

    EbrViews views;
    forEachPublish ([&views] (const PerPublishRecord& p, std::size_t) {
        views.publishes.push_back (p);
    });
    forEachSample ([&views] (const PerSampleRecord& s, std::size_t) {
        views.samples.push_back (s);
    });

    DomainAggregate eqAgg;
    DomainAggregate isrAgg;
    std::uint64_t safeAtDestroyOnly = 0;
    std::uint64_t safeWithoutPublish = 0;
    std::uint64_t observationSparse = 0;
    std::uint64_t safeObservationLagMeasured = 0;
    Stats safeObservationLag;
    std::uint64_t t0Published = 0;
    std::uint64_t t0Rt = 0;
    std::uint64_t t0Request = 0;

    char line[1200];
    for (const auto& e : entryRecords)
    {
        const bool hasPublished = (e.t0Source == static_cast<std::uint8_t> (PerEntryT0Source::Published));
        const std::uint64_t t0 = hasPublished ? e.publishedTsNs : e.requestTsNs;
        const std::uint64_t latency = (e.destroyTsNs >= e.requestTsNs) ? (e.destroyTsNs - e.requestTsNs) : 0;
        const std::uint64_t enqueueDelay = (hasPublished && e.publishedTsNs >= e.requestTsNs)
                                               ? (e.publishedTsNs - e.requestTsNs) : 0;
        const std::uint64_t driverWait = (e.firstScanTsNs >= t0) ? (e.firstScanTsNs - t0) : 0;
        const EbrSplit ebr = deriveEbr (e, views);
        if (ebr.safeAtDestroyOnly)
            ++safeAtDestroyOnly;
        if (ebr.safeWithoutPublish)
            ++safeWithoutPublish;
        if (ebr.observationSparse)
            ++observationSparse;
        if (ebr.safeObservationLagValid)
        {
            ++safeObservationLagMeasured;
            safeObservationLag.add (ebr.safeObservationLag);   // 0 も実測値として含める
        }
        // 未走査（firstScanTs == 0）は差分を出さない。0 を欠測の番兵にしないため、
        // ここでは「未走査」を 0 として出力し、集計では scanned と分けて扱う。
        const bool scanned = (e.firstScanTsNs != 0u);
        const std::uint64_t scanToDestroy = (scanned && e.destroyTsNs >= e.firstScanTsNs)
                                                ? (e.destroyTsNs - e.firstScanTsNs) : 0;

        if (hasPublished)
            ++t0Published;
        else if (e.t0Source == static_cast<std::uint8_t> (PerEntryT0Source::RtRequest))
            ++t0Rt;
        else
            ++t0Request;

        DomainAggregate& agg = (e.domain == static_cast<std::uint8_t> (PerEntryDomain::EQ)) ? eqAgg : isrAgg;
        ++agg.count;
        if (latency > 50'000'000ull)     // 「50 ms 超」（境界値は含めない）
            ++agg.over50ms;
        if (latency > 100'000'000ull)    // 「100 ms 超」
            ++agg.over100ms;
        if (e.path == 3u)   // Path::Queue（EQ の分母）
        {
            ++agg.queueCount;
            if (latency > 50'000'000ull)
                ++agg.queueOver50ms;
            if (latency > 100'000'000ull)
                ++agg.queueOver100ms;
            agg.queueLatency.add (latency);
        }
        agg.latency.add (latency);
        if (hasPublished)
            agg.enqueueDelay.add (enqueueDelay);
        agg.driverWait.add (driverWait);
        agg.scanToDestroy.add (scanToDestroy);
        if (e.firstScanTsNs != 0u)
        {
            agg.ebrWait.add (ebr.ebrWait);
            agg.ebrPublishWait.add (ebr.ebrPublishWait);
            agg.ebrReaderWait.add (ebr.ebrReaderWait);
            agg.execWait.add (ebr.execWait);
        }

        std::snprintf (line, sizeof (line),
                       "{\"requestId\":%llu,\"domain\":\"%s\",\"domainId\":%u,\"path\":%u,\"epoch\":%llu,"
                       "\"requestTsNs\":%llu,\"publishedTsNs\":%llu,\"t0Source\":%u,\"effectiveT0Ns\":%llu,"
                       "\"firstScanTsNs\":%llu,\"minReaderEpochAtScan\":%llu,\"currentEpochAtScan\":%llu,"
                       "\"currentEpochValid\":%u,\"scanThread\":%u,\"destroyTsNs\":%llu,"
                       "\"latencyNs\":%llu,\"enqueueDelayNs\":%llu,\"driverWaitNs\":%llu,"
                       "\"scanned\":%s,\"scanToDestroyNs\":%llu,\"enqueueDelayMeasured\":%s,"
                       "\"ebrWaitNs\":%llu,\"ebrPublishWaitNs\":%llu,\"ebrReaderWaitNs\":%llu,"
                       "\"execWaitNs\":%llu,\"safeAtDestroyOnly\":%s,\"safeWithoutPublish\":%s,"
                       "\"safeObservationLagNs\":%llu,\"safeObservationLagValid\":%s,"
                       "\"observationSparse\":%s}\n",
                       static_cast<unsigned long long> (e.requestId),
                       domainName (e.domain),
                       static_cast<unsigned> (e.domain),
                       static_cast<unsigned> (e.path),
                       static_cast<unsigned long long> (e.epoch),
                       static_cast<unsigned long long> (e.requestTsNs),
                       static_cast<unsigned long long> (e.publishedTsNs),
                       static_cast<unsigned> (e.t0Source),
                       static_cast<unsigned long long> (t0),
                       static_cast<unsigned long long> (e.firstScanTsNs),
                       static_cast<unsigned long long> (e.minReaderEpochAtScan),
                       static_cast<unsigned long long> (e.currentEpochAtScan),
                       static_cast<unsigned> (e.currentEpochValid),
                       static_cast<unsigned> (e.scanThread),
                       static_cast<unsigned long long> (e.destroyTsNs),
                       static_cast<unsigned long long> (latency),
                       static_cast<unsigned long long> (enqueueDelay),
                       static_cast<unsigned long long> (driverWait),
                       scanned ? "true" : "false",
                       static_cast<unsigned long long> (scanToDestroy),
                       hasPublished ? "true" : "false",
                       static_cast<unsigned long long> (ebr.ebrWait),
                       static_cast<unsigned long long> (ebr.ebrPublishWait),
                       static_cast<unsigned long long> (ebr.ebrReaderWait),
                       static_cast<unsigned long long> (ebr.execWait),
                       ebr.safeAtDestroyOnly ? "true" : "false",
                       ebr.safeWithoutPublish ? "true" : "false",
                       static_cast<unsigned long long> (ebr.safeObservationLag),
                       ebr.safeObservationLagValid ? "true" : "false",
                       ebr.observationSparse ? "true" : "false");
        entriesFile << line;
    }
    entriesFile.close();

    // --- 他のリング ---------------------------------------------------------
    std::ofstream ticksFile (joinPath (dir, "retire_ticks.jsonl").c_str(), std::ios::binary | std::ios::trunc);
    std::uint64_t tickCount = 0;
    forEachTick ([&ticksFile, &tickCount] (const PerTickRecord& t, std::size_t) {
        ++tickCount;
        char l[384];
        std::snprintf (l, sizeof (l),
                       "{\"tickIndex\":%llu,\"tsNs\":%llu,\"prevTsNs\":%llu,\"intervalNs\":%llu,"
                       "\"domain\":%u,\"scanStartTsNs\":%llu,\"scanEndTsNs\":%llu,\"entriesScanned\":%u,"
                       "\"stopReason\":%u,\"headId\":%llu,\"minReaderEpochAtScan\":%llu,\"currentEpochAtScan\":%llu}\n",
                       static_cast<unsigned long long> (t.tickIndex),
                       static_cast<unsigned long long> (t.tsNs),
                       static_cast<unsigned long long> (t.prevTsNs),
                       static_cast<unsigned long long> (t.intervalNs),
                       static_cast<unsigned> (t.domain),
                       static_cast<unsigned long long> (t.scanStartTsNs),
                       static_cast<unsigned long long> (t.scanEndTsNs),
                       static_cast<unsigned> (t.entriesScanned),
                       static_cast<unsigned> (t.stopReason),
                       static_cast<unsigned long long> (t.headId),
                       static_cast<unsigned long long> (t.minReaderEpochAtScan),
                       static_cast<unsigned long long> (t.currentEpochAtScan));
        ticksFile << l;
    });
    ticksFile.close();

    std::ofstream publishesFile (joinPath (dir, "retire_publishes.jsonl").c_str(), std::ios::binary | std::ios::trunc);
    std::uint64_t publishCount = 0;
    forEachPublish ([&publishesFile, &publishCount] (const PerPublishRecord& p, std::size_t) {
        ++publishCount;
        char l[384];
        std::snprintf (l, sizeof (l),
                       "{\"publishIndex\":%llu,\"domain\":%u,\"tsNs\":%llu,\"epochBefore\":%llu,"
                       "\"epochAfter\":%llu,\"reason\":%u,\"source\":%u,\"minReaderEpochAfter\":%llu,"
                       "\"headIdAtPublish\":%llu}\n",
                       static_cast<unsigned long long> (p.publishIndex),
                       static_cast<unsigned> (p.domain),
                       static_cast<unsigned long long> (p.tsNs),
                       static_cast<unsigned long long> (p.epochBefore),
                       static_cast<unsigned long long> (p.epochAfter),
                       static_cast<unsigned> (p.reason),
                       static_cast<unsigned> (p.source),
                       static_cast<unsigned long long> (p.minReaderEpochAfter),
                       static_cast<unsigned long long> (p.headIdAtPublish));
        publishesFile << l;
    });
    publishesFile.close();

    std::ofstream samplesFile (joinPath (dir, "retire_safety_samples.jsonl").c_str(), std::ios::binary | std::ios::trunc);
    std::uint64_t sampleCount = 0;
    forEachSample ([&samplesFile, &sampleCount] (const PerSampleRecord& s, std::size_t) {
        ++sampleCount;
        char l[256];
        std::snprintf (l, sizeof (l),
                       "{\"tsNs\":%llu,\"domain\":%u,\"minReaderEpoch\":%llu,\"currentEpoch\":%llu,"
                       "\"currentEpochValid\":%u,\"scanThread\":%u,\"headPresent\":%u,"
                       "\"headId\":%llu,\"headEpoch\":%llu}\n",
                       static_cast<unsigned long long> (s.tsNs),
                       static_cast<unsigned> (s.domain),
                       static_cast<unsigned long long> (s.minReaderEpoch),
                       static_cast<unsigned long long> (s.currentEpoch),
                       static_cast<unsigned> (s.currentEpochValid),
                       static_cast<unsigned> (s.scanThread),
                       static_cast<unsigned> (s.headPresent),
                       static_cast<unsigned long long> (s.headId),
                       static_cast<unsigned long long> (s.headEpoch));
        samplesFile << l;
    });
    samplesFile.close();

    // --- summary ------------------------------------------------------------
    const Counters c = counters();
    dumpedRuns_.fetch_add (1, std::memory_order_relaxed);

    std::ofstream summary (joinPath (dir, "retire_split_summary.json").c_str(), std::ios::binary | std::ios::trunc);
    if (summary)
    {
        summary << "{\n";
        summary << "  \"specVersion\": \"v6.6\",\n";
        summary << "  \"entries\": " << entryRecords.size() << ",\n";
        summary << "  \"ticks\": " << tickCount << ",\n";
        summary << "  \"publishes\": " << publishCount << ",\n";
        summary << "  \"samples\": " << sampleCount << ",\n";
        summary << "  \"t0Source\": {\"published\": " << t0Published
                << ", \"rtRequest\": " << t0Rt
                << ", \"requestOnly\": " << t0Request << "},\n";
        summary << "  \"publishTsMissing\": " << c.publishTsMissing << ",\n";
        summary << "  \"currentEpochMissing\": " << c.currentEpochMissing << ",\n";
        summary << "  \"publishedOrderErrors\": " << c.publishedOrderErrors << ",\n";
        summary << "  \"writerOverflow\": " << c.writerOverflow << ",\n";
        summary << "  \"publishIndexExhausted\": " << c.publishIndexExhausted << ",\n";
        summary << "  \"allocFailed\": " << c.allocFailed << ",\n";
        summary << "  \"resetDeferred\": " << c.resetDeferred << ",\n";
        summary << "  \"resetCount\": " << c.resetCount << ",\n";
        summary << "  \"dropped\": {\"entries\": " << c.droppedEntries
                << ", \"ticks\": " << c.droppedTicks
                << ", \"publishes\": " << c.droppedPublishes
                << ", \"samples\": " << c.droppedSamples << "},\n";
        summary << "  \"skippedAtDump\": " << c.skippedAtDump << ",\n";
        summary << "  \"tickSplitAvailable\": false,\n";
        // consumer claim を取れなかった回数（reclaim と peekHead の合計・プロセス全体）。
        summary << "  \"consumerClaimBusy\": "
                << DeferredDeletionQueue::consumerClaimBusyCount() << ",\n";
        summary << "  \"consumerClaimBusyReclaim\": "
                << DeferredDeletionQueue::consumerClaimBusyReclaim() << ",\n";
        summary << "  \"consumerClaimBusyPeek\": "
                << DeferredDeletionQueue::consumerClaimBusyPeek() << ",\n";

        // sample リングごとの書き込み・保持・破棄（容量判断の材料）。
        summary << "  \"sampleRings\": [";
        std::uint64_t sampleWritesTotal = 0;
        std::uint64_t sampleRetained = 0;
        for (std::size_t i = 0; i < RetirePerEntryRecorder::sampleRingCount(); ++i)
        {
            const auto st = sampleRingStat (i);
            sampleWritesTotal += st.totalWrites;
            sampleRetained += st.retained;
            if (i != 0)
                summary << ", ";
            summary << "{\"ring\": " << i
                    << ", \"totalWrites\": " << st.totalWrites
                    << ", \"retained\": " << st.retained
                    << ", \"dropped\": " << st.dropped << "}";
        }
        summary << "],\n";
        summary << "  \"sampleWritesTotal\": " << sampleWritesTotal << ",\n";
        summary << "  \"sampleRetained\": " << sampleRetained << ",\n";
        summary << "  \"safeAtDestroyOnly\": " << safeAtDestroyOnly << ",\n";
        summary << "  \"safeWithoutPublish\": " << safeWithoutPublish << ",\n";
        summary << "  \"observationSparse\": " << observationSparse << ",\n";
        summary << "  \"safeObservationLagMeasuredCount\": " << safeObservationLagMeasured << ",\n";
        summary << "  \"safeObservationLag\": {";
        if (safeObservationLagMeasured == 0)
            summary << "\"p50\": null, \"p95\": null, \"max\": null";
        else
            summary << "\"p50\": " << safeObservationLag.percentile (0.5)
                    << ", \"p95\": " << safeObservationLag.percentile (0.95)
                    << ", \"max\": " << safeObservationLag.max();
        summary << "},\n";
        summary << "  \"sampleRingCapacity\": " << RetirePerEntryRecorder::kSampleCapacity << ",\n";
        summary << "  \"sampleRingBytes\": " << RetirePerEntryRecorder::kSampleRingBytes << ",\n";
        summary << "  \"timerPeriodNs\": " << kTimerPeriodNs
                << ", \"timerToleranceNs\": " << kTimerToleranceNs << ",\n";

        for (const auto& pair : { std::pair<const char*, const DomainAggregate*> ("EQ", &eqAgg),
                                  std::pair<const char*, const DomainAggregate*> ("EngineISR", &isrAgg) })
        {
            const DomainAggregate& a = *pair.second;
            summary << "  \"domain_" << pair.first << "\": {\"count\": " << a.count
                    << ", \"over50ms\": " << a.over50ms
                    << ", \"over100ms\": " << a.over100ms
                    << ", \"queueCount\": " << a.queueCount
                    << ", \"queueOver50ms\": " << a.queueOver50ms
                    << ", \"queueOver100ms\": " << a.queueOver100ms
                    << ", \"queueLatency\": {\"p50\": " << a.queueLatency.percentile (0.5)
                    << ", \"p95\": " << a.queueLatency.percentile (0.95)
                    << ", \"p99\": " << a.queueLatency.percentile (0.99)
                    << ", \"max\": " << a.queueLatency.max() << "}"
                    << ", \"latency\": {\"p50\": " << a.latency.percentile (0.5)
                    << ", \"p95\": " << a.latency.percentile (0.95)
                    << ", \"p99\": " << a.latency.percentile (0.99)
                    << ", \"max\": " << a.latency.max() << "}"
                    << ", \"driverWait\": {\"p50\": " << a.driverWait.percentile (0.5)
                    << ", \"p95\": " << a.driverWait.percentile (0.95)
                    << ", \"p99\": " << a.driverWait.percentile (0.99)
                    << ", \"max\": " << a.driverWait.max() << "}"
                    << ", \"enqueueDelay\": {\"p50\": " << a.enqueueDelay.percentile (0.5)
                    << ", \"p95\": " << a.enqueueDelay.percentile (0.95)
                    << ", \"p99\": " << a.enqueueDelay.percentile (0.99)
                    << ", \"max\": " << a.enqueueDelay.max() << "}"
                    << ", \"ebrWait\": {\"p50\": " << a.ebrWait.percentile (0.5)
                    << ", \"p95\": " << a.ebrWait.percentile (0.95)
                    << ", \"p99\": " << a.ebrWait.percentile (0.99)
                    << ", \"max\": " << a.ebrWait.max() << "}"
                    << ", \"ebrPublishWait\": {\"p50\": " << a.ebrPublishWait.percentile (0.5)
                    << ", \"p95\": " << a.ebrPublishWait.percentile (0.95)
                    << ", \"max\": " << a.ebrPublishWait.max() << "}"
                    << ", \"ebrReaderWait\": {\"p50\": " << a.ebrReaderWait.percentile (0.5)
                    << ", \"p95\": " << a.ebrReaderWait.percentile (0.95)
                    << ", \"max\": " << a.ebrReaderWait.max() << "}"
                    << ", \"execWait\": {\"p50\": " << a.execWait.percentile (0.5)
                    << ", \"p95\": " << a.execWait.percentile (0.95)
                    << ", \"max\": " << a.execWait.max() << "}"
                    << ", \"scanToDestroy\": {\"p50\": " << a.scanToDestroy.percentile (0.5)
                    << ", \"p95\": " << a.scanToDestroy.percentile (0.95)
                    << ", \"p99\": " << a.scanToDestroy.percentile (0.99)
                    << ", \"max\": " << a.scanToDestroy.max() << "}},\n";
        }

        summary << "  \"tickSplitUnavailableReason\": "
                   "\"scan detail requires a return value from tryReclaim (not in the approved file list)\"\n";
        summary << "}\n";
    }

    return true;
}

} // namespace convo::isr
