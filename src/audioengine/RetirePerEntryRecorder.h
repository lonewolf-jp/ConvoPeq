/*
    RetirePerEntryRecorder.h
    ---------------------------------------------------------------------------
    退役遅延の per-entry 計測（EQ と EngineISR の分離）— v6.6 承認仕様の実装。

    設計の要点（spec.md v6.6）:
      - eqentry / tick / publish / safety sample の 4 種類のリングを別々に持つ。
      - リングは書き手ごとに分ける（entry 8 × 1024、tick 1 × 1024、
        publish 4 × 128、sample 8 × 64）。1 本の中は単一書き手。
      - 空きリングは slotFree の CAS で取る。TLS はリング種別ごとに
        {ring, generation} を保持し、スレッド終了時は admission を通して解放する。
      - reset は「closed を立てる → 全 inflight が 0 を待つ → 世代を進める」。
        0 にならなければ世代を進めず resetDeferred を数える。
      - 記憶領域はプロセス終了まで解放しない（TLS デストラクタの寿命を保証する）。

    既存の RetireLatencyRecorder（50 ms 判定・HB 出力）とは独立した責務であり、
    そちらを置き換えない。RT スレッドからは呼ばない。
*/

#pragma once

#include "AtomicAccess.h"   // convo::consumeAtomic / publishAtomic 等（atomic dot-call を直接書かない）

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace convo::isr
{

// --- 列挙（値を変えない。末尾にのみ追加する） ------------------------------

enum class PerEntryScanThread : std::uint8_t
{
    Unknown = 0,
    CoordinatorLoop = 1,
    EngineTimerCallback = 2,
    WaitForDrain = 3,
    ReleaseResources = 4,
    Destructor = 5,
    TestHook = 6
};

enum class PerEntryStopReason : std::uint8_t
{
    NotRecorded = 0,
    ScannedToEnd = 1,
    HeadBlocked = 2,
    Budget = 3,
    NotRun = 4
};

enum class PerEntryPublishReason : std::uint8_t
{
    Unknown = 0,
    Prepare = 1,
    Release = 2,
    TimerPending = 3,
    Explicit = 4
};

enum class PerEntryPublishSource : std::uint8_t
{
    Unknown = 0,
    Bootstrap = 1,
    Executor = 2,
    Drain = 3,
    Shutdown = 4
};

// `t0` の出所（spec 2.4）
enum class PerEntryT0Source : std::uint8_t
{
    Unknown = 0,
    Published = 1,   // publishedTs を取れた
    RtRequest = 2,   // RT 経路の要求時刻で代用
    RequestOnly = 3  // 非 RT だが publishedTs を取れなかった
};

enum class PerEntryDomain : std::uint8_t
{
    Unstamped = 0,
    Unknown = 1,
    EngineISR = 2,
    EQ = 3
};

// --- ペイロード（trivially copyable。読み手は inflight==0 の後にだけ読む） ---

struct PerEntryRecord
{
    std::uint64_t requestId = 0;
    std::uint64_t epoch = 0;
    std::uint64_t requestTsNs = 0;
    std::uint64_t publishedTsNs = 0;
    std::uint64_t firstScanTsNs = 0;
    std::uint64_t minReaderEpochAtScan = 0;
    std::uint64_t currentEpochAtScan = 0;
    std::uint64_t destroyTsNs = 0;
    std::uint8_t domain = 0;
    std::uint8_t t0Source = 0;
    std::uint8_t currentEpochValid = 0;
    std::uint8_t scanThread = 0;
    std::uint8_t path = 0;
    std::uint8_t pad[3] {};
};

struct PerTickRecord
{
    std::uint64_t tickIndex = 0;
    std::uint64_t tsNs = 0;
    std::uint64_t prevTsNs = 0;
    std::uint64_t intervalNs = 0;
    std::uint64_t scanStartTsNs = 0;
    std::uint64_t scanEndTsNs = 0;
    std::uint64_t headId = 0;
    std::uint64_t minReaderEpochAtScan = 0;
    std::uint64_t currentEpochAtScan = 0;
    std::uint32_t entriesScanned = 0;
    std::uint8_t domain = 0;
    std::uint8_t stopReason = 0;
    std::uint8_t pad[2] {};
};

struct PerPublishRecord
{
    std::uint64_t publishIndex = 0;
    std::uint64_t tsNs = 0;
    std::uint64_t epochBefore = 0;
    std::uint64_t epochAfter = 0;
    std::uint64_t minReaderEpochAfter = 0;
    std::uint64_t headIdAtPublish = 0;
    std::uint8_t domain = 0;
    std::uint8_t reason = 0;
    std::uint8_t source = 0;
    std::uint8_t pad[5] {};
};

struct PerSampleRecord
{
    std::uint64_t tsNs = 0;
    std::uint64_t minReaderEpoch = 0;
    std::uint64_t currentEpoch = 0;
    std::uint64_t headId = 0;       // キュー先頭の requestId（不明は 0xFFFFFFFFFFFFFFFF、空は 0）
    std::uint64_t headEpoch = 0;    // キュー先頭の epoch（空は 0）
    std::uint8_t domain = 0;
    std::uint8_t currentEpochValid = 0;
    std::uint8_t scanThread = 0;
    std::uint8_t headPresent = 0;   // 1 = 先頭を観測した
    std::uint8_t pad[4] {};
};

static_assert (sizeof (PerSampleRecord) == 48, "PerSampleRecord size changed (capacity math)");
static_assert (sizeof (PerEntryRecord) <= 96, "PerEntryRecord size changed");

// --- Recorder ---------------------------------------------------------------

class RetirePerEntryRecorder
{
public:
    static constexpr std::uint32_t kInvalidRing = 0xFFFFFFFFu;

    static constexpr std::size_t kEntryRings = 8;
    static constexpr std::size_t kEntryCapacity = 1024;
    static constexpr std::size_t kTickRings = 1;
    static constexpr std::size_t kTickCapacity = 1024;
    static constexpr std::size_t kPublishRings = 4;
    static constexpr std::size_t kPublishCapacity = 128;
    static constexpr std::size_t kSampleRings = 8;
    // v6.7（2026-11-25 承認）: 20 秒測定を欠測なく覆う容量。1 本 2^18 件 × 8 本。
    static constexpr std::size_t kSampleCapacity = 262'144;

    // 計測有効時だけ確保する診断用メモリ（sample リング）。
    static constexpr std::uint64_t kSampleRingBytes =
        static_cast<std::uint64_t> (kSampleRings) * kSampleCapacity * 48ull;

    // 有効化されていなければ nullptr。呼出し側は必ず nullptr を許容する。
    static RetirePerEntryRecorder* instance() noexcept;

    // 確保失敗の回数（プロセス全体）。
    static std::atomic<std::uint64_t>& allocFailureCount() noexcept;

    [[nodiscard]] bool enabled() const noexcept
    {
        return convo::consumeAtomic (enabled_, std::memory_order_acquire);
    }

    // 有効化の手順（spec 4）: reset の成功確認 → closed = false
    bool enableAndReset() noexcept;

    // 停止後の 1 回の読み出し（spec 2.6）
    void closeForDump() noexcept;

    // --- 書き込み（非 RT のみ） -------------------------------------------
    void recordEntry (const PerEntryRecord& r) noexcept;
    void recordTick (const PerTickRecord& r) noexcept;
    void recordPublish (const PerPublishRecord& r) noexcept;
    void recordSample (const PerSampleRecord& r) noexcept;

    // --- 出力 ---------------------------------------------------------------
    bool dumpAll() noexcept;
    bool dumpAllTo (const char* entriesPath) noexcept;

    // --- 診断値 -------------------------------------------------------------
    struct Counters
    {
        std::uint64_t writerOverflow = 0;
        std::uint64_t resetDeferred = 0;
        std::uint64_t resetCount = 0;
        std::uint64_t publishTsMissing = 0;
        std::uint64_t currentEpochMissing = 0;
        std::uint64_t publishedOrderErrors = 0;
        std::uint64_t publishIndexExhausted = 0;
        std::uint64_t allocFailed = 0;
        std::uint64_t droppedEntries = 0;
        std::uint64_t droppedTicks = 0;
        std::uint64_t droppedPublishes = 0;
        std::uint64_t droppedSamples = 0;
        std::uint64_t skippedAtDump = 0;
        std::uint64_t dumpedRuns = 0;
    };

    [[nodiscard]] Counters counters() const noexcept;

    [[nodiscard]] static std::uint64_t steadyNowNs() noexcept
    {
        using namespace std::chrono;
        return static_cast<std::uint64_t> (
            duration_cast<nanoseconds> (steady_clock::now().time_since_epoch()).count());
    }

private:
    struct TlsHandle
    {
        // 既定メンバ初期化子（= kInvalidRing）は Clang がクラス完成後まで遅延解析する。
        // そのためクラス内の inline static thread_local の {} 初期化からは参照できず、
        // 「enclosing class の外で初期化子が必要」として拒否される（MSVC は通る）。
        // 既定コンストラクタで初期化し、値と初期化の意味は従来と同じに保つ。
        std::uint32_t ring;
        std::uint64_t generation;

        constexpr TlsHandle() noexcept
            : ring (kInvalidRing), generation (0)
        {
        }
    };

    struct EntryTls
    {
        TlsHandle h;
        ~EntryTls()
        {
            if (auto* r = RetirePerEntryRecorder::instance())
                r->releaseEntryRing (h.ring, h.generation);
        }
    };
    struct TickTls
    {
        TlsHandle h;
        ~TickTls()
        {
            if (auto* r = RetirePerEntryRecorder::instance())
                r->releaseTickRing (h.ring, h.generation);
        }
    };
    struct PublishTls
    {
        TlsHandle h;
        ~PublishTls()
        {
            if (auto* r = RetirePerEntryRecorder::instance())
                r->releasePublishRing (h.ring, h.generation);
        }
    };
    struct SampleTls
    {
        TlsHandle h;
        ~SampleTls()
        {
            if (auto* r = RetirePerEntryRecorder::instance())
                r->releaseSampleRing (h.ring, h.generation);
        }
    };

    // ★ 2026-12-01 (LINT-AE-011): ここは per-entry 計測（診断）専用の TLS で、
    //   書き込むのは NonRT の 3 経路だけである。Audio Thread からは到達しない。
    //     - recordTick   ← AudioEngine::timerCallback（Message Thread の 100 ms timer）
    //     - recordSample ← DeferredDeletionQueue::reclaim（coordinator / timer / drain から呼ぶ）
    //     - recordEntry  ← RetireLatencyRecorder::recordComplete（reclaim / drain 経路）
    //     - recordPublish← EpochDomain::publishEpoch（EQ flush・coordinator・release・dtor）
    //   RT 経路（retireRT → enqueueRetireRt → DeferredDeletionQueue::enqueue）は
    //   record* を一切呼ばず、キュー満杯時も同期 reclaim を行わない（enqueueWithRetry は
    //   NonRT 専用で、その jassert が境界を明示している）。
    //   4 つの TlsHandle はスレッド終了時にリングを返す（デストラクタ）。破棄はスレッド終了時で
    //   あって RT 区間ではない。残り 6 つはスカラ POD でデストラクタを持たない。
    inline static thread_local EntryTls tlsEntry_ {};      // NOLINT(thread-local) RT-SAFE: NonRT only (recordEntry via reclaim/drain), released at thread exit
    inline static thread_local TickTls tlsTick_ {};        // NOLINT(thread-local) RT-SAFE: NonRT only (recordTick from Message Thread timer), released at thread exit
    inline static thread_local PublishTls tlsPublish_ {};  // NOLINT(thread-local) RT-SAFE: NonRT only (recordPublish from publishEpoch), released at thread exit
    inline static thread_local SampleTls tlsSample_ {};    // NOLINT(thread-local) RT-SAFE: NonRT only (recordSample from reclaim), released at thread exit
    inline static thread_local std::uint8_t scanThreadTls_ = 0;      // NOLINT(thread-local) RT-SAFE: NonRT only, scalar POD, no destructor
    inline static thread_local std::uint8_t publishReasonTls_ = 0;   // NOLINT(thread-local) RT-SAFE: NonRT only, scalar POD, no destructor
    inline static thread_local std::uint8_t publishSourceTls_ = 0;   // NOLINT(thread-local) RT-SAFE: NonRT only, scalar POD, no destructor
    inline static thread_local std::uint64_t sampleMinReaderTls_ = 0;    // NOLINT(thread-local) RT-SAFE: NonRT only, scalar POD, no destructor
    inline static thread_local std::uint64_t sampleCurrentEpochTls_ = 0; // NOLINT(thread-local) RT-SAFE: NonRT only, scalar POD, no destructor
    inline static thread_local std::uint8_t sampleValidTls_ = 0;     // NOLINT(thread-local) RT-SAFE: NonRT only, scalar POD, no destructor

    template <typename Payload, std::size_t Rings, std::size_t Cap>
    struct RingSet
    {
        std::atomic<bool> slotFree[Rings];
        std::atomic<std::uint64_t> generation { 0 };
        std::atomic<std::uint32_t> inflight { 0 };
        std::atomic<std::uint64_t> totalWrites[Rings];
        std::atomic<std::uint64_t> overflow { 0 };
        std::atomic<std::uint64_t> skippedAtDump { 0 };   // dump がリングを諦めた回数（RingSet ごと）
        Payload payload[Rings][Cap];

        RingSet() noexcept
        {
            for (std::size_t i = 0; i < Rings; ++i)
            {
                slotFree[i].store (true, std::memory_order_relaxed);
                totalWrites[i].store (0, std::memory_order_relaxed);
            }
        }

        std::uint32_t acquireRing() noexcept
        {
            for (std::size_t i = 0; i < Rings; ++i)
            {
                bool expected = true;
                if (convo::compareExchangeAtomic (slotFree[i], expected, false,
                                                  std::memory_order_acq_rel,
                                                  std::memory_order_acquire))
                    return static_cast<std::uint32_t> (i);
            }
            return kInvalidRing;
        }

        void write (const Payload& p, TlsHandle& tls, const std::atomic<bool>& recordingClosed) noexcept
        {
            // C3: writer の inflight 加算 → closed 読みは store-buffer リトマスであり、
            // acquire/release へ弱めると「writer が closed を見落とし、waiter が inflight==0 を見る」
            // 結果が許される。seq_cst を維持する（計画 §5.2）。
            inflight.fetch_add (1, std::memory_order_seq_cst);   // NOLINT(atomic-dot-call) NOLINT(forbidden-seq-cst) C3: seq_cst required (store-buffer litmus; dotcall plan §5.2)

            // 閉鎖は記録全体で 1 つのフラグ（spec 2.6 の recordingClosed）。
            if (recordingClosed.load (std::memory_order_seq_cst))   // NOLINT(atomic-dot-call) NOLINT(forbidden-seq-cst) C3: seq_cst required (store-buffer litmus; dotcall plan §5.2)
            {
                convo::fetchSubAtomic (inflight, 1, std::memory_order_release);
                return;
            }

            const std::uint64_t genNow = generation.load (std::memory_order_seq_cst);   // NOLINT(atomic-dot-call) NOLINT(forbidden-seq-cst) C3: seq_cst required (store-buffer litmus; dotcall plan §5.2)

            if (tls.ring == kInvalidRing || tls.generation != genNow)
            {
                // 世代が違う TLS はスロットを手放すだけ（slotFree には触らない）
                tls.ring = acquireRing();
                tls.generation = genNow;
            }

            if (tls.ring == kInvalidRing)
            {
                overflow.fetch_add (1, std::memory_order_relaxed);
                convo::fetchSubAtomic (inflight, 1, std::memory_order_release);
                return;
            }

            const std::size_t ring = static_cast<std::size_t> (tls.ring);
            const std::uint64_t index = totalWrites[ring].load (std::memory_order_relaxed);
            payload[ring][static_cast<std::size_t> (index % Cap)] = p;
            convo::publishAtomic (totalWrites[ring], index + 1u, std::memory_order_release);
            convo::fetchSubAtomic (inflight, 1, std::memory_order_release);
        }

        // TLS 終了時の解放（admission を通す）
        void release (std::uint32_t ring, std::uint64_t gen,
                      const std::atomic<bool>& recordingClosed) noexcept
        {
            inflight.fetch_add (1, std::memory_order_seq_cst);   // NOLINT(atomic-dot-call) NOLINT(forbidden-seq-cst) C3: seq_cst required (store-buffer litmus; dotcall plan §5.2)

            if (recordingClosed.load (std::memory_order_seq_cst)   // NOLINT(atomic-dot-call) NOLINT(forbidden-seq-cst) C3: seq_cst required (store-buffer litmus; dotcall plan §5.2)
                || generation.load (std::memory_order_seq_cst) != gen   // NOLINT(atomic-dot-call) NOLINT(forbidden-seq-cst) C3: seq_cst required (store-buffer litmus; dotcall plan §5.2)
                || ring == kInvalidRing)
            {
                convo::fetchSubAtomic (inflight, 1, std::memory_order_release);
                return;
            }

            convo::publishAtomic (slotFree[ring], true, std::memory_order_release);
            convo::fetchSubAtomic (inflight, 1, std::memory_order_release);
        }

        [[nodiscard]] bool isIdle() const noexcept
        {
            return inflight.load (std::memory_order_seq_cst) == 0;   // NOLINT(atomic-dot-call) NOLINT(forbidden-seq-cst) C3: seq_cst required (store-buffer litmus; dotcall plan §5.2)
        }

        // 絶対期限まで待つ（全リングで 1 つの期限を共有する）。
        [[nodiscard]] bool waitIdleUntil (std::uint64_t deadlineNs) const noexcept
        {
            while (inflight.load (std::memory_order_seq_cst) != 0)   // NOLINT(atomic-dot-call) NOLINT(forbidden-seq-cst) C3: seq_cst required (store-buffer litmus; dotcall plan §5.2)
            {
                if (clockNowNs() >= deadlineNs)
                    return false;
                std::this_thread::sleep_for (std::chrono::microseconds (100));
            }
            return true;
        }

        static std::uint64_t clockNowNs() noexcept
        {
            using namespace std::chrono;
            return static_cast<std::uint64_t> (
                duration_cast<nanoseconds> (steady_clock::now().time_since_epoch()).count());
        }

        [[nodiscard]] std::uint64_t retainedCount (std::size_t ring) const noexcept
        {
            const std::uint64_t total = convo::consumeAtomic (totalWrites[ring], std::memory_order_acquire);
            return total < Cap ? total : Cap;
        }

        [[nodiscard]] std::uint64_t droppedCount (std::size_t ring) const noexcept
        {
            const std::uint64_t total = convo::consumeAtomic (totalWrites[ring], std::memory_order_acquire);
            return total > Cap ? (total - Cap) : 0u;
        }

        // 全リングが idle になった後にだけ呼ぶ（世代前進 + スロット初期化）。
        void bumpGeneration() noexcept
        {
            convo::fetchAddAtomic (generation, 1, std::memory_order_acq_rel);   // C2: 全リング idle 後のみ呼ばれる（計画 §5.5）
            for (std::size_t i = 0; i < Rings; ++i)
                convo::publishAtomic (slotFree[i], true, std::memory_order_release);
        }


    };

    RetirePerEntryRecorder() noexcept = default;

    struct decode_result
    {
        std::uint64_t count = 0;
        bool ok = true;
    };

    RingSet<PerEntryRecord, kEntryRings, kEntryCapacity> entries_;
    RingSet<PerTickRecord, kTickRings, kTickCapacity> ticks_;
    RingSet<PerPublishRecord, kPublishRings, kPublishCapacity> publishes_;
    RingSet<PerSampleRecord, kSampleRings, kSampleCapacity> samples_;

    std::atomic<bool> enabled_ { false };
    // spec 2.6: recordingClosed は記録全体で 1 つ。再開もこの 1 つの境界で行う。
    std::atomic<bool> recordingClosed_ { true };
    std::atomic<std::uint64_t> resetCount_ { 0 };
    std::atomic<std::uint64_t> resetDeferred_ { 0 };
    std::atomic<std::uint64_t> publishTsMissing_ { 0 };
    std::atomic<std::uint64_t> currentEpochMissing_ { 0 };
    std::atomic<std::uint64_t> publishedOrderErrors_ { 0 };
    std::atomic<std::uint64_t> publishIndex_ { 0 };
    std::atomic<std::uint64_t> publishIndexExhausted_ { 0 };
    std::atomic<std::uint64_t> allocFailed_ { 0 };
    std::atomic<std::uint64_t> dumpedRuns_ { 0 };

public:
    // TLS デストラクタ用（public にして .cpp から呼ぶ）
    void releaseEntryRing (std::uint32_t ring, std::uint64_t gen) noexcept
    {
        entries_.release (ring, gen, recordingClosed_);
    }
    void releaseTickRing (std::uint32_t ring, std::uint64_t gen) noexcept
    {
        ticks_.release (ring, gen, recordingClosed_);
    }
    void releasePublishRing (std::uint32_t ring, std::uint64_t gen) noexcept
    {
        publishes_.release (ring, gen, recordingClosed_);
    }
    void releaseSampleRing (std::uint32_t ring, std::uint64_t gen) noexcept
    {
        samples_.release (ring, gen, recordingClosed_);
    }

    // dump 用のアクセサ（.cpp からのみ使う）
    template <typename Fn>
    void forEachEntry (Fn&& fn)
    {
        forEach_ (entries_, fn);
    }
    template <typename Fn>
    void forEachTick (Fn&& fn)
    {
        forEach_ (ticks_, fn);
    }
    template <typename Fn>
    void forEachPublish (Fn&& fn)
    {
        forEach_ (publishes_, fn);
    }
    template <typename Fn>
    void forEachSample (Fn&& fn)
    {
        forEach_ (samples_, fn);
    }

    [[nodiscard]] std::uint64_t nextPublishIndex() noexcept
    {
        const std::uint64_t next = publishIndex_.fetch_add (1, std::memory_order_relaxed) + 1u;
        if (next == 0u || next == UINT64_MAX)
        {
            publishIndexExhausted_.fetch_add (1, std::memory_order_relaxed);
            return 0u;   // 0 は記録しない
        }
        return next;
    }

    void notePublishIndexExhausted() noexcept
    {
        publishIndexExhausted_.fetch_add (1, std::memory_order_relaxed);
    }

    // 走査を実行しているスレッドの種別（完了記録に載せる）
    static void setScanThread (PerEntryScanThread t) noexcept
    {
        scanThreadTls_ = static_cast<std::uint8_t> (t);
    }

    [[nodiscard]] static PerEntryScanThread scanThread() noexcept
    {
        return static_cast<PerEntryScanThread> (scanThreadTls_);
    }

    // publish の理由・出所（呼出し側が分かる場合だけ設定する）
    static void setPublishHint (PerEntryPublishReason reason, PerEntryPublishSource source) noexcept
    {
        publishReasonTls_ = static_cast<std::uint8_t> (reason);
        publishSourceTls_ = static_cast<std::uint8_t> (source);
    }

    static void clearPublishHint() noexcept
    {
        publishReasonTls_ = static_cast<std::uint8_t> (PerEntryPublishReason::Unknown);
        publishSourceTls_ = static_cast<std::uint8_t> (PerEntryPublishSource::Unknown);
    }

    [[nodiscard]] static PerEntryPublishReason publishReasonHint() noexcept
    {
        return static_cast<PerEntryPublishReason> (publishReasonTls_);
    }

    [[nodiscard]] static PerEntryPublishSource publishSourceHint() noexcept
    {
        return static_cast<PerEntryPublishSource> (publishSourceTls_);
    }

    struct RingStat
    {
        std::uint64_t totalWrites = 0;
        std::uint64_t retained = 0;
        std::uint64_t dropped = 0;
    };

    [[nodiscard]] RingStat sampleRingStat (std::size_t ring) const noexcept
    {
        RingStat s;
        if (ring >= kSampleRings)
            return s;
        s.totalWrites = convo::consumeAtomic (samples_.totalWrites[ring], std::memory_order_acquire);
        s.retained = samples_.retainedCount (ring);
        s.dropped = samples_.droppedCount (ring);
        return s;
    }

    [[nodiscard]] static constexpr std::size_t sampleRingCount() noexcept
    {
        return kSampleRings;
    }

    void noteAllocFailed() noexcept
    {
        allocFailed_.fetch_add (1, std::memory_order_relaxed);
    }

public:
#if defined(CONVOPEQ_PER_ENTRY_TEST_SEAMS)
    // テスト専用: リング種別ごとの inflight / closed / generation を触る（製品ビルドでは存在しない）。
    //   kind: 0 = entry, 1 = tick, 2 = publish, 3 = sample
    void debugAddInflight (int kind, int delta) noexcept
    {
        switch (kind)
        {
            case 0: convo::fetchAddAtomic (entries_.inflight, delta, std::memory_order_acq_rel); break;
            case 1: convo::fetchAddAtomic (ticks_.inflight, delta, std::memory_order_acq_rel); break;
            case 2: convo::fetchAddAtomic (publishes_.inflight, delta, std::memory_order_acq_rel); break;
            default: convo::fetchAddAtomic (samples_.inflight, delta, std::memory_order_acq_rel); break;
        }
    }

    [[nodiscard]] bool debugClosed (int /*kind*/) const noexcept
    {
        return convo::consumeAtomic (recordingClosed_, std::memory_order_acquire);
    }

    [[nodiscard]] std::uint64_t debugGeneration (int kind) const noexcept
    {
        switch (kind)
        {
            case 0: return convo::consumeAtomic (entries_.generation, std::memory_order_acquire);
            case 1: return convo::consumeAtomic (ticks_.generation, std::memory_order_acquire);
            case 2: return convo::consumeAtomic (publishes_.generation, std::memory_order_acquire);
            default: return convo::consumeAtomic (samples_.generation, std::memory_order_acquire);
        }
    }
#endif

private:
    template <typename Payload, std::size_t Rings, std::size_t Cap>
    using RingSetOf = RingSet<Payload, Rings, Cap>;

    template <typename Payload, std::size_t Rings, std::size_t Cap>
    static std::uint64_t droppedOf (const RingSet<Payload, Rings, Cap>& set) noexcept
    {
        std::uint64_t sum = 0;
        for (std::size_t i = 0; i < Rings; ++i)
            sum += set.droppedCount (i);
        return sum;
    }

    template <typename Payload, std::size_t Rings, std::size_t Cap, typename Fn>
    static void forEach_ (RingSet<Payload, Rings, Cap>& set, Fn&& fn)
    {
        for (std::size_t ring = 0; ring < Rings; ++ring)
        {
            if (! set.waitIdleUntil (RingSetOf<Payload, Rings, Cap>::clockNowNs() + 50'000'000ull))
            {
                set.skippedAtDump.fetch_add (1, std::memory_order_relaxed);
                continue;
            }

            const std::uint64_t total = convo::consumeAtomic (set.totalWrites[ring], std::memory_order_acquire);
            const std::uint64_t n = total < Cap ? total : Cap;
            for (std::uint64_t k = 0; k < n; ++k)
            {
                const std::uint64_t index = total - n + k;
                fn (set.payload[ring][static_cast<std::size_t> (index % Cap)], ring);
            }
        }
    }

    friend struct RetirePerEntryDumpAccess;
};

// --- inline 定義（ヘッダのみで完結させる。dump だけ .cpp） -------------------

inline std::atomic<std::uint64_t>& RetirePerEntryRecorder::allocFailureCount() noexcept
{
    static std::atomic<std::uint64_t> count { 0 };
    return count;
}

inline RetirePerEntryRecorder* RetirePerEntryRecorder::instance() noexcept
{
    // 環境変数は 1 回だけ読む。記憶領域はプロセス終了まで解放しない（spec 2.7）。
    struct Holder
    {
        RetirePerEntryRecorder* recorder;
        Holder() noexcept : recorder (nullptr)
        {
            const char* v = std::getenv ("CONVOPEQ_RETIRE_RING");
            if (v == nullptr || v[0] != '1' || v[1] != '\0')
                return;

            recorder = new (std::nothrow) RetirePerEntryRecorder();
            if (recorder != nullptr)
            {
                (void) recorder->enableAndReset();
            }
            else
            {
                // 確保失敗は計測を無効にする（既存動作は維持）。1 度だけ stderr に残す。
                allocFailureCount().fetch_add (1, std::memory_order_relaxed);
                std::fprintf (stderr,
                              "[per-entry] sample rings (%.1f MiB) could not be allocated; "
                              "measurement disabled\n",
                              static_cast<double> (kSampleRingBytes) / (1024.0 * 1024.0));
            }
        }
    };

    static Holder holder;
    return holder.recorder;
}

inline bool RetirePerEntryRecorder::enableAndReset() noexcept
{
    // 1) 記録全体を閉じる（1 つのフラグ）。
    recordingClosed_.store (true, std::memory_order_seq_cst);   // NOLINT(atomic-dot-call) NOLINT(forbidden-seq-cst) C3: seq_cst required (store-buffer litmus; dotcall plan §5.2)

    // 2) 全リングで 1 つの期限を共有する（spec 2.6: 全体で 50 ms）。
    const std::uint64_t deadline = RingSetOf<PerEntryRecord, kEntryRings, kEntryCapacity>::clockNowNs()
                                   + 50'000'000ull;

    const bool idle = entries_.waitIdleUntil (deadline)
                    & ticks_.waitIdleUntil (deadline)
                    & publishes_.waitIdleUntil (deadline)
                    & samples_.waitIdleUntil (deadline);

    if (! idle)
    {
        // 3) 失敗: 世代を進めず、closed のまま維持する。
        resetDeferred_.fetch_add (1, std::memory_order_relaxed);
        convo::publishAtomic (enabled_, false, std::memory_order_release);
        return false;
    }

    // 4) 成功: 全リングの世代を進めてスロットを初期化する。
    entries_.bumpGeneration();
    ticks_.bumpGeneration();
    publishes_.bumpGeneration();
    samples_.bumpGeneration();

    resetCount_.fetch_add (1, std::memory_order_relaxed);
    sampleValidTls_ = 0;   // TLS の観測状態も初期化する

    // 5) 再開は 1 つの境界で行う（リングごとに順番に開かない）。
    convo::publishAtomic (enabled_, true, std::memory_order_release);
    recordingClosed_.store (false, std::memory_order_seq_cst);   // NOLINT(atomic-dot-call) NOLINT(forbidden-seq-cst) C3: seq_cst required (store-buffer litmus; dotcall plan §5.2)
    return true;
}

inline void RetirePerEntryRecorder::closeForDump() noexcept
{
    recordingClosed_.store (true, std::memory_order_seq_cst);   // NOLINT(atomic-dot-call) NOLINT(forbidden-seq-cst) C3: seq_cst required (store-buffer litmus; dotcall plan §5.2)
}

inline void RetirePerEntryRecorder::recordEntry (const PerEntryRecord& r) noexcept
{
    if (! enabled_.load (std::memory_order_relaxed))
        return;

    // 欠測・順序不整合は記録時に数える（0 埋めしない）。
    if (r.t0Source != static_cast<std::uint8_t> (PerEntryT0Source::Published))
        publishTsMissing_.fetch_add (1, std::memory_order_relaxed);
    if (r.currentEpochValid == 0)
        currentEpochMissing_.fetch_add (1, std::memory_order_relaxed);
    if (r.publishedTsNs != 0ull && r.publishedTsNs < r.requestTsNs)
        publishedOrderErrors_.fetch_add (1, std::memory_order_relaxed);

    entries_.write (r, tlsEntry_.h, recordingClosed_);
}

inline void RetirePerEntryRecorder::recordTick (const PerTickRecord& r) noexcept
{
    if (! enabled_.load (std::memory_order_relaxed))
        return;
    ticks_.write (r, tlsTick_.h, recordingClosed_);
}

inline void RetirePerEntryRecorder::recordPublish (const PerPublishRecord& r) noexcept
{
    if (! enabled_.load (std::memory_order_relaxed))
        return;
    publishes_.write (r, tlsPublish_.h, recordingClosed_);
}

inline void RetirePerEntryRecorder::recordSample (const PerSampleRecord& r) noexcept
{
    if (! enabled_.load (std::memory_order_relaxed))
        return;
    samples_.write (r, tlsSample_.h, recordingClosed_);
}

inline RetirePerEntryRecorder::Counters RetirePerEntryRecorder::counters() const noexcept
{
    Counters c;
    c.writerOverflow = entries_.overflow.load (std::memory_order_relaxed)
                       + ticks_.overflow.load (std::memory_order_relaxed)
                       + publishes_.overflow.load (std::memory_order_relaxed)
                       + samples_.overflow.load (std::memory_order_relaxed);
    c.resetDeferred = resetDeferred_.load (std::memory_order_relaxed);
    c.resetCount = resetCount_.load (std::memory_order_relaxed);
    c.publishTsMissing = publishTsMissing_.load (std::memory_order_relaxed);
    c.currentEpochMissing = currentEpochMissing_.load (std::memory_order_relaxed);
    c.publishedOrderErrors = publishedOrderErrors_.load (std::memory_order_relaxed);
    c.publishIndexExhausted = publishIndexExhausted_.load (std::memory_order_relaxed);
    c.allocFailed = allocFailed_.load (std::memory_order_relaxed);
    c.droppedEntries = droppedOf (entries_);
    c.droppedTicks = droppedOf (ticks_);
    c.droppedPublishes = droppedOf (publishes_);
    c.droppedSamples = droppedOf (samples_);
    // ★ 2026-12-01: 実際に加算しているのは RingSet 側（forEach_ がリングを諦めた回数）。
    //   以前はここで skippedAtDump_ を読んでいたが、その変数は誰も加算しておらず
    //   常に 0 を報告していた（診断値が嘘になっていた）。
    c.skippedAtDump = entries_.skippedAtDump.load (std::memory_order_relaxed)
                      + ticks_.skippedAtDump.load (std::memory_order_relaxed)
                      + publishes_.skippedAtDump.load (std::memory_order_relaxed)
                      + samples_.skippedAtDump.load (std::memory_order_relaxed);
    c.dumpedRuns = dumpedRuns_.load (std::memory_order_relaxed);
    return c;
}

} // namespace convo::isr
