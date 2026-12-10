//==============================================================================
// ReaderMeasureRegistry.h  (2026-11-11 Owner 限定承認 / 2026-11-28 Phase 4A 改訂)
//
// RCUReader と音声 reader の「最外層の入場〜退出」をインスタンス単位で記録する。
//   - 退出済みレコードはタグ別集計へ加算してから再利用する（飽和しない）。
//   - active 中のレコードは上書きしない。
//   - 記録失敗・集計取りこぼしをカウンタで明示する。
//   - すべて atomic。動的確保・mutex・ファイル出力は行わない（出力は NonRT 側）。
// EBR の入場・退出、epoch、所有権、reclaim 判定は変更しない。
//
// ★ Phase 4A (2026-11-28 Owner 承認: Phase 4 設計 v3.2.2 §16.5)
//   - Record は char tag[32] を持たず、不変テーブルの tagId（1〜255）を持つ。
//   - Agg は tagId で直接引く（aggs_[tagId]）。32 タグ走査と strncmp を削除した。
//   - ABA 対策は stateGen = (generation << 2) | mode。
//   - max-hold witness は WitnessPool（saturating CAS・再利用なし）+ packed 64-bit。
//==============================================================================
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <functional>
#include <thread>
#include <type_traits>

#include "audioengine/AtomicAccess.h"   // ★ atomic 直接 dot-call を廃止
#include "ReaderTagCell.h"               // ★ Phase 4A: タグ ID の不変テーブル

namespace convo
{

//==============================================================================
// packed 64-bit witness: hold(44) | entryIndex+1(20)
//==============================================================================
inline constexpr int           kWitnessHoldBits  = 44;
inline constexpr int           kWitnessIndexBits = 20;
inline constexpr std::uint64_t kWitnessHoldMax   = 0xFFFFFFFFFFFull;   // (1ull << 44) - 1
static_assert (kWitnessHoldBits + kWitnessIndexBits == 64, "witness packed layout");

[[nodiscard]] inline std::uint64_t packWitness (std::uint64_t hold, std::uint32_t idx) noexcept
{
    const std::uint64_t h = (hold > kWitnessHoldMax) ? kWitnessHoldMax : hold;   // 防御的
    return (h << kWitnessIndexBits) | (static_cast<std::uint64_t> (idx) + 1ull);
}

// 未使用 index だけを返す。容量到達後は永久に false（wrap しない・再利用しない）。
template <std::size_t Capacity>
class WitnessPool
{
public:
    struct Entry
    {
        std::uint32_t slot;
        std::uint32_t pad;
        std::uint64_t thread;
        std::uint64_t instance;
        std::uint64_t provider;
        std::uint64_t enterUs;
        std::uint64_t holdUs;

        constexpr Entry() noexcept
            : slot (0xFFFFFFFFu), pad (0), thread (0), instance (0),
              provider (0), enterUs (0), holdUs (0) {}
    };

    bool allocate (std::uint32_t& out) noexcept
    {
        for (int attempt = 0; attempt < 2; ++attempt)
        {
            // ★ Step 4 修正 (2026-11-28): expected は T& のため非 const のローカルを使う。
            std::uint32_t cur = convo::consumeAtomic (next_, std::memory_order_acquire);

            if (cur >= static_cast<std::uint32_t> (Capacity))
            {
                (void) convo::fetchAddAtomic (exhausted_, std::uint64_t{1}, std::memory_order_relaxed);
                return false;
            }

            if (convo::compareExchangeAtomic (next_, cur, cur + 1u,
                                              std::memory_order_acq_rel,
                                              std::memory_order_acquire))
            {
                out = cur;
                return true;
            }
        }

        (void) convo::fetchAddAtomic (contended_, std::uint64_t{1}, std::memory_order_relaxed);
        return false;
    }

    [[nodiscard]] const Entry& entry (std::uint32_t idx) const noexcept { return entries_[idx]; }
    [[nodiscard]] Entry& entryForWrite (std::uint32_t idx) noexcept { return entries_[idx]; }  // 公開前の書込み専用

    [[nodiscard]] static constexpr std::uint32_t capacity() noexcept
    {
        return static_cast<std::uint32_t> (Capacity);
    }

    [[nodiscard]] std::uint64_t exhaustedCount() const noexcept
    {
        return convo::consumeAtomic (exhausted_, std::memory_order_acquire);
    }

    [[nodiscard]] std::uint64_t contendedCount() const noexcept
    {
        return convo::consumeAtomic (contended_, std::memory_order_acquire);
    }

private:
    Entry entries_[Capacity] {};
    std::atomic<std::uint32_t> next_ { 0 };       // 0..Capacity。Capacity で永久停止
    std::atomic<std::uint64_t> exhausted_ { 0 };
    std::atomic<std::uint64_t> contended_ { 0 };
};

class ReaderMeasureRegistry
{
public:
    static constexpr int kRecords = 128;
    static constexpr int kTags    = 256;   // index = tagId（0 は未使用、1〜255 が有効）

    // mode: 0=free / 1=active / 2=initializing / 3=dumping
    struct Record
    {
        std::atomic<std::uint64_t> stateGen;   // (generation << 2) | mode
        std::atomic<std::uint64_t> enterUs;
        std::atomic<std::uint64_t> instKey;
        std::atomic<std::uint64_t> provKey;
        std::atomic<std::uint64_t> threadTag;
        std::atomic<std::uint32_t> slot;
        std::atomic<std::uint32_t> depth;
        std::atomic<std::uint32_t> tagId;      // ★ Phase 4A: char tag[32] を置換
        std::atomic<std::uint32_t> seq;        // 記録順（JSON 互換のため維持）
        // char tag[32] は持たない（タグ文字列は ReaderTagTable の不変エントリだけが持つ）

        // ★ icx (Clang) 対応: 既定メンバ初期化子は外側クラス定義内では使えない。
        //   static inline 配列 recs_ の {} 初期化のため constexpr ctor にする。
        constexpr Record() noexcept
            : stateGen (0), enterUs (0), instKey (0), provKey (0), threadTag (0),
              slot (0xFFFFFFFFu), depth (0), tagId (0), seq (0) {}
    };

    struct Agg
    {
        std::atomic<std::uint64_t> count;
        std::atomic<std::uint64_t> maxHoldUs;
        std::atomic<std::uint64_t> sumHoldUs;
        std::atomic<std::uint64_t> witnessPacked;   // hold(44) | entryIndex+1(20)

        constexpr Agg() noexcept
            : count (0), maxHoldUs (0), sumHoldUs (0), witnessPacked (0) {}
    };

    static inline Record recs_[kRecords] {};
    static inline Agg aggs_[kTags] {};
    static inline WitnessPool<256> witnessPool_ {};

    static inline std::atomic<std::uint32_t> seq_ { 0 };

    // 診断カウンタ
    static inline std::atomic<std::uint64_t> recordFailures_ { 0 };        // 空きレコードが無い
    static inline std::atomic<std::uint64_t> closed_ { 0 };                // 正常に退出した区画
    static inline std::atomic<std::uint64_t> closeSkips_ { 0 };            // 契約外の close
    static inline std::atomic<std::uint64_t> enterFailures_ { 0 };         // slot 取得失敗
    static inline std::atomic<std::uint64_t> underflows_ { 0 };            // 退出の underflow
    static inline std::atomic<std::uint64_t> dumpContended_ { 0 };         // dump の mode 3 取得失敗
    static inline std::atomic<std::uint64_t> dumpSkippedRecords_ { 0 };    // dump の復帰 CAS 失敗
    static inline std::atomic<std::uint64_t> untaggedCloses_ { 0 };        // tagId 0 の close
    static inline std::atomic<std::uint64_t> invalidTagIds_ { 0 };         // >255 の正規化
    static inline std::atomic<std::uint64_t> witnessPublishSkipped_ { 0 }; // packed CAS 失敗
    static inline std::atomic<std::uint64_t> witnessHoldOverflow_ { 0 };   // 44-bit 超過
    static inline std::atomic<std::uint64_t> witnessAllocatedNotPublished_ { 0 }; // ★ Phase 5 C: 確保したが packed を更新できなかった
    struct EnterFailureCounter
    {
        std::atomic<std::uint64_t> value;

        constexpr EnterFailureCounter() noexcept
            : value (0) {}
    };       // ★ Phase 5 E-1b: tag 別の入場失敗
    static inline EnterFailureCounter enterFailuresByTag_[kTags] {};

    static std::uint64_t nowUs() noexcept
    {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    static std::uint64_t threadTag() noexcept
    {
        return static_cast<std::uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    }

    // ---- claim -----------------------------------------------------------------
    // 文字列版（非 RT）。既存の呼出し元の互換を維持する。
    static int claim (const char* tag, std::uint32_t slot, std::uint32_t depth,
                      const void* instance, const void* provider) noexcept
    {
        const std::uint32_t tagId = (tag != nullptr)
                                        ? convo::readerTagTable().resolve (tag)
                                        : 0u;
        return claimId (tagId, slot, depth, instance, provider);
    }

    // ID 版（RT 可）。tagId > 255 は 0 に正規化する。
    static int claimId (std::uint32_t tagId, std::uint32_t slot, std::uint32_t depth,
                        const void* instance, const void* provider) noexcept
    {
        if (tagId > convo::ReaderTagRef::kMaxTagId)
        {
            tagId = 0u;
            (void) convo::fetchAddAtomic (invalidTagIds_, std::uint64_t{1},
                                          std::memory_order_relaxed);
        }

        for (int i = 0; i < kRecords; ++i)
        {
            std::uint64_t v = convo::consumeAtomic (recs_[i].stateGen, std::memory_order_acquire);
            if ((v & 3ull) != 0ull)
                continue;

            const std::uint64_t desired = (((v >> 2) + 1ull) << 2) | 2ull;
            if (! convo::compareExchangeAtomic (recs_[i].stateGen, v, desired,
                                                std::memory_order_acq_rel,
                                                std::memory_order_acquire))
            {
                continue;   // 負けたら次のレコードへ
            }

            convo::publishAtomic (recs_[i].enterUs, nowUs(), std::memory_order_relaxed);
            convo::publishAtomic (recs_[i].slot, slot, std::memory_order_relaxed);
            convo::publishAtomic (recs_[i].depth, depth, std::memory_order_relaxed);
            convo::publishAtomic (recs_[i].instKey, static_cast<std::uint64_t> (
                reinterpret_cast<std::uintptr_t> (instance)), std::memory_order_relaxed);
            convo::publishAtomic (recs_[i].provKey, static_cast<std::uint64_t> (
                reinterpret_cast<std::uintptr_t> (provider)), std::memory_order_relaxed);
            convo::publishAtomic (recs_[i].threadTag, threadTag(), std::memory_order_relaxed);
            convo::publishAtomic (recs_[i].tagId, tagId, std::memory_order_relaxed);
            convo::publishAtomic (recs_[i].seq,
                                  convo::fetchAddAtomic (seq_, std::uint32_t{1},
                                                         std::memory_order_relaxed) + 1u,
                                  std::memory_order_relaxed);

            // mode 2 → 1（フィールドを書いた後に公開する）
            convo::publishAtomic (recs_[i].stateGen, (desired & ~3ull) | 1ull,
                                  std::memory_order_release);
            return i;
        }

        (void) convo::fetchAddAtomic (recordFailures_, std::uint64_t{1}, std::memory_order_relaxed);
        return -1;
    }

    // ---- enter failure attribution (Phase 5 E-1b) -------------------------------
    // 既存の enterFailures_ の意味と加算条件を維持したまま、失敗した tag を併記する。
    // total と tag 別は別 atomic のため、dump が同時に読むと一時的に差が出る（単調加算のみ）。
    static void noteEnterFailure (std::uint32_t tagId) noexcept
    {
        const std::uint32_t bucket = (tagId <= static_cast<std::uint32_t> (convo::ReaderTagRef::kMaxTagId))
                                         ? tagId : 0u;
        (void) convo::fetchAddAtomic (enterFailures_, std::uint64_t{1}, std::memory_order_relaxed);
        (void) convo::fetchAddAtomic (enterFailuresByTag_[bucket].value, std::uint64_t{1}, std::memory_order_relaxed);
    }

    static std::uint64_t enterFailuresForTag (std::uint32_t tagId) noexcept
    {
        const std::uint32_t bucket = (tagId <= static_cast<std::uint32_t> (convo::ReaderTagRef::kMaxTagId))
                                         ? tagId : 0u;
        return convo::consumeAtomic (enterFailuresByTag_[bucket].value, std::memory_order_acquire);
    }

    // ---- close -----------------------------------------------------------------
    static void close (int idx) noexcept
    {
        if (idx < 0 || idx >= kRecords)
            return;

        const std::uint64_t v = convo::consumeAtomic (recs_[idx].stateGen, std::memory_order_acquire);
        const std::uint64_t mode = v & 3ull;

        // mode 0 = 未 claim / 二重 close。mode 2 = 契約違反（claim と同時）。
        // mode 3（dump が読み取り中）は解放を続行する（復帰 CAS は失敗し、その行は出ない）。
        if (mode == 0ull || mode == 2ull)
        {
            (void) convo::fetchAddAtomic (closeSkips_, std::uint64_t{1}, std::memory_order_relaxed);
            return;
        }

        const std::uint64_t enter = convo::consumeAtomic (recs_[idx].enterUs, std::memory_order_relaxed);
        const std::uint64_t hold = nowUs() - enter;
        const std::uint32_t tagId = convo::consumeAtomic (recs_[idx].tagId, std::memory_order_relaxed);
        // ★ 監査修正 1 (2026-11-28): witness に載せるのはレコード添字ではなく
        //   「そのレコードが保護していた Reader slot」。packed は slot 帰属に使う。
        const std::uint32_t slot = convo::consumeAtomic (recs_[idx].slot, std::memory_order_relaxed);

        if (tagId == 0u)
        {
            (void) convo::fetchAddAtomic (untaggedCloses_, std::uint64_t{1}, std::memory_order_relaxed);
        }
        else
        {
            auto& agg = aggs_[tagId];
            (void) convo::fetchAddAtomic (agg.count, std::uint64_t{1}, std::memory_order_relaxed);
            (void) convo::fetchAddAtomic (agg.sumHoldUs, hold, std::memory_order_relaxed);

            publishWitness (agg, witnessPool_,
                            slot, hold,
                            convo::consumeAtomic (recs_[idx].instKey, std::memory_order_relaxed),
                            convo::consumeAtomic (recs_[idx].provKey, std::memory_order_relaxed),
                            enter);
        }

        // mode → 0（generation は v の値を保持）。store でよい根拠は §13.8.2。
        convo::publishAtomic (recs_[idx].stateGen, v & ~3ull, std::memory_order_release);
        (void) convo::fetchAddAtomic (closed_, std::uint64_t{1}, std::memory_order_relaxed);
    }

    // ---- witness ---------------------------------------------------------------
    template <std::size_t Capacity>
    static void publishWitness (Agg& agg, WitnessPool<Capacity>& pool,
                                std::uint32_t slot, std::uint64_t hold,
                                std::uint64_t instKey, std::uint64_t provKey,
                                std::uint64_t enterUs) noexcept
    {
        // (0) ゼロ保持は witness に載せない（Phase 5 C: 公開に至らないのに枠を消費しない）。
        if (hold == 0ull)
            return;

        // (1) saturating CAS で maxHoldUs を更新する。勝者だけが確保へ進む。
        bool wonNewMax = false;
        std::uint64_t prev = convo::consumeAtomic (agg.maxHoldUs, std::memory_order_relaxed);
        while (hold > prev)
        {
            if (convo::compareExchangeAtomic (agg.maxHoldUs, prev, hold,
                                              std::memory_order_relaxed,
                                              std::memory_order_relaxed))
            {
                wonNewMax = true;
                break;
            }
        }

        // (2) 同値・下位・敗者は枠を触らない。勝者でも、より大きい値が既に勝っていれば確保しない。
        if (! wonNewMax)
            return;

        if (convo::consumeAtomic (agg.maxHoldUs, std::memory_order_relaxed) > hold)
            return;

        // (3) 44-bit を超える保持は publish しない（entry を消費しない）。
        if (hold > kWitnessHoldMax)
        {
            (void) convo::fetchAddAtomic (witnessHoldOverflow_, std::uint64_t{1},
                                          std::memory_order_relaxed);
            return;
        }

        // (4) entry を確保する（再利用なし）。
        std::uint32_t idx = 0;
        if (! pool.allocate (idx))
            return;

        // (5) entry の 6 属性を plain で書く（公開後に書き換えない）。
        auto& e = pool.entryForWrite (idx);
        e.slot = slot;
        e.thread = threadTag();
        e.instance = instKey;
        e.provider = provKey;
        e.enterUs = enterUs;
        e.holdUs = hold;

#if defined(CONVOPEQ_READER_MEASURE_TEST_SEAMS)
        // ★ Phase 5 C: 並行逆転を決定的に作るテスト専用 seam（entry 書込み後・packed CAS 前）。
        if (auto* seam = convo::consumeAtomic (witnessAfterEntrySeamFn_, std::memory_order_acquire))
        {
            seam (hold, convo::consumeAtomic (witnessAfterEntrySeamCtx_, std::memory_order_acquire));
        }
#endif

        // (6)(7) packed は単調。現在値以上の hold があれば書かない。CAS は最大 2 回。
        bool published = false;
        bool casFailedTwice = false;
        const std::uint64_t packed = packWitness (hold, idx);
        for (int attempt = 0; attempt < 2; ++attempt)
        {
            std::uint64_t cur = convo::consumeAtomic (agg.witnessPacked, std::memory_order_acquire);
            if ((cur >> kWitnessIndexBits) >= hold)
                break;   // 他の勝者の値を尊重する（この枠は未公開のまま残る）

            if (convo::compareExchangeAtomic (agg.witnessPacked, cur, packed,
                                              std::memory_order_acq_rel,
                                              std::memory_order_acquire))
            {
                published = true;
                break;
            }

            if (attempt == 1)
                casFailedTwice = true;
        }

        if (! published)
        {
            // 確保した枠が公開に至らなかったことを数える（有界残余・診断専用）。
            (void) convo::fetchAddAtomic (witnessAllocatedNotPublished_, std::uint64_t{1},
                                          std::memory_order_relaxed);

            if (casFailedTwice)
            {
                (void) convo::fetchAddAtomic (witnessPublishSkipped_, std::uint64_t{1},
                                              std::memory_order_relaxed);
            }
        }
    }

    struct WitnessView
    {
        const char* state { "none" };
        std::uint64_t maxHoldUsSeen { 0 };
        std::uint64_t holdUs { 0 };
        std::uint32_t slot { 0xFFFFFFFFu };
        std::uint64_t thread { 0 };
        std::uint64_t instance { 0 };
        std::uint64_t provider { 0 };
        std::uint64_t enterUs { 0 };
        std::uint64_t packed { 0 };   // ★ 監査修正 3: ok のとき JSON に出す
    };

    template <std::size_t Capacity>
    static WitnessView readWitness (const Agg& agg, const WitnessPool<Capacity>& pool) noexcept
    {
        WitnessView view;

        // ★ 監査修正 2 (2026-11-28): 1 巡目で packed / maxHoldUs の整合性が崩れたら
        //   2 巡目を 1 回だけ行う。無制限 spin はしない。maxHoldUsSeen は最終巡の値。
        for (int pass = 0; pass < 2; ++pass)
        {
            view = WitnessView {};
            const std::uint64_t max1 = convo::consumeAtomic (agg.maxHoldUs, std::memory_order_acquire);
            view.maxHoldUsSeen = max1;

#if defined(CONVOPEQ_READER_MEASURE_TEST_SEAMS)
            // テスト専用: 2 つの観測の間に maxHoldUs を動かし、2 巡目を決定的に作る。
            //   seam には agg のアドレス（const view）と ctx を渡す。変更は ctx 側が行う。
            if (auto* seam = convo::consumeAtomic (witnessReadSeamFn_, std::memory_order_acquire))
            {
                seam (static_cast<const void*> (&agg),
                      convo::consumeAtomic (witnessReadSeamCtx_, std::memory_order_acquire));
            }
#endif

            if (max1 == 0ull)
            {
                view.state = "none";
                return view;
            }

            const std::uint64_t packed1 = convo::consumeAtomic (agg.witnessPacked, std::memory_order_acquire);
            if (packed1 == 0ull)
            {
                view.state = "missing";
                return view;
            }

            const std::uint64_t packed2 = convo::consumeAtomic (agg.witnessPacked, std::memory_order_acquire);
            const std::uint64_t max2 = convo::consumeAtomic (agg.maxHoldUs, std::memory_order_acquire);

            if (packed1 != packed2 || max1 != max2)
            {
                view.state = "contended";
                view.maxHoldUsSeen = max2;
                continue;   // 2 巡目へ（最大 1 回）
            }

            constexpr std::uint64_t kIndexMask = (1ull << kWitnessIndexBits) - 1ull;
            const std::uint64_t indexPlusOne = packed1 & kIndexMask;
            const std::uint64_t hold = packed1 >> kWitnessIndexBits;

            if (indexPlusOne == 0ull || indexPlusOne > static_cast<std::uint64_t> (Capacity))
            {
                view.state = "missing";
                return view;
            }

            const std::uint32_t idx = static_cast<std::uint32_t> (indexPlusOne - 1ull);
            const auto& e = pool.entry (idx);

            if (e.holdUs != hold)
            {
                view.state = "missing";
                return view;
            }

            if (hold != max2)
            {
                view.state = "inconsistent";
                view.holdUs = hold;
                view.maxHoldUsSeen = max2;
                return view;
            }

            view.state = "ok";
            view.holdUs = hold;
            view.slot = e.slot;
            view.thread = e.thread;
            view.instance = e.instance;
            view.provider = e.provider;
            view.enterUs = e.enterUs;
            view.packed = packed1;
            return view;
        }

        // 2 巡目も整合しなかった（view は最終巡の maxHoldUsSeen を保持している）。
        view.state = "contended";
        return view;
    }

    // ---- dump（NonRT） ----------------------------------------------------------
    static void dump (std::FILE* f, const char* stage) noexcept
    {
        if (f == nullptr)
            return;

        const std::uint64_t now = nowUs();
        std::fprintf (f, "{\n  \"schema\": \"reader_registry_v1\",\n");
        std::fprintf (f, "  \"stage\": \"%s\",\n", stage != nullptr ? stage : "");
        std::fprintf (f, "  \"capacity\": %d,\n", kRecords);
        std::fprintf (f, "  \"counters\": {\"closed\": %llu, \"recordFailures\": %llu, \"closeSkips\": %llu, \"enterFailures\": %llu, \"underflows\": %llu, \"untaggedCloses\": %llu, \"invalidTagIds\": %llu, \"dumpContended\": %llu, \"dumpSkipped\": %llu, \"witnessPublishSkipped\": %llu, \"witnessHoldOverflow\": %llu, \"witnessAllocatedNotPublished\": %llu},\n",
                      (unsigned long long) convo::consumeAtomic (closed_, std::memory_order_relaxed),
                      (unsigned long long) convo::consumeAtomic (recordFailures_, std::memory_order_relaxed),
                      (unsigned long long) convo::consumeAtomic (closeSkips_, std::memory_order_relaxed),
                      (unsigned long long) convo::consumeAtomic (enterFailures_, std::memory_order_relaxed),
                      (unsigned long long) convo::consumeAtomic (underflows_, std::memory_order_relaxed),
                      (unsigned long long) convo::consumeAtomic (untaggedCloses_, std::memory_order_relaxed),
                      (unsigned long long) convo::consumeAtomic (invalidTagIds_, std::memory_order_relaxed),
                      (unsigned long long) convo::consumeAtomic (dumpContended_, std::memory_order_relaxed),
                      (unsigned long long) convo::consumeAtomic (dumpSkippedRecords_, std::memory_order_relaxed),
                      (unsigned long long) convo::consumeAtomic (witnessPublishSkipped_, std::memory_order_relaxed),
                      (unsigned long long) convo::consumeAtomic (witnessHoldOverflow_, std::memory_order_relaxed),
                      (unsigned long long) convo::consumeAtomic (witnessAllocatedNotPublished_, std::memory_order_relaxed));

        std::fprintf (f, "  \"enterFailuresByTag\": [");
        bool firstEnterFailure = true;
        for (std::uint32_t tagId = 0u; tagId <= 255u; ++tagId)
        {
            const std::uint64_t failures = convo::consumeAtomic (enterFailuresByTag_[tagId].value, std::memory_order_acquire);
            if (failures == 0ull)
                continue;

            std::fprintf (f, "%s{\"tagId\": %u, \"count\": %llu}",
                          firstEnterFailure ? "" : ", ",
                          tagId,
                          (unsigned long long) failures);
            firstEnterFailure = false;
        }
        std::fprintf (f, "],\n");

        std::fprintf (f, "  \"exitedByTag\": [");
        bool first = true;
        for (std::uint32_t tagId = 1u; tagId <= 255u; ++tagId)
        {
            const auto& agg = aggs_[tagId];
            const std::uint64_t count = convo::consumeAtomic (agg.count, std::memory_order_acquire);
            if (count == 0ull)
                continue;

            char tagText[kReaderTagTextBytes] {};
            std::uint64_t tagOrdinal = 0;
            const bool tagOk = convo::readerTagTable().lookup (tagId, tagText, tagOrdinal);

            const WitnessView witness = readWitness (agg, witnessPool_);

            // ★ 監査修正 3 (2026-11-28): 設計 §13.14 / §16.3.3 の状態別契約。
            //   ok 以外は区画属性（slot / thread / instance / provider / enterUs）を出さない。
            char maxHold[512] {};

            if (std::strcmp (witness.state, "ok") == 0)
            {
                std::snprintf (maxHold, sizeof (maxHold),
                    "\"maxHold\": {\"state\": \"ok\", \"holdUs\": %llu, \"slot\": %u, \"thread\": %llu, \"instance\": \"0x%llx\", \"provider\": \"0x%llx\", \"enterUs\": %llu, \"packed\": %llu}",
                    (unsigned long long) witness.holdUs,
                    witness.slot,
                    (unsigned long long) witness.thread,
                    (unsigned long long) witness.instance,
                    (unsigned long long) witness.provider,
                    (unsigned long long) witness.enterUs,
                    (unsigned long long) witness.packed);
            }
            else if (std::strcmp (witness.state, "inconsistent") == 0)
            {
                std::snprintf (maxHold, sizeof (maxHold),
                    "\"maxHold\": {\"state\": \"inconsistent\", \"holdUs\": %llu, \"maxHoldUsSeen\": %llu}",
                    (unsigned long long) witness.holdUs,
                    (unsigned long long) witness.maxHoldUsSeen);
            }
            else if (std::strcmp (witness.state, "missing") == 0
                     || std::strcmp (witness.state, "contended") == 0)
            {
                std::snprintf (maxHold, sizeof (maxHold),
                    "\"maxHold\": {\"state\": \"%s\", \"maxHoldUsSeen\": %llu}",
                    witness.state,
                    (unsigned long long) witness.maxHoldUsSeen);
            }
            else
            {
                std::snprintf (maxHold, sizeof (maxHold), "\"maxHold\": {\"state\": \"none\"}");
            }

            std::fprintf (f, "%s\n    {\"tag\": \"%s\", \"tagId\": %u, \"tagState\": \"%s\", \"tagSeq\": %llu, \"count\": %llu, \"maxHoldUs\": %llu, \"sumHoldUs\": %llu, %s}",
                          first ? "" : ",",
                          tagOk ? tagText : "",
                          tagId,
                          convo::readerTagStateText (tagOk ? ReaderTagState::Ok : ReaderTagState::Unknown),
                          (unsigned long long) tagOrdinal,
                          (unsigned long long) count,
                          (unsigned long long) convo::consumeAtomic (agg.maxHoldUs, std::memory_order_relaxed),
                          (unsigned long long) convo::consumeAtomic (agg.sumHoldUs, std::memory_order_relaxed),
                          maxHold);
            first = false;
        }
        std::fprintf (f, "%s],\n", first ? "" : "\n  ");

        std::fprintf (f, "  \"activeAtStage\": [");
        bool firstA = true;
        for (int i = 0; i < kRecords; ++i)
        {
            std::uint64_t v1 = convo::consumeAtomic (recs_[i].stateGen, std::memory_order_acquire);
            if ((v1 & 3ull) != 1ull)
                continue;

            const std::uint64_t v3 = (v1 & ~3ull) | 3ull;
            if (! convo::compareExchangeAtomic (recs_[i].stateGen, v1, v3,
                                                std::memory_order_acq_rel,
                                                std::memory_order_acquire))
            {
                (void) convo::fetchAddAtomic (dumpContended_, std::uint64_t{1},
                                              std::memory_order_relaxed);
                continue;
            }

            const std::uint64_t enter = convo::consumeAtomic (recs_[i].enterUs, std::memory_order_relaxed);
            const std::uint32_t slot = convo::consumeAtomic (recs_[i].slot, std::memory_order_relaxed);
            const std::uint32_t depth = convo::consumeAtomic (recs_[i].depth, std::memory_order_relaxed);
            const std::uint32_t tagId = convo::consumeAtomic (recs_[i].tagId, std::memory_order_relaxed);
            const std::uint64_t thread = convo::consumeAtomic (recs_[i].threadTag, std::memory_order_relaxed);
            const std::uint64_t instKey = convo::consumeAtomic (recs_[i].instKey, std::memory_order_relaxed);
            const std::uint64_t provKey = convo::consumeAtomic (recs_[i].provKey, std::memory_order_relaxed);
            const std::uint64_t generation = v1 >> 2;
            const std::uint32_t recordSeq = convo::consumeAtomic (recs_[i].seq, std::memory_order_relaxed);

            // 復帰 CAS（3→1）。失敗した行は出力しない（混在を出さない）。
            // ★ Step 4 修正 (2026-11-28): expected は T& のため非 const のローカルを使う。
            //   memory order・desired 値・失敗時の処理は変更しない。
            std::uint64_t expectedV3 = v3;
            if (! convo::compareExchangeAtomic (recs_[i].stateGen, expectedV3, v1,
                                                std::memory_order_release,
                                                std::memory_order_relaxed))
            {
                (void) convo::fetchAddAtomic (dumpSkippedRecords_, std::uint64_t{1},
                                              std::memory_order_relaxed);
                continue;
            }

            char tagText[kReaderTagTextBytes] {};
            std::uint64_t tagOrdinal = 0;
            const bool tagOk = convo::readerTagTable().lookup (tagId, tagText, tagOrdinal);
            const ReaderTagState tagState = (tagId == 0)
                                                ? ReaderTagState::Unset
                                                : (tagOk ? ReaderTagState::Ok : ReaderTagState::Unknown);

            std::fprintf (f,
                "%s\n    {\"tag\": \"%s\", \"tagId\": %u, \"tagState\": \"%s\", \"tagSeq\": %llu, \"slot\": %u, \"depth\": %u, \"thread\": %llu, \"instance\": \"0x%llx\", \"provider\": \"0x%llx\", \"enterUs\": %llu, \"holdUs\": %llu, \"seq\": %u, \"generation\": %llu}",
                firstA ? "" : ",",
                (tagState == ReaderTagState::Ok) ? tagText : "",
                tagId,
                convo::readerTagStateText (tagState),
                (unsigned long long) tagOrdinal,
                slot, depth,
                (unsigned long long) thread,
                (unsigned long long) instKey,
                (unsigned long long) provKey,
                (unsigned long long) enter,
                (unsigned long long) (now - enter),
                recordSeq,
                (unsigned long long) generation);
            firstA = false;
        }
        std::fprintf (f, "%s]\n}\n", firstA ? "" : "\n  ");
    }

#if defined(CONVOPEQ_READER_MEASURE_TEST_SEAMS)
    // ★ Phase 5 C: publishWitness が entry を書いた後・packed CAS の前に呼ばれる。
    //   並行逆転（小さい hold が後から packed を巻き戻さないこと）を決定的に検査する。
    using PublishWitnessAfterEntrySeam = std::add_pointer_t<void(std::uint64_t, void*)>;

    static void setPublishWitnessAfterEntrySeamForTest (PublishWitnessAfterEntrySeam fn, void* ctx) noexcept
    {
        convo::publishAtomic (witnessAfterEntrySeamCtx_, ctx, std::memory_order_release);
        convo::publishAtomic (witnessAfterEntrySeamFn_, fn, std::memory_order_release);
    }

    static void clearPublishWitnessAfterEntrySeamForTest() noexcept
    {
        setPublishWitnessAfterEntrySeamForTest (nullptr, nullptr);
    }

    inline static std::atomic<PublishWitnessAfterEntrySeam> witnessAfterEntrySeamFn_ { static_cast<PublishWitnessAfterEntrySeam> (nullptr) };
    inline static std::atomic<void*> witnessAfterEntrySeamCtx_ { nullptr };

    // ★ テスト専用 seam（この define がある TU にだけ存在する）。
    //   readWitness の 2 巡目を、sleep ではなく決定的に作るために使う。
    //   ctx 側が対象 Agg を非 const で保持し、maxHoldUs を動かす。
    using WitnessReadSeam = std::add_pointer_t<void(const void*, void*)>;

    static void setWitnessReadSeamForTest (WitnessReadSeam fn, void* ctx) noexcept
    {
        convo::publishAtomic (witnessReadSeamCtx_, ctx, std::memory_order_release);
        convo::publishAtomic (witnessReadSeamFn_, fn, std::memory_order_release);
    }

    static void clearWitnessReadSeamForTest() noexcept
    {
        setWitnessReadSeamForTest (nullptr, nullptr);
    }

    inline static std::atomic<WitnessReadSeam> witnessReadSeamFn_ { static_cast<WitnessReadSeam> (nullptr) };
    inline static std::atomic<void*> witnessReadSeamCtx_ { nullptr };
#endif
};

static_assert (std::atomic<std::uint32_t>::is_always_lock_free,
               "ReaderMeasureRegistry: uint32 atomic は lock-free");
static_assert (std::atomic<std::uint64_t>::is_always_lock_free,
               "ReaderMeasureRegistry: uint64 atomic は lock-free");

} // namespace convo
