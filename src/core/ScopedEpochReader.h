#pragma once

#include <cstdio>
#include <cstring>
#include <chrono>
#include <atomic>
#include <thread>
#include <functional>

#include <array>
#include <cstdint>
#include <limits>

#include "IReaderEpochProvider.h"
#include "ReaderTagCell.h"               // ★ Phase 4A: タグ ID の不変テーブル
#include "audioengine/AtomicAccess.h"   // ★ atomic 直接 dot-call を廃止

namespace convo
{

//==============================================================================
// ScopedEpochReader — RAII reader scope for NON-RT readers of EBR-managed objects.
//
// Why this exists (A-closure, reader safety):
//   A thread that loads a published pointer with acquire and then dereferences it can
//   be preempted between the load and the dereference. If the publisher unlinks the
//   object, retires it at the current epoch and a reclaimer runs while that reader is
//   NOT registered, getMinReaderEpoch() reports "no readers" and the object is freed
//   under the reader -> use-after-free.
//
//   Registering the reader BEFORE the load closes that window: the slot's epoch is
//   <= the epoch at which the object is retired, so `retireEpoch < minReaderEpoch`
//   cannot hold while the reader is inside. After the last dereference the guard
//   exits, and only then may the object be reclaimed.
//
// Contract:
//   * Construct (enter) BEFORE the first load of the published pointer.
//   * Destroy (exit) AFTER the last dereference of it.
//   * Fail-closed: when no slot can be obtained (registration closed after shutdown,
//     or all kMaxReaders slots are taken) active() is false and the caller MUST NOT
//     dereference the published pointer; return a safe default instead.
//
// Slot reuse:
//   A reader slot is registered once per (thread, provider) and then *re-acquired*
//   with IReaderEpochProvider::reacquireReaderSlot(), which is ownership-checked by
//   the provider. That check is what makes the cache safe: if a provider is destroyed
//   and a new one is constructed at the same address, the cached index belongs to the
//   old provider, re-acquire fails, and the slot is registered again (or the guard
//   fails closed when registration is closed). Without the ownership check a stale
//   cache entry would report active()==true with no real epoch protection.
//
// Cost: one re-acquire CAS + one enter/exit pair per scope; no allocation, no lock.
//==============================================================================
class ScopedEpochReader
{
private:
    struct TagIdInit {};

public:
    // ★ 計測 (2026-11-10 Owner 承認): 生成箇所を識別するタグ。
    //   既定は nullptr（従来どおり無タグで登録する）。
    //
    // ★ Phase 4A (v3.2.2 §16.8.4): この文字列入口は **非 RT 専用**。
    //   文字列の解決は ctor で完了し、以降は ID 経路だけを通る。
    //   tag == nullptr は resolve を呼ばず 0（untagged）にする。
    explicit ScopedEpochReader (IReaderEpochProvider& provider,
                                const char* tag = nullptr) noexcept
        : ScopedEpochReader (provider,
                             tag != nullptr ? convo::readerTagTable().resolve (tag) : 0u,
                             TagIdInit{})
    {
    }

    // ★ Phase 4A (v3.2.2 §16.8.4): RT 用の ID 入口。
    //   テーブル・文字列・ハッシュに触らない（resolve を呼ばない）。
    [[nodiscard]] static ScopedEpochReader fromTagId (IReaderEpochProvider& provider,
                                                      std::uint32_t tagId) noexcept
    {
        return ScopedEpochReader (provider, tagId, TagIdInit{});
    }

    ~ScopedEpochReader() { reset(); }

    ScopedEpochReader (const ScopedEpochReader&) = delete;
    ScopedEpochReader& operator= (const ScopedEpochReader&) = delete;

    ScopedEpochReader (ScopedEpochReader&& other) noexcept
        : provider_ (other.provider_),
          tagId_ (other.tagId_),
          depth_ (other.depth_),
          slot_ (other.slot_),
          measureIdx_ (other.measureIdx_)
    {
        other.provider_ = nullptr;
        other.slot_ = -1;
        other.measureIdx_ = -1;   // ★ 計測: 二重終了を防ぐ
    }

    ScopedEpochReader& operator= (ScopedEpochReader&&) = delete;

    /** True when a reader slot was obtained and enterReader() ran. */
    [[nodiscard]] bool active() const noexcept { return slot_ >= 0; }

    /** Reader slot index (diagnostics); -1 when inactive. */
    [[nodiscard]] int slotIndex() const noexcept { return slot_; }

    /** ★ Phase 4A: この guard が使うタグ ID（診断用）。 */
    [[nodiscard]] std::uint32_t tagId() const noexcept { return tagId_; }

private:
    // ★ Phase 4A: ID 入口の実体。オーバーロードの曖昧さを避けるため TagIdInit で区別する。
    ScopedEpochReader (IReaderEpochProvider& provider, std::uint32_t tagId, TagIdInit) noexcept
        : provider_ (&provider),
          tagId_ (convo::ReaderTagRef::normalize (tagId)),
          slot_ (acquireSlot (provider, tagId_, &depth_))
    {
        if (slot_ >= 0)
        {
            // ★ Phase 4A: slot のタグは最外層の取得時だけ設定する（nested は外側を維持）。
            if (depth_ == 1)
                provider_->setReaderSlotOwnerTag (slot_, tagId_);

            provider_->enterReader (slot_);
            // ★ 計測 (2026-11-11 Owner 承認): guard インスタンス単位の入場記録
            measureIdx_ = claimMeasureId (tagId_, static_cast<uint32_t> (slot_),
                                          static_cast<uint32_t> (depth_), &provider);
        }
    }

    void reset() noexcept
    {
        // ★ 計測: guard の退出を記録する（idx は 1 回だけ消費される）
        if (measureIdx_ >= 0)
        {
            closeMeasure (measureIdx_);
            measureIdx_ = -1;
        }

        if (provider_ != nullptr && slot_ >= 0)
        {
            provider_->exitReader (slot_);
            releaseSlot (*provider_, slot_);
        }

        provider_ = nullptr;
        slot_ = -1;
    }

    struct CacheEntry
    {
        const void* provider = nullptr;
        int slot = -1;
        int depth = 0;               // > 0 while this thread is inside the scope
        std::uint32_t lastUse = 0;   // キャッシュ全杯時の LRU 判定用
    };

    // ★ サポートするプロバイダはスレッドあたり 8 件まで。実用上は 1〜2 件
    //   （engine とその domain）である。全杯した場合は下の選択規則で 1 件を差し替える。
    static constexpr std::size_t kCacheEntries = 8;

    static std::array<CacheEntry, kCacheEntries>& cache() noexcept
    {
        // NOLINT(thread-local) RT-SAFE: used only by the non-RT reader path (never from the audio
        //   thread); POD, no destructor, one cache per thread, no cross-thread sharing.
        thread_local std::array<CacheEntry, kCacheEntries> entries {};   // NOLINT(thread-local) RT-SAFE: non-RT only, POD, no destructor, per-thread
        return entries;
    }

    // ★ 使用順の値。キャッシュはスレッド単位なので、最大値 + 1 で十分。
    //   thread_local カウンタを持たない（LINT-AE-011）。
    //   ★ 最大値が UINT32_MAX に達したら、次の +1 は 0 に巻き戻り、
    //     今使った provider が最古として退避される。巻き戻り直前に
    //     8 件の時刻を順位（1..N）に詰め直し、相対順序を保つ。
    static std::uint32_t nextUseValue() noexcept
    {
        std::uint32_t maxUse = 0;
        for (const auto& entry : cache())
            if (entry.lastUse > maxUse)
                maxUse = entry.lastUse;

        if (maxUse != std::numeric_limits<std::uint32_t>::max())
            return maxUse + 1u;

        compactUseValues();
        std::uint32_t compactedMax = 0;
        for (const auto& entry : cache())
            if (entry.lastUse > compactedMax)
                compactedMax = entry.lastUse;
        return compactedMax + 1u;
    }

    // ★ 巻き戻り直前の詰め直し。lastUse の昇順に 1..N を振り直し、
    //   触らないエントリの相対順序をそのまま保つ。
    static void compactUseValues() noexcept
    {
        auto& entries = cache();
        std::array<bool, kCacheEntries> ranked {};
        std::array<std::uint32_t, kCacheEntries> ranks {};
        std::uint32_t nextRank = 0;
        for (std::size_t step = 0; step < kCacheEntries; ++step)
        {
            std::size_t best = kCacheEntries;
            std::uint32_t bestUse = 0;
            for (std::size_t i = 0; i < kCacheEntries; ++i)
            {
                if (ranked[i])
                    continue;
                if (best == kCacheEntries || entries[i].lastUse < bestUse)
                {
                    best = i;
                    bestUse = entries[i].lastUse;
                }
            }
            if (best == kCacheEntries)
                break;
            ranked[best] = true;
            ranks[best] = ++nextRank;
        }
        for (std::size_t i = 0; i < kCacheEntries; ++i)
            if (ranked[i])
                entries[i].lastUse = ranks[i];
    }

    static CacheEntry* find (const IReaderEpochProvider& provider) noexcept
    {
        for (auto& entry : cache())
            if (entry.provider == &provider)
            {
                entry.lastUse = nextUseValue();
                return &entry;
            }

        return nullptr;
    }

    // ★ 差し替え対象（最も古いエントリ）を選ぶ。depth > 0 は使用中なので対象外。
    //   キャッシュはスレッドあたり kCacheEntries 件までで、それを超えると
    //   最も古い provider が差し替えられる。差し替えられた provider の
    //   スコープは fail-closed（非アクティブ）になるが、保護なしの読みは生じない。
    //   エントリの provider ポインタは解放済みを指し得るため、逆参照しない。
    static CacheEntry* findEvictionCandidate() noexcept
    {
        CacheEntry* victim = nullptr;
        for (auto& entry : cache())
        {
            if (entry.provider == nullptr || entry.depth > 0)
                continue;
            if (victim == nullptr || entry.lastUse < victim->lastUse)
                victim = &entry;
        }
        return victim;
    }

    static CacheEntry* findFree() noexcept
    {
        for (auto& entry : cache())
            if (entry.provider == nullptr)
                return &entry;

        return nullptr;
    }

    static int acquireSlot (IReaderEpochProvider& provider, std::uint32_t tagId = 0u,
                            int* outDepth = nullptr) noexcept
    {
        if (auto* entry = find (provider))
        {
            if (entry->depth > 0)          // nested scope on this thread: reuse the slot
            {
                ++entry->depth;
                if (outDepth != nullptr) *outDepth = entry->depth;
                return entry->slot;
            }

            // Ownership-checked re-acquire: succeeds only while this thread still owns
            // the slot in THIS provider. A recycled provider address fails here.
            if (provider.reacquireReaderSlot (entry->slot))
            {
                entry->depth = 1;
                if (outDepth != nullptr) *outDepth = 1;
                return entry->slot;
            }

            // ★ WORK113 R1: ここでキャッシュを消さない。拒否の理由には、一時的な
            //   排除（shutdown の強制解放中）も含まれる。ここで捨てると、登録が閉じた後は
            //   再登録できず、排除が解除されても再入場できなくなる。
            //   エントリは再登録が成功したとき、またはキャッシュが全杯したときに
            //   差し替える（下の LRU）。
        }

        // ★ Phase 4A (v3.2.2 §16.8.4): 文字列ではなく事前解決済みの ID で登録する（RT 可）。
        const int slot = provider.registerReaderThreadWithTagId (tagId);

        if (slot < 0)
            return -1;   // fail-closed: registration closed or slots exhausted

        // ★ 監査修正 5 (2026-11-28): 新規登録が成功した時点で外側 depth は 1。
        //   キャッシュに空きも eviction candidate もない場合でも必ず 1 にする
        //   （ここを落とすと depth_ == 0 のままタグ設定を飛ばしてしまう）。
        if (outDepth != nullptr) *outDepth = 1;

        if (auto* entry = find (provider))
        {
            // 旧 slot は不要になるが、他スレッドの slot ではないため放置する。
            entry->slot = slot;
            entry->depth = 1;
        }
        else if (auto* entry = findFree())
        {
            entry->provider = &provider;
            entry->slot = slot;
            entry->depth = 1;
            entry->lastUse = nextUseValue();
        }
        else if (auto* victim = findEvictionCandidate())
        {
            // ★ 拒否されたエントリを保持する代わりに、キャッシュが全杯したら
            //   最も古いエントリと差し替える。保持を続けると 4 件が埋まり、
            //   後から登録した provider がキャッシュされず、登録閉鎖後に
            //   再入場できなくなる。
            victim->provider = &provider;
            victim->slot = slot;
            victim->depth = 1;
            victim->lastUse = nextUseValue();
        }

        return slot;
    }

    static void releaseSlot (const IReaderEpochProvider& provider, int slot) noexcept
    {
        if (auto* entry = find (provider))
            if (entry->slot == slot && entry->depth > 0)
                --entry->depth;
    }

    IReaderEpochProvider* provider_ = nullptr;
    std::uint32_t tagId_ = 0;   // ★ Phase 4A: 事前解決済みのタグ ID
    // ★ Step 4 修正 (2026-11-28): depth_ は slot_ の初期化中に acquireSlot() が
    //   書き込むため、必ず slot_ より先に初期化される宣言順にする。
    int depth_ = 0;         // ★ 計測: 入場時のネスト深さ
    int slot_ = -1;
    int measureIdx_ = -1;   // ★ 計測: 固定表のレコード番号

public:
    //==========================================================================
    // ★ 計測 (2026-11-11 Owner 限定承認): guard インスタンス単位の入退場記録
    //   固定容量・atomic のみ。動的確保・mutex・RT ログは使わない。
    //   EBR の入場・退出・epoch・所有権・reclaim 判定には一切影響しない。
    //==========================================================================
    static constexpr int kMeasureSlots = 512;   // ★ 64 では 1 実行で飽和した（実測 64 件）

    struct MeasureRecord
    {
        std::atomic<uint8_t>  state;             // 0=free 1=active 2=exited
        std::atomic<uint64_t> enterUs;
        std::atomic<uint64_t> exitUs;
        std::atomic<uint64_t> threadTag;
        std::atomic<uint64_t> providerKey;
        std::atomic<uint32_t> slot;
        std::atomic<uint32_t> depth;
        std::atomic<uint32_t> seq;
        std::atomic<uint32_t> tagId;             // ★ Phase 4A: char tag[32] を置換

        // ★ icx (Clang) 対応: 既定メンバ初期化子は外側クラス定義内では使えない。
        //   static inline 配列 measure_ の {} 初期化のため constexpr ctor にする。
        constexpr MeasureRecord() noexcept
            : state(0), enterUs(0), exitUs(0), threadTag(0), providerKey(0),
              slot(0xFFFFFFFFu), depth(0), seq(0), tagId(0) {}
    };

    static inline MeasureRecord measure_[kMeasureSlots]{};
    static inline std::atomic<uint32_t> measureSeq_{0};
    static inline std::atomic<uint64_t> measureFailures_{0};   // ★ 計測: 容量不足

    static std::uint64_t nowUsMeas() noexcept
    {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    // 文字列版（非 RT）。既存の呼出し元の互換を維持する。
    static int claimMeasure (const char* tag, std::uint32_t slot, std::uint32_t depth,
                             const void* provider) noexcept
    {
        const std::uint32_t tagId = (tag != nullptr)
                                        ? convo::readerTagTable().resolve (tag)
                                        : 0u;
        return claimMeasureId (tagId, slot, depth, provider);
    }

    // ID 版（RT 可）。tagId を 1 store するだけで、memset / strncpy をしない。
    static int claimMeasureId (std::uint32_t tagId, std::uint32_t slot, std::uint32_t depth,
                               const void* provider) noexcept
    {
        if (tagId > convo::ReaderTagRef::kMaxTagId)
            tagId = 0u;

        for (int i = 0; i < kMeasureSlots; ++i)
        {
            std::uint8_t expected = 0;
            if (convo::compareExchangeAtomic (measure_[i].state, expected, 1,
                                              std::memory_order_acq_rel,
                                              std::memory_order_relaxed))
            {
                convo::publishAtomic (measure_[i].enterUs, nowUsMeas(), std::memory_order_relaxed);
                convo::publishAtomic (measure_[i].exitUs, std::uint64_t{0}, std::memory_order_relaxed);
                convo::publishAtomic (measure_[i].slot, slot, std::memory_order_relaxed);
                convo::publishAtomic (measure_[i].depth, depth, std::memory_order_relaxed);
                convo::publishAtomic (measure_[i].providerKey, static_cast<std::uint64_t> (
                    reinterpret_cast<std::uintptr_t> (provider)), std::memory_order_relaxed);
                convo::publishAtomic (measure_[i].threadTag,
                    static_cast<std::uint64_t> (std::hash<std::thread::id>{}(std::this_thread::get_id())),
                    std::memory_order_relaxed);
                convo::publishAtomic (measure_[i].seq,
                                      convo::fetchAddAtomic (measureSeq_, std::uint32_t{1},
                                                             std::memory_order_relaxed) + 1u,
                                      std::memory_order_relaxed);
                // ★ 既存 race は別 Issue のまま（state=1 の公開後に tagId を書く）。
                convo::publishAtomic (measure_[i].tagId, tagId, std::memory_order_relaxed);
                return i;
            }
        }
        (void) convo::fetchAddAtomic (measureFailures_, std::uint64_t{1}, std::memory_order_relaxed);
        return -1;
    }

    static void closeMeasure (int idx) noexcept
    {
        if (idx < 0 || idx >= kMeasureSlots)
            return;
        convo::publishAtomic (measure_[idx].exitUs, nowUsMeas(), std::memory_order_relaxed);
        convo::publishAtomic (measure_[idx].state, static_cast<std::uint8_t>(2),
                              std::memory_order_release);
    }

    // タグ ID の解決結果（非 RT）。
    static void resolveMeasureTag (std::uint32_t tagId, char out[kReaderTagTextBytes],
                                   std::uint64_t& ordinalOut) noexcept
    {
        ordinalOut = 0;
        if (out != nullptr)
            out[0] = '\0';

        if (tagId == 0u)
            return;

        (void) convo::readerTagTable().lookup (tagId, out, ordinalOut);
    }

    // NonRT から呼ぶこと。タグ別集計と「終了時に active な guard」を分けて出す。
    static void dumpMeasure (std::FILE* f) noexcept
    {
        if (f == nullptr)
            return;

        const std::uint64_t now = nowUsMeas();
        std::fprintf (f, "{\n  \"schema\": \"guard_instance_measure_v1\",\n");
        std::fprintf (f, "  \"slots\": %d,\n", kMeasureSlots);

        // --- タグ別集計（退出済みのみ）。★ Phase 4A: tagId でグループ化する。 ---
        std::fprintf (f, "  \"exitedByTag\": [");
        bool firstTag = true;
        for (int i = 0; i < kMeasureSlots; ++i)
        {
            const auto& r = measure_[i];
            if (convo::consumeAtomic (r.state, std::memory_order_acquire) != 2)
                continue;

            const std::uint32_t tagId = convo::consumeAtomic (r.tagId, std::memory_order_relaxed);

            // 同じ tagId は 1 回だけ出す。
            bool already = false;
            for (int j = 0; j < i; ++j)
            {
                const auto& q = measure_[j];
                if (convo::consumeAtomic (q.state, std::memory_order_acquire) == 2
                    && convo::consumeAtomic (q.tagId, std::memory_order_relaxed) == tagId)
                {
                    already = true;
                    break;
                }
            }
            if (already)
                continue;

            std::uint32_t count = 0;
            std::uint64_t maxHold = 0;
            std::uint64_t sumHold = 0;
            for (int j = 0; j < kMeasureSlots; ++j)
            {
                const auto& q = measure_[j];
                if (convo::consumeAtomic (q.state, std::memory_order_acquire) != 2)
                    continue;
                if (convo::consumeAtomic (q.tagId, std::memory_order_relaxed) != tagId)
                    continue;
                const std::uint64_t h = convo::consumeAtomic (q.exitUs, std::memory_order_relaxed)
                                        - convo::consumeAtomic (q.enterUs, std::memory_order_relaxed);
                ++count;
                sumHold += h;
                if (h > maxHold)
                    maxHold = h;
            }

            char tagText[kReaderTagTextBytes] {};
            std::uint64_t tagOrdinal = 0;
            resolveMeasureTag (tagId, tagText, tagOrdinal);
            const ReaderTagState tagState = (tagId == 0u)
                                                ? ReaderTagState::Unset
                                                : (tagText[0] != '\0' ? ReaderTagState::Ok
                                                                      : ReaderTagState::Unknown);

            std::fprintf (f, "%s\n    {\"tag\": \"%s\", \"tagId\": %u, \"tagState\": \"%s\", \"tagSeq\": %llu, \"count\": %u, \"maxHoldUs\": %llu, \"sumHoldUs\": %llu}",
                          firstTag ? "" : ",", tagText, tagId,
                          convo::readerTagStateText (tagState),
                          (unsigned long long) tagOrdinal,
                          count,
                          (unsigned long long) maxHold,
                          (unsigned long long) sumHold);
            firstTag = false;
        }
        std::fprintf (f, "%s],\n", firstTag ? "" : "\n  ");

        // --- 終了時に active な guard ---
        std::fprintf (f, "  \"activeAtExit\": [");
        bool firstActive = true;
        for (int i = 0; i < kMeasureSlots; ++i)
        {
            const auto& r = measure_[i];
            if (convo::consumeAtomic (r.state, std::memory_order_acquire) != 1)
                continue;

            const std::uint64_t enter = convo::consumeAtomic (r.enterUs, std::memory_order_relaxed);
            const std::uint32_t tagId = convo::consumeAtomic (r.tagId, std::memory_order_relaxed);

            char tagText[kReaderTagTextBytes] {};
            std::uint64_t tagOrdinal = 0;
            resolveMeasureTag (tagId, tagText, tagOrdinal);
            const ReaderTagState tagState = (tagId == 0u)
                                                ? ReaderTagState::Unset
                                                : (tagText[0] != '\0' ? ReaderTagState::Ok
                                                                      : ReaderTagState::Unknown);

            std::fprintf (f,
                "%s\n    {\"tag\": \"%s\", \"tagId\": %u, \"tagState\": \"%s\", \"tagSeq\": %llu, \"slot\": %u, \"depth\": %u, \"thread\": %llu, \"provider\": \"0x%llx\", \"enterUs\": %llu, \"holdUs\": %llu, \"seq\": %u}",
                firstActive ? "" : ",", tagText, tagId,
                convo::readerTagStateText (tagState),
                (unsigned long long) tagOrdinal,
                convo::consumeAtomic (r.slot, std::memory_order_relaxed),
                convo::consumeAtomic (r.depth, std::memory_order_relaxed),
                (unsigned long long) convo::consumeAtomic (r.threadTag, std::memory_order_relaxed),
                (unsigned long long) convo::consumeAtomic (r.providerKey, std::memory_order_relaxed),
                (unsigned long long) enter,
                (unsigned long long) (now - enter),
                convo::consumeAtomic (r.seq, std::memory_order_relaxed));
            firstActive = false;
        }
        std::fprintf (f, "%s],\n", firstActive ? "" : "\n  ");

        // --- ネスト深さの分布（active のみ） ---
        std::fprintf (f, "  \"activeDepthHistogram\": {");
        bool firstDepth = true;
        for (std::uint32_t d = 1; d <= 8; ++d)
        {
            int n = 0;
            for (int i = 0; i < kMeasureSlots; ++i)
                if (convo::consumeAtomic (measure_[i].state, std::memory_order_acquire) == 1
                    && convo::consumeAtomic (measure_[i].depth, std::memory_order_relaxed) == d)
                    ++n;
            if (n == 0)
                continue;
            std::fprintf (f, "%s\"%u\": %d", firstDepth ? "" : ", ", d, n);
            firstDepth = false;
        }
        std::fprintf (f, "}\n}\n");
    }
};

} // namespace convo
