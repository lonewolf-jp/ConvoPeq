//==============================================================================
// ReaderTagCell.h
//
// Phase 4A (2026-11-28 Owner 承認: Phase 4 設計 v3.2.2 §16.2)
//
// Reader 識別タグの「不変テーブル + 単一 atomic id」。
//   - ID は 0 = Unset（予約）、1〜255 = 有効。256 以上は 0 に正規化する。
//   - 探索は 1 + ((hash + probe) % kProbeModulus) の全 probe（削除が無いため
//     最初の空きスロットで打ち切ってよい）。
//   - 挿入だけを非 RT の std::mutex で直列化する。fast path / lookup はロックしない。
//   - タグ文字列はエントリに write-once で置き、state=1 の release で公開する。
//   - RT から resolve / lookup を呼ばない（§16.8 の許可表）。
//
// 本番インスタンスは readerTagTable() の関数ローカル static だけである。
// テストは ReaderTagTableT<Capacity> のローカルインスタンスを使い、
// 本番の公開済み ID を reset しない（§16.2.4 / §16.4）。
//==============================================================================
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "audioengine/AtomicAccess.h"

namespace convo
{

// タグの解決状態（診断 3 API で共通）。
enum class ReaderTagState : std::uint8_t
{
    Unset   = 0,
    Ok      = 1,
    Unknown = 2
};

[[nodiscard]] inline const char* readerTagStateText (ReaderTagState state) noexcept
{
    switch (state)
    {
        case ReaderTagState::Ok:      return "ok";
        case ReaderTagState::Unknown: return "unknown";
        case ReaderTagState::Unset:
        default:                      return "unset";
    }
}

// 保存文字列のバイト数（31 バイト + NUL）。
inline constexpr std::size_t kReaderTagTextBytes = 32;

// FNV-1a 32-bit。最大 31 バイト（保存文字列 31 + NUL と一致）。
// NUL を含めてハッシュし、NUL で終了する。strlen は使わない。
[[nodiscard]] inline std::uint32_t readerTagHash32 (const char* text) noexcept
{
    constexpr std::uint32_t kOffsetBasis = 2166136261u;
    constexpr std::uint32_t kPrime       = 16777619u;

    std::uint32_t h = kOffsetBasis;

    if (text == nullptr)
        return h;

    for (std::size_t i = 0; i < kReaderTagTextBytes - 1u; ++i)
    {
        const auto c = static_cast<unsigned char> (text[i]);
        h ^= static_cast<std::uint32_t> (c);
        h *= kPrime;

        if (c == 0u)
            break;
    }

    return h;
}

// スロットが持つ「現在のタグ」。1 語なので torn しない。
class ReaderTagRef
{
public:
    static constexpr std::uint32_t kMaxTagId = 255u;

    constexpr ReaderTagRef() noexcept = default;

    [[nodiscard]] static constexpr std::uint32_t normalize (std::uint32_t id) noexcept
    {
        return id > kMaxTagId ? 0u : id;
    }

    // 入口で >255 を 0 に正規化する。
    void assign (std::uint32_t id) noexcept
    {
        convo::publishAtomic (id_, normalize (id), std::memory_order_release);
    }

    [[nodiscard]] std::uint32_t current() const noexcept
    {
        return convo::consumeAtomic (id_, std::memory_order_acquire);
    }

    // 等しければ書かない（RT は 1 load、変化時のみ +1 store）。
    void assignIfDifferent (std::uint32_t id) noexcept
    {
        const std::uint32_t normalized = normalize (id);

        if (current() == normalized)
            return;

        convo::publishAtomic (id_, normalized, std::memory_order_release);
    }

private:
    std::atomic<std::uint32_t> id_ { 0 };
};

// タグ文字列の不変テーブル。登録（resolve）は非 RT 専用。
template <std::size_t Capacity>
class ReaderTagTableT
{
public:
    static_assert (Capacity >= 2 && Capacity <= 256, "ReaderTagTableT: 2 <= Capacity <= 256");

    static constexpr std::size_t   kMaxEntries   = Capacity;
    static constexpr std::uint32_t kLastId       = static_cast<std::uint32_t> (Capacity - 1u);
    static constexpr std::uint32_t kProbeModulus = static_cast<std::uint32_t> (Capacity - 1u);

    ReaderTagTableT() = default;
    ReaderTagTableT (const ReaderTagTableT&) = delete;
    ReaderTagTableT& operator= (const ReaderTagTableT&) = delete;

    // 0 = 満杯 / 失敗 / 無効文字列。1..kLastId = 有効 ID。非 RT 専用。
    std::uint32_t resolve (const char* tag) noexcept
    {
        if (tag == nullptr || tag[0] == '\0')
        {
            (void) convo::fetchAddAtomic (invalidTagStrings_, std::uint64_t{1},
                                          std::memory_order_relaxed);
            return 0u;
        }

        const std::uint32_t h    = readerTagHash32 (tag);
        const std::uint32_t base = h % kProbeModulus;

        // --- fast path: 公開済みエントリだけを読む。ロックも書込みもしない。 ---
        for (std::uint32_t probe = 0; probe < kProbeModulus; ++probe)
        {
            const std::uint32_t idx = 1u + ((base + probe) % kProbeModulus);
            const std::uint32_t s   = convo::consumeAtomic (entries_[idx].state,
                                                            std::memory_order_acquire);

            if (s == 2u)   // 書き込み中: slow path へ（同じタグの可能性がある）
                break;

            if (s == 0u)   // 空き: 削除が無いので、これより先に既存タグは無い
                break;

            if (convo::consumeAtomic (entries_[idx].hash, std::memory_order_relaxed) == h
                && std::strncmp (entries_[idx].text, tag, kReaderTagTextBytes - 1u) == 0)
            {
                return idx;
            }
        }

        // --- slow path: 挿入を含む。非 RT の登録だけがここへ来る。 ---
        try
        {
            std::lock_guard<std::mutex> lock (insertMutex_);

            // 2 人目はここで 1 人目の公開を待ち、再探索で同じ ID を見つける。
            for (std::uint32_t probe = 0; probe < kProbeModulus; ++probe)
            {
                const std::uint32_t idx = 1u + ((base + probe) % kProbeModulus);
                const std::uint32_t s   = convo::consumeAtomic (entries_[idx].state,
                                                                std::memory_order_acquire);

                if (s == 1u)
                {
                    if (convo::consumeAtomic (entries_[idx].hash, std::memory_order_relaxed) == h
                        && std::strncmp (entries_[idx].text, tag, kReaderTagTextBytes - 1u) == 0)
                    {
                        return idx;
                    }

                    continue;
                }

                if (s == 0u)
                {
                    // 挿入は mutex 下なので CAS は不要。state=2 で本文を書き、state=1 で公開する。
                    convo::publishAtomic (entries_[idx].state, 2u, std::memory_order_relaxed);
                    convo::publishAtomic (entries_[idx].hash, h, std::memory_order_relaxed);
                    convo::publishAtomic (entries_[idx].ordinal,
                                          convo::fetchAddAtomic (nextOrdinal_, std::uint64_t{1},
                                                                 std::memory_order_relaxed) + 1u,
                                          std::memory_order_relaxed);
                    std::memset (entries_[idx].text, 0, kReaderTagTextBytes);
                    std::strncpy (entries_[idx].text, tag, kReaderTagTextBytes - 1u);
                    convo::publishAtomic (entries_[idx].state, 1u, std::memory_order_release);
                    return idx;
                }

                // s == 2: mutex 下では他の書き手がいない。観測したら次へ（防御的）。
            }

            (void) convo::fetchAddAtomic (resolveFailures_, std::uint64_t{1},
                                          std::memory_order_relaxed);
            return 0u;   // 満杯
        }
        catch (...)
        {
            (void) convo::fetchAddAtomic (resolveFailures_, std::uint64_t{1},
                                          std::memory_order_relaxed);
            return 0u;   // lock 失敗は fail-closed
        }
    }

    // id が 1..kLastId で、エントリが公開済みのときだけ true。非 RT（診断）。
    bool lookup (std::uint32_t id, char out[kReaderTagTextBytes],
                 std::uint64_t& ordinalOut) const noexcept
    {
        if (out != nullptr)
            out[0] = '\0';

        ordinalOut = 0;

        if (id == 0u || id > kLastId)
            return false;

        const std::uint32_t s = convo::consumeAtomic (entries_[id].state,
                                                      std::memory_order_acquire);
        if (s != 1u)
            return false;

        if (out != nullptr)
        {
            std::strncpy (out, entries_[id].text, kReaderTagTextBytes - 1u);
            out[kReaderTagTextBytes - 1u] = '\0';
        }

        ordinalOut = convo::consumeAtomic (entries_[id].ordinal, std::memory_order_relaxed);
        return true;
    }

    [[nodiscard]] std::uint64_t resolveFailures() const noexcept
    {
        return convo::consumeAtomic (resolveFailures_, std::memory_order_acquire);
    }

    [[nodiscard]] std::uint64_t invalidTagStrings() const noexcept
    {
        return convo::consumeAtomic (invalidTagStrings_, std::memory_order_acquire);
    }

    [[nodiscard]] std::uint32_t publishedEntries() const noexcept
    {
        std::uint32_t n = 0;

        for (std::uint32_t id = 1u; id <= kLastId; ++id)
            if (convo::consumeAtomic (entries_[id].state, std::memory_order_acquire) == 1u)
                ++n;

        return n;
    }

private:
    struct Entry
    {
        std::atomic<std::uint32_t> state { 0 };   // 0=free 2=writing 1=published
        std::atomic<std::uint32_t> hash { 0 };
        std::atomic<std::uint64_t> ordinal { 0 };
        char text[kReaderTagTextBytes] {};        // 公開後は不変（plain）

        // ★ icx (Clang) 対応: 既定メンバ初期化子は外側クラス定義内で扱いが揺れるため
        //   constexpr ctor に統一する（既存 Record / Agg と同じ方針）。
        constexpr Entry() noexcept : state (0), hash (0), ordinal (0), text {} {}
    };

    Entry entries_[Capacity] {};
    std::atomic<std::uint64_t> nextOrdinal_ { 0 };
    std::atomic<std::uint64_t> resolveFailures_ { 0 };
    std::atomic<std::uint64_t> invalidTagStrings_ { 0 };
    std::mutex insertMutex_;   // 非 RT の挿入だけを直列化する
};

using ReaderTagTable = ReaderTagTableT<256>;

static_assert (ReaderTagTable::kLastId == 255u, "ReaderTagTable: 有効 ID は 1..255");
static_assert (ReaderTagTable::kProbeModulus == 255u, "ReaderTagTable: probe modulus は 255");
static_assert (std::atomic<std::uint32_t>::is_always_lock_free,
               "ReaderTagRef: uint32 atomic は lock-free");

// 初期化順序を固定する（静的初期化の順序問題を避ける）。
inline ReaderTagTable& readerTagTable() noexcept
{
    static ReaderTagTable table;
    return table;
}

} // namespace convo
