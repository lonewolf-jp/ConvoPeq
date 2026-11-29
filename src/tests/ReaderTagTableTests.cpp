//==============================================================================
// ReaderTagTableTests.cpp
//
// Phase 4A (2026-11-28 Owner 承認: Phase 4 設計 v3.2.2 §16.10)
//   T61 ID 0 の予約
//   T62 容量と上限（ReaderTagTableT<3> / <256>）
//   T63 満杯時も既存タグは同じ ID
//   T64 満杯後に既存エントリを書き換えない
//   T65 テスト用の独立テーブルが本番テーブルを変えない
//   T73 同一タグの同時初回登録で同じ ID
//   T74 ID 範囲（0 / 255 / 256）と ReaderTagRef の正規化
//   T87 hash32 / strncmp の 31 バイト統一
//
// JUCE 非依存。本番 readerTagTable() は読み取り（件数）だけに使い、reset しない。
//==============================================================================

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "core/ReaderTagCell.h"

namespace
{
int g_failures = 0;

void check (bool cond, const char* what)
{
    std::printf ("  %s: %s\n", cond ? "ok  " : "FAIL", what);

    if (! cond)
        ++g_failures;
}

// ---- T61 / T74: ID 0 は予約。1..255 が有効。 ----
void checkIdZeroReserved()
{
    convo::ReaderTagTableT<8> table;

    const std::uint32_t a = table.resolve ("a");

    check (a >= 1u && a <= 7u, "T61 resolve returns a valid id (1..kLastId)");

    char text[32] {};
    std::uint64_t ordinal = 0;
    check (! table.lookup (0u, text, ordinal), "T61 lookup(0) is false");
    check (table.lookup (a, text, ordinal), "T61 lookup(resolved id) is true");
    check (std::strcmp (text, "a") == 0, "T61 lookup returns the stored text");
}

// ---- T62 / T63 / T74: 容量・上限・満杯時の既存解決 ----
void checkCapacityAndFull()
{
    convo::ReaderTagTableT<3> small;

    const std::uint32_t one = small.resolve ("one");
    const std::uint32_t two = small.resolve ("two");
    const std::uint32_t three = small.resolve ("three");

    check (one >= 1u && one <= 2u && two >= 1u && two <= 2u && one != two,
           "T62 ReaderTagTableT<3> assigns distinct ids in 1..2");
    check (three == 0u, "T62 the third distinct tag returns 0 (full)");
    check (small.resolve ("one") == one, "T63 a full table still resolves an existing tag");
    check (small.resolve ("two") == two, "T63 the second existing tag resolves to the same id");
    check (small.publishedEntries() == 2u, "T64 a full table keeps exactly kLastId entries");

    convo::ReaderTagTableT<256> big;
    bool allDistinct = true;
    bool idsUnique = true;
    std::vector<std::uint32_t> ids;
    bool seen[256] {};

    for (int i = 0; i < 255; ++i)
    {
        char tag[32] {};
        std::snprintf (tag, sizeof (tag), "tag-%03d", i);
        const std::uint32_t id = big.resolve (tag);
        ids.push_back (id);

        if (id == 0u || id > 255u)
            allDistinct = false;
        else if (seen[id])
            idsUnique = false;
        else
            seen[id] = true;
    }

    check (allDistinct, "T74 ReaderTagTableT<256> assigns ids 1..255");
    check (idsUnique, "T74 the 255 ids are unique");
    check (big.resolve ("overflow") == 0u, "T74 the 256th distinct tag returns 0");
    check (big.resolve ("tag-000") == ids[0], "T74 existing tags keep their id after full");

    char text[32] {};
    std::uint64_t ordinal = 0;
    check (! big.lookup (0u, text, ordinal), "T74 lookup(0) is false");
    check (! big.lookup (256u, text, ordinal), "T74 lookup(256) is false");
}

// ---- T65: 独立テーブルは本番テーブルを変えない ----
void checkTestIsolation()
{
    const std::uint32_t before = convo::readerTagTable().publishedEntries();

    convo::ReaderTagTableT<2> local;
    const std::uint32_t a = local.resolve ("isolation-a");
    const std::uint32_t b = local.resolve ("isolation-b");

    check (a == 1u && b == 0u, "T65 ReaderTagTableT<2> holds exactly one tag");
    check (convo::readerTagTable().publishedEntries() == before,
           "T65 the production table is unchanged by a local table");
}

// ---- T73: 同一タグの同時初回登録 ----
void checkConcurrentFirstResolve()
{
    bool allSame = true;
    bool allNonZero = true;

    for (int round = 0; round < 200; ++round)
    {
        convo::ReaderTagTableT<8> table;
        std::atomic<int> ready { 0 };
        std::atomic<bool> go { false };
        std::vector<std::uint32_t> results (8, 0u);
        std::vector<std::thread> threads;

        for (int t = 0; t < 8; ++t)
        {
            threads.emplace_back ([&, t] {
                ready.fetch_add (1);
                while (! go.load())
                    std::this_thread::yield();

                results[static_cast<std::size_t>(t)] = table.resolve ("same");
            });
        }

        while (ready.load() != 8)
            std::this_thread::yield();

        go.store (true);

        for (auto& th : threads)
            th.join();

        const std::uint32_t first = results[0];

        if (first == 0u)
            allNonZero = false;

        for (const std::uint32_t r : results)
            if (r != first)
                allSame = false;
    }

    check (allNonZero, "T73 concurrent first resolve never returns 0");
    check (allSame, "T73 8 threads resolve the same tag to the same id (200 rounds)");
}

// ---- T87: 31 バイト統一 ----
void checkThirtyOneByteTruncation()
{
    convo::ReaderTagTableT<8> table;

    // 31 バイトまで同じで 32 バイト目だけが異なる 2 つの入力。
    std::string a (31, 'x');
    std::string b = a;
    a += 'A';
    b += 'B';

    const std::uint32_t idA = table.resolve (a.c_str());
    const std::uint32_t idB = table.resolve (b.c_str());

    check (idA != 0u && idA == idB, "T87 32nd+ byte differences map to the same id");

    // 31 バイト目まで異なる入力は別 ID。
    std::string c (30, 'x');
    std::string d (30, 'x');
    c += 'C';
    d += 'D';

    check (table.resolve (c.c_str()) != table.resolve (d.c_str()),
           "T87 differences within 31 bytes map to different ids");

    // 保存文字列は 31 + NUL。
    char text[32] {};
    std::uint64_t ordinal = 0;
    check (table.lookup (idA, text, ordinal), "T87 the stored entry is resolvable");
    check (std::strlen (text) == 31u, "T87 the stored text is 31 bytes");
}

// ---- ReaderTagRef の正規化（T74） ----
void checkTagRefNormalize()
{
    convo::ReaderTagRef ref;
    check (ref.current() == 0u, "T74 a default ReaderTagRef is Unset");

    ref.assign (255u);
    check (ref.current() == 255u, "T74 assign(255) keeps 255");

    ref.assign (256u);
    check (ref.current() == 0u, "T74 assign(256) normalizes to 0");

    ref.assignIfDifferent (300u);
    check (ref.current() == 0u, "T74 assignIfDifferent(300) normalizes to 0");
}

} // namespace

int main()
{
    std::printf ("== ReaderTagTableTests ==\n");
    checkIdZeroReserved();
    checkCapacityAndFull();
    checkTestIsolation();
    checkConcurrentFirstResolve();
    checkThirtyOneByteTruncation();
    checkTagRefNormalize();

    if (g_failures != 0)
    {
        std::printf ("FAILED: %d check(s)\n", g_failures);
        return 1;
    }

    std::printf ("All ReaderTagTable checks passed.\n");
    return 0;
}
