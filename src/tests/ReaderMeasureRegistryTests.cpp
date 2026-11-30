//==============================================================================
// ReaderMeasureRegistryTests.cpp
//
// Phase 4A (2026-11-28 Owner 承認: Phase 4 設計 v3.2.2 §16.10)
//   T52 packed witness は 1 語で hold と entry を決める（entry は不変）
//   T53 packed CAS の競合で単調性を壊さない
//   T54 WitnessPool の容量到達（再利用しない・packed を壊さない）
//   T55 packed の hold と maxHoldUs の不一致は inconsistent
//   T56 2 writer（100 / 110）で packed は単調（100 を出さない）
//   T66 WitnessPool<2> は 2 個で永久 false
//   T67 packed の上限 44-bit（203.6 日）と pack/unpack 一致
//   T68 Record は全フィールド atomic で char tag[32] を持たない
//   T69 claim(const char*) と claimId(id) が同じ記録先を使う
//   T72 Agg を tagId で直接引き、タグ文字列はテーブルから解決する
//       + witness の slot 帰属（監査修正 1）
//   T60 readWitness の 2 巡再試行（監査修正 2・決定論的 seam）
//   dump の状態別 JSON 契約（監査修正 3・§13.14 / §16.3.3）
//
// JUCE 非依存。本番の aggs_ / witnessPool_ は dump 以外では読み取りのみ。
//==============================================================================

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>

#include "core/ReaderMeasureRegistry.h"

namespace
{
int g_failures = 0;

void check (bool cond, const char* what)
{
    std::printf ("  %s: %s\n", cond ? "ok  " : "FAIL", what);

    if (! cond)
        ++g_failures;
}

using Registry = convo::ReaderMeasureRegistry;
using Pool2 = convo::WitnessPool<2>;

// ---- T66: WitnessPool<2> は wrap せず再利用しない ----
void checkWitnessPool()
{
    Pool2 pool;
    std::uint32_t a = 0xFFFFFFFFu;
    std::uint32_t b = 0xFFFFFFFFu;
    std::uint32_t c = 0xFFFFFFFFu;

    check (pool.allocate (a) && a == 0u, "T66 first allocate returns index 0");
    check (pool.allocate (b) && b == 1u, "T66 second allocate returns index 1");
    check (! pool.allocate (c), "T66 the third allocate is refused");
    check (pool.allocate (c) == false, "T66 the refusal is permanent (no wrap)");
    check (pool.exhaustedCount() >= 2u, "T66 exhaustion is counted");
}

// ---- T67: packed の 44-bit 上限 ----
void checkPacked()
{
    constexpr std::uint64_t kMax = 0xFFFFFFFFFFFull;

    check (convo::packWitness (0u, 0u) == 1ull, "T67 pack(0,0) = index 1");
    check (convo::packWitness (1u, 0u) == ((1ull << 20) | 1ull), "T67 pack(1,0) layout");
    check (convo::packWitness (kMax, 255u) == ((kMax << 20) | 256ull),
           "T67 pack(kHoldMax, 255) keeps the full 44-bit hold");
    check ((kMax << 20) <= 0xFFFFFFFFFFFFF000ull, "T67 44-bit hold stays inside 64 bits");
    check (convo::kWitnessHoldMax == kMax, "T67 kWitnessHoldMax is 44-bit");
}

// ---- T68: Record の全フィールド atomic ----
void checkRecordLayout()
{
    static_assert (std::is_same_v<decltype (Registry::Record::stateGen), std::atomic<std::uint64_t>>);
    static_assert (std::is_same_v<decltype (Registry::Record::enterUs), std::atomic<std::uint64_t>>);
    static_assert (std::is_same_v<decltype (Registry::Record::instKey), std::atomic<std::uint64_t>>);
    static_assert (std::is_same_v<decltype (Registry::Record::provKey), std::atomic<std::uint64_t>>);
    static_assert (std::is_same_v<decltype (Registry::Record::threadTag), std::atomic<std::uint64_t>>);
    static_assert (std::is_same_v<decltype (Registry::Record::slot), std::atomic<std::uint32_t>>);
    static_assert (std::is_same_v<decltype (Registry::Record::depth), std::atomic<std::uint32_t>>);
    static_assert (std::is_same_v<decltype (Registry::Record::tagId), std::atomic<std::uint32_t>>);

    static_assert (std::is_same_v<decltype (Registry::Agg::count), std::atomic<std::uint64_t>>);
    static_assert (std::is_same_v<decltype (Registry::Agg::maxHoldUs), std::atomic<std::uint64_t>>);
    static_assert (std::is_same_v<decltype (Registry::Agg::sumHoldUs), std::atomic<std::uint64_t>>);
    static_assert (std::is_same_v<decltype (Registry::Agg::witnessPacked), std::atomic<std::uint64_t>>);

    Registry::Record rec;
    check (rec.stateGen.is_lock_free(), "T68 Record::stateGen is lock-free");
    check (rec.tagId.is_lock_free(), "T68 Record::tagId is lock-free");
    check (rec.slot.load (std::memory_order_relaxed) == 0xFFFFFFFFu,
           "T68 Record::slot starts as unset");
}

// ---- T60: readWitness の 2 巡再試行（決定論的 seam） ----
#if defined(CONVOPEQ_READER_MEASURE_TEST_SEAMS)
namespace
{
struct SeamState
{
    Registry::Agg* target { nullptr };
    int bumps { 0 };
};

void bumpMaxHoldSeam (const void* aggPtr, void* ctx)
{
    auto* state = static_cast<SeamState*> (ctx);

    if (state == nullptr || state->target == nullptr)
        return;

    if (aggPtr != static_cast<const void*> (state->target))
        return;

    ++state->bumps;

    convo::publishAtomic (state->target->maxHoldUs,
                          static_cast<std::uint64_t> (100 + state->bumps * 10),
                          std::memory_order_relaxed);
}
} // namespace
#endif

void checkWitnessTwoPassRetry()
{
#if defined(CONVOPEQ_READER_MEASURE_TEST_SEAMS)
    Registry::Agg agg {};
    Pool2 pool;

    Registry::publishWitness (agg, pool, 3u, 100u, 0u, 0u, 0u);

    SeamState state { &agg, 0 };
    Registry::setWitnessReadSeamForTest (&bumpMaxHoldSeam, &state);

    const auto view = Registry::readWitness (agg, pool);

    Registry::clearWitnessReadSeamForTest();

    check (std::strcmp (view.state, "contended") == 0,
           "T60 a second unstable pass reads back as contended");
    check (view.maxHoldUsSeen == 120u, "T60 maxHoldUsSeen keeps the last pass value");
    check (state.bumps == 2,
           "T60 readWitness retries exactly once (two passes)");
    check (view.slot == 0xFFFFFFFFu && view.thread == 0u && view.instance == 0u
           && view.provider == 0u && view.enterUs == 0u,
           "T60 contended carries no partition attributes");
#else
    std::printf ("  [SKIP] T60 (CONVOPEQ_READER_MEASURE_TEST_SEAMS is not defined)\n");
#endif
}

// ---- T52 / T53 / T55 / T56: witness の状態 ----
void checkWitnessStates()
{
    Registry::Agg agg {};
    Pool2 pool;

    Registry::publishWitness (agg, pool, 3u, 100u, 0x11u, 0x22u, 1000u);
    auto view = Registry::readWitness (agg, pool);

    check (std::strcmp (view.state, "ok") == 0, "T52 a published witness reads back as ok");
    check (view.holdUs == 100u && view.slot == 3u, "T52 the packed word decides hold and entry");
    check (view.instance == 0x11u && view.provider == 0x22u && view.enterUs == 1000u,
           "T52 the entry attributes are the published ones");

    // T56: より大きい hold を後から公開しても packed は単調。
    Registry::publishWitness (agg, pool, 4u, 110u, 0x33u, 0x44u, 2000u);
    view = Registry::readWitness (agg, pool);
    check (view.holdUs == 110u && view.slot == 4u, "T56 the larger hold replaces the packed word");

    // T53: 小さい hold は packed を巻き戻さない。
    Registry::publishWitness (agg, pool, 5u, 50u, 0x55u, 0x66u, 3000u);
    view = Registry::readWitness (agg, pool);
    check (view.holdUs == 110u, "T53 a smaller hold never replaces the packed word");

    // T55: maxHoldUs だけが動いた状態は inconsistent。
    convo::publishAtomic (agg.maxHoldUs, std::uint64_t{200}, std::memory_order_release);
    view = Registry::readWitness (agg, pool);
    check (std::strcmp (view.state, "inconsistent") == 0,
           "T55 a hold/max mismatch reads back as inconsistent");
    check (view.maxHoldUsSeen == 200u, "T55 inconsistent reports maxHoldUsSeen");
}

// ---- T54: 容量到達後も packed を壊さない ----
void checkPoolExhaustion()
{
    Registry::Agg agg {};
    Pool2 pool;

    Registry::publishWitness (agg, pool, 1u, 100u, 0u, 0u, 0u);
    Registry::publishWitness (agg, pool, 2u, 110u, 0u, 0u, 0u);
    Registry::publishWitness (agg, pool, 3u, 120u, 0u, 0u, 0u);

    const auto view = Registry::readWitness (agg, pool);

    check (pool.exhaustedCount() >= 1u, "T54 the third witness is refused (pool full)");
    check (view.maxHoldUsSeen == 120u, "T54 maxHoldUs still records the true maximum");
    check (view.holdUs == 110u, "T54 the packed word keeps the last published entry");
    check (std::strcmp (view.state, "inconsistent") == 0,
           "T54 an unpublished new maximum is never reported as ok");
}

// ---- T69: claim(const char*) と claimId(id) の互換 ----
void checkClaimApiCompatibility()
{
    const char* tag = "registry-t69";
    const std::uint32_t tagId = convo::readerTagTable().resolve (tag);
    check (tagId >= 1u, "T69 the tag resolves to a valid id");

    const std::uint64_t before =
        convo::consumeAtomic (Registry::aggs_[tagId].count, std::memory_order_acquire);

    const int idx1 = Registry::claim (tag, 0u, 1u, nullptr, nullptr);
    check (idx1 >= 0, "T69 claim(const char*) returns a record");
    if (idx1 >= 0)
        Registry::close (idx1);

    const int idx2 = Registry::claimId (tagId, 0u, 1u, nullptr, nullptr);
    check (idx2 >= 0, "T69 claimId(id) returns a record");
    if (idx2 >= 0)
        Registry::close (idx2);

    const std::uint64_t after =
        convo::consumeAtomic (Registry::aggs_[tagId].count, std::memory_order_acquire);

    check (after == before + 2u, "T69 both entry points aggregate into the same tagId");
}

// ---- T72: Agg は tagId 直索引・文字列はテーブルから解決 ----
void checkAggregateById()
{
    const char* tag = "registry-t72";
    const std::uint32_t tagId = convo::readerTagTable().resolve (tag);

    const int idx = Registry::claimId (tagId, 7u, 1u, nullptr, nullptr);
    check (idx >= 0, "T72 claimId accepts a resolved id");
    if (idx < 0)
        return;

    const std::uint64_t closedBefore =
        convo::consumeAtomic (Registry::closed_, std::memory_order_acquire);

    Registry::close (idx);

    const std::uint64_t count =
        convo::consumeAtomic (Registry::aggs_[tagId].count, std::memory_order_acquire);

    char text[32] {};
    std::uint64_t ordinal = 0;
    const bool resolved = convo::readerTagTable().lookup (tagId, text, ordinal);

    check (count >= 1u, "T72 the aggregate is indexed by tagId");
    check (convo::consumeAtomic (Registry::closed_, std::memory_order_acquire) == closedBefore + 1u,
           "T72 close() closes exactly one record");
    check (resolved && std::strcmp (text, tag) == 0, "T72 the tag text comes from the table");

    // ★ 監査修正 1 (2026-11-28): witness はレコード添字ではなく Reader slot を載せる。
    //   hold が 0 になって witness が出ない偶然を避けるため、enterUs を十分過去にする。
    {
        const char* slotTag = "registry-t72-slot";
        const std::uint32_t slotTagId = convo::readerTagTable().resolve (slotTag);
        const int slotIdx = Registry::claimId (slotTagId, 7u, 1u, nullptr, nullptr);

        check (slotIdx >= 0, "T72 the slot witness record is claimed");

        if (slotIdx >= 0)
        {
            const std::uint64_t past = Registry::nowUs() - 5000ull;
            convo::publishAtomic (Registry::recs_[slotIdx].enterUs, past,
                                  std::memory_order_relaxed);

            Registry::close (slotIdx);

            const auto witness = Registry::readWitness (Registry::aggs_[slotTagId],
                                                        Registry::witnessPool_);

            check (std::strcmp (witness.state, "ok") == 0,
                   "T72 a deterministic hold publishes an ok witness");
            check (witness.slot == 7u,
                   "T72 the witness carries the Reader slot (7), not the record index");
            check (witness.holdUs >= 5000u,
                   "T72 the deterministic hold is preserved in the witness");
        }
    }

    // untagged（tagId 0）は集計しない。
    const int untagged = Registry::claimId (0u, 0u, 1u, nullptr, nullptr);
    if (untagged >= 0)
    {
        Registry::close (untagged);
        check (convo::consumeAtomic (Registry::aggs_[0].count, std::memory_order_acquire) == 0u,
               "T72 tagId 0 is never aggregated");
    }

    // 範囲外の tagId は 0 に正規化され、invalidTagIds_ に計数される。
    const std::uint64_t invalidBefore =
        convo::consumeAtomic (Registry::invalidTagIds_, std::memory_order_acquire);
    const int invalid = Registry::claimId (999u, 0u, 1u, nullptr, nullptr);
    if (invalid >= 0)
        Registry::close (invalid);
    check (convo::consumeAtomic (Registry::invalidTagIds_, std::memory_order_acquire) > invalidBefore,
           "T72 tagId > 255 is normalized to 0 and counted");
}

// ---- 監査修正 3: dump の状態別 JSON 契約（§13.14 / §16.3.3） ----
std::string readAllBytes (const char* path)
{
    std::string out;
    std::FILE* f = std::fopen (path, "rb");

    if (f == nullptr)
        return out;

    char buffer[4096] {};
    std::size_t n = 0;

    while ((n = std::fread (buffer, 1, sizeof (buffer), f)) > 0)
        out.append (buffer, n);

    std::fclose (f);
    return out;
}

std::string sliceForTag (const std::string& json, const std::string& tag)
{
    const std::string needle = "\"tag\": \"" + tag + "\"";
    const std::size_t pos = json.find (needle);

    if (pos == std::string::npos)
        return {};

    std::size_t end = json.find ("\n    {", pos);

    if (end == std::string::npos)
        end = json.find ("\n  ]", pos);

    if (end == std::string::npos)
        end = json.size();

    return json.substr (pos, end - pos);
}

bool hasText (const std::string& text, const char* needle)
{
    return text.find (needle) != std::string::npos;
}

void checkDumpSchemaContract()
{
    const std::uint32_t noneId = convo::readerTagTable().resolve ("dump-none");
    convo::publishAtomic (Registry::aggs_[noneId].count, std::uint64_t{1},
                          std::memory_order_relaxed);

    const std::uint32_t missingId = convo::readerTagTable().resolve ("dump-missing");
    convo::publishAtomic (Registry::aggs_[missingId].count, std::uint64_t{1},
                          std::memory_order_relaxed);
    convo::publishAtomic (Registry::aggs_[missingId].maxHoldUs, std::uint64_t{50},
                          std::memory_order_relaxed);

    const std::uint32_t inconsistentId = convo::readerTagTable().resolve ("dump-inconsistent");
    convo::publishAtomic (Registry::aggs_[inconsistentId].count, std::uint64_t{1},
                          std::memory_order_relaxed);
    Registry::publishWitness (Registry::aggs_[inconsistentId], Registry::witnessPool_,
                              9u, 100u, 0u, 0u, 0u);
    convo::publishAtomic (Registry::aggs_[inconsistentId].maxHoldUs, std::uint64_t{200},
                          std::memory_order_relaxed);

    const std::uint32_t okId = convo::readerTagTable().resolve ("dump-ok");
    convo::publishAtomic (Registry::aggs_[okId].count, std::uint64_t{1},
                          std::memory_order_relaxed);
    Registry::publishWitness (Registry::aggs_[okId], Registry::witnessPool_,
                              7u, 300u, 0xAAu, 0xBBu, 1234u);

    const std::uint32_t contendedId = convo::readerTagTable().resolve ("dump-contended");
    convo::publishAtomic (Registry::aggs_[contendedId].count, std::uint64_t{1},
                          std::memory_order_relaxed);
    Registry::publishWitness (Registry::aggs_[contendedId], Registry::witnessPool_,
                              11u, 100u, 0u, 0u, 0u);

    const char* path = "reader_registry_dump_contract_test.json";
    std::FILE* f = std::fopen (path, "wb");

    check (f != nullptr, "dump contract: the output file opens");

    if (f == nullptr)
        return;

#if defined(CONVOPEQ_READER_MEASURE_TEST_SEAMS)
    SeamState seamState { &Registry::aggs_[contendedId], 0 };
    Registry::setWitnessReadSeamForTest (&bumpMaxHoldSeam, &seamState);
#endif

    Registry::dump (f, "contract");

#if defined(CONVOPEQ_READER_MEASURE_TEST_SEAMS)
    Registry::clearWitnessReadSeamForTest();
#endif

    std::fclose (f);

    const std::string json = readAllBytes (path);
    std::remove (path);

    check (! json.empty(), "dump contract: the output is not empty");
    check (! hasText (json, "\"witness\""), "dump contract: the key is maxHold, not witness");

    const std::string noneObj = sliceForTag (json, "dump-none");
    check (hasText (noneObj, "\"maxHold\": {\"state\": \"none\"}"),
           "dump contract: none is state only");
    check (! hasText (noneObj, "\"maxHoldUsSeen\"") && ! hasText (noneObj, "\"holdUs\""),
           "dump contract: none has no hold counters");

    const std::string missingObj = sliceForTag (json, "dump-missing");
    check (hasText (missingObj, "\"maxHold\": {\"state\": \"missing\", \"maxHoldUsSeen\": 50}"),
           "dump contract: missing has state and maxHoldUsSeen");
    check (! hasText (missingObj, "\"slot\":") && ! hasText (missingObj, "\"thread\":")
           && ! hasText (missingObj, "\"instance\":") && ! hasText (missingObj, "\"provider\":")
           && ! hasText (missingObj, "\"enterUs\":") && ! hasText (missingObj, "\"holdUs\":"),
           "dump contract: missing has no partition attributes");

    const std::string inconsistentObj = sliceForTag (json, "dump-inconsistent");
    check (hasText (inconsistentObj,
                    "\"maxHold\": {\"state\": \"inconsistent\", \"holdUs\": 100, \"maxHoldUsSeen\": 200}"),
           "dump contract: inconsistent has holdUs and maxHoldUsSeen");
    check (! hasText (inconsistentObj, "\"slot\":") && ! hasText (inconsistentObj, "\"thread\":")
           && ! hasText (inconsistentObj, "\"instance\":") && ! hasText (inconsistentObj, "\"provider\":")
           && ! hasText (inconsistentObj, "\"enterUs\":"),
           "dump contract: inconsistent has no partition attributes");

    const std::string okObj = sliceForTag (json, "dump-ok");
    check (hasText (okObj, "\"maxHold\": {\"state\": \"ok\""),
           "dump contract: ok is reported");
    check (hasText (okObj, "\"holdUs\": 300") && hasText (okObj, "\"slot\": 7")
           && hasText (okObj, "\"instance\": \"0xaa\"")
           && hasText (okObj, "\"provider\": \"0xbb\"")
           && hasText (okObj, "\"enterUs\": 1234")
           && hasText (okObj, "\"packed\": "),
           "dump contract: ok has every attribute plus packed");

#if defined(CONVOPEQ_READER_MEASURE_TEST_SEAMS)
    const std::string contendedObj = sliceForTag (json, "dump-contended");
    check (hasText (contendedObj, "\"state\": \"contended\"")
           && hasText (contendedObj, "\"maxHoldUsSeen\": 120"),
           "dump contract: contended has state and the final maxHoldUsSeen");
    check (! hasText (contendedObj, "\"slot\":") && ! hasText (contendedObj, "\"enterUs\":"),
           "dump contract: contended has no partition attributes");
#endif
}

} // namespace

int main()
{
    std::printf ("== ReaderMeasureRegistryTests ==\n");
    checkWitnessPool();
    checkPacked();
    checkRecordLayout();
    checkWitnessTwoPassRetry();
    checkWitnessStates();
    checkPoolExhaustion();
    checkClaimApiCompatibility();
    checkAggregateById();
    checkDumpSchemaContract();

    if (g_failures != 0)
    {
        std::printf ("FAILED: %d check(s)\n", g_failures);
        return 1;
    }

    std::printf ("All ReaderMeasureRegistry checks passed.\n");
    return 0;
}
