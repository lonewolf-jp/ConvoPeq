//==============================================================================
// ReaderTagEntryTests.cpp
//
// Phase 4A (2026-11-28 Owner 承認: Phase 4 設計 v3.2.2 §16.10)
//   T70 ISRRetireRouter の Fake Provider 委譲（文字列 / ID / ownerTag / null / 無タグ）
//   T71 ScopedEpochReader のキャッシュ契約（miss / nested / reacquire / 再利用 /
//       所有権拒否 / 登録閉鎖後の再入場 / provider 再生成）
//   T75 RCUReader の ctor 解決・ID ctor のテーブル非接触・claimId 使用
//
// 監査修正 5 (2026-11-28):
//   キャッシュに空きも eviction candidate もない新規登録でも outDepth = 1 になり、
//   setReaderSlotOwnerTag が呼ばれることを固定する。
//
// 決定論的。sleep で競合を期待しない。実 Engine は起動しない（T10 / T11 は別）。
//==============================================================================

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <new>
#include <sstream>
#include <string>
#include <thread>

#include "audioengine/ISRRetireRouter.h"
#include "core/RCUReader.h"
#include "core/ReaderTagCell.h"
#include "core/ScopedEpochReader.h"

#ifndef CONVOPEQ_REPO_ROOT
#error "CONVOPEQ_REPO_ROOT must be defined by the build (repository root path)"
#endif

//==============================================================================
// テスト専用の friend アクセス（ISRRetireRouter.h の宣言と同名）。
//   provider null の防御経路を、公開 API を増やさずに検証する。
//   anonymous namespace の外に置く（内側に置くと `convo` が匿名名前空間内の
//   別名になり、以降の convo:: 参照が解決できなくなる）。
//==============================================================================
namespace convo::isr
{
class RetireGraceSemanticsTestAccess
{
public:
    static void setProviderForTest (ISRRetireRouter& router,
                                    convo::IEpochProvider* provider) noexcept
    {
        router.provider_ = provider;
    }
};
} // namespace convo::isr

namespace
{
int g_failures = 0;

void check (bool cond, const char* what)
{
    std::printf ("  %s: %s\n", cond ? "ok  " : "FAIL", what);

    if (! cond)
        ++g_failures;
}

std::string readFile (const std::string& relativePath)
{
    const std::string path = std::string (CONVOPEQ_REPO_ROOT) + "/" + relativePath;
    std::ifstream in (path, std::ios::binary);

    if (! in.is_open())
        return {};

    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string bodyOfMarker (const std::string& source, const std::string& marker)
{
    const std::size_t pos = source.find (marker);

    if (pos == std::string::npos)
        return {};

    const std::size_t openBrace = source.find ('{', pos);

    if (openBrace == std::string::npos)
        return {};

    int depth = 0;

    for (std::size_t i = openBrace; i < source.size(); ++i)
    {
        if (source[i] == '{')
        {
            ++depth;
        }
        else if (source[i] == '}')
        {
            --depth;

            if (depth == 0)
                return source.substr (openBrace, i - openBrace + 1);
        }
    }

    return {};
}

std::size_t countOccurrences (const std::string& text, const std::string& needle)
{
    std::size_t count = 0;

    for (std::size_t pos = text.find (needle); pos != std::string::npos;
         pos = text.find (needle, pos + needle.size()))
    {
        ++count;
    }

    return count;
}

//==============================================================================
// T70: ISRRetireRouter の委譲（Fake Provider）
//==============================================================================

struct RouterProvider : convo::IEpochProvider
{
    int registerCalls = 0;
    int tagCalls = 0;
    int idCalls = 0;
    int tagSetCalls = 0;
    int lastSetIndex = -1;
    std::uint32_t lastSetTag = 0;
    std::uint32_t lastTagId = 0;
    char lastTagText[32] {};
    int nextSlot = 0;

    bool enqueueRetire (void*, void (*) (void*), std::uint64_t) noexcept override { return false; }
    void tryReclaim() noexcept override {}
    std::uint32_t pendingRetireCount() const noexcept override { return 0; }
    void drainAll() noexcept override {}

    int registerReaderThread() noexcept override
    {
        ++registerCalls;
        return nextSlot++;
    }

    int registerReaderThreadWithTag (const char* tag) noexcept override
    {
        ++tagCalls;
        std::snprintf (lastTagText, sizeof (lastTagText), "%s", tag != nullptr ? tag : "");
        return nextSlot++;
    }

    int registerReaderThreadWithTagId (std::uint32_t tagId) noexcept override
    {
        ++idCalls;
        lastTagId = tagId;
        return nextSlot++;
    }

    void setReaderSlotOwnerTag (int readerIndex, std::uint32_t tagId) noexcept override
    {
        ++tagSetCalls;
        lastSetIndex = readerIndex;
        lastSetTag = tagId;
    }

    bool reserveReaderThread (int) noexcept override { return false; }
    void enterReader (int) noexcept override {}
    void exitReader (int) noexcept override {}
    std::uint64_t currentEpoch() const noexcept override { return 0; }
    std::uint32_t activeReaderCount() const noexcept override { return 0; }
    int readerCapacity() const noexcept override { return 8; }
    std::uint64_t getMinReaderEpoch() const noexcept override { return 0; }
    std::uint64_t publishEpoch() noexcept override { return 0; }
};

//==============================================================================
// T70: ISRRetireRouter の委譲（Fake Provider）
//==============================================================================
void testT70_routerDelegation()
{
    RouterProvider provider;
    convo::isr::ISRRetireRouter router (provider);

    const int untagged = router.registerReaderThread();
    check (untagged == 0 && provider.registerCalls == 1,
           "T70 the untagged registration is unchanged");

    const int tagged = router.registerReaderThreadWithTag ("router-tag");
    check (tagged == 1 && provider.tagCalls == 1
           && std::strcmp (provider.lastTagText, "router-tag") == 0,
           "T70 the string registration is delegated");

    const int byId = router.registerReaderThreadWithTagId (42u);
    check (byId == 2 && provider.idCalls == 1 && provider.lastTagId == 42u,
           "T70 the ID registration is delegated");

    router.setReaderSlotOwnerTag (5, 42u);
    check (provider.tagSetCalls == 1 && provider.lastSetIndex == 5
           && provider.lastSetTag == 42u,
           "T70 the owner tag update is delegated");

#if defined(NDEBUG)
    convo::isr::RetireGraceSemanticsTestAccess::setProviderForTest (router, nullptr);

    check (router.registerReaderThreadWithTag ("after-null") == -1,
           "T70 a null provider refuses the string registration");
    check (router.registerReaderThreadWithTagId (7u) == -1,
           "T70 a null provider refuses the ID registration");
    const int tagSetBeforeNull = provider.tagSetCalls;
    router.setReaderSlotOwnerTag (0, 7u);
    check (provider.tagSetCalls == tagSetBeforeNull,
           "T70 a null provider ignores the owner tag update");

    convo::isr::RetireGraceSemanticsTestAccess::setProviderForTest (router, &provider);
    check (router.registerReaderThreadWithTagId (8u) == 3,
           "T70 the router works again after the provider is restored");
#else
    std::printf ("  [SKIP] T70 null provider (assert is active in Debug)\n");
#endif
}

//==============================================================================
// T71: ScopedEpochReader のキャッシュ契約
//==============================================================================

struct EntryProvider : convo::IReaderEpochProvider
{
    int registerCalls = 0;
    int registerTagCalls = 0;
    int registerIdCalls = 0;
    int tagSetCalls = 0;
    int enterCalls = 0;
    int exitCalls = 0;
    int reserveCalls = 0;
    int reacquireCalls = 0;
    int lastSetIndex = -1;
    std::uint32_t lastTagId = 0;
    std::uint32_t lastSetTag = 0;
    int nextSlot = 0;
    bool registerEnabled = true;
    bool reacquireEnabled = false;
    bool reserveEnabled = false;
    int activeDepth = 0;

    int registerReaderThread() noexcept override
    {
        ++registerCalls;
        return registerEnabled ? nextSlot++ : -1;
    }

    int registerReaderThreadWithTag (const char*) noexcept override
    {
        ++registerTagCalls;
        return registerEnabled ? nextSlot++ : -1;
    }

    int registerReaderThreadWithTagId (std::uint32_t tagId) noexcept override
    {
        ++registerIdCalls;
        lastTagId = tagId;
        return registerEnabled ? nextSlot++ : -1;
    }

    void setReaderSlotOwnerTag (int readerIndex, std::uint32_t tagId) noexcept override
    {
        ++tagSetCalls;
        lastSetIndex = readerIndex;
        lastSetTag = tagId;
    }

    bool reserveReaderThread (int) noexcept override
    {
        ++reserveCalls;
        return reserveEnabled;
    }

    bool reacquireReaderSlot (int) noexcept override
    {
        ++reacquireCalls;
        return reacquireEnabled;
    }

    void enterReader (int) noexcept override
    {
        ++enterCalls;
        ++activeDepth;
    }

    void exitReader (int) noexcept override
    {
        ++exitCalls;

        if (activeDepth > 0)
            --activeDepth;
    }

    std::uint64_t currentEpoch() const noexcept override { return 1; }
    std::uint32_t activeReaderCount() const noexcept override
    {
        return static_cast<std::uint32_t> (activeDepth);
    }
    int readerCapacity() const noexcept override { return 64; }
    std::uint64_t getMinReaderEpoch() const noexcept override { return 1; }
};

void testT71_scopedReaderCacheContract()
{
    std::thread worker ([] {
        EntryProvider provider;

        // (1) cache miss: 新規登録は 1 回で、depth 1 のときだけタグを設定する。
        {
            const auto outer = convo::ScopedEpochReader::fromTagId (provider, 11u);

            check (outer.active() && provider.registerIdCalls == 1,
                   "T71 cache miss registers the reader once");
            check (provider.tagSetCalls == 1 && provider.lastSetTag == 11u
                   && provider.lastSetIndex == outer.slotIndex(),
                   "T71 the tag is set for the new slot");

            const auto nested = convo::ScopedEpochReader::fromTagId (provider, 12u);

            check (nested.active() && provider.registerIdCalls == 1,
                   "T71 a nested scope reuses the slot (cache hit)");
            check (provider.tagSetCalls == 1,
                   "T71 a nested scope does not overwrite the owner tag");
        }

        check (provider.exitCalls == 2 && provider.activeDepth == 0,
               "T71 both scopes exit through the provider");

        // (2) 退出済み slot の reacquire。登録は増えない。
        provider.reacquireEnabled = true;

        {
            const auto again = convo::ScopedEpochReader::fromTagId (provider, 13u);

            check (again.active() && provider.reacquireCalls >= 1,
                   "T71 a released slot is re-acquired");
            check (provider.registerIdCalls == 1,
                   "T71 re-acquire does not register a new reader");
            check (provider.tagSetCalls == 2 && provider.lastSetTag == 13u,
                   "T71 re-acquire sets the owner tag at depth 1");
        }

        // (3) reacquire 拒否 → 新規登録。登録 slot が差し替わる（slot 再利用）。
        provider.reacquireEnabled = false;
        provider.nextSlot = 100;

        {
            const auto replaced = convo::ScopedEpochReader::fromTagId (provider, 14u);

            check (replaced.active() && replaced.slotIndex() == 100,
                   "T71 a refused re-acquire registers the next slot");
            check (provider.registerIdCalls == 2 && provider.tagSetCalls == 3
                   && provider.lastSetIndex == 100,
                   "T71 the cached slot is replaced by the new registration");
        }

        // (4) 所有権拒否 + 登録閉鎖 → fail-closed（タグを触らない）。
        provider.registerEnabled = false;
        provider.reacquireEnabled = false;

        {
            const auto refused = convo::ScopedEpochReader::fromTagId (provider, 15u);

            check (! refused.active(), "T71 a refused slot is fail-closed");
            check (provider.tagSetCalls == 3,
                   "T71 a refused slot does not touch the owner tag");
        }

        // (5) 登録閉鎖後でも、所有権のある slot は reacquire で再入場できる。
        provider.reacquireEnabled = true;

        {
            const auto reopened = convo::ScopedEpochReader::fromTagId (provider, 16u);

            check (reopened.active(), "T71 an owned slot re-enters after registration close");
            check (provider.registerIdCalls == 3,
                   "T71 the re-entry does not create a registration");
            check (provider.tagSetCalls == 4 && provider.lastSetTag == 16u,
                   "T71 the re-entered slot publishes its tag");
        }

        // (6) reacquire も拒否されたら再び fail-closed。
        provider.reacquireEnabled = false;

        {
            const auto closed = convo::ScopedEpochReader::fromTagId (provider, 17u);
            check (! closed.active() && provider.tagSetCalls == 4,
                   "T71 registration close is fail-closed without ownership");
        }

        check (provider.reserveCalls == 0,
               "T71 ScopedEpochReader never reserves a slot (reacquire/register only)");
    });

    worker.join();
}

//==============================================================================
// T71: provider 再生成（同アドレス）— 古い slot を誤用しない
//==============================================================================

void testT71ProviderRegeneration()
{
    std::thread worker ([] {
        alignas (EntryProvider) unsigned char storage[sizeof (EntryProvider)] {};

        auto* first = new (storage) EntryProvider();

        {
            const auto guard = convo::ScopedEpochReader::fromTagId (*first, 21u);
            check (guard.active(), "T71 the first provider registers");
        }

        first->~EntryProvider();

        // 同じアドレスに新しい provider を作る。キャッシュは古い slot を保持している。
        auto* second = new (storage) EntryProvider();
        second->nextSlot = 200;
        second->reacquireEnabled = false;

        {
            const auto guard = convo::ScopedEpochReader::fromTagId (*second, 22u);
            check (guard.active() && guard.slotIndex() == 200,
                   "T71 a provider regenerated at the same address registers a fresh slot");
            check (second->tagSetCalls == 1 && second->lastSetTag == 22u,
                   "T71 the regenerated provider receives its own tag");
        }

        second->~EntryProvider();
    });

    worker.join();
}

//==============================================================================
// 監査修正 5: キャッシュ全杯（空きなし・eviction candidate なし）でも depth 1
//==============================================================================

void testAcquireSlotFullCacheDepth()
{
    std::thread worker ([] {
        EntryProvider providers[9];

        const auto g0 = convo::ScopedEpochReader::fromTagId (providers[0], 1u);
        const auto g1 = convo::ScopedEpochReader::fromTagId (providers[1], 2u);
        const auto g2 = convo::ScopedEpochReader::fromTagId (providers[2], 3u);
        const auto g3 = convo::ScopedEpochReader::fromTagId (providers[3], 4u);
        const auto g4 = convo::ScopedEpochReader::fromTagId (providers[4], 5u);
        const auto g5 = convo::ScopedEpochReader::fromTagId (providers[5], 6u);
        const auto g6 = convo::ScopedEpochReader::fromTagId (providers[6], 7u);
        const auto g7 = convo::ScopedEpochReader::fromTagId (providers[7], 8u);

        check (g0.active() && g1.active() && g2.active() && g3.active()
               && g4.active() && g5.active() && g6.active() && g7.active(),
               "addendum 5: eight providers fill the thread cache");

        const auto ninth = convo::ScopedEpochReader::fromTagId (providers[8], 99u);

        check (ninth.active(), "addendum 5: a ninth registration still succeeds");
        check (providers[8].registerIdCalls == 1,
               "addendum 5: the ninth provider registered once");
        check (providers[8].tagSetCalls == 1 && providers[8].lastSetTag == 99u
               && providers[8].lastSetIndex == ninth.slotIndex(),
               "addendum 5: depth 1 is published even when the cache cannot hold the provider");
    });

    worker.join();
}

//==============================================================================
// T75: RCUReader
//==============================================================================

void testT75_rcuReaderBehavior()
{
    std::thread worker ([] {
        EntryProvider provider;
        const std::uint32_t expected = convo::readerTagTable().resolve ("RCUReader");

        std::uint32_t before = 0;

        {
            convo::RCUReader reader (provider);

            {
                convo::RCUReaderGuard guard (reader);
                check (guard.rootEnterSucceeded(), "T75 the compat ctor enters");
            }

            check (provider.registerIdCalls == 1,
                   "T75 enter() registers with the ID entry");
            check (provider.lastTagId == expected,
                   "T75 the compat ctor uses the resolved RCUReader id");
            check (provider.tagSetCalls == 1 && provider.lastSetTag == expected,
                   "T75 enter() publishes the reader tag");
            check (provider.registerTagCalls == 0,
                   "T75 the string registration is never used");

            // reserve 経路: 同じ reader の再入場はキャッシュ slot を予約して使う。
            provider.reserveEnabled = true;

            {
                convo::RCUReaderGuard guard (reader);
                check (guard.rootEnterSucceeded(), "T75 the cached slot is reserved on re-entry");
            }

            check (provider.reserveCalls == 1 && provider.registerIdCalls == 1,
                   "T75 the reserve path does not register again");
            check (provider.tagSetCalls == 2 && provider.lastSetTag == expected,
                   "T75 the reserve path publishes the tag");
            provider.reserveEnabled = false;

            before = convo::readerTagTable().publishedEntries();
        }

        {
            convo::RCUReader reader (provider, 77u);
            {
                convo::RCUReaderGuard guard (reader);
                check (guard.rootEnterSucceeded(), "T75 the ID ctor enters");
            }
        }

        const std::uint32_t after = convo::readerTagTable().publishedEntries();

        check (provider.lastTagId == 77u,
               "T75 the ID ctor supplies the tag without a lookup");
        check (after == before,
               "T75 the ID ctor does not touch the tag table");
        check (provider.tagSetCalls == 3 && provider.lastSetTag == 77u,
               "T75 the second reader publishes its own tag");
        check (provider.registerTagCalls == 0,
               "T75 no string registration on the ID path");
    });

    worker.join();
}

void testT75_rcuReaderStructure()
{
    const std::string source = readFile ("src/core/RCUReader.h");

    check (! source.empty(), "T75 RCUReader.h is readable");

    const std::string resolveCall = "readerTagTable().resolve(\"RCUReader\")";

    check (countOccurrences (source, resolveCall) == 1,
           "T75 the compat ctor resolves the tag exactly once");
    check (source.find ("ReaderMeasureRegistry::claimId") != std::string::npos,
           "T75 enter() uses claimId");
    check (source.find ("ReaderMeasureRegistry::claim (") == std::string::npos,
           "T75 enter() never calls the string claim");

    const std::string idCtor = bodyOfMarker (
        source, "RCUReader(IReaderEpochProvider& provider, std::uint32_t tagId)");

    check (! idCtor.empty(), "T75 the ID ctor body is found");
    check (! idCtor.empty() && idCtor.find ("readerTagTable") == std::string::npos,
           "T75 the ID ctor does not touch the tag table");
}

} // namespace

int main()
{
    std::printf ("== ReaderTagEntryTests ==\n");

    testT70_routerDelegation();
    testT71_scopedReaderCacheContract();
    testT71ProviderRegeneration();
    testAcquireSlotFullCacheDepth();
    testT75_rcuReaderBehavior();
    testT75_rcuReaderStructure();

    if (g_failures != 0)
    {
        std::printf ("FAILED: %d check(s)\n", g_failures);
        return 1;
    }

    std::printf ("All ReaderTagEntry checks passed.\n");
    return 0;
}
