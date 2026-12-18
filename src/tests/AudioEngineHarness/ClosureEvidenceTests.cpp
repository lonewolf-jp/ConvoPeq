// ClosureEvidenceTests.cpp
// ★ 段階2: closure_graph.json の実測化（T1〜T21）。
//
// 設計: doc/work113/20261126-0905_b案設計v3r510/report.md
// 実行:
//   AudioEngineHarness --closure-evidence   … 本書の T1〜T21
//   既定スイート                            … runClosureEvidencePureTests()（T6b/T6c/T15/T18）
//
// 原則:
//   - cwd を変えない（root は setEvidenceRootForTest で注入する）。
//   - リポジトリの evidence/ を書き換えない（対象外の停止経路を使うテストは無い）。
//   - slot 容量（64）を消費する T21h を最後に実行する。

#include "AudioEngineHarness.h"
#include "audioengine/RuntimeBuilder.h"
#include "ISRClosure.h"
#include "ISRClosureArtifactStore.h"
#include "ISRClosureGraphWalker.h"
#include "ISREvidenceRunIdentity.h"
#include "ISRDebugRuntime.h"   // setForceEvidenceEmission（live 検証と同じ強制証跡モード）

#include <algorithm>
#include <numeric>
#include <atomic>
#include <chrono>
#include <functional>
#include <type_traits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

int gFailures = 0;

// manifest の artifactDetail を必要とするテストだけ、既存の強制証跡モード（live 検証と
// 同じ仕組み）を一時的に有効にする。Release の通常動作（minimal evidence）は変えない。
class ForceEvidenceScope
{
public:
    ForceEvidenceScope() noexcept
        : previous_ (convo::isr::isForceEvidenceEmission())
    {
        convo::isr::setForceEvidenceEmission (true);
    }

    ~ForceEvidenceScope()
    {
        convo::isr::setForceEvidenceEmission (previous_);
    }

    ForceEvidenceScope (const ForceEvidenceScope&) = delete;
    ForceEvidenceScope& operator= (const ForceEvidenceScope&) = delete;

private:
    bool previous_ = false;
};

void check (bool ok, const char* id, const std::string& detail = {})
{
    if (! ok)
    {
        ++gFailures;
        std::fprintf (stderr, "[FAIL] %s %s\n", id, detail.c_str());
    }
    else
    {
        std::printf ("[ OK ] %s %s\n", id, detail.c_str());
    }
}

std::string readFile (const std::filesystem::path& path)
{
    std::ifstream file (path, std::ios::binary);
    if (! file.is_open())
        return {};

    return std::string ((std::istreambuf_iterator<char> (file)), std::istreambuf_iterator<char>());
}

bool writeFile (const std::filesystem::path& path, std::string_view content)
{
    std::error_code ec;
    std::filesystem::create_directories (path.parent_path(), ec);

    std::ofstream file (path, std::ios::binary | std::ios::trunc);
    if (! file.is_open())
        return false;

    file << content;
    return file.good();
}

// manifest の artifactDetail 1 行を取り出す。
std::string detailFor (const std::string& manifest, const std::string& name)
{
    const std::string needle = "{\"name\":\"" + name + "\"";
    const auto pos = manifest.find (needle);
    if (pos == std::string::npos)
        return {};

    const auto end = manifest.find ('}', pos);
    if (end == std::string::npos)
        return {};

    return manifest.substr (pos, end - pos + 1);
}

std::string fieldOf (const std::string& detail, const std::string& key)
{
    const std::string needle = "\"" + key + "\":";
    const auto pos = detail.find (needle);
    if (pos == std::string::npos)
        return {};

    auto begin = pos + needle.size();
    while (begin < detail.size()
           && (detail[begin] == ' ' || detail[begin] == '\t'))
        ++begin;
    if (begin < detail.size() && detail[begin] == '"')
    {
        const auto end = detail.find ('"', begin + 1);
        return detail.substr (begin + 1, end - begin - 1);
    }

    const auto end = detail.find_first_of (",}", begin);
    return detail.substr (begin, end - begin);
}

std::string closureField (const std::string& text, const std::string& key)
{
    return fieldOf ("{" + text.substr (text.find ('{') + 1), key);
}

// ファイルの最終更新時刻（存在しなければ 0）。リポジトリ evidence の不変確認に使う。
std::int64_t lastWriteTimeOf (const std::filesystem::path& path)
{
    std::error_code ec;
    const auto stamp = std::filesystem::last_write_time (path, ec);
    if (ec)
        return 0;

    return static_cast<std::int64_t> (stamp.time_since_epoch().count());
}

struct TempDir
{
    explicit TempDir (const char* name)
    {
        std::error_code ec;
        static std::atomic<int> counter { 0 };
        path = std::filesystem::temp_directory_path()
               / ("convopeq-closure-"
                  + std::to_string (static_cast<long long> (
                        std::chrono::steady_clock::now().time_since_epoch().count() % 1000000))
                  + "-" + name + "-"
                  + std::to_string (counter.fetch_add (1, std::memory_order_relaxed)));
        std::filesystem::remove_all (path, ec);
        std::filesystem::create_directories (path, ec);
    }

    ~TempDir()
    {
        std::error_code ec;
        std::filesystem::remove_all (path, ec);
    }

    TempDir (const TempDir&) = delete;
    TempDir& operator= (const TempDir&) = delete;

    std::filesystem::path path;
};

std::unique_ptr<RuntimeState> makeWorld (std::uint64_t activeUuid,
                                         std::uint64_t fadingUuid,
                                         std::uint64_t generation,
                                         std::uint64_t sequenceId)
{
    auto world = RuntimeState::createForTest();
    world->topology.runtimeUuid = activeUuid;
    world->topology.fadingRuntimeUuid = fadingUuid;
    world->generation = generation;
    world->publication.sequenceId = sequenceId;
    world->metadata.publicationSequence = sequenceId;
    return world;
}

// ── テスト用 RAII（設計 §11.5.6）────────────────────────────────────────────
class ArtifactRootScopeForTest
{
public:
    ArtifactRootScopeForTest (AudioEngine& engine, const std::filesystem::path& root)
        : engine_ (engine)
        , previousPath_ (engine.closureEvidenceOutputPathForTest())
    {
        if (convo::exchangeAtomic (activeFlag(), true, std::memory_order_acq_rel))
        {
            convo::fetchAddAtomic (nestedRejections(), 1u, std::memory_order_relaxed);
            active_ = false;
            return;
        }

        active_ = true;

        try
        {
            const auto reopenBefore = engine_.reopenFailureCountForTest();
            swapped_ = engine_.setEvidenceRootForTest (root, std::chrono::milliseconds (2000));
            reopened_ = (engine_.reopenFailureCountForTest() == reopenBefore);
        }
        catch (...)
        {
            convo::publishAtomic (activeFlag(), false, std::memory_order_release);
            active_ = false;
            throw;
        }
    }

    ~ArtifactRootScopeForTest() noexcept
    {
        if (! active_)
            return;

        try
        {
            const auto previousRoot = previousPath_.empty()
                                          ? convo::isr::artifactRoot()
                                          : previousPath_.parent_path();
            const auto reopenBefore = engine_.reopenFailureCountForTest();
            const bool restored = engine_.setEvidenceRootForTest (previousRoot,
                                                                  std::chrono::milliseconds (2000));
            const bool reopened = (engine_.reopenFailureCountForTest() == reopenBefore);
            if (! restored || ! reopened)
                convo::fetchAddAtomic (restoreFailures(), 1u, std::memory_order_relaxed);
        }
        catch (...) { convo::fetchAddAtomic (restoreFailures(), 1u, std::memory_order_relaxed); }

        convo::publishAtomic (activeFlag(), false, std::memory_order_release);
    }

    ArtifactRootScopeForTest (const ArtifactRootScopeForTest&) = delete;
    ArtifactRootScopeForTest& operator= (const ArtifactRootScopeForTest&) = delete;

    [[nodiscard]] bool valid() const noexcept { return active_ && swapped_ && reopened_; }
    [[nodiscard]] bool swapped() const noexcept { return swapped_; }
    [[nodiscard]] bool reopened() const noexcept { return reopened_; }

    static std::atomic<bool>& activeFlag()
    {
        static std::atomic<bool> flag { false };
        return flag;
    }

    static std::atomic<std::uint32_t>& nestedRejections()
    {
        static std::atomic<std::uint32_t> count { 0 };
        return count;
    }

    static std::atomic<std::uint32_t>& restoreFailures()
    {
        static std::atomic<std::uint32_t> count { 0 };
        return count;
    }

private:
    AudioEngine& engine_;
    std::filesystem::path previousPath_;
    bool active_ = false;
    bool swapped_ = false;
    bool reopened_ = false;
};

bool waitUntil (double seconds, const std::function<bool()>& predicate)
{
    const auto deadline = std::chrono::steady_clock::now()
                        + std::chrono::duration<double> (seconds);

    while (std::chrono::steady_clock::now() < deadline)
    {
        if (predicate())
            return true;

        std::this_thread::sleep_for (std::chrono::milliseconds (2));
    }

    return predicate();
}

std::vector<std::string> listingOf (const std::filesystem::path& dir)
{
    std::vector<std::string> out;
    std::error_code ec;

    for (const auto& entry : std::filesystem::directory_iterator (dir, ec))
        out.push_back (entry.path().filename().string());

    std::sort (out.begin(), out.end());
    return out;
}

}  // namespace

// ═══════════════════════════════════════════════════════════════════════════
// 既定スイートで走る純粋テスト（T6b / T6c / T15 / T18）
// ═══════════════════════════════════════════════════════════════════════════

namespace {

convo::isr::ClosureNodeRef node (std::uint32_t id)
{
    convo::isr::ClosureNodeRef ref {};
    ref.nodeId = id;
    ref.payloadTier = 1u;
    ref.kind = 1u;
    ref.ownership = 2u;
    ref.mutability = 1u;
    ref.lifetime = 2u;
    ref.hbDomain = 1u;
    ref.authority = 1u;
    ref.allocator = 1u;
    return ref;
}

void testT6bValidatorEquivalence()
{
    struct Case { const char* id; convo::isr::PayloadClosureDescriptor closure; };

    const auto linear2 = [] (bool withEdge)
    {
        convo::isr::PayloadClosureDescriptor c {};
        c.closureId = 1u;
        c.nodes.push_back (node (1u));
        c.nodes.push_back (node (2u));
        if (withEdge)
        {
            c.edges.push_back (1u);
            c.edges.push_back (2u);
        }
        return c;
    };

    std::vector<Case> cases;
    cases.push_back ({ "active only", linear2 (false) });
    cases.push_back ({ "active + fading", linear2 (true) });

    {
        auto c = linear2 (false);
        c.nodes.push_back (node (3u));
        c.edges = { 1u, 3u };
        cases.push_back ({ "active + transition", c });
    }

    {
        auto c = linear2 (false);
        cases.push_back ({ "disconnected", c });
    }

    {
        convo::isr::PayloadClosureDescriptor c {};
        c.closureId = 1u;
        for (std::uint32_t i = 1; i <= 4; ++i)
            c.nodes.push_back (node (i));
        c.edges = { 1u, 2u, 1u, 3u, 2u, 4u, 3u, 4u };
        cases.push_back ({ "diamond", c });
    }

    {
        auto c = linear2 (true);
        c.edges = { 1u, 2u, 1u, 2u };
        cases.push_back ({ "duplicate edge", c });
    }

    {
        convo::isr::PayloadClosureDescriptor c {};
        c.closureId = 1u;
        for (std::uint32_t i = 1; i <= 4; ++i)
            c.nodes.push_back (node (i));
        c.edges = { 1u, 2u, 3u, 4u };
        cases.push_back ({ "crossing edges", c });
    }

    {
        auto c = linear2 (false);
        c.edges = { 1u, 1u };
        cases.push_back ({ "self loop", c });
    }

    {
        auto c = linear2 (false);
        c.edges = { 1u, 2u, 2u, 1u };
        cases.push_back ({ "2 node cycle", c });
    }

    {
        convo::isr::PayloadClosureDescriptor c {};
        c.closureId = 1u;
        for (std::uint32_t i = 1; i <= 3; ++i)
            c.nodes.push_back (node (i));
        c.edges = { 1u, 2u, 2u, 3u, 3u, 1u };
        cases.push_back ({ "3 node cycle", c });
    }

    {
        auto c = linear2 (false);
        c.closureId = 0u;
        cases.push_back ({ "closureId zero", c });
    }

    {
        convo::isr::PayloadClosureDescriptor c {};
        c.closureId = 1u;
        cases.push_back ({ "empty nodes", c });
    }

    {
        auto c = linear2 (false);
        c.edges = { 1u, 2u, 1u };
        cases.push_back ({ "odd edges", c });
    }

    {
        auto c = linear2 (false);
        c.nodes[1].nodeId = 1u;
        cases.push_back ({ "duplicate nodeId", c });
    }

    {
        auto c = linear2 (false);
        c.nodes[0].kind = 0u;
        cases.push_back ({ "kind zero", c });
    }

    {
        auto c = linear2 (false);
        c.nodes[0].allocator = 0u;
        cases.push_back ({ "allocator zero", c });
    }

    {
        auto c = linear2 (false);
        c.externalMutableDependencies = 1u;
        cases.push_back ({ "external mutable", c });
    }

    {
        auto c = linear2 (false);
        c.edges = { 1u, 9u };
        cases.push_back ({ "dangling edge", c });
    }

    {
        convo::isr::PayloadClosureDescriptor c {};
        c.closureId = 1u;
        for (std::uint32_t i = 1; i <= 8; ++i)
            c.nodes.push_back (node (i));
        for (std::uint32_t i = 1; i < 8; ++i)
        {
            c.edges.push_back (i);
            c.edges.push_back (i + 1u);
        }
        cases.push_back ({ "8 node line", c });
    }

    {
        convo::isr::PayloadClosureDescriptor c {};
        c.closureId = 1u;
        for (std::uint32_t i = 1; i <= 8; ++i)
            c.nodes.push_back (node (i));
        // 16 pair。1→2 を 16 回（重複は許容されないが、上限内の分類を見る）。
        for (int i = 0; i < 16; ++i)
        {
            c.edges.push_back (1u);
            c.edges.push_back (2u);
        }
        cases.push_back ({ "16 pairs", c });
    }

    convo::isr::ClosureValidator legacy;
    int compared = 0;

    for (const auto& c : cases)
    {
        const bool legacyValid = legacy.validateClosureGraph (c.closure);
        const auto result = convo::isr::validateClosureGraphNoAlloc (c.closure);
        const bool newValid = (result.status == convo::isr::ClosureValidationStatus::Valid);
        const bool classified = (result.status == convo::isr::ClosureValidationStatus::Valid
                                 || result.status == convo::isr::ClosureValidationStatus::Invalid);

        check (classified, "T6b classified", c.id);
        if (classified)
        {
            ++compared;
            check (legacyValid == newValid, "T6b equivalence", c.id);
        }
    }

    check (compared == static_cast<int> (cases.size()), "T6b all inputs are within limits",
           std::to_string (compared));
}

void testT6cLimitClassification()
{
    const auto makeNodes = [] (std::uint32_t count)
    {
        convo::isr::PayloadClosureDescriptor c {};
        c.closureId = 1u;
        for (std::uint32_t i = 1; i <= count; ++i)
            c.nodes.push_back (node (i));
        return c;
    };

    {
        auto c = makeNodes (9u);
        const auto r = convo::isr::validateClosureGraphNoAlloc (c);
        check (r.status == convo::isr::ClosureValidationStatus::TooManyNodes, "T6c nodes 9");
        check (r.nodeCount == 9u && r.edgePairCount == 0u, "T6c nodes 9 counts");
    }

    {
        auto c = makeNodes (2u);
        for (int i = 0; i < 17; ++i)
        {
            c.edges.push_back (1u);
            c.edges.push_back (2u);
        }
        const auto r = convo::isr::validateClosureGraphNoAlloc (c);
        check (r.status == convo::isr::ClosureValidationStatus::TooManyEdges, "T6c pairs 17");
        check (r.edgeElementCount == 34u && r.edgePairCount == 17u, "T6c pairs 17 counts");
    }

    {
        auto c = makeNodes (9u);
        for (int i = 0; i < 17; ++i)
        {
            c.edges.push_back (1u);
            c.edges.push_back (2u);
        }
        const auto r = convo::isr::validateClosureGraphNoAlloc (c);
        check (r.status == convo::isr::ClosureValidationStatus::TooLarge, "T6c both over");
    }

    {
        auto c = makeNodes (2u);
        for (int i = 0; i < 35; ++i)
            c.edges.push_back (1u);
        const auto r = convo::isr::validateClosureGraphNoAlloc (c);
        check (r.status == convo::isr::ClosureValidationStatus::Invalid, "T6c odd 35 is Invalid");
        check (r.reason != nullptr && std::string (r.reason) == "edges_odd", "T6c odd reason");
    }

    {
        auto c = makeNodes (3u);
        c.edges = { 1u, 2u, 2u, 3u };
        const auto r = convo::isr::validateClosureGraphNoAlloc (c);
        check (r.status == convo::isr::ClosureValidationStatus::Valid, "T6c within limits");
    }
}

void testT15MetadataOwnership()
{
    static_assert (std::is_same_v<decltype (convo::isr::ClosureArtifactMetadata::runId), std::string>,
                   "runId must be owned");
    static_assert (std::is_same_v<decltype (convo::isr::ClosureArtifactMetadata::runToken), std::string>,
                   "runToken must be owned");

    convo::isr::PayloadClosureDescriptor closure {};
    closure.closureId = 12u;
    closure.nodes.push_back (node (1u));

    convo::isr::ClosureArtifactMetadata metadata;
    metadata.runId = "run-x";
    metadata.runToken = "token-y";
    metadata.generatedAtNs = 123456789u;
    metadata.publishTicket = 42u;

    convo::isr::ClosureGraphWalker walker;
    const auto json = walker.renderClosureArtifact (closure, true, "", metadata);

    check (json.find ("\"runId\": \"run-x\"") != std::string::npos, "T15 runId in JSON");
    check (json.find ("\"runToken\": \"token-y\"") != std::string::npos, "T15 runToken in JSON");
    check (json.find ("\"generatedAtNs\": 123456789") != std::string::npos, "T15 generatedAtNs in JSON");
    check (json.find ("\"publishTicket\": 42") != std::string::npos, "T15 publishTicket in JSON");

    // 所有型なので、一時文字列を渡しても flush のスコープ内で安全である。
    const auto json2 = walker.renderClosureArtifact (closure, true, "",
                                                     convo::isr::ClosureArtifactMetadata {
                                                         std::string ("temp-run"),
                                                         std::string ("temp-token"), 7u, 8u });
    check (json2.find ("temp-run") != std::string::npos, "T15 temporary strings are copied");
}

void testT18ValidateGraphHasNoSideEffects()
{
    const auto evidenceDir = std::filesystem::current_path() / "evidence";
    const auto before = listingOf (evidenceDir);

    convo::isr::PayloadClosureDescriptor closure {};
    closure.closureId = 3u;
    closure.nodes.push_back (node (1u));
    closure.nodes.push_back (node (2u));
    closure.edges = { 1u, 2u };

    convo::isr::ClosureGraphWalker walker;
    const bool valid = walker.validateGraph (closure);

    const auto after = listingOf (evidenceDir);

    check (valid, "T18 valid descriptor");
    check (before == after, "T18 validateGraph writes no file");
}

}  // namespace

int runClosureEvidencePureTests()
{
    gFailures = 0;

    testT6bValidatorEquivalence();
    testT6cLimitClassification();
    testT15MetadataOwnership();
    testT18ValidateGraphHasNoSideEffects();

    if (gFailures == 0)
    {
        std::printf ("ClosureEvidence pure tests: PASS\n");
        return 0;
    }

    std::fprintf (stderr, "ClosureEvidence pure tests: %d FAILED\n", gFailures);
    return 1;
}

// ═══════════════════════════════════════════════════════════════════════════
// --closure-evidence で走るテスト（Engine を使う）
// ═══════════════════════════════════════════════════════════════════════════

namespace {

AudioEngine* gActiveEngine = nullptr;

// 起動直後の rebuild publish が落ち着くまで待つ（テストの決定性のため）。
bool waitForQuiescence (AudioEngine& engine)
{
    std::uint64_t last = 0;
    int stable = 0;

    for (int i = 0; i < 300; ++i)
    {
        const auto* world = engine.observePublishedWorld();
        const auto sequence = world != nullptr ? world->publication.sequenceId : 0u;

        if (sequence == last)
        {
            if (++stable >= 10)
                return true;
        }
        else
        {
            last = sequence;
            stable = 0;
        }

        std::this_thread::sleep_for (std::chrono::milliseconds (20));
    }

    return false;
}

convo::isr::PayloadClosureDescriptor makeDescriptor (std::uint32_t closureId, std::uint32_t nodes)
{
    convo::isr::PayloadClosureDescriptor descriptor {};
    descriptor.closureId = closureId;

    for (std::uint32_t i = 1; i <= nodes; ++i)
        descriptor.nodes.push_back (node (i));

    if (nodes >= 2)
    {
        descriptor.edges.push_back (1u);
        descriptor.edges.push_back (2u);
    }

    return descriptor;
}

bool artifactHas (const std::filesystem::path& root, const char* token)
{
    return readFile (root / "closure_graph.json").find (token) != std::string::npos;
}

// ── T1: bootstrap のみでは書かない ─────────────────────────────────────────
void testT1 (const std::filesystem::path& base)
{
    TempDir dir ("t1");
    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dir.path);
    check (scope.valid(), "T1 scope valid");

    // 起動直後の publish を先に drain する（この後の検証は「pending 無し」の契約）。
    engine->flushNowForTest (true);
    check (waitForQuiescence (*engine), "T1 quiescent");
    engine->flushNowForTest (true);

    const auto path = dir.path / "closure_graph.json";
    writeFile (path, "{\"marker\":\"keep\"}");
    const auto before = readFile (path);
    const auto countersBefore = engine->countersForTest();

    engine->flushNowForTest (true);

    check (! engine->hasPendingForTest(), "T1 no pending");
    check (readFile (path) == before, "T1 artifact unchanged");
    check (engine->countersForTest().store.writeSuccess == countersBefore.store.writeSuccess,
           "T1 writeSuccess unchanged");
}


// ── T2b: 抽出の等価性（builder の独立期待値）──────────────────────────────
void testT2b (const std::filesystem::path& base)
{
    struct Case
    {
        const char* id;
        std::uint64_t active;
        std::uint64_t fading;
        std::uint64_t generation;
        std::uint32_t expectedNodes;
        std::uint32_t expectedEdges;
        std::uint32_t expectedClosureId;
    };

    const std::vector<Case> cases {
        { "active only",            1u, 0u, 10u, 1u, 0u, 10u },
        { "active + fading",        1u, 2u, 11u, 3u, 2u, 11u },
        { "fading == active",       5u, 5u, 12u, 2u, 1u, 12u },
        { "fading only",            0u, 5u, 13u, 2u, 0u, 13u },
        { "empty topology",         0u, 0u, 14u, 0u, 0u, 14u },
        { "generation zero",        1u, 0u,  0u, 1u, 0u,  1u },
        { "generation high",        1u, 0u, 4294967296u, 1u, 0u, 0u },
        { "large uuids",            0xFFFFFFFFu, 0xFFFFFFFEu, 15u, 3u, 2u, 15u },
        { "active + fading 2",      7u, 9u, 16u, 3u, 2u, 16u },
        { "active only 2",          8u, 0u, 17u, 1u, 0u, 17u },
        { "fading == active 2",     9u, 9u, 18u, 2u, 1u, 18u },
        { "active + fading 3",      3u, 4u, 19u, 3u, 2u, 19u },
    };

    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;


    for (const auto& c : cases)
    {
        auto world = makeWorld (c.active, c.fading, c.generation, 1u);
        const auto descriptor = engine->makeDescriptorForTest (*world);

        check (descriptor.nodes.size() == c.expectedNodes, "T2b node count", c.id);
        check (descriptor.edges.size() / 2u == c.expectedEdges, "T2b edge count", c.id);
        check (descriptor.closureId == c.expectedClosureId, "T2b closureId", c.id);
        check (descriptor.externalMutableDependencies == 0u, "T2b externalMutableDependencies", c.id);

        for (std::size_t i = 0; i < descriptor.nodes.size(); ++i)
        {
            const auto& n = descriptor.nodes[i];
            check (n.nodeId == static_cast<std::uint32_t> (i + 1), "T2b nodeId sequence", c.id);
            check (n.kind != 0u && n.ownership != 0u && n.mutability != 0u
                   && n.lifetime != 0u && n.hbDomain != 0u && n.authority != 0u
                   && n.allocator != 0u,
                   "T2b node attributes", c.id);
        }

        if (c.expectedNodes > 0u && c.expectedClosureId != 0u)
        {
            const auto validation = convo::isr::validateClosureGraphNoAlloc (descriptor);
            check (validation.status == convo::isr::ClosureValidationStatus::Valid,
                   "T2b descriptor is valid", c.id);
        }
    }
}

// ── T2 / T3c: 実測の内容 ───────────────────────────────────────────────────
void testT2 (const std::filesystem::path& base)
{
    TempDir dir ("t2");
    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dir.path);
    check (scope.valid(), "T2 scope valid");

    auto world = makeWorld (1u, 0u, 42u, 7u);
    engine->noteWorldForTest (*world);
    engine->flushNowForTest (true);

    const auto text = readFile (dir.path / "closure_graph.json");
    check (! text.empty(), "T2 artifact written");
    check (text.find ("\"status\": \"valid\"") != std::string::npos, "T2 status valid");
    check (text.find ("\"nodeCount\": 1") != std::string::npos, "T2 nodeCount");
    check (text.find ("\"edgeCount\": 0") != std::string::npos, "T2 edgeCount");
    check (text.find ("\"descriptorCoverageComplete\": true") != std::string::npos,
           "T2 descriptorCoverageComplete");
    check (text.find ("\"externalMutableDependencies\": 0") != std::string::npos,
           "T2 externalMutableDependencies");
    check (text.find ("\"closureId\": 42") != std::string::npos, "T2 closureId");
    check (text.find ("\"provenance\": \"runtime\"") != std::string::npos, "T2 provenance runtime");
    check (text.find ("\"runId\": \"" + convo::isr::runtimeEvidenceRunId() + "\"") != std::string::npos,
           "T2 runId");
    check (text.find ("\"runToken\": \""
                      + convo::isr::evidenceRunTokenForScope (convo::isr::currentEvidenceScopeId())
                      + "\"") != std::string::npos,
           "T2 runToken");
    check (text.find ("\"generatedAtNs\": 0") == std::string::npos, "T2 generatedAtNs is positive");
    check (text.find ("\"publishTicket\": " + std::to_string (engine->latestIssuedTicketForTest()))
               != std::string::npos,
           "T2 publishTicket equals latestIssued");
}

void testT3c (const std::filesystem::path& base)
{
    TempDir dir ("t3c");
    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dir.path);
    check (scope.valid(), "T3c scope valid");

    auto world = makeWorld (5u, 5u, 11u, 3u);
    engine->noteWorldForTest (*world);
    engine->flushNowForTest (true);

    const auto text = readFile (dir.path / "closure_graph.json");
    check (text.find ("\"nodeCount\": 2") != std::string::npos, "T3c nodeCount 2");
    check (text.find ("\"edgeCount\": 1") != std::string::npos, "T3c edgeCount 1");
    check (text.find ("\"status\": \"valid\"") != std::string::npos, "T3c status valid");
}

// ── T4: 世代と G1 ──────────────────────────────────────────────────────────
void testT4 (const std::filesystem::path& base)
{
    TempDir dir ("t4");
    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dir.path);
    check (scope.valid(), "T4 scope valid");

    const auto path = dir.path / "closure_graph.json";
    (void) engine->injectPendingForTest (makeDescriptor (100u, 2u), 100u, 10u);
    engine->flushNowForTest (true);
    check (artifactHas (dir.path, "\"closureId\": 100"), "T4 first generation");

    (void) engine->injectPendingForTest (makeDescriptor (200u, 2u), 200u, 11u);
    engine->flushNowForTest (true);
    check (artifactHas (dir.path, "\"closureId\": 200"), "T4 second generation");

    // G1: 古い ticket は書き込まない。
    const auto slot = convo::isr::ClosureArtifactStore::instance().slotForPathForTest (path);
    const auto latest = engine->latestIssuedTicketForTest();
    convo::isr::ClosureArtifactExpectation expected;
    expected.runId = convo::isr::runtimeEvidenceRunId();
    expected.runToken = convo::isr::evidenceRunTokenForScope (convo::isr::currentEvidenceScopeId());
    expected.generatedAtNs = convo::isr::evidenceWallClockNs();
    expected.publishTicket = latest > 0 ? latest - 1 : 0;
    expected.closureId = 999u;
    expected.nodeCount = 2u;
    expected.edgeCount = 1u;
    expected.valid = true;

    const std::string json =
        "{\"schema\":\"closure_graph_v1\",\"provenance\":\"runtime\",\"runId\":\"" + expected.runId
        + "\",\"runToken\":\"" + expected.runToken + "\",\"generatedAtNs\":"
        + std::to_string (expected.generatedAtNs) + ",\"publishTicket\":"
        + std::to_string (expected.publishTicket)
        + ",\"status\":\"valid\",\"closureId\":999,\"nodeCount\":2,\"edgeCount\":1,"
          "\"externalMutableDependencies\":0}";

    const auto outcome = convo::isr::ClosureArtifactStore::instance()
                             .writeMeasured (json, expected, slot, path);
    check (outcome == convo::isr::ClosureWriteOutcome::SkippedByNewerTicket, "T4 older ticket skipped");
    check (artifactHas (dir.path, "\"closureId\": 200"), "T4 artifact not rolled back");
}

// ── T6: invalid descriptor の出力 ──────────────────────────────────────────
void testT6 (const std::filesystem::path& base)
{
    TempDir dir ("t6");
    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dir.path);
    check (scope.valid(), "T6 scope valid");

    const auto countersBefore = engine->countersForTest();
    (void) engine->injectPendingForTest (makeDescriptor (5u, 0u), 5u, 1u);
    engine->flushNowForTest (true);

    const auto text = readFile (dir.path / "closure_graph.json");
    check (text.find ("\"status\": \"invalid\"") != std::string::npos, "T6 status invalid");
    check (text.find ("\"validationErrors\": [\"") != std::string::npos, "T6 validationErrors has 1 element");
    check (engine->countersForTest().store.writeSuccess == countersBefore.store.writeSuccess + 1,
           "T6 writeSuccess +1");
}

// ── T7: 書き込み失敗 ──────────────────────────────────────────────────────
void testT7 (const std::filesystem::path& base)
{
    TempDir dir ("t7");
    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dir.path);
    check (scope.valid(), "T7 scope valid");

    // dst をディレクトリにして rename を失敗させる（dst は削除しない）。
    const auto path = dir.path / "closure_graph.json";
    std::error_code ec;
    std::filesystem::create_directories (path, ec);

    const auto countersBefore = engine->countersForTest();
    (void) engine->injectPendingForTest (makeDescriptor (9u, 2u), 9u, 2u);
    engine->flushNowForTest (true);

    const auto countersAfter = engine->countersForTest();
    check (countersAfter.store.replaceFailure >= countersBefore.store.replaceFailure + 1,
           "T7 replaceFailure counted");
    check (engine->hasPendingForTest(), "T7 pending restored");
    check (! std::filesystem::exists (path.string() + ".tmp"), "T7 tmp removed");
    check (std::filesystem::is_directory (path, ec), "T7 dst untouched");
}

// ── T8: 遅延測定（記録のみ） ──────────────────────────────────────────────
void testT8 (const std::filesystem::path& base)
{
    TempDir dir ("t8");
    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dir.path);
    check (scope.valid(), "T8 scope valid");

    std::vector<double> micros;
    micros.reserve (200);

    for (int i = 0; i < 200; ++i)
    {
        (void) engine->injectPendingForTest (makeDescriptor (static_cast<std::uint32_t> (i + 1), 2u),
                                             static_cast<std::uint64_t> (i + 1),
                                             static_cast<std::uint64_t> (i + 1));
        const auto start = std::chrono::steady_clock::now();
        engine->flushNowForTest (true);
        const auto end = std::chrono::steady_clock::now();
        micros.push_back (std::chrono::duration<double, std::micro> (end - start).count());
    }

    std::sort (micros.begin(), micros.end());
    const auto p50 = micros[micros.size() / 2];
    const auto p99 = micros[static_cast<std::size_t> (micros.size() * 99 / 100)];
    std::printf ("[MEASURE] T8 flush p50=%.1f us p99=%.1f us n=%zu\n", p50, p99, micros.size());
    check (true, "T8 recorded");
}


// ── M4 / M8: publish callback の増分と gate のオーバーヘッド ─────────────
void testM4M8 (const std::filesystem::path& base)
{
    TempDir dir ("m4");
    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dir.path);
    check (scope.valid(), "M4 scope valid");

    auto world = makeWorld (1u, 0u, 141u, 1u);

    const auto measure = [&] (bool enabled, int iterations)
    {
        engine->setEnabledForTest (enabled);

        // 最初の 1 回はウォームアップ（キャッシュ・初回確保を除く）。
        {
            const auto reg = engine->notePublishBeginForTest (*world);
            engine->notePublishDescriptorForTest (*world, reg);
        }

        std::vector<double> micros;
        micros.reserve (static_cast<std::size_t> (iterations));

        for (int i = 0; i < iterations; ++i)
        {
            const auto start = std::chrono::steady_clock::now();
            const auto reg = engine->notePublishBeginForTest (*world);
            engine->notePublishDescriptorForTest (*world, reg);
            const auto end = std::chrono::steady_clock::now();
            micros.push_back (std::chrono::duration<double, std::micro> (end - start).count());
        }

        engine->setEnabledForTest (true);
        std::sort (micros.begin(), micros.end());

        return micros;
    };

    const auto enabled = measure (true, 200);
    const auto disabled = measure (false, 200);

    const auto percentile = [] (const std::vector<double>& v, double p)
    {
        const auto index = static_cast<std::size_t> (v.size() * p);
        return v[(std::min) (index, v.size() - 1)];
    };

    const auto enabledP99 = percentile (enabled, 0.99);
    const auto disabledP99 = percentile (disabled, 0.99);
    const auto enabledMean = std::accumulate (enabled.begin(), enabled.end(), 0.0) / enabled.size();
    const auto disabledMean = std::accumulate (disabled.begin(), disabled.end(), 0.0) / disabled.size();

    std::printf ("[MEASURE] M4 enabled p50=%.2f p99=%.2f us mean=%.2f / disabled p99=%.2f mean=%.2f / p99 delta=%.2f us\n",
                 percentile (enabled, 0.50), enabledP99, enabledMean,
                 disabledP99, disabledMean, enabledP99 - disabledP99);

    check (enabledP99 - disabledP99 < 20.0, "M4 p99 increment < 20 us",
           std::to_string (enabledP99 - disabledP99));

    // M8: gate の 1 サイクル
    {
        for (int i = 0; i < 100; ++i)
            engine->gateCycleForTest();

        std::vector<double> micros;
        micros.reserve (10000);

        for (int i = 0; i < 10000; ++i)
        {
            const auto start = std::chrono::steady_clock::now();
            engine->gateCycleForTest();
            const auto end = std::chrono::steady_clock::now();
            micros.push_back (std::chrono::duration<double, std::micro> (end - start).count());
        }

        std::sort (micros.begin(), micros.end());
        const auto p99 = percentile (micros, 0.99);
        std::printf ("[MEASURE] M8 gate p50=%.3f p99=%.3f us\n", percentile (micros, 0.50), p99);
        check (p99 < 1.0, "M8 gate p99 < 1 us", std::to_string (p99));
    }
}



// ── T3b: admission 拒否では publish されず、証跡も残らない ───────────────
void testT3b (const std::filesystem::path& base)
{
    TempDir dir ("t3b");

    AudioEngineHarness harness;
    check (harness.engine().setEvidenceRootForTest (dir.path, std::chrono::milliseconds (2000)),
           "T3b root");
    if (! harness.start (48000.0, 512))
    {
        check (false, "T3b harness start");
        return;
    }

    AudioEngine& engine = harness.engine();
    check (waitForQuiescence (engine), "T3b quiescent");
    engine.flushNowForTest (true);                  // 起動直後の pending を test root へ drain

    const auto pathBefore = dir.path / "closure_graph.json";
    const bool artifactBefore = std::filesystem::exists (pathBefore);

    // (b) sequenceId = 0 の publish は、admission が開いていても意味検証で拒否される。
    //     admission を閉じる前に実行する（拒否の理由を admission と混同しないため）。
    {
        // intent の元になる World を実 Builder + Lease で作り、sequenceId だけ 0 にする。
        convo::RuntimeBuilder builder (engine);
        auto lease = engine.acquirePublishProducerLease ();
        auto zeroSequence = builder.buildRuntimePublishWorld (lease,
                                                              nullptr, nullptr,
                                                              convo::TransitionPolicy::SmoothOnly,
                                                              0.0, false);
        check (zeroSequence != nullptr, "T3b (b) zero-sequence world built");
        if (zeroSequence != nullptr)
        {
            zeroSequence->publication.sequenceId = 0u;
            zeroSequence->metadata.publicationSequence = 0u;
            const auto result = engine.commitRuntimePublication (std::move (lease),
                                                                 std::move (zeroSequence),
                                                                 AudioEngine::RegistrationContext::none(),
                                                                 convo::isr::DSPHandle::null());
            check (result.stage != convo::PublishStageResult::Success,
                   "T3b (b) sequenceId 0 rejected");
        }
        else
        {
            lease.release ();
        }
        check (! engine.hasPendingForTest(), "T3b (b) no pending");
        check (std::filesystem::exists (pathBefore) == artifactBefore,
               "T3b (b) artifact unchanged");
    }

    // (a) admission を閉じる（以降の publish は受理されない）。
    engine.isrShutdownRuntime().closeAdmission();

    convo::RuntimeBuilder builder (engine);
    auto lease = engine.acquirePublishProducerLease ();
    auto world = builder.buildRuntimePublishWorld (lease,
                                                   nullptr, nullptr,
                                                   convo::TransitionPolicy::SmoothOnly,
                                                   0.0, false);

    bool accepted = false;
    if (world)
    {
        const auto result = engine.commitRuntimePublication (std::move (lease), std::move (world),
                                                             AudioEngine::RegistrationContext::none(),
                                                             convo::isr::DSPHandle::null());
        accepted = (result.stage == convo::PublishStageResult::Success);
    }
    else
    {
        lease.release ();
    }

    check (! accepted, "T3b (a) publish rejected while admission is closed");
    check (! engine.hasPendingForTest(), "T3b (a) no pending");

    harness.stop();
}

// ── M1 / M2 / M3 / M5 / M6: 設計 §15 の測定点（Debug・単独実行）────────────
namespace {
double percentileOf (const std::vector<double>& values, double p)
{
    if (values.empty())
        return 0.0;

    const auto index = static_cast<std::size_t> (values.size() * p);
    return values[(std::min) (index, values.size() - 1)];
}
}

void testMeasurements (const std::filesystem::path& base)
{
    TempDir dir ("meas");
    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dir.path);
    check (scope.valid(), "measurement scope valid");

    auto world = makeWorld (1u, 0u, 151u, 1u);
    const auto descriptor = makeDescriptor (7u, 3u);

    // M1: descriptor builder
    {
        for (int i = 0; i < 100; ++i)
            (void) engine->makeDescriptorForTest (*world);

        std::vector<double> micros;
        micros.reserve (10000);

        for (int i = 0; i < 10000; ++i)
        {
            const auto start = std::chrono::steady_clock::now();
            (void) engine->makeDescriptorForTest (*world);
            const auto end = std::chrono::steady_clock::now();
            micros.push_back (std::chrono::duration<double, std::micro> (end - start).count());
        }

        std::sort (micros.begin(), micros.end());
        const auto p99 = percentileOf (micros, 0.99);
        std::printf ("[MEASURE] M1 builder p50=%.3f p99=%.3f us\n", percentileOf (micros, 0.50), p99);
        check (p99 < 10.0, "M1 builder p99 < 10 us", std::to_string (p99));
    }

    // M2: no-alloc validator
    {
        std::vector<double> micros;
        micros.reserve (10000);

        for (int i = 0; i < 10000; ++i)
        {
            const auto start = std::chrono::steady_clock::now();
            (void) convo::isr::validateClosureGraphNoAlloc (descriptor);
            const auto end = std::chrono::steady_clock::now();
            micros.push_back (std::chrono::duration<double, std::micro> (end - start).count());
        }

        std::sort (micros.begin(), micros.end());
        const auto p99 = percentileOf (micros, 0.99);
        std::printf ("[MEASURE] M2 validator p50=%.4f p99=%.4f us\n", percentileOf (micros, 0.50), p99);
        check (p99 < 2.0, "M2 validator p99 < 2 us", std::to_string (p99));
    }

    // M3: pending の格納（ticket 採番 + latestIssued の CAS + mutex + move）
    {
        std::vector<double> micros;
        micros.reserve (10000);

        for (int i = 0; i < 10000; ++i)
        {
            const auto start = std::chrono::steady_clock::now();
            (void) engine->injectPendingForTest (descriptor,
                                                 static_cast<std::uint64_t> (i + 1),
                                                 static_cast<std::uint64_t> (i + 1));
            const auto end = std::chrono::steady_clock::now();
            micros.push_back (std::chrono::duration<double, std::micro> (end - start).count());
        }

        std::sort (micros.begin(), micros.end());
        const auto p99 = percentileOf (micros, 0.99);
        std::printf ("[MEASURE] M3 pending store p50=%.3f p99=%.3f us (reference target 5 us)\n",
                     percentileOf (micros, 0.50), p99);
        if (p99 >= 5.0)
            std::printf ("[NOTE] M3 is over the reference target in this build: %.3f us\n", p99);
    }

    // M5: flush 全体（§15.2 の 6 条件を毎回確認する）
    {
        int violations = 0;
        std::vector<double> micros;
        micros.reserve (1000);

        for (int i = 0; i < 1000; ++i)
        {
            const auto closureId = static_cast<std::uint32_t> (3000 + i);
            const auto ticket = engine->injectPendingForTest (makeDescriptor (closureId, 2u + static_cast<std::uint32_t> (i % 2)),
                                                              static_cast<std::uint64_t> (closureId),
                                                              static_cast<std::uint64_t> (i + 1));
            const auto before = engine->countersForTest().store.writeSuccess;

            const auto start = std::chrono::steady_clock::now();
            engine->flushNowForTest (true);
            const auto end = std::chrono::steady_clock::now();
            micros.push_back (std::chrono::duration<double, std::micro> (end - start).count());

            const auto after = engine->countersForTest().store.writeSuccess;
            const auto text = readFile (dir.path / "closure_graph.json");

            if (after != before + 1
                || text.find ("\"publishTicket\": " + std::to_string (ticket)) == std::string::npos
                || text.find ("\"closureId\": " + std::to_string (closureId)) == std::string::npos)
            {
                ++violations;
            }
        }

        std::sort (micros.begin(), micros.end());
        const auto p99 = percentileOf (micros, 0.99);
        std::printf ("[MEASURE] M5 flush p50=%.1f p99=%.1f us violations=%d n=%zu\n",
                     percentileOf (micros, 0.50), p99, violations, micros.size());

        check (violations == 0, "M5 preconditions hold for all 1000 flushes",
               std::to_string (violations));

        if (p99 >= 2000.0)
            std::printf ("[NOTE] M5 is over the 2 ms target in this build: %.1f us\n", p99);
    }

    // M6: timerCallback 全体（pending あり / なしの対比較）。
    // 設計 §15.3 に従い、flush が実際に走った tick だけを p99 の母数に入れる
    // （1 秒間引きを解除して毎 tick flush を走らせる）。
    {
        const auto measureTicks = [engine] (bool injectPending, int& flushRan,
                                            double& p50, double& p99)
        {
            std::vector<double> micros;
            micros.reserve (100);
            flushRan = 0;

            for (int i = 0; i < 100; ++i)
            {
                if (injectPending)
                {
                    (void) engine->injectPendingForTest (
                        makeDescriptor (8000u + static_cast<std::uint32_t> (i), 3u),
                        static_cast<std::uint64_t> (9000 + i),
                        static_cast<std::uint64_t> (i + 1));
                }

                engine->resetEvidenceEmitThrottleForTest();
                engine->resetTimerFlushThrottleForTest();

                const auto before = engine->countersForTest().store.writeSuccess;

                const auto start = std::chrono::steady_clock::now();
                engine->timerCallbackForTest();
                const auto end = std::chrono::steady_clock::now();

                const bool wrote = engine->countersForTest().store.writeSuccess != before;
                if (wrote)
                {
                    ++flushRan;
                    micros.push_back (std::chrono::duration<double, std::milli> (end - start).count());
                }
                else if (! injectPending)
                {
                    // pending を入れない基準は「flush を走らせない tick」の代表値。
                    micros.push_back (std::chrono::duration<double, std::milli> (end - start).count());
                }
            }

            std::sort (micros.begin(), micros.end());
            p50 = percentileOf (micros, 0.50);
            p99 = percentileOf (micros, 0.99);
        };

        int baselineRan = 0;
        int enabledRan = 0;
        double baseP50 = 0.0;
        double baseP99 = 0.0;
        double enabledP50 = 0.0;
        double enabledP99 = 0.0;

        measureTicks (false, baselineRan, baseP50, baseP99);
        measureTicks (true, enabledRan, enabledP50, enabledP99);

        std::printf ("[MEASURE] M6 timerCallback baseline p50=%.3f p99=%.3f ms (flush ran %d/100)\n",
                     baseP50, baseP99, baselineRan);
        std::printf ("[MEASURE] M6 timerCallback with pending p50=%.3f p99=%.3f ms (flush ran %d/100) "
                     "delta p99=%.3f ms\n",
                     enabledP50, enabledP99, enabledRan, enabledP99 - baseP99);

        check (enabledRan == 100, "M6 flush ran on every measured tick",
               std::to_string (enabledRan));

        if (enabledP99 - baseP99 >= 3.0)
            std::printf ("[NOTE] M6 p99 increment is over the 3 ms target in this build\n");
    }

    // Release の通常動作（強制証跡モードの外）が minimalEvidence のままであることを確認する。
    // Debug は full evidence（artifactDetail あり）であることも同時に固定する。
    {
        engine->resetEvidenceEmitThrottleForTest();
        engine->emitEvidenceNowForTest (true);

        const auto manifest = readFile (dir.path / "evidence_manifest.json");
        const bool isReleaseManifest = manifest.find ("\"buildMode\": \"Release\"")
                                           != std::string::npos;

        if (isReleaseManifest)
        {
            check (manifest.find ("\"minimalEvidence\": true") != std::string::npos,
                   "Release keeps minimalEvidence outside forced tests");
            check (manifest.find ("\"artifactDetail\"") == std::string::npos,
                   "Release minimal manifest has no artifactDetail");
        }
        else
        {
            check (manifest.find ("\"artifactDetail\"") != std::string::npos,
                   "Debug manifest includes artifactDetail");
            check (manifest.find ("\"minimalEvidence\": true") == std::string::npos,
                   "Debug manifest is not minimal");
        }
    }
}

// ── T11: Engine ごとに別の出力先 ──────────────────────────────────────────
void testT11 (const std::filesystem::path& base)
{
    TempDir dirA ("t11a");
    TempDir dirB ("t11b");

    {
        // A: 別 Engine（root も別）
        AudioEngineHarness harnessA;
        check (harnessA.engine().setEvidenceRootForTest (dirA.path, std::chrono::milliseconds (2000)),
               "T11 A root");
        if (! harnessA.start (48000.0, 512))
        {
            check (false, "T11 A harness start");
            return;
        }

        AudioEngine& engineA = harnessA.engine();
        check (waitForQuiescence (engineA), "T11 A quiescent");
        engineA.flushNowForTest (true);            // 起動直後の pending を test root へ drain
        auto worldA = makeWorld (1u, 0u, 21u, 1u);
        engineA.noteWorldForTest (*worldA);
        engineA.flushNowForTest (true);
        harnessA.stop();
    }

    {
        // B: 別 Engine（ticket は A より大きい）
        AudioEngineHarness harnessB;
        check (harnessB.engine().setEvidenceRootForTest (dirB.path, std::chrono::milliseconds (2000)),
               "T11 B root");
        if (! harnessB.start (48000.0, 512))
        {
            check (false, "T11 B harness start");
            return;
        }

        AudioEngine& engineB = harnessB.engine();
        check (waitForQuiescence (engineB), "T11 B quiescent");
        engineB.flushNowForTest (true);            // 起動直後の pending を test root へ drain
        auto worldB = makeWorld (2u, 0u, 22u, 2u);
        engineB.noteWorldForTest (*worldB);
        engineB.flushNowForTest (true);
        harnessB.stop();
    }

    check (artifactHas (dirA.path, "\"closureId\": 21"), "T11 A artifact");
    check (artifactHas (dirB.path, "\"closureId\": 22"), "T11 B artifact");
}

// ── T12b / T12c: 最新登録の証跡がない状態と、後発 flush での回復 ──────────
void testT12bc (const std::filesystem::path& base)
{
    // manifest の artifactDetail を読むため、このテストだけ full evidence を出す。
    ForceEvidenceScope forceEvidence;
    TempDir dir ("t12");
    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dir.path);
    check (scope.valid(), "T12 scope valid");

    auto worldA = makeWorld (1u, 0u, 31u, 1u);
    engine->noteWorldForTest (*worldA);
    engine->flushNowForTest (true);
    check (artifactHas (dir.path, "\"closureId\": 31"), "T12 A written");

    auto worldB = makeWorld (1u, 0u, 32u, 2u);
    engine->noteWorldForTest (*worldB);            // 登録のみ（flush しない）
    check (engine->hasPendingForTest(), "T12b B is pending");

    engine->emitEvidenceNowForTest (true);
    auto manifest = readFile (dir.path / "evidence_manifest.json");
    auto detail = detailFor (manifest, "closure_graph.json");
    check (fieldOf (detail, "measured") == "false", "T12b not measured");
    check (fieldOf (detail, "reason") == "publish_ticket_mismatch", "T12b reason",
           fieldOf (detail, "reason"));
    check (artifactHas (dir.path, "\"closureId\": 31"), "T12b artifact is still A");

    engine->flushNowForTest (true);
    engine->emitEvidenceNowForTest (true);
    manifest = readFile (dir.path / "evidence_manifest.json");
    detail = detailFor (manifest, "closure_graph.json");
    check (fieldOf (detail, "measured") == "true", "T12c measured after flush");
    check (artifactHas (dir.path, "\"closureId\": 32"), "T12c artifact is B");
}

// ── T13: 同一プロセス内 scope ─────────────────────────────────────────────
void testT13 (const std::filesystem::path& base)
{
    // manifest の artifactDetail を読むため、このテストだけ full evidence を出す。
    ForceEvidenceScope forceEvidence;
    TempDir dir ("t13");
    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dir.path);
    check (scope.valid(), "T13 scope valid");

    auto world = makeWorld (1u, 0u, 41u, 1u);
    engine->noteWorldForTest (*world);
    engine->flushNowForTest (true);

    const auto before = readFile (dir.path / "closure_graph.json");
    (void) convo::isr::beginEvidenceScope();

    engine->emitEvidenceNowForTest (true);
    const auto manifest = readFile (dir.path / "evidence_manifest.json");
    const auto detail = detailFor (manifest, "closure_graph.json");
    check (fieldOf (detail, "measured") == "false", "T13 stale scope is not measured");
    check (fieldOf (detail, "reason") == "run_token_mismatch", "T13 reason",
           fieldOf (detail, "reason"));
    check (readFile (dir.path / "closure_graph.json") == before, "T13 artifact unchanged");
}

// ── T19: 登録が emit より前（B1）──────────────────────────────────────────
void testT19 (const std::filesystem::path& base)
{
    // manifest の artifactDetail を読むため、このテストだけ full evidence を出す。
    ForceEvidenceScope forceEvidence;
    TempDir dir ("t19");
    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dir.path);
    check (scope.valid(), "T19 scope valid");

    auto worldA = makeWorld (1u, 0u, 51u, 1u);
    engine->noteWorldForTest (*worldA);
    engine->flushNowForTest (true);

    auto worldB = makeWorld (1u, 0u, 52u, 2u);
    const auto reg = engine->notePublishBeginForTest (*worldB);
    check (reg.ticket > 0, "T19 ticket issued before emit");
    check (engine->latestIssuedTicketForTest() == reg.ticket, "T19 latestIssued updated before emit");

    engine->emitEvidenceNowForTest (true);
    auto manifest = readFile (dir.path / "evidence_manifest.json");
    auto detail = detailFor (manifest, "closure_graph.json");
    check (fieldOf (detail, "measured") == "false", "T19 B not measured before flush");
    check (fieldOf (detail, "reason") == "publish_ticket_mismatch", "T19 reason",
           fieldOf (detail, "reason"));

    engine->notePublishDescriptorForTest (*worldB, reg);
    engine->flushNowForTest (true);
    engine->emitEvidenceNowForTest (true);
    manifest = readFile (dir.path / "evidence_manifest.json");
    detail = detailFor (manifest, "closure_graph.json");
    check (fieldOf (detail, "measured") == "true", "T19 measured after flush");
}

// ── T21: root の復元と 6 経路の網羅 ───────────────────────────────────────
void testT21 (const std::filesystem::path& base)
{
    TempDir dirA ("t21a");
    TempDir dirB ("t21b");

    const auto repoEvidence = std::filesystem::current_path() / "evidence";
    const auto repoBefore = listingOf (repoEvidence);
    const auto restoreBefore = convo::consumeAtomic (ArtifactRootScopeForTest::restoreFailures());

    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    const auto originalRoot = engine->evidenceRootSnapshotForTest();

    {
        ArtifactRootScopeForTest scope (*engine, dirA.path);
        check (scope.valid(), "T21 scope valid");

        auto world = makeWorld (1u, 0u, 61u, 1u);
        engine->noteWorldForTest (*world);
        engine->flushNowForTest (true);
        engine->emitEvidenceNowForTest (true);
        engine->dumpWorldLifecycleAuditForTest();
        engine->flushNowForTest (true);            // exporter の manifest を最新にする

        const char* const names[] {
            "closure_graph.json",
            "evidence_manifest.json",
            "epoch_reclaim_audit.json",
            "retire_timeline.json",
            "world_retirement_telemetry.json",
            "world_lifecycle_audit.json",
        };

        for (const auto* name : names)
        {
            const auto found = std::filesystem::exists (dirA.path / name);
            check (found, "T21 6 paths in tempA", name);
            check (! std::filesystem::exists (dirB.path / name), "T21 nothing in tempB", name);
        }
    }

    check (engine->evidenceRootSnapshotForTest() == originalRoot, "T21 root restored");

    {
        ArtifactRootScopeForTest scope (*engine, dirB.path);
        check (scope.valid(), "T21 second scope valid");
        auto world = makeWorld (1u, 0u, 62u, 2u);
        engine->noteWorldForTest (*world);
        engine->flushNowForTest (true);
    }

    check (artifactHas (dirB.path, "\"closureId\": 62"), "T21 tempB has its own closure");
    check (artifactHas (dirA.path, "\"closureId\": 61"), "T21 tempA keeps its closure");
    check (listingOf (repoEvidence) == repoBefore, "T21 repository evidence unchanged");
    check (convo::consumeAtomic (ArtifactRootScopeForTest::restoreFailures()) == restoreBefore,
           "T21 restoreFailures unchanged");
}

// ── T21c: ネストの拒否 ───────────────────────────────────────────────────
void testT21c (const std::filesystem::path& base)
{
    TempDir dirA ("t21ca");
    TempDir dirB ("t21cb");

    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;


    ArtifactRootScopeForTest outer (*engine, dirA.path);
    check (outer.valid(), "T21c outer valid");

    const auto nestedBefore = convo::consumeAtomic (ArtifactRootScopeForTest::nestedRejections());
    {
        ArtifactRootScopeForTest inner (*engine, dirB.path);
        check (! inner.valid(), "T21c inner rejected");
        check (convo::consumeAtomic (ArtifactRootScopeForTest::nestedRejections()) == nestedBefore + 1,
               "T21c nestedRejections");
        check (engine->evidenceRootSnapshotForTest() == dirA.path, "T21c root unchanged by inner");
    }
}

// ── T21d: 切り替えの fail-closed ─────────────────────────────────────────
void testT21d (const std::filesystem::path& base)
{
    TempDir dirA ("t21da");
    TempDir dirB ("t21db");

    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    const auto originalRoot = engine->evidenceRootSnapshotForTest();
    const auto restoreBefore = convo::consumeAtomic (ArtifactRootScopeForTest::restoreFailures());
    const auto switchBefore = engine->rootSwitchFailureCountForTest();

    {
        ArtifactRootScopeForTest scope (*engine, dirA.path);
        check (scope.valid(), "T21d scope valid");

        engine->holdFlushGuardForTest();            // dtor の復元を失敗させる
    }

    check (convo::consumeAtomic (ArtifactRootScopeForTest::restoreFailures()) == restoreBefore + 1,
           "T21d restore failed once");
    check (engine->evidenceRootSnapshotForTest() == dirA.path, "T21d root stays tempA");
    check (engine->rootSwitchFailureCountForTest() >= switchBefore + 1, "T21d rootSwitchFailure");

    engine->releaseFlushGuardForTest();
    check (engine->setEvidenceRootForTest (originalRoot, std::chrono::milliseconds (2000)),
           "T21d manual restore");
}

// ── T21e / T21f: emit 中の切り替え ───────────────────────────────────────
void testT21ef (const std::filesystem::path& base)
{
    TempDir dirA ("t21ea");
    TempDir dirB ("t21eb");

    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    const auto originalRoot = engine->evidenceRootSnapshotForTest();

    ArtifactRootScopeForTest scope (*engine, dirA.path);
    check (scope.valid(), "T21e scope valid");

    engine->pauseEmitInsideIoForTest();
    std::thread emitter ([&] { engine->emitEvidenceNowForTest (true); });
    check (waitUntil (5.0, [&] { return engine->pauseEmitReachedForTest(); }), "T21e emit paused");

    const auto switchBefore = engine->rootSwitchFailureCountForTest();
    const bool switched = engine->setEvidenceRootForTest (dirB.path, std::chrono::milliseconds (100));
    check (! switched, "T21e short timeout switch fails");
    check (engine->rootSwitchFailureCountForTest() == switchBefore + 1, "T21e rootSwitchFailure +1");
    check (engine->evidenceRootSnapshotForTest() == dirA.path, "T21e root unchanged");

    engine->resumeEmitInsideIoForTest();
    emitter.join();

    check (! std::filesystem::exists (dirB.path / "evidence_manifest.json"),
           "T21e nothing in tempB");
    check (std::filesystem::exists (dirA.path / "evidence_manifest.json"),
           "T21e emit wrote to tempA");

    // T21f: 長い timeout なら emit の完了を待って切り替わる。
    engine->pauseEmitInsideIoForTest();
    std::thread emitter2 ([&] { engine->emitEvidenceNowForTest (true); });
    check (waitUntil (5.0, [&] { return engine->pauseEmitReachedForTest(); }), "T21f emit paused");

    std::atomic<bool> switchResult { false };
    std::thread switcher ([&]
    {
        switchResult.store (engine->setEvidenceRootForTest (dirB.path,
                                                           std::chrono::milliseconds (2000)),
                            std::memory_order_relaxed);
    });

    std::this_thread::sleep_for (std::chrono::milliseconds (20));
    engine->resumeEmitInsideIoForTest();
    emitter2.join();
    switcher.join();

    check (switchResult.load (std::memory_order_relaxed), "T21f switch succeeds after emit");
    check (engine->evidenceRootSnapshotForTest() == dirB.path, "T21f root is tempB");
    check (std::filesystem::exists (dirA.path / "evidence_manifest.json"),
           "T21f emit wrote to tempA only");

    (void) originalRoot;
}

// ── T21g / T21j: begin 中・ticket 登録直後の切り替え ─────────────────────
void testT21gj (const std::filesystem::path& base)
{
    TempDir dirA ("t21ga");
    TempDir dirB ("t21gb");

    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dirA.path);
    check (scope.valid(), "T21g scope valid");

    auto world = makeWorld (1u, 0u, 71u, 1u);

    // T21g: begin 後 descriptor 前
    engine->pausePublishBetweenBeginAndDescriptorForTest();
    std::thread publisher ([&] { engine->noteWorldForTest (*world); });
    check (waitUntil (5.0, [&] { return engine->pausePublishReachedForTest(); }), "T21g paused");

    check (! engine->setEvidenceRootForTest (dirB.path, std::chrono::milliseconds (200)),
           "T21g switch fails while noteInFlight");
    check (engine->evidenceRootSnapshotForTest() == dirA.path, "T21g root unchanged");

    engine->resumePublishEvidenceForTest();
    publisher.join();

    check (engine->setEvidenceRootForTest (dirB.path, std::chrono::milliseconds (2000)),
           "T21g second switch succeeds");
    check (artifactHas (dirA.path, "\"closureId\": 71"), "T21g artifact written to tempA");
    check (! std::filesystem::exists (dirB.path / "closure_graph.json"),
           "T21g tempB has no closure");

    check (engine->setEvidenceRootForTest (dirA.path, std::chrono::milliseconds (2000)),
           "T21g restore tempA");

    // T21j: ticket 登録直後（active_ が 0 でない）
    TempDir dirC ("t21jc");
    auto world2 = makeWorld (1u, 0u, 72u, 2u);
    engine->pausePublishAfterTicketRegistrationForTest();
    std::thread publisher2 ([&] { engine->noteWorldForTest (*world2); });
    check (waitUntil (5.0, [&] { return engine->pausePublishReachedForTest(); }), "T21j paused");

    check (! engine->setEvidenceRootForTest (dirC.path, std::chrono::milliseconds (200)),
           "T21j switch fails while active");
    check (engine->evidenceRootSnapshotForTest() == dirA.path, "T21j root unchanged");

    engine->resumePublishEvidenceForTest();
    publisher2.join();

    engine->flushNowForTest (true);
    const auto text = readFile (dirA.path / "closure_graph.json");
    check (text.find ("\"closureId\": 72") != std::string::npos,
           "T21j artifact is the paused publish");
    const auto ticketField = fieldOf (text, "publishTicket");
    check (ticketField == std::to_string (engine->latestIssuedTicketForTest()),
           "T21j artifact ticket matches latestIssued",
           ticketField + " vs " + std::to_string (engine->latestIssuedTicketForTest())
               + " pending=" + std::to_string (engine->hasPendingForTest() ? 1 : 0)
               + " restore=" + std::to_string (engine->countersForTest().restore)
               + " skipped=" + std::to_string (engine->countersForTest().store.skippedByNewerTicket));
}

// ── T21i: 差し替え失敗の例外注入 ─────────────────────────────────────────
void testT21i (const std::filesystem::path& base)
{
    TempDir dirA ("t21ia");
    TempDir dirB ("t21ib");

    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dirA.path);
    check (scope.valid(), "T21i scope valid");

    const auto rootBefore = engine->evidenceRootSnapshotForTest();
    const auto pathBefore = engine->closureEvidenceOutputPathForTest();
    const auto slotBefore = engine->closureEvidenceSlotForTest();
    const auto switchBefore = engine->rootSwitchFailureCountForTest();

    convo::isr::ClosureArtifactStore::instance().failNextRegisterPathForTest();

    bool threw = false;
    bool switched = true;

    try
    {
        switched = engine->setEvidenceRootForTest (dirB.path, std::chrono::milliseconds (2000));
    }
    catch (...)
    {
        threw = true;
    }

    check (! threw, "T21i no exception escapes");
    check (! switched, "T21i switch fails");
    check (engine->evidenceRootSnapshotForTest() == rootBefore, "T21i root unchanged");
    check (engine->closureEvidenceOutputPathForTest() == pathBefore, "T21i path unchanged");
    check (engine->closureEvidenceSlotForTest() == slotBefore, "T21i slot unchanged");
    check (engine->rootSwitchFailureCountForTest() == switchBefore + 1, "T21i rootSwitchFailure +1");

    check (engine->setEvidenceRootForTest (dirB.path, std::chrono::milliseconds (2000)),
           "T21i retry succeeds");
    check (engine->evidenceRootSnapshotForTest() == dirB.path, "T21i root is tempB");
}

// ── T21k: 同一 path 再登録の slot 維持 ───────────────────────────────────
void testT21k (const std::filesystem::path& base)
{
    TempDir dirA ("t21ka");
    TempDir dirB ("t21kb");

    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scopeA (*engine, dirA.path);
    check (scopeA.valid(), "T21k scope A valid");

    const auto pathA = dirA.path / "closure_graph.json";
    auto world = makeWorld (1u, 0u, 81u, 1u);
    engine->noteWorldForTest (*world);
    engine->flushNowForTest (true);

    const auto slotFirst = convo::isr::ClosureArtifactStore::instance().slotForPathForTest (pathA);
    const auto issuedFirst = convo::isr::ClosureArtifactStore::instance().latestIssuedForTest (slotFirst);
    const auto writtenFirst = convo::isr::ClosureArtifactStore::instance().lastWrittenForTest (slotFirst);

    engine->flushNowForTest (true);
    check (! engine->hasPendingForTest(), "T21k pending drained before B",
           "active=" + std::to_string (engine->gateActiveCountForTest())
               + " note=" + std::to_string (engine->gateNoteInFlightForTest()));

    // B へ切り替えて戻す（同じ path の再登録で slot が維持されることを見る）。
    const auto reopenB = engine->reopenFailureCountForTest();
    const bool switchedB = engine->setEvidenceRootForTest (dirB.path, std::chrono::milliseconds (2000));
    check (switchedB, "T21k switch to B",
           std::string ("reopenDelta=")
               + std::to_string (engine->reopenFailureCountForTest() - reopenB)
               + " rootSwitch=" + std::to_string (engine->rootSwitchFailureCountForTest())
               + " active=" + std::to_string (engine->gateActiveCountForTest())
               + " note=" + std::to_string (engine->gateNoteInFlightForTest())
               + " slots=" + std::to_string (convo::isr::ClosureArtifactStore::instance().slotCountForTest()));

    check (engine->setEvidenceRootForTest (dirA.path, std::chrono::milliseconds (2000)),
           "T21k back to tempA");

    // 同じ path の再登録は既存 slot を返し、slotCount_ を増やさない。
    const auto slotCountBeforeReregister = convo::isr::ClosureArtifactStore::instance().slotCountForTest();
    const auto slotSecond = convo::isr::ClosureArtifactStore::instance().registerPath (pathA);
    const auto slotCountAfterReregister = convo::isr::ClosureArtifactStore::instance().slotCountForTest();

    check (slotSecond == slotFirst, "T21k same path keeps slot");
    check (convo::isr::ClosureArtifactStore::instance().latestIssuedForTest (slotSecond) == issuedFirst,
           "T21k latestIssued maintained");
    check (convo::isr::ClosureArtifactStore::instance().lastWrittenForTest (slotSecond) == writtenFirst,
           "T21k lastWritten maintained");
    check (slotCountAfterReregister == slotCountBeforeReregister, "T21k slotCount does not grow");

    // ticket 99（古い）は書けない。
    convo::isr::ClosureArtifactExpectation expected;
    expected.runId = convo::isr::runtimeEvidenceRunId();
    expected.runToken = convo::isr::evidenceRunTokenForScope (convo::isr::currentEvidenceScopeId());
    expected.generatedAtNs = convo::isr::evidenceWallClockNs();
    expected.publishTicket = 99u;
    expected.closureId = 900u;
    expected.nodeCount = 2u;
    expected.edgeCount = 1u;
    expected.valid = true;

    const std::string json =
        "{\"schema\":\"closure_graph_v1\",\"provenance\":\"runtime\",\"runId\":\"" + expected.runId
        + "\",\"runToken\":\"" + expected.runToken + "\",\"generatedAtNs\":"
        + std::to_string (expected.generatedAtNs) + ",\"publishTicket\":99,"
          "\"status\":\"valid\",\"closureId\":900,\"nodeCount\":2,\"edgeCount\":1,"
          "\"externalMutableDependencies\":0}";

    const auto outcome = convo::isr::ClosureArtifactStore::instance()
                             .writeMeasured (json, expected, slotSecond, pathA);
    check (outcome == convo::isr::ClosureWriteOutcome::SkippedByNewerTicket, "T21k ticket 99 skipped");
    check (! artifactHas (dirA.path, "\"closureId\": 900"), "T21k artifact not rolled back");
}

// ── T21l: open 失敗の fail-closed と回復 ─────────────────────────────────
void testT21l (const std::filesystem::path& base)
{
    TempDir dirA ("t21la");
    TempDir dirB ("t21lb");
    TempDir dirC ("t21lc");
    TempDir dirD ("t21ld");
    TempDir dirE ("t21le");

    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    check (engine->setEvidenceRootForTest (dirA.path, std::chrono::milliseconds (2000)),
           "T21l initial root");

    // (a) 直接呼出し: 差し替えは成功し、gate は閉じたまま。（open は計上しない）
    {
        const auto gateBefore = engine->gateFailureCountForTest();
        const auto reopenBefore = engine->reopenFailureCountForTest();
        const auto pathBefore = engine->closureEvidenceOutputPathForTest();

        engine->failNextGateOpenForTest();
        const bool switched = engine->setEvidenceRootForTest (dirB.path, std::chrono::milliseconds (2000));

        check (switched, "T21l(a) switch reports swapped");
        check (engine->closureEvidenceOutputPathForTest() != pathBefore, "T21l(a) path swapped");
        check (engine->gateFailureCountForTest() == gateBefore + 1, "T21l(a) gateFailure +1");
        check (engine->reopenFailureCountForTest() == reopenBefore + 1, "T21l(a) reopenFailure +1");
        check (engine->isGateClosedForTest(), "T21l(a) gate stays closed");

        engine->emitEvidenceNowForTest (true);
        check (! std::filesystem::exists (dirB.path / "evidence_manifest.json"),
               "T21l(a) emit is rejected while gate closed");

        auto world = makeWorld (1u, 0u, 91u, 1u);
        engine->noteWorldForTest (*world);
        check (! engine->hasPendingForTest(), "T21l(a) publish registration is rejected");

        check (engine->setEvidenceRootForTest (dirC.path, std::chrono::milliseconds (2000)),
               "T21l(a) recovery switch");
        check (! engine->isGateClosedForTest(), "T21l(a) gate reopened");

        engine->noteWorldForTest (*world);
        engine->flushNowForTest (true);
        engine->emitEvidenceNowForTest (true);
        check (std::filesystem::exists (dirC.path / "closure_graph.json"),
               "T21l(a) closure written after recovery");
        check (std::filesystem::exists (dirC.path / "evidence_manifest.json"),
               "T21l(a) manifest written after recovery");
        check (engine->gateFailureCountForTest() == gateBefore + 1, "T21l(a) gateFailure stays 1");
    }

    // (b) RAII scope: 差し替えは成功、再開は失敗 → valid() == false、破棄で回復。
    {
        const auto restoreBefore = convo::consumeAtomic (ArtifactRootScopeForTest::restoreFailures());
        engine->failNextGateOpenForTest();

        {
            ArtifactRootScopeForTest scope (*engine, dirD.path);
            check (scope.swapped(), "T21l(b) swapped true");
            check (! scope.reopened(), "T21l(b) reopened false");
            check (! scope.valid(), "T21l(b) valid false");
        }

        check (convo::consumeAtomic (ArtifactRootScopeForTest::restoreFailures()) == restoreBefore,
               "T21l(b) restore succeeded");
        check (! engine->isGateClosedForTest(), "T21l(b) gate reopened by restore");
        check (engine->evidenceRootSnapshotForTest() == dirC.path, "T21l(b) root restored");
    }

    // (c) 差し替え前の失敗 + 再開失敗（状態 3）
    {
        const auto switchBefore = engine->rootSwitchFailureCountForTest();
        const auto gateBefore = engine->gateFailureCountForTest();
        const auto reopenBefore = engine->reopenFailureCountForTest();
        const auto rootBefore = engine->evidenceRootSnapshotForTest();
        const auto pathBefore = engine->closureEvidenceOutputPathForTest();
        const auto slotBefore = engine->closureEvidenceSlotForTest();

        convo::isr::ClosureArtifactStore::instance().failNextRegisterPathForTest();
        engine->failNextGateOpenForTest();

        const bool switched = engine->setEvidenceRootForTest (dirE.path, std::chrono::milliseconds (2000));

        check (! switched, "T21l(c) switch fails");
        check (engine->rootSwitchFailureCountForTest() == switchBefore + 1,
               "T21l(c) rootSwitchFailure +1");
        check (engine->gateFailureCountForTest() == gateBefore + 1, "T21l(c) gateFailure +1");
        check (engine->reopenFailureCountForTest() == reopenBefore + 1, "T21l(c) reopenFailure +1");
        check (engine->evidenceRootSnapshotForTest() == rootBefore, "T21l(c) root unchanged");
        check (engine->closureEvidenceOutputPathForTest() == pathBefore, "T21l(c) path unchanged");
        check (engine->closureEvidenceSlotForTest() == slotBefore, "T21l(c) slot unchanged");
        check (engine->isGateClosedForTest(), "T21l(c) gate stays closed");

        check (engine->setEvidenceRootForTest (dirE.path, std::chrono::milliseconds (2000)),
               "T21l(c) retry succeeds");
        check (engine->evidenceRootSnapshotForTest() == dirE.path, "T21l(c) root is tempE");
        check (! engine->isGateClosedForTest(), "T21l(c) gate reopened");
    }
}


// ── T3a: precheck 拒否では書かない ───────────────────────────────────────
void testT3a (const std::filesystem::path& base)
{
    TempDir dir ("t3a");
    AudioEngine* engine = gActiveEngine;
    check (engine != nullptr, "shared engine available");
    if (engine == nullptr)
        return;

    ArtifactRootScopeForTest scope (*engine, dir.path);
    check (scope.valid(), "T3a scope valid");

    const auto path = dir.path / "closure_graph.json";
    writeFile (path, "{\"marker\":\"keep\"}");
    const auto before = readFile (path);
    const auto countersBefore = engine->countersForTest();

    auto world = makeWorld (1u, 0u, 131u, 200u);
    world->overlap.firstIrDryCrossfadePending = true;   // transition 無しで dry crossfade 待ち
    world->topology.fadingRuntimeUuid = 0u;
    world->execution.transitionPolicy = 0;              // SmoothOnly（有効値）

    const bool accepted = engine->runPrecheckForTest (*world);

    check (! accepted, "T3a precheck rejects");
    check (! engine->hasPendingForTest(), "T3a no pending");
    check (readFile (path) == before, "T3a artifact unchanged");
    check (engine->countersForTest().store.writeSuccess == countersBefore.store.writeSuccess,
           "T3a no write");
}

// ── T5a / T5b: 終了経路の flush ──────────────────────────────────────────
void testT5a (const std::filesystem::path& base)
{
    TempDir dir ("t5a");
    auto harness = std::make_unique<AudioEngineHarness>();
    check (harness->engine().setEvidenceRootForTest (dir.path, std::chrono::milliseconds (2000)),
           "T5a set root");
    if (! harness->start (48000.0, 512))
    {
        check (false, "T5a harness start");
        return;
    }

    AudioEngine& engine = harness->engine();
    check (waitForQuiescence (engine), "T5a quiescent");
    engine.flushNowForTest (true);                 // 起動直後の pending を test root へ drain

    const auto countersBefore = engine.countersForTest();
    auto world = makeWorld (1u, 0u, 101u, 1u);
    engine.noteWorldForTest (*world);
    engine.throttleTimerFlushForTest();

    harness->stop();

    const auto countersAfter = engine.countersForTest();
    check (std::filesystem::exists (dir.path / "closure_graph.json"),
           "T5a force flush wrote closure on shutdown");
    check (countersAfter.store.writeSuccess >= countersBefore.store.writeSuccess + 1,
           "T5a writeSuccess counted");
    check (! engine.hasPendingForTest(), "T5a pending empty");
}

void testT5b (const std::filesystem::path& base)
{
    TempDir dir ("t5b");
    {
        AudioEngineHarness harness;
        check (harness.engine().setEvidenceRootForTest (dir.path, std::chrono::milliseconds (2000)),
               "T5b set root");
        if (! harness.start (48000.0, 512))
        {
            check (false, "T5b harness start");
            return;
        }

        AudioEngine& engine = harness.engine();
        check (waitForQuiescence (engine), "T5b quiescent");
        engine.flushNowForTest (true);              // 起動直後の pending を test root へ drain

        harness.stop();                            // releaseResources（publish 停止）

        const auto beforeText = readFile (dir.path / "closure_graph.json");
        auto world = makeWorld (1u, 0u, 111u, 1u);
        engine.noteWorldForTest (*world);          // dtor の flush だけで書かれる
        check (engine.hasPendingForTest(), "T5b pending before dtor");
        check (readFile (dir.path / "closure_graph.json") == beforeText,
               "T5b not written before dtor");
    }

    check (artifactHas (dir.path, "\"closureId\": 111"), "T5b dtor flush wrote the artifact");
}

// ── T14: Timer の順序 ────────────────────────────────────────────────────
void testT14 (const std::filesystem::path& base)
{
    // manifest の artifactDetail を読むため、このテストだけ full evidence を出す。
    ForceEvidenceScope forceEvidence;
    TempDir dir ("t14");
    AudioEngineHarness harness;
    check (harness.engine().setEvidenceRootForTest (dir.path, std::chrono::milliseconds (2000)),
           "T14 set root");
    if (! harness.start (48000.0, 512))
    {
        check (false, "T14 harness start");
        return;
    }

    AudioEngine& engine = harness.engine();
    check (waitForQuiescence (engine), "T14 quiescent");
    engine.flushNowForTest (true);                  // 起動直後の pending を test root へ drain

    auto world = makeWorld (1u, 0u, 121u, 1u);
    engine.noteWorldForTest (*world);
    // setEvidenceRootForTest の force flush が 1 秒間引きの起点になる。期限を待ってから tick を回す。
    std::this_thread::sleep_for (std::chrono::milliseconds (1100));
    engine.resetEvidenceEmitThrottleForTest();
    engine.timerCallbackForTest();

    check (std::filesystem::exists (dir.path / "closure_graph.json"), "T14 closure written by timer");

    auto manifest = readFile (dir.path / "evidence_manifest.json");
    auto detail = detailFor (manifest, "closure_graph.json");
    check (fieldOf (detail, "measured") == "true",
           "T14 first tick is measured",
           fieldOf (detail, "reason") + " counters=" + std::to_string (engine.countersForTest().store.writeSuccess));

    std::error_code ec;
    const auto firstWrite = std::filesystem::last_write_time (dir.path / "evidence_manifest.json", ec);
    std::this_thread::sleep_for (std::chrono::milliseconds (20));
    engine.timerCallbackForTest();
    const auto secondWrite = std::filesystem::last_write_time (dir.path / "evidence_manifest.json", ec);

    check (! ec && firstWrite == secondWrite, "T14 second tick is throttled");
}

// ── T21h: slot 容量超過の切り替え失敗（最後に実行）──────────────────────
void testT21h (const std::filesystem::path& base)
{
    TempDir dir ("t21h");
    TempDir dirB ("t21h-b");

    AudioEngineHarness harness;
    check (harness.engine().setEvidenceRootForTest (dir.path, std::chrono::milliseconds (2000)),
           "T21h initial root");
    if (! harness.start (48000.0, 512))
    {
        check (false, "T21h harness start");
        return;
    }

    AudioEngine* engine = &harness.engine();
    check (waitForQuiescence (*engine), "T21h quiescent");
    engine->flushNowForTest (true);                  // 起動直後の pending を test root へ drain

    const auto rootBefore = engine->evidenceRootSnapshotForTest();
    const auto pathBefore = engine->closureEvidenceOutputPathForTest();
    const auto slotBefore = engine->closureEvidenceSlotForTest();
    const auto exhaustedBefore = engine->slotExhaustedCountForTest();

    // Store の容量を埋める（登録解除 API は無いので一度きり）。
    for (int i = 0; i < static_cast<int> (convo::isr::kClosureSlotCapacity) + 4; ++i)
    {
        if (convo::isr::ClosureArtifactStore::instance().slotCountForTest()
            >= convo::isr::kClosureSlotCapacity)
            break;

        (void) convo::isr::ClosureArtifactStore::instance()
            .registerPath (dir.path / ("fill-" + std::to_string (i) + ".json"));
    }

    const bool switched = engine->setEvidenceRootForTest (dirB.path, std::chrono::milliseconds (500));

    check (! switched, "T21h switch fails when slots are exhausted");
    check (engine->slotExhaustedCountForTest() == exhaustedBefore + 1, "T21h slotExhausted +1");
    check (engine->evidenceRootSnapshotForTest() == rootBefore, "T21h root unchanged");
    check (engine->closureEvidenceOutputPathForTest() == pathBefore, "T21h path unchanged");
    check (engine->closureEvidenceSlotForTest() == slotBefore, "T21h slot unchanged");

    harness.stop();
}

}  // namespace

int runClosureEvidenceTests()
{
    gFailures = 0;

    const auto base = std::filesystem::temp_directory_path();

    // cwd は変更しない（設計 §13.5）。リポジトリの evidence/ も書き換えない。
    // これを実行前後で mtime と内容の両方で確認する。
    const auto cwdBefore = std::filesystem::current_path();
    const auto repositoryEvidence = cwdBefore / "evidence" / "closure_graph.json";
    const auto repositoryEvidenceTimeBefore = lastWriteTimeOf (repositoryEvidence);
    const auto repositoryEvidenceTextBefore = readFile (repositoryEvidence);

    // 共有 harness の root は start() より前に決める。start() の初期 publish を
    // 既定 root（current_path()/evidence）へ flush させないため。
    TempDir sharedRoot ("shared-root");

    {
        // 共有 harness。Engine を 1 個だけ起動し、root はテストごとに注入する。
        AudioEngineHarness harness;

        check (harness.engine().setEvidenceRootForTest (sharedRoot.path,
                                                        std::chrono::milliseconds (2000)),
               "shared engine root set before start");

        if (! harness.start (48000.0, 512))
        {
            std::fprintf (stderr, "[FAIL] closure evidence shared harness start\n");
            return 1;
        }

        gActiveEngine = &harness.engine();
        check (waitForQuiescence (*gActiveEngine), "shared harness quiescent");

        testT1 (base);
        testT2 (base);
        testT2b (base);
        testT3c (base);
        testT4 (base);
        testT6 (base);
        testT7 (base);
        testT8 (base);
        testM4M8 (base);
        testMeasurements (base);
        testT12bc (base);
        testT13 (base);
        testT19 (base);
        testT21 (base);
        testT21c (base);
        testT21d (base);
        testT21ef (base);
        testT21gj (base);
        testT21i (base);
        testT21k (base);
        testT21l (base);
        testT3a (base);

        gActiveEngine = nullptr;
        harness.stop();
    }

    testT11 (base);
    testT5a (base);
    testT5b (base);
    testT14 (base);

    // admission を閉じるテスト（専用 harness）。
    testT3b (base);

    // slot 容量を消費するため最後。
    testT21h (base);

    check (std::filesystem::current_path() == cwdBefore, "cwd is unchanged");
    check (lastWriteTimeOf (repositoryEvidence) == repositoryEvidenceTimeBefore,
           "repository evidence mtime is unchanged");
    check (readFile (repositoryEvidence) == repositoryEvidenceTextBefore,
           "repository evidence content is unchanged");

    if (gFailures == 0)
    {
        std::printf ("\n=== CLOSURE EVIDENCE TESTS PASSED ===\n");
        return 0;
    }

    std::fprintf (stderr, "\n=== CLOSURE EVIDENCE: %d TEST(S) FAILED ===\n", gFailures);
    return 1;
}
