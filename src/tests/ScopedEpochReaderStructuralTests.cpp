// =============================================================================
// ScopedEpochReaderStructuralTests.cpp — R-22: structural enforcement for the
// A-closure reader-safety contract.
//
// Why this test exists:
//   PR #59 fixed a use-after-free class by making every non-RT reader of
//   EQProcessor's published EQState hold a convo::ScopedEpochReader across the
//   load + dereference. Nothing prevents a future reader from being added
//   without the guard, which would silently reintroduce the defect.
//
//   This test reads the production sources and asserts the contract:
//     1. every listed non-RT reader body acquires the guard (either an explicit
//        "ScopedEpochReader" or "acquireReadGuard()") and that acquisition appears
//        BEFORE the first "loadCurrentState" in that body;
//     2. getEQState() stays the only raw-pointer accessor (no guard inside);
//     3. the two known raw-pointer call sites hold "acquireReadGuard".
//
//   The list of functions is the contract: adding a new reader means adding it
//   here, which forces the author to look at the guard requirement.
//
// Oracle: source text only. No production code, no test hooks, no timing.
// =============================================================================

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef CONVOPEQ_REPO_ROOT
#error "CONVOPEQ_REPO_ROOT must be defined by the build (repository root path)"
#endif

namespace
{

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

// Extracts the body of "EQProcessor::<name>(" by brace matching. Returns an
// empty string when the function is not found.
std::string functionBody (const std::string& source, const std::string& name)
{
    const std::string signature = "EQProcessor::" + name + "(";
    const std::size_t sigPos = source.find (signature);

    if (sigPos == std::string::npos)
        return {};

    const std::size_t openBrace = source.find ('{', sigPos);

    if (openBrace == std::string::npos)
        return {};

    int depth = 0;

    for (std::size_t i = openBrace; i < source.size(); ++i)
    {
        if (source[i] == '{')
            ++depth;
        else if (source[i] == '}')
        {
            --depth;

            if (depth == 0)
                return source.substr (openBrace, i - openBrace + 1);
        }
    }

    return {};
}

struct Check
{
    bool ok = false;
    std::string detail;
};

// R-13: generic brace-matched body lookup for a fully-qualified signature prefix
// (e.g. "RuntimeReadHandle makeRuntimeReadHandle(").
std::string bodyOfMarker (const std::string& source, const std::string& marker)
{
    const std::size_t sigPos = source.find (marker);

    if (sigPos == std::string::npos)
        return {};

    const std::size_t openBrace = source.find ('{', sigPos);

    if (openBrace == std::string::npos)
        return {};

    int depth = 0;

    for (std::size_t i = openBrace; i < source.size(); ++i)
    {
        if (source[i] == '{')
            ++depth;
        else if (source[i] == '}')
        {
            --depth;

            if (depth == 0)
                return source.substr (openBrace, i - openBrace + 1);
        }
    }

    return {};
}

// P0-2/P0-3: 'first' が 'second' より前に現れることを body 内で検査する。
Check exchangeBeforePublish (const std::string& source, const std::string& marker,
                             const std::string& first, const std::string& second)
{
    const std::string body = bodyOfMarker (source, marker);

    if (body.empty())
        return { false, "function body not found: " + marker };

    const std::size_t a = body.find (first);
    const std::size_t b = body.find (second);

    if (a == std::string::npos)
        return { false, marker + ": missing exchange '" + first + "'" };

    if (b == std::string::npos)
        return { false, marker + ": missing epoch advance '" + second + "'" };

    if (a > b)
        return { false, marker + ": epoch advance precedes exchange (C-02/C-03 regression)" };

    return { true, marker + ": exchange precedes epoch advance" };
}

// R-13: the guard must be acquired BEFORE the published-world load in the body.
Check guardBeforeWorld (const std::string& source, const std::string& marker,
                        const std::string& guardNeedle, const std::string& loadNeedle)
{
    const std::string body = bodyOfMarker (source, marker);

    if (body.empty())
        return { false, "function body not found: " + marker };

    const std::size_t guard = body.find (guardNeedle);
    const std::size_t load = body.find (loadNeedle);

    if (guard == std::string::npos)
        return { false, marker + ": missing guard '" + guardNeedle + "'" };

    if (load == std::string::npos)
        return { false, marker + ": missing world load '" + loadNeedle + "' (contract changed?)" };

    if (! (guard < load))
        return { false, marker + ": guard must appear BEFORE '" + loadNeedle + "'" };

    return { true, marker + ": guard precedes the world load" };
}

Check guardBeforeLoad (const std::string& source, const std::string& name)
{
    const std::string body = functionBody (source, name);

    if (body.empty())
        return { false, "function body not found: " + name };

    // The body may acquire the guard directly (an explicit ScopedEpochReader) or
    // through the EQProcessor::acquireReadGuard() accessor; both are the same contract.
    const std::size_t directGuard = body.find ("ScopedEpochReader");
    const std::size_t accessorGuard = body.find ("acquireReadGuard");
    std::size_t guard = std::min (directGuard, accessorGuard);
    const std::size_t load = body.find ("loadCurrentState");

    if (directGuard == std::string::npos && accessorGuard == std::string::npos)
        return { false, name + ": no ScopedEpochReader/acquireReadGuard in the body" };

    if (load == std::string::npos)
        return { false, name + ": no loadCurrentState in the body (contract changed?)" };

    if (! (guard < load))
        return { false, name + ": guard acquisition must appear BEFORE loadCurrentState" };

    return { true, name + ": guard precedes the load" };
}

Check containsText (const std::string& text, const std::string& needle, const std::string& what)
{
    if (text.find (needle) == std::string::npos)
        return { false, what + ": missing '" + needle + "'" };

    return { true, what + ": '" + needle + "' present" };
}

} // namespace

int main()
{
    const std::string core = readFile ("src/eqprocessor/EQProcessor.Core.cpp");
    const std::string coefficients = readFile ("src/eqprocessor/EQProcessor.Coefficients.cpp");
    const std::string eqResponse = readFile ("src/audioengine/AudioEngine.EQResponse.cpp");
    const std::string rebuild = readFile ("src/audioengine/AudioEngine.RebuildDispatch.cpp");
    const std::string engineHeader = readFile ("src/audioengine/AudioEngine.h");
    const std::string orchestrator = readFile ("src/audioengine/RuntimePublicationOrchestrator.cpp");
    const std::string publication = readFile ("src/audioengine/AudioEngine.Publication.cpp");
    // ★ Phase 4A / 4B (v3.2.2)
    const std::string domain = readFile ("src/core/EpochDomain.h");
    const std::string rcuReader = readFile ("src/core/RCUReader.h");
    const std::string scopedReader = readFile ("src/core/ScopedEpochReader.h");
    const std::string eqHeader = readFile ("src/eqprocessor/EQProcessor.h");
    const std::string threading = readFile ("src/audioengine/AudioEngine.Threading.cpp");
    const std::string timer = readFile ("src/audioengine/AudioEngine.Timer.cpp");

    if (core.empty() || coefficients.empty() || eqResponse.empty() || rebuild.empty()
        || engineHeader.empty() || orchestrator.empty() || publication.empty())
    {
        std::fprintf (stderr, "FAIL: cannot read one or more production sources\n");
        return 1;
    }

    if (domain.empty() || rcuReader.empty() || scopedReader.empty() || eqHeader.empty()
        || threading.empty() || timer.empty())
    {
        std::fprintf (stderr, "FAIL: cannot read one or more Phase 4 sources\n");
        return 1;
    }

    int failures = 0;

    // 1) Non-RT readers must hold the guard before the load.
    const std::vector<std::pair<const std::string*, std::string>> guardedReaders = {
        { &core, "getState" },
        { &core, "reset" },
        { &core, "prepareToPlay" },
        { &core, "getTotalGain" },
        { &core, "getBandType" },
        { &core, "getBandChannelMode" },
        { &core, "getBandParams" },
        { &coefficients, "updateBandNode" },
    };

    for (const auto& entry : guardedReaders)
    {
        const Check c = guardBeforeLoad (*entry.first, entry.second);

        if (! c.ok)
        {
            std::fprintf (stderr, "FAIL: %s\n", c.detail.c_str());
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] %s\n", c.detail.c_str());
        }
    }

    // 2) getEQState() stays a raw-pointer accessor (no guard inside; the caller owns it).
    {
        const std::string body = functionBody (core, "getEQState");

        if (body.empty())
        {
            std::fprintf (stderr, "FAIL: getEQState body not found\n");
            ++failures;
        }
        else if (body.find ("ScopedEpochReader") != std::string::npos)
        {
            std::fprintf (stderr, "FAIL: getEQState must not take a guard internally (raw pointer contract)\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] getEQState: raw-pointer accessor unchanged\n");
        }
    }

    // 3) Known raw-pointer call sites must hold acquireReadGuard().
    {
        const Check a = containsText (eqResponse, "acquireReadGuard", "AudioEngine.EQResponse.cpp");
        const Check b = containsText (rebuild, "acquireReadGuard", "AudioEngine.RebuildDispatch.cpp");

        for (const Check* c : { &a, &b })
        {
            if (! c->ok)
            {
                std::fprintf (stderr, "FAIL: %s\n", c->detail.c_str());
                ++failures;
            }
            else
            {
                std::printf ("  [PASS] %s\n", c->detail.c_str());
            }
        }
    }

    // 4) R-13: published-world readers must enter a reader scope BEFORE the load.
    //    These three producers run on the Message thread, the RebuildThread and
    //    CoordinatorLoop workers; without a registered epoch the message-thread
    //    reclaimer can free the world inside the load→deref window.
    {
        const Check checks[] = {
            guardBeforeWorld (engineHeader, "RuntimeReadHandle makeRuntimeReadHandle(",
                              "observeCurrentRuntime", "consumeWorldHandle"),
            guardBeforeWorld (orchestrator, "RuntimePublicationOrchestrator::trySubmitImpl(",
                              "RCUReaderGuard submitReadGuard", "observePublishedWorld"),
            guardBeforeWorld (publication, "AudioEngine::makePublishDecisionSnapshot(",
                              "RCUReaderGuard decisionGuard", "observePublishedWorld"),
        };

        for (const auto& c : checks)
        {
            if (! c.ok)
            {
                std::fprintf (stderr, "FAIL: %s\n", c.detail.c_str());
                ++failures;
            }
            else
            {
                std::printf ("  [PASS] %s\n", c.detail.c_str());
            }
        }

        // Fail-closed: makeRuntimeReadHandle must consult the guard result.
        const std::string handleBody = bodyOfMarker (engineHeader, "RuntimeReadHandle makeRuntimeReadHandle(");

        if (handleBody.find ("rootEnterSucceeded()") == std::string::npos)
        {
            std::fprintf (stderr, "FAIL: makeRuntimeReadHandle must fail closed on guard failure\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] makeRuntimeReadHandle: fail-closed on guard failure\n");
        }
    }

    // 5) ★ Phase 4B (v3.2.2 §16.10 T9): 3 関数の直 setScanThread を禁止する。
    {
        struct ScopeCheck
        {
            const std::string* source;
            std::string marker;
            const char* what;
        };

        const ScopeCheck checks[] = {
            { &threading, "AudioEngine::runCoordinatorPhase()", "runCoordinatorPhase" },
            { &threading, "AudioEngine::waitForDrain(int", "waitForDrain" },
            { &timer, "AudioEngine::timerCallback()", "timerCallback" },
        };

        for (const auto& c : checks)
        {
            const std::string body = bodyOfMarker (*c.source, c.marker);

            if (body.empty())
            {
                std::fprintf (stderr, "FAIL: T9 %s body not found\n", c.what);
                ++failures;
                continue;
            }

            const bool hasScope = body.find ("RetireScanThreadScope") != std::string::npos;
            const bool hasDirect = body.find ("setScanThread") != std::string::npos;

            if (! hasScope || hasDirect)
            {
                std::fprintf (stderr, "FAIL: T9 %s must use RetireScanThreadScope and no direct setScanThread\n", c.what);
                ++failures;
            }
            else
            {
                std::printf ("  [PASS] T9 %s: scope present, no direct setScanThread\n", c.what);
            }
        }
    }

    // 6) ★ Phase 4A (v3.2.2 §16.10 T79): RT 入口が文字列解決に到達しない。
    {
        const bool rcuUsesClaimId = rcuReader.find ("ReaderMeasureRegistry::claimId (") != std::string::npos
                                    && rcuReader.find ("ReaderMeasureRegistry::claim (") == std::string::npos;

        if (! rcuUsesClaimId)
        {
            std::fprintf (stderr, "FAIL: T79 RCUReader must use claimId only\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] T79 RCUReader: claimId only\n");
        }

        const std::string fromTagIdBody = bodyOfMarker (scopedReader, "static ScopedEpochReader fromTagId (");
        const bool fromTagIdClean = ! fromTagIdBody.empty()
                                    && fromTagIdBody.find ("resolve") == std::string::npos;

        if (! fromTagIdClean)
        {
            std::fprintf (stderr, "FAIL: T79 ScopedEpochReader::fromTagId must not resolve\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] T79 fromTagId: no string resolution\n");
        }

        const bool coreById = core.find ("acquireReadGuardById") != std::string::npos
                              && core.find ("acquireReadGuard(") == std::string::npos;

        if (! coreById)
        {
            std::fprintf (stderr, "FAIL: T79 EQProcessor.Core.cpp must use acquireReadGuardById only\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] T79 EQProcessor.Core.cpp: ID entry only\n");
        }

        const bool coeffById = coefficients.find ("acquireReadGuardById") != std::string::npos
                               && coefficients.find ("ScopedEpochReader readGuard (*m_epochDomain") == std::string::npos;

        if (! coeffById)
        {
            std::fprintf (stderr, "FAIL: T79 EQProcessor.Coefficients.cpp must use acquireReadGuardById\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] T79 EQProcessor.Coefficients.cpp: ID entry\n");
        }

        const bool headerHasBoth = eqHeader.find ("acquireReadGuardById") != std::string::npos
                                   && eqHeader.find ("ASSERT_NON_RT_THREAD()") != std::string::npos;

        if (! headerHasBoth)
        {
            std::fprintf (stderr, "FAIL: T79 EQProcessor.h must expose the ID entry and gate the string entry\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] T79 EQProcessor.h: ID entry + non-RT string gate\n");
        }
    }

    // 7) ★ Phase 4A (v3.2.2 §16.10 T82/T84): 退出順序と診断ゲートの撤廃。
    {
        const std::string exitBody = bodyOfMarker (domain, "void exitReader(int readerIndex) noexcept override");

        const std::size_t tagClear = exitBody.find ("tagOwnerThreadId");
        const std::size_t refClear = exitBody.find ("ownerTagRef.assign(0u)");
        const std::size_t inactive = exitBody.find ("slot.epoch, kInactiveEpoch");

        const bool orderOk = ! exitBody.empty()
                             && tagClear != std::string::npos
                             && refClear != std::string::npos
                             && inactive != std::string::npos
                             && tagClear < refClear
                             && refClear < inactive;

        if (! orderOk)
        {
            std::fprintf (stderr, "FAIL: T82 exitReader must clear tagOwnerThreadId then ownerTagRef before inactive\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] T82 exitReader: tag cleared before epoch inactive\n");
        }

        const std::string detailBody = bodyOfMarker (domain, "ReaderSlotDetail getReaderSlotDetail(int readerIndex) const noexcept override");
        const std::string stuckBody = bodyOfMarker (domain, "StuckReaderInfo detectStuckReaders(uint64_t stuckThreshold) const noexcept override");

        const bool detailOk = ! detailBody.empty()
                              && detailBody.find ("ownerThreadId != 0") == std::string::npos
                              && detailBody.find ("tagOwnerThreadId") != std::string::npos;

        const bool stuckOk = ! stuckBody.empty()
                             && stuckBody.find ("info.ownerThreadId != 0") == std::string::npos
                             && stuckBody.find ("tagOwnerThreadId") != std::string::npos;

        if (! detailOk || ! stuckOk)
        {
            std::fprintf (stderr, "FAIL: T84 diagnostics must not gate tag resolution on ownerThreadId\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] T84 diagnostics: no ownerThreadId gate\n");
        }
    }

    // 8) ★ P0-2 (C-02) / P0-3 (C-03): exchange が epoch 前進より先。
    //    この順序が崩れると「bump 後・exchange 前」に参加した Reader が旧ポインタを
    //    観測でき、retire entry の epoch がその Reader の epoch と一致して保護されない。
    {
        const std::string coordinatorHeader = readFile ("src/core/SnapshotCoordinator.h");
        const std::string coordinatorCpp = readFile ("src/core/SnapshotCoordinator.cpp");
        const std::string swapper = readFile ("src/SafeStateSwapper.h");

        const Check ordered[] = {
            exchangeBeforePublish (coordinatorHeader, "void switchImmediate(GlobalSnapshot* newSnap) noexcept",
                                   "exchangeCurrent(newSnap", "->publishEpoch("),
            exchangeBeforePublish (coordinatorHeader, "FinalizeRetireCounts retireCurrentAndTarget() noexcept",
                                   "exchangeCurrent(nullptr", "->publishEpoch("),
            exchangeBeforePublish (coordinatorCpp, "void SnapshotCoordinator::completeFade() noexcept",
                                   "exchangeCurrent(target", "->publishEpoch("),
            exchangeBeforePublish (coordinatorCpp, "void SnapshotCoordinator::startFade(GlobalSnapshot* target, int fadeSamples) noexcept",
                                   "exchangeTarget(target", "->publishEpoch("),
            exchangeBeforePublish (swapper, "void swap(ConvolverState* newState) noexcept",
                                   "exchangeAtomic(activeState", "fetchAddAtomic(globalEpoch"),
        };

        for (const Check& c : ordered)
        {
            if (! c.ok)
            {
                std::fprintf (stderr, "FAIL: %s\n", c.detail.c_str());
                ++failures;
            }
            else
            {
                std::printf ("  [PASS] %s\n", c.detail.c_str());
            }
        }
    }

    // 9) ★ P0-1 (C-08): StereoConvolver::init は入口で IR の所有権を取り、
    //    LoadPipeline は成功時 release をしない（失敗時の二重解放の除去）。
    {
        const std::string convHeader = readFile ("src/ConvolverProcessor.h");
        const std::string loadPipeline = readFile ("src/convolver/ConvolverProcessor.LoadPipeline.cpp");

        const std::string pipelineBody =
            bodyOfMarker (loadPipeline, "void ConvolverProcessor::finalizeNUCEngineOnMessageThread(");
        const bool releasesBeforeInit = pipelineBody.find ("irL.release()") != std::string::npos
                                        && pipelineBody.find ("irR.release()") != std::string::npos
                                        && pipelineBody.find ("irL.release()") < pipelineBody.find ("->init(irLRaw")
                                        && pipelineBody.find ("irL.get()") == std::string::npos;
        if (! releasesBeforeInit)
        {
            std::fprintf (stderr, "FAIL: C-08 LoadPipeline must release IR ownership before init (no .get())\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-08 LoadPipeline: ownership transferred before init\n");
        }

        const bool committedCheck = convHeader.find ("areFftDescriptorsCommitted()") != std::string::npos;
        if (! committedCheck)
        {
            std::fprintf (stderr, "FAIL: C-08 init must verify FFT descriptors before commit\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-08 init: descriptor commit verified\n");
        }

        // ★ C-08 残存課題: descriptor 未 commit / init 失敗の両経路で、所有権を
        //   専用破棄処理（destroyStereoConvolver）へ明示的に移す。unique_ptr の
        //   通常デストラクタは内部リソースを解放しない。
        const bool uncommittedCleanup =
            pipelineBody.find ("StereoConvolver::destroyStereoConvolver(newConv.release())") != std::string::npos;
        const std::size_t uncommittedPos = pipelineBody.find ("descriptors not committed");
        const std::size_t firstDestroyPos = pipelineBody.find ("destroyStereoConvolver(newConv.release())");
        const bool destroysOnBothPaths =
            uncommittedCleanup
            && pipelineBody.find ("destroyStereoConvolver(newConv.release())", firstDestroyPos + 1) != std::string::npos;
        if (! destroysOnBothPaths || uncommittedPos == std::string::npos)
        {
            std::fprintf (stderr, "FAIL: C-08 uncommitted-descriptor and init-failure paths must use destroyStereoConvolver\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-08 cleanup: uncommitted and failed engines use the dedicated destroy path\n");
        }
    }

    // 10) ★ P0-7 (C-09): cachedLatency の Writer は即時 delete せず、Reader は guard を持つ。
    {
        const std::string stateUi = readFile ("src/convolver/ConvolverProcessor.StateAndUI.cpp");
        const std::string header = readFile ("src/ConvolverProcessor.h");

        const std::string updateBody =
            bodyOfMarker (stateUi, "void ConvolverProcessor::updateLatencyCache() noexcept");
        const bool noImmediateDelete = updateBody.find ("std::unique_ptr<LatencySnapshot> ownedOld") == std::string::npos
                                       && updateBody.find ("retireLatencySnapshot") != std::string::npos
                                       && updateBody.find ("current->totalLatencySamples == snap.totalLatencySamples")
                                              != std::string::npos;
        if (! noImmediateDelete)
        {
            std::fprintf (stderr, "FAIL: C-09 updateLatencyCache must defer the old snapshot\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-09 writer: deferred delete of the old snapshot\n");
        }

        const Check readers[] = {
            containsText (bodyOfMarker (stateUi, "int ConvolverProcessor::getLatencySamples() const"),
                          "LatencyReaderGuard", "C-09 getLatencySamples"),
            containsText (bodyOfMarker (stateUi, "int ConvolverProcessor::getTotalLatencySamples() const"),
                          "LatencyReaderGuard", "C-09 getTotalLatencySamples"),
            containsText (bodyOfMarker (stateUi, "void ConvolverProcessor::requestHostDisplayUpdate()"),
                          "LatencyReaderGuard", "C-09 requestHostDisplayUpdate"),
            // ★ C-09 追加残存課題: callback は owner を capture しない。
            //   値は登録前に guard 内で取得し、owner へは shared state の lease 越しに触る。
            { bodyOfMarker (stateUi, "void ConvolverProcessor::requestHostDisplayUpdate()").find ("callAsync([state]")
                  != std::string::npos, "C-09 callAsync captures the shared state, not the owner" },
            { bodyOfMarker (stateUi, "void ConvolverProcessor::requestHostDisplayUpdate()").find ("WeakReference")
                  == std::string::npos, "C-09 requestHostDisplayUpdate must not use WeakReference" },
            { bodyOfMarker (stateUi, "void ConvolverProcessor::requestHostDisplayUpdate()").find ("consumeIfAttached")
                  != std::string::npos, "C-09 callback runs only under the owner lease" },
        };
        for (const Check& c : readers)
        {
            if (! c.ok)
            {
                std::fprintf (stderr, "FAIL: %s\n", c.detail.c_str());
                ++failures;
            }
            else
            {
                std::printf ("  [PASS] %s\n", c.detail.c_str());
            }
        }

        const bool guardType = header.find ("struct LatencyReaderGuard") != std::string::npos
                               && header.find ("void retireLatencySnapshot(LatencySnapshot* snap) const noexcept")
                                      != std::string::npos;
        if (! guardType)
        {
            std::fprintf (stderr, "FAIL: C-09 header must declare LatencyReaderGuard and retireLatencySnapshot\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-09 header: guard + deferred retire declared\n");
        }
    }

    // 11) ★ P0-4 (H-03) 再設計: フェンス位置の契約。
    //     Reader: 参加表明（depth CAS）→ seq_cst フェンス → 保護対象 load。
    //     Reclaimer: epoch の acquire load → seq_cst フェンス → スロット走査。
    //     この 2 対が揃わないと SB（store buffering）が C++ モデル上で許される。
    {
        const std::string swapper = readFile ("src/SafeStateSwapper.h");

        const std::string enterBody =
            bodyOfMarker (domain, "void enterReader(int readerIndex) noexcept override");
        const std::size_t casPos = enterBody.find ("compareExchangeWeakAtomic(slot.depth");
        const std::size_t enterFence = enterBody.find ("std::atomic_thread_fence(std::memory_order_seq_cst)");
        const std::size_t admissionPos = enterBody.find ("exchangeAtomic(slot.admissionPending");
        const bool enterOk = ! enterBody.empty()
                             && casPos != std::string::npos
                             && enterFence != std::string::npos
                             && admissionPos != std::string::npos
                             && casPos < enterFence
                             && enterFence < admissionPos;
        if (! enterOk)
        {
            std::fprintf (stderr, "FAIL: H-03 EpochDomain::enterReader must fence AFTER the depth CAS\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] H-03 EpochDomain: participation CAS -> seq_cst fence -> load\n");
        }

        const std::string minBody =
            bodyOfMarker (domain, "uint64_t getMinReaderEpoch() const noexcept override");
        const std::size_t epochPos = minBody.find ("const uint64_t observedEpoch = currentEpoch();");
        const std::size_t minFence = minBody.find ("std::atomic_thread_fence(std::memory_order_seq_cst)");
        const std::size_t scanPos = minBody.find ("consumeAtomic(slot.depth");
        const bool minOk = ! minBody.empty()
                           && epochPos != std::string::npos
                           && minFence != std::string::npos
                           && scanPos != std::string::npos
                           && epochPos < minFence
                           && minFence < scanPos;
        if (! minOk)
        {
            std::fprintf (stderr, "FAIL: H-03 EpochDomain::getMinReaderEpoch must fence BEFORE the slot scan\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] H-03 EpochDomain: reclaimer epoch load -> seq_cst fence -> scan\n");
        }

        const std::string swapEnter =
            bodyOfMarker (swapper, "void enterReader(int readerIndex) const noexcept");
        const std::size_t storePos = swapEnter.find ("publishAtomic(readerEpochs[readerIndex]");
        const std::size_t swapFence = swapEnter.find ("std::atomic_thread_fence(std::memory_order_seq_cst)");
        if (storePos == std::string::npos || swapFence == std::string::npos || ! (storePos < swapFence))
        {
            std::fprintf (stderr, "FAIL: H-03 SafeStateSwapper::enterReader must fence after the epoch store\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] H-03 SafeStateSwapper: epoch store -> seq_cst fence\n");
        }

        const std::string swapMin =
            bodyOfMarker (swapper, "uint64_t getMinReaderEpoch() const noexcept");
        const std::size_t globalPos = swapMin.find ("observedGlobalEpoch = convo::consumeAtomic(globalEpoch");
        const std::size_t swapMinFence = swapMin.find ("std::atomic_thread_fence(std::memory_order_seq_cst)");
        const std::size_t slotScan = swapMin.find ("consumeAtomic(readerEpochs[i]");
        if (globalPos == std::string::npos || swapMinFence == std::string::npos
            || slotScan == std::string::npos || ! (globalPos < swapMinFence) || ! (swapMinFence < slotScan))
        {
            std::fprintf (stderr, "FAIL: H-03 SafeStateSwapper::getMinReaderEpoch must fence before the slot scan\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] H-03 SafeStateSwapper: reclaimer epoch load -> seq_cst fence -> scan\n");
        }
    }

    // 12) ★ P0-7 残存課題 (C-09): enqueue 失敗時の所有権保持と lost update 対策。
    {
        const std::string stateUi = readFile ("src/convolver/ConvolverProcessor.StateAndUI.cpp");
        const std::string lifecycle = readFile ("src/convolver/ConvolverProcessor.Lifecycle.cpp");

        const std::string retireBody =
            bodyOfMarker (stateUi, "void ConvolverProcessor::retireLatencySnapshot(LatencySnapshot* snap) const noexcept");
        const bool resultChecked = retireBody.find ("enqueueDeferredDeleteNonRtWithResult") != std::string::npos
                                   && retireBody.find ("RetireEnqueueResult::Shutdown") != std::string::npos
                                   && retireBody.find ("RetireEnqueueResult::QueueFull") != std::string::npos
                                   && retireBody.find ("latencyRetireLane_.offer") != std::string::npos
                                   && retireBody.find ("(void) provider->enqueueDeferredDeleteNonRt(") == std::string::npos;
        if (! resultChecked)
        {
            std::fprintf (stderr, "FAIL: C-09 retireLatencySnapshot must check the enqueue result and retain ownership\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-09 retire: result checked, failed pointers retained\n");
        }

        const std::string updateBody =
            bodyOfMarker (stateUi, "void ConvolverProcessor::updateLatencyCache() noexcept");
        const bool coalesceGuarded = updateBody.find ("LatencyCacheWriterGuard") != std::string::npos
                                     && updateBody.find ("LatencyReaderGuard") != std::string::npos
                                     && updateBody.find ("new (std::nothrow) LatencySnapshot") != std::string::npos;
        if (! coalesceGuarded)
        {
            std::fprintf (stderr, "FAIL: C-09 coalescing read must be serialized + reader guarded; allocation must not throw\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-09 update: writer serialization + reader guard + nothrow allocation\n");
        }

        const std::string requestBody =
            bodyOfMarker (stateUi, "void ConvolverProcessor::requestHostDisplayUpdate()");
        const std::size_t asyncPos = requestBody.find ("callAsync([state]");
        const std::string lambdaText = asyncPos == std::string::npos
                                           ? std::string()
                                           : requestBody.substr (asyncPos);
        // ★ 実装は state の lease 内で notifier を受け取り、`notifier.complete()` を呼ぶ。
        const bool notifierOk = requestBody.find ("latencyUiState_") != std::string::npos
                                && requestBody.find ("notifier().request") != std::string::npos
                                && requestBody.find ("notifier.complete()") != std::string::npos;
        const bool lambdaSafe = lambdaText.find ("cachedLatency") == std::string::npos
                                && lambdaText.find ("enterGlobalReader") == std::string::npos
                                && lambdaText.find ("getRcuProvider") == std::string::npos;
        if (! notifierOk || ! lambdaSafe)
        {
            std::fprintf (stderr, "FAIL: C-09 requestHostDisplayUpdate must use the notifier and must not re-enter the engine in the lambda\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-09 notify: state machine owns the latest value; lambda is engine-free\n");
        }

        // ★ C-09 追加残存課題: owner の寿命は WeakReference ではなく明示 lease。
        //   attach は ctor、detach は dtor の先頭（callback の完了を待つ）に置く。
        const std::string ctorBody = bodyOfMarker (lifecycle, "ConvolverProcessor::ConvolverProcessor()");
        const bool attachOk = ctorBody.find ("latencyUiState_->attachOwner(this)") != std::string::npos;
        const std::string leaseHeader = readFile ("src/core/LatencyDisplayNotifier.h");
        const std::string dtorBodyForLease = bodyOfMarker (lifecycle, "ConvolverProcessor::~ConvolverProcessor()");
        const bool detachOk = dtorBodyForLease.find ("latencyUiState_->detachOwner()") != std::string::npos
                              && leaseHeader.find ("detachOwner()") != std::string::npos
                              && leaseHeader.find ("consumeIfAttached") != std::string::npos
                              && leaseHeader.find ("std::mutex") != std::string::npos;
        if (! attachOk || ! detachOk)
        {
            std::fprintf (stderr, "FAIL: C-09 owner lease must attach in ctor and detach (quiesce callbacks) in dtor\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-09 lease: ctor attaches, dtor detaches and quiesces callbacks\n");
        }

        // ★ C-09 (2026-12-04): WeakReference<ConvolverProcessor> の全廃と owner lease の配線。
        //   juce::WeakReference はスレッドセーフではなく、get()/clear() の並行で UAF に
        //   なり得る。callback の owner アクセスは OwnerLease の withOwner() に限定し、
        //   デストラクタは stopUpgradeThread() より前に detach() して in-flight を待つ。
        const std::string ownerLeaseHeader = readFile ("src/core/OwnerLease.h");
        const bool ownerLeaseShape =
            ownerLeaseHeader.find ("class OwnerLease") != std::string::npos
            && ownerLeaseHeader.find ("void detach()") != std::string::npos
            && ownerLeaseHeader.find ("bool withOwner") != std::string::npos
            && ownerLeaseHeader.find ("inFlight_") != std::string::npos
            && ownerLeaseHeader.find ("std::condition_variable") != std::string::npos;

        const std::string convolverHeader = readFile ("src/ConvolverProcessor.h");
        const bool headerWired =
            convolverHeader.find ("convo::OwnerLease<ConvolverProcessor>") != std::string::npos
            && convolverHeader.find ("ownerLease_") != std::string::npos
            && convolverHeader.find ("JUCE_DECLARE_WEAK_REFERENCEABLE(ConvolverProcessor)") == std::string::npos;

        const std::string dtorBodyForOwner =
            bodyOfMarker (lifecycle, "ConvolverProcessor::~ConvolverProcessor()");
        const std::size_t detachPos = dtorBodyForOwner.find ("ownerLease_->detach()");
        const std::size_t stopUpgradePos = dtorBodyForOwner.find ("stopUpgradeThread()");
        const bool dtorOrder =
            detachPos != std::string::npos && stopUpgradePos != std::string::npos
            && detachPos < stopUpgradePos;

        const std::string loadPipeline = readFile ("src/convolver/ConvolverProcessor.LoadPipeline.cpp");
        const std::string rebuild = readFile ("src/convolver/ConvolverProcessor.Rebuild.cpp");
        const std::string loaderThread = readFile ("src/convolver/ConvolverProcessor.LoaderThread.cpp");
        const std::string loaderInline = readFile ("src/convolver/ConvolverProcessor.LoaderThreadInline.h");
        const std::string upgrade = readFile ("src/ProgressiveUpgradeThread.cpp");
        const bool noWeakLeft =
            loadPipeline.find ("juce::WeakReference<ConvolverProcessor>") == std::string::npos
            && rebuild.find ("juce::WeakReference<ConvolverProcessor>") == std::string::npos
            && loaderThread.find ("juce::WeakReference<ConvolverProcessor>") == std::string::npos
            && loaderInline.find ("juce::WeakReference<ConvolverProcessor>") == std::string::npos
            && upgrade.find ("juce::WeakReference<ConvolverProcessor>") == std::string::npos
            && convolverHeader.find ("juce::WeakReference<ConvolverProcessor>") == std::string::npos;

        const bool callbacksWired =
            loadPipeline.find ("withOwner") != std::string::npos
            && rebuild.find ("withOwner") != std::string::npos
            && loaderThread.find ("withOwner") != std::string::npos
            && upgrade.find ("withOwner") != std::string::npos;

        if (! ownerLeaseShape || ! headerWired || ! dtorOrder || ! noWeakLeft || ! callbacksWired)
        {
            std::fprintf (stderr,
                          "FAIL: C-09 owner lease wiring (shape=%d header=%d order=%d noWeak=%d callbacks=%d)\n",
                          ownerLeaseShape ? 1 : 0, headerWired ? 1 : 0, dtorOrder ? 1 : 0,
                          noWeakLeft ? 1 : 0, callbacksWired ? 1 : 0);
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-09 owner lease: no juce::WeakReference remains; dtor detaches before thread stop\n");
        }

        // ★ C-09 (2026-12-04): 別 owner（AudioEngine / NoiseShaperLearner）も同じ方式で
        //   WeakReference を全廃する。AudioEngine は setStateInformation / adaptive bank 通知、
        //   NoiseShaperLearner は保存 thread pool ジョブ / 学習結果通知で使っていた。
        const std::string audioEngineHeader = readFile ("src/audioengine/AudioEngine.h");
        const std::string audioEngineCtorDtor = readFile ("src/audioengine/AudioEngine.CtorDtor.cpp");
        const std::string audioEngineProcessor = readFile ("src/audioengine/AudioEngineProcessor.cpp");
        const std::string audioEngineLearning = readFile ("src/audioengine/AudioEngine.Learning.cpp");
        const std::string learnerHeader = readFile ("src/NoiseShaperLearner.h");
        const std::string learnerCpp = readFile ("src/NoiseShaperLearner.cpp");

        const bool otherOwnersWired =
            audioEngineHeader.find ("convo::OwnerLease<AudioEngine>") != std::string::npos
            && audioEngineHeader.find ("JUCE_DECLARE_WEAK_REFERENCEABLE(AudioEngine)") == std::string::npos
            && audioEngineProcessor.find ("juce::WeakReference<AudioEngine>") == std::string::npos
            && audioEngineLearning.find ("juce::WeakReference<AudioEngine>") == std::string::npos
            && learnerHeader.find ("convo::OwnerLease<NoiseShaperLearner>") != std::string::npos
            && learnerHeader.find ("JUCE_DECLARE_WEAK_REFERENCEABLE(NoiseShaperLearner)") == std::string::npos
            && learnerCpp.find ("juce::WeakReference<NoiseShaperLearner>") == std::string::npos;

        const std::string audioDtor =
            bodyOfMarker (audioEngineCtorDtor, "AudioEngine::~AudioEngine()");
        const std::string learnerDtor =
            bodyOfMarker (learnerCpp, "NoiseShaperLearner::~NoiseShaperLearner()");
        const bool otherDetachOrder =
            audioDtor.find ("ownerLease_->detach()") != std::string::npos
            && learnerDtor.find ("ownerLease_->detach()") != std::string::npos;

        if (! otherOwnersWired || ! otherDetachOrder)
        {
            std::fprintf (stderr,
                          "FAIL: C-09 other-owner lease (wired=%d detach=%d)\n",
                          otherOwnersWired ? 1 : 0, otherDetachOrder ? 1 : 0);
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-09 other owners: AudioEngine / NoiseShaperLearner WeakReference removed\n");
        }

        const std::string dtorBody = bodyOfMarker (lifecycle, "ConvolverProcessor::~ConvolverProcessor()");
        const bool dtorOk = dtorBody.find ("latencyRetireLane_.releaseAll") != std::string::npos;
        if (! dtorOk)
        {
            std::fprintf (stderr, "FAIL: C-09 dtor must release retained snapshots without the engine\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-09 dtor: retained snapshots terminated without engine dependency\n");
        }

        // ★ 残存課題: 内容不変で updateLatencyCache が早期 return しても、
        //   refreshLatency が flush を先に呼ぶので保持分の再試行は行われる。
        const std::string runtime = readFile ("src/convolver/ConvolverProcessor.Runtime.cpp");
        const std::string refreshBody = bodyOfMarker (runtime, "void ConvolverProcessor::refreshLatency()");
        const std::size_t flushPos = refreshBody.find ("flushRetainedLatencySnapshots()");
        const std::size_t updatePos = refreshBody.find ("updateLatencyCache()");
        const bool flushOk = refreshBody.find ("flushRetainedLatencySnapshots") != std::string::npos
                             && updatePos != std::string::npos
                             && flushPos != std::string::npos
                             && flushPos < updatePos;
        if (! flushOk)
        {
            std::fprintf (stderr, "FAIL: C-09 refreshLatency must retry retained snapshots before the update\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-09 refresh: retained snapshots retried before the coalescing read\n");
        }

        const std::string header = readFile ("src/ConvolverProcessor.h");
        // ★ shared_ptr の閉じ括弧が `LatencyUiState<...>` とメンバ名の間に入るため、
        //   型名とメンバ名を別々に検査する。
        const bool headerOk = header.find ("RetainedRetireLane<LatencySnapshot> latencyRetireLane_") != std::string::npos
                              && header.find ("LatencyUiState<ConvolverProcessor>") != std::string::npos
                              && header.find ("latencyUiState_") != std::string::npos
                              && header.find ("std::atomic<bool> latencyCacheWriterBusy_") != std::string::npos;
        if (! headerOk)
        {
            std::fprintf (stderr, "FAIL: C-09 header must declare the retire lane, the leased notifier and writer serialization\n");
            ++failures;
        }
        else
        {
            std::printf ("  [PASS] C-09 header: lane + notifier + writer guard declared\n");
        }
    }

    if (failures != 0)
    {
        std::fprintf (stderr, "ScopedEpochReaderStructuralTests: %d violation(s)\n", failures);
        return 1;
    }

    std::printf ("ScopedEpochReaderStructuralTests: PASS (reader-safety contract enforced)\n");
    return 0;
}
