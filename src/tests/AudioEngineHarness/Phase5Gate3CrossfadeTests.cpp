// Phase5Gate3CrossfadeTests.cpp - Phase 5 Gate 3: crossfade completion authority + pending retire.
//
// Target defect (Gate 3, 0xC0000005):
//   The Timer treated the DSP crossfade as completed when the GlobalSnapshot fade
//   (SnapshotCoordinator) completed, and an unconditional fallback retired the fading
//   DSP whenever the snapshot was not fading. The published World still referenced that
//   DSP (engine.fading), so the CoordinatorLoop dereferenced freed memory.
//
// Contract fixed here (deterministic, no timing):
//   P1. Completion is a generation-tagged AudioThread ack only. Time is not a completion.
//   P2. A safe abort needs both a watchdog request and an AudioThread ack.
//   P3. PendingDSPRetireRegistry: fixed capacity, coalesce by identity, full = reject.
//   P4. Structural: single producer to completedFadeQueue_, double path acks,
//       no snapshot-fade-based DSP retirement, claim failure never retires immediately.
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#include "audioengine/CrossfadeRuntime.h"
#include "audioengine/AudioEngine.h"
#include "audioengine/RuntimeBuilder.h"
#include "AudioEngineHarness.h"
#include "DeferredPublicationTestAccess.h"

#include <chrono>
#include <functional>
#include <thread>
#include <atomic>

namespace {

const char* productionSourceRoot()
{
    const char* root = std::getenv("CONVOPEQ_SOURCE_ROOT");
    return (root != nullptr && root[0] != '\0') ? root : nullptr;
}

bool readProductionSource(const char* relativePath, std::string& out)
{
    const char* root = productionSourceRoot();
    if (root == nullptr)
    {
        std::fprintf(stderr, "Phase5Gate3: CONVOPEQ_SOURCE_ROOT is not set\n");
        return false;
    }

    const std::string path = std::string(root) + "/" + relativePath;
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open())
    {
        std::fprintf(stderr, "Phase5Gate3: cannot open %s\n", path.c_str());
        return false;
    }

    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return !out.empty();
}

std::size_t countOccurrences(const std::string& haystack, const std::string& needle)
{
    if (needle.empty())
        return 0;

    std::size_t count = 0;
    std::size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos)
    {
        ++count;
        pos += needle.size();
    }
    return count;
}

bool checkP1CompletionAuthority()
{
    convo::isr::CrossfadeRuntime rt;

    if (rt.isPending() || rt.isCompletionAcknowledgedFor(1))
    {
        std::fprintf(stderr, "P1: fresh runtime must be idle and unacknowledged\n");
        return false;
    }

    const auto generation = rt.start(0.03, 48000.0);
    if (generation == 0 || ! rt.isPending())
    {
        std::fprintf(stderr, "P1: start must return a generation and set pending\n");
        return false;
    }

    if (rt.isCompletionAcknowledgedFor(generation))
    {
        std::fprintf(stderr, "P1: start alone must not acknowledge completion\n");
        return false;
    }

    rt.notifyRampComplete(generation);
    if (! rt.isCompletionAcknowledgedFor(generation))
    {
        std::fprintf(stderr, "P1: ramp ack must complete its own generation\n");
        return false;
    }
    if (rt.isCompletionAcknowledgedFor(generation + 1))
    {
        std::fprintf(stderr, "P1: stale generation must not be acknowledged\n");
        return false;
    }

    rt.complete();
    if (rt.isPending() || rt.isCompletionAcknowledgedFor(generation))
    {
        std::fprintf(stderr, "P1: complete must clear pending and the ack\n");
        return false;
    }

    const auto next = rt.start(0.03, 48000.0);
    if (next == generation)
    {
        std::fprintf(stderr, "P1: generation must advance on a new crossfade\n");
        return false;
    }
    if (rt.isCompletionAcknowledgedFor(next))
    {
        std::fprintf(stderr, "P1: previous ack must not carry over\n");
        return false;
    }

    return true;
}

bool checkP2SafeAbort()
{
    convo::isr::CrossfadeRuntime rt;
    const auto generation = rt.start(0.03, 48000.0);

    // Time (age) alone is never completion.
    if (rt.isCompletionAcknowledgedFor(generation))
    {
        std::fprintf(stderr, "P2: no ack expected before abort\n");
        return false;
    }

    rt.requestAbort(generation);
    if (! rt.isAbortRequestedFor(generation))
    {
        std::fprintf(stderr, "P2: abort request not observed\n");
        return false;
    }
    if (rt.isCompletionAcknowledgedFor(generation))
    {
        std::fprintf(stderr, "P2: request without ack must not complete\n");
        return false;
    }

    rt.acknowledgeAbort(generation);
    if (! rt.isCompletionAcknowledgedFor(generation))
    {
        std::fprintf(stderr, "P2: abort ack must complete the requested generation\n");
        return false;
    }

    // An abort ack without a request is not a completion (defensive).
    convo::isr::CrossfadeRuntime rt2;
    const auto g2 = rt2.start(0.03, 48000.0);
    rt2.acknowledgeAbort(g2);
    if (rt2.isCompletionAcknowledgedFor(g2))
    {
        std::fprintf(stderr, "P2: unrequested abort ack must not complete\n");
        return false;
    }

    // A request for another generation must not complete this one.
    convo::isr::CrossfadeRuntime rt3;
    const auto g3 = rt3.start(0.03, 48000.0);
    rt3.requestAbort(g3 + 7);
    rt3.acknowledgeAbort(g3 + 7);
    if (rt3.isCompletionAcknowledgedFor(g3))
    {
        std::fprintf(stderr, "P2: foreign generation must not complete this crossfade\n");
        return false;
    }

    return true;
}

bool checkP3PendingDspRetireRegistry()
{
    AudioEngine::PendingDSPRetireRegistry registry;

    auto* a = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x1000));
    auto* b = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x2000));
    auto* c = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x3000));
    auto* d = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x4000));
    auto* e = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x5000));
    auto* f = reinterpret_cast<AudioEngine::DSPCore*>(static_cast<std::uintptr_t>(0x6000));

    if (registry.tryRegister(nullptr, {}, 0, 0, 0) || registry.pendingCount() != 0)
    {
        std::fprintf(stderr, "P3: null DSP must be rejected\n");
        return false;
    }

    if (! registry.tryRegister(a, { 1, 10 }, 3, 77, 0) || registry.pendingCount() != 1)
    {
        std::fprintf(stderr, "P3: first registration failed\n");
        return false;
    }

    // Same individual (same pointer, different handle) coalesces.
    if (! registry.tryRegister(a, { 2, 20 }, 4, 0, 9) || registry.pendingCount() != 1)
    {
        std::fprintf(stderr, "P3: duplicate must coalesce\n");
        return false;
    }
    if (registry.atForTest(0).requiredSequence != 9)
    {
        std::fprintf(stderr, "P3: coalesce must keep the max required sequence\n");
        return false;
    }

    // Same handle, different pointer also coalesces.
    if (! registry.tryRegister(b, { 1, 10 }, 0, 0, 0) || registry.pendingCount() != 1)
    {
        std::fprintf(stderr, "P3: same handle must coalesce\n");
        return false;
    }

    if (! registry.tryRegister(c, { 3, 30 }, 0, 0, 0)
        || ! registry.tryRegister(d, { 4, 40 }, 0, 0, 0)
        || ! registry.tryRegister(e, { 5, 50 }, 0, 0, 0)
        || registry.pendingCount() != 4)
    {
        std::fprintf(stderr, "P3: capacity 4 not reached\n");
        return false;
    }

    if (registry.tryRegister(f, { 6, 60 }, 0, 0, 0))
    {
        std::fprintf(stderr, "P3: full registry must reject\n");
        return false;
    }

    const auto counters = registry.counters();
    if (counters.inserted != 4 || counters.coalesced != 2 || counters.rejectedFull != 1)
    {
        std::fprintf(stderr, "P3: counters inserted=%llu coalesced=%llu rejectedFull=%llu\n",
                     static_cast<unsigned long long>(counters.inserted),
                     static_cast<unsigned long long>(counters.coalesced),
                     static_cast<unsigned long long>(counters.rejectedFull));
        return false;
    }

    return true;
}

bool checkP4StructuralContracts()
{
    std::string timerSrc;
    std::string blockFloat;
    std::string blockDouble;
    std::string runtime;
    std::string transition;
    std::string engineHeader;

    if (! readProductionSource("src/audioengine/AudioEngine.Timer.cpp", timerSrc)
        || ! readProductionSource("src/audioengine/AudioEngine.Processing.AudioBlock.cpp", blockFloat)
        || ! readProductionSource("src/audioengine/AudioEngine.Processing.BlockDouble.cpp", blockDouble)
        || ! readProductionSource("src/audioengine/CrossfadeRuntime.h", runtime)
        || ! readProductionSource("src/audioengine/DSPTransition.h", transition)
        || ! readProductionSource("src/audioengine/AudioEngine.h", engineHeader))
        return false;

    // The World must carry the crossfade intent from its own transition (SmoothOnly),
    // not inherit the previous World's flag. Otherwise an IR rebuild World that carries
    // a fading DSP never arms the ramp.
    if (engineHeader.find("const bool crossfadePending = (policy == convo::TransitionPolicy::SmoothOnly)") == std::string::npos)
    {
        std::fprintf(stderr, "P4: builder must derive the crossfade intent from the transition\n");
        return false;
    }

    // Single producer: exactly one push into completedFadeQueue_.
    if (countOccurrences(runtime, "completedFadeQueue_.push") != 1)
    {
        std::fprintf(stderr, "P4: completedFadeQueue_ must have exactly one producer\n");
        return false;
    }

    // Timer is not a producer and does not use the snapshot fade as the DSP authority.
    if (timerSrc.find("notifyFadeComplete") != std::string::npos)
    {
        std::fprintf(stderr, "P4: Timer must not push fade completion\n");
        return false;
    }
    if (timerSrc.find("if (!m_coordinator.isFading())") != std::string::npos)
    {
        std::fprintf(stderr, "P4: snapshot fade fallback must be gone\n");
        return false;
    }
    if (timerSrc.find("pollDspCrossfadeCompletionNonRt(view);") == std::string::npos)
    {
        std::fprintf(stderr, "P4: Timer must poll the DSP crossfade completion\n");
        return false;
    }

    // Both processing paths emit the generation-tagged ack.
    if (blockFloat.find("notifyRampComplete(dspCrossfadeGenerationAtArm_RT)") == std::string::npos)
    {
        std::fprintf(stderr, "P4: float path must ack with the arm generation\n");
        return false;
    }
    if (blockDouble.find("notifyRampComplete(dspCrossfadeGenerationAtArm_RT)") == std::string::npos)
    {
        std::fprintf(stderr, "P4: double path must ack with the arm generation\n");
        return false;
    }

    // Claim failure must not retire while the published World may reference the DSP.
    const auto claimPos = transition.find("if (!claimed)");
    if (claimPos == std::string::npos)
    {
        std::fprintf(stderr, "P4: claim failure branch missing\n");
        return false;
    }
    const auto branchEnd = transition.find("} else {", claimPos);
    if (branchEnd == std::string::npos || branchEnd <= claimPos)
    {
        std::fprintf(stderr, "P4: claim failure branch end missing\n");
        return false;
    }
    const std::string claimBranch = transition.substr(claimPos, branchEnd - claimPos);
    if (claimBranch.find("lifetime.retire") != std::string::npos)
    {
        std::fprintf(stderr, "P4: claim failure must not retire immediately\n");
        return false;
    }
    if (claimBranch.find("notePendingDspRetireNonRt") == std::string::npos)
    {
        std::fprintf(stderr, "P4: claim failure must register a pending retire\n");
        return false;
    }

    return true;
}


//==============================================================================
// ★ Phase 5 IRFix-R (2026-11-28): completion → idle World publish → deferred wake
//   Harness には message loop が無く JUCE Timer が発火しないため、Timer の該当区間を
//   production 関数のまま 1 tick ずつ駆動する（DeferredPublicationTestAccess）。
//==============================================================================

bool irfixrWaitUntil(double timeoutSec, const std::function<bool()>& pred)
{
    const auto deadline = std::chrono::steady_clock::now()
                        + std::chrono::duration<double>(timeoutSec);
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (pred())
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return pred();
}

bool irfixrDriveTicksUntil(AudioEngine& e, double timeoutSec, const std::function<bool()>& pred)
{
    const auto deadline = std::chrono::steady_clock::now()
                        + std::chrono::duration<double>(timeoutSec);
    while (std::chrono::steady_clock::now() < deadline)
    {
        DeferredPublicationTestAccess::driveDspCrossfadeTick(e);
        if (pred())
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    DeferredPublicationTestAccess::driveDspCrossfadeTick(e);
    return pred();
}

// ★ P0-A/案C: full Timer tick（timerCallback）を駆動する。
//   SequenceStale discard の再評価通知は Message Thread（timerCallback / AsyncUpdater）で
//   消費されるため、この tick を回さないと再投入が起きない。
bool irfixrDriveFullTicksUntil(AudioEngine& e, double timeoutSec, const std::function<bool()>& pred)
{
    const auto deadline = std::chrono::steady_clock::now()
                        + std::chrono::duration<double>(timeoutSec);
    while (std::chrono::steady_clock::now() < deadline)
    {
        DeferredPublicationTestAccess::driveFullTimerTick(e);
        if (pred())
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    DeferredPublicationTestAccess::driveFullTimerTick(e);
    return pred();
}

// ★ P0 診断: 失敗時にどの段で止まったかを切り分ける（観測のみ・判定には使わない）。
// ★ P0 診断（hash）: UI / World projection / World の current DSP の structuralHash を並べる。
void p0DiagHashes(const char* tag, AudioEngine& e, std::uint64_t expectedUiHash) noexcept
{
    const auto* w = e.observePublishedWorld();
    const std::uint64_t uiHash = e.getConvolverProcessor().getStructuralHash();
    const std::uint64_t projHash = (w != nullptr) ? w->dspProjection.structuralHash : 0;
    const std::uint64_t curHash = (w != nullptr && w->engine.current != nullptr)
        ? static_cast<AudioEngine::DSPCore*>(w->engine.current)->convolverRt().getStructuralHash()
        : 0;
    const std::uint64_t fadeHash = (w != nullptr && w->engine.fading != nullptr)
        ? static_cast<AudioEngine::DSPCore*>(w->engine.fading)->convolverRt().getStructuralHash()
        : 0;
    std::fprintf(stderr,
                 "[P0-HASH] %s ui=%s expected=%s proj=%s current=%s fading=%s "
                 "uuid(topology/current/fading)=%llu/%llu/%llu ptr(cur/fade)=%p/%p\n",
                 tag,
                 juce::String::toHexString(static_cast<juce::int64>(uiHash)).toRawUTF8(),
                 juce::String::toHexString(static_cast<juce::int64>(expectedUiHash)).toRawUTF8(),
                 juce::String::toHexString(static_cast<juce::int64>(projHash)).toRawUTF8(),
                 juce::String::toHexString(static_cast<juce::int64>(curHash)).toRawUTF8(),
                 juce::String::toHexString(static_cast<juce::int64>(fadeHash)).toRawUTF8(),
                 static_cast<unsigned long long>(w != nullptr ? w->topology.runtimeUuid : 0),
                 static_cast<unsigned long long>(w != nullptr && w->engine.current != nullptr
                                                 ? static_cast<AudioEngine::DSPCore*>(w->engine.current)->runtimeUuid : 0),
                 static_cast<unsigned long long>(w != nullptr && w->engine.fading != nullptr
                                                 ? static_cast<AudioEngine::DSPCore*>(w->engine.fading)->runtimeUuid : 0),
                 static_cast<const void*>(w != nullptr ? w->engine.current : nullptr),
                 static_cast<const void*>(w != nullptr ? w->engine.fading : nullptr));
}

// ★ P0 診断（committed）: UI / committed projection / 再評価回数。
void p0DiagCommitted(const char* tag, AudioEngine& e) noexcept
{
    const auto tm = e.dspCrossfadeTelemetry();
    std::fprintf(stderr,
                 "[P0-COMMIT] %s ui=%s committed=%s committedIr=%d gen=%d reeval=%llu notice=%llu\n",
                 tag,
                 juce::String::toHexString(static_cast<juce::int64>(e.getConvolverProcessor().getStructuralHash())).toRawUTF8(),
                 juce::String::toHexString(static_cast<juce::int64>(
                     DeferredPublicationTestAccess::committedConvolverStructuralHash(e))).toRawUTF8(),
                 DeferredPublicationTestAccess::committedConvolverHasIr(e) ? 1 : 0,
                 DeferredPublicationTestAccess::rebuildGeneration(e),
                 static_cast<unsigned long long>(tm.deferredSequenceStaleReeval),
                 static_cast<unsigned long long>(tm.deferredSequenceStaleNotice));
}

void p0Diag(const char* tag, AudioEngine& e) noexcept
{
    const auto t = e.dspCrossfadeTelemetry();
    const auto* w = e.observePublishedWorld();
    std::fprintf(stderr,
                 "[P0-DIAG] %s completed=%llu idlePub=%llu wake=%llu stale=%llu deferredActive=%llu "
                 "pendingDspRetire=%zu hasDeferred=%d worldSeq=%lld committedSeq=%lld\n",
                 tag,
                 static_cast<unsigned long long>(t.dspCrossfadeCompleted),
                 static_cast<unsigned long long>(t.idlePublishOnCompletion),
                 static_cast<unsigned long long>(t.deferredWakeAfterIdlePublish),
                 static_cast<unsigned long long>(t.staleDiscard),
                 static_cast<unsigned long long>(t.deferredFadingActive),
                 e.pendingDspRetireCountForTest(),
                 DeferredPublicationTestAccess::orchestrator(e).hasDeferredRequest() ? 1 : 0,
                 static_cast<long long>(w != nullptr ? w->publication.sequenceId : 0),
                 static_cast<long long>(e.getLastCommittedPublicationSequence()));
}

bool irfixrLoadIRAndStartCrossfade(AudioEngineHarness& h,
                                   AudioEngine& e,
                                   convo::isr::PublicationSequenceId& fadingWorldSeqOut,
                                   std::uint64_t& fadingUuidOut)
{
    const char* root = productionSourceRoot();
    if (root == nullptr)
    {
        std::fprintf(stderr, "IRFix-R: CONVOPEQ_SOURCE_ROOT is not set\n");
        return false;
    }

    const std::string irPath = std::string(root) + "/sampledata/impulse.wav";
    if (! irfixrWaitUntil(20.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->publication.sequenceId >= 2
                && w->topology.fadingRuntimeUuid == 0;
        }))
    {
        std::fprintf(stderr, "IRFix-R: startup rebuild did not settle\n");
        return false;
    }

    e.requestConvolverPreset(juce::File(irPath));
    if (! irfixrWaitUntil(30.0, [&] {
            auto& conv = e.getConvolverProcessor();
            return conv.isIRLoaded() && conv.isIRFinalized();
        }))
    {
        std::fprintf(stderr, "IRFix-R: IR load/finalize did not complete\n");
        return false;
    }

    e.requestRebuild(convo::RebuildKind::Structural);

    if (! irfixrDriveTicksUntil(e, 30.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->topology.fadingRuntimeUuid != 0;
        }))
    {
        std::fprintf(stderr, "IRFix-R: DSP crossfade did not start\n");
        return false;
    }

    const auto* w = e.observePublishedWorld();
    fadingWorldSeqOut = (w != nullptr) ? w->publication.sequenceId : 0;
    fadingUuidOut = (w != nullptr) ? w->topology.fadingRuntimeUuid : 0;
    return fadingUuidOut != 0;
}

// P5: 完了 → idle World publish → World の fading 解消 → 後続 structural rebuild → Timer retire。
bool checkP5IdlePublishAndTimerRetire()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();
    convo::isr::PublicationSequenceId fadingSeq = 0;
    std::uint64_t fadingUuid = 0;
    if (! irfixrLoadIRAndStartCrossfade(h, e, fadingSeq, fadingUuid))
    {
        h.stop();
        return false;
    }

    if (! irfixrDriveTicksUntil(e, 30.0, [&] {
            return e.dspCrossfadeTelemetry().dspCrossfadeCompleted >= 1;
        }))
    {
        std::fprintf(stderr, "P5: DSP crossfade completion not observed\n");
        h.stop();
        return false;
    }

    // (A) deferred が無い完了では publish しない（STG-6-D1: 失敗ロード中に sequence を進めない）。
    const auto seqAtCompletion = static_cast<long long>(e.getLastCommittedPublicationSequence());
    (void) irfixrDriveTicksUntil(e, 1.0, [] { return false; });
    if (static_cast<long long>(e.getLastCommittedPublicationSequence()) != seqAtCompletion)
    {
        std::fprintf(stderr, "P5: completion published without a deferred request\n");
        h.stop();
        return false;
    }
    if (e.dspCrossfadeTelemetry().idlePublishOnCompletion != 0)
    {
        std::fprintf(stderr, "P5: idlePublishOnCompletion=%llu without deferred\n",
                     static_cast<unsigned long long>(e.dspCrossfadeTelemetry().idlePublishOnCompletion));
        h.stop();
        return false;
    }

    // (B) fading 中の structural rebuild を DeferredFadingActive に落とす。
    DeferredPublicationTestAccess::setFadingRuntimePresent(e, true);
    e.requestRebuild(convo::RebuildKind::Structural);
    const bool deferred = irfixrWaitUntil(30.0, [&] { return DeferredPublicationTestAccess::orchestrator(e).hasDeferredRequest(); });
    DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
    if (! deferred)
    {
        std::fprintf(stderr, "P5: deferred request was not created\n");
        h.stop();
        return false;
    }

    // (C) deferred があるときだけ idle World を publish し、fading が消えてから wake する。
    if (! irfixrDriveTicksUntil(e, 30.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->topology.fadingRuntimeUuid == 0
                && static_cast<long long>(w->publication.sequenceId) > seqAtCompletion
                && e.dspCrossfadeTelemetry().deferredWakeAfterIdlePublish >= 1;
        }))
    {
        std::fprintf(stderr, "P5: published World still carries the fading runtime / wake missing\n");
        h.stop();
        return false;
    }
    if (! irfixrWaitUntil(30.0, [&] { return ! DeferredPublicationTestAccess::orchestrator(e).hasDeferredRequest(); }))
    {
        std::fprintf(stderr, "P5: deferred request was not drained after wake\n");
        h.stop();
        return false;
    }

    // (D) World から参照が消えた個体だけが Timer 経路で退役する。
    if (! irfixrDriveTicksUntil(e, 30.0, [&] {
            return e.dspCrossfadeTelemetry().pendingRetiredByTimer >= 1;
        }))
    {
        std::fprintf(stderr, "P5: Timer notify-only retire did not complete\n");
        h.stop();
        return false;
    }

    // もう 1 サイクル回して、次の rebuild が Deferred で止まらないことを確認する。
    e.requestRebuild(convo::RebuildKind::Structural);
    (void) irfixrDriveTicksUntil(e, 10.0, [&] {
        const auto* w = e.observePublishedWorld();
        return w != nullptr && w->publication.sequenceId > fadingSeq + 1;
    });

    const auto t = e.dspCrossfadeTelemetry();
    const bool hasDeferred = DeferredPublicationTestAccess::orchestrator(e).hasDeferredRequest();

    if (t.idlePublishOnCompletion < 1 || t.deferredWakeAfterIdlePublish < 1)
    {
        std::fprintf(stderr, "P5: idlePublish=%llu deferredWake=%llu\n",
                     static_cast<unsigned long long>(t.idlePublishOnCompletion),
                     static_cast<unsigned long long>(t.deferredWakeAfterIdlePublish));
        h.stop();
        return false;
    }
    if (t.pendingRetiredByTimer < 1)
    {
        std::fprintf(stderr, "P5: pendingRetiredByTimer=%llu\n",
                     static_cast<unsigned long long>(t.pendingRetiredByTimer));
        h.stop();
        return false;
    }
    if (t.lastRetiredRuntimeUuid != fadingUuid)
    {
        std::fprintf(stderr, "P5: retired uuid=%llu expected=%llu\n",
                     static_cast<unsigned long long>(t.lastRetiredRuntimeUuid),
                     static_cast<unsigned long long>(fadingUuid));
        h.stop();
        return false;
    }
    if (t.staleDiscard >= 1 && t.deferredSequenceStaleNotice < 1)
    {
        // ★ P0-C (C3, 2026-11-29): idle World の publish で sequence が進むため、完了前に
        //   enqueue された deferred は本番 Orchestrator で SequenceStale になる。
        //   旧期待（staleDiscard==0）は C3 以前のもの。discard は必ず通知として latch される
        //   （消費は Message Thread。P9/P11 が消費と再評価を検証する）。
        std::fprintf(stderr, "P5: stale discard notice was not posted (notice=%llu)\n",
                     static_cast<unsigned long long>(t.deferredSequenceStaleNotice));
        h.stop();
        return false;
    }
    if (hasDeferred)
    {
        std::fprintf(stderr, "P5: deferred request remained after wake\n");
        h.stop();
        return false;
    }
    if (e.pendingDspRetireCountForTest() != 0)
    {
        std::fprintf(stderr, "P5: pendingDspRetire=%zu\n", e.pendingDspRetireCountForTest());
        h.stop();
        return false;
    }

    h.stop();
    return true;
}

// P6: Registry 登録失敗時も所有権を失わず、World の fading は解消し、
//     失敗解除後に再登録 → Timer retire へ進むこと。
bool checkP6RegistrationFailureRetry()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();
    convo::isr::PublicationSequenceId fadingSeq = 0;
    std::uint64_t fadingUuid = 0;
    if (! irfixrLoadIRAndStartCrossfade(h, e, fadingSeq, fadingUuid))
    {
        h.stop();
        return false;
    }

    // 完了処理の直前に登録失敗を注入する（完了はまだ駆動していない）。
    e.setPendingDspRetireForceRegistrationFailureForTest(true);

    // ★ IRFix-R: Registry 満杯でも deferred 解消の idle publish は行う。
    //   fading 中の rebuild を 1 件 DeferredFadingActive に落としておく。
    DeferredPublicationTestAccess::setFadingRuntimePresent(e, true);
    e.requestRebuild(convo::RebuildKind::Structural);
    if (! irfixrWaitUntil(30.0, [&] {
            return DeferredPublicationTestAccess::orchestrator(e).hasDeferredRequest();
        }))
    {
        std::fprintf(stderr, "P6: deferred request was not created\n");
        h.stop();
        return false;
    }
    DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);

    if (! irfixrDriveTicksUntil(e, 30.0, [&] {
            return e.dspCrossfadeTelemetry().dspCrossfadeCompleted >= 1;
        }))
    {
        std::fprintf(stderr, "P6: completion not observed\n");
        h.stop();
        return false;
    }

    // 登録失敗でも World の fading は解消する（P0 は Registry 満杯に依存しない）。
    if (! irfixrDriveTicksUntil(e, 30.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->topology.fadingRuntimeUuid == 0;
        }))
    {
        std::fprintf(stderr, "P6: World fading not cleared on registry failure\n");
        h.stop();
        return false;
    }

    if (! e.pendingDspCompletionRetireActiveForTest())
    {
        std::fprintf(stderr, "P6: retry latch is not armed\n");
        h.stop();
        return false;
    }
    if (e.fadingDspAddressForTest() == nullptr)
    {
        std::fprintf(stderr, "P6: target DSP was lost (fading slot null)\n");
        h.stop();
        return false;
    }
    if (e.dspCrossfadeTelemetry().pendingRetiredByTimer != 0)
    {
        std::fprintf(stderr, "P6: target retired while registration was failing\n");
        h.stop();
        return false;
    }

    // 失敗解除 → 再登録 → 退役。
    e.setPendingDspRetireForceRegistrationFailureForTest(false);
    if (! irfixrDriveTicksUntil(e, 30.0, [&] {
            return e.dspCrossfadeTelemetry().pendingRetiredByTimer >= 1;
        }))
    {
        std::fprintf(stderr, "P6: retry did not reach Timer retire\n");
        h.stop();
        return false;
    }

    const auto t = e.dspCrossfadeTelemetry();
    if (t.pendingRetiredByTimer != 1
        || e.pendingDspCompletionRetireActiveForTest()
        || e.pendingDspRetireCountForTest() != 0
        || e.fadingDspAddressForTest() != nullptr)
    {
        std::fprintf(stderr, "P6: double/partial retire (count=%llu latch=%d pending=%zu slot=%p)\n",
                     static_cast<unsigned long long>(t.pendingRetiredByTimer),
                     e.pendingDspCompletionRetireActiveForTest() ? 1 : 0,
                     e.pendingDspRetireCountForTest(),
                     e.fadingDspAddressForTest());
        h.stop();
        return false;
    }

    h.stop();
    return true;
}

// P7: 完了経路の構造契約（註: 実装の順序が崩れたら落ちる）。
bool checkP7SourceContracts()
{
    std::string timerSrc;
    if (! readProductionSource("src/audioengine/AudioEngine.Timer.cpp", timerSrc))
        return false;

    const auto registerPos = timerSrc.find("pendingDspRetires_.tryRegister(fadingDsp, fadingHandle");
    const auto baselinePos = timerSrc.find(
        "noteIdlePublishCompletionBaseline(view.publicationSequenceId, fadingUuid, fadingAddress);");
    const auto publishPos = timerSrc.find(
        "const auto idlePublishResult = publishIdleWorldForDeferredNonRt(view);");
    if (registerPos == std::string::npos || baselinePos == std::string::npos || publishPos == std::string::npos)
    {
        std::fprintf(stderr, "P7: completion register/baseline/publish contract missing\n");
        return false;
    }
    if (! (registerPos < baselinePos && baselinePos < publishPos))
    {
        std::fprintf(stderr, "P7: completion must register, set the baseline, then publish\n");
        return false;
    }

    const auto helperPos = timerSrc.find("AudioEngine::publishIdleWorldForDeferredNonRt");
    if (helperPos == std::string::npos)
    {
        std::fprintf(stderr, "P7: deferred publish helper missing\n");
        return false;
    }
    const auto helperEnd = timerSrc.find("void AudioEngine::maybeWakeDeferredAfterIdleWorldNonRt()", helperPos);
    if (helperEnd == std::string::npos)
    {
        std::fprintf(stderr, "P7: deferred publish helper end missing\n");
        return false;
    }
    const auto helperSrc = timerSrc.substr(helperPos, helperEnd - helperPos);
    const auto deferredGate = helperSrc.find("hasDeferredRequest()");
    const auto helperPublish = helperSrc.find("tryPublishIdleWorldFireAndForget(view,");
    if (deferredGate == std::string::npos || helperPublish == std::string::npos || deferredGate > helperPublish)
    {
        std::fprintf(stderr, "P7: idle publish must be gated by a deferred request\n");
        return false;
    }

    const auto completionEnd = timerSrc.find("void AudioEngine::retryPendingDspCompletionRegisterNonRt()", registerPos);
    if (completionEnd == std::string::npos)
    {
        std::fprintf(stderr, "P7: completion end missing\n");
        return false;
    }
    if (timerSrc.substr(registerPos, completionEnd - registerPos)
            .find("tryPublishIdleWorldFireAndForget(view,") != std::string::npos)
    {
        std::fprintf(stderr, "P7: completion must not publish directly\n");
        return false;
    }

    if (timerSrc.find("maybeWakeDeferredAfterIdleWorldNonRt();") == std::string::npos)
    {
        std::fprintf(stderr, "P7: deferred wake after idle publish missing\n");
        return false;
    }
    if (timerSrc.find("publishIdleWorldForDeferredNonRt(sampleTimerWorldViewNonRt())") == std::string::npos)
    {
        std::fprintf(stderr, "P7: wake path must publish the idle World before waiting\n");
        return false;
    }
    if (timerSrc.find("world->publication.sequenceId > wake.fadingWorldSequence") == std::string::npos)
    {
        std::fprintf(stderr, "P7: wake must confirm a newer published World\n");
        return false;
    }
    if (timerSrc.find("world->topology.fadingRuntimeUuid != wake.fadingRuntimeUuid") == std::string::npos)
    {
        std::fprintf(stderr, "P7: wake must confirm the fading runtime identity\n");
        return false;
    }
    if (timerSrc.find("idlePublishWakeBaseline_") == std::string::npos
        || timerSrc.find("attachedBaselineId != 0") == std::string::npos
        || timerSrc.find("idlePublishAttemptBaseline_.baselineId == attachedBaselineId")
               == std::string::npos
        || timerSrc.find("idlePublishAttemptBaseline_ = IdlePublishAttemptBaseline {};")
               == std::string::npos)
    {
        std::fprintf(stderr, "P7: wake must release only the matching attempt baseline generation\n");
        return false;
    }
    if (timerSrc.find("idlePublishForDeferredAtWorldSequence_") != std::string::npos
        || timerSrc.find("dspCrossfadeIdlePublishBaseline_") != std::string::npos)
    {
        std::fprintf(stderr, "P7: legacy idle publish baseline symbols must be removed\n");
        return false;
    }
    if (timerSrc.find("runtimeOrchestrator_->resetRedriveBudget();") == std::string::npos)
    {
        std::fprintf(stderr, "P7: redrive budget reset missing\n");
        return false;
    }

    // ★ P0-A (F1) / P0-B (B3) の source contract:
    //   idle World は active DSP を正本とし、Timer は currentBuildSnapshot_ のアドレスを
    //   Builder へ渡さない（mutex 外参照の除去）。
    if (timerSrc.find("&currentBuildSnapshot_") != std::string::npos)
    {
        std::fprintf(stderr, "P7: Timer must not pass &currentBuildSnapshot_ to the Builder (P0-A/P0-B)\n");
        return false;
    }
    if (timerSrc.find("reevaluateDeferredDiscardNoticeNonRt();") == std::string::npos)
    {
        std::fprintf(stderr, "P7: deferred discard re-evaluation is not wired into the Timer tick\n");
        return false;
    }
    return true;
}


// P8: 完了前に deferred request がある場合、完了時の idle World publish で fading を消し、
//     公開確認後に wake すること（enqueue だけでは wake しない）。
bool checkP8DeferredWakeAfterIdlePublish()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();
    auto& orch = DeferredPublicationTestAccess::orchestrator(e);

    convo::isr::PublicationSequenceId fadingSeq = 0;
    std::uint64_t fadingUuid = 0;
    if (! irfixrLoadIRAndStartCrossfade(h, e, fadingSeq, fadingUuid))
    {
        h.stop();
        return false;
    }

    // fading 中の submit を決定論的に DeferredFadingActive へ落とす。
    DeferredPublicationTestAccess::setFadingRuntimePresent(e, true);
    e.requestRebuild(convo::RebuildKind::Structural);
    const bool deferred = irfixrWaitUntil(30.0, [&] { return orch.hasDeferredRequest(); });
    DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
    if (! deferred)
    {
        std::fprintf(stderr, "P8: deferred request was not created\n");
        h.stop();
        return false;
    }

    // Timer tick を駆動 → 完了 → 完了時 publish → 公開確認 → wake。
    const bool woke = irfixrDriveTicksUntil(e, 30.0, [&] {
        return e.dspCrossfadeTelemetry().deferredWakeAfterIdlePublish >= 1;
    });
    if (! woke)
    {
        std::fprintf(stderr, "P8: deferred wake did not fire after idle publish\n");
        h.stop();
        return false;
    }

    if (! irfixrWaitUntil(30.0, [&] { return ! orch.hasDeferredRequest(); }))
    {
        std::fprintf(stderr, "P8: deferred request was not drained after wake\n");
        h.stop();
        return false;
    }

    const auto t = e.dspCrossfadeTelemetry();
    if (t.idlePublishOnCompletion < 1 || t.deferredFadingActive < 1
        || t.pendingRetiredByTimer < 1)
    {
        std::fprintf(stderr, "P8: counters completed=%llu idlePublish=%llu deferredActive=%llu stale=%llu retired=%llu\n",
                     static_cast<unsigned long long>(t.dspCrossfadeCompleted),
                     static_cast<unsigned long long>(t.idlePublishOnCompletion),
                     static_cast<unsigned long long>(t.deferredFadingActive),
                     static_cast<unsigned long long>(t.staleDiscard),
                     static_cast<unsigned long long>(t.pendingRetiredByTimer));
        h.stop();
        return false;
    }
    // ★ P0-C (C3): idle World publish 後の deferred は SequenceStale で discard される。
    //   discard は必ず通知として latch される（消費は Message Thread。P9/P11 が検証する）。
    if (t.staleDiscard >= 1 && t.deferredSequenceStaleNotice < 1)
    {
        std::fprintf(stderr, "P8: stale discard notice was not posted (notice=%llu)\n",
                     static_cast<unsigned long long>(t.deferredSequenceStaleNotice));
        h.stop();
        return false;
    }

    h.stop();
    return true;
}

// ★ P0-A (F1) / 案C (2026-11-29) の共通セットアップ。
//   IR-A（impulse.wav）を active にし、fading 中に別 IR-B の rebuild を Deferred にする。
//   完了時の idle World を publish し、A1（projection が active DSP と一致し、IR-B を写さない）
//   までを検証する。成功時は hashB（IR-B の structuralHash）を返す。
bool p0IdlePublishWithDeferredIrB(AudioEngineHarness& h, AudioEngine& e, std::uint64_t& hashB)
{
    convo::isr::PublicationSequenceId fadingSeq = 0;
    std::uint64_t fadingUuid = 0;
    if (! irfixrLoadIRAndStartCrossfade(h, e, fadingSeq, fadingUuid))
        return false;

    const char* root = productionSourceRoot();
    if (root == nullptr)
        return false;

    // IR-B（IR-A とは別の IR）を UI にロードする。まだ build しない。
    const std::string irBPath = std::string(root) + "/sampledata/impulse_room_correction_hpf_lpf.wav";
    e.requestConvolverPreset(juce::File(irBPath));
    if (! irfixrWaitUntil(30.0, [&] {
            auto& conv = e.getConvolverProcessor();
            return conv.isIRLoaded() && conv.isIRFinalized();
        }))
    {
        std::fprintf(stderr, "P0: IR-B load/finalize did not complete\n");
        return false;
    }

    hashB = e.getConvolverProcessor().getStructuralHash();
    if (hashB == 0)
    {
        std::fprintf(stderr, "P0: IR-B structural hash is zero\n");
        return false;
    }

    // fading 中なので Admission は DeferredFadingActive に落とす（P5 と同じ駆動）。
    e.requestRebuild(convo::RebuildKind::Structural);
    if (! irfixrWaitUntil(30.0, [&] {
            return DeferredPublicationTestAccess::orchestrator(e).hasDeferredRequest();
        }))
    {
        std::fprintf(stderr, "P0: IR-B rebuild was not deferred\n");
        return false;
    }

    const auto seqBefore = static_cast<long long>(e.getLastCommittedPublicationSequence());

    // E2: deferred payload の sealed EQ（build 時）と異なる UI EQ を作る。
    //     idle World が「現在の UI EQ」を投影するか「deferred の EQ」を投影するかを分離できる。
    e.setEQBandGain(0, 6.5f);

    // 完了 → idle World publish（active DSP は IR-A のまま）。
    if (! irfixrDriveTicksUntil(e, 30.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr
                && w->topology.fadingRuntimeUuid == 0
                && static_cast<long long>(w->publication.sequenceId) > seqBefore;
        }))
    {
        std::fprintf(stderr, "P0: idle World was not published on completion\n");
        return false;
    }

    // A1: projection は active DSP と一致し、deferred の hash を写さない。
    const auto* w = e.observePublishedWorld();
    if (w == nullptr || w->engine.current == nullptr)
    {
        std::fprintf(stderr, "A1: published World has no current DSP\n");
        return false;
    }

    const std::uint64_t activeHash = static_cast<AudioEngine::DSPCore*>(w->engine.current)->convolverRt().getStructuralHash();
    if (w->dspProjection.structuralHash != activeHash)
    {
        std::fprintf(stderr, "A1: projection hash=%s active=%s (idle World must project the active DSP)\n",
                     juce::String::toHexString(static_cast<juce::int64>(w->dspProjection.structuralHash)).toRawUTF8(),
                     juce::String::toHexString(static_cast<juce::int64>(activeHash)).toRawUTF8());
        return false;
    }
    if (activeHash == hashB || w->dspProjection.structuralHash == hashB)
    {
        std::fprintf(stderr, "A1: deferred IR-B leaked into the idle World (hash=%s)\n",
                     juce::String::toHexString(static_cast<juce::int64>(hashB)).toRawUTF8());
        return false;
    }

    // A3: F1（null 経路）は sealedSnapshot の診断値を持たない。診断値は実行時判断・hash に
    //     使われないため欠落を許容する（設計 phase0-1 §5-4）。契約として固定する。
    if (w->dspProjection.diagProjectionSealed
        || w->dspProjection.irLength != 0
        || w->dspProjection.convolverFingerprint != 0
        || w->dspProjection.diagRequestId != 0)
    {
        std::fprintf(stderr, "A3: idle World must not carry sealed-snapshot diagnostics\n");
        return false;
    }

    // E1/E2: idle World の EQ projection は null 経路（現在の UI EQ）であり、
    //        deferred の build 時 EQ ではない。既存 publishIdleWorldOnly() と同じ意味論。
    const auto eqProj = e.getEQWorldProjectionForBuild();
    if (w->coefficient.eqParams.bands[0].gain != 6.5f
        || w->coefficient.eqParams.bands[0].gain != eqProj.params.bands[0].gain)
    {
        std::fprintf(stderr,
                     "E2: idle World EQ gain=%.3f ui=%.3f (null path must project the current UI EQ)\n",
                     static_cast<double>(w->coefficient.eqParams.bands[0].gain),
                     static_cast<double>(eqProj.params.bands[0].gain));
        return false;
    }

    // E3: params と hash は同一キャッシュ由来（正常時は cache identity が非 0）。
    if (w->coefficient.eqCoeffHash == 0)
    {
        std::fprintf(stderr, "E3: idle World EQ cache identity is zero\n");
        return false;
    }

    // E4 (P0 / F1 回帰): World の eqCoeffHash は「同じ params / sr / block」の
    //   キャッシュキーから導出した identity と一致する（hash と params の結合）。
    //   generation は cache key に含まれないため、既存エントリが返る。
    const auto* eqCache = e.getOrCreateEQCoeffCacheForBuild(eqProj.params,
                                                            eqProj.sampleRate,
                                                            eqProj.maxBlockSize,
                                                            0u);
    if (eqCache == nullptr || eqCache->paramsHash != w->coefficient.eqCoeffHash)
    {
        std::fprintf(stderr,
                     "E4: eqCoeffHash=%s cache=%s (params/hash identity mismatch)\n",
                     juce::String::toHexString(static_cast<juce::int64>(w->coefficient.eqCoeffHash)).toRawUTF8(),
                     juce::String::toHexString(static_cast<juce::int64>(eqCache != nullptr ? eqCache->paramsHash : 0)).toRawUTF8());
        return false;
    }

    // E5 (fail-closed invariant): hash==0 は「EQ 無効（既定 params）」のときだけ許される。
    //   「有効な params + hash 0」を正常状態として publish しない（Builder invariant）。
    if (w->coefficient.eqCoeffHash == 0)
    {
        const convo::EQParameters def {};
        const auto& p = w->coefficient.eqParams;
        bool isDefault = (p.totalGainDb == def.totalGainDb)
                      && (p.agcEnabled == def.agcEnabled)
                      && (p.nonlinearSaturation == def.nonlinearSaturation)
                      && (p.filterStructure == def.filterStructure);
        for (int i = 0; isDefault && i < 20; ++i)
        {
            const auto& a = p.bands[static_cast<std::size_t>(i)];
            const auto& b = def.bands[static_cast<std::size_t>(i)];
            isDefault = (a.frequency == b.frequency) && (a.gain == b.gain) && (a.q == b.q)
                     && (a.enabled == b.enabled) && (a.type == b.type) && (a.channelMode == b.channelMode);
        }
        if (! isDefault)
        {
            std::fprintf(stderr, "E5: EQ params are active but the cache identity is zero\n");
            return false;
        }
    }

    return true;
}

// A2: idle World の committed が active DSP と一致しているため、同じ IR-B の通知が
//     「適用済み」と誤認されず、rebuild が発行される（P0-A の committed 誤固定の回帰）。
bool checkP0ConvolverNotificationAfterIdlePublish()
{
    juce::ScopedJuceInitialiser_GUI juceInit;

    AudioEngineHarness h;
    if (! h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();
    std::uint64_t hashB = 0;
    if (! p0IdlePublishWithDeferredIrB(h, e, hashB))
    {
        h.stop();
        return false;
    }

    // UI は IR-B のまま。convolverParamsChanged を同期通知し、rebuild の抑止が無いことを見る。
    e.getConvolverProcessor().sendSynchronousChangeMessage();

    if (! irfixrDriveTicksUntil(e, 60.0, [&] {
            const auto* w = e.observePublishedWorld();
            // 公開 World の projection が IR-B を指すこと（DSP の runtime hash は
            // audio 処理前で未確定のため判定に使わない）。
            return w != nullptr && w->dspProjection.structuralHash == hashB;
        }))
    {
        std::fprintf(stderr, "A2: IR-B rebuild was suppressed after the idle World publish\n");
        p0Diag("A2-timeout", e);
        p0DiagHashes("A2-timeout", e, hashB);
        h.stop();
        return false;
    }

    h.stop();
    return true;
}

// C1: 案C — SequenceStale discard 通知を受けた Message Thread が現在の UI 状態を再評価し、
//     **新しい** Structural rebuild を発行する。payload は再利用しない。
//     本番の通知元は Orchestrator の discard 分岐（discardCause==SequenceStale）であり、
//     harness では wake が committed sequence 更新より先に走って Ready になる（P0-C の窓）ため、
//     通知のみを test access で注入して再評価経路を決定的に検証する。
bool checkP0DeferredSequenceStaleReevaluation()
{
    juce::ScopedJuceInitialiser_GUI juceInit;

    AudioEngineHarness h;
    if (! h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();
    const char* root = productionSourceRoot();
    if (root == nullptr)
    {
        h.stop();
        return false;
    }

    // bootstrap publish の settle を待つ（IR なし = committed は IR なし）。
    if (! irfixrWaitUntil(20.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->publication.sequenceId >= 2;
        }))
    {
        std::fprintf(stderr, "C1: startup publish did not settle\n");
        h.stop();
        return false;
    }

    // IR-B を UI にロードする（まだ build しない）。
    const std::string irPath = std::string(root) + "/sampledata/impulse.wav";
    e.requestConvolverPreset(juce::File(irPath));
    if (! irfixrWaitUntil(30.0, [&] {
            auto& conv = e.getConvolverProcessor();
            return conv.isIRLoaded() && conv.isIRFinalized();
        }))
    {
        std::fprintf(stderr, "C1: IR load/finalize did not complete\n");
        h.stop();
        return false;
    }

    const std::uint64_t hashB = e.getConvolverProcessor().getStructuralHash();
    if (hashB == 0)
    {
        std::fprintf(stderr, "C1: structural hash is zero\n");
        h.stop();
        return false;
    }

    const int generationAtDiscard = DeferredPublicationTestAccess::rebuildGeneration(e);

    // SequenceStale discard 通知（本番は Orchestrator が同じ関数を呼ぶ）。
    DeferredPublicationTestAccess::noteSequenceStaleDiscard(e, generationAtDiscard, hashB);

    if (! irfixrDriveFullTicksUntil(e, 60.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->dspProjection.structuralHash == hashB;
        }))
    {
        const auto t = e.dspCrossfadeTelemetry();
        std::fprintf(stderr,
                     "C1: IR-B was not built after the sequence-stale notice "
                     "(notice=%llu reeval=%llu)\n",
                     static_cast<unsigned long long>(t.deferredSequenceStaleNotice),
                     static_cast<unsigned long long>(t.deferredSequenceStaleReeval));
        p0Diag("C1-timeout", e);
        p0DiagHashes("C1-timeout", e, hashB);
        h.stop();
        return false;
    }

    const auto t1 = e.dspCrossfadeTelemetry();
    if (t1.deferredSequenceStaleNotice < 1 || t1.deferredSequenceStaleReeval < 1)
    {
        std::fprintf(stderr, "C1: notice=%llu reeval=%llu (expected >=1)\n",
                     static_cast<unsigned long long>(t1.deferredSequenceStaleNotice),
                     static_cast<unsigned long long>(t1.deferredSequenceStaleReeval));
        h.stop();
        return false;
    }

    // committed projection の更新（publish 後の bookkeeping）を待つ。
    // ここが追いつく前は「未適用」に見えるため、冪等判定の前提を整える。
    if (! irfixrWaitUntil(30.0, [&] {
            return DeferredPublicationTestAccess::committedConvolverHasIr(e)
                && DeferredPublicationTestAccess::committedConvolverStructuralHash(e) == hashB;
        }))
    {
        std::fprintf(stderr, "C1: committed projection did not catch up with IR-B\n");
        h.stop();
        return false;
    }

    // 冪等: committed が UI と一致した後の同一通知では再投入しない。
    DeferredPublicationTestAccess::noteSequenceStaleDiscard(
        e, DeferredPublicationTestAccess::rebuildGeneration(e), hashB);
    (void) irfixrDriveFullTicksUntil(e, 5.0, [] { return false; });
    const auto t2 = e.dspCrossfadeTelemetry();
    if (t2.deferredSequenceStaleReeval != t1.deferredSequenceStaleReeval)
    {
        std::fprintf(stderr, "C1: re-evaluation was not idempotent (reeval %llu -> %llu)\n",
                     static_cast<unsigned long long>(t1.deferredSequenceStaleReeval),
                     static_cast<unsigned long long>(t2.deferredSequenceStaleReeval));
        p0DiagCommitted("C1-dup-failed", e);
        h.stop();
        return false;
    }

    // generation 不一致は再評価しない（新しい build が正）。
    DeferredPublicationTestAccess::noteSequenceStaleDiscard(e, generationAtDiscard - 1, hashB);
    (void) irfixrDriveFullTicksUntil(e, 5.0, [] { return false; });
    const auto t3 = e.dspCrossfadeTelemetry();
    if (t3.deferredSequenceStaleReeval != t2.deferredSequenceStaleReeval)
    {
        std::fprintf(stderr, "C1: stale-generation notice was re-evaluated (reeval %llu -> %llu)\n",
                     static_cast<unsigned long long>(t2.deferredSequenceStaleReeval),
                     static_cast<unsigned long long>(t3.deferredSequenceStaleReeval));
        h.stop();
        return false;
    }

    h.stop();
    return true;
}

// ★ P9 (P0-C / 案C): 本番 Orchestrator 経由の E2E。通知の直接注入を使わない。
//   World publish → Deferred Admission → SequenceStale → Discard → Notice →
//   Message Thread → 最新 UI の再評価 → 新規 Structural Intent → Build / Validate / Publish。
//   駆動は Timer tick のみ（sendSynchronousChangeMessage も使わない）。
bool checkP9ProductionSequenceStaleE2E()
{
    juce::ScopedJuceInitialiser_GUI juceInit;

    AudioEngineHarness h;
    if (! h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();

    // 共通セットアップ前を基準にする（IR-A の crossfade では discard は起きない）。
    const auto t0 = e.dspCrossfadeTelemetry();

    std::uint64_t hashB = 0;
    if (! p0IdlePublishWithDeferredIrB(h, e, hashB))
    {
        h.stop();
        return false;
    }

    const auto* wIdle = e.observePublishedWorld();
    const auto idleSeq = (wIdle != nullptr) ? wIdle->publication.sequenceId : 0;
    if (idleSeq == 0)
    {
        std::fprintf(stderr, "P9: no idle World was published\n");
        h.stop();
        return false;
    }

    const int genBefore = DeferredPublicationTestAccess::rebuildGeneration(e);

    // 直接注入なし・同期通知なし。Timer tick だけで再評価と再 build を進める。
    if (! irfixrDriveFullTicksUntil(e, 90.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->dspProjection.structuralHash == hashB;
        }))
    {
        const auto t = e.dspCrossfadeTelemetry();
        std::fprintf(stderr,
                     "P9: IR-B was not republished by the production chain "
                     "(notice=%llu reeval=%llu stale=%llu)\n",
                     static_cast<unsigned long long>(t.deferredSequenceStaleNotice),
                     static_cast<unsigned long long>(t.deferredSequenceStaleReeval),
                     static_cast<unsigned long long>(t.staleDiscard));
        p0Diag("P9-timeout", e);
        p0DiagHashes("P9-timeout", e, hashB);
        h.stop();
        return false;
    }

    const auto t1 = e.dspCrossfadeTelemetry();

    // 1) 本番 Orchestrator が SequenceStale で discard した（注入はしていない）。
    if (t1.staleDiscard <= t0.staleDiscard)
    {
        std::fprintf(stderr, "P9: production discard did not occur (stale=%llu -> %llu)\n",
                     static_cast<unsigned long long>(t0.staleDiscard),
                     static_cast<unsigned long long>(t1.staleDiscard));
        h.stop();
        return false;
    }
    if (t1.deferredSequenceStaleNotice <= t0.deferredSequenceStaleNotice)
    {
        std::fprintf(stderr, "P9: SequenceStale notice was not posted (notice=%llu -> %llu)\n",
                     static_cast<unsigned long long>(t0.deferredSequenceStaleNotice),
                     static_cast<unsigned long long>(t1.deferredSequenceStaleNotice));
        h.stop();
        return false;
    }

    // 2) Message Thread が最新 UI から新しい intent を作り、再評価上限に達していない。
    if (t1.deferredSequenceStaleReeval <= t0.deferredSequenceStaleReeval)
    {
        std::fprintf(stderr, "P9: re-evaluation did not run (reeval=%llu -> %llu)\n",
                     static_cast<unsigned long long>(t0.deferredSequenceStaleReeval),
                     static_cast<unsigned long long>(t1.deferredSequenceStaleReeval));
        h.stop();
        return false;
    }
    if (t1.deferredSequenceStaleReevalLimited != 0)
    {
        std::fprintf(stderr, "P9: re-evaluation limit was hit (%llu)\n",
                     static_cast<unsigned long long>(t1.deferredSequenceStaleReevalLimited));
        h.stop();
        return false;
    }
    if (DeferredPublicationTestAccess::rebuildGeneration(e) <= genBefore)
    {
        std::fprintf(stderr, "P9: no new rebuild intent was submitted (gen=%d)\n",
                     DeferredPublicationTestAccess::rebuildGeneration(e));
        h.stop();
        return false;
    }
    if (DeferredPublicationTestAccess::orchestrator(e).hasDeferredRequest())
    {
        std::fprintf(stderr, "P9: deferred request remained after the production chain\n");
        h.stop();
        return false;
    }

    // 3) 古い要求が新しい World を上書きしていない（sequence は単調）。
    const auto* wNow = e.observePublishedWorld();
    if (wNow == nullptr || wNow->publication.sequenceId <= idleSeq)
    {
        std::fprintf(stderr, "P9: world sequence did not advance (idle=%lld now=%lld)\n",
                     static_cast<long long>(idleSeq),
                     static_cast<long long>(wNow != nullptr ? wNow->publication.sequenceId : 0));
        h.stop();
        return false;
    }

    // 4) committed の追従後に同じ状態で再評価が連鎖しない（冪等）。
    if (! irfixrWaitUntil(30.0, [&] {
            return DeferredPublicationTestAccess::committedConvolverStructuralHash(e) == hashB
                && DeferredPublicationTestAccess::committedConvolverHasIr(e);
        }))
    {
        std::fprintf(stderr, "P9: committed projection did not catch up\n");
        p0DiagCommitted("P9-commit", e);
        h.stop();
        return false;
    }

    const auto t2 = e.dspCrossfadeTelemetry();
    (void) irfixrDriveFullTicksUntil(e, 5.0, [] { return false; });
    const auto t3 = e.dspCrossfadeTelemetry();
    if (t3.deferredSequenceStaleNotice != t2.deferredSequenceStaleNotice
        || t3.deferredSequenceStaleReeval != t2.deferredSequenceStaleReeval)
    {
        std::fprintf(stderr,
                     "P9: re-evaluation chained after convergence (notice %llu->%llu reeval %llu->%llu)\n",
                     static_cast<unsigned long long>(t2.deferredSequenceStaleNotice),
                     static_cast<unsigned long long>(t3.deferredSequenceStaleNotice),
                     static_cast<unsigned long long>(t2.deferredSequenceStaleReeval),
                     static_cast<unsigned long long>(t3.deferredSequenceStaleReeval));
        h.stop();
        return false;
    }

    h.stop();
    return true;
}

// ★ P10 (P0-C / C3): 実効 sequence の契約。
//   effective = max(observed World, committed)。World を観測できない場合は committed を下限とする。
//   ここでは本番関数（observePublishedWorldSequenceNonRt / effectiveDeferredSequenceNonRt /
//   buildDeferredAdmissionSnapshot）をそのまま呼ぶ。
bool checkP10EffectiveSequenceContract()
{
    juce::ScopedJuceInitialiser_GUI juceInit;

    AudioEngineHarness h;
    if (! h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();
    if (! irfixrWaitUntil(20.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->publication.sequenceId >= 2;
        }))
    {
        std::fprintf(stderr, "P10: startup publish did not settle\n");
        h.stop();
        return false;
    }

    const auto* w = e.observePublishedWorld();
    const auto worldSeq = w->publication.sequenceId;
    const auto committed = e.getLastCommittedPublicationSequence();

    if (DeferredPublicationTestAccess::observedWorldSequence(e) != worldSeq)
    {
        std::fprintf(stderr, "P10: observed=%llu world=%llu\n",
                     static_cast<unsigned long long>(DeferredPublicationTestAccess::observedWorldSequence(e)),
                     static_cast<unsigned long long>(worldSeq));
        h.stop();
        return false;
    }

    const auto expected = (worldSeq > committed) ? worldSeq : committed;
    if (DeferredPublicationTestAccess::effectiveDeferredSequence(e) != expected
        || DeferredPublicationTestAccess::admissionSnapshotSequence(e) != expected)
    {
        std::fprintf(stderr, "P10: effective/snapshot mismatch (expected=%llu)\n",
                     static_cast<unsigned long long>(expected));
        h.stop();
        return false;
    }

    // (1) P0-C の窓: World は公開済み・committed は 1 つ前。C3 前は committed（古い値）で
    //     判定していた。C3 は観測した World の sequence を採用する。
    if (worldSeq >= 1)
    {
        DeferredPublicationTestAccess::setLastCommittedPublicationSequence(e, worldSeq - 1);
        if (DeferredPublicationTestAccess::observedWorldSequence(e) != worldSeq)
        {
            std::fprintf(stderr, "P10: window observation failed\n");
            DeferredPublicationTestAccess::setLastCommittedPublicationSequence(e, committed);
            h.stop();
            return false;
        }
        if (DeferredPublicationTestAccess::effectiveDeferredSequence(e) != worldSeq
            || DeferredPublicationTestAccess::admissionSnapshotSequence(e) != worldSeq)
        {
            std::fprintf(stderr, "P10: window did not use the observed World sequence\n");
            DeferredPublicationTestAccess::setLastCommittedPublicationSequence(e, committed);
            h.stop();
            return false;
        }
        if (e.getLastCommittedPublicationSequence() != worldSeq - 1)
        {
            std::fprintf(stderr, "P10: observation mutated the committed sequence\n");
            DeferredPublicationTestAccess::setLastCommittedPublicationSequence(e, committed);
            h.stop();
            return false;
        }
        DeferredPublicationTestAccess::setLastCommittedPublicationSequence(e, committed);
    }

    // (2) World を観測できない場合の下限: observed < committed でも committed を下回らない。
    DeferredPublicationTestAccess::setLastCommittedPublicationSequence(e, worldSeq + 5);
    if (DeferredPublicationTestAccess::effectiveDeferredSequence(e) != worldSeq + 5)
    {
        std::fprintf(stderr, "P10: committed floor was not applied\n");
        DeferredPublicationTestAccess::setLastCommittedPublicationSequence(e, committed);
        h.stop();
        return false;
    }
    DeferredPublicationTestAccess::setLastCommittedPublicationSequence(e, committed);

    const auto* wAfter = e.observePublishedWorld();
    if (wAfter == nullptr || wAfter->publication.sequenceId != worldSeq)
    {
        std::fprintf(stderr, "P10: published World changed during the contract test\n");
        h.stop();
        return false;
    }

    h.stop();
    return true;
}

// ★ P11 (案C): IR ロード中の再評価通知。
//   A: ロード中は pending を消費しない（保持する）。
//   B: ロード完了後は Timer が消費し、最新 UI から必要な再評価を行う。
//   C: 失敗ロード（存在しないファイル）は publish も不要な再投入もしない。
//   D: Shutdown は notice をクリアし、以後の通知を受け付けない。
bool checkP11IrLoadNoticeRetention()
{
    juce::ScopedJuceInitialiser_GUI juceInit;

    AudioEngineHarness h;
    if (! h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();
    auto& conv = e.getConvolverProcessor();
    const char* root = productionSourceRoot();
    if (root == nullptr)
    {
        h.stop();
        return false;
    }

    if (! irfixrWaitUntil(20.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->publication.sequenceId >= 2;
        }))
    {
        std::fprintf(stderr, "P11: startup publish did not settle\n");
        h.stop();
        return false;
    }

    // ── C: 失敗ロードは IR を publish せず、不要な再投入もしない。
    //   まだ IR をロードしていない状態で行う。
    //   判定は「IR が UI にも World にも現れないこと」と「再評価が走らないこと」。
    //   （無関係な idle World publish は sequence を進め得るため、sequence は判定に使わない。）
    const auto tC = e.dspCrossfadeTelemetry();
    DeferredPublicationTestAccess::noteSequenceStaleDiscard(
        e, DeferredPublicationTestAccess::rebuildGeneration(e), 0);
    const std::string missingIr = std::string(root) + "/sampledata/__no_such_ir__.wav";
    e.requestConvolverPreset(juce::File(missingIr));
    (void) irfixrDriveFullTicksUntil(e, 3.0, [] { return false; });
    if (conv.isLoadingIR() || conv.isIRLoaded())
    {
        std::fprintf(stderr, "P11-C: failed load changed the UI IR state\n");
        h.stop();
        return false;
    }
    const auto* wC = e.observePublishedWorld();
    if (wC == nullptr || wC->dspProjection.irLoaded)
    {
        std::fprintf(stderr,
                     "P11-C: a failed IR load published an IR projection (ir=%d hash=%s)\n",
                     (wC != nullptr && wC->dspProjection.irLoaded) ? 1 : 0,
                     juce::String::toHexString(static_cast<juce::int64>(wC != nullptr ? wC->dspProjection.structuralHash : 0)).toRawUTF8());
        h.stop();
        return false;
    }
    if (e.dspCrossfadeTelemetry().deferredSequenceStaleReeval != tC.deferredSequenceStaleReeval)
    {
        std::fprintf(stderr, "P11-C: failed load caused an unnecessary re-evaluation\n");
        h.stop();
        return false;
    }
    if (DeferredPublicationTestAccess::deferredDiscardNoticePending(e))
    {
        std::fprintf(stderr, "P11-C: notice was not consumed after the failed load\n");
        h.stop();
        return false;
    }

    // ── A: ロード中の通知は失われない（20 秒 IR の同期ロード中に別スレッドから注入）。
    //   loadIRImpl は Message Thread で同期実行されるため、ロード中に Message Thread は
    //   timer / async update を実行できない。注入は RebuildThread 相当（別スレッド）から行う。
    const std::string longIr = std::string(root) + "/sampledata/synthetic_long_ir_20s.wav";
    std::atomic<bool> injected { false };
    std::thread noticeThread([&] {
        // ロード開始（isLoading）またはロード完了（isIRFinalized）まで待つ。
        // どちらも観測できない場合は 30 秒で諦めて注入する（無限待機しない）。
        for (int i = 0; i < 30000 && ! conv.isLoadingIR() && ! conv.isIRFinalized(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        DeferredPublicationTestAccess::noteSequenceStaleDiscard(
            e, DeferredPublicationTestAccess::rebuildGeneration(e), 0);
        injected.store(true, std::memory_order_release);
    });
    e.requestConvolverPreset(juce::File(longIr));
    noticeThread.join();

    if (! injected.load(std::memory_order_acquire))
    {
        std::fprintf(stderr, "P11-A: notice was not injected around the IR load\n");
        h.stop();
        return false;
    }
    const auto tA = e.dspCrossfadeTelemetry();
    if (! DeferredPublicationTestAccess::deferredDiscardNoticePending(e))
    {
        std::fprintf(stderr, "P11-A: notice was lost during the IR load\n");
        h.stop();
        return false;
    }

    // ── B: ロード完了後、Timer が保持していた notice を消費して最新 UI で再評価する。
    if (! conv.isIRLoaded() || ! conv.isIRFinalized())
    {
        std::fprintf(stderr, "P11-B: long IR load did not complete\n");
        h.stop();
        return false;
    }
    if (! irfixrDriveFullTicksUntil(e, 30.0, [&] {
            return ! DeferredPublicationTestAccess::deferredDiscardNoticePending(e);
        }))
    {
        std::fprintf(stderr, "P11-B: retained notice was never consumed\n");
        h.stop();
        return false;
    }

    const std::uint64_t hashLong = conv.getStructuralHash();
    if (! irfixrDriveFullTicksUntil(e, 90.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->dspProjection.structuralHash == hashLong;
        }))
    {
        std::fprintf(stderr, "P11-B: the retained notice did not lead to a publish\n");
        p0Diag("P11-B", e);
        h.stop();
        return false;
    }
    const auto tB = e.dspCrossfadeTelemetry();
    if (tB.deferredSequenceStaleReeval < tA.deferredSequenceStaleReeval + 1)
    {
        std::fprintf(stderr, "P11-B: re-evaluation did not run (reeval=%llu)\n",
                     static_cast<unsigned long long>(tB.deferredSequenceStaleReeval));
        h.stop();
        return false;
    }

    // ── D: Shutdown は notice をクリアし、以後の通知を拒否する。
    DeferredPublicationTestAccess::noteSequenceStaleDiscard(
        e, DeferredPublicationTestAccess::rebuildGeneration(e), hashLong);
    if (! DeferredPublicationTestAccess::deferredDiscardNoticePending(e))
    {
        std::fprintf(stderr, "P11-D: notice was not latched before shutdown\n");
        h.stop();
        return false;
    }

    h.stop();

    if (DeferredPublicationTestAccess::deferredDiscardNoticePending(e))
    {
        std::fprintf(stderr, "P11-D: shutdown did not clear the notice\n");
        return false;
    }
    // releaseResources は終了時に lifecycleState を Unprepared へ戻すため、
    // 「shutdown 中」の判定は Releasing を明示して検証する。
    const int stateBefore = DeferredPublicationTestAccess::lifecycleStateForTest(e);
    DeferredPublicationTestAccess::setReleasingStateForTest(e);
    const auto tD = e.dspCrossfadeTelemetry();
    DeferredPublicationTestAccess::noteSequenceStaleDiscard(
        e, DeferredPublicationTestAccess::rebuildGeneration(e), hashLong);
    const auto tD2 = e.dspCrossfadeTelemetry();
    const bool acceptedDuringShutdown =
        (tD2.deferredSequenceStaleNotice != tD.deferredSequenceStaleNotice)
        || DeferredPublicationTestAccess::deferredDiscardNoticePending(e);
    DeferredPublicationTestAccess::restoreLifecycleStateForTest(e, stateBefore);
    if (acceptedDuringShutdown)
    {
        std::fprintf(stderr, "P11-D: notice was accepted during shutdown\n");
        return false;
    }

    return true;
}

// ★ P12 (案C): 同一状態（hasIr + structuralHash）に対する再評価の上限（2 回）。
//   fading present で publish を Deferred に固定し、notice を世代更新しながら注入する。
bool checkP12ReevaluationLimit()
{
    juce::ScopedJuceInitialiser_GUI juceInit;

    AudioEngineHarness h;
    if (! h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();
    auto& conv = e.getConvolverProcessor();
    const char* root = productionSourceRoot();
    if (root == nullptr)
    {
        h.stop();
        return false;
    }

    if (! irfixrWaitUntil(20.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->publication.sequenceId >= 2;
        }))
    {
        std::fprintf(stderr, "P12: startup publish did not settle\n");
        h.stop();
        return false;
    }

    // 以降の publish を DeferredFadingActive に固定する（判定ロジックは本番のまま）。
    DeferredPublicationTestAccess::setFadingRuntimePresent(e, true);

    const std::string ir = std::string(root) + "/sampledata/impulse.wav";
    e.requestConvolverPreset(juce::File(ir));
    if (! irfixrWaitUntil(30.0, [&] { return conv.isIRLoaded() && conv.isIRFinalized(); }))
    {
        std::fprintf(stderr, "P12: IR load did not complete\n");
        DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
        h.stop();
        return false;
    }

    const std::uint64_t hash = conv.getStructuralHash();
    if (hash == 0)
    {
        std::fprintf(stderr, "P12: structural hash is zero\n");
        DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
        h.stop();
        return false;
    }

    // UI は IR あり・committed は IR なし → needsRebuild は真のまま。
    if (DeferredPublicationTestAccess::committedConvolverHasIr(e))
    {
        std::fprintf(stderr, "P12: precondition failed (committed already has IR)\n");
        DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
        h.stop();
        return false;
    }

    const auto t0 = e.dspCrossfadeTelemetry();

    for (int i = 0; i < 2; ++i)
    {
        DeferredPublicationTestAccess::noteSequenceStaleDiscard(
            e, DeferredPublicationTestAccess::rebuildGeneration(e), hash);
        (void) irfixrDriveFullTicksUntil(e, 2.0, [&] {
            return e.dspCrossfadeTelemetry().deferredSequenceStaleReeval >= t0.deferredSequenceStaleReeval + (unsigned)(i + 1);
        });
        const auto t = e.dspCrossfadeTelemetry();
        if (t.deferredSequenceStaleReeval != t0.deferredSequenceStaleReeval + static_cast<unsigned>(i + 1))
        {
            std::fprintf(stderr, "P12: re-evaluation %d did not run (reeval=%llu)\n",
                         i + 1, static_cast<unsigned long long>(t.deferredSequenceStaleReeval));
            DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
            h.stop();
            return false;
        }
    }

    // 3 回目は上限で拒否され、新しい intent を作らない。
    const int genBeforeLimit = DeferredPublicationTestAccess::rebuildGeneration(e);
    DeferredPublicationTestAccess::noteSequenceStaleDiscard(
        e, DeferredPublicationTestAccess::rebuildGeneration(e), hash);
    (void) irfixrDriveFullTicksUntil(e, 2.0, [] { return false; });
    const auto t1 = e.dspCrossfadeTelemetry();
    if (t1.deferredSequenceStaleReeval != t0.deferredSequenceStaleReeval + 2)
    {
        std::fprintf(stderr, "P12: re-evaluation limit was not enforced (reeval=%llu)\n",
                     static_cast<unsigned long long>(t1.deferredSequenceStaleReeval));
        DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
        h.stop();
        return false;
    }
    if (t1.deferredSequenceStaleReevalLimited != t0.deferredSequenceStaleReevalLimited + 1)
    {
        std::fprintf(stderr, "P12: limit counter=%llu\n",
                     static_cast<unsigned long long>(t1.deferredSequenceStaleReevalLimited));
        DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
        h.stop();
        return false;
    }
    if (DeferredPublicationTestAccess::rebuildGeneration(e) != genBeforeLimit)
    {
        std::fprintf(stderr, "P12: limit still submitted a new intent\n");
        DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
        h.stop();
        return false;
    }

    DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
    h.stop();
    return true;
}

// ★ Timer residual UAF (Issue #313): Executor 側の stale idle World 棄却と Pin 解放を
//   実際の publish facade で固定する。Timer の basis 先行取得は P13 source contract が、
//   このテストは「古い current + 古い basis の idle World が commit されないこと」を確認する。
bool checkP13StaleIdleWorldRejected()
{
    AudioEngineHarness h;
    if (! h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();
    if (! irfixrWaitUntil(20.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->engine.current != nullptr
                && w->publication.sequenceId >= 2;
        }))
    {
        std::fprintf(stderr, "P13: startup world did not settle\n");
        h.stop();
        return false;
    }

    const auto* initial = e.observePublishedWorld();
    auto* staleCurrent = static_cast<AudioEngine::DSPCore*>(initial->engine.current);
    const auto staleBasis = initial->publication.sequenceId;

    auto handle = DeferredPublicationTestAccess::handleRuntime(e).create(staleCurrent);
    auto pin = DeferredPublicationTestAccess::handleRuntime(e).tryPin(handle);
    if (handle.isNull() || ! pin)
    {
        std::fprintf(stderr, "P13: could not pin the initial current DSP\n");
        h.stop();
        return false;
    }

    // (1) 古い current を pin したまま、新しい World が commit される。
    convo::RuntimeBuilder builder(e);
    auto newerLease = e.acquirePublishProducerLease();
    auto newer = builder.buildRuntimePublishWorld(newerLease, nullptr, nullptr,
                                                  convo::TransitionPolicy::SmoothOnly, 0.0, false);
    if (! newer)
    {
        std::fprintf(stderr, "P13: newer world build failed\n");
        h.stop();
        return false;
    }
    const auto newerResult = e.commitRuntimePublication(
        std::move(newerLease), std::move(newer), AudioEngine::RegistrationContext::none(),
        convo::isr::DSPHandle::null());
    if (newerResult.stage != convo::PublishStageResult::Success)
    {
        std::fprintf(stderr, "P13: newer commit not accepted (stage=%d)\n",
                     static_cast<int>(newerResult.stage));
        h.stop();
        return false;
    }
    const auto newerSeq = e.getLastCommittedPublicationSequence();
    if (newerSeq <= staleBasis)
    {
        std::fprintf(stderr, "P13: newer commit did not advance the sequence (%llu <= %llu)\n",
                     static_cast<unsigned long long>(newerSeq),
                     static_cast<unsigned long long>(staleBasis));
        h.stop();
        return false;
    }

    // (2) 古い current + 古い basis の idle World を enqueue する（idleMirror=true）。
    auto staleLease = e.acquirePublishProducerLease();
    auto stale = builder.buildRuntimePublishWorld(staleLease, staleCurrent, nullptr,
                                                  convo::TransitionPolicy::SmoothOnly, 0.0, false);
    if (! stale)
    {
        std::fprintf(stderr, "P13: stale world build failed\n");
        h.stop();
        return false;
    }
    stale->publication.previousSequenceId = staleBasis;

    const auto beforeSeq = e.getLastCommittedPublicationSequence();
    const auto result = e.commitRuntimePublication(
        std::move(staleLease), std::move(stale), AudioEngine::RegistrationContext::alreadyRegistered(handle),
        convo::isr::DSPHandle::null(), 0, true);

    // Executor に到達したことを確認する。Pin registry の解放はこのテストでは主張しない
    // （local pin は DSP 寿命の保持だけに使う）。Receipt 駆動の Pin 解放は
    // checkP13DeferredRetryAfterReject（test hooks build）が実 Timer 経路で確認する。
    if (result.stage != convo::PublishStageResult::Success)
    {
        std::fprintf(stderr, "P13: stale world enqueue was not accepted (stage=%d)\n",
                     static_cast<int>(result.stage));
        h.stop();
        return false;
    }
#if CONVOPEQ_ENABLE_TEST_HOOKS
    if (! irfixrDriveTicksUntil(e, 5.0, [&] {
            return e.idleCurrentMismatchRejectCountForTest() >= 1;
        }))
    {
        std::fprintf(stderr, "P13: current-mismatch reject was not observed\n");
        h.stop();
        return false;
    }
#endif

    const auto afterSeq = e.getLastCommittedPublicationSequence();
    if (afterSeq != beforeSeq)
    {
        std::fprintf(stderr, "P13: stale idle world advanced the committed sequence (%llu -> %llu)\n",
                     static_cast<unsigned long long>(beforeSeq),
                     static_cast<unsigned long long>(afterSeq));
        h.stop();
        return false;
    }

    const auto* still = e.observePublishedWorld();
    if (still == nullptr || still->engine.current != nullptr)
    {
        std::fprintf(stderr, "P13: stale idle world replaced the newer published world\n");
        h.stop();
        return false;
    }

    // (4) 後続 publish が正常に進む。
    auto nextLease = e.acquirePublishProducerLease();
    auto next = builder.buildRuntimePublishWorld(nextLease, nullptr, nullptr,
                                                 convo::TransitionPolicy::SmoothOnly, 0.0, false);
    if (! next)
    {
        std::fprintf(stderr, "P13: subsequent world build failed\n");
        h.stop();
        return false;
    }
    const auto nextResult = e.commitRuntimePublication(
        std::move(nextLease), std::move(next), AudioEngine::RegistrationContext::none(),
        convo::isr::DSPHandle::null());
    if (nextResult.stage != convo::PublishStageResult::Success
        || e.getLastCommittedPublicationSequence() <= afterSeq)
    {
        std::fprintf(stderr, "P13: subsequent publish did not recover\n");
        h.stop();
        return false;
    }

    std::printf("  [PASS] P13: stale idle world rejected (current mismatch), next publish recovered\n");
    h.stop();
    return true;
}

#if CONVOPEQ_ENABLE_TEST_HOOKS
struct TimerIdleRetryRaceState
{
    std::atomic<bool> hookEntered{false};
    std::atomic<bool> commitDone{false};
    std::atomic<int> hookCalls{0};
    std::atomic<bool> helperOk{false};
};

void timerIdleRetryRaceHook(void* ctx, int path)
{
    auto* state = static_cast<TimerIdleRetryRaceState*>(ctx);
    if (path != 1)
        return;
    if (state->hookCalls.fetch_add(1, std::memory_order_acq_rel) != 0)
        return;

    state->hookEntered.store(true, std::memory_order_release);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (! state->commitDone.load(std::memory_order_acquire)
           && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::yield();
    }
}
#endif

// ★ Issue #314 follow-up: idle publish が非同期 Reject された後、Deferred retry が
//   停止しないことを実際の Timer 経路・PublishExecutor・Receipt・Pin registry で確認する。
//   helper path の pin 取得後・build 直前に、fading を保持したまま current を再 publish し、
//   staleIdleBasis 単独（current mismatch なし）の Reject を作る。修正前は
//   baseline.idlePublishSequence が非ゼロのまま残り、Deferred が停止する。
bool checkP13DeferredRetryAfterReject()
{
#if !CONVOPEQ_ENABLE_TEST_HOOKS
    std::printf("  [SKIP] P13: deferred retry after reject (test hooks off)\n");
    return true;
#else
    AudioEngineHarness h;
    if (! h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();
    convo::isr::PublicationSequenceId fadingSeq = 0;
    std::uint64_t fadingUuid = 0;
    if (! irfixrLoadIRAndStartCrossfade(h, e, fadingSeq, fadingUuid))
    {
        std::fprintf(stderr, "P13 retry: crossfade setup failed\n");
        h.stop();
        return false;
    }

    if (! irfixrDriveTicksUntil(e, 30.0, [&] {
            return e.dspCrossfadeTelemetry().dspCrossfadeCompleted >= 1;
        }))
    {
        std::fprintf(stderr, "P13 retry: DSP crossfade did not complete\n");
        h.stop();
        return false;
    }

    // Deferred request を作る（P5 と同じ前提）。
    DeferredPublicationTestAccess::setFadingRuntimePresent(e, true);
    e.requestRebuild(convo::RebuildKind::Structural);
    const bool deferred = irfixrWaitUntil(30.0, [&] {
        return DeferredPublicationTestAccess::orchestrator(e).hasDeferredRequest();
    });
    DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
    if (! deferred)
    {
        std::fprintf(stderr, "P13 retry: deferred request was not created\n");
        h.stop();
        return false;
    }

    const auto* worldBefore = e.observePublishedWorld();
    if (worldBefore == nullptr || worldBefore->engine.current == nullptr
        || worldBefore->engine.fading == nullptr)
    {
        std::fprintf(stderr, "P13 retry: expected current/fading world\n");
        h.stop();
        return false;
    }

    auto* current = static_cast<AudioEngine::DSPCore*>(worldBefore->engine.current);
    auto* fading = static_cast<AudioEngine::DSPCore*>(worldBefore->engine.fading);
    const auto staleBasis = e.getLastCommittedPublicationSequence();
    const auto currentHandle = DeferredPublicationTestAccess::handleRuntime(e).create(current);
    if (currentHandle.isNull())
    {
        std::fprintf(stderr, "P13 retry: current handle missing\n");
        h.stop();
        return false;
    }

    TimerIdleRetryRaceState state;
    e.setIdlePublishBeforeBuildHookForTest(&timerIdleRetryRaceHook, &state);

    std::thread helper([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (! state.hookEntered.load(std::memory_order_acquire)
               && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (! state.hookEntered.load(std::memory_order_acquire))
        {
            state.commitDone.store(true, std::memory_order_release);
            return;
        }

        // fading を保持したまま current を再 publish し、sequence だけを進める。
        // idleMirror=true で既存の二重ガードを通す（current は一致する）。
        convo::RuntimeBuilder builder(e);
        auto helperLease = e.acquirePublishProducerLease();
        auto newer = builder.buildRuntimePublishWorld(
            helperLease, current, fading, convo::TransitionPolicy::SmoothOnly, 0.0, true);
        bool ok = false;
        if (newer != nullptr)
        {
            const auto result = e.commitRuntimePublication(
                std::move(helperLease),
                std::move(newer),
                AudioEngine::RegistrationContext::alreadyRegistered(currentHandle),
                convo::isr::DSPHandle::null(),
                0,
                true);
            ok = result.stage == convo::PublishStageResult::Success
                && e.getLastCommittedPublicationSequence() > staleBasis;
        }
        state.helperOk.store(ok, std::memory_order_release);
        state.commitDone.store(true, std::memory_order_release);
    });

    // Phase 1: 最初の idle publish が staleIdleBasis 単独で Reject され、Receipt で
    //   Pin が解放され、attempt の終端が記録されるまで駆動する。
    const bool rejected = irfixrDriveTicksUntil(e, 30.0, [&] {
        return state.hookCalls.load(std::memory_order_acquire) >= 1
            && e.staleIdleBasisRejectCountForTest() >= 1
            && e.pendingPublishPinCountForTest() == 0
            && e.idlePublishAttemptCompletedCountForTest() >= 1;
    });

    e.setIdlePublishBeforeBuildHookForTest(nullptr, nullptr);
    if (helper.joinable())
        helper.join();

    // Phase 2: 注入 commit により最初の Deferred request は stale discard される。
    //   その後の新しい rebuild 要求（次のイベント）で idle publish を再試行でき、
    //   fading が解消されることを確認する。baseline reset が無いとここで停止する。
    bool recovered = false;
    convo::isr::PublicationSequenceId phase3TargetPublicationSeq = 0;
    if (rejected && state.helperOk.load(std::memory_order_acquire))
    {
        DeferredPublicationTestAccess::setFadingRuntimePresent(e, true);
        e.requestRebuild(convo::RebuildKind::Structural);
        const bool deferredAgain = irfixrWaitUntil(30.0, [&] {
            return DeferredPublicationTestAccess::orchestrator(e).hasDeferredRequest();
        });
        DeferredPublicationTestAccess::setFadingRuntimePresent(e, false);
        if (deferredAgain)
        {
            recovered = irfixrDriveTicksUntil(e, 30.0, [&] {
                const auto* world = e.observePublishedWorld();
                const bool done = world != nullptr
                    && world->topology.fadingRuntimeUuid == 0
                    && ! DeferredPublicationTestAccess::orchestrator(e).hasDeferredRequest();
                if (done)
                    phase3TargetPublicationSeq = world->publication.sequenceId;
                return done;
            });
        }
    }

    // Phase 3: 再試行で fading が World から消えた後、保留 retire が Timer 経路で完了し、
    //   Phase 3 対象 publication の Receipt が完了し、pending publish pin が 0 になるまで
    //   有界タイムアウトで駆動する。タイムアウトは retired=false として FAIL。
    bool retired = false;
    if (recovered)
    {
        retired = irfixrDriveTicksUntil(e, 10.0, [&] {
            return e.pendingDspRetireCountForTest() == 0
                && e.pendingDspRetireCountersForTest().retiredByTimer >= 1
                && DeferredPublicationTestAccess::publishReceiptCompletedForTest(
                       e, phase3TargetPublicationSeq)
                && e.pendingPublishPinCountForTest() == 0;
        });
    }

    const auto pinCounters = e.pendingPublishPinCountersForTest();
    const auto* finalWorld = e.observePublishedWorld();
    const bool targetReceiptCompleted =
        DeferredPublicationTestAccess::publishReceiptCompletedForTest(
            e, phase3TargetPublicationSeq);
    const bool ok = rejected
        && recovered
        && retired
        && state.helperOk.load(std::memory_order_acquire)
        && finalWorld != nullptr
        && finalWorld->topology.fadingRuntimeUuid == 0
        && e.staleIdleBasisRejectCountForTest() >= 1
        && e.idleCurrentMismatchRejectCountForTest() == 0
        && e.pendingPublishPinCountForTest() == 0
        && pinCounters.releasedByReceipt >= 1
        && pinCounters.removedByEnqueueFailure == 0
        && e.idlePublishAttemptCompletedCountForTest() >= 1
        && e.dspCrossfadeTelemetry().idlePublishOnCompletion >= 2
        && phase3TargetPublicationSeq != 0
        && targetReceiptCompleted;

    if (! ok)
    {
        p0Diag("P13 retry", e);
        std::fprintf(stderr, "P13 retry: staleRequest=%d\n",
                     DeferredPublicationTestAccess::orchestrator(e).isDeferredRequestStale() ? 1 : 0);
        std::fprintf(stderr,
                     "P13 retry: rejected=%d recovered=%d retired=%d helper=%d fading=%llu "
                     "basisReject=%llu currentReject=%llu "
                     "pins=%zu receipt=%llu enqueueFail=%llu completed=%llu idlePublish=%llu "
                     "pendingRetire=%zu\n",
                     rejected ? 1 : 0,
                     recovered ? 1 : 0,
                     retired ? 1 : 0,
                     state.helperOk.load(std::memory_order_acquire) ? 1 : 0,
                     static_cast<unsigned long long>(
                         finalWorld != nullptr ? finalWorld->topology.fadingRuntimeUuid : 0),
                     static_cast<unsigned long long>(e.staleIdleBasisRejectCountForTest()),
                     static_cast<unsigned long long>(e.idleCurrentMismatchRejectCountForTest()),
                     e.pendingPublishPinCountForTest(),
                     static_cast<unsigned long long>(pinCounters.releasedByReceipt),
                     static_cast<unsigned long long>(pinCounters.removedByEnqueueFailure),
                     static_cast<unsigned long long>(e.idlePublishAttemptCompletedCountForTest()),
                     static_cast<unsigned long long>(
                         e.dspCrossfadeTelemetry().idlePublishOnCompletion),
                     e.pendingDspRetireCountForTest());
        h.stop();
        return false;
    }

    std::printf("  [PASS] P13: deferred retry recovered after staleIdleBasis reject "
                "(receipt pins=%llu, basisReject=%llu)\n",
                static_cast<unsigned long long>(pinCounters.releasedByReceipt),
                static_cast<unsigned long long>(e.staleIdleBasisRejectCountForTest()));
    h.stop();
    return true;
#endif
}

//==============================================================================
// ★ Issue #317-A (2026-12-15): 真の GlobalSnapshot fade inline 経路（tryCompleteFade ブロック）
//   pin 成功後・World build 直前の hook（path=2）で commit を注入し、staleIdleBasis /
//   idleCurrentMismatch の Reject と Receipt による Pin 解放を確認する。
//   helper 経路（tryPublishIdleWorldFireAndForget）の hook は path=1 のまま。
//==============================================================================
#if CONVOPEQ_ENABLE_TEST_HOOKS
class P17InlineTestAccess
{
public:
    // ★ Issue #317-A: GlobalSnapshot fade を生産の createSnapshotFromCurrentState()
    //   （= m_coordinator.startFade）で開始する。snapshot 内容を変えるため inputHeadroomGain
    //   だけを直接更新する（rebuild intent は発行しない）。
    static void startGlobalSnapshotFade(AudioEngine& e, std::uint64_t generation,
                                        double gain) noexcept
    {
        convo::publishAtomic(e.inputHeadroomGain, gain, std::memory_order_release);
        e.createSnapshotFromCurrentState(generation);
    }
};

struct P17InlineHookState
{
    AudioEngine* engine { nullptr };
    std::atomic<int> path1 { 0 };
    std::atomic<int> path2 { 0 };
    std::atomic<void*> current { nullptr };
    std::atomic<std::uint32_t> handleSlot { 0 };
    std::atomic<std::uint64_t> handleGeneration { 0 };
    std::atomic<bool> entered { false };
    std::atomic<bool> injectDone { false };
    std::atomic<bool> injectOk { false };
};

void p17InlineHook(void* ctx, int path)
{
    auto* s = static_cast<P17InlineHookState*>(ctx);
    if (path == 1) { s->path1.fetch_add(1, std::memory_order_acq_rel); return; }
    if (path != 2) return;
    if (s->path2.fetch_add(1, std::memory_order_acq_rel) != 0) return;
    if (s->engine != nullptr)
    {
        const auto* w = s->engine->observePublishedWorld();
        if (w != nullptr)
            s->current.store(w->engine.current, std::memory_order_release);
        const auto h = s->engine->dspHandleRuntime().getActiveRuntimeDSPHandle();
        s->handleSlot.store(h.slot, std::memory_order_release);
        s->handleGeneration.store(h.generation, std::memory_order_release);
    }
    s->entered.store(true, std::memory_order_release);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (! s->injectDone.load(std::memory_order_acquire)
           && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
}
#endif

bool checkP17InlineGlobalSnapshotFade(bool inject)
{
#if !CONVOPEQ_ENABLE_TEST_HOOKS
    std::printf("  [SKIP] P17 inline GlobalSnapshot fade (%s): test hooks off\n",
                inject ? "positive" : "negative");
    return true;
#else
    const char* const label = inject ? "positive" : "negative";
    AudioEngineHarness h;
    if (! h.start(48000.0, 512))
        return false;
    AudioEngine& e = h.engine();

    auto waitUntil = [&](double sec, const std::function<bool()>& pred) {
        const auto deadline = std::chrono::steady_clock::now()
                            + std::chrono::duration<double>(sec);
        while (std::chrono::steady_clock::now() < deadline)
        {
            DeferredPublicationTestAccess::driveFullTimerTick(e);
            if (pred()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return pred();
    };

    if (! waitUntil(20.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->engine.current != nullptr && ! e.isFading()
                && e.getLastCreatedEqHashForDebug() != 0;
        }))
    {
        std::fprintf(stderr, "P17 %s: precondition failed: no settled current world/snapshot\n", label);
        h.stop();
        return false;
    }

    // 初期 structural rebuild の完了を待つ: current / active handle が同一のまま
    // 数十 tick 連続し、pending retire が 0 であることを安定条件にする。
    {
        auto* stableCurrent = e.observePublishedWorld()->engine.current;
        auto stableHandle = e.dspHandleRuntime().getActiveRuntimeDSPHandle();
        int stableTicks = 0;
        bool stable = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < deadline)
        {
            DeferredPublicationTestAccess::driveFullTimerTick(e);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            const auto* w = e.observePublishedWorld();
            const auto h = e.dspHandleRuntime().getActiveRuntimeDSPHandle();
            const bool same = w != nullptr && w->engine.current != nullptr
                && w->engine.current == stableCurrent && h == stableHandle
                && ! e.isFading() && e.pendingDspRetireCountForTest() == 0
                && e.getLastCreatedEqHashForDebug() != 0;
            if (same)
            {
                if (++stableTicks >= 30) { stable = true; break; }
            }
            else
            {
                stableTicks = 0;
                stableCurrent = (w != nullptr) ? w->engine.current : nullptr;
                stableHandle = h;
            }
        }
        if (! stable)
        {
            std::fprintf(stderr, "P17 %s: invalid run: world did not stabilize\n", label);
            h.stop();
            return false;
        }
    }

    const auto* w0 = e.observePublishedWorld();
    auto* const current = static_cast<AudioEngine::DSPCore*>(w0->engine.current);
    const std::uint64_t snapshotGeneration = w0->generation;
    const bool irNotLoaded = ! w0->dspProjection.irLoaded;
    const auto activeHandle = e.dspHandleRuntime().getActiveRuntimeDSPHandle();
    const auto resolved = e.dspHandleRuntime().resolve(activeHandle);
    const bool handleOk = ! activeHandle.isNull()
        && resolved.valid && ! resolved.isStale
        && static_cast<const void*>(resolved.instance) == static_cast<const void*>(current);
    const std::size_t pendingRetire0 = e.pendingDspRetireCountForTest();
    if (! irNotLoaded || ! handleOk || pendingRetire0 != 0)
    {
        std::fprintf(stderr,
                     "P17 %s: precondition failed: irNotLoaded=%d handleOk=%d pendingRetire=%zu\n",
                     label, irNotLoaded ? 1 : 0, handleOk ? 1 : 0, pendingRetire0);
        h.stop();
        return false;
    }

    // fadeSamples >= blockSize (512)。GlobalSnapshot fade をこの値で開始させる。
    constexpr int kFadeSamples = 2048;
    e.setEQFadeSamples(kFadeSamples);

    const auto seqBefore = e.getLastCommittedPublicationSequence();
    const auto stale0 = e.staleIdleBasisRejectCountForTest();
    const auto mism0 = e.idleCurrentMismatchRejectCountForTest();
    const auto pin0 = e.pendingPublishPinCountersForTest();
    const std::size_t pending0 = e.pendingPublishPinCountForTest();
    (void) pending0;

    P17InlineHookState st;
    st.engine = &e;
    e.setIdlePublishBeforeBuildHookForTest(&p17InlineHook, &st);

    // GlobalSnapshot fade を開始する（Audio Thread が advanceFade し、Timer の
    // tryCompleteFade が true を返して inline 経路へ入る）。
    P17InlineTestAccess::startGlobalSnapshotFade(e, snapshotGeneration, 0.25);
    if (! e.isFading())
    {
        std::fprintf(stderr, "P17 %s: precondition failed: GlobalSnapshot fade did not start\n", label);
        e.setIdlePublishBeforeBuildHookForTest(nullptr, nullptr);
        h.stop();
        return false;
    }

    std::thread injector([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (! st.entered.load(std::memory_order_acquire)
               && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (! st.entered.load(std::memory_order_acquire))
        {
            st.injectDone.store(true, std::memory_order_release);
            return;
        }
        if (inject)
        {
            // ★ ASan 対策: 競合 rebuild で旧 current が退役済みになり得るため、
            //   hook 時点で pin された current と active handle を使う。
            auto* hookCurrent = static_cast<AudioEngine::DSPCore*>(
                st.current.load(std::memory_order_acquire));
            const convo::isr::DSPHandle hookHandle {
                st.handleSlot.load(std::memory_order_acquire),
                st.handleGeneration.load(std::memory_order_acquire) };
            bool ok = false;
            if (hookCurrent != nullptr && ! hookHandle.isNull())
            {
                convo::RuntimeBuilder builder(e);
                auto hookLease = e.acquirePublishProducerLease();
                auto newer = builder.buildRuntimePublishWorld(
                    hookLease, hookCurrent, nullptr, convo::TransitionPolicy::SmoothOnly, 0.0, false);
                if (newer != nullptr)
                {
                    const auto r = e.commitRuntimePublication(
                        std::move(hookLease),
                        std::move(newer),
                        AudioEngine::RegistrationContext::alreadyRegistered(hookHandle),
                        convo::isr::DSPHandle::null(), 0, true);
                    ok = r.stage == convo::PublishStageResult::Success
                        && e.getLastCommittedPublicationSequence() > seqBefore;
                }
            }
            st.injectOk.store(ok, std::memory_order_release);
        }
        st.injectDone.store(true, std::memory_order_release);
    });

    bool sawFading = false;
    bool hookFired = false;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 400; ++i)
    {
        DeferredPublicationTestAccess::driveFullTimerTick(e);
        if (e.isFading()) sawFading = true;
        if (st.path2.load(std::memory_order_acquire) >= 1
            && st.injectDone.load(std::memory_order_acquire))
        {
            hookFired = true;
            break;
        }
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 20.0)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    e.setIdlePublishBeforeBuildHookForTest(nullptr, nullptr);
    if (injector.joinable())
        injector.join();

    if (! hookFired)
    {
        std::fprintf(stderr,
                     "P17 %s: invalid run: inline hook path=2 not reached (path1=%d path2=%d sawFading=%d)\n",
                     label, st.path1.load(), st.path2.load(), sawFading ? 1 : 0);
        h.stop();
        return false;
    }

    bool released = false;
    for (int i = 0; i < 2000; ++i)
    {
        const auto p = e.pendingPublishPinCountersForTest();
        if (p.releasedByReceipt > pin0.releasedByReceipt
            && e.pendingPublishPinCountForTest() == 0)
        {
            released = true;
            break;
        }
        DeferredPublicationTestAccess::driveFullTimerTick(e);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    const auto pin1 = e.pendingPublishPinCountersForTest();
    const auto stale1 = e.staleIdleBasisRejectCountForTest();
    const auto mism1 = e.idleCurrentMismatchRejectCountForTest();
    const auto seqAfter = e.getLastCommittedPublicationSequence();
    const int path1 = st.path1.load();
    const int path2 = st.path2.load();
    const bool injectOk = inject ? st.injectOk.load() : true;

    // ★ Issue #317-A: Positive は Reject + Receipt Pin 解放後に 2 回目の GlobalSnapshot
    //   fade を実行し、注入 commit 1 回分とは別に、後続 idle publish が公開 World の
    //   publication.sequenceId をさらに前進させることを確認する。
    bool recoveryOk = true;
    std::uint64_t recoverySeq = seqAfter;
    auto stale2 = stale1;
    auto mism2 = mism1;
    int recoveryTicks = 0;
    if (inject)
    {
        recoveryOk = false;
        const auto* wBeforeRecovery = e.observePublishedWorld();
        if (wBeforeRecovery != nullptr && wBeforeRecovery->engine.current != nullptr)
        {
            const std::uint64_t recoveryGeneration = wBeforeRecovery->generation;
            const auto worldSeqBeforeRecovery = wBeforeRecovery->publication.sequenceId;
            e.setEQFadeSamples(kFadeSamples);
            P17InlineTestAccess::startGlobalSnapshotFade(e, recoveryGeneration, 0.125);
            if (e.isFading())
            {
                const auto recoveryDeadline = std::chrono::steady_clock::now()
                                            + std::chrono::seconds(20);
                while (std::chrono::steady_clock::now() < recoveryDeadline)
                {
                    DeferredPublicationTestAccess::driveFullTimerTick(e);
                    ++recoveryTicks;
                    const auto* w = e.observePublishedWorld();
                    const auto curSeq = (w != nullptr)
                        ? w->publication.sequenceId : 0;
                    if (curSeq > worldSeqBeforeRecovery
                        && e.pendingPublishPinCountForTest() == 0)
                    {
                        recoverySeq = curSeq;
                        recoveryOk = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            }
        }
        stale2 = e.staleIdleBasisRejectCountForTest();
        mism2 = e.idleCurrentMismatchRejectCountForTest();
        recoveryOk = recoveryOk && recoverySeq > seqAfter
            && e.pendingPublishPinCountForTest() == 0
            && stale2 == stale1
            && mism2 == mism1;
    }

    const bool commonOk = path2 >= 1 && path1 == 0 && injectOk && released
        && (pin1.releasedByReceipt - pin0.releasedByReceipt) >= 1
        && (pin1.removedByEnqueueFailure - pin0.removedByEnqueueFailure) == 0
        && e.pendingPublishPinCountForTest() == 0
        && seqAfter > seqBefore;
    const bool ok = inject
        ? (commonOk && (stale1 - stale0) >= 1 && (mism1 - mism0) == 0 && recoveryOk)
        : (commonOk && (stale1 - stale0) == 0 && (mism1 - mism0) == 0);

    std::printf("  [%s] P17 inline GlobalSnapshot fade %s: path1=%d path2=%d sawFading=%d "
                "commitDelta=%llu staleDelta=%llu mismatchDelta=%llu releasedByReceipt=%llu "
                "removedByEnqueue=%llu pins=%zu recoverySeqDelta=%llu recoveryTicks=%d "
                "recoveryStaleDelta=%llu recoveryMismatchDelta=%llu\n",
                ok ? "PASS" : "FAIL", label, path1, path2, sawFading ? 1 : 0,
                static_cast<unsigned long long>(seqAfter - seqBefore),
                static_cast<unsigned long long>(stale1 - stale0),
                static_cast<unsigned long long>(mism1 - mism0),
                static_cast<unsigned long long>(pin1.releasedByReceipt - pin0.releasedByReceipt),
                static_cast<unsigned long long>(pin1.removedByEnqueueFailure - pin0.removedByEnqueueFailure),
                e.pendingPublishPinCountForTest(),
                static_cast<unsigned long long>(recoverySeq - seqAfter), recoveryTicks,
                static_cast<unsigned long long>(stale2 - stale1),
                static_cast<unsigned long long>(mism2 - mism1));
    if (inject && ! recoveryOk)
    {
        std::fprintf(stderr,
                     "P17 positive: recovery after reject failed (seqAfter=%llu recoverySeq=%llu "
                     "pins=%zu staleDelta=%llu mismatchDelta=%llu)\n",
                     static_cast<unsigned long long>(seqAfter),
                     static_cast<unsigned long long>(recoverySeq),
                     e.pendingPublishPinCountForTest(),
                     static_cast<unsigned long long>(stale2 - stale1),
                     static_cast<unsigned long long>(mism2 - mism1));
    }
    h.stop();
    return ok;
#endif
}

// ★ Timer residual UAF (Issue #313): 両経路の basis 管理順序を固定する。
//   basis は Reader の World 取得より前、previousSequenceId の上書きは build 後・seq 取得前、
//   enqueue は idleMirror=true（第5引数）で呼ぶ。動的競合テストは Executor 側で別途行う。
bool checkTimerIdleBasisOrdering()
{
    std::string src;
    if (! readProductionSource("src/audioengine/AudioEngine.Timer.cpp", src))
        return false;

    const auto compact = [](std::string s)
    {
        std::string out;
        out.reserve(s.size());
        for (char c : s)
        {
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n')
                out.push_back(c);
        }
        return out;
    };

    const auto checkBlock = [&](const char* label,
                                const std::string& block) -> bool
    {
        const auto basisPos = block.find("const auto idleBasisSequence = getLastCommittedPublicationSequence();");
        const auto readerPos = block.find("const convo::RuntimeReaderContext fadeCtx");
        const auto buildPos = block.find("buildRuntimePublishWorld(");
        const auto assignPos = block.find("worldOwner->publication.previousSequenceId = idleBasisSequence;");
        const auto seqPos = block.find("const auto seq = worldOwner->publication.sequenceId;");
        const auto enqueuePos = block.find("enqueueRuntimePublicationFireAndForget(");

        if (basisPos == std::string::npos || readerPos == std::string::npos
            || buildPos == std::string::npos || assignPos == std::string::npos
            || seqPos == std::string::npos || enqueuePos == std::string::npos)
        {
            std::fprintf(stderr, "P13: %s basis/reader/build/assign/enqueue marker missing\n", label);
            return false;
        }
        if (! (basisPos < readerPos))
        {
            std::fprintf(stderr, "P13: %s basis must be captured before the reader world\n", label);
            return false;
        }
        if (! (buildPos < assignPos && assignPos < seqPos))
        {
            std::fprintf(stderr, "P13: %s previousSequenceId must be set after build and before seq\n", label);
            return false;
        }

        const auto callEnd = block.find(");", enqueuePos);
        if (callEnd == std::string::npos)
        {
            std::fprintf(stderr, "P13: %s enqueue call end missing\n", label);
            return false;
        }
        const auto call = compact(block.substr(enqueuePos, callEnd + 2 - enqueuePos));
        // ★ Issue #328 候補1A: Lease + LeasedPublishWorld を消費し、失敗時 Pin remove
        //   callback を Lease 内で実行する。idleMirror=true の契約は維持する。
        if (call.find("std::move(lease),std::move(worldOwner)") == std::string::npos
            || call.find("DSPHandle::null(),0,true,cleanupFn,&cleanupCtx)") == std::string::npos)
        {
            std::fprintf(stderr, "P13: %s enqueue must pass Lease-bound world and idleMirror=true with cleanup\n", label);
            return false;
        }
        return true;
    };

    const auto helperPos = src.find("AudioEngine::tryPublishIdleWorldFireAndForget(");
    const auto helperEnd = src.find("void AudioEngine::driveDspCrossfadeTickForTestNonRt()", helperPos);
    if (helperPos == std::string::npos || helperEnd == std::string::npos || helperEnd <= helperPos)
    {
        std::fprintf(stderr, "P13: Timer helper block missing\n");
        return false;
    }
    if (! checkBlock("helper", src.substr(helperPos, helperEnd - helperPos)))
        return false;

    // ★ PR-2: helper の予約 → hook → Pin 登録 → bind の順序とロールバック境界。
    {
        const auto helperBlock = src.substr(helperPos, helperEnd - helperPos);
        const auto gatePos = helperBlock.find("idlePublishAttemptGateMutex_");
        const auto guardPos = helperBlock.find("IdlePublishReservationGuard reservationGuard");
        const auto pinPos = helperBlock.find("auto pin = tryPinDSPHandle(");
        const auto hookPos = helperBlock.find("idlePublishBeforeBuildHook");
        const auto insertPos = helperBlock.find("pendingPublishPins_.tryInsert (seq, pin, pinToken)");
        const auto bindPos = helperBlock.find("idlePublishAttempts_.bindPending(");
        const auto commitPos = helperBlock.find("reservationGuard.commit()");
        const auto bindRejectPos = helperBlock.find("EnqueuedNewBindRejected");
        if (gatePos == std::string::npos || guardPos == std::string::npos
            || pinPos == std::string::npos
            || hookPos == std::string::npos || insertPos == std::string::npos
            || bindPos == std::string::npos || commitPos == std::string::npos
            || bindRejectPos == std::string::npos)
        {
            std::fprintf(stderr, "P13: helper PR-2 reservation/hook/insert/bind markers missing\n");
            return false;
        }
        if (! (gatePos < guardPos && guardPos < pinPos && guardPos < hookPos))
        {
            std::fprintf(stderr, "P13: helper must reserve under Gate before pin/hook/Lease\n");
            return false;
        }
        if (! (insertPos < bindPos))
        {
            std::fprintf(stderr, "P13: helper must tryInsert Pin before bindPending\n");
            return false;
        }
        if (! (bindPos < commitPos && commitPos < bindRejectPos))
        {
            std::fprintf(stderr, "P13: helper commits reservation only on bound success path\n");
            return false;
        }
        if (helperBlock.find("releaseByToken") == std::string::npos
            || helperBlock.find("hasSequenceConflict(seq)") == std::string::npos)
        {
            std::fprintf(stderr, "P13: helper must keep token cleanup and sequence conflict check\n");
            return false;
        }
    }

    const auto inlinePos = src.find("// Phase4: フェード完了時の RuntimeGraph を idle 状態へ同期する。");
    const auto inlineEnd = src.find("// Guard B 解放", inlinePos);
    if (inlinePos == std::string::npos || inlineEnd == std::string::npos || inlineEnd <= inlinePos)
    {
        std::fprintf(stderr, "P13: Timer inline block missing\n");
        return false;
    }
    if (! checkBlock("inline", src.substr(inlinePos, inlineEnd - inlinePos)))
        return false;

    std::printf("  [PASS] P13: Timer idle publish basis ordering (helper + inline)\n");
    return true;
}

} // namespace

int runPhase5IRFixRTests()
{
    bool ok = true;

    if (! checkP7SourceContracts())
    {
        std::fprintf(stderr, "FAIL: P7 source contracts\n");
        ok = false;
    }
    if (! checkTimerIdleBasisOrdering())
    {
        std::fprintf(stderr, "FAIL: P13 Timer idle publish basis ordering\n");
        ok = false;
    }
    if (! checkP13StaleIdleWorldRejected())
    {
        std::fprintf(stderr, "FAIL: P13 stale idle world rejection\n");
        ok = false;
    }
    if (! checkP5IdlePublishAndTimerRetire())
    {
        std::fprintf(stderr, "FAIL: P5 idle publish + Timer retire\n");
        ok = false;
    }
    if (! checkP6RegistrationFailureRetry())
    {
        std::fprintf(stderr, "FAIL: P6 registration failure retry\n");
        ok = false;
    }
    if (! checkP8DeferredWakeAfterIdlePublish())
    {
        std::fprintf(stderr, "FAIL: P8 deferred wake after idle publish\n");
        ok = false;
    }
    if (! checkP0ConvolverNotificationAfterIdlePublish())
    {
        std::fprintf(stderr, "FAIL: A2 convolver notification after idle publish\n");
        ok = false;
    }
    if (! checkP0DeferredSequenceStaleReevaluation())
    {
        std::fprintf(stderr, "FAIL: C1 deferred sequence-stale re-evaluation\n");
        ok = false;
    }
    if (! checkP9ProductionSequenceStaleE2E())
    {
        std::fprintf(stderr, "FAIL: P9 production sequence-stale E2E\n");
        ok = false;
    }
    if (! checkP10EffectiveSequenceContract())
    {
        std::fprintf(stderr, "FAIL: P10 effective sequence contract\n");
        ok = false;
    }
    if (! checkP11IrLoadNoticeRetention())
    {
        std::fprintf(stderr, "FAIL: P11 IR-load notice retention\n");
        ok = false;
    }
    if (! checkP12ReevaluationLimit())
    {
        std::fprintf(stderr, "FAIL: P12 re-evaluation limit\n");
        ok = false;
    }

    if (ok)
        std::printf("Phase5IRFixRTests: PASS (P5/P6/P7/P8/P9/P10/P11/P12/P13/P0)\n");
    return ok ? 0 : 1;
}


int runPhase5Gate3CrossfadeTests()
{
    bool ok = true;

    if (! checkP1CompletionAuthority())
    {
        std::fprintf(stderr, "FAIL: P1 completion authority\n");
        ok = false;
    }
    if (! checkP2SafeAbort())
    {
        std::fprintf(stderr, "FAIL: P2 safe abort\n");
        ok = false;
    }
    if (! checkP3PendingDspRetireRegistry())
    {
        std::fprintf(stderr, "FAIL: P3 pending DSP retire registry\n");
        ok = false;
    }
    if (! checkP4StructuralContracts())
    {
        std::fprintf(stderr, "FAIL: P4 structural contracts\n");
        ok = false;
    }
    if (! checkTimerIdleBasisOrdering())
    {
        std::fprintf(stderr, "FAIL: P13 Timer idle publish basis ordering\n");
        ok = false;
    }
    if (! checkP13StaleIdleWorldRejected())
    {
        std::fprintf(stderr, "FAIL: P13 stale idle world rejection\n");
        ok = false;
    }
    if (! checkP13DeferredRetryAfterReject())
    {
        std::fprintf(stderr, "FAIL: P13 deferred retry after reject\n");
        ok = false;
    }
    if (! checkP17InlineGlobalSnapshotFade(true))
    {
        std::fprintf(stderr, "FAIL: P17 inline GlobalSnapshot fade positive\n");
        ok = false;
    }
    if (! checkP17InlineGlobalSnapshotFade(false))
    {
        std::fprintf(stderr, "FAIL: P17 inline GlobalSnapshot fade negative\n");
        ok = false;
    }

    if (ok)
        std::printf("Phase5Gate3CrossfadeTests: PASS (P1/P2/P3/P4/P13)\n");
    return ok ? 0 : 1;
}
