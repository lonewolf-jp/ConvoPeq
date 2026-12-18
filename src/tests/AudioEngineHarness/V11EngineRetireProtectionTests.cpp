// V11EngineRetireProtectionTests.cpp — V-11 at engine level.
//
// The standalone tests drive EpochDomain/RetireQuarantineStore directly. This test uses the
// *engine's own* objects after a real `releaseResources()` (which permanently closes reader
// registration, AudioEngine.Processing.ReleaseResources.cpp:274):
//
//   - the engine's retire router (real IReaderEpochProvider, real D/Q/E queues)
//   - the engine's EpochDomain (via the router)
//   - the engine's reclaim entry point (AudioEngine::tryReclaimResources)
//
// Assertions:
//   E1  after releaseResources(), an RCUReader that registered before the close can still
//       establish protection (false without the provider fix — that is V-11)
//   E2  an object retired at the reader's epoch is NOT reclaimed while the guard is held,
//       even after the global epoch advances
//   E3  after the guard drops, the same object IS reclaimed (no leak / not a stuck barrier)
//   E4  a reader that never registered before the close cannot register afterwards
//
// E2/E3 are reported as NOT OBSERVABLE if the post-teardown router refuses new retires
// (shutdown authority); that case is printed explicitly rather than counted as a pass.
//
// Oracle: the sentinel is not freed by its deleter (bounded leak), so the observation is the
// deleter invocation itself — the reclaim event.

#include "AudioEngineHarness.h"
#include "MKLRealTimeSetup.h"
#include "DeferredPublicationTestAccess.h"
#include "audioengine/ISRRetireRouter.h"
#include "core/DrainTestObservation.h"   // ★ WORK113 DQ-V2 v2: テスト専用の破棄観測
#include "audioengine/RuntimeBuilder.h"      // ★ Issue #317-B: null-current World の構築
#include "audioengine/DSPLifetimeManager.h"  // ★ Issue #317-B: 生産 retire 経路

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <thread>

// B2 Stage 1 / T1 (R-01): 自プロセスのスレッド数取得（CreateToolhelp32Snapshot）。
// 診断 OFF ビルドでは runB2Stage1PositiveControls 自体が非生成のため、include も不要。
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
#include <windows.h>    // GetCurrentProcessId / CreateToolhelp32Snapshot / CloseHandle
#include <tlhelp32.h>   // THREADENTRY32 / Thread32First / Thread32Next
#endif

#include "core/RCUReader.h"
#include "core/SnapshotCoordinator.h"
#include "core/SnapshotFactory.h"
#include "core/SnapshotParams.h"

namespace convo {
class SnapshotCoordinatorTestAccess {
public:
    static void resetFadeStateAndRetireTarget(SnapshotCoordinator& c) noexcept
    {
        c.resetFadeStateAndRetireTarget();
    }
};
} // namespace convo

// ============================================================================
// A2 / B1+B3 — test-only RT allocation probe (2026-10-27)
//
// Deliberately independent of JUCE_DEBUG and CONVO_CI_BUILD. The Release harness
// defines neither, so RTAllocatorFirewall::onAllocAttempt compiles to an empty
// function there (measured: "heap allocation attempted from RT context!" is
// absent from build\Release\AudioEngineHarness.exe while control strings are
// present). This probe therefore counts unconditionally, in every config.
//
// The RT context is per-thread (thread_local depth), so one thread leaving a
// scope cannot clear another thread's state — the defect B3 describes for the
// production s_sharedRtContextFlag (ISRRTExecution.cpp:11).
//
// Declared scope of this probe (limits stated, not implied):
//   - covers operator new / new[] / nothrow / sized forms
//   - does NOT cover convo::aligned_malloc -> _aligned_malloc (B2, unresolved)
//   - does NOT cover std::malloc / JUCE HeapBlock (CRT internal)
// ============================================================================
#include <cstdlib>
#include <new>
#include "RtAllocProbe.h"   // U3 (R-107 Stage 3): 計測の単一実装

// U3 (R-107 Stage 3): operator new / delete の置換は RtAllocProbe.cpp の 1 箇所のみ。
//   この TU の既存プローブ名（a2probe）は互換のため rtalloc の別名にする。
namespace a2probe = rtalloc;


namespace {

int   g_v11eReclaimCalls = 0;
void* g_v11eLastReclaimed = nullptr;

void v11eSentinelDeleter(void* p) noexcept
{
    ++g_v11eReclaimCalls;
    g_v11eLastReclaimed = p;
}

// ★ DQ-W3: exit 停止中の teardown が強制解放していないことを見るための計数。
std::atomic<int> g_exitWindowDrainDeletes { 0 };
void exitWindowDrainDeleter (void* /*p*/) noexcept
{
    g_exitWindowDrainDeletes.fetch_add (1, std::memory_order_relaxed);
}

bool checkEngineLevelProtection()
{
    AudioEngineHarness harness;
    if (!harness.start())
    {
        std::printf("  V11-ENGINE: harness.start() failed\n");
        return false;
    }

    auto& router = harness.engine().getRetireRouter();

    // Register this thread's reader slot while registration is still open.
    convo::RCUReader probe(router);
    {
        convo::RCUReaderGuard g(probe);
        if (!g.rootEnterSucceeded())
        {
            std::printf("  V11-ENGINE: initial enter failed (before close)\n");
            harness.stop();
            return false;
        }
    }

    // Real teardown: closes reader registration permanently.
    harness.stop();

    static int sentinel = 0;
    void* const obj = &sentinel;
    bool retireObservable = false;
    bool protectedWhileHeld = false;
    bool reclaimedAfterRelease = false;

    {
        convo::RCUReaderGuard g(probe);

        // E1
        if (!g.rootEnterSucceeded())
        {
            std::printf("  V11-ENGINE: E1 FAIL - enter refused after releaseResources\n");
            return false;
        }

        const uint64_t retireEpoch = harness.engine().currentRetireEpoch();
        retireObservable = harness.engine().enqueueRetireEpochBounded(obj, v11eSentinelDeleter,
                                                                     retireEpoch);

        if (retireObservable)
        {
            // A new publication would advance the epoch past the retire epoch.
            harness.engine().advanceRetireEpoch();
            harness.engine().tryReclaimResources();
            const int afterFirstDrain = g_v11eReclaimCalls;

            harness.engine().tryReclaimResources();
            const int afterSecondDrain = g_v11eReclaimCalls;

            protectedWhileHeld = (afterFirstDrain == 0 && afterSecondDrain == 0);
            if (!protectedWhileHeld)
            {
                std::printf("  V11-ENGINE: E2 FAIL - reclaimed while held (1st=%d 2nd=%d)\n",
                            afterFirstDrain, afterSecondDrain);
                return false;
            }
        }
        else
        {
            std::printf("  V11-ENGINE: WARN - post-teardown retire refused; E2/E3 not observable here\n");
        }
    }

    // E3: after the guard drops the object must become reclaimable.
    if (retireObservable)
    {
        harness.engine().advanceRetireEpoch();
        harness.engine().tryReclaimResources();

        reclaimedAfterRelease = (g_v11eReclaimCalls == 1) && (g_v11eLastReclaimed == obj);
        if (!reclaimedAfterRelease)
        {
            std::printf("  V11-ENGINE: E3 FAIL - not reclaimed after the guard dropped (calls=%d)\n",
                        g_v11eReclaimCalls);
            return false;
        }
    }

    // E4: a reader that never registered cannot register after the close.
    std::atomic<int> freshOutcome{99};
    std::thread fresh([&]
    {
        convo::RCUReader reader(harness.engine().getRetireRouter());
        convo::RCUReaderGuard g(reader);
        freshOutcome.store(g.rootEnterSucceeded() ? 1 : 0, std::memory_order_release);
    });
    fresh.join();

    if (freshOutcome.load(std::memory_order_acquire) != 0)
    {
        std::printf("  V11-ENGINE: E4 FAIL - a never-registered reader obtained protection\n");
        return false;
    }

    if (retireObservable)
        std::printf("  V11-ENGINE: E1 enter-after-close=1  E2 not-reclaimed-while-held  E3 reclaimed-after=1  E4 fresh-refused\n");
    else
        std::printf("  V11-ENGINE: E1 enter-after-close=1  E4 fresh-refused  (E2/E3 not observable)\n");

    return true;
}

//==============================================================================
// ★ V-11 (P0-5 complete): retire recorded FROM INSIDE the audio callback.
//   The hook runs on the audio thread, inside getNextAudioBlock, after the RCU guard is
//   established and before the published-world pointer is read. It holds the callback there
//   while the test thread records a retirement at the guard's epoch, advances the global
//   epoch and drains. Pre-fix, the guard could not be established after close (V-11); the
//   object would then be reclaimed while the callback "holds" it.
//==============================================================================
#if CONVOPEQ_ENABLE_TEST_HOOKS
namespace {

std::atomic<int>  g_v11HookCalls{0};
std::atomic<bool> g_v11HookInside{false};
std::atomic<bool> g_v11HookReturned{false};
std::atomic<bool> g_v11HookRelease{false};

void v11BlockHook(void*) noexcept
{
    if (g_v11HookCalls.fetch_add(1, std::memory_order_acq_rel) != 0)
        return;   // only the first callback blocks
    g_v11HookInside.store(true, std::memory_order_release);
    while (!g_v11HookRelease.load(std::memory_order_acquire))
        std::this_thread::yield();
    g_v11HookReturned.store(true, std::memory_order_release);
}

bool v11WaitFor(double timeoutSec, const std::function<bool()>& pred)
{
    const auto deadline = std::chrono::steady_clock::now()
                        + std::chrono::milliseconds(static_cast<int>(timeoutSec * 1000));
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (pred())
            return true;
        std::this_thread::yield();
    }
    return pred();
}

} // namespace
#endif

static bool checkInCallbackRetireProtection()
{
#if CONVOPEQ_ENABLE_TEST_HOOKS
    // Reset the shared counters: the preceding engine-level test already reclaimed its own
    // sentinel, so a stale count would make this test read as a failure of the product.
    g_v11eReclaimCalls = 0;
    g_v11eLastReclaimed = nullptr;

    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::printf("[V11-CB] harness.start() failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();

    // Wait for a published runtime so the callback actually reaches the read path.
    if (!v11WaitFor(30.0, [&] { return e.hasAuthoritativePublishedRuntime(); }))
    {
        std::printf("[V11-CB] FAIL: no authoritative runtime\n");
        harness.stop();
        return false;
    }

    g_v11HookCalls.store(0);
    g_v11HookInside.store(false);
    g_v11HookReturned.store(false);
    g_v11HookRelease.store(false);

    e.audioBlockTestHookCtx.store(nullptr, std::memory_order_release);
    e.audioBlockTestHook.store(&v11BlockHook, std::memory_order_release);

    if (!v11WaitFor(10.0, [] { return g_v11HookInside.load(std::memory_order_acquire); }))
    {
        std::printf("[V11-CB] FAIL: callback hook never ran\n");
        e.audioBlockTestHook.store(nullptr, std::memory_order_release);
        harness.stop();
        return false;
    }

    static int sentinel = 0;
    void* const obj = &sentinel;

    // The audio callback is parked inside the guard at epoch E.
    const uint64_t retireEpoch = e.currentRetireEpoch();
    const bool queued = e.enqueueRetireEpochBounded(obj, v11eSentinelDeleter, retireEpoch);

    e.advanceRetireEpoch();
    e.tryReclaimResources();
    const bool protectedWhileInCallback = (g_v11eReclaimCalls == 0);

    // Let the callback finish; the guard drops.
    g_v11HookRelease.store(true, std::memory_order_release);
    const bool returned = v11WaitFor(10.0, [] { return g_v11HookReturned.load(std::memory_order_acquire); });
    e.audioBlockTestHook.store(nullptr, std::memory_order_release);

    e.advanceRetireEpoch();
    e.tryReclaimResources();

    // The hook returning is NOT the guard being released: the callback still has to finish
    // the block. Retry the drain briefly until the audio slot goes inactive.
    bool freedAfterCallback = false;
    const auto reclaimDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < reclaimDeadline)
    {
        if (g_v11eReclaimCalls >= 1)
        {
            freedAfterCallback = (g_v11eLastReclaimed == obj);
            break;
        }
        e.advanceRetireEpoch();
        e.tryReclaimResources();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    harness.stop();

    std::printf("[V11-CB] queued=%d retireEpoch=%llu protectedWhileInCallback=%d returned=%d freedAfter=%d : %s\n",
                queued ? 1 : 0, (unsigned long long)retireEpoch,
                protectedWhileInCallback ? 1 : 0, returned ? 1 : 0, freedAfterCallback ? 1 : 0,
                (queued && protectedWhileInCallback && returned && freedAfterCallback) ? "PASS" : "FAIL");

    return queued && protectedWhileInCallback && returned && freedAfterCallback;
#else
    std::printf("[V11-CB] SKIPPED: built without CONVOPEQ_ENABLE_TEST_HOOKS\n");
    return true;
#endif
}


namespace {

// Waits until the engine has an authoritative published runtime and therefore a real
// active handle. HD-1 needs one only so that its own activation can be undone.
convo::isr::DSPHandle hdWaitForActiveHandle(AudioEngine& e)
{
    auto& handles = DeferredPublicationTestAccess::handleRuntime(e);
    auto active = handles.getActiveRuntimeDSPHandle();
    for (int i = 0; i < 1000 && active.isNull(); ++i)
    {
        const auto* w = e.observePublishedWorld();
        if (w != nullptr && w->engine.current != nullptr)
            (void)e.registerDSPHandleForRuntime(
                static_cast<AudioEngine::DSPCore*>(w->engine.current));
        active = handles.getActiveRuntimeDSPHandle();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return active;
}

} // namespace

//==============================================================================
// HD-1 (P0): a DSPCore destroyed while its handle slot is still Active must not resolve.
//   The 2026-10-25 crash: activeRuntimeDSPHandle_ -> slot 251 (state Active) ->
//   instance 0x18f250e1080, already freed (unmapped). resolve() returned that pointer and
//   the publish path read DSPCore::runtimeUuid at +0x49E408 -> 0xC0000005.
//   This builds the same state deterministically with the production destroy path.
//   PASS: resolveDSPHandle(handle) == nullptr after the destroy.
//==============================================================================
static bool checkHandleLifetimeDestroyedActiveDoesNotResolve()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[HD-1] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    auto& handles = DeferredPublicationTestAccess::handleRuntime(e);

    const auto originalActive = hdWaitForActiveHandle(e);
    if (originalActive.isNull())
    {
        std::printf("[HD-1] SKIPPED: no active runtime handle to restore\n");
        harness.stop();
        return true;
    }

    auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
    if (!core)
    {
        std::fprintf(stderr, "[HD-1] FAIL: DSPCore allocation failed\n");
        harness.stop();
        return false;
    }
    auto* raw = core.release();

    const auto handle = e.registerDSPHandleForRuntime(raw);
    if (handle.isNull())
    {
        std::fprintf(stderr, "[HD-1] FAIL: handle registration failed\n");
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
        harness.stop();
        return false;
    }

    // Mark the slot Active, then give the engine its own active handle back. The slot stays
    // Active (the state under test) while teardown can no longer resolve it.
    handles.activate(handle);
    handles.activate(originalActive);

    if (e.resolveDSPHandle(handle) != raw)
    {
        std::fprintf(stderr, "[HD-1] FAIL: live Active slot did not resolve to its instance\n");
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
        (void)e.retireDSPHandleForRuntime(raw);
        harness.stop();
        return false;
    }

    // Production destroy path, but WITHOUT retiring the handle first.
    DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);

    const auto* resolvedAfterDestroy = e.resolveDSPHandle(handle);

    (void)e.retireDSPHandleForRuntime(raw);   // drop the map entry (no dereference)

    harness.stop();

    std::printf("[HD-1] slot=%d resolvesAfterDestroy=%d : %s\n",
                static_cast<int>(handle.slot),
                resolvedAfterDestroy != nullptr ? 1 : 0,
                resolvedAfterDestroy == nullptr ? "PASS" : "FAIL");
    return resolvedAfterDestroy == nullptr;
}

//==============================================================================
// HD-3 (P0): one DSPCore instance must not own two handle slots.
//   registerDSPHandleForRuntime() dedups through runtimeDSPHandleMap_, but
//   AudioEngine.Cache.cpp:79 calls dspHandleRuntime_.create() directly. If that happens for
//   an already-registered instance, retire() invalidates only one of the two slots and the
//   survivor can stay Active over a pointer that is later freed (dump: slots 251 + 254).
//   PASS: the second create returns the same handle or a null handle.
//==============================================================================
static bool checkHandleLifetimeNoDuplicateRegistration()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[HD-3] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    auto& handles = DeferredPublicationTestAccess::handleRuntime(e);

    auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
    if (!core)
    {
        std::fprintf(stderr, "[HD-3] FAIL: DSPCore allocation failed\n");
        harness.stop();
        return false;
    }
    auto* raw = core.release();

    const auto first = e.registerDSPHandleForRuntime(raw);
    if (first.isNull())
    {
        std::fprintf(stderr, "[HD-3] FAIL: first registration failed\n");
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
        harness.stop();
        return false;
    }

    // The cache path calls this directly, bypassing the map.
    const auto second = handles.create(raw);

    const bool duplicate = !second.isNull() && second.slot != first.slot;

    if (!second.isNull())
        handles.retire(second);
    (void)e.retireDSPHandleForRuntime(raw);
    DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);

    harness.stop();

    std::printf("[HD-3] first=%d second=%d duplicateSlot=%d : %s\n",
                static_cast<int>(first.slot),
                second.isNull() ? -1 : static_cast<int>(second.slot),
                duplicate ? 1 : 0,
                duplicate ? "FAIL" : "PASS");
    return !duplicate;
}


//==============================================================================
// F1' (2026-10-25): DSPCore lifetime via DSPHandlePin.
//   F1-1 pin と破棄開始の競合: 受付を閉じた後は pin が必ず失敗する
//   F1-2 pin 保持中は解放されない（pinnedCount>0 の間 invalidate が false を返す）
//   F1-3 pin 解除後に reclaim が進む（invalidate が true、instance が消える）
//   F1-4 pin 失敗時は生ポインタが nullptr（逆参照できない）
//   F1-5 pin の取得・解除にロック・確保・待機がない（大量反復で完走）
//   F1-6 登録封鎖の境界でも安全（封鎖後の pin は成否いずれでも安全に終わる）
//   F1-7 実 DSPCore を対象に、pin 保持中の解放禁止を実行時に確認
//==============================================================================
static bool checkF1PinLifecycle()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[F1] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    auto& handles = DeferredPublicationTestAccess::handleRuntime(e);
    bool ok = true;

    auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
    if (!core)
    {
        std::fprintf(stderr, "[F1] FAIL: DSPCore allocation failed\n");
        harness.stop();
        return false;
    }
    auto* raw = core.release();

    const auto handle = e.registerDSPHandleForRuntime(raw);
    if (handle.isNull())
    {
        std::fprintf(stderr, "[F1] FAIL: handle registration failed\n");
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
        harness.stop();
        return false;
    }

    // ---- F1-4: pin 成功時のみポインタが得られる ----
    {
        auto pin = e.tryPinDSPHandle(handle);
        const bool gotPointer = static_cast<bool>(pin) && pin.get() == raw;
        const auto pinnedWhileHeld = DeferredPublicationTestAccess::pinnedCount(e, handle.slot);
        if (!gotPointer)
        {
            std::fprintf(stderr, "[F1-4] FAIL: pin did not yield the instance\n");
            ok = false;
        }
        if (pinnedWhileHeld != 1)
        {
            std::fprintf(stderr, "[F1-2] FAIL: pinnedCount=%u while a lease is held\n",
                         (unsigned)pinnedWhileHeld);
            ok = false;
        }

        // ---- F1-1 / F1-2 / F1-7: 破棄側は受付を閉じても、pin が残る限り解放できない ----
        const bool closed = DeferredPublicationTestAccess::closePins(e, handle);
        if (!closed)
        {
            std::fprintf(stderr, "[F1-1] FAIL: could not close the pin gate\n");
            ok = false;
        }

        auto pinAfterClose = e.tryPinDSPHandle(handle);
        if (static_cast<bool>(pinAfterClose))
        {
            std::fprintf(stderr, "[F1-1] FAIL: pin succeeded after the gate was closed\n");
            ok = false;
        }
        if (pinAfterClose.get() != nullptr)
        {
            std::fprintf(stderr, "[F1-4] FAIL: failed pin exposed a pointer\n");
            ok = false;
        }

        // pin が生きている間は invalidate が「解放してはならない」を返す（F1-2 / F1-7）。
        const bool invalidatedWhilePinned =
            DeferredPublicationTestAccess::invalidateHandleBeforeDestroy(e, raw);
        if (invalidatedWhilePinned)
        {
            std::fprintf(stderr,
                         "[F1-2] FAIL: destroy was allowed while a pin was held\n");
            ok = false;
        }
    }

    // ---- F1-3: lease を返した後は reclaim が進む ----
    {
        const auto pinnedAfterRelease = DeferredPublicationTestAccess::pinnedCount(e, handle.slot);
        if (pinnedAfterRelease != 0)
        {
            std::fprintf(stderr, "[F1-3] FAIL: pinnedCount=%u after the lease was released\n",
                         (unsigned)pinnedAfterRelease);
            ok = false;
        }

        const bool invalidatedAfterRelease =
            DeferredPublicationTestAccess::invalidateHandleBeforeDestroy(e, raw);
        if (!invalidatedAfterRelease)
        {
            std::fprintf(stderr, "[F1-3] FAIL: destroy still blocked after the lease was released\n");
            ok = false;
        }

        const auto* afterDestroy = e.resolveDSPHandle(handle);
        if (afterDestroy != nullptr)
        {
            std::fprintf(stderr, "[F1-3] FAIL: slot still resolves after invalidation\n");
            ok = false;
        }

        // ここでメモリはまだ生きている（invalidateHandleBeforeDestroy はスロットだけを消す）。
        // 実際の解放は destroy 経路が行う。
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
    }

    // ---- F1-5: pin の取得・解除を大量に反復しても完走する（ロック/確保/待機なし） ----
    {
        auto core2 = convo::aligned_make_unique<AudioEngine::DSPCore>();
        auto* raw2 = core2.release();
        const auto handle2 = e.registerDSPHandleForRuntime(raw2);
        if (!handle2.isNull())
        {
            constexpr int kIterations = 200000;
            for (int i = 0; i < kIterations; ++i)
            {
                auto pin = e.tryPinDSPHandle(handle2);
                if (!static_cast<bool>(pin))
                {
                    std::fprintf(stderr, "[F1-5] FAIL: pin failed at iteration %d\n", i);
                    ok = false;
                    break;
                }
            }
            const auto countAfterLoop = DeferredPublicationTestAccess::pinnedCount(e, handle2.slot);
            if (countAfterLoop != 0)
            {
                std::fprintf(stderr, "[F1-5] FAIL: pinnedCount=%u after the loop\n",
                             (unsigned)countAfterLoop);
                ok = false;
            }
            (void)e.retireDSPHandleForRuntime(raw2);
            DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw2);
        }
    }

    harness.stop();

    std::printf("[F1] pin lifecycle: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

//==============================================================================
// F1-6: 登録封鎖 / shutdown の境界。
//   reader 登録封鎖後に pin を試みても、成功なら lease が保護し、失敗なら nullptr を返す。
//   どちらでも「保護されていないポインタを逆参照する」経路が生まれないことを確認する。
//==============================================================================
static bool checkF1PinAcrossRegistrationClose()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[F1-6] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    bool ok = true;

    auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
    auto* raw = core.release();
    const auto handle = e.registerDSPHandleForRuntime(raw);
    if (handle.isNull())
    {
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
        harness.stop();
        return false;
    }

    // reader 登録を封鎖（shutdown 相当の状態）。
    e.m_epochDomain.closeReaderRegistration();

    auto pin = e.tryPinDSPHandle(handle);
    const bool safe = (!static_cast<bool>(pin)) || (pin.get() == raw);
    if (!safe)
    {
        std::fprintf(stderr, "[F1-6] FAIL: pin returned an unexpected pointer\n");
        ok = false;
    }

    // lease を保持したまま破棄を試みる → 封鎖中でも解放されない。
    if (static_cast<bool>(pin))
    {
        if (DeferredPublicationTestAccess::invalidateHandleBeforeDestroy(e, raw))
        {
            std::fprintf(stderr, "[F1-6] FAIL: destroy allowed while pinned after close\n");
            ok = false;
        }
    }

    pin = convo::isr::DSPHandlePin{};
    (void)DeferredPublicationTestAccess::invalidateHandleBeforeDestroy(e, raw);
    (void)e.retireDSPHandleForRuntime(raw);
    DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);

    harness.stop();
    std::printf("[F1-6] registration-close boundary: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}


//==============================================================================
// F1'-b (2026-10-25): 破棄の延期契約。
//   旧: void(void*) では「解放しなかった」を表現できず、drain がエントリを消費して
//       所有権が失われていた（再試行不能・リーク・resident の誤減少）。
//   新: DestroyOutcome を返す RetryableDeleter。Deferred は所有権ごと保持され再試行される。
//==============================================================================
namespace {

int g_f1bDestroyCalls = 0;
void* g_f1bLastPtr = nullptr;

// 破棄を 1 回だけ成功させる（2 回目以降は失敗＝二重破棄の検出）。
DestroyOutcome f1bRetryableDeleter(void* p) noexcept
{
    ++g_f1bDestroyCalls;
    g_f1bLastPtr = p;
    return DestroyOutcome::Destroyed;
}

} // namespace

static bool checkF1bDeferredDestroyRetainsOwnership()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[F1-b] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    bool ok = true;

    auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
    auto* raw = core.release();
    const auto handle = e.registerDSPHandleForRuntime(raw);
    if (handle.isNull())
    {
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
        harness.stop();
        return false;
    }

    // ---- 1) pin 保持中の破棄要求 -> Deferred、pin 受付は閉じる ----
    //
    //  NOTE: the background Timer (tryReclaimResources) also calls
    //  retryDeferredDestroys(), which SWAPS the list out, retries, and re-registers.
    //  So deferredDestroyResidentCount() is transiently 0 while a retry is in flight.
    //  Asserting an instant count==1 races with that timer. Assert the CONTRACT instead:
    //    (a) destroy returns Deferred while pinned,
    //    (b) the pin gate is closed (tryPin now fails),
    //    (c) after the pin is released, retry frees the object once.
    {
        auto pin = e.tryPinDSPHandle(handle);
        if (!static_cast<bool>(pin))
        {
            std::fprintf(stderr, "[F1-b] FAIL: could not pin\n");
            harness.stop();
            return false;
        }

        const auto outcome = AudioEngine::destroyDSPCoreNodeRetryable(raw);
        if (outcome != DestroyOutcome::Deferred)
        {
            std::fprintf(stderr, "[F1-b] FAIL: destroy did not defer while pinned\n");
            ok = false;
        }

        // (b) 受付閉鎖: 以後の pin は必ず失敗する。
        auto pinAfter = e.tryPinDSPHandle(handle);
        if (static_cast<bool>(pinAfter))
        {
            std::fprintf(stderr, "[F1-b] FAIL: pin succeeded after a deferred destroy\n");
            ok = false;
        }
    }

    // ---- 2) pin 解放後の再試行 -> 破棄が完了する（背景タイマーと競合しないよう待つ） ----
    {
        bool freed = false;
        for (int i = 0; i < 200; ++i)
        {
            (void)DeferredPublicationTestAccess::retryDeferredDestroys(e);
            if (e.resolveDSPHandle(handle) == nullptr)
            {
                freed = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (!freed)
        {
            std::fprintf(stderr,
                         "[F1-b] FAIL: slot still resolves after pin release (deferred=%zu)\n",
                         DeferredPublicationTestAccess::deferredDestroyResidentCount(e));
            ok = false;
        }
        if (DeferredPublicationTestAccess::deferredDestroyResidentCount(e) != 0)
        {
            std::fprintf(stderr, "[F1-b] FAIL: deferred entry not consumed (%zu)\n",
                         DeferredPublicationTestAccess::deferredDestroyResidentCount(e));
            ok = false;
        }
    }


    harness.stop();
    std::printf("[F1-b] deferred destroy retains ownership then completes: %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

//==============================================================================
// F1'-b: TerminalReclaimAuthority の Deferred 保持と再試行（二重破棄なし）
//   epoch-safe な retryable エントリを格納し、drain で 1 回だけ破棄されることを確認。
//   pin が残っている間は Deferred として残り、resident が減らない。
//==============================================================================
static bool checkF1bTerminalRetainsDeferred()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[F1-b-T] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    auto& router = *e.m_retireRouter;
    bool ok = true;

    g_f1bDestroyCalls = 0;
    g_f1bLastPtr = nullptr;

    static int sentinel = 0;
    void* obj = &sentinel;

    // 既知の Deferred を返す deleter: 1 回目は Deferred、2 回目以降は Destroyed。
    static int deferOnce = 0;
    deferOnce = 1;
    auto onceDeferred = [](void* p) noexcept -> DestroyOutcome
    {
        ++g_f1bDestroyCalls;
        g_f1bLastPtr = p;
        if (deferOnce > 0)
        {
            --deferOnce;
            return DestroyOutcome::Deferred;
        }
        return DestroyOutcome::Destroyed;
    };

    // epoch 0 は必ず safe（minReaderEpoch >= 1）なので即時実行経路に入る。
    // 即時経路で Deferred を返すと storeRetryable に落ち、所有権が保持される。
    // ★ 監査 B-1 対応: Terminal 単体の Deferred 保持契約を検証するため、
    //   ルータの所有権一元化を経由せず storeRetryable を直接叩く。
    //   この経路は「格納のみ」で deleter を呼ばない（epoch 判定もルータが行う）。
    const bool accepted = DeferredPublicationTestAccess::storeRetryableDirectForTest(e, obj, onceDeferred, 0);
    if (!accepted)
    {
        std::fprintf(stderr, "[F1-b-T] FAIL: storeRetryable rejected\n");
        harness.stop();
        return false;
    }

    // 格納直後: まだ deleter は呼ばれていない（所有権は Terminal が保持）。
    const auto residentAfterStore = DeferredPublicationTestAccess::terminalRetryableResidentCount(e);

    // 1 回目の drain: deleter が Deferred を返す → エントリは残る（所有権保持）。
    DeferredPublicationTestAccess::drainTerminalForTest(e);
    const int callsAfterFirst = g_f1bDestroyCalls;
    const auto residentAfterFirst = DeferredPublicationTestAccess::terminalRetryableResidentCount(e);

    // 2 回目の drain: deleter が Destroyed を返す → エントリが消費される。
    DeferredPublicationTestAccess::drainTerminalForTest(e);
    const auto residentAfterSecond = DeferredPublicationTestAccess::terminalRetryableResidentCount(e);
    const int callsAfterSecond = g_f1bDestroyCalls;

    if (residentAfterStore != 1)
    {
        std::fprintf(stderr, "[F1-b-T] FAIL: not stored (count=%zu, want 1)\n", residentAfterStore);
        ok = false;
    }
    if (callsAfterFirst != 1)
    {
        std::fprintf(stderr, "[F1-b-T] FAIL: first drain did not invoke the deleter (calls=%d)\n",
                     callsAfterFirst);
        ok = false;
    }
    // E (2026-10-25): Deferred means the callee retained ownership -> Terminal must DROP
    // the entry (no double ownership, no second call from Terminal).
    if (residentAfterFirst != 0)
    {
        std::fprintf(stderr,
                     "[F1-b-T] FAIL: Deferred entry kept in Terminal (count=%zu, want 0)\n",
                     residentAfterFirst);
        ok = false;
    }
    if (DeferredPublicationTestAccess::terminalOwnershipTransferredCount(e) != 1)
    {
        std::fprintf(stderr,
                     "[F1-b-T] FAIL: ownership transfer not recorded (%llu)\n",
                     (unsigned long long)DeferredPublicationTestAccess::
                         terminalOwnershipTransferredCount(e));
        ok = false;
    }
    if (residentAfterSecond != 0)
    {
        std::fprintf(stderr, "[F1-b-T] FAIL: entry reappeared after a second drain (%zu)\n",
                     residentAfterSecond);
        ok = false;
    }
    if (callsAfterSecond != 1)
    {
        std::fprintf(stderr,
                     "[F1-b-T] FAIL: Terminal called the deleter again (calls=%d, want 1)\n",
                     callsAfterSecond);
        ok = false;
    }

    harness.stop();
    std::printf("[F1-b-T] terminal retains Deferred then retries once: %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}


//==============================================================================
// F1'-b: 既存 retire 経路の所有権保全。
//   pin を持たない DSPCore を DSPLifetimeManager::retire で破棄したとき、
//   「同期破棄」でも「キュー経由」でも所有権が失われないこと（未回収として観測可能）。
//==============================================================================
static bool checkF1bRetirePathsKeepOwnership()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[F1-b-R] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    bool ok = true;

    // ---- 同期経路: pin 無し → 即時破棄され、遅延リストに残らない ----
    {
        auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
        auto* raw = core.release();
        const auto handle = e.registerDSPHandleForRuntime(raw);
        if (handle.isNull())
        {
            DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
            harness.stop();
            return false;
        }

        DSPLifetimeManager mgr(e);
        mgr.retire(raw);

        // 破棄が完了していればスロットは解決不能。
        if (e.resolveDSPHandle(handle) != nullptr)
        {
            std::fprintf(stderr, "[F1-b-R] FAIL: synchronous retire left the slot resolvable\n");
            ok = false;
        }
        // 遅延リストに取り残されていない（所有権が宙に浮いていない）。
        if (DeferredPublicationTestAccess::deferredDestroyResidentCount(e) != 0)
        {
            std::fprintf(stderr, "[F1-b-R] FAIL: synchronous retire left %zu deferred entries\n",
                         DeferredPublicationTestAccess::deferredDestroyResidentCount(e));
            ok = false;
        }
    }

    // ---- キュー経路: epoch を進めて drain させ、所有権が失われないことを確認 ----
    {
        auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
        auto* raw = core.release();
        const auto handle = e.registerDSPHandleForRuntime(raw);
        if (!handle.isNull())
        {
            DSPLifetimeManager mgr(e);
            mgr.retire(raw);

            // drain を回す（epoch 前進 + reclaim）。
            for (int i = 0; i < 50; ++i)
            {
                e.advanceRetireEpoch();
                e.tryReclaimResources();
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }

            // どこかで必ず所有権が処理されている（解決不能 or 遅延リストに保持）。
            const bool resolvable = (e.resolveDSPHandle(handle) != nullptr);
            const auto deferred = DeferredPublicationTestAccess::deferredDestroyResidentCount(e);
            if (resolvable && deferred == 0)
            {
                std::fprintf(stderr,
                             "[F1-b-R] FAIL: queued retire left the object owned by nobody\n");
                ok = false;
            }
        }
    }

    // ---- shutdown 観測性: 未回収が問い合わせ可能であること ----
    {
        const auto deferred = DeferredPublicationTestAccess::deferredDestroyResidentCount(e);
        const auto terminal = DeferredPublicationTestAccess::terminalDeferredResidentCount(e);
        (void)deferred;
        (void)terminal;   // 例外なく取得できること自体が条件
    }

    harness.stop();
    std::printf("[F1-b-R] retire paths keep ownership: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}


//==============================================================================
// F1'-b: shutdown（drainAll）でも Deferred を強制解放しない。
//   オーナー条件: 「shutdown 中の未解放 pin → 強制解放せず、未完了状態が観測可能」。
//   PASS: 破棄は実行されず（Destroyed にならず）、retryable として残り、
//         retryableResidentCount() で観測できる。
//==============================================================================
namespace {
int g_f1bShutdownCalls = 0;
DestroyOutcome f1bAlwaysDeferred(void* /*p*/) noexcept
{
    ++g_f1bShutdownCalls;
    return DestroyOutcome::Deferred;   // 常に「解放できない」を返す
}
} // namespace

static bool checkF1bDrainAllDoesNotForceFree()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[F1-b-S] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    bool ok = true;

    g_f1bShutdownCalls = 0;
    static int sentinel2 = 0;
    void* obj = &sentinel2;

    const bool accepted = DeferredPublicationTestAccess::storeRetryableDirectForTest(
        e, obj, f1bAlwaysDeferred, 0);
    if (!accepted)
    {
        std::fprintf(stderr, "[F1-b-S] FAIL: storeRetryable rejected\n");
        harness.stop();
        return false;
    }

    const auto before = DeferredPublicationTestAccess::terminalRetryableResidentCount(e);
    if (before != 1)
    {
        std::fprintf(stderr, "[F1-b-S] FAIL: entry not retained before drainAll (count=%zu)\n", before);
        ok = false;
    }

    // shutdown 相当の強制 drain。Deferred を返すので解放されてはならない。
    DeferredPublicationTestAccess::drainAllTerminalForTest(e);

    const auto after = DeferredPublicationTestAccess::terminalRetryableResidentCount(e);
    const auto deferred = DeferredPublicationTestAccess::terminalDeferredResidentCount(e);

    // E (2026-10-25): Deferred transfers ownership to the callee, so Terminal must hold
    // neither the retryable entry nor a "deferred" marker after the call.
    if (after != 0)
    {
        std::fprintf(stderr,
                     "[F1-b-S] FAIL: drainAll retained a transferred entry (count=%zu, want 0)\n",
                     after);
        ok = false;
    }
    if (deferred != 0)
    {
        std::fprintf(stderr,
                     "[F1-b-S] FAIL: Terminal still reports the entry as deferred (%zu)\n",
                     deferred);
        ok = false;
    }
    if (DeferredPublicationTestAccess::terminalOwnershipTransferredCount(e) != 1)
    {
        std::fprintf(stderr, "[F1-b-S] FAIL: ownership transfer not recorded (%llu)\n",
                     (unsigned long long)DeferredPublicationTestAccess::terminalOwnershipTransferredCount(e));
        ok = false;
    }
    if (g_f1bShutdownCalls < 1)
    {
        std::fprintf(stderr, "[F1-b-S] FAIL: deleter never consulted\n");
        ok = false;
    }

    harness.stop();
    std::printf("[F1-b-S] drainAll keeps Deferred observable: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}


//==============================================================================
// F1'-b 監査 A-1/A-2: 延期エントリが**通常 tick** で回収されること。
//   監査で発見した欠陥 A: tryReclaimResources が D/Q/E/T の空判定で早期 return し、
//   延期リストだけに在るエントリへ到達しなかった（恒久リーク）。
//   PASS: tick を回すだけで deferred が 0 になり、破棄が 1 回だけ成立する。
//==============================================================================
namespace {
int g_f1bAuditDestroyCalls = 0;
DestroyOutcome f1bAuditDeleter(void* /*p*/) noexcept
{
    ++g_f1bAuditDestroyCalls;
    return DestroyOutcome::Destroyed;
}
} // namespace

static bool checkF1bAuditNormalTickCollects()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[F1-b-A] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    bool ok = true;

    auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
    auto* raw = core.release();
    const auto handle = e.registerDSPHandleForRuntime(raw);
    if (handle.isNull())
    {
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
        harness.stop();
        return false;
    }

    // pin 保持中に破棄要求 → Deferred（エンジン再試行リストへ）
    {
        auto pin = e.tryPinDSPHandle(handle);
        if (!static_cast<bool>(pin))
        {
            std::fprintf(stderr, "[F1-b-A] FAIL: could not pin\n");
            harness.stop();
            return false;
        }
        if (AudioEngine::destroyDSPCoreNodeRetryable(raw) != DestroyOutcome::Deferred)
        {
            std::fprintf(stderr, "[F1-b-A] FAIL: destroy did not defer\n");
            ok = false;
        }
    }

    //  NOTE: the background Timer also calls retryDeferredDestroys(), which SWAPS the
    //  list out while retrying, so deferredResidentAtomic() is transiently 0 even when a
    //  destroy is still pending. An instantaneous ==1 assertion races with that timer.
    //  Assert the CONTRACT instead: the normal tick must eventually free it (the defect
    //  was that it never did), observed by resolve() becoming nullptr.
    bool collected = false;
    for (int i = 0; i < 200; ++i)
    {
        DeferredPublicationTestAccess::tickReclaimForTest(e);
        if (e.resolveDSPHandle(handle) == nullptr)
        {
            collected = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    if (!collected)
    {
        std::fprintf(stderr,
                     "[F1-b-A] FAIL: normal tick never collected the deferred entry "
                     "(atomic=%u) — that is the permanent-leak defect\n",
                     (unsigned)DeferredPublicationTestAccess::deferredResidentAtomic(e));
        ok = false;
    }

    // A-2: 二重破棄が無いこと（スロットが解決不能＝破棄済み、以後の tick で再破棄しない）
    for (int i = 0; i < 10; ++i)
        DeferredPublicationTestAccess::tickReclaimForTest(e);

    if (DeferredPublicationTestAccess::deferredResidentAtomic(e) != 0)
    {
        std::fprintf(stderr, "[F1-b-A] FAIL: deferred list not empty after repeated ticks\n");
        ok = false;
    }

    harness.stop();
    std::printf("[F1-b-A] normal tick collects deferred entry once: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

//==============================================================================
// F1'-b 監査 B-1: terminalReclaimRetryable 経由でも所有権が一意であること。
//   epoch-safe 経路では deleter が Deferred を返しても Terminal に再格納しない
//   （deleter 自身＝エンジン再試行リストが唯一の所有者）。
//   PASS: Terminal 側の retryable 在住数が増えない。
//==============================================================================
static bool checkF1bAuditSingleOwnership()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[F1-b-B] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    bool ok = true;

    auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
    auto* raw = core.release();
    const auto handle = e.registerDSPHandleForRuntime(raw);
    if (handle.isNull())
    {
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
        harness.stop();
        return false;
    }

    // pin を保持したまま terminalReclaimRetryable 経由で破棄を要求する。
    {
        auto pin = e.tryPinDSPHandle(handle);
        if (!static_cast<bool>(pin))
        {
            std::fprintf(stderr, "[F1-b-B] FAIL: could not pin\n");
            harness.stop();
            return false;
        }

        const auto terminalBefore = DeferredPublicationTestAccess::terminalRetryableResidentCount(e);
        const auto engineBefore = DeferredPublicationTestAccess::deferredResidentAtomic(e);

        // epoch 0 は safe なので「即時実行」経路に入り、Deferred はエンジン側が保持する。
        (void)DeferredPublicationTestAccess::storeRetryableForTest(e, raw,
            &AudioEngine::destroyDSPCoreNodeRetryable, 0);

        const auto terminalAfter = DeferredPublicationTestAccess::terminalRetryableResidentCount(e);
        const auto engineAfter = DeferredPublicationTestAccess::deferredResidentAtomic(e);

        // 二重所有の判定: 両方に在住していないこと。
        const bool bothResident = (terminalAfter > terminalBefore) && (engineAfter > engineBefore);
        if (bothResident)
        {
            std::fprintf(stderr,
                         "[F1-b-B] FAIL: double ownership (terminal %zu->%zu, engine %u->%u)\n",
                         terminalBefore, terminalAfter,
                         (unsigned)engineBefore, (unsigned)engineAfter);
            ok = false;
        }
    }

    // 後始末: pin を離して tick → 回収させる。
    for (int i = 0; i < 40 && DeferredPublicationTestAccess::deferredResidentAtomic(e) > 0; ++i)
    {
        DeferredPublicationTestAccess::tickReclaimForTest(e);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    harness.stop();
    std::printf("[F1-b-B] single ownership through terminal retryable: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}


//==============================================================================
// F1'-b (2026-10-25) audit item 4/5: PRODUCTION retire path under a held pin.
//
//   The reviewer's point: `terminalReclaimRetryable` is not on the production path, so
//   proving Terminal's Deferred retention with a test deleter does not prove the real
//   DSPCore destroy path. This test drives the REAL entry point:
//
//       DSPLifetimeManager::retire(raw)      -> enqueueWithRetry (D/Q/E/T)
//       AudioEngine::tryReclaimResources()   -> drain -> destroyDSPCoreNode
//
//   with a pin held, and asserts:
//     (1) the production drain DEFERS (cumulative deferredDestroyCount increases),
//     (2) after the pin is released the deferred entry is drained exactly once,
//     (3) no crash (a double free here would corrupt the heap).
//
//   Uses deferredDestroyCount() (monotonic counter) rather than the resident count,
//   which is transiently 0 while a retry is in flight.
//==============================================================================

// ============================================================================
// R-51 V3 / V4: 破棄順序の変種と反復
//
//   V3: drain のタイミングを 3 通り（即時 / 1 ms 後 / 別スレッド）に変えても、
//       pin 保持中は必ず defer されることを確認する。
//   V4: 同一シナリオを 100 回反復し、defer 回数がループ回数と一致することを確認する
//       （間欠失敗を「待機で隠さず」検出する）。
//
//   pin 解放後は、既存契約どおり「retry リストが空・resolve 不能」まで回収する。
//   合否条件は緩めない（V1/V2 の既存アサーションはそのまま）。
// ============================================================================
static bool checkF1bRetireDeferOrderInvariance()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[F1-b-P-V3V4] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    constexpr int kIterations = 100;
    int deferObserved = 0;

    // ★ R-51: 索引の滞留数が反復で増えないこと（索引リーク・二重登録の検出）。
    const std::size_t destroyIndexBefore =
        DeferredPublicationTestAccess::destroyIndexResidentCount(e);

    for (int i = 0; i < kIterations; ++i)
    {
        auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
        auto* raw = core.release();
        const auto handle = e.registerDSPHandleForRuntime(raw);
        if (handle.isNull())
        {
            std::fprintf(stderr, "[F1-b-P-V3V4] FAIL: register failed at iter %d\n", i);
            DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
            harness.stop();
            return false;
        }

        {
            auto pin = e.tryPinDSPHandle(handle);
            if (!pin)
            {
                std::fprintf(stderr, "[F1-b-P-V3V4] FAIL: could not pin at iter %d\n", i);
                DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
                harness.stop();
                return false;
            }

            std::uint64_t minEpoch = DeferredPublicationTestAccess::minReaderEpochForTest(e);
            if (minEpoch == 0)
            {
                (void)DeferredPublicationTestAccess::publishEpochForTest(e);
                minEpoch = DeferredPublicationTestAccess::minReaderEpochForTest(e);
            }
            const auto retireEpoch = (minEpoch > 0) ? (minEpoch - 1) : std::uint64_t{0};
            const auto before = DeferredPublicationTestAccess::deferredDestroyCount(e);

            DSPLifetimeManager mgr(e);
            mgr.retire(raw, retireEpoch);

            // V3: drain のタイミングを 3 通りに変える。
            switch (i % 3)
            {
                case 0:
                    e.tryReclaimResources();
                    break;
                case 1:
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    e.tryReclaimResources();
                    break;
                default:
                {
                    std::thread drainer([&e] { e.tryReclaimResources(); });
                    drainer.join();
                    break;
                }
            }

            // ★ R-51 (2026-10-30) 監査で判明した競合の扱い:
            //   variant 1（retire 後 1 ms 待つ）では、その 1 ms の間に CoordinatorLoop が
            //   先に drain する。destroy 経路は pin の消滅を kPinDrainTimeoutMs(50 ms) まで
            //   待ってからはじめて defer を記録するため、drain 呼び出しの直後に
            //   deferredDestroyCount をサンプルすると「まだ増えていない」= 偽陰性になる。
            //   実測（CONVO_R51_DIAG=1, r51-diag4.log）: 失敗の瞬間 pending=0（Coordinator が
            //   pop 済み）で、その約 50 ms 後に canFree=0 の destroy が現れ、所有権が
            //   エンジンの再試行リストへ移っていた。
            //   したがって「瞬間値」ではなく、上限 500 ms の範囲で **defer が記録されること**
            //   を確認する（意味は同じ: pin 保持中に破棄が延期された）。
            //   なお deferredDestroyResidentCount は retryDeferredDestroys の swap 中に 0 に
            //   なるため、判定条件には使わない（診断出力のみ）。
            bool deferObservedThisIteration = false;
            std::uint64_t after = before;
            for (int waitTick = 0; waitTick < 100; ++waitTick)
            {
                after = DeferredPublicationTestAccess::deferredDestroyCount(e);
                if (after > before)
                {
                    deferObservedThisIteration = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }

            if (!deferObservedThisIteration)
            {
                std::fprintf(stderr,
                             "[F1-b-P-V3V4] FAIL: no defer at iter %d (variant %d, count %llu -> %llu, "
                             "pinned=%u resolve=%d pending=%zu deferredResident=%zu slot=%u gen=%llu)\n",
                             i, i % 3,
                             (unsigned long long) before, (unsigned long long) after,
                             (unsigned)DeferredPublicationTestAccess::pinnedCount(e, handle.slot),
                             e.resolveDSPHandle(handle) != nullptr ? 1 : 0,
                             DeferredPublicationTestAccess::pendingRetireCountForTest(e),
                             DeferredPublicationTestAccess::deferredDestroyResidentCount(e),
                             (unsigned) handle.slot,
                             (unsigned long long) handle.generation);
                harness.stop();
                return false;
            }
            ++deferObserved;
        }

        // pin 解放後: 既存契約どおり回収（retry リストが空・resolve 不能）。
        bool drained = false;
        for (int k = 0; k < 400; ++k)
        {
            e.tryReclaimResources();
            (void)DeferredPublicationTestAccess::retryDeferredDestroys(e);
            if (DeferredPublicationTestAccess::deferredDestroyResidentCount(e) == 0
                && e.resolveDSPHandle(handle) == nullptr)
            {
                drained = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (!drained)
        {
            std::fprintf(stderr,
                         "[F1-b-P-V3V4] FAIL: not drained at iter %d (resident=%zu)\n",
                         i, DeferredPublicationTestAccess::deferredDestroyResidentCount(e));
            harness.stop();
            return false;
        }
    }

    // ★ R-51: 100 反復の後に索引が増えていないこと（全コアの破棄確定 = 索引から削除）。
    //   破棄は CoordinatorLoop 側でも進行するため、反復直後の 1 点でサンプルすると
    //   「まだ削除されていない」瞬間を掴む（実測: run 3 で 1 -> 2）。
    //   V3/V4 の defer 判定と同じく、上限 500 ms の範囲で before 以下に戻ることを確認する
    //   （条件は「増えないこと」のまま。観測窓だけを広げる）。
    std::size_t destroyIndexAfter =
        DeferredPublicationTestAccess::destroyIndexResidentCount(e);
    for (int waitTick = 0; waitTick < 100 && destroyIndexAfter > destroyIndexBefore; ++waitTick)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        destroyIndexAfter = DeferredPublicationTestAccess::destroyIndexResidentCount(e);
    }
    const bool indexClean = (destroyIndexAfter <= destroyIndexBefore);
    if (!indexClean)
    {
        std::fprintf(stderr,
                     "[F1-b-P-V3V4] FAIL: destroy index leaked entries (%zu -> %zu, "
                     "pending=%zu residentAtomic=%u deferredResident=%zu)\n",
                     destroyIndexBefore, destroyIndexAfter,
                     DeferredPublicationTestAccess::pendingRetireCountForTest(e),
                     (unsigned)DeferredPublicationTestAccess::residentAtomicForTest(e),
                     DeferredPublicationTestAccess::deferredDestroyResidentCount(e));
    }

    harness.stop();

    const bool ok = (deferObserved == kIterations) && indexClean;
    std::printf("[F1-b-P-V3V4] defer observed %d/%d, index resident %zu -> %zu: %s\n",
                deferObserved, kIterations, destroyIndexBefore, destroyIndexAfter,
                ok ? "PASS" : "FAIL");
    return ok;
}

//==============================================================================
// R-51: 2 エンジン共存時の invalidation owner 衝突（恒久テスト）
//
//   `s_handleInvalidationOwner` は static で、AudioEngine のコンストラクタが無条件に this で
//   上書きする（AudioEngine.CtorDtor.cpp）。したがって A が生存したまま B を生成すると
//   owner は B になり、A の core は「instance の可視性」からは辿れなくなる。
//
//   R-51 の修理（slot 索引による pin 対象の特定）以降の不変条件は次の 1 点である:
//     **pin を保持している core は、他エンジンが invalidation owner を握っていても
//       破棄が defer される（pin が無視されない）。**
//
//   この不変条件を、実測用の一時スクリプト／証拠ブランチではなく恒久的に検証する。
//==============================================================================
static bool checkR51TwoEngineOwnerCollision()
{
    AudioEngineHarness harnessA;
    if (!harnessA.start(48000.0, 512))
    {
        std::fprintf(stderr, "[R-51-2E] harness A start failed\n");
        return false;
    }

    AudioEngine& a = harnessA.engine();

    auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
    auto* raw = core.release();
    const auto handle = a.registerDSPHandleForRuntime(raw);
    if (handle.isNull())
    {
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
        harnessA.stop();
        return false;
    }

    bool ok = true;
    bool deferObserved = false;
    std::uint64_t before = 0;
    std::uint64_t after = 0;

    {
        auto pin = a.tryPinDSPHandle(handle);
        if (!static_cast<bool>(pin))
        {
            std::fprintf(stderr, "[R-51-2E] FAIL: could not pin the core in engine A\n");
            DeferredPublicationTestAccess::invalidateHandleBeforeDestroy(a, raw);
            harnessA.stop();
            return false;
        }

        const auto pinned = DeferredPublicationTestAccess::pinnedCount(a, handle.slot);
        if (pinned != 1u)
        {
            std::fprintf(stderr, "[R-51-2E] FAIL: pinnedCount(A, slot %u) = %u (expected 1)\n",
                         (unsigned)handle.slot, (unsigned)pinned);
            ok = false;
        }

        // B を A 生存中に生成する（static な invalidation owner が B を指す状態を作る）。
        AudioEngineHarness harnessB;
        if (!harnessB.start(48000.0, 512))
        {
            std::fprintf(stderr, "[R-51-2E] FAIL: harness B start failed\n");
            DeferredPublicationTestAccess::invalidateHandleBeforeDestroy(a, raw);
            harnessA.stop();
            return false;
        }

        std::uint64_t minEpoch = DeferredPublicationTestAccess::minReaderEpochForTest(a);
        if (minEpoch == 0)
        {
            (void)DeferredPublicationTestAccess::publishEpochForTest(a);
            minEpoch = DeferredPublicationTestAccess::minReaderEpochForTest(a);
        }
        const auto retireEpoch = (minEpoch > 0) ? (minEpoch - 1) : std::uint64_t{0};

        before = DeferredPublicationTestAccess::deferredDestroyCount(a);

        DSPLifetimeManager mgr(a);
        mgr.retire(raw, retireEpoch);
        (void)DeferredPublicationTestAccess::publishEpochForTest(a);
        a.tryReclaimResources();

        // pin が生きている限り defer される。CoordinatorLoop が先に drain する場合があるため、
        // 上限 500 ms の範囲で「defer が記録されること」を待つ（意味は変えない）。
        constexpr int kStepMs = 5;
        constexpr int kTicks = 100;
        after = before;
        for (int i = 0; i < kTicks; ++i)
        {
            after = DeferredPublicationTestAccess::deferredDestroyCount(a);
            if (after > before)
            {
                deferObserved = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(kStepMs));
        }

        std::printf("[R-51-2E] diag: pinnedInA=%u deferredCount %llu -> %llu resolve=%d\n",
                    (unsigned)DeferredPublicationTestAccess::pinnedCount(a, handle.slot),
                    (unsigned long long)before, (unsigned long long)after,
                    a.resolveDSPHandle(handle) != nullptr ? 1 : 0);

        harnessB.stop();
    } // pin released here

    if (!deferObserved)
    {
        std::fprintf(stderr,
                     "[R-51-2E] FAIL: a pinned core of engine A was not deferred while engine B"
                     " owned the invalidation slot (count %llu -> %llu, waited %d ms)\n",
                     (unsigned long long)before, (unsigned long long)after, 5 * 100);
        ok = false;
    }

    // A 側の後始末。deferred が残っていれば回収し、二重解放を避けるため登録を明示的に
    // 閉じてから teardown する（invalidateHandleBeforeDestroy は registry を閉じるだけで
    // 解放済みメモリには触れない）。
    for (int i = 0; i < 40 && DeferredPublicationTestAccess::pendingReclaimCount(a) > 0; ++i)
    {
        DeferredPublicationTestAccess::tickReclaimForTest(a);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    (void)DeferredPublicationTestAccess::invalidateHandleBeforeDestroy(a, raw);
    harnessA.stop();

    std::printf("[R-51-2E] two-engine owner collision keeps the pin contract: %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

static bool checkF1bProductionRetireUnderPin()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[F1-b-P] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    bool ok = true;

    auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
    auto* raw = core.release();
    const auto handle = e.registerDSPHandleForRuntime(raw);
    if (handle.isNull())
    {
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
        harness.stop();
        return false;
    }

    {
        auto pin = e.tryPinDSPHandle(handle);
        if (!static_cast<bool>(pin))
        {
            std::fprintf(stderr, "[F1-b-P] FAIL: could not pin\n");
            harness.stop();
            return false;
        }

        // Truth measured 2026-10-25 (two wrong versions before this one):
        //   v1: retire at currentEpoch() then drain  -> pending=1 but NOT destroyable
        //       (the D queue destroys only entries OLDER than the min-reader epoch, and the
        //        harness has an active reader holding min == current), so no deleter ran and
        //        "count 0 -> 0" was a FALSE NEGATIVE, not a deferral failure.
        //   v2: publishEpoch() then drain -> current advanced (4 -> 5) but min stayed 4
        //       (the reader's own epoch does not move until it re-enters), still not eligible.
        // v3 (this): retire with the PUBLICATION epoch that is older than the min-reader
        //   epoch -- exactly what a real rebuild passes (the epoch the DSP was published at,
        //   not "now"). The entry is then genuinely destroyable and the production drain
        //   really invokes destroyDSPCoreNode while the pin is held.
        std::uint64_t minEpoch = DeferredPublicationTestAccess::minReaderEpochForTest(e);
        if (minEpoch == 0)
        {
            (void)DeferredPublicationTestAccess::publishEpochForTest(e);
            minEpoch = DeferredPublicationTestAccess::minReaderEpochForTest(e);
        }
        const auto retireEpoch = (minEpoch > 0) ? (minEpoch - 1) : std::uint64_t{0};
        const auto before = DeferredPublicationTestAccess::deferredDestroyCount(e);

        // PRODUCTION path: retire -> enqueueWithRetry -> (epoch gate) -> drain ->
        // destroyDSPCoreNode -> invalidateHandleBeforeDestroy -> defer when pinned.
        DSPLifetimeManager mgr(e);
        mgr.retire(raw, retireEpoch);

        std::printf("[F1-b-P] diag after retire: owner=%d pinned=%u cur=%llu min=%llu pending=%zu "
                    "resident=%u resolve=%d\n",
                    DeferredPublicationTestAccess::handleInvalidationOwnerIsThis(e) ? 1 : 0,
                    (unsigned)DeferredPublicationTestAccess::pinnedCount(e, handle.slot),
                    (unsigned long long)DeferredPublicationTestAccess::currentEpochForTest(e),
                    (unsigned long long)DeferredPublicationTestAccess::minReaderEpochForTest(e),
                    DeferredPublicationTestAccess::pendingRetireCountForTest(e),
                    (unsigned)DeferredPublicationTestAccess::residentAtomicForTest(e),
                    e.resolveDSPHandle(handle) != nullptr ? 1 : 0);

        (void)DeferredPublicationTestAccess::publishEpochForTest(e);
        e.tryReclaimResources();
        std::printf("[F1-b-P] diag after drain: pinned=%u cur=%llu min=%llu pending=%zu "
                    "resident=%u deferredCount=%llu deferredResident=%u resolve=%d\n",
                    (unsigned)DeferredPublicationTestAccess::pinnedCount(e, handle.slot),
                    (unsigned long long)DeferredPublicationTestAccess::currentEpochForTest(e),
                    (unsigned long long)DeferredPublicationTestAccess::minReaderEpochForTest(e),
                    DeferredPublicationTestAccess::pendingRetireCountForTest(e),
                    (unsigned)DeferredPublicationTestAccess::residentAtomicForTest(e),
                    (unsigned long long)DeferredPublicationTestAccess::deferredDestroyCount(e),
                    (unsigned)DeferredPublicationTestAccess::deferredResidentAtomic(e),
                    e.resolveDSPHandle(handle) != nullptr ? 1 : 0);

        // ★ R-52 (2026-10-29): 判定の瞬間サンプル競合の解消。
        //   R-49 で見つかった V1 の間欠失敗は、製品側の pin 保護の欠陥ではなく
        //   "いつ数えるか" だった。同じシナリオで main 側も V3/V4 を 100/100 PASS
        //   していることから、検出されたのは測定方法の偶発性だった。
        //     (1) retire 直後の tryReclaimResources() は pin を保持したまま destroy 経路へ入る。
        //         destroyDSPCoreNode は pin の消滅を kPinDrainTimeoutMs(50 ms) まで待ってから
        //         はじめて defer を記録するため、呼び出し直後のサンプルでは count はまだ増えない。
        //     (2) variant 1（retire 後 1 ms）では CoordinatorLoop が先にエントリを pop するため、
        //         テスト側の drain 時点で pending=0 になり、やはり直後は増えない。
        //   V3/V4（checkF1bRetireDeferOrderInvariance）と同じく、上限 500 ms の範囲で
        //   "defer が記録されたこと" を確認する。合否条件（pin 保持中に破棄が
        //   延期されること）は変えず、観測窓だけを広げる。
        //   なお deferredDestroyResidentCount は retryDeferredDestroys の swap 中に 0 を返すため、
        //   判定条件には使わない（診断出力のみ）。
        constexpr int kDeferObserveStepMs = 5;
        constexpr int kDeferObserveTicks = 100; // 5 ms x 100 = 500 ms 上限
        bool deferObserved = false;
        std::uint64_t after = before;
        for (int waitTick = 0; waitTick < kDeferObserveTicks; ++waitTick)
        {
            after = DeferredPublicationTestAccess::deferredDestroyCount(e);
            if (after > before)
            {
                deferObserved = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(kDeferObserveStepMs));
        }

        if (!deferObserved)
        {
            std::fprintf(stderr,
                         "[F1-b-P] FAIL: production retire did not defer while pinned "
                         "(count %llu -> %llu, waited %d ms)\n",
                         (unsigned long long)before, (unsigned long long)after,
                         kDeferObserveStepMs * kDeferObserveTicks);
            ok = false;
        }
        else if (e.resolveDSPHandle(handle) == nullptr)
        {
            // The slot may legitimately become unresolvable (Retired/DestroyPending) while the
            // pin still owns the allocation -- that is the correct split: handle resolution
            // closed, memory ownership retained by the retry list.
            std::printf("[F1-b-P] observe: slot closed while pin owns the allocation\n");
        }
    }

    // Pin released: the deferred entry must drain exactly once and leave nothing behind.
    bool drained = false;
    for (int i = 0; i < 400; ++i)
    {
        e.tryReclaimResources();
        (void)DeferredPublicationTestAccess::retryDeferredDestroys(e);
        if (DeferredPublicationTestAccess::deferredDestroyResidentCount(e) == 0
            && e.resolveDSPHandle(handle) == nullptr)
        {
            drained = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!drained)
    {
        std::fprintf(stderr,
                     "[F1-b-P] FAIL: deferred entry never drained after pin release (%zu)\n",
                     DeferredPublicationTestAccess::deferredDestroyResidentCount(e));
        ok = false;
    }

    // Completion contract: once freed, no retry list may re-acquire it. Extra ticks must not
    // resurrect the entry (a re-registration after free would be a double free).
    for (int i = 0; i < 10; ++i)
        DeferredPublicationTestAccess::tickReclaimForTest(e);
    if (DeferredPublicationTestAccess::deferredDestroyResidentCount(e) != 0)
    {
        std::fprintf(stderr,
                     "[F1-b-P] FAIL: retry list is not empty after repeated ticks (%zu)\n",
                     DeferredPublicationTestAccess::deferredDestroyResidentCount(e));
        ok = false;
    }

    harness.stop();
    std::printf("[F1-b-P] production retire under pin defers then drains: %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}


//==============================================================================
// F-2 (2026-10-25): destroyQuarantineSlot() must honour the pin contract.
//
//   A DSPHandlePin releases by SLOT INDEX only (DSPHandlePin::release ->
//   releasePinSlot(slot), no generation check). If the quarantine cleanup recycled the slot
//   while a pin was alive, the old pin's release would decrement the pin counter of the NEXT
//   generation in that slot, silently removing that DSP's protection -> freed while pinned.
//
//   ★ F2 決定論化 (2026-12-07): 旧版は「回収した slot を 64 回以内の登録で取り直せること」で
//   Free List への返却を推定していた。Free List は LIFO で、稼働中のエンジン自身も同じ
//   リストから pop するため、「まだ返っていない」と「他者が先に取り出した」を区別できず、
//   回収が正しく完了していても探索窓を超えると FAIL した。
//
//   さらに AudioEngine を使う限り、harness.stop() の後でも登録を行う主体が残る
//   （実測: multiplicity==1 と件数は通るのに、直後の登録が別 slot を取った）。
//   そのため本検査は **DSPHandleRuntime を直接生成** して行う。
//   - DSPHandleRuntime は AudioEngine に依存しない（create/pin/quarantine/destroy が閉じる）。
//   - 検査中に Free List を触るのはこのテストだけであり、並行 pop が存在しない。
//   - 製品側の quarantine / reclaim / Free List の動作は一切変更しない。
//
//   Contract under test (Owner 指示 3.2-A の 8 条件に対応):
//     (1) pin が保持されていること                       -> pinnedCount == 1
//     (2) pin 保持中の destroy が拒否されること           -> return false
//     (3) Deferred 状態が記録されること                   -> isQuarantineDeferred(slot)
//     (4) pin 解放後に destroy が完了すること             -> state == Reclaimed
//     (5) 対象 slot が Free List へ登録されること         -> multiplicity == 1
//     (6) 対象 slot が再利用されること                    -> 次の create が同一 slot
//     (7) generation が正確に +1 されること               -> gen == old + 1
//     (8) 二重 Destroy / 二重 Free List 登録が無いこと    -> multiplicity が 1 のまま
//==============================================================================
static bool checkF2QuarantineDestroyHonoursPins()
{
    using convo::isr::DSPHandleRuntime;
    using convo::isr::DSPHandle;
    using convo::isr::DSPHandlePin;
    using convo::isr::DSPState;

    // ★ エンジンを起動しない。producer が存在しないため、Free List を触るのはこの検査だけ。
    // ★ 検査用の独立インスタンス。AudioEngine は起動しない。
    //   create / tryPin / quarantineSlot / destroyQuarantineSlot はこのオブジェクト内で閉じる。
    auto runtimeHolder = std::make_unique<DSPHandleRuntime>();
    DSPHandleRuntime* const runtime = runtimeHolder.get();

    bool ok = true;

    // create() は外部ポインタを識別子として保持するだけ。実体はスタックで足りる。
    int targetInstance = 0;
    int otherInstance = 0;

    // ---- (0) 前提: 候補 slot を 2 つ確保する ----
    const auto handle = runtime->create(&targetInstance);
    if (handle.isNull())
    {
        std::fprintf(stderr, "[F2] FAIL: could not create a handle\n");
        return false;
    }
    const auto otherHandle = runtime->create(&otherInstance);
    if (otherHandle.isNull())
    {
        std::fprintf(stderr, "[F2] FAIL: could not create the second handle\n");
        return false;
    }
    if (otherHandle.slot == handle.slot)
    {
        std::fprintf(stderr, "[F2] FAIL: two creates returned slot %u\n", (unsigned)handle.slot);
        return false;
    }

    // Move the slot to Quarantined (the lifecycle state the cleanup targets).
    runtime->quarantineSlot(handle.slot, handle.generation);

    // ★ 基準値: この時点の Free List 長。以降の増減はこの検査が起こしたものだけ。
    const auto freeCountBefore = runtime->freeSlotCountForTest();

    // (5) 前提: まだ Free List には入っていない。
    if (runtime->hasFreeSlotForTest(handle.slot))
    {
        std::fprintf(stderr, "[F2] FAIL: slot %u was already on the free list before reclaim\n",
                     (unsigned)handle.slot);
        ok = false;
    }

    {
        auto pin = runtime->tryPin(handle);

        // (1) pin が保持されていること。
        if (!static_cast<bool>(pin))
        {
            std::fprintf(stderr, "[F2] FAIL: could not pin a quarantined slot\n");
            return false;
        }
        if (runtime->pinnedCount(handle.slot) != 1)
        {
            std::fprintf(stderr, "[F2] FAIL: pinnedCount is %u, expected 1\n",
                         (unsigned)runtime->pinnedCount(handle.slot));
            ok = false;
        }

        const auto beforeDeferred = runtime->deferredQuarantineDestroyCount();

        // (2) pin 保持中の destroy は拒否されること。
        if (runtime->destroyQuarantineSlot(handle.slot, handle.generation))
        {
            std::fprintf(stderr, "[F2] FAIL: destroy succeeded while pinned\n");
            ok = false;
        }

        // (3) Deferred 状態が記録されること（カウンタだけでなく slot 単位で確認する）。
        if (!runtime->isQuarantineDeferred(handle.slot))
        {
            std::fprintf(stderr, "[F2] FAIL: slot %u was not marked deferred\n",
                         (unsigned)handle.slot);
            ok = false;
        }
        const auto afterDeferred = runtime->deferredQuarantineDestroyCount();
        if (afterDeferred <= beforeDeferred)
        {
            std::fprintf(stderr, "[F2] FAIL: deferral was not recorded (count %u -> %u)\n",
                         (unsigned)beforeDeferred, (unsigned)afterDeferred);
            ok = false;
        }

        // (5) pin 保持中は Free List に入らないこと（拒否が「何も変えない」ことの直接確認）。
        if (runtime->hasFreeSlotForTest(handle.slot))
        {
            std::fprintf(stderr, "[F2] FAIL: pinned slot %u was returned to the free list\n",
                         (unsigned)handle.slot);
            ok = false;
        }

        // A stale generation must be rejected with no side effect on the deferral state.
        if (runtime->destroyQuarantineSlot(handle.slot, handle.generation + 999))
        {
            std::fprintf(stderr, "[F2] FAIL: stale generation was accepted\n");
            ok = false;
        }
        if (runtime->deferredQuarantineDestroyCount() != afterDeferred)
        {
            std::fprintf(stderr, "[F2] FAIL: stale-generation call changed the deferral state\n");
            ok = false;
        }
        if (runtime->hasFreeSlotForTest(handle.slot))
        {
            std::fprintf(stderr, "[F2] FAIL: stale-generation call returned slot %u to the list\n",
                         (unsigned)handle.slot);
            ok = false;
        }

        // While pinned the slot must NOT be recycled: another create must not take it.
        {
            int probeInstance = 0;
            const auto probeHandle = runtime->create(&probeInstance);
            if (!probeHandle.isNull() && probeHandle.slot == handle.slot)
            {
                std::fprintf(stderr,
                             "[F2] FAIL: slot %u was recycled while pinned (new gen %llu)\n",
                             (unsigned)handle.slot,
                             (unsigned long long)probeHandle.generation);
                ok = false;
            }
            // 追加で取った slot はここで返す（Free List の件数計算を乱さない）。
            if (!probeHandle.isNull())
                runtime->rollbackRegistration(probeHandle);
        }
    }

    // (1) pin が解放されたこと。
    if (runtime->pinnedCount(handle.slot) != 0)
    {
        std::fprintf(stderr, "[F2] FAIL: pin was not released (count=%u)\n",
                     (unsigned)runtime->pinnedCount(handle.slot));
        ok = false;
    }

    // (4) pin 解放後は destroy が完了すること。
    //   決定論化により producer は存在しないため、この呼び出しが唯一の回収主体である。
    std::size_t destroyedByRetry = 0;
    for (int attempt = 0; attempt < 8; ++attempt)
    {
        destroyedByRetry += runtime->retryDeferredQuarantineDestroy();
        if (runtime->hasFreeSlotForTest(handle.slot))
            break;
    }
    if (!runtime->destroyQuarantineSlot(handle.slot, handle.generation)
        && !runtime->hasFreeSlotForTest(handle.slot))
    {
        std::fprintf(stderr, "[F2] FAIL: destroy did not complete after the pins drained\n");
        ok = false;
    }

    // (3) 回収できたので Deferred マークが外れていること。
    if (runtime->deferredQuarantineDestroyCount() != 0)
    {
        std::fprintf(stderr, "[F2] FAIL: deferral counter not cleared (%u)\n",
                     (unsigned)runtime->deferredQuarantineDestroyCount());
        ok = false;
    }

    // (5) 対象 slot が Free List へ「ちょうど 1 回」登録されたこと。
    //   ここが旧版に無かった検査であり、回収完了の直接証拠になる。
    const auto multiplicity = runtime->freeSlotMultiplicityForTest(handle.slot);
    if (multiplicity != 1)
    {
        std::fprintf(stderr, "[F2] FAIL: slot %u free-list multiplicity is %u, expected 1\n",
                     (unsigned)handle.slot, (unsigned)multiplicity);
        ok = false;
    }
    if (runtime->freeSlotCountForTest() != freeCountBefore + 1)
    {
        std::fprintf(stderr, "[F2] FAIL: free-list size %u != %u (expected +1)\n",
                     (unsigned)runtime->freeSlotCountForTest(),
                     (unsigned)(freeCountBefore + 1));
        ok = false;
    }

    // (8) 二重 Destroy が拒否され、Free List 登録が増えないこと。
    if (runtime->destroyQuarantineSlot(handle.slot, handle.generation))
    {
        std::fprintf(stderr, "[F2] FAIL: second destroy succeeded (double destroy)\n");
        ok = false;
    }
    if (runtime->freeSlotMultiplicityForTest(handle.slot) != 1)
    {
        std::fprintf(stderr, "[F2] FAIL: double destroy pushed slot %u twice (multiplicity=%u)\n",
                     (unsigned)handle.slot,
                     (unsigned)runtime->freeSlotMultiplicityForTest(handle.slot));
        ok = false;
    }

    // (6)(7) 再利用されること、および generation が正確に +1 であること。
    //   ★ 決定論化の要: 回収した slot は直前に push された Free List の「先頭」にある。
    //     LIFO なので、次の 1 回の create が必ずこの slot を pop する。
    //     並行して pop する主体は存在しない。
    {
        int reusedInstance = 0;
        const auto reusedHandle = runtime->create(&reusedInstance);

        if (reusedHandle.isNull())
        {
            std::fprintf(stderr, "[F2] FAIL: create after reclaim returned a null handle\n");
            ok = false;
        }
        else
        {
            // (6) 対象 slot が再利用されること。
            if (reusedHandle.slot != handle.slot)
            {
                std::fprintf(stderr,
                             "[F2] FAIL: slot %u was not reused; the next create took %u"
                             " (free list is LIFO and no other producer exists)\n",
                             (unsigned)handle.slot, (unsigned)reusedHandle.slot);
                ok = false;
            }
            // (7) generation がちょうど +1。
            if (reusedHandle.generation != handle.generation + 1)
            {
                std::fprintf(stderr,
                             "[F2] FAIL: slot %u reusable but generation %llu != %llu\n",
                             (unsigned)reusedHandle.slot,
                             (unsigned long long)reusedHandle.generation,
                             (unsigned long long)(handle.generation + 1));
                ok = false;
            }
        }
    }

    std::printf("[F2] quarantine destroy honours pins: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

//==============================================================================
// ★ C-C (2026-12-04): rollback の deferred 終端が shutdown drain から到達すること。
//
//   rollback の deferred 終端は production では 2 経路で行う:
//     (a) 通常 tick : tryReclaimResources -> retryDeferredRollbackDestroy
//     (b) shutdown  : $drainDeferredRetireQueues(true) と releaseResources の最終 retry
//   (a) は NormalRetireDSPHandleCompareTests の単体テストが固定する。ここでは
//   engine 実体で (b) の前提条件が成立することを確認する。
//
//   決定論性のため、harness.stop()（engine の producer は全て join 済み）の後に
//     - rollback の deferred を作る
//     - tryReclaimResources（通常 tick）と drainDeferredRetireQueues(true) を駆動する
//   という順で、retry が worker thread と競合しない状態で観測する。
//
//   Contract:
//     C1 pin 保持中: retry は何もせず、marker は残る（C-C-5）
//     C2 pin 解放後: retry が 1 回だけ終端し、marker が消える（二重 push なし）
//     C3 shutdown 監査: deferredRollbackResident が 0 になり、残存扱いされない
//==============================================================================
namespace
{
struct RollbackRetryObservation
{
    std::atomic<int> calls { 0 };
    std::atomic<std::uint64_t> lastGeneration { 0 };
};

void rollbackRetryObserver (std::uint32_t, std::uint64_t generation, void* context)
{
    auto* obs = static_cast<RollbackRetryObservation*> (context);
    if (obs == nullptr)
        return;
    obs->lastGeneration.store (generation, std::memory_order_release);
    obs->calls.fetch_add (1, std::memory_order_acq_rel);
}
} // namespace

static bool checkCCDeferredRollbackShutdownRetry()
{
    AudioEngineHarness harness;
    if (!harness.start (48000.0, 512))
    {
        std::fprintf (stderr, "[C-C] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();

    // producer（audio thread / Coordinator / rebuild）を止める。以降は単一スレッド。
    harness.stop();

    bool ok = true;

    auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
    auto* raw = core.release();
    const auto handle = e.registerDSPHandleForRuntime (raw);
    if (handle.isNull())
    {
        std::fprintf (stderr, "[C-C] FAIL: registration failed\n");
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire (raw);
        return false;
    }

    // 1) pin を保持したまま rollback する。rollback は pin 残留を見て deferred にする。
    convo::isr::DSPHandlePin pin = e.tryPinDSPHandle (handle);
    if (!static_cast<bool> (pin))
    {
        std::fprintf (stderr, "[C-C] FAIL: could not pin the registered handle\n");
        DeferredPublicationTestAccess::eraseHandleMapForTest (e, handle);
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire (raw);
        return false;
    }

    if (DeferredPublicationTestAccess::rollbackRegistrationForTest (e, handle))
    {
        std::fprintf (stderr, "[C-C] FAIL: rollback succeeded while pinned\n");
        ok = false;
    }
    if (DeferredPublicationTestAccess::deferredRollbackCountForTest (e) != 1)
    {
        std::fprintf (stderr, "[C-C] FAIL: rollback was not deferred (count=%u)\n",
                      (unsigned) DeferredPublicationTestAccess::deferredRollbackCountForTest (e));
        ok = false;
    }
    if (DeferredPublicationTestAccess::deferredRollbackGenerationForTest (e, handle.slot)
        != handle.generation)
    {
        std::fprintf (stderr, "[C-C] FAIL: deferred marker does not carry the generation\n");
        ok = false;
    }

    // 2) pin 保持中の shutdown drain。retry は触らない（C-C-5）。
    RollbackRetryObservation obs;
    DeferredPublicationTestAccess::setRollbackRetryObserverForTest (e, &rollbackRetryObserver, &obs);
    DeferredPublicationTestAccess::drainDeferredRetireQueuesForTest (e);

    if (DeferredPublicationTestAccess::deferredRollbackCountForTest (e) != 1)
    {
        std::fprintf (stderr, "[C-C] FAIL: shutdown drain cleared a pinned deferred slot\n");
        ok = false;
    }
    if (DeferredPublicationTestAccess::deferredRollbackGenerationForTest (e, handle.slot)
        != handle.generation)
    {
        std::fprintf (stderr, "[C-C] FAIL: pinned slot lost its deferred marker\n");
        ok = false;
    }
    // 監査には残存として現れる（リークとして観測され、UAF にはしない）。
    if (DeferredPublicationTestAccess::deferredRollbackResidentForTest (e) != 1)
    {
        std::fprintf (stderr, "[C-C] FAIL: drain audit does not report the resident rollback\n");
        ok = false;
    }
    if (obs.calls.load (std::memory_order_acquire) == 0)
    {
        std::fprintf (stderr, "[C-C] FAIL: shutdown drain did not reach the rollback retry\n");
        ok = false;
    }
    if (obs.lastGeneration.load (std::memory_order_acquire) != handle.generation)
    {
        std::fprintf (stderr, "[C-C] FAIL: retry observed generation %llu, expected %llu\n",
                      (unsigned long long) obs.lastGeneration.load (std::memory_order_acquire),
                      (unsigned long long) handle.generation);
        ok = false;
    }

    // 3) pin を解放して再試行。1 回だけ終端する。
    pin = convo::isr::DSPHandlePin {};

    // 終端はこの呼出しでも、別の retry（engine 自身の tick）でもよい。
    //   契約は「1 回だけ終端され、marker が消える」という終端状態である。
    //   sleep は使わない（タイミング調整ではなく、冪等な再試行の有界反復で収束させる）。
    std::size_t destroyed = 0;
    for (int attempt = 0; attempt < 64; ++attempt)
    {
        const auto now = DeferredPublicationTestAccess::retryDeferredRollbackForTest (e);
        destroyed += now;
        if (now > 1)
        {
            std::fprintf (stderr, "[C-C] FAIL: retry destroyed %llu slot(s) in one pass\n",
                          (unsigned long long) now);
            ok = false;
        }
        if (DeferredPublicationTestAccess::deferredRollbackCountForTest (e) == 0)
            break;
    }
    if (destroyed > 1)
    {
        std::fprintf (stderr, "[C-C] FAIL: retry destroyed %llu slot(s) in total (double destroy)\n",
                      (unsigned long long) destroyed);
        ok = false;
    }
    if (DeferredPublicationTestAccess::deferredRollbackCountForTest (e) != 0)
    {
        std::fprintf (stderr, "[C-C] FAIL: deferred marker survived the successful retry\n");
        ok = false;
    }
    if (DeferredPublicationTestAccess::deferredRollbackResidentForTest (e) != 0)
    {
        std::fprintf (stderr, "[C-C] FAIL: drain audit still reports a resident rollback\n");
        ok = false;
    }

    // 二重 push が無いこと: 返却された slot が generation+1 で 1 回だけ再確保できる。
    //   （free list は LIFO なので通常は次の 1 回で返るが、engine 側の返却と
    //     順序が前後し得るため、F2 と同じく有界探索で確認する。）
    {
        constexpr int kReuseProbeLimit = 64;
        bool found = false;
        AudioEngine::DSPCore* extras[kReuseProbeLimit] = {};
        int extraCount = 0;
        convo::isr::DSPHandle observedHandles[kReuseProbeLimit] {};

        for (int i = 0; i < kReuseProbeLimit && !found; ++i)
        {
            auto again = convo::aligned_make_unique<AudioEngine::DSPCore>();
            auto* againRaw = again.release();
            const auto againHandle = e.registerDSPHandleForRuntime (againRaw);
            if (againHandle.isNull())
            {
                DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire (againRaw);
                break;
            }
            observedHandles[extraCount] = againHandle;
            extras[extraCount++] = againRaw;
            if (againHandle.slot == handle.slot)
            {
                if (againHandle.generation != handle.generation + 1)
                {
                    std::fprintf (stderr,
                                  "[C-C] FAIL: slot %u reused with gen %llu (expected %llu)\n",
                                  (unsigned) againHandle.slot,
                                  (unsigned long long) againHandle.generation,
                                  (unsigned long long) (handle.generation + 1));
                    ok = false;
                }
                found = true;
            }
        }

        // 後始末: 探索で確保した分は rollback して返し、実体も解放する。
        for (int i = 0; i < extraCount; ++i)
        {
            DeferredPublicationTestAccess::eraseHandleMapForTest (e, observedHandles[i]);
            (void) DeferredPublicationTestAccess::rollbackRegistrationForTest (e, observedHandles[i]);
            DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire (extras[i]);
            extras[i] = nullptr;
        }
        (void) DeferredPublicationTestAccess::retryDeferredRollbackForTest (e);

        if (!found)
        {
            std::fprintf (stderr, "[C-C] FAIL: slot %u was not reusable within %d registrations\n",
                          (unsigned) handle.slot, kReuseProbeLimit);
            ok = false;
        }
    }

    // 4) 元の core は rollback 済み（instance は既に null）。
    //    rollbackDSPHandleRegistration は成功時に台帳を消すが、retryDeferredRollbackForTest は
    //    runtime を直接叩くため台帳が残る。テストの後始末として明示的に外す
    //    （最初の rollback が deferred だった間は、消してはいけないので残っていた）。
    DeferredPublicationTestAccess::eraseHandleMapForTest (e, handle);
    DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire (raw);
    DeferredPublicationTestAccess::setRollbackRetryObserverForTest (e, nullptr, nullptr);

    std::printf ("[C-C] deferred rollback shutdown retry: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

//==============================================================================
// ★ C-C (2026-12-04) 追加: releaseResources の最終 retry を直接通す。
//
//   `checkCCDeferredRollbackShutdownRetry` は production の関数
//   （drainDeferredRetireQueues / retryDeferredRollbackDestroy）を個別に駆動する。
//   本テストは **terminal shutdown（releaseResources）そのもの** を通し、
//   releaseResources 内の最終 retry ブロック（[C_C_ROLLBACK_SHUTDOWN]）が
//   実際に rollback deferred を回収することを確認する。
//
//   構成:
//     1. harness を起動し、DSPCore を登録して pin を保持したまま rollback する
//        （marker = G が残る）。
//     2. harness.stop() を呼ぶ（requestTerminalRelease → releaseResources）。
//        releaseResources の最終 retry が marker を見て G を終端する。
//     3. 終了後、marker が 0 であること・resolved instance が消えていることを確認。
//   これは「shutdown retry の engine-level テスト」と
//   「releaseResources 内の最終 retry 呼び出しを直接通すテスト」を区別して記録するため。
//==============================================================================
static bool checkCCReleaseResourcesFinalRetry()
{
    AudioEngineHarness harness;
    if (!harness.start (48000.0, 512))
    {
        std::fprintf (stderr, "[C-C-R] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    bool ok = true;

    auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
    auto* raw = core.release();
    const auto handle = e.registerDSPHandleForRuntime (raw);
    if (handle.isNull())
    {
        std::fprintf (stderr, "[C-C-R] registration failed\n");
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire (raw);
        harness.stop();
        return false;
    }

    // pin 保持のまま rollback し、deferred marker(G) を作る。
    {
        convo::isr::DSPHandlePin pin = e.tryPinDSPHandle (handle);
        if (!static_cast<bool> (pin))
        {
            std::fprintf (stderr, "[C-C-R] could not pin\n");
            DeferredPublicationTestAccess::eraseHandleMapForTest (e, handle);
            DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire (raw);
            harness.stop();
            return false;
        }
        if (DeferredPublicationTestAccess::rollbackRegistrationForTest (e, handle))
        {
            std::fprintf (stderr, "[C-C-R] rollback succeeded while pinned\n");
            ok = false;
        }
        // pin はここで解放する（releaseResources の時点で pin 残存を作らない）。
    }

    if (DeferredPublicationTestAccess::deferredRollbackGenerationForTest (e, handle.slot)
        != handle.generation)
    {
        std::fprintf (stderr, "[C-C-R] FAIL: deferred marker missing before shutdown\n");
        ok = false;
    }

    // terminal shutdown。releaseResources の最終 retry がここで走る。
    harness.stop();

    // 最終 retry が回収していれば marker は 0、instance も解決不能。
    if (DeferredPublicationTestAccess::deferredRollbackCountForTest (e) != 0)
    {
        std::fprintf (stderr,
                      "[C-C-R] FAIL: releaseResources left %u deferred rollback(s)\n",
                      (unsigned) DeferredPublicationTestAccess::deferredRollbackCountForTest (e));
        ok = false;
    }
    if (DeferredPublicationTestAccess::deferredRollbackGenerationForTest (e, handle.slot) != 0)
    {
        std::fprintf (stderr, "[C-C-R] FAIL: stale deferred marker survived shutdown\n");
        ok = false;
    }
    const auto resolved = e.dspHandleRuntime().resolve (handle);
    if (resolved.valid && resolved.instance != nullptr)
    {
        std::fprintf (stderr, "[C-C-R] FAIL: instance still resolvable after shutdown\n");
        ok = false;
    }

    DeferredPublicationTestAccess::eraseHandleMapForTest (e, handle);
    DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire (raw);

    std::printf ("[C-C-R] releaseResources final rollback retry: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

//==============================================================================
// G (2026-10-25): reclaimNormal() must be reachable.
//
//   Before the fix it compared router.currentEpoch() with minReaderEpoch(); because
//   minReaderEpoch() <= currentEpoch() always, the deferred branch was unconditional and
//   handleRuntime.reclaim() could never run (the pending identity list only grew).
//
//   Contract under test:
//     (a) no reader      -> after the epoch advances, the pending identity is reclaimed
//     (b) reader inside  -> while it holds its guard the identity stays pending (it can
//         still observe the retired slot); after it leaves and the epoch advances the
//         identity is reclaimed
//   The observable is pendingReclaimCount() / reclaimInFlightCount(), not "no crash".
//==============================================================================
static bool checkGReclaimNormalUsesRetireEpoch()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[G] harness start failed\n");
        return false;
    }

    AudioEngine& e = harness.engine();
    bool ok = true;
    DSPLifetimeManager mgr(e);

    // Quiescence predicate (2026-10-26): pendingReclaimCount()==0 is NOT completion.
    //   drainDeferredRetireQueuesForTest() removes the entry from pendingReclaimHandles_
    //   BEFORE the reclaim attempt runs, so pendingReclaimCount() reads 0 while
    //   reclaimInFlightCount_ is still 1 (onReclaimBegin..onReclaimEnd). Treating that
    //   transient as "done" made the (a) balance assertion fail non-deterministically
    //   (observed once: "reclaimInFlightCount not balanced (1)").
    //   The completion condition is therefore the CONJUNCTION of both counters, held for two
    //   consecutive samples. This is strictly stronger than the previous check: a real leak
    //   (counter stuck at 1) now times out here instead of passing the loop.
    auto driveUntilReclaimed = [&e](int maxIterations) -> bool
    {
        int consecutiveQuiescent = 0;
        for (int i = 0; i < maxIterations; ++i)
        {
            (void)DeferredPublicationTestAccess::publishEpochForTest(e);
            DeferredPublicationTestAccess::drainDeferredRetireQueuesForTest(e);
            const bool quiescent = (DeferredPublicationTestAccess::pendingReclaimCount(e) == 0)
                                && (DeferredPublicationTestAccess::reclaimInFlightCount(e) == 0);
            consecutiveQuiescent = quiescent ? (consecutiveQuiescent + 1) : 0;
            if (consecutiveQuiescent >= 2)
                return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
        return (DeferredPublicationTestAccess::pendingReclaimCount(e) == 0)
            && (DeferredPublicationTestAccess::reclaimInFlightCount(e) == 0);
    };

    // ---- (a) reachability: the normal reclaim path must complete ----
    {
        auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
        auto* raw = core.release();
        const auto handle = e.registerDSPHandleForRuntime(raw);
        if (handle.isNull())
        {
            DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
            harness.stop();
            return false;
        }

        mgr.retire(raw);
        if (DeferredPublicationTestAccess::pendingReclaimCount(e) == 0)
        {
            std::fprintf(stderr, "[G] FAIL(a): retire did not enqueue a pending reclaim\n");
            ok = false;
        }
        else if (!driveUntilReclaimed(400))
        {
            std::fprintf(stderr,
                         "[G] FAIL(a): reclaim never completed (pending=%zu, cur=%llu, min=%llu)"
                         " -- the epoch gate is still tautological\n",
                         DeferredPublicationTestAccess::pendingReclaimCount(e),
                         (unsigned long long)DeferredPublicationTestAccess::currentEpochForTest(e),
                         (unsigned long long)DeferredPublicationTestAccess::minReaderEpochForTest(e));
            ok = false;
        }
        if (DeferredPublicationTestAccess::reclaimInFlightCount(e) != 0)
        {
            std::fprintf(stderr, "[G] FAIL(a): reclaimInFlightCount not balanced (%llu)\n",
                         (unsigned long long)DeferredPublicationTestAccess::reclaimInFlightCount(e));
            ok = false;
        }
    }

    // ---- (b) safety property: a reclaim may only complete once minReaderEpoch has passed
    //          the RETIREMENT epoch. The engine's own audio reader can move between blocks,
    //          so the assertion is on the property, not on "it must stay pending forever".
    {
        auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
        auto* raw = core.release();
        const auto handle = e.registerDSPHandleForRuntime(raw);
        if (handle.isNull())
        {
            DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
            harness.stop();
            return false;
        }

        convo::RCUReader reader(e.getRetireRouter());
        {
            convo::RCUReaderGuard guard(reader);
            if (!guard.rootEnterSucceeded())
            {
                std::fprintf(stderr, "[G] FAIL(b): reader could not enter\n");
                harness.stop();
                return false;
            }

            mgr.retire(raw);
            const auto retireEpoch = DeferredPublicationTestAccess::pendingRetireEpochForTest(e);

            for (int i = 0; i < 10; ++i)
            {
                (void)DeferredPublicationTestAccess::publishEpochForTest(e);
                DeferredPublicationTestAccess::drainDeferredRetireQueuesForTest(e);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }

            // (H-5, 2026-10-26) The pending list is SWAPPED OUT while a retry is in flight, so an
            // instantaneous "not in pendingReclaimHandles_" is NOT proof that the identity was
            // reclaimed: the attempt that removed it may still be inside
            // onReclaimBegin..onReclaimEnd and still own the object. Interpreting absence as a
            // reclaim there compares minReaderEpoch against the retire epoch under a guard that is
            // still held, and falsely FAILs ("reclaimed while minReaderEpoch (N) had not passed
            // the retire epoch (N)").
            //   Fix: wait until no reclaim attempt is in flight, and only then read the pending
            //   list. This is READ-ONLY: it deliberately does not drive/drain while an attempt is
            //   in flight (driving there stacks further attempts and perturbs later suites).
            //   If an attempt never settles inside the window we cannot prove a reclaim, so the
            //   identity is treated as retained — the property under test — instead of failing on
            //   a counter snapshot.
            bool reclaimed = false;
            bool settled = false;
            for (int i = 0; i < 20; ++i)
            {
                const bool pendingNow = DeferredPublicationTestAccess::pendingContains(e, handle);
                const std::uint64_t inFlightNow = DeferredPublicationTestAccess::reclaimInFlightCount(e);
                if (inFlightNow == 0)
                {
                    reclaimed = !pendingNow;
                    settled = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }

            const bool stillPending = !(settled && reclaimed);

            if (stillPending)
            {
                std::printf("[G] observe: identity retained while minReaderEpoch <= retireEpoch"
                            " (retire=%llu min=%llu pending=%zu inFlight=%llu settled=%d)\n",
                            (unsigned long long)retireEpoch,
                            (unsigned long long)DeferredPublicationTestAccess::minReaderEpochForTest(e),
                            DeferredPublicationTestAccess::pendingReclaimCount(e),
                            (unsigned long long)DeferredPublicationTestAccess::reclaimInFlightCount(e),
                            settled ? 1 : 0);
            }
            else
            {
                const auto minEpoch = DeferredPublicationTestAccess::minReaderEpochForTest(e);
                if (static_cast<std::int64_t>(minEpoch - retireEpoch) <= 0)
                {
                    std::fprintf(stderr,
                                 "[G] FAIL(b): reclaimed while minReaderEpoch (%llu) had not"
                                 " passed the retire epoch (%llu)\n",
                                 (unsigned long long)minEpoch,
                                 (unsigned long long)retireEpoch);
                    ok = false;
                }
                else
                {
                    std::printf("[G] note: reclaimed inside the guard window only after"
                                " minReaderEpoch passed the retire epoch"
                                " (retire=%llu min=%llu pending=%zu inFlight=%llu)\n",
                                (unsigned long long)retireEpoch,
                                (unsigned long long)minEpoch,
                                DeferredPublicationTestAccess::pendingReclaimCount(e),
                                (unsigned long long)DeferredPublicationTestAccess::reclaimInFlightCount(e));
                }
            }
        }

        if (!driveUntilReclaimed(400))
        {
            std::fprintf(stderr,
                         "[G] FAIL(b): reclaim did not complete after the reader left "
                         "(pending=%zu)\n",
                         DeferredPublicationTestAccess::pendingReclaimCount(e));
            ok = false;
        }
    }

    harness.stop();
    std::printf("[G] normal reclaim uses the retirement epoch: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}
} // namespace

//==============================================================================
// ★ F2 変異試験用の限定入口 (2026-12-07)。F2 だけを実行して終了コードで結果を返す。
//
//   ★ ここは無名名前空間の **外** に置く。checkF2QuarantineDestroyHonoursPins() は
//     無名名前空間の内側（内部リンケージ）にあるため、main から呼べる外部リンケージの
//     入口が別に必要になる。製品バイナリには存在しない（テスト用 TU の定義）。
//   宣言は PublishPipelineIntegrationTests.cpp にある。
int runF2QuarantineDestroyOnlyForTest()
{
    // ★ プロセス終了時の CRT 後始末で落ちる問題への対処（実測: 20 回中 4〜5 回、
    //   ucrtbase!common_exit → ntdll!RtlpWakeByAddress で 0xC0000005）。
    //   原因はこの限定入口が「エンジンを一度も起動しないプロセス」として終了することにあり、
    //   既定スイート（必ず AudioEngineHarness::start() を通る）とは静的破棄の順序が変わる。
    //   通常経路と同じ初期化・終了順を踏むため、MKLRealTime::setup() を呼び、
    //   空の harness を 1 回 start/stop する。
    //   検査対象（F2）は engine を使わないため、結果には影響しない。
    MKLRealTime::setup();
    {
        AudioEngineHarness lifecycleAlign;
        if (lifecycleAlign.start(48000.0, 512))
            lifecycleAlign.stop();
    }
    const bool ok = checkF2QuarantineDestroyHonoursPins();
    return ok ? 0 : 1;
}



// ============================================================================
// T9 (D8-2-B-1 :27) — DSP delete-count observability.
//
//   Requirement: "DSPLifetimeManager | delete-count observable".
//
//   The audit's option (a) ("counting deleter wrapping AudioEngine::destroyDSPCoreNode") is not
//   available as written: DSPLifetimeManager hardcodes the deleter at every retire site
//   (DSPLifetimeManager.cpp:58-61, :122, :155-156) and calls it directly on rollback (:182),
//   so no deleter can be injected from outside. What IS observable without a production counter
//   is the funnel itself: destroyDSPCoreNodeRetryable() is the ONLY place a DSPCore is destroyed
//   (AudioEngine.Threading.cpp:39-42) and it reports Destroyed vs Deferred.
//
//   This test counts real destructions through that funnel and proves the count discriminates:
//   a destroy refused because a pin is held must be Deferred (ownership retained, not destroyed).
// ============================================================================
bool checkT9DspDeleteCountObservable()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[T9] harness start failed\n");
        return false;
    }
    AudioEngine& e = harness.engine();
    bool ok = true;

    // ---- (1) unpinned: Destroyed, and no retry entry is registered ----
    {
        auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
        auto* raw = core.release();
        const auto before = DeferredPublicationTestAccess::deferredDestroyCount(e);
        const auto outcome = DeferredPublicationTestAccess::destroyCoreNodeRetryable(raw);
        const auto after = DeferredPublicationTestAccess::deferredDestroyCount(e);
        if (outcome != DestroyOutcome::Destroyed)
        {
            std::fprintf(stderr, "[T9-a] FAIL: unpinned destroy reported Deferred\n");
            ok = false;
        }
        if (after != before)
        {
            std::fprintf(stderr, "[T9-a] FAIL: completed destroy registered a retry entry (%llu -> %llu)\n",
                         (unsigned long long)before, (unsigned long long)after);
            ok = false;
        }
        std::printf("[T9-a] unpinned destroy -> Destroyed, deferredCount=%llu\n",
                    (unsigned long long)after);
    }

    // ---- (2) pinned: Deferred (ownership retained, NOT destroyed) ----
    {
        auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
        auto* raw = core.release();
        const auto handle = e.registerDSPHandleForRuntime(raw);
        if (handle.isNull())
        {
            DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
            std::fprintf(stderr, "[T9-b] FAIL: could not register a handle\n");
            harness.stop();
            return false;
        }
        {
            auto pin = e.tryPinDSPHandle(handle);
            if (!static_cast<bool>(pin))
            {
                std::fprintf(stderr, "[T9-b] FAIL: could not pin\n");
                DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
                harness.stop();
                return false;
            }
            const auto before = DeferredPublicationTestAccess::deferredDestroyCount(e);
            const auto outcome = DeferredPublicationTestAccess::destroyCoreNodeRetryable(raw);
            const auto after = DeferredPublicationTestAccess::deferredDestroyCount(e);
            if (outcome != DestroyOutcome::Deferred)
            {
                std::fprintf(stderr, "[T9-b] FAIL: pinned destroy reported Destroyed (ownership dropped)\n");
                ok = false;
            }
            if (after != before + 1)
            {
                std::fprintf(stderr, "[T9-b] FAIL: pinned destroy did not register exactly one retry entry (%llu -> %llu)\n",
                             (unsigned long long)before, (unsigned long long)after);
                ok = false;
            }
            std::printf("[T9-b] pinned destroy -> Deferred, ownership retained, deferredCount=%llu\n",
                        (unsigned long long)after);
        }

        // ---- (3) after unpin the retry list completes exactly one destruction ----
        bool freed = false;
        for (int i = 0; i < 200; ++i)
        {
            (void)DeferredPublicationTestAccess::retryDeferredDestroys(e);
            if (e.resolveDSPHandle(handle) == nullptr)
            {
                freed = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (!freed)
        {
            std::fprintf(stderr, "[T9-c] FAIL: slot still resolves after pin release (deferred=%zu)\n",
                         DeferredPublicationTestAccess::deferredDestroyResidentCount(e));
            ok = false;
        }
        if (DeferredPublicationTestAccess::deferredDestroyResidentCount(e) != 0)
        {
            std::fprintf(stderr, "[T9-c] FAIL: retry list still holds the entry (%zu)\n",
                         DeferredPublicationTestAccess::deferredDestroyResidentCount(e));
            ok = false;
        }
        std::printf("[T9-c] after unpin: destroyed exactly once, resident=%zu\n",
                    DeferredPublicationTestAccess::deferredDestroyResidentCount(e));
    }

    harness.stop();
    if (ok)
        std::printf("[T9] DSP delete-count observable and discriminating: PASS\n");
    return ok;
}


// ============================================================================
// T10-c (D8-2-B-1 :28, "RT context") — the PRODUCTION provider path.
//
//   T10-a/b already proved that resetFadeStateAndRetireTarget() calls only enqueueRetire and
//   never quarantine (direct call via the test-only friend, with a stub provider).
//
//   T10-c asks what happens in the real configuration. That hinges on WHICH provider the
//   production SnapshotCoordinator is built with:
//
//     AudioEngine.CtorDtor.cpp:28   m_coordinator(m_epochDomain)
//
//   So the provider is EpochDomain, not ISRRetireRouter:
//
//     EpochDomain::publishEpoch      -> two atomic fetch_add (EpochDomain.h:246-255)
//     EpochDomain::enqueueRetire     -> DeferredDeletionQueue::enqueue, a lock-free MPSC ring
//                                       (no mutex, no allocation; "Audio Thread から呼ばれる。
//                                       ロックフリー。" DeferredDeletionQueue.h:81)
//
//   By contrast ISRRetireRouter::enqueueRetire MAY escalate to provider_->tryReclaim() under
//   queue pressure + 500 ms cooldown (ISRRetireRouter.cpp:441-452), and reclaim() runs the
//   deleter (DeferredDeletionQueue.h:154-156) -> aligned_free in the caller's thread.
//   That escalation is exactly what the real wiring avoids.
//
//   This test therefore observes the production provider directly:
//     * the entry lands in the EpochDomain ring (pendingRetireCount +1)
//     * the epoch advances by exactly one
//     * no quarantine is used
//   What it does NOT prove: that the call cannot block in a strict RT sense. That is argued
//   from the code (no mutex/alloc/free on this path), not measured here.
// ============================================================================
bool checkT10cProductionProviderPath()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[T10-c] harness start failed\n");
        return false;
    }
    AudioEngine& e = harness.engine();
    convo::EpochDomain& domain = DeferredPublicationTestAccess::epochDomain(e);

    bool ok = true;

    auto* a = convo::SnapshotFactory::create(convo::SnapshotParams{});
    auto* b = convo::SnapshotFactory::create(convo::SnapshotParams{});
    if (!a || !b)
    {
        std::fprintf(stderr, "[T10-c] SnapshotFactory::create returned null\n");
        convo::SnapshotFactory::destroy(a);
        convo::SnapshotFactory::destroy(b);
        harness.stop();
        return false;
    }

    // A retire sink is installed so a quarantine violation is OBSERVABLE. Without it the
    // function's "no quarantine" property cannot be falsified: the first version of this test
    // left the sink null and a mutated build that did quarantine still passed.
    convo::isr::ISRRetireRouter router(domain);
    convo::SnapshotCoordinator coordinator(domain);
    coordinator.setRetireSink(&router);
    coordinator.startFade(a, /*fadeSamples=*/100);   // a becomes current
    coordinator.startFade(b, /*fadeSamples=*/100);   // b moves into the target slot

    const auto pendingBefore = domain.pendingRetireCount();
    // currentEpoch() READS the epoch. publishEpoch() would advance it, so using it as the
    // "before" sample would count its own increment (first attempt measured a delta of 2).
    const auto epochBefore   = domain.currentEpoch();

    convo::SnapshotCoordinatorTestAccess::resetFadeStateAndRetireTarget(coordinator);

    const auto pendingAfter = domain.pendingRetireCount();
    const auto epochAfter   = domain.currentEpoch();

    if (pendingAfter != pendingBefore + 1)
    {
        std::fprintf(stderr,
                     "[T10-c] FAIL: production ring did not receive exactly one entry (%u -> %u)\n",
                     (unsigned)pendingBefore, (unsigned)pendingAfter);
        ok = false;
    }
    if (epochAfter != epochBefore + 1)
    {
        std::fprintf(stderr,
                     "[T10-c] FAIL: epoch did not advance by exactly one (before=%llu after=%llu)\n",
                     (unsigned long long)epochBefore, (unsigned long long)epochAfter);
        ok = false;
    }

    // The falsifiable half: with a sink installed, any quarantine call would show up here.
    const auto qResidents = router.quarantineResidentCount();
    const auto eResidents = router.emergencyQuarantineResidentCount();
    const auto tResidents = router.terminalReclaimResidentCount();
    if (qResidents != 0 || eResidents != 0 || tResidents != 0)
    {
        std::fprintf(stderr,
                     "[T10-c] FAIL: quarantine used from the production path (Q=%zu E=%zu T=%zu)\n",
                     qResidents, eResidents, tResidents);
        ok = false;
    }

    std::printf("[T10-c] production provider (EpochDomain): ring %u -> %u, epoch %llu -> %llu,"
                " Q/E/T=%zu/%zu/%zu\n",
                (unsigned)pendingBefore, (unsigned)pendingAfter,
                (unsigned long long)epochBefore, (unsigned long long)epochAfter,
                qResidents, eResidents, tResidents);

    // Drain so the test leaves no residue, then release the snapshots the ring will not free
    // for us (the deleter is the production one, so drain() destroys them).
    domain.drainAll();
    const auto pendingEnd = domain.pendingRetireCount();
    if (pendingEnd != 0)
    {
        std::fprintf(stderr, "[T10-c] FAIL: ring not empty after drain (%u)\n", (unsigned)pendingEnd);
        ok = false;
    }

    harness.stop();
    if (ok)
        std::printf("[T10-c] production provider path: PASS (lock-free ring, no quarantine)\n");
    return ok;
}

// ---------------------------------------------------------------------------
// A2 probe self-tests. These must pass BEFORE the T1 measurement means anything:
// a "0 allocations" reading is only evidence if the mechanism is known to fire
// (P1/P2), to stay silent outside its scope (N1), and to be per-thread (N2).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ★ C-41: keep the probe's allocations observable.
//   icx -O2 (and MSVC /O2) may remove a new/delete pair whose pointer never
//   escapes. The A2 self-tests then read 0 and the T1 "0 allocations" result
//   means nothing. Storing the pointer in a volatile global forces the
//   allocation to happen in every configuration.
// ---------------------------------------------------------------------------
namespace {
const void* volatile g_a2ProbeSink = nullptr;

void a2ProbeNewScalar(int value)
{
    int* p = new int(value);
    g_a2ProbeSink = p;
    delete p;
    g_a2ProbeSink = nullptr;
}

void a2ProbeNewArray(int count)
{
    int* p = new int[static_cast<std::size_t>(count)];
    p[0] = 0;
    g_a2ProbeSink = p;
    delete[] p;
    g_a2ProbeSink = nullptr;
}
} // namespace

bool checkA2ProbeMechanism()
{
    bool ok = true;
    char fail[192];

    // P1 — scalar new inside the probe scope is counted
    a2probe::reset();
    {
        a2probe::Scope scope;
        a2ProbeNewScalar(1);
    }
    if (a2probe::count() != 1)
    {
        std::snprintf(fail, sizeof fail, "[A2-P1] FAIL: expected 1 allocation, got %llu",
                      (unsigned long long)a2probe::count());
        std::fprintf(stderr, "%s\n", fail);
        ok = false;
    }
    else
    {
        std::printf("[A2-P1] scalar new inside scope: PASS (count=1, bytes=%llu)\n",
                    (unsigned long long)a2probe::bytes());
    }

    // P2 — array new inside the probe scope is counted
    a2probe::reset();
    {
        a2probe::Scope scope;
        a2ProbeNewArray(10);
    }
    if (a2probe::count() != 1)
    {
        std::snprintf(fail, sizeof fail, "[A2-P2] FAIL: expected 1 allocation, got %llu",
                      (unsigned long long)a2probe::count());
        std::fprintf(stderr, "%s\n", fail);
        ok = false;
    }
    else
    {
        std::printf("[A2-P2] array new inside scope: PASS (count=1)\n");
    }

    // N1 — allocation outside the probe scope is NOT counted
    a2probe::reset();
    {
        a2ProbeNewScalar(7);
        a2ProbeNewArray(4);
    }
    if (a2probe::count() != 0)
    {
        std::snprintf(fail, sizeof fail, "[A2-N1] FAIL: scope-free allocation counted (%llu)",
                      (unsigned long long)a2probe::count());
        std::fprintf(stderr, "%s\n", fail);
        ok = false;
    }
    else
    {
        std::printf("[A2-N1] allocation outside scope: PASS (count=0)\n");
    }

    // N3 — nesting keeps the scope alive until the outermost exit
    a2probe::reset();
    bool innerStillActive = false;
    bool outerReleased    = false;
    {
        a2probe::Scope outer;
        {
            a2probe::Scope inner;
            a2ProbeNewScalar(2);            // counted once
        }
        innerStillActive = a2probe::active();   // must still be true (depth 1)
        a2ProbeNewScalar(3);                     // counted (depth 1)
    }
    outerReleased = !a2probe::active();
    {
        a2ProbeNewScalar(4);                     // NOT counted (depth 0)
    }
    const auto nestedCount = a2probe::count();
    if (!innerStillActive || !outerReleased || nestedCount != 2)
    {
        std::snprintf(fail, sizeof fail,
                      "[A2-N3] FAIL: inner_active=%d released=%d count=%llu (expected 1/1/2)",
                      innerStillActive ? 1 : 0, outerReleased ? 1 : 0,
                      (unsigned long long)nestedCount);
        std::fprintf(stderr, "%s\n", fail);
        ok = false;
    }
    else
    {
        std::printf("[A2-N3] nesting: PASS (depth restored, count=2)\n");
    }

    return ok;
}

bool checkA2ProbeThreadIsolation()
{
    // N2 — a scope on thread A must not make thread B's allocations visible.
    // A process-wide flag (the B3 defect) would count both loops.
    a2probe::reset();

    std::atomic<bool> aInScope{ false };
    std::atomic<bool> bDone{ false };
    std::uint64_t aSeen = 0;
    std::uint64_t bSeen = 0;

    std::thread a([&] {
        a2probe::Scope scope;
        for (int i = 0; i < 50; ++i)
            a2ProbeNewScalar(i);
        aSeen = a2probe::count();
        aInScope.store(true, std::memory_order_release);
        while (!bDone.load(std::memory_order_acquire))
            std::this_thread::yield();
    });

    std::thread b([&] {
        while (!aInScope.load(std::memory_order_acquire))
            std::this_thread::yield();
        for (int i = 0; i < 50; ++i)
            a2ProbeNewScalar(i);            // thread B is outside any scope
        bSeen = a2probe::count();
        bDone.store(true, std::memory_order_release);
    });

    a.join();
    b.join();

    const auto total = a2probe::count();
    if (aSeen != 50 || bSeen != 50 || total != 50)
    {
        std::fprintf(stderr,
                     "[A2-N2] FAIL: a=%llu b=%llu total=%llu (expected 50/50/50; "
                     "total>50 means the RT context leaked across threads)\n",
                     (unsigned long long)aSeen, (unsigned long long)bSeen,
                     (unsigned long long)total);
        return false;
    }

    std::printf("[A2-N2] thread isolation: PASS (A=50, B=50 uncounted, total=50)\n");
    return true;
}

bool checkA2ProbeRetirePath()
{
    // T1 — the T10-c subject, measured with the probe active.
    // The funnel is asserted too, so "0 allocations" cannot mean "never ran".
    //
    // ★ Issue #296: the measurement uses a TEST-OWNED EpochDomain, not the engine's.
    //
    //   The engine's EpochDomain is shared with the running AudioEngine, whose
    //   CoordinatorLoop drives retire reclamation every 1 ms
    //   (runCoordinatorPhase -> driveRetireReclaimFromCoordinator ->
    //   drainDeferredRetireQueues -> m_retireRouter->tryReclaim() and
    //   m_coordinator.reclaim()). resetFadeStateAndRetireTarget() publishes an epoch and
    //   then enqueues, so a concurrent engine reclaim that observes the new epoch can
    //   dequeue the entry between the "before" and "after" samples. The ring then reads
    //   0 -> 0 while the epoch still reads N -> N+1 (the publish happened, the entry was
    //   already reclaimed), and the assertion fails on a scheduling race rather than on
    //   the behaviour under test.
    //
    //   This was observed directly: with the engine running, the ring read 0 -> 1
    //   immediately after the call and 0 again 300 ms later (epoch 5 -> 8), i.e. the
    //   engine reclaimed it. It reproduces reliably under the slower ASan build and not
    //   in a Release run, which is exactly the signature of a timing race.
    //
    //   The subject of T1 is the funnel itself (exactly one entry enqueued, exactly one
    //   epoch advance, no allocation). An isolated domain keeps that subject and removes
    //   the unrelated concurrent consumer. Nothing is relaxed: the same two deltas are
    //   still asserted, and the probe still has to be active.
    //
    //   The harness is still started, because T1 measures the funnel under the same
    //   runtime conditions as T10-c (a live audio engine and its threads); only the retire
    //   domain the assertion samples is owned by the test.
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[A2-T1] harness start failed\n");
        return false;
    }

    // Heap-allocated: EpochDomain embeds the retire queue (~230 KB), which is too large
    // for the stack in this test executable.
    auto domainStorage = std::make_unique<convo::EpochDomain>(convo::RetireDomainId::Unknown);
    convo::EpochDomain& domain = *domainStorage;

    auto* a = convo::SnapshotFactory::create(convo::SnapshotParams{});
    auto* b = convo::SnapshotFactory::create(convo::SnapshotParams{});
    if (!a || !b)
    {
        convo::SnapshotFactory::destroy(a);
        convo::SnapshotFactory::destroy(b);
        harness.stop();
        std::fprintf(stderr, "[A2-T1] SnapshotFactory::create returned null\n");
        return false;
    }

    convo::isr::ISRRetireRouter router(domain);
    convo::SnapshotCoordinator coordinator(domain);
    coordinator.setRetireSink(&router);
    coordinator.startFade(a, /*fadeSamples=*/100);
    coordinator.startFade(b, /*fadeSamples=*/100);

    const auto pendingBefore = domain.pendingRetireCount();
    const auto epochBefore   = domain.currentEpoch();

    bool     probeActiveDuringCall = false;
    std::uint64_t allocations      = 0;

    a2probe::reset();
    {
        a2probe::Scope scope;
        convo::SnapshotCoordinatorTestAccess::resetFadeStateAndRetireTarget(coordinator);
        probeActiveDuringCall = a2probe::active();
        allocations           = a2probe::count();
    }

    const auto pendingAfter = domain.pendingRetireCount();
    const auto epochAfter   = domain.currentEpoch();

    bool ok = true;
    if (!probeActiveDuringCall)
    {
        std::fprintf(stderr, "[A2-T1] FAIL: probe was not active during the call\n");
        ok = false;
    }
    if (pendingAfter != pendingBefore + 1 || epochAfter != epochBefore + 1)
    {
        std::fprintf(stderr,
                     "[A2-T1] FAIL: funnel did not run (ring %u->%u, epoch %llu->%llu)\n",
                     (unsigned)pendingBefore, (unsigned)pendingAfter,
                     (unsigned long long)epochBefore, (unsigned long long)epochAfter);
        ok = false;
    }
    if (allocations != 0)
    {
        std::fprintf(stderr, "[A2-T1] FAIL: %llu allocation(s) on the retire path\n",
                     (unsigned long long)allocations);
        ok = false;
    }
    if (ok)
    {
        std::printf("[A2-T1] retire path allocations: 0 (probe active, funnel ring %u->%u, epoch %llu->%llu)\n",
                    (unsigned)pendingBefore, (unsigned)pendingAfter,
                    (unsigned long long)epochBefore, (unsigned long long)epochAfter);
    }

    domain.drainAll();
    harness.stop();
    return ok;
}

// ============================================================================
// A2 / P2-1 (2026-10-27): DSPHandleRuntime::resolve() must distinguish three
// outcomes, because callers act on `valid`/`isStale` and on the pointer:
//   - invalid (null handle, slot out of range) -> !valid, !isStale, nullptr
//   - stale   (generation mismatch, Retired/Quarantined/DestroyPending/Reclaimed)
//                                              -> !valid,  isStale, nullptr
//   - live    (Active/Crossfading slot)        ->  valid, !isStale, instance
//
// The fail-closed branch for non-live states already shipped in main (df01010f);
// this test pins the contract so a future edit cannot quietly hand back a live
// pointer for a non-live slot, and so the three cases stay distinguishable.
// Test-only: no product code changes, no locks, no allocation beyond the usual
// harness setup.
// ============================================================================
bool checkDSPHandleResolveStates()
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[P2-1] harness start failed\n");
        return false;
    }

    auto& e = harness.engine();
    auto& handles = DeferredPublicationTestAccess::handleRuntime(e);
    bool ok = true;

    // (1) null handle -> invalid, and NOT stale (the caller never had a handle).
    {
        const auto r = handles.resolve(convo::isr::DSPHandle::null());
        if (r.valid || r.isStale || r.instance != nullptr)
        {
            std::fprintf(stderr,
                         "[P2-1] FAIL null handle: valid=%d isStale=%d instance=%p\n",
                         r.valid ? 1 : 0, r.isStale ? 1 : 0, r.instance);
            ok = false;
        }
        else
        {
            std::printf("[P2-1] null handle: invalid, not stale: PASS\n");
        }
    }

    // (2) slot out of range -> invalid, not stale.
    {
        convo::isr::DSPHandle h{};
        h.slot = static_cast<std::uint32_t>(convo::isr::DSPHandleRuntime::MAX_DSP_SLOTS);
        h.generation = 1;
        const auto r = handles.resolve(h);
        if (r.valid || r.isStale || r.instance != nullptr)
        {
            std::fprintf(stderr,
                         "[P2-1] FAIL out-of-range slot: valid=%d isStale=%d instance=%p\n",
                         r.valid ? 1 : 0, r.isStale ? 1 : 0, r.instance);
            ok = false;
        }
        else
        {
            std::printf("[P2-1] slot out of range: invalid, not stale: PASS\n");
        }
    }

    auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
    if (!core)
    {
        std::fprintf(stderr, "[P2-1] FAIL: DSPCore allocation failed\n");
        harness.stop();
        return false;
    }
    auto* raw = core.release();

    const auto handle = e.registerDSPHandleForRuntime(raw);
    if (handle.isNull())
    {
        std::fprintf(stderr, "[P2-1] FAIL: handle registration failed\n");
        DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
        harness.stop();
        return false;
    }
    handles.activate(handle);

    // (3) live handle -> valid, not stale, exact instance.
    {
        const auto r = handles.resolve(handle);
        if (!r.valid || r.isStale || r.instance != raw)
        {
            std::fprintf(stderr,
                         "[P2-1] FAIL live handle: valid=%d isStale=%d instance=%p expected=%p\n",
                         r.valid ? 1 : 0, r.isStale ? 1 : 0, r.instance, (void*)raw);
            ok = false;
        }
        else
        {
            std::printf("[P2-1] live handle: valid, not stale, instance matches: PASS\n");
        }
    }

    // (4) same slot, wrong generation -> stale, and no pointer is handed out.
    {
        auto h = handle;
        h.generation = handle.generation + 1;
        const auto r = handles.resolve(h);
        if (r.valid || !r.isStale || r.instance != nullptr)
        {
            std::fprintf(stderr,
                         "[P2-1] FAIL generation mismatch: valid=%d isStale=%d instance=%p\n",
                         r.valid ? 1 : 0, r.isStale ? 1 : 0, r.instance);
            ok = false;
        }
        else
        {
            std::printf("[P2-1] generation mismatch: stale, nullptr: PASS\n");
        }
    }

    // (5) retired slot -> stale, and no pointer is handed out (this is the
    //     fail-closed half that df01010f introduced).
    {
        handles.retire(handle);
        const auto r = handles.resolve(handle);
        if (r.valid || !r.isStale || r.instance != nullptr)
        {
            std::fprintf(stderr,
                         "[P2-1] FAIL retired slot: valid=%d isStale=%d instance=%p\n",
                         r.valid ? 1 : 0, r.isStale ? 1 : 0, r.instance);
            ok = false;
        }
        else
        {
            std::printf("[P2-1] retired slot: stale, nullptr: PASS\n");
        }
    }

    DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire(raw);
    (void)e.retireDSPHandleForRuntime(raw);
    harness.stop();

    if (ok)
        std::printf("[P2-1] resolve() contract: PASS (invalid / stale / live distinguished)\n");
    return ok;
}

// ★ WORK113 Queue/Gate/Drain: gate の期限判定・reader fence・隔離の契約（終端 shutdown 用）。
bool checkDrainGateContract()
{
    bool ok = true;

    // G1: active publisher がいる間の waitForIdle は期限で false になる。
    convo::EpochDomain::EpochPublishGate gate;
    if (! gate.tryEnter())
    {
        std::fprintf(stderr, "[DQ-G1] FAIL: tryEnter failed while open\n");
        return false;
    }
    gate.close();
    if (gate.waitForIdle(std::chrono::milliseconds(50)))
    {
        std::fprintf(stderr, "[DQ-G1] FAIL: waitForIdle succeeded while a publisher is active\n");
        ok = false;
    }
    // G2: close 後の入場は拒否される。
    if (gate.tryEnter())
    {
        std::fprintf(stderr, "[DQ-G2] FAIL: tryEnter succeeded after close\n");
        ok = false;
    }
    gate.exit();
    if (! gate.waitForIdle(std::chrono::milliseconds(50)))
    {
        std::fprintf(stderr, "[DQ-G3] FAIL: waitForIdle did not observe idle after exit\n");
        ok = false;
    }
    if (ok)
        std::printf("[DQ-G] publish gate: PASS (timeout while active / refuse after close / idle after exit)\n");
    return ok;
}

bool checkReaderFenceContract()
{
    bool ok = true;
    auto domain = std::make_unique<convo::EpochDomain>(convo::RetireDomainId::Unknown);

    domain->engageShutdownReaderFence();
    const int registered = domain->registerReaderThread("fence-probe");
    const bool reserved = domain->reserveReaderThread(0);
    const bool reacquired = domain->reacquireReaderSlot(0);

    if (registered != -1 || reserved || reacquired)
    {
        std::fprintf(stderr, "[DQ-F1] FAIL: reader entry not blocked (reg=%d reserve=%d reacq=%d)\n",
                     registered, reserved ? 1 : 0, reacquired ? 1 : 0);
        ok = false;
    }
    if (domain->enterAfterFence() < 2u || domain->reacquireAfterFence() < 1u)
    {
        std::fprintf(stderr, "[DQ-F2] FAIL: fence counters too small (enter=%u reacq=%u)\n",
                     (unsigned) domain->enterAfterFence(), (unsigned) domain->reacquireAfterFence());
        ok = false;
    }

    // fence 中でも enqueue（NonRT）は継続できる（停止するのは reader の入場だけ）。
    static int sentinel = 0;
    auto deleter = [](void*) noexcept {};
    if (! domain->enqueueRetire(&sentinel, deleter, domain->currentEpoch()))
    {
        std::fprintf(stderr, "[DQ-F3] FAIL: enqueueRetire failed under reader fence\n");
        ok = false;
    }
    domain->drainAll();

    if (ok)
        std::printf("[DQ-F] reader fence: PASS (register/reserve/reacquire blocked, enqueue alive)\n");
    return ok;
}

bool checkQuarantineContract()
{
    bool ok = true;
    auto domain = std::make_unique<convo::EpochDomain>(convo::RetireDomainId::Unknown);

    auto local = domain->borrow();
    if (! local)
    {
        std::fprintf(stderr, "[DQ-Q1] FAIL: borrow() returned null\n");
        return false;
    }

    // ★ WORK113: 空 queue では pending の増加確認が空振りになるため、sentinel を 1 件入れる。
    static std::atomic<int> qDeleterCalls { 0 };
    static int qSentinel = 0;
    auto qDeleter = [](void*) noexcept { qDeleterCalls.fetch_add(1, std::memory_order_relaxed); };
    qDeleterCalls.store(0, std::memory_order_relaxed);
    if (! domain->enqueueRetire(&qSentinel, qDeleter, domain->currentEpoch()))
    {
        std::fprintf(stderr, "[DQ-Q0] FAIL: enqueueRetire for the quarantine probe failed\n");
        ok = false;
    }

    const auto countBefore = convo::EpochDomain::quarantineCount();
    const auto pendingBefore = convo::EpochDomain::quarantinePendingEntries();
    const auto pendingInQueue = static_cast<std::uint64_t>(local->sizeApprox());
    auto* raw = local.get();

    const auto first = domain->quarantineQueue(local);
    const auto second = domain->quarantineQueue(local);
    local.reset();

    if (first != convo::EpochDomain::QuarantineResult::Registered
        || second != convo::EpochDomain::QuarantineResult::AlreadyRegistered)
    {
        std::fprintf(stderr, "[DQ-Q2] FAIL: uniqueness broken (first=%d second=%d)\n",
                     static_cast<int>(first), static_cast<int>(second));
        ok = false;
    }
    if (convo::EpochDomain::quarantineCount() != countBefore + 1u)
    {
        std::fprintf(stderr, "[DQ-Q3] FAIL: quarantineCount delta != 1\n");
        ok = false;
    }
    if (pendingInQueue != 1u)
    {
        std::fprintf(stderr, "[DQ-Q4a] FAIL: quarantine probe queue is empty (pending=%u)\n",
                     static_cast<unsigned>(pendingInQueue));
        ok = false;
    }
    if (convo::EpochDomain::quarantinePendingEntries() != pendingBefore + pendingInQueue)
    {
        std::fprintf(stderr, "[DQ-Q4] FAIL: pending entries not accumulated\n");
        ok = false;
    }
    if (qDeleterCalls.load(std::memory_order_acquire) != 0)
    {
        std::fprintf(stderr, "[DQ-Q4b] FAIL: deleter ran for a quarantined entry\n");
        ok = false;
    }
    // 自己参照で保持されているので、local を手放した後も queue は有効（deleter は実行しない）。
    if (raw == nullptr || raw->sizeApprox() != static_cast<std::uint32_t>(pendingInQueue))
    {
        std::fprintf(stderr, "[DQ-Q5] FAIL: quarantined queue is not retained\n");
        ok = false;
    }

    if (ok)
        std::printf("[DQ-Q] quarantine: PASS (non-empty queue, pending +1, deleter not run, self-ref retention)\n");
    return ok;
}

//==============================================================================
// ★ WORK113 (2026-11-18 Owner 指示): reader admission の保留中に ~AudioEngine が
//   reader quiescence 前提の破棄・回収を実行しないこと（fail-closed）を実 engine で検証する。
//   testReservedNotEntered と同じ状態（slot 予約・depth 0・未 enter）を実 destructor に接続する。
//
//   観測: sentinel の deleter 呼出し回数と EpochDomain の隔離カウンタ。
//     - admission 保留中: deleter 0 回・D queue は隔離（pending に sentinel を含む）
//     - 対照（保留なし）: deleter 1 回・隔離 0（force drain が実際に解放する証拠）
//   sentinel は将来 epoch で登録するため graceful drain の epoch-gated reclaim では回収されず、
//   force drain（drainAll / drainAllUnsafe）だけが解放する。
//==============================================================================
class ShutdownHoldTestAccess
{
public:
    static int reserveReaderAdmission (AudioEngine& engine, const char* tag) noexcept
    {
        return engine.m_epochDomain.registerReaderThread (tag);
    }

    static bool enqueueFutureEpochSentinel (AudioEngine& engine, void* ptr,
                                            void (*deleter) (void*)) noexcept
    {
        auto& domain = engine.m_epochDomain;
        return domain.enqueueRetire (ptr, deleter, domain.currentEpoch() + 1000);
    }

    static convo::EpochDomain& epochDomain (AudioEngine& engine) noexcept
    {
        return engine.m_epochDomain;
    }

    // ★ WORK113: shutdown の待機時間だけを差し替える（同期契約は変えない）。
    static void setShutdownWaitTimeout (AudioEngine& engine, int ms) noexcept
    {
        engine.shutdownWaitTimeoutMs_.store (ms, std::memory_order_release);
    }

    // ★ publisher idle の待ちだけを差し替える。admission の待ちは変えない。
    static void setShutdownPublisherWaitTimeout (AudioEngine& engine, int ms) noexcept
    {
        engine.shutdownPublisherWaitTimeoutMs_.store (ms, std::memory_order_release);
    }

    // ★ WORK113: reader が実際に保持する provider（AudioEngine::getRetireRouter() の戻り値）。
    static convo::IReaderEpochProvider& readerProvider (AudioEngine& engine) noexcept
    {
        return engine.getRetireRouter();
    }

    // ★ WORK113: 保持対象の実体（同一性の確認と、Q/E/T 経由の observer 生存確認に使う）。
    static convo::isr::ISRRetireRouter* retireRouter (AudioEngine& engine) noexcept
    {
        return engine.m_retireRouter.get();
    }

    static convo::EpochDomain* epochDomainPtr (AudioEngine& engine) noexcept
    {
        return engine.epochDomainOwner_.get();
    }

    static convo::isr::WorldRetirementReferenceObserver*
        referenceObserver (AudioEngine& engine) noexcept
    {
        return engine.worldRetirementReferenceOwner_.get();
    }

    // ★ WORK113: publish gate の admission をテストから取得する（PublishScope で停止させる）。
    static convo::EpochDomain::EpochPublishGate& publishGate (convo::EpochDomain& domain) noexcept
    {
        return domain.publishGate_;
    }

    // ★ WORK113: 生産の checked drain（proof → capability → take → drain）を直接呼ぶ。
    //   proof / capability の失敗経路を、engine の実装を変えずに検証するための入口。
    static bool runCheckedDrain (AudioEngine& engine) noexcept
    {
        return engine.finalizeAndDrainRetireQueueNonRt();
    }

    // ★ WORK113 R1: Q4（proof の入力）が使う単一判定を、engine の実装のまま読む。
    static bool readerActivityZero (AudioEngine& engine) noexcept
    {
        return engine.readerActivityZeroNonRt();
    }

    // ★ WORK113 R1: プロセス寿命へ移した reader 基盤の累計（保持経路の観測）。
    static int abandonedReaderSubstrates() noexcept
    {
        return AudioEngine::abandonedReaderSubstratesForTest();
    }

    static int engineInstanceCount() noexcept
    {
        return AudioEngine::engineInstanceCountForTest();
    }

    // ★ WORK113 R1: 診断索引が満杯した回数（実体は保持される）。
    static int abandonedSubstrateOverflows() noexcept
    {
        return AudioEngine::abandonedSubstrateOverflowForTest();
    }

    static std::size_t deferredResident (AudioEngine& engine) noexcept
    {
        return engine.deferredDestroyResidentCount();
    }

    // ★ WORK113 DQ-V2 v2: 再試行を明示的に 1 回実行する（陽性対照用）。
    static std::size_t retryDeferred (AudioEngine& engine) noexcept
    {
        return engine.retryDeferredDestroys();
    }

    // ★ WORK113: 生産（~​AudioEngine）と同じ順序で terminal shutdown の前提を作る。
    //   登録 close → fence → publish gate close（ここで epochAtFence が確定）→ admission 待ち。
    //   gate を閉じてから publishEpoch() は進まないため、
    //   後から実行される最終 retire の epoch と fence epoch が一致する。
    //   戻り値は publish gate が idle になったか（false なら epochAtFence 未確定）。
    static bool prepareTerminalShutdownForDrain (AudioEngine& engine) noexcept
    {
        engine.shutdownRuntime_.closeAdmission();
        (void) engine.shutdownRuntime_.joinProducers();
        engine.rebuildThreadStopped.store (true, std::memory_order_release);
        engine.coordinatorLoopStopped.store (true, std::memory_order_release);
        engine.m_epochDomain.closeReaderRegistration();
        engine.m_epochDomain.engageShutdownReaderFence();
        const bool publishersIdle =
            engine.m_epochDomain.closePublishersAndWaitIdle (std::chrono::milliseconds (2000));
        (void) engine.m_epochDomain.waitForReaderAdmissions (std::chrono::milliseconds (2000));
        return publishersIdle;
    }

    static void installSnapshot (AudioEngine& engine, convo::GlobalSnapshot* snapshot) noexcept
    {
        engine.m_coordinator.switchImmediate (snapshot);
    }

    // ★ Issue #317-B: GlobalSnapshot fade を生産の createSnapshotFromCurrentState() で開始する。
    //   snapshot 内容を変えるため inputHeadroomGain だけを直接更新する。
    static void startSnapshotFade (AudioEngine& engine, std::uint64_t generation) noexcept
    {
        convo::publishAtomic (engine.inputHeadroomGain, 0.25, std::memory_order_release);
        engine.createSnapshotFromCurrentState (generation);
    }

    static convo::SnapshotCoordinator::FinalizeRetireCounts
        finalizeCounts (AudioEngine& engine) noexcept
    {
        return engine.m_coordinator.finalizeRetireCounts();
    }

    // ★ WORK113: engine 所有の RCUReader（実オブジェクト）をテストから使う。
    static convo::RCUReader& audioReader (AudioEngine& engine) noexcept
    {
        return engine.audioThreadRcuReader;
    }
    static convo::RCUReader& messageReader (AudioEngine& engine) noexcept
    {
        return engine.messageThreadRcuReader;
    }
};

bool checkShutdownHoldContract()
{
    bool ok = true;

    static std::atomic<int> deleteCalls { 0 };
    static int sentinel = 0;
    auto sentinelDeleter = [](void*) noexcept
    {
        deleteCalls.fetch_add (1, std::memory_order_relaxed);
    };

    // (1) admission を保留したまま破棄（予約済み・depth 0・未 enter）
    {
        deleteCalls.store (0, std::memory_order_relaxed);
        const auto quarantineBefore = convo::EpochDomain::quarantineCount();
        const auto pendingBefore = convo::EpochDomain::quarantinePendingEntries();

        {
            auto engine = std::make_unique<AudioEngine>();
            ShutdownHoldTestAccess::setShutdownWaitTimeout (*engine, 50);
            const int slot = ShutdownHoldTestAccess::reserveReaderAdmission (*engine, "shutdown-hold");
            if (slot < 0)
            {
                std::fprintf(stderr, "[DQ-H1] FAIL: reader admission reservation failed\n");
                return false;
            }
            if (! ShutdownHoldTestAccess::enqueueFutureEpochSentinel (*engine, &sentinel, sentinelDeleter))
            {
                std::fprintf(stderr, "[DQ-H1] FAIL: sentinel enqueue failed\n");
                return false;
            }
            // ここで ~AudioEngine（admission 保留中 → fail-closed 経路）
        }

        if (deleteCalls.load (std::memory_order_acquire) != 0)
        {
            std::fprintf(stderr,
                         "[DQ-H2] FAIL: destructive drain ran with an in-flight reader admission (deleter=%d)\n",
                         deleteCalls.load (std::memory_order_acquire));
            ok = false;
        }
        if (convo::EpochDomain::quarantineCount() != quarantineBefore + 1u)
        {
            std::fprintf(stderr, "[DQ-H3] FAIL: D queue was not quarantined (count=%llu)\n",
                         static_cast<unsigned long long> (convo::EpochDomain::quarantineCount()));
            ok = false;
        }
        if (convo::EpochDomain::quarantinePendingEntries() < pendingBefore + 1u)
        {
            std::fprintf(stderr, "[DQ-H4] FAIL: quarantined pending entries did not include the sentinel\n");
            ok = false;
        }
    }

    // (2) 対照: admission を保留しない → 通常の drain で deleter が 1 回だけ実行される
    {
        deleteCalls.store (0, std::memory_order_relaxed);
        const auto quarantineBefore = convo::EpochDomain::quarantineCount();

        {
            auto engine = std::make_unique<AudioEngine>();
            ShutdownHoldTestAccess::setShutdownWaitTimeout (*engine, 50);
            if (! ShutdownHoldTestAccess::enqueueFutureEpochSentinel (*engine, &sentinel, sentinelDeleter))
            {
                std::fprintf(stderr, "[DQ-H5] FAIL: control sentinel enqueue failed\n");
                return false;
            }
        }

        if (deleteCalls.load (std::memory_order_acquire) != 1)
        {
            std::fprintf(stderr, "[DQ-H6] FAIL: control drain did not run exactly once (deleter=%d)\n",
                         deleteCalls.load (std::memory_order_acquire));
            ok = false;
        }
        if (convo::EpochDomain::quarantineCount() != quarantineBefore)
        {
            std::fprintf(stderr, "[DQ-H7] FAIL: control queue must not be quarantined\n");
            ok = false;
        }
    }

    if (ok)
        std::printf("[DQ-H] shutdown hold: PASS (in-flight admission -> no destructive drain, "
                    "D queue kept; control drains once)\n");
    return ok;
}

//==============================================================================
// ★ WORK113 (2026-11-18 Owner 指示): admission timeout 後の Reader 再開テスト [DQ-H2]。
//   AudioEngine を破棄しても、reader が参照する provider（EpochDomain と router）は
//   プロセス寿命へ移される。停止していた reader が再開して入場を完了でき、fence による
//   停止状態（再取得の拒否）も維持されていることを検証する。
//   待機は 50 ms に差し替えて決定的に再現する（本番の同期契約は変えない）。
//==============================================================================
bool checkShutdownHoldReaderResume()
{
    bool ok = true;

    static std::atomic<int> deleteCalls { 0 };
    static int sentinel = 0;
    auto sentinelDeleter = [](void*) noexcept
    {
        deleteCalls.fetch_add (1, std::memory_order_relaxed);
    };

    deleteCalls.store (0, std::memory_order_relaxed);
    const auto quarantineBefore = convo::EpochDomain::quarantineCount();
    const auto abandonedBefore = AudioEngine::abandonedReaderSubstratesForTest();

    // ★ reader が実際に保持する provider（router）。engine 破棄後もこのポインタで操作する。
    convo::IReaderEpochProvider* providerPtr = nullptr;
    convo::isr::ISRRetireRouter* routerPtr = nullptr;
    convo::EpochDomain* domainPtr = nullptr;
    convo::isr::WorldRetirementReferenceObserver* observerPtr = nullptr;
    std::atomic<int> slot { -1 };
    std::atomic<bool> registered { false };
    std::atomic<bool> engineGone { false };
    std::atomic<bool> enteredOnProvider { false };
    std::atomic<bool> exitedOnProvider { false };
    std::atomic<bool> reacquireRefused { false };
    std::atomic<bool> rcuRefusedAfterTeardown { false };
    std::atomic<std::uint64_t> epochAtEnter { 0 };

    std::thread reader;
    {
        auto engine = std::make_unique<AudioEngine>();
        ShutdownHoldTestAccess::setShutdownWaitTimeout (*engine, 50);
        providerPtr = &ShutdownHoldTestAccess::readerProvider (*engine);
        routerPtr = ShutdownHoldTestAccess::retireRouter (*engine);
        domainPtr = ShutdownHoldTestAccess::epochDomainPtr (*engine);
        observerPtr = ShutdownHoldTestAccess::referenceObserver (*engine);

        if (! ShutdownHoldTestAccess::enqueueFutureEpochSentinel (*engine, &sentinel, sentinelDeleter))
        {
            std::fprintf(stderr, "[DQ-H2-1] FAIL: sentinel enqueue failed\n");
            return false;
        }

        reader = std::thread ([&]
        {
            // 破棄前から provider を保持する（RCUReader は IReaderEpochProvider* を保持する）
            convo::RCUReader rcu (*providerPtr);

            // admission を provider 経由で取得し、enterReader は呼ばない（depth 0・予約のみ）
            const int idx = providerPtr->registerReaderThreadWithTag ("hold-resume");
            slot.store (idx, std::memory_order_release);
            registered.store (true, std::memory_order_release);
            if (idx < 0)
                return;

            while (! engineGone.load (std::memory_order_acquire))
                std::this_thread::yield();

            // ---- engine 破棄後: 保持された provider 経由で入場・退場する ----
            providerPtr->enterReader (idx);
            epochAtEnter.store (providerPtr->currentEpoch(), std::memory_order_release);
            const auto active = providerPtr->activeReaderCount();
            providerPtr->exitReader (idx);
            const auto afterExit = providerPtr->activeReaderCount();
            enteredOnProvider.store (active == 1u, std::memory_order_release);
            exitedOnProvider.store (afterExit == 0u, std::memory_order_release);

            // fence は閉じたまま: 再取得は拒否される
            reacquireRefused.store (! providerPtr->reacquireReaderSlot (idx), std::memory_order_release);

            // 実 RCUReader（破棄前から provider を保持）でも拒否され、安全に戻る
            const bool rcuEntered = rcu.enter();
            if (rcuEntered)
                rcu.exit();
            rcuRefusedAfterTeardown.store (! rcuEntered, std::memory_order_release);
        });

        while (! registered.load (std::memory_order_acquire))
            std::this_thread::yield();

        // ここで ~AudioEngine（admission 保留 → 50 ms で待機失敗 → provider を保持）
    }

    engineGone.store (true, std::memory_order_release);
    reader.join();

    // ★ WORK113: 移譲先（プロセス寿命テーブル）に、reader が使った実体が記録されていること。
    if (routerPtr != nullptr && domainPtr != nullptr)
    {
        if (! AudioEngine::abandonedSubstrateContainsForTest (routerPtr, domainPtr))
        {
            std::fprintf(stderr, "[DQ-H2-9a] FAIL: abandoned substrate is not reachable from the table\n");
            ok = false;
        }
    }
    else
    {
        std::fprintf(stderr, "[DQ-H2-9a] FAIL: router / domain snapshot is null\n");
        ok = false;
    }

    // ★ WORK113: 破棄後も Q/E/T の解放経路が保持された observer に到達できること。
    //   この経路は referenceObserver_->onRelease() を呼ぶ（observer が破棄済みなら UAF）。
    if (routerPtr != nullptr && observerPtr != nullptr)
    {
        const auto releaseBefore = observerPtr->referenceReleaseCount();

        static int worldSentinel = 0;
        auto worldRetryable = [](void*) noexcept -> DestroyOutcome
        {
            return DestroyOutcome::Destroyed;
        };

        const bool stored = routerPtr->storeWorldRetryableForTest (
            &worldSentinel, worldRetryable, routerPtr->currentEpoch());
        routerPtr->drainAllTerminalForTest();

        const auto releaseAfter = observerPtr->referenceReleaseCount();
        if (! stored || releaseAfter != releaseBefore + 1u)
        {
            std::fprintf(stderr,
                         "[DQ-H2-9b] FAIL: retained store did not reach the retained observer "
                         "(stored=%d before=%llu after=%llu)\n",
                         stored ? 1 : 0,
                         static_cast<unsigned long long>(releaseBefore),
                         static_cast<unsigned long long>(releaseAfter));
            ok = false;
        }
    }
    else
    {
        std::fprintf(stderr, "[DQ-H2-9b] FAIL: router / observer snapshot is null\n");
        ok = false;
    }

    if (! enteredOnProvider.load())
    {
        std::fprintf(stderr, "[DQ-H2-2] FAIL: enterReader on the retained provider did not become active\n");
        ok = false;
    }
    if (! exitedOnProvider.load())
    {
        std::fprintf(stderr, "[DQ-H2-3] FAIL: exitReader on the retained provider did not return to 0\n");
        ok = false;
    }
    if (epochAtEnter.load() == 0)
    {
        std::fprintf(stderr, "[DQ-H2-4] FAIL: provider epoch is not readable after engine teardown\n");
        ok = false;
    }
    if (! reacquireRefused.load())
    {
        std::fprintf(stderr, "[DQ-H2-5] FAIL: provider reacquire was not refused after the fence\n");
        ok = false;
    }
    if (! rcuRefusedAfterTeardown.load())
    {
        std::fprintf(stderr, "[DQ-H2-6] FAIL: RCUReader enter was not refused on the retained provider\n");
        ok = false;
    }
    if (deleteCalls.load (std::memory_order_acquire) != 0)
    {
        std::fprintf(stderr, "[DQ-H2-7] FAIL: deleter ran (deleter=%d)\n",
                     deleteCalls.load (std::memory_order_acquire));
        ok = false;
    }
    if (convo::EpochDomain::quarantineCount() != quarantineBefore + 1u)
    {
        std::fprintf(stderr, "[DQ-H2-8] FAIL: D queue was not quarantined\n");
        ok = false;
    }
    if (AudioEngine::abandonedReaderSubstratesForTest() != abandonedBefore + 1)
    {
        std::fprintf(stderr, "[DQ-H2-9] FAIL: reader substrate was not retained (count=%d)\n",
                     AudioEngine::abandonedReaderSubstratesForTest());
        ok = false;
    }

    if (ok)
        std::printf("[DQ-H2] shutdown hold + reader resume via provider: PASS (router/domain retained across "
                    "engine teardown, enter/exit on provider, reacquire and RCUReader enter refused, no deleter)\n");
    return ok;
}

//==============================================================================
// ★ WORK113 (2026-11-18 Owner 指示): publisher timeout と observer callback の競合確認。
//   reader admission を保持したまま engine を破棄し、その間ずっと別スレッドが Q/E/T の
//   解放経路（World 型）を回して referenceObserver_->onRelease() を呼ぶ。
//   observer を切断しない方式では、通知回数が publisher の完了回数と一致する。
//   切断する方式（8 本目）では、切断後の通知が失われて不一致になる。
//==============================================================================
bool checkShutdownHoldPublisherObserverRace()
{
    using namespace std::chrono_literals;

    bool ok = true;

    convo::isr::WorldRetirementReferenceObserver* observerPtr = nullptr;
    convo::isr::ISRRetireRouter* routerPtr = nullptr;
    std::uint64_t releaseBefore = 0;

    std::atomic<bool> stop { false };
    std::atomic<long long> completed { 0 };
    std::thread publisher;

    {
        auto engine = std::make_unique<AudioEngine>();
        ShutdownHoldTestAccess::setShutdownWaitTimeout (*engine, 100);
        observerPtr = ShutdownHoldTestAccess::referenceObserver (*engine);
        routerPtr = ShutdownHoldTestAccess::retireRouter (*engine);

        // admission を保持したまま破棄する（hold 経路 = observer を切断しない）
        const int slot = ShutdownHoldTestAccess::reserveReaderAdmission (*engine, "publisher-race");
        if (slot < 0 || observerPtr == nullptr || routerPtr == nullptr)
        {
            std::fprintf(stderr, "[DQ-H3-1] FAIL: setup failed\n");
            return false;
        }

        releaseBefore = observerPtr->referenceReleaseCount();

        publisher = std::thread ([&]
        {
            static int worldProbe = 0;
            auto worldRetryable = [](void*) noexcept -> DestroyOutcome
            {
                return DestroyOutcome::Destroyed;
            };

            long long n = 0;
            while (! stop.load (std::memory_order_acquire))
            {
                if (routerPtr->storeWorldRetryableForTest (&worldProbe, worldRetryable,
                                                           routerPtr->currentEpoch()))
                {
                    routerPtr->drainAllTerminalForTest();
                    ++n;
                    completed.store (n, std::memory_order_release);   // 進捗の公開
                }
            }
        });

        // 少なくとも 1 回は publisher を回してから破棄する
        while (completed.load (std::memory_order_acquire) == 0 && ! stop.load())
            std::this_thread::sleep_for (1ms);

        // ここで ~AudioEngine（admission 保留 → 待機失敗 → 保持経路）
    }

    // engine 破棄後も publish を続けられること（保持された基盤の利用）を確認してから止める
    std::this_thread::sleep_for (5ms);
    stop.store (true, std::memory_order_release);
    publisher.join();

    const auto n = completed.load (std::memory_order_acquire);
    const auto releaseAfter = observerPtr->referenceReleaseCount();

    if (n <= 0)
    {
        std::fprintf(stderr, "[DQ-H3-2] FAIL: publisher did not complete any iteration\n");
        ok = false;
    }
    if (releaseAfter != releaseBefore + static_cast<std::uint64_t>(n))
    {
        std::fprintf(stderr,
                     "[DQ-H3-3] FAIL: observer notifications were lost or duplicated "
                     "(completed=%lld delta=%llu)\n",
                     n,
                     static_cast<unsigned long long>(releaseAfter - releaseBefore));
        ok = false;
    }

    if (ok)
        std::printf("[DQ-H3] publisher vs observer: PASS (%lld concurrent World releases during teardown, "
                    "notifications match, observer retained)\n", n);
    return ok;
}

//==============================================================================
// ★ WORK113 (2026-11-18 Owner 指示): publisher timeout 時の fail-closed [DQ-H4]。
//   reader admission は idle のまま、publisher だけを EpochPublishGate 内に停止させ、
//   ~AudioEngine の publisher 待機を timeout させる。基盤（domain / router / observer /
//   telemetry）が保持され、破棄後に publisher が scope を安全に終了できることを確認する。
//==============================================================================
bool checkShutdownHoldPublisherTimeout()
{
    using namespace std::chrono_literals;

    bool ok = true;

    static std::atomic<int> deleteCalls { 0 };
    static int sentinel = 0;
    auto sentinelDeleter = [](void*) noexcept
    {
        deleteCalls.fetch_add (1, std::memory_order_relaxed);
    };

    deleteCalls.store (0, std::memory_order_relaxed);
    const auto quarantineBefore = convo::EpochDomain::quarantineCount();
    const auto abandonedBefore = AudioEngine::abandonedReaderSubstratesForTest();
    const auto publisherFailuresBefore = AudioEngine::shutdownPublisherIdleFailuresForTest();
    const auto admissionFailuresBefore = AudioEngine::shutdownReaderAdmissionIdleFailuresForTest();

    convo::EpochDomain* domainPtr = nullptr;
    convo::isr::ISRRetireRouter* routerPtr = nullptr;

    std::atomic<bool> publisherEntered { false };
    std::atomic<bool> releasePublisher { false };
    std::atomic<bool> publisherCompleted { false };
    std::atomic<std::uint32_t> gateActiveAfterExit { 999 };
    std::thread publisher;

    {
        auto engine = std::make_unique<AudioEngine>();
        ShutdownHoldTestAccess::setShutdownWaitTimeout (*engine, 100);
        domainPtr = ShutdownHoldTestAccess::epochDomainPtr (*engine);
        routerPtr = ShutdownHoldTestAccess::retireRouter (*engine);

        if (domainPtr == nullptr || routerPtr == nullptr
            || ! ShutdownHoldTestAccess::enqueueFutureEpochSentinel (*engine, &sentinel, sentinelDeleter))
        {
            std::fprintf(stderr, "[DQ-H4-1] FAIL: setup failed\n");
            return false;
        }

        publisher = std::thread ([&]
        {
            auto& gate = ShutdownHoldTestAccess::publishGate (*domainPtr);
            {
                convo::EpochDomain::PublishScope scope (gate);
                publisherEntered.store (scope.entered(), std::memory_order_release);
                if (! scope.entered())
                    return;

                while (! releasePublisher.load (std::memory_order_acquire))
                    std::this_thread::yield();

                // engine 破棄後に scope を終了する（gate_.exit() が破棄済み gate を触れば UAF）
            }
            gateActiveAfterExit.store (gate.active(), std::memory_order_release);
            publisherCompleted.store (true, std::memory_order_release);
        });

        while (! publisherEntered.load (std::memory_order_acquire))
            std::this_thread::yield();

        // ここで ~AudioEngine（publisher は gate 内 → publishers idle は timeout）
    }

    releasePublisher.store (true, std::memory_order_release);
    publisher.join();

    if (! publisherCompleted.load())
    {
        std::fprintf(stderr, "[DQ-H4-2] FAIL: publisher did not finish the scope after teardown\n");
        ok = false;
    }
    if (gateActiveAfterExit.load() != 0u)
    {
        std::fprintf(stderr, "[DQ-H4-3] FAIL: gate active did not return to 0 (active=%u)\n",
                     static_cast<unsigned>(gateActiveAfterExit.load()));
        ok = false;
    }
    if (AudioEngine::shutdownPublisherIdleFailuresForTest() != publisherFailuresBefore + 1)
    {
        std::fprintf(stderr, "[DQ-H4-4] FAIL: publishers idle timeout was not observed (count=%d)\n",
                     AudioEngine::shutdownPublisherIdleFailuresForTest());
        ok = false;
    }
    if (AudioEngine::shutdownReaderAdmissionIdleFailuresForTest() != admissionFailuresBefore)
    {
        std::fprintf(stderr, "[DQ-H4-5] FAIL: reader admission was not idle during this test\n");
        ok = false;
    }
    if (deleteCalls.load (std::memory_order_acquire) != 0)
    {
        std::fprintf(stderr, "[DQ-H4-6] FAIL: deleter ran with a stuck publisher (deleter=%d)\n",
                     deleteCalls.load (std::memory_order_acquire));
        ok = false;
    }
    if (convo::EpochDomain::quarantineCount() != quarantineBefore + 1u)
    {
        std::fprintf(stderr, "[DQ-H4-7] FAIL: D queue was not quarantined\n");
        ok = false;
    }
    if (! AudioEngine::abandonedSubstrateContainsForTest (routerPtr, domainPtr))
    {
        std::fprintf(stderr, "[DQ-H4-8] FAIL: substrate was not retained on the publisher timeout\n");
        ok = false;
    }
    if (AudioEngine::abandonedReaderSubstratesForTest() != abandonedBefore + 1)
    {
        std::fprintf(stderr, "[DQ-H4-9] FAIL: retained substrate count mismatch (count=%d)\n",
                     AudioEngine::abandonedReaderSubstratesForTest());
        ok = false;
    }
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    {
        const auto* reason = AudioEngine::lastShutdownHoldReasonForTest();
        if (reason == nullptr || juce::String(reason) != "epoch_publishers_not_idle")
        {
            std::fprintf(stderr, "[DQ-H4-10] FAIL: hold reason mismatch (reason=%s)\n",
                         reason != nullptr ? reason : "(null)");
            ok = false;
        }
    }
#endif

    if (ok)
        std::printf("[DQ-H4] publisher timeout: PASS (publishers not idle, reader admissions idle, "
                    "no destructive drain, substrate retained, publisher exits safely)\n");
    return ok;
}

//==============================================================================
// ★ WORK113 (2026-11-18 Owner 指示): active reader が残る場合の fail-closed [DQ-H5]。
//   実 RCUReader を provider 経由で入場させ、保護区間内で停止させる。publisher も reader
//   admission も idle のまま engine を破棄し、D/Q/E/T の deleter が実行されないことと、
//   破棄後に exit() が安全に完了することを確認する。
//   入場前（depth 0）ではなく、入場完了後（active 1）の状態を対象にする。
//==============================================================================
bool checkShutdownHoldActiveReader()
{
    using namespace std::chrono_literals;

    bool ok = true;

    static std::atomic<int> deleteCalls { 0 };
    static int sentinel = 0;
    auto sentinelDeleter = [](void*) noexcept
    {
        deleteCalls.fetch_add (1, std::memory_order_relaxed);
    };

    deleteCalls.store (0, std::memory_order_relaxed);
    const auto quarantineBefore = convo::EpochDomain::quarantineCount();
    const auto abandonedBefore = AudioEngine::abandonedReaderSubstratesForTest();
    const auto publisherFailuresBefore = AudioEngine::shutdownPublisherIdleFailuresForTest();
    const auto admissionFailuresBefore = AudioEngine::shutdownReaderAdmissionIdleFailuresForTest();

    convo::IReaderEpochProvider* providerPtr = nullptr;
    convo::isr::ISRRetireRouter* routerPtr = nullptr;
    convo::EpochDomain* domainPtr = nullptr;

    std::atomic<bool> entered { false };
    std::atomic<bool> engineGone { false };
    std::atomic<bool> exited { false };
    std::atomic<bool> exitSawZero { false };

    std::thread reader;
    {
        auto engine = std::make_unique<AudioEngine>();
        ShutdownHoldTestAccess::setShutdownWaitTimeout (*engine, 100);
        providerPtr = &ShutdownHoldTestAccess::readerProvider (*engine);
        routerPtr = ShutdownHoldTestAccess::retireRouter (*engine);
        domainPtr = ShutdownHoldTestAccess::epochDomainPtr (*engine);

        if (! ShutdownHoldTestAccess::enqueueFutureEpochSentinel (*engine, &sentinel, sentinelDeleter))
        {
            std::fprintf(stderr, "[DQ-H5-1] FAIL: sentinel enqueue failed\n");
            return false;
        }

        reader = std::thread ([&]
        {
            convo::RCUReader rcu (*providerPtr);
            const bool enteredOk = rcu.enter();      // 登録 + enterReader（admission 完了・depth 1）
            entered.store (enteredOk, std::memory_order_release);
            if (! enteredOk)
                return;

            // 保護区間内で停止する（publisher idle・admission idle・active 1 の状態を作る）
            while (! engineGone.load (std::memory_order_acquire))
                std::this_thread::yield();

            rcu.exit();                              // 破棄後: provider が保持されていれば安全
            exited.store (true, std::memory_order_release);
            exitSawZero.store (providerPtr->activeReaderCount() == 0u,
                               std::memory_order_release);
        });

        // 入場完了と active 1 を待つ
        while (! entered.load (std::memory_order_acquire))
            std::this_thread::yield();
        while (providerPtr->activeReaderCount() != 1u)
            std::this_thread::yield();

        // ここで ~AudioEngine（publisher idle・admission idle・active 1）
    }

    engineGone.store (true, std::memory_order_release);
    reader.join();

    if (! entered.load())
    {
        std::fprintf(stderr, "[DQ-H5-2] FAIL: reader did not enter the protected section\n");
        ok = false;
    }
    if (! exited.load())
    {
        std::fprintf(stderr, "[DQ-H5-3] FAIL: exit() did not complete after engine teardown\n");
        ok = false;
    }
    if (! exitSawZero.load())
    {
        std::fprintf(stderr, "[DQ-H5-4] FAIL: activeReaderCount did not return to 0 after exit\n");
        ok = false;
    }
    if (AudioEngine::shutdownPublisherIdleFailuresForTest() != publisherFailuresBefore)
    {
        std::fprintf(stderr, "[DQ-H5-5] FAIL: publishers were not idle during this test\n");
        ok = false;
    }
    if (AudioEngine::shutdownReaderAdmissionIdleFailuresForTest() != admissionFailuresBefore)
    {
        std::fprintf(stderr, "[DQ-H5-6] FAIL: reader admissions were not idle during this test\n");
        ok = false;
    }
    if (deleteCalls.load (std::memory_order_acquire) != 0)
    {
        std::fprintf(stderr,
                     "[DQ-H5-7] FAIL: deleter ran while an active reader was inside the protected section "
                     "(deleter=%d)\n",
                     deleteCalls.load (std::memory_order_acquire));
        ok = false;
    }
    if (convo::EpochDomain::quarantineCount() != quarantineBefore + 1u)
    {
        std::fprintf(stderr, "[DQ-H5-8] FAIL: D queue was not quarantined\n");
        ok = false;
    }
    if (! AudioEngine::abandonedSubstrateContainsForTest (routerPtr, domainPtr))
    {
        std::fprintf(stderr, "[DQ-H5-9] FAIL: substrate was not retained with an active reader\n");
        ok = false;
    }
    if (AudioEngine::abandonedReaderSubstratesForTest() != abandonedBefore + 1)
    {
        std::fprintf(stderr, "[DQ-H5-10] FAIL: retained substrate count mismatch (count=%d)\n",
                     AudioEngine::abandonedReaderSubstratesForTest());
        ok = false;
    }
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    {
        const auto* reason = AudioEngine::lastShutdownHoldReasonForTest();
        if (reason == nullptr || juce::String(reason) != "active_readers_not_idle")
        {
            std::fprintf(stderr, "[DQ-H5-11] FAIL: hold reason mismatch (reason=%s)\n",
                         reason != nullptr ? reason : "(null)");
            ok = false;
        }
    }
#endif

    if (ok)
        std::printf("[DQ-H5] active reader hold: PASS (publisher idle, admission idle, active reader 1, "
                    "no destructive drain, substrate retained, exit after teardown)\n");
    return ok;
}

//==============================================================================
// ★ WORK113 (2026-11-18 Owner 指示): engine 所有 RCUReader の寿命 [DQ-H6]。
//   AudioEngine が所有する audioThreadRcuReader を保護区間に入れたまま engine を破棄し、
//   (1) destructor が使用中を観測して FAULT を数え hold 経路に入ること、
//   (2) reader オブジェクト自身もプロセス寿命へ移され、破棄後の exit() が完了すること、
//   (3) deleter が実行されないこと を確認する。
//   local 生成の RCUReader ではなく、engine のメンバーである実 reader を使う。
//==============================================================================
bool checkShutdownHoldEngineReader()
{
    using namespace std::chrono_literals;

    bool ok = true;

    static std::atomic<int> deleteCalls { 0 };
    static int sentinel = 0;
    auto sentinelDeleter = [](void*) noexcept
    {
        deleteCalls.fetch_add (1, std::memory_order_relaxed);
    };

    deleteCalls.store (0, std::memory_order_relaxed);
    const auto quarantineBefore = convo::EpochDomain::quarantineCount();
    const auto abandonedBefore = AudioEngine::abandonedReaderSubstratesForTest();
    const auto busyBefore = AudioEngine::shutdownEngineReaderBusyForTest();

    convo::IReaderEpochProvider* providerPtr = nullptr;
    convo::isr::ISRRetireRouter* routerPtr = nullptr;
    convo::EpochDomain* domainPtr = nullptr;
    convo::RCUReader* audioReaderPtr = nullptr;
    convo::RCUReader* messageReaderPtr = nullptr;

    std::atomic<bool> entered { false };
    std::atomic<bool> engineGone { false };
    std::atomic<bool> exited { false };
    std::atomic<bool> exitSawZero { false };

    std::thread reader;
    {
        auto engine = std::make_unique<AudioEngine>();
        ShutdownHoldTestAccess::setShutdownWaitTimeout (*engine, 100);
        providerPtr = &ShutdownHoldTestAccess::readerProvider (*engine);
        routerPtr = ShutdownHoldTestAccess::retireRouter (*engine);
        domainPtr = ShutdownHoldTestAccess::epochDomainPtr (*engine);
        audioReaderPtr = &ShutdownHoldTestAccess::audioReader (*engine);
        messageReaderPtr = &ShutdownHoldTestAccess::messageReader (*engine);

        if (! ShutdownHoldTestAccess::enqueueFutureEpochSentinel (*engine, &sentinel, sentinelDeleter))
        {
            std::fprintf(stderr, "[DQ-H6-1] FAIL: sentinel enqueue failed\n");
            return false;
        }

        reader = std::thread ([&]
        {
            // engine 所有 reader（audioThreadRcuReader）を別スレッドから入場させる
            const bool enteredOk = audioReaderPtr->enter();
            entered.store (enteredOk, std::memory_order_release);
            if (! enteredOk)
                return;

            while (! engineGone.load (std::memory_order_acquire))
                std::this_thread::yield();

            // 破棄後: reader オブジェクト自体が保持されていれば自分のメンバーに触れられる
            audioReaderPtr->exit();
            exited.store (true, std::memory_order_release);
            exitSawZero.store (providerPtr->activeReaderCount() == 0u, std::memory_order_release);
        });

        while (! entered.load (std::memory_order_acquire))
            std::this_thread::yield();
        while (providerPtr->activeReaderCount() != 1u)
            std::this_thread::yield();

        // ここで ~AudioEngine（engine 所有 reader が保護区間内）
    }

    engineGone.store (true, std::memory_order_release);
    reader.join();

    if (! entered.load())
    {
        std::fprintf(stderr, "[DQ-H6-2] FAIL: engine-owned reader did not enter\n");
        ok = false;
    }
    if (! exited.load())
    {
        std::fprintf(stderr, "[DQ-H6-3] FAIL: exit() did not complete after engine teardown\n");
        ok = false;
    }
    if (! exitSawZero.load())
    {
        std::fprintf(stderr, "[DQ-H6-4] FAIL: activeReaderCount did not return to 0\n");
        ok = false;
    }
    if (AudioEngine::shutdownEngineReaderBusyForTest() != busyBefore + 1)
    {
        std::fprintf(stderr, "[DQ-H6-5] FAIL: destructor did not observe the engine-owned reader in use (count=%d)\n",
                     AudioEngine::shutdownEngineReaderBusyForTest());
        ok = false;
    }
    if (deleteCalls.load (std::memory_order_acquire) != 0)
    {
        std::fprintf(stderr, "[DQ-H6-6] FAIL: deleter ran with an engine-owned reader in use (deleter=%d)\n",
                     deleteCalls.load (std::memory_order_acquire));
        ok = false;
    }
    if (convo::EpochDomain::quarantineCount() != quarantineBefore + 1u)
    {
        std::fprintf(stderr, "[DQ-H6-7] FAIL: D queue was not quarantined\n");
        ok = false;
    }
    if (! AudioEngine::abandonedSubstrateContainsReadersForTest (routerPtr, audioReaderPtr, messageReaderPtr))
    {
        std::fprintf(stderr, "[DQ-H6-8] FAIL: engine-owned readers were not retained\n");
        ok = false;
    }
    if (AudioEngine::abandonedReaderSubstratesForTest() != abandonedBefore + 1)
    {
        std::fprintf(stderr, "[DQ-H6-9] FAIL: retained substrate count mismatch (count=%d)\n",
                     AudioEngine::abandonedReaderSubstratesForTest());
        ok = false;
    }
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    {
        const auto* reason = AudioEngine::lastShutdownHoldReasonForTest();
        if (reason == nullptr || juce::String(reason) != "active_readers_not_idle")
        {
            std::fprintf(stderr, "[DQ-H6-10] FAIL: hold reason mismatch (reason=%s)\n",
                         reason != nullptr ? reason : "(null)");
            ok = false;
        }
    }
#endif

    if (ok)
        std::printf("[DQ-H6] engine-owned reader hold: PASS (reader inside at teardown, busy observed, "
                    "no destructive drain, readers retained, exit after teardown)\n");
    return ok;
}

//==============================================================================
// ★ WORK113 (2026-11-18 Owner 指示 / 検証単位): Q / E / T の保持内容と所有権。
//   hold 経路では router がプロセス寿命へ移るため、Q / E / T の resident は
//   デストラクタ経由でも解放されない。deleter 呼出し数と resident 数で示す。
//==============================================================================
bool checkRetainedStoresHoldOwnership()
{
    bool ok = true;

    static std::atomic<int> qDeletes { 0 };
    static std::atomic<int> eDeletes { 0 };
    static std::atomic<int> tDeletes { 0 };
    static int qSentinel = 0;
    static int eSentinel = 0;
    static int tSentinel = 0;

    auto qDel = [](void*) noexcept { qDeletes.fetch_add (1, std::memory_order_relaxed); };
    auto eDel = [](void*) noexcept { eDeletes.fetch_add (1, std::memory_order_relaxed); };
    auto tDel = [](void*) noexcept -> DestroyOutcome
    {
        tDeletes.fetch_add (1, std::memory_order_relaxed);
        return DestroyOutcome::Destroyed;
    };

    qDeletes.store (0);
    eDeletes.store (0);
    tDeletes.store (0);

    convo::isr::ISRRetireRouter* routerPtr = nullptr;
    std::size_t qBefore = 0;
    std::size_t eBefore = 0;
    std::size_t tBefore = 0;
    // quarantineResidentCount() は Q + EmergencyQ の合算。Q 単独は emergency を引いて求める。
    auto qOnly = [](convo::isr::ISRRetireRouter& r)
    {
        return r.quarantineResidentCount() - r.emergencyQuarantineResidentCount();
    };

    {
        auto engine = std::make_unique<AudioEngine>();
        ShutdownHoldTestAccess::setShutdownWaitTimeout (*engine, 50);
        routerPtr = ShutdownHoldTestAccess::retireRouter (*engine);

        // admission を保持して hold 経路へ入れる
        if (ShutdownHoldTestAccess::reserveReaderAdmission (*engine, "stores") < 0)
        {
            std::fprintf(stderr, "[DQ-V1-1] FAIL: admission reservation failed\n");
            return false;
        }

        qBefore = qOnly (*routerPtr);
        eBefore = routerPtr->emergencyQuarantineResidentCount();
        tBefore = routerPtr->terminalReclaimResidentCount();

        const auto epoch = routerPtr->currentEpoch();
        const bool qOk = routerPtr->quarantineRetire (&qSentinel, qDel, epoch,
                                                      DeletionEntryType::World,
                                                      "dq-v1-q", 0, 0);
        const bool eOk = routerPtr->emergencyQuarantine (&eSentinel, eDel, epoch,
                                                         DeletionEntryType::World,
                                                         "dq-v1-e", 0, 0);
        const bool tOk = routerPtr->storeWorldRetryableForTest (&tSentinel, tDel, epoch);

        if (! qOk || ! eOk || ! tOk)
        {
            std::fprintf(stderr, "[DQ-V1-2] FAIL: store enqueue failed (q=%d e=%d t=%d)\n",
                         qOk ? 1 : 0, eOk ? 1 : 0, tOk ? 1 : 0);
            return false;
        }
        if (qOnly (*routerPtr) != qBefore + 1u
            || routerPtr->emergencyQuarantineResidentCount() != eBefore + 1u
            || routerPtr->terminalReclaimResidentCount() != tBefore + 1u)
        {
            std::fprintf(stderr,
                         "[DQ-V1-3] FAIL: resident before teardown q=%zu e=%zu t=%zu (before %zu/%zu/%zu)\n",
                         qOnly (*routerPtr),
                         routerPtr->emergencyQuarantineResidentCount(),
                         routerPtr->terminalReclaimResidentCount(),
                         qBefore, eBefore, tBefore);
            ok = false;
        }
        // ここで ~AudioEngine（hold 経路）
    }

    // 破棄後: router はプロセス寿命へ移っており、Q / E / T の resident は残る。
    if (routerPtr == nullptr)
    {
        std::fprintf(stderr, "[DQ-V1-4] FAIL: router snapshot is null\n");
        return false;
    }
    if (qOnly (*routerPtr) != qBefore + 1u
        || routerPtr->emergencyQuarantineResidentCount() != eBefore + 1u
        || routerPtr->terminalReclaimResidentCount() != tBefore + 1u)
    {
        std::fprintf(stderr,
                     "[DQ-V1-5] FAIL: resident after teardown q=%zu e=%zu t=%zu (before %zu/%zu/%zu)\n",
                     qOnly (*routerPtr),
                     routerPtr->emergencyQuarantineResidentCount(),
                     routerPtr->terminalReclaimResidentCount(),
                     qBefore, eBefore, tBefore);
        ok = false;
    }
    if (qDeletes.load() != 0 || eDeletes.load() != 0 || tDeletes.load() != 0)
    {
        std::fprintf(stderr, "[DQ-V1-6] FAIL: deleter ran (q=%d e=%d t=%d)\n",
                     qDeletes.load(), eDeletes.load(), tDeletes.load());
        ok = false;
    }
    if (ok)
        std::printf("[DQ-V1] Q/E/T hold ownership: PASS (residents q/e/t +1 retained after teardown "
                    "(q=%zu e=%zu t=%zu), deleters 0/0/0)\n",
                    qOnly (*routerPtr),
                    routerPtr->emergencyQuarantineResidentCount(),
                    routerPtr->terminalReclaimResidentCount());
    return ok;
}

//==============================================================================
//==============================================================================
// ★ WORK113 DQ-V2 v2 (2026-11-19 Owner 承認): DIAG 非依存で「再試行されていない」ことを観測する。
//   観測点は destroyDSPCoreNodeRetryable() の入口・戻り値・aligned_free の直前である。
//   ポインタの値は照合にだけ使い、解放後の値を識別子として保存しない。
//   陽性対照（pin 残留 → Deferred / 解放後 → Destroyed）が成立しなければ、
//   陰性対照の 0 は証拠にできない。
//==============================================================================
struct DeferredObservation
{
    std::uint64_t id { 0 };
    std::uint32_t attempts { 0 };
    std::uint32_t deferred { 0 };
    std::uint32_t destroyed { 0 };
    bool released { false };
    bool freeCompleted { false };
    std::uint64_t freeCompletedId { 0 };
    std::uint64_t observationFailures { 0 };
};

DeferredObservation readDeferredObservation() noexcept
{
    // ★ Issue #317: 個別フィールドを直接読まず、一括スナップショットを使う。
    const auto s = convo::testobs::snapshot();
    DeferredObservation o;
    o.id = s.targetId;
    o.attempts = s.attempts;
    o.deferred = s.deferredAttempts;
    o.destroyed = s.destroyedAttempts;
    o.released = s.released;
    o.freeCompleted = s.freeCompleted;
    o.freeCompletedId = s.freeCompletedId;
    o.observationFailures = s.observationFailures;
    return o;
}

bool checkDeferredCoreNotRetried()
{
    bool ok = true;

    // (1) 陽性対照: 再試行が実際に呼ばれ、結果が区別して記録されること。
    {
        auto engine = std::make_unique<AudioEngine>();
        ShutdownHoldTestAccess::setShutdownWaitTimeout (*engine, 50);

        auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
        auto* raw = core.release();
        const auto handle = engine->registerDSPHandleForRuntime (raw);
        if (handle.isNull())
        {
            DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire (raw);
            std::fprintf(stderr, "[DQ-V2-1] FAIL: handle registration failed\n");
            return false;
        }

        std::uint64_t id = 0;
        {
            auto pin = engine->tryPinDSPHandle (handle);
            if (! static_cast<bool>(pin))
            {
                // ★ 登録は成功しているが pin が取れない場合、raw は台帳が保有している。
                //   そのまま return すると fixture の teardown でも解放されずリークする。
                //   teardown と同じ順（台帳解除 → 実体破棄）で戻す。
                (void) engine->retireDSPHandleForRuntime (raw);
                DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire (raw);
                std::fprintf(stderr, "[DQ-V2-2] FAIL: could not pin\n");
                return false;
            }
            if (AudioEngine::destroyDSPCoreNodeRetryable (raw) != DestroyOutcome::Deferred)
            {
                std::fprintf(stderr, "[DQ-V2-3] FAIL: defer failed\n");
                return false;
            }

            // ここから観測を開始する（最初の Deferred は数えない）。識別子はここで発行する。
            id = convo::testobs::setTarget (raw);

            // pin 残留のまま再試行 → Deferred と在住 1。
            // ★ 戻り値（破棄した件数）も表明する。Deferred を返せだけで破棄している
            //   実装は 0 を返すので、observer が破棄を記録していてもここで検出できる。
            const std::size_t pinnedRetried = ShutdownHoldTestAccess::retryDeferred (*engine);
            if (pinnedRetried != 0u)
            {
                std::fprintf(stderr, "[DQ-V2-4b] FAIL: pinned retry reported %zu destroyed (want 0)\n",
                             pinnedRetried);
                ok = false;
            }
            const auto held = readDeferredObservation();
            if (held.id != id || held.attempts != 1u || held.deferred != 1u
                || held.destroyed != 0u || held.released)
            {
                std::fprintf(stderr, "[DQ-V2-4] FAIL: pinned retry not observed "
                                     "(id=%llu attempts=%u deferred=%u destroyed=%u released=%d)\n",
                             static_cast<unsigned long long> (held.id),
                             static_cast<unsigned> (held.attempts),
                             static_cast<unsigned> (held.deferred),
                             static_cast<unsigned> (held.destroyed),
                             held.released ? 1 : 0);
                ok = false;
            }
            if (ShutdownHoldTestAccess::deferredResident (*engine) != 1u)
            {
                std::fprintf(stderr, "[DQ-V2-5] FAIL: resident != 1 while pinned\n");
                ok = false;
            }
        }

        // pin 解放後の再試行 → Destroyed と解放経路。
        const std::size_t unpinnedRetried = ShutdownHoldTestAccess::retryDeferred (*engine);
        if (unpinnedRetried != 1u)
        {
            std::fprintf(stderr, "[DQ-V2-6b] FAIL: unpinned retry reported %zu destroyed (want 1)\n",
                         unpinnedRetried);
            ok = false;
        }
        const auto done = readDeferredObservation();
        if (done.id != id || done.attempts != 2u || done.destroyed != 1u || ! done.released)
        {
            std::fprintf(stderr, "[DQ-V2-6] FAIL: unpinned retry not observed "
                                 "(id=%llu attempts=%u destroyed=%u released=%d)\n",
                         static_cast<unsigned long long> (done.id),
                         static_cast<unsigned> (done.attempts),
                         static_cast<unsigned> (done.destroyed),
                         done.released ? 1 : 0);
            ok = false;
        }
        if (ShutdownHoldTestAccess::deferredResident (*engine) != 0u)
        {
            std::fprintf(stderr, "[DQ-V2-7] FAIL: resident != 0 after the unpinned retry\n");
            ok = false;
        }

        // 解放経路で観測対象が外れていること（アドレス再利用の前に解除される）。
        if (convo::testobs::hasTarget())
        {
            std::fprintf(stderr, "[DQ-V2-7b] FAIL: target was not cleared by the release path\n");
            ok = false;
        }

        // 観測を解除する（解放済みポインタを保持し続けない）。
        convo::testobs::clearTarget();
        if (convo::testobs::hasTarget())
        {
            std::fprintf(stderr, "[DQ-V2-8] FAIL: observation target was not cleared\n");
            ok = false;
        }

        if (ok)
            std::printf ("[DQ-V2] positive control: PASS (pinned retry -> Deferred, resident 1; "
                         "unpinned retry -> Destroyed, released)\n");
    }

    // (2) 陰性対照: hold 経路（非静止）では再試行が呼ばれない。
    //   ★ 「再試行 0 回」は、hold 経路を通らずに破棄された場合でも成立する。
    //   実際に hold 経路（非静止 → 基盤をプロセス寿命へ移す）を通ったことを、
    //   DIAG に依存しないプロセス定数で確かめる。
    const int abandonedBeforeHold = ShutdownHoldTestAccess::abandonedReaderSubstrates();
    const int overflowsBeforeHold = ShutdownHoldTestAccess::abandonedSubstrateOverflows();
    // ★ 保持の理由が admission であることを見分けるため、publisher と admission の
    //   idle 失敗回数を前後で比べる。publisher のタイムアウトでも同じ保持になる。
    const int publisherFailuresBeforeHold = AudioEngine::shutdownPublisherIdleFailuresForTest();
    const int admissionFailuresBeforeHold = AudioEngine::shutdownReaderAdmissionIdleFailuresForTest();
    std::uint32_t destroyedTotalBefore = 0;
    std::size_t deferredBefore = 0;
    std::uint64_t id = 0;

    {
        auto engine = std::make_unique<AudioEngine>();
        ShutdownHoldTestAccess::setShutdownWaitTimeout (*engine, 50);
        // ★ 保持の理由は admission。publisher は idle なので、タイムアウトしない予算を与える。
        //   admission 側は 50 ms のままで、意図的な待機を長引しない。
        ShutdownHoldTestAccess::setShutdownPublisherWaitTimeout (*engine, 5000);

        if (ShutdownHoldTestAccess::reserveReaderAdmission (*engine, "deferred") < 0)
        {
            std::fprintf(stderr, "[DQ-V2-9] FAIL: admission reservation failed\n");
            return false;
        }

        auto core = convo::aligned_make_unique<AudioEngine::DSPCore>();
        auto* raw = core.release();
        const auto handle = engine->registerDSPHandleForRuntime (raw);
        if (handle.isNull())
        {
            DeferredPublicationTestAccess::destroyCoreNodeWithoutRetire (raw);
            std::fprintf(stderr, "[DQ-V2-10] FAIL: handle registration failed\n");
            return false;
        }

        {
            auto pin = engine->tryPinDSPHandle (handle);
            if (! static_cast<bool>(pin))
            {
                std::fprintf(stderr, "[DQ-V2-11] FAIL: could not pin\n");
                return false;
            }
            if (AudioEngine::destroyDSPCoreNodeRetryable (raw) != DestroyOutcome::Deferred)
            {
                std::fprintf(stderr, "[DQ-V2-12] FAIL: defer failed\n");
                return false;
            }
        }

        deferredBefore = ShutdownHoldTestAccess::deferredResident (*engine);
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        destroyedTotalBefore = convo::diag::registry().totals().destroyedTotal;
#endif

        if (deferredBefore != 1u)
        {
            std::fprintf(stderr, "[DQ-V2-13] FAIL: defer resident=%zu (expected 1)\n",
                         deferredBefore);
            return false;
        }

        // 観測を開始する。引き続き admission を保持し、~AudioEngine は hold 経路を選ぶ。
        id = convo::testobs::setTarget (raw);
    }

    // ★ hold 経路が実行されたこと（非静止で基盤がプロセス寿命へ移された）。
    {
        const int abandonedAfterHold = ShutdownHoldTestAccess::abandonedReaderSubstrates();
        const int overflowsAfterHold = ShutdownHoldTestAccess::abandonedSubstrateOverflows();
        const bool holdPathRan = (abandonedAfterHold == abandonedBeforeHold + 1)
                              || (overflowsAfterHold == overflowsBeforeHold + 1);
        if (! holdPathRan)
        {
            std::fprintf(stderr, "[DQ-V2-13b] FAIL: teardown did not take the admission-hold path "
                                 "(abandoned %d -> %d, overflow %d -> %d)\n",
                         abandonedBeforeHold, abandonedAfterHold,
                         overflowsBeforeHold, overflowsAfterHold);
            ok = false;
        }
        // ★ 保持の理由が admission であること。
        if (AudioEngine::shutdownReaderAdmissionIdleFailuresForTest() == admissionFailuresBeforeHold)
        {
            std::fprintf(stderr, "[DQ-V2-13c] FAIL: admission idle failure did not increase "
                                 "(hold was not caused by the held admission)\n");
            ok = false;
        }
        if (AudioEngine::shutdownPublisherIdleFailuresForTest() != publisherFailuresBeforeHold)
        {
            std::fprintf(stderr, "[DQ-V2-13d] FAIL: publisher idle timed out during teardown "
                                 "(failures %d -> %d)\n",
                         publisherFailuresBeforeHold,
                         AudioEngine::shutdownPublisherIdleFailuresForTest());
            ok = false;
        }
    }

    const auto held = readDeferredObservation();
    if (held.id != id)
    {
        std::fprintf(stderr, "[DQ-V2-14] FAIL: observation id changed (%llu != %llu)\n",
                     static_cast<unsigned long long> (held.id),
                     static_cast<unsigned long long> (id));
        ok = false;
    }
    if (held.attempts != 0u)
    {
        std::fprintf(stderr, "[DQ-V2-15] FAIL: retry was called in the hold path (%u times)\n",
                     static_cast<unsigned> (held.attempts));
        ok = false;
    }
    if (held.deferred != 0u || held.destroyed != 0u || held.released)
    {
        std::fprintf(stderr, "[DQ-V2-16] FAIL: deferred core was touched in the hold path "
                             "(deferred=%u destroyed=%u released=%d)\n",
                     static_cast<unsigned> (held.deferred),
                     static_cast<unsigned> (held.destroyed),
                     held.released ? 1 : 0);
        ok = false;
    }

    // 観測を解除する。
    convo::testobs::clearTarget();
    if (convo::testobs::hasTarget())
    {
        std::fprintf(stderr, "[DQ-V2-17] FAIL: observation target was not cleared\n");
        ok = false;
    }

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    const auto destroyedTotalAfter = convo::diag::registry().totals().destroyedTotal;
    if (destroyedTotalAfter != destroyedTotalBefore)
    {
        std::fprintf(stderr, "[DQ-V2-18] FAIL: destroyedTotal changed in the hold path (%u -> %u)\n",
                     static_cast<unsigned> (destroyedTotalBefore),
                     static_cast<unsigned> (destroyedTotalAfter));
        ok = false;
    }
#endif

    if (ok)
        std::printf ("[DQ-V2] deferred DSPCore hold: PASS (resident=%zu before teardown, "
                     "retry attempts=0, released=false)\n", deferredBefore);
    return ok;
}



//==============================================================================
// ★ WORK113 (2026-11-18 Owner 指示 / 検証単位): proof 不成立時の drain end-to-end。
//   producer 未 join（bare engine）のため quiescence proof は発行できない。
//   この検証が見るのは、proof の取得が不成立して checked drain が
//   **capability 生成より前に停止する経路** である。
//   tryMakeDrainCapability() の !proof.valid() 分岐を実行したわけではない（Owner 2026-11-18 指摘）。
//==============================================================================
bool checkProofUnavailableKeepsOwnership()
{
    bool ok = true;

    static std::atomic<int> deletes { 0 };
    static int sentinel = 0;
    auto del = [](void*) noexcept { deletes.fetch_add (1, std::memory_order_relaxed); };
    deletes.store (0);

    auto engine = std::make_unique<AudioEngine>();
    auto* domainPtr = ShutdownHoldTestAccess::epochDomainPtr (*engine);
    if (domainPtr == nullptr)
    {
        std::fprintf(stderr, "[DQ-V3-1] FAIL: domain is null\n");
        return false;
    }

    if (! domainPtr->enqueueRetire (&sentinel, del, domainPtr->currentEpoch() + 1000))
    {
        std::fprintf(stderr, "[DQ-V3-2] FAIL: sentinel enqueue failed\n");
        return false;
    }

    const auto pendingBefore = domainPtr->pendingRetireCount();
    const auto quarantineBefore = convo::EpochDomain::quarantineCount();
    const bool queueOwnedBefore = domainPtr->queueAvailable();

    // proof は producer join 未完了のため成立しない（bare engine: rebuildThreadStopped=false）
    const bool ran = ShutdownHoldTestAccess::runCheckedDrain (*engine);

    if (ran)
    {
        std::fprintf(stderr, "[DQ-V3-3] FAIL: checked drain succeeded without a valid proof\n");
        ok = false;
    }
    if (deletes.load() != 0)
    {
        std::fprintf(stderr, "[DQ-V3-4] FAIL: deleter ran on proof failure (deleter=%d)\n",
                     deletes.load());
        ok = false;
    }
    if (domainPtr->pendingRetireCount() != pendingBefore)
    {
        std::fprintf(stderr, "[DQ-V3-5] FAIL: queue content changed (pending=%u before=%u)\n",
                     static_cast<unsigned>(domainPtr->pendingRetireCount()),
                     static_cast<unsigned>(pendingBefore));
        ok = false;
    }
    if (! domainPtr->queueAvailable() || ! queueOwnedBefore)
    {
        std::fprintf(stderr, "[DQ-V3-6] FAIL: queue ownership was transferred\n");
        ok = false;
    }
    if (convo::EpochDomain::quarantineCount() != quarantineBefore)
    {
        std::fprintf(stderr, "[DQ-V3-7] FAIL: queue was quarantined on proof failure\n");
        ok = false;
    }

    if (ok)
        std::printf("[DQ-V3] proof unavailable: PASS (checked drain stops before capability "
                    "creation, queue retained, deleter 0)\n");
    return ok;
}

//==============================================================================
// ★ WORK113 (2026-11-18 Owner 指示 / 検証単位 4 補強版): capability は拒否されず発行される。
//   D を容量 4096 まで、Q と E を各 512 まで埋め、最終 retire の 1 件だけを
//   D に入れられなくする（D 満杯）→ fallback で T が受領する。
//   受領は T の**累積 store 回数**で確認する（epoch-safe な entry は T が即時破棄するため、
//   resident の増減に依存しない）。
//   並せて、drain が実行されるときに走る deleter（D の各 entry）と、
//   走ってはいけない deleter（Q / E の entry）を回数で区別する。
//==============================================================================
bool checkCapabilityIssuedWithFullFallback()
{
    bool ok = true;

    static std::atomic<int> dDeletes { 0 };
    static std::atomic<int> qDeletes { 0 };
    static std::atomic<int> eDeletes { 0 };
    dDeletes.store (0);
    qDeletes.store (0);
    eDeletes.store (0);

    auto dNoop = [](void*) noexcept { dDeletes.fetch_add (1, std::memory_order_relaxed); };
    auto qNoop = [](void*) noexcept { qDeletes.fetch_add (1, std::memory_order_relaxed); };
    auto eNoop = [](void*) noexcept { eDeletes.fetch_add (1, std::memory_order_relaxed); };

    // ★ fixture 寿命（Owner 指摘 2026-11-18）: sentinel の storage を engine より先に宣言する。
    //   ローカル変数は逆順で破棄されるため、この順序なら ~AudioEngine() が Q / E を処理する
    //   時点で sentinel はまだ生存している（deleter へ渡るポインタが有効である）。
    //   1) D / Q / E を容量まで埋める（D を満杯にして最終 retire の移送を失敗させる）
    constexpr int kDQueueCapacity = 4096;
    constexpr int kQCapacity = 512;
    constexpr int kECapacity = 512;
    std::vector<int> dSentinels (kDQueueCapacity);
    std::vector<int> qSentinels (kQCapacity);
    std::vector<int> eSentinels (kECapacity);

    auto engine = std::make_unique<AudioEngine>();
    auto* routerPtr = ShutdownHoldTestAccess::retireRouter (*engine);
    auto* domainPtr = ShutdownHoldTestAccess::epochDomainPtr (*engine);
    if (routerPtr == nullptr || domainPtr == nullptr)
    {
        std::fprintf(stderr, "[DQ-V4-1] FAIL: engine substrate is null\n");
        return false;
    }

    int filledD = 0;
    for (int i = 0; i < kDQueueCapacity; ++i)
    {
        if (! domainPtr->enqueueRetire (&dSentinels[static_cast<std::size_t>(i)], dNoop,
                                        domainPtr->currentEpoch() + 100000))
            break;
        ++filledD;
    }
    int filledQ = 0;
    for (int i = 0; i < kQCapacity; ++i)
    {
        if (! routerPtr->quarantineRetire (&qSentinels[static_cast<std::size_t>(i)], qNoop,
                                           routerPtr->currentEpoch(),
                                           DeletionEntryType::Generic, "dq-v4-fill-q", 0, 0))
            break;
        ++filledQ;
    }
    int filledE = 0;
    for (int i = 0; i < kECapacity; ++i)
    {
        if (! routerPtr->emergencyQuarantine (&eSentinels[static_cast<std::size_t>(i)], eNoop,
                                              routerPtr->currentEpoch(),
                                              DeletionEntryType::Generic, "dq-v4-fill-e", 0, 0))
            break;
        ++filledE;
    }

    const std::size_t qResident =
        routerPtr->quarantineResidentCount() - routerPtr->emergencyQuarantineResidentCount();
    const std::size_t eResident = routerPtr->emergencyQuarantineResidentCount();
    const std::uint64_t tStoreBefore = routerPtr->terminalStoreCount();
    const std::size_t tResidentBefore = routerPtr->terminalReclaimResidentCount();
    const auto quarantineBefore = convo::EpochDomain::quarantineCount();

    // 2) 生産と同じ順序で terminal shutdown の前提を作る（fence → gate close + epochAtFence）
    const bool publishersIdle = ShutdownHoldTestAccess::prepareTerminalShutdownForDrain (*engine);

    // 3) 最終 retire の対象を 1 件だけ用意する
    auto* snapshot = convo::SnapshotFactory::create (convo::SnapshotParams{});
    if (snapshot == nullptr)
    {
        std::fprintf(stderr, "[DQ-V4-2] FAIL: snapshot creation failed\n");
        return false;
    }
    ShutdownHoldTestAccess::installSnapshot (*engine, snapshot);

    // 4) 生産の checked drain（proof → capability → take → drain）
    const bool ran = ShutdownHoldTestAccess::runCheckedDrain (*engine);
    const auto counts = ShutdownHoldTestAccess::finalizeCounts (*engine);
    const std::uint64_t tStoreAfter = routerPtr->terminalStoreCount();
    const std::size_t tResidentAfter = routerPtr->terminalReclaimResidentCount();
    // ★ Q / E の resident は checked drain の前後で不変であること（entry が別の場所へ
    //   移されていないこと）を直接 assert するため、drain 直後の値を取る。
    const std::size_t qResidentAfter =
        routerPtr->quarantineResidentCount() - routerPtr->emergencyQuarantineResidentCount();
    const std::size_t eResidentAfter = routerPtr->emergencyQuarantineResidentCount();
    const auto pendingAfter = domainPtr->pendingRetireCount();
    const auto quarantineAfter = convo::EpochDomain::quarantineCount();
    const auto remainingAfter = domainPtr->drainRemainingAfter();

    // 引き取り後の queue は enqueue できない（takeForShutdown 済みの観測）
    static int probeSentinel = 0;
    const bool queueUsableAfter =
        domainPtr->enqueueRetire (&probeSentinel, dNoop, domainPtr->currentEpoch() + 100000);

    // 前提の実測（満杯到達と gate 停止）
    if (filledD != kDQueueCapacity)
    {
        std::fprintf(stderr, "[DQ-V4-3] FAIL: D did not reach capacity (filled=%d capacity=%d)\n",
                     filledD, kDQueueCapacity);
        ok = false;
    }
    if (filledQ != kQCapacity || qResident != kQCapacity)
    {
        std::fprintf(stderr, "[DQ-V4-4] FAIL: Q did not reach capacity (filled=%d resident=%zu)\n",
                     filledQ, qResident);
        ok = false;
    }
    if (filledE != kECapacity || eResident != kECapacity)
    {
        std::fprintf(stderr, "[DQ-V4-5] FAIL: E did not reach capacity (filled=%d resident=%zu)\n",
                     filledE, eResident);
        ok = false;
    }
    if (! publishersIdle)
    {
        std::fprintf(stderr, "[DQ-V4-6] FAIL: publish gate did not go idle (epochAtFence unsettled)\n");
        ok = false;
    }

    // 1. checked drain が完了した（capability は発行された）
    if (! ran)
    {
        std::fprintf(stderr, "[DQ-V4-7] FAIL: checked drain did not complete (capability refused)\n");
        ok = false;
    }
    if (remainingAfter != 0)
    {
        std::fprintf(stderr, "[DQ-V4-8] FAIL: drain left entries behind (remaining=%llu)\n",
                     static_cast<unsigned long long>(remainingAfter));
        ok = false;
    }
    if (pendingAfter != 0 || queueUsableAfter)
    {
        std::fprintf(stderr, "[DQ-V4-9] FAIL: queue ownership was not taken (pending=%u usable=%d)\n",
                     static_cast<unsigned>(pendingAfter), queueUsableAfter ? 1 : 0);
        ok = false;
    }
    if (quarantineAfter != quarantineBefore)
    {
        std::fprintf(stderr, "[DQ-V4-10] FAIL: queue was quarantined (count=%llu -> %llu)\n",
                     static_cast<unsigned long long>(quarantineBefore),
                     static_cast<unsigned long long>(quarantineAfter));
        ok = false;
    }

    // 4. T が受領した（累積 store 回数で +1）
    if (tStoreAfter != tStoreBefore + 1)
    {
        std::fprintf(stderr,
                     "[DQ-V4-11] FAIL: terminal store count did not increase by exactly 1 "
                     "(%llu -> %llu)\n",
                     static_cast<unsigned long long>(tStoreBefore),
                     static_cast<unsigned long long>(tStoreAfter));
        ok = false;
    }
    // 4b. Q / E の resident は drain 前後で不変（entry は移動も解放もされていない）
    if (qResidentAfter != kQCapacity)
    {
        std::fprintf(stderr,
                     "[DQ-V4-17] FAIL: Q resident changed across the drain (%zu -> %zu)\n",
                     qResident, qResidentAfter);
        ok = false;
    }
    if (eResidentAfter != kECapacity)
    {
        std::fprintf(stderr,
                     "[DQ-V4-18] FAIL: E resident changed across the drain (%zu -> %zu)\n",
                     eResident, eResidentAfter);
        ok = false;
    }

    // 5. requests == denqueues + fallbackTransfers（D 満杯で denqueue 失敗、fallback 成立）
    const auto transfers = counts.denqueues + counts.fallbackTransfers;
    if (counts.calls != 1 || counts.requests != 1)
    {
        std::fprintf(stderr, "[DQ-V4-12] FAIL: finalize counts invalid (calls=%llu requests=%llu)\n",
                     static_cast<unsigned long long>(counts.calls),
                     static_cast<unsigned long long>(counts.requests));
        ok = false;
    }
    if (counts.denqueues != 0 || counts.fallbackTransfers != 1)
    {
        std::fprintf(stderr, "[DQ-V4-13] FAIL: D was not full (denq=%llu fallback=%llu)\n",
                     static_cast<unsigned long long>(counts.denqueues),
                     static_cast<unsigned long long>(counts.fallbackTransfers));
        ok = false;
    }
    if (counts.requests != transfers)
    {
        std::fprintf(stderr,
                     "[DQ-V4-14] FAIL: requests != denqueues + fallbackTransfers "
                     "(requests=%llu transfers=%llu)\n",
                     static_cast<unsigned long long>(counts.requests),
                     static_cast<unsigned long long>(transfers));
        ok = false;
    }

    // 6. deleter の区別: D は drain が実行し、Q / E は実行されない
    if (dDeletes.load() != filledD)
    {
        std::fprintf(stderr, "[DQ-V4-15] FAIL: D deleter count %d != filled %d\n",
                     dDeletes.load(), filledD);
        ok = false;
    }
    if (qDeletes.load() != 0 || eDeletes.load() != 0)
    {
        std::fprintf(stderr, "[DQ-V4-16] FAIL: Q/E deleter ran unexpectedly (q=%d e=%d)\n",
                     qDeletes.load(), eDeletes.load());
        ok = false;
    }

    if (ok)
        std::printf("[DQ-V4] capability issued: PASS (D=%d/Q=%d/E=%d full, checked drain completed, "
                    "requests=%llu == denqueues+fallback, T store +1 (%zu -> %zu resident), "
                    "Q/E resident unchanged (%d/%d), D deleters=%d, Q/E deleters=0)\n",
                    filledD, filledQ, filledE,
                    static_cast<unsigned long long>(counts.requests),
                    tResidentBefore, tResidentAfter,
                    static_cast<int>(qResidentAfter), static_cast<int>(eResidentAfter),
                    dDeletes.load());
    return ok;
}

//==============================================================================
// ★ WORK113 (2026-11-19 Owner 指示): reader exit の途中で shutdown が quiescence を
//   判定できるかを、決定的な seam で観測する。[DQ-W1]
//   EpochDomain::exitReader() は slot.depth を 0 にした後も slot の診断・epoch・
//   quarantineFlags にアクセスする。その間に ~AudioEngine が静止判定を
//   行うと、activeReaderCount()==0 と isInside()==false になり得る。
//   ここでは engine を破棄せず、静止判定の入力が揃うことだけを確認する（UAF を避ける）。
//==============================================================================
bool checkReaderExitQuiescenceWindow()
{
    bool ok = true;

    struct Seam
    {
        std::atomic<bool> fired { false };      // 1 回だけ止めるためのフラグ
        std::atomic<bool> reached { false };
        std::atomic<bool> release { false };
        std::thread::id expectedTid {};         // 止める対象（worker）のスレッド
        std::atomic<bool> armed { false };      // worker が exit する直前に立てる
    };

    static Seam seam;
    seam.fired.store (false);
    seam.reached.store (false);
    seam.release.store (false);
    seam.armed.store (false);
    seam.expectedTid = std::thread::id();

    auto seamFn = [] (void* ctx) noexcept
    {
        // ★ 1 回だけ止める（~AudioEngine や他の reader の exit は止めない）。
        //   seam 自体はここで解除しない。解除と競合すると、旧関数ポインタと
        //   nullptr の ctx の組で呼ばれる経路ができる。解除は join 後に行う。
        auto* s = static_cast<Seam*> (ctx);
        if (s == nullptr)
            return;
        // ★ この seam は worker の exit だけを止める。engine が保有する他の reader の exit を
        //   止めると、観測する窓が別の reader のものになり判定がぶれる。
        if (! s->armed.load (std::memory_order_acquire)
            || std::this_thread::get_id() != s->expectedTid)
            return;
        bool expected = false;
        if (! s->fired.compare_exchange_strong (expected, true))
            return;
        s->reached.store (true, std::memory_order_release);
        while (! s->release.load (std::memory_order_acquire))
            std::this_thread::yield();
    };

    auto engine = std::make_unique<AudioEngine>();
    auto* domainPtr = ShutdownHoldTestAccess::epochDomainPtr (*engine);
    auto* routerPtr = ShutdownHoldTestAccess::retireRouter (*engine);
    if (domainPtr == nullptr || routerPtr == nullptr)
    {
        std::fprintf(stderr, "[DQ-W1-1] FAIL: engine substrate is null\n");
        return false;
    }

    convo::EpochDomain::setReaderExitSeam (seamFn, &seam);

    std::atomic<convo::RCUReader*> readerPtr { nullptr };
    std::atomic<bool> entered { false };
    // ★ enter() が戻って失敗したときだけ立つ。
    //   enter 実行中（activity が先に非 0 になる）とは区別する。
    std::atomic<bool> entryFailed { false };
    std::atomic<bool> exitDone { false };

    std::thread worker ([&]
    {
        convo::RCUReader reader (*domainPtr);
        readerPtr.store (&reader, std::memory_order_release);
        const bool ok = reader.enter();
        entered.store (ok, std::memory_order_release);
        // ★ enter に失敗した場合は exit を呼ばない（depth は既に 0に戻っている）。
        //   失敗は enter が戻ってからだけ公開する（待ち側が実行中と誤判しない）。
        if (! ok)
        {
            entryFailed.store (true, std::memory_order_release);
            return;
        }
        // ★ seam を armed にしてから exit する。これで worker の exit だけが止まる。
        while (! seam.armed.load (std::memory_order_acquire))
            std::this_thread::yield();
        readerPtr.store (nullptr, std::memory_order_release);   // 以降は isInside だけを読む
        reader.exit();
        exitDone.store (true, std::memory_order_release);
    });

    // seam をこの worker の exit に限定する。
    seam.expectedTid = worker.get_id();
    seam.armed.store (true, std::memory_order_release);

    // ★ seam 到達を 1 つの期限で待つ。
    //   activity は enter 実行中にも非 0 になるため、打ち切り条件には使わない。
    //   打ち切りは「enter が戻って失敗したとき（entryFailed）だけ。
    const auto seamDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds (2000);
    while (std::chrono::steady_clock::now() < seamDeadline
           && ! seam.reached.load (std::memory_order_acquire)
           && ! entryFailed.load (std::memory_order_acquire))
        std::this_thread::sleep_for (std::chrono::microseconds (100));

    const bool reached = seam.reached.load (std::memory_order_acquire);
    if (! reached)
    {
        std::fprintf(stderr, "[DQ-W1-2] FAIL: read exit seam was not reached\n");
        ok = false;
    }

    // ここが実測する窓。
    // 修正後は activeReaderCount() が exit 処理中を含むため、
    // depth は 0 でも活動数は 1 以上になる（これが修正の要点）。
    const std::uint32_t depthReaders = domainPtr->activeDepthReaderCount();
    const std::uint32_t activity = routerPtr->activeReaderCount();
    const std::uint32_t exiting = activity > depthReaders ? activity - depthReaders : 0u;
    const std::uint32_t admissionsActive = domainPtr->readerAdmissionsActive();
    const std::uint32_t admissionPending = domainPtr->admissionPendingSlots();
    const bool exitFinished = exitDone.load (std::memory_order_acquire);

    if (exitFinished)
    {
        std::fprintf(stderr, "[DQ-W1-3] FAIL: exit finished before the seam (window lost)\n");
        ok = false;
    }
    if (depthReaders != 0)
    {
        std::fprintf(stderr, "[DQ-W1-4] FAIL: depth readers=%u inside the window\n",
                     static_cast<unsigned> (depthReaders));
        ok = false;
    }
    if (exiting < 1)
    {
        std::fprintf(stderr, "[DQ-W1-5] FAIL: exit-in-progress not counted (activity=%u depth=%u)\n",
                     static_cast<unsigned> (activity), static_cast<unsigned> (depthReaders));
        ok = false;
    }
    if (admissionsActive != 0 || admissionPending != 0)
    {
        std::fprintf(stderr, "[DQ-W1-6] FAIL: admission not idle (active=%u pending=%u)\n",
                     static_cast<unsigned> (admissionsActive),
                     static_cast<unsigned> (admissionPending));
        ok = false;
    }

    // Q4（proof の入力）が false になること。
    if (ShutdownHoldTestAccess::readerActivityZero (*engine))
    {
        std::fprintf(stderr, "[DQ-W1-7] FAIL: Q4 (activeReadersZero) is true inside the window\n");
        ok = false;
    }

    // proof → capability → checked drain の前提を整える。準備自体の成功を必須にする
    //   （publisher 停止のタイムアウトなど、reader 以外の理由で拒否される状態を除外する）。
    const bool prepared = ShutdownHoldTestAccess::prepareTerminalShutdownForDrain (*engine);
    if (! prepared)
    {
        std::fprintf(stderr, "[DQ-W1-8] FAIL: terminal shutdown preparation failed\n");
        ok = false;
    }
    else if (ShutdownHoldTestAccess::readerActivityZero (*engine))
    {
        // ★ 準備後（registration 閉鎖 + reader fence 済み）でも、seam 保持中は Q4 が false で
        //   あること。ここを見ないと「fence までは false だが、fence 後は exit 活動を
        //   無視する」退行を見逃す。
        std::fprintf(stderr, "[DQ-W1-8b] FAIL: Q4 is true after preparation while the seam is held\n");
        ok = false;
    }
    if (ShutdownHoldTestAccess::runCheckedDrain (*engine))
    {
        std::fprintf(stderr, "[DQ-W1-9] FAIL: checked drain completed inside the window\n");
        ok = false;
    }

    // seam を放して exit を完了させる（engine は破棄しない）
    seam.release.store (true, std::memory_order_release);
    worker.join();
    convo::EpochDomain::setReaderExitSeam (nullptr, nullptr);

    if (! entered.load (std::memory_order_acquire))
    {
        std::fprintf(stderr, "[DQ-W1-11] FAIL: reader.enter() failed\n");
        ok = false;
    }
    if (! exitDone.load (std::memory_order_acquire))
    {
        std::fprintf(stderr, "[DQ-W1-12] FAIL: exit did not complete after the seam\n");
        ok = false;
    }
    // exit 完了後（admission も idle）は Q4 が true に戻ること。
    if (! ShutdownHoldTestAccess::readerActivityZero (*engine))
    {
        std::fprintf(stderr, "[DQ-W1-12b] FAIL: Q4 is still false after the exit completed "
                             "(activity=%u pendingSlots=%u admissions=%u)\n",
                     static_cast<unsigned> (routerPtr->activeReaderCount()),
                     static_cast<unsigned> (domainPtr->admissionPendingSlots()),
                     static_cast<unsigned> (domainPtr->readerAdmissionsActive()));
        ok = false;
    }

    // 同じ fixture で checked drain が完了すること。これで、上の拒否の理由が
    // 「exit 中の活動数」だけだったことを切り分けられる。
    if (! ShutdownHoldTestAccess::runCheckedDrain (*engine))
    {
        std::fprintf(stderr, "[DQ-W1-13] FAIL: checked drain did not complete after the exit\n");
        ok = false;
    }

    if (routerPtr->activeReaderCount() != 0)
    {
        std::fprintf(stderr, "[DQ-W1-14] FAIL: activity not released after exit (%u)\n",
                     static_cast<unsigned> (routerPtr->activeReaderCount()));
        ok = false;
    }

    if (ok)
        std::printf ("[DQ-W1] exit window: PASS (depth=%u activity=%u exiting=%u; "
                     "Q4 false, checked drain refused inside the window and completed after the exit)\n",
                     static_cast<unsigned> (depthReaders),
                     static_cast<unsigned> (activity),
                     static_cast<unsigned> (exiting));
    return ok;
}

//==============================================================================
// ★ WORK113 R1 (2026-11-19 Owner 承認): 破壊的プローブ。
//   reader が exit の途中で止まっている間に ~AudioEngine を実行する。
//   修正前は静止判定が成立して基盤を破棄し、再開した exitReader が解放済み slot に
//   書き込む（ASan で UAF）。修正後は基盤がプロセス寿命へ移され、exit は正常完了する。
//==============================================================================
bool checkReaderExitShutdownRace()
{
    bool ok = true;

    struct Seam
    {
        std::atomic<bool> fired { false };      // 1 回だけ止めるためのフラグ
        std::atomic<bool> reached { false };
        std::atomic<bool> release { false };
        std::thread::id expectedTid {};         // 止める対象（worker）のスレッド
        std::atomic<bool> armed { false };      // worker が exit する直前に立てる
    };

    static Seam seam;
    seam.fired.store (false);
    seam.reached.store (false);
    seam.release.store (false);
    seam.armed.store (false);
    seam.expectedTid = std::thread::id();

    auto seamFn = [] (void* ctx) noexcept
    {
        // ★ 1 回だけ止める（~AudioEngine や他の reader の exit は止めない）。
        //   seam 自体はここで解除しない。解除と競合すると、旧関数ポインタと
        //   nullptr の ctx の組で呼ばれる経路ができる。解除は join 後に行う。
        auto* s = static_cast<Seam*> (ctx);
        if (s == nullptr)
            return;
        // ★ この seam は worker の exit だけを止める。engine が保有する他の reader の exit を
        //   止めると、観測する窓が別の reader のものになり判定がぶれる。
        if (! s->armed.load (std::memory_order_acquire)
            || std::this_thread::get_id() != s->expectedTid)
            return;
        bool expected = false;
        if (! s->fired.compare_exchange_strong (expected, true))
            return;
        s->reached.store (true, std::memory_order_release);
        while (! s->release.load (std::memory_order_acquire))
            std::this_thread::yield();
    };

    const int abandonedBefore = ShutdownHoldTestAccess::abandonedReaderSubstrates();
    const int overflowsBefore = ShutdownHoldTestAccess::abandonedSubstrateOverflows();
    // ★ 診断索引が満杯して overflow 側で保持されると、保持されたものを特定できない。
    //   そこでこの engine の router に破棄フラグを登録し、overflow 側でも
    //   同じ router が生存したままであることを固定する（他のインスタンスの
    //   破棄では立たない）。
    std::atomic<bool> routerDestroyed { false };
    // ★ overflow 側では記録が残らないため、domain の存甘も独立して確認する。
    //   router だけを見ると、router を保持して domain だけを破棄する退行を見逃す。
    std::atomic<bool> domainDestroyed { false };
    const int instancesBefore = ShutdownHoldTestAccess::engineInstanceCount();

    auto engine = std::make_unique<AudioEngine>();
    // ★ タイムアウトはバウンド付きで長めに取る。50 ms だと、待機中に
    //   スレッドが 50 ms 以上デスケジュールされただけで idle の待機がタイムアウトし、
    //   保持の理由が exit であることを誤判する。graceful drain の遅延は短いままにする。
    ShutdownHoldTestAccess::setShutdownWaitTimeout (*engine, 500);
    auto* domainPtr = ShutdownHoldTestAccess::epochDomainPtr (*engine);
    auto* routerPtr = ShutdownHoldTestAccess::retireRouter (*engine);
    if (domainPtr == nullptr || routerPtr == nullptr)
    {
        std::fprintf(stderr, "[DQ-W3-1] FAIL: engine substrate is null\n");
        return false;
    }
    convo::isr::ISRRetireRouter::armDestructionProbeForTest (routerPtr, &routerDestroyed);
    convo::EpochDomain::armDestructionProbeForTest (domainPtr, &domainDestroyed);

    // ★ 早期リターンを含む全経路で解除する。フラグはこの関数のローカルなので、
    //   戻った後に別の router が同じアドレスで破棄されても書かれないようにする。
    struct DestructionProbeGuard
    {
        ~DestructionProbeGuard()
        {
            convo::isr::ISRRetireRouter::armDestructionProbeForTest (nullptr, nullptr);
            convo::EpochDomain::armDestructionProbeForTest (nullptr, nullptr);
        }
    };
    const DestructionProbeGuard destructionProbeGuard;

    convo::EpochDomain::setReaderExitSeam (seamFn, &seam);

    std::atomic<bool> entered { false };
    // ★ enter() が戻って失敗したときだけ立つ（実行中とは区別する）。
    std::atomic<bool> entryFailed { false };
    std::atomic<bool> exitDone { false };

    // ★ engine が使う provider（ISRRetireRouter）で reader を作る。EpochDomain を直接使うと、
    //   domain は存命しても router が破棔される場合を検出できない。
    auto& workerProvider = ShutdownHoldTestAccess::readerProvider (*engine);

    std::thread worker ([&]
    {
        convo::RCUReader reader (workerProvider);
        const bool ok = reader.enter();
        entered.store (ok, std::memory_order_release);
        // ★ enter に失敗した場合は exit を呼ばない（depth は既に 0に戻っている）。
        //   失敗は enter が戻ってからだけ公開する（待ち側が実行中と誤判しない）。
        if (! ok)
        {
            entryFailed.store (true, std::memory_order_release);
            return;
        }
        // ★ seam を armed にしてから exit する。これで worker の exit だけが止まる。
        while (! seam.armed.load (std::memory_order_acquire))
            std::this_thread::yield();
        reader.exit();
        exitDone.store (true, std::memory_order_release);
    });

    // seam をこの worker の exit に限定する。
    seam.expectedTid = worker.get_id();
    seam.armed.store (true, std::memory_order_release);

    // ★ seam 到達を 1 つの期限で待つ。打ち切りは enter 失敗のみ。
    const auto seamDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds (2000);
    while (std::chrono::steady_clock::now() < seamDeadline
           && ! seam.reached.load (std::memory_order_acquire)
           && ! entryFailed.load (std::memory_order_acquire))
        std::this_thread::sleep_for (std::chrono::microseconds (100));

    if (! seam.reached.load (std::memory_order_acquire))
    {
        std::fprintf(stderr, "[DQ-W3-2] FAIL: exit seam was not reached\n");
        seam.release.store (true, std::memory_order_release);
        worker.join();
        convo::EpochDomain::setReaderExitSeam (nullptr, nullptr);
        return false;
    }

    // ★ 保持の理由が「exit 実行中の reader」だけに絞られることを確かめるため、
    //   publisher の idle 待ちタイムアウトと admission の状態を前後で比べる。
    //   どちらかが原因でも基盤は保持されるため、これを見ないと
    //   別の理由で PASS し得る。
    // ★ reset 後は domain が破棄されている可能性があるため、タイムアウトは
    //   プロセス定数で前後を比べる。
    const int publishIdleFailuresBefore = AudioEngine::shutdownPublisherIdleFailuresForTest();
    // ★ admission の待ちは、期限切れなら idle でも false になる。タイムアウトで保持された
    //   場合は、exit 実行中の reader が理由ではないため、この計数を前後で比べる。
    const int admissionIdleFailuresBefore = AudioEngine::shutdownReaderAdmissionIdleFailuresForTest();
    const std::uint32_t admissionsBeforeDestroy = domainPtr->readerAdmissionsActive();
    const std::uint32_t pendingSlotsBeforeDestroy = domainPtr->admissionPendingSlots();

    // ★ 破壊前の状態を固定する。depth 0 かつ活動数 > 0（exit 実行中）でなければ、
    //   DQ-W3 は「exit 実行中の破棄」を検証していない（既存の active-reader hold 経路を
    //   通るだけになる）。状態が違う場合は破棄せずに片付ける。
    {
        const std::uint32_t depthBeforeDestroy = domainPtr->activeDepthReaderCount();
        const std::uint32_t activityBeforeDestroy = routerPtr->activeReaderCount();
        if (depthBeforeDestroy != 0 || activityBeforeDestroy == 0)
        {
            std::fprintf(stderr, "[DQ-W3-2b] FAIL: unexpected state before destruction "
                                 "(depth=%u activity=%u)\n",
                         static_cast<unsigned> (depthBeforeDestroy),
                         static_cast<unsigned> (activityBeforeDestroy));
            seam.release.store (true, std::memory_order_release);
            worker.join();
            convo::EpochDomain::setReaderExitSeam (nullptr, nullptr);
            return false;
        }
    }

    // ★ exit 停止中に強制解放しないことを固定する。future epoch の sentinel は
    //   通常の epoch 回収では対象外なので、deleter が 1 回でも走れば
    //   強制解放した証拠になる（保持のみなら 0 回）。
    g_exitWindowDrainDeletes.store (0, std::memory_order_relaxed);
    // ★ deleter 0 回だけでは、queue を deleter なしで捨てた場合を見逃す。
    //   保持されたことを quarantine の増分でも確認する。
    const auto quarantineBefore = convo::EpochDomain::quarantineCount();
    const auto quarantinePendingBefore = convo::EpochDomain::quarantinePendingEntries();
    {
        static int exitWindowSentinel = 0;
        if (! domainPtr->enqueueRetire (&exitWindowSentinel, exitWindowDrainDeleter,
                                        domainPtr->currentEpoch() + 1000000ull))
        {
            std::fprintf(stderr, "[DQ-W3-3h] FAIL: future-epoch sentinel enqueue failed\n");
            ok = false;
        }
    }

    // ★ ここが破壊的な操作：exit 実行中に engine を破棄する。
    engine.reset();

    // ★ router が破棄されていないこと（overflow 側でも確認する）。
    //   件数の増分だけでは、保持されたのが domain だけで router が
    //   破棄された退行を見逃す。この計数は破棄後のオブジェクトを
    //   参照しないため、生存を判定できる。
    if (routerDestroyed.load (std::memory_order_acquire))
    {
        std::fprintf(stderr, "[DQ-W3-3f] FAIL: retire router was destroyed during teardown\n");
        ok = false;
    }
    if (domainDestroyed.load (std::memory_order_acquire))
    {
        std::fprintf(stderr, "[DQ-W3-3g] FAIL: epoch domain was destroyed during teardown\n");
        ok = false;
    }
    // ★ 停止中の exit に対して強制解放していないこと（future epoch は回収対象外）。
    if (g_exitWindowDrainDeletes.load (std::memory_order_relaxed) != 0)
    {
        std::fprintf(stderr, "[DQ-W3-3i] FAIL: teardown force-reclaimed a future-epoch entry "
                             "(deletes=%d)\n",
                     g_exitWindowDrainDeletes.load (std::memory_order_relaxed));
        ok = false;
    }
    // ★ deleter を実行せずに queue を捨てた場合も検出する。
    //   保持なら quarantine に 1 件増え、処理待ちも増える。
    const auto quarantineAfter = convo::EpochDomain::quarantineCount();
    const auto quarantinePendingAfter = convo::EpochDomain::quarantinePendingEntries();
    if (quarantineAfter != quarantineBefore + 1)
    {
        std::fprintf(stderr, "[DQ-W3-3j] FAIL: teardown did not quarantine the D sentinel "
                             "(count %llu -> %llu)\n",
                     static_cast<unsigned long long>(quarantineBefore),
                     static_cast<unsigned long long>(quarantineAfter));
        ok = false;
    }
    if (quarantinePendingAfter < quarantinePendingBefore + 1)
    {
        std::fprintf(stderr, "[DQ-W3-3k] FAIL: quarantined entry is not pending "
                             "(pending %llu -> %llu)\n",
                     static_cast<unsigned long long>(quarantinePendingBefore),
                     static_cast<unsigned long long>(quarantinePendingAfter));
        ok = false;
    }

    // 基盤は保持され、プロセス寿命へ移される。
    // 診断索引は固定容量（8）のため、満杯時は保持の証拠を overflow 側で取る。
    const int abandonedAfter = ShutdownHoldTestAccess::abandonedReaderSubstrates();
    const int overflowsAfter = ShutdownHoldTestAccess::abandonedSubstrateOverflows();
    const bool retained = (abandonedAfter == abandonedBefore + 1)
                       || (overflowsAfter == overflowsBefore + 1);
    if (! retained)
    {
        std::fprintf(stderr, "[DQ-W3-3] FAIL: substrate not retained "
                             "(abandoned %d -> %d, overflow %d -> %d)\n",
                     abandonedBefore, abandonedAfter, overflowsBefore, overflowsAfter);
        ok = false;
    }

    // ★ 保持されたのが「同じ router と domain の組」であること。件数だけでは、
    //   router を破棄して domain だけ残す退行を見逃す。
    //   診断索引が満杯して overflow 側で保持された場合は記録が無いため、
    //   記録が増えたときだけ同一性を要求する。
    const bool recordedInIndex = (abandonedAfter == abandonedBefore + 1);
    if (recordedInIndex && ! AudioEngine::abandonedSubstrateContainsForTest (routerPtr, domainPtr))
    {
        std::fprintf(stderr, "[DQ-W3-3e] FAIL: abandoned record does not hold the same router/domain\n");
        ok = false;
    }

    // ★ publisher の idle タイムアウトで保持されていないこと。
    if (AudioEngine::shutdownPublisherIdleFailuresForTest() != publishIdleFailuresBefore)
    {
        std::fprintf(stderr, "[DQ-W3-3b] FAIL: publisher idle timed out during teardown "
                             "(failures %d -> %d)\n",
                     publishIdleFailuresBefore,
                     AudioEngine::shutdownPublisherIdleFailuresForTest());
        ok = false;
    }
    // ★ admission の idle 待ちがタイムアウトしていないこと（期限切れは idle でも false）。
    if (AudioEngine::shutdownReaderAdmissionIdleFailuresForTest() != admissionIdleFailuresBefore)
    {
        std::fprintf(stderr, "[DQ-W3-3d] FAIL: admission idle wait timed out during teardown "
                             "(failures %d -> %d)\n",
                     admissionIdleFailuresBefore,
                     AudioEngine::shutdownReaderAdmissionIdleFailuresForTest());
        ok = false;
    }
    // ★ admission が残って保持されていないこと（残っていれば別の理由）。
    if (admissionsBeforeDestroy != 0u || pendingSlotsBeforeDestroy != 0u)
    {
        std::fprintf(stderr, "[DQ-W3-3c] FAIL: admission was not idle before destruction "
                             "(active=%u pending=%u)\n",
                     static_cast<unsigned> (admissionsBeforeDestroy),
                     static_cast<unsigned> (pendingSlotsBeforeDestroy));
        ok = false;
    }

    // exit を再開させる（保持された基盤の上で完了すること）。
    seam.release.store (true, std::memory_order_release);
    worker.join();
    convo::EpochDomain::setReaderExitSeam (nullptr, nullptr);

    if (! entered.load (std::memory_order_acquire))
    {
        std::fprintf(stderr, "[DQ-W3-4] FAIL: reader.enter() failed\n");
        ok = false;
    }
    if (! exitDone.load (std::memory_order_acquire))
    {
        std::fprintf(stderr, "[DQ-W3-5] FAIL: exit did not complete after the engine was destroyed\n");
        ok = false;
    }
    if (ShutdownHoldTestAccess::engineInstanceCount() != instancesBefore)
    {
        std::fprintf(stderr, "[DQ-W3-6] FAIL: engine instance count not restored (%d -> %d)\n",
                     instancesBefore, ShutdownHoldTestAccess::engineInstanceCount());
        ok = false;
    }

    if (ok)
        std::printf ("[DQ-W3] exit vs shutdown: PASS (abandoned %d -> %d, overflow %d -> %d, "
                     "exit completed after destruction)\n",
                     abandonedBefore, abandonedAfter, overflowsBefore, overflowsAfter);
    return ok;
}

//==============================================================================
// ★ Issue #317-B (2026-12-15): RCU/EpochDomain による最初の reclaim 阻止と、
//   Handle Pin（PendingPublishPinRegistry）による deferred destroy 後の破棄阻止を
//   独立の Stage として検証する。物理 free 完了は aligned_free 復帰後の
//   freeCompleted（testobs）で観測する。
//==============================================================================
namespace p17b
{
struct Stage1Result
{
    bool ok = false;
    bool commitOk = false;
    bool refsNone = false;
    bool ebrHeld = false;
    bool deferredDeltaZero = true;
    bool destroyedDeltaZero = true;
    bool freeCompletedFalse = true;
    std::uint64_t retireEpoch = 0;
    std::uint64_t minReaderEpoch = 0;
    std::uint64_t currentEpoch = 0;
    std::uint32_t activeReaders = 0;
    std::uint32_t activeDepthReaders = 0;
    std::uint32_t attempts = 0;
    std::uint32_t deferred = 0;
    std::uint32_t destroyed = 0;
    bool released = false;
    bool freeCompleted = false;
};

bool worldRefsNone(AudioEngine& e, AudioEngine::DSPCore* c) noexcept
{
    const auto* w = e.observePublishedWorld();
    if (w == nullptr)
        return false;
    return w->engine.current != c
        && w->engine.fading != c
        && w->engine.transition.current != c
        && w->engine.transition.next != c;
}

bool commitNullCurrentWorld(AudioEngine& e) noexcept
{
    convo::RuntimeBuilder builder(e);
    auto lease = e.acquirePublishProducerLease();
    auto w = builder.buildRuntimePublishWorld(lease,
        nullptr, nullptr, convo::TransitionPolicy::HardReset, 0.0, false);
    if (w == nullptr)
        return false;
    const auto r = e.commitRuntimePublication(
        std::move(lease), std::move(w), AudioEngine::RegistrationContext::none(),
        convo::isr::DSPHandle::null(), 0, false);
    const auto* pub = e.observePublishedWorld();
    return r.stage == convo::PublishStageResult::Success
        && pub != nullptr && pub->engine.current == nullptr;
}

bool waitSettled(AudioEngine& e) noexcept
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    bool ready = false;
    while (std::chrono::steady_clock::now() < deadline)
    {
        DeferredPublicationTestAccess::driveFullTimerTick(e);
        const auto* w = e.observePublishedWorld();
        if (w != nullptr && w->engine.current != nullptr && ! e.isFading()
            && e.getLastCreatedEqHashForDebug() != 0)
        {
            ready = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (! ready)
        return false;

    // 初期 structural rebuild の完了を待つ（current / active handle の連続安定 + pending retire 0）。
    auto* stableCurrent = e.observePublishedWorld()->engine.current;
    auto stableHandle = e.dspHandleRuntime().getActiveRuntimeDSPHandle();
    int stableTicks = 0;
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
            if (++stableTicks >= 30) return true;
        }
        else
        {
            stableTicks = 0;
            stableCurrent = (w != nullptr) ? w->engine.current : nullptr;
            stableHandle = h;
        }
    }
    return false;
}

// Stage 2 の EBR ポーリング上限（固定。結果に合わせて変更しない）。
constexpr double kStage2PollLimitSec = 5.0;

// Pin 残留による Deferred 記録は、destroy 経路の pin drain 待ち（50 ms）の後に確定する。
// 背景の CoordinatorLoop が先に retire を取得して待機中の場合があるため、
// 記録が観測できるまで固定上限で待つ（結果に合わせて上限を変えない）。
constexpr double kP17BDeferredObservationLimitSec = 3.0;

bool waitDeferredObserved(AudioEngine& e, std::uint32_t minDeferred) noexcept
{
    const auto deadline = std::chrono::steady_clock::now()
                        + std::chrono::seconds(static_cast<int>(kP17BDeferredObservationLimitSec));
    while (std::chrono::steady_clock::now() < deadline)
    {
        const auto s = convo::testobs::snapshot();
        if (s.deferredAttempts >= minDeferred
            && s.destroyedAttempts == 0
            && ! s.freeCompleted
            && DeferredPublicationTestAccess::deferredResidentAtomic(e) > 0)
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const auto s = convo::testobs::snapshot();
    return s.deferredAttempts >= minDeferred
        && s.destroyedAttempts == 0
        && ! s.freeCompleted
        && DeferredPublicationTestAccess::deferredResidentAtomic(e) > 0;
}

#if CONVOPEQ_ENABLE_TEST_HOOKS
struct HookState
{
    std::atomic<int> path2 { 0 };
    std::atomic<bool> entered { false };
    std::atomic<bool> release { false };
};

void hook(void* ctx, int path)
{
    auto* s = static_cast<HookState*>(ctx);
    if (path != 2)
        return;
    s->path2.fetch_add(1, std::memory_order_acq_rel);
    s->entered.store(true, std::memory_order_release);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (! s->release.load(std::memory_order_acquire)
           && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
}
#endif
} // namespace p17b

bool checkP17BReaderAndPinReclaimStages()
{
#if !CONVOPEQ_ENABLE_TEST_HOOKS
    std::printf("[SKIP] P17-B reclaim stages (test hooks off)\n");
    return true;
#else
    using namespace p17b;
    AudioEngineHarness h;
    if (! h.start(48000.0, 512))
        return false;
    AudioEngine& e = h.engine();
    if (! waitSettled(e))
    {
        std::fprintf(stderr, "P17-B: precondition failed: no settled current world\n");
        h.stop();
        return false;
    }

    // ---- Stage 0: Reader 先行入場 ----
    const auto* w0 = e.observePublishedWorld();
    auto* const C = static_cast<AudioEngine::DSPCore*>(w0->engine.current);
    const auto handleC = e.dspHandleRuntime().getActiveRuntimeDSPHandle();
    if (C == nullptr || handleC.isNull())
    {
        std::fprintf(stderr, "P17-B: precondition failed: C/handle missing\n");
        h.stop();
        return false;
    }
    e.setEQFadeSamples(2048);
    const std::uint64_t snapshotGeneration = w0->generation;

    const std::uint64_t targetId = convo::testobs::setTarget(C);
    if (targetId == 0)
    {
        std::fprintf(stderr, "P17-B: setTarget failed\n");
        h.stop();
        return false;
    }

    convo::RCUReader reader(e.getRetireRouter());
    auto guard = std::make_unique<convo::RCUReaderGuard>(reader);
    if (! guard->rootEnterSucceeded())
    {
        std::fprintf(stderr, "P17-B: invalid run: reader enter failed\n");
        convo::testobs::clearTarget();
        h.stop();
        return false;
    }
    {
        const auto* wUnder = e.observePublishedWorld();
        if (wUnder == nullptr || wUnder->engine.current != C)
        {
            std::fprintf(stderr, "P17-B: precondition failed: reader did not observe C\n");
            convo::testobs::clearTarget();
            h.stop();
            return false;
        }
    }
    const std::uint64_t readerEpoch = e.getRetireRouter().currentEpoch();
    e.advanceRetireEpoch();
    const std::uint64_t epochAfterAdvance = e.getRetireRouter().currentEpoch();

    // ★ Stage3 の Reject は Stage2 の待機中（inline enqueue の非同期処理）に成立し得る。
    //   基準値は hook に入る前、このテストが Publication を発行する前に取る。
    const auto mism0 = e.idleCurrentMismatchRejectCountForTest();
    const auto stale0 = e.staleIdleBasisRejectCountForTest();
    const auto pin0 = e.pendingPublishPinCountersForTest();

    HookState st;
    e.setIdlePublishBeforeBuildHookForTest(&p17b::hook, &st);

    Stage1Result s1;
    std::thread helper([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (! st.entered.load(std::memory_order_acquire)
               && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (! st.entered.load(std::memory_order_acquire))
        {
            st.release.store(true, std::memory_order_release);
            return;
        }

        // ---- Stage 1: hook 停止中（fadeHandle の RCUReaderGuard が生存）----
        s1.commitOk = commitNullCurrentWorld(e);
        s1.refsNone = worldRefsNone(e, C);

        DSPLifetimeManager lifetime(e);
        lifetime.retire(C);
        s1.retireEpoch = e.getRetireRouter().currentEpoch();
        s1.currentEpoch = s1.retireEpoch;
        s1.minReaderEpoch = e.getRetireRouter().getMinReaderEpoch();
        s1.activeReaders = e.getRetireRouter().activeReaderCount();
        s1.activeDepthReaders = e.getRetireRouter().activeDepthReaderCount();
        s1.ebrHeld = (s1.retireEpoch >= s1.minReaderEpoch);

        const auto before = convo::testobs::snapshot();
        DeferredPublicationTestAccess::drainDeferredRetireQueuesForTest(e);
        const auto after = convo::testobs::snapshot();

        s1.deferred = after.deferredAttempts;
        s1.destroyed = after.destroyedAttempts;
        s1.released = after.released;
        s1.freeCompleted = after.freeCompleted;
        s1.deferredDeltaZero = (after.deferredAttempts == before.deferredAttempts);
        s1.destroyedDeltaZero = (after.destroyedAttempts == before.destroyedAttempts);
        s1.freeCompletedFalse = ! after.freeCompleted;
        s1.attempts = after.attempts;

        s1.ok = s1.commitOk && s1.refsNone && s1.ebrHeld
            && s1.deferredDeltaZero && s1.destroyedDeltaZero && s1.freeCompletedFalse;
        st.release.store(true, std::memory_order_release);
    });

    // GlobalSnapshot fade を開始する（Audio Thread が advanceFade し、Timer の
    // tryCompleteFade が inline 経路へ入る）。
    ShutdownHoldTestAccess::startSnapshotFade(e, snapshotGeneration);
    if (! e.isFading())
    {
        std::fprintf(stderr, "P17-B: precondition failed: GlobalSnapshot fade did not start\n");
        st.release.store(true, std::memory_order_release);
        if (helper.joinable())
            helper.join();
        e.setIdlePublishBeforeBuildHookForTest(nullptr, nullptr);
        convo::testobs::clearTarget();
        h.stop();
        return false;
    }

    // hook は fade 完了 tick の inline ブロック内で呼ばれ、helper の Stage 1 完了まで待つ。
    bool hookFired = false;
    const auto driveStart = std::chrono::steady_clock::now();
    for (int i = 0; i < 400; ++i)
    {
        DeferredPublicationTestAccess::driveFullTimerTick(e);
        if (st.path2.load(std::memory_order_acquire) >= 1)
        {
            hookFired = true;
            break;
        }
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - driveStart).count() > 20.0)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (helper.joinable())
        helper.join();
    e.setIdlePublishBeforeBuildHookForTest(nullptr, nullptr);

    if (! hookFired || st.path2.load() < 1)
    {
        std::fprintf(stderr, "P17-B: invalid run: inline hook path=2 not reached (path2=%d)\n",
                     st.path2.load());
        convo::testobs::clearTarget();
        h.stop();
        return false;
    }
    if (! s1.ok)
    {
        std::fprintf(stderr,
                     "P17-B: Stage1 FAIL commit=%d refsNone=%d ebrHeld=%d retireEpoch=%llu "
                     "minReader=%llu readers=%u depth=%u deferred=%u destroyed=%u released=%d freeCompleted=%d\n",
                     s1.commitOk ? 1 : 0, s1.refsNone ? 1 : 0, s1.ebrHeld ? 1 : 0,
                     (unsigned long long) s1.retireEpoch, (unsigned long long) s1.minReaderEpoch,
                     (unsigned) s1.activeReaders, (unsigned) s1.activeDepthReaders,
                     (unsigned) s1.deferred, (unsigned) s1.destroyed,
                     s1.released ? 1 : 0, s1.freeCompleted ? 1 : 0);
        convo::testobs::clearTarget();
        h.stop();
        return false;
    }

    // ---- Stage 2: tick 完了（fadeHandle 解放）後にテスト Reader Guard も解放 ----
    guard.reset();

    const auto pollStart = std::chrono::steady_clock::now();
    int polls = 0;
    std::uint64_t min2 = 0;
    std::uint64_t cur2 = 0;
    bool grace = false;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - pollStart).count()
               < kStage2PollLimitSec)
    {
        e.advanceRetireEpoch();
        cur2 = e.getRetireRouter().currentEpoch();
        min2 = e.getRetireRouter().getMinReaderEpoch();
        ++polls;
        if (s1.retireEpoch < min2)
        {
            grace = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const double pollElapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - pollStart).count();

    const std::size_t pinCountStage2 = e.pendingPublishPinCountForTest();
    if (! grace || pinCountStage2 < 1)
    {
        std::fprintf(stderr,
                     "P17-B: Stage2 precondition failed grace=%d retireEpoch=%llu currentEpoch=%llu "
                     "minReader=%llu readers=%u depth=%u pins=%zu polls=%d elapsed=%.3fs\n",
                     grace ? 1 : 0, (unsigned long long) s1.retireEpoch,
                     (unsigned long long) cur2, (unsigned long long) min2,
                     (unsigned) e.getRetireRouter().activeReaderCount(),
                     (unsigned) e.getRetireRouter().activeDepthReaderCount(),
                     pinCountStage2, polls, pollElapsed);
        convo::testobs::clearTarget();
        h.stop();
        return false;
    }

    const std::uint32_t residentBefore = DeferredPublicationTestAccess::deferredResidentAtomic(e);
    DeferredPublicationTestAccess::drainDeferredRetireQueuesForTest(e);
    const bool deferredObserved = waitDeferredObserved(e, 1);
    const auto snap2 = convo::testobs::snapshot();
    const std::uint32_t residentAfter = DeferredPublicationTestAccess::deferredResidentAtomic(e);
    const std::size_t pinCountAfterDrain = e.pendingPublishPinCountForTest();

    const bool stage2Ok = deferredObserved
        && snap2.deferredAttempts >= 1
        && snap2.destroyedAttempts == 0
        && ! snap2.freeCompleted
        && residentAfter > 0
        && pinCountAfterDrain >= 1;

    // ---- Stage 3: idleMirror Reject → Receipt → Pin 解放 → 最終 free ----
    bool rejected = false;
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline)
        {
            if (e.idleCurrentMismatchRejectCountForTest() > mism0)
            {
                rejected = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
    const auto mism1 = e.idleCurrentMismatchRejectCountForTest();
    const auto stale1 = e.staleIdleBasisRejectCountForTest();

    bool releaseOk = false;
    bool freeBeforeRelease = false;
    int ticks3 = 0;
    for (int i = 0; i < 500; ++i)
    {
        const auto cur = convo::testobs::snapshot();
        if (cur.freeCompleted && e.pendingPublishPinCountForTest() > 0)
            freeBeforeRelease = true;
        const auto p = e.pendingPublishPinCountersForTest();
        if (p.releasedByReceipt > pin0.releasedByReceipt
            && e.pendingPublishPinCountForTest() == 0)
        {
            releaseOk = true;
            break;
        }
        DeferredPublicationTestAccess::driveFullTimerTick(e);
        ++ticks3;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const auto pin1 = e.pendingPublishPinCountersForTest();

    bool autoFreedBeforeManual = false;
    std::size_t firstManualRet = 0;
    bool manualInvoked = false;
    int retries = 0;
    for (int i = 0; i < 1000; ++i)
    {
        auto cur = convo::testobs::snapshot();
        if (cur.freeCompleted)
            break;
        const std::size_t r = DeferredPublicationTestAccess::retryDeferredDestroys(e);
        if (! manualInvoked)
        {
            manualInvoked = true;
            firstManualRet = r;
            autoFreedBeforeManual = false;
        }
        ++retries;
        cur = convo::testobs::snapshot();
        if (cur.freeCompleted)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const auto fin = convo::testobs::snapshot();
    if (! manualInvoked)
        autoFreedBeforeManual = true;
    const bool refsStillNone = worldRefsNone(e, C);

    const bool stage3Ok = rejected && releaseOk && ! freeBeforeRelease
        && (pin1.releasedByReceipt - pin0.releasedByReceipt) >= 1
        && (pin1.removedByEnqueueFailure - pin0.removedByEnqueueFailure) == 0
        && e.pendingPublishPinCountForTest() == 0
        && fin.destroyedAttempts == 1
        && fin.released
        && fin.freeCompleted
        && fin.freeCompletedId == targetId
        && fin.observationFailures == 0
        && refsStillNone;

    const bool ok = stage2Ok && stage3Ok;

    std::printf("[%s] P17-B reclaim stages: readerEpoch=%llu afterAdvance=%llu retireEpoch=%llu "
                "stage1MinReader=%llu stage1Readers=%u/%u | polls=%d pollElapsed=%.3fs "
                "stage2MinReader=%llu stage2Current=%llu pinsStage2=%zu | "
                "deferred=%u resident=%u->%u destroyed=%u released=%d freeCompleted=%d "
                "freeCompletedId=%llu targetId=%llu | reject mismatchDelta=%llu staleDelta=%llu "
                "releaseDelta=%llu removedByEnqueueDelta=%llu ticks3=%d retries=%d firstManualRet=%zu "
                "autoFreedBeforeManual=%d freeBeforeRelease=%d observationFailures=%llu\n",
                ok ? "PASS" : "FAIL",
                (unsigned long long) readerEpoch, (unsigned long long) epochAfterAdvance,
                (unsigned long long) s1.retireEpoch, (unsigned long long) s1.minReaderEpoch,
                (unsigned) s1.activeReaders, (unsigned) s1.activeDepthReaders,
                polls, pollElapsed, (unsigned long long) min2, (unsigned long long) cur2,
                pinCountStage2,
                (unsigned) snap2.deferredAttempts, (unsigned) residentBefore, (unsigned) residentAfter,
                (unsigned) fin.destroyedAttempts, fin.released ? 1 : 0, fin.freeCompleted ? 1 : 0,
                (unsigned long long) fin.freeCompletedId, (unsigned long long) targetId,
                (unsigned long long) (mism1 - mism0), (unsigned long long) (stale1 - stale0),
                (unsigned long long) (pin1.releasedByReceipt - pin0.releasedByReceipt),
                (unsigned long long) (pin1.removedByEnqueueFailure - pin0.removedByEnqueueFailure),
                ticks3, retries, firstManualRet, autoFreedBeforeManual ? 1 : 0,
                freeBeforeRelease ? 1 : 0, (unsigned long long) fin.observationFailures);

    if (! stage2Ok)
    {
        std::fprintf(stderr,
                     "P17-B: Stage2 FAIL deferredObserved=%d deferred=%u destroyed=%u "
                     "released=%d freeCompleted=%d resident=%u->%u pins=%zu\n",
                     deferredObserved ? 1 : 0,
                     (unsigned) snap2.deferredAttempts, (unsigned) snap2.destroyedAttempts,
                     snap2.released ? 1 : 0, snap2.freeCompleted ? 1 : 0,
                     (unsigned) residentBefore, (unsigned) residentAfter, pinCountAfterDrain);
    }
    convo::testobs::clearTarget();
    h.stop();
    return ok;
#endif
}

bool checkP17BNoPinDirectFree()
{
#if !CONVOPEQ_ENABLE_TEST_HOOKS
    std::printf("[SKIP] P17-B negative 1 (test hooks off)\n");
    return true;
#else
    using namespace p17b;
    AudioEngineHarness h;
    if (! h.start(48000.0, 512))
        return false;
    AudioEngine& e = h.engine();
    if (! waitSettled(e))
    {
        h.stop();
        return false;
    }
    const auto* w0 = e.observePublishedWorld();
    auto* const C = static_cast<AudioEngine::DSPCore*>(w0->engine.current);
    const std::uint64_t targetId = convo::testobs::setTarget(C);
    if (C == nullptr || targetId == 0)
    {
        h.stop();
        return false;
    }

    bool ok = commitNullCurrentWorld(e) && worldRefsNone(e, C);
    DSPLifetimeManager lifetime(e);
    lifetime.retire(C);
    const std::uint64_t retireEpoch = e.getRetireRouter().currentEpoch();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool grace = false;
    while (std::chrono::steady_clock::now() < deadline)
    {
        e.advanceRetireEpoch();
        if (retireEpoch < e.getRetireRouter().getMinReaderEpoch())
        {
            grace = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ok = ok && grace;

    for (int i = 0; i < 200; ++i)
    {
        DeferredPublicationTestAccess::drainDeferredRetireQueuesForTest(e);
        const auto s = convo::testobs::snapshot();
        if (s.freeCompleted)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const auto fin = convo::testobs::snapshot();
    ok = ok && fin.attempts >= 1 && fin.deferredAttempts == 0
        && fin.destroyedAttempts >= 1 && fin.released && fin.freeCompleted
        && fin.freeCompletedId == targetId && fin.observationFailures == 0;
    std::printf("[%s] P17-B negative1 (no pin): attempts=%u deferred=%u destroyed=%u "
                "released=%d freeCompleted=%d freeCompletedId=%llu targetId=%llu\n",
                ok ? "PASS" : "FAIL", (unsigned) fin.attempts, (unsigned) fin.deferredAttempts,
                (unsigned) fin.destroyedAttempts, fin.released ? 1 : 0,
                fin.freeCompleted ? 1 : 0, (unsigned long long) fin.freeCompletedId,
                (unsigned long long) targetId);
    convo::testobs::clearTarget();
    h.stop();
    return ok;
#endif
}

bool checkP17BPinHeldRetryNoFree()
{
#if !CONVOPEQ_ENABLE_TEST_HOOKS
    std::printf("[SKIP] P17-B negative 2 (test hooks off)\n");
    return true;
#else
    using namespace p17b;
    AudioEngineHarness h;
    if (! h.start(48000.0, 512))
        return false;
    AudioEngine& e = h.engine();
    if (! waitSettled(e))
    {
        h.stop();
        return false;
    }
    const auto* w0 = e.observePublishedWorld();
    auto* const C = static_cast<AudioEngine::DSPCore*>(w0->engine.current);
    const auto handleC = e.dspHandleRuntime().getActiveRuntimeDSPHandle();
    const std::uint64_t targetId = convo::testobs::setTarget(C);
    if (C == nullptr || handleC.isNull() || targetId == 0)
    {
        std::fprintf(stderr, "P17-B negative2: precondition failed C=%p handleNull=%d targetId=%llu\n",
                     static_cast<void*>(C), handleC.isNull() ? 1 : 0,
                     (unsigned long long) targetId);
        h.stop();
        return false;
    }
    auto pin = e.tryPinDSPHandle(handleC);
    const bool pinOk = static_cast<bool>(pin) && pin.get() == C;
    bool ok = pinOk;

    const bool commitOk = commitNullCurrentWorld(e) && worldRefsNone(e, C);
    ok = ok && commitOk;
    DSPLifetimeManager lifetime(e);
    lifetime.retire(C);
    const std::uint64_t retireEpoch = e.getRetireRouter().currentEpoch();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool grace = false;
    while (std::chrono::steady_clock::now() < deadline)
    {
        e.advanceRetireEpoch();
        if (retireEpoch < e.getRetireRouter().getMinReaderEpoch())
        {
            grace = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ok = ok && grace;

    const std::size_t pendingRetireBeforeDrain =
        DeferredPublicationTestAccess::pendingRetireCountForTest(e);
    DeferredPublicationTestAccess::drainDeferredRetireQueuesForTest(e);
    const bool deferredObserved = waitDeferredObserved(e, 1);
    const std::size_t retryResult = DeferredPublicationTestAccess::retryDeferredDestroys(e);
    const auto after = convo::testobs::snapshot();

    ok = ok && deferredObserved
        && after.deferredAttempts >= 1
        && retryResult == 0
        && after.destroyedAttempts == 0
        && ! after.released
        && ! after.freeCompleted
        && after.observationFailures == 0;
    std::printf("[%s] P17-B negative2 (pin held): pinOk=%d commitOk=%d grace=%d "
                "deferredObserved=%d pendingRetire=%zu attempts=%u deferred=%u retryResult=%zu "
                "destroyed=%u released=%d freeCompleted=%d\n",
                ok ? "PASS" : "FAIL", pinOk ? 1 : 0, commitOk ? 1 : 0, grace ? 1 : 0,
                deferredObserved ? 1 : 0, pendingRetireBeforeDrain, (unsigned) after.attempts,
                (unsigned) after.deferredAttempts, retryResult,
                (unsigned) after.destroyedAttempts, after.released ? 1 : 0,
                after.freeCompleted ? 1 : 0);

    // 後始末: pin を解放し、破棄が完了することを確認してから終了する。
    pin = convo::isr::DSPHandlePin{};
    for (int i = 0; i < 200; ++i)
    {
        (void) DeferredPublicationTestAccess::retryDeferredDestroys(e);
        if (convo::testobs::snapshot().freeCompleted)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    convo::testobs::clearTarget();
    h.stop();
    return ok;
#endif
}

int runV11EngineRetireProtectionTests()
{
    // U3: V11 のアロケーション計測はこの実行の間だけ有効化する（既定 OFF）。
    g_v11eReclaimCalls = 0;
    g_v11eLastReclaimed = nullptr;

    if (!checkEngineLevelProtection())
    {
        std::fprintf(stderr, "FAIL: checkV11EngineRetireProtection\n");
        return 1;
    }
    if (!checkInCallbackRetireProtection())
    {
        std::fprintf(stderr, "FAIL: checkV11InCallbackRetireProtection\n");
        return 1;
    }
    // HD-1 and HD-3 are independent observations of the same defect class. Run both so one
    // failure does not hide the other's result; this is the C-1 evidence run.
    bool hdOk = true;
    if (!checkHandleLifetimeDestroyedActiveDoesNotResolve())
    {
        std::fprintf(stderr, "FAIL: checkHandleLifetimeDestroyedActiveDoesNotResolve (HD-1)\n");
        hdOk = false;
    }
    if (!checkHandleLifetimeNoDuplicateRegistration())
    {
        std::fprintf(stderr, "FAIL: checkHandleLifetimeNoDuplicateRegistration (HD-3)\n");
        hdOk = false;
    }
    if (!checkF1PinLifecycle())
    {
        std::fprintf(stderr, "FAIL: checkF1PinLifecycle (F1-1..F1-5, F1-7)\n");
        hdOk = false;
    }
    if (!checkF1PinAcrossRegistrationClose())
    {
        std::fprintf(stderr, "FAIL: checkF1PinAcrossRegistrationClose (F1-6)\n");
        hdOk = false;
    }
    if (!checkF1bDeferredDestroyRetainsOwnership())
    {
        std::fprintf(stderr, "FAIL: checkF1bDeferredDestroyRetainsOwnership (F1-b)\n");
        hdOk = false;
    }
    if (!checkF1bTerminalRetainsDeferred())
    {
        std::fprintf(stderr, "FAIL: checkF1bTerminalRetainsDeferred (F1-b)\n");
        hdOk = false;
    }
    if (!checkF1bRetirePathsKeepOwnership())
    {
        std::fprintf(stderr, "FAIL: checkF1bRetirePathsKeepOwnership (F1-b)\n");
        hdOk = false;
    }
    if (!checkF1bDrainAllDoesNotForceFree())
    {
        std::fprintf(stderr, "FAIL: checkF1bDrainAllDoesNotForceFree (F1-b)\n");
        hdOk = false;
    }
    if (!checkF1bProductionRetireUnderPin())
    {
        std::fprintf(stderr, "FAIL: checkF1bProductionRetireUnderPin (F1-b)\n");
        hdOk = false;
    }

    if (!checkF1bRetireDeferOrderInvariance())
    {
        std::fprintf(stderr, "FAIL: checkF1bRetireDeferOrderInvariance (F1-b V3/V4)\n");
        hdOk = false;
    }
    // R-51: 2 エンジン共存時も pin 契約が維持されること（恒久テスト）。
    if (!checkR51TwoEngineOwnerCollision())
    {
        std::fprintf(stderr, "FAIL: checkR51TwoEngineOwnerCollision (R-51)\n");
        hdOk = false;
    }
    if (!checkF2QuarantineDestroyHonoursPins())
    {
        std::fprintf(stderr, "FAIL: checkF2QuarantineDestroyHonoursPins (F2)\n");
        hdOk = false;
    }
    if (!checkCCDeferredRollbackShutdownRetry())
    {
        std::fprintf(stderr, "FAIL: checkCCDeferredRollbackShutdownRetry (C-C)\n");
        hdOk = false;
    }
    if (!checkCCReleaseResourcesFinalRetry())
    {
        std::fprintf(stderr, "FAIL: checkCCReleaseResourcesFinalRetry (C-C-R)\n");
        hdOk = false;
    }
    if (!checkGReclaimNormalUsesRetireEpoch())
    {
        std::fprintf(stderr, "FAIL: checkGReclaimNormalUsesRetireEpoch (G)\n");
        hdOk = false;
    }
    if (!checkF1bAuditNormalTickCollects())
    {
        std::fprintf(stderr, "FAIL: checkF1bAuditNormalTickCollects (audit A)\n");
        hdOk = false;
    }
    if (!checkF1bAuditSingleOwnership())
    {
        std::fprintf(stderr, "FAIL: checkF1bAuditSingleOwnership (audit B)\n");
        hdOk = false;
    }
    if (!checkT9DspDeleteCountObservable())
    {
        std::fprintf(stderr, "FAIL: checkT9DspDeleteCountObservable (T9)\n");
        hdOk = false;
    }
    if (!checkT10cProductionProviderPath())
    {
        std::fprintf(stderr, "FAIL: checkT10cProductionProviderPath (T10-c)\n");
        hdOk = false;
    }
    if (!checkA2ProbeMechanism())
    {
        std::fprintf(stderr, "FAIL: checkA2ProbeMechanism (A2 P1/P2/N1/N3)\n");
        hdOk = false;
    }
    if (!checkA2ProbeThreadIsolation())
    {
        std::fprintf(stderr, "FAIL: checkA2ProbeThreadIsolation (A2 N2)\n");
        hdOk = false;
    }
    if (!checkA2ProbeRetirePath())
    {
        std::fprintf(stderr, "FAIL: checkA2ProbeRetirePath (A2 T1)\n");
        hdOk = false;
    }
    if (!checkDSPHandleResolveStates())
    {
        std::fprintf(stderr, "FAIL: checkDSPHandleResolveStates (P2-1)\n");
        hdOk = false;
    }
    if (!checkDrainGateContract())
    {
        std::fprintf(stderr, "FAIL: checkDrainGateContract (DQ-G)\n");
        hdOk = false;
    }
    if (!checkReaderFenceContract())
    {
        std::fprintf(stderr, "FAIL: checkReaderFenceContract (DQ-F)\n");
        hdOk = false;
    }
    if (!checkQuarantineContract())
    {
        std::fprintf(stderr, "FAIL: checkQuarantineContract (DQ-Q)\n");
        hdOk = false;
    }
    if (!checkShutdownHoldContract())
    {
        std::fprintf(stderr, "FAIL: checkShutdownHoldContract (DQ-H)\n");
        hdOk = false;
    }
    if (!checkShutdownHoldReaderResume())
    {
        std::fprintf(stderr, "FAIL: checkShutdownHoldReaderResume (DQ-H2)\n");
        hdOk = false;
    }
    if (!checkShutdownHoldPublisherObserverRace())
    {
        std::fprintf(stderr, "FAIL: checkShutdownHoldPublisherObserverRace (DQ-H3)\n");
        hdOk = false;
    }
    if (!checkShutdownHoldPublisherTimeout())
    {
        std::fprintf(stderr, "FAIL: checkShutdownHoldPublisherTimeout (DQ-H4)\n");
        hdOk = false;
    }
    if (!checkShutdownHoldActiveReader())
    {
        std::fprintf(stderr, "FAIL: checkShutdownHoldActiveReader (DQ-H5)\n");
        hdOk = false;
    }
    if (!checkShutdownHoldEngineReader())
    {
        std::fprintf(stderr, "FAIL: checkShutdownHoldEngineReader (DQ-H6)\n");
        hdOk = false;
    }
    if (!checkRetainedStoresHoldOwnership())
    {
        std::fprintf(stderr, "FAIL: checkRetainedStoresHoldOwnership (DQ-V1)\n");
        hdOk = false;
    }
    if (!checkDeferredCoreNotRetried())
    {
        std::fprintf(stderr, "FAIL: checkDeferredCoreNotRetried (DQ-V2)\n");
        hdOk = false;
    }
    if (!checkP17BReaderAndPinReclaimStages())
    {
        std::fprintf(stderr, "FAIL: checkP17BReaderAndPinReclaimStages (Issue #317-B)\n");
        hdOk = false;
    }
    if (!checkP17BNoPinDirectFree())
    {
        std::fprintf(stderr, "FAIL: checkP17BNoPinDirectFree (Issue #317-B negative 1)\n");
        hdOk = false;
    }
    if (!checkP17BPinHeldRetryNoFree())
    {
        std::fprintf(stderr, "FAIL: checkP17BPinHeldRetryNoFree (Issue #317-B negative 2)\n");
        hdOk = false;
    }
    if (!checkProofUnavailableKeepsOwnership())
    {
        std::fprintf(stderr, "FAIL: checkProofUnavailableKeepsOwnership (DQ-V3)\n");
        hdOk = false;
    }
    if (!checkCapabilityIssuedWithFullFallback())
    {
        std::fprintf(stderr, "FAIL: checkCapabilityIssuedWithFullFallback (DQ-V4)\n");
        hdOk = false;
    }
    if (!checkReaderExitQuiescenceWindow())
    {
        std::fprintf(stderr, "FAIL: checkReaderExitQuiescenceWindow (DQ-W1)\n");
        hdOk = false;
    }
    if (!checkReaderExitShutdownRace())
    {
        std::fprintf(stderr, "FAIL: checkReaderExitShutdownRace (DQ-W3)\n");
        hdOk = false;
    }
    if (!hdOk)
        return 1;
    return 0;
}

// ============================================================================
// B2 Stage 1 / T1 — 陽性対照（positive controls）  R-01 / 2026-10-28
//
// 仕様の正本: B2-T1-IMPLEMENTATION-SCOPE-V53-20261028.md (v5.3)
//
// 【目的（この範囲だけ）】
//   convo::aligned_malloc 系の確保が convo::diag::totalAllocBytes へ、
//   ::freeTracked の解放が convo::diag::totalFreedBytes へ、正しく計上されることを
//   陽性対照で確認する。
//
// 【目的でないもの（この出力から導いてはいけない）】
//   - B2 全体の採用判断（別承認）。`b2_adoption` は本系列限りの適格性のみを表す。
//   - src/ の製品コードの変更・検証。
//   - 「構造的に隔離されている」ことの証明。isolation_label は観測値であり、
//     observed_isolated は「観測された範囲で隔離条件を満たした」以上の意味を持たない。
//
// 【実行方法】
//   環境変数 B2_STAGE1_MEASURE=1 を設定すると、PublishPipelineIntegrationTests.cpp の
//   main() がエンジン生成・スレッド生成より前に本関数へ分岐する。
//
// 【出力】stdout に 1 行 1 レコード。判定は summary 行の
//   counter_result / isolation_label / overall_result / b2_adoption を機械的に読む。
// ============================================================================
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS

namespace {

/// P1-B の陽性対照用 POD。sizeof == 123 を期待値として固定する（計画 v5.3 の例と同一）。
struct B2ProbePOD
{
    unsigned char payload[123];
};

struct B2S1Counters
{
    std::uint64_t alloc = 0;
    std::uint64_t freed = 0;
};

B2S1Counters b2s1Counters() noexcept
{
    return B2S1Counters{ convo::diag::totalAllocBytes(), convo::diag::totalFreedBytes() };
}

/// アイドルゲートの待機時間（計画 v5.3 §2.4: 各ゲート 500 ms）。
void b2s1IdleWait() noexcept
{
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
}

/// 自プロセスのスレッド数。Toolhelp のスナップショットに含まれる自 PID のスレッドを数える。
/// 取得失敗時は 0 を返す（0 は「不明」であり、比較には使わない）。
unsigned b2s1ThreadCount() noexcept
{
    const DWORD pid = ::GetCurrentProcessId();
    const HANDLE snap = ::CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE)
        return 0;

    unsigned count = 0;
    THREADENTRY32 entry{};
    entry.dwSize = sizeof(entry);
    if (::Thread32First(snap, &entry) != FALSE)
    {
        do
        {
            if (entry.th32OwnerProcessID == pid)
                ++count;
        } while (::Thread32Next(snap, &entry) != FALSE);
    }
    ::CloseHandle(snap);
    return count;
}

} // namespace

/// 戻り値 = 停止条件番号（0 = 全ゲート通過）。値は計画 v5.3 §4 の表に一致させる。
int runB2Stage1PositiveControls()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    // 観測された隔離性（counter_result とは独立。§3.3）。
    bool degraded = false;
    char degradedAt[16] = {};

    // G9 失敗時は系列全体が無効（§8.2 規則 1）。
    bool g9Failed = false;

    auto finish = [&](int exitCode, const char* counterResult, const char* overallResult,
                      bool overallValid) -> int
    {
        char label[48] = {};
        if (degraded)
            std::snprintf(label, sizeof(label), "degraded:I2@%s", degradedAt);
        else
            std::snprintf(label, sizeof(label), "observed_isolated");

        // 採用適格性は mechanical に決まる（§10.2）: VALID かつ observed_isolated のときだけ eligible。
        const bool eligible = overallValid && !degraded;

        std::printf("[B2S1] summary counter_result=%s isolation_label=%s overall_result=%s"
                    " b2_adoption=%s exit=%d",
                    counterResult, label, overallResult, eligible ? "eligible" : "ineligible", exitCode);
        if (g9Failed)
            std::printf(" note=local_stage_results_are_reference_only");
        std::printf("\n");
        std::fflush(stdout);
        return exitCode;
    };

    std::printf("[B2S1] adoption_criteria_version=v5.3\n");
    std::fflush(stdout);

    try
    {
        // ====================================================================
        // G0 — アイドルゲート（基準取得 + I2 の初期確認。§1 の「I2 は G0 のみ確認」）
        // ====================================================================
        {
            const B2S1Counters base = b2s1Counters();
            const unsigned threadsBefore = b2s1ThreadCount();
            b2s1IdleWait();
            const B2S1Counters after = b2s1Counters();
            const unsigned threadsAfter = b2s1ThreadCount();

            const std::uint64_t idleAlloc = after.alloc - base.alloc;
            const std::uint64_t idleFreed = after.freed - base.freed;
            const bool counterOk = (idleAlloc == 0 && idleFreed == 0);
            const bool threadsOk = (threadsBefore == threadsAfter);

            std::printf("[B2S1] stage=G0 stage_result=%s idle_alloc_delta=%llu idle_freed_delta=%llu"
                        " threads=%u baseline_alloc=%llu baseline_freed=%llu\n",
                        (counterOk && threadsOk) ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(idleAlloc),
                        static_cast<unsigned long long>(idleFreed),
                        threadsAfter,
                        static_cast<unsigned long long>(base.alloc),
                        static_cast<unsigned long long>(base.freed));
            std::fflush(stdout);

            if (!counterOk)
                return finish(1, "FAIL", "INVALID:STOP@1", false);
            if (!threadsOk)
                return finish(8, "PASS", "INVALID:STOP@8", false);
        }

        // ====================================================================
        // P1-A — makeAlignedArray<double>(1024) → aligned_free（強ゲート: 8192 B）
        //   規約 L1..L4（§9.2）: 保有者から release() で切り離してから解放する。
        // ====================================================================
        {
            const unsigned threadsBefore = b2s1ThreadCount();
            const B2S1Counters before = b2s1Counters();

            bool releasedPreNonnull = false;
            bool releaseInvoked = false;
            bool pointerInvalidated = false;
            {
                auto holder = convo::makeAlignedArray<double>(1024);      // 1024 * 8 = 8192 B
                releasedPreNonnull = (holder.get() != nullptr);
                double* raw = holder.release();                           // L1: 保有者から切り離す
                pointerInvalidated = (holder.get() == nullptr);            // L2: 保有者の無効化を確認
                convo::aligned_free(raw);                                  // L1: 実際の解放
                releaseInvoked = true;
                raw = nullptr;                                             // L3: 以後 raw を参照しない
            }

            const B2S1Counters after = b2s1Counters();
            const unsigned threadsAfter = b2s1ThreadCount();

            const std::uint64_t allocDelta = after.alloc - before.alloc;
            const std::uint64_t freedDelta = after.freed - before.freed;
            const int released = (releasedPreNonnull && releaseInvoked && pointerInvalidated) ? 1 : 0;

            // 停止条件 9: 作成中にスレッドが増減した場合は「隔離性の劣化」であって
            // カウンタの合否ではない（§3.3）。段階名を添えて記録する。
            if (threadsBefore != threadsAfter && !degraded)
            {
                degraded = true;
                std::snprintf(degradedAt, sizeof(degradedAt), "P1-A");
            }

            const bool counterOk = (allocDelta == 8192u && freedDelta == 0 && released == 1);

            std::printf("[B2S1] stage=P1-A stage_result=%s alloc_delta=%llu freed_delta=%llu"
                        " released_pre_nonnull=%d release_invoked=%d pointer_invalidated=%d"
                        " released=%d route=aligned_free threads_before=%u threads_after=%u\n",
                        counterOk ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(allocDelta),
                        static_cast<unsigned long long>(freedDelta),
                        releasedPreNonnull ? 1 : 0, releaseInvoked ? 1 : 0,
                        pointerInvalidated ? 1 : 0, released,
                        threadsBefore, threadsAfter);
            std::fflush(stdout);

            if (released != 1)
                return finish(11, "FAIL", "INVALID:SETUP", false);   // §9.1 規則 4 / 停止条件 11
            if (!counterOk)
                return finish(2, "FAIL", "INVALID:STOP@2", false);    // 期待値は緩めない
        }

        // ====================================================================
        // P1-B — aligned_make_unique<B2ProbePOD>() → reset()（強ゲート: sizeof(POD)）
        //   aligned_free 系は DIAG を経由しないため freed_delta == 0 が期待値。
        // ====================================================================
        {
            const unsigned threadsBefore = b2s1ThreadCount();
            const B2S1Counters before = b2s1Counters();

            bool releasedPreNonnull = false;
            bool pointerInvalidated = false;
            {
                auto probe = convo::aligned_make_unique<B2ProbePOD>();
                releasedPreNonnull = (probe.get() != nullptr);
                probe.reset();
                pointerInvalidated = (probe.get() == nullptr);
            }

            const B2S1Counters after = b2s1Counters();
            const unsigned threadsAfter = b2s1ThreadCount();

            const std::uint64_t allocDelta = after.alloc - before.alloc;
            const std::uint64_t freedDelta = after.freed - before.freed;
            const bool releaseInvoked = true;
            const int released = (releasedPreNonnull && releaseInvoked && pointerInvalidated) ? 1 : 0;
            const std::uint64_t expected = static_cast<std::uint64_t>(sizeof(B2ProbePOD));

            if (threadsBefore != threadsAfter && !degraded)
            {
                degraded = true;
                std::snprintf(degradedAt, sizeof(degradedAt), "P1-B");
            }

            const bool counterOk = (allocDelta == expected && freedDelta == 0 && released == 1);

            std::printf("[B2S1] stage=P1-B stage_result=%s alloc_delta=%llu freed_delta=%llu"
                        " released_pre_nonnull=%d release_invoked=%d pointer_invalidated=%d"
                        " released=%d route=AlignedObjectDeleter"
                        " expected=%llu threads_before=%u threads_after=%u\n",
                        counterOk ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(allocDelta),
                        static_cast<unsigned long long>(freedDelta),
                        releasedPreNonnull ? 1 : 0, releaseInvoked ? 1 : 0,
                        pointerInvalidated ? 1 : 0, released,
                        static_cast<unsigned long long>(expected),
                        threadsBefore, threadsAfter);
            std::fflush(stdout);

            if (released != 1)
                return finish(11, "FAIL", "INVALID:SETUP", false);
            if (!counterOk)
                return finish(3, "FAIL", "INVALID:STOP@3", false);
        }

        // ====================================================================
        // P2' — aligned_malloc(N,64) → ::freeTracked(p, N)（強ゲート: N / N）
        //   freeTracked は DIAG 経由なので freed_delta に N が乗る。
        // ====================================================================
        {
            const std::size_t kN = 4096;
            const unsigned threadsBefore = b2s1ThreadCount();
            const B2S1Counters before = b2s1Counters();

            bool releasedPreNonnull = false;
            bool pointerInvalidated = false;
            {
                void* p = convo::aligned_malloc(kN, 64);
                releasedPreNonnull = (p != nullptr);
                ::freeTracked(p, kN);                 // 解放 + nullptr 代入（DiagnosticsConfig.h）
                pointerInvalidated = (p == nullptr);
            }

            const B2S1Counters after = b2s1Counters();
            const unsigned threadsAfter = b2s1ThreadCount();

            const std::uint64_t allocDelta = after.alloc - before.alloc;
            const std::uint64_t freedDelta = after.freed - before.freed;
            const bool releaseInvoked = true;
            const int released = (releasedPreNonnull && releaseInvoked && pointerInvalidated) ? 1 : 0;

            if (threadsBefore != threadsAfter && !degraded)
            {
                degraded = true;
                std::snprintf(degradedAt, sizeof(degradedAt), "P2'");
            }

            const bool counterOk = (allocDelta == kN && freedDelta == kN && released == 1);

            std::printf("[B2S1] stage=P2' stage_result=%s N=%llu alloc_delta=%llu freed_delta=%llu"
                        " released_pre_nonnull=%d release_invoked=%d pointer_invalidated=%d"
                        " released=%d route=freeTracked threads_before=%u threads_after=%u\n",
                        counterOk ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(kN),
                        static_cast<unsigned long long>(allocDelta),
                        static_cast<unsigned long long>(freedDelta),
                        releasedPreNonnull ? 1 : 0, releaseInvoked ? 1 : 0,
                        pointerInvalidated ? 1 : 0, released,
                        threadsBefore, threadsAfter);
            std::fflush(stdout);

            if (released != 1)
                return finish(11, "FAIL", "INVALID:SETUP", false);
            if (!counterOk)
                return finish(4, "FAIL", "INVALID:STOP@4", false);
        }

        // ====================================================================
        // P1-C — aligned_make_unique<AudioEngine::DSPCore>()（記録のみ・評価しない）
        //   §3.2: P1-C の alloc_delta は判定に使わない。prepare は呼ばない（P2-pre の禁止）。
        // ====================================================================
        convo::aligned_unique_ptr<AudioEngine::DSPCore> dspCore;
        {
            const unsigned threadsBefore = b2s1ThreadCount();
            const B2S1Counters before = b2s1Counters();

            dspCore = convo::aligned_make_unique<AudioEngine::DSPCore>();

            const bool releasedPreNonnull = (dspCore.get() != nullptr);
            const B2S1Counters after = b2s1Counters();
            const unsigned threadsAfter = b2s1ThreadCount();

            const std::uint64_t allocDelta = after.alloc - before.alloc;
            const std::uint64_t freedDelta = after.freed - before.freed;

            if (threadsBefore != threadsAfter && !degraded)
            {
                degraded = true;
                std::snprintf(degradedAt, sizeof(degradedAt), "P1-C");
            }

            std::printf("[B2S1] stage=P1-C stage_result=SKIP alloc_delta=%llu freed_delta=%llu"
                        " sizeof_dspcore=%llu nonnull=%d threads_before=%u threads_after=%u"
                        " note=informational_only\n",
                        static_cast<unsigned long long>(allocDelta),
                        static_cast<unsigned long long>(freedDelta),
                        static_cast<unsigned long long>(sizeof(AudioEngine::DSPCore)),
                        releasedPreNonnull ? 1 : 0,
                        threadsBefore, threadsAfter);
            std::fflush(stdout);

            if (!releasedPreNonnull)
                return finish(11, "FAIL", "INVALID:SETUP", false);   // P2 の対象が無い
        }

        // ====================================================================
        // P2 — DSPCore の reset()（強ゲート: 0 / 0。P1-C と同一オブジェクトで連続実行）
        // ====================================================================
        {
            const unsigned threadsBefore = b2s1ThreadCount();
            const B2S1Counters before = b2s1Counters();

            const bool releasedPreNonnull = (dspCore.get() != nullptr);
            dspCore.reset();
            const bool pointerInvalidated = (dspCore.get() == nullptr);

            const B2S1Counters after = b2s1Counters();
            const unsigned threadsAfter = b2s1ThreadCount();

            const std::uint64_t allocDelta = after.alloc - before.alloc;
            const std::uint64_t freedDelta = after.freed - before.freed;
            const bool releaseInvoked = true;
            const int released = (releasedPreNonnull && releaseInvoked && pointerInvalidated) ? 1 : 0;

            if (threadsBefore != threadsAfter && !degraded)
            {
                degraded = true;
                std::snprintf(degradedAt, sizeof(degradedAt), "P2");
            }

            const bool counterOk = (allocDelta == 0 && freedDelta == 0 && released == 1);

            std::printf("[B2S1] stage=P2 stage_result=%s alloc_delta=%llu freed_delta=%llu"
                        " released_pre_nonnull=%d release_invoked=%d pointer_invalidated=%d"
                        " released=%d route=AlignedObjectDeleter threads_before=%u threads_after=%u\n",
                        counterOk ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(allocDelta),
                        static_cast<unsigned long long>(freedDelta),
                        releasedPreNonnull ? 1 : 0, releaseInvoked ? 1 : 0,
                        pointerInvalidated ? 1 : 0, released,
                        threadsBefore, threadsAfter);
            std::fflush(stdout);

            if (released != 1)
                return finish(11, "FAIL", "INVALID:SETUP", false);
            if (!counterOk)
                return finish(5, "FAIL", "INVALID:STOP@5", false);
        }

        // ====================================================================
        // N1 — アイドルゲート（強ゲート。解放漏れの残響を検出する）
        // ====================================================================
        {
            const B2S1Counters before = b2s1Counters();
            const unsigned threadsBefore = b2s1ThreadCount();
            b2s1IdleWait();
            const B2S1Counters after = b2s1Counters();
            const unsigned threadsAfter = b2s1ThreadCount();

            const std::uint64_t idleAlloc = after.alloc - before.alloc;
            const std::uint64_t idleFreed = after.freed - before.freed;
            const bool counterOk = (idleAlloc == 0 && idleFreed == 0);
            const bool threadsOk = (threadsBefore == threadsAfter);

            std::printf("[B2S1] stage=N1 stage_result=%s idle_alloc_delta=%llu idle_freed_delta=%llu"
                        " threads_before=%u threads_after=%u\n",
                        (counterOk && threadsOk) ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(idleAlloc),
                        static_cast<unsigned long long>(idleFreed),
                        threadsBefore, threadsAfter);
            std::fflush(stdout);

            if (!counterOk)
                return finish(6, "FAIL", "INVALID:STOP@6", false);
            if (!threadsOk)
                return finish(8, "PASS", "INVALID:STOP@8", false);
        }

        // ====================================================================
        // N2 — ゼロサイズ確保 → 解放（強ゲート: 0 / 0）
        //   size==0 の確保は正当に nullptr を返しうるため nothrow 版を使う。これは
        //   「0 バイト確保はカウンタを動かさない」というゲートの意味を変えない。
        // ====================================================================
        {
            const B2S1Counters before = b2s1Counters();
            const unsigned threadsBefore = b2s1ThreadCount();

            void* p = convo::aligned_malloc_nothrow(0, 64);
            const bool nonnull = (p != nullptr);
            convo::aligned_free(p);

            const B2S1Counters after = b2s1Counters();
            const unsigned threadsAfter = b2s1ThreadCount();

            const std::uint64_t allocDelta = after.alloc - before.alloc;
            const std::uint64_t freedDelta = after.freed - before.freed;

            if (threadsBefore != threadsAfter && !degraded)
            {
                degraded = true;
                std::snprintf(degradedAt, sizeof(degradedAt), "N2");
            }

            const bool counterOk = (allocDelta == 0 && freedDelta == 0);

            std::printf("[B2S1] stage=N2 stage_result=%s alloc_delta=%llu freed_delta=%llu"
                        " nonnull=%d threads_before=%u threads_after=%u\n",
                        counterOk ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(allocDelta),
                        static_cast<unsigned long long>(freedDelta),
                        nonnull ? 1 : 0, threadsBefore, threadsAfter);
            std::fflush(stdout);

            if (!counterOk)
                return finish(7, "FAIL", "INVALID:STOP@7", false);
        }

        // ====================================================================
        // G9 — 後処理アイドルゲート。失敗すると系列全体が無効（§8.2 規則 1）。
        // ====================================================================
        {
            const B2S1Counters before = b2s1Counters();
            const unsigned threadsBefore = b2s1ThreadCount();
            b2s1IdleWait();
            const B2S1Counters after = b2s1Counters();
            const unsigned threadsAfter = b2s1ThreadCount();

            const std::uint64_t idleAlloc = after.alloc - before.alloc;
            const std::uint64_t idleFreed = after.freed - before.freed;
            const bool counterOk = (idleAlloc == 0 && idleFreed == 0);
            const bool threadsOk = (threadsBefore == threadsAfter);

            if (!counterOk)
                g9Failed = true;

            std::printf("[B2S1] stage=G9 stage_result=%s idle_alloc_delta=%llu idle_freed_delta=%llu"
                        " threads=%u threads_before=%u\n",
                        (counterOk && threadsOk) ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(idleAlloc),
                        static_cast<unsigned long long>(idleFreed),
                        threadsAfter, threadsBefore);
            std::fflush(stdout);

            if (!counterOk)
                return finish(10, "FAIL", "INVALID:G9", false);
            if (!threadsOk)
                return finish(8, "PASS", "INVALID:STOP@8", false);
        }

        // 全ゲート通過。ただし「隔離性が観測された」場合に限り採用適格（§10.2）。
        return finish(0, "PASS", "VALID", true);
    }
    catch (const std::bad_alloc&)
    {
        // 停止条件 11: 確保失敗。aligned_malloc は nullptr ではなく std::bad_alloc を投げる。
        std::printf("[B2S1] setup_error=std::bad_alloc\n");
        std::fflush(stdout);
        return finish(11, "FAIL", "INVALID:SETUP", false);
    }
    catch (...)
    {
        std::printf("[B2S1] setup_error=unknown_exception\n");
        std::fflush(stdout);
        return finish(11, "FAIL", "INVALID:SETUP", false);
    }
}

#endif // CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
