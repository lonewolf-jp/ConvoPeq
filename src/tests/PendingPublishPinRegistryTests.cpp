//==============================================================================
// PendingPublishPinRegistryTests.cpp
//
// Phase 5 Gate 2B (2026-11-28 Owner 承認):
//   T-1 PendingPublishPinRegistry の所有権・容量・回収
//   T-2 Timer ソース契約（pin 先取り・registry 登録が enqueue より前・receipt 待ちが無い）
//   T-3 Shutdown 契約（join 成功で drainAllForShutdown / 失敗では解放しない）
//   T-4 メンバ宣言順序（PIN-4）
//   T-5 実行時 harness（receipt 解放・shutdown 回収・容量拒否・非ブロッキング確認）
//   追加: Shutdown / Enqueue 競合（registry drain と insert の競合で二重解放しない）
//
// 目的: Receipt timeout を Pin の解放条件にしない、という Gate 2B の寿命契約を固定する。
//       Pin は (1) completion watermark 到達、(2) shutdownCoordinatorLoop の join 成功、の
//       2 つだけで解放する。timeout という概念は持たない。
//
// 本試験は S1（idle publish による fading 状態の上書き）を解決したとは主張しない。
// Pin は DSP の寿命だけを守り、Publication の順序は保証しない（B2s は独立課題）。
//==============================================================================

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "audioengine/AudioEngine.h"

#ifndef CONVOPEQ_REPO_ROOT
#error "CONVOPEQ_REPO_ROOT must be defined by the build (repository root path)"
#endif

namespace
{
int g_failures = 0;

void check (bool cond, const char* what)
{
    std::printf ("  %s: %s\n", cond ? "ok  " : "FAIL", what);

    if (! cond)
        ++g_failures;
}

using Registry = AudioEngine::PendingPublishPinRegistry;
using Waiter   = AudioEngine::PublishReceiptWaiter;
using Pin      = convo::isr::DSPHandlePin;
using Seq      = convo::isr::PublicationSequenceId;

// 実物の DSPHandleRuntime から pin を作る。DSP 本体は不要（pin は slot と世代だけを見る）。
// 宣言順序: pool → registry。registry が先に破棄され、runtime 破棄後に pin を触らない。
struct PinPool
{
    convo::isr::DSPHandleRuntime runtime;
    std::vector<convo::isr::DSPHandle> handles;

    explicit PinPool (int count)
    {
        handles.reserve (static_cast<std::size_t> (count));

        for (int i = 0; i < count; ++i)
        {
            void* const fake = reinterpret_cast<void*> (
                static_cast<std::uintptr_t> (0x10000u) + static_cast<std::uintptr_t> (i) * 0x100u);
            handles.push_back (runtime.create (fake));
        }
    }

    [[nodiscard]] Pin pin (int index) { return runtime.tryPin (handles[static_cast<std::size_t> (index)]); }

    [[nodiscard]] std::uint32_t pinned (int index) const
    {
        return runtime.pinnedCount (handles[static_cast<std::size_t> (index)].slot);
    }
};

// ---- T-1: tryInsert 成功で所有権が移る ----
void checkInsertMovesOwnership()
{
    PinPool pool (1);
    Registry registry;

    auto pin = pool.pin (0);
    check (static_cast<bool> (pin), "T-1 pin acquired from DSPHandleRuntime");
    check (registry.tryInsert (1, pin), "T-1 tryInsert(1) succeeds");
    check (! pin, "T-1 tryInsert moves the pin (caller no longer owns it)");
    check (registry.pendingCount() == 1u, "T-1 pendingCount == 1");
    check (pool.pinned (0) == 1u, "T-1 the DSP slot stays pinned exactly once");

    const auto counters = registry.counters();
    check (counters.inserted == 1u && counters.maxPending == 1u, "T-1 counters record inserted/maxPending");

    registry.drainAllForShutdown();
    check (pool.pinned (0) == 0u, "T-1 drainAllForShutdown releases the pin");
}

// ---- T-1: 容量 8 と 9 件目の所有権維持 ----
void checkCapacityAndOwnershipOnReject()
{
    PinPool pool (9);
    Registry registry;

    for (int i = 0; i < 8; ++i)
    {
        auto pin = pool.pin (i);
        check (registry.tryInsert (static_cast<Seq> (i + 1), pin), "T-1 tryInsert within capacity 8 succeeds");
    }

    auto ninth = pool.pin (8);
    check (! registry.tryInsert (9, ninth), "T-1 the 9th tryInsert is rejected");
    check (static_cast<bool> (ninth), "T-1 rejected insert keeps pin ownership with the caller");
    check (registry.pendingCount() == 8u, "T-1 pendingCount stays at capacity 8");
    check (pool.pinned (8) == 1u, "T-1 the rejected pin is still held by the caller");

    const auto counters = registry.counters();
    check (counters.rejectedFull == 1u, "T-1 rejectedFull == 1");

    ninth = Pin {};
    check (pool.pinned (8) == 0u, "T-1 the rejected pin is released by its owner");

    registry.drainAllForShutdown();
    check (pool.pinned (0) == 0u && pool.pinned (7) == 0u, "T-1 shutdown releases the registered pins");
}

// ---- T-1: remove と二重 remove ----
void checkRemoveIsIdempotent()
{
    PinPool pool (1);
    Registry registry;

    auto pin = pool.pin (0);
    check (registry.tryInsert (7, pin), "T-1 tryInsert(7) succeeds");

    registry.remove (7);
    check (registry.pendingCount() == 0u, "T-1 remove(7) clears the entry");
    check (pool.pinned (0) == 0u, "T-1 remove(7) releases the pin");

    registry.remove (7);
    check (registry.pendingCount() == 0u, "T-1 a second remove(7) is a no-op");

    const auto counters = registry.counters();
    check (counters.removedByEnqueueFailure == 1u, "T-1 double remove does not double count");
}

// ---- T-1: drainCompletedNonRt は完了済みだけを回収する ----
void checkDrainCompletedOnly()
{
    PinPool pool (3);
    Registry registry;

    for (int i = 0; i < 3; ++i)
    {
        auto pin = pool.pin (i);
        check (registry.tryInsert (static_cast<Seq> (11 + i), pin), "T-1 insert 3 pending pins");
    }

    const auto removed = registry.drainCompletedNonRt ([](Seq seq) { return seq == 12; });
    check (removed == 1u, "T-1 drainCompletedNonRt removes only the completed seq");
    check (registry.pendingCount() == 2u, "T-1 two pins remain pending");
    check (pool.pinned (0) == 1u && pool.pinned (1) == 0u && pool.pinned (2) == 1u,
           "T-1 only the completed pin's DSP slot is released");

    registry.drainAllForShutdown();
    check (pool.pinned (0) == 0u && pool.pinned (1) == 0u && pool.pinned (2) == 0u,
           "T-1 shutdown drains the remaining pins");
}

// ---- T-1 / T-3: shutdown 後の登録拒否 ----
void checkShutdownRejectsNewInsert()
{
    PinPool pool (2);
    Registry registry;

    auto first = pool.pin (0);
    check (registry.tryInsert (21, first), "T-3 tryInsert before shutdown succeeds");
    registry.drainAllForShutdown();
    check (registry.pendingCount() == 0u, "T-3 drainAllForShutdown empties the registry");

    auto second = pool.pin (1);
    check (! registry.tryInsert (22, second), "T-3 tryInsert after shutdown is rejected");
    check (static_cast<bool> (second), "T-3 rejected pin stays owned by the caller");

    const auto before = registry.counters();
    registry.drainAllForShutdown();
    const auto after = registry.counters();
    check (after.releasedByShutdown == before.releasedByShutdown, "T-3 a second drainAllForShutdown is idempotent");
    check (after.rejectedShutdown == 1u, "T-3 rejectedShutdown == 1");
}

// ---- T-5: receipt watermark による解放（timeout ではない） ----
void checkReceiptDrivenRelease()
{
    PinPool pool (2);
    Registry registry;
    Waiter waiter;

    auto pin0 = pool.pin (0);
    auto pin1 = pool.pin (1);
    check (registry.tryInsert (101, pin0), "T-5 insert seq 101");
    check (registry.tryInsert (102, pin1), "T-5 insert seq 102");

    check (! waiter.waitFor (101, 0), "T-5 waitFor(101, 0) is false before completion");
    registry.drainCompletedNonRt ([&waiter](Seq seq) { return waiter.waitFor (seq, 0); });
    check (registry.pendingCount() == 2u, "T-5 nothing is released before the watermark");

    waiter.complete (101);
    registry.drainCompletedNonRt ([&waiter](Seq seq) { return waiter.waitFor (seq, 0); });
    check (registry.pendingCount() == 1u, "T-5 the completed seq releases exactly one pin");
    check (pool.pinned (0) == 0u && pool.pinned (1) == 1u,
           "T-5 receipt release touches only the completed pin's DSP slot");

    waiter.complete (102);
    registry.drainCompletedNonRt ([&waiter](Seq seq) { return waiter.waitFor (seq, 0); });
    check (registry.pendingCount() == 0u, "T-5 the second watermark releases the last pin");
}

// ---- 非ブロッキング確認（waitFor(seq, 0)） ----
void checkWaitForZeroIsNonBlocking()
{
    Waiter waiter;

    constexpr int kIterations = 200000;
    const auto start = std::chrono::steady_clock::now();
    int completed = 0;

    for (int i = 0; i < kIterations; ++i)
        if (waiter.waitFor (1, 0))
            ++completed;

    const auto elapsedMs = std::chrono::duration<double, std::milli> (
        std::chrono::steady_clock::now() - start).count();

    check (completed == 0, "T-5 waitFor(1, 0) does not report an incomplete seq as completed");
    std::printf ("       200000 x waitFor(seq, 0): %.1f ms\n", elapsedMs);
    check (elapsedMs < 5000.0, "T-5 waitFor(seq, 0) completes without sleeping or waiting");

    waiter.complete (1);
    check (waiter.waitFor (1, 0), "T-5 waitFor(1, 0) is true after completion");

    // timeout > 0 の経路は実際に待つ（timeout 0 が待っていないことの対照）。
    std::atomic<bool> finished { false };
    bool blockedResult = false;
    std::thread blocked ([&waiter, &finished, &blockedResult]
    {
        blockedResult = waiter.waitFor (2, 5000);
        finished.store (true, std::memory_order_release);
    });

    std::this_thread::sleep_for (std::chrono::milliseconds (30));
    check (! finished.load (std::memory_order_acquire), "T-5 waitFor(2, 5000) blocks while the seq is incomplete");
    waiter.complete (2);
    blocked.join();
    check (blockedResult && finished.load (std::memory_order_acquire),
           "T-5 waitFor(timeout>0) returns true once completion is published");
}

// ---- Shutdown / Enqueue 競合: drain と insert の競合で二重解放しない ----
void checkShutdownInsertCompetition()
{
    PinPool pool (8);
    Registry registry;

    std::atomic<bool> stop { false };
    std::atomic<int> inserted { 0 };
    std::atomic<int> rejectedByShutdown { 0 };

    std::thread producer ([&]
    {
        for (int i = 0; i < 200000 && ! stop.load (std::memory_order_acquire); ++i)
        {
            auto pin = pool.pin (i % 8);

            if (! pin)
                continue;

            const Seq seq = static_cast<Seq> (i + 1);

            if (registry.tryInsert (seq, pin))
                inserted.fetch_add (1, std::memory_order_release);
            else
                rejectedByShutdown.fetch_add (1, std::memory_order_release);
            // insert 失敗時は pin が呼び出し側に残り、スコープ終了で解放される（所有権を失わない）。
        }
    });

    // 途中で shutdown 相当の全件回収を 1 回だけ実行する。
    std::this_thread::sleep_for (std::chrono::milliseconds (2));
    registry.drainAllForShutdown();
    stop.store (true, std::memory_order_release);
    producer.join();

    check (registry.pendingCount() == 0u, "T-5 drainAllForShutdown leaves no pending pin");
    check (rejectedByShutdown.load (std::memory_order_acquire) > 0,
           "T-5 inserts after the drain are rejected");

    for (int i = 0; i < 8; ++i)
        check (pool.pinned (i) == 0u, "T-5 every DSP slot is unpinned after the competition");

    const auto counters = registry.counters();
    check (counters.inserted == static_cast<std::uint64_t> (inserted.load (std::memory_order_acquire)),
           "T-5 all successful inserts are counted");
    check (counters.inserted
               == counters.releasedByReceipt + counters.releasedByShutdown + counters.removedByEnqueueFailure,
           "T-5 no pin is lost or double released (inserted == released + removed)");
}

// ---- 追加: drain と insert の同時実行で所有権が壊れない ----
void checkConcurrentInsertAndDrain()
{
    PinPool pool (8);
    Registry registry;

    std::atomic<bool> stop { false };
    std::atomic<int> inserted { 0 };

    std::thread producer ([&]
    {
        for (int i = 0; i < 20000 && ! stop.load (std::memory_order_acquire); ++i)
        {
            auto pin = pool.pin (i % 8);

            if (! pin)
                continue;

            if (registry.tryInsert (static_cast<Seq> (i + 1), pin))
                inserted.fetch_add (1, std::memory_order_release);
        }
    });

    for (int i = 0; i < 200; ++i)
    {
        registry.drainCompletedNonRt ([](Seq) { return true; });
        std::this_thread::sleep_for (std::chrono::microseconds (500));
    }

    stop.store (true, std::memory_order_release);
    producer.join();

    registry.drainCompletedNonRt ([](Seq) { return true; });
    registry.drainAllForShutdown();

    check (registry.pendingCount() == 0u, "T-5 concurrent drain leaves no pending pin");

    for (int i = 0; i < 8; ++i)
        check (pool.pinned (i) == 0u, "T-5 concurrent drain leaves no DSP slot pinned");

    const auto counters = registry.counters();
    check (counters.inserted == static_cast<std::uint64_t> (inserted.load (std::memory_order_acquire)),
           "T-5 concurrent drain counts every insert");
    check (counters.inserted
               == counters.releasedByReceipt + counters.releasedByShutdown + counters.removedByEnqueueFailure,
           "T-5 concurrent drain does not lose or double release a pin");
}

// ---- ソース契約ヘルパ ----
std::string readSource (const char* relativePath)
{
    const std::string path = std::string (CONVOPEQ_REPO_ROOT) + "/" + relativePath;
    std::FILE* file = std::fopen (path.c_str(), "rb");

    if (file == nullptr)
        return {};

    std::string text;
    char buffer[4096];
    std::size_t read = 0;

    while ((read = std::fread (buffer, 1, sizeof (buffer), file)) > 0)
        text.append (buffer, read);

    std::fclose (file);
    return text;
}

// コメントと文字列を空白へ潰す（brace 対応付けをコメント内の記号で壊さないため）。
std::string stripCommentsAndStrings (const std::string& text)
{
    std::string out = text;
    std::size_t i = 0;

    while (i < out.size())
    {
        if (out[i] == '/' && i + 1 < out.size() && out[i + 1] == '/')
        {
            while (i < out.size() && out[i] != '\n')
                out[i++] = ' ';
        }
        else if (out[i] == '/' && i + 1 < out.size() && out[i + 1] == '*')
        {
            out[i++] = ' ';
            out[i++] = ' ';

            while (i + 1 < out.size() && ! (out[i] == '*' && out[i + 1] == '/'))
                out[i++] = ' ';

            if (i + 1 < out.size())
            {
                out[i++] = ' ';
                out[i++] = ' ';
            }
        }
        else if (out[i] == '"' || out[i] == '\'')
        {
            const char quote = out[i];
            out[i++] = ' ';

            while (i < out.size())
            {
                if (out[i] == '\\' && i + 1 < out.size())
                {
                    out[i++] = ' ';
                    out[i++] = ' ';
                    continue;
                }

                const bool done = (out[i] == quote);
                out[i++] = ' ';

                if (done)
                    break;
            }
        }
        else
        {
            ++i;
        }
    }

    return out;
}

std::string extractFunctionBody (const std::string& rawSource, const char* signature)
{
    const std::string source = stripCommentsAndStrings (rawSource);
    const std::size_t signatureAt = source.find (signature);

    if (signatureAt == std::string::npos)
        return {};

    const std::size_t open = source.find ('{', signatureAt);

    if (open == std::string::npos)
        return {};

    int depth = 0;

    for (std::size_t i = open; i < source.size(); ++i)
    {
        if (source[i] == '{')
            ++depth;
        else if (source[i] == '}')
        {
            --depth;

            if (depth == 0)
                return source.substr (open, i - open + 1);
        }
    }

    return {};
}

std::size_t position (const std::string& text, const char* needle)
{
    return text.find (needle);
}

// ---- T-2: Timer ソース契約 ----
void checkTimerSourceContract()
{
    const auto timer = readSource ("src/audioengine/AudioEngine.Timer.cpp");
    check (! timer.empty(), "T-2 AudioEngine.Timer.cpp is readable");

    const auto body = extractFunctionBody (timer, "void AudioEngine::timerCallback()");
    check (! body.empty(), "T-2 timerCallback body is found");

    check (position (body, "commitRuntimePublication") == std::string::npos,
           "T-2 timerCallback does not call commitRuntimePublication");
    check (body.find ("waitForPublishReceipt(seq, 0)") != std::string::npos,
           "T-2 waitForPublishReceipt(seq, 0) is the completion predicate");
    check (body.find ("waitForPublishReceipt(") == body.rfind ("waitForPublishReceipt("),
           "T-2 waitForPublishReceipt is used only by the registry completion predicate");

    const auto pinAt   = position (body, "auto pin = tryPinDSPHandle");
    const auto buildAt = position (body, "worldBuilder.buildRuntimePublishWorld");
    check (pinAt != std::string::npos && buildAt != std::string::npos && pinAt < buildAt,
           "T-2 the pin is acquired before Build");

    const auto insertAt  = position (body, "pendingPublishPins_.tryInsert");
    const auto enqueueAt = position (body, "enqueueRuntimePublicationFireAndForget");
    check (insertAt != std::string::npos && enqueueAt != std::string::npos && insertAt < enqueueAt,
           "T-2 registry insertion precedes Enqueue");

    // ★ Issue #328 候補1A: Enqueue 失敗時の registry remove は facade が Lease 内で
    //   実行する cleanup callback に移った（タイマー本体の直接 remove ではない）。
    check (body.find ("cleanupFn") != std::string::npos
                && body.find ("registry->remove(c->seq)") != std::string::npos,
           "T-2 an Enqueue failure removes the registry entry inside Lease");
    check (body.find ("const bool identityOk = view.worldPresent") != std::string::npos,
           "T-2 identityOk includes view.worldPresent");
    check (body.find ("mtTimerFadeTagId_") != std::string::npos
               && body.find ("mtTimerCleanupTagId_") != std::string::npos
               && body.find ("mtTimerDiagTagId_") != std::string::npos,
           "T-2 Guard B / C / D use their own reader tags");
}

// ---- T-3: Shutdown 契約 ----
void checkShutdownSourceContract()
{
    const auto threading = readSource ("src/audioengine/AudioEngine.Threading.cpp");
    check (! threading.empty(), "T-3 AudioEngine.Threading.cpp is readable");

    const auto body = extractFunctionBody (threading, "void AudioEngine::shutdownCoordinatorLoop()");
    check (! body.empty(), "T-3 shutdownCoordinatorLoop body is found");

    const auto stopAt     = position (body, "coordinatorLoop_->stopLoop()");
    const auto joinedAt   = position (body, "if (joined)");
    const auto drainAt    = position (body, "pendingPublishPins_.drainAllForShutdown()");
    check (stopAt != std::string::npos && joinedAt != std::string::npos
               && drainAt != std::string::npos && stopAt < joinedAt && joinedAt < drainAt,
           "T-3 join success drains all pending pins");

    // join 失敗の else 分岐には drain が無い（解放しない）。
    const auto elseOfJoined = body.find ("else", joinedAt);
    const auto resetAt      = body.find ("coordinatorLoop_.reset()", joinedAt);
    check (elseOfJoined != std::string::npos && resetAt != std::string::npos
               && drainAt < elseOfJoined && elseOfJoined < resetAt,
           "T-3 the join result is checked before the loop is reset");
    check (elseOfJoined != std::string::npos
               && body.find ("drainAllForShutdown", elseOfJoined) >= resetAt,
           "T-3 the join failure branch retains the pins (no release)");
    check (body.find ("juce::Logger::writeToLog", elseOfJoined) != std::string::npos
               && body.find ("juce::Logger::writeToLog", elseOfJoined) < resetAt,
           "T-3 the join failure branch logs the retained pins");

    // 既に停止済みの else 分岐でも回収する。
    const auto outerElse = body.rfind ("else");
    check (outerElse != std::string::npos && outerElse > resetAt
               && body.find ("pendingPublishPins_.drainAllForShutdown()", outerElse) != std::string::npos,
           "T-3 the already-stopped branch also drains");
}

// ---- T-4: メンバ宣言順序 ----
void checkMemberOrder()
{
    const auto header = readSource ("src/audioengine/AudioEngine.h");
    check (! header.empty(), "T-4 AudioEngine.h is readable");

    const auto runtimeAt  = position (header, "convo::isr::DSPHandleRuntime dspHandleRuntime_;");
    const auto registryAt = position (header, "PendingPublishPinRegistry pendingPublishPins_;");
    check (runtimeAt != std::string::npos && registryAt != std::string::npos && runtimeAt < registryAt,
           "T-4 pendingPublishPins_ is declared after dspHandleRuntime_ (PIN-4 destruction order)");
}

} // namespace

int main()
{
    std::printf ("== PendingPublishPinRegistryTests (Phase 5 Gate 2B) ==\n");

    checkInsertMovesOwnership();
    checkCapacityAndOwnershipOnReject();
    checkRemoveIsIdempotent();
    checkDrainCompletedOnly();
    checkShutdownRejectsNewInsert();
    checkReceiptDrivenRelease();
    checkWaitForZeroIsNonBlocking();
    checkShutdownInsertCompetition();
    checkConcurrentInsertAndDrain();
    checkTimerSourceContract();
    checkShutdownSourceContract();
    checkMemberOrder();

    if (g_failures != 0)
    {
        std::printf ("FAILED: %d check(s)\n", g_failures);
        return 1;
    }

    std::printf ("All PendingPublishPinRegistry checks passed.\n");
    return 0;
}
