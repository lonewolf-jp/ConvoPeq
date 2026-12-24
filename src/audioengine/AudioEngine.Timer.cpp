#include <JuceHeader.h>
#include "AudioEngine.h"
#include "RetireScanThreadScope.h"        // ★ Phase 4B: scanThread の保存・復元
#include "DiagnosticsConfig.h"
#include "core/RuntimeReaderContext.h"
#include "RuntimeBuilder.h"
#include "RuntimePublicationOrchestrator.h"
#include "DSPLifetimeManager.h"
#include "../NoiseShaperLearner.h"
#include "core/TimeUtils.h"  // ★ Work39: Restore Learner Rollback 用
#include "AtomicAccess.h"
#include <string>
#include <mutex>

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
// ★ PR-2: PRIVATE test-only seams（AudioEngine のレイアウトには影響しない）。
#include "../tests/AudioEngineHarness/IdlePublishDrainTestSeam.h"
#include "../tests/AudioEngineHarness/IdlePublishAttemptTestSeam.h"
#endif

// windows.h: SetThreadAffinityMask, SetPriorityClass, SetThreadPriority 用
#include <windows.h>

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

namespace {

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
juce::String diagPrefix(uint64_t currentGeneration)
{
    const auto now = juce::Time::getCurrentTime();
    const auto timestamp = now.formatted("%H:%M:%S.")
        + juce::String(now.getMilliseconds()).paddedLeft('0', 3);
    const auto us = convo::getCurrentTimeUs();
    return "[" + timestamp + "]"
        + " Gen=" + juce::String(static_cast<juce::int64>(currentGeneration))
        + " Us=" + juce::String(static_cast<juce::int64>(us));
}

// ★ [work62] BlockTimingStats — ブロック別実行時間の集計用（24 bytes）
struct BlockTimingStats {
    uint64_t sumUs = 0;
    uint64_t maxUs = 0;
    uint64_t count = 0;
    void addSample(uint64_t elapsed) noexcept {
        sumUs += elapsed;
        if (elapsed > maxUs) maxUs = elapsed;
        ++count;
    }
};

// ★ [work62] ScopedBlockTimer — RAII でブロック実行時間を計測
struct ScopedBlockTimer {
    BlockTimingStats* stats;
    uint64_t* outElapsed;
    uint64_t startUs;
    ScopedBlockTimer(BlockTimingStats* s, uint64_t* out = nullptr) noexcept
        : stats(s), outElapsed(out), startUs(convo::getCurrentTimeUs()) {}
    ~ScopedBlockTimer() noexcept {
        if (stats != nullptr) {
            const uint64_t elapsed = convo::getCurrentTimeUs() - startUs;
            stats->addSample(elapsed);
            if (outElapsed != nullptr)
                *outElapsed = elapsed;
        }
    }
};

#endif // CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS

// ★ [work62] asyncSink: LogEntry + LockFreeRingBuffer + 非同期Logger
#pragma warning(push)
#pragma warning(disable : 4324) // C4324: alignas(64) による意図的なパディングを許容
struct alignas(64) LogEntry {
    uint16_t length;
    char text[254];
};
#pragma warning(pop)
static_assert(std::is_trivially_copyable_v<LogEntry>,
    "LogEntry must be trivially copyable for LockFreeRingBuffer");
static_assert(sizeof(LogEntry) == 256, "LogEntry size mismatch");

static constexpr size_t kLogBufferCapacity = 4096;
static LockFreeRingBuffer<LogEntry, kLogBufferCapacity> s_logBuffer;
static std::atomic<uint64_t> s_droppedLogs{0};
static std::mutex s_logMutex;  // ★ [work62] MP→SPSC mutex: asyncSink は2スレッド(Message+Rebuild) Producer のため

static void asyncSink(const juce::String& message)
{
    const bool pushed = [&]() -> bool {
        const std::lock_guard<std::mutex> lock(s_logMutex);
        return s_logBuffer.pushWithWriter([&](LogEntry& entry) {
            const size_t copied = message.copyToUTF8(entry.text, sizeof(entry.text));
            entry.length = (copied > 0) ? static_cast<uint16_t>(copied - 1) : 0;
        });
    }();
    if (!pushed) {
        s_droppedLogs.fetch_add(1, std::memory_order_relaxed);
    }
}

// ★ [work62] flushLogBuffer — Multi-Producer→SPSCリングバッファをバッチ書き込み
//    MP間は mutex で逐次化。mutex は pop() の間だけ保持し、Logger I/O は常に mutex 外で行う。
//    小バッチ（kDrainBatch=100）に分割することで、一度のロック保持時間を抑制する。
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
static void flushLogBuffer()
{
    static constexpr int kDrainBatch = 100;
    std::string batch;
    batch.reserve(32768);

    for (;;) {
        int count = 0;
        batch.clear();

        // Phase 1: Drain up to kDrainBatch entries under mutex only (no I/O)
        {
            const std::lock_guard<std::mutex> lock(s_logMutex);
            LogEntry entry;
            while (count < kDrainBatch && s_logBuffer.pop(entry)) {
                batch.append(entry.text, entry.length);
                batch += '\n';
                ++count;
            }
        }

        // Phase 2: Write batched output outside mutex
        if (count == 0)
            break;
        juce::Logger::writeToLog(juce::String(batch));
    }

    const uint64_t dropped = convo::exchangeAtomic(s_droppedLogs, 0, std::memory_order_acq_rel);
    if (dropped > 0) {
        DBG("[LOG_DROP] async log dropped " + juce::String(static_cast<juce::int64>(dropped)) + " messages");
    }
}
#endif // CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS

void diagLog(const juce::String& message)
{
    DBG(message);
    asyncSink(message);
}

// ★ [work62] formatDiagEvent — DiagEvent を文字列化する単一フォーマッタ
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
static juce::String formatDiagEvent(const DiagEvent& event, uint64_t gen) {
    switch (event.category) {
        case DiagCategory::CpuMig:
            return diagPrefix(gen) + " [CPU_MIG] cbIdx=" + juce::String(static_cast<juce::int64>(event.eventIndex))
                + " pubSeq=" + juce::String(static_cast<juce::int64>(event.data.cpuMig.pubSeq))
                + " gen=" + juce::String(static_cast<juce::int64>(event.data.cpuMig.generation))
                + " cpu=" + juce::String(static_cast<int>(event.data.cpuMig.cpu))
                + " prev=" + juce::String(static_cast<int>(event.data.cpuMig.prevCpu));
        case DiagCategory::CallbackArrival:
            return diagPrefix(gen) + " [CB_ARRIVAL] cbIdx=" + juce::String(static_cast<juce::int64>(event.eventIndex))
                + " ts=" + juce::String(static_cast<juce::int64>(event.data.callbackArrival.timestampUs))
                + " expected=" + juce::String(static_cast<juce::int64>(event.data.callbackArrival.expectedUs))
                + " cpu=" + juce::String(static_cast<int>(event.data.callbackArrival.cpu))
                + " tid=" + juce::String(static_cast<int>(event.data.callbackArrival.threadId));
        case DiagCategory::CallbackSequence:
            return diagPrefix(gen) + " [CB_SEQ] cbIdx=" + juce::String(static_cast<juce::int64>(event.eventIndex))
                + " gen=" + juce::String(static_cast<juce::int64>(event.data.callbackSequence.generation))
                + " seq=" + juce::String(static_cast<juce::int64>(event.data.callbackSequence.seq))
                + " prevSeq=" + juce::String(static_cast<juce::int64>(event.data.callbackSequence.prevSeq));
        case DiagCategory::DspTiming:
            return diagPrefix(gen) + " [DSP_TIMING] cbIdx=" + juce::String(static_cast<juce::int64>(event.eventIndex))
                + " dspSeq=" + juce::String(static_cast<juce::int64>(event.data.dspTiming.dspSeq))
                + " gen=" + juce::String(static_cast<juce::int64>(event.data.dspTiming.generation))
                + " worldId=" + juce::String(static_cast<juce::int64>(event.data.dspTiming.worldId))
                + " direction=" + juce::String(static_cast<int>(static_cast<uint8_t>(event.data.dspTiming.direction)))
                + " observeLatencyUs=" + juce::String(static_cast<juce::int64>(event.data.dspTiming.observeLatencyUs))
                + " pubToObserveUs=" + juce::String(static_cast<juce::int64>(event.data.dspTiming.pubToObserveUs))
                + " callbacksUntilObserve=" + juce::String(static_cast<juce::int64>(event.data.dspTiming.callbacksUntilObserve))
                + " publishCallbackIdx=" + juce::String(static_cast<juce::int64>(event.data.dspTiming.publishCallbackIdx));
        case DiagCategory::CallbackStage:
            return diagPrefix(gen) + " [CALLBACK_STAGE] cbIdx=" + juce::String(static_cast<juce::int64>(event.eventIndex))
                + " cpu=" + juce::String(static_cast<int>(event.data.callbackStage.cpu))
                + " gen=" + juce::String(static_cast<juce::int64>(event.data.callbackStage.generation))
                + " expectedUs=" + juce::String(static_cast<juce::int64>(event.data.callbackStage.expectedUs))
                + " driftUs=" + juce::String(static_cast<juce::int64>(event.data.callbackStage.driftUs))
                + " inputUs=" + juce::String(static_cast<juce::int64>(event.data.callbackStage.inputUs))
                + " dspUs=" + juce::String(static_cast<juce::int64>(event.data.callbackStage.dspUs))
                + " totalUs=" + juce::String(static_cast<juce::int64>(event.data.callbackStage.totalUs))
                + " budget=" + juce::String(static_cast<int>(event.data.callbackStage.budgetPermille)) + "permille";
        case DiagCategory::EqTime:
            return diagPrefix(gen) + " [EQ_TIME] cbIdx=" + juce::String(static_cast<juce::int64>(event.eventIndex))
                + " cpu=" + juce::String(static_cast<int>(event.data.eqTime.cpu))
                + " us=" + juce::String(static_cast<juce::int64>(event.data.eqTime.us))
                + " bands=" + juce::String(static_cast<int>(event.data.eqTime.activeBands))
                + " order=" + juce::String(static_cast<int>(event.data.eqTime.order));
        case DiagCategory::ConvTime:
            return diagPrefix(gen) + " [CONV_TIME] cbIdx=" + juce::String(static_cast<juce::int64>(event.eventIndex))
                + " cpu=" + juce::String(static_cast<int>(event.data.convTime.cpu))
                + " us=" + juce::String(static_cast<juce::int64>(event.data.convTime.us))
                + " block=" + juce::String(static_cast<int>(event.data.convTime.blockSamples))
                + " budget=" + juce::String(static_cast<int>(event.data.convTime.budgetPercent)) + "%";
        case DiagCategory::StereoConvTime:
            return diagPrefix(gen) + " [STCONV_TIME] cbIdx=" + juce::String(static_cast<juce::int64>(event.eventIndex))
                + " cpu=" + juce::String(static_cast<int>(event.data.stereoConvTime.cpu))
                + " us=" + juce::String(static_cast<juce::int64>(event.data.stereoConvTime.us))
                + " chunk=" + juce::String(static_cast<int>(event.data.stereoConvTime.chunkSamples))
                + " ch=" + juce::String(static_cast<int>(event.data.stereoConvTime.channels))
                + " budget=" + juce::String(static_cast<int>(event.data.stereoConvTime.budgetPercent)) + "%";
        case DiagCategory::AnsSwitchTime:
            return diagPrefix(gen) + " [ANS_SWITCH] cbIdx=" + juce::String(static_cast<juce::int64>(event.eventIndex))
                + " us=" + juce::String(static_cast<juce::int64>(event.data.ansSwitchTime.elapsedUs));
        case DiagCategory::AutoGainClamped:
            return diagPrefix(gen) + " [AUTO_GAIN_CLAMPED] cbIdx=" + juce::String(static_cast<juce::int64>(event.eventIndex))
                + " eqBoost=" + juce::String(event.data.autoGainClamped.eqBoostDb, 1) + "dB"
                + " convBoost=" + juce::String(event.data.autoGainClamped.convBoostDb, 1) + "dB"
                + " qMargin=" + juce::String(event.data.autoGainClamped.qMarginDb, 2) + "dB"
                + " rawMakeup=" + juce::String(event.data.autoGainClamped.rawMakeupDb, 1) + "dB"
                + " clamped=" + juce::String(event.data.autoGainClamped.clampedMakeupDb, 1) + "dB";
        default:
            return diagPrefix(gen) + " [UNKNOWN] category=" + juce::String(static_cast<int>(event.category));
    }
}
#endif // CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS

// formatDiagEvent が全カテゴリを網羅していることをコンパイル時検証
// Count センチネルにより、末尾以外へのカテゴリ追加も検出可能
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
static_assert(static_cast<int>(DiagCategory::Count) == 11,
    "DiagCategory enum changed: update formatDiagEvent() switch accordingly");
#endif

// ★ PR-2: Gate G の RAII 取得（try_to_lock、待機しない）。
//   所有時のみ unlock。所有していない場合は unlock しない。
class IdlePublishDrainGateGuard
{
public:
    explicit IdlePublishDrainGateGuard (std::mutex& gate) noexcept
        : lock_ (gate, std::try_to_lock) {}

    IdlePublishDrainGateGuard (const IdlePublishDrainGateGuard&) = delete;
    IdlePublishDrainGateGuard& operator= (const IdlePublishDrainGateGuard&) = delete;

    [[nodiscard]] bool ownsLock() const noexcept { return lock_.owns_lock(); }

private:
    std::unique_lock<std::mutex> lock_;
};

// ★ PR-2: drain owner ID の登録・解除。Gate 取得成功後のみ構築する。
//   破棄順は「owner 解除 → Gate 解放」をローカル宣言順で保証する。
class IdlePublishDrainOwnerGuard
{
public:
    IdlePublishDrainOwnerGuard (std::atomic<std::thread::id>& owner,
                                std::thread::id tid,
                                const IdlePublishDrainGateGuard& gate) noexcept
        : owner_ (&owner), tid_ (tid)
    {
        jassert(gate.ownsLock());
        // HB: owner 登録は release。入口の consumeAtomic(acquire) で同一 Engine の
        //   再入・競合スレッドに可視化する（PR2_M §5.1 / §5.3 の owner 管理）。
        convo::publishAtomic(*owner_, tid_, std::memory_order_release);
    }

    IdlePublishDrainOwnerGuard (const IdlePublishDrainOwnerGuard&) = delete;
    IdlePublishDrainOwnerGuard& operator= (const IdlePublishDrainOwnerGuard&) = delete;

    ~IdlePublishDrainOwnerGuard() noexcept
    {
        auto expected = tid_;
        // HB: 解除は compareExchange(acq_rel, acquire)。成功・失敗を問わず
        //   Gate 解放前に空の thread::id へ戻す（PR2_M §5.3 の RAII 順序）。
        const bool cleared = convo::compareExchangeAtomic(
            *owner_, expected, std::thread::id{},
            std::memory_order_acq_rel, std::memory_order_acquire);

        if (! cleared)
        {
            jassertfalse;
            convo::publishAtomic(*owner_, std::thread::id{}, std::memory_order_release);
        }
    }

private:
    std::atomic<std::thread::id>* owner_ = nullptr;
    std::thread::id tid_ {};
};

} // anonymous namespace

// ★ [work63] applyMmcssPriority — CPU affinity + NativeRT priority setting
// ★ [work70 v9.11] Unified MMCSS Layer に移行。
//   MMCSS 登録（W API）は AudioEngine.Mmcss.cpp の tryApplyMmcssForSelfManagedThread() が担当。
//   本関数は以下に専念する：
//   (1) CPU affinity (SetThreadAffinityMask) — 対称コア環境
//   (2) NativeRT モード (SetPriorityClass + SetThreadPriority) — useMmcssPriority=false 時
bool AudioEngine::applyMmcssPriority() noexcept
{
    // MMCSS モード（useMmcssPriority=true）:
    //   MMCSS 登録は tryApplyMmcssForSelfManagedThread() (AudioEngine.Mmcss.cpp) で
    //   初回コールバック時に1回だけ行われる。本関数では何もしない。
    //
    // NativeRT モード（useMmcssPriority=false）:
    //   以下の SetPriorityClass + SetThreadPriority でネイティブRTに設定する。

    bool priorityApplied = true;

    if (!convo::consumeAtomic(useMmcssPriority, std::memory_order_acquire))
    {
        // ── Native RT モード（変更なし）──
        {
            savedProcessPriorityClass = ::GetPriorityClass(::GetCurrentProcess());
            const BOOL pcResult = ::SetPriorityClass(::GetCurrentProcess(), REALTIME_PRIORITY_CLASS);
            const BOOL tpResult = ::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
            const bool nativeRtOk = (pcResult != 0 && tpResult != 0);
            // ★ STG-11-D3: RT-safe observation only (INV-D3-1/2/3).
            //   NativeRT failure も F4 と同一機構で記録する（diagnostics ON/OFF 両対応）。
            //   従来の guarded diagLog（F1/F2）は NonRT 診断へ移設した。
            //   failure policy 不変（nativeRtOk==false → priorityApplied=false のまま）。
            if (pcResult == 0) {
                const DWORD err = ::GetLastError();
                recordAffinityFailure(1, 0, err);
            }
            if (tpResult == 0) {
                const DWORD err = ::GetLastError();
                recordAffinityFailure(2, 0, err);
            }
            // STG-11-D4: RT-safe success observation only (INV-D4-1/2/3).
            //   No diagLog / mutex / heap on RT even with Diagnostics ON.
            //   NonRT timerCallback diagnoses via reportSuccessIfRecorded().
            //   success policy unchanged (informational; priorityApplied unaffected).
            if (nativeRtOk) {
                const int win32Priority = ::GetThreadPriority(::GetCurrentThread());
                const DWORD pc = ::GetPriorityClass(::GetCurrentProcess());
                recordSuccessObserved(1,
                    static_cast<std::uint64_t>(static_cast<std::int64_t>(win32Priority)),
                    static_cast<std::uint64_t>(pc),
                    static_cast<std::uint64_t>(savedProcessPriorityClass));
            }
            if (!nativeRtOk) {
                priorityApplied = false;
            }
        }
    }

    // ★ [work64 v14/v16] Audioスレッド CPUアフィニティ固定（対称コア環境のみ）
    //   v16: toHexString(static_cast<uint64_t>(...)) は JUCE 8.0.12 template で有効確認済み。
    //   優先度設定の成功/失敗にかかわらず常に実行する。
    if (!hasHeterogeneousCores_) {
        const DWORD_PTR audioMask = affinityManager.getAudioRealtimeMask();
        if (audioMask != 0) {
            const DWORD_PTR prevMask = ::SetThreadAffinityMask(
                ::GetCurrentThread(), audioMask);
            if (prevMask == 0) {
                const DWORD err = ::GetLastError();
                // ★ STG-11-D3: RT-safe observation only (INV-D3-1/2/3).
                //   No diagLog / mutex / heap on RT. NonRT timerCallback diagnoses
                //   via reportAffinityFailureIfRecorded(). Lossy-coalescing:
                //   last-wins values + monotonic count. Failure policy unchanged
                //   (informational; priorityApplied unaffected).
                recordAffinityFailure(0, audioMask, err);
            }
            // STG-11-D4: RT-safe success observation only (INV-D4-1/2/3).
            else {
                recordSuccessObserved(2,
                    static_cast<std::uint64_t>(audioMask),
                    static_cast<std::uint64_t>(prevMask), 0);
            }
        }
    }
    // STG-11-D4: RT-safe success observation only (INV-D4-1/2/3).
    else {
        recordSuccessObserved(3, 0, 0, 0);
    }

    return priorityApplied;
}

// ★ STG-11-D3: RT-side failure recorder (affinity + NativeRT).
//   Lock-free atomic record only (convo:: wrappers). No mutex / allocation /
//   logging backend. Callable from any thread; intended for RT failure paths.
//   kind: 0=affinity (SetThreadAffinityMask), 1=SetPriorityClass, 2=SetThreadPriority.
//
//   ★ publication order（STG-11-D3 ordering correction）★
//     payload stores must be sequenced BEFORE the count increment, and the
//     observed flag must be the very last store. Otherwise a reader that
//     acquires observed / count cannot be guaranteed to see the payload:
//     a release store only publishes what is sequenced BEFORE it, so marking
//     first would leave the payload outside the happens-before edge.
//
//     (1) payload      : last-wins snapshot (release)
//     (2) count        : monotonic, and the PER-RECORD publication marker.
//                        fetchAddAtomic is a release operation (acq_rel), so an
//                        acquire load of count that reads N synchronizes-with
//                        the increment that produced N and therefore sees the
//                        payload of record #N.
//     (3) observed     : monotonic bool flag ("a failure happened at least
//                        once"), fast-out only. Never the payload carrier.
//
void AudioEngine::recordAffinityFailure(
    std::uint32_t kind, DWORD_PTR audioMask, DWORD error) noexcept // NOLINT(bugprone-easily-swappable-parameters)
{
    // (1) payload: publish the snapshot BEFORE anything marks the record.
    convo::publishAtomic(affinityFailureLastKind_, kind, std::memory_order_release);
    convo::publishAtomic(affinityFailureLastMask_, static_cast<std::uint64_t>(audioMask),
                         std::memory_order_release);
    convo::publishAtomic(affinityFailureLastError_, static_cast<std::uint32_t>(error),
                         std::memory_order_release);
    // (2) count: monotonic AND the per-record publication marker.
    convo::fetchAddAtomic(affinityFailureCount_, std::uint64_t{1}, std::memory_order_acq_rel);
    // (3) observed: monotonic flag, always the last store.
    convo::publishAtomic(affinityFailureObserved_, true, std::memory_order_release);
}

// ★ STG-11-D3: NonRT diagnosis of the recorded affinity / NativeRT failure.
//   Reads the lock-free observation and emits via the existing diagLog backend.
//   Runs on NonRT only (called from timerCallback). Reports each recorded count
//   once (reportedCount tracks count; monotonic, race-clean).
//   Lossy-coalescing is explicit: mask/error/kind are last-wins snapshots, the
//   count is monotonic. No ownership is carried, so coalescing cannot lose
//   ownership (INV-D3-4 / INV-D3-5).
//
//   ★ read order（ordering correction）★
//     observed is a fast-out flag only. The payload visibility guarantee comes
//     from the acquire load of the COUNT, which the recorder increments after
//     publishing the payload. Reading count before the snapshot is therefore
//     mandatory: count == N implies "the payload of record #N is visible".
//     A snapshot newer than count is possible (RT recorded again between the
//     two loads); that is the declared lossy-coalescing and carries no
//     ownership, so it cannot silently lose anything. A snapshot OLDER than
//     count is impossible by the publication order in the recorder.
//
void AudioEngine::reportAffinityFailureIfRecorded() noexcept
{
    // fast-out only: monotonic "any failure ever" flag, not a payload carrier.
    if (!convo::consumeAtomic(affinityFailureObserved_, std::memory_order_acquire))
        return;
    // publication marker: acquire of count == N publishes record #N's payload.
    const std::uint64_t count = convo::consumeAtomic(affinityFailureCount_, std::memory_order_acquire);
    if (count == 0)
        return;
    const std::uint64_t reported =
        convo::consumeAtomic(affinityFailureReportedCount_, std::memory_order_acquire);
    if (reported >= count)
        return;  // already diagnosed (count is monotonic: nothing new to report)
    // snapshot reads must come after the count acquire (see note above).
    const std::uint64_t mask = convo::consumeAtomic(affinityFailureLastMask_, std::memory_order_acquire);
    const std::uint32_t err = convo::consumeAtomic(affinityFailureLastError_, std::memory_order_acquire);
    const std::uint32_t kind = convo::consumeAtomic(affinityFailureLastKind_, std::memory_order_acquire);
    const char* tag = (kind == 1) ? "[NATIVE_RT] SetPriorityClass(REALTIME) FAILED"
                      : (kind == 2) ? "[NATIVE_RT] SetThreadPriority(TIME_CRITICAL) FAILED"
                      : "[AFFINITY] FAILED";
    diagLog(juce::String(tag) + ": mask=0x" + juce::String::toHexString(mask)
        + " GetLastError=" + juce::String(static_cast<int>(err))
        + " kind=" + juce::String(static_cast<int>(kind))
        + " count=" + juce::String(static_cast<juce::int64>(count)));
    convo::publishAtomic(affinityFailureReportedCount_, count, std::memory_order_release);
}

// ★ STG-11-D4: RT-side success recorder (NativeRT applied / affinity pinned / hetero skipped).
//   Lock-free atomic record only (convo:: wrappers). No mutex / allocation /
//   logging backend. Callable from any thread; intended for RT success paths.
//
//   ★ publication order（D3 ordering correction と同一）★
//     (1) payload      : last-wins snapshot (release)
//     (2) count        : monotonic, and the PER-RECORD publication marker.
//                        fetchAddAtomic is a release operation (acq_rel).
//     (3) observed     : monotonic bool flag ("a success happened at least
//                        once"), fast-out only. Never the payload carrier.
//
void AudioEngine::recordSuccessObserved(
    std::uint32_t kind, std::uint64_t a, std::uint64_t b, std::uint64_t c) noexcept // NOLINT(bugprone-easily-swappable-parameters)
{
    // (1) payload: publish the snapshot BEFORE anything marks the record.
    convo::publishAtomic(successKind_, kind, std::memory_order_release);
    convo::publishAtomic(successA_, a, std::memory_order_release);
    convo::publishAtomic(successB_, b, std::memory_order_release);
    convo::publishAtomic(successC_, c, std::memory_order_release);
    // (2) count: monotonic AND the per-record publication marker.
    convo::fetchAddAtomic(successCount_, std::uint64_t{1}, std::memory_order_acq_rel);
    // (3) observed: monotonic flag, always the last store.
    convo::publishAtomic(successObserved_, true, std::memory_order_release);
}

// ★ STG-11-D4: NonRT diagnosis of the recorded success.
//   Reads the lock-free observation and emits via the existing diagLog backend.
//   Runs on NonRT only (called from timerCallback). Reports each recorded count
//   once (reportedCount tracks count; monotonic, race-clean).
//   Wording matches the pre-D4 success logs so the diagnostic meaning is kept.
//   Lossy-coalescing is explicit: payload is last-wins, count is monotonic,
//   no ownership is carried (INV-D4-4 / INV-D4-5).
//
//   ★ read order ★
//     observed is a fast-out flag only. The payload visibility guarantee comes
//     from the acquire load of the COUNT. Snapshot reads must follow it.
//
void AudioEngine::reportSuccessIfRecorded() noexcept
{
    // fast-out only: monotonic "any success ever" flag, not a payload carrier.
    if (!convo::consumeAtomic(successObserved_, std::memory_order_acquire))
        return;
    // publication marker: acquire of count == N publishes record #N's payload.
    const std::uint64_t count = convo::consumeAtomic(successCount_, std::memory_order_acquire);
    if (count == 0)
        return;
    const std::uint64_t reported =
        convo::consumeAtomic(successReportedCount_, std::memory_order_acquire);
    if (reported >= count)
        return;  // already diagnosed (count is monotonic: nothing new to report)
    // snapshot reads must come after the count acquire (see note above).
    const std::uint32_t kind = convo::consumeAtomic(successKind_, std::memory_order_acquire);
    const std::uint64_t a = convo::consumeAtomic(successA_, std::memory_order_acquire);
    const std::uint64_t b = convo::consumeAtomic(successB_, std::memory_order_acquire);
    const std::uint64_t c = convo::consumeAtomic(successC_, std::memory_order_acquire);
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    if (kind == 1) {
        diagLog("[NATIVE_RT] applied: win32Prio=" + juce::String(static_cast<int>(a))
            + " procClass=" + juce::String(static_cast<int>(b))
            + " savedClass=" + juce::String(static_cast<int>(c))
            + " count=" + juce::String(static_cast<juce::int64>(count)));
    } else if (kind == 2) {
        diagLog("[AFFINITY] AudioThread pinned mask=0x"
            + juce::String::toHexString(a)
            + " prev=0x" + juce::String::toHexString(b)
            + " count=" + juce::String(static_cast<juce::int64>(count)));
    } else if (kind == 3) {
        diagLog("[AFFINITY] P/E cores: AudioThread affinity skipped (MMCSS Deadline QoS)"
            + juce::String(" count=") + juce::String(static_cast<juce::int64>(count)));
    }
    // unknown kind: suppress output (fail-safe for future kind extensions).
#endif
    convo::publishAtomic(successReportedCount_, count, std::memory_order_release);
}

// ★ [work63] revertMmcssPriorityOnAudioThread — Audio Thread 上で優先度設定を解除
// ★ JUCE委譲（work70 v9.11決定）: MMCSS は JUCE が管理するため自前での解除は不要。
//   NativeRT モード（useMmcssPriority=false）時のみ明示的な復元を行う。
void AudioEngine::revertMmcssPriorityOnAudioThread() noexcept
{
    if (convo::consumeAtomic(useMmcssPriority, std::memory_order_acquire))
    {
        // MMCSS: JUCE がライフサイクルを管理。自前での AvRevert は不要。
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        diagLog("[MMCSS] revert: delegated to JUCE, no action needed");
#endif
    }
    else
    {
        const BOOL pcResult = ::SetPriorityClass(::GetCurrentProcess(), savedProcessPriorityClass);
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        if (pcResult == 0) {
            const DWORD err = ::GetLastError();
            diagLog("[NATIVE_RT] Audio Thread restore FAILED: GetLastError="
                + juce::String(static_cast<int>(err)));
        } else {
            diagLog("[NATIVE_RT] Audio Thread restored priority class to "
                + juce::String(static_cast<int>(savedProcessPriorityClass)));
        }
#else
        (void)pcResult;
#endif
    }
}


// ★ [work63] finalizeMmcssShutdown — シャットダウン完了処理（安全網）
// ★ JUCE委譲（work70 v9.11決定）: MMCSS は JUCE 管理。NativeRT のみ復元。
void AudioEngine::finalizeMmcssShutdown() noexcept
{
    if (convo::consumeAtomic(useMmcssPriority, std::memory_order_acquire))
    {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        diagLog("[MMCSS] shutdown: delegated to JUCE, no action needed");
#endif
    }
    else
    {
        const BOOL pcResult = ::SetPriorityClass(::GetCurrentProcess(), savedProcessPriorityClass);
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        if (pcResult == 0) {
            const DWORD err = ::GetLastError();
            diagLog("[NATIVE_RT] finalize restore FAILED: GetLastError="
                + juce::String(static_cast<int>(err)));
        } else {
            diagLog("[NATIVE_RT] finalize: restored priority class to "
                + juce::String(static_cast<int>(savedProcessPriorityClass)));
        }
#else
        (void)pcResult;
#endif
    }
}

// ★ T1 (G2-1): worldReclaimCount delta → telemetry.releaseObserved transfer（production / test 共通 step）。
//   timerCallback（100ms Non-RT sampler）と driveWorldRetirementSamplerForMeasurement（test harness）の
//   双方から呼ばれる唯一の transfer 実装。releaseObserved の authoritative writer 経路（D86 案B）はここだけ。
//   lastSampledWorldReclaimCount_ の cursor semantics（C3 確定・writer 一意）は変更しない。
void AudioEngine::transferWorldReclaimDeltaForTelemetry() noexcept
{
    auto& telemetry = worldRetirementTelemetry();
    const uint64_t worldReclaimed = m_retireRouter ? m_retireRouter->worldReclaimCount() : 0;
    const uint64_t prevReclaimed = convo::consumeAtomic(lastSampledWorldReclaimCount_, std::memory_order_acquire);
    if (worldReclaimed > prevReclaimed)
    {
        telemetry.addReleaseObserved(worldReclaimed - prevReclaimed);
        convo::publishAtomic(lastSampledWorldReclaimCount_, worldReclaimed, std::memory_order_release);
    }
}

// ★ T1 (G2-2): production / test 共通 measurement step。
//   timerCallback（100ms Non-RT sampler）と driveWorldRetirementSamplerForMeasurement（test harness）の
//   双方から呼ばれる唯一の measurement 実装。production の順序契約をそのまま保持する:
//     1. world reclaim delta transfer   (releaseObserved への唯一の writer 経路・D86 案B)
//     2. observedOutstandingEstimate 取得 (D82: signedWide(A) - signedWide(R))
//     3. updateObservedOutstandingMax    (D83.2/D86: max は sampler step のみ)
//     4. setWindowTag                    (D76.2: Shutdown / Normal 分類)
//     5. samplerTick                     (D91: window transition の唯一 owner)
//     6. reference observer window 同期   (D96 実装ゲート ④・冪等)
//   samplerTick を max 更新より前に移動しない。lastSampledWorldReclaimCount_ の cursor semantics は不変。
void AudioEngine::runWorldRetirementMeasurementStep() noexcept
{
    auto& telemetry = worldRetirementTelemetry();
    // 1. delta transfer（G2-1: releaseObserved authoritative path）
    transferWorldReclaimDeltaForTelemetry();
    // 2-3. estimate → accumulated max
    const std::int64_t estimate = telemetry.observedOutstandingEstimate();   // D82: signedWide(A) - signedWide(R)
    telemetry.updateObservedOutstandingMax(estimate);                        // D83.2/D86: max は sampler のみ
    // 4. window tag
    if (isShutdownInProgress())
        telemetry.setWindowTag(convo::isr::ObservationWindowTag::Shutdown);  // D76.2
    else
        telemetry.setWindowTag(convo::isr::ObservationWindowTag::Normal);
    // 5. window transition
    // ★ T1 (D91): window-reset measurement sampler — request を観測し window transition を実行。
    //   sampler（timerCallback・MessageThread）が唯一の transition owner（D91 基準 3）。
    //   samplerTick は A/R から estimate を計算し windowMax（bounded）を更新する（D91 基準 6・8）。
    const auto windowNowUs = convo::getCurrentTimeUs();
    telemetry.samplerTick(windowNowUs);
    // 6. reference observer 同期
    // ★ T1 (D98): reference observer の window 同期（T1 の sampler boundary に一致・D96 実装ゲート ④）。
    //   T1 の state が Running の間 observer も running・Closed/Idle で停止（冪等・D95 固定点 5・7）。
    if (telemetry.measurementState() == convo::isr::MeasurementState::Running)
        worldRetirementReference_.onMeasurementStart();
    else
        worldRetirementReference_.onMeasurementEnd();
}


//==============================================================================
// ★ Phase 5 Gate 3: DSP crossfade completion / pending retire（Message Thread 専用）
//==============================================================================

// ★ Phase 5 IRFix-R: Guard A の view 写像を関数へ抽出した（timerCallback と test seam が同一経路）。
AudioEngine::TimerWorldView AudioEngine::sampleTimerWorldViewNonRt() noexcept
{
    TimerWorldView view {};
    {
        const convo::RuntimeReaderContext messageCtx{ messageThreadRcuReader, convo::ObserveChannel::Message,
                                                      mtTimerTagId_ };
        const auto runtimeReadHandle = makeRuntimeReadHandle(messageCtx);
        const auto* runtimeWorld = getRuntimeWorldFromReadHandle(runtimeReadHandle);

        view.worldPresent = (runtimeWorld != nullptr);
        view.worldAddress = (runtimeWorld != nullptr)
                                ? reinterpret_cast<std::uintptr_t>(runtimeWorld) : 0;
        view.generation = (runtimeWorld != nullptr) ? runtimeWorld->generation : 0;
        view.transitionActive = hasFadingRuntimeInWorld(runtimeReadHandle);
        const auto* currentSnapshot = getRuntimeSnapshotFromReadHandle(runtimeReadHandle);
        view.snapshotPresent = (currentSnapshot != nullptr);
        view.snapshotEqHash = (currentSnapshot != nullptr) ? currentSnapshot->eqCoeffHash : 0;
        view.transitionPolicy = (runtimeWorld != nullptr)
            ? runtimeWorld->execution.transitionPolicy
            : static_cast<int>(convo::TransitionPolicy::SmoothOnly);
        view.fadeTimeSec = (runtimeWorld != nullptr)
            ? runtimeWorld->overlap.fadeTimeSec : 0.0;
        view.latencyCompensationSamples = (runtimeWorld != nullptr)
            ? runtimeWorld->execution.latencyCompensationSamples : 0;
        view.runtimeUuid = (runtimeWorld != nullptr) ? runtimeWorld->topology.runtimeUuid : 0;
        view.fadingRuntimeUuid = (runtimeWorld != nullptr) ? runtimeWorld->topology.fadingRuntimeUuid : 0;
        view.adaptiveCoeffGeneration = (runtimeWorld != nullptr)
            ? runtimeWorld->coefficient.adaptiveCoeffGeneration : 0;
        view.publicationSequenceId = (runtimeWorld != nullptr) ? runtimeWorld->publication.sequenceId : 0;
        view.publicationEpoch = (runtimeWorld != nullptr) ? runtimeWorld->publication.epoch : 0;
        view.crossfadePending = hasPendingCrossfadeInWorld(runtimeReadHandle);
        view.useDryAsOld = shouldUseDryAsOldInWorld(runtimeReadHandle);

        auto* activeDsp = resolveActiveRuntimeDSPFromRuntimeWorldOnly(runtimeReadHandle);
        view.activeDspAddress = reinterpret_cast<std::uintptr_t>(activeDsp);
        view.currentDspPresent = (activeDsp != nullptr);
        if (activeDsp != nullptr)
        {
            view.adaptiveBankSwitchCount = convo::consumeAtomic(activeDsp->adaptiveBankSwitchCount,
                                                                std::memory_order_relaxed);
            view.activeDspUuid = activeDsp->runtimeUuid;
        }

        auto* fadingDsp = resolveFadingRuntimeDSPFromRuntimeWorldOnly(runtimeReadHandle);
        view.fadingDspAddress = reinterpret_cast<std::uintptr_t>(fadingDsp);
        view.fadingDspPresent = (fadingDsp != nullptr);

        // ★ 段階① (2026-11-11, Owner 承認): EQ ドメインの reclaim ドライバ（100 ms・Message Thread）
        //   - publish（epoch 前進）は m_epochAdvancePending が true のときだけ。滞留だけでは前進させない。
        //   - pending なしでも滞留があれば reclaim のみ実行する（判定は lock-free のみ）。
        //   - Shutdown 中は呼ばない（teardown 中の drain 契約に触れない）。
        //   - 対象は published RuntimeWorld の current DSP が持つ EQProcessor。
        //     legacy activeRuntimeDSPSlot は placeholder 専用の非所有 mirror のため使わない。
        //   - 周期は既存の startTimer(100) をそのまま使う（新規 timer / thread は追加しない）。
        if (! isShutdownInProgress())
        {
            if (activeDsp != nullptr)
            {
                activeDsp->eqRt().driveRetireReclaimNonRt();
                view.eqDriverRan = true;
            }
        }
    }   // Guard A 解放

    return view;
}

// CrossfadeRuntime の AudioThread ack だけを完了根拠にする。
//   - ramp 実走の完了 ack（notifyRampComplete）
//   - Watchdog 要求に対する安全中断 ack（acknowledgeCrossfadeAbortIfRequestedRT）
// 時間経過では complete() を呼ばない。
void AudioEngine::pollDspCrossfadeCompletionNonRt(const TimerWorldView& view) noexcept
{
    jassert(juce::MessageManager::existsAndIsCurrentThread());

    if (isShutdownInProgress())
        return;

    // ★ Phase 5 IRFix-R: 完了時に Registry 満杯で登録できなかった個体を、登録できるまで
    //   毎 tick 再試行する（complete() 後でも所有権を失わない）。
    retryPendingDspCompletionRegisterNonRt();

    // 診断用イベントを drain する（完了権威は atomic ack。Queue は監視専用）。
    convo::isr::CompletedFadeEvent completedEvent;
    while (crossfadeRuntime_.consumeCompletedFade(completedEvent))
    {
    }

    if (! crossfadeRuntime_.isPending())
    {
        finalizePendingDspRetiresNonRt(view);
        maybeWakeDeferredAfterIdleWorldNonRt();
        return;
    }

    const auto generation = crossfadeRuntime_.getCrossfadeGeneration();

    if (crossfadeRuntime_.isCompletionAcknowledgedFor(generation))
    {
        finalizeDspCrossfadeCompletionNonRt(view);
        finalizePendingDspRetiresNonRt(view);
        maybeWakeDeferredAfterIdleWorldNonRt();
        return;
    }

    // 耐久監視は RuntimeHealthMonitor（EVENT_CROSSFADE_TIMEOUT → requestAbort）が担う。
    // ここでは時間を完了根拠に使わない（保留のまま次 tick へ）。
    finalizePendingDspRetiresNonRt(view);
    maybeWakeDeferredAfterIdleWorldNonRt();
}

AudioEngine::IdlePublishBaselineAllocation AudioEngine::allocateIdlePublishBaselineId() noexcept
{
    if (idlePublishBaselineFrozen_)
        return {};

    if (nextIdlePublishBaselineId_ == 0)
    {
        // Transition:
        // BaselineAllocationOpen -> BaselineFrozen (first request after UINT64_MAX exhaustion)
        idlePublishBaselineFrozen_ = true;
        return {};
    }

    const auto id = nextIdlePublishBaselineId_;
    nextIdlePublishBaselineId_ = (id == std::numeric_limits<std::uint64_t>::max()) ? 0 : id + 1;
    return { true, id };
}

// IR-2: baseline allocation/update は MessageThread の単一書き手が行い、
//   attempt baseline と wake baseline を分離して別世代の解除を防ぐ。
void AudioEngine::noteIdlePublishCompletionBaseline(
    convo::isr::PublicationSequenceId viewSequence,
    std::uint64_t fadingRuntimeUuid,
    std::uintptr_t fadingDspAddress) noexcept
{
    if (fadingRuntimeUuid != 0)
    {
        const auto allocation = allocateIdlePublishBaselineId();

        if (allocation.allocated)
        {
            idlePublishAttemptBaseline_.active = true;
            idlePublishAttemptBaseline_.baselineId = allocation.id;
            idlePublishWakeBaseline_ = IdlePublishWakeBaseline {
                true, fadingRuntimeUuid, fadingDspAddress, viewSequence, allocation.id };
        }
        else
        {
            // ★ C7: 採番失敗（UINT64_MAX 消費後の次要求）。attempt baseline は
            //   FrozenRetained（直前の active/baselineId を保持）し、wake は新完了で更新する。
            idlePublishWakeBaseline_ = IdlePublishWakeBaseline {
                true, fadingRuntimeUuid, fadingDspAddress, viewSequence, 0 };
        }
    }
    else
    {
        if (! idlePublishBaselineFrozen_)
            idlePublishAttemptBaseline_ = IdlePublishAttemptBaseline {};
        idlePublishWakeBaseline_ = IdlePublishWakeBaseline {};
    }
}

void AudioEngine::finalizeDspCrossfadeCompletionNonRt(const TimerWorldView& view) noexcept
{
    jassert(juce::MessageManager::existsAndIsCurrentThread());

    if (isShutdownInProgress())
        return;

    // ★ Phase 5 IRFix-R: complete() は世代を進めるため、完了世代は必ず complete() の前に読む。
    const auto completedGeneration = crossfadeRuntime_.getCrossfadeGeneration();

    // 1. 完了時点の fading 個体を捕捉する（endCrossfade より前）。
    auto* fadingDsp = convo::consumeAtomic(fadingRuntimeDSPSlot, std::memory_order_acquire);
    auto fadingHandle = dspHandleRuntime_.getFadingRuntimeDSPHandle();
    const auto fadingUuid = view.fadingRuntimeUuid;
    const auto fadingAddress = view.fadingDspAddress;

    // 2. Authority の active record を閉じる。handle は record が active なうちに閉じる。
    auto records = crossfadeAuthorityRuntime_.getActiveCrossfades();
    bool recordClosed = false;
    for (const auto& record : records)
    {
        if (! fadingHandle.isNull()
            && record.fromHandle != fadingHandle
            && record.toHandle != fadingHandle)
            continue;

        if (fadingHandle.isNull())
            fadingHandle = record.fromHandle;

        dspHandleRuntime_.endCrossfade(record.id);
        crossfadeAuthorityRuntime_.unregisterCrossfade(record.id);
        recordClosed = true;
    }
    juce::ignoreUnused(recordClosed);

    // 3. pending を落とす（idle publish の前提条件）。以後の再 Arm は World 側の要求で決まる。
    crossfadeRuntime_.complete();
    crossfadeRuntime_.setStartDelayBlocks(0);
    crossfadeRuntime_.setDryHoldSamples(0);
    refreshCrossfadePreparedSnapshotFromAtomics();

    convo::fetchAddAtomic(dspCrossfadeCompletedCount_, std::uint64_t{1}, std::memory_order_acq_rel);

    // 4. 退役対象を Registry へ登録する（requiredSequence は publish 成功後に設定する）。
    //    ★ Phase 5 IRFix-R: 登録に失敗しても所有権は失わない。complete() 済みで完了 ack は
    //    消えているため再入できないが、fading slot と捕捉済み handle はそのまま残る。
    //    ここで捕捉値をラッチし、次 tick 以降に登録を再試行する（即時退役はしない）。
    bool registered = false;
    if (fadingDsp != nullptr)
    {
        registered = pendingDspRetires_.tryRegister(fadingDsp, fadingHandle,
                                                    convo::isr::CrossfadeId {}, fadingUuid, 0);
        if (! registered)
        {
            pendingDspCompletionRetire_.active = true;
            pendingDspCompletionRetire_.dsp = fadingDsp;
            pendingDspCompletionRetire_.handle = fadingHandle;
            pendingDspCompletionRetire_.runtimeUuid = fadingUuid;
            pendingDspCompletionRetire_.requiredSequence = 0;
            pendingDspRetires_.noteRegistrationDeferred();
            convo::fetchAddAtomic(dspCrossfadeRegisterDeferredCount_, std::uint64_t{1},
                                  std::memory_order_acq_rel);
        }
    }

    // 5. attempt baseline / wake baseline を分離して更新する。
    //    publish より先に置く（helper が enqueue した sequence を同じ世代で処理する）。
    //    ★ C7: UINT64_MAX 割当直後は frozen せず初回予約を許可し、次の採番要求で
    //    初めて frozen=true になる。失敗時は attempt baseline を FrozenRetained のまま保持する。
    noteIdlePublishCompletionBaseline(view.publicationSequenceId, fadingUuid, fadingAddress);

    // 6. deferred rebuild が実際に待っている場合に限り idle World を publish する。
    //    ★ Phase 5 IRFix-R: 完了単独では publish しない。失敗した IR ロード中に publication が
    //    進むと STG-6-D1（失敗ロードは publish しない）を破るため。deferred が無い場合、
    //    fading 参照は次の自然な publish まで残るが、次に rebuild が来た時点で Admission が
    //    DeferredFadingActive に落とし、Timer がここで idle World を出して解消する。
    //    退役は World 非参照と sequence で別途 gate される（publish は退役の許可ではない）。
    const auto idlePublishResult = publishIdleWorldForDeferredNonRt(view);
    const auto requiredSeq = idlePublishResult.sequenceId;

    diagLog("[XFADE] dsp completion: generation="
            + juce::String(static_cast<juce::int64>(completedGeneration))
            + " fadingUuid=" + juce::String(static_cast<juce::int64>(fadingUuid))
            + " idlePublishSeq=" + juce::String(static_cast<juce::int64>(requiredSeq))
            + " registered=" + juce::String(static_cast<int>(registered)));
}

void AudioEngine::retryPendingDspCompletionRegisterNonRt() noexcept
{
    if (! pendingDspCompletionRetire_.active || isShutdownInProgress())
        return;

    auto& latch = pendingDspCompletionRetire_;
    if (pendingDspRetires_.tryRegister(latch.dsp, latch.handle, convo::isr::CrossfadeId {},
                                       latch.runtimeUuid, latch.requiredSequence))
    {
        latch = PendingDspCompletionRetire {};
        return;
    }

    // まだ満杯。保持したまま次 tick へ（退役しない）。
    pendingDspRetires_.noteRegistrationDeferred();
    convo::fetchAddAtomic(dspCrossfadeRegisterDeferredCount_, std::uint64_t{1},
                          std::memory_order_acq_rel);
}

// IR-2: wrapper は deferred 要求の存在を確認したうえで helper を呼び、
//   enqueue 成功 Outcome のときだけ既存 telemetry と requiredSequence を伝播する。
AudioEngine::IdlePublishAttemptResult AudioEngine::publishIdleWorldForDeferredNonRt(
    const TimerWorldView& view) noexcept
{
    jassert(juce::MessageManager::existsAndIsCurrentThread());

    if (isShutdownInProgress() || runtimeOrchestrator_ == nullptr)
        return { IdlePublishAttemptOutcome::RejectedShutdown, 0 };

    // ★ Phase 5 IRFix-R: deferred rebuild が無いなら publish しない（STG-6-D1 の契約）。
    if (! runtimeOrchestrator_->hasDeferredRequest())
        return { IdlePublishAttemptOutcome::RejectedNoDeferredRequest, 0 };

    // 既に superseded（generation / sequence / TTL）な deferred 要求のために publication を
    // 増やさない。RebuildThread が evaluateDeferred で discard する。
    if (runtimeOrchestrator_->isDeferredRequestStale())
        return { IdlePublishAttemptOutcome::RejectedDeferredStale, 0 };

    // ★ PR-2: duplicate 判定は table の canonical key 検索へ移管。旧 scalar では抑止しない。
    const auto result = tryPublishIdleWorldFireAndForget(view,
                                                         convo::ObserveChannel::Message,
                                                         mtTimerFadeTagId_);
    if (! isIdlePublishEnqueuedOutcome (result.outcome))
        return result;

    convo::fetchAddAtomic(idlePublishOnCompletionCount_, std::uint64_t{1},
                          std::memory_order_acq_rel);

    if (pendingDspCompletionRetire_.active
        && pendingDspCompletionRetire_.requiredSequence == 0)
        pendingDspCompletionRetire_.requiredSequence = result.sequenceId;

    PendingDSPRetireRegistry::Entry entries[PendingDSPRetireRegistry::kCapacity] {};
    const auto count = pendingDspRetires_.snapshot(entries, PendingDSPRetireRegistry::kCapacity);
    for (std::size_t i = 0; i < count; ++i)
    {
        if (entries[i].requiredSequence == 0)
            (void) pendingDspRetires_.setRequiredSequence(entries[i], result.sequenceId);
    }

    return result;
}

// ★ Issue #314 follow-up / PR-2 / PR-3: idle publish attempt の終端。Receipt の watermark が seq に
//   到達した後、bind 成功直後の即時再確認（PR-3 / T26）または Pin 解放と同じ guarded drain
//   経路から呼ばれる。table-only の完了通知であり、任意の NonRT スレッドから呼べる
//   （MT assert を持たない）。
void AudioEngine::noteIdlePublishAttemptCompleted(convo::isr::PublicationSequenceId seq) noexcept
{
    const auto completion = idlePublishAttempts_.completeOnReceipt(seq);
    if (completion == IdlePublishAttemptTable::CompletionOutcome::Completed)
        convo::fetchAddAtomic(idlePublishAttemptCompletedCount_, std::uint64_t{1},
                              std::memory_order_acq_rel);
}

void AudioEngine::maybeWakeDeferredAfterIdleWorldNonRt() noexcept
{
    if (! idlePublishWakeBaseline_.active)
        return;
    if (isShutdownInProgress() || runtimeOrchestrator_ == nullptr)
        return;

    const bool hasDeferred = runtimeOrchestrator_->hasDeferredRequest();

    // ★ Phase 5 IRFix-R: enqueue ではなく「公開 World から fading が実際に消えたこと」を確認する。
    //   sequence が完了時点の World より進み、対象 individual への参照が current/fading/
    //   transition.next のいずれにも残っていない場合だけ成立する。
    bool fadingResolved = false;
    {
        const convo::RuntimeReaderContext ctx{ messageThreadRcuReader,
                                               convo::ObserveChannel::Message,
                                               mtTimerFadeTagId_ };
        const auto readHandle = makeRuntimeReadHandle(ctx);
        const auto* world = getRuntimeWorldFromReadHandle(readHandle);
        if (world != nullptr)
        {
            const auto& wake = idlePublishWakeBaseline_;
            const auto* target = reinterpret_cast<const void*>(wake.fadingDspAddress);
            fadingResolved = (world->publication.sequenceId > wake.fadingWorldSequence)
                && (world->topology.fadingRuntimeUuid != wake.fadingRuntimeUuid)
                && (target == nullptr
                    || (static_cast<const void*>(world->engine.fading) != target
                        && static_cast<const void*>(world->engine.transition.next) != target));
        }
    }

    if (! fadingResolved)
    {
        // ★ Phase 5 IRFix-R / PR-2: 旧 World のまま。deferred が待っているなら idle World を
        //   補い、公開が置き換わってから次 tick で wake 判定する。二重発行は table の
        //   canonical key duplicate 判定が抑止する（旧 idlePublishSequence 条件は持たない）。
        if (hasDeferred)
            (void) publishIdleWorldForDeferredNonRt(sampleTimerWorldViewNonRt());
        return;
    }

    const auto attachedBaselineId = idlePublishWakeBaseline_.attachedBaselineId;
    idlePublishWakeBaseline_.active = false;
    convo::fetchAddAtomic(idlePublishObservedOnCompletionCount_, std::uint64_t{1},
                          std::memory_order_acq_rel);

    // ★ PR-2: wake 解消は対応する世代の attempt baseline だけを解除する。
    if (attachedBaselineId != 0
        && idlePublishAttemptBaseline_.active
        && idlePublishAttemptBaseline_.baselineId == attachedBaselineId)
        idlePublishAttemptBaseline_ = IdlePublishAttemptBaseline {};

    // deferred request が無ければ wake しない（F6-4 と同じ）。
    if (! hasDeferred)
        return;

    // ★ Phase 5 IRFix-R: 実際に idle World が成立した後でのみ redrive budget をリセットする。
    //   recoveryRetryReady には触れない（provenance 非汚染）。
    runtimeOrchestrator_->resetRedriveBudget();
    {
        std::lock_guard<std::mutex> lock(rebuildMutex);
        publishRetryReady = true;
    }
    rebuildCV.notify_one();
    convo::fetchAddAtomic(deferredWakeAfterIdlePublishCount_, std::uint64_t{1},
                          std::memory_order_acq_rel);
}

void AudioEngine::finalizePendingDspRetiresNonRt(const TimerWorldView& view) noexcept
{
    jassert(juce::MessageManager::existsAndIsCurrentThread());

    if (isShutdownInProgress())
        return;

    PendingDSPRetireRegistry::Entry entries[PendingDSPRetireRegistry::kCapacity] {};
    const auto count = pendingDspRetires_.snapshot(entries, PendingDSPRetireRegistry::kCapacity);
    if (count == 0)
        return;

    // (1) 保留 tick を進める。deferred rebuild が待っている場合だけ idle World を補う
    //     （完了時に publish 済みなら helper が二重 enqueue しない）。
    bool needsPublish = false;
    for (std::size_t i = 0; i < count; ++i)
    {
        const auto ticks = pendingDspRetires_.bumpTicks(entries[i]);
        entries[i].ticksWaiting = ticks;
        if (entries[i].requiredSequence == 0)
            needsPublish = true;
    }

    if (needsPublish)
        (void) publishIdleWorldForDeferredNonRt(view);

    // (2) 退役条件: World から対象個体の参照が消え、sequence が整合し、
    //     crossfade record も閉じていること。
    for (std::size_t i = 0; i < count; ++i)
    {
        const auto entry = entries[i];

        // ★ Phase 5 Gate 3: 条件は「World が対象個体を参照しないこと」であり、
        //   fading が 0 であることではない。次の crossfade が別個体を fading に
        //   持っていても、この個体への参照が消えていれば退役してよい。
        bool worldReleased = false;
        {
            const convo::RuntimeReaderContext ctx{ messageThreadRcuReader,
                                                   convo::ObserveChannel::Message,
                                                   mtTimerFadeTagId_ };
            const auto readHandle = makeRuntimeReadHandle(ctx);
            const auto* world = getRuntimeWorldFromReadHandle(readHandle);

            const auto* target = static_cast<const void*>(entry.dsp);
            const bool worldReferencesTarget = (world != nullptr)
                && ((world->engine.current == target)
                    || (world->engine.fading == target)
                    || (world->engine.transition.current == target)
                    || (world->engine.transition.next == target)
                    || (entry.runtimeUuid != 0
                        && (world->topology.runtimeUuid == entry.runtimeUuid
                            || world->topology.fadingRuntimeUuid == entry.runtimeUuid)));

            worldReleased = (world != nullptr)
                && (entry.requiredSequence == 0
                    || world->publication.sequenceId >= entry.requiredSequence)
                && ! worldReferencesTarget;
        }

        if (! worldReleased)
        {
            pendingDspRetires_.noteDeferred();
            continue;
        }

        if (! entry.handle.isNull()
            && crossfadeAuthorityRuntime_.hasCrossfadeInvolving(entry.handle))
        {
            pendingDspRetires_.noteDeferred();
            continue;
        }

        // slot は expected 一致時のみクリアする（新しい crossfade の occupant を消さない）。
        if (convo::consumeAtomic(fadingRuntimeDSPSlot, std::memory_order_acquire) == entry.dsp)
        {
            DSPCore* expectedDsp = entry.dsp;
            if (! convo::compareExchangeAtomic(fadingRuntimeDSPSlot, expectedDsp,
                                               static_cast<DSPCore*>(nullptr),
                                               std::memory_order_acq_rel,
                                               std::memory_order_acquire))
            {
                pendingDspRetires_.noteDeferred();
                continue;
            }
        }

        // 退役要求の非重複: key 一致で取り除けた 1 回だけ Observe を投入する。
        if (! pendingDspRetires_.removeIfMatches(entry))
            continue;

        if (! entry.handle.isNull())
            runtimePublicationBridge_.submitObserve(entry.handle, currentPublicationEpoch());

        pendingDspRetires_.noteRetiredByTimer();
        convo::publishAtomic(lastTimerRetiredRuntimeUuid_, entry.runtimeUuid,
                             std::memory_order_release);

        diagLog("[XFADE] dsp retire: slot="
                + juce::String(static_cast<int>(entry.handle.slot))
                + " generation=" + juce::String(static_cast<juce::int64>(entry.handle.generation))
                + " runtimeUuid=" + juce::String(static_cast<juce::int64>(entry.runtimeUuid)));
    }
}

// IR-2: idle publish World は helper の単一経路で build/enqueue し、
//   enqueue 成功後だけ Attempt を Pending へ bind する。失敗時は取得済みリソースだけを返却する。
AudioEngine::IdlePublishAttemptResult AudioEngine::tryPublishIdleWorldFireAndForget(
    const TimerWorldView& view,
    convo::ObserveChannel channel,
    std::uint32_t tagId) noexcept
{
    // ★ PR-2: helper 入口の shutdown 優先（basis 捕捉・key 生成より前）。
    if (isShutdownInProgress())
        return { IdlePublishAttemptOutcome::RejectedShutdown, 0 };

    // ★ Phase 5 Gate 2B: Guard B（MT:TimerFade）を共通化したもの。
    //   reserve → identity → activeHandle → Pin → hook → Lease → build → seq →
    //   Pin Registry 登録 → Enqueue → bindPending の順序を守る。
    //   Receipt の同期待ちは行わない。bind 成功後、全ロック解放状態で timeout 0 の
    //   Receipt watermark 再確認だけを行い、未完了なら次回 Timer tick の drain に委ねる。
    //   Pin は registry が commit まで保持する。
    // ★ Timer residual UAF (Issue #313): basis は Reader の World 取得より前に取る。
    const auto idleBasisSequence = getLastCommittedPublicationSequence();

    IdlePublishAttemptKey attemptKey {
        IdlePublishAttemptKeyKind::InactiveWorld,
        static_cast<std::uint64_t>(view.publicationSequenceId) };

    if (idlePublishAttemptBaseline_.active)
    {
        attemptKey.kind = IdlePublishAttemptKeyKind::ActiveBaseline;
        attemptKey.value = idlePublishAttemptBaseline_.baselineId;
    }

    // ★ PR-2: Reserved 作成は共通 Gate G の同一複合文内で行う。
    //   G 内は shutdown 再確認と tryReserve だけ（hook/Lease/build/enqueue を入れない）。
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    convo::IdlePublishAttemptTestSeam::invokeBeforeReserve();
#endif
    IdlePublishAttemptTable::ReserveResult reserveResult {};
    {
        std::lock_guard<std::mutex> gate(idlePublishAttemptGateMutex_);
        if (isShutdownInProgress())
            return { IdlePublishAttemptOutcome::RejectedShutdown, 0 };
        reserveResult = idlePublishAttempts_.tryReserve(attemptKey, idlePublishBaselineFrozen_);
    }

    if (! reserveResult.reserved())
        return reserveResult.result;

    IdlePublishReservationGuard reservationGuard { idlePublishAttempts_, reserveResult.reservation };

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    convo::IdlePublishAttemptTestSeam::invokeAfterReserveBeforeIdentity(*this);
#endif

    // ★ C9: reserve 後、identity 判定前に shutdown を再確認する（真なら Reserved は
    //   ReservationGuard が cancel し、skipped は加算しない）。
    if (isShutdownInProgress())
        return { IdlePublishAttemptOutcome::RejectedShutdown, 0 };

    const convo::RuntimeReaderContext fadeCtx{ messageThreadRcuReader, channel, tagId };
    const auto fadeHandle = makeRuntimeReadHandle(fadeCtx);
    const auto* latestWorld = getRuntimeWorldFromReadHandle(fadeHandle);
    auto* currentAfterFade = resolveActiveRuntimeDSPFromRuntimeWorldOnly(fadeHandle);

    const bool identityOk = view.worldPresent
        && (latestWorld != nullptr)
        && ! isShutdownInProgress()
        && ! crossfadeRuntime_.isPending()
        && (latestWorld->topology.runtimeUuid == view.runtimeUuid)
        && (latestWorld->topology.fadingRuntimeUuid == view.fadingRuntimeUuid)
        && (reinterpret_cast<std::uintptr_t>(latestWorld->engine.current) == view.activeDspAddress);

    if (! identityOk || currentAfterFade == nullptr)
    {
        if (isShutdownInProgress())
            return { IdlePublishAttemptOutcome::RejectedShutdown, 0 };

        convo::fetchAddAtomic(idlePublishSkippedCount_, std::uint64_t{1}, std::memory_order_acq_rel);
        return { IdlePublishAttemptOutcome::RejectedIdentityMismatch, 0 };
    }

    const auto activeHandle = dspHandleRuntime_.getActiveRuntimeDSPHandle();

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    if (convo::IdlePublishAttemptTestSeam::takeForcePinUnavailable())
    {
        // PR2_I §3.8 (T69): monotonic telemetry increment; acq_rel matches the
        //   existing failure counters and AtomicAccess.h default rationale.
        convo::fetchAddAtomic(idlePublishPinFailureCount_, std::uint64_t{1},
                              std::memory_order_acq_rel);
        return { IdlePublishAttemptOutcome::RejectedPinUnavailable, 0 };
    }
#endif

    auto pin = tryPinDSPHandle(activeHandle);

    if (! pin || pin.get() != currentAfterFade)
    {
        convo::fetchAddAtomic(idlePublishPinFailureCount_, std::uint64_t{1}, std::memory_order_acq_rel);
        return { IdlePublishAttemptOutcome::RejectedPinUnavailable, 0 };
    }

#if CONVOPEQ_ENABLE_TEST_HOOKS
    // ★ Issue #314: 検証ビルド専用。pin 取得後・build 直前に競合 commit を注入する。
    //   ★ Issue #328 候補1A: Hook は Producer Lease 取得より前に実行する。
    //   Hook 内の競合 Producer が Lease 取得待ちにならない（実 Producer 経路で競合を注入）。
    if (auto* hook = convo::consumeAtomic(idlePublishBeforeBuildHook, std::memory_order_acquire))
        hook(convo::consumeAtomic(idlePublishBeforeBuildHookCtx, std::memory_order_acquire), 1);
#endif

    // ★ Issue #328 候補1A: Pin 取得 → Hook → Producer Lease → 採番 → build →
    //   Pin Registry 登録 → Enqueue の順。Lease は Enqueue 完了/失敗後始末まで保持し、
    //   失敗時は登録済み Pin を Lease 内で remove する。
    auto lease = acquirePublishProducerLease();
    if (!lease.active())
    {
        pin = convo::isr::DSPHandlePin{};
        convo::fetchAddAtomic(idlePublishEnqueueFailureCount_, std::uint64_t{1},
                              std::memory_order_acq_rel);
        return { IdlePublishAttemptOutcome::RejectedLeaseUnavailable, 0 };
    }

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    if (convo::IdlePublishAttemptTestSeam::takeForceBuildFailed())
    {
        pin = convo::isr::DSPHandlePin{};
        // PR2_I §3.8 (T69): monotonic telemetry increment; acq_rel matches the
        //   existing failure counters and AtomicAccess.h default rationale.
        convo::fetchAddAtomic(idlePublishBuildFailureCount_, std::uint64_t{1},
                              std::memory_order_acq_rel);
        return { IdlePublishAttemptOutcome::RejectedBuildFailed, 0 };
    }
#endif

    auto worldBuilder = convo::RuntimeBuilder(*this);
    // ★ P0-A (F1): idle World の dspProjection は active DSP を正本とする。
    //   currentBuildSnapshot_ は「最新の build 要求」であり commit 済み DSP の状態ではない。
    //   sealedSnapshot を渡すと Builder が active DSP を読まず、deferred 中の IR-B が
    //   IR-A の idle World に投影される。publishIdleWorldOnly() と同じ null 経路に統一する。
    auto worldOwner = worldBuilder.buildRuntimePublishWorld(
        lease,
        currentAfterFade, nullptr,
        convo::TransitionPolicy::SmoothOnly, 0.0, false,
        nullptr,
        fadeHandle);

    if (!worldOwner)
    {
        pin = convo::isr::DSPHandlePin{};
        convo::fetchAddAtomic(idlePublishBuildFailureCount_, std::uint64_t{1}, std::memory_order_acq_rel);
        return { IdlePublishAttemptOutcome::RejectedBuildFailed, 0 };
    }

    // ★ Timer residual UAF (Issue #313): build 時の basis ではなく、Reader 取得前の basis を固定する。
    //   build 後に commit が成立していれば、Executor の staleIdleBasis がこの World を棄却する。
    worldOwner->publication.previousSequenceId = idleBasisSequence;
    const auto seq = worldOwner->publication.sequenceId;

    if (seq == 0)
    {
        pin = convo::isr::DSPHandlePin{};
        return { IdlePublishAttemptOutcome::RejectedIdentityConflict, 0 };
    }

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    if (convo::IdlePublishAttemptTestSeam::takeForceSequenceConflict())
    {
        pin = convo::isr::DSPHandlePin{};
        return { IdlePublishAttemptOutcome::RejectedSequenceConflict, 0 };
    }
#endif

    // ★ PR-2 / PR2_J §1: Pin Registry 登録前に統一 API hasSequenceConflict で
    //   Pending との sequence 衝突をリーフロック 1 回で検査する。
    if (idlePublishAttempts_.hasSequenceConflict(seq))
    {
        pin = convo::isr::DSPHandlePin{};
        return { IdlePublishAttemptOutcome::RejectedSequenceConflict, 0 };
    }

    PinToken pinToken {};
    TryInsertOutcome insertOutcome = TryInsertOutcome::Inserted;
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    const int forcedInsertOutcome = convo::IdlePublishAttemptTestSeam::takeForcedPinInsertOutcome();
    if (forcedInsertOutcome >= 0)
        insertOutcome = static_cast<TryInsertOutcome>(forcedInsertOutcome);
    else
#endif
        insertOutcome = pendingPublishPins_.tryInsert (seq, pin, pinToken);

    if (insertOutcome != TryInsertOutcome::Inserted)
    {
        const auto outcome = idlePublishOutcomeForPinInsertOutcome(insertOutcome);
        pin = convo::isr::DSPHandlePin{};
        convo::fetchAddAtomic(idlePublishPinRegistryRejectedCount_, std::uint64_t{1},
                              std::memory_order_acq_rel);
        return { outcome, 0 };
    }

    // 登録後は registry が Pin を所有する。Enqueue は handle 値だけを使い、
    // insert 後に DSP を dereference しない（Shutdown の drain と競合しても安全）。
    // ★ PR-1 (R5R2_43): Enqueue 失敗時の Registry 解放は token を cleanup context に
    //   値コピーし、Producer Lease 解放前に releaseByToken で実行する。
    struct PinRegistryCleanup {
        PendingPublishPinRegistry* registry = nullptr;
        PinToken token {};
    } cleanupCtx { &pendingPublishPins_, pinToken };
    auto cleanupFn = [](void* ctx) noexcept {
        auto* c = static_cast<PinRegistryCleanup*>(ctx);
        if (c != nullptr && c->registry != nullptr)
            (void) c->registry->releaseByToken (c->token, ReleaseReason::EnqueueFailure);
    };
    auto result = enqueueRuntimePublicationFireAndForget(
        std::move(lease),
        std::move(worldOwner),
        RegistrationContext::alreadyRegistered(activeHandle),
        convo::isr::DSPHandle::null(),
        0,
        true,
        cleanupFn,
        &cleanupCtx);

    if (!result.enqueued())
    {
        convo::fetchAddAtomic(idlePublishEnqueueFailureCount_, std::uint64_t{1},
                              std::memory_order_acq_rel);
        return { IdlePublishAttemptOutcome::RejectedEnqueueFailed, 0 };
    }

    // ★ PR-2 / C1: enqueue 成功後にのみ bindPending を呼ぶ。bind 拒否でも Pin/World は
    //   解放しない（Pin は Registry、World は Coordinator 所有のまま Receipt で回収）。
    const auto bindOutcome = idlePublishAttempts_.bindPending(reserveResult.reservation, seq);

    if (bindOutcome == IdlePublishAttemptTable::BindOutcome::Bound)
    {
        reservationGuard.commit();
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
        convo::IdlePublishAttemptTestSeam::invokeAfterBindBeforeReceiptRecheck(
            *this, static_cast<std::uint64_t>(seq));
#endif
        // ★ PR-3 / T26: bind 済み Pending について Receipt watermark を即時再確認する。
        //   ここは全ロック解放状態。未完了なら既存の次回 Timer drain に委ねる。
        //   Receipt 完了時は Attempt 完了通知を先に確定し、Pin 回収は既存の guarded drain
        //   （Gate/Owner/Reserved 検査付き）へ委ねる。drain できない場合も Pin は Registry に
        //   残り、次回回収経路で安全に解放される。
        if (waitForPublishReceipt(seq, 0))
        {
            noteIdlePublishAttemptCompleted(seq);
            (void) drainCompletedPinsGuardedNonRt();
        }
        return { IdlePublishAttemptOutcome::EnqueuedNew, seq };
    }

    if (bindOutcome == IdlePublishAttemptTable::BindOutcome::InvalidSequence)
        return { IdlePublishAttemptOutcome::RejectedIdentityConflict, 0 };

    // 非 terminal の Reserved が残る場合は reservationGuard が自分の token だけ cancel する。
    // terminal の場合は table が既に clear 済みで cancel は no-op。
    return { IdlePublishAttemptOutcome::EnqueuedNewBindRejected, seq };
}

// IR-2: Pin drain は同一 Engine の再入を owner ID で拒否し、Gate 所有かつ Reserved 不在の
//   ときだけ実行する。owner は Reserved 確認後も Gate 解放前に必ず解除する。
std::size_t AudioEngine::drainCompletedPinsGuardedNonRt() noexcept
{
    // HB: owner 登録（release）の acquire 読み。Gate 取得前の再入判定専用で、
    //   排他は Gate（try_lock）が担保する（PR2_M §5.1）。
    if (convo::consumeAtomic(idlePublishDrainOwnerThread_, std::memory_order_acquire)
        == std::this_thread::get_id())
        return 0;

    IdlePublishDrainGateGuard gate(idlePublishAttemptGateMutex_);
    if (! gate.ownsLock())
        return 0;

    IdlePublishDrainOwnerGuard owner(
        idlePublishDrainOwnerThread_, std::this_thread::get_id(), gate);

    if (idlePublishAttempts_.hasReservedEntry())
        return 0;

#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
    convo::IdlePublishDrainTestSeam::invoke();
#endif

    return pendingPublishPins_.drainCompletedNonRt(
        [this](convo::isr::PublicationSequenceId seq) noexcept
        {
            const bool completed = waitForPublishReceipt(seq, 0);
            if (completed)
                noteIdlePublishAttemptCompleted(seq);
            return completed;
        });
}

void AudioEngine::driveDspCrossfadeTickForTestNonRt() noexcept
{
    const TimerWorldView view = sampleTimerWorldViewNonRt();
    (void) drainCompletedPinsGuardedNonRt();
    pollDspCrossfadeCompletionNonRt(view);
}

void AudioEngine::timerCallback()
{
    // ★ Phase 4B (v3.2.2 §6.3): timer 全体（processDeferredReleases を含む）の走査主体を記録する。
    //   抜けるときに呼出し前の値へ戻す。個別の set/Unknown は置かない。
    const convo::isr::RetireScanThreadScope scanThreadScope { convo::isr::PerEntryScanThread::EngineTimerCallback };

    // ★ v6.6 2.2: tick リング（Message Thread の単一書き手）。
    //   入口時刻を先に取り、EQ ドライバを呼んだかを domain として記録する。
    //   走査の詳細（stopReason / headId / entriesScanned）は、tryReclaim が
    //   結果を返さないため現状は NotRun / 0 のままにする（Phase 1 の報告に記載）。
    auto* perEntryTick = convo::isr::RetirePerEntryRecorder::instance();
    const std::uint64_t tickEnterTs = (perEntryTick != nullptr)
                                          ? convo::isr::RetirePerEntryRecorder::steadyNowNs()
                                          : 0u;

    // ★ Phase 5 Gate 2B: Guard A（MT:Timer）。Reader はこのブロックだけ。
    //   World から後続処理に必要な値を TimerWorldView に写し、EQ driver を実行する。
    //   World ポインタ・DSP ポインタはブロック外へ持ち出さない（アドレスは比較・診断のみ）。
    TimerWorldView view = sampleTimerWorldViewNonRt();

    // ★ P0-A/案C (2026-11-29): SequenceStale discard の再評価（pending が無ければ no-op）。
    //   AsyncUpdater と二重に呼ばれ得るが、pending の exchange で冪等。
    reevaluateDeferredDiscardNoticeNonRt();

    // ★ Phase 5 Gate 2B / PR-2: commit 済み idle publish の Pin を解放する。
    //   Reserved 保持中は guard が drain をスキップする（Zombie Pending 防止）。
    (void) drainCompletedPinsGuardedNonRt();

    // ★ Phase 5 Gate 3: DSP クロスフェードの完了は CrossfadeRuntime の AudioThread ack のみ。
    //   GlobalSnapshot の fade（m_coordinator.tryCompleteFade）とは独立に毎 tick 評価する。
    pollDspCrossfadeCompletionNonRt(view);

    if (perEntryTick != nullptr)
    {
        // ★ 2026-12-01 (LINT-AE-011): timerCallback は Message Thread で動く。
        //   Audio Thread からこの関数は呼ばれない。どちらもスカラ POD・デストラクタ無し・
        //   定数初期化なので TLS ガードも確保も発生しない。
        static thread_local std::uint64_t s_tickIndex = 0;    // NOLINT(thread-local) RT-SAFE: Message Thread only (timerCallback), scalar POD, no destructor
        static thread_local std::uint64_t s_prevTickTs = 0;   // NOLINT(thread-local) RT-SAFE: Message Thread only (timerCallback), scalar POD, no destructor

        ++s_tickIndex;
        convo::isr::PerTickRecord tick;
        tick.tickIndex = s_tickIndex;
        tick.tsNs = tickEnterTs;
        tick.prevTsNs = s_prevTickTs;
        tick.intervalNs = (s_prevTickTs != 0u && tickEnterTs >= s_prevTickTs)
                              ? (tickEnterTs - s_prevTickTs) : 0u;
        tick.domain = view.eqDriverRan
                          ? static_cast<std::uint8_t> (convo::isr::PerEntryDomain::EQ)
                          : static_cast<std::uint8_t> (convo::isr::PerEntryDomain::EngineISR);
        tick.stopReason = static_cast<std::uint8_t> (convo::isr::PerEntryStopReason::NotRun);
        tick.headId = 0u;   // 停止なし
        perEntryTick->recordTick (tick);
        s_prevTickTs = tickEnterTs;
    }

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // ★ Timer exec開始時刻（timerCallback全体の実行時間計測用）
    //    関数スコープのstatic変数。末尾のexecブロックと共有。
    static double s_timerExecStartMs = 0.0;
    s_timerExecStartMs = juce::Time::getMillisecondCounterHiRes();

    // ★ [work62] BlockTimingStats 集計変数
    static BlockTimingStats s_hist, s_other;
    static uint64_t s_histElapsed = 0;
    static int s_blockTickCount = 0;
    ++s_blockTickCount;
    s_histElapsed = 0;
    static uint32_t s_xRunPopCount = 0;
    s_xRunPopCount = 0;

    // ★ Timer jitter計測（timerCallback先頭）
    {
        static double s_prevCallbackMs = 0.0;
        const double nowMs = juce::Time::getMillisecondCounterHiRes();
        const double expectedMs = static_cast<double>(timerPeriodMs_);

        if (s_prevCallbackMs > 0.0) {
            const double timerIntervalMs = nowMs - s_prevCallbackMs;
            const double jitterMs = timerIntervalMs - expectedMs;
            const double jitterThreshold = std::max(20.0, expectedMs * 0.1);
            if (std::abs(jitterMs) > jitterThreshold) {
                const int estimatedMissed = static_cast<int>(std::abs(jitterMs) / expectedMs);
                const uint64_t gen = view.generation;
                const auto seq = convo::fetchAddAtomic(diagSequenceCounter(), uint64_t{1}, std::memory_order_acq_rel) + 1u;
                diagLog(diagPrefix(gen) + " [Seq=" + juce::String(static_cast<juce::int64>(seq))
                    + "] [TIMER] jitter: interval=" + juce::String(timerIntervalMs, 2) + "ms"
                    + " (expected=" + juce::String(expectedMs, 0) + "ms, delta=" + juce::String(jitterMs, 2) + "ms"
                    + ", estimatedMissed=" + juce::String(estimatedMissed) + ")");
            }
        }
        s_prevCallbackMs = nowMs;
    }
#endif

    const bool transitionActive = view.transitionActive;
    const bool currentSnapshotPresent = view.snapshotPresent;

    // ★ T1 (D86): Non-RT sampler — A/R loads → signedWide → estimate → max → window tag（D83.2 責務分離）。
    //   100ms 周期（timerCallback）・MessageThread Non-RT。releaseObserved は storage 側の
    //   worldReclaimCount（type==World の terminal deleter 実行数・案 B）の累積差分を反映する。
    // ★ T1 (G2-2): measurement 全体（transfer + estimate/max + tag + samplerTick + reference 同期）を
    //   共有 step へ委譲（test harness と同一経路・同一順序・semantic drift 防止）。
    runWorldRetirementMeasurementStep();

    // ★ I-T2/R (Phase I-T2/R 事前監査 2026-08-19): R_required 導出可能性監査 — verdict B（R = UNDETERMINED）
    //   T1 telemetry integrity は健全（D83 CLOSED / D99 29/29 PASS / D100 E_w > 0 実証）。
    //   しかし R_required = R_baseline + B_max(T_stall) + M の導出は以下の proof obligation 未充足で BLOCKED:
    //   (1) M の数学的バインド（D101）未着手 — D100.5 は「D101 へ引継ぐ」としているが I4_DESIGN_CONTRACT.md
    //       に ## D101 セクションは存在しない（grep ^## D101 → 0 件）。D82.5 の
    //       B_max^true ≤ B_max^observed + M は OPEN（実測方法から証明）のまま。
    //   (2) D94.5/D100.5 は明示的に M = max(E_w) を禁止 — E_w=1 は「O_w ≠ T_w が存在する」の証明にすぎず
    //       M の安全側上界ではない。
    //   (3) 観測データ不足 — 3 single-window test runs のみ（normal/burst/jitter 各 1 window）。
    //       production observation 未実施（evidence/world_retirement_telemetry.json なし）。
    //       reclaim latency 完全未観測（D101.3 #7 delayed release = OPEN）。
    //   → R_required は現在の telemetry から導出不能。telemetry の問題（C）ではなく
    //     proof obligation の未充足（B）。D101 実装 + sustained observation 後に再監査。
    //   evidence: evidence/phase-i-t2-r-observation-and-derivation-audit.md

    // ★ 段階2: flush を emit より先に置く。同じ tick の実測が manifest に載る。
    flushClosureEvidenceNonRt(false);
    emitEvidenceTickNonRt(false);

    {
        const int active = transitionActive ? 1 : 0;
        const int policy = view.transitionPolicy;
        const uint64_t currentPtr = static_cast<uint64_t>(view.activeDspAddress);
        const uint64_t nextPtr = static_cast<uint64_t>(view.fadingDspAddress);
        const double fadeSec = view.fadeTimeSec;
        const int latencyDelta = view.latencyCompensationSamples;

        if (active != rtAuxMutable_.debugLastReportedTransitionActive
            || policy != rtAuxMutable_.debugLastReportedTransitionPolicy
            || currentPtr != rtAuxMutable_.debugLastReportedTransitionCurrentPtr
            || nextPtr != rtAuxMutable_.debugLastReportedTransitionNextPtr
            || absNoLibm(fadeSec - rtAuxMutable_.debugLastReportedTransitionFadeSec) > 1e-9
            || latencyDelta != rtAuxMutable_.debugLastReportedTransitionLatencyDeltaSamples)
        {
            rtAuxMutable_.debugLastReportedTransitionActive = active;
            rtAuxMutable_.debugLastReportedTransitionPolicy = policy;
            rtAuxMutable_.debugLastReportedTransitionCurrentPtr = currentPtr;
            rtAuxMutable_.debugLastReportedTransitionNextPtr = nextPtr;
            rtAuxMutable_.debugLastReportedTransitionLatencyDeltaSamples = latencyDelta;

#if JUCE_DEBUG
            diagLog("[VERIFY] transition state active=" + juce::String(active)
                + " policy=" + juce::String(policy)
                + " current=0x" + juce::String::toHexString(static_cast<juce::int64>(currentPtr))
                + " next=0x" + juce::String::toHexString(static_cast<juce::int64>(nextPtr))
                + " fadeSec=" + juce::String(fadeSec, 6)
                + " latencyDelta=" + juce::String(latencyDelta));
#endif
        }

    }

    {
        const uint64_t revision = view.generation;
        // ★ UAF 対策: RuntimeWorld（EBR 保護対象）から直接 uuid を読み取る。
        //   DSPCore ポインタ経由の間接参照は、DSPCore が EBR 解放済みの場合に
        //   Use-After-Free（0xC0000005）を引き起こす可能性がある。
        //   runtimeUuid は DSPCore 構築時に一度設定される不変値であり、
        //   RuntimeWorld の topology フィールドにコピー済みのため安全。
        //   （EngineRuntime.currentRuntimeUuid 等は deprecated のため topology 側へ統一）
        const auto currentUuid = view.runtimeUuid;
        const auto fadingUuid = view.fadingRuntimeUuid;
        // RuntimeBuilder の現在の実装では transition UUID は
        // current/fading UUID と同じ値になる
        const auto transitionCurrentUuid = currentUuid;
        const auto transitionNextUuid    = fadingUuid;

        if (revision != rtAuxMutable_.debugLastReportedRuntimeSnapshotRevision
            || currentUuid != rtAuxMutable_.debugLastReportedRuntimePublishCurrentUuid
            || fadingUuid != rtAuxMutable_.debugLastReportedRuntimePublishFadingUuid
            || transitionCurrentUuid != rtAuxMutable_.debugLastReportedRuntimePublishTransitionCurrentUuid
            || transitionNextUuid != rtAuxMutable_.debugLastReportedRuntimePublishTransitionNextUuid)
        {
            rtAuxMutable_.debugLastReportedRuntimeSnapshotRevision = revision;
            rtAuxMutable_.debugLastReportedRuntimePublishCurrentUuid = currentUuid;
            rtAuxMutable_.debugLastReportedRuntimePublishFadingUuid = fadingUuid;
            rtAuxMutable_.debugLastReportedRuntimePublishTransitionCurrentUuid = transitionCurrentUuid;
            rtAuxMutable_.debugLastReportedRuntimePublishTransitionNextUuid = transitionNextUuid;

            diagLog("[VERIFY] runtime publish rev=" + juce::String(static_cast<juce::int64>(revision))
                + " currentUuid=" + juce::String(static_cast<juce::int64>(currentUuid))
                + " fadingUuid=" + juce::String(static_cast<juce::int64>(fadingUuid))
                + " transition(" + juce::String(static_cast<juce::int64>(transitionCurrentUuid))
                + "->" + juce::String(static_cast<juce::int64>(transitionNextUuid)) + ")");
        }
        else
        {
            // ★ Log world pointer every 10th tick to detect stale cache
            static int tickCounter = 0;
            if (++tickCounter % 10 == 0 && view.worldPresent)
            {
                diagLog("[VERIFY] worldPtr=0x" + juce::String::toHexString(static_cast<juce::int64>(view.worldAddress))
                    + " rev=" + juce::String(static_cast<juce::int64>(revision)));
            }
        }
    }

    {
        const auto lifecycle = getRuntimeLifecycleDiagnostics();
        const auto rebuild = getRebuildDispatchDiagnostics();
        const auto eqCacheMiss = getEqCacheMissDiagnostics();
        const auto convRebuild = uiConvolverProcessor.getRebuildAutomationDiagnostics();
        const int shutdownPhaseValue = static_cast<int>(convo::consumeAtomic(shutdownPhase, std::memory_order_acquire));

        if (lifecycle.publishCount != rtAuxMutable_.debugLastReportedRuntimePublishCount
            || lifecycle.retireCount != rtAuxMutable_.debugLastReportedRuntimeRetireCount
            || lifecycle.reclaimCount != rtAuxMutable_.debugLastReportedRuntimeReclaimCount
            || rebuild.requestCount != rtAuxMutable_.debugLastReportedRebuildRequestCount
            || rebuild.queuedCount != rtAuxMutable_.debugLastReportedRebuildQueuedCount
            || rebuild.blockedPendingDuplicateCount != rtAuxMutable_.debugLastReportedRebuildBlockedPendingDuplicateCount
            || rebuild.blockedRecentDuplicateCount != rtAuxMutable_.debugLastReportedRebuildBlockedRecentDuplicateCount
            || rebuild.runtimeQueueFullCount != rtAuxMutable_.debugLastReportedRebuildRuntimeQueueFullCount
            || rebuild.drainedCommandCount != rtAuxMutable_.debugLastReportedRebuildDrainedCommandCount
            || rebuild.matchedRuntimeCommandCount != rtAuxMutable_.debugLastReportedRebuildMatchedRuntimeCommandCount
            || rebuild.taskSnapshotFallbackCount != rtAuxMutable_.debugLastReportedRebuildTaskSnapshotFallbackCount
            || eqCacheMiss.snapshotCreateMissCount != rtAuxMutable_.debugLastReportedEqCacheSnapshotCreateMissCount
            || eqCacheMiss.runtimeLookupMissCount != rtAuxMutable_.debugLastReportedEqCacheRuntimeLookupMissCount
            || convRebuild.requestCount != rtAuxMutable_.debugLastReportedConvolverRebuildRequestCount
            || convRebuild.deferredAfterLoadCount != rtAuxMutable_.debugLastReportedConvolverRebuildDeferredAfterLoadCount
            || convRebuild.scheduledCount != rtAuxMutable_.debugLastReportedConvolverRebuildScheduledCount
            || convRebuild.triggeredCount != rtAuxMutable_.debugLastReportedConvolverRebuildTriggeredCount
            || shutdownPhaseValue != rtAuxMutable_.debugLastReportedShutdownPhase)
        {
            rtAuxMutable_.debugLastReportedRuntimePublishCount = lifecycle.publishCount;
            rtAuxMutable_.debugLastReportedRuntimeRetireCount = lifecycle.retireCount;
            rtAuxMutable_.debugLastReportedRuntimeReclaimCount = lifecycle.reclaimCount;
            rtAuxMutable_.debugLastReportedRebuildRequestCount = rebuild.requestCount;
            rtAuxMutable_.debugLastReportedRebuildQueuedCount = rebuild.queuedCount;
            rtAuxMutable_.debugLastReportedRebuildBlockedPendingDuplicateCount = rebuild.blockedPendingDuplicateCount;
            rtAuxMutable_.debugLastReportedRebuildBlockedRecentDuplicateCount = rebuild.blockedRecentDuplicateCount;
            rtAuxMutable_.debugLastReportedRebuildRuntimeQueueFullCount = rebuild.runtimeQueueFullCount;
            rtAuxMutable_.debugLastReportedRebuildDrainedCommandCount = rebuild.drainedCommandCount;
            rtAuxMutable_.debugLastReportedRebuildMatchedRuntimeCommandCount = rebuild.matchedRuntimeCommandCount;
            rtAuxMutable_.debugLastReportedRebuildTaskSnapshotFallbackCount = rebuild.taskSnapshotFallbackCount;
            rtAuxMutable_.debugLastReportedEqCacheSnapshotCreateMissCount = eqCacheMiss.snapshotCreateMissCount;
            rtAuxMutable_.debugLastReportedEqCacheRuntimeLookupMissCount = eqCacheMiss.runtimeLookupMissCount;
            rtAuxMutable_.debugLastReportedConvolverRebuildRequestCount = convRebuild.requestCount;
            rtAuxMutable_.debugLastReportedConvolverRebuildDeferredAfterLoadCount = convRebuild.deferredAfterLoadCount;
            rtAuxMutable_.debugLastReportedConvolverRebuildScheduledCount = convRebuild.scheduledCount;
            rtAuxMutable_.debugLastReportedConvolverRebuildTriggeredCount = convRebuild.triggeredCount;
            rtAuxMutable_.debugLastReportedShutdownPhase = shutdownPhaseValue;

            diagLog("[VERIFY] tx counters lifecycle(pub/ret/reclaim)="
                + juce::String(static_cast<juce::int64>(lifecycle.publishCount)) + "/"
                + juce::String(static_cast<juce::int64>(lifecycle.retireCount)) + "/"
                + juce::String(static_cast<juce::int64>(lifecycle.reclaimCount))
                + " rebuild(req/queued/blockP/blockR/queueFull/drain/match/fallback)="
                + juce::String(static_cast<juce::int64>(rebuild.requestCount)) + "/"
                + juce::String(static_cast<juce::int64>(rebuild.queuedCount)) + "/"
                + juce::String(static_cast<juce::int64>(rebuild.blockedPendingDuplicateCount)) + "/"
                + juce::String(static_cast<juce::int64>(rebuild.blockedRecentDuplicateCount)) + "/"
                + juce::String(static_cast<juce::int64>(rebuild.runtimeQueueFullCount)) + "/"
                + juce::String(static_cast<juce::int64>(rebuild.drainedCommandCount)) + "/"
                + juce::String(static_cast<juce::int64>(rebuild.matchedRuntimeCommandCount)) + "/"
                + juce::String(static_cast<juce::int64>(rebuild.taskSnapshotFallbackCount))
                + " eqCacheMiss(create/lookup)="
                + juce::String(static_cast<juce::int64>(eqCacheMiss.snapshotCreateMissCount)) + "/"
                + juce::String(static_cast<juce::int64>(eqCacheMiss.runtimeLookupMissCount))
                + " convDebounce(req/defer/sched/trigger)="
                + juce::String(static_cast<juce::int64>(convRebuild.requestCount)) + "/"
                + juce::String(static_cast<juce::int64>(convRebuild.deferredAfterLoadCount)) + "/"
                + juce::String(static_cast<juce::int64>(convRebuild.scheduledCount)) + "/"
                + juce::String(static_cast<juce::int64>(convRebuild.triggeredCount))
                + " shutdownPhase="
                + juce::String(shutdownPhaseToString(static_cast<ShutdownPhase>(shutdownPhaseValue))));
        }
    }

    // AdaptiveCoeff authority divergence: worldGen vs live bankGen
    {
        const int worldGen = view.worldPresent
            ? static_cast<int>(view.adaptiveCoeffGeneration)
            : -1;
        const int liveBankIdx = convo::consumeAtomic(currentAdaptiveCoeffBankIndex, std::memory_order_acquire);
        const auto& bank = getAdaptiveCoeffBankForIndex(liveBankIdx);
        const int liveBankGen = static_cast<int>(convo::consumeAtomic(bank.generation, std::memory_order_acquire));

        if (worldGen != rtAuxMutable_.debugLastReportedWorldGen
            || liveBankGen != rtAuxMutable_.debugLastReportedBankGen
            || liveBankIdx != rtAuxMutable_.debugLastReportedCoeffBankIdx)
        {
            rtAuxMutable_.debugLastReportedWorldGen = worldGen;
            rtAuxMutable_.debugLastReportedBankGen = liveBankGen;
            rtAuxMutable_.debugLastReportedCoeffBankIdx = liveBankIdx;

            diagLog("[COEFF_AUTH] worldGen=" + juce::String(worldGen)
                + " bankGen=" + juce::String(liveBankGen)
                + " bankIdx=" + juce::String(liveBankIdx)
                + " lag=" + juce::String(liveBankGen - worldGen));
        }
    }

    // Adaptive bank switch count (ISR-safe atomic counter from DSPCore, read on Message Thread)
    // ★ 2026-06-23: DSP instance UUID を出力し、OLD DSP と NEW DSP の切り替えを区別可能に。
    //   runtimeUuid は DSPCore 構築時に一度設定され不変のため Timer スレッドから安全に読取可。
    {
        if (view.currentDspPresent)
        {
            const uint64_t count = view.adaptiveBankSwitchCount;
            if (count != rtAuxMutable_.debugLastReportedBankSwitchCount)
            {
                rtAuxMutable_.debugLastReportedBankSwitchCount = count;
                diagLog("[ADAPTIVE_SWITCH] dspUuid=" + juce::String(static_cast<juce::int64>(view.activeDspUuid))
                    + " count=" + juce::String(static_cast<juce::int64>(count)));
            }
        }
    }

    // 回復経路: current snapshot が欠落した状態を放置すると
    // EQ変更が演算経路へ乗らないため、Message Thread 側で自己修復する。
    const bool currentDspPresent = view.currentDspPresent;

    // T1: 公開済みRuntimeへのNonRTからの可変更新を避けるため、
    // Timerからのdither内部状態更新は行わない。

    {
        const uint64_t currentEqHash = view.snapshotEqHash;
        const bool hasEqHash = (currentEqHash != 0);
        const bool lookupMiss = hasEqHash && !eqCacheManager.containsNonRt(currentEqHash);

        if (lookupMiss)
        {
            const bool missEdge = (!rtAuxMutable_.debugEqCacheLookupMissLatched)
                || (rtAuxMutable_.debugEqCacheLookupMissLatchedHash != currentEqHash);

            if (missEdge)
            {
                convo::fetchAddAtomic(rtAuxMutable_.eqCacheRuntimeLookupMissCountNonRt,
                                      static_cast<std::uint64_t>(1),
                                      std::memory_order_acq_rel);
                rtAuxMutable_.debugEqCacheLookupMissLatched = true;
                rtAuxMutable_.debugEqCacheLookupMissLatchedHash = currentEqHash;
            }
        }
        else
        {
            rtAuxMutable_.debugEqCacheLookupMissLatched = false;
            rtAuxMutable_.debugEqCacheLookupMissLatchedHash = 0;
        }
    }

    if (!isShutdownInProgress()
        && currentDspPresent
        && !m_coordinator.isFading()
        && ! currentSnapshotPresent)
    {
        diagLog("[VERIFY] snapshot bootstrap: current was null, creating snapshot from current state");
        const auto snapshotGeneration = view.worldPresent
            ? view.generation
            : convo::consumeAtomic(lastCommittedRuntimeGeneration_, std::memory_order_acquire);
        createSnapshotFromCurrentState(snapshotGeneration);
        diagLog("[VERIFY] snapshot bootstrap: createSnapshotFromCurrentState done");
    }

    {
        const uint64_t createdHash = convo::consumeAtomic(rtAuxMutable_.debugLastCreatedEqHash, std::memory_order_acquire);
        const int dspReady = currentDspPresent ? 1 : 0;
        const int coordIsFading = m_coordinator.isFading() ? 1 : 0;
        const int updateFadeReturned = coordIsFading;
        const int fromNull = currentSnapshotPresent ? 0 : 1;
        const int toNull = -1;

        if (createdHash != rtAuxMutable_.debugLastReportedCreatedEqHash ||
            dspReady != rtAuxMutable_.debugLastReportedDspReady)
        {
            rtAuxMutable_.debugLastReportedCreatedEqHash = createdHash;
            rtAuxMutable_.debugLastReportedDspReady = dspReady;
            diagLog("[VERIFY] EQ reflection createdHash=0x"
                + juce::String::toHexString(static_cast<juce::int64>(createdHash))
                + " dspReady=" + juce::String(dspReady)
                + " coordFading=" + juce::String(coordIsFading)
                + " updRet=" + juce::String(updateFadeReturned)
                + " fromNull=" + juce::String(fromNull)
                + " toNull=" + juce::String(toNull));
        }
    }

    if (!isShutdownInProgress()
        && hasRebuildReason(RebuildReason::DeferredStructural))
    {
        const uint64_t intentId = nextRebuildTelemetryIntentId();
        const int64_t dueTicks = convo::consumeAtomic(deferredStructuralRebuildDueTicks_, std::memory_order_acquire);
        const int64_t nowTicks = juce::Time::getHighResolutionTicks();

        if (dueTicks > 0 && nowTicks >= dueTicks)
        {
            clearRebuildReason(RebuildReason::DeferredStructural);
            convo::publishAtomic(deferredStructuralRebuildDueTicks_, 0, std::memory_order_release);

            if (uiConvolverProcessor.isIRLoaded())
            {
                diagLog("[DIAG] timerCallback: issuing deferred Structural rebuild after prepared IR apply");
                emitRebuildTelemetry(RebuildTelemetryEvent::Deferred,
                                     intentId,
                                     RebuildTelemetryReason::DeferredStructuralDue,
                                     RebuildTelemetryDecision::Released,
                                     0,
                                     0,
                                     RebuildTelemetryClass::Structural,
                                     RebuildTelemetryPolicy::NA,
                                     "deferred_structural");
                submitRebuildIntent(convo::RebuildKind::Structural,
                                    RebuildTelemetryReason::DeferredStructuralRebuildRequested,
                                    RebuildTelemetryClass::Structural,
                                    RebuildTelemetryPolicy::Replaceable);

                ++pendingIRGeneration;
                setIRChangeFlag();

                const LearningCommand cmd {
                    LearningCommand::Type::IRChanged,
                    false,
                    convo::consumeAtomic(pendingLearningMode, std::memory_order_acquire),
                    pendingIRGeneration
                };

                if (!enqueueLearningCommand(cmd))
                {
                    DBG("[AudioEngine] timerCallback: deferred command queue overflow");
                }
            }
        }
    }

    if (isShutdownInProgress())
        emitEvidenceTickNonRt(true);

    if (!isShutdownInProgress()
        && hasRebuildReason(RebuildReason::DeferredFinalizeAware))
    {
        const uint64_t intentId = nextRebuildTelemetryIntentId();
        static constexpr int kFinalizeDeferMaxDurationMs = 2000;
        const int64_t nowTicks = juce::Time::getHighResolutionTicks();
        const int64_t ticksPerSecond = juce::Time::getHighResolutionTicksPerSecond();
        const int64_t maxDeferTicks = (ticksPerSecond * kFinalizeDeferMaxDurationMs) / 1000;

        int64_t firstSeenTicks = convo::consumeAtomic(deferredFinalizeFirstSeenTicks_, std::memory_order_acquire);
        if (firstSeenTicks <= 0)
        {
            convo::publishAtomic(deferredFinalizeFirstSeenTicks_, nowTicks, std::memory_order_release);
            firstSeenTicks = nowTicks;
        }

        const int64_t elapsedTicks = (nowTicks >= firstSeenTicks) ? (nowTicks - firstSeenTicks) : 0;
        const bool timedOut = (maxDeferTicks > 0) && (elapsedTicks >= maxDeferTicks);
        const double elapsedMs = (ticksPerSecond > 0)
            ? (static_cast<double>(elapsedTicks) * 1000.0 / static_cast<double>(ticksPerSecond))
            : 0.0;

        const int queuedGeneration = convo::consumeAtomic(rebuildRequestGeneration, std::memory_order_acquire);
        const int committedGeneration = convo::consumeAtomic(lastCommittedRebuildGeneration, std::memory_order_acquire);
        const bool outstandingRebuild = queuedGeneration > committedGeneration;
        const bool irLoaded = uiConvolverProcessor.isIRLoaded();
        const bool irFinalized = uiConvolverProcessor.isIRFinalized();
        const bool irLoading = uiConvolverProcessor.isLoadingIR();
                const bool structuralDeferred = hasRebuildReason(RebuildReason::DeferredStructural);
        const bool pendingIrChange = convo::consumeAtomic(m_pendingIRChange, std::memory_order_acquire);

        // IR 遷移が完全に落ち着いてから 1 回だけ再構築を発火する。
        const bool finalizeReady = (!irLoaded || irFinalized)
            && !irLoading
            && !structuralDeferred
            && !pendingIrChange
            && !outstandingRebuild;

        if (finalizeReady || timedOut)
        {
            clearRebuildReason(RebuildReason::DeferredFinalizeAware);
            convo::publishAtomic(deferredFinalizeFirstSeenTicks_, 0, std::memory_order_release);

            const double sr = convo::consumeAtomic(currentSampleRate, std::memory_order_acquire);
            if (!m_isRestoringState && sr > 0.0)
            {
                if (timedOut && !finalizeReady)
                {
                    diagLog("[DIAG] timerCallback: finalize defer timeout reached, forcing rebuild dispatch");
                    emitRebuildTelemetry(RebuildTelemetryEvent::ForcedDispatch,
                                         intentId,
                                         RebuildTelemetryReason::DeferredFinalizeRebuildRequested,
                                         RebuildTelemetryDecision::Dispatched,
                                         0,
                                         0,
                                         RebuildTelemetryClass::FinalizeAware,
                                         RebuildTelemetryPolicy::MustExecute,
                                         "deferred_finalize_timeout",
                                         elapsedMs);
                }
                else
                {
                    diagLog("[DIAG] timerCallback: issuing deferred finalize-aware rebuild");
                    emitRebuildTelemetry(RebuildTelemetryEvent::Deferred,
                                         intentId,
                                         RebuildTelemetryReason::DeferredFinalizeReady,
                                         RebuildTelemetryDecision::Released,
                                         0,
                                         0,
                                         RebuildTelemetryClass::FinalizeAware,
                                         RebuildTelemetryPolicy::NA,
                                         "deferred_finalize_aware");
                }

                submitRebuildIntent(convo::RebuildKind::Structural,
                                    RebuildTelemetryReason::DeferredFinalizeRebuildRequested,
                                    RebuildTelemetryClass::FinalizeAware,
                                    RebuildTelemetryPolicy::MustExecute);
            }
        }
    }

    processLearningCommands();
    processDeferredLearningActions();

    // ★ XFADE start 検出: crossfadeRuntime_ が非pending→pendingに遷移した瞬間を記録
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    {
        const bool hasFading = view.fadingDspPresent;
        const bool hasPendingCrossfade = view.crossfadePending || view.useDryAsOld;

        static bool s_prevPending = false;
        const bool nowPending = crossfadeRuntime_.isPending();
        if (nowPending && !s_prevPending) {
            const double expectedSec = crossfadeRuntime_.getQueuedFadeTimeSec();
        const uint64_t gen = view.generation;
            const auto seq = convo::fetchAddAtomic(diagSequenceCounter(), uint64_t{1}, std::memory_order_acq_rel) + 1u;
            diagLog(diagPrefix(gen) + " [Seq=" + juce::String(static_cast<juce::int64>(seq))
                + "] [XFADE] start expected=" + juce::String(expectedSec, 3) + "s");
        }
        s_prevPending = nowPending;
    }
#endif

    // Grace period に基づく安全なリリース遅延を実行する。
    processDeferredReleases();

    // ★ STG-11-D3: affinity failure observation の NonRT 診断。
    //   RT 側（applyMmcssPriority）が lock-free atomic に記録した failure を
    //   既存 diagLog backend で出力する。RT から backend には到達しない。
    reportAffinityFailureIfRecorded();
    // ★ STG-11-D4: success observation の NonRT 診断（同一 execution point）。
    //   RT 側が記録した success を既存 diagLog backend で出力する。
    //   新規 timer / thread / worker / authority は作らない。
    reportSuccessIfRecorded();
    // ★ STG-11-D5: MMCSS registration/revert observation の NonRT 診断（同一 execution point）。
    //   RT 側（tryApplyMmcssForSelfManagedThread / revertMmcssOnAudioThread）が
    //   lock-free atomic に記録した event を Mmcss.cpp の既存 diagLog backend で出力する。
    reportMmcssEventIfRecorded();

    const bool fadeCompleted = m_coordinator.tryCompleteFade();
    if (fadeCompleted)
    {
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        // ★ XFADE completed ログ（既存のfade完了ブロックに追記）
        {
            const double elapsedSec = static_cast<double>(crossfadeRuntime_.getFadeAgeUs()) / 1'000'000.0;
            const double expectedSec = crossfadeRuntime_.getQueuedFadeTimeSec();
        const uint64_t gen = view.generation;
            const auto seq = convo::fetchAddAtomic(diagSequenceCounter(), uint64_t{1}, std::memory_order_acq_rel) + 1u;
            diagLog(diagPrefix(gen) + " [Seq=" + juce::String(static_cast<juce::int64>(seq))
                + "] [XFADE] completed: elapsed=" + juce::String(elapsedSec, 3) + "s"
                + " expected=" + juce::String(expectedSec, 3) + "s");
        }
#endif
        // ★ Phase 5 Gate 3: DSP クロスフェードの完了処理はこのブロックでは行わない。
        //   GlobalSnapshot の fade（m_coordinator）と DSP crossfade（CrossfadeRuntime）は
        //   別権威である。DSP 側の完了は pollDspCrossfadeCompletionNonRt（AudioThread ack）
        //   だけが判定し、World から fading が消えるまで退役させない。
        //   旧実装はここで fading slot をクリアして Observe を出していたため、公開 World が
        //   fading DSP を参照している間に物理破棄する UAF を生んだ（Gate 3 C0000005）。

        // Phase4: フェード完了時の RuntimeGraph を idle 状態へ同期する。
        // ★ Phase 5 Gate 2B: Guard B（MT:TimerFade）。
        //   identity → activeHandle → Pin → Build → Registry 登録 → Enqueue の順序を守る。
        //   Receipt の同期待ちは行わない。Pin は registry が commit まで保持する。
        {
            // ★ Timer residual UAF (Issue #313): basis は Reader の World 取得より前に取る。
            //   buildLegacyWorld() の build 時 basis と current DSP が別 commit 時点に
            //   属するのを防ぐ。build 後に previousSequenceId をこの値で上書きする。
            const auto idleBasisSequence = getLastCommittedPublicationSequence();
            const convo::RuntimeReaderContext fadeCtx{ messageThreadRcuReader,
                                                       convo::ObserveChannel::Message,
                                                       mtTimerFadeTagId_ };
            const auto fadeHandle = makeRuntimeReadHandle(fadeCtx);
            const auto* latestWorld = getRuntimeWorldFromReadHandle(fadeHandle);
            auto* currentAfterFade = resolveActiveRuntimeDSPFromRuntimeWorldOnly(fadeHandle);

            const bool identityOk = view.worldPresent
                && (latestWorld != nullptr)
                && ! isShutdownInProgress()
                && ! crossfadeRuntime_.isPending()
                && (latestWorld->topology.runtimeUuid == view.runtimeUuid)
                && (latestWorld->topology.fadingRuntimeUuid == view.fadingRuntimeUuid)
                && (reinterpret_cast<std::uintptr_t>(latestWorld->engine.current) == view.activeDspAddress);

            if (! identityOk || currentAfterFade == nullptr)
            {
                convo::fetchAddAtomic(idlePublishSkippedCount_, std::uint64_t{1}, std::memory_order_acq_rel);
            }
            else
            {
                const auto activeHandle = dspHandleRuntime_.getActiveRuntimeDSPHandle();
                auto pin = tryPinDSPHandle(activeHandle);

                if (! pin || pin.get() != currentAfterFade)
                {
                    convo::fetchAddAtomic(idlePublishPinFailureCount_, std::uint64_t{1}, std::memory_order_acq_rel);
                }
                else
                {
#if defined(CONVOPEQ_ENABLE_TEST_HOOKS) && CONVOPEQ_ENABLE_TEST_HOOKS
                    // ★ Issue #317-A (2026-12-15): 検証ビルド専用。GlobalSnapshot fade 完了の
                    //   inline 経路（timerCallback の tryCompleteFade ブロック）で、pin 取得成功後・
                    //   World build 直前に競合 commit を注入する。path=2 はこの inline 経路を表す
                    //   （helper 経路 tryPublishIdleWorldFireAndForget の hook は path=1 のまま）。
                    if (auto* hook = convo::consumeAtomic(idlePublishBeforeBuildHook,
                                                          std::memory_order_acquire))
                        hook(convo::consumeAtomic(idlePublishBeforeBuildHookCtx,
                                                  std::memory_order_acquire), 2);
#endif
                    // ★ Issue #328 候補1A: Pin 取得 → Hook → Producer Lease → 採番 →
                    //   build → Pin Registry 登録 → Enqueue。Hook は Lease 取得より前。
                    auto lease = acquirePublishProducerLease();
                    if (!lease.active())
                    {
                        pin = convo::isr::DSPHandlePin{};
                        convo::fetchAddAtomic(idlePublishEnqueueFailureCount_, std::uint64_t{1},
                                              std::memory_order_acq_rel);
                    }
                    else
                    {
                        auto worldBuilder = convo::RuntimeBuilder(*this);
                        // ★ P0-A (F1): 自然完了の idle World も active DSP を正本とする
                        //   （currentBuildSnapshot_ は最新の build 要求であり commit 済み DSP ではない）。
                        auto worldOwner = worldBuilder.buildRuntimePublishWorld(
                            lease,
                            currentAfterFade, nullptr,
                            convo::TransitionPolicy::SmoothOnly, 0.0, false,
                            nullptr,
                            fadeHandle);

                        if (!worldOwner)
                        {
                            pin = convo::isr::DSPHandlePin{};
                            convo::fetchAddAtomic(idlePublishBuildFailureCount_, std::uint64_t{1}, std::memory_order_acq_rel);
                        }
                        else
                        {
                            // ★ Timer residual UAF (Issue #313): Reader 取得前の basis を固定する。
                            worldOwner->publication.previousSequenceId = idleBasisSequence;
                            const auto seq = worldOwner->publication.sequenceId;

                            PinToken pinToken {};
                            const auto insertOutcome =
                                pendingPublishPins_.tryInsert (seq, pin, pinToken);
                            if (insertOutcome != TryInsertOutcome::Inserted)
                            {
                                pin = convo::isr::DSPHandlePin{};
                                convo::fetchAddAtomic(idlePublishPinRegistryRejectedCount_, std::uint64_t{1},
                                                      std::memory_order_acq_rel);
                            }
                            else
                            {
                                // ★ PR-1 (R5R2_43): Enqueue 失敗時の Registry 解放は token を
                                //   cleanup context に値コピーし、Producer Lease 解放前に実行する。
                                struct PinRegistryCleanup {
                                    PendingPublishPinRegistry* registry = nullptr;
                                    PinToken token {};
                                } cleanupCtx { &pendingPublishPins_, pinToken };
                                auto cleanupFn = [](void* ctx) noexcept {
                                    auto* c = static_cast<PinRegistryCleanup*>(ctx);
                                    if (c != nullptr && c->registry != nullptr)
                                        (void) c->registry->releaseByToken (c->token, ReleaseReason::EnqueueFailure);
                                };
                                // 登録後は registry が Pin を所有する。Enqueue は handle 値だけを使い、
                                // insert 後に DSP を dereference しない（Shutdown の drain と競合しても安全）。
                                auto result = enqueueRuntimePublicationFireAndForget(
                                    std::move(lease),
                                    std::move(worldOwner),
                                    RegistrationContext::alreadyRegistered(activeHandle),
                                    convo::isr::DSPHandle::null(),
                                    0,
                                    true,
                                    cleanupFn,
                                    &cleanupCtx);

                                if (!result.enqueued())
                                {
                                    convo::fetchAddAtomic(idlePublishEnqueueFailureCount_, std::uint64_t{1},
                                                          std::memory_order_acq_rel);
                                }
                            }
                        }
                    }
                }
            }
        }   // Guard B 解放

        // ★ D135-3 Gate 2 Rev.2 §1-1 (S0): natural fade completion — episode 会計の正常終端。
        //   tryCompleteFade() の CAS edge（ramp 実走破）でのみ到達し、timeout recovery /
        //   EmergencyDrain は m_fade 非接触のため本点は誘発されない（Gate 3 R4 証明）。
        //   F6-4 wake（下段）より先行し、wake 時に reset 済み budget を保証する。
        if (runtimeOrchestrator_ != nullptr)
            runtimeOrchestrator_->resetRedriveBudget();

        sendChangeMessage();

        // ★ F6-4: fade-complete wake — fading が解消され idle world commit 済みになった時点で、
        //   保留中の deferred publish があれば RebuildThread に再評価を依頼する（wake request のみ）。
        //   - fade 完了前には発火しない（本ブロック自体が fadeCompleted 時のみ実行）
        //   - deferred 不在なら no-op（hasDeferredRequest() ガード）
        //   - shutdown 中は wake しない
        //   - recoveryRetryReady には触れない（provenance 非汚染・wasRecoveryWake=false のまま）
        //   - publish decision / retire / reclaim は行わない（決定権不変）
        //   lock ordering: timerCallback 本体は mutex 非保持、rebuildMutex はリーフレール
        //   （recovery handoff Timer.cpp:1746-1751 と同型）。
        if (!isShutdownInProgress()
            && runtimeOrchestrator_ != nullptr
            && runtimeOrchestrator_->hasDeferredRequest())
        {
            {
                std::lock_guard<std::mutex> lock(rebuildMutex);
                publishRetryReady = true;
            }
            rebuildCV.notify_one();
        }
    }

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // ★ work70: [MEM_SNAP] Publish snapshot (timerCallback 毎に定期出力)
    {
        const uint64_t gen = view.generation;
        const uint64_t nucBytes = convo::diag::allocatedBytes();
        const uint64_t nucPeak  = convo::diag::peakBytes();
        const uint64_t nucTotalA = convo::diag::totalAllocBytes();
        const uint64_t nucTotalF = convo::diag::totalFreedBytes();
        const uint32_t lostFree = convo::diag::lostFreeCount();
        const uint32_t curZeroAlloc = convo::diag::zeroAllocSizeCount();
        const int32_t deltaZero = static_cast<int32_t>(curZeroAlloc) - static_cast<int32_t>(lastZeroAllocCount_);
        lastZeroAllocCount_ = curZeroAlloc;
        auto osMem = getProcessMemoryInfo();
        const uint64_t retireBytes = m_retireRouter ? m_retireRouter->pendingRetireBytes() : 0;
        const uint32_t pendingCount = m_retireRouter ? m_retireRouter->pendingRetireCount() : 0;
        const uint32_t trackedPending = m_retireRouter ? m_retireRouter->trackedPendingEntries() : 0;
        const double trackedRatio = m_retireRouter ? m_retireRouter->trackedRatio() : 0.0;
        const uint64_t overflow = m_retireRouter ? m_retireRouter->overflowCount() : 0;
        const int64_t deltaOverflow = static_cast<int64_t>(overflow) - static_cast<int64_t>(lastOverflowCount_);
        lastOverflowCount_ = overflow;

        // ★ Bug#2-a: RetireRouter 診断ログ（overflow / delta / queueUsage / epochGap）
        if (overflow > 0 || deltaOverflow > 0) {
            constexpr double kQueueCapacity = 4096.0;
            const double queueUsage = 100.0 * static_cast<double>(pendingCount) / kQueueCapacity;
            DBG("[RetireRouter] overflow=" << overflow << " delta=" << deltaOverflow
                << " pending=" << pendingCount << " queueUsage=" << static_cast<int>(queueUsage) << "%"
                << " trackedRatio=" << trackedRatio);
        }
        if (pendingCount > 0) {
            const uint64_t currentEpoch = m_retireRouter ? m_retireRouter->currentEpoch() : 0;
            const uint64_t minReaderEpoch = m_retireRouter ? m_retireRouter->minReaderEpoch() : 0;
            if (currentEpoch > minReaderEpoch + 10) {
                DBG("[RetireRouter] epochGap=" << (currentEpoch - minReaderEpoch)
                    << " currentEpoch=" << currentEpoch << " minReaderEpoch=" << minReaderEpoch
                    << " pending=" << pendingCount);
            }
        }

        const uint64_t reclaim = m_retireRouter ? m_retireRouter->reclaimAttemptCount() : 0;
        const uint32_t nucLive = convo::MKLNonUniformConvolver::liveCount.load(std::memory_order_relaxed);
        const uint32_t dspCoreLiveCount = AudioEngine::DSPCore::liveCount.load(std::memory_order_relaxed);
        const uint32_t stereoLiveCount = ConvolverProcessor::getStereoLiveCount();
        const uint64_t otherPrivate = convo::diag::computeOtherPrivate(osMem.privateUsageMB, nucBytes, retireBytes);

        // ★ work70 P1-c: retiringGeneration — DSPLifetimeManager が唯一の Authority
        DSPLifetimeManager lm(*this);
        const uint64_t retireGen = lm.retiringGeneration();

        // ★ v8.3 P-DIAG: TrackedMemoryStatistics — アクティブ DSPCore のメモリ内訳
        double dspTrackedTotalMB = 0.0;
        double dspOversamplingMB = 0.0;
        double dspEqMB = 0.0;
        double dspAlignedMB = 0.0;
        double dspLatencyMB = 0.0;
        // ★ D172-3 (D172-2 contract): TRK source = RuntimeWorld current DSP
        //   Guard D の Reader 区間で world current を解決する。world 未公開時は TRK = 0。
        {
            // ★ Phase 5 Gate 2B: Guard D（MT:TimerDiag）。TRK 統計は診断ビルドだけが取得する。
            const convo::RuntimeReaderContext diagCtx{ messageThreadRcuReader,
                                                       convo::ObserveChannel::Message,
                                                       mtTimerDiagTagId_ };
            const auto diagHandle = makeRuntimeReadHandle(diagCtx);
            if (auto* activeDSP = resolveActiveRuntimeDSPFromRuntimeWorldOnly(diagHandle))
            {
                auto stats = activeDSP->collectTrackedMemoryStatistics();
                dspTrackedTotalMB = stats.totalTracked() / (1024.0 * 1024.0);
                dspOversamplingMB = stats.oversampling / (1024.0 * 1024.0);
                dspEqMB = stats.eqProcessor / (1024.0 * 1024.0);
                dspAlignedMB = stats.alignedBuffers / (1024.0 * 1024.0);
                dspLatencyMB = stats.latencyBuffers / (1024.0 * 1024.0);
            }
        }

        juce::Logger::writeToLog(juce::String::formatted(
            "[MEM_SNAP] PUBLISH gen=%llu | NUC: live=%u alloc=%.0fMB peak=%.0fMB tA=%.0fGB tF=%.0fGB lost=%u zero=%u(d=%+d) | "
            "DC: live=%u SC: live=%u | Ret: pend=%u trBytes=%.1fMB tr=%u/%u(%.0f%%) ovf=%llu rec=%llu gen=%llu | "
            "Priv=%lluMB WS=%lluMB | Other=%.0fMB | TRK: total=%.1f OS=%.1f EQ=%.1f AL=%.1f LT=%.1fMB",
            (unsigned long long)gen, (unsigned)nucLive,
            nucBytes/(1024.0*1024.0), nucPeak/(1024.0*1024.0),
            nucTotalA/(1024.0*1024.0*1024.0), nucTotalF/(1024.0*1024.0*1024.0),
            (unsigned)lostFree, (unsigned)curZeroAlloc, (int)deltaZero,
            (unsigned)dspCoreLiveCount, (unsigned)stereoLiveCount,
            (unsigned)pendingCount, retireBytes/(1024.0*1024.0),
            (unsigned)trackedPending, (unsigned)pendingCount, trackedRatio*100.0,
            (unsigned long long)overflow, (unsigned long long)reclaim,
            (unsigned long long)retireGen,
            (unsigned long long)osMem.privateUsageMB, (unsigned long long)osMem.workingSetMB,
            otherPrivate/(1024.0*1024.0),
            dspTrackedTotalMB, dspOversamplingMB, dspEqMB, dspAlignedMB, dspLatencyMB));

        // ★ WORK113 変更1: 帰属の 1 行サマリ（レジストリ＋メタ disposition）。
        {
            // 起動初期（CLI ログファイルが開く前）のイベントを 1 回だけ吐き出す。
            static std::atomic<bool> s_recentFlushed { false };
            if (! convo::exchangeAtomic(s_recentFlushed, true, std::memory_order_acq_rel))
                convo::diag::registry().flushRecentLog();

            const auto totals = convo::diag::registry().totals();
            const auto counters = (m_retireRouter != nullptr)
                ? m_retireRouter->metaCounters()
                : convo::isr::ISRRetireRouter::MetaCounters {};
            const auto head = m_epochDomain.inspectRetireHead();
            juce::Logger::writeToLog(juce::String::formatted(
                "[MEM_ATTR] liveCores=%u deferredCores=%u measuredCoreBytes=%llu "
                "convolvers=%u measuredConvolverBytes=%llu retireEntries=%u "
                "headMeta=%d headOwner=%llu headBytes=%llu "
                "metaSized=%llu metaStored=%llu metaLostQ=%llu metaLostE=%llu metaLostT=%llu "
                "metaUnsupported=%llu consistent=%d overflow=%u unregisteredCreated=%u",
                static_cast<unsigned>(totals.liveOnlyCores),
                static_cast<unsigned>(totals.deferredCores),
                static_cast<unsigned long long>(totals.measuredCoreBytes),
                static_cast<unsigned>(totals.liveConvolvers),
                static_cast<unsigned long long>(totals.measuredConvolverBytes),
                static_cast<unsigned>(pendingCount),
                head.metaAvailable ? 1 : 0,
                static_cast<unsigned long long>(head.ownerId),
                static_cast<unsigned long long>(head.measuredBytes),
                static_cast<unsigned long long>(counters.sized),
                static_cast<unsigned long long>(counters.stored),
                static_cast<unsigned long long>(counters.lostQuarantine),
                static_cast<unsigned long long>(counters.lostEmergency),
                static_cast<unsigned long long>(counters.lostTerminal),
                static_cast<unsigned long long>(counters.unsupportedProvider),
                totals.consistent() ? 1 : 0,
                static_cast<unsigned>(totals.overflowCount),
                static_cast<unsigned>(totals.unregisteredCreated)));
        }
    }
#endif

    // ★ Phase 5 Gate 3: 旧フォールバック（!m_coordinator.isFading() で fading slot をクリアし
    //   Observe を出す）は、DSP crossfade が進行中でも World 参照中の DSP を退役させる UAF 経路だった。
    //   ここでは「退役候補として登録する」だけにし、World から参照が消えるまで退役しない。
    if (! isShutdownInProgress())
    {
        if (! crossfadeRuntime_.isPending())
        {
            if (auto* leftover = convo::consumeAtomic(fadingRuntimeDSPSlot, std::memory_order_acquire))
            {
                // ★ Phase 5 IRFix-R: handle が null の個体は Observe を投入できない。
                //   完了時に捕捉済み handle を保持している場合はラッチ（再試行）が所有権を持つ。
                //   ここで null handle を登録すると「退役したように見えて実体が残る」ため行わない。
                const auto leftoverHandle = dspHandleRuntime_.getFadingRuntimeDSPHandle();
                if (! leftoverHandle.isNull())
                {
                    notePendingDspRetireNonRt(leftover,
                                              leftoverHandle,
                                              convo::isr::CrossfadeId {},
                                              0);
                }
            }
        }
    }

    // 内部プロセッサのクリーンアップを実行する。
    // ★ Phase 5 Gate 2B: Guard C（MT:TimerCleanup）。shutdown 中は実行しない（cleanup 自体は削除しない）。
    if (! isShutdownInProgress())
    {
        const convo::RuntimeReaderContext cleanupCtx{ messageThreadRcuReader,
                                                      convo::ObserveChannel::Message,
                                                      mtTimerCleanupTagId_ };
        const auto cleanupHandle = makeRuntimeReadHandle(cleanupCtx);
        if (auto* dsp = resolveActiveRuntimeDSPFromRuntimeWorldOnly(cleanupHandle))
        {
            dsp->eqState->cleanupForRuntime();
            dsp->convolverState->cleanupForRuntime();

            // M2: PsychoacousticDither の RNG リングは Audio Thread 外で補充する。
            // timerCallback は Message Thread で実行されるため、RT 制約に抵触しない。
            const bool activePsychoacoustic = (dsp->noiseShaperType == NoiseShaperType::Psychoacoustic);
            if (activePsychoacoustic && dsp->ditherBitDepth > 0)
                dsp->dither.refillRandomRingNonRt();

            const bool activeFixed4Tap = (dsp->noiseShaperType == NoiseShaperType::Fixed4Tap);
            const bool activeFixed15Tap = (dsp->noiseShaperType == NoiseShaperType::Fixed15Tap);
            const bool activeDitherEnabled = (dsp->ditherBitDepth > 0);

            if (activeFixed4Tap && activeDitherEnabled)
            {
                dsp->fixedNoiseShaper.setDiagnosticsWindowSamples(
                    static_cast<uint32_t>(convo::consumeAtomic(fixedNoiseWindowSamples, std::memory_order_acquire)));

                const uint32 now = juce::Time::getMillisecondCounter();
                const uint32 intervalMs = static_cast<uint32>(
                    std::max(250, convo::consumeAtomic(fixedNoiseLogIntervalMs, std::memory_order_acquire)));
                if ((now - rtAuxMutable_.fixedNoiseLastLogMs) >= intervalMs)
                {
                    rtAuxMutable_.fixedNoiseLastLogMs = now;
                    const auto diag = dsp->fixedNoiseShaper.getDiagnostics();
                    if (diag.windowSamples > 0)
                    {
                        DBG_LOG(
                            "[Fixed4Tap] bitDepth=" + juce::String(diag.bitDepth)
                            + " rmsL=" + juce::String(diag.rmsErrorL, 9)
                            + " rmsR=" + juce::String(diag.rmsErrorR, 9)
                            + " peak=" + juce::String(diag.peakAbsError, 9)
                            + " windowSamples=" + juce::String((int)diag.windowSamples));
                    }
                    else
                    {
                        DBG_LOG(
                            "[Fixed4Tap] waiting for diagnostics window"
                            " (bitDepth=" + juce::String(dsp->ditherBitDepth)
                            + ", targetWindow=" + juce::String(convo::consumeAtomic(fixedNoiseWindowSamples, std::memory_order_acquire))
                            + ")");
                    }
                }
            }
            else if (activeFixed15Tap && activeDitherEnabled)
            {
                dsp->fixed15TapNoiseShaper.setDiagnosticsWindowSamples(
                    static_cast<uint32_t>(convo::consumeAtomic(fixedNoiseWindowSamples, std::memory_order_acquire)));

                const uint32 now = juce::Time::getMillisecondCounter();
                const uint32 intervalMs = static_cast<uint32>(
                    std::max(250, convo::consumeAtomic(fixedNoiseLogIntervalMs, std::memory_order_acquire)));
                if ((now - rtAuxMutable_.fixedNoiseLastLogMs) >= intervalMs)
                {
                    rtAuxMutable_.fixedNoiseLastLogMs = now;
                    const auto diag = dsp->fixed15TapNoiseShaper.getDiagnostics();
                    if (diag.windowSamples > 0)
                    {
                        DBG_LOG(
                            "[Fixed15Tap] bitDepth=" + juce::String(diag.bitDepth)
                            + " rmsL=" + juce::String(diag.rmsErrorL, 9)
                            + " rmsR=" + juce::String(diag.rmsErrorR, 9)
                            + " peak=" + juce::String(diag.peakAbsError, 9)
                            + " windowSamples=" + juce::String((int)diag.windowSamples));
                    }
                    else
                    {
                        DBG_LOG(
                            "[Fixed15Tap] waiting for diagnostics window"
                            " (bitDepth=" + juce::String(dsp->ditherBitDepth)
                            + ", targetWindow=" + juce::String(convo::consumeAtomic(fixedNoiseWindowSamples, std::memory_order_acquire))
                            + ")");
                    }
                }
            }
        }
    }

    // ★ P1-8: RuntimeHealthMonitor tick（shutdown 中はスキップ）
    if (!isShutdownInProgress()) {
        m_healthMonitor.tick();
    }


    // ★ RTTraceRelay drain: リングバッファ消費（lock-free、~50ms周期）
    rtTraceRelay_.drain();

    // UI用プロセッサのクリーンアップ
    uiEqEditor.cleanup();
    uiConvolverProcessor.cleanup();

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // ★ Step 5-III-A: Periodic Terminal telemetry observation capture (every 100ms timer tick)
    //   NOT a change-triggered diagnostic — this is a correlated measurement probe.
    //   Scenario identifier is external/manual (annotated in log post-hoc); no embedded detection logic.
    {
        const auto obs = getRuntimeBackpressureTelemetry();
        const uint64_t gen = view.generation;
        diagLog(diagPrefix(gen)
            + " [D101_9_T5_OBS]"
            + " T_store=" + juce::String(static_cast<juce::int64>(obs.terminalStoreCount))
            + " T_drainAll=" + juce::String(static_cast<juce::int64>(obs.terminalDrainAllCount))
            + " T_drainEntry=" + juce::String(static_cast<juce::int64>(obs.terminalDrainEntryCount))
            + " T_peak=" + juce::String(static_cast<int>(obs.terminalPeakResident))
            + " T_resident=" + juce::String(static_cast<juce::int64>(obs.terminalResident))
            + " Q_resident=" + juce::String(static_cast<juce::int64>(obs.quarantineResident))
            + " E_resident=" + juce::String(static_cast<juce::int64>(obs.emergencyQuarantineResident))
            + " activeReaders=" + juce::String(static_cast<int>(obs.activeReaderCount))
            + " minEpoch=" + juce::String(static_cast<juce::int64>(obs.minReaderEpoch))
            + " pendingRetire=" + juce::String(static_cast<int>(obs.pendingRetireCount))
            + " pressureLevel=" + juce::String(obs.retirePressureLevel));
    }

    // ★ 計測ログ: Backpressure 診断（変化時のみ [BACKPRESSURE] として出力）
    {
        const auto backpressure = getRuntimeBackpressureTelemetry();
        if (backpressure.retireQueueDepth != rtAuxMutable_.debugLastReportedRetireQueueDepth
            || backpressure.fallbackQueueDepth != rtAuxMutable_.debugLastReportedFallbackQueueDepth
            || backpressure.quarantineResident != rtAuxMutable_.debugLastReportedQuarantineResident
            || backpressure.retirePressureLevel != rtAuxMutable_.debugLastReportedRetirePressureLevel)
        {
            rtAuxMutable_.debugLastReportedRetireQueueDepth = backpressure.retireQueueDepth;
            rtAuxMutable_.debugLastReportedFallbackQueueDepth = backpressure.fallbackQueueDepth;
            rtAuxMutable_.debugLastReportedQuarantineResident = backpressure.quarantineResident;
            rtAuxMutable_.debugLastReportedRetirePressureLevel = backpressure.retirePressureLevel;

        const uint64_t gen = view.generation;
            diagLog(diagPrefix(gen) + " [BACKPRESSURE] retireDepth="
                + juce::String(static_cast<juce::int64>(backpressure.retireQueueDepth))
                + " fallback=" + juce::String(static_cast<juce::int64>(backpressure.fallbackQueueDepth))
                + " quarantine=" + juce::String(static_cast<juce::int64>(backpressure.quarantineResident))
                + " pressureLevel=" + juce::String(backpressure.retirePressureLevel));
        }
    }

    // ★ メモリ情報のキャッシュ
    // MEMブロックで毎秒更新。XRUN消費ループではこのキャッシュを参照して
    // GetProcessMemoryInfo() の多重呼び出しを避ける。
    static ProcessMemoryInfo s_cachedMemInfo {};

    // ★ 計測ログ: Memory 定期ログ（1秒ごと・常時出力）+ PageFault Delta警告
    {
        static uint64_t lastMemLogUs = 0;
        static constexpr int kEwmaWarmupSamples = 10;
        static constexpr uint64_t kAbsoluteThreshold = 50000;

        const auto nowUs = convo::getCurrentTimeUs();
        if (nowUs - lastMemLogUs >= 1'000'000)
        {
            lastMemLogUs = nowUs;
            const auto memInfo = getProcessMemoryInfo();
            s_cachedMemInfo = memInfo;  // ★ XRUN消費ループ用にキャッシュ更新
        const uint64_t gen = view.generation;
            const auto seq = convo::fetchAddAtomic(diagSequenceCounter(), uint64_t{1}, std::memory_order_acq_rel) + 1u;

            // Delta計算（初回は0）
            const uint64_t pfDelta = (pageFaultPrev_ > 0)
                ? (memInfo.pageFaultCount - pageFaultPrev_) : 0;
            pageFaultPrev_ = memInfo.pageFaultCount;

            // ★【重要】PageFault警告判定はEWMA更新の前に行う
            const double thresholdRel = (pfSampleCount_ >= kEwmaWarmupSamples)
                ? std::max(1000.0, pfEwmaAvg_ * 5.0) : 0.0;
            const uint64_t threshold = std::max<uint64_t>(kAbsoluteThreshold,
                static_cast<uint64_t>(thresholdRel));
            const bool warnAbsolute = (pfDelta > kAbsoluteThreshold);
            const bool warnRelative = (pfSampleCount_ >= kEwmaWarmupSamples)
                && (pfDelta > static_cast<uint64_t>(thresholdRel));

            // ★ MEMログ（Seq+Delta+Pagefile付き）
            diagLog(diagPrefix(gen) + " [Seq=" + juce::String(static_cast<juce::int64>(seq))
                + "] [MEM] Private=" + juce::String(static_cast<juce::int64>(memInfo.privateUsageMB)) + "MB"
                + " WS=" + juce::String(static_cast<juce::int64>(memInfo.workingSetMB)) + "MB"
                + " Pagefile=" + juce::String(static_cast<juce::int64>(memInfo.pagefileUsageMB)) + "MB"
                + " PageFaults=" + juce::String(static_cast<juce::int64>(memInfo.pageFaultCount))
                + " Delta=+" + juce::String(static_cast<juce::int64>(pfDelta)));

            // ★ PageFault警告（absolute OR relative）
            if (pfDelta > 0 && (warnAbsolute || warnRelative)) {
                const auto warnSeq = convo::fetchAddAtomic(diagSequenceCounter(), uint64_t{1}, std::memory_order_acq_rel) + 1u;
                diagLog(diagPrefix(gen) + " [Seq=" + juce::String(static_cast<juce::int64>(warnSeq))
                    + "] [WARN] PageFault surge: +" + juce::String(static_cast<juce::int64>(pfDelta))
                    + " faults (EWMA=" + juce::String(pfEwmaAvg_, 0)
                    + ", threshold=" + juce::String(static_cast<juce::int64>(threshold)) + ")");
            }

            // ★ EWMA更新（警告判定の後）+ クリッピング
            const double clippedDelta = std::min<double>(static_cast<double>(pfDelta), 50000.0);
            if (pfSampleCount_ < kEwmaWarmupSamples) {
                pfEwmaAvg_ = (pfEwmaAvg_ * static_cast<double>(pfSampleCount_) + clippedDelta)
                    / static_cast<double>(pfSampleCount_ + 1);
                ++pfSampleCount_;
            } else {
                pfEwmaAvg_ = 0.05 * clippedDelta + 0.95 * pfEwmaAvg_;
            }

            // ★ WS減少警告（absolute AND relative）
            //    前回のWSをstatic保持し、5%以上かつ50MB以上の減少を検出
            {
                static uint64_t s_prevWsMB = 0;
                if (s_prevWsMB > 0 && memInfo.workingSetMB < s_prevWsMB) {
                    const uint64_t wsDropMB = s_prevWsMB - memInfo.workingSetMB;
                    const double wsDropPct = static_cast<double>(wsDropMB) / static_cast<double>(s_prevWsMB) * 100.0;
                    static constexpr uint64_t kMinWsDropMB = 50;
                    static constexpr double kMinWsDropPct = 5.0;
                    if (wsDropMB >= kMinWsDropMB && wsDropPct >= kMinWsDropPct) {
                        const auto warnSeq = convo::fetchAddAtomic(diagSequenceCounter(), uint64_t{1}, std::memory_order_acq_rel) + 1u;
                        diagLog(diagPrefix(gen) + " [Seq=" + juce::String(static_cast<juce::int64>(warnSeq))
                            + "] [WARN] WS dropped: " + juce::String(static_cast<juce::int64>(wsDropMB)) + "MB"
                            + " (" + juce::String(wsDropPct, 1) + "%)"
                            + " from " + juce::String(static_cast<juce::int64>(s_prevWsMB)) + "MB"
                            + " to " + juce::String(static_cast<juce::int64>(memInfo.workingSetMB)) + "MB");
                    }
                }
                s_prevWsMB = memInfo.workingSetMB;
            }
        }
    }

    // ★ 計測ログ: Audio callback 1秒サマリ（CBSUMMARY）
    //    intervalMax を主指標、callbackMax を副指標とする。
    //    変化があった秒のみ出力（通常時0行）。
    {
        static uint64_t lastCbSummaryUs = 0;
        const auto nowUs = convo::getCurrentTimeUs();
        if (nowUs - lastCbSummaryUs >= 1'000'000)
        {
            lastCbSummaryUs = nowUs;
            const uint32_t ivMaxUs = convo::exchangeAtomic(intervalMaxUs_, 0u, std::memory_order_relaxed);
            const uint32_t cbMaxUs = convo::exchangeAtomic(callbackMaxUs_, 0u, std::memory_order_relaxed);
            const uint32_t cbCount = convo::exchangeAtomic(callbackCount_, 0u, std::memory_order_relaxed);

            const uint32_t expectedCbCount = (currentSampleRate.load(std::memory_order_relaxed) > 0.0
                && maxSamplesPerBlock.load(std::memory_order_relaxed) > 0)
                ? static_cast<uint32_t>(currentSampleRate.load(std::memory_order_relaxed)
                    / static_cast<double>(maxSamplesPerBlock.load(std::memory_order_relaxed)))
                : 0;
            const int32_t lossCount = static_cast<int32_t>(expectedCbCount) - static_cast<int32_t>(cbCount);

            static uint32_t s_prevIntervalMaxUs = 0;
            static uint32_t s_prevCbMaxUs = 0;
            const bool hasChange = (ivMaxUs != s_prevIntervalMaxUs)
                || (cbMaxUs != s_prevCbMaxUs);
            s_prevIntervalMaxUs = ivMaxUs;
            s_prevCbMaxUs = cbMaxUs;

            if (hasChange && (ivMaxUs > 0 || cbMaxUs > 0 || cbCount > 0)) {
        const uint64_t gen = view.generation;
                const auto seq = convo::fetchAddAtomic(diagSequenceCounter(), uint64_t{1}, std::memory_order_acq_rel) + 1u;
                diagLog(diagPrefix(gen) + " [Seq=" + juce::String(static_cast<juce::int64>(seq))
                    + "] [CBSUMMARY] intervalMax=" + juce::String(static_cast<double>(ivMaxUs) / 1000.0, 3) + "ms"
                    + " callbackMax=" + juce::String(static_cast<double>(cbMaxUs) / 1000.0, 3) + "ms"
                    + " (expected=" + juce::String(static_cast<juce::int64>(expectedCbCount))
                    + " actual=" + juce::String(static_cast<juce::int64>(cbCount))
                    + " loss=" + juce::String(static_cast<juce::int64>(lossCount)) + ")");
            }
        }
    }

    // ★ 計測ログ: WORLD count（Active/Fading/Retired）
    {
        const auto backpressure = getRuntimeBackpressureTelemetry();
        const int activeCount = view.currentDspPresent ? 1 : 0;
        const int fadingCount = view.fadingDspPresent ? 1 : 0;

        if (activeCount != rtAuxMutable_.debugLastReportedWorldActiveCount
            || fadingCount != rtAuxMutable_.debugLastReportedWorldFadingCount
            || backpressure.retireQueueDepth != rtAuxMutable_.debugLastReportedRetireQueueDepth)
        {
            rtAuxMutable_.debugLastReportedWorldActiveCount = activeCount;
            rtAuxMutable_.debugLastReportedWorldFadingCount = fadingCount;

        const uint64_t gen = view.generation;
            diagLog(diagPrefix(gen) + " [WORLD] Active=" + juce::String(activeCount)
                + " Fading=" + juce::String(fadingCount)
                + " RetireQueue=" + juce::String(static_cast<juce::int64>(backpressure.retireQueueDepth))
                + " Quarantine=" + juce::String(static_cast<juce::int64>(backpressure.quarantineResident)));
        }
    }

    // ★ 計測ログ: XRUN リングバッファ消費（100ms毎）
    {
        // XRUN drop count を読み取り・リセット
        const uint64_t xRunDropped = convo::exchangeAtomic(rtAuxMutable_.xRunDropCount, 0, std::memory_order_acq_rel);
        if (xRunDropped > 0)
        {
        const uint64_t gen = view.generation;
            diagLog(diagPrefix(gen) + " [XRUN] dropped="
                + juce::String(static_cast<juce::int64>(xRunDropped))
                + " events (ring buffer full)");
        }

        // ★ メモリはキャッシュから取得（毎回 GetProcessMemoryInfo を呼ばない）
        //    初回は MEM ブロックより先に XRUN が発生する可能性があるため、
        //    キャッシュが空ならここで初期化する。
        if (s_cachedMemInfo.privateUsageMB == 0 && s_cachedMemInfo.workingSetMB == 0)
        {
            s_cachedMemInfo = getProcessMemoryInfo();
        }

        XRunEvent ev;
        while (xRunBuffer.pop(ev))
        {
            ++s_xRunPopCount;
            const auto backpressure = getRuntimeBackpressureTelemetry();
            const auto lifecycle = getRuntimeLifecycleDiagnostics();
        const uint64_t gen = view.generation;

            // ★ ACTIVATE イベント（callbackMs==0 && intervalMs==0 が ACTIVATE）
            if (ev.callbackMs == 0.0 && ev.intervalMs == 0.0)
            {
                diagLog(diagPrefix(gen) + " [ACTIVATE] EventGen=" + juce::String(ev.generation));
                continue;
            }

            // ★ XRUN イベント — メモリ情報はキャッシュを使用
            const juce::String xrunId = "XRUN#" + juce::String(static_cast<juce::int64>(ev.sequenceNumber));
            const int activeCount = view.currentDspPresent ? 1 : 0;
            const int fadingCount = view.fadingDspPresent ? 1 : 0;

            diagLog(diagPrefix(gen) + " [" + xrunId + "]"
                + " Callback=" + juce::String(ev.callbackMs, 2) + "ms"
                + " Interval=" + juce::String(ev.intervalMs, 2) + "ms"
                + " Expected=" + juce::String(ev.expectedMs, 2) + "ms"
                + " EventGen=" + juce::String(ev.generation)
                + " RetireDepth=" + juce::String(static_cast<juce::int64>(ev.retireQueueDepth))
                + " Private=" + juce::String(static_cast<juce::int64>(s_cachedMemInfo.privateUsageMB)) + "MB"
                + " WS=" + juce::String(static_cast<juce::int64>(s_cachedMemInfo.workingSetMB)) + "MB"
                + " World=" + juce::String(activeCount) + "/" + juce::String(fadingCount)
                + "/" + juce::String(static_cast<juce::int64>(backpressure.retireQueueDepth))
                + " Pressure=" + juce::String(backpressure.retirePressureLevel)
                + " PublishTotal=" + juce::String(static_cast<juce::int64>(lifecycle.publishCount))
                + " DriftUs=" + juce::String(static_cast<juce::int64>(ev.driftUs)));
        }

        // ★ B: CB_HIST リングバッファダンプ（XRUN検出時の最新32件、timer callback1回につき1度のみ）
        {
            s_histElapsed = 0;
            ScopedBlockTimer t_hist(&s_hist, &s_histElapsed);
            const uint64_t wc = rtLocalState_.callbackTimingWriteCount.load(
                std::memory_order_relaxed);
            if (wc != rtAuxMutable_.lastCbHistDumpedWriteCount)
            {
                rtAuxMutable_.lastCbHistDumpedWriteCount = wc;
                if (s_xRunPopCount > 0)
                {
        const uint64_t gen = view.generation;
                const uint64_t start = (wc > RTLocalState::kCallbackTimingSlots)
                    ? wc - RTLocalState::kCallbackTimingSlots : 0;
                for (uint64_t i = start; i < wc; ++i)
                {
                    const size_t idx = i % RTLocalState::kCallbackTimingSlots;
                    const auto& e = rtLocalState_.callbackTimingHistory[idx];
                    const uint64_t seq = e.sequence.load(std::memory_order_acquire);
                    if (seq == 0) continue;
                    if (e.sequence.load(std::memory_order_acquire) == seq)
                    {
                        const double pct = static_cast<double>(e.budgetPermille) / 10.0;
                        diagLog(diagPrefix(gen) + " [CB_HIST] idx="
                            + juce::String(static_cast<int64_t>(e.callbackIndex))
                            + " proc=" + juce::String(static_cast<int64_t>(e.processTimeUs))
                            + " drift=" + juce::String(static_cast<int64_t>(e.driftUs))
                            + " cpu=" + juce::String(static_cast<int>(e.cpu))
                            + " budget=" + juce::String(pct, 1) + "%"
                            + " expected=" + juce::String(static_cast<int64_t>(e.expectedIntervalUs)));
                    }
                }
            }
        }
    }
    }

    // ★ timerCallback 末尾 — 実行時間計測
    {
        // ★ [work62] バグ修正: s_timerStartMs → s_timerExecStartMs
        if (s_timerExecStartMs > 0.0) {
            const double execMs = juce::Time::getMillisecondCounterHiRes() - s_timerExecStartMs;
            if (execMs > 10.0) {
        const uint64_t gen = view.generation;
                const auto seq = convo::fetchAddAtomic(diagSequenceCounter(), uint64_t{1}, std::memory_order_acq_rel) + 1u;
                diagLog(diagPrefix(gen) + " [Seq=" + juce::String(static_cast<juce::int64>(seq))
                    + "] [TIMER] exec=" + juce::String(execMs, 3) + "ms");

                // ★ [work62] BLOCK_TIMING — ブロック別実行時間集計（100 tick 毎、DBGのみLogger非通過）
                if ((s_blockTickCount % 100) == 0) {
                    const uint64_t histAvgUs = (s_hist.count > 0) ? (s_hist.sumUs / s_hist.count) : 0;
                    const uint64_t histMaxUs = s_hist.maxUs;
                    const uint64_t totalUs = static_cast<uint64_t>(execMs * 1000.0);
                    const uint64_t otherUs = (s_histElapsed < totalUs) ? (totalUs - s_histElapsed) : 0;
                    s_other.addSample(otherUs);
                    const uint64_t otherAvgUs = (s_other.count > 0) ? (s_other.sumUs / s_other.count) : 0;
                    const uint64_t otherMaxUs = s_other.maxUs;
                    diagLog(diagPrefix(gen) + " [BLOCK_TIMING] tick=" + juce::String(s_blockTickCount)
                        + " hist_avg=" + juce::String(static_cast<juce::int64>(histAvgUs)) + "us"
                        + " hist_max=" + juce::String(static_cast<juce::int64>(histMaxUs)) + "us"
                        + " other_avg=" + juce::String(static_cast<juce::int64>(otherAvgUs)) + "us"
                        + " other_max=" + juce::String(static_cast<juce::int64>(otherMaxUs)) + "us"
                        + " total_ms=" + juce::String(execMs, 3) + "ms");
                    s_hist = s_other = BlockTimingStats{};
                }
            }
        }
        s_timerExecStartMs = juce::Time::getMillisecondCounterHiRes();
    }

    // ★ [work62] DiagDrain: RTスレッドが書き込んだ DiagEvent リングバッファを消費
    {
        const uint64_t gen = view.generation;

        DiagEvent event;
        int drained = 0;
        const uint64_t drainStartUs = convo::getCurrentTimeUs();
        while (drained < static_cast<int>(DiagRuntimeLimits::MaxDrainPerTick)
               && diagBuffer.pop(event))
        {
            ++drained;
            rtAuxMutable_.diagTickPopped.value.fetch_add(1, std::memory_order_relaxed);
            rtAuxMutable_.diagTotalPopped.fetch_add(1, std::memory_order_relaxed);
            diagLog(formatDiagEvent(event, gen));
        }
        const uint64_t drainUs = convo::getCurrentTimeUs() - drainStartUs;

        // 500tick周期で DiagDrain 統計を記録
        if ((s_blockTickCount % 500) == 0) {
            const size_t approxOcc = diagBuffer.size();
            diagLog(diagPrefix(gen) + " [DIAG_DRAIN] tick=" + juce::String(static_cast<juce::int64>(s_blockTickCount))
                + " drained=" + juce::String(drained)
                + " drainUs=" + juce::String(static_cast<juce::int64>(drainUs))
                + " max=" + juce::String(static_cast<int>(DiagRuntimeLimits::MaxDrainPerTick))
                + " hitLimit=" + juce::String(drained == static_cast<int>(DiagRuntimeLimits::MaxDrainPerTick) ? "true" : "false")
                + " approxOcc=" + juce::String(static_cast<juce::int64>(approxOcc)));
        }
    }

    // ★ [work62] DiagStatistics: per-tick カウンタを exchangeAtomic で取得
    {
            const uint64_t gen = view.generation;

        const uint64_t pushed = convo::exchangeAtomic(rtAuxMutable_.diagTickPushed.value, 0, std::memory_order_acq_rel);
        const uint64_t popped = convo::exchangeAtomic(rtAuxMutable_.diagTickPopped.value, 0, std::memory_order_acq_rel);
        const uint64_t dropped = convo::exchangeAtomic(rtAuxMutable_.diagTickDropped.value, 0, std::memory_order_acq_rel);
        const uint64_t totalP = convo::consumeAtomic(rtAuxMutable_.diagTotalPushed, std::memory_order_acquire);
        const uint64_t totalPop = convo::consumeAtomic(rtAuxMutable_.diagTotalPopped, std::memory_order_acquire);
        const uint64_t cbW = convo::exchangeAtomic(rtAuxMutable_.cbArrivalWritten, 0, std::memory_order_acq_rel);
        const uint64_t cbD = convo::exchangeAtomic(rtAuxMutable_.cbArrivalDropped, 0, std::memory_order_acq_rel);

        // 100tick周期で DIAG_STAT を記録
        if ((s_blockTickCount % 100) == 0) {
            diagLog(diagPrefix(gen) + " [DIAG_STAT] tick=" + juce::String(static_cast<juce::int64>(s_blockTickCount))
                + " pushed=" + juce::String(static_cast<juce::int64>(pushed))
                + " popped=" + juce::String(static_cast<juce::int64>(popped))
                + " dropped=" + juce::String(static_cast<juce::int64>(dropped))
                + " totalP=" + juce::String(static_cast<juce::int64>(totalP))
                + " totalPop=" + juce::String(static_cast<juce::int64>(totalPop))
                + " cbW=" + juce::String(static_cast<juce::int64>(cbW))
                + " cbD=" + juce::String(static_cast<juce::int64>(cbD)));
        }
    }



    // ★ [work62] flushLogBuffer — 非同期Loggerのリングバッファをファイルに書き出し
    flushLogBuffer();
#endif // CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
}

// ★ P1-8: HealthMonitor コールバック実装
void AudioEngine::onHealthEvent(const convo::HealthEvent& event) noexcept
{
    diagLog("[HEALTH] eventCode=" + juce::String(static_cast<int>(event.eventCode))
        + " severity=" + juce::String(static_cast<int>(event.severity))
        + " value=" + juce::String(static_cast<juce::int64>(event.value)));

    // ★ D101-9 Step 5-VI-C: Terminal/quarantine chain evidence.
    //   Evidence-only — NO recovery action here; recovery stays exclusively on the
    //   reader-stuck path (EVENT_READER_STUCK → quarantineReader). Single same-tick
    //   telemetry snapshot read via the existing accessor (no new acquisition path).
    if (event.eventCode == convo::EVENT_EMERGENCY_Q_ENGAGED
        || event.eventCode == convo::EVENT_QUARANTINE_OVERFLOW_DETECTED
        || event.eventCode == convo::EVENT_TERMINAL_ADMISSION
        || event.eventCode == convo::EVENT_TERMINAL_GROWTH_SUSTAINED)
    {
        const auto tp = getRuntimeBackpressureTelemetry();
        diagLog("[TERMINAL_EVIDENCE] code=" + juce::String(static_cast<int>(event.eventCode))
            + " T_store=" + juce::String(static_cast<juce::int64>(tp.terminalStoreCount))
            + " T_resident=" + juce::String(static_cast<juce::int64>(tp.terminalResident))
            + " pend=" + juce::String(static_cast<juce::int64>(tp.pendingRetireCount))
            + " E_resident=" + juce::String(static_cast<juce::int64>(tp.emergencyQuarantineResident))
            + " readers=" + juce::String(static_cast<int>(tp.activeReaderCount))
            + " minEpoch=" + juce::String(static_cast<juce::int64>(tp.minReaderEpoch))
            + " readerIdx=" + juce::String(static_cast<int>(event.readerIndex)));
        return;
    }

    // ★ A-1: Reader Exhaustion → Admission 強制停止 + 診断ダンプ
    if (event.eventCode == convo::EVENT_READER_SLOT_USAGE
        && event.severity == convo::HealthEvent::Severity::Error)
    {
        diagLog("[HEALTH] Reader slot exhaustion detected, forcing admission stop"
            + juce::String(" slot=") + juce::String(static_cast<int>(event.slot))
            + juce::String(" value=") + juce::String(static_cast<juce::int64>(event.value))
            + juce::String(" readerIndex=") + juce::String(static_cast<int>(event.readerIndex))
            + juce::String(" residencyUs=") + juce::String(static_cast<juce::int64>(event.residencyTimeUs)));

        // Admission 強制停止（HealthState Critical で既に停止するが、念のため直接設定）
        convo::publishAtomic(retirePressureAdmissionStrict_, true, std::memory_order_release);
        // [work37 Phase 9.41] 抑制開始時刻を記録
        if (convo::consumeAtomic(suppressionStartUs_, std::memory_order_acquire) == 0)
            convo::publishAtomic(suppressionStartUs_, convo::getCurrentTimeUs(), std::memory_order_release);

        // 強制診断ダンプ
        emitEvidenceTickNonRt(true);
        // ★ 段階2: root は Engine の evidenceRoot_。切り替えと排他するため gate を保持して読む。
        if (evidenceRootGate_.enter())
        {
            GateLeave gateLeave { evidenceRootGate_ };
            worldLifecycleAudit_.tryDumpPeriodic(evidenceRoot_);
        }
        return;
    }

    // ★ A-1: Publication Stall → 停滞中の publish を強制ドレイン
    if (event.eventCode == convo::EVENT_PUBLICATION_STALL
        && event.severity == convo::HealthEvent::Severity::Error)
    {
        diagLog("[HEALTH] Publication stall detected, draining deferred publish");

        // ★ R8 (P1): during teardown the deferred clear is owned by the shutdown path
        //   (clearDeferredForShutdown() from ReleaseResources / stopRebuildThread). Asking
        //   for a stall-driven clear here would queue redundant recovery work while the
        //   RebuildThread may still be stopping.
        const bool rebuildWorkerStopping =
            convo::consumeAtomic(rebuildThreadShouldExit, std::memory_order_acquire);

        if (runtimeOrchestrator_ && !rebuildWorkerStopping) {
            runtimeOrchestrator_->requestDeferredClear();
        }

        // 強制診断ダンプ
        emitEvidenceTickNonRt(true);
        return;
    }

    // ★ Work38: Retire Stall / Retire Age Critical → 即時遮断のみ（回復は PolicyEngine に委譲）
    if ((event.eventCode == convo::EVENT_RETIRE_STALL
         || event.eventCode == convo::EVENT_RETIRE_AGE_CRITICAL)
        && event.severity == convo::HealthEvent::Severity::Error)
    {
        diagLog("[HEALTH] Retire stall detected, throttling rebuild");

        // retirePressureAdmissionStrict_ を即時設定（PolicyEngine 評価より先に遮断）
        convo::publishAtomic(retirePressureAdmissionStrict_, true, std::memory_order_release);
        // [work37 Phase 9.41] 抑制開始時刻を記録
        if (convo::consumeAtomic(suppressionStartUs_, std::memory_order_acquire) == 0)
            convo::publishAtomic(suppressionStartUs_, convo::getCurrentTimeUs(), std::memory_order_release);

        // ★ tryReclaimResources + emitEvidenceTickNonRt は削除
        //    PolicyEngine の evaluateAggregate → Recover Action に委譲
        return;
    }

    // ★ Practical-5 / Phase 5 Gate 3: Crossfade Timeout は「異常検出」だけを行う。
    //   時間経過を完了根拠にせず、退役もしない。AudioThread に安全中断を要求し、
    //   abort ack を pollDspCrossfadeCompletionNonRt が観測してから通常の完了経路へ進む。
    if (event.eventCode == convo::EVENT_CROSSFADE_TIMEOUT)
    {
        if (crossfadeRuntime_.isPending())
        {
            const auto generation = crossfadeRuntime_.getCrossfadeGeneration();
            crossfadeRuntime_.requestAbort(generation);
            convo::fetchAddAtomic(crossfadeAbortRequestCount_, std::uint64_t{1},
                                  std::memory_order_acq_rel);
            diagLog("[HEALTH] Crossfade timeout: safe abort requested (no forced retire)"
                    + juce::String(" generation=") + juce::String(static_cast<juce::int64>(generation)));
        }
    }

    // ★ A-3: EVENT_READER_STUCK — Evidence 出力 + Reader quarantine + High優先度Retire
    if (event.eventCode == convo::EVENT_READER_STUCK)
    {
        diagLog("[HEALTH] Reader stuck detected"
            + juce::String(" readerIndex=") + juce::String(static_cast<int>(event.readerIndex))
            + juce::String(" residencyUs=") + juce::String(static_cast<juce::int64>(event.residencyTimeUs))
            + juce::String(" pendingRetire=") + juce::String(static_cast<juce::int64>(event.value)));

        // ★ Phase3: この Reader を quarantine（stuck Reader の epoch を safe-epoch 計算から除外）
        const bool immediate = m_retireRouter->quarantineReader(event.readerIndex);
        diagLog("[PHASE3] quarantineReader idx=" + juce::String(static_cast<int>(event.readerIndex))
            + " immediate=" + (immediate ? "true" : "false"));

        // ★ Phase5: quarantine された Reader が参照していた slot の Retire を High 優先度で投入
        //   （stuck Reader の epoch が safe-epoch から除外されたため、Reclaim が進行可能）
        if (immediate && event.slot != std::numeric_limits<uint32_t>::max())
        {
            // 即座 quarantine 成功 → 該当 slot の RetireIntent を High 優先度で発行
            convo::isr::RetireIntent highIntent{};
            highIntent.dspSlot = event.slot;
            highIntent.generation = event.readerEpoch;
            highIntent.retireEpoch = m_retireRouter->currentEpoch();
            // isValid 廃止 (B14: dspSlot!=UINT32_MAX で有効識別)
            highIntent.priority = convo::isr::RetirePriority::High;
            worldAuthority_.lifetime().emitRetireIntent(highIntent);
            diagLog("[PHASE5] High priority retire emitted for slot="
                + juce::String(static_cast<int>(event.slot)));
        }

        // 強制診断ダンプ
        emitEvidenceTickNonRt(true);
    }
}

// [work37 Phase 4.1/9.1] RecoveryAction 実行 — PolicyEngine からの Action を実行
void AudioEngine::executeRecoveryAction(convo::RecoveryAction action) noexcept
{
    switch (action) {
        case convo::RecoveryAction::Throttle:
            convo::publishAtomic(retirePressureAdmissionStrict_, true,
                                 std::memory_order_release);
            // [work37 Phase 9.41] 抑制開始時刻を記録
            if (convo::consumeAtomic(suppressionStartUs_, std::memory_order_acquire) == 0)
                convo::publishAtomic(suppressionStartUs_, convo::getCurrentTimeUs(),
                                     std::memory_order_release);
            break;

        case convo::RecoveryAction::Recover:
            // [work37 Phase 9.5] 能動的回復試行 — drain + reclaim + 滞留 publish 解除
            tryReclaimResources();
            drainDeferredRetireQueues(false);
            if (runtimeOrchestrator_)
                runtimeOrchestrator_->requestDeferredClear();
            break;

        case convo::RecoveryAction::Restore:
        {
            // [work39 Phase 1] Epoch Recovery + Learner Rollback + Idle World
            // Step1: Epoch Recovery
            if (worldAuthority_.lifetime().canRollback()) {
                worldAuthority_.lifetime().setRollbackMode(convo::isr::EpochMode::Split);
                worldAuthority_.lifetime().requestRollback();
                ++m_restoreGeneration_;
            }
            // 強制回復（Recover との差別化: 二重実行でも安全）
            tryReclaimResources();
            drainDeferredRetireQueues(false);
            // Learner Rollback
            //   ★ C09S-7 (2026-12-06): 4 要素の照合を伴う適用へ切り出した。
            //   snapshot mutex を解放してから Learner を呼ぶ（設計 §7.2）。
            applyLearnerRollbackFromSnapshot();
            // DeferredPublicationFlush
            if (runtimeOrchestrator_)
                runtimeOrchestrator_->requestDeferredClear();
            // Step2（publishIdleWorldOnly）は閉ループ制御後 (Phase 6)
            m_restorePhase_ = convo::RestorePhase::EpochRecoveryIssued;
            break;
        }

        case convo::RecoveryAction::Safe:
            // [work37 Phase 9.34] EnterSafeMode — Safe Mode World 発行
            diagLog("[RECOVERY] EnterSafeMode: stopping learner");
            stopNoiseShaperLearning();
            // 現在の DSP 設定で Safe Mode 動作 (Convolver バイパス + Learner停止 + admission再開)
            convo::publishAtomic(retirePressureAdmissionStrict_, false,
                                 std::memory_order_release);
            break;

        case convo::RecoveryAction::Critical:
            // 全面新規 publish 拒否
            convo::publishAtomic(retirePressureAdmissionStrict_, true,
                                 std::memory_order_release);
            m_healthMonitor.requestEmergencyDrain();
            break;

        default:
            break;
    }
    diagLog("[RECOVERY] execute action=" + juce::String(static_cast<int>(action)));
}

// [work39 Phase 6] Suppression Probe — CAS reserve
bool AudioEngine::tryReserveProbeBudget() noexcept
{
    uint32_t expected = 1;
    if (convo::compareExchangeAtomic(m_probeBudget_, expected, uint32_t{0},
                                     std::memory_order_acq_rel, std::memory_order_acquire)) {
        m_probeState_.publishSeqBefore = convo::consumeAtomic(
            rtAuxMutable_.runtimePublishCount, std::memory_order_acquire);
        m_probeState_.pendingRetireBefore = convo::consumeAtomic(
            retireQueueDepth_, std::memory_order_acquire);
        m_probeState_.retireAgeBefore = static_cast<uint64_t>(
            convo::consumeAtomic(reclaimLatency_, std::memory_order_acquire));
        m_probeState_.startedUs = convo::getCurrentTimeUs();
        convo::publishAtomic(m_lastProbeUs_, m_probeState_.startedUs,
                             std::memory_order_release);
        m_probeState_.reserveState = AudioEngine::ProbeState::ReserveState::Reserved;
        return true;
    }
    return false;
}
// ★ HW-1: retirePublishedDSP — publication epoch を伝搬する retire パス
//
// ★ Retire の3分類:
//   [Normal Retire] 一致 (current == receipt->dsp):
//     receipt->publicationEpoch を伝搬 → HW-1 の目的達成
//
//   [Fallback Retire] receipt なし (receiptReady_ == false):
//     router_->currentEpoch() を使用。
//     shutdown/initial state 等の正常な理由で receipt がない場合。
//     異常ではないが、HW-1 の目的は達成しない。
//
//   [Emergency Retire] 不一致/fatal:
//     router_->currentEpoch() を使用。
//     receipt は存在するが current に対応しない（異常状態）。
//     HW-1 の目的は達成しない。リーク防止の安全側フォールバック。
//     publicationEpoch の流用は行わない（Semantic Single Source）。
//
// ★ Invariant: Publication Metadata Propagation は Normal Retire のみが対象。
//   Fallback Retire および Emergency Retire は意図的に metadata 伝搬を行わない。
//
// ★ [ADR-2026-07-28] CAS 完了後の mismatch 処理:
//   Caller（Timer）が既に CAS で fadingRuntimeDSPSlot をクリアした後に呼ばれる。
//   したがって、mismatch 時に「退役延期（再試行可能）」は成立しない
//   （slot が空なので次回 CAS で current を再取得できない）。
//   よって全パスで current を必ず retire する。
//
// ★ 診断カウンタ (relaxed): normalRetireCount_, fallbackRetireCount_, emergencyRetireCount_
void AudioEngine::retirePublishedDSP(DSPCore* current, DSPLifetimeManager& lifetimeMgr) noexcept
{
    if (!convo::consumeAtomic(receiptReady_, std::memory_order_acquire)) {
        // ★ Fallback Retire: receipt なし → runtimeEpoch（正常範囲）
        fallbackRetireCount_.fetch_add(1, std::memory_order_relaxed);
        lifetimeMgr.retire(current, 0);
        return;
    }
    if (fatal_.load(std::memory_order_relaxed)) {
        // ★ Emergency Retire: fatal → runtimeEpoch（pendingReceipt_ は診断用に保持）
        emergencyRetireCount_.fetch_add(1, std::memory_order_relaxed);
        lifetimeMgr.retire(current, 0);
        return;
    }

    assert(pendingReceipt_.has_value()
        && "retirePublishedDSP: receiptReady_ true but pendingReceipt_ empty");

    uint64_t epoch = 0;
    // ★ P0-2b: DSPHandle 比較に変更（DSPCore* 比較の代替）
    const auto currentHandle = dspHandleRuntime_.getFadingRuntimeDSPHandle();
    if (!currentHandle.isNull() && !pendingReceipt_->handle.isNull()
        && currentHandle == pendingReceipt_->handle) {
        // ★ Normal Retire: 一致 → publicationEpoch を伝搬（HW-1 目的達成）
        epoch = pendingReceipt_->publicationEpoch;
        normalRetireCount_.fetch_add(1, std::memory_order_relaxed);
        mismatchCount_.store(0, std::memory_order_relaxed);
        pendingReceipt_.reset();
        // ★ BUG: relaxed→release（markReceiptReclaimComplete と整合。次の storeReceipt と
        //   pendingReceipt_ を正しく同期させるため）
        convo::publishAtomic(receiptReady_, false, std::memory_order_release);
    } else {
        // ★ Emergency Retire: 不一致（currentHandle != receipt->handle）
        //   receipt->publicationEpoch は current に対応しないため使用不可。
        //   runtimeEpoch（router_->currentEpoch()）で退役。
        // ★ P1-2: receipt の handle を quarantine（retire 義務移転）
        if (!pendingReceipt_->handle.isNull()) {
            // ★ P0-5: Coordinator 経由で quarantine を実行（QSVC-2）
            runtimePublicationBridge_.submitQuarantine(
                pendingReceipt_->handle,
                convo::isr::QuarantineReason::PublishViolation,
                dspHandleRuntime_,
                dspQuarantineManager_);
        }
        // receipt は保持（次回 Normal Retire 時に再利用可能）。
        // ★ FIX-D1: epoch 差分ベース検出（旧: mismatchCount 回数ベース）
        emergencyRetireCount_.fetch_add(1, std::memory_order_relaxed);
        const auto currentEpoch = currentPublicationEpoch();
        const auto receiptEpoch = pendingReceipt_->publicationEpoch;
        if (publicationEpochDistance(currentEpoch, receiptEpoch) > kMaxEpochDrift) {
            fatal_.store(true, std::memory_order_relaxed);
            assert(false && "retirePublishedDSP: Fatal — epoch drift exceeded");
        }
        lifetimeMgr.retire(current, 0);
        return;
    }
    // epoch > 0 → overload 経由で publicationEpoch を伝搬（Normal Retire）
    // epoch=0 → LifetimeManager 内部で router_->currentEpoch() を使用
    lifetimeMgr.retire(current, epoch);
}

//==============================================================================
// resetReceipt  ── P1-2: pendingReceipt_ を安全に解放
//
// ISR: stale/emergency 時は quarantine Intent を発行してから解放する。
// 将来 P0-4 で Coordinator::submitQuarantine() 経由に変更予定。
//==============================================================================
void AudioEngine::resetReceipt() noexcept
{
    if (!pendingReceipt_.has_value())
        return;

    // stale/emergency 時は retain 義務を quarantine へ移転
    if (!pendingReceipt_->handle.isNull())
    {
        // ★ P0-5: Coordinator 経由で quarantine を実行（QSVC-2）
        runtimePublicationBridge_.submitQuarantine(
            pendingReceipt_->handle,
            convo::isr::QuarantineReason::ReceiptReset,
            dspHandleRuntime_,
            dspQuarantineManager_);
    }

    pendingReceipt_.reset();
    // ★ BUG: relaxed→release（markReceiptReclaimComplete と整合）
    convo::publishAtomic(receiptReady_, false, std::memory_order_release);
}

// [work39 Phase 6] Suppression Probe — commit or rollback
void AudioEngine::commitOrRollbackProbe(bool publishSucceeded, uint64_t seqAfter) noexcept
{
    if (publishSucceeded && seqAfter > m_probeState_.publishSeqBefore) {
        m_probeState_.reserveState = AudioEngine::ProbeState::ReserveState::Committed;
    } else {
        convo::fetchAddAtomic(m_probeBudget_, uint32_t{1}, std::memory_order_acq_rel);
        m_probeState_.reserveState = AudioEngine::ProbeState::ReserveState::RolledBack;
        ++m_probeState_.failureCount;
    }
}

