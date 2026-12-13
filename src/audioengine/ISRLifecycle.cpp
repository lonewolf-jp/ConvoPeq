#include "ISRLifecycle.h"
#include "AtomicAccess.h"
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace convo {
namespace isr {

// ============================================================================
// LifecycleIsolationRuntime
// ============================================================================

LifecycleIsolationRuntime::LifecycleIsolationRuntime()
{
}

LifecycleIsolationRuntime::~LifecycleIsolationRuntime() = default;

LifecycleToken LifecycleIsolationRuntime::enterPrepare(int sampleRate, int blockSize)
{
    std::lock_guard<std::mutex> guard(nonRtGuard_);

    auto currentPhase = convo::consumeAtomic(phase_, std::memory_order_acquire);

    if (currentPhase == LifecyclePhase::Prepared) {
        const int currentRate = convo::consumeAtomic(lastPreparedSampleRate_, std::memory_order_acquire);
        const int currentBlock = convo::consumeAtomic(lastPreparedBlockSize_, std::memory_order_acquire);

        if (currentRate == sampleRate && currentBlock == blockSize) {
            (void)convo::fetchAddAtomic(duplicatePrepareCollapsed_, uint32_t{1}, std::memory_order_acq_rel);
            uint64_t epochId = convo::consumeAtomic(epochCounter_, std::memory_order_acquire);
            // ★ C-13: collapse は prepare transaction ではない。呼出し側が
            //   leavePrepare を呼ばないことを collapsed で明示する。
            return LifecycleToken{ epochId, LifecyclePhase::Prepared,
                                   currentPhase, true, 0, 0 };
        }
    }

    validateTransition(currentPhase, LifecyclePhase::Preparing);

    auto newPhase = transitionTo(LifecyclePhase::Preparing);
    // ★ C-13: transaction の識別子を採番する。abortPrepare はこの値が現在値と
    //   一致するときだけ受け付ける（古い token が新しい prepare を巻き戻さない）。
    const uint64_t epochId =
        convo::fetchAddAtomic(epochCounter_, uint64_t{1}, std::memory_order_acq_rel) + 1;

    // ★ C-13: lastPrepared* は leavePrepare まで公開しない。
    //   prepare 途中で失敗した SR/BS が「最後に成功した prepare」を上書きすると、
    //   次回の同一 SR/BS prepare が誤って collapse し、engine が未初期化のままになる。
    //   previousPhase と SR/BS を token に保持し、commit は leavePrepare で行う。
    return LifecycleToken{ epochId, newPhase, currentPhase, false, sampleRate, blockSize };
}

void LifecycleIsolationRuntime::leavePrepare(LifecycleToken token)
{
    std::lock_guard<std::mutex> guard(nonRtGuard_);

    // ★ C-13: collapse token は prepare transaction ではない。leavePrepare を
    //   呼んではならない（呼ばれたら契約違反）。呼出し側の分岐漏れを検出する。
    if (token.collapsed) {
        std::abort();
    }

    auto currentPhase = convo::consumeAtomic(phase_, std::memory_order_acquire);
    if (currentPhase != LifecyclePhase::Preparing) {
        std::abort();
    }

    // ★ C-13: token が現在の transaction に対応していることを確認する。
    //   古い token で leavePrepare を呼ぶと、新しい prepare を Prepared に
    //   巻き込んでしまう。
    if (token.expectedPhase != LifecyclePhase::Preparing) {
        std::abort();
    }
    const uint64_t currentEpoch = convo::consumeAtomic(epochCounter_, std::memory_order_acquire);
    if (token.epochId != currentEpoch) {
        std::abort();
    }

    // ★ C-13: prepare が成功したので SR/BS を commit する。
    convo::publishAtomic(lastPreparedSampleRate_, token.sampleRate, std::memory_order_release);
    convo::publishAtomic(lastPreparedBlockSize_, token.blockSize, std::memory_order_release);

    transitionTo(LifecyclePhase::Prepared);
}

bool LifecycleIsolationRuntime::abortPrepare(LifecycleToken token, bool restorePrevious)
{
    std::lock_guard<std::mutex> guard(nonRtGuard_);

    if (token.collapsed)
        return false;   // collapse は transaction ではない（取り消す対象が無い）

    const auto currentPhase = convo::consumeAtomic(phase_, std::memory_order_acquire);
    if (currentPhase != LifecyclePhase::Preparing)
        return false;   // stale token / 既に終端（Shutdown・Releasing を上書きしない）

    // ★ C-13 3.4: Shutdown / Releasing を abort で上書きしない。
    //   phase が Preparing でも、token の epochId が現在の epoch より古ければ
    //   stale とみなす（新しい prepare の epoch を進めない）。
    const uint64_t currentEpoch = convo::consumeAtomic(epochCounter_, std::memory_order_acquire);
    if (token.epochId != currentEpoch)
        return false;   // 古い token は現在の transaction を取り消せない

    if (restorePrevious) {
        // A. リソース変更前の早期 return: 開始前の phase へ戻す。
        //   previousPhase が Preparing の場合は「別の prepare が走っている」ことを
        //   意味するため、戻さず失敗させる（transaction の所有権が曖昧になる）。
        const auto previous = token.previousPhase;
        if (previous == LifecyclePhase::Preparing || previous == LifecyclePhase::Shutdown)
            return false;

        // previous が Uninitialized の場合は forward の Preparing からの戻りが
        // 遷移表に無いので、明示的に phase を書き換える（abort は例外的な巻き戻し）。
        convo::publishAtomic(phase_, previous, std::memory_order_release);
        recordTransition(currentPhase, previous);
        // transaction を終端したので、同じ token の二重 abort を弾く。
        (void)convo::fetchAddAtomic(epochCounter_, uint64_t{1}, std::memory_order_acq_rel);
        return true;
    }

    // B. rollbackPrepareFailure() 後: buffer は解放済みで EngineLifecycleState は
    //    Unprepared。旧リソースを復元していないので Prepared へは戻さない。
    //    資源状態に整合する Released（= リソース解放完了）へ遷移させる。
    //    Released からの遷移表は Preparing / Shutdown を許可しており、次の prepare が
    //    abort しない。
    convo::publishAtomic(phase_, LifecyclePhase::Released, std::memory_order_release);
    recordTransition(currentPhase, LifecyclePhase::Released);
    (void)convo::fetchAddAtomic(epochCounter_, uint64_t{1}, std::memory_order_acq_rel);
    return true;
}

LifecycleToken LifecycleIsolationRuntime::enterAudioCallback()
{
    auto currentPhase = convo::consumeAtomic(phase_, std::memory_order_acquire);
    if (currentPhase == LifecyclePhase::Releasing
        || currentPhase == LifecyclePhase::Released
        || currentPhase == LifecyclePhase::Shutdown) {
        (void)convo::fetchAddAtomic(hostChaosViolations_, uint32_t{1}, std::memory_order_acq_rel);
        std::abort();
    }

    if (currentPhase != LifecyclePhase::Prepared && currentPhase != LifecyclePhase::AudioRunning) {
        std::abort();
    }

    transitionTo(LifecyclePhase::AudioRunning);
    uint64_t epochId = convo::consumeAtomic(epochCounter_, std::memory_order_acquire);

    return LifecycleToken{ epochId, LifecyclePhase::AudioRunning, currentPhase, false };
}

void LifecycleIsolationRuntime::leaveAudioCallback(LifecycleToken token)
{
    auto currentPhase = convo::consumeAtomic(phase_, std::memory_order_acquire);
    if (currentPhase != LifecyclePhase::AudioRunning) {
        std::abort();
    }

    transitionTo(LifecyclePhase::Prepared);
}

LifecycleToken LifecycleIsolationRuntime::enterRelease()
{
    std::lock_guard<std::mutex> guard(nonRtGuard_);

    auto currentPhase = convo::consumeAtomic(phase_, std::memory_order_acquire);
    if (currentPhase == LifecyclePhase::Uninitialized || currentPhase == LifecyclePhase::Preparing) {
        (void)convo::fetchAddAtomic(hostChaosViolations_, uint32_t{1}, std::memory_order_acq_rel);
        std::abort();
    }

    validateTransition(currentPhase, LifecyclePhase::Releasing);

    auto newPhase = transitionTo(LifecyclePhase::Releasing);
    uint64_t epochId = convo::consumeAtomic(epochCounter_, std::memory_order_acquire);

    return LifecycleToken{ epochId, newPhase, currentPhase, false };
}

void LifecycleIsolationRuntime::leaveRelease(LifecycleToken token)
{
    std::lock_guard<std::mutex> guard(nonRtGuard_);

    auto currentPhase = convo::consumeAtomic(phase_, std::memory_order_acquire);
    if (currentPhase != LifecyclePhase::Releasing) {
        std::abort();
    }

    transitionTo(LifecyclePhase::Released);
}

void LifecycleIsolationRuntime::shutdown()
{
    std::lock_guard<std::mutex> guard(nonRtGuard_);

    auto currentPhase = convo::consumeAtomic(phase_, std::memory_order_acquire);
    if (currentPhase == LifecyclePhase::Shutdown) {
        std::abort();
    }

    transitionTo(LifecyclePhase::Shutdown);
}

LifecyclePhase LifecycleIsolationRuntime::current() const noexcept
{
    return convo::consumeAtomic(phase_, std::memory_order_acquire);
}

void LifecycleIsolationRuntime::assertAudioRunning() const noexcept
{
    auto currentPhase = convo::consumeAtomic(phase_, std::memory_order_acquire);
    if (currentPhase != LifecyclePhase::AudioRunning) {
        std::abort();
    }
}

void LifecycleIsolationRuntime::validateTransition(LifecyclePhase from, LifecyclePhase to)
{
    bool valid = false;

    switch (from) {
    case LifecyclePhase::Uninitialized:
        valid = (to == LifecyclePhase::Preparing || to == LifecyclePhase::Shutdown);
        break;
    case LifecyclePhase::Preparing:
        valid = (to == LifecyclePhase::Prepared || to == LifecyclePhase::Shutdown);
        break;
    case LifecyclePhase::Prepared:
        valid = (to == LifecyclePhase::Preparing || to == LifecyclePhase::AudioRunning || to == LifecyclePhase::Releasing
                 || to == LifecyclePhase::Shutdown);
        break;
    case LifecyclePhase::AudioRunning:
        valid = (to == LifecyclePhase::Prepared || to == LifecyclePhase::Shutdown);
        break;
    case LifecyclePhase::Releasing:
        valid = (to == LifecyclePhase::Released || to == LifecyclePhase::Shutdown);
        break;
    case LifecyclePhase::Released:
        valid = (to == LifecyclePhase::Preparing || to == LifecyclePhase::Shutdown);
        break;
    case LifecyclePhase::Shutdown:
        valid = false; // once-only
        break;
    }

    if (!valid) {
        std::abort();
    }
}

LifecyclePhase LifecycleIsolationRuntime::transitionTo(LifecyclePhase next)
{
    auto previous = convo::consumeAtomic(phase_, std::memory_order_acquire);
    validateTransition(previous, next);

    convo::publishAtomic(phase_, next, std::memory_order_release);
    recordTransition(previous, next);

    // Increment epoch on key transitions
    if (next == LifecyclePhase::Prepared || next == LifecyclePhase::Released) {
        (void)convo::fetchAddAtomic(epochCounter_, uint64_t{1}, std::memory_order_release);
    }

    return next;
}

// ★ C-13: 遷移の記録（trace ring）。transitionTo と abortPrepare で共有する。
void LifecycleIsolationRuntime::recordTransition(LifecyclePhase from, LifecyclePhase to) noexcept
{
    // Record transition（ロックフリーリングバッファ）
    // ★ [work66-P2-2] traceFull_ フラグで満杯後の fetchAddAtomic を防止
    if (traceFull_.load(std::memory_order_relaxed))
        return;

    const size_t idx = convo::fetchAddAtomic(traceWriteIndex_, size_t{1}, std::memory_order_acq_rel);
    if (idx < kTraceBufferSize)
    {
        traceBuffer_[idx].from = from;
        traceBuffer_[idx].to = to;
        traceBuffer_[idx].epochId = convo::consumeAtomic(epochCounter_, std::memory_order_acquire);
        traceBuffer_[idx].timestamp_ns = std::chrono::high_resolution_clock::now()
            .time_since_epoch().count();
    }
    else
    {
        convo::publishAtomic(traceFull_, true, std::memory_order_release);
    }
}

void LifecycleIsolationRuntime::emitPhaseTrace(const std::filesystem::path& outputPath)
{
    const size_t count = std::min(convo::consumeAtomic(traceWriteIndex_, std::memory_order_acquire),
                                  kTraceBufferSize);

    std::stringstream ss;
    ss << "{\n";
    ss << "  \"schema\": \"lifecycle_phase_trace_v1\",\n";
    ss << "  \"transitions\": [\n";

    for (size_t i = 0; i < count; ++i) {
        const auto& t = traceBuffer_[i];
        ss << "    {\n";
        ss << "      \"from\": \"" << static_cast<int>(t.from) << "\",\n";
        ss << "      \"to\": \"" << static_cast<int>(t.to) << "\",\n";
        ss << "      \"epochId\": " << t.epochId << ",\n";
        ss << "      \"timestamp_ns\": " << t.timestamp_ns << "\n";
        ss << "    }";
        if (i + 1 < count) {
            ss << ",";
        }
        ss << "\n";
    }

    ss << "  ],\n";
    ss << "  \"invariant_violations\": {\n";
    ss << "    \"hostChaosViolations\": " << convo::consumeAtomic(hostChaosViolations_, std::memory_order_acquire) << ",\n";
    ss << "    \"duplicatePrepareCollapsed\": " << convo::consumeAtomic(duplicatePrepareCollapsed_, std::memory_order_acquire) << "\n";
    ss << "  }\n";
    ss << "}\n";

    std::ofstream ofs(outputPath);
    ofs << ss.str();
    ofs.close();
}

// ============================================================================
// LifecycleBarrierRuntime
// ============================================================================

LifecycleBarrierRuntime::LifecycleBarrierRuntime(LifecycleIsolationRuntime& lifecycleRuntime)
    : lifecycleRuntime_(lifecycleRuntime)
{
}

void LifecycleBarrierRuntime::publishPreparedBarrier()
{
    const auto phase = lifecycleRuntime_.current();
    if (phase != LifecyclePhase::Prepared && phase != LifecyclePhase::AudioRunning) {
        std::abort();
    }
}

void LifecycleBarrierRuntime::publishReleasingBarrier()
{
    const auto phase = lifecycleRuntime_.current();
    if (phase != LifecyclePhase::Releasing && phase != LifecyclePhase::Released) {
        std::abort();
    }
}

void LifecycleBarrierRuntime::publishShutdownBarrier()
{
    const auto phase = lifecycleRuntime_.current();
    if (phase != LifecyclePhase::Shutdown) {
        std::abort();
    }
}

} // namespace isr
} // namespace convo
