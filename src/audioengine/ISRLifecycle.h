#pragma once

#include "AtomicAccess.h"

#include <atomic>
#include <mutex>
#include <cstdint>
#include <filesystem>
#include <array>

namespace convo {
namespace isr {

/**
 * ISR 10層 Architecture Layer 0: Lifecycle Isolation Runtime
 * JUCE callback の非決定性を runtime invariant に変換する。
 */

enum class LifecyclePhase
{
    Uninitialized,  // 初期状態
    Preparing,      // prepareToPlay 実行中
    Prepared,       // audioCallback 受付可能
    AudioRunning,   // audioCallback 実行中（re-entrant 禁止）
    Releasing,      // releaseResources 実行中
    Released,       // リソース解放完了
    Shutdown        // 終端（再 prepare 禁止）
};

/**
 * callback 入口での epoch トークン
 *
 * ★ C-13: prepare transaction の整合性検査に使う。
 *   token は「どの prepare transaction か」を epochId で示し、
 *   expectedPhase は「enterPrepare 後の phase（Preparing / collapse 時は Prepared）」、
 *   previousPhase は「prepare 開始前の phase」を保持する。
 */
struct LifecycleToken
{
    uint64_t epochId;        // ★ C-13: この prepare transaction の識別子（enter で採番）
    LifecyclePhase expectedPhase;
    LifecyclePhase previousPhase;
    bool collapsed;          // duplicate-prepare collapse（prepare body を実行しない）
    // ★ C-13: prepare が成功したときだけ commit する SR/BS。
    //   enterPrepare では公開せず、leavePrepare で公開する。
    //   abort した transaction の値が「最後に成功した prepare」を上書きしない。
    int sampleRate;
    int blockSize;
};

/**
 * RT callback 内での stack-local epoch 識別子
 */
struct CallbackExecutionEpoch
{
    uint64_t lifecycleEpoch;
    uint64_t sampleCursor;
};

/**
 * LifecyclePhase ステートマシン runtime
 * JUCE callback の違反（overlap, late callback, etc.）を検出・abort する。
 *
 * 受入条件（LIF-1～LIF-6）:
 *  - LIF-1: prepareToPlay serialized
 *  - LIF-2: releaseResources は AudioRunning 中に呼べない
 *  - LIF-3: Releasing phase 中の publish 禁止
 *  - LIF-4: crossfade start は Prepared 以降のみ
 *  - LIF-5: callback 中 runtimeVersion 変化なし
 *  - LIF-6: callback 中 DSP generation 変化なし
 */
class LifecycleIsolationRuntime
{
public:
    LifecycleIsolationRuntime();
    ~LifecycleIsolationRuntime();

    // NonRT: prepareToPlay 入口
    //
    // ★ C-13: 引数は (sampleRate, blockSize) の順。呼出し側は
    //   enterPrepare(static_cast<int>(sampleRate), samplesPerBlockExpected) で渡す。
    //   旧コードは逆順で渡しており、duplicate-prepare collapse の判定
    //   （SR/BS 一致）が常に不一致になっていた。
    LifecycleToken enterPrepare(int sampleRate, int blockSize);
    void leavePrepare(LifecycleToken token);

    // ★ C-13: prepare 失敗時の明示的な巻き戻し。
    //   prepare body がリソースを変更した後に失敗した場合、EngineLifecycleState は
    //   Unprepared になる。LifecyclePhase も資源状態に整合させる必要がある。
    //
    //   token が現在の prepare transaction に対応していることを epochId で確認し、
    //   古い token による abort が新しい prepare を取り消さないようにする。
    //   Shutdown / Releasing を abort で上書きしない。
    //
    //   restorePrevious: true  = リソース変更前の早期 return。previousPhase へ戻す。
    //                    false = rollbackPrepareFailure() で buffer を解放した後。
    //                            Prepared へは戻さず、資源状態に合う phase にする。
    //
    //   戻り値: true = abort を適用した / false = stale token または対象外 phase。
    [[nodiscard]] bool abortPrepare(LifecycleToken token, bool restorePrevious);

    // RT: audioCallback 入口
    LifecycleToken enterAudioCallback();
    void leaveAudioCallback(LifecycleToken token);

    // NonRT: releaseResources 入口
    LifecycleToken enterRelease();
    void leaveRelease(LifecycleToken token);

    // 終端
    void shutdown();

    // 現在 phase（RT safe: atomic read）
    LifecyclePhase current() const noexcept;

    // phase が AudioRunning であることを assert（RT callable）
    void assertAudioRunning() const noexcept;

    // artifact emit（shutdown time または CI trigger）
    void emitPhaseTrace(const std::filesystem::path& outputPath);

private:
    struct PhaseTransition
    {
        LifecyclePhase from;
        LifecyclePhase to;
        uint64_t epochId;
        uint64_t timestamp_ns;
    };

    void validateTransition(LifecyclePhase from, LifecyclePhase to);
    LifecyclePhase transitionTo(LifecyclePhase next);
    // ★ C-13: abort の巻き戻し遷移も trace に残す（transitionTo は遷移表を検査するが、
    //   abort は例外的な巻き戻しであり遷移表の forward 遷移ではない）。
    void recordTransition(LifecyclePhase from, LifecyclePhase to) noexcept;

    // ★ C-13 (テスト用): 現在の prepare transaction の epoch。
    //   テストが stale token を作るために使う（製品コードは token をそのまま渡す）。
public:
    [[nodiscard]] uint64_t currentLifecycleEpoch() const noexcept
    {
        return convo::consumeAtomic (epochCounter_, std::memory_order_acquire);
    }
private:

    std::atomic<LifecyclePhase> phase_{ LifecyclePhase::Uninitialized };
    std::atomic<uint64_t> epochCounter_{ 0 };
    std::atomic<uint32_t> hostChaosViolations_{ 0 };
    std::atomic<uint32_t> duplicatePrepareCollapsed_{ 0 };
    std::atomic<int> lastPreparedSampleRate_{ 0 };
    std::atomic<int> lastPreparedBlockSize_{ 0 };
    std::mutex nonRtGuard_;

    // artifact 用 trace buffer（ロックフリーリングバッファ）
    static constexpr size_t kTraceBufferSize = 4096;
    std::array<PhaseTransition, kTraceBufferSize> traceBuffer_{};
    std::atomic<size_t> traceWriteIndex_{0};
    std::atomic<bool> traceFull_{false};
};

/**
 * LifecyclePhase transition に HB edge を付与する
 */
class LifecycleBarrierRuntime
{
public:
    LifecycleBarrierRuntime(LifecycleIsolationRuntime& lifecycleRuntime);

    // prepareToPlay 完了後、Prepared HB edge を emit
    void publishPreparedBarrier();

    // releaseResources 開始前、AudioStopped HB edge を emit
    void publishReleasingBarrier();

    // shutdown 完了後、Shutdown HB edge を emit
    void publishShutdownBarrier();

private:
    LifecycleIsolationRuntime& lifecycleRuntime_;
};

} // namespace isr
} // namespace convo
