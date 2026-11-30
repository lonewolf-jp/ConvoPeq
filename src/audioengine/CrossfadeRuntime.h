#pragma once

#include <atomic>
#include <algorithm>
#include "AtomicAccess.h"
#include "DspNumericPolicy.h"
#include "ISRDSPHandle.h"          // ★ P1-C: CrossfadeId
#include "core/CommandBuffer.h"    // ★ P1-C: SPSCRingBuffer
#include "core/TimeUtils.h"        // ★ P1-C: getCurrentTimeUs

// CrossfadeRuntime: Crossfade の実行状態を一元管理する Runtime Component。
// AudioEngine から分離され、DSPTransition から参照される。
// ★ Authority/Execution 分離: 判断 (WHETHER) は CrossfadeAuthority、
//   状態管理 (WHAT/STATE) は CrossfadeRuntime が担当。
//
// ★ CrossfadeRuntime は AudioEngine.h を include しない。
//   循環依存回避のため、必要な型 (LinearRamp) は DspNumericPolicy.h から取り込む。
//
// ★ CrossfadeRuntime は CrossfadeId を生成/管理しない。
//   Crossfade ID の権威は CrossfadeAuthorityRuntime::registerCrossfade() が保持。
//   CrossfadeRuntime は Execution Cache として振る舞う。

namespace convo::isr {

// ★ P1-C: AudioThread → Timer へ渡す完了イベント
struct CompletedFadeEvent {
    CrossfadeId id;
    uint64_t    crossfadeGeneration;
    uint64_t    completedTimestampUs;
};
static_assert(std::is_trivially_copyable_v<CompletedFadeEvent>,
    "Must be trivially copyable for SPSC queue");

class CrossfadeRuntime {
public:
    CrossfadeRuntime() noexcept = default;

    // start: DSPTransition::onPublishCompleted() から呼ばれる。
    // 戻り値はこの crossfade の execution generation。RT は block 開始時に読み、
    // ramp 完了 ack に同じ値を載せる（Timer はこの値で active record を照合する）。
    uint64_t start(double fadeTimeSec, double sampleRate) noexcept
    {
        gain_.reset(sampleRate, std::max(0.001, fadeTimeSec));
        // ★ BUG-028 fix (work88): gain_.setCurrentAndTargetValue(0.0) を削除。
        //   start() は NonRT（DSPTransition::onPublishCompleted / publish 完了経路）から呼ばれ、
        //   RT が getGain().getNextValue()/isSmoothing() を読んでいる最中の current/target/step/remaining
        //   書き換えはデータレース（LinearRamp は非 atomic）。fade-in は RT 側
        //   armCrossfadeIfPending（AudioEngine.h:3878）の setTargetValue(1.0) で駆動する。
        //   gain_.reset() のみ維持（totalSteps のみ設定 — prepareToPlay 相当）。
        convo::publishAtomic(pending_, true, std::memory_order_release);
        convo::publishAtomic(rampCompletedGeneration_, uint64_t{0}, std::memory_order_release);
        convo::publishAtomic(abortRequestedGeneration_, uint64_t{0}, std::memory_order_release);
        convo::publishAtomic(abortAcknowledgedGeneration_, uint64_t{0}, std::memory_order_release);
        convo::publishAtomic(queuedFadeTimeSec_, fadeTimeSec, std::memory_order_release);
        convo::publishAtomic(useDryAsOld_, false, std::memory_order_release);
        convo::publishAtomic(firstIrDryPending_, false, std::memory_order_release);
        convo::publishAtomic(startDelayBlocks_, 0, std::memory_order_release);
        convo::publishAtomic(dryHoldSamples_, 0, std::memory_order_release);
        // ★ P1-C: 開始タイムスタンプ記録（Practical-2 Timeout監視用）
        convo::publishAtomic(fadeStartTimestampUs_, getCurrentTimeUs(), std::memory_order_release);
        // ★ P1 hardening (BUG-028 五次レビュー §8): block-boundary semantic consistency の anchor。
        //   start()/complete() の複数 atomic publish が「一貫した batch」として消費されることを
        //   generation の変化で検出可能にする。
        const auto generation = bumpCrossfadeGeneration();
        // activeCrossfadeId_ は触らない — CrossfadeAuthorityRuntime の権威
        return generation;
    }

    // ★ P1-C: Timer 側で完了イベントを消費（診断用。完了権威は atomic ack）。
    //   Producer は AudioThread の notifyRampComplete() だけである。
    //   Timer は push しない（SPSC の単一 Producer 契約を維持）。

    // ★ P1-C: Timer 側で完了イベントを消費
    [[nodiscard]] bool consumeCompletedFade(CompletedFadeEvent& ev) noexcept
    {
        return completedFadeQueue_.pop(ev);
    }

    // ★ D132 (M2): RT 側 ramp 完了検出（LinearRamp remaining 1→0 エッジで exactly-once 呼び出し）。
    //   generation は RT が block 開始時に捕捉した値。atomic ack は Queue drop の影響を受けない。
    //   Timer はこの ack と CrossfadeAuthority の active record を照合する。
    void notifyRampComplete(uint64_t generation) noexcept
    {
        if (generation != 0)
            convo::publishAtomic(rampCompletedGeneration_, generation, std::memory_order_release);
        CompletedFadeEvent ev{ CrossfadeId{0}, generation, getCurrentTimeUs() };
        if (!completedFadeQueue_.push(ev))
        {
            convo::fetchAddAtomic(crossfadeEventDropCount_, uint64_t{1},
                std::memory_order_release);
        }
    }

    [[nodiscard]] uint64_t rampCompletedGeneration() const noexcept
    {
        return convo::consumeAtomic(rampCompletedGeneration_, std::memory_order_acquire);
    }

    [[nodiscard]] bool isRampCompleteAckFor(uint64_t generation) const noexcept
    {
        return generation != 0 && rampCompletedGeneration() == generation;
    }

    // ★ Watchdog は「時間経過で完了」ではなく、AudioThread に安全な中断を要求する。
    //   AudioThread は fading DSP を使わない block の終端で generation を ack する。
    void requestAbort(uint64_t generation) noexcept
    {
        if (generation != 0)
            convo::publishAtomic(abortRequestedGeneration_, generation, std::memory_order_release);
    }

    [[nodiscard]] uint64_t abortRequestedGeneration() const noexcept
    {
        return convo::consumeAtomic(abortRequestedGeneration_, std::memory_order_acquire);
    }

    [[nodiscard]] bool isAbortRequestedFor(uint64_t generation) const noexcept
    {
        return generation != 0 && abortRequestedGeneration() == generation;
    }

    void acknowledgeAbort(uint64_t generation) noexcept
    {
        if (generation != 0)
            convo::publishAtomic(abortAcknowledgedGeneration_, generation, std::memory_order_release);
    }

    [[nodiscard]] bool isAbortAckFor(uint64_t generation) const noexcept
    {
        return generation != 0
            && convo::consumeAtomic(abortAcknowledgedGeneration_, std::memory_order_acquire) == generation;
    }

    // ★ Phase 5 Gate 3: 完了権威の単一判定。
    //   ramp 実走の完了 ack か、Watchdog 要求に対する安全中断 ack のどちらかだけを完了として扱う。
    //   「時間が経過した」だけでは完了にしない（Timer はこの関数だけを見る）。
    [[nodiscard]] bool isCompletionAcknowledgedFor(uint64_t generation) const noexcept
    {
        return isRampCompleteAckFor(generation)
            || (isAbortRequestedFor(generation) && isAbortAckFor(generation));
    }

    // ★ Practical-2: 開始からの経過時間（Timeout 監視用）
    [[nodiscard]] uint64_t getFadeAgeUs() const noexcept
    {
        uint64_t start = convo::consumeAtomic(fadeStartTimestampUs_, std::memory_order_acquire);
        if (start == 0) return 0;
        return getCurrentTimeUs() - start;
    }

    // ★ Practical-6: 超過イベント破棄数を取得
    [[nodiscard]] uint64_t crossfadeEventDropCount() const noexcept
    {
        return convo::consumeAtomic(crossfadeEventDropCount_, std::memory_order_acquire);
    }

    // ★ P1-C/Practical-6: HealthMonitor が drop count を監視するための参照
    [[nodiscard]] const std::atomic<uint64_t>* getCrossfadeEventDropCountRef() const noexcept {
        return &crossfadeEventDropCount_;
    }

    // complete: 通常のクロスフェード完了時。pending_ を false に戻し、
    // stale フラグ (useDryAsOld_, firstIrDryPending_, firstIrDryDone_) をクリア。
    // シャットダウン時は reset() を使用すること。
    void complete() noexcept
    {
        // ★ BUG-028 fix (work88): dryScaleTarget_/startDelayBlocks_/dryHoldSamples_ の
        //   atomic publish を追加。従来 stale フラグのみ reset しており、complete 後の
        //   dryScaleGain_ が stale target を保持し得た（五次レビュー §8 指摘）。
        //   reset() と同一の初期値に戻す。
        convo::publishAtomic(dryScaleTarget_, 1.0, std::memory_order_release);
        convo::publishAtomic(startDelayBlocks_, 0, std::memory_order_release);
        convo::publishAtomic(dryHoldSamples_, 0, std::memory_order_release);
        convo::publishAtomic(pending_, false, std::memory_order_release);
        convo::publishAtomic(useDryAsOld_, false, std::memory_order_release);
        convo::publishAtomic(firstIrDryPending_, false, std::memory_order_release);
        convo::publishAtomic(firstIrDryDone_, false, std::memory_order_release);
        convo::publishAtomic(queuedFadeTimeSec_, 0.030, std::memory_order_release);
        convo::publishAtomic(fadeStartTimestampUs_, 0, std::memory_order_release);
        convo::publishAtomic(rampCompletedGeneration_, uint64_t{0}, std::memory_order_release);
        convo::publishAtomic(abortRequestedGeneration_, uint64_t{0}, std::memory_order_release);
        convo::publishAtomic(abortAcknowledgedGeneration_, uint64_t{0}, std::memory_order_release);
        // ★ P1 hardening (BUG-028 五次レビュー §8): block-boundary consistency anchor。
        bumpCrossfadeGeneration();
        // ★ 五次レビュー §8: dryScaleGain_.setCurrentAndTargetValue(1.0) は追加しない
        //   （NonRT→LinearRamp race 回避）。順序 invariant: complete()（NonRT, atomic batch
        //   publish）→ AudioThread が次回 getDryScaleGain().getNextValue()（RT）で状態を消費。
    }

    // reset: shutdown/releaseResources 時
    void reset() noexcept
    {
        convo::publishAtomic(pending_, false, std::memory_order_release);
        convo::publishAtomic(useDryAsOld_, false, std::memory_order_release);
        convo::publishAtomic(firstIrDryPending_, false, std::memory_order_release);
        convo::publishAtomic(firstIrDryDone_, false, std::memory_order_release);
        convo::publishAtomic(startDelayBlocks_, 0, std::memory_order_release);
        convo::publishAtomic(dryHoldSamples_, 0, std::memory_order_release);
        convo::publishAtomic(queuedFadeTimeSec_, 0.030, std::memory_order_release);
        convo::publishAtomic(dryScaleTarget_, 1.0, std::memory_order_release);
        convo::publishAtomic(fadeStartTimestampUs_, 0, std::memory_order_release);
        convo::publishAtomic(rampCompletedGeneration_, uint64_t{0}, std::memory_order_release);
        convo::publishAtomic(abortRequestedGeneration_, uint64_t{0}, std::memory_order_release);
        convo::publishAtomic(abortAcknowledgedGeneration_, uint64_t{0}, std::memory_order_release);
        gain_.setCurrentAndTargetValue(1.0);
        dryScaleGain_.setCurrentAndTargetValue(1.0);
        // ★ SPSC キューを空に
        CompletedFadeEvent dummy;
        while (completedFadeQueue_.pop(dummy)) {}
    }

    // === RT-safe read-only access ===
    [[nodiscard]] bool isPending() const noexcept
        { return convo::consumeAtomic(pending_, std::memory_order_acquire); }
    [[nodiscard]] bool useDryAsOld() const noexcept
        { return convo::consumeAtomic(useDryAsOld_, std::memory_order_acquire); }
    [[nodiscard]] bool isFirstIrDryPending() const noexcept
        { return convo::consumeAtomic(firstIrDryPending_, std::memory_order_acquire); }
    [[nodiscard]] bool isFirstIrDryDone() const noexcept
        { return convo::consumeAtomic(firstIrDryDone_, std::memory_order_acquire); }
    [[nodiscard]] int getStartDelayBlocks() const noexcept
        { return convo::consumeAtomic(startDelayBlocks_, std::memory_order_acquire); }
    [[nodiscard]] int getDryHoldSamples() const noexcept
        { return convo::consumeAtomic(dryHoldSamples_, std::memory_order_acquire); }
    [[nodiscard]] double getQueuedFadeTimeSec() const noexcept
        { return convo::consumeAtomic(queuedFadeTimeSec_, std::memory_order_acquire); }
    [[nodiscard]] double getDryScaleTarget() const noexcept
        { return convo::consumeAtomic(dryScaleTarget_, std::memory_order_acquire); }
    // ★ P1 hardening (BUG-028 五次レビュー §8): block-boundary semantic consistency anchor。
    //   start()/complete() で increment。RT は block boundary で変化を検知し、複数の atomic
    //   publish（pending_/useDryAsOld_/dryScaleTarget_ 等）が一貫した batch として消費されたことを
    //   確認できる。monotonic increase（単調増加）が invariant。
    [[nodiscard]] uint64_t getCrossfadeGeneration() const noexcept
        { return convo::consumeAtomic(crossfadeGeneration_, std::memory_order_acquire); }
    [[nodiscard]] convo::LinearRamp& getGain() noexcept { return gain_; }
    [[nodiscard]] const convo::LinearRamp& getGain() const noexcept { return gain_; }
    [[nodiscard]] convo::LinearRamp& getDryScaleGain() noexcept { return dryScaleGain_; }
    [[nodiscard]] const convo::LinearRamp& getDryScaleGain() const noexcept { return dryScaleGain_; }

    // === NonRT publish setters ===
    void setFirstIrDryDone(bool v) noexcept
        { convo::publishAtomic(firstIrDryDone_, v, std::memory_order_release); }
    void setStartDelayBlocks(int v) noexcept
        { convo::publishAtomic(startDelayBlocks_, v, std::memory_order_release); }
    void setDryHoldSamples(int v) noexcept
        { convo::publishAtomic(dryHoldSamples_, v, std::memory_order_release); }
    void setDryScaleTarget(double v) noexcept
        { convo::publishAtomic(dryScaleTarget_, v, std::memory_order_release); }

    // ★ Phase-2.5: Emergency Override — 単調増加カウンター
    [[nodiscard]] uint64_t emergencyAbortCount() const noexcept
        { return convo::consumeAtomic(m_emergencyAbortCount_, std::memory_order_acquire); }
    // ★ increment + fetch を原子的に実行（DSPTransition から呼ばれる）
    uint64_t incrementEmergencyAbortCount() noexcept
        { return convo::fetchAddAtomic(m_emergencyAbortCount_, 1u, std::memory_order_acq_rel) + 1; }

private:
    // ★ P1 hardening (BUG-028 五次レビュー §8): crossfade batch 完了 anchor。
    //   start()/complete() の末尾で increment して publish（release）。
    uint64_t bumpCrossfadeGeneration() noexcept
    {
        const auto next = convo::consumeAtomic(crossfadeGeneration_, std::memory_order_relaxed) + 1;
        convo::publishAtomic(crossfadeGeneration_, next, std::memory_order_release);
        return next;
    }

    std::atomic<bool> pending_{ false };
    std::atomic<bool> useDryAsOld_{ false };
    std::atomic<bool> firstIrDryPending_{ false };
    std::atomic<bool> firstIrDryDone_{ false };
    std::atomic<int> startDelayBlocks_{ 0 };
    std::atomic<int> dryHoldSamples_{ 0 };
    std::atomic<double> queuedFadeTimeSec_{ 0.030 };
    std::atomic<double> dryScaleTarget_{ 1.0 };
    // ★ P1 hardening (BUG-028 五次レビュー §8): block-boundary consistency anchor。
    //   start()/complete() の atomic batch publish の完了を表す単調増加カウンタ。
    std::atomic<uint64_t> crossfadeGeneration_{ 0 };
    std::atomic<uint64_t> rampCompletedGeneration_{ 0 };
    std::atomic<uint64_t> abortRequestedGeneration_{ 0 };
    std::atomic<uint64_t> abortAcknowledgedGeneration_{ 0 };
    convo::LinearRamp gain_;
    convo::LinearRamp dryScaleGain_;
    // ★ P1-C: SPSC 完了イベントキュー（AudioThread → Timer）
    SPSCRingBuffer<CompletedFadeEvent, 32> completedFadeQueue_;
    std::atomic<uint64_t> crossfadeEventDropCount_{0};
    std::atomic<uint64_t> fadeStartTimestampUs_{0};
    // ★ Phase-2.5: Emergency Override カウンター
    std::atomic<uint64_t> m_emergencyAbortCount_{0};
    // activeCrossfadeId_ は CrossfadeRuntime に持たせない
    // CrossfadeAuthorityRuntime が唯一権威
};

} // namespace convo::isr
