#include <JuceHeader.h>
#include "AudioEngine.h"
#include "RuntimePublicationOrchestrator.h"
#include "ISRRetireRouter.h"

//==============================================================================
// [P0-15] Retire PR: Retire / reclaim operations
//         (enqueueRetire / tryReclaimResources / drainDeferredRetireQueues)
//         Part of AudioEngine.Threading.cpp 3-way split.
//==============================================================================

namespace
{
    constexpr size_t kReclaimBacklogWarnThreshold = 128;
    constexpr int kBaseRetireHighWatermark = 3072;
    constexpr int kBaseRetireLowWatermark = 1024;
    constexpr int kEmergencyReclaimBoostWindowMs = 500;
    constexpr int kEmergencyReclaimBoostMaxCount = 2;
    constexpr int kEmergencyReclaimBoostMinIntervalMs = 10;
    constexpr int kRetirePressureMildPercent = 75;
    constexpr int kRetirePressureMediumPercent = 90;
    constexpr int kRetirePressureSeverePercent = 95;

    [[nodiscard]] double clampScale(double value) noexcept
    {
        return juce::jlimit(0.75, 1.50, value);
    }
}

[[nodiscard]] bool AudioEngine::enqueueRetireEpochBounded(void* ptr, void (*deleter)(void*), uint64_t epoch) noexcept
{
    return m_retireRouter->enqueueRetire(ptr, deleter, epoch, DeletionEntryType::Generic) == convo::isr::RetireEnqueueResult::Success;
}

void AudioEngine::tryReclaimResources() noexcept
{
    // ★ F1'-b (2026-10-25) 監査対応（欠陥 A）: 「何も無ければ何もしない」判定に
    //   延期リストを含める。延期エントリは D/Q/E/T のどこにも入っていないため、
    //   これを含めないと早期 return して再試行に永久に到達しない。
    const bool routerEmpty = (m_retireRouter->pendingRetireCount() == 0
                              && m_retireRouter->residentCountAtomic() == 0);
    const bool deferredEmpty = (deferredDestroyResidentAtomic() == 0);
    // F-2 (2026-10-25): deferred quarantine-slot destruction must also reach the tick.
    const bool quarantineEmpty = (dspHandleRuntime_.deferredQuarantineDestroyCount() == 0);
    // ★ P0-7 残存課題 (C-C): deferred rollback destruction must also reach the tick.
    const bool rollbackEmpty = (dspHandleRuntime_.deferredRollbackCount() == 0);
    if (routerEmpty && deferredEmpty && quarantineEmpty && rollbackEmpty)
        return;

    convo::fetchAddAtomic(rtAuxMutable_.runtimeReclaimCount, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    m_retireRouter->tryReclaim();

    // ★ F1'-b: pin 残留で延期された破棄を再試行する。
    //   pin が解放されていれば、ここで初めて物理破棄が完了する。
    (void)retryDeferredDestroys();
    // F-2: pin が外れた quarantine slot を破棄する（所有者はスロット）。
    (void)dspHandleRuntime_.retryDeferredQuarantineDestroy();
    // ★ P0-7 残存課題 (C-C): pin 残留で延期された rollback も同じ tick で再試行する。
    (void)dspHandleRuntime_.retryDeferredRollbackDestroy();
}

void AudioEngine::drainDeferredRetireQueues(bool allowDuringShutdown) noexcept
{
    if (!allowDuringShutdown && isShutdownInProgress())
        return;

    // ★ E-1.9-A: empty-drain suppression — skip drain when nothing is pending.
    //   Lock-free atomic checks only (no mutex on Non-RT path). Shutdown drains
    //   (allowDuringShutdown=true) are never suppressed.
    // ★ F1'-b (2026-10-25) 監査対応（欠陥 A）: 延期リストも「保留あり」とみなす。
    //   これを含めないと、D/Q/E/T が空のとき早期 return して再試行に到達しない。
    // ★ C-12: pendingReclaimHandles_ だけが残っている場合も drain を実行する。
    //   ここに含めないと、retire 済みだが epoch 未達で延期された handle を再試行する
    //   経路が「他が空」のときに限って消え、slot が解放されないまま残る。
    if (!allowDuringShutdown
        && m_retireRouter->pendingRetireCount() == 0
        && m_retireRouter->residentCountAtomic() == 0
        && deferredDestroyResidentAtomic() == 0
        && dspHandleRuntime_.deferredQuarantineDestroyCount() == 0
        && dspHandleRuntime_.deferredRollbackCount() == 0
        && pendingReclaimHandleCount() == 0)
        return;

    const double startMs = juce::Time::getMillisecondCounterHiRes();

    // ★ dash2 §1.4 (B0-5): setReclaimInFlightCount(1/0) → onReclaimBegin()/onReclaimEnd()。
    //   reclaim 実行中のフラグ計数を semantic event（fetch_add/fetch_sub 対）で行う。
    runtimePublicationBridge_.onReclaimBegin();
    m_retireRouter->tryReclaim();
    // [P1-21] epoch-free API: minReaderEpoch を直接渡す
    m_coordinator.reclaim(m_retireRouter->getMinReaderEpoch());
    runtimePublicationBridge_.onReclaimEnd();

    // ★ F1'-b (2026-10-25): pin 残留で延期された破棄を再試行する。
    //   drain の後に置くことで、retire 済み → pin 解放済み の順序が保証される。
    (void)retryDeferredDestroys();
    // F-2 (2026-10-25): pin が外れた quarantine slot を破棄する（所有者はスロット）。
    (void)dspHandleRuntime_.retryDeferredQuarantineDestroy();
    // ★ C-C: pin 残留で延期された rollback も再試行する。
    //   世代一致・state==Constructing・pin==0 の 3 条件を retry 側が検査するため、
    //   通常運用中でも安全に呼べる（shutdown では producer join 後）。
    if (allowDuringShutdown)
        (void)dspHandleRuntime_.retryDeferredRollbackDestroy();

    // ★ work88 (Phase 3): 保留中 reclaim の再試行。
    //   requestReclaim が RT Reader の古い epoch 参照により遅延した handle を、
    //   minReaderEpoch が進んだ後に再試行する（slot リーク防止）。
    //   retireDSPHandleForRuntime が epoch 安全でない場合に pendingReclaimHandles_ へ登録した。
    //
    // ★ dash2 §2.1 (Phase C — R4 retire 順序, INV 明文化):
    //   INV-EPOCH-1: retire 済み handle の reclaim 可否は retireEpoch と minReaderEpoch の
    //                 比較のみで決定する（下記の retireEpoch < minReaderEpoch 判定）。
    //   INV-EPOCH-2: reader が grace period 内に居る限り reclaim 禁止（retire 順序とは無関係）。
    //   INV-FIFO-1:  pendingReclaimHandles_ の処理順序は epoch 順を目指す（optimization /
    //                determinism / telemetry の property）。memory safety ではない —
    //                FIFO 順序逆転があっても INV-EPOCH-1/2 が保たれていれば UAF は発生しない。
    //   （RCU 整合性: ISO C++ P0279R1 — retire/reclaim の安全性は read-side critical section と
    //     grace period の関係で決まり、単なるキュー処理順序ではない。）
    //
    // ★ C-0 事前監査（2026-08-19）: R4 retire 順序（FIFO）の完全解消 — 判定 NO-GO。
    //   evidence/phase-c-0-r4-retire-order-audit.md 参照。
    //   - AC-R4-1〜10 全充足（shutdownReclaim 排除・ReclaimAuthority 一本化は実装済み）。
    //   - 残る「retire 順序逆転の完全解消」は INV-FIFO-1 で secondary（optimization /
    //     determinism / telemetry）と定義。memory safety ではない。
    //   - Epoch safety ≠ FIFO — INV-EPOCH-1/2 が既に UAF を保証。FIFO 強化は実装しない。
    //   - 条件付き GO: FIFO 順序が determinism / telemetry 要件として必須になる設計確定時。
    {
        // 登録は複数スレッド（retireDSPHandleForRuntime）から行われるため、まず排他して抽出。
        // ★ dash2 §2.2 (G14): pendingReclaimHandles_ は ReclaimIdentity（handle + retireSequence）。
        std::vector<convo::isr::ReclaimIdentity> pending;
        {
            std::lock_guard<std::mutex> lock(pendingReclaimHandlesMutex_);
            pending.swap(pendingReclaimHandles_);
        }
        for (const auto& identity : pending)
        {
            const auto& handle = identity.handle;
            // requestReclaim は retire（冪等）+ epoch 確認 + reclaim を実行する。
            //   epoch がまだ安全でない場合は deferred として false を返し、次の drain で再試行。
            //
            //   ★ work88: quarantineSlot 経路（AudioEngine.Threading.cpp:59）が retire 直後に
            //   state を Quarantined に遷移するため、保留中の handle が後から隔離された場合、
            //   requestReclaim の retire() が Quarantined を Retired に上書きしてしまう。
            //   これを防ぐため、現在の state が Retired のままの場合のみ reclaim する
            //   （Quarantined/Reclaimed は quarantine lifecycle / 他経路が所有 — 二重管理防止）。
            //
            //   ★ STG-9-D1 / RC-1: epoch の判断は ReclaimAuthority（reclaimNormal）へ一本化する。
            //   本関数は caller-side の epoch 事前判定を持たない（TOCTOU window の除去）。
            if (dspHandleRuntime_.isRetired(handle))
            {
                // G (2026-10-25): keep the ORIGINAL retirement epoch. Recomputing
            // currentEpoch() here made every retry look unsafe forever.
            const auto retireEpoch = identity.retireSequence;
                // ★ STG-9-D1 / RC-1 訂正（R2）: retry は「同一 entry の継続」ではなく
                //   「old entry → new deferred attempt → new entry」の置換である。
                //   requestReclaim の deferred 戻りは reclaimNormal が onReclaimBegin (+1) した
                //   新しい +1 を伴うため、置換される old entry の +1 を対で解放する。
                //   差分は +0（new +1 / old -1）。
                //   順序は必ず push_back → onReclaimEnd。逆順にすると swap window 中に
                //   member list が空の時間帯が生じ、その間の drain predicate を壊す。
                if (!runtimePublicationBridge_.requestReclaim(handle, dspHandleRuntime_,
                                                              *m_retireRouter, retireEpoch))
                {
                    std::lock_guard<std::mutex> lock(pendingReclaimHandlesMutex_);
                    // ★ dash2 §2.2 (G14): ReclaimIdentity として再登録。
                    pendingReclaimHandles_.push_back(
                        convo::isr::ReclaimIdentity{ handle, retireEpoch });
                    // ★ STG-9-D1 / R2: 置換された old entry の +1 を解放（retry replacement accounting）。
                    runtimePublicationBridge_.onReclaimEnd();
                }
            }
            else
            {
                // ★ STG-9-D1 / RC-1: terminal drop — reclaim accounting の終端点。
                //   本 entry は deferred 通知 1 回（= reclaimInFlightCount_ +1 1 回）と 1:1 で
                //   対応する。handle の reclaim obligation は他 sink（quarantine lifecycle /
                //   他経路の reclaim）で終端化されたため、entry が消える際にその +1 を対で解除する。
                //   これを欠くと counter が identity より長生きし、
                //   ShutdownScheduler::isFullyDrained()（Coordinator.cpp:542 の ==0 判定）が
                //   恒久 false となって waitForDrain が budget 満了し、
                //   markShutdownComplete が CoordinatorState::Faulted を書き込む。
                //   RC-1 ownership contract:
                //     deferred entry → pendingReclaimHandles_ →
                //       success consume : reclaimNormal の既存 -1（Coordinator.cpp:716）
                //       terminal drop   : ここでの -1
                runtimePublicationBridge_.onReclaimEnd();
            }
        }
    }

    const std::uint64_t fallbackDepth = 0;
    const std::uint64_t retireDepth = static_cast<std::uint64_t>(m_retireRouter->pendingRetireCount());

    convo::publishAtomic(fallbackQueueDepth_, fallbackDepth, std::memory_order_release);
    convo::publishAtomic(retireQueueDepth_, retireDepth, std::memory_order_release);
    // ★ Practical-1: Retire Queue High Watermark 更新
    {
        uint64_t current = retireDepth;
        uint64_t prevMax = convo::consumeAtomic(maxPendingRetireObserved_, std::memory_order_acquire);
        while (current > prevMax) {
            if (convo::compareExchangeAtomic(maxPendingRetireObserved_, prevMax, current,
                                             std::memory_order_acq_rel, std::memory_order_acquire))
                break;
        }
    }
    // ★ dash2 §1.4 (B0-5): Coordinator へのスナップショット setter 上書きを撤去。
    //   retire/fallback/deferred バックログは AudioEngine::isFullyDrained（Layer 1）が
    //   m_retireRouter->pendingRetireCount() / ringResident / quarantine 各 resident を
    //   直接参照して判定する（dash2 §1.4 設計方針 — isFullyDrained は実測値を直接判定）。

    const std::uint64_t quarantineResident = worldAuthority_.lifetime().getQuarantineResidentCount();
    convo::publishAtomic(quarantineResident_, quarantineResident, std::memory_order_release);

    const auto computeBackpressureScales = [this, retireDepth, quarantineResident]() noexcept
    {
        const double sr = convo::consumeAtomic(currentSampleRate, std::memory_order_acquire);
        const int osFactorRaw = convo::consumeAtomic(manualOversamplingFactor, std::memory_order_acquire);
        const int osFactor = osFactorRaw > 0 ? osFactorRaw : 1;
        const std::uint64_t rebuildBacklog = convo::consumeAtomic(rebuildBacklog_, std::memory_order_acquire);

        const double sampleRateScale = clampScale((sr > 0.0) ? (sr / 48000.0) : 1.0);
        const double oversamplingScale = clampScale(static_cast<double>(osFactor));
        const double irComplexityScale = clampScale(1.0 + static_cast<double>(rebuildBacklog) * 0.02);
        const double memoryPressureRaw = 1.0
            + static_cast<double>(retireDepth) / static_cast<double>(kBaseRetireHighWatermark)
            + static_cast<double>(fallbackDepth) / static_cast<double>(kBaseRetireLowWatermark)
            + static_cast<double>(quarantineResident) / static_cast<double>(kBaseRetireLowWatermark);
        const double memoryPressureScale = clampScale(memoryPressureRaw);

        const double combinedScale = clampScale((sampleRateScale + oversamplingScale + irComplexityScale + memoryPressureScale) * 0.25);

        return std::pair<int, int> {
            std::max(kBaseRetireHighWatermark, static_cast<int>(std::llround(static_cast<double>(kBaseRetireHighWatermark) * combinedScale))),
            std::max(kBaseRetireLowWatermark, static_cast<int>(std::llround(static_cast<double>(kBaseRetireLowWatermark) * combinedScale)))
        };
    };

    auto [targetHwm, targetLwm] = computeBackpressureScales();
    if (targetLwm >= targetHwm)
        targetLwm = std::max(kBaseRetireLowWatermark, targetHwm - 1);

    int hwm = std::max(kBaseRetireHighWatermark, convo::consumeAtomic(retireHighWatermark_, std::memory_order_acquire));
    int lwm = std::min(hwm - 1, std::max(kBaseRetireLowWatermark, convo::consumeAtomic(retireLowWatermark_, std::memory_order_acquire)));
    const bool wasSaturated = convo::consumeAtomic(retireSaturationActive_, std::memory_order_acquire);

    if (retireDepth >= static_cast<std::uint64_t>(lwm))
    {
        hwm = std::max(hwm, targetHwm);
        lwm = std::max(lwm, std::min(targetLwm, hwm - 1));
        convo::publishAtomic(retireHighWatermark_, hwm, std::memory_order_release);
        convo::publishAtomic(retireLowWatermark_, lwm, std::memory_order_release);
    }

    const bool nowSaturated = retireDepth >= static_cast<std::uint64_t>(hwm);
    const std::uint64_t publishCount = convo::consumeAtomic(rtAuxMutable_.runtimePublishCount, std::memory_order_acquire);

    const int retirePressureLevel = evaluateRetirePressureLevelNoRt(retireDepth, hwm);
    applyRetirePressurePolicyNoRt(retirePressureLevel, retireDepth);

    // ★ C-1.3: overflow→throttle 結合（overflow 継続時間 + 頻度の二重判定）
    {
        const uint64_t droppedTotal = worldAuthority_.lifetime().droppedIntentCount();
        const uint64_t prevDropped = convo::exchangeAtomic(prevDroppedSnapshot_,
            droppedTotal, std::memory_order_acq_rel);
        const uint64_t droppedDelta = (droppedTotal > prevDropped)
            ? (droppedTotal - prevDropped) : 0;

        // ★ work88 (BUG-015/027 配線漏れ解消): Quarantine fallback も full で drop された場合、
        //   安全要件違反（bad DSP の quarantine 遅延 → RT からアクセス不能な DSP が残存）の
        //   重大シグナルとして backpressure 昇格へ統合する。
        //   quarantineFallbackDropCount は Intent Queue + Quarantine 専用 fallback ring の
        //   両方が full になった場合のみ increment される（ISRRuntimePublicationCoordinator.cpp:717）。
        //   drop が一度でも発生したら Critical 昇格へ（RuntimeHealthMonitor が
        //   injectBackpressureSignal 経由で PolicyEngine 評価 → 停止判断）。
        const uint64_t quarantineFallbackDrop = runtimePublicationBridge_.quarantineFallbackDropCount();
        const uint64_t prevQDrop = convo::exchangeAtomic(prevQuarantineFallbackDropSnapshot_,
            quarantineFallbackDrop, std::memory_order_acq_rel);
        const uint64_t qDropDelta = (quarantineFallbackDrop > prevQDrop)
            ? (quarantineFallbackDrop - prevQDrop) : 0;

        // ★ work88 (六次レビュー — INV-5): Recovery Intent push 失敗（queue full）の drop 記録。
        //   recoveryIntentDropCount は recoveryIntentQueue_（Builder Work Queue）が full のときのみ
        //   increment される（ISRRuntimePublicationCoordinator.cpp — submitRecoveryRequest）。
        //   Recovery は quarantined DSP の復旧であり、drop されると quarantine されたまま復旧しない
        //   （安全要件違反と同等）ため、Critical 相当として backpressure 昇格へ統合する。
        const uint64_t recoveryDrop = runtimePublicationBridge_.recoveryIntentDropCount();
        const uint64_t prevRecoveryDrop = convo::exchangeAtomic(prevRecoveryIntentDropSnapshot_,
            recoveryDrop, std::memory_order_acq_rel);
        const uint64_t recoveryDropDelta = (recoveryDrop > prevRecoveryDrop)
            ? (recoveryDrop - prevRecoveryDrop) : 0;

        // overflowStartTimestamp による継続時間追跡
        const uint64_t overflowStart = worldAuthority_.lifetime().overflowStartTimestamp();
        bool chronicByDuration = false;
        if (overflowStart != 0) {
            const auto now = static_cast<uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            // ナノ秒→ミリ秒変換: /1000 はマイクロ秒になるため /1'000'000 を使用
            const uint64_t overflowDurationMs = (now - overflowStart) / 1'000'000;
            chronicByDuration = (overflowDurationMs > 5000);  // 5000ms = 5秒
        }

        // overflowWindowCounter による頻度追跡
        const uint64_t windowOverflows = worldAuthority_.lifetime().overflowWindowCounter();
        constexpr uint64_t kWindowDurationSec = 30;
        const double overflowRate = (kWindowDurationSec > 0)
            ? static_cast<double>(windowOverflows) / kWindowDurationSec : 0.0;
        constexpr double kOverflowRateThreshold = 3.0;
        const bool chronicByFrequency = (overflowRate > kOverflowRateThreshold);

        const bool overflowActive = (droppedDelta > 0);
        const bool quarantineDropActive = (qDropDelta > 0);  // ★ work88: Quarantine drop は即 Critical 相当
        const bool recoveryDropActive = (recoveryDropDelta > 0);  // ★ work88 (六次レビュー): Recovery drop も Critical 相当
        const int overflowLevel = (overflowActive || chronicByDuration || chronicByFrequency) ? 3 : 0;
        // ★ work88: quarantine/recovery drop は安全要件違反のため Critical 扱い（retirePressureLevel と独立）
        const int effectiveLevel = std::max(retirePressureLevel,
            (quarantineDropActive || recoveryDropActive) ? 3 : overflowLevel);

        // effectiveLevel に基づいてフラグ設定
        convo::publishAtomic(retirePressurePublicationThrottleActive_,
            effectiveLevel >= 2, std::memory_order_release);
        // [work37 Phase 9.41] 抑制開始時刻を記録/解除（overflow 連動）
        // ★ Work39: 通常時は injectBackpressureSignal 経由、Critical 水準のみ緊急直接
        if (effectiveLevel >= 3) {
            if (overflowRate > 10.0) {
                // Critical 水準: 緊急直接書き込み
                convo::publishAtomic(retirePressureAdmissionStrict_, true, std::memory_order_release);
            } else {
                // 通常時: injectBackpressureSignal 経由（PolicyEngine で評価）
                m_healthMonitor.injectBackpressureSignal(retireDepth, overflowRate);
            }
            if (convo::consumeAtomic(suppressionStartUs_, std::memory_order_acquire) == 0)
                convo::publishAtomic(suppressionStartUs_, convo::getCurrentTimeUs(), std::memory_order_release);
        } else {
            // 注意: suppressStartUs_ のリセットは applyRetirePressurePolicyNoRt 内でも行われる
        }
        convo::publishAtomic(retireProtectiveModeActive_,
            effectiveLevel >= 3, std::memory_order_release);
    }

    if (!wasSaturated && nowSaturated)
    {
        convo::publishAtomic(retireSaturationActive_, true, std::memory_order_release);
        convo::publishAtomic(retireSaturationRecoveryPending_, false, std::memory_order_release);
        convo::publishAtomic(retireSaturationRecoveryBaselinePublishCount_, publishCount, std::memory_order_release);
        convo::fetchAddAtomic(saturationEnterCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    }
    else if (wasSaturated)
    {
        const bool belowOrEqualLowWatermark = retireDepth <= static_cast<std::uint64_t>(lwm);
        if (belowOrEqualLowWatermark)
        {
            const bool recoveryPending = convo::consumeAtomic(retireSaturationRecoveryPending_, std::memory_order_acquire);
            if (!recoveryPending)
            {
                convo::publishAtomic(retireSaturationRecoveryPending_, true, std::memory_order_release);
                convo::publishAtomic(retireSaturationRecoveryBaselinePublishCount_, publishCount, std::memory_order_release);
            }
            else
            {
                const std::uint64_t baselinePublishCount = convo::consumeAtomic(retireSaturationRecoveryBaselinePublishCount_, std::memory_order_acquire);
                const bool observedAtLeastOnePublicationCycle = publishCount > baselinePublishCount;
                if (observedAtLeastOnePublicationCycle)
                {
                    hwm = std::max(kBaseRetireHighWatermark, hwm - 128);
                    lwm = std::max(kBaseRetireLowWatermark, lwm - 128);
                    if (lwm >= hwm)
                        lwm = std::max(kBaseRetireLowWatermark, hwm - 1);
                    convo::publishAtomic(retireHighWatermark_, hwm, std::memory_order_release);
                    convo::publishAtomic(retireLowWatermark_, lwm, std::memory_order_release);

                    convo::publishAtomic(retireSaturationActive_, false, std::memory_order_release);
                    convo::publishAtomic(retireSaturationRecoveryPending_, false, std::memory_order_release);
                    convo::fetchAddAtomic(saturationExitCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
                }
            }
        }
        else
        {
            convo::publishAtomic(retireSaturationRecoveryPending_, false, std::memory_order_release);
            convo::publishAtomic(retireSaturationRecoveryBaselinePublishCount_, publishCount, std::memory_order_release);
        }
    }

    {
        const bool saturatedNow = convo::consumeAtomic(retireSaturationActive_, std::memory_order_acquire);
        const bool protectiveModeActive = convo::consumeAtomic(retireProtectiveModeActive_, std::memory_order_acquire);
        const std::int64_t nowTicks = juce::Time::getHighResolutionTicks();
        const std::int64_t ticksPerSecond = juce::Time::getHighResolutionTicksPerSecond();
        const std::int64_t boostWindowTicks = (ticksPerSecond * kEmergencyReclaimBoostWindowMs) / 1000;
        const std::int64_t minIntervalTicks = (ticksPerSecond * kEmergencyReclaimBoostMinIntervalMs) / 1000;

        if (saturatedNow || protectiveModeActive)
        {
            std::int64_t windowStart = convo::consumeAtomic(emergencyReclaimWindowStartTicks_, std::memory_order_acquire);
            if (windowStart <= 0 || (boostWindowTicks > 0 && (nowTicks - windowStart) > boostWindowTicks))
            {
                convo::publishAtomic(emergencyReclaimWindowStartTicks_, nowTicks, std::memory_order_release);
                convo::publishAtomic(emergencyReclaimBoostCount_, 0, std::memory_order_release);
                windowStart = nowTicks;
            }

            const int boostCount = convo::consumeAtomic(emergencyReclaimBoostCount_, std::memory_order_acquire);
            const std::int64_t lastBoostTicks = convo::consumeAtomic(emergencyReclaimLastBoostTicks_, std::memory_order_acquire);
            const bool withinWindow = (boostWindowTicks <= 0) || ((nowTicks - windowStart) <= boostWindowTicks);
            const bool intervalReady = (lastBoostTicks <= 0) || (minIntervalTicks <= 0) || ((nowTicks - lastBoostTicks) >= minIntervalTicks);

            if (withinWindow && boostCount < kEmergencyReclaimBoostMaxCount && intervalReady)
            {
                // ★ dash2 §1.4 (B0-5): setReclaimInFlightCount(1/0) → onReclaimBegin()/onReclaimEnd()。
                runtimePublicationBridge_.onReclaimBegin();
                m_retireRouter->tryReclaim();
                m_coordinator.reclaim(m_retireRouter->getMinReaderEpoch());
                runtimePublicationBridge_.onReclaimEnd();

                convo::publishAtomic(emergencyReclaimLastBoostTicks_, nowTicks, std::memory_order_release);
                convo::fetchAddAtomic(emergencyReclaimBoostCount_, 1, std::memory_order_acq_rel);
            }
        }
        else
        {
            convo::publishAtomic(emergencyReclaimWindowStartTicks_, 0, std::memory_order_release);
            convo::publishAtomic(emergencyReclaimLastBoostTicks_, 0, std::memory_order_release);
            convo::publishAtomic(emergencyReclaimBoostCount_, 0, std::memory_order_release);
        }
    }

    const double elapsedMs = juce::Time::getMillisecondCounterHiRes() - startMs;
    convo::publishAtomic(reclaimLatency_, elapsedMs, std::memory_order_release);

    const uint64_t dropped = convo::consumeAtomic(rtLocalState_.audioThreadRetireEnqueueDropped, std::memory_order_acquire);
    if (dropped >= kReclaimBacklogWarnThreshold)
    {
        juce::Logger::writeToLog("[DIAG] deferred reclaim enqueue drops=" + juce::String(static_cast<juce::int64>(dropped)));
    }
}

int AudioEngine::evaluateRetirePressureLevelNoRt(std::uint64_t retireDepth,
                                                 int highWatermark) const noexcept
{
    const int safeHwm = std::max(1, highWatermark);
    const std::uint64_t ratioPercent = (retireDepth * 100ull) / static_cast<std::uint64_t>(safeHwm);

    if (ratioPercent >= static_cast<std::uint64_t>(kRetirePressureSeverePercent))
        return 3;
    if (ratioPercent >= static_cast<std::uint64_t>(kRetirePressureMediumPercent))
        return 2;
    if (ratioPercent >= static_cast<std::uint64_t>(kRetirePressureMildPercent))
        return 1;
    return 0;
}

void AudioEngine::applyRetirePressurePolicyNoRt(int retirePressureLevel,
                                                std::uint64_t retireDepth) noexcept
{
    const int previousLevel = convo::exchangeAtomic(retirePressureLevel_, retirePressureLevel, std::memory_order_acq_rel);
    const bool previousProtective = convo::consumeAtomic(retireProtectiveModeActive_, std::memory_order_acquire);

    const bool mild = retirePressureLevel >= 1;
    const bool medium = retirePressureLevel >= 2;
    const bool severe = retirePressureLevel >= 3;
    const bool critical = severe && (retireDepth >= static_cast<std::uint64_t>(std::max(1, convo::consumeAtomic(retireHighWatermark_, std::memory_order_acquire))));

    convo::publishAtomic(retirePressureCoalescingActive_, mild, std::memory_order_release);
    convo::publishAtomic(retirePressurePublicationThrottleActive_, medium, std::memory_order_release);
    // ★ Work39: Critical 水準のみ緊急直接、通常は injectBackpressureSignal 経由
    if (critical) {
        // Critical 水準: 緊急直接書き込み
        convo::publishAtomic(retirePressureAdmissionStrict_, true, std::memory_order_release);
    } else if (severe) {
        // 通常の重度: injectBackpressureSignal 経由（PolicyEngine で評価）
        m_healthMonitor.injectBackpressureSignal(retireDepth, 0.0);
    } else {
        convo::publishAtomic(retirePressureAdmissionStrict_, false, std::memory_order_release);
    }
    // [work37 Phase 9.41] 抑制開始時刻を記録/解除
    if (severe) {
        if (convo::consumeAtomic(suppressionStartUs_, std::memory_order_acquire) == 0)
            convo::publishAtomic(suppressionStartUs_, convo::getCurrentTimeUs(), std::memory_order_release);
    } else {
        // 抑制解除 → 開始時刻をリセット（checkSuppressionDuration が誤発火するのを防止）
        convo::publishAtomic(suppressionStartUs_, uint64_t{0}, std::memory_order_release);
    }
    convo::publishAtomic(retireProtectiveModeActive_, critical, std::memory_order_release);

    if (!previousProtective && critical)
    {
        convo::fetchAddAtomic(retireProtectiveModeEnterCount_, static_cast<std::uint64_t>(1), std::memory_order_acq_rel);
    }

    if (previousLevel != retirePressureLevel)
    {
        juce::Logger::writeToLog("[DIAG] retire pressure level changed="
            + juce::String(retirePressureLevel)
            + " retireDepth=" + juce::String(static_cast<juce::int64>(retireDepth))
            + " hwm=" + juce::String(convo::consumeAtomic(retireHighWatermark_, std::memory_order_acquire))
            + " policy{coalesce=" + juce::String(mild ? 1 : 0)
            + ", throttle=" + juce::String(medium ? 1 : 0)
            + ", strict=" + juce::String(severe ? 1 : 0)
            + ", protective=" + juce::String(critical ? 1 : 0)
            + "}");
    }
}
