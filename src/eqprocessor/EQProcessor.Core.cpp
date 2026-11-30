//============================================================================
// EQProcessor.Core.cpp  ── v0.2 (JUCE 8.0.12対応)
//
// ライフサイクル、リソース管理、状態I/O, getters
//============================================================================
#include "EQProcessor.h"
#include <cmath>
#include <cstring>
#include <regex>
#include "core/EpochDomain.h"
#include "core/RCUReader.h"
#include "audioengine/ISRRuntimePublicationCoordinator.h"

#include "audioengine/AtomicAccess.h"

//============================================================================
// Destruction handlers for EBR (Epoch-Based Reclamation)
// L5: epoch-only 削除。RefCountedDeferred の二重ライフタイムモデルを廃止。
//============================================================================
namespace
{
void deleteEQStatePtr(void* p) noexcept { delete static_cast<EQProcessor::EQState*>(p); }
void deleteBandNodePtr(void* p) noexcept { delete static_cast<EQProcessor::BandNode*>(p); }
}

bool EQProcessor::enqueueDeferredDeleteWithFallback(void* ptr,
                                                    void (*deleter)(void*),
                                                    uint64_t epoch) noexcept
{
    if (ptr == nullptr || deleter == nullptr)
        return true;

    // Retire authority: route through coordinator if available
    // [Phase-B] coordinator は常時設定済み。Release でも安全な nullptr ガードを残す.
    // ★ Fallback 経路（direct EpochDomain::enqueueRetire）は完全削除。
    //   Authority bypass となるため。
    if (m_retireCoordinator == nullptr)
    {
        // Release build でも coordinator 不在時は drop で安全にフェイル.
        return false;
    }

    const uint64_t retireEpoch = (epoch != 0) ? epoch : m_epochDomain->currentEpoch();
    // ★ STG-11-D1 (Candidate B): stack-local router を member router に置換。
    //   旧 code の reinterpret_cast<ISRRetireRouter&>(m_epochDomain) は UB
    //   （ISRRetireRouter と EpochDomain は直接の継承関係になくレイアウトが異なる）。
    //   旧 stack-local router は Q/E/T を関数 return で失った。
    //   m_ownedRetireRouter は m_epochDomain に束縛され、EQProcessor と同命。
    //   retireEpoch / reclaim boundary は同一 private domain で評価される
    //   （engine の m_epochDomain は使用しない — epoch provenance 維持）。

    // [Bug2 Phase1] 初回試行: Coordinator 経由で Authority チェック + 初回 enqueue
    //   ★ STG-11-D1: m_retireCoordinator->enqueueRetire は内部で
    //   router.enqueueWithRetry を完全に委譲実行する
    //   （ISRRuntimePublicationCoordinator.cpp:160）。
    //   したがって Success / QueuePressure / TerminalReclaim は
    //   いずれも ownership transfer 成立であり、同一 ptr での再実行は
    //   二重所有（double-delete）になるため禁止。false を返すのは
    //   Shutdown（caller が ownership 保持）と QueueFull（未格納）のみ。
    auto result = m_retireCoordinator->enqueueRetire(
        convo::isr::RetireAuthority::Granted,
        m_ownedRetireRouter,
        ptr, deleter, retireEpoch);
    if (result == convo::isr::RetireEnqueueResult::Success
        || result == convo::isr::RetireEnqueueResult::QueuePressure
        || result == convo::isr::RetireEnqueueResult::TerminalReclaim)
        return true;
    if (result == convo::isr::RetireEnqueueResult::Shutdown)
        return false;

    // QueueFull 時のみ: enqueueWithRetry で tryReclaim + 再試行を Router 内部で完結
    //   Coordinator の Authority チェックは初回で済んでいるため、直接 Router に委譲
    result = m_ownedRetireRouter.enqueueWithRetry(ptr, deleter, retireEpoch, DeletionEntryType::Generic);
    // ★ P-4: Success / QueuePressure / TerminalReclaim は全て ownership transfer 成立
    //   （D / Q / E / Terminal のいずれかが ptr を所有 — drop ではない）。
    //   false は Shutdown（caller が ownership 保持）のみ。
    return result == convo::isr::RetireEnqueueResult::Success
        || result == convo::isr::RetireEnqueueResult::QueuePressure
        || result == convo::isr::RetireEnqueueResult::TerminalReclaim;
}
// [P1-14] 保留中の advanceEpoch を一括実行.
// パラメータ変更毎の advanceEpoch を遅延させ、本関数で1回に集約する.
void EQProcessor::flushPendingEpochAdvance(PublishReason reason) noexcept
{

    if (convo::exchangeAtomic(m_epochAdvancePending, false, std::memory_order_acq_rel))
    {
        // ★ v6.6 2.3: publish の理由を per-entry 計測へ渡す（EQ ドメイン）。
        if (auto* perEntry = convo::isr::RetirePerEntryRecorder::instance())
        {
            auto mapped = convo::isr::PerEntryPublishReason::Explicit;
            switch (reason)
            {
                case PublishReason::Prepare:      mapped = convo::isr::PerEntryPublishReason::Prepare; break;
                case PublishReason::Release:      mapped = convo::isr::PerEntryPublishReason::Release; break;
                case PublishReason::TimerPending: mapped = convo::isr::PerEntryPublishReason::TimerPending; break;
                default:                          mapped = convo::isr::PerEntryPublishReason::Explicit; break;
            }
            convo::isr::RetirePerEntryRecorder::setPublishHint (
                mapped, convo::isr::PerEntryPublishSource::Unknown);
            (void) perEntry;
        }
        m_epochDomain->publishEpoch();
        convo::isr::RetirePerEntryRecorder::clearPublishHint();
        // ★ 段階①: publish 理由別カウント（診断のみ。挙動は従来どおり）
        countPublishReason(reason);
        // ★ STG-11-D1: 定期的 reclaim driver（NonRT 専用）。
        //   呼出し元は releaseResources / prepareToPlay（いずれも NonRT）のみ。
        //   epoch 前進後に member router の D + Q + E + T を epoch-gated drain する。
        //   新規 timer / thread / authority は追加しない。RT からは呼ばない。
        m_ownedRetireRouter.tryReclaim();
    }
}

// ★ 段階① (2026-11-11, Owner 承認): EQ ドメイン reclaim ドライバ
//   呼出し元: AudioEngine::timerCallback（100 ms・Message Thread・Non-RT）
//   不変条件:
//     1) epoch を前進させるのは m_epochAdvancePending が true のときだけ
//        （滞留しているという理由だけでは前進させない）
//     2) pending が false でも滞留があれば reclaim のみ実行する
//     3) 滞留判定は lock-free API のみ（mutex を取る residentCount 系は使わない）
//     4) Message Thread 以外から呼ばれたら何もせず拒否する（fail-safe）
void EQProcessor::driveRetireReclaimNonRt() noexcept
{
    auto* messageManager = juce::MessageManager::getInstanceWithoutCreating();
    const bool onMessageThread = (messageManager != nullptr)
                                 && messageManager->isThisTheMessageThread();
    jassert(onMessageThread);          // Owner 条件: Message Thread 固有の assertion
    if (! onMessageThread)
    {
        convo::fetchAddAtomic(m_driverOffThreadRejects, std::uint32_t{1}, std::memory_order_relaxed);
        return;
    }

    driveRetireReclaimCore();
}

// ★ Phase 3A (P0-A): CoordinatorLoop 専用の Non-RT 入口。
//   Message Thread 契約（jassert / m_driverOffThreadRejects）は既存入口に閉じ込めたまま、
//   同じ core を呼ぶ。m_epochAdvancePending / reclaim の安全性条件は core と完全に同一。
void EQProcessor::driveRetireReclaimFromCoordinatorNonRt() noexcept
{
    driveRetireReclaimCore();
}

void EQProcessor::driveRetireReclaimCore() noexcept
{
    // (1) pending あり: epoch 前進 + reclaim（publish 理由 = timerPending）
    if (convo::exchangeAtomic(m_epochAdvancePending, false, std::memory_order_acq_rel))
    {
        if (convo::isr::RetirePerEntryRecorder::instance() != nullptr)
            convo::isr::RetirePerEntryRecorder::setPublishHint (
                convo::isr::PerEntryPublishReason::TimerPending,
                convo::isr::PerEntryPublishSource::Unknown);
        m_epochDomain->publishEpoch();
        convo::isr::RetirePerEntryRecorder::clearPublishHint();
        countPublishReason(PublishReason::TimerPending);
        m_ownedRetireRouter.tryReclaim();
        return;
    }

    // (2) pending なし・滞留あり: reclaim のみ（epoch は前進させない）
    //     判定は D キュー（pendingRetireCount）と Q+E+T（residentCountAtomic）の
    //     atomic 合算のみで、mutex を取らない。
    if (m_ownedRetireRouter.pendingRetireCount() > 0
        || m_ownedRetireRouter.residentCountAtomic() > 0)
    {
        convo::fetchAddAtomic(m_reclaimOnlyRuns, std::uint32_t{1}, std::memory_order_relaxed);
        m_ownedRetireRouter.tryReclaim();
        return;
    }

    // (3) pending なし・滞留なし: 何もしない（不要な reclaim を起こさない）
    convo::fetchAddAtomic(m_driverIdleTicks, std::uint32_t{1}, std::memory_order_relaxed);
}

void EQProcessor::countPublishReason(PublishReason reason) noexcept
{
    switch (reason)
    {
        case PublishReason::TimerPending:
            convo::fetchAddAtomic(m_publishTimerPendingCount, std::uint32_t{1}, std::memory_order_relaxed);
            break;
        case PublishReason::Prepare:
            convo::fetchAddAtomic(m_publishPrepareCount, std::uint32_t{1}, std::memory_order_relaxed);
            break;
        case PublishReason::Release:
            convo::fetchAddAtomic(m_publishReleaseCount, std::uint32_t{1}, std::memory_order_relaxed);
            break;
        case PublishReason::Explicit:
        default:
            // ★ 明示的な直接呼出し（上記以外）。既存区分へ暗黙に加算しない。
            convo::fetchAddAtomic(m_publishExplicitCount, std::uint32_t{1}, std::memory_order_relaxed);
            break;
    }
}

EQProcessor::RetireDriverStats EQProcessor::retireDriverStats() const noexcept
{
    RetireDriverStats s;
    s.publishTimerPending = convo::consumeAtomic(m_publishTimerPendingCount, std::memory_order_acquire);
    s.publishPrepare      = convo::consumeAtomic(m_publishPrepareCount, std::memory_order_acquire);
    s.publishRelease      = convo::consumeAtomic(m_publishReleaseCount, std::memory_order_acquire);
    s.publishExplicit     = convo::consumeAtomic(m_publishExplicitCount, std::memory_order_acquire);
    s.reclaimOnlyRuns     = convo::consumeAtomic(m_reclaimOnlyRuns, std::memory_order_acquire);
    s.idleTicks           = convo::consumeAtomic(m_driverIdleTicks, std::memory_order_acquire);
    s.offThreadRejects    = convo::consumeAtomic(m_driverOffThreadRejects, std::memory_order_acquire);
    s.currentEpoch        = m_epochDomain->currentEpoch();
    s.pendingRetire       = m_ownedRetireRouter.pendingRetireCount();
    s.resident            = m_ownedRetireRouter.residentCountAtomic();
    return s;
}
// ★ [work85 T7] Shutdown 専用: Epoch 経由せず即時解放
//   Runtime 停止シーケンス完了後（Audio Thread 停止 + Coordinator 停止）にのみ使用すること。
//   本質条件は「Audio停止かつCoordinator停止」であり、通常時の retireEQStateDeferred とは
//   経路を完全に分離している。
void EQProcessor::retireImmediateDuringShutdown(EQState* state) noexcept
{
    if (state == nullptr)
        return;
    // ★ 命名で Shutdown 限定を明示。jassert(!isAudioThread()) 等は呼出元で保証すること。
    delete state;
}

void EQProcessor::retireImmediateDuringShutdown(BandNode* node) noexcept
{
    if (node == nullptr)
        return;
    delete node;
}

// [work37 Phase 1.4] bool 返しに変更。全呼び出し元で (void) キャストして既存動作を維持。
bool EQProcessor::retireEQStateDeferred(EQState* state) noexcept
{
    if (state == nullptr)
        return true;

    const uint64_t epoch = m_epochDomain->currentEpoch();
    return enqueueDeferredDeleteWithFallback(state, deleteEQStatePtr, epoch);
}

bool EQProcessor::retireBandNodeDeferred(BandNode* node) noexcept
{
    if (node == nullptr)
        return true;

    const uint64_t epoch = m_epochDomain->currentEpoch();
    return enqueueDeferredDeleteWithFallback(node, deleteBandNodePtr, epoch);
}

//============================================================================
// コンストラクタ
//============================================================================
EQProcessor::EQProcessor()
{
    juce::Logger::writeToLog("[EQ_CTOR] enter");
    // MSVC では std::atomic<uintptr_t> の default 初期化子 (= default) は
    // トリビアル型の場合はゼロ初期化しないため、aligned_malloc 経由で
    // DSPCore が構築されると bandNodeBits に未初期化ゴミが残る。
    // 明示的に全エントリをゼロクリアする。
    for (auto& b : bandNodeBits)
        convo::publishAtomic(b, static_cast<std::uintptr_t>(0), std::memory_order_relaxed);
    juce::Logger::writeToLog("[EQ_CTOR] bandNodeBits zeroed, calling resetToDefaults");

    // 初期係数ノードの作成
    resetToDefaults();
    juce::Logger::writeToLog("[EQ_CTOR] exit");
}

//============================================================================
// デストラクタ
//============================================================================
EQProcessor::~EQProcessor()
{
    juce::Logger::writeToLog("[DIAG EQProcessor] ~EQProcessor: enter");
    if (auto* oldState = exchangeCurrentState(nullptr, std::memory_order_acq_rel)) // acq_rel: acquire で先行 exchangeCurrentState/publishCurrentState と HB; release で後続観測者と HB
        if (!retireEQStateDeferred(oldState))
            convo::fetchAddAtomic(m_retireDropCount, uint64_t{1}, std::memory_order_relaxed);

    for (auto& nodeBits : bandNodeBits) {
        const auto bits = convo::exchangeAtomic(nodeBits, static_cast<std::uintptr_t>(0), std::memory_order_release); // release: デストラクタ後の観測者に対して null 書き込みを公知。acquire 不要 — デストラクタは排他的所有権を持つ
        if (auto* n = fromBandNodeBits(bits)) {
            if (!retireBandNodeDeferred(n))
                convo::fetchAddAtomic(m_retireDropCount, uint64_t{1}, std::memory_order_relaxed);
        }
    }

    for (auto& node : activeBandNodes) {
        node = nullptr;
    }

    // ★ STG-11-D1: member router の Q/E/T を破棄前に drain する。
    //   tryReclaim() は epoch-gated（安全到達分のみ解放）。
    //   drainAllQuarantineStore() は epoch-agnostic 強制だが、破棄前提は既存の
    //   m_epochDomain->drainAll() と同一（publication pipeline が engine-epoch-gated に
    //   DSPCore を破棄するため audio quiescence 成立 — BlockDouble.cpp:151 の
    //   engine-domain read 区間が audio block 全体を覆う）。
    //   premature delete（epoch safety 無視の新規導入）は行っていない。
    m_ownedRetireRouter.tryReclaim();
    m_ownedRetireRouter.drainAllQuarantineStore();

    // 退役キューを強制 drain して可能な限り回収する。
    m_epochDomain->tryReclaim();
    m_epochDomain->drainAll();
    m_epochDomain->tryReclaim();

    releaseResources();
    juce::Logger::writeToLog("[DIAG EQProcessor] ~EQProcessor: exit");
}

//============================================================================
// リソース解放 (Message Thread)
//============================================================================
void EQProcessor::releaseResources()
{
    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: before scratchBuffer.reset");
    scratchBuffer.reset();
    scratchCapacity = 0;
    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: after scratchBuffer.reset");

    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: before dryBypassBuffer.reset");
    dryBypassBuffer.reset();
    dryBypassCapacity = 0;
    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: after dryBypassBuffer.reset");

    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: before parallelInputBuffer.reset");
    parallelInputBuffer.reset();
    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: after parallelInputBuffer.reset");

    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: before parallelWorkBuffer.reset");
    parallelWorkBuffer.reset();
    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: after parallelWorkBuffer.reset");

    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: before parallelAccumBuffer.reset");
    parallelAccumBuffer.reset();
    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: after parallelAccumBuffer.reset");

    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: before structureOldOutBuffer.reset");
    structureOldOutBuffer.reset();
    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: after structureOldOutBuffer.reset");

    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: before structureNewOutBuffer.reset");
    structureNewOutBuffer.reset();
    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: after structureNewOutBuffer.reset");

    parallelBufferCapacity = 0;
    structureXfadeBufferCapacity = 0;
    // [P1-14] 保留中の advanceEpoch を一括実行
    // ★ 段階① v2: publish 理由を引数で明示（releaseResources 経由）
    flushPendingEpochAdvance(PublishReason::Release);
    juce::Logger::writeToLog("[DIAG EQProcessor] releaseResources: end");
}

//============================================================================
// デフォルト値リセット
//============================================================================
void EQProcessor::resetToDefaults()
{
    auto newState = new EQState();

    for (int i = 0; i < NUM_BANDS; ++i)
    {
        newState->bands[i].frequency = DEFAULT_FREQS[i];
        newState->bands[i].gain = 0.0f;
        newState->bands[i].q = DEFAULT_Q;
        newState->bands[i].enabled = true;
        newState->bandChannelModes[i] = EQChannelMode::Stereo;
    }

    // バンドタイプ初期化
    newState->bandTypes[0] = EQBandType::LowShelf;
    for (int i = 1; i < 19; ++i)
        newState->bandTypes[i] = EQBandType::Peaking;
    newState->bandTypes[19] = EQBandType::HighShelf;

    storeTotalGainDb(0.0f);
    convo::publishAtomic(agcEnabled, false, std::memory_order_release);             // release: getAGCEnabled acquire と HB
    convo::publishAtomic(nonlinearSaturation, 0.2f, std::memory_order_release);     // release: getNonlinearSaturation acquire と HB
    convo::publishAtomic(requestedStructure, FilterStructure::Serial, std::memory_order_release); // release: getFilterStructure acquire と HB
    convo::publishAtomic(activeStructure, FilterStructure::Serial, std::memory_order_release);    // release: prepareToPlay の acquire と HB
    newState->agcEnabled = false;
    newState->nonlinearSaturation = 0.2f;
    newState->filterStructure = 0;

    auto oldState = exchangeCurrentState(newState, std::memory_order_acq_rel); // acq_rel: acquire で先行 load と HB; release で後続 loadCurrentState acquire と HB

    if (oldState) {
        if (!retireEQStateDeferred(oldState))            convo::fetchAddAtomic(m_retireDropCount, uint64_t{1}, std::memory_order_relaxed);
    }
    convo::publishAtomic(m_epochAdvancePending, true, std::memory_order_release); // [P1-14] deferred

    // ★ work89 R-4 (D-2): AGC atomic publish 削除 — requestAgcReset()（:256 相当）の
    //   serial 前進により Audio Thread が rtAgc*Shadow を初期化する（唯一の実効経路・
    //   DESIGN_R4_D2D3 §1.5 修正 A: constructor/UI Reset/loadPreset の 3 経路すべて同一）。

    // 全バンドの係数を更新
    for (int i = 0; i < NUM_BANDS; ++i)
        updateBandNode(i);

    // 全状態のリセットを予約
    requestAllBandReset();
    requestAgcReset();

    sendChangeMessage();
}

//============================================================================
// フィルタ状態リセット (Audio Thread)
//============================================================================
void EQProcessor::reset()
{
    // フィルタ状態をリセット (memsetで高速化)
    std::memset(filterState.data(), 0, sizeof(filterState));

    // ★ work89 R-4 (D-2): AGC atomic publish 削除 — 下記の fetchAdd(agcResetSerial) が
    //   serial を前進させるため、Audio Thread の検知自己更新で shadow は初期化される
    //   （P-D2-1: 活性 Read 0 件 / DESIGN_R4_D2D3 §1.1・§1.6）。

    // A-closure (reader safety): reader slot held across the load + dereference.
    const auto readGuard = acquireReadGuardById(resetReadTagId_);
    if (readGuard.active())
    {
        auto state = loadCurrentState(std::memory_order_acquire); // acquire: exchangeCurrentState/publishCurrentState の release/acq_rel と HB
        if (state)
        {
            smoothTotalGain.setCurrentAndTargetValue(juce::Decibels::decibelsToGain<double>(static_cast<double>(state->totalGainDb)));
            storeTotalGainDb(state->totalGainDb);
        }
    }

    // ★ work92 B-7b: bandResetPacked を CAS（serial 前進 + mask=0）で統一。
    //   旧 publishAtomic(0) は serial を 0 に巻き戻し、並行 requestBandReset() が
    //   累積した mask+serial を clobber していた（G5 新発見の pre-existing 競合）。
    //   consumer（Processing.cpp:595-601）は serial 進行検知 → fetch_or(mask=0)=no-op
    //   acknowledge で吸収するため無変更で可。
    //   [work89 R-3a] 本 CAS は並行 requestBandReset() の mask を clobber し得るが、
    //   **現行の mask 消費意味が filterState の band reset に限定される限り**、本関数の
    //   filterState 全体 memset によりその効果は subsume される
    //   （REMEDIATION_PLAN_R123_20260910 §1.5 P-A1〜P-A5）。本関数は現行直接呼出し 0 の
    //   休眠コードであり発火は Audio Thread 停止中に限定。mask に filterState リセット
    //   以外の意味を追加する変更時は本証明を再実施すること（§1.8）。
    {
        std::uint64_t packed = convo::consumeAtomic(bandResetPacked, std::memory_order_acquire);
        for (;;)
        {
            const auto serial = static_cast<std::uint32_t>(bandResetSerialFromPacked(packed) + 1u);
            const std::uint64_t desired = makeBandResetPacked(serial, 0u);
            if (convo::compareExchangeAtomic(bandResetPacked, packed, desired,
                                             std::memory_order_acq_rel,  // 成功: acq_rel — 前回 CAS acquire と HB / Processing.cpp acquire と HB
                                             std::memory_order_acquire)) // 失敗: acquire — 最新 packed を再観測して retry
                break;
        }
    }
    convo::fetchAddAtomic(agcResetSerial, static_cast<std::uint64_t>(1), std::memory_order_acq_rel); // increment (not set to 0): so RT agcResetSerialNow != rtSeenAgcResetSerial triggers AGC reset (BUG-065)
    // ★ work92 B-7a (BUG-065 解消): rt シャドウの Non-RT 直接書込を削除。
    //   rtDeferredBandResetMask / rtSeenBandResetSerial / rtSeenAgcResetSerial は
    //   Audio Thread 専有。serial は先行 fetchAddAtomic で前進済みのため、
    //   Audio Thread 側の serial != rtSeen 検知が shadow を自己更新する。

    const bool requestedBypass = convo::consumeAtomic(bypassRequested, std::memory_order_acquire); // acquire: setBypass の publishAtomic release と HB
    convo::publishAtomic(bypassed, requestedBypass, std::memory_order_release);                    // release: Processing.cpp の bypassed acquire と HB
    bypassFadeGain.setCurrentAndTargetValue(requestedBypass ? 0.0 : 1.0);
}

//============================================================================
// プリセット読み込み (simplified)
//============================================================================
void EQProcessor::loadPreset(int /*index*/)
{
    resetToDefaults();
    sendChangeMessage();
}

bool EQProcessor::loadFromTextFile(const juce::File& file)
{
    if (!file.existsAsFile())
        return false;

    for (int i = 0; i < NUM_BANDS; ++i)
    {
        setBandEnabled(i, false);
        setBandChannelMode(i, EQChannelMode::Stereo);
        setBandGain(i, 0.0f);
    }

    juce::StringArray lines;
    file.readLines(lines);

    int currentFilterIndex = 0;
    bool maxBandsWarningShown = false;
    EQChannelMode currentChannelMode = EQChannelMode::Stereo;

    for (auto line : lines)
    {
        line = line.upToFirstOccurrenceOf("#", false, false);
        line = line.upToFirstOccurrenceOf(";", false, false);
        line = line.trim();

        if (line.isEmpty())
            continue;

        std::regex tokenRegex(R"(\S+)");
        auto stdLine = line.toStdString();
        auto tokensBegin = std::sregex_iterator(stdLine.begin(), stdLine.end(), tokenRegex);
        auto tokensEnd = std::sregex_iterator();

        juce::StringArray tokens;
        for (auto i = tokensBegin; i != tokensEnd; ++i)
            tokens.add(i->str());

        if (tokens.isEmpty()) continue;

        if (tokens[0].startsWithIgnoreCase("Preamp"))
        {
            for (int i = 1; i < tokens.size(); ++i)
            {
                if (tokens[i].containsAnyOf("0123456789-."))
                {
                    const float val = tokens[i].getFloatValue();
                    setTotalGain(val);
                    break;
                }
            }
        }
        else if (tokens[0].startsWithIgnoreCase("Channel"))
        {
            bool hasL = false;
            bool hasR = false;

            for (const auto& token : tokens)
            {
                juce::String t = token;
                if (t.startsWithIgnoreCase("Channel"))
                    t = t.substring(7);

                t = t.removeCharacters(":,");

                if (t.equalsIgnoreCase("L") || t.equalsIgnoreCase("Left"))
                    hasL = true;
                else if (t.equalsIgnoreCase("R") || t.equalsIgnoreCase("Right"))
                    hasR = true;
            }

            if (hasL && hasR)      currentChannelMode = EQChannelMode::Stereo;
            else if (hasL)         currentChannelMode = EQChannelMode::Left;
            else if (hasR)         currentChannelMode = EQChannelMode::Right;
            else                   currentChannelMode = EQChannelMode::Stereo;
        }
        else if (tokens[0].startsWithIgnoreCase("Filter"))
        {
            if (currentFilterIndex >= NUM_BANDS)
            {
                if (!maxBandsWarningShown)
                {
                    maxBandsWarningShown = true;
                    const auto showMaxBandsWarning = [] {
                        juce::NativeMessageBox::showAsync(
                            juce::MessageBoxOptions()
                                .withIconType(juce::MessageBoxIconType::WarningIcon)
                                .withTitle("Load Preset Warning")
                                .withMessage("The preset contains more bands than supported (Max 20). Extra bands were ignored.")
                                .withButton("OK"),
                            nullptr);
                    };

                    const bool queued = juce::MessageManager::callAsync(showMaxBandsWarning);
                    if (!queued)
                    {
                        juce::MessageManagerLock mmLock;
                        if (mmLock.lockWasGained())
                            showMaxBandsWarning();
                    }
                }
                DBG("Skipping extra band: " + line);
                continue;
            }

            bool enabled = true;
            bool typeFound = false;
            float freq = 0.0f;
            float gain = 0.0f;
            float q = DEFAULT_Q;
            bool qFound = false;

            for (int i = 1; i < tokens.size(); ++i)
            {
                const juce::String& t = tokens[i];

                if (t.equalsIgnoreCase("ON")) {
                    enabled = true;
                    continue;
                }
                if (t.equalsIgnoreCase("OFF")) {
                    enabled = false;
                    continue;
                }

                if (!typeFound)
                {
                    if (t.equalsIgnoreCase("LSC") || t.equalsIgnoreCase("LowShelf")) {
                        setBandType(currentFilterIndex, EQBandType::LowShelf);
                        typeFound = true;
                        continue;
                    }
                    if (t.equalsIgnoreCase("PK") || t.equalsIgnoreCase("Peaking")) {
                        setBandType(currentFilterIndex, EQBandType::Peaking);
                        typeFound = true;
                        continue;
                    }
                    if (t.equalsIgnoreCase("HSC") || t.equalsIgnoreCase("HighShelf")) {
                        setBandType(currentFilterIndex, EQBandType::HighShelf);
                        typeFound = true;
                        continue;
                    }
                    if (t.equalsIgnoreCase("LP") || t.equalsIgnoreCase("LowPass")) {
                        setBandType(currentFilterIndex, EQBandType::LowPass);
                        typeFound = true;
                        continue;
                    }
                    if (t.equalsIgnoreCase("HP") || t.equalsIgnoreCase("HighPass")) {
                        setBandType(currentFilterIndex, EQBandType::HighPass);
                        typeFound = true;
                        continue;
                    }
                }

                if (i + 1 < tokens.size())
                {
                    if (t.equalsIgnoreCase("Fc")) {
                        freq = tokens[i + 1].getFloatValue();
                    }
                    else if (t.equalsIgnoreCase("Gain")) {
                        gain = tokens[i + 1].getFloatValue();
                    }
                    else if (t.equalsIgnoreCase("Q")) {
                        q = tokens[i + 1].getFloatValue();
                        qFound = true;
                    }
                }
            }

            if (!typeFound)
                setBandType(currentFilterIndex, EQBandType::Peaking);

            setBandEnabled(currentFilterIndex, enabled);

            if (freq > 0.0f)
                setBandFrequency(currentFilterIndex, freq);

            setBandGain(currentFilterIndex, gain);

            if (qFound && q > 0.0f)
                setBandQ(currentFilterIndex, q);
            else
                setBandQ(currentFilterIndex, DEFAULT_Q);

            setBandChannelMode(currentFilterIndex, currentChannelMode);
            currentFilterIndex++;
        }
    }

    requestAllBandReset();
    sendChangeMessage();
    return true;
}

//============================================================================
// 状態取得
//============================================================================
juce::ValueTree EQProcessor::getState() const
{
    // A-closure (reader safety): hold an EBR reader slot BEFORE loading the published
    // state, so a concurrent unlink+retire+reclaim cannot free it mid-read.
    const auto readGuard = acquireReadGuardById(getStateReadTagId_);
    if (! readGuard.active())
        return juce::ValueTree ("EQ");   // fail-closed: no protection -> no dereference

    auto state = loadCurrentState(std::memory_order_acquire); // acquire: publishCurrentState/exchangeCurrentState の release/acq_rel と HB
    if (state == nullptr) return juce::ValueTree("EQ");

    juce::ValueTree v ("EQ");
    v.setProperty ("totalGain", state->totalGainDb, nullptr);
    v.setProperty("agcEnabled", convo::consumeAtomic(agcEnabled, std::memory_order_acquire), nullptr);                    // acquire: setAGCEnabled の publishAtomic release と HB
    v.setProperty("nonlinearSaturation", convo::consumeAtomic(nonlinearSaturation, std::memory_order_acquire), nullptr);  // acquire: setNonlinearSaturation の publishAtomic release と HB
    v.setProperty("filterStructure",
                  static_cast<int>(convo::consumeAtomic(requestedStructure, std::memory_order_acquire)), // acquire: setFilterStructure の publishAtomic release と HB
                  nullptr);

    for (int i = 0; i < NUM_BANDS; ++i)
    {
        juce::ValueTree band ("Band");
        band.setProperty ("index", i, nullptr);
        band.setProperty ("enabled", state->bands[i].enabled, nullptr);
        band.setProperty ("freq", state->bands[i].frequency, nullptr);
        band.setProperty ("gain", state->bands[i].gain, nullptr);
        band.setProperty ("q", state->bands[i].q, nullptr);
        band.setProperty ("type", (int)state->bandTypes[i], nullptr);
        band.setProperty ("channel", (int)state->bandChannelModes[i], nullptr);
        v.addChild (band, -1, nullptr);
    }
    return v;
}

//============================================================================
// 状態設定
//============================================================================
void EQProcessor::setState (const juce::ValueTree& v)
{
    if (v.hasProperty ("totalGain")) setTotalGain (v.getProperty ("totalGain"));
    setAGCEnabled(v.getProperty("agcEnabled", false));
    if (v.hasProperty("nonlinearSaturation"))
        setNonlinearSaturation(static_cast<float>(v.getProperty("nonlinearSaturation")));
    if (v.hasProperty("filterStructure"))
        setFilterStructure(static_cast<FilterStructure>(static_cast<int>(v.getProperty("filterStructure"))));

    for (const auto& band : v)
    {
        if (band.hasType ("Band") && band.hasProperty ("index"))
        {
            int i = band.getProperty ("index");
            if (i >= 0 && i < NUM_BANDS)
            {
                if (band.hasProperty ("enabled")) setBandEnabled (i, band.getProperty ("enabled"));
                if (band.hasProperty ("freq"))    setBandFrequency (i, band.getProperty ("freq"));
                if (band.hasProperty ("gain"))    setBandGain (i, band.getProperty ("gain"));
                if (band.hasProperty ("q"))       setBandQ (i, band.getProperty ("q"));
                if (band.hasProperty ("type"))    setBandType (i, (EQBandType)(int)band.getProperty ("type"));
                if (band.hasProperty ("channel")) setBandChannelMode (i, (EQChannelMode)(int)band.getProperty ("channel"));
            }
        }
    }

    // 状態ロード時は全リセット
    requestAllBandReset();
    requestAgcReset();
    convo::publishAtomic(activeStructure,
                         convo::consumeAtomic(requestedStructure, std::memory_order_acquire), // acquire: setFilterStructure の release と HB
                         std::memory_order_release); // release: prepareToPlay/Processing の activeStructure acquire と HB

    sendChangeMessage();
}

//============================================================================
// メモリ事前確保 & 係数再計算
//============================================================================
void EQProcessor::prepareToPlay(double sampleRate, int newMaxInternalBlockSize)
{
    juce::Logger::writeToLog("[EQ_PREPARE] enter: sr=" + juce::String(sampleRate) + " block=" + juce::String(newMaxInternalBlockSize));

    const bool rateChanged = (std::abs(convo::consumeAtomic(currentSampleRate, std::memory_order_acquire) - sampleRate) > 1e-6); // acquire: setSampleRate の publishAtomic release と HB
    juce::Logger::writeToLog("[EQ_PREPARE] rateChanged=" + juce::String(static_cast<int>(rateChanged)));
    if (rateChanged)
        convo::publishAtomic(currentSampleRate, sampleRate, std::memory_order_release); // release: 次回 prepareToPlay/setSampleRate の acquire と HB

    const int requiredSize = newMaxInternalBlockSize;
    this->maxInternalBlockSize = requiredSize;

    const int required = juce::nextPowerOfTwo(requiredSize) * 8;
    juce::Logger::writeToLog("[EQ_PREPARE] scratch: required=" + juce::String(required) + " capacity=" + juce::String(scratchCapacity));
    if (scratchCapacity < required)
    {
        scratchBuffer = convo::makeAlignedArray<double>(static_cast<size_t>(required));
        scratchCapacity = required;
        juce::FloatVectorOperations::clear(scratchBuffer.get(), required);
        juce::Logger::writeToLog("[EQ_PREPARE] scratch allocated");
    }

    const int channelRequired = juce::nextPowerOfTwo(requiredSize) * MAX_CHANNELS;
    juce::Logger::writeToLog("[EQ_PREPARE] channel: required=" + juce::String(channelRequired) + " dryCap=" + juce::String(dryBypassCapacity));
    if (dryBypassCapacity < channelRequired)
    {
        dryBypassBuffer = convo::makeAlignedArray<double>(static_cast<size_t>(channelRequired));
        dryBypassCapacity = channelRequired;
        juce::FloatVectorOperations::clear(dryBypassBuffer.get(), channelRequired);
        juce::Logger::writeToLog("[EQ_PREPARE] dryBypass allocated");
    }

    if (parallelBufferCapacity < channelRequired)
    {
        parallelInputBuffer = convo::makeAlignedArray<double>(static_cast<size_t>(channelRequired));
        parallelWorkBuffer = convo::makeAlignedArray<double>(static_cast<size_t>(channelRequired));
        parallelAccumBuffer = convo::makeAlignedArray<double>(static_cast<size_t>(channelRequired));
        parallelBufferCapacity = channelRequired;
        juce::FloatVectorOperations::clear(parallelInputBuffer.get(), channelRequired);
        juce::FloatVectorOperations::clear(parallelWorkBuffer.get(), channelRequired);
        juce::FloatVectorOperations::clear(parallelAccumBuffer.get(), channelRequired);
        juce::Logger::writeToLog("[EQ_PREPARE] parallel buffers allocated");
    }

    if (structureXfadeBufferCapacity < channelRequired)
    {
        structureOldOutBuffer = convo::makeAlignedArray<double>(static_cast<size_t>(channelRequired));
        structureNewOutBuffer = convo::makeAlignedArray<double>(static_cast<size_t>(channelRequired));
        structureXfadeBufferCapacity = channelRequired;
        juce::FloatVectorOperations::clear(structureOldOutBuffer.get(), channelRequired);
        juce::FloatVectorOperations::clear(structureNewOutBuffer.get(), channelRequired);
        juce::Logger::writeToLog("[EQ_PREPARE] xfade buffers allocated");
    }

    // M/S処理用スクラッチバッファ
    const int requiredMS = newMaxInternalBlockSize * 4;
    if (requiredMS > msWorkCapacity || !msWorkBuffer)
    {
        msWorkBuffer = convo::makeAlignedArray<double>(static_cast<size_t>(requiredMS));
        msWorkCapacity = requiredMS;
        if (msWorkBuffer)
            juce::FloatVectorOperations::clear(msWorkBuffer.get(), requiredMS);
        juce::Logger::writeToLog("[EQ_PREPARE] msWorkBuffer allocated: " + juce::String(requiredMS));
    }

    if (newMaxInternalBlockSize > 0 && agcCoeffTableCapacity < (newMaxInternalBlockSize + 1))
    {
        agcAttackCoeffTable = convo::makeAlignedArray<double>(static_cast<size_t>(newMaxInternalBlockSize + 1));
        agcReleaseCoeffTable = convo::makeAlignedArray<double>(static_cast<size_t>(newMaxInternalBlockSize + 1));
        agcSmoothCoeffTable = convo::makeAlignedArray<double>(static_cast<size_t>(newMaxInternalBlockSize + 1));
        juce::Logger::writeToLog("[EQ_PREPARE] agc tables allocated");

        if (agcAttackCoeffTable && agcReleaseCoeffTable && agcSmoothCoeffTable)
            agcCoeffTableCapacity = newMaxInternalBlockSize + 1;
        else
            agcCoeffTableCapacity = 0;
    }

    // A-closure (reader safety): the reader slot covers every state dereference below
    // (state->totalGainDb and createBandNode(i, *loopState)).
    // ★ Phase 3A′: この scope は flush の手前で閉じる。prepare 中に enqueue した retire を
    //   同じ prepare の publish で safe-below にするには、publish が reader 保護の外で
    //   行われる必要がある（保護中に publish すると minReaderEpoch が旧 epoch のままで、
    //   解放後も誰も再走査しないため 42〜96 ms 残る）。
    {
        const auto readGuard = acquireReadGuardById(prepareReadTagId_);

        auto state = loadCurrentState(std::memory_order_acquire); // acquire: exchangeCurrentState/publishCurrentState の release/acq_rel と HB

        smoothTotalGain.reset(sampleRate, SMOOTHING_TIME_SEC);
        bypassFadeGain.reset(sampleRate, BYPASS_FADE_TIME_SEC);

        if (readGuard.active() && state)
        {
            storeTotalGainDb(state->totalGainDb);
            smoothTotalGain.setCurrentAndTargetValue(
                juce::Decibels::decibelsToGain<double>(static_cast<double>(state->totalGainDb)));
        }

        std::memset(filterState.data(), 0, sizeof(filterState));

        const double sr = sampleRate;
        convo::publishAtomic(agcAttackCoeff,  std::exp(-1.0 / (sr * AGC_ATTACK_TIME_SEC)),  std::memory_order_release); // release: Processing.cpp の agcAttackCoeff acquire と HB
        convo::publishAtomic(agcReleaseCoeff, std::exp(-1.0 / (sr * AGC_RELEASE_TIME_SEC)), std::memory_order_release); // release: Processing.cpp の agcReleaseCoeff acquire と HB
        convo::publishAtomic(agcSmoothCoeff,  std::exp(-1.0 / (sr * AGC_SMOOTH_TIME_SEC)),  std::memory_order_release); // release: Processing.cpp の agcSmoothCoeff acquire と HB

        if (agcCoeffTableCapacity > 0 && agcAttackCoeffTable && agcReleaseCoeffTable && agcSmoothCoeffTable)
        {
            for (int i = 0; i < agcCoeffTableCapacity; ++i)
            {
                const double n = static_cast<double>(i);
                agcAttackCoeffTable[i]  = 1.0 - std::exp(-n / (sr * AGC_ATTACK_TIME_SEC));
                agcReleaseCoeffTable[i] = 1.0 - std::exp(-n / (sr * AGC_RELEASE_TIME_SEC));
                agcSmoothCoeffTable[i]  = 1.0 - std::exp(-n / (sr * AGC_SMOOTH_TIME_SEC));
            }
        }

        // ★ work89 R-4 (D-2): AGC atomic publish 削除 — 下記の fetchAdd(agcResetSerial) が
        //   正常完了時に必ず serial を前進させるため（P-D2-2 ①）、Audio Thread 検知後の
        //   shadow 自己更新が初期化を担う（DESIGN_R4_D2D3 §1.6）。fetchAdd は削除禁止。

        // ★ work92 B-7b: reset() と同一の CAS 統一（serial 前進 + mask=0）。
        //   [work89 R-3b] 本 CAS は clobber し得る相手が構造的に存在しない: prepareToPlay の
        //   呼出経路は DSPCore::prepare()（RuntimeBuilder.cpp:425 fresh DSPCore 生成 →
        //   :430 prepare → :435 release 後に publish）に限定され、fresh instance の
        //   bandResetPacked に並行 writer は存在しない（REMEDIATION_PLAN_R123_20260910
        //   §1.6 P-B1〜P-B4）。live instance への再 prepare 経路は 0 件。
        {
            std::uint64_t packed = convo::consumeAtomic(bandResetPacked, std::memory_order_acquire);
            for (;;)
            {
                const auto serial = static_cast<std::uint32_t>(bandResetSerialFromPacked(packed) + 1u);
                const std::uint64_t desired = makeBandResetPacked(serial, 0u);
                if (convo::compareExchangeAtomic(bandResetPacked, packed, desired,
                                                 std::memory_order_acq_rel,  // 成功: acq_rel
                                                 std::memory_order_acquire)) // 失敗: acquire — 再観測 retry
                    break;
            }
        }
        convo::fetchAddAtomic(agcResetSerial, static_cast<std::uint64_t>(1), std::memory_order_acq_rel); // increment (not set to 0): so RT agcResetSerialNow != rtSeenAgcResetSerial triggers AGC reset (BUG-065)
        // ★ work92 B-7a: rt シャドウの Non-RT 直接書込を削除（reset() 側と同一契約）。
        convo::publishAtomic(activeStructure,
                             convo::consumeAtomic(requestedStructure, std::memory_order_acquire), // acquire: setFilterStructure の release と HB
                             std::memory_order_release); // release: Processing.cpp の activeStructure acquire と HB

        const bool requestedBypass = convo::consumeAtomic(bypassRequested, std::memory_order_acquire); // acquire: setBypass の publishAtomic release と HB
        convo::publishAtomic(bypassed, requestedBypass, std::memory_order_release);                    // release: Processing.cpp の bypassed acquire と HB
        bypassFadeGain.setCurrentAndTargetValue(requestedBypass ? 0.0 : 1.0);

        if (rateChanged && readGuard.active())
        {
            for (int i = 0; i < NUM_BANDS; ++i)
            {
                auto loopState = loadCurrentState(std::memory_order_acquire); // acquire: 直前の exchangeCurrentState acq_rel と HB
                if (loopState)
                {
                    auto newNode = createBandNode(i, *loopState);
                    auto oldNode = exchangeBandNode(i, newNode, std::memory_order_acq_rel); // acq_rel: acquire で先行 load と HB; release で後続 loadBandNode acquire と HB
                    if (oldNode) {
                        if (!retireBandNodeDeferred(oldNode))
                            convo::fetchAddAtomic(m_retireDropCount, uint64_t{1}, std::memory_order_relaxed);
                    }
                    activeBandNodes[i] = newNode;
                    // ★ Phase 3A′: prepare で旧 BandNode を retire したことを pending として
                    //   記録する。これが無いと、rate change の prepare で enqueue した entry は
                    //   pending=false のまま残り、flush が publish しないため回収されない。
                    convo::publishAtomic(m_epochAdvancePending, true, std::memory_order_release);
                }
            }
        }

    }   // readGuard scope end（publish は保護の外）

    // [P1-14] 保留中の advanceEpoch を一括実行
    // ★ 段階① v2: publish 理由を引数で明示（prepareToPlay 経由）
    flushPendingEpochAdvance(PublishReason::Prepare);

    sendChangeMessage();
}

//============================================================================
// Getters & helpers
//============================================================================
convo::EQParameters EQProcessor::EQState::toEQParameters() const
{
    convo::EQParameters params;
    for (int i = 0; i < EQProcessor::NUM_BANDS; ++i)
    {
        params.bands[i].frequency = bands[i].frequency;
        params.bands[i].gain = bands[i].gain;
        params.bands[i].q = bands[i].q;
        params.bands[i].enabled = bands[i].enabled;
        params.bands[i].type = static_cast<int>(bandTypes[i]);
        params.bands[i].channelMode = static_cast<int>(bandChannelModes[i]);
    }
    params.totalGainDb = totalGainDb;
    params.agcEnabled = agcEnabled;
    params.nonlinearSaturation = nonlinearSaturation;
    params.filterStructure = filterStructure;
    return params;
}

EQProcessor::EQState* EQProcessor::getEQState() const
{
    return loadCurrentState(std::memory_order_acquire); // acquire: exchangeCurrentState/publishCurrentState の release/acq_rel と HB
}

float EQProcessor::getTotalGain() const
{
    // A-closure (reader safety): reader slot held across load + dereference.
    const auto readGuard = acquireReadGuardById(getTotalGainReadTagId_);
    if (! readGuard.active()) return 0.0f;

    auto state = loadCurrentState(std::memory_order_acquire); // acquire: exchangeCurrentState/publishCurrentState の release/acq_rel と HB
    if (state == nullptr) return 0.0f;
    return state->totalGainDb;
}

EQBandType EQProcessor::getBandType(int band) const
{
    if (band < 0 || band >= NUM_BANDS) return EQBandType::Peaking;

    const auto readGuard = acquireReadGuardById(getBandTypeReadTagId_);
    if (! readGuard.active()) return EQBandType::Peaking;

    auto state = loadCurrentState(std::memory_order_acquire); // acquire: exchangeCurrentState/publishCurrentState の release/acq_rel と HB
    if (state == nullptr) return EQBandType::Peaking;
    return state->bandTypes[band];
}

EQChannelMode EQProcessor::getBandChannelMode(int band) const
{
    if (band < 0 || band >= NUM_BANDS) return EQChannelMode::Stereo;

    const auto readGuard = acquireReadGuardById(getBandChannelModeReadTagId_);
    if (! readGuard.active()) return EQChannelMode::Stereo;

    auto state = loadCurrentState(std::memory_order_acquire); // acquire: exchangeCurrentState/publishCurrentState の release/acq_rel と HB
    if (state == nullptr) return EQChannelMode::Stereo;
    return state->bandChannelModes[band];
}

void EQProcessor::cleanup()
{
    // EBR管理されているため、個別クリーンアップ不要
}

EQBandParams EQProcessor::getBandParams(int band) const
{
    if (band < 0 || band >= NUM_BANDS) return {};

    // A-closure (reader safety): reader slot held across load + dereference.
    const auto readGuard = acquireReadGuardById(getBandParamsReadTagId_);
    if (! readGuard.active()) return {};

    auto state = loadCurrentState(std::memory_order_acquire); // acquire: exchangeCurrentState/publishCurrentState の release/acq_rel と HB
    if (state == nullptr) return {};
    return state->bands[band];
}
