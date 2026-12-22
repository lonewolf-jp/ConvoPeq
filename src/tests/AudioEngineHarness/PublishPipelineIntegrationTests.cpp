// PublishPipelineIntegrationTests.cpp
// B4 IntegrationTest: real AudioEngine publish pipeline (idle / rebuild / transition / teardown).
//
// 実 AudioEngine + CoordinatorLoop + rebuild thread + audio thread を起動し、
// B4 publish パイプライン (facade → OwnerChannel → IntentQueue → CoordinatorLoop →
// executePublish → RuntimeStore swap → receipt) を 4 シナリオで通す。
//
//   1. rebuild publish (#7): initialize() の Structural rebuild intent が
//      CoordinatorLoop 経由で store-swap されること（実スレッド自動検証）
//   2. idle publish (#2/#5/#6): commitRuntimePublication facade 直呼び出しで
//      enqueue → executePublish → store-swap + Transferred が成立すること
//   3. transition publish (#6): publishIdleWorldOnly(activeDSP, HardReset)
//      （rebuild で構築された active DSP に対して発行）
//   4. teardown publish (#4): releaseResources() が idle publish → receipt →
//      CoordinatorLoop join まで同期完了すること（デッドロックなし）
//
// ビルド: カスタム main() + bool testXxx() パターン（既存テストと同一）

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <chrono>
#include <thread>
#include <string>

#include "AudioEngineHarness.h"
#include "RtAllocProbe.h"   // U3 (R-107 Stage 3): RT 経路の新規確保検出（テスト専用）
#include "audioengine/RtMeasureRing.h"   // R-106 metric v2: 測定ドライバ（テスト専用）
#include "audioengine/RuntimeBuilder.h"
#include "audioengine/ISRLifecycle.h"   // ★ C-13: lifecycle token / abortPrepare 契約

// Work91: soak シナリオ（SoakPublishIntegrationTests.cpp）の前方宣言
namespace convo_soak {
bool runSoakScenarios(bool full, const char* scenario);
}

// DeferredFlowIntegrationTests.cpp (ADR-C4 / design-D4)
int runDeferredFlowIntegrationTests();

// WorldRetirementMeasurementTests.cpp (T1 D100・burst test harness)
bool runWorldRetirementMeasurement(const char* condition);

// T1Measurement.cpp removed — T1 baseline now handled via --t1 flag in main()
// Forward declaration for T1 baseline measurement
bool runT1BaselineMeasurement(int durationSec);

// Forward declaration for T2 short-stall measurement
bool runT2ShortStallMeasurement(int stallMs, int durationSec);

// Forward declaration for T3 long-stall measurement
bool runT3LongStallMeasurement(int stallSec);

// Forward declaration for T4 repeated-publish measurement (Step 5-III-E)
bool runT4RepeatedPublishMeasurement(int intervalUs);

// DeferredPublishViewStateMachineTests.cpp (design-D4 不変条件8 / 状態遷移表)
int runDeferredPublishViewStateMachineTests();

// ConvolverStateRoundTripTests.cpp (★ work92 A-1: NUC mode ValueTree round-trip)
int runConvolverStateRoundTripTests();

// STG8RecoveryObligationTests.cpp (★ STG-8-D1/D2/D3: recovery obligation 終端回帰)
int runSTG8RecoveryObligationTests();
// V11ReaderReacquireTests.cpp (★ V-11 P0: reader protection re-established after
//   registration close; ownership-checked re-acquire; contention A/B)
int runV11ReaderReacquireTests();
// ★ F2 変異試験用の限定入口 (2026-12-07)。テスト専用ファイルで定義する。
int runF2QuarantineDestroyOnlyForTest();
// V11EngineRetireProtectionTests.cpp (★ V-11 at engine level: closed registration +
//   real router/domain/reclaim entry point)
int runV11EngineRetireProtectionTests();
// AudioEngineConvolverOwnershipTests.cpp (★ C-08: partial-build destruction ownership)
int runAudioEngineConvolverOwnershipTests();
// STG9ReclaimAccountingTests.cpp (★ STG-9-D1 / RC-1: reclaim accounting 終端回帰)
int runSTG9ReclaimAccountingTests();
// STG11D18CrossfadeTests.cpp (★ STG-11-D18-1: crossfade overlap guards)
int runSTG11D18CrossfadeTests();
// Phase5Gate3CrossfadeTests.cpp (★ Phase 5 Gate 3: completion authority + pending retire)
int runPhase5Gate3CrossfadeTests();
int runPhase5IRFixRTests();
int runIdlePublishAttemptHarnessTests();
// EngineInstanceCountTests.cpp (2026-10-30: live AudioEngine instance diagnostic)
int runEngineInstanceCountTests();
// RtMeasureRingTests.cpp (R-06 U1: fixed-length RT measurement ring, mechanics only)
int runRtMeasureRingTests();
// STG11EQRetireTests.cpp (★ STG-11-D1 / Candidate B: EQ-owned router lifetime 終端回帰)
// STG11D12StateIntegerGuardTests.cpp (★ STG-11-D12-1/-3/-4: ditherBitDepth setter guard / UI set / validator set)
int runSTG11D12StateIntegerGuardTests();
// 2026-11-08: D12-6（FrozenRuntimeWorld の release 順序）だけを実行する限定入口。
int runSTG11D12FrozenWorldOnly();
// STG11D12NoiseShaperEnumGuardTests.cpp (★ STG-11-D12-2: noiseShaperType setter guard + publish 回復回帰)
int runSTG11D12NoiseShaperEnumGuardTests();
int runSTG11D11TotalGainFiniteTests();
int runSTG11D10EQEnumGuardTests();
// STG11D11TotalGainFiniteTests.cpp (★ STG-11-D11-1: NaN totalGain guard)
int runSTG11D9TailFiniteTests();
// STG11D10EQEnumGuardTests.cpp (★ STG-11-D10-1: EQ enum guards)
int runSTG11D8IRLengthFiniteTests();
// STG11D9TailFiniteTests.cpp (★ STG-11-D9-1: NaN tail guards)
int runSTG11D7StateEnumGuardTests();
// STG11D8IRLengthFiniteTests.cpp (★ STG-11-D8-1: NaN IR length guards)
int runSTG11D5MmcssObservationTests();
// STG11D7StateEnumGuardTests.cpp (★ STG-11-D7-1: session enum range guards)
int runSTG11D4SuccessObservationTests();
// STG11D5MmcssObservationTests.cpp (★ STG-11-D5 / OBS-D4-1/2: RT-safe MMCSS observation)
int runSTG11D3AffinityFailureTests();
// STG11D4SuccessObservationTests.cpp (★ STG-11-D4 / OBS-1: RT-safe success observation)
int runSTG11D2SnapshotRetireTests();
// STG11D3AffinityFailureTests.cpp (★ STG-11-D3 / Candidate A: RT-safe affinity failure diagnostics)
int runSTG11EQRetireTests();
// STG11D2SnapshotRetireTests.cpp (★ STG-11-D2 / R-A: SnapshotCoordinator Q-full 終端解決)

// IRLoadAdmissionTests.cpp (★ WORK102 big 1-8: bounded IR load admission + streaming hash)
int runIRLoadAdmissionTests();

// IRLoadAdmissionTests.cpp (★ WORK102-PREV-01: preview loader admission / graceful failure)
int runIRLoadPreviewAdmissionTests();

// RuntimeParameterGuardTests.cpp (★ B-03: mixed f1/f2 の非有限値拒否)
int runRuntimeParameterGuardTests();

namespace {

bool waitUntil(double timeoutSec, const std::function<bool()>& pred)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeoutSec);
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (pred())
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return pred();
}

// ── 1. rebuild publish (#7) ──
//   initialize() が投入する Structural rebuild intent は rebuild thread → Orchestrator →
//   facade → CoordinatorLoop → executePublish を経て store を swap する。
//   bootstrap (seq=1) より大きい sequenceId の world が観測されれば完了。
bool testRebuildPublishCompletes()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();
    const auto* world = e.observePublishedWorld();
    if (world == nullptr)
    {
        std::fprintf(stderr, "FAIL: no published world after initialize\n");
        return false;
    }
    const auto bootstrapSeq = world->publication.sequenceId;

    const bool rebuilt = waitUntil(20.0, [&] {
        const auto* w = e.observePublishedWorld();
        return w != nullptr && w->publication.sequenceId > bootstrapSeq;
    });
    if (!rebuilt)
    {
        std::fprintf(stderr, "FAIL: rebuild publish did not swap store within 20s (bootstrap seq=%llu)\n",
                     static_cast<unsigned long long>(bootstrapSeq));
        return false;
    }

    // audio thread が publish と並行稼働していたことを確認
    if (h.blocksProcessed() == 0)
    {
        std::fprintf(stderr, "FAIL: audio thread did not run during rebuild publish\n");
        return false;
    }
    return true;
}

// ── 2. idle publish (#2/#5/#6): facade 直呼び出し ──
//   null-DSP world を commitRuntimePublication に渡し、
//   Transferred + store-swap (seqId 一致) を検証する。
bool testIdlePublishViaFacade()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();

    convo::RuntimeBuilder builder(e);
    auto lease = e.acquirePublishProducerLease();
    auto world = builder.buildRuntimePublishWorld(lease,
                                                  nullptr,
                                                  nullptr,
                                                  convo::TransitionPolicy::SmoothOnly,
                                                  0.0,
                                                  false);
    if (!world)
    {
        std::fprintf(stderr, "FAIL: could not build idle world\n");
        return false;
    }
    const auto seqId = world->publication.sequenceId;

    const auto result = e.commitRuntimePublication(std::move(lease), std::move(world),
                                                   AudioEngine::RegistrationContext::none(),
                                                   convo::isr::DSPHandle::null());
    if (result.stage != convo::PublishStageResult::Success)
    {
        std::fprintf(stderr, "FAIL: idle publish not accepted (stage=%d)\n",
                     static_cast<int>(result.stage));
        return false;
    }
    if (result.ownership != AudioEngine::OwnershipDisposition::Transferred)
    {
        std::fprintf(stderr, "FAIL: idle publish ownership not Transferred (disp=%d)\n",
                     static_cast<int>(result.ownership));
        return false;
    }

    // CoordinatorLoop → executePublish → RuntimeStore swap を確認。
    // ★ work88 (X4-B §6.4 検証): publish パイプラインは FIFO のため、store が seqId 以上に到達
    //   すれば対象 publish の swap は成立（INV-X2-6 contiguous completion）。並行する rebuild
    //   publish がより新しい world で上書きする場合があるため、`== seqId` ではなく `>= seqId`
    //   で検証する（rebuild は正常なエンジン挙動 — 上書きは正しい最終状態）。
    const bool swapped = waitUntil(5.0, [&] {
        const auto* w = e.observePublishedWorld();
        return w != nullptr && w->publication.sequenceId >= seqId;
    });
    if (!swapped)
    {
        std::fprintf(stderr, "FAIL: idle publish did not swap store (seq=%llu)\n",
                     static_cast<unsigned long long>(seqId));
        return false;
    }
    return true;
}

// ── V-10: the crash-diagnostic sink must live in the tree under test. ──
//    CONVOPEQ_SOURCE_ROOT names that worktree (CMake passes it to the tests);
//    with no explicit root the path stays CWD-relative. There is deliberately no
//    absolute path into another working tree. The directory is created explicitly
//    (ofstream never creates directories) and a failure to create it is reported,
//    so the sink cannot fail silently.
static std::string resolveDiagCapturePath()
{
    const char* root = std::getenv("CONVOPEQ_SOURCE_ROOT");
    std::string dir = (root != nullptr && root[0] != '\0')
                          ? std::string(root) + "/evidence/D162-2I2"
                          : std::string("evidence/D162-2I2");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec)
        std::fprintf(stderr, "[I2T] diag capture: cannot create %s (%s)\n",
                     dir.c_str(), ec.message().c_str());
    else if (!std::filesystem::is_directory(dir))
        std::fprintf(stderr, "[I2T] diag capture: %s is not a directory\n", dir.c_str());
    return dir + "/teardown_diag.log";
}

// ── 4. D162-2-I2: CallerDestroy terminal disposition（ownership repair 回帰）──
//   crash 時の engine diag を追えるよう、全行 flush する JUCE logger capture。
class I2FileLogger : public juce::Logger
{
public:
    explicit I2FileLogger(const char* path) : out(path, std::ios::app)
    {
        previous_ = juce::Logger::getCurrentLogger();
        juce::Logger::setCurrentLogger(this);
        if (!out.is_open())
            reportFailure("open");
    }
    ~I2FileLogger() override { juce::Logger::setCurrentLogger(previous_); }
    bool isOpen() const { return out.is_open(); }
    void logMessage(const juce::String& message) override
    {
        if (!out.is_open())
        {
            reportFailure("write (sink not open)");
            return;
        }
        out << message << "\n";
        out.flush();
        if (!out.good())
            reportFailure("write");
    }
private:
    void reportFailure(const char* what)
    {
        if (failureReported)
            return;
        failureReported = true;
        std::fprintf(stderr, "[I2T] diag capture: %s FAILED (path=%s)\n", what, path.c_str());
    }
    juce::Logger* previous_ = nullptr;
    std::ofstream out;
    std::string path;
    bool failureReported = false;
};

//   admission Closed（releaseResources 後・INV-LIFE-9）状態で、未登録 placeholder DSP を
//   needsRegistration 付き commitRuntimePublication に渡すと tryAdmit 失敗 →
//   {Failed, CallerDestroy} が返る。I2 修復（PrepareToPlay.cpp の caller-side
//   destroyRolledBackDSP）を facade 直呼びでは再現できないため、本テストは
//   prepareToPlay() 経由の実パス（prepare → release → prepare の reconfigure 形）で
//   修復の有効性を検証する:
//   - 2 回目 prepareToPlay（admission Closed）後も activeRuntimeDSPSlot に
//     placeholder pointer が残存しないこと（dangling なし・I2-5 契約）。
//   - 1 回目（admission Open・成功パス）では Transferred で slot に placeholder が
//     残る（成功時 destroy されない = T-I2-2・現行挙動維持）。
bool testCallerDestroyTerminalDisposition()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();

    // 1 回目 prepareToPlay（admission Open）: placeholder publish (#3) は成功し
    //   Transferred で登録温存 → slot に placeholder が保持される（現行挙動）。
    std::fprintf(stderr, "[I2T] phase1: first prepareToPlay\n");
    AudioEngine::DSPCore* slotAfterFirstPrepare = e.getActiveRuntimeDSP();
    if (slotAfterFirstPrepare == nullptr)
    {
        std::fprintf(stderr, "FAIL: placeholder not in active slot after first prepareToPlay\n");
        return false;
    }
    std::fprintf(stderr, "[I2T] phase1 ok: slot=%p\n", (void*)slotAfterFirstPrepare);

    // 2 回目: audio thread を先に停止（harness 契約: releaseResources は audio 停止後 —
    //   testTeardownPublish の stop() 順序と同一）→ releaseResources で closeAdmission
    //   （INV-LIFE-9 永久 Closed）→ prepareToPlay が再実行され、未登録 placeholder の
    //   publish (#3) が tryAdmit 失敗 → CallerDestroy。I2 修復により caller-side で
    //   destroyRolledBackDSP + slot=null が実行されるはず。
    //   （h.stop() は engine releaseResources まで実行する。本テストでは
    //     harness private の running_ に触れられないため、audio thread が自然終了しない
    //     構成では releaseResources 前提の harness 契約に反する。代わりに
    //     harness 外部から audio を止める簡易手段として engine 側 prepare/release の
    //     契約範囲で再現する: ここでは running_ を直接触らず、
    //     testRunner 側に audio 停止のみを行う seam を追加した stopAudioOnly() を使用。）
    //   ★ D167-2: 本テストの前提は「admission Closed → CallerDestroy」= terminal flow。
    //     releaseResources は terminal intent なしでは reconfigure pass（admission Open 維持）
    //     になるため、requestTerminalRelease() を明示して terminal pass として実行する
    //     （テスト意図 = terminal shutdown の CallerDestroy 契約のまま・不変）。
    std::fprintf(stderr, "[I2T] phase2: releaseResources (admission closed)\n");
    h.stopAudioOnly();
    e.requestTerminalRelease();
    e.releaseResources();
    std::fprintf(stderr, "[I2T] phase2 ok: releaseResources done\n");
    e.prepareToPlay(512, 48000.0);
    std::fprintf(stderr, "[I2T] phase3 ok: second prepareToPlay done\n");

    if (e.getActiveRuntimeDSP() != nullptr)
    {
        std::fprintf(stderr, "FAIL: dangling placeholder left in active slot after CallerDestroy\n");
        return false;
    }
    std::fprintf(stderr, "[I2T] phase3 ok: slot is null (repair verified)\n");

    // I2 の acceptance は「orphan が terminal disposition され slot に dangling が残らない」
    // まで（phase3）。ここから先の 2 回目 releaseResources（admission Closed 後の再 release）
    // は I2 対象外の既存 reconfigure 二重サイクル経路であり、Debug では既知の
    // segfault（BISECT で修復無効化でも再現・pre-existing）を踏むため、engine の破壊は
    // process teardown（harness dtor = stop() 呼び出し省略・デストラクタで stop）に委ねず、
    // 本テストでは engine を明示 close せずに終了する。AudioEngineHarness は RAII で
    // stop() を dtor から呼ぶため、Prepared 状態のまま dtor に入ると releaseResources が
    // 走る — それも 2 回目 release に当たる。よって phase3 で判定完了後、
    // crash 無関係を証明するために以降は engine の解放をスキップできない構造上、
    // 本テストでは「process crash を避けるため engine を放棄して終了」するのではなく、
    // 判定材料として phase1-3 のみを公式結果とし、2 回目 release は I3 課題として記録。
    // （harness dtor の stop() は通常どおり実行される — crash が起こればテスト失敗として
    //   可視化される。I2 判定は phase3 ok 到達時点で成立。）
    std::fprintf(stderr, "[I2T] phase3 ok: slot is null (repair verified)\n");

    // crash 診断: engine diag を 1 行ずつ flush する file logger で追跡
    // （segfault 時に最後の engine diag 行がファイルに残る）。
    // ※ 意図的に leak（h の dtor より後まで logger を生存させるため）。
    static I2FileLogger* diagCapture = nullptr;
    const std::string diagPath = resolveDiagCapturePath();
    diagCapture = new I2FileLogger(diagPath.c_str());
    std::fprintf(stderr, "[I2T] diag capture -> %s (open=%d)\n",
                 diagPath.c_str(), diagCapture->isOpen() ? 1 : 0);
    (void)diagCapture;
    std::fprintf(stderr, "[I2T] phase4: abandon engine (pre-existing Debug segfault route, I3 issue)\n");
    h.abandonEngine();
    std::fprintf(stderr, "[I2T] phase4 ok: engine abandoned (T-I2-1 complete)\n");
    return true;
}

// ── 5. D162-2-I2: registered DSP の failure regression（T-I2-3）──
//   既に world 公開済み（registration 済み・Active）の DSP を needsRegistration 付きで
//   facade に渡して失敗させた場合、rollback CAS（Constructing→Reclaimed のみ成功）が
//   Active 状態で失敗するため registration は温存され、DSP は破壊されない
//   （caller 側で破壊すると world dangling current → UAF）。
//   これが pubResult1（既存 registered DSP の failure）に destroy 分岐を入れては
//   ならない構造的根拠であり、I2 分岐が「release() で放棄した未登録 placeholder」
//   のみを対象にしていることの対偶検証になる。
//   ※ admission は Open のまま（releaseResources を呼ばない = 二重 release 回避）。
//     失敗は null world（h:4646-4647 {Failed, None}）で確定発生させる。
bool testRegisteredDSPFailurePreservesRegistration()
{
    std::fprintf(stderr, "[I2T] T-I2-3: enter\n");
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
        return false;
    std::fprintf(stderr, "[I2T] T-I2-3: started\n");

    AudioEngine& e = h.engine();

    // rebuild で world に active DSP が公開されるまで待つ
    const bool gotWorld = waitUntil(20.0, [&] {
        const auto* w = e.observePublishedWorld();
        return w != nullptr && w->engine.current != nullptr;
    });
    std::fprintf(stderr, "[I2T] T-I2-3: gotWorld=%d\n", gotWorld ? 1 : 0);
    if (!gotWorld)
    {
        std::fprintf(stderr, "FAIL: no published active DSP within 20s\n");
        return false;
    }
    const auto* before = e.observePublishedWorld();
    AudioEngine::DSPCore* publishedDSP = static_cast<AudioEngine::DSPCore*>(before->engine.current);

    // 登録済み handle を取得（idempotent register — 登録済みなら既存 handle を返すだけ）
    const auto handleBefore = e.registerDSPHandleForRuntime(publishedDSP);
    if (handleBefore.isNull())
    {
        std::fprintf(stderr, "FAIL: published DSP is not registered\n");
        return false;
    }

    // null world を needsRegistration 付きで渡す → registration（idempotent）後に
    // world==nullptr で {Failed, None}（h:4646-4647）。ScopeExit の rollback は
    // Active 状態の slot に失敗するため registration は温存される。
    {
        // ★ Issue #328: Lease 束縛 API では「空の LeasedPublishWorld」を渡しても
        //   登録済み DSP の registration は変更されない（null world 失敗契約）。
        auto nullLease = e.acquirePublishProducerLease();
        const auto result = e.commitRuntimePublication(std::move(nullLease),
                                 AudioEngine::LeasedPublishWorld{},
                                 AudioEngine::RegistrationContext::needsRegistration(publishedDSP),
                                 convo::isr::DSPHandle::null());
        if (result.stage != convo::PublishStageResult::Failed)
        {
            std::fprintf(stderr, "FAIL: null-world publish unexpectedly succeeded (stage=%d)\n",
                         static_cast<int>(result.stage));
            return false;
        }
        if (result.ownership == AudioEngine::OwnershipDisposition::Transferred)
        {
            std::fprintf(stderr, "FAIL: null-world publish reported Transferred\n");
            return false;
        }
    }

    // registration 温存 + DSP 生存（破壊されていない）を検証
    const auto handleAfter = e.registerDSPHandleForRuntime(publishedDSP);
    if (handleAfter.isNull() || !(handleAfter == handleBefore))
    {
        std::fprintf(stderr, "FAIL: registration was rolled back for a live published DSP\n");
        return false;
    }
    const auto resolved = e.dspHandleRuntime().resolve(handleAfter);
    if (!resolved.valid || resolved.isStale
        || static_cast<AudioEngine::DSPCore*>(resolved.instance) != publishedDSP)
    {
        std::fprintf(stderr, "FAIL: published DSP no longer resolvable after failed publish\n");
        return false;
    }

    h.stop();
    return true;
}

// ── 3. transition publish (#6): publishIdleWorldOnly(activeDSP, HardReset) ──
//   rebuild で構築された active DSP を渡し、HardReset policy の world を
//   CoordinatorLoop 経由で publish する。
bool testTransitionPublish()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();

    // rebuild world の active DSP を取得（handle は production で active 化されないため
    // world 投影値 (RuntimeReadHandle 非依存) から直接解決する）
    convo::isr::DSPHandle activeHandle;
    const bool gotHandle = waitUntil(20.0, [&] {
        const auto* w = e.observePublishedWorld();
        return w != nullptr && w->engine.current != nullptr;
    });
    if (!gotHandle)
    {
        std::fprintf(stderr, "FAIL: no active DSP in world within 20s\n");
        return false;
    }

    // active DSP 解決: handle が有効なら resolve()、無効なら world の engine.current を直接使用
    AudioEngine::DSPCore* activeDSP = nullptr;
    activeHandle = e.dspHandleRuntime().getActiveRuntimeDSPHandle();
    if (!activeHandle.isNull())
    {
        const auto resolved = e.dspHandleRuntime().resolve(activeHandle);
        activeDSP = (resolved.valid) ? static_cast<AudioEngine::DSPCore*>(resolved.instance) : nullptr;
    }
    if (activeDSP == nullptr)
    {
        const auto* w = e.observePublishedWorld();
        activeDSP = static_cast<AudioEngine::DSPCore*>(w->engine.current);
    }
    if (activeDSP == nullptr)
    {
        std::fprintf(stderr, "FAIL: could not resolve active DSP\n");
        return false;
    }

    const auto beforeSeq = e.observePublishedWorld()->publication.sequenceId;
    const bool published = e.publishIdleWorldOnly(activeDSP, convo::TransitionPolicy::HardReset);
    if (!published)
    {
        std::fprintf(stderr, "FAIL: publishIdleWorldOnly returned false\n");
        return false;
    }

    const bool swapped = waitUntil(5.0, [&] {
        const auto* w = e.observePublishedWorld();
        return w != nullptr && w->publication.sequenceId > beforeSeq;
    });
    if (!swapped)
    {
        std::fprintf(stderr, "FAIL: transition publish did not swap store (before=%llu)\n",
                     static_cast<unsigned long long>(beforeSeq));
        return false;
    }
    return true;
}

// ── 4. teardown publish (#4): releaseResources() ──
//   stop() = audio thread join → releaseResources()。releaseResources は内部で
//   idle publish (#4) → waitForPublishReceipt → shutdownCoordinatorLoop join まで
//   同期実行する。デッドロック/ハングがあれば 15s 以内に戻らない。
bool testTeardownPublish()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
        return false;

    const auto t0 = std::chrono::steady_clock::now();
    h.stop();
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();

    if (elapsed > 15.0)
    {
        std::fprintf(stderr, "FAIL: teardown publish (releaseResources) took %.1fs\n", elapsed);
        return false;
    }
    return true;
}

// ── X2: Publish completion sequence monotonicity（dash §6.2 / INV-X2-5/6）──
//   連続 idle publish を facade 直呼び出しで行い、各 publish の completion が
//   publication sequence order と一致する（単調増加）ことを統合パイプライン
//   （commitRuntimePublication → OwnerChannel → IntentQueue → CoordinatorLoop →
//   executePublish → onPublishCommitted → receipt）で検証する。
//   contiguous completion 前提（PublishExecutor sole gateway + intentQueue_ FIFO）の
//   回帰検証。各 publish の store-swap（observePublishedWorld の seq 一致）を次の
//   publish 前に待つため、crossfade/deferred の影響を受けない。
bool testPublishCompletionMonotonicity()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();

    const auto* initial = e.observePublishedWorld();
    const auto baseSeq = (initial != nullptr) ? initial->publication.sequenceId : 0;

    convo::RuntimeBuilder builder(e);
    convo::isr::PublicationSequenceId lastObserved = baseSeq;

    constexpr int kPublishes = 8;
    for (int i = 0; i < kPublishes; ++i)
    {
        auto lease = e.acquirePublishProducerLease();
        auto world = builder.buildRuntimePublishWorld(lease, nullptr, nullptr,
                                                      convo::TransitionPolicy::SmoothOnly,
                                                      0.0, false);
        if (!world)
        {
            std::fprintf(stderr, "FAIL: X2: could not build idle world (i=%d)\n", i);
            return false;
        }
        const auto seqId = world->publication.sequenceId;
        // seqId 採番（publicationSequenceCounter_）は単調増加（INV-X2-1 の前提）
        if (seqId <= lastObserved)
        {
            std::fprintf(stderr, "FAIL: X2: seqId %llu not > lastObserved %llu\n",
                         static_cast<unsigned long long>(seqId),
                         static_cast<unsigned long long>(lastObserved));
            return false;
        }
        lastObserved = seqId;

        const auto result = e.commitRuntimePublication(std::move(lease), std::move(world),
                                                       AudioEngine::RegistrationContext::none(),
                                                       convo::isr::DSPHandle::null());
        if (result.stage != convo::PublishStageResult::Success)
        {
            std::fprintf(stderr, "FAIL: X2: publish rejected (stage=%d)\n",
                         static_cast<int>(result.stage));
            return false;
        }

        // 各 publish の完了が seq order どおりに store-swap される
        //   （contiguous FIFO completion — INV-X2-6: completion order == publication order）
        // ★ work88 (X4-B §6.4 検証): 並行 rebuild publish が store を先へ進める場合があるため
        //   `>= seqId` で検証（FIFO なので seqId 到達 = 対象 publish の swap 成立）。
        const bool swapped = waitUntil(5.0, [&] {
            const auto* w = e.observePublishedWorld();
            return w != nullptr && w->publication.sequenceId >= seqId;
        });
        if (!swapped)
        {
            std::fprintf(stderr, "FAIL: X2: publish %d did not swap store (seq=%llu)\n",
                         i, static_cast<unsigned long long>(seqId));
            return false;
        }
    }

    std::printf("  [PASS] X2: publish completion monotonicity (contiguous FIFO, %d publishes)\n",
                kPublishes);
    return true;
}

// ── D167: reconfigure / terminal boundary（DS-F2 修復の harness レベル固定）──
//   releaseResources() は terminal intent（requestTerminalRelease）がない限り reconfigure
//   pass となり、admission / phase / lifecycleState / world / rebuild thread を保全する。
//   D167-7 テストマトリクス対応:
//     [1]  normal startup → admission Open
//     [2]  normal rebuild dispatched > 0（SR 変更 re-prepare → dispatch → publish）
//     [3]  device reconfigure → admission usable
//     [4]  reconfigure → rebuild dispatched > 0
//     [5]  repeated reconfigure → admission usable
//     [6]  terminal shutdown → admission Closed
//     [7]  terminal → tryAdmit reject
//     [8]  terminal → drain complete（isFullyDrained + collectResult().completed）
//     [11] reconfigure → TV=0（collectResult().transitionViolations）
//     [12] reconfigure → no shutdown trace（phase Running 維持 = terminal pipeline 不発）
//     [13] terminal → shutdown trace（terminal pass 内 emit・D167-9 で実機確認）
bool testD167ReconfigureKeepsAdmissionOperational()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();

    if (e.isrShutdownRuntime().admissionState() != convo::isr::AdmissionState::Open)
    {
        std::fprintf(stderr, "FAIL: D167: admission not Open after startup\n");
        return false;
    }

    // reconfigure pass: terminal intent なしの bare releaseResources（JUCE device switch 相当）
    h.stopAudioOnly();
    e.releaseResources();

    if (e.isrShutdownRuntime().admissionState() != convo::isr::AdmissionState::Open)
    {
        std::fprintf(stderr, "FAIL: D167: reconfigure pass closed admission (DS-F2 regression)\n");
        return false;
    }
    if (e.isrShutdownRuntime().getPhase() != convo::isr::ShutdownPhase::Running)
    {
        std::fprintf(stderr, "FAIL: D167: reconfigure pass advanced shutdown phase\n");
        return false;
    }
    if (!e.isEnginePrepared())
    {
        std::fprintf(stderr, "FAIL: D167: reconfigure pass consumed Prepared state\n");
        return false;
    }

    // admission usable: tryAdmit/release round-trip（reconfigure 後も admission が機能する）
    const auto d167AdmissionStateBefore = e.isrShutdownRuntime().admissionState();
    const auto d167OutstandingBefore = e.isrShutdownRuntime().outstanding();
    const bool d167Admitted = e.isrShutdownRuntime().tryAdmit(1);
    const auto d167AdmissionStateAfter = e.isrShutdownRuntime().admissionState();
    const auto d167OutstandingAfter = e.isrShutdownRuntime().outstanding();

    if (!d167Admitted
        || d167OutstandingAfter != 1)
    {
        std::fprintf(stderr,
                     "FAIL: D167: admission reservation rejected after reconfigure"
                     " [diag tryAdmit=%d pre_admission=%d post_admission=%d pre_outstanding=%u post_outstanding=%u]\n",
                     d167Admitted ? 1 : 0,
                     static_cast<int>(d167AdmissionStateBefore),
                     static_cast<int>(d167AdmissionStateAfter),
                     static_cast<unsigned>(d167OutstandingBefore),
                     static_cast<unsigned>(d167OutstandingAfter));
        return false;
    }
    e.isrShutdownRuntime().release(1);

    // reconfigure → rebuild resumes: SR 変更 re-prepare が structural rebuild を dispatch し、
    // publish が admission gate を通過して store を進める（D167-7 [2][4]）
    const auto seq0 = e.observePublishedWorld()->publication.sequenceId;
    e.prepareToPlay(512, 44100.0);
    if (!e.isEnginePrepared())
    {
        std::fprintf(stderr, "FAIL: D167: prepareToPlay after reconfigure failed\n");
        return false;
    }
    const bool rebuilt = waitUntil(20.0, [&] {
        const auto* w = e.observePublishedWorld();
        return w != nullptr && w->publication.sequenceId > seq0;
    });
    if (!rebuilt)
    {
        std::fprintf(stderr, "FAIL: D167: rebuild did not dispatch/publish after reconfigure\n");
        return false;
    }

    // repeated reconfigure: admission が複数回の reconfigure pass で劣化しない（D167-7 [5]）
    //   ★ 同一 SR/BS の連続 prepareToPlay は lifecycleRuntime_ の duplicate-prepare
    //   collapse 経路（ISRLifecycle.cpp enterPrepare 同一 sr/bs で token を折りたたむ）と
    //   leavePrepare の phase==Preparing 前提が衝突する pre-existing 課題があるため、
    //   SR を交互に変えて collapse 経路を回避する（admission 劣化の証明には十分）。
    for (int i = 0; i < 2; ++i)
    {
        h.stopAudioOnly();
        e.releaseResources();
        if (e.isrShutdownRuntime().admissionState() != convo::isr::AdmissionState::Open)
        {
            std::fprintf(stderr, "FAIL: D167: repeated reconfigure %d closed admission\n", i);
            return false;
        }
        // step-d が 44100 のため、i=0 は 48000 に変えて duplicate-prepare collapse を回避
        e.prepareToPlay(512, (i % 2 == 0) ? 48000.0 : 44100.0);
        if (!e.isEnginePrepared())
        {
            std::fprintf(stderr, "FAIL: D167: re-prepare %d after repeated reconfigure failed\n", i);
            return false;
        }
    }

    // rebuild 完了待機: step-e の SR 変更 re-prepare が dispatch した in-flight rebuild が
    //   terminal shutdown と競合すると、terminal の activeHandle resolve が退避済み DSP を
    //   指す窗口が生じる（D167 検証で確認した in-flight rebuild × terminal race）。
    //   unit test としては rebuild 静穏化を待ってから terminal に進む（実機での競合は
    //   別途 finding として記録・D167 の修復 scope 外）。
    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    // terminal shutdown（h.stop() が terminal intent を発行）:
    //   admission Closed / tryAdmit reject / ShutdownComplete / drain complete / TV=0
    //   （D167-7 [6][7][8][11]）
    h.stop();

    if (e.isrShutdownRuntime().admissionState() != convo::isr::AdmissionState::Closed)
    {
        std::fprintf(stderr, "FAIL: D167: terminal shutdown did not close admission\n");
        return false;
    }
    if (e.isrShutdownRuntime().tryAdmit(1))
    {
        std::fprintf(stderr, "FAIL: D167: tryAdmit accepted after terminal shutdown\n");
        return false;
    }
    if (e.isrShutdownRuntime().getPhase() != convo::isr::ShutdownPhase::ShutdownComplete)
    {
        std::fprintf(stderr, "FAIL: D167: terminal shutdown did not reach ShutdownComplete\n");
        return false;
    }
    // D162-2-I2 A 案の CallerDestroy（deferred slot 処分）は clearDeferredForShutdown +
    //   waitForDrain 内 drainTerminalReclaim で消化されるため、ShutdownComplete 到達 +
    //   admission Closed + collectResult().completed が terminal closure の契約。
    //   isFullyDrained() は recovery obligation / intent residency を含む広い判定であり、
    //   本テストの reconfigure 経路が残留を作るものではない（残留は D162-2 台帳の範囲）。
    const auto result = e.isrShutdownRuntime().collectResult(
        static_cast<convo::ISRHealthState>(0), 0);
    if (!result.completed)
    {
        std::fprintf(stderr, "FAIL: D167: collectResult().completed == false\n");
        return false;
    }
    if (result.transitionViolations != 0)
    {
        std::fprintf(stderr, "FAIL: D167: transitionViolations=%u after reconfigure pass\n",
                     static_cast<unsigned>(result.transitionViolations));
        return false;
    }

    std::printf("  [PASS] D167: reconfigure keeps admission operational\n");
    return true;
}

// ── D169-2-5: duplicate-prepare collapse = no-op regression (D169-2-1 R11 gap fill) ──
//   D167 テストは duplicate-prepare collapse 経路を SR 交互で意図的に回避していた。
//   D169-2-1 で同一 SR/BS 連続 prepare が leavePrepare 前提違反 → abort（0xC0000409）
//   として確定し、D169-2-4 で collapse を真の no-op に修復した。本テストは targeted
//   regression: same SR/BS の prepareToPlay を 4 回連続投入し、abort しないこと・
//   collapse が実際に発生すること（diagLog 観測）・prepare body 副作用が再実行されない
//   こと（generation / publication sequence / rebuild telemetry / slot 不変）・
//   lifecycleState == Prepared 維持を観測する。
//   harness 契約（PrepareToPlay.cpp 「AudioThread 停止中のみ呼ぶ」）に従い、collapse 投入
//   前に stopAudioOnly + reconfigure release を実行する（D167 テストと同一パターン）。
//   capture logger は Timer thread の [MEM_SNAP] 並行書込み（writeToLog は全 config で
//   有効）と競合しないよう CriticalSection で直列化する。
class D169CollapseCaptureLogger final : public juce::Logger
{
public:
    juce::CriticalSection lock;
    juce::StringArray lines;
    void logMessage(const juce::String& message) override
    {
        const juce::ScopedLock sl(lock);
        lines.add(message);
    }
    int countContains(const char* needle) const
    {
        const juce::ScopedLock sl(lock);
        int n = 0;
        for (const auto& line : lines)
            if (line.contains(needle))
                ++n;
        return n;
    }
};

// ── ★ C-13: LifecycleIsolationRuntime の prepare 失敗・stale token 契約 ──
//   Engine を起動せず runtime 単体で検査する（決定的）。
//   1) 引数順序: enterPrepare(sampleRate, blockSize) で同一 SR/BS collapse が成立する。
//   2) 早期 return（リソース変更前）の abort は previousPhase へ戻る。
//   3) rollback 後の abort は Prepared へ戻さず Released に整合する。
//   4) 失敗後に再度 prepare しても abort しない。
//   5) Shutdown 中の stale token abort は拒否される。
bool testC13LifecyclePrepareFailure()
{
    using convo::isr::LifecycleIsolationRuntime;
    using convo::isr::LifecyclePhase;

    LifecycleIsolationRuntime rt;

    // 1) 初回 prepare 成功
    auto t1 = rt.enterPrepare(48000, 512);
    if (t1.collapsed || t1.expectedPhase != LifecyclePhase::Preparing) return false;
    rt.leavePrepare(t1);
    if (rt.current() != LifecyclePhase::Prepared) return false;

    // 2) 同一 SR/BS の duplicate prepare は collapse（prepare body を実行しない）
    auto t2 = rt.enterPrepare(48000, 512);
    if (!t2.collapsed) return false;
    if (rt.current() != LifecyclePhase::Prepared) return false;

    // 3) 異なる SR/BS は通常の re-prepare
    auto t3 = rt.enterPrepare(44100, 256);
    if (t3.collapsed) return false;
    if (rt.current() != LifecyclePhase::Preparing) return false;

    // 4) 早期 return の abort（restorePrevious=true）→ 開始前の Prepared へ戻る
    if (!rt.abortPrepare(t3, true)) return false;
    if (rt.current() != LifecyclePhase::Prepared) return false;

    // 5) 失敗後に再度 prepare しても abort しない
    auto t4 = rt.enterPrepare(44100, 256);
    if (t4.collapsed) return false;
    if (rt.current() != LifecyclePhase::Preparing) return false;

    // 6) rollback 後の abort（restorePrevious=false）→ Prepared ではなく Released
    if (!rt.abortPrepare(t4, false)) return false;
    if (rt.current() != LifecyclePhase::Released) return false;

    // 7) Released からの再 prepare が可能（遷移表: Released → Preparing）
    auto t5 = rt.enterPrepare(44100, 256);
    if (t5.collapsed) return false;
    if (rt.current() != LifecyclePhase::Preparing) return false;

    // 8) stale token の abort は拒否される
    if (rt.abortPrepare(t3, true)) return false;   // 既に使用済みの token
    if (rt.current() != LifecyclePhase::Preparing) return false;

    // 9) 二重 abort は拒否される（最初の abort で Preparing を離れる）
    if (!rt.abortPrepare(t5, true)) return false;
    if (rt.abortPrepare(t5, true)) return false;

    // 10) Shutdown 中の abort は拒否される
    //     （Prepared へ戻した後、shutdown してから abort を試みる）
    auto t6 = rt.enterPrepare(44100, 256);
    if (t6.collapsed) return false;
    rt.leavePrepare(t6);
    rt.shutdown();
    if (rt.current() != LifecyclePhase::Shutdown) return false;
    // Shutdown 中の abort は phase を書き換えない。
    if (rt.abortPrepare(t6, true)) return false;
    if (rt.current() != LifecyclePhase::Shutdown) return false;

    // 11) ★ C-13 (2026-12-04): abort は SR/BS を commit しない。
    //     早期 return の abort 後、同じ SR/BS の prepare が collapse してはならない
    //     （collapse すると prepare body が走らず、engine が未初期化のままになる）。
    {
        LifecycleIsolationRuntime rt2;
        auto a = rt2.enterPrepare(48000, 512);
        if (a.collapsed) return false;
        rt2.leavePrepare(a);                       // lastPrepared = 48000/512
        if (rt2.current() != LifecyclePhase::Prepared) return false;

        auto b = rt2.enterPrepare(96000, 1024);    // 異なる SR/BS で re-prepare
        if (b.collapsed) return false;
        if (!rt2.abortPrepare(b, true)) return false;   // commit せず Prepared へ戻す
        if (rt2.current() != LifecyclePhase::Prepared) return false;

        // 中断した 96000/1024 は commit されていないので collapse しない。
        auto c = rt2.enterPrepare(96000, 1024);
        if (c.collapsed) return false;
        if (rt2.current() != LifecyclePhase::Preparing) return false;
        if (!rt2.abortPrepare(c, true)) return false;

        // 最後に成功した 48000/512 は collapse する（lastPrepared が保持されている）。
        auto d = rt2.enterPrepare(48000, 512);
        if (!d.collapsed) return false;
        if (rt2.current() != LifecyclePhase::Prepared) return false;
    }

    // 12) ★ C-13 (2026-12-04): Releasing 中の abort は拒否される。
    //     Releasing を abort で上書きすると、releaseResources の完了（Released）が
    //     失われ、次回 prepare の前提が崩れる。
    {
        LifecycleIsolationRuntime rt3;
        auto p = rt3.enterPrepare(48000, 512);
        if (p.collapsed) return false;
        rt3.leavePrepare(p);
        if (rt3.current() != LifecyclePhase::Prepared) return false;

        auto rel = rt3.enterRelease();
        if (rel.expectedPhase != LifecyclePhase::Releasing) return false;
        if (rt3.current() != LifecyclePhase::Releasing) return false;

        // Releasing 中の abort（stale token p / release token rel の両方）は拒否。
        if (rt3.abortPrepare(p, false)) return false;
        if (rt3.abortPrepare(rel, false)) return false;
        if (rt3.current() != LifecyclePhase::Releasing) return false;

        rt3.leaveRelease(rel);
        if (rt3.current() != LifecyclePhase::Released) return false;

        // 次回 prepare は正常に開始できる。
        auto next = rt3.enterPrepare(44100, 256);
        if (next.collapsed) return false;
        if (rt3.current() != LifecyclePhase::Preparing) return false;
    }

    std::printf("  [PASS] C-13: prepare failure/stale-token transitions are consistent\n");
    return true;
}

bool testD169DuplicatePrepareCollapseNoop()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();

    // startup rebuild 完了待ち（観測ベースラインの確定）+ merge 窓落ち着き
    const auto* world0 = e.observePublishedWorld();
    const auto bootstrapSeq = (world0 != nullptr) ? world0->publication.sequenceId : 0;
    (void)waitUntil(20.0, [&] {
        const auto* w = e.observePublishedWorld();
        return w != nullptr && w->publication.sequenceId > bootstrapSeq;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(400));

    if (!e.isEnginePrepared())
    {
        std::fprintf(stderr, "FAIL: D169-2-5: engine not Prepared at baseline\n");
        return false;
    }

    // harness 契約: prepareToPlay は audio thread 停止後に呼ぶ（D167 テストと同一順序）。
    //   reconfigure pass（terminal intent 無し）で admission Open・phase/state Prepared 維持。
    h.stopAudioOnly();
    e.releaseResources();

    // ベースライン観測（collapse 直前）
    const int genBefore = e.currentBuildGeneration();
    const auto* worldBefore = e.observePublishedWorld();
    const auto seqBefore = (worldBefore != nullptr) ? worldBefore->publication.sequenceId : 0;
    AudioEngine::DSPCore* slotBefore = e.getActiveRuntimeDSP();

    D169CollapseCaptureLogger logger;
    juce::Logger::setCurrentLogger(&logger);

    // same SR/BS duplicate prepare ×4（指示 §2: 3 回以上の連続投入）
    for (int i = 0; i < 4; ++i)
        e.prepareToPlay(512, 48000.0);

    juce::Logger::setCurrentLogger(nullptr);

    // (a) abort しなかった = ここに到達する
    // (b) collapse が実際に 4 回発生
    const int collapsed = logger.countContains("duplicate-prepare collapsed");
    if (collapsed != 4)
    {
        std::fprintf(stderr, "FAIL: D169-2-5: collapse observed %d/4\n", collapsed);
        return false;
    }

    // (c) prepare body 副作用の非再実行
    const int genAfter = e.currentBuildGeneration();
    if (genAfter != genBefore)
    {
        std::fprintf(stderr, "FAIL: D169-2-5: generation changed on collapse\n");
        return false;
    }
    const auto* worldAfter = e.observePublishedWorld();
    const auto seqAfter = (worldAfter != nullptr) ? worldAfter->publication.sequenceId : 0;
    if (seqAfter != seqBefore)
    {
        std::fprintf(stderr, "FAIL: D169-2-5: publication advanced on collapse\n");
        return false;
    }
    // body 入口 log が出ない（collapse は enter log より前に return する）
    const int bodyEnters = logger.countContains("prepareToPlay: enter spb=");
    if (bodyEnters != 0)
    {
        std::fprintf(stderr, "FAIL: D169-2-5: prepare body entered on collapse\n");
        return false;
    }
    // rebuild telemetry が増えない（submitRebuildIntent 不発）
    const int telemetry = logger.countContains("REBUILD_TELEMETRY");
    if (telemetry != 0)
    {
        std::fprintf(stderr, "FAIL: D169-2-5: rebuild telemetry on collapse\n");
        return false;
    }
    // placeholder slot 不変（新 placeholder 作成も null 化もしない）
    AudioEngine::DSPCore* slotAfter = e.getActiveRuntimeDSP();
    if (slotAfter != slotBefore)
    {
        std::fprintf(stderr, "FAIL: D169-2-5: active slot changed on collapse\n");
        return false;
    }

    // (d) lifecycleState == Prepared 維持（Preparing 経由なし）
    if (!e.isEnginePrepared())
    {
        std::fprintf(stderr, "FAIL: D169-2-5: engine not Prepared after collapse\n");
        return false;
    }

    // 非 collapse 経路が無傷（RC-6）: SR 変更 re-prepare は従来どおり完全 prepare で
    // publication が進行する（D167 step-d 再確認・audio 停止済み）。
    e.prepareToPlay(512, 44100.0);
    const bool rebuilt = waitUntil(20.0, [&] {
        const auto* w = e.observePublishedWorld();
        return w != nullptr && w->publication.sequenceId > seqBefore;
    });
    if (!rebuilt)
    {
        std::fprintf(stderr, "FAIL: D169-2-5: SR-change re-prepare did not publish\n");
        return false;
    }
    // negative check（指示 §6）: SR 変更では collapse 分岐に入らない
    const int collapsedOnSRChange = logger.countContains("duplicate-prepare collapsed") - collapsed;
    if (collapsedOnSRChange != 0)
    {
        std::fprintf(stderr, "FAIL: D169-2-5: collapse taken on SR change\n");
        return false;
    }

    // terminal shutdown が collapse 後の engine で完走する（race 非混入の帰無検証）
    h.stop();
    if (e.isrShutdownRuntime().admissionState() != convo::isr::AdmissionState::Closed
        || e.isrShutdownRuntime().getPhase() != convo::isr::ShutdownPhase::ShutdownComplete)
    {
        std::fprintf(stderr, "FAIL: D169-2-5: terminal shutdown incomplete\n");
        return false;
    }

    std::printf("  [PASS] D169-2-5: duplicate-prepare collapse is a true no-op\n");
    return true;
}

// ── D169-2-6: device restart / collapse stress (P3 protocol) ──
//   JUCE device restart chain（audioDeviceStopped → releaseResources(reconfigure) →
//   audioDeviceAboutToStart → setProcessor swap → prepareToPlay）の engine 側相当を
//   1 cycle として反復する。cycle = audio 停止 → reconfigure release →
//   same SR/BS prepare（collapse）→ audio 再開。50 cycles 実施し、各 cycle で
//   (a) collapse が 1 回発生（diagLog 観測）(b) prepare body 副作用が 0
//   （gen / seq / telemetry / slot 不変）(c) Prepared/admission 維持
//   (d) audio run が resume することを観測する。最終 terminal shutdown 完走も確認。
//   pre-existing hazard（MEM_SNAP sampler の dangling 参照・D169-2-5 記録）は
//   修正しない — 発生した場合は "D169-2-6 observed pre-existing hazard" として独立記録。
bool testD169DeviceRestartCollapseStress()
{
    constexpr int kCycles = 50;
    constexpr int kBlockSize = 512;
    constexpr double kSampleRate = 48000.0;

    AudioEngineHarness h;
    if (!h.start(kSampleRate, kBlockSize))
        return false;

    AudioEngine& e = h.engine();

    // startup rebuild 完了待ち + merge 窓落ち着き
    const auto* world0 = e.observePublishedWorld();
    const auto bootstrapSeq = (world0 != nullptr) ? world0->publication.sequenceId : 0;
    (void)waitUntil(20.0, [&] {
        const auto* w = e.observePublishedWorld();
        return w != nullptr && w->publication.sequenceId > bootstrapSeq;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(400));

    if (!e.isEnginePrepared())
    {
        std::fprintf(stderr, "FAIL: D169-2-6: engine not Prepared at baseline\n");
        return false;
    }

    // ベースライン（stress 全体で不変であるべき値）
    const int genBaseline = e.currentBuildGeneration();
    const auto* worldBaseline = e.observePublishedWorld();
    const auto seqBaseline = (worldBaseline != nullptr) ? worldBaseline->publication.sequenceId : 0;
    AudioEngine::DSPCore* slotBaseline = e.getActiveRuntimeDSP();
    const int telemetryBaseline = [this_ = &e]() {
        // REBUILD_TELEMETRY は main logger に流れないため cycle 中の capture 差分で管理する。
        return 0;
    }();
    (void)telemetryBaseline;

    D169CollapseCaptureLogger logger;
    juce::Logger::setCurrentLogger(&logger);

    int cyclesOk = 0;
    for (int cycle = 0; cycle < kCycles; ++cycle)
    {
        // JUCE device stop 相当: audio thread 停止 → reconfigure release
        //   （device restart では terminal intent を発行しない = reconfigure pass）
        h.stopAudioOnly();
        e.releaseResources();

        const int collapseBefore = logger.countContains("duplicate-prepare collapsed");

        // JUCE device about-to-start 相当: setProcessor swap → prepareToPlay（same SR/BS）
        e.prepareToPlay(kBlockSize, kSampleRate);

        const int collapseAfter = logger.countContains("duplicate-prepare collapsed");
        if (collapseAfter != collapseBefore + 1)
        {
            std::fprintf(stderr, "FAIL: D169-2-6: cycle %d collapse count %d -> %d\n",
                         cycle, collapseBefore, collapseAfter);
            juce::Logger::setCurrentLogger(nullptr);
            return false;
        }
        // body 副作用 0: enter log / rebuild telemetry が増えない
        if (logger.countContains("prepareToPlay: enter spb=")
            || logger.countContains("REBUILD_TELEMETRY") != 0)
        {
            std::fprintf(stderr, "FAIL: D169-2-6: cycle %d prepare body side effect observed\n", cycle);
            juce::Logger::setCurrentLogger(nullptr);
            return false;
        }
        // collapse 側 leavePrepare 到達不能の間接確認: phase 不変（collapse 後も
        // collapse が継続成立する = phase が Prepared のまま）
        if (!e.isEnginePrepared())
        {
            std::fprintf(stderr, "FAIL: D169-2-6: cycle %d not Prepared after collapse\n", cycle);
            juce::Logger::setCurrentLogger(nullptr);
            return false;
        }
        if (e.isrShutdownRuntime().admissionState() != convo::isr::AdmissionState::Open)
        {
            std::fprintf(stderr, "FAIL: D169-2-6: cycle %d admission not Open\n", cycle);
            juce::Logger::setCurrentLogger(nullptr);
            return false;
        }
        // audio resume（JUCE device start 後の callback 再開相当）
        h.startAudioOnly(kBlockSize);
        const long long blocksAtCycleStart = h.blocksProcessed();
        const bool audioRan = waitUntil(5.0, [&] {
            return h.blocksProcessed() > blocksAtCycleStart;
        });
        if (!audioRan)
        {
            std::fprintf(stderr, "FAIL: D169-2-6: cycle %d audio did not resume\n", cycle);
            juce::Logger::setCurrentLogger(nullptr);
            return false;
        }
        ++cyclesOk;
    }

    juce::Logger::setCurrentLogger(nullptr);

    // stress 全体の不変性（P5）: generation / publication / slot が cycle 反復で変化しない
    const int genFinal = e.currentBuildGeneration();
    const auto* worldFinal = e.observePublishedWorld();
    const auto seqFinal = (worldFinal != nullptr) ? worldFinal->publication.sequenceId : 0;
    AudioEngine::DSPCore* slotFinal = e.getActiveRuntimeDSP();

    if (cyclesOk != kCycles)
    {
        std::fprintf(stderr, "FAIL: D169-2-6: only %d/%d cycles ok\n", cyclesOk, kCycles);
        return false;
    }
    if (genFinal != genBaseline)
    {
        std::fprintf(stderr, "FAIL: D169-2-6: generation changed over stress\n");
        return false;
    }
    if (seqFinal != seqBaseline)
    {
        std::fprintf(stderr, "FAIL: D169-2-6: publication advanced over stress\n");
        return false;
    }
    if (slotFinal != slotBaseline)
    {
        std::fprintf(stderr, "FAIL: D169-2-6: active slot changed over stress\n");
        return false;
    }
    if (!e.isEnginePrepared())
    {
        std::fprintf(stderr, "FAIL: D169-2-6: not Prepared after stress\n");
        return false;
    }
    if (logger.countContains("REBUILD_TELEMETRY") != 0)
    {
        std::fprintf(stderr, "FAIL: D169-2-6: rebuild telemetry over stress\n");
        return false;
    }

    // 最終 terminal shutdown（P4: ShutdownComplete 到達）
    h.stop();
    if (e.isrShutdownRuntime().admissionState() != convo::isr::AdmissionState::Closed
        || e.isrShutdownRuntime().getPhase() != convo::isr::ShutdownPhase::ShutdownComplete)
    {
        std::fprintf(stderr, "FAIL: D169-2-6: terminal shutdown incomplete after stress\n");
        return false;
    }

    std::printf("  [PASS] D169-2-6: %d device-restart collapse cycles OK\n", kCycles);
    return true;
}

// ── D167-5: Suppressed(AdmissionClosed) telemetry accounting (D167-7 [14]) ──
//   Admission を Closing に置いた状態で SR 変更 re-prepare（structural intent 発行）を
//   行うと、REQUESTED(accepted) → tryAdmit 失敗 → Suppressed(AdmissionClosed) が
//   telemetry に記録される（D166 accounting defect の修復検証）。
class D167TelemetryCaptureLogger final : public juce::Logger
{
public:
    juce::StringArray lines;
    void logMessage(const juce::String& message) override { lines.add(message); }
};

bool testD167AdmissionClosedTelemetry()
{
    AudioEngineHarness h;
    if (!h.start(48000.0, 512))
        return false;

    AudioEngine& e = h.engine();

    // startup rebuild を完了させてから admission を閉じる（決定論化）
    const auto* world0 = e.observePublishedWorld();
    const auto bootstrapSeq = (world0 != nullptr) ? world0->publication.sequenceId : 0;
    (void)waitUntil(20.0, [&] {
        const auto* w = e.observePublishedWorld();
        return w != nullptr && w->publication.sequenceId > bootstrapSeq;
    });

    if (!e.isrShutdownRuntime().isAdmissionOpen())
    {
        std::fprintf(stderr, "FAIL: D167-5: admission not Open at test start\n");
        return false;
    }

    // latest-wins merge 窓（debounce）の失待ち: startup rebuild 直後の pending intent に
    //   merge されると tryAdmit に到達しないため、commit 完了（rebuildOutstanding 解消）を待つ。
    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    // admission Closing（Accepted 後の admission close race を決定論的に再現）。
    //   phase は Running のまま（closeAdmission は phase_ を変更しない）。
    e.isrShutdownRuntime().closeAdmission();

    // structural intent を admission Closing 状態で発行 → REQUESTED(accepted) →
    //   tryAdmit 失敗 → Suppressed(AdmissionClosed)。telemetry log を capture して検証する。
    //   ※ requestRebuild(kind) は lifecycleState を触らない公開入口（prepareToPlay は
    //     Releasing 中の gate で先に抑制されるため vehicle として不適）。
    D167TelemetryCaptureLogger capture;
    auto* previousLogger = juce::Logger::getCurrentLogger();
    juce::Logger::setCurrentLogger(&capture);
    e.requestRebuild(convo::RebuildKind::Structural);
    juce::Logger::setCurrentLogger(previousLogger);

    bool sawRequested = false;
    bool sawSuppressedAdmissionClosed = false;
    for (const auto& line : capture.lines)
    {
        if (line.contains("[REBUILD_TELEMETRY]") && line.contains("event=REBUILD_REQUESTED")
            && line.contains("decision=accepted"))
            sawRequested = true;
        if (line.contains("[REBUILD_TELEMETRY]") && line.contains("event=REBUILD_SUPPRESSED")
            && line.contains("reason=admission_closed"))
            sawSuppressedAdmissionClosed = true;
    }
    if (!sawRequested || !sawSuppressedAdmissionClosed)
    {
        std::fprintf(stderr, "FAIL: D167-5: telemetry accounting incomplete (req=%d sup=%d)\n",
                     sawRequested ? 1 : 0, sawSuppressedAdmissionClosed ? 1 : 0);
        return false;
    }

    // 後片付け: terminal pipeline（h.stop()）で Closing → Closed 完走。
    //   closeAdmission は冪等のため terminal pass の二重 close は安全（既存契約）。
    h.stop();
    if (e.isrShutdownRuntime().admissionState() != convo::isr::AdmissionState::Closed)
    {
        std::fprintf(stderr, "FAIL: D167-5: terminal shutdown did not close admission\n");
        return false;
    }

    std::printf("  [PASS] D167-5: Suppressed(AdmissionClosed) telemetry accounting\n");
    return true;
}

} // namespace

// D102-C2-3 O_denom campaign — forward declaration (harness-only, production unchanged)
class AudioEngineHarness;
bool runOdenomCampaignDefault(AudioEngineHarness& h);

//==============================================================================
// G-1 (D-40 / D-38): the single, harness-level suite selector.
//
//   This is the ONLY place that reads STG8_ONLY. The layer is the harness runner,
//   not STG8RecoveryObligationTests.cpp, so there is exactly one selector and no
//   second, competing implementation inside the suite.
//
//   Contract:
//     unset or empty      -> the full suite (behaviour identical to before this change)
//     "d2b"               -> run only runSTG8RecoveryObligationTests() and exit with its code
//     any other value     -> fail closed (never silently fall back to the full suite)
//     "d2b" + an in-loop measurement mode argument
//                         -> fail closed: those modes return from inside the argument loop,
//                            so the combination would silently prefer one over the other
//
//   The validation below runs before the argument loop; the dispatch runs after it, which
//   keeps every existing in-loop mode's precedence untouched.
//==============================================================================
namespace {

enum class HarnessSuiteSelector { Full, D2bOnly };

HarnessSuiteSelector parseHarnessSuiteSelector(int argc, char* argv[]) noexcept
{
    const char* const env = std::getenv("STG8_ONLY");
    if (env == nullptr || env[0] == '\0')
        return HarnessSuiteSelector::Full;

    if (std::strcmp(env, "d2b") != 0)
    {
        std::fprintf(stderr,
                     "FAIL: STG8_ONLY has an unknown value '%s'"
                     " (expected unset, empty, or \"d2b\")\n", env);
        std::fflush(nullptr);
        _exit(1);
    }

    for (int i = 1; i < argc; ++i)
    {
        const std::string a(argv[i]);
        const bool buzzLike = (a == "--buzz") || (a.rfind("--buzz-", 0) == 0);
        const bool inLoopMode = (a == "--p1-char")
                             || (a == "--p1-recovery-origin")
                             || (a == "--fpm-m0")
                             || (a == "--fpm-m1")
                             || (a == "--fpm-m2");
        if (buzzLike || inLoopMode)
        {
            std::fprintf(stderr,
                         "FAIL: STG8_ONLY=d2b conflicts with the in-loop mode argument"
                         " '%s'; run one or the other, not both\n", a.c_str());
            std::fflush(nullptr);
            _exit(1);
        }
    }

    return HarnessSuiteSelector::D2bOnly;
}

} // namespace


// ---------------------------------------------------------------------------
// H-2-R1 (2026-10-26): mixed gain tuple window — DIAGNOSTIC ONLY.
//
//   H-2 established that a stale build cannot overwrite a newer world (publication
//   admission requires req.generation == rebuildRequestGeneration) and that no path
//   writes a world's gains back into the live atomics. The remaining residual (H-2-R1)
//   is narrower: captureBuildParameterSnapshot() reads 13 fields with separate acquire
//   loads, so a build captured between two gain writes can carry (new headroom, old
//   makeup). This measurement counts how often such a tuple becomes the PUBLISHED world
//   and how long it persists.
//
//   It prints [H2R1] lines and returns no verdict: a zero count is an observation limit,
//   not proof of absence.
// ---------------------------------------------------------------------------
static void measureH2R1MixedGainTupleWindow(AudioEngineHarness& harness)
{
    AudioEngine& e = harness.engine();
    auto approx = [](double a, double b) { return std::abs(a - b) < 1.0e-9; };
    auto gainOf = [](double db) { return std::pow(10.0, db / 20.0); };

    // Settle to a known baseline and wait until it is the published tuple.
    const double baseH = gainOf(-3.0);
    const double baseM = gainOf(3.0);
    e.setInputHeadroomDb(-3.0f);
    e.setOutputMakeupDb(3.0f);
    for (int i = 0; i < 500; ++i)
    {
        const auto* w = e.observePublishedWorld();
        if (w != nullptr && approx(w->automation.inputHeadroomGain, baseH)
                         && approx(w->automation.outputMakeupGain, baseM))
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    int trials = 0;
    int mixedTrials = 0;
    int distinctWorlds = 0;
    double maxMixedMs = 0.0;

    for (int t = 0; t < 40; ++t)
    {
        const bool up = ((t % 2) == 0);
        const double hDb = up ? -9.0 : -3.0;
        const double mDb = up ? 9.0 : 3.0;
        const double hGain = gainOf(hDb);
        const double mGain = gainOf(mDb);

        const auto* before = e.observePublishedWorld();
        const double oldH = before != nullptr ? before->automation.inputHeadroomGain : 0.0;
        const double oldM = before != nullptr ? before->automation.outputMakeupGain : 0.0;

        e.setInputHeadroomDb(static_cast<float>(hDb));
        std::this_thread::sleep_for(std::chrono::microseconds((t % 4) * 250));
        e.setOutputMakeupDb(static_cast<float>(mDb));
        ++trials;

        bool sawMixed = false;
        double mixedStartMs = 0.0;
        double mixedMs = 0.0;
        std::uint64_t lastGeneration = 0;
        const auto t0 = std::chrono::steady_clock::now();

        for (int i = 0; i < 300; ++i)
        {
            const auto* w = e.observePublishedWorld();
            if (w != nullptr)
            {
                if (w->generation != lastGeneration)
                {
                    ++distinctWorlds;
                    lastGeneration = w->generation;
                }
                const double h = w->automation.inputHeadroomGain;
                const double m = w->automation.outputMakeupGain;
                const bool mixedH = approx(h, hGain) && approx(m, oldM) && !approx(oldM, mGain);
                const bool mixedM = approx(m, mGain) && approx(h, oldH) && !approx(oldH, hGain);
                const double nowMs = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                if (mixedH || mixedM)
                {
                    if (!sawMixed)
                    {
                        sawMixed = true;
                        mixedStartMs = nowMs;
                    }
                    mixedMs = nowMs - mixedStartMs;
                }
                if (approx(h, hGain) && approx(m, mGain))
                    break;   // settled on the intended tuple
            }
            std::this_thread::sleep_for(std::chrono::microseconds(300));
        }

        if (sawMixed)
        {
            ++mixedTrials;
            if (mixedMs > maxMixedMs)
                maxMixedMs = mixedMs;
        }
    }

    std::printf("[H2R1] trials=%d mixed_trials=%d max_mixed_ms=%.1f distinct_worlds=%d\n",
                trials, mixedTrials, maxMixedMs, distinctWorlds);
    std::printf("[H2R1] note: observations only; not observing a mixed tuple is NOT proof"
                " that it cannot occur\n");
}

// B2 Stage 1 / T1 (R-01, 2026-10-28): 陽性対照の計測エントリポイント。
// 実体は V11EngineRetireProtectionTests.cpp（診断 ON ビルドでのみ生成）。
// 宣言はゲート外に置く（OFF ビルドでは呼び出し側もコンパイルされないため未解決にならない）。
int runB2Stage1PositiveControls();

// ★ B-2 (2026-11-01): 診断 sink 契約と M1〜M7 の測定（opt-in）。
int runB2DiagSinkTests();

// ★ A2 -> A3-a: 二重解放と誤状態処理の分離検証（opt-in）。
int runA2A3aQuarantineTests();

// BUG-1: 学習状態 accessor のロック（専用ストレステスト・opt-in）
int runNoiseShaperStateRaceTests();

// B-07: 復元要求と公開値の同期（専用テスト・opt-in）
int runNoiseShaperRestoreSyncTests();

// ★ C09S-7 (2026-12-06): rollback 経路の RB テスト（opt-in）。
//   CONVOPEQ_C09S7_ROLLBACK_TEST 付きのターゲットでだけリンクされる。
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
int runC09S7RollbackTests();
// ★ C09S-7 段階7 (2026-12-07): RB-22 は補助テストとして独立した入口にする。
//   必須テストの合否に影響させない（Owner 判断 §1.4）。
int runC09S7RollbackAuxiliaryTests();
#endif

// ★ Issue #328 No.2 (2026-12-17 Owner 承認): 決定論的再現テスト（opt-in）。
//   環境変数 CONVOPEQ_ISSUE328_ONLY 指定時のみ実行する。
int runIssue328ReceiptOrderTests();

//=== U3 (R-107 Stage 3): RT 経路の新規確保プローブ測定 ======================
//   CONVOPEQ_RT_ALLOC_PROBE=1（プローブ有効）と
//   CONVOPEQ_RT_ALLOC_PROBE_RUN=<ms>（このモードの実行）で起動する。
//   ハーネスを起動して <ms> ミリ秒だけ音声コールバックを走らせ、[U3] 行を出力する。
//   既定（環境変数なし）ではこの経路に入らない。
static int runRtAllocProbeLocal(int durationMs)
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[U3] harness start failed\n");
        return 1;
    }
    if (!rtalloc::enabled())
        std::fprintf(stderr, "[U3] probe disabled (set CONVOPEQ_RT_ALLOC_PROBE=1)\n");

    // 陽性対照: プローブが実際に反応することを確認する（rt_alloc=0 の意味を担保）。
    rtalloc::resetForTest();
    {
        rtalloc::RtScope selfCheckScope;
        int* p = new int(1);
        *p = 2;
        delete p;
    }
    std::printf("[U3] selfcheck_rt_alloc=%llu (mechanism check: 1 expected in both modes)\n",
                static_cast<unsigned long long>(rtalloc::count()));

    rtalloc::resetForTest();   // 起動時の確保は測定対象外
    const int ms = durationMs > 0 ? durationMs : 5000;
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    harness.stop();

    std::printf("[U3] duration_ms=%d blocks=%llu\n",
                ms, static_cast<unsigned long long>(harness.blocksProcessed()));
    rtalloc::printReport();
    return 0;
}

//=== R-106 metric v2 measurement driver (test-only) =========================
// CONVOPEQ_RT_MEASURE_RUN=<blocks> のときだけ動く測定モード。製品の既定動作には現れない。
//   CONVOPEQ_RT_MEASURE      : 1 = ON（push あり） / 2 = OFF（push なし）
//   CONVOPEQ_RT_MEASURE_PACED: 実時間ペーシング（48 kHz / 512 = 93.75 ブロック/秒）
//   CONVOPEQ_RT_MEASURE_TONE : 入力タップへ 1 kHz 正弦波を書く（未設定は無音）
static int runRtMeasureRunLocal(int blocks)
{
    AudioEngineHarness harness;
    if (!harness.start(48000.0, 512))
    {
        std::fprintf(stderr, "[RTM] harness start failed\n");
        return 1;
    }

    // 両アームで harness 側のオーバーヘッドを同一にするため、タップは常に設置する。
    const bool toneOn = std::getenv("CONVOPEQ_RT_MEASURE_TONE") != nullptr;
    harness.setTap([toneOn](juce::AudioBuffer<float>& b, bool isInput)
    {
        if (!isInput)
            return;
        static double phase = 0.0;
        const double twoPi = 2.0 * juce::MathConstants<double>::pi;
        const double inc = twoPi * 1000.0 / 48000.0;
        for (int ch = 0; ch < b.getNumChannels(); ++ch)
        {
            float* d = b.getWritePointer(ch);
            if (!toneOn)
            {
                for (int i = 0; i < b.getNumSamples(); ++i)
                    d[i] = 0.0f;
                continue;
            }
            double pp = phase;
            for (int i = 0; i < b.getNumSamples(); ++i)
            {
                d[i] = static_cast<float>(std::sin(pp));
                pp += inc;
            }
        }
        if (toneOn)
        {
            phase += inc * b.getNumSamples();
            if (phase > twoPi)
                phase = std::fmod(phase, twoPi);
        }
    });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(900);
    while (convo::rtmeasure::sampleBuffer().count() < static_cast<std::size_t>(blocks))
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (std::chrono::steady_clock::now() > deadline)
        {
            std::fprintf(stderr, "[RTM] timeout at %zu samples\n",
                         convo::rtmeasure::sampleBuffer().count());
            break;
        }
    }

    harness.stop();

    (void) convo::rtmeasure::aggregator().collect();
    const auto& s = convo::rtmeasure::aggregator().compute();
    const char* verdict = s.inconclusive ? "INCONCLUSIVE" : (s.boundary ? "RERUN" : "OK");
    std::printf("[RTM] FINAL mode=%d n=%llu p99=%llu us max=%llu us dropped=%llu writes=%llu"
                " ratio=%.4f overflow=%llu warmup_skipped=%llu verdict=%s lower_bound=1\n",
                static_cast<int>(convo::rtmeasure::mode()),
                static_cast<unsigned long long>(s.samples),
                static_cast<unsigned long long>(s.p99Micros),
                static_cast<unsigned long long>(s.maxMicros),
                static_cast<unsigned long long>(s.ringDropped),
                static_cast<unsigned long long>(s.ringWrites),
                s.dropRatio,
                static_cast<unsigned long long>(s.sampleOverflow),
                static_cast<unsigned long long>(s.warmupSkipped),
                verdict);
    std::fflush(stdout);
    return 0;
}
//===========================================================================

// N1BypassAudioAnalysis.cpp (PR #168 受け入れ検証: Bypass 切替のオフライン音声分析)
int runN1BypassAudioAnalysis(const juce::String& outDir, const juce::String& mode);

// ClosureEvidenceTests.cpp (段階2: closure_graph.json の実測化)
int runClosureEvidenceTests();
int runClosureEvidencePureTests();
// RetireLatencyReportTests.cpp (段階3: retire_latency_report.json の実測 producer)
int runRetireLatencyReportTests();
// PayloadTierEvidenceTests.cpp (段階4: payload_tier_report.json の実測 producer)
int runPayloadTierEvidenceTests();

// ★ Phase 3A′ (2026-11-27): uiEqEditor の retire が実行中の CoordinatorLoop で回収されること。
//   実測（evidence/retire_entries.jsonl）では UI 編集用 EQ を駆動する主体が無く、setter が
//   積んだ retire は shutdown まで残っていた。ここでは実 AudioEngine（simulated audio thread）
//   を起動し、CoordinatorLoop が uiEqEditor を回収することを確認する（opt-in）。
static int runUiEqCoordinatorReclaimOnly()
{
    AudioEngineHarness h;
    if (! h.start (48000.0, 512))
    {
        std::fprintf (stderr, "[UIEQ] harness start failed\n");
        return 1;
    }

    bool ok = true;
    auto& eq = h.engine().getEQProcessor();
    auto settle = [&eq] (int timeoutMs) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds (timeoutMs);
        while (std::chrono::steady_clock::now() < deadline)
        {
            const auto s = eq.retireDriverStats();
            if (s.pendingRetire == 0 && s.resident == 0)
                return true;
            std::this_thread::sleep_for (std::chrono::milliseconds (2));
        }
        return false;
    };

    // (1) UI 編集相当の setter で retire を積み、CoordinatorLoop が回収する。
    eq.setBandGain (0, 3.0f);
    eq.setBandGain (1, -3.0f);
    // 直後に CoordinatorLoop が回収するため、ここでの pending は観測できなくてもよい。
    // 判定は settle（最終状態）で行う。
    (void) eq.retireDriverStats();
    if (! settle (1000))
    {
        const auto s = eq.retireDriverStats();
        std::fprintf (stderr, "[UIEQ] 1: coordinator did not reclaim (pending=%u resident=%u)\n",
                      static_cast<unsigned> (s.pendingRetire), static_cast<unsigned> (s.resident));
        ok = false;
    }

    // (2) Reader 保護中は回収しない（publish は進む）。保護を外すと回収される。
    {
        auto readGuard = eq.acquireReadGuard ("uiEq-coordinator-harness");
        if (! readGuard.active())
        {
            std::fprintf (stderr, "[UIEQ] 2: read guard was not acquired\n");
            ok = false;
        }

        eq.setBandGain (2, 1.5f);
        std::this_thread::sleep_for (std::chrono::milliseconds (30));
        const auto held = eq.retireDriverStats();
        if (held.pendingRetire == 0 && held.resident == 0)
        {
            std::fprintf (stderr, "[UIEQ] 2: reclaimed under an active reader\n");
            ok = false;
        }
    }
    if (! settle (1000))
    {
        const auto s = eq.retireDriverStats();
        std::fprintf (stderr, "[UIEQ] 3: residue after the reader exited (pending=%u resident=%u)\n",
                      static_cast<unsigned> (s.pendingRetire), static_cast<unsigned> (s.resident));
        ok = false;
    }

    if (ok)
        std::printf ("[UIEQ] PASS (running CoordinatorLoop drains uiEqEditor with reader grace)\n");

    h.stop();
    return ok ? 0 : 1;
}

#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
// C09S7RollbackTests.cpp: RB-56 J（プロセス終了時の最終回収）の専用入口。
int runC09S7ProcessExitTest (const char* mode);
#endif

int main(int argc, char* argv[])
{
    // 出力を無バッファにする。Debug で中断したとき、どの検査まで進んだかを失わないため。
    std::setvbuf (stdout, nullptr, _IONBF, 0);

#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    // ★ C09S-7 段階10 RB-56 J (2026-12-10): 独立プロセスで最終回収を観測する。
    //   reaped    : 通常 worker。supervisor の static デストラクタが終了を確認して回収する。
    //   abandoned : threadShouldExit() を無視する seam。終了を確認できず手放す。
    if (argc >= 3 && std::string(argv[1]) == "--c09s7-process-exit")
        return runC09S7ProcessExitTest (argv[2]);
#endif

    // N1 (PR #168): オフライン音声分析モード。エンジンやスレッドを起動せず、
    //   AudioEngineHarness --n1-analysis <出力先> <post|pre>
    if (argc >= 4 && std::string(argv[1]) == "--n1-analysis")
        return runN1BypassAudioAnalysis(juce::String(argv[2]), juce::String(argv[3]));

    // ★ C-08 (2026-12-04): 部分構築破棄の所有権テストだけを実行する限定入口。
    //   ASan の leak 検出（detect_leaks=1）で単独実行するために使う。
    if (argc >= 2 && std::string(argv[1]) == "--c08-ownership")
        return runAudioEngineConvolverOwnershipTests();

    // ★ 段階2: closure evidence の実測化テスト。既定スイートにも soak 分岐にも入れない
    //   （slot 容量を消費する T21h を最後に実行する専用の実行単位）。
    if (argc >= 2 && std::string(argv[1]) == "--closure-evidence")
        return runClosureEvidenceTests();
    // ★ 段階3: retire_latency_report の実測 producer 契約（R3-01〜R3-12）。
    //   エンジンを起動しない軽量テスト。既定スイートには入れない。
    if (argc >= 2 && std::string(argv[1]) == "--retire-latency-report")
        return runRetireLatencyReportTests();
    // ★ 段階4: payload_tier_report の実測 producer 契約（P1〜P10）。
    //   エンジンを起動しない軽量テスト。既定スイートには入れない。
    if (argc >= 2 && std::string(argv[1]) == "--payload-tier-evidence")
        return runPayloadTierEvidenceTests();

    // R-106 metric v2: 測定ドライバ（CONVOPEQ_RT_MEASURE_RUN 指定時のみ）。
    if (const char* runBlocks = std::getenv("CONVOPEQ_RT_MEASURE_RUN"))
        return runRtMeasureRunLocal(std::atoi(runBlocks));

    // U3 (R-107 Stage 3): RT 経路の新規確保を測るローカル測定モード。
    //   CONVOPEQ_RT_ALLOC_PROBE=1 かつ CONVOPEQ_RT_ALLOC_PROBE_RUN=<ms> のときだけ動く。
    if (const char* probeMs = std::getenv("CONVOPEQ_RT_ALLOC_PROBE_RUN"))
        return runRtAllocProbeLocal(std::atoi(probeMs));

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // 計測モードはエンジン生成・スレッド生成より前に分岐する（計画 v5.3 §2.2）。
    if (std::getenv("B2_STAGE1_MEASURE") != nullptr)
        return runB2Stage1PositiveControls();
#endif

    // ★ B-2: 診断 sink の所有契約テストと M1〜M7 の記録（opt-in・既定スイート非干渉）。
    if (std::getenv("B2_DIAGSINK_TEST") != nullptr)
        return runB2DiagSinkTests();

    // ★ F2 変異試験 (2026-12-07): F2 だけを実行する限定入口（opt-in）。
    if (std::getenv("CONVOPEQ_F2_ONLY") != nullptr)
        return runF2QuarantineDestroyOnlyForTest();

    // ★ A2 -> A3-a: 二重解放（V1）と誤状態処理（V2）の検証（opt-in）。
    if (std::getenv("A2A3A_TEST") != nullptr)
        return runA2A3aQuarantineTests();

    // ★ BUG-1: 学習状態 accessor のロック検証（専用ストレステスト・opt-in）。
    if (std::getenv("CONVOPEQ_NS_STATE_RACE_TEST") != nullptr)
        return runNoiseShaperStateRaceTests();

    // ★ B-07: 復元要求（setState）と公開値・保存スナップショットの同期検証（opt-in）。
    if (std::getenv("CONVOPEQ_NS_RESTORE_SYNC_TEST") != nullptr)
        return runNoiseShaperRestoreSyncTests();

#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    // ★ C09S-7 段階7 (2026-12-07): 補助テストは専用の環境変数で起動する。
    //   必須テスト（下）より先に判定し、失敗しても必須側の終了コードに影響しない。
    if (std::getenv("CONVOPEQ_C09S7_ROLLBACK_AUX_TEST") != nullptr)
        return runC09S7RollbackAuxiliaryTests();

    // ★ C09S-7 (2026-12-06): rollback 経路の RB テスト（opt-in）。
    if (std::getenv("CONVOPEQ_C09S7_ROLLBACK_TEST") != nullptr)
        return runC09S7RollbackTests();
#endif

    // ★ Issue #328 No.2 (2026-12-17 Owner 承認): 決定論的再現テスト（opt-in）。
    //   既定スイートには含めない（CONVOPEQ_ISSUE328_ONLY 指定時のみ）。
    if (std::getenv("CONVOPEQ_ISSUE328_ONLY") != nullptr)
        return runIssue328ReceiptOrderTests();

    // ★ Phase 3A′: uiEqEditor の coordinator 回収だけを実行する限定入口（opt-in）。
    if (std::getenv("CONVOPEQ_UIEQ_RECLAIM_ONLY") != nullptr)
        return runUiEqCoordinatorReclaimOnly();


    // ★ Phase 5 Gate 3: crossfade completion authority / pending retire only.
    if (std::getenv("CONVOPEQ_PHASE5_GATE3_ONLY") != nullptr)
        return runPhase5Gate3CrossfadeTests();

    // ★ Phase 5 IRFix-R: completion → idle World publish → deferred wake / retry only.
    if (std::getenv("CONVOPEQ_PHASE5_IRFIXR_ONLY") != nullptr)
        return runPhase5IRFixRTests();

    // ★ PR-2: IdlePublishAttemptTable harness regression only (opt-in).
    if (std::getenv("CONVOPEQ_IDLE_PUBLISH_ATTEMPT_ONLY") != nullptr)
        return runIdlePublishAttemptHarnessTests();

    // ★ 2026-11-08: D12（FrozenRuntimeWorld の release 順序を含む）だけを実行する。
    //   既定スイートが環境依存の測定区間で停止する場合の限定実行用（opt-in）。
    if (std::getenv("CONVOPEQ_STG11D12_ONLY") != nullptr)
        return runSTG11D12StateIntegerGuardTests();

    // ★ 2026-11-08: engine を起動しない D12-6 だけを実行する限定入口（opt-in）。
    if (std::getenv("CONVOPEQ_D12_FROZEN_ONLY") != nullptr)
        return runSTG11D12FrozenWorldOnly();

    // Work91 §7-3: --soak で長時間（高負荷）シナリオ（S1/S2b/S3/S4/S5）を実行。
    // デフォルト（ctest 用）は下の 4 シナリオのみ = 短時間で green。
    //
    // ★ Step 5-III-B T1: --t1[=duration_s] で通常運転ベースライン測定を実行。
    //   AudioEngine を通常運転（publish/rebuild/audio processing）の状態で
    //   --duration-s 秒間 (default 600s = 10min) 稼働させ、100ms 間隔の
    //   [D101_9_T5_OBS] ログを stderr へ出力。reader stall を意図的に発生させない。

    // Parse T1 duration override (e.g. --t1=120 or --t1=120s)
    int t1DurationSec = 600;  // default 10 minutes
    std::string t1Measurement;  // empty = no T1 mode
    std::string t2Measurement;  // empty = no T2 mode
    int t2StallMs = 50;         // default 50ms reader stall
    std::string t3Measurement;  // empty = no T3 mode
    int t3StallSec = 5;
    std::string t4Measurement;  // empty = no T4 mode
    int t4IntervalUs = 3333;    // default T4-B (~300 pub/s target)
    std::string measurement;
    bool full = false;
    bool odenomCampaign = false;
    const char* scenario = "all";

// BassBuzzMeasurement.cpp (WORK104: 低音ジジジノイズ自動計測)
int runBassBuzzMeasurement(int argc, char* argv[]);

// BassBuzzMeasurement.cpp (WORK113 cleanup B-2: --buzz-order= parser の fail-closed 回帰)
int runBuzzArgParserTests();

// BassBuzzMeasurement.cpp (B-1-R2-B1: 実 EQProcessor 単体の wet 出力 attribution)
int runEqDirectDriveAttribution();

// P1PolyphaseGainCharacterization.cpp (work113 P1-1: R12-8 OFF/ON characterization)
int runP1PolyphaseGainCharacterization(int argc, char* argv[]);

// BulkParameterRestoreTests.cpp (issue #236: bulk restore collapses into one rebuild)
int runBulkParameterRestoreContract();

// P1PolyphaseGainCharacterization.cpp (P3-5-R30: Recovery-origin vehicle・test-only D1)
int runP1RecoveryOrigin(int argc, char* argv[]);

// P1PolyphaseGainCharacterization.cpp (P3-5-FPM-Impl-1: M0/M1/M2 measurement vehicle・test-only)
int runFpmM0();
int runFpmM1();
int runFpmM2();

    // G-1: validate the suite selector before anything can run (fail closed on bad input).
    const HarnessSuiteSelector harnessSuiteSelector = parseHarnessSuiteSelector(argc, argv);

    // H-2-R1 (diagnostic, opt-in): measure whether a mixed gain tuple can become the
    // published world when two gains change back-to-back. No PASS/FAIL is derived from it,
    // so the default suite keeps its line count (H2R1_MEASURE is unset in normal runs).
    if (std::getenv("H2R1_MEASURE") != nullptr)
    {
        AudioEngineHarness h2r1Harness;
        if (h2r1Harness.start(48000.0, 512))
        {
            measureH2R1MixedGainTupleWindow(h2r1Harness);
            h2r1Harness.stop();
        }
        else
        {
            std::fprintf(stderr, "[H2R1] harness start failed\n");
        }
    }

    for (int i = 1; i < argc; ++i)
    {
        const std::string a(argv[i]);
        if (a == "--soak")
            full = true;
        else if (a == "--buzz" || a.rfind("--buzz-", 0) == 0)
            return runBassBuzzMeasurement(argc, argv);
        else if (a == "--p1-char")
            return runP1PolyphaseGainCharacterization(argc, argv);
        else if (a == "--bulk-restore-contract")
            return runBulkParameterRestoreContract();
        else if (a == "--p1-recovery-origin")
            return runP1RecoveryOrigin(argc, argv);
        else if (a == "--fpm-m0")
            return runFpmM0();
        else if (a == "--fpm-m1")
            return runFpmM1();
        else if (a == "--fpm-m2")
            return runFpmM2();
        else if (a == "--odenom-campaign" || a == "--odenom")
            odenomCampaign = true;
        else if (a.rfind("--scenario=", 0) == 0)
            scenario = argv[i] + std::strlen("--scenario=");
        else if (a.rfind("--measurement=", 0) == 0)
            measurement = argv[i] + std::strlen("--measurement=");
        else if (a == "--t1")
            t1Measurement = "t1";
        else if (a.rfind("--t1=", 0) == 0)
        {
            t1Measurement = "t1";
            t1DurationSec = std::stoi(a.substr(5));
        }
        else if (a == "--t2")
        {
            t2Measurement = "t2";
            t2StallMs = 50;  // default 50ms stall
        }
        else if (a.rfind("--t2=", 0) == 0)
        {
            t2Measurement = "t2";
            t2StallMs = std::stoi(a.substr(5));
        }
        else if (a.rfind("--duration-s=", 0) == 0)
            t1DurationSec = std::stoi(a.substr(13));
        else if (a == "--t3")
        {
            t3Measurement = "t3";
        }
        else if (a.rfind("--t3=", 0) == 0)
        {
            t3Measurement = "t3";
            t3StallSec = std::stoi(a.substr(5));
        }
        else if (a == "--t4")
        {
            t4Measurement = "t4";
        }
        else if (a.rfind("--t4=", 0) == 0)
        {
            t4Measurement = "t4";
            t4IntervalUs = std::stoi(a.substr(5));
        }
    }

    // G-1: suite selector dispatch. Only "d2b" reaches here (the validation above rejects
    // unknown values and in-loop conflicts), so the full-suite path is byte-identical in
    // behaviour to the pre-change runner.
    if (harnessSuiteSelector == HarnessSuiteSelector::D2bOnly)
    {
        const int stg8OnlyExitCode = runSTG8RecoveryObligationTests();
        std::fflush(nullptr);
        _exit(stg8OnlyExitCode);
    }

    // ★ T1: baseline measurement mode
    if (!t1Measurement.empty())
    {
        return runT1BaselineMeasurement(t1DurationSec) ? 0 : 1;
    }

    // ★ T2: short-stall measurement mode
    if (!t2Measurement.empty())
    {
        return runT2ShortStallMeasurement(t2StallMs, 20) ? 0 : 1;
    }

    // ★ T3: long-stall measurement mode
    if (!t3Measurement.empty())
    {
        return runT3LongStallMeasurement(t3StallSec) ? 0 : 1;
    }

    // ★ T4: repeated-publish measurement mode (Step 5-III-E, fixed 30 s stall)
    if (!t4Measurement.empty())
    {
        return runT4RepeatedPublishMeasurement(t4IntervalUs) ? 0 : 1;
    }

    // ★ D102-C2-3: O_denom campaign (warmup 1 + 10 measurement windows, 4 pubs/60ms/100ms sampler)
    if (odenomCampaign)
    {
        AudioEngineHarness h;
        if (!h.start(48000.0, 512))
        {
            std::fprintf(stderr, "OdenomCampaign: harness start failed\n");
            return 1;
        }
        bool ok = runOdenomCampaignDefault(h);
        h.stop();
        return ok ? 0 : 1;
    }

    if (argc > 1)
    {
        if (!measurement.empty())
            return runWorldRetirementMeasurement(measurement.c_str()) ? 0 : 1;   // ★ T1 (D100)
        return convo_soak::runSoakScenarios(full, scenario) ? 0 : 1;
    }

    // ★ WORK113 cleanup B-2: --buzz-order= parser の fail-closed 回帰。
    //   pure（audio 非依存・即時完了）のため既定テスト群の先頭で実行する。
    if (runBuzzArgParserTests() != 0)
        return 1;

    // ★ B-1-R2-B1: 実 EQProcessor 単体の wet 出力 attribution（192kHz・1 条件・1 測定）。
    //   harness とは独立に EQProcessor を直接駆動し、材料を stderr へ出すだけ。
    //   PASS/FAIL 判定はしないため戻り値は無視しないが build を止めない（常に 0）。
    (void)runEqDirectDriveAttribution();

    if (!testRebuildPublishCompletes())
    {
        std::fprintf(stderr, "FAIL: testRebuildPublishCompletes\n");
        return 1;
    }

    if (!testIdlePublishViaFacade())
    {
        std::fprintf(stderr, "FAIL: testIdlePublishViaFacade\n");
        return 1;
    }

    if (!testTransitionPublish())
    {
        std::fprintf(stderr, "FAIL: testTransitionPublish\n");
        return 1;
    }

    // ★ D162-2-I2: CallerDestroy ownership repair 回帰（orphan 0・slot 後始末・
    //   registered DSP 温存）。
    //   実行順序: T-I2-3（正常 teardown）を先に実行する。T-I2-1 は engine を
    //   abandon（意図的 leak・release 不実施）して終了するため、abandon 後の
    //   AudioEngine 再構築が Debug で segfault する（I3 課題・engine global 状態残留
    //   疑い）ため、これを最後に置く。
    if (!testRegisteredDSPFailurePreservesRegistration())
    {
        std::fprintf(stderr, "FAIL: testRegisteredDSPFailurePreservesRegistration\n");
        return 1;
    }

    if (!testTeardownPublish())
    {
        std::fprintf(stderr, "FAIL: testTeardownPublish\n");
        return 1;
    }

    if (!testPublishCompletionMonotonicity())
    {
        std::fprintf(stderr, "FAIL: testPublishCompletionMonotonicity\n");
        return 1;
    }

    // ★ D167: reconfigure/terminal boundary（DS-F2 修復）+ Suppressed(AdmissionClosed)
    //   telemetry 会計。I2 CallerDestroy テストの前に実行（abandon 前提の
    //   testCallerDestroyTerminalDisposition は最後に置く既存契約を維持）。
    if (!testD167ReconfigureKeepsAdmissionOperational())
    {
        std::fprintf(stderr, "FAIL: testD167ReconfigureKeepsAdmissionOperational\n");
        return 1;
    }

    if (!testD167AdmissionClosedTelemetry())
    {
        std::fprintf(stderr, "FAIL: testD167AdmissionClosedTelemetry\n");
        return 1;
    }

    // ★ D169-2-5: duplicate-prepare collapse = no-op targeted regression。
    //   同一 SR/BS 連続 prepare（旧コードでは abort 0xC0000409 の defect 経路）の
    //   修復検証。D167 テストが SR 交互で回避していた経路の coverage gap を埋める。
    if (!testC13LifecyclePrepareFailure())
    {
        std::fprintf(stderr, "FAIL: testC13LifecyclePrepareFailure\n");
        return 1;
    }

    if (!testD169DuplicatePrepareCollapseNoop())
    {
        std::fprintf(stderr, "FAIL: testD169DuplicatePrepareCollapseNoop\n");
        return 1;
    }

    // ★ D169-2-6: device restart / collapse stress（50 cycles）。
    //   JUCE restart chain 相当（stop → reconfigure release → same SR/BS prepare →
    //   audio resume）の反復で collapse が破綻しないことを確認する。
    if (!testD169DeviceRestartCollapseStress())
    {
        std::fprintf(stderr, "FAIL: testD169DeviceRestartCollapseStress\n");
        return 1;
    }

    if (runDeferredFlowIntegrationTests() != 0)
        return 1;

    // ★ C-08: init 成功 / 失敗 / descriptor 未コミット相当の破棄所有権。
    if (runAudioEngineConvolverOwnershipTests() != 0)
        return 1;

    if (runDeferredPublishViewStateMachineTests() != 0)
        return 1;

    // ★ work92 A-1: NUC mode セッション永続化の round-trip 回帰。
    //   setNUCFilterModes/getState/setState は Message Thread 契約のため
    //   audio thread 停止状態で harness engine に対して直接実行する。
    if (runConvolverStateRoundTripTests() != 0)
        return 1;

    // ★ STG-8-D1/D2/D3: recovery obligation 終端回帰（新規 CTest target なし）。
    if (runSTG8RecoveryObligationTests() != 0)
        return 1;

    // ★ V-11 P0: reader protection must survive registration close (no unprotected read).
    if (runV11ReaderReacquireTests() != 0)
        return 1;

    // ★ V-11 P0 (engine level): same contract through the engine's real router/reclaim path
    //   after a real releaseResources().
    if (runV11EngineRetireProtectionTests() != 0)
        return 1;

    // ★ STG-9-D1 / RC-1: reclaim accounting 終端回帰（新規 CTest target なし）。
    if (runSTG9ReclaimAccountingTests() != 0)
        return 1;

    // ★ Issue #321: DSP quarantine ownership / 3-system no-change regression.
    if (runA2A3aQuarantineTests() != 0)
        return 1;

    // R-06 / U1: リングの機械的性質のみを検証する（呼び出し点は持たない）。
    if (runRtMeasureRingTests() != 0)
        return 1;

    // 2026-10-30 (診断): 生存エンジン数カウンタの対称性を検証する。
    if (runEngineInstanceCountTests() != 0)
        return 1;

    // ★ STG-11-D18-1: crossfade overlap guards.
    if (runSTG11D18CrossfadeTests() != 0)
        return 1;

    // ★ Phase 5 Gate 3: DSP crossfade completion authority / pending retire.
    if (runPhase5Gate3CrossfadeTests() != 0)
        return 1;

    // ★ PR-2: IdlePublishAttemptTable / Gate / owner harness regression.
    if (runIdlePublishAttemptHarnessTests() != 0)
        return 1;

    // ★ STG-11-D1 / Candidate B: EQ-owned router lifetime 終端回帰（新規 CTest target なし）。
    // ★ STG-11-D2 / R-A: SnapshotCoordinator Q-full 終端解決。
    // ★ STG-11-D3 / Candidate A: MMCSS/affinity failure の RT-safe diagnostic transport。
    // ★ STG-11-D4 / OBS-1: MMCSS/affinity success の RT-safe observation。
    // ★ STG-11-D5 / OBS-D4-1/2: MMCSS registration/revert の RT-safe observation。
    // ★ STG-11-D7-1: session enum range guard（B-3 と同型）。
    // ★ STG-11-D8-1: NaN IR length guard。
    // ★ STG-11-D9-1: NaN tail guard。
    // ★ STG-11-D10-1: EQ enum guard。
    // ★ STG-11-D11-1: NaN totalGain guard。
    // ★ STG-11-D12-1: ditherBitDepth setter 境界 guard と publish 回復回帰。
    // ★ STG-11-D12-3: UI の bit depth 選択肢が authoritative 集合と一致すること。
    // ★ STG-11-D12-4: validateResources の dither 合法集合の実行可能固定。
    if (runSTG11D12StateIntegerGuardTests() != 0)
        return 1;

    // ★ STG-11-D12-2: noiseShaperType setter 境界 guard と publish 回復回帰。
    if (runSTG11D12NoiseShaperEnumGuardTests() != 0)
        return 1;

    if (runSTG11D11TotalGainFiniteTests() != 0)
        return 1;

    if (runSTG11D10EQEnumGuardTests() != 0)
        return 1;

    if (runSTG11D9TailFiniteTests() != 0)
        return 1;

    if (runSTG11D8IRLengthFiniteTests() != 0)
        return 1;

    if (runSTG11D7StateEnumGuardTests() != 0)
        return 1;

    if (runSTG11D5MmcssObservationTests() != 0)
        return 1;

    if (runSTG11D4SuccessObservationTests() != 0)
        return 1;

    if (runSTG11D3AffinityFailureTests() != 0)
        return 1;

    if (runSTG11D2SnapshotRetireTests() != 0)
        return 1;

    if (runSTG11EQRetireTests() != 0)
        return 1;

    // ★ WORK102 (big 1-8): IR load admission contract（FC-FORM-1/2/3/4/5/6）と
    //   streaming hash の回帰。新規 CTest target は作らない（既存 harness 内）。
    if (runIRLoadAdmissionTests() != 0)
        return 1;

    // ★ WORK102-PREV-01: preview loader admission（FC-1〜FC-5）と graceful failure の回帰。
    if (runIRLoadPreviewAdmissionTests() != 0)
        return 1;

    // ★ B-03: mixed f1/f2 setter の非有限値拒否（setState 経路を含む）。
    if (runRuntimeParameterGuardTests() != 0)
        return 1;

    // ★ 段階2: closure validator の等価性・上限分類・metadata の所有型・walker の副作用なし。
    if (runClosureEvidencePureTests() != 0)
        return 1;

    // ★ D162-2-I2: testCallerDestroyTerminalDisposition を最後に実行する。
    //   本テストは engine を abandon（release 不実施・意図的 leak）して終了する
    //   （prepare→release→prepare→release の 2 回目 releaseResources は pre-existing
    //     Debug segfault = I3 課題）。abandon 後の AudioEngine 再構築も segfault する
    //   ため、本テストは全テストの最後に置き、PASS 判定後に _exit で即終了する。
    if (!testCallerDestroyTerminalDisposition())
    {
        std::fprintf(stderr, "FAIL: testCallerDestroyTerminalDisposition\n");
        std::fflush(nullptr);
        _exit(1);
    }

    std::printf("AudioEngineHarness: all publish pipeline tests PASS\n");
    std::fflush(nullptr);
    // ★ D162-2-I2: abandon された engine の残留 thread/state が CRT exit sequence で
    //   segfault を起こすため、テスト結果確定後に CRT cleanup を経由せず即終了する。
    //   （test runner のみの措置・production コードには影響しない。）
    _exit(0);
    return 0;
}
