//============================================================================
// MainApplication.cpp ── v0.5.3 → v2.1 (Intel IPP 初期化追加)
//
// アプリケーション起動・終了実装
// JUCE_CREATE_APPLICATION マクロが main() を自動生成する
//
// ■ プログラム一般共通事項:
//   - Framework: JUCE V8.0.12
//   - ASIO: シングルクライアント対応 (BRAVO-HD, ASIO4ALL等) を考慮し、ブラックリスト機能を実装
//   - スタンドアローンアプリ (VST3等ではない) として設計
//   - 構造化例外処理 (SEH) 不使用
//
// ■ v2.1 変更点:
//   - #include <ipp.h> を追加
//   - initialise() 内に ippInit() を追加
//     MKL 設定ブロックの直後に配置し、Audio Thread 到達前に
//     IPP CPU ディスパッチテーブルの確定を保証する。
//============================================================================
#include "MainApplication.h"
#include "AppDataRoot.h"       // ★ Phase 4E: 設定ルートの単一解決点
#include "MainWindow.h"
#include "MKLRealTimeSetup.h"
#include "CpuFeatureCheck.h" // ★ [P0-1] AVX2 ランタイム検出
#include "audioengine/ISREvidenceExporter.h"
#include "audioengine/ISRDebugRuntime.h" // ★ work88: --verify-runtime-evidence（CI runtime evidence モード）

#include <xmmintrin.h>
#include <pmmintrin.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>

#include <mkl.h>
#include <ipp.h>    // [v2.1] ippInit() の宣言 (IPP CPU ディスパッチ初期化)

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <mmsystem.h>
#include <timeapi.h>
#pragma comment(lib, "winmm.lib")
#include <processthreadsapi.h> // For disabling efficiency mode
#include "learner/LearnedStateMigration.h"

// Windows 11 Efficiency Mode (EcoQoS) API definitions for older SDKs
#ifndef PROCESS_POWER_THROTTLING_CURRENT_VERSION
 #define PROCESS_POWER_THROTTLING_CURRENT_VERSION 1
 #define PROCESS_POWER_THROTTLING_EXECUTION_SPEED 0x1
 typedef struct _PROCESS_POWER_THROTTLING_STATE {
    ULONG Version;
    ULONG ControlMask;
    ULONG StateMask;
 } PROCESS_POWER_THROTTLING_STATE, *PPROCESS_POWER_THROTTLING_STATE;
 // ProcessPowerThrottling = 4
 #define ProcessPowerThrottling (static_cast<PROCESS_INFORMATION_CLASS>(4))
#endif
#endif

namespace
{
// ★ Live evidence: プロセス内の単調時計（証拠の startedAtNs / emittedAtNs に使う）
std::uint64_t steadyNowNs() noexcept
{
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

// ★ Live evidence: 実行識別子（CI のスクリプトが 1 実行ごとに一意な値を渡す）
std::string runtimeRunIdFromEnv()
{
    if (const char* value = std::getenv("CONVO_ISR_RUNTIME_RUN_ID");
        value != nullptr && value[0] != '\0')
    {
        return std::string(value);
    }

    return {};
}

// ★ Live evidence: 終了コード（fail-closed）
constexpr int kLiveExitOk = 0;              // 実 Runtime の観測値を証拠化できた
constexpr int kLiveExitNoRuntime = 2;       // フラグ単独（Runtime を回していない）
constexpr int kLiveExitEvidenceFailed = 3;  // 実行したが証拠化に失敗（callback 0・書込失敗など）
} // namespace

void MainApplication::initialise(const juce::String& commandLine)
{
    // ★ [P0-1] AVX2 ランタイムチェック（非対応 CPU はここで終了）
    if (!convo::checkAVX2SupportAndWarn())
    {
        juce::Logger::writeToLog("[P0-1] AVX2 非対応 CPU - 起動中断");
        juce::JUCEApplicationBase::quit();
        return;
    }

    // ★ work88（CI runtime evidence モード）: `--verify-runtime-evidence` CLI オプション。
    //   isr-run-runtime-evidence.ps1 が `ConvoPeq.exe --verify-runtime-evidence` で起動し、
    //   EvidenceExporter が evidence/（current_path()/evidence）に runtime エビデンス
    //   （evidence_manifest.json generationMode=runtime + artifact 群）を生成する。
    //   GUI は起動せず、生成後に即終了する（isr-run-runtime-evidence.ps1 の
    //   Wait-Process -Timeout 20 前提。生成物は isr-verify-evidence-provenance.ps1 が
    //   runtime モードで検証する）。
    // ★ Live evidence: `--verify-runtime-evidence-live`
    //   実 Runtime（AudioEngine）を回したうえで、その観測値を証拠化する。
    //   既存の `--verify-runtime-evidence`（Exporter 単体呼び出し）とは別モードであり、
    //   既存モードの意味は変更しない。
    //   実 Runtime を回すために `--cli-run` と `--cli-exit-ms <ms>` の併用を必須とする。
    //   単独指定は Runtime を回さないため、証拠を作らずに失敗終了する（exit 2）。
    if (commandLine.contains("--verify-runtime-evidence-live"))
    {
        const bool hasCliRun = commandLine.contains("--cli-run");
        const bool hasExitMs = commandLine.contains("--cli-exit-ms");

        if (! hasCliRun || ! hasExitMs)
        {
            juce::Logger::writeToLog("[verify-runtime-evidence-live] requires --cli-run and --cli-exit-ms; "
                                     "no runtime was executed (exit=2)");
            juce::JUCEApplicationBase::setApplicationReturnValue(kLiveExitNoRuntime);
            juce::JUCEApplicationBase::quit();
            return;
        }

        liveRuntimeEvidenceRequested = true;
        liveStartedAtNs = steadyNowNs();
        // ★ B-11 A-3: 実測証跡モード。このプロセスだけ HB 証跡・違反レポート・全 artifact を
        //   Release でも出力する（通常の Release 起動では有効化しない）。終了時に解除する。
        convo::isr::setForceEvidenceEmission(true);
        juce::Logger::writeToLog("[verify-runtime-evidence-live] armed: runId="
                                 + juce::String(runtimeRunIdFromEnv())
                                 + " startedAtNs="
                                 + juce::String(static_cast<juce::int64>(liveStartedAtNs)));
    }

    if (! liveRuntimeEvidenceRequested && commandLine.contains("--verify-runtime-evidence"))

    {
        convo::isr::EvidenceExporter evidenceExporter;
        evidenceExporter.exportEvidence(nullptr, 0);
        juce::Logger::writeToLog("[verify-runtime-evidence] runtime evidence exported");
        juce::JUCEApplicationBase::quit();
        return;
    }

    // ★ Phase 4E: 解決されたアプリケーションデータルートを表示するだけのモード。
    //   ディレクトリを作らない（実 APPDATA に副作用を出さない）ため、隔離検証で使う。
    if (commandLine.contains("--print-appdata-root"))
    {
        const auto root = convo::appDataRootWithoutCreate();
        const juce::String line = juce::String("[print-appdata-root] ") + root.getFullPathName();
        std::puts(line.toRawUTF8());
        juce::Logger::writeToLog(line);

        // GUI サブシステムでは stdout が無いことがあるため、任意でファイルにも書く。
        const juce::String outKey("--print-appdata-root-out=");
        const int outMarker = commandLine.indexOf(outKey);
        if (outMarker >= 0)
        {
            auto value = commandLine.substring(outMarker + outKey.length())
                             .upToFirstOccurrenceOf(" ", false, false)
                             .unquoted();
            if (value.isNotEmpty())
                juce::File(value).replaceWithText(root.getFullPathName() + "\n");
        }

        juce::JUCEApplicationBase::quit();
        return;
    }

    // ★ B-15: 学習係数ファイルの明示移行。version 無しのファイルを atanh で
    //   旧形式から戻し、version=2 として保存する（バックアップ付き・原子的置換）。
    //   自動では行わない。ユーザー／管理者がこのフラグを明示したときだけ実行する。
    if (commandLine.contains("--migrate-learned-state"))
    {
        const auto stateFile = convo::appDataRoot().getChildFile("learned_state.xml");
        const auto result = convo::learnedstate::migrateFile(stateFile);
        const juce::String cliLine = juce::String("[migrate-learned-state] ")
            + (result.ok ? (result.changed ? "migrated" : "no-change") : "failed")
            + ": " + result.message;
        std::puts(cliLine.toRawUTF8());
        juce::Logger::writeToLog("[migrate-learned-state] " + result.message);
        juce::JUCEApplicationBase::quit();
        return;
    }
    {
        const auto exeDir = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();
        const auto logFile = exeDir.getChildFile("ConvoPeq.log");
        // ★ C-23: bound the log file while the process runs. JUCE's FileLogger applies
        //   maxInitialFileSizeBytes only in its constructor; SizeCappedFileLogger also
        //   checks at write time and rotates once to <name>.1.
        fileLogger = std::make_unique<SizeCappedFileLogger>(logFile, "ConvoPeq Log",
                                                            static_cast<juce::int64>(8) << 20);
        juce::Logger::setCurrentLogger(fileLogger.get());
        juce::Logger::writeToLog("Logger initialized: " + logFile.getFullPathName());
    }

#ifdef _WIN32
    // システム全体のタイマー精度を 1ms に上げる
    // 48kHz以下の環境で高負荷時のオーディオドロップアウトを防ぐ
    // 高解像度タイマーは、消費電力増加やシステム全体のパフォーマンスに影響を与える可能性があるため、注意が必要です。
    // 参照: FlexASIO/src/audio/InternalWasapiAudioClient.cpp
    //       https://github.com/dechamps/FlexASIO/blob/15314925a9434aeb95d5419c033d376240568e20/src/audio/InternalWasapiAudioClient.cpp#L329

    timeBeginPeriod(1);

    // --- Windows 11 効率モードの無効化 ---
    // アプリが最小化されたり、フォーカスを失ったりした際に
    // OSが自動的にプロセスを「効率モード」に設定し、CPUリソースを制限することがあります。
    // これがオーディオの音切れ（ドロップアウト）の主な原因となるため、プロセス単位で無効化します。
    // このAPIはWindows 11 (build 22000) 以降で有効です (Windows 8以降で関数自体は存在)。
    // Windows 7等との互換性を保つため、動的にロードして呼び出します。
    typedef BOOL (WINAPI *PSETPROCESSINFORMATION)(HANDLE, PROCESS_INFORMATION_CLASS, LPVOID, DWORD);
    auto pSetProcessInformation = (PSETPROCESSINFORMATION) GetProcAddress(GetModuleHandle(TEXT("kernel32.dll")), "SetProcessInformation");

    if (pSetProcessInformation != nullptr)
    {
        PROCESS_POWER_THROTTLING_STATE PowerThrottling;
        juce::zerostruct(PowerThrottling);
        PowerThrottling.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
        PowerThrottling.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
        PowerThrottling.StateMask = 0; // スロットリングを無効化

        pSetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &PowerThrottling, sizeof(PowerThrottling));
    }

    // --- プロセス優先度の設定 (High Priority) ---
    // 最小化時でもOSから優先的にCPUリソースを割り当てられるようにする。
    // REALTIME_PRIORITY_CLASS は入力ブロックのリスクがあるため、HIGH_PRIORITY_CLASS を使用。
    // MMCSS (スレッド優先度) と併用することで、オーディオ処理の安定性を最大化する。
    if (SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS))
        juce::Logger::writeToLog("Process priority set to HIGH_PRIORITY_CLASS.");
    else
        juce::Logger::writeToLog("Failed to set process priority to HIGH_PRIORITY_CLASS.");
#endif


    // ────────────────────────────────────────────────────────────
    // Intel MKL リアルタイム設定（B7 対応）
    //   シングルスレッド固定、動的調整無効、環境変数による強制
    // ────────────────────────────────────────────────────────────
    MKLRealTime::setup();

    // [v2.1] Intel IPP 初期化
    // CPU ディスパッチテーブル (SSE2/AVX2/AVX-512 等) を確定させ、
    // ippsFFTFwd_RToCCS_64f / ippsFFTInv_CCSToR_64f の初回呼び出しによる
    // 遅延初期化が Audio Thread コールバックに乗ることを防ぐ。
    //
    // ■ 呼び出しタイミングの根拠:
    //   MKL 設定ブロック直後に配置することで「Audio Thread に触れる前の
    //   すべてのライブラリ初期化をここに集約する」という既存のコード規約に従う。
    //
    // ■ 安全性:
    //   - スレッドセーフ（複数回呼び出し可、2回目以降は即時リターン）
    //   - ippStsNoErr 以外は実機上ほぼ発生しないが、ログで診断可能にする
    //   - SetImpulse() 内の ippsFFTGetSize_R_64f でも暗黙初期化されるが、
    //     ここで先に完了させることで SetImpulse() の初回コストも削減される
    {
        const IppStatus ippSt = ippInit();
        if (ippSt != ippStsNoErr)
            juce::Logger::writeToLog("[MainApplication] ippInit() returned status="
                                     + juce::String(static_cast<int>(ippSt)));
        else
            juce::Logger::writeToLog("[MainApplication] ippInit() succeeded.");
    }

    // メインスレッドでも Denormal 対策を有効化
    // UIスレッドで実行されるEQ応答曲線計算 (AVX2) 等のパフォーマンスを向上させる
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);

    // VMLモード設定（Audio Thread 用、setup() では設定しない）
    vmlSetMode(VML_FTZDAZ_ON | VML_ERRMODE_IGNORE);

    // メインウィンドウを生成する
    mainWindow = std::make_unique<MainWindow>(getApplicationName());
    mainWindow->showMainWindowAsync();
    mainWindow->runCommandLineAutomation(commandLine);

    if (auto* engine = mainWindow->getAudioEngine())
        engine->getAffinityManager().applyMessageThreadPolicy();
}

void MainApplication::adoptCliLogger (std::unique_ptr<SizeCappedFileLogger> logger)
{
    if (logger == nullptr)
        return;

    if (cliLogger != nullptr)
    {
        juce::Logger::setCurrentLogger (loggerBeforeCli);
        cliLogger.reset();
    }

    loggerBeforeCli = juce::Logger::getCurrentLogger();
    cliLogger = std::move (logger);
    juce::Logger::setCurrentLogger (cliLogger.get());
}

void MainApplication::shutdown()
{
    juce::Logger::writeToLog("[DIAG] MainApplication::shutdown() enter");

    // ★ Live evidence: engine 生存中（mainWindow.reset() より前）に観測値を集めて書く。
    //   終了コードは fail-closed（callback 0・書込失敗は 3）。
    if (liveRuntimeEvidenceRequested)
    {
        const bool evidenceOk = emitLiveRuntimeEvidence();
        juce::JUCEApplicationBase::setApplicationReturnValue(evidenceOk ? kLiveExitOk
                                                                       : kLiveExitEvidenceFailed);
    }
    // ★ D127-E (diagnostic only): SHUTDOWN_BEGIN — teardown phase 計測の起点。
    //   production semantics 変更なし（ログ出力のみ）。
    juce::Logger::writeToLog("[D123] SHUTDOWN_BEGIN");
    // ★ D167-2: terminal-release intent。~MainWindow の closeAudioDevice() が引き起こす
    //   AudioEngineProcessor::releaseResources() は reconfigure と terminal を同一入口で
    //   呼ぶ（JUCE 契約）ため、app shutdown であることを engine へ明示する
    //   （信号なしでは device switch と terminal を区別できず、D166 DS-F2 の root cause）。
    //   consume-once: 以後の最初の releaseResources pass が terminal pipeline を実行する。
    //   shutdown() を経由しない異常系では ~AudioEngine の独立 terminal 経路
    //   （dtor は releaseResources を呼ばない・CtorDtor.cpp 自前 teardown）が後始末を担う。
    // ★ 段階3修正3 (Major 1): 終了させるエンジンの識別子を、破棄より前に控える。
    //   破棄後の manifest 結果はこの ID で引く（別エンジンの結果を流用しない）。
    std::uint64_t shuttingDownEngineId = 0;
    if (mainWindow != nullptr)
    {
        if (auto* engine = mainWindow->getAudioEngine())
        {
            engine->requestTerminalRelease();
            shuttingDownEngineId = engine->evidenceEngineInstanceId();
        }
        juce::Logger::writeToLog("[D167] terminal-release intent set (app shutdown)");
    }
    // unique_ptr のデストラクタで MainWindow が閉じられる
    // MainWindow デストラクタ内で:
    //   1) オーディオコールバック停止
    //   2) UI コンポーネント破棄 (AudioEngineへの参照を解放)
    //   3) AudioEngine 破棄
    // の順で安全にシャットダウンされる
    mainWindow.reset();
    // ★ D127-E: mainWindow.reset()（~MainWindow/~AudioEngine/teardown 全体）が完了した
    //   ことを明示。クラッシュ時はこの行が出ない = crash phase が mainWindow.reset() 内と
    //   特定できる（D119-BLOCKER-2 診断）。
    juce::Logger::writeToLog("[D123] SHUTDOWN: mainWindow.reset() completed");

    // ★ B-11 A-3: 証跡モードでは、エンジンの終了処理（shutdown_trace を含む）が終わった
    //   この時点で manifest を書き直す。Commit 時点の評価では shutdown_trace がまだ
    //   placeholder であり、実測値と manifest が食い違うため。
    // ★ 段階3修正2 (Major 4): エンジンが記録した「直近の終了試行の結果」を見る。
    //   成功していれば二重出力しない。失敗していれば（未試行なら）fallback を実行する。
    //   プロセス全体のラッチではないので、別エンジンの過去の成功で抑止されない。
    if (liveRuntimeEvidenceRequested)
    {
        // ★ 段階3修正3 (Major 1/3): 終了させたエンジンの outcome だけを参照する。
        //   別エンジンの成功で抑止せず、別 run / 別 root の結果も流用しない。
        const auto runId = convo::isr::runtimeEvidenceRunId();
        const auto defaultRoot = convo::isr::artifactRoot();
        const auto outcome = convo::isr::takeFinalManifestOutcome (shuttingDownEngineId);

        const bool identityMatches = outcome.has_value()
                                     && shuttingDownEngineId != 0
                                     && outcome->engineInstanceId == shuttingDownEngineId
                                     && outcome->runId == runId;
        const bool rootMatches = outcome.has_value()
                                 && ! outcome->root.empty()
                                 && outcome->root == defaultRoot;
        const bool engineWrote = identityMatches && rootMatches && outcome->written;

        if (! engineWrote)
        {
            // fallback の出力先は、その run の evidenceRoot に合わせる。
            //   engine が root を記録していればそれを使い、無ければ既定 root。
            const auto fallbackRoot = (outcome.has_value() && ! outcome->root.empty())
                                          ? outcome->root
                                          : defaultRoot;

            convo::isr::EvidenceExporter finalExporter;
            finalExporter.exportEvidence(nullptr, 0, /*forceFullEvidence=*/true, fallbackRoot);
            const bool fallbackOk = finalExporter.lastManifestWriteSucceeded();
            // ★ 是正 (Major): fallback の manifest 書込みに失敗した場合も fail-closed。
            //   先に設定した evidenceOk（callback 0 等）を成功へ戻さないため、失敗時だけ更新する。
            if (! fallbackOk)
            {
                juce::JUCEApplicationBase::setApplicationReturnValue (kLiveExitEvidenceFailed);
            }

            std::string detail = "[verify-runtime-evidence-live] final manifest written by fallback";
            detail += fallbackOk ? " (ok)" : " (FAILED)";
            detail += " engineId=" + std::to_string(shuttingDownEngineId);
            detail += " outcome=" + std::string(outcome.has_value() ? "present" : "absent");
            detail += " engineWritten=" + std::string(engineWrote ? "true" : "false");
            detail += " runIdMatch=" + std::string(identityMatches ? "true" : "false");
            detail += " rootMatch=" + std::string(rootMatches ? "true" : "false");
            detail += " failure=" + std::string(outcome.has_value() ? outcome->failure : std::string ("no_outcome"));
            detail += " root=" + fallbackRoot.string();
            juce::Logger::writeToLog (detail.c_str());
        }
        else
        {
            juce::Logger::writeToLog(
                ("[verify-runtime-evidence-live] final manifest written by engine teardown engineId="
                 + std::to_string (shuttingDownEngineId)).c_str());
        }
    }

    juce::Logger::writeToLog("MainApplication shutting down.");
    juce::Logger::writeToLog("[D123] LOGGER_DETACH / SHUTDOWN_END");
    // ★ review: CLI ロガーは mainWindow.reset()（~AudioEngine を含む）の後まで保持し、
    //   ここで元のロガーへ戻してから解放する。
    if (cliLogger != nullptr)
    {
        juce::Logger::setCurrentLogger (loggerBeforeCli);
        cliLogger.reset();
        loggerBeforeCli = nullptr;
    }
    juce::Logger::setCurrentLogger(nullptr);
    fileLogger.reset();

#ifdef _WIN32
    timeEndPeriod(1);
#endif

    // ★ B-11 A-3: ここで強制モードを解除する。通常の Release 起動では一度も有効化しない。
    convo::isr::setForceEvidenceEmission(false);
}

// ★ Live evidence: 実行中 engine の観測値を収集し、証拠として書き出す。
//   値の生成はせず（engine のカウンタを読むだけ）、書込みは EvidenceExporter に委譲する。
//   戻り値 false は「Live 検証を成功扱いにできない」ことを意味する（fail-closed）。
bool MainApplication::emitLiveRuntimeEvidence()
{
    if (mainWindow == nullptr)
    {
        juce::Logger::writeToLog("[verify-runtime-evidence-live] no MainWindow; cannot collect runtime observation");
        return false;
    }

    convo::isr::LiveRuntimeObservation observation;
    const bool runtimeReady = mainWindow->collectLiveRuntimeObservation(observation);

    observation.runId = runtimeRunIdFromEnv();
#if JUCE_WINDOWS
    observation.processId = static_cast<int>(::GetCurrentProcessId());
#else
    observation.processId = 0;
#endif
    observation.startedAtNs = liveStartedAtNs;
    observation.emittedAtNs = steadyNowNs();

    juce::Logger::writeToLog("[verify-runtime-evidence-live] observation: engineInitialized="
                             + juce::String(static_cast<int>(runtimeReady))
                             + " callbacks="
                             + juce::String(static_cast<juce::int64>(observation.audioCallbackCount))
                             + " sampleRate=" + juce::String(observation.sampleRateHz)
                             + " block=" + juce::String(observation.blockSamples)
                             + " irLoaded=" + juce::String(static_cast<int>(observation.irLoaded)));

    std::string error;
    const bool written = convo::isr::writeLiveRuntimeEvidence(observation, &error);
    if (! written)
    {
        juce::Logger::writeToLog("[verify-runtime-evidence-live] evidence write failed: " + juce::String(error));
        return false;
    }

    // fail-closed: Runtime が音声を処理していなければ成功扱いにしない。
    if (! runtimeReady || observation.audioCallbackCount == 0)
    {
        juce::Logger::writeToLog("[verify-runtime-evidence-live] runtime did not process audio (fail-closed)");
        return false;
    }

    juce::Logger::writeToLog("[verify-runtime-evidence-live] live runtime evidence written");
    return true;
}

// ── JUCEエントリポイント生成マクロ ──
// このマクロが int main(...) を自動生成する
START_JUCE_APPLICATION(MainApplication)
