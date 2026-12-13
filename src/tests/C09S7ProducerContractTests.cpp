//==============================================================================
// C09S7ProducerContractTests.cpp
//
// C09S-7 段階10: Healthy Snapshot Producer 接続の契約テスト（RB-44 / RB-45 /
// RB-46 / RB-49 / RB-53 / RB-54 / RB-55 / RB-58）。
//
//   設計: doc/work113/20261207-1637_C09S7段階9/producer-connection-design-r2.3.md
//   仕様: 同 producer-test-plan-r2.3.md
//
//   この TU は次の 2 種類だけを扱う。
//     (1) エンジンを起動しない pure なスロット検査（RB-46）
//     (2) ソーステキストと CMakeLists.txt の構造検査（RB-44 / RB-45 / RB-49 /
//         RB-53 / RB-54 / RB-58）
//   エンジンを起動する実行時検査（RB-47 / RB-48 / RB-50 / RB-51 / RB-52 /
//   RB-56 / RB-57）は AudioEngineHarness 側の TU が担当する。
//
//   実行: CMake ターゲット `C09S7ProducerContractTests`（JUCE 非依存）。
//==============================================================================

#include "audioengine/HealthyPublicationSlot.h"
#include "audioengine/SequenceArithmetic.h"

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace
{

int g_failures = 0;
int g_checks = 0;
int g_caseFailures = 0;

void check (bool condition, const char* what)
{
    ++g_checks;
    if (condition)
        return;
    std::printf ("  [FAIL] %s\n", what);
    ++g_failures;
}

void beginCase (const char* name)
{
    std::printf ("%s\n", name);
    g_caseFailures = g_failures;
}

void endCase()
{
    if (g_failures == g_caseFailures)
        std::printf ("  PASS\n");
}

// UTF-8 のパスを読む（日本語ディレクトリ名を含む場合がある）。
std::string readFileUtf8 (const std::string& utf8Path)
{
    std::error_code ec;
    const auto fsPath = std::filesystem::path (
        std::u8string (reinterpret_cast<const char8_t*> (utf8Path.data()), utf8Path.size()));
    if (! std::filesystem::is_regular_file (fsPath, ec))
        return {};
    std::ifstream in (fsPath, std::ios::binary);
    if (! in)
        return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool contains (const std::string& hay, const std::string& needle)
{
    return hay.find (needle) != std::string::npos;
}

int countOf (const std::string& hay, const std::string& needle)
{
    if (needle.empty())
        return 0;
    int count = 0;
    std::size_t pos = 0;
    while ((pos = hay.find (needle, pos)) != std::string::npos)
    {
        ++count;
        pos += needle.size();
    }
    return count;
}

std::string safeSlice (const std::string& hay, std::size_t from, std::size_t to)
{
    if (from == std::string::npos || to == std::string::npos || to <= from)
        return {};
    return hay.substr (from, to - from);
}

std::string bodyOf (const std::string& hay, const std::string& signature)
{
    const auto start = hay.find (signature);
    if (start == std::string::npos)
        return {};
    const auto open = hay.find ('{', start);
    if (open == std::string::npos)
        return {};
    int depth = 0;
    for (auto i = open; i < hay.size(); ++i)
    {
        if (hay[i] == '{')
            ++depth;
        else if (hay[i] == '}')
        {
            --depth;
            if (depth == 0)
                return hay.substr (open, i - open + 1);
        }
    }
    return {};
}

using convo::isr::HealthyPublicationSlot;
using convo::isr::PublicationSequenceId;

} // namespace

//==============================================================================
// RB-46: 単一スロットの coalescing・逆転・sentinel（設計 §2.7 / 試験 §2.4）
//==============================================================================
static void runRb46()
{
    beginCase ("RB-46 single latest slot (pure)");

    // 手順 1: 取りこぼし
    {
        HealthyPublicationSlot slot;
        PublicationSequenceId out = 0;
        check (slot.request (5), "RB-46-1 request(5) is accepted");
        check (slot.tryTake (0, out), "RB-46-1 tryTake(0) succeeds");
        check (out == 5, "RB-46-1 the value is 5");
    }

    // 手順 2: coalescing（最新 1 個だけが残る）
    {
        HealthyPublicationSlot slot;
        PublicationSequenceId out = 0;
        check (slot.request (5), "RB-46-2 request(5) is accepted");
        check (slot.request (6), "RB-46-2 request(6) is accepted");
        check (slot.request (7), "RB-46-2 request(7) is accepted");
        check (slot.tryTake (0, out), "RB-46-2 tryTake(0) succeeds");
        check (out == 7, "RB-46-2 coalescing leaves the latest (7)");
        check (! slot.tryTake (7, out), "RB-46-2 nothing remains after consumption");
    }

    // 手順 3: 逆転しない
    {
        HealthyPublicationSlot slot;
        PublicationSequenceId out = 0;
        check (slot.request (7), "RB-46-3 request(7) is accepted");
        check (! slot.request (5), "RB-46-3 an older request is rejected");
        check (slot.tryTake (0, out), "RB-46-3 tryTake(0) succeeds");
        check (out == 7, "RB-46-3 the value stays 7");
        check (slot.droppedNotNewerCount() == 1, "RB-46-3 droppedNotNewer counts 1");
    }

    // 手順 4: 消費済みより古い要求
    {
        HealthyPublicationSlot slot;
        PublicationSequenceId out = 0;
        check (slot.request (7), "RB-46-4 request(7) is accepted");
        check (slot.tryTake (0, out), "RB-46-4 tryTake(0) succeeds");
        check (out == 7, "RB-46-4 the value is 7");
        check (! slot.request (6), "RB-46-4 a consumed-older request is rejected");
        check (! slot.tryTake (7, out), "RB-46-4 nothing new is available");
        check (slot.droppedNotNewerCount() == 1, "RB-46-4 droppedNotNewer counts 1");
    }

    // 手順 5: wraparound（isAfter の modular 比較）
    {
        HealthyPublicationSlot slot;
        PublicationSequenceId out = 0;
        const PublicationSequenceId maxSeq = 0xFFFFFFFFFFFFFFFFull;
        check (slot.request (maxSeq - 1), "RB-46-5 request(MAX-1) is accepted");
        check (slot.request (maxSeq), "RB-46-5 request(MAX) is accepted");
        check (slot.tryTake (0, out), "RB-46-5 tryTake(0) succeeds");
        check (out == maxSeq, "RB-46-5 the value is MAX");
        check (slot.request (1), "RB-46-5 wrap: request(1) is accepted");
        check (slot.tryTake (maxSeq, out), "RB-46-5 tryTake(MAX) succeeds after wrap");
        check (out == 1, "RB-46-5 the value is 1 after wrap");
    }

    // 手順 6: sentinel（0 は受理しない）
    {
        HealthyPublicationSlot slot;
        PublicationSequenceId out = 0;
        check (! slot.tryTake (0, out), "RB-46-6 an empty slot yields nothing");
        check (! slot.request (0), "RB-46-6 sequence 0 is rejected");
        check (! slot.tryTake (0, out), "RB-46-6 the state did not change");
        check (slot.request (1), "RB-46-6 request(1) is accepted");
        check (slot.droppedZeroCount() == 1, "RB-46-6 droppedZero counts 1");
    }

    // 手順 7: 初回の受理
    {
        HealthyPublicationSlot slot;
        PublicationSequenceId out = 0;
        check (slot.request (3), "RB-46-7 the first request is accepted from empty");
        check (slot.tryTake (0, out), "RB-46-7 tryTake(0) succeeds");
        check (out == 3, "RB-46-7 the value is 3");
    }

    // 手順 8: 同時要求（2 スレッド）— 1,000 回反復
    {
        bool allMonotonic = true;
        bool sawFinal = true;
        constexpr PublicationSequenceId kN = 200;

        for (int iter = 0; iter < 1000; ++iter)
        {
            HealthyPublicationSlot slot;
            std::atomic<bool> producerDone { false };

            std::thread producer ([&] {
                for (PublicationSequenceId s = 1; s <= kN; ++s)
                    slot.request (s);
                producerDone.store (true, std::memory_order_release);
            });

            std::thread consumer ([&] {
                PublicationSequenceId last = 0;
                PublicationSequenceId out = 0;
                // ★ 終了条件は「producer が完了し、かつ slot が空」の 1 点だけにする。
                //   stop フラグを外から立てると、consumer が最後の値を見る前に抜ける
                //   （= 取りこぼしに見える）ので使わない。
                for (;;)
                {
                    if (slot.tryTake (last, out))
                    {
                        if (last != 0 && ! convo::isr::isAfter (out, last))
                            allMonotonic = false;
                        last = out;
                        continue;
                    }
                    if (producerDone.load (std::memory_order_acquire))
                    {
                        // ★ 2026-12-09 (RB-46-8): producerDone を観測した後にもう一度
                        //   take する。tryTake の失敗と producerDone の読みの間は
                        //   不可分ではなく、その間に producer が最後の request を
                        //   入れ得る（Issue #308）。producer は最後の request の後に
                        //   producerDone を release するので、ここで取れる値は必ず
                        //   最終値である。2 回目で閉じる。
                        if (slot.tryTake (last, out))
                        {
                            if (last != 0 && ! convo::isr::isAfter (out, last))
                                allMonotonic = false;
                            last = out;
                        }
                        break;
                    }
                }
                if (last != kN)
                    sawFinal = false;
            });

            producer.join();
            consumer.join();

            if (! allMonotonic || ! sawFinal)
                break;
        }

        check (allMonotonic, "RB-46-8 observed values never go backwards (1000 rounds)");
        check (sawFinal, "RB-46-8 the final value reaches N (1000 rounds)");
    }

    // 手順 9: 停止後の空
    {
        HealthyPublicationSlot slot;
        PublicationSequenceId out = 0;
        check (slot.request (9), "RB-46-9 request(9) is accepted");
        slot.stopAccepting();
        check (! slot.tryTake (0, out), "RB-46-9 the slot is empty after stopAccepting");
        check (! slot.request (10), "RB-46-9 a request during stop is rejected");
        check (slot.isStopping(), "RB-46-9 isStopping is true");
        check (slot.droppedStoppingCount() == 1, "RB-46-9 droppedStopping counts 1");
    }

    endCase();
}

//==============================================================================
// RB-44 / RB-53 / RB-54 / RB-58: commit の成否と通知の構造（試験 §2.2 / §3.2 / §3.3 / §3.7）
//==============================================================================
static void runRb44And54 (const std::string& root)
{
    const auto executor = readFileUtf8 (root + "/src/audioengine/RuntimePublishExecutor.h");
    const auto orchestrator = readFileUtf8 (root + "/src/audioengine/RuntimePublicationOrchestrator.cpp");
    const auto engineHdr = readFileUtf8 (root + "/src/audioengine/AudioEngine.h");

    check (! executor.empty(), "RB-44 RuntimePublishExecutor.h is readable");
    check (! orchestrator.empty(), "RB-44 RuntimePublicationOrchestrator.cpp is readable");
    check (! engineHdr.empty(), "RB-44 AudioEngine.h is readable");

    // ── RB-44: commit 成功時だけ通知する（構造）────────────────────────────
    beginCase ("RB-44 notify only when committed (structure)");

    {
        const auto body = bodyOf (executor, "void executePublish(");
        check (! body.empty(), "RB-44 executePublish is found");

        // onPublishCommitted と onPublishCommitFailed が排他の 2 分岐に入っている。
        const auto committedPos = body.find ("if (committed)");
        const auto successPos = body.find ("onPublishCommitted");
        const auto elsePos = body.find ("else", committedPos);
        const auto failedPos = body.find ("onPublishCommitFailed");
        check (committedPos != std::string::npos, "RB-44 the committed branch exists");
        check (successPos != std::string::npos, "RB-44 onPublishCommitted is called");
        check (elsePos != std::string::npos && elsePos > committedPos,
               "RB-44 the failure branch exists");
        check (failedPos != std::string::npos, "RB-44 onPublishCommitFailed is called");

        // 成功通知は committed 分岐の内側、失敗通知は else の後ろ。
        check (committedPos < successPos && successPos < elsePos,
               "RB-44 onPublishCommitted sits inside the committed branch");
        check (elsePos < failedPos,
               "RB-44 onPublishCommitFailed sits after the else");

        // 分岐の外に Healthy 通知が無い。
        const auto beforeBranch = safeSlice (body, 0, committedPos);
        const auto afterFailed = body.find ("onPublishProcessed");
        const auto afterBranch = safeSlice (body, afterFailed == std::string::npos
                                                      ? body.size() : afterFailed,
                                            body.size());
        check (! contains (beforeBranch, "onPublishCommitted"),
               "RB-44 no onPublishCommitted before the branch");
        check (! contains (beforeBranch, "onPublishCommitFailed"),
               "RB-44 no onPublishCommitFailed before the branch");
        check (! contains (afterBranch, "onPublishCommitted"),
               "RB-44 no onPublishCommitted after the branch");
        check (! contains (afterBranch, "onPublishCommitFailed"),
               "RB-44 no onPublishCommitFailed after the branch");
    }

    endCase();

    // ── RB-53: Receipt は成功・失敗の双方で 1 回だけ ─────────────────────────
    beginCase ("RB-53 receipt exactly once per processed publish");

    {
        const auto body = bodyOf (executor, "void executePublish(");
        // ★ 設計 §3.4.3: onPublishProcessed は分岐の外に 1 回だけ。
        check (countOf (body, "onPublishProcessed") == 1,
               "RB-53 executePublish calls onPublishProcessed exactly once");

        // onPublishCommitted / onPublishCommitFailed は Receipt を送らない。
        const auto committedBody = bodyOf (orchestrator, "void RuntimePublicationOrchestrator::onPublishCommitted");
        const auto failedBody = bodyOf (orchestrator, "void RuntimePublicationOrchestrator::onPublishCommitFailed");
        check (! committedBody.empty(), "RB-53 onPublishCommitted body is found");
        check (! failedBody.empty(), "RB-53 onPublishCommitFailed body is found");
        check (! contains (committedBody, "notifyPublishReceipt"),
               "RB-53 onPublishCommitted does not send the receipt");
        check (! contains (failedBody, "notifyPublishReceipt"),
               "RB-53 onPublishCommitFailed does not send the receipt");

        const auto processedBody = bodyOf (orchestrator, "void RuntimePublicationOrchestrator::onPublishProcessed");
        check (! processedBody.empty(), "RB-53 onPublishProcessed body is found");
        check (contains (processedBody, "notifyPublishReceipt"),
               "RB-53 onPublishProcessed sends the receipt");
        // Receipt だけを送る（commit 進捗も Obligation も Healthy も触らない）。
        check (! contains (processedBody, "m_lastObservedSequence"),
               "RB-53 onPublishProcessed does not update commit progress");
        check (! contains (processedBody, "resolveRecoveryObligation"),
               "RB-53 onPublishProcessed does not resolve the obligation");
        check (! contains (processedBody, "notifyHealthyPublication"),
               "RB-53 onPublishProcessed does not notify Healthy");
    }

    endCase();

    // ── RB-54 A/B: commit 進捗と Receipt が独立 ─────────────────────────────
    beginCase ("RB-54 commit progress is independent of the receipt");

    {
        const auto committedBody = bodyOf (orchestrator, "void RuntimePublicationOrchestrator::onPublishCommitted");
        const auto failedBody = bodyOf (orchestrator, "void RuntimePublicationOrchestrator::onPublishCommitFailed");
        check (contains (committedBody, "m_lastObservedSequence"),
               "RB-54 A: onPublishCommitted updates the commit progress");
        check (! contains (failedBody, "m_lastObservedSequence"),
               "RB-54 A: onPublishCommitFailed does not update the commit progress");
        check (! contains (failedBody, "onPublishCompleted"),
               "RB-54 A: no DSP transition on commit failure");
        check (! contains (failedBody, "advanceRetireEpoch"),
               "RB-54 A: no retire epoch advance on commit failure");
        check (! contains (failedBody, "notifyHealthyPublication"),
               "RB-54 A: no Healthy notification on commit failure");
        check (! contains (failedBody, "RecoveryOutcome::Published"),
               "RB-54 A: commit failure is not resolved as Published");
    }

    endCase();

    // ── RB-54 C: Published の解決点が 1 か所 ────────────────────────────────
    beginCase ("RB-54 C single Published resolution site");

    {
        // 製品コード（src/tests を除く）で RecoveryOutcome::Published を渡す呼び出しを数える。
        //   ★ 期待は onPublishCommitted の 1 件だけである（設計 §3.4.2 (c)）。
        //   ここでは対象 2 ファイルだけを見る（全走査は RB-58 の C が担う）。
        const auto orchestratorCpp = readFileUtf8 (root + "/src/audioengine/RuntimePublicationOrchestrator.cpp");
        check (countOf (orchestratorCpp, "RecoveryOutcome::Published") == 1,
               "RB-54 C: Published appears once in the orchestrator");
        check (contains (bodyOf (orchestratorCpp, "void RuntimePublicationOrchestrator::onPublishCommitted"),
                         "RecoveryOutcome::Published"),
               "RB-54 C: that one occurrence is inside onPublishCommitted");

        // enqueue 成功直後の解決が復活していないこと。
        const auto submitBody = bodyOf (orchestratorCpp, "PublicationAdmission::Decision RuntimePublicationOrchestrator::trySubmitImpl");
        check (! submitBody.empty(), "RB-54 C: trySubmitImpl body is found");
        check (! contains (submitBody, "RecoveryOutcome::Published"),
               "RB-54 C: trySubmitImpl does not resolve as Published");
    }

    endCase();

    // ── RB-58 C: OwnerChannel fallback が存在しない ─────────────────────────
    beginCase ("RB-58 C no OwnerChannel fallback in executePublish");

    {
        const auto body = bodyOf (executor, "void executePublish(");
        // ★ コメント行を除いた実行行だけで判定する（削除理由をコメントに残しているため）。
        std::string code;
        {
            std::istringstream in (body);
            std::string line;
            while (std::getline (in, line))
            {
                const auto trimmed = line.find_first_not_of (" \t");
                if (trimmed == std::string::npos)
                    continue;
                if (line.compare (trimmed, 2, "//") == 0)
                    continue;
                code += line;
                code += '\n';
            }
        }
        check (! contains (code, "registry().lookup"),
               "RB-58 C: executePublish does not use the registry fallback");
        check (! contains (code, "p.newWorld"),
               "RB-58 C: executePublish does not dereference the payload world");
        check (contains (code, "const RuntimeState* newWorld = owner ? owner.get() : nullptr"),
               "RB-58 C: newWorld comes from owner only");
    }

    endCase();
}

//==============================================================================
// RB-56 A（構造）: worker の所有者・pipeline の型・回収の手段
//
//   設計 §2.5.4 の 8 項目のうち、型と宣言で決まる 3 つを静的に固定する。
//   エンジンを起動しない。エンジンを起動する H/I/J はハーネス側が担当する。
//==============================================================================
static void runRb56Structure (const std::string& root)
{
    beginCase ("RB-56 A worker ownership and pipeline type (structure)");

    const auto engineHdr = readFileUtf8 (root + "/src/audioengine/AudioEngine.h");
    const auto supervisorHdr =
        readFileUtf8 (root + "/src/audioengine/HealthySnapshotWorkerSupervisor.h");
    const auto supervisorCpp =
        readFileUtf8 (root + "/src/audioengine/HealthySnapshotWorkerSupervisor.cpp");
    const auto pipelineHdr =
        readFileUtf8 (root + "/src/audioengine/HealthySnapshotPipeline.h");

    check (! engineHdr.empty(), "RB-56 A AudioEngine.h is readable");
    check (! supervisorHdr.empty(), "RB-56 A the supervisor header is readable");
    check (! supervisorCpp.empty(), "RB-56 A the supervisor source is readable");
    check (! pipelineHdr.empty(), "RB-56 A the pipeline header is readable");

    // 項目 6・7: engine は worker オブジェクトを所有しない（所有は supervisor）。
    check (! contains (engineHdr, "std::unique_ptr<convo::isr::HealthySnapshotWorker>"),
           "RB-56 A the engine does not own the worker (no unique_ptr)");
    check (! contains (engineHdr, "std::shared_ptr<convo::isr::HealthySnapshotWorker>"),
           "RB-56 A the engine does not share the worker (no shared_ptr)");
    check (! contains (engineHdr, "std::unique_ptr<HealthySnapshotWorker>"),
           "RB-56 A the engine does not own the worker (unqualified)");
    check (contains (supervisorHdr,
                     "std::unique_ptr<HealthySnapshotWorker> worker;"),
           "RB-56 A the supervisor owns the worker");

    // 項目 1: engine が持つのは WorkerId だけ。
    //   ★ 段階10 r2（是正 #1）: ID は atomic である。非 atomic の WorkerId を
    //     異なる mutex（learnerSnapshotMutex_ と snapshotShutdownMutex_）の下で
    //     読み書きすると Data Race になる。構造で atomic を要求する。
    check (contains (engineHdr,
                     "std::atomic<std::uint64_t> healthySnapshotWorkerId_{0};"),
           "RB-56 A the worker id is std::atomic<std::uint64_t>");
    check (! contains (engineHdr, "convo::isr::WorkerId healthySnapshotWorkerId_"),
           "RB-56 A the worker id is not a plain WorkerId");

    // P0-2: pipeline は atomic shared_ptr（copy と exchange の data race を消す）。
    check (contains (engineHdr,
                     "std::atomic<std::shared_ptr<convo::isr::HealthySnapshotPipeline>> healthySnapshotPipeline_"),
           "RB-56 A the pipeline member is std::atomic<std::shared_ptr>");
    check (! contains (engineHdr, "\n    std::shared_ptr<convo::isr::HealthySnapshotPipeline> healthySnapshotPipeline_"),
           "RB-56 A the pipeline member is not a plain shared_ptr");

    // 項目 4: 回収は reset() で破棄する。release() はプロセス終了時だけ。
    {
        const auto reap = bodyOf (supervisorCpp,
                                  "std::size_t HealthySnapshotWorkerSupervisor::reapCompletedLocked");
        check (! reap.empty(), "RB-56 A reapCompletedLocked is found");
        check (contains (reap, "it->worker.reset()"),
               "RB-56 A reaping resets (destroys) the worker");
        check (! contains (reap, "worker.release()"),
               "RB-56 A reaping never releases the worker");

        // ★ release() は ~supervisor の 1 件だけ。
        const auto dtor = bodyOf (supervisorCpp,
                                  "HealthySnapshotWorkerSupervisor::~HealthySnapshotWorkerSupervisor");
        check (! dtor.empty(), "RB-56 A the supervisor destructor is found");
        check (countOf (supervisorCpp, "worker.release()") == 1,
               "RB-56 A unique_ptr::release appears exactly once (process exit only)");
        check (contains (dtor, "worker.release()"),
               "RB-56 A that one release is in the supervisor destructor");
    }

    // 項目 2: 停止は ID で一意に指定する。
    check (contains (supervisorHdr, "HealthyWorkerShutdownResult stopAndWait (WorkerId id, int timeoutMs)"),
           "RB-56 A stopAndWait takes the worker id");

    // 項目 7: 起動失敗は Running として公開しない（supervisor 側の契約）。
    check (contains (supervisorCpp, "if (! raw->startThread())"),
           "RB-56 A a failed startThread is rejected");
    check (contains (supervisorCpp, "return WorkerId {};"),
           "RB-56 A a failed start returns an invalid id");

    // P1-1: slot の線形化点は 1 か所（stopAccepting が latest_ を 0 にする）。
    check (contains (pipelineHdr, "HealthyPublicationSlot slot_;"),
           "RB-56 A the pipeline owns a single slot");

    // ★ 段階10 r2（是正 #1）: 起動ゲート。
    //   reserve → publishWriter → launch の 3 手順であり、launch は
    //   「ID が公開済み」でなければスレッドを開始しない。
    check (contains (supervisorHdr,
                     "HealthyWorkerReservation reserve ("),
           "RB-56 A r2 the supervisor reserves the id before the thread starts");
    check (contains (supervisorHdr,
                     "WorkerId launch (HealthyWorkerReservation&& reservation)"),
           "RB-56 A r2 the launch takes the reservation");
    check (contains (pipelineHdr, "void publishWriter (WorkerId id) noexcept"),
           "RB-56 A r2 the pipeline publishes the writer id");
    {
        const auto launch = bodyOf (supervisorCpp,
                                    "WorkerId HealthySnapshotWorkerSupervisor::launch");
        check (! launch.empty(), "RB-56 A r2 launch is found");
        const auto gatePos = launch.find ("publishedWriterValue() != reservation.id.value");
        const auto startPos = launch.find ("raw->startThread()");
        check (gatePos != std::string::npos,
               "RB-56 A r2 the launch checks the published writer id");
        check (startPos != std::string::npos,
               "RB-56 A r2 the launch starts the thread");
        check (gatePos < startPos,
               "RB-56 A r2 the gate is checked before the thread starts");

        const auto reserve = bodyOf (supervisorCpp,
                                     "HealthyWorkerReservation HealthySnapshotWorkerSupervisor::reserve");
        check (! reserve.empty(), "RB-56 A r2 reserve is found");
        check (! contains (reserve, "startThread()"),
               "RB-56 A r2 reserve does not start the thread");

        // worker 側の入口ゲート（fail-closed）。
        const auto workerCpp = readFileUtf8 (root + "/src/audioengine/HealthySnapshotWorker.cpp");
        check (! workerCpp.empty(), "RB-56 A r2 the worker source is readable");
        const auto runBody = bodyOf (workerCpp, "void HealthySnapshotWorker::run()");
        check (! runBody.empty(), "RB-56 A r2 the worker run is found");
        const auto runGate = runBody.find ("publishedWriterValue() != id_.value");
        const auto runTake = runBody.find ("slot.tryTake");
        check (runGate != std::string::npos,
               "RB-56 A r2 the worker run checks the published writer id");
        check (runTake != std::string::npos,
               "RB-56 A r2 the worker run takes from the slot");
        check (runGate < runTake,
               "RB-56 A r2 the worker gate precedes any take");
    }

    endCase();
}

//==============================================================================
// RB-58 A/C/D: Owner 取得失敗と commit 失敗の区別（構造）
//==============================================================================
static void runRb58 (const std::string& root)
{
    beginCase ("RB-58 S1/S2 separation and ownership recovery");

    const auto executor = readFileUtf8 (root + "/src/audioengine/RuntimePublishExecutor.h");
    const auto engineHdr = readFileUtf8 (root + "/src/audioengine/AudioEngine.h");
    const auto ownerChannel = readFileUtf8 (root + "/src/audioengine/OwnerChannel.h");
    const auto release =
        readFileUtf8 (root + "/src/audioengine/AudioEngine.Processing.ReleaseResources.cpp");
    check (! executor.empty(), "RB-58 RuntimePublishExecutor.h is readable");
    check (! engineHdr.empty(), "RB-58 AudioEngine.h is readable");
    check (! ownerChannel.empty(), "RB-58 OwnerChannel.h is readable");
    check (! release.empty(), "RB-58 ReleaseResources.cpp is readable");

    const auto body = bodyOf (executor, "void executePublish(");

    // A: committed は if (hasOwner) の外で宣言され、外から参照される。
    {
        const auto ownerPos = body.find ("if (hasOwner)");
        const auto committedPos = body.find ("bool committed = false;");
        check (ownerPos != std::string::npos, "RB-58 A: the hasOwner branch exists");
        check (committedPos != std::string::npos, "RB-58 A: committed is declared");
        check (committedPos < ownerPos,
               "RB-58 A: committed is declared BEFORE the hasOwner branch (outer scope)");
        check (body.find ("if (committed)") != std::string::npos,
               "RB-58 A: the committed branch is outside hasOwner");
    }

    // A: cause の決定が hasOwner で分岐する。
    check (contains (body, "hasOwner ? convo::isr::PublishCompletionCause::CommitRejected"),
           "RB-58 A: the cause distinguishes hasOwner == false");
    check (contains (body, "convo::isr::PublishCompletionCause::OwnerUnavailable"),
           "RB-58 A: OwnerUnavailable is produced for S1");

    // C: fallback が無い（コメント行を除いた実行行で判定）。
    {
        std::string code;
        {
            std::istringstream in (body);
            std::string line;
            while (std::getline (in, line))
            {
                const auto trimmed = line.find_first_not_of (" \t");
                if (trimmed == std::string::npos)
                    continue;
                if (line.compare (trimmed, 2, "//") == 0)
                    continue;
                code += line;
                code += '\n';
            }
        }
        check (! contains (code, "registry().lookup"),
               "RB-58 C: executePublish does not use the registry fallback");
        check (! contains (code, "p.newWorld"),
               "RB-58 C: executePublish does not dereference the payload world");
        check (contains (code, "const RuntimeState* newWorld = owner ? owner.get() : nullptr"),
               "RB-58 C: the only source of newWorld is owner.get()");
        check (countOf (code, "authority.registry().unregister") == 1,
               "RB-58 C: unregister remains exactly once");
    }

    // D: 所有権回収（enqueue 失敗時と intent queue full 時の take）。
    {
        // ★ bodyOf はシグネチャ文字列をそのまま探すため、戻り値型を含む形で探す。
        auto facade = bodyOf (engineHdr,
                              "[[nodiscard]] inline PublishCommitResult enqueueRuntimePublicationFireAndForget");
        if (facade.empty())
            facade = bodyOf (engineHdr, "inline PublishCommitResult enqueueRuntimePublicationFireAndForget");
        check (! facade.empty(), "RB-58 D: the facade body is found");
        const auto enqueueFail = facade.find ("worldAuthority_.ownerChannel().enqueue");
        check (enqueueFail != std::string::npos, "RB-58 D: the enqueue call is found");

        // ★ 設計 §3.8.4 の表は「enqueue 失敗時も take で取り戻す」と書くが、
        //   実ソースでは enqueue の失敗時に所有権は移譲されない（OwnerChannel::enqueue は
        //   owner.release() を成功時だけ呼ぶ）。したがって取り戻しは不要であり、
        //   実装は設計の記述より単純で安全側である。ここでは実装の不変条件を固定する。
        check (contains (ownerChannel, "owner.release();                                // ownership transferred to slot"),
               "RB-58 D: enqueue transfers ownership only on success");
        check (contains (facade, "OwnershipDisposition::CallerDestroy"),
               "RB-58 D: the failure path reports CallerDestroy");
        // 所有権が移譲済みの後で失敗する経路（intent queue full）では取り戻す。
        check (countOf (facade, "ownerChannel().take") >= 1,
               "RB-58 D: the intent-queue failure path takes the owner back");
        check (contains (ownerChannel, "continue"),
               "RB-58 D: a key mismatch does not drain the slot");
        check (contains (release, "drainAllNonRt"),
               "RB-58 D: shutdown drains the channel");
    }

    endCase();
}

//==============================================================================
// RB-56 G1 / RB-49: shutdown の冪等性と停止時 invalid 書き込み（構造）
//==============================================================================
static void runShutdownStructure (const std::string& root)
{
    beginCase ("RB-56 G1 shutdown idempotence and invalid write (structure)");

    const auto engineCtor = readFileUtf8 (root + "/src/audioengine/AudioEngine.CtorDtor.cpp");
    const auto engineHdr = readFileUtf8 (root + "/src/audioengine/AudioEngine.h");
    check (! engineCtor.empty(), "RB-56 G1 AudioEngine.CtorDtor.cpp is readable");
    check (! engineHdr.empty(), "RB-56 G1 AudioEngine.h is readable");

    const auto shutdown = bodyOf (engineCtor, "AudioEngine::SnapshotPipelineState AudioEngine::shutdownHealthySnapshotPipeline");
    check (! shutdown.empty(), "RB-56 G1 shutdownHealthySnapshotPipeline is found");

    // ★ 状態機械であること（atomic フラグ 1 個に戻していない）。
    check (contains (engineHdr, "enum class SnapshotPipelineState"),
           "RB-56 G1 the pipeline state machine exists");
    check (contains (engineHdr, "Stopping"),
           "RB-56 G1 the state machine has a Stopping state");
    check (contains (engineHdr, "DetachedRunning"),
           "RB-56 G1 the state machine has a DetachedRunning state");

    // ★ 冪等: 完了状態なら何もせず同じ値を返す。
    check (contains (shutdown, "== SnapshotPipelineState::Stopped"),
           "RB-56 G1 a completed shutdown is detected");
    check (contains (shutdown,
                     "return convo::consumeAtomic(snapshotPipelineState_, std::memory_order_acquire);"),
           "RB-56 G1 a completed shutdown returns the existing state");
    check (contains (shutdown, "std::lock_guard<std::mutex> shutdownLock(snapshotShutdownMutex_)"),
           "RB-56 G1 concurrent shutdowns are serialized");
    // ★ Stopping のまま戻らない（状態確定の 2 分岐がある）。
    check (contains (shutdown, "result.exitConfirmed ? SnapshotPipelineState::Stopped"),
           "RB-56 G1 the final state is Stopped on a confirmed exit");
    check (contains (shutdown, ": SnapshotPipelineState::DetachedRunning"),
           "RB-56 G1 the final state is DetachedRunning otherwise");

    // ★ 停止は epoch を進め、invalid を書き、slot を閉じる。
    check (contains (shutdown, "fetchAddAtomic(healthySnapshotEpoch_"),
           "RB-56 G1 shutdown advances the epoch");
    check (contains (shutdown, "pipeline->slot().stopAccepting()"),
           "RB-56 G1 shutdown closes the slot");
    check (contains (shutdown, "publishInvalidSnapshotOnShutdown()"),
           "RB-56 G1 shutdown writes the invalid snapshot");
    check (contains (shutdown, "pipeline->detach()"),
           "RB-56 G1 shutdown detaches the pipeline");

    // ★ 停止時の invalid 書き込みは isValid=false と sessionId=0 を書く（M32 の検出）。
    {
        const auto invalidate = bodyOf (engineCtor,
                                        "void AudioEngine::publishInvalidSnapshotOnShutdown");
        check (! invalidate.empty(), "RB-49 publishInvalidSnapshotOnShutdown is found");
        check (contains (invalidate, "lastKnownGoodNoiseShaper_.isValid = false;"),
               "RB-49 the shutdown write sets isValid = false");
        check (contains (invalidate, "lastKnownGoodNoiseShaper_.sessionId = 0;"),
               "RB-49 the shutdown write clears the sessionId");
        check (contains (invalidate, "std::lock_guard<std::mutex> lock(learnerSnapshotMutex_)"),
               "RB-49 the shutdown write takes the snapshot lock");
    }

    // ★ epoch の読み直しは learnerSnapshotMutex_ の内側（M33 の検出）。
    //   ★ 段階10 r2（是正 #2）: Lock の位置は「取得より後」である。取得は
    //     learnerSnapshotMutex_ の外で行い、lock の内側は公開条件の再確認と
    //     メモリコピーだけである。したがって「lock < epoch 再読み」は維持される。
    {
        const auto publish = bodyOf (engineCtor,
                                     "bool AudioEngine::publishHealthySnapshot");
        check (! publish.empty(), "RB-50 publishHealthySnapshot is found");
        const auto lockPos = publish.find ("lock_guard<std::mutex> lock(learnerSnapshotMutex_)");
        const auto epochPos = publish.find ("!= epochAtTake");
        const auto writePos = publish.find ("lastKnownGoodNoiseShaper_.isValid = valid;");
        check (lockPos != std::string::npos, "RB-50 the snapshot lock is taken");
        check (epochPos != std::string::npos, "RB-50 the epoch is re-read");
        check (writePos != std::string::npos, "RB-50 the write exists");
        check (lockPos < epochPos,
               "RB-50 the epoch is re-read inside the snapshot lock");
        check (epochPos < writePos,
               "RB-50 the epoch check precedes the write (same critical section)");

        // ★ 是正 #2: capture は lock より前。lock の内側で取得しない。
        const auto capturePos = publish.find ("captureLearnedStateSnapshot()");
        check (capturePos != std::string::npos,
               "RB-50 the snapshot capture exists");
        check (capturePos < lockPos,
               "RB-50 r2: the capture happens outside learnerSnapshotMutex_");

        // ★ 段階10 r4: captureLearnedStateSnapshot は I/O をしない（計4 の前提を固定）。
    //   XML の I/O は worker の initializeSession() 側（loadLearnedStateUnlocked）で起き、
    //   公開経路の sessionMutex 区間には入らない。
    {
        const auto learnedCpp = readFileUtf8 (root + "/src/NoiseShaperLearner.cpp");
        check (! learnedCpp.empty(), "RB-50 r4 NoiseShaperLearner.cpp is readable");
        const auto capture = bodyOf (learnedCpp,
                                     "NoiseShaperLearner::captureLearnedStateSnapshot");
        check (! capture.empty(), "RB-50 r4 the capture body is found");
        for (const char* io : { "juce::File", "ReadFile", "readFile", "parseXML",
                                "loadLearnedStateUnlocked", "writeLearnedStateFile" })
            check (! contains (capture, io),
                   "RB-50 r4 the capture does no file I/O");
    }

    // ★ 段階10 r4 (P0-B #3): 最終 token 照合は lock の内側かつ write より前。
        //   これが公開の線形化点であり、停止開始と write のあいだの窓を閉じる。
        const auto finalTokenPos = publish.find ("finalRunToken");
        check (finalTokenPos != std::string::npos,
               "RB-50 r4 the final token check exists");
        check (lockPos < finalTokenPos,
               "RB-50 r4 the final token check is inside the snapshot lock");
        check (finalTokenPos < writePos,
               "RB-50 r4 the final token check precedes the write (publish linearization point)");
        check (contains (publish, "isRunStopBoundary (finalRunToken)"),
               "RB-50 r4 the final check rejects a stop boundary token");

        // ★ Owner 是正 (2026-12-09): b3 は atomic RMW でなければならない。
        //   atomic load では停止開始の RMW を必ず観測する保証が無い。
        check (contains (publish, "learner->linearizeSnapshotPublish()"),
               "RB-50 r4 b3 uses the RMW linearization method");
        {
            // b2 は load のままでよい。b3 の区間（finalRunToken 以降）だけを見る。
            const auto b3Pos = publish.find ("finalRunToken");
            const auto b3 = (b3Pos == std::string::npos)
                                ? std::string {}
                                : publish.substr (b3Pos);
            check (! b3.empty(), "RB-50 r4 the b3 region is found");
            check (! contains (b3, "learner->sessionRunToken()"),
                   "RB-50 r4 b3 does not use a plain atomic load");
        }
        {
            const auto learnedCppAgain =
                readFileUtf8 (root + "/src/NoiseShaperLearner.cpp");
            const auto linearize =
                bodyOf (learnedCppAgain, "NoiseShaperLearner::linearizeSnapshotPublish");
            check (! linearize.empty(),
                   "RB-50 r4 linearizeSnapshotPublish is defined");
            check (contains (linearize, "fetchOrAtomic(sessionRunToken_"),
                   "RB-50 r4 the linearization point is an atomic RMW");
            check (! contains (linearize, "consumeAtomic"),
                   "RB-50 r4 the linearization point is not an atomic load");
        }
    }

    endCase();
}

//==============================================================================
// RB-55 C2/C6: resolve の終端は pending と adjudicated を 0 にする（構造）
//==============================================================================
static void runResolveStructure (const std::string& root)
{
    beginCase ("RB-55 C2/C6 the terminal resolve zeroes both counters");

    const auto coordinatorHdr =
        readFileUtf8 (root + "/src/audioengine/ISRRuntimePublicationCoordinator.h");
    check (! coordinatorHdr.empty(), "RB-55 C2 the coordinator header is readable");

    const auto resolve = bodyOf (coordinatorHdr, "bool resolve(LogicalRecoveryObligationId id");
    check (! resolve.empty(), "RB-55 C2 the table resolve is found");
    check (contains (resolve, "desired.pending = 0;"),
           "RB-55 C2 the terminal word zeroes pending");
    check (contains (resolve, "desired.adjudicated = 0;"),
           "RB-55 C2 the terminal word zeroes adjudicated");

    // ★ 終端と計数のリセットが 1 回の CAS であること（別操作に分けない）。
    check (countOf (resolve, "compare_exchange_strong") == 1,
           "RB-55 C2 the terminal transition is one CAS");

    // ★ liveCount の -1 は CAS の勝者だけ（winner-only）。
    check (contains (resolve, "fetchSubAtomic(liveCount_"),
           "RB-55 C6 the resolve decrements the live count");
    {
        const auto subPos = resolve.find ("fetchSubAtomic(liveCount_");
        const auto casPos = resolve.find ("compare_exchange_strong");
        check (casPos < subPos,
               "RB-55 C6 the decrement happens after the CAS (winner only)");
    }

    endCase();
}

//==============================================================================
// RB-45: retry 予算（5 attempt）の構造と、Builder-local との分離
//==============================================================================
static void runRb45 (const std::string& root)
{
    beginCase ("RB-45 retry budget is five attempts, builder-local stays four");

    const auto coordinatorHdr =
        readFileUtf8 (root + "/src/audioengine/ISRRuntimePublicationCoordinator.h");
    const auto coordinatorCpp =
        readFileUtf8 (root + "/src/audioengine/ISRRuntimePublicationCoordinator.cpp");
    const auto builder =
        readFileUtf8 (root + "/src/audioengine/AudioEngine.RebuildDispatch.cpp");
    const auto policy = readFileUtf8 (root + "/src/audioengine/BuildErrorPolicy.h");

    check (! coordinatorHdr.empty(), "RB-45 the coordinator header is readable");
    check (! coordinatorCpp.empty(), "RB-45 the coordinator source is readable");
    check (! builder.empty(), "RB-45 the builder source is readable");
    check (! policy.empty(), "RB-45 BuildErrorPolicy.h is readable");

    // L1: obligation-level の K は 5。
    check (contains (coordinatorHdr,
                     "kMaxObligationConsecutiveFailures = 5;"),
           "RB-45 L1: the obligation-level bound is 5");
    check (! contains (coordinatorHdr,
                       "kMaxObligationConsecutiveFailures = 4;"),
           "RB-45 L1: the obligation-level bound is not 4");

    // saturation と終端の両方が同じ K を参照している（B 案の欠陥を構造で排除）。
    // ★ Issue #309 C 案: the signal path is split into post → impl (index/fallback) →
    //   signalMatchedSlot (the 1.c〜1.j sequence). All three bodies are inspected as a unit.
    const auto postBody =
        bodyOf (coordinatorCpp, "void RuntimeIntentCoordinator::postRecoveryFailureSignal")
        + bodyOf (coordinatorCpp, "bool RuntimeIntentCoordinator::signalMatchedSlot")
        + bodyOf (coordinatorCpp, "bool RuntimeIntentCoordinator::postRecoveryFailureSignalImpl");
    check (contains (postBody, "w.pending >= kMaxObligationConsecutiveFailures"),
           "RB-45 L1: saturation uses the shared K");
    const auto adjudicateBody =
        bodyOf (coordinatorCpp, "void RuntimeIntentCoordinator::adjudicateRecoveryFailureSignals");
    check (contains (adjudicateBody, "kMaxObligationConsecutiveFailures"),
           "RB-45 L1: terminal adjudication uses the shared K");

    // L1: Builder-local は 4 のまま（別ドメイン・別カウンタ）。
    check (contains (builder, "constexpr int kMaxRecoveryConsecutiveFailures = 4;"),
           "RB-45 L1: the builder-local spin guard stays 4");
    check (! contains (builder, "kMaxRecoveryConsecutiveFailures = 5;"),
           "RB-45 L1: the builder-local spin guard is not raised to 5");

    // L1: Site 3 の warmup 予算は 3（3 つ目のドメイン）。
    check (contains (policy, "kMaxWarmupConsecutiveRetries = 3;"),
           "RB-45 L1: the warmup retry bound stays 3");
    check (! contains (policy, "obligation-level K=4"),
           "RB-45 L1: BuildErrorPolicy does not claim K=4");

    // L2（設計 §2.3.3 / J1=A）: 「初回 1 + retry 最大 4 = 合計最大 5 attempt」を
    //   契約としてコメントに持つ。数値だけ変えて契約の記述が無い状態を検出する。
    check (contains (coordinatorHdr, "初回 attempt 1 回 + retry 最大 4 回 = 合計 最大 5 attempt")
               || contains (coordinatorHdr, "初回 1 + retry 最大 4 = 最大 5 attempt"),
           "RB-45 L2: the five-attempt contract is documented next to K");
    check (contains (coordinatorHdr, "Builder-local"),
           "RB-45 L2: the separate builder-local domain is documented");

    endCase();
}

//==============================================================================
// RB-49: valid → invalid で旧 valid が残らない（共分散の構造）
//==============================================================================
static void runRb49 (const std::string& root)
{
    beginCase ("RB-49 an invalid snapshot always overwrites the valid flag");

    const auto engineCtor = readFileUtf8 (root + "/src/audioengine/AudioEngine.CtorDtor.cpp");
    check (! engineCtor.empty(), "RB-49 AudioEngine.CtorDtor.cpp is readable");

    const auto publish = bodyOf (engineCtor, "bool AudioEngine::publishHealthySnapshot");
    check (! publish.empty(), "RB-49 publishHealthySnapshot is found");

    // isValid は「sessionId != 0 かつ稼働中」の 1 か所で決まる。
    //   ★ 段階10 r2（是正 #3）: 判定に使う稼働状態は isSnapshotSourceLive()
    //     （workerState == Running かつ progress.status が Running/WaitingForAudio）
    //     へ強めた。isRunning() だけでは stopLearning() の join 中に true になる。
    check (contains (publish,
                     "const bool valid = (snapshot.sessionId != 0) && learnerRunning;"),
           "RB-49 valid is sessionId != 0 AND learnerRunning");
    check (contains (publish, "isSnapshotSourceLive()"),
           "RB-49 r2 the live check uses isSnapshotSourceLive()");
    check (contains (publish,
                     "snapshot = NoiseShaperLearner::LearnedStateSnapshot{};"),
           "RB-49 r2 the stopped path leaves an empty snapshot");

    // invalid でも書く（早期 return で古い valid を残さない）。
    check (contains (publish, "lastKnownGoodNoiseShaper_.isValid = valid;"),
           "RB-49 the valid flag is always written");

    // 単調性の検査が書き込みより前にある。
    auto monoPos = publish.find ("isAfter (publishedSequence");
    if (monoPos == std::string::npos)
        monoPos = publish.find ("isAfter(publishedSequence");
    const auto writePos = publish.find ("lastKnownGoodNoiseShaper_.publicationSequence = publishedSequence;");
    check (monoPos != std::string::npos, "RB-49 the monotonicity check exists");
    check (writePos != std::string::npos, "RB-49 the sequence write exists");
    check (monoPos < writePos, "RB-49 the monotonicity check precedes the write");

    // ★ 段階10 r4 (P0-B #3): 公開直前に token をもう一度読み、停止境界を拒否する。
    //   これが「停止開始 → 旧 Session の公開」を閉じる最終照合である。
    const auto finalCheck = publish.find ("isRunStopBoundary (finalRunToken)");
    check (finalCheck != std::string::npos,
           "RB-49 r4 the publish re-checks the run token before writing");
    check (finalCheck < writePos,
           "RB-49 r4 the final token check precedes the invalid/valid write");

    // shutdown は invalid を 1 回だけ書く（古い valid を残さない）。
    const auto invalidate = bodyOf (engineCtor, "void AudioEngine::publishInvalidSnapshotOnShutdown");
    check (! invalidate.empty(), "RB-49 publishInvalidSnapshotOnShutdown is found");
    check (contains (invalidate, "lastKnownGoodNoiseShaper_.isValid = false;"),
           "RB-49 shutdown writes isValid = false");
    check (contains (invalidate, "lastKnownGoodNoiseShaper_.sessionId = 0;"),
           "RB-49 shutdown writes sessionId = 0");

    endCase();
}

//==============================================================================
// RB-55: Failure Signal（多重 Producer）の不変条件（実行時・純粋）
//   C1 / C4 / C5 / C6 / C7 は推論で固定できる範囲を K 非依存に検査する。
//   実際の K=5 の境界は ISRSemanticValidationTests の KB-1〜KB-5 が担当する。
//==============================================================================
static void runRb55 (const std::string& root)
{
    beginCase ("RB-55 failure signal invariants (K independent)");

    const auto coordinatorCpp =
        readFileUtf8 (root + "/src/audioengine/ISRRuntimePublicationCoordinator.cpp");
    check (! coordinatorCpp.empty(), "RB-55 the coordinator source is readable");

    // ★ Issue #309 C 案: the matched-slot sequence now lives in signalMatchedSlot and the
    //   route selection in postRecoveryFailureSignalImpl. Inspect all three bodies together.
    const auto post = bodyOf (coordinatorCpp, "void RuntimeIntentCoordinator::postRecoveryFailureSignal")
                    + bodyOf (coordinatorCpp, "bool RuntimeIntentCoordinator::signalMatchedSlot")
                    + bodyOf (coordinatorCpp, "bool RuntimeIntentCoordinator::postRecoveryFailureSignalImpl");
    check (! post.empty(), "RB-55 postRecoveryFailureSignal is found");

    // C3: 終端済みには届かない（state != Live で droppedTerminal）。
    check (contains (post, "w.state != static_cast<std::uint8_t>(ObligationState::Live)"),
           "RB-55 C3: a terminal obligation rejects the signal");
    check (contains (post, "recoveryFailureSignalDroppedTerminalCount_"),
           "RB-55 C3: the terminal drop is counted");

    // C5: slot 再利用で古い id の signal が新しい obligation に届かない。
    check (contains (post, "w.obligationId != obligationId"),
           "RB-55 C5: a slot reuse is detected by the id check");
    check (contains (post, "recoveryFailureSignalDroppedStaleCount_"),
           "RB-55 C5: a stale signal is counted");

    // C7: saturation は K で止まる（pending は K を超えない）。
    check (contains (post, "w.pending >= kMaxObligationConsecutiveFailures"),
           "RB-55 C7: pending saturates at K");
    check (contains (post, "recoveryFailureSignalSaturatedCount_"),
           "RB-55 C7: a saturated signal is counted");

    // C6: 終端化は単一の resolve authority を通る（liveCount を二重に減らさない）。
    const auto adjudicate =
        bodyOf (coordinatorCpp, "void RuntimeIntentCoordinator::adjudicateRecoveryFailureSignals");
    check (! adjudicate.empty(), "RB-55 the adjudicator is found");
    check (contains (adjudicate, "resolveRecoveryObligation"),
           "RB-55 C6: adjudication terminalizes through the single resolve authority");
    check (countOf (adjudicate, "resolveRecoveryObligation") == 1,
           "RB-55 C6: the resolve authority is used exactly once per terminal");

    // C1 / C4: pending は CAS の成功でだけ増える（片方の signal が消えない）。
    //   発行経路は 1 本の CAS であり、成功時にのみ pending+1 を書く。
    check (contains (post, "desired.pending = static_cast<std::uint8_t>(w.pending + 1);"),
           "RB-55 C1: the increment is written through the CAS");
    check (contains (post, "if (life.compare_exchange_strong(w, desired"),
           "RB-55 C1: the CAS result decides whether the signal is counted");

    // 裁定は「drain」と「終端」の 2 経路だが、どちらも 1 回の CAS である。
    check (contains (adjudicate, "compare_exchange_strong"),
           "RB-55 C2: adjudication commits through a CAS");

    endCase();
}

//==============================================================================
// RB-45 L2 + RB-54 C（全走査）: Published の解決点が製品コードで 1 か所
//==============================================================================
static void runPublishedSweep (const std::string& root)
{
    beginCase ("RB-54 C sweep: Published appears once in product code");

    const std::string files[] = {
        "src/audioengine/RuntimePublicationOrchestrator.cpp",
        "src/audioengine/RuntimePublicationOrchestrator.h",
        "src/audioengine/AudioEngine.h",
        "src/audioengine/AudioEngine.CtorDtor.cpp",
        "src/audioengine/AudioEngine.RebuildDispatch.cpp",
        "src/audioengine/AudioEngine.Transition.cpp",
        "src/audioengine/AudioEngine.Processing.ReleaseResources.cpp",
        "src/audioengine/AudioEngine.Processing.PrepareToPlay.cpp",
        "src/audioengine/RuntimePublishExecutor.h"
    };

    int total = 0;
    for (const auto& rel : files)
        total += countOf (readFileUtf8 (root + "/" + rel), "RecoveryOutcome::Published");

    // 設計 §3.4.2 (c): 製品コードで Published を渡すのは onPublishCommitted の 1 件だけ。
    check (total == 1, "RB-54 C: exactly one Published in the publish path files");

    endCase();
}

//==============================================================================
int main()
{
    std::printf ("=== C09S7ProducerContractTests (C09S-7 stage 10 producer RB) ===\n");

#ifdef CONVOPEQ_SOURCE_ROOT
    const std::string root = CONVOPEQ_SOURCE_ROOT;
#else
    const std::string root = "C:/VSC_Project/integ/ConvoPeq";
#endif

    runRb46();
    runRb44And54 (root);
    runRb45 (root);
    runRb58 (root);
    runRb56Structure (root);
    runShutdownStructure (root);
    runResolveStructure (root);
    runRb49 (root);
    runRb55 (root);
    runPublishedSweep (root);

    std::printf ("%d checks, %d failure(s)\n", g_checks, g_failures);
    if (g_failures == 0)
        std::printf ("C09S7ProducerContractTests: PASS (%d checks)\n", g_checks);
    return g_failures == 0 ? 0 : 1;
}
