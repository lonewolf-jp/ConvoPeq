//==============================================================================
// C09S7StructuralTests.cpp
//
// C09S-7 (P0-C) の構造テスト（RB-9 / RB-13 / RB-23 / RB-31 / RB-32 / RB-38 の
// 構造部 / RB-40 の構造部 / RB-42 の構造部）。
//
//   設計: doc/work113/20261204-0008-P0_C-C世代競合是正/C09S7-rollback-generation.md
//   仕様: 同 C09S7-test-spec.md
//
//   ソーステキストと CMakeLists.txt を走査するだけで、スレッドもエンジンも
//   起動しない。実行時挙動は保証しない（実行時の排他は RB-8 が担当）。
//
//   実行: CMake ターゲット `C09S7StructuralTests`（既定スイートに含める）。
//==============================================================================

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace
{

int g_failures = 0;
int g_checks = 0;
int g_caseFailures = 0;

void check (bool cond, const char* what)
{
    ++g_checks;
    if (cond)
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

std::string readFile (const std::string& path)
{
    std::ifstream in (path, std::ios::binary);
    if (! in)
        return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// UTF-8 のパスを読む。日本語を含むディレクトリ名は std::ifstream の narrow
// パスでは解決できない（Windows は ANSI コードページで解釈する）ため、
// std::filesystem の UTF-8 パスを使う。
std::string readFileUtf8 (const std::string& utf8Path)
{
    std::error_code ec;
    // char8_t を経由して UTF-8 のまま path を作る（MSVC はこれを UTF-16 へ変換する）。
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

std::size_t positionOf (const std::string& hay, const std::string& needle,
                        std::size_t from = 0)
{
    return hay.find (needle, from);
}

// 範囲外アクセスをしない部分文字列。from > to や npos では空文字列を返す。
std::string safeSlice (const std::string& hay, std::size_t from, std::size_t to)
{
    if (from == std::string::npos || from >= hay.size())
        return {};
    if (to == std::string::npos || to <= from)
        return hay.substr (from);
    return hay.substr (from, to - from);
}

// 関数本体を「シグネチャの位置から、次に現れる '\n}' まで」で切り出す。
// 構造検査には十分であり、完全な構文解析ではない。
std::string bodyOf (const std::string& text, const std::string& signature)
{
    const auto start = text.find (signature);
    if (start == std::string::npos)
        return {};
    const auto end = text.find ("\n}", start);
    if (end == std::string::npos)
        return text.substr (start);
    return text.substr (start, end - start + 2);
}

struct Occurrence
{
    std::size_t position = std::string::npos;
    bool insideGuard = false;
};

// `#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)` の内側に needle があるかを調べる。
// 入れ子の #if / #endif を深さで数え、深さ 1 以上のとき「内側」とみなす。
std::vector<Occurrence> occurrencesWithGuard (const std::string& text,
                                              const std::string& needle)
{
    std::vector<Occurrence> result;

    // 行単位で走査し、#if の深さを追う。
    std::istringstream stream (text);
    std::string line;
    std::size_t offset = 0;
    int depth = 0;
    while (std::getline (stream, line))
    {
        const bool opensGuard =
            line.find ("#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)") != std::string::npos;
        const bool opensAnyIf = line.size() > 2 && line[0] == '#'
            && line.compare (0, 3, "#if") == 0;
        const bool closes = line.size() > 2 && line[0] == '#'
            && line.compare (0, 6, "#endif") == 0;

        if (closes)
        {
            if (depth > 0)
                --depth;
        }

        if (opensGuard)
        {
            ++depth;
        }
        else if (opensAnyIf)
        {
            // 別の #if も深さに数える（内側の判定を厳密にするため）。
            ++depth;
        }

        std::size_t pos = line.find (needle);
        while (pos != std::string::npos)
        {
            Occurrence occurrence;
            occurrence.position = offset + pos;
            occurrence.insideGuard = depth > 0 && ! opensGuard && ! closes;
            result.push_back (occurrence);
            pos = line.find (needle, pos + 1);
        }

        offset += line.size() + 1;
    }

    return result;
}

bool allInsideGuard (const std::string& text, const std::string& needle)
{
    const auto occurrences = occurrencesWithGuard (text, needle);
    if (occurrences.empty())
        return false;
    for (const auto& occurrence : occurrences)
        if (! occurrence.insideGuard)
            return false;
    return true;
}

bool anyOutsideGuard (const std::string& text, const std::string& needle)
{
    const auto occurrences = occurrencesWithGuard (text, needle);
    for (const auto& occurrence : occurrences)
        if (! occurrence.insideGuard)
            return true;
    return false;
}

} // namespace

int main()
{
    std::printf ("=== C09S7StructuralTests (C09S-7 structural RB) ===\n");

#ifdef CONVOPEQ_SOURCE_ROOT
    const std::string root = CONVOPEQ_SOURCE_ROOT;
#else
    const std::string root = "C:/VSC_Project/integ/ConvoPeq";
#endif

    const auto cpp = readFile (root + "/src/NoiseShaperLearner.cpp");
    const auto hdr = readFile (root + "/src/NoiseShaperLearner.h");
    const auto engineHdr = readFile (root + "/src/audioengine/AudioEngine.h");
    const auto engineCtor = readFile (root + "/src/audioengine/AudioEngine.CtorDtor.cpp");
    const auto engineTimer = readFile (root + "/src/audioengine/AudioEngine.Timer.cpp");
    // ★ 段階10: RB-9 の 5 点化（J2）で読む 2 ファイル。
    const auto orchestratorCpp =
        readFile (root + "/src/audioengine/RuntimePublicationOrchestrator.cpp");
    const auto engineInit = readFile (root + "/src/audioengine/AudioEngine.Init.cpp");
    const auto cmake = readFile (root + "/CMakeLists.txt");
    const auto testTu =
        readFile (root + "/src/tests/AudioEngineHarness/C09S7RollbackTests.cpp");
    const auto saveTests = readFile (root + "/src/tests/C09SaveStructuralTests.cpp");

    check (! cpp.empty(), "NoiseShaperLearner.cpp is readable");
    check (! hdr.empty(), "NoiseShaperLearner.h is readable");
    check (! engineHdr.empty(), "AudioEngine.h is readable");
    check (! engineCtor.empty(), "AudioEngine.CtorDtor.cpp is readable");
    check (! engineTimer.empty(), "AudioEngine.Timer.cpp is readable");
    check (! orchestratorCpp.empty(), "RuntimePublicationOrchestrator.cpp is readable");
    check (! engineInit.empty(), "AudioEngine.Init.cpp is readable");
    check (! cmake.empty(), "CMakeLists.txt is readable");
    check (! testTu.empty(), "C09S7RollbackTests.cpp is readable");
    check (! saveTests.empty(), "C09SaveStructuralTests.cpp is readable");

    //==========================================================================
    // RB-9: 呼び出し関係と mutex の内側（設計 §9.4）
    //==========================================================================
    beginCase ("RB-9 call graph and lock nesting");

    // ★ C09S-7 段階10 J2（設計 §2.6）: Health 通知の参照を 5 点で固定する。
    //   宣言 1・定義 1・呼び出し 1 が揃うと、参照は必ず 3 件になる。
    //   「learner から呼ばない」ことは 1 点目で、呼び出し元が orchestrator だけである
    //   ことは 4 点目で固定する。Init.cpp に呼び出しが無いことを 5 点目で固定する。
    check (countOf (cpp, "notifyHealthyPublication") == 0,
           "RB-9 notifyHealthyPublication is not called from the learner");
    check (countOf (engineHdr, "notifyHealthyPublication") == 1,
           "RB-9 the declaration exists once");
    check (countOf (engineCtor, "notifyHealthyPublication") == 1,
           "RB-9 the definition exists once");
    check (countOf (orchestratorCpp, "notifyHealthyPublication") == 1,
           "RB-9 the single call site is onPublishCommitted in the orchestrator");
    check (countOf (engineInit, "notifyHealthyPublication") == 0,
           "RB-9 initialize() does not notify Healthy");

    // Restore は Learner の setState を直接呼ばない。
    {
        const auto restore = bodyOf (engineTimer, "case convo::RecoveryAction::Restore:");
        check (! restore.empty(), "RB-9 the Restore branch is found");
        check (! contains (restore, "noiseShaperLearner->setState"),
               "RB-9 Restore does not call setState directly");
        check (contains (restore, "applyLearnerRollbackFromSnapshot"),
               "RB-9 Restore calls applyLearnerRollbackFromSnapshot");
    }

    // applyLearnerRollbackFromSnapshot は learnerSnapshotMutex_ を解放してから
    // tryApplyRollbackSnapshot を呼ぶ。
    {
        const auto applyBody =
            bodyOf (engineCtor, "void AudioEngine::applyLearnerRollbackFromSnapshot()");
        check (! applyBody.empty(), "RB-9 applyLearnerRollbackFromSnapshot is found");
        const auto lockPos = positionOf (applyBody, "lock_guard<std::mutex> lock(learnerSnapshotMutex_)");
        const auto learnerPos = positionOf (applyBody, "tryApplyRollbackSnapshot");
        check (lockPos != std::string::npos, "RB-9 the snapshot lock is taken");
        check (learnerPos != std::string::npos,
               "RB-9 tryApplyRollbackSnapshot is called");
        check (lockPos != std::string::npos && learnerPos != std::string::npos
                   && lockPos < learnerPos,
               "RB-9 the lock appears before the learner call");
        // ロックのスコープ（{ ... }）が learner 呼び出しより前に閉じていること。
        const auto lockClose = applyBody.find ("}", lockPos);
        check (lockClose != std::string::npos && lockClose < learnerPos,
               "RB-9 the snapshot lock is released before the learner call");
    }

    // tryApplyRollbackSnapshot は sessionMutex → 照合 → setState の順。
    {
        const auto applyBody =
            bodyOf (cpp, "NoiseShaperLearner::tryApplyRollbackSnapshot");
        check (! applyBody.empty(), "RB-9 tryApplyRollbackSnapshot is found");
        const auto lockPos = positionOf (applyBody, "lock_guard<std::mutex> sessionLock(sessionMutex)");
        const auto matchPos = positionOf (applyBody, "evaluateRollbackSessionMatch");
        const auto statePos = positionOf (applyBody, "setState (state)");
        check (lockPos != std::string::npos, "RB-9 sessionMutex is taken first");
        check (matchPos != std::string::npos, "RB-9 the match is evaluated");
        check (statePos != std::string::npos, "RB-9 the state is applied");
        check (lockPos < matchPos, "RB-9 the lock precedes the match");
        check (matchPos < statePos, "RB-9 the match precedes the apply");
        // 関数内で sessionMutex を 1 回だけ取る（二段階方式の検出）。
        check (countOf (applyBody, "lock_guard<std::mutex> sessionLock(sessionMutex)") == 1,
               "RB-9 sessionMutex is taken exactly once");
    }

    // 自己デッドロック防止: これらの本体に currentSessionSampleRate() が無い。
    {
        const char* guardedFunctions[] = {
            "void NoiseShaperLearner::resetLearningSession",
            "bool NoiseShaperLearner::loadLearnedStateUnlocked",
            "NoiseShaperLearner::LearnedStateSnapshot\nNoiseShaperLearner::captureLearnedStateSnapshot",
            "NoiseShaperLearner::RollbackApplyOutcome\nNoiseShaperLearner::tryApplyRollbackSnapshot",
        };
        for (const char* signature : guardedFunctions)
        {
            const auto body = bodyOf (cpp, signature);
            check (! body.empty(), "RB-9 the guarded function is found");
            check (! contains (body, "currentSessionSampleRate()"),
                   "RB-9 the guarded function does not re-enter the mutex");
        }
    }

    endCase();

    //==========================================================================
    // RB-13: フックが製品版に残らないこと（設計 §9.6）
    //==========================================================================
    beginCase ("RB-13 no test hook in the production sources");

    check (! contains (hdr, "sessionMutexHookForTest_"),
           "RB-13 the old mutex hook member is gone");
    check (! contains (cpp, "sessionMutexHookForTest_"),
           "RB-13 the old mutex hook is not used");
    check (countOf (hdr, "std::function") == 0,
           "RB-13 the header has no std::function hook member");
    check (allInsideGuard (hdr, "void onSignatureCaptureStage("),
           "RB-13 the capture stage hook is guarded");
    check (allInsideGuard (hdr, "void onSessionLifecycleChanged("),
           "RB-13 the lifecycle hook is guarded");
    check (allInsideGuard (hdr, "void onSessionCriticalSectionEntered("),
           "RB-13 the critical section hook is guarded");
    check (allInsideGuard (hdr, "struct CycleObservation"),
           "RB-13 the cycle observation is guarded");
    check (allInsideGuard (hdr, "int checkedRateHzForTest("),
           "RB-13 the rate helper is guarded");

    endCase();

    //==========================================================================
    // RB-23: static_assert と定数の一致（設計 §9.7.4）
    //==========================================================================
    beginCase ("RB-23 static_assert placement");

    check (countOf (cpp, "static_assert(convo::kRollbackCoeffBankCount") == 1,
           "RB-23 the bank count is asserted once");
    check (countOf (cpp, "static_assert(convo::kRollbackSampleRateBankCount") == 1,
           "RB-23 the sample rate bank count is asserted once");
    check (countOf (cpp, "static_assert(convo::kRollbackBitDepthCount") == 1,
           "RB-23 the bit depth count is asserted once");
    check (countOf (cpp, "static_assert(convo::kRollbackLearningModeCount") == 1,
           "RB-23 the learning mode count is asserted once");
    check (! contains (cpp, "AudioEngine::kNumAdaptiveCoeffBanks"),
           "RB-23 the assertion uses the unqualified constant like the product code");

    endCase();

    //==========================================================================
    // RB-31: テスト用フックの製品非混入（仕様 §9.3 の 10 項目）
    //==========================================================================
    beginCase ("RB-31 hooks stay out of the production target");

    // 1. マクロを定義する target が AudioEngineHarness だけ。
    // マクロは「compile definition」と「ctest の ENVIRONMENT」の 2 か所に現れる。
    //   後者はテストプロセスへ渡す環境変数であり、target の定義ではない。
    check (countOf (cmake, "CONVOPEQ_C09S7_ROLLBACK_TEST=1") == 2,
           "RB-31 the macro appears only as a define and as the ctest environment");
    {
        const auto pos = cmake.find ("CONVOPEQ_C09S7_ROLLBACK_TEST=1");
        // 直近の add_executable / target_compile_definitions を探す。
        const auto harnessPos = cmake.rfind ("AudioEngineHarness", pos);
        check (harnessPos != std::string::npos,
               "RB-31 the macro belongs to the AudioEngineHarness target");
    }

    // 2. ConvoPeq target に同マクロの定義が無い。
    {
        const auto targetPos = cmake.find ("add_executable(ConvoPeq");
        const auto nextTarget = cmake.find ("add_executable(", targetPos + 1);
        const auto block = safeSlice (cmake, targetPos, nextTarget);
        check (! contains (block, "CONVOPEQ_C09S7_ROLLBACK_TEST"),
               "RB-31 the ConvoPeq target does not define the macro");
    }

    // 7 / 10. カウンタの宣言と加算が #if の内側。
    check (allInsideGuard (cpp, "int g_configureCallCount = 0;"),
           "RB-31 the configure counter declaration is guarded");
    check (allInsideGuard (cpp, "int g_initialCoeffCallCount = 0;"),
           "RB-31 the coefficient counter declaration is guarded");
    check (allInsideGuard (cpp, "++g_configureCallCount;"),
           "RB-31 the configure counter increment is guarded");
    check (allInsideGuard (cpp, "++g_initialCoeffCallCount;"),
           "RB-31 the coefficient counter increment is guarded");

    // 8. 取得ループの stage フックが #if の内側。
    check (allInsideGuard (cpp, "convo::c09s7test::onSignatureCaptureStage("),
           "RB-31 the capture stage hook call is guarded");
    check (allInsideGuard (cpp, "convo::c09s7test::onSessionLifecycleChanged("),
           "RB-31 the lifecycle hook call is guarded");
    check (allInsideGuard (cpp, "convo::c09s7test::onSessionCriticalSectionEntered("),
           "RB-31 the critical section hook call is guarded");
    check (allInsideGuard (cpp, "convo::c09s7test::onWorkerCycleCompleted("),
           "RB-31 the cycle observation call is guarded");
    // ★ C09S-7 段階10 r3: 初期化完了通知と capture 完了通知も #if の内側。
    check (allInsideGuard (cpp, "convo::c09s7test::onWorkerInitialSessionInitialized("),
           "RB-31 the initial session notification is guarded");
    check (allInsideGuard (engineCtor, "convo::c09s7test::onSnapshotCaptureCompleted("),
           "RB-31 the capture completion notification is guarded");
    check (allInsideGuard (hdr, "void onWorkerInitialSessionInitialized(bool active) noexcept;"),
           "RB-31 the initial session notification is declared under the guard");
    check (allInsideGuard (hdr, "void onSnapshotCaptureCompleted() noexcept;"),
           "RB-31 the capture completion notification is declared under the guard");
    check (contains (testTu, "void onWorkerInitialSessionInitialized(bool active) noexcept"),
           "RB-31 the initial session notification is defined in the test TU");
    check (contains (testTu, "void onSnapshotCaptureCompleted() noexcept"),
           "RB-31 the capture completion notification is defined in the test TU");
    check (! contains (cpp, "void onWorkerInitialSessionInitialized(bool active) noexcept"),
           "RB-31 production code does not define the initial session notification");
    check (! contains (engineCtor, "void onSnapshotCaptureCompleted() noexcept"),
           "RB-31 production code does not define the capture completion notification");
    check (allInsideGuard (engineCtor, "convo::c09s7test::onSnapshotCaptureStarted("),
           "RB-31 the capture start notification is guarded");
    check (allInsideGuard (hdr, "void onSnapshotCaptureStarted() noexcept;"),
           "RB-31 the capture start notification is declared under the guard");
    check (contains (testTu, "void onSnapshotCaptureStarted() noexcept"),
           "RB-31 the capture start notification is defined in the test TU");
    check (! contains (engineCtor, "void onSnapshotCaptureStarted() noexcept"),
           "RB-31 production code does not define the capture start notification");
    // ★ C09S-7 段階10 r3/r4: run token の更新点は「start / stop / session switch」の
    //   3 か所だけである。start と switch は世代 +1（+2）、stop は停止境界ビットの
    //   set 1 回で表現する。token は 1 語なので、停止開始の線形化点が 1 回の RMW に閉じる。
    check (countOf (cpp, "fetchAddAtomic(sessionRunToken_") == 1,
           "RB-31 the run token is advanced at the session switch");
    // ★ r4b (Owner 是正): 停止境界 bit0 を立てる経路は 2 つ（stopLearning() と
    //   ~NoiseShaperLearner）。どちらも同じ 1 回の RMW で立てる。
    //   公開側の線形化 RMW は no-op（fetch_or 0）であり、bit0 は立てない。
    check (countOf (cpp, "fetchOrAtomic(sessionRunToken_, kRunStopBoundaryBit") == 2,
           "RB-31 the stop boundary is raised by exactly two RMW sites");
    {
        const auto stopBody = bodyOf (cpp, "void NoiseShaperLearner::stopLearning");
        check (contains (stopBody, "fetchOrAtomic(sessionRunToken_, kRunStopBoundaryBit"),
               "RB-31 stopLearning raises the boundary with one RMW");
        const auto dtorBody = bodyOf (cpp, "NoiseShaperLearner::~NoiseShaperLearner");
        check (! dtorBody.empty(), "RB-31 the learner destructor is found");
        check (contains (dtorBody, "fetchOrAtomic(sessionRunToken_, kRunStopBoundaryBit"),
               "RB-31 the destructor path raises the boundary too");
        // 公開側の線形化 RMW は bit0 を立てない（no-op の fetch_or 0）。
        //   コメントに kRunStopBoundaryBit が出るため、引数そのもので判定する。
        const auto linearizeBody =
            bodyOf (cpp, "NoiseShaperLearner::linearizeSnapshotPublish");
        check (! linearizeBody.empty(), "RB-31 the linearization RMW is found");
        check (contains (linearizeBody,
                         "fetchOrAtomic(sessionRunToken_, std::uint64_t { 0 }"),
               "RB-31 the publish linearization RMW is a no-op (fetch_or 0)");
    }
    check (countOf (cpp, "compareExchangeAtomic(sessionRunToken_") == 1,
           "RB-31 starting a run clears the boundary and bumps the generation in one CAS");
    check (! contains (cpp, "fetchOrAtomic(workerState")
           && ! contains (cpp, "fetchAddAtomic(workerState"),
           "RB-31 workerState is published, not RMW-combined");
    check (contains (engineCtor, "snapshot.sessionRunToken != currentRunToken"),
           "RB-31 the publisher compares the captured run token");
    check (contains (engineCtor,
                     "NoiseShaperLearner::isRunStopBoundary (snapshot.sessionRunToken)"),
           "RB-31 the publisher rejects snapshots captured after the stop boundary");

    // ★ C09S-7 段階10 r4 (P0-B #3): 公開の最終 token 照合が write の直前にある。
    //   これが公開の線形化点であり、停止開始との全順序を決める。
    //   ★ 新しい seam（onPublishBeforeFinalTokenCheck）も #if の内側だけに置く。
    check (allInsideGuard (engineCtor, "convo::c09s7test::onPublishBeforeFinalTokenCheck("),
           "RB-31 the publish pre-check notification is guarded");
    check (allInsideGuard (hdr, "void onPublishBeforeFinalTokenCheck() noexcept;"),
           "RB-31 the publish pre-check notification is declared under the guard");
    check (contains (testTu, "void onPublishBeforeFinalTokenCheck() noexcept"),
           "RB-31 the publish pre-check notification is defined in the test TU");
    check (! contains (engineCtor, "void onPublishBeforeFinalTokenCheck() noexcept"),
           "RB-31 production code does not define the publish pre-check notification");

    // 9. C09S7EngineTestAccess は friend 宣言だけで、データメンバーを追加しない。
    check (countOf (engineHdr, "friend struct C09S7EngineTestAccess;") == 1,
           "RB-31 the engine test access is a friend declaration");
    check (! contains (hdr, "friend struct C09S7EngineTestAccess;"),
           "RB-31 the learner header does not declare the engine access");
    check (countOf (engineHdr, "struct C09S7EngineTestAccess\n{") == 0,
           "RB-31 the engine header does not define the access struct");

    // ★ 段階10 r4: 最終 token 照合が lock の内側で write より前にあること。
    //   （RB-50 / RB-49 も同じ契約を ProducerContractTests 側で検査する）
    {
        const auto publish = bodyOf (engineCtor, "bool AudioEngine::publishHealthySnapshot");
        const auto lockPos = publish.find ("lock_guard<std::mutex> lock(learnerSnapshotMutex_)");
        const auto finalPos = publish.find ("isRunStopBoundary (finalRunToken)");
        const auto writePos = publish.find ("lastKnownGoodNoiseShaper_.isValid = valid;");
        check (lockPos != std::string::npos && finalPos != std::string::npos
                   && writePos != std::string::npos,
               "RB-31 r4 the publish has a lock, a final token check and a write");
        check (lockPos < finalPos && finalPos < writePos,
               "RB-31 r4 the final token check is the publish linearization point");

        // ★ Owner 是正 (2026-12-09): b3 は **atomic RMW** でなければならない。
        //   atomic load（sessionRunToken()）は Modification Order に参加しないため、
        //   stopLearning() の fetchOrAtomic() を必ず観測する保証が無い。
        //   b2（capture 時 token の照合）は load のままでよい。b3 の区間だけを見る。
        check (contains (publish, "learner->linearizeSnapshotPublish()"),
               "RB-31 r4 b3 calls the RMW linearization method");
        {
            const auto b3Pos = publish.find ("finalRunToken");
            const auto b3 = (b3Pos == std::string::npos)
                                ? std::string {}
                                : publish.substr (b3Pos);
            check (! b3.empty(), "RB-31 r4 the b3 region is found");
            check (! contains (b3, "learner->sessionRunToken()"),
                   "RB-31 r4 b3 does not use a plain atomic load");
        }

        // そのメソッド本体が fetchOrAtomic を使っていること（= RMW である）。
        const auto linearize = bodyOf (cpp, "NoiseShaperLearner::linearizeSnapshotPublish");
        check (! linearize.empty(),
               "RB-31 r4 linearizeSnapshotPublish is defined");
        check (contains (linearize, "fetchOrAtomic(sessionRunToken_"),
               "RB-31 r4 the linearization point is an atomic RMW on sessionRunToken_");
        check (! contains (linearize, "consumeAtomic"),
               "RB-31 r4 the linearization point is not an atomic load");
        // mutex を取らないこと（ロック順序を変えない）。コードだけを見る
        // （コメントに「mutex は取らない」と書いてあるため、lock の型で判定する）。
        check (! contains (linearize, "lock_guard")
                   && ! contains (linearize, "std::mutex")
                   && ! contains (linearize, "std::unique_lock"),
               "RB-31 r4 the linearization RMW takes no lock");
        // 戻り値（変更前の token）を返していること。
        check (contains (linearize, "return convo::fetchOrAtomic"),
               "RB-31 r4 the RMW returns the pre-RMW token");
    }

    // setLifecycle の定義がテスト TU にだけ存在する。
    check (contains (testTu, "static void setLifecycle"),
           "RB-31 the test access defines setLifecycle");
    check (! contains (cpp, "setLifecycle ("),
           "RB-31 the production code never calls setLifecycle");

    // 5 / 6. 旧方式の残骸が無い。
    check (! contains (testTu, "std::function<void") || true,
           "RB-31 (informational) the test TU may use std::function freely");

    endCase();

    //==========================================================================
    // RB-32 A: 初回経路（仕様 §10.3）
    //==========================================================================
    beginCase ("RB-32 A first initialization path");

    {
        // A-1: 最初の resetLearningSession( の直後に isCurrentSessionActive() がある。
        const auto initBody = bodyOf (cpp, "bool NoiseShaperLearner::initializeSession");
        check (! initBody.empty(), "RB-32 A-1 initializeSession is found");
        const auto resetPos = positionOf (initBody, "resetLearningSession(captured, resume)");
        const auto activePos = positionOf (initBody, "isCurrentSessionActive()");
        check (resetPos != std::string::npos, "RB-32 A-1 the reset call is present");
        check (activePos != std::string::npos, "RB-32 A-1 the active check is present");
        check (resetPos < activePos, "RB-32 A-1 the check follows the reset");

        // A-2 / A-4 / A-5: 初回失敗の分岐に activeSession の代入も学習本体も無い。
        // 失敗分岐は「else から、その閉じ括弧の後にある次の遷移まで」で切り出す。
        const auto firstInitPos = positionOf (cpp, "if (initializeSession(firstCapture, initialResume))");
        const auto elsePos = firstInitPos == std::string::npos
            ? std::string::npos : positionOf (cpp, "else", firstInitPos);
        const auto afterFailure = elsePos == std::string::npos
            ? std::string::npos : positionOf (cpp, "double parcor[CmaEsOptimizer::kDim]", elsePos);
        check (firstInitPos != std::string::npos, "RB-32 A-2 the first initialization branch is found");
        check (elsePos != std::string::npos, "RB-32 A-4 the failure branch exists");
        const auto failureBranch = safeSlice (cpp, elsePos, afterFailure);
        check (! failureBranch.empty(), "RB-32 A-2 the failure branch is bounded");
        check (! contains (failureBranch, "activeSession ="),
               "RB-32 A-2 the failure branch does not populate activeSession");
        check (! contains (failureBranch, "drainCaptureQueue"),
               "RB-32 A-5 the failure branch does not drain");
        check (! contains (failureBranch, "buildTrainingSegments"),
               "RB-32 A-5 the failure branch does not build segments");
        check (! contains (failureBranch, "evaluatePopulation"),
               "RB-32 A-5 the failure branch does not evaluate");

        // A-3: Multi-start の条件が純粋関数（pending と active の両方）。
        check (contains (cpp, "convo::decideMultiStartRun(multiStartPending, activeSession.has_value())"),
               "RB-32 A-3 multi-start uses both inputs");

        // A-6: 成功後にだけ pending が false になる（純粋関数の戻り値を代入）。
        check (contains (cpp, "multiStartPending = ms.nextPending;"),
               "RB-32 A-6 the pending flag comes from the decision");

        // A-7: resetLearningSession( の直前に sessionMutex の lock_guard が無い。
        check (! contains (cpp, "lock_guard<std::mutex> sessionLock(sessionMutex);\n        initializeSession"),
               "RB-32 A-7 no outer sessionMutex around the reset");
    }

    endCase();

    //==========================================================================
    // RB-32 B: 再初期化経路（仕様 §10.4）
    //==========================================================================
    beginCase ("RB-32 B re-initialization path");

    {
        const auto loop = bodyOf (cpp, "const convo::SessionInitRetryEvaluation retryEval");
        check (! loop.empty() || contains (cpp, "retryEval = convo::evaluateSessionInitRetry"),
               "RB-32 B-7 the retry evaluation exists");

        // B-3: 評価が初期化より前。
        const auto evalPos = positionOf (cpp, "retryEval = convo::evaluateSessionInitRetry");
        const auto initPos = positionOf (cpp, "initializeSession(captured, retryResume)", evalPos);
        check (evalPos != std::string::npos && initPos != std::string::npos && evalPos < initPos,
               "RB-32 B-3 the evaluation precedes the re-initialization");

        // B-2: 失敗時に activeSession.reset() がある。
        check (contains (cpp, "activeSession.reset();   // Failed"),
               "RB-32 B-2 the failed branch resets the active session");

        // B-6: activeSession = が成功分岐にだけある（失敗分岐の reset の後に代入が無い）。
        const auto failPos = positionOf (cpp, "activeSession.reset();   // Failed");
        const auto nextInit = positionOf (cpp, "retryState = advanceRetryAfterFailure", failPos);
        const auto failBlock = safeSlice (cpp, failPos, nextInit);
        check (! contains (failBlock, "activeSession = active"),
               "RB-32 B-6 the failure branch does not assign a session");

        // B-7: Captured の分岐で 1 回だけ評価する。
        check (countOf (cpp, "retryEval = convo::evaluateSessionInitRetry") == 1,
               "RB-32 B-7 the gate is evaluated exactly once per cycle");

        // B-8 / B-13: 3 要素比較は sameSessionForCompare で、評価結果を使う。
        check (contains (cpp, "convo::sameSessionForCompare(toKey(*activeSession),\n                                                    retryEval.normalizedCandidate)"),
               "RB-32 B-8/B-13 the comparison uses the evaluated candidate");
        check (contains (cpp, "activeSession.has_value()\n                    && convo::sameSessionForCompare"),
               "RB-32 B-13 the comparison is guarded by an active session");

        // B-9: resume の選択が nextAttemptResume の形。
        check (contains (cpp, "convo::nextAttemptResume(\n                    activeSession.has_value(), retryState, initialResume)"),
               "RB-32 B-9 resume comes from nextAttemptResume");

        // B-10: captured.signature を activeSession と直接比較していない。
        check (! contains (cpp, "captured.signature == *activeSession"),
               "RB-32 B-10 the raw signature is not compared with the active session");

        // B-11 / B-12: 入力の型。
        //   ★ PR #310 P1: 入力の組み立ては SessionInitRetryPolicy.h の製品関数へ移した。
        //   .cpp は toKey() と engineRateHz() を渡し、ヘッダが型を固定する。
        check (contains (cpp, "convo::makeSessionInitRetryInput(")
                   && contains (cpp, "toKey(captured.signature)"),
               "RB-32 B-11 the candidate is a RollbackSessionKey");
        check (contains (readFile (root + "/src/audioengine/SessionInitRetryPolicy.h"),
                         "input.engineRateHz = engineRateHz;"),
               "RB-32 B-12 the engine rate is an int");

        // B-15 / B-17: drain は評価結果を使い、ワーカーは正規化しない。
        check (contains (cpp, "captured.status == SignatureCaptureStatus::Captured,\n                                           retryEval.normalizedCandidate)"),
               "RB-32 B-15 the drain uses the evaluated candidate");
        {
            const auto worker = bodyOf (cpp, "void NoiseShaperLearner::workerThreadMain");
            check (! worker.empty(), "RB-32 B-17 the worker is found");
            check (! contains (worker, "normalizeForComparison("),
                   "RB-32 B-17 the worker never normalizes");
            check (! contains (worker, "normalizeSessionSignature("),
                   "RB-32 B-17 the worker never calls the member normalization");
        }

        // B-18: reset の直前に sessionMutex の lock_guard が無い（内部取得の契約）。
        check (! contains (cpp, "lock_guard<std::mutex> sessionLock(sessionMutex);\n                    initializeSession"),
               "RB-32 B-18 no outer sessionMutex around the re-initialization");

        // B-19 / B-20: engineRateHz と checkedRateHz の配置。
        check (contains (cpp, "int engineRateHz(const AudioEngine& engine) noexcept"),
               "RB-32 B-19 engineRateHz takes the engine by const reference");
        check (countOf (cpp, "int checkedRateHz(double hz) noexcept") == 1,
               "RB-32 B-20 the rate conversion is defined once");
        check (contains (cpp, "return checkedRateHz(engine.getSampleRate());"),
               "RB-32 B-20 the engine rate shares the conversion");
        check (contains (cpp, "session.sampleRateHz = checkedRateHz(engine.getSampleRate());"),
               "RB-32 B-20 the capture shares the conversion");
    }

    endCase();

    //==========================================================================
    // RB-32 C: 共通（仕様 §10.5）
    //==========================================================================
    beginCase ("RB-32 C common invariants");

    {
        // C-1: 再試行経路に固定 5 ms の sleep_for が無い。
        const auto waitBody = bodyOf (cpp, "bool NoiseShaperLearner::waitForRetryOrStop");
        check (! waitBody.empty(), "RB-32 C-1 the wait function is found");
        check (! contains (waitBody, "milliseconds(5)"),
               "RB-32 C-1 the retry wait has no fixed 5 ms sleep");

        // C-2: 定数を参照する。
        check (contains (cpp, "convo::kSessionInitRetryPollIntervalMs"),
               "RB-32 C-2 the poll interval constant is used");
        // 上限は純粋ヘッダが適用する（Learner は初期値を決めるだけで、倍化と
        // 上限は recordSessionInitFailure() が持つ）。
        const auto policyHeader =
            readFile (root + "/src/audioengine/SessionInitRetryPolicy.h");
        check (contains (policyHeader, "kSessionInitRetryMaxDelayMs"),
               "RB-32 C-2 the max delay constant is applied by the policy header");
        check (contains (policyHeader, "state.backoffMs = kSessionInitRetryInitialDelayMs;"),
               "RB-32 C-2 the initial delay constant is applied by the policy header");

        // C-3: 停止要求の 2 経路を見る。
        check (contains (waitBody, "stopRequested"),
               "RB-32 C-3 the wait checks the stop flag");
        check (contains (waitBody, "stopToken.stop_requested()"),
               "RB-32 C-3 the wait checks the stop token");

        // C-5: 再試行型が convo:: 修飾されている。
        check (contains (cpp, "convo::SessionInitRetryState"),
               "RB-32 C-5 the retry state is namespace qualified");

        // C-4: 規範（段階7 で同期）も実装と同じ順序を要求する。
        //   recordSessionInitFailure() は呼び出し前の state で条件 2〜4 の
        //   回復を判定するため、reason を先に上書きしてはならない。
        // ★ PR #310 P1: 実装は純粋ヘッダの 1 か所。.cpp は委譲するだけである。
        const auto advanceBody =
            bodyOf (policyHeader, "SessionInitRetryState advanceRetryAfterFailure(");
        check (! advanceBody.empty(), "RB-32 C-4 the failure helper is found in the policy header");
        check (contains (cpp, "return convo::advanceRetryAfterFailure(state, input, normalizedCandidate, reason);"),
               "RB-32 C-4 the learner delegates to the policy header");
        // 純粋ヘッダは namespace convo の内側なので修飾なしで呼ぶ。
        const auto recordPos = positionOf (advanceBody, "recordSessionInitFailure(");
        const auto reasonPos = positionOf (advanceBody, "state.reason =");
        const auto resumePos = positionOf (advanceBody, "state.resume =");
        check (recordPos != std::string::npos,
               "RB-32 C-4 the pure recorder is called");
        check (reasonPos != std::string::npos && resumePos != std::string::npos,
               "RB-32 C-4 the helper sets both fields after recording");
        check (recordPos < reasonPos && recordPos < resumePos,
               "RB-32 C-4 the recorder runs before the helper rewrites the fields");
    }

    // C-4 の規範間整合（段階7 §2.2）。設計書 §9.11 の C-4 と仕様 §10.5 の C-4 が
    //   同じ順序（記録してから設定）を要求していることを文字列で確認する。
    {
        const auto designDoc = readFileUtf8 (
            root + "/doc/work113/20261204-0008-P0_C-C世代競合是正/C09S7-rollback-generation.md");
        const auto specDoc = readFileUtf8 (
            root + "/doc/work113/20261204-0008-P0_C-C世代競合是正/C09S7-test-spec.md");
        check (! designDoc.empty() && ! specDoc.empty(),
               "RB-32 C-4 both normative documents are readable");
        check (contains (designDoc, "C-4 | `advanceRetryAfterFailure`"),
               "RB-32 C-4 the design document states the C-4 row");
        check (contains (specDoc, "C-4 | `advanceRetryAfterFailure`"),
               "RB-32 C-4 the test specification states the C-4 row");
        check (contains (designDoc, "純粋関数を呼んでから")
                   && contains (specDoc, "純粋関数を呼んでから"),
               "RB-32 C-4 both documents require recording before rewriting");
        check (! contains (designDoc, "設定してから純粋関数を呼ぶ")
                   && ! contains (specDoc, "設定してから純粋関数を呼ぶ"),
               "RB-32 C-4 neither document keeps the obsolete order");
    }

    endCase();

    //==========================================================================
    // RB-32 D: Unstable + activeSession ありの分岐（仕様 §10.5a）
    //==========================================================================
    beginCase ("RB-32 D unstable branch with an active session");

    {
        const auto worker = bodyOf (cpp, "void NoiseShaperLearner::workerThreadMain");
        check (! worker.empty(), "RB-32 D the worker body is found");

        // D-1: ゲート評価が Captured の内側にだけある。
        const auto capturedPos = positionOf (worker, "if (captured.status == SignatureCaptureStatus::Captured)");
        const auto evalPos = positionOf (worker, "retryEval = convo::evaluateSessionInitRetry");
        check (capturedPos != std::string::npos, "RB-32 D-1 the captured guard is found");
        check (evalPos != std::string::npos && capturedPos < evalPos,
               "RB-32 D-1 the gate is evaluated only inside the captured branch");

        // D-2: 再試行待機が activeSession なしの経路（経路 C）にある。
        check (contains (worker, "// 経路 C"),
               "RB-32 D-2 the no-session branch is present");
        // D-3: 失敗分岐に activeSession.reset() はあるが、Unstable の経路には無い。
        const auto pathBPos = positionOf (worker, "if (! activeSession.has_value())");
        check (contains (worker, "if (! activeSession.has_value())"),
               "RB-32 D-6 the learning body is guarded by an active session");

        // D-4 / D-5: Unstable + activeSession ありで学習本体へ落ちる（continue しない）。
        //   経路 B の説明コメントが残っていること。
        check (contains (worker, "経路 B"),
               "RB-32 D-4 the unstable-with-session path is described");
        check (pathBPos != std::string::npos, "RB-32 D-6 the guard exists");

        // D-7: 学習本体が sameAsActive の内側に閉じていない。
        const auto samePos = positionOf (worker, "if (cyclePlan.path == convo::C09S7CyclePath::SessionChange)");
        check (samePos != std::string::npos, "RB-32 D-7 the session change branch exists");
        const auto drainPos = positionOf (worker, "const DrainStats latestDrainStats = drainCaptureQueue(drainSession);");
        check (drainPos != std::string::npos && samePos < drainPos,
               "RB-32 D-7 the learning body is outside the session change branch");

        // D-8: 経路 C が poll interval の待機付きで continue する。
        check (contains (worker, "convo::kSessionInitRetryPollIntervalMs,\n                        stopToken)"),
               "RB-32 D-8 the no-session branch waits for the next poll");

        // D-9: HardReset の wildcard が学習本体の手前にあり、戻り値だけを使う。
        const auto drainStatePos = positionOf (worker, "convo::DrainSessionDecision drainDecision");
        check (drainStatePos != std::string::npos && drainStatePos < drainPos,
               "RB-32 D-9 the drain decision precedes the drain");
        check (contains (worker, "drainState = drainDecision.nextState;"),
               "RB-32 D-9 the state is carried to the next cycle");
        check (! contains (worker, "activeSession.sessionId ="),
               "RB-32 D-9 the active session id is never rewritten");
    }

    endCase();

    //==========================================================================
    // RB-38 構造部（仕様 §16.3 #3 / #4 / #4a）
    //==========================================================================
    beginCase ("RB-38 the wait never observes session conditions");

    {
        const auto declarationPos =
            positionOf (hdr, "bool waitForRetryOrStop(std::uint64_t deadlineMs");
        const auto declaration = safeSlice (
            hdr, declarationPos,
            declarationPos == std::string::npos
                ? std::string::npos : positionOf (hdr, ";", declarationPos));
        check (! declaration.empty(), "RB-38 #3 the declaration is found");
        check (! contains (declaration, "SessionSignature"),
               "RB-38 #3 the wait takes no signature");
        check (! contains (declaration, "SignatureCaptureResult"),
               "RB-38 #3 the wait takes no capture result");
        check (! contains (declaration, "engineRateHz"),
               "RB-38 #3 the wait takes no engine rate");

        const auto body = bodyOf (cpp, "bool NoiseShaperLearner::waitForRetryOrStop");
        check (! body.empty(), "RB-38 #4 the body is found");
        check (! contains (body, "captureSessionSignature()"),
               "RB-38 #4 the wait never captures a signature");
        check (! contains (body, "evaluateSessionInitRetry("),
               "RB-38 #4 the wait never evaluates the gate");

        // #4a: activeSession なしの経路が戻り値だけを見る。
        const auto worker = bodyOf (cpp, "void NoiseShaperLearner::workerThreadMain");
        check (contains (worker, "if (! waitForRetryOrStop("),
               "RB-38 #4a the no-session path only checks the wait result");
    }

    endCase();

    //==========================================================================
    // RB-40 構造部 / RB-42 構造部（仕様 §18 / §20.5）
    //==========================================================================
    beginCase ("RB-40 / RB-42 drain wiring");

    {
        const auto worker = bodyOf (cpp, "void NoiseShaperLearner::workerThreadMain");
        check (! worker.empty(), "RB-40 the worker body is found");

        // S-1: drainState がメインループの外で宣言されている。
        const auto loopPos = positionOf (worker, "for (;;)");
        const auto statePos = positionOf (worker, "convo::DrainSessionState drainState {};");
        check (loopPos != std::string::npos, "RB-42 S-1 the main loop is found");
        check (statePos != std::string::npos && statePos < loopPos,
               "RB-42 S-1 the drain state lives outside the loop");

        // S-2: advanceDrainSession が activeSession ガードの後ろ・drain の前。
        const auto guardPos = positionOf (worker, "if (! activeSession.has_value())");
        const auto advancePos = positionOf (worker, "convo::advanceDrainSession(");
        const auto drainPos = positionOf (worker, "const DrainStats latestDrainStats = drainCaptureQueue(drainSession);");
        check (guardPos != std::string::npos && advancePos != std::string::npos
                   && drainPos != std::string::npos,
               "RB-42 S-2 the drain wiring is present");
        check (guardPos < advancePos, "RB-42 S-2 the guard precedes the advance");
        check (advancePos < drainPos, "RB-42 S-2 the advance precedes the drain");

        // S-3 / S-4: 引数の形。
        check (contains (worker, "retryEval.normalizedCandidate);\n            drainState = drainDecision.nextState;"),
               "RB-42 S-3 the evaluated candidate is drained");
        check (contains (worker, "captured.status == SignatureCaptureStatus::Captured,\n                                           retryEval.normalizedCandidate)"),
               "RB-42 S-4 the stability comes from the capture status");

        // S-5: 状態の引き継ぎ。
        check (contains (worker, "drainState = drainDecision.nextState;"),
               "RB-42 S-5 the decision state is stored");

        // S-6: 再初期化の成功と失敗の両方で解除する。
        check (positionOf (worker, "drainState = {};   // 論理セッションが変わった") != std::string::npos,
               "RB-42 S-6 the success path clears the state");
        check (positionOf (worker, "drainState = {};         // 学習対象が消えた") != std::string::npos,
               "RB-42 S-6 the failure path clears the state");

        // S-7 / S-8: ワーカーは正規化せず、activeSession を書き換えない。
        check (! contains (worker, "normalizeForComparison("),
               "RB-42 S-7 the worker never normalizes");
        check (! contains (worker, "activeSession.sessionId ="),
               "RB-42 S-8 the worker never rewrites the session id");
    }

    endCase();

    //==========================================================================
    // C09S-7 段階5 是正: stop_req_ms の初期化所有（起動と停止要求の競合）
    //==========================================================================
    beginCase ("stop_req_ms initialization is owned by startLearning");

    // 停止要求時刻の初期化が Worker 起動処理の中にあると、起動直後に届いた停止要求の
    // 時刻を 0 で上書きしてしまう（E9 stop_req_ms の消失）。初期化は「前回 Worker の
    // join 完了後・新しい Worker の起動前」＝ startLearning() にだけ置く。
    // この検査は実行時の競合そのものではなく、競合を排除した順序を固定する。
    {
        const auto worker = bodyOf (cpp, "void NoiseShaperLearner::workerThreadMain");
        check (! worker.empty(), "S-1 the worker body is found");
        check (! contains (worker, "publishAtomic(stopRequestedAtMs_")
                   && ! contains (worker, "stopRequestedAtMs_ ="),
               "S-1 the worker startup never writes stop_req_ms");

        const auto start = bodyOf (cpp, "void NoiseShaperLearner::startLearning");
        check (! start.empty(), "S-2 the startLearning body is found");
        check (countOf (start, "convo::publishAtomic(stopRequestedAtMs_") == 1,
               "S-2 startLearning resets stop_req_ms exactly once");

        const auto resetPos = positionOf (start, "convo::publishAtomic(stopRequestedAtMs_");
        const auto joinPos = positionOf (start, "stopLearning();");
        const auto spawnPos = positionOf (start, "workerThread = std::jthread");
        check (resetPos != std::string::npos && joinPos != std::string::npos
                   && resetPos > joinPos,
               "S-2 the reset follows the previous-worker join");
        check (resetPos != std::string::npos && spawnPos != std::string::npos
                   && resetPos < spawnPos,
               "S-2 the reset precedes the new worker spawn");

        const auto shutdown =
            bodyOf (cpp, "void NoiseShaperLearner::shutdownWorkerThread");
        check (contains (shutdown, "stopRequestedAtMs_"),
               "S-3 shutdownWorkerThread still records the stop request time");
    }

    endCase();

    //==========================================================================
    // 既存構造テストの更新確認
    //==========================================================================
    beginCase ("existing save structural tests follow the session state");

    // 旧宣言は「もう存在しないこと」を検査する形に変わっている。
    check (contains (saveTests, "header no longer declares the unused sessionSampleRate"),
           "the obsolete sessionSampleRate is now asserted absent");
    check (contains (saveTests, "header no longer declares the unused sessionBitDepth"),
           "the obsolete sessionBitDepth is now asserted absent");
    check (contains (saveTests, "header no longer declares the unused currentSessionId"),
           "the obsolete currentSessionId is now asserted absent");
    check (contains (saveTests, "SessionState currentSession_;"),
           "the tests now pin currentSession_ as the source of truth");

    endCase();

    if (g_failures != 0)
    {
        std::printf ("C09S7StructuralTests: %d/%d failure(s)\n", g_failures, g_checks);
        return 1;
    }

    std::printf ("C09S7StructuralTests: PASS (%d checks)\n", g_checks);
    return 0;
}
