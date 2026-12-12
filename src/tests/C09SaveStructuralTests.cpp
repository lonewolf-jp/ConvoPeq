//==============================================================================
// C09SaveStructuralTests.cpp — C-09 保存処理改善の構造テスト
//
// 目的:
//   C09S-1〜C09S-6 で合意した構造が製品コードに残っていることを固定する。
//   実行時挙動ではなく、ソース上の責務分離とロック順序を検査する。
//
// 対応:
//   N-1  : 保存ジョブが値スナップショットだけを保持し、owner の saveLearnedState を
//          呼ばない（I/O が owner lease の外にある）
//   N-10 : setState() が session 情報を書かない
//   N-12 : resetLearningSession() が Unlocked 版を呼び、二重ロックしない
//   N-13 : saveLearnedState() が Snapshot + 自由関数の薄いラッパーである
//
// 実行:
//   C09SaveStructuralTests（CTest target）
//==============================================================================

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace
{

int g_failures = 0;

void check (bool cond, const char* what)
{
    if (cond)
    {
        std::printf ("  [PASS] %s\n", what);
    }
    else
    {
        std::printf ("  [FAIL] %s\n", what);
        ++g_failures;
    }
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

bool contains (const std::string& hay, const std::string& needle)
{
    return hay.find (needle) != std::string::npos;
}

// 関数本体を名前から次の関数定義の手前まで切り出す（雑だが構造検査には十分）。
std::string sliceFrom (const std::string& text, const std::string& signature,
                       std::size_t maxLen = 4000)
{
    const auto pos = text.find (signature);
    if (pos == std::string::npos)
        return {};
    return text.substr (pos, maxLen);
}

} // namespace

int main()
{
    std::printf ("=== C09SaveStructuralTests (C-09 / C09S-1..S-6) ===\n");

#ifdef CONVOPEQ_SOURCE_ROOT
    const std::string root = CONVOPEQ_SOURCE_ROOT;
#else
    const std::string root = "C:/VSC_Project/integ/ConvoPeq";
#endif

    const auto cpp = readFile (root + "/src/NoiseShaperLearner.cpp");
    const auto hdr = readFile (root + "/src/NoiseShaperLearner.h");

    check (! cpp.empty(), "NoiseShaperLearner.cpp is readable");
    check (! hdr.empty(), "NoiseShaperLearner.h is readable");

    // ---- N-1: 保存ジョブは owner の saveLearnedState を呼ばない -----------------
    //   旧実装: lease->withOwner([filePath](NoiseShaperLearner& self)
    //              { self.saveLearnedState(...) });
    //   新実装: 値スナップショット + convo::writeLearnedStateFile(snapshot, file)
    check (! contains (cpp, "self.saveLearnedState"),
           "N-1 save job does not call owner saveLearnedState");
    check (contains (cpp, "convo::writeLearnedStateFile(snapshot, saveFile)"),
           "N-1 save job writes via owner-independent free function");
    check (contains (cpp, "captureLearnedStateSnapshot()"),
           "N-1 save job captures a value snapshot");
    check (contains (cpp, "lease->withOwner([](NoiseShaperLearner& self)"),
           "N-1 owner lease is used only for the failure notification");

    // ---- N-13: saveLearnedState は薄いラッパー --------------------------------
    {
        const auto body = sliceFrom (cpp, "bool NoiseShaperLearner::saveLearnedState", 600);
        check (! body.empty(), "N-13 saveLearnedState definition found");
        check (contains (body, "writeLearnedStateFile"),
               "N-13 saveLearnedState delegates to writeLearnedStateFile");
        check (contains (body, "captureLearnedStateSnapshot"),
               "N-13 saveLearnedState captures a snapshot");
        // 直接メンバーを読んでいない（session 情報は snapshot 経由）。
        check (! contains (body, "currentSession_"),
               "N-13 saveLearnedState does not read currentSession_ directly");
    }

    // ---- 自由関数が owner を参照しない ----------------------------------------
    {
        const auto body = sliceFrom (cpp, "bool writeLearnedStateFile", 1800);
        check (! body.empty(), "writeLearnedStateFile definition found");
        check (! contains (body, "NoiseShaperLearner&"),
               "writeLearnedStateFile never takes a learner reference");
        check (! contains (body, "self."),
               "writeLearnedStateFile never dereferences a learner");
        check (contains (body, "snapshot.sampleRate"),
               "writeLearnedStateFile uses the snapshot sampleRate");
        check (contains (body, "snapshot.bitDepth"),
               "writeLearnedStateFile uses the snapshot bitDepth");
    }

    // ---- N-10: setState は session 情報を書かない ------------------------------
    //   ★ C09S-7 段階6: フィールド名に依存しない形へ移した。
    //   （旧 3 メンバーは削除済み。上の「正本が currentSession_」ブロックで検査する）

    // ---- N-12: resetLearningSession は Unlocked 版を呼ぶ ---------------------
    {
        const auto body = sliceFrom (cpp, "void NoiseShaperLearner::resetLearningSession", 4000);
        check (! body.empty(), "N-12 resetLearningSession definition found");
        check (contains (body, "loadLearnedStateUnlocked"),
               "N-12 resetLearningSession calls loadLearnedStateUnlocked");
        check (! contains (body, "loadLearnedState(stateFile)"),
               "N-12 resetLearningSession does not re-lock via the public wrapper");
        check (contains (body, "std::lock_guard<std::mutex> sessionLock(sessionMutex)"),
               "N-12 resetLearningSession holds sessionMutex");
    }

    // ---- ロック順序: sessionMutex -> optimizerMutex ---------------------------
    {
        // 定義本体を指す（呼び出し箇所ではない）。戻り値型が前の行にあるため
        // シグネチャで開始位置を探す。
        const auto body = sliceFrom (cpp, "NoiseShaperLearner::captureLearnedStateSnapshot", 1200);
        const auto sessionPos = body.find ("sessionMutex");
        const auto optimizerPos = body.find ("getState(snapshot.state)");
        check (sessionPos != std::string::npos && optimizerPos != std::string::npos
                   && sessionPos < optimizerPos,
               "captureLearnedStateSnapshot locks sessionMutex before optimizerMutex");
    }

    // ---- 公開 wrapper / Unlocked 版の分離 -------------------------------------
    {
        const auto wrapper = sliceFrom (cpp, "bool NoiseShaperLearner::loadLearnedState(const juce::File& file)", 600);
        check (! wrapper.empty(), "loadLearnedState wrapper found");
        check (contains (wrapper, "sessionMutex"),
               "loadLearnedState wrapper locks sessionMutex");
        check (contains (wrapper, "loadLearnedStateUnlocked"),
               "loadLearnedState wrapper delegates to the Unlocked version");
        check (! contains (hdr, "bool loadLearnedState(const juce::File& file);\n    bool loadLearnedStateUnlocked"),
               "header declares wrapper and Unlocked as distinct functions");
        check (contains (hdr, "bool loadLearnedStateUnlocked(const juce::File& file);"),
               "header declares loadLearnedStateUnlocked");
    }

    // ---- session 情報の正本が currentSession_ に一本化されている -------------
    //   ★ C09S-7 段階6: 旧 sessionSampleRate / sessionBitDepth / currentSessionId は
    //   未使用のため削除した。代わりに「正本が currentSession_ だけであること」と
    //   「署名と有効性が 1 つの構造体で管理されていること」を構造で固定する。
    check (contains (hdr, "SessionState currentSession_;"),
           "header keeps currentSession_ as the session source of truth");
    check (! contains (hdr, "double sessionSampleRate = 0.0;"),
           "header no longer declares the unused sessionSampleRate");
    check (! contains (hdr, "int sessionBitDepth = 0;"),
           "header no longer declares the unused sessionBitDepth");
    check (! contains (hdr, "uint64_t currentSessionId = 0;"),
           "header no longer declares the unused currentSessionId");
    check (contains (hdr, "SessionSignature signature {};"),
           "currentSession_ keeps the signature");
    check (contains (hdr, "SessionLifecycle lifecycle = SessionLifecycle::Empty;"),
           "currentSession_ keeps the lifecycle (signature validity travels with it)");
    check (contains (hdr, "mutable std::mutex sessionMutex;"),
           "header declares sessionMutex");
    // setState() が session 情報を書かない契約は、フィールド名ではなく
    // currentSession_ への代入の不在で固定する（名前変更に強い形）。
    {
        const auto body = sliceFrom (cpp, "void NoiseShaperLearner::setState", 2000);
        check (! body.empty(), "setState definition found");
        check (! contains (body, "currentSession_"),
               "setState never writes currentSession_");
        check (contains (body, "optimizerMutex"),
               "setState still guards the optimizer with optimizerMutex");
    }

    if (g_failures != 0)
    {
        std::printf ("C09SaveStructuralTests: %d failure(s)\n", g_failures);
        return 1;
    }

    std::printf ("C09SaveStructuralTests: PASS\n");
    return 0;
}
