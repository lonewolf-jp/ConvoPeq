//==============================================================================
// CpuFeatureCheckStructuralTests.cpp — BUG-12: 構造テスト（T12-13）
//
// 目的:
//   1. Windows API による AVX2 判定が製品コードに残っていないことを確認する。
//   2. 取得処理を置いた CpuFeatureCheckDetail.h も検査対象に含める。
//   3. 起動時ゲート（MainApplication）が queryAvx2FmaSupport() を呼ぶことを確認する。
//   4. std::function を含む internal header を RT 経路が include しないことを確認する。
//
// 実行:
//   CpuFeatureCheckStructuralTests（CTest target）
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

} // namespace

int main()
{
    std::printf ("=== CpuFeatureCheckStructuralTests (T12-13) ===\n");

#ifdef CONVOPEQ_SOURCE_ROOT
    const std::string root = CONVOPEQ_SOURCE_ROOT;
#else
    const std::string root = "C:/VSC_Project/integ/ConvoPeq";
#endif

    const std::string cpp = "/src/CpuFeatureCheck.cpp";
    const std::string header = "/src/CpuFeatureCheckDetail.h";
    const std::string pub = "/src/CpuFeatureCheck.h";
    const std::string app = "/src/MainApplication.cpp";

    const std::string cppText = readFile (root + cpp);
    const std::string headerText = readFile (root + header);
    const std::string pubText = readFile (root + pub);
    const std::string appText = readFile (root + app);

    check (! cppText.empty(), "CpuFeatureCheck.cpp is readable");
    check (! headerText.empty(), "CpuFeatureCheckDetail.h is readable");
    check (! appText.empty(), "MainApplication.cpp is readable");

    // 1) Windows API の痕跡が無い。
    const std::vector<std::string> banned {
        "IsProcessorFeaturePresent",
        "PF_AVX2_INSTRUCTIONS_AVAILABLE",
        "GetModuleHandleW",
        "GetProcAddress"
    };
    for (const auto& token : banned)
    {
        check (! contains (cppText, token),
               (std::string ("CpuFeatureCheck.cpp does not contain ") + token).c_str());
        check (! contains (headerText, token),
               (std::string ("CpuFeatureCheckDetail.h does not contain ") + token).c_str());
    }

    // 2) 共通判定の部品がある。
    check (contains (headerText, "evaluateAvx2FmaSupport"), "header has evaluateAvx2FmaSupport");
    check (contains (headerText, "collectCpuInfo"), "header has collectCpuInfo");
    check (contains (headerText, "CpuInfoProvider"), "header has CpuInfoProvider");
    check (contains (headerText, "CpuInfoProbe"), "header has CpuInfoProbe");
    check (contains (cppText, "collectCpuInfo"), "cpp calls collectCpuInfo");
    check (contains (cppText, "evaluateAvx2FmaSupport"), "cpp calls evaluateAvx2FmaSupport");

    // 3) 公開関数と起動時ゲートの接続。
    check (contains (pubText, "queryAvx2FmaSupport"), "public header declares queryAvx2FmaSupport");
    check (contains (appText, "checkAVX2SupportAndWarn"), "MainApplication uses the startup gate");
    check (contains (cppText, "queryAvx2FmaSupport"), "cpp defines queryAvx2FmaSupport");
    check (contains (cppText, "checkAVX2SupportAndWarn"), "cpp keeps the startup gate");
    // 起動時ゲートが queryAvx2FmaSupport を通る。
    const std::size_t gatePos = cppText.find ("bool checkAVX2SupportAndWarn() noexcept");
    const bool gateUsesQuery =
        gatePos != std::string::npos
        && cppText.find ("queryAvx2FmaSupport()", gatePos) != std::string::npos;
    check (gateUsesQuery, "startup gate calls queryAvx2FmaSupport()");

    // 4) 取得ヘッダは OSXSAVE を XGETBV より前に確認する。
    const std::size_t osxsaveCheck = headerText.find ("kOSXSAVEBit");
    const std::size_t xgetbvCall = headerText.find ("provider.xgetbv()");
    check (osxsaveCheck != std::string::npos && xgetbvCall != std::string::npos
               && osxsaveCheck < xgetbvCall,
           "header checks OSXSAVE before xgetbv");

    // 5) maxLeaf < 7 の早期 return がある。
    check (contains (headerText, "maxLeaf < kMinLeafForAvx2"),
           "header rejects maxLeaf < 7 before leaf 7");

    // 6) internal header（std::function を含む）を RT 経路が include しない。
    //    audioengine 配下の全 .cpp / .h を走査する（4 ファイルの抜き取りにしない）。
    {
        std::error_code ec;
        int scanned = 0;
        int included = 0;
        for (const auto& entry : std::filesystem::recursive_directory_iterator (
                 root + "/src/audioengine", ec))
        {
            if (ec)
                break;
            if (! entry.is_regular_file())
                continue;
            const auto ext = entry.path().extension().string();
            if (ext != ".cpp" && ext != ".h")
                continue;
            ++scanned;
            const auto text = readFile (entry.path().string());
            if (contains (text, "CpuFeatureCheckDetail.h"))
            {
                ++included;
                std::printf ("  [FAIL] %s includes CpuFeatureCheckDetail.h\n",
                             entry.path().string().c_str());
            }
        }
        check (scanned > 50,
               "audioengine sources were scanned for the internal header");
        check (included == 0,
               "no audioengine source includes CpuFeatureCheckDetail.h (RT path clean)");
    }

    if (g_failures != 0)
    {
        std::printf ("CpuFeatureCheckStructuralTests: %d failure(s)\n", g_failures);
        return 1;
    }

    std::printf ("CpuFeatureCheckStructuralTests: PASS\n");
    return 0;
}
