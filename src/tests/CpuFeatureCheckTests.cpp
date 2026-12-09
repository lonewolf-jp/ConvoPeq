//==============================================================================
// CpuFeatureCheckTests.cpp — BUG-12: CPU 機能検出の条件分離テスト
//
// 目的:
//   CPUID + XGETBV の 6 条件を独立に検証する。取得経路は CpuInfoProvider を
//   差し替え、CPUID / XGETBV の呼び出し有無と順序を記録して確認する。
//
// 実行:
//   CpuFeatureCheckTests（CTest target）
//==============================================================================

#include "CpuFeatureCheck.h"
#include "CpuFeatureCheckDetail.h"

#include <cstdio>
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

using convo::cpufeature::Avx2FmaSupportInput;
using convo::cpufeature::CpuInfoProvider;
using convo::cpufeature::CpuInfoProbe;
using convo::cpufeature::collectCpuInfo;
using convo::cpufeature::evaluateAvx2FmaSupport;

constexpr unsigned kOSXSAVE = 1u << 27;
constexpr unsigned kAVX = 1u << 28;
constexpr unsigned kFMA = 1u << 12;
constexpr unsigned kAVX2 = 1u << 5;
constexpr unsigned kAllCpu = kOSXSAVE | kAVX | kFMA;

Avx2FmaSupportInput makeInput (unsigned maxLeaf, unsigned ecx, unsigned ebx, unsigned xcr0)
{
    Avx2FmaSupportInput in;
    in.maxLeaf = maxLeaf;
    in.leaf1ECX = ecx;
    in.leaf7EBX = ebx;
    in.xcr0 = xcr0;
    return in;
}

// CPUID 応答を定義し、呼び出し順を記録するプロバイダー。
struct FakeCpu
{
    unsigned maxLeaf = 7;
    unsigned leaf1ECX = kAllCpu;
    unsigned leaf7EBX = kAVX2;
    unsigned xcr0 = 0x6;
    std::vector<std::string> calls;

    CpuInfoProvider provider()
    {
        CpuInfoProvider p;
        p.cpuid = [this] (unsigned leaf, unsigned subleaf, int reg) -> unsigned
        {
            std::string name = "cpuid(" + std::to_string (leaf) + "," + std::to_string (subleaf) + ")";
            calls.push_back (name);
            if (leaf == 0) return maxLeaf;
            if (leaf == 1) return reg == 2 ? leaf1ECX : 0u;
            if (leaf == 7) return reg == 1 ? leaf7EBX : 0u;
            return 0u;
        };
        p.xgetbv = [this]() -> unsigned
        {
            calls.push_back ("xgetbv");
            return xcr0;
        };
        return p;
    }
};

bool hasCall (const FakeCpu& fake, const std::string& name)
{
    for (const auto& c : fake.calls)
        if (c == name)
            return true;
    return false;
}

void testPureConditions()
{
    std::printf ("CpuFeatureCheckTests: pure conditions (T12-1..T12-11)\n");

    check (evaluateAvx2FmaSupport (makeInput (7, kAllCpu, kAVX2, 0x6)),
           "T12-1 all conditions -> true");
    check (! evaluateAvx2FmaSupport (makeInput (7, kOSXSAVE | kAVX, kAVX2, 0x6)),
           "T12-2 no FMA3 -> false");
    check (! evaluateAvx2FmaSupport (makeInput (7, kAVX | kFMA, kAVX2, 0x6)),
           "T12-3 no OSXSAVE -> false");
    check (! evaluateAvx2FmaSupport (makeInput (7, kOSXSAVE | kFMA, kAVX2, 0x6)),
           "T12-4 no AVX -> false");
    check (! evaluateAvx2FmaSupport (makeInput (7, kAllCpu, 0u, 0x6)),
           "T12-5 no AVX2 -> false");
    check (! evaluateAvx2FmaSupport (makeInput (6, kAllCpu, kAVX2, 0x6)),
           "T12-6 maxLeaf < 7 -> false");
    check (! evaluateAvx2FmaSupport (makeInput (7, 0u, 0u, 0u)),
           "T12-7 no bits -> false");
    check (! evaluateAvx2FmaSupport (makeInput (7, kAllCpu, kAVX2, 0x0)),
           "T12-8 xcr0=0 -> false");
    check (evaluateAvx2FmaSupport (makeInput (0xFFFFFFFFu, kAllCpu, kAVX2, 0x6)),
           "T12-9 huge maxLeaf -> true");
    check (! evaluateAvx2FmaSupport (makeInput (7, kAllCpu, kAVX2, 0x2)),
           "T12-10 XMM only -> false");
    check (! evaluateAvx2FmaSupport (makeInput (7, kAllCpu, kAVX2, 0x4)),
           "T12-11 YMM only -> false");
}

void testProbe()
{
    std::printf ("CpuFeatureCheckTests: probe (T12-P1..T12-P6)\n");

    // T12-P1: maxLeaf < 7 では leaf 7 も XGETBV も呼ばない。
    {
        FakeCpu fake;
        fake.maxLeaf = 6;
        const auto probe = collectCpuInfo (fake.provider());
        check (! probe.queriedLeaf7, "T12-P1 maxLeaf<7 does not query leaf 7");
        check (! probe.readXcr0, "T12-P1 maxLeaf<7 does not read XCR0");
        check (! hasCall (fake, "cpuid(7,0)"), "T12-P1 no cpuid(7,0) call");
        check (! hasCall (fake, "xgetbv"), "T12-P1 no xgetbv call");
        check (probe.input.maxLeaf == 6, "T12-P1 maxLeaf recorded");
    }

    // T12-P2: OSXSAVE=0 では leaf 7 も XGETBV も呼ばない。
    {
        FakeCpu fake;
        fake.leaf1ECX = kAVX | kFMA;
        const auto probe = collectCpuInfo (fake.provider());
        check (probe.queriedLeaf1, "T12-P2 leaf 1 queried");
        check (! probe.queriedLeaf7, "T12-P2 OSXSAVE=0 does not query leaf 7");
        check (! probe.readXcr0, "T12-P2 OSXSAVE=0 does not read XCR0");
        check (! hasCall (fake, "cpuid(7,0)"), "T12-P2 no cpuid(7,0) call");
        check (! hasCall (fake, "xgetbv"), "T12-P2 no xgetbv call");
        check (probe.input.xcr0 == 0u, "T12-P2 xcr0 stays 0");
    }

    // T12-P3 / T12-P4: OSXSAVE=1 では XGETBV を 1 回だけ呼び、値を記録する。
    {
        FakeCpu fake;
        fake.xcr0 = 0x6;
        const auto probe = collectCpuInfo (fake.provider());
        check (probe.queriedLeaf7, "T12-P3 OSXSAVE=1 queries leaf 7");
        check (probe.readXcr0, "T12-P3 OSXSAVE=1 reads XCR0");
        int xgetbvCalls = 0;
        for (const auto& c : fake.calls)
            if (c == "xgetbv")
                ++xgetbvCalls;
        check (xgetbvCalls == 1, "T12-P3 xgetbv called exactly once");
        check (probe.input.xcr0 == 0x6u, "T12-P4 xcr0 recorded as 0x6");
    }

    // T12-P5: 全条件成立で true。
    {
        FakeCpu fake;
        const auto probe = collectCpuInfo (fake.provider());
        check (evaluateAvx2FmaSupport (probe.input), "T12-P5 probe input -> true");
    }

    // T12-P6: 実プロバイダーで probe を回し、純粋関数と一致する。
    // T12-12: 実機スモーク。公開関数 queryAvx2FmaSupport() の結果が pure 判定と
    //   一致し、連続呼び出しで安定していること。
    //   注: これは「起動時ゲートが queryAvx2FmaSupport() を呼ぶ」ことの確認では
    //   ない。接続は T12-13 の構造テストで別途確認する。
    if (convo::cpufeature::isRealCpuInfoProviderAvailable())
    {
        const auto realProbe = collectCpuInfo (convo::cpufeature::makeRealCpuInfoProvider());
        const bool pure = evaluateAvx2FmaSupport (realProbe.input);
        const bool gate = convo::queryAvx2FmaSupport();

        check (gate == pure, "T12-P6 real probe agrees with pure function");
        check (gate == convo::queryAvx2FmaSupport(),
               "T12-12 queryAvx2FmaSupport is stable across calls");
        check (gate == pure, "T12-12 real gate matches pure function");
        std::printf ("  [INFO] T12-12 real machine support = %s\n", gate ? "true" : "false");
    }
    else
    {
        std::printf ("  [SKIP] T12-P6/T12-12 real provider not available on this compiler\n");
    }
}

void testCallOrder()
{
    std::printf ("CpuFeatureCheckTests: call order\n");

    {
        FakeCpu fake;
        (void) collectCpuInfo (fake.provider());
        // 期待: cpuid(0,0) -> cpuid(1,0) -> cpuid(7,0) -> xgetbv
        const std::vector<std::string> expected {
            "cpuid(0,0)", "cpuid(1,0)", "cpuid(7,0)", "xgetbv"
        };
        bool same = fake.calls.size() == expected.size();
        if (same)
            for (std::size_t i = 0; i < expected.size(); ++i)
                if (fake.calls[i] != expected[i])
                    same = false;
        if (! same)
        {
            std::printf ("    actual order:");
            for (const auto& c : fake.calls)
                std::printf (" %s", c.c_str());
            std::printf ("\n");
        }
        check (same, "probe order is cpuid(0) -> cpuid(1) -> cpuid(7) -> xgetbv");
    }

    // XGETBV が OSXSAVE の確認より前に来ないこと（順序で確認）。
    {
        FakeCpu fake;
        (void) collectCpuInfo (fake.provider());
        std::size_t leaf1Pos = fake.calls.size();
        std::size_t xgetbvPos = fake.calls.size();
        for (std::size_t i = 0; i < fake.calls.size(); ++i)
        {
            if (fake.calls[i] == "cpuid(1,0)") leaf1Pos = i;
            if (fake.calls[i] == "xgetbv") xgetbvPos = i;
        }
        check (leaf1Pos < xgetbvPos, "xgetbv comes after cpuid(1) OSXSAVE check");
    }
}

} // namespace

int main()
{
    std::printf ("=== CpuFeatureCheckTests (BUG-12) ===\n");
    testPureConditions();
    testProbe();
    testCallOrder();

    if (g_failures != 0)
    {
        std::printf ("CpuFeatureCheckTests: %d failure(s)\n", g_failures);
        return 1;
    }

    std::printf ("CpuFeatureCheckTests: PASS\n");
    return 0;
}
