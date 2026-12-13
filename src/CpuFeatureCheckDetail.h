#pragma once

//==============================================================================
// CpuFeatureCheckDetail.h
// ★ BUG-12 (2026-12-04): CPU 機能検出の取得処理と純粋判定を分離する。
//
//   背景:
//     旧実装の Windows 経路（プロセッサ機能照会 API）は AVX2 の有無だけを返し、
//     FMA3 を保証しなかった。肯定条件に使うと FMA3 非対応 CPU を通過させてしまう。
//     また否定の戻り値は AVX2 不在の十分条件ではなく（HAL 非対応・OS 制限で
//     否定になり得る）、早期拒否の根拠にもできない。
//
//   方針:
//     全プラットフォームを CPUID + XGETBV の共通判定に統一する。
//     取得（collectCpuInfo）と判定（evaluateAvx2FmaSupport）を分け、
//     テストは CpuInfoProvider を差し替えて呼び出し有無と順序を検証する。
//
//   注意:
//     このヘッダは起動時ゲート専用である。<functional> を含むため、
//     RT / ISR 経路からは include しない。判定は起動時に 1 回だけ行う。
//
//   true の条件（6 項目すべて）:
//     1. CPUID(0).EAX >= 7
//     2. CPUID(1).ECX bit 27: OSXSAVE
//     3. CPUID(1).ECX bit 28: AVX
//     4. CPUID(1).ECX bit 12: FMA3
//     5. CPUID(7,0).EBX bit 5: AVX2
//     6. XCR0 bit 1 (XMM) と bit 2 (YMM) の両方が有効
//==============================================================================

#include <cstdint>
#include <functional>

namespace convo
{
namespace cpufeature
{

// CPUID / XGETBV の生値。
struct Avx2FmaSupportInput
{
    unsigned maxLeaf = 0;
    unsigned leaf1ECX = 0;
    unsigned leaf7EBX = 0;
    unsigned xcr0 = 0;
};

// CPUID(1).ECX / CPUID(7,0).EBX / XCR0 のビット位置。
inline constexpr unsigned kOSXSAVEBit = 27;
inline constexpr unsigned kAVXBit = 28;
inline constexpr unsigned kFMABit = 12;
inline constexpr unsigned kAVX2Bit = 5;
inline constexpr unsigned kXcr0XmmBit = 1;
inline constexpr unsigned kXcr0YmmBit = 2;
inline constexpr unsigned kXcr0XmmYmmMask = (1u << kXcr0XmmBit) | (1u << kXcr0YmmBit);
inline constexpr unsigned kMinLeafForAvx2 = 7u;

// CPUID / XGETBV の取得プロバイダー。テストでは差し替える。
//   cpuid(leaf, subleaf, reg): reg 0=EAX, 1=EBX, 2=ECX, 3=EDX
//   xgetbv(): XCR0 の下位 32 ビット
struct CpuInfoProvider
{
    std::function<unsigned (unsigned leaf, unsigned subleaf, int reg)> cpuid;
    std::function<unsigned()> xgetbv;
};

// 取得結果と、各命令を発行したかどうかの観測値。
struct CpuInfoProbe
{
    Avx2FmaSupportInput input {};
    bool queriedLeaf1 = false;
    bool queriedLeaf7 = false;
    bool readXcr0 = false;
};

// CPUID + XGETBV を読み、Avx2FmaSupportInput に詰める。
//   契約:
//     - maxLeaf < 7 なら CPUID(7,0) も XGETBV も呼ばない。
//     - OSXSAVE が 0 なら CPUID(7,0) も XGETBV も呼ばない。
//     - XGETBV は OSXSAVE を確認した後にだけ呼ぶ。
inline CpuInfoProbe collectCpuInfo (const CpuInfoProvider& provider)
{
    CpuInfoProbe probe {};

    if (! provider.cpuid || ! provider.xgetbv)
        return probe;   // 未対応コンパイラ / 空のプロバイダー

    // Step 0: 最大 leaf。
    probe.input.maxLeaf = provider.cpuid (0u, 0u, 0);
    if (probe.input.maxLeaf < kMinLeafForAvx2)
        return probe;   // leaf 7 が無い。以降の問い合わせは無効。

    // Step 1: leaf 1 で OSXSAVE / AVX / FMA3 を読む。
    probe.input.leaf1ECX = provider.cpuid (1u, 0u, 2);
    probe.queriedLeaf1 = true;

    if ((probe.input.leaf1ECX & (1u << kOSXSAVEBit)) == 0)
        return probe;   // XSAVE が OS 管理下に無い。XGETBV は #UD になる。

    // Step 2: leaf 7 で AVX2 を読む。
    probe.input.leaf7EBX = provider.cpuid (7u, 0u, 1);
    probe.queriedLeaf7 = true;

    // Step 3: XCR0 で XMM / YMM の保存を確認する。OSXSAVE 確認後だけ実行。
    probe.input.xcr0 = provider.xgetbv();
    probe.readXcr0 = true;

    return probe;
}

// 純粋判定。値だけを見る。XGETBV は発行しない。
inline bool evaluateAvx2FmaSupport (const Avx2FmaSupportInput& in) noexcept
{
    if (in.maxLeaf < kMinLeafForAvx2)
        return false;
    if ((in.leaf1ECX & (1u << kOSXSAVEBit)) == 0)
        return false;
    if ((in.leaf1ECX & (1u << kAVXBit)) == 0)
        return false;
    if ((in.leaf1ECX & (1u << kFMABit)) == 0)
        return false;
    if ((in.leaf7EBX & (1u << kAVX2Bit)) == 0)
        return false;
    if ((in.xcr0 & kXcr0XmmYmmMask) != kXcr0XmmYmmMask)
        return false;
    return true;
}

} // namespace cpufeature
} // namespace convo

//==============================================================================
// 実機プロバイダー（コンパイラ別）。
//   取得処理だけを提供する。判定は evaluateAvx2FmaSupport が行う。
//==============================================================================
#if defined(_MSC_VER)
#include <intrin.h>

namespace convo
{
namespace cpufeature
{

inline CpuInfoProvider makeRealCpuInfoProvider()
{
    CpuInfoProvider provider;
    provider.cpuid = [] (unsigned leaf, unsigned subleaf, int reg) -> unsigned
    {
        int out[4] = { 0, 0, 0, 0 };
        __cpuidex (out, static_cast<int> (leaf), static_cast<int> (subleaf));
        return static_cast<unsigned> (out[reg & 3]);
    };
    provider.xgetbv = []() -> unsigned
    {
        return static_cast<unsigned> (_xgetbv (0));
    };
    return provider;
}

inline bool isRealCpuInfoProviderAvailable() noexcept { return true; }

} // namespace cpufeature
} // namespace convo

#elif defined(__GNUC__) || defined(__clang__) || defined(__INTEL_COMPILER)
#include <cpuid.h>

namespace convo
{
namespace cpufeature
{

inline CpuInfoProvider makeRealCpuInfoProvider()
{
    CpuInfoProvider provider;
    provider.cpuid = [] (unsigned leaf, unsigned subleaf, int reg) -> unsigned
    {
        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
        __get_cpuid_count (leaf, subleaf, &eax, &ebx, &ecx, &edx);
        switch (reg & 3)
        {
            case 0: return eax;
            case 1: return ebx;
            case 2: return ecx;
            default: return edx;
        }
    };
    provider.xgetbv = []() -> unsigned
    {
        unsigned eax = 0, edx = 0;
        __asm__ ("xgetbv" : "=a" (eax), "=d" (edx) : "c" (0));
        return eax;
    };
    return provider;
}

inline bool isRealCpuInfoProviderAvailable() noexcept { return true; }

} // namespace cpufeature
} // namespace convo

#else

namespace convo
{
namespace cpufeature
{

// 未対応コンパイラ: 取得できない。呼び出し側は false に倒す。
inline CpuInfoProvider makeRealCpuInfoProvider()
{
    return CpuInfoProvider {};
}

inline bool isRealCpuInfoProviderAvailable() noexcept { return false; }

} // namespace cpufeature
} // namespace convo

#endif
