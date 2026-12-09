//==============================================================================
// CpuFeatureCheck.cpp
// ★ [P0-1] AVX2 ランタイム検出
// ★ BUG-12 (2026-12-04): Windows API を削除し、全プラットフォームを
//   CPUID + XGETBV の共通判定に統一した。取得は CpuFeatureCheckDetail.h。
//==============================================================================

#include "CpuFeatureCheck.h"
#include "CpuFeatureCheckDetail.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace convo {

namespace
{

// 実機の CPUID / XGETBV で 6 条件を判定する。
bool queryAvx2FmaSupportImpl() noexcept
{
    if (! cpufeature::isRealCpuInfoProviderAvailable())
        return false; // 未対応コンパイラは安全側

    const auto provider = cpufeature::makeRealCpuInfoProvider();
    if (! provider.cpuid || ! provider.xgetbv)
        return false;

    const auto probe = cpufeature::collectCpuInfo (provider);
    return cpufeature::evaluateAvx2FmaSupport (probe.input);
}

} // namespace

// ★ BUG-12: 起動時ゲートから呼ぶ公開関数。起動時に 1 回だけ呼ぶ。
//   RT / ISR 経路からは呼ばない。
bool queryAvx2FmaSupport() noexcept
{
    return queryAvx2FmaSupportImpl();
}

bool checkAVX2SupportAndWarn() noexcept
{
    if (queryAvx2FmaSupport())
        return true;

    // 非対応 CPU: MessageBox でエラー表示
    ::MessageBoxW(nullptr,
        L"ConvoPeq には AVX2 および FMA 命令に対応した CPU が必要です。\n"
        L"Intel Haswell (2013) 以降、または AMD Excavator (2015) 以降の\n"
        L"CPU が必要です。\n\n"
        L"この CPU ではアプリケーションがクラッシュする可能性があるため、\n"
        L"実行を中断します。",
        L"ConvoPeq - CPU 非対応",
        MB_OK | MB_ICONERROR);

    return false;
}

} // namespace convo
