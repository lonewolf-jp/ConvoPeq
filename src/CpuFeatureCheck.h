//==============================================================================
// CpuFeatureCheck.h
// ★ [P0-1] AVX2 ランタイム検出 — 非対応 CPU ではエラーダイアログを表示して終了
//
// ISR 観点: 起動時に 1 回だけ呼ばれるチェック。ISR とは無関係。
//==============================================================================
#pragma once

namespace convo {

// ★ BUG-12 (2026-12-04): CPUID + XGETBV の共通判定。
//   6 条件（maxLeaf>=7 / OSXSAVE / AVX / FMA3 / AVX2 / XCR0 XMM+YMM）を
//   すべて満たすときだけ true。起動時に 1 回だけ呼ぶ。RT 経路からは呼ばない。
//   純粋関数と取得処理は CpuFeatureCheckDetail.h に分離している。
bool queryAvx2FmaSupport() noexcept;

// AVX2 + FMA が利用可能かをチェックする。
// 非対応の場合は Windows MessageBox でエラーを表示し、false を返す。
// 対応している場合は true を返す。
bool checkAVX2SupportAndWarn() noexcept;

} // namespace convo
