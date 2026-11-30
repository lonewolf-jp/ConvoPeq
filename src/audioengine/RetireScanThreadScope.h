//==============================================================================
// RetireScanThreadScope.h
//
// Phase 4B (2026-11-28 Owner 承認: Phase 4 設計 v3.2.2 §6.3 / §13.10)
//
// PerEntryScanThread の記録主体を「保存して復元する」RAII。
//   - ctor で現在値を読み、指定値を設定する。
//   - dtor で必ず ctor 前の値へ戻す（Unknown 固定ではない）。
//   - nested では内側が外側の値を保存し、抜けると外側へ戻る。
//   - 対象関数は noexcept なので、例外時は std::terminate（復元は走らない）。
//
// enum 値は追加しない。RetirePerEntryRecorder の意味も変えない。
// このヘッダは JUCE 非依存（ヘッダのみ）。
//==============================================================================
#pragma once

#include <cstdint>

#include "RetirePerEntryRecorder.h"

namespace convo::isr
{

struct RetireScanThreadScope
{
    explicit RetireScanThreadScope (PerEntryScanThread t) noexcept
        : previous_ (RetirePerEntryRecorder::scanThread())
    {
        RetirePerEntryRecorder::setScanThread (t);
    }

    ~RetireScanThreadScope() noexcept
    {
        RetirePerEntryRecorder::setScanThread (previous_);
    }

    RetireScanThreadScope (const RetireScanThreadScope&) = delete;
    RetireScanThreadScope& operator= (const RetireScanThreadScope&) = delete;
    RetireScanThreadScope (RetireScanThreadScope&&) = delete;
    RetireScanThreadScope& operator= (RetireScanThreadScope&&) = delete;

private:
    PerEntryScanThread previous_;
};

} // namespace convo::isr
