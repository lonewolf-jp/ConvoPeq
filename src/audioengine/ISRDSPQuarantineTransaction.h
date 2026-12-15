#pragma once

#include <mutex>

namespace convo::isr {

// ★ Issue #321: DSP quarantine / cleanup は 3 系統
//   (1) DSPQuarantineManager truth store
//   (2) DSPHandleRuntime state registry + free list
//   (3) EpochControl worldAuthority lane projection
// を 1 トランザクションとして更新する。
//
// 検証から状態遷移までの間に別スレッドが割り込み、3 系統が食い違うことを防ぐため、
// 変更系 API（quarantine / cleanup / reclaim / rollback final mutation / slot 再利用）は
// この mutex を最外側で保持する。すべて NonRT 専用の冷経路であり、RT 経路
// （resolve / tryPin）はこの mutex を取得しない。
//
// 既存の lock 順序は transactionMutex -> freeListMutex / auditMutex /
// crossfadeRecordsMutex。逆順取得を作らないこと。再入（AudioEngine から
// DSPHandleRuntime 内部メソッドを呼ぶ等）を許すため recursive_mutex を使う。
[[nodiscard]] inline std::recursive_mutex& dspQuarantineTransactionMutex() noexcept
{
    static std::recursive_mutex mutex;
    return mutex;
}

} // namespace convo::isr
