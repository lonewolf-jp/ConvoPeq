#pragma once

//==============================================================================
// HealthySnapshotWorker.h
//
// C09S-7 段階9 §3.6 / 段階10 実装: Healthy Snapshot を取得する専用 NonRT worker。
//
//   - AudioEngine& を持たない。pipeline を shared_ptr で持つだけである。
//     engine のメンバに触れるのは pipeline->withOwner() の内側だけ。
//   - 起床は 50 ms ポーリング。新規要求の通知は行わない（停止時だけ notify）。
//   - stop は signalThreadShouldExit() + notify()。強制終了（killThread）は使わない。
//
//   実際の Snapshot 取得と公開は AudioEngine::publishHealthySnapshot() が行う。
//   本クラスは「いつ取得するか」だけを決める。
//==============================================================================

#include <cstdint>
#include <memory>

#include <JuceHeader.h>

#include "HealthySnapshotPipeline.h"
#include "HealthySnapshotWorkerId.h"

namespace convo::isr
{

class HealthySnapshotWorker : public juce::Thread
{
public:
    HealthySnapshotWorker (WorkerId id,
                           std::shared_ptr<HealthySnapshotPipeline> pipeline) noexcept;

    void run() override;

    [[nodiscard]] WorkerId workerId() const noexcept { return id_; }
    [[nodiscard]] std::shared_ptr<HealthySnapshotPipeline> pipelineForSupervisor() const noexcept
    {
        return pipeline_;
    }

    // ★ 段階10 r2（是正 #1）: 起動ゲート。
    //   supervisor は 2 段階で起動する。reserve() が ID を払い出して worker
    //   オブジェクトを作り、engine が ID を公開した後に launch() がスレッドを
    //   開始する。run() は先頭で「pipeline に公開された writer ID が自分か」を
    //   確かめ、一致しなければ 1 件も処理せずに戻る（fail-closed）。
    //   したがって ID 未公開の窓で要求を処理する経路が存在しない。

    // ポーリング周期（ms）。設計 §2.4.3 の案A。
    static constexpr int kPollIntervalMs = 50;

private:
    WorkerId id_;
    std::shared_ptr<HealthySnapshotPipeline> pipeline_;
};

} // namespace convo::isr

#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
// ★ C09S-7 段階10 RB-56 J (2026-12-10): プロセス終了時の最終回収を観測するための
//   テスト専用 seam。CONVOPEQ_C09S7_ROLLBACK_TEST は AudioEngineHarness だけが
//   定義するため、製品ビルドには宣言も判定も存在しない（RB-31 の対象外 TU）。
//   true のとき worker は threadShouldExit() を無視し、supervisor の終了待ち
//   （kProcessExitWaitMs）で終了を確認できない entry を作る。
namespace convo::c09s7test
{
    void setWorkerIgnoresThreadExitForTest (bool ignore) noexcept;
    [[nodiscard]] bool workerIgnoresThreadExitForTest() noexcept;
}
#endif
