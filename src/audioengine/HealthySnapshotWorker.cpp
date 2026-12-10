#include "HealthySnapshotWorker.h"

#include "AudioEngine.h"

namespace convo::isr
{

HealthySnapshotWorker::HealthySnapshotWorker (WorkerId id,
                                              std::shared_ptr<HealthySnapshotPipeline> pipeline) noexcept
    : juce::Thread ("ConvoPeq.HealthySnapshotWorker"),
      id_ (id),
      pipeline_ (std::move (pipeline))
{
}

void HealthySnapshotWorker::run()
{
    if (pipeline_ == nullptr)
        return;

    // ★ 段階10 r2（是正 #1）: 起動ゲート。ID が公開されるまで 1 件も処理しない。
    //   supervisor は reserve() で ID と worker オブジェクトを作り、engine が
    //   pipeline に ID を公開した後に launch() でスレッドを開始する。それでも
    //   「公開前に走り出した」場合に備え、run() の先頭で一致を確かめる。
    //   ★ 待たない。不一致なら何もせず戻る（fail-closed）。呼び出し側は
    //     isThreadRunning() で異常を検出し、Running を公開しない。
    if (pipeline_->publishedWriterValue() != id_.value || ! id_.valid())
        return;

    PublicationSequenceId lastHandled = 0;

#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    // ★ RB-56 J: プロセス終了時の「終了を確認できない entry」を作る seam。
    //   製品ビルドではこの判定自体が存在しない。
    const bool ignoreThreadExit = convo::c09s7test::workerIgnoresThreadExitForTest();
#else
    constexpr bool ignoreThreadExit = false;
#endif

    while (ignoreThreadExit || ! threadShouldExit())
    {
        // 通知は待たない。50 ms のポーリングだけ（設計 §2.4.3 の案A）。
        //   wait() の戻り値は「signal されたか」であり、時間の保証ではない。
        wait (kPollIntervalMs);

        if (! ignoreThreadExit && threadShouldExit())
            break;

        // ★ 段階10 r2（是正 #1）: 停止・交換で writer が変わっていたら降りる。
        //   古い worker が新しい worker の要求を処理しないことを ID で保証する。
        if (pipeline_->publishedWriterValue() != id_.value)
            break;

        auto& slot = pipeline_->slot();

        if (slot.isStopping())
            break;                                   // 受付停止後は取得を始めない

        PublicationSequenceId seq = 0;

        if (! slot.tryTake (lastHandled, seq))
            continue;

        // epoch はここで 1 回だけ読む。書き込み側（publishHealthySnapshot）が
        // 同じ臨界区間の内側でもう一度読み直す（設計 §3.9.3 の契約 2）。
        const bool ran = pipeline_->withOwner ([&] (AudioEngine& engine) noexcept
        {
            if (engine.isShutdownInProgress())
                return;

            const auto epochAtTake = engine.healthySnapshotEpoch();
            (void) engine.publishHealthySnapshot (id_, epochAtTake, seq);
        });

        if (! ran)
            break;                                   // detach 済み: engine を触れない

        lastHandled = seq;
    }
}

} // namespace convo::isr
