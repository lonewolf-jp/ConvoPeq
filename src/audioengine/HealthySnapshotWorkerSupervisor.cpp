#include "HealthySnapshotWorkerSupervisor.h"

#include <cstdio>

namespace convo::isr
{

HealthySnapshotWorkerSupervisor& HealthySnapshotWorkerSupervisor::instance() noexcept
{
    // 関数内 static。プロセス寿命で 1 つ。C++11 以降、初期化はスレッドセーフ。
    static HealthySnapshotWorkerSupervisor supervisor;
    return supervisor;
}

HealthySnapshotWorkerSupervisor::~HealthySnapshotWorkerSupervisor()
{
    // 設計 §2.5.4 項目 8: プロセス終了時の最終回収。
    //   1. 各 entry に停止要求を出す。
    //   2. 終了を kProcessExitWaitMs ずつ待つ（合計は entry 数 × その値）。
    //   3. 終了を確認した entry は破棄する。
    //   4. 確認できなかった entry は破棄しない（release して手放し、計数する）。
    //      走行中の juce::Thread を破棄すると ~Thread が stopThread(-1) を呼び、
    //      無期限に待つか強制終了する。プロセス終了時点では OS が回収するため、
    //      意図的に手放す方が安全である（unique_ptr::release を通常の回収手段にはしない）。
    const std::lock_guard<std::mutex> lock (mutex_);

    const std::size_t entryCount = entries_.size();

    for (auto& entry : entries_)
    {
        if (entry.worker != nullptr && entry.worker->isThreadRunning())
        {
            entry.worker->signalThreadShouldExit();
            entry.worker->notify();
            entry.stopRequested = true;
        }
    }

    for (auto& entry : entries_)
    {
        if (entry.worker == nullptr)
            continue;

        if (entry.worker->isThreadRunning())
            (void) entry.worker->waitForThreadToExit (kProcessExitWaitMs);

        if (! entry.worker->isThreadRunning())
        {
            (void) entry.worker->waitForThreadToExit (0);
            entry.worker.reset();
            ++reapedObjectCount_;
            entry.exitConfirmed = true;
        }
        else
        {
            // 終了確認できなかった。破棄せず手放す。
            (void) entry.worker.release();
            ++abandonedObjectCount_;
        }
    }

    entries_.clear();

#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    // ★ C09S-7 段階10 RB-56 J (2026-12-10): プロセス終了時の最終回収の観測値。
    //   この TU は AudioEngineHarness（CONVOPEQ_C09S7_ROLLBACK_TEST=1）だけが
    //   この形でビルドする。製品ビルドには出力文そのものが存在しない。
    std::fprintf (stderr,
                  "[C09S7-J] supervisor exit: entries=%llu adopted=%llu reaped=%llu abandoned=%llu\n",
                  static_cast<unsigned long long> (entryCount),
                  static_cast<unsigned long long> (adoptedObjectCount_),
                  static_cast<unsigned long long> (reapedObjectCount_),
                  static_cast<unsigned long long> (abandonedObjectCount_));
    std::fflush (stderr);
#endif
}

WorkerId HealthySnapshotWorkerSupervisor::start (std::shared_ptr<HealthySnapshotPipeline> pipeline) noexcept
{
    auto reservation = reserve (std::move (pipeline));
    if (! reservation.id.valid())
        return WorkerId {};

    return launch (std::move (reservation));
}

HealthyWorkerReservation HealthySnapshotWorkerSupervisor::reserve (
    std::shared_ptr<HealthySnapshotPipeline> pipeline) noexcept
{
    const std::lock_guard<std::mutex> lock (mutex_);

    (void) reapCompletedLocked();                        // 先に終了済みを回収

    HealthyWorkerReservation reservation;

    if (pipeline == nullptr)
        return reservation;                              // 起動失敗として扱う

    const WorkerId id { nextId_ };
    auto worker = std::make_unique<HealthySnapshotWorker> (id, pipeline);

    ++nextId_;                                           // ID は再利用しない

    reservation.id = id;
    reservation.worker = std::move (worker);
    reservation.pipeline = std::move (pipeline);
    return reservation;
}

WorkerId HealthySnapshotWorkerSupervisor::launch (HealthyWorkerReservation&& reservation) noexcept
{
    if (! reservation.id.valid() || reservation.worker == nullptr)
        return WorkerId {};

    // ★ 起動ゲート: スレッドを開始する前に、自分の ID が pipeline へ公開済みで
    //   あることを確かめる。未公開なら 1 件も処理せず終了する worker を
    //   Running として公開してしまうため、開始しない（fail-closed）。
    if (reservation.pipeline == nullptr
        || reservation.pipeline->publishedWriterValue() != reservation.id.value)
        return WorkerId {};

    HealthySnapshotWorker* raw = reservation.worker.get();

    if (! raw->startThread())                            // ★ 起動できなかった
        return WorkerId {};                              //   登録しない・ID を返さない

    // startThread() が true でも直後に終了している場合は「起動していない」と同じ扱い。
    if (! raw->isThreadRunning())
    {
        (void) raw->waitForThreadToExit (0);
        return WorkerId {};
    }

    const std::lock_guard<std::mutex> lock (mutex_);

    Entry entry;
    entry.id = reservation.id;
    entry.worker = std::move (reservation.worker);
    entry.pipeline = std::move (reservation.pipeline);
    entries_.push_back (std::move (entry));
    ++adoptedObjectCount_;

    return entries_.back().id;
}

HealthyWorkerShutdownResult HealthySnapshotWorkerSupervisor::stopAndWait (WorkerId id, int timeoutMs) noexcept
{
    const std::lock_guard<std::mutex> lock (mutex_);

    HealthyWorkerShutdownResult result;

    if (! id.valid())
        return result;

    for (auto& entry : entries_)
    {
        if (entry.id != id || entry.worker == nullptr)
            continue;

        result.found = true;

        if (entry.worker->isThreadRunning())
        {
            entry.worker->signalThreadShouldExit();
            entry.worker->notify();                      // wait(50) を即座に解除する
            entry.stopRequested = true;
            (void) entry.worker->waitForThreadToExit (timeoutMs);
        }
        else
        {
            (void) entry.worker->waitForThreadToExit (0);

            // ★ PR #310 P2 (2026-12-11): stop request より先に自走終了した worker も
            //   回収対象にする。ここで stopRequested を立てないと
            //   reapCompletedLocked() の eligible 条件（stopRequested &&
            //   !isThreadRunning()）を満たさず、entry と pipeline が engine 終了まで
            //   残る。未終了（timeout）の entry は isThreadRunning() が true のため
            //   引き続き回収されない（破棄しない）。
            entry.stopRequested = true;
        }

        // timeout は終了確認まで保持する。false でも entry を消さない。
        result.exitConfirmed = ! entry.worker->isThreadRunning();
        entry.exitConfirmed = result.exitConfirmed;
        return result;
    }

    return result;                                       // 未知の ID: found == false
}

std::size_t HealthySnapshotWorkerSupervisor::reapCompleted() noexcept
{
    const std::lock_guard<std::mutex> lock (mutex_);
    return reapCompletedLocked();
}

std::size_t HealthySnapshotWorkerSupervisor::reapCompletedLocked() noexcept
{
    std::size_t reaped = 0;

    for (auto it = entries_.begin(); it != entries_.end();)
    {
        const bool eligible = it->stopRequested
                           && it->worker != nullptr
                           && ! it->worker->isThreadRunning();

        if (! eligible)
        {
            ++it;
            continue;
        }

        (void) it->worker->waitForThreadToExit (0);
        it->worker.reset();
        it->exitConfirmed = true;
        ++reapedObjectCount_;
        ++reaped;
        it = entries_.erase (it);                        // pipeline は shared_ptr の参照が消えるまで残る
    }

    return reaped;
}

bool HealthySnapshotWorkerSupervisor::isRegistered (WorkerId id) const noexcept
{
    const std::lock_guard<std::mutex> lock (mutex_);

    for (const auto& entry : entries_)
        if (entry.id == id)
            return true;

    return false;
}

bool HealthySnapshotWorkerSupervisor::workerObjectAlive (WorkerId id) const noexcept
{
    const std::lock_guard<std::mutex> lock (mutex_);

    for (const auto& entry : entries_)
        if (entry.id == id)
            return entry.worker != nullptr && entry.worker->isThreadRunning();

    return false;
}

std::uint64_t HealthySnapshotWorkerSupervisor::adoptedObjectCount() const noexcept
{
    const std::lock_guard<std::mutex> lock (mutex_);
    return adoptedObjectCount_;
}

std::uint64_t HealthySnapshotWorkerSupervisor::reapedObjectCount() const noexcept
{
    const std::lock_guard<std::mutex> lock (mutex_);
    return reapedObjectCount_;
}

std::uint64_t HealthySnapshotWorkerSupervisor::abandonedObjectCount() const noexcept
{
    const std::lock_guard<std::mutex> lock (mutex_);
    return abandonedObjectCount_;
}

} // namespace convo::isr
