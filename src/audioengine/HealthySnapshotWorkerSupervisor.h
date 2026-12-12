#pragma once

//==============================================================================
// HealthySnapshotWorkerSupervisor.h
//
// C09S-7 段階9 §2.5.4 / 段階10 実装: worker オブジェクトの所有者。
//
//   設計 §2.5.4 の 8 項目を、そのまま型と関数で表す。
//     1. worker ごとの一意 ID（WorkerId、単調増加・再利用なし）
//     2. 停止は対象を一意に指定（stopAndWait(WorkerId, timeoutMs)）
//     3. timeout は終了確認まで保持（stopRequested を残す。entry を消さない）
//     4. 遅延回収の条件と主体（reapCompleted を呼んだスレッドが、
//        終了確認済みの entry だけを破棄する）
//     5. 複数 Engine で相互干渉しない（entry は ID ごとに独立）
//     6. Pipeline / Engine データの寿命（entry が pipeline を shared_ptr で持つ。
//        engine への参照は pipeline の owner_ だけであり、detach で閉じる）
//     7. 起動失敗時は Running として公開しない（無効 ID を返し、entry を残さない）
//     8. プロセス終了時の最終回収（終了確認後は破棄、未確認は手放して計数）
//
//   AudioEngine は本クラスを知らない。engine が持つのは WorkerId だけである。
//==============================================================================

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "HealthySnapshotPipeline.h"
#include "HealthySnapshotWorker.h"
#include "HealthySnapshotWorkerId.h"

namespace convo::isr
{

// ★ 名前は HealthyWorkerShutdownResult にする。convo::isr には既に
//   ShutdownResult（ISRShutdown.h）があり、別の意味で使われている。
struct HealthyWorkerShutdownResult
{
    bool found = false;            // 指定 ID の entry が存在した
    bool exitConfirmed = false;    // 終了を確認した（waitForThreadToExit が true）
};

// ★ 段階10 r2（是正 #1）: 起動を 2 段階に分ける。
//   reserve()  : ID を払い出し、worker オブジェクトを作る（スレッドはまだ動かない）。
//   launch()   : 公開済みの前提でスレッドを開始する。
//   start()    : reserve + launch（テストと後方互換のための 1 段版）。
//   2 段階にする理由は「ID 公開前に worker が要求を処理する窓」を消すためである。
//   reserve で ID を確定できるので、engine はスレッド開始前に ID を公開でき、
//   worker は run() の先頭でその ID と自分を照合してから処理に入る。
struct HealthyWorkerReservation
{
    WorkerId id {};                 // value == 0 は失敗
    std::unique_ptr<HealthySnapshotWorker> worker;   // launch が supervisor へ移す
    std::shared_ptr<HealthySnapshotPipeline> pipeline;
};

class HealthySnapshotWorkerSupervisor
{
public:
    // プロセス寿命の単一インスタンス（関数内 static）。
    static HealthySnapshotWorkerSupervisor& instance() noexcept;

    // 予約。失敗したら id.value == 0 を返し、entry を残さない。
    //   返した worker のスレッドはまだ動いていない。
    [[nodiscard]] HealthyWorkerReservation reserve (
        std::shared_ptr<HealthySnapshotPipeline> pipeline) noexcept;

    // 予約の実行。worker のスレッドを開始し、entry へ移す。
    //   失敗したら WorkerId{} を返し、entry を残さない。
    [[nodiscard]] WorkerId launch (HealthyWorkerReservation&& reservation) noexcept;

    // 1 段版（reserve + launch）。テストと後方互換のために残す。
    //   ★ この経路では ID 公開とスレッド開始の順序を engine が制御できない。
    //     製品経路は reserve → publishWriter → launch の 3 手順を使う。
    [[nodiscard]] WorkerId start (std::shared_ptr<HealthySnapshotPipeline> pipeline) noexcept;

    // 停止。対象を ID で一意に指定する。
    //   timeoutMs は「待つ時間」であり、諦める条件ではない。未終了でも entry を
    //   残し（stopRequested）、後の reapCompleted() が終了確認後に破棄する。
    [[nodiscard]] HealthyWorkerShutdownResult stopAndWait (WorkerId id, int timeoutMs) noexcept;

    // 遅延回収。終了確認済み（stopRequested && !isThreadRunning）の entry だけを破棄する。
    //   戻り値は破棄した件数。worker 自身は決して自分を delete しない。
    [[nodiscard]] std::size_t reapCompleted() noexcept;

    [[nodiscard]] bool isRegistered (WorkerId id) const noexcept;
    [[nodiscard]] bool workerObjectAlive (WorkerId id) const noexcept;

    [[nodiscard]] std::uint64_t adoptedObjectCount() const noexcept;
    [[nodiscard]] std::uint64_t reapedObjectCount() const noexcept;
    [[nodiscard]] std::uint64_t abandonedObjectCount() const noexcept;

    // プロセス終了時の待ち（1 entry あたり）。
    static constexpr int kProcessExitWaitMs = 500;

private:
    struct Entry
    {
        WorkerId id {};
        std::unique_ptr<HealthySnapshotWorker> worker;
        std::shared_ptr<HealthySnapshotPipeline> pipeline;
        bool stopRequested = false;
        bool exitConfirmed = false;
    };

    HealthySnapshotWorkerSupervisor() = default;
    ~HealthySnapshotWorkerSupervisor();

    HealthySnapshotWorkerSupervisor (const HealthySnapshotWorkerSupervisor&) = delete;
    HealthySnapshotWorkerSupervisor& operator= (const HealthySnapshotWorkerSupervisor&) = delete;

    std::size_t reapCompletedLocked() noexcept;

    mutable std::mutex mutex_;
    std::vector<Entry> entries_;          // ID ごとに独立（複数 Engine で共有しても干渉しない）
    std::uint64_t nextId_ = 1;            // 単調増加。再利用しない
    std::uint64_t adoptedObjectCount_ = 0;
    std::uint64_t reapedObjectCount_ = 0;
    std::uint64_t abandonedObjectCount_ = 0;
};

} // namespace convo::isr
