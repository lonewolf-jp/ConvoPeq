//==============================================================================
// SnapshotCoordinator.h - Phase 4 (Audio Thread safe fade)
// 状態遷移の唯一の入口。atomic スナップショットポインタを管理する。
// v13.0 設計ロック準拠
//
// [work21 P1-7] 本クラスは IEpochProvider 経由で EBR操作を行う。
// publish/retire/reclaim は provider (通常 ISRRetireRouter) に委譲。
//==============================================================================
#pragma once

#include <cstdint>
#include "ObservedRuntime.h"
#include "SnapshotFadeState.h"
#include "SnapshotSlotStore.h"
#include "IEpochProvider.h"
#include "SnapshotFactory.h"
#include "audioengine/ISRAuthorityClass.h"
#include "../audioengine/ISRRetireLatency.h"   // ★ C5: retireCurrentAndTarget の要求記録
#include "audioengine/AtomicAccess.h"    // ★ atomic 直接 dot-call を廃止

namespace convo {
namespace isr {
class ISRRetireRouter;  // ★ BUG-015/027 (work88): 前方宣言 — 退避ストアへの移送先（Router API 経由）
}
}

namespace convo {

// P0-1 ObserveToken formalization:
// - SnapshotCoordinator は observe enter/exit をトークン化して返す責務のみを持つ。
// - 実体型は ObservedRuntime（ObserveToken の互換エイリアス）を使用する。
// - publish / retire / graph mutation / ownership 管理は本APIの責務外。

// Audio Thread safe equal-power approximation (sin(pi/2*x), libm free)
static inline float equalPowerSinApprox(float x) noexcept
{
    const float t = x * 1.5707963267948966f;
    const float t2 = t * t;
    return t * (1.0f + t2 * (-1.0f / 6.0f + t2 * (1.0f / 120.0f + t2 * (-1.0f / 5040.0f + t2 * (1.0f / 362880.0f)))));
}

class SnapshotCoordinator {
public:
    // [work21 P1-7] IEpochProvider 経由でEBR操作 (EpochDomain型非依存)
    explicit SnapshotCoordinator(IEpochProvider& provider) noexcept
        : m_epochProvider(&provider)
    {
        m_slots.initializeSlots();
        m_fade.initialize();
    }

    ~SnapshotCoordinator() noexcept {
        // ★ P1-3: finalizeShutdown で処理済みなら何もしない
        if (convo::consumeAtomic(m_shutdownFinalized, std::memory_order_acquire))
            return;

        // 異常系: 最後の安全網として retire + tryReclaim
        (void) retireCurrentAndTarget();
        m_epochProvider->tryReclaim();
    }

    // ★ WORK113: 最終 retire の計数（D enqueue と Q/E/T 移送を分ける）。
    struct FinalizeRetireCounts
    {
        std::uint64_t calls { 0 };                 // finalizeRetireOnce の実行回数（0 または 1）
        std::uint64_t requests { 0 };              // current / target のうち存在した数（0..2）
        std::uint64_t denqueues { 0 };             // D queue が受け付けた件数
        std::uint64_t fallbackTransfers { 0 };     // Q / E / T へ移送した件数
        std::uint64_t untransferred { 0 };         // 呼び出し元に残った件数（正常時 0）
    };

    // ★ WORK113: 最終 retire を 1 回だけ実行する（drain より前に呼ぶ）。
    //   既に確定済みなら calls == 0 を返す（二重 retire しない）。
    FinalizeRetireCounts finalizeRetireOnce() noexcept
    {
        FinalizeRetireCounts counts {};
        if (convo::consumeAtomic(m_shutdownFinalized, std::memory_order_acquire))
            return counts;

        counts = retireCurrentAndTarget();
        counts.calls = 1;
        m_lastFinalizeCounts = counts;
        convo::publishAtomic(m_shutdownFinalized, true, std::memory_order_release);
        return counts;
    }

    // ★ WORK113: 直近の最終 retire 計数（未実行なら calls == 0）。
    [[nodiscard]] FinalizeRetireCounts finalizeRetireCounts() const noexcept
    {
        return m_lastFinalizeCounts;
    }

    // ★ P1-3: releaseResources から呼ばれる。二段構えの正常系。
    //   timedOut=true の場合も retire は実行（reclaim のみスキップ）。
    void finalizeShutdown(bool timedOut) noexcept {
        const auto counts = finalizeRetireOnce();
        if (counts.calls == 0)
            return;

        if (!timedOut)
            m_epochProvider->tryReclaim();
    }

    // observeCurrentRuntime:
    // - reader guard を保持した ObserveToken 相当（ObservedRuntime）を返す。
    // - 呼び出し側は本トークン寿命内で snapshot を参照する。
    ObservedRuntime observeCurrentRuntime(RCUReader& reader) const noexcept {
        return observeCurrentRuntime(reader, 0u);
    }

    // ★ Phase 4E: 呼出し箇所タグ付き（tagId == 0 は reader の固定タグ）。
    ObservedRuntime observeCurrentRuntime(RCUReader& reader, std::uint32_t tagId) const noexcept {
        ObservedRuntime observed(reader, tagId);
        // acquire: switchImmediate/publishNew の m_current release と HB し最新スナップを観測。
        observed.ptr = m_slots.loadCurrent(std::memory_order_acquire);
        return observed;
    }

    void switchImmediate(GlobalSnapshot* newSnap) noexcept {
        constexpr auto snapshotDeleter = [](void* ptr) noexcept
        {
            SnapshotFactory::destroy(static_cast<GlobalSnapshot*>(ptr));
        };

        // ★ P0-2 (C-02): ポインタを exchange でアンリンクしてから epoch を進める。
        //   epoch を先に進めると、bump 後・exchange 前に参加した Reader が
        //   旧ポインタを load したまま、retire entry の epoch が Reader の epoch と
        //   同じになって保護されない（詳細は completeFade）。
        //   switchImmediate は Non-RT 専用（1 呼出し元 = publishNew）。
        m_fade.resetToIdle();
        // release: 新スナップを公開し、observeCurrentRuntime/updateFade の acquire と HB。
        GlobalSnapshot* oldSnap = m_slots.exchangeCurrent(newSnap, std::memory_order_release);
        GlobalSnapshot* oldTarget = m_slots.exchangeTarget(nullptr, std::memory_order_acq_rel);
        if (!oldSnap && !oldTarget)
            return;

        const uint64_t retireEpoch = m_epochProvider->publishEpoch();
        if (oldSnap) {
            // [work37 Phase 1.2] enqueueWithRetry を使用（switchImmediate は NonRT）
            if (!enqueueWithRetry(*m_epochProvider, oldSnap, snapshotDeleter, retireEpoch))
                quarantineRetireSink(oldSnap, snapshotDeleter, retireEpoch, "switchImmediate:queueFull");
        }
        if (oldTarget) {
            // ★ BUG-015/027 (work88): 退避ストアへ移送（directDelete しない — RT 参照中の UAF 排除）
            if (!enqueueWithRetry(*m_epochProvider, oldTarget, snapshotDeleter, retireEpoch))
                quarantineRetireSink(oldTarget, snapshotDeleter, retireEpoch, "switchImmediate:queueFull");
        }
    }

    void startFade(GlobalSnapshot* target, int fadeSamples) noexcept;

    // [P1-21] epoch-free: uint64_t epoch を受け取るように変更
    void reclaim(uint64_t) noexcept {
        m_epochProvider->tryReclaim();
    }
    // ★ [DELETED] 2026-07-28: updateFade は Dead Code のため削除（呼び出し元なし）。

    void advanceFade(int numSamples) noexcept;
    bool tryCompleteFade() noexcept;

    bool isFading() const noexcept
    {
        return m_fade.isFading();
    }

    // ★ B-4: 現在有効な GlobalSnapshot を取得（Immutable、acquire 保証）
    [[nodiscard]] const GlobalSnapshot* getCurrentSnapshot() const noexcept
    {
        return m_slots.loadCurrent(std::memory_order_acquire);
    }

    // ★ C2: RT 契約違反（RT からの resetFadeStateAndRetireTarget 呼出し）の回数。
    //   プロセス単位の診断値。エンジン非依存で読めるよう static にしている。
    static inline std::atomic<std::uint64_t> s_rtViolationCount { 0 };
    [[nodiscard]] static std::uint64_t rtViolationCount() noexcept
    {
        return convo::consumeAtomic (s_rtViolationCount, std::memory_order_acquire);
    }

    // ★ BUG-015/027: 退避ストアへの移送先 Router（AudioEngine.CtorDtor.cpp で setRetireSink 設定）
    void setRetireSink(convo::isr::ISRRetireRouter* sink) noexcept { m_retireSink = sink; }

private:
    // ★ C2 (2026-11-10, Owner 承認): 本 API は Non-RT 専用。
    //   RT から呼ばれた場合は状態を一切変更せずに返す（違反は m_rtViolationCount で検出）。
    void resetFadeStateAndRetireTarget() noexcept;
    void completeFade() noexcept;

    // ★ BUG-015/027 (work88): enqueueWithRetry 失敗時の退避移送（Category A — SnapshotCoordinator）。
    //   五次レビュー §5: SnapshotCoordinator は退避ストアを直接保持しない。
    //   Router API（quarantineRetire）経由で Router 内部の RetireQuarantineStore へ移送する。
    //   directDelete は禁止（RT 参照中の UAF 排除）。実装は .cpp（ISRRetireRouter 完全型を隠蔽）。
    void quarantineRetireSink(void* ptr, void (*deleter)(void*), uint64_t epoch,
                              const char* reason) noexcept;

    // [work37 Phase 1.2] IEpochProvider::enqueueRetire + tryReclaim 再試行の static ヘルパー。
    //   条件: Non-RT スレッドからのみ呼び出し可能。
    //   resetFadeStateAndRetireTarget は Non-RT 専用（RT 呼出しは同関数内で検出して即 return）
    //   のため、このヘルパーの利用対象に含めてよい。
    static bool enqueueWithRetry(convo::IEpochProvider& provider,
                                  void* ptr, void (*deleter)(void*),
                                  uint64_t epoch) noexcept {
        if (provider.enqueueRetire(ptr, deleter, epoch))
            return true;
        // IEpochProvider 抽象インタフェース経由: tryReclaim のブロッキング安全性は
        // 呼び出し元が保証すること（Non-RT 限定）
        provider.tryReclaim();
        if (provider.enqueueRetire(ptr, deleter, epoch))
            return true;
        // 再試行失敗 → NonRT 側の定期 drain に期待（ベストエフォート）
        return false;
    }

    // ★ P1-3: current と target の両方を retire する共通ヘルパー
    // [work37 Phase 1.2] enqueueWithRetry を使用
    // ★ WORK113: 計数を返す（Requests = DEnqueues + FallbackTransfers + Untransferred）。
    FinalizeRetireCounts retireCurrentAndTarget() noexcept {
        FinalizeRetireCounts counts {};
        constexpr auto deleter = [](void* ptr) noexcept
        {
            SnapshotFactory::destroy(static_cast<GlobalSnapshot*>(ptr));
        };

        // ★ P0-2 (C-02): current と target を先にアンリンクし、その後に epoch を進める。
        //   旧実装は publishEpoch → exchangeCurrent → retire → exchangeTarget の順で、
        //   bump 後・exchange 前に参加した Reader が旧 current を観測できた。
        //   両方を同じ retire epoch で登録し、片方だけ先に退役する中途半端な状態を残さない。
        GlobalSnapshot* snap = m_slots.exchangeCurrent(nullptr, std::memory_order_acq_rel);
        GlobalSnapshot* currentTarget = m_slots.exchangeTarget(nullptr, std::memory_order_acq_rel);
        if (!snap && !currentTarget)
            return counts;

        const uint64_t retireEpoch = m_epochProvider->publishEpoch();
        if (snap) {
            // ★ C5 (2026-11-10): 退役の直前に要求を記録する（完了フックと同じ object で対応）。
            //   格納失敗時は quarantineRetireSink が Q→E→T で必ず受領するため取り消さない。
            convo::isr::RetireLatencyRecorder::instance().recordRequest (
                snap, retireEpoch, m_epochProvider->getMinReaderEpoch(), 0xFFFFFFFFu);
            ++counts.requests;
            if (enqueueWithRetry(*m_epochProvider, snap, deleter, retireEpoch))
                ++counts.denqueues;
            else
            {
                quarantineRetireSink(snap, deleter, retireEpoch, "retireCurrentAndTarget:queueFull");
                ++counts.fallbackTransfers;
            }
        }
        snap = currentTarget;
        if (snap) {
            // ★ C5 (2026-11-10): target も同じ規則で記録する。
            convo::isr::RetireLatencyRecorder::instance().recordRequest (
                snap, retireEpoch, m_epochProvider->getMinReaderEpoch(), 0xFFFFFFFFu);
            ++counts.requests;
            if (enqueueWithRetry(*m_epochProvider, snap, deleter, retireEpoch))
                ++counts.denqueues;
            else
            {
                quarantineRetireSink(snap, deleter, retireEpoch, "retireCurrentAndTarget:queueFull");
                ++counts.fallbackTransfers;
            }
        }
        return counts;
    }

    IEpochProvider* m_epochProvider;
    // ★ BUG-015/027: Router 内部の RetireQuarantineStore への移送先（nullptr 可 — 未設定時はリークのみ・UAF なし）
    convo::isr::ISRRetireRouter* m_retireSink = nullptr;
    SnapshotSlotStore m_slots;
    SnapshotFadeState m_fade;
    // ★ P1-3: 二段構えのフラグ。finalizeShutdown() で true、~SnapshotCoordinator で確認
    std::atomic<bool> m_shutdownFinalized { false };
    FinalizeRetireCounts m_lastFinalizeCounts {};   // ★ WORK113: 最終 retire の計数（初回のみ）

    // ★ D8-2-B-1 T10 (test-only access): resetFadeStateAndRetireTarget() is private and has no
    //   production caller (updateFade was removed 2026-07-28), so T10 cannot be exercised through
    //   the public API. This friend grants the test direct access WITHOUT making the method public
    //   and WITHOUT changing behaviour — same pattern as ISRRetireRouter's
    //   RetireGraceSemanticsTestAccess (ISRRetireRouter.h:502).
    friend class SnapshotCoordinatorTestAccess;
};

} // namespace convo
