// src/SafeStateSwapper.h  ── v6.0 Final
// Phase 0: Multi-Reader 対応 Epoch-based RCU コア実装
//
// ■ 設計思想（理論的完全性）
//
//   [RCU 安全性の核心原理]
//   UAF（Use-After-Free）防止の絶対的保証は getMinReaderEpoch() による
//   厳密な判定ロジックに依存します。
//   条件:  「解放対象エントリのエポック < 現在アクティブな全 Reader の最小エポック」
//   が成立する場合にのみ解放を許可します。
//
//   [Quiescent State の定義]
//   Reader が exitReader() を呼び出し、自身のエポックを kIdleEpoch (0) に
//   戻した状態を「非参加（静寂状態）」と見なします。
//   これにより「参加していないスレッド」と「古いエポックで停止中のスレッド」を
//   区別し、誤った解放ブロックを防ぎます。
//
//   [2-step bump の役割（補助的ヒューリスティック）]
//   swap() 時に 2 回エポックを進める処理の目的:
//     1. エポック値の単調増加を保証し、論理的な順序性を維持する。
//     2. 極端なタイミングでの Reader エポックと Writer エポックの乖離を吸収し、
//        reclaim 処理の効率性を高める補助的手段。
//   「2-step bump が安全を保証する」のではなく、
//   「minReaderEpoch 判定が本体、2-step bump はその補強」が正しい理解です。
//
// ■ スレッド安全性
//   - enterReader() / exitReader() / getState(): Audio Thread から呼び出し可能（Lock-free）
//   - swap() / tryReclaim() / getMinReaderEpoch(): 非 RT スレッドから呼び出す
//   - fallbackMutex は Audio Thread では一切使用しない
//
// ■ ODR 準拠
//   すべての関数をヘッダー内で inline 定義し、複数翻訳単位での二重定義を防止。
#pragma once

#include "ConvolverState.h"

#include <atomic>
#include <array>
#include <queue>
#include <mutex>
#include <limits>
#include <cstdint>
#include <cstddef>
#include <thread>

#include "audioengine/AtomicAccess.h"

namespace convo::isr { class RuntimeIntentCoordinator; }

namespace convo {
class SafeStateSwapper
{
public:
    // リタイアバッファの最大エントリ数
    static constexpr size_t kMaxRetired = 256;

    // 同時参加できる Reader の最大数
    static constexpr int kMaxReaders = 8;

    // Reader が非参加（静寂状態）であることを示す特別な値
    // getMinReaderEpoch() で e != kIdleEpoch の明示フィルタにより除外される。
    static constexpr uint64_t kIdleEpoch = 0;

    // -----------------------------------------------------------------------
    // コンストラクタ / デストラクタ
    // -----------------------------------------------------------------------
    SafeStateSwapper() noexcept : globalEpoch(1)
    {
    }

    ~SafeStateSwapper() = default;

    SafeStateSwapper(const SafeStateSwapper&)            = delete;
    SafeStateSwapper& operator=(const SafeStateSwapper&) = delete;
    SafeStateSwapper(SafeStateSwapper&&)                 = delete;
    SafeStateSwapper& operator=(SafeStateSwapper&&)      = delete;

    // Retire authority: set coordinator for unified retire tracking
    void setRetireCoordinator(convo::isr::RuntimeIntentCoordinator* coordinator) noexcept
    {
        m_retireCoordinator = coordinator;
    }

    // -----------------------------------------------------------------------
    // swap()  ── 非 RT スレッド（Message Thread / Rebuild Thread）から呼ぶ
    //
    // ★ Single Writer Contract:
    //   swap() は呼び出し側がシリアライズする必要がある。
    //   ConvolverProcessor::updateConvolverState() では以下の2重保護を実装:
    //     1. JUCE_ASSERT_MESSAGE_THREAD (debug build assertion)
    //     2. compareExchangeAtomic(writerActive) (release build runtime guard)
    //   本クラスは Single Writer 契約を内部で強制しない。
    //
    // 古い状態を retired キューに積み、新しい状態を atomic にセットする。
    //
    // 2-step bump の意味:
    //   epoch1 = bump 前のエポック, epoch2 = bump#2 後の値（swap 後の保護境界）
    //   retired エントリには epoch2 を記録し、bump ウィンドウ中の reader を保護する。
    //   newEpoch は単調増加の継続保証のために進める。
    //
    // @param newState  新しい状態（所有権を移譲。nullptr も可: 状態クリア用）
    // -----------------------------------------------------------------------
    void swap(ConvolverState* newState) noexcept
    {
        // ★ P0-3 (C-03): exchange を epoch bump より先に行う。
        //   旧順序（bump×2 → exchange）では、bump 後・exchange 前に参加した Reader が
        //   epoch N+1 を記録したうえで旧 state を load できた。retire entry に N+1 を
        //   記録すると「旧 state を見た Reader の epoch == entry epoch」となり、
        //   isOlder(N+1, N+1) は偽で保護されるが、別の Reader が N+2 以降で参加していると
        //   minReaderEpoch が上がり、まだ旧 state を読んでいる Reader の存在を無視して
        //   解放し得る（Reader の参加 epoch が保護対象と対応しない）。
        //   exchange を先にすると、その後に epoch を観測した Reader は必ず新 state を見る
        //   （exchange の release → getState の acquire）。旧 state を見た Reader は
        //   exchange より前に入場しており、epoch ≤ exchange 前値 なので保護される。
        //   retire entry の epoch には exchange 前の値（= 1 回目の bump の加算前値）を使う。
        ConvolverState* oldState = convo::exchangeAtomic(activeState, newState, std::memory_order_acq_rel); // acq_rel: acquire で直前の swap の activeState release と HB; release で getState の acquire と HB

        // 2-step bump は「swap ごとに +2」という既存の単調性・観測契約を保つために残す。
        // retire に使うのは 1 回目の戻り値（加算前の値 = exchange 前の epoch）。
        const uint64_t epochRetire = convo::fetchAddAtomic(globalEpoch, static_cast<uint64_t>(1), std::memory_order_acq_rel); // acq_rel: acquire で直前の swap の acq_rel と HB; release で getSafeEpoch/enterReader の acquire と HB
        const uint64_t epochSecond = convo::fetchAddAtomic(globalEpoch, static_cast<uint64_t>(1), std::memory_order_acq_rel); // acq_rel: 2-step bump 後半。単調性確保 + 観測ズレの吸収
        (void)epochSecond; // retire には使わない（bump#2 の加算前値）

        if (oldState == nullptr) return;

        // リングバッファに積む
        size_t t    = convo::consumeAtomic(tail, std::memory_order_acquire); // acquire: tryReclaim の tail release と HB し最新の tail を観測
        size_t next = (t + 1) % kMaxRetired;

        if (next == convo::consumeAtomic(head, std::memory_order_acquire)) // acquire: tryReclaim の head release と HB しリングバッファ空き判定
        {
            // バッファ溢れ: フォールバックキュー（非 RT パスなのでロック可）
            std::lock_guard<std::mutex> lock(fallbackMutex);
            if (fallbackQueue.size() >= kMaxFallback)
            {
                // ★ ADD-1: overflow → quarantine（UAFよりleak優先）
                fallbackOverflowCount_.fetch_add(1, std::memory_order_relaxed);
                // Coordinator fallback overflow notification
            }
            else
            {
                fallbackQueue.push({oldState, epochRetire});
            }
            // Coordinator fallback backlog notification is handled externally
            // via SafeStateSwapper::getPendingRetiredCount() polling
            return;
        }

        convo::publishAtomic(retiredBuffer[t].state, oldState, std::memory_order_release);  // release: tryReclaim の state acquire と HB し旧状態ポインタを公知
        // retire entry の epoch は exchange 前の globalEpoch。この値以前に参加した Reader は
        // 旧 state を観測し得るため、minReaderEpoch がこの値を超えるまで解放しない。
        convo::publishAtomic(retiredBuffer[t].epoch, epochRetire, std::memory_order_release); // release: tryReclaim の epoch acquire と HB
        convo::publishAtomic(tail, next, std::memory_order_release);                        // release: tryReclaim の tail acquire と HB しエントリ追加完了を公知
    }

    // -----------------------------------------------------------------------
    // enterReader()  ── Audio Thread（RT）から呼ぶ  ✅ Lock-free
    //
    // 現在の globalEpoch を Reader のエポックとして登録し、参加を表明する。
    // この後 getState() で取得したポインタは、exitReader() までの間有効。
    //
    // @param readerIndex  0 ～ kMaxReaders-1 の固定インデックス
    // -----------------------------------------------------------------------
    void enterReader(int readerIndex) const noexcept
    {
        if (readerIndex >= 0 && readerIndex < kMaxReaders)
        {
            const uint64_t currentEpoch = convo::consumeAtomic(globalEpoch, std::memory_order_acquire); // acquire: swap の fetchAdd acq_rel と HB し最新グローバルエポックを観測
            convo::publishAtomic(readerEpochs[readerIndex], currentEpoch, std::memory_order_release);  // release: getMinReaderEpoch の acquire と HB し参加表明を公知
            // ★ P0-4 (H-03): 参加表明 store と getState() の load の間に full fence を置く。
            //   store buffer に参加表明が残ったまま旧 state を load すると、reclaimer が
            //   kIdleEpoch を観測して解放できる（Dekker）。Writer 側 fence は不要
            //   （retire entry の release 公開は exchange の後）。
            std::atomic_thread_fence(std::memory_order_seq_cst); // NOLINT(forbidden-seq-cst) H-03: paired enterReader fence; SB/Dekker exclusion
        }
    }

    // -----------------------------------------------------------------------
    // exitReader()  ── Audio Thread（RT）から呼ぶ  ✅ Lock-free
    //
    // kIdleEpoch に戻すことで「非参加（静寂状態）」を表明する。
    // この後、Deferred Free Thread は安全にオブジェクトを解放できる可能性がある。
    //
    // NOTE: exitReader() を呼ばずに Reader が停止した場合、そのインデックスの
    //       エポックは kIdleEpoch 以外のままとなり、reclaim がブロックされる。
    //       これは RCU の仕様（設計上の安全側フェール）。
    //
    // @param readerIndex  enterReader() に渡したのと同じインデックス
    // -----------------------------------------------------------------------
    void exitReader(int readerIndex) const noexcept
    {
        if (readerIndex >= 0 && readerIndex < kMaxReaders)
        {
            // relaxed store is sufficient for exiting participant.
            convo::publishAtomic(readerEpochs[readerIndex], kIdleEpoch, std::memory_order_release); // release: getMinReaderEpoch の acquire と HB し非参加を公知
        }
    }

    // -----------------------------------------------------------------------
    // getState()  ── Audio Thread（RT）から呼ぶ  ✅ Lock-free / Wait-free
    //
    // enterReader() と exitReader() の間で呼ぶ。
    // 返されたポインタは exitReader() まで有効が保証される。
    //
    // @return アクティブな ConvolverState へのポインタ（nullptr の場合あり）
    // -----------------------------------------------------------------------
    ConvolverState* getState() const noexcept
    {
        return convo::consumeAtomic(activeState, std::memory_order_acquire); // acquire: swap の exchangeAtomic acq_rel と HB し最新アクティブ状態を観測
    }

    // リングバッファの slot 判定結果（HEAD-6 参照）
    enum class ReclaimResult
    {
        EmptyQueue,  // head==tail。リング空。advanceHead しない。
        SkipNull,    // state==nullptr && epoch==0。advanceHead して次へ。
        Reclaimed,   // slot 正常に reclaim。呼び出し元が ptr を取得して advanceHead。
        Blocked      // epoch>=minReaderEpoch または Invariant Violation。head 停止。
    };

    // -----------------------------------------------------------------------
    // advanceHead()  ── head 更新の唯一の関数（HEAD-4/5）
    //
    // ★ HEAD-4: advanceHead() は head ポインタのみを進める。slot 内容は変更しない。
    // ★ HEAD-5: advanceHead() は release store で head を publish する唯一の関数。
    //
    // 同期規則: next → publishAtomic(head, next) → h = next
    //
    // @param h  現在の head 値（参照、呼び出し後に次位置に更新される）
    // -----------------------------------------------------------------------
    void advanceHead(size_t& h) noexcept
    {
        const size_t next = (h + 1) % kMaxRetired;
        convo::publishAtomic(head, next, std::memory_order_release);
        h = next;
    }

    // -----------------------------------------------------------------------
    // tryReclaimSlot()  ── 単一 slot の判定（HEAD-6）
    //
    // ★ HEAD-6: tryReclaimSlot() shall not modify head, tail, or any atomic index.
    //            Only slot.state may be modified (cleared on reclaim).
    //            headIndex は値渡し（head 非変更を型で表現）。
    //
    // @param headIndex      現在の head 位置（値渡し）
    // @param minReaderEpoch 安全な epoch 閾値
    // @param[out] outPtr    取得したポインタ（Reclaimed 時のみ有効）
    // @return スロット状態
    // -----------------------------------------------------------------------
    ReclaimResult tryReclaimSlot(size_t headIndex, uint64_t minReaderEpoch,
                                 ConvolverState*& outPtr) noexcept
    {
        const uint64_t entryEpoch = convo::consumeAtomic(
            retiredBuffer[headIndex].epoch, std::memory_order_acquire);
        outPtr = convo::consumeAtomic(
            retiredBuffer[headIndex].state, std::memory_order_acquire);

        // Invariant: (state==nullptr) == (epoch==0)
        if ((outPtr == nullptr) != (entryEpoch == 0))
        {
            // HealthEvent 発火は slot 単位で once-per-slot
            jassert(false);
            return ReclaimResult::Blocked;
        }

        // Null slot
        if (outPtr == nullptr && entryEpoch == 0)
            return ReclaimResult::SkipNull;

        // Reclaim 可能
        if (isOlder(entryEpoch, minReaderEpoch))
        {
            // state をクリアしてから ptr を返す（二重取得防止）
            convo::publishAtomic(retiredBuffer[headIndex].state, nullptr,
                                 std::memory_order_release);
            return ReclaimResult::Reclaimed;
        }

        // Reclaim 不可
        return ReclaimResult::Blocked;
    }

    // -----------------------------------------------------------------------
    // tryReclaim()  ── Deferred Free Thread / Message Thread から呼ぶ
    //
    // 呼び出し契約（重要）:
    //   tryReclaim() は Single Consumer 前提。
    //   1つのスレッドのみが継続的に reclaim ループを実行すること。
    //   複数スレッドから同時に呼ぶ構成は対象外（将来拡張時に別設計が必要）。
    //
    // 解放可能なエントリを 1 件取り出して返す。
    // 安全性の保証:
    //   entryEpoch < minReaderEpoch が成立する場合のみ返す。
    //   これは「そのエントリを観測していた全 Reader がすでに退出済み」を意味する。
    //
    // @param minReaderEpoch  getMinReaderEpoch() の戻り値
    // @return 解放すべき ConvolverState*（なければ nullptr）
    // -----------------------------------------------------------------------
    ConvolverState* tryReclaim(uint64_t minReaderEpoch) noexcept
    {
#if defined(JUCE_DEBUG) && !defined(NDEBUG)
        const auto currentThreadId = std::this_thread::get_id();
        if (!reclaimThreadIdInitializedDebug)
        {
            reclaimThreadIdDebug = currentThreadId;
            reclaimThreadIdInitializedDebug = true;
        }
        else
        {
            jassert(reclaimThreadIdDebug == currentThreadId);
        }
#endif

        // ★ Option A: tail に書き込まない。head 専用化（INV-NO-TAIL-WRITE-IN-RECLAIM）

        // 1. フォールバックキューを先に確認
        {
            std::lock_guard<std::mutex> lock(fallbackMutex);
            if (!fallbackQueue.empty())
            {
                const auto entry = fallbackQueue.top();
                if (entry.epoch < minReaderEpoch)
                {
                    if (entry.state != nullptr)
                    {
                        fallbackQueue.pop();
                        return entry.state;
                    }
                }
            }
        }

        // 2. リングバッファを確認（bounded null slot skip）
        size_t h = convo::consumeAtomic(head, std::memory_order_acquire);
        if (h == convo::consumeAtomic(tail, std::memory_order_acquire))
            return nullptr;  // EmptyQueue

        for (size_t i = 0; i < kMaxRetired; ++i)
        {
            ConvolverState* ptr = nullptr;
            const auto result = tryReclaimSlot(h, minReaderEpoch, ptr);

            if (result == ReclaimResult::Reclaimed)
            {
                advanceHead(h);
                return ptr;
            }

            if (result == ReclaimResult::SkipNull)
            {
                advanceHead(h);
                if (h == convo::consumeAtomic(tail, std::memory_order_acquire))
                    return nullptr;
                continue;
            }

            // Blocked (epoch >= minReaderEpoch または Invariant Violation)
            // ★ tail へ回転しない
            break;
        }

        return nullptr;
    }

    // -----------------------------------------------------------------------
    // getSafeEpoch()  ── Deferred Free Thread / Message Thread から呼ぶ
    //
    // 安全なエポック値を計算する。swap() の 2-step bump により、
    // 安全な解放待機エポックは (globalEpoch - 2) となる。
    //
    // @return 安全なエポック値（最小 1）。kIdleEpoch (0) との衝突を回避している。
    // @note 現在は未使用。将来使用する際に kIdleEpoch との区別が必要になる。
    // -----------------------------------------------------------------------
    uint64_t getSafeEpoch() const noexcept
    {
        const uint64_t current = convo::consumeAtomic(globalEpoch, std::memory_order_acquire); // acquire: swap の fetchAdd acq_rel と HB し最新グローバルエポックを観測
        if (current < 3) return 1;  // kIdleEpoch (0) との衝突回避
        return current - 2;
    }

    size_t getPendingRetiredCount() noexcept
    {
        const size_t currentHead = convo::consumeAtomic(head, std::memory_order_acquire); // acquire: tryReclaim の head release と HB
        const size_t currentTail = convo::consumeAtomic(tail, std::memory_order_acquire); // acquire: swap/tryReclaim の tail release と HB
        const size_t ringCount = (currentTail + kMaxRetired - currentHead) % kMaxRetired;

        std::lock_guard<std::mutex> lock(fallbackMutex);
        return ringCount + fallbackQueue.size();
    }

    uint64_t getMinReaderEpoch() const noexcept
    {
        // ★ P0-4 (H-03) 再設計: Reclaimer 側の seq_cst フェンス。
        //   reclaim が成立するのは entryEpoch < minEpoch かつ minEpoch <= この
        //   observedGlobalEpoch のときだけ。ゆえに空読みのときは observedGlobalEpoch が
        //   swap() の bump（release RMW）以降の値であり、exchange の release が
        //   observedGlobalEpoch の acquire load へ HB する。その load とスロット走査の
        //   間に seq_cst フェンスを置くと、[atomics.order]/4.4 の single total order S に
        //   より enterReader() のフェンスと対になって SB（store buffering）を禁止する。
        const uint64_t observedGlobalEpoch = convo::consumeAtomic(globalEpoch, std::memory_order_acquire); // acquire: swap の fetchAdd acq_rel と HB
        std::atomic_thread_fence(std::memory_order_seq_cst); // NOLINT(forbidden-seq-cst) H-03: paired getMinReaderEpoch fence; SB/Dekker exclusion

        // ★ H-03: minEpoch は必ず observedGlobalEpoch 以下に保つ。
        //   reclaim が成立する（entryEpoch < minEpoch）なら観測値は entryEpoch より
        //   新しい modification を読んでおり、それは exchange 後の bump の release
        //   sequence に属するため exchange がフェンスへ HB する。この不変条件が
        //   上記フェンス対の証明の前提になる。
        uint64_t minEpoch = observedGlobalEpoch;

        for (size_t i = 0; i < kMaxReaders; ++i) {
            const uint64_t e = convo::consumeAtomic(readerEpochs[i], std::memory_order_acquire); // acquire: enterReader/exitReader の publishAtomic release と HB しエポックを観測
            if (e != kIdleEpoch && isOlder(e, minEpoch))
                minEpoch = e;
        }

        return minEpoch;
    }

    // ラップアラウンドを考慮した「より古い」判定（RCU で必須）
    // AudioEngine の processDeferredReleases からも呼び出し可能
    static inline bool isOlder(uint64_t a, uint64_t b) noexcept
    {
        return static_cast<int64_t>(a - b) < 0;
    }

private:
    // -----------------------------------------------------------------------
    // 内部データ構造
    // -----------------------------------------------------------------------

    // リタイアバッファの 1 エントリ
    struct RetiredEntry
    {
        std::atomic<ConvolverState*> state {nullptr};
        std::atomic<uint64_t>        epoch {0};
    };

    // フォールバックキューのエントリ（バッファ溢れ時に使用）
    // priority_queue を Min-Heap として使うため、epoch が大きいほど低優先度。
    struct FallbackEntry
    {
        ConvolverState* state;
        uint64_t        epoch;

        bool operator<(const FallbackEntry& o) const noexcept
        {
            // std::priority_queue はデフォルトで Max-Heap のため、
            // epoch が大きいものを low-priority（後回し）にするために逆転させる。
            return epoch > o.epoch;
        }
    };

    // アクティブな状態（Audio Thread が参照するポインタ）
    std::atomic<ConvolverState*> activeState {nullptr};

    // リタイアリングバッファ（固定容量、Lock-free）
    std::array<RetiredEntry, kMaxRetired> retiredBuffer {};
    std::atomic<size_t> head {0};
    std::atomic<size_t> tail {0};

    // グローバルエポックカウンタ（swap() ごとに 2 進む）
    std::atomic<uint64_t> globalEpoch {0};

    // Reader ごとのエポック追跡（kIdleEpoch = 非参加）
    // mutable: enterReader/exitReader は const メソッドとして提供（RCUの論理的状態不変）
    // mutable: enterReader/exitReader は const メソッドとして提供（RCUの論理的状態不変）
    mutable std::array<std::atomic<uint64_t>, kMaxReaders> readerEpochs {}; // NOLINT(thread-local) RT-SAFE: std::atomic<uint64_t> は POD-like でデストラクタなし。

    // フォールバックキュー（バッファ溢れ時、非 RT スレッドのみ使用）
    static constexpr size_t kMaxFallback = 1024;  // ★ ADD-1: bounded（暫定値、kHealthThreshold 以上）
    std::mutex                                 fallbackMutex;
    std::priority_queue<FallbackEntry>         fallbackQueue;
    std::atomic<uint64_t>                      fallbackOverflowCount_{0}; // ★ ADD-1: diagnostic only（relaxed）

    // Retire authority coordinator reference
    convo::isr::RuntimeIntentCoordinator* m_retireCoordinator{nullptr};

#if defined(JUCE_DEBUG) && !defined(NDEBUG)
    std::thread::id reclaimThreadIdDebug {};
    bool reclaimThreadIdInitializedDebug = false;
#endif
};

} // namespace convo
