#pragma once

#include <atomic>
#include <cstdint>
#include <array>
#include <vector>
#include <filesystem>
#include <mutex>  // ★ FUTURE-5 (work88): フリーリスト保護用
#include <cassert>  // ★ P0-6 (C-B): free list の二重 push 検出
#include "AtomicAccess.h"  // ★ work88 (Phase 3): isRetired の atomic 状態参照用（consumeAtomic）

namespace convo {
namespace isr {

/**
 * ISR 10層 Architecture Layer 2: DSPHandle Runtime
 * DSP ownership の source-of-truth を管理し、lifetime ambiguity を排除する。
 */

/**
 * DSP スロット + 世代による handle（ABA 防止）
 *
 * alignas(16): 16バイト構造体の atomic に必要な原子的 CAS semantics を、将来の
 * lock-free 切替（atomic_ref 参照形 / wrapper 案）でも保証するための静的保証。
 * MSVC の atomic<16B by-value> は lock-pool で動作し is_lock_free()==false が正確
 * （D152-R2）。（ISRDSPHandle.cpp:12-20 / ISRDSPHandle.h:204-218 参照）
 */
#pragma warning(push)
#pragma warning(disable : 4324) // C4324: alignas(16) による意図的なパディングを許容
struct alignas(16) DSPHandle
{
    uint32_t slot;        // レジストリスロット番号
    uint64_t generation;  // ★ B-1: 64bit化（世代番号）

    bool isNull() const noexcept
    {
        return slot == 0 && generation == 0;
    }

    static DSPHandle null() noexcept
    {
        return { 0, 0 };
    }

    bool operator==(const DSPHandle& other) const noexcept
    {
        return slot == other.slot && generation == other.generation;
    }

    bool operator!=(const DSPHandle& other) const noexcept
    {
        return !(*this == other);
    }
};
#pragma warning(pop)

/**
 * DSP 生命周期状態
 */
enum class DSPState
{
    Constructing,    // create 呼び出し後、Active 前
    Active,          // 通常使用中
    CrossfadingIn,   // crossfade 中（新 DSP 側）
    CrossfadingOut,  // crossfade 中（旧 DSP 側）
    Retired,         // retire 完了、grace period 中
    Quarantined,     // 問題検出によりアクセス禁止
    DestroyPending,  // ★ A-1.4: shutdown時の解放予約状態（TOCTOU防止）
    Reclaimed        // メモリ解放済み
};

/**
 * DSP resolve 結果
 */
struct ResolvedDSP
{
    void* instance;  // DSP インスタンスポインタ（nullptr if invalid）
    bool valid;      // handle 検証結果
    bool isStale;    // generation mismatch の場合 true
};

/**
 * ★ Issue #321: quarantine の遷移結果。
 *   Applied          : Active/Retired 等の割当済み状態から Quarantined へ遷移した。
 *   AlreadyQuarantined: 同じ generation の Quarantined が既に存在する（冪等・無変更）。
 *   Rejected         : 未割当 / generation 0 / generation 不一致 /
 *                      Reclaimed / DestroyPending 等。一切変更しない。
 */
enum class DSPQuarantineOutcome : uint8_t
{
    Applied = 0,
    AlreadyQuarantined = 1,
    Rejected = 2
};

/**
 * ★ F1' (2026-10-25): DSPCore の寿命 lease。
 *
 *   `tryPin(handle)` が成功したときだけ生成され、生存している間は
 *   対象インスタンスが解放されないことを保証する。生ポインタは `get()` 経由でのみ
 *   公開され、`operator bool` が false の lease の `get()` は nullptr を返す。
 *
 *   規約（設計資料 F1-PIN-DESIGN-REVIEW の R1-R6）:
 *     R2: lease は「そのポインタを使い終わるスコープ全体」に置く（get() を持ち出さない）。
 *     R3: コピー不可（move のみ）。
 *     R5: tryPin / 解除は RT 可（ロック・確保・待機なし）。
 */
class DSPHandlePin
{
public:
    DSPHandlePin() noexcept = default;

    DSPHandlePin(const DSPHandlePin&) = delete;
    DSPHandlePin& operator=(const DSPHandlePin&) = delete;

    DSPHandlePin(DSPHandlePin&& other) noexcept
        : owner_(other.owner_), slot_(other.slot_), instance_(other.instance_)
    {
        other.owner_ = nullptr;
        other.instance_ = nullptr;
        other.slot_ = 0;
    }

    DSPHandlePin& operator=(DSPHandlePin&& other) noexcept
    {
        if (this != &other)
        {
            release();
            owner_ = other.owner_;
            slot_ = other.slot_;
            instance_ = other.instance_;
            other.owner_ = nullptr;
            other.instance_ = nullptr;
            other.slot_ = 0;
        }
        return *this;
    }

    ~DSPHandlePin() noexcept { release(); }

    [[nodiscard]] explicit operator bool() const noexcept { return instance_ != nullptr; }
    [[nodiscard]] void* get() const noexcept { return instance_; }
    [[nodiscard]] uint32_t slot() const noexcept { return slot_; }

private:
    friend class DSPHandleRuntime;

    DSPHandlePin(DSPHandleRuntime* owner, uint32_t slot, void* instance) noexcept
        : owner_(owner), slot_(slot), instance_(instance) {}

    void release() noexcept;

    DSPHandleRuntime* owner_ = nullptr;
    uint32_t slot_ = 0;
    void* instance_ = nullptr;
};

/**
 * crossfade ID（複数 crossfade の同時追跡用）
 */
using CrossfadeId = uint32_t;

/**
 * crossfade 記録
 */
#pragma warning(push)
#pragma warning(disable : 4324) // C4324を抑制 - struct padding due to alignment
struct CrossfadeRecord
{
    CrossfadeId id;
    DSPHandle   fromHandle;
    DSPHandle   toHandle;
    uint64_t    startEpoch;
    bool        active;
};
#pragma warning(pop)

/**
 * レジストリスロット内部構造
 */
struct DSPRegistrySlot
{
    std::atomic<uint64_t> generation;  // ★ B-1: 64bit化（ABA 防止世代番号）
    static_assert(std::atomic<uint64_t>::is_always_lock_free,
        "atomic<uint64_t> must be lock-free on x64 for ISR Runtime");
    // ★ F2' (2026-10-25): instance を atomic 化。create()/reclaim()/invalidateForDestroy() が
    //   書き込み、resolve() が別スレッドから読むため、plain pointer は正式なデータ競合だった
    //   （クラッシュダンプの stale slot は解放経路と並行に読まれていた）。
    //   void* と同サイズ・同アラインメントなのでスロットのレイアウトは不変（24 バイト）。
    std::atomic<void*>    instance;    // DSP インスタンスポインタ
    std::atomic<DSPState> state;       // 現在状態（atomic access）
    // ★ F1' (2026-10-25): pin 受付と pin 数を **単一ワード** に持つ。
    //   bit 63      = kPinClosed（破棄が受付を閉じた）
    //   bits 0..62  = pin 数
    //   2 ワード（受付フラグ + カウンタ）に分けると「受付が開いているか確認 → +1」の間に
    //   破棄が割り込む窓が残る（レビュー指摘 A: 受付閉鎖と寿命保護は別の不変条件）。
    //   1 ワードの CAS なら「開いていることを確認して +1」が不可分になり、
    //   「閉じた後に新しい pin が成立する」順序が存在しなくなる。
    std::atomic<uint64_t> pinState;
};

/**
 * DSP ハンドル runtime
 * 全 DSP reference の source-of-truth を管理
 */
class DSPHandleRuntime
{
public:
    // ★ F1' (2026-10-25): DSPHandlePin は release() で releasePinSlot を呼ぶ。
    friend class DSPHandlePin;

    static constexpr size_t MAX_DSP_SLOTS = 256;

    DSPHandleRuntime();
    ~DSPHandleRuntime();

    // NonRT: DSP インスタンスを登録し DSPHandle を返す
    // ★ F3' (2026-10-25): 同一インスタンスに複数の有効ハンドルを発行しない。
    //   - 既存スロットが live（Constructing/Active/CrossfadingIn/CrossfadingOut）なら
    //     そのハンドルを返す（重複排除）。
    //   - 既存スロットが Retired/DestroyPending/Quarantined なら **拒否**（null を返す）。
    //     破棄が確定したオブジェクトの再登録は「復活」であり、retire が片方のスロットしか
    //     無効化しないまま他方が Active で残る経路になる（ダンプの slot 251/254）。
    //   - Reclaimed は instance が null なので一致せず、アドレス再利用の新オブジェクトは
    //     通常どおり登録できる。
    DSPHandle create(void* dspInstance);

    // ★ F2' (2026-10-25): DSPCore のメモリ解放より前に、そのインスタンスを指す全スロットを
    //   解決不能にする（DestroyPending → Reclaimed + instance=nullptr + free list 返却）。
    //   AudioEngine::destroyDSPCoreNode（DSPCore 解放の唯一の漏斗）から呼ばれる。
    //   閉じる欠陥: 解放済みメモリを指したまま Active/Retired で残るスロット（ダンプの 251）。
    //   閉じない欠陥: resolve() が state と instance を読んだ直後〜解放の間の TOCTOU。
    //   これは pin 方式（F1'・別課題）でしか閉じない。
    //   戻り値: true = 解放してよい / false = pin が残っており **解放してはならない**（延期）。
    //   F1' で「pin の消滅を待つ」責務が入ったため、bool を返す契約へ変更した。
    [[nodiscard]] bool invalidateForDestroy(void* dspInstance,
                                            int timeoutMs = 2000) noexcept;

    // ★ R-51 (2026-10-30): slot を直接指定する版。instance の可視性に依存せず、
    //   登録時に記録した (slot, generation) で pin の受付を閉じ、消滅を待つ。
    //   戻り値: true = 解放してよい / false = pin が残っており **解放してはならない**（延期）。
    //   タイムアウト（timeoutMs 経過）は「解放してよい」を意味しない。
    [[nodiscard]] bool invalidateForDestroyBySlot(uint32_t slot, uint64_t generation,
                                                   int timeoutMs = 50) noexcept;

    // ★ F1' (2026-10-25): 寿命 lease の取得。成功した lease の生存中は
    //   invalidateForDestroy / reclaim がそのインスタンスを解放できない。
    //   RT 可（ロック・動的確保・待機なし。単一ワード CAS のみ）。
    //   失敗（null handle / generation 不一致 / 受付閉鎖 / instance なし）は空の lease。
    [[nodiscard]] DSPHandlePin tryPin(DSPHandle handle) noexcept;

    // ★ F1' (2026-10-25): 破棄側の受付閉鎖。以後の tryPin は必ず失敗する。
    //   戻り値: 閉鎖を確定させたか（既に閉鎖済みなら false）。
    //   RT 不可（破棄は NonRT）。閉鎖後に pinCount を観測して 0 を待つ。
    [[nodiscard]] bool closePinsForDestroy(uint32_t slot, uint64_t expectedGeneration) noexcept;

    // ★ F1' (2026-10-25): 指定スロットの現在の pin 数（破棄側の待機用）。
    [[nodiscard]] uint32_t pinnedCount(uint32_t slot) const noexcept;

    // RT/NonRT: handle を検証し、有効な参照を返す
    // stale handle（generation mismatch）は build別ポリシーで処理
    ResolvedDSP resolve(DSPHandle handle) const noexcept;

    // NonRT: crossfade 開始（from と to の state を更新）
    // id は CrossfadeAuthorityRuntime::registerCrossfade() から注入
    void beginCrossfade(DSPHandle from, DSPHandle to, CrossfadeId id);

    // NonRT: crossfade を使わず handle を Active に昇格
    void activate(DSPHandle handle);

    // NonRT: crossfade 終了（from を Retired に遷移）
    void endCrossfade(CrossfadeId id);

    // NonRT: DSP を Retired に遷移（grace period 開始）
    void retire(DSPHandle handle);

    // NonRT: 問題検出時に DSP を Quarantined に遷移（後方互換 wrapper）。
    //   実際の可否は tryQuarantine() が generation/state を検証して決める。
    void quarantine(DSPHandle handle);

    // ★ Issue #321: generation + 許可状態を検証して Quarantined へ遷移。
    //   検証から CAS まで transaction mutex で保護する。
    //   State policy:
    //     unallocated / generation 0 / generation mismatch -> Rejected
    //     Reclaimed / DestroyPending                     -> Rejected
    //     Constructing / Active / CrossfadingIn/Out /
    //     Retired (matching generation)                  -> Applied
    //     Quarantined (matching generation)              -> AlreadyQuarantined
    //                                                       (idempotent no-op)
    [[nodiscard]] DSPQuarantineOutcome tryQuarantine(DSPHandle handle) noexcept;

    // ★ Issue #321: 遷移前の事前検証（副作用なし）。transaction mutex 下で
    //   複数系統の更新前に呼ぶ。Applied は「遷移可能」を意味する。
    [[nodiscard]] DSPQuarantineOutcome validateQuarantine(DSPHandle handle) const noexcept;

    // ★ Issue #321: generation 一致時の現在 state（不一致/未割当は Reclaimed）。
    //   複数系統トランザクションの失敗時ロールバック用。
    [[nodiscard]] DSPState slotStateOf(DSPHandle handle) const noexcept;

    // ★ Issue #321: transaction 内で行った Quarantined 遷移を直前の許可状態へ戻す。
    //   現在も同じ generation / Quarantined のときだけ CAS で戻す。
    [[nodiscard]] bool rollbackQuarantine(DSPHandle handle, DSPState previousState) noexcept;

    // ★ Issue #321: Slot 直接 quarantine は generation 必須。
    //   成功時のみ true（Applied）。未割当 / generation 0 / 不一致 / 終端状態は false。
    [[nodiscard]] bool quarantineSlot(uint32_t slot, uint64_t expectedGeneration) noexcept;

    // ★ work70: 登録のロールバック（Constructing → Reclaimed）
    //   Only Constructing may be rolled back. Future intermediate states require redesign.
    //   ★ Issue #321: 最終遷移（instance null → Reclaimed → free list push）は
    //   dspQuarantineTransactionMutex() -> freeListMutex_ の順で保護する。
    //   observer / pin drain は transaction の外に置き、既存 C-C interleaving を維持する。
    [[nodiscard]] bool rollbackRegistration(DSPHandle handle) noexcept;

    // ★ work88 (Phase 3): handle が Retired 状態か確認（保留 reclaim の再試行ガード用）。
    //   quarantineSlot が後から Quarantined に遷移した handle を requestReclaim が
    //   Retired に上書きしないようにする。Retired のままの場合のみ reclaim 対象とする。
    [[nodiscard]] bool isRetired(DSPHandle handle) const noexcept
    {
        if (handle.isNull() || handle.slot == 0 || handle.slot >= MAX_DSP_SLOTS
            || handle.generation == 0)
            return false;
        if (convo::consumeAtomic(registry_[handle.slot].generation, std::memory_order_acquire)
            != handle.generation)
            return false;
        return convo::consumeAtomic(registry_[handle.slot].state, std::memory_order_acquire)
            == DSPState::Retired;
    }

    // ★ Issue #321: cleanup 側が「同じ generation のまま既に Reclaimed」を
    //   識別するための観測（状態遷移はしない）。
    [[nodiscard]] bool isReclaimed(DSPHandle handle) const noexcept
    {
        if (handle.isNull() || handle.slot == 0 || handle.slot >= MAX_DSP_SLOTS
            || handle.generation == 0)
            return false;
        if (convo::consumeAtomic(registry_[handle.slot].generation, std::memory_order_acquire)
            != handle.generation)
            return false;
        return convo::consumeAtomic(registry_[handle.slot].state, std::memory_order_acquire)
            == DSPState::Reclaimed;
    }

    // ★ A-1.5: slot が crossfade に関与しているか確認
    bool isSlotInCrossfade(uint32_t slot) const noexcept;

    // ★ Issue #321: generation を含む handle が crossfade に関与しているか確認。
    bool isHandleInCrossfade(DSPHandle handle) const noexcept;

    // ★ A-1.4: shutdown専用解放（2段階: DestroyPending → Reclaimed）
    // F-2 (2026-10-25): pin contract. true = destroyed (slot returned to the free list),
    // false = not done (pin held / not eligible / state mismatch) and NOTHING was changed
    // (state stays Quarantined, instance and slot ownership retained). Callers must treat
    // false as "deferred" and retry on a later tick or at shutdown.
    [[nodiscard]] bool destroyQuarantineSlot(uint32_t slot, uint64_t expectedGeneration) noexcept;

    // F-2 (2026-10-25): retry quarantine-slot destruction after pins drain.
    //   Owner: the slot (kept in state Quarantined) / Retry subject: AudioEngine's reclaim
    //   tick (tryReclaimResources) and the shutdown drain.
    [[nodiscard]] std::size_t retryDeferredQuarantineDestroy() noexcept;

    // Number of quarantine slots whose destruction is deferred (observation only).
    [[nodiscard]] std::uint32_t deferredQuarantineDestroyCount() const noexcept;

#if defined(CONVOPEQ_UNIT_TESTS)
    // ★ F2 決定論化 (2026-12-07): Free List の直接観測（テスト専用・NonRT）。
    //
    //   背景: 従来の F2 は「回収した slot を有界回数の登録で取り直せること」で
    //   Free List への返却を推定していた。ところが Free List は LIFO であり、
    //   稼働中のエンジン自身も同じリストから pop する。したがって
    //     「まだ返っていない」と「他者が先に取り出した」が区別できず、
    //   回収が正しく完了していても探索窓を超えると FAIL していた。
    //
    //   本 API は push 済みかどうかを freeListMutex_ の保護下で直接返す。
    //   製品の push/pop には一切触れない（読み取りのみ）。
    //   製品ターゲット（CONVOPEQ_UNIT_TESTS 未定義）には宣言も定義も存在しない。
    //
    //   hasFreeSlotForTest : slot が Free List に登録されているか。
    //   freeSlotCountForTest : 現在の Free List 長（二重 push の検出に使う）。
    //   freeSlotMultiplicityForTest : slot が Free List に現れる回数
    //                                 （0 = 未返却 / 1 = 正常 / 2 以上 = 二重 push）。
    [[nodiscard]] bool hasFreeSlotForTest(std::uint32_t slot) const noexcept;
    [[nodiscard]] std::size_t freeSlotCountForTest() const noexcept;
    [[nodiscard]] std::size_t freeSlotMultiplicityForTest(std::uint32_t slot) const noexcept;
#endif

    // ★ P0-7 残存課題 (C-C): rollback の deferred 終端。
    //   所有者: slot（Constructing のまま保持）/ 再試行: AudioEngine の reclaim tick と
    //   shutdown drain。pin が残っている間は slot を再利用しない。RT 不可（NonRT 専用）。
    //
    //   ★ C-C generation 競合の是正（2026-12-04）:
    //   marker は slot 単位の bit ではなく「deferred 対象の generation」を保持する。
    //   旧 bit mask は世代を持たないため、retry が marker 確認後に registry から
    //   generation を読み直すと、その間に slot が再利用された場合に **新世代** を
    //   rollback し得た（C-C-2 違反）。世代を marker 自体に持たせ、retry は
    //   marker の世代だけを対象にする。
    //   不変条件:
    //     C-C-1: deferred 対象は marker を作成した世代に限定する。
    //     C-C-2: 古い世代の retry は新しい世代の slot を rollback しない。
    //     C-C-3: marker の解除は対象 generation との CAS 一致時のみ行う。
    //     C-C-4: marker 確認から rollback 実行までの slot 再利用で世代を取り違えない。
    //     C-C-5: pin 残存時は slot を再利用しない（従来どおり）。
    //     C-C-6: 世代不一致で作用しない場合も、**自分の世代** の marker は解除する
    //            （clearRollbackDeferred の CAS が新世代 marker を保護する）。
    //            rollbackRegistration の pin 確認と mark の間に slot が再利用されると、
    //            古い世代の marker が残留し得るため。
    [[nodiscard]] std::size_t retryDeferredRollbackDestroy() noexcept;
    [[nodiscard]] std::uint32_t deferredRollbackCount() const noexcept;
    [[nodiscard]] bool isRollbackDeferred(std::uint32_t slot) const noexcept;
    // 観測用: その slot の deferred 対象 generation（0 = deferred なし）。
    [[nodiscard]] std::uint64_t deferredRollbackGenerationOf(std::uint32_t slot) const noexcept;
    // rollback の deferred マーク操作（NonRT）。rollbackRegistration が使う。
    //   mark は世代を記録し、clear は **同じ世代のときだけ** 解除する（CAS）。
    void markRollbackDeferred(std::uint32_t slot, std::uint64_t generation) noexcept;
    void clearRollbackDeferred(std::uint32_t slot, std::uint64_t generation) noexcept;

    // ★ C-C テスト用観測点（NonRT 専用）。retry が deferred generation を取得した直後、
    //   registry を読む前に 1 回だけ呼ばれる。製品経路では nullptr（何もしない）。
    //   呼出し側は「marker 取得 → slot 再利用 → retry 再開」を決定論的に作るために使う。
    //   スレッド安全: 設定は retry を呼ぶ前に単一スレッドから行うこと（NonRT）。
    using DeferredRollbackRetryObserver = void (*) (std::uint32_t slot,
                                                    std::uint64_t deferredGeneration,
                                                    void* context);
    void setDeferredRollbackRetryObserverForTest (DeferredRollbackRetryObserver observer,
                                                  void* context) noexcept;

    // ★ C-C-6 テスト用観測点（NonRT 専用）。rollbackRegistration が pin 残留を確認し、
    //   markRollbackDeferred を呼ぶ直前に 1 回だけ呼ばれる。製品経路では nullptr。
    //   「pin 確認 → mark」の間に slot が再利用される競合を決定論的に作るために使う。
    //   呼出しは freeListMutex_ の外（pin 残留分岐）だけであり、hook 内から
    //   registry 操作を呼んでもデッドロックしない。
    using RollbackDeferredMarkObserver = void (*) (std::uint32_t slot,
                                                   std::uint64_t generation,
                                                   void* context);
    void setRollbackDeferredMarkObserverForTest (RollbackDeferredMarkObserver observer,
                                                 void* context) noexcept;

    // ★ Issue #321 テスト用観測点（NonRT 専用）。rollbackRegistration の最終遷移で、
    //   generation / state / pin の再確認後、instance null → Reclaimed → free list push
    //   の直前に 1 回だけ呼ばれる。製品経路では nullptr。
    //   呼出し時は dspQuarantineTransactionMutex() と freeListMutex_ を保持している。
    //   hook 内から registry 操作やロック取得を行わないこと（deadlock 防止）。
    //   目的: rollback の最終変更が transaction に参加していることと、3 系統
    //   quarantine との直列化を決定論的に検証する。
    using RollbackFinalMutationObserver = void (*) (std::uint32_t slot,
                                                    std::uint64_t generation,
                                                    void* context);
    void setRollbackFinalMutationObserverForTest (RollbackFinalMutationObserver observer,
                                                  void* context) noexcept;

    // ★ Issue #321 テスト用観測点（NonRT）。destroyQuarantineSlot が
    //   Quarantined -> DestroyPending の CAS に成功した直後、Reclaimed へ進む前に
    //   1 回だけ呼ばれる。DestroyPending 中の拒否が 3 系統を変えないことを固定する。
    using QuarantineDestroyPendingObserver = void (*) (std::uint32_t slot,
                                                       std::uint64_t generation,
                                                       void* context);
    void setQuarantineDestroyPendingObserverForTest (QuarantineDestroyPendingObserver observer,
                                                     void* context) noexcept;

    // ★ Issue #321: deferred marker は slot ごとの generation を保持する。
    //   slot 再利用後に古い retry が新世代へ作用しないこと（rollback marker と同契約）。
    void markQuarantineDeferred(std::uint32_t slot, std::uint64_t generation) noexcept;
    void clearQuarantineDeferred(std::uint32_t slot, std::uint64_t generation) noexcept;
    [[nodiscard]] bool isQuarantineDeferred(std::uint32_t slot) const noexcept;
    [[nodiscard]] std::uint64_t deferredQuarantineGenerationOf(std::uint32_t slot) const noexcept;
    [[nodiscard]] std::uint32_t deferredCount() const noexcept;

    // ★ P0-4B DELETE-7: shutdown 時のみ Coordinator をバイパスした強制 reclaim は
    //   R4 Phase 7（2026-08-10）にて完全削除済み。通常パスは Coordinator の Reclaim
    //   Authority（RuntimeIntentCoordinator::reclaim(ReclaimMode, ...)）に一本化。
    //   旧 shutdownReclaim() は reclaim(handle) の単なるエイリアスであり、epoch 安全確認
    //   （RuntimeEBR）/ quiescence proof（ShutdownQuiescent）をバイパスしていたため、
    //   AC-R4-1（call sites == 0）・AC-R4-2（symbol absent）に従い除去した。

    // NonRT: 現在の active runtime DSP handle を取得
    DSPHandle getActiveRuntimeDSPHandle() const noexcept;

    // NonRT: 現在の fading runtime DSP handle を取得（crossfade 中のみ有効）
    DSPHandle getFadingRuntimeDSPHandle() const noexcept;

    // スロット状態ダンプ（デバッグ・CI用）
    void emitOwnershipTrace(const std::filesystem::path& outputPath) const;

private:
    friend class RuntimeIntentCoordinator;

    // NonRT: grace period 完了後のメモリ解放（Coordinator 専用）
    // DELETE-1: reclaim() は Coordinator のみ呼び出し可能。
    //   外部からは Coordinator::requestReclaim() 経由で実行する。
    void reclaim(DSPHandle handle);
    std::array<DSPRegistrySlot, MAX_DSP_SLOTS> registry_{};

    // ★ F1' (2026-10-25): pinState のビット定義。
    //   bit 63 = kPinClosed / bits 0..62 = pin 数。単一ワード CAS で
    //   「受付が開いていることを確認して +1」を不可分に行う。
    static constexpr uint64_t kPinClosedBit = 1ull << 63;
    static constexpr uint64_t kPinCountMask = ~kPinClosedBit;

    // ★ F1' (2026-10-25): DSPHandlePin::release() から呼ばれる（DSPHandlePin は friend）。
    void releasePinSlot(uint32_t slot) noexcept;

    // ★ F1' (2026-10-25): 破棄側の待機。targets は {slot, generation} の配列
    //   （型消去して void* で受ける。ISRDSPHandle.h の public 面を増やさないため）。
    struct PinDrainTarget { uint32_t slot; uint64_t generation; };
    [[nodiscard]] bool waitForPinsToDrain(const void* targets, size_t targetCount,
                                          int timeoutMs) noexcept;
    // ★ FUTURE-5 (work88): O(1) 確保用フリーリスト（slot 1..255 をスタック管理。slot 0 は
    //   null handle 表現のため使用しない — 既存 create() の線形スキャン開始位置と同一契約）。
    //   create() はフリーリスト pop（O(1)）、reclaim/rollbackRegistration は push（O(1)）。
    //   全操作は NonRT（registerDSPHandleForRuntime / Coordinator reclaim）のため mutex 保護で十分。
    mutable std::mutex freeListMutex_;

    std::array<uint32_t, MAX_DSP_SLOTS> freeSlots_{};
    uint32_t freeSize_ = 0;

    // ★ P0-6 (C-B): free list への push は 1 か所だけを通す。
    //   freeListMutex_ を保持した状態で呼ぶこと（呼出し側で LockScope を取る）。
    //   不変条件: freeSlots_ に同じ slot が 2 回入らない。
    //   push してよいのは「Reclaimed へ遷移させた唯一の所有者」だけであり、
    //   DestroyPending は他者が終端中を意味するため push しない。
    void pushFreeSlotLocked(uint32_t slot) noexcept
    {
        if (slot == 0 || freeSize_ >= MAX_DSP_SLOTS)
            return;
        // 二重 push の最終防壁（Debug では検出、Release では挿入しない）。
        for (std::size_t i = 0; i < freeSize_; ++i)
        {
            if (freeSlots_[i] == slot)
            {
                assert(false && "DSPHandleRuntime: slot pushed to the free list twice");
                return;
            }
        }
        freeSlots_[freeSize_++] = slot;
    }


    // F-2 (2026-10-25): non-zero while at least one quarantined slot could not be destroyed
    // ★ Issue #321: スロット単位の deferred marker を generation 付きで保持する。
    //   0 = deferred なし。mark は 0 -> generation の CAS、clear は generation 一致 CAS。
    //   古い retry が新しい世代の marker を消したり、新世代の slot を破棄したりしない。
    std::array<std::atomic<std::uint64_t>, MAX_DSP_SLOTS> deferredQuarantineGeneration_{};
    // ★ P0-7 残存課題 (C-C) / generation 競合是正:
    //   rollbackRegistration が pin 残留で終端できなかった slot の **世代** を保持する。
    //   0 = deferred なし。create() の初回 generation は 1 なので 0 は予約値として安全。
    //   旧 bit mask（世代なし）は廃止した。1 slot = 8 bytes の素直な配列で、
    //   mark / clear は単一ワード CAS のため世代と marker の対応が原子的に決まる。
    std::array<std::atomic<std::uint64_t>, MAX_DSP_SLOTS> deferredRollbackGeneration_{};
    // ★ C-C テスト用観測点（NonRT）。既定は無効。
    DeferredRollbackRetryObserver deferredRollbackRetryObserver_ = nullptr;
    void* deferredRollbackRetryObserverContext_ = nullptr;
    RollbackDeferredMarkObserver rollbackDeferredMarkObserver_ = nullptr;
    void* rollbackDeferredMarkObserverContext_ = nullptr;
    RollbackFinalMutationObserver rollbackFinalMutationObserver_ = nullptr;
    void* rollbackFinalMutationObserverContext_ = nullptr;
    QuarantineDestroyPendingObserver quarantineDestroyPendingObserver_ = nullptr;
    void* quarantineDestroyPendingObserverContext_ = nullptr;
    // ★ ADR-005 / (A6): compile-time invariants for the ISR DSPHandle runtime.
    //   DSPHandle is a 16-byte POD; its atomic requires atomic 16-byte CAS semantics
    //   (MSVC: lock-pool backend, is_lock_free()==false is accurate; all consumers NonRT).
    //   alignas(16) prepares a future lock-free switch. x64 ABI assumed (no 32-bit target).
    static_assert(std::is_trivially_copyable_v<DSPHandle>,
        "DSPHandle must be trivially copyable for ISR Runtime");
    static_assert(std::is_standard_layout_v<DSPHandle>,
        "DSPHandle must be standard layout for ISR Runtime");
    static_assert(alignof(DSPHandle) >= 16,
        "DSPHandle must be alignas(16) (lock-free switch readiness; MSVC atomic<16B> uses lock-pool)");
#if !defined(_MSC_VER)
    // Clang/GCC x64: alignas(16) guarantees lock-free atomics — enforce at compile time.
    static_assert(std::atomic<DSPHandle>::is_always_lock_free,
        "atomic<DSPHandle> must be lock-free on x64 for ISR Runtime");
#else
    // MSVC x64 (Debug/Release): atomic<16B by-value> uses the STL lock-pool backend
    //   (is_lock_free()==false is an ACCURATE report — D152-R2). The runtime value is
    //   recorded in DSPHandleRuntime's ctor (ISRDSPHandle.cpp:12-27); false is expected.
#endif
    std::atomic<DSPHandle> activeRuntimeDSPHandle_{ DSPHandle::null() };
    std::atomic<DSPHandle> fadingRuntimeDSPHandle_{ DSPHandle::null() };

    // ★ 監査指摘 (work88): beginCrossfade（CoordinatorLoop の push_back）と endCrossfade /
    //   isSlotInCrossfade（Timer 等の走査）が別スレッドから crossfadeRecords_ を操作するため
    //   mutex で保護する（全アクセス NonRT のため RT 影響なし）。
    mutable std::mutex crossfadeRecordsMutex_;
    std::vector<CrossfadeRecord> crossfadeRecords_;

    DSPState getSlotState(uint32_t slot) const noexcept;
    void setSlotState(uint32_t slot, DSPState newState) noexcept;
};

/**
 * crossfade 期間中の authority 管理
 */
class CrossfadeAuthorityRuntime
{
public:
    CrossfadeAuthorityRuntime();
    ~CrossfadeAuthorityRuntime();

    // crossfade 登録
    CrossfadeId registerCrossfade(DSPHandle from, DSPHandle to);

    // crossfade 終了
    void unregisterCrossfade(CrossfadeId id);

    // 現在アクティブな crossfade 一覧を取得
    std::vector<CrossfadeRecord> getActiveCrossfades() const noexcept;

    // 特定の handle に関連する crossfade があるか確認
    bool hasCrossfadeInvolving(DSPHandle handle) const noexcept;

private:
    // ★ 監査指摘 (work88): registerCrossfade（CoordinatorLoop）と unregisterCrossfade /
    //   getActiveCrossfades（Timer）が別スレッドから records_ を操作するため、mutex で保護する。
    //   全アクセスは NonRT（CoordinatorLoop / Timer）のため RT 影響なし。
    mutable std::mutex recordsMutex_;
    std::vector<CrossfadeRecord> records_;
    std::atomic<CrossfadeId> nextId_{1};
};

}  // namespace isr
}  // namespace convo
