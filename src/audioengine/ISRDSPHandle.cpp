#include "ISRDSPHandle.h"
#include "ISRDSPQuarantineTransaction.h"

#include <bit>
#include "AtomicAccess.h"
#include "RtMeasureRing.h"   // R-107 U4: 非 RT ロック計測

#include <cassert>
#include <fstream>

namespace convo {
namespace isr {

namespace {

// ★ Issue #321: quarantine が許可される割当済み状態。
//   未割当 / generation 0 / generation 不一致 / Reclaimed / DestroyPending は
//   呼び出し側で拒否する。Quarantined は再入として無変更（AlreadyQuarantined）。
[[nodiscard]] constexpr bool isQuarantineAllowedState(DSPState state) noexcept
{
    return state == DSPState::Constructing
        || state == DSPState::Active
        || state == DSPState::CrossfadingIn
        || state == DSPState::CrossfadingOut
        || state == DSPState::Retired;
}

[[nodiscard]] constexpr bool isAllocatedHandle(DSPHandle handle) noexcept
{
    return handle.slot != 0 && handle.slot < DSPHandleRuntime::MAX_DSP_SLOTS
        && handle.generation != 0;
}

} // namespace

DSPHandleRuntime::DSPHandleRuntime()
{
    // Runtime初期化時に atomic<DSPHandle> の runtime is_lock_free() 値を一度だけ記録検証
    static const bool isLockFree = []{
        std::atomic<DSPHandle> test{ DSPHandle::null() };
        const bool ok = test.is_lock_free();
        // MSVC では 16バイト by-value atomic の is_lock_free() は lock-pool（spinlock）
        // 実装を正確に反映して false を返す（保身ではない — D152-R2 確定事実）。
        // CAS 意味論（原子的相互排他 + フルバリア）は lock-pool でも保持されるため、
        // MSVC では runtime 値の記録のみ（異常扱いしない）。Clang/GCC x64 では
        // alignas(16) により is_lock_free()==true。see ISRDSPHandle.h:204-218 (ADR-005)。
#if defined(_MSC_VER)
        (void)ok;
#else
        assert(ok && "atomic<DSPHandle> must be lock-free on x64 for ISR Runtime");
#endif
        return ok;
    }();
    (void)isLockFree; // unused in Release

    for (size_t i = 0; i < MAX_DSP_SLOTS; ++i) {
        convo::publishAtomic(registry_[i].generation, 0u, std::memory_order_relaxed);
        registry_[i].instance.store(nullptr, std::memory_order_relaxed);
        convo::publishAtomic(registry_[i].state, DSPState::Reclaimed, std::memory_order_relaxed);
        convo::publishAtomic(registry_[i].pinState, uint64_t{0}, std::memory_order_relaxed);
    }

    // ★ FUTURE-5 (work88): フリーリスト初期化（slot 1..255。slot 0 は null handle 表現のため除外）
    freeSize_ = 0;
    for (uint32_t slot = 1; slot < MAX_DSP_SLOTS; ++slot)
        freeSlots_[freeSize_++] = slot;
}

DSPHandleRuntime::~DSPHandleRuntime() = default;

DSPHandle DSPHandleRuntime::create(void* dspInstance)
{
    if (dspInstance == nullptr)
        return DSPHandle::null();

    // ★ Issue #321: slot 再利用は quarantine cleanup と同じ transaction に入る。
    //   cleanup が runtime を Reclaimed にしてから truth/lane を解放する間に
    //   create が割り込み、旧 generation の quarantine flag が新 slot に残るのを防ぐ。
    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());

    // ★ FUTURE-5 (work88): 線形スキャン → フリーリスト pop（O(1) 確保）
    convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::FreeList, freeListMutex_);

    // ★ F3' (2026-10-25): 1 インスタンス = 1 ハンドル。
    //   重複を許すと retire() が片方しか無効化せず、残ったスロットが解放済みメモリを
    //   Active のまま指す（2026-10-25 のダンプ: slot 251 Active / slot 254 Retired が同一
    //   インスタンス）。スロット数は 256 固定なので走査は NonRT で許容できる。
    for (size_t i = 0; i < MAX_DSP_SLOTS; ++i) {
        const auto& reg = registry_[i];
        if (convo::consumeAtomic(reg.instance, std::memory_order_acquire) != dspInstance)
            continue;
        const auto state = convo::consumeAtomic(reg.state, std::memory_order_acquire);
        if (state == DSPState::Constructing || state == DSPState::Active
            || state == DSPState::CrossfadingIn || state == DSPState::CrossfadingOut) {
            return DSPHandle{ static_cast<uint32_t>(i),
                              convo::consumeAtomic(reg.generation, std::memory_order_acquire) };
        }
        // 破棄が確定した / アクセス禁止のインスタンスは復活させない。
        if (state == DSPState::Retired || state == DSPState::DestroyPending
            || state == DSPState::Quarantined) {
            return DSPHandle::null();
        }
    }

    if (freeSize_ == 0) {
        assert(false && "DSP registry exhausted");
        return DSPHandle::null();
    }
    const uint32_t slot = freeSlots_[--freeSize_];
    auto& reg = registry_[slot];
    const auto gen = convo::consumeAtomic(reg.generation, std::memory_order_acquire) + 1u;
    convo::publishAtomic(reg.instance, dspInstance, std::memory_order_release);
    convo::publishAtomic(reg.generation, gen, std::memory_order_release);
    convo::publishAtomic(reg.state, DSPState::Constructing, std::memory_order_release);
    // ★ F1' (2026-10-25): 受付を開いた状態（closed=0, count=0）で公開する。
    //   Constructing の時点で破棄が来ても closePinsForDestroy が閉じられる。
    convo::publishAtomic(reg.pinState, uint64_t{0}, std::memory_order_release);
    // ★ C-C: 再利用する slot に旧世代の deferred marker が残っていたら破棄する。
    //   この slot は Reclaimed を経て free list に入っているため、旧世代の
    //   rollback 責務は既に消滅している（残すと新世代の mark を CAS が拒否する）。
    //   freeListMutex_ 保持中で、新世代の handle はまだ誰も持たない = 競合しない。
    convo::publishAtomic(deferredRollbackGeneration_[slot], std::uint64_t{0},
                         std::memory_order_release);
    // ★ Issue #321: 同じく旧世代の quarantine deferred marker を掃除する。
    convo::publishAtomic(deferredQuarantineGeneration_[slot], std::uint64_t{0},
                         std::memory_order_release);
    return DSPHandle{ slot, gen };
}

DSPHandlePin DSPHandleRuntime::tryPin(DSPHandle handle) noexcept
{
    // ★ F1' (2026-10-25): RT 可。ロック・動的確保・待機を一切行わない。
    if (handle.isNull() || handle.slot >= MAX_DSP_SLOTS)
        return {};

    auto& reg = registry_[static_cast<size_t>(handle.slot)];

    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire) != handle.generation)
        return {};   // stale handle

    // 「受付が開いていることを確認して pin 数 +1」を 1 回の CAS で行う。
    //   2 ワードに分けると、確認と +1 の間に破棄が入る窓が残る（レビュー指摘 A）。
    uint64_t observed = convo::consumeAtomic(reg.pinState, std::memory_order_acquire);
    for (;;)
    {
        if ((observed & kPinClosedBit) != 0)
            return {};                                  // 破棄が受付を閉じた → 失敗（F1-1/F1-4）
        const uint64_t next = observed + 1;             // 下位 63bit のカウンタ
        if (convo::compareExchangeAtomic(reg.pinState, observed, next,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire))
            break;
        // observed は失敗時に最新値へ更新される
    }

    // ★ P0-7 残存課題 (C-A): generation 確認と pinState CAS は別操作である。
    //   generation 確認後に slot が再利用され、旧 handle の CAS が新世代の
    //   pinState に成功する interleaving があり得る。
    //     T1: gen==G を確認
    //     T2: reclaim が slot を Reclaimed にし free list へ返す
    //     T3: create が同じ slot を gen=G+1 で割り当てる
    //     T4: T1 の CAS が新世代の pinState に成功（古い handle が新 DSP を pin）
    //   CAS 成功後に generation を再確認し、変わっていれば pin を返して失敗する。
    //   reclaim 側は「pin 受付を閉じる → pin 数 0 を待つ」ので、この再確認で
    //   「旧世代の pin が新世代のカウンタを増やしたまま残る」経路を閉じる。
    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire) != handle.generation)
    {
        releasePinSlot(handle.slot);
        return {};   // CAS と再確認の間に世代が変わった
    }

    void* instance = convo::consumeAtomic(reg.instance, std::memory_order_acquire);
    if (instance == nullptr)
    {
        // F2' の無効化後（instance が既に消えている）。pin を返して失敗側へ倒す。
        releasePinSlot(handle.slot);
        return {};
    }

    return DSPHandlePin(this, handle.slot, instance);
}

void DSPHandlePin::release() noexcept
{
    if (owner_ == nullptr)
        return;
    owner_->releasePinSlot(slot_);
    owner_ = nullptr;
    instance_ = nullptr;
    slot_ = 0;
}

bool DSPHandleRuntime::closePinsForDestroy(uint32_t slot, uint64_t expectedGeneration) noexcept
{
    if (slot == 0 || slot >= MAX_DSP_SLOTS || expectedGeneration == 0)
        return false;
    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());
    auto& reg = registry_[slot];
    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire) != expectedGeneration)
        return false;

    // 受付を閉じる（カウンタは保持したまま bit63 を立てる）。
    //   既に閉じていれば false（二重閉鎖は無害だが、呼び出し側に事実を返す）。
    uint64_t observed = convo::consumeAtomic(reg.pinState, std::memory_order_acquire);
    for (;;)
    {
        if ((observed & kPinClosedBit) != 0)
            return false;
        const uint64_t next = observed | kPinClosedBit;
        if (convo::compareExchangeAtomic(reg.pinState, observed, next,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire))
            return true;
    }
}

uint32_t DSPHandleRuntime::pinnedCount(uint32_t slot) const noexcept
{
    if (slot >= MAX_DSP_SLOTS)
        return 0;
    const uint64_t v = convo::consumeAtomic(registry_[slot].pinState, std::memory_order_acquire);
    return static_cast<uint32_t>(v & kPinCountMask);
}

void DSPHandleRuntime::releasePinSlot(uint32_t slot) noexcept
{
    if (slot >= MAX_DSP_SLOTS)
        return;
    auto& reg = registry_[slot];
    // 受付ビットは保持したままカウンタだけ -1（待機しない）。
    uint64_t observed = convo::consumeAtomic(reg.pinState, std::memory_order_acquire);
    for (;;)
    {
        const uint64_t count = observed & kPinCountMask;
        if (count == 0)
            return;                                     // 不整合（二重解除）は無視して安全側
        const uint64_t next = (observed & kPinClosedBit) | (count - 1);
        if (convo::compareExchangeAtomic(reg.pinState, observed, next,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire))
            return;
    }
}

ResolvedDSP DSPHandleRuntime::resolve(DSPHandle handle) const noexcept
{
    if (handle.isNull() || handle.slot >= MAX_DSP_SLOTS) {
        return { nullptr, false, false };
    }

    const auto& reg = registry_[handle.slot];
    const auto currentGen = convo::consumeAtomic(reg.generation, std::memory_order_acquire);
    if (currentGen != handle.generation) {
        return { nullptr, false, true };
    }

    const auto state = convo::consumeAtomic(reg.state, std::memory_order_acquire);
    // V-11 candidate fix: a Retired (or DestroyPending) DSP must not resolve to a live pointer.
    //   Previously these states fell through and returned reg.instance, so callers such as
    //   AudioEngine::makeRuntimeGraphState could dereference an EQProcessor whose
    //   agc*CoeffTable storage had already been released (ScopedAlignedPtr<double>::get() AV).
    //   Treating them as non-resolvable makes the defect fail closed (nullptr); every
    //   caller already null-checks (makeRuntimeGraphState guards on `current != nullptr`,
    //   and the audio thread guards on the table pointers).
    if (state == DSPState::Reclaimed || state == DSPState::Quarantined
        || state == DSPState::Retired || state == DSPState::DestroyPending) {
        return { nullptr, false, true };   // isStale=true so callers can distinguish
    }

    // ★ F1'-prep (2026-10-25): state を読んでから instance を読む。両方とも acquire だが、
    //   「state を読んだ直後に destroy が走る」窓は依然として残る（HL-5）。
    //   ここで instance が null なら（F2' の無効化後）必ず失敗側へ倒す。
    auto* instance = convo::consumeAtomic(reg.instance, std::memory_order_acquire);
    if (instance == nullptr) {
        return { nullptr, false, true };
    }

    return { instance, true, false };
}

void DSPHandleRuntime::beginCrossfade(DSPHandle from, DSPHandle to, CrossfadeId id)
{
    assert(!from.isNull() && !to.isNull());
    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());

    auto& fromReg = registry_[from.slot];
    auto& toReg = registry_[to.slot];
    if (from.slot == 0 || to.slot == 0
        || from.slot >= MAX_DSP_SLOTS || to.slot >= MAX_DSP_SLOTS
        || convo::consumeAtomic(fromReg.generation, std::memory_order_acquire) != from.generation
        || convo::consumeAtomic(toReg.generation, std::memory_order_acquire) != to.generation)
        return;
    const auto fromState = convo::consumeAtomic(fromReg.state, std::memory_order_acquire);
    const auto toState = convo::consumeAtomic(toReg.state, std::memory_order_acquire);
    if (!isQuarantineAllowedState(fromState) || !isQuarantineAllowedState(toState))
        return;

    convo::publishAtomic(fromReg.state, DSPState::CrossfadingOut, std::memory_order_release);
    convo::publishAtomic(toReg.state, DSPState::CrossfadingIn, std::memory_order_release);

    // ★ 監査指摘 (work88): push_back と Timer 側の endCrossfade/isSlotInCrossfade 走査の競合を防ぐ
    convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::CrossfadeRecords, crossfadeRecordsMutex_);
    crossfadeRecords_.push_back(CrossfadeRecord{ id, from, to, 0u, true });
    convo::publishAtomic(fadingRuntimeDSPHandle_, from, std::memory_order_release);
}

void DSPHandleRuntime::activate(DSPHandle handle)
{
    if (!isAllocatedHandle(handle) || handle.slot >= MAX_DSP_SLOTS) {
        return;
    }

    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());
    auto& reg = registry_[handle.slot];
    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire) != handle.generation)
        return;
    const auto state = convo::consumeAtomic(reg.state, std::memory_order_acquire);
    if (!isQuarantineAllowedState(state))
        return;   // Quarantined / DestroyPending / Reclaimed を復活させない

    convo::publishAtomic(reg.state, DSPState::Active, std::memory_order_release);
    convo::publishAtomic(activeRuntimeDSPHandle_, handle, std::memory_order_release);
    // ★ STG-11-D18 (F-A): in-flight fade の fading handle を消さない。
    //   従来の無条件 null は、重ね合わせ publish 時に先行 fade の retire 経路
    //   （B-1/:1310 の observe）を消滅させ、fading DSPCore を orphan 化した。
    //   通常 path では既に null のため無変更と等価。fading handle の終端は
    //   endCrossfade（ガード付き）が担う。
}

void DSPHandleRuntime::endCrossfade(CrossfadeId id)
{
    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());
    // ★ 監査指摘 (work88): beginCrossfade（CoordinatorLoop）との並行アクセスを防ぐため lock。
    convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::CrossfadeRecords, crossfadeRecordsMutex_);
    for (auto& record : crossfadeRecords_) {
        if (record.id != id || !record.active) {
            continue;
        }

        record.active = false;
        // ★ STG-11-D18 (F-C): stale 書き込みのガード。
        //   fromHandle → Retired は CrossfadingOut / Retired のときのみ。
        //   quarantine など他所有権の状態は上書きしない。
        if (record.fromHandle.slot != 0 && record.fromHandle.slot < MAX_DSP_SLOTS) {
            auto& fromReg = registry_[record.fromHandle.slot];
            const auto fromState = convo::consumeAtomic(fromReg.state, std::memory_order_acquire);
            if (fromState == DSPState::CrossfadingOut || fromState == DSPState::Retired) {
                convo::publishAtomic(fromReg.state, DSPState::Retired, std::memory_order_release);
            }
        }
        //   toHandle → Active は現在 CrossfadingIn の場合のみ。既に Retired
        //   （重ね合わせで即時 retire 済み）の DSP を Active に復活させない。
        if (record.toHandle.slot != 0 && record.toHandle.slot < MAX_DSP_SLOTS) {
            auto& toReg = registry_[record.toHandle.slot];
            if (convo::consumeAtomic(toReg.state, std::memory_order_acquire)
                == DSPState::CrossfadingIn) {
                convo::publishAtomic(toReg.state, DSPState::Active, std::memory_order_release);
            }
        }
        //   activeHandle は from/to のいずれかに一致する場合のみ toHandle へ。
        //   より新しい publish が既に進めている場合は上書きしない（stale 防止）。
        {
            const auto currentActive = convo::consumeAtomic(activeRuntimeDSPHandle_, std::memory_order_acquire);
            if (currentActive == record.fromHandle || currentActive == record.toHandle) {
                convo::publishAtomic(activeRuntimeDSPHandle_, record.toHandle, std::memory_order_release);
            }
        }
        //   fading-handle null は現在 ==fromHandle か既に null の場合のみ。
        //   より新しい fade の handle を消さない。
        {
            const auto currentFading = convo::consumeAtomic(fadingRuntimeDSPHandle_, std::memory_order_acquire);
            if (currentFading == record.fromHandle || currentFading.isNull()) {
                convo::publishAtomic(fadingRuntimeDSPHandle_, DSPHandle::null(), std::memory_order_release);
            }
        }
        break;
    }
}

void DSPHandleRuntime::retire(DSPHandle handle)
{
    if (!isAllocatedHandle(handle) || handle.slot >= MAX_DSP_SLOTS)
        return;

    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());
    auto& reg = registry_[handle.slot];
    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire) != handle.generation)
        return;

    // ★ Issue #321: Quarantined / DestroyPending / Reclaimed を Retired に
    //   上書きしない（quarantine の所有権を retire/reclaim が壊さない）。
    auto expected = convo::consumeAtomic(reg.state, std::memory_order_acquire);
    for (;;) {
        if (!isQuarantineAllowedState(expected) || expected == DSPState::Retired)
            return;
        if (convo::compareExchangeAtomic(reg.state, expected, DSPState::Retired,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire))
            return;
    }
}

void DSPHandleRuntime::reclaim(DSPHandle handle)
{
    if (!isAllocatedHandle(handle) || handle.slot >= MAX_DSP_SLOTS)
        return;

    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());
    convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::FreeList, freeListMutex_);
    auto& reg = registry_[handle.slot];
    // ★ 監査指摘 (work88): stale handle 検出（generation 不一致なら slot は別世代で再利用中 —
    //   誤って新規 DSP の slot を Reclaimed 化しない）。FUTURE-5 generation タグの完全化。
    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire) != handle.generation)
        return;
    // ★ Issue #321: Reclaimed（二重 reclaim）だけでなく、Quarantined / DestroyPending も
    //   他所有権の状態として拒否する。特に Quarantined を Reclaimed に上書きして
    //   slot を free list へ返すと ownership が壊れる。
    const auto observedState = convo::consumeAtomic(reg.state, std::memory_order_acquire);
    if (observedState == DSPState::Reclaimed
        || observedState == DSPState::DestroyPending
        || observedState == DSPState::Quarantined)
        return;

    // ★ F1'-c (2026-10-25) audit finding F: reclaim() must HONOUR outstanding pins.
    //   Before this fix, reclaim() cleared `instance` and recycled the slot even while a
    //   DSPHandlePin was held, so the destroy path could then find no matching slot and
    //   free the allocation immediately -> the pin holder was left dangling. The
    //   production retire path (DSPLifetimeManager::retire -> requestReclaimHandle ->
    //   reclaim) hit exactly that, which is why the production-path test observed
    //   "did not defer while pinned".
    //
    //   Fix: close the pin gate; if any lease is still alive, leave the slot intact
    //   (instance kept) and let invalidateForDestroy() do the pin-drain + clear later.
    (void)closePinsForDestroy(handle.slot, handle.generation);
    if (pinnedCount(handle.slot) != 0)
        return;   // 所有権はスロットに残す（destroy 経路が pin 消滅後に処理する）

    // ★ P0-6 (C-B): DestroyPending は「他の終端処理が所有している」状態であり、
    //   この関数は触ってはいけない。触ると同じ slot を 2 回 free list へ push する。
    //   transaction mutex 下なので再確認は安定だが、契約として明示する。
    const auto stateBeforeDestroy = convo::consumeAtomic(reg.state, std::memory_order_acquire);
    if (stateBeforeDestroy == DSPState::DestroyPending
        || stateBeforeDestroy == DSPState::Quarantined
        || stateBeforeDestroy == DSPState::Reclaimed)
        return;

    // ★ F2' (2026-10-25): 状態を先に無効化し、その後に instance を消す。
    //   逆順（instance=nullptr → state=Reclaimed）だと、resolve() が state を読んだ直後に
    //   古い state（Active/Retired）を見たまま instance を読む窓が広がる。state を先に
    //   DestroyPending にすることで、resolve() は少なくとも「解決不能」へ倒れる。
    convo::publishAtomic(reg.state, DSPState::DestroyPending, std::memory_order_release);
    convo::publishAtomic(reg.instance, nullptr, std::memory_order_release);
    convo::publishAtomic(reg.state, DSPState::Reclaimed, std::memory_order_release);
    // ★ C-C-3: この世代を終端したので deferred marker も世代一致で解除する。
    clearRollbackDeferred(handle.slot, handle.generation);
    clearQuarantineDeferred(handle.slot, handle.generation);
    // ★ FUTURE-5 (work88): Reclaimed 済み slot をフリーリストへ戻す（O(1) 再利用）
    pushFreeSlotLocked(handle.slot);
}

// ★ F2' (2026-10-25): DSPCore のメモリ解放より前に呼ばれる。
//   「解放済みメモリを指したまま Active/Retired で残るスロット」を構造的に除去する。
//   ダンプ実測: slot 251 が Active のまま instance=解放済みの 4.84MB ブロックを指し、
//   publisher が DSPCore::runtimeUuid (+0x49E408) を読んで 0xC0000005。
//
// ★ F1' (2026-10-25): pin の受付を閉じ、**既存 pin が消えるまで instance を消さない**。
//   `waitForPinsToDrain` は NonRT（破棄は NonRT）で待つ。タイムアウトしても
//   解放を強行しない — その場合は false を返し、呼び出し側が延期する
//   （設計資料 §2.2。ここで強行すると HL-5 そのものになる）。
bool DSPHandleRuntime::invalidateForDestroy(void* dspInstance, int timeoutMs) noexcept
{
    if (dspInstance == nullptr)
        return true;   // 何も無い = 解放してよい

    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());

    // 1) 受付を閉じる（この時点で新しい pin は必ず失敗する）。
    //    スロットごとに generation を控えてから閉じる。
    using Target = PinDrainTarget;
    std::array<Target, MAX_DSP_SLOTS> targets{};
    size_t targetCount = 0;
    {
        convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::FreeList, freeListMutex_);
        for (size_t i = 0; i < MAX_DSP_SLOTS; ++i)
        {
            auto& reg = registry_[i];
            if (convo::consumeAtomic(reg.instance, std::memory_order_acquire) != dspInstance)
                continue;
            if (convo::consumeAtomic(reg.state, std::memory_order_acquire) == DSPState::Reclaimed)
                continue;
            targets[targetCount++] = Target{ static_cast<uint32_t>(i),
                                             convo::consumeAtomic(reg.generation,
                                                                  std::memory_order_acquire) };
        }
    }
    for (size_t k = 0; k < targetCount; ++k)
        (void)closePinsForDestroy(targets[k].slot, targets[k].generation);

    // 2) 既存 pin の消滅を待つ（受付は閉じているので増えない）。
    //    タイムアウトしたら **解放しない**。
    if (!waitForPinsToDrain(targets.data(), targetCount, timeoutMs))
        return false;

    // 3) instance を消す（ここに来た時点で pin 保持者はいない）。
    {
        convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::FreeList, freeListMutex_);
        for (size_t k = 0; k < targetCount; ++k)
        {
            auto& reg = registry_[targets[k].slot];
            if (convo::consumeAtomic(reg.instance, std::memory_order_acquire) != dspInstance)
                continue;
            // ★ P0-6 (C-B): Reclaimed と DestroyPending は「他者が終端済み / 終端中」。
            //   DestroyPending を除外しないと、destroyQuarantineSlot と 2 重に push する。
            const auto state = convo::consumeAtomic(reg.state, std::memory_order_acquire);
            if (state == DSPState::Reclaimed || state == DSPState::DestroyPending)
                continue;

            convo::publishAtomic(reg.state, DSPState::DestroyPending, std::memory_order_release);
            convo::publishAtomic(reg.instance, nullptr, std::memory_order_release);
            convo::publishAtomic(reg.state, DSPState::Reclaimed, std::memory_order_release);
            clearRollbackDeferred(targets[k].slot, targets[k].generation);
            clearQuarantineDeferred(targets[k].slot, targets[k].generation);

            pushFreeSlotLocked(targets[k].slot);
        }
    }
    return true;
}

// ★ R-51 (2026-10-30): slot を直接指定する破棄無効化。
//   instance を経由しないため、台帳（AudioEngine::runtimeDSPHandleMap_）や
//   registry_[i].instance の可視性に依存しない。pin が残っていれば false（= defer）。
bool DSPHandleRuntime::invalidateForDestroyBySlot(uint32_t slot, uint64_t generation,
                                                 int timeoutMs) noexcept
{
    if (slot >= MAX_DSP_SLOTS)
        return true;   // 未登録相当（解放してよい）

    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());

    // 1) 受付を閉じる（generation 不一致なら no-op）。
    (void)closePinsForDestroy(slot, generation);

    // 2) 既存 pin の消滅を待つ。タイムアウトは「破棄しない」。
    PinDrainTarget target{ slot, generation };
    const bool drained = waitForPinsToDrain(&target, 1, timeoutMs);
    if (!drained)
        return false;

    // 3) 破棄を確定（別世代に再利用されていたら触らない）。
    convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::FreeList, freeListMutex_);
    auto& reg = registry_[slot];
    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire) != generation)
        return true;
    // ★ P0-6 (C-B): DestroyPending は他者が終端中。Reclaimed と同じく何もしない。
    const auto state = convo::consumeAtomic(reg.state, std::memory_order_acquire);
    if (state == DSPState::Reclaimed || state == DSPState::DestroyPending)
        return true;

    convo::publishAtomic(reg.state, DSPState::DestroyPending, std::memory_order_release);
    convo::publishAtomic(reg.instance, nullptr, std::memory_order_release);
    convo::publishAtomic(reg.state, DSPState::Reclaimed, std::memory_order_release);
    clearRollbackDeferred(slot, generation);
    clearQuarantineDeferred(slot, generation);

    pushFreeSlotLocked(slot);
    return true;
}

bool DSPHandleRuntime::waitForPinsToDrain(const void* targets, size_t targetCount,
                                          int timeoutMs) noexcept
{
    if (targetCount == 0)
        return true;

    const auto* t = static_cast<const PinDrainTarget*>(targets);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    for (;;)
    {
        bool allZero = true;
        for (size_t k = 0; k < targetCount; ++k)
        {
            if (pinnedCount(t[k].slot) != 0)
            {
                allZero = false;
                break;
            }
        }
        if (allZero)
            return true;
        if (std::chrono::steady_clock::now() >= deadline)
            return false;   // ★ 解放を強行しない（呼び出し側が延期する）
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

DSPQuarantineOutcome DSPHandleRuntime::validateQuarantine(DSPHandle handle) const noexcept
{
    if (!isAllocatedHandle(handle) || handle.slot >= MAX_DSP_SLOTS)
        return DSPQuarantineOutcome::Rejected;

    const auto& reg = registry_[handle.slot];
    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire) != handle.generation)
        return DSPQuarantineOutcome::Rejected;
    if (handle.generation == 0)
        return DSPQuarantineOutcome::Rejected;

    const auto state = convo::consumeAtomic(reg.state, std::memory_order_acquire);
    if (state == DSPState::Quarantined)
        return DSPQuarantineOutcome::AlreadyQuarantined;
    if (!isQuarantineAllowedState(state))
        return DSPQuarantineOutcome::Rejected;   // Reclaimed / DestroyPending
    return DSPQuarantineOutcome::Applied;
}

DSPState DSPHandleRuntime::slotStateOf(DSPHandle handle) const noexcept
{
    if (!isAllocatedHandle(handle) || handle.slot >= MAX_DSP_SLOTS)
        return DSPState::Reclaimed;
    const auto& reg = registry_[handle.slot];
    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire) != handle.generation)
        return DSPState::Reclaimed;
    return convo::consumeAtomic(reg.state, std::memory_order_acquire);
}

bool DSPHandleRuntime::rollbackQuarantine(DSPHandle handle, DSPState previousState) noexcept
{
    if (!isAllocatedHandle(handle) || handle.slot >= MAX_DSP_SLOTS
        || previousState == DSPState::Quarantined
        || !isQuarantineAllowedState(previousState))
        return false;
    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());
    auto& reg = registry_[handle.slot];
    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire) != handle.generation)
        return false;
    auto expected = DSPState::Quarantined;
    return convo::compareExchangeAtomic(reg.state, expected, previousState,
                                        std::memory_order_acq_rel,
                                        std::memory_order_acquire);
}

DSPQuarantineOutcome DSPHandleRuntime::tryQuarantine(DSPHandle handle) noexcept
{
    if (!isAllocatedHandle(handle) || handle.slot >= MAX_DSP_SLOTS)
        return DSPQuarantineOutcome::Rejected;

    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());
    auto& reg = registry_[handle.slot];
    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire) != handle.generation)
        return DSPQuarantineOutcome::Rejected;
    if (handle.generation == 0)
        return DSPQuarantineOutcome::Rejected;

    auto expected = convo::consumeAtomic(reg.state, std::memory_order_acquire);
    for (;;) {
        if (expected == DSPState::Quarantined)
            return DSPQuarantineOutcome::AlreadyQuarantined;
        if (!isQuarantineAllowedState(expected))
            return DSPQuarantineOutcome::Rejected;
        if (convo::compareExchangeAtomic(reg.state, expected, DSPState::Quarantined,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire))
            return DSPQuarantineOutcome::Applied;
        // CAS 失敗時は observed 更新済み。transaction mutex 下で他変更系も
        // 同じ mutex を取るため通常は競合しないが、再確認して契約を保つ。
    }
}

void DSPHandleRuntime::quarantine(DSPHandle handle)
{
    (void)tryQuarantine(handle);
}

bool DSPHandleRuntime::quarantineSlot(uint32_t slot, uint64_t expectedGeneration) noexcept
{
    return tryQuarantine(DSPHandle{ slot, expectedGeneration })
        == DSPQuarantineOutcome::Applied;
}

bool DSPHandleRuntime::rollbackRegistration(DSPHandle handle) noexcept
{
    if (!isAllocatedHandle(handle) || handle.slot >= MAX_DSP_SLOTS) return false;
    // ★ Issue #321: rollback の最終遷移は 3 系統 quarantine / 他終端経路と直列化する。
    //   関数全体を transaction mutex で包むと、既存 C-C テストが決定論的に作る
    //   interleaving（observer 停止中の invalidate）を妨げるため、observer と pin drain
    //   は transaction 外に置き、最終遷移の直前だけ transaction mutex を取得する。
    auto& reg = registry_[handle.slot];

    // ★ P0-7 残存課題 (C-C): rollback を他の終端処理と同じ所有権契約に統一する。
    //   旧実装は Constructing→Reclaimed の CAS 後に free list へ push していただけで、
    //   (a) generation 一致、(b) pin 受付の閉鎖、(c) 既存 pin の drain、
    //   (d) instance の null 化、(e) slot 再利用との排他 が無かった。
    //   そのため rollback 中に tryPin が成立し、解放後も pin が残る／
    //   世代の違う pin がカウンタを共有する経路があった。

    // 1) generation 一致確認（stale handle の rollback は何もしない）。
    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire) != handle.generation)
        return false;

    // 2) 受付を閉じる（以後の tryPin は必ず失敗する）。
    (void) closePinsForDestroy(handle.slot, handle.generation);

    // 3) 既存 pin の drain。RT で待たない — rollback は NonRT だが、
    //    RT スレッドが pin を保持したままなら即時終端せず deferred に回す。
    //    ここでは短いタイムアウトで観測し、残っていれば所有権をスロットに残す。
    if (pinnedCount(handle.slot) != 0)
    {
        // 受付は閉じたまま。slot は Constructing のまま保持し、deferred マークを付ける。
        //   retryDeferredRollbackDestroy が pin 消滅後に終端する。
        //   ★ C-C: marker には **この世代** を記録する。retry は世代一致時だけ作用する。
        //
        // ★ C-C-6: pin 確認と mark の間は freeListMutex_ を保持していない。その間に
        //   pin が解放され、別経路が slot を終端して同じ slot が G+1 で再利用されると、
        //   ここで書く G の marker は「既に終端済みの世代」の residue になる。
        //   retry 側の世代比較（C-C-2）が G+1 への誤作用を防ぎ、C-C-6 の解除が residue を
        //   掃除する。テスト用観測点はその interleaving を決定論的に作るために置く。
        if (rollbackDeferredMarkObserver_ != nullptr)
            rollbackDeferredMarkObserver_(handle.slot, handle.generation,
                                          rollbackDeferredMarkObserverContext_);
        markRollbackDeferred(handle.slot, handle.generation);
        return false;
    }

    // 4) transaction mutex 取得 → 5) freeListMutex_ 取得 →
    //    6) generation/state/pin の再確認 → 7) instance null → 8) Reclaimed →
    //    9) free list push。
    //   ★ Issue #321: lock order は transaction -> freeListMutex_。
    //   最終遷移を transaction の内側に置くことで、3 系統 quarantine や
    //   invalidate/reclaim が「state==Constructing を確認した後・更新前」に
    //   割り込み、runtime=Reclaimed と truth/lane=Quarantined が併存するのを防ぐ。
    {
        std::lock_guard<std::recursive_mutex> transaction(
            convo::isr::dspQuarantineTransactionMutex());
        convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::FreeList, freeListMutex_);

        if (convo::consumeAtomic(reg.generation, std::memory_order_acquire) != handle.generation)
            return false;   // mutex 待ちの間に slot が再利用された

        // Constructing のままであること（他者が Active/Retired/Quarantined へ進めていたら rollback しない）。
        if (convo::consumeAtomic(reg.state, std::memory_order_acquire) != DSPState::Constructing)
            return false;

        // pin が残っていないことを mutex 内で再確認する（閉鎖後なので増えないが、
        // close 前に成立した pin が drain 後に解放された可能性を観測する）。
        if (pinnedCount(handle.slot) != 0)
        {
            // ★ C-C-6: ここは freeListMutex_ 保持中である。slot の再利用（create）は
            //   同じ mutex を必要とするため、この mark と再利用は競合しない
            //   （観測点を置かないのはそのため。置いても deadlock の危険だけが増す）。
            markRollbackDeferred(handle.slot, handle.generation);
            return false;
        }

        // ★ Issue #321: 最終遷移直前の観測点（両 mutex 保持中。製品経路は nullptr）。
        if (rollbackFinalMutationObserver_ != nullptr)
            rollbackFinalMutationObserver_(handle.slot, handle.generation,
                                           rollbackFinalMutationObserverContext_);

        convo::publishAtomic(reg.instance, nullptr, std::memory_order_release);
        convo::publishAtomic(reg.state, DSPState::Reclaimed, std::memory_order_release);
        pushFreeSlotLocked(handle.slot);
    }

    // 終端できたので deferred マークを外す（同じ世代のときだけ）。
    clearRollbackDeferred(handle.slot, handle.generation);
    return true;
}

// ★ A-1.5: slot が crossfade に関与しているか確認
bool DSPHandleRuntime::isSlotInCrossfade(uint32_t slot) const noexcept
{
    // ★ 監査指摘 (work88): beginCrossfade との並行アクセスを防ぐため lock。
    convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::CrossfadeRecords, crossfadeRecordsMutex_);
    for (const auto& record : crossfadeRecords_) {
        if (record.active &&
            (record.fromHandle.slot == slot || record.toHandle.slot == slot))
            return true;
    }
    return false;
}

bool DSPHandleRuntime::isHandleInCrossfade(DSPHandle handle) const noexcept
{
    if (!isAllocatedHandle(handle) || handle.slot >= MAX_DSP_SLOTS)
        return false;
    convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::CrossfadeRecords, crossfadeRecordsMutex_);
    for (const auto& record : crossfadeRecords_) {
        if (record.active
            && (record.fromHandle == handle || record.toHandle == handle))
            return true;
    }
    return false;
}

// ★ A-1.4 / Issue #321: shutdown・cleanup 専用解放（2段階: DestroyPending → Reclaimed）。
//   expectedGeneration は必須。0 や不一致、未割当、Reclaimed/DestroyPending は
//   state も free list も変更せず false を返す。
bool DSPHandleRuntime::destroyQuarantineSlot(
    uint32_t slot, uint64_t expectedGeneration) noexcept
{
    if (slot == 0 || slot >= MAX_DSP_SLOTS || expectedGeneration == 0)
        return false;

    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());

    auto& reg = registry_[slot];
    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire)
        != expectedGeneration)
        return false;

    // ★ A2 (2026-11-01): 観測が Quarantined でなければ「他者が先に遷移させた正常系」として false。
    //   旧実装は CAS の前の観測値で assert していたため、正当な競合でも誤検出していた。
    //   assert は削除せず、CAS の結果に対する不変条件として下へ移す。
    const auto observed = convo::consumeAtomic(
        reg.state, std::memory_order_acquire);
    if (observed != DSPState::Quarantined)
        return false;

    // Phase 1: state check - not active / fading / crossfading
    //   ★ Issue #321: slot だけでなく generation も一致する場合だけ「現役の参照」とみなす。
    //   同じ slot の旧世代が active/fading に残っていても、現世代の quarantine cleanup を
    //   不当にブロックしない。
    const auto activeHandle = convo::consumeAtomic(activeRuntimeDSPHandle_,
                                                   std::memory_order_acquire);
    const auto fadingHandle = convo::consumeAtomic(fadingRuntimeDSPHandle_,
                                                   std::memory_order_acquire);
    const bool activeHandleMatch =
        activeHandle.slot == slot && activeHandle.generation == expectedGeneration;
    const bool fadingHandleMatch =
        fadingHandle.slot == slot && fadingHandle.generation == expectedGeneration;
    const bool inCrossfade = isHandleInCrossfade({ slot, expectedGeneration });

    if (activeHandleMatch || fadingHandleMatch || inCrossfade)
        return false;

    // F-2 (2026-10-25): pin gate.
    //   A DSPHandlePin keeps `instance_` and releases it by SLOT INDEX only
    //   (DSPHandlePin::release -> releasePinSlot(slot), which has no generation check).
    //   Recycling this slot while a pin is alive would let the old pin decrement the pin
    //   counter of the NEXT generation allocated in the same slot, silently removing that
    //   DSP's protection and freeing it while pinned. So: close the gate, and while any pin
    //   is still alive change NOTHING (state stays Quarantined, instance and slot retained).
    //   The engine retries from its reclaim tick / shutdown drain once the pins drain.
    if (convo::consumeAtomic(reg.generation, std::memory_order_acquire)
        != expectedGeneration)
        return false;
    (void)closePinsForDestroy(slot, expectedGeneration);
    if (pinnedCount(slot) != 0)
    {
        // ★ A3-a: どのスロットが deferred かを記録する（グローバル +1 をやめる）。
        markQuarantineDeferred(slot, expectedGeneration);
        return false;   // deferred: state/instance/slot は変更しない
    }

    // ★ A2 (2026-11-01): CAS が Quarantined -> DestroyPending の唯一の遷移所有者。
    auto expected = observed;
    while (!convo::compareExchangeAtomic(reg.state,
                                         expected, DSPState::DestroyPending,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire))
    {
        // 他者が先に遷移させた（正常）。自分は何も遷移させていない。
        if (expected != DSPState::Quarantined)
            return false;

        // CAS 失敗にもかかわらず expected が Quarantined のまま = 状態が Quarantined へ
        // 逆行した（真の異常）。旧実装では検出できなかったケース。
        assert(!"DSPState regressed to Quarantined without a transition owner");
        return false;
    }
    assert(expected == DSPState::Quarantined);   // CAS 成功時の不変条件

    // ★ Issue #321: DestroyPending 中の拒否契約を決定論的に検証するテスト観測点。
    if (quarantineDestroyPendingObserver_ != nullptr)
        quarantineDestroyPendingObserver_(slot, expectedGeneration,
                                          quarantineDestroyPendingObserverContext_);

    // ★ P0-6 (C-B): Phase 2（instance=null → Reclaimed → free list push）を
    //   freeListMutex の保護下で一体化する。
    {
        convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::FreeList, freeListMutex_);
        if (convo::consumeAtomic(reg.generation, std::memory_order_acquire)
            != expectedGeneration)
            return false;
        if (convo::consumeAtomic(reg.state, std::memory_order_acquire)
            != DSPState::DestroyPending)
        {
            clearQuarantineDeferred(slot, expectedGeneration);
            return false;
        }
        convo::publishAtomic(reg.instance, nullptr, std::memory_order_release);
        convo::publishAtomic(reg.state, DSPState::Reclaimed,
                             std::memory_order_release);
        // ★ C-C-3: この slot を終端したので、rollback deferred marker も
        //   **現在の世代と一致するときだけ** 解除する。
        clearRollbackDeferred(slot, expectedGeneration);
        pushFreeSlotLocked(slot);
    }

    // ★ A3-a: 回収できたので deferred マークを外す（世代一致 CAS）。
    clearQuarantineDeferred(slot, expectedGeneration);
    return true;
}

// F-2 (2026-10-25): retry quarantine-slot destruction after the pins drain.
//   Owner: the slot (kept in state Quarantined) / Retry subject: the engine's reclaim tick
//   (AudioEngine::tryReclaimResources) and the shutdown cleanup.
std::size_t DSPHandleRuntime::retryDeferredQuarantineDestroy() noexcept
{
    // ★ Issue #321: ここで transaction mutex を長時間保持しない。
    //   retry は slot ごとに destroyQuarantineSlot() の transaction を使い、
    //   marker の世代一致 CAS と状態 CAS で整合性を保つ。テスト用 observer が
    //   retry 中に停止しても、別経路の destroy を妨げない。
    //   （3 系統を一括回収する AudioEngine 側の helper は外側で transaction を保持する。）
    // ★ A3-a: マークされたスロットだけを対象にする。
    //   commit 経路が今まさに処理中のスロットへ横から触ることを避ける。
    if (deferredCount() == 0)
        return 0;

    std::size_t destroyed = 0;

    for (uint32_t slot = 1; slot < MAX_DSP_SLOTS; ++slot)
    {
        const uint64_t deferredGeneration =
            convo::consumeAtomic(deferredQuarantineGeneration_[slot],
                                 std::memory_order_acquire);
        if (deferredGeneration == 0)
            continue;

        auto& reg = registry_[slot];
        if (convo::consumeAtomic(reg.generation, std::memory_order_acquire)
                != deferredGeneration
            || convo::consumeAtomic(reg.state, std::memory_order_acquire)
                != DSPState::Quarantined
            || convo::consumeAtomic(reg.instance, std::memory_order_acquire) == nullptr)
        {
            clearQuarantineDeferred(slot, deferredGeneration);   // 他者終端 / 世代不一致
            continue;
        }

        if (destroyQuarantineSlot(slot, deferredGeneration))
        {
            ++destroyed;                     // 成功時は destroyQuarantineSlot が mark を外す
            continue;
        }

        // pin 残留 / active / crossfade 中は mark を保持して次回へ。
        // 世代不一致の marker は上のチェックで既に解除済み。
    }

    return destroyed;
}

std::uint32_t DSPHandleRuntime::deferredQuarantineDestroyCount() const noexcept
{
    // ★ Issue #321: 保留中のスロット数（generation marker が非 0 の数）。
    return deferredCount();
}

void DSPHandleRuntime::markQuarantineDeferred(std::uint32_t slot, std::uint64_t generation) noexcept
{
    if (slot == 0 || slot >= MAX_DSP_SLOTS || generation == 0)
        return;
    uint64_t expected = 0;
    (void)convo::compareExchangeAtomic(deferredQuarantineGeneration_[slot],
                                       expected, generation,
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire);
}

// ★ P0-7 残存課題 (C-C) / generation 競合是正:
//   marker は slot ごとに「deferred 対象 generation」を 1 ワードで保持する。
//
//   mark:  0（未設定）からの CAS だけを成功させる。同じ slot に既に別世代の
//          deferred がある場合は上書きしない（古い世代の終端責務を消さない）。
//   clear: 期待 generation と一致するときだけ 0 に戻す CAS。古い retry が
//          新世代の marker を消すことは構造的に起きない。
//   is/generation: acquire load。marker と generation の対応は単一ワード読みで
//          原子的に観測できる（別 atomic の generation を読み直す必要がない）。
void DSPHandleRuntime::markRollbackDeferred(std::uint32_t slot, std::uint64_t generation) noexcept
{
    if (slot >= MAX_DSP_SLOTS || generation == 0)
        return;
    uint64_t expected = 0;
    (void)convo::compareExchangeAtomic(deferredRollbackGeneration_[slot],
                                       expected, generation,
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire);
}

void DSPHandleRuntime::clearRollbackDeferred(std::uint32_t slot, std::uint64_t generation) noexcept
{
    if (slot >= MAX_DSP_SLOTS || generation == 0)
        return;
    uint64_t expected = generation;
    (void)convo::compareExchangeAtomic(deferredRollbackGeneration_[slot],
                                       expected, std::uint64_t{0},
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire);
}

bool DSPHandleRuntime::isRollbackDeferred(std::uint32_t slot) const noexcept
{
    if (slot >= MAX_DSP_SLOTS)
        return false;
    return convo::consumeAtomic(deferredRollbackGeneration_[slot],
                                std::memory_order_acquire) != 0;
}

std::uint64_t DSPHandleRuntime::deferredRollbackGenerationOf(std::uint32_t slot) const noexcept
{
    if (slot >= MAX_DSP_SLOTS)
        return 0;
    return convo::consumeAtomic(deferredRollbackGeneration_[slot],
                                std::memory_order_acquire);
}

std::size_t DSPHandleRuntime::retryDeferredRollbackDestroy() noexcept
{
    std::size_t destroyed = 0;
    for (uint32_t slot = 1; slot < MAX_DSP_SLOTS; ++slot)
    {
        // ★ C-C-1/C-C-4: marker の世代を 1 回だけ取得し、以後 registry から
        //   generation を読み直さない。retry の対象は常にこの値の世代である。
        //   （旧実装は marker 確認後に registry を読んだため、その間に slot が
        //     再利用されると新世代を rollback し得た。）
        const uint64_t deferredGeneration =
            convo::consumeAtomic(deferredRollbackGeneration_[slot],
                                 std::memory_order_acquire);
        if (deferredGeneration == 0)
            continue;

        // ★ テスト用観測点（NonRT・既定 nullptr）。marker 取得直後、registry を
        //   読む前に 1 回だけ通知する。ここで別スレッドが slot を再利用しても、
        //   以降の判定は deferredGeneration だけで行う。
        if (deferredRollbackRetryObserver_ != nullptr)
            deferredRollbackRetryObserver_(slot, deferredGeneration,
                                           deferredRollbackRetryObserverContext_);

        // ★ C-C-2: 現在の slot が別世代なら、この retry は新しい世代へ **作用しない**。
        const uint64_t currentGeneration =
            convo::consumeAtomic(registry_[slot].generation, std::memory_order_acquire);
        if (currentGeneration != deferredGeneration)
        {
            // ★ C-C-6 (2026-12-04): 作用しない場合でも、**自分の世代** の marker は
            //   解除する。rollbackRegistration が pin 残留を確認してから mark する
            //   直前でプリエンプトされ、その間に slot が終端・再利用されると、古い
            //   世代の marker が residue として残り得る（世代比較は G+1 への誤作用を
            //   防ぐが、marker 自体は消さないため）。
            //   clearRollbackDeferred は世代一致 CAS なので、marker が既に G+1 へ
            //   置き換わっていれば解除に失敗し、新世代の marker は保護される。
            clearRollbackDeferred(slot, deferredGeneration);
            continue;
        }

        const auto state = convo::consumeAtomic(registry_[slot].state,
                                                std::memory_order_acquire);
        if (state != DSPState::Constructing)
        {
            // 他者が Active へ進めた / 既に終端済み。rollback 責務は消滅する。
            //   ★ C-C-3: 解除は世代一致時のみ（clearRollbackDeferred が CAS で保証）。
            clearRollbackDeferred(slot, deferredGeneration);
            continue;
        }

        if (pinnedCount(slot) != 0)
            continue;   // ★ C-C-5: pin 残留のまま保持

        // ★ C-C-1: 取得済みの世代だけで rollback する（registry を読み直さない）。
        //   rollbackRegistration は入口で generation 一致・state==Constructing を
        //   再確認するため、この間に他者が進めていれば false を返すだけで何も壊さない。
        if (rollbackRegistration(DSPHandle{ slot, deferredGeneration }))
            ++destroyed;
    }
    return destroyed;
}

std::uint32_t DSPHandleRuntime::deferredRollbackCount() const noexcept
{
    std::uint32_t count = 0;
    for (std::uint32_t slot = 0; slot < MAX_DSP_SLOTS; ++slot)
    {
        if (convo::consumeAtomic(deferredRollbackGeneration_[slot],
                                 std::memory_order_acquire) != 0)
            ++count;
    }
    return count;
}

void DSPHandleRuntime::setDeferredRollbackRetryObserverForTest (
    DeferredRollbackRetryObserver observer, void* context) noexcept
{
    deferredRollbackRetryObserver_ = observer;
    deferredRollbackRetryObserverContext_ = context;
}

void DSPHandleRuntime::setRollbackDeferredMarkObserverForTest (
    RollbackDeferredMarkObserver observer, void* context) noexcept
{
    rollbackDeferredMarkObserver_ = observer;
    rollbackDeferredMarkObserverContext_ = context;
}

void DSPHandleRuntime::setRollbackFinalMutationObserverForTest (
    RollbackFinalMutationObserver observer, void* context) noexcept
{
    rollbackFinalMutationObserver_ = observer;
    rollbackFinalMutationObserverContext_ = context;
}

void DSPHandleRuntime::setQuarantineDestroyPendingObserverForTest (
    QuarantineDestroyPendingObserver observer, void* context) noexcept
{
    quarantineDestroyPendingObserver_ = observer;
    quarantineDestroyPendingObserverContext_ = context;
}

void DSPHandleRuntime::clearQuarantineDeferred(std::uint32_t slot, std::uint64_t generation) noexcept
{
    if (slot == 0 || slot >= MAX_DSP_SLOTS || generation == 0)
        return;
    uint64_t expected = generation;
    (void)convo::compareExchangeAtomic(deferredQuarantineGeneration_[slot],
                                       expected, std::uint64_t{0},
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire);
}

bool DSPHandleRuntime::isQuarantineDeferred(std::uint32_t slot) const noexcept
{
    return deferredQuarantineGenerationOf(slot) != 0;
}

std::uint64_t DSPHandleRuntime::deferredQuarantineGenerationOf(std::uint32_t slot) const noexcept
{
    if (slot >= MAX_DSP_SLOTS)
        return 0;
    return convo::consumeAtomic(deferredQuarantineGeneration_[slot],
                                std::memory_order_acquire);
}

std::uint32_t DSPHandleRuntime::deferredCount() const noexcept
{
    std::uint32_t count = 0;
    for (std::uint32_t slot = 0; slot < MAX_DSP_SLOTS; ++slot)
    {
        if (convo::consumeAtomic(deferredQuarantineGeneration_[slot],
                                 std::memory_order_acquire) != 0)
            ++count;
    }
    return count;
}

#if defined(CONVOPEQ_UNIT_TESTS)
// ★ F2 決定論化 (2026-12-07): Free List の直接観測。
//   読み取り専用。push/pop の順序・内容には一切影響しない。
//   freeListMutex_ を保持して観測するのは、create/reclaim と同時に走査して
//   途中状態（freeSize_ だけ進んで要素が未初期化）を読まないため。
bool DSPHandleRuntime::hasFreeSlotForTest(std::uint32_t slot) const noexcept
{
    return freeSlotMultiplicityForTest(slot) != 0;
}

std::size_t DSPHandleRuntime::freeSlotCountForTest() const noexcept
{
    convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::FreeList, freeListMutex_);
    return static_cast<std::size_t>(freeSize_);
}

std::size_t DSPHandleRuntime::freeSlotMultiplicityForTest(std::uint32_t slot) const noexcept
{
    if (slot == 0 || slot >= MAX_DSP_SLOTS)
        return 0;

    convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::FreeList, freeListMutex_);
    std::size_t occurrences = 0;
    for (std::uint32_t i = 0; i < freeSize_; ++i)
    {
        if (freeSlots_[i] == slot)
            ++occurrences;
    }
    return occurrences;
}
#endif

DSPHandle DSPHandleRuntime::getActiveRuntimeDSPHandle() const noexcept
{
    return convo::consumeAtomic(activeRuntimeDSPHandle_, std::memory_order_acquire);
}

DSPHandle DSPHandleRuntime::getFadingRuntimeDSPHandle() const noexcept
{
    return convo::consumeAtomic(fadingRuntimeDSPHandle_, std::memory_order_acquire);
}

void DSPHandleRuntime::emitOwnershipTrace(const std::filesystem::path& outputPath) const
{
    std::ofstream file(outputPath);
    if (!file.is_open()) {
        return;
    }

    file << "{\n  \"slots\": [\n";
    for (size_t i = 0; i < registry_.size(); ++i) {
        const auto state = convo::consumeAtomic(registry_[i].state, std::memory_order_acquire);
        file << "    { \"slot\": " << i << ", \"state\": " << static_cast<int>(state) << " }";
        if (i + 1u < registry_.size()) {
            file << ",";
        }
        file << "\n";
    }
    file << "  ]\n}\n";
}

CrossfadeAuthorityRuntime::CrossfadeAuthorityRuntime() = default;
CrossfadeAuthorityRuntime::~CrossfadeAuthorityRuntime() = default;

CrossfadeId CrossfadeAuthorityRuntime::registerCrossfade(DSPHandle from, DSPHandle to)
{
    const auto id = convo::fetchAddAtomic(nextId_, 1u, std::memory_order_acq_rel);
    // ★ 監査指摘 (work88): push_back による再確保と Timer 側の走査の競合を防ぐため lock。
    convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::Records, recordsMutex_);
    records_.push_back(CrossfadeRecord{ id, from, to, 0u, true });
    return id;
}

void CrossfadeAuthorityRuntime::unregisterCrossfade(CrossfadeId id)
{
    // ★ 監査指摘 (work88): register（CoordinatorLoop）との並行アクセスを防ぐため lock。
    convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::Records, recordsMutex_);
    for (auto& record : records_) {
        if (record.id == id) {
            record.active = false;
            break;
        }
    }
}

std::vector<CrossfadeRecord> CrossfadeAuthorityRuntime::getActiveCrossfades() const noexcept
{
    // ★ 監査指摘 (work88): register との並行アクセスを防ぐため lock（コピーは lock 内）。
    convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::Records, recordsMutex_);
    std::vector<CrossfadeRecord> result;
    for (const auto& record : records_) {
        if (record.active) {
            result.push_back(record);
        }
    }
    return result;
}

bool CrossfadeAuthorityRuntime::hasCrossfadeInvolving(DSPHandle handle) const noexcept
{
    // ★ 監査指摘 (work88): 同様に lock（現時点で呼出し元ゼロだが契約として保護）。
    convo::rtmeasure::LockScope lock(convo::rtmeasure::LockId::Records, recordsMutex_);
    for (const auto& record : records_) {
        if (record.active && (record.fromHandle == handle || record.toHandle == handle)) {
            return true;
        }
    }
    return false;
}

} // namespace isr
} // namespace convo
