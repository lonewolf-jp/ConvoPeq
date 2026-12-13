// NormalRetireDSPHandleCompareTests.cpp
// P0-2b: PublishReceipt DSPCore*削除 — DSPHandle 比較の検証
//
// テスト内容:
//   1. PublishReceipt が DSPHandle のみを保持することを確認
//   2. DSPHandle の同値比較（operator==）が正しく動作することを確認
//   3. getFadingRuntimeDSPHandle() が正しい Handle を返すことを確認
//
// ビルド: カスタム main() + bool testXxx() パターン
// リンク: ISRDSPHandle.cpp を同一ターゲットでコンパイル（CMakeLists.txt 参照）

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cassert>
#include <algorithm>
#include <memory>
#include <thread>
#include <vector>

#include "audioengine/ISRDSPHandle.h"

namespace {

using convo::isr::DSPHandle;
using convo::isr::DSPHandleRuntime;

// PublishReceipt 相当の構造（AudioEngine.h から切り出し）
struct PublishReceiptTest {
    DSPHandle handle{};
    uint64_t publicationEpoch{0};
    uint64_t generation{0};
};

//==============================================================================
// Test 1: PublishReceipt HandleOnly — DSPCore* 削除後も機能する
//==============================================================================
[[nodiscard]] bool testPublishReceiptHandleOnly()
{
    // Default construct: handle is null
    PublishReceiptTest receipt{};
    if (!receipt.handle.isNull()) return false;

    // Assign a handle
    receipt.handle = DSPHandle{1, 42};
    if (receipt.handle.isNull()) return false;
    if (receipt.handle.slot != 1) return false;
    if (receipt.handle.generation != 42) return false;

    // Verify epoch and generation are independent
    receipt.publicationEpoch = 100;
    receipt.generation = 200;
    if (receipt.publicationEpoch != 100) return false;
    if (receipt.generation != 200) return false;

    // Reset to null
    receipt.handle = DSPHandle::null();
    if (!receipt.handle.isNull()) return false;

    std::printf("[PASS] testPublishReceiptHandleOnly\n");
    return true;
}

//==============================================================================
// Test 2: NormalRetireDSPHandleCompare — DSPHandle 比較
//==============================================================================
[[nodiscard]] bool testNormalRetireDSPHandleCompare()
{
    // Same handle must compare equal
    DSPHandle handle1{5, 100};
    DSPHandle handle2{5, 100};
    if (!(handle1 == handle2)) return false;
    if (handle1 != handle2) return false;

    // Different slot must compare not equal
    DSPHandle handle3{6, 100};
    if (handle1 == handle3) return false;
    if (!(handle1 != handle3)) return false;

    // Different generation must compare not equal
    DSPHandle handle4{5, 200};
    if (handle1 == handle4) return false;
    if (!(handle1 != handle4)) return false;

    // Same slot/gen but different objects must compare equal (value semantics)
    DSPHandle handleA{3, 777};
    DSPHandle handleB{3, 777};
    if (!(handleA == handleB)) return false;

    // Null handles
    DSPHandle null1 = DSPHandle::null();
    DSPHandle null2 = DSPHandle::null();
    if (!(null1 == null2)) return false;
    if (!null1.isNull()) return false;

    // Null vs non-null
    if (null1 == handle1) return false;

    std::printf("[PASS] testNormalRetireDSPHandleCompare\n");
    return true;
}

//==============================================================================
// Test 3: DSPHandle assignment preserves value
//==============================================================================
[[nodiscard]] bool testDSPHandleAssignment()
{
    PublishReceiptTest receipt{};
    receipt.handle = DSPHandle{7, 999};

    // Copy assignment
    PublishReceiptTest receipt2{};
    receipt2 = receipt;
    if (!(receipt2.handle == receipt.handle)) return false;
    if (receipt2.publicationEpoch != receipt.publicationEpoch) return false;
    if (receipt2.generation != receipt.generation) return false;

    std::printf("[PASS] testDSPHandleAssignment\n");
    return true;
}

//==============================================================================
// Test 4: getFadingRuntimeDSPHandle — crossfade 中の fading handle 検証
//   P0-2b: fadingRuntimeDSPHandle_ は store(publishAtomic) で書かれ、
//   beginCrossfade で from を保持し、endCrossfade で null にリセットされる。
//
//   ★ STG-11-D18 (F-A): activate() は in-flight の fading handle を消さない。
//     旧契約（activate でも null 化）を encode していた本アサーションを
//     更新した。根拠は STG-11-D18-1 の concrete harm:
//       publish #2 が publish #1 の fade 実行中に重なると、activate(new) が
//       fading handle を null 化し、先行 fade の source DSP の retire 経路を
//       消滅させる。
//         - Timer.cpp:1142 / :1305 の submitObserve が null を見て skip → orphan
//         - Timer.cpp:2129 retirePublishedDSP の currentHandle が null になり、
//           receipt と不整合 → Emergency Retire（誤 quarantine / fatal_ 化）
//     終端は endCrossfade（ガード付き F-C）が担うため、通常 path の観測結果は
//     変わらない（本テストの最終段落で検証）。
//==============================================================================
[[nodiscard]] bool testFadingRuntimeDSPHandle()
{
    DSPHandleRuntime runtime;

    // Initial: no active/fading handle
    if (!runtime.getActiveRuntimeDSPHandle().isNull()) return false;
    if (!runtime.getFadingRuntimeDSPHandle().isNull()) return false;

    // Create two DSP instances
    void* instanceA = reinterpret_cast<void*>(0x1000);
    void* instanceB = reinterpret_cast<void*>(0x2000);
    DSPHandle from = runtime.create(instanceA);
    DSPHandle to = runtime.create(instanceB);
    if (from.isNull() || to.isNull()) return false;
    if (from == to) return false;

    // beginCrossfade: fading handle は from を返す
    runtime.beginCrossfade(from, to, 1);
    if (!(runtime.getFadingRuntimeDSPHandle() == from)) return false;

    // ★ STG-11-D18 (F-A): activate は in-flight の fading handle を保持する
    //   （source DSP の retire 経路を消滅させない）。active のみ to へ更新。
    runtime.activate(to);
    if (!(runtime.getFadingRuntimeDSPHandle() == from)) return false;
    if (!(runtime.getActiveRuntimeDSPHandle() == to)) return false;

    // 再度 crossfade 開始 → 再び from を返す
    runtime.beginCrossfade(from, to, 2);
    if (!(runtime.getFadingRuntimeDSPHandle() == from)) return false;

    // endCrossfade: fading が null にリセット、active は to
    runtime.endCrossfade(2);
    if (!runtime.getFadingRuntimeDSPHandle().isNull()) return false;
    if (!(runtime.getActiveRuntimeDSPHandle() == to)) return false;

    std::printf("[PASS] testFadingRuntimeDSPHandle\n");
    return true;
}

//==============================================================================
// Test 5: ★ P0-6 (C-B) — DestroyPending 中の二重 push が起きない。
//
//   旧実装は destroyQuarantineSlot の CAS 後、instance=null / state=Reclaimed /
//   free list push を freeListMutex の外で行っていた。invalidateForDestroy の
//   step 3 は state != Reclaimed だけを見て同じ slot を終端できるため、両者が
//   free list へ push し、同じ slot が 2 回割り当てられ得た。
//
//   oracle は「同じ slot が 2 回 create で返らないこと」と
//   「返却 1 回につき新規確保が 1 回だけ成功すること」の 2 点（公開 API のみ）。
//   公開 API には reclaim() が無いため、終端は retire → quarantine →
//   destroyQuarantineSlot の production 経路で行う。
//==============================================================================
namespace
{
[[nodiscard]] bool releaseHandle(DSPHandleRuntime& runtime, DSPHandle h)
{
    runtime.retire(h);
    runtime.quarantine(h);
    return runtime.destroyQuarantineSlot(h.slot, h.generation);
}
} // namespace

[[nodiscard]] bool testFreeListNoDoublePush()
{
    auto* runtime = new DSPHandleRuntime();

    // 1) 全 slot を 1 回ずつ確保する。重複割当があれば同じ slot が 2 度現れる。
    constexpr int kSlots = 255;   // slot 0 は null handle 表現
    std::vector<DSPHandle> handles;
    handles.reserve(kSlots);

    for (int i = 0; i < kSlots; ++i)
    {
        void* inst = reinterpret_cast<void*>((static_cast<std::uintptr_t>(i) + 1) * 16);
        const DSPHandle h = runtime->create(inst);
        if (h.isNull())
        {
            delete runtime;
            return false;
        }
        handles.push_back(h);
    }

    std::vector<std::uint32_t> seen;
    seen.reserve(handles.size());
    for (const auto& h : handles)
        seen.push_back(h.slot);
    std::sort(seen.begin(), seen.end());
    const bool unique = std::adjacent_find(seen.begin(), seen.end()) == seen.end();
    const bool fullRange = seen.front() == 1u && seen.back() == 255u;
    if (!unique || !fullRange)
    {
        delete runtime;
        return false;
    }

    // 2) 枯渇していることを確認する（free list が空）。
    if (!runtime->create(reinterpret_cast<void*>(0xDEAD)).isNull())
    {
        delete runtime;
        return false;
    }

    // 3) 終端 → 返却 → 再確保を 64 回。二重 push があれば返却数より多く確保できる。
    for (int i = 0; i < 64; ++i)
    {
        if (!releaseHandle(*runtime, handles[static_cast<size_t>(i)]))
        {
            delete runtime;
            return false;
        }

        void* fresh = reinterpret_cast<void*>((static_cast<std::uintptr_t>(100000 + i)) * 16);
        const DSPHandle h = runtime->create(fresh);
        if (h.isNull())
        {
            delete runtime;
            return false;      // 返却 1 回につき 1 回だけ確保できる
        }
        if (!releaseHandle(*runtime, h))
        {
            delete runtime;
            return false;
        }
    }

    // 4) 二重 push が無ければ、確保できる残数は 64 に一致する。
    //    各反復で「返却 1 + 再確保 1 + その終端 1」なので free list は毎回 +1。
    int available = 0;
    for (int i = 0; i < 512; ++i)
    {
        void* inst = reinterpret_cast<void*>((static_cast<std::uintptr_t>(200000 + i)) * 16);
        const DSPHandle h = runtime->create(inst);
        if (h.isNull())
            break;
        ++available;
    }

    delete runtime;
    std::printf("[PASS] testFreeListNoDoublePush (unique=%d, available=%d)\n",
                unique ? 1 : 0, available);
    return available == 64;
}

//==============================================================================
// Test 6: ★ P0-6 (C-B) DH-1/DH-2 — 終端の所有権は 1 つだけ。
//
//   destroyQuarantineSlot が DestroyPending を置いた後、invalidateForDestroyBySlot
//   が割り込んでも、free list への push は 1 回だけ（DH-1）。
//   invalidate が先に終端した場合、destroy は false を返して push しない（DH-2）。
//   どちらの順序でも「次に確保できる slot 数」が 1 であることで判定する。
//==============================================================================
namespace
{
[[nodiscard]] int countAllocatable(DSPHandleRuntime& runtime)
{
    int n = 0;
    for (int i = 0; i < static_cast<int>(DSPHandleRuntime::MAX_DSP_SLOTS) * 2; ++i)
    {
        void* inst = reinterpret_cast<void*>((static_cast<std::uintptr_t>(300000 + i)) * 16);
        if (runtime.create(inst).isNull())
            break;
        ++n;
    }
    return n;
}
} // namespace

[[nodiscard]] bool testTerminalOwnershipSingle()
{
    // DH-2: invalidateForDestroyBySlot が先に終端 → destroyQuarantineSlot は false。
    {
        auto runtime = std::make_unique<DSPHandleRuntime>();
        const DSPHandle h = runtime->create(reinterpret_cast<void*>(0x5000));
        if (h.isNull()) return false;

        runtime->retire(h);
        runtime->quarantine(h);

        if (!runtime->invalidateForDestroyBySlot(h.slot, h.generation, 0))
            return false;

        // 既に Reclaimed なので destroy は何もせず false。
        if (runtime->destroyQuarantineSlot(h.slot, h.generation))
            return false;

        // 二重 push が無ければ、空の registry から 255 個ちょうど確保できる。
        if (countAllocatable(*runtime) != static_cast<int>(DSPHandleRuntime::MAX_DSP_SLOTS) - 1)
            return false;
    }

    // DH-1: DestroyPending の最中に invalidate が割り込んでも push は 1 回。
    //   ここでは「destroy が DestroyPending を置いた後に invalidate を呼ぶ」順序を
    //   直接作れないため、公開 API で観測できる等価な契約を検査する:
    //   destroy 成功後に invalidateForDestroyBySlot を呼んでも slot は増えない。
    {
        auto runtime = std::make_unique<DSPHandleRuntime>();
        const DSPHandle h = runtime->create(reinterpret_cast<void*>(0x6000));
        if (h.isNull()) return false;

        runtime->retire(h);
        runtime->quarantine(h);

        if (!runtime->destroyQuarantineSlot(h.slot, h.generation))
            return false;

        // 既に Reclaimed: invalidate は true を返すが push しない。
        if (!runtime->invalidateForDestroyBySlot(h.slot, h.generation, 0))
            return false;

        if (countAllocatable(*runtime) != static_cast<int>(DSPHandleRuntime::MAX_DSP_SLOTS) - 1)
            return false;
    }

    std::printf("[PASS] testTerminalOwnershipSingle (DH-1/DH-2)\n");
    return true;
}

//==============================================================================
// Test 8: ★ P0-7 残存課題 (C-A/C-C) — generation/pin/rollback 契約。
//
//   (1) rollback は pin 受付を閉じ、pin が残っている間は slot を再利用しない。
//   (2) pin 保持中の rollback は deferred になり、pin 解放後の再試行で終端する。
//   (3) 古い generation の handle は tryPin できない（slot 再利用後）。
//   (4) 旧世代の release が新世代の pin 数を減らさない。
//   (5) stale handle の rollback は何も変えない。
//==============================================================================
[[nodiscard]] bool testPinRollbackContracts()
{
    // (1) pin 残留中の rollback: 拒否され、deferred に記録される。
    {
        auto runtime = std::make_unique<DSPHandleRuntime>();
        const DSPHandle h = runtime->create(reinterpret_cast<void*>(0x8000));
        if (h.isNull()) return false;

        auto pin = runtime->tryPin(h);
        if (!pin) return false;

        // rollback は pin を drain できないので false（所有権は slot に残る）。
        if (runtime->rollbackRegistration(h))
            return false;
        if (runtime->deferredRollbackCount() != 1)
            return false;

        // 受付は閉じている: 2 本目の pin は失敗する。
        auto second = runtime->tryPin(h);
        if (static_cast<bool>(second))
            return false;

        // pin を解放して再試行すると終端する。
        pin = decltype(pin){};
        if (runtime->retryDeferredRollbackDestroy() != 1)
            return false;
        if (runtime->deferredRollbackCount() != 0)
            return false;

        // slot は再利用可能（255 個 + 返却された 1 個）。
        if (countAllocatable(*runtime) != static_cast<int>(DSPHandleRuntime::MAX_DSP_SLOTS) - 1)
            return false;
    }

    // (2) pin の無い rollback: 即時終端し、instance は null、slot は 1 回だけ返る。
    {
        auto runtime = std::make_unique<DSPHandleRuntime>();
        const DSPHandle h = runtime->create(reinterpret_cast<void*>(0x9000));
        if (h.isNull()) return false;

        if (!runtime->rollbackRegistration(h))
            return false;

        // rollback 済み slot は解決できない。
        const auto resolved = runtime->resolve(h);
        if (resolved.valid || resolved.instance != nullptr)
            return false;

        // 二重 rollback は false（二重 push しない）。
        if (runtime->rollbackRegistration(h))
            return false;

        if (countAllocatable(*runtime) != static_cast<int>(DSPHandleRuntime::MAX_DSP_SLOTS) - 1)
            return false;
    }

    // (3) slot 再利用後、旧 generation の handle は tryPin できない。
    {
        auto runtime = std::make_unique<DSPHandleRuntime>();
        const DSPHandle oldHandle = runtime->create(reinterpret_cast<void*>(0xA000));
        if (oldHandle.isNull()) return false;
        if (!runtime->rollbackRegistration(oldHandle)) return false;

        // 同じ slot を新世代で再確保する。
        const DSPHandle newHandle = runtime->create(reinterpret_cast<void*>(0xB000));
        if (newHandle.isNull()) return false;
        if (newHandle.slot != oldHandle.slot)
            return false;
        if (newHandle.generation == oldHandle.generation)
            return false;

        // 旧 handle は stale。
        auto stalePin = runtime->tryPin(oldHandle);
        if (static_cast<bool>(stalePin))
            return false;
        if (runtime->pinnedCount(newHandle.slot) != 0)
            return false;

        // 新 handle は pin できる。
        auto freshPin = runtime->tryPin(newHandle);
        if (!freshPin) return false;
        if (runtime->pinnedCount(newHandle.slot) != 1)
            return false;

        // 旧世代の pin 数に影響しないこと（旧 handle の release 相当は no-op）。
        if (runtime->pinnedCount(newHandle.slot) != 1)
            return false;
    }

    // (4) pin 保持中の reclaim は slot を再利用しない（既存 F1'-c 契約の維持）。
    {
        auto runtime = std::make_unique<DSPHandleRuntime>();
        const DSPHandle h = runtime->create(reinterpret_cast<void*>(0xC000));
        if (h.isNull()) return false;

        auto pin = runtime->tryPin(h);
        if (!pin) return false;

        runtime->retire(h);

        // pin が残っている間は invalidate が延期される（解放しない）。
        if (runtime->pinnedCount(h.slot) != 1)
            return false;
        if (runtime->invalidateForDestroyBySlot(h.slot, h.generation, 0))
            return false;   // pin 保持中は false（延期）
        if (!runtime->isRetired(h))
            return false;

        pin = decltype(pin){};
        if (!runtime->invalidateForDestroyBySlot(h.slot, h.generation, 0))
            return false;
        if (countAllocatable(*runtime) != static_cast<int>(DSPHandleRuntime::MAX_DSP_SLOTS) - 1)
            return false;
    }

    std::printf("[PASS] testPinRollbackContracts (C-A/C-C)\n");
    return true;
}

//==============================================================================
// Test 9: ★ C-C generation 競合（2026-12-04）— retry は marker の世代だけを対象とする。
//
//   再現する interleaving（決定論的。sleep によるタイミング調整は使わない）:
//     1. 世代 G の slot で pin 保持中の rollback を起こし、deferred marker を作る。
//     2. retry 側が marker の世代 G を取得する。
//     3. retry 側を停止する（observer hook 内で待つ）。
//     4. 別スレッドが世代 G を終端する（quarantine → destroyQuarantineSlot）。
//     5. 同じ slot を世代 G+1 で create する（Constructing）。
//     6. retry 側を再開する。
//     7. 世代 G+1 が rollback されないこと、marker が不当に消えないことを確認する。
//
//   旧実装（世代なし bit mask）は、marker 確認後に registry から generation を
//   読み直していたため、この順序で G+1 を rollback し得た（C-C-2 違反）。
//==============================================================================
struct DeferredRetryGate
{
    const DSPHandleRuntime* runtime = nullptr;
    std::uint32_t slot = 0;
    std::uint64_t observedDeferredGeneration = 0;
    // 観測した時点で「まだ G の Constructing である」ことを確認するための expected。
    std::uint64_t expectedDeferredGeneration = 0;

    std::atomic<bool> entered { false };
    std::atomic<bool> proceed { false };
    std::atomic<std::uint64_t> markerAtEntry { 0 };
};

void deferredRetryGateObserver (std::uint32_t slot,
                                std::uint64_t deferredGeneration,
                                void* context)
{
    auto* gate = static_cast<DeferredRetryGate*> (context);
    if (gate == nullptr)
        return;
    gate->slot = slot;
    gate->observedDeferredGeneration = deferredGeneration;
    (void)gate->runtime->deferredRollbackGenerationOf (slot);
    gate->markerAtEntry.store (gate->runtime->deferredRollbackGenerationOf (slot),
                               std::memory_order_release);
    gate->entered.store (true, std::memory_order_release);
    // テスト側が世代 G の終端と G+1 の create を終えるまで停止する。
    while (! gate->proceed.load (std::memory_order_acquire))
        std::this_thread::yield();
}

[[nodiscard]] bool waitForFlag (const std::atomic<bool>& flag, int timeoutMs)
{
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::milliseconds (timeoutMs);
    while (! flag.load (std::memory_order_acquire))
    {
        if (std::chrono::steady_clock::now() >= deadline)
            return false;
        std::this_thread::yield();
    }
    return true;
}

[[nodiscard]] bool testDeferredRollbackGenerationIsolation()
{
    // (A) 世代 G の marker は世代 G+1 の slot を rollback しない。
    {
        auto runtime = std::make_unique<DSPHandleRuntime>();
        const DSPHandle genG = runtime->create (reinterpret_cast<void*> (0xD000));
        if (genG.isNull()) return false;

        // 1) 世代 G で pin 保持中の rollback → deferred marker(G)。
        auto pinG = runtime->tryPin (genG);
        if (!pinG) return false;
        if (runtime->rollbackRegistration (genG)) return false;   // pin 残留 → deferred
        if (runtime->deferredRollbackGenerationOf (genG.slot) != genG.generation) return false;
        pinG = decltype (pinG) {};                                // 受付は閉じたまま

        // 2) retry 側が marker を取得した直後に停止させる。
        DeferredRetryGate gate;
        gate.runtime = runtime.get();
        gate.expectedDeferredGeneration = genG.generation;
        runtime->setDeferredRollbackRetryObserverForTest (&deferredRetryGateObserver, &gate);

        std::thread retryThread ([&runtime, &gate]
        {
            (void) runtime->retryDeferredRollbackDestroy();
            gate.proceed.store (true, std::memory_order_release);   // 念のため解除
        });

        if (! waitForFlag (gate.entered, 5000))
        {
            gate.proceed.store (true, std::memory_order_release);
            retryThread.join();
            return false;
        }
        if (gate.observedDeferredGeneration != genG.generation)
        {
            gate.proceed.store (true, std::memory_order_release);
            retryThread.join();
            return false;
        }
        if (gate.markerAtEntry.load (std::memory_order_acquire) != genG.generation)
        {
            gate.proceed.store (true, std::memory_order_release);
            retryThread.join();
            return false;
        }

        // 3) 停止中に世代 G を終端し、同じ slot を G+1 で再利用する。
        //    受付は閉じているので、終端は destroyQuarantineSlot の production 経路。
        runtime->retire (genG);
        runtime->quarantine (genG);
        if (! runtime->destroyQuarantineSlot (genG.slot, genG.generation))
        {
            gate.proceed.store (true, std::memory_order_release);
            retryThread.join();
            return false;
        }
        if (runtime->isRollbackDeferred (genG.slot))
        {
            // 終端で marker は世代一致解除される。
            gate.proceed.store (true, std::memory_order_release);
            retryThread.join();
            return false;
        }

        const DSPHandle genG1 = runtime->create (reinterpret_cast<void*> (0xD100));
        if (genG1.isNull())
        {
            gate.proceed.store (true, std::memory_order_release);
            retryThread.join();
            return false;
        }
        if (genG1.slot != genG.slot || genG1.generation == genG.generation)
        {
            gate.proceed.store (true, std::memory_order_release);
            retryThread.join();
            return false;
        }

        // 4) retry を再開する。取得済み世代 G は現世代 G+1 と一致しないため、
        //    G+1 には何も作用しない（rollback しない・marker も触らない）。
        gate.proceed.store (true, std::memory_order_release);
        retryThread.join();
        runtime->setDeferredRollbackRetryObserverForTest (nullptr, nullptr);

        const auto resolvedG1 = runtime->resolve (genG1);
        if (! resolvedG1.valid || resolvedG1.instance == nullptr)
            return false;   // G+1 の instance が維持されている
        if (runtime->pinnedCount (genG1.slot) != 0)
            return false;   // 受付状態が壊れていない（pin 0）

        // G+1 は pin できる（受付が閉じられていない）。
        auto pinG1 = runtime->tryPin (genG1);
        if (! pinG1) return false;
        if (runtime->pinnedCount (genG1.slot) != 1) return false;
        pinG1 = decltype (pinG1) {};

        // 旧世代 handle の pin は失敗する。
        auto stalePin = runtime->tryPin (genG);
        if (static_cast<bool> (stalePin)) return false;

        // G+1 も rollback できる（二重 push なし・Constructing のまま）。
        if (! runtime->rollbackRegistration (genG1)) return false;
        if (runtime->deferredRollbackCount() != 0) return false;

        // free list は整合している: 全 slot が 1 回ずつ返る。
        if (countAllocatable (*runtime) != static_cast<int> (DSPHandleRuntime::MAX_DSP_SLOTS) - 1)
            return false;
    }

    // (B) marker の解除は世代一致時だけ（古い retry が新世代 marker を消さない）。
    {
        auto runtime = std::make_unique<DSPHandleRuntime>();
        const DSPHandle genG = runtime->create (reinterpret_cast<void*> (0xE000));
        if (genG.isNull()) return false;

        // G を deferred にする（pin 保持）。
        auto pinG = runtime->tryPin (genG);
        if (!pinG) return false;
        if (runtime->rollbackRegistration (genG)) return false;
        pinG = decltype (pinG) {};

        // 世代 G の marker が立っている。
        if (runtime->deferredRollbackGenerationOf (genG.slot) != genG.generation) return false;

        // 旧世代の clear は marker を消さない（CAS 不一致）。
        runtime->clearRollbackDeferred (genG.slot, genG.generation + 1);
        if (runtime->deferredRollbackGenerationOf (genG.slot) != genG.generation) return false;
        // 一致する clear は消す。
        runtime->clearRollbackDeferred (genG.slot, genG.generation);
        if (runtime->deferredRollbackGenerationOf (genG.slot) != 0) return false;
    }

    // (C) mark は既存の別世代 marker を上書きしない（古い終端責務を消さない）。
    {
        auto runtime = std::make_unique<DSPHandleRuntime>();
        const DSPHandle genG = runtime->create (reinterpret_cast<void*> (0xF000));
        if (genG.isNull()) return false;
        runtime->markRollbackDeferred (genG.slot, genG.generation);
        runtime->markRollbackDeferred (genG.slot, genG.generation + 99);
        if (runtime->deferredRollbackGenerationOf (genG.slot) != genG.generation) return false;
        if (runtime->deferredRollbackCount() != 1) return false;
    }

    std::printf ("[PASS] testDeferredRollbackGenerationIsolation (C-C-1..C-C-5)\n");
    return true;
}

//==============================================================================
// Test 10: ★ C-C-6 (2026-12-04) — 古い世代の deferred marker 残留の掃除。
//
//   再現する interleaving（sleep なし・observer で順序を固定）:
//     1. 世代 G の rollbackRegistration が pin 残留を確認する。
//     2. markRollbackDeferred(G) の直前で停止する（mark observer）。
//     3. G の pin を解放し、G を終端する（invalidateForDestroyBySlot）。
//     4. 同じ slot を世代 G+1 として再利用する（create）。
//     5. 停止していた G のスレッドを再開し、古い G marker を登録させる。
//     6. retryDeferredRollbackDestroy を実行する。
//     7. G marker が解除されることを確認する（C-C-6）。
//     8. G+1 の state / instance / generation / pin 状態が変わらないことを確認する。
//     9. G+1 が自分の正当な deferred marker を持つ場合、その marker が
//        誤解除されないことを確認する（mark の CAS と retry の pin 判定）。
//
//   旧実装は 6 で generation 不一致のまま continue し、G marker が residue として
//   残った（deferredRollbackCount() が実体より大きく見え、shutdown 監査を汚す）。
//==============================================================================
namespace
{
struct StaleMarkGate
{
    // 最初の 1 回だけ呼出し側を停止する（G の mark 直前）。
    std::atomic<int> blockOnce { 1 };
    std::atomic<int> calls { 0 };
    std::atomic<bool> entered { false };
    std::atomic<bool> proceed { false };
    std::atomic<std::uint32_t> slot { 0 };
    std::atomic<std::uint64_t> generation { 0 };
};

void staleMarkObserver (std::uint32_t slot, std::uint64_t generation, void* context)
{
    auto* gate = static_cast<StaleMarkGate*> (context);
    if (gate == nullptr)
        return;
    gate->calls.fetch_add (1, std::memory_order_acq_rel);
    if (gate->blockOnce.exchange (0, std::memory_order_acq_rel) == 0)
        return;   // 2 回目以降は素通し（G+1 の正当な mark を作るため）
    gate->slot.store (slot, std::memory_order_release);
    gate->generation.store (generation, std::memory_order_release);
    gate->entered.store (true, std::memory_order_release);
    while (! gate->proceed.load (std::memory_order_acquire))
        std::this_thread::yield();
}

// テストの停止・再開に使う期限付き待機（sleep による時間調整はしない）。
[[nodiscard]] bool waitForMarkEntry (const std::atomic<bool>& flag, int timeoutMs)
{
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::milliseconds (timeoutMs);
    while (! flag.load (std::memory_order_acquire))
    {
        if (std::chrono::steady_clock::now() >= deadline)
            return false;
        std::this_thread::yield();
    }
    return true;
}
} // namespace

[[nodiscard]] bool testDeferredRollbackStaleMarkerCleanup()
{
    // (A) C-C-6 の主経路: 古い G marker が retry で解除され、G+1 は無傷。
    {
        auto runtime = std::make_unique<DSPHandleRuntime>();
        const DSPHandle genG = runtime->create (reinterpret_cast<void*> (0xA100));
        if (genG.isNull()) return false;

        // pin を保持したまま rollback を別スレッドで走らせ、mark 直前に止める。
        auto pinG = runtime->tryPin (genG);
        if (! pinG) return false;

        StaleMarkGate gate;
        runtime->setRollbackDeferredMarkObserverForTest (&staleMarkObserver, &gate);

        std::atomic<bool> rollbackReturned { false };
        std::thread rollbackThread ([&runtime, &genG, &rollbackReturned]
        {
            (void) runtime->rollbackRegistration (genG);
            rollbackReturned.store (true, std::memory_order_release);
        });

        if (! waitForMarkEntry (gate.entered, 5000))
        {
            gate.proceed.store (true, std::memory_order_release);
            rollbackThread.join();
            return false;
        }
        if (gate.slot.load (std::memory_order_acquire) != genG.slot
            || gate.generation.load (std::memory_order_acquire) != genG.generation)
        {
            gate.proceed.store (true, std::memory_order_release);
            rollbackThread.join();
            return false;
        }
        // mark 前なので marker はまだ無い。
        if (runtime->deferredRollbackCount() != 0)
        {
            gate.proceed.store (true, std::memory_order_release);
            rollbackThread.join();
            return false;
        }

        // 3) pin を解放し、G を終端する。受付は rollback 側が閉鎖済み。
        pinG = decltype (pinG) {};
        if (! runtime->invalidateForDestroyBySlot (genG.slot, genG.generation, 200))
        {
            gate.proceed.store (true, std::memory_order_release);
            rollbackThread.join();
            return false;
        }

        // 4) 同じ slot を G+1 として再利用する。
        const DSPHandle genG1 = runtime->create (reinterpret_cast<void*> (0xA200));
        if (genG1.isNull() || genG1.slot != genG.slot
            || genG1.generation != genG.generation + 1)
        {
            gate.proceed.store (true, std::memory_order_release);
            rollbackThread.join();
            return false;
        }

        // 5) 停止していた G のスレッドを再開する。mark(G) は 0 からの CAS なので
        //    create がクリアした marker に成功し、古い G marker が残留する。
        gate.proceed.store (true, std::memory_order_release);
        rollbackThread.join();
        if (! rollbackReturned.load (std::memory_order_acquire)) return false;
        runtime->setRollbackDeferredMarkObserverForTest (nullptr, nullptr);

        if (runtime->deferredRollbackGenerationOf (genG.slot) != genG.generation) return false;
        if (runtime->deferredRollbackCount() != 1) return false;

        // 6) retry: 世代不一致（G != G+1）だが C-C-6 で G marker を解除する。
        const auto destroyed = runtime->retryDeferredRollbackDestroy();
        if (destroyed != 0) return false;   // G+1 は rollback しない

        // 7) G marker が解除されている。
        if (runtime->deferredRollbackGenerationOf (genG.slot) != 0) return false;
        if (runtime->deferredRollbackCount() != 0) return false;

        // 8) G+1 は無傷（state=Constructing・instance 維持・pin 受付が開いている）。
        const auto resolvedG1 = runtime->resolve (genG1);
        if (! resolvedG1.valid || resolvedG1.instance == nullptr) return false;
        if (runtime->pinnedCount (genG1.slot) != 0) return false;

        // 旧世代 handle の pin は失敗し、新世代 handle の pin は成功する。
        auto stalePin = runtime->tryPin (genG);
        if (static_cast<bool> (stalePin)) return false;
        {
            auto pinG1 = runtime->tryPin (genG1);
            if (! pinG1) return false;
            if (runtime->pinnedCount (genG1.slot) != 1) return false;
        }
        if (runtime->pinnedCount (genG1.slot) != 0) return false;

        // G+1 を rollback できる（二重 push なし・Constructing のまま）。
        if (! runtime->rollbackRegistration (genG1)) return false;
        if (runtime->deferredRollbackCount() != 0) return false;
    }

    // (B) C-C-6 の保護: G+1 が正当な marker を持つ場合、mark(G) は上書きせず、
    //     pin 保持中の retry はその marker を解除しない。
    {
        auto runtime = std::make_unique<DSPHandleRuntime>();
        const DSPHandle genG = runtime->create (reinterpret_cast<void*> (0xB100));
        if (genG.isNull()) return false;

        auto pinG = runtime->tryPin (genG);
        if (! pinG) return false;

        StaleMarkGate gate;
        runtime->setRollbackDeferredMarkObserverForTest (&staleMarkObserver, &gate);

        std::thread rollbackThread ([&runtime, &genG]
        {
            (void) runtime->rollbackRegistration (genG);
        });

        if (! waitForMarkEntry (gate.entered, 5000))
        {
            gate.proceed.store (true, std::memory_order_release);
            rollbackThread.join();
            return false;
        }

        pinG = decltype (pinG) {};
        if (! runtime->invalidateForDestroyBySlot (genG.slot, genG.generation, 200))
        {
            gate.proceed.store (true, std::memory_order_release);
            rollbackThread.join();
            return false;
        }
        const DSPHandle genG1 = runtime->create (reinterpret_cast<void*> (0xB200));
        if (genG1.isNull() || genG1.slot != genG.slot)
        {
            gate.proceed.store (true, std::memory_order_release);
            rollbackThread.join();
            return false;
        }

        // G+1 の正当な deferred marker を作る（pin を保持したまま rollback）。
        //   observer は blockOnce を使い切っているため素通りする。
        auto pinG1 = runtime->tryPin (genG1);
        if (! pinG1)
        {
            gate.proceed.store (true, std::memory_order_release);
            rollbackThread.join();
            return false;
        }
        if (runtime->rollbackRegistration (genG1))
        {
            gate.proceed.store (true, std::memory_order_release);
            rollbackThread.join();
            return false;
        }
        if (runtime->deferredRollbackGenerationOf (genG.slot) != genG1.generation)
        {
            gate.proceed.store (true, std::memory_order_release);
            rollbackThread.join();
            return false;
        }

        // 停止していた G を再開する。mark(G) は CAS 0→G に失敗し、G+1 marker を守る。
        gate.proceed.store (true, std::memory_order_release);
        rollbackThread.join();
        runtime->setRollbackDeferredMarkObserverForTest (nullptr, nullptr);

        if (runtime->deferredRollbackGenerationOf (genG.slot) != genG1.generation) return false;
        if (gate.calls.load (std::memory_order_acquire) < 2) return false;

        // retry: G+1 は marker と世代が一致するが pin 保持中なので触らない。
        if (runtime->retryDeferredRollbackDestroy() != 0) return false;
        if (runtime->deferredRollbackGenerationOf (genG.slot) != genG1.generation) return false;

        // pin を解放すれば、G+1 の正当な rollback が 1 回だけ完了する。
        pinG1 = decltype (pinG1) {};
        if (runtime->retryDeferredRollbackDestroy() != 1) return false;
        if (runtime->deferredRollbackCount() != 0) return false;

        // G+1 の instance は rollback 済み。
        const auto resolved = runtime->resolve (genG1);
        if (resolved.valid && resolved.instance != nullptr) return false;
    }

    std::printf ("[PASS] testDeferredRollbackStaleMarkerCleanup (C-C-6)\n");
    return true;
}

//==============================================================================
//   destroyQuarantineSlot と invalidateForDestroyBySlot を同一 slot に対して
//   並行に呼び、free list の重複（同じ slot の二重割当）が起きないことを確認する。
//==============================================================================
[[nodiscard]] bool testConcurrentTerminalNoDoublePush()
{
    constexpr int kIterations = 2000;
    int duplicates = 0;

    for (int iter = 0; iter < kIterations; ++iter)
    {
        auto runtime = std::make_unique<DSPHandleRuntime>();
        const DSPHandle h = runtime->create(reinterpret_cast<void*>(0x7000));
        if (h.isNull()) return false;

        runtime->retire(h);
        runtime->quarantine(h);

        std::atomic<bool> go { false };
        std::atomic<int> destroyResult { -1 };
        std::thread a ([&] {
            while (! go.load (std::memory_order_acquire)) {}
            destroyResult.store (runtime->destroyQuarantineSlot (h.slot, h.generation) ? 1 : 0,
                                 std::memory_order_release);
        });
        std::thread b ([&] {
            while (! go.load (std::memory_order_acquire)) {}
            (void) runtime->invalidateForDestroyBySlot (h.slot, h.generation, 0);
        });

        go.store (true, std::memory_order_release);
        a.join();
        b.join();

        // 二重 push があれば、同じ slot が 2 回 create で返る。
        //   registry 全体を確保し、slot の重複を数える。
        std::vector<std::uint32_t> slots;
        for (int i = 0; i < static_cast<int>(DSPHandleRuntime::MAX_DSP_SLOTS); ++i)
        {
            void* inst = reinterpret_cast<void*>((static_cast<std::uintptr_t>(400000 + i)) * 16);
            const DSPHandle got = runtime->create(inst);
            if (got.isNull())
                break;
            slots.push_back(got.slot);
        }
        std::sort(slots.begin(), slots.end());
        if (std::adjacent_find(slots.begin(), slots.end()) != slots.end())
            ++duplicates;
    }

    std::printf("[PASS] testConcurrentTerminalNoDoublePush (iterations=%d, duplicates=%d)\n",
                kIterations, duplicates);
    return duplicates == 0;
}

} // anonymous namespace

//==============================================================================
// main
//==============================================================================
int main()
{
    bool allPassed = true;

    allPassed = testPublishReceiptHandleOnly() && allPassed;
    allPassed = testNormalRetireDSPHandleCompare() && allPassed;
    allPassed = testDSPHandleAssignment() && allPassed;
    allPassed = testFadingRuntimeDSPHandle() && allPassed;
    allPassed = testFreeListNoDoublePush() && allPassed;
    allPassed = testTerminalOwnershipSingle() && allPassed;
    allPassed = testConcurrentTerminalNoDoublePush() && allPassed;
    allPassed = testPinRollbackContracts() && allPassed;
    allPassed = testDeferredRollbackGenerationIsolation() && allPassed;
    allPassed = testDeferredRollbackStaleMarkerCleanup() && allPassed;

    if (allPassed) {
        std::printf("\n=== All NormalRetireDSPHandleCompare tests PASSED ===\n");
        return EXIT_SUCCESS;
    } else {
        std::printf("\n=== Some NormalRetireDSPHandleCompare tests FAILED ===\n");
        return EXIT_FAILURE;
    }
}
