//============================================================================
// DeferredDeletionQueue.h
//
// 削除キュー（producer はロックフリー MPMC / consumer は 1 回に 1 人）
//
// B23: 外部依存関係の明示と RT 保証の静的チェック
// - 本クラスは将来的に moodycamel::ConcurrentQueue への移行を想定しています。
// - 現状はカスタム実装を使用していますが、エントリのトリビアルコピー可能性を維持します。
//
// ★ v6.7 契約（進行保証）:
//   enqueue は Vyukov 型の lock-free MPMC である（producer は待たない）。
//   reclaim（consumer 側）は **1 回の呼出しにつき 1 consumer** が動く。冒頭の consumer claim は
//   `exchange` 1 回の非待機ゲートで、取れなかった呼出しは 0 を返して即座に戻る（待たない・スピンしない）。
//   したがって consumer 側は **lock-free progress を保証しない**: claim 保持者が停止すると、
//   その間の他の consumer は回収を進められない。これは意図した設計判断である。
//     - reclaim の実装は「payload を読む → epoch 判定 → dequeue → seq 解放」の順で、
//       payload の寿命は consumer の排他に依存する（seq の前後比較だけでは再利用を排除できない）。
//     - 製品の回収ドライバは 1 本（メッセージスレッドのタイマー / shutdown 経路）であり、
//       並列回収は要求していない。ゲートはキュー満杯時の同期 reclaim など想定外の同時呼出しに
//       対する安全装置であって、並列性能のための機構ではない。
//     - ゲートは deleter の実行中も保持する（スロットの寿命と解放順序を 1 か所で扱うため）。
//       deleter は DSP ノードの破棄であり短い、という前提に立つ。
//   drainAllUnsafe（shutdown 専用）は producer join 済み・consumer 1 本の前提でゲートを取らない。
//   claim を取れなかった回数は consumerClaimBusyCount() で観測できる（0 が通常運転の期待値）。
//============================================================================

#pragma once

#include "audioengine/ISRRetireLatency.h"   // ★ A(D1): 退役要求→解放完了の測定
#include "core/RetireDomain.h"              // ★ domain tag (v2.9): entry への刻印
#include "audioengine/RetirePerEntryRecorder.h"   // ★ v6.6: per-entry 計測（非 RT のみ）

#include <atomic>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <type_traits>

#include "audioengine/AtomicAccess.h"
#include "audioengine/DiagObjectRegistry.h"   // ★ WORK113 変更1: [RETIRE_RECLAIM] の共通ログ先
#include "audioengine/ISRWorldRetirementReference.h"   // ★ T1 (D98): reference observer（measurement only・D97）

enum class DeletionEntryType : uint8_t {
    Generic = 0,
    World   = 1   // ★ T1 (D86): world retirement の識別 metadata（telemetry 専用・lifetime authority ではない）
};

// ★ F1'-b (2026-10-25): 破棄の結果。deferred = 「解放せず、所有権を呼び出し側に残した」。
//   pin が残っている場合に destroyDSPCoreNode がこれを返す。void(void*) では表現できないため、
//   再試行可能な破棄（TerminalReclaimAuthority とエンジンの再試行リスト）で使う。
enum class DestroyOutcome : uint8_t {
    Destroyed = 0,   // 物理解放が完了した（以後 ptr は無効）
    Deferred  = 1    // pin 残留により解放しなかった（所有権は呼び出し側に残る）
};

// ★ F1'-b: 再試行可能な deleter。void(void*) の上位互換。
using RetryableDeleter = DestroyOutcome (*)(void*) noexcept;

// ★ WORK113 変更1: sized enqueue で運ぶメタデータ（DIAG 専用の帰属情報）。
//   DeletionEntry のフィールドにもサイズにも影響しない（別配列に置く）。
struct RetireMeta
{
    std::uint64_t ownerId { 0 };        // DSPCore の runtimeUuid（0 = 未取得）
    std::uint64_t measuredBytes { 0 };  // 計測済み帰属分（0 = 未計測）
    bool available { false };           // 供給されたか（false を 0 で埋めない）
};

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
// ★ WORK113 変更1: スロット単位 seqlock（tag 偶数=安定 / 奇数=書き込み中、64 bit・飽和）。
//   全フィールド atomic・全アクセス seq_cst。読み取りは最大 3 回で打ち切る。
struct DiagRetireMetaSlot
{
    std::atomic<std::uint64_t> tag { 0 };
    std::atomic<std::uint32_t> sequence { 0 };
    std::atomic<std::uint64_t> ownerId { 0 };
    std::atomic<std::uint64_t> measuredBytes { 0 };
    std::atomic<std::uint32_t> available { 0 };
};

struct DiagRetireMetaView
{
    std::uint64_t ownerId { 0 };
    std::uint64_t measuredBytes { 0 };
    bool available { false };
};
#endif

// DeletionEntry: 削除対象のエントリ
// B23: static_assert を通すため、std::atomic を含まずトリビアルコピー可能である必要があります。
struct DeletionEntry {
    void* ptr = nullptr;
    void (*deleter)(void*) = nullptr;
    uint64_t epoch = 0;
    DeletionEntryType type = DeletionEntryType::Generic;
    // ★ domain tag (v2.9 §2.1): enqueue 時に provider が刻印し、以降は変更しない。
    //   既定値 Unstamped は「刻印漏れ」を意味する（生成側は絶対に付けない）。
    convo::RetireDomainId domainId { convo::RetireDomainId::Unstamped };
    uint64_t publicationSequenceId{0};  // ★ P2-2: 出版-退役の因果追跡用
    uint64_t generation{0};             // ★ P2-2: generation 追跡
    // ★ 段階③ (2026-11-11, Owner 承認): 最初にreclaim走査で評価された時刻（ns・0 = 未走査）
    //   producer（enqueue）が 0 で初期化し、consumer（reclaim）が最初に 1 回だけ書く。
    //   seq の publish 後にのみ書かれるため、データ競合は無い。
    uint64_t firstScanTsNs{0};
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    size_t objectBytes{0};  // ★ work70: Retire 対象のオブジェクトバイト数（sizeof、診断のみ）
#endif
};

// B23: リアルタイム安全性のための静的チェック
static_assert(std::is_trivially_copyable_v<DeletionEntry>,
    "DeletionEntry must be trivially copyable for lock-free queue operations");
static_assert(std::is_trivially_destructible_v<DeletionEntry>,
    "DeletionEntry must be trivially destructible");
// ★ domain tag (v2.9 §2.1): 刻印の型と、サイズ・アラインメントを構成別に固定する。
//   変更前の実測（2026-11-11）: 診断 OFF = 56 / 8、診断 ON = 64 / 8。
//   domainId（1 バイト）は type の後ろのパディングに吸収され、サイズは変わらない。
static_assert(sizeof(convo::RetireDomainId) == 1, "convo::RetireDomainId must be 1 byte");
// ★ v6.7: DeletionEntry::firstScanTsNs は std::atomic_ref 経由でしか触らない。
//   そのため atomic_ref の実装要件（lock-free と required_alignment）を対象ビルドで固定する。
//   配列要素は sizeof 間隔で並ぶので、sizeof が required_alignment の倍数であることも確かめる。
static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free,
              "atomic_ref<uint64_t> must be lock-free on the target build");
static_assert(std::atomic_ref<std::uint64_t>::required_alignment <= alignof(DeletionEntry),
              "DeletionEntry alignment must satisfy atomic_ref::required_alignment");
static_assert(offsetof(DeletionEntry, firstScanTsNs) % std::atomic_ref<std::uint64_t>::required_alignment == 0,
              "DeletionEntry::firstScanTsNs must satisfy atomic_ref::required_alignment");
static_assert(sizeof(DeletionEntry) % std::atomic_ref<std::uint64_t>::required_alignment == 0,
              "every DeletionEntry in the ring must satisfy atomic_ref::required_alignment");
static_assert(alignof(DeletionEntry) == 8, "DeletionEntry alignment changed");
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
static_assert(sizeof(DeletionEntry) == 64, "DeletionEntry size changed (diagnostics ON)");
#else
static_assert(sizeof(DeletionEntry) == 56, "DeletionEntry size changed (diagnostics OFF)");
#endif
static_assert(std::atomic<size_t>::is_always_lock_free,
    "std::atomic<size_t> must be lock-free for real-time safety");
static_assert(std::atomic<uint64_t>::is_always_lock_free,
    "std::atomic<uint64_t> must be lock-free for real-time safety");

#pragma warning(push) // C4324 suppression scope begin: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
#pragma warning(disable : 4324) // Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
/**
 * DeferredDeletionQueue: 削除キュー（producer はロックフリー MPMC / consumer は 1 回に 1 人）(B9 修正版)
 *
 * Dmitry Vyukov の bounded MPMC queue アルゴリズムを採用。
 * シーケンス番号をエントリ外に配置することで、エントリ自体のトリビアルコピー可能性を確保しています。
 * enqueue（producer 側）がロックフリー MPMC であり、reclaim（consumer 側）は非待機ゲートで
 * 1 回に 1 人だけが動く（consumer 側の lock-free progress は保証しない）。
 * 進行保証の契約はファイル先頭のコメントを参照。
 */
class DeferredDeletionQueue {
public:
    DeferredDeletionQueue() noexcept {
        for (uint32_t i = 0; i < kQueueSize; ++i)
            convo::publishAtomic(sequences[i], i, std::memory_order_release); // release: enqueue/dequeue の seq acquire と HB (初期化後の最初の観測を保証)
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        // ★ WORK113 変更1: メタはヒープに置く（EpochDomain のスタック占有を増やさない）。
        //   確保失敗時は nullptr のまま＝メタ無効（0 や推定値で埋めない）。
        diagMeta_.reset(new (std::nothrow) DiagRetireMetaSlot[kQueueSize]());
#endif
    }

    // Audio Thread から呼ばれる。ロックフリー。
    // ★ domain tag (v2.9 §3.2): domain は必須引数（既定引数を設けない）。
    //   呼び出し側が必ず意図を書くため、刻印漏れはコンパイルで検出される。
    bool enqueue(void* ptr, void (*deleter)(void*), uint64_t epoch, convo::RetireDomainId domain) noexcept {
        return enqueue(ptr, deleter, epoch, DeletionEntryType::Generic, 0, 0, domain);
    }

    // Audio Thread から呼ばれる。ロックフリー。
    bool enqueue(void* ptr, void (*deleter)(void*), uint64_t epoch, DeletionEntryType type,
                 convo::RetireDomainId domain) noexcept {
        return enqueue(ptr, deleter, epoch, type, 0, 0, domain);
    }

    // ★ P2-2: publicationSequenceId + generation 付き enqueue
    bool enqueue(void* ptr, void (*deleter)(void*), uint64_t epoch, DeletionEntryType type,
                 uint64_t publicationSequenceId, uint64_t generation,
                 convo::RetireDomainId domain) noexcept {
        return enqueueImpl(ptr, deleter, epoch, type, publicationSequenceId, generation, domain, nullptr);
    }

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // ★ WORK113 変更1: メタ付き enqueue（NonRT 専用・DIAG ON のみ）。
    bool enqueueSized(void* ptr, void (*deleter)(void*), uint64_t epoch, DeletionEntryType type,
                      uint64_t publicationSequenceId, uint64_t generation,
                      convo::RetireDomainId domain, const RetireMeta& meta,
                      bool capturePublishTs = false) noexcept {
        return enqueueImpl(ptr, deleter, epoch, type, publicationSequenceId, generation, domain, &meta,
                           capturePublishTs);
    }

    // ★ WORK113 変更1: スロットのメタを読む（reclaim / head 共用・seq 照合つき）。
    [[nodiscard]] bool readMeta(std::uint32_t slot,
                                std::uint32_t expectedSequence,
                                DiagRetireMetaView& out) const noexcept {
        if (! diagMeta_)
        {
            out = DiagRetireMetaView {};
            return false;
        }

        auto& m = diagMeta_[slot & kMask];
        constexpr std::uint64_t kTagMax = std::numeric_limits<std::uint64_t>::max() - 1;

        for (int attempt = 0; attempt < 3; ++attempt) {
            const std::uint64_t s1 = convo::consumeAtomic(m.tag, std::memory_order_acquire);
            if ((s1 & 1u) != 0u || s1 >= kTagMax)      // 書き込み中、または飽和
                continue;

            const std::uint32_t seq = convo::consumeAtomic(m.sequence, std::memory_order_acquire);
            const std::uint64_t owner = convo::consumeAtomic(m.ownerId, std::memory_order_acquire);
            const std::uint64_t bytes = convo::consumeAtomic(m.measuredBytes, std::memory_order_acquire);
            const std::uint32_t avail = convo::consumeAtomic(m.available, std::memory_order_acquire);
            const std::uint64_t s2 = convo::consumeAtomic(m.tag, std::memory_order_acquire);

            if (s1 == s2 && seq == expectedSequence) {
                out.ownerId = owner;
                out.measuredBytes = bytes;
                out.available = (avail != 0u);
                return true;
            }
        }

        metaReadRetry_.fetch_add(1, std::memory_order_relaxed);
        out = DiagRetireMetaView{};
        return false;
    }

    [[nodiscard]] std::uint64_t metaReadRetryCount() const noexcept {
        return convo::consumeAtomic(metaReadRetry_, std::memory_order_acquire);
    }
#endif

private:
    bool enqueueImpl(void* ptr, void (*deleter)(void*), uint64_t epoch, DeletionEntryType type,
                     uint64_t publicationSequenceId, uint64_t generation,
                     convo::RetireDomainId domain, const RetireMeta* meta,
                     bool capturePublishTs = false) noexcept {
        uint32_t pos = convo::consumeAtomic(enqueuePos, std::memory_order_acquire); // acquire: 前回 enqueue の CAS acq_rel と HB し最新の enqueuePos を観測
        while (true) {
            auto& seq_atom = sequences[pos & kMask];
            uint32_t seq = convo::consumeAtomic(seq_atom, std::memory_order_acquire); // acquire: dequeue の seq release と HB しスロット解放を観測
            // kQueueSize(=4096) ≪ INT32_MAX により int32_t 減算で安全。
            int32_t diff = static_cast<int32_t>(static_cast<uint32_t>(seq - pos));

            if (diff == 0) {
                if (convo::compareExchangeAtomic(enqueuePos,
                                                 pos,
                                                 static_cast<uint32_t>(pos + 1),
                                                 std::memory_order_acq_rel,  // 成功時 acq_rel: acquire で dequeue release と HB; release で次回 enqueue acquire と HB
                                                 std::memory_order_acquire)) { // 失敗時 acquire: 最新 enqueuePos を観測して再試行
                    auto& entry = ringBuffer[pos & kMask];
                    entry.ptr = ptr;
                    entry.deleter = deleter;
                    entry.epoch = epoch;
                    entry.type = type;
                    entry.domainId = domain;   // ★ domain tag: enqueue 時に刻印（以降不変）
                    entry.publicationSequenceId = publicationSequenceId;
                    entry.generation = generation;
                    firstScanRef (entry).store (0, std::memory_order_relaxed);   // ★ 段階③: スロット再利用時の残留を防ぐ（seq 公開前）
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
                    // ★ WORK113 変更1: メタは seq の publish より前に書く（読み手は seq の acquire で観測）。
                    if (meta != nullptr)
                        writeMeta(pos & kMask, pos + 1, *meta);
#endif
                    if (capturePublishTs)
                    {
                        // ★ v6.6 2.1: 公開直前の代理値（非 RT のみ）。計測が無効なら触らない。
                        if (auto* snap = convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire))
                            convo::publishAtomic (snap->slots[pos & kMask].publishedTsNs,
                                                  steadyNowNs(), std::memory_order_relaxed);
                    }
                    convo::publishAtomic(seq_atom, pos + 1, std::memory_order_release); // release: dequeue の seq acquire と HB しエントリ書き込み完了を公知
                    return true;
                }
            } else if (diff < 0) {
                return false; // Full
            } else {
                pos = convo::consumeAtomic(enqueuePos, std::memory_order_acquire); // acquire: CAS 失敗後 retry — 最新 enqueuePos を再観測
            }
        }
    }

public:

    // ★ v6.7: per-entry の初回評価値を置く領域を確保する（計測が無効なら何もしない＝0 B・0 追加処理）。
    //   呼出しはオブジェクト構築直後の 1 回だけ（非 RT）。reclaim / enqueue の経路では確保しない。
    void preparePerEntryMeasurement() noexcept
    {
        if (convo::isr::RetirePerEntryRecorder::instance() != nullptr)
            (void) ensurePerEntryScan();
    }

    [[nodiscard]] bool perEntryMeasurementAllocated() const noexcept
    {
        return convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire) != nullptr;
    }

    // 初回評価を確定した回数（計測が有効なときだけ意味を持つ）。
    // 同じ head を複数 consumer が同時に評価しても、この値は 1 件につき 1 しか増えない。
    [[nodiscard]] std::uint64_t firstScanCaptureWins() const noexcept
    {
        auto* snap = convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire);
        return (snap != nullptr) ? snap->captureWins.load (std::memory_order_relaxed) : 0u;
    }

    // キュー容量（テストと診断のため公開）。
    [[nodiscard]] static constexpr std::uint32_t capacity() noexcept { return kQueueSize; }

    // consumer claim を取れなかった回数（プロセス全体・単調増加）。
    // 製品の通常運転は回収ドライバが 1 本なので 0 のままである。
    [[nodiscard]] static std::uint64_t consumerClaimBusyCount() noexcept
    {
        return consumerClaimBusyCount_.load (std::memory_order_relaxed);
    }

    // 内訳（reclaim / peekHead）。
    [[nodiscard]] static std::uint64_t consumerClaimBusyReclaim() noexcept
    {
        return consumerClaimBusyReclaim_.load (std::memory_order_relaxed);
    }

    [[nodiscard]] static std::uint64_t consumerClaimBusyPeek() noexcept
    {
        return consumerClaimBusyPeek_.load (std::memory_order_relaxed);
    }

#if defined(CONVOPEQ_PER_ENTRY_TEST_SEAMS)
    // ── テスト専用の継ぎ目（製品ビルドには存在しない）──────────────────────────
    // consumer claim を外から取る／返す（評価中の排他を決定的に検証するため）。
    // 製品ビルドに露出させない: 取得したまま解放しないと以降の reclaim が止まり、
    // 保持中に解放すれば排他条件そのものを壊せるため。
    [[nodiscard]] bool tryClaimConsumerForTest() noexcept
    {
        return tryClaimConsumer (consumerClaim_, ClaimUser::Reclaim);
    }

    void releaseConsumerClaimForTest() noexcept
    {
        convo::publishAtomic (consumerClaim_, false, std::memory_order_release);
    }

    struct FirstScanPairView
    {
        std::uint32_t seq { 0 };
        bool confirmed { false };
        std::uint64_t minReaderEpoch { 0 };
        std::uint64_t currentEpoch { 0 };
        bool valid { false };
    };

    // スロットに載っている付随値をそのまま読む（判定はしない）。
    [[nodiscard]] bool readFirstScanPairForTest (std::uint32_t slotIndex,
                                                 FirstScanPairView& out) const noexcept
    {
        auto* snap = convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire);
        if (snap == nullptr)
            return false;

        auto& s = snap->slots[slotIndex & kMask];
        const std::uint64_t stamp = convo::consumeAtomic (s.stamp, std::memory_order_acquire);
        out.seq = static_cast<std::uint32_t> (stamp >> 1);
        out.confirmed = ((stamp & 1ull) != 0ull);
        out.minReaderEpoch = s.minReaderEpoch.load (std::memory_order_relaxed);
        out.currentEpoch = s.currentEpoch.load (std::memory_order_relaxed);
        out.valid = s.currentEpochValid.load (std::memory_order_relaxed) != 0;
        return true;
    }

    // 初回評価を確定した直後に呼ばれるフック（テストが consumer を決定的に停止させる）。
    static void setCapturePauseHookForTest (void (*hook)()) noexcept
    {
        convo::publishAtomic (capturePauseHook_, hook, std::memory_order_release);
    }
#endif

    // Message Thread / Timer から呼ばれる。
    uint32_t reclaim(uint64_t minReaderEpoch,
                     uint64_t currentEpochAtScan = 0,
                     bool currentEpochValid = false,
                     convo::RetireDomainId domain = convo::RetireDomainId::Unknown) {
        // ★ v6.7: 評価から seq 解放までを 1 つの claim で覆う。取れなければ何もしない
        //   （別 consumer が同じ head を評価中）。これにより payload の読み取り中に
        //   他の consumer が dequeue してスロットを再利用することがない。
        if (! tryClaimConsumer (consumerClaim_, ClaimUser::Reclaim))
            return 0;

        ConsumerClaimGuard claim (consumerClaim_);

        // ★ kMaxScan / scanned は現在の実装ではループの上限として機能していない
        //   （先頭が reclaim 不可の場合は即 break するため）。
        //   将来 FIFO 逆転への先読みスキャンを再実装する場合に再利用可能。
        constexpr int kMaxScan = 1024;
        uint32_t deqPos = convo::consumeAtomic(dequeuePos, std::memory_order_acquire); // acquire: 前回 dequeue の CAS release と HB し最新の dequeuePos を観測
        uint32_t scanPos = deqPos;
        int scanned = 0;
        uint32_t reclaimed = 0;  // ★ A-1: 解放件数カウンタ
        // ★ v6.6 3: 走査 1 回につき時刻取得は 1 回。firstScanTs と safety sample で同じ値を使う。
        const uint64_t scanStartTsNs = steadyNowNs();

        // ★ v6.6 5.5: reclaim の呼出しごとに 1 件。queue が空でも記録する。
        //   domain は呼出し元（EpochDomain）が渡す値をそのまま使う。
        if (auto* perEntry = convo::isr::RetirePerEntryRecorder::instance())
        {
            convo::isr::PerSampleRecord sample;
            sample.tsNs = scanStartTsNs;
            sample.minReaderEpoch = minReaderEpoch;
            sample.currentEpoch = currentEpochAtScan;
            sample.currentEpochValid = currentEpochValid ? 1u : 0u;
            switch (domain)
            {
                case convo::RetireDomainId::EngineISR:
                    sample.domain = static_cast<std::uint8_t> (
                        convo::isr::PerEntryDomain::EngineISR); break;
                case convo::RetireDomainId::EQ:
                    sample.domain = static_cast<std::uint8_t> (
                        convo::isr::PerEntryDomain::EQ); break;
                case convo::RetireDomainId::Unknown:
                    sample.domain = static_cast<std::uint8_t> (
                        convo::isr::PerEntryDomain::Unknown); break;
                default:
                    sample.domain = static_cast<std::uint8_t> (
                        convo::isr::PerEntryDomain::Unstamped); break;
            }
            sample.scanThread = static_cast<std::uint8_t> (
                convo::isr::RetirePerEntryRecorder::scanThread());

            // 先頭の有無と epoch（キューは requestId を持たないため headId は不明）。
            const uint32_t headPos = convo::consumeAtomic(dequeuePos, std::memory_order_acquire);
            const uint32_t headSeq = convo::consumeAtomic(sequences[headPos & kMask],
                                                          std::memory_order_acquire);
            if (static_cast<int32_t>(static_cast<uint32_t>(headSeq - (headPos + 1))) == 0)
            {
                sample.headPresent = 1u;
                sample.headId = 0xFFFFFFFFFFFFFFFFull;
                sample.headEpoch = ringBuffer[headPos & kMask].epoch;
            }

            perEntry->recordSample (sample);
        }

        while (scanned < kMaxScan) {
            auto& seq_atom = sequences[scanPos & kMask];
            const uint32_t seq = convo::consumeAtomic(seq_atom, std::memory_order_acquire); // acquire: enqueue の seq release と HB しエントリ書き込み完了を観測
            const int32_t diff = static_cast<int32_t>(static_cast<uint32_t>(seq - (scanPos + 1)));

            if (diff != 0) {
                break; // Empty
            }

            auto& entry = ringBuffer[scanPos & kMask];
            // ★ 段階③ / v6.7: この entry を最初に reclaim 走査で評価した時刻を一度だけ確定する。
            //
            //   アクセス規則（計測の有効・無効・領域の確保失敗のすべてで同じ）:
            //     1. entry.firstScanTsNs は atomic_ref 経由でのみ触る（DeletionEntry は POD のまま）。
            //     2. 0 → scanStartTsNs の compare_exchange に成功した 1 人だけが「初回評価者」である。
            //        値が 0 から非 0 に変わるため、同じ CAS を 2 人が同時に成功させることはできない。
            //     3. 敗者は CAS が expected に書き戻した既存値を acquire でそのまま受け取る。
            //        独自の時刻を書かない（書けば「初回」の意味が壊れる）。
            //     4. 初回評価者は、計測が有効なら付随値（minReader / currentEpoch）をスロットへ書き、
            //        最後に stamp（seq 付き）を release で公開する。
            //     5. 読み手は stamp が自分の seq と一致するときだけ付随値を読む。一致しなければ
            //        「未確定」として扱う（currentEpochValid = false）。推定値は入れない。
            const bool perEntryOn =
                convo::isr::RetirePerEntryRecorder::instance() != nullptr;
            std::uint64_t scanFirstScanTs = 0;
            {
                auto firstScan = firstScanRef (entry);
                std::uint64_t expectedTs = 0;
                if (convo::compareExchangeAtomicRef (firstScan, expectedTs, scanStartTsNs,
                                                     std::memory_order_acq_rel,
                                                     std::memory_order_acquire))
                {
                    scanFirstScanTs = scanStartTsNs;   // 初回評価者
                    if (perEntryOn)
                    {
                        if (auto* snap = convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire))
                        {
                            snap->captureWins.fetch_add (1, std::memory_order_relaxed);
                            auto& slot = snap->slots[scanPos & kMask];
                            slot.minReaderEpoch.store (minReaderEpoch, std::memory_order_relaxed);
                            slot.currentEpoch.store (currentEpochAtScan, std::memory_order_relaxed);
                            convo::publishAtomic (slot.currentEpochValid,
                                                  currentEpochValid ? 1u : 0u,
                                                  std::memory_order_relaxed);
                            convo::publishAtomic (slot.stamp, captureStampOf (seq), std::memory_order_release);
                        }
                    }

                    invokeCapturePauseHook();   // テスト専用（製品では空）
                }
                else
                {
                    scanFirstScanTs = expectedTs;      // 先行の初回評価者が確定した値
                }
            }
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
            // ★ WORK113 変更1: メタは CAS 前に複写する（CAS 成功後はスロットが再利用され得る）。
            DiagRetireMetaView meta {};
            const bool metaOk = readMeta(scanPos & kMask, seq, meta);
            const std::uint64_t scanTsNs = scanFirstScanTs;
#endif
            bool canDelete = false;

            if (isOlder(entry.epoch, minReaderEpoch)) {
                canDelete = true;
            }

            // FIFO を維持するため、現在の dequeue 先頭と一致した時だけ削除する。
            if (canDelete && scanPos == deqPos) {
                if (convo::compareExchangeAtomic(dequeuePos,
                                                 deqPos,
                                                 static_cast<uint32_t>(deqPos + 1),
                                                 std::memory_order_release,  // 成功時 release: 次回 dequeue/drainAllUnsafe の acquire と HB しスロット解放を公知
                                                 std::memory_order_acquire)) { // 失敗時 acquire: 最新 dequeuePos を観測して再試行
                    if (entry.deleter && entry.ptr) {
                        const auto entryType = entry.type;   // deleter 実行後に entry がクリアされるため事前保持
                        // ★ v6.6 2.1: 実際に取り出す時にだけ読む（走査のたびに消すと、
                        //   回収されなかった entry の時刻を失う）。読み終えたら 0 に戻し、
                        //   次の occupant が RT（時刻を書かない）でも古い値を拾わないようにする。
                        std::uint64_t scanMinReader = 0;
                        std::uint64_t scanCurrentEpoch = 0;
                        bool scanCurrentEpochValid = false;
                        std::uint64_t entryPublishedTs = 0;
                        if (perEntryOn)
                        {
                            if (auto* snap = convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire))
                            {
                                auto& slot = snap->slots[scanPos & kMask];
                                if (convo::consumeAtomic (slot.stamp, std::memory_order_acquire) == captureStampOf (seq))
                                {
                                    scanMinReader = slot.minReaderEpoch.load (std::memory_order_relaxed);
                                    scanCurrentEpoch = slot.currentEpoch.load (std::memory_order_relaxed);
                                    scanCurrentEpochValid =
                                        slot.currentEpochValid.load (std::memory_order_relaxed) != 0;
                                }
                                // 公開時刻は読んだら 0 に戻す（次の occupant が RT でも古い値を拾わない）。
                                entryPublishedTs = convo::exchangeAtomic (slot.publishedTsNs, 0, std::memory_order_acq_rel);
                            }
                        }
                        convo::isr::RetireLatencyRecorder::instance().recordSafe (entry.ptr);   // ★ A(D1): epoch 安全到達
                        convo::isr::RetireLatencyRecorder::instance().recordComplete (
                            entry.ptr, convo::isr::RetireLatencyRecorder::Path::Queue,
                            entry.domainId,   // ★ domain tag: entry の刻印をそのまま記録
                            scanFirstScanTs,   // ★ v6.7: 初回評価時の値（snapshot 優先）
                            false,
                            entryPublishedTs,
                            scanMinReader,      // ★ 初回評価時の値（完了時ではない）
                            scanCurrentEpoch,
                            scanCurrentEpochValid,
                            static_cast<std::uint8_t> (
                                convo::isr::RetirePerEntryRecorder::scanThread()));
                        entry.deleter(entry.ptr);
                        // ★ T1 (D86): type==World の terminal deleter 実行後 → world 破棄観測（release observation・案 B）。
                        //   telemetry 識別 metadata のみ・lifetime authority にしない（D86 非交渉条件 2）。
                        if (entryType == DeletionEntryType::World)
                        {
                            convo::fetchAddAtomic(worldReclaimCount_, std::uint64_t{1}, std::memory_order_acq_rel);
                            // ★ T1 (D98): reference observer に release event を通知（event-driven・D95 固定点 4・
                            //   terminalization 成功後・例外/所有権変更/reclaim 再試行なし・D97）。
                            if (referenceObserver_ != nullptr)
                                referenceObserver_->onRelease();
                        }
                    }
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
                    {
                        // ★ WORK113 変更1: 解放の帰属を 1 行で残す（メタが無ければ na と明示）。
                        char line[360];
                        const double ageMs = (scanTsNs != 0)
                            ? static_cast<double>(steadyNowNs() - scanTsNs) / 1.0e6
                            : 0.0;
                        if (metaOk && meta.available)
                            std::snprintf(line, sizeof(line),
                                "[RETIRE_RECLAIM] slot=%u seq=%u epoch=%llu domain=%u type=%u gen=%llu "
                                "owner=%llu bytes=%llu ageMs=%.3f result=destroyed",
                                static_cast<unsigned>(scanPos & kMask),
                                static_cast<unsigned>(seq),
                                static_cast<unsigned long long>(entry.epoch),
                                static_cast<unsigned>(entry.domainId),
                                static_cast<unsigned>(entry.type),
                                static_cast<unsigned long long>(entry.generation),
                                static_cast<unsigned long long>(meta.ownerId),
                                static_cast<unsigned long long>(meta.measuredBytes),
                                ageMs);
                        else
                            std::snprintf(line, sizeof(line),
                                "[RETIRE_RECLAIM] slot=%u seq=%u epoch=%llu domain=%u type=%u gen=%llu "
                                "owner=na bytes=na ageMs=%.3f result=destroyed",
                                static_cast<unsigned>(scanPos & kMask),
                                static_cast<unsigned>(seq),
                                static_cast<unsigned long long>(entry.epoch),
                                static_cast<unsigned>(entry.domainId),
                                static_cast<unsigned>(entry.type),
                                static_cast<unsigned long long>(entry.generation),
                                ageMs);
                        convo::diag::registry().emitLine(line);
                    }
#endif
                    ++reclaimed;  // ★ A-1: 実際に解放した件数をカウント
                    entry.ptr = nullptr;
                    entry.deleter = nullptr;
                    entry.type = DeletionEntryType::Generic;
                    convo::publishAtomic(seq_atom, scanPos + kQueueSize, std::memory_order_release); // release: enqueue の seq acquire と HB しスロット再利用可能を公知

                    ++deqPos;        // [BUG-03] dequeuePos の新値 (deqPos+1) に追従
                    scanPos = deqPos;
                    scanned = 0;
                } else {
                    deqPos = convo::consumeAtomic(dequeuePos, std::memory_order_acquire); // acquire: CAS 失敗後の再観測 — 最新 dequeuePos を取得
                    scanPos = deqPos;
                    scanned = 0;
                }
            } else {
                // ★ 先頭エントリが削除不可 → FIFO順序のため即座に脱出
                //   後続エントリが reclaimable でも FIFO を破って削除することはできない。
                break;
            }
        }
        return reclaimed;  // ★ A-1: 解放件数を返す
    }

    // ★ v6.6 2.1: 非 RT 経路専用。公開時刻の代理値を並列配列へ記録する。
    //   RT 経路（enqueueRetireRt）はこの API を使わない（時刻取得も store もしない）。
    bool enqueueMeasured(void* ptr, void (*deleter)(void*), uint64_t epoch,
                         DeletionEntryType type, convo::RetireDomainId domain) noexcept {
        // 計測が無効なら時刻取得も store もしない（従来の enqueue と同じ経路）。
        const bool capture = convo::isr::RetirePerEntryRecorder::instance() != nullptr;
        return enqueueImpl(ptr, deleter, epoch, type, 0, 0, domain, nullptr, capture);
    }

    // Shutdown 専用: epoch 判定を無視して全エントリを回収する。
    void drainAllUnsafe() {
        uint32_t pos = convo::consumeAtomic(dequeuePos, std::memory_order_acquire); // acquire: 前回 dequeue の CAS release と HB し最新 dequeuePos を観測
        while (true) {
            auto& seq_atom = sequences[pos & kMask];
            uint32_t seq = convo::consumeAtomic(seq_atom, std::memory_order_acquire); // acquire: enqueue の seq release と HB しエントリ書き込み完了を確認
            int32_t diff = static_cast<int32_t>(static_cast<uint32_t>(seq - (pos + 1)));

            if (diff == 0) {
                auto& entry = ringBuffer[pos & kMask];
                if (convo::compareExchangeAtomic(dequeuePos,
                                                 pos,
                                                 static_cast<uint32_t>(pos + 1),
                                                 std::memory_order_acq_rel,  // 成功時 acq_rel: acquire で enqueue acq_rel と HB; release で次回ドレインの acquire と HB
                                                 std::memory_order_acquire)) { // 失敗時 acquire: 最新 dequeuePos を観測して retry
                    if (entry.deleter && entry.ptr) {
                        const auto entryType = entry.type;   // deleter 実行後に entry がクリアされるため事前保持
                        convo::isr::RetireLatencyRecorder::instance().recordComplete (
                            entry.ptr, convo::isr::RetireLatencyRecorder::Path::DrainAll,
                            entry.domainId,   // ★ domain tag: entry の刻印をそのまま記録
                            convo::consumeAtomicRef (firstScanRef (entry), std::memory_order_acquire));   // ★ A(D1)
                        entry.deleter(entry.ptr);
                        // ★ T1 (D86): type==World の terminal deleter 実行後 → world 破棄観測（shutdown drain 含む）。
                        if (entryType == DeletionEntryType::World)
                        {
                            convo::fetchAddAtomic(worldReclaimCount_, std::uint64_t{1}, std::memory_order_acq_rel);
                            // ★ T1 (D98): reference observer に release event を通知（shutdown drain 含む・D95 固定点 3）。
                            if (referenceObserver_ != nullptr)
                                referenceObserver_->onRelease();
                        }
                    }
                    entry.ptr = nullptr;
                    entry.deleter = nullptr;
                    entry.type = DeletionEntryType::Generic;
                    convo::publishAtomic(seq_atom, pos + kQueueSize, std::memory_order_release); // release: 次の enqueue の seq acquire と HB しスロット再利用可能を公知
                    pos++;
                }
            } else {
                break; // Empty
            }
        }
    }

    [[nodiscard]] uint32_t sizeApprox() const noexcept
    {
        const uint32_t enq = convo::consumeAtomic(enqueuePos, std::memory_order_acquire);
        const uint32_t deq = convo::consumeAtomic(dequeuePos, std::memory_order_acquire);
        return static_cast<uint32_t>(enq - deq);
    }

    // ★ AC_DIAG (2026-11-13, Owner 承認 A/C): 先頭 entry の読み取り専用スナップショット。
    //   キューを変更しない（dequeue しない・CAS しない・ロックしない）。POD のコピーのみ。
    //
    //   整合性: Vyukov の bounded MPMC では「slot の seq == pos + 1」が
    //   「producer が書き込みを終えて publish 済み」を意味する（reclaim() の Empty 判定と同じ式）。
    //   コピー中に slot が解放→再利用されると seq が変わるため、コピー後に seq と dequeuePos を
    //   読み直し、変化していれば false（＝推定しない）を返す。ABA は 4096 回の周回が必要で、
    //   shutdown 時（producer join 済み・consumer は 1 本）には成立しない。
    //
    //   ★ C3-D (2026-11-13, Owner 承認): head identity の 3 要素を out 引数で返す。
    //     identity = (slotIndex, sequence, epoch)。slotIndex と sequence は「同じ物理 entry か」の
    //     判定に使う（epoch だけでは同一性を保証できない）。**失敗時は out 引数を一切書かない**
    //     （推定値を返さない契約）。epoch/type/domain で identity を代用してはならない。
    // ★ 2026-12-01: const ではない。consumer claim を取り、firstScanTsNs を atomic_ref で
    //   読む（atomic_ref は const 参照を取れない）。以前は const にして const_cast で
    //   const 性を落としていたが、契約が型に出ないため非 const にした。
    [[nodiscard]] bool peekHead(DeletionEntry& out,
                                uint32_t& slotIndex,
                                uint32_t& sequence) noexcept
    {
        // ★ v6.7: 診断でも payload を読むため、consumer と同じ claim を取る。
        //   取れなければ「観測できなかった」として false を返す（推定値は出さない）。
        if (! tryClaimConsumer (consumerClaim_, ClaimUser::Peek))
            return false;
        ConsumerClaimGuard claim (consumerClaim_);

        const uint32_t pos = convo::consumeAtomic(dequeuePos, std::memory_order_acquire);
        const uint32_t idx = pos & kMask;
        const uint32_t seqBefore = convo::consumeAtomic(sequences[idx], std::memory_order_acquire);
        if (static_cast<int32_t>(static_cast<uint32_t>(seqBefore - (pos + 1))) != 0)
            return false;                       // 空、または未 publish

        // POD コピー（ポインタは辿らない）。firstScanTsNs だけは atomic_ref 経由で読む。
        DeletionEntry& src = ringBuffer[idx];
        DeletionEntry snapshot {};
        snapshot.ptr = src.ptr;
        snapshot.deleter = src.deleter;
        snapshot.epoch = src.epoch;
        snapshot.type = src.type;
        snapshot.domainId = src.domainId;
        snapshot.publicationSequenceId = src.publicationSequenceId;
        snapshot.generation = src.generation;
        snapshot.firstScanTsNs = convo::consumeAtomicRef (firstScanRef (src), std::memory_order_acquire);
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
        snapshot.objectBytes = src.objectBytes;
#endif

        const uint32_t seqAfter = convo::consumeAtomic(sequences[idx], std::memory_order_acquire);
        const uint32_t posAfter = convo::consumeAtomic(dequeuePos, std::memory_order_acquire);
        if (seqAfter != seqBefore || posAfter != pos)
            return false;                       // コピー中に上書き・破棄された → 値を出さない

        out = snapshot;
        slotIndex = idx;
        sequence = seqBefore;
        return true;
    }

    // ★ P1-7: 最大滞留時間 (us) 追跡
    [[nodiscard]] uint64_t getMaxRetireAgeUs() const noexcept {
        return convo::consumeAtomic(maxRetireAgeUs_, std::memory_order_acquire);
    }

    void updateMaxRetireAge(uint64_t ageUs) noexcept {
        uint64_t current = convo::consumeAtomic(maxRetireAgeUs_, std::memory_order_acquire);
        while (ageUs > current) {
            if (convo::compareExchangeAtomic(maxRetireAgeUs_, current, ageUs,
                    std::memory_order_acq_rel, std::memory_order_acquire))
                break;
        }
    }

    void clearMaxRetireAge() noexcept {
        convo::publishAtomic(maxRetireAgeUs_, static_cast<uint64_t>(0), std::memory_order_release);
    }

    // ★ T1 (D86): type==World の terminal deleter 実行数（world 物理破棄数・累積・monotonic）。
    //   release observation（案 B）の一次情報源。sampler（Non-RT）が読み取る（D83.2 責務分離）。
    [[nodiscard]] uint64_t worldReclaimCount() const noexcept {
        return convo::consumeAtomic(worldReclaimCount_, std::memory_order_acquire);
    }

    // ★ T1 (D98): reference observer 設定（non-owning・一方向依存・AudioEngine を逆参照しない）。
    void setReferenceObserver(convo::isr::WorldRetirementReferenceObserver* observer) noexcept
    {
        referenceObserver_ = observer;
    }

    // ★ WORK113 Queue Lifetime: 隔離（自己参照で寿命を保つ・移送時の追加確保なし）。
    //   quarantineQueue() だけが書き、公開後は next を変更しない（append-only）。
    std::shared_ptr<DeferredDeletionQueue> quarantineSelfRef_;
    std::atomic<bool> quarantineEnqueued_ { false };
    std::atomic<DeferredDeletionQueue*> quarantineNext_ { nullptr };

private:
    static inline bool isOlder(uint64_t a, uint64_t b) noexcept
    {
        return static_cast<int64_t>(a - b) < 0;
    }

    // ★ 段階③: RetireLatencyRecorder::nowNs() と同じ時計（steady_clock）。
    //   firstScanTs と enqueueTs / safeTs を同一基準で比較するため必須。
    static inline uint64_t steadyNowNs() noexcept
    {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }

#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // ★ WORK113 変更1: メタの書き込み（単一 writer・seq_cst・64 bit tag）。
    //   tag が飽和域に入ったら奇数固定にして、以後の読み取りを unavailable にする。
    void writeMeta(std::uint32_t slot, std::uint32_t sequence, const RetireMeta& meta) noexcept
    {
        if (! diagMeta_)
            return;   // 確保失敗時はメタ無効（読む側も unavailable を返す）

        auto& m = diagMeta_[slot & kMask];
        constexpr std::uint64_t kTagMax = std::numeric_limits<std::uint64_t>::max() - 1;
        const std::uint64_t t = convo::consumeAtomic(m.tag, std::memory_order_acquire);

        if (t >= kTagMax)
        {
            convo::publishAtomic(m.available, 0u, std::memory_order_release);
            convo::publishAtomic(m.tag, std::numeric_limits<std::uint64_t>::max(), std::memory_order_release);
            return;
        }

        convo::publishAtomic(m.tag, t + 1, std::memory_order_release);          // 奇数: 書き込み中
        convo::publishAtomic(m.sequence, sequence, std::memory_order_release);
        convo::publishAtomic(m.ownerId, meta.ownerId, std::memory_order_release);
        convo::publishAtomic(m.measuredBytes, meta.measuredBytes, std::memory_order_release);
        convo::publishAtomic(m.available, meta.available ? 1u : 0u, std::memory_order_release);
        convo::publishAtomic(m.tag, t + 2, std::memory_order_release);          // 偶数: 安定
    }
#endif

    static constexpr uint32_t kQueueSize = 4096;
    static constexpr uint32_t kMask = kQueueSize - 1;

    // ★ v6.6 2.1: 公開時刻の代理値（キュー物理スロットと同番）。非 RT の enqueue だけが書き、
    //   consumer は seq の acquire 後に読む。スロット再利用は seq の release で公知されるため、
    //   読み書きが同じ世代のスロットで重なることはない。


    // ★ v6.7: 初回評価の付随値。計測が有効なときだけヒープに確保する（通常運転では 0 B）。
    //   時刻そのものは entry.firstScanTsNs（atomic_ref）にあり、ここには「その時刻と対になる
    //   epoch の組」だけを置く。stamp は (seq << 1) | 1 で、スロットが再利用されると seq が
    //   変わるため消去は不要である。consumer は claim で 1 人に絞られるが、読み手が前の
    //   occupant の組を拾わないよう stamp の照合は残す。
    struct PerEntryScanSlot
    {
        std::atomic<std::uint64_t> stamp { 0 };          // (seq << 1) | captured
        std::atomic<std::uint64_t> minReaderEpoch { 0 };
        std::atomic<std::uint64_t> currentEpoch { 0 };
        std::atomic<std::uint8_t>  currentEpochValid { 0 };
        std::atomic<std::uint64_t> publishedTsNs { 0 };  // 非 RT の producer だけが書く
    };

    struct PerEntryScanSnapshot
    {
        std::atomic<std::uint64_t> captureWins { 0 };    // 初回評価を確定した回数（診断）
        std::array<PerEntryScanSlot, kQueueSize> slots;
    };

    // 計測領域のサイズ契約（summary と報告書の数値の根拠）。
    static_assert (sizeof (PerEntryScanSlot) == 40, "per-entry scan slot must stay 40 B");
    static_assert (sizeof (PerEntryScanSnapshot) == 163848, "per-entry scan block must stay 163848 B");

    // ★ v6.7: firstScanTsNs の唯一のアクセス規則。
    //   全モード（計測の有効・無効・領域の確保失敗）で atomic_ref 経由にする。
    //   DeletionEntry 自体はトリビアルコピー可能のまま（atomic を埋め込まない）。
    // 書き手（enqueue）も読み手（reclaim / peekHead）も同じ規則で触る。
    // atomic_ref は const 参照を取れない（C++20 の仕様）ため、観測経路も非 const 参照で受ける。
    // そのため peekHead は const ではなく、リング要素を const 化しない。
    static std::atomic_ref<std::uint64_t> firstScanRef (DeletionEntry& entry) noexcept
    {
        return std::atomic_ref<std::uint64_t> (entry.firstScanTsNs);
    }

    static constexpr std::uint64_t captureStampOf (std::uint32_t seq) noexcept
    {
        return (static_cast<std::uint64_t> (seq) << 1) | 1ull;
    }

    std::atomic<PerEntryScanSnapshot*> perEntryScan_ { nullptr };

    // 計測が有効なときだけ確保する。呼出しは構築時（非 RT）に限る＝reclaim 経路では確保しない。
    PerEntryScanSnapshot* ensurePerEntryScan() noexcept
    {
        auto* existing = convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire);
        if (existing != nullptr)
            return existing;

        auto* block = new (std::nothrow) PerEntryScanSnapshot();
        if (block == nullptr)
            return nullptr;

        PerEntryScanSnapshot* expected = nullptr;
        if (! convo::compareExchangeAtomic (perEntryScan_, expected, block,
                                            std::memory_order_acq_rel,
                                            std::memory_order_acquire))
        {
            delete block;   // 負けた側は解放する（記録は勝者の 1 個だけを使う）
            return expected;
        }
        return block;
    }

    // ★ v6.7: consumer の排他。実測（R7）で、payload を読む前に dequeue の排他を取っていないため、
    //   別 consumer が先に dequeue してスロットが再利用されると、残った consumer の payload 読み取りが
    //   新 occupant の書き込みと競合し得ることが分かった。スロットの寿命は「consumer が
    //   seq を解放するまで」なので、評価から解放までを 1 つの claim で覆う。
    //   待たない（取れなければその呼出しは何もしない）。ロックでもスピンでもない。
    std::atomic<bool> consumerClaim_ { false };

    class ConsumerClaimGuard
    {
    public:
        explicit ConsumerClaimGuard (std::atomic<bool>& flag) noexcept : flag_ (flag) {}
        ~ConsumerClaimGuard() { convo::publishAtomic (flag_, false, std::memory_order_release); }
        ConsumerClaimGuard (const ConsumerClaimGuard&) = delete;
        ConsumerClaimGuard& operator= (const ConsumerClaimGuard&) = delete;

    private:
        std::atomic<bool>& flag_;
    };

    // claim を使う経路（失敗回数の内訳を残すため）。
    enum class ClaimUser : std::uint8_t { Reclaim = 0, Peek = 1 };

    // 取れたら true。取れなければ false（他の consumer が評価中）。
    [[nodiscard]] static bool tryClaimConsumer (std::atomic<bool>& flag,
                                                ClaimUser user) noexcept
    {
        if (convo::exchangeAtomic (flag, true, std::memory_order_acquire))
        {
            consumerClaimBusyCount_.fetch_add (1, std::memory_order_relaxed);
            if (user == ClaimUser::Reclaim)
                consumerClaimBusyReclaim_.fetch_add (1, std::memory_order_relaxed);
            else
                consumerClaimBusyPeek_.fetch_add (1, std::memory_order_relaxed);
            return false;
        }
        return true;
    }

    // claim を取れなかった回数（プロセス全体・reclaim と peekHead の合計）。通常運転の期待値は 0。
    static inline std::atomic<std::uint64_t> consumerClaimBusyCount_ { 0 };
    static inline std::atomic<std::uint64_t> consumerClaimBusyReclaim_ { 0 };
    static inline std::atomic<std::uint64_t> consumerClaimBusyPeek_ { 0 };

#if defined(CONVOPEQ_PER_ENTRY_TEST_SEAMS)
    static inline std::atomic<void (*)()> capturePauseHook_ { nullptr };

    static void invokeCapturePauseHook() noexcept
    {
        if (auto* hook = convo::consumeAtomic (capturePauseHook_, std::memory_order_acquire))
            hook();
    }
#else
    // 製品ビルドでは何もしない（空の inline 関数に最適化される）。
    static void invokeCapturePauseHook() noexcept {}
#endif

    alignas(64) std::array<DeletionEntry, kQueueSize> ringBuffer;
    alignas(64) std::array<std::atomic<uint32_t>, kQueueSize> sequences;
    alignas(64) std::atomic<uint32_t> enqueuePos{0};
    alignas(64) std::atomic<uint32_t> dequeuePos{0};
    alignas(64) std::atomic<uint64_t> maxRetireAgeUs_{0};
    alignas(64) std::atomic<uint64_t> worldReclaimCount_{0};  // ★ T1: world 破棄観測カウンタ（telemetry のみ）
    convo::isr::WorldRetirementReferenceObserver* referenceObserver_ = nullptr;  // ★ T1 (D98): non-owning（measurement only）
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
    // ★ WORK113 変更1: サイドテーブル（4096 × 40 B ≒ 160 KB・DIAG ON のみ）。
    //   EpochDomain のスタック占有を増やさないためヒープに置く（構築は NonRT）。
    //   DeletionEntry のサイズ契約（64 / 56）には影響しない。
    std::unique_ptr<DiagRetireMetaSlot[]> diagMeta_;
    // 試行回数は診断専用であり、const の readMeta() から更新するため static にする
    // （mutable は lint AE-011 で禁止。インスタンス横連の合計値でも診断には十分）。
    static inline std::atomic<std::uint64_t> metaReadRetry_ { 0 };
#endif
};
#pragma warning(pop) // C4324 suppression scope end: Intentional alignas padding for cache-line isolation / alignas による意図的なパディングを許容
