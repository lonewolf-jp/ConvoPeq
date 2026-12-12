# atomic dot-call 81 件の修正計画（別課題）

- 作成: 2026-11-25 19:40
- 対象: `impl/per-entry-20261125`（HEAD `6d8b1e3a`）
- 位置づけ: **計画のみ**。`src/` は変更していない。実施は別承認。
- 検出: `pwsh -File .github/scripts/check-src-atomic-dotcall.ps1` → `Strict atomic dot-call violations detected: 81`（exit 1）
- 関連: `doc/work113/20261125-1830_段階1実装/report.md`（段階 1 は `.github/scripts` のみで、この失敗はブランチ既存）

## 0. 決定事項（2026-11-25 Owner 判断）

| 項目 | 決定 |
| --- | --- |
| §7 のポリシー | **案 (1)**。11 行に `NOLINT(atomic-dot-call)` と根拠コメントを付け、検出器・allowlist は変更しない |
| `atomic_ref` の 3 行 | **案 1**。`AtomicAccess.h` に `consumeAtomicRef` / `compareExchangeAtomicRef` を新設し、wrapper 内部に限定的な NOLINT を置く（既存呼出しと同じ memory order をそのまま渡し、意味を変えない） |
| `DeferredDeletionQueue.h:916` | **`acquire` を維持**。`acq_rel` への変更は取り下げる（§5.4） |
| 維持する順序 | writer 側の `inflight` 加算・`recordingClosed` 読み・`generation` 読み、waiter 側の `recordingClosed=true` と `inflight==0` 待機。ここを acquire/release へ弱めることは認めない |
| 実施順序 | A → C1/C2 → C3 → B → 試験（§10 のまま） |
| T5 の位置づけ | 「順序の正しさの証明ではない」という留保を維持する（TSan 不可のため） |
| 実装着手 | **別承認**。本書は計画のまま |

## 1. 結論

- 81 件は **60 行**である。21 行は `atomic-dot-call` と `forbidden-seq-cst` の 2 ルールで二重に計上されている。
- 内訳は 3 ファイル。`RetirePerEntryRecorder.h` 37 行、`DeferredDeletionQueue.h` 22 行、`RetirePerEntryDump.cpp` 1 行。
- **57 行は `convo::` ヘルパーへ置換できる**（36 行は順序そのまま、21 行は seq_cst。うち 9 行はテスト seam、1 行は reset 経路で順序を弱め、**11 行は seq_cst を維持する**）。**3 行は `std::atomic_ref` のためヘルパーが使えない**（`std::atomic_ref` に free function 版が無い）。
- したがって「全部を機械置換して 0 件」にはならない。**11 行に明示的な例外注記（`NOLINT(atomic-dot-call)`）を付け、3 行は `atomic_ref` 用のラッパーを新設する**のが最小で正直な解である。
- ただしこれは**ポリシー判断**を含む。ポリシーは「seq_cst 禁止」であり、11 行はそれを維持する必要がある。§7 に選択肢を示す。

## 2. 検出器の仕様（実装を読んだ結果）

`check-src-atomic-dotcall.ps1`（178 行）は `src/` を再帰走査し、`tests/` を除いた全ファイルを対象にする。

| 仕組み | 内容 |
| --- | --- |
| 対象パターン | `\.(load\|store\|exchange\|compare_exchange(_weak\|_strong)?\|fetch_(add\|sub\|or\|and)\|test_and_set)\s*\(` |
| relaxed 免除 | 行内に `memory_order_relaxed` があれば**その行の全ルールを免除** |
| NOLINT 免除 | 行内に `NOLINT(atomic-dot-call)` があれば**その行の全ルールを免除**（seq_cst も免除される） |
| その他の免除 | `rtLocalState_.` / `rtAuxMutable_.` / `entry.sequence` / `e.sequence` |
| 別ルール | 禁止シンボル（`globalEpochDomain`、`std::atomic_flag`、`ObservedSnapshot` と `std::thread` の併用）、`memory_order_seq_cst` |

注意点が 2 つある。

1. **relaxed 免除は同一行しか見ない。** 複数行に分かれた呼出しで順序が次行にある `DeferredDeletionQueue.h:275` と `:488` は relaxed だが違反として計上されている（偽陽性）。ヘルパーへ置換すれば解消する。
2. **NOLINT は seq_cst ルールも免除する。** 11 行の例外はこの仕組みで表現できる（検出器の変更は不要）。

## 3. 現在の実装の構造

`RetirePerEntryRecorder` は 4 つのリング（entry / tick / publish / sample）を持ち、各リングは次を持つ。

| メンバ | 型 | 役割 |
| --- | --- | --- |
| `slotFree[Rings]` | `std::atomic<bool>` | リングの占有（TLS が CAS で取る） |
| `generation` | `std::atomic<uint64_t>` | 世代。reset で進める |
| `inflight` | `std::atomic<uint32_t>` | 書き込み中の数。reset は 0 を待つ |
| `totalWrites[Rings]` | `std::atomic<uint64_t>` | リングごとの書き込み数 |

`recordingClosed_`（記録全体で 1 つ）と `enabled_` が全体の開閉を持つ。`DeferredDeletionQueue` 側は `perEntryScan_`（計測ブロックのポインタ）、`consumerClaim_`、`capturePauseHook_`、および計測ブロック内のスロット（`stamp` / `currentEpochValid` / `publishedTsNs`）が原子オブジェクトである。

## 4. 置換方式

| 種別 | 方針 | 対象行数 |
| --- | --- | --- |
| A. そのままヘルパーへ | `.load` → `convo::consumeAtomic` / `.store` → `convo::publishAtomic` / `.exchange` → `convo::exchangeAtomic` / CAS → `convo::compareExchangeAtomic` / `.fetch_add`→`convo::fetchAddAtomic` / `.fetch_sub`→`convo::fetchSubAtomic`。**順序引数は現状のまま** | 36 |
| B. `atomic_ref` | **案 1 で確定**。`AtomicAccess.h` に `consumeAtomicRef` / `compareExchangeAtomicRef` を新設し、wrapper 内部の atomic メンバー呼出しに限定的な NOLINT と根拠コメントを置く。呼出し側に NOLINT は置かない | 3 |
| C1. テスト seam | ヘルパー＋順序を弱める（`seq_cst` → `acq_rel` / `acquire`）。`CONVOPEQ_PER_ENTRY_TEST_SEAMS` の中なので製品ビルドに存在しない | 9 |
| C2. 製品・seq_cst だがプロトコル外 | `bumpGeneration` の 1 行のみ。`acq_rel` へ | 1 |
| C3. 製品・seq_cst を維持 | ヘルパー＋**NOLINT**（理由をコメント）。§5.3 | 11 |

`perEntryScan_` と `capturePauseHook_` はポインタなので `convo::consumeAtomicPtr` / `convo::publishAtomicPtr` を使う（関数ポインタは `consumeAtomic` でも可）。

## 5. メモリ順序の分析

### 5.1 置換そのものは意味を変えない

`convo::` の各ヘルパーは `std::atomic_*_explicit` の薄い inline ラッパーであり、同じ順序引数を渡せば**同一の命令**になる。確保・ロック・syscall は増えない。したがって A と B は ISR 安全性に影響しない。

### 5.2 C3 の 11 行が seq_cst を必要とする理由（store-buffer）

記録の静止判定は次の 2 つのスレッドで構成される。

```
writer（recordEntry など）            waiter（enableAndReset / waitIdleUntil）
W1: inflight.fetch_add(1)             R1: recordingClosed = true
W2: closed を読む（true なら撤退）     R2: inflight を 0 になるまで読む
W3: generation を読む                 R3: generation を進めてスロットを初期化
W4: スロットへ書く
W5: inflight.fetch_sub(1)
```

この形は **store-buffer（SB）リトマス**そのものである。`acquire` / `release` / `acq_rel` だけでは「W2 が false を読み、R2 が 0 を読む」結果が許される（W1 の加算が R2 に見えず、R1 の store が W2 に見えない）。その結果 R3 が W4 と並行してスロットを初期化し、**書き込み中のスロットを reset が破壊する**。実害は記録の取りこぼしではなく、スロットの二重使用と世代不整合である。

SB を禁止できるのは `seq_cst` だけである（両側の store/load を seq_cst にするか、両側に seq_cst フェンスを置く）。したがって 11 行は順序を弱めてはいけない。

- RT 経路に載るのは `324`（inflight 加算）/ `327`（closed 読み）/ `333`（generation 読み）で、いずれも**現状の seq_cst を維持**する。順序を変えないので RT のコストは変わらない（x86-64 では seq_cst の RMW も acq_rel の RMW も `lock xadd`）。
- `680` / `710` / `716` は reset / dump の store で非 RT。x86-64 では seq_cst の store が `xchg`、release の store が `mov` になる差があるが、非 RT 経路なので問題にしない。

### 5.3 C3 の根拠コメント（案）

```
// NOLINT(atomic-dot-call): the writer/waiter handshake below is a store-buffer
// pattern; only seq_cst forbids the outcome where the writer misses
// recordingClosed while the resetter sees inflight == 0 (which would reset a
// slot that is being written). Do not weaken without a protocol change.
```

### 5.4 順序を変える 1 箇所（C2）

| 行 | 変更 | 理由 |
| --- | --- | --- |
| `RetirePerEntryRecorder.h:413`（`generation.fetch_add`） | `seq_cst` → `acq_rel` | 静止確認の後にだけ実行される。SB の当事者ではない。reset の idle 条件は変えない |

x86-64 では命令が変わらない（RMW は `lock xadd` / `lock cmpxchg`）。他アーキテクチャでのみ差が出る。

**`DeferredDeletionQueue.h:916` は変更しない（2026-11-25 Owner 判断）。** 現在の `flag.exchange (true, std::memory_order_acquire)` は consumer claim の取得であり、解放側の `store(false, release)` と対で同期が成立している。取得側はすでに acquire で必要な観測を行っているので、release を足す理由が無い。置換は `convo::exchangeAtomic (flag, true, std::memory_order_acquire)` とし、**順序は acquire のまま**にする。以前の版にあった「対称性のため `acq_rel` に揃える」という記述は取り下げる。

### 5.5 C2 の前提の再確認（実装前監査・2026-11-25 20:30）

Owner 指示「C2 の `generation.fetch_add` の順序を弱める根拠を、実際の reset 呼出し経路と idle 判定まで追って
再確認する」に従い、`src/` を読み直した（コードは変更していない。対象 HEAD `ad8ae3a7`）。

#### 5.5.1 呼出し経路の全数

`bumpGeneration()`（`RetirePerEntryRecorder.h:411`）の呼出し元は `src/` 全体で **`enableAndReset()` の
4 行（700〜703）だけ**である（`git grep -n bumpGeneration -- src` で確認。`GenerationManager::bumpGeneration`
は別クラス）。`enableAndReset()` の呼出し元は 3 系統。

| 系統 | 位置 | 文脈 |
| --- | --- | --- |
| 初回生成 | `RetirePerEntryRecorder.h:659`（`instance()` の `Holder`） | 計測ブロックを作った直後。writer はまだ存在しない |
| エンジン生成時 | `AudioEngine.CtorDtor.cpp:74` → `ISRRetireLatency.h:899` | `AudioEngine` のコンストラクタ。音声開始前 |
| テスト | `RetirePerEntryRecorderTests.cpp` / `RetirePerEntryPublishEpochTests.cpp` | 明示的に idle を作ってから、または塞いで deferred を確認 |

`RetireLatencyRecorder::instance().reset()` の呼出しは `AudioEngine.CtorDtor.cpp:74` の 1 箇所だけである
（`git grep -n "RetireLatencyRecorder::instance" -- src` で確認）。製品経路では RT writer と競合しない。

#### 5.5.2 idle 判定は規約ではなくコードで強制されている

`enableAndReset()`（677〜712）の順序:

1. `recordingClosed_.store(true, seq_cst)`（680）
2. 4 リング共有の 1 つの期限（`now + 50 ms`）を作る（683〜684）
3. `entries_ / ticks_ / publishes_ / samples_` の `waitIdleUntil(deadline)` を `&`（非短絡）で全部評価（686〜689）
4. 失敗時は **`bumpGeneration()` を呼ばずに** `resetDeferred_++` して `false`（691〜697）
5. 成功時だけ 4 リングの `bumpGeneration()`（700〜703）→ `enabled_=true` → `recordingClosed_=false`（709〜710）

つまり「静止確認後にのみ実行される」は**呼出し元が 1 つで、その中で idle でなければ到達しない**構造になっており、
コメントの約束事ではない。既存テスト (6b) が「1 リングを塞ぐと世代が進まない・全リング閉のまま」
（`RetirePerEntryRecorderTests.cpp:408〜420`、`debugGeneration` の一致と `resetDeferred >= 1` を検査）、
(6b-2) が「4 リングを塞いでも待機は共有 50 ms に収まる」（同 422〜441）を固定している。

#### 5.5.3 C2 が安全であるために残さなければならない seq_cst の辺

C2 で弱めるのは `generation.fetch_add`（413）の 1 行だけだが、その安全性は次の辺に依存する。

| 位置 | 現在 | 役割 |
| --- | --- | --- |
| 680 | `recordingClosed_.store(true, seq_cst)` | 新規 writer を締め出す |
| 710 | `recordingClosed_.store(false, seq_cst)` | 再開の境界 |
| 327 / 362 | `recordingClosed.load(seq_cst)` | writer の入口判定 |
| 333 / 363 | `generation.load(seq_cst)` | 世代の照合（reset をまたいだ TLS の検出） |

理由: 閉鎖判定を通過した writer は 710 が書いた値を読んでいるので、710 と同期する。413 は 710 より前に
sequenced されているため、その writer の 333 の読みは**必ず新しい世代を観測する**（coherence）。
もし 710 や 327 / 362 / 333 / 363 を弱めると、世代を見落とした writer が古いリングを使い続け、
reset で `slotFree` が全 true に戻っているため別の writer が同じリングを取る（**スロットの二重使用**）。
これは §5.2 の store-buffer 議論と表裏であり、C3 を維持する理由でもある。

補足として、`RingSet::release`（357〜372）は `generation.load(seq_cst) != gen` を確認してから
`slotFree` を戻すので、**古い TLS のデストラクタが他人のリングを解放することはない**。ここも seq_cst の読みに依存する。

#### 5.5.4 実装時に守る条件（チェックリスト）

1. `bumpGeneration()` の呼出し元を増やさない（`enableAndReset()` の 1 系統のみ）。
2. `enableAndReset()` の失敗経路（691〜697）を残す。ここを通ると世代は進まない。
3. 680 / 710 / 327 / 362 / 333 / 363 の seq_cst を変えない（C3 の 11 行に含まれる）。
4. `generation.fetch_add` を `convo::fetchAddAtomic (generation, 1, std::memory_order_acq_rel)` に置換するだけにする。
5. 既存 (6b) / (6b-2) を回帰として実行する（世代が進まないこと・共有 50 ms 期限）。

## 6. 全 60 行の置換表

区分の意味は §4。`ae/` は `src/audioengine/` の略。

| # | 位置 | 現在の呼出し | 置換候補 | 順序 | 区分 |
| --- | --- | --- | --- | --- | --- |
| 1 | `DeferredDeletionQueue.h:274` | `if (auto* snap = perEntryScan_.load (std::memory_order_acquire))` | convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire) | acquire 維持 | A |
| 2 | `DeferredDeletionQueue.h:275` | `snap->slots[pos & kMask].publishedTsNs.store (` | convo::publishAtomic (snap->slots[pos & kMask].publishedTsNs, steadyNowNs(), std::memory_order_relaxed) | relaxed 維持 | A |
| 3 | `DeferredDeletionQueue.h:301` | `return perEntryScan_.load (std::memory_order_acquire) != nullptr;` | convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire) != nullptr | acquire 維持 | A |
| 4 | `DeferredDeletionQueue.h:308` | `auto* snap = perEntryScan_.load (std::memory_order_acquire);` | convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire) | acquire 維持 | A |
| 5 | `DeferredDeletionQueue.h:345` | `consumerClaim_.store (false, std::memory_order_release);` | convo::publishAtomic (consumerClaim_, false, std::memory_order_release) | release 維持 | A |
| 6 | `DeferredDeletionQueue.h:361` | `auto* snap = perEntryScan_.load (std::memory_order_acquire);` | convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire) | acquire 維持 | A |
| 7 | `DeferredDeletionQueue.h:366` | `const std::uint64_t stamp = s.stamp.load (std::memory_order_acquire);` | convo::consumeAtomic (s.stamp, std::memory_order_acquire) | acquire 維持 | A |
| 8 | `DeferredDeletionQueue.h:378` | `capturePauseHook_.store (hook, std::memory_order_release);` | convo::publishAtomic (capturePauseHook_, hook, std::memory_order_release) | release 維持 | A |
| 9 | `DeferredDeletionQueue.h:475` | `if (firstScan.compare_exchange_strong (expectedTs, scanStartTsNs,` | convo::compareExchangeAtomicRef (firstScan, expectedTs, scanStartTsNs, acq_rel, acquire)（wrapper 新設。§4 B 案 1 で確定） | acq_rel/acquire 維持 | B |
| 10 | `DeferredDeletionQueue.h:482` | `if (auto* snap = perEntryScan_.load (std::memory_order_acquire))` | convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire) | acquire 維持 | A |
| 11 | `DeferredDeletionQueue.h:488` | `slot.currentEpochValid.store (currentEpochValid ? 1u : 0u,` | convo::publishAtomic (slot.currentEpochValid, currentEpochValid ? 1u : 0u, std::memory_order_relaxed) | relaxed 維持 | A |
| 12 | `DeferredDeletionQueue.h:490` | `slot.stamp.store (captureStampOf (seq), std::memory_order_release);` | convo::publishAtomic (slot.stamp, captureStampOf (seq), std::memory_order_release) | release 維持 | A |
| 13 | `DeferredDeletionQueue.h:531` | `if (auto* snap = perEntryScan_.load (std::memory_order_acquire))` | convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire) | acquire 維持 | A |
| 14 | `DeferredDeletionQueue.h:534` | `if (slot.stamp.load (std::memory_order_acquire) == captureStampOf (seq))` | convo::consumeAtomic (slot.stamp, std::memory_order_acquire) | acquire 維持 | A |
| 15 | `DeferredDeletionQueue.h:542` | `entryPublishedTs = slot.publishedTsNs.exchange (0, std::memory_order_acq_rel);` | convo::exchangeAtomic (slot.publishedTsNs, 0, std::memory_order_acq_rel) | acq_rel 維持 | A |
| 16 | `DeferredDeletionQueue.h:655` | `firstScanRef (entry).load (std::memory_order_acquire));   // ★ A(D1)` | convo::consumeAtomicRef (firstScanRef (entry), std::memory_order_acquire)（wrapper 新設） | acquire 維持 | B |
| 17 | `DeferredDeletionQueue.h:725` | `snapshot.firstScanTsNs = firstScanRef (src).load (std::memory_order_acquire);` | convo::consumeAtomicRef (firstScanRef (src), std::memory_order_acquire)（wrapper 新設） | acquire 維持 | B |
| 18 | `DeferredDeletionQueue.h:871` | `auto* existing = perEntryScan_.load (std::memory_order_acquire);` | convo::consumeAtomicPtr (perEntryScan_, std::memory_order_acquire) | acquire 維持 | A |
| 19 | `DeferredDeletionQueue.h:880` | `if (! perEntryScan_.compare_exchange_strong (expected, block,` | convo::compareExchangeAtomic (perEntryScan_, expected, block, std::memory_order_acq_rel, std::memory_order_acquire) | acq_rel/acquire 維持 | A |
| 20 | `DeferredDeletionQueue.h:901` | `~ConsumerClaimGuard() { flag_.store (false, std::memory_order_release); }` | convo::publishAtomic (flag_, false, std::memory_order_release) | release 維持 | A |
| 21 | `DeferredDeletionQueue.h:916` | `if (flag.exchange (true, std::memory_order_acquire))` | convo::exchangeAtomic (flag, true, std::memory_order_acquire) | **acquire 維持**（§5.4。acq_rel 化は取り下げ） | A |
| 22 | `DeferredDeletionQueue.h:938` | `if (auto* hook = capturePauseHook_.load (std::memory_order_acquire))` | convo::consumeAtomic (capturePauseHook_, std::memory_order_acquire) | acquire 維持 | A |
| 23 | `ae/RetirePerEntryDump.cpp:295` | `if (dumpedRuns_.load (std::memory_order_acquire) != 0)` | convo::consumeAtomic (dumpedRuns_, std::memory_order_acquire) | acquire 維持 | A |
| 24 | `ae/RetirePerEntryRecorder.h:187` | `return enabled_.load (std::memory_order_acquire);` | convo::consumeAtomic (enabled_, std::memory_order_acquire) | acquire 維持 | A |
| 25 | `ae/RetirePerEntryRecorder.h:314` | `if (slotFree[i].compare_exchange_strong (expected, false,` | convo::compareExchangeAtomic (slotFree[i], expected, false, std::memory_order_acq_rel, std::memory_order_acquire) | acq_rel/acquire 維持 | A |
| 26 | `ae/RetirePerEntryRecorder.h:324` | `inflight.fetch_add (1, std::memory_order_seq_cst);` | convo::fetchAddAtomic (inflight, 1, std::memory_order_seq_cst) + NOLINT（§5.3） | seq_cst 維持 | C3 |
| 27 | `ae/RetirePerEntryRecorder.h:327` | `if (recordingClosed.load (std::memory_order_seq_cst))` | convo::consumeAtomic (recordingClosed, std::memory_order_seq_cst) + NOLINT | seq_cst 維持 | C3 |
| 28 | `ae/RetirePerEntryRecorder.h:329` | `inflight.fetch_sub (1, std::memory_order_release);` | convo::fetchSubAtomic (inflight, 1, std::memory_order_release) | release 維持 | A |
| 29 | `ae/RetirePerEntryRecorder.h:333` | `const std::uint64_t genNow = generation.load (std::memory_order_seq_cst);` | convo::consumeAtomic (generation, std::memory_order_seq_cst) + NOLINT | seq_cst 維持 | C3 |
| 30 | `ae/RetirePerEntryRecorder.h:345` | `inflight.fetch_sub (1, std::memory_order_release);` | convo::fetchSubAtomic (inflight, 1, std::memory_order_release) | release 維持 | A |
| 31 | `ae/RetirePerEntryRecorder.h:352` | `totalWrites[ring].store (index + 1u, std::memory_order_release);` | convo::publishAtomic (totalWrites[ring], index + 1u, std::memory_order_release) | release 維持 | A |
| 32 | `ae/RetirePerEntryRecorder.h:353` | `inflight.fetch_sub (1, std::memory_order_release);` | convo::fetchSubAtomic (inflight, 1, std::memory_order_release) | release 維持 | A |
| 33 | `ae/RetirePerEntryRecorder.h:360` | `inflight.fetch_add (1, std::memory_order_seq_cst);` | convo::fetchAddAtomic (inflight, 1, std::memory_order_seq_cst) + NOLINT | seq_cst 維持 | C3 |
| 34 | `ae/RetirePerEntryRecorder.h:362` | `if (recordingClosed.load (std::memory_order_seq_cst)` | convo::consumeAtomic (recordingClosed, std::memory_order_seq_cst) + NOLINT | seq_cst 維持 | C3 |
| 35 | `ae/RetirePerEntryRecorder.h:363` | `\|\| generation.load (std::memory_order_seq_cst) != gen` | convo::consumeAtomic (generation, std::memory_order_seq_cst) + NOLINT | seq_cst 維持 | C3 |
| 36 | `ae/RetirePerEntryRecorder.h:366` | `inflight.fetch_sub (1, std::memory_order_release);` | convo::fetchSubAtomic (inflight, 1, std::memory_order_release) | release 維持 | A |
| 37 | `ae/RetirePerEntryRecorder.h:370` | `slotFree[ring].store (true, std::memory_order_release);` | convo::publishAtomic (slotFree[ring], true, std::memory_order_release) | release 維持 | A |
| 38 | `ae/RetirePerEntryRecorder.h:371` | `inflight.fetch_sub (1, std::memory_order_release);` | convo::fetchSubAtomic (inflight, 1, std::memory_order_release) | release 維持 | A |
| 39 | `ae/RetirePerEntryRecorder.h:376` | `return inflight.load (std::memory_order_seq_cst) == 0;` | convo::consumeAtomic (inflight, std::memory_order_seq_cst) + NOLINT | seq_cst 維持 | C3 |
| 40 | `ae/RetirePerEntryRecorder.h:382` | `while (inflight.load (std::memory_order_seq_cst) != 0)` | convo::consumeAtomic (inflight, std::memory_order_seq_cst) + NOLINT | seq_cst 維持 | C3 |
| 41 | `ae/RetirePerEntryRecorder.h:400` | `const std::uint64_t total = totalWrites[ring].load (std::memory_order_acquire);` | convo::consumeAtomic (totalWrites[ring], std::memory_order_acquire) | acquire 維持 | A |
| 42 | `ae/RetirePerEntryRecorder.h:406` | `const std::uint64_t total = totalWrites[ring].load (std::memory_order_acquire);` | convo::consumeAtomic (totalWrites[ring], std::memory_order_acquire) | acquire 維持 | A |
| 43 | `ae/RetirePerEntryRecorder.h:413` | `generation.fetch_add (1, std::memory_order_seq_cst);` | convo::fetchAddAtomic (generation, 1, std::memory_order_acq_rel) | acq_rel へ（§5.4） | C2 |
| 44 | `ae/RetirePerEntryRecorder.h:415` | `slotFree[i].store (true, std::memory_order_release);` | convo::publishAtomic (slotFree[i], true, std::memory_order_release) | release 維持 | A |
| 45 | `ae/RetirePerEntryRecorder.h:551` | `s.totalWrites = samples_.totalWrites[ring].load (std::memory_order_acquire);` | convo::consumeAtomic (samples_.totalWrites[ring], std::memory_order_acquire) | acquire 維持 | A |
| 46 | `ae/RetirePerEntryRecorder.h:575` | `case 0: entries_.inflight.fetch_add (delta, std::memory_order_seq_cst); break;` | convo::fetchAddAtomic (entries_.inflight, delta, std::memory_order_acq_rel) | acq_rel へ | C1 |
| 47 | `ae/RetirePerEntryRecorder.h:576` | `case 1: ticks_.inflight.fetch_add (delta, std::memory_order_seq_cst); break;` | convo::fetchAddAtomic (ticks_.inflight, delta, std::memory_order_acq_rel) | acq_rel へ | C1 |
| 48 | `ae/RetirePerEntryRecorder.h:577` | `case 2: publishes_.inflight.fetch_add (delta, std::memory_order_seq_cst); break;` | convo::fetchAddAtomic (publishes_.inflight, delta, std::memory_order_acq_rel) | acq_rel へ | C1 |
| 49 | `ae/RetirePerEntryRecorder.h:578` | `default: samples_.inflight.fetch_add (delta, std::memory_order_seq_cst); break;` | convo::fetchAddAtomic (samples_.inflight, delta, std::memory_order_acq_rel) | acq_rel へ | C1 |
| 50 | `ae/RetirePerEntryRecorder.h:584` | `return recordingClosed_.load (std::memory_order_seq_cst);` | convo::consumeAtomic (recordingClosed_, std::memory_order_acquire) | acquire へ | C1 |
| 51 | `ae/RetirePerEntryRecorder.h:591` | `case 0: return entries_.generation.load (std::memory_order_seq_cst);` | convo::consumeAtomic (entries_.generation, std::memory_order_acquire) | acquire へ | C1 |
| 52 | `ae/RetirePerEntryRecorder.h:592` | `case 1: return ticks_.generation.load (std::memory_order_seq_cst);` | convo::consumeAtomic (ticks_.generation, std::memory_order_acquire) | acquire へ | C1 |
| 53 | `ae/RetirePerEntryRecorder.h:593` | `case 2: return publishes_.generation.load (std::memory_order_seq_cst);` | convo::consumeAtomic (publishes_.generation, std::memory_order_acquire) | acquire へ | C1 |
| 54 | `ae/RetirePerEntryRecorder.h:594` | `default: return samples_.generation.load (std::memory_order_seq_cst);` | convo::consumeAtomic (samples_.generation, std::memory_order_acquire) | acquire へ | C1 |
| 55 | `ae/RetirePerEntryRecorder.h:623` | `const std::uint64_t total = set.totalWrites[ring].load (std::memory_order_acquire);` | convo::consumeAtomic (set.totalWrites[ring], std::memory_order_acquire) | acquire 維持 | A |
| 56 | `ae/RetirePerEntryRecorder.h:680` | `recordingClosed_.store (true, std::memory_order_seq_cst);` | convo::publishAtomic (recordingClosed_, true, std::memory_order_seq_cst) + NOLINT | seq_cst 維持 | C3 |
| 57 | `ae/RetirePerEntryRecorder.h:695` | `enabled_.store (false, std::memory_order_release);` | convo::publishAtomic (enabled_, false, std::memory_order_release) | release 維持 | A |
| 58 | `ae/RetirePerEntryRecorder.h:709` | `enabled_.store (true, std::memory_order_release);` | convo::publishAtomic (enabled_, true, std::memory_order_release) | release 維持 | A |
| 59 | `ae/RetirePerEntryRecorder.h:710` | `recordingClosed_.store (false, std::memory_order_seq_cst);` | convo::publishAtomic (recordingClosed_, false, std::memory_order_seq_cst) + NOLINT | seq_cst 維持 | C3 |
| 60 | `ae/RetirePerEntryRecorder.h:716` | `recordingClosed_.store (true, std::memory_order_seq_cst);` | convo::publishAtomic (recordingClosed_, true, std::memory_order_seq_cst) + NOLINT | seq_cst 維持 | C3 |

合計: A 36、B 3、C1 9、C2 1、C3 11（= 60 行）。

## 7. ポリシー上の判断（案 (1) を採用済み）

ポリシーは「`convo::` ヘルパーを使う」「seq_cst を使わない」の 2 つを要求する。§5.2 の理由で 11 行は seq_cst を維持する必要があるため、次のどれかを選ぶ必要がある。

| 案 | 内容 | 長所 | 短所 |
| --- | --- | --- | --- |
| **(1) 推奨** | 11 行に `NOLINT(atomic-dot-call)` と §5.3 のコメントを付け、検出器は変更しない | 検出器の変更不要。例外がコード上に理由付きで残る | NOLINT が 11 個増える（うち 9 個は同じプロトコル） |
| (2) | ポリシーに「admission handshake の seq_cst は許可」という allowlist を追加し、検出器を変更 | 例外が 1 箇所（ポリシー）に集約される | 検出器と 3 つの検証スクリプトの変更が要る（gate 変更の承認が要る） |
| (3) | プロトコルを seq_cst 非依存へ再設計（per-writer フラグ＋エポック、または mpmc の静止カウンタ） | 例外が消える | 設計と検証のやり直し。RT 経路の変更になる |

(1) を採用する（2026-11-25 Owner 判断）。理由は、例外の正当性がコードのその場に残り、検出器（＝gate）を触らずに済むため。allowlist の追加や検出器の変更は行わない。(3) は別設計レビューの対象であり、今回の修正計画には含めない。

## 8. 影響

| 観点 | 影響 |
| --- | --- |
| RT コスト | なし。RT 経路の 3 行は順序を変えない。ヘルパーは inline で同一命令 |
| 非 RT コスト | 弱めるのは `generation.fetch_add` の 1 行だけ。claim の exchange は acquire のまま |
| 確保・ロック | 増えない（`atomic_*_explicit` のみ） |
| バイナリ | `AtomicAccess.h` に wrapper を足す（B 案 1 を採用）。同ヘッダの利用側に再コンパイルが及ぶ |
| 意味論 | A・B・C1・C2 は「同じ順序」または「プロトコル外の弱化」。C3 は順序を変えない。**記録の意味は変わらない** |

## 9. テスト計画

| # | 内容 | 合格条件 |
| --- | --- | --- |
| T1 | `check-src-atomic-dotcall.ps1` | 0 件（exit 0） |
| T2 | `ctest -C Release` 全件（現在 72） | 全 PASS |
| T3 | `RetirePerEntryRecorderTests` / `RetirePerEntryPublishEpochTests` を 10 回連続 | 失敗 0 |
| T4 | 確保回数プローブ（計測無効時に確保 0、`sizeof` 不変） | 変更前と一致 |
| T5 | reset 中の writer を再現する決定的試験 | **新規追加は不要**。既存 (6b) `RetirePerEntryRecorderTests.cpp:408〜420` が「1 リングを塞ぐと世代が進まない・全リング閉・`resetDeferred>=1`」を、(6b-2) 同 422〜441 が「共有 50 ms 期限」を固定している（§5.5.2）。回帰として実行する |
| T6 | 12 秒 soak × 3（`--cli-run --cli-exit-ms 12000`）で `retire_split_summary.json` の `dropped` と `consumerClaimBusy` を比較 | 変更前と同程度（破棄 0、claim busy 0） |
| T7 | `isr-verify-list-compliance` 相当（`check-src-atomic-dotcall.ps1` を含む標準 tier） | PASS |

T5 は順序の正しさを直接証明しない（MSVC では TSan が使えない）。順序の根拠は §5.2 の SB 議論であり、T5 は「延期の振る舞いが壊れていないこと」の確認である。この限界は残余リスクとして記録する（2026-11-25 Owner 判断でこの留保を維持）。

## 10. 段取りと見積り

| 段階 | 内容 | 見積り |
| --- | --- | --- |
| 1 | A 36 行の置換（順序そのまま） | 36 行の機械置換。差分は 1 ファイル 1 コミットずつ |
| 2 | C1 9 行＋C2 1 行（順序を弱める） | 10 行。順序の根拠コメントを付ける |
| 3 | C3 11 行（ヘルパー＋NOLINT＋根拠コメント） | 11 行＋コメント |
| 4 | B 3 行（`atomic_ref` ラッパー新設） | `AtomicAccess.h` に 2 関数＋3 行の置換 |
| 5 | T1〜T7 の実行（T5 は既存 (6b)/(6b-2) で代替。§5.5.2） | 実行のみ |

合計: 60 行の置換、2 関数の追加、11 の NOLINT。`src/` の 4 ファイル（3 ファイル＋`AtomicAccess.h`）。
新規試験は不要（T5 は既存 (6b)/(6b-2) が同等の内容を固定している。§5.5.2）。

## 11. 残余リスク

1. **TSan が使えない**（MSVC）。順序の弱化は SB 議論と soak でしか支えない。C3 を維持する判断がこのリスクを最小化している。
2. **NOLINT の乱用**。11 個はすべて同じプロトコルに属するが、将来この注記が「とりあえず付ける」前例になり得る。§5.3 のコメントを必須にし、`isr-verify-*` で NOLINT の件数を監視する案もある（別途）。
3. **`AtomicAccess.h` の変更**（B 案 1 を採用）。共有ヘッダなので、wrapper 追加は多数の TU の再コンパイルを招く。例外（NOLINT）は wrapper 内部の 2 行に閉じ込め、呼出し側へは漏らさない。

## 12. 承認の状況

§7 (1)、B 案 1、`DeferredDeletionQueue.h:916` の acquire 維持、§10 の実施順序は 2026-11-25 に承認済み（§0）。

残る承認は **`src/` の変更着手そのもの**である。着手時は §10 の段階 1 から 1 コミットずつ進め、各段階で §9 の T1〜T7 を実行する。
