# Phase 1 レビュー対応（第 5 版）— 計測無効時の非干渉と複数 consumer の安全性

- 作業日時: 2026-11-25 11:57
- 仕様基準: v6.6 承認版 + `SPEC-DELTA-v6.7.md`（sample 容量・lag の同時刻規則・計測領域の配置）
- ブランチ: `impl/per-entry-20261125`
- 前版: `doc/work113/20261125-1022_レビュー対応4/report.md`

## 1. 指摘 A: 計測無効時にも配列と読み書きが発生していた

**指摘**: R5 で追加した 3 配列（`firstScanMinReaderEpoch_` / `firstScanCurrentEpoch_` / `firstScanCurrentEpochValid_`）が通常メンバーで、計測が無効でも 68 KiB を占有し、初回走査と完了時に読み書きしていた。v6.7 §6 の「通常運転のメモリと性能は変わらない」と矛盾する。

**修正**: 初回評価値の置き場を、計測が有効なときだけ確保するヒープ領域へ移した。

- 置き場は `PerEntryScanSnapshot`（4096 スロット × 48 B = 196,608 B）。キュー本体にはポインタ 1 個（`std::atomic<PerEntryScanSnapshot*>`）だけを置く。
- 確保は `EpochDomain` のコンストラクタで `preparePerEntryMeasurement()` を 1 回呼ぶだけ。このメソッドは `RetirePerEntryRecorder::instance() == nullptr` なら即座に戻る。
- `reclaim()` と `enqueueImpl()` は `perEntryScan_.load()` で既存の領域を参照するだけで、**確保しない**（RT 経路で `new` が走る経路を作らない）。
- 計測が無効なときの `reclaim()` は、本変更前と同じ「`firstScanTsNs` が 0 なら時刻を書く」だけである。

**検証（実測）**:

| 検証 | 計測無効 | 計測有効 |
| --- | --- | --- |
| `sizeof(DeferredDeletionQueue)`（Release） | 246,080 B | 246,080 B |
| `sizeof`（診断 ON） | 278,848 B | 278,848 B |
| `preparePerEntryMeasurement()` の確保回数 | 0 | 1 |
| enqueue + reclaim 256 回の確保回数 | **0** | **0** |
| 領域の確保済みフラグ | false | true |

- `sizeof` はベースコミット `26c5b33f` の値と**完全に一致**する（Release / 診断 ON の両方）。ポインタ 1 個は既存のパディングに収まった。
- 確保回数は、グローバルの `operator new` を置換した計測用プログラムで数えた。ウォームアップ（記録器などの singleton 生成）の後にカウンタを 0 に戻している。
- 計測領域のサイズはコード側でも固定した（`static_assert(sizeof(PerEntryScanSlot) == 48)` と `static_assert(sizeof(PerEntryScanSnapshot) == 196608)`）。
- 12 秒実行の経過は、計測無効 13.93 秒、計測有効 14.65 秒である（差は記録そのもののコスト）。同じビルドの追加 1 回も 15.04 秒で、EQ queue 60 / 50 ms 超 40 / 100 ms 超 40、lag 6 件、破棄 0 と一致した。
- ピーク Working Set（8 秒実行）は、無効 432,488,448 B、有効 536,604,672 B、差 104,116,224 B（約 99.3 MiB）。内訳は sample リング 96 MiB と計測領域 0.2 MiB である。

## 2. 指摘 B: `reclaim()` の複数 consumer に対する安全性

**結論**: 単一 consumer を前提にせず、**同時に呼ばれても競合しない構造**にした。製品でも 1 本のキューに対して複数スレッドから `reclaim()` が入り得るため、前提を置かない方を選んだ。

### 2.1 製品の呼出し経路

`DeferredDeletionQueue::reclaim()` を呼ぶのは `EpochDomain::tryReclaim()` だけである（`EpochDomain.h:1099`）。その先は次のとおり。

- メッセージスレッド / タイマー: `AudioEngine` の 100 ms ドライバ、`ReleaseResources`、`SnapshotCoordinator`、`EQProcessor`
- **キュー満杯時の同期 reclaim**: `ISRRetireRouter::enqueueRetireImpl` が `QueueFull` のとき、500 ms の間隔制限付きで `provider_->tryReclaim()` を呼ぶ（`ISRRetireRouter.cpp:540-546`）。この経路は enqueue した側のスレッドで走るため、メッセージスレッドのドライバと同時に走り得る。
- `enqueueWithRetry` / `enqueueWithRetrySized` からの同期 reclaim（非 RT・`jassert(!isAudioThread())`）

したがって「reclaim は常に単一 consumer」とは証明できない。**複数 consumer があり得る前提で実装した。**

### 2.2 構造

- スロットの全フィールドを atomic にした（`stamp` / `firstScanTsNs` / `minReaderEpoch` / `currentEpoch` / `currentEpochValid` / `publishedTsNs`）。
- 「どの occupant の記録か」を `stamp = (enqueue の seq << 1) | 1` で識別する。スロットが再利用されると seq が変わるため、前の occupant の記録とは一致しない。**消去処理は不要**（消去する側と書く側の競合を作らない）。
- 初回評価値の書き込みは、`stamp` の CAS（未記録 → 記録中）に勝った 1 人だけが行う。`entry.firstScanTsNs` の書き込みもこの CAS の内側に置いた。負けた側は書かない。
- 読み出しは `stamp` を acquire で読み、`(seq << 1) | 1` と一致したときだけ各フィールドを読む。一致しなければ「未記録」として 0 を渡す（推定値を入れない）。
- ロックもスピンも使わない。CAS の再試行は 4 回で打ち切る。時間取得・確保は reclaim 経路に無い。
- `publishedTsNs` は非 RT の producer が relaxed で書き、取り出し側が `exchange(0)` で読む（従来の契約を維持）。

### 2.3 残る非 atomic アクセス（確認結果）

`entry.firstScanTsNs` の非 atomic なアクセスは次の 4 箇所だけで、いずれも単一 consumer 契約の内側である。

1. `enqueue` の `entry.firstScanTsNs = 0`（producer。seq の publish 前に書き、consumer は acquire で観測する）
2. `drainAllUnsafe()`（shutdown 専用。producer join 済み・consumer 1 本）
3. `peekHead()`（診断専用。seq の前後比較で同一性を確認し、変化していれば失敗を返す）
4. 計測領域の確保に失敗した場合の `reclaim()`（従来の時刻のみの経路に戻る）

### 2.4 検証

| 検証 | 結果 |
| --- | --- |
| 4 consumer × 500 回の同時 `tryReclaim`（64 件を投入） | 全件を 1 回ずつ解放、`pendingRetireCount() == 0`、`writerOverflow == 0` |
| 同テストの 20 回連続実行 | 失敗 0 |
| `ctest -C Release` | 72/72 PASS（176.3 秒） |
| 診断 ON の単体 TU コンパイル | 成功（`sizeof` 278,848 B） |

## 3. 数値が変わっていないことの確認（同一ビルド・12 秒 × 3 回）

| 指標 | 1 回目 | 2 回目 | 3 回目 |
| --- | --- | --- | --- |
| 経過時間 | 14.68 s | 14.65 s | 14.65 s |
| EQ `path=queue` 件数 | 60 | 60 | 60 |
| EQ queue 50 ms 超 / 100 ms 超 | 40 / 40 | 60 / 40 | 40 / 40 |
| EQ queue 最大 | 764.5 ms | 804.2 ms | 810.5 ms |
| EQ `ebrWait` 最大 | 583.9 ms | 615.0 ms | 599.7 ms |
| EQ `ebrPublishWait` 最大 | 0 | 0 | 0 |
| EngineISR 50 ms 超 / 最大 | 0 / 42.9 ms | 0 / 43.5 ms | 0 / 33.5 ms |
| lag 件数 / p50 / 最大 | 6 / 34.3 ms / 50.9 ms | 6 / 57.2 ms / 61.2 ms | 6 / 40.6 ms / 51.5 ms |
| sample 書き込み / 破棄 | 90,552 / 0 | 86,468 / 0 | 73,812 / 0 |
| `sampleRingCapacity` | 262,144 | 262,144 | 262,144 |

R5 の値（EBR 最大 630.4 ms、lag 6 件）と同じ範囲にあり、置き場の変更で計測結果は変わっていない。

## 4. 承認状態の整理

| 項目 | 状態 |
| --- | --- |
| 指摘 A（計測無効時の非干渉） | 修正・検証済み（本報告） |
| 指摘 B（複数 consumer の安全性） | 修正・検証済み（本報告） |
| lag の同時刻規則 / R5 の EBR 値 / sample 容量 | 変更なし |
| Phase 2（通常 20 秒 + 公開駆動 20 秒） | 未実施（承認待ち） |
| B-11 gate 変更 / push / PR / merge | 未実施 |

## 5. 残る課題

1. **公開待ちの分離**: publish が疎なため `ebrPublishWait` は 0 のままである。公開駆動シナリオ（Phase 2 の B）で評価する。
2. **tick の走査詳細**（`stopReason` / `headId` / `entriesScanned`）: `tryReclaim` が結果を返さないため未取得。`tickSplitAvailable=false` を維持。
3. **`scanThread`** の Coordinator / ReleaseResources / Destructor: `Unknown`。
4. **publish の `source` / `headIdAtPublish`**: Unknown / 不明。
5. **TSan**: MSVC で未実施。72/72 の成功を TSan の代替とはしない。残余リスクは未解消。
6. **診断 ON のフルビルド**: 単体 TU のコンパイルのみ。

## 6. 仕様の扱い

v6.6 の 4 ファイルは変更していない。計測領域の配置と並行規則は `SPEC-DELTA-v6.7.md` §6 に追記した。
