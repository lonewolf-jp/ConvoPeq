# Phase 1 レビュー対応（第 6 版）— 初回評価の確定を 1 回に固定する

- 作業日時: 2026-11-25 12:48
- 仕様基準: v6.6 承認版 + `SPEC-DELTA-v6.7.md`
- ブランチ: `impl/per-entry-20261125`
- 前版: `doc/work113/20261125-1157_レビュー対応5/report.md`

## 1. B-1: stamp の CAS が複数 writer を排除できていなかった

**指摘**: 記録中の stamp を `captured & ~1ull`（偶数）にしていたため、2 人目がその偶数を観測しても `observed != captured` が成立し、同じ偶数値への CAS が成功する。排他になっていない。

**原因**: 正しい。「未確定 → 記録中 → 確定」の 3 状態を 2 つの値で表そうとしたが、CAS の期待値と書き込み値が同じ値になるため、`compare_exchange` は「同じ値を書く」操作として必ず成功する。CAS は値が変わるときだけ排他になる。

**修正**: 排他の主体を stamp から **entry の初回評価時刻そのもの**へ移した。

- 確定は `entry.firstScanTsNs` の `compare_exchange(0 → scanStartTsNs)` で行う。0 から非 0 に変わるため、同じ CAS を 2 人が成功させることはできない。**これが唯一の確定点**である。
- 敗者は CAS が `expected` に書き戻した既存値を acquire で受け取る。独自の値は書かない。
- stamp は「付随値（minReader / currentEpoch / valid）を公開済みか」だけを表す。値は `(seq << 1) | 1` の 1 種類で、**記録中という状態を持たない**。初回評価者が付随値を書いた後に release で 1 回だけ公開する。
- 読み手は stamp が自分の seq と一致するときだけ付随値を読む。一致しなければ未確定として扱い（`currentEpochValid = false`）、推定値は入れない。

### 1.1 状態遷移

| 対象 | 遷移 | 実行者 | 順序 |
| --- | --- | --- | --- |
| `entry.firstScanTsNs` | 0 → 初回評価時刻 | CAS に勝った 1 人だけ | acq_rel（失敗時 acquire） |
| slot の付随値 | 未書き → 書き込み済み | 同じ 1 人だけ | relaxed（stamp の release より前） |
| slot の `stamp` | 任意 → `(seq << 1) \| 1` | 同じ 1 人だけ | release（1 回だけ） |
| 読み手 | `stamp` を acquire で読み、一致時のみ付随値を読む | 全 consumer | acquire → relaxed |

`stamp` に「記録中」が無いため、CAS の期待値と書き込み値が一致する状況自体が発生しない。スロットが再利用されると seq が変わるので、前の occupant の stamp とは一致せず、消去も不要である。

### 1.2 ミューテーション試験（検出力の確認）

同じテストに対して、確定処理だけを「load して 0 なら store」に置き換えた版を作り、検出できることを確認した。

| 版 | 300 head × 8 consumer の確定回数 | 判定 |
| --- | --- | --- |
| 正しい CAS | **300** | PASS |
| load → store（欠陥版） | **304** | FAIL |

欠陥版では 4 件で 2 人が確定しており、テストが 1 件でも重複すれば落ちることを示している。欠陥版のファイルは元に戻し、SHA-256 が一致することを確認した（`63e79cfd…`）。

## 2. B-2: 計測無効時と確保失敗時に非 atomic 書き込みへ戻っていた

**指摘**: `perEntryScan_` が null のとき（および計測無効時）に `entry.firstScanTsNs` を直接読み書きしており、キュー満杯時の同期 reclaim と同時に走るとデータ競合になる。

**修正**: `firstScanTsNs` のアクセス規則を 1 つに統一した。**計測の有効・無効・領域の確保失敗のすべてで同じ規則**を使う。

| 箇所 | 操作 |
| --- | --- |
| `enqueueImpl`（seq の publish 前） | `store(0, relaxed)` |
| `reclaim`（初回評価） | `compare_exchange(0 → 時刻, acq_rel / acquire)` |
| `reclaim`（2 回目以降の走査） | CAS 失敗が返す既存値（acquire） |
| `reclaim`（取り出し時） | 同じ呼出しで得た値をそのまま使う |
| `drainAllUnsafe`（shutdown 専用） | `load(acquire)` |
| `peekHead`（診断専用） | `load(acquire)`。構造体の丸ごとコピーをやめ、フィールド単位のコピーに変えた |

- `DeletionEntry` に atomic を埋め込まない。トリビアルコピー可能の要件（`static_assert`）を維持したまま、`std::atomic_ref<std::uint64_t>` でアクセスする。
- したがって「計測無効時の非干渉」（指摘 A）と「複数 consumer 間の競合が無い」は両立する。無効時は追加の確保も追加のメモリも無く、アクセスの**種類**だけが atomic になる（x64 では load は通常のロード、CAS は初回評価の 1 回だけ）。

## 3. 計測領域のサイズ（前版から変更）

時刻を entry 側へ戻したため、スロットは 40 B、領域は 163,848 B（`static_assert` で固定）になった。前版の 48 B / 196,608 B から減っている。

| 対象 | サイズ |
| --- | --- |
| `PerEntryScanSlot` | 40 B |
| `PerEntryScanSnapshot` | 163,848 B（カウンタ 8 B ＋ 4096 × 40 B） |
| `sizeof(DeferredDeletionQueue)`（Release / 診断 ON） | 246,080 B / 278,848 B（ベースと一致） |

## 4. 検証

| 検証 | 結果 |
| --- | --- |
| 8 consumer × 300 head（開始バリア付き）の確定回数 | **300**（1 head につき 1 回） |
| 同テストの欠陥版（load → store） | 304 → FAIL（検出できる） |
| 4 consumer × 500 回（64 件）の回収 | 全件 1 回ずつ、`pendingRetireCount() == 0`、`writerOverflow == 0` |
| `ctest -C Release` | 72/72 PASS（182.0 秒） |
| 計測無効時の `operator new` 回数 | prepare 0 / 256 サイクル 0 |
| 計測有効時の `operator new` 回数 | prepare 1 / 256 サイクル 0 |
| 診断 ON の単体 TU コンパイル | 成功（`sizeof` 278,848 B） |

### 4.1 12 秒実行 × 3（同一ビルド）

| 指標 | 1 回目 | 2 回目 | 3 回目 |
| --- | --- | --- | --- |
| 経過時間 | 14.65 s | 15.25 s | 14.63 s |
| EQ `path=queue` 件数 | 60 | 60 | 60 |
| EQ queue 50 ms 超 / 100 ms 超 | 40 / 40 | 40 / 40 | 40 / 40 |
| EQ queue 最大 | 770.5 ms | 830.9 ms | 759.2 ms |
| EQ `ebrWait` 最大 | 589.8 ms | 629.6 ms | 575.3 ms |
| EngineISR 50 ms 超 / 最大 | 0 / 37.8 ms | 1 / 61.5 ms | 0 / 33.8 ms |
| lag 件数 / p50 / 最大 | 6 / 34.7 ms / 51.9 ms | 6 / 50.0 ms / 56.2 ms | 6 / 37.4 ms / 54.4 ms |
| sample 書き込み / 破棄 | 60,960 / 0 | 85,412 / 0 | 73,408 / 0 |

計測無効時は 13.93 秒。ピーク Working Set（8 秒）は無効 445,063,168 B、有効 546,242,560 B、差 101,179,392 B（約 96.5 MiB）。

## 5. 作業中に踏んだ罠（記録）

欠陥版から元のヘッダへ戻すとき、`shutil.copy2` がバックアップの更新時刻を保持したため、Ninja が再ビルドを省略し、欠陥版のままのバイナリで 1 回測定してしまった（302 という値）。`os.utime` で更新時刻を進めてから再ビルドし、正しい値 300 を得ている。AGENTS.md の既知の罠と同じである。

## 6. 残る課題

1. **公開待ちの分離**: publish が疎なため `ebrPublishWait` は 0 のまま。公開駆動シナリオ（Phase 2 の B）で評価する。
2. **tick の走査詳細**（`stopReason` / `headId` / `entriesScanned`）: `tryReclaim` が結果を返さないため未取得。`tickSplitAvailable=false` を維持。
3. **`scanThread`** の Coordinator / ReleaseResources / Destructor: `Unknown`。
4. **publish の `source` / `headIdAtPublish`**: Unknown / 不明。
5. **TSan**: MSVC で未実施。72/72 の成功を TSan の代替とはしない。残余リスクは未解消。
6. **診断 ON のフルビルド**: 単体 TU のコンパイルのみ。

## 7. 仕様の扱い

v6.6 の 4 ファイルは変更していない。計測領域の配置・サイズ・確定規則は `SPEC-DELTA-v6.7.md` §6 に反映した。
