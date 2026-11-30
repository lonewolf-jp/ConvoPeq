# Phase 1 レビュー対応（第 4 版）— lag の同時刻規則と初回評価値

- 作業日時: 2026-11-25 10:22
- 仕様基準: v6.6 承認版 + `SPEC-DELTA-v6.7.md`（sample 容量と lag の同時刻規則）
- ブランチ: `impl/per-entry-20261125`
- 前版: `doc/work113/20261125-0958_レビュー対応3/report.md`

## 1. 同時刻の偽・真を lag = 0 の有効値にする

**指摘**: 最後の偽観測を `o.ts < safeTs` で探していたため、lag は必ず正になり、「有効な 0」が生成されない。0 を統計に含める処理はあっても入力に到達できなかった。同時刻の扱いを決めてテストせよ。

**修正**: 規則を「同時刻の偽・真は `lag = 0` の有効値」と確定し、探索条件を `o.ts <= safeTs` に変えた（真より後の偽は引き続き候補外）。仕様は `SPEC-DELTA-v6.7.md` §5 に記録した。

**検証**: 同時刻（21,000,500 ns）に偽 sample と真 publish を置いた合成 entry で、JSONL の `safeObservationLagNs = 0`、`safeObservationLagValid = true` を確認。summary の `safeObservationLagMeasuredCount` が **JSONL の `safeObservationLagValid` 件数と一致**すること（0 を落としていないこと）と、0 件でなくなったことで統計が `null` でなくなることを確認した。

**実測でも 0 ではない有効値が出た**: 12 秒の 2 回で `safeObservationLagMeasuredCount = 6`、p50 45.3 / 46.2 ms、max 69.1 / 67.5 ms。`observationSparse` は 0。

## 2. 同時に判明した不整合：`minReaderEpochAtScan` が完了時の値だった

lag を実データで見たところ、最初の評価が「真」と記録されているのに、同じ時刻の sample は「偽」という組み合わせが出た。原因は、`recordComplete` に渡していた `minReaderEpochAtScan` と `currentEpochAtScan` が**完了した走査の値**であり、**初回評価時の値ではなかった**ことである。

**修正**: `firstScanTsNs` を書くときに、その時点の `minReaderEpoch` と `currentEpoch`（および有効フラグ）をキューの並列配列に記録し、完了時はその値を使うようにした。

**影響（重要）**: この修正で EBR の値が変わった。初回評価時の `minReaderEpoch` は完了時より小さいため、以前は「最初から安全」と誤判定していた entry が、実際には安全条件を待っていたことになる。

| 指標（EQ、12 秒） | 修正前（R3/R4） | 修正後（R4 第 4 版） |
| --- | --- | --- |
| `ebrWait` p99 / 最大 | 7.7〜8.7 µs | 69.1 ms / **630.4 ms** |
| `ebrReaderWait` 最大 | 7.7〜8.7 µs | 630.4 ms |
| `ebrPublishWait` 最大 | 0 | 0（公開が観測されず reader 側に計上） |
| `execWait` 最大 | 852 ms 級 | 221.3 ms |
| queue latency 最大 | 855〜908 ms | 851.6 ms |

**したがって、R3/R4 で報告した「EBR は µs 級」という値は、初回評価値の取り違えによる過小評価だった。** 最新の値（最大 630 ms）を正とする。

`ebrPublishWait` が 0 のままなのは、12 秒で publish 記録が 18 件しかなく、`firstScan` から安全成立までの区間に「`epochAfter` が epoch を追い越す公開」が見つからないためである（`safeWithoutPublish` に計上）。公開待ちと reader 待ちの分離は、公開記録が密になる条件（公開駆動のシナリオ）で再評価する必要がある。

## 3. 数値（同一ビルド・12 秒 × 2 回）

| 指標 | 1 回目 | 2 回目 |
| --- | --- | --- |
| 経過時間 | 15.08 s | 14.78 s |
| EQ `path=queue` 件数 | 60 | 60 |
| EQ queue 50 ms 超 / 100 ms 超 | 40 / 40 | 40 / 40 |
| EQ queue 最大 | 851.6 ms | 842.9 ms |
| EQ `ebrWait` 最大 | 630.4 ms | 618.0 ms |
| EQ `driverWait` p95 | 851.6 ms | 842.9 ms |
| EngineISR queue 50 ms 超 / 最大 | 0 / 49.7 ms | 2 / 63.6 ms |
| lag 件数 / p50 / max | 6 / 45.3 ms / 69.1 ms | 6 / 46.2 ms / 67.5 ms |
| sample 書き込み / 破棄 | 100,372 / 0 | — |

代表値（1 回目）: entry 133（EQ 123 / EngineISR 10）、tick 119、publish 18、`publishedTs` 68 / `requestOnly` 65、`publishedOrderErrors` 0、`writerOverflow` 0、`resetDeferred` 0、`skippedAtDump` 0、`safeAtDestroyOnly` 3。

## 4. 検証

| 検証 | 結果 |
| --- | --- |
| Release ビルド（`ConvoPeq`、`AudioEngineHarness`） | 成功 |
| `ctest -C Release` | **72/72 PASS**（186.6 秒） |
| 同時刻 lag = 0 の合成テスト | PASS（JSONL 0 / valid、summary 件数一致） |
| lag 件数と JSONL の一致 | PASS |
| 50 ms / 100 ms の `>` | PASS（前版から維持） |
| sample 容量 262,144 × 8 / 96 MiB | PASS（破棄 0） |
| 参照モデル `check_additivity.py`（無改変） | rc 0 |

## 5. 残る課題

1. **EBR の公開待ち分離**: publish 記録が疎なため `ebrPublishWait` が 0 に潰れる。公開駆動のシナリオで再評価する。
2. **tick の走査詳細**（`stopReason` / `headId` / `entriesScanned`）: 未取得。`tickSplitAvailable=false` を維持。
3. **`scanThread`** の Coordinator / ReleaseResources / Destructor: `Unknown`。
4. **publish の `source` / `headIdAtPublish`**: Unknown / 不明。
5. **TSan**: MSVC で未実施。残余リスクは未解消。
6. **診断 ON 構成**: 単体 TU のコンパイルのみ。

## 6. 仕様の扱い

v6.6 の 4 ファイルは変更していない。sample 容量と lag の同時刻規則は `SPEC-DELTA-v6.7.md` に記録した。初回評価値の取り違えは実装の不具合であり、仕様の変更ではない。
