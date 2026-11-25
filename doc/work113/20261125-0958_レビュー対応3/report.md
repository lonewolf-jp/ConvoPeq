# Phase 1 レビュー対応（第 3 版）

- 作業日時: 2026-11-25 09:58
- 仕様基準: v6.6 承認版 + `SPEC-DELTA-v6.7.md`（sample 容量。2026-11-25 承認）
- ブランチ: `impl/per-entry-20261125`
- 前版: `doc/work113/20261125-0938_レビュー対応2/report.md`

## 1. 50 ms / 100 ms の境界

**指摘**: `>=` で数えており、「50 ms 超」という指標名（`>`）と一致していなかった。summary の `queueOver50ms` が report と食い違った。

**修正**: 全 entry と `path=queue` の両方で **`>` に統一**した（50 ms・100 ms とも）。

**検証**: ちょうど 50 ms、50 ms + 1 ns、ちょうど 100 ms、100 ms + 1 ns の 4 件を記録し、summary の `queueOver50ms` / `queueOver100ms` が JSONL から `>` で数え直した値と一致することをテストで確認した。境界値そのものは超過に含まれない。

## 2. `safeObservationLag` の未算出と実測 0 の区別

**指摘**: 未算出でも summary が 0 を出しており、実測 0 と区別できなかった。0 の実測値も統計から落ちていた。

**修正**:

- entry ごとに `safeObservationLagValid` を出力する（`true` = 算出できた）。
- 算出できた entry は **0 も含めて**統計に入れ、件数を `safeObservationLagMeasuredCount` に出す。
- 算出できた entry が 0 件のときは `p50` / `p95` / `max` を **`null`** にする。
- 算出は 2 段階にした（同時刻の並び順に依存しない）。まず「最初に真を観測した時刻」を求め、次に「その時刻より前の最後の偽」を求める。

**実測結果**: 12 秒の 3 回で `safeObservationLagMeasuredCount` は **0**、`p50/p95/max` は `null`。

**理由（重要）**: 今回の実行では、entry が最初に評価された時点で既に安全条件が真だった（`safeTs = firstScan`、`ebrWait = 0`）。安全条件を待った 3 件は `drainAll` 経由で破棄されており、真を観測する sample/publish が無い（`safeAtDestroyOnly`）。つまり「偽 → 真」の遷移を観測した entry が存在せず、**lag は算出できないのが正しい**。0 を「ずれ無し」と読まない形で出力している。

## 3. sample 容量の変更（承認済み）

`SPEC-DELTA-v6.7.md` のとおり、sample リングを 1 本 262,144 件 × 8 本 = **96 MiB** にした。計測有効時だけ確保する条件は変えていない。

**検証**:

| 検証 | 結果 |
| --- | --- |
| summary `sampleRingCapacity` | 262,144 |
| summary `sampleRingBytes` | 100,663,296 |
| 12 秒実行の sample 書き込み / 保持 / 破棄 | 80,428〜109,878 / 同数 / **0** |
| ピーク Working Set（8 秒、無効 → 有効） | 448,815,104 B → 547,708,928 B（差 98,893,824 B ≈ 94.3 MiB） |

容量を増やした結果、**破棄は 0 になり、sample は全件保持**される。リング別の偏りは残るが、1 本でも 20 秒分を保持できる容量にしたため欠測しない。

## 4. 最終実行の数値（同一ビルド・12 秒 × 3 回）

| 指標 | 1 回目 | 2 回目 | 3 回目 |
| --- | --- | --- | --- |
| 経過時間 | 14.76 s | 15.44 s | 14.70 s |
| EQ `path=queue` 件数 | 60 | 60 | 60 |
| EQ queue 50 ms 超 | 40 | 40 | 60 |
| EQ queue 100 ms 超 | 40 | 40 | 40 |
| EQ queue 最大 | 855.3 ms | 907.7 ms | 864.8 ms |
| EngineISR queue 50 ms 超 | 0 | 2 | 0 |
| EngineISR queue 最大 | 39.6 ms | 74.7 ms | 42.2 ms |
| `ebrWait` 最大（EQ） | 7.9 µs | 7.7 µs | 14.0 µs |
| sample 書き込み / 破棄 | 80,428 / 0 | 109,878 / 0 | 85,980 / 0 |
| lag 算出件数 | 0 | 0 | 0 |

代表値（1 回目）: entry 133（EQ 123 / EngineISR 10）、tick 119、publish 18、`publishedTs` 68 / `requestOnly` 65、`publishedOrderErrors` 0、`writerOverflow` 0、`resetDeferred` 0、`skippedAtDump` 0、`safeAtDestroyOnly` 3、`safeWithoutPublish` 3、`observationSparse` 0。

50 ms 超が 3 回目だけ 60 になったのは、20 件が 50〜100 ms の帯に入ったためで、100 ms 超は 40 のままである（run 間のばらつき）。

## 5. 検証

| 検証 | 結果 |
| --- | --- |
| Release ビルド（`ConvoPeq`、`AudioEngineHarness`） | 成功 |
| `ctest -C Release` | **72/72 PASS**（191.1 秒） |
| 境界テスト（50 ms / 100 ms の `>`） | PASS |
| lag の未算出表現（`null` と件数） | PASS |
| 容量（262,144 / 100,663,296 B） | PASS |
| 参照モデル `check_additivity.py`（無改変） | rc 0 |
| 非干渉（12 秒・無効） | 14.33 秒（計測有効は 14.70〜15.44 秒） |

## 6. 残る課題

1. **tick の走査詳細**（`stopReason` / `headId` / `entriesScanned`）: `tryReclaim` が結果を返さないため未取得。`tickSplitAvailable=false` を維持。
2. **`scanThread`** の Coordinator / ReleaseResources / Destructor: `Unknown` のまま。
3. **publish の `source` / `headIdAtPublish`**: Unknown / 不明のまま。
4. **TSan**: MSVC で未実施。残余リスクは未解消。ASan や反復ストレスを TSan 相当とは扱わない。
5. **診断 ON 構成**: 単体 TU のコンパイルのみ。フルビルドは未実施。
6. **`safeObservationLag`**: 実測の遷移が無いため 0 件（未算出）。観測できる条件（偽 → 真）が発生する測定で評価する。

## 7. 仕様の扱い

v6.6 の 4 ファイルは変更していない。sample 容量は `SPEC-DELTA-v6.7.md` に差分として記録した（承認済み）。
