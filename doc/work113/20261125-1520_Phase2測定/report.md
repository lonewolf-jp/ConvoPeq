# Phase 2 測定 — 通常シナリオ A と公開駆動シナリオ B

- 作業日時: 2026-11-25 15:22（測定は 15:16〜15:22）
- 仕様基準: v6.6 承認版 + `SPEC-DELTA-v6.7.md`（変更なし）
- ブランチ: `impl/per-entry-20261125`
- 承認: Phase 2 の測定開始のみ（B-11 ゲート変更・Push・PR・merge は未承認）

## 1. 実施した測定

| シナリオ | 実行 | 時間 | 駆動 |
| --- | --- | ---: | --- |
| A（通常） | `ConvoPeq.exe` | 20 s | 追加の駆動なし |
| B（公開駆動） | 測定ハーネス | 20 s | publish 170 ms / driver 5 ms / producer 140 ms |
| B 参考（app で駆動を試した記録） | `ConvoPeq.exe` | 20 s | bypass burst 100 ms 交互 ×190 |
| B2（追加・1 窓 1 件以下を意図した周期条件） | 測定ハーネス | 20 s | publish 170 ms / driver 5 ms / producer 200 ms |

A と B は**独立した実行・独立した記録**である（実行ディレクトリ・出力ファイル・開始終了時刻を分けている）。B の本体にハーネスを使った理由は §4 に書く。

測定はすべて同じバイナリで行った。ビルドは 1 回だけである。測定中に他のビルドやテストは走らせていない。

### 1.1 環境

| 項目 | 値 |
| --- | --- |
| OS | Windows-11-10.0.26300 (AMD64) |
| `ConvoPeq.exe` | 48,062,976 B / SHA-256 `a3745a44…` |
| ハーネス | 393,728 B / SHA-256 `85eb23ce…` |
| 計測の有効化 | `CONVOPEQ_RETIRE_RING=1`、`CONVOPEQ_RETIRE_RING_OUT=<各ディレクトリ>/retire_entries.jsonl` |
| ビルド | MSVC Release（`build\ConvoPeq_artefacts\Release`） |

各実行の `run.json` にコマンド・作業ディレクトリ・開始/終了時刻・経過・終了コードを残した。

## 2. シナリオ A（通常・20 秒）

開始 2026-11-25T15:16:49、終了 15:17:12、経過 23.01 s（20 s の測定 + 終了処理）、終了コード 0。

| 指標 | EQ | EngineISR |
| --- | ---: | ---: |
| entry 件数 | 123 | 10 |
| `path=queue` 件数 | 60 | 8 |
| queue 50 ms 超 / 100 ms 超 | 40 / 40 | 0 / 0 |
| queue latency p50 / p95 / 最大 | 167.4 / 891.1 / **891.1 ms** | 6.8 / 42.9 / 42.9 ms |
| `ebrWait` p50 / p95 / 最大 | 0 / 0.009 / **605.7 ms** | 0 / 39.7 / 39.7 ms |
| `ebrPublishWait` 最大 | **0** | **0** |
| `ebrReaderWait` 最大 | 605.7 ms | 39.7 ms |

- publish 18 件（EQ 4 / EngineISR 14）、sample 88,614 件、破棄 0。
- `safeObservationLagMeasuredCount` 6（p50 44.5 ms / p95 99.0 ms / 最大 99.0 ms）。
- `safeWithoutPublish` 3、`safeAtDestroyOnly` 3。
- **claim busy 0（reclaim 0 / peekHead 0）**。
- `scanThread` 内訳: Unknown 91、EngineTimerCallback 20、WaitForDrain 22（CoordinatorLoop・ReleaseResources・Destructor は 0 件）。

## 3. シナリオ B（公開駆動・20 秒）

開始 2026-11-25T15:22:19、終了 15:22:40、経過 20.23 s、終了コード 0。エンク 143 件・回収 143 件・publish 118 回（終了処理の 4 回を含めて記録は 122 件）・driver 呼出し 3,471 回。

| 指標 | EQ |
| --- | ---: |
| entry 件数 | 143 |
| `path=queue` 件数 | 143 |
| queue 50 ms 超 / 100 ms 超 | 105 / 64 |
| queue latency p50 / p95 / 最大 | 91.0 / 166.8 / 171.9 ms |
| `ebrWait` p50 / p95 / 最大 | 84.1 / 161.4 / **170.2 ms** |
| **`ebrPublishWait` p50 / p95 / 最大** | **84.1 / 161.4 / 170.2 ms** |
| `ebrReaderWait` p50 / p95 / 最大 | 0 / 0 / **0** |
| `ebrPublishWait > 0` の entry | **117 / 143（82%）** |
| `ebrReaderWait > 0` の entry | 0 |

- **`ebrPublishWait` は実際に測定できている**。0 ではない値を 117 件で観測し、p50 が 84.1 ms、最大が 170.2 ms である。publish 間隔 170 ms に対して妥当な値で、`ebrWait` と一致する（安全成立が publish そのものであるため）。
- `ebrReaderWait` が 0 なのは、このシナリオに reader（audio 側の読者）が居ないためである。publish 待ちと reader 待ちの**分離**は、publish 側が 170 ms・reader 側が 0 として出ており、分離自体は機能している。
- `safeWithoutPublish` 0、`safeAtDestroyOnly` 0、publish リング破棄 0、entry リング破棄 0。
- `safeObservationLagMeasuredCount` 117（p50 3.0 ms / p95 6.0 ms / 最大 6.6 ms）。
- **claim busy 0（reclaim 0 / peekHead 0）**。
- `scanThread` は 143 件すべて Unknown（ハーネスは `setScanThread` を呼ばない）。

### 3.1 なぜ producer 140 ms なのか

キューは FIFO で先頭だけを評価する。1 回の publish 窓に entry が複数あると、先頭の 1 件だけが「publish より前に初回評価される」状況になり、残りは publish で epoch が進んだ後に初回評価されるため `ebrPublishWait = 0` になる。実際、producer 20 ms（1 窓 8 件）では 12〜13% しか publish 待ちにならなかった。そこで、1 publish 窓に複数の entry が発生することを抑える条件として producer 140 ms を採用し、82% の entry で publish 待ちを観測した。

**この条件は「1 窓 1 件以下」を保証するものではない**。producer 140 ms は publish 170 ms より短いので、20 秒で publish 118 回に対し enqueue は 143 件になり、複数件が入る窓も残る。厳密な条件での追加測定は §3.2 に分けた。

**この性質自体が測定上の知見である**: publish 待ちは「初回評価が publish より先」の entry にしか現れない。バックログがあると、後続の entry は publish 後の初回評価になる。

### 3.2 追加測定: 1 publish 窓 1 件以下を意図した周期条件（B2）

producer の周期を publish の周期より長くすると（producer 200 ms > publish 170 ms）、隣り合う publish の間の enqueue は通常 1 件以下になる。この条件で 20 秒の追加測定を行った。B の再測定ではなく、条件を厳密にした補足である。

**留保**: ハーネスは producer と publisher を `sleep_for` で周期実行する。`sleep_for` は指定時間以上の待機を保証するもので、publish の間隔の上限は保証しない。したがって「1 窓 1 件以下」は周期条件からの期待であって、任意の実行での保証ではない。実測した全窓の最大値は raw timestamp で確認した（下の表）。

開始 2026-11-25T16:13:33、終了 16:13:54、経過 21.53 s、終了コード 0。enqueue 100 件・回収 100 件・publish 118 回・driver 呼出し 3,400 回。

| 指標 | 値 |
| --- | ---: |
| entry 件数 | 100 |
| `ebrPublishWait > 0` の entry | **98 / 100（98%）** |
| `ebrPublishWait` p50 / p95 / 最大 | 87.2 / 159.5 / 171.5 ms |
| `ebrReaderWait` 最大 | 0 |
| `ebrWait` 最大 | 171.5 ms |
| `safeWithoutPublish` / 破棄（entries・publishes・samples） | 0 / 0 |
| claim busy | 0（reclaim 0 / peekHead 0） |
| `safeObservationLagMeasuredCount` | 98（p50 3.1 ms / 最大 7.1 ms） |
| `t0Source` | published 100 / requestOnly 0 |
| EQ queue 50 ms 超 / 100 ms 超 / 最大 | 74 / 45 / 174.7 ms |

98% で正の `ebrPublishWait` を観測し、p50 が publish 間隔 170 ms の約半分（87.2 ms）になった。待ち 0 の 2 件は、`currentEpochAtScan` が `epoch + 1` であり、enqueue の後・初回走査の前に publish が起きて既に安全だった entry である。

**publish 窓ごとの enqueue 数（raw timestamp での確認）**: entry の `requestTsNs` と publish の `tsNs` を突き合わせた。

| 条件 | 窓数 | 1 窓の enqueue 最大 | 内訳（0 件 / 1 件 / 2 件…） |
| --- | ---: | ---: | --- |
| B（producer 140 ms） | 121 | **2** | 4 / 91 / 26 |
| B2（producer 200 ms） | 121 | **1** | 21 / 100 / 0 |

B では 26 窓で 2 件入っており、「1 件以下を保証」とは言えないことが確認できる。B2 は実測した 121 窓すべてで 1 件以下だった。ただしこれは**この実行で観測された事実**であり、スケジューリングによる将来の保証ではない。

この確認は raw JSONL の timestamp だけで行った。再測定はしていない。

## 4. app で公開駆動を試した記録（参考）

開始 15:17:12、終了 15:17:35、経過 22.80 s、終了コード 0。`--cli-bypass-burst-count 190 --cli-bypass-burst-interval-ms 100 --cli-bypass-burst-alternate 1`。

| 指標 | 値 |
| --- | --- |
| entry 件数（保持） | 1,159（リング破棄 2,051） |
| publish | 95（EQ 79 / EngineISR 16） |
| EQ queue 件数 / 50 ms 超 / 100 ms 超 | 559 / 439 / 60 |
| EQ queue 最大 | 846.4 ms |
| EQ `ebrWait` 最大 | 638.7 ms |
| **EQ `ebrPublishWait` 最大** | **0** |
| `safeWithoutPublish` | 28 |
| claim busy | 0 |

publish は 95 回起きているのに `ebrPublishWait` は 0 のままである。理由は 2 つ。

1. アプリのドライバは「publish してから同じ呼出しで reclaim する」ため、entry が初回評価される時点で epoch は既に進んでいる（`currentEpochAtScan > epoch` → 公開待ち 0）。
2. entry リング（1 書き手 1,024 件）が 3,210 件中 2,051 件を破棄しており、初期の entry は残っていない。

このため B の本体は、publish と reclaim を別スレッドに分けたハーネスで測った。ハーネスは同じ `EpochDomain`・同じ `DeferredDeletionQueue`・同じ per-entry 記録・同じ dump を使う。ソースは `publish_driven_harness.cpp`（本ディレクトリ）。

## 5. 承認時の確認事項への回答

| # | 確認事項 | 回答 |
| --- | --- | --- |
| 1 | A と B は独立した実行・独立した記録 | 独立（`scenario_A/`、`scenario_B/`、開始終了時刻・引数・出力を分離） |
| 2 | 各シナリオの開始・終了時刻と計測条件を残す | `run.json` と `environment.json` に保存 |
| 3 | `ebrPublishWait` を実際に測定できたか（0 だけで判断しない） | B で 117/143 件が 0 超、p50 84.1 ms・最大 170.2 ms。B2（1 窓 1 件以下を意図した条件。実測した 121 窓の最大は 1 件）では 98/100 件が 0 超、p50 87.2 ms・最大 171.5 ms。A と B 参考（app）は 0 で、その理由も記載 |
| 4 | 未達の正確な報告 | `tickSplitAvailable=false`。`scanThread` は A で Unknown 91 / EngineTimerCallback 20 / WaitForDrain 22 で、CoordinatorLoop・ReleaseResources・Destructor は 0 件（未観測）。`source` は全件 Unknown、`headIdAtPublish` は全件未取得、TSan 未実施 |
| 5 | claim busy を両シナリオで記録 | A 0（reclaim 0 / peekHead 0）、B 0（0 / 0）。B 参考（app）も 0 |
| 6 | v6.6 承認条件と v6.7 差分を変更しない | 変更なし（仕様ファイルは無改変） |

## 6. 測定で分かったこと

1. **公開待ちは測れる**。切り分けの条件は「entry の初回評価が publish より先」であること。B では 82%、1 窓 1 件以下を意図した B2（実測 121 窓の最大 1 件）では 98% の entry が該当し、`ebrPublishWait` が `ebrWait` と一致した（reader が居ないため）。
2. **アプリの通常運転では公開待ちが出ない**。ドライバが publish と reclaim を同じ呼び出しで行うため、初回評価時には epoch が進んでいる。A の `ebrPublishWait=0` は「待ちが無い」ではなく「この構造では発生しない」である。
3. **entry リングの取りこぼし**。app の 20 秒（B 参考）では 3,210 件中 2,051 件が破棄された。1 書き手あたり 1,024 件の容量に対し、bypass バーストが entry を大量に作るためである。破棄は summary の `dropped.entries` に出る。
4. **reclaim の呼出し頻度**。A と B 参考で sample は 88,614 / 105,561 件、うち 99.7% が 10 µs 未満の間隔で、平均 4〜5 千回/秒で呼ばれている。`scanThread` が Unknown のままの呼出しが大半で、呼出し元を特定できていない（既存の性質で、今回の変更によるものではない）。sample リングの容量 262,144 に対しては 20 秒で余裕がある。

## 7. 未達（変更なし）

- `tickSplitAvailable=false`（`tryReclaim` が走査結果を返さない）。
- `scanThread` の Coordinator / ReleaseResources / Destructor は `Unknown`。
- publish の `source` と `headIdAtPublish` は未取得（全件 0 / 全件未取得）。
- TSan は MSVC で未実施。72/72 の成功を TSan の代替とはしない。
- 診断 ON のフルビルドは未実施（単体 TU のコンパイルのみ）。
- A の `t0Source` は published 68 / requestOnly 65。requestOnly の entry は公開時刻（`publishedTs`）を取れていない経路で enqueue されており、`enqueueDelay` の解釈には注意が要る（EBR の分解は publish 記録と sample で行うため影響しない）。

## 8. あわせて直した軽微なドキュメント

指摘のとおり、クラス説明に「ロックフリー MPMC 削除キュー」が残っていたので、`producer はロックフリー MPMC / consumer は 1 回に 1 人` に統一した（ファイル先頭の契約と同じ表現）。

## 9. 検証

| 検証 | 結果 |
| --- | --- |
| `ctest -C Release` | 72/72 PASS（182.9 秒、測定前のビルドで実施） |
| `sizeof(DeferredDeletionQueue)` | 246,080 B（ベースと一致・不変） |
| 計測無効時の確保 | 0 回（前版から不変） |
| summary の新フィールド | `consumerClaimBusy` / `consumerClaimBusyReclaim` / `consumerClaimBusyPeek` |

## 10. 残る課題

1. 公開待ちの測定条件（初回評価が publish より先）を仕様の測定手順に反映するかは要判断。現状は本報告の条件で再現できる。
2. entry リングの容量（1 書き手 1,024 件）は、公開駆動で entry が大量に出る条件では不足する。破棄件数は summary に出るので、測定時は必ず確認する。
3. reclaim の呼出し頻度（4〜5 千回/秒）と呼出し元の特定。
4. tick 走査詳細・`scanThread`・`source`・`headIdAtPublish`・TSan は未達のまま。
