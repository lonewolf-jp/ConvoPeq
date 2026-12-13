# 次段階作業 最終報告（Phase 1〜5・第 2 回）

作業日時: 2026-12-01 / 作業名称: 最終確認
対象 HEAD: `6feb87ef`（main。PR #301 / #302 マージ後）
作業環境: `%TEMP%\phase-final-20261201`（ブランチ `work/final-20261201`）
既存の `C:\VSC_Project\ConvoPeq` は変更していない。

## 0. 前提の確認

| 項目 | 結果 |
|---|---|
| 対象 main | `6feb87ef`（`merge PR #302`） |
| `cb055aa0` からの差分 | `.github/workflows/audioengine-lint.yml` と `isr-verification.yml` の 2 ファイルのみ。**ソースコードの変更なし** |
| ConvoPeq.md | `6feb87ef` から再生成（8,742,748 B、`Generated: 2026-12-01 21:49:52`） |
| 生成元との対応 | 12 ファイルを無作為抽出し、git blob の内容が生成物に含まれることを確認（不一致 0） |

ConvoPeq.md の生成対象は `build.bat` / `CMakeLists.txt` / `src/` であり、`.github/` は含まれない
（生成スクリプトの仕様）。そのため本作業の CI 修正は ConvoPeq.md には現れない。設計判断は
`src/` の実ソースを一次情報とした。

前回の作業（`cb055aa0`）で 25 run を測定済み。本作業は指示の要求を満たすため、
per-entry 計測を有効にした追加測定と、未取得だった成分分解の直接測定を行った。

## Phase 1 — 50ms Retire Latency 実測

### 1.1 判定

**PASS。現行 main は 50ms 基準を満たす。**

| 指標 | 値 |
|---|---|
| 第 2 回の測定総数 | **30 run / 3,808 entry**（per-entry 計測を有効にした 20 run を含む） |
| 50 ms 超の entry | **0 件**（3,808 件中） |
| 全体最大 latency | **27.084 ms**（閾値の 54.2%） |
| `withinThreshold=true` の run | 24/30 |
| `insufficient_observations` の run | 6/30（FAIL ではない） |

前回は 25 run（最大 19.28 ms、50ms 超 0 件）。合計 **55 run で 50ms 超 0 件**である。
今回のほうが最大値が大きいのは、bypass burst で retire を集中させた条件（F）を含むためで、
それでも 27.084 ms である。前回は per-entry 計測を行っていないため entry 総数は
run ごとの `observations` のみで、今回の 3,808 件とは合算しない。

### 1.2 測定条件（実測前に固定）

| 条件 | 内容 | run | PASS | INCONCLUSIVE | 最大 |
|---|---|---|---|---|---|
| A | live evidence ON / per-entry OFF / 8 s | 5 | 3 | 2 | 13.79 ms |
| B | live evidence ON / per-entry ON / 8 s | 5 | 4 | 1 | 13.58 ms |
| C | live evidence **OFF** / per-entry OFF / 8 s | 5 | **5** | 0 | 11.00 ms |
| D | live evidence ON / per-entry ON / **20 s** | 5 | 4 | 1 | 18.47 ms |
| E | B + `--cli-ir sampledata/impulse.wav` | 5 | 3 | 2 | 14.48 ms |
| F | B + `--cli-bypass-burst-count 40 --cli-bypass-burst-interval-ms 50` | 5 | **5** | 0 | 27.08 ms |

`--cli-bypass-burst-interval-ms` が正しいオプション名である（前回に使った
`--cli-bypass-burst-interval` は存在しない名前で、値が無視されていた）。
F 条件では観測数が **190〜210 件**になり、N_req=59 を大きく上回る。

### 1.3 3 成分とドメイン別内訳（直接測定）

前回は集計値（`retireLatencyClassified`）しか取れなかったが、今回は per-entry 計測
（`CONVOPEQ_RETIRE_RING=1`）を有効にして **entry 単位の生値**を取得した。
全 3,808 entry の分布:

| 成分 | p50 | p90 | p99 | max |
|---|---|---|---|---|
| `driverWait` | 0.001 ms | 0.011 ms | 4.202 ms | **20.806 ms** |
| `ebrWait` | 0.000 ms | 0.000 ms | 3.545 ms | **6.776 ms** |
| `execWait` | 0.000 ms | 0.005 ms | 0.010 ms | **0.021 ms** |
| `latency`（合計） | 0.013 ms | 0.041 ms | 8.414 ms | 27.084 ms |

`ebrWait` は `ebrPublishWait`（publish 待ち）と `ebrReaderWait`（Reader 待ち）に分かれる。
全 3,808 件で **`ebrPublishWait` は 0（最大も 0）**、`ebrReaderWait` の最大が 6.776 ms。
つまり EBR 待ちはすべて Reader 保持によるもので、publish 待ちではない。
`enqueueDelay`（要求から公開まで）の最大は 0.019 ms。

ドメイン別:

| domain | n | latency max | driverWait max | ebrWait max | execWait max | 50ms 超 |
|---|---|---|---|---|---|---|
| EngineISR | 200 | 27.084 ms | 20.806 ms | 6.776 ms | 0.013 ms | **0** |
| EQ | 3,608 | 0.156 ms | 0.153 ms | 0.015 ms | 0.021 ms | **0** |

**EQ ドメインは retire 遅延に寄与していない**（最大 0.156 ms）。遅延はすべて EngineISR 側で、
その内訳は `driverWait` が支配的、`execWait` は 0.021 ms 以下である。

### 1.3a 独立検算の範囲（何を再計算したか）

第 2 回 per-entry 測定（20 run）は raw JSONL が残っているため、集計 JSON だけでなく
**生データから再計算して照合した**。結果はすべて一致した。

| 項目 | 再計算 | 一致 |
|---|---|---|
| entry 総数 | 20 run の `retire_entries.jsonl` を数えて 3,808 | 一致 |
| `driverWait` p50 / p90 / p99 / max | 0.0013 / 0.0105 / 4.2021 / 20.8058 ms | 一致 |
| `ebrWait` p99 / max | 3.5327 / 6.7755 ms | 一致 |
| `execWait` max | 0.0215 ms | 一致 |
| `latency` p50 / p90 / p99 / max | 0.0135 / 0.0410 / 8.3997 / 27.0835 ms | 一致 |
| domain 別（EQ 3,608 / EngineISR 200）の最大値 | 0.156 / 27.084 ms | 一致 |
| `ebrPublishWait` 最大 | 0.0000 ms（Reader 待ちのみ） | 一致 |
| tick p50 の範囲 | 100.6106〜100.9770 ms | 一致 |
| `entries = 92 + 41 × (EQ publish 回数 − 3)` | 20 run すべてで残差 0 | 一致 |

したがって **p99・domain 別内訳・run ごとの entry 数の式は、集計 JSON だけでなく
raw データからも独立に検算できる。** 前回「集計 JSON だけでは再現できない」と
書いた項目は、raw が保存されていたため今回は再現できた。

再計算に使った生データは `raw/<run>/retire_entries.jsonl` と `raw/<run>/retire_publishes.jsonl`。
第三者が同じ計算を再実行できる。

### 1.4 Message Thread timerCallback の tick 間隔（CoordinatorLoop とは別系統）

`RetirePerEntryRecorder` の tick リングが記録しているのは、Message Thread 側の
`AudioEngine::timerCallback()`（`AudioEngine.Timer.cpp:1129-1177`）の入口時刻と前回との差である
（`intervalNs`）。**ISRCoordinatorLoop の実駆動間隔ではない。** 20 run の実測:

| 条件 | run 数 | p50 | p99 | max |
|---|---|---|---|---|
| B（8 s）/ D（20 s）通常運転 | 10 | **100.67〜100.96 ms** | 102.29〜119.18 ms | 102.42〜119.18 ms |
| E（`--cli-ir` あり） | 5 | 100.61〜100.75 ms | 196.0〜579.5 ms | 195.99〜579.46 ms |
| F（bypass burst） | 5 | 100.63〜100.98 ms | 162.7〜349.0 ms | 162.73〜349.04 ms |

（p50 が 100.61 と出るのは E の最小値。B / D だけを見ると 100.67〜100.96 ms。）

**この tick リングが測っているのは `timerCallback` の 100 ms 周期であり、
CoordinatorLoop（イベント駆動 + 1 ms timeout）ではない。** 両者は別系統である。

- CoordinatorLoop は `ISRCoordinatorLoop.cpp` の専用スレッドで、`runCoordinatorPhase()` を回す。
- `timerCallback` は Message Thread の 100 ms タイマーで、EQ driver の駆動と per-entry tick の
  記録を行う。
- したがって「CoordinatorLoop の実駆動間隔」は tick リングからは直接読めない。
  代理指標は `driverWait`（entry の公開から最初の走査までの時間）。
  この値の p90 は 0.011 ms、p99 は 4.202 ms、最大は 20.806 ms。
  p99（4.202 ms）と外れ値（20.8 ms）は周期だけでは説明できない。
  **理由を推測で埋めず、未確定として記録する**（§1.6）。

### 1.5 指示の 4 観点への切り分け

| 観点 | 実測 | 判断 |
|---|---|---|
| **起動前の滞留** | `driverWait` p50 = 0.001 ms / p90 = 0.011 ms | **p50 が短いことだけを根拠に「滞留なし」とは結論しない。** 9 割は 0.011 ms 以下だが、p99 4.202 ms・最大 20.806 ms の外れ値は滞留の可能性を排除できない。`retire_latency_post_teardown.json` の runtime stage は `pending=0` で、未回収は残っていない |
| **CoordinatorLoop の実駆動間隔** | 直接測定不可。代理指標 `driverWait` p90 = 0.011 ms / max = 20.806 ms | 9 割は 0.011 ms 以下で、走査はすぐ来る。p99 の 4.202 ms と外れ値 20.8 ms は周期だけでは説明できない（§1.6） |
| **reader 保持による EBR 待ち** | `ebrWait` p99 = 0.005 ms / **max = 6.776 ms** | EQ は 0.015 ms 以下。EngineISR の外れ値のみ 6.8 ms。`reader_registry_final.json` の maxHold(state=ok) は 13.78 ms（`PublishSubmit`）で桁が一致する |
| **回収処理自体の実行時間** | `execWait` max = **0.021 ms** | 無視できる。回収処理は遅くない |

**結論**: 遅延の主成分は EngineISR の `driverWait`（走査待ち）であり、
`execWait`（回収実行）は 3 桁小さい。EQ ドメインは駆動が行き届いており寄与しない。

走査主体別の内訳（3,808 entry）:

| 最初に走査した主体 | n | latency max | driverWait max | ebrWait max |
|---|---|---|---|---|
| `Unknown`（走査記録なし） | 2,828 | 18.469 ms | 0.069 ms | 0.015 ms |
| `CoordinatorLoop` | 540 | **27.084 ms** | **20.806 ms** | 6.776 ms |
| `WaitForDrain` | 440 | 0.091 ms | 0.088 ms | 0.004 ms |

`EngineTimerCallback` と `ReleaseResources` / `Destructor` の走査は 0 件（この実行では
`timerCallback` が最初の走査主体にならなかった）。

### 1.6 driverWait 20.8 ms の外れ値について

F 条件の 1 run で `driverWait = 20.806 ms` の entry が 1 件出た（`requestId=41`、
EngineISR / path=queue / 走査主体 CoordinatorLoop）。同時刻の他 entry は 6 ms 以下である。

調査した範囲で確認できたこと:

- `diag_phase_lock_budget_exhausted` は **20 run 中 0 件**。診断 mutex の 100 ms 期限切れではない。
- tick リングの間隔は同時刻で 100.6〜100.9 ms（通常どおり）で、Message Thread の停止ではない。
- 原因は特定できていない。**推測で埋めない。**

この外れ値は実測値として保持する。除外しない。50 ms 閾値の 42% であり、判定には
影響しないが、「CoordinatorLoop の周期だけで説明できる」とは主張しない。
**原因は未確定のまま記録する。**

### 1.7 観測数が 2 モードに分かれる原因（特定完了）

前回は「起動ごとの経路差」までで未確定だったが、per-entry 計測で**完全に特定した**。

**モード A**: entries = 133（queue 68 + drain 63 + sync 1 + drain 1）
**モード B**: entries = 92（queue 48 + drain 42 + sync 1 + drain 1）

差は **41 件**（EQ queue 20 + EQ drain 21）。**EQ ドメインの publish 回数で完全に決まる**:

```
entries = 92 + 41 × (EQ publish 回数 − 3)
```

per-entry 計測を有効にした **20 run すべてでこの式が成立**した（残差 0。raw JSONL から再計算して確認済み）:

| entries | EQ publish 回数 | 発生した run |
|---|---|---|
| 92 | 3 | 4 run（B / D / E） |
| 133 | 4 | 11 run（B / D / E、IR 有無を問わず） |
| 379 | 10 | 3 run（F: bypass burst） |
| 420 | 11 | 2 run（F: bypass burst） |

EQ の publish は 1 回あたり **queue 経路 20 件 + 続く drain 21 件**を生む。
内訳は entry の path が `queue` 20 件・`drain` 21 件であることで確認した
（`EQProcessor.Core.cpp:895-915` で `rateChanged && readGuard.active()` のとき
NUM_BANDS（=20）個の旧 `BandNode` を retire し、`m_epochAdvancePending` を立てる。
921 行目の `flushPendingEpochAdvance(PublishReason::Prepare)` がそれを publish する）。

**`prepareToPlay` の呼出回数は決定要因ではない。** 20 run のうち 1 run
（`E-ir-ringon-1`）は `[EQ_PREPARE] enter:` が 1 回でも EQ publish が 4 回だった。
publish は `prepareToPlay` 以外（`flushPendingEpochAdvance(PublishReason::TimerPending)` と
`Release`）からも起きる。数えるべきは呼出回数でなく **publish 回数**である。

publish 回数が 3 回か 4 回かは時刻依存である（同じバイナリ・同じ引数で両方が出る）。
**したがって「回収が遅い」わけではない。起動時の EQ publish が 3 回か 4 回かで
retire 件数が決まる。** 閾値（50 ms）・N_req（59）・判定条件は変更していない。

### 1.8 計測器の追加負荷

前回の wall time 比較（live ON 9.73 s / OFF 9.66 s、差 +0.08 s）に加え、
今回は per-entry 計測（96 MiB のリング）を有効にした場合の負荷を測った。

| 比較 | live ON + ring OFF (A) | live ON + ring ON (B) | 差 |
|---|---|---|---|
| 平均 wall time | 9.69 s | 10.08 s | **+0.39 s（+4.0%）** |

ring は 8 秒運転で 96 MiB を確保し、entry / tick / publish / sample の 4 リングへ
書き込む。**+4.0% は wall time の差であり、retire 経路の遅延には現れていない**
（B 条件の latency 最大 13.58 ms は A 条件の 13.79 ms と同等）。

`[CLI_PERF_RAW]` は `--cli-log-file <path>` を渡したときだけ CLI ファイルロガーに書かれる
（`MainWindow.cpp:494-513`、stdout には出ない）。これでコールバック処理時間を取得できる:

| 構成 | procTimeUsAvg | procTimeUsMax |
|---|---|---|
| live evidence ON（3 run） | 1,641 / 1,586 / 1,537 µs | 2,257 / 1,856 / 1,740 µs |
| live evidence OFF（3 run） | 1,569 / 1,570 / 1,596 µs | 2,195 / 1,829 / 1,955 µs |

平均の差は +9.4 µs（+0.6%）、最大値は ON のほうが 42 µs 小さい。run 間のばらつき
（avg の幅は ON 104 µs / OFF 27 µs）に埋もれる水準で、3 run ずつなので有意差の検定はしない。

**判定値は live evidence mode の値で妥当。** 計測器は retire 経路を歪めていない。

### 1.9 製品コードへの影響

**なし。** 測定のみで、Retire / Epoch 関連の製品コードは一切変更していない。
`prepareToPlay` の 2 回目が起きる条件も、時刻依存であることの特定までで、
コードには触れていない。

### 1.10 残る未検証

1. **driverWait 20.806 ms の外れ値の原因は未確定**（§1.6）。
2. CoordinatorLoop の実駆動間隔は直接測定していない。`runCoordinatorPhase()` の入口に
   時刻記録を足せば測れるが、製品コード変更にあたるため実施していない。
3. 測定は 1 環境（Windows 11 / このマシン / VB-CABLE + ASIO Voicemeeter）・
   1 ビルド構成（Release / MSVC）のみ。
4. **起動時の EQ publish が 3 回か 4 回かが時刻依存である条件は未特定。** 発生回数の記録まで。

## Phase 2 — audioengine-lint の fail-closed 化と常時起動

**PR #301（マージ済み `d83524ee`）/ Issue #303（クローズ済み）。**

### 実装

1. **fail-open の解消**: スクリプト不在時の `::warning::` + `exit 0` を廃止。
   - スクリプト不在 → `throw`
   - 構文エラー → `[Parser]::ParseFile` で先に検査し `throw`
   - 対象ディレクトリ不在 → `throw`
   - 対象 50 ファイル未満 → `throw`（浅い checkout を「clean」にしない）
   - スクリプトの非 0 終了 → `throw`
2. **`on.pull_request.paths` を撤去**: workflow は常時起動（push も同様）。
3. **判定ジョブ**: `Classify the change` が差分を判定し `run=true/false` を出力。
   判定不能時は `run=true`（検査する側へ倒す）。
4. **集約ジョブ `AudioEngine lint gate`**: `if: always()` で必ず実行。
   対象外なら success、対象ありで lint 未成功なら failure。

### 検証

**GitHub 上で実測**: PR #301 の CI で `Detect changed files` / `lint-audioengine` /
`AudioEngine lint gate` の 3 ジョブがすべて SUCCESS。全 21 チェックに失敗なし。

**ローカル negative test（6 ケース）**:

| ケース | 期待 | 結果 |
|---|---|---|
| 正常なツリー | PASS | rc=0、145 ファイル |
| スクリプト削除 | FAIL | rc=1（`not found - the lint gate cannot run`） |
| スクリプト構文エラー | FAIL | rc=1（`has 1 parse error(s)`） |
| 対象ディレクトリ不在 | FAIL | rc=1（`Target directory not found`） |
| 対象 0 ファイル | FAIL | rc=1（`Only 0 source file(s)`） |
| 復元 | PASS | rc=0 |

**違反注入**: `getRuntimeGraphState();` を `AudioEngine.Commit.cpp` に投入 → rc=1、
LINT-AE-001 と 009 を 2 件検出。復元済み。

**判定ロジックの実行検証**（workflow の該当行を取り出して実行）:

`Classify` の grep 8 ケース — doc のみ / `src/` 配下 / `src/` 直下 / lint スクリプト /
lint workflow / 別 workflow / `docsrc`・`tools/src`（類似名）/ 差分なし。
すべて期待どおり（`run=false` になるのは doc のみ・別 workflow・類似名・差分なしのみ）。

`gate` の Decide 5 ケース:

| run | changes.result | lint.result | 期待 | 結果 |
|---|---|---|---|---|
| false | success | skipped | 成功（対象外） | rc=0 `no lint-relevant change` |
| true | success | success | 成功 | rc=0 `linted` |
| true | success | failure | **失敗** | rc=1 |
| '' | failure | success | 成功（検査側へ倒す） | rc=0 `linted` |
| '' | failure | failure | **失敗** | rc=1 |

### 未実施

- **ブランチ保護への `AudioEngine lint gate` 登録**。リポジトリ設定であり管理者権限が必要。
  コード変更では完結しない。
- doc のみの PR を実際に CI で走らせること。1 本の PR で CodeQL（c-cpp は実測 57〜71 分）と
  ASan（実測 1 時間 26 分）が丸ごと走るため、判定ロジックの実行検証で代替した。

## Phase 3 — EpochDomain 横断調査

**修正なし。調査のみ。**

`src/tests/` で `EpochDomain` に言及するのは 17 ファイル。うち `tsan-substrate/`（2 件）は
engine を起動しないため対象外とし、**残り 15 ファイルを分類した**。

| 分類 | 件数 | 干渉リスク | 対応 |
|---|---|---|---|
| A（テスト専用ドメイン） | 12 ファイル | なし（engine から参照されない） | 不要 |
| B（本番 provider 経路の統合検証） | 1（T10-c） | 意図的な共有 | **変更しない** |
| C（非同期回収を期待値に含む） | 7 ファイル（A と重複） | なし | 不要 |

T10-c（`V11EngineRetireProtectionTests.cpp:2409`）は「本番 provider（EpochDomain）経路で
ring に 1 件入り quarantine しない」ことの検証であり、共有ドメインでなければ主張が成立しない。
**指示どおり維持する。**

干渉の機序（#299 で確定）: engine の `EpochDomain` は `AudioEngine.CtorDtor.cpp:92` で
`m_retireRouter` に渡され、CoordinatorLoop が 1 ms timeout で `runCoordinatorPhase()` を回し、
末尾の `drainDeferredRetireQueues(false)`（`AudioEngine.Threading.cpp:700`）が
`tryReclaim` を実行する。engine 共有ドメインで enqueue 後の状態をサンプルで読むテストは
この回収と競合し得る。テスト専用ドメインは engine から見えないため構造的に競合しない。

成果物: `epochdomain-inventory.md`（詳細な分類表）

## Phase 4 — Issue #252

**未完了のまま**（指示どおり完了扱いにしない）。Issue #252 は OPEN で維持。

- **48 時間以上あけた独立再測定: 未実施。** 48 時間の経過が必要で、本セッションでは
  満たせない。キャンペーン 1 と 2 の間隔は 4 時間で、時間的独立性がない。
- **ETW による ASIO 初期化の帰属確認: 未実施。** 管理者権限が必要。
  実行条件が整ってから別途実施する。
- **S2 の約 500 ms の帰属は未確定。** アプリ側かドライバ側かの切り分けはできていない。

調査で判明した点（現行 main との照合）:

| コミット | 内容 | S2 への影響 |
|---|---|---|
| `2e2239e6` | `AsioBlacklistSetup.h` 新設（ブラックリストの用意と失敗通知を `MainWindow` から切り出し） | ASIO デバイス解決の前提条件。初期化時間そのものは変えない |
| `2a5c60f0` | `AppDataRoot.h` 新設、`CONVOPEQ_APPDATA_DIR` 導入 | **設定の読込先が変わり得る**。`campaign2.py` を再実行する際は同環境変数を設定しない（当時と同じ実 `%APPDATA%\ConvoPeq` を使う）必要がある |

測定資産（`campaign2.py` / `judge_gate.py` / `campaign2_handoff.md`）が main に存在することを
確認した。判定条件（600 ms / IQR 30% / キャンペーン間差 10%）は変更しない。

成果物: `issue252-survey.md`

## Phase 5 — 記録整備

### 5-1 GITHUB_PATH（PR #302 マージ済み `6feb87ef` / Issue #304 クローズ済み）

`$exe | Out-File -Append -FilePath $env:GITHUB_PATH` は実行ファイルのパスを書いており、
`PATH` には入らない。`GITHUB_PATH` はディレクトリ専用である。

**後続 step での利用箇所を確認した**:

- 監査スクリプト `isr-verify-clang-tidy-audit.ps1` は `CONVOPEQ_CLANG_TIDY_PATH` を**優先**し、
  `Get-Command clang-tidy`（PATH 探索）はフォールバックとしてのみ使う。
- 同じ step が `CONVOPEQ_CLANG_TIDY_PATH` を `GITHUB_ENV` に出しているため、
  **直ちに機能障害は起きていなかった**（#298 が通った理由）。
- しかしフォールバック経路は無効だった。`CONVOPEQ_CLANG_TIDY_PATH` が渡らなくなると、
  ランナー既定の LLVM（22 未満）を拾って `STL1000: Unexpected compiler version` で落ちる
  （#297 と同じ症状）。

**したがって修正が必要と判断し、`Split-Path -Parent $exe` に変更した。**
workflow 内のもう 1 つの `GITHUB_PATH` 書込み（npm prefix、155 行目）は既にディレクトリを
書いているため対象外。

### 5-2 ゲート数の照合（CI ログを根拠に確定）

根拠は 2 つの CI run のログを `[INFO] tier=exhaustive run: <script>` で抽出して照合したもの。
推測は使っていない。

- main（停止）: run `46579564969` / job `142410411857`
- PR #298（完走）: run `46586043809` / job `142432077380`

| 数値 | 意味 | 出所 |
|---|---|---|
| **174** | tier runner が宣言しているスクリプト行数 | `isr-run-tiered-verification.ps1` の一覧 |
| **171** | PR #298 で実際に実行されたゲート数（実行回数） | run `46586043809` のログ |
| **163** | 171 のうち重複を除いた distinct なスクリプト数 | 同上 |
| **102** | main が停止までに実行したゲート数（distinct 100） | run `46579564969` のログ |
| **69** | main で未実行だった数（171 − 102） | 両ログの差分 |

`102 + 69 = 171` で一致する。main の 102 件の列は PR #298 の 171 件の列の**先頭 102 件と
完全一致**することを確認した（`pr_gates[:len(main_gates)] == main_gates`）。

**前回の「63」は誤りで、正しくは 69。** 63 の出所は当時の作業ログに残っておらず特定できない。

171 と 163 の差 8 は、8 スクリプトが 2 回走っているため:
`v5` / `v6` / `v7` / `v8` / `v9` / `governance-registries` / `retire-escalation-safety` /
`runtime-semantic-schema-v16`。宣言側の重複は 11 件（上記 8 + `v73-admission-funnel` /
`v73-residency-telemetry` / `v73-shutdown-reclaim`）で、後者 3 件は main の停止位置より後ろに
あるため実行回数には現れない。

**混同してはいけない数値**:

| 分類 | main（停止） | PR #298（完走） |
|---|---|---|
| ゲート総数（宣言） | 174 | 174 |
| 実行されたゲート数 | 102 | 171 |
| distinct なスクリプト数 | 100 | 163 |
| `[PASS]` 行数 | 175 | 247 |
| `[FAIL]` 行数 | 0 | 0 |
| `[PASS] tiered verification completed` | **0（未到達）** | **1** |
| `status=skipped` | 1 | 1 |

`[PASS]` 行数がゲート数より多いのは、1 ゲートが複数の `[PASS]` を出すため。
`status=skipped` の 1 件は `isr-rebuild-admission-8_1-metrics.ps1` の `reason=log_not_found`
であり、**ゲートではなくメトリクス評価**。

**完走の判定は `[PASS] tiered verification completed. tier=exhaustive` の有無で行う。**
`[FAIL] 0` は完走を意味しない（main は 102 番目で停止し、残り 69 は一度も実行されていない）。

`AGENTS.md` の該当節に未実行数 69 と各数値の区別を追記して訂正した。

成果物: `gate-counts.md`

## 成果物と PR

| Phase | 成果物 | PR / Issue | 製品コード変更 |
|---|---|---|---|
| 1 | `verdict.md` / `measurements.csv` / `raw/`（55 run） | なし（報告のみ） | なし |
| 2 | `.github/workflows/audioengine-lint.yml` | **#301（マージ済み）** / #303（クローズ） | なし |
| 3 | `epochdomain-inventory.md` | なし（調査のみ） | なし |
| 4 | `issue252-survey.md` | #252 は OPEN で維持 | なし |
| 5-1 | `.github/workflows/isr-verification.yml` | **#302（マージ済み）** / #304（クローズ） | なし |
| 5-2 | `gate-counts.md` + `AGENTS.md` 訂正 | なし（記録） | なし |

## 実測根拠

| 主張 | 根拠 |
|---|---|
| 現行 main は 50ms を満たす | 55 run（前回 25 の集計 + 今回 30）。今回の per-entry 生値 3,808 件。判定は `ISRHB.cpp:779-791` |
| 遅延の主成分は driverWait | `retire_entries.jsonl` の entry 単位成分、全 3,808 件（`driverWait` max 20.806 / `execWait` max 0.021 ms） |
| EQ ドメインは寄与しない | 3,608 entry の latency max 0.156 ms |
| 観測数 2 モードの原因 | **EQ publish 回数**と entry 数が全 20 run で `92 + 41 × (publish − 3)` に対応（raw から検算済み）。`prepareToPlay` 回数との 1 対 1 対応は**根拠がない**（`EQ_PREPARE` の実測ログは残っていない） |
| CoordinatorLoop の周期は直接測れない | tick リングは `timerCallback`（100 ms、実測 p50 は全 20 run で 100.61〜100.98 ms）を記録しており別系統 |
| lint が fail-closed になった | ローカル 6 ケース + PR #301 の CI 3 ジョブ SUCCESS + 判定ロジック 13 ケース |
| ゲート数 171 / 未実行 69 | run `46579564969` と `46586043809` のログ突合、先頭 102 件の完全一致 |

## 未検証事項・残存リスク

1. **driverWait 20.806 ms の外れ値の原因は未確定。** 診断 mutex の予算枯渇（0 件）でも
   Message Thread 停止（tick 間隔は正常）でもない。50ms 閾値の 42% で判定には影響しない。
2. **CoordinatorLoop の実駆動間隔は直接測定していない。** 入口に時刻記録を足せば測れるが、
   製品コード変更にあたるため実施していない。
3. **起動時の EQ publish が 3 回か 4 回かが時刻依存である条件は未特定。** 発生回数の記録まで。
4. **Phase 1 の測定は 1 環境・1 ビルド構成のみ。** 他のマシン・他の音声デバイスでは未測定。
5. **Phase 2 の必須チェック登録は未実施。** ブランチ保護の設定であり管理者権限が必要。
6. **doc のみの PR を CI で走らせていない。** 判定ロジックの実行検証で代替した。
7. **Phase 4 は未完了。** 48 時間待ちと ETW 権限が前提。
8. **Phase 3 は静的分類。** 全テストを実行して不安定でないことを網羅確認したわけではない。
9. **per-entry 計測は wall time を +4.0% 増やす。** retire 経路の遅延には現れていないが、
   通常の性能測定では無効にしておくのが妥当。

## アーキテクチャ不変条件への影響

| 不変条件 | 影響 |
|---|---|
| RT で lock/malloc/delete をしない | 変更なし（Phase 1 は測定のみ） |
| RT に判断・回復権限を追加しない | 変更なし |
| RuntimeWorld は Publish 後 immutable | 変更なし |
| Validation 失敗時は Publish しない | 変更なし |
| Publish/Crossfade/Retire の決定権を増やさない | 変更なし |
| Retire は Epoch を経由する | 変更なし |
| Delete は Deferred 側で実行する | 変更なし |
| Observer に副作用・所有権を持たせない | 変更なし |
| HealthMonitor に Recover authority を持たせない | 変更なし |
| Atomic は既存 Wrapper と MemoryOrder 方針に従う | 変更なし |
| Shutdown の所有権・回収順序を崩さない | 変更なし |
| テストの assertion を弱めて PASS させない | 変更なし（Phase 3 はテストを変更していない） |

Phase 2 / 5-1 は CI 設定のみで、製品コードとランタイムには触れていない。
