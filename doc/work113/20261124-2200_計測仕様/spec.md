# 退役遅延の per-entry 計測仕様（EQ と EngineISR を分離する）

- 作業日時: 2026-11-24 22:00
- 対象: `RetireLatencyRecorder`（`src/audioengine/ISRRetireLatency.h`）、EQ 退役ドライバ（`AudioEngine.Timer.cpp`）、Coordinator ループ（`AudioEngine.Threading.cpp`）
- 前提: 99 実行の測定（`doc/work113/20261124-1610_ISR裾測定/report.md`）で、EQ は `queue` 経路の 66.7% / 84.6% が 50 ms を超え、EngineISR は 8/99（8.1%）だった。`driverWait` は複数成分（ティック待ち・停止・先頭詰まり）の混合で、集計値では分離できない
- 改訂: 2026-11-24 22:40 時間成分の重複を解消（旧 `tickWait` の定義を撤回し、ギャップの 2 分割に変更）
- 制約: 閾値・gate・シナリオは変更しない。RT スレッドに動的確保・ロック・ファイル I/O を足さない。退役の挙動（回収時期・順序）を変えない

## 1. 何を分離するか

`driverWait = firstScanTs - enqueueTs` を、**重ならず足し合わせると `driverWait` に戻る**成分に分ける。

| 成分 | 定義 | 現在の記録 |
| --- | --- | --- |
| `tickWait` | ティックの周期で説明できる時間（走査が自分に到達しなかったのではなく、走査機会がなかった分） | 無い（`firstScanTs` だけ） |
| `queueWait` | 走査が自分に到達しなかった時間（別の entry が先頭で停止、または走査件数の上限） | 無い |
| `stallWait` | ティック間隔が公称周期 + 許容を超えた分（メッセージスレッドの占有） | 無い |
| `scanDelay` | 最後のティックから走査までの時間 | 無い |
| `ebrWait` | 走査から `safeTs` まで（epoch の安全条件待ち）。`driverWait` の外側 | `ebrWaitNs` にある（公開時刻との対応は無い） |

**旧案は `tickWait` を「最後のティックまでの経過」と定義していたため、`stallWait` と時間が重複する。** 例: ティックが 100 / 200 / 500 ms、走査が 550 ms のとき、旧 `tickWait` は 500 ms、旧 `stallWait` は 195 ms（旧式 `interval - 周期 - 許容`）で和が 695 ms になり、`driverWait` 550 ms を超える。許容を引かない数え方なら 295 ms で和は 795 ms になる。どちらでも超える。現在の定義は 5.2 のとおりギャップを 2 分割するので、この重複は起きない。

既存の `Observation` 構造体には `enqueueTsNs` / `firstScanTsNs` / `safeTsNs` / `driverWaitNs` / `ebrWaitNs` / `execWaitNs` / `path` / `epoch` / `minReaderEpoch` がすでに入っている（`kObservationCapacity = 256`）。**新しいリングを起こすのではなく、このリングを拡張して dump する。**

## 2. 追加する記録

### 2.1 entry リング（既存の拡張）

| 追加フィールド | 型 | 意味 |
| --- | --- | --- |
| `domain` | `uint8_t` | `RetireDomainId`（EngineISR / EQ） |
| `lastTickBeforeScanNs` | `uint64_t` | `firstScanTs` より前（厳密に小さい）で最も新しいティック時刻（0 = 未観測） |
| `tickIndexAtScan` | `uint32_t` | そのティックの通し番号（tick リングとの突き合わせ用） |
| `epochAtScan` | `uint64_t` | 走査時点の epoch |
| `publishIndexAtSafe` | `uint32_t` | `safeTs` を成立させた公開の通し番号（0 = 不明） |
| `scanThread` | `uint8_t` | 走査したスレッドの種別（coordinator / timer / drain / dtor） |

容量は **4096** に上げる（1 実行あたり EQ 533 + EngineISR 30 + 除外 273 の合計 836 件を収め、5 実行ぶんを保持する）。
確保は静的配列だけで、`new` を使わない。サイズは推定で書かず、実装時に `static_assert(sizeof(Observation) <= 160)` で固定する
（160 B × 4096 = 655,360 B = **640 KiB が最大**。実際のサイズが 160 B 未満なら実使用量はそれより小さい。
既存フィールドは 8 バイト境界で 112 B 程度、追加分を足して 144 B 前後の見込み）。

### 2.2 tick リング（新規）

`timerCallback` の入口で 1 件記録する。**走査の結果も同じ 1 件に書く**（成分の帰属に使う）。

| フィールド | 意味 |
| --- | --- |
| `tickIndex` | 1 始まりの通し番号（0 = 未記録） |
| `tsNs` | 入口時刻（`steady_clock`） |
| `prevTsNs` | 前回の入口時刻 |
| `intervalNs` | 差（公称周期との比較用） |
| `domain` | EQ ドライバを呼んだか（呼んだ = EQ） |
| `scanStartTsNs` | 走査を始めた時刻（走査しなければ 0） |
| `scanEndTsNs` | 走査を終えた時刻（走査しなければ 0） |
| `entriesScanned` | そのティックで評価した entry 数 |
| `stopReason` | 走査の終わり方（下の対応表） |
| `headId` | 停止した先頭 entry の `requestId`（停止しなければ 0、不明なら `0xFFFFFFFFFFFFFFFF`） |

容量は 1024（100 ms × 1024 ≈ 102 秒。40 秒実行に十分）。書き込みは Message Thread のみで、単一書き手。

### 2.3 publish リング（新規）

epoch を前進させた箇所（`publishEpoch` / `flushPendingEpochAdvance`）で 1 件記録する。

| フィールド | 意味 |
| --- | --- |
| `tsNs` | 前進時刻 |
| `epochBefore` / `epochAfter` | 前後の epoch |
| `reason` | `PublishReason`（Prepare / Release / TimerPending / Explicit） |
| `source` | 呼出し元の種別（bootstrap / executor / drain / shutdown） |

容量は 512。

### 2.4 番号と 0 の予約（実装契約）

| 番号 | 開始値 | 0 の意味 |
| --- | --- | --- |
| `requestId` | 1 | 無効（未設定）。要求は必ず 1 以上 |
| `publishIndex` | 1 | 不明（`publishIndexAtSafe = 0` は「safe を成立させた公開が分からない」） |
| `tickIndex` | 1 | ティックなし |
| リングのスロット番号 | 0 | **有効なスロット**。空の意味に使わない |

- スロットは `index % capacity` で決める（0 始まり）。空きの判定は件数と seq で行い、スロット 0 を番兵にしない。
- `headId = 0` は「停止した先頭がない」、`headId = 0xFFFFFFFFFFFFFFFF` は「停止したが ID 不明」を表す。この 2 つを同じにしない。
- これらの値はテストで固定する（0 と 1 の境界、`headId` の 3 状態）。

### 2.5 `scanThread` と `stopReason` の対応表

| `scanThread` | 値 | 設定する場所 |
| --- | --- | --- |
| Unknown | 0 | 既定（未設定） |
| CoordinatorLoop | 1 | `AudioEngine` の調整ループ |
| EngineTimerCallback | 2 | `timerCallback`（Message Thread） |
| WaitForDrain | 3 | `waitForDrain` のループ |
| ReleaseResources | 4 | `releaseResources` |
| Destructor | 5 | `~AudioEngine` |
| TestHook | 6 | テスト専用の入口 |

| `stopReason` | 値 | 意味 |
| --- | --- | --- |
| NotRecorded | 0 | 未記録（旧経路・計測無効） |
| ScannedToEnd | 1 | 最後まで走査した（キュー空を含む） |
| HeadBlocked | 2 | 先頭が回収できず止まった |
| Budget | 3 | 走査件数の上限で打ち切った |
| NotRun | 4 | ティックは記録したが走査しなかった |

値の追加は末尾に足す。既存値の意味を変えない（過去の dump と比較するため）。

## 3. 書き込み経路と RT 安全性

- **RT スレッド（音声コールバック）は触らない。** 退役要求の記録は現在と同じで、リングへの書き込みは完了時（`tryReclaim` の非 RT 経路）に限る。
- 書き込みは固定配列への代入と `fetch_add`（`memory_order_acq_rel`）だけである。ロック・確保・I/O・時刻取得の追加は、走査側で 1 回の `steady_clock::now()` に留める（既に取得済みの値を再利用できる箇所は再利用する）。
- 無効時は `std::atomic<bool>` の relaxed 読み 1 回で分岐する。分岐の内側に重い処理を置かない。
- 複数スレッドが同時に完了させる経路（Coordinator ループと drain）があるため、index は `fetch_add` で払い出す。スロットは index の剰余で一意になり、読み出しは停止後の 1 回だけなので seq ロックは不要（上書きは「最新 4096 件」の意味になる）。

## 4. 有効化と出力

| 項目 | 内容 |
| --- | --- |
| 有効化 | 環境変数 `CONVOPEQ_RETIRE_RING=1` |
| 出力先 | `CONVOPEQ_RETIRE_RING_OUT`（既定: `<cwd>/evidence/retire_entries.jsonl`） |
| 出力時期 | shutdown の最後（非 RT、`drainAll` の後）に 1 回 |
| 形式 | JSON Lines（1 行 1 entry、上記フィールド） |
| 追加出力 | `retire_ticks.jsonl`、`retire_publishes.jsonl`、`retire_split_summary.json` |
| 上限 | 容量を超えた分は落とし、`dropped` を summary に書く（黙って捨てない） |
| 強制証跡モードとの関係 | **この dump は `--verify-runtime-evidence-live` に依存させない。** 1 秒周期の書き出しが `stallWait` を大きくし得るため、リング計測は通常モードでも取れるようにする |

## 5. 成分の計算方法（加算可能な分解）

### 5.1 記号と前提

| 記号 | 意味 |
| --- | --- |
| `P` | タイマー周期の設定値（既定 100 ms。出力に実値を書く） |
| `T` | 許容（既定 5 ms。出力に書く） |
| `t0` | `enqueueTs`（要求時刻） |
| `t1` | `firstScanTs`（走査がその entry を**評価した**時刻。回収に成功した時刻ではない） |
| `τ_j` | `t0 ≤ τ_j < t1` を満たすティックの時刻（厳密に小さい。昇順） |
| `g_j` | `τ_j - τ_{j-1}`（`τ_0 = t0`） |

`firstScanTs` が「評価した時刻」であることが分類の前提である。回収成功時にしか書かない実装に変えると、先頭 entry の待ちが `queueWait` に入り、`ebrWait` と二重になる。**この契約を実装で固定する。**

### 5.2 ギャップの 2 分割（重複しない）

各ギャップ `g_j` を次の 2 つに分ける。和は `g_j` に一致し、重なりはない。

- `cadence_j = min(g_j, P + T)`
- `stall_j = max(0, g_j - (P + T))`

`cadence_j` は「そのギャップの終端 `τ_j` の走査状態」で振り分ける（**端点規則**）。

| `τ_j` の状態 | `cadence_j` の行き先 |
| --- | --- |
| `NotRun`（ティックは来たが走査していない） | `tickWait` |
| `ScannedToEnd` | `tickWait` |
| `Budget`（走査件数の上限で届かなかった） | `queueWait`（走査が自分に到達しなかった時間） |
| `HeadBlocked` かつ `headId != 自分` | `queueWait` |
| `HeadBlocked` かつ `headId` 不明 | `tickWait`（`headUnknown` を数える） |
| `HeadBlocked` かつ `headId == 自分` | 起こらない（`t1` がそのティックになるため `τ_j < t1` の外） |

- `tickWait = Σ cadence_j`（`HeadBlocked` で別 entry だったものを除く）
- `queueWait = Σ cadence_j`（`HeadBlocked` かつ別 entry、または `Budget` で届かなかった分）
- `stallWait = Σ stall_j`
- `scanDelay = t1 - τ_k`（`k ≥ 1`。`k = 0` なら 0）
- `k = 0`（`t0` と `t1` の間にティックがない）: 成分はすべて 0、`noTickResidual = driverWait`。drain / sync 経路で起きる

### 5.3 合計（加算性）

```text
driverWait = tickWait + queueWait + stallWait + scanDelay + noTickResidual + residual
```

- 右辺の各項は非負である（`min` / `max` だけで作る）。
- `residual` は 0 を期待する。非 0 になるのは、時刻の切り捨て、`τ_k > t1` のような順序不整合、`cadence` に載らない端数だけである。**0 埋めしない。**
- 許容 `T` は `cadence` の内側に含める（1 ギャップあたり最大 `T`）。したがって別項にしない。この分は `tickWait` に最大 `T × ティック数` だけ残る。

### 5.4 例（旧定義の重複を示す）

`t0 = 0`、ティック `100 / 200 / 500`、`t1 = 550`、`P = 100`、`T = 5`、走査はすべて `ScannedToEnd` とする。

| ギャップ | 長さ | `cadence` | `stall` |
| --- | --- | --- | --- |
| `t0 → 100` | 100 | 100 | 0 |
| `100 → 200` | 100 | 100 | 0 |
| `200 → 500` | 300 | 105 | 195 |

- `tickWait = 305`、`queueWait = 0`、`stallWait = 195`、`scanDelay = 50`、合計 **550 = driverWait**。
- 旧定義では `tickWait = 500`、`stallWait = 195`（旧式 `interval - 周期 - 許容`）、和が 695 で `driverWait` 550 を超え、`queueWait` が負になった。許容を引かない数え方なら `stallWait = 295`、和は 795 になる。これが修正前の重複である。

### 5.5 `ebrWait` と `execWait`

- `ebrWait = safeTs - firstScanTs`（既存）。`safeTs = 0` は未観測として分類から外す。
- `publishIndexAtSafe` から、走査後にどの公開で安全になったかを引き、`ebrScanWait` と `ebrPublishWait` に割る（0 は不明）。
- `execWait` は既存。`driverWait + ebrWait + execWait + residual2 = latency` を保つ（既存の検査と同じ）。

### 5.6 既知の限界

- `queueWait` は「走査が自分に到達しなかったティックの cadence」を数える（別の entry が先頭で止まった場合と、走査件数の上限で届かなかった場合）。**先頭 entry 自身の epoch 待ちは `ebrWait` 側**であり、`queueWait` には入らない。
- `headId` を記録しない実装では `queueWait` は常に 0 になり、その時間は `tickWait` に残る。その場合は「分離できていない」と報告する（0 件を「詰まりなし」と読まない）。
- 停止の原因（どの処理が Message Thread を占有したか）は分からない。区間マーカーが別に要る。

## 6. 出力する統計（EQ と EngineISR を別々に）

| 対象 | 指標 |
| --- | --- |
| EQ | `queue` 経路の p50 / p95 / p99 / 最大（`driverWait` / `tickWait` / `queueWait` / `stallWait` / `scanDelay` / `ebrWait` / `execWait` ごと）、50 ms・100 ms の超過率、ティック間隔の p95 / 最大 |
| EngineISR | 同じ指標。加えて `publishIndexAtSafe` から見た「公開待ち」と「走査待ち」の比 |
| 共通の診断値 | `headUnknown`（`headId` 不明で `tickWait` に残した件数）、`noTickResidual`（ティックなし）、`residual`（0 期待）、`dropped` |
| 共通 | 起動区間（最初の音声コールバックから 2 秒）と定常区間を分けて集計する |

## 7. 検証

| 種別 | 内容 |
| --- | --- |
| 単体（時刻を注入） | `classifyTimes` と成分計算に合成時刻を与え、合計が latency に一致することを確認する。負の残差・順序不整合は既存どおり unclassified に落とす |
| 加算性 | `driverWait` と（`tickWait` + `queueWait` + `stallWait` + `scanDelay` + `noTickResidual` + `residual`）が一致し、全項が非負であること |
| 端点 | ティックが `t0` と同時、`t1` と同時（厳密比較で除外）、ギャップが `P+T` ちょうど、`P+T+1` ns、ティック 0 件の 5 ケースを固定する |
| 帰属 | `HeadBlocked` の `headId` が「別 entry」「自分」「不明」の 3 ケースで `queueWait` / `tickWait` / `headUnknown` が変わること。`Budget` は `queueWait` に入ること |
| 旧定義の検出 | 5.4 の例で、旧式（`lastTick - t0` と停止時間の単純和）に戻すと和が `driverWait` を超えて負値が出ることをテストで固定する |
| リング | 容量超過で `dropped` が増え、直近の entry が残ることを確認する |
| 無効時 | `CONVOPEQ_RETIRE_RING` 未設定で 1 件も書かれず、出力ファイルも作られないことを確認する |
| 並行性 | 2 スレッドから完了させ、index の重複が無いこと・件数が一致することを確認する |
| ミューテーション | tick リングを外すと `tickWait` と `stallWait` が区別できなくなる（`stallWait` が常に 0 になる）ことを検出できるテストにする |
| 性能 | 無効時のオーバーヘッドが測定誤差以下であることを、ループ回数と所要時間で確認する |

仕様モデルの確認（2026-11-24）: この定義をそのまま参照実装した `check_additivity.py` で、例・端点・帰属の 3 ケースと、
ランダムなギャップ・走査状態・`headId` の 50,000 ケースを試し、加算の最大誤差 2.3e-13、負値 0 件を確認した。
`python check_additivity.py` で再実行できる。**実装の検証ではなく、定義の整合の確認である。**

## 8. やらないこと

- タイマー周期・スレッド配置・退役順序の変更。成分が分かってから設計する。
- 50 ms / 100 ms の閾値、`retire_delay` シナリオ、gate の変更。
- 製品ビルドでのリング常時有効化。計測時だけ env で有効にする。

## 9. 成果物と手順（承認後）

1. 記録の追加（entry 拡張・tick リング・publish リング）。挙動は変えない。
2. 停止時の dump と summary。`--verify-runtime-evidence-live` に依存させない。
3. 単体・並行・ミューテーションのテスト。
4. 同一バイナリで 20 秒 × 20 回を 2 条件（通常モードと強制証跡モード）で測り、`stallWait` への寄与を切り分ける。
5. 結果を報告し、EQ と EngineISR の基準案を作る。採用は別途承認とする。

## 10. この仕様で答えられること・答えられないこと

- 答えられる: `driverWait` のうち何割が `tickWait` / `queueWait` / `stallWait` / `scanDelay` か。p50 / p95 / p99 と最大。起動と定常の差。強制証跡モードの寄与。
- 条件付きで答えられる: `queueWait`。tick リングに `headId` と `stopReason` を記録した場合だけ分離できる。記録しない実装では `queueWait = 0` と表示し、分離できていないと明記する。
- 答えられない: 停止の原因（どの処理が Message Thread を占有したか）。それは別の計測（区間マーカー）が要る。

## 11. 承認の単位（この仕様が扱う範囲）

この仕様の確定は、次のどれとも別の判断である。1 つを承認しても次は承認されない。

| # | 判断 | この仕様の確定に含まれるか |
| --- | --- | --- |
| 1 | `spec.md` の設計を確定する | **はい**（この文書の対象） |
| 2 | 実装に着手する | いいえ |
| 3 | 測定を実施する（20 秒 × 20 回 × 2 条件） | いいえ |
| 4 | B-11 の gate・判定基準を変更する | いいえ |
| 5 | PR を作成し、push・merge する | いいえ |

仕様を確定しても、gate の変更や実装開始まで承認されたことにはならない。測定結果が出た後も、基準の採用は別に判断する。
