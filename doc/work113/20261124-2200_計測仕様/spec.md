# 退役遅延の per-entry 計測仕様（EQ と EngineISR を分離する）

- 作業日時: 2026-11-24 22:00
- 対象: `RetireLatencyRecorder`（`src/audioengine/ISRRetireLatency.h`）、EQ 退役ドライバ（`AudioEngine.Timer.cpp`）、Coordinator ループ（`AudioEngine.Threading.cpp`）
- 前提: 99 実行の測定（`doc/work113/20261124-1610_ISR裾測定/report.md`）で、EQ は `queue` 経路の 66.7% / 84.6% が 50 ms を超え、EngineISR は 8/99（8.1%）だった。`driverWait` は 3 成分の混合で、集計値では分離できない
- 制約: 閾値・gate・シナリオは変更しない。RT スレッドに動的確保・ロック・ファイル I/O を足さない。退役の挙動（回収時期・順序）を変えない

## 1. 何を分離するか

`driverWait = firstScanTs - enqueueTs` に混ざる 3 成分を、記録から計算できるようにする。

| 成分 | 定義 | 現在の記録 |
| --- | --- | --- |
| (a) ティック待ち | 要求から、その entry を評価した走査の直前のティックまで | 無い（`firstScanTs` だけ） |
| (b) メッセージスレッド停止 | ティックとティックの間隔が公称周期を超えた分 | 無い |
| (c) epoch 前進待ち | 走査から `safeTs` まで（＋先頭が詰まって走査されない時間） | `ebrWaitNs` にある（公開時刻との対応は無い） |

既存の `Observation` 構造体には `enqueueTsNs` / `firstScanTsNs` / `safeTsNs` / `driverWaitNs` / `ebrWaitNs` / `execWaitNs` / `path` / `epoch` / `minReaderEpoch` がすでに入っている（`kObservationCapacity = 256`）。**新しいリングを起こすのではなく、このリングを拡張して dump する。**

## 2. 追加する記録

### 2.1 entry リング（既存の拡張）

| 追加フィールド | 型 | 意味 |
| --- | --- | --- |
| `domain` | `uint8_t` | `RetireDomainId`（EngineISR / EQ） |
| `lastTickBeforeScanNs` | `uint64_t` | `firstScanTs` 以前で最も新しいティック時刻（0 = 未観測） |
| `tickIndexAtScan` | `uint32_t` | そのティックの通し番号（tick リングとの突き合わせ用） |
| `epochAtScan` | `uint64_t` | 走査時点の epoch |
| `publishIndexAtSafe` | `uint32_t` | `safeTs` を成立させた公開の通し番号（0 = 不明） |
| `scanThread` | `uint8_t` | 走査したスレッドの種別（coordinator / timer / drain / dtor） |

容量は **4096** に上げる（1 実行あたり EQ 533 + EngineISR 30 + 除外 273 の合計 836 件を収め、5 実行ぶんを保持する）。
確保は静的配列だけで、`new` を使わない。サイズは推定で書かず、実装時に `static_assert(sizeof(Observation) <= 160)` で固定する
（160 B × 4096 = 655,360 B = **640 KiB が最大**。実際のサイズが 160 B 未満なら実使用量はそれより小さい。
既存フィールドは 8 バイト境界で 112 B 程度、追加分を足して 144 B 前後の見込み）。

### 2.2 tick リング（新規）

`timerCallback` の入口で 1 件記録する。

| フィールド | 意味 |
| --- | --- |
| `tsNs` | 入口時刻（`steady_clock`） |
| `prevTsNs` | 前回の入口時刻 |
| `intervalNs` | 差（公称 100 ms との比較用） |
| `domain` | EQ ドライバを呼んだか（呼んだ = EQ） |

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
| 強制証跡モードとの関係 | **この dump は `--verify-runtime-evidence-live` に依存させない。** 1 秒周期の書き出しが (b) を悪化させ得るため、リング計測は通常モードでも取れるようにする |

## 5. 成分の計算方法

入力は entry リングと tick リングと publish リングだけで、追加の時刻取得はしない。

1. `driverWait = firstScanTs - enqueueTs`（既存）。
2. `lastTick = lastTickBeforeScanNs`。`lastTick >= enqueueTs` なら
   `tickWait = lastTick - enqueueTs`、そうでなければ `tickWait = firstScanTs - enqueueTs`。
3. 停止時間は、`enqueueTs` から `firstScanTs` までに含まれるティック間隔のうち、公称周期 + 許容（例: 5 ms）を超えた分の合計
   `stallWait = Σ max(0, interval_i - nominal - tolerance)`。
4. 先頭詰まり `queueWait = driverWait - tickWait - stallWait`（負なら 0 とし、残差として記録する）。
5. `ebrWait` は既存。`publishIndexAtSafe` から「走査後どの公開で安全になったか」を引き、`ebrPublishWait` と `ebrScanWait` に割る。
6. `execWait` は既存。`driverWait + ebrWait + execWait + residual = latency` を保つ（既存の検査と同じ）。

`queueWait` は近似である。先頭が詰まっている間、後続の entry は走査されないため、`tickWait` に「詰まり待ち」が混ざる区間がある。**その混入を隠さないために、`queueWait` と `residual` を必ず出す。**

## 6. 出力する統計（EQ と EngineISR を別々に）

| 対象 | 指標 |
| --- | --- |
| EQ | `queue` 経路の p50 / p95 / p99 / 最大（`driverWait` / `tickWait` / `stallWait` / `queueWait` / `ebrWait` / `execWait` ごと）、50 ms・100 ms の超過率、ティック間隔の p95 / 最大 |
| EngineISR | 同じ指標。加えて `publishIndexAtSafe` から見た「公開待ち」と「走査待ち」の比 |
| 共通 | 起動区間（最初の音声コールバックから 2 秒）と定常区間を分けて集計する |

## 7. 検証

| 種別 | 内容 |
| --- | --- |
| 単体（時刻を注入） | `classifyTimes` と成分計算に合成時刻を与え、合計が latency に一致することを確認する。負の残差・順序不整合は既存どおり unclassified に落とす |
| リング | 容量超過で `dropped` が増え、直近の entry が残ることを確認する |
| 無効時 | `CONVOPEQ_RETIRE_RING` 未設定で 1 件も書かれず、出力ファイルも作られないことを確認する |
| 並行性 | 2 スレッドから完了させ、index の重複が無いこと・件数が一致することを確認する |
| ミューテーション | tick リングを外すと `(a)` と `(b)` が区別できなくなる（`stallWait` が常に 0 になる）ことを検出できるテストにする |
| 性能 | 無効時のオーバーヘッドが測定誤差以下であることを、ループ回数と所要時間で確認する |

## 8. やらないこと

- タイマー周期・スレッド配置・退役順序の変更。成分が分かってから設計する。
- 50 ms / 100 ms の閾値、`retire_delay` シナリオ、gate の変更。
- 製品ビルドでのリング常時有効化。計測時だけ env で有効にする。

## 9. 成果物と手順（承認後）

1. 記録の追加（entry 拡張・tick リング・publish リング）。挙動は変えない。
2. 停止時の dump と summary。`--verify-runtime-evidence-live` に依存させない。
3. 単体・並行・ミューテーションのテスト。
4. 同一バイナリで 20 秒 × 20 回を 2 条件（通常モードと強制証跡モード）で測り、(b) への寄与を切り分ける。
5. 結果を報告し、EQ と EngineISR の基準案を作る。採用は別途承認とする。

## 10. この仕様で答えられること・答えられないこと

- 答えられる: `driverWait` のうち何割がティック待ちか、何割が停止か、何割が先頭詰まりか。p50 / p95 / p99 と最大。起動と定常の差。強制証跡モードの寄与。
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
