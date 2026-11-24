# 退役遅延の per-entry 計測仕様（EQ と EngineISR を分離する）

- 作業日時: 2026-11-24 22:00（改訂 2026-11-25 00:20）
- 対象: `RetireLatencyRecorder`（`src/audioengine/ISRRetireLatency.h`）、EQ 退役ドライバ（`AudioEngine.Timer.cpp`）、Coordinator ループ（`AudioEngine.Threading.cpp`）
- 前提: 99 実行の測定（`doc/work113/20261124-1610_ISR裾測定/report.md`）で、EQ は `queue` 経路の 66.7% / 84.6% が 50 ms を超え、EngineISR は 8/99（8.1%）だった。`driverWait` は複数成分（ティック待ち・停止・先頭詰まり）の混合で、集計値では分離できない
- 改訂: 2026-11-24 22:40 時間成分の重複を解消（旧 `tickWait` の定義を撤回し、ギャップの 2 分割に変更）
- 改訂: 2026-11-24 23:05 レビュー指摘 4 点を反映（`headId == 自分` を許容、`publishedTs` の導入、書き手ごとのリング、EBR の観測点と式）
- 改訂: 2026-11-24 23:12 レビュー A〜F を反映（スロット再利用、容量、0 の扱い、dump 順、criteria、参照モデル）
- 改訂: 2026-11-24 23:26 レビュー v6.1 を反映（2.4 の容量、参照モデルの非タイマー・残差、reset と TLS の世代）
- 改訂: 2026-11-24 23:37 レビュー v6.2 を反映（reset の順序、`recordingClosed` の再開条件、時刻の整合）
- 改訂: 2026-11-24 23:52 レビュー v6.3 を反映（TLS をリング種別ごとに保持、7 章の加算式に `nonTimerWait`）
- 改訂: 2026-11-25 00:01 レビュー v6.4 を反映（TLS 終了時の解放に admission を適用）
- 改訂: 2026-11-25 00:20 レビュー v6.5 を反映（Recorder の寿命をプロセス終了までと規定）
- 制約: 閾値・gate・シナリオは変更しない。RT スレッドに動的確保・ロック・ファイル I/O を足さない。退役の挙動（回収時期・順序）を変えない

## 1. 何を分離するか

`latency = completionTs - requestTs` を、**接続していて重ならない** 4 区間に分ける。

| 区間 | 定義 | 現在の記録 |
| --- | --- | --- |
| `enqueueDelay` | `publishedTs - requestTs`（要求の記録からキューへの公開まで） | 無い（`recordRequest` の時刻しかない） |
| `driverWait` | `firstScanTs - publishedTs`（公開から最初の評価まで） | 無い（`firstScanTs` だけ） |
| `ebrWait` | `safeConditionTs - firstScanTs`（評価から、安全条件が成立したと最初に観測した時点まで） | `safeTs` はあるが、破棄の直前に書かれる |
| `execWait` | `completionTs - safeConditionTs`（観測した成立から破棄まで。遅い側にだけぶれる） | 無い（`safeTs` を流用している） |

`driverWait` はさらに 4 成分に分ける。**和は `driverWait` に一致し、重ならない。**

| 成分 | 定義 | 現在の記録 |
| --- | --- | --- |
| `tickWait` | ティックの周期で説明できる時間（走査が自分に到達しなかったのではなく、走査機会がなかった分） | 無い |
| `queueWait` | 走査が自分に到達しなかった時間（別の entry が先頭で停止、または走査件数の上限） | 無い |
| `stallWait` | ティック間隔が公称周期 + 許容を超えた分（メッセージスレッドの占有） | 無い |
| `scanDelay` | 最後のティックの入口から `firstScanTs` まで（走査の入口処理を含む） | 無い |

`ebrWait` を 2 成分に分ける。

| 成分 | 定義 |
| --- | --- |
| `ebrPublishWait` | 最初の評価から、`epoch` を追い越す公開まで（公開が要らなければ 0） |
| `ebrReaderWait` | その公開から、`minReaderEpoch` が `epoch` を追い越したと**最初に観測した**まで |

**旧案の `tickWait`（最後のティックまでの経過）は `stallWait` と時間が重複する。** 例: ティックが 100 / 200 / 500 ms、走査が 550 ms のとき、旧 `tickWait` は 500 ms、旧 `stallWait` は 195 ms（旧式 `interval - 周期 - 許容`）で和が 695 ms になり、`driverWait` 550 ms を超える。許容を引かない数え方なら 295 ms で和は 795 ms になる。現在の定義は 5.2 のとおりギャップを 2 分割するので、この重複は起きない。

### 1.2 この文書の読み方

数値はすべて単調時計（`steady_clock`）の差であり、壁時計は使わない。区間の境界は半開区間で扱い、丸めは最後に一度だけ行う。欠測は欠測として残し、推定で埋めない。過大と過小の区別は、観測が遅れる側にだけ偏る性質から導く。帰属の判断は、時刻の順序と、どのスレッドがどの記録を書いたかで決める。測定者が被測者を変えてしまう交絡（証跡書き出しによる停止など）は、条件を分けて比較し、差を報告する。中央値だけでなく裾と外れ値を見るのは、停止や競合が裾に出るためである。再現手順は、同じバイナリと同じ環境で繰り返せることを条件にする。

### 1.1 用語

| 用語 | この文書での意味 |
| --- | --- |
| cadence | ティック間隔のうち、公称周期と許容に収まる部分 |
| stall | 間隔が公称周期と許容を超えた超過分 |
| 先頭詰まり（head-of-line） | FIFO の先頭が回収できず、後続が評価されない状態 |
| 安全条件 | `isOlder(epoch, minReaderEpoch)` が真であること |
| safety sample | `reclaim` の呼出しごとに残す観測記録 |
| admission | 書き手がリングへ入る手続き（`inflight` と `recordingClosed`） |
| 代理時刻 | 実際に公開可能になった瞬間より直前の `publishedTs` |
| 周回（wrap） | `uint64` の epoch が最大値から 0 へ戻ること |
| dump | 停止後にリングを読み、JSON Lines と summary を書く処理 |

## 2. 追加する記録

### 2.1 entry リング（既存の拡張）

**entry リングを書くのは `recordComplete` の呼出し元だけ**である。走査・公開・sample は別のリングに書き、entry へは書かない（2.6）。
そのため entry に残すのは、完了時に呼出し元が持っている値だけにする。

| 保存するフィールド | 型 | 意味 |
| --- | --- | --- |
| `domain` | `uint8_t` | `RetireDomainId`（EngineISR / EQ） |
| `epoch` | `uint64_t` | entry の epoch |
| `publishedTsNs` | `uint64_t` | 公開時刻の代理値。`seq` の release store 直前に取る（実際の公開可能時刻よりわずかに早い。未取得なら 0） |
| `t0Source` | `uint8_t` | `t0` の出所（0 = 不明、1 = 公開時刻、2 = RT の要求時刻、3 = 要求時刻のみ） |
| `firstScanTsNs` | `uint64_t` | 初回評価時刻（0 = 未走査） |
| `minReaderEpochAtScan` | `uint64_t` | 初回評価時の `minReaderEpoch` |
| `currentEpochAtScan` | `uint64_t` | 初回評価時の `currentEpoch`（値そのもの。未取得でも 0 が入り得る） |
| `currentEpochValid` | `uint8_t` | `currentEpochAtScan` を取得できたか（0 = 未取得、1 = 取得） |
| `scanThread` | `uint8_t` | 走査したスレッドの種別（2.5 の表） |
| `destroyTsNs` | `uint64_t` | 破棄の直前 |

**`0` を欠測の番兵にしない。** `epoch` も `currentEpoch` も周回で 0 を取り得るので、欠測は `t0Source` と `currentEpochValid` で表す。
`getMinReaderEpoch()` の戻り値が `minReaderEpochAtScan` であり（Reader が居なければ `currentEpoch`）、0 も正当な値である。

次の値は**保存せず、dump 時に他のリングから導出する**。

| 導出する値 | 導出元 |
| --- | --- |
| `effectiveT0` | `t0Source == 1` なら `publishedTsNs`、それ以外は要求時刻 |
| `lastTickAtOrBeforeScanNs`、`tickIndexAtScan` | tick リング（`firstScanTs` 以前で最も新しいティック） |
| `safeConditionTsNs`、`safeObservedBy` | safety sample と publish（`minReaderEpoch` が epoch を追い越した最初の観測） |
| `publishIndexAtSafe` | その観測に対応する publish（5.5） |
| `tickWait` / `queueWait` / `stallWait` / `scanDelay` | tick リングとの突き合わせ（5.2） |
| `ebrPublishWait` / `ebrReaderWait` | publish と sample（5.5） |

**容量は 1 実行ぶんを保持する大きさにする。** 1 実行あたり最大 836 件（EQ 533 + EngineISR 30 + 除外 273）だが、書き手が偏ると
1 本に 806 件（EQ 533 + drain 273）が来る。そこで **1 本 1024 件 × 8 本 = 8192 件**とする。
`static_assert(sizeof(Observation) <= 160)` を置き、entry リングの最大は 160 B × 8192 = 1,310,720 B = **1.25 MiB** である。
これは entry リングだけの上限であり、計測機構全体ではない（全体は tick 約 64 KiB、publish 約 32 KiB、safety sample 約 24 KiB を足して **1.5 MiB 未満**）。
リング領域と制御ブロックは計測を有効にしたときに 1 回だけ非 RT で確保し（`new (std::nothrow)`）、**プロセス終了まで解放しない**（2.7）。
確保に失敗したら計測を無効にし、`allocFailed` を残す。

**書き手ごとに 1 本ずつ使う**（2.6）。1 本を複数のスレッドで共有しない。dump は実行ごとに 1 ファイルなので、複数実行分を保持しない。

`reclaim` の呼出し側が、同じ domain で `currentEpoch` を読んで渡す（`minReaderEpoch` と同じ境界で取る）。
API を変えずに渡せない経路では `currentEpochValid = 0` とし、`currentEpochMissing` に数える。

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
| `stopReason` | 走査の終わり方（2.5 の対応表） |
| `headId` | 停止した先頭 entry の `requestId`（停止しなければ 0、不明なら `0xFFFFFFFFFFFFFFFF`） |
| `minReaderEpochAtScan` | 走査に渡した `minReaderEpoch`（走査しなければ 0） |
| `currentEpochAtScan` | 走査時点の `currentEpoch`（走査しなければ 0） |

容量は 1024（100 ms × 1024 ≈ 102 秒。40 秒実行に十分）。`timerCallback` は Message Thread だけで動くので**単一書き手**である
（`jassert(isThisTheMessageThread())` を Debug で置く）。`tsNs` は走査より前に書くため、`firstScanTs` は `tsNs` 以降になる（同時を含む）。

### 2.3 publish リング（新規）

epoch を前進させた箇所（`publishEpoch` / `flushPendingEpochAdvance`）で 1 件記録する。

| フィールド | 意味 |
| --- | --- |
| `publishIndex` | `uint64_t`。公開イベントの一意な通し番号（全体で 1 始まり、0 は予約。スロット番号とは別） |
| `domain` | 対象ドメイン（`RetireDomainId`） |
| `tsNs` | 前進時刻 |
| `epochBefore` / `epochAfter` | 前後の epoch |
| `reason` | `PublishReason`（Prepare / Release / TimerPending / Explicit） |
| `source` | 呼出し元の種別（bootstrap / executor / drain / shutdown） |
| `minReaderEpochAfter` | 前進の直後に読んだ `minReaderEpoch` |
| `headIdAtPublish` | その時点のキューの先頭 `requestId`（不明なら `0xFFFFFFFFFFFFFFFF`、空なら 0） |

容量は 4 本 × 128 件 = 512。公開は複数のスレッドから起こり得るため、**書き手ごとに 1 本**を使う（2.6）。
`publishIndex` はリングとは独立した全体の atomic カウンタ（64 bit）で払い出す（1 始まり、0 は予約）。これにより、書き手の異なる公開を統合しても番号が重複しない。
`uint64_t` の上限に達したら記録を止め、`publishIndexExhausted` を数える（0 に戻さない）。
`minReaderEpochAfter` は、公開だけでは安全条件が成立しないことを記録に残すために取る。

### 2.4 番号と 0 の予約（実装契約）

| 番号 | 開始値 | 0 の意味 |
| --- | --- | --- |
| `requestId` | 1 | 無効（未設定）。要求は必ず 1 以上 |
| `publishIndex` | 1 | 不明（`publishIndexAtSafe = 0` は「safe を成立させた公開が分からない・公開不要」）。**全体で一意**の通し番号で、リングのスロット番号とは別 |
| `tickIndex` | 1 | ティックなし |
| `publishedTsNs` | 実時刻 | 未記録（RT 経路など）。この場合 `requestTs` で代用し、`t0Source = 2`（RT）または 3（その他）として区別する。`publishTsMissing` は 0 の件数 |
| リングのスロット番号 | 0 | **有効なスロット**。空の意味に使わない |

- スロットは**書き手ごとのリング内**で `localIndex % 容量` とする（0 始まり。entry は 1024、publish は 128、tick は 1024、safety sample は 64）。全体の通し番号を全体容量で割った値ではない（2.6）。
- `headId = 0` は「停止した先頭がない」、`headId = 0xFFFFFFFFFFFFFFFF` は「停止したが ID 不明」を表す。この 2 つを同じにしない。
- `HeadBlocked` かつ `headId = 0` は**不正な組み合わせ**である（停止したのに先頭がない）。`headInvalid` を数え、`tickWait` に分類する。
- `publishedTsNs < requestTs` は順序不整合である。`driverWait` を計算せず `unclassified` に落とし、`publishedOrderErrors` を数える。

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

### 2.6 書き込みの並行性（1 リング 1 書き手）

`fetch_add` が保証するのは index の一意性だけであり、スロットへの同時書き込みは防がない。index が 4096 進む間に 1 つの書き手が止まれば、2 人が同じスロットへ書く。したがって**リングを書き手ごとに分ける**。

| リング | 本数 × 件数 | 書き手 |
| --- | --- | --- |
| entry | 8 × 1024 | `recordComplete` を呼ぶスレッド（Coordinator / Message / Drain / Dtor ほか） |
| tick | 1 × 1024 | `timerCallback`（Message Thread のみ） |
| publish | 4 × 128 | `publishEpoch` / `flushPendingEpochAdvance` の呼出し元 |
| safety sample | 8 × 64 | `reclaim` を呼ぶスレッド |

**データの所有権**: entry は `recordComplete` の呼出し元だけが書き、tick は `timerCallback`、publish は publish 実行スレッド、safety sample は `reclaim` 実行スレッドが書く。**あるリングの値を別のリングへ書き戻さない。** 結合は dump で行う（5.5）。

publish と safety sample は `domain` を持ち、EBR の照合は同じ `domain` の中だけで行う（5.5）。

**書き手の割り当て**: 空きスロットを CAS で取る。`slotFree[i]` を `true → false` に CAS できた `i` を使い、`thread_local` に覚える。
どの `i` も取れなければ `writerOverflow` を数え、記録しない。スレッド終了時の解放も admission を通す（下の「スレッド終了時の解放」）。
**`fetch_add` の ticket で上限を判定しない**（返却したスロットがあっても ticket は増え続けるため、再利用と両立しない）。

**reset と TLS の世代**: Recorder は初期化時に `reset()` され得る（`AudioEngine` のコンストラクタ）。
TLS は**リング種別ごとに** `{slot, slotGeneration}` を保持する。`reset()` の手順は次の順序に固定する。

1. `recordingClosed` を `seq_cst` で立てる。
2. 全リングの `inflight` が 0 になるまで待つ（上限 50 ms）。
3. 0 になったら**各リングの** `slotGeneration` を 1 進め、**各リングの** `slotFree` をすべて空に戻す。**この時点でも `recordingClosed` は立てたままにする。**
4. 50 ms で 0 にならなければ、**世代を進めず**、closed のまま `resetDeferred` を数えて戻る。

**リングごとに独立**: `slotFree`、`inflight`、`slotGeneration` は4種類のリング（entry / tick / publish / safety sample）で別々に持つ。
TLS も種別ごとに別の `{slot, slotGeneration}` を持ち、同じスレッドが複数種別へ書く場合も、種別ごとに独立したスロットを取る。
世代更新と再取得も種別単位で行う。同じ番号のスロットが別種別に現れるのは正常であり、共有ではない。

**再開の条件**: `recordingClosed` を戻すのは `reset()` ではなく、**有効化の手順**である。有効化は「リングの確保 → reset の成功確認 → `recordingClosed = false`」の順に行う。
`resetDeferred` のときは closed を維持し、次の有効化で reset からやり直す。**reset の成功を確認するまで書き込みは許可しない。**

**古い TLS の扱い**: 世代違いで TLS を捨てるとき、そのスロットは reset 後の別の書き手が持っている可能性がある。**TLS を空にするだけで、`slotFree` を true にしてはいけない。** 解放はそのスロットを現在持つ書き手だけが行う。
リングの `totalWrites` と `localIndex` は**スロットに属する**。書き手が変わっても値を引き継ぎ、リセットしない（再開位置は `totalWrites` から決まる）。
N = 8 は固定の役割（Coordinator / Timer / Drain / Release / Destructor / Terminal / Test の 7 つ）に**予備 1 本**を足した値である。

**1 本の中は単一書き手**なので、次の順序で書く。**閉鎖との競合窓を残さないため、`inflight` を先に増やしてから閉鎖を確認する。**

1. `inflight` を `1` 増やす（`seq_cst`）。
2. `recordingClosed` を `seq_cst` で読む。立っていれば、ペイロードに触れず `inflight` を戻して終了する。
3. `slotGeneration` を `seq_cst` で読む。
4. TLS の世代と比較する。違えば、TLS のスロットを**手放すだけ**にして（`slotFree` には触れない）、空きを CAS で取り直す。取り直せなければ `writerOverflow`。
5. フィールドを書く（通常の store）。
6. `totalWrites = localIndex + 1` を `release` で書く。
7. `inflight` を `1` 減らす（`release`）。

**世代確認は admission（1〜2）の後に行う。** `inflight` を増やしてから閉鎖を読むので、reset はこの書き手を見落とさない（2.6 の全順序）。
reset は `inflight` が 0 になるまで世代を進めないため、**admission が成立している間は `slotGeneration` が変わらない**。これが 3〜4 の比較を安全にする根拠である。

**スレッド終了時の解放**: TLS のデストラクタでも、通常の書き込みと同じ admission を通す。世代を読んでから解放するだけでは、読み直しと解放の間に reset が世代を進める窓が残るためである。

1. `inflight` を `1` 増やす（`seq_cst`）。
2. `recordingClosed` を `seq_cst` で読む。立っていれば、スロットに触れず `inflight` を戻して終了する。
3. `slotGeneration` を `seq_cst` で読み、TLS の世代と比較する。
4. 一致したときだけ `slotFree[i] = true`（`release`）にする。**不一致なら触らない。**
5. `inflight` を `1` 減らす（`release`）。

closed の間に終了した TLS のスロットは解放しない。記憶領域の寿命は 2.7 で保証されるため、この処理が Recorder の破棄後に走ることはない。reset が成功すれば reset 側が全 `slotFree` を空に戻し、延期された場合は closed のまま次の有効化の reset に委ねる（記録が閉じている間は新しい書き手が入らないので、解放されないスロットは害にならない）。

**読み手（停止後の 1 回）**: `recordingClosed` を `seq_cst` で立てる。次にリングごとに `inflight` が 0 になるまで待つ（上限 50 ms、**`seq_cst` 読み**）。
0 になったら `totalWrites` を `acquire` で読み、直近 `min(totalWrites, 容量)` 件をコピーする。0 にならないリングは**読まずに飛ばし**、`skippedAtDump` に件数を数える。

**なぜこの順序で足りるか**: `inflight` の増加・`recordingClosed` の読み書き・`inflight` の読みの**4 つすべてを `seq_cst`** にすると、書き手の「増加 → 閉鎖読み」と読み手の「閉鎖書き → 増加読み」は 1 本の全順序に並ぶ。
書き手が閉鎖を偽と見たなら、その増加は読み手の読みより前にあるので読み手は 0 を見ない。読み手が 0 を見たなら、書き手の閉鎖読みは閉鎖書きより後なので、書き手は偽を見ない。どちらか一方しか成立しない。
書き手の減算は `release` で行う。読み手が 0 を観測したとき、その減算より前のペイロード書き込みは happens-before で可視になる。

**ペイロードは `std::atomic` にしない。** 読み手は `inflight == 0` を観測してから読むので、書き手と同時に触れない。seqlock のつもりで通常の store と load を競合させない。

**容量超過**: 各リングは巡回する（古い entry を上書きする）。落とした件数は `totalWrites - 読んだ件数` で出す。**最新を残す**（裾を見るため、古い方を落とす）。

### 2.7 Recorder の寿命

TLS の終了処理は `inflight`、`recordingClosed`、`slotGeneration`、`slotFree` に触れる。そのため、**TLS デストラクタが走る時点で記録状態が必ず生存している**ことを契約にする。

- 記録状態（制御ブロックと 4 種類のリング）は、計測を一度でも有効にしたら**プロセス終了まで解放しない**。`reset()` は値を初期化するだけで、記憶領域を解放しない。
- したがって、`AudioEngine` の破棄後に別スレッドが終了しても、TLS デストラクタがアクセスする先は有効なままである。スレッドの join を前提にしない。
- 確保は有効化の 1 回だけ（非 RT）。測定期間中に再確保しない。
- 計測を無効にしても、次に有効化したときは同じ領域を再利用する（解放と再確保を繰り返さない）。
- この契約により、`reset()` の延期（`resetDeferred`）で closed のまま残ったスロットも、次回の reset まで安全に存在する。

代償として、計測を有効にしたプロセスは最大 1.5 MiB を終了まで保持する。計測は環境変数で有効化する試験用の機能であり、この保持を許容する。

## 3. 書き込み経路と RT 安全性

- **RT スレッド（音声コールバック）は触らない。** 記録するのは完了時（`tryReclaim` の非 RT 経路）とプランナ側の走査・公開だけである。
- 追加するのは固定配列への store と `std::atomic` の store/load だけである。**ロック・動的確保・ファイル I/O・新規スレッドを足さない。**
- 時刻取得は走査 1 回につき 1 回（`steady_clock::now()`）にし、`firstScanTs` と safety sample で同じ値を使い回す。
- 書き手は初回に `thread_local` でリングを 1 本確保する（2.6）。スロットへの書き込みに `fetch_add` を使わない。
- RT 経路の enqueue では計測用の時刻取得も store も行わない（5.1）。
- 計測無効時は入口で `std::atomic<bool>` を 1 回 `relaxed` 読みするだけ。分岐の内側に重い処理を置かない。
- dump の前に `recordingClosed` を立て、書き手を止めてから読む（2.6）。閉じた後の書き込みは捨てる。

## 4. 有効化と出力

| 項目 | 内容 |
| --- | --- |
| 有効化 | 環境変数 `CONVOPEQ_RETIRE_RING=1` |
| 出力先 | `CONVOPEQ_RETIRE_RING_OUT`（既定: `<cwd>/evidence/retire_entries.jsonl`） |
| 出力時期 | shutdown の最後（非 RT、`drainAll` の後）に 1 回 |
| 形式 | JSON Lines（1 行 1 entry、上記フィールド） |
| 追加出力 | `retire_ticks.jsonl`、`retire_publishes.jsonl`、`retire_safety_samples.jsonl`、`retire_split_summary.json` |
| 統合 | 書き手ごとのリングを 1 本の並びに併合する。並び順は `effectiveT0`（`t0Source == 1` なら `publishedTsNs`、それ以外は要求時刻）、次に `requestId` |
| 上限 | 容量を超えた分は古い方から落とし、`dropped`（リングごと）と `skippedAtDump` を summary に書く（黙って捨てない） |
| 書き手 | `writerOverflow`（8 本を超えた書き手）と、どのリングに何件入ったかを summary に書く |
| 強制証跡モードとの関係 | **この dump は `--verify-runtime-evidence-live` に依存させない。** 1 秒周期の書き出しが `stallWait` を大きくし得るため、リング計測は通常モードでも取れるようにする |

**有効化の順序**: 環境変数が有効なとき、リングを非 RT で確保 → `reset()` の成功確認 → `recordingClosed = false` の順に行う。
確保に失敗した場合（`allocFailed`）や `resetDeferred` の場合は closed のままにし、記録しない。dump の前に closed を立て、終了後も closed を維持する。

## 5. 成分の計算方法（加算可能な分解）

### 5.1 記号と前提

| 記号 | 意味 |
| --- | --- |
| `P` | タイマー周期の設定値（既定 100 ms。出力に実値を書く） |
| `T` | 許容（既定 5 ms。出力に書く） |
| `tr` | `requestTs`（`recordRequest` の時刻。`latency` の起点） |
| `t0` | `publishedTs`（キューに公開した時刻。`driverWait` の起点。未記録なら `tr` で代用し `publishTsMissing` を数える） |
| `t1` | `firstScanTs`（走査がその entry を**評価した**時刻。回収に成功した時刻ではない） |
| `τ_j` | `t0 ≤ τ_j ≤ t1` を満たすティックの時刻（`t1` と同時も含む。昇順） |
| `g_j` | `τ_j - τ_{j-1}`（`τ_0 = t0`） |

`firstScanTs` が「評価した時刻」であることが分類の前提である。回収成功時にしか書かない実装に変えると、先頭 entry の待ちが `queueWait` に入り、`ebrWait` と二重になる。**この契約を実装で固定する。**

`publishedTs` は `enqueueImpl` が entry の書き込みを終え、`seq` を release で公知する直前に取る。つまり**公開直前の代理値**であり、他のスレッドから観測可能になった瞬間よりわずかに早い。この差は `scanDelay` や `driverWait` の解釈に影響しない大きさだが、値の意味として明記する。`recordRequest` は公開より前なので、
`tr` を `t0` に使うとキューの外（Router の試行・リトライ）の時間が `driverWait` に混ざる。**`driverWait` は `t0` から数える。**
`latency` は `tr` から数え、`enqueueDelay = t0 - tr` を別に出す。全体は `latency = enqueueDelay + driverWait + ebrWait + execWait + residual` を満たす。

**RT 経路（`retireRT` → `RetireDomain::enqueueRetireRt`）では `publishedTs` を取らない。** 音声スレッドに時刻取得も計測用の store も足さないためである（3 章）。RT 経路の entry は `publishedTs = 0` となり、`publishTsMissing` に数える。
この場合の `t0` は `recordRequestRT` の時刻（既存の取得）を使い、`t0Source = 2` とする。`t0Source = 1` 以外では `enqueueDelay` を**未測定**として扱う（値は 0 だが、0 だったのではない）。
要求記録から enqueue までは同じ RT 呼出しの中なので、混ざるのは enqueue の実行時間（ロックも確保も無い経路）だけであり、`driverWait` の誤差は µs 程度に収まる。
**RT 経路の割合を domain ごとに報告する**（`publishTsMissing` の件数と、`t0` の出所別の内訳）。RT 経路が多い domain では `enqueueDelay` を 0 として扱い、Queue 外の時間を測っていないと明記する。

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
| `HeadBlocked` かつ `headId == 自分` | `tickWait`（そのティックが自分を初めて評価した） |
| `HeadBlocked` かつ `headId = 0` | 不正。`headInvalid` を数え `tickWait` |

- `tickWait = Σ cadence_j`（`HeadBlocked` で別 entry だったものを除く）
- `queueWait = Σ cadence_j`（`HeadBlocked` かつ別 entry、または `Budget` で届かなかった分）
- `stallWait = Σ stall_j`
- `scanDelay = t1 - τ_k`（`k ≥ 1`。`k = 0` なら 0）
- `k = 0`（`t0` と `t1` の間にティックがない）: 成分はすべて 0、`noTickResidual = driverWait`。
- **ティック分解は `scanThread == EngineTimerCallback` の走査にだけ適用する。** それ以外（Coordinator / WaitForDrain / ReleaseResources / Destructor）は、ティックとの対応が定義できないので `nonTimerWait = driverWait` とし、`tickWait` などの統計から外す（`driverWait` の統計には含める）。

**`headId == 自分` は起こる。** tick の `tsNs` は `timerCallback` の入口、`firstScanTs` はその後の `reclaim()` が entry を評価した時刻であり、両者は同じではない。自分が先頭で epoch 条件を満たさず停止した場合、そのティックは `τ_j ≤ t1` を満たしたまま `headId == 自分` になる。このとき評価はすでに起きているので、待ちは「走査機会が来るまで」であり `tickWait` が正しい。ティック入口から評価までの残りは `scanDelay` に入る。

### 5.3 合計（加算性）

```text
driverWait = tickWait + queueWait + stallWait + scanDelay + noTickResidual + nonTimerWait + residual
latency    = enqueueDelay + driverWait + ebrWait + execWait + residualTotal
ebrWait    = ebrPublishWait + ebrReaderWait
```

- 右辺の各項は非負である（`min` / `max` だけで作る）。
- **`residual`（= `driverWait` の残差）と `residualTotal`（= `latency` の残差）は別物である。** `residual` は `driverWait` の内側にあり、`residualTotal` はその外側である。`residualTotal` に `residual` を含めない（二重計上しない）。
  - `residual = driverWait - (tickWait + queueWait + stallWait + scanDelay + noTickResidual + nonTimerWait)`。0 を期待する。
  - `ebrResidual = ebrWait - (ebrPublishWait + ebrReaderWait)`。0 を期待する。
  - `residualTotal = latency - (enqueueDelay + driverWait + ebrWait + execWait)`。0 を期待する。
- 3 つの残差はいずれも 0 を期待するが、**0 埋めしない**。時刻の切り捨て、順序不整合、`cadence` に載らない端数があれば値を残す。
- 許容 `T` は `cadence` の内側に含める（1 ギャップあたり最大 `T`）。したがって別項にしない。この分は `tickWait` に最大 `T × ティック数` だけ残る。
- 非タイマー走査では `tickWait` / `queueWait` / `stallWait` / `scanDelay` / `noTickResidual` をすべて 0 とし、`nonTimerWait = driverWait` とする（両方に計上しない）。
- `enqueueDelay` は `t0Source == 1` のときだけ測れている。それ以外は 0 とし、**「0 だった」ではなく「未測定」**として `enqueueDelayMeasured = false` を出す（`publishTsMissing` は 0 の件数）。

### 5.4 例（旧定義の重複を示す）

`t0 = 0`、ティック `100 / 200 / 500`、`t1 = 550`、`P = 100`、`T = 5`、走査はすべて `ScannedToEnd` とする。

| ギャップ | 長さ | `cadence` | `stall` |
| --- | --- | --- | --- |
| `t0 → 100` | 100 | 100 | 0 |
| `100 → 200` | 100 | 100 | 0 |
| `200 → 500` | 300 | 105 | 195 |

- `tickWait = 305`、`queueWait = 0`、`stallWait = 195`、`scanDelay = 50`、合計 **550 = driverWait**。
- 旧定義では `tickWait = 500`、`stallWait = 195`（旧式 `interval - 周期 - 許容`）、和が 695 で `driverWait` 550 を超え、`queueWait` が負になった。許容を引かない数え方なら `stallWait = 295`、和は 795 になる。これが修正前の重複である。

### 5.5 `ebrWait` の分解（観測点を決めてから式を決める）

安全条件は `isOlder(entry.epoch, minReaderEpoch)` である。実装の `isOlder` は `static_cast<int64_t>(a - b) < 0` であり、
uint64 の周回を考慮した比較である。**参照モデルも同じ関数で比較する**（通常の `<` では `entry = 2^64-1`、`minReader = 0` を取り違える）。
比較が一意になるのは epoch の差が 2^63 未満のときだけであり、それを前提とする。差がちょうど 2^63 のときは**両方向とも「古い」**と判定される（区別できない）。`entry.epoch` は変わらないので、条件が真になるのは `minReaderEpoch` が `entry.epoch` を追い越したときだけである。`minReaderEpoch` は Reader の退出・移動で進む。公開（epoch の前進）は、Reader が新しい epoch へ移るための前提であって、それ自体では条件を真にしない。

#### 観測点

| 観測 | 記録するもの | いつ |
| --- | --- | --- |
| entry の初回評価 | `domain`、`epoch`、`firstScanTs`、`minReaderEpochAtScan`、`currentEpochAtScan`、`destroyTs` | 評価時と破棄時 |
| safety sample | `domain`、`ts`、`minReaderEpoch`、`currentEpoch`、`headId`、`headEpoch` | `reclaim` を呼ぶたび（非 RT） |
| publish | `domain`、`ts`、`epochBefore`、`epochAfter`、`minReaderEpochAfter`、`publishIndex` | epoch を前進させるたび |

**`domain` が一致する記録だけを照合する。** ドメインをまたいだ epoch の比較・対応付けはしない（EQ の `epoch=5` に EngineISR の `epochAfter=6` を対応させない）。
`minReaderEpoch` もドメインごとに独立である。

**結合は dump で行う。** entry リングは `recordComplete` だけが書き、走査・公開・sample は自分のリングに書く（2.6）。
dump は同じ `domain` の entry・publish・safety sample を時刻で並べ、次を導出する。

- `safeConditionTs` と `safeObservedBy`: 初回評価の `minReaderEpochAtScan`、以降の safety sample の `minReaderEpoch`、publish の `minReaderEpochAfter` のうち、`isOlder(epoch, minReaderEpoch)` が最初に真になったもの。
- `tPub` と `publishIndexAtSafe`: 同じ domain の publish のうち、`isOlder(epoch, epochAfter)` が最初に真になったもの。評価時に `isOlder(epoch, currentEpochAtScan)` が真なら公開は不要で、`publishIndexAtSafe = 0`。
- 成分（`tickWait` など）: tick リングとの突き合わせ（5.2）。

#### 式

1. 最初の評価で `isOlder(epoch, minReaderEpochAtScan)` が真なら、`ebrWait = 0`（両成分 0）。
2. そうでなければ、**同じドメイン**の観測（初回評価以降の safety sample の `minReaderEpoch` と publish の `minReaderEpochAfter`）から、
   `isOlder(epoch, minReaderEpoch)` が最初に真になった時刻 `safeConditionTs` を求める。初回評価そのものも候補に含め、
   別の `reclaim` 呼び出しの safety sample が最初の真になることもある。
3. 公開が要る場合の `tPub` は、**同じドメイン**の publish 記録から、`firstScanTs` 以降で最初に `isOlder(epoch, epochAfter)` が真になった公開の時刻とする。
   `currentEpochValid == 1` かつ評価時点で `isOlder(epoch, currentEpochAtScan)` が真なら `tPub = firstScanTs`（公開待ち 0）。
   `currentEpochValid == 0` のときはこの判定をせず、publish 記録だけで決める。見つからなければ `currentEpochMissing` を数え、`publishIndexAtSafe = 0` とする。 このとき `publishIndexAtSafe` はその公開の `publishIndex` とし、公開が不要か見つからなければ 0 とする。
4. `tPub` が存在し `tPub ≤ safeConditionTs` なら、
   `ebrPublishWait = tPub - firstScanTs`、`ebrReaderWait = safeConditionTs - tPub`。
5. `tPub` が無い、または `tPub > safeConditionTs` なら、`ebrPublishWait = 0`、`ebrReaderWait = safeConditionTs - firstScanTs`、`safeWithoutPublish` を数える（Reader が公開を待たずに追い越した、または公開を取りこぼした）。
6. `safeConditionTs` が観測に無い場合は、`destroyTs` を使い（破棄の時点で条件は真）、`safeAtDestroyOnly` を数える。この場合 `ebrReaderWait` は過大になる。
7. `execWait = completionTs - safeConditionTs`。負なら順序不整合として `unclassified` に落とす。

#### 観測の粗さ（必ず報告する）

`safeConditionTs` は「最初に真だと**観測した**時刻」であり、真になった時刻そのものではない。実際より遅い側にだけぶれる。

- ずれの上限は観測間隔（走査なら `P + T`、公開なら公開間隔）である。
- 直前に偽だった観測から `safeConditionTs` までの差 `safeObservationLag` を出し、p95 と最大を報告する。
- `safeObservationLag > P + T` の entry には `observationSparse` を立てる。**この entry の `ebrReaderWait` は上限として読む。**

#### 既存 `safeTs` との関係

既存の `safeTs` は `recordSafe` が破棄の直前に書くため、条件成立時刻ではない。**新仕様では `safeTs` を `destroyTs` として使い、`ebrWait` には使わない。** 旧 `safeTs` で出した `ebrWait` と新値は比較できない（比較表に「旧定義」と明記する）。

### 5.6 既知の限界

- `queueWait` は「走査が自分に到達しなかったティックの cadence」を数える（別の entry が先頭で止まった場合と、走査件数の上限で届かなかった場合）。**先頭 entry 自身の epoch 待ちは `ebrWait` 側**であり、`queueWait` には入らない。
- `headId` を記録しない実装では `queueWait` は常に 0 になり、その時間は `tickWait` に残る。その場合は「分離できていない」と報告する（0 件を「詰まりなし」と読まない）。
- `enqueueDelay` は Router の試行・リトライ・強制 reclaim を含む。`driverWait` と混ぜないが、`enqueueDelay` が大きい run では `latency` の比較が歪むので、`enqueueDelay` の p95 を併記する。
- `minReaderEpoch` は呼出し側が計算して渡す値であり、サンプルは呼出しの境界でしか取れない。Reader の退出そのものは観測できない。
- 停止の原因（どの処理が Message Thread を占有したか）は分からない。区間マーカーが別に要る。

## 6. 出力する統計（EQ と EngineISR を別々に）

| 対象 | 指標 |
| --- | --- |
| EQ | `queue` 経路の p50 / p95 / p99 / 最大（`enqueueDelay` / `driverWait` / `tickWait` / `queueWait` / `stallWait` / `scanDelay` / `nonTimerWait` / `ebrWait` / `ebrPublishWait` / `ebrReaderWait` / `execWait` ごと）、50 ms・100 ms の超過率、ティック間隔の p95 / 最大 |
| EngineISR | 同じ指標。加えて `publishIndexAtSafe` から見た「公開待ち」と「走査待ち」の比 |
| 共通の診断値 | `headUnknown` / `headInvalid` / `noTickResidual` / `nonTimerWait` / `residual` / `ebrResidual` / `residualTotal`（いずれも 0 期待）/ `dropped` / `skippedAtDump` / `writerOverflow` / `publishTsMissing` / `t0Source` の内訳 / `enqueueDelayMeasured` / `publishedOrderErrors` / `safeWithoutPublish` / `safeAtDestroyOnly` / `observationSparse` / `currentEpochMissing` / `publishIndexExhausted` / `allocFailed` / `resetDeferred` |
| 観測の粗さ | `safeObservationLag` の p50 / p95 / 最大（5.5） |
| 共通 | 起動区間（最初の音声コールバックから 2 秒）と定常区間を分けて集計する |

## 7. 検証

| 種別 | 内容 |
| --- | --- |
| 単体（時刻を注入） | `classifyTimes` と成分計算に合成時刻を与え、合計が latency に一致することを確認する。負の残差・順序不整合は既存どおり unclassified に落とす |
| 加算性 | `driverWait` と（`tickWait` + `queueWait` + `stallWait` + `scanDelay` + `noTickResidual` + `nonTimerWait` + `residual`）が一致し、全項が非負であること |
| 端点 | ティックが `t0` と同時、`t1` と同時（同時も cadence に入る）、ギャップが `P+T` ちょうど、`P+T+1` ns、ティック 0 件の 5 ケースを固定する（参照モデルに明示する） |
| 帰属 | `HeadBlocked` の `headId` が「別 entry」「自分」「不明」「0（不正）」の 4 ケースで `queueWait` / `tickWait` / `headUnknown` / `headInvalid` が変わること。`Budget` は `queueWait` に入ること |
| 公開時刻 | `publishedTs < requestTs` のとき `publishedOrderErrors` が増え `unclassified` に落ちること。`publishedTs` 未記録で `publishTsMissing` が増え、`driverWait` が `tr` 起点になること |
| リング | `inflight` が 0 にならないリングを読み手が飛ばし、`skippedAtDump` に数えること。`recordingClosed` の後に新しい書き込みが入らないこと。巡回で最新 1024 件が残ること |
| 旧定義の検出 | 5.4 の例で、旧式（`lastTick - t0` と停止時間の単純和）に戻すと和が `driverWait` を超えて負値が出ることをテストで固定する |
| epoch 比較 | `isOlder` の周回境界を固定する（等値、1 つ古い、`2^64-1 → 0`、`0 → 2^64-1`、半周差）。参照モデルも同じ比較を使う |
| RT 経路 | `publishedTs = 0` の entry で `publishTsMissing` が増え、`enqueueDelay = 0`・`driverWait` が `requestTs` 起点になること |
| 非タイマー走査 | `scanThread != EngineTimerCallback` で `nonTimerWait = driverWait` となり、`tickWait` の統計に入らないこと |
| スロット再利用 | 返却したスロットを別スレッドが取得でき、`totalWrites` を引き継ぐこと（0 に戻さない） |
| reset | 書き込み中に `reset()` が呼ばれたら世代を進めず `resetDeferred` を数え、書き手は次の書き込みで世代違いに気づいて取り直すこと（C++ 側） |
| epoch 0 | `currentEpochValid == 1` かつ値 0 を欠測として扱わないこと（周回後の正当値） |
| 統合順 | `publishedTs = 0` の entry が `effectiveT0` で並び、時刻 0 の先頭へ固まらないこと |
| リング | 容量超過で `dropped` が増え、直近の entry が残ることを確認する |
| 無効時 | `CONVOPEQ_RETIRE_RING` 未設定で 1 件も書かれず、出力ファイルも作られないことを確認する |
| 並行性 | 2 スレッドから完了させ、index の重複が無いこと・件数が一致することを確認する |
| ミューテーション | tick リングを外すと `tickWait` と `stallWait` が区別できなくなる（`stallWait` が常に 0 になる）ことを検出できるテストにする |
| 性能 | 無効時のオーバーヘッドが測定誤差以下であることを、ループ回数と所要時間で確認する |

仕様モデルの確認（2026-11-24 23:26）: この定義をそのまま参照実装した `check_additivity.py` で、例、端点 5 ケース、
`headId` の 4 状態、`latency` の全体式と順序不整合 4 種、`ebrWait` の 6 分岐（即時・公開先行・Reader 先行・公開不要・
別ドメインの除外・破棄時刻での代用）、非タイマー走査（`nonTimerWait`）、3 残差（`residual` / `ebrResidual` / `residualTotal`）の 0、
admission protocol の 3 つの順序、reset と admission の逐次順序、スロットの再利用、リングの巡回、ランダム 50,000 ケースを試した。
加算の最大誤差 2.3e-13、負値 0 件。`python check_additivity.py` で再実行できる。
**実装の検証ではなく、定義の整合と順序の確認である**（並行性の証明ではない。7.1）。

### 7.1 参照モデルで確認できること・C++ 実装で別に確認すること

| 性質 | 参照モデル（`check_additivity.py`） | C++ 実装 |
| --- | --- | --- |
| 加算性・端点・headId の分類 | 確認する | 同じ値を再現すること |
| `isOlder` の周回比較 | 確認する（境界 5 種） | 同じ比較器を使うこと |
| `enqueueDelay` と `latency` の恒等式 | 確認する | 記録値で成立すること |
| EBR の分岐（即時・公開先行・Reader 先行・公開不要・別ドメイン・破棄時刻） | 確認する（シーケンスモデル） | 実際の観測で一致すること |
| 非タイマー走査と 3 残差 | 確認する | 実装値で同じ 0 と一致すること |
| reset と admission の順序 | 逐次で確認する（世代を進めない条件） | 同時実行と世代更新の境界を TSan と反復試験で確認する |
| `recordingClosed` と `inflight` の競合窓 | 順序の筋道だけを確認する（並行性の証明ではない） | TSan と反復試験で確認する |
| 書き手の一意割り当て | 空きスロットの取得・返却・再利用を確認する | 同時実行試験で一意性を確認する |
| `publishIndex` と `publishIndexAtSafe` の対応 | 確認しない | dump から参照整合性を確認する |

**参照モデルは逐次のシーケンスモデルであり、並行性の安全性を証明しない。** 並行性は C++ 側の試験（TSan・反復・停止との競合）で確認する。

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

- 答えられる: `driverWait` のうち何割が `tickWait` / `queueWait` / `stallWait` / `scanDelay` か。`enqueueDelay` と `ebrWait`（公開待ち・Reader 待ち）の内訳。p50 / p95 / p99 と最大。起動と定常の差。強制証跡モードの寄与。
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
