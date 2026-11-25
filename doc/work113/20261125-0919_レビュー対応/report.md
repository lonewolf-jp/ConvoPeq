# Phase 1 レビュー対応（v6.6 計測器の修正）

> **SUPERSEDED**: 第 2 版は `doc/work113/20261125-0938_レビュー対応2/report.md`。数値と sample 設計はそちらを正とする。

- 作業日時: 2026-11-25 09:19
- 仕様基準: v6.6 承認版（`spec.md` `73847cc6…`、`criteria.md` `c47b0fc1…`、`check_additivity.py` `51d28465…`）
- ブランチ: `impl/per-entry-20261125`
- 前版の報告: `doc/work113/20261125-0137_実装/report.md`（数値は本版で置き換え）

## 1. 指摘への対応

### 1.1 `publishEpoch()` の戻り値と epoch 記録（最優先）

**指摘**: 戻り値を加算後の値に変えており、`SnapshotCoordinator` が退役 epoch に使う値の意味が変わっていた。`epochBefore` の取得と加算も原子的でなかった。

**修正**: `fetchAddAtomic(globalEpoch, 1, acq_rel)` の**戻り値（加算前の値）をそのまま返す**従来契約に戻し、記録には `epochBefore = 戻り値`、`epochAfter = epochBefore + 1` を使う。読み直し（`currentEpoch()`）を挟まないため、並行 publisher でも各記録が実際の前進と一致する。

**検証**: `RetirePerEntryPublishEpochTests` を追加。単一スレッドで「戻り値 = 呼出し前の epoch」「呼出し後は +1」を確認し、3 スレッド × 60 回の並行 publish で、戻り値が重複しないこと、`epochAfter == epochBefore + 1` が全件で成立すること、`epochBefore` が重複しないこと、最終 epoch が `開始 + 180` になることを確認した。15 回連続で PASS。

### 1.2 reset の admission（最優先）

**指摘**: リングごとに順番に reset していたため、後続リングが開いたままになり、途中失敗で短絡して残りが reset されず、「失敗時は全リング closed」が保証されていなかった。

**修正**: 記録全体で 1 つの境界にした。**全リングを先に閉じる → 全リングの `inflight` が 0 になるのを待つ（各 50 ms、短絡させず全部見る）→ すべて 0 のときだけ全リングの世代を進めてスロットを初期化 → 再開**。1 つでも 0 にならなければ世代を進めず、全リング closed のまま `resetDeferred` を数える。

**検証**: `RetirePerEntryRecorderTests` に、tick リングの `inflight` を 1 にして reset を呼ぶケースを追加。`enableAndReset()` が false を返し、**4 リングすべてが closed**、世代が進まないこと、`resetDeferred` が増えることを確認した。塞ぎを解除すると再開し、4 リングすべてが open になることも確認している。

### 1.3 D1（`publishedTs`）

**指摘 3.1**: 計測無効でも `enqueueMeasured()` が時刻取得と store をしていた。

**修正**: `enqueueMeasured()` の内部で `instance() != nullptr` を評価し、**無効時は `capturePublishTs = false`**（時刻取得も store もしない）。consumer 側の読み出しと 0 クリアも、同じ判定の内側に置いた。

**指摘 3.2**: `enqueueRetireSized()` が `capturePublishTs` を渡しておらず、診断 ON 構成で `publishedTs` が付かない。

**修正**: `enqueueSized()` に `capturePublishTs` を追加し、`EpochDomain::enqueueRetireSized` が計測有効時だけ true を渡すようにした。

**検証**: `CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS=1` を定義した単体 TU を cl でコンパイルし、診断 ON の経路が構文・型として通ることを確認（診断 ON のフルビルドは実施していない）。

**同期契約（変更なし）**: 予約 CAS 成功後・`seq` の release 直前に producer が書き、consumer は dequeue の CAS 成功後に読んで 0 に戻す。`enqueue` に失敗した producer は配列に触れない。RT は `enqueue` のままで時刻取得も store もしない。

### 1.4 safety sample と EBR 分解

**指摘**: 呼出しごとに記録していない、`headId` / `headEpoch` が無い、domain が重複判定に無い、reset 後も TLS 状態が残る、`minReaderEpochAfter` を安全条件に使っていない、走査 1 回の時刻取得が 2 回になっている箇所がある。

**修正**:

- sample は **`reclaim` の呼出しごとに 1 件**（重複判定を廃止）。
- `PerSampleRecord` に `headId` / `headEpoch` / `headPresent` を追加。`headEpoch` は先頭 entry の epoch、`headId` はキューが requestId を持たないため「不明」を表す `0xFFFFFFFFFFFFFFFF`。
- domain は `EpochDomain::tryReclaim` から `domainId_` を `reclaim` に渡す（sample の domain と dedup の混線を解消）。
- 走査 1 回につき `steadyNowNs()` は 1 回。`firstScanTs` と sample で同じ値を使う。
- `deriveEbr()` は safety sample に加えて **publish の `minReaderEpochAfter`** も安全条件の観測点として使う。
- `safeObservationLag`（直前に偽だった観測から安全成立までの差）と `observationSparse`（`P + T` 超）を出力に追加。`P = 100 ms`、`T = 5 ms` も summary に書く。

**残る制約**: sample の容量は 8 × 64 = 512 件だが、実測では 12 秒で 82,236 件の書き込みがあり、**大半が上書きされる**（`dropped.samples`）。そのため `safeObservationLag` は「偽の観測が残っている場合」しか算出できず、今回の実測は 0 件（未算出）である。**0 を「ずれ無し」と読まない。** これは仕様の容量見積り（1 実行 512 件）と実測（82,236 件）の不一致であり、仕様変更の判断が必要である。

### 1.5 dump の実行位置（最優先）

**指摘**: `waitForDrain()` の終了時に書いており、最終 `drainAll()` より前に閉じていた。

**修正**: `waitForDrain` から dump を外し、**`~AudioEngine` の最終 `drainAll()` と後処理の後**に 1 回だけ書くようにした。`dumpAll()` は 1 実行 1 回のまま。

**変更対象の追加（申請）**: この修正のため `src/audioengine/AudioEngine.CtorDtor.cpp` を変更した（最終 `diagLog` の直前に 2 行）。承認済みの上限に無いファイルであるため、**追加の承認をお願いする**。`ReleaseResources.cpp` は触っていない。

**検証**: 12 秒実行で 5 ファイルが生成され、`path=drainAll` の entry 63 件が含まれることを確認した（最終 drain の後に書けている）。

### 1.6 報告書と summary の不一致

**指摘**: 報告書と summary の数値が別実行で、EngineISR の超過件数と最大値が食い違っていた。summary に `path=queue` の分母が無かった。

**修正**: summary に `queueCount` / `queueOver50ms` / `queueOver100ms` / `queueLatency`（p50 / p95 / p99 / max）を追加し、**報告書の数値はすべて 1 回の最終実行の JSONL と summary から作る**ことにした。今回の数値は 5 章に載せる。

## 2. 仕様適合表（更新）

| v6.6 の要件 | 状態 |
| --- | --- |
| 4 リング・書き手ごとの分離・リング単位 CAS | 適合 |
| 種別ごとの TLS、書き込みの admission | 適合 |
| TLS 終了時の admission | 適合 |
| reset の全体境界（閉じる → 待つ → 進める）と `resetDeferred` | 適合 |
| Recorder のプロセス寿命 | 適合 |
| `publishedTs`（非 RT のみ・`seq` 前後・欠測の区別） | 適合 |
| `enqueueSized` の計測 | 適合（診断 ON は構文検査のみ） |
| publish の記録（domain / 前後 epoch / reason / minReaderAfter） | 適合（`source` は Unknown、`headIdAtPublish` は不明） |
| tick 記録（cadence） | 部分（走査詳細が未取得） |
| tick の走査詳細・`driverWait` の成分分解 | **未達**（`tickSplitAvailable=false`） |
| `scanThread` | 部分（WaitForDrain / EngineTimerCallback のみ） |
| sample（呼出しごと・head・domain） | 適合（容量不足は仕様側の課題） |
| `ebrWait` の 2 分解（`minReaderEpochAfter` を含む） | 適合 |
| `safeObservationLag` | 実装したが、容量超過のため今回は未算出 |
| dump（最終 `drainAll` 後） | 適合（`CtorDtor.cpp` の追加承認が必要） |
| RT 経路への追加処理なし | 適合 |
| 計測無効時の追加コストなし | 適合（時刻取得も store もしない） |

## 3. 変更ファイル

| ファイル | 変更 |
| --- | --- |
| `src/audioengine/RetirePerEntryRecorder.h` | 新規（リング・TLS・admission・**全体 reset**・sample 拡張・テスト継ぎ目） |
| `src/audioengine/RetirePerEntryDump.cpp` | 新規（EBR 分解・lag・queue 分母・出力） |
| `src/tests/RetirePerEntryRecorderTests.cpp` | 新規（reset 失敗・再開を含む） |
| `src/tests/RetirePerEntryPublishEpochTests.cpp` | 新規（`publishEpoch` の契約と並行性） |
| `src/DeferredDeletionQueue.h` | 並列配列、`enqueueMeasured` の無効時素通り、`enqueueSized`、sample 毎回、走査 1 時刻 |
| `src/audioengine/ISRRetireLatency.h` | `recordComplete` の引数、per-entry 転送、寿命 |
| `src/core/EpochDomain.h` | publish 記録と**戻り値契約の維持**、reclaim への domain 引数、`enqueueSized` の計測 |
| `src/eqprocessor/EQProcessor.Core.cpp` | publish 理由の引き渡し |
| `src/audioengine/AudioEngine.Timer.cpp` | tick 記録 |
| `src/audioengine/AudioEngine.Threading.cpp` | 走査スレッドの設定（dump はここから外した） |
| `src/audioengine/AudioEngine.CtorDtor.cpp` | **追加申請**: 最終 drain 後の dump |
| `CMakeLists.txt` | 新規ターゲット 2 件 |

## 4. 検証

| 検証 | 結果 |
| --- | --- |
| Release ビルド（`ConvoPeq`、`AudioEngineHarness`） | 成功 |
| `ctest -C Release` | **72/72 PASS**（181.4 秒） |
| `RetirePerEntryPublishEpochTests` | 15 回連続 PASS |
| 参照モデル `check_additivity.py` | rc 0 |
| 診断 ON の構文検査 | 成功（フルビルドは未実施） |
| 非干渉（12 秒・有効 / 無効） | 14.44 秒 / 13.91 秒 |

## 5. 最終実行の数値（同一実行から作成）

実行: 12 秒、通常モード、`CONVOPEQ_RETIRE_RING=1`。

| 項目 | EQ | EngineISR |
| --- | --- | --- |
| entry 件数（全体） | 123 | 10 |
| `path=queue` の件数 | 60 | 8 |
| 50 ms 超（queue） | 40（66.7%） | 0 |
| 100 ms 超（queue） | 40（66.7%） | 0 |
| latency p50 / p95 / max（queue） | 163.1 ms / 752.1 ms / 752.1 ms | 5.17 ms / 38.3 ms / 38.3 ms |
| driverWait p50 / p95 | 10.8 µs / 752.1 ms | 3.42 ms / 34.9 ms |
| ebrWait p50 / p99 / max | 0 / 7.4 µs / 8.5 µs | 0 / 0 / 0 |
| ebrPublishWait max | 0 | 0 |
| execWait p50 / max | 3.6 µs / 752.1 ms | 6.5 µs / 34.9 ms |

共通の診断値: `publishedTs` 68 / `requestOnly` 65、`publishedOrderErrors` 0、`writerOverflow` 0、`resetDeferred` 0、`skippedAtDump` 0、`safeAtDestroyOnly` 3、`safeWithoutPublish` 3、`observationSparse` 0、`safeObservationLag` 未算出（0 件）、`dropped.samples` 82,236。

`t0Source` は `path=queue` の 68 件（EQ 60 + EngineISR 8）がすべて公開時刻を持つ。`requestOnly` は `drainAll` / `sync` / `drain` の経路である。

## 6. 残る課題

1. **tick の走査詳細**（`stopReason` / `headId` / `entriesScanned`）: `tryReclaim` が結果を返さないため未取得。`driverWait` の成分分解は未実施で、`tickSplitAvailable=false` を出している。
2. **`scanThread`** の Coordinator / ReleaseResources / Destructor: 入口が上限外ファイルにあり、`Unknown` のまま。
3. **publish の `source` / `headIdAtPublish`**: 呼出し元の種別と requestId への変換が無く、Unknown / 不明のまま。
4. **sample の容量**: 実測 82,236 件/12 秒に対し 512 件。仕様の見積りを超えており、容量増加か間引きのどちらかを決める必要がある（**仕様変更の承認事項**）。
5. **`safeObservationLag`**: 上記 4 のため今回は未算出。
6. **TSan**: MSVC で未実施。残余リスクは未解消。

## 7. 次の段階

実装の修正は上記のとおり完了した。Phase 2（検証）の開始には、本版の差分レビューと、`AudioEngine.CtorDtor.cpp` の変更追加の承認が必要である。sample 容量の扱いは仕様変更として別途判断をお願いする。
