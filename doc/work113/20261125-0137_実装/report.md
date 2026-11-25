# 退役遅延 per-entry 計測の実装（Phase 1）

> **SUPERSEDED**: レビュー指摘への対応版は `doc/work113/20261125-0919_レビュー対応/report.md`。数値はそちらを正とする。

- 作業日時: 2026-11-25 01:37
- 仕様基準: v6.6 承認版（`spec.md` 50,220 B / `73847cc6…`、`criteria.md` `c47b0fc1…`、`check_additivity.py` `51d28465…`）
- ブランチ: `impl/per-entry-20261125`
- 範囲: Phase 1（計測機構の実装）のみ。測定・B-11 gate 変更・PR・push・merge は行っていない。

## 1. 実装の要点

既存の `RetireLatencyRecorder`（50 ms 判定・HB 出力）は削除も置換もしていない。per-entry 計測は `RetirePerEntryRecorder` として別の責務で併設し、既存の判定・集計・出力キーは変えていない。

| 要素 | 実装 |
| --- | --- |
| entry リング | 8 本 × 1024 件。書き手は `recordComplete` の呼出し元 |
| tick リング | 1 本 × 1024 件。`timerCallback` の入口で 1 件 |
| publish リング | 4 本 × 128 件。`EpochDomain::publishEpoch` で 1 件 |
| safety sample リング | 8 本 × 64 件。`reclaim` の走査で 1 件 |
| リング確保 | `slotFree[i]` の CAS。取れなければ `writerOverflow` |
| TLS | リング種別ごとに `{ring, generation}`。終了時は admission を通して解放 |
| admission | `inflight++`（seq_cst）→ `closed` 判定 → 世代比較 → 書き込み → `inflight--`（release） |
| reset | `closed` を立てる → 全 `inflight` が 0 を待つ（50 ms）→ 世代を進める。0 にならなければ `resetDeferred` |
| 寿命 | `new (std::nothrow)` した記憶領域をプロセス終了まで保持（2.7） |
| 有効化 | `CONVOPEQ_RETIRE_RING=1`。無効時は `instance()` が nullptr を返し、呼出し側は何もしない |
| 出力 | `retire_entries.jsonl`、`retire_ticks.jsonl`、`retire_publishes.jsonl`、`retire_safety_samples.jsonl`、`retire_split_summary.json` |

合計メモリは約 700 KiB（entry 8 × 1024 × 72 B ≈ 576 KiB、tick 88 KiB、publish 32 KiB、sample 16 KiB）。仕様の上限 1.5 MiB の内側に収まる。

### 1.1 D1（`publishedTs` の保存先）の実装

`DeletionEntry` の 56 B / 64 B のサイズ契約は変えていない。キューに `publishedTsNs_[4096]`（32 KiB）を並列配列として持たせ、次の契約で運用する。

- 添字はキューの物理スロット（`pos & kMask`）と一致する。
- 書くのは**非 RT 専用の `enqueueMeasured()` を通った producer だけ**。スロット予約に成功した producer が、`seq` の release 公開の直前に書く。
- consumer は `seq` の acquire でエントリを観測した後に読み、スロット再利用を公知する `seq` の release より前に読み終える。
- 新しい enqueue は必ず上書きする。enqueue に失敗した producer は配列に触れない。
- `publishedTs == 0` を欠測として `t0Source` で区別する（1 = 公開時刻、2 = RT の要求時刻、3 = 要求時刻のみ）。

### 1.2 producer の実行スレッド（Owner 指示の再確認）

現行ソースには **RT producer が存在する**。`ISRRetireRouter::retireRT` → `EpochDomain::enqueueRetireRt` → `DeferredDeletionQueue::enqueue` の経路で、音声スレッドから同じキューへ enqueue する。

そのため「全 enqueue が非 RT」という前提は成り立たない。実装では API を分けた。

- RT: `enqueueRetireRt` → 従来の `enqueue`（時刻取得も store もしない）
- 非 RT: `enqueueRetire` / `enqueueRetireTyped` / `enqueueRetireSized` → `enqueueMeasured`（`steadyNowNs()` を 1 回取り、`seq` 公開前に store）

`EpochDomain::enqueueRetireRt` は `enqueue` のままなので、RT 経路に計測用の処理は入っていない。

### 1.3 実装中に見つけて直した不整合

- `fetch_add` は加算前の値を返すため、publish の `epochAfter` が `epochBefore` と同じ値になっていた。`epochBefore + 1` に修正し、全 17 件で `epochAfter == epochBefore + 1` を確認した。
- safety sample を reclaim の呼出しごとに書いていたため、12 秒で 74,025 件が容量超過していた。同一スレッドで `(minReaderEpoch, currentEpoch)` が変わったときだけ書くようにし、15 件・欠落 0 にした（最初に真になった観測を残す目的は変えない）。
- 未走査 entry の `destroyTs - firstScanTs` が巨大値になっていた。`scanned` を出力し、未走査は差分を出さないようにした。
- entry の JSONL が 512 B のバッファで切れていた。1200 B に広げ、全行が JSON として読めることを確認した。
- **`publishedTs` の読み出し位置を 2 回修正した。** 最初は走査のたびに読んで 0 に戻していたため、回収されずに残った entry の時刻を失っていた（EQ の queue 60 件のうち 3 件が欠測）。次に「読み出しと 0 クリア」を実際に取り出す CAS 成功後に移し、`t0Source` は `rtPath` を優先するようにした（RT の enqueue は時刻を書かないため、直前の世代の値が残っていても公開時刻と誤認しない）。最終実測は published 68 / requestOnly 65 で、**EQ の queue 60 件と EngineISR の queue 8 件がすべて公開時刻を持つ**。

## 2. 仕様適合表

| v6.6 の要件 | 実装 | 判定 |
| --- | --- | --- |
| 4 種類のリングを別々に持つ | 実装（entry / tick / publish / sample） | 適合 |
| 書き手ごとにリングを分ける（8 / 1 / 4 / 8 本） | 実装。リング単位の CAS で確保 | 適合 |
| リング種別ごとの TLS `{slot, slotGeneration}` | 実装（4 種別で独立） | 適合 |
| 書き込みの admission 順序 | 実装（inflight → closed → 世代 → 書き込み → inflight） | 適合 |
| TLS 終了時の admission | 実装（closed / 世代不一致では触らない） | 適合 |
| reset の順序と `resetDeferred` | 実装（50 ms 待ち・失敗時は世代を進めない） | 適合 |
| Recorder のプロセス寿命 | 実装（意図的に解放しない） | 適合 |
| entry のフィールド | 実装。`path` と `requestId` を追加（§6 の `path=queue` 分母と `headId` 照合に必要） | 適合（追加） |
| `publishedTs` / `t0Source` | 実装（並列配列） | 適合 |
| `firstScanTs` / `minReaderEpochAtScan` | 実装 | 適合 |
| `currentEpochAtScan` / `currentEpochValid` | `EpochDomain::tryReclaim` から `currentEpoch()` を渡す | 適合（Snapshot 経路は未取得で 0） |
| `scanThread` | WaitForDrain / EngineTimerCallback のみ設定 | **部分**（下記 3.1） |
| tick の走査詳細（`stopReason` / `headId` / `entriesScanned`） | 記録する枠はあるが、値の取得経路が無い | **未達**（3.2） |
| publish の `reason` / `source` | EQ の `flushPendingEpochAdvance` は理由を設定。`source` は常に Unknown | **部分**（3.3） |
| publish の `headIdAtPublish` | 常に「不明」 | **部分**（3.3） |
| `ebrWait` の 2 分解 | dump 時に publish と sample から導出（同一 domain のみ） | 適合 |
| `driverWait` の成分分解（tick 突き合わせ） | tick の走査詳細が無いため未計算（`tickSplitAvailable=false`） | **未達**（3.2） |
| 出力形式（JSONL + summary） | 実装。並びは `effectiveT0` → `requestId` | 適合 |
| 欠測・overflow を隠さない | `publishTsMissing` / `currentEpochMissing` / `dropped` / `writerOverflow` / `skippedAtDump` を出力 | 適合 |
| RT 経路に時刻取得・store を足さない | RT は `enqueue` のまま。新規処理なし | 適合 |
| 計測無効時に既存動作を変えない | `instance()` が nullptr。既存の 3 分類・50 ms 判定は不変 | 適合 |

## 3. 未達・制約（追加の承認が必要な点）

### 3.1 `scanThread` の値

`WaitForDrain` と `EngineTimerCallback` は設定できる。Coordinator / ReleaseResources / Destructor は、それぞれ `AudioEngine.CtorDtor.cpp` と `AudioEngine.Processing.ReleaseResources.cpp` に入口があるが、**この 2 ファイルは承認された変更対象の上限に無い**ため触っていない。現状は `Unknown`（0）で出力される。

### 3.2 tick の走査詳細（`driverWait` の分解）

`tryReclaim()` は `void`、`DeferredDeletionQueue::reclaim()` は件数だけを返すため、`stopReason` / `headId` / `entriesScanned` を tick に載せられない。値を取るには次のいずれかが必要で、いずれも上限外のファイルを含む。

- `EpochDomain::tryReclaim` に out 引数を足す（`EpochDomain.h` は上限内だが、`ISRRetireRouter.h` の委譲が上限外）
- `IQRetireRouter` / `ISRRetireRouter` に走査結果の戻り値を足す

このため `tickSplitAvailable=false` を出力し、`tickWait` / `queueWait` / `stallWait` / `scanDelay` は未計算である。**0 件を「詰まりなし」と読める形では出していない。**

### 3.3 publish の `source` と `headIdAtPublish`

`source`（bootstrap / executor / drain / shutdown）は呼出し元の種別が必要で、7 経路すべてに引数を足すと上限外のファイル（`AudioEngine.h`、`ReleaseResources.cpp`、`SnapshotCoordinator.*`）に及ぶ。現状は `Unknown`。

`headIdAtPublish` はキューがポインタしか持たず、`requestId` への変換表が無いため常に「不明」を表す `0xFFFFFFFFFFFFFFFF` を書く。

### 3.4 dump の実行位置

仕様は「shutdown の最後（`drainAll` の後）」。実装は `waitForDrain` の終了時（`AudioEngine.Threading.cpp` は上限内）に 1 回だけ書き出す。`drainAll` は `ReleaseResources.cpp` と `CtorDtor.cpp` にあり上限外のため、**最終 `drainAll` より前に固定される**。`drainAll` 経路の entry は `path=drainAll` として記録され、EQ の分母（`path=queue`）には入らない。

### 3.5 TSan

MSVC では実行できない（`CMakeLists.txt` 2604 が明示的に拒否、`CONVOPEQ_ENABLE_TSAN_SUBSTRATE` は Linux clang 前提）。**未実施**である。代替は ASan Debug、反復ストレス、参照モデル、本単体テストで、C++ の並行性の残余リスクは未解消のまま残る。

## 4. 変更ファイル

| ファイル | 変更 | 行数 |
| --- | --- | --- |
| `src/audioengine/RetirePerEntryRecorder.h` | 新規（リング・TLS・admission・reset・集計） | 追加 |
| `src/audioengine/RetirePerEntryDump.cpp` | 新規（導出と出力） | 追加 |
| `src/tests/RetirePerEntryRecorderTests.cpp` | 新規（単体テスト） | 追加 |
| `src/DeferredDeletionQueue.h` | `publishedTsNs_`、`enqueueMeasured`、`reclaim` の引数、sample 記録 | +53 / -4 |
| `src/audioengine/ISRRetireLatency.h` | `recordComplete` の引数追加、per-entry への転送、`reset` 連鎖、寿命 | +59 / -4 |
| `src/core/EpochDomain.h` | 非 RT enqueue の測定化、`tryReclaim` の引数、publish 記録 | +49 / -4 |
| `src/eqprocessor/EQProcessor.Core.cpp` | publish 理由の引き渡し | +21 |
| `src/audioengine/AudioEngine.Timer.cpp` | tick 記録、走査スレッドの設定 | +38 |
| `src/audioengine/AudioEngine.Threading.cpp` | dump の起動、走査スレッドの設定 | +22 |
| `CMakeLists.txt` | 出力 TU の追加、テストターゲット | +15 |

仕様ファイル（`spec.md`、`criteria.md`、`check_additivity.py`、`APPROVAL.md`）は変更していない。

## 5. 検証結果

| 検証 | 結果 |
| --- | --- |
| Release ビルド（`ConvoPeq`） | 成功（エラー 0） |
| 関連ターゲット（`AudioEngineHarness`、`ISRSemanticValidationTests`、`DeferredDeletionQueueReclaimTests`、`DomainTagTests`、`ISREvidenceExporterTests`） | 成功 |
| `ctest -C Release` | **71/71 PASS**（182.4 秒） |
| 参照モデル `check_additivity.py`（無改変） | rc 0（既存の全項目 + 50,000 ケース） |
| 単体テスト `RetirePerEntryRecorderTests` | 14 項目 PASS（有効化、2 書き手、8 本超過の overflow、順序不整合、dump、reset 後の再記録） |
| 実測サンプル（12 秒・計測有効） | entry 133（EQ 123 / EngineISR 10）、tick 119、publish 17、sample 15、欠落 0、overflow 0 |
| 非干渉（12 秒・有効 / 無効） | 14.46 秒 / 13.94 秒（差は dump の書き出しを含む） |

実測サンプルの内訳は次のとおり。

- EQ の `path=queue` は **60 件**、50 ms 超は **40 件（66.7%）**。2026-11-24 の 99 実行で得た 40/60（66.7%）と一致する。
- EQ の `driverWait` は p50 10.8 µs、p95 797.9 ms。`ebrWait` は p99 2.6 µs、最大 2.6 µs。**待ちの主成分は EBR ではなく走査側**という既存の結論と整合する。
- EngineISR は 10 件、50 ms 超 1 件（10%）、最大 61.6 ms。99 実行の 8.1%（3.6〜15.3%）の範囲内。
- `t0Source` は published 68 / requestOnly 65。無い側は `drainAll` / `sync` / `drain` の経路（`publishedTs` を渡さない完了）である。`path=queue` の EQ 60 件・EngineISR 8 件はすべて published である。
- `publishedOrderErrors` 0、`writerOverflow` 0、`resetDeferred` 0、`skippedAtDump` 0。

## 6. Phase 2 に向けた状態

- 実装は仕様の骨格（リング・TLS・admission・reset・寿命・`publishedTs`・EBR 分解）を満たす。
- **未達は 3 点**: tick の走査詳細（`driverWait` の成分分解）、`scanThread` の 3 種別、publish の `source` と `headIdAtPublish`。いずれも上限外ファイルの変更が要る。
- TSan は未実施。C++ の並行性は未証明である。
- Phase 2 の前に、上記 3 点を「このまま制約として受け入れる」か「変更対象を広げて実装する」かの判断が必要である。変更対象を広げる場合の追加候補は `src/audioengine/ISRRetireRouter.h`、`src/audioengine/AudioEngine.h`、`src/audioengine/AudioEngine.CtorDtor.cpp`、`src/audioengine/AudioEngine.Processing.ReleaseResources.cpp`、`src/core/SnapshotCoordinator.h`、`src/eqprocessor/EQProcessor.h`。
