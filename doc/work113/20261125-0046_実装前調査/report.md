# 退役遅延 per-entry 計測の実装前調査（Phase 0）

- 作業日時: 2026-11-25 00:46
- 対象: `C:\VSC_Project\integ\ConvoPeq`（作業ツリー）と `C:\VSC_Project\ConvoPeq`（保護ツリー・読み取りのみ）
- 仕様基準: v6.6 承認版（`v6.6-approved-20261125-0034`、承認コミット `7faa4c95`）
- 仕様の同定: `spec.md` 50,220 B / `73847cc6…`、`criteria.md` 8,528 B / `c47b0fc1…`、`check_additivity.py` 27,034 B / `51d28465…`

この文書は Phase 0（実装前調査）の結果である。実装・測定・gate 変更・PR は行っていない。

## 1. 結論の要約

仕様が名指す 3 つのファイルは現行ソースに存在し、配置の前提は一致している。一方、**計測器の内部構造は仕様と大きく異なる**。仕様が要求する 4 種類のリング、リング単位の `slotFree` / `inflight` / `slotGeneration`、リング種別ごとの TLS、admission、世代付き reset、`publishedTs`、tick リング、publish リングは現行に存在しない。

したがって Phase 1 は「既存 512 スロット実装の部分修正」ではなく、**per-entry 計測系の新設と、既存の書き込み点への接続**になる。既存の `RetireLatencyRecorder`（合否判定と既存出力）は残し、per-entry 系を併設する方針が安全である。

Phase 1 の着手前に確認したい論点が 2 つある（6 章 D1・D2）。`publishedTs` の保存先（現行 `DeletionEntry` のサイズ固定 `static_assert` と衝突する）と、TSan の可用性（MSVC では実行できない）である。実装配置の前提は D3〜D5 に記す。どちらも仕様本文の変更ではなく実装配置・検証手段の決定で解消できる。

## 2. リポジトリの状態

| 項目 | 保護ツリー `C:\VSC_Project\ConvoPeq` | 作業ツリー `C:\VSC_Project\integ\ConvoPeq` |
| --- | --- | --- |
| branch | `main` | `docs/isr-tail-20261124` |
| HEAD | `4d476d5c`（2026-11-14 18:22） | `7faa4c95`（2026-11-25 00:33） |
| working tree | 未コミット 196 件（追跡外 153・変更 43） | clean |
| `origin/main` | `75e64841` | `4d476d5c` |
| 位置関係 | — | `origin/main` を包含し 298 ahead / 0 behind |
| worktree | 6 本 | 1 本 |

保護ツリーは指示どおり読み取りのみで扱った。作業ツリーのブランチ名は `docs/` で始まるが、中身は計測仕様の文書だけである。実装は別ブランチを切る必要がある（6 章 D5）。

既存のビルドツリーは `build/` と `build-asan/` の 2 つがある。`build/` の `ctest -N` は **70 件**を登録している（`CMakeLists.txt` の `add_test` も 70 箇所）。

## 3. 仕様が指すファイルと現行実装

### 3.1 `src/audioengine/ISRRetireLatency.h`（58,518 B）

現行の `RetireLatencyRecorder` は**単一のリング**で、次の構成である。

| 要素 | 現行値 |
| --- | --- |
| スロット数 | `kSlots = 512`（`kRanges = 8` × `kRangeSize = 64`） |
| observation 容量 | `kObservationCapacity = 256` |
| 判定閾値 | `kThresholdNs = 50'000'000`（50 ms・変更しない） |
| TLS | `thread_local std::uint32_t assigned`（**range 番号のみ**） |
| スロット確保 | `state` の CAS（`claim`）。完了時はオブジェクトポインタで照合 |
| 公開 API | `recordRequest` / `recordRequestRT` / `recordSafe` / `recordComplete` / `snapshot` |
| 単一性 | `instance()` の関数ローカル `static RetireLatencyRecorder recorder` |

`Observation` は `requestId`、`epoch`、`latencyNs`、`path`、`enqueueTsNs`、`safeTsNs`、`minReaderEpoch`、`minReaderSlot`、`firstScanTsNs`、`driverWaitNs`、`ebrWaitNs`、`execWaitNs`、`unclassifiedNs`、`classified` を持つ。3 分類（`driverWait` / `ebrWait` / `execWait`）までは実装済みで、per-entry の成分分離は未実装である。

### 3.2 EQ 退役ドライバ: `src/audioengine/AudioEngine.Timer.cpp`

`timerCallback` の 597〜601 行で、`! isShutdownInProgress()` のとき `resolveActiveRuntimeDSPFromRuntimeWorldOnly(...)` の `eqRt().driveRetireReclaimNonRt()` を呼ぶ。周期は既存の `startTimer(100)` で、新しいタイマーやスレッドは追加されていない。

### 3.3 Coordinator: `src/audioengine/AudioEngine.Threading.cpp`

Coordinator ループ、`waitForDrain` の C3-D 前進、`drainDeferredRetireQueues` の呼出しがある。EngineISR 側の走査はここから起動される。

### 3.4 キュー: `src/DeferredDeletionQueue.h`

4096 スロットのロックフリー MPMC キューである。`DeletionEntry` は `ptr`、`deleter`、`epoch`、`type`、`domainId`、`publicationSequenceId`、`generation`、`firstScanTsNs` を持ち、サイズは `static_assert` で **診断 OFF 56 B / ON 64 B** に固定されている。リング本体の publish は `enqueueImpl` の `publishAtomic(seq_atom, pos + 1, release)`（235 行付近）である。

`reclaim` は先頭から評価し、`entry.firstScanTsNs == 0` のときだけ `steadyNowNs()` を書く（272〜273 行）。CAS 成功後に `recordSafe` と `recordComplete` を呼び、`entry.domainId` と `entry.firstScanTsNs` を渡す（292〜302 行）。

### 3.5 domain の刻印

`src/core/RetireDomain.h` の `RetireDomainId`（`Unstamped` / `Unknown` / `EngineISR` / `EQ`）を、`EpochDomain` が enqueue 時に `DeletionEntry.domainId` へ刻印する。EQ と EngineISR の識別は既に成立している。

## 4. 仕様との差分

| 仕様項目 | 現行 | 必要な作業 |
| --- | --- | --- |
| entry リング 8 本 × 1024 件 | 単一リング 512 スロット | 新設（既存は残す） |
| tick リング 1 本 × 1024 件 | なし | 新設 |
| publish リング 4 本 × 128 件 | なし | 新設 |
| safety sample リング 8 本 × 64 件 | `safeTsNs` のみ（スロット内） | 新設 |
| リング単位の `slotFree` / `inflight` / `slotGeneration` | なし（`state` CAS と range TLS） | 新設 |
| TLS `{slot, slotGeneration}`（リング種別ごと） | `uint32_t assigned`（range） | 置換 |
| 書き込みと TLS 終了の admission | なし | 新設 |
| reset（閉鎖 → inflight 0 待ち → 世代前進） | `reset()` は値の初期化のみ | 新設 |
| `publishedTsNs` / `t0Source` | なし（t0 は要求時刻のみ） | 新設（保存先の決定が必要） |
| `stopReason` / `headId` / `entriesScanned` | なし（`reclaim` は件数のみ返す） | 新設 |
| `currentEpochAtScan` / `currentEpochValid` | なし | 新設 |
| `scanThread` の種別 | なし（path のみ） | 新設 |
| Recorder のプロセス寿命 | 関数ローカル `static`（終了時に破棄） | 変更が必要 |
| per-entry の出力 | `snapshot()` と `ISRHB` の JSON | 追加 |

## 5. 仕様の要求と現行コードの接続点

### 5.1 `recordRequest` とキュー公開の境界

`ISRRetireRouter::enqueueRetireImpl` は 515 行で `recordRequest` を呼び、その後に 525 行または 529 行で provider へ enqueue する。RT 経路は 576 行の `recordRequestRT` である。

つまり現行の `t0` は**要求時刻**であり、仕様の `t0Source = 3` に相当する。`publishedTs` は取得していない。

### 5.2 `publishedTs` を取れる位置

仕様は「`seq` の release store 直前に取る」と定める。該当するのは `DeferredDeletionQueue::enqueueImpl` の `publishAtomic(seq_atom, pos + 1, release)` の直前である。ここは**キューが requestId を知らない**ため、そのままでは entry リングのレコードに紐づけられない。6 章 D1 で扱う。

### 5.3 `firstScanTs` と `stopReason`

`firstScanTs` は `reclaim()` で記録済みで、そのまま使える。`stopReason` と `headId` は存在しない。`reclaim()` は `uint32_t` の件数だけを返すため、走査の終わり方を渡すには out 引数か戻り値の拡張が要る。制御フローは変えず、`break` した理由を記録するだけで足りる。

### 5.4 `publishEpoch` / `flushPendingEpochAdvance` の全経路

| 呼出し元 | 行 | 備考 |
| --- | --- | --- |
| `AudioEngine.CtorDtor.cpp` | 300, 322 | ForceEpochAdvance と graceful drain の tick |
| `AudioEngine.h` | 6280 | waitForDrain の C3-D 前進 |
| `AudioEngine.Processing.ReleaseResources.cpp` | 305, 323 | 5 秒 drain の前進 |
| `AudioEngine.Publication.cpp` | 18, 28 | 公開 API 経由 |
| `ISRRetireRouter.cpp` → `EpochDomain.h` | 377 → 834 | provider の実体 |
| `SnapshotCoordinator.cpp` / `.h` | 131, 159 / 135, 216 | Snapshot の retire |
| `EQProcessor.Core.cpp` | 88, 122（呼出し元 316, 876） | `flushPendingEpochAdvance`（Release / Prepare） |

domain は `EpochDomain::retireDomainId()` で判別できる。仕様の `source`（bootstrap / executor / drain / shutdown）は呼出し元から渡す必要があり、引数の追加が要る。

### 5.5 `minReaderEpoch` と `currentEpoch`

`minReaderEpoch` は `m_retireRouter->minReaderEpoch()`（`AudioEngine.h` 1905, 5064、`AudioEngine.Timer.cpp` 1247）で読める。`currentEpoch` は `m_retireRouter->currentEpoch()`（`AudioEngine.h` 5028）と `m_epochDomain.currentEpoch()`（5052）で読める。

仕様は「`reclaim` の呼出し側が同じ境界で `currentEpoch` を読んで渡す」と定める。現行の `DeferredDeletionQueue::reclaim(uint64_t minReaderEpoch)` は 1 引数なので、`currentEpoch` を追加する（既定 0、未取得は `currentEpochValid = 0`）。実呼出し元は `EpochDomain.h` 1069 行と 1355 行、および `SnapshotRetireManager::reclaim`（45 行）である。

### 5.6 書き手の棚卸し

| リング | 書き手 | 根拠 |
| --- | --- | --- |
| entry | `recordComplete` の呼出し元（`reclaim`、quarantine drain、drainAll） | `ISRRetireRouter.cpp` 238, 276, 302, 901, 948、`RetireQuarantineStore.h` 142, 183 |
| tick | Message Thread のみ（`timerCallback`） | `AudioEngine.Timer.cpp` 597 |
| publish | Message / Coordinator / bootstrap / shutdown / EQ 呼出し元 | 5.4 の表 |
| safety sample | `recordSafe`（reclaim）と publish 直後 | `DeferredDeletionQueue.h` 292 |

### 5.7 shutdown と TLS

`~AudioEngine` は `stopTimer` → `retryScheduler_->shutdown` → `shutdownCoordinatorLoop` → `stopRebuildThread` → `shutdownWorkerThread` → `publishEpoch` → graceful drain（最大 5 秒）→ 強制 drain の順で進む。

per-entry の TLS はデストラクタでリングに触るため、仕様 2.7 の「プロセス終了まで保持」を実装で満たす必要がある。現行の関数ローカル `static` は静的破棄の順序が不定で、TLS デストラクタより先に破棄され得る。**意図的に解放しない確保**（`new (std::nothrow)` したままプロセス終了まで保持）に変える。これは仕様が許容する代償（最大 1.5 MiB）の範囲である。

## 6. Phase 1 着手前に決める論点

### D1. `publishedTs` の保存先（要判断）

`DeletionEntry` は 56 B / 64 B 固定の `static_assert` を持ち、8 B を足すと破れる。一方、仕様は entry リングに `publishedTsNs` を要求し、取得位置はキューの `seq` release 直前である。選択肢は 3 つある。

| 案 | 内容 | 長所 | 短所 |
| --- | --- | --- | --- |
| A | `DeletionEntry` に `publishedTsNs` を追加 | 素直。完了時にそのまま渡せる | サイズ固定の assert を 64/72 B に変更。キャッシュ占有が増える |
| B | Recorder 側の対応表（requestId と `publishedTs`）に enqueue で書く | キューを触らない | キューが requestId を知らないため、ポインタ照合の表が要る。RT 経路の除外を別に担保する必要 |
| C | キュー内の並列配列 `publishedTsNs[4096]` に、非 RT の enqueue だけが書く | `DeletionEntry` のサイズと RT 経路の書き込みを変えない。完了時にスロット番号で引ける | 32 KiB の追加。キューに診断用の配列が増える |

**推奨は C** である。仕様本文の変更は不要で、`DeletionEntry` のサイズ契約と RT 経路のコストを据え置ける。A は assert とキャッシュ占有の変更を伴い、B はポインタ照合の追加経路が増える。

### D2. TSan の可用性（制約の記録）

`CMakeLists.txt` は MSVC で TSan を明示的に拒否する（2604 行）。`CONVOPEQ_ENABLE_TSAN_SUBSTRATE` は Linux clang 前提である（139, 157 行）。Windows の本構成（MSVC / icx）で TSan を実行した実績はない。

Phase 2 では TSan を「未実施」と明記し、代替として ASan Debug（`build-asan/`）、複数 writer の反復ストレス、Debug の `jassert`、承認済み参照モデルを使う。未実施の試験を PASS として報告しない。

### D3. tick リングとタイマー外走査

仕様は `timerCallback` の入口で 1 件記録する。EngineISR の走査は drain 経路（`AudioEngine.Threading.cpp` 327 など）や `AudioEngine.h` 6280 からも起きるため、タイマー外の走査は仕様 5.2 の非タイマー走査として `nonTimerWait` に落とす。tick の `domain` は EQ ドライバを呼んだかで決める。仕様と整合する。

### D4. RT 経路

`recordRequestRT` は仕様どおり計測対象外（`publishedTs = 0`、`t0Source = 2`）。現行も RT 経路は要求記録だけで、新規の確保・ロック・ファイル I/O を追加しない。

### D5. ブランチ

現在のブランチは `docs/isr-tail-20261124` で、中身は文書のみである。実装は別ブランチ（例 `impl/per-entry-20261125`）を切る。承認後に作成する。

## 7. 実装方針（Phase 1 の案）

### 7.1 構造

- 新規 `src/audioengine/RetirePerEntryRecorder.h` に、4 種類のリング、リング単位の制御、TLS、admission、reset、集計を置く。
- 既存の `RetireLatencyRecorder` は残す。50 ms 判定、`Snapshot`、`ISRHB` の出力は変えない。per-entry 系は別系統として併設する。
- 計測が無効なときは atomic 1 回のガードで全経路を素通りさせ、既存動作とコストを維持する。
- 出力は既存キーを変えず、per-entry の節を追加する。

### 7.2 変更対象ファイル（案）

| ファイル | 変更内容 | 種別 |
| --- | --- | --- |
| `src/audioengine/RetirePerEntryRecorder.h` | リング・TLS・admission・reset・集計 | 新規 |
| `src/audioengine/RetirePerEntryDump.cpp` | 導出と出力（非 RT） | 新規 |
| `src/DeferredDeletionQueue.h` | D1 の保存先、走査結果（`stopReason` / `headId`）の受け渡し | 拡張（制御フロー不変） |
| `src/audioengine/ISRRetireLatency.h` | `recordComplete` の引数追加（既定値あり）、寿命の変更 | 拡張 |
| `src/audioengine/AudioEngine.Timer.cpp` | tick 記録、走査前後の時刻、`currentEpoch` 読み | 追記 |
| `src/audioengine/AudioEngine.Threading.cpp` | 非タイマー走査の記録 | 追記 |
| `src/audioengine/ISRRetireRouter.cpp` | enqueue での `publishedTs` 記録 | 追記 |
| `src/core/EpochDomain.h` | publish 記録（無効時は atomic 1 回） | 追記 |
| `src/eqprocessor/EQProcessor.Core.cpp` | EQ の publish 記録 | 追記 |
| `src/audioengine/ISREvidenceExporter.cpp` / `.h` | per-entry 節の追加 | 拡張 |
| `CMakeLists.txt` | 新規テストターゲット | 追加 |

### 7.3 既存処理への影響

| 対象 | 影響 |
| --- | --- |
| 退役の時期・順序 | 変更しない（`reclaim` の分岐を増やさず、記録だけを足す） |
| RT 経路 | 追加なし（新規記録は非 RT のみ） |
| メモリ | entry 1.25 MiB、その他約 0.12 MiB。合計 1.5 MiB 未満を `static_assert` で固定 |
| 既存テスト | `Snapshot` のキーを変えないため互換。追加節のみ |
| lint | `ISRRetireLatency.h` は既に大きく、過去に `[LINT-AE-011]` の指摘対象になったため、新規コードは別ファイルに置く |

## 8. テスト計画（Phase 2）

| 層 | 内容 | 手段 |
| --- | --- | --- |
| 参照モデル | 承認済み `check_additivity.py` を**無改変**で実行し、rc と出力を保存 | `python check_additivity.py` |
| 単体 | リング独立、`slotFree` 再利用、世代不一致の破棄、closed 中の終了、reset と writer の競合、reset の延期、確保失敗、overflow、dump の整合 | 新規テストターゲット |
| 並行 | 複数 writer の同時実行、writer と reset、TLS 終了と reset、破棄後の TLS デストラクタ、有効化・無効化の反復 | 反復ストレス |
| 非干渉 | 計測の有効・無効で、退役の件数・順序、shutdown 時間、RT 負荷、確保・ロック・I/O の位置を比較 | 同一シナリオの 2 条件 |
| TSan | MSVC では実行不可（D2）。実施できないことを明記し、ASan と反復で代替 | `build-asan` |

## 9. 既存の計測・診断機構との競合

| 機構 | 現行 | 競合の可能性と扱い |
| --- | --- | --- |
| `RetireLatencyRecorder::snapshot()` の消費者 | `ISRHB.cpp` 243, 359 | HB トレースの `retireLatencyD1` / `retireLatencyClassified` を作る。`Snapshot` の既存フィールドと意味を変えず、追加のみにする |
| `DomainTagTests` | `retireLatencyClassified.domains` を検査 | 既存キーを変えないため互換。追加節は別キーにする |
| `ISREvidenceExporter` | 証跡 JSON の書き出し（`ISREvidenceExporterTests` が検査） | per-entry の節を追加する。既存キーの意味を変えない |
| `WorldLifetimeRecorder` | `AudioEngine.CtorDtor.cpp` 75 で同時に reset | 独立した singleton で、守備範囲は重ならない。per-entry の reset も同じ箇所に並べる |
| `CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS` | `reclaim` 内の `readMeta`（`DiagRetireMetaView`）と meta リング | meta のレイアウトと「CAS 前に複写する」契約を変えない。per-entry のフィールドを meta に足さない |
| 3 分類（`driverWait` / `ebrWait` / `execWait`） | `recordComplete` 内で計算済み | 計算と集計は不変。per-entry は別リングに書くため、`snapshot()` のコストを増やさない |
| `[DRAIN_DIAG]` などの診断文字列 | `ReleaseResources.cpp` と `AudioEngine.Threading.cpp` | 既存項目（`drainedResidual` など）を変えない。行を増やす場合も既存項目は据え置く |
| audioengine lint | `ISRRetireLatency.h` は大きく、過去に `[LINT-AE-011]` の指摘対象 | 新規コードは別ヘッダに置き、既存ヘッダの行を増やさない |

## 10. 関連する既存テスト

`build/` に登録されている 70 件のうち、今回の変更に直接関係するものを挙げる。

| テスト | 関係 | 今回の扱い |
| --- | --- | --- |
| `DeferredDeletionQueueReclaimTests` | `reclaim` と `firstScanTs` | シグネチャ拡張（既定引数）で互換を保つ |
| `DomainTagTests` | domain 別集計 | 既存キー不変。追加のみ |
| `ISRSemanticValidationTests` | AC1（drain 述語）と AC2（head identity） | 述語と identity の契約を変えない |
| `AudioEngineHarness` / `STG11EQRetireTests` | EQ ドメイン、Gate1、`flushPendingEpochAdvance` | EQ の publish 記録を追加しても既存検査は不変 |
| `AudioEngineHarness` / `V11EngineRetireProtectionTests` | A2 プローブ、publish と drain | 制御フローを変えないため影響なし |
| `ISREvidenceExporterTests` | 証跡の provenance | 追加節は既存検査の対象外 |
| `DeferredPublicationTestAccess` | テストからの `publishEpoch` | 経路を変えない |

## 11. ビルド・実行環境

- ビルドツリーは `build/`（既存）と `build-asan/`（ASan 用）。`build/` の `ctest -N` は 70 件。
- 過去の記録では Release の ctest が 57/57、Debug が 59/61 である。57 は 2026-11-14 時点の別コミットの記録で、現在のツリーは 70 件を登録する。登録数はコミットと構成に依存するため、Phase 2 では実行時の登録数を記録する。
- Debug の 2 件（`D8_2_B_2_Tests` のスタック不足、`TailLayerIntegrityTests` の CPU 予算）は構成固有で、今回の変更とは無関係である。
- コンパイラは MSVC 14.5x と icx。PATH に GNU Octave の mingw64 があると CMake が `ld.exe` を検出して構成に失敗するため、構成時に外す。
- 実行は `ConvoPeq.exe --cli-run --cli-exit-ms <ms>` を使う。`--verify-runtime-evidence-live` は本ブランチには未実装である。

## 12. 停止条件との照合

| 停止条件 | 状況 |
| --- | --- |
| 現行ソースと仕様の前提が一致しない | D1（`publishedTs` の保存先）が該当。仕様変更ではなく実装配置の決定で解消できる |
| RT 安全性を維持できない | 該当しない見込み（新規記録は非 RT のみ） |
| Recorder の寿命を保証できない | 意図的に解放しない確保で満たす（5.7） |
| reset / TLS の競合を解消できない | 仕様 2.6 の手順をそのまま実装する |
| 退役の時期・順序に影響する | 制御フローを変えない方針で回避 |
| 計測欠測や overflow が評価を妨げる | 容量は仕様の見積り（1 実行 836 件、偏り 806 件）で足りる |
| TSan で問題 | 実行できない（D2）。代替を明記する |
| 測定結果が criteria の前提を満たさない | Phase 3 の判断 |
| B-11 の未解決事項が残る | Phase 5 の判断（今回は触れない） |

## 13. Phase 1 の承認依頼

1. D1 の保存先を案 C（キューの並列配列）で進めてよいか。
2. 実装用のブランチ `impl/per-entry-20261125` を作成してよいか。
3. 7.2 の変更対象ファイル一覧で進めてよいか。

承認が得られるまで Phase 1 には着手しない。仕様ファイル（`spec.md`、`criteria.md`、`check_additivity.py`、`APPROVAL.md`）は変更しない。
