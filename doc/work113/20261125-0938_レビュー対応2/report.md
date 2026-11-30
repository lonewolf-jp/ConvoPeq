# Phase 1 レビュー対応（第 2 版）

- 作業日時: 2026-11-25 09:38
- 仕様基準: v6.6 承認版（`spec.md` `73847cc6…`、`criteria.md` `c47b0fc1…`、`check_additivity.py` `51d28465…`）
- ブランチ: `impl/per-entry-20261125`
- 前版: `doc/work113/20261125-0919_レビュー対応/report.md`

## 1. 対応した内容

### 1.1 reset の全体 50 ms 期限と一括再開

**指摘**: `waitIdle(50'000)` を 4 リングで順に呼ぶため、最大で約 200 ms 待ち得る。再開もリングごとに `open()` していたため、全体の境界になっていなかった。

**修正**:

- `recordingClosed` を**記録全体で 1 つの atomic** にした（spec 2.6 の `recordingClosed`）。リング側の `closed` は削除した。
- 待機は**全リングで共有する 1 つの絶対期限**（`clockNowNs() + 50 ms`）に変えた。`waitIdleUntil(deadline)` を 4 リングに適用し、短絡しない。
- 再開は `enabled_ = true` の後に `recordingClosed_ = false` を 1 回だけ書く。**リングごとの open は行わない。**
- 失敗時は世代を進めず、`recordingClosed_` は true のまま（全リング closed）。

**検証**: 4 リングすべてを塞いだ状態で `enableAndReset()` を呼び、**経過時間が 30 ms 以上 150 ms 未満**であることを確認（全体で 1 つの 50 ms 期限に収まっている）。失敗時に全リング closed・世代不変であることも継続して確認している。

### 1.2 sample の記録条件と domain

**指摘**: queue に head があるときしか sample を記録していない。`reclaim()` の `domain` 引数を使っておらず、head entry の domain を記録していた。

**修正**:

- sample の記録を走査ループの外（`reclaim` の入口）へ移し、**queue が空でも呼出しごとに 1 件**記録する。
- `sample.domain` は**引数の `RetireDomainId` を写像**して使う（head の domain ではない）。
- head の有無・epoch はスナップショットで取り、`headPresent` / `headEpoch` に入れる。`headId` はキューが requestId を持たないため「不明」を表す `0xFFFFFFFFFFFFFFFF`。

**検証**: `EpochDomain` の空キューに対して `tryReclaim()` を 5 回呼び、sample の総書き込みが 5 増えることを確認した。

### 1.3 `safeObservationLag` の算出

**指摘**: 偽の観測の最大時刻を使っており、最初の真より後の偽まで候補に入れていた。publish の偽観測も扱っていなかった。

**修正**: sample と publish（`minReaderEpochAfter`）と初回評価を**時刻順に統合**し、**最初に真を観測した時刻**を `safeTs`、その**直前にある最後の偽観測**を `lastFalse` として `safeObservationLag = safeTs - lastFalse` を求める。真の後の偽は候補に入れない。逆転（真の後で偽）があっても `safeTs` は動かさない。

**検証**: 合成データで、偽（1.1 ms）→ publish の真（1.15 ms）→ 偽（1.3 ms）を与え、`ebrWait = 150 µs`、`safeObservationLag = 50 µs`、`ebrPublishWait = 150 µs`、`observationSparse = false` を確認した。テストに逆転ケースを含めている。

### 1.4 sample リング別の統計

**指摘**: 合計の `dropped` だけでは、どのリングに書き込みが集中しているか分からない。

**修正**: summary に `sampleRings`（リングごとの `totalWrites` / `retained` / `dropped`）と、`sampleWritesTotal` / `sampleRetained` を追加した。`dropped.samples` は**リングごとの `totalWrites - retained` の合計**として計算する（総書き込み数ではない）。

**実測（12 秒）**: 総書き込み 82,756、保持 81、破棄 82,675。内訳は ring 1 が 82,739、ring 0 が 6、ring 2 が 11、ring 3〜7 が 0 で、**1 本に集中する**。これは「合計容量を増やしても 1 本の集中は解消しない」という指摘のとおりである。

### 1.5 dump 位置（承認済み）と失敗経路

`AudioEngine.CtorDtor.cpp` の追加変更は承認いただいた。通常経路では最終 `drainAll()` の後に 1 回書く。

**失敗経路の扱い**: quiescence 判定が失敗して `holdRetireQueuesForShutdownNonRt()` に入る経路では `drainAll()` が呼ばれない。それでもデストラクタ末尾で dump する。したがって、この経路の dump は「強制排水の前の状態」であり、**`drainAll` で消える entry を含まない**。summary の `entries` と `path` 内訳を読むときに、この差を考慮する必要がある。

### 1.6 数値の再生成

報告書の数値は、同一ビルドでの 12 秒実行から作った。run 間のばらつきがあるため、主要指標は 3 回の範囲で示す。

## 2. 検証

| 検証 | 結果 |
| --- | --- |
| Release ビルド（`ConvoPeq`、`AudioEngineHarness`） | 成功 |
| `ctest -C Release` | **72/72 PASS**（176.8 秒） |
| `RetirePerEntryRecorderTests` | reset の全体期限・再開・EBR 合成を含めて PASS |
| `RetirePerEntryPublishEpochTests` | PASS（15 回連続の安定性は前版で確認） |
| 参照モデル `check_additivity.py`（無改変） | rc 0 |
| 非干渉（12 秒・有効 / 無効） | 14.27〜14.32 秒 / 13.91 秒 |

## 3. 最終実行の数値

12 秒・通常モード・`CONVOPEQ_RETIRE_RING=1`。EQ の 50 ms 超は 3 回とも 40/60（66.7%）で一致した。最大値は run 間で 760〜886 ms にばらつく。

| 指標 | EQ | EngineISR |
| --- | --- | --- |
| entry 件数（全体） | 123 | 10 |
| `path=queue` の件数 | 60 | 8 |
| 50 ms 超（queue） | 40（66.7%） | 0 |
| 100 ms 超（queue） | 40（66.7%） | 0 |
| latency 最大（queue） | 760〜886 ms | 38.3〜41.0 ms |
| `driverWait` p95 | 760〜886 ms | 34.9〜38.8 ms |
| `ebrWait` 最大 | 7.7〜8.7 µs | 0 |
| `ebrPublishWait` 最大 | 0 | 0 |

共通の診断値（代表 run）: `publishedTs` 68 / `requestOnly` 65、`publishedOrderErrors` 0、`writerOverflow` 0、`resetDeferred` 0、`skippedAtDump` 0、`safeAtDestroyOnly` 3、`safeWithoutPublish` 3、`observationSparse` 0、`safeObservationLag` 未算出（保持された偽観測が無い）、`sampleWritesTotal` 82,756、`sampleRetained` 81、`dropped.samples` 82,675。

## 4. 残る課題（未達・要判断）

1. **sample 容量**: 間引きは不採用の指示どおり、呼出しごとに記録している。実測は 80,728〜119,708 件/12 秒で、**1 本のリングに集中**する。容量の具体値はリング別分布を見て決める段階であり、本版では変更していない（**仕様変更は未実施**）。
2. **`safeObservationLag`**: 上記の容量不足のため、12 秒実行では偽観測が残らず未算出。0 を「ずれ無し」と読まない。
3. **tick の走査詳細**: `tryReclaim` が結果を返さないため未取得。`tickSplitAvailable=false` を維持。
4. **`scanThread`** の Coordinator / ReleaseResources / Destructor: `Unknown` のまま。
5. **publish の `source` / `headIdAtPublish`**: Unknown / 不明のまま。
6. **TSan**: MSVC で未実施。残余リスクは未解消。ASan や反復ストレスを TSan 相当とは扱わない。
7. **診断 ON 構成**: 単体 TU のコンパイルのみ。フルビルドは未実施。

## 5. 仕様書の扱い

v6.6 の承認済みファイル（`spec.md`、`criteria.md`、`check_additivity.py`、`APPROVAL.md`）は変更していない。今回の修正は実装が仕様に合わせる方向であり、仕様の記述変更は不要である。sample 容量の具体値だけが仕様変更の候補であり、リング別分布を確認したうえで別途提案する。

## 6. 変更ファイル（前版からの差分を含む）

| ファイル | 変更 |
| --- | --- |
| `src/audioengine/RetirePerEntryRecorder.h` | 全体 `recordingClosed`、共有期限の待機、一括再開、sample リング統計、テスト継ぎ目 |
| `src/audioengine/RetirePerEntryDump.cpp` | 観測の時系列統合、lag、sample リング別統計 |
| `src/DeferredDeletionQueue.h` | 呼出しごとの sample（空 queue を含む）、domain 引数の反映、head スナップショット |
| `src/tests/RetirePerEntryRecorderTests.cpp` | EBR 合成・逆転、全体期限、再開 |
| `src/tests/RetirePerEntryPublishEpochTests.cpp` | 空 queue の sample、publish 契約 |
| `src/core/EpochDomain.h` | publish 記録（戻り値契約維持）、reclaim への domain |
| `src/audioengine/ISRRetireLatency.h` | `recordComplete` 引数、per-entry 転送、寿命 |
| `src/eqprocessor/EQProcessor.Core.cpp` | publish 理由 |
| `src/audioengine/AudioEngine.Timer.cpp` | tick 記録 |
| `src/audioengine/AudioEngine.Threading.cpp` | 走査スレッド設定 |
| `src/audioengine/AudioEngine.CtorDtor.cpp` | 最終 drain 後の dump（承認済み） |
| `CMakeLists.txt` | テスト 2 件 |
