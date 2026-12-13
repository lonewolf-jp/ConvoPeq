# Timer idle publish 残余 UAF 対策 追加調査・修正報告（Issue #313 / PR #314）

- 作業日時: 2026-12-13
- 作業場所: `C:\VSC_Project\integ\ConvoPeq-timer-uaf`
- 作業ブランチ: `fix/timer-idle-basis`
- 開始 HEAD: `26d55b6a51cb4d7f707ecab7d476ab126a782689`（working tree clean）
- 終了 HEAD: `26d55b6a`（本作業の変更は未コミット）
- 正本 worktree、Issue #313、commit / push / merge は変更していない。
- 本報告は Owner 指示（Deferred retry liveness の調査・修正・回帰テスト）に対するもの。

## 0. 結論

Deferred retry の liveness リスクは実在した。原因は、idle publish の enqueue 受理時に
`dspCrossfadeIdlePublishBaseline_.idlePublishSequence` と
`idlePublishForDeferredAtWorldSequence_` を設定し、Executor の非同期 Reject と Receipt の後も
その値を残していたことである。同じ World に対する再 publish が両方の条件で抑止され、
fading が未解決のまま Deferred 処理が後続イベント待ちになり得た。

修正は、Receipt の watermark が idle publish の sequence に到達した後（Pin 解放と同じ
`drainCompletedNonRt` 経路）にだけ baseline を解放する `noteIdlePublishAttemptCompleted()`
を追加した。enqueue 受理と commit 成立を同一視せず、Receipt 前に sequence を消さない。

test hooks ビルドの E2E で次を確認した。

- `staleIdleBasis` 単独 Reject（`basisReject=1`、`currentReject=0`）
- Receipt 駆動の Pin 解放（`releasedByReceipt=2`、手動 cleanup なし、`enqueueFail=0`）
- Reject 後の Deferred retry 回復（次の rebuild 要求で idle publish が commit し、
  fading 解消、`pendingRetire=0`、`retiredByTimer>=1`）
- 修正を一時的に無効化する negative control では E2E が失敗し、修正の必要性を確認した。

未証明は §4 に分離する。物理 reclaim、全 interleavings、inline 経路の liveness は
PROVED ではない。M1 は本修正の対象外である。

## A. 原因分析

### A.1 確認した構造

`AudioEngine::publishIdleWorldForDeferredNonRt()` は次で早期 return する。

```cpp
if (dspCrossfadeIdlePublishBaseline_.active
    && dspCrossfadeIdlePublishBaseline_.idlePublishSequence != 0)
    return dspCrossfadeIdlePublishBaseline_.idlePublishSequence;

if (idlePublishForDeferredAtWorldSequence_ != 0
    && idlePublishForDeferredAtWorldSequence_
        == static_cast<std::uint64_t>(view.publicationSequenceId))
    return 0;
```

enqueue が受理されると、`idlePublishSequence = seq` と
`idlePublishForDeferredAtWorldSequence_ = view.publicationSequenceId` を設定する。

`maybeWakeDeferredAfterIdleWorldNonRt()` は fading 未解決時に次で再 publish する。

```cpp
if (hasDeferred && dspCrossfadeIdlePublishBaseline_.idlePublishSequence == 0)
    (void) publishIdleWorldForDeferredNonRt(sampleTimerWorldViewNonRt());
```

### A.2 停止し得る状態遷移

1. Crossfade 完了時点で Deferred rebuild が存在する。
2. Timer が idle World を enqueue し、sequence を baseline に記録する。
3. Executor 処理前に別の publication が commit される。
4. idle World が `staleIdleBasis` guard で Reject される。
5. Receipt が届き、Pin は解放される。
6. 別の publication では fading reference が解消されない。
7. Timer 側は `idlePublishSequence != 0` のため再 publish しない。
8. Deferred request が後続イベントに依存したまま残る。

修正前は、Receipt が届いても baseline と World sequence の印が残るため、7 の抑止が
解除されなかった。Deferred request が stale discard された場合は request 自体は消えるが、
fading World と保留 retire は次の rebuild まで残る。どちらも「Reject 後に同じ World へ
再試行できる」状態ではなかった。

### A.3 非同期 Reject と Receipt の関係

- Executor の `staleIdleBasis` 分岐は publish を実行せず、
  `onPublishCommitFailed(seq, cause=CommitRejected)` を呼ぶ。
- `onPublishProcessed(seq)` が Receipt を 1 回送る。commit 成功と Reject の両方で送られる。
- Timer の `waitForPublishReceipt(seq, 0)` は watermark の到達だけを見る。
  commit 成功 / Reject を区別しない。
- 修正前の `pendingPublishPins_.drainCompletedNonRt` は Receipt で Pin を解放するだけで、
  baseline を更新しなかった。
- したがって「enqueue 受理」と「commit 成立」を区別しないまま、sequence の記録だけが
  残る構造だった。

## B. 修正内容

### B.1 変更ファイル

- `src/audioengine/AudioEngine.Timer.cpp`
- `src/audioengine/AudioEngine.h`
- `src/audioengine/RuntimePublishExecutor.h`
- `src/tests/AudioEngineHarness/Phase5Gate3CrossfadeTests.cpp`
- `src/tests/AudioEngineHarness/DeferredPublicationTestAccess.h`
- `doc/work113/20261213-1045_TimerUAF/report.md`（本報告）

### B.2 Deferred retry の終端処理

`AudioEngine::noteIdlePublishAttemptCompleted(seq)` を追加した。

```cpp
if (dspCrossfadeIdlePublishBaseline_.active
    && dspCrossfadeIdlePublishBaseline_.idlePublishSequence == seq)
{
    dspCrossfadeIdlePublishBaseline_.idlePublishSequence = 0;
    idlePublishForDeferredAtWorldSequence_ = 0;
    ++idlePublishAttemptCompletedCount_;
}
```

呼び出しは `driveDspCrossfadeTickForTestNonRt()` と `timerCallback()` の
`pendingPublishPins_.drainCompletedNonRt` の中で、`waitForPublishReceipt(seq, 0)` が
true を返した後だけ行う。Receipt 前に sequence を消さないため、二重 enqueue と
Pin の二重管理は発生しない。

状態遷移の修正前後:

| 状態 | 修正前 | 修正後 |
|---|---|---|
| enqueue 受理 | seq を baseline に記録 | 同じ |
| Executor 処理中 | Pin 保持 | 同じ |
| commit 成功 | Receipt → Pin 解放、baseline は残る | Receipt → Pin 解放、baseline 解放 |
| Reject 確定 | Receipt → Pin 解放、baseline は残る | Receipt → Pin 解放、baseline 解放 |
| Receipt 未到達 | seq は残る | seq は残る（変更なし） |
| 再試行 | baseline / World sequence で抑止 | 次の tick で再試行可能 |

`pendingDspCompletionRetire_.requiredSequence` は Reject された seq のまま残るが、
再試行で発行される seq はそれより大きい。fading が World から消えた後、
`world->publication.sequenceId >= requiredSequence` と非参照の条件が成立し、retire は進む。

### B.3 既存の basis 安全策の維持

次の修正は維持している。

1. `idleBasisSequence` を `RuntimeReaderContext` 構築より前に取得する。
2. `buildRuntimePublishWorld()` 成功後に `previousSequenceId` をその basis で上書きする。
3. idle publish は `idleMirror=true` を第 5 引数で渡す。
4. identity check、Pin 取得、Pending Pin registry、cleanup 順序は変更しない。

今回の liveness 修正は、この basis 管理を弱めるものではない。

### B.4 test-only の追加

`CONVOPEQ_ENABLE_TEST_HOOKS=ON` の検証ビルドだけで次を有効にする。

- `setIdlePublishBeforeBuildHookForTest()`: helper path の Pin 取得後・build 直前に
  同期 hook を呼ぶ。E2E が実 Timer 経路の内部に競合 commit を注入するために使う。
- `staleIdleBasisRejectCount_` / `idleCurrentMismatchRejectCount_`:
  `RuntimePublishExecutor` の Reject 理由をテストから識別する。production の分岐は変えない。
- `idlePublishAttemptCompletedCount_`: baseline 解放の観測カウンタ。

## C. テスト結果

### C.1 test hooks ビルド

構成:

```powershell
cmake -S . -B build-testhooks -G "Ninja Multi-Config" `
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl `
  -DCONVOPEQ_PGO_INSTRUMENT=OFF -DCONVOPEQ_PGO_USE=OFF `
  -DCONVOPEQ_ENABLE_TEST_HOOKS=ON
```

結果:

- 既定 `AudioEngineHarness`: exit 0。
  - `[PASS] P13: Timer idle publish basis ordering (helper + inline)`
  - `[PASS] P13: stale idle world rejected (current mismatch), next publish recovered`
  - `[PASS] P13: deferred retry recovered after staleIdleBasis reject (receipt pins=2, basisReject=1)`
  - `Phase5Gate3CrossfadeTests: PASS (P1/P2/P3/P4/P13)`
  - `AudioEngineHarness: all publish pipeline tests PASS`
- `CONVOPEQ_PHASE5_IRFIXR_ONLY=1`: exit 0。
  - `Phase5IRFixRTests: PASS (P5/P6/P7/P8/P9/P10/P11/P12/P13/P0)`
- `C09S7ProducerContractTests`: 231 checks / 0 failure。
- 証跡: `evidence/20261213_liveness_build_hooks_on.log`、
  `evidence/20261213_liveness_e2e_hooks_on.log`。

### C.2 通常ビルド（test hooks off）

- 既定 `AudioEngineHarness`: exit 0。
  - P13 basis ordering / current-mismatch は PASS。
  - `[SKIP] P13: deferred retry after reject (test hooks off)`。
  - `AudioEngineHarness: all publish pipeline tests PASS`。
- `C09S7ProducerContractTests`: 231 checks / 0 failure。
- 証跡: `evidence/20261213_liveness_harness_hooks_off.log`。

### C.3 negative control

`noteIdlePublishAttemptCompleted()` の本体を一時的に `return;` にして同じ E2E を実行した。

- 結果: FAIL（exit 1）。
- 観測: `rejected=0 recovered=0 retired=0 completed=0 fading=356 pendingRetire=1`。
- 意味: baseline reset が無いと、最初の Reject 後に再試行が成立しない。E2E は
  この退行を検出する。実行後に修正を戻し、再ビルド・再実行で PASS を確認した。
- 証跡: `evidence/20261213_liveness_negative_control.log`（FAIL）、
  `evidence/20261213_liveness_e2e_restored.log`（PASS）。

### C.4 E2E の検証条件

| 項目 | 結果 |
|---|---|
| `staleIdleBasis` 単独 Reject | `basisReject=1`、`currentReject=0` |
| Pin の Receipt 駆動解放 | `releasedByReceipt=2`、`removedByEnqueueFailure=0` |
| baseline 終端 | `idlePublishAttemptCompleted>=1` |
| 再試行 | `idlePublishOnCompletion>=2` |
| fading 解消 | 最終 World の `fadingRuntimeUuid=0` |
| 保留 retire | `pendingRetire=0`、`retiredByTimer>=1` |
| 後続 publish | 成功（E2E 内で確認） |

実 Timer 経路・RuntimeBuilder・PublishExecutor・Receipt・Pending Pin registry を通す。
テスト側で Pin を手動挿入・手動解放する fallback は削除した。既存 P13 の
current-mismatch テストは Pin 解放を主張せず、guard の確認だけに限定した。

### C.5 品質ゲート

- `check-audioengine-lint.ps1`: PASS（LINT-AE-001/002/003/005/006/007/008/009/010/011/012/013/014）
- `isr-verify-c1-c15-minimal.ps1`: PASS（manual checks pending=0）
- `check-src-atomic-dotcall.ps1`: PASS（336 files scanned）
- `git diff --check`: PASS
- 証跡: `evidence/20261213_liveness_gate_lint.log`、
  `evidence/20261213_liveness_gate_c1c15.log`、
  `evidence/20261213_liveness_gate_c1c15_report.json`、
  `evidence/20261213_liveness_gate_dotcall.log`、
  `evidence/20261213_liveness_gate_diffcheck.log`。

### C.6 検証していない条件

- Pin 解放後の DSP 物理 free 回数（`destroyDSPCoreNode` の実 free）は強制観測していない。
- Timer の inline 経路への commit 注入 E2E は行っていない。liveness の対象は helper 経路で、
  inline は basis 順序の source contract のみ。
- 全 interleavings の安全性は有限テストでは証明できない。
- 新しい未コミット変更に対する ASan / TSan / GitHub Actions は未実行。
  ブランチ `26d55b6a` の CI は success 済みだが、本作業の差分はその後に追加されている。

## D. 証拠の分類

| 項目 | 判定 | 根拠 |
|---|---|---|
| Deferred retry が停止し得る構造 | **PROVED** | source path + negative control（reset 無効で E2E FAIL） |
| Receipt 後の baseline 解放 | **PROVED** | E2E: completed>=1、receipt pins=2 |
| `staleIdleBasis` 単独 Reject | **PROVED** | E2E: basisReject=1、currentReject=0 |
| Receipt 駆動の Pin 解放 | **PROVED** | E2E: releasedByReceipt=2、手動 cleanup なし |
| Reject 後の Deferred retry 回復 | **PROVED** | E2E: 新しい rebuild 要求で idle publish が commit、fading 0 |
| 回復後の保留 retire 完了 | **PROVED** | E2E: pendingRetire=0、retiredByTimer>=1 |
| current mismatch guard | **PROVED** | 既存 P13（test hooks build） |
| 既存 basis 安全策の維持 | **PROVED** | P13 source contract（helper + inline） |
| 物理 DSP reclaim（free） | **NOT PROVED** | 強制観測していない |
| baseline 非active/上書き後の旧 Receipt | **NOT PROVED** | 到達性未確認（§H.1） |
| 持続的 Reject 下の再試行 churn | **NOT PROVED** | 頻度未測定（§H.2） |
| Timer inline 経路の liveness | **NOT PROVED** | liveness は helper 経路。inline は basis 順序のみ |
| 全 interleavings の安全性 | **NOT PROVED** | 有限テスト |
| M1 性能契約 | **NOT APPLICABLE** | 本修正の対象外。条件変更なし |

## E. 残課題

- Timer inline 経路への commit 注入 E2E（必要なら別途）。
- Pin 解放後の物理 reclaim を強制し、free 回数と World 非参照を同時に観測するテスト。
- 全 interleavings の安全性。有限テストの外側は未証明。
- 本差分の ASan / TSan / CI。特に test hooks ビルドは CI の既定構成ではない。
- Deferred request が stale discard された場合の fading World は、次の rebuild まで残る。
  これは liveness の停止ではなく明確な終端だが、fading の解消を保証するものではない。
- M1 性能契約は未認定のまま。閾値・標本数・warmup・判定条件は変更していない。

## F. Git 状態

- 初回修正ラウンド開始: branch `fix/timer-idle-basis`、HEAD `26d55b6a`、working tree clean。
- liveness ラウンド開始: branch `fix/timer-idle-basis`、HEAD `26d55b6a`、
  未コミット 6 ファイル（+544 / -179）。
- liveness ラウンド終了: branch `fix/timer-idle-basis`、HEAD `26d55b6a`、未コミット変更あり。
  終了時の diffstat は 6 ファイル +674 / -179。コード 5 ファイルはラウンド開始時と同一で、
  report の追記分が増えている。
- 変更ファイル:
  - `src/audioengine/AudioEngine.Timer.cpp`
  - `src/audioengine/AudioEngine.h`
  - `src/audioengine/RuntimePublishExecutor.h`
  - `src/tests/AudioEngineHarness/Phase5Gate3CrossfadeTests.cpp`
  - `src/tests/AudioEngineHarness/DeferredPublicationTestAccess.h`
  - `doc/work113/20261213-1045_TimerUAF/report.md`
- commit / push / merge / Issue 変更は行っていない。正本 worktree は変更していない。
- negative control 用の一時変更は削除済み。`NEGATIVE CONTROL` マーカーは 0 件。

## G. 実行証跡（2026-12-13 liveness ラウンド）

`doc/work113/20261213-1045_TimerUAF/evidence/` に今回のログを保存した。
既存の初回修正ラウンドのログとはファイル名で区別している。

今回追加（11 ファイル）:

| ファイル | 内容 | 結果 |
|---|---|---|
| `20261213_liveness_build_hooks_on.log` | hooks ON の configure / JuceHeader / build | PASS |
| `20261213_liveness_e2e_hooks_on.log` | hooks ON の E2E 実行 | PASS（P13 retry） |
| `20261213_liveness_harness_hooks_off.log` | hooks OFF の通常 Harness | PASS（E2E SKIP） |
| `20261213_liveness_negative_control.log` | baseline reset 無効化 | FAIL（期待どおり） |
| `20261213_liveness_e2e_restored.log` | 修正復元後の E2E | PASS |
| `20261213_liveness_gate_lint.log` | audioengine lint | PASS |
| `20261213_liveness_gate_c1c15.log` | C1-C15 minimal | PASS |
| `20261213_liveness_gate_c1c15_report.json` | C1-C15 の生成レポート | PASS |
| `20261213_liveness_gate_dotcall.log` | atomic dot-call（336 files） | PASS |
| `20261213_liveness_gate_diffcheck.log` | `git diff --check` | PASS |
| `20261213_liveness_metadata.txt` | ラウンドのメタデータ | — |

初回修正ラウンドから残るファイル（5 ファイル）:
`build.log`、`harness_default.log`、`harness_irfixr.log`、`precommit_state.txt`、
`producer_contract.log`。これらは今回の実行結果としては流用していない。

`SHA256SUMS.txt` は evidence 配下の 16 ファイル（`SHA256SUMS.txt` 自身を除く）で
再生成し、全エントリのハッシュ一致を確認した（`verify_bad=0`）。

## H. 残余リスク（今回解消済みと扱わない）

### H.1 baseline 非active化／上書き後の旧 Receipt

`noteIdlePublishAttemptCompleted(seq)` は `baseline.active` と
`baseline.idlePublishSequence == seq` を条件とする。baseline が既に非active化または
上書きされていた場合、旧 Receipt は `idlePublishForDeferredAtWorldSequence_` を
クリアしない。現時点では同一 World sequence の再要求が実際に抑止される到達可能な
状態遷移は確認できていない。

ソース上の整理:

- `baseline.active = false` は `maybeWakeDeferredAfterIdleWorldNonRt()` の
  `fadingResolved` 分岐だけ。`fadingResolved` は
  `world->publication.sequenceId > baseline.fadingWorldSequence` を要求する。
- baseline の上書きは `finalizeDspCrossfadeCompletionNonRt()` の新しい crossfade 完了。
  これは通常、新しい publication を伴う。
- `idlePublishForDeferredAtWorldSequence_` は「同じ published World sequence への
  二重 enqueue」だけを抑止する。上記の経路では view の sequence が進むため、
  旧値と一致せず抑止しない、という整理になる。

ただし、これは動的到達性の証明ではない。**NOT PROVED** として残す。
無条件クリアや推測の追加変更は行っていない。将来、到達可能と判明した場合の最小案は、
attempt の view sequence を Pin registry の entry または attempt record に保持し、
Receipt 時に baseline の active/seq と独立して
`idlePublishForDeferredAtWorldSequence_` を一致時だけクリアする案である。
その場合は「baseline overwrite → 旧 Receipt」の回帰テストを追加する。

### H.2 持続的 Reject 下の再試行 churn

Receipt 後に baseline が解放されるため、持続的に Reject される状況では Timer tick ごとに
再 enqueue が試行され得る。再試行頻度、World build の発生頻度、CPU 影響は未測定である。
無限リトライが発生すると断定しない。backoff や頻度制限は今回の差分に追加していない。

評価方法の提案:

- test-only hook で毎 attempt の直前に stale basis を作る持続 Reject シナリオを 10 秒実行する。
- `idlePublishOnCompletionCount_`、`staleIdleBasisRejectCount_`、
  `idlePublishAttemptCompletedCount_`、Timer tick 数、World build 数、CPU 時間を記録する。
- 判定基準: attempt 数が tick 数に比例し、Deferred の前進が無い場合は backoff を検討する。
  attempt が Receipt 完了で律速され、後続要求で回復する場合は現状維持とする。
- 今回は測定を実施していない。**NOT PROVED**。

### H.3 その他の未証明項目

- Timer inline 経路の liveness。
- Pin 解放後の物理 DSP reclaim（free）。
- 全 interleavings の安全性。
- stale discard 後の fading World の残留。
- M1 性能契約の認定。

## I. test hooks 専用 CI の提案（今回は workflow 変更なし）

現行 CI の既定構成は `CONVOPEQ_ENABLE_TEST_HOOKS=OFF` であり、今回の
`checkP13DeferredRetryAfterReject` は `[SKIP]` になる。実際に
`20261213_liveness_harness_hooks_off.log` で SKIP を確認している。

提案:

- Windows MSVC の専用 Harness job を追加する。
- `CONVOPEQ_ENABLE_TEST_HOOKS=ON` で `AudioEngineHarness` をビルドする。
- 既定スイートを実行し、`[PASS] P13: deferred retry recovered after
  staleIdleBasis reject` の行を明示的に検査する（exit code だけでは SKIP と区別できない）。
- hooks OFF の通常ビルド・テストは併存させ、置き換えない。
- ログ、終了コード、P13 の grep 結果を artifact に保存する。
- 想定コスト: フルビルド 15〜20 分、Harness 約 3 分、ログ約 40 KB。
  既存の Windows MSVC / Sanitizer job と並列実行可能で、新しい runner は不要。
- CI への追加は Owner の別途承認後とする。

## J. Issue #313 のクローズ条件案（今回は Issue を変更しない）

Issue #313 のクローズ条件は今回変更しない。PR #314 に liveness 修正が取り込まれた
場合の整理案だけを提示する。

| 作業ストリーム | 現状 | クローズ条件案 |
|---|---|---|
| Timer residual UAF の修正・検証 | PR #314 の basis / `idleMirror` / P13 で PROVED | PR #314 が main に merge され、CI が green |
| Deferred retry liveness の修正・検証 | 今回の E2E と negative control で PROVED | 6 ファイルが commit / push され、新 HEAD の CI と E2E artifact が green |
| Timer inline 経路の liveness | NOT PROVED | 別 Issue / 別 PR で扱うか、明示的に out of scope とする |
| 物理 DSP reclaim の強制観測 | NOT PROVED | 別 Issue / 別 PR で扱うか、明示的に out of scope とする |

提案する #313 のクローズ条件は、上の 1 と 2 が main で green になり、3 と 4 が
別 Issue に分離されるか Owner が out of scope と明示すること。今回はクローズも
更新も行わない。Issue #309 の M1 未認定は独立した別ゲートとして維持する。
