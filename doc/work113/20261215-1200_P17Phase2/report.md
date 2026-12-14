# Issue #313 / #317 Phase 2 実装・検証報告

- 作業日時: 2026-12-15
- 作業場所: `C:\VSC_Project\integ\ConvoPeq-issue317`
- 作業ブランチ: `test/issue317-inline-reclaim`
- 起点 HEAD: `80c55e6765125dcbb296b2c93de315f8927d0bc5`（GitHub main）
- 終了状態: 本報告更新時点では変更 6 ファイルと報告書 1 ファイル。commit は検証完了後に実施する。
- 正本 worktree `C:\VSC_Project\integ\ConvoPeq`（`integ/main-20261210` / `7171da21`）は変更していない。

## 0. 結論

#317-A の GlobalSnapshot fade inline 経路を、実際の `createSnapshotFromCurrentState()` →
`m_coordinator.startFade()` → Audio Thread `advanceFade()` → `timerCallback` の
`tryCompleteFade()` ブロックで駆動した。path=2 の hook は pin 成功後・World build 直前に
1 回だけ到達し、helper 経路（path=1）は発火しなかった。競合 commit を注入した陽性では
`staleIdleBasis` Reject と Receipt による Pin 解放を、無注入の陰性では Reject なしの
commit と Pin 解放を確認した。陽性ではさらに、Reject と Pin 解放の後に 2 回目の
GlobalSnapshot fade を実行し、注入 commit とは別の後続 publish で公開 World の
`publication.sequenceId` がさらに前進することを確認した。

#317-B は Reader 保護、null-current 置換 + 明示 retire、Reader 解放後の grace、
Pin 残留による Deferred、Receipt 後の Pin 解放と最終 free を段階的に確認した。
物理 free は `aligned_free` 復帰後の `freeCompleted` と照合 ID で観測し、
`retiredByTimer` / `noteReleaseImminent` / `~DSPCore` からは主張していない。

検証補完では Release hooks ON を 3 回、RelWithDebInfo ASan hooks ON を 3 回、
Release hooks OFF を 1 回、Release 全体 CTest を 1 回実行した。P17-A / P17-B は
Release 3 回と ASan 3 回の全 6 回で PASS した。RelWithDebInfo ASan の 1 回目は
終了コード 1 で、P17 は全項目 PASS、AddressSanitizer 報告なしだったが、既存 P13
`deferred retry after reject` の最終 Pin 残 1 で FAIL になった。2 回目・3 回目は
exit 0 で全テスト PASS。Release 全体 CTest は登録 94 件、94/94 PASS、exit 0 だった。

## 1. 変更内容

### 1.1 製品側（test hook 以外の挙動変更なし）

- `src/audioengine/AudioEngine.Timer.cpp`
  - `timerCallback` の GlobalSnapshot fade 完了ブロック内、pin 成功後・`worldBuilder` 直前へ
    `CONVOPEQ_ENABLE_TEST_HOOKS` 専用 hook を追加。path=2 が inline 経路。
  - helper 経路の hook は path=1 のままで、変更していない。
- `src/audioengine/AudioEngine.h`
  - hook の path 引数（1 = helper / 2 = inline）をコメントへ明記。
  - `CONVOPEQ_ENABLE_TEST_HOOKS` 時だけ有効なテスト専用 friend
    `P17InlineTestAccess` を追加。実 startFade 経路でテストを駆動するためのアクセスであり、
    production では宣言もメンバも生成されない。
- `src/core/DrainTestObservation.h`
  - mutex で target ポインタと targetId の対応・計数更新を直列化。
  - `noteReleaseImminent(p)` が一致した target の ID を返し、`target` を先に外す。
  - `aligned_free` 復帰後の `noteFreeCompleted(id)` は一致 ID のときだけ完了を記録。
  - 解放後のポインタを識別子として保存しない。
- `src/audioengine/AudioEngine.Threading.cpp`
  - `noteReleaseImminent` の戻り ID を保持し、`aligned_free` 復帰後に
    `noteFreeCompleted(id)` を呼ぶ。`currentTargetId()` の再読は行わない。

### 1.2 テスト側

- `src/tests/AudioEngineHarness/Phase5Gate3CrossfadeTests.cpp`
  - P17-A 陽性/陰性。GlobalSnapshot fade を開始し、inline hook（path=2）で競合 commit を注入する。
    陽性は `staleIdleBasis` のみ、陰性は Reject なしを確認する。
  - 陽性は Reject + Receipt Pin 解放後に 2 回目の `startGlobalSnapshotFade` を実行し、
    `observePublishedWorld()->publication.sequenceId` が Reject 後の `seqAfter` よりさらに
    前進し、Pin 残 0 であることを確認する（§3.1 の追加確認）。
  - 競合 rebuild による旧 current 退役を避けるため、world current / active handle の安定と
    pending retire 0 を待ってから fade を開始する。
  - hook 時点の current と active handle を注入に使う（ASan 検出の UAF 対策）。
- `src/tests/AudioEngineHarness/V11EngineRetireProtectionTests.cpp`
  - P17-B Stage 0/1/2/3 と陰性 2 件。
  - 初期 rebuild の安定待ちを追加し、Reader 保護・制度開始点を決定論化。
  - Deferred 記録は destroy 経路の pin drain 待ち（50 ms）後に確定するため、
    固定上限 3 秒で観測を待つ。待ち時間は結果に合わせて変更しない。

## 2. 検証

### 2.1 P17-A Reject 後の後続 fade publish 回復

陽性に、Receipt Pin 解放後の 2 回目 GlobalSnapshot fade と、後続 publish の
`publication.sequenceId` 前進確認を追加した。既存の陽性・陰性判定、Pin 解放確認、
タイムアウトは弱めていない。

Release hooks ON 3 回の陽性出力（すべて PASS）:

- 1 回目: `staleDelta=1 mismatchDelta=0 releasedByReceipt=1 pins=0 recoverySeqDelta=2 recoveryTicks=4 recoveryStaleDelta=0 recoveryMismatchDelta=0`
- 2 回目: `staleDelta=1 mismatchDelta=0 releasedByReceipt=1 pins=0 recoverySeqDelta=2 recoveryTicks=4 recoveryStaleDelta=0 recoveryMismatchDelta=0`
- 3 回目: `staleDelta=1 mismatchDelta=0 releasedByReceipt=1 pins=0 recoverySeqDelta=2 recoveryTicks=5 recoveryStaleDelta=0 recoveryMismatchDelta=0`

注入 commit 1 回分の前進ではなく、2 回目の fade 完了後に公開 World の sequenceId が
さらに前進したことを確認した。陰性は Release 3 回とも `recoverySeqDelta=0 recoveryTicks=0`。

### 2.2 Release hooks ON の 3 回反復

構成: `build-rel-on`、`Ninja Multi-Config`、`cl`、Release、`CONVOPEQ_ENABLE_TEST_HOOKS=ON`。
各回で `AudioEngineHarness.exe` を直列実行し、P17-A / P17-B の実行をログで確認した。

| 回 | 終了コード | P17-A Positive | P17-A Negative | P17-B Positive（Stage/陰性含む） | 既存 P13 | 総合 |
|---|---|---|---|---|---|---|
| 1 | 0 | PASS（recoverySeqDelta=2） | PASS | PASS | PASS | all publish pipeline PASS |
| 2 | 0 | PASS（recoverySeqDelta=2） | PASS | PASS | PASS | all publish pipeline PASS |
| 3 | 0 | PASS（recoverySeqDelta=2） | PASS | PASS | PASS | all publish pipeline PASS |

各回の P17-B:

- 1 回目: Stage PASS（`freeCompleted=1 freeCompletedId=4 targetId=4`）、陰性 1 PASS、陰性 2 PASS。
- 2 回目: Stage PASS（同）、陰性 1 PASS、陰性 2 PASS。
- 3 回目: Stage PASS（同）、陰性 1 PASS、陰性 2 PASS。

ログ:

- `evidence_20261215_p17_rel_on_run1.log`
- `evidence_20261215_p17_rel_on_run2.log`
- `evidence_20261215_p17_rel_on_run3.log`

### 2.3 RelWithDebInfo ASan hooks ON の 3 回反復

構成: `build-asan-on`、`Ninja Multi-Config`、`cl`、RelWithDebInfo、ASan、
`CONVOPEQ_ENABLE_TEST_HOOKS=ON`、`ASAN_OPTIONS=halt_on_error=1:abort_on_error=1:detect_leaks=0`。
各回で `AudioEngineHarness.exe` を直列実行した。

| 回 | 終了コード | P17-A Positive | P17-A Negative | P17-B Positive（Stage/陰性含む） | AddressSanitizer | 備考 |
|---|---|---|---|---|---|---|
| 1 | 1 | PASS（recoverySeqDelta=2） | PASS | PASS | 報告なし | 既存 P13 `deferred retry after reject` が最終 `pins=1` で FAIL |
| 2 | 0 | PASS（recoverySeqDelta=2） | PASS | PASS | 報告なし | 全テスト PASS |
| 3 | 0 | PASS（recoverySeqDelta=2） | PASS | PASS | 報告なし | 全テスト PASS |

1 回目の P13 失敗ログ:

- P17-A / P17-B の全項目は PASS。
- `FAIL: P13 deferred retry after reject`
- 診断: `rejected=1 recovered=1 retired=1 helper=1 fading=0 basisReject=1 currentReject=0 pins=1 receipt=1 enqueueFail=0 completed=1 idlePublish=2 pendingRetire=0`
- 原因は未調査であり、P17 実装の不具合または既存 P13 の不具合とは断定しない。

ログ:

- `evidence_20261215_p17_asan_rwdi_run1.log`
- `evidence_20261215_p17_asan_rwdi_run2.log`
- `evidence_20261215_p17_asan_rwdi_run3.log`

#### Debug ASan の別件（#317 の合否とは分離）

Debug + `ENABLE_ASAN=ON` + `CONVOPEQ_ENABLE_TEST_HOOKS=ON` で
`CONVOPEQ_PHASE5_GATE3_ONLY=1` を実行すると、P17 到達前の既存 P13 実行中に次で停止した。

```
Assertion failed: false && "DSPHandleRuntime: slot pushed to the free list twice",
file C:\VSC_Project\integ\ConvoPeq-issue317\src\audioengine\ISRDSPHandle.h, line 443
```

- 停止ログ: `evidence_20261215_p17_asan_debug_gate3.log`
- 原因は未確定。今回の #317 変更による影響とも、既存製品コードの不具合とも断定しない。
- #317 の合否とは分離し、独立 Issue #321（https://github.com/lonewolf-jp/ConvoPeq/issues/321）
  として起票した。本 PR に修正を混ぜていない。
- RelWithDebInfo ASan 3 回の結果とは条件が異なるため、混同しない。

### 2.4 Release hooks OFF の確認

構成: `build-rel-off`、Release、`CONVOPEQ_ENABLE_TEST_HOOKS=OFF`。

- `AudioEngineHarness`: exit 0、128.15 s。
- P17-A / P17-B はすべて `[SKIP]`（test hooks off）。
- `Phase5Gate3CrossfadeTests: PASS (P1/P2/P3/P4/P13)`、
  `AudioEngineHarness: all publish pipeline tests PASS`。
- ログ: `evidence_20261215_p17_hooks_off_final.log`

### 2.5 Release 全体 CTest

- 構成: `build-rel-on`、Release、`CONVOPEQ_ENABLE_TEST_HOOKS=ON`。
- 実行前登録総数: `ctest --test-dir build-rel-on -C Release -N` → **Total Tests: 94**。
  - ログ: `evidence_20261215_p17_ctest_release_list.log`
  - 計画・過去報告には 93 件と 94 件の表記差がある。実測は 94 件で、推測による
    93 件への読み替えは行っていない。作業対象 worktree 内に承認計画 §5 の本文が
    見つからなかったため、文書上の 93 / 94 のどちらと一致するかは確定していない。
- 実行コマンド: `ctest --test-dir build-rel-on -C Release --output-on-failure`
  （環境変数 `CONVOPEQ_SOURCE_ROOT=C:\VSC_Project\integ\ConvoPeq-issue317`）
- 結果: **94/94 PASS、FAIL 0、SKIP 0、全体終了コード 0**。
- 所要時間: **321.48 s**（`AudioEngineHarness` 単体 132.98 s を含む）。
- ログ: `evidence_20261215_p17_ctest_release_full.log`
- 計画 §5 の記載件数との差異: 実測 94 件。文書上の件数が 93 件の場合は 1 件差となるが、
  その差の原因は今回の変更では特定していない。

### 2.6 品質ゲート

すべて終了コード 0。

- `check-audioengine-lint.ps1`: PASS
  （LINT-AE-001/002/003/005/006/007/008/009/010/011/012/013/014）。
  ログ: `evidence_20261215_p17_gate_lint.log`
- `isr-verify-c1-c15-minimal.ps1`: PASS（manual checks pending=0）。
  ログ: `evidence_20261215_p17_gate_c1c15.log`
- `check-src-atomic-dotcall.ps1`: PASS（336 files scanned）。
  ログ: `evidence_20261215_p17_gate_dotcall.log`
- `git diff --check`: PASS（出力なし）。

### 2.7 製品ターゲットのコンパイル定義

CMakeLists.txt と生成済み Ninja 設定（`CMakeFiles/impl-Release.ninja` /
`CMakeFiles/impl-RelWithDebInfo.ninja`）を確認した。証跡:
`evidence_20261215_p17_compile_defs.txt`

| ビルド | ターゲット | `CONVOPEQ_ENABLE_TEST_HOOKS` | `CONVOPEQ_ENABLE_DRAIN_TEST_FACTORY` |
|---|---|---|---|
| `build-rel-on` Release（hooks ON） | `ConvoPeq`（製品） | **あり (`=1`)** | **なし** |
| `build-rel-on` Release（hooks ON） | `AudioEngineHarness`（テスト） | あり | あり |
| `build-rel-on` Release（hooks ON） | `DrainContractTests`（テスト） | なし | あり |
| `build-rel-off` Release（hooks OFF） | `ConvoPeq`（製品） | **なし** | **なし** |
| `build-rel-off` Release（hooks OFF） | `AudioEngineHarness`（テスト） | なし | あり |
| `build-asan-on` RelWithDebInfo（hooks ON） | `ConvoPeq`（製品） | **あり (`=1`)** | **なし** |
| `build-asan-on` RelWithDebInfo（hooks ON） | `AudioEngineHarness`（テスト） | あり | あり |

所見:

- `CONVOPEQ_ENABLE_DRAIN_TEST_FACTORY` は、確認した全ての構成で `ConvoPeq` に含まれていない。
- `CONVOPEQ_ENABLE_TEST_HOOKS` は、既定の製品構成（hooks OFF）では `ConvoPeq` に含まれない。
- ただし、検証構成（`CONVOPEQ_ENABLE_TEST_HOOKS=ON`）では、CMakeLists.txt:2512 の
  ジェネレータ式により `ConvoPeq` 自身にも `CONVOPEQ_ENABLE_TEST_HOOKS=1` が付く
  （生成済みビルド設定で確認）。これは今回の Phase 2 変更ではなく、既存の
  CMakeLists.txt（commit 916447f1 由来）の設定である。
- 要件「製品ターゲットに `CONVOPEQ_ENABLE_TEST_HOOKS` が含まれない」を
  検証構成にも適用する場合、この点は未充足であり、既存 CMake 設定の扱いについて
  Owner 判断が必要である。今回、CMakeLists.txt は変更していない。

## 3. 判定

| 項目 | 判定 | 根拠 |
|---|---|---|
| #317-A inline hook が path=2 で 1 回だけ発火 | **PROVED** | path1=0 / path2=1、陽性・陰性 |
| #317-A 陽性で `staleIdleBasis` Reject | **PROVED** | `staleDelta=1`、`mismatchDelta=0` |
| #317-A 陰性で Reject なし | **PROVED** | `staleDelta=0`、`mismatchDelta=0` |
| #317-A Receipt による Pin 解放 | **PROVED** | `releasedByReceipt=1`、Pin 0 |
| #317-A Reject 後の 2 回目 fade publish 回復 | **PROVED** | `recoverySeqDelta=2`（Release 3/3、ASan 3/3）、Pin 0 |
| #317-A item 10（DSP fading / pending retire） | **NOT APPLICABLE** | GlobalSnapshot inline 経路の対象外 |
| #317-B Reader 保護中の reclaim 阻止 | **PROVED**（このシナリオ） | EBR hold、drain 後も destroy 0 |
| #317-B null-current 置換 + 明示 retire | **PROVED**（このシナリオ） | World 非参照 + retire 後 Deferred |
| #317-B Pin 残留時の Deferred | **PROVED**（このシナリオ） | `deferred>=1`、`destroyed=0`、free なし |
| #317-B Receipt 後の最終 free | **PROVED**（このシナリオ） | `freeCompleted=1`、ID 一致 |
| #317-B Pin なしの直接 free | **PROVED** | 陰性 1 |
| #317-B Pin 保持中の retry が free しない | **PROVED** | 陰性 2 |
| Release hooks ON 3 回反復 | **PASS** | 3/3 exit 0、P17 全 PASS |
| RelWithDebInfo ASan hooks ON 3 回反復 | **一部 PASS** | P17 は 3/3 PASS、ASan 報告なし。1 回目は既存 P13 失敗で exit 1 |
| Release 全体 CTest | **PASS** | 94/94 PASS、exit 0、321.48 s |
| Release hooks OFF | **PASS** | exit 0、P17 は SKIP |
| 品質ゲート | **PASS** | 4 項目すべて exit 0 |
| Debug ASan P13 assertion | **原因未確定・#317 と分離** | Issue #321。停止点は P17 到達前 |
| 製品構成（hooks OFF）の ConvoPeq 定義 | **PROVED** | 両マクロなし（生成設定） |
| 検証構成（hooks ON）の ConvoPeq 定義 | **差異あり** | DRAIN なし、TEST_HOOKS=1 あり（既存 CMake 設定） |
| 物理ページの OS 返却 | **NOT PROVED** | `freeCompleted` は `aligned_free` 復帰の観測 |
| 全 interleavings の安全性 | **NOT PROVED** | 有限テスト |
| inline 経路の liveness 一般 | **NOT PROVED** | 対象シナリオの Reject・Pin 解放・1 回の回復のみ |
| #313 baseline 非 active / 旧 Receipt | **NOT PROVED** | 到達性を変更・追加検証していない |
| 持続的 Reject 下の再試行 churn | **NOT PROVED** | 頻度未測定 |
| 100 ms 周期・backoff なし・明示 cap なし | 変更なし | source 事実。本 Phase 2 で再測定していない |
| M1 性能契約 | **NOT APPLICABLE** | 対象外 |

## 4. 実施していない検証・未証明事項

- inline 経路の liveness を、Reject 後の再試行完了まで含めた一般形で証明していない。
  今回確認したのは、陽性シナリオ 1 回の後続 fade publish 回復である。
- 全 interleavings の安全性は有限テストの外側。
- 物理 free の OS ページ返却は別の観測手段が必要。
- #313 baseline 非 active / 旧 Receipt の到達性、持続的 Reject 下の churn は未検証。
- Debug ASan の P13 assertion 原因は未確定（Issue #321 で独立調査）。
- RelWithDebInfo ASan 1 回目の既存 P13 失敗（最終 `pins=1`）の原因は未調査。
- 承認計画 §5 の文書上の CTest 件数（93 / 94）は、作業対象 worktree 内に
  計画本文が見つからないため、実測 94 件との文書照合を確定していない。
- 検証構成（hooks ON）で `ConvoPeq` に `CONVOPEQ_ENABLE_TEST_HOOKS=1` が付く点は
  既存 CMakeLists.txt の設定であり、変更・是正していない。

## 5. 証跡一覧（追加・保持）

既存ログは上書き・削除していない。今回追加したログ:

- `evidence_20261215_p17_rel_on_run1.log`
- `evidence_20261215_p17_rel_on_run2.log`
- `evidence_20261215_p17_rel_on_run3.log`
- `evidence_20261215_p17_asan_rwdi_run1.log`
- `evidence_20261215_p17_asan_rwdi_run2.log`
- `evidence_20261215_p17_asan_rwdi_run3.log`
- `evidence_20261215_p17_asan_debug_gate3.log`
- `evidence_20261215_p17_hooks_off_final.log`
- `evidence_20261215_p17_ctest_release_list.log`
- `evidence_20261215_p17_ctest_release_full.log`
- `evidence_20261215_p17_gate_lint.log`
- `evidence_20261215_p17_gate_c1c15.log`
- `evidence_20261215_p17_gate_dotcall.log`
- `evidence_20261215_p17_compile_defs.txt`

既存ログ（保持）: `evidence_p17_hooks_on.log`、`evidence_p17_hooks_off.log`、
`evidence_p17_asan_rwdi_full.log`、`evidence_p17_asan_rwdi_gate3.log`、
`evidence_gate_lint.log`、`evidence_gate_c1c15.log`、`evidence_gate_dotcall.log`。

## 6. Git 状態

- branch: `test/issue317-inline-reclaim`
- HEAD（作業開始時）: `80c55e6765125dcbb296b2c93de315f8927d0bc5`
- 変更（未コミット）:
  - `src/audioengine/AudioEngine.Threading.cpp`
  - `src/audioengine/AudioEngine.Timer.cpp`
  - `src/audioengine/AudioEngine.h`
  - `src/core/DrainTestObservation.h`
  - `src/tests/AudioEngineHarness/Phase5Gate3CrossfadeTests.cpp`
  - `src/tests/AudioEngineHarness/V11EngineRetireProtectionTests.cpp`
  - `doc/work113/20261215-1200_P17Phase2/report.md`
- build ディレクトリと証跡ログは ignore 対象で、Git の変更には含まれない。

## 7. 関連 Issue

- 独立調査課題: Issue #321
  `Debug ASan: DSPHandleRuntime assertion during P13 (slot pushed to the free list twice)`
  https://github.com/lonewolf-jp/ConvoPeq/issues/321
- Issue #321 は #317 の PR に修正を混在させない。原因は未確定。
