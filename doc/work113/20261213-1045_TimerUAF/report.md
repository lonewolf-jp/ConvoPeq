# Timer idle publish 2 経路の残余 UAF 対策（Issue #313）

- 作業日時: 2026-12-13
- 作業場所: `C:\VSC_Project\integ\ConvoPeq-timer-uaf`
- 作業ブランチ: `fix/timer-idle-basis`
- 開始 HEAD: `3dad2259`（PR #310 merge 後の main）
- 正本 worktree と main は変更していない。本作業は PR #310 とは独立である。
- 本報告の時点で commit / push / PR 作成は行っていない。

## 0. 結論

Timer の idle publish 2 経路に、Owner 承認済みの basis 管理方式を適用した。

1. `tryPublishIdleWorldFireAndForget()`（`publishIdleWorldForDeferredNonRt()` 経由）
2. `timerCallback` の自然 fade 完了処理

両経路で、`getLastCommittedPublicationSequence()` を Reader の World 取得より前に取得し、
build 後に `worldOwner->publication.previousSequenceId` をその basis で上書きし、
`enqueueRuntimePublicationFireAndForget()` の第 5 引数に `idleMirror=true` を渡す。

回帰テストは、両経路の順序を固定する source contract（P13）と、stale idle World の
Executor 棄却・Pin 解放・後続 publish 復旧を実 publish facade で確認する動的テスト（P13）
を追加した。既定の `AudioEngineHarness` と `CONVOPEQ_PHASE5_IRFIXR_ONLY` の両方で PASS。

ただし、Timer 経路の内部に rebuild commit を注入する end-to-end の動的競合テストは
未実装である。安全性は PROVED ではなく、NOT PROVED の範囲を §5 に明示する。

## 1. Owner 承認との対応

Owner 指示（2026-12-12）の 4.2 に従い、両経路へ次を適用した。

| 指示 | 実装 |
|---|---|
| basis を Reader の World 取得より前に取得 | `idleBasisSequence` を Reader context の前に取得 |
| 取得した basis をローカル保持 | `const auto idleBasisSequence` |
| 現行の identity 確認と Pin 取得を維持 | 変更なし |
| build 後に `previousSequenceId` を明示設定 | `worldOwner->publication.previousSequenceId = idleBasisSequence;` |
| `idleMirror=true` を明示 | `enqueueRuntimePublicationFireAndForget(..., DSPHandle::null(), 0, true)` |
| Executor の二重ガードを維持 | `RuntimePublishExecutor.h` は変更なし |

`enqueueRuntimePublicationFireAndForget` の引数は
`(world, registrationContext, oldHandle, recoveryObligationId, idleMirror)` であり、
第 4 引数に `0`、第 5 引数に `true` を渡している。API シグネチャは変更していない。

## 2. 変更内容

変更は `src/audioengine/AudioEngine.Timer.cpp` のみである。

### 2.1 helper 経路

`AudioEngine::tryPublishIdleWorldFireAndForget()`:

- basis 取得: 1040 行（Reader context の前）
- `previousSequenceId` 設定: 1088 行（build 成功後、`seq` 取得前）
- `idleMirror=true`: 1100–1104 行の enqueue 呼び出し

### 2.2 inline 経路

`AudioEngine::timerCallback()` の自然 fade 完了ブロック:

- basis 取得: 1716 行（`RuntimeReaderContext` の前）
- `previousSequenceId` 設定: 1763 行（build 成功後、`seq` 取得前）
- `idleMirror=true`: 1775–1779 行の enqueue 呼び出し

両経路とも、identity 確認・`activeHandle` 取得・`tryPinDSPHandle`・
`pendingPublishPins_` 登録・失敗時の `remove` は維持している。

## 3. 回帰テスト

変更ファイル: `src/tests/AudioEngineHarness/Phase5Gate3CrossfadeTests.cpp`、
`src/tests/AudioEngineHarness/DeferredPublicationTestAccess.h`。

### 3.1 P13 source contract（両経路を独立に確認）

`checkTimerIdleBasisOrdering()` が `AudioEngine.Timer.cpp` を読み、helper と inline の
各ブロックについて次を確認する。

- `idleBasisSequence = getLastCommittedPublicationSequence()` が
  `RuntimeReaderContext fadeCtx` より前にある。
- `worldOwner->publication.previousSequenceId = idleBasisSequence;` が
  `buildRuntimePublishWorld(` の後、`const auto seq = ...` の前にある。
- enqueue 呼び出しが `DSPHandle::null(), 0, true` で終わる。

helper と inline を別々の block として検査するため、片方だけの退行も検出する。

### 3.2 P13 dynamic guard test

`checkP13StaleIdleWorldRejected()` は実 `AudioEngineHarness` を起動し、次を確認する。

1. 初期 World の current DSP と basis を取得する。
2. その DSP の handle を pin する。
3. 新しい World（current = null）を `commitRuntimePublication` で commit する。
4. 古い current と古い basis を持つ idle World を build し、
   `previousSequenceId` を古い basis に上書きする。
5. Pin を `pendingPublishPins_` に登録し、`idleMirror=true` で enqueue する。
6. 古い basis と current の不一致により、Executor が commit を棄却する。
7. committed sequence が進まないことを確認する。
8. timer tick で Pin が解放されることを確認する。
9. 公開 World が新しい World のままであることを確認する。
10. 後続の publish が成功し、sequence が進むことを確認する。

このテストは「新しい commit が成立した後に、古い current + 古い basis の idle World が
commit されない」という Executor 側の安全性を動的に確認する。Timer 経路の内部に
rebuild commit を注入するものではない（§5）。

### 3.3 テストの実行場所

P13 は既定の `AudioEngineHarness`（`runPhase5Gate3CrossfadeTests`）と、
`CONVOPEQ_PHASE5_IRFIXR_ONLY=1` の `runPhase5IRFixRTests` の両方から実行される。
既定スイートに入れたため、CI の AudioEngineHarness でも実行される。

## 4. 検証結果

ビルド:

- `cmake --build build --config Release --target C09S7ProducerContractTests AudioEngineHarness`
- 結果: 成功（`BUILD_EXIT=0`）。`JuceHeader.h` は `ninja -f build-Release.ninja
  ConvoPeq_artefacts/JuceLibraryCode/JuceHeader.h` で生成した。

既定の AudioEngineHarness:

- `.\Release\AudioEngineHarness.exe`
- 結果: exit 0。
- 出力: `[PASS] P13: Timer idle publish basis ordering (helper + inline)`、
  `[PASS] P13: stale idle world rejected, pin released, next publish recovered`、
  `Phase5Gate3CrossfadeTests: PASS (P1/P2/P3/P4/P13)`、
  `AudioEngineHarness: all publish pipeline tests PASS`。

IRFix-R 限定スイート:

- `CONVOPEQ_PHASE5_IRFIXR_ONLY=1 .\Release\AudioEngineHarness.exe`
- 結果: exit 0。
- 出力: `Phase5IRFixRTests: PASS (P5/P6/P7/P8/P9/P10/P11/P12/P13/P0)`。

Producer contract:

- `.\Release\C09S7ProducerContractTests.exe`
- 結果: 231 checks / 0 failure、exit 0。

差分検査:

- `git diff --check`: PASS。

## 5. メモリモデル上の安全性

### 5.1 判定一覧

| 項目 | 判定 | 根拠 |
|---|---|---|
| basis を Reader 取得前に取る（helper） | PROVED | P13 source contract |
| basis を Reader 取得前に取る（inline） | PROVED | P13 source contract |
| build 後に `previousSequenceId` を上書き（両経路） | PROVED | P13 source contract |
| `idleMirror=true` を第 5 引数で渡す（両経路） | PROVED | P13 source contract |
| 新しい commit 後の stale idle World を Executor が棄却 | PROVED | P13 dynamic |
| 棄却時に Pin が receipt で解放される | PROVED | P13 dynamic |
| 後続 publish が正常に復旧する | PROVED | P13 dynamic |
| Timer 経路内部への commit 注入（end-to-end） | NOT PROVED | 未実装。source contract のみ |
| Pin 解放後の DSP 物理 reclaim の強制観測 | NOT PROVED | 未実装。公開 World の非参照のみ確認 |
| すべての interleaving の形式的証明 | NOT PROVED | 静的リスク評価と限定動的テストのみ |
| M1 性能契約 | NOT APPLICABLE | 本修正の対象外 |

### 5.2 監査上の整理

- basis の取得は `getLastCommittedPublicationSequence()` の acquire load であり、
  Reader の World 取得より前に行う。build 後に上書きすることで、build 時点の
  last committed と Reader 取得前の basis が混ざらない。
- Executor は CoordinatorLoop 上で直列に動く。`staleIdleBasis` は
  `previousSequenceId` と現在の last committed、`idleCurrentMismatch` は
  World の current と published current を比較する。二重ガードは変更していない。
- Pin は `pendingPublishPins_` に登録され、commit の receipt で解放される。
  棄却時も `onPublishProcessed` が receipt を送るため、Pin は残留しない。
- Pin は in-flight 中の物理破棄を遅延させる。Pin 解放後の reclaim は epoch 安全確認を
  行うが、World 参照の再検査は行わない。今回の修正は「stale World を commit しない」
  ことでこの経路に入らないようにする。
- ただし、Timer 経路の内部で rebuild commit を注入する動的テストは未実装であり、
  すべての interleaving を実行で確認したわけではない。安全性は NOT PROVED である。

## 6. 未解決事項

- Timer 経路の内部に決定的な commit 注入を行う end-to-end テスト。
  現行の P13 は source contract と Executor 側の動的テストであり、Timer 経路の
  10 段階すべてを 1 本の動的テストで実行していない。
- Pin 解放後の DSP 物理 reclaim を強制し、free 回数と World 非参照を同時に観測するテスト。
- TSan / ASan は本 worktree では未実行（Windows）。PR の CI で確認する。
- M1 性能契約は未認定のまま。本修正の対象外であり、閾値・標本数・warmup・
  判定条件は変更していない。
- 本修正の安全性証明は Owner の別途レビュー対象である。テスト PASS を
  安全性 PROVED と読み替えない。

## 7. Git 状態

- ブランチ: `fix/timer-idle-basis`
- 開始 HEAD: `3dad2259`
- 変更（未コミット）:
  - `src/audioengine/AudioEngine.Timer.cpp`
  - `src/tests/AudioEngineHarness/Phase5Gate3CrossfadeTests.cpp`
  - `src/tests/AudioEngineHarness/DeferredPublicationTestAccess.h`
- 本報告書 `doc/work113/20261213-1045_TimerUAF/report.md` も未コミット。
- commit / push / PR 作成は本報告の時点では行っていない。Owner レビュー後に
  独立 PR として提出する。
