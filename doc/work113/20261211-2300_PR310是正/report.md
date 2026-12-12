# PR #310 追加審査・改修 完了報告（Owner 指示 2026-12-12 改訂版）

- 作業場所: 隔離 review worktree `C:\VSC_Project\integ\ConvoPeq-pr310-review`
- 基準: detached HEAD `7171da214d9e38646ad387519f9df6b479b9f610`（PR #310 の head）
- 改訂日時: 2026-12-12（Owner 回答 §3・§4 を反映）
- 位置づけ: P1 2 件・P2 2 件・Graphify 6 件の修正とローカル検証の記録。
- **本報告は commit / push 前の状態を記録する。** commit / push / PR 更新は
  §9 の条件達成後に実施し、その後の状態は PR #310 のコミット履歴を正とする。

## 0. 前版からの訂正

| # | 前版の記述 | 訂正 |
|---|---|---|
| 1 | 「scanner は workflow から呼ばれていない（参照 0 件）」 | **誤り。** scanner 本体は workflow から実行される（§5.2 の 4 経路）。前版の検索は `rg` に渡したパス引数の先頭に空白が入っていたため 0 件になった。 |
| 2 | 「Scanner 回帰テストも含めて未接続」 | 区別する。**本体は接続済み、回帰テスト（`tests/check-src-atomic-dotcall.tests.ps1`）だけが未接続**。今回の PR では接続しない（Owner 判断）。 |
| 3 | P1 回帰テストが `std::thread` から setter を呼ぶ | **製品前提（Message Thread）と不一致**だった。setter を Message Thread から呼ぶ形に是正（§4.1）。 |
| 4 | `detach()` の停止完了性の評価が無い | liveness の観点で確認・記録（§4.3）。 |
| 5 | 検証結果の日時・件数 | 改訂後の再実行結果に更新し、旧記録と区別（§6）。 |

## 1. 作業開始時点の状態（2026-12-11 22:36）

| 項目 | 値 |
|---|---|
| review worktree HEAD | `7171da214d9e38646ad387519f9df6b479b9f610` |
| 状態 | detached HEAD |
| `git status --short` | 6 エントリ（` M` 5 / `??` 1） |
| 既存差分 | Graphify 6 件の修正 + 先行レビュー報告 |
| 元 worktree | `C:\VSC_Project\integ\ConvoPeq`（branch `integ/main-20261210`、HEAD `7171da21`）。**本次作業では未変更** |
| stash | `stash@{0}`（既存。触れていない） |

## 2. 承認済み修正の実施状況

| 区分 | 対象 | 状態 |
|---|---|---|
| Graphify 6 件 | 既存差分（前回までに修正済み） | **保持**（巻き戻し・置換なし） |
| P1 | `noiseShaperLearner` の寿命・UAF | **修正**（Message Thread 前提に是正） |
| P1 | `C09S7RetryPathRegressionTests` の製品実装共有 | **修正** |
| P2 | `HealthySnapshotWorkerSupervisor::stopAndWait()` の回収漏れ | **修正**（方針維持） |
| P2 | `check-src-atomic-dotcall.ps1` | **修正**（workflow 接続は既存のまま） |
| 分離 | `phaseb_guard.py` / `formatRetryRate` | **未修正**（独立 Issue §8） |

## 3. 実装差分（改訂後・14 ファイル +1,443 / −217、報告書を除く）

| ファイル | 変更理由 | 追加/削除 |
|---|---|---:|
| `src/audioengine/AudioEngine.Parameters.cpp` | P1: 差し替え前に pipeline を停止し detach で排出。再起動は元 Running かつ停止完了（Stopped / DetachedRunning）かつ非 shutdown | +33 / −0 |
| `src/audioengine/HealthySnapshotWorkerSupervisor.cpp` | P2: 自走終了 worker にも stopRequested を設定 | +8 / −0 |
| `src/audioengine/SessionInitRetryPolicy.h` | P1: 入力組み立て・初期状態・失敗後遷移の純粋関数を追加 | +51 / −0 |
| `src/NoiseShaperLearner.h` | P1: 破棄観測フック宣言（テスト専用） | +6 / −0 |
| `src/NoiseShaperLearner.cpp` | P1: フック呼び出し、再試行関数を純粋ヘッダへ委譲 | +26 / −40 |
| `src/tests/C09S7RetryPathRegressionTests.cpp` | P1: 製品関数を直接呼ぶ（写しを削除） | +37 / −53 |
| `src/tests/AudioEngineHarness/C09S7RollbackTests.cpp` | P1/P2: 決定的回帰テスト（Message Thread 前提へ是正） | +427 / −0 |
| `src/tests/C09S7StructuralTests.cpp` | RB-32 の参照先を純粋ヘッダへ更新（先行修正を含む） | +54 / −7 |
| `.github/scripts/check-src-atomic-dotcall.ps1` | P2: 相対パス判定・リテラル解析・allowlist 必須化・0 件 fail-closed | +258 / −86 |
| `.github/scripts/atomic-dotcall-allowlist.json` | P2: 既存 NOLINT の審査済み allowlist | +97 / −0（13 entries） |
| `.github/scripts/tests/check-src-atomic-dotcall.tests.ps1` | P2: 誤判定の再現 fixture と回帰テスト | +202 / −0（16 checks） |
| （Graphify 6 件の既存 3 ファイル） | 前回修正の保持（`check_additivity.py`、`test_campaign3.py`、`test_job_object.py`） | +244 / −31 |

## 4. P1 検証

### 4.1 `noiseShaperLearner` の寿命・順序（UAF）

**全参照箇所の棚卸し**（`src/**`、テスト除く）:

| 参照 | 呼び出しスレッド | 保護 |
|---|---|---|
| `publishHealthySnapshot()` | HealthySnapshot worker | **pipeline detach（inFlight_ == 0）** |
| `setNoiseShaperType()` | Message Thread | 差し替え前に shutdown で detach |
| `stopLearning()` / `processDeferredLearningActions()` / `applyLearnerRollbackFromSnapshot()` | Message Thread（Timer） | Message Thread の直列性 |
| `releaseResources()` / `releaseResourcesForReconfigure()` | Message Thread | 同上。shutdown/start は `snapshotShutdownMutex_` で直列化 |
| `selectAdaptiveCoeffBankForCurrentSettings()` の `callAsync` | Message Thread | 同上 |

**修正**: `setNoiseShaperType(Adaptive)` の learner 差し替え前に
`shutdownHealthySnapshotPipeline()`。順序は slot 停止 → writer gate 閉鎖 →
`stopAndWait` → `pipeline->detach()` → `reapCompleted`。

**再起動条件（改訂）**: `prior == Running && shutdownCompleted && !isShutdownInProgress()`。
`shutdownCompleted` は **Stopped または DetachedRunning**。
- NotStarted / Stopped を差し替え契機で Running にしない（Owner 指定）。
- DetachedRunning は「slot 閉鎖・pipeline 非公開・detach 完了・worker exit 未確認」。
  detach 済みのため旧 learner を参照する callback は無く、古い worker は
  `withOwner()` が false になり engine に触れない。現行の状態機械も
  `startHealthySnapshotPipeline()` で Running/Stopping 以外からの起動を許している
  （`prepareToPlay` と同じ経路）。したがって再起動してよいと判断した。

**回帰テスト（Message Thread 前提へ是正）**:

1. publish を最終照合フックで停止（worker は `learnerSnapshotMutex_` の内側で待機）。
2. **setter はテスト本体の主スレッド（JUCE 初期化済み = Message Thread）から呼ぶ。**
   別スレッド（releaser）は「停止開始の観測」と「callback の解放」だけを行う。
3. releaser は `Stopping` を観測後、**2,300 ms 待つ**（`kSnapshotStopWaitMs` = 2,000 ms を
   越えさせ、worker 停止待ちが timeout する経路を通す）。その時点で
   **旧 learner の破棄回数が増えていない**ことを記録してからフックを解放。
4. setter は detach で待機しており、解放後に戻る。旧 learner の破棄は**正確に 1 回**。
5. pipeline は **Running に再起動**（元 Running・DetachedRunning からの再起動）、
   新しい worker ID、`publishDirect` が成功（新 learner が利用可能）。
6. 古い worker は callback 解放後に自走終了する（liveness の観測）。
7. 再起動後の worker を再度止め、`stopAndWait(id, 0)` が entry を回収しないこと、
   解放後に回収されることを確認（timeout 契約）。
8. 差し替え中に別スレッドから 2 本目の `shutdownHealthySnapshotPipeline()` を呼び、
   直列化されてデッドロックしないことを確認（防御的検査。通常経路ではない）。

### 4.2 `C09S7RetryPathRegressionTests` の製品実装共有

- `SessionInitRetryPolicy.h` に純粋関数を追加し、`NoiseShaperLearner` の private static は
  委譲のみ。テストは写しを削除して製品関数を直接呼ぶ。
- `workerThreadMain()` → 製品関数の呼び出し関係は製品側に残る。
- 結果: **PASS 34 checks**。

### 4.3 `detach()` の停止完了性（liveness）

`detach()` は `ownerMutex_` の下で `owner_ = nullptr` にした後、
`drained_.wait(lock, inFlight_ == 0)` で待つ（`wait` は mutex を解放する）。

| # | 確認項目 | 結果 |
|---|---|---|
| 1 | callback が Message Thread の処理完了を必要としない | **必要としない**。`publishHealthySnapshot()` は atomic・`learnerSnapshotMutex_`・`sessionMutex`/`optimizerMutex`（capture）だけを使い、`callAsync` / `MessageManager` を呼ばない（関数本体に 0 件）。 |
| 2 | callback が `detach()` を再入しない | **しない**。`publishHealthySnapshot()` は `shutdown` / `detach` を呼ばない（関数本体内はコメント 1 件のみ）。 |
| 3 | mutex の循環待ちが無い | **無い**。`withOwner()` は `ownerMutex_` を inFlight_ 加算の瞬間だけ保持し、fn 実行中は保持しない。`release()` は fn の後で `ownerMutex_` を取る。`detach()` の待機は `ownerMutex_` を解放するため `release()` を妨げない。shutdown は `learnerSnapshotMutex_` を保持せずに detach を呼ぶ。 |
| 4 | worker 停止待ちが timeout しても detach が排出するまで learner を破棄しない | **確認済み**。2,300 ms 保持（stop 待ち 2,000 ms 超過）でも破棄回数は増えず、解放後に 1 回だけ破棄（§4.1 の 3〜4）。 |
| 5 | 停止完了性の前提と残存リスク | 下記 |

**前提**: 停止要求後、callback は有限時間で完了する（capture は `sessionMutex`・
`optimizerMutex` を取るが、停止側はそれらを保持したまま detach を待たない）。
**残存リスク**: callback が別スレッドの mutex を無期限に待つ実装変更が入ると、
`detach()` は無期限に待つ。時間 bound を導入すると UAF が戻るため導入しない。
無期限待機のままにすることを、ここに明示する（Owner 指示どおり安全性を優先）。

## 5. P2 検証

### 5.1 Supervisor の回収

- 自走終了 worker の entry に `stopRequested` を立て、`reapCompleted()` で回収。
- timeout で未終了の entry は `isThreadRunning()` が true のため回収しない（破棄しない）。
- 回帰: 自走終了 → `stopAndWait` → `reapCompleted` 1 件 / reap counter +1 /
  entry 消滅。publish 中の `stopAndWait(id, 0)` は exitConfirmed false・reap 0・
  entry 存続、解放後に回収。

### 5.2 `check-src-atomic-dotcall.ps1`

**修正内容**: 除外判定を相対 `src/tests/` に限定、0 件は exit 2、文字列・文字・
生文字列をコメントと区別、`NOLINT` は allowlist（file/rule/count/reason/expires）
一致時のみ有効。既存 82 件を 13 entries として審査記録。

**workflow 接続（実測）**:

| 経路 | 参照 |
|---|---|
| `.github/workflows/list-compliance.yml` | `paths` に scanner を列挙（9 行目、19 行目） |
| `.github/scripts/check-list-compliance.ps1` | 164-167 行で scanner を実行し、失敗を rule 3.1 として記録 |
| `.github/scripts/isr-run-tiered-verification.ps1` | 302 行で scanner を実行対象に列挙 |
| `.github/scripts/isr-verify-v5_5_1-dod.ps1` | 61 行で DoD-07 として scanner を実行 |

**回帰テスト**（`tests/check-src-atomic-dotcall.tests.ps1`）は **workflow 未接続**。
今回の PR では接続せず、マージ後の別 PR で扱う（Owner 判断）。

**検証**: 実走査 **PASS（336 files）**、回帰 **PASS（16 checks）**、
`check-list-compliance.ps1` 経由で **Failures 0 / Warnings 126（scanner 実行を含む）**。
Warnings 126 は従来からの manual review 項目であり、今回の変更に起因しない。

## 6. 品質ゲート（改訂後の再実行）

| 検証 | コマンド | 結果（2026-12-12 再実行） |
|---|---|---|
| Release ビルド | `cmake --build build --config Release` | **成功** |
| 全体 CTest | `ctest -C Release -j 1 --output-on-failure` | **94/94 PASS**（263.10 s、rc=0） |
| audioengine lint | `check-audioengine-lint.ps1` | **PASS** |
| scanner 実走査 | `check-src-atomic-dotcall.ps1` | **PASS（336 files）** |
| scanner 回帰 | `tests/check-src-atomic-dotcall.tests.ps1` | **PASS（16 checks）** |
| list compliance | `check-list-compliance.ps1` | **Failures 0 / Warnings 126** |
| C1-C15 | `isr-verify-c1-c15-minimal.ps1` | **PASS**（pending=0） |

### 6.1 対象テスト（再実行）

| テスト | 結果 |
|---|---|
| `C09S7RetryPathRegressionTests` | **PASS 34 checks** |
| `C09S7StructuralTests` | **PASS 202 checks** |
| `C09S7ProducerContractTests` | **PASS 231 checks** |
| `C09S7RollbackTests`（AudioEngineHarness） | **PASS 580 checks** |

### 6.2 旧記録との区別

- 前版の CTest（429.67 s、94/94）は **P1 テスト是正前**の実行である。
  本報告の 263.10 s / 94/94 は**是正後**の再実行結果であり、混同しない。
- 前版のユニット結果（569 checks）は是正前。**580 checks が最終値**。
- 旧ログは `evidence/` に残しており、削除・上書きしていない。最終値は
  `*-mt.log` のファイル名で区別する。

### 6.3 実行バイナリの識別（改訂後 Release）

| バイナリ | サイズ | SHA-256 |
|---|---|---|
| `ConvoPeq.exe` | 48,260,096 | `05b14822da4a57fc48defbde6cac592459a904612767664885c6d7cb7ffdd237` |
| `AudioEngineHarness.exe` | 42,894,848 | `8e1176586d7dad87905d11430d1c0b0ae242566153c32b162277a82725d80ac5` |
| `C09S7StructuralTests.exe` | 106,496 | `c91366cfae42147ecffd29b7cf5ebbc0c618fcad69cc31448c38ef845dbba2f9` |
| `C09S7ProducerContractTests.exe` | 133,120 | `fc3bbb3eb399ccb8e9cc49e231cc43a7822454016dc1e20a81c3b5555b9d7d63` |
| `C09S7RetryPathRegressionTests.exe` | 14,848 | `d53ef6dca0b4c0a073085260880cb6a6a24a4ca209b4f0e7e5b493f4fc79ea27` |

## 7. 未解決・分離事項

| 項目 | 状態 |
|---|---|
| `phaseb_guard.py` の Job Object 戻り値・fail-open | **未修正**。独立 Issue（§8） |
| `formatRetryRate` の冗長条件 | **未修正**。独立 Issue（§8） |
| scanner 回帰テストの CI 接続 | **未接続**（PR #310 の対象外。マージ後の別 PR） |
| その他 B-2 の残存指摘（実時間判定など P3 群） | 今回の承認範囲外。未修正 |

## 8. 独立 Issue

Owner 承認に基づき、次の 2 件を起票する（起票後に番号と URL を追記する）。

1. `phaseb_guard.py` の残課題（Job Object 戻り値の未検査、スナップショット失敗の
   fail-open、`--run` の like 一致）
2. `formatRetryRate` の冗長条件の整理

各 Issue には対象ファイル・関数、現状の問題、修正方針、受け入れ条件、
PR #310 から分離した理由を記載する。

## 9. 作業終了時点の状態（この時点では commit / push 未実施）

| 項目 | review worktree | 元 worktree |
|---|---|---|
| HEAD | `7171da214d9e38646ad387519f9df6b479b9f610`（不変） | `7171da21`（`integ/main-20261210`、不変） |
| 状態 | detached HEAD | branch |
| `git status --short` | 16 エントリ（` M` 12 / `??` 4） | 203 エントリ（既存 dirty、未変更） |
| staged | 0 | 0 |
| `git diff --check` | rc=0 | ― |
| stash | `stash@{0}`（不変） | 同左 |

`??` 4 件: `atomic-dotcall-allowlist.json`、`tests/`（scanner 回帰）、
先行レビュー報告ディレクトリ、本報告ディレクトリ。

**commit / push / PR 更新は、本報告の作成時点では未実施である。**
実施は Owner 条件（§4 の是正・§6 の再実行）を満たした後に行う。

## 10. 証跡

`doc/work113/20261211-2300_PR310是正/evidence/`（27 ファイル）。
改訂前のログを残したまま、改訂後の `*-mt.log` を追加している。
主なファイル: `build-release-mt.log`、`unit-tests-mt.log`、`ctest-release-mt.log`、
`gate-logs-mt.log`、`scanner-live-mt.log`、`scanner-tests-mt.log`、`list-compliance.log`、
`unit-mt-C09S7Rollback.log`。

## 11. リスク・未証明

- 全体 CTest は 1 回の実行であり、反復耐性の証明ではない。
- P1 の UAF テストはテスト専用フックで順序を固定している（製品ビルドにフックは無い）。
- `detach()` は無期限待機のまま。callback が無期限に待つ実装変更が入れば停止しない
  （§4.3 の残存リスク）。
- scanner の allowlist は既存 NOLINT の審査記録であり、将来の追加は自動許可されない。
- `phaseb_guard.py` と `formatRetryRate` は未修正。
