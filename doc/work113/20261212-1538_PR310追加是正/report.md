# PR #310 追加是正ラウンド2（Task 1A / Task 4）報告

- 作業日時: 2026-12-12 15:38 開始
- 作業場所: 隔離 worktree `C:\VSC_Project\integ\ConvoPeq-pr310-review`
- 作業ブランチ: `pr310-final`（PR #310 `integ/main-20261210` へ push）
- 開始 HEAD: `7d31172678c29551363bcfda2b867133f0479287`
- 現在の HEAD: `01989f2e`（`652c1b0b` idleMirror 既定値、`01989f2e` timeout 修正）
- 正本ツリーの製品コードと main は変更していない。
- merge は行っていない。

## 0. 結論

Owner が承認した Task 1A と Task 4 を実装した。Task 1A は
「`state.reason == UnstableCapture` なら `failedKey` は全 0」という不変条件を、
初期化・失敗記録・reason 遷移・クリアの全経路で維持する。Task 4 は、close 後の
同一 reader 再取得と並行 reclaim を決定的 handshake で検証する v11_13 を追加し、
payload の所有権と物理 free を RAII 化した。従来の 50,000 回ストレステストは、
同じ反復数・同じ合格条件で復元した。

Task 1B、Task 2、Task 3、Task 5、`win_job.py` は変更していない。前ラウンドの
未コミット変更は破棄せず、今回の commit に含めた（Task 1B/2/3 は前ラウンドで
承認済みの内容を維持）。

## 1. 作業開始時の状態

| 項目 | 開始時 |
|---|---|
| HEAD | `7d311726`（detached） |
| 変更済み tracked | 6 ファイル（policy、テスト 4、workflow） |
| 未追跡 | `doc/work113/20261211-2125_PR310追加審査/`、`doc/work113/20261212-1117_PR310実装/` |
| 前ラウンドの変更 | 破棄せず、今回の commit に含めた |

開始時の `git diff --check` は PASS。既存の未コミット変更は上書きしていない。

## 2. Task 1A — failedKey の不変条件

### 2.1 契約

```
state.reason == SessionInitFailureReason::UnstableCapture
    => state.failedKey は全 0（sessionId / sampleRateHz / bitDepth / bank のすべて 0）
```

この不変条件を、次の 4 経路で維持する。

| 旧 reason | 新 reason | 確認事項 | 結果 |
|---|---|---|---|
| Unstable 以外 | Unstable | failedKey が全 0 | PASS |
| Unstable | Unstable | failedKey が全 0 のまま | PASS |
| Unstable | Unstable 以外 | 新 reason に応じた failedKey | PASS |
| Unstable 以外 | Unstable 以外 | 従来の候補比較・backoff | PASS |

### 2.2 実装

`src/audioengine/SessionInitRetryPolicy.h`

- `isZeroRetryKey()` と `enforceUnstableFailedKeyInvariant()` を追加。
- `makeInitialRetryState()` は `capturedIsStable` ではなく **最終 reason** を見て
  `failedKey` を決める。reason が Unstable なら、取得が stable と報告されていても全 0。
- `recordSessionInitFailure()` に `nextReason` を渡す 4 引数版を追加した。
  - 旧 reason は条件 2/4 の回復判定と backoff のリセット判定に使う（C-4 の順序を維持）。
  - 新 reason が Unstable なら `keyChanged` を成立させず、`failedKey` を全 0 にする。
  - 既存の 3 引数版は「nextReason = 現在の reason」として残し、純粋関数テストの
    API を壊さない。
- `advanceRetryAfterFailure()` は記録後に `state.reason = reason` を設定し、
  最後に不変条件を再確認する。
- `clearSessionInitRetry()` でも不変条件を再確認する。

### 2.3 回帰テスト

`src/tests/C09S7PurePolicyTests.cpp` に RB-44 を追加（24 checks）。

- #1: 初期化で reason=Unstable、capturedIsStable=true でも failedKey 全 0。
- #1b: reason=Inconsistent、capturedIsStable=true なら正規化済み failedKey。
- #2: Inconsistent（有効 key）→ Unstable で failedKey 全 0、engine rate 更新。
- #3: Unstable → Unstable で failedKey 全 0、backoff 250→500、次回 1750。
- #4: Unstable → Inconsistent（条件 2）で failedKey 有効、backoff 250。
- #5: Inconsistent → Inconsistent（同一候補・条件 5）で backoff 倍化を維持。
- #6: 3 引数の純粋関数でも Unstable の failedKey を残さない。
- #7: 成功クリアでも Unstable の failedKey を残さない。

`C09S7DiagnosticLogTests` の B-4 は、Unstable 継続中に条件 3 を期待する旧挙動を
固定していたため、署名不一致の状態で条件 3 を確認する形に直し、B-4b で
「Unstable 継続中は CandidateChanged を報告しない」を追加した（156 checks）。

### 2.4 実行結果

| コード | C09S7PurePolicyTests | C09S7RetryPathRegressionTests | C09S7DiagnosticLogTests |
|---|---|---|---|
| 旧 HEAD `7d311726` | rc=1、RB-44 の 7 checks FAIL | rc=1、E/F の 17 checks FAIL | 未実行（旧期待） |
| 新ヘッダ | PASS 276 checks | PASS 66 checks | PASS 156 checks |

旧 HEAD で FAIL した RB-44 の内訳は #1、#2、#3（3 checks）、#6、#7。
新ヘッダで復元後の SHA-256 は
`c43eba4a7d44cf8fc0431c37097788b3e20b722cfa0e2e76c2d3a9555495ae05`。

### 2.5 製品経路についての注意

今回の cross-transition（Inconsistent → Unstable）は、現行 `NoiseShaperLearner` の
通常の製品実行経路で新たに発生させるものではない。Unstable の再試行は通常の
失敗記録ゲートを通らないため、これは**純粋ポリシー関数の状態遷移契約の是正**で
あり、製品上の不具合を修正したという主張ではない。

### 2.6 副作用

条件 2・4・5、backoff の倍化・上限、C-4 の旧 reason 参照、既存の 3 引数 API は
維持した。RB-33/RB-34/RB-39/RB-42/RB-43 と C-1〜C-12 は PASS。

## 3. Task 4 — V11ReaderReacquireTests

### 3.1 close 後の再取得と並行 reclaim（v11_13）

独立した `EpochDomain` と `RetireQuarantineStore` を使い、次の順序を atomic
handshake で固定した。sleep や yield の確率には依存しない。各待機は
`steady_clock` の 3 秒上限を持ち、タイムアウトはテスト失敗として記録する。

1. reader スレッドを起動する。
2. そのスレッドで `RCUReader` を生成する。
3. 最初の guard を取得し、`rootEnterSucceeded()` で slot 登録を確認する。
4. 最初の guard を解放する。
5. writer が `closeReaderRegistration()` を実行する。
6. 同じ reader・同じ owner thread で 2 回目の guard を取得する。
7. `rootEnterSucceeded()` で再取得成功を確認する。
8. 2 回目の guard 保持中に、writer が P を quarantine する。
9. `publishEpoch()` 後に drain する。
10. guard 保持中は P が reclaim されないことを `residentCount()` で確認する。
11. reader が guard を解放する。
12. その後の drain で P が reclaim され、marker が FREED になることを確認する。

実行結果（3 回）:

```
v11_13: close/reacquire reclaim test: reacquire=ok,
        protected reclaims=0, after-release reclaims=1,
        allocations=1 freed=1, quarantine=0
```

3/3 PASS。

### 3.2 payload の所有権と物理 free

- `V11Ledger` が全 payload を所有し、`allocations` / `freed` / `live` を実測する。
- `V11QuarantineCleanup` は、早期 return でも
  「全 reader を join → quarantine を drain → 物理 free」の順を守る。
- `store.residentCount() != 0` のときは `ledger.abandon()` で物理 free を中止する。
  quarantine の deleter が後から payload を触る UAF を避けるため、意図的に leak して
  診断を残す。
- `freed` は `allocations` のコピーではなく、実際に `delete` した数。

実行結果（3 回）:

| テスト | allocations | freed | quarantine |
|---|---:|---:|---:|
| v11_7/v11_8 | 4 | 4 | 0 |
| v11_13 | 1 | 1 | 0 |
| v11_14（2 回の stress 合計） | 100,002 | 100,002 | 0 |

### 3.3 冗長処理・診断の整理

- `reader.join()` 後の `v11WaitFor(readerDone)` を削除した。join が完了を保証する。
- 未使用の `guardHeld` を削除した。
- `V11Payload::seq` は読み書きに使っていないため削除した。`magic` だけを
  `std::atomic<uint64_t>` とし、deleter は release、reader は acquire。
- `v11WaitFor()` の戻り値を全て確認し、タイムアウトを `handshakeTimeout` として
  失敗診断に含めた。
- 各フラグの役割（登録・解放・close・再取得・quarantine・read・exit）を
  コメントで明示した。

### 3.4 ストレステスト

前ラウンドで削除されていた 50,000 回の反復テストを、**同じ反復数・同じ合格条件**で
復元した。

- unprotected: `detections > 0`
- protected: `detections == 0`、`enterFail == 0`、`reclaims > 0`
- marker は atomic 化し、payload は ledger で最後に物理 free する。

実行結果（3 回）:

| 回 | unprotected detections | protected detections | protected reclaims | allocations / freed |
|---|---:|---:|---:|---:|
| 1 | 202 | 0 | 50,000 | 100,002 / 100,002 |
| 2 | 25 | 0 | 50,000 | 100,002 / 100,002 |
| 3 | 11 | 0 | 50,000 | 100,002 / 100,002 |

決定的テスト（v11_7/8、v11_13）と反復テスト（v11_14）は目的が異なるため、
両方を実行し、決定的テストの追加を反復検証の代替とは扱っていない。

### 3.5 全体の実行結果

| 検証 | 結果 |
|---|---|
| AudioEngineHarness（Release、`CONVOPEQ_SOURCE_ROOT` 設定） | 3/3 exit 0、`FAIL:` 0 |
| `ctest -R AudioEngineHarness`（最終コード） | PASS（127.81 s） |
| 全体 CTest | **94/94 PASS**（364.70 s）。初回の最終実行では `TailLayerPerfTests` が外乱（wall/cpu > 1.25）で 1 件失敗し、単独再実行 PASS の後、負荷を排除した全体再実行で 94/94 |
| AudioEngine lint | exit 0 |
| atomic dot-call | 336 files、exit 0 |
| C1-C15 | PASS（manual checks pending=0） |
| `git diff --check` | exit 0 |

## 4. 変更ファイル

| ファイル | + / - | 内容 |
|---|---:|---|
| `src/audioengine/SessionInitRetryPolicy.h` | +90 / -16 | Task 1A 不変条件、Task 1B wildcard 解除（前ラウンド分を含む） |
| `src/tests/C09S7PurePolicyTests.cpp` | +182 / -0 | RB-44、RB-42 #6d/#6e |
| `src/tests/C09S7RetryPathRegressionTests.cpp` | +160 / -0 | E 節（Task 1A）、F 節（Task 1B） |
| `src/tests/C09S7DiagnosticLogTests.cpp` | +15 / -1 | B-4 の修正、B-4b |
| `src/tests/AudioEngineHarness/V11ReaderReacquireTests.cpp` | +813 / -46（timeout 追加是正を含む） | v11_13、RAII、50k stress 復元、timeout 経路修正 |
| `.github/workflows/sanitizer-ci.yml` | +31 / -12 | Task 2 fail-closed、Task 3 job 名と `-g`（前ラウンド分） |

## 5. commit / push

| commit | 内容 |
|---|---|
| `b59e637c` | `fix(retry): harden the failedKey and drain wildcard contracts` |
| `0e4f16e3` | `ci(tsan): fail closed on apt failure and align job names` |
| `a5982529` | `test(v11): make reclaim tests deterministic and clean up payloads` |
| `63912fe2` | `docs: record the PR #310 Task 1A and Task 4 follow-up` |
| `a34fc079` | `docs: record the PR #310 CI results` |

push 先: `gh`（`https://github.com/lonewolf-jp/ConvoPeq.git`）の
`integ/main-20261210`。`7d311726..a34fc079` の fast-forward で push 済み。
PR #310 の状態: OPEN / 非 Draft / MERGEABLE / 未 merge（head `a34fc079`）。
timeout 追加修正は未コミットであり、PR HEAD には含まれていない。

## 6. TSan / ASan / CI

ローカルでは TSan / ASan を実行していない（Windows の TSan 非対応、ASan は CI 構成）。
push `63912fe2` と `a34fc079` で起動した GitHub Actions の結果は次のとおり。

| Workflow / job | 結果 |
|---|---|
| Windows MSVC Build（Windows MSVC / Release） | success（ConvoPeq と AudioEngineHarness の Release ビルド） |
| Sanitizer CI / TSan 5 targets | success（5/5 targets、ISR semantic PASS、TSan 警告なし） |
| Sanitizer CI / TSan substrate harness | success（6 シナリオ race-free、positive control は exit 99 + data race 警告） |
| Sanitizer CI / ASan（`63912fe2`） | success（93/93 tests PASS、AudioEngineHarness 197.74 s、ASan エラーなし。job 1h32m） |
| Sanitizer CI / ASan（`a34fc079`） | success（93/93 tests PASS、AudioEngineHarness 203.31 s、ASan エラーなし。job 1h52m） |
| ISR Verification | success |
| ISR Authority Compliance v6.4 | success |
| audioengine-lint | success |
| list-compliance | success |
| CodeQL | success |
| 全体 | 7 workflows すべて success。required checks（Windows MSVC / Release、AudioEngine lint gate）も pass |

TSan 5-target の今回の M1 は
`n=90 max=5 us median=4 us p95=4 us (warmup max=6 us)` で、over-contract 分岐は
使われなかった（`m1_status=pass`）。これは今回の新しい測定値であり、過去に記録された
TSan 計装 M1 の p95 22 µs / 20 µs 契約超過を PASS へ読み替えるものではない。
非計装 Windows M1 の 29/30 も認定済みとして扱わない。

ASan は 93/93 tests PASS。`AudioEngineHarness` は ASan 下で 197.74 s で PASS し、
`v11_7/8`、`v11_13`、`v11_14` を含む V11 サブテストも実行された。ASan の
use-after-free / out-of-bounds エラーはログに無い。

## 7. 未解決・対象外

- TSan 計装下の M1 latency と非計装 Windows M1 の認定状態は今回の対象外。
- substrate の `-O1` / 後置 `-O3` 問題は変更していない。
- `win_job.py`、Phase B、Issue #309 / #311 / #312 は対象外。
- 既存の未追跡レビュー報告 `doc/work113/20261211-2125_PR310追加審査/` は
  破棄せず、そのまま残した。
- Task 1B / 2 / 3 / 5 は前ラウンドの内容を維持し、今回のラウンドでは変更していない。

## 8. 証跡

`doc/work113/20261212-1538_PR310追加是正/evidence/`（ローカル、git 管理外）

- `01_policy.diff`
- `02_pure_policy_tests.diff`
- `03_retry_path_tests.diff`
- `04_diagnostic_log_tests.diff`
- `05_workflow.diff`
- `06_v11_tests.diff`
- `07_old_header_check.txt`
- `08_unit_tests.txt`
- `09_harness_runs.txt`
- `10_ctest_final.txt`
- `11_gates.txt`
- `12_numstat.txt`
- `13_timeout_fix.diff`（v11_13 timeout 経路の追加修正、HEAD からの差分）
- `14_asan_a34fc079.txt`（a34fc079 の ASan 結果）


## 9. 追加是正（v11_13 タイムアウト経路、2026-12-12）

Owner 指摘の 3 点を修正した。変更は
`src/tests/AudioEngineHarness/V11ReaderReacquireTests.cpp` 内だけであり、
製品側（`EpochDomain` / `RCUReader` / `RCUReaderGuard`）は変更していない。
追加是正の開始 HEAD は `a34fc079`（docs-only）。修正は未コミットで、
worktree のみに存在する。commit / push は行っていない。

最新 head `a34fc079` の required checks（Windows MSVC / Release、
AudioEngine lint gate）は pass。ASan は docs-only commit に対して再実行中だが、
コードは `63912fe2` と同一であり、`63912fe2` の ASan は 93/93 PASS である。

### 9.1 handshakeTimeout の競合解消

`V11ReacquireResult::handshakeTimeout` を reader thread と main thread が
非 atomic に書いていた。v11_13 では関数ローカルの
`std::atomic<bool> handshakeTimeout` を両スレッドの唯一の共有タイムアウト状態とし、
`join()` 後に `r.handshakeTimeout` へ 1 回だけコピーする形にした。
same pattern があった positive / negative wave も同じく atomic 化した。

### 9.2 initialEnterOk の安全な取得

`firstReleased` の wait が成功した場合だけ `r.initialEnterOk` を読む。
タイムアウトした場合は reader thread の終了・`join()` 前に読まず、
main が観測した `initialEnterOk = false` を join 後に結果へ集約する。
`firstReleased` を立てない `dropFirstRelease` 経路を追加し、この分岐を
実際に実行できるようにした。

### 9.3 reacquireOk の安全な取得

`reacquireHeld` の wait が成功した場合だけ `r.reacquireOk` を読む。
タイムアウトした場合は join 前に読まず、main が観測した `reacquireOk = false`
を join 後に結果へ集約する。reader の close wait をタイムアウトさせる
`dropCloseSignal` 経路を追加した。

### 9.4 timeout 時の終了・join・cleanup

2 つの timeout 経路は、reader の待機状態が異なる。

- `dropFirstRelease`: reader は `firstReleased` を通知せず、`allowExit` を待つ。
  main は `firstReleased` の timeout 後に close せず、後始末として `closeDone` を
  設定するが、reader の解除は `allowExit` である。`drained` は main の後続処理用。
- `dropCloseSignal`: 最初の guard 解放後に `closeReaderRegistration()` を実行するが、
  `closeDone` を通知しない。reader の close wait が timeout し、main の
  `reacquireHeld` wait も timeout する。main は `drained` / `allowExit` で
  reader の後続を解除する。
- 通常経路: close 後に `closeDone` を通知し、quarantine/drain 後に
  `drained` / `allowExit` を通知する。

したがって「両経路が同じ `closeDone` / `drained` / `allowExit` の組み合わせで
解除される」とは説明しない。共通なのは、timeout 時に reader を待機から解放して
`join()` し、join 後に plain field を集約する点である。

`reader.join()` 自体は無期限待ちである。今回の有限 wait の経路では 3 回とも
正常終了したが、将来のあらゆる reader 処理に対して deadlock が存在しないことを
証明したものではない。`ledger.abandon()` は quarantine 残留時に物理 free を
中止する安全側の処理であり、今回の 3 回は残留が無かったが、すべての異常条件で
リークが発生しないと一般化はしない。

`v11_15` は 100 ms の短い timeout で `dropFirstRelease` と `dropCloseSignal` の
両方を実際に発生させる。

実行結果（3 回）:

```
v11_13: close/reacquire reclaim test: reacquire=ok,
        protected reclaims=0, after-release reclaims=1,
        allocations=1 freed=1, quarantine=0
v11_14: stress 50k: unprotected detections=15/11/15,
        protected detections=0, protected reclaims=50000/50000/49999,
        allocations=100002 freed=100002
v11_15: timeout cleanup: firstRelease timeout=1, close timeout=1,
        allocations=2 freed=2, quarantine=0
```

3/3 exit 0、`FAIL:` 0。`ctest -R AudioEngineHarness` も
**PASS（149.60 s）**。v11_14 の試行回数・判定条件は変更していない。
修正後の AudioEngine lint、atomic dot-call（336 files）、C1-C15、
`git diff --check` も PASS。

### 9.5 証跡一覧の整合

evidence に `10_ctest_final.txt` を追加し、報告書の一覧と実ファイルを一致させた。
同ファイルは **timeout 修正前**の全体 CTest 94/94（364.70 s）のログである。
修正後は `AudioEngineHarness` を `ctest -R` で再実行して PASS を確認した。
全体 CTest を 10 回繰り返したという主張はしない。

### 9.6 制約

TSan 5-target CI は `AudioEngineHarness` の v11_13 timeout 経路を直接実行しない。
したがって TSan 5/5 PASS を今回のデータ競合修正の証明には流用しない。
今回の証明は、共有状態のコード監査（atomic 化、wait 成功時だけの読み取り、
join 後の集約）と、`v11_15` による実 timeout 経路の実行である。


## 10. Owner 追加承認と ASan 結果（a34fc079）

### 10.1 Task 4 の完了承認

Owner は Task 4 の timeout／データ競合修正を技術的に完了として承認した。
承認範囲は Task 4 の完了認定と、今回の同期・cleanup 設計の今後の改修への採用である。
commit / push / PR #310 の merge は今回の承認に含まれていない。

### 10.2 RelWithDebInfo ASan（MSVC, /MD）の結果

- 対象 SHA: `a34fc07924fc16727b7698a483da820f7b015cb1`
- Workflow: Sanitizer CI（run `48956300534`）
- Job: RelWithDebInfo ASan (MSVC, /MD)（job `150574990906`）
- 実行時刻: 2026-12-12T09:11:28Z → 2026-12-12T11:03:36Z
- 最終 conclusion: **success**
- テスト結果: **93/93 tests PASS**
- `AudioEngineHarness`: **Passed 203.31 s**
- `AddressSanitizer` のエラー: ログに無し

この ASan は HEAD `a34fc079` に対する結果であり、**未コミットの timeout 修正を
含まない**。timeout 修正を含む新しい HEAD に対する CI は未実行である。
したがって、この ASan 成功を timeout 修正の検証結果として扱わない。

### 10.3 作業ツリーの状態

| 種別 | ファイル |
|---|---|
| tracked modified | `src/tests/AudioEngineHarness/V11ReaderReacquireTests.cpp` |
| tracked modified | `doc/work113/20261212-1538_PR310追加是正/report.md` |
| untracked | `doc/work113/20261211-2125_PR310追加審査/report.md` |
| untracked | `doc/work113/20261212-1117_PR310実装/report.md` |

HEAD は `a34fc079`、remote の `integ/main-20261210` も `a34fc079` のままである。
commit / push / merge は行っていない。正本 worktree も変更していない。

## 11. Owner 承認後の commit / push（2026-12-12）

§9〜§10 は commit 前の記録である。本節が現在の状態を示す。

Owner は PR #310 の限定修正（SegFault `3319cd94`、`idleMirror=false` の明示指定、
Task 4 timeout 修正、必要なテスト・検証証跡）の commit/push を条件付きで承認した。
正本 worktree の製品コードは変更せず、PR review worktree の承認対象だけを commit した。

### 11.1 commit

| commit | 内容 | ファイル |
|---|---|---|
| `652c1b0b` | `fix(publish): default PublishDecisionSnapshot::idleMirror to false` | `src/audioengine/ISRRuntimePublicationCoordinator.h`（+1/−1） |
| `01989f2e` | `test(v11): bound the reacquire handshake and cover timeout cleanup` | `src/tests/AudioEngineHarness/V11ReaderReacquireTests.cpp`（+129/−41） |

- `3319cd94` は `a34fc079` の ancestor であり、PR #310 に既に含まれる。
- 2 commit の合計は 2 ファイル、+130/−42。
- commit 前の `git status` / `git diff --stat` / 全文差分は
  `C:\Users\user\AppData\Local\Temp\opencode\pr310_precommit_state.txt` に保存した。
- 正本 worktree の製品コードは変更していない。`ISRRuntimePublicationCoordinator.h` は
  `7171da21` の状態に戻した。正本の未追跡監査報告は残している。

### 11.2 ローカル検証（commit 対象の内容）

- `AudioEngineHarness`（Release、review worktree）: exit 0、全 publish pipeline tests PASS。
  v11_13 / v11_14 / v11_15 の出力を確認。
- `C09S7ProducerContractTests`: 231 checks / 0 failure。
- `git diff --check`: PASS。
- ビルドは `C09S7ProducerContractTests` と `AudioEngineHarness` を Release で実行。

### 11.3 push と PR

- push: `a34fc079..01989f2e` → `gh` `integ/main-20261210`。
- PR #310: OPEN / 非 Draft / head `01989f2e`。
- merge は行っていない。

### 11.4 CI

`01989f2e` に対する GitHub Actions は 7 workflow すべて success だった。

| Workflow / job | 結果 |
|---|---|
| Windows MSVC Build | success |
| Sanitizer CI / RelWithDebInfo ASan (MSVC, /MD) | success（93/93 tests PASS、AudioEngineHarness 194.70 s、ASan エラーなし） |
| Sanitizer CI / TSan 5 targets | success（5/5 build・run、TSan 警告 0、ISR semantic PASS、M1 over-contract） |
| Sanitizer CI / TSan substrate harness | success |
| ISR Verification | success |
| ISR Authority Compliance v6.4 | success |
| audioengine-lint | success |
| CodeQL | success |
| list-compliance | success |

- Sanitizer CI の run ID: `48975844816`。
- TSan 5-target の job ID: `150636998185`。artifact `tsan-5targets-logs` の
  `tsan-summary.md` は warning logs 0 / warning lines 0 / data race lines 0 /
  ISR semantic PASS / M1 over-contract を記録している。
- ASan の job ID: `150636986707`。`93/93 Test ... Passed`、
  `AudioEngineHarness 194.70 sec`、`AddressSanitizer` のエラー行なし。

### 11.5 M1 性能契約

- 今回の CI（`01989f2e`）の TSan 5-target は
  `n=90 max=41 µs median=12 µs p95=17 µs`（warmup max 17 µs）で、
  max が 20 µs 契約を超過した（`m1_status=over-contract`、ISR semantic PASS）。
- Stage 3 の `max=37 µs p95=22 µs` とは別標本である。どちらも 20 µs 契約を
  満たさず、TSan M1 は未認定のままである。
- Windows 非計装 M1: 29/30、未認定。
- 閾値・標本数・warmup・判定条件は変更していない。
- TSan semantic PASS を M1 PASS と読み替えない。

### 11.6 未解決事項

- CI は 7 workflow すべて success（§11.4）。ASan 93/93、TSan 警告 0。
- PR #310 の merge は Owner の別途判断。
- Timer 2 経路の残余 UAF 対策は Issue #313 で独立管理し、PR #310 merge 後に
  独立ブランチ・PR として進める。
- M1 性能契約は未認定のまま。
