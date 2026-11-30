# 段階3修正3 報告 — 最終 manifest outcome の Engine／run／root 識別

- 実施日: 2026-11-27
- 対象: `C:\VSC_Project\integ\ConvoPeq`（branch `impl/per-entry-20261125`、HEAD `8a7f5fe3085a7302bfd72d54b3f9d8866ead8742`）
- 範囲: 段階3で実装した最終 manifest の結果管理と MainApplication の fallback 判定。段階4には着手していない。
- 実装は未コミット。live run・アプリ起動・ASIO・Stage B 再実行・commit・push・PR・merge はしていない。

## 1. 結論

最終 manifest の結果を **エンジン識別子（`engineInstanceId_`）単位**で保持するように変え、runId と root を併記した。参照も消去も ID 指定の 1 件だけを対象にするため、逐次でも並行でも結果が混同しない。gate 取得失敗は `attempted=false` / `written=false` / `failure="gate_unavailable"` として記録し、root は読まない（gate 無しで `evidenceRoot_` を触らない）。MainApplication は破棄前に控えたエンジン ID で outcome を取得し、runId と root の一致を確認したうえで fallback を判断する。fallback の出力先は、outcome が記録した root（無ければ既定 root）に合わせる。

追加した R3-28〜R3-32 は Release 270 checks・Debug 269 checks ですべて PASS。proof-scope は PASS（self-test 46/46）、Standard tier は 156 スクリプト・160 `[PASS]`・0 FAIL で PASS、Release CTest は 73/73。

前回報告から残る未達は変わらない。`check-audioengine-lint.ps1` 18 件と `check-src-atomic-dotcall.ps1` 81 件は既存の違反で FAIL のまま（今回の追加分は 0 件）。エンジン停止経路の `current_path()/evidence` 固定も範囲外として残した。live 実行はしていない。

## 2. 修正したファイル

| ファイル | 変更 |
| --- | --- |
| `src/audioengine/ISREvidenceExporter.h` / `.cpp` | `FinalManifestOutcome` を engine ID・runId・root・attempted・written・failure に拡張。`recordFinalManifestOutcome` / `peekFinalManifestOutcome` / `takeFinalManifestOutcome` / `clearFinalManifestOutcomesForTest` を追加（`std::map<uint64_t, …>` + mutex） |
| `src/audioengine/AudioEngine.Commit.cpp` | 終了時 manifest の成否を engine ID / runId / root 付きで記録。gate 取得失敗も失敗として記録（root は読まない） |
| `src/audioengine/AudioEngine.h` | 公開 `evidenceEngineInstanceId()`、gate の `failEnterForTest(count)` と `consumeFailNextEnterForTest()`、Engine 側 `failNextEvidenceGateEnterForTest(count)`（テスト縫い目） |
| `src/MainApplication.cpp` | 破棄前にエンジン ID を控え、破棄後にその ID の outcome だけを取得。runId / root の一致を検証し、fallback の出力先を run の root に合わせる。成否をログに残す |
| `src/tests/AudioEngineHarness/RetireLatencyReportTests.cpp` | R3-26 / R3-27 を ID 単位に更新、R3-28〜R3-32 を追加 |
| `doc/work113/20261127-0040_段階3修正3/` | 本報告 |

`.github/scripts/` は 1 文字も変更していない（`isr-verify-common.ps1` を含む）。

## 3. 設計上の判断

### 3-1. なぜ「結果の置き場」をキー付きにしたか

MainApplication が fallback を判断する時点（`mainWindow.reset()` の後）には、対象エンジンは既に破棄されている。したがって結果はエンジンの外に残す必要がある。前回は「直近 1 件」だったため、Engine A の成功が Engine B の結果として読まれ得た。

そこで、`engineInstanceId_`（エンジン生成時に一度だけ採番する既存 ID）をキーにした 1 エンジン 1 エントリの表にした。

- 記録は自分のキーだけを上書きする。並行終了でも相手のキーに触れない。
- 参照（peek）と取得（take）はキー指定の 1 件だけ。take はそのキーだけを消す。
- ID 0（未採番）は記録しない。

「グローバル変数に ID を足すだけ」では、1 件しか持てないため並行終了で上書きが起きる。キー付きにして初めて、A 成功・B 失敗の同時進行で両方が残る。

### 3-2. runId と root の照合

outcome には `runId = runtimeEvidenceRunId()` と `root = evidenceRoot_`（gate 保持中に読む）を入れる。MainApplication 側は次をすべて満たすときだけ「エンジンが書いた」と判定する。

1. outcome が存在する
2. `engineInstanceId == 破棄前に控えた ID`（かつ 0 でない）
3. `runId == runtimeEvidenceRunId()`（現在の run と一致）
4. `root` が空でなく、`artifactRoot()` と一致
5. `written == true`

**最終確認追記（2026-11-27）**: 上記 root 条件を fail-closed に統一し、`MainApplication.cpp` は `!outcome->root.empty() && outcome->root == defaultRoot` を要求する。Visual Studio 2026 Developer Command Prompt（x64）から Release `ConvoPeq` と `AudioEngineHarness` を再ビルドし、Release R3（270 checks / 0 failures）、proof-scope PASS、`git diff --check` exit 0 を再確認した。最初に Developer Command Prompt を初期化せず実行したビルドは標準ヘッダーを解決できず失敗したため、検証結果には含めない。

どれか欠ければ fallback を実行する。別 run / 別 root の結果を成功として流用しない。

### 3-3. gate 取得失敗

`exportFinalEvidenceManifestNonRt()` の `evidenceRootGate_.enter()` が false のとき、次を記録する。

- `attempted = false`（書込みを試みていない）
- `written = false`
- `failure = "gate_unavailable"`
- `root` は空のまま（**gate を取っていないので `evidenceRoot_` を読まない**。同期契約を破らない）
- `finalEvidenceManifestWritten_` は false

engine ID 付きで記録するので、他エンジンの成功結果は変わらない。MainApplication は `written=false` を見て fallback を実行する。root が空なので fallback 先は既定 root（live run では artifactRoot() = エンジンの root）になる。

### 3-4. fallback の出力先

`outcome->root` が空でなければその root、空なら `artifactRoot()`。live run ではエンジンも `artifactRoot()` を使うため一致する。テストのように root を差し替えた run では、記録された root に書くので別 root へは書かない。

fallback の成否は `EvidenceExporter::lastManifestWriteSucceeded()` で取り、ログに `engineId` / `outcome` の有無 / `engineWritten` / `runIdMatch` / `rootMatch` / `failure` / `root` / `ok|FAILED` を出す。成功時は「engine teardown が書いた」と engineId 付きで出す。

## 4. テスト（R3-26〜R3-32）

| ID | 内容 | 主な確認 |
| --- | --- | --- |
| R3-26 | API レベル: A 成功・B 失敗を別 ID で記録 | A の成功が B の失敗で変わらない。root も各 ID に紐づく |
| R3-27 | 実エンジン逐次: A 正常 root、B 書込み不能 root | A は manifest と retire report を書き runId が一致。B は書かない。A の outcome が残る |
| R3-28 | 実エンジン: A 成功後に B 失敗 | B の outcome が成功でない＝fallback を抑止しない。A の outcome が不変（root/runId/ID を比較） |
| R3-29 | **並行終了**: 2 エンジンを別スレッドで同時破棄、root は別、片方だけ成功 | 両者の outcome が互いに混同されない。成功側の root にだけ manifest がある |
| R3-30 | gate 取得失敗（`failNextEvidenceGateEnterForTest(2)` で enter を 2 回失敗） | `attempted=false` / `written=false` / `failure=gate_unavailable` / `root` 空。manifest 無し。fallback 可能。A の成功は不変 |
| R3-31 | runId と root を A/B で変える | 各 outcome が自分の runId / root を保持。A の outcome は現在 run にも B の root にも一致しない |
| R3-32 | 取得・消去の独立性 | A を take しても B は残る。B を take しても A は復活しない |

R3-30 は gate の `enter()` 自体を失敗させている（`AudioEngine` の終了処理が実際に通る経路）。outcome 関数を直接呼ぶだけのテストではない。終了処理は retire report と manifest で `enter()` を 2 回呼ぶため、失敗回数を 2 に指定している。

R3-29 は 2 つの `AudioEngineHarness` を別スレッドで同時に破棄する。両スレッドが揃ってから破棄を始めるよう、開始カウンタで同期している。

## 5. 検証結果

すべて今回の変更後に再ビルドしたバイナリで実行した。

### 5-1. ビルドとテスト

| 検証 | コマンド | 構成 | exit | 結果 |
| --- | --- | --- | --- | --- |
| ビルド | `cmake --build build --config Release --target AudioEngineHarness` | Release | 0 | 成功 |
| ビルド | `cmake --build build --config Debug --target AudioEngineHarness` | Debug | 0 | 成功 |
| ビルド | `cmake --build build --config Release --target ConvoPeq` | Release | 0 | 成功 |
| ビルド | `cmake --build build --config Release --target ISREvidenceExporterTests` | Release | 0 | 成功 |
| ビルド | `cmake --build build --config Debug --target ISREvidenceExporterTests` | Debug | 0 | 成功 |
| R3 | `build\Release\AudioEngineHarness.exe --retire-latency-report` | Release | 0 | 270 checks / 0 failures |
| R3 | `build\Debug\AudioEngineHarness.exe --retire-latency-report` | Debug | 0 | 269 checks / 0 failures |
| closure | `build\Release\AudioEngineHarness.exe --closure-evidence` | Release | 0 | PASS |
| exporter tests | `build\ISREvidenceExporterTests_artefacts\Release\ISREvidenceExporterTests.exe` | Release | 0 | ALL TESTS PASSED |
| exporter tests | `build\ISREvidenceExporterTests_artefacts\Debug\ISREvidenceExporterTests.exe` | Debug | 0 | ALL TESTS PASSED |
| CTest | `cd build; ctest -C Release --output-on-failure` | Release | 0 | 73/73（238.69 s） |
| CTest | `cd build; ctest -C Debug -R "RetireLatencyReport\|ISREvidenceExporterTests"` | Debug | 0 | 2/2 |

実行ファイル（今回のソースから再ビルド済み）:

| 実行ファイル | mtime | SHA-256（先頭 16） |
| --- | --- | --- |
| `build\Release\AudioEngineHarness.exe` | 2026-11-27 00:22:52 | `0c64ba6ca7a1590e` |
| `build\Debug\AudioEngineHarness.exe` | 2026-11-27 00:25:00 | `a48b7cbe86c035c2` |
| `build\ISREvidenceExporterTests_artefacts\Release\ISREvidenceExporterTests.exe` | 2026-11-27 00:29:35 | `1765a77587a50aa8` |
| `build\ISREvidenceExporterTests_artefacts\Debug\ISREvidenceExporterTests.exe` | 2026-11-27 00:29:42 | `cd8cd467ecd5f9b1` |
| `build\ConvoPeq_artefacts\Release\ConvoPeq.exe` | 2026-11-27 00:27:35 | `075dc58abfa4c71c` |

テスト用の cwd は `%TEMP%\opencode` とし、R3 自身の cwd 移動（fail-closed）もそのまま使った。CTest は `build` で実行した。

### 5-2. 静的契約・Standard tier

| 検証 | コマンド | exit | 結果 |
| --- | --- | --- | --- |
| proof-scope | `pwsh -NoProfile -File .github\scripts\isr-verify-proof-scope.ps1` | 0 | PASS |
| proof-scope self-test | `pwsh -NoProfile -File .github\scripts\test-isr-verify-proof-scope.ps1` | 0 | 46/46 |
| Standard tier | `pwsh -NoProfile -File .github\scripts\isr-run-tiered-verification.ps1 -Tier standard` | 0 | 156 スクリプト・`[PASS]` 160 行・FAIL 0 |
| audioengine-lint | `pwsh -NoProfile -File .github\scripts\check-audioengine-lint.ps1` | 1 | **FAIL 18 件（既存）** |
| atomic dot-call | `pwsh -NoProfile -File .github\scripts\check-src-atomic-dotcall.ps1` | 1 | **FAIL 81 件（既存）** |

Standard tier はリポジトリのコピー（`%TEMP%\opencode\tier-tree`）で実行した。tier 内の検証と seed が `evidence/` を書き換えるため、リポジトリの `evidence/` を守るためである。**tier の PASS は seed 証跡の上での PASS で、runtime 実測の PASS ではない。**

FAIL 2 件の内訳（今回追加したコードの違反は 0 件）:

- lint 18 件: `RetirePerEntryRecorder.h`（11）、`AudioEngine.Timer.cpp`（2）、`DeferredDeletionQueue.h`（2）、`AudioEngine.Commit.cpp:1246/1250`（2、既存の flush guard の const_cast）、`ClosureEvidenceTests.cpp`（1）。
- dot-call 81 件: `RetirePerEntryDump.cpp`、`RetirePerEntryRecorder.h`、`DeferredDeletionQueue.h` の 3 ファイル（段階1の per-entry 計測の既知の残件）。

### 5-3. Evidence / Retire 系

fixture は一時ディレクトリのコピー（`%TEMP%\opencode\r3gates\gate*`）。

| 条件 | exit | 結果 |
| --- | --- | --- |
| consistency（C1-C7） | 0 | PASS |
| v7 / `withinThreshold=false` | 1 | FAIL `Retire latency threshold exceeded`（意図どおり） |
| v7 / `withinThreshold=true` | 0 | PASS |
| provenance / placeholder あり | 1 | FAIL（placeholder は実測にできない） |
| provenance / retire + payload を実測 | 0 | PASS |
| safety-regression / `withinThreshold=false` | 1 | FAIL（p99 ratio 2 > 1.05） |
| safety-regression / `withinThreshold=true` | 0 | PASS |

v3 / v4 / v7 rt bridge / v10 等は Standard tier 内で実行され、すべて PASS（`%TEMP%\n_tier.txt`）。

## 6. 証跡の保全

| 対象 | 状態 |
| --- | --- |
| `C:\VSC_Project\isr-sandbox\stage2-live-20261126-01` | 変更なし。最新 mtime `2026-11-26 19:40:38` |
| repository `evidence/` | 今回の作業では変更なし。最新 mtime `2026-11-26 22:06:04`（前回の上書き分）。`retire_latency_report.json` 341 B・`2026-11-25 21:13:42`、`closure_graph.json` 425 B・`2026-11-26 10:51:02`、`evidence_manifest.json` 2197 B・`2026-11-26 10:51:02` のまま |
| `build\evidence\retire_latency_report.json` | 284 B・`2026-11-23 20:01:55`・SHA-256 先頭 `4ab6d1de…` のまま（Release 通常経路は書かない） |
| `Testing/Temporary/` | **今回 1 点だけ更新した。** 誤ってリポジトリルートで `ctest -C Debug` を実行し、`CTestCostData.txt` と `LastTest.log` の mtime が `2026-11-27 00:36:15` になった。内容は「No tests were found!!!」のままで、削除・整理はしていない。以後は `build` で実行している |

## 7. 未解決・未検証

- live 実行をしていない。MainApplication の fallback 分岐（engine 結果の照合、fallback 先 root の選択、ログ）はコードと API テスト（R3-26〜R3-32）で確認したが、実際の live 終了処理を通してはいない。
- エンジン停止経路の `current_path()/evidence` 固定が残る（`ISRShutdown::emitShutdownTrace`、`ISRHB.cpp:158`、`AudioEngine.Processing.ReleaseResources.cpp:965`、`ISRShutdown.cpp:319`）。3-2 の対象外。
- `check-audioengine-lint.ps1`（18 件）と `check-src-atomic-dotcall.ps1`（81 件）は今回も FAIL。既存の違反で、条件は緩めていない。
- Standard tier の PASS は seed 証跡上。runtime 実測の PASS は 50 ms 超過が残るため成立しない。
- Debug 構成の `buildMode` は `CI` のまま（既存挙動）。Debug フィルタ分岐自体は実行されていない。
- `processToken` を持たない旧世代 artifact は `runId` だけで判定する（判別限界）。
- TSan は MSVC で実行できない。ASan と反復ストレスも今回は実施していない。
- 今回の outcome 表はプロセス内のメモリに残る。live 以外の run ではエンジンが記録しないため増えないが、明示的な全件消去はテストと異常系の後始末用に限っている。

## 8. 再現手順

```
# ビルド（MSVC 環境を用意してから）
cmake --build build --config Release --target AudioEngineHarness ISREvidenceExporterTests ConvoPeq
cmake --build build --config Debug   --target AudioEngineHarness ISREvidenceExporterTests

# R3（自身で一時 cwd へ移る）
build\Release\AudioEngineHarness.exe --retire-latency-report
build\Debug\AudioEngineHarness.exe   --retire-latency-report

# 全テスト（必ず build で実行する）
cd build
ctest -C Release --output-on-failure
ctest -C Debug -R "RetireLatencyReport|ISREvidenceExporterTests" --output-on-failure

# 静的契約
pwsh -NoProfile -File .github\scripts\isr-verify-proof-scope.ps1
pwsh -NoProfile -File .github\scripts\test-isr-verify-proof-scope.ps1

# Standard tier（evidence を守るためコピーで実行する）
pwsh -NoProfile -File .github\scripts\isr-run-tiered-verification.ps1 -Tier standard
```
