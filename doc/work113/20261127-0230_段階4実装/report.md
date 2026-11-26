# 段階4 実装報告 — payload_tier_report.json 実測 producer

- 実施日: 2026-11-27
- 作業ツリー: `C:\VSC_Project\integ\ConvoPeq`（branch `impl/per-entry-20261125`）
- 設計: `doc/work113/20261127-0250_段階4設計v21/design.md`（v2.1 確定版）
- live run・アプリ起動・ASIO・Stage B 再実行・commit・push・PR・merge は実施していない。

## 1. HEAD とブランチ

| 項目 | 開始時 | 終了時 |
| --- | --- | --- |
| HEAD | `7a69cdbbe3dd6a4f167533aadc4e82673bed07bb` | `7a69cdbbe3dd6a4f167533aadc4e82673bed07bb` |
| branch | `impl/per-entry-20261125` | `impl/per-entry-20261125` |

基準 HEAD と一致しており、Stage4 の前提は変わっていない。作業中に別の変更は取り込んでいない（commit もしない）。

## 2. Git status

### 2.1 開始時（21 行）

```
M AGENTS.md
?? doc/work113/20261125-2256_b案設計v3/ … 20261127-0145_段階4v2レビュー/   （未追跡 20 ディレクトリ）
```

`AGENTS.md` の変更は本作業より前から存在する（本作業では触れていない）。未追跡は過去の設計資料と報告のみ。

### 2.2 終了時

変更（追跡ファイル）。

| ファイル |
| --- |
| `.github/scripts/isr-verify-v4.ps1` |
| `.github/scripts/isr-verify-v9.ps1` |
| `.github/scripts/isr-seed-evidence.ps1` |
| `.github/scripts/isr-generate-runtime-evidence.ps1` |
| `.github/scripts/isr-run-runtime-evidence.ps1` |
| `CMakeLists.txt` |
| `src/audioengine/AudioEngine.h` |
| `src/audioengine/AudioEngine.Commit.cpp` |
| `src/audioengine/AudioEngine.CtorDtor.cpp` |
| `src/audioengine/ISREvidenceExporter.cpp` |
| `src/audioengine/ISRRuntimePublicationCoordinator.h` |
| `src/audioengine/ISRRuntimePublicationCoordinator.cpp` |
| `src/tests/AudioEngineHarness/PublishPipelineIntegrationTests.cpp` |
| `src/tests/AudioEngineHarness/RetireLatencyReportTests.cpp` |
| `src/tests/ISREvidenceExporterTests.cpp` |

新規。

| ファイル |
| --- |
| `src/audioengine/ISRPayloadTierEvidence.h` |
| `src/audioengine/ISRPayloadTierEvidence.cpp` |
| `src/tests/AudioEngineHarness/PayloadTierEvidenceTests.cpp` |
| `.github/scripts/test-isr-verify-v4.ps1` |
| `.github/scripts/test-isr-verify-v9.ps1` |
| `doc/work113/20261127-0250_段階4設計v21/design.md` |
| `doc/work113/20261127-0230_段階4実装/report.md`（本報告） |

`git diff --stat` は 16 ファイル・737 追加・83 削除。`git diff --check` は exit 0。行末は `.gitattributes` に従う（`*.cpp/h/md` は LF、`*.ps1` は CRLF）。

`AGENTS.md` は開始時から `M` のままで、本作業では変更していない。

## 3. 変更ファイルと設計との対応

### 3.1 producer（新規 2 ファイル）

| 設計項目 | 実装 |
| --- | --- |
| 累積カウンタと固定長履歴の分離（§2.2） | `PayloadTierEvidenceRecorder`。集計は `std::atomic` の固定カウンタ、履歴は容量 512 の固定配列。飽和時は上書きせず `historyOverflowCount` を増やす。リング内容は JSON に出さない（集計値が正） |
| `aggregateValidation` の内訳（§2.3） | `descriptorCount` / `evaluated` / `notEvaluated` / `accepted` / `rejected` / `skippedEmptyTopology` / 5 種類の理由別カウンタ |
| 計数式（§2.3） | `rtLocalLeaks = rejectedRtLocalLeak + nodeTierScan.rtLocalOnlyCount`、`violations = rejected + forbiddenCount + invalidCount + rtLocalOnlyCount`。JSON 生成時に計算する |
| family は 3 種類・publish 数で数える（§2.4） | enum 添字の固定 3 カウンタ。`observations` は role を含む publish 回数。観測 0 の family は出力しない |
| 保存則（§3.4 の 1〜7） | `payloadTierEvidenceCountersConsistent()` に 7 条件。`historyOverflow` は条件に含めない |
| status / measurementComplete（§3.3） | `generated` + true、または `not_measured`（`no_topology_published` / `observation_incomplete`）。`generated` + false は出さない |
| 原子的書込み | temp → サイズ検査 → rename。失敗時は temp と既存 artifact を削除 |
| 時刻基準（§2.1） | `convo::isr::evidenceNowNs()`（steady clock） |

### 3.2 詳細 precheck（coordinator）

- `RuntimeIntentCoordinator::PrecheckResult`（`closureValidated` / `closureValid` / `tierEvaluated` / `tierRejectReason` / `allowed`）と `precheckPublishDetailed()` を追加した。
- `precheckPublish()` は詳細版を呼ぶ互換 wrapper にした（判定回数は 1 回のまま）。
- `AudioEngine::precheckRuntimePublicationDetailed()` を追加し、`runPublicationPrecheckNonRt()` から記録する。

### 3.3 観測点（設計 §4.2 / §4.3）

| 観測 | 位置 |
| --- | --- |
| 空トポロジ | `runPublicationPrecheckNonRt` の早期 return 直前。`skippedEmptyTopology` のみ増やす |
| aggregate | `precheckRuntimePublicationDetailed` の直後。walker と precheck 内 validator の結果が食い違えば `observationFailures` を増やす |
| family / node tier | `noteClosureEvidenceDescriptorNonRt` の `makeClosureDescriptorFromWorld()` 直後（pending slot の flush 時ではない） |
| 観測機会の喪失 | 同関数で ticket 0 かつトポロジありのとき `observationSkipped` |
| 観測失敗 | descriptor 構築例外、空 descriptor、role 数と node 数の不一致、tier の重複矛盾 |

`makePayloadTierPublishedObservation()` は world の topology から role の有無を決め、descriptor の node から tier を読む。role 数と node 数が一致しないときは tier を割り当てず観測失敗にする（推測しない）。

### 3.4 出力経路（設計 §4.5）

- `emitFinalPayloadTierEvidenceNonRt()` を新設。gate を自分で取得し、保持中に `writePayloadTierEvidenceNonRt()` を呼ぶ。
- `~AudioEngine` の順序は `drainAll` → `emitFinalRetireEvidenceNonRt` → `emitFinalPayloadTierEvidenceNonRt` → `dumpAll` → `exportFinalEvidenceManifestNonRt`。
- 定期出力は `AudioEngine::emitDebugEvidenceArtifactsNonRt()` の「証跡有効」分岐で `debugRuntime_.emitCIArtifacts()` の直後に置いた。`emitCIArtifacts()` 自身の Release 早期 return を通過した側だけが実行され、通常 Release では述語で止まる（設計の意図と同じ条件）。
- RT callback へは何も足していない。記録 API は atomic 加算のみで、ロックも確保もしない。

### 3.5 Exporter（設計 §5）

- `artifactSource("payload_tier_report.json")` を `ci` → `runtime`。
- Debug allowlist に payload を追加（R3-18 の期待値も反転）。
- producer 所有 artifact として、既存ファイルの `runId` / `generatedAtNs` / `provenance` を補わない（retire report と同じ分岐に統合）。
- 照合は `assessProducerOwnedArtifact()`（旧 `assessRetireLatencyArtifact` を改名）を共有。`processToken` は存在時のみ一致要求、`runId` は必須一致、欠落は fail-closed。
- ファイルが無い場合の placeholder は新 schema・`status=not_measured`・`measurementComplete=false`・`families=[]`・理由付きで書く。

## 4. ビルド

MSVC 環境（`vcvars64.bat`）を初期化して実行した。cwd は作業ツリー。

| コマンド | 構成 | exit |
| --- | --- | --- |
| `cmake --build build --config Release --target AudioEngineHarness` | Release | 0 |
| `cmake --build build --config Release --target ISREvidenceExporterTests ConvoPeq` | Release | 0 |
| `cmake --build build --config Debug --target AudioEngineHarness ISREvidenceExporterTests` | Debug | 0 |

エラーは 0。警告は既存の `STG9ReclaimAccountingTests.cpp` の C4834 が 2 件のみ。

## 5. C++ テスト

すべて cwd = `%TEMP%\opencode`（リポジトリ外）。

| 実行 | 構成 | checks | failures | exit |
| --- | --- | --- | --- | --- |
| `AudioEngineHarness.exe --payload-tier-evidence` | Release | 124 | 0 | 0 |
| 同 | Debug | 124 | 0 | 0 |
| `AudioEngineHarness.exe --retire-latency-report` | Release | 270 | 0 | 0 |
| 同 | Debug | 269 | 0 | 0 |
| `AudioEngineHarness.exe --closure-evidence` | Release | 336 | 0 | 0 |
| 同 | Debug | 336 | 0 | 0 |
| `ISREvidenceExporterTests.exe` | Release | 69 | 0 | 0 |
| 同 | Debug | 69 | 0 | 0 |
| `ctest -C Release`（cwd = `build`） | Release | 74/74 | 0 | 0（226.42 s） |
| `ctest -C Debug -R "PayloadTierEvidence\|RetireLatencyReport\|ISREvidenceExporterTests"`（cwd = `build`） | Debug | 3/3 | 0 | 0（17.37 s） |

新規テスト（P1〜P10）が検査する内容。

- P1 aggregate の保存則（空トポロジと closure 不正を tier 違反にしない）
- P2 理由別カウンタと `violations` / `rtLocalLeaks` の式
- P3 family role（active のみ、transition あり、二重計上なし、tier の対応）
- P4 topology 0 件の `not_measured`
- P5 不完全の fail-closed（role 未解決、tier 矛盾、保存則破綻、node 数不一致）
- P6 履歴リング飽和と累積カウンタの独立性（600 件で保持 512・溢れ 88・未測定にしない）
- P7 JSON 契約（旧 family を出さない、必須フィールド、不変条件）
- P8 原子的書込み（上書き、遮断時の stale 排除）
- P9 実エンジン統合（precheck、publish 観測、teardown の report、manifest の `measured=true`）
- P10 出力ポリシー（Release 通常経路は書かない／Debug・CI・force は書く）

P10 は Release 構成で「書かない」、Debug 構成で「書く」側を通したことをログで確認している（`NDEBUG` の有無で分岐が変わる）。

R3-30 の期待値だけを更新した。終了処理の gate 取得が retire report・payload report・manifest の 3 回になったため、失敗注入回数を 2 から 3 にした。gate 無しで manifest を書かないという検査内容は変えていない。

`ISREvidenceExporterTests` には producer 所有の回帰を 10 件追加した（同一 run の実測、別プロセスの token で `stale_process_token`、別 runId で `run_id_mismatch`、runId を上書きしない、metadata を後付けしない、source が runtime）。

## 6. 検証器 v4 / v9

### 6.1 契約

| 検証器 | 契約 |
| --- | --- |
| v4 | `status` は `generated` / `ok`。必須 family は `activeNode`。`transitionObserved` により fading / transition を双方向で要求。未知 family・未知 tier・`retireSlot`・`MutableAuthority`・`RTLocalOnly`・`Forbidden`・`Invalid` を拒否。`violations` は必須の非負整数で 0 を要求。`topologyPublishCount` と family observations の整合を検査 |
| v9 | manifest 非依存。`status=generated`、`measurementComplete=true`、`violations==0`、`rtLocalLeaks==0`。`descriptorCount == evaluated + notEvaluated`、`evaluated == accepted + rejected`、`rejected == 理由別合計`、`rtLocalLeaks` と `violations` の式、family 合計と `nodeCount` の一致を検査 |

v9 は「式の整合」を先に、「0 であること」を後に判定する。順序を入れ替えても合格条件は同じで、緩和ではない（不一致のときに原因が式の破綻か実測違反かを区別できるようにするため）。

v4 の規則 4（transitionNext があるなら fadingNode もある）は規則 2／3 に包まれるため、fixture では単独に発火しない。防御的検査として残している。

### 6.2 self-test

| 実行 | cwd | ケース | exit |
| --- | --- | --- | --- |
| `test-isr-verify-v4.ps1` | `%TEMP%\opencode` | 18（PASS 3 / 拒否 15） | 0 |
| `test-isr-verify-v9.ps1` | `%TEMP%\opencode` | 15（PASS 1 / 拒否 14） | 0 |

self-test は一時ツリーに `isr-verify-common.ps1` と対象検証器を複製して実行する。リポジトリの `evidence/` は触らない。gate registry へは登録していない。

### 6.3 seed / synthesis

| 対象 | 結果 |
| --- | --- |
| `isr-seed-evidence.ps1` → v4 / v9 | どちらも PASS（activeNode のみ、transitionObserved=false、不変条件充足） |
| `isr-generate-runtime-evidence.ps1` → v4 / v9 | どちらも FAIL（`status=not_measured`）。合成物を実測として通さない |
| `isr-run-runtime-evidence.ps1` | 構文検査 0 エラー。fallback は `provenance=synthesized` / `status=not_measured` を維持し、旧 family を出さない |

## 7. 静的契約

| 検証 | cwd | exit | 結果 |
| --- | --- | --- | --- |
| `isr-verify-proof-scope.ps1` | 作業ツリー | 0 | PASS |
| `test-isr-verify-proof-scope.ps1` | 作業ツリー | 0 | 46/46 |
| `isr-verify-gate-wiring.ps1` | 作業ツリー | 0 | PASS |
| `test-isr-verify-evidence-provenance.ps1` | `%TEMP%\opencode` | 0 | ALL CASES PASSED |
| `test-isr-verify-evidence-consistency.ps1` | `%TEMP%\opencode` | 0 | ALL CASES PASSED |
| `check-audioengine-lint.ps1` | 作業ツリー | 1 | 18 件（既存） |
| `check-src-atomic-dotcall.ps1` | 作業ツリー | 1 | 81 件（既存） |

lint と dot-call の内訳は作業前と同一（`RetirePerEntryRecorder.h` 11、`AudioEngine.Timer.cpp` 2、`DeferredDeletionQueue.h` 2、`AudioEngine.Commit.cpp` 2、`ClosureEvidenceTests.cpp` 1 / dot-call は 3 ファイル）。今回追加したコードの違反は 0 件で、条件は緩めていない。

`isr-verify-common.ps1`、`isr-verify-evidence-provenance.ps1`、`isr-verify-evidence-consistency.ps1`、
`isr-verify-proof-scope.ps1`、`isr-verify-validator-tiering.ps1` は変更していない。

## 8. 一時コピー上の Standard tier

| 項目 | 内容 |
| --- | --- |
| コピー元 | `C:\VSC_Project\integ\ConvoPeq`（src / .github / evidence / doc / storage とルート直下ファイル） |
| コピー先 | `%TEMP%\opencode\tier-tree-s4` |
| 除外 | `build` / `JUCE` / `.git` |
| 実行 cwd | `%TEMP%\opencode\tier-tree-s4` |
| コマンド | `pwsh -NoProfile -File .github\scripts\isr-run-tiered-verification.ps1 -Tier standard` |
| exit | 0 |
| 実行スクリプト数 | 156 |
| `[PASS]` 行 | 162 |
| 最終行 | `[PASS] tiered verification completed. tier=standard` |

個別の確認。

| 検証 | 結果 |
| --- | --- |
| `isr-verify-v4.ps1` | PASS（`payload tier family contract verified`） |
| `isr-verify-v9.ps1` | PASS（`payload tier aggregate contract verified`） |
| `isr-verify-v3.ps1` / v7 / v10 | PASS |
| `isr-verify-validator-tiering.ps1` | PASS（`violations=[]`、SLA は hbViolation / payloadMismatch とも withinSla=true、age 0.01 h） |
| `isr-verify-evidence-provenance.ps1` | PASS（seed mode） |
| `isr-verify-safety-regression.ps1` | PASS |
| `isr-verify-proof-scope.ps1` | PASS |

最初の tier 実行は、私のコピーに `.clang-tidy` が無かったため `isr-verify-clang-tidy-readiness.ps1` で停止した（exit 1）。ルート直下のファイルを追加して再実行し、上記の結果を得た。コード側の失敗ではない。

**tier の PASS は seed 証跡の上での PASS であり、runtime 実測の PASS ではない。** 実測 FAIL（50 ms 超過など）を合格に読み替えていない。

## 9. `generatedAtNs` の既知課題が結果に与えた影響

- producer は設計どおり `evidenceNowNs()`（steady clock）を使う。
- 今回の tier は seed 証跡（epoch ns）で実行したため、`isr-verify-validator-tiering.ps1` の SLA は withinSla=true（age 0.01 h）で PASS した。
- C++ runtime artifact の steady clock と同スクリプトの Unix epoch 解釈の不一致は未修正のまま残る。live run の証跡を直接このゲートに掛けると SLA breach になり得る（`hb_violation_report.json` も同じ）。
- これは Stage4 の実装範囲外の既知独立課題であり、今回の結果（tier PASS）を「不一致が解消した」と解釈してはならない。

## 10. 証跡の保全

| 対象 | 状態 |
| --- | --- |
| repository `evidence/` | 変更なし。33 ファイル、最新 mtime `2026-11-26 22:06:04`。`payload_tier_report.json` 673 B・`2026-11-25 21:13:42`・SHA-256 先頭 `dbb0a83e…` のまま。`retire_latency_report.json` 341 B、`closure_graph.json` 425 B、`evidence_manifest.json` 2197 B も不変 |
| Stage B sandbox `C:\VSC_Project\isr-sandbox\stage2-live-20261126-01` | 変更なし。最新 mtime `2026-11-26 19:40:38` |
| 保護ツリー `C:\VSC_Project\ConvoPeq` | 変更なし。HEAD `4d476d5c65261fd975de2606f4d8b5c843cd86e1` |
| `C:\VSC_Project\integ\ConvoPeq\Testing\`（リポジトリ直下） | **開始時は存在し、終了時は存在しない。** §12 に記載 |

## 11. 未解決・制約・追加対応候補

1. **live run をしていない。** MainApplication の fallback と実エンジンの manifest は API・統合テストで確認したが、実デバイスでの終了処理は通していない。
2. **`Testing/`（リポジトリ直下）が開始時と終了時で異なる。** 開始時は前回の誤実行による `CTestCostData.txt` / `LastTest.log`（mtime 2026-11-27 00:36）が存在した。終了時はディレクトリごと存在しない。今回 CTest は `build` でのみ実行し、`Testing` を対象にするコマンドは実行していない。`.github/scripts` にも当該ディレクトリを削除する処理は無い。原因を特定できなかったため、変更として扱わず記録する。
3. **`generatedAtNs` の steady clock / epoch 不一致**（§9）。全 C++ artifact 横断の独立課題。
4. **エンジン停止経路の `current_path()/evidence` 固定**（`ISRShutdown`、`ISRHB.cpp`、`AudioEngine.Processing.ReleaseResources.cpp`）。Stage4 の範囲外。
5. **lint 18 件 / atomic dot-call 81 件**は既存。今回の追加分は 0 件。
6. **Debug 構成の `buildMode` は `CI`** のまま（既存挙動）。Debug allowlist の追加は将来の Debug 構成に対する許可であり、現行 CI 構成での出力を保証するものではない。現行構成では強制証跡モードで実測を確認した。
7. **`processToken` を持たない旧 artifact** は runId 一致だけで実測と判定する（判別限界）。payload も同じ。
8. **履歴リングの内容は JSON に出さない。** `historyRetained` / `historyOverflowCount` のみ。詳細履歴が必要になった場合は schema 拡張が要る。
9. **closure evidence の登録が無いトポロジ付き publish** は `observationSkipped` として数え、`measurementComplete` は下げない（設計 §2.2 の限定列挙に従う）。skip が常態化する構成では観測が欠けるため、運用時は `observationSkipped` を監視する。
10. **active を持たないトポロジ publish**（fading のみ）が起きた場合、v4 の規則 1 により FAIL する。builder 上は起こり得る組み合わせだが、実運用では観測されていない。仕様どおりの挙動である。
11. 単体テストの P9 は `noteWorldForTest` で publish 観測を作るため、aggregate カウンタが 0 のままでも保存則は成立する。実経路の aggregate 記録は `runPrecheckForTest` で確認している。
12. TSan / ASan は今回実施していない（MSVC では TSan 不可）。

## 12. 再現手順

```
# ビルド（MSVC 環境を初期化してから）
cmake --build build --config Release --target AudioEngineHarness ISREvidenceExporterTests ConvoPeq
cmake --build build --config Debug   --target AudioEngineHarness ISREvidenceExporterTests

# C++ テスト（cwd はリポジトリ外）
build\Release\AudioEngineHarness.exe --payload-tier-evidence
build\Debug\AudioEngineHarness.exe   --payload-tier-evidence
build\Release\AudioEngineHarness.exe --retire-latency-report
build\Debug\AudioEngineHarness.exe   --retire-latency-report
build\Release\AudioEngineHarness.exe --closure-evidence
build\Debug\AudioEngineHarness.exe   --closure-evidence
build\ISREvidenceExporterTests_artefacts\Release\ISREvidenceExporterTests.exe
build\ISREvidenceExporterTests_artefacts\Debug\ISREvidenceExporterTests.exe

# CTest（必ず build で実行する）
cd build
ctest -C Release --output-on-failure
ctest -C Debug -R "PayloadTierEvidence|RetireLatencyReport|ISREvidenceExporterTests" --output-on-failure

# 検証器 self-test
pwsh -NoProfile -File .github\scripts\test-isr-verify-v4.ps1
pwsh -NoProfile -File .github\scripts\test-isr-verify-v9.ps1

# 静的契約
pwsh -NoProfile -File .github\scripts\isr-verify-proof-scope.ps1
pwsh -NoProfile -File .github\scripts\test-isr-verify-proof-scope.ps1
pwsh -NoProfile -File .github\scripts\isr-verify-gate-wiring.ps1

# Standard tier（リポジトリのコピー上で実行する）
pwsh -NoProfile -File .github\scripts\isr-run-tiered-verification.ps1 -Tier standard
```
