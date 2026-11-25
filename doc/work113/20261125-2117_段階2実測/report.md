# 段階2 — `closure_graph` 実測化の実装と 1 回目の実測（未達・承認待ち）

- 作業日時: 2026-11-25 21:17
- ブランチ: `impl/per-entry-20261125`、開始 HEAD `a5f3089c`、worktree clean、`git diff --check` clean
- 承認範囲: `.github/scripts/isr-run-runtime-evidence.ps1` に `--cli-ir sampledata/impulse.wav` を追加し、
  runtime evidence collector を 1 回実行して `closure_graph.json` の実測化を確認する
- 結果: **実装は完了。実測は 1 回実施したが `closure_graph.json` は未測定のまま（目標未達）**。
  原因は「`--cli-ir` 単独では IR ロード後に runtime publish が起きない」ことで、実測とコードで確認した。
  次に必要な変更（`--cli-rebuild` の追加）と追加 1 回の実測は**未承認**のため、ここで停止して判断を仰ぐ。

## 1. 作業開始前の状態

| 項目 | 値 |
| --- | --- |
| HEAD | `a5f3089c`（`docs: hand over the v6 completion with the next steps gated`） |
| ブランチ | `impl/per-entry-20261125` |
| worktree | clean（`git status --porcelain` 空） |
| `git diff --check` | clean |
| 保護ツリー | `C:\VSC_Project\ConvoPeq` は読み取りのみ（`git status` 196 エントリは既存の未コミットで不変） |
| Debug exe | `build/ConvoPeq_artefacts/Debug/ConvoPeq.exe`（73,633,792 B、2026-11-24 13:24） |
| IR | `sampledata/impulse.wav`（66,238 B）存在を確認 |

引き継ぎ報告書 `doc/work113/20261125-2059_引継ぎ/report.md` の HEAD 表記は `ae4b9f34` で、現 HEAD と
1 コミット分ずれている。これは**その報告書自身をコミットした `a5f3089c` によるもの**であり、
記載時点の値としては正しい。誤読を避けるため、同報告書に「執筆時 HEAD と本書のコミット」を追記した。

## 2. 実装（1 ファイル）

`.github/scripts/isr-run-runtime-evidence.ps1` の live 起動だけを変更した。

```diff
-$process = Start-Process -FilePath $exe -ArgumentList "--verify-runtime-evidence-live --cli-run --cli-exit-ms 3000" -PassThru -WindowStyle Hidden
+$irRelativePath = "sampledata/impulse.wav"
+$irAbsolutePath = Join-Path $repoRoot $irRelativePath
+if (-not (Test-Path -LiteralPath $irAbsolutePath)) {
+    throw "IR file for live runtime evidence was not found: $irAbsolutePath"
+}
+
+$liveArguments = "--verify-runtime-evidence-live --cli-run --cli-exit-ms 3000 --cli-ir $irRelativePath"
+$process = Start-Process -FilePath $exe -ArgumentList $liveArguments -WorkingDirectory $repoRoot -PassThru -WindowStyle Hidden
...
-    $process = Start-Process -FilePath $exe -ArgumentList "--verify-runtime-evidence" -PassThru -WindowStyle Hidden
+    $process = Start-Process -FilePath $exe -ArgumentList "--verify-runtime-evidence" -WorkingDirectory $repoRoot -PassThru -WindowStyle Hidden
```

- 維持したもの: `--verify-runtime-evidence-live`、`--cli-run`、`--cli-exit-ms 3000`。IR は 1 ファイル 1 回（reload 系は渡さない）。
- `-WorkingDirectory $repoRoot` を**両方の起動**に付けた理由: `--cli-ir` の相対パスは
  `juce::File::getCurrentWorkingDirectory()` 基準（`src/MainWindow.cpp:988-991`）、walker の出力先は
  `std::filesystem::current_path() / "evidence" / "closure_graph.json"`（`src/audioengine/ISRClosureGraphWalker.cpp:35-37`）
  であり、どちらもアプリの CWD に依存する。collector が見る `$evidenceRoot = <repo>/evidence` と一致させる。
- 変更していないもの: `-AllowSynthesis` の扱い、`runId` / `generatedAtNs` / `provenance` の扱い、
  per-run コピー、fallback（exporter-only）の条件と引数。
- 構文検査: `[Parser]::ParseFile` PASS（2,288 tokens）。`git diff --check` clean。

## 3. 実装前の解析（指示 §4 の 5 点）

| # | 確認項目 | 結果 |
| --- | --- | --- |
| 1 | IR ロードが `requestConvolverPreset()` に到達するか | **到達する**。`src/MainWindow.cpp:985-1011` が `--cli-ir` を CWD 基準で解決し、200 ms 遅延後に `audioEngine.requestConvolverPreset(irFile)`（1004 行）を呼ぶ。`cliAutomationCallbacksEnabled` は自動化フラグ検出時に true（633 行）、`--cli-ir` 自体も自動化フラグ（450 行） |
| 2 | IR ロードによって publish が発生する経路 | **発生しない（今回の実測で確定）**。`AudioEngine::requestConvolverPreset` → `uiConvolverProcessor.loadIR`（`AudioEngine.Parameters.cpp:212-215`）→ `ConvolverProcessor::loadIRImpl`（`LoadPipeline.cpp:245`）は convolver の状態を直接差し替えるだけで、`submitRebuildIntent` を呼ばない。rebuild を起こすのは `--cli-rebuild`（`MainWindow.cpp:1657-1680`、IR ロード後に 500 ms で `requestStructuredRebuildIntent`）だけ |
| 3 | publish → `runPublicationPrecheckNonRt` → walker の条件 | 経路は存在する。`AudioEngine.Commit.cpp:141` の precheck 内で `closureGraphWalker_.validateGraph(closure)`（316 行）が呼ばれ、`ISRClosureGraphWalker.cpp:24` が `emitClosureArtifact` を実行する。ただし `Commit.cpp:256-257` で `active / fading / transition` がすべて 0 なら早期 return し、emit しない |
| 4 | walker の出力先と collector の evidence | 一致させた（`-WorkingDirectory $repoRoot`）。walker は `current_path()/evidence/closure_graph.json`（`ISRClosureGraphWalker.cpp:35-37`）、collector は `<repo>/evidence` |
| 5 | exporter の `runId` / `generatedAtNs` 補完 | 維持されている。既存ファイルは上書きせず、欠けている `runId` / `generatedAtNs` だけを挿入する（`ISREvidenceExporter.cpp:552-559`、`withRuntimeMetadata` 120-152、`ensureArtifactRuntimeMetadata` 155-171）。実測でも placeholder に両方が入った |

## 4. 実測（1 回）

| 項目 | 値 |
| --- | --- |
| 実行日時 | 2026-11-25 21:13 |
| コマンド | `pwsh -NoProfile -File .github/scripts/isr-run-runtime-evidence.ps1 -AllowSynthesis` |
| 環境変数 | `ISR_REQUIRE_RUNTIME_EVIDENCE=1`、`CONVO_ISR_RUNTIME_RUN_ID=stage2-closure-20261125-a1` |
| 起動したアプリ | Debug exe 1 プロセス（PID 7492）。collector 全体で **7.9 秒**、アプリの実測区間は 4.80 秒（`startedAtNs` → `emittedAtNs`） |
| IR 引数 | live 起動に `--cli-ir sampledata/impulse.wav` が渡った（collector ログ 1 行目で起動引数を確認、`irLoaded=true` で実効を確認） |
| collector 結果 | rc 0、`[PASS] Runtime evidence collection completed`、fallback（exporter-only）は**未使用**、合成 placeholder の生成も **0 件**（`-AllowSynthesis` は渡したが必要なし） |
| 保存先 | `evidence/`（root）と `evidence/runs/stage2-closure-20261125-a1/evidence/`（28 ファイル） |

`live_runtime_evidence.json` の実測値: `engineInitialized=true`、`audioCallbackCount=566`、192 kHz / 1024 samples、
ASIO Voicemeeter Virtual ASIO、**`irLoaded=true`、`irLength=51794`**、`dutyRatio=0.628`。
IR のロードは実際に起きた（指示 §4-1 は満たされた）。

## 5. `closure_graph.json` の結果（未達）

root と per-run の両方が同じ内容で、**exporter の placeholder** である。

```json
{"artifact":"closure_graph.json","schema":"closure_graph_v1","status":"not_measured",
 "nodeCount":0,"edgeCount":0,"descriptorCoverageComplete":false,
 "externalMutableDependencies":0,"reason":"closure walker produced no report in this run",
 "provenance":"runtime","runId":"stage2-closure-20261125-a1","generatedAtNs":298867479934100}
```

| 確認項目 | 結果 |
| --- | --- |
| ファイル存在 | あり（ただし placeholder） |
| `provenance=runtime` | はい（exporter が自分の placeholder に付ける値） |
| `status` が `not_measured` でない | **いいえ**（`not_measured`） |
| `runId` が今回の runId と一致 | はい |
| `generatedAtNs` が正 | はい（298,867,479,934,100 ns = steady clock） |
| `nodeCount` / `edgeCount` | 0 / 0（walker 出力ではないため） |
| `descriptorCoverageComplete` | `false` |
| `externalMutableDependencies` | 0 |
| `validationErrors` | **存在しない**（placeholder に当該キーが無い） |
| manifest `artifactDetail.measured` | **`false`**（`reason=status_not_measured`、`provenance=runtime`） |

26 artifact のうち measured は 9（`mutation_fault_trace` / `hb_graph_trace` / `hb_violation_report` /
`retire_timeline` / `shutdown_trace` / `publication_failure_log` / `publication_progress_log` /
`deferred_health` / `live_runtime_evidence`）。

## 6. 検証器の結果（区別して報告）

`ISR_REQUIRE_RUNTIME_EVIDENCE=1`、runId は上記。

| 検証器 | rc | 理由 | 帰属 |
| --- | --- | --- | --- |
| `isr-verify-v3.ps1` | 1 | `Invalid value for 'status'. actual='not_measured' allowed='generated,valid,invalid'` | **closure_graph の placeholder が原因** |
| `isr-verify-v10-ownership-cycle.ps1` | 1 | 同上 | **closure_graph の placeholder が原因** |
| `isr-verify-evidence-provenance.ps1` | 1 | `Artifact is a placeholder (status=not_measured) and cannot satisfy the runtime evidence gate: closure_graph.json` | **closure_graph が原因** |

provenance の必須集合はこの run では `mutation_fault_trace` / `closure_graph` / `retire_timeline` /
`shutdown_trace` ＋（proofLevel=full）`hb_graph_trace` / `hb_violation_report` ＋（live）
`live_runtime_evidence` である（`isr-verify-evidence-provenance.ps1:123-139`）。**このうち未測定は
`closure_graph` だけ**で、`retire_latency_report` / `payload_tier_report` は `scenarioRun=false` のため
必須集合に入っていない。したがって 3 本の失敗はいずれも closure_graph に帰属し、他の未測定 artifact は
今回の必須集合では判定に影響していない。

**closure_graph が実測になったことと tier 全体が PASS することは別**であり、今回は前者も未達である。

## 7. 原因

`world_lifecycle_audit.json` は `publishedCount=1`、`recentRecords` は 1 件（`worldId=1`、`publishEpoch=1`、
`publishTimestampUs=298867450229` = 開始 +0.67 秒）。`publication_failure_log.json` の失敗 0、
`publication_progress_log.json` の `healthSnapshot` は `submitted=0 / published=0`。

- IR は +0.20 秒にロードされた（`irLoaded=true`）。
- しかし publish は 1 回だけで、`Commit.cpp:256-257` の早期 return 条件（active / fading / transition が
  すべて 0）に当たる world だったため `validateGraph` が呼ばれず、walker の出力が無い。
- `--cli-ir` の経路（`requestConvolverPreset` → `loadIRImpl`）は **rebuild を要求しない**。
  rebuild を起こす既存の仕組みは `--cli-rebuild`（`MainWindow.cpp:1657-1680`: IR ロード後の 500 ms で
  `requestStructuredRebuildIntent`）であり、IR を含む world を作り直して publish を発生させる。

## 8. 既存 evidence への非干渉

| 対象 | 確認 |
| --- | --- |
| `evidence/runs/stage1-v6-20261125/evidence/`（28 ファイル） | 実測前後で mtime・サイズのハッシュが一致（`852025a8d8417d9b`） |
| `evidence/runs/stage1-strict-20261125/` | 変更なし |
| 新規 run | `evidence/runs/stage2-closure-20261125-a1/` のみ追加 |
| root `evidence/` | collector の既存仕様どおり実行時に `*.json` を入れ替え（従来動作） |

## 9. Git 状態

| 時点 | HEAD | worktree | `git diff --check` |
| --- | --- | --- | --- |
| 開始 | `a5f3089c` | clean | clean |
| 実測後（本書執筆時） | `a5f3089c` | `.github/scripts/isr-run-runtime-evidence.ps1` のみ変更 | clean |

## 10. 次に必要なこと（承認待ち）

目標（`closure_graph` の実測化）には、live 起動に **`--cli-rebuild` を 1 つ追加**し、collector を
**もう 1 回**実行する必要がある。追加後の引数は次の形になる。

```
--verify-runtime-evidence-live --cli-run --cli-exit-ms 3000 --cli-ir sampledata/impulse.wav --cli-rebuild
```

- `--cli-rebuild` は「IR ロード後に構造 rebuild を強制する」既存フラグ（`MainWindow.cpp:1657`）で、
  IR reload storm でも追加シナリオでもない。
- 3000 ms の exit は IR + rebuild の最小値（`MainWindow.cpp:1692-1700` が 3000 を下限に設定）と一致する。
- 併せて `--cli-log-file <path>` を渡すと `[CLI] Deferred IR load` / `[CLI_IR] isIRLoaded` /
  `[CLI_REBUILD]` が残り、publish の発生を実行後に確定できる（今回はログを取っていないため、
  「どの publish が early return したか」は artifact からの推定に留まる）。
- 追加の実測は 1 回だけ行い、runId は新しいもの（例 `stage2-closure-20261125-b1`）を使う。

## 11. 残存リスク

1. `--cli-rebuild` を足しても publish が `validateGraph` に到達しない可能性がある（経路は
   `RuntimePublicationCoordinator` → bridge → precheck だが、rebuild の publish が coordinator を経由するかは
   実行ログでしか確定できない）。その場合はログで `[CLI_REBUILD]` と publish 段階を確認する。
2. 現行 Debug exe は 2026-11-24 13:24 のビルドで、per-entry 計測以降の `src/` 変更を含まない。
   `--cli-ir` / closure walker / live 証跡には影響しないが、他 artifact の内容は現行 src と一致しない。
3. `closure_graph` が実測になっても、`retire_latency_report` / `payload_tier_report` は producer 未実装の
   placeholder のままである（段階 3・4）。tier 全体の合格は今回の目的に含めない。
