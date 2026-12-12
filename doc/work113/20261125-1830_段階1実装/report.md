# 段階 1 実装 — runtime evidence 経路の修復（S1-1〜S1-5）

- 作業日時: 2026-11-25 18:30
- ブランチ: `impl/per-entry-20261125`（基準コミット `26c5b33f`、直前 `737d11c7`）
- 承認範囲: **S1-1〜S1-5 の実装と、アプリ起動を伴わない検証**（測定・E2E・gate 変更・Push・PR・merge は対象外）
- 計画: `doc/work113/20261125-1740_B11方針と計画/stage1_plan.md`

## 1. 結果

| 項目 | 状態 |
| --- | --- |
| S1-1 consistency 検査（C1〜C7） | 実装。strict 経路で有効（呼出しは既存の `isr-run-tiered-verification.ps1:186`） |
| S1-2 `-AllowSynthesis` の parameter 化 | 実装。既定は fail-closed |
| S1-3 `runId` の一致確認・不一致はエラー | 実装。`-Force` 上書きを廃止 |
| S1-4 `evidence/runs/<runId>/evidence` の作成 | 実装。copy で作成 |
| S1-5 `scenarioRun` の宣言責任と `scenarioId` | 実装（C6）。collector は true を書かない |
| 新規テスト | 15 ケース全 PASS |
| 既存テスト | provenance 12 ケース全 PASS、verifier selftest PASS |
| seed 経路 | smoke tier PASS（8.8 秒）、標準 tier の個別 16 本すべて PASS |
| ブランチ既存の失敗 | `check-src-atomic-dotcall.ps1` が 81 件で FAIL（**今回の変更とは無関係**。§6） |
| アプリ起動を伴う通し確認 | **未実施**（承認範囲外） |

## 2. 実装内容

### 2.1 S1-1 `isr-verify-evidence-consistency.ps1`（新規）

1 回の run の evidence ディレクトリを横断して読み、run の同一性と申告と実体の一致を検査する。`-EvidenceRoot` を必須引数に取り、`evidence_consistency_report.json`（`evidence_consistency_report_v1`）を書いて違反があれば exit 1。

| ID | 検査 | 実装 |
| --- | --- | --- |
| C1 | manifest の存在・schema・`generationMode=runtime` | `evidence_manifest_v1` と `runtime` を要求 |
| C2 | `runtimeRunId` が非空 | 空なら違反 |
| C3 | `measured=true` の申告が実体と一致 | `provenance=runtime` / `runId` 一致 / `generatedAtNs>0` / `status!=not_measured` を確認し、失敗理由（`file_missing` / `provenance_seed` / `run_id_mismatch(...)` 等）を列挙 |
| C4 | 全 artifact の `runId` が同一 | 混在を検出してファイル名と両方の値を出す |
| C5 | 合成物が実測を名乗らない | `synthesized=true` は `provenance=synthesized` かつ `status=not_measured` を要求 |
| C6 | `scenarioRun=true` の根拠 | `scenarioId` が非空で、`retire_latency_report.json` と `payload_tier_report.json` が実測であることを要求 |
| C7 | manifest の artifact 一覧と実ファイルの一致 | 両方向の差分を列挙（`evidence_manifest.json` と `evidence_consistency_report.json` は除外） |

設計上の判断（計画どおり）:

- `isr-verify-common.ps1` は変更していない。パス解決がスクリプト位置基準で `-EvidenceRoot` を受け取れず、200 本超の呼出し元に波及するため。
- `measured` 規則の二重実装による乖離は、同じフィクスチャを provenance 検証器と本スクリプトの両方に通す T11 で検出する。
- `scenarioRun=false` で scenario artifact が実測でも違反にしない（実行の有無と実測の可否は独立）。

**strict 経路での有効化**: `isr-run-tiered-verification.ps1:185-186` は `evidence/runs/<runId>/evidence` を渡して本スクリプトを呼ぶ。S1-4 がそのディレクトリを作るため、経路が成立する。呼出しの変更は不要だった（既存の配線がそのまま使われる）。

### 2.2 S1-2 `-AllowSynthesis`（`isr-run-runtime-evidence.ps1`）

- 先頭に `param([switch]$AllowSynthesis)` を置いた（従来は `param` が無く、`$args` に落ちて無効だった）。
- 欠落 artifact を先に列挙し、フラグが無ければ名前を並べて throw する（既定 fail-closed）。フラグがあるときだけ合成 placeholder を書く。
- 呼出し側（`isr-run-tiered-verification.ps1:184`）は `-AllowSynthesis` を残した。証跡が欠けた run でも manifest と理由を揃えて診断できるようにするため。

**あわせて直した点（条件 2「合成された証拠を検証合格として扱わない」の実現）**。fallback の合成物が「合格」を名乗っていた。

| artifact | 変更前 | 変更後 |
| --- | --- | --- |
| `shutdown_trace.json` | `verified=true`（status 無し） | `status=not_measured`、`verified` を削除 |
| `retire_latency_report.json` | `withinThreshold=true`（status 無し） | `status=not_measured`、`withinThreshold` を削除 |
| `hb_graph_trace.json` / `retire_timeline.json` / `runtime_budget_report.json` / `recovery_trace.json` / 未知 schema | status 無し | `status=not_measured` |
| `retire_timeline.json` の schema | `retire_timeline_v1` | `retire_timeline_v2`（provenance 検証器の期待と一致） |

これは実測で効果を確認した。変更前の合成物は `isr-verify-v6.ps1`（`verified`）と `isr-verify-v7.ps1`（`withinThreshold`）を**通っていた**。変更後は合成物では両方が「必須フィールド欠落」で落ち、実測値を持つ artifact では通る（§4.4）。

### 2.3 S1-3 `runId`（`isr-run-runtime-evidence.ps1:399-410`）

| 状態 | 動作 |
| --- | --- |
| `runId` が無い / 空 | `runtimeRunId` を補完 |
| 一致 | 何もしない |
| 不一致 | `Artifact runId mismatch: <name> artifactRunId=<a> runtimeRunId=<b>` で throw |

`provenance` は引き続き触らない。`generatedAtNs` は欠落時のみ補完。

### 2.4 S1-4 per-run ディレクトリ（`isr-run-runtime-evidence.ps1:422-428`）

manifest を書いた後に `evidence/runs/<runtimeRunId>/evidence/` を作り、`evidence/*.json` を **copy** する。`evidence/` 直下は既存の検証器が読むため move しない。`Get-ChildItem` は非再帰なので、次 run 冒頭の `evidence/*.json` 削除で `runs/` は消えない。`evidence/` は `.gitignore:133` で無視されるためリポジトリには入らない。

### 2.5 S1-5 `scenarioRun`（`isr-run-runtime-evidence.ps1:270-277`、C6）

collector は「manifest に無ければ false を補完する」ままで、true を書かない。コメントで宣言責任を明記した。`scenarioRun=true` の根拠として `scenarioId`（任意フィールド）を要求し、根拠と実測 artifact の両方が無ければ違反にする。現時点で `scenarioId` を書く主体はいないため、strict 経路では `scenarioRun=false` のままである。

## 3. 計画からの差分

いずれも**承認範囲内**（S1-2 の「合成された証拠を合格にしない」の実現）と判断した。仕様の変更ではない。

1. fallback の合成物に `status=not_measured` を全件付与（計画の C5 は `status=not_measured` を要求しており、fallback 側がそれに従っていなかった）。
2. 合成物から `verified` と `withinThreshold` を削除（合格の主張を消す）。
3. `retire_timeline.json` の fallback schema を v1 → v2（provenance 検証器の期待と一致）。
4. `$checks` / `$violations` を `[ordered]@{}` に入れる際、`@($list)` ではなく `$list.ToArray()` を使った。PowerShell 7 で `@(List[object])` が `Argument types do not match` になる事象を実測したため（回避策として配列化）。

## 4. 検証結果

### 4.1 新規テスト（15 ケース）

`pwsh -NoProfile -File .github/scripts/test-isr-verify-evidence-consistency.ps1` → rc 0、`ALL CASES PASSED`。

| ケース | 期待 | 結果 |
| --- | --- | --- |
| T1 全 artifact が実測・runId 一致 | pass | exit 0 |
| T7 `scenarioRun=false` で scenario artifact が実測 | pass | exit 0 |
| T10 `shutdown_trace_v4` | pass | exit 0 |
| T12 未知 schema が実測 | pass | exit 0 |
| T2 別 run の artifact 混在 | reject | exit 1 |
| T3 `measured=true` だが seed | reject | exit 1 |
| T4 `synthesized=true` で実測を主張 | reject | exit 1 |
| T5 `scenarioRun=true` で `scenarioId` 無し | reject | exit 1 |
| T6 `scenarioRun=true` で scenario artifact 未測定 | reject | exit 1 |
| T8 manifest に無いファイル | reject | exit 1 |
| T9 空ディレクトリ | reject | exit 1 |
| T11a〜d provenance 検証器との判定一致 | 一致 | 4/4 一致 |

冪等性: 同じ evidence ディレクトリに 2 回続けて実行しても PASS（レポート自身を C7 から除外しているため）。

### 4.2 既存テスト

| 対象 | 結果 |
| --- | --- |
| `test-isr-verify-evidence-provenance.ps1` | rc 0、`ALL CASES PASSED`（**12 ケース**。従来の記録「13 ケース」は誤り。§7） |
| `isr-verify-verifier-selftest.ps1` | rc 0、`[PASS] verifier self-test passed`（新スクリプトが trivial 判定に当たらないことを確認） |

### 4.3 seed 経路（通常 PR CI）

| 対象 | 結果 |
| --- | --- |
| `isr-run-tiered-verification.ps1 -Tier smoke` | rc 0、8.8 秒、`[PASS] tiered verification completed` |
| `isr-verify-gate-wiring.ps1` | rc 0 |
| `isr-verify-evidence-provenance.ps1` | rc 0（seed モード） |
| `isr-verify-governance-consistency.ps1` / `-registries.ps1` | rc 0 / rc 0 |
| `isr-verify-validator-tiering.ps1` | rc 0 |
| `isr-verify-proof-scope.ps1` | rc 0 |
| `isr-verify-verifier-execution-layers.ps1` | rc 0 |
| `isr-verify-backlog-specfixed-residual.ps1` | rc 0 |
| `isr-verify-v3` / `v4` / `v6` / `v7` / `v9` / `v10-ownership-cycle` | rc 0（6 本とも） |
| `isr-verify-safety-regression.ps1` | rc 0 |
| `isr-verify-evidence-hierarchy.ps1` | 単独では rc 1（`pr_sla_report.json` 不在）。`isr-verify-pr-sla.ps1 -Tier standard -SoakMinutes 0` の後に rc 0。**実行順の依存であり、今回の変更による回帰ではない** |

`-Tier standard` の全体実行は行っていない。`check-src-atomic-dotcall.ps1`（standard の一員）がブランチ既存の 81 件で落ち、tier runner が最初の失敗で停止するため、全体を流しても意味のある結果にならない（§6）。

### 4.4 collector の動作（アプリを起動しないフィクスチャ）

実際のアプリは起動せず、`%TEMP%` に作ったフィクスチャリポジトリで collector（同一ファイル）を動かした。`build/` には .NET Framework の `csc.exe` でコンパイルした 5 KB のスタブ exe を置き、環境変数で manifest と artifact を書かせた。**アプリケーション（`ConvoPeq.exe`）は起動していない。**

| ケース | 条件 | 結果 |
| --- | --- | --- |
| A | artifact 1 件のみ、`-AllowSynthesis` なし | `Runtime evidence is missing required artifacts: ...`（9 件を列挙）で停止 |
| C | artifact の `runId` が別 run、`-AllowSynthesis` あり | `Artifact runId mismatch: closure_graph.json artifactRunId=another-run runtimeRunId=caseC` で停止 |
| B | artifact 1 件 + `-AllowSynthesis` | 成功。`evidence/runs/<runId>/evidence/` に 11 ファイル。consistency は **PASS**。合成された `shutdown_trace` で v6 は **FAIL**（`Missing required property 'verified'`）、合成された `retire_latency_report` で v7 は **FAIL**（`Missing required property 'withinThreshold'`） |
| legit | `retire_latency_report` / `shutdown_trace` / `retire_timeline` を実測相当で用意 + `-AllowSynthesis` | 成功。v6 **PASS**、v7 **PASS**、consistency **PASS** |

ケース B は「合成物が gate を通らない」ことの実測、ケース legit は「実測物は通る」ことの実測である。変更前はケース B で v6 と v7 が通っていた。

## 5. 検証コマンド（実行済み）

```powershell
pwsh -NoProfile -File .github/scripts/test-isr-verify-evidence-consistency.ps1      # rc 0
pwsh -NoProfile -File .github/scripts/test-isr-verify-evidence-provenance.ps1       # rc 0
pwsh -NoProfile -File .github/scripts/isr-verify-verifier-selftest.ps1              # rc 0
pwsh -NoProfile -File .github/scripts/isr-run-tiered-verification.ps1 -Tier smoke   # rc 0
```

`git diff --check` はクリーン。作業ツリーは S1 のコミット後に clean。

## 6. ブランチ既存の失敗（今回の変更とは無関係）

`check-src-atomic-dotcall.ps1` が **81 件**の違反で FAIL する。内訳は per-entry 計測の実装（`RetirePerEntryRecorder.h`、`RetirePerEntryDump.cpp`、`DeferredDeletionQueue.h` など）で、`firstScanTsNs` の CAS、`slotFree[i].compare_exchange_strong`、`recordingClosed.load`、`slot.publishedTsNs.exchange` などが直接 dot-call になっている。

- このスクリプトは `src/` だけを走査する。段階 1 は `src/` を一切変更していない（`git status` の変更は `.github/scripts` の 3 ファイルのみ）。
- したがって**ブランチに既存の失敗**であり、Push すると `list-compliance` が落ちる。修正は `src/` の変更になるため、今回の承認範囲外（別承認）。
- 計画書の「`check-src-atomic-dotcall.ps1` は 258 件の現状維持」という期待は誤りだった。258 件は PR #207 時点の別の状態で、現在のブランチは 81 件の違反で落ちる。

## 7. 記録の訂正

- `test-isr-verify-evidence-provenance.ps1` のケース数は **12**。`doc/work113/20261124-1330_B11実装/report.md` と AGENTS.md の「13 ケース」は誤り。今回の実行で 12 件すべて PASS することを確認した。
- 設計レビュー時の「collector が `scenarioRun` を false に固定」は誤り（既存値は保持）。設計レビュー報告書と AGENTS.md は既に訂正済み。

## 8. 残存課題

1. **アプリ起動を伴う strict 経路の通し確認**（`-RequireRuntimeEvidence` + Debug/強制証跡）。今回の承認範囲外。
2. **81 件の dotcall 違反**（ブランチ既存）。Push の前提として別承認で修正が必要。
3. `isr-generate-runtime-evidence.ps1` の fixture は `withinThreshold=true` のまま。collector が先に `evidence/*.json` を削除するため gate の結論には影響しないが、単独で実行すると v7 が通る余地が残る（残留）。
4. `scenarioRun=true` を宣言するシナリオ runner は未実装（段階 3）。
5. 実測 artifact の生成（`closure_graph.json` の実測化、`retire_latency_report.json` の emitter、`payload_tier_report.json`）は段階 2〜4。

## 9. 承認をお願いしたい事項

1. 段階 1 の実装内容（§2）と計画からの差分（§3）の承認。
2. §8-1 の通し確認（アプリ起動）を実施してよいか。実施する場合、`-RequireRuntimeEvidence` の run で `isr-verify-v7.ps1` と `isr-verify-safety-regression.ps1` が落ちることが想定される（方針 2 の帰結）。
3. §8-2 の 81 件を別課題として修正するか（`src/` の変更になるため別承認）。
