# 段階 1 の追試 — C4 の空 runId 対応と strict runtime evidence の通し確認

- 作業日時: 2026-11-25 19:40
- ブランチ: `impl/per-entry-20261125`（C4 修正コミット `6d8b1e3a`。strict 実行の前後で HEAD は不変）
- 承認範囲: ① C4 の空 `runId` 対応と回帰確認、② アプリ起動を伴う strict runtime evidence の通し確認 1 回
- 参照: `doc/work113/20261125-1830_段階1実装/report.md`（段階 1 本体）、`doc/work113/20261125-1740_B11方針と計画/stage1_plan.md`

## 1. 結果

| 項目 | 結果 |
| --- | --- |
| C4 の空 `runId` 対応 | 修正。`runId` プロパティを持ち値が空の artifact を違反にした |
| テスト追加 | T13（空 `runId`）を追加。16 ケース全 PASS |
| 既存テスト | provenance 12 ケース PASS、verifier selftest PASS |
| strict 通し確認 | **経路は成立**。collector → per-run 保存 → consistency（C1〜C7）まで PASS |
| 停止点 | `isr-verify-v6.ps1` が `shutdown_trace_v4` を `v1` 前提で拒否（**新規発見。gate 側の不整合**） |
| 合成 fallback | **未使用**（合成 WARN 0 件）。実測と合成が混ざっていない |
| Git 状態 | 実行前後で同一（`6d8b1e3a`、clean、`git diff --check` clean） |

## 2. C4 の修正

`isr-verify-evidence-consistency.ps1` の C4 は、`runId` プロパティが在っても値が空なら検査を飛ばしていた。これを違反にした。

```
if ([string]::IsNullOrWhiteSpace($artifactRunId)) {
    # runId を持つなら値が入っていなければならない。空は「別 run の混在」ではなく
    # 「識別子が欠けた証跡」であり、どちらも run の同一性を主張できない。
    $c4Failures.Add("$($file.Name) runId=(empty)") | Out-Null
    continue
}
```

違反メッセージも「空または不一致」と分かる形に変えた（`Artifact runId is empty or does not match runtimeRunId=...`）。

テスト `T13-empty-run-id` を追加した。`runId` を持ち値が空の artifact を置き、`measured=false` にして **C3 ではなく C4 だけが反応する**形にしている。実行結果は `bad.json runId=(empty)` で C4 のみが fail し、他の検査は pass することを確認した。

### 2.1 再検証

| コマンド | 結果 |
| --- | --- |
| `pwsh -NoProfile -File .github/scripts/test-isr-verify-evidence-consistency.ps1` | rc 0、**16 PASS / 0 FAIL**、`ALL CASES PASSED`（14.3 秒） |
| `pwsh -NoProfile -File .github/scripts/test-isr-verify-evidence-provenance.ps1` | rc 0、**12 PASS / 0 FAIL**、`ALL CASES PASSED`（8.7 秒） |
| `pwsh -NoProfile -File .github/scripts/isr-verify-verifier-selftest.ps1` | rc 0、`[PASS] verifier self-test passed`（0.7 秒） |

## 3. strict runtime evidence の通し確認

### 3.1 条件

| 項目 | 値 |
| --- | --- |
| 実行日時 | 2026-11-25 19:37 頃（所要 13.0 秒） |
| 実行 ID | `CONVO_ISR_RUNTIME_RUN_ID=stage1-strict-20261125` |
| コマンド | `pwsh -NoProfile -File .github/scripts/isr-run-tiered-verification.ps1 -Tier standard -RequireRuntimeEvidence` |
| 起動したアプリ | `build/ConvoPeq_artefacts/Debug/ConvoPeq.exe`（73,633,792 B、SHA-256 `aa10ebd940f1ec30…`、mtime 2026-11-24 13:24） |
| collector が使った引数 | `--verify-runtime-evidence-live --cli-run --cli-exit-ms 3000` |
| 終了コード | 1（後述の v6 で停止） |
| 実行前の Git | HEAD `6d8b1e3a`、`git status` clean |
| 実行後の Git | HEAD `6d8b1e3a`、`git status` clean、`git diff --check` clean |

Debug ビルドが選ばれたのは collector の仕様（`\Debug\` を含む exe を優先）による。Debug は 2026-11-24 のビルドで per-entry 計測より前だが、**段階 1 は C++ を変更していない**ため、証跡経路の確認には同じコードが動く。

### 3.2 経路の各段階

| 段階 | ログ | 判定 |
| --- | --- | --- |
| 証跡モード有効化 | `tier=standard strict runtime evidence mode enabled: runId=stage1-strict-20261125` | OK |
| アプリ起動 | `Strict runtime evidence mode: launching …\Debug\ConvoPeq.exe` | OK |
| live 証跡 | `Live runtime evidence collected (runId=stage1-strict-20261125)` | OK |
| collector 完走 | `[PASS] Runtime evidence collection completed (runId=stage1-strict-20261125)` | OK |
| run 単位の保存 | `[INFO] Per-run evidence copy: …\evidence\runs\stage1-strict-20261125\evidence` | OK |
| consistency 検査 | `[PASS] evidence consistency gate (C1-C7)` | **OK** |
| 既存 verifier | 18 本実行、`[PASS]` 20 行、`isr-verify-v6.ps1` で停止 | 期待どおり（§3.6） |

### 3.3 保存内容

`evidence/runs/stage1-strict-20261125/evidence/` に **28 ファイル**（26 artifact + manifest + consistency report）。

- 実測（`measured=true`）9 件: `mutation_fault_trace` / `hb_graph_trace` / `hb_violation_report` / `retire_timeline` / `shutdown_trace` / `publication_failure_log` / `publication_progress_log` / `deferred_health` / `live_runtime_evidence`
- 未測定（アプリが出した placeholder、`provenance=runtime` + `status=not_measured`）3 件: `closure_graph`（publish 無し）/ `retire_latency_report` / `payload_tier_report`
- 出所不明（`provenance` を書かない emitters の出力）14 件: 監査・teardown 系（`epoch_reclaim_audit`、`retire_latency_post_teardown`、`reader_registry_*`、`world_*` など）
- 内訳の合計: 9 + 3 + 14 = 26 artifact（manifest の `artifactDetail` と一致）
- **合成 fallback は 0 件**（collector の `[WARN] Synthesized placeholders…` が出ていない）。したがってこの run の artifact は実測またはアプリの placeholder であり、合成物は含まない。

consistency report の内容:

| 検査 | 結果 |
| --- | --- |
| C1 manifest | pass |
| C2 run 識別子 | pass |
| C3 実測の申告 | pass |
| C4 runId の一致（空も違反） | pass |
| C5 合成物の洗浄検出 | pass（合成物なし） |
| C6 scenario 宣言 | skip（`scenarioRun=false`） |
| C7 artifact 一覧と実ファイル | pass |

### 3.4 アプリが実際に観測した値

`live_runtime_evidence.json`:

| 項目 | 値 |
| --- | --- |
| engineInitialized | true |
| audioCallbackCount | 598 |
| sampleRateHz / blockSamples | 192,000 / 1,024 |
| deviceType / deviceName | ASIO / Voicemeeter Virtual ASIO |
| **irLoaded** | **false**（IR を渡していない） |
| audioSecondsProcessed / wallSeconds / dutyRatio | 3.189 / 4.791 / 0.666 |

`irLoaded=false` が `closure_graph.json` の placeholder の直接の原因である（publish が起きない）。段階 2 で `--cli-ir` を渡す根拠が実測で裏づけられた。

`shutdown_trace.json` は実測 emitter の **v4**（`phase=10 ShutdownComplete`、`healthState=Healthy`、`transitionViolations=0`、`sh3_pendingRetire=0`）。

`hb_violation_report.json` は実測の判定を含む。

| シナリオ | 結果 | 観測数 | 必要数 | 最大遅延 |
| --- | --- | ---: | ---: | ---: |
| forced_reorder | pass | — | — | — |
| epoch_lag | pass | — | — | — |
| **retire_delay** | **fail**（`latency_exceeds_threshold`） | 70 | 59 | **924.45 ms** |
| observe_race | pass | — | — | — |

経路別（runtime 段）: `sync` 1 件・`drain` 1 件（13.91 ms）・`drainAll` 63 件（0.26 ms）・**`queue` 68 件のうち 42 件が 50 ms 超**（最大 924.45 ms）。50 ms 基準が満たされていないことが、既存の判定器で実測として確認できた。

### 3.5 既存 verifier の結果（すべて `ISR_REQUIRE_RUNTIME_EVIDENCE=1`）

| verifier | rc | 理由 |
| --- | --- | --- |
| `isr-verify-v3.ps1` | 1 | `closure_graph.json` の `status=not_measured`（許容は generated/valid/invalid） |
| `isr-verify-v4.ps1` | 1 | `payload_tier_report.json` の `status=not_measured`（許容は generated/ok） |
| `isr-verify-v6.ps1` | 1 | **`shutdown_trace.json` が v4、期待は v1** |
| `isr-verify-v7.ps1` | 1 | `withinThreshold=false`（`Retire latency threshold exceeded`） |
| `isr-verify-v9.ps1` | 1 | `payload_tier_report.json` の `status=not_measured`（許容は generated のみ） |
| `isr-verify-v10-ownership-cycle.ps1` | 1 | `closure_graph.json` の `status=not_measured` |
| `isr-verify-safety-regression.ps1` | 1 | `publication latency p99 ratio regressed: current=2 threshold=1.05 baseline=1` |
| `isr-verify-evidence-provenance.ps1` | 1 | `closure_graph.json` が placeholder（`status=not_measured`） |

**閾値と検証条件は変更していない。** 上記は実測に対する現行 gate の判定である。

### 3.6 新しく分かった不整合（gate 側）

`isr-verify-v6.ps1` は `isr-verify-common.ps1` 経由で `shutdown_trace_v1` を単一 schema として要求する。一方、実測 emitter は **v4** を書く。B-11 A-2 で provenance 検証器は v1 と v4 の両方を許すよう直したが、**v6 は直っていない**。

これまでは strict 経路が consistency script の不在で手前で停止していたため、この不整合は表面化していなかった。段階 1 で経路が通るようになり、初めて実測の v4 に当たった。修正は gate の変更なので、今回の範囲外として報告する。

### 3.7 合成と実測の区別（今回の run）

| 種別 | 件数 | 見分け方 |
| --- | ---: | --- |
| 実測 | 9 | `provenance=runtime` かつ `status` が `not_measured` でない |
| アプリの placeholder | 3 | `provenance=runtime` かつ `status=not_measured`（`measured=false`） |
| 出所不明の emitter 出力 | 14 | `provenance` が無い（`measured=false`） |
| **合成 fallback** | **0** | `provenance=synthesized` かつ `status=not_measured`（今回は未使用） |

添付:

| ファイル | 内容 |
| --- | --- |
| `strict_run.log` | strict 実行の全出力（標準出力 + 標準エラー）。`.gitignore:38` の `*.log` により**未追跡**（Dropbox 配布物に含む） |
| `manifest_classification.json` | 26 artifact の実測 / placeholder / 出所不明の分類 |
| `verifier_results.json` | 8 本の verifier の終了コードと理由 |

## 4. Git 状態と変更ファイル

| 時点 | HEAD | `git status` | `git diff --check` |
| --- | --- | --- | --- |
| strict 実行前 | `6d8b1e3a` | clean | clean |
| strict 実行後 | `6d8b1e3a` | clean | clean |

strict 実行は `evidence/`（`.gitignore:133` で無視）だけを書き換え、ソース・スクリプト・文書には触れていない。

今回のコミット:

| SHA | 内容 |
| --- | --- |
| `6d8b1e3a` | C4 の空 `runId` 対応と T13 の追加（`.github/scripts` の 2 ファイル、+21 −2） |

## 5. 残る作業

1. **`isr-verify-v6.ps1` の v4 対応**（gate 変更。別承認）。provenance 検証器と同じく v1 と v4 の両方を許す形にするのが自然だが、`verified` の有無など v4 のフィールドをどう扱うかは設計判断が要る。
2. **段階 2**: `closure_graph.json` の実測化。`--cli-ir sampledata/impulse.wav` 等で publish を起こす（今回 `irLoaded=false` を実測で確認済み）。
3. **段階 3**: `retire_latency_report.json` の emitter。今回の実測値（`queue` 68 件中 42 件が 50 ms 超、最大 924.45 ms）から、`withinThreshold=false` が正しい出力になる。
4. **段階 4**: `payload_tier_report.json` の実測化と v4 の family 見直し（`retireSlot` の扱い）。
5. **別課題**: atomic dot-call 81 件（`doc/work113/20261125-1940_dotcall修正/report.md`）。
