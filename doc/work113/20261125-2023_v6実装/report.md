# `isr-verify-v6.ps1` の v1 / v4 両対応 — 実装と strict 再実行

- 作業日時: 2026-11-25 20:23
- ブランチ: `impl/per-entry-20261125`
- 実装の基準コミット: `00d3d76e`（設計反映コミット）
- 設計書の基準: `doc/work113/20261125-2030_v6設計/report.md` は `8ef8868c` 時点の実装を読んで書き、
  `00d3d76e` でコミットした。dot-call 計画書は `6d8b1e3a` 時点の code を読んでいる。
  **本書の実装は `00d3d76e` を起点とする。**
- 承認範囲: 設計書 `20261125-2030_v6設計` の仕様（v1 / v4 両対応、v4 の `transitionViolations` 明示検査、
  common の `-Schema` 複数値化）。`src/` と dot-call の変更は含まない。

## 1. 結論

| 項目 | 結果 |
| --- | --- |
| 実装 | `.github/scripts` の 3 ファイル（common / v6 / 新規テスト） |
| 専用テスト | **11 ケース全 PASS**（設計の T1〜T7 ＋ 矛盾入力 ＋ 単一 schema 回帰 2 本） |
| 変異試験 | 3 種すべて検出（M1 で 1 件、M2 で 7 件、M3 で 1 件が FAIL） |
| 単一 schema 呼出しの回帰 | `-Schema` を 1 値で渡す **10 本が rc・stdout・stderr まで完全一致** |
| 既存テスト | consistency 16 / provenance 12 / verifier selftest 1 が PASS |
| strict 再実行 | **v6 が PASS**（`[PASS] shutdown_trace.json schema=shutdown_trace_v1\|shutdown_trace_v4`） |
| tier 全体 | **42 本を実行し `isr-verify-v3.ps1` で停止**（`closure_graph` が `status=not_measured`） |
| v7 単体 | 実測で `Retire latency threshold exceeded`（`queue` 68 件中 40 件が 50 ms 超、最大 967.55 ms） |
| ゲート・閾値・検証条件 | **未変更** |

**v6 の修正は意図どおり効いた。** ただし設計書 §8 の「次は v7 で停止する」という予測は外れ、
実際の次の停止点は `isr-verify-v3.ps1`（`closure_graph` の placeholder）だった（§6）。

## 2. 実装

### 2.1 `isr-verify-common.ps1`（4 行）

```diff
-    [Parameter(Mandatory = $true)][string]$Schema,
+    [Parameter(Mandatory = $true)][string[]]$Schema,   # 複数値可: shutdown_trace のみ v1/v4。要素 1 なら比較もメッセージも従来と同一
...
-if ($data.schema -ne $Schema) {
-    throw "Schema mismatch for $ArtifactName. expected=$Schema actual=$($data.schema)"
+if ($Schema -notcontains [string]$data.schema) {
+    throw "Schema mismatch for $ArtifactName. expected=$($Schema -join '|') actual=$($data.schema)"
...
-Write-Host "[PASS] $ArtifactName schema=$Schema"
+Write-Host "[PASS] $ArtifactName schema=$($Schema -join '|')"
```

- 行数を変えないよう、コメントは `$Schema` の行末に置いた。これで `Assert-ValueInSet` などの例外が指す
  行番号（57 行目）が動かず、**失敗時の stderr も文字単位で従来と同一**になる（§3.3）。
- パス解決・`RequiredKeys`・`ISR_REQUIRE_RUNTIME_EVIDENCE` の扱いは触っていない。

### 2.2 `isr-verify-v6.ps1`

```diff
-$data = . "...\isr-verify-common.ps1" -ArtifactName "shutdown_trace.json" -Schema "shutdown_trace_v1" -RequiredKeys @(...)
+$data = . "...\isr-verify-common.ps1" -ArtifactName "shutdown_trace.json" -Schema @("shutdown_trace_v1", "shutdown_trace_v4") -RequiredKeys @(...)
...
+# v4 のみ: 遷移違反を schema で必須にする（プロパティの有無で分岐しない）。
+if ([string]$data.schema -eq 'shutdown_trace_v4') {
+	Assert-HasProperty -Object $data -Name "transitionViolations"
+	Assert-NonNegativeInteger -Value $data.transitionViolations -FieldName "transitionViolations"
+
+	if ([long]$data.transitionViolations -gt 0) {
+		throw "Shutdown transition violations detected. count=$($data.transitionViolations)"
+	}
+}
```

既存の `phase` / `sh1`〜`sh6` / `sh5` / `sh6` / `verified` の検査は 1 行も変えていない。
`healthState` は判定に使わない。placeholder（v1、`verified=false`）は従来どおり失敗する。

### 2.3 `test-isr-verify-v6.ps1`（新規）

一時ディレクトリに `<temp>/.github/scripts/{common,v6,v2}.ps1` と `<temp>/evidence/shutdown_trace.json` を
作って子プロセスで実行する。リポジトリの `evidence/` は触らない。

| ケース | 入力 | 期待 | 実測 |
| --- | --- | --- | --- |
| T1 | v1 正常（`verified=true`、sh 全 0） | PASS | PASS |
| T2 | v4 正常（`transitionViolations=0`） | PASS | PASS |
| T3 | v4 `verified=false` | 拒否 | `Shutdown FSM verification failed` |
| T4 | v4 `transitionViolations=1` | 拒否 | `Shutdown transition violations detected` |
| T5 | v4 `sh3_pendingRetire=2`（`verified=false`） | 拒否 | `Shutdown FSM verification failed` |
| T5b | v4 `sh5=1` かつ `verified=true`（矛盾入力） | 拒否 | `Late callbacks detected after audio stop` |
| T6 | v4 から `transitionViolations` を欠落 | 拒否 | `Missing required property 'transitionViolations'` |
| T7 | 未知 schema `shutdown_trace_v9` | 拒否 | `expected=shutdown_trace_v1\|shutdown_trace_v4` |
| T8 | v4 から `verified` を欠落 | 拒否 | `Missing required property 'verified'` |
| R1 | 単一 schema の `isr-verify-v2.ps1` 正常 | PASS、PASS 行に `\|` が無い | PASS |
| R2 | 同じく schema 不一致 | メッセージが `expected=mutation_fault_trace_v1 actual=...` | 一致 |

T6（`transitionViolations` 欠落）が **schema 基準の必須検査**であることを固定しているのが要点で、
プロパティの有無で分岐する実装に戻すとこのケースだけが落ちる（§3.2 M3）。

## 3. 検証

### 3.1 専用テスト

```
pwsh -NoProfile -File .github/scripts/test-isr-verify-v6.ps1
→ rc 0、[PASS] 11 行、ALL CASES PASSED
```

### 3.2 変異試験（テストの検出力）

| 変異 | 内容 | 結果 |
| --- | --- | --- |
| M1 | `transitionViolations -gt 0` → `-gt 1` | rc 1、**T4 が FAIL** |
| M2 | common の比較を `-notcontains` → `-ne $Schema[0]`（単一値前提へ戻す） | rc 1、**7 ケースが FAIL**（T2〜T8） |
| M3 | v4 分岐を schema → 「`transitionViolations` を持つか」に変更 | rc 1、**T6 が FAIL** |

いずれも変異を戻すと 11/11 PASS に戻る（`os.utime` で mtime を更新してから再実行）。

### 3.3 単一 schema 呼出しの回帰（byte 一致）

`-Schema` を 1 値で渡す 10 本（v2 / v3 / v4 / v5 / v7 / v9 / v10 / v10-ownership-cycle /
v5-retire-authority-lane / evidence-provenance）について、**HEAD の common と新 common で
rc・stdout・stderr を比較**した。

- 結果: **10/10 が完全一致**（`ALL BYTE-IDENTICAL: True`）。
- 最初の実装ではコメントを独立行にしたため例外の行番号が 57 → 59 にずれ、stderr が一致しなかった。
  行末コメントに変えて行数を保ち、ずれを解消した。

### 3.4 既存スイート

| スイート | 結果 |
| --- | --- |
| `test-isr-verify-evidence-consistency.ps1` | rc 0、16 PASS |
| `test-isr-verify-evidence-provenance.ps1` | rc 0、12 PASS |
| `isr-verify-verifier-selftest.ps1` | rc 0、PASS |

ほかに `isr-verify-verifier-integrity-governance.ps1` / `verifier-execution-layers` /
`governance-registries` / `gate-wiring` も rc 0。

### 3.5 strict runtime evidence の再実行

| 項目 | 値 |
| --- | --- |
| 実行日時 | 2026-11-25 20:15 頃（所要 13.6 秒） |
| 実行 ID | `stage1-v6-20261125` |
| コマンド | `pwsh -NoProfile -File .github/scripts/isr-run-tiered-verification.ps1 -Tier standard -RequireRuntimeEvidence` |
| 終了コード | 1（`isr-verify-v3.ps1` で停止） |
| 実行したスクリプト | **42 本**（前回は v6 で止まったため 18 本） |
| v6 の位置 | 18 番目。`[PASS] shutdown_trace.json schema=shutdown_trace_v1\|shutdown_trace_v4` |
| 停止点 | 42 番目 `isr-verify-v3.ps1`。`closure_graph.json` が `status=not_measured` |
| `[PASS]` 行 | 38 |
| 合成 fallback | 0 件（`[WARN] Synthesized placeholders` なし） |
| consistency | `ready=true`（C1〜C7 PASS） |
| per-run 保存 | `evidence/runs/stage1-v6-20261125/evidence/` に 28 ファイル |

artifact 26 件の内訳は前回と同じ: 実測 9、アプリの placeholder 3（`closure_graph` / `retire_latency_report` /
`payload_tier_report`）、provenance 無し 14。

`shutdown_trace.json` は v4 で `phase=10` / `transitionViolations=0` / `sh1`〜`sh6`=0 / `verified=true`。
v6 が受理したのはこの実測値である。

`live_runtime_evidence.json`: `engineInitialized=true`、`audioCallbackCount=587`、192 kHz / 1024 samples、
ASIO Voicemeeter Virtual ASIO、**`irLoaded=false`**、`dutyRatio=0.654`。IR 未ロードのため publish が起きず
`closure_graph` が placeholder になる（段階 2 の根拠）。

### 3.6 v7 単体（参考）

この run の証跡に対して `isr-verify-v7.ps1` を単独実行すると `Retire latency threshold exceeded`。
`hb_violation_report.json` の実測は `queue` 68 件中 **40 件が 50 ms 超**、最大 **967.55 ms**
（`drain` は 12.07 ms、`drainAll` 63 件は最大 0.25 ms）。閾値は 50 ms のまま変更していない。

## 4. 新しく分かったこと

1. **v6 を通すと次の停止点は v3 であり、v7 ではない。** 実行順は smoke ブロック 41 本（v6 は 18 番目）→
   standard ブロックの先頭が `isr-verify-v3.ps1`（42 番目）である。v7 は standard ブロックの 4 番目
   （全体 45 番目）なので、**v3 が通るまで v7 は実行されない**。前回は smoke の 18 番目（v6）で止まり、
   standard ブロックにすら到達していなかった。`closure_graph` の placeholder が最初に当たる関門であり、
   **段階 2（`--cli-ir` で publish を起こす）の優先度が上がる**。
   「v6 PASS の次に v7 の閾値超過を tier 順で確認する」ことは、v3 が通るまで構造的に不可能である。
   代替として v7 を同一証跡に対して単体実行し、実測の閾値超過を確認した（§3.6）。
   実行順の根拠: `isr-run-tiered-verification.ps1:194-215` が smoke の base 20 本、`:436` で work11 の 16 本を
   追加して smoke は 41 本、`:217-225` が standard の先頭で `v3, v4, v5, v7, v8, v9, v10, v10-ownership, ...` の順。
   実行ログの 42 番目が v3 であることと一致する。
2. **`isr-verify-validator-tiering.ps1` の SLA 判定が `generatedAtNs` を epoch とみなしている。**
   実測 artifact の `generatedAtNs` は steady clock（`295609715020300` ≈ 3.4 日）で、スクリプトは
   1970-01-04 と解釈し `ageHours=498697.25` として 2 件（`hbViolation` / `payloadMismatch`）を違反にする。
   **HEAD のスクリプトでも同じ 2 件で失敗する**ため既存の不整合であり、本変更とは無関係。
   このスクリプトは standard tier には入っておらず、`isr-verification.yml` からも直接は呼ばれていない。
   修正は gate 側の判断なので今回は触っていない。
3. v6 の PASS 行が `schema=shutdown_trace_v1|shutdown_trace_v4` になる。1 本の run でどちらの schema を
   採ったかは artifact の `schema` で分かる（今回の実行は v4）。

## 5. Git と成果物

| 時点 | HEAD | `git status` | `git diff --check` |
| --- | --- | --- | --- |
| strict 再実行の前 | `00d3d76e` | clean | clean |
| strict 再実行の後 | `00d3d76e` | 実装 3 ファイルのみ | clean |

strict 実行は `evidence/`（`.gitignore:133`）だけを書き換え、ソース・スクリプト・文書には触れていない。

コミットの区別:

| 種別 | SHA | 内容 |
| --- | --- | --- |
| 設計・計画の基準 | 設計書 `8ef8868c` 時点 / dot-call 計画 `6d8b1e3a` 時点 | 設計を書いたときの code |
| 設計の反映 | `00d3d76e` | v6 設計書・dot-call 計画書・AGENTS.md |
| **実装** | **`90522793`** | `.github/scripts` の 3 ファイル（+243 −5） |
| 文書 | 本書のコミット | 本報告書・設計書 §8.1 の訂正・AGENTS.md |

変更ファイル:

| ファイル | 変更 |
| --- | --- |
| `.github/scripts/isr-verify-common.ps1` | `-Schema` の複数値対応（4 行） |
| `.github/scripts/isr-verify-v6.ps1` | 2 schema の指定、v4 の `transitionViolations` 検査（+18 行） |
| `.github/scripts/test-isr-verify-v6.ps1` | 新規（11 ケース） |

## 6. 設計書の予測の訂正

設計書 §8 は「v6 が PASS すると次は `isr-verify-v7.ps1` で停止する」と書いたが、**実測では
`isr-verify-v3.ps1` で停止した**。v3 は standard ブロックの先頭（全体 42 番目）にあり、v7（同 4 番目）より
前に実行される。`closure_graph` の placeholder が先に当たるため、v7 には到達しない。
予測の根拠にした「v6 の次に v7 が走る」という前提が誤っていた。設計書 §8.1 に訂正を追記した。

## 7. 残る作業

1. **段階 2**: `closure_graph` の実測化（`--cli-ir`）。今回の停止点であり、最優先。
2. **段階 3**: `retire_latency_report.json` の emitter。実測は `withinThreshold=false` が正しい。
3. **段階 4**: `payload_tier_report.json` の実測化と v4 の family 見直し。
4. **別課題**: atomic dot-call 60 行（A 36 行から着手。`src/` の承認が別途必要）。
5. **別課題**: `isr-verify-validator-tiering.ps1` の `generatedAtNs` 解釈（steady clock と epoch の不一致）。
