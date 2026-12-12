# 段階 1 実装計画 — runtime evidence 経路の修復

- 作成: 2026-11-25 17:40
- 対象: `.github/scripts/isr-run-tiered-verification.ps1`、`.github/scripts/isr-run-runtime-evidence.ps1`、新規 2 スクリプト
- 状態: **計画（レビュー用）**。実装・実行・gate 変更は未承認。
- 前提方針: `report.md` §1 の 6 項目

## 1. 目的

`-RequireRuntimeEvidence` の経路を、**未測定を合格に読み替えずに完走させる**。実測 artifact の生成（段階 2〜4）は含まない。

現状の経路は次の 4 点で壊れている。

| # | 欠陥 | 根拠 |
| --- | --- | --- |
| D1 | 存在しないスクリプトを呼んで停止する | `isr-run-tiered-verification.ps1:186`（`isr-verify-evidence-consistency.ps1` はリポジトリに無い） |
| D2 | `-AllowSynthesis` が無効（`param` ブロックが無く `$args` に落ちる） | `isr-run-runtime-evidence.ps1:1` に `param` が無い。powerShell は未知の名前付き引数を黙って `$args` に入れる（実測） |
| D3 | 全 artifact の `runId` を `-Force` で上書きし、別 run の証跡を混在させ得る | `isr-run-runtime-evidence.ps1:370` |
| D4 | 検査対象の `evidence/runs/<runId>/evidence` を作る処理が無い | `isr-run-tiered-verification.ps1:185` が組み立てるだけ。`git grep` で作成箇所 0 |

完了条件は `report.md` §5。

## 2. 作業項目

### S1-1 `isr-verify-evidence-consistency.ps1` の新設

**役割**: 1 回の run の evidence ディレクトリを横断して読み、**run の同一性**と**申告と実体の一致**を検査する。artifact 単体の schema 検査は既存検証器の担当であり、重複させない。

**インタフェース**

```powershell
param(
    [Parameter(Mandatory = $true)][string]$EvidenceRoot
)
```

**検査項目**

| ID | 検査 | 失敗時 |
| --- | --- | --- |
| C1 | `EvidenceRoot` が存在し、`evidence_manifest.json` があり、`schema=evidence_manifest_v1`、`generationMode=runtime` | throw |
| C2 | `runtimeRunId` が非空 | throw |
| C3 | `artifactDetail[]` で `measured=true` の項目は、実ファイルが存在し、`provenance=runtime`、`runId` が `runtimeRunId` と一致、`generatedAtNs>0`、`status!=not_measured` | throw（artifact 名と理由を列挙） |
| C4 | `runId` を持つ全 JSON の値が `runtimeRunId` と一致（**混在検出**） | throw（ファイル名と両方の値を出す） |
| C5 | `synthesized=true` を持つ artifact は `provenance=synthesized` かつ `status=not_measured`（**洗浄検出**） | throw |
| C6 | `scenarioRun=true` のとき、`scenarioId` が非空で、`retire_latency_report.json` と `payload_tier_report.json` が `measured=true` | throw |
| C7 | `manifest.artifacts` と実ファイル集合（`evidence_manifest.json` と `evidence_consistency_report.json` を除く）が一致 | throw（差分を列挙） |

**設計上の判断**

- C6 の `scenarioId` は新設の manifest フィールドである。`scenarioRun=true` を**実行した runner だけが書ける**ようにするための鍵で、collector が true を書いても `scenarioId` が無ければ落ちる。現時点で `scenarioId` を書く主体はいないため、strict 経路では `scenarioRun=false` のままである（方針 3 のとおり）。
- C6 は「`scenarioRun=false` なのに scenario artifact が measured」を**違反にしない**。段階 3 以降、アプリ自身が retire latency を測るため、scenario の実行有無と artifact の実測可否は独立になる。ここを違反にすると段階 3 と矛盾する。
- C3 は provenance 検証器の `measured` 規則と同じ規則を使う。規則の二重実装による乖離を防ぐため、**同じフィクスチャで両スクリプトの判定が一致することを試験する**（§3 の T11）。
- `isr-verify-common.ps1` は**変更しない**。パス解決がスクリプト位置基準で `-EvidenceRoot` を受け取れず、200 本超の呼出し元に触るリスクに見合わない。assertion は本スクリプト内に持つ。
- 出力は `$EvidenceRoot/evidence_consistency_report.json`（`schema=evidence_consistency_report_v1`、`runId`、`checks[]`、`violations[]`、`ready`）。artifact は書き換えない。
- `isr-verify-verifier-selftest.ps1` は `.github/scripts/isr-verify-*.ps1` を走査して「単一行 `return $true`」を禁止する。本スクリプトは実体のある検査を持つため該当しないが、試験で確認する。

### S1-2 `-AllowSynthesis` の parameter 化

**変更**（`isr-run-runtime-evidence.ps1`）

1. 先頭に `param([switch]$AllowSynthesis)` を置く（既定は fail-closed）。
2. `:295-301` の fallback 生成を、`$AllowSynthesis` が真のときだけ実行する。偽なら欠落名を列挙して throw する。

```
Runtime evidence is missing required artifacts: a.json, b.json
(re-run with -AllowSynthesis to write synthesized placeholders that the gate treats as not measured)
```

3. 呼出し側（`isr-run-tiered-verification.ps1:184`）は `-AllowSynthesis` を**残す**。理由は、証跡が欠けた run でも manifest と理由を揃えて診断できるようにするため。未測定のまま provenance 検証器が落とすので、合格には使えない。
4. この挙動変更は「未測定を合格にしない」原則を弱めない（fallback は `provenance=synthesized` / `status=not_measured` のまま）。

**代替案と却下理由**: 既定を synthesis 許容にする案は、誤った呼出しが黙って通るため却下。呼出し側からフラグを外す案は、artifact が欠けたときの診断情報を失うため段階 1 では採らない（段階 3 以降で再検討）。

### S1-3 `runId` の不一致検出

**変更**（`isr-run-runtime-evidence.ps1:355-377`）

- `:370` の `Add-Member ... -Force` を廃止し、次の 3 分岐にする。

| 状態 | 動作 |
| --- | --- |
| `runId` が無い / 空 | `runtimeRunId` を補完 |
| `runId` が `runtimeRunId` と一致 | 何もしない |
| `runId` が異なる | throw（`Artifact runId mismatch: <name> artifactRunId=<a> runtimeRunId=<b>`） |

- `generatedAtNs` は従来どおり「無い / 0 以下なら補完」。
- `provenance` は引き続き触らない（`:366-369` のコメントの方針を維持）。

**副作用の確認**: `:11` で `evidence/*.json` を先に全削除するため、前 run の残骸で誤って落ちることは通常ない。落ちる場合は「同じ run で 2 つの runId が混在した」ことを意味し、fail が正しい。

### S1-4 per-run evidence ディレクトリの作成

**変更**（`isr-run-runtime-evidence.ps1` の manifest 書出し `:379` の後）

```
$runEvidenceRoot = Join-Path (Join-Path $evidenceRoot 'runs') (Join-Path $runtimeRunId 'evidence')
New-Item -ItemType Directory -Path $runEvidenceRoot -Force | Out-Null
Get-ChildItem -Path $evidenceRoot -File -Filter '*.json' |
    Copy-Item -Destination $runEvidenceRoot -Force
```

- **copy**（move ではない）。`evidence/` 直下は provenance 検証器と他の標準検証器が読むため残す必要がある。
- `:11` と `:303` の `Get-ChildItem` は非再帰なので `runs/` は消えない。
- これで `isr-run-tiered-verification.ps1:185` が指す先と一致する。
- run ごとの控えが残るため、失敗時の事後調査ができる（現状は次 run の `:11` で消える）。

### S1-5 `scenarioRun` の宣言責任の整理

- `isr-run-runtime-evidence.ps1` の `:260-264` のコメントを「補完のみ。true はシナリオ runner が書く」と明確化する（挙動は変えない）。
- `scenarioId` を manifest の任意フィールドとして定義し、`scenarioRun=true` のときだけ必須にする（C6）。
- 文書化: `scenarioRun` は「CI シナリオが実行された」の宣言であり、artifact の実測可否とは別軸である。

## 3. テスト計画

### 3.1 新規 `test-isr-verify-evidence-consistency.ps1`

既存の `test-isr-verify-evidence-provenance.ps1` と同じ方式（一時ディレクトリにフィクスチャを作り、検証器を子プロセスで実行して終了コードを見る）。`-EvidenceRoot` を受け取るため、フィクスチャへのスクリプト複製は不要。

| # | フィクスチャ | 期待 |
| --- | --- | --- |
| T1 | 全 artifact が実測、runId 一致 | PASS |
| T2 | 1 つの artifact だけ `runId` が異なる | FAIL（C4） |
| T3 | `measured=true` だが `provenance=seed` | FAIL（C3） |
| T4 | `synthesized=true` かつ `provenance=runtime` | FAIL（C5） |
| T5 | `scenarioRun=true` で `scenarioId` 無し | FAIL（C6） |
| T6 | `scenarioRun=true`、`scenarioId` あり、scenario artifact 未測定 | FAIL（C6） |
| T7 | `scenarioRun=false`、scenario artifact が実測 | PASS（矛盾にしない） |
| T8 | `manifest.artifacts` に無い JSON が置かれている | FAIL（C7） |
| T9 | 空ディレクトリ | FAIL（C1） |
| T10 | `shutdown_trace.json` が v4 | PASS |
| T11 | 同一フィクスチャを provenance 検証器と consistency script の両方に通し、`measured` の判定が一致する | 一致（4 ケース） |
| T12 | 未知の schema の artifact（実測） | PASS（C3 は通す） |

### 3.2 既存テストの維持

- `test-isr-verify-evidence-provenance.ps1`（13 ケース）は**期待値を変えない**。`scenarioId` の要求は consistency script 側だけなので、既存の `pass-scenario-measured` は影響を受けない。
- `isr-verify-verifier-selftest.ps1`（trivial 検査）が新スクリプトで通ること。

### 3.3 実行を伴う確認（承認が要る）

`-RequireRuntimeEvidence` の通し確認はアプリの起動を伴う（collector が exe を実行する）。段階 1 の承認に含めるか、別途「実行の承認」を得るかを分けたい。含めない場合の段階 1 検証は「フィクスチャ試験＋selftest＋seed 経路の standard tier」までとする。

## 4. 検証コマンド（実装後）

```powershell
pwsh -NoProfile -File .github/scripts/test-isr-verify-evidence-consistency.ps1
pwsh -NoProfile -File .github/scripts/test-isr-verify-evidence-provenance.ps1
pwsh -NoProfile -File .github/scripts/isr-verify-verifier-selftest.ps1
pwsh -NoProfile -File .github/scripts/check-src-atomic-dotcall.ps1
# seed 経路の standard tier（アプリを起動しない）
pwsh -NoProfile -File .github/scripts/isr-run-tiered-verification.ps1 -Tier standard
```

期待: 新規試験は全ケース PASS、既存試験は従来と同じ件数で PASS、selftest PASS、`check-src-atomic-dotcall.ps1` は 258 件の現状維持、standard tier は seed 経路で PASS（`isr-verify-safety-regression.ps1` を含む）。

`isr-run-tiered-verification.ps1 -Tier standard` は seed 経路で `isr-seed-evidence.ps1` を実行し `evidence/` を書き換える。作業前後で `git status --porcelain` に `evidence/` が出ないこと（gitignore 済み）を確認する。

## 5. 影響とリスク

| リスク | 評価 | 対策 |
| --- | --- | --- |
| 既存 200 本超の検証器に影響 | 低（`isr-verify-common.ps1` を触らない） | S1-1 は自己完結 |
| PR の通常 CI が変わる | 低（seed 経路は `isr-run-runtime-evidence.ps1` を通らない） | seed 経路の standard tier を実行して確認 |
| `runId` の fail-closed 化で正当な run が落ちる | 低（`:11` で事前削除） | 落ちた場合は混在の実害があるため、fail が正しい |
| per-run の copy でディスク使用量が増える | 低（JSON 数十ファイル/run） | `evidence/` は `.gitignore:133` で既に全体が無視されるため、追加の ignore は不要（`git check-ignore` で確認済み） |
| 新スクリプトが selftest の trivial 検査に当たる | 低 | 実体のある検査なので該当しない。試験で確認 |

**ロールバック**: 4 項目はいずれも独立した差分で、S1-1（新規 2 ファイル）を削除し、S1-2〜S1-5 の差分を戻せば元に戻る。ゲートの必須集合・閾値・`measured` の定義は変えないため、他検証器との整合は崩れない。

## 6. 段階 1 に含めないもの

- artifact の生成（`closure_graph.json` の実測化、`retire_latency_report.json` の emitter、`payload_tier_report.json` の emitter）
- `isr-verify-v4.ps1` / `v9.ps1` / `v7.ps1` の変更（`retireSlot` の削除は段階 4 で承認）
- 閾値 50 ms、`N_req=59`、normal path の集合の変更
- `scenarioRun=true` を書く runner の新設（段階 3）
- アプリの起動を伴う通し確認（§3.3）

## 7. 規模の見積り

| 項目 | 新規 | 変更 |
| --- | --- | --- |
| S1-1 | `isr-verify-evidence-consistency.ps1` 約 220 行、`test-isr-verify-evidence-consistency.ps1` 約 200 行 | 0 |
| S1-2 | 0 | 約 20 行（param、分岐、メッセージ） |
| S1-3 | 0 | 約 12 行 |
| S1-4 | 0 | 約 6 行 |
| S1-5 | 0 | 約 5 行（コメント）＋ `scenarioId` の定義 |
| 合計 | 約 420 行 | 約 43 行 |

## 8. 承認をお願いしたい事項

1. 段階 1 の着手（S1-1〜S1-5）。
2. §3.3 の通し確認（アプリ起動を伴う）を段階 1 に含めるか、別承認にするか。
3. `scenarioId` を manifest の任意フィールドとして新設すること（`scenarioRun=true` の根拠）。

`evidence/runs/` は `.gitignore:133` の `evidence/` で既に無視されるため、リポジトリへの混入は起きない（`git check-ignore` で確認済み）。承認事項には含めない。
