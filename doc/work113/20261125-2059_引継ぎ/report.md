# 引き継ぎ — v6 完了・段階 2 未着手（2026-11-25 20:59）

- ブランチ: `impl/per-entry-20261125`、HEAD `ae4b9f34`、worktree clean、`git diff --check` clean
- 到達点: **v6 実装・ローカル検証は完了**（実装コミット `90522793`）。
- HEAD の表記について: 本書は執筆時点の HEAD `ae4b9f34` を記録している。**本書自身をコミットした `a5f3089c`
  により HEAD は 1 つ進んだ**（文書のみのコミットでコードは不変）。以下の表中の HEAD は執筆時点の値である。
- 段階 2 の状況: 本書の執筆時点では未着手。その後 `doc/work113/20261125-2117_段階2実測/report.md` で
  実装と 1 回目の実測を行い、`closure_graph` は未測定のまま（`--cli-ir` 単独では publish が起きない）。
  次段階の承認待ちである。
- 本書の位置づけ: Owner の確認（前回報告に基づく）を、**現物に対して独立に再検証した記録**と、
  次段階へ渡す前提の整理。コードは変更していない。

## 1. 到達点の再検証（2026-11-25 20:55〜20:59 実測）

| Owner の確認点 | 検証方法 | 結果 |
| --- | --- | --- |
| `90522793` で v6 実装が完了 | `git log --oneline 00d3d76e..HEAD` | `90522793` が設計基準 `00d3d76e` の直子。以降は文書コミット 5 本のみ |
| v1/v4 両対応と専用テスト 11/11 | `pwsh -NoProfile -File .github/scripts/test-isr-verify-v6.ps1` | rc 0、**11/11 PASS**、`ALL CASES PASSED`（7.3 秒） |
| verifier selftest | `isr-verify-verifier-selftest.ps1` | rc 0、PASS（0.7 秒） |
| consistency 16 | `test-isr-verify-evidence-consistency.ps1` | rc 0、**16/16 PASS**（14.5 秒） |
| provenance 12 | `test-isr-verify-evidence-provenance.ps1` | rc 0、**12/12 PASS**（8.7 秒） |
| 既存 9 スクリプトの互換性 | `00d3d76e` の common と現物で 9 スクリプトを A/B | **9/9 が rc・stdout・stderr 完全一致** |
| 状態 | `git status --porcelain` / `git diff --check` / `git rev-parse` | clean / clean / `ae4b9f34` |
| gate 緩和なし | `git diff --name-only 00d3d76e..HEAD -- .github/scripts` | 3 ファイルのみ（common / v6 / 新規テスト） |
| `src/` 変更なし | `git diff --name-only 00d3d76e..HEAD -- src` | なし |
| アプリ起動なし | `Get-Process -Name ConvoPeq` | 0 件（本作業では起動していない） |
| Push / PR / merge なし | 作業ログ・`git status` | 実施していない（`origin` への送信なし） |

補足の実測:

- 3 スクリプトの構文（`[Parser]::ParseFile`）は 3/3 PASS（common 698 / v6 230 / test 1171 tokens）。
- テスト実行で `evidence/` 直下 63 ファイルの mtime・サイズは不変、新規 0、`%TEMP%` の一時ディレクトリ残留 0。
- `.github/scripts` は `90522793` から不変（`git diff --name-only 90522793..HEAD -- .github/scripts` が空）。

## 2. 引き継ぐ作業

### 2.1 段階 2 — `not_measured` の証跡整備（未着手）

現状（`evidence/runs/stage1-v6-20261125/evidence/`、26 artifact）:

| artifact | 状態 | 原因（実測） |
| --- | --- | --- |
| `closure_graph.json` | `status=not_measured`、`provenance=runtime` | `irLoaded=false` で publish が 0 回。`AudioEngine.Commit.cpp:256-257` が active / fading / transition すべて 0 のとき emit しない |
| `retire_latency_report.json` | `status=not_measured` | 独立ファイルを書く emitter が無い（判定は `hb_violation_report.json` の `scenarioResults` にある） |
| `payload_tier_report.json` | `status=not_measured` | 測定対象の定義が無い（tier 検証は descriptor 単位のみ） |

段階 2 の入口（変更候補と前提）:

- 収集スクリプト `isr-run-runtime-evidence.ps1` のアプリ引数は現在
  `--verify-runtime-evidence-live --cli-run --cli-exit-ms 3000`。ここに `--cli-ir sampledata/impulse.wav`
  を足すと publish が起こり `closure_graph` が実測になる見込み。`sampledata/impulse.wav` は現物に存在する。
- `.github/scripts` に `--cli-ir` の配線は**現時点で 1 箇所も無い**（`git grep -n --cli-ir -- .github/scripts` が空）。
- tier の停止点は `isr-verify-v3.ps1`（standard ブロック先頭・全体 42 番目）。`closure_graph` が実測になると
  v3 / v10-ownership / provenance の `status=not_measured` 拒否が解ける見込み。
- **前提**: アプリ起動を伴うため**別承認**が必要（Owner の項目 2）。実行 1 回あたり約 13〜14 秒。

### 2.2 strict runtime 再実行（未実施・要承認）

- コマンド: `pwsh -NoProfile -File .github/scripts/isr-run-tiered-verification.ps1 -Tier standard -RequireRuntimeEvidence`
- 環境変数: `ISR_REQUIRE_RUNTIME_EVIDENCE=1`、`CONVO_ISR_RUNTIME_RUN_ID=<新しい runId>`（既存 runId を使い回さない）
- 前回の結果（`stage1-v6-20261125`）: 13.6 秒、rc 1、42 本実行、v6 が 18 番目で PASS、42 番目の v3 で停止。
- 期待: 段階 2 を入れない限り同じ停止点。**v7 は standard ブロック 4 番目（全体 45 番目）で、v3 が通るまで走らない。**
  v7 の実測判定は同一証跡への単体実行で確認済み（`Retire latency threshold exceeded`、`queue` 68 件中 40 件が
  50 ms 超、最大 967.55 ms）。

### 2.3 dot-call 修正（未実施・要承認）

- 対象は **60 行**（検出 81 件は 2 ルールの二重計上を含む）。A 36 / B 3 / C1 9 / C2 1 / C3 11。
- 順序は A → C1/C2 → C3 → B → 試験。`src/` の 4 ファイル（3 ファイル＋`AtomicAccess.h`）。
- C3 の 11 行は **seq_cst を維持**（NOLINT＋根拠コメント）。C2 の前提は監査済みで、`bumpGeneration()` の
  呼出し元は `enableAndReset()` の 4 行のみ、idle 判定はコードで強制されている。C2 は
  680 / 710 / 327 / 362 / 333 / 363 の seq_cst に依存する。
- 既存 (6b)/(6b-2)（`RetirePerEntryRecorderTests.cpp:408〜441`）が idle 前提を固定しているため、新規試験は不要。
- 詳細: `doc/work113/20261125-1940_dotcall修正/report.md`（§0 決定事項・§5.5 監査）。

## 3. 残存リスク

1. `verified` が boolean 以外（文字列 `"true"` など）の場合は既存コードが拒否するが、専用テストケースは無い。
2. `pwsh -File x.ps1 -Schema a,b` は 1 要素 `"a,b"` に束縛される（v6 はスクリプト内 dot-source なので無関係）。
3. v6 が実測 v4 を受理することの最終確認は、前回の strict 実行記録に依拠する（今回の作業ではアプリを起動していない）。
4. tier 全体は `closure_graph` の placeholder で止まる（v6 の範囲外、段階 2 の課題）。
5. `isr-verify-validator-tiering.ps1` は `generatedAtNs` を epoch とみなすが、実測 artifact は steady clock を書くため
   `SLA breach` 2 件で失敗する（**HEAD でも同じ**。standard tier にも workflow にも入っていない）。
6. 実行ログ `strict_run2.log` / `strict_run.log` は `.gitignore:38` の `*.log` により未追跡（Dropbox 配布物に含む）。
7. `-Schema` の集合宣言が v6 と provenance 検証器の 2 箇所に分かれている（共通化は別課題）。

## 4. 状態と参照

| 種別 | 値 |
| --- | --- |
| HEAD / ブランチ | `ae4b9f34` / `impl/per-entry-20261125` |
| worktree | clean（`git status --porcelain` 空）、`git diff --check` clean |
| 実装コミット | `90522793`（設計基準 `00d3d76e` の直子、3 ファイル +243 −5） |
| 文書コミット | `203acbc5` / `ad8ae3a7` / `e5b1c732` / `c980b9d9` / `ae4b9f34` |
| patch | `git diff 26c5b33f..HEAD --binary` を本書のコミット後に再生成し、`phase8-<HEAD>.patch` として Dropbox に配置（サイズと SHA-256 は最終報告に記載） |
| 実装報告 | `doc/work113/20261125-2023_v6実装/report.md`（§8 再検証・§9 設計書照合） |
| 設計 | `doc/work113/20261125-2030_v6設計/report.md`（§8.1 予測の訂正） |
| 計画 | `doc/work113/20261125-1940_dotcall修正/report.md` |
| 段階 1 追試 | `doc/work113/20261125-1940_段階1追試/report.md` |
| 証跡 | `evidence/runs/stage1-v6-20261125/evidence/`（28 ファイル、gitignore） |
| 運用知識 | `AGENTS.md` の「`isr-verify-v6.ps1` の v1 / v4 両対応」「atomic dot-call 81 件の修正計画」 |

## 5. 触らないもの

- 保護ツリー `C:\VSC_Project\ConvoPeq`（読み取り専用。直近の作業で更新 0 件を確認済み）。
- `JUCE/` と `r8brain-free-src/`（編集禁止）。
- 検証条件・閾値・gate の基準（緩和しない）。
- `src/` と dot-call 対象ファイル（承認まで変更しない）。
