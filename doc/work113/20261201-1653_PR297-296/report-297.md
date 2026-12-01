# Issue #297 作業報告 — CI の clang-tidy を LLVM 22 以上へ固定

作業日時: 2026-12-01 / 作業名称: PR297-296
対象: `.github/scripts/isr-verify-clang-tidy-audit.ps1`, `.github/workflows/isr-verification.yml`
PR: #298 / マージコミット: `8aa03abb6465b117745ae2279130598ae9afdf4e`

## 1. 調査対象のファイルと関数

- `.github/workflows/isr-verification.yml`（651 行、job `isr-verify`）
  - ステップ一覧を列挙し、LLVM / clang-tidy を導入するステップが**存在しない**ことを確認した。
  - `Set up MSVC (cl.exe) environment for clang-tidy audit` は `ilammy/msvc-dev-cmd@v1` で、
    MSVC の環境変数を設定するだけで LLVM は導入しない。
- `.github/scripts/isr-verify-clang-tidy-audit.ps1`（291 行）
  - `Find-ClangTidyCandidates`: 探索順は `Get-Command clang-tidy` → `where.exe` → 固定パス群。
  - `$effectiveRequireClangTidy = $RequireClangTidy -or $policyMode -eq 'enforce' -or $enforceByTier`。
  - 実行ファイルを決めるブロック（旧 125〜133 行）は `$clangTidyCmd` を最優先していた。
- `.github/isr-clang-tidy-rule-registry.json`: `requiredChecks` は 7 種。
- `.github/scripts/isr-run-tiered-verification.ps1`: 監査スクリプトを**追加引数なし**で呼ぶ
  （このため引数だけの実装では CI に届かない。後述の設計判断の根拠）。

## 2. 根本原因（実測で確定）

当初の想定は「Visual Studio 同梱の古い clang-tidy にフォールバックしている」だったが、**実測は違った**。

`#295` で `clang_tidy_audit_report.json` を artifact に追加したため、失敗した run
`46579564969`（job `142410411857`）の実測値を直接読める:

```
clangTidyPath       = C:\Program Files\LLVM\bin\clang-tidy.exe
clangTidyCandidates = C:\Program Files\LLVM\bin\clang-tidy.exe
                      C:\Program Files\Microsoft Visual Studio\18\Enterprise\VC\Tools\Llvm\x64\bin\clang-tidy.exe
violations          = ['clang-tidy invocation failed (exit=1) target=.../PublicationAdmission.cpp']
```

つまり選ばれていたのはマシン全体の LLVM であり、VS 同梱版ではなかった。ランナーイメージの定義を確認すると:

| 項目 | バージョン | 出典 |
|---|---|---|
| `windows-latest` 同梱 LLVM | **20.1.8** | `actions/runner-images` の `Windows2022-Readme.md` / `Windows2025-Readme.md` |
| VS 18 同梱 Clang | 17.14.36510.44 | 同 Readme のコンポーネント表 |
| MSVC の STL が要求する Clang | **22 以上** | `yvals_core.h:923` の `STL1000` |

したがって原因は「workflow に LLVM 導入ステップが無く、ランナー同梱の LLVM 20.1.8 が使われたこと」である。
`STL1000: Unexpected compiler version, expected Clang 22 or newer.` はこの不足から出ていた。

## 3. 導入方法の比較と採用

| 方法 | 版固定 | 取得元 | サイズ | 判断 |
|---|---|---|---|---|
| LLVM 公式 GitHub Release | 完全一致 | 最も信頼できる | `clang+llvm-23.1.6-x86_64-pc-windows-msvc.tar.xz` = **901,284,676 B** | 10 分未満のジョブには重すぎる |
| choco `llvm` | 完全一致（最高 23.1.3） | コミュニティフィード | 数百 MB | 上流より版が遅れる |
| winget `LLVM.LLVM` | 完全一致（23.1.6） | Microsoft インデックス | 数百 MB | 自動化に対話要素が残る |
| **PyPI `clang-tidy` wheel（採用）** | 完全一致（23.1.6） | PyPI（既に使用中） | **28,579,144 B** | `pip download` で決定的に取得でき、wheel 内に `clang-tidy.exe`（88,071,680 B）を含む |

採用版 23.1.6 はローカル検証環境の LLVM 23.1.6 と一致する。
wheel 内の実行ファイルを実際に取り出して `--version` が通ることも確認済み。

## 4. 修正内容

### `isr-verification.yml`
Ninja 導入ステップの直後に `Install LLVM clang-tidy (pinned, PyPI wheel)` を追加した。

- 版は 1 か所で固定: `CLANG_TIDY_VERSION: "23.1.6"`。
- `pip download --no-deps` で取得し、wheel から実行ファイルのみ展開する（Python 環境を汚さない）。
- `GITHUB_PATH` へ追加し、`CLANG_TIDY_EXE` / `CONVOPEQ_CLANG_TIDY_PATH` /
  `CONVOPEQ_CLANG_TIDY_MIN_MAJOR=22` を `GITHUB_ENV` へ書く。
- `--version` が LLVM 版を返さない場合、または major が 22 未満の場合は **ステップを失敗させる**。
- 実行ファイルのパスと版の全行を CI ログへ出力する。

### `isr-verify-clang-tidy-audit.ps1`
- 新規 `-ClangTidyPath`（明示指定）と `-MinimumClangTidyMajor`（最小 major）を追加。
- 明示指定は PATH 探索・固定パス探索より**優先**する。存在しなければ throw し、暗黙フォールバックしない。
- tier runner は追加引数を渡さないため、引数が未指定のときだけ環境変数
  `CONVOPEQ_CLANG_TIDY_PATH` / `CONVOPEQ_CLANG_TIDY_MIN_MAJOR` から補う（引数が常に優先）。
- 版が古い場合は **fail**（skip でも warning でもない）。版を判定できない場合も fail（満たしていると推定しない）。
- レポートへ `clangTidySource` / `clangTidyVersion` / `clangTidyMajorVersion` /
  `minimumClangTidyMajor` / `clangTidyExitCode` を追加し、終了コードもログへ出す。
- `-MinimumClangTidyMajor` の既定は 0（版チェックなし）なので、既存のローカル利用は不変。

**ゲート条件・閾値・チェック集合は一切緩和していない。**

## 5. 変更ファイル一覧

- `.github/workflows/isr-verification.yml`（+66 行）
- `.github/scripts/isr-verify-clang-tidy-audit.ps1`（+81 −2 行）

## 6. ビルド

CI は workflow のみの変更なのでアプリのビルドは走らない。ローカルでは検証 B のために
CI と同手順で構成した（`CONVO_CI_BUILD=1`、MKL/IPP、`-DCONVOPEQ_REQUIRE_MKL=ON`、
`JuceHeader.h` 生成）。構成・生成とも成功。

## 7. ctest

製品コードを変更していないため ctest の対象外（CI の `Windows MSVC / Release` は SUCCESS）。

## 8. ASan

製品コードを変更していないため対象外。PR #298 の `RelWithDebInfo ASan (MSVC, /MD)` は SUCCESS。

## 9. ISR Verification（実測）

### A. LLVM 環境
新ステップの本文を `RUNNER_TEMP` / `GITHUB_PATH` / `GITHUB_ENV` の代役付きでローカル実行:

```
[INFO] clang-tidy executable : ...\clang_tidy\data\bin\clang-tidy.exe
[INFO] clang-tidy version    : LLVM (http://llvm.org/):   LLVM version 23.1.6   Optimized build.
[INFO] clang-tidy major      : 23 (>= 22 required)
```

ローカルの 23.1.6 ではなく、wheel から展開した実行ファイルが使われている。

### B. 監査（CI と同条件）
```
status                = ok
clangTidySource       = explicit -ClangTidyPath
clangTidyMajorVersion = 23
minimumClangTidyMajor = 22
clangTidyExitCode     = 0
checkCount            = 7
violations            = []
```
`STL1000` は解消し、`PublicationAdmission.cpp` は 7 チェックで違反 0。

### C. 古い版の拒否（要件 6 の実証）
clang-tidy 18.1.8 + `MIN_MAJOR=22`:
```
rc=1
[ERROR] clang-tidy 18.1 is older than the required major version 22 (...) - MSVC STL requires Clang 22 or newer (STL1000)
```
warning で通さず fail することを実測した。

### D. 非回帰
- 明示パス・最小版とも未指定（従来動作）: `rc=0`、探索経路で解決。
- `-Tier standard` / `-Tier smoke`: いずれも `[PASS] clang-tidy audit gate verified`。
- `isr-verify-clang-tidy-readiness.ps1`: `[PASS]`。

### E. CI での exhaustive 完走（PR ブランチ）
`gh workflow run isr-verification.yml -f verificationTier=exhaustive`（run `46586043809`）:

```
[INFO] clang-tidy executable : D:\a\_temp\clang-tidy-dist\clang_tidy\data\bin\clang-tidy.exe
exhaustive gates: 171 | [PASS]: 247 | [FAIL]: 0 | ::warning:: 0
[PASS] tiered verification completed. tier=exhaustive
```

**重要な訂正**: main の「102 ゲート」は総数ではなく**停止までの実行数**だった。
main の run `46579564969` の 102 ゲート列は、PR の 171 ゲート列の**先頭 102 件と完全一致**（prefix）し、
残り 63 ゲートは一度も実行されていなかった。tier 一覧・検証スクリプトは本 PR で変更していない
（diff は 2 ファイルのみ）ため、171 は元から存在した総数である。

`status=skipped` が 1 件あったが、これは `isr-rebuild-admission-8_1-metrics.ps1` の
メトリクス評価（`reason=log_not_found`）であり、ゲートではない。
`::warning::` は実行行には 0 件（ログに echo されたスクリプト本文を拾った誤検出のみ）。

### F. artifact での確認
`isr-evidence-46586043809-1` の `clang_tidy_audit_report.json`:
```
status                = ok
clangTidyPath         = D:\a\_temp\clang-tidy-dist\clang_tidy\data\bin\clang-tidy.exe
clangTidySource       = explicit -ClangTidyPath
clangTidyVersion      = LLVM ... LLVM version 23.1.6   Optimized build.
clangTidyMajorVersion = 23
clangTidyExitCode     = 0
violations            = []
```

### G. 診断情報の保存（要件）
版・パス・導入結果・終了コード・監査レポート・失敗時出力のすべてが残る:
CI ログ（パス・版・major）、`clang_tidy_audit_report.json`（上記 5 フィールド）、
失敗時は `auditOutput` をログへ出力（#295 で追加済み）。

## 10. PR とマージコミット / main HEAD

- PR: **#298** `fix(ci): pin clang-tidy to LLVM >= 22 so the exhaustive audit can run`
- マージ: squash、**`8aa03abb6465b117745ae2279130598ae9afdf4e`**
- マージ後 main HEAD: `8aa03abb6465b117745ae2279130598ae9afdf4e`
  （その後 #296 の PR #299 が `1362a649` としてマージされ、現在の main HEAD は `1362a649`）
- Issue #297: マージで **CLOSED**（自動）
- PR 時点のチェック: CLEAN / 失敗 0（ASan・MSVC Release・CodeQL・TSan・isr-verify すべて SUCCESS）
- CodeRabbit: インライン指摘 0（リポジトリのスター数が 10 未満のため自動レビュー対象外の仕様）
- Graphify: 「Looks safe to merge · Merge confidence 5/5、No issues reported」

## 11. 残存課題・リスク

- **ランナーイメージ更新への追従**: `windows-latest` の LLVM が将来 22 以上になっても、
  wheel 固定版を使い続けるため挙動は変わらない（意図した性質）。版を上げるときは
  `CLANG_TIDY_VERSION` の 1 か所だけを変更する。
- **PyPI wheel への依存**: 取得元が PyPI である点は、既に Python を使っている本 workflow と整合する。
  ただし wheel が公開停止された場合は取得に失敗して**ステップが fail する**（黙って古い版へ落ちない）。
- **`status=skipped` のメトリクス評価**: ゲートではないが、`log_not_found` で評価できていない。
  本 PR の範囲外であり、別課題として扱う。
- **その他の verifier の状態**: exhaustive は 171/171 完走し `[FAIL]` 0 だが、
  `isr-verify-v3.ps1` などの runtime evidence 系が「実測として合格」なのか
  「placeholder を許容して合格」なのかは本 PR では変更・検証していない（従来どおり）。
