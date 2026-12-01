# Issue #252 キャンペーン 3 — Phase A 完了報告

作業日時: 2026-12-02 / 作業名称: キャンペ3
作業環境: `C:\VSC_Project\integ\ConvoPeq`（ブランチ `impl/p0-20261129`、HEAD `3929b4ca`）

**Phase B（実測）は開始していない。** この報告は Phase A の完了と、実測開始の承認依頼である。

---

## 0. 結論

| 項目 | 状態 |
|---|---|
| ソースコード監査 | 完了。欠陥 6 件を発見 |
| 発見した問題の修正 | 完了（実行管理側のみ。製品コードは未変更） |
| 正常系テスト | 62 ケースすべて成功 |
| 異常系テスト | 同上（PASS になる経路がないことを確認） |
| CSV 検証 | 完了。16 種の不正 CSV を拒否 |
| 判定処理の異常系 | 完了。`judge_gate.py` の欠陥 1 件を修正 |
| raw 保存と再判定 | 確認済み（判定は測定と独立に再実行できる） |
| バイナリ・fixtures の同一性 | **確認済み（キャンペーン 1・2 と同一の fixtures）** |
| 48 時間要件 | 充足（8 日 20 時間） |
| ドライラン | 成功 |
| 既存成果物の不変 | 確認済み |
| **Phase A 完了判定** | **条件付きで可。§9 の 1 点の承認が必要** |

---

## 1. 作業開始時の状態確認

| 項目 | 結果 |
|---|---|
| GitHub main HEAD | `6feb87ef`（`merge PR #302`） |
| PR #301 | MERGED（`d83524ee`、2026-12-01 12:46:28Z） |
| PR #302 | MERGED（`6feb87ef`、2026-12-01 12:46:34Z） |
| main ブランチ保護の必須チェック | `Windows MSVC / Release` のみ（作業前） |
| Issue #252 | OPEN（2026-11-23 起票、以降更新なし） |
| オープン Issue | #252 と、本作業で起票した #305 のみ |

作業ツリーは `impl/p0-20261129` で、`origin` はローカルの `C:\VSC_Project\ConvoPeq`、
GitHub は `gh` リモートを指す。GitHub の状態は `gh api` で直接確認した。

---

## 2. CI 保護強化

### 2-1. PR #301（AudioEngine lint gate）の必須チェック化

**変更内容**: main の必須ステータスチェックに `AudioEngine lint gate` を追加した。

```
変更前: ["Windows MSVC / Release"]
変更後: ["Windows MSVC / Release", "AudioEngine lint gate"]
```

`lint-audioengine`（個別ジョブ）ではなく、集約ジョブ `AudioEngine lint gate` を登録した。
対象外の PR でも集約ジョブが success を返すため、必須チェックが Pending で残らない。

**実測 1: doc-only PR（PR #306）**

doc だけを変更した PR を作り、実動作を確認した。

| ジョブ | 結果 |
|---|---|
| Detect changed files | SUCCESS（`run=false`） |
| lint-audioengine | SKIPPED |
| **AudioEngine lint gate** | **SUCCESS** |

実行ログに `changes.result=success changes.run=false lint.result=skipped` と
`no lint-relevant change: lint skipped on purpose` が残っている。
**doc-only PR で success になることを実測で確認した。**

**実測 2: lint 違反を含む PR（PR #307）**

`src/audioengine/LintProbeNegative.cpp` に LINT-AE-001 違反を 1 行入れた PR を作った。

| ジョブ | 結果 |
|---|---|
| lint-audioengine | **FAILURE** |
| **AudioEngine lint gate** | **FAILURE** |

実行ログ:

```
AudioEngine lint violations detected: 1
[LINT-AE-001]
  src\audioengine\LintProbeNegative.cpp:4
    (void) getEngineRuntimeState();
...
AudioEngine lint gate: ::error::the change needed lint but it did not succeed (failure)
```

**lint の失敗が集約ジョブに正しく伝わることを実測で確認した。** fail-closed である。

確認用の PR #306 / #307 は記録後にクローズし、ブランチも削除した。
ログはこのフォルダの `log-doc-only-success.txt` と `log-lint-fail-negative.txt` に保存した。

### 2-2. PR #302（GITHUB_PATH 修正）の再確認

**修正内容の確認**: `Split-Path -Parent $exe | Out-File -Append -FilePath $env:GITHUB_PATH`
で **実行ファイルの親ディレクトリ**を登録している。同時に `CONVOPEQ_CLANG_TIDY_PATH` と
`CONVOPEQ_CLANG_TIDY_MIN_MAJOR=22` を `GITHUB_ENV` に書いている。

**注意**: この修正は `requireClangTidyAudit` または `verificationTier=exhaustive` の
ときだけ実行される（`if:` 条件）。既定の `standard` では該当ステップ自体が走らない。
最初に `standard` で再実行したところ、このステップは実行されなかった。そこで
`exhaustive` で再実行した。

**実測（run 46684526901、main、`verificationTier=exhaustive`）**

| 確認項目 | 結果 |
|---|---|
| workflow の終了 | **success** |
| Install LLVM clang-tidy ステップ | 実行された |
| 導入された版 | **LLVM 23.1.6**（PyPI wheel） |
| 明示経路での解決 | `clang-tidy path : D:\a\_temp\clang-tidy-dist\clang_tidy\data\bin\clang-tidy.exe (explicit -ClangTidyPath)` |
| `CONVOPEQ_CLANG_TIDY_PATH` | 全ステップで同じ値が渡っている |
| 既存の環境変数経路の回帰 | **なし**（23.1.6 が使われ、MSVC 同梱版へ落ちていない） |

**PATH フォールバック経路の確認**: 監査スクリプトは
「明示パス → `Get-Command clang-tidy` → 候補ディレクトリ探索」の順で解決する。
PR #302 が直したのは 2 番目の経路である。この環境で
「clang-tidy.exe を置いたディレクトリを PATH に追加し、環境変数を未設定にする」と
`Get-Command` がその実行ファイルを解決することを実測した。
**実行ファイルを PATH に書いても解決されないこと**が修正前の不具合であり、
親ディレクトリを書く修正で解消している。

実行ログは `log-isr-exhaustive.txt`（560,516 文字）に保存した。
URL: <https://github.com/lonewolf-jp/ConvoPeq/actions/runs/46684526901>

---

## 3. Phase 1 測定報告書の整合性修正

対象: `doc/work113/20261201-2150_最終確認/report.md`

### 3-1. 元データとの照合結果

報告書の数値を raw データから再計算し、照合した。

| 項目 | 報告書 | 再計算 | 判定 |
|---|---:|---:|---|
| per-entry 測定 run 数 | 20 | 20 | 一致 |
| entry 総数 | 3,808 | 3,808 | 一致 |
| 50 ms 超過 | 0 | 0 | 一致 |
| 最大 latency | 27.0835 ms | 27.0835 ms | 一致 |
| driverWait 最大 | 20.8058 ms | 20.8058 ms | 一致 |
| ebrWait 最大 | 6.7755 ms | 6.7755 ms | 一致 |
| execWait 最大 | 0.0215 ms | 0.0215 ms | 一致 |
| tick p50 範囲 | 100.6106〜100.977 | 100.6106〜100.9770 | 一致 |

**指示の §4.1 に記載された数値は、すべて raw と一致した。**

### 3-2. 修正した箇所

| # | 箇所 | 修正前 | 修正後 |
|---|---|---|---|
| A | §1.7 | per-entry 計測を有効にした **21 run** | **20 run** |
| A | §1.7 表 | 133 件 = **12 run** | **11 run** |
| A | §1.7 本文 | 21 run のうち 1 run | 20 run のうち 1 run |
| B | §1.5 表 | 「`prepareToPlay` 回数と entry 数が全 20 run で 1 対 1 対応」 | **根拠なし**と明記。決定要因は EQ publish 回数 |
| C | §1.4 見出し | 「CoordinatorLoop の実駆動間隔（直接測定）」 | 「Message Thread timerCallback の tick 間隔（CoordinatorLoop とは別系統）」 |
| C | §1.4 本文 | tick リングの説明 | ISRCoordinatorLoop ではないと明示 |
| D | §1.5 表 | driverWait p50 だけで「滞留なし」 | **p50 だけでは結論しない**と修正。外れ値は保持 |
| D | §1.6 | 「判定には影響しない」 | **実測値として保持し、原因未確定**と明記 |
| E | §1.3a 追加 | （なし） | 独立検算の範囲を表で明示 |

### 3-3. 数値の再計算（B・E の根拠）

**B（prepareToPlay と entry 数の関係）**

指示のとおり、`entries = 92 + 41 × (EQ publish 回数 − 3)` が正しい式である。
raw の `retire_publishes.jsonl` から EQ publish 回数を数え、20 run すべてで
この式が成立することを確認した（残差 0）。

| entries | EQ publish | run 数 |
|---:|---:|---:|
| 92 | 3 | 4 |
| 133 | 4 | 11 |
| 379 | 10 | 3 |
| 420 | 11 | 2 |

合計 `4×92 + 11×133 + 3×379 + 2×420 = 3,808`。

**`prepareToPlay` の呼出回数と entry 数の 1 対 1 対応は、根拠がない。**
`[EQ_PREPARE]` の実測ログは保存されておらず、検証できない。報告書から削除した。

**E（独立検証できない項目）**

指示では「集計 JSON だけでは p99・domain 別内訳・run ごとの entry 数を再現できない」
とされていたが、**raw JSONL が保存されていたため、すべて再計算できた**。

| 項目 | 再計算結果 |
|---|---|
| p99（driverWait / ebrWait / execWait / latency） | 4.2021 / 3.5327 / 0.0097 / 8.3997 ms |
| domain 別（EQ 3,608 / EngineISR 200） | 最大 0.156 / 27.084 ms |
| run ごとの entry 数の式 | 20/20 で成立 |

集計 JSON（`ring-agg.json`）と raw の値も照合し、20 run すべてで一致した
（tick p50 の差は最大 0.048 ms、丸めの範囲）。

### 3-4. 結論の統一

報告書の結論を次の趣旨に統一した。

> 55 run を通じて観測された範囲では 50 ms 超過なし。判定可能 run は 39、
> 観測数不足による INCONCLUSIVE は 16、FAIL は 0。第 2 回 per-entry 計測
> 20 run・3,808 entries では最大 27.0835 ms、50 ms 超過 0 件。

55 run の判定内訳は raw から再集計して確認した。

| 回 | run | PASS | INCONCLUSIVE | FAIL |
|---|---:|---:|---:|---:|
| 第 1 回（`20261201-1913_次段階調査`） | 25 | 15 | 10 | 0 |
| 第 2 回（`20261201-2150_最終確認`） | 30 | 24 | 6 | 0 |
| **合計** | **55** | **39** | **16** | **0** |

20 run の per-entry 測定と、55 run 全体の判定結果は混同していない。
per-entry 測定は第 2 回の 30 run のうち 20 run である。

### 3-5. 独立検証できなかった項目

1. **`prepareToPlay` の呼出回数。** `[EQ_PREPARE]` の実測ログが残っていない。
   報告書から 1 対 1 対応の記述を削除した。
2. **driverWait 20.806 ms の原因。** 未確定のまま。推測で埋めていない。
3. **第 1 回 25 run の per-entry 内訳。** 第 1 回は per-entry 計測を行っていないため、
   entry 単位の生値は存在しない。`observations` の集計値のみである。

---

## 4. キャンペーン 3 Phase A — 監査の結果

### 4-1. 監査対象と実際の使用バージョン

| ファイル | 役割 | 状態 |
|---|---|---|
| `campaign.py` | 測定本体（条件復元・トレース解析・CSV 書き出し） | 現存。`campaign2.py` が読み込む |
| `campaign2.py` | キャンペーン 2 の起動（間隔ガード・上書き防止） | 現存 |
| `campaign_pair.py` / `judge_pair.py` | 近接ペア測定 | 現存（キャンペーン 3 では未使用） |
| `judge_gate.py` | 判定 | 現存。欠陥 1 件（§4-3） |
| `profile_guard.py` | `%APPDATA%\ConvoPeq` の退避・復元 | 現存 |
| `instrument.py` | 製品コードへ QPC マークを差し込む | 現存。`C:\VSC_Project\fix236` を前提 |
| fixtures | `device_settings.xml` / `learned_state.xml` / `noise_shaper_learn.xml` | **Dropbox から復元**（§4-4） |
| 測定バイナリ | `exe_post.exe` | **現存しない**（§4-5） |

Git commit: キャンペーン 1 は `9ba311dc`（2026-11-22 19:45:51）で記録されている。
同フォルダにキャンペーン 2 の CSV がある。

### 4-2. 実行フローの追跡と、失敗時の挙動

`campaign.py` の `run_once()` を追った。

| 段階 | 実装 | 失敗時の挙動（監査時点） |
|---|---|---|
| 環境確認 | なし | — |
| fixtures 読み込み | `prepare()` | `FileNotFoundError` で停止 |
| バイナリ選択 | モジュール定数 `EXE` | 起動時に存在確認あり |
| プロセス起動 | `Popen` | `OSError` は捕捉しない |
| 測定条件 | `prepare()` が APPDATA を書き換え | 失敗を検出しない |
| 標準出力・エラー | `DEVNULL`（捨てる） | 診断不能 |
| 終了コード | 0 以外で `SystemExit` | 正しい |
| CSV 記録 | 逐次 `write` + `flush` | **検証なし** |
| CSV 検証 | **なし** | — |
| 判定 | 別スクリプト | — |

### 4-3. 発見した問題

**問題 1: `campaign236.csv` の列ずれ（既存成果物の欠陥）**

ヘッダ 23 列に対し、データ行が 22 列しかない。80 行すべてで同じずれ。

```
header: ...,nsl,nsl_sha,ls,ls_sha,ds_sha
row   : ...,(空),0,(空),a101915f8ae34a1b
```

読み手によっては `ds_sha` が欠落し、`ls_sha` に本来 `ls` の値が入る。
判定に使う `cond` と `S1`〜`S4` は正しい位置にあり、**既存の判定結果は変わらない**。
ただし来歴が壊れている。`campaign236_c2.csv` は 23 列で正しい。

**修正**: 既存 CSV は独立した記録なので書き換えない。来歴は Dropbox の
アーカイブから復元して照合した（§4-4）。ずれの内容は次のとおり。

- `ls`（サイズ）が空、`ls_sha` に本来の `ls` の値、`ds_sha` が欠落
- `nsl` が空、`nsl_sha` に `0`（本来はサイズ）

値そのものは失われていない。列の対応だけが 1 つ手前にずれている。

**問題 2: `judge_gate.py` が存在しないファイルで traceback を出す**

```
FileNotFoundError: ... 'nonexistent.csv'
```

終了コードが **1** になる。1 は「測定条件が不合格」と同じコードである。
呼び出し側が「入力が壊れた」と「測定が不合格」を区別できない。

**修正**: `judge_campaign3.py` を新設し、読み取り失敗を **3** にした。
判定ロジックは変えていない（同じ入力で同じ判定になることを確認済み）。

**問題 3: `judge_gate.py` が来歴を見ない**

`cond` と `S1`〜`S4` だけを読む。`nsl_sha` / `ls_sha` / `ds_sha` は無視される。
そのため**別のバイナリや fixtures で測った CSV でも判定が通る**。

**修正**: `verify_provenance.py` を新設。`run_id` / `exe_sha` / `fixtures_sha` を
設定と突き合わせ、不一致なら不合格（exit 1）にする。
`judge_campaign3.py` にも `--expect-exe` を追加した。

**問題 4: 実行設定が暗黙の既定値に依存**

`campaign.py` の `EXE` / `FIX` / `WORK` / `LOG` はモジュール定数で、
**いずれも現在は存在しないパス**を指す。`campaign2.py` は `CONVOPEQ_C2_EXE`
だけ上書きできる。

**修正**: `campaign3.py` を新設。全設定を `settings.json` で必須にし、
欠落・不正・未知のキーは測定前に停止する。

**問題 5: CSV を検証せずに確定する**

`campaign.py` は逐次書き出してそのまま成果物にする。途中で落ちると
不完全な CSV が完成品として残る。

**修正**: `campaign3.py` は一時ファイルへ書き、列数・行数・型・重複・
条件ごとの件数を検証してから `os.replace` で確定する。
検証に落ちたら `<name>.incomplete` に退避し、完成品とは区別する。

**問題 6: 測定中に他の負荷を排除する仕組みがない**

`profile_guard.py` は APPDATA の退避・復元だけを行う。今回の指示で
「測定中は他のアプリの音声処理を走らせない」とあるが、自動検査はない。
**これは Phase A では自動化せず、Phase B の開始前に人手で確認する項目とした。**

### 4-4. fixtures と同一性の確認

両キャンペーンが使った fixtures は `%TEMP%` から消えていた。
しかし `campaign2_handoff.md` に「Dropbox の `/ConvoPeq-236-s2-20261122/fixtures/` に
同じものを置いてある」と記録があった。実際に取得して照合した。

| fixture | サイズ | SHA-256 先頭 16 | CSV 記録値 | 一致 |
|---|---:|---|---|---|
| `device_settings.xml` | 11,712 | `a101915f8ae34a1b` | `a101915f8ae34a1b` | **一致** |
| `learned_state.xml` | 850 | `af93fe777ff9ef59` | `af93fe777ff9ef59` | **一致** |
| `noise_shaper_learn.xml` | 278,394 | `556068237729cb42` | `556068237729cb42` | **一致** |

**3 つすべてがキャンペーン 1・2 の記録と一致した。** これで比較可能性が確保できる。
復元先は `%TEMP%\m24run\fixtures`（元のパス）。

この照合で、問題 1 の列ずれの解釈も確定した。`campaign236_c2.csv` の
`ds_sha` 列の値が `a101915f8ae34a1b` であり、`device_settings.xml` のハッシュと一致する。
つまりずれは「`ds_sha` の値が 1 列手前に入った」ものであり、値そのものは正しい。

### 4-5. 測定バイナリの同一性 — ここが唯一の未解決点

測定には `exe_post.exe` を使った。`instrument.py` が
`C:\VSC_Project\fix236` の 5 ファイルへ QPC マークを差し込んでビルドしたもの。
**`fix236` ツリーも `exe_post.exe` も現存しない。** Dropbox の `bin/` も空だった。

現行の `src/` を調べた結果:

| 計測マーク | 現行 `src/` |
|---|---|
| per-entry リング（`CONVOPEQ_RETIRE_RING`） | **あり**（`RetirePerEntryDump.cpp`） |
| S2 の区間マーク（`s2_begin` / `s2_end` など） | **なし** |
| `app_init_start` / `noise_begin` / `restore_begin` など | **なし** |

つまり現行 main の通常ビルドでは、**S2 の内訳を測れない**。
per-entry の retire 計測は動くが、キャンペーン 1・2 が測った `S2` は取れない。

**修正の選択肢は 2 つ。**

1. `instrument.py` を現行ソースに当てて instrumented build を作る。
   `DeviceSettings.cpp` のアンカーはすべて現存することを確認済み（§4-6）。
2. S2 のマークを製品コードへ恒久的に入れる。

指示 §16 で「製品コードを理由なく変更しない」とあるため、**1 を採る**。
測定専用のビルドを別ディレクトリで作り、製品コードは変更しない。

### 4-6. アンカーの一致確認

`instrument.py` が `DeviceSettings.cpp` に差し込むアンカーを、現行ソースと照合した。

| アンカー | 現行 `src/DeviceSettings.cpp` |
|---|---|
| `#include "DeviceSettings.h"` | 一致 |
| `namespace\n{` | 一致 |
| `loadSettings(...)` の冒頭 | 一致 |
| `deviceManager.closeAudioDevice();` | 一致 |
| `deviceManager.initialise (2, 2, xml.get(), false);` | 一致 |
| `ensureUsableChannelSelection(deviceManager);` + MMCSS コメント | 一致 |
| `bool hasBankedAdaptiveCoefficients = false;` | 一致 |
| ビット深度のコメント行 | 一致 |

8/8 が一致した。**`instrument.py` は現行ソースに適用できる見込みである。**
ただし実際に当ててビルドするのは Phase B の直前に行う（§9 の承認後）。

---

## 5. キャンペーン 3 専用の実行経路

`doc/work113/20261202-0053_キャンペ3/` に 5 本のスクリプトを作った。

| ファイル | 役割 |
|---|---|
| `campaign3.py` | 測定実行。設定検証・間隔ガード・CSV 検証・不完全時の退避 |
| `verify_provenance.py` | 来歴（バイナリ・fixtures・run_id）の照合 |
| `judge_campaign3.py` | 判定。`judge_gate.py` の 2 欠陥を修正 |
| `record_environment.py` | 実行環境の記録 |
| `settings.json` | キャンペーン 3 の設定（全項目を明示） |

### 5-1. 既存成果物の保護

- 出力は `campaign3.csv`。`campaign236*.csv` には触れない。
- 出力先が既に存在する場合は**測定前に停止**する（`--check` / `--dry-run` でも検出）。
- 既存 CSV を移動・削除して実行可能にする方法は採らない。
- 過去の測定結果を流用しない（`reference_csv` は判定の参照専用）。

実測で確認済み: 既存 CSV を置いた状態で `--check` を実行すると停止し、
**その CSV は 1 バイトも変わらない**。

### 5-2. 実行管理と測定ロジックの分離

- 測定 → `campaign3.py --run`
- 来歴検証 → `verify_provenance.py`
- 判定 → `campaign3.py --judge-only` または `judge_campaign3.py`
- 環境記録 → `record_environment.py`

**raw が保存されていれば、判定だけを再実行できる。** 測定をやり直さない。
判定に使う CSV は確定済みの成果物なので、判定ロジックを直しても測定は 1 回で済む。

### 5-3. CSV の安全な確定

1. `<out>.tmp` に書く
2. 列数・行数・型・重複・条件ごとの件数を検証
3. 通れば `os.replace` で `<out>` に確定
4. 落ちれば `<out>.incomplete` に退避し、測定済みの行は残す

異常終了時の raw トレース（`raw/c3_*.txt`）は消さない。

---

## 6. 測定条件の互換性

**変えていないもの**（キャンペーン 1・2 と同じ）:

| 項目 | 値 |
|---|---|
| 条件 | E0 / E1 / E2 / E3 |
| 回数 | 各条件 20 回（4×4 均衡ラテン方格を 5 周 = 80 測定） |
| 測定順 | `campaign.py` と同じ `ROW_ORDER` |
| デバイス | ASIO Voicemeeter（fixtures の `device_settings.xml` が指定） |
| fixtures | 3 ファイル。SHA-256 がキャンペーン 1・2 と一致 |
| `--cli-exit-ms` | 8000 |
| 判定条件 | 600 ms / IQR 30% / キャンペーン間差 10% / S4 300 ms・150 ms |
| ドリフト規則 | C-24（前半後半差と回帰の大きい方、増分の 20% 超で判定不能） |

**変えたもの**（実行管理のみ）:

| 項目 | 変更 | 比較可能性への影響 |
|---|---|---|
| 出力先・CSV 名 | `campaign3.csv` に分離 | なし |
| 設定の渡し方 | `settings.json` で必須化 | なし |
| CSV 列 | `run_id` / `exe_sha` / `fixtures_sha` を追加 | なし（既存列は不変） |
| CSV 確定 | 一時ファイル + 検証 | なし |
| 判定スクリプト | 来歴検証を追加 | なし（判定条件は不変） |

**測定対象バイナリだけは同一にできない**（§4-5）。当時の
`exe_post.exe` は失われている。`instrument.py` で現行ソースから作り直すため、
**バイナリとしては別物**になる。この点の扱いは §9 で承認を求める。

---

## 7. 事前テストの結果

3 本のテストスクリプトで **62 ケース**を実行し、すべて成功した。

### 7-1. 正常系

| ケース | 結果 |
|---|---|
| `--check`（設定・入力・出力先・間隔の確認） | 成功 |
| `--dry-run`（測定せず全経路を確認） | 成功 |
| 正しい fixtures をコピーした場合 | 成功 |
| 整形式 CSV を検証器が受理 | 成功 |
| 整形式 CSV を判定器が受理 | 成功 |
| 来歴一致の CSV を `verify_provenance.py` が受理 | 成功 |

### 7-2. 異常系（30 ケース）

PASS になる経路がないことを確認した。

| 分類 | ケース |
|---|---|
| 設定 | 設定ファイル不在 / JSON 不正 / 必須キー 8 種の欠落 / `rounds` 不正 2 種 / 日時不正 / 未知キー |
| 入力 | バイナリ不在 / fixtures ディレクトリ不在 / fixtures 改ざん / fixture 欠落 |
| 出力 | 既存 CSV あり / 作業ディレクトリを作れない |
| 判定入力 | 参照 CSV 不在 / 判定スクリプト不在 |
| 時間 | 48 時間未満（`--check` と `--dry-run` の両方） |
| CLI | モード未指定 / モード 2 つ同時 |

**既存 CSV は変更されないことも確認した**（内容が `sentinel` のまま）。

### 7-3. CSV 検証（16 ケース）

| 不正の種類 | 結果 |
|---|---|
| 空 / ヘッダのみ / 行数不足 | 拒否 |
| 列欠落 / フィールド数不一致 / ヘッダ不一致 | 拒否 |
| 非数値 / 負値 / 0（欠測） | 拒否 |
| 行の重複 / round+pos の重複 | 拒否 |
| 未知の条件 / 条件ごとの件数不均衡 | 拒否 |

### 7-4. 判定処理の異常系（5 ケース）

| 入力 | 結果 |
|---|---|
| 行数不足 / 非数値 / 負値 / 不均衡 / ヘッダ不一致 | exit 3 または 2 で拒否 |
| **存在しないファイル** | **exit 3**（修正前は traceback で exit 1） |

### 7-5. 来歴検証（7 ケース）

| 不正 | 結果 |
|---|---|
| 別バイナリ / 別 fixtures / 別 run_id | exit 1 |
| 1 つの CSV に 2 種類のバイナリ | exit 1 |
| round+pos の重複 | exit 1 |
| 同一条件内で S2/S4 が完全一致 | exit 1 |
| 行数不足 | exit 1 |

### 7-6. プロセス異常（2 ケース）

| ケース | 結果 |
|---|---|
| 起動できないバイナリ | exit 2。**CSV は確定しない** |
| 失敗理由の出力 | `STOP: could not start ...` を出す |

タイムアウトは実測していない（8 秒の測定に 120 秒の上限を設定している）。
コード上は `TimeoutExpired` を捕捉して `SettingsError` にし、CSV を確定しない。

---

## 8. 実行環境の記録

`environment.json` に記録した。

| 項目 | 値 |
|---|---|
| Git commit | `3929b4ca161a`（ブランチ `impl/p0-20261129`） |
| 作業ツリー | dirty（本作業の変更を含む） |
| バイナリ | `build\ConvoPeq_artefacts\Release\ConvoPeq.exe`、SHA-256 `29f84d2be0a0aaf0…` |
| fixtures | 3 ファイル、すべてキャンペーン 1・2 と一致 |
| OS | Windows 11（ビルド番号は `environment.json`） |
| CPU | 16 論理 |
| Python | 3.15 |

**このバイナリは S2 マークを持たないため、このままでは測定に使えない**（§4-5）。
Phase B の直前に instrumented build を作り、`environment.json` を再取得する。

---

## 9. Phase A 完了判定と、承認をお願いしたい点

### 9-1. 満たした条件

- ソースコード監査: 完了。欠陥 6 件を記録
- 発見した問題の修正: 完了（実行管理側のみ）
- 正常系テスト: 成功
- 異常系テスト: 成功（PASS になる経路なし）
- CSV 検証: 成功
- 判定処理の異常系: 成功
- raw 保存と再判定: 確認済み
- fixtures の同一性: 確認済み（3/3 一致）
- 48 時間要件: 充足（8 日 20 時間）
- ドライラン: 成功
- 既存成果物の不変: 確認済み
- 実行設定・実行コマンドの確定: 完了

### 9-2. 承認をお願いしたい点（1 点）

**測定バイナリを instrumented build で作り直すこと。**

当時の `exe_post.exe` は失われており、Dropbox の `bin/` も空だった。
一方、S2 の区間マークは製品コードに入っていないため、現行の通常ビルドでは
先行 2 回と同じ `S2` を測れない。

そこで Phase B の直前に、`instrument.py` を現行ソースへ当てて
**測定専用ビルド**を作る。製品コードは変更しない（別ディレクトリでビルドする）。

この選択の影響:

- **比較できる**: 測定条件・fixtures・判定条件・測定ロジックは同一。
  S2 の測り方（`s2_begin` から `s2_end`）も同じ。
- **比較できない**: バイナリそのものが違う。キャンペーン 1・2 は
  `fix236` ツリーのビルド、キャンペーン 3 は現行 main のビルドになる。
  コンパイラ版・フラグ・最適化は同じ設定で作るが、ソースは 9 日分進んでいる。

したがって、キャンペーン 3 の結果は
**「同じ条件・同じ fixtures で、現行 main の instrumented build を測った値」**
として読む。先行 2 回との差分には、時間経過だけでなく
ソースの変化も含まれる。この制約は報告書に明記する。

**代替案**: 測定をあきらめ、製品コードに S2 マークを恒久的に入れてから測る。
ただし指示 §16 が製品コードの変更を禁じているため、採らない。

### 9-3. Phase B で行うこと（承認後）

1. instrumented build を作る（`instrument.py apply` → Release ビルド → マーク確認）
2. バイナリの SHA-256 を確定し、`settings.json` と `environment.json` を更新
3. `--check` → `--dry-run` を再実行
4. `campaign3.py --run` で 80 測定（約 15 分）
5. `verify_provenance.py` で来歴検証
6. `judge_campaign3.py` で判定
7. raw CSV と判定結果を別々に保存
8. Issue #252 へ結果を記録（既存 CSV は書き換えない）

---

## 10. 製品コードと既存成果物への影響

| 対象 | 変更 |
|---|---|
| `src/` 配下の製品コード | **なし** |
| Retire / Epoch / Deferred Delete / CoordinatorLoop | **なし** |
| キャンペーン 1 の成果物（`campaign236.csv` など） | **なし**（git status クリーン） |
| キャンペーン 2 の成果物（`campaign236_c2.csv`） | **なし** |
| `judge_gate.py` | **なし**（欠陥は新スクリプトで回避） |
| 既存の `%APPDATA%\ConvoPeq` | **なし**（キャンペーン 3 は専用ディレクトリ） |

作成したファイルは `doc/work113/20261202-0053_キャンペ3/` と
`doc/work113/20261130-0741_CI保護/`（CI ログ）のみ。

---

## 11. 未完了項目

1. **Phase B（実測）。** §9-2 の承認待ち。
2. **計測器の追加負荷の評価。** キャンペーン 1・2 は per-entry リング ON/OFF を
   比較したが、キャンペーン 3 では行っていない。Phase B で wall time を記録する。
3. **キャンペーン 1 の CSV 列ずれ。** 記録として残す。書き換えない。

---

## 参照

- Issue #252（キャンペーン 3 の要求）
- Issue #305（本監査で見つけた欠陥）
- `doc/work113/20261122-1944_236ゲート改定/campaign2_handoff.md`
- `doc/work113/20261201-2150_最終確認/report.md`（Phase 1 修正対象）
- `doc/work113/20261201-1913_次段階調査/report.md`（第 1 回 25 run）
