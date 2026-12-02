# キャンペーン 3 Phase A — R8 再監査対応報告

対象 Issue: #252
修正前 HEAD: `8a1ae591`（R7 対応報告のコミット）
コード修正 HEAD: `6444e5b4`
報告日: 2026-12-02

Phase A: **未承認**
Phase B / 正式 80 回 / `campaign3.csv` 正式生成 / push / main merge: **未実施**

---

## 9.0 結論

| 項目 | 結論 |
|---|---|
| 修正結果 | 指示された 6 件（H-1、M-1、JSON 厳密性、L-1、CloseFailure、O_BINARY）をすべて実装した。コード修正は `6444e5b4` |
| 回帰テスト | 7 スイート **488 ケース、失敗 0**。修正前コードでは同時点の 4 スイートで **16 失敗**（`test_campaign3` 3、`test_verify_provenance` 12、`test_csv_and_judge` 1、`test_job_object` 0） |
| H-1 | `os.fdopen()` 失敗時に FD を閉じ、0 バイトの最終ファイルを削除する。再公開が成功することを実測した |
| M-1 | `wall_s` の上限を `campaign3.wall_seconds_acceptable()` に統一した。`timeout_seconds` は settings から取得し、型と値を検証する。ハードコードはない |
| JSON 厳密性 | settings の読み込みに `parse_constant=_reject_constant` を適用し、`NaN` / `Infinity` / `-Infinity` を exit 3 で拒否する。未使用の `NON_NEGATIVE` / `STRICTLY_POSITIVE` は削除した |
| L-1 | `cond` は厳密一致のみ。`" E0 "` と空文字は未知の条件として exit 3 で拒否する |
| CloseFailure | `__init__` 後の不要な文字列リテラルを削除した。`JobError` の docstring は変えておらず、挙動の変更はない |
| O_BINARY | `getattr(os, "O_BINARY", 0)` に変更した。Windows の全スイートは通る。POSIX での動作は未実行であり、POSIX 対応完了とは報告しない |
| B-14〜B-17 | 指示に列挙された項目は現行コードで確認した。監査全文は依然として未取得であり、列挙外は未確認。**解消済みとは扱わない** |
| Phase A | **未承認**。B-14〜B-17 の全文、テストログの未コミット、第三者の再実行不在などが残る |
| Phase B | **未実施**。正式 80 回、`campaign3.csv` の正式生成、push、main merge は行っていない |

---

## 9.1 Git 状態

| 項目 | 値 |
|---|---|
| branch | `impl/p0-20261129` |
| 作業前 HEAD | `8a1ae591ca69` |
| コード修正 commit | `6444e5b4`（H-1〜O_BINARY） |
| 報告 commit | 本コミット（`git log -1 --oneline` で確認） |
| upstream | `gh/impl/p0-20261129` @ `27f838cf` |
| ahead / behind | 26 / 0 |
| キャンペーン 3 の未コミット | 報告コミット後に `test-logs/` と各 `test-*-sandbox/`（いずれも未追跡） |
| push | なし |
| main merge | なし |

作業前の状態は `phase-a-state-before-r9.json`、作業後は `phase-a-state-after-r9.json` に記録した。作業対象外の変更（`.github/scripts/*`、`config/publication_manifest.json`、`opencode.json`、他作業の `report.md`）には触れていない。

旧コードでの再現は `%TEMP%\c3-old-r9` に `8a1ae591` のスクリプトを展開して行った。結果は `r9-reproduction-before.json` に保存した。修正前の `test_campaign3.py` は、テスト側が `OSError` を捕まえていなかったため `test_campaign3.py:565` で未捕捉例外により中断した。テスト側で `SettingsError` と `OSError` の両方を記録するようにしたうえで再実行し、131 ケース中 3 失敗という形で欠陥を再現した。

---

## 9.2 修正項目一覧

| ID | 修正内容 | 変更ファイル | 新規テスト | 修正前 | 修正後 |
|---|---|---|---|---|---|
| H-1 | `os.fdopen()` 失敗時の FD 解放と最終ファイル削除 | `campaign3.py` | 2 | 3 失敗（未捕捉例外を含む） | 0 |
| M-1 | `wall_s` 上限の統一、`timeout_seconds` の取得と検証 | `verify_provenance.py` | 20 | 12 失敗 | 0 |
| JSON | `parse_constant` による非有限値の拒否、未使用定数の削除 | `verify_provenance.py` | 3 | 3 失敗 | 0 |
| L-1 | `cond` の厳密一致 | `judge_campaign3.py` | 2 | 1 失敗 | 0 |
| CloseFailure | 残存する文字列リテラルの削除 | `win_job.py` | 0 | 0 失敗（挙動の欠陥ではない） | 0 |
| O_BINARY | 移植可能なフォールバック参照 | `campaign3.py` | 1 | 1 失敗（ソース検査） | 0 |

新規テストは 25 ケース（`test_campaign3` +3、`test_csv_and_judge` +2、`test_verify_provenance` +20）。テストの削除と期待値の緩和はしていない。

---

## 9.2a 個別対応

### H-1 `_publish_exclusive()` の `os.fdopen()` 失敗

**旧コードでの挙動**

`os.link` が失敗して排他的コピーへ入り、`os.fdopen(fd, "wb")` が例外を出した場合、修正前は FD を `finally` で閉じるものの、`O_CREAT | O_EXCL` で作った最終パスの 0 バイトファイルを削除していなかった。

| ケース | 修正前の挙動 |
|---|---|
| `os.fdopen` 失敗 | `OSError` がそのまま外へ出る。最終パスに 0 バイトファイルが残る（`out=True`） |
| 失敗後の再実行 | 残ったファイルが `FileExistsError` になり、公開できない |
| テストスイート | 未捕捉例外で中断（要約行が出ない） |

**修正**

- `fd` の所有権は `os.fdopen()` が成功した時点でだけ `dst` へ移す
- `fdopen` が失敗したら、`os.fstat(fd)` で記述子がまだ有効か確認してから閉じる。`fdopen` が内部で閉じていた場合の二重 close を避ける
- 閉じた後に最終パスを `os.unlink()` する。削除に失敗した場合は、その事実をエラー文へ足す
- `KeyboardInterrupt` / `SystemExit` は型を変えず再送出し、後始末の詳細を `add_note` で付ける
- コピー元 `tmp_path` は失敗時も残す。エラー文の退避先と実際に残るファイルを一致させている

**テスト（新規 2 件）**

1. `os.fdopen` 失敗で `SettingsError` になり、最終パスが存在せず、FD が閉じており（`fstat` が失敗する）、`tmp_path` の内容が無傷であること
2. その直後に同じパスへ再公開でき、内容が一致し、`tmp_path` が消えること

既存の H-1 テスト（`write` / `flush` / `fsync` 失敗、`KeyboardInterrupt`、`SystemExit`、`RuntimeError`、上書き拒否、退避先の一致）はすべて維持している。

**結果**

| | 修正前 | 修正後 |
|---|---|---|
| `test_campaign3.py` | 131 ケース中 3 失敗（H-1 2、O_BINARY 1）、未補足時は中断 | 131 ケース、0 失敗 |
| 最終パスの残骸 | あり | なし |
| 失敗後の再公開 | `FileExistsError` | 成功 |

### M-1 `wall_s` の上限と `timeout_seconds`

**旧コードでの実測**

`verify_provenance.py` の `_check_numbers()` は `wall_s` を「有限かつ正」とだけ検査していた。`campaign3.validate_csv()` は `0 < wall_s <= timeout_seconds + 60.0` を要求するため、上限を超える値（例: timeout 120 秒に対して 180.001）を provenance 検証だけが受理した。`timeout_seconds` 自体は settings から読んでいなかった。

**修正**

- `settings["timeout_seconds"]` を必須キーに加え、`bool` を除く整数で 1〜3600 の範囲を要求する
- `wall_s` の判定を `campaign3.wall_seconds_acceptable(value, timeout_seconds)` に置き換えた。上限値は `campaign3.wall_upper_bound()` が返す `timeout_seconds + WALL_GRACE_SECONDS`（60.0 秒）であり、`verify_provenance.py` 側に数値を持たない
- `_check_numbers()` へ `timeout_seconds` を渡すようにした

**テスト（新規 20 件）**

- `wall_s` の境界: 0.004（受理）、180.0（受理）、180.001（拒否）、0（拒否）、負値（拒否）
- CSV 検証と provenance 検証の一致: 0.0001、0.004、179.999、180.0、180.001 の 5 点で、両者の受理・拒否が一致すること
- `timeout_seconds` の不正: 欠落、0、`true`、`"120"`、3601、`NaN`、`Infinity`（いずれも exit 3）
- settings JSON の `NaN` / `Infinity` / `-Infinity`（いずれも exit 3）

**結果**

| | 修正前 | 修正後 |
|---|---|---|
| `wall_s=180.001`（timeout 120） | 受理（`rc=0`） | 拒否（`rc=3`） |
| 不正な `timeout_seconds` | 未検査 | 拒否（exit 3） |
| `test_verify_provenance.py` | 111 ケース中 12 失敗 | 111 ケース、0 失敗 |

### JSON 厳密性

Python の `json` は既定で `NaN` / `Infinity` / `-Infinity` を受理する。`verify_provenance.py` の settings 読み込みに `parse_constant=_reject_constant` を渡し、非有限値を構文解析の段階で拒否するようにした。エラーは既存の `ValueError` 経路に乗り、`settings is not valid JSON: non-finite value NaN` として exit 3 になる。

`NON_NEGATIVE` と `STRICTLY_POSITIVE` はどこからも参照されていなかったため削除した。`ZERO_ALLOWED` と `CPU_FIELDS` は `campaign3` から取得して実際に使っている。

`campaign3.load_settings()` は変更していない。必須キーはすべて型検証され（`rounds` / `exit_ms` / `timeout_seconds` は整数、パス類は文字列、`fixtures` は辞書、日時は変換）、未知キーは拒否される。非有限値が測定パラメータとして残る経路がないため、runner 側のパーサーへは手を入れていない。

### L-1 `cond` の厳密一致

**旧コードで確認したこと**

未知条件の検出は `(r.get("cond") or "").strip()`、行の抽出は `r.get("cond") == cond` だった。`" E0 "` は検出を通過し、`E0` の抽出から外れる。その結果、「未知の条件」ではなく「E0 の行数が足りない」という誤った理由で exit 3 になっていた。

**修正**

- 未知条件の判定と行の抽出で同じ生値を使う。前後の空白を落とさない
- `None` も未知として扱う。並び順は `(c is None, str(c))` で安定させた
- 抽出側にも、正規化をしないことを示すコメントを置いた

**テスト（新規 2 件、既存 1 件を維持）**

| 入力 | 修正前 | 修正後 |
|---|---|---|
| `E9` | exit 3（未知） | exit 3（未知） |
| `" E0 "` | exit 3（E0 の行数不足） | exit 3（未知。`' E0 '` を表示） |
| 空文字 | exit 3（未知） | exit 3（未知） |

**結果**: `test_csv_and_judge.py` は 56 ケース、0 失敗。旧コードでは `" E0 "` の 1 件が失敗した。

### CloseFailure の残存文字列リテラル

`CloseFailure.__init__` の直後に、クラス本体の一部でも docstring でもない文字列リテラルが残っていた。これを削除した。`JobError` の docstring は元の文のまま維持しており、例外の型・属性・メッセージに変更はない。`test_job_object.py` は 108 ケース、0 失敗（修正前も同じ）。

### O_BINARY の参照

`os.O_BINARY` は Windows にしかない。排他的コピーの `os.open` で直接参照すると、POSIX では `AttributeError` になる。`getattr(os, "O_BINARY", 0)` に変更し、名前が無い環境では 0 として扱うようにした。

テストはソースに `getattr(os, "O_BINARY", 0)` があり、直接参照が残っていないことを確認する。Windows では 7 スイートすべてが通る。POSIX では実行していない。この変更は呼び出し地点の属性エラーを避けるものであり、Job Object など Windows 専用機能を含むキャンペーン全体の移植を意味しない。

---

## 9.2b B-14〜B-17 の確認範囲

監査レポートの全文は、リポジトリ、Issue #252 のコメント、セッションの索引、一時ファイルのいずれにも存在しない。手元にあるのは、R6 の指示文に列挙されていた項目と、それを記録した `r6-reaudit-response.md` §R6-12 である。指示文は B-14 の途中で切れており、B-15 以降は列挙された項目だけが分かっている。

列挙項目は現行コードで次のように確認した。

| ID | 列挙されていた要求 | 現行コードでの確認 |
|---|---|---|
| B-14 | `load()` が余剰列・欠損列・空ヘッダ・重複ヘッダを exit 3 にする | `judge_campaign3.py` の `load()`（88 行〜）が欠損・余剰・空・重複を `unusable()` で拒否する |
| B-14 | docstring の終了コードを実際に合わせる | 冒頭の `Exit codes` が provenance 不一致 1、drift 2、入力不良 3 を示す |
| B-14 | `parse_fixture_fingerprint()` が `name=16桁小文字hex` を必須にする | 207 行〜。`=` の欠落、16 文字以外、非 hex、重複を拒否する |
| B-15 | 全アンカー成功後にだけヘッダとソースを書く | `instrument_c3.py` 397 行〜。失敗時は「何も書いていない」と表示する |
| B-15 | `dump()` のパス取得と open を Windows API にする | `GetEnvironmentVariableW`（234 行）と `_wfopen_s`（240 行）を使用 |
| B-15 | 不要な `CONVOPEQ_M236_REINIT` ブロックを削除 | 実行コードには無い。86 行の説明コメントだけが残る |
| B-15 | REPO とその配下・REPO を含むディレクトリを `realpath` で拒否 | 335 行〜354 行で正規化して比較している |
| B-15 | `instrument.py` を `environment.json` に記録 | `instrumentation.anchor_source_sha256` と `anchor_source_bytes` を記録済み |
| B-16 | `sh()` の非ゼロ終了を `SystemExit` にし、空文字を実値にしない | 70 行〜80 行 |
| B-16 | `JUDGE_EXPECTATIONS` を `campaign3` から参照する | 45 行で代入し、147 行で記録に使う |
| B-17 | `PROCESS_ALL_ACCESS_BITS` と未使用の `close_before` を削除 | `win_job.py` にどちらも存在しない（grep 0 件） |
| B-17 | `lpApplicationName` を NULL にする方針をコメント化 | 768 行〜に理由付きで記載 |
| B-17 | テスト終了時に一時ファイルと成功時 sandbox を削除 | 各スイートの後始末で実施。今回の 7 スイートは宣言した `test-*` ディレクトリ以外を残さない |

したがって、**列挙された範囲は実装済みで、現行コードにも残っている**。しかし、これは B-14〜B-17 の全体を確認したことにはならない。B-14 の列挙外の要求、B-15〜B-17 の列挙外の要求は未確認である。`ConvoPeq.md` に見える `B-15` / `B-17` は学習係数ファイルの移行と ASIO ブラックリストの話であり、この監査の番号とは無関係である。

B-14〜B-17 を解消済みとするには、監査レポート全文の提供を受け、指摘 ID・対象・再現条件・判定基準・証拠・結果を突き合わせる必要がある。**現時点では未解決**として扱う。

---

## 9.3 回帰テスト

**実行条件**

| 項目 | 値 |
|---|---|
| コマンド | `C:\Python315\python.exe <suite>.py` |
| cwd | `C:\VSC_Project\integ\ConvoPeq\doc\work113\20261202-0053_キャンペ3` |
| Python | 3.15.2（MSC v.1951 64 bit） |
| 対象 commit | `6444e5b4`（キャンペーン 3 のファイルは clean） |
| OS | Windows 11 x64 |

**修正後（7 スイート）**

| スイート | ケース | 失敗 | 時間 |
|---|---:|---:|---:|
| `test_campaign3.py` | 131 | 0 | 9.8 s |
| `test_csv_and_judge.py` | 56 | 0 | 2.1 s |
| `test_verify_provenance.py` | 111 | 0 | 17.6 s |
| `test_process_failures.py` | 31 | 0 | 6.9 s |
| `test_job_object.py` | 108 | 0 | 16.5 s |
| `test_success_path.py` | 28 | 0 | 0.7 s |
| `test_abnormal_exit.py` | 23 | 0 | 5.8 s |
| **合計** | **488** | **0** | |

**旧コード（同時点のテストを適用）**

| スイート | ケース | 失敗 | 内容 |
|---|---:|---:|---|
| `test_campaign3.py` | 131 | 3 | H-1 の 2 件、O_BINARY の 1 件。テスト側の捕捉前は未捕捉 `OSError` で中断 |
| `test_verify_provenance.py` | 111 | 12 | `wall_s` 上限 2 件、`timeout_seconds` 7 件、JSON 非有限値 3 件 |
| `test_csv_and_judge.py` | 56 | 1 | `" E0 "` を未知条件として拒否しない |
| `test_job_object.py` | 108 | 0 | CloseFailure の文字列リテラルは挙動に影響しない |
| **合計** | **406** | **16** | |

テストは 463 ケースから 488 ケースへ増えた。増分は今回追加した 25 ケースである。既存ケースの削除、期待値の緩和、スキップはしていない。

**ログ**

- 今回のログは `test-logs/` 直下の 7 ファイルと `summary.json`。`summary.json` の `git_head` は `6444e5b4`
- R7 のログは上書きせず `test-logs/round-r7-72561b80/` に保存した
- 各ログの SHA-256 とサイズは `environment.json` の `test_logs` に記録した
- `environment.json` の SHA-256 は `1ef3f6285cac8d009fc3eb8be301a55901349ca94361439b61c3aabe9cd0eb56`（8,896 B）
- `test-logs/summary.json` の SHA-256 は `d42d7a2f6f1d205328f3865e9d328f130c3c94751d3707b7f5356cfc8f63e905`（2,675 B）
- `test-logs/` は未コミットである。`environment.json` の `git.test_logs_committed` は `false`

計測用バイナリは `adff800327e322b712ba54f7bfea6de073467d3e4a436bbee0211a6292c4f3f0`（48,205,824 B）のまま。今回は `instrument_c3.py` と計測ヘッダを変更していないため、R7 で確認した E2 の結果を維持し、再ビルドと E2 の再実行はしていない。

---

## 9.4 Phase A の状態

**未承認**。今回の修正で次の点は前進した。

- 指示された 6 件を実装し、修正前コードで 16 失敗することを実測した
- `wall_s` の判定を runner と provenance で同じ関数に統一した
- 非有限値と空白付き `cond` を入力段階で拒否するようにした
- H-1 の再公開不能を解消した
- 7 スイート 488 ケース、失敗 0

承認を妨げる要因は残っている。

| 要因 | 状態 |
|---|---|
| B-14〜B-17 の監査全文 | 未取得。列挙外の指摘を照合できない |
| テストログ | 未コミット。第三者の再実行もない |
| ハードリンク非対応 FS の公開 | 排他的だが非アトミック |
| Windows ACL | 読み取りだけでは正確に評価せず、`--run` 開始時に検出する契約 |
| M-4 の並行性 | 計測ヘッダ単体の測定であり、実製品の同時呼び出しではない |

---

## 9.5 Phase B の状態

**未実施**。正式 80 回、`campaign3.csv` の正式生成、push、main merge は行っていない。Phase B を開始する条件は、Phase A の承認と B-14〜B-17 の照合完了である。今回の作業でも測定条件・判定基準は変えていない。

---

## 9.6 成果物

| ファイル | 内容 |
|---|---|
| `r8-reaudit-response.md` | 本報告 |
| `environment.json` | commit、バイナリ、fixture、スクリプト、テスト、ログの SHA-256 |
| `test-logs/summary.json` | 7 スイートの件数・時間・ログハッシュ |
| `test-logs/*.log` | 今回の実行ログ（7 ファイル） |
| `test-logs/round-r7-72561b80/` | R7 のログ（保存） |
| `phase-a-state-before-r9.json` | 作業前の Git 状態とファイルハッシュ |
| `phase-a-state-after-r9.json` | 作業後の Git 状態とファイルハッシュ |
| `r9-reproduction-before.json` | 修正前コードでの再現結果 |

---

## 9.7 未解決事項

| ID | 理由 | 影響 | 次の行動 |
|---|---|---|---|
| B-14〜B-17 の監査全文 | 作業環境に無い。B-14 は途中まで、B-15 以降は列挙項目のみ | 列挙外の指摘が残る可能性 | 全文の提供を受け、ID ごとに対応表を作る |
| テストログの未コミット | 方針により `test-logs/` をコミットしていない | 証拠の再現性が弱い | コミット可否を判断してもらう |
| 第三者の再実行 | 作者環境のみ | 環境依存の見落とし | 独立環境での実行 |
| ハードリンク非対応 FS | 排他的公開は非アトミック | 公開中のクラッシュで不完全な CSV が残り得る | 受容するか、別の公開方式を検討 |
| Windows ACL | 読み取りだけの評価をしていない | `--check` が書けない場所を書けると表示し得る | `--run` のプローブで検出する現行契約を維持 |
| M-4 の並行性 | ヘッダ単体の測定 | 実製品の同時呼び出しは未測定 | 必要なら製品経路での測定を追加 |

以上。
