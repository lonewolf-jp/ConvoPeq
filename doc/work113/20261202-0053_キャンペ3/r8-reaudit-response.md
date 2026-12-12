# キャンペーン 3 Phase A — R8 再監査対応報告

対象 Issue: #252
修正前 HEAD: `8a1ae591`（R7 対応報告のコミット）
コード修正 HEAD: `6444e5b4`
報告日: 2026-12-02

Phase A: **承認済み**（2026-12-02、Owner 判断。§9.4 参照）
Phase B / 正式 80 回 / `campaign3.csv` 正式生成 / push / main merge: **未実施**

---

## 9.0 結論

| 項目 | 結論 |
|---|---|
| 修正結果 | 指示された 6 件（H-1、M-1、JSON 厳密性、L-1、CloseFailure、O_BINARY）をすべて実装した。コード修正は `6444e5b4` |
| 回帰テスト | 7 スイート **488 ケース、失敗 0**。修正前コードでは同時点の 4 スイートで **16 失敗**（`test_campaign3` 3、`test_verify_provenance` 12、`test_csv_and_judge` 1、`test_job_object` 0）。**2026-12-02 に 7 スイートを 2 回再実行し、2 回とも 488 / 0 を確認（81.3 秒、62.7 秒）** |
| H-1 | `os.fdopen()` 失敗時に FD を閉じ、0 バイトの最終ファイルを削除する。再公開が成功することを実測した |
| M-1 | `wall_s` の上限を `campaign3.wall_seconds_acceptable()` に統一した。`timeout_seconds` は settings から取得し、型と値を検証する。ハードコードはない |
| JSON 厳密性 | settings の読み込みに `parse_constant=_reject_constant` を適用し、`NaN` / `Infinity` / `-Infinity` を exit 3 で拒否する。**適用は `verify_provenance.py` の 1 か所だけ**で、`campaign3.load_settings()` は素の `json.load()` のまま（型検証で結果的に拒否）。未使用の `NON_NEGATIVE` / `STRICTLY_POSITIVE` は削除した |
| L-1 | `cond` は厳密一致のみ。`" E0 "` と空文字は未知の条件として exit 3 で拒否する |
| CloseFailure | `__init__` 後の不要な文字列リテラルを削除した。`JobError` の docstring は変えておらず、挙動の変更はない |
| O_BINARY | `getattr(os, "O_BINARY", 0)` に変更した。Windows の全スイートは通る。POSIX での動作は未実行であり、POSIX 対応完了とは報告しない |
| B-14〜B-17 | 指示に列挙された 13 項目は現行コードで確認した。原文は 4 経路の探索で見つからないが、**Owner が「列挙 13 項目で全量」と判断し、監査範囲を確定**（§9.4）。原文が無い事実は記録として残す |
| M-4 | 計測ヘッダ `M236Trace.h` **単体**のマイクロベンチマーク。製品全体の同時実行性能ではない。§9.2a に測定範囲を明記 |
| Phase A | **承認済み**（2026-12-02、Owner 判断）。「B-14〜B-17 は列挙 13 項目で全量」として分類 A を解消。原文は今も無い点は §9.4 と §9.7 に記録 |
| Phase B | **未実施**。正式 80 回、`campaign3.csv` の正式生成、push、main merge は行っていない。**承認は Phase B の開始を含まない** |

**本訂正（2026-12-02 追記）で直したもの**: `wall_s=180.001` の期待終了コード `rc=3` → `rc=1`（§9.2a）、`ahead` の時点明示（§9.1）、JSON 厳密性の対象範囲（§9.2a）、M-4 の測定範囲（§9.2a）、B-14〜B-17 の探索記録と別系統 B 番号の注意（§9.2b）、残存リスクの 4 分類（§9.7）。**実装コードは変更していない。**

---

## 9.1 Git 状態

| 項目 | 値 |
|---|---|
| branch | `impl/p0-20261129` |
| 作業前 HEAD | `8a1ae591ca69` |
| コード修正 commit | `6444e5b4`（H-1〜O_BINARY） |
| 報告 commit | 本コミット（`git log -1 --oneline` で確認） |
| upstream | `gh/impl/p0-20261129` @ `27f838cf` |
| ahead / behind（R8 実装コミット `6444e5b4` 時点） | 26 / 0 |
| ahead / behind（報告訂正コミット `983e01c5` 時点） | 28 / 0 |
| ahead / behind（本訂正時点の HEAD） | 下の「時点の区別」を参照 |
| キャンペーン 3 の未コミット | `test-logs/` と各 `test-*-sandbox/`（いずれも未追跡） |
| push | なし |
| main merge | なし |

**時点の区別（2026-12-02 追記）**

`ahead=26` は誤りではない。これは `phase-a-state-after-r9.json` が記録した **R8 実装コミット `6444e5b4` 時点**の値である。実測で確認した。

| 基準 commit | upstream `27f838cf` からの ahead / behind | 意味 |
|---|---|---|
| `6444e5b4` | 26 / 0 | R8 のコード修正。`phase-a-state-after-r9.json` が記録した時点 |
| `989e1f7e` | 27 / 0 | R8 報告書 |
| `983e01c5` | 28 / 0 | 報告書の訂正。作業指示に記載の基準 HEAD |
| 本訂正の作業開始時 HEAD | 55 / 0 | 以降の graphify 作業コミット 27 件を含む |

したがって「26 を 28 に置き換える」のではなく、**どの時点の値かを明記する**のが正しい。スナップショットの数値はその取得時点のものであり、現在の Git 状態とは別である。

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
| `wall_s=180.001`（timeout 120） | 受理（`rc=0`） | 拒否（**`rc=1`**） |
| 不正な `timeout_seconds` | 未検査 | 拒否（exit 3） |
| `test_verify_provenance.py` | 111 ケース中 12 失敗 | 111 ケース、0 失敗 |

**`rc` の訂正（2026-12-02 追記）**

初版はこのケースの期待終了コードを `rc=3` と書いていた。これは誤りで、正しくは **`rc=1`** である。根拠は次の 3 点。

1. `verify_provenance.py` の `main()` は、値の検証エラーをすべて `problems` リストへ積む（`_check_numbers()` の `wall_s` 分岐は 118〜124 行）。最終行は `raise SystemExit(0 if not problems else 1)` であり、`problems` が 1 件でもあれば `1` を返す。
2. `exit 3` を返すのは `unusable()`（143〜145 行）だけであり、これは「入力が読めない・形が壊れている」場合に限る。`wall_s` の上限超過は CSV は読めており行も揃っているため `unusable()` を通らない。
3. 実測でも `rc=1` である。`test-logs/test_verify_provenance.log` の該当行は
   `PASS  M-1 CSV and provenance agree on wall_s=180.001  csv_ok=False csv_rc=1 verify_rc=1`
   であり、`test-logs/` のログ自体が初版の `rc=3` と矛盾していた。

したがって初版は、報告書の本文だけが実測ログと食い違っていた。今回 `rc=1` に統一した。`wall_s` 以外の終了コード（`timeout_seconds` の不正と settings の非有限値は `exit 3`、provenance 不一致は `rc=1`）は、ソースとログの両方で一致していることを確認した。

### JSON 厳密性

Python の `json` は既定で `NaN` / `Infinity` / `-Infinity` を受理する。`verify_provenance.py` の settings 読み込みに `parse_constant=_reject_constant` を渡し、非有限値を構文解析の段階で拒否するようにした。エラーは既存の `ValueError` 経路に乗り、`settings is not valid JSON: non-finite value NaN` として exit 3 になる。

`NON_NEGATIVE` と `STRICTLY_POSITIVE` はどこからも参照されていなかったため削除した。`ZERO_ALLOWED` と `CPU_FIELDS` は `campaign3` から取得して実際に使っている。

**対象範囲（2026-12-02 追記）**

`parse_constant=_reject_constant` を適用したのは **`verify_provenance.py` の settings 読み込み 1 か所だけ**である。すべての JSON 入力が同じ検証を受けるわけではない。

- `campaign3.load_settings()` は今も素の `json.load(fh)`（183 行）を使う。`NaN` / `Infinity` は構文解析を通る。
- ただし `load_settings()` の後段の型検証が結果的に非有限値を弾く。実測では `rounds: NaN` は
  `rounds must be an integer, got nan`、`exit_ms: Infinity` は `exit_ms must be an integer, got inf`、
  `campaign_id: NaN` は `campaign_id must be a non-empty string`、`fixtures` の値 `NaN` は
  `must map to a 16-character lowercase sha256 prefix` で、いずれも `SettingsError` になった。
- つまり runner 側は「**非有限値を名指しで拒否している**」のではなく「**型が違うので結果的に拒否している**」。
  `float` を許すフィールドを将来追加すると、`NaN` がそのまま通る。今回そこは変更していない（範囲拡大を避ける）。
- `judge_campaign3.py` の CSV 読み込みも `parse_constant` を使わない。CSV のセルは `float()` 変換と範囲検査を通るため、現状の列では非有限値は残らない。

将来の改善候補として、JSON を読む 3 か所（`verify_provenance` / `campaign3` / `judge`）で `parse_constant` を共通化する案を記録する。今回は実装しない。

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

### M-4 の測定範囲（2026-12-02 追記）

M-4 の数値は **計測ヘッダ `M236Trace.h` 単体のマイクロベンチマーク**であり、製品全体の同時実行性能の証拠ではない。R7 報告 §M-4 の表を、R8 の実測ログと突き合わせた結果は次のとおり。

| 項目 | R7 報告の記載 | R8 のログ（`test-logs/test_campaign3.log`） | 判定 |
|---|---|---|---|
| 逐次 mark | 425 ns/mark | 439 ns/mark | 同一手順の再実行。差は測定ばらつきの範囲 |
| 同時 mark（8 スレッド） | 7,550 ns/mark | 7,005 ns/mark | 同上。**単一マシン・単一実行の値**であり分布は取っていない |
| S2 区間内の mark 数 | 39 | 39 | 一致。E2 trace の `s2_begin`〜`s2_end` を数えて確認 |
| 39 mark の追加コスト | 0.29 ms | 0.27 ms | 乗算のみ。実測ではない |
| S2 区間長 | 570.9 ms | 570.85 ms（QPC 10 MHz で再計算） | `s2_end - s2_begin` = 5,708,534 tick。一致 |

**測定対象の限界**

- 測っているのは `M236Trace.h` の `mark()` のコストだけである。`prepareToPlay` や製品の音声スレッドを含む経路ではない。
- 8 スレッドの同時 mark はテスト用ハーネスが意図的に作った競合であり、製品が同じ状況になることを示すものではない。
- したがって「製品の同時実行時の競合コストが 0.27 ms である」とは読めない。言えるのは「**ヘッダ単体で、この 1 台では、39 mark の追加が S2 区間 570 ms に対して 0.3 ms 程度**」までである。
- S2 のゲートは中央値 600 ms と IQR/median 30% であり、0.3 ms は分解能に埋もれる。この結論自体は測定対象がヘッダ単体でも変わらない（mark のコストが製品経路で増える可能性は残る）。

`processBlock` にアンカーが無いことは別途テストで確認している（A-05）。RT スレッドから mark を呼ばない設計は維持されている。

---

## 9.2b B-14〜B-17 の確認範囲

### 原文の探索記録（2026-12-02 実施）

B-14〜B-17 の原文を、次の範囲で探した。**いずれにも存在しなかった。**

| 調査対象 | 方法 | 結果 |
|---|---|---|
| リポジトリ全体（tracked） | `git grep -n -I -E "B-1[4-9]"` | ヒットは `ConvoPeq.md` / `CMakeLists.txt` / `doc/residual-20261101/` のみ。すべて**別系統の B 番号**（下記） |
| 全履歴 | `git log -S "B-13" -- doc/work113/20261202-0053_キャンペ3` | 応答報告 3 件のみ。原文を追加したコミットは無い |
| キャンペーン 3 ディレクトリ | 全ファイル走査 + `rg` | 応答報告（`additional-audit-response.md`、`phase-a-report.md`、`r6`/`r7`/`r8`）だけ |
| Issue #252 の本文とコメント 10 件 | `gh issue view 252 --comments` | 応答報告のみ。原文の投稿は無い |
| 一時ファイル | `%TEMP%` と `%TEMP%\opencode` の glob 走査 | `issue252-round3.md` / `issue252-round5.md` / `issue252-r8.md` はいずれも**応答の下書き**。原文ではない |
| 過去のセッション索引 | `ctx_search`（project スコープ） | 応答報告の再掲のみ |

`additional-audit-response.md` §3 と `phase-a-report.md` §17 の記述（「指示文は B-14 の途中で切れている」）は、この探索結果と一致する。

### 別系統の B 番号に注意

リポジトリには **この監査とは無関係な B 番号** が存在する。混同してはならない。

| 出典 | B-14〜B-17 の意味 | 本監査との関係 |
|---|---|---|
| `CMakeLists.txt`、`src/` のコメント | B-14 = CLI 用 FileLogger、B-15 = 学習係数ファイルの版数移行、B-17 = ASIO ブラックリスト | **無関係**。実装タスクの通し番号 |
| `doc/residual-20261101/SESSION-INVENTORY-20261104.md` | B-14 = ブランチ整理、B-15 = 監査記録の修正、B-16 = Reader guard 順序、B-17 = ConvoPeq.md 再生成 | **無関係**。2026-11 のセッション台帳 |
| 本監査（Issue #252 キャンペーン 3） | コードとテストの指摘 B-01〜B-13。B-14 以降の原文は未取得 | 本報告の対象 |

`git grep` のヒットが `ConvoPeq.md` 等に偏るのは、そこに実装コメントが大量に含まれるためである。**監査 B-14〜B-17 の原文はどこにも無い。**

### 原文が無い状態で確認できたこと

監査レポートの全文は存在しない。手元にあるのは R6 の指示文に列挙されていた項目と、それを記録した `r6-reaudit-response.md` §R6-12 だけである。列挙項目は現行コードで次のように確認した。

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

これら 13 行は、R8 の 488 ケースでも通っている（`test_campaign3.py` の B-15 / B-16 ケース、`test_csv_and_judge.py` の B-14 ケース）。

### 監査範囲の区別

| 範囲 | 状態 | 根拠 |
|---|---|---|
| B-01〜B-13 | 原文の要求が復元でき、コードとテストで対応済み | `additional-audit-response.md` の 13 行の表 + 実測 |
| B-14〜B-17（**列挙された 13 項目**） | 現行コードに実装があることを確認 | 上の 13 行 |
| B-14〜B-17（**列挙外**） | **原文が存在しないため照合不能**。ただし Owner が「列挙外は無い」と判断 | Owner 判断（2026-12-02、§9.4） |

### Owner による範囲の確定（2026-12-02）

> 「B-14〜B-17 は既に修正・確認済みの 13 項目で全量とみなし、Phase A を承認する」

この判断により、**列挙 13 項目が B-14〜B-17 の全量**と確定した。したがって:

- 列挙 13 項目は現行コードで実装されていることを確認済みである（上の表）。
- 列挙外の要求は**存在しない**ものとして扱う。
- 監査範囲は B-01〜B-17 で閉じる。

**ただし、原文は今も存在しない。** この確定は文書の裏付けによるものではなく、Owner の判断によるものである。探索の結果（リポジトリ・全履歴・`E:\opencode_data\archives` の 40 tar/約 63,000 ファイル・Dropbox・GitHub の Issue/PR 307 件 + レビューコメント + コード検索）は §9.2b に記録として残す。将来「列挙外の要求があった」ことが判明した場合、この確定の前提が崩れるため、探索記録は消さない。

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

### Owner 承認（2026-12-02）

**Phase A は Owner により承認された。**

> 「B-14〜B-17 は既に修正・確認済みの 13 項目で全量とみなし、Phase A を承認する」

この判断は次の 2 点を含む。

1. **B-14〜B-17 の全量は、R6 の指示に列挙された 13 項目であるとみなす。** 原文は存在しないまま（§9.2b の 4 経路探索で確認）だが、列挙外の要求は無いものとして扱う。
2. **上記をもって分類 A（A-1 / A-2）は解消された。** 未確認範囲を残さない判断である。

**この承認は「原文が見つかった」ことを意味しない。** 原文は今も存在せず、列挙外要求の有無は確認できていない。Owner が「列挙 13 項目が全量である」と判断したことにより、リスクとして閉じたものである。この区別は §9.7 に残す。

### 承認時点の状態

| 項目 | 状態 |
|---|---|
| Phase A | **承認済み**（2026-12-02、Owner 判断） |
| B-01〜B-13 | コードとテストで対応済み。原文の要求が復元できている |
| B-14〜B-17 | 列挙 13 項目を現行コードで確認済み。**Owner が全量と判断** |
| 回帰テスト | 7 スイート 488 ケース、失敗 0（2 回再現） |
| Phase B | **未実施**（承認とは別。開始は別途指示による） |

承認までに前進した点:

- 指示された 6 件を実装し、修正前コードで 16 失敗することを実測した
- `wall_s` の判定を runner と provenance で同じ関数に統一した
- 非有限値と空白付き `cond` を入力段階で拒否するようにした
- H-1 の再公開不能を解消した
- 7 スイート 488 ケース、失敗 0

残る分類 B・C・D は §9.7 のとおり。**Phase B の開始はこの承認に含まれない。**

---

## 9.5 Phase B の状態

**未実施**。正式 80 回、`campaign3.csv` の正式生成、push、main merge は行っていない。

Phase A は 2026-12-02 に承認された（§9.4）。**この承認は Phase B の開始を含まない。** Phase B の開始は別途の指示による。今回の作業でも測定条件・判定基準は変えていない。

---

## 9.5a 本訂正の記録（2026-12-02）

### 作業開始時と終了時の Git 状態

| 項目 | 作業開始 | 作業終了 |
|---|---|---|
| HEAD | `32afcf84` | 本コミット（`git log -1 --oneline`） |
| branch | `impl/p0-20261129` | 同左 |
| upstream | `gh/impl/p0-20261129` @ `27f838cf` | 同左 |
| ahead / behind | 55 / 0 | 56 / 0（本コミット後） |
| tracked の変更 | 5 件（`.github/scripts/*` 3、`config/publication_manifest.json`、`opencode.json`） | 同じ 5 件。**触れていない** |
| untracked | 88 件（`doc/work113/*` の作業ディレクトリ、`test-*-sandbox/`、`test-logs/`、`opencode.json.*` バックアップ） | 同じ。**削除・一括追加していない** |
| push / merge / Phase B | なし | なし |

作業開始時の HEAD は指示書の `983e01c5` ではなく `32afcf84` だった。`983e01c5` は `32afcf84` の祖先であり（`git merge-base --is-ancestor` で確認）、差分 27 コミットは graphify の対象範囲を絞った作業である。**R8 のコードと報告書は `983e01c5` 以降変わっていない**（`git diff 6444e5b4..HEAD -- doc/work113/20261202-0053_キャンペ3` は報告書・状態記録 5 ファイルのみ）。

### 実施した検証

| 検証 | 方法 | 結果 |
|---|---|---|
| 488 / 0 の再確認 | 7 スイートを `C:\Python315\python.exe` で 2 回再実行 | **2 回とも 488 ケース、失敗 0**（81.3 秒 / 62.7 秒）。1 回の成功を反復耐性の証明にしない |
| `wall_s=180.001` の rc | `good.csv` の 1 行を書き換えて `verify_provenance.py` を実行 | **rc=1**（`PROBLEM: row 2 has wall_s='180.001', outside (0, 180.0]`） |
| テストログのハッシュ | `environment.json` の `test_logs` 18 件と実ファイルを照合 | **18/18 一致、欠落 0** |
| hard-link fallback | `os.link` を差し替えて `_publish_exclusive()` を実行 | 排他性 OK。コピー中に最終名が 0 バイトで見えることを実測 |
| JSON 非有限値の範囲 | `campaign3.load_settings()` に `NaN` / `Infinity` を注入 | 4 通りすべて `SettingsError`（型検証による間接的な拒否） |
| M-4 の数値 | R7 報告と R8 ログ、`smoke/e2-trace.txt` を照合 | 逐次 425→439、同時 7,550→7,005 ns/mark。S2 区間 570.85 ms、mark 39 個 |
| S2 区間長の再計算 | QPC 10 MHz で `s2_end - s2_begin` を換算 | 5,708,534 tick = **570.853 ms**（報告の 570.9 ms と一致） |

### 変更したファイル

| ファイル | 変更内容 | 理由 |
|---|---|---|
| `r8-reaudit-response.md` | 訂正と追記（§9.0、§9.1、§9.2a、§9.2b、§9.4、§9.5a、§9.7） | 記載誤りの訂正と未確認範囲の明示 |
| `phase-a-state-after-correction.json` | 新規 | 本訂正時点の Git 状態とハッシュ。既存の `phase-a-state-after-r9.json` は変更しない |
| `environment.json` | `corrections` セクションを追記 | 訂正内容の記録 |

**実装コード（`campaign3.py` / `verify_provenance.py` / `judge_campaign3.py` / `win_job.py` / `instrument_c3.py`）とテストは変更していない。** `git diff --stat -- doc/work113/20261202-0053_キャンペ3` で確認できる。

### 訂正の根拠（ソースコード上の行）

| 主張 | 根拠 |
|---|---|
| `wall_s` の上限超過は rc=1 | `verify_provenance.py` 118〜124 行が `problems.append(...)`、416 行が `raise SystemExit(0 if not problems else 1)` |
| exit 3 は入力不良のみ | `unusable()`（143〜145 行）だけが `SystemExit(3)`。呼び出しはファイル不在・読取不能・CSV 形状不良・settings 型不正 |
| `load_settings()` は `parse_constant` を使わない | `campaign3.py` 183 行 `raw = json.load(fh)` |
| `parse_constant` は 1 か所だけ | `verify_provenance.py` 189 行。`judge_campaign3.py` と `campaign3.py` には無い |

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
| `phase-a-state-after-r9.json` | 作業後の Git 状態とファイルハッシュ（`6444e5b4` 時点） |
| `phase-a-state-after-correction.json` | **本訂正（2026-12-02）時点の Git 状態とファイルハッシュ** |
| `r9-reproduction-before.json` | 修正前コードでの再現結果 |
| `r8-test-run-20261202.txt` | **本訂正で 7 スイートを再実行したログ（488 / 0、62.7 秒。初回は 81.3 秒）** |

---

## 9.7 未解決事項と残存リスクの分類

各項目を、Phase A 承認との関係で 4 つに分類した。**この分類は Owner の判断材料であり、承認可否そのものではない。**

### 分類 A: Phase A 承認前に解決が必要 — **Owner 判断により解消（2026-12-02）**

| ID | 内容 | 現状 | 根拠・実測 |
|---|---|---|---|
| A-1 | B-14〜B-17 の**原文**が無い | **原文は今も無い。** ただし Owner が「列挙 13 項目が全量」と判断し、リスクとして閉じた | §9.2b の探索記録（ローカル・アーカイブ・Dropbox・GitHub の 4 経路）。原文の代わりに Owner の判断を根拠とする |
| A-2 | B-14〜B-17 の列挙外要求の対応状況 | **「列挙外は存在しない」と Owner が判断** | 同上。存在しないため対応状況も不要とされた |

**解消の性質**: 原文が見つかって解消したのではなく、**Owner が監査範囲を確定した**ことによって解消した。したがって次の 2 点は記録として残る。

- 原文は存在しないままである。将来「列挙外の要求があった」ことが判明した場合は、この承認の前提が崩れる。
- 列挙 13 項目が全量であるという判断の根拠は、Owner の判断そのものであり、文書では裏付けられていない。

この 2 点は Phase A の承認を妨げない（Owner が受容済み）が、**記録として消さない**。

### 分類 B: Owner の明示的なリスク受容があれば残せる

| ID | 内容 | 現状 | 受容した場合に残るリスク |
|---|---|---|---|
| B-1 | `test-logs/` が Git 未追跡 | ローカルに 18 ファイル存在し、`environment.json` の SHA-256 と全件一致 | 第三者はいまの時点でログ本体を取得できない。ハッシュだけでは中身を復元できない |
| B-2 | 第三者による独立再実行が未実施 | 作者環境の 1 台のみ | 環境依存の見落とし。ただし 488 ケースは今回この環境で再実行して 0 失敗を確認した |
| B-3 | hard-link 非対応時の公開が非アトミック | 排他的ではある（上書きしない）。コピー中は 0 バイトから徐々に見える | 公開中にクラッシュすると不完全な CSV が最終名で残り得る。`validate_csv` が行数不一致で検出する |
| B-4 | Windows ACL を読み取り専用で評価しない | `--check` / `--dry-run` は構造検査のみ。`--run` 開始時のプローブで検出 | `--check` が「書ける」と表示しても、`--run` で初めて失敗し得る |
| B-5 | M-4 が計測ヘッダ単体の測定 | 製品経路での競合は未測定 | 製品の同時実行時にコストが増える可能性。ただし S2 の 0.3 ms はゲート分解能に埋もれる |

### 分類 C: Phase B 実施前に確認が必要

| ID | 内容 | 理由 |
|---|---|---|
| C-1 | 計測用バイナリの同一性 | Phase B の正式 80 回は `adff800327e322b7…`（48,205,824 B）で取る。バイナリが変われば Phase A の証拠と接続できない |
| C-2 | Phase B 開始時の `--check` / `--dry-run` | 読み取り専用契約と ACL プローブが、Phase B の実ディレクトリで通ることを開始直前に確認する |
| C-3 | 48 時間ルールの充足 | `settings.json` の `reference_end` / `earliest_start` が 48 時間以上を満たすことを、Phase B 実行時点で再確認する |

### 分類 D: Phase B 以降のフォローアップ

| ID | 内容 | 備考 |
|---|---|---|
| D-1 | `judge_campaign3.py` の CSV 読み込みに `parse_constant` を入れる | 現状の列では非有限値は `float()` と範囲検査で落ちる。列を増やすときの備え |
| D-2 | JSON 読み込み 3 か所（`verify_provenance` / `campaign3` / `judge`）で `parse_constant` を共通化 | §9.2 の「対象範囲」に記載 |
| D-3 | S2 の +29 ms 共通オフセット、S4 の +19 ms の原因 | 未解明のまま。補正しない方針を維持 |
| D-4 | `os.fstat(fd)` の FD 再利用・TOCTOU | 実害の再現結果は無い。**新たな不具合として扱わない**。発生条件の整理だけ残す |
| D-5 | 製品経路での M-4 再測定 | 必要になった場合のみ。Phase A の結論には影響しない |

### 実測で確認したこと（分類の前提）

- `test-logs/` の 18 ファイルすべてが、`environment.json` の `sha256` と `bytes` に一致した（欠落 0、不一致 0）。
- `environment.json` 自体の SHA-256 は `1ef3f6285cac8d00…`（8,896 B）で、報告書の記載と一致する。
- 7 スイートを今回あらためて実行し、**131 + 56 + 111 + 31 + 108 + 28 + 23 = 488 ケース、失敗 0** を再確認した（所要 81.3 秒）。
- hard-link 非対応の fallback を `os.link` の差し替えで再現し、排他性（既存ファイルを上書きしない）と、コピー中に 0 バイトの最終名が見えることを実測した。

以上。
