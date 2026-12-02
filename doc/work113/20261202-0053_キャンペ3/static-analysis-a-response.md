# キャンペーン 3 Phase A — 追加静的解析 A-01〜A-05 対応報告

対象 Issue: #252
修正前 HEAD: `f39182e0`
修正後 HEAD: `48d1a703`
計測用バイナリ: `a292fc5d29abf389…`（48,205,824 B。A-05 対応で再ビルド）
作成日: 2026-12-02
Phase A: **未承認**
Phase B / 正式 80 回 / push / main merge: **未実施**

---

## 6-1. 総括

| ID | 対象 | 判定 | 修正 |
|---|---|---|---|
| A-01 | `verify_provenance.py` の入力検証 | **成立**。必須 fixture 欠落で `KeyError`、`fixtures_dir: null` で `TypeError` の traceback | した |
| A-02 | `wall_s` の丸め境界と上限 | **成立**。4 ms が `0.00` になり `validate_csv` が自分の出力を拒否。上限は生成側 timeout+60 秒、検証側 3600 秒固定 | した |
| A-03 | NULL `hProcess` の二次障害 | **成立**。`hProcess` が NULL でも `_abort_child` に進み、`int(None)` で二次例外。子は停止状態のまま残った | した |
| A-04 | CloseHandle 失敗の伝播と統計依存 | **成立**。例外経路では `finally` の Close 失敗が呼び出し元に届かず、判定はグローバル統計の差分だった | した |
| A-05 | `mark()` / `dump()` の競合 | **設計上の競合は成立**。呼び出しはメッセージスレッドのみで、`dump()` はプロセス終了時。ただしカウンタ先行公開のため、将来並行した場合に半端なスロットを読む可能性があった | した（publication を release store に変更） |

未解決事項は §6-5 に分離した。B-14 以降は未確認のままである。

Phase A の受入可否についての自己評価は「**受入には追加確認が必要**」。今回の 5 件は
再現・修正・回帰確認まで終えたが、B-14 以降が未取得であり、テストログも未コミット、
第三者再実行もない。これらを満たすまで受入可とはしない。

---

## 6-2. 個別対応

### A-01 `verify_provenance.py` の入力検証不足

**実コードでの確認**

`verify_provenance.py` は `fixtures` が空でないことと各ハッシュが 16 文字であることだけを
検査し、`REQUIRED_FIXTURES` の存在を検査していなかった。`expected_fx` を組み立てる
`for k in sorted(s["fixtures"])` の後、per-row ループで `s["fixtures"]["device_settings.xml"]`
を直接参照するため、`device_settings.xml` が欠けると `KeyError` になる。
`fixtures_dir` は型検査なしで `os.path.isdir()` に渡しており、`null` は `TypeError`。
ファイル読み込みは `ValueError` しか捕捉しておらず、`OSError` / `UnicodeDecodeError`
（`UnicodeDecodeError` は `ValueError` の派生なので偶然捕捉されていた）と、ハッシュ計算の
`OSError` は未捕捉だった。

**再現（修正前 `f39182e0`）**

```
missing-1        rc=1 TRACEBACK :: KeyError: 'learned_state.xml'
fx-dir-null      rc=1 TRACEBACK :: TypeError: _path_isdir: path should be string, ...
hash-int         rc=3            :: 16-character（通過。ただし下流で使えない）
bad-utf8         rc=3            :: 'utf-8' codec can't decode
```

**修正**

- `campaign3.check_fixture_definition()` を新設し、`REQUIRED_FIXTURES` の欠落・未知の名前・
  ハッシュ形式を 1 か所で判定。`load_settings` と `verify_provenance` の両方が呼ぶ
- `verify_provenance` は `fixtures_dir` を非空文字列として検査してから `os.path.isdir()`
- settings 読み込みで `OSError` / `UnicodeDecodeError` / `ValueError` を個別に捕捉
- `campaign_id` の型、exe と fixture のハッシュ計算の `OSError` を捕捉
- 失敗は `unusable()`（exit 3）で、対象パスと原因を明示

**修正ファイル・関数**

| ファイル | 関数 | 行 |
|---|---|---|
| `campaign3.py` | `check_fixture_definition` | 245 |
| `campaign3.py` | `load_settings` | 175 付近 |
| `verify_provenance.py` | `main` | 92 付近 |

**追加テスト（15 件）**

必須 fixture 1 件欠落、全欠落、`fixtures` が null / 配列 / 文字列、`fixtures_dir` が
null / 数値 / 空文字列、ハッシュが数値 / 短い / 大文字、非 UTF-8、settings 不在、
fixture がファイルでない、ハッシュ計算の `OSError`（in-process 注入）、正常系。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| `test_verify_provenance.py` | 51 ケース中 12 失敗（traceback を含む） | 51 ケース 0 失敗 |

**残存リスク**

`verify_provenance.py` は `campaign3` を import する。import 時に `campaign3` の
モジュール初期化が走るが、副作用は定数定義だけである（設定読み込みも測定もしない）。

---

### A-02 `wall_s` の丸め境界と上限値の不整合

**実コードでの確認**

生成側 `run_once` は `0 < wall_s < timeout_seconds + 60` を要求し、`round(wall_s, 2)` を
CSV に `%.2f` で書いていた。4 ms は `0.00` になる。検証側 `validate_csv` は
`wall_s <= 0` と `wall_s >= 3600` を拒否していた。したがって

- 4 ms の測定は自分の CSV 検証で落ちる（自己矛盾）
- `timeout_seconds = 120` のとき生成側は 180 秒まで許すが、検証側は 3600 秒まで許す
  （逆向きの不整合）
- `timeout_seconds = 600` のとき検証側は 660 秒を拒否する

**修正**

- `wall_seconds_acceptable(value, timeout_seconds)` を単一の契約として定義。
  `0 < value <= timeout_seconds + 60`（有限値）
- `wall_upper_bound()`、`WALL_GRACE_SECONDS = 60.0`
- `fmt_wall_s()` は 3 桁（`%.3f`）。正値が 0 に潰れない
- `run_once` は CSV と同じ書式で丸めた値を `_wall_s` に入れる。検証は同じ値を見る
- `validate_csv(..., timeout_seconds=None)` は契約関数を使う。`None` のときは正値・有限
  のみを検査し、上限は設定を知る呼び出し側（`do_run`）が渡す
- `do_run` は `s["timeout_seconds"]` を渡す

**下流への影響**

`wall_s` は 2 桁から 3 桁になった。`judge_campaign3.py` は `wall_s` を読まない。
`verify_provenance.py` も読まない。キャンペーン 1・2 の CSV は 2 桁のままで、
比較に使う列ではない。値域の契約が変わったのは「4 ms 以上を正として通す」点だけで、
0 と負値の拒否は維持している。

**修正ファイル・関数**

| ファイル | 関数 | 行 |
|---|---|---|
| `campaign3.py` | `wall_upper_bound` / `wall_seconds_acceptable` / `fmt_wall_s` | 806 付近 |
| `campaign3.py` | `run_once` | 515 付近 |
| `campaign3.py` | `validate_csv` | 627 付近 |
| `campaign3.py` | `do_run` | 880 付近 |

**追加テスト（12 件）**

`wall_s` 0 / 負 / 0.0049 / 0.0051 / NaN / ±Inf、上限の一致・直後、timeout 変更時の整合、
`fmt_wall_s` の 3 桁と拒否、4 ms 行が `validate_csv` を通ること、70 秒が 5 秒 timeout で
拒否され 120 秒 timeout で通ること。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| `test_campaign3.py` | 新テストが `wall_seconds_acceptable` 不在で実行不能 | 80 ケース 0 失敗 |
| 4 ms 行の自己検証 | `wall_s=0.00` で拒否 | `0.004` で受理 |

**残存リスク**

既存 CSV（2 桁）と新しい CSV（3 桁）が混在する。`wall_s` を厳密比較する下流は
現時点で存在しないが、将来追加する場合は桁数を意識する必要がある。

---

### A-03 NULL `hProcess` の二次障害

**実コードでの確認**

`created = True` の後、`hProcess`/`hThread` の検査で例外を投げ、`except` が
`_abort_child(..., info.hProcess, ...)` を呼んでいた。`info.hProcess` が NULL のとき
`_ensure_exit` が `int(handle)` で `TypeError` を起こし、元の例外に
「cleanup も失敗」と付く。子は `CREATE_SUSPENDED` のまま残った（実測で
`alive=True`）。

**修正**

- `hProcess` が NULL のときは `OpenProcess(PROCESS_TERMINATE | PROCESS_SET_QUOTA |
  SYNCHRONIZE)` で PID からハンドルを取り直し、そのハンドルで終了・待機する。
  NULL ハンドルは `WaitForSingleObject` / `TerminateProcess` に渡さない
- 復旧できた場合も「spawn は使用不能」として `JobError` を投げ、測定を続行しない
- 復旧したハンドルは `process_recovered` として閉じる（二重 Close をしない）
- `hThread` だけが NULL のときは `hProcess` で通常の終了経路を通す
- `_ensure_exit` はハンドルが偽値なら待機せず `JobError`（二次障害を防ぐ）
- `_record_close_failure` は `int(None)` をしない
- `hThread` / `hProcess` は存在するときだけ `CloseHandle` する

**修正ファイル・関数**

| ファイル | 関数 | 行 |
|---|---|---|
| `win_job.py` | `spawn_in_job` | 613 付近 |
| `win_job.py` | `_ensure_exit` | 308 付近 |
| `win_job.py` | `_record_close_failure` / `_close` | 270 付近 |
| `win_job.py` | 定数 `SYNCHRONIZE` | 57 付近 |

**追加テスト（8 件）**

`CreateProcessW` 失敗、`hProcess` のみ NULL、`hThread` のみ NULL、両方正常、
Assign 失敗、Resume 失敗、Terminate 失敗、Wait 失敗、GetExitCode 失敗、Close 失敗。
NULL 系は実プロセスを作り、復旧ハンドルで終了させ、子が残らないことと
`close_failures` が空であることを確認する。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| NULL `hProcess` の報告 | `int(None)` の二次例外、子が生存 | `JobError`、子は消滅 |
| `test_job_object.py` | 67 ケース中 5 失敗 | 67 ケース 0 失敗 |

**残存リスク**

`OpenProcess` 自体が失敗する状況（権限喪失など）では子を終了できない。その場合は
PID とエラーを明示して `JobError` にし、黙って続行しない。

---

### A-04 CloseHandle 失敗の伝播とグローバル統計依存

**実コードでの確認**

`finally` の中で `_close(...)` を呼び、その後に `finally` の外で
`_stats["close_failures"][close_before:]` を比較していた。例外が発生すると `finally` の
後に `raise` が走るため、末尾の比較に到達せず、Close 失敗は呼び出し元へ届かなかった。
また差分比較はグローバル統計に依存していた。

**修正**

- `spawn_in_job` は `close_sink` を持ち、`_close` と `JobObject.close` に渡す
- 失敗の記録はグローバルと sink の両方へ。判定は sink のみ
- sink の検査を `finally` の内側に移した。正常終了なら `JobError` を投げ、
  例外が進行中なら `add_note` で元の例外に付ける（元の例外を失わない）
- 失敗レコードは `what` / `handle` / `win32_error` を持つ
- `campaign3.run_measured` の `close_suffix()` は従来どおりグローバル統計を読む。
  `spawn_in_job` が例外に注記するため互換性は保たれる

**並列呼び出しの契約**

`win_job` は 1 プロセス 1 スレッドの測定ランナーを前提とする。モジュール変数
`_stats` は共有であり、2 スレッドからの同時呼び出しは保証しない。別プロセスの
ランナーはそれぞれ独立したモジュール状態を持つため混入しない。この契約を
モジュール docstring に明記した。ロックは追加していない。

**修正ファイル・関数**

| ファイル | 関数 | 行 |
|---|---|---|
| `win_job.py` | `_close` / `_record_close_failure` | 270 付近 |
| `win_job.py` | `JobObject.close(sink)` | 540 付近 |
| `win_job.py` | `spawn_in_job` | 613 付近 |
| `win_job.py` | モジュール docstring（並列契約） | 1 付近 |

**追加テスト（5 件）**

正常終了時の Close 失敗、TimeoutError 時の Close 失敗、JobError 時の Close 失敗、
別呼び出しの失敗が混入しないこと、複数ハンドルのうち 1 本だけ失敗。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| 別呼び出しの失敗混入 | 自分の JobError になった | rc=4 のまま成功 |
| timeout 中の Close 失敗 | 呼び出し元へ届かない | `TimeoutError` に注記され、文字列に現れる |

**残存リスク**

`campaign3.run_measured` は依然としてグローバル統計の差分を見る。単一スレッド契約の
範囲では正しく動くが、複数スレッド化する場合は `spawn_in_job` が返す情報を使うよう
変更が必要である。

---

### A-05 `mark()` / `dump()` の競合可能性

**呼び出し契約の確認（ソースとアンカー）**

- `mark()` は 5 ファイル・43 アンカーに挿入される。挿入先は
  `DeviceSettings::loadSettings`、`MainWindow` の `loadSettings` と dtor、
  `MainApplication::initialise` / `shutdown`、`AudioEngine::prepareToPlay`、
  `AudioEngineProcessor::prepareToPlay`。いずれもメッセージスレッド
- `processBlock`（RT callback）のアンカーは A-05 以前に削除済み。D-02 に従い復活させない
- `dump()` は `DeviceSettings.cpp` の無名 namespace に置いた `const m236::AutoDump`
  のデストラクタから 1 回だけ呼ばれる。静的破棄は `JUCEApplicationBase` が
  メッセージループを止めた後であり、`mark()` とは重ならない
- したがって並行実行は契約上ない。ただし旧実装はカウンタを先に増やしてから
  スロットを書いていたため、将来並行した場合に半端なスロットを読む構造だった

**修正**

- `created` の公開を「スロットを書く → `published` を release store」の順に変更
- `dump()` は `published` を acquire load し、その範囲だけ読む
- ロック・待機・動的確保は追加していない。RT 経路も変更していない
- ヘッダのコメントにスレッド契約と、契約が破れても半端なスロットを読まない理由を明記

**修正ファイル・関数**

| ファイル | 対象 | 行 |
|---|---|---|
| `instrument_c3.py` | `HEADER` の `mark()` / `dump()` / `published()` | 40 付近 |
| `instrument_c3.py` | モジュール docstring の D-02 記述 | 1 付近 |

**追加テスト（5 件）**

ヘッダにスレッド契約があること、`slot.tag` の代入が `published().store` より前で
release であること、`dump()` が acquire で読むこと、ロック・確保・待機が無いこと、
`processBlock` のアンカーが無いこと。

**検証**

- 生成したヘッダを g++（MinGW, C++17）でコンパイルし、`mark()` 2 回 → `dump()` で
  2 行出力することを実測
- 計測用バイナリを再ビルドし、E2 を 1 回実行して必須 24 マークが揃い、
  `cb first` が無いことを確認

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| スロット公開順 | カウンタ先行（半端なスロットを読める） | スロット完成後に release store |
| ヘッダの契約記述 | なし | あり |
| 単独コンパイル | 未確認 | g++ で成功、2 行出力 |

**残存リスク**

実際の並行 `mark()` は契約上存在しないため、マルチスレッドのストレステストは行って
いない。契約が将来変わる場合は、`published` を CAS ループにするか、スレッドごとの
バッファに分ける必要がある。

---

## 6-3. テスト結果

### 今回追加したテスト

| スイート | 追加 | 内容 |
|---|---:|---|
| `test_campaign3.py` | 17 | A-02 が 12、A-05 が 5 |
| `test_verify_provenance.py` | 15 | A-01 |
| `test_job_object.py` | 6 | A-03 が 4、A-04 が 2 |
| **合計** | **38** | |

件数はテスト名に `A-0n` を含むケースをログから数えたものである。288 + 38 = 326 で
スイート合計と一致する。

### 全 7 スイート再実行（修正後 `48d1a703` のコード）

| スイート | ケース | 成功 | 失敗 | 終了コード |
|---|---:|---:|---:|---:|
| `test_campaign3.py` | 80 | 80 | 0 | 0 |
| `test_csv_and_judge.py` | 46 | 46 | 0 | 0 |
| `test_verify_provenance.py` | 51 | 51 | 0 | 0 |
| `test_process_failures.py` | 31 | 31 | 0 | 0 |
| `test_job_object.py` | 67 | 67 | 0 | 0 |
| `test_success_path.py` | 28 | 28 | 0 | 0 |
| `test_abnormal_exit.py` | 23 | 23 | 0 | 0 |
| **合計** | **326** | **326** | **0** | |

既存 288 ケースの結果は今回の結果に流用していない。上表は今回の修正後に実行した
326 ケースである。修正前 `f39182e0` の時点は 288 ケース（63 / 46 / 36 / 31 / 61 / 28 / 23）
で、今回 A 系 38 件を追加したため 288 + 38 = 326 になった。

### 修正前のコードで新テストが失敗すること

`f39182e0` の実装に今回のテストを当てた結果:

| スイート | 結果 | 検出した欠陥 |
|---|---|---|
| `test_campaign3.py` | 実行不能（`wall_seconds_acceptable` 不在） | A-02 の契約関数が無い |
| `test_verify_provenance.py` | 51 ケース中 12 失敗 | `KeyError` / `TypeError` の traceback、必須 fixture 未検査 |
| `test_job_object.py` | 67 ケース中 5 失敗 | NULL ハンドルの二次障害、Close 失敗の未伝播、統計混入 |

### ログ

保存場所: `doc/work113/20261202-0053_キャンペ3/test-logs/`

| ファイル | サイズ | SHA-256 |
|---|---:|---|
| `summary.json` | 2,616 | `87cf0e5a6abd75431adb71694a06988bd288b0083ffa9bb7a027bb824568ccf0` |
| `test_campaign3.log` | 6,491 | `9a12a67d52760645c9c251d9c85f5b1b1556ca1f5083b9b4d75e4f77321a265d` |
| `test_csv_and_judge.log` | 4,554 | `55b735b3c7feeff15554ccf7157c889523fb29c5eeb6c2571b91235c06ddb32e` |
| `test_verify_provenance.log` | 4,955 | `31428620b488aa4807dbfc0efb9d5bdbe7122a192b9324ddb5924929ce002565` |
| `test_process_failures.log` | 2,406 | `8b83ac3b594075761630c0c69452d0dae5945a4f1f99b64cddab24929e193556` |
| `test_job_object.log` | 8,105 | `55c020936fe747738c98f318040d73d084dcab515cac290ca3bb56d0a0a4e7c0` |
| `test_success_path.log` | 3,019 | `68553dfdc1a793ccb8ce84bac8df491194afb56d08c1652ca7d1a7d7ef216a04` |
| `test_abnormal_exit.log` | 1,964 | `105e2206cc30c35e4eb92c0285c4740436230322ace75f5d9c3c8cf7acc9ea42` |

`summary.json` の合計（326）と各ログの `case(s)` 行・終了コードは一致する。
ログは**未コミット**である（`environment.json` の `git.test_logs_committed` は `false`）。

### 第三者検証

**未実施。** すべて作者環境での実行であり、第三者が再実行した結果ではない。

---

## 6-4. Git・成果物

| 項目 | 値 |
|---|---|
| ブランチ | `impl/p0-20261129` |
| 修正前 HEAD | `f39182e0` |
| 修正後 HEAD | `48d1a703`（コード）＋本報告コミット |
| upstream | `gh/impl/p0-20261129` @ `27f838cf` |
| ahead / behind | 19 / 0（push なし） |
| 記録ファイル | `phase-a-state-before-r6.json` |

### コミットの役割

| コミット | 役割 |
|---|---|
| `f39182e0` | 前回（B-01〜B-13）の報告・環境記録 |
| `48d1a703` | **コード修正**（A-01〜A-05）。テスト 3 本と状態記録を含む |
| 本報告コミット | 報告書・`environment.json` の更新 |

`environment.json` の `git.commit` は `48d1a703` である。これはコードとテストを含む
HEAD であり、テストを実行したコードと一致する。報告書の更新はその後の
ドキュメントコミットで、コードを変えない。

### 差分統計（`f39182e0..48d1a703`、キャンペーン 3 のみ）

```
campaign3.py                      | 123 ++++++++++++++----
instrument_c3.py                  |  38 ++++--
phase-a-state-before-r6.json      | 131 +++++++++++++++++++
test_campaign3.py                 | 143 +++++++++++++++++++++
test_job_object.py                | 107 ++++++++++++++
test_verify_provenance.py         | 104 ++++++++++++++-
verify_provenance.py              |  39 ++++--
win_job.py                        | 124 ++++++++++++++----
8 files changed, 742 insertions(+), 67 deletions(-)
```

### 変更ファイルの SHA-256

| ファイル | サイズ | SHA-256 |
|---|---:|---|
| `campaign3.py` | 47,805 | `9d4edb9e7cd3e245c676b647809a2fc96ef0789115b10c84f3d51a6b22b2edb9` |
| `win_job.py` | 41,178 | `f654f173263cc40bf979af6a6bd37c908d077454ae4ad1c4178a085315efe11b` |
| `judge_campaign3.py` | 15,793 | `98a652e35722a5789a22a580961268c5fce488f83c7c509fa8239ca9604979cc` |
| `verify_provenance.py` | 13,465 | `ccc00098cb533ea3a29a2cc331267a1f34e1dba237b9b8f5abd8fd2558e966d3` |
| `instrument_c3.py` | 12,146 | `d06fab6e7bcda5428650312359f5f98e4776541b368f1d0ec2f1ff25c0b450fe` |
| `build_instrumented.bat` | 955 | `ca209cd282ebffbb9c6ca3809383c795beadc9dc7c0d703100533d3d0025ea44` |
| `settings.json` | 1,062 | `02078ff6c59594af8be1792fd312df0e1501383169ef8747ca26f6e95f5c56e6` |
| `record_environment.py` | 7,485 | `a43af6188a41df3ea93c6282036898a6a8fd8e164afa3f5a13e24e827989cf16` |
| `test_campaign3.py` | 22,883 | `abfca2ca3252a6b7741427009a1118ae089d56efc72cdf55d4679f0ccbabfad0` |
| `test_csv_and_judge.py` | 16,328 | `38a4e455984fcd812395a0b99e5d67b43c1a2bf8f666e9f8eb39d4eb4ffa384e` |
| `test_verify_provenance.py` | 17,275 | `467914d49a0a73a121f6af074c417754b3f965373e997f44942adc91c888513e` |
| `test_process_failures.py` | 15,997 | `928f5b6f9cd5069d85f0c800ff15e31c0ebc56eb47335511d6f6370a4970213b` |
| `test_job_object.py` | 30,406 | `a225f8955f736b1c64038826f6b3c2981db5d6d1eac34a0e463eff993b9522ce` |
| `test_success_path.py` | 15,399 | `c5aa347b4b202e20135ece23ec56454688e1f10f5f6a4e0a0b37968f92064f7c` |
| `test_abnormal_exit.py` | 13,208 | `663fd57e304cdb682146d12b9401d1028cb589bb9b66594b7eafe865215d8b39` |
| `environment.json` | 5,963 | `efb4e40ceef104ccb23a264ef81a633a6c4ae74490f2a3bb4c43cb95c9bdca24` |
| `phase-a-state-before-r6.json` | 4,423 | `43793b8ea1b22aec8ab1e47652d2df90a3e8969b6bfb5535817d9f3158d13cbf` |

### 計測用バイナリ

| 項目 | 値 |
|---|---|
| パス | `%TEMP%\c3-build\ConvoPeq_artefacts\Release\ConvoPeq.exe` |
| サイズ | 48,205,824 B |
| SHA-256 先頭 16 | `a292fc5d29abf389` |
| 理由 | A-05 のヘッダ変更（publication 順）で再ビルド |

旧 `fd908309ca5928b1` は破棄する。公式 80 回は `a292fc5d` を使う。
再ビルド後に E2 を 1 回実行し、必須 24 マークが揃い `cb first` が無いことを確認した。

### 未コミット・未追跡

- `test-logs/`（8 ファイル）は未追跡。証拠として採用するのは内容・件数・SHA-256 であり、
  コミット済みであることではない
- 追跡ファイルに未コミットの変更はない（本報告コミットの後）

### environment.json との整合性

`git.commit = 48d1a703`、`git.test_logs_committed = false`、
`git.generated_artifacts` に `?? …/test-logs/` を記録。`test_logs{}` に 8 ファイルの
SHA-256 を記録。`scripts{}` と `tests{}` のハッシュは実ファイルと一致する。

`environment.json` の `git.commit` と、テストを実行したコードの HEAD は一致する
（どちらも `48d1a703`）。報告書の更新はその後（`e2ab58a6`）で、コードを変えない。

---

## 6-5. 未解決事項

1. **B-14 以降。** 監査全文が作業環境に無い。未確認・未解消として扱う。原文を取得した
   うえで、今回の 5 件との重複・関連を確認する。
2. **テストログのコミット状態。** 未コミット。第三者の再実行もない。
3. **A-02 の CSV 桁数変更。** `wall_s` が 2 桁から 3 桁になった。下流に `wall_s` を
   厳密比較する処理は現時点で無いが、追加する場合は桁数を意識する必要がある。
4. **A-04 の並列契約。** 1 プロセス 1 スレッドのみ保証。複数スレッド化する場合は
   `_stats` と sink の設計を見直す。
5. **A-05 の並行ストレステスト。** 契約上並行しないため未実施。契約変更時には
   CAS ループかスレッド別バッファが必要。
6. **外部 Job の子孫。** `owns_job=False` では root のみ終了し、子孫は所有者の責任。
7. **Phase A 受入の残条件。** B-14 以降の取得と解消、テストログの扱いの確定、
   独立レビュー。Phase B はこれらが済むまで開始しない。

---

## 参照

- `doc/work113/20261202-0053_キャンペ3/phase-a-report.md`
- `doc/work113/20261202-0053_キャンペ3/additional-audit-response.md`
- `doc/work113/20261202-0053_キャンペ3/environment.json`
- `doc/work113/20261202-0053_キャンペ3/test-logs/`
- `doc/residual-20261101/D02-MEASUREMENT-DESIGN-20261101.md`
