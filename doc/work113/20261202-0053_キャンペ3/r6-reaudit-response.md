# キャンペーン 3 Phase A — 追加監査 R6 対応報告

対象 Issue: #252
修正前 HEAD: `e49ef8a7`（前回 A-01〜A-05 報告のコミット）
コード修正 HEAD: `d85a2cb9`
計測用バイナリ: `1c6d6397eb9e06bb…`（48,205,312 B。A-05 のヘッダ変更で再ビルド）
作成日: 2026-12-02

Phase A: **未承認**
Phase B / 正式 80 回 / push / main merge: **未実施**

---

## 1. 作業前の状態

作業開始時に `phase-a-state-before-r7.json` を記録した。

| 項目 | 値 |
|---|---|
| HEAD | `e49ef8a7` |
| branch | `impl/p0-20261129` |
| upstream | `gh/impl/p0-20261129` |
| ahead / behind | 20 / 0 |
| キャンペーン 3 の追跡ファイル | 変更なし |
| 未追跡 | `test-logs/summary.json` のみ |

このほか、リポジトリ全体には他作業の未コミット変更（`.github/scripts/*`、`config/publication_manifest.json`、`opencode.json`）と未追跡の `report.md` が複数あった。今回のコミットにはキャンペーン 3 のファイルだけを含め、これらには触れていない。

---

## 2. 対応一覧

| ID | 判定 | 対応 | 主な修正箇所 |
|---|---|---|---|
| R6-01 | 成立 | 子孫を毎回のスナップショットから再構築。`known` は同一性判定だけに使用 | `win_job.find_descendants` |
| R6-02 | 成立 | `OpenProcess` に照会権限を追加し、不要権限を削除 | `win_job.spawn_in_job` |
| R6-03 | 成立 | `OpenProcess` 失敗時は終了未確認として失敗。NULL を後続 API に渡さない | `win_job.spawn_in_job` / `_ensure_exit` |
| R6-04 | 成立 | `sys.exc_info()` をやめ、呼び出し自身の進行中例外をローカルで保持 | `win_job.spawn_in_job` |
| R6-05 | 成立 | 固定 3 桁をやめ、正値が往復後も正になる桁数を選ぶ | `campaign3.fmt_wall_s` / `run_once` |
| R6-06 | 対象外 | 前回指示の番号が R6-05 から R6-07 へ飛んでおり、R6-06 は存在しない | — |
| R6-07 | 成立 | 呼び出し単位 sink を `run_measured` まで伝播し、原因と注記を保持 | `campaign3.run_measured` / `win_job.spawn_in_job` |
| R6-08 | 成立 | Job 未割当て段階を分離し、空 Job の終了と誤報をやめる | `win_job._abort_child` / `_open_nul_handles` / `JobObject.close` |
| R6-09 | 成立 | `nsl` / `ls` の非有限・負値、空白ヘッダ、署名列欠落を拒否 | `verify_provenance.py` |
| R6-10 | 成立 | ACL を実書き込みで検査。公開の代替経路と stale `.tmp` の分離 | `campaign3.py` |
| R6-11 | 成立 | `alive()` の終了コード、`SetHandleInformation` の型、C++ 実行、CSV 追加 | 各テスト |
| A-05 | 一部成立 | 複数 writer 対応は入れたが、CAS のコスト評価が欠けていた（R7 の M-4 で追加） | `instrument_c3.py` |
| R6-12 | 一部成立 | B-14〜B-17 のうち指示に列挙された項目を修正。監査全文は未取得 | `judge_campaign3.py` ほか |

A-01〜A-05 は前回の修正が維持されていることを、今回の全テストで再確認した（削除・撤回なし）。

---

## 3. 個別対応

### R6-01 子孫検出の偽陰性

**再現（修正前 `e49ef8a7`）**

同じスナップショットを 2 回渡すと、1 回目は `[2, 3]`、2 回目は `[]` になった。`known` に入った PID を `seen` がスキップし、現在の生存確認を省略していたためである。子孫が生存していても「子孫なし」と判定される。

**修正**

`find_descendants()` は毎回のスナップショットから子孫を再構築する。`known` は PID 再利用の判定にだけ使い、現在の生存確認には使わない。`known` にある PID でも、現在の一覧に同じ作成時刻で存在すれば結果に含める。作成時刻が変わった PID は別プロセスとして扱い、結果から外す。ルート PID が再利用された場合は、その子を子孫として歩かない。

**ファイル・行**

| ファイル | 関数 | 行 |
|---|---|---|
| `win_job.py` | `find_descendants` | 959 |

**追加テスト（10 件）**

同一スナップショット 2 回、2-hop、親終了後の孫の存続、子孫終了時のみ消滅、子孫 PID 再利用、ルート PID 再利用、4 回連続ポーリング、非オブジェクト要素、非整数 PID、null フィールド。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| 同一スナップショット 2 回目 | `[]` | `[2, 3]` |
| 4 回ポーリング | `[2,3]` の後すべて `[]` | 4 回とも `[2,3]` |

**残存リスク**

作成時刻が `null` のプロセスは PID 再利用を判別できない。判別できない場合は子孫として扱う（見落としより誤検出を選ぶ）ことを docstring に明記した。

---

### R6-02 / R6-03 NULL `hProcess` の復旧

**再現（修正前）**

復旧用 `OpenProcess` の権限が `PROCESS_TERMINATE | PROCESS_SET_QUOTA | SYNCHRONIZE` で、`GetExitCodeProcess` に必要な照会権限がなかった。また `OpenProcess` 失敗時に NULL のまま `_abort_child` へ進み、空の Job を終了して `terminations=1` と記録していた。

**修正**

- 復旧用の権限を `PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE` に変更（`PROCESS_CLEANUP_BITS`）。復旧ハンドルは Job への割当てに使わないため `PROCESS_SET_QUOTA` は要求しない
- `OpenProcess` 失敗時は `aborted=True` として後続の後始末を抑止し、「終了未確認」「停止したまま残る可能性」を明示して `JobError` にする
- NULL ハンドルを `WaitForSingleObject` / `TerminateProcess` / `GetExitCodeProcess` に渡さない
- 復旧成功時は復旧ハンドルで終了・待機・終了コード取得を行い、`process_recovered` として 1 回だけ閉じる

**ファイル・行**

| ファイル | 関数 | 行 |
|---|---|---|
| `win_job.py` | `spawn_in_job` | 658 |
| `win_job.py` | `_ensure_exit` | 335 |
| `win_job.py` | `_open_nul_handles` | 394 |

**追加テスト（6 件）**

NULL `hProcess` + `OpenProcess` 成功（権限の実値も検査）、`OpenProcess` 失敗、空 Job を終了しないこと、子を外で終了できること、Close 失敗がないこと、`TerminateProcess` 失敗。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| 復旧権限 | 1048833（`TERMINATE\|SET_QUOTA\|SYNCHRONIZE`） | 1052673（`TERMINATE\|QUERY_LIMITED\|SYNCHRONIZE`） |
| `OpenProcess` 失敗時の Job 終了 | 1 回 | 0 回 |
| 失敗メッセージ | 「may still be running」 | 「exit is unconfirmed」 |

### R6-04 CloseHandle 失敗の伝播

**再現（修正前）**

呼び出し元の `except` の中で `spawn_in_job()` を呼ぶと、`finally` の `sys.exc_info()[1]` が外側の例外を拾い、Close 失敗をその例外へ注記するだけで、呼び出し元へ `JobError` を返さなかった（結果は `NoneType`）。

**修正**

`spawn_in_job()` 自身の進行中例外を `pending_exc` に保持し、`finally` はそれだけを見る。正常終了なら `JobError` を送出し、すでに例外がある場合は元例外を維持して `add_note` で Close 失敗を追加する。ハンドル番号・API 名・Win32 エラーは `close_sink` のレコードに残す。

**ファイル・行**

| ファイル | 関数 | 行 |
|---|---|---|
| `win_job.py` | `spawn_in_job` | 658 |
| `win_job.py` | `_close` / `_record_close_failure` | 294 / 284 |

**追加テスト（3 件）**

外側 `except` 内からの呼び出し、`JobError` 中の Close 失敗、失敗したハンドルだけが名指しされること。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| 外側 `except` 内の Close 失敗 | 外側例外へ注記、戻り値なし | `JobError` を送出 |
| `JobError` + Close 失敗 | 原因が失われる | 元の `JobError` を維持し注記を追加 |

### R6-05 `wall_s` の丸め

**再現（修正前）**

`%.3f` 固定では `0.0004` が `0.000` になり、生成側が許した正値を検証側が拒否した。`0.0001` も同様。

**修正**

`fmt_wall_s()` は 3 桁から始め、往復後も正値になるまで桁数を増やす。それでも正にならない極小値は `%.17g` を使う。`run_once()` は書式化した文字列を float に戻し、同じ `wall_seconds_acceptable()` で検査してから行を使う。

**ファイル・行**

| ファイル | 関数 | 行 |
|---|---|---|
| `campaign3.py` | `fmt_wall_s` | 915 |
| `campaign3.py` | `wall_seconds_acceptable` | 900 |
| `campaign3.py` | `run_once` | 528 |

**追加テスト（9 件）**

`0.0001` / `0.0004` / `0.0005` / `0.001` / `0.004` / `1` / 上限直前 / 上限 / 超過、0・負・NaN・Inf、0.1 ms 未満を含む 80 行 CSV の生成と再検証。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| `fmt_wall_s(0.0004)` | `0.000` | `0.0004` |
| 80 行 CSV（0.1 ms 未満を含む） | 自己拒否 | 受理 |
| 上限超過 180.001 s | 拒否 | 拒否（維持） |

**残存リスク**

既存 CSV は 2 桁、今回以降は最大 17 桁になり得る。`wall_s` を厳密比較する下流は現時点で存在しない。

### A-05 複数 writer

**実コードの再調査**

43 アンカーのうち `AudioEngine::prepareToPlay()` は `AudioEngine.Processing.PrepareToPlay.cpp:352` で `isThisTheMessageThread()` を分岐し、非メッセージスレッドでは `RebuildTelemetryReason::PrepareToPlayNonMt` を通る。`ASSERT_NON_RT_THREAD()` は RT でないことしか保証しない。したがって「全 mark がメッセージスレッド」という単一 writer の証明は成立しない。`processBlock` のアンカーは D-02 に従い存在しない。

**修正**

計測ヘッダを複数 writer 安全に変更した。

- 各スロットは `compare_exchange_strong` で 0（空）から 1（予約・書込み中）へ遷移させ、同じスロットを 2 人が取れない
- 3 フィールドを書いた後に `state[index].store(2, release)`
- `dump()` は各スロットの状態を `acquire` で読み、2 のものだけ出力する。予約順と完成順が違っても、未完成スロットを完成扱いしない
- 256 スロットすべて予約済みならその mark は破棄する。必須タグが欠けるため測定は失敗し、成功扱いにはならない
- ロック・動的確保・待機は追加していない。RT 経路も変更していない

**ファイル・行**

| ファイル | 対象 | 行 |
|---|---|---|
| `instrument_c3.py` | `HEADER` の `states()` / `mark()` / `dump()` | 110 以降 |
| `instrument_c3.py` | モジュール docstring のスレッド契約 | 20 付近 |

**追加テスト（6 件、既存 4 件を改訂）**

ヘッダの複数 writer 契約、予約と公開の分離、ready のみ dump、ロック・確保・待機なし、C++ コンパイル、8 スレッド × 20 mark（160 件・重複なし）、300 mark の 256 上限、予約済み未完成スロットを dump しないこと。トレース先は日本語パス（`トレース.txt`）で実行した。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| 同一スロットの同時予約 | カウンタ先行で起こり得る | `compare_exchange` で不可 |
| 未完成スロットの dump | 読める | 読まない（`staged 0 0 1`） |
| 8 スレッド 160 mark | 未検証 | 160 件・重複 0 |
| 300 mark | 未検証 | 256 件で停止 |

### R6-07 `run_measured` の sink 依存

`run_measured()` はグローバル統計の差分をやめ、`spawn_in_job(..., close_sink=...)` の呼び出し単位リストを見る。`TimeoutError` / `JobError` / `OSError` を `MeasurementError` に変えるときは `from exc` で原因を保持し、元例外の `__notes__` を本文にも含める。

| ファイル | 関数 | 行 |
|---|---|---|
| `campaign3.py` | `run_measured` | 647 |
| `win_job.py` | `spawn_in_job`（`close_sink` 引数） | 658 |

追加テスト 2 件（原因の保持、タイムアウト時の後始末失敗の保持）。

### R6-08 Job 未割当て段階

`_abort_child()` に `assigned` を追加した。`on_spawned` や `AssignProcessToJobObject` の失敗では Job に何も入っていないため、空 Job を終了しない。外部 Job でも、割当て前なら「子孫が残る」と誤報しない。`_open_nul_handles()` の Close 失敗は呼び出し単位 sink へ渡し、`JobObject.close(sink)` の `close_error` は対象 sink を参照する。

| ファイル | 関数 | 行 |
|---|---|---|
| `win_job.py` | `_abort_child` | 611 |
| `win_job.py` | `_open_nul_handles` | 394 |
| `win_job.py` | `JobObject.close` | 565 付近 |

追加・改訂テスト 3 件（割当て失敗で外部 Job を誤報しない、割当て済み外部 Job のタイムアウト、ルート終了）。

### R6-09 `verify_provenance.py` の入力検証

- `nsl` / `ls` は有限かつ 0 以上を必須にした。負値・NaN・Inf を拒否する
- ヘッダ名は前後空白を除いて空なら拒否する
- `REQUIRED_COLUMNS` は `SIGNATURE_COLUMNS` を含む。`S2_noise` / `S2_cpu` / `init_cpu` などが欠けたら exit 3
- 欠落列を空文字として黙殺しない

| ファイル | 対象 | 行 |
|---|---|---|
| `verify_provenance.py` | `CORE_COLUMNS` / `SIGNATURE_COLUMNS` / `REQUIRED_COLUMNS` | 42〜56 |
| `verify_provenance.py` | `main`（ヘッダ、nsl/ls） | 100 以降 |

追加テスト 11 件。修正前は署名列 3 種の欠落を受理し、E0/E1 行の `nsl=-1` / `NaN` を受理していた。修正後はすべて拒否する。

### R6-10 書込み・公開

- 既存ディレクトリは Windows で一時ファイルを実際に作って消し、ACL を検査する（`os.access` は ACL を見ない）
- `os.link` が使えないファイルシステムでは `O_CREAT | O_EXCL` で排他的に作成し、内容をコピーする。上書きはしない。この経路だけは公開中のファイルが見える（非アトミック）ことを docstring に明記
- コピー途中で失敗したら最終名のファイルを削除し、`SettingsError` にする
- stale `.tmp` の退避を `_stash_stale_tmp()` に分離し、今回の `.tmp` を開く前に完了させる。退避に失敗した場合は今回の `.incomplete` に混入させず停止する
- `validate_csv()` の先頭で `check_fixture_definition()` を呼ぶ

| ファイル | 関数 | 行 |
|---|---|---|
| `campaign3.py` | `_probe_writable` / `_require_writable_location` | 308 / 324 |
| `campaign3.py` | `_publish_exclusive` | 959 |
| `campaign3.py` | `_stash_stale_tmp` | 1057 |
| `campaign3.py` | `validate_csv` | 696 |

追加テスト 5 件。修正前は hard link 非対応で公開できず、stale `.tmp` の退避失敗時に前回の残骸を今回の `.incomplete` として保存し得た。

### R6-11 テスト品質

- `alive(pid)` は PowerShell の終了コードと出力値（true/false）を検査し、失敗を False として黙殺しない
- `SetHandleInformation` に `argtypes` / `restype` を設定し、戻り値を検査する
- A-05 は文字列検査だけでなく、g++ でコンパイルして実行する
- 0.1 ms 未満を含む 80 行 CSV を追加
- 重複していた `failures = ...` 行を削除
- 循環テストは実データで実施（既存を維持）。ただし当時のデータは 1→4→2→3 の一本道で、閉路ではなかった（R7 の M-3 で修正）

### R6-12 B-14〜B-17

**B-14 `judge_campaign3.py`**

- `load()` で余剰列・欠損列・空ヘッダ・重複ヘッダを exit 3 にする
- docstring の終了コードを実際に合わせる（provenance 不一致は 1、drift は 2）
- `parse_fixture_fingerprint()` は `name=16桁小文字hex` を必須にし、重複・短い・非 hex を exit 3 にする

| ファイル | 関数 | 行 |
|---|---|---|
| `judge_campaign3.py` | `load` | 88 |
| `judge_campaign3.py` | `parse_fixture_fingerprint` | 194 |

追加テスト 6 件。修正前は余剰列・欠損列・空白ヘッダ・重複ヘッダをすべて受理していた。

**B-15 `instrument_c3.py`**

- アンカー失敗時にヘッダを先に書いていた矛盾を解消。全アンカー成功後にだけヘッダとソースを書く
- `dump()` のパス取得とファイル open を `GetEnvironmentVariableW` / `_wfopen_s` に変更（日本語パス対応）
- dead code だった `CONVOPEQ_M236_REINIT` ブロックを削除（`file branch end` の override）
- REPO とそのサブディレクトリ、REPO を含むディレクトリを `realpath` で拒否（ジャンクション対策）
- `instrument.py`（アンカー元）を `environment.json` の `instrumentation` に記録

**B-16 `record_environment.py`**

- `sh()` は非ゼロ終了を `SystemExit` にし、空文字を実値として記録しない
- `JUDGE_EXPECTATIONS` は `campaign3.JUDGE_EXPECTATIONS` を参照し、二重定義をなくした

**B-17 その他**

- `PROCESS_ALL_ACCESS_BITS` と未使用の `close_before` を削除
- `CreateProcessW` の `lpApplicationName` を NULL にする方針と理由をコメント化
- テスト終了時に `%TEMP%` の stdio 検証ファイルと成功時の sandbox を削除

---

## 4. テスト結果

### 修正後の全 7 スイート（コード `d85a2cb9`）

| スイート | ケース | 失敗 | 終了コード |
|---|---:|---:|---:|
| `test_campaign3.py` | 108 | 0 | 0 |
| `test_csv_and_judge.py` | 52 | 0 | 0 |
| `test_verify_provenance.py` | 62 | 0 | 0 |
| `test_process_failures.py` | 31 | 0 | 0 |
| `test_job_object.py` | 91 | 0 | 0 |
| `test_success_path.py` | 28 | 0 | 0 |
| `test_abnormal_exit.py` | 23 | 0 | 0 |
| **合計** | **395** | **0** | |

前回 A ラウンドの 326 ケースは今回の結果に流用していない。今回追加したのは 69 ケースである（`test_campaign3` +28、`test_csv_and_judge` +6、`test_verify_provenance` +11、`test_job_object` +24）。288（A ラウンド前）+ 38（A）+ 69（R6）= 395。

### 修正前コードでの再現

`e49ef8a7` の 6 スクリプトに今回のテストを当てた結果:

| スイート | 結果 | 代表的な検出 |
|---|---|---|
| `test_verify_provenance.py` | 62 ケース中 11 失敗 | 署名列欠落の受理、E0/E1 の `nsl` 負値・NaN の受理 |
| `test_job_object.py` | 91 ケース中 11 失敗 | 2 回目ポーリングで `[]`、復旧権限不足、空 Job の終了、外側 except で Close 失敗が消える |
| `test_csv_and_judge.py` | 52 ケース中 6 失敗 | 余剰列・欠損列・空白/重複ヘッダ・不正 fingerprint の受理 |
| `test_campaign3.py` | 実行不能 | hard link 非対応時に `_publish_exclusive` が `SettingsError` を送出し、そこで停止 |

### 追加テストの内訳

| 項目 | 件数 |
|---|---:|
| R6-01 | 10 |
| R6-02 / R6-03 | 6 |
| R6-04 | 3 |
| R6-05 | 9 |
| R6-07 | 2 |
| R6-08 | 3 |
| R6-09 | 11 |
| R6-10 | 5 |
| R6-11 / A-05 | 6 |
| B-14 | 6 |
| B-15 / B-16 | 8 |
| 合計 | 69 |

### ログ

保存場所: `doc/work113/20261202-0053_キャンペ3/test-logs/`

| ファイル | サイズ | SHA-256 |
|---|---:|---|
| `summary.json` | 2,675 | `7891ccc160a3dfdc2511ed1dc4dc0094cf51f3c8986c72c93b0a964b21bd98e7` |
| `test_campaign3.log` | 9,721 | `b99b3692a998465693afc380b477a2242a84712cf2015e72c124a9463ba13c69` |
| `test_csv_and_judge.log` | 4,938 | `4929eab07085d72ef6448296f336e7d85ab8e70cb5c549aa7b13a26fcc9cdec8` |
| `test_verify_provenance.log` | 5,939 | `7d708a734d09d88968f2ee1218e78cbbf95bb59268787b4226e8a3bf1346e3d8` |
| `test_process_failures.log` | 2,406 | `8edd86cfec549782a2972ae260300cbb211637cfd71ffec9fc6cc2e404e6b6ce` |
| `test_job_object.log` | 10,481 | `7d654bd64dc710de0b1ac6059d5b39903af4ce1d33795c128f94ba246f74618e` |
| `test_success_path.log` | 3,018 | `199ff4a9d78e3e0fa7c8ade286398d390d17a96dffcf6ebf6d6d0def9710b9b4` |
| `test_abnormal_exit.log` | 1,964 | `b6025129456520d095ac042dc3b517f9a5ba6db13c48da666aed53c54645ff0b` |

`test-logs/` は**未コミット**である。証拠として採用するのは内容・件数・SHA-256 であり、コミット済みであることではない。`summary.json` の `git_head` は `d85a2cb9` で、テストを実行したコードと一致する。

### 第三者検証

**未実施。** すべて作者環境での実行であり、第三者が再実行した結果ではない。

---

## 5. Git

| 項目 | 値 |
|---|---|
| branch | `impl/p0-20261129` |
| 修正前 HEAD | `e49ef8a7` |
| コード修正 HEAD | `d85a2cb9` |
| upstream | `gh/impl/p0-20261129` @ `27f838cf` |
| ahead / behind（コード修正後） | 21 / 0 |
| push | なし |

| コミット | 役割 |
|---|---|
| `e49ef8a7` | 前回 A-01〜A-05 報告 |
| `d85a2cb9` | **コード修正**（R6-01〜R6-12）。テスト 4 本を含む。10 ファイル、+1,258 / −162 |
| 本報告コミット | 報告書・`environment.json`・状態記録 |

`environment.json` の `git.commit` は `d85a2cb9` である。テストはこのコミットの内容に対して実行した。

### 変更ファイルの SHA-256

| ファイル | サイズ | SHA-256 |
|---|---:|---|
| `campaign3.py` | 53,526 | `85b658428494dea02752b1388c32794a262eb34ebc6904ae88daf565debbaa36` |
| `win_job.py` | 45,949 | `0ac95abb8fac7fd4889d89c4f363e160d3358e8088557fbdb87c621b1a5c5e29` |
| `verify_provenance.py` | 14,130 | `644ae044f636a72e10cf5026cd61559c1a9cc80fa19a1e702cd52f787de6ecbb` |
| `judge_campaign3.py` | 17,332 | `f9c845cdcb296e46bb21861a970acfa5cee0591e68c9a6b5fcaab69ae8370954` |
| `instrument_c3.py` | 15,611 | `64812472d6c22f9ee220a03ca1f123714f942ca6f460bf17a3f99b7beacff16c` |
| `record_environment.py` | 9,123 | `5be858d4dbb74e755529f4d8df4d73de18b222133e02a254bc9b2911daff332e` |
| `test_campaign3.py` | 39,918 | `5277fac5a9ef50ca7fb630c6f40bb24caa243079a39b689cc9a2aa812ebeee1a` |
| `test_csv_and_judge.py` | 18,160 | `cc2be4807ac7f83f61cc8033541dfaf6b9c746a16aa944b87e117ea994134be9` |
| `test_verify_provenance.py` | 18,271 | `95a978a54e0e74027ff4a895a7bb578e9a96e6871b4c5b6404ead76495a0b2db` |
| `test_job_object.py` | 44,704 | `15a045dacad35a859af215085c2055b4f653e18d7a466bcee4fcf6a4f97c82f7` |
| `environment.json` | 6,702 | `180c111979a4d9a8c4f91afaeed455cc9901e071c6765828ccff5665ba746b09` |
| `phase-a-state-before-r7.json` | 4,482 | `4d144375082431561063632ac6dd02954b3d270a836bd3446ef9eca53abcab39` |
| `phase-a-state-after-r7.json` | 5,167 | `097d4f88f65e3e73815d3ae0f42ba402e6e24e02b3085c1987c07d47f9425027` |

---

## 6. 計測用バイナリ

| 項目 | 値 |
|---|---|
| パス | `%TEMP%\c3-build\ConvoPeq_artefacts\Release\ConvoPeq.exe` |
| サイズ | 48,205,312 B |
| SHA-256 | `1c6d6397eb9e06bbfd736b431125ff840834ef93f28df2b4cd3ec6f730281ca7` |
| 旧 | `a292fc5d29abf389…`（破棄） |
| 理由 | A-05 のヘッダ（複数 writer + wide API）変更で再ビルド |

再ビルド後、隔離した appdata に fixture を置いて E2 を 1 回実行した。

| 項目 | 結果 |
|---|---|
| 終了コード | 0 |
| 必須 24 マーク | すべて存在 |
| マーク総数 | 45 |
| `cb first` | 無し |
| トレース | `test-logs/smoke/e2-trace.txt`（1,504 B、`d14ed51e…`） |
| CLI ログ | `test-logs/smoke/e2-cli.log`（6,986 B、`f68bdf2c…`） |

正式 80 回測定は行っていない。したがって `campaign3.csv` は生成していない。

---

## 7. environment.json

| 項目 | 値 |
|---|---|
| `git.commit` | `d85a2cb910e2…` |
| `git.test_logs_committed` | `false` |
| `binary.sha256` | `1c6d6397eb9e06bb…` |
| `binary.size` | 48,205,312 |
| `instrumentation.anchor_source` | `…\20261122-1652_236原因分析\instrument.py` |
| `instrumentation.anchor_source_sha256` | `5aa2f8846a9740ef…`（18,723 B） |

`git.campaign_files_dirty` には、生成時点で未コミットだった `environment.json` 自身と `phase-a-state-before-r7.json` が記録されている。これは環境記録を書く前に `git status` を取るためで、両方とも本報告コミットに含める。

---

## 8. 未解決事項と残存リスク

1. **B-14〜B-17 の監査全文は未取得。** 指示に列挙された項目だけを修正した。列挙外の項目が残っている可能性は排除できない。推測で「解消済み」とは扱わない。
2. **hard link 非対応時の公開は非アトミック。** 排他的作成で上書きは防ぐが、コピー中に最終名が見える。
3. **子孫検出の作成時刻 `null`。** PID 再利用を判別できない場合は子孫として扱う。
4. **A-05 の並行ストレステストはヘッダ単体。** 実製品で複数スレッドから同時に mark する状況を再現したものではない。契約上は複数 writer 安全だが、実呼び出しの同時性は測定していない。
5. **テストログは未コミット。** 第三者の再実行もない。
6. **`wall_s` の桁数。** 2 桁の既存 CSV と最大 17 桁の新 CSV が混在し得る。
7. **R6-06 は指示に存在しない。** 対応表では対象外とした。
8. **Phase A 受入の残条件。** B-14〜B-17 の全文確認、テストログの扱いの確定、独立レビュー。Phase B はこれらが済むまで開始しない。

---

## 9. 実施していないこと

- Phase A の承認
- Phase B の開始
- 正式 80 回測定と `campaign3.csv` の生成
- push
- main への merge
- Issue #252 への投稿（本報告の確定後に行う）

---

## 参照

- `doc/work113/20261202-0053_キャンペ3/static-analysis-a-response.md`
- `doc/work113/20261202-0053_キャンペ3/phase-a-report.md`
- `doc/work113/20261202-0053_キャンペ3/environment.json`
- `doc/work113/20261202-0053_キャンペ3/test-logs/`
- `doc/residual-20261101/D02-MEASUREMENT-DESIGN-20261101.md`
