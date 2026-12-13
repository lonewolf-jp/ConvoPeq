# キャンペーン 3 Phase A — 追加監査 B-01〜B-13 対応報告

対象 Issue: #252
コード基準: `0942abbc`
計測用バイナリ: `fd908309ca5928b1…`（48,206,336 B）
作成日: 2026-12-02
Phase A の状態: **未承認**（B-14 以降の監査指摘が未提示）
Phase B: **未実施**
push: **未実施**

---

## 1. この報告の範囲

追加監査で示された B-01〜B-13 を修正し、各指摘に対して再現条件・修正内容・追加テスト・
検証結果を記録した。B-14 以降は監査レポート全文が手元にないため、**未確認**として分離する。

前回報告 `phase-a-report.md` の 215 ケースは、今回の修正で **288 ケース**になった。
テスト結果の正本は `test-logs/summary.json` と各ログであり、これらはコミットに含まれて
いない（§9）。

---

## 2. 指摘ごとの対応

| ID | 重大度 | 対象 | 再現条件 | 修正 | 追加テスト | 結果 |
|---|---|---|---|---|---|---|
| B-01 | 最高 | `win_job.spawn_in_job` 613 | `on_spawned` が例外を投げる、またはプロセスハンドル検査で失敗する | `CreateProcessW` 成功直後から内側の `try` に入れ、`except BaseException` で必ず `_abort_child` を通す。`KeyboardInterrupt` も同じ経路 | `on_spawned` 例外、`KeyboardInterrupt`、割り当て失敗、Resume 失敗 | 子は毎回 `children_terminated=1` で消滅。例外は元の型のまま伝播 |
| B-02 | 最高 | `win_job._abort_child` 576、`spawn_in_job` 613 | Resume 後の WAIT_FAILED / GetExitCode 失敗 / タイムアウト | Job の所有権を明文化。自分の Job は `TerminateJobObject` → `wait_empty` → root 確認。外部 Job は終了せず root のみ終了し、例外に「子孫が残り得る」と注記 | 外部 Job の割り当て失敗、Terminate 失敗、WAIT_FAILED、GetExitCode 失敗 | 自分の Job は子孫 0 件。外部 Job は `external_job_untouched=1` で開いたまま |
| B-03 | 高 | `campaign3.parse_trace` 415 | CPU 列欠損、CPU 不正値、重複タグ | 3 列必須。CPU 列欠損・非整数・-2 以下・重複タグを `MeasurementError` にする。`-1` は計測失敗の sentinel として通す | 正常、列欠損、不正値、-1、重複、必須タグ欠落 | 6 ケースすべて期待どおり |
| B-04 | 高 | `verify_provenance.main` 92 | 空ヘッダ名、重複ヘッダ、必須ヘッダ欠損 | `None` だけでなく空文字列も拒否。重複ヘッダも拒否 | 空ヘッダ、重複ヘッダ、`ls_sha` 欠損 | 3 ケースとも exit 3 |
| B-05 | 高 | 7 スイート | `rc in (0,1,2)` の曖昧判定、別行の PASS 文字列、`build_finished_csv` だけの検証 | 終了コード・VERDICT・対象ゲート行を個別に検証。正常 CSV は実際に judge PASS する fixture で構築。`do_run` 経路を追加。PowerShell 失敗を「子孫なし」にしない。子プロセス生成をマーカーで確認。HANDLE_LIST を実測 | §7 の全 288 ケース | すべて成功。曖昧な `rc in (...)` は 0 件 |
| B-06 | 高 | `win_job.find_descendants` 839 | 中間プロセス終了、PID 再利用、JSON null/空/破損、PowerShell 失敗 | 作成時刻で PID 再利用を判定。`known` で観測済みメンバーを累積。root を除外。null/空/破損/rc≠0 は `JobError`。解析不能を「子孫なし」にしない | null、空、破損、rc=1、root 自己参照、循環、再利用 | 7 ケースすべて期待どおり |
| B-07 | 高 | `win_job.JobObject.close` 431 | `CloseHandle` 失敗後の再 close | 状態を `open` / `closed` / `failed` で管理。失敗時はハンドル値を保持したまま再 close を拒否し、`False` を返す。成功扱いにしない | 失敗 2 回で `CloseHandle` 呼び出し 1 回、成功後の二重 close は安全 | 両方成功 |
| B-08 | 中 | `win_job._wait_result` 289、`_ensure_exit` 308、`_open_nul_handles` 363、`spawn_in_job` 613 | WAIT_FAILED、GetExitCode 失敗、Close 失敗 | WAIT_FAILED を WAIT_TIMEOUT と分離し `GetLastError` を保存。GetExitCode 失敗は成功扱いにせず `children_terminated` を増やさない。NUL cleanup と finally の Close 結果を記録し、成功時は呼び出し側へ `JobError` で通知 | WAIT_FAILED、GetExitCode 失敗、thread/process/job の Close 失敗、campaign3 経由の Close 失敗 | すべて検出。Close 失敗は `handles_closed=5` のまま |
| B-09 | 中 | `campaign3.run_once` 477 | システム時刻の変更 | `time.monotonic()` に変更。`wall_s` は 0 より大きく、timeout+60 秒未満を要求 | `do_run` 実経路で `wall_s > 0`、`validate_csv` の範囲外拒否 | 成功 |
| B-10 | 中 | `campaign3.load_settings` 175 | settings から必須 fixture が欠落 | `REQUIRED_FIXTURES` を定義し、欠落と未知の fixture 名を拒否。ハッシュは 16 桁の小文字 hex に限定 | 欠落、未知 | 2 ケースとも exit 2 |
| B-11 | 中 | `campaign3.verify_inputs` 307、`do_dry_run` 762 | `--check` / `--dry-run` の副作用、hash 前の例外 | `create_dirs=False` の読み取り専用経路を追加。ディレクトリも probe ファイルも作らない。dry-run は入力検証を hash より先に実行 | `--check` / `--dry-run` で出力・work・appdata が作られないこと、dry-run の missing binary | 3 ケースとも成功 |
| B-12 | 中 | `campaign3.do_run` 880、`validate_csv` 627、`_publish_exclusive` 822、`_qpc_per_ms` 1006 | 想定外例外、stale tmp、既存 CSV、QPC、CSV の split/join | `BaseException` で fh を閉じ `.incomplete` を保全。stale tmp は `.tmp.previous` に退避。公開は `os.link` で上書き拒否。QPC は argtypes/restype・戻り値・frequency を検査。CSV は `csv` モジュール。round/pos は厳密な整数。行間 provenance と per-row fixture を検証 | ValueError 注入、OSError 注入、stale tmp、既存 CSV、QPC、quoted field、round/pos、順序、fixture、provenance | すべて成功 |
| B-13 | 中 | `verify_provenance.main` 92 | settings が null/配列/文字列、fixtures_dir 未使用、ds/ls/nsl_sha 未検証、丸め値の重複判定 | settings は dict 必須。fixtures_dir の実ファイルを hash。per-row fixture 列を検証。重複判定を全 timing + fixture の完全一致に変更 | null/配列/文字列、改ざん fixture、row の ds_sha、完全重複、S2/S4 のみ一致 | すべて成功 |

---

## 3. B-14 以降の扱い

今回の指示文に含まれる監査レポートは B-14 の途中で終わっており、B-14 の全文と
B-15 以降は、この作業環境のリポジトリ・セッション・一時ファイルのいずれにも存在しない。
`B-01`〜`B-13` は指示文から復元できたが、B-14 以降は復元できない。

したがって、B-14 以降を **解消済みとして扱わない**。指摘 ID・対象・再現条件・修正・
テストを記録するには、監査レポート全文の提供が必要である。受領後に同じ表へ追記する。

現時点で言えるのは次の 2 点だけである。

- B-14 が何を指すかは不明（指示文は B-14 の途中で切れている）。
- B-15 以降の存在は不明。番号の飛びから、少なくとも B-14 の続きがあることだけ分かる。

---

## 4. 修正したファイルと関数

| ファイル | 主な変更 |
|---|---|
| `win_job.py` | `_wait_result`、`_ensure_exit`、`_open_nul_handles`、`_abort_child`、`spawn_in_job`、`JobObject`（close 状態・`wait_empty`・`active_processes`）、`find_descendants`、`process_creation_time` |
| `campaign3.py` | `load_settings`（必須 fixture）、`parse_trace`（3 列・重複）、`run_once`（monotonic・wall 検査）、`run_measured`（Close 失敗の通知）、`validate_csv`（csv モジュール・順序・fixture・provenance）、`verify_inputs`（読み取り専用）、`do_dry_run`（検証順序）、`_publish_exclusive`、`do_run`（BaseException・stale tmp・公開）、`_qpc_per_ms` |
| `verify_provenance.py` | 空/重複ヘッダ、dict 以外の settings、fixtures_dir の実ファイル検証、per-row fixture、完全一致の重複判定 |
| `record_environment.py` | `generated_artifacts`、`test_logs_committed`、`test_logs` のハッシュ |

差分（`a181fffa..0942abbc`、キャンペーン 3 のディレクトリのみ）:
12 files changed, 1,772 insertions(+), 347 deletions(-)。

---

## 5. 旧実装で欠陥が検出できることの確認

新しいテストが「通るだけ」でないことを、`a181fffa` の実装で確認した。

| 確認 | 旧実装の結果 | 今回のテスト |
|---|---|---|
| CPU 列のない trace | 2 列を受理し、CPU を 0 として返した | `MeasurementError`（3 列必須） |
| 必須 fixture の欠落 | settings を受理した | exit 2（missing required file） |
| Close 失敗後の再 close | 2 回目が `True`（成功扱い） | 2 回目も `False`、`CloseHandle` は 1 回だけ |
| 空ヘッダ名の CSV | `verify_provenance` が rc=0 で受理 | exit 3（empty column name） |
| 改ざんされた fixture | `verify_provenance` が rc=0 で受理 | exit 1（does not match the settings） |

Job Object の割り当て失敗時のリークは、前回の実測（`0eb5eab9` と `2afb575d`）で
子プロセスが残ることを確認済みである。今回のテストは `on_spawned`、Resume、
`KeyboardInterrupt`、WAIT_FAILED の各経路で `children_terminated=1` を要求する。

---

## 6. テスト結果

| スイート | ケース | 失敗 |
|---|---:|---:|
| `test_campaign3.py` | 63 | 0 |
| `test_csv_and_judge.py` | 46 | 0 |
| `test_verify_provenance.py` | 36 | 0 |
| `test_process_failures.py` | 31 | 0 |
| `test_job_object.py` | 61 | 0 |
| `test_success_path.py` | 28 | 0 |
| `test_abnormal_exit.py` | 23 | 0 |
| **合計** | **288** | **0** |

実行は各スイートを個別のプロセスで行い、`test-logs/` に実行コマンド・cwd・開始時刻・
経過・終了コード・全出力を保存した。`test-logs/summary.json` の合計は 288 で、
各ログの `case(s)` 行と一致する。

---

## 7. 成果物と Git

| 項目 | 値 |
|---|---|
| ブランチ | `impl/p0-20261129` |
| コード基準 | `0942abbc` |
| 環境記録の基準 HEAD | `9eb79c54`（コードを含む） |
| 本報告のドキュメントコミット | 本ファイルを含むコミット（後述） |
| upstream | `gh/impl/p0-20261129` @ `27f838cf` |
| push | **未実施** |
| Phase B 80 回 | **未実施** |

`test-logs/` は **コミットされていない**。`environment.json` の
`git.test_logs_committed` は `false`、`generated_artifacts` に
`?? …/test-logs/` を記録した。証拠として採用する範囲は次のとおり。

- 採用する: 各ログの実行コマンド・終了コード・件数・失敗数、`summary.json` の集計、
  ログの SHA-256
- 採用しない: 「コミット済みの証拠」であること。第三者が同じ環境で再実行した結果では
  ないこと

`campaign_files_dirty` は空である。`git status --porcelain` のキャンペーン 3 に
関する未追跡行は `?? …/test-logs/` の 1 行だけで、これはソースと文書の追跡ファイルに
未コミット変更がないことを意味する。`test-logs/` が clean であることを意味しない。

---

## 8. 未解決事項

1. **B-14 以降。** 監査レポート全文が未提供。解消済みとして扱わない。
2. **Phase B。** 追加監査の全指摘解消と Phase A 承認の後に開始する。
3. **+29 ms の共通オフセット、S4 の +19 ms。** 原因未解明のまま。補正しない。
4. **テストログの再実行証拠。** 今回は作者環境での実行であり、第三者再実行ではない。
5. **外部 Job の子孫。** `owns_job=False` では root だけを終了し、外部 Job の子孫は
   所有者に委ねる。これは契約であり、リークではない。呼び出し側が Job を閉じる責任を負う。

---

## 9. 参照

- `doc/work113/20261202-0053_キャンペ3/phase-a-report.md`
- `doc/work113/20261202-0053_キャンペ3/environment.json`
- `doc/work113/20261202-0053_キャンペ3/test-logs/`
- `doc/residual-20261101/D02-MEASUREMENT-DESIGN-20261101.md`
- Microsoft Learn, Create processes:
  <https://learn.microsoft.com/windows/win32/procthread/creating-processes>
