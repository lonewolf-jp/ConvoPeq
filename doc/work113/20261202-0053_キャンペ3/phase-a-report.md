# Issue #252 キャンペーン 3 — Phase A 追加監査対応報告（B-01〜B-13）

作業日時: 2026-12-02 / 作業名称: キャンペ3
作業環境: `C:\VSC_Project\integ\ConvoPeq`（ブランチ `impl/p0-20261129`）

**Phase B（実測）は開始していない。** 本報告は独立監査で指摘された不備の修正と、
その再検証の結果である。

---

## 0. 結論

| 項目 | 結果 |
|---|---|
| Job Object の API 宣言・権限・戻り値検査 | 修正済み。今回、`CloseHandle` の戻り値検査と二重 Close 防止を追加 |
| 子プロセス起動前の割り当て | `CREATE_SUSPENDED` → 割り当て → `ResumeThread`。所属を実測確認 |
| Job Object 単独での終了 | 実証。`taskkill` 不使用、`kill_fallbacks = 0` |
| 設定失敗時の子プロセス終了保証 | **追加**。割り当て・Resume 失敗でも子を終了し、PID で消滅を確認 |
| 子孫プロセスの検証 | **追加**。runner の PID から `ParentProcessId` をたどる方式に変更 |
| CSV の数値精度 | **修正**。正値が `0.0` に丸められない不変条件を追加 |
| CPU 計測と D-02 の整合 | **修正**。RT callback のマークを除去し、失敗値を `-1` で識別 |
| 標準入出力の契約 | **明文化**。NUL を明示的に継承し、無関係なハンドルを渡さない |
| 80 行の正常系完成 CSV | 生成・検証・判定まで成功（変更なし） |
| テストの偽陽性 | 修正済み。今回の新規テストは旧実装で失敗することを実測 |
| fixture 3 列の必須化 | 修正済み（変更なし） |
| `.tmp` / `.incomplete` の保全 | 修正済み（変更なし） |
| `--judge-only` の入力検証 | 追加済み（変更なし） |
| `verify_provenance.py` の行構造 | 修正済み（変更なし） |
| 追加監査 B-01〜B-13 | **修正済み**（B-14 以降は監査レポート未提供のため未確認） |
| テスト総数 | **288 ケース、成功 288、失敗 0** |
| 測定条件・判定基準 | **未変更** |

---

## 1. 修正前の状態（Step 1）

| 項目 | 値 |
|---|---|
| 作業開始時 HEAD | `a181fffa255c` |
| ブランチ | `impl/p0-20261129` |
| upstream | `gh/impl/p0-20261129` @ `27f838cf` |
| ahead / behind | 15 / 0（push なし） |
| 既存の `.tmp` / `.incomplete` / 完成 CSV / trace | **なし**（保全対象なし） |
| 既存のテストログ | 215 ケース分の 7 ファイル。`%TEMP%\c3-test-logs-a181fffa\` に退避 |
| 記録ファイル | `phase-a-state-before-r3.json`、`phase-a-state-before-r5.json` |

作業開始時の全ファイル SHA-256 は `phase-a-state-before-r3.json` に保存した。
前回の `phase-a-state-before.json` もそのまま残している。

---

## 2. Job Object の修正

### 2-1. 修正前の問題（実測で確認）

第 3 回の実装は `OpenProcess` に `0x0100 | 0x0800`（`PROCESS_SET_QUOTA | PROCESS_SUSPEND_RESUME`）
を渡していた。`AssignProcessToJobObject` には `PROCESS_SET_QUOTA` と `PROCESS_TERMINATE`
が必要で、旧実装では **error 5（ACCESS_DENIED）で失敗**していた。

実測結果（修正前のコードをそのまま実行）:

```
current 0x0900: OpenProcess ok, AssignProcessToJobObject=0 err=5
correct 0x0101: OpenProcess ok, AssignProcessToJobObject=1 err=0
```

戻り値を検査していなかったため、割り当てに失敗したまま測定が続いていた。
子プロセスは Job Object の外にあり、タイムアウト時に `taskkill /T /F` だけが
実際の終了手段になっていた。つまり「Job Object で終了している」証拠はなかった。

### 2-2. 修正内容（`win_job.py` を新設）

Job Object の操作を独立モジュールに分離した。

**アクセス権**

```python
PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100
# AssignProcessToJobObject が必要とするのは SET_QUOTA。TERMINATE も併せて要求する。
```

**API 宣言**（すべて `restype` / `argtypes` を明示）

| API | restype | argtypes |
|---|---|---|
| `CreateJobObjectW` | `HANDLE` | `LPVOID, LPCWSTR` |
| `SetInformationJobObject` | `BOOL` | `HANDLE, c_int, LPVOID, DWORD` |
| `AssignProcessToJobObject` | `BOOL` | `HANDLE, HANDLE` |
| `TerminateJobObject` | `BOOL` | `HANDLE, UINT` |
| `CloseHandle` | `BOOL` | `HANDLE` |
| `OpenProcess` | `HANDLE` | `DWORD, BOOL, DWORD` |
| `CreateProcessW` | `BOOL` | `LPCWSTR, LPWSTR, LPVOID, LPVOID, BOOL, DWORD, LPVOID, LPCWSTR, POINTER(STARTUPINFOW), POINTER(PROCESS_INFORMATION)` |
| `ResumeThread` | `DWORD` | `HANDLE` |
| `WaitForSingleObject` | `DWORD` | `HANDLE, DWORD` |
| `GetExitCodeProcess` | `BOOL` | `HANDLE, POINTER(DWORD)` |
| `IsProcessInJob` | `BOOL` | `HANDLE, HANDLE, POINTER(BOOL)` |

`HANDLE` を `wintypes.HANDLE` として宣言しないと、64 ビットのハンドルが 32 ビットへ
切り詰められる。宣言も不足していた。

**戻り値の検査**

すべての Win32 呼び出しの後に検査し、失敗は `JobError` にする。
`AssignProcessToJobObject` の戻り値も検査する（旧実装は無視していた）。

**起動と割り当ての競合排除**

```
CreateProcessW(CREATE_SUSPENDED)   ← 子は 1 命令も実行していない
  ↓
AssignProcessToJobObject            ← ここで所属が確定
  ↓
ResumeThread                        ← ここから実行開始
```

子プロセスが Job Object の外で動く窓は存在しない。`Popen` で起動してから
`OpenProcess` で割り当てていたため、その間に子が孫を起動できる競合があった。

**ハンドル寿命と CloseHandle の検査**

- ジョブ: `spawn_in_job` の `finally` で `close()`
- プロセス・スレッド・NUL 3 本: 同じ `finally` で `CloseHandle`
- 正常 1 回の測定で閉じるハンドルは **6 本**（NUL 3 + process + thread + job）。
  `handles_closed` は成功した Close だけを数える
- `CloseHandle` の戻り値を検査する。失敗したら API 名・ハンドル値・`GetLastError()` を
  `close_failures` に記録し、`handles_closed` は増やさない
- `JobObject.close()` は成否にかかわらず `handle = None` にする。同じハンドルを
  二重に閉じる経路を作らない
- `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` を設定しているため、ハンドルを閉じた時点でも
  残存メンバーは終了する
- `owns_job=False`（呼び出し側が Job を渡す）では `spawn_in_job` は Job を閉じない。
  どちらの経路もテストする

**失敗時の扱い**

ジョブの生成・設定に失敗した場合は、子プロセスを **起動しない**。

一方、`CreateProcessW` の後（割り当て・Resume・待機・終了コード取得）で失敗した場合は、
子は既に存在する。停止状態の子は生きたプロセスであり、Job を閉じても消えないため、
次の順で確実に終了させる。

```
自分が作った Job:
  TerminateJobObject
  → QueryInformationJobObject で ActiveProcesses = 0（最大 30 秒）
  → root の WaitForSingleObject

外部から渡された Job:
  TerminateProcess（root のみ）
  → 外部 Job は終了しない（子孫は所有者の責任）

共通:
  → GetExitCodeProcess（戻り値も検査。失敗は成功扱いにしない）
  → CloseHandle（process / thread / NUL / job）
```

子は `CREATE_SUSPENDED` で作るので、割り当てに失敗した時点では 1 命令も実行していない。
それでもプロセスとしては存在するため、終了と消滅確認を行う。終了要求は非同期なので、
`TerminateProcess` の成功だけでは終了の証拠にしない。`WaitForSingleObject` で消滅を確認する。
後始末そのものが失敗した場合は、元の例外を投げたまま `add_note` に PID と失敗理由を
付ける。元の例外を後始末の失敗で置き換えない。

「Job Object が機能している前提で測定を続行する」経路はない。

**標準入出力の契約**

以前は `subprocess.Popen(stdout=DEVNULL, stderr=DEVNULL)` を使っていた。新しい実装は
`CreateProcessW` を直接呼ぶため、同じ契約を明示的に作る。

- `NUL` に対する継承可能なハンドルを 3 本開き、`STARTF_USESTDHANDLES` で
  `hStdInput` / `hStdOutput` / `hStdError` に設定する
- `bInheritHandles=True` だが、`STARTUPINFOEXW` の
  `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` にこの 3 本だけを列挙する。プロセスが持つ
  他の継承可能ハンドル（ログのパイプ、ソケット等）は子に渡らない
- 子の出力が親のコンソールやログへ漏れないこと、子が親の stdout パイプへ書けないことを
  テストで確認する（`stdio_probe.py`）

この方式は Microsoft の「Create processes」にある推奨（継承が必要な場合は
`PROC_THREAD_ATTRIBUTE_HANDLE_LIST` で必要なハンドルだけを列挙する）に沿う。
また同資料は、`CreateProcessW` が返すプロセス／スレッドハンドルは
「full access rights」で作られると明記している。したがって `TerminateProcess` のために
別途 `OpenProcess` する必要はない。

### 2-3. Job Object 単独の検証

`test_job_object.py`（61 ケース）で確認した。`taskkill` は使用していない。

| 確認項目 | 結果 |
|---|---|
| 正常終了時に終了コードが返る | 7 をそのまま返す |
| ジョブが生成・割り当てされる | `jobs_created=1`, `jobs_assigned=1` |
| 正常経路で 6 本のハンドルが閉じる | `handles_closed=6`, `close_failures=[]` |
| `taskkill` を使っていない | `kill_fallbacks = 0` |
| タイムアウトが `TimeoutError` になる | なる |
| タイムアウトが制限時間付近で発火 | 3.0 秒（設定 3 秒） |
| 終了が Job Object 経由 | `job_terminations=1`, `kill_fallbacks=0` |
| タイムアウト経路でも 6 本閉じる | `handles_closed=6` |
| runner PID から子孫を特定できる | `on_spawned` の PID を起点に `ParentProcessId` を走査 |
| 子孫プロセスの残留 | 0 件（最大 10 秒、0.25 秒間隔で再確認） |
| runner 自身の残留 | 0 件 |
| `CreateJobObjectW` / `SetInformationJobObject` 失敗 | `JobError`。子は起動しない |
| `AssignProcessToJobObject` 失敗 | `JobError`。作成済みの子を終了し、`children_terminated=1` |
| `ResumeThread` 失敗 | `JobError`。作成済みの子を終了し、`children_terminated=1` |
| `TerminateJobObject` 失敗（タイムアウト中） | `JobError`。直接の子を終了し、Job を閉じて残りも終了。子孫 0 件 |
| thread / process / job の Close 失敗 | `close_failures` に記録。`handles_closed` は 5 のまま |
| 二重 Close | 2 回目は `True` を返し、カウンタは増えない |
| 呼び出し側所有の Job（`owns_job=False`） | 使用するが閉じない。呼び出し側で閉じられる |
| 実行前に所属していること | `IsProcessInJob` が 1 |
| `on_spawned` が例外を投げても子を終了 | `KeyboardInterrupt` を含め `children_terminated=1` |
| `WAIT_FAILED` を `WAIT_TIMEOUT` と区別 | `JobError`。`wait_failures` に記録 |
| `GetExitCodeProcess` 失敗を成功扱いしない | `children_terminated` を増やさず `JobError` |
| 外部 Job を終了しない | `external_job_untouched=1`、Job は開いたまま |
| 子孫一覧の null / 空 / 破損 / PowerShell 失敗 | すべて `JobError`（「子孫なし」にしない） |
| PID 再利用・循環・root 自己参照 | 作成時刻で除外、循環は 1 回だけ、root は返さない |
| 子の stdout / stderr / stdin | 3 本とも NUL。親のパイプへ漏れない |
| 無関係な継承可能ハンドル | 対照では継承、HANDLE_LIST 経由では `FAILED:6` |

子孫の判定は、**runner の PID から `ParentProcessId` をたどる**方式にした。
システム全体の `PING.EXE` を差分で数える方式は、無関係な `ping` を巻き込むため採用しない。
`TerminateJobObject` は非同期なので、スナップショット 1 回では終了途中のプロセスを見る。
テストは消えるまで再確認する。プロセス一覧の取得に失敗した場合は「子孫なし」ではなく
`JobError` にする（誤って PASS にしない）。

中間プロセスが終了した場合に備え、呼び出し側は観測済みメンバーの `known`
（PID → 作成時刻）を次の呼び出しへ渡す。子の作成時刻が親より前なら PID 再利用として
除外する。この方式でも、生存中に一度も観測できなかった中間プロセスはたどれない。
その限界は `find_descendants` の docstring に明記し、本番の終了保証は Job の
`ActiveProcesses` が 0 になること（`wait_empty`）で確認する。

`kill_fallbacks` は `taskkill` を呼んだ回数のカウンタである。0 であることは、
タイムアウト時の終了が Job Object だけで完結したことの証拠になる。

---

## 3. CSV の数値精度と 0 の扱い

### 3-1. 修正前の問題

- すべての数値を `%.1f` で書いていた。0.1 ms 未満の正の値が `0.0` になり、
  `validate_csv` が「欠測」として拒否する経路があった
- `S2_cpu` / `init_cpu` は 0 を許していなかったが、CPU 時間は 0 になり得る
- 何が「真の 0」で何が「丸めによる 0」かが定義されていなかった

### 3-2. 仕様

| 列 | 0 を許すか | 理由 |
|---|---|---|
| `S2_close` | 許す | デバイスが既に閉じており、区間が隣接する 2 回の QPC 読み取りになる。キャンペーン 2 の 80 行すべてが 0.00 |
| `S2_channel` | 許す | チャネル選択が既に妥当で、区間が空になる。同じく 80 行すべて 0.00 |
| `S2_cpu` / `init_cpu` | 許す | スレッド CPU 時間。ほぼ仕事をしない区間では 0.00 になる |
| `nsl` / `ls` | 許す | その条件が持たない fixture のサイズ。ファイルが無いので 0 |
| 上記以外の数値列 | **許さない** | 0 はマークが区間を挟んでいないことを意味する |

一律に 0 を許す実装にはしていない。列ごとに上記の表で決めている。

### 3-3. 精度

第 3 回までは「0.05 ms 未満は `%.3f`」としていた。しかし `0.0001` は `"0.000"` に
なり、正の値が CSV 上で 0 に潰れる。`validate_csv` はこれを欠測として拒否するため、
測定自体は成功しているのに行が落ちる。桁数を 3 に固定したのが誤りだった。

そこで、**有限の正値は CSV 上でも必ず正**という不変条件に変えた。

| 値 | 書式 | 出力 |
|---|---|---|
| 0.0 | 固定 | `0.0` |
| 0.0 < v < 0.05 | 3 / 6 / 9 / 12 桁のうち、往復して正になる最小の桁数 | `0.000100` |
| v >= 0.05 | `%.1f`（キャンペーン 1・2 と同じ） | `0.1` |

境界値の実測:

| 入力 | 出力 | 往復値 |
|---|---|---|
| `0.0` | `0.0` | `0.0` |
| `0.0001` | `0.000100` | `0.0001` |
| `0.0004` | `0.000400` | `0.0004` |
| `0.0005` | `0.001` | `0.001` |
| `0.001` | `0.001` | `0.001` |
| `0.0499` | `0.050` | `0.05` |
| `0.05` | `0.1` | `0.1` |
| `0.1` | `0.1` | `0.1` |

12 桁でも正にならない値は `repr(float(value))` にフォールバックする（Python の
`repr` は最短の往復可能表現を返す）。`NaN`・`Inf`・負値は書き込み前に
`SettingsError` で拒否する。0.05 ms 以上の値はキャンペーン 1・2 と同じ 1 桁なので、
列の意味は変わらない。

この不変条件は `test_campaign3.py` の 12 ケースで確認する。
`2afb575d` の実装では 6 件が失敗する（§4-4）。

### 3-4. 80 行の正常系完成 CSV（指摘 3-3）

`test_success_path.py`（20 ケース）で確認した。実際の 80 回測定は行っていない。
測定の代わりに全マークを持つトレースを生成し、**本番と同じ書き出し・検証・判定**を通した。

| 確認項目 | 結果 |
|---|---|
| 行数 | 80 |
| 条件の分布 | E0/E1/E2/E3 が各 20 |
| 測定順 | `ROW_ORDER` の均衡ラテン方格と一致 |
| 全数値列の再読み取り | 80 行 × 全列が数値として読める |
| 0.1 ms の区間 | `0.1` のまま保存 |
| 0.1 ms 未満 | `0.012` のように正の値として保存（桁数は値に応じる） |
| 真の 0 | `0.0` のまま |
| `S2_close` / `S2_channel` | 全行 0.0 |
| `S2_cpu` | 全行 0.0（許容） |
| `validate_csv` | 受理（80 行） |
| `judge_campaign3.py` | 判定を出力（rc=2、drift による UNDECIDED） |
| 来歴 4 項目 | すべて PASS |
| 不正な変種 | 1 行不足・S2=0・非数値・空の `exe_sha` をすべて拒否 |

---

## 4. テストの偽陽性の修正

### 4-1. 問題

`test_campaign3.py` の次の箇所が、直前の別実行の `out` / `err` を参照していた。

```python
expect_stop("output parent is a file", ...)
record("no traceback on an unusable output path",
       "Traceback" not in (out + err), "")   # ← 別の実行の出力
```

対象コマンドの stderr を見ていないため、その実行が traceback を出しても検出できなかった。

### 4-2. 修正

`expect_stop()` が自分で実行した出力を検査するようにした。`no_traceback=True` が
既定で、`Traceback` が含まれればその場で FAIL にする。呼び出し側で `out` / `err` を
使い回す構造は残していない。

### 4-3. 修正前の実装でテストが失敗することの確認

`0eb5eab9` の実装に新しいテストを当てて、検出できることを確認した。

| テスト | 旧実装での結果 | 検出した欠陥 |
|---|---|---|
| `test_csv_and_judge.py` | 13 件失敗 | fixture 列の任意扱い、来歴の穴 |
| `test_verify_provenance.py` | 7 件失敗 | 余剰列・欠損列の未検出、設定型の未検証 |
| `test_process_failures.py` | 2 件失敗 | 既存 `.incomplete` の破壊 |
| `test_success_path.py` | 実行不能 | `_write_row` が存在しない |
| `test_abnormal_exit.py` | 実行不能 | 同上 |
| `test_campaign3.py` | 通過 | **偽陽性のため検出できなかった**（§4-1） |

最後の行が重要である。`test_campaign3.py` は旧実装でも通ってしまった。
これがまさに指摘された偽陽性で、修正後に初めて意味を持つテストになった。

### 4-4. 第 4 回で追加したテストを旧実装に当てた結果

第 4 回の修正（`2b94b35d`）を、直前の実装（`2afb575d`）に当てて確認した。

| テスト | 旧実装での結果 | 検出した欠陥 |
|---|---|---|
| `test_campaign3.py` | 6 件失敗 | `0.0001` / `0.0004` が `0.000` になる。NaN・Inf・負値を拒否しない |
| `test_process_failures.py` | 4 件失敗 | CPU の `-1` を正常値として CSV に書く（`init_cpu=0.000`）。逆転した CPU を `S2_cpu=-0.0` として通す。trace 削除失敗が traceback になる |

`test_process_failures.py` の 2 件は、旧実装が **rc=0 で CSV を完成させた**ことを
確認している。CPU が読めなかったのか、本当に 0 だったのかを、CSV から区別できない。
これは「異常を検出できなかった」ではなく「異常を正常値として記録した」という、
より重い欠陥である。

Job Object については、旧 `spawn_in_job` の `except` に子を終了する処理がなく、
`CloseHandle` の戻り値も見ていなかった（`2afb575d` のソースで確認）。
`on_spawned` を持たないため新しいテストをそのまま実行できないが、欠陥の存在は
ソース上で明らかである。今回のテストは、割り当て・Resume 失敗のたびに
`children_terminated=1` と子の消滅を確認する。

---

## 5. fixture 3 列の必須化

### 5-1. 問題

`check_row_fixtures()` は `if column in r:` の形で、列が存在するときだけ検査していた。
`ls_sha` を落とした CSV は、その検査を丸ごと省略して判定を通過できた。

### 5-2. 修正

| 条件 | 結果 |
|---|---|
| `ds_sha` / `ls_sha` / `nsl_sha` のいずれかが無い | FAIL（列が無いので検証できない） |
| `fixtures_sha` に 3 ファイルが揃っていない | FAIL（定義が不完全） |
| 行の値が期待する SHA と違う | FAIL |
| 持ってはいけない条件で値が入っている | FAIL |

`--expect-fixtures` が無い場合も、CSV 自身の `fixtures_sha` を宣言として使って
同じ検査を行う。列を落として検査を回避する経路はない。

---

## 6. `.tmp` / `.incomplete` の保全

### 6-1. 修正前の問題

- `SettingsError` だけを捕捉していた。`OSError` や `KeyboardInterrupt` では
  `.tmp` が残った
- 既存の `.incomplete` を `os.remove()` してから置き換えていた。過去の失敗記録が消えた

### 6-2. 修正

| 異常 | 扱い |
|---|---|
| `SettingsError` | 測定行を `.incomplete` に退避 |
| `OSError`（書き込み失敗など） | 同上 |
| `KeyboardInterrupt` | 同上 |
| CSV 検証失敗 | 同上 |
| 確定（`os.replace`）失敗 | 同上 |
| 退避自体の失敗 | `WARNING` を出し、`.tmp` の場所を明示。元の例外はそのまま伝播 |

既存の `.incomplete` は削除しない。新しい記録は
`<out>.incomplete.<YYYYMMDD-HHMMSS>` のような別名で保存する。既存の `.tmp` も
`<out>.tmp.previous` として残す。

握りつぶしはしていない。元の例外は再送出し、終了理由が変わらないようにしている。

### 6-3. 実測

| 確認項目 | 結果 |
|---|---|
| 2 回目の測定でタイムアウトした場合 | 1 行目の実測値が `.incomplete` に残る |
| 書き込みが 2 行目で失敗した場合 | 1 行目が `.incomplete` に残る |
| 2 回続けて失敗した場合 | `.incomplete` が 2 つ残り、1 つ目の内容が変わらない |
| `.tmp` の残留 | どの経路でもなし |
| 完成 CSV | どの経路でも作られない |

---

## 7. `--judge-only` の入力検証

### 7-1. 問題

`--judge-only` は `verify_inputs()` を通らない。実行ファイルが無いと `sha16()` で
`FileNotFoundError` になり、traceback が出ていた。

### 7-2. 修正

`judge_inputs()` を新設し、判定の開始前に次を確認する。

- 測定バイナリ
- 判定対象の CSV
- 比較対象の CSV
- 判定スクリプト
- fixtures ディレクトリと 3 ファイルのハッシュ

不足は `SettingsError` にして `STOP:` を出し、終了コード 2 で終わる。

### 7-3. 実測

| ケース | 結果 |
|---|---|
| 判定対象の CSV が無い | rc=2、`input not found` |
| 測定バイナリが無い | rc=2、`input not found` |
| 比較対象が無い | rc=2、`input not found` |
| fixture のハッシュが変わった | rc=2、`no longer matches` |
| 正常な CSV | rc=2（drift による UNDECIDED。判定は実行された） |
| traceback | どのケースでも出ない |

---

## 8. `verify_provenance.py` の行構造検証

### 8-1. 問題

`csv.DictReader` は余剰列を `None` キーに、欠損列を `None` 値にする。
以前のコードはこれを受け入れていたため、列数が合わない CSV が来歴検証を通過した。

### 8-2. 修正

`csv.reader` で生の行を読み、全行のフィールド数がヘッダと一致することを先に確認する。
その後に `DictReader` を使い、`None` キーや `None` 値を拒否する。

| 入力 | 結果 |
|---|---|
| 余剰列のある行 | rc=3、`row N has 28 fields, header has 27` |
| 欠損列のある行 | rc=3、`row N has 26 fields, header has 27` |
| 空のヘッダ名 | rc=3 |

### 8-3. settings の型検証

| 項目 | 拒否する内容 |
|---|---|
| `fixtures` | dict でない、空、値が 16 文字でない |
| `exe` | 文字列でない、空 |
| `rounds` | 整数でない、bool、0 以下 |

`rounds: true` は拒否する（`bool` は `int` のサブクラスなので明示的に弾く）。

---

## 9. テスト

### 9-1. 総数

| ファイル | ケース | 対象 |
|---|---:|---|
| `test_campaign3.py` | 63 | 設定・48 時間規則・入力・出力・CLI・trace 解析・fixture 集合・QPC・公開 |
| `test_csv_and_judge.py` | 46 | CSV 検証 28 + 判定 18 |
| `test_verify_provenance.py` | 36 | 必須列・来歴・値・行構造・設定型・fixture 実ファイル |
| `test_process_failures.py` | 31 | プロセス異常・CPU 異常・部分データ保持・生成確認 |
| `test_job_object.py` | 61 | Job Object・失敗時の終了・WAIT_FAILED・Close 状態・子孫検出・stdio |
| `test_success_path.py` | 28 | 80 行完成 CSV・judge PASS・`do_run` 実経路 |
| `test_abnormal_exit.py` | 23 | 異常終了・`--judge-only`・想定外例外・stale tmp |
| **合計** | **288** | |

| 項目 | 数 |
|---|---:|
| 成功 | 288 |
| 失敗 | 0 |
| スキップ | 0 |

実行コマンド: `python <suite>.py`（`doc/work113/20261202-0053_キャンペ3/` で実行）
実行日時: 2026-12-02
ログ: `doc/work113/20261202-0053_キャンペ3/test-logs/` に各スイートの全出力を保存
各ログの先頭に実行コマンド・cwd・開始時刻・経過・終了コードを記録し、
`test-logs/summary.json` に 7 スイート分を集約した。

`test-logs/` は **コミットされていない**。`environment.json` の
`git.test_logs_committed` は `false` で、`generated_artifacts` に
`?? …/test-logs/` を記録した。本報告が証拠として採用するのは、ログの内容・件数・
SHA-256 であり、「コミット済みの証拠」であることではない。第三者による再実行結果でも
ない。

前回の 215 件に対する分類別の内訳は、今回の 288 件には適用しない。スイート別の
件数を正本とする。追加分は Job Object 25、campaign3 13、CSV 10、verify 9、
success 8、abnormal 7、process 1 の合計 73 件である。

## 10. 環境と成果物

### 10-1. Git

| 項目 | 値 |
|---|---|
| 作業開始時 HEAD | `a181fffa255c` |
| 本修正（コード）のコミット | `0942abbc4912` |
| 環境記録の基準 HEAD | `9eb79c5452a4`（コードを含む） |
| ブランチ | `impl/p0-20261129` |
| 作業ツリー | 追跡ファイルは clean。`test-logs/` は未コミット（§9） |
| 本作業の変更 | `doc/work113/20261202-0053_キャンペ3/` のみ |
| GitHub への push | **本作業のコミットは未 push** |

上流は `gh/impl/p0-20261129`（`https://github.com/lonewolf-jp/ConvoPeq.git`）で、
その HEAD は `27f838cf` のまま。本報告のドキュメントコミットを含め、本作業の
18 コミットはローカルにのみ存在し、remote 側には反映されていない。
push していないため、本作業に対応する remote 側の commit SHA は存在しない。

`campaign_files_dirty` が空でも、`test-logs/` がコミット済みという意味ではない。
`environment.json` の `git.test_logs_committed` は `false`、`generated_artifacts` は
`?? …/test-logs/` を記録している。

### 10-1a. コミット一覧

| コミット | 内容 | テスト数 |
|---|---|---:|
| `66a49448` | Phase A 初版 | 62 |
| `c6d66044` | 計測用ビルド・予備測定 | 66 |
| `11fc72a0` | 48 時間規則の内部検証 | 70 |
| `5f7e75e7` | 報告の修正 | 70 |
| `0eb5eab9` | 2 回目のレビュー対応 | 112 |
| `53f46d0d` | 環境記録の再生成 | 112 |
| `2afb575d` | 3 回目のレビュー対応（Job Object・CSV 精度・異常経路） | 178 |
| `2b94b35d` | 4 回目のレビュー対応（失敗時終了・CSV 書式・D-02・stdio） | 215 |
| `a181fffa` | 4 回目の報告・環境記録 | 215 |
| `0942abbc` | **本修正**（追加監査 B-01〜B-13） | **288** |
| `9eb79c54` | B-01〜B-13 の報告・環境記録 | 288 |
| 本更新 | 288 ケースのログ再生成と環境記録の更新 | 288 |

`66a49448` の時点ではタイムアウトとトレース未生成のテストは存在しない。
それらは `c6d66044` で追加した。

`environment.json` の `git.commit` は `9eb79c54` である。これは
**計測対象のコードを含む HEAD** を指す。計測対象のコードそのものは `0942abbc` で
作られ、`9eb79c54` はその上に報告と環境記録を載せたコミットである。したがって

- 計測対象コードの基準: `0942abbc`
- そのコードを含む環境記録: `9eb79c54` を記録した `environment.json`
- ログ再生成後の `environment.json` の更新: 最後のドキュメントコミット

という 3 層になる。

という 3 層になる。`environment.json` に自分自身のハッシュを書かない理由も
同じで、書くと内容が自分のハッシュに依存して循環する。

### 10-2. 計測対象

| 項目 | 値 |
|---|---|
| バイナリ | `%TEMP%\c3-build\ConvoPeq_artefacts\Release\ConvoPeq.exe` |
| サイズ | 48,206,336 B |
| SHA-256 先頭 16 | `fd908309ca5928b1` |
| コンパイラ | MSVC 19.52.37029.0（`cl`）、`/O2 /Ob2 /DNDEBUG` |

第 4 回で `instrument_c3.py` から RT callback（`processBlock`）のマークを外したため、
計測用バイナリを再ビルドした。旧 `574b1f46694d4a4d`（48,205,824 B）は破棄し、
公式 80 回は `fd908309ca5928b1`（48,206,336 B）を使う。再ビルド後に E2 を 1 回
実行し、必須 24 マークがすべて揃い、`cb first` が存在しないことを確認した。

| fixture | サイズ | SHA-256 先頭 16 | キャンペーン 1・2 との一致 |
|---|---:|---|---|
| `device_settings.xml` | 11,712 | `a101915f8ae34a1b` | 一致 |
| `learned_state.xml` | 850 | `af93fe777ff9ef59` | 一致 |
| `noise_shaper_learn.xml` | 278,394 | `556068237729cb42` | 一致 |

### 10-3. 成果物の SHA-256（実ファイルから再計算）

| ファイル | サイズ | SHA-256 |
|---|---:|---|
| `campaign3.py` | 44,757 | `48d67140e24c16fa496d68646c69f05938180353502bdbc6f37a7c0ccf83d0ec` |
| `win_job.py` | 36,992 | `c7093eb8b070e2866f8ea4c45872575f4bd714abc53d9bfb603f3541dbb32161` |
| `judge_campaign3.py` | 15,793 | `98a652e35722a5789a22a580961268c5fce488f83c7c509fa8239ca9604979cc` |
| `verify_provenance.py` | 12,371 | `cd216f0bc6744dc2026a93800e9819fc0b2ffdb2267587c8ec16285e063ce439` |
| `instrument_c3.py` | 10,857 | `310f4519c395b7f38a2e575f29543c89e99d1e0d7ffbfbb5138e41e5d7706665` |
| `build_instrumented.bat` | 955 | `ca209cd282ebffbb9c6ca3809383c795beadc9dc7c0d703100533d3d0025ea44` |
| `settings.json` | 1,062 | `02078ff6c59594af8be1792fd312df0e1501383169ef8747ca26f6e95f5c56e6` |
| `record_environment.py` | 7,485 | `a43af6188a41df3ea93c6282036898a6a8fd8e164afa3f5a13e24e827989cf16` |
| `test_campaign3.py` | 15,740 | `292dc91ff6bba64644e6b727feef6c071d786d78123a12aad6dcef95f74aaa77` |
| `test_csv_and_judge.py` | 16,328 | `38a4e455984fcd812395a0b99e5d67b43c1a2bf8f666e9f8eb39d4eb4ffa384e` |
| `test_verify_provenance.py` | 12,473 | `ece7771f60e221cfa7ae2f70cb079da655908c03b09cc8cd52f98da0d5c0c9ff` |
| `test_process_failures.py` | 15,997 | `928f5b6f9cd5069d85f0c800ff15e31c0ebc56eb47335511d6f6370a4970213b` |
| `test_job_object.py` | 25,817 | `815f11dfa315f4b0eeb79e16239f6001b2057c68933bf1dd435e7fd69490538f` |
| `test_success_path.py` | 15,399 | `c5aa347b4b202e20135ece23ec56454688e1f10f5f6a4e0a0b37968f92064f7c` |
| `test_abnormal_exit.py` | 13,208 | `663fd57e304cdb682146d12b9401d1028cb589bb9b66594b7eafe865215d8b39` |
| `environment.json` | 5,963 | `26139398afebe3d691e99f19c65d27ccebb3a37d6019d683d2da613b177e7182` |
| `phase-a-state-before-r3.json` | 10,581 | `eef8c2565524e995594b80f5f8da9ce47c534925a78936e16d2eac702b6c113f` |
| `phase-a-state-before-r5.json` | 10,905 | `c3c85dce51c5cd0f636b163adfd4817d9e034319c9732af306ab371702ab58ad` |
| `additional-audit-response.md` | 12,562 | `4b82b3de858cd29014fd0e40aacdcb0d29f4790e2febd598cd81acd4b1d30c3f` |

`environment.json` 自身のハッシュは上表にだけ記録する。ファイル内に自分自身の
ハッシュを書くと循環するため、`environment.json` は `scripts{}` から除外し、
その旨を `self_hashing` に明記している。

### 10-4. レポートと実ファイルの一致確認

上表の値は、報告書を書いた後に `sha256sum` 相当で再計算し、実ファイルと照合した。
`environment.json` の `scripts{}` にある 8 ファイルと `tests{}` にある 7 ファイルの
ハッシュも、上表と一致する。`expectations_passed` は
`["exe_sha", "fixtures_sha", "run_id", "rows"]` の 4 項目で、`do_judge` が実際に
渡す `--expect-*` と一致する。

`environment.json` の `test_logs{}` には `test-logs/` の 8 ファイルの SHA-256 と
サイズを記録した。`git.test_logs_committed` は `false` である。

---

## 11. 測定条件と判定基準（未変更）

| 項目 | 値 | 変更 |
|---|---|---|
| 条件 | E0 / E1 / E2 / E3 | なし |
| 回数 | 各 20 回（80 測定） | なし |
| 測定順 | `campaign.py` と同じ `ROW_ORDER` | なし |
| `exit_ms` | 1000 | なし |
| `reference_csv` | `campaign236_c2.csv` | なし |
| S2 E2 median | 600 ms 以下 | なし |
| IQR / median | 30% 以下 | なし |
| キャンペーン間 median 差 | 10% 以下 | なし |
| S4 E2 median | 300 ms 以下 | なし |
| S4 増分 | 150 ms 以下 | なし |
| ドリフト規則 | C-24 | なし |
| 48 時間以上の独立再測定 | 必須 | なし |

共通オフセット約 29 ms は原因未解明のまま注記を維持する。**補正・差し引きは
行わない。** E2−E0 は独立して評価する。S4 の約 19.2 ms も未解決事項として残す。

---

## 12. 既存の設計を維持していること

今回の修正で、次の性質は弱めていない。

| 性質 | 状態 |
|---|---|
| 判定スクリプトが `judge_campaign3.py` に固定 | 維持。設定から指定できない |
| `run_id` / `exe_sha` / `fixtures_sha` の必須検証 | 維持。むしろ強化（fixture 3 列も必須） |
| 各行の fixture SHA 照合 | 維持 |
| 期待値オプションを常に渡す | 維持（`--expect-exe` 等 4 つ） |
| 測定データと判定結果の来歴追跡 | 維持 |

---

## 13. 未解決事項

1. **Phase B（実測）。** 追加監査 B-01〜B-13 は修正したが、B-14 以降が未確認のため
   Phase A は未承認。Phase B は開始しない。
2. **S2 の +29 ms 共通オフセットの原因。** 未分離。増分には影響しない。
   マーク無しビルドでは S2 を測れないため、対照実験は成立しない。
3. **S4 の +19 ms。** 共通オフセットでは説明できない。原因不明。
4. **GitHub への push。** 未実施。ローカルのみ。
5. **旧実装での回帰確認の範囲。** `test_campaign3.py` は旧実装でも通過した（偽陽性）。
   修正後は対象実行の出力を検査する。今回の追加分は、旧実装で trace の CPU 列欠損・
   必須 fixture 欠落・Close 失敗の再 close・空ヘッダ・改ざん fixture を受理することを
   実測した（`additional-audit-response.md` §5）。
6. **予備測定と計測用バイナリ。** 第 4 回で RT callback のマークを外して再ビルドした。
   旧バイナリ（`574b1f46`）で取った予備測定値は公式記録に使わない。公式 80 回は
   `fd908309` で取る。
7. **CPU 列の意味。** `S2_cpu` / `init_cpu` は `GetThreadTimes` のスレッド単位値である。
   マーク間でスレッドが変わると負になり得るため、負は測定失敗として停止する。
   現在のマークはすべて Non-RT 経路にあり、RT callback からは呼ばれない。
8. **B-14 以降。** 監査レポート全文が未提供。B-14 の全文と B-15 以降の有無を確認できて
   いない。解消済みとして扱わない。
9. **`test-logs/` の扱い。** 288 ケースのログは未コミットである。証拠として採用するのは
   ログの内容・件数・SHA-256 であり、コミット済みであることや第三者の再実行ではない。
10. **第三者の再実行。** 今回の 288 件は作者環境での実行である。独立再実行は未実施。
11. **外部 Job の子孫。** `owns_job=False` では root だけを終了し、外部 Job の子孫は
    所有者に委ねる。これは契約であり、呼び出し側が Job を閉じる責任を負う。

---

## 14. 前回（第 4 回）レビューの指摘への対応（履歴）

| # | 指摘 | 対応 | 根拠 |
|---:|---|---|---|
| 1 | 状態保存と既存ログの保全 | 開始時 HEAD・branch・ahead・全 SHA-256 を記録。旧ログ 7 本を退避 | §1、`phase-a-state-before-r3.json` |
| 2 | 割り当て・Resume 失敗時の子の終了保証 | `_ensure_exit` を追加。`TerminateProcess` → `Wait` → `GetExitCodeProcess` → `CloseHandle`。元の例外に後始末失敗を注記 | §2-2、`test_job_object.py` の 6 ケース |
| 3 | CSV 極小正数のゼロ丸め | 正値が往復して正になる桁数を選ぶ。NaN・Inf・負値を拒否 | §3-3、`test_campaign3.py` の 12 ケース |
| 4 | `CloseHandle` の戻り値検査 | 成功時だけカウンタを増やす。失敗は API・ハンドル・エラーを記録。二重 Close を防止 | §2-2、`test_job_object.py` の 6 ケース |
| 5 | CPU 計測と D-02 の整合 | `processBlock` のマークを削除。`GetThreadTimes` 失敗を `-1` にし、負を測定失敗として停止 | §2-2、§13-7、`test_process_failures.py` の 3 ケース |
| 6 | PID 起点の子孫検証 | `on_spawned` の PID から `ParentProcessId` を走査。非同期待ちを再確認。一覧取得失敗は `JobError` | §2-3、`test_job_object.py` |
| 7 | trace 削除の例外処理 | `OSError` を cond / round / pos 付きの `MeasurementError` に変換 | §9、`test_process_failures.py` の 2 ケース |
| 8 | `expectations_passed` に `rows` | 4 項目を定数化し、`do_judge` が渡す値と一致させた | `record_environment.py`、`environment.json` |
| 9 | 標準入出力の契約 | NUL 3 本を `STARTF_USESTDHANDLES` で渡し、`HANDLE_LIST` で限定。漏れないことを実測 | §2-2、`test_job_object.py` の 2 ケース |
| 10 | 全テスト再実行と報告更新 | 215 ケースを再実行し、ログ・SHA-256・Git 状態・自己評価を更新 | §9、§10、§15 |

---

## 15. Phase A の自己評価

| 観点 | 評価 | 理由 |
|---|---|---|
| 指摘への網羅性 | 13 / 13 | B-01〜B-13 をコードとテストで対応。B-14 以降は未提供として分離 |
| 異常経路の実証 | 十分 | 失敗注入・旧実装・強制失敗で、子の終了・Close 状態・WAIT_FAILED・stdio を実測 |
| 測定条件の不変性 | 維持 | 80 回・閾値・48 時間・比較対象・`exit_ms` を変更していない |
| 未解決事項の分離 | 十分 | B-14 以降、+29 ms、S4 +19 ms、外部 Job の契約を §13 に残した |
| 残るリスク | 中 | B-14 以降が不明。Phase B の実測値は未取得。第三者再実行も未実施 |

---

## 16. 追加監査 B-01〜B-13 の対応

詳細は `additional-audit-response.md` に記録した。要点だけを再掲する。

| ID | 修正 | 主なテスト |
|---|---|---|
| B-01 | CreateProcess 成功後の全例外で子を終了。`KeyboardInterrupt` も対象 | `on_spawned` 例外、`KeyboardInterrupt` |
| B-02 | Job の所有権契約。自分の Job は tree 終了、外部 Job は root のみ | 外部 Job、Terminate 失敗、WAIT_FAILED |
| B-03 | trace は 3 列必須。CPU 欠損・不正・重複タグを拒否 | 6 ケース |
| B-04 | 空ヘッダ・重複ヘッダを拒否 | 3 ケース |
| B-05 | 曖昧な rc 判定を廃止。VERDICT と対象ゲート行を検証。`do_run` 実経路、stdio、HANDLE_LIST を実測 | 全 288 ケース |
| B-06 | 作成時刻で PID 再利用を判定。null/空/破損/rc≠0 を `JobError` | 7 ケース |
| B-07 | Close 状態を `open`/`closed`/`failed` で管理。失敗後の再 close を成功扱いにしない | 2 ケース |
| B-08 | WAIT_FAILED を分離。GetExitCode 失敗・Close 失敗を成功扱いにしない | 5 ケース |
| B-09 | `time.monotonic()`。`wall_s` の範囲検査 | `do_run` 実経路 |
| B-10 | 必須 fixture 集合を定義し、欠落・未知を拒否 | 2 ケース |
| B-11 | `--check`/`--dry-run` を読み取り専用に。dry-run は hash より先に検証 | 3 ケース |
| B-12 | `BaseException` cleanup、stale tmp、上書き拒否、QPC 検査、csv モジュール、厳密な round/pos、行間 provenance、per-row fixture | 複数 |
| B-13 | settings の型、fixtures_dir の実ファイル、per-row fixture、完全一致の重複判定 | 9 ケース |

## 17. B-14 以降

監査レポート全文がこの作業環境に存在しないため、B-14 の全文と B-15 以降を確認できて
いない。B-14 以降を解消済みとして扱わない。全文の提供を受けた後に、
`additional-audit-response.md` の同じ表へ追記する。

---

## 参照

- Issue #252（キャンペーン 3 の要求）
- Issue #305（初回監査で見つけた欠陥）
- `doc/work113/20261122-1944_236ゲート改定/report.md`（キャンペーン 1・2）
- `doc/work113/20261201-2150_最終確認/report.md`（Phase 1 測定）
- `doc/work113/20261202-0053_キャンペ3/test-logs/`（テスト全出力）
- `doc/work113/20261202-0053_キャンペ3/phase-a-state-before-r3.json`（第 4 回開始時の状態）
- `doc/work113/20261202-0053_キャンペ3/phase-a-state-before-r5.json`（追加監査開始時の状態）
- `doc/work113/20261202-0053_キャンペ3/additional-audit-response.md`（B-01〜B-13 の詳細）
- `doc/residual-20261101/D02-MEASUREMENT-DESIGN-20261101.md`（D-02: RT callback 内 API の不採用）
- Microsoft Learn, Create processes（2026-12-02 参照）:
  <https://learn.microsoft.com/windows/win32/procthread/creating-processes>
