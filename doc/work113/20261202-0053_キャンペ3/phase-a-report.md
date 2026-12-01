# Issue #252 キャンペーン 3 — Phase A 再確定報告（Job Object 修正版）

作業日時: 2026-12-02 / 作業名称: キャンペ3
作業環境: `C:\VSC_Project\integ\ConvoPeq`（ブランチ `impl/p0-20261129`）

**Phase B（実測）は開始していない。** 本報告は独立監査で指摘された不備の修正と、
その再検証の結果である。

---

## 0. 結論

| 項目 | 結果 |
|---|---|
| Job Object の API 宣言・権限・戻り値検査 | 修正。割り当て失敗を実測で再現し、修正で解消 |
| 子プロセス起動前の割り当て | `CREATE_SUSPENDED` → 割り当て → `ResumeThread`。所属を実測確認 |
| Job Object 単独での終了 | 実証。`taskkill` 不使用、`kill_fallbacks = 0` |
| CSV の数値精度 | 0.1 ms 未満を 3 桁で保存。0 の扱いを列ごとに仕様化 |
| 80 行の正常系完成 CSV | 生成・検証・判定まで成功 |
| テストの偽陽性 | 修正。対象実行の出力を検査する形に変更 |
| fixture 3 列の必須化 | 修正。列欠落・定義欠落・値不一致をすべて拒否 |
| `.tmp` / `.incomplete` の保全 | 修正。既存記録を壊さず、失敗理由を保持 |
| `--judge-only` の入力検証 | 追加。traceback を出さない |
| `verify_provenance.py` の行構造 | 修正。余剰列・欠損列・None を拒否 |
| テスト総数 | **178 ケース、成功 178、失敗 0** |
| 測定条件・判定基準 | **未変更** |

---

## 1. 修正前の状態（Step 1）

| 項目 | 値 |
|---|---|
| 作業開始時 HEAD | `53f46d0d92a78e868053d1e5a0b6e34952b087e8` |
| ブランチ | `impl/p0-20261129` |
| 既存の `.tmp` / `.incomplete` / CSV / trace | **なし**（保全対象なし） |
| 記録ファイル | `phase-a-state-before.json` |

作業開始時の全ファイル SHA-256 は `phase-a-state-before.json` に保存した。

---

## 2. Job Object の修正

### 2-1. 修正前の問題（実測で確認）

旧実装は `OpenProcess` に `0x0100 | 0x0800`（`PROCESS_SET_QUOTA | PROCESS_SUSPEND_RESUME`）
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
切り詰められる。旧実装は宣言が不足していた。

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

子プロセスが Job Object の外で動く窓は存在しない。旧実装は `Popen` で起動してから
`OpenProcess` で割り当てていたため、その間に子が孫を起動できる競合があった。

**ハンドル寿命**

- ジョブ: `spawn_in_job` の `finally` で `close()`
- プロセス・スレッド: 同じ `finally` で `CloseHandle`
- `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` を設定しているため、ハンドルを閉じた時点でも
  残存メンバーは終了する

**失敗時の扱い**

ジョブの生成・設定・割り当てに失敗したら、子プロセスを起動せずに `JobError` を投げる。
「Job Object が機能している前提で測定を続行する」経路はない。

### 2-3. Job Object 単独の検証

`test_job_object.py`（16 ケース）で確認した。`taskkill` は使用していない。

| 確認項目 | 結果 |
|---|---|
| 正常終了時に終了コードが返る | 7 をそのまま返す |
| ジョブが生成・割り当てされる | `jobs_created=1`, `jobs_assigned=1` |
| ハンドルが閉じられる | `handles_closed >= 2` |
| `taskkill` を使っていない | `kill_fallbacks = 0` |
| タイムアウトが `TimeoutError` になる | なる |
| タイムアウトが制限時間付近で発火 | 3.0 秒（設定 3 秒） |
| 終了が Job Object 経由 | `job_terminations=1`, `kill_fallbacks=0` |
| `ping.exe` の残留 | 0 件 |
| `CreateJobObjectW` 失敗を検出 | `JobError` |
| `SetInformationJobObject` 失敗を検出 | `JobError` |
| `AssignProcessToJobObject` 失敗を検出 | `JobError` |
| `TerminateJobObject` 失敗を検出 | `JobError` |
| 割り当て失敗時に子が実行されない | マーカーファイルが作られない |
| 実行前に所属していること | `IsProcessInJob` が 1 |

最後の 1 件は、`CREATE_SUSPENDED` で作った子をジョブに割り当て、
`IsProcessInJob` で所属を確認してから `ResumeThread` する形で実証した。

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

| 値 | 書式 | 例 |
|---|---|---|
| 0.0 | `%.1f` | `0.0` |
| 0.0 < v < 0.05 | `%.3f` | `0.012` |
| v >= 0.05 | `%.1f` | `16.0` |

0.1 ms 以上の値はキャンペーン 1・2 と同じ 1 桁なので、列の意味は変わらない。
0.1 ms 未満だけ 3 桁にして、丸めで 0 に潰れるのを防ぐ。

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
| 0.1 ms 未満 | `0.012` のように 3 桁で保存 |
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

旧実装（`0eb5eab9`）に新しいテストを当てて、検出できることを確認した。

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
旧実装はこれを受け入れていたため、列数が合わない CSV が来歴検証を通過した。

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
| `test_campaign3.py` | 38 | 設定・48 時間規則・入力・出力・CLI |
| `test_csv_and_judge.py` | 36 | CSV 検証 21 + 判定 15 |
| `test_verify_provenance.py` | 27 | 必須列・来歴・値・行構造・設定型 |
| `test_process_failures.py` | 25 | プロセス異常・部分データ保持 |
| `test_job_object.py` | 16 | Job Object 単独 |
| `test_success_path.py` | 20 | 80 行完成 CSV と判定 |
| `test_abnormal_exit.py` | 16 | 異常終了・`--judge-only` |
| **合計** | **178** | |

| 項目 | 数 |
|---|---:|
| 成功 | 178 |
| 失敗 | 0 |
| スキップ | 0 |

実行コマンド: `python <suite>.py`（`doc/work113/20261202-0053_キャンペ3/` で実行）
実行日時: 2026-12-02
ログ: `doc/work113/20261202-0053_キャンペ3/test-logs/` に各スイートの全出力を保存

### 9-2. 分類ごとの件数

分類は各テストの名前から機械的に付け直し、合計を実テスト数と照合した。

| 分類 | 件数 | 該当スイート |
|---|---:|---|
| 設定の欠落・不正 | 10 | `test_campaign3` |
| 入力ファイル | 14 | `test_campaign3` |
| 出力先 | 6 | `test_campaign3` |
| 48 時間規則 | 4 | `test_campaign3` |
| 正常系（設定・ドライラン） | 2 | `test_campaign3` |
| CLI | 2 | `test_campaign3` |
| CSV の形状 | 7 | `test_csv_and_judge` |
| CSV の値 | 8 | `test_csv_and_judge` |
| CSV の構造 | 4 | `test_csv_and_judge` |
| CSV の来歴 | 4 | `test_csv_and_judge` |
| 判定の正常系 | 3 | `test_csv_and_judge` |
| 判定の来歴 | 8 | `test_csv_and_judge` |
| 判定の fixture 列 | 1 | `test_csv_and_judge` |
| 判定の入力 | 1 | `test_csv_and_judge` |
| 来歴検証の正常系 | 1 | `test_verify_provenance` |
| 来歴の矛盾 | 6 | `test_verify_provenance` |
| 必須列 | 4 | `test_verify_provenance` |
| 値 | 2 | `test_verify_provenance` |
| 構造 | 3 | `test_verify_provenance` |
| 行構造 | 2 | `test_verify_provenance` |
| 設定の型 | 8 | `test_verify_provenance` |
| 入力不能 | 1 | `test_verify_provenance` |
| 非ゼロ終了 | 6 | `test_process_failures` |
| タイムアウト | 6 | `test_process_failures` |
| トレース異常 | 6 | `test_process_failures` |
| 部分データ保持 | 7 | `test_process_failures` |
| Job Object 正常系 | 3 | `test_job_object` |
| Job Object 終了 | 6 | `test_job_object` |
| Job Object API 失敗 | 5 | `test_job_object` |
| 割り当て保証 | 2 | `test_job_object` |
| 完成 CSV の形状 | 4 | `test_success_path` |
| 数値の往復 | 1 | `test_success_path` |
| 精度と 0 の扱い | 6 | `test_success_path` |
| 検証と判定 | 6 | `test_success_path` |
| 不正変種の拒否 | 3 | `test_success_path` |
| judge-only 入力 | 6 | `test_abnormal_exit` |
| 異常終了の保全 | 10 | `test_abnormal_exit` |
| **合計** | **178** | |

スイート別の合計（38 + 36 + 27 + 25 + 16 + 20 + 16 = 178）と一致する。

## 10. 環境と成果物

### 10-1. Git

| 項目 | 値 |
|---|---|
| 作業開始時 HEAD | `53f46d0d92a78e868053d1e5a0b6e34952b087e8` |
| 本修正の最終 HEAD | `2afb575d6050ae39849f4c951f62f22a762e58e9` |
| ブランチ | `impl/p0-20261129` |
| 作業ツリー | 本作業のファイルは clean（他の作業の変更は残る） |
| 本作業の変更 | `doc/work113/20261202-0053_キャンペ3/` のみ |
| GitHub への push | **本作業のコミットは未 push** |

上流は `gh/impl/p0-20261129`（`https://github.com/lonewolf-jp/ConvoPeq.git`）で、
その HEAD は `27f838cf` のまま。本作業の 12 コミットはローカルにのみ存在し、
remote 側には反映されていない。push していないため、本作業に対応する
remote 側の commit SHA は存在しない。

### 10-1a. コミット一覧

| コミット | 内容 | テスト数 |
|---|---|---:|
| `66a49448` | Phase A 初版 | 62 |
| `c6d66044` | 計測用ビルド・予備測定 | 66 |
| `11fc72a0` | 48 時間規則の内部検証 | 70 |
| `5f7e75e7` | 報告の修正 | 70 |
| `0eb5eab9` | 2 回目のレビュー対応 | 112 |
| `53f46d0d` | 環境記録の再生成 | 112 |
| `2afb575d` | **本修正**（Job Object・CSV 精度・異常経路） | **178** |

`66a49448` の時点ではタイムアウトとトレース未生成のテストは存在しない。
それらは `c6d66044` で追加した。

`environment.json` の `git.commit` は `2afb575d` である。これは
**スクリプトの内容を作ったコミット**を指す。環境記録と本報告書はその後に
更新するドキュメントであり、それ自体はコードを変えない。したがって

- コードの基準: `2afb575d`
- そのコードに対する環境記録: 同コミットを記録した `environment.json`
- 報告書と `environment.json` の更新: 最後のドキュメントコミット

という 3 層になる。`environment.json` に自分自身のハッシュを書かない理由も
同じで、書くと内容が自分のハッシュに依存して循環する。

### 10-2. 計測対象

| 項目 | 値 |
|---|---|
| バイナリ | `%TEMP%\c3-build\ConvoPeq_artefacts\Release\ConvoPeq.exe` |
| サイズ | 48,205,824 B |
| SHA-256 先頭 16 | `574b1f46694d4a4d` |
| コンパイラ | MSVC 19.52.37029.0（`cl`）、`/O2 /Ob2 /DNDEBUG` |

| fixture | サイズ | SHA-256 先頭 16 | キャンペーン 1・2 との一致 |
|---|---:|---|---|
| `device_settings.xml` | 11,712 | `a101915f8ae34a1b` | 一致 |
| `learned_state.xml` | 850 | `af93fe777ff9ef59` | 一致 |
| `noise_shaper_learn.xml` | 278,394 | `556068237729cb42` | 一致 |

### 10-3. 成果物の SHA-256（実ファイルから再計算）

| ファイル | サイズ | SHA-256 |
|---|---:|---|
| `campaign3.py` | 32,282 | `00ddccfece98d34e9b14d12e0a22430097b2342a6508a08a821fda257983f9bd` |
| `win_job.py` | 15,044 | `04d9167343aecdfdaf05891d3e43b053e8db1e3062ce55067a6a953a2e1b824d` |
| `judge_campaign3.py` | 15,793 | `98a652e35722a5789a22a580961268c5fce488f83c7c509fa8239ca9604979cc` |
| `verify_provenance.py` | 9,468 | `e42a84e3487edc926c2917e2cacac23b7cde0e274b079bd37996e1117e7d9fab` |
| `instrument_c3.py` | 7,177 | `36c5343efe3e17e6db26b6f868a808dc0a19fc8066ca3458dcede38c6c3584a8` |
| `build_instrumented.bat` | 955 | `ca209cd282ebffbb9c6ca3809383c795beadc9dc7c0d703100533d3d0025ea44` |
| `settings.json` | 1,062 | `02078ff6c59594af8be1792fd312df0e1501383169ef8747ca26f6e95f5c56e6` |
| `record_environment.py` | 6,144 | `eee1312fc93b25b93a2a56d5d31d6646fd049b2b87677dad52f1c362e78b8cfa` |
| `test_campaign3.py` | 10,208 | `3f3871252cd3cc031001111cb719625dfa704184747dc7a71e8260e9097f5d5b` |
| `test_csv_and_judge.py` | 12,245 | `4265cf657bff13af13f1bc6b0b61ffe08ade517b117c0860f261e21c3f318bc0` |
| `test_verify_provenance.py` | 9,263 | `1ff70f9a225fe51da47e2fb5aeb7f9033efc0669f44da81aea4a1439e42b36ba` |
| `test_process_failures.py` | 12,960 | `0b8b830cb67cdbea5df5c9dd4d05672029aa9e2ee18c17459887e4f200a24768` |
| `test_job_object.py` | 7,682 | `0a633c49743f44384efa8b27b5da7fd023767d22f2e2e3a8b0b52f11dffabc2e` |
| `test_success_path.py` | 11,909 | `8b569b2ee9b35bc2a7821187a3c161b4299387ab66f9ee6ba499e0d32b5af65c` |
| `test_abnormal_exit.py` | 10,198 | `2bcb74df7417b678d83a354429f57c95664eb6b586b2ae6f4dd7a576a0c0b7ea` |
| `environment.json` | 4,701 | `f5124e90d0fc1549c7d1bc3bb1c38c62ecfc0ed3507a51a7223648347c942d5e` |

`environment.json` 自身のハッシュは上表にだけ記録する。ファイル内に自分自身の
ハッシュを書くと循環するため、`environment.json` は `scripts{}` から除外し、
その旨を `self_hashing` に明記している。

### 10-4. レポートと実ファイルの一致確認

上表の値は、報告書を書いた後に `sha256sum` 相当で再計算し、実ファイルと照合した。
`environment.json` の `scripts{}` にある 8 ファイルのハッシュも、上表と一致する。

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

1. **Phase B（実測）。** 本報告の独立レビュー待ち。
2. **S2 の +29 ms 共通オフセットの原因。** 未分離。増分には影響しない。
   マーク無しビルドでは S2 を測れないため、対照実験は成立しない。
3. **S4 の +19 ms。** 共通オフセットでは説明できない。原因不明。
4. **GitHub への push。** 未実施。ローカルのみ。
5. **旧実装での回帰確認の範囲。** `test_campaign3.py` は旧実装でも通過した（偽陽性）。
   修正後は対象実行の出力を検査するが、旧実装で失敗しないことの理由は
   §4-3 に記録した。

---

## 参照

- Issue #252（キャンペーン 3 の要求）
- Issue #305（初回監査で見つけた欠陥）
- `doc/work113/20261122-1944_236ゲート改定/report.md`（キャンペーン 1・2）
- `doc/work113/20261201-2150_最終確認/report.md`（Phase 1 測定）
- `doc/work113/20261202-0053_キャンペ3/test-logs/`（テスト全出力）
- `doc/work113/20261202-0053_キャンペ3/phase-a-state-before.json`（作業開始時の状態）
