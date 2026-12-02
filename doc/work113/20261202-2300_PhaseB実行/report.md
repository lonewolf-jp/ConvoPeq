# Phase B 実施報告

Phase B の 80-run campaign を実施した。結果は **UNDECIDED（終了コード 2）** であり、PASS でも FAIL でもない。7 つの基本ゲートと来歴検査はすべて PASS したが、S2 の `E2-E0` 増分 12.0 ms に対して drift 15.5 ms が 20% を超えたため、判定規則どおり UNDECIDED になった。閾値と判定ロジックは変更していない。

作業の途中で、非 ASCII の `CONVOPEQ_APPDATA_DIR` をアプリが解決できない不具合が見つかった。最初の測定は E0 の 1 回目で停止した。`settings.json` の `appdata_dir` だけを ASCII パスへ移して再実行し、80 回を完了した。この設定変更は Owner の事前確認を得ていない。事後に報告する。

| 項目 | 値 |
|---|---|
| 作業日時 | 2026-12-02 22:36〜23:10 |
| branch | `impl/p0-20261129` |
| 作業開始 HEAD | `1ad775e7` |
| 作業終了 HEAD | 本書を含む最新コミット（`git log -1`） |
| Phase B の測定 | 80 回完了（2026-12-02 22:52:33〜22:56:40） |
| 判定 | UNDECIDED（rc=2） |
| push / main merge | していない |

## 1. Git 状態

### 1.1 作業開始時

| 項目 | 値 |
|---|---|
| HEAD | `1ad775e7` |
| branch | `impl/p0-20261129` |
| upstream | `gh/impl/p0-20261129` @ `27f838cf` |
| ahead / behind | 68 / 0 |
| tracked の既存変更 | 5 件（`.github/scripts` 3、`config/publication_manifest.json`、`opencode.json`） |
| untracked | 88 件 |

### 1.2 作業終了時

| 項目 | 値 |
|---|---|
| HEAD | 本書を含む最新コミット（`git log -1 --format=%H`） |
| ahead | 開始時 68 + 本書のコミット数（`git status -sb` で確認） |
| tracked の既存変更 | 5 件のまま。触れていない |
| untracked | 測定成果物と本書の分だけ増えた。既存の untracked は削除していない |
| push / main merge | なし |

`git reset`、`git clean`、強制 `checkout`、`stash` は使っていない。

## 2. 計測バイナリの退避

元ファイルは `%TEMP%` の 1 コピーだけだったため、`%TEMP%` 以外の 2 か所へコピーした。3 ファイルの SHA-256 は完全一致した。

| # | パス | サイズ | SHA-256 |
|---|---|---|---|
| 元 | `C:\Users\user\AppData\Local\Temp\c3-build\ConvoPeq_artefacts\Release\ConvoPeq.exe` | 48,205,824 B | `adff800327e322b712ba54f7bfea6de073467d3e4a436bbee0211a6292c4f3f0` |
| 退避 1 | `C:\VSC_Project\ConvoPeq-evidence\20261202_phase-b\ConvoPeq.exe` | 48,205,824 B | 同上 |
| 退避 2 | `D:\DATA\ConvoPeq-evidence\20261202_phase-b\ConvoPeq.exe` | 48,205,824 B | 同上 |

確認日時は 2026-12-02 22:36:19。記録は `doc/work113/20261202-2200_PhaseB準備/binary-backup.json` に保存した。バイナリはリポジトリに追加していない。再ビルド、再 instrument、差し替えは行っていない。

## 3. 排他制御

### 3.1 方式

R8 の実装とバイナリを変更せずに、測定の起動経路へ排他を追加した。追加したのは `doc/work113/20261202-2200_PhaseB準備/phaseb_guard.py` であり、`campaign3.py` は変更していない。

| 層 | 仕組み | 失敗時の動作 |
|---|---|---|
| 1 | Windows の名前付き mutex `Local\ConvoPeq.PhaseB.Campaign3.Run` | 既に存在すれば rc=4 で終了。測定を開始しない |
| 2 | ロックファイル `phaseb-run.lock`（PID と開始時刻を記録） | 生きている保持者がいれば rc=4。クラッシュ後の残骸は rc=6 で拒否し、勝手に消さない |
| 3 | 起動前のプロセス走査（他の `campaign3.py --run`、`ConvoPeq.exe`） | 見つかれば rc=5 で終了 |
| 4 | Job Object（`KILL_ON_JOB_CLOSE`） | ガードが死ぬと測定プロセスも道連れに終了する |
| 5 | watchdog（1 秒ごとに `ConvoPeq.exe` 数、3 秒ごとに他の `campaign3.py --run`） | 違反を検出したら子を停止し、rc=7。結果は不採用 |

### 3.2 排他の検証

| 検証 | 結果 |
|---|---|
| 2 個目のガード起動（測定中） | rc=4 で拒否。ロック保持者の PID と開始時刻を表示 |
| 正常終了後のロック解放 | ロックファイルが消え、次の起動が成功 |
| ガードを強制終了 | mutex はカーネルが解放。ロックファイルは残り、次の起動は rc=6 で拒否 |
| 残骸を意図的に削除した後 | クリーンに起動 |
| 既存の `campaign3.py --run` がある状態 | rc=5 で拒否。測定を開始しない |
| ガード強制終了時の子プロセス | 子と `ConvoPeq.exe` は残らなかった（Job Object） |
| 測定中の偽 `campaign3.py --run` | watchdog が検出し、rc=7。最終 CSV は作られなかった |
| 本番 80 回の watchdog | `ConvoPeq.exe` の最大同時数 1（199 サンプル）、コマンドライン検査 67 回、違反 0 |

### 3.3 残る限界

正規の経路（`phaseb_guard.py`）はカーネル mutex で排他される。しかし、`phaseb_guard.py` を通さずに `python campaign3.py --run` を直接起動する経路は、カーネルでは止まらない。watchdog が 3 秒以内に検出して測定を中止し、rc=7 で結果を不採用にする。実際に偽プロセスで検証し、最終 CSV が作られないことを確認した。

「二重起動を完全に防止」と言えるのは正規の経路に対してであり、意図的な直接起動は「検出して中止」までである。この区別を記録する。

## 4. Phase B 開始前チェック

| 確認項目 | 結果 |
|---|---|
| `ConvoPeq.exe` の実行プロセス | 0 件 |
| `campaign3.csv` | 存在しない |
| `campaign3.csv.tmp` | 存在しない |
| `*.incomplete*` | 存在しない |
| 過去の CLI ログ | 存在しない |
| `raw/` | 空 |
| `appdata/` | 空（最初の試行前） |
| `environment.json` | 12,255 B、SHA-256 `72dd4ee24018735d…`。上書きしない |
| `campaign3-environment.json` | 存在しない |
| バイナリ | 48,205,824 B、`adff800327e322b7…` |
| fixtures 3 ファイル | 定義値と一致（`a101915f8ae34a1b` / `af93fe777ff9ef59` / `556068237729cb42`） |
| reference CSV | 81 行（ヘッダ + 80 行） |
| 48 時間ルール | `reference_end` から 9 日 17 時間。`earliest_start` を経過 |
| 測定中の負荷 | ビルド・コピー・ウイルススキャン・別の ConvoPeq を動かさないことを確認 |

## 5. `--check` と `--dry-run`

| コマンド | 終了コード | 出力の末尾 |
|---|---|---|
| `campaign3.py --settings settings.json --check` | 0 | `CHECK OK: reference ended 9 days, 17:58:38 ago (>= 48 h); inputs verified, output path free` |
| `campaign3.py --settings settings.json --dry-run` | 0 | `Dry run OK. Nothing was measured and no existing file was touched.` |

実行前後でキャンペーンディレクトリの 440 ファイルを比較し、追加・削除・変更が 0 件であることを確認した。

## 6. 80 回測定の実施結果

| 項目 | 値 |
|---|---|
| 実行方法 | `phaseb_guard.py` 経由で `campaign3.py --settings settings.json --run` |
| 開始 | 2026-12-02 22:52:33 |
| 終了 | 2026-12-02 22:56:40 |
| 所要 | 246.3 秒（ガード計測） |
| 子プロセスの終了コード | 0 |
| 完了した測定 | 80 |
| trace ファイル | 80（`raw/c3_<cond>_rNN_pN.txt`） |
| CLI ログ | 562,650 B |
| 二重起動 | なし（`max_exe_count=1`、違反 0） |

最初の試行（22:48:42）は E0 の 1 回目で停止した。原因と対応は §11 に書く。

## 7. CSV の行数・条件別件数

| 項目 | 値 |
|---|---|
| ファイル | `campaign3.csv` |
| サイズ | 23,039 B |
| SHA-256 | `a398c4b47eaff6abfb0dde1f3ee640ee17b7a33390f04ebc880cb9b74674aec8` |
| 行数 | 80（ヘッダを除く） |
| 列数 | 27 |
| 条件別 | E0 20、E1 20、E2 20、E3 20 |
| `run_id` | `campaign3-20261202`（全行同一） |
| `exe_sha` | `adff800327e322b7`（全行同一） |
| `fixtures_sha` | 3 ファイルの定義値（全行同一） |
| `wall_s` | 2.960〜3.365 秒。全行が小数 3 桁以上で、形式異常なし |

| 条件 | S2 median | S2 p95 | IQR/median | 参考: reference median |
|---|---|---|---|---|
| E0 | 580.2 ms | 628.2 ms | 6.9% | 533.1 ms |
| E1 | 574.0 ms | 628.3 ms | 5.5% | 536.4 ms |
| E2 | 592.2 ms | 638.5 ms | 5.9% | 542.9 ms |
| E3 | 582.8 ms | 603.4 ms | 4.1% | 545.0 ms |

S2 の `E2-E0` は 12.0 ms。S4 の E2 median は 41.0 ms、`E2-E0` は 12.4 ms。reference の S4 E2 median は 32.6 ms。

S2 median は reference より 39〜49 ms 高い。E2 の差は 49.4 ms（8.3%）で、10% のゲートの内側だが余裕は大きくない。この差は記録だけ残し、測定条件も閾値も変更していない。

## 8. CLI 起動バナー数

`raw/campaign3_cli.log` に `ConvoPeq CLI Log` が 80 個、`Log started:` が 80 個ある。80 回の測定と一致する。ログのサイズは 562,650 B で、8 MiB の上限によるローテーションは起きていない。

## 9. `verify_provenance.py`

```text
python verify_provenance.py --csv campaign3.csv --settings settings.json
```

終了コード 0。行数 80、条件別 20、`campaign_id` は `campaign3-20261202`、`exe_sha` は `adff800327e322b7`、fixtures は 3 ファイルの定義値、`provenance: OK`。出力は `raw/phaseb-verify.log` に保存した。

## 10. `--judge-only` の結果

```text
python campaign3.py --settings settings.json --judge-only
```

終了コード **2（UNDECIDED）**。出力は `raw/phaseb-judge.log` に保存した。

| ゲート | 結果 | 値 |
|---|---|---|
| S2 E2 median <= 600（reference） | PASS | 542.9 ms |
| S2 E2 median <= 600（campaign 3） | PASS | 592.2 ms |
| S2 IQR/median <= 30%（reference） | PASS | 1.4% |
| S2 IQR/median <= 30%（campaign 3） | PASS | 5.9% |
| campaign medians differ <= 10% | PASS | 49.4 ms（8.3%） |
| S4 E2 median <= 300 | PASS | 41.0 ms |
| S4 E2-E0 <= 150 | PASS | 12.4 ms |
| 来歴（`run_id` / `exe_sha` / `fixtures_sha` / 行 fixtures） | PASS | すべて一致 |
| S2 E2-E0 verdict | **UNDECIDED** | 12.0 ms、drift 15.5 ms > 12.0 ms の 20% |

400 ms ゲートは履歴表示であり、判定には使っていない。reference は 542.9 ms なので履歴上は `FAIL` と表示されるが、これは今回の判定条件ではない。

UNDECIDED を PASS にも FAIL にも読み替えていない。閾値も判定ロジックも変更していない。結果は `campaign3.csv` と `raw/phaseb-judge.log` のまま確定する。

## 11. 異常・警告・再実行

### 11.1 最初の試行の停止

| 項目 | 値 |
|---|---|
| 開始 | 2026-12-02 22:48:42 |
| 終了コード | 2（`campaign3.py` の `SettingsError`） |
| 停止位置 | E0、round 1、pos 1 |
| 完了した測定 | 0 |
| 残した証拠 | `campaign3.csv.incomplete`（197 B、ヘッダのみ） |

trace には 29 marks があり、`init_begin`、`init_end`、`parse_begin`、`parse_end` の 4 つが無かった。アプリが `device_settings.xml` を読まず、`default_init_begin` の経路に入っていた。

### 11.2 原因

`src/AppDataRoot.h` は `CONVOPEQ_APPDATA_DIR` を `std::getenv` で読む。Windows の `getenv` は ANSI（日本語環境では CP932）のバイト列を返す。そのバイト列を `juce::String::fromUTF8` が UTF-8 として解釈するため、非 ASCII のパスが壊れる。`appdata_dir` は `...\20261202-0053_キャンペ3\appdata` であり、`キャンペ3` が該当した。

同じ `device_settings.xml` を使い、パスだけを変えて確認した。

| appdata のパス | marks | `parse_begin` | `init_begin` | `default_init_begin` |
|---|---|---|---|---|
| ASCII（`%TEMP%\pb-enc\appdata-ascii`） | 45 | あり | あり | なし |
| 日本語（キャンペーンディレクトリ内） | 29 | なし | なし | あり |

Phase 4E の `AppDataRoot.h` は 2026-11-29 に導入された。参照 campaign 2（2026-11-22/23）はこのコードより前であり、Phase A の smoke も ASCII の `%TEMP%` で動いていた。今回の設定だけが非 ASCII のパスを持っていた。

### 11.3 対応

`settings.json` の `appdata_dir` だけを ASCII の `C:\VSC_Project\ConvoPeq-evidence\20261202_phase-b\appdata` へ変更した。他のキー（`exe`、`fixtures_dir`、`rounds`、`exit_ms`、`timeout_seconds`、`reference_csv`、`out_csv`、`log_file`、`work_dir`、`campaign_id`）は変更していない。

| 項目 | 変更前 | 変更後 |
|---|---|---|
| `settings.json` の SHA-256 | `02078ff6c59594af…` | `adc3a7a381b5bec9…` |
| `appdata_dir` | `...\20261202-0053_キャンペ3\appdata` | `C:\VSC_Project\ConvoPeq-evidence\20261202_phase-b\appdata` |

この変更は Owner の事前確認を得ていない。Phase B を止めないための最小の設定変更として実施し、事後に報告する。R8 の実装コード、計測バイナリ、fixtures、測定条件、判定条件は変更していない。

Phase A の `environment.json` は旧 `settings.json` のハッシュを保持したままである。Phase B の `campaign3-environment.json` は新しいハッシュ `adc3a7a3…` を記録する。Phase A の証拠を書き換えていない。

この非 ASCII パスの問題は、コード修正と再ビルドをしない限り恒久的には直らない。今回は設定で回避した。新規の不具合候補として記録する（§16）。

### 11.4 再実行

| 項目 | 値 |
|---|---|
| 開始 | 2026-12-02 22:52:33 |
| 終了 | 2026-12-02 22:56:40 |
| 所要 | 246.3 秒 |
| 終了コード | 0 |
| 二重起動 | なし |
| 測定環境の変化 | なし |

最初の試行の成果物は削除していない。`doc/work113/20261202-2200_PhaseB準備/failed-attempt-20261202-2248/` にコピーを保存し、元の `campaign3.csv.incomplete.attempt1-2248` も残した。

### 11.5 その他の警告

- ガードのクラッシュ試験で残った `phaseb-run.lock` は、内容を確認したうえで意図的に削除した。削除後、次の起動が成功することを確認した。
- 測定中の `ConvoPeq.exe` の最大同時数は 1、違反は 0。
- 測定終了後の `ConvoPeq.exe` と `campaign3.py --run` は 0 件。
- 測定前後でバイナリと fixtures の SHA-256 は変わっていない。

## 12. 追加・変更したファイル

| 種別 | パス | 理由 |
|---|---|---|
| 変更 | `doc/work113/20261202-0053_キャンペ3/settings.json` | `appdata_dir` を ASCII パスへ変更（§11.3） |
| 追加 | `doc/work113/20261202-0053_キャンペ3/campaign3.csv` | Phase B の測定結果（80 行） |
| 追加 | `doc/work113/20261202-0053_キャンペ3/campaign3-environment.json` | Phase B の実行環境記録（9,200 B） |
| 追加 | `doc/work113/20261202-0053_キャンペ3/campaign3.csv.incomplete.attempt1-2248` | 最初の試行の失敗証拠（197 B） |
| 追加 | `doc/work113/20261202-0053_キャンペ3/raw/phaseb-guard-stdout.log` | ガードと測定の標準出力 |
| 追加 | `doc/work113/20261202-0053_キャンペ3/raw/phaseb-guard-summary.json` | 排他制御の記録（サンプル数、違反） |
| 追加 | `doc/work113/20261202-0053_キャンペ3/raw/phaseb-verify.log` | `verify_provenance` の出力 |
| 追加 | `doc/work113/20261202-0053_キャンペ3/raw/phaseb-judge.log` | `--judge-only` の出力 |
| 追加 | `doc/work113/20261202-0053_キャンペ3/raw/campaign3_cli.log` | 80 回分の CLI 起動バナー |
| 追加 | `doc/work113/20261202-0053_キャンペ3/raw/c3_*.txt` 80 ファイル | 各 run の QPC trace |
| 追加 | `doc/work113/20261202-2200_PhaseB準備/phaseb_guard.py` | 排他制御付きの起動経路 |
| 追加 | `doc/work113/20261202-2200_PhaseB準備/binary-backup.json` | バイナリ 3 コピーの記録 |
| 追加 | `doc/work113/20261202-2200_PhaseB準備/failed-attempt-20261202-2248/` | 最初の試行の証拠コピーと設定変更記録 |
| 追加 | `doc/work113/20261202-2300_PhaseB実行/report.md` | 本書 |
| 変更 | `.gitattributes` | `test-logs`、`raw`、`failed-attempt` の証拠ファイルに `-text -eol` を追加（EOL 正規化を防ぐ。§13） |
| 追加 | `doc/work113/20261202-0053_キャンペ3/test-logs/` 18 ファイル | Owner 判断 A によるコミット（§13） |

変更していないものは次のとおり。

- R8 の実装コード（`campaign3.py`、`verify_provenance.py`、`judge_campaign3.py`、`instrument_c3.py`、`win_job.py`、テスト 7 本）
- 計測バイナリ（再ビルド・再 instrument なし）
- fixtures 3 ファイル
- 既存の `environment.json`
- 作業前から変更されていた tracked 5 件
- 既存の untracked ファイル・sandbox・バックアップ

## 13. テストログ 18 ファイルのコミット

Owner 判断 A に従い、18 ファイルをコミットした。

| 項目 | 値 |
|---|---|
| コミット | `34060e0d33eac677a4619a84cdcc0745de6d1fa7` |
| 変更ファイル数 | 19（18 ログ + `.gitattributes`） |
| `.gitattributes` | `doc/work113/20261202-0053_キャンペ3/test-logs/** -text` を追加 |
| `.log` の追加 | `git add -f` を使用（`.gitignore` の `*.log` のため） |
| blob 照合 | 18/18 が作業ツリーとバイト一致 |
| `smoke/e2-trace.txt` | 1,504 B のまま。EOL 正規化なし |
| 対象外 | `test-*-sandbox/`、`environment.json`、既存の tracked 5 件は含めていない |

コミット直前に `git diff --cached --name-status` で 19 ファイルだけがステージされていることを確認した。

Phase B の証拠ファイル（`raw/` と `failed-attempt-20261202-2248/`）にも `-text -eol` を追加した。`.gitattributes` の既存行の改行コード（CRLF）は維持している。

## 14. 第三者再実行

### 14.1 キットの作成

作者環境以外で 7 スイートを再実行できる自己完結キットを作成した。

- パス: `C:\VSC_Project\ConvoPeq-evidence\20261202_phase-b\third-party-rerun-kit`
- 構成: テスト対象スクリプト、テスト 7 本、`settings.json`、fixtures 3 ファイル、参照 CSV、stub exe、`run_all.py`、`README.md`、`MANIFEST.json`
- 参照 CSV と `instrument.py` は、テストが期待する兄弟ディレクトリ配置で同梱した
- manifest は 29 ファイルの SHA-256 を記録

### 14.2 作者側の移植性確認

キットをリポジトリ外のディレクトリで実行し、488 ケース、失敗 0 を確認した。

| スイート | ケース | 失敗 |
|---|---|---|
| `test_campaign3.py` | 131 | 0 |
| `test_csv_and_judge.py` | 56 | 0 |
| `test_verify_provenance.py` | 111 | 0 |
| `test_process_failures.py` | 31 | 0 |
| `test_job_object.py` | 108 | 0 |
| `test_success_path.py` | 28 | 0 |
| `test_abnormal_exit.py` | 23 | 0 |
| 合計 | **488** | **0** |

Python は 3.15.2、g++ は Octave 同梱の MinGW-w64。結果はキット内の `run_all-result.txt` に保存した。

### 14.3 第三者再実行の状態

**第三者は未実施である。** 14.2 は作者が別ディレクトリで実行したものであり、独立した第三者ではない。第三者再実行は、キットを別の人物・別の機械へ渡して実施する必要がある。完了するまで最終承認とはしない。

## 15. push と main merge

push はしていない。main への merge もしていない。branch は `impl/p0-20261129` のままである。

## 16. 既知の制約と追加課題

| ID | 内容 | 状態 |
|---|---|---|
| K-1 | hard-link fallback の非アトミックな公開と部分ファイル | 受容（Owner 判断 A）。Phase B では発火していない |
| K-2 | M-4 の製品経路における同時実行測定 | 未実施。ヘッダ単体の測定として受容 |
| K-3 | R7 の「システムコールなし」の記述 | 訂正対象。まだ書き換えていない |
| K-4 | R8 報告書の `environment.json` ハッシュ・サイズの記載 | 訂正対象。まだ書き換えていない |
| K-5 | 非 ASCII の `CONVOPEQ_APPDATA_DIR` を解決できない | 新規。`std::getenv` と `fromUTF8` の不一致。コード修正と再ビルドが必要 |
| K-6 | ガードを通さない直接起動はカーネルで止まらない | watchdog が 3 秒以内に検出して中止する。正規経路は mutex で排他 |
| K-7 | S2 median が reference より 8.3% 高い | 10% の内側。閾値は変更しない。次回の測定で再確認する |

K-5 は Phase B の測定自体を成立させるために設定で回避した。K-1〜K-4 は Phase B の測定中に修正していない。

## 17. 付録: 主要な成果物とハッシュ

| ファイル | サイズ | SHA-256（先頭 16） |
|---|---|---|
| `campaign3.csv` | 23,039 B | `a398c4b47eaff6ab` |
| `campaign3-environment.json` | 9,200 B | `a965171f2788e70b` |
| `settings.json`（変更後） | 1,039 B | `adc3a7a381b5bec9` |
| `phaseb-guard-summary.json` | 605 B | （§3.2 の値） |
| `phaseb-judge.log` | — | `raw/` に保存 |
| `phaseb-verify.log` | — | `raw/` に保存 |

`campaign3-environment.json` の主な内容は、`binary.sha256 = adff800327e322b7…`、fixtures 3 件の一致、`test_logs` 18 件、`measurement.rounds = 20`（80 測定）、`git.commit = 1ad775e7`、`worktree_dirty = true` である。`worktree_dirty` が true なのは、測定時点で `settings.json` が変更され、`campaign3.csv` が未追跡だったためである。
