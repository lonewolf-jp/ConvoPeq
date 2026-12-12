# キャンペーン 3 Phase A — R7 再監査対応報告

対象 Issue: #252
修正前 HEAD: `47aa24ca`（R6 対応報告のコミット）
コード修正 HEAD: `e18623b0` → `72561b80`
報告日: 2026-12-02

Phase A: **未承認**
Phase B / 正式 80 回 / push / main merge: **未実施**

---

## 8.1 Git 状態

| 項目 | 値 |
|---|---|
| branch | `impl/p0-20261129` |
| 作業前 HEAD | `47aa24ca6356` |
| コード修正 commit | `e18623b0`（H-1〜L-2）、`72561b80`（M-4 のコスト評価と回帰の仕上げ） |
| 報告 commit | 本コミット（`git log -1 --oneline` で確認） |
| upstream | `gh/impl/p0-20261129` @ `27f838cf` |
| ahead / behind | 25 / 0 |
| キャンペーン 3 の未コミット | 報告コミット後に `test-logs/` のみ（未追跡） |
| push | なし |
| main merge | なし |

作業前の状態は `phase-a-state-before-r8.json`、作業後は `phase-a-state-after-r8.json` に記録した。作業対象外の変更（`.github/scripts/*`、`config/publication_manifest.json`、`opencode.json`、他作業の `report.md`）には触れていない。

修正前コードでの再現は `%TEMP%\c3-old-r8` に `47aa24ca` の 6 スクリプトを展開して行い、結果を `r7-reproduction-before.json` に保存した。

---

## 8.2 修正項目一覧

| ID | 修正内容 | 変更ファイル | 対応 commit | テスト | 結果 |
|---|---|---|---|---|---|
| H-1 | 公開フォールバックの FD 所有権・削除順・例外型・退避先を修正 | `campaign3.py` | `e18623b0` | 11 ケース | 修正前 12 失敗 → 0 |
| H-2 | `--check` / `--dry-run` の読み取り専用契約を回復 | `campaign3.py` | `e18623b0` | 6 ケース | 修正前 3 失敗 → 0 |
| M-1 | 全数値列・`round` / `pos` の検証、`newline=""`、`fail()` 削除 | `verify_provenance.py` | `e18623b0` | 29 ケース | 修正前 26 失敗 → 0 |
| M-2 | PID の bool 拒否、シード重複展開の防止、`known` 上書き規則 | `win_job.py` | `e18623b0` | 10 ケース | 修正前 6 失敗 → 0 |
| M-3 | 実データで閉路を構成し、`visited` で終了することを検証 | `test_job_object.py` | `e18623b0` | 5 ケース | 修正前は閉路でなかった |
| M-4 | CAS の試行上限・コスト実測・256 上限の明文化 | `instrument_c3.py`、`test_campaign3.py` | `72561b80` | 6 ケース | 新規 |
| M-5 | Close 失敗の二重出力を解消し、成功・失敗・後始末を区別 | `win_job.py`、`campaign3.py` | `e18623b0` | 4 ケース | 修正前 2 失敗 → 0 |
| L-1 | 未知 `cond` の拒否、`smoke/` の収録 | `judge_campaign3.py`、`record_environment.py` | `e18623b0` | 2 ケース | 修正前 2 失敗 → 0 |
| L-2 | `JobObject.__init__` の Close 失敗を sink へ伝播 | `win_job.py` | `e18623b0` | 1 ケース | 修正前 1 失敗 → 0 |
| 報告訂正 | `PROCESS_CLEANUP_BITS` の数値、循環テストの説明、R6-06 の扱い | `r6-reaudit-response.md` | 本コミット | — | — |

---

## 8.2a 個別対応

### H-1 `_publish_exclusive()` の異常系

**修正前の実測**

| ケース | 修正前の挙動 |
|---|---|
| コピー元を開けない | FD を取得したまま失敗。最終名の 0 バイトファイルが残る |
| `write` / `flush` / `fsync` 失敗 | 最終名のファイルが残る（`out=True`）。宛先ハンドルは閉じていない（`closed=False`） |
| `KeyboardInterrupt` / `SystemExit` | `SettingsError` に変換される |
| 失敗後の再実行 | 前回の 0 バイトファイルが `FileExistsError` になり公開できない |

**修正**

- コピー元を開いてから宛先を作る。コピー元の失敗では最終名を作らない
- `fd` の所有権は `os.fdopen()` の成功時にだけ移す。失敗時は `finally` で `fd` を閉じる
- 失敗時は宛先を閉じてから削除する（Windows は開いたファイルを削除できない）
- `KeyboardInterrupt` / `SystemExit` は型を変えず再送出し、後始末の失敗を `add_note` で付ける
- `O_BINARY` を付けてテキスト変換を避ける
- エラー文の退避先を `_preserve_partial()` が実際に使う `out + ".incomplete"` と一致させた

**テスト（13 件）**

`os.link` 失敗 + コピー元失敗、`os.open` 失敗、`write` / `flush` / `fsync` 失敗、`KeyboardInterrupt`、`SystemExit`、`RuntimeError`、FD 残留なし、0 バイト最終ファイルなし、上書き拒否、退避先とメッセージの一致、再実行。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| `test_campaign3.py` の H-1 関連 | 9 失敗 | 0 |
| 最終名の残骸 | あり | なし |
| 例外型（Ki / SystemExit） | `SettingsError` | 元の型 |

### H-2 `--check` / `--dry-run` の読み取り専用契約

**修正前の実測**

`_require_writable_location()` が Windows で `NamedTemporaryFile` を作っており、`--check` / `--dry-run` でも対象ディレクトリの更新日時が変わっていた（`tree_state` の差分で検出）。

**修正（案 A）**

- `_require_writable_location()` は書き込みをしない。存在確認と「ディレクトリか」の検査だけを行う
- 非 Windows では `os.access(..., os.W_OK)` で権限を確認する
- Windows の実書き込みプローブは `--run` の `verify_inputs(create_dirs=True)` でのみ実行する
- Windows の ACL を読み取りだけで正確に評価する API は使っていない。無理に複雑な検査を追加せず、`--run` の開始時に検出する契約にした。この制約は docstring に明記した

**テスト（5 件）**

`--check` / `--dry-run` 前後でファイル一覧・サイズ・更新日時が不変、出力／ログディレクトリを作らない、失敗する `--check` でも何も作らない、読み取り専用検査が拒否ディレクトリで例外を出さない、`--run` のプローブが拒否を検出する。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| ディレクトリ更新日時 | 変化した | 不変 |
| プローブファイル | 作成された | 作成しない |
| `--run` のプローブ | あり | あり（維持） |

### M-1 `verify_provenance.py` のセル値検証

**修正前の実測**

`S2_init=NOT_A_NUMBER`、`round=abc`、`pos=-5` が `rc=0` で受理された。`S2_noise` の空欄・負値・NaN・Inf も同様。

**修正**

- `REQUIRED_NUMERIC`（`round` / `pos` / `wall_s` と全 signature 列）を一括検証する `_check_numbers()` を追加
- `round` は `^[1-9][0-9]*$` かつ `1..rounds`、`pos` は `1..4`。先頭ゼロ・符号・非整数を拒否
- ゼロ許容は `campaign3.ZERO_ALLOWED` / `CPU_FIELDS` をそのまま参照し、runner と一致させた
- `nsl` / `ls` は有限かつ 0 以上
- CSV 読み込みを `newline=""` にした
- 未使用の `fail()` を削除

**テスト（32 件）**

`S2_init` / `S2_noise` / `S1` / `wall_s` の非数値・空欄・負値・NaN・Inf、`round` の `abc` / `0` / `021` / `999`、`pos` の `abc` / `-5` / `5` / `03`、監査で報告された複合行。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| `S2_init=NOT_A_NUMBER` | `rc=0` | `rc=1`（`S2_init is not a number`） |
| `round=abc, pos=-5` | `rc=0` | `rc=1` |
| `test_verify_provenance.py` | 26 失敗 | 0 |

### M-2 `find_descendants()` の PID 処理

**修正前の実測**

`find_descendants(True, ...)`、`known={True: 100}`、一覧の `ProcessId: true` がすべて受理された。

**修正**

- `root_pid` / `root_created` / `known` の各項目 / 一覧の `ProcessId` / `ParentProcessId` / 作成時刻で `bool` を明示的に拒否
- シードは `seen_seeds` で重複を排除して 1 回だけ展開
- `visited` を全シードで初期化し、シードへ戻る閉路を止める
- `known` は「未知のときだけ埋める」。作成時刻が違う場合は上書きせず、その PID を結果から外す
- スナップショットに無い親は、`known` の記憶時刻を使って歩く（記憶が無ければ比較しない）
- docstring に root・シード・スナップショットの関係を明記

**テスト（13 件）**

bool 4 種（root pid / root 作成時刻 / known PID / known 作成時刻）、一覧の bool PID・bool 作成時刻、シード重複展開なし、記憶時刻の非上書き、親が消えた子の検出、root 作成時刻不明、循環 2 種。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| bool の受理 | 受理 | `JobError` |
| 記憶時刻の上書き | 上書きされた | 保持 |
| `test_job_object.py` の M-2 関連 | 6 失敗 | 0 |

### M-3 循環テスト

**修正前の実測**

報告書は「4→2→3→4 の循環」と書いていたが、実データは `4→1`、`2→4`、`3→2` の一本道で、閉路が無かった。

**修正**

- root を含む閉路: `1→4`、`4→2`、`2→3`、`3→1`。作成時刻は 100 / 110 / 120 / 130 で単調増加。3→1 の辺だけが root 規則で止まり、他の辺は作成時刻の比較では止まらない
- root を含まない閉路: `5→7`、`7→6`、`6→5` を root の子 5 から進入。全ノードの作成時刻が単調増加で、`visited` だけが終了条件になる
- 各テストで辺の存在そのものを `json.loads` で確認する

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| 閉路の有無 | 無し（一本道） | 2 種類の閉路 |
| 終了理由 | 到達点で自然終了 | `visited`（辺の検査で担保） |

### M-4 `M236Trace.h` の RT 計測コスト

**確認した内容**

- 予約は `compare_exchange_strong` 1 回の成功で確定する。スロットごとに 1 回だけ試し、同じスロットを再試行しない。1 回の mark の試行上限は 256
- スレッドローカルの `hint` で直前のスロットの次から探す。通常は 1 回で成功する
- 256 スロットが埋まったら、その mark は破棄する。必須タグが欠けるため `parse_trace` で測定が失敗する
- ロック・動的確保・待機・システムコールは追加していない。`processBlock` のアンカーも無い（D-02 維持）

**実測（`test_campaign3.py` の M-4 ケース）**

| 条件 | 結果 |
|---|---|
| 逐次 200 mark | 425 ns/mark |
| 8 スレッド × 32 mark（同時） | 7,550 ns/mark |
| S2 区間内の mark 数（E2 実測） | 39 |
| 39 mark × 7,550 ns | 0.29 ms |
| S2 区間（E2 実測） | 570.9 ms |
| 追加コストの割合 | 約 0.05% |

S2 のゲートは IQR/median 30% と中央値 600 ms であり、0.29 ms は分解能に埋もれる。ただしこれは E2 1 回の実測であり、統計的な有意差検定は行っていない。

**限界**

- 実製品で複数スレッドが同時に `prepareToPlay` を呼ぶ状況は再現していない。ヘッダ単体のストレステストである
- CAS の競合コストは CPU・コア数・負荷に依存する。ここではこのマシン 1 台の値のみ

### M-5 Close 失敗の通知

**修正前の実測**

正常終了 + Close 失敗が `MeasurementError` になり、測定が失敗したように見えた。また例外メッセージと注記で同じ内容が 2 回出ていた。

**修正**

- `_note()` は注記だけを付け、出力しない
- `_close_detail()` に文言を集約
- 正常終了 + Close 失敗は `CloseFailure`（`JobError` の派生、`exit_code` を持つ）とし、`run_measured` は `WARNING` を 1 回出して終了コードを返す
- 測定失敗 + Close 失敗は元の例外型を維持し、`add_note` で 1 回だけ注記

**テスト（5 件）**

正常終了 + Close 失敗（終了コードが返る、警告が 1 回、グローバル統計に残る）、測定失敗 + Close 失敗（原因の保持）、JobObject 生成中の Close 失敗（sink へ伝播）。

**修正前後の結果**

| | 修正前 | 修正後 |
|---|---|---|
| 正常終了 + Close 失敗 | `MeasurementError` | `rc=0` + WARNING 1 回 |
| 同一内容の出力 | 2 回 | 1 回 |

### L-1 未知 `cond`、`smoke/` の収録

- `judge_campaign3.load()` は `CONDITIONS` に無い `cond` を exit 3 で拒否する。黙って無視しない
- `record_environment.py` は `test-logs/` を `os.walk` し、`smoke/e2-trace.txt` と `smoke/e2-cli.log` も `test_logs` に収録する

### L-2 `JobObject.__init__` の Close 失敗

`JobObject.__init__` に `close_sink` を渡し、`SetInformationJobObject` 失敗時の後始末を呼び出し単位 sink に記録する。`spawn_in_job` は生成中の例外にも注記する。

---

## 8.3 テスト結果

### 修正後（コード `72561b80`）

| スイート | ケース | 失敗 | ログ SHA-256 |
|---|---:|---:|---|
| `test_campaign3.py` | 128 | 0 | `05ef0ffdf3fdecb9…` |
| `test_csv_and_judge.py` | 54 | 0 | `ca9710bd366dade2…` |
| `test_verify_provenance.py` | 91 | 0 | `7b6b5ef1f1d921db…` |
| `test_process_failures.py` | 31 | 0 | `3dd7153c074fbcd3…` |
| `test_job_object.py` | 108 | 0 | `2d09342df2148524…` |
| `test_success_path.py` | 28 | 0 | `57ac53117db6031a…` |
| `test_abnormal_exit.py` | 23 | 0 | `a328d0d288dde4e8…` |
| **合計** | **463** | **0** | |

前回の 395 ケースからの増加は 68 ケース（`test_campaign3` +20、`test_csv_and_judge` +2、`test_verify_provenance` +29、`test_job_object` +17）。削除・期待値の緩和はしていない。既存ケースのうち 2 件は、修正で契約が変わったため改名・条件追加した（`the campaign runner reports a close failure` → M-5 の 3 ケース、`a parent cycle terminates…` → M-3 の 4 ケース）。

### 修正前コードでの再現（`47aa24ca`）

| スイート | 結果 | 主な検出 |
|---|---|---|
| `test_campaign3.py` | 128 中 12 失敗 | H-1 の 9 件、H-2 の 3 件 |
| `test_verify_provenance.py` | 91 中 26 失敗 | M-1 の全数値列 |
| `test_job_object.py` | 108 中 9 失敗 | M-2 の bool 6 件、M-5 の 2 件、L-2 の 1 件 |
| `test_csv_and_judge.py` | 54 中 2 失敗 | L-1 の 2 件 |

詳細は `r7-reproduction-before.json`。

### 追加テストの内訳

テスト名の接頭辞（`H-1` など）でログから数えた件数である。同じ不具合を別の観点で見るケースを含む。

| 項目 | 件数 |
|---|---:|
| H-1 | 11 |
| H-2 | 6 |
| M-1 | 29 |
| M-2 | 10 |
| M-3 | 5 |
| M-4 | 6 |
| M-5 | 4 |
| L-1 | 2 |
| L-2 | 1 |
| **合計** | **74** |

スイート総数の増加は 68（395 → 463）。差の 6 は、既存ケースを改名して接頭辞を付けた分と、接頭辞の無い補助ケースによる。

### ログ

`doc/work113/20261202-0053_キャンペ3/test-logs/` に 7 ログ、`summary.json`、`smoke/` を保存した。`summary.json` の `git_head` は `72561b80`。**未コミット**であり、第三者再実行も未実施である。

---

## 8.3a バイナリ

| 項目 | 値 |
|---|---|
| パス | `%TEMP%\c3-build\ConvoPeq_artefacts\Release\ConvoPeq.exe` |
| サイズ | 48,205,824 B |
| SHA-256 | `adff800327e322b712ba54f7bfea6de073467d3e4a436bbee0211a6292c4f3f0` |
| 前回 | `1c6d6397eb9e06bb…`（破棄） |
| 理由 | M-4 のヘッダ変更（thread-local hint）で再ビルド |

E2 を 1 回実行し、45 マーク、必須 24 マークすべて、`cb first` なしを確認した。トレースは `test-logs/smoke/e2-trace.txt`。

再ビルドの 1 回目は `LNK1104` で失敗した（直前の E2 実行で `ConvoPeq.exe` が終了しきっていなかった）。プロセスが消えてから再実行し、`BUILD_OK` を得た。この事実も記録として残す。

---

## 8.4 未解決事項

| ID | 未解決の理由 | 影響範囲 | 残存リスク | 回避策 | Phase A への影響 |
|---|---|---|---|---|---|
| B-14〜B-17 の監査全文 | 作業環境に無い | judge / instrument / record | 列挙外の指摘が残る可能性 | 原文取得後に照合 | 承認不可の要因 |
| H-2 の Windows ACL | 読み取りだけで ACL を評価する信頼できる API を使っていない | `--check` / `--dry-run` | 権限が無いディレクトリを「書ける」と表示し得る。`--run` 開始時に検出される | `--run` のプローブで停止 | 制約として明記済み |
| H-1 のコピー公開 | ハードリンク非対応 FS では排他的作成 + コピー | 公開処理 | コピー中に最終名が見える（非アトミック） | ハードリンクが使える FS では原子公開 | 仕様として明記 |
| M-4 の実製品並行性 | 実製品で同時 `prepareToPlay` を再現していない | 計測ヘッダ | 実経路の同時性は未実測 | ヘッダ単体のストレスで代替 | 制約として明記 |
| M-4 のコスト | 1 台・1 回の実測 | 計測値 | CPU 依存 | 実測値を記録 | 参考値として扱う |
| M-2 の作成時刻 null | 判別不能 | 子孫検出 | 誤検出を選ぶ | 仕様として明記 | 許容範囲 |
| テストログ | 未コミット | 証拠 | 第三者が再実行していない | SHA-256 と summary を提出 | 独立検証で確認 |

未確認の項目を解決済みには分類していない。

---

## 8.5 実施していないこと

- Phase A の承認
- Phase B の開始
- 正式 80 回測定、`campaign3.csv` の生成
- push
- main への merge
- Issue #252 への本ラウンドの投稿（本報告の確定後）

---

## 参照

- `doc/work113/20261202-0053_キャンペ3/r6-reaudit-response.md`
- `doc/work113/20261202-0053_キャンペ3/r7-reproduction-before.json`
- `doc/work113/20261202-0053_キャンペ3/environment.json`
- `doc/work113/20261202-0053_キャンペ3/phase-a-state-before-r8.json`
- `doc/work113/20261202-0053_キャンペ3/phase-a-state-after-r8.json`
- `doc/work113/20261202-0053_キャンペ3/test-logs/`
