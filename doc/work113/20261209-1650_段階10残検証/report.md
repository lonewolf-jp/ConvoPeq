# C09S-7 段階10 残検証（M29/M32/M33/M37/M38 再注入・r4c 証跡調査・M1 静穏再測定）

- 作業日時: 2026-12-09 16:49〜
- 正本ツリー: `C:\VSC_Project\integ\ConvoPeq`
- branch: `impl/p0-20261129`
- HEAD: `c4a3397ad9dd15c16a02b57d28612fbcf1562584`
- 位置づけ: Owner 承認の 3 点（変異再注入・r4c 証跡調査・M1 静穏再測定）の報告である。
  Stage 10 のクローズ判断の変更、commit、push、Phase B は行っていない。

## 1. 実施前の Git 状態

| 項目 | 値（2026-12-09 16:49:43） |
|---|---|
| HEAD | `c4a3397ad9dd15c16a02b57d28612fbcf1562584` |
| branch | `impl/p0-20261129` |
| staged | 0 件 |
| `git status --short` | 199 行（` M` 62 / `??` 137） |
| `git diff --check` | rc=0 |
| 対象ファイル `src/audioengine/AudioEngine.CtorDtor.cpp` | 65,764 B / SHA-256 `480f1d62233e233e217acf6cc5b084430833ac5ea9379a3c95414de2817083da` |

## 2. M29/M32/M33/M37/M38 の再注入結果

実施方式は「1 変異ずつ・注入前後に SHA-256・必ず復元」。既存ドライバは例外時の復元を
保証しないため、**復元監視プロセス（watchdog）付きの専用ドライバ**を新規に作成した
（`evidence/c09s7_reinject_safe.py`、`evidence/c09s7_restore_watchdog.py`）。

- 注入前にバックアップと SHA-256 を取得する。
- ドライバが例外・タイムアウト・強制終了しても、watchdog が deadline（420 秒）経過後に
  バックアップから復元し、SHA-256 を検証する。
- ドライバ自身も `finally` で復元し、sentinel を書いて watchdog を終了させる。
- パターン一致数が 1 でない場合は置換せず SKIP する。

**作業ツリー本体とは分離した検証用コピーは使用していない。** このビルドは
`C:\VSC_Project\integ\ConvoPeq\build` に絶対パスで構成されており、コピーでは
再構成と JUCE/IPP の全再ビルドが必要になる。実際のツリーを検証する目的と、
未コミット変更を保持する制約の両方を満たすため、上記の watchdog 方式を選んだ（判断の記録）。

| 変異 | パターン一致数 | ビルド | 実行テスト | 判定 |
|---|---|---|---|---|
| M29 | 1 | rc=0（18.4 s） | `C09S7ProducerContractTests` rc=1 / `AudioEngineHarness` rc=1 | **KILLED** |
| M32 | 1 | rc=0（17.4 s） | `C09S7ProducerContractTests` rc=1 / `AudioEngineHarness` rc=1 | **KILLED** |
| M33 | 1 | rc=0（15.5 s） | `C09S7ProducerContractTests` rc=1 / `AudioEngineHarness` rc=1 | **KILLED** |
| M37 | 1 + 1（各一意） | rc=0（13.7 s） | `C09S7ProducerContractTests` rc=1 / `AudioEngineHarness` rc=1 | **KILLED** |
| M38 | 1 | rc=0（13.7 s） | `AudioEngineHarness` rc=1 | **KILLED** |

5 変異すべて KILLED、復元は 5/5 で SHA-256 一致。

## 3. 各変異の検出検査と失敗内容

### M29（shutdown の冪等性）

- `C09S7ProducerContractTests`: `[FAIL] RB-56 G1 a completed shutdown is detected`
- `AudioEngineHarness`: `[FAIL] RB-56 C the second shutdown is idempotent`、
  `[FAIL] RB-56 C every concurrent shutdown reports the same state`

### M32（shutdown 時の invalid Snapshot 公開）

- `C09S7ProducerContractTests`: `[FAIL] RB-56 G1 shutdown writes the invalid snapshot`
- `AudioEngineHarness`: `[FAIL] RB-52 runCoordinatorPhase stays within 20 ms` で rc=1。
  **これは M32 の対象検査ではない**（タイミング検査）。M32 の検出根拠は
  `C09S7ProducerContractTests` の RB-56 G1 である。harness のこの失敗は
  対象外の検査によるもので、KILLED の根拠には数えない。

### M33（healthySnapshotEpoch の再確認）

- `C09S7ProducerContractTests`: `[FAIL] RB-50 the epoch is re-read`、
  `[FAIL] RB-50 the epoch check precedes the write (same critical section)`
- `AudioEngineHarness`: `[FAIL] RB-50 V4 a stale epoch cannot write`、
  `[FAIL] RB-50 V5 a write with the previous epoch is rejected`、
  `[FAIL] R2-3 a write with the previous epoch is rejected`、
  `[FAIL] R2-3 the rejected write does not advance the sequence`、
  `[FAIL] R2-3 the stale writer does not advance the sequence`

### M37（capture と `learnerSnapshotMutex_` の分離）

2 箇所の置換パターンはそれぞれ一致数 1 であることを事前に確認した。

- `C09S7ProducerContractTests`: `[FAIL] RB-50 r2: the capture happens outside learnerSnapshotMutex_`
- `AudioEngineHarness`: `[FAIL] R2-4 the publish lock is acquirable during the capture`、
  `[FAIL] R2-4 the publish lock is not held for the duration of the capture`

### M38（capture 中に開始された停止の検出）

- `AudioEngineHarness`: `[FAIL] R2-6 the old session id is not published`、
  `[FAIL] R2-6 the state captured during the stop is not published`、
  `[FAIL] R2-6 the old state is not published`

## 4. 注入前後・復元後の SHA-256

対象はすべて `src/audioengine/AudioEngine.CtorDtor.cpp`。

| 変異 | 注入前 | 注入後 | 復元後 | 復元一致 |
|---|---|---|---|---|
| M29 | `480f1d62…7083da` | `cc351e62…fcb2d7` | `480f1d62…7083da` | 一致 |
| M32 | `480f1d62…7083da` | `aed3b79e…50d8ce` | `480f1d62…7083da` | 一致 |
| M33 | `480f1d62…7083da` | `9714618e…fa5ae8` | `480f1d62…7083da` | 一致 |
| M37 | `480f1d62…7083da` | `9b44b083…b0c7f7` | `480f1d62…7083da` | 一致 |
| M38 | `480f1d62…7083da` | `c7c78a13…f7dcb8` | `480f1d62…7083da` | 一致 |

完全な値は `evidence/result_M29.json` 〜 `result_M38.json` に記録した。
復元後に全ターゲットを再ビルドし（rc=0、`ninja: no work to do` を確認）、
変異版のバイナリを残していない。

## 5. r4c 関連ファイルの調査結果（読み取り専用）

対象: `c09s7_mutation_r4c.py`、`mut_r4c.log`、`mut_r4c_rerun.log`、
および `c09s7_mutation_backup_r4c/`。

| # | 調査項目 | 結果 |
|---|---|---|
| 1 | 「r4c」の名称と r4b との関係 | r4b 作業中に作成した**作業用バッチ名**。承認された「r4c 工程」ではない。最初は M49/M50 用で、後に M43/M44・M51・M52・M45 を追加した。名称はファイル名だけのもので、r4b の正式な版数ではない |
| 2 | 実際に実行した変異 ID | M49・M50（`mut_r4c.log`）、M49・M50（`mut_r4c_rerun.log`）、M43・M44（`mut_r43_44.log`）、M51（`mut_m51.log`）、M52（`mut_m52.log`）、M45（`mut_m45.log`） |
| 3 | 注入・ビルド・テスト・復元の記録 | ログには **ID・判定・FAIL 行のみ**。時刻、ビルドログ、テスト終了コード、復元の記録は無い。復元はドライバの `assert` で行われたが、ログには残っていない |
| 4 | 実行対象ソースの SHA-256 | **記録されていない**。バックアップ `M49_AudioEngine.CtorDtor.cpp` と `M45_NoiseShaperLearner.cpp` は現在のソースと SHA-256 が一致する（`480f1d62…` / `db52cd0f…`）。これは「復元点が現在の内容と同一」であることの確認であり、各実行時点のソースを独立に記録したものではない |
| 5 | 実行時点の製品・テストバイナリの識別情報 | **記録されていない**。ビルドログも保存されていない |
| 6 | ログと results.json の整合性 | `c09s7_mutation_backup_r4c/results.json` は**ドライバ実行ごとに上書き**される。現在は最後の M45 の 1 件のみ。ログの判定（M49 KILLED / M50 SURVIVED / M43 KILLED / M44 SURVIVED / M51 SURVIVED / M52 KILLED / M45 KILLED）は r4b 報告と一致するが、results.json は全履歴を保持していない |
| 7 | r4b の正式証跡と参考資料の区別 | 下記のとおり |

**r4b の正式証跡に含める結果**:

- M49 KILLED（RMW→load。今回の必須変異）
- M52 KILLED（b2/b3 の両側削除。M44/M51 の等価性の証明）
- M43 / M45 / M46 / M47 の KILLED（M26〜M48 との整合の再実行）
- M1 の 29〜30 µs 標本と median/p95 = 1 µs、および単独実行 9 回中 2 回 FAIL
- `C09S7RollbackTests` 531 / `C09S7StructuralTests` 194 / `C09S7ProducerContractTests` 231 checks
- 製品バイナリの文字列スキャン結果

**参考資料にとどめる結果**:

- M50 SURVIVED（等価変異。必須の検査ではない）
- `mut_r4c_rerun.log` は `mut_r4c.log` とバイト単位で同一（再実行の重複記録）
- 「r4c」という名称、現在の `c09s7_mutation_r4c.py`（M45 追加後の版。実行時点の版ではない）
- 上書きされた `results.json`

**限界の明記**: これらのログは時刻・ソース SHA-256・バイナリ識別子を持たないため、
「どのバイナリで実行したか」を独立に証明しない。r4b 報告の判定は、ドライバの
復元 `assert`、現在のツリーの SHA-256、および再実行した M29/M32/M33/M37/M38 の
結果と併せて読む必要がある。**r4c を「完了した工程」としては扱わない。**

## 6. M1 静穏環境での再測定

### 6.1 条件

| 項目 | 値 |
|---|---|
| 日時 | 2026-12-09 17:00 前後 |
| 論理 CPU | 16 |
| システム CPU 使用率 | 4.8〜9.1 %（5 標本の平均 6.8 %） |
| 実行中の主な CPU 消費 | `voicemeeterpro_x64` 0.8 s/5 s、`cua` 0.16〜0.44、`OpenChamber` 0.31、`msedgewebview2` 0.12〜0.22、`language_server` 0.09 |
| 当方の並走作業 | なし（測定中は他のビルド・テスト・測定を実行していない） |
| テスト | `build/Release/ISRSemanticValidationTests.exe`（SHA-256 `cafdeceda422bf8752366067cadf6f73b060aa7bc33b8a19f70cc89010b491e0`） |
| 測定条件 | 既存のまま（100 標本・最初の 10 を warmup・有効 n=90・max 20 µs） |
| 標本の除外 | なし（FAIL も除外しない） |

常駐アプリは停止していない。**「静穏」は、当方が並走作業をせず、CPU 使用率が
数 % の状態で測ったことを指す。** 特定プロセスの影響を排除した実験ではない。

### 6.2 結果（1 バッチ目・10 回）

| run | 判定 | max | median | p95 | warmup max |
|---|---|---|---|---|---|
| 1 | PASS | 8 | 1 | 1 | 1 |
| 2 | PASS | 5 | 1 | 1 | 18 |
| 3 | PASS | 1 | 1 | 1 | 1 |
| 4 | PASS | 13 | 1 | 1 | 16 |
| 5 | PASS | 1 | 1 | 1 | 1 |
| 6 | PASS | 2 | 1 | 1 | 1 |
| 7 | PASS | 18 | 1 | 1 | 1 |
| 8 | PASS | 1 | 1 | 1 | 1 |
| 9 | PASS | 2 | 1 | 1 | 1 |
| 10 | PASS | 3 | 1 | 1 | 13 |

### 6.3 結果（2 バッチ目・10 回）

| run | 判定 | max | median | p95 | warmup max |
|---|---|---|---|---|---|
| 1 | PASS | 1 | 1 | 1 | 1 |
| 2 | PASS | 7 | 1 | 1 | 1 |
| 3 | PASS | 1 | 1 | 1 | 1 |
| 4 | PASS | 1 | 1 | 1 | 1 |
| 5 | PASS | 1 | 1 | 1 | 1 |
| 6 | PASS | 2 | 1 | 1 | 1 |
| 7 | PASS | 13 | 1 | 1 | 1 |
| 8 | PASS | 13 | 1 | 1 | 1 |
| 9 | PASS | 1 | 1 | 1 | 1 |
| 10 | PASS | 13 | 1 | 1 | 1 |

**20 回すべて PASS、最大値の最大は 18 µs、median/p95 は全回 1 µs。**
20 µs を超える標本は発生しなかった。ただし、これは「この条件で 20 回連続 PASS した」
という記録であり、**再現可能な達成の認定ではない**（以前の 29〜30 µs の記録は残す）。
全体 CTest 10 回は、Owner の指示どおり、この結果を見たうえでの判断に委ねる。

## 7. 実施後の Git 状態

| 項目 | 値（2026-12-09 16:58） |
|---|---|
| HEAD | `c4a3397ad9dd15c16a02b57d28612fbcf1562584`（不変） |
| branch | `impl/p0-20261129` |
| staged | 0 件 |
| `git status --short` | 200 行（` M` 62 / `??` 138）。実施前 199 行との差は、本報告書を置いた新規未追跡ディレクトリ `doc/work113/20261209-1650_段階10残検証/` の 1 行のみ。既存の変更・未追跡ファイルは不変 |
| `git diff --check` | rc=0 |
| 対象ファイル SHA-256 | `480f1d62…7083da`（実施前と一致） |
| 復元後の再ビルド | rc=0、`ninja: no work to do` |
| 残存プロセス | watchdog・変異ドライバとも残っていない |

## 8. 未達・未着手事項

| 項目 | 状態 | 区分 |
|---|---|---|
| 全体 CTest 10/10 | 未達（最良 9/10、5 セット 23 回で 18 PASS / 5 FAIL） | **未達**。静穏環境での再実施は未実施 |
| M1 20 µs の再現可能な達成認定 | 未認定（静穏条件で 20/20 PASS、最大 18 µs。以前の 29〜30 µs は残存） | **未認定** |
| TSan 代替 | r4 で実施（動的検出ではない） | 追加検証は未着手 |
| RB-56 E | PASS（dtor 経路） | 既存証拠で足りる |
| RB-56 J | 部分実施（プロセス終了時の最終回収は直接観測できない） | 追加検証が必要 |
| RB-50 B | PASS（3 スレッド × 200 回） | 既存証拠で足りる |
| `timerCallback` 50 ms（計3） | 実施（max 8 / 3 / 2 µs） | 既存証拠で足りる |
| 計2（停止反映遅延） | 実施（max 6345 / 6094 / 6295 µs） | 既存証拠で足りる |
| 計4（`sessionMutex` 保持時間） | 実施（n=10 max=1 µs、I/O 0 %。前提を訂正済み） | 既存証拠で足りる |

## 9. 次工程に必要な Owner 判断事項

1. 静穏条件の M1 20/20 PASS（最大 18 µs）を、20 µs 契約の再現性認定にどう反映するか。
2. 全体 CTest 10 回を静穏環境で再実施するか（本報告では未実施）。
3. r4c 証跡の限界（時刻・ソース SHA・バイナリ識別子なし）を正式証跡として
   受け入れるか、参考資料に限定するか。
4. RB-56 J（プロセス終了時の最終回収）を追加計測するか、構造（RB-56 A）で足りるか。
5. TSan 本来の動的検出を追加で要求するか（現状は代替検証のみ）。

## 10. 事実と解釈の区別

- **実測・実ログで確認した事実**: 5 変異の KILLED、復元 5/5 の SHA-256 一致、
  実施前後の Git 状態の同一、M1 20 回の各数値、各テストの FAIL 名、
  ログに時刻・SHA・バイナリ識別子が無いこと、`results.json` が最後の 1 件のみであること。
- **推定・解釈**: M1 の以前の 29〜30 µs が環境外乱であること（分布は整合するが、
  原因プロセスは未確定）、r4c の各実行が現在のソース内容に対して行われたこと
  （バックアップと現在の SHA-256 の一致からの推定であり、実行時点の記録ではない）。

## 11. 証跡の保存先

- 本報告書: `doc/work113/20261209-1650_段階10残検証/report.md`
- 証跡: 同 `evidence/`（16 ファイル）
  - `result_M29.json` 〜 `result_M38.json`（注入前後・復元の SHA-256、ビルド、テスト結果）
  - `c09s7_reinject_safe.py` / `c09s7_restore_watchdog.py`（安全な再注入の実装）
  - `m1-quiet-remeasure.json`（M1 20 回の各数値と環境）
  - r4c 関連: `c09s7_mutation_r4c.py`、`mut_r4c.log`、`mut_r4c_rerun.log`、
    `mut_r43_44.log`、`mut_m51.log`、`mut_m52.log`、`mut_m45.log`、
    `mut_backup_results.json`
- Dropbox: `/ConvoPeq/work113/20261209-1650_段階10残検証`（17 ファイル。
  アップロード後に全 17 を取得し直し、SHA-256 の一致を確認）
