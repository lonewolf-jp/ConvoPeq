# Phase B 開始前の判断資料

分類 B の 4 項目（テストログ、第三者再実行、hard-link fallback、M-4）を、事実・リスク・案の順に整理した。結論は「4 項目とも Phase B を止める理由にならない」。ただし、計測バイナリの退避と単一起動の統制は開始前に必要である。

| 項目 | 値 |
|---|---|
| 作業日時 | 2026-12-02 22:00 |
| 対象 | `doc/work113/20261202-0053_キャンペ3/` の R8 実装と記録 |
| Phase B | 未実施（80 回測定、`campaign3.csv` の正式生成を含む） |
| push / main merge | していない |
| R8 実装コード | 変更していない |

本書は R8 報告書 `r8-reaudit-response.md` §9.7 の分類 B を、Owner が受容判断できる形に展開した独立文書である。R8 報告書は書き換えていない。

## 0. 結論

| 項目 | 推奨 | Phase B への影響 |
|---|---|---|
| テストログ（B-1） | 案 A: 18 ファイルをコミットする | なし |
| 第三者再実行（B-2） | 案 B: Phase B 完了後・最終承認前に実施する | なし |
| hard-link fallback（B-3） | 案 A: 既知の制約として受容する | なし（Phase B では発火しない） |
| M-4（B-5） | 案 A: ヘッダ単体測定として受容する | なし |
| 追加: バイナリ退避 | 開始前に複数コピーを作る | 必須 |
| 追加: 単一起動 | 開始前と終了後に確認する | 必須 |

開始前に必要なのは、次の 3 点である。

1. 計測バイナリ `adff800327e322b7…` を複数箇所へ退避し、SHA-256 を再確認する。
2. 測定中に `ConvoPeq.exe` が 1 プロセスだけであることを開始前・終了後に確認する。
3. 判定が UNDECIDED でも実装の失敗としないことを、Owner と合意する。

判定ゲートは reference 自身でも UNDECIDED になるため、PASS を必須としない合意が要る（§7.2）。

## 1. Git 状態 — 開始時 HEAD は f70e9033、作業対象の変更は本書と再実行ログだけ

| 項目 | 値 |
|---|---|
| branch | `impl/p0-20261129` |
| 作業開始 HEAD | `f70e9033` |
| upstream | `gh/impl/p0-20261129` @ `27f838cf` |
| ahead / behind | 60 / 0 |
| tracked の既存変更 | 5 件（`.github/scripts` 3、`config/publication_manifest.json`、`opencode.json`） |
| untracked | 89 件（作業開始時は 88 件。本書のフォルダで 1 件増えた） |
| 本書のコミット | §13 |

`f70e9033` は履歴に含まれる。既存の tracked 5 件は作業前から変更されており、本書の作業では触れていない。`git reset`、`clean`、強制 `checkout`、`stash` は使っていない。

作業終了時も tracked 5 件は作業前のままで、push と main merge はしていない。untracked は 88 件に戻り、本書のフォルダは追跡済みになった。作業終了時の HEAD と ahead は `git log -1 --oneline` と `git status -sb` で確認できる。

## 2. Phase A 承認 — 列挙 13 項目の全量確定であり、原文不在は残る

Phase A の承認は、B-14〜B-17 の原文が見つかったことによる解消ではない。Owner が「列挙 13 項目が全量である」と判断し、監査範囲を確定したことによる解消である。原文は現在も無い。この性質は R8 報告書 §9.7 の分類 A に記録されており、本書でも覆さない。

分類 B は、その承認の外側に残ったリスクである。承認を妨げないが、記録として消さない。今回の 4 項目は次の対応になる。

| ID | R8 §9.7 の内容 | 本書の扱い |
|---|---|---|
| B-1 | `test-logs/` が Git 未追跡 | §3 |
| B-2 | 第三者による独立再実行が未実施 | §4 |
| B-3 | hard-link 非対応時の公開が非アトミック | §5 |
| B-5 | M-4 が計測ヘッダ単体の測定 | §6 |

B-4（Windows ACL を読み取り専用で評価しない）は、`--run` 開始時のプローブで検出する契約であり、今回の比較対象外とした。

R8 報告書 §9.2b は、B-14〜B-17 の原文をリポジトリ全体、全履歴、キャンペーン 3 ディレクトリ、Issue #252、一時ファイル、過去のセッション索引の 6 経路で探し、いずれにも存在しないことを記録している。`CMakeLists.txt` と `src/` の B-14〜B-17 は別系統であり、本監査とは無関係である。§9.5 は、Phase B が未実施で、Phase A の承認が Phase B の開始を含まないことを記録している。本書はこの 2 点を変更しない。

## 3. テストログ — 18 ファイルは現存し、18/18 がハッシュ一致。全件コミット（案 A）を推す

### 3.1 事実確認

| 項目 | 実測 |
|---|---|
| ファイル数 | 18 |
| 合計サイズ | 105,252 B |
| 内訳 | 直下の 7 スイートログ + `summary.json`、`round-r7-72561b80/` の 7 ログ + `summary.json`、`smoke/` の 2 ファイル |
| 現存 | 18/18 存在 |
| `environment.json` との照合 | 18/18 が `sha256` と `bytes` に一致 |
| ケース数 | 131 + 56 + 111 + 31 + 108 + 28 + 23 = 488 |
| ログの内容 | 各ログに command、cwd、elapsed、rc、ケースごとの PASS/FAIL がある |
| `summary.json` との対応 | ケース数と rc が一致する。`started` は `recorded_at` と suite ごとに数秒ずれるだけで、矛盾ではない |
| 秘密情報・ユーザー名 | `C:\Users`、`USERNAME`、`COMPUTERNAME`、`APPDATA` の出現なし |
| 現在の `environment.json` | 12,255 B、SHA-256 `72dd4ee24018735d…` |

R8 報告書 §9.7 は `environment.json` の SHA-256 を `1ef3f6285cac8d00…`（8,896 B）と記載している。現在の値はこれと一致しない。`environment.json` は Phase A 承認の反映後に再生成されており、R8 の記載はその前の時点の値である。ファイルの中身と 18 ログの対応は現在も 18/18 で一致しているため、記録の不整合ではなく、記載時点の違いである。R8 報告書を書き換える場合は、この 1 行の訂正が必要になる。

ログとテスト実行の対応は、次の 3 点で確認した。

1. 各ログの先頭に command、cwd、elapsed、rc があり、`summary.json` の suite 名・ケース数・rc と一致する。
2. ケース数の合計が 131 + 56 + 111 + 31 + 108 + 28 + 23 = 488 で、R8 の記録と一致する。
3. `started` は `summary.json` の `recorded_at` と suite ごとに数秒ずれるが、実行順と所要時間の範囲に収まる。矛盾ではない。

外部保管の現状は、fixtures 3 ファイルが Dropbox の控えと SHA-256 一致することを確認済みである。テストログ 18 ファイルの外部控えは、今回の作業では確認していない。`environment.json` のハッシュは、ログ本体が手元にある場合の完全性検査には使えるが、ログ本体を復元する手段にはならない。

コミットした場合のバイト列を、一時インデックスで実際に確かめた。

| 結果 | ファイル |
|---|---|
| 作業ツリーと blob が一致（17 ファイル） | `summary.json` 2 件、`.log` 15 件 |
| blob が変わる（1 ファイル） | `smoke/e2-trace.txt`（1,504 B → 1,459 B） |

`.gitattributes` の `*.txt text eol=lf`（17 行目）により、CRLF の 45 バイトが LF に正規化される。45 という数は、この trace に記録された mark の数と一致する。

`.log` は `.gitignore` の `*.log`（38 行目）で無視されるため、`git add -f` か除外規則の追加が要る。ルートの `.gitattributes` 末尾に `doc/work113/20261202-0053_キャンペ3/test-logs/** -text` を追加すれば、18/18 の blob が作業ツリーと一致することをスクラッチリポジトリで確認した。`.gitignore` の否定規則 `!doc/work113/20261202-0053_キャンペ3/test-logs/**/*.log` も機能するが、`git add -f` の方が変更範囲は小さい。

### 3.2 三案の比較

| 案 | 内容 | 監査証拠の再現性 | リポジトリへの影響 | 保守性 |
|---|---|---|---|---|
| A | 18 ファイルをすべて Git にコミット | 最も高い。コミットとログが一体になり、第三者は clone だけで 488 ケースの内訳を検証できる | 105 KB 増える。`.log` 15 件は `git add -f`、`e2-trace.txt` は `-text` 規則が要る | 高い。Git の履歴・バックアップに乗り、特別な外部ストアが不要 |
| B | Git に含めず、Dropbox など別の保管場所に置き、ハッシュで完全性を検証 | 外部ストアに依存する。ハッシュは「持っているファイルが正しい」ことしか示さず、ファイルの存在・取得可能性を保証しない | 0 B | 外部ストアの保持期間・権限・監査ログを別に管理する必要がある。コミットとログの対応が切れる |
| C | 重要なログだけ Git に保存し、残りは別保管とする | 部分点。Git にある分は再現できるが、「重要」の境界を説明する必要がある | A より小さい（対象次第） | 2 つの保管先を突き合わせる運用が増える。`environment.json` の 18 件との対応表が要る |

A の短所は、`.log` が `.gitignore` の `*.log` に一致するため `git add -f` が要る点と、`smoke/e2-trace.txt` が `*.txt text eol=lf` で 1,504 B から 1,459 B に正規化される点である。どちらも一度のコミットで解消できる。`-text` 規則を入れれば、18/18 のハッシュをコミット後も保てる。

B の利点はリポジトリを増やさないことだが、第三者がログを取得するには外部ストアへのアクセスが必要になる。ハッシュだけではログ本体を復元できない。外部ストアの保持期間が切れると、`environment.json` のハッシュは検証対象を失う。

C は、例えば「現在の 7 スイートログ + `summary.json` + `smoke` を Git、`round-r7` の 8 ファイルを外部」に分ける案が考えられる。ただし、`round-r7` も R7 の証拠であり、どちらが重要かは読み手の目的で変わる。分割の基準を文書で固定しないと、後から「なぜこのログだけ Git にあるのか」を説明できない。

### 3.3 推奨

案 A を推す。理由は 3 点ある。

1. 105 KB はリポジトリの規模に対して小さく、ログに秘密情報もない。
2. ログとコミットが一体になるため、第三者は clone だけで 488 ケースの内訳を検証できる。B の外部ストアは、コミットとの対応を別に管理する必要がある。
3. `-text` 規則を入れれば 18/18 のハッシュを保てる。`git add -f` は 15 ファイルの一度きりの操作で済む。

実装時の注意は 3 点ある。

1. `test-logs/** -text` を `.gitattributes` に追加し、18/18 の blob を作業ツリーと一致させる。これをしないと `smoke/e2-trace.txt` だけハッシュが変わる。
2. `.log` は `git add -f` で追加する。`test-logs` 以外の `test-*-sandbox/` はコミットしない。
3. `environment.json` は再生成しない。`git.test_logs_committed=false` は生成時点のスナップショットであり、コミット後に書き換えると記録の意味が変わる。コミットメッセージに「ログ追加時点の `environment.json` は未追跡を記録している」と残せば足りる。

## 4. 第三者再実行 — Phase B を待たせず、完了後の最終承認前に置く

### 4.1 事実

第三者が実行するために何が必要かを、実際に確かめた。

| 項目 | 実測 |
|---|---|
| Python | 3.15.2 |
| 外部依存 | 標準ライブラリのみ |
| cwd 依存 | なし（`%TEMP%` から `test_abnormal_exit.py` を実行して 23 ケース、失敗 0） |
| 計測バイナリ | テストスイートの実行には、ファイルが存在すればよい。中身は不要（MZ + 1 KB のスタブで 488 ケース、失敗 0） |
| fixtures | 3 ファイルが必要。Dropbox の控えと SHA-256 が一致（`a101915f8ae34a1b` / `af93fe777ff9ef59` / `556068237729cb42`） |
| g++ | あると 488 ケース。無いと 124 ケース、2 失敗（`A-05` と `M-4` のコンパイル検査） |
| 設定 | `settings.json` の `exe` と `fixtures_dir` は作者環境のパスである。第三者は自分のパスに直したコピーを使う |
| テストログ | 18 ファイルは未追跡。案 A を選ばない場合は、第三者がログ本体を取得するには別途の外部ストアが必要になる |

コードの HEAD `f70e9033` で 7 スイートを再実行し、488 ケース、失敗 0 を確認した（9.9 / 2.0 / 16.7 / 6.8 / 16.4 / 0.7 / 5.7 秒、合計 58.2 秒）。ログは `doc/work113/20261202-2200_PhaseB準備/test-run-phase-b-prep-20261202.txt`（47,260 B、SHA-256 `8d3e67e04449c2d8…`）に保存した。この再実行の前後で、既存 18 ログのハッシュは 18/18 変わっていない。

### 4.2 確認できること・できないこと

| 区分 | 内容 |
|---|---|
| 確認できる | 7 スイートが別の Python 環境で 488 ケース走ること。cwd に依存しないこと。標準ライブラリだけで動くこと。設定のパスを差し替えてもテストが成立すること。g++ の有無で 488 か 124/2 に変わること |
| 条件付きで確認できる | スタブ exe（MZ + 1 KB）でも 488 ケースが通ること。これはテストが exe の中身に依存しない範囲の確認であり、実バイナリの動作確認ではない |
| 確認できない | 別 OS・別 Python バージョンでの挙動。NTFS 以外のファイルシステム。Windows の ACL・Job Object・hard link の実装差。実バイナリ（48 MB）の動作。測定ハードウェアの性能・熱・負荷。実運用の同時実行 |
| 確認できない（重要） | Phase B の測定値そのものの妥当性。第三者再実行はテストスイートの再実行であり、80-run campaign の再測定ではない |

### 4.3 二案の比較

| 案 | 内容 | メリット | デメリット | Phase B への影響 |
|---|---|---|---|---|
| A | Phase B 開始前に第三者再実行を必須とする | 環境依存の欠陥を測定前に見つけられる | 第三者の Python・g++・fixtures の準備を待つ。Phase B は同じ機械で行うため、測定環境の独立性は上がらない | 開始が遅れる |
| B | Phase B 完了後、最終承認前に実施する | Phase B を止めない。同じ commit とスクリプトを第三者も検証できる。修正が必要でも Phase B は約 4 分で再実行できる | 手法そのものの欠陥が後から見つかると、測定のやり直しになる | なし |

第三者再実行を必須としない場合に残るリスクは、別環境でのパス・依存・OS 差の見落としである。ただし、スクリプトは標準ライブラリのみで cwd 非依存を実測しており、リスクは限定的である。未実施の第三者再実行を、実施済みとして扱わない。

### 4.4 推奨

案 B を推す。測定は 80 回で約 4 分であり、第三者再実行を待たせる理由が弱い。第三者の価値は「別の環境でスクリプトが動くこと」の確認にあり、測定対象の機械を変えることではない。最終承認の直前でも間に合う。

## 5. hard-link fallback — Phase B では発火しない。受容が妥当

### 5.1 実装と実測

`campaign3.py` の `_publish_exclusive()` は、一時ファイルを最終名へ公開するときに `os.link` を使う。`FileExistsError` は「測定中に出力 CSV が現れた」として `SettingsError` にする。その他の `OSError` では、`O_EXCL` で最終名を開き、1 MiB ずつコピーし、`flush`、`fsync`、`close` の順で書く。既存ファイルは上書きしない。

強制的に fallback を動かし、コピー中にプロセスを強制終了した。最終名には 36,000,000 B の試験 CSV のうち 4,194,304 B が残った。この部分ファイルを `validate_csv` と `verify_provenance` に通すと、次の結果になった。

| 検査 | 結果 |
|---|---|
| 行数・列数の切断 | 拒否する |
| 最終フィールド `wall_s` 内の 1〜2 文字の欠け | 受理する |
| `verify_provenance` | 終了コード 0 で受理する |
| `judge_campaign3.py` | `wall_s` を読まないため影響しない |

全パス（exe、fixtures、work、out、appdata）は C: の NTFS 上にあり、hard link が成立することを実測した。したがって fallback は Phase B では発火しない。

同時実行の試験では、2 プロセスが同じ一時ファイルに書いた場合、公開 CSV に両プロセスの行が混在した（`wall_s` 0.5 秒が 33 行、9.5 秒が 47 行）。`validate_csv`、`verify_provenance`、`judge` のすべてがこの CSV を受理した。`run_id` は `campaign_id` 固定であり、混在を検出できない。これは fallback の欠陥ではなく、単一起動の統制漏れである（§7.1）。

### 5.1a 実装と環境の 7 論点

| 論点 | 確認結果 |
|---|---|
| hard-link を使用する条件 | `os.link(tmp, out)`。tmp と out は同じディレクトリ（同じボリューム）。NTFS では成立する。既存の out があると `FileExistsError` |
| fallback に移行する条件 | `os.link` が `FileExistsError` 以外の `OSError` を返した場合（FAT/exFAT、ネットワーク共有、権限、AV など） |
| fallback のファイル操作 | `O_EXCL` で最終名を作り、1 MiB ずつコピーし、`flush`、`fsync`、`close`。既存ファイルは上書きしない |
| fallback 中の異常終了 | 最終名に 0〜N バイトの部分ファイルが残る。36,000,000 B の試験では 4,194,304 B が残った。`validate_csv` は行数・列数の切断を拒否するが、最終 `wall_s` の 1〜2 文字欠けは受理する。`verify_provenance` も rc=0 |
| 同時実行時の不完全ファイル | 2 プロセスが同じ tmp に書くと、公開 CSV に両者の行が混在する（33 行 + 47 行）。`validate_csv`、`verify_provenance`、`judge` のすべてが受理した |
| 既存ファイルの上書き | しない。`os.link` は既存宛先に `FileExistsError`、fallback は `O_EXCL` で失敗する |
| NTFS 以外・別環境の制約 | FAT/exFAT は hard link 不可で fallback。ネットワーク共有は SMB の実装依存。別ボリューム間は hard link 不可（tmp と out は同じディレクトリなので該当しない）。ACL は `--run` のプローブで検出する |


### 5.2 三案の比較

| 案 | 内容 | 長所 | 短所 | Phase B への影響 |
|---|---|---|---|---|
| A | 既知の制約として受容 | コード変更なし。Phase A のバイナリとスクリプトの同一性を保てる。Phase B では発火しない | NTFS 以外では公開が非アトミックのまま | なし |
| B | 公開方式を改善する（`os.rename` で原子的に公開し、一時名をプロセス固有にする） | 最終名が部分ファイルになる窓を閉じられる。Windows では既存宛先に `FileExistsError` を返すため排他性も保てる | コードとテストの変更が要る。`environment.json` のスクリプトハッシュも変わる。Phase B 前に新しい記録を作る必要がある | 実装すると Phase B が遅れる |
| C | fallback を廃止し、hard link 不能なら測定を中止する | 非対応環境で黙って非アトミックに書かない | 非対応環境をすべて拒否する。コード変更が要る。Phase B では発火しないため利益がない | 実装すると Phase B が遅れる |

### 5.3 推奨

案 A を推す。実行環境は NTFS で、fallback は発火しない。改善するなら案 B が筋が良い。`os.link` の代わりに `os.rename` を使い、一時名を `out + ".tmp." + str(os.getpid())` にすれば、混在の窓も狭くなる。ただし、これは Phase B の後で、独立した変更とテストとして扱う。

追加テストを置くなら、次の 4 つで十分である。

1. fallback を強制し、コピー量 0%、50%、100% でプロセスを強制終了して、最終名の状態を記録する。
2. 2 プロセス同時実行で、tmp がプロセス固有になった後、片方だけが公開され、行が混在しないことを確認する。
3. exFAT の VHD を作り、hard link 失敗から fallback へ入る経路を通す。
4. ACL で書込みを拒否し、`--run` のプローブが停止することを確認する。

## 6. M-4 — ヘッダ単体の数値として受容し、0.29 ms を実測値として扱わない

### 6.1 実測と 0.29 ms の意味

| 項目 | 値 | 測定対象・方法 |
|---|---|---|
| instrument 対象の anchor | 43 | `instrument_c3.py` の定義 |
| `m236::mark` の呼び出し地点 | 55 | ソース走査 |
| trace に現れた mark | 45 | `smoke/e2-trace.txt` の mark 行 |
| S2 内の mark | 39 | 同上 |
| S2 区間 | 570.853 ms | QPC 10 MHz、`s2_end - s2_begin` |
| S2 の CPU 時間 | 312.5 ms | trace の CPU 列 |
| seq ベンチ（5 回） | 422〜487 ns | ヘッダ単体 |
| 8 スレッド競合ベンチ（5 回） | 7,262〜9,741 ns | ヘッダ単体 |
| 39 mark の追加コスト | 0.29 ms（R7）/ 0.27 ms（R8） | **乗算のみ。実測ではない**。39 × 7,550 ns / 39 × 7,005 ns |
| `GetThreadTimes` をスタブした seq | 425 → 105 ns | ヘッダ単体 |

0.29 ms は、8 スレッド競合の単発値 7,550 ns に S2 内の 39 mark を掛けた値である。S2 で観測された追加コストではない。単一スレッドの実測値 約 320 ns/mark から換算すると 39 × 約 320 ns ≈ 12.5 µs であり、S2 の 570.853 ms に対して 0.002% 程度である。0.29 ms と単一スレッドの実測値は約 23 倍離れている。0.29 ms は「全 mark が競合した場合の上限見積もり」として扱うのが正しい。
「最大競合時間 0.29 ms」という表現は、39 mark 分の合計を最大競合時間と呼んでいるなら誤りである。最大競合時間は 1 mark あたり 7,550 ns であり、0.29 ms はそれを 39 倍した上限見積もりである。

R7 が報告した 425 ns と 7,550 ns（または 439 ns と 7,005 ns）は、この範囲に入る単発値である。ばらつく値であり、再現しない数字ではない。

trace の CPU 列は単調増加で、減少は無い。45 個の mark は単一スレッド上で記録されている。8 スレッド競合の 7.5 µs は、実製品の経路で発生した数値ではない。

R7 の「システムコールは追加していない」という記述は誤りである。`mark()` は呼ばれるたびに `GetThreadTimes` を呼ぶ。スタブ実験で seq が 425 ns から 105 ns に下がったことが、その証拠である。

### 6.2 ヘッダ単体の測定で証明できる範囲

| 証明できる | 証明できない |
|---|---|
| この 1 台で、ヘッダ単体の seq が 422〜487 ns/mark である | 製品経路（`prepareToPlay`、音声スレッド、UI スレッド）で同じコストであること |
| 8 スレッドから同時に呼んだ場合、単発で 7,262〜9,741 ns/mark である | 実運用の負荷・競合で同じ値になること。分布も取っていない |
| S2 の 570.853 ms の中に 39 mark があり、単一スレッドで記録されている | 39 mark がすべて競合した場合の実測コスト。0.29 ms は乗算値である |
| `mark()` のコストの約 320 ns が `GetThreadTimes` である | 別の CPU・別の OS・別のビルドで同じ比率になること |
| 39 mark の単一スレッド換算は約 12.5 µs で、S2 の 0.002% 程度である | S2 ゲートの判定に影響しないこと（影響は小さいが見積もりである） |

既存の測定は、この表の 1 行目（ヘッダ単体）だけである。製品コードを含む同時実行と、実運用に近い負荷の 2 つは未測定である。

### 6.3 二案の比較

| 案 | 内容 | 長所 | 短所 | Phase B への影響 |
|---|---|---|---|---|
| A | ヘッダ単体の測定として受容し、R7 の記述を訂正する | コード変更なし。Phase B のバイナリを変えない。S2 への影響は小さい | 製品経路の同時実行コストは未測定のまま | なし |
| B | 製品経路での並行測定を追加する | B-5 を閉じられる | 追加の計測コードとビルドが要る。Phase B とは別バイナリになる。S2 への影響がゲート分解能未満なので、結論は変わらない見込み | 実装すると Phase B が遅れる |

B を選ぶ場合の測定案は次のとおり。

- 対象: `prepareToPlay`、音声スレッド、UI スレッドを含む製品経路で `mark()` を呼ぶ別ビルド。
- 条件: 8 スレッド同時、20 ラウンド × 4 条件。Phase B のバイナリとは分ける。
- 指標: mark あたりの median と p95、S2 区間、S2 CPU、スレッド ID、競合回数、wall time。
- 合格基準: p95 が S2 の 1% 未満、かつ S2 median の drift が 1% 未満。満たさない場合は原因を記録し、Phase B の判定とは分離する。

### 6.4 推奨

案 A を推す。M-4 の数値は「ヘッダを 8 スレッドから呼んだ場合のコスト」を示すものであり、製品経路の同時実行を測ったものではない。この区別を記録すれば足りる。R7 の「システムコールは追加していない」は、次のように訂正する必要がある。

> `mark()` は呼び出しごとに `GetThreadTimes` を呼ぶ。計測ヘッダはシステムコールを追加している。seq の 425 ns のうち約 320 ns がこの呼び出しである（スタブ実験: 425 → 105 ns）。

## 7. 新たに判明した 3 つのリスク

### 7.1 同時実行すると CSV が混在し、全ゲートが通る

2 プロセスが同じ `out_csv` と一時ファイルを共有すると、片方が `os.link` に勝っても、両者の行が 1 つの CSV に混在し得る。実測では 80 行のうち 33 行が 0.5 秒、47 行が 9.5 秒のプロセスの行になった。`validate_csv` は行数・列数・来歴・fixture 列を検査するが、同じ `run_id` の別プロセスが書いた行かどうかは区別できない。`verify_provenance` も同じ `run_id` なので区別できず、`judge` は `wall_s` を読まない。3 つとも通った。

測定では、開始前と終了後に `ConvoPeq.exe` が 1 プロセスであることを確認する。終了後は、CSV が 80 行、4 条件 × 20 回であることに加え、CLI ログの起動バナーが 80 個であることを数える。`SizeCappedFileLogger` は起動ごとにバナーを書くため、2 重起動があればバナーが 160 個になる。

### 7.2 判定ゲートは reference 自身でも UNDECIDED になる

`judge_campaign3.py` は、S2 の増分 `E2 - E0` に対して、drift が増分の 20% を超えると UNDECIDED にする（425 行目）。reference の増分は 9.8 ms、drift は 20.3 ms であり、閾値の約 2 ms を大きく超える。reference を自分自身と judge すると UNDECIDED になる。

reference の分布からリサンプルした試算では、PASS 2.1%、UNDECIDED 97.9%、FAIL 0% だった。Phase B の結果が UNDECIDED でも、実装の失敗を意味しない。測定条件を変えず、閾値も動かさないという原則を守るなら、UNDECIDED をそのまま記録するのが正しい。

開始前に「PASS を必須としない」ことを Owner と合意しておく必要がある。判定を PASS/FAIL の二値にしたければ、ゲートの再設計が別途必要になる。これは Phase B の結果を見てから閾値を動かす話ではない。

### 7.3 計測バイナリは 1 コピーしかなく、再ビルドで同一ハッシュにならない

| 項目 | 値 |
|---|---|
| パス | `C:\Users\user\AppData\Local\Temp\c3-build\ConvoPeq_artefacts\Release\ConvoPeq.exe` |
| サイズ | 48,205,824 B |
| SHA-256 | `adff800327e322b7…` |
| PE TimeDateStamp | `0x6b0fa3f4`（2026-12-02 04:52:04 UTC） |
| `/Brepro` | 無し |

ディスク全体を検索して、同一サイズのファイルはこの 1 個だけだった。Dropbox の `/ConvoPeq-236-s2-20261122/bin` は空で、控えは無い。PE のタイムスタンプが入り、`/Brepro` も無いため、同じソースから再ビルドしても同一ハッシュにはならない。このバイナリを失うと、Phase A の証拠と Phase B を接続できない（分類 C-1）。

開始前に、このファイルを 2 か所へコピーし、コピー後の SHA-256 を再確認する。リポジトリには置かない（`.exe` は無視され、公開リポジトリに 48 MB を入れる理由もない）。

## 8. 総合評価

| 項目 | 現状 | 主なリスク | 対応案 | 推奨案 | Owner判断が必要な事項 |
|---|---|---|---|---|---|
| テストログ | 18 ファイル、105,252 B、18/18 ハッシュ一致、未追跡 | 第三者がログ本体を取得できない。外部ストレージの保持期間に依存する | A 全件コミット / B 外部保管 / C 重要分のみコミット | A | コミット可否、`-text` 規則と `git add -f` の承認 |
| 第三者再実行 | 未実施。作者環境で 488/0 | 別環境のパス・依存・OS 差の見落とし | A Phase B 前 / B Phase B 後 | B | 実施時期と実施者 |
| hard-link fallback | `os.link`、失敗時は O_EXCL コピー。Phase B は NTFS | 非 NTFS で公開が非アトミック。部分ファイルが最終名に残る。同時実行で混在 | A 受容 / B 改善 / C 非対応環境を拒否 | A | 受容可否。改善を Phase B 後にするか |
| M-4 | ヘッダ単体、39 marks、0.29 ms は乗算値 | 製品経路の同時実行は未測定 | A 受容 / B 製品経路で追加測定 | A | 受容可否。R7 の記述訂正 |

### 8.1 4 区分

| 区分 | 事項 |
|---|---|
| Phase B 開始前に必須 | 計測バイナリの退避、単一起動の統制、CLI ログの初期化、`out_csv` 不在の確認、`--check` / `--dry-run`、UNDECIDED を許容する合意 |
| Owner のリスク受容で進められる | テストログの A/B/C、第三者再実行の B、fallback の A、M-4 の A |
| Phase B 実施中に確認 | プロセス数、CSV 行数、起動バナー数、drift、判定の UNDECIDED、`wall_s` の形式 |
| Phase B 完了後の追加検証 | 第三者再実行、ログのコミットまたは外部保管、fallback の改善、M-4 の製品経路測定、`environment.json` の R8 記載訂正 |

4 項目の A/B/C は、いずれも Owner のリスク受容で選べる。Phase B 開始前に必須なのは、選択の結果として生じる運用条件（バイナリ退避、単一起動、ログ初期化、UNDECIDED 合意）である。A を選ぶのは安全側だからではなく、105 KB・秘密情報なし・clone だけで検証できるためである。fallback と M-4 は Phase B で発火しない、または影響が小さいため受容する。

## 9. Owner に決めていただきたいこと

| No | 判断 | 選択肢 | 推奨 | 理由 |
|---|---|---|---|---|
| 1 | テストログの保存・コミット | A: 全件コミット / B: 外部保管 / C: 重要分のみコミット | A | 105 KB で、第三者が clone だけで検証できる。B は外部ストアへの依存が残る |
| 2 | 第三者再実行の時期 | A: Phase B 前 / B: Phase B 後・最終承認前 | B | Phase B は約 4 分で、待たせる理由が弱い |
| 3 | hard-link fallback | A: 受容 / B: 改善 / C: 非対応環境を拒否 | A | Phase B では発火しない。改善は Phase B 後に独立して行う |
| 4 | M-4 | A: 受容 / B: 製品経路で追加測定 | A | S2 への影響は小さく、0.29 ms は乗算値。R7 の記述だけ訂正する |
| 5 | UNDECIDED の扱い | A: 許容して記録 / B: ゲートを再設計してから実施 | A | reference 自身が UNDECIDED。閾値は測定後に動かさない |
| 6 | バイナリ退避 | A: 2 か所へコピー / B: 現状のまま | A | 消失すると Phase A と接続できない |

判断 1 と 2 は Phase B を止めない。判断 3 と 4 は「受容する」と決めれば終わる。判断 5 と 6 は Phase B の開始条件である。

## 10. Phase B の実施手順と準備状況

### 10.1 実行手順（既存バイナリを使う経路）

測定では、Phase A で使った instrumented バイナリをそのまま使う。再ビルドするとハッシュが変わり、C-1 を満たせない。`instrument_c3.py` を既に instrument 済みのツリーへ再適用すると、anchor が消費済みで失敗する（実測: 13 anchor が一致せず rc=1、書込みなし）。再ビルドする場合だけ、HEAD から新しいスクラッチツリーを作り、`--dry-run` → `--apply` → `build_instrumented.bat` の順に実行する。

```text
cd C:\VSC_Project\integ\ConvoPeq\doc\work113\20261202-0053_キャンペ3

# 0. 事前確認（プロセス、出力、ログ、ハッシュ、48 時間）
tasklist /FI "IMAGENAME eq ConvoPeq.exe"

# 1. 読み取り専用の検査
python campaign3.py --settings settings.json --check
python campaign3.py --settings settings.json --dry-run

# 2. 本番測定（単一起動。約 4 分）
python campaign3.py --settings settings.json --run

# 3. 来歴の記録（environment.json は上書きしない）
python record_environment.py --settings settings.json --out campaign3-environment.json

# 4. 来歴の照合
python verify_provenance.py --csv campaign3.csv --settings settings.json

# 5. 判定
python campaign3.py --settings settings.json --judge-only
```

コマンドの `python` は、この環境の Python 3.15.2（`C:\Python315\python.exe`）を指す。`--check` と `--dry-run` は読み取り専用で、ファイルを追加・変更しないことを実測した（終了コード 0、追加・変更 0）。`--judge-only` は `verify_inputs()` を通らないが、`judge_inputs()` で exe、campaign CSV、reference CSV、judge script、fixtures を検査する。来歴の照合を先に済ませる。

### 10.2 実行前提条件と設定ファイル

| 設定 | 値 | 意味 |
|---|---|---|
| `exe` | `%TEMP%\c3-build\...\ConvoPeq.exe` | 48,205,824 B、`adff800327e322b7…` |
| `fixtures_dir` | `%TEMP%\opencode\m24run\fixtures` | 3 ファイル、SHA-16 は `settings.json` の `fixtures` と一致 |
| `work_dir` | `doc/work113/20261202-0053_キャンペ3/raw` | 各 run の trace と CLI ログ |
| `out_csv` | `doc/work113/20261202-0053_キャンペ3/campaign3.csv` | 最終 CSV。存在すると `--run` は拒否する |
| `log_file` | `doc/work113/20261202-0053_キャンペ3/raw/campaign3_cli.log` | 80 run 分を追記する |
| `appdata_dir` | `doc/work113/20261202-0053_キャンペ3/appdata` | 条件ごとの fixtures を配置 |
| `rounds` | 20 | 4 条件 × 20 = 80 測定 |
| `exit_ms` | 1000 | 1 run の実行時間 |
| `timeout_seconds` | 120 | 1 run のタイムアウト |
| `reference_end` | 2026-11-23 04:50 | 48 時間ルールの基準 |
| `earliest_start` | 2026-11-25 04:50 | `reference_end` + 48 時間 |
| `reference_csv` | `doc/work113/20261122-1944_236ゲート改定/campaign236_c2.csv` | 81 行（ヘッダ + 80 行） |

`load_settings()` は `exe`、`fixtures_dir`、`work_dir`、`out_csv`、`log_file`、`appdata_dir`、`reference_csv` を必須にし、`rounds`、`exit_ms`、`timeout_seconds` の型と範囲を検査する。`fixtures` の値は 16 桁 hex でなければならない。

### 10.3 実行環境の確認方法

1. `tasklist /FI "IMAGENAME eq ConvoPeq.exe"` で 0 件を確認する。
2. `Get-FileHash` でバイナリと fixtures の SHA-256 を確認し、先頭 16 桁を `settings.json` の値と比較する。
3. `campaign3.py --check` で、入力の存在・ハッシュ・出力パスの不在・書込み権限・48 時間を確認する。
4. `campaign3.py --dry-run` で、実行コマンド、環境変数、fixtures、reference を表示する。ファイルは書かない。
5. 測定中にビルド、コピー、ウイルススキャン、他の `ConvoPeq.exe` を動かさない。
6. 電源・熱・バックグラウンド更新の有無を人手で確認する。

`--check` は読み取り専用の構造検査であり、Windows ACL の実書込みは `--run` のプローブで初めて分かる（R8 §9.7 の B-4）。`--check` が「書ける」と表示しても、`--run` で失敗する可能性は残る。

### 10.4 各 run の保存先

| 対象 | パス | 内容 |
|---|---|---|
| trace | `raw/c3_<cond>_rNN_pN.txt` | 1 run 分の QPC trace。run ごとに 1 ファイル、計 80 |
| fixtures | `appdata/device_settings.xml`、`learned_state.xml`、`noise_shaper_learn.xml` | 条件に応じて配置・削除 |
| CLI ログ | `raw/campaign3_cli.log` | 80 run 分を追記。起動ごとにバナー |
| 一時 CSV | `campaign3.csv.tmp` | 測定中の行を 1 行ごとに flush |
| 最終 CSV | `campaign3.csv` | 80 行、27 列。検証後に `os.link` で公開 |
| 来歴 | `campaign3-environment.json` | `record_environment.py --out` で新規作成 |
| 判定出力 | 標準出力・標準エラー | `judge_campaign3.py` の 7 項目 + 来歴 + 行 fixtures |

trace のファイル名は `c3_%s_r%02d_p%d.txt`（cond、round、pos）。同じスロットを再実行すると、`run_once()` が既存 trace を削除してから作り直す。CLI ログは削除しないため、再実行すると前回のバナーと行が残る。開始前に別名へ退避するか、削除する。

### 10.5 途中失敗・異常終了時の扱い

| 事象 | 挙動 |
|---|---|
| 測定中の例外（`SettingsError`、`OSError`、その他） | `campaign3.csv.incomplete.<timestamp>` に完了行を退避し、最終名は作らない。元の例外を再送出 |
| `KeyboardInterrupt` | 同上。`main()` が `STOP: interrupted` を出して rc=2 |
| `SettingsError` | rc=2。測定前の設定エラーも rc=2 |
| `OSError` | rc=2。ファイルシステムエラー |
| 既存の `.tmp` | `_stash_stale_tmp()` が `campaign3.csv.tmp.previous.<timestamp>` へ退避。退避できなければ停止 |
| 公開時の `FileExistsError` | `SettingsError` にし、完了行を `.incomplete` へ退避。上書きしない |
| 検証失敗 | 公開前に `validate_csv()` が拒否し、`.incomplete` へ退避 |

最終名 `campaign3.csv` は、`validate_csv()` を通り、`os.link`（または fallback）で公開された場合だけ存在する。途中失敗の部分行は最終名に残らない。

### 10.6 完了後の verify_provenance

```text
python verify_provenance.py --csv campaign3.csv --settings settings.json
```

確認する内容は、必須列の存在、`run_id`、`exe_sha`、`fixtures_sha`、条件ごとの行数（20 ずつ）、行ごとの `nsl_sha` / `ls_sha` / `ds_sha`、数値列の有限性、`wall_s` の範囲である。終了コードは 0（一致）、1（矛盾）、3（入力が読めない）。`--json` で機械可読な結果を出せる。

### 10.7 judge_campaign3 の実行

```text
python campaign3.py --settings settings.json --judge-only
```

`do_judge()` は `judge_campaign3.py` を次の引数で呼ぶ。

```text
python judge_campaign3.py <reference.csv> <campaign3.csv> \
  --expect-exe <sha16> --expect-fixtures <fingerprint> \
  --expect-run-id <campaign_id> --expect-rows 20
```

判定は 7 項目である。

1. S2 E2 median <= 600 ms（reference）
2. S2 E2 median <= 600 ms（campaign 3）
3. S2 IQR/median <= 30%（reference）
4. S2 IQR/median <= 30%（campaign 3）
5. reference と campaign の S2 E2 median の差 <= 10%
6. S4 E2 median <= 300 ms
7. S4 E2-E0 <= 150 ms

加えて、`run_id`、`exe_sha`、`fixtures_sha`、行ごとの fixtures を検査する。S2 の `E2-E0` は、drift が増分の 20% を超えると UNDECIDED、それ以外は `<= 300 ms` で判定する。400 ms ゲートは履歴として表示されるだけで、判定には使わない。

終了コードは 0（PASS）、1（FAIL）、2（UNDECIDED）、3（入力が使えない）。`campaign3.py --judge-only` はこの終了コードをそのまま返す。

### 10.8 最終結果の判定条件

| 条件 | 判定 |
|---|---|
| 7 項目がすべて PASS | PASS の候補 |
| いずれかが FAIL | FAIL（rc=1） |
| S2 E2-E0 の drift が増分の 20% 超 | UNDECIDED（rc=2） |
| 入力・列・数値・fixtures が不正 | 入力エラー（rc=3）。測定の FAIL ではない |
| 400 ms ゲート | 参考表示のみ。判定には使わない |

PASS は、7 項目と来歴・行 fixtures がすべて通り、UNDECIDED が 1 つも無い場合だけである。48 時間の分離は `campaign3.py` の `check_interval()` が `--run` の前に強制する。`judge_campaign3.py` は日付を検査せず、「2 days apart」を表示するだけである。

### 10.9 再実行時の証拠管理

1. `out_csv` は既存名を使わない。`campaign3-r2.csv` のような新しい名前にする。`--run` は既存の `out_csv` を拒否する。
2. `campaign_id` も新しい名前にする（例: `campaign3-20261202-r2`）。`run_id` は `campaign_id` 固定であり、同じ ID で再実行すると、混在した行を `run_id` で区別できない。
3. `record_environment.py --out` は必ず新しいファイル名にする。既存の `environment.json` を上書きしない。
4. `.incomplete` と `.tmp.previous` は削除せず、失敗の証拠として残す。
5. 再実行後は `verify_provenance.py` と `--judge-only` を新しい CSV に対して実行し、元の CSV と混ぜない。
6. バイナリと fixtures のハッシュが変わった場合は、その理由（再ビルド、fixtures の更新）を記録する。変わっていない場合は、同じ `exe_sha` / `fixtures_sha` で比較できる。

### 10.10 準備状況

| # | 項目 | 状態 | 判定 |
|---|---|---|---|
| 1 | 実行手順 | `--check` → `--dry-run` → `--run` → `record_environment` → `verify_provenance` → `--judge-only` を確認 | OK |
| 2 | 前提条件・設定 | `settings.json` の主要キーを確認。`out_csv` 不在、`log_file` 不在、`work_dir` / `appdata_dir` は空 | OK |
| 3 | 実行環境の確認 | バイナリと fixtures のハッシュ一致、`ConvoPeq.exe` のプロセス 0 件、`--check` / `--dry-run` は過去に rc=0 | OK（開始直前に再実行） |
| 4 | 各 run の保存先 | `raw/c3_*.txt`、`appdata/`、`campaign3_cli.log`、`campaign3.csv` | OK |
| 5 | 途中失敗・異常終了 | `.incomplete.<timestamp>`、`.tmp.previous`、rc=2、最終名を作らない | OK（実測済み） |
| 6 | `verify_provenance` | コマンドと検査項目を確認 | OK |
| 7 | `judge_campaign3` | 7 項目 + 来歴 + 行 fixtures + S2 drift を確認 | OK |
| 8 | 最終判定 | PASS / FAIL / UNDECIDED / 入力エラーの条件を確認 | OK（UNDECIDED の可能性は要注意） |
| 9 | 再実行の証拠管理 | 新しい `out_csv`、新しい `campaign_id`、新しい environment 記録 | OK |
| 10 | バイナリの退避 | `%TEMP%` に 1 コピーだけ | **未完了**（開始前に必須） |
| 11 | 単一起動の統制 | 開始前・終了後のプロセス確認を手順化 | OK（運用で実施） |
| 12 | 第三者再実行 | 未実施 | Phase B 後（B-2） |
| 13 | テストログのコミット | 未追跡 | Phase B 後（B-1） |

準備完了と言えるのは、10（バイナリ退避）を実施し、開始直前に 1〜3 を再確認した後である。

## 11. 変更ファイルと変更理由

| 種別 | パス | 理由 |
|---|---|---|
| 追加 | `doc/work113/20261202-2200_PhaseB準備/report.md` | 分類 B の 4 項目の比較、総合評価、Phase B の準備状況を 1 つの判断資料にまとめるため |
| 追加 | `doc/work113/20261202-2200_PhaseB準備/test-run-phase-b-prep-20261202.txt` | 現 HEAD で 488 ケース、失敗 0 を再確認した証拠を残すため |

変更していないものは次のとおり。

- R8 の実装コード（`campaign3.py`、`verify_provenance.py`、`judge_campaign3.py`、`instrument_c3.py`、`win_job.py`、テスト 7 本）
- `settings.json`、`environment.json`、既存の `test-logs/` 18 ファイル
- 作業前から変更されていた tracked 5 件
- `test-*-sandbox/` などの未追跡ディレクトリ

R8 報告書 `r8-reaudit-response.md` は書き換えていない。ログ、sandbox、バックアップは削除していない。push と main merge はしていない。

R8/R7 を書き換える場合の訂正候補は、次の 2 点である。今回はどちらも書き換えていない。

| 文書 | 箇所 | 現在の記載 | 訂正 | 理由 |
|---|---|---|---|---|
| R8 報告書 | §9.7 | `environment.json` は `1ef3f628…`（8,896 B） | `72dd4ee2…`（12,255 B） | Phase A 承認の反映後に再生成された |
| R7 報告 | M-4 | 「システムコールは追加していない」 | `mark()` は `GetThreadTimes` を呼ぶ | スタブ実験で seq が 425 → 105 ns |

## 12. 実施したテスト

| 内容 | 結果 |
|---|---|
| 7 スイートの再実行（コードの HEAD `f70e9033`） | 488 ケース、失敗 0（58.2 秒） |
| 既存 18 ログのハッシュ | 再実行の前後で 18/18 不変 |
| 18 ログの現存 | 18/18 存在し、`environment.json` の `sha256` と `bytes` に一致 |
| fixtures の Dropbox 控え | 3/3 が SHA-256 一致（`a101915f8ae34a1b` / `af93fe777ff9ef59` / `556068237729cb42`） |
| テストログの外部控え | 未確認（今回の作業では確認していない） |
| 計測バイナリを使わない再実行（MZ + 1 KB のスタブ、実 fixtures） | 488 ケース、失敗 0 |
| 計測バイナリのファイルが無い場合 | 4 スイートが `FileNotFoundError` で停止 |
| g++ が無い場合 | 124 ケース、2 失敗（`A-05`、`M-4`） |
| fallback の強制発火と強制終了 | 最終名に 4,194,304 B / 36,000,000 B の部分ファイル |
| 部分ファイルの検査 | `validate_csv` は `wall_s` の 1〜2 文字欠けを受理。`verify_provenance` は終了コード 0 |
| 2 プロセスの同時実行 | 80 行が混在（33 行 + 47 行）。3 つのゲートがすべて受理 |
| reference CSV の `--judge-only` | 終了コード 2（UNDECIDED）。来歴 4 項目は PASS |
| `record_environment.py --out` | 終了コード 0。既存 `environment.json` を変更しない |
| コミット時の blob 比較（一時インデックス） | 17/18 が一致。`smoke/e2-trace.txt` だけ 1,504 → 1,459 B |
| `.gitattributes` の `-text` 上書き | スクラッチリポジトリで blob と作業ツリーが一致 |
| `.gitignore` の否定規則 | スクラッチリポジトリで `!...*.log` が機能 |
| instrument 済みツリーへの再 dry-run | 終了コード 1、13 anchor が不一致、書込みなし |
| テストログの秘密情報走査 | `C:\Users`、`USERNAME`、`COMPUTERNAME`、`APPDATA` の出現なし |

`f70e9033` 以降のコミットは本書と再実行ログだけで、`src/` とキャンペーンスクリプトに差分はない。`git diff --stat f70e9033..HEAD -- src doc/work113/20261202-0053_キャンペ3` が空であることを確認した。

## 13. コミット ID

| 項目 | 値 |
|---|---|
| 作業開始 HEAD | `f70e9033` |
| 本書の初版 | `de429a474ab8e4284a0f15328ace0686c9ca5f2b` |
| 初版後の記録コミット | `945edf26`（コミット ID の記録）、`cb923a35`（終了状態）、`a2156433`（開始条件の明確化） |
| 本改訂（分類 B の比較と Phase B 準備） | `11dcfb887b883ef51fc284f4504c88c2e437951e` |
| §9.2b / §9.5 の確認追記 | `6713f833de2b482333ad6402c86578a5d2795558` |
| push | なし |
| main merge | なし |

本書の最新コミットは、`git log -1 --format=%H -- "doc/work113/20261202-2200_PhaseB準備/report.md"` で確認できる。
