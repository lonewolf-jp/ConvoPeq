# R8 報告書の訂正と Phase A 判断材料の整理

作業日: 2026-12-02
コミット: R8 報告書の訂正は `cd7e2537`。本報告書自身のコミットは `git log -- doc/work113/20261202-2002_R8訂正監査` で確認する（自分のハッシュを本文に埋めると必ず 1 コミットずれるため）
対象 Issue: #252（キャンペーン 3 Phase A）
対象ブランチ: `impl/p0-20261129`
作業ディレクトリ: `C:\VSC_Project\integ\ConvoPeq`

Phase A: **承認済み**（2026-12-02、Owner 判断。§6a 参照）
Phase B: **未開始**（承認は開始を含まない）

---

## 0. 結論

| 区分 | 内容 |
|---|---|
| 実装・テストで確認できた | 7 スイート **488 ケース / 失敗 0** を 2 回再現（81.3 秒、62.7 秒）。テストログ 18 ファイルの SHA-256 が `environment.json` と全件一致 |
| 報告書の訂正で解消した | `wall_s=180.001` の期待終了コード `rc=3` → **`rc=1`**。`ahead` の時点を明示。JSON 厳密性の適用範囲を限定。M-4 の測定範囲を明記 |
| 原文・証拠が不足して未確認 | **B-14〜B-17 の原文**。リポジトリ・全履歴・Issue #252 コメント・一時ファイル・セッション索引のいずれにも無い。列挙外の要求は原理的に照合できない |
| Owner の判断・リスク受容が必要 | テストログ未コミット、第三者再実行なし、hard-link fallback の非アトミシティ、Windows ACL の事前評価なし、M-4 がヘッダ単体測定 |

**Phase A は 2026-12-02 に Owner が承認した。** 分類 A（B-14〜B-17 の原文不在）は「列挙 13 項目で全量」という Owner 判断によって解消された。原文が存在しない事実は記録として残す（§6a）。

---

## 1. 作業開始時と終了時の Git 状態

### 1-1. 作業開始時

| 項目 | 値 |
|---|---|
| HEAD | `32afcf84310a655c16706fbbd8878d9714eab60a` |
| branch | `impl/p0-20261129` |
| upstream | `gh/impl/p0-20261129` @ `27f838cfc530ec3af212949ca8141193dd77e69d` |
| ahead / behind | 55 / 0 |
| tracked の変更 | 5 件 |
| untracked | 88 件 |

**指示書の基準 HEAD `983e01c5` との差**

指示書は「現在のHEAD `983e01c5`」としていたが、実際の HEAD は `32afcf84` だった。`983e01c5` は `32afcf84` の祖先である（`git merge-base --is-ancestor 983e01c5 HEAD` が rc=0）。差分 27 コミットは graphify の対象範囲を絞った作業で、R8 のコードと報告書には触れていない。

```
git diff --stat 6444e5b4..HEAD -- doc/work113/20261202-0053_キャンペ3
  environment.json                 |  90 ++++--
  phase-a-state-after-r9.json      | 221 +++++++++++++
  phase-a-state-before-r9.json     | 131 +++++++++
  r8-reaudit-response.md           | 304 +++++++++++++++++++++
  r9-reproduction-before.json      |  52 ++++
```

5 ファイルとも報告・状態記録であり、**実装コードは `6444e5b4` から変わっていない**。

### 1-2. 保護した既存の変更・未追跡

| 種別 | 内容 | 扱い |
|---|---|---|
| tracked の変更 5 件 | `.github/scripts/isr-run-runtime-evidence.ps1`、`isr-seed-evidence.ps1`、`isr-verify-validator-tiering.ps1`、`config/publication_manifest.json`、`opencode.json` | **触れていない**。`git add` していない |
| untracked の作業ディレクトリ 80 件超 | `doc/work113/2026...` の各作業フォルダ | 触れていない |
| `test-*-sandbox/` 7 個、`test-logs/` | キャンペーン 3 のテスト生成物 | **削除していない**。1 バイトも変えていない |
| `opencode.json.bak-*`、`opencode.json.openchamber.backup` | 設定バックアップ | 触れていない |

`git reset` / `git checkout` / `git clean` / `git stash` は一度も実行していない。

### 1-3. 作業終了時

| 項目 | 値 |
|---|---|
| HEAD | 本報告書の最終コミット（`git log -1 --oneline`）。R8 報告書の訂正は `cd7e2537` |
| ahead / behind | 56 / 0 |
| tracked の変更 | 開始時の 5 件 + 本作業の 2 件（`r8-reaudit-response.md`、`environment.json`） |
| untracked | 開始時 + `phase-a-state-after-correction.json`、`r8-test-run-20261202.log` |

---

## 2. R8 報告書の訂正

### 2-1. `wall_s=180.001` の期待終了コード

**訂正内容**: `rc=3` → **`rc=1`**

**ソースコード上の根拠**

| 箇所 | 内容 |
|---|---|
| `verify_provenance.py` 118〜124 行 | `wall_s` が上限を超えたら `problems.append(...)` する。例外は投げない |
| `verify_provenance.py` 416 行 | `raise SystemExit(0 if not problems else 1)` |
| `verify_provenance.py` 143〜145 行 | `unusable()` だけが `SystemExit(3)`。呼び出しはファイル不在・読取不能・CSV 形状不良・settings 型不正 |

`wall_s` の上限超過は「CSV は読めており行も揃っている」ため `unusable()` を通らない。したがって `1` が正しい。

**実測**

```
$ python verify_provenance.py --csv <wall_s=180.001 に書き換えた good.csv> --settings settings.json
PROBLEM: row 2 has wall_s='180.001', outside (0, 180.0] for a 120s timeout
rc=1
```

さらに、`test-logs/test_verify_provenance.log` の該当行は
`PASS  M-1 CSV and provenance agree on wall_s=180.001  csv_ok=False csv_rc=1 verify_rc=1`
であり、**初版の報告書本文だけが、同じ報告書が添付しているログと矛盾していた**。

### 2-2. 他の終了コードの点検

| ケース | 記載 | ソース | ログ | 判定 |
|---|---|---|---|---|
| provenance 不一致（`exe_sha` / `fixtures_sha` / `run_id`） | `rc=1` | `SystemExit(1)` | `rc=1` | 一致 |
| `timeout_seconds` の型・範囲不正 | `exit 3` | `unusable()` | `rc=3` | 一致 |
| settings の `NaN` / `Infinity` / `-Infinity` | `exit 3` | `unusable()`（`ValueError` 経由） | `rc=3` | 一致 |
| 未知の `cond`（`E9`、`" E0 "`、空文字） | `exit 3` | `unusable()` | `rc=3` | 一致 |
| `wall_s` の上限超過 | ~~`rc=3`~~ → **`rc=1`** | `SystemExit(1)` | `rc=1` | **訂正** |

`wall_s` 以外に終了コードの記載誤りは見つからなかった。

### 2-3. `ahead` の記載

`ahead=26` は誤りではない。**どの時点の値かを書いていなかったのが問題**である。

| 基準 commit | ahead / behind | 意味 |
|---|---|---|
| `6444e5b4` | 26 / 0 | R8 のコード修正。`phase-a-state-after-r9.json` が記録した時点 |
| `989e1f7e` | 27 / 0 | R8 報告書 |
| `983e01c5` | 28 / 0 | 報告書の訂正。指示書の基準 HEAD |
| `32afcf84` | 55 / 0 | 本作業の開始時 HEAD |

実測は `git rev-list --left-right --count gh/impl/p0-20261129...<commit>`。報告書には 3 行を並べ、スナップショットの数値と現在の Git 状態を混同しない形にした。

### 2-4. JSON 厳密性の対象範囲

初版は「`parse_constant=_reject_constant` を適用した」とだけ書き、**すべての JSON 入力が同じ検証を受けるように読めた**。実際は 1 か所だけである。

| スクリプト | `parse_constant` | 非有限値の扱い（実測） |
|---|---|---|
| `verify_provenance.py` | **あり**（189 行） | 構文解析の段階で拒否。`exit 3` |
| `campaign3.py` `load_settings()` | なし（183 行は素の `json.load`） | `rounds: NaN` → `rounds must be an integer, got nan`、`exit_ms: Infinity` → `exit_ms must be an integer, got inf`、`fixtures` の値 `NaN` → 16 桁 hex でない。**型検証による間接的な拒否** |
| `judge_campaign3.py` | なし | CSV のセルは `float()` と範囲検査を通るため、現状の列では非有限値は残らない |

`float` を許すフィールドを将来追加すると `NaN` が通る。今回は範囲を広げず、**将来の改善候補**として記録した。

### 2-5. M-4 の測定範囲

初版の数値は「計測ヘッダ単体」のマイクロベンチマークであり、製品全体の同時実行性能ではない。R7 報告と R8 ログを突き合わせた。

| 項目 | R7 報告 | R8 ログ | 備考 |
|---|---|---|---|
| 逐次 mark | 425 ns/mark | 439 ns/mark | 同一手順の再実行 |
| 同時 mark（8 スレッド） | 7,550 ns/mark | 7,005 ns/mark | 単一マシン・単一実行。分布は取っていない |
| S2 区間内の mark 数 | 39 | 39 | `smoke/e2-trace.txt` を数えて確認 |
| 39 mark の追加コスト | 0.29 ms | 0.27 ms | 乗算のみ。実測ではない |
| S2 区間長 | 570.9 ms | **570.853 ms** | QPC 10 MHz で `s2_end - s2_begin` = 5,708,534 tick |

**言えること**: ヘッダ単体で、この 1 台では、39 mark の追加が S2 区間 570 ms に対して 0.3 ms 程度。S2 ゲート（中央値 600 ms、IQR/median 30%）の分解能に埋もれる。
**言えないこと**: 製品の同時実行時に同じコストであること。`prepareToPlay` や音声スレッドを含む経路は測っていない。

---

## 3. B-14〜B-17 の原文調査

### 3-1. 調査した場所と結果

| 調査対象 | 方法 | 結果 |
|---|---|---|
| リポジトリ全体（tracked） | `git grep -n -I -E "B-1[4-9]"` | ヒットは `ConvoPeq.md` / `CMakeLists.txt` / `doc/residual-20261101/` のみ。**すべて別系統の B 番号** |
| 全履歴 | `git log -S "B-13" -- doc/work113/20261202-0053_キャンペ3` | 応答報告 3 件のみ。原文を追加したコミットは無い |
| キャンペーン 3 ディレクトリ | 全ファイル走査 + `rg` | 応答報告のみ |
| Issue #252 の本文とコメント 10 件 | `gh issue view 252 --comments` | 応答報告のみ。原文の投稿は無い |
| 一時ファイル | `%TEMP%` と `%TEMP%\opencode` の glob 走査 | `issue252-round3.md` / `issue252-round5.md` / `issue252-r8.md` はいずれも**応答の下書き** |
| 過去のセッション索引 | `ctx_search`（project スコープ） | 応答報告の再掲のみ |

**原文は存在しない。** `additional-audit-response.md` §3 と `phase-a-report.md` §17 の「指示文は B-14 の途中で切れている」という記述は、この探索結果と一致する。

### 3-2. 別系統の B 番号（混同禁止）

| 出典 | B-14〜B-17 の意味 | 本監査との関係 |
|---|---|---|
| `CMakeLists.txt`、`src/` のコメント | B-14 = CLI 用 FileLogger、B-15 = 学習係数ファイルの版数移行、B-17 = ASIO ブラックリスト | **無関係**。実装タスクの通し番号 |
| `doc/residual-20261101/SESSION-INVENTORY-20261104.md` | B-14 = ブランチ整理、B-15 = 監査記録の修正、B-16 = Reader guard 順序、B-17 = ConvoPeq.md 再生成 | **無関係**。2026-11 のセッション台帳 |
| 本監査（Issue #252 キャンペーン 3） | コードとテストの指摘 B-01〜B-13。B-14 以降は原文未取得 | 本報告の対象 |

`git grep` のヒットが `ConvoPeq.md` に偏るのは、そこに実装コメントが大量に含まれるためである。**監査 B-14〜B-17 の原文はどこにも無い。**

### 3-3. 監査範囲の区別

| 範囲 | 状態 | 根拠 |
|---|---|---|
| B-01〜B-13 | 原文が復元でき、コードとテストで対応済み | `additional-audit-response.md` の 13 行の表 + 実測 |
| B-14〜B-17（**列挙された 13 項目のみ**） | 現行コードに実装があることを確認 | `r8-reaudit-response.md` §9.2b の表。R8 の 488 ケースでも通っている |
| B-14〜B-17（**列挙外**） | **未確認** | 原文が無いため照合できない |

**「B-01〜B-13 を処理したので監査項目はすべて完了」とは言えない。** 列挙外の要求の有無すら分かっていない。

---

## 4. 残存リスクの分類

| 分類 | 意味 | 該当 |
|---|---|---|
| **A** | Phase A 承認前に解決が必要 | ~~B-14〜B-17 の原文不在~~ → **2026-12-02 の Owner 判断で解消**（§6a） |
| **B** | Owner の明示的なリスク受容があれば残せる | テストログ未コミット、第三者再実行なし、hard-link fallback の非アトミシティ、Windows ACL の事前評価なし、M-4 がヘッダ単体測定 |
| **C** | Phase B 実施前に確認が必要 | 計測バイナリの同一性、開始時の `--check` / `--dry-run`、48 時間ルール |
| **D** | Phase B 以降のフォローアップ | `parse_constant` の共通化、+29 ms / +19 ms の原因、`os.fstat` の TOCTOU、製品経路での M-4 再測定 |

詳細は `r8-reaudit-response.md` §9.7。

### 4-1. テストログの Git 未追跡状態

**「ハッシュが記録されている」と「ログ本体が保存・取得可能」は別問題**である。区別して整理する。

| 観点 | 実測結果 |
|---|---|
| ログ本体は現在も存在するか | **存在する**。`test-logs/` に 18 ファイル（7 スイート + `summary.json` + R7 ラウンド 8 + `smoke/` 2） |
| `environment.json` のハッシュと一致するか | **18/18 一致**。`bytes` も一致。欠落 0、不一致 0 |
| Git 管理対象か | **未追跡**。`git check-ignore` は該当せず、`git add` すれば入る状態 |
| 第三者が取得できるか | **現時点では取得できない**。リポジトリを clone しても `test-logs/` は含まれない。ハッシュだけでは中身を復元できない |
| 運用の妥当性 | ログは合計 60 KB 程度で、無視する理由は無い。`environment.json` にハッシュを記録する運用は、**本体が同じ場所に残っている前提**でのみ意味を持つ |
| 未追跡の構造的な原因 | `.gitignore:38` の `*.log`。**個別の判断で除外したのではなく、拡張子で機械的に落ちていた**。`environment.json` の `git.test_logs_committed=false` はこの結果である |

**リスク**: この作業ツリーが失われると、`environment.json` のハッシュは「あった証拠」だけを残し、中身は失われる。第三者は検証できない。

**削除していない**。本作業でログ・sandbox を消して「解決」にはしていない。

### 4-2. 独立した第三者による再実行

| 観点 | 状態 |
|---|---|
| 実施済みか | **未実施**。作者環境の 1 台のみ |
| Phase A の必須条件か | **必須ではない**と整理した。ただし分類 B（Owner のリスク受容が必要） |
| 今回やったこと | 作者環境で 7 スイートを **2 回**再実行し、2 回とも 488 / 0。1 回の成功を反復耐性の証明にしない原則に従った |
| 残るリスク | 環境依存の見落とし（Python 3.15.2、Windows 11、特定の CPU） |

「実施済み」と誤認される記載はしていない。

### 4-3. hard-link 非対応時の fallback

NTFS であることだけを根拠に「すべての運用条件で問題ない」とは断定しない。実測したのは次の範囲である。

| 確認 | 方法 | 結果 |
|---|---|---|
| このボリュームで `os.link` が動くか | 実ファイルで `os.link` | **動く**（同一 inode） |
| fallback の排他性 | `os.link` を強制的に失敗させ、既存ファイルがある状態で `_publish_exclusive()` | **上書きしない**（`FileExistsError` → `SettingsError`） |
| fallback のアトミシティ | 6 MB の CSV でコピー中の最終名を監視 | **0 バイトの最終名がコピー中に見える**（非アトミック）。完了後に 6,030,000 B |
| 失敗時の後始末 | `fdopen` 失敗を注入 | 0 バイトの最終ファイルを削除し、再公開が成功する |

**未確認**: FAT32 / exFAT / SMB 共有 / クラウド同期フォルダ（OneDrive 等）での挙動。これらは「hard link が失敗する」条件であり、fallback が動くこと自体は確認したが、**ネットワーク越しの可視性**は測っていない。

### 4-4. Windows ACL の確認

| 観点 | 内容 |
|---|---|
| 設計意図 | `--check` / `--dry-run` を**読み取り専用**にするため、書き込みプローブを作らない。ACL を読み取りだけで正確に評価する API は使わない |
| なぜ読み取りで評価しないか | Windows の `os.access` は ACL を反映しない。正確に評価するには `AccessCheck` 等が必要で、複雑さに見合わない |
| 現行契約 | `--run` の `verify_inputs(create_dirs=True)` で `NamedTemporaryFile` を 1 個作り、書けることを確認してから測定を始める |
| リスク | `--check` が「書ける」と表示しても、`--run` で初めて失敗し得る。ただし**測定を 1 回も実行する前に**失敗する |
| 実測 | `--check` / `--dry-run` の前後でファイル一覧・サイズ・更新日時が不変であることをテストで確認済み |

**誤解を招く表現の是正**: 初版の「`--run` のプローブで検出する」は正しいが、**`--check` の結果が保証ではない**ことを明記した。

### 4-5. M-4 の測定範囲

§2-5 に詳述。要点は「ヘッダ単体の測定を製品全体の証拠として過大評価しない」。

---

## 5. R8 実装・テスト結果の扱い

### 5-1. 実装は変更していない

`campaign3.py` / `verify_provenance.py` / `judge_campaign3.py` / `win_job.py` / `instrument_c3.py` / 各テストは**1 バイトも変更していない**。`git status` で確認できる。

指示された 6 件の修正は `6444e5b4` のまま維持されている。

### 5-2. 再実行の結果

| 実行 | ケース | 失敗 | 時間 |
|---|---:|---:|---:|
| 1 回目 | 488 | 0 | 81.3 秒 |
| 2 回目 | 488 | 0 | 62.7 秒 |

スイート別（2 回目のログ `r8-test-run-20261202.log`）:

| スイート | ケース | 失敗 |
|---|---:|---:|
| `test_campaign3.py` | 131 | 0 |
| `test_csv_and_judge.py` | 56 | 0 |
| `test_verify_provenance.py` | 111 | 0 |
| `test_process_failures.py` | 31 | 0 |
| `test_job_object.py` | 108 | 0 |
| `test_success_path.py` | 28 | 0 |
| `test_abnormal_exit.py` | 23 | 0 |
| **合計** | **488** | **0** |

### 5-3. `os.fstat(fd)` の FD 再利用・TOCTOU

新たな不具合として**断定しない**。現時点で実害の再現結果は無い。

整理: `os.fdopen(fd, "wb")` が失敗したとき、`fd` が既に閉じられているかを `os.fstat(fd)` で判定している。理論上、`fdopen` が閉じた後に同じ番号が別の用途で再利用されると `fstat` が成功し、二重 close にはならないが「閉じていない」と誤判定し得る。**この窓は極めて狭く、実害の再現は得られていない。** 分類 D（フォローアップ）に置き、発生条件の整理だけ残す。

---

## 6. Phase A 承認に必要な Owner 判断

### 6a. 承認の記録（2026-12-02）

**Owner の判断**:

> 「B-14〜B-17 は既に修正・確認済みの 13 項目で全量とみなし、Phase A を承認する」

これにより Phase A は**承認済み**となった。判断の内容は次の 2 点である。

1. **B-14〜B-17 の全量は、R6 の指示に列挙された 13 項目である。** 原文は存在しないまま（§3 の 4 経路探索で確認）だが、列挙外の要求は無いものとして扱う。
2. **分類 A（A-1 / A-2）はこれで解消。** 未確認範囲を残さない判断である。

**この承認の性質**: 原文が見つかって解消したのではなく、**Owner が監査範囲を確定した**ことによって解消した。次の 2 点は記録として残る。

- 原文は今も存在しない。将来「列挙外の要求があった」ことが判明すれば、承認の前提が崩れる。
- 「列挙 13 項目が全量」という判断は Owner の判断そのものであり、文書では裏付けられていない。

**探索記録は消さない。** 4 経路（ローカルリポジトリ・全履歴 / `E:\opencode_data\archives` の 40 tar・約 63,000 ファイル / Dropbox / GitHub の Issue・PR 307 件 + レビューコメント + コード検索）で原文が見つからなかった事実は、承認後も証拠として残す。

### 6b. 残る Owner 判断（Phase B の前に確認するもの）

承認は Phase A についてのものであり、次は未決のまま残る。

1. **テストログをコミットするか。** 現状は未追跡で、ハッシュだけが残る。コミットすれば第三者が取得できる。
2. **第三者再実行を Phase B の条件にするか。** 現状は作者環境の 2 回のみ。
3. **hard-link fallback の非アトミシティを受容するか。** 排他性は保証されるが、コピー中の 0 バイトファイルが見える。
4. **M-4 をヘッダ単体の測定で足りるとするか。** 製品経路の測定は未実施。

**Phase B の開始は、Phase A の承認に含まれない。** 本作業でも Phase B は開始していない。

---

## 7. 変更したファイル

| ファイル | 変更 | 理由 |
|---|---|---|
| `doc/work113/20261202-0053_キャンペ3/r8-reaudit-response.md` | 訂正・追記 | 記載誤りの訂正と未確認範囲の明示 |
| `doc/work113/20261202-0053_キャンペ3/environment.json` | `corrections` を追記 | 訂正内容と検証結果の記録 |
| `doc/work113/20261202-0053_キャンペ3/phase-a-state-after-correction.json` | 新規 | 本訂正時点の Git 状態とハッシュ |
| `doc/work113/20261202-0053_キャンペ3/r8-test-run-20261202.log` | 新規 | 再実行ログ（488 / 0） |
| 本ファイル | 新規 | 本報告 |

**既存の `phase-a-state-after-r9.json` は変更していない**（`6444e5b4` 時点の記録として保全）。

---

## 8. 実施しなかったこと

- R8 の実装変更
- テストの追加・削除・期待値の変更
- テストログ・sandbox の削除
- 無関係な tracked 変更の取り込み
- `git reset` / `checkout` / `clean` / `stash`
- push
- main への merge
- Phase B（80 回 campaign）の開始
- Phase A を独断で承認すること（承認は Owner 判断。本作業はその記録のみ）
- `*.log` の `.gitignore` 変更（既存の運用に触れないため、本報告の再実行ログは `.txt` で追跡した）

以上。
