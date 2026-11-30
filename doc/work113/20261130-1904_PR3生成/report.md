# ConvoPeq.md の再生成（main `e64a393c`）

## 生成元

| 項目 | 値 |
| --- | --- |
| 生成元コミット | `e64a393ca5bf09f74c6d7ae7d27a53749c83adb5`（PR #290 のマージコミット。`gh/main`） |
| 生成元ブランチ | `pr/p0-3-convopeq-md-20261130`（`gh/main` から作成した独立ブランチ） |
| 作業ツリー | `C:\VSC_Project\pr3-20261130\ConvoPeq`（ディレクトリ名が生成ヘッダに入るため末尾を `ConvoPeq` にした） |
| 生成日時 | 2026-11-30 19:02:46 |
| 生成スクリプト | `output_sourcecode_markdown.py`（main の HEAD 版） |
| 生成コマンド | `python output_sourcecode_markdown.py`（アーカイブ付き） |
| 対象 | `TARGET_ITEMS = {src, build.bat, CMakeLists.txt}` の 452 ファイル |
| 除外 | `IGNORE_EXTS`（png/jpg/jpeg/gif/ico/pyc/exe/dll/so）と出力ファイル自身 |
| 出力 | リポジトリ直下 `ConvoPeq.md` |
| アーカイブ | `doc/ConvoPeqMD/20261130190246/ConvoPeq.md`（`.gitignore` 済み） |
| ファイルサイズ | 8,737,079 B（生成直後、CRLF） |
| SHA-256 | `469aec67cfbf1f9f63e2be5f73abe2749af8579440f8c298d8d24efd608cbaec` |

## 生成と検証

1. 起点のクリーンなツリーで `python output_sourcecode_markdown.py --check` を実行した。rc 1 で `NEWER_SRC_COUNT > 0`。追跡版が `2026-11-24 10:42:29` 生成で、PR-1 / PR-2 のソースより古いことを確認した。
2. `python output_sourcecode_markdown.py` で生成した（3.8 秒）。ヘッダは `> Generated: 2026-11-30 19:02:46`、1 行目は `# Project Extract & Source Code: ConvoPeq`。
3. `python output_sourcecode_markdown.py --check` → **rc 0**、`NEWER_SRC_COUNT : 0`、`STATUS : FRESH — snapshot は現行ソースを反映しています`。
4. `python output_sourcecode_markdown.py --verify-snapshot doc/ConvoPeqMD/20261130190246` → **rc 0**、`name == header : OK`、`content == current : OK`、`STATUS : OK`。
   このオプションは `doc/ConvoPeqMD/<YYYYmmddHHMMSS>/` のアーカイブを検証する仕様で、リポジトリ直下のファイル名を渡すと `snapshot directory does not match` で rc 1 になる。アーカイブ付きで生成したのはこのためである。

## 内容の検証

- 生成物のセクション見出しは **452**。スクリプトの `iter_source_files` が返す集合（452）と順序まで一致し、欠落も余分も無い。
- 452 セクションの本文をディスク上のファイルと 1 件ずつ突き合わせた。**451 件はバイト一致**。`build.bat` だけ 358 B 差があるが、これは `.gitattributes` の `*.bat text eol=crlf` により作業ツリーが CRLF、生成スクリプトが読んだ時点で LF に正規化されているためで、改行を揃えると一致する。
- `ConvoPeq.md` 自身は対象に含まれない（自己参照なし）。`doc/` 配下の見出しは 0 件。
- 旧ツリーのパス（`ConvoPeq-pr2`、`integ\ConvoPeq`）の混入は 0 件。

### 最新ソースの反映確認

| 確認点 | 結果 |
| --- | --- |
| PR-2 の新規ファイル `Phase5Gate3CrossfadeTests.cpp` | 収録（1 セクション） |
| PR-2 の新規ファイル `ReaderTagCell.h` / `CoordinatorRetireAdvanceGate.h` / `AppDataRoot.h` | 収録 |
| PR-1 の TSan 修正 `constexpr TlsHandle()` | 収録 |
| PR-2 の `constexpr EnterFailureCounter()` | 収録 |
| P0-C の `effectiveDeferredSequenceNonRt` | 7 箇所（定義と参照） |
| 案C の `reevaluateDeferredDiscardNoticeNonRt` | 5 箇所 |
| Timer が fade completion の producer でないこと | `notifyFadeComplete` は P4 の検査コード内にのみ出現（Timer 側に producer は無い） |

## 分割（2 MB 以下）

`C:\Users\user\.config\opencode\AGENTS.md` の指示に従い、行境界で 5 分割した。CRLF を壊さず、連結が元ファイルと SHA-256 まで一致する。

| ファイル | サイズ (B) |
| --- | --- |
| `doc/work113/20261130-1904_PR3生成/split/ConvoPeq_part01.md` | 2,097,033 |
| `part02.md` | 2,097,132 |
| `part03.md` | 2,097,106 |
| `part04.md` | 2,097,088 |
| `part05.md` | 348,720 |

- 合計 8,737,079 B（元ファイルと一致）。
- 連結の SHA-256 は `469aec67…` で元ファイルと一致。
- すべて 2 MB（2,097,152 B）以下。

## 差分

`git diff --numstat` で `ConvoPeq.md` の 1 ファイルのみ（23,124 行追加、1,343 行削除）。他のファイルに変更は無い。

`doc/work113/20261130-1904_PR3生成/` は新規（未追跡）で、本報告書と分割 5 ファイルを含む。`doc/ConvoPeqMD/` は `.gitignore` 済みで追跡しない。

## 改行コード

`.gitattributes` は `*.md text eol=lf`。生成直後は CRLF なので、コミット時の blob は LF に正規化され、サイズとハッシュは生成直後と変わる。過去の実測では約 168 KB 減った（`doc/work113/20261123-1842_統合比較/ConvoPeq_provenance.md`）。Dropbox に置くのは生成直後の CRLF 版とする。
