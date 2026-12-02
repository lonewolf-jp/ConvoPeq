# main の icx Release ビルドと graphify 0.9.124 への更新

- 作業日時: 2026-12-02 15:30 開始（JST）
- 環境: OpenChamber Desktop（Windows 11 x64）、opencode v2.4.2
- 作業場所: `C:\VSC_Project\integ\ConvoPeq`（セッション）、`C:\VSC_Project\ConvoPeq-main-icx-20261202`（ビルド用 worktree）

## 1. 結論

| 問い | 答え |
| --- | --- |
| main を icx で Release ビルドできたか | **できた**。`build.bat Release icx app nopause`、エラー 0、約 8.5 分 |
| `ConvoPeq.exe` を生成したか | **生成した**。49,122,816 B、SHA-256 `539288fd…5730b` |
| テスト用実行ファイルを作ったか | **作っていない**。`app` 指定により `ConvoPeq` ターゲットのみ |
| graphify を最新版にしたか | **0.9.123 → 0.9.124**（PyPI / GitHub の最新） |
| 変更点を学習したか | **した**。§3 と `~/.config/agent-instructions/mcp-and-plugins.md`、`doc/notes/technical-notes.md` に記録。常時読み込みの AGENTS.md は増やしていない |
| 動作確認したか | **した**。CLI / MCP（13 ツール）/ `nowin.py` 経由 / グラフ再構築 / 診断。§4 |
| Graphify Cloud は無料プランか | **無料プランのまま**。`plan: free`、リポジトリ 1/3、15,877/25,000 ノード |

## 2. main の icx Release ビルド

### 2-1. 対象と方法

セッションのリポジトリは `impl/p0-20261129` で、ローカルの `main` は `d5f26926`（2026-11-24）と古い。GitHub の main は `gh/main` = `6feb87ef`（2026-12-01、merge PR #302）だったので、これを detached worktree に展開してビルドした。

```
git fetch gh main
git worktree add --detach C:\VSC_Project\ConvoPeq-main-icx-20261202 gh/main
cd C:\VSC_Project\ConvoPeq-main-icx-20261202
build.bat Release icx app nopause
```

`app` を付けたので `ConvoPeq` ターゲットだけをビルドする。`build.bat` の icx 分岐は oneAPI の `setvars.bat` を呼び、`build-icx` を生成先にする。

### 2-2. 結果

| 項目 | 値 |
| --- | --- |
| ソース | `6feb87eff0b92ca259ef079189dc04384c3cf477` |
| build-identity の `source_revision` | `6feb87ef`（一致） |
| コンパイラ | Intel oneAPI DPC++/C++ Compiler 2026.2.0（2026.2.0.20261001）、Target `x86_64-pc-windows-msvc` |
| CMake / Ninja / ジェネレータ | 4.4.5 / 1.13.2 / Ninja Multi-Config |
| Windows SDK | 10.0.26100.0 |
| ビルド構成 | Release、PGO off |
| ステップ | ログの最終表示は `[145/146] Linking`。その後 `[SUCCESS]` と `Build Complete` が出ている |
| 所要 | 15:39:58 → 15:48:25（約 8.5 分） |
| エラー | 0 |
| 警告 | 414 行、9 種（`-Wbitwise-instead-of-logical` 243、`-Wreorder-ctor` 73、`-Winconsistent-missing-override` 71、`-Wmicrosoft-unqualified-friend` 12、`-Wunused-*` 14、`-Wsign-compare` 1） |
| 生成物 | `build-icx\ConvoPeq_artefacts\Release\ConvoPeq.exe` 49,122,816 B |
| SHA-256 | `539288fdda3c87f6cac79035b75cc6a0acd3150324722a3cc350725b4695730b` |
| テスト用実行ファイル | なし（`*Tests.exe` は 0 件） |

インポート DLL はセッション側にあった旧ビルド（2026-11-22）と同じ 19 個で、icx のランタイム DLL に依存しない静的リンク構成である。

### 2-3. ビルドで踏んだ点

- **`DETACHED_PROCESS` で起動すると止まる。** 最初は `creationflags=0x8` で起動したところ、`setvars.bat` の出力が `advisor -- latest` で止まり、`build-icx` も作られなかった。コンソールを持たないと oneAPI の初期化が完了しないためである。`CREATE_NEW_CONSOLE`（0x10）に変えたら 4 秒で初期化が終わった。
- ログ先頭の `'M' is not recognized` は UTF-8 の REM 行が OEM コードページで分割される既知のノイズ。終了コードと生成物に影響しない。
- 新規の `build-icx` だったため build-identity ゲートは刻印を書くだけで、`clean` は不要だった。

### 2-4. 実行確認

`CONVOPEQ_APPDATA_DIR` で実 `%APPDATA%` を隔離し、`--cli-run --cli-exit-ms` で 2 回動かした。

| 回 | exit code | ログ | `[CLI_PERF_RAW]` | 異常終了 |
| --- | --- | --- | --- | --- |
| 1 | 0 | 12,659 B | 2 行 | なし |
| 2 | 0 | 12,799 B | 3 行 | なし |

いずれも 192 kHz / `blockSamples=1920` で、`procTimeUsAvg` は 1,430〜2,107 µs、`procTimeUsMax` は 1,761〜3,473 µs。`[D123] SHUTDOWN_END` まで到達している。`error` / `ERROR` 行は 0。

生成物は作業対象の main ツリー `C:\VSC_Project\ConvoPeq-main-icx-20261202\build-icx\ConvoPeq_artefacts\Release\ConvoPeq.exe` に残した。セッション側の `C:\VSC_Project\ConvoPeq` は別ブランチ（`impl/p0-20261129`）で未コミット変更も多いため、そのビルドディレクトリには触れていない（既存 exe は `302d935c`、2026-11-22 のまま）。

## 3. graphify の更新と変更点

### 3-1. 更新

| 項目 | 値 |
| --- | --- |
| 更新前 | graphify 0.9.123（uv tool `graphifyy`） |
| 更新後 | **0.9.124** |
| コマンド | `uv tool install "graphifyy[mcp]@latest"` |
| ツール環境 | `C:\Users\user\AppData\Roaming\uv\tools\graphifyy` |
| MCP ツール数 | 13（変化なし） |

`uv tool upgrade graphifyy` は exact pin のため版を上げず、依存だけを動かして `hint: reinstall with graphifyy@latest` を出した。`@latest` 指定で入れ直した。

**`[mcp]` extra が必須。** 素の `graphifyy` だけを入れると `graphify-mcp.exe` が `ModuleNotFoundError: No module named 'mcp'` で終了する。実際、最初の `@latest` 投入では extra が落ちて MCP サーバーが起動しなくなった。`graphifyy[mcp]@latest` で入れ直して復旧した（`mcp==2.3.0`、`starlette`、`anyio` など 29 パッケージ）。

skill は 4 つのプラットフォームで同期した。

| プラットフォーム | skill の版 | 備考 |
| --- | --- | --- |
| opencode | 0.9.124 | `plugins/graphify.js` を書き換える |
| codex | 0.9.124 | `check-update` で自動更新 |
| claude | 0.9.124 | `check-update` で自動更新 |
| copilot | 0.9.124 | 警告が残るため `install --platform copilot` を個別に実行 |

同期しないと `graphify --version` のたびに「skill is from 0.9.123」の警告が出る。

### 3-2. 0.9.124 の変更点（学習した範囲）

正式リリースノートの要約:

- **GitHub Actions**: workflow の `run:` を bash として解析し、呼び出したスクリプトや `source` のエッジを張る。`${{ }}` は無害化し、bash 以外の shell・Windows ランナー・composite の既定ステップは対象外。
- **Smarty `.tpl`** を文書として分類。
- **抽出精度**: Swift（`prefix` / `open` / `public` と同名の識別子を switch 本文内で回復）、Apex（`Database.QueryLocator` や generic 内カンマ付き戻り型）、TypeScript（indexed access 型の callable property、scoped `const` 経由、分割代入メソッド）、Bash（呼び出し側が定義した変数ベースの `source`）、Python（パッケージ `__init__.py` 内の関数ローカル import）。
- **増分抽出の修正 3 件**: 削除ファイルの未変更 importer を再抽出、JS/TS barrel の再解決、out-of-batch ファイルの salted id の include 保持。
- **export/report**: null 重み・空 `_src`/`_tgt`・重複読み込みの扱い、missing corpus stats の処理、非文字列ラベル、cluster の deepcopy 回避。
- **CLI/skill**: `clone` のヘルプ整理、文書グラフの over-budget 案内、Windows Python ランチャーで Graphify を発見、monorepo の npm manifest 除外の文書化。
- **AST キャッシュは 59 → 60**。Swift / Apex / Python / Bash / GitHub Actions が再抽出対象。**C++ の抽出仕様は変わらない**ため、ConvoPeq の C++ は再抽出されない（実測でもキャッシュヒット 92〜99%）。

0.9.123 で入った機能（今回の環境では既に使える）: `graphify cycles` と `import_cycles` MCP ツール、`affected`、`diagnose multigraph`、`tree`、sharded semantic cache、native plugin manifests、`GRAPHIFY_CLAUDE_CLI_ARGS`。

### 3-3. AGENTS.md を肥大化させない扱い

- 常時読み込みの `~/.config/opencode/AGENTS.md`（4,987 B）と `ConvoPeq/AGENTS.md`（6,936 B）は**変更していない**。
- 学習結果は Harness 固有の詳細 `~/.config/agent-instructions/mcp-and-plugins.md` に 1 節（3,324 B）追加した。このファイルは AGENTS.md から参照されるだけの資料で、常時読み込みではない。
- プロジェクトの実測知見は `doc/notes/technical-notes.md` に 1 節（1,835 B）追加した。こちらも必要時に検索して読むファイルである。
- skill 本体（`~/.config/opencode/skills/graphify/SKILL.md`）は graphify が管理する。手で追記していない。

## 4. 動作確認

### 4-1. CLI

| コマンド | 結果 |
| --- | --- |
| `graphify --version` | `graphify 0.9.124`、警告なし（4 プラットフォーム同期後） |
| `graphify check-update .` | 終了コード 0、codex / claude の skill を 0.9.124 へ更新 |
| `graphify update . --force` | 78,108 ノード / 106,343 エッジ / 3,397 コミュニティ。約 1〜2 分（全再抽出） |
| `graphify diagnose multigraph --json` | 78,108 ノード / 106,343 エッジ。`dangling_endpoint_edges=0`、`exact_duplicate_edges=0`、`self_loop_edges=79`、`post_build_error=""` |
| `graphify query` | BFS/DFS とも応答。depth と budget の案内が新しい形式 |
| `graphify god-nodes --top 3` | 応答（1 位は Intel oneAPI マニュアル、2 位 AudioEngine 719 エッジ） |
| `graphify cycles` | `No circular import dependencies detected.` |
| `graphify explain <node id>` | 127 接続を返す。`path::symbol` は 2 件に割れるため node id 指定が必要だった |
| `graphify affected <node id>` | 逆依存を返す |
| `graphify global list` / `hook status` | 正常（global は空、hook は未導入のまま） |

グラフは 0.9.124 直後が 78,124 / 109,791 / 3,328、増分更新の繰り返しで 78,144 / 109,810 / 3,318 まで増えた。
最終的に `graphify update . --force` で全再抽出し、78,108 / 106,343 / 3,397 になった。`--force` は AST だけで
グラフを作り直すため、以前のセマンティック抽出で付いていた INFERRED エッジ（約 3,500 本）は引き継がれない。
その代わり、`built_at_commit` が再構築時点の HEAD に一致し、`graph_stats` の「may be stale」は消えた。

### 4-2. MCP

| 経路 | 結果 |
| --- | --- |
| `graphify-mcp.exe --transport stdio`（直接） | `serverInfo 0.9.124`、13 ツール |
| `nowin.py` 経由（opencode の設定と同じコマンド） | 13 ツール（`affected` / `get_community` / `get_neighbors` / `get_node` / `get_pr_impact` / `get_section` / `god_nodes` / `graph_stats` / `import_cycles` / `list_prs` / `query_graph` / `shortest_path` / `triage_prs`） |
| `graph_stats` 呼び出し | `Nodes: 78108 / Edges: 106343 / Communities: 3397`。`Built at commit` は再構築時点の HEAD |
| `query_graph` 呼び出し | 6 ノードを返す（budget 200） |
| `import_cycles` 呼び出し | 循環なし |

**再起動後にプロジェクトスコープが「失敗」になった件（2026-12-02 追記）**

OpenChamber を再起動しても graphify が「失敗（Connection closed: MCP server process exited with code 1）」の
ままだった。原因は、アプリを再起動しても opencode サーバー（PID 23440、11-30 21:26 起動）が生き続け、
**06:42 にアップグレードのため graphify の子プロセスを止めたときの失敗状態をサーバーが保持していた**こと。
アプリはそのサーバーへ再接続するだけなので、失敗状態は消えない。

全プロセスは殺さず、サーバーの再接続 API で復旧した。

```
POST http://127.0.0.1:63621/api/experimental/mcp/graphify/connect
     ?location%5Bdirectory%5D=C%3A%2FVSC_Project%2Finteg%2FConvoPeq
```

204 が返り、直後に `/api/mcp` は `connected`、エージェント側にも 13 ツールが現れた。
`graph_stats` は 78,108 ノード / 106,343 エッジを返し、`query_graph` と `affected` も応答した。
`location` は deepObject 形式で渡す必要があり、`directory=` では無視される。
手順と落とし穴は `mcp-and-plugins.md` の「MCP が『失敗』のまま戻らないとき」に記録した。

### 4-3. 過去の作業ログを検索対象から外す（2026-12-02 追加）

2 秒だった増分更新が 60〜100 秒かかっていたのは、コーパスの 72% が過去の作業ログだったため。
`.graphifyignore` に `doc/work*/` を 1 行足し、`graphify update . --force` で作り直した。

| 項目 | 変更前 | `doc/work*/` 除外 | `doc/` 直下も除外 | `doc/` 全体を除外 |
| --- | --- | --- | --- | --- |
| 対象ファイル（manifest） | 3,573 | 1,138 | 1,053 | 940 |
| ノード | 78,108 | 29,652 | 28,630 | 19,163 |
| エッジ | 106,343 | 47,153 | 45,603 | 35,951 |
| コミュニティ | 3,397 | 1,271 | 1,094 | 1,000 |
| `graph.json` | 78.1 MB | 29.5 MB | 28.6 MB | 19.5 MB |
| 全再抽出（`--force`） | 67〜100 秒 | 52 秒 | 41 秒 | 32 秒 |
| 変更なしの増分更新 | 31〜60 秒 | 3.2 秒 | 3.2 秒 | 2.7 秒 |

`doc/work*/` の 1 行で 1,866 ファイル・48,241 ノードが外れた。続けて `doc/*` + `!doc/*/` で
`doc/` 直下の 83 ファイルを外し（2,345 ノード減）、最後に `doc/` を丸ごと除外して 107 ファイル・
9,467 ノードを外した。`doc/` 配下のノードは 0 になり、残るのはコード（`src/` 13,953、`.github/` 1,238、
`tools/` 742、`r8brain-free-src/` 666）とルート直下の文書（`ConvoPeq.md` 456 ノードなど）だけである。
`src/` の比率は 73% になり、グラフ検索は実装にほぼ限定される。

graphify は除外されたファイルのノードを `pruned N node(s) from M newly-ignored file(s)` として
自動で消し、旧グラフは `graphify-out/2026-12-02/` に 5 ファイルずつ退避した。不要なら削除してよい。

以前の段階では `doc/*` + `!doc/*/` の 2 行で直下だけを外していたが、最終的に `doc/` の 1 行に集約した。
サブディレクトリも含めて全部外すので、再包含の `!` は不要になり、順序の罠も消えている。

### 4-4. Graphify Cloud（無料プラン）

| 項目 | 値 |
| --- | --- |
| プラン | `free` |
| 使用量 | リポジトリ 1/3、横断グラフ 0/1、最大グラフ 15,877/25,000 ノード |
| 文書 | README.md のみ |
| PR レビュー | 10/月 |
| 構築 commit | `6feb87e`（main） |
| ツール数 | 23 |

無料プランの範囲内で、リポジトリは 1 件だけ索引されている。ローカル（29,652 ノード）とは別系統で、Cloud はコード中心の軽量版である。

## 5. 記録した場所

| 内容 | 場所 |
| --- | --- |
| 本報告 | `doc/work113/20261202-1600_ツール更新/report.md` |
| 環境・ハッシュ | 同 `environment.json` |
| ビルドログ（cp932） | 同 `icx-build-main.log` |
| graphify 更新ログ | 同 `graphify-update.log` |
| CLI 実行ログ 2 本 | 同 `cli-smoke-a.log`、`cli-smoke-b.log` |
| graphify 再更新ログ | 同 `graphify-update-2.log` |
| Harness 固有の知見 | `~/.config/agent-instructions/mcp-and-plugins.md`（「ツール更新 2026-12-02」） |
| プロジェクトの実測知見 | `doc/notes/technical-notes.md`（「main を icx で Release ビルドする手順と落とし穴」） |

ログ 5 本は `.gitignore` の `*.log` によりコミットされない（前回のツール更新と同じ扱い）。改竄検出用の SHA-256 とバイト数は `environment.json` の `evidence` にコミットしてある。

## 6. 未解決・注意

- **MCP の失敗状態は opencode サーバーが保持する。** アプリ再起動では消えない。再接続は
  `POST /api/experimental/mcp/<name>/connect?location[directory]=...`（204）で行う。今回はこれで復旧した。
- **`uv tool upgrade` では版が上がらない。** この環境の graphifyy は exact pin。更新は `uv tool install "graphifyy[mcp]@latest"`。
- **`[mcp]` extra を忘れると MCP が死ぬ。** 再インストール時は必ず付ける。
- ビルド用 worktree `C:\VSC_Project\ConvoPeq-main-icx-20261202` は残してある（`build-icx` 0.35 GB）。不要になったら `git worktree remove` で消す。
- ビルドの警告 414 行は既存コード由来で、本作業では手を入れていない。`-Wbitwise-instead-of-logical` が 243 行と多い。
- graphify の LLM ラベリングは未設定（`.graphify_labels.json` は `{}`）。コミュニティ名はハブ名のまま。
- **`doc/` ツリー全体を検索対象から外した。** `.graphifyignore` の `doc/` 1 行で 1,949 ファイル・
  53,413 ノードを除外。対象は 3,573 → 940 ファイル、19,163 ノード、`graph.json` は 78.1 → 19.5 MB。
  全再抽出は 32 秒、変更なしの増分は 2.7 秒。残るのはコードとルート直下の文書だけで、`src/` が 73%。
  旧グラフは `graphify-out/2026-12-02/` に退避してある（不要なら削除）。
- **`doc/` を外すと設計メモ・ADR・実測記録もグラフ検索の対象外になる。** コードの調査には困らないが、
  「どの設計文書に書いたか」をグラフから辿ることはできなくなる。必要になったときは
  `rg` か `doc/notes/` の直接参照で補う。
- **`built_at_commit` はコードのトポロジが変わったときしか進まない。** `graphify update` も
  `--force` も、ノードとエッジが前回と同じなら
  「No code-graph topology changes detected; outputs left untouched」を返して graph.json を書かない。
  文書だけをコミットしたあとは、この状態が普通である。`graph_stats` が `HEAD is <new>, graph may be stale`
  と出しても、コードのグラフは変わっていない。スタンプを合わせるためだけに再構築を繰り返すのは無駄で、
  実測でも 8 回中 3 回はこの理由で空振りした。コードが変わったときに `graphify update .` を 1 回走らせる。
- **`--force` は AST だけで作り直す。** 全ファイルを再抽出するのでスタンプは進むが、以前のセマンティック
  抽出で付いた INFERRED エッジは引き継がれない（実測で約 3,500 本減、16% → 13%）。
  セマンティックを戻すには AI アシスタント側で `/graphify --update` を実行する。

## 7. コミット

報告書と `environment.json` は `727c2a04` で入れ、そのあと文言と数値の修正を docs のみで重ねた。主なものは次のとおり。

| commit | 内容 |
| --- | --- |
| `727c2a04` | 報告書と environment.json |
| `c75e25c3` | グラフ数値の更新（2 回目の update 後） |
| `3a2d762e` | `Built at commit` の説明を修正 |
| `f5906c2c` | ビルドのステップ表記を実ログに合わせる |
| `938ab041` | 記録表の崩れとノード数の修正 |

このほかにも報告書の文言だけを直した docs コミットが続く。いずれもコードとビルドには触れていない。branch は `impl/p0-20261129`、push はしていない。最終的な commit は `git log -- doc/work113/20261202-1600_ツール更新` で確認できる。
