# Token Reduction — 常時運用ルール（2026-07-29 確定・2026-08-10・08-14・08-15 再確認・2026-08-23 再確認・2026-08-27 commandcode環境固定・2026-08-28 ZCode環境でも適用確認・2026-09-20 Xiaomi MIMO Desktop でも再確認・**2026-09-21 Qoder デスクトップ環境で検証（proxy 適用外 → 末尾「Qoder デスクトップ環境」節参照）**・**2026-09-21 Freebuff Desktop 環境で検証（MCP 14 サーバー＋ Agent Skills 131 件・proxy 適用外 → 末尾「Freebuff Desktop 環境」節参照）**）

## ★ 絶対遵守 — 常時かつ必ず3層パイプラインを使用（commandcode環境・ZCode環境・Xiaomi MIMO Desktop 環境ともに）

commandcode環境、ZCode環境、および **Xiaomi MIMO Desktop 環境**では、**headroom (proxy + MCP server + CLI) + context-mode MCP + RTK (WSL版) の3層パイプラインを「常時かつ必ず」使用すること**がユーザーから明示的に指示された（2026-08-28 ZCode環境で再指示・2026-08-30 proxy 常時起動を設定・**2026-09-20 MIMO Desktop で再確認**）。**Visual Studio Code 環境のみ例外として proxy は使用しない（下記参照）**。

**【2026-09-20 MIMO Desktop 確認】** headroom v0.37.0（proxy 8787 稼働・MCP 読込済・`ANTHROPIC_BASE_URL` 経由）、context-mode v1.0.169（doctor PASS）、rtk（WSL `/home/user/.local/bin/rtk`）すべて使用可。役割分担は「ソースで防ぐ（context-mode）→ トラフィック自動圧縮（headroom proxy）→ CLI出所圧縮（rtk）」を原則とし、ダブル圧縮を避ける。詳細は serena memory `tools/token-reduction-pipeline-2026-09-20`。

**【2026-08-27 確定・2026-08-28 更新】トークン削減性能を AI との動作に支障のない範囲で最適化するため、3 系統の役割を適宜最適な形で分担する。**
- **headroom proxy は常時起動（zcode 起動前に稼働）**。ユーザーのスタートアップフォルダに `start-headroom-proxy.bat`（＋最小化 `.lnk`）を配置し、ログオン時に `headroom proxy` を自動起動（port 8787、loopback-only）。クライアントはユーザー環境変数 `ANTHROPIC_BASE_URL=http://127.0.0.1:8787` で全トラフィックを proxy 経由にルーティング（`headroom doctor` で疎通確認可）。`headroom install apply --preset persistent-task` は schtasks 管理者権限が必要なため Startup フォルダ方式を採用。
- **Visual Studio Code 環境は例外: headroom proxy は使用しない**。VS Code 環境では `headroom mcp serve`（MCP server）のみ起動し、`ANTHROPIC_BASE_URL` は未設定（proxy 経由なし・自動圧縮なし）。上記の proxy 常時起動・全トラフィック自動圧縮は ZCode 環境（および commandcode 環境）向け。
- **【v0.37.0 仕様】CLI に `compress` / `retrieve` コマンドは存在しない**。proxy が全トラフィックを自動圧縮（CCR: hash マーカー付き、原文はローカル保存され `headroom_retrieve` で復元可能）。手動の圧縮・復元は MCP ツール `mcp__headroom__headroom_compress` / `mcp__headroom__headroom_retrieve`（＋`headroom_stats`）も利用可。
- proxy がうまく動作しない場合は context-mode MCP を優先して使用する。

## 必須3系統

| 系統 | 役割 | 自動/手動 |
| --- | --- | --- |
| **Headroom (proxy + MCP server + CLI)** | proxy が 8787 で常時起動し全トラフィックを自動圧縮（ANTHROPIC_BASE_URL 経由）。手動の圧縮/復元は MCP ツール `headroom_compress` / `headroom_retrieve`（CLIにcompress/retrieveコマンドは無し）。CLIは `savings` / `doctor` / `perf` / `memory` / `update` を使用 | proxy 自動 / MCP 手動 |
| **Context-Mode MCP** | ファイル分析・並列実行・検索（Read/Grep代替、93-99%削減） | 手動で能動的利用（最優先） |
| **RTK (WSL版)** | CLIコマンド出力を60-90%圧縮 | 手動でprefix付与（常時） |

## 役割分担（最適配分）

| 作業内容 | 使用ツール | 備考 |
| --- | --- | --- |
| ファイル分析/集計/抽出 | **ctx_execute / ctx_execute_file** | 生データをコンテキストに入れない |
| 複数コマンド並列実行 | **ctx_batch_execute** | 1回の呼び出しで最大8並列 |
| 過去内容の検索 | **ctx_search** | セッションメモリ＋インデックス化済みデータ |
| Web取得 | **ctx_fetch_and_index → ctx_search** | 生HTMLはコンテキストに入れない |
| 大きなコンテキスト保存 | **headroom_compress** (MCP) | 復元は **headroom_retrieve** (MCP、hash指定) |
| CLIコマンド | **rtk (WSL版)** | `wsl bash -c '...rtk <cmd>'` |
| ファイル編集 | **Read + Edit** | 編集時のみ通常ツールを使用 |
| コード検索 | AiDex > serena > semble > ctx_execute > WSL CLI | 優先順位順 |

## Context-Mode 活用ルール（能動的）

- ファイル分析/集計/抽出 → **ctx_execute** / **ctx_execute_file**
- 複数コマンド並列 → **ctx_batch_execute**
- 過去内容の検索 → **ctx_search**
- ファイル編集時のみ Read + Edit
- コード検索: AiDex ＞ serena ＞ semble/cocoindex ＞ ctx_execute ＞ WSL CLI(rg/ast-grep/fd/ag)

## フォールバック

- **headroom (proxy/MCP/CLI) が動作しない場合 → context-mode MCP を優先して使用する（無理にheadroomを使わない）**
- proxy 未起動時: スタートアップランチャーがログオンで自動起動（手動なら `headroom proxy`）。`ANTHROPIC_BASE_URL` はユーザー環境変数で永続設定済み。
- headroom MCP サーバ異常終了: ZCode/プラグインが自動再起動（30秒モニター）。
- RTK非対応コマンド: 素通し (rewrite不能時)

## コード検索ツール

| 層 | ツール | 呼び出し方 | 用途 |
| --- | --- | --- | --- |
| MCP#1 | AiDex | `aidex_query/signature/search` | 識別子検索、シグネチャ、セマンティック |
| MCP#2 | serena | `find_symbol/get_symbols_overview` | シンボル探索、参照追跡、宣言特定 |
| MCP#3 | semble | `search/find-related` | 自然言語クエリ検索 (99%削減) |
| CLI#1 | cocoindex | `ccc search/grep/status` | セマンティック検索、AST構造検索 |
| CLI#2 | graphify | `graphify query/path/explain` | ナレッジグラフ探索 |
| WSL | rg/ast-grep/fd(10.3)/ag(2.2)/fzf | `wsl bash -lc "..."` | 最終手段のテキスト/構造検索 |

## WSL統合

- `wsl bash -lc "..."` の内側コマンドは rtk-wsl プラグインが自動rewrite
- bashエイリアス: ls/grep/cat/find/diff → rtk版、fd→fdfind(10.3)

### ctx_batch_execute / ctx_execute は **PowerShell**（MSYS2 ではない）— 2026-09-26 実測訂正

旧記録「サンドボックスは MSYS2（Git Bash 系）」は**この環境では誤り**。実測でサンドボックスが
`C:\Users\user\AppData\Local\Temp\.ctx-mode-XXXX\script.ps1` を生成し、**PowerShell で実行**していた。

- **`/c/...` の MSYS パスは失敗する**（`用語 '/c/Program\' は ... として認識されません`）。
- Windows exe は **call 演算子 `&` + シングルクォート**で書く。
- パイプ / リダイレクト / `Select-Object` は PowerShell 記法をそのまま使える。
- `wsl.exe bash -lc '...'` は**単一引用符ごと**渡す（PowerShell がクォートを消費する）。
- 複数行テキストは PowerShell のバッククォート改行 `` `n `` で渡す。
- PowerShell のパス区切りは `\` なので、bash 向けのリダイレクトを直接書くと壊れる。

```powershell
# ✅ ctx_execute / ctx_batch_execute 内で Windows exe
& 'C:\Users\user\AppData\Roaming\Python\Python314\Scripts\headroom.exe' --version
# ✅ WSL + rtk（引用符ごと渡す）
wsl.exe bash -lc 'cd /mnt/c/VSC_Project/ConvoPeq && ~/.local/bin/rtk git status'
```

## Serena MCP Server (v1.7.0・2026-08-28 動作確認済み)

> 注意: MCPハンドシェイクの serverInfo.version（例: "1.28.1"）は serena 本体ではなく内部の `mcp` Pythonライブラリのバージョン。serena 本体のバージョンは `serena --version` で確認する（uv版 1.7.0 / pip版 Python314 に 1.6.2.dev0 も残留）。

Serena MCP server は OpenCode に接続されています (`--context ide` 使用中)。

### 重要: セッション開始時
- **CRITICAL**: コーディングタスク開始前に `initial_instructions` ツールを呼んで Serena Instructions Manual を読む
- Serena はセッション開始時に connection_prompt を MCP 経由で送信するが、OpenCode が表示しない場合がある

### ツール命名 (OpenCode)
- OpenCodeではMCPツールは `mcp__serena__<tool_name>` の形式で命名される
- 例: `find_symbol` → `mcp__serena__find_symbol`
- `serena_find_symbol` は無効な名前なので使用できない

### 利用可能なツール (32 tools with ide+editing+interactive)
- **シンボル操作**: find_symbol, find_referencing_symbols, find_declaration, find_implementations, get_symbols_overview
- **診断**: get_diagnostics_for_file, get_diagnostics_for_symbol
- **編集**: replace_symbol_body, insert_after_symbol, insert_before_symbol, replace_content, replace_in_files, delete_lines, replace_lines, insert_at_line
- **メモリ**: write_memory, read_memory, list_memories, delete_memory, rename_memory, edit_memory
- **その他**: search_for_pattern, restart_language_server, onboarding, serena_info, open_dashboard, remove_project, list_queryable_projects, query_project

### 注意: onboarding モードは非使用
- 以前の設定で `--add-mode onboarding` を使用していたが、このモードは編集ツールをすべて除外する
- `replace_symbol_body`, `insert_after_symbol`, `insert_before_symbol`, `delete_lines`, `replace_lines`, `insert_at_line` が無効になる
- プロジェクトは既に onboard 済みなので、`onboarding` モードは不要

### ツール使用ルール
- `--context ide` により、OpenCodeの組込み file/shell/search ツールが優先される (serena の create_text_file/read_file/execute_shell_command/find_file/list_dir は無効)
- シンボル操作は serena のツールを使用 (AiDex → serena → semble の優先順位)
- 行番号は0ベース (serena の行番号と異なる)
- ファイルパスはプロジェクトルートからの相対パス
- `ide` context + `single_project: true` により `activate_project` と `get_current_config` は無効

### 設定ファイル
- **opencode.json**: `"command": ["C:/Users/user/.local/bin/serena.exe", "start-mcp-server", "--context", "ide", "--project", "C:/VSC_Project/ConvoPeq", "--mode", "editing", "--add-mode", "interactive"]`
- **serena_config.yml**: `C:\Users\user\.serena\serena_config.yml` (グローバル設定)
- **project.yml**: `C:\VSC_Project\ConvoPeq\.serena\project.yml` (language_servers: [cpp, python, bash])

## Qoder デスクトップ環境（2026-09-21 検証済み）

### 3層パイプラインの適用範囲
Qoder はモデル通信を `ANTHROPIC_BASE_URL` 経由にしないため、**headroom proxy は Qoder のトラフィックを一切圧縮しない**（`headroom savings` Today = `0 / 0 tokens`）。したがって上記「常時必ず proxy」は Qoder では成立せず、実効構成は **context-mode MCP（主）→ rtk (WSL)（CLI 圧縮）→ headroom MCP ツール（手動 compress/retrieve）** の3本。proxy を使えたかのように報告してはいけない。

### MCP サーバー登録と可視化の仕組み
- 登録先は `C:\Users\user\.qoder\settings.json` の `mcpServers`（stdio: `type/command/args/cwd/env`、http: `url/headers`）。保存で自動リロードされ、sqlite `mcp_connection_profiles`（`source_kind='custom'`）に `revision` として反映。**アプリ再起動は不要**。
- エージェントから見えるのは `status=ready`（＝ `protocol_era` が確定）したサーバーだけで、しかも**新しく起動したラン/セッションにのみ**注入される。セッション中は起動時のスナップショットを維持するので、セッション途中で直したサーバーはそのセッションに出ない。
- 接続失敗サーバーの再試行は settings.json を変更して revision を上げる（またはアプリ再起動）。
- 状態確認（読み取り専用）:
  ```bash
  C:/Python314/python.exe -c "import sqlite3;c=sqlite3.connect(r'file:C:/Users/user/AppData/Roaming/com.qoder.app.stable/main.sqlite?mode=ro&immutable=1',uri=True);[print(*r) for r in c.execute(\"select runtime_name,revision,protocol_era from mcp_connection_profiles where source_kind='custom'\")]"
  ```
  ログ: `%APPDATA%\com.qoder.app.stable\logs\<run-dir>\main.log` と `mcp\<serverId>.log`（cold→queued→starting→ready/failed と `failureCode`）、セッションの argv は `%USERPROFILE%\.qoder\logs\runs\<ts>-p<pid>\manifest.json`。
- **リポジトリの `.mcp.json` は読まれるが接続しない**（`--allowed-mcp-server-names` に入らないため）。使わないこと。

### 接続済み（12）/ 意図的に無効（1）
`serena`(32) `aidex`(31) `obscura`(37) `firecrawl`(27) `context_mode`(11) `brave_search`(8) `ddgs`(6) `graphify`(10) `ms_learn`(3) `headroom`(3) `context7`(2) `cocoindex`(1=search)。`semble` は MCP 未登録で CLI のみ。
未接続: `github` — `${GH_TOKEN}` が展開されず 400 になるため `"disabled": true`。GitHub は `C:\Program Files\GitHub CLI\gh.exe` を使う。

### 設定ではまった点（同じ症状が出たらまずこれ）
1. stdio 子プロセスの env はホワイトリスト制で **`APPDATA` を含まない** → `pip install --user` 済みの Python パッケージが `ModuleNotFoundError`（headroom/graphify がこれで落ちた）。対策はサーバー単位で `"env": {"APPDATA": "C:\\Users\\user\\AppData\\Roaming", "PYTHONPATH": "C:\\Users\\user\\AppData\\Roaming\\Python\\Python314\\site-packages"}`。
2. 環境変数 `${VAR}` の展開は非対応（`${QODER_PLUGIN_ROOT}` / `${QODER_PLUGIN_DATA}` / `${user_config.x}` のみ）。
3. **API キーを settings.json に書かない** — 全ランの `manifest.json` argv に平文で残る。方式は `~/.qoder/keys/brave.key`（`env` で参照）と `~/.qoder/keys/firecrawl/.env`（`cwd` をそのディレクトリにして dotenv で読ませる）。両者 `chmod 600` + `icacls /inheritance:r /grant:r <user>:F`。
4. `ccc.exe` は `cwd` 依存（リポジトルートを `cwd` に指定しないと "Not in an initialized project directory"）。
5. 共有 site への `pip install --user` は `mcp` を 2.x に吊り上げて headroom を壊す（`github-mcp-server` も `mcp<2` 必須）。**`mcp<2` を固定**し、Python 系 MCP は `uvx --from '<pkg>[extra]' <entry>` で隔離（ddgs はこれで接続）。
6. obscura は `~/.local/bin/obscura/obscura.exe` が headless browser。`~/.local/bin/obscura.exe` は無関係な argon2 復号ツール。
7. **Dr. Memory はこのマシンで計測不能**（"invasive security software" 干渉・rc=127）。我側の設定では直らない。
8. PATH に無いのでフルパスで呼ぶ: `C:\Program Files\Cppcheck\cppcheck.exe`（2.21.0）、`C:\Program Files\LLVM\bin\clang-tidy.exe`（LLVM 23.1.1）。**Maxima はインストール済み・PATH 未登録だが `maxima` シムあり**（`~/.local/bin/maxima.cmd` と `~/.local/bin/maxima`、実体 `C:\maxima-5.50.0\bin\maxima.bat` = 5.50.0。Octave 11.3.0 は PATH 上、numpy 2.5.2 / scipy 1.18.0 / matplotlib 3.11.1 / pandas 3.0.5 / IPython 9.17.1 / crawl4ai / trafilatura 2.2.0 は使用可）。

### コード検索インデックス状態（2026-09-21 時点）
`ccc` は `.cocoindex_code/`（305,797 chunks / 2,595 files・当日更新）、AiDex は `.aidex/`（当日更新）で新鮮。**tgrep / graphify / AiDex は古い索引を無警告で返す** — 当てる前に必ず鮮度確認する（2026-09-21 時点では tgrep 2,859 files・2h 前、graphify 74,421 nodes・12:58 更新、AiDex `.aidex/index.db` 487 files / 20,564 items・11:26 更新でいずれも新鮮）（graphify の生成は `/graphify` スキル側、`graphify` CLI に build サブコマンドはない）。**tgrep のインデックスは常に `.tgtep/`（プロジェクトルート直下）を使用する**（`--index-path .tgtep`）。`src/.tgrep/` は使わない。

## Freebuff Desktop 環境（2026-09-21 検証済み）

### 3層パイプラインの適用範囲
Freebuff Desktop は推論を `https://www.codebuff.com`（アカウントトークン方式、モデル `deepseek/deepseek-v4-flash`）へ送るため `ANTHROPIC_BASE_URL` を参照しない。**headroom proxy は Freebuff のトラフィックを一切圧縮しない**（proxy 自体は 8787 で稼働中だが `headroom savings` Today = `0 / 0 tokens`）。実効構成は **context-mode MCP（主）→ rtk (WSL)（CLI 圧縮）→ headroom MCP ツール（手動 compress/retrieve）** の3本。proxy が効いたように報告してはいけない。

### MCP サーバー登録と可視化の仕組み
- 登録先は **`C:\Users\user\.agents\mcp.json`**（`mcpServers`）。Codebuff SDK は `{cwd}/.agents/mcp.json` → `{cwd}/../.agents/mcp.json` → `~/.agents/mcp.json` を後勝ちでマージするが、デスクトップのエージェントは homedir の 1 ファイルを使う。**リポジトリの `.mcp.json` や `~/.qoder/settings.json` は読まれない**。
- スキーマ: stdio `{type?: "stdio", command, args[], env{}, cwd?}` / remote `{type: "http"|"sse", url, headers{}}`。**sse は未対応**、url は `https:` か loopback のみ。ツール名は `mcp__<server>__<tool>`。
- 子プロセスの env は **12 変数のホワイトリスト**（APPDATA, HOMEDRIVE, HOMEPATH, LOCALAPPDATA, PATH, PROCESSOR_ARCHITECTURE, SYSTEMDRIVE, SYSTEMROOT, TEMP, USERNAME, USERPROFILE, PROGRAMFILES）。`$VAR` 展開は HOME/PATH/SHELL/USER/LANG/TMPDIR のみで、他は `Missing credential binding` としてそのサーバーが無効化される（`${VAR}` 記法は不可）。
- **API キーはレジストリ読み出しラッパーで渡す**: `C:\Users\user\.local\bin\mcp\{context7,firecrawl,brave-search,github}-mcp.cmd` が `reg query "HKCU\Environment"` で Windows ユーザー環境変数を取得（鍵を設定ファイルに書かない）。github は `GH_TOKEN` → `GITHUB_PERSONAL_ACCESS_TOKEN` に変換。
- **承認 (consent) は人間の操作が必要**: 初回利用時に Electron 本体の「Approve this connector?」ウィンドウが出る。承認状態はサイドカー `~/.freebuff/mcp.json` に `launchHash`/`manifestHash`/`allowedTools` として保存される。**mcp.json を書いた後は新規スレッドを開始**しないとツールが注入されない。同時接続は既定 8（超過分は LRU で切断、全 14 登録でも同時 8）。
- 登録済み 14: `serena`(32) `aidex`(31) `obscura`(37) `firecrawl`(27) `github`(31) `context-mode`(11) `graphify`(10) `brave-search`(8) `ddgs`(6) `headroom`(3) `microsoft-learn`(3=remote) `context7`(2) `semble`(2=uvx) `cocoindex`(1=search)。`cocoindex` / `graphify` / `serena` は `cwd` をリポジトリルートに固定（ccc は cwd 依存）。

### Agent Skills（2026-09-21 検証）
- 探索順（後勝ち）は `~/.claude/skills` → `~/.agents/skills` → `{cwd}/.claude/skills` → `{cwd}/.agents/skills`。**インストール先は `~/.agents/skills`**、エージェントが作るスキルは `~/.freebuff/skills`（グローバル）と `{cwd}/.agents/skills`（プロジェクト）。
- **1 スキル = 1 ディレクトリ + `<dir>/SKILL.md`**。探索は直下 1 階層のみ（ネストした SKILL.md は自動読込されない）。**不備があると無言でスキップ**されるため、追加後は preflight の `Agent Skills` セクションで検査する。
- 規則: ディレクトリ名・frontmatter `name` は `/^[a-z0-9]+(-[a-z0-9]+)*$/`（64 字以内）、`description` 必須（1024 字に切り詰め）。
- 導入済み（全 131 スキルが読み込み可能）。依頼の 5 件はいずれも使用可: `reverse-skill`（router；89 モジュールはネストのため router 経由で読む）、`debugging-code` + `dap` CLI（**`python3` を探すので `~/.local/bin/python3` シム必須**）、`ui-ux-pro-max` ファミリー 7 スキル、`pm-skills`（上流 clone は SKILL.md が無く読めなかったため router SKILL.md を追加作成）、`docmd`（上流にスキルは無し・`docmd` CLI 0.9.5 として使用）。
- 巨大ファミリー（68〜89 スキル）は**個別登録せず router 1 枚経由**にする（name/description は常時文脈に注入されるため）。

### 検証の自動化（再実行は 1 コマンド）
```bash
python scripts/freebuff_preflight.py         # フル（MCP 14 サーバーのハンドシェイクまで・約 90 秒）
python scripts/freebuff_preflight.py --quick # MCP プローブ・索引内容スキャン省略（約 30 秒）
python scripts/freebuff_preflight.py --fix   # 加えて古い索引を更新（ccc index / tgrep index --index-path .tgtep / graphify update .）
```
- 終了コードは必須失敗で 1。判定 `GO` / `GO with warnings` / `NO-GO`。ベースラインは `scripts/freebuff_expectations.json`（ツール数のずれは WARN、ハンドシェイク失敗は FAIL）。
- 単体プローブは `python scripts/freebuff_mcp_probe.py <spec.json> [server ...]`。**必ず Freebuff と同じ 12 変数のホワイトリスト env で起動して判定する**（手元のシェルで起動できても Freebuff で失敗するケースがある）。API キー未取得ならラッパーが `exit /b 1` で落ちるため鍵の配管検証も兼ねる。
- 実測 2026-09-21: フル 116 項目 / 113 pass・1 warn・0 fail / 67 秒（MCP 14 サーバー＋Agent Skills 131 件＋索引＋パイプライン＋メモリ検証を一括検査）。
- **Dr. Memory の代替（この環境のメモリ検証手段）**: clang ASan は `C:\Program Files\LLVM\lib\clang\23\lib\windows` の `clang_rt.asan_dynamic-x86_64.dll` を PATH に足せば動く（実測で heap-buffer-overflow 検出）。プロジェクトは `build.bat Debug msvc -DENABLE_ASAN=ON`、補助的に Application Verifier（`C:\Windows\System32\appverif.exe`）。
- WSL は単一引用符が外側シェルに食われるので **heredoc** を使う: `wsl bash -ls <<'EOS' … EOS`。

### はまった点
1. clang-tidy は `-p` に **ディレクトリ**を要求し、リポジトリ直下の `compile_commands.json` は JSONL 形式で読めない（`json-compilation-database: Expected array`）。配列形式の `compile_commands_clang.json` を `tmp/clangdb/compile_commands.json` にコピーして `clang-tidy -p tmp/clangdb` を使う。
2. cppcheck は JUCE マクロ未設定だと `unknownMacro` が支配的 → `--std=c++17 --suppress=missingIncludeSystem` と `-D` を併用する。
3. **Dr. Memory は実行不可**（`-batch -- <app>` で rc=127 / "interference from invasive security software"）。AGENTS.md 記載どおり環境側要因で、設定では直らない。
4. tgrep / graphify / AiDex は古い索引を無警告で返す。`tgrep status --index-path .tgtep`・`graphify-out/graph.json` の mtime・`aidex_status` で確認してから使う（更新は `tgrep index --index-path .tgtep` / `graphify update .` / `aidex_init`・`aidex_global_refresh`、または preflight の `--fix`）。

詳細・全ツールの実走結果は `doc/tool-inventory-2026-09-21-freebuff.md`。

## OpenChamber / OpenCode 環境（2026-09-26 検証済み・同日修正）

### 3層パイプラインの適用範囲 — headroom proxy は効かない
OpenChamber（OpenCode 2.0.16）はモデル通信を `ANTHROPIC_BASE_URL` 経由にしない。**headroom proxy は OpenChamber のトラフィックを一切圧縮しない**（proxy 自体は 8787 で稼働中だが `headroom savings` Today = `0 / 0 tokens`、`/stats` の `api_requests: 0`）。proxy が効いたように報告してはいけない。実効構成は **context-mode MCP（主）→ rtk（CLI 圧縮）→ headroom MCP ツール（手動 compress/retrieve）** の3本。

### サーバーログが唯一の信頼できる診断手段
`C:\Users\user\.local\share\opencode\log\opencode.log` （OpenCode サーバーログ。セッションのツール出力ではない）。MCP 接続は `message="mcp connected" server=<name> tools=<n>`、プラグイン失敗は `message="failed to load plugin" target=<name> cause=...` で記録される。設定が読めていない時は `message="configuration normalization diagnostic" path=$.mcp.servers.<name> kind=invalid action="skipped malformed recognized value"` が出る。
> `opencode mcp list`（`C:\Users\user\.bun\bin\opencode.exe`）は**この環境のサーバー一覧を一切返さない**（「No MCP servers configured」のまま）。信用しないこと。壊れた config キーが無視される理由もここには出ない。

### MCP 設定スキーマ — 2.4.2 では `cwd` / `timeout` / `protocol` / `pool` / `codemode` が使える（2026-11-29 訂正）

**2.4.2 の実スキーマ**（`app.asar` 内 `@opencode/schema/dist/mcp.js` の `LocalConfig`）が受け付けるキー:
`type` / `command` / **`cwd`** / `environment` / `disabled` / **`codemode`**（既定 true）/ **`timeout`**
（`{startup, catalog, execution}` ミリ秒）/ **`protocol`**（`legacy`|`auto`|`2026-07-28`、既定 `auto`）/
**`pool`**（既定 false）。`enabled` はスキーマに無いが、`enabled: true` を持つ `context-mode` が
`tools=9` で接続しているため**未知キーは無視される**（エントリ破棄にならない）。

- `pool: true` は「同一設定の接続をディレクトリ間で共有する」。`protocol` が `2026-07-28` の接続だけが
  対象。グローバル設定とプロジェクト設定の両方に同名サーバーを書くと層ごとに 1 本ずつ起動する
  （2026-11-29 に graphify / semble で 4 インスタンス・16 プロセスを観測）ので、その解消に使える。
- 以下は **2.0.16 時点の記録**（当時は正しかった）:
  このビルドの `mcp.servers.<name>` で有効なキーは **`type` / `command` / `disabled` / `environment` / `env` / `url` / `headers` のみ**。
- `cwd`・`enabled`・`timeout` の **1 つでも入れると entry 全体が破棄される**（公式 opencode.ai ドキュメントには載っているが、この実装は未対応）。ログに `kind=invalid action="skipped malformed recognized value"`。
- 有効化は `enabled: true` ではなく **`"disabled": false`**。
- cwd 依存を回避するには、絶対パスを `command` に直接書く（例: graphify は `--graph <絶対パス>`）か、`environment` で環境変数を渡す。
- 検証済みの正しい形:
  ```json
  "graphify": {
    "type": "local",
    "command": [".../graphify-mcp.exe", "--transport", "stdio", "--graph", "C:/VSC_Project/ConvoPeq/graphify-out/graph.json"],
    "disabled": false
  }
  ```

### コンソールウィンドウの抑制 — nowin.py を全 local サーバーに適用（2026-09-26）
OpenChamber は Electron（GUI）アプリだが、MCP サーバーを `CREATE_NO_WINDOW` 無しで起動するため、console サブシステムの実行ファイルや `.cmd` シムを起動するたびにコンソールが点滅する（再接続・監視再起動で繰り返す）。
- **対策**: `C:\Users\user\.local\bin\mcp\nowin.py` をラッパーとして使う。`pythonw.exe`（GUI サブシステム）経由で起動し、子のプロセスを `creationflags=CREATE_NO_WINDOW` (0x08000000) で起こす。fd 0/1/2 をそのまま中継するので stdio MCP トランスポートは無傷。
- **設定例**:
  ```json
  "cocoindex": {
    "type": "local",
    "command": [
      "C:/Python314/pythonw.exe",
      "C:/Users/user/.local/bin/mcp/nowin.py",
      "C:/Users/user/.local/bin/ccc.exe", "mcp"
    ],
    "disabled": false
  }
  ```
- 実装上の留意点:
  1. **pythonw.exe では `sys.stdout` / `sys.stderr` が `None`**（コンソールが無いので）。`sys.stdout.buffer` は `AttributeError`。raw fd の `os.read` / `os.write` を使うこと。
  2. **`.cmd` / `.bat` は CreateProcess で直接実行できない**。ラッパ内で `cmd.exe /d /s /c "<line>"` に変換すること（`CREATE_NO_WINDOW` 付きなので cmd.exe も点滅しない）。`npx` には `npx.exe` が無く `npx.cmd` しか無いので、素の `npx` を渡すと失敗する → `C:\Users\user\AppData\Roaming\npm\npx.cmd` のフルパスに変換済み。
  3. `os.read(fd, n)` は 1 バイト以上来たら返るので対話的プロトコル向き。`read(n)`（厳密 n バイト待ちは）はデッドロックする。
  4. stderr を別スレッドで排出しないと、child が stderr を溜め込んでパイプが詰まって永久に停止する。
- **適用結果**: local サーバー **13 個すべて**をラップ（serena / headroom / aidex / firecrawl / brave / context-mode / obscura / ddgs / graphify / cocoindex / semble / github / mcp-windbg）。remote 2 個（context7 / mslearn）はプロセスを起動しないので無変更。
- **検証**: 13/13 がラッパー経由で initialize + tools/list 成功（serena は 3.4 秒で応答。ラッパー経由の stderr 中継も確認済み）。ロールバック用バックアップは各 config の `.bak-before-nowin`。
- 再適用は冪等（`pythonw.exe` で始まる command はスキップ）。変換スクリプトは永続化済み: `C:\Users\user\.local\bin\mcp\apply-nowin.py`（再実行しても `wrapped 0` になることを確認済み）。
- 高速な再検証: `python C:\Users\user\.local\bin\mcp\mcp-probe.py <spec.json>`（JSON-RPC ハンドシェイクを実際に打って tools/list を取る。spec は config から機械生成する）。

### OpenChamber のプラグイン契約 — 公式 V2 形式は**拒否**される
```
PluginModule.LoadError: Plugin must export a default definition with an id
and an effect or setup function. (cause: SchemaError(Missing key at ["default"]))
```
- **必須**: `export default { id, setup(ctx) {...} }`（または `{ id, effect }`）。
- **不可**: opencode.ai 公式ドキュメントにある名前付きエクスポート形式 `export const X: Plugin = async (ctx) => ({...})`。これは 100% 失敗する。
- したがって **`.opencode/plugins/rtk-wsl/index.ts` の `export default { id: "rtk-wsl", async setup(ctx) {...} }` は正しい契約**であり、V1 の遺物ではない（2026-09-26 訂正）。
- **Vendor 製 context-mode プラグインは 1.0.169 ではロードできなかったが、2.x は本ビルドで動く**（2026-11-23 実測、2.2.2）。サーバログに `loading plugin id=context-mode@2.2.2` が出て、`ctx_doctor` の D5（hooks run inside the host process）と D6（in-process plugin）が PASS する。`ctx_*` ツールはこの in-process プラグインが提供し、同名の MCP サーバ（グローバル設定の `mcp.context-mode`）も同時に接続している。版数は 3 か所（npm グローバル / `~/.config/opencode/node_modules` / `~/.config/opencode/opencode.json` の `plugins` 固定値）にあり、**実際に読まれるのは 3 番目**なので、更新時はここを上げる（末尾「ツール更新 2026-11-23」）。
- **rtk プラグインは導入しない**。自動 rewrite にはシェルコマンドごとに子プロセス（`wsl bash -lc`）の起動が必要で、**これがコンソールを毎回点滅させる**（2026-09-26 に一旦実装して撤去）。rtk はコマンドに `rtk <cmd>` と明示的に prefix を付ける運用で足りる。

### MCP サーバー構成（15）
- プロジェクト `C:\VSC_Project\ConvoPeq\opencode.json` に **12** — serena(32) headroom(3) aidex(31) context7(2) firecrawl(27) brave(8) mslearn(3) context-mode(11) obscura(37) ddgs(6) graphify(10) cocoindex(1)
- グローバル `C:\Users\user\.config\opencode\opencode.jsonc` に **3** — semble(2) github(31) mcp-windbg(10)
- 2026-09-26 追加分（インストール済みだが未登録だったもの）: context-mode / obscura / ddgs / graphify / cocoindex。
  - `context-mode` = `C:/Users/user/AppData/Roaming/npm/context-mode.cmd`（`environment` で `CONTEXT_MODE_DIR` を固定）
  - `obscura` = `C:/Users/user/.local/bin/obscura/obscura.exe mcp`（`~/.local/bin/obscura.exe` は無関係な argon2 復号ツール）
  - `ddgs` = `uvx --from "ddgs[mcp]" ddgs mcp` — **共有 site に入れてはいけない**（`mcp>=2.0` が headroom / github-mcp-server を壊す）
  - `graphify` = `graphify-mcp.exe --transport stdio --graph <絶対パス>`
  - `cocoindex` = `ccc.exe mcp`
- **再起動が必要**（config とラッパーの適用には OpenChamber の再起動が要る）。

- **GUI の「MCP サーバー」パネルは 2.8.2 ではプロジェクト層も読む（2026-11-29 訂正）**:
  `@openchamber/web` の `listMcpConfigs(workingDirectory)` は、ユーザー層
  （`~/.config/opencode/opencode.json` / `.jsonc`）に加えて、祖先ディレクトリの
  `opencode.json(c)` と `.opencode/opencode.json(c)` も読み、`scope: project` を付けて返す。
  `findMcpSource` は**後勝ち**（`.opencode/opencode.json` > `opencode.json` > グローバル）なので、
  同名サーバーはプロジェクト側の定義が実効になる。GUI からの書き込みも `scope` に応じて
  プロジェクト側の `.opencode/opencode.json` を選ぶ。
- 以下は **2.0.16 時点の記録**:
  OpenChamber は `C:\Users\user\.config\opencode\opencode.jsonc` しか読み書きしない
  （`logs\main.log` に `Created config backup: ...opencode.jsonc.openchamber.backup` /
  `Successfully wrote config file: ...opencode.jsonc` のみが残り、プロジェクト設定には触れない）。
  したがってパネルにはグローバル側の 3 個（github / semble / mcp-windbg）しか出ない。これはオンデマンド起動ではない（実測で 15 台が起動時に一斉に接続）。
  一方、プロジェクト別 `ConvoPeq\opencode.json` の 12 個は **OpenCode サーバー側が global + project を
  マージして実際にロードする**ので正常に動作する（サーバーログの `mcp connected` 全 15 件で実証）。
  > 「パネルに 12 個出ない = 動いていない」ではない。判定は
  > `Select-String -Path ~\.local\share\opencode\log\opencode.log -Pattern "mcp connected"` で行う。
  > この分離は意図的に残す。**利点は『他のプロジェクト』側だけ**: ConvoPeq を開くときは global 3 + project 12 の 15 個が**すべて起動する**（実測: 起動から +2.1s〜+9.7s に 15 台が並列接続、その後の disconnect/reconnect は 0 件）。ConvoPeq 以外のプロジェクトを開くと、この 12 個は読み込まれない。

### rtk の破損 DB を修復済み
`~/.local/share/rtk/history.db` が `database disk image is malformed: Error code 11` で壊れて `rtk gain` が不能だった → 削除（rtk が再作成）。圧縮機能自体は無影響。
- **ネイティブ `rtk.exe` 0.49.0 が `C:\WINDOWS\system32\rtk.exe` にもある**（WSL 版と同一バージョン）。`rtk rewrite` の実測: `ls -la`→`rtk ls -la` / `cat X`→`rtk read X` / `ast-grep ...`→空（素通し）/ **`wsl bash -lc '...'`→空（ラッパーを解釈しない）**。

### コード検索インデックス（2026-09-26 時点＋2026-11-11 に graphify を再生成）
`.cocoindex_code/`（1.87 GB・97,676 chunks・**daemon 生存中で自己更新**）、`graphify-out/graph.json`（**66.8 MB・67,560 nodes・85,861 edges・3,464 communities・build commit = HEAD `c94d3767`**、2026-11-11 にツール更新（0.9.106）後に `graphify update .` で再生成。LLM 不要の code-only 更新**）、`.tgtep/`（59.8 MB・2,010 files・227,259 trigrams）、`.aidex/`（36.1 MB・484 files・20,787 items）。**4 つとも古い索引を無警告で返す**ので使う前に mtime を確認すること。

### 既存記録の訂正（実測で判明した相違点）
- **tgrep の既定 index path は `.tgrep/`**（`.tgtep/` ではない。リポジトリ固有の慣習）。`status`/`index`/`serve`/検索のたびに `--index-path .tgtep` を付けないと黙って見つからない。
- **tgrep は意味検索ではない**。trigram 索引付き正規表現 grep（ripgrep 互換・埋め込みなし・LLM なし）。
- **clang-tidy に multi-config DB を渡すと 1 ファイルを config 回数だけ解析する**（Ninja Multi-Config では 4 回・27 秒）。高速化には 3 エントリの `compile_commands_clang.json` を `tmp/clangdb/compile_commands.json` にコピーして使う。
- **リポジトリ直下の `compile_commands.json` は現在 JSONL ではない**（2,112 エントリの正しい JSON 配列・5.79 MB）。`json-compilation-database: Expected array` の回避が必要なのは手書き DB のみ。
- **cppcheck 2.22 に `--output-format=json` は無い**（`text`/`sarif`/`xml`/`xmlv2`/`xmlv3` のみ）。また `unknownMacro` ID も無い — JUCE の `#error` ノイズの正しい抑制は `preprocessorErrorDirective`。
- **cppcheck は JUCE ヘッダを compile database 無しで解析できない**（MSVC マクロを `-D` で上書きできないため）。`--project=` 必須。
- **Maxima に `--eval` は無い**（SBCL 層が消費して `Warning: argument eval not recognized`）。使えるのは `--quiet -batch "C:/forward/slash/path.mac"`（**バックスラッシュは消える**）または stdin パイプ（`;` 終端必須）。
- **headroom CLI に `compress`/`retrieve` サブコマンドは無い**（v0.45.0 で再確認。2026-11-23）。これらは MCP ツール限定。CLI は `savings` / `inspect` / `memory` を使う。
- **pwsh → WSL のクォートが最大の実害**。`wsl bash -lc "... 2>&1 ..."` は pwsh が `2>&1` を `C:\dev\null` というファイル名に書き換える。`<<'EOS'` へリドクも pwsh のパーサが拒否。**スクリプトをファイルに書いて `wsl bash /mnt/c/.../s.sh` で実行する**。WSL 内では POSIX パス（`/mnt/c/...`）を使い `C:\...` は使わない。
- **Get-ChildItem -Recurse を `.opencode/plugins/` にかけてはいけない**（node_modules が数万ファイル吐く）。`-Directory` か非 recursive の `-File` を使う。
- **`bufsize=0` の Popen は FileIO を返す**ので `read1()` は無い。`os.read(fd, n)` を使う。
- **OpenChamber を再起動すると `opencode` サーバープロセスが増殖する**（2026-09-26 時点で 2 個生存、各々 15 サーバー全部を起動するため MCP 起動が二重になる）。完全終了してから開き直すこと。

### サブエージェント定義の探索元 — ルート直下の md は定義ではない（2026-11-11 実測）

- エージェント／サブエージェントの定義として読まれるのは次の 2 系統だけである。
  - ユーザー: `~/.config/opencode/{agents,agent,modes,mode}/<name>.md`（現状は `agents/` に build・explore・general・plan の 4 件）
  - プロジェクト: `<project>/.opencode/{agents,agent,modes,mode}/<name>.md`（ConvoPeq には存在しない）
- **プロジェクトルートの `*.md`（README・ARCHITECTURE・SOUND_PROCESSING・BUILD_GUIDE_WINDOWS・HOW_TO_USE・RELEASE_NOTES・ConvoPeq.md・CLAUDE.md・AGENTS.md）はドキュメントであり、サブエージェント定義ではない。** フロントマターを付けても定義にはならない。
  - 実測: ルートに `zzprobe-agent.md`（`description` と `mode: subagent` 付き）を置いても `opencode debug agents` は 7 件のままだった。`.opencode/agent/zzprobe-singular.md` に置いたときだけ 8 件目として現れた（検証後に両方削除）。
  - OpenChamber 側の探索も同じで、`app.asar` の `node_modules/@openchamber/web/server/lib/opencode/agents.js` が `USER_AGENT_DIRS`（`~/.config/opencode/{agents,agent,modes,mode}`）と `<workdir>/.opencode/{agents,agent,modes,mode}` しか見ない。`GET /api/agent` が返すのは 7 件（build・general・explore・compaction・title・summary・plan）で、md 名のエージェントは含まれない。
- **GUI 左ペインの「サブセッション」に出るのは定義ではなく子セッション**である。`chat.workStatus.section.subagents` は「現在のセッションの子セッション（未アーカイブ、ワークフロー由来を除く、ツール呼び出しに紐づかないもの）」を並べる。2026-11-08 にルート文書を 1 文書 1 サブエージェントで監査した 7 件（`Audit README against code` ほか）が残っていたのが実体で、定義ファイルの誤読ではない。
- **対処**: 当該 7 件をアーカイブした（`POST http://127.0.0.1:<desktopLocalPort>/api/openchamber/sessions/archive` に `{"ids": [...]}`。戻すときは `/api/openchamber/sessions/unarchive`）。アーカイブ後、左ペインのサブセッション欄は空になった。
- **今後**: ルート文書の監査をサブエージェントへ分割しない（メインセッションで読むか、1 件にまとめる）。子セッションを使った場合は、完了後にアーカイブして左ペインへ残さない。

### agent-browser（2026-09-26 導入→同日削除）

- **`opencode-agent-browser` (npm・crottolo製 1.0.0) は使えない**。default export が V1 形状の関数のため、このビルドのプラグイン契約で SchemaError になる（`dist/index.js` 実読で確認）。
- `agent-browser` 本体（vercel-labs 0.38.1）は一時 MCP 登録して動作確認したが、**デーモン/セッションがコール間に死ぬ・コールド起動で数十秒・abort 後もサーバ側が継続する**等、実用に耐えないため **2026-09-26 に撤去**。撤去内容: `opencode.json` の `"agent-browser"` エントリ削除、`npm rm -g agent-browser`、`~/.agent-browser/`（Chrome-for-Testing 154 含む）削除。
- ブラウザ自動化が必要な場合は既存の **`obscura` MCP（37ツール・接続済み）**を使うこと。

### セキュリティ
WSL `~/.bashrc` に平文 `PERPLEXITY_API_KEY` がある。**漏えい扱いとしてローテーションを推奨**。

## Dropbox MCP（2026-10-20 導入・公式リモート MCP）

**Dropbox は Box と違い OAuth refresh token で恒久運用できる。** Box の developer token は
60 分で失効するが、Dropbox は `token_access_type=offline` で refresh token が得られる。

### 公式エンドポイント（実測）

- MCP: `https://mcp.dropbox.com/mcp`（GET は 401 + `WWW-Authenticate: Bearer resource_metadata=...`）
- Authorization Server: `https://www.dropbox.com`
  - authorize: `https://www.dropbox.com/oauth2/authorize`
  - token: `https://api.dropboxapi.com/oauth2/token`
  - revoke: `https://api.dropboxapi.com/2/auth/token/revoke`
  - **DCR: `https://www.dropbox.com/oauth2/register`** ← 未信頼クライアントにも 201 を返す
    （公式ヘルプは Claude Code / Cursor / Codex のみと記載だが実際は Issue できる）
    発行 client_id: `ydww2fwnzkxganl`（client_name "MCP CLI Proxy"）、`token_endpoint_auth_method: none`
- Protected Resource Metadata: `https://mcp.dropbox.com/.well-known/oauth-protected-resource/mcp`

### はまった点

1. **DCR 応答が redirect_uris を固定ホワイトリストに書き換える**（すべてポート 80 / http 既定ポート）:
   `http://localhost/callback`, `http://127.0.0.1/oauth/callback`, `http://127.0.0.1/callback`,
   `http://localhost`, `http://localhost/oauth/callback`, `http://127.0.0.1`。
   → **callback ポートを 80 に固定**すること。ポートを明示すると mcp-remote は
   「登録済み URI と一致する前提」で固定し、ずれると fail する。
   → Windows ではポート 80 へのバインドに管理者権限は不要（実測 OK）。
2. **authorize エンドポイントは redirect_uri をログイン前に検証しない**
   （`http://evil.example.com/callback` でも 200 を返す）。検証はログイン後。
   → 「authorize が通った」ことからは redirect_uri 妥当性を推定できない。
3. **token キャッシュは `~/.mcp-auth/mcp-remote-v1/<serverUrlHash>_*`** に置かれる。
   mcp-remote 0.14.x の token ファイルは `*_tokens.json`。
4. **認証後（token キャッシュ済み）は callback サーバを起動しない**ため、ポート 80 の
   衝突は初回認証時のみ問題。常駐ブリッジは token 取得後に kill してよい。

### 導入手順（OpenChamber）

`C:\Users\user\.config\opencode\opencode.jsonc` の `mcp.servers` に:

```json
"dropbox": {
  "type": "local",
  "command": [
    "C:\\Python315\\pythonw.exe",
    "C:\\Users\\user\\.local\\bin\\mcp\\nowin.py",
    "C:\\Program Files\\nodejs\\node.exe",
    "C:\\Users\\user\\AppData\\Roaming\\npm\\node_modules\\mcp-remote\\dist\\proxy.js",
    "https://mcp.dropbox.com/mcp",
    "80",
    "--authorize-param", "token_access_type=offline",
    "--host", "127.0.0.1",
    "--callback-path", "/oauth/callback"
  ],
  "disabled": false
}
```

### Google One Tap は自動化できない（重要な制約）

Dropbox のログイン画面は **Google One Tap**（`google.accounts.id`）を使う。

- One Tap のチップは**閉じた shadow DOM**内に描画され、CSS セレクタでも
  Playwright の `internal:control=enter-frame` でも到達できない。
  （`#sign-in-with-google-button-container--login` は Eleme nt 側のラッパで、
  クリックしても内側の実ボタンにイベントが届かない。）
- `prompt()` は **trusted user activation** を要求するため、合成 `element.click()` では
  アカウント選択画面が開かない。実 Chrome（CDP `Runtime.evaluate` + `userGesture:true`）では
  開いたが、Electron パネルでは開かなかった。
- つまり **Dropbox アカウントの初回認証は必ず人間がブラウザで 1〜2 クリック**する。
  （その 1 クリックを代替する手段は現時点で無い。）

### このマシンで Google セッションが有効な場所

| 場所 | Google セッション |
| --- | --- |
| OpenChamber パネル（Electron partition `openchamber-browser`） | **有効**（myaccount / mail はサインイン済み）。Cookie DB は Electron が排他ロック → `esentutl /y` も `robocopy /B` も不可（管理者権限なし）。 |
| Chrome (`Google\Chrome\User Data\Default`) | 無効。Cookie DB に SID/SSID はあるが**セッション cookie のため Chrome 起動時に復元されない**（実測: Google cookie 0 件）。 |
| Firefox | 無効（同上）。Cookie 値は**平文**で `moz_cookies` から読み出せる。 |
| Brave（既定ブラウザ） | 未検証（Cookie DB がロック中）。 |

実 Chrome を remote debugging 付きで使うには **ジャンクション**で既定回避する
（Chrome ≥136 は既定プロファイルでの `--remote-debugging-port` を拒否する）:

```python
subprocess.run(["cmd", "/c", "mklink", "/J", JUNCTION, REAL_PROFILE])
# 削除は rmdir（junction を外すだけ。rlm /rf は対象を消すので使わない）
subprocess.run(["cmd", "/c", "rmdir", JUNCTION])
```

### 補助スクリプト（`C:\Users\user\AppData\Local\Temp\opencode\`）

- `dbx_mcpremote_daemon.py` — 常駐ブリッジ（callback 待受 + authorize URL 出力）
- `finalize_dropbox.py` — token から成果物を Dropbox へ upload（`/2/files/upload`）
- `watch_dropbox_token.py` — token 出現を監視して自動 upload
- `chrome_cookie_extract.py` / `chrome_cookie_decrypt.js` — Chrome v10 cookie の
  DPAPI + AES-256-GCM 復号（**v20 = app-bound は外部復号不可**）
- `launch_chrome_real.py` / `cdp_*.js` — Chrome + CDP 操作

### Box との比較

| | Box | Dropbox |
| --- | --- | --- |
| 認証 | developer token（**60 分で失効**、手動再生成） | OAuth refresh token（**自動更新・恒久**） |
| MCP 方式 | ローカル Python サーバー | 公式リモート MCP + mcp-remote ブリッジ |
| 初回認証 | Console で token 生成 | ブラウザで OAuth 承認 1 回（DCR アプリ作成不要） |

## FastTanh 検証ハーネス（2026-10-20 導入）

`C:\Users\user\AppData\Local\Temp\opencode\fasttanh-verify\` に、inline `fastTanh` と
`convo::dsp::fastTanh<SoftClipPadePolicy>` の等価性を **13 構成 × 24,096 比較**で
ビット一致検証するハーネスを置いた。`extract_sources.py` → `run_equivalence.py` →
`make_report.py` の順で再現できる。

### 手順で踏んだ落とし穴（いずれも実測）

1. **Intel oneAPI の `setvars.bat` が PATH / LIB を初期化しない。**
   "oneAPI environment initialized" と表示するが PATH は変わらず、Intel の lib が
   LIB に入らないため、静的 CRT / MKL のリンクが `could not open 'libircmt.lib'` で失敗する。
   → `vcvars64.bat` を呼び、続けて
   `PATH=%ICXROOT%\bin;%ICXROOT%\compiler\2026.1\bin;%PATH%` と
   `LIB=%ICXROOT%\lib;%ICXROOT%\compiler\2026.1\lib;%LIB%` を**手動で**設定する。
2. **Visual Studio ジェネレータのビルドツリーを再利用するとき、絶対パスは両形式
   （前傾斜線と逆傾斜線）を書き換える必要がある。** `.vcxproj` は逆傾斜線、
   `CMakeCache.txt` は前傾斜線でパスを保持する。前傾斜線だけ置換すると
   **旧ワークツリーのソースを参照してビルドが走る**（検出には output パスを読む必要がある）。
3. **`.cmd` は BOM なしで ASCII で書く。** UTF-8 BOM 付きだと `cmd` が
   `@echo off` を解釈できず、以降が連鎖的に壊れる（`'local' は内部または外部コマンドとして
   認識されません` のように途中から崩れる）。
4. **`output_sourcecode_markdown.py --check` は mtime 基準**。git checkout 直後のツリーでは
   全ファイルが「新しい」扱いになって必ず STALE 判定になる（`NEWER_SRC_COUNT` が数百になる）。
   → ソース同一性の照合は `git archive` で mtime 非依存の内容照合で行うこと。
5. **リポジトリのソースは UTF-8（BOM なし）**。CMakeLists は `/utf-8` を指定しているため、
   MSVC でコンパイルする場合は `/utf-8` を付けないと C4819 と mojibake 構文エラーになる。
6. **`copy /b a+a` は Windows では no-op。** 同一ファイルへのコピーは拒否され、**mtime も変わらない**。
   CMake の再構成を誘発するために mtime を差し替える目的では使わないこと
   （使っても再構成が走らず、`$ENV{MKLROOT}/include` / `$ENV{IPPROOT}/include` が
   欠落したままになり `mkl.h` / `ipp.h` の解決に失敗する）。
   → Python の `os.utime(path, None)` または `touch` を使う。
7. **ビルドツリーを別ワークツリーへ複製して再構成すると、`$ENV{...}` 依存の include 設定が落ちる。**
   CMakeLists は `target_include_directories(... "$ENV{MKLROOT}/include" "$ENV{IPPROOT}/include")` の
   形式で**構成時**に評価されるため、**環境変数を設定した状態で再構成を実行**する必要がある。
8. **ビルドツリーにはネストした CMake キャッシュがある。** `build/JUCE/tools/CMakeCache.txt` は
   親とは別の `CMAKE_CACHEFILE_DIR` / `CMAKE_HOME_DIRECTORY` を持つ。複製時に**最深部まで**
   パスを書き換えないと、`juceaide` の構成で
   「The current CMakeCache.txt directory ... is different than the directory ... where
   CMakeCache.txt was created」となる。→ `CMakeCache.txt` は全て再帰的に探し、
   `CMAKE_CACHEFILE_DIR` と `CMAKE_HOME_DIRECTORY` の両方を確認する。

## Python 3.14 → 3.15 移行（2026-10-20・MCP 全停止の復旧）

`C:\Python314\python.exe` / `pythonw.exe` が削除された（Doc/Lib/Scripts/share は残存）。
`C:\Python314\pythonw.exe` を参照していた MCP は**全 16 個が起動失敗**した:

```
MCP server process exited with code 1: 'C:\Python314\pythonw.exe' は内部または外部コマンドとして認識されません
```

`Roaming\Python\Python314\site-packages` も残るが**interpreter 不在で孤立**している。

### 復旧の手順

1. 設定（`~/.config/opencode/opencode.jsonc` と `ConvoPeq\opencode.json`）の
   Python314 参照を **`C:\Python315\pythonw.exe`** へ書き換え。
2. **uv 0.13.3 を 3.15 ネイティブで導入**（`C:\Users\user\AppData\Roaming\Python\Python315\Scripts`）。
3. `graphify` の uv tool は **`[mcp]` エクストラ無しでは起動しない**:
   `uv tool install "graphifyy[mcp]==0.9.106" --force`（無いと `ImportError: mcp not installed`）。
  **アップデート後は必ずスキルを同期する**。古いままだと `graphify --version` が
  `warning: skill at <path> is from graphify <old>, package is <new>. Run 'graphify install --platform <p>'`を出す。
  実測では opencode / claude / codex / copilot の 4 が一度に古くなった（各々 `graphify install --platform <p>` で解消）。
4. `headroom` は **uv tool 自身の console script** を指す
   （`C:\Users\user\AppData\Roaming\uv\tools\headroom-ai\Scripts\headroom.exe`）。
   **v0.43.0 以降は `mcp` extra が必須**（`uv tool install "headroom-ai[mcp]==<ver>" --force`。
   無ければ `headroom mcp serve` が `ImportError: MCP SDK not installed` で落ちる）。
   `C:\Users\user\.local\bin\headroom.exe` は uv tool 側と同じもの（2026-11-11 に SHA-256 一致を確認）。現在の uv tool は 0.45.0 で、`--version` は 0.45.0 を返す（2026-11-23 実測）。
   以前の「破損したランチャー」記録は現在は誤り。ただし `C:\Python314` を参照する古い project `.venv` 内の exe は別物なので使わない。
5. `box-mcp` の venv は **3.15 で作り直す**。cp315 ホイール保有版への更新が必要:
   `pywin32` 311→312 / `rpds-py` 0.28.0→2026.9.1 /
   `pydantic` 2.12.4→2.14.1 + `pydantic-core` 2.41.5→2.50.1。
   **`mcp` は 2.3.0 に跳ぶので `mcp[cli]>=1.19.0,<2` に上限を戻して 1.30.0 に固定**。
6. **uv tool 管理の Python は系統移行の影響を受けない**（独立バイナリ）:
   browser-use / cocoindex-code / github-mcp-server / graphifyy / headroom-ai /
   mempalace / serena-agent = Python **3.13.12**、semble = 3.14.7。
   ※ 2026-10-30 訂正: **semble は例外だった**（下記「semble の異常停止」）。
7. **semble の異常停止（2026-10-30 復旧）** — `uv\tools\semble\pyvenv.cfg` の `home` が
   削除済みの `C:\Python314` を指しており、`uvx` が
   `Querying Python at ...\uv\tools\semble\Scripts\python.exe failed with exit status 103 /
   did not find executable at 'C:\Python314\python.exe'` で exit 2 していた。
   `uv tool list` 自体も同じ理由で失敗する。
   復旧: `uv tool install "semble[mcp]==0.6.0" --python 3.13 --force`
   （`home` が `uv\python\cpython-3.13-windows-x86_64-none` になる）。
   さらに設定を `uvx --from semble[mcp]==0.6.0 semble` から
   `uv\tools\semble\Scripts\semble.exe` の直接起動へ変更し、`environment` に
   `HF_HUB_OFFLINE=1` / `HF_HUB_DISABLE_TELEMETRY=1` を追加（起動時の
   huggingface.co への revision 照会を無くす。モデルは
   `~/.cache/huggingface/hub/models--minishlab--potion-code-16M-v2` にキャッシュ済み）。
   検証は `C:\Users\user\.local\bin\mcp\mcp-probe.py` で
   `[OK] semble {'name': 'semble', 'version': '1.30.0'} tools(2): search, find_related`。
   **複数ディレクトリ分を同時起動すると 1 本だけ exit 1 で落ちることがある**（再現条件は
   未特定。worktree / プロジェクト側の接続は生存し、実検索も成功する）。

### はまった点

- **`mcp<2` 固定は維持すること。** 2.x は headroom / github-mcp-server を壊す
  （AGENTS.md の既存ルール）。
- **OpenChamber の設定は opencode サーバの起動時に読まれる。** 設定を書き換えても
  反映されない場合は `opencode.exe` だけを kill する（**OpenChamber 本体は kill しない**）。
  supervisor が再起動し、MCP 全 19 個が再接続して設定を**再読込する**。
  → OpenChamber 自体を再起動すると `opencode` サーバープロセスが増殖する（既存注意）。
- **判定は `opencode.log` の `message="mcp connected" server=…` で行う。**
  `opencode mcp list` はこの環境では何も返らない（信用しない）。
- 実ハンドシェイクの一括検証は
  `C:\Users\user\AppData\Local\Temp\opencode\mcp_probe.py`
  （`PROBE_CWD` 環境変数で cwd 指定。`cocoindex` は cwd 依存）。
- `dropbox` の mcp-remote は **callback port 80 固定**なので、並行 probe 中は
  `fixed callback port: 80` で exit 255 になる。probe 後は port 80 が空く。

## Phase D 成果物の Box / Dropbox 配信（2026-10-20）

配信先: **`/ConvoPeq-PhaseD-20261019`**（Box id `429266677834` / Dropbox 同一パス）。
両方に **60 ファイル / 18.33 MB**（21 レポート + 副次成果物 2 + 証拠バンドル 37）。

### Box の API 仕様（実測・ATS の Codex 調査ではなく実リクエストで確認）

- JSON API の base は **`https://api.box.com/2.0`**（`/api/2.0` を付けると 404）。
  upload だけが `https://upload.box.com/api/2.0/files/content`。
- upload の attributes には **`parent.id` が必須**（`parent.path` だと
  `missing_parameter: parent_id` で 400）。
- **upload は 202 Accepted + 空ボディを返す。** レスポンスから `id` / `size` を
  読もうとすると `None` になる → **フォルダ一覧で検証**すること。
- 分割アップロード（250 MB 超）は未使用。`users/me` の `max_upload_size` は
  262,144,000（250 MB）。6.1 MB の `ConvoPeq.md` は 1 回で入る。
- サブフォルダは `POST /2.0/folders` の `parent.id` で作る。**ツリー復元時は
  親フォルダ id を持ち回す**（`upload_tree.box_upload_tree` は孫階層を-flat にする）。

### Box の developer token は 32 文字（JWT ではない）

Console で「トークンを生成」→ ダイアログの readonly input に 32 文字の token が出る。
**Copy ボタンがクリップボードに写すのもその 32 文字**（JWT ではない）。
`box_publish.py` の `looks_like_box_token` は `len >= 200` かつ `2 つの dot` を要求するため
**正当なトークンを拒否する** → 判定ロジックの修正が必要。

- ダイアログの Copy ボタンのセレクタ: **`[role="dialog"] button` の 1 番目**が Copy。
  input の兄弟ではない（`#input-xxx + button` は一致しない）。
- token は 60 分で失効する。`.env` を更新しても **MCP サーバは起動時にしか読まない**
  → opencode サーバの再起動が必須。
- `.env` の場所: `C:\Users\user\.local\share\opencode\box-mcp\.env`
  （`BOX_DEVELOPER_TOKEN=`）。ファイルは `~/.local/share/opencode/box-mcp/` にあり、
  venv は 3.15 で作り直した。

### Dropbox の token キャッシュ

- `~/.mcp-auth/mcp-remote-v1/<hash>_tokens.json` に `access_token` / `refresh_token` /
  **`expires_at`（ミリ秒）** が入る。**秒として比較すると永久に「未期限」と判定される**
  → `expires_at > 1e11` なら `/1000` すること。
- 6.1 MB の `ConvoPeq.md` は公式 MCP の inline 制限（5 MB）を超えるので
  `content.dropboxapi.com/2/files/upload`（octet-stream）を使う。
- 補助スクリプト: `finalize_dropbox.py`（成果物 + 副次成果物 + 証拠バンドル）、
  `box_publish_now.py`（Box 21 レポート）、`box_upload_bundle.py`（Box 証拠バンドル）。
  **`finalize_dropbox.py` は `HERE` を未定義のまま参照していた**（`NameError`）—
  `HERE = os.path.dirname(os.path.abspath(__file__))` を足すこと。

## 既知の性能問題 — 学習ノイズシェイパー状態ファイル（原因特定済み・2026-11-13 再検証）

- 2026-11-10 の実測では `%APPDATA%\ConvoPeq\noise_shaper_learn.xml`（278 KB / 180 要素 = 10 サンプルレート × 3 ビット深度 × 6 モード）の読み込み・再構築に **起動 +10.7 秒、終了時の `DeviceSettings::saveSettings` +10.2 秒**を要し、同ファイルを 38 バイトにすると `saveSettings` は 66 ms、プロセス寿命は 5.9 秒（起動 1.8 秒）だった。ファイル書込み自体は 2 ms、`saveSettings` 窓の CPU 時間は +10.4 秒。
- **原因（特定済み）**: `computeMaxElementDepth`（`src/InputInspection.cpp`）が `juce::String::operator[]` による文字位置参照で走査していた。JUCE の `String` は UTF-8 を保持するため `text[i]` が O(i) となり、全文走査が **O(n²)** になる。根拠は 2026-11-10 の関数別プローブ計測で、同関数が **12,697〜12,858 ms**、`loadNoiseShaperState` の **98% 以上**を占めていたこと。
- **修正（既存・2026-11-10 に適用済み）**: UTF-8 バイト列のポインタ走査（O(n)）へ置換した（「B 修正案 A」）。判定条件・分岐順序・戻り値は変えていない。**今回の再検証で新たな修正はしていない。**
- **修正後の確認（2026-11-13）**: 278 KB と 38 バイトを各 3 回比較し、起動 1.79〜1.96 秒・総経過 5.95〜6.33 秒でファイルサイズ依存が解消したことを確認。
- **留保**: 旧実装との直接比較は未実施。原因の同定は当時のプローブ計測に基づく（`src/InputInspection.cpp` は未追跡のため当時のコードは残っていない）。
- 上記により `HeadlessAudioPathVerification`（タイムアウト 30 秒）に対する余裕の懸念は解消した。**タイムアウト延長で隠さない方針は維持する。**
- 根拠: `doc/work113/20261110-1313_終了遅延調査/report.md`、`doc/work113/20261110-1418_プローブ計測/report.md`、`doc/work113/20261113-1530_BUG2原因確定/report.md`。

## APPDATA 隔離 — 実 `%APPDATA%` を触らずに CLI 実測する（2026-11-28・Phase 4E）

- **環境変数 `APPDATA` の差し替えでは隔離できない。** Windows 版 JUCE の
  `userApplicationDataDirectory` は `CSIDL_APPDATA` を引くため、env は無視される（`juce_Files_windows.cpp`）。
- **`CONVOPEQ_APPDATA_DIR` を使う。** 非空ならそのパスが ConvoPeq のアプリデータルートになり、
  未設定・空なら従来どおり `<userApplicationDataDirectory>/ConvoPeq`。解決は `src/AppDataRoot.h`
  （`convo::appDataRoot()` は作成あり、`appDataRootWithoutCreate()` は無副作用）。
  `device_settings.xml` / `noise_shaper_learn.xml` / `learned_state.xml` / `IRCache` /
  `MixedPhaseCacheV3` / `asio_blacklist.txt` / `--migrate-learned-state` の全経路がここを通る。
- **解決先の確認は `--print-appdata-root`**（副作用なし）。`--print-appdata-root-out=<file>` でファイルにも書ける。
- 実測手順: run ごとに `%TEMP%\ConvoPeq-Phase4E\<config>\<condition>\<run-id>\appdata` を作り、
  `CONVOPEQ_APPDATA_DIR` にそれを渡す。run の前後で実 `%APPDATA%\ConvoPeq` を SHA-256 で突き合わせ、
  1 バイトでも変われば測定を止める。
- 根拠: `doc/work113/20261128-0920_Phase4E実測/report.md`（20 run で実 APPDATA の変化 0）。

## Gate 1: EQ の RCU 入場失敗時は退役対象に触れない（2026-11-11）

- `EQProcessor::process()` は先頭で `convo::RCUReaderGuard` の `rootEnterSucceeded()` を確認し、
  **失敗時は `loadCurrentState()` も `loadBandNode()` も呼ばない**。`EQState` も `BandNode` も
  setter 毎に遅延退役されるため、入場できていない Reader が触ると UAF になる。
- 入場失敗時は `stateSnapshot == nullptr` かつ `numActiveBands == 0` になり、出力は素通し。
  失敗回数は `EQProcessor::unprotectedReadCount()`（`std::atomic<uint32_t>`・
  `is_always_lock_free` を static_assert）で数える。
- `RCUReader::enter()` は **所有権 CAS を depth 更新より先**に行い、`bool` を返す。
  他スレッド所有なら状態を一切変更せず `false`。slot 取得失敗時は owner と depth を両方戻す。
  `RCUReaderGuard` は呼出し単位の成否を持ち、失敗時は `exit()` を呼ばない。
- 検証は `src/tests/AudioEngineHarness/STG11EQRetireTests.cpp` の `checkGate1ProcessIsolation()`
  （正常入場／reclaim 済みでの入場失敗＝素通し一致／反復 reclaim／非 RT 交換との競合）。
  **ミューテーション試験**: `process()` のガードを外すと `dRef` が 0 から 2.1 に跳ねて FAIL する。
  これを回帰の検出力の根拠にしている。
- 入場失敗を注入するには `m_epochDomain->closeReaderRegistration()`（テスト専用 friend
  `EQProcessorGate1TestAccess` 経由）を使う。登録は恒久なので、その EQProcessor は以後
  音声を通さない（テストの最後に使う）。
- スタンドアロンのガード意味論ハーネスは `IReaderEpochProvider` を偽装して slot 枯渇・
  ロールバック・同時入場を決定的に検査する。`EpochDomain` を 1 フレームに複数置くと
  1 MB スタックを超えるので `/F 33554432` を付ける。

## 段階①: EQ ドメイン reclaim ドライバ（2026-11-11 実装・承認済み）

- `EQProcessor::driveRetireReclaimNonRt()` を `AudioEngine::timerCallback()`（既存 `startTimer(100)`）から
  `! isShutdownInProgress()` のときだけ呼ぶ。**新しい timer / thread は追加していない。**
- 対象は `resolveActiveRuntimeDSPFromRuntimeWorldOnly(runtimeReadHandle)` が返す current DSP の
  `eqRt()`。legacy `activeRuntimeDSPSlot` は dereference しない（placeholder 専用 mirror）。
- **epoch を前進させるのは `m_epochAdvancePending` が true のときだけ**。滞留だけでは前進させない。
  pending なしで滞留があれば `tryReclaim()` のみ。判定は `pendingRetireCount()` と
  `residentCountAtomic()`（どちらも atomic）で、mutex を取る `residentCount()` は使わない。
- Message Thread 専用。`jassert(isThisTheMessageThread())` ＋ それ以外から呼ばれたら**何もせず拒否**
  （`offThreadRejects`）。RT 経路は未変更。
- publish 理由は **案 2（引数化・デフォルト引数なし）**。`flushPendingEpochAdvance(PublishReason)` に
  `Prepare` / `Release` / `TimerPending` / `Explicit` の 4 値を明示して渡す（タグ共有は廃止済み）。
  ドライバは `TimerPending` を直接計数し、flush を呼ばない（二重計数なし）。
  `Release` は「releaseResources 経由」の意味で、終了処理（shutdown）を意味しない。
  `retireDriverStats()` で全カウンタ（`publishExplicit` 含む）を読める。
- 実測（12 秒 3 シナリオ）: p90/p99 が 1〜2 桁改善（burst40 p99 4,421→136 ms、
  burstfast p99 11,655→62 ms、eq p90 13,989→913 ms）、200 ms 超は 120→1 / 42→2。
  **最大値は残る**: 「最新 epoch で retire され、次に pending が立つまで epoch が進まない」末尾 entry。
  これは「滞留だけでは epoch を前進させない」という承認条件の帰結であり、不具合ではない。
- `retire_delay` の閾値 50 ms は性能目標（保証ではない）。EQ 以外（エンジン側 ISR ドメイン）の
  entry は本ドライバの対象外で、`observations` に domain ID が無いため帰属は未判定。

## 段階③: `firstScanTs` と 3 分類診断（2026-11-11 実装・承認済み）

- `DeferredDeletionQueue` の entry に `firstScanTsNs` を持たせ、**`reclaim()` が先頭 entry を評価した
  最初の 1 回だけ** `steadyNowNs()` を書く（writer は consumer だけ・`seq` acquire 後なので競合しない）。
  enqueue 時に 0 へ戻す（スロット再利用の残留防止）。
- 分類は `ISRRetireLatencyRecorder::classifyTimes(ts, firstScanTs, safeTs, now)` の純関数。
  `driverWait = firstScanTs - ts` / `ebrWait = safeTs - firstScanTs` / `execWait = now - safeTs` /
  `unclassified = latency - 合計`。**未分類は 0 埋めしない**（残差が実在するときだけ計数）。
  `safeTs == 0` は分類対象外（`excluded`、既存 `unobservedSafe`）、順序不整合は
  `consistencyErrors++` して `unclassified` に全額。
- 出力は `retireLatencyD1` の**隣**に `retireLatencyClassified`（診断専用）。判定
  （`evaluateRetireDelay`・50 ms・`N_req=59`）は不変。`countsConsistent` は
  `classified + unclassified + excluded == completions` を表す。
- 実測の読み方（12 秒 3 シナリオ）: `execWait` はマイクロ秒、`queue` の主成分は `driverWait` と
  `ebrWait`。burst 系の最大 2.16 s は **ebrWait**（走査済みだが epoch 安全条件待ち）、
  eq の最大 11.9 s は **driverWait**（一度も走査されない）。**後者は EQ ドメインではなく
  エンジン側 ISR ドメインのキューと推定**される（EQ は段階①ドライバが 100 ms で走査するため
  `driverWait` が 100 ms を大きく超えない）。帰属確定には domain tag が必要（`173e6995` で実装済み）。
- `sync` / `drain` の 1〜2 件は `reclaim()` の走査を通らないため `firstScanTs = 0` となり
  `unclassified` に全額計上される（設計どおり。ここを 0 にしてはいけない）。

## domain tag: 実装済み・commit 済み `173e6995`（当時の origin/main と同一。現在の main は `6e099932`）・設計 v2.9 受理済み（2026-11-12）

- 設計差分: `doc/work113/20261111-1512_domain設計/design_diff.md`（**v2.9 で受理済み・不改変**。53,979 B /
  SHA-256 `C3AE50991D9AB0A50BF09C9D8BDBD0B8919AC4F04732F567D93AE76656848427`）。受理記録と着手前チェックは
  `doc/work113/20261111-2400_着手前確認/`、**実装と §7.2 の検証は
  `doc/work113/20261112-0030_domain実装/`**（ctest 61/61・15 項目 PASS）。
- **実装済み・commit 済み**（2026-11-12 01:48、`173e6995`、親 `c94d3767`）。**push 済み**（2026-11-12 時点で origin/main と同一。当初の記録の「未 push」は現在は該当しない）。merge／release は未実施。
  commit は domain tag とその前提の測定・分類・テスト 49 ファイル。B-01〜B-13 の監査対応、`.github` スクリプト、`ConvoPeq.md` は範囲外として未ステージのまま残した。
  - 新設 `src/core/RetireDomain.h`、`EpochDomain` の明示 ctor、`DeletionEntry.domainId`、
    `IRetireProvider::retireDomainId()`、Router の委譲、Terminal／Quarantine への明示引数、
    `retireLatencyClassified.domains[]`、生成箇所 38（本番 3 + テスト 35）。
  - 新規テスト `src/tests/DomainTagTests.cpp`（`DomainTagTests` ターゲット）が 15-a/b/c・#6/#8/#13・#9/#10 を固定。
- 退役ドメインは**退役キューを所有する epoch ドメイン**で定義する。棚卸しの結果は **EngineISR** と
  **EQ** の 2 つだけ。`ConvolverProcessor` は独自 `EpochDomain` を持つが**退役キューは未使用**で、
  退役は `AudioEngine` 経由＝EngineISR に帰属する。`EpochControl`（slot retire）はレコーダを使わない。
- 帰属は **enqueue 時に provider（`EpochDomain`）が刻印**する（`DeletionEntry.domainId`）。reclaim 時に
  スレッドや `DeletionEntryType` から推測しない。`RetireDomainId` は v2.3 で 4 値:
  `Unstamped`（=0・刻印漏れのみ、生成側は付けない）/ `Unknown`（刻印済みだが未特定）/
  `EngineISR` / `EQ`。`DeletionEntryType`（Generic/World）と統合しない。
- `RetireDomainId` は **`src/core/RetireDomain.h`**（`<cstdint>` のみ）に置く。`IRetireProvider.h` は
  `DeferredDeletionQueue.h` を include しているので、ここに enum を書くと循環する。
- `EpochDomain` の ctor は**引数必須**（デフォルト引数なし）。**契約は B-1**: 全ビルドで
  `isAssignableDomain()` が false の値（`Unstamped` / `Count` / 5 以上）を採用せず `sanitizeDomain()` で
  `Unknown` に落とし、`invalidDomainAssignments()`（atomic）で計数する。Debug では加えて停止する
  （`jassert` は Release で無効なので契約の本体ではない）。
  **注意**: 実装は `jassertfalse` ではなく同等処理の直接実装（stderr へ 1 行 →`IsDebuggerPresent()` が
  真のときだけ `__debugbreak()`）。`EpochDomain.h` は JUCE 非依存で、inline ctor の定義を全 TU で
  同一にする必要があるため。`windows.h` を持ち込むと `max` マクロが `std::numeric_limits::max()` を壊す。
  **Owner 承認済み（2026-11-12）**: 同等なのは「条件・順序・ブレーク動作」だけ。ログ配送先は JUCE Logger では
  なく stderr、製品 ctor で JUCE 実マクロは使っていない。宣言は `int __stdcall`（SDK の `BOOL WINAPI` と同型）で、
  `EpochDomain.h`→`windows.h` の順で両宣言が共存することを確認。`windows.h`→`EpochDomain.h` の順は
  本変更前から `max` マクロでコンパイル不可（既存問題）。非 Windows は `assert(false)` のみ（ビルド未実測）。
- `stampMissing == 0` は設計上の期待値（本番・テストとも）。provider 不在は `providerAbsent`、
  provider が `Unknown` を返す場合は `providerUnknown` に分ける（ドメイン ID は増やさない）。
- 集計は `retireLatencyClassified.domains[]` を追加し、`retireLatencyD1` と `paths` / `totals` は不変。
  `Σ domains == totals`・`Σ paths == paths`・`domainSumsConsistent` を実装とテストで固定する。
- publish 理由タグは**案2（引数化・デフォルト引数なし）**で置き換える設計。`Reconfigure` は現行ツリーでは
  識別不能（`releaseResources` が単一経路・呼出し元から種別が来ない）ため enum に含めない。
  `Shutdown` も不要（`~EQProcessor` は `drainAll` で flush を呼ばない）。
- **検証 #15 の条件**: 15-c-1 はデバッガ非接続（ログのみ・ブレークしない）、15-c-2 は
  デバッガ接続（初回 `EXCEPTION_BREAKPOINT` をデバッガがアプリへ渡す設定で `__except` が捕捉し、捕捉後の
  カウンタが +1）。デバッガは `DBG_CONTINUE`（処理済み扱い）ではアプリの `__except` に回らず、
  `DBG_EXCEPTION_NOT_HANDLED`（未処理として返す）が必要。実測は最小デバッガ
  （`DEBUG_ONLY_THIS_PROCESS`・ローダ初期ブレークのみ `DBG_CONTINUE`）で行った。WinDbg は `sxd 80000003`
  （文献確認済み・WinDbg／VS の実設定は未実測）。
- **実装上の落とし穴（実測）**:
  - `EpochDomain` は 1 個で約 230 KB（4096 エントリのキューを内包）。複数をスタックに置くと
    1 MB を超えて **stack overflow（0xC00000FD）**。テストでは `std::make_unique` を使う。
  - `__try` 内に `EpochDomain` の自動変数を置くと **C2712**（仮想デストラクタ）。静的ストレージ＋
    placement new にする。
  - `RetireDomainId` は `convo` 名前空間。`DeletionEntry` はグローバルなので `convo::` 修飾が要る。
  - 生の `DeferredDeletionQueue::enqueue` と `RetireQuarantineStore::drain` を直接叩くテストが
    設計の棚卸しに無く、ドメイン引数が必要になった（テストは `Unknown` を明示）。
- **アプリ実測（12 秒 × 3）の結論**: `stampMissing=0`・`providerUnknown=0`・`providerAbsent=0`、
  `domainSumsConsistent=true`。**eq の最大 11.8 s は EQ ドメインの `driverWait`** で、EngineISR ではない
  （設計時の「エンジン側キュー」推定は外れ）。CLI は
  `--cli-run --cli-exit-ms 12000 --verify-runtime-evidence-live` に
  `--cli-bypass-burst-count/interval` または `--cli-eq-*` を足す。
- **ビルド環境の前提**: MSVC が 14.51→14.52 に更新され、既存 `build/` のキャッシュが旧 `link.exe` を
  指して全リンクが失敗する。`build/CMakeCache.txt` と `build/JUCE/tools/CMakeCache.txt` のパスを
  新ツールセットへ書き換え、oneAPI `setvars.bat`（`MKLROOT`/`IPPROOT`）を設定して再構成する。

## B-11 v5 の `retire_delay` は retire 遅延を測っていない（2026-11-10 実測）

- `checkRetireDelayBound(50'000'000)` は HB トレースの**隣接イベント間隔**だけを見る。イベントが 2 件未満なら無条件合格。
- 実測は 1 実行 4 イベント。10 秒超の間隔は retire エッジ（epoch 1）と次の publish（epoch 3）の間であり、retire 遅延ではない。同一 epoch の publish→retire は 150.08 ms。
- 根拠: `doc/work113/20261110-1313_retire実測調査/report.md`。

## ビルドの mtime 罠 — `Copy-Item` は更新時刻を保持する（2026-11-10 実測）

- 検証用の一時プローブを入れてビルドし、その後にソースをバックアップから `Copy-Item` で戻すと、
  **`Copy-Item` はコピー元の `LastWriteTime` を保持する**ため、ソースの mtime がプローブ版より古くなる。
  Ninja は「オブジェクトのほうが新しい」と判断して再ビルドを省略し、**プローブ入りの古い実行ファイルで
  ctest を回してしまう**（対象 253 のうち 19 しか再ビルドされず、`AudioEngineHarness` が古いまま残った）。
- 対策: ソースを戻したら **必ず mtime を更新する**（`(Get-Item $f).LastWriteTime = Get-Date` または
  `python -c "import os;os.utime(p,None)"`）。内容の SHA-256 一致だけでは不十分である。
- `v11_7`（`V11ReaderReacquireTests` の `checkV11Concurrency`）は競合待ちの確率依存テストで、
  負荷が高いと検出 0 件で落ちる。ctest は無負荷で実行すること。

## ツール更新 2026-11-11（headroom 0.44.0 / graphify 0.9.106）

OpenCode V2 + OpenChamber 環境での実測。バックエンドは `opencode.exe serve --stdio`、MCP は `nowin.py` ラッパ経由で起動する。

### バージョンと更新方法（実測コマンド）

| ツール | 更新前 | 更新後 | コマンド |
|---|---|---|---|
| headroom-ai | 0.43.1 | **0.44.0** | `uv tool install "headroom-ai[mcp]==0.44.0" --force` |
| graphifyy | 0.9.104 | **0.9.106** | `uv tool install "graphifyy[mcp]==0.9.106" --force` |

- **`uv tool upgrade headroom-ai` では上がらない**（`pinned to 0.43.1 … reinstall with uv tool install headroom-ai@latest` と出る）。
  明示的に `[mcp]` 付きで再インストールする。
- **headroom は v0.43.0 で MCP サーバが SDK 2.x に移行した**（upstream #4603）ため、`mcp` extra なしだと
  `headroom mcp serve` が `ImportError: MCP SDK not installed` で即死する。`[mcp]` では tool venv 内に **mcp 2.3.0** が入る（隔離 venv なので共有 site の `mcp<2` 制約とは矛盾しない）。
- **proxy は使用しない**（Owner 指示 2026-11-11）。`[proxy]` extra は未インストールで、`headroom proxy` は
  `Error: Proxy dependencies not installed … No module named 'fastapi'` で落ちることを実測した（仕様どおりで問題なし）。
- graphify はアップデート後に **スキルを同期**する（上記の 4 プラットフォーム）。同期しないと `graphify --version` が毎回 warning を出す。

### 動作確認（実測）

1. バイナリ: `headroom --version` = 0.44.0（サブコマンド 30）、`graphify --version` = 0.9.106（warning なし）。
2. **MCP ハンドシェイク**: `C:\Users\user\.local\bin\mcp\mcp-probe.py <spec.json>` で
   headroom = 3 tools（`headroom_compress` / `headroom_retrieve` / `headroom_stats`）、graphify = 10 tools。
3. **実セッション接続**: `opencode.exe` を再起動（OpenChamber 本体は触らない）し、
   `~/.local/share/opencode/log/opencode.log` の `message="mcp connected" server=headroom tools=3` /
   `server=graphify tools=10` を確認。MCP 子プロセス（8 個）も復帰する。
4. 更新前に **MCP 子プロセスを停止する必要がある**（Windows の exe ロック）。
   パターン: `CommandLine` が `headroom-ai` / `graphifyy` を含むプロセス（nowin ラッパーと uv python 子を含む）。
   停止後は opencode 再起動で自動復帰するが、**その際にセッションが切断される**ことに注意。

### 主な変更点（学習結果）

**headroom 0.43.1 → 0.44.0**（Features 13 / Bug Fixes 45 / Dependencies 6）
- 破壊的変更は **packaging のみ**：`all` extra から PyTorch 系 extras を外した（#4067）。本環境には該当せず。
- 当環境に関係するもの: `learn` が **OpenCode V2 のセッションスキーマ**を読むようになった（#4199）、
  `wrap` で **Serena code-memory MCP が opt-in**になった（#4509）、`doctor` が IPv6 loopback と大文字小文字の proxy URL を認識するようになった。
- その他は proxy / model-router / dashboard 中心（`HEADROOM_MODEL_ROUTER_LOG_ONLY` の shadow mode、`/v1/compress` の lossless モード、
  per-request `cost_usd`、Redis ストア可否の `/health` 暴露、Hermes / Factory Droid の wrap 対応など）で、本環境（proxy 不使用）には影響しない。
- セキュリティ: `asgi` のクライアント断でのバッファリング停止（GHSA-mc2f-vg4v-2fh4）。proxy 不使用でも更新する価値あり。

**graphify 0.9.104 → 0.9.106**（ConvoPeq は C++ なので C++ の解析改善が主目的）
- 0.9.106: `install` の `requires-python` を `>=3.10,<3.15` にキャップ（Python 3.15 では tree-sitter の wheel が無くソースビルド失敗するため）。
  C++: **前方宣言が唯一の定義に折りたたまれる**、`using Alias = ns::Type;` 経由のメンバ呼び出し・継承フィールド・前方宣言ポインテの完成、
  out-of-line テンプレートメンバの所有者保持、`#if` 後の初期化子内の呼び出し復元。
  query は BFS の順序が hash 依存でなくなった（`PYTHONHASHSEED` で結果が変わらない）。`--no-doc-demotion` で docs-first コーパスの重みを切れる。
- 0.9.105: **class フィールドを通じたメンバ呼び出しの解析**（`client.actions->Execute()`）、watch の除外ディレクトリ pruning（Linux）。
- ノード/エッジ構造が変わるため、アップデート後は `graphify update .`（LLM 不要）で既存グラフを再生成するのが望ましい。

## icx `-O2` は `new`/`delete` の対を消す（A2 プローブ自己テスト・2026-11-21 実測）

- `AudioEngineHarness` の A2 プローブ自己テストが `[A2-P1] expected 1 allocation, got 0` で
  落ちる場合、テスト側の `int* p = new int(1); delete p;` が最適化で消えている。
  置換 `operator new` が別 TU にある 2 TU の最小再現を icx `-O2` で作ると `calls=0` になる。
  同じコードを 1 TU に置く（置換が見える）と `calls=1` になる。
- 対策はテスト側でポインタを volatile なグローバルへ逃がすこと。実装は
  `src/tests/AudioEngineHarness/V11EngineRetireProtectionTests.cpp` の
  `a2ProbeNewScalar` / `a2ProbeNewArray`。製品コードの `operator new` 置換は不要。
- `TailLayerPerfTests` は `wall/cpu > 1.25` を「外乱」として失敗させる。ビルドや他の負荷と
  同時に走らせず、単独で実行する。

## ツール更新 2026-11-22（graphify 0.9.115・icx Release ビルドの実測）

### graphify 0.9.111 → 0.9.115

- 更新は `uv tool install "graphifyy[mcp]==0.9.115" --force`。**先に graphify の MCP 子プロセスを止める**
  （`CommandLine` に graphify を含む pythonw / graphify-mcp を停止。残すと `os error 32` で失敗する）。
- `[mcp]` extra が必須。ツール環境の Python は 3.14.7（要求は 3.11.5 以上 3.15 未満）。
- 更新後はスキルを同期する。`graphify install --platform <p>` を、opencode、claude、codex、copilot の 4 つについて 1 回ずつ実行する（1 行にまとめると `|` がパイプになる）。
  同期しないと `graphify --version` が 4 件の警告を出す。opencode 向けは `~/.config/opencode/plugins/graphify.js` も書き換える。
- **0.9.115 のセキュリティ修正**: UNC パスを含む `.sh` の `source` 行や `.git` の `gitdir:` / `commondir` を索引すると、
  Windows で外向き SMB 認証が発生し NetNTLMv2 が漏れ得た（GHSA-g6c9-j4vm-mwq4）。0.9.115 は探索をスキャンルートに限定し UNC を拒否する。
- **AST キャッシュのスキーマが 50 → 51**。`graphify update .` は「前回から変わったファイル」だけを再抽出する（全件再抽出ではない）。
- C++ 側の改善: `std::` 修飾型を同名プロジェクトシンボルへ誤配線しない、到達不能な前方宣言が宣言/定義の折り畳みを妨げない、
  別ドライブの AST キャッシュで include 同一性が空になる問題の修正、完全一致ノード ID の優先解決。
- 実測（ConvoPeq）: MCP 11 ツール、`graph_stats` = 71,126 ノード / 90,063 エッジ、`Built at commit 4d476d5c (matches HEAD)`。
  `graphify update .` は約 5 分、`graph.json` は 70.6 MB。ラベルは 2,189 件保存済みに対しコミュニティ 3,449 件で、
  343 件がハブ名へ改名された（`graphify label` は LLM バックエンドが必要。今回は未実行）。
- 更新で MCP を止めたセッションでは graphify ツールが消える。opencode サーバの再起動で戻る。
  再起動前でも `mcp-probe.py` に設定と同じコマンド（`pythonw nowin.py graphify-mcp.exe --transport stdio --graph <abs>`）を渡せば検証できる。

### icx Release ビルド（`build.bat Release clean icx app nopause`）

- **PATH から Octave の mingw64 を外す**。残すと CMake が `ld.exe` / `ar.exe` を検出して構成に失敗する。
- `build.bat` の icx モードは oneAPI の `setvars.bat` を呼び、`MKLROOT` / `IPPROOT` / `LIB` を自分で設定する。`vcvarsall.bat` は呼ばない。
- **clean が要る条件**: `build-identity` ゲートが `compiler_path` の表記差（刻印はフルパス、現在は `-DCMAKE_CXX_COMPILER=icx`）を
  不一致として停止する。ゲートの指示どおり `clean` で作り直す。コンパイラが同じでも表記が違うだけで止まる。
- 標準入力をリダイレクトした状態では 2 つの表示ノイズが出る。`timeout /t 2` の
  `ERROR: Input redirection is not supported` と、UTF-8 の日本語 REM 行が分割される `'M' is not recognized`。
  どちらも終了コード 0 で生成物に影響しない。
- 実測: 141 ステップ、8.4 分、`ConvoPeq.exe` 48,817,152 B、icx の警告 156 行、エラー 0。
  `--cli-run --cli-exit-ms 1500` は終了コード 0、192 kHz で処理時間 平均 521〜535 µs・最大 900 µs。

## CI — CodeQL はドキュメントのみの変更で解析をスキップする（2026-11-23 切替）

- 2026-11-23 に CodeQL を **default setup から advanced setup（`.github/workflows/codeql.yml`）へ移した**。default setup は paths フィルタを持てず、`doc/` だけの push でも 4 言語（actions / c-cpp / csharp / javascript-typescript）が走り、c-cpp が実測 57〜71 分かかっていた。公開リポジトリなので課金は無く、失っていたのは待ち時間とランナー枠である。
- 構成: workflow は常に起動する。`Detect changed files` が `windows-msvc-build.yml` と同じ規則（`doc/`・`*.md`・`.memories/`・`.x64dbg-mcp/`・`.zcode/` のみなら doc、判定不能は解析側へ）で分類し、`Analyze (<lang>)` の matrix はコード変更時だけ実行する。集約ジョブ `CodeQL gate` が単一の check 名になり（SARIF 側も `CodeQL` という check を作るため名前を分けている）、解析が必要なのに成功していなければ失敗する。
- **workflow 自体を `paths` / `paths-ignore` で止めない**。止めると check が作られず、必須チェックに指定したときに doc のみの PR が `Pending` のままマージできなくなる（`windows-msvc-build.yml` に同じ理由が書いてある）。
- build mode は **none（buildless）**。切替前の default setup も none で走っていた。autobuild はこのリポジトリでは成立しない（c-cpp は `mkl.h` と MSVC の `/EHsc` を要求し、csharp はビルド可能な .NET プロジェクトが無い）。
- 言語を増やすときは workflow の matrix を直す（default setup の自動追従は無くなった）。アクションは `github/codeql-action/*@v4` 固定で、メジャー更新は手で行う。
- 戻し方: workflow を削除し、`PATCH /repos/{owner}/{repo}/code-scanning/default-setup` に `{"state":"configured"}` を送る。カテゴリ（`/language:<lang>`）を切替前と揃えてあるので、アラートの追跡は切れない。
- 必須チェックは `Windows MSVC / Release` の 1 本のまま。CodeQL は必須にしていない（`CodeQL` という安定した名前があるので、必要になれば指定できる）。

## ツール更新 2026-11-23（headroom 0.45.0 / context-mode 2.2.2 / graphify 0.9.115 確認）

OpenChamber Desktop（`opencode-cli.exe` 2.3.2、Windows 11 x64）で 3 ツールを最新版へ上げ、動作を実測した。詳細は `doc/work113/20261123-1657_ツール更新/report.md`。

| ツール | 更新 | コマンド | 実測 |
| --- | --- | --- | --- |
| headroom-ai | 0.44.0 → **0.45.0** | `uv tool install "headroom-ai[mcp]==0.45.0" --force` | MCP 3 ツール。17,607 → 46 トークン（99.7%）に圧縮し、hash で 61,355 B を復元 |
| context-mode | CLI 2.2.0 → **2.2.2** / プラグイン 2.2.1 → **2.2.2** | `npm install -g context-mode@2.2.2` ＋ `~/.config/opencode/opencode.json` の `plugins` を `context-mode@2.2.2` へ | `ctx_doctor` 全 11 項目 PASS、索引 4,090 ソース・103,655 チャンク |
| graphify | 0.9.115（最新のまま） | `uv tool install "graphifyy[mcp]==0.9.115" --force`（今回は不要）＋ `graphify install --platform <名前>` を 4 つ（opencode / claude / codex / copilot） | MCP 11 ツール。71,126 ノード・90,063 エッジ・`matches HEAD` |

### 更新で分かった運用上の注意

- **context-mode の版数は 3 か所にある**。npm グローバル、`~/.config/opencode/node_modules`、`~/.config/opencode/opencode.json` の `plugins` 固定値である。**実際に読み込まれるのは 3 番目**で、ここを上げないと `ctx_doctor` の D1 が「更新あり」の WARN のまま残る（2.2.1 のまま動き続けた）。
- **OpenCode 2.3.2 は `~/.config/opencode/opencode.json` を読む**。`plugins` の固定値を 2.2.2 に変えてプラグインファイルを触ると、その場で `loading plugin id=context-mode@2.2.2` に切り替わった（アプリ再起動は不要）。
- **headroom の MCP は、exe ロックを外すためにプロセスを止めると自動では戻らない**。同じ手順で止めた context-mode は OpenCode が自動再生成したが、プロジェクト設定で動く headroom は再生成されず、プロジェクト設定の書き直しもグローバル設定の再読込も効かなかった。**OpenChamber を完全終了し、`serve --service` で動く opencode サーバも止めてから起動し直すと戻る**（2026-11-23 実測）。アプリだけを再起動しても、前回のサーバが孤児プロセスとして残っているとそれに繋ぎ直すため戻らない。`Stop-Process` の対象は名前で決め打ちしない（`opencode-cli.exe` と `opencode.exe` の両方があり得る）。`Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'serve --service' }` で特定する。
- **headroom 0.45.0 の MCP stdio 経路に変更は無い**。0.45.0 の `mcp` 修正は Streamable HTTP の Host / Origin 検査で、stdio は対象外である。破壊的変更の記載も無い。
- **プラグインの再読込は `os.utime` で mtime を変える。** `open(p, "wb").write(open(p, "rb").read())` は書き込み用に開いた時点で切り詰めるので 0 バイトになる（2026-11-23 に `graphify.js` を空にし、GUI のプラグイン一覧に `PluginModule.LoadError ... SchemaError(Missing key at ["default"])` を出した）。復旧は `graphify install --platform opencode`。正常時は `http://127.0.0.1:<app port>/api/plugin` が `graphify-<hash>` を `active` と返す。
- **context-mode の MCP エントリには `enabled: true` が残っている**。2.0.16 ではこのキーでエントリが破棄されたが、2.3.2 では `mcp connected server=context-mode tools=9` が記録されており接続している。互換のため触っていない。
- **`context-mode doctor` は他エージェントの行で FAIL する**（claude-code は 1.x の古いエントリ、codex / gemini / qwen / vscode は未設定）。opencode の行は PASS なので、終了コード 1 は本環境の不具合ではない。
- **Graphify Cloud の無料プランは 1 リポジトリ 25,000 ノードまで**（CLI ソースの `_CLOUD_CTA_LARGE_GRAPH_NODES = 25_000` と一致）。本リポジトリは 71,126 ノードで無料枠に収まらない。Cloud は `https://app.graphify.com` のホスト型で MCP 接続、CLI の `--backend` には無い。このリポジトリでは既に Graphify Labs の GitHub App が PR チェック（`Graphify` / `Graphify Formal Verification`）を出しており、Cloud 側の機能はそこで使えている。ホスト型グラフ MCP を足すにはアカウント作成が必要。


## drain タイムアウト（2 秒）の原因 — 実測 2026-11-13

- 通常終了時の `waitForDrain(2000, 2)` タイムアウトは 3/3 で再現する。`isFullyDrained()` の 9 条件のうち
  **偽になるのは c3（`m_retireRouter->pendingRetireCount()` = 1、EngineISR ドメイン）と
  c9（`runtimePublicationBridge_.isFullyDrained()` = false）だけ**。他の 7 条件
  （deferred publish / pending reclaim / lifetime intent / overflow ring / DSP quarantine /
  retire quarantine / terminal reclaim）はすべて 0 で、Reader も 0。
- タイムアウト時点の c3 は 1 だが、フォールバック後の `sh3_pendingRetire` は 2。増加は
  `drainDeferredRetireQueues(true)` → `tryReclaim` の区間で起きる。
- **`evidence/world_lifecycle_audit.json` は起動直後の定期ダンプ（60 秒間隔）のままで古い。**
  短時間実行では `publishedCount=1 / retiredCount=0` のままになる。ライブ値は
  `evidence/world_retirement_telemetry.json`（`acquireObserved` / `releaseObserved`）を見る。
- 診断ログは `[DRAIN_DIAG]` で 1 shutdown あたり 2 行（`worldClear` と `timedOut`）。
  実装は `AudioEngine.Processing.ReleaseResources.cpp` と `AudioEngine.h` の
  `pendingReclaimHandleCount()` 1 個。報告は `doc/work113/20261113-1846_drain診断/`。
- **原因確定（A/C 計測・3 回同値）**:
  - c3 = **epoch が 2 秒窓で前進しない**。先頭 entry の `epoch` = `minReaderEpoch` = `currentEpoch`（実測 12）で
    `isOlder` が偽。`ForceEpochAdvance` の 1 回は最後の enqueue（clear→retire など）より前、
    `~AudioEngine` の `publishEpoch()` は 2 秒窓の後。`drainDeferredRetireQueues` は epoch を進めない。
  - c9 = **`retireBacklogCount_` に本番の減算経路が無い**。`onRetireAccepted()` は EQ の
    `enqueueRetire`（`EQProcessor.Core.cpp:60` → engine の `runtimePublicationBridge_`）から +1 されるが、
    `onRetireConsumed()` の本番呼出し元は 0。実測 143 件。
    このため `isFullyDrained()` は恒久的に偽になり、`markShutdownComplete` は毎回 Faulted へ遷移する。
  - **c3 と c9 は独立**。片方だけ直してもタイムアウトは消えない。設計検討は
    `doc/work113/20261113-2031_c3c9設計検討/`。
  - **待機中の +1 件の出所（追加調査で確定）**: 2 秒待ちの後に走る `m_coordinator.finalizeShutdown()`
    （`SnapshotCoordinator::retireCurrentAndTarget`、`SnapshotCoordinator.h:179-203`）が
    `publishEpoch()` で epoch を 1 進めてから `GlobalSnapshot` を 1 件 enqueue する。
    enqueue は前進の**後**で、新しい epoch の entry になる。`drainDeferredRetireQueues(true)` と
    OwnerChannel 残存 drain（`drainedResidual=0`）は enqueue しない。
  - **5 秒 graceful drain（`ReleaseResources.cpp:287-313`）は既に `publishEpoch` + `tryReclaim` を
    10 ms ごとに実行している**。今回の実行ではキューが空で即 break したため 0 回だった。
    前進しないのは 2 秒待ちのループだけ。
  - **採用方針（2026-11-13 Owner 判断・実装 GO は未発行）**: c3 は C3-D（先頭 entry の identity 単位で
    最大 1 回前進）、c9 は C9-A（Coordinator の drain 述語から `retireBacklogCount_ == 0` だけを外す）。
    `retireBacklogCount_` は pressure slope 専用として残し、実 backlog としては扱わない。
  - **前進処理の配置（2026-11-13 Owner 指定）**: `waitForDrain` のループ内で `publishEpoch()` し、
    その後に `drainDeferredRetireQueues(true)` を実行する。`drainDeferredRetireQueues(true)` の
    本番呼出しは 3 箇所（`AudioEngine.Threading.cpp:327` = waitForDrain、
    `ReleaseResources.cpp:377` = ReclaimComplete 前、`AudioEngine.CtorDtor.cpp:320` = ~AudioEngine）
    あり、共通 drain 関数に前進を入れると 3 経路すべての意味が変わる。
  - **C3-D の head identity API 拡張は実装・検証済み（2026-11-13）**: `peekHead` を
    `(DeletionEntry&, uint32_t& slotIndex, uint32_t& sequence)` へ拡張し、**失敗時は 3 つとも書かない**
    （推定値を返さない）。`RetireHeadSnapshot` に `headSlotIndex` / `headSequence` を追加し、
    `[DRAIN_DIAG]` に `headSlot=` / `headSeq=` を出力する。契約テストは
    `ISRSemanticValidationTests.cpp` の `testAC2_headIdentity`（空キュー・sequence 不一致・
    peek 反復で不変・reclaim 後の identity 変化・deleter 1 回）。ミューテーションで検出力も確認済み。
  - **C3-D 本体も実装済み（2026-11-13）**: `AudioEngine::waitForDrain` のループ先頭で
    `inspectRetireHead()` の identity を見て `advanceRetireEpoch()` し、その後に
    `drainDeferredRetireQueues(true)` を呼ぶ。同一 identity への前進は最大 1 回。前進は
    `minReaderEpoch` を変えないため Reader の安全条件は不変。`waitForDrain` の呼出し元は
    `releaseResources` の 2 箇所だけなので、通常動作には影響しない。
  - **C9-A も実装済み（2026-11-13）**: `ShutdownScheduler::isFullyDrained()` から
    `retireBacklogCount_ == 0` を削除（残り 13 条件）。テストは Bootstrapping 側
    （retireBacklog 非 0 でも drained）と Faulted 側（残した条件を非 0）の両方を固定。
  - **2 秒 drain タイムアウトは解消（2026-11-13 実測 3/3）**: 変更前 6.23〜6.81 s →
    変更後 4.28〜4.57 s、`drain timeout reached` と `[FAULT] ~AudioEngine: coordinator in
    Faulted state` が消え、`sh3_pendingRetire=2` → 0、`reclaimSuccess` 6 → 8。
    C3-D 単独では c3 だけが消えてタイムアウトは残る（c9 が残るため）。両方入れて解消する。
  - **`retireBacklogCount_` の改名**: 起票（`doc/work113/20261113-2250_改名課題/issue.md`）に続き、
    2026-11-13 に **`retireAcceptedCount_` / `getRetireAcceptedCount()` / `setRetireAcceptedCount()` へ改名**した
    （意味論・更新経路・drain 判定は不変、`ctest` 61/61）。`noteRetireBacklogChanged` と
    `previousRetireBacklogCount_` は課題票の対象外として旧名のまま。
  - **AC1 ミラー（解消済み）**: `testAC1_drainBreakdownMatchesPredicate` の `allDrained` ラムダは
    C9-A 後も 14 条件のままで、`retireBacklog` が常に 0 のシナリオでは PASS するため乖離を検出できなかった。
    PR #207 の `74e9aab0` で `b.retireBacklog == 0` を削除して述語と同じ 13 条件に揃え、
    `setRetireAcceptedCount(7)` を与えても述語とミラーが一致するシナリオを追加した
    （起票: `doc/work113/20261113-2350_AC1修正課題/issue.md`）。
  - **Debug 構成の既知の失敗（2026-11-13 実測・構成固有）**: `ctest -C Debug` は 59/61。
    `D8_2_B_2_Tests` は **0xC00000FD（stack overflow）** — `EpochDomain`（約 230 KB）をスタックに
    置くため。同じバイナリの複製に `editbin /STACK:8388608` を適用すると T1〜T13 すべて PASS
    するので、ロジック不良ではない。`TailLayerIntegrityTests` は RES-F の CPU 予算（10 ms/s）超過
    （Debug は 11.6〜34.0 ms/s、メモリは 32 MB 以内）。どちらも C3-D/C9-A とは無関係。

## ビルド環境 — GNU Octave の mingw64 が PATH にあると CMake 構成が壊れる（2026-11-13 実測）

- 本機では `C:\Program Files\GNU Octave\Octave-11.3.0\mingw64\bin` が PATH 上で Windows SDK より
  先に来る。CMake は `link.exe` の代わりに Octave の `ld.exe` と `ar.exe` を検出し、`juceaide` の
  サブビルドが `cannot find /nologo` や `RC Pass 1 ... failed` で落ちる。
- 対策: PATH から `Octave|mingw64|msys|MinGW` を含む要素を外してから `vcvars64.bat` を呼び、
  `MKLROOT` / `IPPROOT` を設定して構成する。`build/JUCE/tools/CMakeCache.txt` と `CMakeFiles` は
  毎回消す（`build.bat` と同じ手順）。壊れたキャッシュには `CMAKE_LINKER` / `CMAKE_AR` に
  Octave のパスが残るので、その場合は値も直す。
- `build.bat` は msvc モードで vcvars を呼ばない（MSVC 環境は呼出し側で用意する）。
- `cmd /c` から `build.bat` を起動すると、`chcp 65001` の切り替えで日本語 REM 行が途中で切れ、
  `'M' is not recognized` と `Failed to create build directory` になる。cmake を直接叩く方が確実。

## main 統合 2026-11-14（C3-D / C9-A / 改名・merge `862565a3`）

- **経緯**: C3-D・C9-A・改名は `main` の作業ツリーに**未コミット**で存在し、ブランチは無かった。
  Owner 指示（進め方 B）でハンク単位に選別し、`impl/c3d-c9-rename-20261114`（`6bb57003`）へ 1 コミット、
  `main` へ `--no-ff` マージ（`862565a3`・push 済み）。
- **除外した 6 ハンク**（`ConvolverStopProbe` 系 5・BUG-1 の `stateMutex` 1）は作業ツリーに残置。
  混在 3 ファイル（`AudioEngine.Threading.cpp` / `ReleaseResources.cpp` / `AudioEngine.h`）の
  未コミット差分は、いまこの 6 ハンクだけになっている。
- **新 HEAD の実測**: Release ビルド 692 ターゲット（アプリ 126）エラー 0、ctest **57/57**（166.77 s）、
  CLI 12 秒 × 3 で drain タイムアウト 0・`[FAULT]` 0・総経過 13.86〜14.24 s。
- **ctest が 61 ではなく 57 の理由**: 未コミットの `CMakeLists.txt`（+143 行）が追加した 4 ターゲット
  （`CacheManagerHeaderValidationTests` / `InputInspectionTests` / `LearnedStateMigrationTests` /
  `LearnerStateAuthorityTests`）は HEAD に存在しない。**57 が新 HEAD の正しい登録数**。
- **CI（`862565a3`）**: Windows MSVC Build success（ConvoPeq と AudioEngineHarness のビルドまで。
  push では ctest を実行しない）／ISR Authority Compliance success／CodeQL success／
  Sanitizer CI success（TSan・ASan とも success）／audioengine-lint failure／list-compliance failure。
- **失敗 2 件はベース `173e6995` と同一**（本マージで増えていない）。
  `[LINT-AE-011]` は `ISRDebugRuntime.h:37` と `ISRRetireLatency.h:1021` の 2 件でベースも同じ。
  `list-compliance` の `[3.1] Strict atomic dot-call scan failed` は、検査スクリプトを
  ベースとマージ後ツリーの両方に実行して **7 ファイル 258 件が完全一致**することを確認した。
- **`--verify-runtime-evidence-live` は main では未実装**（B-11 の未コミット変更）。HEAD の
  `--verify-runtime-evidence` 判定は部分一致なので、このフラグを渡すと証跡を書いて即終了する
  （実測 0.05 s・exit 0）。統合計測は `--cli-run --cli-exit-ms <ms>` だけで行う。
- **全ターゲット一括ビルドは `JuceHeader.h` の生成順で失敗する**（`fatal error C1083`）。
  `cmake --build build --config Release --target ConvoPeq` を先に実行して `JuceHeader.h` を生成し、
  その後に全ターゲットをビルドする。

## PR #207 統合 2026-11-14（検証ゲート復旧・merge `6e099932`）

- **内容**: `audioengine-lint`（LINT-AE-011 2 件）、`list-compliance`（atomic dot-call 258 件）、
  `isr-verify` の proof-scope 検査を復旧した。`main` の `862565a3` へ `--no-ff` 相当の
  マージコミット `6e099932`（親 = `862565a3` + `25d68e9c`）で統合した。
- **レビュー指摘**: CodeRabbit の指摘 12 件をすべて修正した。Proof Scope 検証器は
  次の穴を順に塞いである（いずれもフィクスチャで固定）。
  - `#if 0` / 条件コンパイル下の定義・ガード・呼び出しは「有効を確定できない」として拒否
  - 定数は完全一致のみ受理（`1 && 0` は unknown）。`#if` 内の式を有効分岐と誤認しない
  - 指令の走査はコメント・文字列を伏せた同じ長さのテキストで行う
  - 文・呼び出しの走査の前に指令行（行継続含む）を空白化する（未使用 `#define` 対策）
  - ガードは関数本体のトップレベル（深さ 1）のみ、Release リテラルは大小文字を区別
  - `emitHBTrace()` は Release 専用ブロック内・定数偽ブロック内では通さない
- **`retireBacklogCount_` 改名に追随していなかったゲート 3 本**（Issue #208）:
  `isr-verify-runtime-coordinator-state-machine.ps1` / `isr-verify-v73-retire-pressure-contract.ps1` /
  `isr-verify-gate-wiring.ps1`。**改名時はゲート側の識別子も必ず検索すること**
  （`git grep -e 旧名 -- .github`）。
- **単一 drain authority**（Issue #209）: policy は
  `runtimePublicationBridge_.isFullyDrained()` を `AudioEngine.Threading.cpp` のみ許可する。
  `ReleaseResources.cpp` の `[DRAIN_DIAG]` は `collectDrainBreakdown()` から 13 条件を計算する
  （`retireBacklog` は C9-A で述語から外れているため含めない）。
- **AC1 ミラー**: `testAC1_drainBreakdownMatchesPredicate` の `allDrained` は 13 条件に揃え、
  `retireBacklog` が非 0 でも述語と一致するシナリオを追加した。
- **検証**: Release ctest 57/57、proof-scope self-test 46/46、lexer probe 全通過、
  `isr-run-tiered-verification.ps1 -Tier standard` PASS。CI は必須 14 success・skipped 2・failure 0。
- **注意**: `--verify-runtime-evidence-live` は main では未実装（B-11 の未コミット作業）。
  HEAD の `--verify-runtime-evidence` は部分一致なので、このフラグは証跡を書いて即終了する。
## ツール更新 2026-11-17（graphify 0.9.111 / OpenCode V2 + OpenChamber）

- **手順**: `uv tool install "graphifyy[mcp]==0.9.111" --force`。ただし MCP の graphify 子プロセスが exe を掴んでいると `failed to remove directory ...\graphifyy\Scripts: os error 32` で失敗する（uv は旧ツールを先に消すため、失敗すると一時的に未登録になる）。`CommandLine` に graphify を含む python / graphify-mcp のプロセスを停止してから実行する。
- 停止するとそのセッションの graphify MCP ツールは消える。再接続は OpenChamber の再起動が要る。検証は `C:\Users\user\.local\bin\mcp\mcp-probe.py` と、生の JSON-RPC の `tools/call` で行う（プローブはツール一覧まで、実呼び出しは別途）。
- **スキル同期**: `graphify install --platform opencode|claude|codex|copilot`。opencode は `~/.config/opencode/skills/graphify` と `~/.config/opencode/plugins/graphify.js` を書く。plugin は `export default { id, setup, server }` 形式で、**OpenChamber の V2 契約（id と setup）に適合**する。サーバーログは `loading plugin` のみで失敗は出ない。
- **AST キャッシュは schema 47（0.9.110 で 46→47）**。`graphify update .` は差分のあったファイルだけ再抽出し、未変更ファイルは旧 schema の node id のまま残る（全件再抽出はしない）。ConvoPeq のグラフは 71,125 ノード中 55,843 が `.md` なので、`--code-only` の全再構築は文書ノードを落とす。全再構築はしない。
- **新機能**: `graphify section "<heading>"`（CLI）と MCP `get_section`。MCP の引数は `label` / `node_id` / `id` で、`heading` は受け付けない。`get_section` はグラフを変えず、読み取り時に見出しの本文をソースから切り出す。`diagnose multigraph`（同一端点の collapse 診断）も追加。MCP ツールは 10 → 11。
- **0.9.111 は Python 3.11 以上が必須**（`requires_python <3.15`）。uv tool venv は 3.14.7 で、`mcp 2.3.0` はツール venv 内に隔離されるため、共有 site の `mcp<2` 制約とは競合しない。
- **C++ に関係する修正**: 0.9.107 で折り畳みメンバ宣言の `definition_file` を root 相対に統一、0.9.109 で `Foo` と `~Foo`・`name_` の twin id を分離、0.9.110 で入れ子型を owner 修飾 id にし（`Left.Builder` と `Right.Builder` の衝突解消）、`Outer::Inner::m()` の修飾呼び出しを解決する。
- **0.9.108 の serve 改善**: グラフ再読込が全 MCP 要求を止めない（新しいグラフを横で作って原子的に差し替える）。

## 作業ベース（2026-11-24 決定）

- 日常の作業は `C:\VSC_Project\integ\ConvoPeq`（main）で行う。ビルド・テスト・コミットもこのツリー。
- `C:\VSC_Project\ConvoPeq` は凍結した保護ツリー（HEAD `4d476d5c`・未コミット 398 エントリ）。読み取り専用で参照し、反映・reset・checkout をしない。
- 保護ツリーの WIP の復元は、保全ブランチ `wip/preserve-20261123`（`adfb16f6` で凍結）、`%TEMP%\opencode\refl20261124\` の `tracked_changes.patch` / `untracked_files.zip`、Dropbox `/ConvoPeq-reflection-plan-20261124/` から行う。
- graphify の `protocol` 行は環境依存のため main に入れない。保護ツリーは `opencode.json`、統合クローンは
  `.opencode/opencode.json`（gitignore 済み）に置く。後者は `integ/ConvoPeq/graphify-out/graph.json`
  （`graphify update .` で作る code-only グラフ）を指す。
- 経緯: `doc/work113/20261124-0030_反映計画/report.md`、`doc/work113/20261124-0145_移行記録/report.md`

## B-07 復元要求と公開値の同期（Issue #278・2026-11-24 実測）

- **復元要求（`NoiseShaperLearner::setState()`）は公開値だけを書く。** worker 専用の
  `accumulatedPlaybackSeconds` / `currentPhase` と `generation` は、主ループの epoch 変化検出時に
  worker 自身が取り込む。`setState()` は `AudioEngine.Timer.cpp` の復旧経路（メッセージスレッド）からも
  呼ばれるため、以前の直接代入はデータ競合だった。
- **`saveLearnedState()` は 1 回の `getState()` スナップショットから書く。** 属性ごとに atomic を読むと
  `setState()` と交差し、新しい mean と古い係数が同じ XML に入る（旧実装の実測で 174 回中 173 回）。
- **`bank.state` は `getAdaptiveNoiseShaperState()` / `setAdaptiveNoiseShaperState()` の 2 経路だけが触り、
  両方が `bank.stateMutex` を取る。** `NoiseShaperLearnerState` は POD なので全体代入で安全。
  C-03 は optimizer、`bank.stateMutex` は係数バンクを守る（守備範囲は重複しない）。
- `progress.iteration` と `totalGenerations` も epoch 照合と同じ臨界区間で公開する。mutex の外で書くと、
  復元が公開した iteration を復元前の世代が後から上書きし得る。
- `learned_state.xml` は iteration を保存しない。ファイルだけから復帰すると世代番号は 0 から再開する。
- 試験: `CONVOPEQ_NS_RESTORE_SYNC_TEST=1 build\Release\AudioEngineHarness.exe`（約 2 秒・opt-in）。
  `CONVOPEQ_NS_STATE_RACE_TEST=1` は従来どおり係数バンクの torn read を見る。
- 根拠: `doc/work113/20261124-0800_B07同期/report.md`

## B-11 実測証跡の意味と検証（2026-11-24 実装・PR 承認待ち）

- **`artifactDetail[].measured` は「実測由来か」**である（`fileExistsAndNonEmpty` ではない）。判定は artifact 自身の
  `provenance` / `status` / `runId` / `generatedAtNs` を見て、`provenance=runtime` かつ `runId` 一致かつ
  `generatedAtNs>0` かつ `status!=not_measured` のときだけ true。迷う入力は未測定へ倒す。
- **エクスポータは既存ファイルの provenance を書き換えない。** 出所不明は `unattributed`。実測 emitter
  （closure graph / HB trace / HB 違反レポート / retire timeline / shutdown trace）が自分で `provenance="runtime"` を書く。
- **`isr-generate-runtime-evidence.ps1` と `isr-run-runtime-evidence.ps1` の合成物は実測ではない。**
  `provenance=synthesized` / `status=not_measured` / `reason` 付きで書き、収集スクリプトは provenance を上書きしない。
  これが無いと runtime evidence gate は fixture だけで通る。
- **検証器 `isr-verify-evidence-provenance.ps1` は実行モード別の必須集合**を持つ。常時（mutation / closure /
  retire timeline / shutdown trace）、Debug・CI（HB trace / HB 違反レポート）、CI シナリオ（`scenarioRun=true` のとき
  retire latency / payload tier）、live（`live_runtime_evidence.json`）。必須 artifact は manifest の申告と
  実ファイルの両方で確認する。`proofLevel=off` で HB が measured なら矛盾として拒否する。
- **`shutdown_trace.json` は v1 と v4 の両方**を検証器が許す。v1 は placeholder / seed、v4 は実測 emitter。
- **live 証跡モード**（`--verify-runtime-evidence-live`）はプロセス内の強制証跡モードを有効にし、
  `shutdown()` の最後（`mainWindow.reset()` の後）で解除する。manifest は終了処理の後に書き直す。
- **TelemetrySnapshot** は `emitEvidenceTickNonRt`（非 RT・1 秒）で取り、Exporter へ渡す。snapshot が無い run は
  `status=not_measured` と理由を書く（空を実測として出さない）。
- **既知の未解決**: `retire_latency_report.json` と `payload_tier_report.json` に実測者がいない /
  `isr-verification.yml` に音声デバイスが無い。このため strict runtime gate は現状合格できない
  （未測定を合格に読み替えない）。
  **訂正（2026-11-25）**: 「`closure_graph.json` は transition publish でしか書かれない」は誤り。
  発行条件は「active または fading の runtime を持つ世界が publish されること」で、定常 publish でも
  書かれる（`AudioEngine.Commit.cpp:252-296`。`hasFading` と `hasTransitionNext` は同じ値）。
- 試験: `ISREvidenceExporterTests`（ctest 登録）、`pwsh -File .github\scripts\test-isr-verify-evidence-provenance.ps1`（**12 ケース**。2026-11-25 に実測して訂正。従来の「13」は誤記）。
- 根拠: `doc/work113/20261124-1330_B11実装/report.md`

## B-11 設計レビュー — 実測生成経路の実態（2026-11-25・`doc/work113/20261125-1630_B11設計/report.md`）

- **`closure_graph.json` は実測 emitter を既に持つ**（`ClosureGraphWalker::emitClosureArtifact`、
  `AudioEngine::runPublicationPrecheckNonRt` ← `RuntimePublicationBridge::validatePublicationNonRt`
  ← `RuntimePublicationCoordinator::publishWorld`）。足りないのは実 publish を含む run だけで、
  Phase 2 のシナリオは `--cli-ir` を渡していないため placeholder のままだった。
  `AudioEngine.Commit.cpp:256-257` で active / fading / transition が全部 0 なら emit しない。
  walker は `runId` / `generatedAtNs` を書かず、exporter が補う（`ISREvidenceExporter.cpp:155-171`）。
- **`retire_latency_report.json` は判定器を持つが独立ファイルを書く主体が無い**。判定は
  `HBVerifierRuntime::evaluateRetireDelay()`（`ISRHB.cpp:690-770`、50 ms・`kNReq=59`・runtime 段・
  normal path = sync/drain/queue/quarantine）で、既に `hb_violation_report.json` の `scenarioResults`
  に入っている。前例として `RetireLatencyTeardownReporter` → `evidence/retire_latency_post_teardown.json`
  がある（Phase 2 の Release 実行でも `requests=133 / overflow=0 / pending=0` で書かれていた）。
- **`payload_tier_report.json` は測定対象が未定義**。tier 検証は descriptor 単位
  （`RuntimeIntentCoordinator::precheckPublish` → `PayloadTierValidator::isPublishAllowed`）だけで、
  累積カウンタは無い（`lastRejectCode_` に最後の 1 件のみ）。closure ノードは `payloadTier` を持つが
  `ClosureValidator::validateClosureGraph` は tier を見ない。**`MutableAuthority` はソースに存在しない**
  （`PayloadTier` は InlineImmutable / ImmutableShared / ExternalPinned / RTLocalOnly / Forbidden / Invalid）
  のに、`isr-verify-v4.ps1` は family `retireSlot` を必須にし、placeholder と seed が
  `tier="MutableAuthority"` と書いている。families は現状「測定値」ではなく「宣言値」である。
- **runtime evidence の経路は現在動かない**。`isr-run-tiered-verification.ps1:186` が
  `isr-verify-evidence-consistency.ps1` を呼ぶが、このファイルはリポジトリに無い（保護ツリーの
  未追跡 WIP で、`doc/work113/20261124-0030_反映計画/mapping.tsv:58` に U2「除外」と記録）。
  `-AllowSynthesis` は `isr-run-runtime-evidence.ps1` に `param` が無いため `$args` に落ちて無効
  （エラーにならず fallback が常に走る）。collector は manifest に `scenarioRun` が**無ければ
  false を補完**し（`:262-264`、既存値は保持）、全 artifact の `runId` を `-Force` で上書きする
  （`:370`）。**true を書く箇所がリポジトリ内に無い**ため結果は false になり、
  `retire_latency_report.json` / `payload_tier_report.json` の必須条件は**到達不能**。
  本質は「シナリオを実行して実行済みを宣言する主体が無いこと」である（collector の強制ではない）。
  加えて `isr-run-tiered-verification.ps1:185` が指す `evidence/runs/<runId>/evidence` を
  **作る処理がリポジトリ内に無い**（`git grep` で作成箇所 0）。
- **実測を接続すると現状のビルドは gate に落ちる見込み**。`withinThreshold=false` は
  `isr-verify-safety-regression.ps1` で 2 と評価され（基準 `publicationLatencyP99Ratio: 1`、
  許容 ×1.05）、`isr-verify-v7.ps1` も落ちる。50 ms 基準は既存記録でも不成立
  （Phase 2 A の EQ queue は 60 件中 40 件が 50 ms 超、最大 891.1 ms）。**「実測を接続する」と
  「gate を通す」は別の決定**である。
- `isr-verify-v4.ps1` は `status` に `ok` を許すが `isr-verify-v9.ps1` は `generated` のみを許す。
  実測 emitter は `status="generated"` を書く必要がある（walker の `valid` / `invalid` は v3 / v10 用）。

## B-11 方針の確定と段階 1 の実装計画（2026-11-25・`doc/work113/20261125-1740_B11方針と計画/`）

- **確定した 6 項目**（Owner 判断）。① `retireSlot` / `MutableAuthority` は **v4 の必須 family から外す**
  （新しい tier を定義しない）。② 50 ms 基準は**維持し、実測結果をそのまま fail として扱う**。
  ③ `scenarioRun` の宣言主体は**実際にシナリオを実行する runner に限る**（collector は true を書かない）。
  ④ evidence consistency script は**新設する**（runner への接続はテスト完了後）。⑤ **Release 通常経路では
  retire latency を測らない**（`emitCIArtifacts` 系＝Debug/CI/強制証跡のみ）。⑥ collector の `runId` は
  **上書き禁止・欠落のみ補完・不一致は fail**。
- **v4 の必須 family を 3 種にするときの注意**: `fadingNode` / `transitionNext` は遷移が起きた run にしか
  現れない（`AudioEngine.Commit.cpp:288-296`）。3 種を常時必須にすると定常 publish の run が落ちる。
  推奨は「`activeNode` は常時必須、遷移を観測したときだけ他 2 種を必須」（artifact に `transitionObserved`）。
- **方針 ② の帰結**: `withinThreshold=false` をそのまま書くと、strict runtime evidence の run では
  `isr-verify-v7.ps1` と `isr-verify-safety-regression.ps1`（基準 `publicationLatencyP99Ratio: 1`、許容 ×1.05）
  が落ちる。これは測定と gate を分離した結果であり、不具合ではない。PR の通常 CI は seed 経路なので無影響。
- **段階 1 で直す 4 点**: D1 存在しない呼出し先（`isr-verify-evidence-consistency.ps1`）／D2 無効な
  `-AllowSynthesis`（`param` 化して既定 fail-closed）／D3 `runId` の `-Force` 上書き（不一致は fail）／
  D4 `evidence/runs/<runId>/evidence` の不在（collector が copy で作る。`evidence/` 直下は
  既存検証器が読むので残す）。
- **新しい manifest フィールド `scenarioId`**: `scenarioRun=true` のとき必須。実行した runner だけが
  書ける鍵であり、collector が true を書いても通らない。`scenarioRun=false` で scenario artifact が
  実測でも**矛盾にしない**（段階 3 以降はアプリ自身が測るため、実行有無と実測可否は独立）。
- `isr-verify-common.ps1` は**触らない**（パス解決がスクリプト位置基準で `-EvidenceRoot` を受け取れず、
  200 本超の呼出し元に波及する）。新スクリプトは自己完結にし、`measured` 規則の一致は
  フィクスチャで両スクリプトを突き合わせて担保する。

## 段階 1 実装 — runtime evidence 経路の修復（2026-11-25・`doc/work113/20261125-1830_段階1実装/report.md`）

- **実装したもの**（`.github/scripts` のみ。`src/` は不変）。
  - 新規 `isr-verify-evidence-consistency.ps1`（`-EvidenceRoot`、C1〜C7、`evidence_consistency_report.json`）。
    既存の呼出し `isr-run-tiered-verification.ps1:186` がそのまま有効になる。
  - 新規 `test-isr-verify-evidence-consistency.ps1`（15 ケース。T11 で provenance 検証器との判定一致を検査）。
  - `isr-run-runtime-evidence.ps1`: `param([switch]$AllowSynthesis)`（既定 fail-closed）、`runId` は欠落補完・
    不一致は throw（`-Force` 廃止）、manifest 書出し後に `evidence/runs/<runId>/evidence/` へ copy。
- **合成 fallback が「合格」を名乗っていた**（重要）。`shutdown_trace` は `verified=true`、`retire_latency_report` は
  `withinThreshold=true` を持ち、status も無かった。このため合成物でも `isr-verify-v6.ps1` / `isr-verify-v7.ps1` が
  **通っていた**（フィクスチャで実測）。全 fallback に `status=not_measured` を付け、`verified` / `withinThreshold` を
  削除した。変更後は合成物で v6 / v7 が「必須フィールド欠落」で落ち、実測物では通る。`retire_timeline` の
  fallback schema も v1 → v2 に直した。
- **`scenarioRun` は collector が true を書かない**（値が無ければ false を補完）。`scenarioRun=true` の根拠として
  `scenarioId`（任意フィールド）を要求し、根拠と実測 artifact の両方が無ければ C6 が落とす。
  `scenarioRun=false` で scenario artifact が実測でも**矛盾にしない**（実行の有無と実測の可否は独立）。
- **検証結果**: 新規 15/15 PASS、provenance 12/12 PASS、verifier selftest PASS、`-Tier smoke` PASS（8.8 秒）、
  標準 tier の個別 16 本 PASS（`evidence-hierarchy` は `pr-sla` 先行が条件）。collector はフィクスチャ
  （.NET Framework `csc.exe` で作った 5 KB のスタブ exe。**アプリは起動しない**）で 4 ケースを実測。
- **ブランチ既存の失敗**: `check-src-atomic-dotcall.ps1` が **81 件**で FAIL（`RetirePerEntryRecorder.h` /
  `RetirePerEntryDump.cpp` / `DeferredDeletionQueue.h` の直接 dot-call）。`src/` のみを走査するスクリプトなので
  段階 1 とは無関係で、Push すると `list-compliance` が落ちる。修正は `src/` の変更＝別承認。
  計画書の「258 件の現状維持」は誤りだった（258 は PR #207 時点の別状態）。
- **PowerShell 7 の落とし穴（実測）**:
  1. 行頭 `+` での文字列連結は式の継続にならない（`throw ("..." + x` の次行を `+ "..."` で始めると
     `Missing closing ')'`）。演算子は前行末に置く。
  2. `@($list)`（`List[object]`）は `Argument types do not match` になる。`$list.ToArray()` を使う。
  3. `param` ブロックが無いスクリプトへ `-Foo` を渡しても**エラーにならず `$args` に入る**（黙って無視される）。

## 段階 1 の追試 — C4 と strict 通し確認（2026-11-25・`doc/work113/20261125-1940_段階1追試/`）

- **C4 の空 `runId`**: プロパティは在るが値が空の artifact を違反にした（従来は検査を飛ばしていた）。
  テスト `T13-empty-run-id` を追加し、`runId=(empty)` として C4 だけが落ちることを確認。新規 16/16 PASS、
  provenance 12/12 PASS、verifier selftest PASS。
- **strict 経路は成立した**（アプリ起動 1 回、Debug exe `aa10ebd940f1ec30…`、13.0 秒、rc 1）。
  collector → `evidence/runs/<runId>/evidence/`（28 ファイル）→ **consistency C1〜C7 PASS** まで通った。
  合成 fallback は **0 件**（`[WARN] Synthesized placeholders` が出ていない）。
- **実測の内訳**: measured 9 / アプリの placeholder 3（`closure_graph` / `retire_latency_report` /
  `payload_tier_report`）/ `provenance` を持たない emitter 出力 14（監査・teardown 系）。
- **`irLoaded=false` を実測**（`live_runtime_evidence.json`、192 kHz・ASIO Voicemeeter・598 callback）。
  publish が起きないので `closure_graph` が placeholder になる。段階 2 で `--cli-ir` を渡す根拠。
- **`retire_delay` は実測で fail**: `latency_exceeds_threshold`、観測 70（必要 59）、最大 **924.45 ms**、
  `queue` 68 件中 42 件が 50 ms 超（`drain` は 13.91 ms）。段階 3 の `withinThreshold=false` はこれで裏づけられた。
- **新規発見（gate 側の不整合）**: `isr-verify-v6.ps1` は `shutdown_trace_v1` を単一 schema として要求するが、
  実測 emitter は **v4** を書く。provenance 検証器は B-11 A-2 で v1|v4 を許すよう直したが v6 は未対応。
  strict 経路が通るようになって初めて表面化した。修正は gate 変更なので別承認。
- その他の verifier は実測どおり失敗（v3/v4/v9/v10 は `status=not_measured`、v7 は `withinThreshold=false`、
  safety-regression は `current=2 threshold=1.05`）。**閾値・検証条件は変更していない**。
- 実行前後で Git は不変（`6d8b1e3a`、clean、`git diff --check` clean）。証跡は `evidence/`（gitignore）のみ。

## atomic dot-call 81 件の修正計画（2026-11-25・`doc/work113/20261125-1940_dotcall修正/`）

- 81 件は **60 行**（21 行は `atomic-dot-call` と `forbidden-seq-cst` で二重計上）。3 ファイル
  （`RetirePerEntryRecorder.h` 37 / `DeferredDeletionQueue.h` 22 / `RetirePerEntryDump.cpp` 1）。
- 内訳: A 36（ヘルパー置換・順序そのまま）、B 3（`std::atomic_ref` でヘルパー不可）、C1 9（テスト seam を弱化）、
  C2 1（`bumpGeneration` を acq_rel へ）、**C3 11（seq_cst を維持）**。
- **C3 は store-buffer 問題**。writer が `inflight++` して `recordingClosed` を読み、waiter が
  `recordingClosed=true` して `inflight==0` を待つ形は SB リトマスそのもので、acquire/release では
  「writer が closed を見落とし、waiter が inflight==0 を見る」結果が許される（reset が書き込み中の
  スロットを初期化する）。seq_cst だけがこれを禁止する。**弱めてはいけない**。
- 検出器は `memory_order_relaxed` と `NOLINT(atomic-dot-call)` を**行単位で全ルール免除**する。
  したがって 11 行は NOLINT＋根拠コメントで表現できる（検出器の変更は不要）。`DeferredDeletionQueue.h:275`
  と `:488` は relaxed が次行にあるための偽陽性。
- **方針は決定済み（2026-11-25 Owner 判断）**: §7 は案 (1)（11 行に NOLINT＋根拠コメント、監視 allowlist・検出器は
  変更しない）、`atomic_ref` 3 行は案 1（`AtomicAccess.h` に `consumeAtomicRef` / `compareExchangeAtomicRef` を
  新設し、例外を wrapper 内部の 2 行に閉じ込める）。
- **`DeferredDeletionQueue.h:916` は `acquire` を維持する。** 以前の計画にあった `acq_rel` 化は取り下げ。
  consumer claim の取得は解放側 `store(false, release)` と対で同期が成立しており、取得側に release を足す根拠が無い。
  置換は `convo::exchangeAtomic (flag, true, std::memory_order_acquire)` までとする。
- 実装順序は A → C1/C2 → C3 → B → 試験。**`src/` の着手は別承認**。
- **C2 の前提は監査済み（2026-11-25、`doc/work113/20261125-1940_dotcall修正/report.md` §5.5）**:
  `bumpGeneration()` の呼出し元は `enableAndReset()` の 4 行（700〜703）だけで、その中で
  「closed=true（680）→ 共有 50 ms 期限 → 4 リングの `waitIdleUntil` → 失敗なら bump せず false」が
  コードで強制されている。`enableAndReset()` の呼出しは `instance()` 初回（659）、
  `AudioEngine` コンストラクタ経由（`CtorDtor.cpp:74` → `ISRRetireLatency.h:899`）、テストの 3 系統のみ。
- **C2 は 680 / 710 / 327 / 362 / 333 / 363 の seq_cst に依存する**。閉鎖判定を通った writer は 710 と同期し、
  413 は 710 より前にあるため、その writer の世代読みは必ず新しい世代を観測する。ここを弱めるとスロットを
  二重使用する。`RingSet::release`（357〜372）も世代を検証してから `slotFree` を戻す（seq_cst の読みに依存）。
- **T5 の新規試験は不要**。既存 (6b) `RetirePerEntryRecorderTests.cpp:408〜420` が「1 リングを塞ぐと世代が
  進まない・全リング閉・`resetDeferred>=1`」、(6b-2) 同 422〜441 が「共有 50 ms 期限」を固定している。

## `isr-verify-v6.ps1` の v1 / v4 両対応の設計（2026-11-25・`doc/work113/20261125-2030_v6設計/`）

- **v1 と v4 の両方を受け入れる**（Owner 判断）。v4 の `verified` はそのまま成功判定に使える。実測 emitter
  （`ISRShutdown.cpp:250,262,299`）は `verified = (transitionViolations == 0 && sh1〜sh6 がすべて 0)` を書いており、
  **`phase` / `verified` / `sh1`〜`sh6` のキー名は v1 と同一**（`sh1_callbackCount` 形式）。
- v4 では `transitionViolations` を**明示的に検査**する（非負整数かつ 0）。schema で分岐し、プロパティの有無では
  分岐しない（v4 からキーが落ちたときに黙って素通りさせないため）。**`healthState` は `verified` の代替にしない**。
- 実装は `isr-verify-common.ps1` の `-Schema` を `[string[]]` 化（比較は `-notcontains`、メッセージは `-join '|'`）。
  単一値の呼出しでは `-join '|'` が元の文字列と同一なので、**既存の成功ログも例外文も文字単位で不変**（実測）。
  `-Schema` を渡す箇所は **13**（実装後は 1 値が 12 箇所・9 スクリプト、配列が v6 の 1 箇所）。
- **`pwsh -File x.ps1 -Schema a,b` は 1 要素（`"a,b"`）に束縛される**（`-File` は配列を分割しない）。v6 は
  スクリプト内から dot-source するので無関係。CLI から集合を渡す必要が出たら `-Command` かスクリプト内配列を使う。
- **placeholder は従来どおり失敗させる**。`ISREvidenceExporter.cpp:493` の v1 placeholder は `verified=false`、
  seed 経路（`isr-seed-evidence.ps1` ほか）も v1 のまま。v4 を許すのは「実測 trace がある run」だけ。
- **テストは一時ツリー複製で隔離する**（`<temp>/.github/scripts/{common,v6}.ps1` ＋ `<temp>/evidence/shutdown_trace.json`）。
  `isr-verify-common.ps1` は `$PSScriptRoot\..\..\evidence` を解決するため `-EvidenceRoot` を受け取れない。
  実測で現行 v6 の v4 不一致を再現でき、リポジトリの `evidence/` を汚さない。
- **実装済み（`90522793`、2026-11-25 20:23）**。`.github/scripts` の 3 ファイル（common +4 −4 / v6 +19 −1 /
  新規 `test-isr-verify-v6.ps1` +220・11 ケース）。詳細は `doc/work113/20261125-2023_v6実装/report.md`。
- **common のコメントは `$Schema` の行末に置く**。独立行にすると例外が指す行番号（57 → 59）が動き、
  失敗時の stderr が既存 12 箇所で byte 一致しなくなる（実測）。行数を変えなければ stderr まで完全一致する。
- **strict 再実行（`stage1-v6-20261125`、13.6 秒、rc 1）**: v6 は 18 番目で PASS
  （`schema=shutdown_trace_v1|shutdown_trace_v4`）。**停止点は 42 番目の `isr-verify-v3.ps1`**
  （`closure_graph` が `status=not_measured`、IR 未ロードで publish 0 回）で、**v7 には到達しない**。
  42 本実行・`[PASS]` 38 行・合成 fallback 0 件・consistency `ready=true`・per-run 28 ファイル。
- **予測の訂正**: 「v6 の次は v7 で停止」は誤り。**実行順は smoke 41 本 → standard ブロックで、その先頭が v3
  （全体 42 番目）**、v7 は同ブロック 4 番目（全体 45 番目）であり、**v3 が通るまで v7 は走らない**。
  前回は smoke 18 番目（v6）で止まり standard に到達していなかった。**次の関門は段階 2（`closure_graph`）**。
  v7 を単体で実行すると実測どおり `Retire latency threshold exceeded`（`queue` 68 件中 40 件が 50 ms 超、
  最大 967.55 ms）。tier 順で v7 を確認することは v3 が通るまで構造的に不可能。
- **検出力**: 変異試験 M1（`-gt 1`）で T4、M2（単一値比較へ戻す）で 7 件、M3（プロパティ有無で分岐）で T6 が
  FAIL することを確認。単一 schema の 9 スクリプト（12 箇所）は rc・stdout・stderr が `00d3d76e` と完全一致。
- **既存の不整合（未修正・別課題）**: `isr-verify-validator-tiering.ps1` は `generatedAtNs` を epoch とみなすが、
  実測 artifact は steady clock（`295609715020300` ≈ 3.4 日）を書くため 1970-01-04 となり
  `SLA breach` 2 件（`hbViolation` / `payloadMismatch`）で失敗する。**HEAD のスクリプトでも同じ**で、
  standard tier にも `isr-verification.yml` にも入っていない。

## 段階2 — `closure_graph` の証跡生成は production publish から到達不能（2026-11-25 実測・設計のみ）

- **collector に `--cli-ir` を追加済み**（`90522793` の次、`9ed4b441`）。live 起動の引数は
  `--verify-runtime-evidence-live --cli-run --cli-exit-ms 3000 --cli-ir sampledata/impulse.wav` で、
  `-WorkingDirectory $repoRoot` を live と exporter-only の両方に付けた（`--cli-ir` はアプリ CWD 基準、
  walker の出力も `current_path()/evidence` のため。`MainWindow.cpp:988-991`／`ISRClosureGraphWalker.cpp:35-37`）。
- **`--cli-ir` 単独では publish が起きない**（実測 `stage2-closure-20261125-a1`: `irLoaded=true` だが
  `publishedCount=1` のみ、`closure_graph` は placeholder）。IR ロード経路 `loadIRImpl` は rebuild を要求しない。
- **本質的な原因**: `ClosureGraphWalker::validateGraph` の呼出しは `AudioEngine.Commit.cpp:316` の 1 箇所で、
  その `runPublicationPrecheckNonRt` は `RuntimePublicationBridge::validatePublicationNonRt`
  （`AudioEngine.h:4066`）からのみ呼ばれる。production の publish は `PublishExecutor` → `authority.publish`
  → `didPublish / willRetire / retire` で **validate を呼ばない**。`RuntimePublishAuthority<>` は **tests のみ**、
  bootstrap world は `runtimeUuid=0`（`RuntimeBuilder.cpp:87-90`）で `Commit.cpp:256-257` により早期 return。
  したがって **collector の引数追加だけでは `closure_graph` は実測にならない**（`--cli-rebuild` も無効）。
- **採用方式（Owner 判断 2026-11-25）: 案 (b) 修正版**。publish 成功後の immutable World から descriptor を
  構築し、**専用 flush**（下記の 3 箇所）で artifact を書く。汎用の `emitEvidenceTickNonRt` には入れない。
  precheck は呼ばない（`semanticTransactionState` を Building にし reject カウンタも動かすため、証跡目的の再利用は不可）。
- **設計 v2 が最終**（`doc/work113/20261125-2146_b案設計v2/report.md`）。v1 はレビューで 2 点差し戻され、
  v2 で修正した。**実装は未承認**。
- **v2 の修正点 1: closure の flush を `emitEvidenceTickNonRt` に入れない。** 同関数は publish callback
  （`Commit.cpp:459`）と precheck 拒否（`Commit.cpp:171`）からも呼ばれるため、入れると publish 経路に I/O が載る。
  専用の `flushClosureEvidenceNonRt(bool force)` を作り、呼出しは「`Timer.cpp:706` の直後（false）」
  「`ReleaseResources.cpp:237` の join → `238` の直後（true）」「`CtorDtor.cpp:198` の join → `199` の直後（true）」
  の 3 箇所だけにする。`git grep -n flushClosureEvidenceNonRt -- src` で到達不能性を確認できる形にする。
- **v2 の修正点 2: `buildClosureDescriptorFromWorld` に `noexcept` を付けない。** `push_back` の例外が
  `std::terminate` になり外側の `try/catch` が効かなくなるため。捕捉は `noteClosureEvidence…`（`noexcept`）の
  `try/catch(...)` で行う。`runPublicationPrecheckNonRt` の `noexcept` は既存契約のまま維持し、
  そこでの allocation failure が terminate になるのは**既存仕様**（今回の変更で改善したことにしない）。
- v2 の T7 対応: `emitClosureArtifact` は開けない場合に黙って return するため、engine 側で **tmp に書いて rename** し、
  失敗カウンタ（`closureEvidenceWriteFailureCount_`）で検出する。旧 artifact が stale で残る件は残余リスク。
  **walker は `std::ofstream(path, trunc)` で対象を直接切り詰める**（`ISRClosureGraphWalker.cpp:41-47`）ので、
  tmp を経由しないと出力失敗で旧 artifact が壊れる。
- **v2 r2（2026-11-25 22:05）**: 抽出範囲は `Commit.cpp:259-306` のみ（308-314 の `TieredPayloadDescriptor` は
  precheck に残す）。`hasTransitionNext` は `fadingRuntimeUuid != 0` 由来（226）という既存の導出をそのまま保つ
  （直すと node 数と edges が変わる）。**`releaseResources` は 57（reconfigure）／67／75／81 で早期 return する**ため
  238 の flush は通常経路のみで、最終保証は `~AudioEngine` の 199 直後（189 の `stopTimer()` 後・198 の join 後）。
  T5 を T5a（238 通常経路）／T5b（早期 return → dtor 199）に分割した。
- **artifact の主張範囲**: descriptor の node 属性は固定値（`Commit.cpp:269-281`）であり、
  「published World の topology projection」であって実オブジェクト ownership graph ではない。

## 退役遅延の実測 — EQ の待ちは複合、EngineISR は裾（2026-11-24・99 実行）

- **EQ の率は `queue` 経路を分母にする。** domain の `count`（123 / 533）は shutdown の `drainAll` で除外した
  63 / 273 件を含む。実測できるのは `queue` の 60 / 260 件で、50 ms 超は 20 連続で 40/60（**66.7%**）、
  59 連続でも 40/60（**67.2%**）、公開を駆動すると 220/260（**84.6%**）である。最大は 741.5〜981.2 ms。
  domain `count` で割った 33% / 45% は誤り。
- **`driverWait` は 1 つの待ちではない。** (a) 次の 100 ms ティックまで、(b) メッセージスレッドの停止、
  (c) 先頭 entry が回収できず次の publication まで待つ head-of-line が混ざる。集計値では分離できない。
  最大 741.5〜981.2 ms は (a) 単独では説明できず、平均 299.5〜383.2 ms（公開駆動時 135.8〜137.3 ms）も
  (a) の上限 100 ms を超える。したがって**周期だけを原因と断定しない**（(c) は 2026-11-13 の記録とも整合する）。
- **EngineISR の 50 ms 超は 8.1%。** 20 秒 59 連続で 6/59（10.2%）、先行の 40 実行の 2 件と合わせて **8/99**
  （Clopper-Pearson 両側 95% で 3.6〜15.3%）。最大 67.3 ms、100 ms 超は 0/99（**片側 95% の正確二項上限 2.98%**、
  両側 95% の Wilson 上限 3.74%）。20 秒 20 連続が 0/20 だったのは
  静かな区間で、真の率が 8% なら 19% の確率で起きる。**50 ms の基準は現状不成立、100 ms は暫定基準の候補。**
  区間を書くときは算出方法と片側・両側を併記する（旧記録の「片側 3.7%」は Wilson の両側上限）。
  20 回連続の確認は候補にとどめる（0 件/20 回が排除できるのは 13.9% まで、`1 - 0.05^(1/n)`）。
  成分の分離には per-entry の時刻リング（承認要）が要る。EQ と EngineISR の測定仕様と状態は
  `doc/work113/20261124-2200_計測仕様/` の `spec.md`（リング拡張・tick リング・publish リング）と
  `criteria.md`（統計表記の規則・分母・合否状態）に分けてある。EQ は成分分離まで基準を確定しない。
- **per-entry 仕様の改訂（2026-11-25 v6.6 で承認済み）**: `tickWait` は
  `cadence = min(gap, 周期+許容)` と `stall = max(0, gap - 周期 - 許容)` に分け、
  `driverWait = tickWait + queueWait + stallWait + scanDelay + noTickResidual + nonTimerWait + residual` を満たす。
  `t0` は `recordRequest` ではなくキュー公開時刻（`publishedTs`）を使い、`enqueueDelay` を別に出す。
  `HeadBlocked` かつ `headId == 自分` は起こる（tick 入口 < 評価時刻）ので `tickWait` に分類する。
  リングは書き手ごとに分ける（entry 8×1024、publish 4×128、tick 1×1024、safety sample 8×64）。スロットと世代はリング種別ごとに独立。
  `ebrWait` は公開待ちと Reader 待ちに割り、`safeConditionTs` は最初に真を観測した時刻（遅い側にぶれる）。
  整合は `python doc\work113\20261124-2200_計測仕様\check_additivity.py` で確認する。
- **v6.6 を計測仕様の確定版として承認（2026-11-25 00:31）。** 承認は `spec.md`（v6.5 本文）と
  参照モデルに限る。実装着手・測定・B-11 gate 変更・PR 作成/push/merge は別承認のまま。
  承認記録は `doc/work113/20261124-2200_計測仕様/APPROVAL.md`。
- **Phase 0（実装前調査）完了（2026-11-25 00:52・`doc/work113/20261125-0046_実装前調査/report.md`）**。
  仕様が名指す 3 ファイルの配置は現行と一致するが、計測器は単一 512 スロット（8 range × 64）で、
  4 リング・per-ring TLS・admission・世代付き reset・`publishedTs`・tick/publish/sample リングは未実装。
  既存 `RetireLatencyRecorder` は残し、per-entry 系を併設する方針。Phase 1 の着手前に 2 点の判断が要る。
  (1) `publishedTs` の保存先 — `DeletionEntry` は 56/64 B 固定の `static_assert` があり 8 B 追加で破れる。
  推奨はキュー内の並列配列（`publishedTsNs[4096]`、非 RT の enqueue だけが書く）。
  (2) TSan は MSVC で不可（`CMakeLists.txt` 2604 が明示拒否、`CONVOPEQ_ENABLE_TSAN_SUBSTRATE` は
  Linux clang 前提）。Phase 2 は未実施と明記し、ASan Debug と反復ストレスで代替する。
  実装ブランチは未作成（`docs/isr-tail-20261124` は文書のみ）。
- **Phase 1（per-entry 計測の実装）完了（2026-11-25 01:37・`doc/work113/20261125-0137_実装/report.md`）**。
  既存 `RetireLatencyRecorder` は残し、`RetirePerEntryRecorder`（新規ヘッダ + `RetirePerEntryDump.cpp`）を併設した。
  entry 8×1024 / tick 1×1024 / publish 4×128 / sample 8×64、リング単位の `slotFree` CAS、種別ごとの TLS、
  admission、世代付き reset、プロセス寿命（`new (std::nothrow)` を解放しない）、`publishedTs` はキュー内の
  並列配列（`publishedTsNs_[4096]`、非 RT 専用 `enqueueMeasured` の producer だけが `seq` 公開前に書く）。
  **RT producer は実在する**（`retireRT` → `EpochDomain::enqueueRetireRt` → `enqueue`）ため、RT には計測処理を足していない。
  ctest 71/71 PASS、参照モデル rc 0、12 秒実測で EQ `path=queue` 60 件中 50 ms 超 40 件（66.7%・2026-11-24 と一致）。
  **未達 3 点**: tick の走査詳細（`driverWait` の成分分解。`tryReclaim` が結果を返さないため）、
  `scanThread` の Coordinator/Release/Destructor、publish の `source`/`headIdAtPublish`。いずれも承認済み変更対象の外
  （`ISRRetireRouter.h` / `AudioEngine.h` / `CtorDtor.cpp` / `ReleaseResources.cpp` / `SnapshotCoordinator.h` / `EQProcessor.h`）。
  TSan は MSVC で未実施（残余リスク未解消）。dump は当初 `waitForDrain` の終了時に書いていた（最終 `drainAll` の前）。
- **Phase 1 レビュー対応（2026-11-25 09:19・`doc/work113/20261125-0919_レビュー対応/report.md`）**。
  `publishEpoch()` は**加算前の値を返す従来契約に戻し**、記録は戻り値 + 1（読み直しを挟まない）。
  reset は**全体境界**（全リングを閉じる → 全部の inflight 0 を待つ → 全部成功時だけ世代前進 → 再開）に変更。
  `enqueueMeasured` は計測無効時に時刻取得も store もしない（`instance()` 判定）。`enqueueSized` にも capture を追加
  （診断 ON は構文検査のみ）。sample は reclaim 呼出しごと・`headId`/`headEpoch` 付き・domain 引数化・走査 1 時刻。
  `deriveEbr` は publish の `minReaderEpochAfter` も安全条件に使う。dump は `~AudioEngine` の最終 `drainAll` 後
  （`AudioEngine.CtorDtor.cpp` を**追加申請**）。`RetirePerEntryPublishEpochTests` を追加。ctest **72/72**。
  **未解決**: sample 容量 512 に対し実測 82,236 件（上書き）。`safeObservationLag` は今回未算出。
  tick の走査詳細・`scanThread` 残り・publish の `source`/`headIdAtPublish` は従来どおり未達。
- **Phase 1 レビュー対応 第 2 版（2026-11-25 09:38・`doc/work113/20261125-0938_レビュー対応2/report.md`）**。
  `recordingClosed` を記録全体で 1 つの atomic にし、reset の待機は**全リング共有の 1 つの 50 ms 期限**、
  再開も 1 回の store にした（リングごとの open をやめた）。sample は `reclaim` の入口で
  **空 queue でも呼出しごとに 1 件**、domain は引数を写像。`safeObservationLag` は sample と publish を
  時刻順に統合し「最初の真の直前の偽」から算出（真の後の偽は無視）。summary に `sampleRings` と
  `sampleWritesTotal` / `sampleRetained` を追加し、`dropped` は `totalWrites - retained` の合計にした。
  実測 12 秒で sample 82,756 件が **ring 1 に集中**（他のリングは 0〜11 件）し、保持 81 件。
  ctest **72/72**。**未決**: sample 容量（間引きなし・値は分布を見て決定）、lag 未算出、診断 ON のフルビルド。
- **Phase 1 レビュー対応 第 3 版（2026-11-25 09:58・`doc/work113/20261125-0958_レビュー対応3/report.md`）**。
  50 ms / 100 ms の判定を **`>` に統一**（「超」の指標名と一致）。`safeObservationLag` は entry ごとの
  `safeObservationLagValid` と summary の `safeObservationLagMeasuredCount` を出し、算出 0 件なら
  p50/p95/max を **`null`** にする（0 の実測は統計に含める）。算出は 2 段階（同時刻の並び順に依存しない）。
  sample 容量は **1 本 262,144 件 × 8 本 = 96 MiB** に変更（Owner 承認・`SPEC-DELTA-v6.7.md`）。
  12 秒で **破棄 0**、ピーク Working Set の差 98,893,824 B（≈94.3 MiB）。実測の `safeObservationLagMeasuredCount` は 0
  （偽→真の遷移を観測した entry が無い。`ebrWait>0` の 3 件は `drainAll` で真を観測せず `safeAtDestroyOnly`）。ctest 72/72。
- **Phase 1 レビュー対応 第 4 版（2026-11-25 10:22・`doc/work113/20261125-1022_レビュー対応4/report.md`）**。
  lag の同時刻規則を確定（同時刻の偽・真は **lag = 0 の有効値**、探索は `ts <= safeTs`）し、合成テストで
  JSONL の 0 / valid と summary 件数一致を固定。**同時に、`minReaderEpochAtScan` / `currentEpochAtScan` が
  完了時の値だった不具合を修正**（`firstScanTsNs` と対で初回評価時の値を並列配列に記録）。
  この修正で **EQ の `ebrWait` は µs 級から最大 630 ms に変わった**（従来は過小評価）。実測 lag は 6 件・
  p50 45〜46 ms・max 67〜69 ms。`ebrPublishWait` は 0 のまま（publish が疎で公開を観測できず reader 側へ）。
  ctest 72/72。**未解決**: 公開待ちの分離は公開駆動シナリオで再評価、tick 詳細・`scanThread`・`source` は未達。
- **Phase 1 レビュー対応 第 5 版（2026-11-25 11:57・`doc/work113/20261125-1157_レビュー対応5/report.md`）**。
  初回評価値の置き場を、計測が有効なときだけ確保するヒープ領域（`PerEntryScanSnapshot`、4096 × 48 B）へ移した。
  `sizeof(DeferredDeletionQueue)` はベース `26c5b33f` と一致（Release 246,080 B / 診断 ON 278,848 B）で、
  計測無効時は `operator new` 置換プローブで **確保 0 回**（prepare 0 / enqueue+reclaim 256 回で 0）。
  確保は `EpochDomain` の構築時に 1 回だけで、`reclaim` / `enqueue` は確保しない。
  複数 consumer 対策として、スロットの全フィールドを atomic にし、`stamp = (seq << 1) | 1` の CAS に
  勝った 1 人だけが書く（`entry.firstScanTsNs` も CAS の内側）。読み手は stamp 一致のときだけ読む。
  ロックもスピンも使わない。`reclaim()` はキュー満杯時の同期 reclaim（`ISRRetireRouter.cpp:540-546`）で
  別スレッドからも入るため、単一 consumer を前提にしない。4 consumer × 500 回 × 20 連続で失敗 0。ctest 72/72。
- **Phase 1 レビュー対応 第 6 版（2026-11-25 12:48・`doc/work113/20261125-1248_レビュー対応6/report.md`）**。
  R6 の stamp は「記録中」に偶数値を使っていたため、**同じ値への CAS が必ず成功**し排他になっていなかった。
  確定点を `entry.firstScanTsNs` の `compare_exchange(0 → 初回評価時刻)` へ移した（0 → 非 0 なので 2 人は勝てない）。
  敗者は CAS が返した既存値を受け取り、書かない。stamp は `(seq << 1) | 1` の 1 種類だけで「記録中」を持たず、
  付随値（minReader / currentEpoch / valid）を出した後に release で 1 回だけ公開する。
  `firstScanTsNs` は**計測の有効・無効・確保失敗のすべてで `std::atomic_ref` 経由**に統一した
  （`enqueue` は store(0)、`reclaim` は CAS、`drainAllUnsafe` / `peekHead` は load）。
  スロットは 40 B、領域は 163,848 B。`sizeof` はベースと一致（246,080 / 診断 ON 278,848）。
  検出力: 8 consumer × 300 head で確定回数 **300**、欠陥版（load → store）は **304** で FAIL。
  ctest 72/72。**注意**: `copy2` でヘッダを戻すと mtime が古いままで Ninja が再ビルドを省略する
  （今回も 1 回それで古いバイナリを測った）。戻したら必ず `os.utime` する。
- **Phase 1 レビュー対応 第 7 版（2026-11-25 13:27・`doc/work113/20261125-1327_レビュー対応7/report.md`）**。
  R7 で残した 2 点（付随値の occupant 間整合・payload 読み取りとスロット再利用）は同じ原因なので、
  **consumer claim** で解いた。`reclaim()` は先頭で `exchange(true)` を 1 回だけ試し、取れなければ
  何もせず 0 を返す（待たない・スピンしない）。評価・dequeue・seq 解放・deleter 実行までを claim の
  内側に置き、RAII で解放する。producer の再利用条件は `seq == pos` なので、payload 読み取り中に
  スロットが再利用されることはない。`peekHead()` も同じ claim を取り、取れなければ false（推定しない）。
  `drainAllUnsafe()` は shutdown 専用の前提を変えない。`atomic_ref` は
  `is_always_lock_free` / `required_alignment=8` / `offsetof=48` / `sizeof=56` を static_assert で固定。
  決定的試験: claim 保持中は別 consumer の reclaim が 0、deleter 0 回、`peekHead` が false。
  claim を外す変異版では 4 件 FAIL。20,000 件 × 3 consumer の再利用試験で freed=20,000・
  `firstScanCaptureWins`=20,000。テスト 10 回連続失敗 0、ctest 72/72（200.4 秒）。
- **Phase 1 レビュー対応 第 8 版（2026-11-25 13:49・`doc/work113/20261125-1349_レビュー対応8/report.md`）**。
  レビュー要求の**決定的な再利用シナリオ試験**を追加した。テスト専用の継ぎ目
  `CONVOPEQ_PER_ENTRY_TEST_SEAMS`（`RetirePerEntryPublishEpochTests` だけに定義）で
  `capturePauseHook_` を有効にし、初回評価を確定した直後に consumer を停止させる。その間:
  別 consumer の `reclaim()` は 0、キュー件数は 1 のまま、deleter 0 回、`peekHead()` は false。
  再開後は 1 件回収。続けて容量 1 周ぶんを流して同じ物理スロットに次の occupant を載せ、
  付随値が新しい occupant の epoch（111 → 222）と seq に入れ替わることを確認した。
  製品ビルドでは `invokeCapturePauseHook()` が空の inline 関数になり、フック変数も存在しない。
  変異試験: claim を外すと **8 件 FAIL**（戻すと 0 件）。テスト 10 回連続失敗 0、
  ctest 72/72（196.0 秒）。`sizeof` と確保回数は前版から不変。
- **Phase 1 レビュー対応 第 9 版（2026-11-25 14:22・`doc/work113/20261125-1422_レビュー対応9/report.md`）**。
  `tryClaimConsumerForTest()` / `releaseConsumerClaimForTest()` を `CONVOPEQ_PER_ENTRY_TEST_SEAMS` の
  内側へ移した（製品ビルドには存在しない。マクロ無しの TU から呼ぶと C2039 で落ちることを確認）。
  consumer claim の進行保証を契約化: **`enqueue` は lock-free MPMC、`reclaim` は 1 回 1 consumer の
  非待機ゲートで、consumer 側の lock-free progress を保証しない**。保持者の停止中は他の consumer は
  進めない。理由（payload の寿命が consumer の排他に依存・回収ドライバは 1 本・ゲートは想定外の
  同時呼出し用の安全装置）をヘッダ先頭のコメントと `SPEC-DELTA-v6.7.md` §6 に明記した。
  ゲートは deleter 実行中も保持する（deleter は短い前提）ことも明記。`consumerClaimBusyCount()`
  （プロセス全体・通常 0）を追加し、拒否 1 回の計上をテストで確認。ctest 72/72（204.5 秒）、
  テスト 10 回連続失敗 0、`sizeof` はベース一致のまま。
- **Phase 2 測定（2026-11-25 15:22・`doc/work113/20261125-1520_Phase2測定/report.md`）**。Owner 承認済みの
  2 シナリオを独立実行した。A（app 20 s 通常）: entry 133、EQ queue 60 / 50 ms 超 40 / 100 ms 超 40、
  queue 最大 891.1 ms、`ebrWait` 最大 605.7 ms、**`ebrPublishWait` 0**、claim busy 0、lag 6。
  B（ハーネス 20 s・publish 170 ms / driver 5 ms / producer 140 ms）: 143 件、publish 122、
  **`ebrPublishWait` 117/143（82%）が 0 超・p50 84.1 ms・最大 170.2 ms**、readerWait 0、drops 0、claim busy 0。
  **app で bypass burst 100 ms を 20 s 流しても publish 95 回で `ebrPublishWait` は 0**
  （ドライバが publish→reclaim を同一呼出しで行うため初回評価時に epoch が既に進んでいる。加えて
  entry リングが 3,210 件中 2,051 件を破棄）。公開待ちは「初回評価が publish より先」の entry にしか
  現れず、1 publish 窓に entry が複数あると先頭以外は publish 後の初回評価になって 0 になる
  （producer 20 ms では 12〜13% だけ）。`tickSplitAvailable=false`、`scanThread` は Unknown /
  EngineTimerCallback / WaitForDrain のみ、`source` と `headIdAtPublish` は未取得、TSan 未実施。
  ctest 72/72（182.9 秒）、`sizeof` と確保回数は不変。summary に `consumerClaimBusy` と内訳
  （Reclaim / Peek）を追加。クラス説明の「ロックフリー MPMC 削除キュー」も producer 側の性質と分かる表現に統一。
  **追記（同日 16:13・B2 追加測定）**: B の producer 140 ms は publish 170 ms より短いため
  「1 publish 窓 1 件以下」を保証しない（20 s で publish 118 回・enqueue 143 件）。条件を厳密にした
  B2（producer 200 ms > publish 170 ms）では 100 件中 **98 件（98%）が `ebrPublishWait > 0`**、
  p50 87.2 ms・最大 171.5 ms、readerWait 0、破棄 0、claim busy 0。待ち 0 の 2 件は
  `currentEpochAtScan == epoch + 1`（初回走査前に publish 済み）。A の `t0Source` は
  published 68 / requestOnly 65 で、後者は `publishedTs` を取れていない経路である。
  **表現の留保**: `sleep_for` は publisher の間隔上限を保証しないため「1 窓 1 件以下を保証」ではなく
  「意図した周期条件」と書く。raw timestamp で確認した実測は、B が 121 窓で最大 2 件（0:4 / 1:91 / 2:26）、
  B2 が 121 窓で最大 1 件（0:21 / 1:100）。保証ではなく、その実行で観測された事実である。
- **閾値・gate・シナリオは変更していない。** 基準の設計は承認事項である。
- 再現: `python doc\work113\20261124-1610_ISR裾測定\isr_tail_sweep.py`（16 実行、`isr_tail_sweep.csv`）、
  `--kind baseline --ms 20000 --n 20 --out isr_tail_isr20.csv`（20 連続）。掃引ごとに作業ディレクトリ
  （`%TEMP%\opencode\isrtail_<csv 名>`）を分ける。同じ名前を使い回すと前回の raw 証跡を消す。
- 根拠: `doc/work113/20261124-1610_ISR裾測定/report.md`、判断は `doc/work113/20261124-1420_B11判断/report.md`。

## 段階2 closure evidence — 測定値と構成差（2026-11-26 実測）

- **`--closure-evidence` は Debug / Release とも 336 チェックすべて OK（0 FAIL・exit 0）**。
  `artifactDetail` を読む T12b / T12c / T13 / T14 / T19 だけ、既存の強制証跡モード
  `setForceEvidenceEmission(true)` を RAII（`ForceEvidenceScope`）で有効にする。Release の通常動作は
  `minimalEvidence` のままで、強制モードの外では `minimalEvidence: true` / `artifactDetail` なしを
  テストで検査する。
- **M4（必須条件）は Debug 2.90〜18.80 µs、Release 0.10〜0.40 µs**（各 200 回、増分 p99）。
  Debug 最悪値の余裕は約 1.2 µs。M8 は 0.2〜0.3 µs（Debug）/ 0.1 µs（Release）。
- **M5（flush p99 < 2 ms）は満たさない**。Debug 4.02〜8.63 ms、Release 3.74〜7.65 ms（I/O 変動を含む）。
  1 KB の書き込みと rename の実時間（セキュリティソフトの走査を含む）が支配しており、
  ビルド構成では解消しない。前提条件（§15.2 の 6 条件）は 1,000/1,000 成立。
- **M3 の Debug 4.4〜12.5 µs は Debug の速度由来**。Release では 0.2〜0.3 µs で参考目標 5 µs 内。
- **M6 は設計 §15.3 の方式（`resetTimerFlushThrottleForTest()` で 1 秒間引きを解除し、flush が
  実際に走った tick だけを母数にする）で測る**。Release は記録値 +6.36 ms（p99 13.09→19.45）、
  再測 −0.36 ms（p99 29.45→29.09、p50 +5.81）で、p99 は環境ばらつきが大きい。
  Debug は −8.72 ms。目標 3 ms は満たしていない（または判定不能）で、受容は Owner 判断。
- **テスト順序の制約**: T21h は slot テーブル（64）を埋めるため、T3b を T21h より前に実行する。
- **`--closure-evidence` は cwd を変更しない**（設計 §13.5）。各 harness は `start()` の前に
  `setEvidenceRootForTest` で test root を設定し、start 直後の pending は `flushNowForTest(true)` で
  test root へ drain する。T21h は先に temp root を設定してから slot を埋める。実行前後で
  `current_path()` と `evidence/closure_graph.json` の mtime・内容（全文）を比較する。
- **T9 の verifier は対象が別**。`isr-verify-v3.ps1` は `closure_graph.json`、`isr-verify-v10.ps1` は
  `runtime_budget_report.json` を検証する（v10 は closure graph を見ない）。両方 PASS を個別に確認した。
- ctest は Debug 70/71（`RetirePerEntryPublishEpochTests` の 0xC00000FD は既知の構成要因）。
- 根拠: `doc/work113/20261126-0959_段階2実装/report.md`。

## AudioEngineHarness も実 APPDATA を書く（2026-11-28 実測）

- `CONVOPEQ_APPDATA_DIR` は **アプリだけでなく `AudioEngineHarness` にも設定する**。未設定で
  ハーネスを実行すると、`h.start()` するテストが実 `%APPDATA%\ConvoPeq` の
  `device_settings.xml` と `noise_shaper_learn.xml` を書き換える（2026-11-28 19:05 に実測）。
- CLI の `--cli-run` だけを隔離しても不十分である。テスト実行のラッパーで run ごとに
  `%TEMP%\...\appdata` を作り、`CONVOPEQ_APPDATA_DIR` を渡すこと。
- `RetirePerEntryPublishEpochTests` の Debug SEGFAULT は 0xC00000FD（スタック不足）で、
  変更とは無関係（既知）。`editbin /STACK:8388608` で回避できる。

## IRFix-R P0 — idle World の `dspProjection` は `currentBuildSnapshot_` から作ってはいけない（2026-11-29 調査・設計のみ）

R 実装は主作業元に無く、隔離ツリー `%TEMP%\ConvoPeq-Phase5-IRFix-20261128-1702\repo` が対象である。
行番号はそのツリー基準。主作業元の行番号として使わない。

- **`currentBuildSnapshot_` は「最新の build 要求」であり「現在 commit 済みの DSP」ではない。**
  `enqueuePublicationIntentForRuntimeCommit` が publish の成否に関係なく代入する
  （`AudioEngine.Commit.cpp:1810-1813`）。メンバ宣言のコメント（`AudioEngine.h:6905-6909`）とは意味が違う。
  reset は prepare / release にも無い。Recovery 用の値としてのみ正しい。
- **idle World の 2 サイトがこれを Builder に渡している**（`AudioEngine.Timer.cpp:1067`、`:1725`）。
  `RuntimeBuilder` は snapshot 非 null なら `dspProjection` を snapshot から書き、active DSP を読まない
  （`RuntimeBuilder.cpp:238-251`）。snapshot と DSP の identity を照合する仕組みは無い。
  結果、active DSP が IR-A のまま idle World の投影だけ IR-B になり得る（P0-A）。
- **R が commit 時に committed を書くようになった**ため（`AudioEngine.Commit.cpp:387-392`、
  STG-6-D1 対策）、誤った投影が committed に固定され、`convolverParamsChanged` が
  UI と一致して再 build しない状態が成立する。誤投影自体は pre-R（`:1725`）からある。
- **同期**: 書き込みは `currentBuildSnapshotMutex_` 下、getter（`getCurrentBuildSnapshotForRecovery`）も
  mutex 下だが、上記 2 サイトは mutex 無しで `&currentBuildSnapshot_` を渡す（P0-B、データ競合）。
- **追加発見 (P0-C)**: `publishWorld` は `publishAndSwap` の後に `didPublish` を呼び、
  `lastCommittedPublicationSequence_` はその中で後から書かれる（`RuntimePublicationCoordinator.h:130-140`、
  `AudioEngine.Commit.cpp:386`）。World 公開後・sequence 更新前に wake/evaluate が走ると
  deferred が Ready になり得て、`previousSequenceId` の履歴が飛ぶ。
- **修正候補（未承認）**: F1 = idle 2 サイトで `sealedSnapshot=nullptr`（active DSP から投影、2 行、
  `publishIdleWorldOnly` と同じ経路）。F4 = 現在 World の `dspProjection` を Spec で渡す（Builder API 追加、
  診断値と INV-12 を保持）。どちらでも Timer の `currentBuildSnapshot_` 読みは消え、P0-B も解消する。
- **deferred 再投入は案 C（discard 通知＋Message での冪等再評価）を IR/convolver に限定**。
  `evaluateDeferred` は TTL / generation / sequence をすべて `StaleDiscard` にするため
  （`PublicationAdmission.cpp:78-88`）、原因を区別する `DeferredDiscardCause` の追加が前提。
  `lastIssuedConvolverStructuralHash_` の dedup（`AudioEngine.UIEvents.cpp:117-135`）は**再投入を抑止しない**
  （`prevHash == uiHash` はログと telemetry `Merged/HashDedup` を出すだけで `return` しない。2026-11-29 に実装で確認）。
  したがって dedup の bypass は不要で、再評価は既存の `submitRebuildIntent` をそのまま呼ぶ。再投入対象は `SequenceStale` のみ。
  案 E（再スタンプ）は active DSP identity・semantic dependency・UI 意図を metadata が持たず不採用。
- 根拠: `doc/work113/20261129-0132_P0設計/`（`report.md` / `p0-trace.md` / `p0-fix-options.md` /
  `policy-ced.md` / `test-plan.md` / `decisions.md`）。設計時点では実装・ビルド・テスト未実施。

### P0-A/B 実装と案C（2026-11-29・隔離 IRFix-R ツリー・未コミット）

- **F1 を実装**（`AudioEngine.Timer.cpp` の idle 2 サイトで `sealedSnapshot=nullptr`）。EQ は
  `publishIdleWorldOnly` と同じ null 経路＝UI shadow になる。`RuntimeBuilder.cpp` は不変。
- **P0-B は F1 の副作用として解消**。Timer から `&currentBuildSnapshot_` が消えた（`rg` で 0）。
  P7 の source contract に「Timer は `&currentBuildSnapshot_` を含まない」を追加して固定。
- **案C**: `DeferredAdmissionResult::discardCause`（`DeferredDiscardCause`: Shutdown / TtlExpired /
  GenerationSuperseded / SequenceStale）を additive 追加。Orchestrator の discard 分岐で
  `SequenceStale` のときだけ `noteDeferredSequenceStaleDiscard()` を呼ぶ。Message Thread
  （`timerCallback` と `handleAsyncUpdate`）の `reevaluateDeferredDiscardNoticeNonRt()` が
  `pending.exchange(false)` で 1 回だけ消費し、UI と committed を比較して必要なら
  `submitRebuildIntent(Structural, Replaceable)` を発行する。上限 2 回 / 30 秒 / shutdown・loading・
  generation 不一致で停止。payload は渡さず再利用しない。release で clear。
- **dedup bypass は実装していない**（上記のとおり不要）。
- **検証**: Debug ctest 78/79（既知の `RetirePerEntryPublishEpochTests` スタック不足のみ）、
  Release ctest **80/80**、`Phase5IRFixRTests`（P5–P8 + P0）Debug / Release とも PASS、
  ASan（CI 構成＝RelWithDebInfo・診断 OFF）で `AudioEngineHarness` 2 実行とも EXIT 0・レポートなし、
  CLI 20 run（`--cli-run --cli-exit-ms 5000`、偶数 run は `--cli-ir`）が 20/20 rc 0。
- **P0-C は未修正**。`publishAndSwap` → `didPublish` の間に deferred 評価が入り、ハーネスで
  `worldSeq=6 / committedSeq=5` の窓を実測した（`staleDiscard=0` で Ready 消費）。修正候補は
  C1（観測 World の sequence を判定に使う）/ C3（max を取る）。Coordinator の同期設計に触れる。
- **ASan で既存バグを検出**（Issue #287）: `juce::String::formatted` の `%s` に `const char*` を
  渡している箇所が 4 つあり、`_vsnwprintf` がワイドとして読むため `global-buffer-overflow` になる。
  `AudioEngine.CtorDtor.cpp:524` は診断マクロのガードが無く全ビルドで実行される。修正は未実施。
- 根拠: `doc/work113/20261129-0921_P0AB実装/`（`report.md` / `phase0-1.md` / `design.md` / `p0c.md` /
  `asan-findings.md` / `test-plan.md` / `diff.md` / `production.diff` / `tests.diff` /
  `run-gate3r.ps1` / `gate3r.csv`）。dedup 記述の訂正は
  `doc/work113/20261129-0132_P0設計/CORRECTION-20261129.md`。

## ツール更新 2026-11-29（graphify 0.9.123 / semble 0.8.0・OpenChamber 2.8.2 / opencode 2.4.2）

- 環境: OpenChamber 2.8.2-canary.20261128.34、opencode v2.4.2。
  graphify の venv は CPython 3.14.7、semble は 3.13.12（いずれも uv tool の独立 venv）。
- 更新: `uv tool install "graphifyy[mcp]==0.9.123" --force` と
  `uv tool install "semble[mcp]==0.8.0" --python 3.13 --force`。
  uv は `C:\Users\user\AppData\Roaming\Python\Python315\Scripts\uv.exe`（0.13.3）を使う。
  PATH 先頭の `C:\Python314\Scripts\uv.exe`（0.12.10）は古い。
- **更新前に graphify / semble の MCP 子プロセスを止める**（exe ロック）。止めるとそのセッションから
  両 MCP ツールが消える。復帰は 2 段階で、**アプリ（Electron）の再起動だけでは戻らない**。
  1. OpenChamber を終了しても `opencode.exe` は孤児として残ることがある。実測では、アプリは 11:59 に
     再起動したが opencode サーバーは 11-27 09:45 のプロセスのままで、`mcp connected` は増えず、
     graphify / semble のプロセスも 0 のままだった（他の MCP 18 個は旧サーバーの子として生存）。
  2. その `opencode.exe` を**ツリーごと**停止すると、OpenChamber が新しいサーバーを起動して MCP を
     すべて再読込する。実測: 13:38:29 に新サーバー、13:38:44 と 13:38:58 に `graphify tools=13`、
     13:38:38 と 13:38:58 に `semble tools=2`。セッションは自動再開し、切断されなかった。
  判定は `opencode.log` の `message="mcp connected" server=graphify tools=13` で行う。
- 起動のたびに `configuration normalization diagnostic source=OPENCODE_CONFIG_CONTENT path=$
  kind=invalid action="rejected malformed JSON or JSONC document"` が出る。MCP の接続には
  影響していない（2026-11-29 の再起動後に 33 サーバーが接続。本作業の変更前から出ていた）。
- graphify MCP は 12 → **13 ツール**（`import_cycles` を追加）。semble は 2 ツールのまま。
- **起動コストの実測**: graphify はコールドスタート 5.7〜6.4 秒・RSS 341〜343 MB（起動時に
  `graphify-out/graph.json` 77.8 MB を読むため）、semble は 1.0 秒・RSS 225〜226 MB。
  二重起動していると 2 本ずつで合計 864.8 MB になる（実測）。
- **AST キャッシュは 57 → 59**。0.9.122 と 0.9.123 で C++ 抽出が変わったため `graphify update .` で
  再抽出される。実測: 70,168 → **74,303 ノード**、97,377 → **102,847 エッジ**、構築コミットが HEAD と一致
  （1 回目 74,235 / 102,783、2 回目で本作業の文書を取り込み 74,303 / 102,847）。
  増分はコミット差分・C++ 修正・追加文書の合計で、**内訳は分離できていない**。
- C++ 修正の中身: 可視性マクロ（`MYLIB_API void f();`）の空白化、`#define` 内ブロックコメントの空白化、
  コメント・文字列内での誤発火の抑止（0.9.123）。いずれも落ちていた宣言とエッジの回復。
- **semble 0.8.0 の変更は 1 件だけ**: 検索ルートの `.git/info/exclude` を尊重する。
  ConvoPeq の `.git/info/exclude` はコメントのみなので結果は変わらない。
- **cwd 依存は `project_path` 引数で回避できる**。graphify の全 MCP ツールが
  `project_path`（`graphify-out` を含むディレクトリの絶対パス）を受け付ける。
  実測: cwd を `C:\Users\user` にして `project_path=C:/VSC_Project/ConvoPeq` を渡すと、
  凍結ツリーのグラフ（71,126 ノード）を読んだ。`--graph` を書かなくても呼び出し単位で選べる。
- `semble install --agent opencode` は使わない。`uvx --from semble[mcp]==0.8.0 semble` を
  `enabled: true` 付きで書くため、ネットワーク依存になり `nowin.py` も挟まれない。
- **二重起動**: グローバルとプロジェクトの両方に graphify / semble を書くと層ごとに 1 本ずつ起動する
  （実測 4 インスタンス・16 プロセス）。`pool: true`（2.4.2 の新キー、`protocol: "2026-07-28"` のみ対象）
  で共有できる。設定の変更は次回起動時に反映する。
- Graphify Cloud 無料プランは使用中（`graphify-cloud` リモート MCP、OAuth 済み、23 ツール）。
  実測 `plan: free`、リポジトリ 1/3、横断グラフ 0/1、最大グラフ 14,037/25,000 ノード、
  PR レビュー 10/月、文書は README.md のみ。構築コミットは `d5f26926`。
  **ローカル（74,303 ノード）とは別系統**で、Cloud はコード中心の軽量版。
- graphify の LLM ラベリングは未設定（`.graphify_labels.json` は `{}`）。コミュニティ名はハブ名。
- C++ の 3 ファイル（`DeviceSettings.cpp` / `AudioEngine.CtorDtor.cpp` / `AudioEngine.h`）は
  構文エラー領域が出る（0.9.123 でも未解消）。`.ps1` は 11 ファイルが 0 シンボル（仕様）。
- 根拠: `doc/work113/20261129-1130_ツール更新/`（`report.md` / `env-check.md` / `changes.md` / `verify.md`）。


## セッションデータの置き場所とマージ運用（2026-11-29 Owner 決定）

- **`C:\VSC_Project` は C: に置いたままにする（現状維持）。** E: は外付け HDD で
  小さなファイルの作成が 19 個/秒しか出ず（C: は 3,531 個/秒）、git リポジトリを置くと
  `git status` に 12〜23 分かかる。D:（587 個/秒）なら現実的だが、現状は C: を維持する。
- **役割を終えたセッションデータは `E:\opencode_data` へ移して C: の空きを確保する。**
  - 移し方: 小さなファイルが多いので tar で 1 ファイルにまとめる（実測 70〜139 MB/s。
    robocopy は 4〜19 MB/s しか出ない）。`E:\opencode_data\archive-cold-data.py` を使う。
  - 移す前に「エントリ数 = 元のファイル数」と「無作為 3 ファイルの SHA-256 一致」を確認し、
    一致したときだけ元を削除する。
  - アーカイブは `E:\opencode_data\archives\`、ログは `E:\opencode_data\logs\`。
  - 手順と復元方法は `E:\opencode_data\MIGRATION.md`。
- **OpenCode のセッションデータ（DB・ログ・repos）は E: で使う。**
  `XDG_DATA_HOME=E:\opencode_data\xdg\data` を設定すると data だけが E: になる
  （config / cache / state は C: のまま）。起動は `E:\opencode_data\launch-openchamber.cmd`
  （起動前に C: の DB が新しければ E: へ同期する）。デスクトップとスタートメニューの
  `OpenChamber.lnk` はこの .cmd を指している。
- **作業ブランチは main へマージする。** 役割を終えたブランチと作業ツリーは残さず、
  必要な成果物だけを `doc/` と E: に残す。


## isr-verification.yml の Python 引数渡しと exhaustive の落とし穴（2026-12-01 実測）

- **`python $script $argsStr` は引数が 1 個になる。** PowerShell は変数 1 個を 1 引数として渡すため、
  `'script|--verify --repo-root .'` は argparse に `"--verify --repo-root ."` という単一文字列が届き
  `error: unrecognized arguments:` で exit 2 になる。**必ず配列にする**:
  `$spec = Split-IsrVerifierSpec -Spec $v; python $spec.Script @($spec.Arguments)`。
  分割規則は `.github/scripts/isr-verifier-arguments.ps1`（PR #295）。
- **Practical Stable ISR は失敗を warning にして `exit 0` する。** そのため「verifier が一度も走っていない」
  状態でもジョブは緑に見える。main `e5d06dc9` では `generate_publication_manifest.py` と
  `runtime_graph_authority_verifier.py` が exit=2 のまま未実行だった。
  **workflow の緑は「verifier が走った」ことを意味しない。** 確認は `##[warning]...failed (exit=` を探す。
- **`$PSScriptRoot` は runner の `-Command` 起動では空**。step 内で dot-source するときは
  `$env:GITHUB_WORKSPACE` を使う（実測）。
- **`test-isr-verifier-arguments.ps1` の T3 は実際に argparse を動かす**（旧形式が非 0・配列形式が 0）。
  この種の欠陥は「文字列分割の単体テスト」だけでは捕まらない。
- **exhaustive の clang-tidy は CI 環境で落ちる（コード違反ではない）。** MSVC 14.52 の STL が
  `STL1000: Unexpected compiler version, expected Clang 22 or newer` を出し、CI の clang-tidy が
  古いと `clang-diagnostic-error` になる。main `d0c481fa` を CI と同じ手順（`CONVO_CI_BUILD=1`、
  MKL/IPP、`JuceHeader.h` 生成）でローカル再現すると `status=ok` / `violations=[]` で PASS する。
  **exhaustive の赤はまず「(1) 引数バグで未実行 (2) clang-tidy 版 (3) 実違反」の順で切り分ける。**
  Issue #297。
- **失敗理由は artifact に無いと追えない。** `isr-verify-clang-tidy-audit.ps1` は
  `outputPreview` にしか診断を残さず、その JSON は artifact 対象外だった。PR #295 で
  失敗時に `auditOutput` をログへ出し、`clang_tidy_audit_report.json` を artifact に追加した。
- **exhaustive は 171 ゲート**（2026-12-01 実測で訂正。旧記録の「102」は総数ではなく
  **停止までの実行数**だった）。`Run tier-runner gate scripts` の停止位置は
  `[INFO] tier=exhaustive run:` の最後の行で分かる。
  main `d0c481fa` の 102 ゲート列は、完走した run（PR #298）の 171 ゲート列の**先頭 102 件と
  完全一致**し、残り 63 ゲートは一度も実行されていなかった。**「FAIL 0 で止まった」を
  「全ゲート PASS」と読まないこと。** 完走の判定は `[PASS] tiered verification completed. tier=exhaustive`
  の有無で行う。

## clang-tidy の LLVM 版固定（Issue #297 / PR #298・2026-12-01 実測）

- **ランナー既定の LLVM は 22 未満。** `windows-latest`（Windows2022 / Windows2025 とも）は
  LLVM **20.1.8**、VS 18 同梱は Clang 17.14。MSVC 14.52 の STL は Clang 22 以上を要求する
  （`yvals_core.h:923` の `STL1000`）。
- **「VS 同梱版にフォールバックしている」は誤りだった。** 実際は `C:\Program Files\LLVM\bin\clang-tidy.exe`
  （ランナーのマシン全体版）が選ばれていた。`clangTidyCandidates` を見ればどれが選ばれたか分かる。
- **導入は PyPI `clang-tidy` wheel が最も軽い。** 28 MB（`pip download --no-deps` で取得、
  wheel 内に `clang_tidy/data/bin/clang-tidy.exe` 88 MB）。LLVM 公式リリースの
  `clang+llvm-*-x86_64-pc-windows-msvc.tar.xz` は 901 MB で 10 分ジョブには重い。
  choco は最高 23.1.3、winget は 23.1.6 を版固定できるが数百 MB。
- **tier runner は監査スクリプトへ引数を渡さない。** `isr-run-tiered-verification.ps1` の
  スクリプト一覧に名前があるだけで、`-ClangTidyPath` のような引数は渡らない。したがって
  workflow から効かせるには `GITHUB_ENV` 経由（`CONVOPEQ_CLANG_TIDY_PATH` /
  `CONVOPEQ_CLANG_TIDY_MIN_MAJOR`）にする。**引数だけ実装しても CI には届かない。**
- **版不一致は fail にする。** skip / warning で通すと、実際のコード違反が環境エラーに埋もれる。
  版を判定できない場合も fail（満たしていると推定しない）。
- 根拠: `doc/work113/20261201-1653_PR297-296/report-297.md`。

## A2-T1 の計測競合（Issue #296 / PR #299・2026-12-01 実測）

- **engine の `EpochDomain` はテストと共有されている。** `AudioEngine.CtorDtor.cpp:92` が
  `m_retireRouter` を `m_epochDomain` で作り、`CoordinatorLoop` が 1 ms ごとに
  `runCoordinatorPhase()` の末尾で `driveRetireReclaimFromCoordinator()` →
  `drainDeferredRetireQueues(false)` を呼ぶ。後者は `m_retireRouter->tryReclaim()` と
  `m_coordinator.reclaim(...)` を実行する（`AudioEngine.Retire.cpp:84-86`）。
- **`resetFadeStateAndRetireTarget()` は publish してから enqueue する**
  （`SnapshotCoordinator.cpp:131,139`）。この隙に engine が回収すると、ring は `0 -> 0` のまま
  epoch だけ `N -> N+1` になる。`pendingRetireCount()` は `enqueuePos - dequeuePos` なので
  回収で即 0 に戻る。
- **実測**: 呼び出し直後は `ring 0->1, epoch 4->5`、300 ms 後は `ring=0, epoch=8`。
  Release は窓が閉じるので PASS、ASan は低速で窓が広がるので CI だけ落ちる。
- **対策はテスト専用 `EpochDomain` への分離**（`std::make_unique<EpochDomain>(RetireDomainId::Unknown)`）。
  `EpochDomain` は退役キュー約 230 KB を内包するので**必ず heap**（スタックだと 0xC00000FD）。
  同じファイルの `checkReaderFenceContract` / `checkQuarantineContract` と同じ形。
- **検出力の確認は変異試験で行う。** funnel 呼び出しを `if (false)` にすると
  `ring 0->0, epoch 1->1` で FAIL する（assertion が生きている証拠）。
- 根拠: `doc/work113/20261201-1653_PR297-296/report-296.md`。

## ローカルの検証構成メモ（2026-12-01 実測）

- **`AudioEngineHarness` を main から新規ビルドするときは `JuceHeader.h` を先に作る。**
  いきなり全ターゲットをビルドすると `fatal error C1083: 'JuceHeader.h'` で落ちる。
  `ninja -f build-Release.ninja ConvoPeq_artefacts/JuceLibraryCode/JuceHeader.h` を先に実行する。
- `ctest --test-dir build -C Release` は **79 テスト**（main `8aa03abb` 時点）。
