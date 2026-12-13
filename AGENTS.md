# ConvoPeq — 共通作業指示

この文書は **すべての Harness が読む唯一の指示書**である。OpenChamber / opencode /
CommandCode / Antigravity / Hermes Agent のいずれでも同じ内容が適用される。

- **Harness ごとに違う内容**（設定・MCP 構成・落とし穴）は、各 Harness が自分だけ読む
  グローバル設定ファイルにある。ここには書かない。
  - opencode / OpenChamber: `~/.config/opencode/AGENTS.md`
  - CommandCode: `~/.commandcode/AGENTS.md`
  - Antigravity: `~/.gemini/GEMINI.md`
  - Hermes Agent: `%LOCALAPPDATA%\hermes\SOUL.md`
- **プロジェクトの技術知見**（実測記録・設計判断）は `doc/notes/` にある。
  必要になったときに検索して読む。常時読み込みの対象ではない。
  例: `rg -n "Octave|clang-tidy" doc/notes/`
- 常時読み込みされるのはこのファイルだけ。**ここを大きくしない**（§8）。

## 1. 最優先の制約

- `JUCE/` と `r8brain-free-src/` の中のファイルは編集しない。
- 既存ツリーに対して破壊的操作をしない（`git reset` / `clean` / 強制 `checkout` / `stash`）。
  隔離が必要なら worktree か別クローンを作る。
- 実 `%APPDATA%\ConvoPeq` を検証で汚さない。`CONVOPEQ_APPDATA_DIR` で隔離する。
- テスト未実行を PASS と書かない。一度の成功を反復耐性の証明にしない。

## 2. 作業の進め方

- 回答は日本語で書く。技術用語は英語のままでよい。
- 特段の指示がなければ `C:\VSC_Project\ConvoPeq` で作業する。
  セッションに明示された作業ディレクトリがあればそちらを優先する。
- 作業セッション名は特段の指示がなければ `main-develop` とする。
- スタックしたら停止し、実施方法を見直してから再開する。
- 予期しない問題や判断が必要な点が出たら停止して報告する。それ以外は完了まで止めない。
- 作業指示は最後まで中断しない。
- 技術情報が足りなければ、十分な情報が集まるまで文献検索する。
  音響工学の参考: <https://asj-fresh.acoustics.jp/useful-links> /
  <https://acoustics.jp/journal/> / <https://acoustics.jp/link/institutes/>

## 3. Issue と Pull Request

- 新しいバグを見つけたら、**まず GitHub ConvoPeq の Issues に同じ内容がないか確認**し、
  なければ新規 Issue として投稿する。
- Issue に投稿されたバグは、内容を調査し修正設計を行い、作業完了後に Pull Request を出す。
- PR がメインブランチにマージされたら、該当 Issue を Close する。
- PR を出している間、変更のたびに CodeRabbit のレビューが追記される。
  適宜確認し、修正が必要ならソースを直す。

## 4. 報告

- 報告書は、禁止指示がない限り `doc/` に「作業日時 + 作業名称（10 文字以内）」の
  フォルダを作り、Markdown で保存する。
- 報告前に次を再確認する。
  - Owner の指示事項に適合しているか
  - 文章中の矛盾（個数の不一致、「ある」と「無い」の同居など）がないか
  - 指示に対する報告漏れがないか
  - 論理矛盾がないか
- 日本語文章は skill `natural-japanese` で作る。
- 偽漢字（日本語でない漢字）の検出に `find-nise-kanji` を使う。

## 5. 成果物と文書

- `doc/Practical Stable ISR Bridge Runtime.md` の構造を順守する。
- 最新の `ConvoPeq.md` を生成したら、**1 ファイル 2 MB 以下に分割した版も生成する**
  （`split/ConvoPeq_partNN.md`、再結合で元と一致すること）。
- 作業で作成した成果物（分割した `ConvoPeq.md` を含む）は Dropbox にもコピーする。
- ドキュメントの新規作成・編集・削除だけを行った場合は、
  GitHub Actions CI の完了を待たずに次の作業へ進む。

## 6. テストと検証

- C++ のテストは `ctest --test-dir build -C Release`。実行前に `JuceHeader.h` を生成する
  （`ninja -f build-Release.ninja ConvoPeq_artefacts/JuceLibraryCode/JuceHeader.h`）。
- CLI 実測は `--cli-run --cli-exit-ms <ms>`。ログは `--cli-log-file <path>` を渡さないと
  ファイルに残らない（stdout には出ない）。
- 測定条件は実測前に固定し、測定後に条件を変えない。
- 閾値・判定条件を測定に合わせて動かさない。満たさないなら満たさないと書く。

## 7. スキルとツール

- 作業に役立つ skill は Owner の判断を待たずに有効化して使う。
- 必要な skill がなければ適宜インストールして使う。
- トークン削減の具体的な手段は各 Harness のグローバル設定にある。
  このリポジトリには持ち込まない（全プロジェクトへ漏れるため）。

## 8. このファイルの育て方（重要）

常時読み込みされる文書は小さいほどよい。次の表に従って置き場所を選ぶ。

| 内容 | 置き場所 | 読み込み |
|---|---|---|
| 全 Harness 共通の指示 | `AGENTS.md`（このファイル） | 常時 |
| Harness 固有の設定・落とし穴 | 各 Harness のグローバル設定（上記 4 か所） | その Harness だけ常時 |
| 実測記録・設計判断・過去の調査 | `doc/notes/` または `doc/work*/` | 必要時 |
| 繰り返し使う手順 | skill（`~/.config/opencode/skills/` など） | 呼出し時のみ |

- **過去の作業ログをこのファイルに足さない。** 実測結果は `doc/` に書き、
  ここには必要なら「どこに何があるか」を 1 行だけ足す。
- 同じ内容を 2 か所に書かない。片方はリンクにする。
- 日付入りの「〜を更新した」記録をここに書かない。現在の状態だけを書く。
- 追記したくなったら、まず「これは全 Harness に常時必要か」を自問する。
  答えが No なら Harness 固有のグローバル設定か `doc/notes/` へ。

### サイズ上限（実測・2026-12-01）

Harness によっては大きい指示ファイルを**黙って切り捨てる**。超えた分はモデルに
届かないので、書いても意味がない。実測した上限は Antigravity が 24,000 バイト、
Hermes が 20,000 文字。日本語は 1 文字 3 バイトなので、実質 8 KB が安全圏になる。
**このファイルは 8 KB 以下を保つ。** 超えたら節を `doc/notes/` へ移す。
旧ファイルは 194 KB あり、Antigravity では 55 節のうち 44 節が読まれていなかった。
各上限の詳細は、その Harness のグローバル設定にある。
