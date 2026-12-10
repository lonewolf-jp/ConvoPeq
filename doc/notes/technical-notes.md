# ConvoPeq 技術ノート（実測記録・設計判断）

常時読み込みの対象ではない。必要な節だけ検索して読む。
各節の見出しは元の `AGENTS.md` のまま（日付・Issue 番号・PR 番号を含む）。

## 索引（トピック別）

**ビルドと環境**
- ビルドの mtime 罠 — `Copy-Item` は更新時刻を保持する（2026-11-10 実測）
- icx `-O2` は `new`/`delete` の対を消す（A2 プローブ自己テスト・2026-11-21 実測）
- ビルド環境 — GNU Octave の mingw64 が PATH にあると CMake 構成が壊れる（2026-11-13 実測）
- ローカルの検証構成メモ（2026-12-01 実測）

**テストと CI**
- C09S-7 段階10 r3: 変異ドライバは復元後に再ビルドしない（2026-12-08 実測）
- FastTanh 検証ハーネス（2026-10-20 導入）
- CI — CodeQL はドキュメントのみの変更で解析をスキップする（2026-11-23 切替）
- PR #207 統合 2026-11-14（検証ゲート復旧・merge `6e099932`）
- isr-verification.yml の Python 引数渡しと exhaustive の落とし穴（2026-12-01 実測）
- clang-tidy の LLVM 版固定（Issue #297 / PR #298・2026-12-01 実測）
- A2-T1 の計測競合（Issue #296 / PR #299・2026-12-01 実測）
- audioengine-lint の必須チェック化（2026-12-01・PR #301 / Issue #303）

**ISR / Retire / Epoch**
- C09S-7 段階10 r3: Session run 世代は start/stop/session switch で進める（2026-12-08）
- 既知の性能問題 — 学習ノイズシェイパー状態ファイル（原因特定済み・2026-11-13 再検証）
- Gate 1: EQ の RCU 入場失敗時は退役対象に触れない（2026-11-11）
- 段階①: EQ ドメイン reclaim ドライバ（2026-11-11 実装・承認済み）
- 段階③: `firstScanTs` と 3 分類診断（2026-11-11 実装・承認済み）
- domain tag: 実装済み・commit 済み `173e6995`（当時の origin/main と同一。現在の main は `6e099932`）・設計 v2.9 受理済み（2026-11-12）
- B-11 v5 の `retire_delay` は retire 遅延を測っていない（2026-11-10 実測）
- drain タイムアウト（2 秒）の原因 — 実測 2026-11-13
- B-07 復元要求と公開値の同期（Issue #278・2026-11-24 実測）
- B-11 実測証跡の意味と検証（2026-11-24 実装・PR 承認待ち）
- B-11 設計レビュー — 実測生成経路の実態（2026-11-25・`doc/work113/20261125-1630_B11設計/report.md`）
- B-11 方針の確定と段階 1 の実装計画（2026-11-25・`doc/work113/20261125-1740_B11方針と計画/`）
- 段階 1 実装 — runtime evidence 経路の修復（2026-11-25・`doc/work113/20261125-1830_段階1実装/report.md`）
- 段階 1 の追試 — C4 と strict 通し確認（2026-11-25・`doc/work113/20261125-1940_段階1追試/`）
- 段階2 — `closure_graph` の証跡生成は production publish から到達不能（2026-11-25 実測・設計のみ）
- 退役遅延の実測 — EQ の待ちは複合、EngineISR は裾（2026-11-24・99 実行）
- 段階2 closure evidence — 測定値と構成差（2026-11-26 実測）
- IRFix-R P0 — idle World の `dspProjection` は `currentBuildSnapshot_` から作ってはいけない（2026-11-29 調査・設計のみ）
- 50ms Retire 基準の現行 main での再測定（2026-12-01・`cb055aa0`）

**APPDATA 隔離と実測**
- APPDATA 隔離 — 実 `%APPDATA%` を触らずに CLI 実測する（2026-11-28・Phase 4E）
- AudioEngineHarness も実 APPDATA を書く（2026-11-28 実測）

**作業ベースと統合**
- main 統合 2026-11-14（C3-D / C9-A / 改名・merge `862565a3`）
- 作業ベース（2026-11-24 決定）

**成果物の配信**
- Phase D 成果物の Box / Dropbox 配信（2026-10-20）

**その他**
- atomic dot-call 81 件の修正計画（2026-11-25・`doc/work113/20261125-1940_dotcall修正/`）
- `isr-verify-v6.ps1` の v1 / v4 両対応の設計（2026-11-25・`doc/work113/20261125-2030_v6設計/`）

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
- **公式 Dropbox MCP にはローカルパスからの upload ツールが無い**（`create_file` は
  `content: string` のみ）。手元のファイルを送るときは
  `doc/work113/20261129-1430_P0C改修/dropbox_upload.py --src <dir> --dest <dropbox path>`
  を使う。token は上記キャッシュから読み、期限切れなら refresh して書き戻す。
  `--src` に作業ディレクトリ全体を渡すと 200 ファイル超が一気に上がるので、
  送るファイルだけを一時ディレクトリへコピーしてから渡す。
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

## CI — CodeQL はドキュメントのみの変更で解析をスキップする（2026-11-23 切替）

- 2026-11-23 に CodeQL を **default setup から advanced setup（`.github/workflows/codeql.yml`）へ移した**。default setup は paths フィルタを持てず、`doc/` だけの push でも 4 言語（actions / c-cpp / csharp / javascript-typescript）が走り、c-cpp が実測 57〜71 分かかっていた。公開リポジトリなので課金は無く、失っていたのは待ち時間とランナー枠である。
- 構成: workflow は常に起動する。`Detect changed files` が `windows-msvc-build.yml` と同じ規則（`doc/`・`*.md`・`.memories/`・`.x64dbg-mcp/`・`.zcode/` のみなら doc、判定不能は解析側へ）で分類し、`Analyze (<lang>)` の matrix はコード変更時だけ実行する。集約ジョブ `CodeQL gate` が単一の check 名になり（SARIF 側も `CodeQL` という check を作るため名前を分けている）、解析が必要なのに成功していなければ失敗する。
- **workflow 自体を `paths` / `paths-ignore` で止めない**。止めると check が作られず、必須チェックに指定したときに doc のみの PR が `Pending` のままマージできなくなる（`windows-msvc-build.yml` に同じ理由が書いてある）。
- build mode は **none（buildless）**。切替前の default setup も none で走っていた。autobuild はこのリポジトリでは成立しない（c-cpp は `mkl.h` と MSVC の `/EHsc` を要求し、csharp はビルド可能な .NET プロジェクトが無い）。
- 言語を増やすときは workflow の matrix を直す（default setup の自動追従は無くなった）。アクションは `github/codeql-action/*@v4` 固定で、メジャー更新は手で行う。
- 戻し方: workflow を削除し、`PATCH /repos/{owner}/{repo}/code-scanning/default-setup` に `{"state":"configured"}` を送る。カテゴリ（`/language:<lang>`）を切替前と揃えてあるので、アラートの追跡は切れない。
- 必須チェックは `Windows MSVC / Release` の 1 本のまま。CodeQL は必須にしていない（`CodeQL` という安定した名前があるので、必要になれば指定できる）。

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
  完全一致**し、**残り 69 ゲート**は一度も実行されていなかった（2026-12-01 に両 run のログを
  突き合わせて確定。旧記録の「63」は誤りで `102 + 69 = 171` が正しい）。**「FAIL 0 で止まった」を
  「全ゲート PASS」と読まないこと。** 完走の判定は `[PASS] tiered verification completed. tier=exhaustive`
  の有無で行う。
- **宣言数・実行数・distinct 数を区別する**（2026-12-01 実測）: 宣言 **174** / 実行 **171** /
  distinct **163** / main が停止までに実行 **102**（distinct 100）/ 未実行 **69**。
  171 と 163 の差 8 は 8 スクリプトが 2 回走っているため（`v5`/`v6`/`v7`/`v8`/`v9`/
  `governance-registries`/`retire-escalation-safety`/`runtime-semantic-schema-v16`）。
  宣言側の重複は 11 件（上記 8 + `v73-admission-funnel`/`v73-residency-telemetry`/
  `v73-shutdown-reclaim`）。`[PASS]` 行数（main 175 / PR 247）はゲート数と一致しない
  （1 ゲートが複数の PASS 行を出す）。`status=skipped` の 1 件はメトリクス評価
  （`isr-rebuild-admission-8_1-metrics.ps1` の `reason=log_not_found`）でゲートではない。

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

## 50ms Retire 基準の現行 main での再測定（2026-12-01・`cb055aa0`）

- **現行 main は 50ms 基準を満たす。** Release / `--verify-runtime-evidence-live` で 25 run を実測し、
  観測数が 59 以上そろった **15/15 が `withinThreshold=true`**、最大 **19.28 ms**、
  50ms 超の entry は **0 件**。
- **過去の 5.75 秒は現行の性能ではない。** `doc/work113/20261127-1610_StageB実測/` の測定は
  Phase 3A/4A 統合前（`78e9e512`）のもの。現行 `cb055aa0` は
  `driveRetireReclaimFromCoordinator()`（`AudioEngine.Threading.cpp:495`、呼出し 513/525/528、
  `runCoordinatorPhase()` 末尾の 698 → `drainDeferredRetireQueues(false)` 700）が
  EQ 3 系統と Engine ドメインを毎 tick 駆動するため最大 19 ms に収まる。
- **3 成分（C4-3、観測数 170）**: EngineISR `queue` n=8 で `driverWait` 最大 6.693 ms /
  `ebrWait` 最大 6.686 ms / `execWait` 最大 0.0007 ms、EQ `queue` n=160 で 0.026 / 0.006 / 0.0002 ms。
  **支配的なのは Coordinator の走査待ちで、回収処理は 0.7 µs 以下。**
- **観測数不足の原因は「回収の遅さ」ではない。** runtime stage は `requests=92 completions=92 pending=0`
  でも、判定に数えるのは `sync`/`drain`/`queue`/`quarantine` の 4 経路だけで、差は
  **`drainAll`（終了時全排水）**（`ISRHB.cpp:743-748` の `kNormalPaths`、`DeferredDeletionQueue.h:653`）。
  自然運転の retire は **48〜68 件**しかなく、N_req=59 に届かない run が 55 run 中 16 出る。
  うち第 2 回の 30 run では 6/30（per-entry 計測で `entries=92` だった run と一致）。
- **観測数は測定時間で増えない。** 20 秒に延ばしても 48/68 のまま。
  起動ごとに **133（通常 70 + drainAll 63）** か **92（通常 50 + drainAll 42）** の 2 モードに分かれる。
- **原因は特定済み（2026-12-01 追加測定）: `entries = 92 + 41 × (EQ publish 回数 − 3)`。**
  per-entry 計測（`CONVOPEQ_RETIRE_RING=1`）を有効にした **21 run すべてで残差 0**。
  EQ の publish 1 回が **queue 経路 20 件 + 続く drain 21 件**を生む。
  内訳は `EQProcessor.Core.cpp:895-915` で `rateChanged && readGuard.active()` のとき NUM_BANDS（=20）個の
  旧 `BandNode` を retire し、921 行目の `flushPendingEpochAdvance(PublishReason::Prepare)` が publish する。
  **`prepareToPlay` の呼出回数は決定要因ではない**（21 run 中 1 run は呼出 1 回で publish 4 回）。
  publish は `TimerPending` / `Release` からも起きるため、数えるのは **publish 回数**。
  3 回か 4 回かは時刻依存（同一バイナリ・同一引数で両方出る）。
- **`--cli-bypass-burst-count 40 --cli-bypass-burst-interval-ms 50` で 190〜210 件**になり 5/5 PASS
  （`--cli-bypass-burst-interval` という名前は存在しない。値が黙って無視される）。
  判定に足る観測数を確保する用途に使える。
- **`RetirePerEntryRecorder` の tick リングは CoordinatorLoop ではない。**
  `AudioEngine::timerCallback`（`AudioEngine.Timer.cpp:1129-1177`、Message Thread の 100 ms タイマー）の
  入口時刻を記録する。実測 p50 は全 20 run で **100.61〜100.98 ms**、p99 102.3〜119.2 ms。
  CoordinatorLoop（イベント駆動 + 1 ms timeout）の実駆動間隔は **tick リングからは読めない**。
  代理指標は entry の `driverWait`（公開から最初の走査まで）で、p90 0.011 ms / p99 4.202 ms / max 20.806 ms。
- **計測器の負荷**: live evidence の ON/OFF 差は wall time で **+0.08 秒（0.8%）**、
  コールバック処理時間で平均 **+9.4 µs（+0.6%）**（`[CLI_PERF_RAW]` は `--cli-log-file` を渡した
  ときだけ CLI ファイルロガーに出る。stdout には出ない）。
  **per-entry 計測（`CONVOPEQ_RETIRE_RING=1`、96 MiB）を足すと wall time が +0.39 秒（+4.0%）**。
  retire 経路の遅延には現れないが、通常の性能測定では無効にしておく。
- **閾値 50ms・N_req 59・判定条件は変更していない。** 製品コードも変更していない。
- 根拠: `doc/work113/20261201-1913_次段階調査/`（第 1 回。`verdict.md` / `measurements.csv` / `raw/<run>/`）と
  `doc/work113/20261201-2150_最終確認/`（第 2 回。per-entry 生値 `raw/<run>/retire_entries.jsonl` を含む）。

## audioengine-lint の必須チェック化（2026-12-01・PR #301 / Issue #303）

- **`audioengine-lint.yml` は fail-open だった。** スクリプト不在時に `::warning::` + `exit 0` で
  緑になり、`on.pull_request.paths` のため doc のみの PR では check が作られなかった。
- **`codeql.yml` と同じ 3 ジョブ構成に変更**: `changes`（`Detect changed files`）/
  `lint-audioengine` / 集約 `gate`。workflow は常時起動し、`paths` は使わない。
  判定不能時は `run=true`（検査する側へ倒す）。
- **必須チェックに登録する名前は `AudioEngine lint gate`。** 対象外 PR でも必ず success を報告する。
  **ブランチ保護への登録はリポジトリ設定であり、コード変更では完結しない（未実施）。**
- guard は 4 つ: スクリプト存在 / 構文解析 / `src/audioengine` 存在 / 対象 50 ファイル以上。
  ローカル 6 ケース（正常・スクリプト削除・構文エラー・ディレクトリ不在・0 ファイル・復元）で
  期待どおりの rc を確認済み。
- **`isr-verification.yml` の `GITHUB_PATH` は実行ファイルを書いていた**（PR #302 / Issue #304）。
  `GITHUB_PATH` はディレクトリ専用。`Split-Path -Parent $exe` に修正した。監査スクリプトは
  `CONVOPEQ_CLANG_TIDY_PATH` を優先するため直ちに機能障害は起きていなかった。
- 根拠: `doc/work113/20261201-1913_次段階調査/report.md`。

## main を icx で Release ビルドする手順と落とし穴（2026-12-02 実測）

- 作業ツリーは `git worktree add --detach <path> gh/main` で作る。`gh/main` が GitHub の main
  （実測 `6feb87ef`）。ローカルの `main`（`d5f26926`）と `origin/main`（`4d476d5c`）は古い。
- 実行は `build.bat Release icx app nopause`。`app` で `ConvoPeq` ターゲットだけを作り、
  テスト用実行ファイルは生成しない（実測: `ConvoPeq_artefacts/Release/` は `ConvoPeq.exe` のみ）。
- **`DETACHED_PROCESS`（`creationflags=0x8`）で起動すると `setvars.bat` が
  `advisor -- latest` で止まる。** コンソールが無いと oneAPI の初期化が完了しないため。
  `CREATE_NEW_CONSOLE`（0x10）か、通常の `subprocess.run(capture_output=True)` なら 4 秒で完了する。
- ログ先頭の `'M' is not recognized` は UTF-8 の REM 行が OEM コードページで分割される既知のノイズ。
  終了コードと生成物に影響しない。
- 新規の `build-icx` では build-identity ゲートは初回構成時に刻印を書くだけで停止しない。
  既存の別ツリーを使い回すと `compiler_path` の表記差で停止し得る（`clean` で作り直す）。
- 実測（main `6feb87ef`）: 表示上 145/146 で `[SUCCESS]`、約 8.5 分、`ConvoPeq.exe` 49,122,816 B、
  エラー 0、icx の警告 9 種 414 行。警告の内訳は `-Wbitwise-instead-of-logical` 243、
  `-Wreorder-ctor` 73、`-Winconsistent-missing-override` 71、`-Wmicrosoft-unqualified-friend` 12、
  `-Wunused-*` 14、`-Wsign-compare` 1。
- 動作確認は `--cli-run --cli-exit-ms <ms> --cli-log-file <path>` と `CONVOPEQ_APPDATA_DIR` の隔離。
  実測 2 回とも終了コード 0、`[CLI_PERF_RAW]` が出力され、192 kHz / blockSamples 1920。

## ローカルの検証構成メモ（2026-12-01 実測）

- **`AudioEngineHarness` を main から新規ビルドするときは `JuceHeader.h` を先に作る。**
  いきなり全ターゲットをビルドすると `fatal error C1083: 'JuceHeader.h'` で落ちる。
  `ninja -f build-Release.ninja ConvoPeq_artefacts/JuceLibraryCode/JuceHeader.h` を先に実行する。
- `ctest --test-dir build -C Release` は **79 テスト**（main `8aa03abb` 時点）。

## graphify の対象範囲を絞る（2026-12-02 実測）

- 既定の `.graphifyignore` はビルド成果物と依存だけを除外していたため、**コーパスの 72% が
  `doc/work*/` の過去作業ログ**になっていた（3,573 ファイル中 1,968 が Markdown、111 MB）。
  ノード 78,108 のうち 56,326 が `.md` で、コードは `src/` + `tests/` の 7.9 MB しかなかった。
- 段階的に絞った結果、最終的に `.graphifyignore` の `doc/` 1 行で**ツリー全体を除外**している。
  3,573 → 940 ファイル、78,108 → 19,163 ノード、`graph.json` 78.1 → 19.5 MB。
  全再抽出（`graphify update . --force`）は 67〜100 秒 → 32 秒、変更なしの増分は 31〜60 秒 → 2.7 秒。
  途中段階の実測: `doc/work*/` だけで 1,866 ファイル・48,241 ノード減、`doc/*` + `!doc/*/` で
  `doc/` 直下の 83 ファイル・2,345 ノード減、`doc/` 全体で 107 ファイル・9,467 ノード減。
- 除外したファイルのノードは `pruned N node(s) from M newly-ignored file(s)` として自動で消え、
  旧グラフは `graphify-out/<日付>/` に 5 ファイル退避される。
- `doc/` を丸ごと外したので、設計メモ・ADR・過去の実測記録はグラフ検索の対象外になった。
  コードの調査には困らないが、「どの設計文書に書いたか」をグラフから辿ることはできない。
  必要なら `rg` か `doc/notes/` の直接参照で補う。
- いまのグラフの中身はコードが中心で、`src/` 13,953 ノード（73%）、`.github/` 1,238、`tools/` 742、
  `r8brain-free-src/` 666、ルート直下の文書（`ConvoPeq.md` など）が残る。最大のハブは `AudioEngine`。
- 途中段階で使った `doc/*` + `!doc/*/` の 2 行は `doc/work*/` より前に置く必要があった
  （後ろだと `!doc/*/` が最後に一致して作業ログを再包含する）。`doc/` 1 行にした今はこの罠は無い。
- `built_at_commit` は**コードのトポロジが変わったときしか進まない**。文書だけをコミットしたあとに
  再構築しても「No code-graph topology changes detected」で graph.json は書かれず、
  `graph_stats` の `graph may be stale` は消えない。スタンプ合わせの再構築は無駄なのでしない。

## AudioEngineHarness を並行実行してはならない（2026-12-03 実測）

- `IRLoadAdmissionTests` の H ケースは `convo_work102_h_oversize.wav` という
  **固定名のファイルを cwd に作り**、終了時に削除する。
- 同一 cwd で `AudioEngineHarness.exe` を 2 本並行させると、片方が他方の fixture を
  消して `[WORK102] FAIL H: expected FC-FORM-5 reject` で落ちる。製品欠陥ではない。
- 複数回の実行を検証するときは、逐次に回す（`for` ループで 1 本ずつ）。

## P0-7 の latency snapshot は「flush を毎回呼ぶ」ことが前提（2026-12-03 実測）

- `updateLatencyCache` は内容一致で早期 return する（coalescing）。
  enqueue 失敗で `RetainedRetireLane` に残った snapshot の再試行を
  `updateLatencyCache` の中だけに置くと、内容が変わらない間ずっと再試行されない。
- `ConvolverProcessor::refreshLatency` の**先頭**（`irFinalized` の早期 return より前）で
  `flushRetainedLatencySnapshots()` を呼ぶこと。IR 再構築中でも再試行が進む。
- `ScopedEpochReaderStructuralTests` の "C-09 refresh" がこの順序を検査する。

## context-mode / graphify の更新で踏む環境固有の点（2026-12-03 実測）

- `XDG_DATA_HOME=E:\opencode_data\xdg\data` のため、`uv tool install "graphifyy[mcp]@latest" --force`
  の install-path が `E:\opencode_data\xdg\bin\graphify.exe` になり、PATH 上の
  `C:\Users\user\.local\bin\graphify.exe` が消える。この環境の MCP 設定
  （`~/.config/opencode/opencode.jsonc` と `integ/ConvoPeq/opencode.json`）はツール venv の
  `Scripts\graphify-mcp.exe` を参照しているため MCP は無事だったが、`.local\bin` 参照の
  設定では起動しなくなる。`unset XDG_DATA_HOME` を付けて入れ直すと `.local\bin` に戻る（実測）。
- サーバーログの実体は `$XDG_DATA_HOME/opencode/log/opencode.log`。従来の
  `~/.local/share/opencode/log/opencode.log` は 2026-12-03 20:23 で更新が止まっている。
  MCP 接続の判定は E: 側のログと `GET /api/mcp?location[directory]=...` で行う。
- `opencode mcp list` の出力は実行条件で変わる（2026-12-03 21:39 実測: プロジェクト cwd で
  34 サーバーが `connected`、`--standalone` では 0 件）。接続判定には使わない。
- context-mode は「グローバル npm / 設定 plugins の固定値 / 設定 package.json と
  node_modules / プラグインキャッシュ」の 4 層があり、**設定の node_modules だけが
  古いまま残りやすい**。更新後は 4 層を全部確認する。
- graphify のローカルグラフ（`integ`）は 19,287 ノード / 36,231 エッジ / 985 コミュニティ
  （`graphify update .` 23 秒、942 ファイル走査、19 ファイル増分）。`built_at_commit` は
  HEAD `c4a3397a` と一致する。`r8brain-free-src` と `manual` も索引対象に含まれる
  （`.graphifyignore` は `JUCE/` を除外するが r8brain は除外していない）。
- graphify Cloud（Free）の索引は `gh/main` の `6feb87ef`（2026-12-01）で、
  このブランチの HEAD とは別系統。Free は README.md しか文書索引しない。

## C-13: prepare の SR/BS は leavePrepare で commit する（2026-12-03 実測）

- `enterPrepare` で `lastPreparedSampleRate/BlockSize` を公開すると、abort した
  prepare の SR/BS が「最後に成功した prepare」を上書きする。次の同一 SR/BS の
  prepare が duplicate collapse と誤判定され、**prepare body がスキップされて
  engine が未初期化のまま**になる。
- `LifecycleToken` に `sampleRate/blockSize` を持たせ、`leavePrepare` で commit する。
  `abortPrepare` は commit しない（前回成功値が残る）。
- `epochCounter_` は `enterPrepare` で +1 して transaction を採番し、`abortPrepare` も
  成功時に +1 する。`abortPrepare` は `token.epochId != currentEpoch` を stale として
  拒否する（同じ token の二重 abort も弾かれる）。
- `testC13LifecyclePrepareFailure` のケース 5 がこの退行を検出する。

## AudioEngineHarness は CONVOPEQ_SOURCE_ROOT が必須（2026-12-03 実測）

- D18-D / STG11D3/4/5 / Phase5Gate3 / D8_1 は `getenv("CONVOPEQ_SOURCE_ROOT")` で
  検査対象のソースツリーを読む。未設定だと D18-D が「source root = (unset)」で FAIL する。
- ASan full suite は `%TEMP%\opencode\p0-asan`（前段の P0 作業で構成した
  RelWithDebInfo + `/fsanitize=address`）を増分ビルドして実行する。
  `ASAN_OPTIONS=detect_leaks=0`（Windows は LeakSanitizer 非対応）、
  `CONVOPEQ_APPDATA_DIR` で実 `%APPDATA%` を隔離する。

## C-C: rollback の deferred marker は世代を持つ（2026-12-04 実測）

- `DSPHandleRuntime` の rollback 延期は、旧実装では slot 単位の bit mask だけで
  「どの世代の rollback か」を持っていなかった。retry が bit を見た後に
  `registry_[slot].generation` を読み直すため、その間に slot が再利用されると
  新世代を rollback し得る（C-C-2 違反）。
- 修正: `std::array<std::atomic<uint64_t>, MAX_DSP_SLOTS> deferredRollbackGeneration_`
  （0 = deferred なし）。mark は 0 からの CAS のみ、clear は世代一致の CAS のみ。
  retry は marker の世代を 1 回だけ取得し、registry を読み直さない。
- 解除点は全終端経路に入れる。**`destroyQuarantineSlot` の解除漏れはテストで検出された**
  （`DestroyPending → Reclaimed` の臨界区間で解除する）。
- `create()` の slot 再利用時は旧 marker を無条件クリアする（freeListMutex 保持中、
  新 handle 未発行なので競合しない）。
- テスト seam: `setDeferredRollbackRetryObserverForTest`。marker 取得直後・registry
  読み取り前に 1 回通知する。sleep ではなく atomic フラグで interleaving を固定する。

## AudioEngineHarness と重いビルドの並走は避ける（2026-12-04 実測）

- full suite の実行中に 125 ジョブのビルドを並走させると、時間待ちの上限を持つ
  STG-8-D3 が FAIL した（`[STG-8-D3] FAIL: sequence not advanced`）。負荷の無い
  単独実行では PASS する。固定名 fixture の並列実行禁止に加え、同一マシンでの
  重い並列ビルドも避ける。

## C09S-7: noise-shaping の bank index は複合番号（2026-12-04 実測）

- `AudioEngine::getAdaptiveCoeffBankIndex(sr, bd, mode)` の戻り値は
  **複合バンク番号** `(srBank * 3 + bdIdx) * 6 + modeIdx` で、有効範囲は
  `[0, 180)`（`kNumAdaptiveCoeffBanks`）。`0..9` はサンプルレートバンク番号で
  あって、複合番号の上限ではない。
- サンプルレート成分の境界は **17 → 18**。`9` と `10` はどちらも srBank 0
  （44100 Hz）。`adaptiveCoeffBankIndex` の範囲判定に
  `kAdaptiveNoiseShaperSampleRateBankCount`（10）を使ってはいけない。
- `getAdaptiveSampleRateBankHz()` / `getAdaptiveCoeffBankForIndex()` は
  **内部で clamp する**。複合番号や範囲外値を渡すと、エラーにならず
  別のバンク（768000 Hz / bank 179 など）へ静かに化ける。成分分解は
  `srBank = bank / (kAdaptiveBitDepthCount * kLearningModeCount)`。
- `resetLearningSession()` は `getAdaptiveNoiseShaperState(session.adaptiveCoeffBankIndex)`
  を呼ぶため、範囲外 bank では bank 179 の State を読む。resume 読み込みは
  bank の有効性を条件にすること。
- `NoiseShaperLearner::sessionMutex` は非再帰。`resetLearningSession()` は
  保持中に `setState()`（optimizerMutex）を呼ぶため、ロック付き accessor
  `currentSessionSampleRate()` を保持中に呼ぶと自己デッドロックする。

上記は C09S-7 設計 第 4 版（`doc/work113/20261204-0008-P0_C-C世代競合是正/`）の
再レビューで判明した。実装時は同設計書 §2.6 / §4.3 / §6.2 / §6.2.2 / §6.3 を参照。

## C09S-7 段階6: rollback 適用は「1 臨界区間」で照合と適用を行う（2026-12-07 実測）

- `tryApplyRollbackSnapshot()` は `sessionMutex` を 1 回だけ取り、その中で
  4 要素照合と `setState()` を完結させる。照合 → mutex 解放 → `setState()` の
  二段階にすると、その間に `resetLearningSession()` が走って古い State を
  新しいセッションへ書き込む（RB-8 がパターン B で検出する）。
- `AudioEngine::applyLearnerRollbackFromSnapshot()` は `learnerSnapshotMutex_` の
  下で snapshot をコピーし、**mutex を解放してから** Learner API を呼ぶ。
  Learner 側は `sessionMutex` → `optimizerMutex` の順に取るため、
  snapshot mutex を保持したまま呼ぶと双方向の入れ子になる。
- `regular reset` との競合を実測で固定するには、`sessionMutex` 取得直後の
  コンパイル時シーム（`CONVOPEQ_C09S7_ROLLBACK_TEST` の
  `onSessionCriticalSectionEntered`）で待つ。`sleep` では順序を固定できない。
- `AudioEngineHarness` を `CONVOPEQ_C09S7_ROLLBACK_TEST=1` で起動すると、
  RB テスト（`C09S7Rollback`）だけが走る。`ctest` では 92 件中の 1 件として
  24〜25 秒かかる。既定の `AudioEngineHarness` は 130 秒なので、opt-in の
  実行を通常のハーネスと混同しない。
- 学習ワーカーのログ（E0〜E9 / U_*）は実機 CLI では初回 Captured で成功して
  E1 経路に入らない。E1〜E8 を実出力で確認するには、取得フックで
  Unstable を固定する（`C09S7RollbackTests.cpp` の `runStage5HandoverA`）。
- ログの値は snake_case（`reason=unstable_capture`、`matched=unstable_recovered`）。
  表示名（`UnstableCapture` / `UnstableRecovered`）で照合するとテストが落ちる。
- 1 周あたりのゲート評価回数は、学習経路（`SameAsActive`）の周でも 1 になる。
  ワーカーは `Captured` の周に必ずゲートを評価するためで、0 にはならない。
  「周回単位」の意味は「前の周の値を累積しないこと」。

上記は段階5 r3 報告書 `doc/work113/20261206-0036_C09S7是正2点/stage5-implementation-report-r3.md`
§13.2 の申し送りを、段階6 の実装と実測で確定したもの。詳細は
`doc/work113/20261207-0211_C09S7段階6/stage6-implementation-report.md`。

## C09S-7 段階8: F2 の決定論化と Free List の観測（2026-12-07）

- 旧 F2 の不安定さは「回収完了を Free List からの再取得で推定していた」ことが原因。
  Free List は LIFO で、稼働中のエンジン自身も同じリストから pop するため、
  「まだ返っていない」と「他者が先に取った」を区別できない。
- `harness.start()` 直後の登録 slot が `activeRuntimeDSPHandle_` / `fadingRuntimeDSPHandle_`
  と一致すると、`destroyQuarantineSlot()` は **pin ゲートより前** の Phase 1 判定で false を返す。
  これは正当な動作であり、テスト側がその slot を避ける必要がある。
- `harness.stop()` の後でも、エンジン内部の別主体が Free List を pop することがある
  （実測: `slot 252 was not reused; the next registration took 246`）。
  エンジンを使う限り「次の 1 回で必ず返る」ことは保証できない。
- F2 は `DSPHandleRuntime` を直接生成する単体検査にした。エンジンを起動しないため
  Free List を触るのはテストだけで、LIFO の次回 pop が構造的に確定する。1 回 0.5 秒。
- Free List の観測は `CONVOPEQ_UNIT_TESTS` ガードの内側に置く。
  `hasFreeSlotForTest` / `freeSlotCountForTest` / `freeSlotMultiplicityForTest` の 3 つ。
  `freeListMutex_` の保護下で読むだけで、push/pop には触れない。
  製品 Release バイナリには 3 シンボルとも 0 件。
- `DSPHandleRuntime` は `AudioEngine` に依存しない。`create` / `tryPin` /
  `quarantineSlot` / `destroyQuarantineSlot` / `retryDeferredQuarantineDestroy` が
  自己完結するため、単体で生成して検査できる。
- エンジンを一度も起動しないテスト入口を追加すると、プロセス終了時に
  `ucrtbase!common_exit` → `ntdll!RtlpWakeByAddress` で 0xC0000005 が起きることがある
  （実測: 20 回中 4〜5 回）。通常経路と同じ初期化・終了順（`MKLRealTime::setup()` と
  空の harness の start/stop）を踏むと安定する。
- `notifyHealthyPublication(worldId)` の `worldId` は、現行実装では
  `lastHealthyWorldId_` に保存されるだけで読み取り側が 0 件。Learner snapshot には寄与しない。
- `worldId` / `generation` / `publicationSequence` / `RuntimeIntent::sequenceId` は
  別々の生成器。`worldId` は `RuntimeWorldIdGenerator` が発行し、
  「Authority 判断・順序・ハッシュキーに使うな」と明記されている（DIAGNOSTIC ONLY）。
- 正常 publish の完了通知は `RuntimePublishExecutor.h:114` の 1 か所だけ。
  Bootstrap は `worldAuthority_.publish()` を同期で呼び、`onPublishCommitted` を通らない。
- `onPublishCommitted` は CoordinatorLoop の単一スレッドで走る。ここで Learner の
  `sessionMutex` を待つと CoordinatorLoop 全体が止まり、publish の完了通知が遅延する。
- C09S-7 段階10 の obligation-level K は 5（初回 attempt 1 + retry 最大 4）。Builder-local の
  `kMaxRecoveryConsecutiveFailures = 4`（`AudioEngine.RebuildDispatch.cpp`）と Site 3 の
  `kMaxWarmupConsecutiveRetries = 3` は別ドメイン。K を揃える変更は RB-45 L1 が FAIL させる。
- 段階10 で追加した Producer は `notifyHealthyPublication(PublicationSequenceId)` に変わった。
  旧 `notifyHealthyPublication(worldId)` は世界 ID を受けて保存するだけで読み取り側が 0 件だった。
- `healthyPublicationSlot` の受付と停止は `std::mutex` 1 個で線形化する。slot 待ちは実測 0〜17 マイクロ秒。
- RB-52 の `runCoordinatorPhase` 実行時間は publish の累積（retire backlog）で伸びる。
  同一 engine で何バーストも流すと backlog 成長と worker の有無が交絡する。各バーストは新品 engine で測る。
  独立 2 プロセスの最大値比較は片側ノイズに弱いので、各構成 2 回の最小値を採る（上限 5 ms は不変）。
- `commitConfirmed` は等値（`lastCommitObservedSequence_ == seqId`）で判定する。watermark の
  `>= seqId` は後退 seqId を commit 済みと誤判定する。
- `TailLayerPerfTests` は作業前から間欠 FAIL する（RES-F の wall/cpu 比 1.25 判定）。
  全テスト実行が 300 秒を超えたときに落ちやすい。単独再実行で PASS することが多い。

## C09S-7 段階10 r3: 変異ドライバは復元後に再ビルドしない（2026-12-08 実測）

`c09s7_mutation_r2.py` / `c09s7_mutation_r3.py` は「変異注入 → ビルド → テスト →
ソース復元 → SHA-256 一致確認」の順で動き、**復元後の再ビルドを行わない**。
そのため最後の変異のバイナリが `build/Release` に残る。

実測: M42（capture の世代記録削除）の直後に `ctest -C Release -j 1` を実行したところ、
`C09S7Rollback` が 17 件 FAIL した。FAIL の並びは M42 の検出結果と完全一致した。
ソースは SHA-256 一致で復元済みであり、再ビルド後の再実行で 94/94 PASS した。

**以後の手順**: 変異試験の後、ctest や報告用の測定の前に必ず
`build_c09s7.bat` で再ビルドする。ログの最終行は `ninja` が完了メッセージを出さない
ため欠けることがある（r2 の 96/96 も同じ）。完了は rc と実行ファイルの
タイムスタンプで確認する。

## C09S-7 段階10 r3: Session run 世代は start/stop/session switch で進める（2026-12-08）

Snapshot の公開条件（epoch・WorkerId・`isSnapshotSourceLive()`）は「その時点で
学習が走っているか」しか見ない。停止を挟まずに Session だけ差し替わる経路では
3 条件がすべて成立し、旧 Session の capture が公開され得る。

- `NoiseShaperLearner::sessionRunGeneration_`（atomic）を新設し、
  `startLearning()` / `stopLearning()` / `beginSessionSwitch()` の 3 か所だけで加算する。
- capture は `sessionMutex` の内側・**状態を読む前**に世代を記録する
  （後から読むと停止後の世代を拾い、停止前の状態を「現在」と誤認する）。
- 公開は `learnerSnapshotMutex_` の内側で照合し、不一致なら空へ落とす。
  `sessionMutex` を取らないのでロック順序は変わらない。
- `currentSession_.generation`（E8 用）は `begin/commit/abort` でしか進まないため、
  run の同一性判定には使えない。**別物として扱う。**

テストの決定論化には `convo::c09s7test::onWorkerInitialSessionInitialized(bool)`
（初回 `initializeSession()` 直後）を使う。`isRunning()` は `WaitingForAudio` の
publish で即 true になるため、worker が Session を確定した証明にならない。

## C09S-7 段階10 r4: 停止開始は 1 語の run token の RMW 1 回で表す（2026-12-09 実測）

`std::atomic<std::uint64_t> sessionRunToken_` の bit0 が停止境界、bit1 以上が run 世代である。

| 操作 | RMW |
|---|---|
| `startLearning()` | CAS 1 回（`(t & ~1) + 2`。世代 +1 と停止境界の解除を同時） |
| `stopLearning()` | OR 1 回（`t | 1`。唯一の線形化点） |
| `beginSessionSwitch()` | ADD 1 回（`t + 2`） |

- 世代加算と `workerState = Stopping` を別 atomic に分けると、その間に始まった capture が
  「新世代 + 旧 Session」を組み合わせて live 判定を通過する。実測 R2-8e がこの窓を突く
  （停止境界だけを立て、`isRunning()` も `isSnapshotSourceLive()` も true の状態で publish）。
- 公開側は token の**完全一致**と「capture 時の bit0 == 0」を 1 回の読みで検査する。
  照合の直後に停止開始が入るタイミング #3 は token だけでは閉じないため、
  公開直前の `isSnapshotSourceLive()` 再確認と組み合わせた 2 段防御にする。

## C09S-7 段階10 r4: `normalizeSessionSignature()` は bank が範囲内ならレートへフォールバックする（2026-12-09 実測）

初期化を失敗させたいテストで `sampleRate = 0` だけを与えると、bank が範囲内なら
代表レート（48000 Hz）へフォールバックして**初期化が成功する**。R2-9 V2 の初版がこれで
誤って PASS した（`active == false` を期待したのに true になった）。

失敗（`NoValidSampleRate`・正規化の段 4）にするには **bank も範囲外**にする。
`setSampleRate(0.0)` と `setAdaptiveBankIndex(-1)` の組合せを使う。

## C09S-7 段階10 r4: 変異ドライバがタイムアウトで死んだらソースをバックアップと照合する（2026-12-09 実測）

`c09s7_mutation_r2.py`（14 件）を 600 秒のシェル上限で実行したところ、M37 の変異を
注入したまま（ビルド中に）プロセスが SIGTERM で終了した。ソースに `M37: r1 の形` が
残ったまま、という危険な状態になった。

- 検出は「変異マーカー文字列がソースに残っていないか」の全走査で行う。
- 復元は `c09s7_mutation_backup_r2/Mnn_<file>` から行い、SHA-256 で一致を確認する
  （未コミット変更を多数含むツリーなので `git checkout` では戻せない）。
- ドライバは**1 件ごとに復元する**が、殺されると復元コードに到達しない。
  長時間の変異実行は 1 回のタイムアウトに収まる件数へ分割するか、
  1 件 1 プロセスで起動する。

## C09S-7 段階10 r4: ctest の反復は他のテスト・ビルドと並走させない（2026-12-09 実測）

`ctest -C Release -j 1` の反復中に `C09S7RollbackTests`（約 31 秒・CPU 高負荷）を
並走させたところ、2 種類の FAIL が出た。

| FAIL | 単独実行 | 原因 |
|---|---|---|
| `ISRSemanticValidationRejects`（M1・20 µs 上限） | PASS | 並走負荷で測定が上限を超えた |
| `TailLayerPerfTests`（RES-F の wall/cpu 比 1.25） | 作業前から間欠 FAIL | 性能比の検査。負荷に弱い |

- **M1 の 20 µs は絶対時間の上限**なので、負荷で落ちる。契約は動かさず、
  測定条件（並走させない）を守る。
- `TailLayerPerfTests` は r3 の報告にも「作業前から間欠 FAIL」と記録がある。
  r4 の変更とは無関係。
- ctest の反復は**専用の時間帯**に回し、ビルド・harness・変異試験を同時に走らせない。

実測ログ: 1 回目の反復（並走あり）で 2 件 FAIL、harness 完了後の単独実行で
`ISRSemanticValidationRejects` は PASS。

## C09S-7 RB-46-8 は負荷依存で間欠 FAIL する（テスト側の競合・2026-12-09 実測）

`C09S7ProducerContractTests.cpp` の RB-46-8（`HealthyPublicationSlot` の 2 スレッド
1,000 回）は、負荷をかけると 30 回中 3 回 FAIL する（16 スレッドで CPU を埋めた実測）。
FAIL は `the final value reaches N` の 1 検査だけ。

原因は consumer の終了条件である。

```
1. slot.tryTake() == false
2. producerDone を読む        ← ここで producer が最後の request を実行し得る
3. loop を抜ける              ← last が kN に達していない
```

1 と 2 の間は不可分ではない。**製品コード（`HealthyPublicationSlot`）の欠陥ではない。**
負荷なしの 40 回連続実行では 0 件。ctest の 8 回目にだけ出た。

- 再現: 16 スレッドで CPU を埋めながら `C09S7ProducerContractTests.exe` を 30 回。
- 修正するなら「producer の完了を待ってから最後の take を行う」形にする。
- これは r4（停止開始の線形化点）の範囲外であり、r4 では修正していない。

## C09S-7 段階10 r4: 公開の線形化点は「write 直前の最終 token 照合」(2026-12-09 実測)

`AudioEngine::publishHealthySnapshot()` は、capture 時の token 照合 (b2) と live 再確認 (c)
だけでは「停止開始 → 旧 Session の valid な公開」を閉じられない。(c) の直後・write の前に
`stopLearning()`（`releaseResources` からも呼ばれる）が入り得るためである。

- **(b3) を write の直前に置く**: `learnerSnapshotMutex_` の内側で token をもう一度読み、
  capture 時と完全一致しなければ空へ落とす。停止開始は 1 語の atomic の RMW 1 回なので、
  (b3) と全順序になる。
- 増えるのは atomic 1 回の読みだけ。**lock 内に I/O・`sessionMutex`・待機を足さない。**
- 検証: R2-11 が (b3) の直前で publisher を止め、別スレッドで実 `stopLearning()` を完了させる。
  変異 M46（(b3) の削除）は KILLED。
- **(b3) の停止境界判定は (b2) に含意される**（停止 RMW は bit0 だけを立てるため、
  token 完全一致なら capture は停止前）。よって M47（境界判定の削除）は等価変異で SURVIVED。
  生存を「テストの穴」と読み替えないこと。

## C09S-7 段階10 r4: lock 内で発火するテスト seam は「待たずに戻る」設計にする（2026-12-09 実測）

`onPublishBeforeFinalTokenCheck()` は `learnerSnapshotMutex_` の内側で呼ばれる。ここで
condition_variable を待つと publisher が lock を持ったまま止まり、worker の publish が
同じ lock を待つため、`stopLearning()` の join が永久に進まない（デッドロック）。

- seam は「フラグを立てて即座に戻る」形にし、テスト側はフラグをポーリングして
  「停止境界が立った」ことを確認してから解放する。
- `stopLearning()` の join は**解放後**に行う。
- 固定 sleep は使わず、イベント（atomic フラグ）で順序を作る。

## C09S-7: ctest の反復中に診断の ctest を打つと perf テストを落とす（2026-12-09 実測）

`ctest -C Release -j 1` を 10 回反復している最中に、失敗の原因を調べるため
`ctest -R TailLayerPerfTests` を別に実行した。この間、反復側の 1 回が
`TailLayerPerfTests` で FAIL した（557 秒と他より長い）。

- `TailLayerPerfTests`（RES-F）は「壁時計 / プロセス CPU 時間 > 1.25」を外乱として
  再測定するが、**5 回とも外乱だと FAIL** する。マシン全体が埋まると FAIL し得る。
- 単独実行では 64 ケースすべて PASS（実測）。r4 の変更は convolver 経路に触れていない。
- **教訓**: 反復の原因調査も、反復が終わってから行う。診断の ctest も負荷になる。

## C09S-7 計4 の前提は「capture に XML I/O が含まれる」ではなかった（2026-12-09 実測）

計4 は当初「`captureLearnedStateSnapshot()` の `sessionMutex` 保持区間に XML parse I/O が
占める割合」と定義していたが、**その I/O は存在しない**。

- `captureLearnedStateSnapshot()`: token の atomic 読み + `getState()`
  （`optimizerMutex` で `serializeTo`）+ `currentSession_` のコピー。ファイル API なし。
- `loadLearnedStateUnlocked()`: XML を読む。呼ぶのは worker の `initializeSession()` だけ。
  公開経路からは呼ばれない。

したがって I/O 割合は常に 0 % であり、計4 は「公開経路の `sessionMutex` 保持時間そのもの」
を測る形に置き換えた（テスト側で関数を包むだけ。製品コード不変）。
**「I/O 割合を測るために製品コードへ計測点を足す」必要は無かった。**

## C09S-7 段階10 r4: 公開側の最終 token 照合を構造で固定する検査（2026-12-09）

r4 で `publishHealthySnapshot()` の write 直前に最終 token 照合 (b3) を足したとき、
次の 3 か所へ同時に検査を入れると、位置の退行を 1 つの変更で検出できる。

| 検査 | ファイル | 内容 |
|---|---|---|
| RB-31 | `C09S7StructuralTests.cpp` | `lock < finalRunToken < write`、hook が `#if` の内側だけにあること |
| RB-50 r4 | `C09S7ProducerContractTests.cpp` | 同上＋`captureLearnedStateSnapshot` にファイル API が無いこと |
| RB-49 r4 | 同上 | 最終照合が write より前にあること |

- **固定長スライス（`sliceFrom(cpp, name, N)`）は使わない。** r4 で日本語コメントを
  足しただけで 1200 バイトの窓から `getState` が外れ、`C09SaveStructural` が FAIL した。
  本体全体を取る `bodyOf()` を使う。
- 変異 M46（(b3) の削除）は RB-31 / RB-50 / R2-11 のどれでも KILLED になる。

## C09S-7 段階10 r4b: atomic load は Modification Order に参加しない（2026-12-09 実測）

公開側の線形化点を「停止開始の RMW と全順序になる」と説明するには、**公開側も RMW で
なければならない**。`consumeAtomic()` は `std::atomic_load_explicit` であり、load は
Modification Order に 1 エントリを追加しないため、同時に走る RMW を必ず観測する保証は無い。

```cpp
// 誤り: load では停止 RMW を観測する保証が無い
const auto t = learner->sessionRunToken();          // atomic_load_explicit

// 正しい: no-op でも RMW なら Modification Order に並ぶ
const auto t = learner->linearizeSnapshotPublish(); // fetch_or(0), acq_rel
```

- `fetch_or(0)` は値を変えないが、返る「変更前の値」で先後が決まる。
- 同じ atomic への書き込みが**すべて RMW** であることも必要（plain store が 1 つでもあると
  その store は RMW の列に正しく並ばない）。r4b 時点で `sessionRunToken_` への書き込みは
  5 か所すべて RMW（fetch_or ×3 / fetch_add / CAS）である。
- 検証は構造テストで「RMW を呼んでいること」「load を呼んでいないこと」を固定し、
  変異（RMW→load）が KILLED になることで裏づける。実行テストだけでは、テスト側の
  同期で load でも通ってしまうため不十分である。

## C09S-7 段階10 r4b: 停止境界は全停止経路で立てる（2026-12-09 実測）

`~NoiseShaperLearner` は `workerState = Stopping` を publish するだけで、token の
停止境界 bit0 を立てていなかった。ここを落とすと「Stopping だが token は停止前」の窓が
でき、公開側の RMW が停止前に線形化し得る。デストラクタ経路にも同じ RMW を追加した。

また `releaseResourcesForReconfigure()` は **Snapshot pipeline を停止せずに**
`stopLearning()` を呼ぶ（publisher が生存し続ける）。「pipeline が先に止まるから安全」
という前提を置いてはいけない。

## C09S-7 段階10 r4b: b3 追加で b2 の bit0 判定は等価変異になった（2026-12-09 実測）

(b2) と (b3) はどちらも `token 不一致 || isRunStopBoundary(snapshot.sessionRunToken)` の形で
停止境界を見る。両方ある状態では、片方だけを削除する変異は**意味を変えない**。

| 変異 | 結果 |
|---|---|
| b2 の bit0 判定だけ削除（M51） | SURVIVED |
| b3 の bit0 判定だけ削除（M44 新） | SURVIVED |
| **b2 と b3 の両方を削除（M52）** | **KILLED**（R2-8e 3 検査） |

単独の SURVIVED を「テストの穴」と誤読しないこと。二重変異が KILLED であることが、
生存が**重複（多重防御）**によるものだと示す。片方を消した変異だけを見て
「検査を強化すべき」と判断すると、意味のない検査を足すことになる。

なお b3 追加前の r4 では、b2 の bit0 判定削除（旧 M44）は KILLED だった。
b3 が同じ条件を独立に判定するようになったため、結果が変わった。
**変異の判定はツリーに依存する。過去の KILLED を現在の保証として引用しない。**

## セッションデータの置き場所とマージ運用（2026-11-29 Owner 決定・main の AGENTS.md から移設）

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
