# main 統合検証（`integ/main-20261210`）

## 1. 結論

`gh/main`（`6feb87ef`）を `impl/p0-20261129`（開始時 `66b5eec5`）から作成した
`integ/main-20261210` へ merge commit 方式で統合した。19 の競合はすべて個別に解決し、
マージ後の lint 5 件と C4 許可リストを修正して、下表の品質ゲートを実施した。

| ゲート | 結果 | 根拠 |
|---|---|---|
| マージ | **完了** | merge `4661c2fc`（親 `cba66d71` / `6feb87ef`） |
| マージ後の修正 | **完了** | `a7612052`（lint・C4・notes・EOL） |
| Release クリーンビルド | **PASS** | 808/808、`error C` 0、`warning C` 89、rc 0 |
| `ctest -C Release -j 1` | **PASS** | 94/94、375.64 秒、rc 0 |
| audioengine-lint | **PASS** | 違反 0 件 |
| C1〜C15 | **PASS** | 15/15（fail 0 / manual 0） |
| Phase4 generation drift | **PASS** | rc 0 |
| PowerShell テスト | **PASS** | 7/7（feature 5 + main 2） |
| M1 静穏再測定 | **実施済み・未認定** | 30 回中 29 PASS、1 FAIL（max 144 µs）、除外なし |
| `ConvoPeq.md` 再生成 | **PASS** | `--check` FRESH、snapshot 一致、5 分割の再結合一致 |

M1 の 20 µs 契約は変更していない。30 回のうち 1 回だけ 144 µs を観測したため、
**再現可能な達成としては認定しない**（§6.7）。Stage 10 の未達項目（CTest 10 連続、
M1 再現性、TSan、RB-56 J、r4c 証跡完全性、M26〜M42）は本作業でも未実施・未認定のままであり、
PASS として扱っていない（§9）。push・PR 作成・main への直接マージは行っていない。

## 2. 開始時の状態（読み取り専用で実測）

| 項目 | 値 |
|---|---|
| 日時 | 2026-12-10 09:47:09 |
| 作業ツリー | `C:/VSC_Project/integ/ConvoPeq` |
| ブランチ | `impl/p0-20261129` |
| HEAD | `66b5eec5a9adf0fd559114acded4cb098765b2b1`（指示値と一致） |
| `git status --porcelain=v1` | 197 行（` M` 2 / `??` 195） |
| staged | 0 件 |
| stash | 1 件（`stash@{0}: On work/phase-next-20261201: phase1-docs-and-work`） |
| 19 競合パス | すべてクリーン（未コミット変更なし） |

未コミット変更は 2 件だけで、いずれも内容を変更していない。

- `config/publication_manifest.json` — index の stat サイズと実ファイルの不一致による
  `.M` 表示。blob は同一で `git diff` は 0。マージ後は表示も消えた（内容不変）。
- `opencode.json` — 既存のローカル変更（HEAD 比 +8 −3）。本作業では触っていない。

未追跡は 2026-12-09 20:30 の全件調査（`doc/work113/20261209-2030_Git変更分類/`）で
1,514 行（ヘッダ 1 行 + 1,513 ファイル）。本作業の終了時に **1,513 ファイルすべての
存在を確認**した（欠落 0。確認方法は §8）。

## 3. 統合の手順

1. `git switch -c integ/main-20261210` を `66b5eec5` から作成した（`impl/p0-20261129` は不変）。
2. 最初の `git merge gh/main --no-ff` は、未追跡の 2 ファイルを上書きするとして中止された。
   `doc/work113/20261201-1653_PR297-296/report-296.md` / `report-297.md` は
   `gh/main` の blob とサイズ・SHA-256 が完全一致していた（12,127 B
   `b13c25ce…` / 11,395 B `ba36fd26…`）。内容を変えずに `git add` したが、
   index の stat 不一致により再び「local changes」で中止されたため、
   この 2 ファイルだけを `cba66d71`（`docs: carry the PR297/296 reports byte-identical to main`）
   として統合ブランチ上でコミットした。
3. `git merge gh/main --no-ff` を実行し、19 競合を解決して `4661c2fc` を作成した。
   - 親 1: `cba66d71`（feature 側）
   - 親 2: `6feb87ef`（`gh/main`。`git ls-remote gh refs/heads/main` と一致）
4. merge 後の差分は、第 1 親に対して 28 ファイル（+195,802 / −490）、
   第 2 親に対して 299 ファイル（+79,066 / −2,744）。

rebase・squash・`reset`・`clean`・`restore`・`stash` は使用していない。
`impl/p0-20261129` は `66b5eec5` のまま変更していない。

## 4. 競合 19 の解決

競合ハンクは合計 88（`ConvoPeq.md` の 45 を除くと 43）。`--ours` / `--theirs` の
一括採用はせず、下表のとおりファイル単位で決めた。最終 blob は `a7612052` 時点のもの。

| パス | 競合 | 採用 | 根拠 | 最終 blob |
|---|---|---|---|---|
| `src/core/EpochDomain.h` | UU 1 | **feature** | P0-5 (C-01) のネスト入場・depth 飽和/underflow 計数と H-03 の seq_cst フェンスを main は持たない | `8d4f194d` |
| `src/audioengine/RetirePerEntryRecorder.h` | AA 10 | **main** | main の TLS `constexpr` ctor・`skippedAtDump` 集計・非 const アクセサが新しい。feature 側の差分は旧形式のみで、feature 固有メンバは無い | `dccd0a6d` |
| `src/DeferredDeletionQueue.h` | UU 3 | **main** | `const_cast` を除去し `peekHead` と `firstScanRef` を非 const 化。feature の recorder 変更は他ハンクに無い | `d753d208` |
| `src/audioengine/AudioEngine.Commit.cpp` | UU 2 | **feature + main の const** | feature の C09S7 capture session を残し、`lockClosureEvidence() const` と `const_cast` 除去を移植 | `3d5e4ec1` |
| `src/audioengine/AudioEngine.h` | UU 2 | **feature + main の const** | C09S-7 API を残し、`lockClosureEvidence() const` と「排他区間」コメントを移植 | `887bf3d9` |
| `src/audioengine/AudioEngine.Timer.cpp` | UU 1 | **feature + main の NOLINT** | `applyLearnerRollbackFromSnapshot()` を残し、timer の TLS 2 行に `NOLINT(thread-local)` を移植 | `45558ee1` |
| `src/audioengine/AudioEngine.Threading.cpp` | UU 1 | **feature** | `deferredRollbackResident` と `CoordinatorPhaseTimer` を保持。main 側に代替変更なし | `596d3096` |
| `src/NoiseShaperLearner.cpp` | UU 1 | **feature** | C09S-7 の臨界区間・run token・`checkedRateHz` を保持。main の 182 行は置換前の旧コード | `5d4f1d53` |
| `src/core/ReaderMeasureRegistry.h` | UU 1 | **main** | Clang の遅延 NSDMI を避ける `constexpr EnterFailureCounter()` | `f6972758` |
| `src/tests/CoordinatorReaderContractTests.cpp` | AA 3 | **feature** | ネスト入場（P0-5）のテスト 6 を含む feature 版 | `57754768` |
| `src/tests/ScopedEpochReaderStructuralTests.cpp` | UU 1 | **feature** | P0-2 / P0-3 / C-09 の構造検査を含む feature 版（期待文字列 2 箇所は §5.1 で追随） | `2dd38d8a` |
| `src/tests/AudioEngineHarness/PublishPipelineIntegrationTests.cpp` | UU 2 | **feature** | C-08 / closure / rollback の限定入口を保持。main 側は追加なし | `a6cb50a5` |
| `.github/scripts/isr-run-runtime-evidence.ps1` | UU 5 | **main + feature の IR** | main の strict runner（`isr-finalize-runtime-evidence.ps1` へ委譲）を基礎に、feature の `--cli-ir sampledata/impulse.wav` と `-WorkingDirectory $repoRoot`（live / exporter-only の両方）を移植 | `d9d69b17` |
| `.github/scripts/isr-seed-evidence.ps1` | UU 1 | **feature** | feature は `clockDomain` を含み、main はその削除のみ（feature が上位集合）。両側の payload tier 項目は自動マージ済み | `c0be3101` |
| `doc/work113/20261125-1520_Phase2測定/analysis.json` | AA 1 | **feature** | B2 追加測定と `t0Source` を含む訂正版。main は B2 前 | `b673db7a` |
| 同 `report.md` | AA 5 | **feature** | 同上（B2 節と「保証しない」留保を含む） | `d7471ecb` |
| 同 `scenario_B/run.json` | AA 1 | **feature** | 同上（producer 140 ms の注記が訂正版） | `5428eb87` |
| `AGENTS.md` | UU 1 | **feature** | 6,827 B 版を採用。main の 185,296 B は不採用（§5.3） | `977cdae4` |
| `ConvoPeq.md` | UU 45 | **feature（暫定）** | 手動マージせず、ゲート通過後に再生成（§7） | `ae9eccb4`→再生成 |

## 5. マージ後の修正（`a7612052`）

### 5.1 audioengine-lint 5 件 → 0 件

| 規則 | 箇所 | 修正 |
|---|---|---|
| LINT-AE-011 | `src/ConvolverProcessor.h:1212` | `mutable` を外した。`retireLatencySnapshot` / `flushRetainedLatencySnapshots` は状態を変えるため `const` を外した（呼出し元は `updateLatencyCache` / `shareConvolutionEngineFrom` / `refreshLatency` の非 const のみ） |
| LINT-AE-011 | `src/core/RetainedRetireLane.h:130` | `size()` はロックを取るため非 const にし、`lock_` の `mutable` を外した（`size()` の利用は非 const のテストのみ） |
| LINT-AE-013 | `src/tests/AudioEngineHarness/C09S7RollbackTests.cpp:3440` | 5 引数の `buildRuntimePublishWorld` は非 const の World を返すため、冗長な `const_cast` を削除した |
| LINT-AE-014 | 同 `:47` / `:143` | 関数ポインタ型を `using` で別名にし、`std::atomic<Fn*>` とした（型は同一。検出器が `(*)(` を C 形式 cast と誤認するのを避ける） |

`ScopedEpochReaderStructuralTests.cpp` の期待文字列 2 箇所を新しい宣言に合わせた。
C-09 の検査内容（enqueue 結果の判定・所有権保持）は変えていない。
修正後の `check-audioengine-lint.ps1` は **0 件**で PASS。

### 5.2 C4 許可リスト（2 API のみ）

`isr-verify-c1-c15-minimal.ps1` の `AudioEngine::(commit|publish|retire|build|activate)\w*` 検査に、
次の 2 名だけを**完全名の列挙**で追加した。

```
publishHealthySnapshot | publishInvalidSnapshotOnShutdown
```

根拠（Non-RT 正規経路）:

- `publishHealthySnapshot` は `HealthySnapshotWorker.cpp:64` から呼ばれる。
  worker は C09S-7 専用の `juce::Thread`（Non-RT）であり、`learnerSnapshotMutex_` の
  内側で learner snapshot を書く。`RuntimePublishWorld` の publication authority ではない。
- `publishInvalidSnapshotOnShutdown` は `AudioEngine.CtorDtor.cpp:1022` の shutdown 経路で
  同じ mutex の下で invalid を書くだけで、world を publish しない。

`commit` / `retire` / `build` / `activate` の包括許可はしていない。
C4 の実測は `legacyPrepareCommit=0 legacyExecuteCommit=0 legacyCommitNewDSP=0
commitAuthorityPath=1 bridgeRetire=1 forbiddenAudioEngineOps=0` で PASS。

### 5.3 `AGENTS.md` の採用と main 側知見の移設

- feature の **6,827 B** 版を採用した（8 KB 上限内）。main の 185,296 B は不採用。
- main の見出し 53 件と `doc/notes/technical-notes.md` の 64 件を突き合わせ、
  main にだけある 19 件を分類した。18 件は Harness 固有（トークン削減・MCP・
  Qoder / Freebuff / OpenChamber・ツール更新）で、`~/.config/agent-instructions/`
  （`mcp-and-plugins.md` / `token-reduction.md` / `legacy-desktops.md`）に既にあり、
  プロジェクト AGENTS §7 の「持ち込まない」に該当するため移設しない。
- プロジェクト判断として残す 1 件「セッションデータの置き場所とマージ運用
  （2026-11-29 Owner 決定）」を `doc/notes/technical-notes.md` へ移した。

### 5.4 改行の正規化

main 側の新規 2 スクリプト（`isr-verifier-arguments.ps1` / `test-isr-verifier-arguments.ps1`）は、
merge の checkout で CRLF、index の blob は混在という状態になり、`git status` が
行末だけの差分を出していた。`.gitattributes`（`*.ps1 text`）に合わせて LF で stage し、
`git diff --ignore-cr-at-eol` が空であることを確認して取り込んだ（内容の変更なし）。

### 5.5 禁止対象の不変

`opencode.json`、`config/publication_manifest.json`、`.openchamber/`、`settings.json` は
変更していない。Phase B、M1 の契約変更も行っていない。

## 6. 品質ゲート

### 6.1 Release クリーンビルド

- 環境: Visual Studio 18 Enterprise / MSVC 14.52.37025、Ninja Multi-Config、`cl`、
  `MKLROOT` / `IPPROOT` を設定、PATH から Octave の mingw64 を除去。
- `build.bat Release clean nopause` は **43/997** で
  `AudioEngine.h(42): fatal error C1083: EJuceHeader.h` により停止した。
  これは全ターゲット一括ビルドで JuceHeader の生成順が満たされない既知の事象で、
  コードの誤りではない（`FAILED` 1 件のみ）。
- 既知の手順で 2 段階に分けて再開した。
  1. `cmake --build build --config Release --target ConvoPeq` → rc 0
  2. `cmake --build build --config Release` → 808/808、rc 0
- 集計: `error C` **0**、`warning C` **89**、`FAILED` **0**、`PHASE1_EXIT=0` /
  `PHASE2_EXIT=0`。
- 成果物:
  - `build/ConvoPeq_artefacts/Release/ConvoPeq.exe` 48,259,584 B
    `79857210…`
  - `build/Release/AudioEngineHarness.exe` 42,881,536 B `31b9a72e…`
  - `build/Release/ISRSemanticValidationTests.exe` 400,384 B `a56985bd…`

### 6.2 ctest

`ctest --test-dir build -C Release -j 1 --output-on-failure`

- **94/94 PASS**、`Total Test time (real) = 375.64 sec`、rc 0。
- 1 回のみの実行であり、10 回連続の再現性は未達のまま（§9）。

### 6.3 audioengine-lint

`pwsh -File .github/scripts/check-audioengine-lint.ps1` → rc 0、
`AudioEngine lint passed (LINT-AE-001/.../014)`。

### 6.4 C1〜C15

`pwsh -File .github/scripts/isr-verify-c1-c15-minimal.ps1` → rc 0、
**passCount=15 / failCount=0 / manualCount=0**。C4 の内訳は §5.2。

### 6.5 Phase4 generation drift

`pwsh -File .github/scripts/isr-verify-phase4-generation-drift.ps1` → rc 0、
`[PASS] Phase4 generation drift gate verified`。

### 6.6 PowerShell テスト（feature 5 + main 2）

| テスト | rc | 秒 |
|---|---|---|
| `test-isr-verify-evidence-provenance.ps1` | 0 | 9.1 |
| `test-isr-verify-evidence-consistency.ps1` | 0 | 15.1 |
| `test-isr-verify-proof-scope-lexer.ps1` | 0 | 0.7 |
| `test-isr-verify-proof-scope.ps1` | 0 | 42.4 |
| `test-isr-verify-v6.ps1` | 0 | 7.2 |
| `test-isr-finalize-runtime-evidence.ps1` | 0 | 12.6 |
| `test-isr-verifier-arguments.ps1` | 0 | 1.5 |

### 6.7 M1 静穏再測定（未認定）

- 対象: `build/Release/ISRSemanticValidationTests.exe`
  SHA-256 `a56985bdbc15639d2893aa429c36c712a5bcf47c29f768944c843950fabba8a4`
- 条件: 単独実行、3 バッチ × 10 回 = **30 回**、試行間 2 秒、除外なし。
  契約は既存のまま（100 標本・先頭 10 を warmup・有効 n=90・max 20 µs）。
- 結果: **29 PASS / 1 FAIL**。合格回の max は最大 5 µs、median / p95 は全回 1 µs。
  不合格はバッチ 2 の 9 回目で **max 144 µs**（median 1 / p95 1 / warmup 1、CPU 26%）。
- 環境の CPU 使用率（単点）は 8〜57% で、2026-12-09 の静穏条件（4.8〜9.1%）より高い。
  常駐（voicemeeter / OpenChamber 等）は停止していない。
- **20 µs の再現可能な達成としては認定しない。** 20 µs 契約・標本数・判定条件は
  変更していない。M1 の対象コード（`RuntimeIntentCoordinator::postRecoveryFailureSignal`）は
  本マージで変更していない。

全 30 回の記録は `evidence-main-merge/m1_quiet_20261210*.json` に保存した（下表は max のみ）。

| batch | run | rc | max µs |
|---|---|---|---|
| 1 | 1 | 0 | 1 |
| 1 | 2 | 0 | 1 |
| 1 | 3 | 0 | 1 |
| 1 | 4 | 0 | 1 |
| 1 | 5 | 0 | 1 |
| 1 | 6 | 0 | 1 |
| 1 | 7 | 0 | 1 |
| 1 | 8 | 0 | 1 |
| 1 | 9 | 0 | 4 |
| 1 | 10 | 0 | 3 |
| 2 | 1 | 0 | 1 |
| 2 | 2 | 0 | 2 |
| 2 | 3 | 0 | 1 |
| 2 | 4 | 0 | 5 |
| 2 | 5 | 0 | 1 |
| 2 | 6 | 0 | 3 |
| 2 | 7 | 0 | 1 |
| 2 | 8 | 0 | 1 |
| 2 | 9 | 1 | 144 |
| 2 | 10 | 0 | 1 |
| 3 | 1 | 0 | 1 |
| 3 | 2 | 0 | 1 |
| 3 | 3 | 0 | 1 |
| 3 | 4 | 0 | 1 |
| 3 | 5 | 0 | 1 |
| 3 | 6 | 0 | 1 |
| 3 | 7 | 0 | 3 |
| 3 | 8 | 0 | 1 |
| 3 | 9 | 0 | 4 |
| 3 | 10 | 0 | 1 |

## 7. `ConvoPeq.md` の再生成と分割

全ゲート通過後、統合 HEAD `a76120527deb86af146f3490e272cc5ce145a250` から
`python output_sourcecode_markdown.py` で再生成した（2026-12-10 10:36:18）。

| 項目 | 値 |
|---|---|
| 生成元 HEAD | `a76120527deb86af146f3490e272cc5ce145a250` |
| 生成日時 | 2026-12-10 10:36:18 |
| サイズ（生成直後・CRLF） | 9,800,163 B |
| SHA-256（生成直後・CRLF） | `f73275046faeaccb1c7ea65911dfe61c6396d98aeb97e9ec35f9797eaad0517e` |
| `--check` | rc 0、`NEWER_SRC_COUNT=0`、`STATUS: FRESH` |
| `--verify-snapshot doc/ConvoPeqMD/20261210103618` | rc 0、name/header/content すべて OK |
| コミット後の blob（LF 正規化） | 9,584,503 B、`cb4cdea9cd1b231ec17e684cc16b750cbcaf2d14468d8bdc83310f6298dd6a03` |

CRLF の生成物は `*.md text eol=lf` によりコミット時に LF へ正規化されるため、
生成直後のハッシュとコミット後の blob ハッシュは異なる（過去の生成と同じ扱い）。

分割は行境界で 2 MB（2,097,152 B）以下になるよう 5 分割した。CRLF を保ったまま
連結すると元ファイルとバイト一致し、SHA-256 も一致する。

| ファイル | サイズ（CRLF） | SHA-256（CRLF） |
|---|---|---|
| `split/ConvoPeq_part01.md` | 2,097,023 | `6fa782f74e8b76afcb41628b8889cee74cc8f7c9c9860208fab52e47a7bb37c8` |
| `split/ConvoPeq_part02.md` | 2,097,133 | `f26451a84d02fba136ed88de8dc53a713e8c9ed6401830d2ee981b67af79b1eb` |
| `split/ConvoPeq_part03.md` | 2,097,064 | `cf731da4410848effa40bcbfd712c3c1b7fb849806b5d4bdbe62217ee5857597` |
| `split/ConvoPeq_part04.md` | 2,097,110 | `5a91d7a83d1ef9a8d22345300ef50286026215273f40be500131b4ab82b46904` |
| `split/ConvoPeq_part05.md` | 1,411,833 | `4901a42ddb87eca6b9e60407380777569235e7f04c889dfa6f2db5fec9a2fdda` |
| 合計 | 9,800,163 | `f73275046faeaccb…`（元と一致） |

main 側の `doc/work113/20261130-1904_PR3生成/split/ConvoPeq_part01..05.md` は
履歴資料として保持し、削除・移動・上書きしていない（merge `4661c2fc` で取り込み済み）。

## 8. 最終 Git 状態と保護状況

| 項目 | 値 |
|---|---|
| HEAD（ゲート時点） | `a76120527deb86af146f3490e272cc5ce145a250` |
| HEAD（最終） | 本報告・`ConvoPeq.md`・分割・証跡を含むコミット（`a7612052` の子） |
| ブランチ | `integ/main-20261210` |
| `git status --porcelain=v1`（最終） | 195 行（` M` 1 / `??` 194） |
| `-uall`（最終） | 1,482 行（`??` 1,481） |
| 変更ファイル | `opencode.json` のみ（既存のローカル変更。本作業では不変） |
| `config/publication_manifest.json` | 表示なし（内容不変。stat 不一致が解消） |
| `git diff --check` | rc 0 |
| stash | 開始時と同じ 1 件 |

- 本作業で増えた未追跡は本報告フォルダ（報告・分割・証跡）だけであり、
  それ以外の未追跡エントリは開始時から保持している。開始時から存在する未追跡ファイル
  **1,513 件はすべて存在**する（2026-12-09 の `untracked-inventory.txt` の全 1,513 パスを
  `os.path.exists` で照合し、欠落はヘッダ行 `path` の 1 件のみ）。
- `ConvoPeq.md` と本報告・分割・証跡は、`a7612052` の子コミットとして追加する
  （そのコミットで HEAD が進む）。
- `impl/p0-20261129` は `66b5eec5` のまま。push・PR 作成・main への直接マージは行っていない。

## 9. 未実施・未認定（PASS として扱わない）

| 項目 | 状態 |
|---|---|
| CTest 10 回連続の再現性 | **未達**（今回は 1 回 94/94 PASS のみ） |
| M1 20 µs の再現性認定 | **未認定**（30 回中 1 回 FAIL、最大 144 µs） |
| TSan / 動的競合検出 | **未実施**（MSVC 環境で不可） |
| RB-56 J（プロセス終了時の最終回収） | **未計測** |
| r4c 証跡の完全性 | **未達**（Stage 10 の記録どおり） |
| M26〜M42 | **未実施** |
| push / PR 作成 / main 直接マージ | **未実施**（禁止） |
| Phase B | **未実施**（禁止） |

Stage 10 のクローズ記録（`doc/work113/20261208-1300_C09S7段階10/stage10-closure-record.md`）は
変更していない。

## 10. 付録

### 10.1 証跡

`evidence-main-merge/` に次を保存した。

- `build-summary.txt`（ビルド集計）
- `ctest-release-j1.log.txt`（94/94 の全ログ）
- `c1_c15_minimal_report.json` / `phase4_generation_drift_report.json`
- `ps-*.log.txt` / `ps-tests-summary.json`（7 本）
- `m1_quiet_20261210.json` / `_b2` / `_b3`（30 回の全記録）

### 10.2 主要コマンド

```
git switch -c integ/main-20261210            # 66b5eec5 から
git merge gh/main --no-ff                    # 19 競合を解決して 4661c2fc
build.bat Release clean nopause              # 43/997 で JuceHeader 順により停止
cmake --build build --config Release --target ConvoPeq
cmake --build build --config Release         # 808/808
ctest --test-dir build -C Release -j 1 --output-on-failure
pwsh -File .github/scripts/check-audioengine-lint.ps1
pwsh -File .github/scripts/isr-verify-c1-c15-minimal.ps1
pwsh -File .github/scripts/isr-verify-phase4-generation-drift.ps1
python output_sourcecode_markdown.py
```

### 10.3 環境

- Windows 11 x64 / 16 論理 CPU
- Visual Studio 18 Enterprise / MSVC 14.52.37025
- CMake（Ninja Multi-Config）/ `cl`
- Intel oneAPI（MKL / IPP）を `MKLROOT` / `IPPROOT` で指定

## 11. 追記訂正（2026-12-10 Owner 判断）

本節は Owner の受け入れ判断に基づく訂正と補足であり、既存本文は書き換えていない。

### 11.1 §3 の差分ベースライン

§3 に「第 1 親に対して 28 ファイル（+195,802 / −490）」と記したが、この 28 ファイル・
+195,802 / −490 は、実際には**分岐点 `66b5eec5` に対する差分**である。基準を明示すると
次のとおり。

| 比較 | ファイル | 追加 | 削除 |
|---|---:|---:|---:|
| 分岐点 `66b5eec5` → merge `4661c2fc` | 28 | 195,802 | 490 |
| 第 1 親 `cba66d71` → merge `4661c2fc` | 26 | 195,391 | 490 |
| `66b5eec5` → `cba66d71`（先行コミット） | 2 | 411 | 0 |

差の 2 ファイル・411 行は、先行コミット `cba66d71` が追加した
`doc/work113/20261201-1653_PR297-296/report-296.md` と `report-297.md` である。
第 1 親を基準にするとこの 2 ファイルは既に親側にあるため、差分から外れる。

### 11.2 コミット分割計画と実行結果

当初の 3 コミット計画は 64 + 28 + 8 ファイル（`CMakeLists.txt` を第 1 と第 2 で
共有する延べ数。重複 1 を除く実ファイルは 99）であった。実行は次の 2 コミットに
なった。

| コミット | ファイル | 追加 | 削除 | 計画との対応 |
|---|---:|---:|---:|---|
| `715e0c59` | 91 | 35,605 | 883 | 計画 C1 + C2 を統合 |
| `66b5eec5` | 8 | 1,418 | 2 | 計画 C3 に相当 |

`CMakeLists.txt` の重複 1 ファイルを除き、ファイル集合は当初計画と整合している
（`git diff-tree` による 2 コミットの和集合 99 ファイルと、計画の実ファイル 99 を
照合し、欠落・余分ともに 0）。

ただし、計画で C1/C2 境界に置いていた独立ビルド検証（第 1 時点で 89 テスト、
第 2 時点で 94 テストの見込み。いずれもビルド成功と全体 `ctest` 0 失敗を合格条件とする）
は、C1 と C2 を 1 コミットに統合したため、**その形態では実施していない**。
実施したのは統合後の全ゲート検証（本報告 §6。Release ビルド rc 0、CTest 94/94、
lint 0、C1〜C15 15/15、Phase4 PASS）である。**当初計画どおりの中間検証を実施した
わけではなく、最終的な統合後の全ゲート検証で品質を確認した**という区別を明記する。

### 11.3 M1 の扱い（変更なし）

M1 は未認定のままとする。30 回の測定（29 PASS / 1 FAIL、最大 144 µs）は §6.7 の
記録をそのまま保持し、20 µs 契約・判定条件・標本数は変更せず、失敗標本も除外しない。
M1 対象コードは今回の統合で変更していないため、今回の統合に起因する回帰とは判断しない。
M1 の契約そのものに関する判断は、引き続き Owner の別件とする。

### 11.4 push・PR と保護事項

- `git push`、PR 作成、PR マージ、`main` への直接変更は実施していない。
- `impl/p0-20261129`（`66b5eec5`）、`opencode.json`、`.openchamber/`、`settings.json`、
  `config/publication_manifest.json`、Phase B 関連、M1 の契約・判定条件は変更していない。
- 既存の stash 1 件と未追跡ファイルは、削除・整理・移動していない。
- 本追記はコミットしておらず、作業ツリーの変更として残している（Owner の確認対象）。
