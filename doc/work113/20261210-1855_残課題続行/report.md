# main 統合残課題の続行 — AudioEngineHarness SegFault の原因確定と修正（2026-12-10 18:55）

- 対象: `C:\VSC_Project\integ\ConvoPeq`、branch `integ/main-20261210`、HEAD `3821c8397ae733147cf798dd13aa979891d97cd6`
- 位置づけ: 前報告 `doc/work113/20261210-main統合残課題解消/report.md` の未達項目のうち、SegFault の原因確定・最小修正・再検証、TSan 5 ターゲットの Stage 1〜3、M1 16B atomic の Issue 分離を行った。commit、push、PR、main へのマージ、Phase B は行っていない。
- 結論: **SegFault の原因は idle mirror publish の stale basis 競合である。製品側に commit 時ガードを実装し、D167 単独ストレスで修正前 18 回目に再現したクラッシュ（0xC0000005）が修正後 200/200 回で再発しないことを確認した。同一条件の CTest 10 連続は 10/10 PASS（各 94/94）で、SegFault の再発も新規ダンプも無い。TSan 5 ターゲットはすべてビルド・実行できた（5/5 実行）。4/5 はクリーンで、`ISRSemanticValidationTests` は ISR semantic 検査に PASS したが、TSan 計装下の M1 latency が max 37 µs となり 20 µs 契約を超過した（非計装の Windows 29/30 は変更なし）。TSan 用のポータビリティ層は `CMakeLists.txt` と `src/tests/tsan/` に SegFault 修正とは別差分で追加した。M1 の 16B atomic は Issue #309 に分離した。**

## 1. 基準と変更の仕分け

開始基準（2026-12-10 18:52:50）は前報告の終了状態と一致した。

| 項目 | 値 |
|---|---|
| branch / HEAD | `integ/main-20261210` / `3821c8397ae733147cf798dd13aa979891d97cd6` |
| staged | 0 件 |
| `git status --short` | 203 行 |
| `git status --short -uall` | 1,543 行 |
| stash | 1 件（前報告から変更なし） |
| AudioEngineHarness.exe SHA256（10 連続時） | `8740c452bed21bd88a8c32d61481ef015cc7ebb4aae9637b818c69b25e4603b8` |
| ISRSemanticValidationTests.exe SHA256（10 連続時） | `29d1d65de10962b015d526b3438262f51b15d91702d24e46a2747e9a7efd7731` |

SegFault 修正は 7 ファイル、73 行追加・25 行削除である（増減の多くはガードを `if (hasOwner)` の内側へ入れた再インデント）。すべて SegFault 修正とその前提（idle mirror の識別）に閉じている。これとは別に、TSan/Linux の 5 ターゲットをビルド・実行するためのポータビリティ差分（`CMakeLists.txt`、`src/tests/tsan/` の shim/stub、`AudioEngine.h` の TSan 専用 atomic 初期化）を追加した。CMake 差分は `diffs/tsan-cmake.diff`、全体は `diffs/tsan-portability.diff` として SegFault 修正の `diffs/segfault-product.diff` から分離した。

| 区分 | ファイル | 内容 |
|---|---|---|
| 製品 | `src/audioengine/RuntimePublishExecutor.h` | idle mirror の commit 時 basis / current ガード（`if (hasOwner)` の内側に配置） |
| 製品 | `src/audioengine/ISRRuntimePublicationCoordinator.h` | `PublishDecisionSnapshot::idleMirror` |
| 製品 | `src/audioengine/AudioEngine.h` | idle mirror フラグの受け渡し（default false） |
| 製品 | `src/audioengine/AudioEngine.Publication.cpp` | Decision snapshot へのフラグ反映 |
| 製品 | `src/audioengine/AudioEngine.Processing.PrepareToPlay.cpp` | pointer 解決前の basis 取得と焼き込み、#2 を idle mirror として指定 |
| 製品 | `src/audioengine/AudioEngine.Transition.cpp` | #6 を idle mirror として指定 |
| 製品 | `src/audioengine/AudioEngine.Processing.ReleaseResources.cpp` | #4 をガード対象外とする注記のみ |
| 診断の撤去 | `src/tests/ISRSemanticValidationTests.cpp` | 前回追加した 175 行の `[M1DIAG]` 診断コードを除去し、HEAD と同一に戻した |

診断用に一時追加した D167 ストレスループとガード無効化スイッチは最終ソースから除去済みである。差分は証跡 `evidence-final/temp-d167-stress.patch` と `evidence-final/removed-m1diag.patch` に残した。`[M1DIAG]`、`TEMPORARY DIAGNOSTIC`、`CONVOPEQ_D167`、`D167-GUARD` が `src/` に残っていないことを `git grep` で確認した。

現在の `git status --short` の modified 15 ファイルは、SegFault 修正 7、HealthySnapshotWorker 関連 3、テスト 2（`C09S7RollbackTests.cpp`、`PublishPipelineIntegrationTests.cpp`）、TSan 用 `CMakeLists.txt` 1、`opencode.json`、旧報告書 1 の合計である。`ISRSemanticValidationTests.cpp` は M1DIAG の除去で HEAD と一致し、modified から外れた。前回の「7 ファイル」や Muse 報告の「6 ソースファイル」、Owner 指示の「テスト3ファイル」を前提にせず、この 15 を現在の実測値とする。これに TSan 用の新規テスト shim/stub 6 ファイル（`src/tests/tsan/`、未追跡）が加わる。未追跡は過去の doc 作業ディレクトリ、本作業の証跡、この 6 ファイルで、stash 1 件は変更していない。

### 1.1 作業前後の Git 状態

| 項目 | 作業開始（18:52:50） | 作業終了時 |
|---|---|---|
| HEAD | `3821c8397ae733147cf798dd13aa979891d97cd6` | 同一（変更なし） |
| branch | `integ/main-20261210` | 同一 |
| staged | 0 件 | 0 件 |
| `git status --short` | 203 行 | 212 行 |
| `git status --short -uall` | 1,543 行 | 1,613 行 |
| stash | 1 件 | 1 件（変更なし） |
| `JUCE/` / `r8brain-free-src/` | 変更なし | 変更なし（`git status` 空） |
| commit / push / PR / main merge | 未実施 | 未実施 |

変更ファイルのハッシュと差分は `evidence-final/git-state.json` と `evidence-final/diffs/` に保存した。`diffs/tsan-cmake.diff` は SegFault 修正の `diffs/segfault-product.diff` と別ファイルである。

## 2. SegFault の原因

### 2.1 確認済みの事実（WER ダンプ）

`%LOCALAPPDATA%\CrashDumps` に残った 3 つの `AudioEngineHarness.exe.<pid>.dmp` は、すべて同じ命令・同じスタックだった。

- クラッシュ: `AudioEngineHarness+0x20dad29`、`mov rcx,qword ptr [rcx+135F8h]`、`rcx = 0x20367C5F080`
- `rcx` は `world->engine.current` が指す `DSPCore*`、`+0x135F8` は `DSPCore::eqState`
- スタック: `CoordinatorLoop::run+0x61` → `AudioEngine::runCoordinatorPhase+0x579` → `driveRetireReclaimFromCoordinator+0x77` → `DSPCore::eqRt`（inline）
- メインスレッドは 3 ダンプとも `testD167ReconfigureKeepsAdmissionOperational+0x2e7` の `sleep_for(500 ms)`（`PublishPipelineIntegrationTests.cpp:749`）の中
- `sizeof(DSPCore)=0x434C00`、`eqState` のオフセット `0x135F8` はシンボルと一致

【確認済み】公開 world の `engine.current` が、解放済みの `DSPCore` を指していた。クラッシュは D167 の reconfigure 直後、`h.stop()` より前の待機中に CoordinatorLoop 側で起きている。

WER の HKCU `LocalDumps` はこの環境では有効にならず、ダンプは `%LOCALAPPDATA%\CrashDumps` のミニダンプだけだった。HKLM への設定は管理者権限が無いため行っていない。procdump のアタッチはレースのタイミングを変え、200 回のストレスでも再現しなかった（後述）。

### 2.2 コード上の経路（静的解析）

`prepareToPlay()` は World から `currentForPublish` / `fadingForPublish` を読み、idle publish #2 を非同期 facade で enqueue する。実際の store swap は CoordinatorLoop 上の `PublishExecutor::executePublish()` で起きる。

再構築（structural rebuild）は同じ `prepareToPlay()` の後半で `submitRebuildIntent()` され、RebuildThread が world を build して commit する。Rebuild の commit は、新しい world を swap した同じ execution tail で旧 DSP を retire する（crossfade 不要時は即時 retire）。したがって次の順序が成立し得る。

1. `prepareToPlay` が旧 world の DSP（例: placeholder P）を読む
2. 先に走っていた rebuild が commit し、D1 を current にして P を retire する
3. idle #2 が古い P を current にした world を commit する
4. CoordinatorLoop が P を `eqRt()` で参照した時点で、P は reclaim 済み

idle #2 は `oldHandle == null` で commit されるため、retire 意図の検証も、新 world の current が live かの検証も無い。`authority.publish()` の monotonicity は sequence の前進だけを見るので、この差し替えを止めない。

### 2.3 再現実験（ガード無効時）

原因を確定するため、D167 のテスト本体を 1 プロセス内で繰り返す一時ループを追加し、`PublishExecutor` のガードだけを環境変数で無効化できるようにした。どちらも最終ソースからは除去済みである。

- ガード有効: 200 回すべて PASS（133.6 秒）。stale idle mirror の棄却は 11 回。すべて `seq=6`、`basis=4`、`lastCommitted=5`、`world->engine.current` と published world の current が不一致だった
- ガード無効: 18 回 PASS の後、19 回目で `0xC0000005`（`rc=-1073741819`、12.2 秒）。直前のログは `[D167-STRESS] iter=17 ok` と、同じ stale 状態の検出行
- procdump をアタッチしたガード無効 run は 200/200 でクラッシュせず、ダンプも出なかった（タイミング依存の再現であることの傍証）

【確認済み】stale idle mirror の commit が、まさにこのクラッシュの引き金である。ガード無効時に最初の stale swap で落ち、ガード有効時は同じ入力で落ちない。

### 2.4 原因の要約

- 製品側か Harness 側か: **製品側**。`PublishExecutor` が、build 後に retire された DSP を current に据える idle mirror を受理していた
- 対象の寿命・所有権: idle mirror は DSP を所有しない（既存 handle の再掲）。既存 DSP の寿命は rebuild の commit tail が管理する。idle mirror の commit がその tail の後に入ると、world だけが古い寿命を参照する
- 同期: build（Message / Rebuild / Timer）と commit・retire（CoordinatorLoop）が別スレッドで、commit の直列化点は CoordinatorLoop の 1 箇所。idle mirror には「build 時点の published world と同じか」を commit 時に確認する仕組みが無かった

### 2.5 A/B の切り分け

【確認済み】クラッシュは D167 の `h.start()` 後の engine が生きている間、`h.stop()` 前の 500 ms sleep 中に起きる。メインスレッドは D167 にあり、CoordinatorLoop はその engine のスレッドである。

- **A（非同期 retire ドレイン × engine 破棄）**: deferred retire / reclaim は、world が指す古い DSP を実際に解放して dangling pointer を露出させる経路である。ただし、world の current を古い DSP に差し替えたのは publish 側であり、retire の完了待ちだけでは防げない。X2 の retire が未完了だからクラッシュした、という説明はダンプと合わない。
- **B（engine 再構築の全域状態）**: X2 の engine はテスト関数の終了で破棄され、D167 は新しい engine を構築する。ダンプの CoordinatorLoop は D167 の engine のもので、X2 の worker / TLS / recorder を参照している証拠は無い。I3 の abandon / 再構築経路は今回のトリガではない。

【考察】残る原因は、D167 の re-prepare が dispatch した in-flight rebuild と、同じ prepare が出す idle publish #2 の交錯である。§2.3 の再現はこの区間で起きており、A/B のどちらかを単独で塞ぐ対策では再発を防げない。

## 3. 修正内容

`PublishExecutor::executePublish()` の swap 前に、idle mirror だけを対象とする 2 条件のガードを置いた。

1. `newWorld->publication.previousSequenceId != getLastCommittedPublicationSequence()` — build 後に commit が成立した
2. `newWorld->engine.current != publishedWorld->engine.current` — producer が pointer を読んだ後に commit が成立した（basis の取り直し窓）

どちらかに該当した idle mirror は `authority.publish()` を呼ばず、world を破棄する。後続の rebuild が正しい world を publish するため、idle mirror の liveness には影響しない。`prepareToPlay` では basis を pointer 解決より前に取得し、world に焼き込む。これで「古い pointer + 新しい basis」の組み合わせも条件 1 で棄却できる。

対象は既存 current を再掲する idle publish #2（`prepareToPlay`）と #6（`publishIdleWorldOnly`）に限定した。#3 は新規 placeholder の所有権を運ぶため、commit 拒否時の CallerDestroy 履行が別途必要であり対象外。#4 は shutdown clear 経路のため対象外とした。

ISR / Realtime への影響:

- 追加した処理は `PublishExecutor`（NonRT の CoordinatorLoop）だけにあり、audio callback / RT 経路の命令・分岐・atomic は変えていない
- 追加した読み取りは `observePublishedWorld()` 1 回と `lastCommitObservedSequence_` 1 回で、どちらも NonRT の atomic load。lock・待機・動的確保は増えていない
- `PublishDecisionSnapshot` に `bool` を 1 つ追加した。trivially copyable / standard layout の static_assert は維持されている
- idle mirror を棄却しても、次の rebuild が world を publish する。AudioThread は従来どおり published world だけを読む

### 3.1 修正案（Owner 確認用の 6 項目）

1. **クラッシュスタックと原因箇所**: `AudioEngineHarness+0x20dad29` の `mov rcx,[rcx+135F8h]`。`CoordinatorLoop::run` → `runCoordinatorPhase` → `driveRetireReclaimFromCoordinator` → `DSPCore::eqRt`。原因箇所は `PublishExecutor::executePublish()` が stale な idle mirror を無条件に swap していた点。
2. **対象オブジェクトの寿命・所有権・同期**: idle mirror は DSP を所有せず、既存 handle を再掲する。DSP の寿命は rebuild の commit tail が管理する。build と commit/retire が別スレッドで、commit の直列化点は CoordinatorLoop の 1 箇所。idle mirror には build 時点との同一性検査が無かった。
3. **製品側か Harness 側か**: 製品側。Harness は D167 で re-prepare を繰り返し、in-flight rebuild と idle publish の交錯を現実的な頻度で起こしているだけで、寿命契約の破りは `PublishExecutor` にある。
4. **修正対象ファイルと具体変更**: `RuntimePublishExecutor.h` に basis / current のガード、`ISRRuntimePublicationCoordinator.h` に `idleMirror` フラグ、`AudioEngine.h` / `AudioEngine.Publication.cpp` にフラグの伝搬、`AudioEngine.Processing.PrepareToPlay.cpp` に basis の先行取得と焼き込み、`AudioEngine.Transition.cpp` に #6 の指定。詳細は §3。
5. **ISR 安全性・Realtime 契約への非影響**: 追加処理は NonRT の `PublishExecutor` のみ。RT 経路の命令・atomic・lock は不変。追加の読み取りは 2 つの atomic load だけで、待機・確保・ロックを増やさない。`PublishDecisionSnapshot` は trivially copyable のまま。
6. **修正後の検証計画**: D167 単独ストレス（ガード有効 / 無効）、同一 CTest 条件の 10 連続、AudioEngineHarness の結果、WER ダンプ再発有無、RES-F と CPU 負荷の分離記録、TSan Stage 1〜3 の独立記録。結果は §4 と §5 に示す。

## 4. 検証

### 4.1 D167 単独ストレス

| 条件 | 回数 | 結果 | stale 棄却 | クラッシュ |
|---|---:|---|---:|---|
| ガード有効 | 200 | 200 PASS（133.6 秒） | 11 | 0 |
| ガード無効 | 200（途中終了） | 18 PASS 後 19 回目で AV | 1（直前） | 1（`0xC0000005`） |
| ガード無効 + procdump | 200 | 200 PASS | 0 | 0 |

ガード有効の 11 回はすべて同じ形（`seq=6 basis=4 last=5`）で、古い current と新しい current の不一致を伴う。クラッシュ再現はこの 1 条件に依存している。

### 4.2 CTest 10 連続

最初の試行は環境負荷の高い時間帯に当たり、`C09S7ProducerContract`、`TailLayerPerfTests`、`C09S7Rollback` の 3 件が失敗した（`pre-run-loaded/run01`）。このうち `C09S7ProducerContract` の `RB-58 A: the hasOwner branch exists` は、ガードを `if (hasOwner && !staleIdleBasis)` と書いたことで構造チェックに掛かったものである。`if (hasOwner)` を残し、その内側にガードを置く形へ直した。`TailLayerPerfTests` と `C09S7Rollback` の RB-52 は wall/cpu 比が 1 前後まで悪化した状態での失敗で、修正とは独立と判断した。この試行は 10 連続に数えていない。

修正後の予備実行は 94/94（297.3 秒）だった。その後に本番の 10 連続を開始した。

条件は前回と同じ `ctest --test-dir build -C Release -j 1 --output-on-failure`。各 run は独立した `CONVOPEQ_APPDATA_DIR` を使った。実行は 2026-12-10 21:35:42 〜 22:52:51（10 run、平均 435 秒）。

| run | 開始–終了 | 所要秒 | rc | 結果 | AudioEngineHarness | CPU負荷%（前 / 後） |
|---:|---|---:|---:|---|---:|---|
| 1 | 21:35:42–21:42:29 | 407 | 0 | 100% (94/94) | PASS 126.73 s | 10–47 / 7–41 |
| 2 | 21:43:00–21:51:25 | 506 | 0 | 100% (94/94) | PASS 130.87 s | 7–27 / 8–16 |
| 3 | 21:51:56–21:59:30 | 453 | 0 | 100% (94/94) | PASS 127.94 s | 5–22 / 12–19 |
| 4 | 22:00:00–22:08:20 | 499 | 0 | 100% (94/94) | PASS 126.95 s | 10–29 / 4–24 |
| 5 | 22:08:50–22:13:28 | 278 | 0 | 100% (94/94) | PASS 126.56 s | 7–43 / 8–13 |
| 6 | 22:13:58–22:23:32 | 574 | 0 | 100% (94/94) | PASS 131.10 s | 5–18 / 5–19 |
| 7 | 22:24:02–22:28:17 | 254 | 0 | 100% (94/94) | PASS 126.90 s | 10–18 / 7–26 |
| 8 | 22:28:48–22:35:42 | 414 | 0 | 100% (94/94) | PASS 126.68 s | 8–24 / 5–18 |
| 9 | 22:36:12–22:45:16 | 544 | 0 | 100% (94/94) | PASS 131.34 s | 10–40 / 8–16 |
| 10 | 22:45:47–22:52:51 | 424 | 0 | 100% (94/94) | PASS 128.70 s | 10–32 / 32–58 |

**10/10 PASS。各回 94/94、AudioEngineHarness は 10/10 PASS（126.56〜131.34 秒）。SegFault は 1 回も再発せず、新規の `AudioEngineHarness*.dmp` も出ていない。TailLayerPerfTests の失敗もこの系列には無い。** 所要時間が 254〜574 秒と大きく振れたのはバックグラウンド負荷の差で、合否には影響しなかった。CPU 負荷は run 前後の 5 秒平均の最小–最大である。

この系列に到達するまでに 2 回の試行を捨てている。1 回目（`pre-run-loaded/`）は RB-58 の構造チェックと負荷による TailLayerPerf/C09S7Rollback の失敗、2 回目（`pre-run-series2/`）は負荷による TailLayerPerf の失敗である。どちらも 10 連続に数えていない。

### 4.3 WER とダンプ

- 実行前の WER 設定: HKCU `LocalDumps\AudioEngineHarness.exe` に `DumpType=2` / `DumpFolder=%TEMP%\opencode\dumps` を作成した。同名 `AudioEngineHarness.exe` の合成クラッシュ試験（`0xC0000005`）でも LocalDumps フォルダに dump は生成されず、`%LOCALAPPDATA%\CrashDumps` にも新規 dump は出なかった。WerSvc は Manual / Stopped で、`Start-Service WerSvc` はアクセス拒否で失敗した。HKLM への設定は管理者権限が無いため行っていない
- 原因確定には、修正前に `%LOCALAPPDATA%\CrashDumps` へ残った 3 つのミニダンプ（13:40:05、14:33:59、18:57:33）を使った。3 件とも同じ命令・同じスタックである
- 修正前の CTest 連続実行で発生した 3 件のクラッシュは、当時の WER ミニダンプで確認した。LocalDumps を有効化した追加の CTest 再現は、HKCU 設定が効かず、HKLM 権限が無いため実施できなかった。代わりに guard-off の D167 ストレスで 18 回目に同じクラッシュを再現した（§4.1）
- 10 連続中の新規 `AudioEngineHarness*.dmp`: **0 件**。`%LOCALAPPDATA%\CrashDumps` に残るのは上記 3 件だけである
- 実行後に有効化・変更した設定は無い

### 4.4 TSan ポータビリティ差分後の Windows 確認

TSan 用の変更は `ENABLE_TSAN` かつ非 MSVC のときだけ有効になる。MSVC のリンク構成・コンパイルオプション・`AudioEngine.h` の atomic 初期化は変えていない。それでも CMake の再構成でバイナリが再生成されたため、10 連続とは別に 1 回の CTest を実行した。

- コマンド: `ctest --test-dir build -C Release -j 1 --output-on-failure`
- 結果: **94/94 PASS（100%、449.87 秒、rc 0）**、AudioEngineHarness は 126.58 秒で PASS。ISREvidenceExporterTests は負荷で 250.32 秒かかったが PASS
- 新規 `AudioEngineHarness*.dmp`: 0 件
- ポータビリティ差分後の SHA256: AudioEngineHarness `bf612bfb55dad76f552e0e756dbec2a4962b46fb21fefecf27c6a8f0d6c38ae7`、ISRSemanticValidationTests `0ef1152092080ccddb091ff9f134feec58f8c67c027b993e1b8aa8cadda6c0d2`
- 10 連続時の SHA256: AudioEngineHarness `8740c452bed21bd88a8c32d61481ef015cc7ebb4aae9637b818c69b25e4603b8`、ISRSemanticValidationTests `29d1d65de10962b015d526b3438262f51b15d91702d24e46a2747e9a7efd7731`

10 連続の判定は 10 連続時のバイナリで実施した。ポータビリティ差分は非 MSVC だけで有効になり、MSVC では `AudioEngine.h` の元の分岐がそのままコンパイルされる。再ビルドでハッシュが変わったため、変更後の 94/94 を別途記録した。詳細は `evidence-final/post-tsan-portability-summary.json` と `post-tsan-portability-ctest.log`。

## 5. TSan 5 ターゲット（Stage 1〜3）

### 5.1 Stage 1: 依存分離だけの確認

リポジトリ外の隔離コピー `/home/user/convopeq-tsan-src` で、`add_dependencies(ISRSemanticValidationTests ConvoPeq)` を外すことを最初の変更とし、4 ターゲットをビルドするために最小限のビルド修正（`ScopedEpochReaderTests` の curl 明示リンク、`-mcx16`、clang の名前解決のための前方宣言など）を足した。この時点ではリポジトリの `CMakeLists.txt` を変更していない。

結果は 4/5 がビルド・実行に成功した。

| ターゲット | ビルド | TSan 実行 |
|---|---|---|
| `ISRRuntimeIdentityTests` | 成功 | rc 0 |
| `ScopedEpochReaderTests` | 成功（`curl` の明示リンクが必要） | T1/T2/T3/T4/T76/T77/T78 PASS |
| `ScopedEpochReaderStructuralTests` | 成功 | PASS |
| `MpscBoundedRingTests` | 成功 | 10 tests / 0 failures |
| `ISRSemanticValidationTests` | **失敗** | 未実行 |

`ISRSemanticValidationTests` の失敗理由はアプリ本体や MKL のリンクだけではない。このターゲットが `AudioEngine.h` / `ThreadAffinityManager.h` / `ISRDSPHandle.h` をコンパイルし、次を要求するためである。

- Windows 型（`DWORD_PTR`、`BYTE`、`DWORD`）と `GetCurrentProcessorNumber`
- `ISRDSPHandle.h` が参照する `DSPHandleRuntime` の前方宣言（clang の名前解決）
- `ISRDSPHandle.cpp` の `std::this_thread` に対する `<thread>` の明示 include
- `std::atomic<DSPHandle>`（16B）の `is_always_lock_free` static_assert を通す `-mcx16`
- `std::atomic<LearnerDispatchAction>` の NSDMI（clang では既定コンストラクタが成立しない）
- `AudioEngine.h` 経由の `mkl.h` と、JUCE GUI モジュール経由の `gtk/gtk.h`

依存分離だけでは 5/5 に届かない。`ISRSemanticValidationTests` の platform 分離（Windows API、MKL、JUCE GUI、clang/MSVC の atomic 初期化）が別作業として必要である。

### 5.2 Stage 2: リポジトリの CMake 差分と現行ソースでの再実行

Stage 2 では、TSan ループの各ターゲットへ `-mcx16` を追加する差分を入れた。`ENABLE_TSAN` ブロックは非 MSVC の `COMPILE_OPTIONS` を空にするため、16B atomic の static_assert を通すフラグをループ内で付け直す必要がある。x86-64 以外では不要なので、`CMAKE_SYSTEM_PROCESSOR` で条件化した。

この時点の差分は SegFault 修正の 7 ファイルとは別ファイルであり、製品修正の差分には混在していない。`/EHsc` / `/utf-8` は TSan ON では既存ブロックが非 MSVC の `COMPILE_OPTIONS` を空にするため、追加の条件化は不要だった。`ENABLE_TSAN` を付けない通常の Linux configure では未条件の指定が残るが、それは TSan 対応とは別の作業である。

現行ソース（SegFault 修正込み）を隔離コピーへ同期し、同じ 4 ターゲットを再ビルド・再実行した。

| ターゲット | ビルド | TSan 実行 |
|---|---|---|
| `ISRRuntimeIdentityTests` | 成功 | rc 0 |
| `ScopedEpochReaderTests` | 成功 | T1/T2/T3/T4/T76/T77/T78 PASS |
| `ScopedEpochReaderStructuralTests` | 成功 | PASS |
| `MpscBoundedRingTests` | 成功 | 10 tests / 0 failures |
| `ISRSemanticValidationTests` | **失敗** | 未実行 |

この時点では 4/5。5 番目は Stage 1 と同じ platform 依存（Windows 型、`GetCurrentProcessorNumber`、`DSPHandleRuntime` の前方宣言、`<thread>`、MKL/IPP、JUCE GUI、clang の atomic 初期化）で止まった。

### 5.3 Stage 3: テスト専用ポータビリティ層と 5/5 実行

`ISRSemanticValidationTests` の platform 分離を、テスト専用の互換層として実装した。製品の Windows 動作は変えない。

- `src/tests/tsan/WindowsCompatShim.h`: Windows 型、`GetCurrentProcessorNumber`、`DSPHandleRuntime` の前方宣言、`<thread>` を TSan ビルドだけに供給する。C の TU では空になる。
- `src/tests/tsan/stubs/`: `mkl.h`、`mkl_vml.h`、`mkl_dfti.h`、`mkl_vsl.h`、`ipp.h` の宣言だけの stub。テストターゲットは MKL/IPP の実装単位をコンパイルしない。
- `CMakeLists.txt`: 非 MSVC では `juce_gui_extra` を外し、`juce_gui_basics` と curl をリンクする。`JuceHeader.h` は `ConvoPeqJuceHeader` カスタムターゲットで生成し、ConvoPeq アプリ本体をビルドしない。`CONVOPEQ_TSAN_PORTABILITY` と shim の force-include は TSan ループ内だけで付ける。
- `AudioEngine.h`: `CONVOPEQ_TSAN_PORTABILITY` のときだけ `lastFailedAction` を明示初期化する。Windows の preprocessor 分岐は元のまま。

現行ソースとリポジトリの CMake で、5 ターゲットを新しいビルドディレクトリ `build-tsan5-repo` にビルドし、実行した。

| ターゲット | ビルド | TSan 実行 |
|---|---|---|
| `ISRRuntimeIdentityTests` | 成功 | rc 0 |
| `ScopedEpochReaderTests` | 成功 | T1/T2/T3/T4/T76/T77/T78 PASS |
| `ScopedEpochReaderStructuralTests` | 成功 | PASS |
| `MpscBoundedRingTests` | 成功 | 10 tests / 0 failures |
| `ISRSemanticValidationTests` | 成功 | rc 0。ISR semantic PASS、M1 latency は **FAIL** |

**5/5 がビルド・実行できた。4/5 はクリーンである。** 5 番目は ISR semantic 検査に PASS したが、TSan 計装下の M1 latency が `n=90 max=37 µs median=5 µs p95=22 µs`（warmup max 6 µs）となり、20 µs 契約を超えた。`n=90` は 100 標本から warmup 10 を除いた測定数であり、標本数は変更していない。これは TSan の計装オーバーヘッドを含む測定であり、非計装の Windows M1（29/30、未認定）とは別物である。M1 の閾値・標本数・warmup・判定条件は変更していない。

substrate の 7 シナリオ競合 0 と陽性対照 rc 66 の証跡は前回のまま維持しており、今回は再実行していない。

## 6. M1 16B atomic

前回 29/30 だった M1 の 20 µs 契約は変更していない。今回、`[M1DIAG]` の診断コードだけを除去し、正式テストは HEAD のまま残した。30 回の再判定は行っていない。

16B atomic の構造と設計選択肢は Issue #309 に分離した。

- <https://github.com/lonewolf-jp/ConvoPeq/issues/309>
- 内容: MSVC 14.52 で `atomic<RecoveryLifecycleWord>` が lock-pool 実装になる理由、1 呼び出し最大 33 回のロック取得、プリエンプションによる待機側スピン増幅、20 µs 契約との関係、分割・8B 再設計・走査削減の選択肢、Realtime 安全性・互換性・実装検証コスト
- 31 µs / 144 µs の原因が 16B atomic であるとは断定していない

## 7. 証跡

- `evidence-segv/dumps/`: 3 つの WER ミニダンプをバイト単位でコピー（`SHA256SUMS.txt` 付き）、`crash-analysis.json` にクラッシュ命令・スタック・障害スレッド・対象オブジェクトを記録
- `evidence-segv/`: 再現スクリプトと `summary.json`（ダンプ本体は `dumps/`）
- `evidence-segv/fulldump/`: procdump ループ（run01–run07 の 7 回、クラッシュ 0。run07 は TailLayerPerf 失敗のため `summary.json` の 6 件には含めず、ログのみ保持）。procdump アタッチが再現を抑止することを確認
- `evidence-final/d167stress-200b.log`: ガード有効 200 回、stale 棄却 11
- `evidence-final/d167stress-guardoff.log`: ガード無効、19 回目で AV
- `evidence-final/d167-race-summary.json`: 上記の集計
- `evidence-final/ctest_10x_final.py` / `summary.json`: 最終 CTest 10 連続
- `evidence-final/diffs/segfault-product.diff`: SegFault 修正 7 ファイルの差分（`AudioEngine.h` の TSan 専用 hunk は除く）
- `evidence-final/diffs/healthy-snapshot-worker.diff`: HealthySnapshotWorker 3 ファイルの既存差分（本修正とは別）
- `evidence-final/diffs/tests.diff`: AudioEngineHarness テスト 2 ファイルの差分
- `evidence-final/diffs/tsan-cmake.diff`: TSan 用 `CMakeLists.txt` 差分（SegFault 修正とは別）
- `evidence-final/diffs/tsan-portability.diff`: TSan 用 CMake、`AudioEngine.h` の TSan hunk、`src/tests/tsan/` の shim/stub をまとめた差分
- `evidence-final/diffs/other.diff`: `opencode.json` と旧報告書の既存差分
- `evidence-tsan/stage1-summary.json`: TSan Stage 1 の結果とログ一覧
- `evidence-tsan/stage2-summary.json` / `stage2-build-4targets.log` / `stage2-run-4targets.log` / `stage2-build-isr-semantic.log`: 現行ソースでの TSan Stage 2（4/5、5 番目の失敗理由）
- `evidence-tsan/stage3-summary.json` / `stage3-build-5targets-repo.log` / `stage3-run-5targets-repo.log`: リポジトリ CMake での TSan Stage 3（5/5 実行、4/5 クリーン、M1 latency は TSan 下で FAIL）
- `evidence-final/build-after-tsan-cmake.log`: TSan 用 `-mcx16` 差分後の Windows 再ビルド
- `evidence-final/build-after-tsan-portability.log`: TSan ポータビリティ差分後の Windows 再ビルド
- `evidence-final/post-cmake-ctest.log` / `post-cmake-summary.json`: `-mcx16` 差分後の CTest 94/94（94 テスト、238.73 秒）
- `evidence-final/post-tsan-portability-ctest.log` / `post-tsan-portability-summary.json`: ポータビリティ差分後の CTest 94/94（94 テスト、449.87 秒、AudioEngineHarness 126.58 秒）
- `evidence-final/removed-m1diag.patch` / `temp-d167-stress-block.cpp.txt`: 除去した診断コード（前者は差分全体、後者は一時ストレスループの本文。`temp-d167-stress.patch` は同ファイルの既存変更も含むため参考扱い）

前報告の証跡 `doc/work113/20261210-main統合残課題解消` は 188 ファイル / 15,963,476 B で、Owner と Muse の独立検証によりローカル／Dropbox のバイト一致が確認済みである。本作業ではこのディレクトリを変更していない。以下に示す今回の作業の証跡は別ディレクトリであり、混同しない。

Dropbox: `/ConvoPeq/work113/20261210-1855_残課題続行` にアップロードし、`files/download` で取得し直した証跡 126 ファイル（メタログの `dropbox_upload.log` / `dropbox_compare.json` を除く）の SHA-256 がローカルと一致した（`dropbox_compare.json`、不一致 0）。

## 8. 未完了・次の一手

- SegFault の原因特定・最小修正・CTest 10/10 は達成した。修正は未コミットで、Owner の確認後に採否を判断する
- TSan は 5/5 ターゲットがビルド・実行できた。4/5 はクリーン、`ISRSemanticValidationTests` は ISR semantic PASS / TSan 下の M1 latency FAIL（max 37 µs）。platform 分離はテスト専用 shim/stub と CMake の非 MSVC 条件で実装し、SegFault 修正とは別差分にした。TSan 下の M1 latency は計装のため参考外とし、非計装 Windows の 29/30 を維持する
- TSan の CMake 差分は `diffs/tsan-cmake.diff`、ポータビリティ全体は `diffs/tsan-portability.diff` として SegFault 修正の `diffs/segfault-product.diff` から分離した。`/EHsc` / `/utf-8` の追加条件化は TSan ON では不要だった（既存の `ENABLE_TSAN` ブロックが非 MSVC の `COMPILE_OPTIONS` を空にするため）
- M1 の 20 µs 再判定は Issue #309 の設計判断後に行う。現状は 29/30 のまま
- 修正の commit / push / PR / main マージ / Phase B は未実施
