# 段階2 — closure evidence 実測化の設計 v3 r5.10

- 作成: 2026-11-26 09:05
- 作業開始時の確認:

| 項目 | 値 |
| --- | --- |
| branch | `impl/per-entry-20261125` |
| HEAD | `0752b808fa41341c4e2a10a8be547484a6881a53` |
| `git status --short` | 設計書 14 件（v3 / v3r3 / v3r4 / v3r5 / v3r5.1 / v3r5.2 / v3r5.3 / v3r5.4 / v3r5.5 / v3r5.6 / v3r5.7 / v3r5.8 / v3r5.9）と本書（未追跡） |
| 既存の設計書 | 削除・移動・上書きしていない（r5.9 は 164,484 B・SHA-256 `584d3b18…` のまま） |
| 保護ツリー | `C:\VSC_Project\ConvoPeq` は読み取りのみ |

- 位置づけ: **設計のみ**。`src/`・`CMakeLists.txt`・テストコード・`.github/scripts` を変更していない。ビルド・CTest・ハーネス・アプリ起動・evidence 生成・verifier 実行・commit/push/PR/merge も行っていない。
- 前版: v3 r5.9（`doc/work113/20261126-0856_b案設計v3r59/report.md`）。本書は r5.9 レビューの残存事項（旧 3 状態の記述、カウンタ説明の精度）を反映する。

## 1. 改訂目的と前提

### 1.1 r3 レビューで指摘された問題

| # | 指摘 | 種別 |
| --- | --- | --- |
| A1 | ticket の保証範囲が T12 の期待と一致しない。Store は「最後に**書き込み成功**した ticket」しか持たないため、B が publish しただけでは A の flush は拒否されない | Blocker |
| A2 | `validateGraph()` が precheck から到達し得るのに、内部で `emitClosureArtifact()` がファイルを書く。r3 の「production では Store のみが書く」が成立しない | Blocker |
| A3 | `generatedAtNs` の検証が無い。consistency verifier は存在と正数を要求する（129-131 行） | Blocker |
| A4 | validator の判定順序が矛盾（奇数 edges と上限超過の優先順位）。反復 DFS の実装粒度も不足 | Important |
| A5 | `noexcept` の flush が mutex lock を `try` の外で行う。lock 失敗時の pending 保全が未定義 | Important |
| A6 | M5 の各反復が `Written` を保証していない | Important |
| A7 | T14 の一時 cwd 変更はプロセス全体に影響する | Important（不承認） |
| A8 | 最新 publish の証跡が無い場合の `measured` の扱いが未定義（A1 と同根） | Blocker の一部 |

### 1.1.1 r4 レビューで指摘された問題（本版で解消）

| # | 指摘 | 種別 |
| --- | --- | --- |
| B1 | ticket 登録が既存の exporter tick より後にあるため、publish B の直後にも A の artifact が `measured=true` と判定される。descriptor 構築の失敗時も最新 publish が `latestIssued` に反映されない | Blocker |
| B2 | `tmpPathForCleanup_` を共有メンバにしたため、並行 writer の catch が別 writer の tmp を削除し得る。`clear()` も mutex の外にある | Blocker |
| I1 | ticket が表す順序が「publish の物理的な成功順」なのか「証跡サブシステムへの登録順」なのか未定義 | Important |
| I2 | T7b は空の `closure_graph.json.tmp` ディレクトリを作るため、事前の `remove` で消えて失敗注入にならない | Important |
| I3 | `generated_at_invalid` を追加したため「既存 consistency verifier と整合」という記述が不正確。verifier は非正も `generated_at_missing` とする | Important |


### 1.1.2 r5 レビューで指摘された問題（本版で解消）

| # | 指摘 | 種別 |
| --- | --- | --- |
| R5-1 | T17 の assess 期待値が `generated_at_missing` / `generated_at_invalid` のままで、§10.4 の「manifest は `generated_at_missing` に統一」と矛盾する | 修正必須 |
| R5-2 | テスト用 root の上書きがプロセス全体で共有され、解除しないと後続テストへ漏れる | 修正必須 |
| R5-3 | `scopeId` が `ClosurePublishRegistration` では `uint32_t`、`PendingClosureEvidence` では `uint64_t` | 修正必須 |
| R5-4 | root 解除後の状態（既定値へ復帰・リポジトリの `evidence/` が無変更・次テストへの非継承）を確認するテストが無い | 追加 |
| R5-5 | `removeTmpBestEffort` の `noexcept` が未定義。後始末が例外を投げると `writeMeasuredLocked noexcept` が崩れる | 条件 |
| R5-6 | `emitEvidenceTickNonRt(false)` の行番号が現物と違う（レビューは 434 行、現物は 459 行） | 表記 |


### 1.1.3 r5.1 レビューで指摘された残存事項（本版で解消）

| # | 指摘 | 種別 |
| --- | --- | --- |
| R6-1 | publish callback の行番号が設計書と現物で一致しない。参照元のリビジョン特定も不明 | 要修正 |
| R6-2 | `ArtifactRootScopeForTest` が exporter の上書きだけを戻し、Engine の `closureEvidenceOutputPath_` を復元しない。Engine が scope より長生きすると古い一時ディレクトリへ書く | 要修正 |
| R6-3 | T21 が `artifactRoot()` の復帰しか見ておらず、Engine 固有の出力先の復元を確認していない | 要修正 |


### 1.1.4 r5.2 レビューで指摘された残存事項（本版で解消）

| # | 指摘 | 種別 |
| --- | --- | --- |
| R7-1 | root 注入が `emitEvidenceTickNonRt` の出力先まで届いていない。`epoch_reclaim_audit.json` と `retire_timeline.json` はリポジトリの `evidence/` に書かれる | Blocker |
| R7-2 | RAII 終了時の flush 完了が保証されない。`flushGuard_` を取れなかった場合でも pending 破棄と root 復元へ進み、進行中の flush と競合し得る | Blocker |
| R7-3 | RAII の構築が `noexcept` なのに、メンバ初期化で `std::filesystem::path` をコピーしている。初期化中の例外は捕捉できず `std::terminate` になる | Important |

R7-1 を調べる過程で、`evidenceRoot` を作る箇所が 4 つあることを確認した（§11.5.1）。r5.2 が差し替えていたのは 2 つだけであり、残り 3 つの artifact は隔離できていなかった。


### 1.1.5 r5.3 レビューで指摘された残存事項（本版で解消）

| # | 指摘 | 種別 |
| --- | --- | --- |
| R8-1 | `emitEvidenceTickNonRt` は root をコピーした後に mutex を解放して I/O するため、切り替え側は書き込み完了を待てない | Blocker |
| R8-2 | publish callback は `evidenceRootSwitching_` を 1 回見るだけで、ticket 登録から pending 格納までの完了を切り替え側へ通知しない | Blocker |
| R8-3 | root 隔離の対象が 6 種類に限られることが明記されておらず、「`current_path()` を書くのは `artifactRoot()` だけ」という記述が残存する直接出力と矛盾する | 要修正 |

R8-1・R8-2 は同じ原因（実行中の処理を数えていない）なので、r5.4 では 1 つのゲートで両方を解く（§11.5.5）。


### 1.1.6 r5.4 レビューで指摘された残存事項（本版で解消）

| # | 指摘 | 種別 |
| --- | --- | --- |
| R9-1 | root 差し替えが 3 つの代入と slot 登録で構成され、途中の例外と `kNoClosureSlot` を見逃す。RAII の構築が例外を投げると `activeFlag()` が立ったまま残る | Blocker |
| R9-2 | gate の各関数を `noexcept` と説明しながら、コード例に `catch` が無い。`leave` の失敗で `active_` が残る場合の扱いも未定義 | Important |
| R9-3 | 「6 種類」が 6 ファイルなのか 6 経路なのか不明確。manifest の経路は複数ファイルを含む | 表現 |
| R9-4 | slot 容量超過と例外注入のテストが無い。`enter` と `noteBegin` の間の保証も固定されていない | 追加 |


### 1.1.7 r5.5 レビューで指摘された残存事項（本版で解消）

| # | 指摘 | 種別 |
| --- | --- | --- |
| R10-1 | 同じ出力 path を再登録したときの slot の扱いが未定義。slot が分かれると G1（巻き戻し防止）が壊れる | Blocker |
| R10-2 | `open()` の失敗が root 差し替えの成功として返る。戻り値の意味が未定義 | Important |
| R10-3 | `noteBegin` 前提の記述が §8.3・§12.1・§14.4・§16 に残っている | 整合性 |


### 1.1.8 r5.6 レビューで指摘された残存事項（本版で解消）

| # | 指摘 | 種別 |
| --- | --- | --- |
| R11-1 | `open()` が `gateFailure_` を計上し、呼出し側も計上するため二重になる。コード例と仕様表が一致しない | 要修正 |
| R11-2 | `open()` の失敗を決定的に再現するテストが無い | 追加 |
| R11-3 | RAII の `valid()` が「3 メンバの差し替え」だけを見ており、gate の再開失敗を成功と誤認する | 要修正 |


### 1.1.9 r5.7 レビューで指摘された残存事項（本版で解消）

| # | 指摘 | 種別 |
| --- | --- | --- |
| R12-1 | `valid()` の失敗経路（`swapped()==true` / `reopened()==false` / `valid()==false`）を直接テストしていない | Important |
| R12-2 | §13.4 の seam 説明が「失敗時は何も変えず false」のままで、再開失敗時に true を返す契約と矛盾する | Minor |


### 1.1.10 r5.8 レビューで指摘された残存事項（本版で解消）

| # | 指摘 | 種別 |
| --- | --- | --- |
| R13-1 | §13.4 の戻り値表が「差し替え前の失敗は gate を再開する」としており、guard 取得失敗（open を呼ばない）と、差し替え前の失敗＋再開失敗を区別していない | 要修正 |
| R13-2 | 差し替え前の失敗と再開失敗が重なる経路のテストが無い | 追加 |


### 1.1.11 r5.9 レビューで指摘された残存事項（本版で解消）

| # | 指摘 | 種別 |
| --- | --- | --- |
| R13-3(1) | §13.4 の seam 一覧と §18 に「3 状態」の記述が残っている | 要修正 |
| R13-3(2) | 5 状態表のカウンタが `rootSwitchFailure` / `slotExhausted` の選択に見える。実装は slot 容量超過で両方を計上する | 要修正 |


### 1.2 前提（現物で確認した事実）

| 事実 | 根拠 |
| --- | --- |
| `engineInstanceId_` は Engine ごとに一意 | `AudioEngine.CtorDtor.cpp:78`、`AudioEngine.h:6209` |
| `publicationSequenceCounter_` は Engine のメンバ | `AudioEngine.h:2644`、採番は `AudioEngine.h:4008` |
| production の publish は `commitRuntimePublication` → CoordinatorLoop → `PublishExecutor::executePublish` → `authority.publish` で、`validatePublicationNonRt` を呼ばない | `RuntimePublishExecutor.h:20-77` |
| `runPublicationPrecheckNonRt` の呼出し元は `RuntimePublicationBridge::validatePublicationNonRt`（`AudioEngine.h:4066`）のみ | `git grep runPublicationPrecheckNonRt` |
| `validatePublicationNonRt` の呼出し元は `AudioEngine.Init.cpp:69`（bootstrap）と `core/RuntimePublicationCoordinator.h:120`（`RuntimePublishAuthority<>`。production に実体が無く tests のみ） | `git grep validatePublicationNonRt`、`git grep RuntimePublishAuthority`（production の生成箇所なし） |
| precheck は active World で `Commit.cpp:316` の `closureGraphWalker_.validateGraph(closure)` に到達する | `Commit.cpp:252-257, 308-320` |
| その `validateGraph` は内部で `emitClosureArtifact` を呼び、`current_path()/evidence/closure_graph.json` を直接書く | `ISRClosureGraphWalker.cpp:20-47` |
| Timer は `emitEvidenceTickNonRt(false)` を 706 行で呼ぶ | `AudioEngine.Timer.cpp:706` |
| publish callback も `emitEvidenceTickNonRt(false)` を呼ぶ（emit は 459 行。関数は 332-460） | `AudioEngine.Commit.cpp:332-460` |
| exporter の `emitEvidenceTickNonRt` 内呼出し | `AudioEngine.Commit.cpp:746` |
| `timerCallback()` は `AudioEngine.h:1330` で宣言され、friend から直接呼べる前例がある | `DeferredPublicationTestAccess.h:304` |
| consistency verifier は `generatedAtNs` の存在と正数を要求 | `.github/scripts/isr-verify-evidence-consistency.ps1:129-131` |
| `emitEvidenceTickNonRt(false)` は `onRuntimePublishedNonRt` の最終文 | `AudioEngine.Commit.cpp:459-460` |
| 終了処理は runtime を持たない publish を行うため topology が 0/0 になる | `ReleaseResources.cpp:217-221`、`RuntimeBuilder.cpp:220-221` |
| `artifactRoot()` は exporter の匿名名前空間の free 関数 | `ISREvidenceExporter.cpp:24-27` |
| `var` は整数を `isInt` / `isInt64`、小数と範囲外を `isDouble` で持つ | `juce_Variant.cpp:555-561`、`juce_JSON.cpp:840-844` |
| production の Engine は 1 個 | `src/MainWindow.h:71` |
| `ISREvidenceExporterTests` は 2 ソース・juce_core/juce_events リンク | `CMakeLists.txt:1520-1544` |

### 1.3 A2 の整理（r3 の記述の訂正）

r3 §8.4 は「`validateGraph` は production では到達せず、test 専用」と書いた。現物の呼出し元を全数確認すると、**`runPublicationPrecheckNonRt` に到達するのは bootstrap（`Init.cpp:69`）と tests 専用の coordinator（`core/RuntimePublicationCoordinator.h:120`）だけ**であり、production の publish 経路（`RuntimePublishExecutor`）は validate を呼ばない。bootstrap World は topology が 0 なので `Commit.cpp:256-257` で早期 return し、`validateGraph` には到達しない。stage-1 の実測で `closure_graph` が placeholder のままだったこととも整合する。

ただし、r3 の表現は「production のコードに precheck が存在し、active World なら 316 行でファイルを書く」という事実を過小に扱っていた。**到達経路の有無にかかわらず、publish 前に artifact を書く経路が残っていること自体が案 (b) の方針と矛盾する**ため、r4 で次の 2 点を実施した（r5 でも維持する）。

1. `ClosureGraphWalker::validateGraph` を**副作用のない検証関数**にする（`emitClosureArtifact` を削除する）。
2. precheck からファイル書き込みを完全に切り離し、`closure_graph.json` の書き込み主体を `ClosureArtifactStore` だけにする。

### 1.4 行番号の参照元（R6-1）

#### 1.4.1 結論

作業ツリー `C:\VSC_Project\integ\ConvoPeq` の `src/audioengine/AudioEngine.Commit.cpp` は、HEAD `0752b808` と**バイト単位で同一**である。

| 確認 | 値 |
| --- | --- |
| `git rev-parse HEAD:src/audioengine/AudioEngine.Commit.cpp` | `461af6af0fe94ba236ed70dc11a4f66ea1cd66e0` |
| `git hash-object src/audioengine/AudioEngine.Commit.cpp` | `461af6af0fe94ba236ed70dc11a4f66ea1cd66e0` |
| 行数（`git cat-file blob` を UTF-8 で読む） | 912 行 |

Git 自身が数える行番号（`git grep -n`）は次のとおり。

```
HEAD:src/audioengine/AudioEngine.Commit.cpp:332:void AudioEngine::onRuntimePublishedNonRt(const RuntimePublishWorld& world) noexcept
HEAD:src/audioengine/AudioEngine.Commit.cpp:459:    emitEvidenceTickNonRt(false);
HEAD:src/audioengine/AudioEngine.Commit.cpp:484:        shutdownRuntime_.markPostStopEnqueue();
HEAD:src/audioengine/AudioEngine.Commit.cpp:688:void AudioEngine::emitEvidenceTickNonRt(bool force) noexcept
HEAD:src/audioengine/AudioEngine.Commit.cpp:699:    const auto evidenceRoot = std::filesystem::current_path() / "evidence";
```

したがって、§6.6.4・§12.1・付録 A の「emit は 459 行」「root は 699 行」は現物と一致している。

#### 1.4.2 レビューの行番号がずれた原因（実測）

レビューで推奨された `git show ... | Select-String` を、この環境の既定設定のまま実行すると、行番号がずれる。`[Console]::OutputEncoding` が `shift_jis` で、`git show` が出力する UTF-8 を復号し損ない、912 行が 742 行になる（日本語コメントが文字化けする）。行が欠けるため、以降の行番号が手前へずれる。

同じコマンドを、復号の設定だけ変えて実行した結果は次のとおり。

| 対象 | 既定（shift_jis） | UTF-8 で復号 | Git 自身（`git grep -n`） |
| --- | --- | --- | --- |
| `onRuntimePublishedNonRt` 開始 | 324 | 332 | 332 |
| `emitEvidenceTickNonRt(false)` | **434** | 459 | 459 |
| `onRuntimePublishedNonRt` 終了 | 435 | 460 | 460 |
| `onRuntimeRetiredNonRt` 開始 | 437 | 462 | 462 |
| `markPostStopEnqueue` | **459** | 484 | 484 |
| `current_path() / "evidence"` | **663** | 699 | 699 |
| `emitEvidenceTickNonRt` の定義 | 652 | 688 | 688 |

レビューの表にあった 434（emit）・459（markPostStopEnqueue）・663（root）は既定設定の値であり、688（定義）は Git 自身の値である。**同じ表に 2 つの復号結果が混在していた**ため、突き合わせが合わなくなっていた。

- 434 行（Git の行番号）は `#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS` ブロック内の `{` である。
- 459 行（Git の行番号）は `emitEvidenceTickNonRt(false);` であり、`markPostStopEnqueue` ではない（484 行）。

#### 1.4.3 再発防止（行番号の検証コマンド）

行番号は、復号を経由しない次のいずれかで確認する。

```powershell
# 1) Git 自身に行番号を数えさせる（推奨）
git grep -n -e 'onRuntimePublishedNonRt' -e 'emitEvidenceTickNonRt' HEAD -- src/audioengine/AudioEngine.Commit.cpp

# 2) 復号を UTF-8 に固定してから pipeline に流す
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
git show HEAD:src/audioengine/AudioEngine.Commit.cpp | Select-String -Pattern 'emitEvidenceTickNonRt'

# 3) ファイルとして書き出して UTF-8 で読む
git cat-file blob HEAD:src/audioengine/AudioEngine.Commit.cpp > tmp\commit_head.cpp
python -c "import io;[print(i+1,l) for i,l in enumerate(io.open('tmp/commit_head.cpp',encoding='utf-8').read().splitlines()) if 'emitEvidenceTickNonRt' in l]"
```

設計書・実装・レビューの行番号は、方式 1 の値に統一する。実装時は行番号ではなく「`onRuntimePublishedNonRt` の最終文」で位置を判断する方針を維持する。


## 2. 前版からの変更点（r3 → r4 → r5 → r5.1 → r5.2 → r5.3）

| # | 前版 | 本版 | 対応する指摘 |
| --- | --- | --- | --- |
| 1 | `lastTicketByPath_` のみ（書き込み成功時更新） | **出力先ごとの slot** に `latestIssued`（publish 時に CAS で最大値更新）と `lastWritten`（書き込み成功時更新）を持たせる | A1・A8 |
| 2 | ticket の保証を「後発 publish で先行 flush を拒否」と記述 | 保証を **G1（巻き戻し防止）** と **G2（最新 publish の証跡だけを measured とする）** に分離して定義 | A1 |
| 3 | `validateGraph` が artifact を書く | `validateGraph` を検証のみにし、`emitClosureArtifact` を削除。書き込みは Store のみ | A2 |
| 4 | `generatedAtNs` の検証なし | `ClosureArtifactExpectation.generatedAtNs` を追加し、`parseAndValidate` と `assess` で検査。理由 `generated_at_missing` / `generated_at_invalid` を追加 | A3 |
| 5 | 上限判定と奇数の関係が不明確、DFS は概要のみ | 判定順を「parity → limits → structure」に固定。反復 DFS のフレーム構造を明記。T6b を 20 入力に拡張 | A4 |
| 6 | flush の mutex を `try` の外で取得 | **flush guard（atomic CAS）＋ inFlight スロット＋次回 flush での回収**。lock 失敗時も pending を失わない。Store の入口は `noexcept` で内部捕捉 | A5 |
| 7 | M5 は置換 1,000 回を測るだけ | 各反復で pending 注入・`Written` 確認・内容一致を検証し、1,000/1,000 でなければ測定を無効とする | A6 |
| 8 | T14 は一時 cwd を使用 | **exporter の root 注入 seam** を使い、cwd を変えない | A7 |
| 9 | T12 の期待が誤り | T12a（書き込み順・Store 直接）・T12b（最新 publish の証跡なし → measured=false）・T12c（後発 flush で回復）に分割 | A1 |
| 10 | ticket を descriptor 構築の後に採番 | **publish 成功直後（既存 emit の前）に採番し `latestIssued` を更新**。descriptor 構築は emit の後 | B1 |
| 11 | `tmpPathForCleanup_`（共有メンバ） | **呼出しローカルの tmp path** に変え、`fileMutex_` 保持中に例外処理する | B2 |
| 12 | ticket =「最新 publish」と記述 | ticket を **「証跡サブシステムが登録した最新の closure 対象 publish」** と定義し、物理的な成功順と区別する | I1 |
| 13 | T7b は空ディレクトリ | **非空ディレクトリ**にして `remove` と open の両方が失敗する状態を作る | I2 |
| 14 | `generated_at_invalid` を manifest の reason に出す | manifest の reason は **`generated_at_missing` に統一**し、内訳は Store のカウンタに持つ | I3 |
| 15 | T17 の assess 期待値が 2 分類のまま | assess も **`generated_at_missing`** を期待し、欠落と非整数・非正の区別はカウンタで確認する | R5-1 |
| 16 | root 上書きの解除が無い | テスト fixture に **RAII（`ArtifactRootScopeForTest`）** を置き、破棄時に root を戻す。r5.3 では process 全体の上書き自体を廃止した | R5-2・R5-4 |
| 17 | `scopeId` が `uint32_t` と `uint64_t` で混在 | **`std::uint64_t` に統一**する（`ClosurePublishRegistration` / `PendingClosureEvidence` / `beginEvidenceScope`） | R5-3 |
| 18 | `removeTmpBestEffort` の `noexcept` が未定義 | **`noexcept` とし、削除は `std::error_code` 版だけを使う** | R5-5 |
| 19 | emit の行番号（434 / 459） | 現物は **459 行**（関数 332-460）。付録 A の表記を修正する | R5-6 |
| 20 | 行番号を既定設定の pipeline で取得 | 復号を固定した 3 方式で再確認し、§1.4 に再現表を置く。以後の行番号は Git の値に統一する | R6-1 |
| 21 | RAII が exporter の上書きだけ復元 | **`ArtifactRootScopeForTest(AudioEngine&, path)`** が Engine の root を保存・復元する。r5.3 で exporter 層の上書きは廃止した | R6-2 |
| 22 | Engine 出力先の参照 API が無い | `closureEvidenceOutputPathForTest()` を追加し、復元値を取れるようにする | R6-2 |
| 23 | T21 が Engine root を見ない | T21 を 2 層の復元確認に変え、T21c（ネスト拒否）を追加する | R6-3 |
| 24 | tick の root が注入対象外 | **root を Engine のメンバにし、`emitEvidenceTickNonRt` の 5 種類の書き込みすべてに同じ root を使う**。exporter は引数で受け取る | R7-1 |
| 25 | root 切り替えと flush の排他が無い | **flush guard → `EvidenceRootGate`** の順で排他し、emit と publish 証跡登録が 0 になるまで待ってから flush・差し替えを行う。取れなければ何も変えずに失敗する（fail-closed） | R7-2・R8-1・R8-2 |
| 26 | RAII 構築の `noexcept` | 構築から `noexcept` を外す（path のコピーが例外を投げ得る）。dtor だけ `noexcept` とし、内部で捕捉する | R7-3 |
| 27 | emit の I/O 完了を待てない | **emit は root を読む前から書き終わるまでゲートを保持**する。切り替え側はゲートを閉じて実行中が 0 になるまで待つ | R8-1 |
| 28 | begin 後の descriptor を待てない | **切り替え側は `noteInFlight` が 0 になるまで待つ**。descriptor は gate を取らずに pending を格納し、完了時に減算する（切り替え側が先に flush する） | R8-2 |
| 29 | root 隔離の範囲が不明確 | **保証範囲を 6 経路に限定**し、対象外の直接出力を一覧化する。S15 を in-scope に限定し、S17 で対象外の増加を検出する | R8-3 |
| 30 | 差し替えの例外安全と slot 失敗 | 新 root と新 path をローカルで作り、slot 登録を先に行い、`kNoClosureSlot` は失敗として扱う。メンバ更新は `swap` だけで行う | R9-1 |
| 31 | gate の例外処理 | 全関数に `catch (...)` を置き、`gateFailure_` と状態を定義する。待ちはすべて timeout 付きで、無限待ちにしない | R9-2 |
| 32 | 「6 種類」の意味 | **6 つの書き込み経路**と定義し、実際のファイル名と T21 の確認対象を対応させる | R9-3 |
| 33 | 同一 path 再登録の slot | `registerPath` は正規化済み path が一致すれば**既存 slot を返す**。カウンタは維持し、`slotCount_` を増やさない | R10-1 |
| 34 | gate 再開失敗と戻り値 | `open()` を bool にし、差し替えの成否と再開の成否を**別々に記録**する。戻り値は「3 メンバを差し替えたか」 | R10-2 |
| 35 | 旧 `noteBegin` の記述 | `enterPublish` / `leavePublish` に統一する | R10-3 |
| 36 | 再開失敗の二重計上 | `open()` は**失敗を返すだけ**にし、`gateFailure` と `reopenFailure` の計上は呼出し側に集約する | R11-1 |
| 37 | open 失敗のテスト | `failNextGateOpenForTest()` を追加し、T21l で fail-closed と回復を固定する | R11-2 |
| 38 | RAII の `valid()` | `valid()` は「差し替え成功かつ再開成功」を要求する。差し替えだけの状態は `swapped()` で別に読む | R11-3 |
| 39 | `valid()` の失敗経路のテスト | T21l に RAII scope の失敗経路（`swapped` / `reopened` / `valid`）と破棄時の回復を追加する | R12-1 |
| 40 | 戻り値の記述 | 差し替え前の失敗 / 差し替え成功・再開失敗 / 両方成功の 3 状態に分けて書く | R12-2 |
| 41 | 差し替え前の失敗と再開失敗 | gate の状態は差し替えの成否と独立に扱う。**5 状態**に分ける（guard 失敗は open を呼ばない） | R13-1 |
| 42 | 失敗経路の重なり | T21l(c) で「slot 登録失敗＋open 失敗」を同時に注入し、false・3 メンバ不変・gate 閉・回復を固定する | R13-2 |
| 43 | 旧「3 状態」の記述 | §13.4 の seam 一覧と §18 を 5 状態に揃える | R13-3(1) |
| 44 | カウンタの説明 | 加算の規則として書く（`slotExhausted` は `rootSwitchFailure` に**追加**される） | R13-3(2) |

## 3. 基本設計方針

維持する:

1. publish 成功後の immutable World から descriptor を構築する。
2. publish callback 内でファイル I/O を行わない。
3. publish の成否・順序・authority・metadata・admission policy を変えない。
4. evidence は publish 成功後に記録し、publish callback の外で flush する。
5. `closure_graph.json` の書き込み主体は `ClosureArtifactStore` に集約する。
6. exporter と writer が同じファイルを独立して書き換えない。
7. stale artifact を今回の run の実測として扱わない。
8. 既存 verifier の条件・閾値・schema 必須キー集合を変更しない。
9. publish 前 validation にも、exporter による descriptor 再構成にも戻さない。

追加する不変条件:

10. **Engine の sequenceId を Engine 外の順序と比較しない**（第7章）。
11. **書き込みの禁止（G1）と鮮度（G2）を分けて実装する**（第7章）。
12. **artifact に書く metadata は所有権を持つ文字列で受け渡す**（第10章）。
13. **closure の書き込み・読み戻し・鮮度判定は Store の同一 mutex の内側で行う**（第11章）。
14. **Timer の flush は emit より前**（第12章）。
15. **publish 前に closure artifact を書く経路を持たない**（第8章）。
16. **ticket の登録は emit より前、descriptor の構築は emit の後**（第7章）。
17. **tmp path は書き込み呼出しのローカル変数**（第9章）。
18. **exporter と tick は同じ `artifactRoot()` を使う**（第11章）。
19. **テスト用の root 上書きは RAII で解除する**（第11章）。
20. **ticket の順序は `acquireEvidenceTicket()` の発行順であり、物理的な publish 完了順を主張しない**（第7章）。
21. **`scopeId` は `std::uint64_t` で統一する**（第6章）。
22. **evidence root の所有者は Engine 1 つ**。process 全体の可変な上書きを持たない（第11章）。
23. **root の切り替えは flush guard と `EvidenceRootGate` の内側でだけ行う**（第11章）。
24. **テスト用 RAII の構築は `noexcept` にしない**（第11章）。
25. **root を読む・書く区間は `EvidenceRootGate` で排他する**（第11章）。
26. **切り替えは「新規受付を閉じる → 実行中が 0 → flush → 空を確認 → 差し替え」の順で行う**（第11章）。
27. **root 隔離の保証範囲は evidence tick の 6 経路**とする（第11章）。
28. **差し替えはローカルで組み立て、slot 登録に成功したときだけ `swap` で確定する**（第11章）。
29. **gate の失敗で無限待ちにしない**（待ちはすべて timeout 付き。第11章）。
30. **同じ path は同じ slot**。再登録でカウンタも `slotCount_` も変えない（第7章）。
31. **戻り値は状態遷移の成否**。gate の再開は別のカウンタで記録する（第11章）。
32. **失敗の計上は観測した側が 1 回だけ行う**（第11章）。
33. **テスト用 RAII の `valid()` は差し替えと再開の両方を要求する**（第11章）。
34. **`setEvidenceRootForTest` の戻り値と gate の状態は独立に記述する**（第11章・第13章）。
35. **guard 取得失敗では `open()` を呼ばない**（gate は閉じていない）。

## 4. 全体データフロー

```
[CoordinatorLoop]  onRuntimePublishedNonRt
publish 成功
  ├─ 既存処理（監査・state 遷移・metrics・mirror 同期）
  ├─ noteClosurePublishBeginNonRt(world)              ← 新規。emit より前
  │    ├─ enabled でなければ ticket 0（登録なし）
  │    ├─ closure topology が空なら ticket 0（登録なし・§7.11）
  │    ├─ ticket = acquireEvidenceTicket()
  │    ├─ store.notePublishedTicket(slot, ticket)      ← relaxed CAS のみ
  │    └─ return { ticket, scopeId }
  ├─ emitEvidenceTickNonRt(false)                      ← 既存（459 行・位置不変）
  │    └─ exporter: closure は snapshot で評価
  │         artifact.publishTicket < latestIssued → measured=false
  └─ noteClosureEvidenceDescriptorNonRt(world, reg)    ← 新規。末尾
       ├─ descriptor 構築（例外は握る。失敗しても latestIssued は進んだまま）
       └─ pending へ move（ticket と scope は reg の値）

                                            [MessageThread]
                                            timerCallback (100 ms)
                                              ├─ flushClosureEvidenceNonRt(false)
                                              │    ├─ guard CAS / engine mutex
                                              │    ├─ inFlight 回収
                                              │    ├─ pending を inFlight へ swap
                                              │    ├─ validate（no-alloc）
                                              │    ├─ render JSON（walker・純粋）
                                              │    ├─ store.writeMeasured(...)  ← file mutex
                                              │    └─ 後処理（Written / Skipped / 復元）
                                              └─ emitEvidenceTickNonRt(false)
                                                   └─ exporter: inspectAndEnsurePlaceholder

releaseResources: 223 で空 topology の publish → 237 join → 238 force flush → 422/896/994 emit(true)
~AudioEngine: 189 stopTimer → 198 join → 199 force flush → …
MainApplication: 288 live export → 314 mainWindow.reset()（dtor 完了）→ 343 最終 export
```

`emitEvidenceTickNonRt` が `evidenceRoot` に書くものは 5 種類ある。r5.3 では、すべてが Engine の `evidenceRoot_` から同じ root を受け取る。

| # | artifact | 書き手 |
| --- | --- | --- |
| 1 | `epoch_reclaim_audit.json` | `AudioEngine.Commit.cpp`（tick 内で直接） |
| 2 | `retire_timeline.json` | `worldAuthority_.lifetime().emitRetireTimeline` |
| 3 | manifest と全 artifact（`closure_graph.json` を含む） | `EvidenceExporter::exportEvidence(root)` |
| 4 | `world_lifecycle_audit.json` | `WorldLifecycleAudit::tryDumpPeriodic(root)` |
| 5 | `world_retirement_telemetry.json` | `AudioEngine.Commit.cpp`（tick 内で直接） |



| 段階 | スレッド | 確保 | 例外 | I/O |
| --- | --- | --- | --- | --- |
| begin（ticket / slot） | CoordinatorLoop | 無し | 無し（atomic のみ） | 無し |
| build（descriptor） | CoordinatorLoop | 最大 4 回 | `bad_alloc` を捕捉 | 無し |
| pending への格納 | CoordinatorLoop | 無し | lock 失敗を捕捉 | 無し |
| flush（validate） | MessageThread / shutdown | 無し | 無し | 無し |
| flush（render） | 同上 | 有り | 捕捉 | 無し |
| flush（write） | 同上 | 有り | Store 内で捕捉 | 有り |
| exporter（snapshot） | MessageThread | 有り | Store 内で捕捉 | 読み（必要なら placeholder） |

## 5. no-allocation validator

### 5.1 API

```cpp
// ISRClosure.h（追加。既存 ClosureValidator は変更しない）
enum class ClosureValidationStatus : std::uint8_t
{
    Valid = 0,
    Invalid,          // 構造的に不正（上限内、または edges が奇数）
    TooManyNodes,     // nodes のみ上限超過
    TooManyEdges,     // edge pair のみ上限超過
    TooLarge          // nodes と edge pair の両方が上限超過
};

struct ClosureValidationResult
{
    ClosureValidationStatus status = ClosureValidationStatus::Invalid;
    std::uint32_t nodeCount = 0;
    std::uint32_t edgeElementCount = 0;   // edges.size()（生の要素数）
    std::uint32_t edgePairCount = 0;      // edges.size() / 2
    const char* reason = "";
};

inline constexpr std::size_t kClosureEvidenceMaxNodes = 8;
inline constexpr std::size_t kClosureEvidenceMaxEdgePairs = 16;

[[nodiscard]] ClosureValidationResult
validateClosureGraphNoAlloc (const PayloadClosureDescriptor& closure) noexcept;
```

### 5.2 判定順（優先順位を固定する）

| 順 | 条件 | status |
| --- | --- | --- |
| 1 | `edges.size() % 2 != 0` | `Invalid`（奇数は構造不正。上限より優先） |
| 2 | `nodes.size() > 8 && edgePairCount > 16` | `TooLarge` |
| 3 | `nodes.size() > 8` | `TooManyNodes` |
| 4 | `edgePairCount > 16` | `TooManyEdges` |
| 5 | 構造検査（既存 validator と同じ順: `closureId==0` → nodes 空 → node 属性 → nodeId 重複 → `externalMutableDependencies!=0` → edge 端点 → 閉路） | `Valid` / `Invalid` |

- `edges.size() == 35` は手順 1 で `Invalid` になる（pair 数 17 の上限超過より優先）。「奇数は構造不正」を上限より先に置くことで、r3 の矛盾を解消する。
- 上限超過は「構造を検査していない」ことを意味する。`TooMany*` / `TooLarge` は `Valid` でも `Invalid` でもない第 3 の結果として扱う。
- `edgeElementCount` と `edgePairCount` の両方を返し、ログで区別できるようにする。

### 5.3 反復 DFS（3 色・明示スタック）

```cpp
constexpr std::size_t kN = kClosureEvidenceMaxNodes;

std::uint32_t ids[kN] {};                       // nodeId
std::uint8_t  color[kN] {};                     // 0=White, 1=Gray, 2=Black
std::uint32_t edgeFromIdx[kMaxEdgePairs] {};    // 添字へ写像済み
std::uint32_t edgeToIdx[kMaxEdgePairs] {};

struct Frame { std::uint32_t index; std::uint32_t nextEdge; };
Frame stack[kN] {};

// 1) ids[] と edgeFromIdx / edgeToIdx を作る（nodeId → index の写像は線形探索）
// 2) 各開始点について
for (std::uint32_t start = 0; start < n; ++start)
{
    if (color[start] != 0)
        continue;

    std::uint32_t sp = 0;
    stack[sp++] = Frame { start, 0 };
    color[start] = 1;

    while (sp > 0)
    {
        const std::uint32_t top = sp - 1;

        // この node の out-edge をすべて調べ終えたら黒にして戻る
        if (stack[top].nextEdge >= edgePairCount)
        {
            color[stack[top].index] = 2;
            --sp;
            continue;
        }

        const std::uint32_t pair = stack[top].nextEdge++;
        if (edgeFromIdx[pair] != stack[top].index)
            continue;                            // この node の out-edge ではない

        const std::uint32_t to = edgeToIdx[pair];
        if (color[to] == 1)
            return { Invalid, ..., "cycle" };    // Gray へ戻る edge = 閉路
        if (color[to] == 0)
        {
            color[to] = 1;
            stack[sp++] = Frame { to, 0 };       // 子の探索位置は 0 から
        }
    }
}
```

- `edgeFromIdx` / `edgeToIdx` は `ids[]` の添字へ写像した固定配列（最大 16 pair）。
- 各フレームは「次に調べる edge pair の位置」を持つ。子へ降りた後も親の位置が残るため、戻ったときに続きから探索できる。
- フレームは「次に調べる edge pair の位置」を保持する。これがないと再帰 DFS の探索位置を再現できない。
- スタック深さは最大 8、走査は最大 8 node × 16 pair。
- 再帰呼出しを使わない。`std::function` を作らない。

### 5.4 実装制約

| 制約 | 実装方法 |
| --- | --- |
| 動的確保なし | 固定長配列のみ |
| 再帰なし | §5.3 の明示スタック |
| `noexcept` | 例外を投げ得る操作を書かない |
| bounded | node 8、pair 16 の固定上限 |
| スタック | 合計 512 B 以下（`ids[8]` 32 B、`color[8]` 8 B、`edgeFrom/edgeTo[16]` 128 B、`stack[8]` 各 8 B = 64 B、ほか） |
| 呼出し位置 | flush（MessageThread / shutdown）のみ。RT 経路と publish callback から呼ばない |
| 規約 | atomic dot-call 規約に従う（この関数は atomic を使わない） |

### 5.5 上限超過の扱い

| status | artifact | pending | カウンタ |
| --- | --- | --- | --- |
| `Valid` / `Invalid` | 書く（`status=valid` / `invalid`） | 消費 | 成功 |
| `TooManyNodes` / `TooManyEdges` / `TooLarge` | 書かない | 復元 | `validationUnsupported` +1 |

builder の出力は最大 3 node / 2 pair なので上限超過は到達しない。到達した場合は「検証していない」ため `invalid` と偽らずに書かない。

### 5.6 等価性テストの範囲（T6b / T6c）

| 入力 | 既存 validator | 新 validator | 比較 |
| --- | --- | --- | --- |
| 上限内 | 判定する | 判定する | `Valid` か否かの一致を要求 |
| 上限超過 | 判定する（上限なし） | `TooMany*` / `TooLarge` | 比較しない（T6c で分類のみ） |

T6b の 20 入力:

1. 正常（active のみ）
2. 正常（active + fading）
3. 正常（active + fading + transition）
4. 非連結（2 コンポーネント）
5. 複数経路（diamond: 1→2, 1→3, 2→4, 3→4）
6. 重複 edge（1→2 を 2 回）
7. 交差 edge（1→2, 3→4 で 4 ノード）
8. 自己ループ
9. 2 node の閉路
10. 3 node の閉路
11. `closureId = 0`
12. nodes 空
13. edges 奇数（3 要素）
14. nodeId 重複
15. node 属性 0（kind）
16. node 属性 0（allocator）
17. `externalMutableDependencies = 1`
18. dangling edge（存在しない node への edge）
19. node 8 個の一直線（上限内の最大）
20. edge pair 16 本の上限内グラフ

T6c の 5 入力: nodes 9 / edge pair 17 / 両方超過 / edges 35 要素（奇数・pair 17）/ 上限内正常。

## 6. pending と flush の状態管理（例外安全性を含む）

### 6.1 状態

```cpp
// AudioEngine.h（private）
struct PendingClosureEvidence
{
    bool present = false;
    std::uint64_t sequenceId = 0;      // Engine 内の publication.sequenceId（Engine 内比較専用）
    std::uint64_t generation = 0;
    std::uint32_t closureId = 0;
    std::uint64_t ticket = 0;          // プロセス全体の書き込み順序（第7章）
    std::uint64_t scopeId = 0;         // 記録時の evidence scope（第10章）
    convo::isr::PayloadClosureDescriptor descriptor {};
};

std::mutex closureEvidenceMutex_;
std::atomic<bool> closureEvidenceFlushGuard_ { false };   // 同時 flush の排除
PendingClosureEvidence closureEvidencePending_ {};        // note が書き、flush が読む
PendingClosureEvidence closureEvidenceInFlight_ {};       // flush guard 保持中だけ触る
bool closureEvidenceInFlightActive_ = false;              // 同上（mutex 内で読み書き）
std::int64_t closureEvidenceLastFlushTicks_ = 0;
std::filesystem::path closureEvidenceOutputPath_ {};
std::uint32_t closureEvidenceSlot_ = convo::isr::kNoClosureSlot;
std::filesystem::path evidenceRoot_ {};            // この Engine の evidence root
EvidenceRootGate evidenceRootGate_;                // emit 実行と publish 証跡登録を数える（§11.5.5）
std::atomic<std::uint64_t> closureEvidenceRootSwitchFailureCount_ { 0 };
std::atomic<std::uint64_t> closureEvidenceSlotExhaustedCount_ { 0 };
std::atomic<std::uint64_t> closureEvidenceReopenFailureCount_ { 0 };
```


- `present` と validation 結果を混同しない。validation は flush のたびに計算する。
- `sequenceId` は同じ Engine の pending 同士の比較にだけ使う。
- `ticket` は Engine をまたぐ唯一の順序キーである。
- `inFlight_` が「書き込み中の descriptor」を保持する。ローカル変数に持たないため、2 回目の lock が失敗しても pending を失わない。
- `evidenceRoot_` は Engine ごとの root。`closureEvidenceOutputPath_` は `evidenceRoot_ / "closure_graph.json"` として導出し、**flush guard を保持している間だけ**書き換える（flush は guard 保持中に読む）。
- `evidenceRoot_` を読む処理（emit）と書く処理（`setEvidenceRootForTest`）は `evidenceRootGate_` で排他する。gate は「実行中の数」を持ち、切り替え側は 0 になるまで待つ。

### 6.2 lock の失敗を許容する取得

```cpp
bool AudioEngine::lockClosureEvidence() noexcept
{
    try { closureEvidenceMutex_.lock(); return true; }
    catch (...) { return false; }               // std::system_error を含む
}
// unlock は noexcept（libstdc++/MSVC の unlock は例外を投げない）
```

### 6.3 flush 本体

```cpp
void AudioEngine::flushClosureEvidenceNonRt (bool force) noexcept
{
    bool expected = false;
    if (! convo::compareExchangeAtomic (closureEvidenceFlushGuard_, expected, true,
                                        std::memory_order_acq_rel, std::memory_order_acquire))
        return;                                  // 別スレッドが flush 中
    FlushGuardRelease guardRelease { *this };    // dtor: publishAtomic(false, release)

    // (1) 1 回目の lock。失敗しても pending / inFlight は無傷
    if (! lockClosureEvidence())
    {
        convo::fetchAddAtomic (closureEvidenceLockFailureCount_, std::uint64_t { 1 },
                               std::memory_order_relaxed);
        return;
    }

    // (2) 前回の inFlight を回収する（2 回目の lock が失敗した場合の保険）
    if (closureEvidenceInFlightActive_)
    {
        if (! closureEvidencePending_.present
            || closureEvidencePending_.sequenceId <= closureEvidenceInFlight_.sequenceId)
        {
            swap (closureEvidencePending_, closureEvidenceInFlight_);
            closureEvidencePending_.present = true;
        }
        closureEvidenceInFlight_ = PendingClosureEvidence {};
        closureEvidenceInFlightActive_ = false;
    }

    if (! closureEvidencePending_.present)
    {
        closureEvidenceMutex_.unlock();
        return;
    }

    if (! force)
    {
        const auto now = juce::Time::getHighResolutionTicks();
        if (closureEvidenceLastFlushTicks_ != 0
            && (now - closureEvidenceLastFlushTicks_)
                   < juce::Time::secondsToHighResolutionTicks (1.0))
        {
            closureEvidenceMutex_.unlock();
            return;
        }
        closureEvidenceLastFlushTicks_ = now;
    }
    else
    {
        closureEvidenceLastFlushTicks_ = juce::Time::getHighResolutionTicks();
    }

    swap (closureEvidenceInFlight_, closureEvidencePending_);
    closureEvidenceInFlightActive_ = true;
    closureEvidenceMutex_.unlock();

    // (3) lock 無し。inFlight_ は guard が守る。出力先は guard 保持中に読む
    const std::filesystem::path outputPathCopy = closureEvidenceOutputPath_;
    convo::isr::ClosureWriteOutcome outcome = convo::isr::ClosureWriteOutcome::Failed;
    const auto validation = convo::isr::validateClosureGraphNoAlloc (closureEvidenceInFlight_.descriptor);
    if (validation.status == convo::isr::ClosureValidationStatus::Valid
        || validation.status == convo::isr::ClosureValidationStatus::Invalid)
    {
        outcome = writeClosureEvidence (closureEvidenceInFlight_, validation, outputPathCopy);   // noexcept
    }
    else
    {
        convo::fetchAddAtomic (closureEvidenceValidationUnsupportedCount_, std::uint64_t { 1 },
                               std::memory_order_relaxed);
    }

    // (4) 2 回目の lock。失敗しても inFlight は残り、次回の (2) が回収する
    if (! lockClosureEvidence())
    {
        convo::fetchAddAtomic (closureEvidenceLockFailureCount_, std::uint64_t { 1 },
                               std::memory_order_relaxed);
        return;
    }

    if (outcome == convo::isr::ClosureWriteOutcome::Written
        || outcome == convo::isr::ClosureWriteOutcome::SkippedByNewerTicket)
    {
        closureEvidenceInFlight_ = PendingClosureEvidence {};
        closureEvidenceInFlightActive_ = false;
    }
    else
    {
        const bool newerPendingExists = closureEvidencePending_.present
                                     && closureEvidencePending_.sequenceId
                                            > closureEvidenceInFlight_.sequenceId;
        if (newerPendingExists)
        {
            closureEvidenceInFlight_ = PendingClosureEvidence {};
            closureEvidenceInFlightActive_ = false;
            convo::fetchAddAtomic (closureEvidenceRestoreSkippedCount_, std::uint64_t { 1 },
                                   std::memory_order_relaxed);
        }
        else
        {
            swap (closureEvidencePending_, closureEvidenceInFlight_);
            closureEvidencePending_.present = true;
            closureEvidenceInFlight_ = PendingClosureEvidence {};
            closureEvidenceInFlightActive_ = false;
            convo::fetchAddAtomic (closureEvidenceRestoreCount_, std::uint64_t { 1 },
                                   std::memory_order_relaxed);
        }
    }

    closureEvidenceMutex_.unlock();
}
```

### 6.4 例外・lock 失敗の扱い（指摘 A5）

| 事象 | 状態 | 次の動作 |
| --- | --- | --- |
| 1 回目の lock 失敗 | pending も inFlight も未変更 | 次の flush がそのまま再試行する |
| inFlight 回収中の例外なし（lock 内は swap のみ） | — | — |
| 書き込み中の例外 | Store が内部で捕捉し `Failed` を返す | 復元経路に入る |
| 2 回目の lock 失敗 | inFlight に descriptor が残る | 次の flush の (2) が pending へ戻す（より新しい pending があれば捨てる） |
| 2 回目の lock 成功・復元 | pending に戻る | 次の flush が再試行する |
| `note` の lock 失敗 | pending は変更しない | その publish の証跡は残らない（カウンタ +1） |

- `flushGuard_` により flush は 1 本だけになる。`inFlight_` は guard 保持中だけ触るため、lock 無しで読み書きしても競合しない。
- `noexcept` 関数から例外は出ない（lock は try/catch、Store は noexcept、render は try/catch）。
- **pending を失う経路が無い**: 状態はメンバ（pending / inFlight）にあり、ローカル変数へ移さない。
- flush 本体は `flushClosureEvidenceLocked(bool force)`（**guard 保持前提**）に分離する。`flushClosureEvidenceNonRt` は guard を取ってから呼び、`setEvidenceRootForTest` も guard を保持したまま同じ関数を呼ぶ（§11.5.3）。inFlight の回収（(2)）もこの関数の先頭にあるため、root 切り替えの前に必ず実行される。
- 2 回目の lock が失敗したまま次の flush が呼ばれない場合（dtor の 1 回だけだった場合）、inFlight の証跡は書かれない。この場合は `lockFailure` カウンタに残り、artifact は前回の内容のままである。
- guard の取得は `tryAcquireClosureFlushGuard(timeout)` にまとめる（既定は 1 回だけ試す非待機。root 切り替えだけは timeout 付きで再試行する。§11.5.3）。`FlushGuardRelease` は §6.3 と同じ RAII を使う。

### 6.5 交錯ケース

| # | 事象 | 結果 |
| --- | --- | --- |
| 1 | publish A → flush A 成功 | artifact = A。pending / inFlight 空 |
| 2 | publish A → flush A 失敗 | pending A に復元。次の flush で再試行 |
| 3 | flush A 実行中に publish B | pending B。flush A 成功なら artifact = A、B は次回 |
| 4 | flush A 失敗 → pending B | A を捨てる（`restoreSkipped`）。次は B |
| 5 | publish A → publish B → flush | B のみ。A は `pendingOverwrite` |
| 6 | 2 つの Engine が同じ出力先へ書く | `lastWritten` で巻き戻しを防ぎ、`latestIssued` で鮮度を判定（第7章） |
| 7 | 2 つの Engine が別の出力先へ書く | slot が別で互いに干渉しない |
| 8 | flush と exporter が同時 | Store の `fileMutex_` で直列化 |
| 9 | 2 回目の lock 失敗 | inFlight に残り、次回回収 |
| 10 | teardown の force flush と timer の flush | guard で同時実行を防ぎ、force は間引きを無視 |

### 6.6 publish 成功時の 2 段階処理（B1 対応）

r4 は descriptor の構築・ticket 採番・pending 格納を 1 つの関数で行い、それを既存の `emitEvidenceTickNonRt(false)`（`AudioEngine.Commit.cpp:459`。関数の最終文）の後に置いていた。この順序には 2 つの問題がある。

1. publish B の直後に走る exporter は B の ticket を知らないため、A の artifact を `measured=true` と判定する。
2. descriptor の構築が例外または空になった場合、B の publish が `latestIssued` に反映されず、A の artifact が `measured=true` のまま残る。

r5 では登録（軽い・確保なし）と構築（重い・確保あり）を分ける。

#### 6.6.1 登録（emit より前）

```cpp
struct ClosurePublishRegistration
{
    std::uint64_t ticket = 0;      // 0 = 登録なし
    std::uint64_t scopeId = 0;     // scope は uint64（R5-3）
    bool counted = false;          // noteInFlight を +1 した（descriptor で -1 する）
};

ClosurePublishRegistration
AudioEngine::noteClosurePublishBeginNonRt (const RuntimePublishWorld& world) noexcept
{
    if (! convo::consumeAtomic (closureEvidenceEnabled_, std::memory_order_relaxed))
        return {};

    // root 切り替えと排他する。active_ と noteInFlight_ を 1 回の区間で立てる
    if (! evidenceRootGate_.enterPublish())
        return {};

    PublishGateLeave gateLeave { evidenceRootGate_ };   // 早期 return でも active_ を戻す

    const bool hasClosureTopology = (world.topology.runtimeUuid != 0u
                                     || world.topology.fadingRuntimeUuid != 0u);
    if (! hasClosureTopology)
    {
        convo::fetchAddAtomic (closureEvidenceEmptyTopologyPublishCount_, std::uint64_t { 1 },
                               std::memory_order_relaxed);
        return {};                                  // §7.11
    }

    const std::uint64_t ticket = convo::isr::acquireEvidenceTicket();
    convo::isr::ClosureArtifactStore::instance()
        .notePublishedTicket (closureEvidenceSlot_, ticket);      // relaxed CAS のみ

    ClosurePublishRegistration reg;
    reg.ticket = ticket;
    reg.scopeId = convo::isr::currentEvidenceScopeId();
    reg.counted = true;
    return reg;
}
```

- 確保もロック（Store）も I/O もしない。CoordinatorLoop 上で完結する。
- `enterPublish` は `active_` と `noteInFlight_` を同じ mutex 区間で立てる（§11.5.5）。これにより「閉じた後に `noteInFlight` が増える」経路が無く、begin の途中で drain が完了することもない。
- `ticket == 0` は「登録なし」を表す。`acquireEvidenceTicket()` は 1 から採番する。

#### 6.6.2 構築と pending 格納（emit の後）

```cpp
void AudioEngine::noteClosureEvidenceDescriptorNonRt (const RuntimePublishWorld& world,
                                                      ClosurePublishRegistration reg) noexcept
{
    NoteEnd noteEnd { *this, reg.counted };         // 早期 return・例外でも減算する

    if (reg.ticket == 0)
        return;

    try
    {
        auto descriptor = buildClosureDescriptorFromWorld (world);
        if (descriptor.nodes.empty())
        {
            convo::fetchAddAtomic (closureEvidenceEmptyDescriptorCount_, std::uint64_t { 1 },
                                   std::memory_order_relaxed);
            return;
        }

        if (! lockClosureEvidence())
        {
            convo::fetchAddAtomic (closureEvidenceLockFailureCount_, std::uint64_t { 1 },
                                   std::memory_order_relaxed);
            return;
        }

        if (closureEvidencePending_.present)
            convo::isr::ClosureArtifactStore::instance().recordPendingOverwrite();

        closureEvidencePending_.descriptor = std::move (descriptor);
        closureEvidencePending_.generation = world.generation;
        closureEvidencePending_.sequenceId = world.publication.sequenceId;
        closureEvidencePending_.closureId = closureEvidencePending_.descriptor.closureId;
        closureEvidencePending_.ticket = reg.ticket;
        closureEvidencePending_.scopeId = reg.scopeId;
        closureEvidencePending_.present = true;

        closureEvidenceMutex_.unlock();
    }
    catch (...)
    {
        convo::fetchAddAtomic (closureEvidenceBuildFailureCount_, std::uint64_t { 1 },
                               std::memory_order_relaxed);
    }
}
```

- **descriptor は gate を取らない**。切り替え側は `noteInFlight` が 0 になるまで待つため、この格納は必ず切り替え前の flush に間に合う。gate を取ると、閉じられた後に格納できず証跡を落とす経路ができる。
- `NoteEnd` は `reg.counted` が真のときだけ減算する（登録しなかった publish で数え違えない）。


#### 6.6.3 失敗時の状態

| 事象 | `latestIssued` | pending | 次の flush | manifest |
| --- | --- | --- | --- | --- |
| 登録しない（`enabled=false`） | 不変 | 無し | 何もしない | 直前の判定のまま（計測専用モード） |
| 登録しない（closure topology が空） | 不変 | 無し | 何もしない | 直前の artifact を維持（§7.11） |
| 登録あり・構築成功 | 進む | 更新 | 書く | 一致すれば `measured=true` |
| 登録あり・構築が例外 | 進む | 無し | 何もしない | `measured=false`（`publish_ticket_mismatch`） |
| 登録あり・descriptor が空 | 進む | 無し | 何もしない | 同上 |
| 登録あり・pending の lock 失敗 | 進む | 無し | 何もしない | 同上 |
| 登録あり・切り替えが開始済み（begin 後 descriptor 前） | 進む | 更新 | 切り替え側が drain してから flush する | 旧 root に書かれ、新 root には現れない |

「構築に失敗したら古い artifact を最新とみなす」経路は無い。

#### 6.6.4 呼出し位置

```cpp
// AudioEngine.Commit.cpp の 459 行の直前
const auto closureReg = noteClosurePublishBeginNonRt (world);

emitEvidenceTickNonRt (false);                             // 既存。位置を変えない

noteClosureEvidenceDescriptorNonRt (world, closureReg);    // 関数の末尾
```

- `onRuntimePublishedNonRt` のシグネチャ文字列と、`emitEvidenceTickNonRt` の呼出し位置は変えない。
- emit の内側の exporter は登録済みの `latestIssued` を同じスレッドで読む（program order で可視）。
- 登録と構築の間に別の publish が割り込んでも、ticket は登録時の値を使う。

#### 6.6.5 書き込みヘルパー

```cpp
convo::isr::ClosureWriteOutcome
AudioEngine::writeClosureEvidence (const PendingClosureEvidence& pending,
                                   const convo::isr::ClosureValidationResult& validation,
                                   const std::filesystem::path& outputPath) noexcept
{
    try
    {
        convo::isr::ClosureArtifactMetadata metadata;      // 所有文字列（第10章）
        metadata.runId = convo::isr::runtimeEvidenceRunId();
        metadata.runToken = convo::isr::evidenceRunTokenForScope (pending.scopeId);
        metadata.generatedAtNs = convo::isr::evidenceNowNs();
        metadata.publishTicket = pending.ticket;

        const bool valid = (validation.status == convo::isr::ClosureValidationStatus::Valid);
        const std::string json = closureGraphWalker_.renderClosureArtifact (
            pending.descriptor, valid, validation.reason, metadata);

        convo::isr::ClosureArtifactExpectation expected;
        expected.runId = metadata.runId;
        expected.runToken = metadata.runToken;
        expected.generatedAtNs = metadata.generatedAtNs;
        expected.publishTicket = metadata.publishTicket;
        expected.closureId = pending.descriptor.closureId;
        expected.nodeCount = static_cast<std::uint32_t> (pending.descriptor.nodes.size());
        expected.edgeCount = static_cast<std::uint32_t> (pending.descriptor.edges.size() / 2);
        expected.externalMutableDependencies = pending.descriptor.externalMutableDependencies;
        expected.valid = valid;

        return convo::isr::ClosureArtifactStore::instance()
                   .writeMeasured (json, expected, closureEvidenceSlot_, outputPath);
    }
    catch (...)
    {
        return convo::isr::ClosureWriteOutcome::Failed;
    }
}
```

slot の登録は Engine の構築時と `setEvidenceRootForTest` の呼出し時に `registerPath` で求める（失敗時は `kNoClosureSlot`）。既定の出力先は `convo::isr::artifactRoot() / "closure_graph.json"` とし、exporter と同じ根を使う（§11.5）。

`notePublishedTicket` と `recordPendingOverwrite` は Store のカウンタ（atomic）だけを更新し、`fileMutex_` を取らない。したがって note が engine mutex を保持したまま Store の file mutex を取る経路は無い。

## 7. 複数 Engine と sequence 管理（ticket の保証範囲）

### 7.1 問題

Engine の `publicationSequenceCounter_`（`AudioEngine.h:2644`）は採番も Engine 内（同 4008）なので、Engine をまたぐ sequenceId 比較は成立しない。

r3 は出力先ごとの `lastWrittenTicket` だけを持ったが、これは「最後に書き込みが成功した ticket」しか表さない。そのため次の 2 つを区別できなかった。

- **G1**: 既に書かれた artifact を古い ticket で巻き戻さない。
- **G2**: artifact が最新の publish の証跡である。

r4 は G2 を追加したが、ticket を descriptor 構築の後に採番していた。このため publish 直後の exporter が新しい ticket を知らず、古い artifact を `measured=true` と判定した（B1）。また「最新」が物理的な成功順を指すのか登録順を指すのかを書いていなかった（I1）。

### 7.2 検討した方式

| 案 | 内容 | 判定 |
| --- | --- | --- |
| (a) `unordered_map<engineId, sequenceId>` | Engine ごとに最後の sequence | 不採用（同一出力先で新旧を決められない） |
| (b) 出力先ごとに「最後に書いた Engine の sequence」 | 書き込み元が変わったら書く | 不採用（同じ Engine に戻ると巻き戻る） |
| (c) 出力先ごとの `lastWritten` のみ（r3） | 書き込み成功時だけ更新 | **G1 のみ**。G2 を表現できない（今回の指摘） |
| **(d) 出力先ごとの `latestIssued` ＋ `lastWritten`** | publish 時に `latestIssued` を CAS max、書き込み成功時に `lastWritten` を更新 | **採用** |
| (e) 壁時計 | `system_clock` の ns | 不採用（クロック変更・同時刻） |

### 7.3 保証の定義

**G1（巻き戻し防止）**: 出力先 P に ticket T で artifact が書かれているとき、T 以下の ticket の書き込みは行わない。実装は `ticket <= lastWritten[P]` で `SkippedByNewerTicket` を返す。

**G2（最新登録 publish の証跡）**: artifact が `measured` と判定されるのは、`publishTicket == latestIssued[P]` かつ他の鮮度条件（provenance / runId / generatedAtNs / runToken / status）を満たすときだけである。

ticket の順序は、次の 4 点として定義する（I1 の回答）。

1. ticket は `acquireEvidenceTicket()` がプロセス全体で発行する。順序は**発行順**である。
2. `notePublishedTicket()` は出力先 slot の `latestIssued` に、**発行済み ticket の最大値**を CAS max で保持する。
3. 複数 Engine の**物理的な publish 完了順は保証しない**。完了順を比較できる単一の線形化点が無いためである。
4. G2 は、証跡サブシステムに登録された最新 ticket に対して判定する。

この定義は CAS max の実装と一致する。同一 Engine では登録が publish 成功直後の同じスレッドで同期実行されるため、publish 成功順と ticket 発行順は一致する。production は 1 プロセス 1 Engine（`src/MainWindow.h:71` の `AudioEngine audioEngine`）なので、Engine 間の差は観測できない。複数の Engine が同じ出力先を共有するテストでは、ticket の発行順で期待値を書く（§13.3）。

| 状況 | artifact の ticket | latestIssued | G1 | G2（measured） |
| --- | --- | --- | --- | --- |
| A が publish(t1) → flush 成功 | 1 | 1 | 書く | true |
| A(t1) 成功後に B が publish(t2) → B の flush 成功 | 2 | 2 | 書く | true |
| B(t2) が publish、B の flush 前、A(t1) が flush | 1 | 2 | 書く（1 > 0） | **false**（最新登録の証跡が無い） |
| A(t1) 成功後に B(t2) の flush が古い ticket で来る | 2 | 2 | skip（2 <= 2） | true |
| 別出力先 P2 の B(t2) と P1 の A(t1) | 1 / 2 | 1 / 2 | 独立 | それぞれ true |
| A と B が並行 publish し、B の登録が先 | B=1、A=2 | 2 | A を書く | A が true（登録順で A が最新） |

- G2 は**書き込みを拒否しない**。最新登録 publish の flush がまだ成功していない間に古い ticket を書くことは許す（証跡が 1 世代でも残る方が有益）。ただし、その artifact は `measured=false` として manifest に記録する。
- 「最新登録 publish の証跡が無い」は `latestIssued > artifact.publishTicket` で検出できる。これが指摘 A1・A8・B1 への回答である。
- production の scope は 0 のままなので、A と B の runToken は同じになる。G2 は runToken では検出できない差を `publishTicket` で検出する。

### 7.4 Store の slot テーブル

```cpp
// ISRClosureArtifactStore.h
inline constexpr std::uint32_t kNoClosureSlot = 0xFFFFFFFFu;
inline constexpr std::size_t kClosureSlotCapacity = 64;

class ClosureArtifactStore
{
public:
    // Engine の構築時 / 出力先の設定時（mutex 内。publish callback から呼ばない）
    [[nodiscard]] std::uint32_t registerPath (const std::filesystem::path& outputPath);

    // publish 成功時（publish callback から呼ぶ）。lock も確保もしない
    void notePublishedTicket (std::uint32_t slot, std::uint64_t ticket) noexcept;

    ClosureWriteOutcome writeMeasured (const std::string& json,
                                       const ClosureArtifactExpectation& expected,
                                       std::uint32_t slot,
                                       const std::filesystem::path& outputPath) noexcept;

    ClosureArtifactSnapshot inspectAndEnsurePlaceholder (const std::filesystem::path& outputPath,
                                                         std::string_view placeholderJson) noexcept;

private:
    struct Slot
    {
        std::atomic<std::uint64_t> latestIssued { 0 };   // publish 時に CAS max
        std::atomic<std::uint64_t> lastWritten { 0 };    // 書き込み成功時
        std::string key;                                 // 正規化済み絶対パス
    };

    mutable std::mutex fileMutex_;
    std::array<Slot, kClosureSlotCapacity> slots_ {};    // 固定長。登録後に増えない
    std::atomic<std::uint32_t> slotCount_ { 0 };
};
```

- **固定長配列**にしたため、書き込み成功後の記録（`lastWritten = ticket`）は atomic store だけで、メモリ確保を伴わない。r3 の `unordered_map` 初回挿入が置換後に失敗する問題（指摘 A1 の周辺）は構造的に消える。
- **tmp path を Store のメンバに持たない**（B2）。書き込みごとのローカル変数にする（§9.1）。Store が持つ書き込み状態は slot の 2 つの atomic だけである。
- `notePublishedTicket` は CAS ループで最大値を更新する。確保もロックもせず、ループは通常 1 回で終わる（ticket は単調増加）。
- `slotCount_` は 64 で上限。超過時は `kNoClosureSlot` を返し、`unregisteredSlotCount` を 1 増やす（診断ログは 1 回だけ）。64 にしたのは、テストがケースごとに別の一時ディレクトリを登録するためである（Engine の既定 path は 1 個、テストのケース数は 20 前後、合計しても 64 に収まる）。登録の解除 API は持たない（書き込み経路を lock 1 つに保つため）。 同一 path の再登録は既存 slot を返し、カウンタを維持する（§7.9）。

### 7.5 publish 時の更新

```cpp
void ClosureArtifactStore::notePublishedTicket (std::uint32_t slot, std::uint64_t ticket) noexcept
{
    if (slot >= kClosureSlotCapacity)
        return;
    auto& cell = slots_[slot].latestIssued;
    auto current = convo::consumeAtomic (cell, std::memory_order_relaxed);
    while (current < ticket
           && ! convo::compareExchangeAtomic (cell, current, ticket,
                                              std::memory_order_relaxed,
                                              std::memory_order_relaxed))
    {
    }
}
```

- **呼出し位置は `emitEvidenceTickNonRt` より前**（B1。§6.6.4・§7.10）。publish callback に増えるのは relaxed な CAS ループ 1 つだけ。
- ticket はプロセス全体の単調増加カウンタ（`acquireEvidenceTicket()`）から取る。
- `slot == kNoClosureSlot` のときは何もしない。この場合 G2 は判定不能になり、`assess` は `publish_ticket_unregistered` を返す。

### 7.6 書き込み時の判定（G1）

```cpp
// writeMeasuredLocked の内側（fileMutex_ は呼出し側で取得済み）
const auto& slotRef = slots_[slot];
if (expected.publishTicket <= convo::consumeAtomic (slotRef.lastWritten, std::memory_order_relaxed))
{
    bumpCounter (skippedByNewerTicket_);
    return ClosureWriteOutcome::SkippedByNewerTicket;
}
// … 書き込み・検証・置換 …
convo::publishAtomic (slotRef.lastWritten, expected.publishTicket, std::memory_order_relaxed);
```

- `slot == kNoClosureSlot` のときは G1 を適用できない。書き込みは行うが、`unregisteredSlotWrites` を計上し、`assess` は `measured=false`（`publish_ticket_unregistered`）を返す。
- `lastWritten` は成功時だけ更新する。失敗時は更新しないので、次の flush（同じ ticket）が再試行できる。

### 7.7 鮮度判定（G2）

Store の `assess` は artifact の `publishTicket` と `latestIssued[slot]` を比較する。等しくなければ `measured=false`、reason は `publish_ticket_mismatch`。

| 状況 | 判定 |
| --- | --- |
| `publishTicket == latestIssued` | 鮮度 OK（他の条件も満たせば measured） |
| `publishTicket < latestIssued` | 最新登録 publish の証跡が無い → `measured=false` |
| `publishTicket > latestIssued` | 起こらない（採番順）。起きたら `publish_ticket_mismatch` |
| `publishTicket` 欠落 | `publish_ticket_missing` |
| slot 未登録 | `publish_ticket_unregistered` |

**過渡状態**: publish 直後（ticket 登録の直後）から flush 完了までは `latestIssued > artifact.publishTicket` になり得る。この間の manifest は `measured=false` を示す。最終 exporter（dtor flush の後）では一致するため、最終 manifest は正しい。この過渡を許容することを明記する。

### 7.8 T12 の訂正

r3 の T12 は「B が publish しただけで A が拒否される」と書いていたが、それは誤りである。r4 の T12 も、ticket の登録が descriptor 構築の後だったため期待が曖昧だった。r5 では登録が emit より前に確定するので、次の 3 つに分ける。

| テスト | 層 | 手順 | 期待 |
| --- | --- | --- | --- |
| T12a（書き込み順） | Store 直接 | `writeMeasured(t1)` → `writeMeasured(t2)` → `writeMeasured(t1)`（内容は t1 用に変える） | 1 回目と 2 回目は `Written`、3 回目は `SkippedByNewerTicket`。ファイルは t2 の内容のまま |
| T12b（最新登録の証跡なし） | Engine | A(t1) publish → flush 成功 → B(t2) publish（flush しない）→ exporter を 1 回実行 | artifact は A（t1）のまま。`measured=false`、reason `publish_ticket_mismatch`。`latestIssued==t2` |
| T12c（後発 flush で回復） | Engine | T12b の後で B を flush → exporter | artifact は B（t2）。`measured=true` |

- T12b は「登録は済んだが flush が済んでいない」過渡状態を固定する。B の pending が存在することも併せて確認する。
- T12b の exporter 実行は `emitEvidenceNowForTest(true)`（throttle を無視して emit だけを実行する seam）を使う。flush を伴う `timerCallbackForTest()` は使わない（flush が B を書いてしまい、過渡状態を観測できない）。

### 7.9 パスの正規化と slot 登録

`registerPath` の契約は次の 5 点である（R10-1）。

1. 正規化済み path が既に登録済みなら、**既存 slot を返す**（新しい slot を作らない）。
2. 既存 slot の `latestIssued` と `lastWritten` は**変更しない**。
3. 新しい path のときだけ slot を 1 つ追加し、`slotCount_` を 1 増やす。
4. 重複登録で `slotCount_` は増えない。
5. `kNoClosureSlot` を返すのは容量超過のときだけ。

この保証が無いと G1 が壊れる。同じファイルに 2 つの slot ができると `lastWritten` が独立し、古い ticket の書き込みが通る（G1 は slot 単位で判定するため）。

```cpp
std::uint32_t ClosureArtifactStore::registerPath (const std::filesystem::path& outputPath)
{
    std::lock_guard<std::mutex> lock (fileMutex_);
    const auto key = pathKey (resolvePath (outputPath));

    const auto count = convo::consumeAtomic (slotCount_, std::memory_order_acquire);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        if (slots_[i].key == key)
            return i;                       // 既存 slot。カウンタは触らない
    }

    if (count >= kClosureSlotCapacity)
        return kNoClosureSlot;

    slots_[count].key = key;                // 新規だけ追加
    convo::publishAtomic (slotCount_, count + 1, std::memory_order_release);
    return count;
}
```

- `latestIssued` / `lastWritten` を書くのは `notePublishedTicket` と `writeMeasured` だけであり、`registerPath` は触らない。
- 検索は `fileMutex_` の内側なので、同じ path の同時登録でも 1 つの slot に収束する。
- 正規化は `absolute` → `weakly_canonical`（失敗時 `lexically_normal`）→ Windows は小文字化。
- root の切り替えと復元では、同じ path の再登録が必ず起きる。復元後も slot とカウンタが維持されるため、G1 は切り替えをまたいで成立する（T21k）。
- 登録は Engine の構築時と `setEvidenceRootForTest` の呼出し時だけ。publish callback では呼ばない。
- `resolvePath` は空なら `convo::isr::artifactRoot() / "closure_graph.json"`（既定は `current_path()/evidence/closure_graph.json`）。**Engine 構築後に cwd を変える運用は対象外**（T14 は root 注入 seam を使うため cwd を変えない）。

### 7.10 登録・emit・構築の順序（B1）

| # | 不変条件 | 破った場合 |
| --- | --- | --- |
| 1 | ticket の採番と `latestIssued` の更新は、同じ publish callback の `emitEvidenceTickNonRt` より前 | 後発 publish の直後に古い artifact が `measured=true` になる |
| 2 | descriptor の構築失敗で ticket を取り消さない | 古い artifact が最新として残る |
| 3 | pending の格納失敗で ticket を取り消さない | 同上 |
| 4 | 登録と構築の間に別 publish が割り込んでも、pending の ticket は登録時の値を使う | pending の ticket が別 publish のものになり、G1 が誤判定する |
| 5 | `latestIssued` の更新は `fileMutex_` を取らない（publish callback を待たせない） | publish callback が I/O ロックを待つ |

### 7.11 closure topology が空の publish

`runtimeUuid == 0 && fadingRuntimeUuid == 0` の publish は**登録しない**（`latestIssued` を進めない）。理由は次の 2 点である。

1. この publish に対して artifact を書かない（`AudioEngine.Commit.cpp:252-257` の早期 return と同じ条件）。登録だけ進めると、次の closure 対象 publish まで closure が `measured=false` に固定される。
2. **終了処理は runtime を持たない publish を行う**。`ReleaseResources.cpp:217-221` は `buildRuntimePublishWorld(nullptr, nullptr, HardReset, 0.0, false)` を呼び、`RuntimeBuilder.cpp:220-221` で `runtimeUuid = 0`、`fadingRuntimeUuid = 0` になる。これを登録対象にすると、直前まで測れていた artifact が最終 manifest で `measured=false` になる。

代償として、世界が空になったことを artifact に反映しない。**artifact の意味は「最後に closure topology を持った publish の投影」**であり、「現在の Runtime World の証明」ではない。したがって、空 topology へ移行した後も `measured=true` が残るのは設計上の正常動作である。空になった事実は `closureEvidenceEmptyTopologyPublishCount_` で診断する。現在の World を証明する artifact が必要になった場合は、空 topology 用の別 artifact として設計する（本設計の範囲外）。

## 8. ClosureArtifactStore の責務

### 8.1 単一所有者（指摘 A2 の解消）

| 処理 | 所有者 |
| --- | --- |
| JSON の生成 | `ClosureGraphWalker::renderClosureArtifact`（純粋。ファイルを触らない） |
| 実測 artifact の書き込み・置換 | `ClosureArtifactStore::writeMeasured` |
| placeholder | `ClosureArtifactStore::inspectAndEnsurePlaceholder` |
| 鮮度判定 | `ClosureArtifactStore`（snapshot） |
| manifest | `EvidenceExporter` |

**変更点**: `ClosureGraphWalker::emitClosureArtifact` を**削除**し、`validateGraph` を検証のみにする。

```cpp
// ISRClosureGraphWalker.h（r4）
class ClosureGraphWalker
{
public:
    [[nodiscard]] bool validateGraph (const PayloadClosureDescriptor& closure,
                                      std::string_view validationError = {}) const;   // 副作用なし

    [[nodiscard]] std::string renderClosureArtifact (const PayloadClosureDescriptor& closure,
                                                     bool valid,
                                                     std::string_view validationError,
                                                     const ClosureArtifactMetadata& metadata) const;
};
```

- `validateGraph` は `ClosureValidator::validateClosureGraph` を呼んで結果を返すだけになる。`AudioEngine.Commit.cpp:316` の呼出しはそのまま動く。
- precheck（`Commit.cpp:141-326`）からファイル書き込みが消える。**publish 前に artifact を書く経路は無くなる。**
- `emitClosureArtifact` を削除するため、walker は書き込み API を持たない。T10 の S3 で「walker から書き込み API が消えたこと」を確認する。

### 8.2 API

```cpp
enum class ClosureWriteOutcome : std::uint8_t { Written, SkippedByNewerTicket, Failed };

struct ClosureArtifactExpectation
{
    std::string runId;
    std::string runToken;
    std::uint64_t generatedAtNs = 0;
    std::uint64_t publishTicket = 0;
    std::uint32_t closureId = 0;
    std::uint32_t nodeCount = 0;
    std::uint32_t edgeCount = 0;
    std::uint32_t externalMutableDependencies = 0;
    bool valid = false;
};

struct ClosureArtifactSnapshot
{
    bool exists = false;
    bool measured = false;
    std::string provenance;
    std::string status;
    std::string runId;
    std::string reason;        // manifest に載る分類（既存 verifier と同一の語彙）
};

struct ClosureEvidenceCounters
{
    std::uint64_t writeSuccess = 0;
    std::uint64_t writeFailure = 0;
    std::uint64_t replaceFailure = 0;
    std::uint64_t parseFailure = 0;
    std::uint64_t expectationMismatch = 0;
    std::uint64_t skippedByNewerTicket = 0;
    std::uint64_t placeholderWritten = 0;
    std::uint64_t unregisteredSlotWrites = 0;
    std::uint64_t unregisteredSlotCount = 0;
    std::uint64_t storeException = 0;
    std::uint64_t lockFailure = 0;
    std::uint64_t pendingOverwrite = 0;
    std::uint64_t generatedAtMissing = 0;    // 内訳（manifest の reason は generated_at_missing に統一）
    std::uint64_t generatedAtInvalid = 0;    // 内訳（非整数・0・負・範囲外）
};

// メソッド: registerPath / notePublishedTicket / writeMeasured /
//           inspectAndEnsurePlaceholder / recordPendingOverwrite / counters（§7.4）
```

snapshot の `reason` は manifest に載る語彙であり、既存 consistency verifier と揃える。細分（`generated_at_invalid` など）はカウンタだけで持つ（I3）。

### 8.3 `fileMutex_` が保護する範囲

| 操作 | 内側か |
| --- | --- |
| slot の登録（`registerPath`） | 内側 |
| `lastWritten` の読み書き | 内側（`latestIssued` は lock 無しで CAS） |
| placeholder の要否判定と書き込み | 内側 |
| tmp 作成・書き込み・読み戻し・JSON 検証・rename | 内側 |
| snapshot の読み取りと鮮度判定 | 内側 |
| descriptor 構築・validator・JSON 生成 | 外側 |
| manifest | 外側 |

engine の `closureEvidenceMutex_` とは同時に保持しない（flush は Store を呼ぶ前に unlock 済み）。

engine 側の同期は 3 つある。`EvidenceRootGate`（emit の実行と publish 証跡登録を数える）、`closureEvidenceFlushGuard_`（flush の単一化）、`closureEvidenceMutex_`（pending / inFlight）。

ロック順は **flush guard → gate → `closureEvidenceMutex_`** に固定し、逆向きに取らない。

| 処理 | guard | gate | `closureEvidenceMutex_` | Store `fileMutex_` |
| --- | --- | --- | --- | --- |
| `emitEvidenceTickNonRt` | 取らない | **実行中として保持** | 取らない | 呼出し先で取る |
| `noteClosurePublishBeginNonRt` | 取らない | `enterPublish` から `leavePublish` まで（`noteInFlight_` は descriptor まで残る） | 取らない | 取らない |
| `noteClosureEvidenceDescriptorNonRt` | 取らない | 取らない（`noteInFlight` を減算） | 短時間 | 取らない |
| `flushClosureEvidenceNonRt` | 保持 | 取らない | 短時間 | 呼出し先で取る |
| `setEvidenceRootForTest` | 保持 | 閉じて 0 を待つ | 短時間 | flush 経由で取る |

gate の内部 mutex はカウンタの更新だけに使い、I/O 中は保持しない。

### 8.4 例外境界

| 関数 | noexcept | 内部の扱い |
| --- | --- | --- |
| `registerPath` | いいえ | 構築時のみ。失敗は呼出し側で `kNoClosureSlot` として扱う |
| `notePublishedTicket` | はい | atomic のみ |
| `writeMeasured` | **はい** | 全体を `try/catch(...)` で包み、失敗は `Failed`。tmp の削除も best-effort |
| `inspectAndEnsurePlaceholder` | **はい** | 全体を `try/catch(...)` で包み、失敗は `measured=false`、reason `store_exception` |
| `counters` | はい | atomic load のみ |

`emitEvidenceTickNonRt`（noexcept）の中から呼ばれる `inspectAndEnsurePlaceholder` は、例外を外へ出さない。`writeMeasured` も同様。

補助関数 `removeTmpBestEffort` は **`noexcept`** とし、削除は `std::filesystem::remove(path, ec)`（`std::error_code` 版）だけを使う（R5-5）。例外版を使うと、例外処理中の後始末が例外を投げて `writeMeasuredLocked` の `noexcept` 保証が崩れる。

## 9. tmp 書き込み・JSON 検証・置換

### 9.1 `writeMeasured` の手順

tmp path は**呼出しローカルの変数**にする（B2）。共有メンバに置くと、並行 writer の catch が別 writer の tmp を消す。例外処理は `fileMutex_` を保持したまま行う。

```cpp
ClosureWriteOutcome ClosureArtifactStore::writeMeasured (const std::string& json,
                                                        const ClosureArtifactExpectation& expected,
                                                        std::uint32_t slot,
                                                        const std::filesystem::path& outputPath) noexcept
{
    try
    {
        std::lock_guard<std::mutex> lock (fileMutex_);
        return writeMeasuredLocked (json, expected, slot, outputPath);   // fileMutex_ 保持中
    }
    catch (...)
    {
        // ここに来るのは lock の取得失敗だけ。tmp はまだ作っていない。
        bumpCounter (writeFailure_);
        bumpCounter (lockFailure_);
        return ClosureWriteOutcome::Failed;
    }
}

// fileMutex_ を保持したまま呼ぶ。内部で例外を閉じる。
ClosureWriteOutcome ClosureArtifactStore::writeMeasuredLocked (const std::string& json,
                                                              const ClosureArtifactExpectation& expected,
                                                              std::uint32_t slot,
                                                              const std::filesystem::path& outputPath) noexcept
{
    std::filesystem::path tmpPath;          // 空の既定構築。確保しない
    try
    {
        const auto path = resolvePath (outputPath);
        tmpPath = path;
        tmpPath += ".tmp";

        std::error_code ec;

        // (1) G1: 書き込み済みの ticket を巻き戻さない
        if (slot < kClosureSlotCapacity)
        {
            const auto written = convo::consumeAtomic (slots_[slot].lastWritten,
                                                       std::memory_order_relaxed);
            if (expected.publishTicket <= written)
            {
                bumpCounter (skippedByNewerTicket_);
                return ClosureWriteOutcome::SkippedByNewerTicket;
            }
        }

        // (2) 親ディレクトリ
        std::filesystem::create_directories (path.parent_path(), ec);
        if (ec)
        {
            bumpCounter (writeFailure_);
            return ClosureWriteOutcome::Failed;
        }

        // (3) 残骸の削除（失敗しても続行する。存在しない・消せないのどちらでもよい）
        std::filesystem::remove (tmpPath, ec);

        // (4) tmp へ書く（open/write/flush/close を確認）
        if (! writeTextToTmp (tmpPath, json))
        {
            removeTmpBestEffort (tmpPath);
            bumpCounter (writeFailure_);
            return ClosureWriteOutcome::Failed;
        }

        // (5) 読み戻して検証（件数と内容）
        std::string text;
        std::string reason;
        if (! readBounded (tmpPath, text))
        {
            removeTmpBestEffort (tmpPath);
            bumpCounter (writeFailure_);
            return ClosureWriteOutcome::Failed;
        }
        if (! parseAndValidate (text, expected, reason))
        {
            removeTmpBestEffort (tmpPath);
            bumpCounter (reason == "parse_failed" ? parseFailure_ : expectationMismatch_);
            bumpCounter (writeFailure_);
            return ClosureWriteOutcome::Failed;
        }

        // (6) 置換（失敗しても dst は削除しない）
        if (! replaceWithRetry (tmpPath, path, ec))
        {
            removeTmpBestEffort (tmpPath);
            bumpCounter (replaceFailure_);
            return ClosureWriteOutcome::Failed;
        }

        // (7) 成功の記録（固定長 slot の atomic store のみ。確保しない）
        if (slot < kClosureSlotCapacity)
            convo::publishAtomic (slots_[slot].lastWritten, expected.publishTicket,
                                  std::memory_order_relaxed);
        bumpCounter (writeSuccess_);
        return ClosureWriteOutcome::Written;
    }
    catch (...)
    {
        // fileMutex_ の内側なので、この呼出しが作った tmp だけを消せる
        removeTmpBestEffort (tmpPath);
        bumpCounter (writeFailure_);
        bumpCounter (storeException_);
        return ClosureWriteOutcome::Failed;
    }
}
```

- `tmpPath` は呼出しごとの変数であり、他の writer から見えない。`removeTmpBestEffort` は自分が作った path だけを受け取る。
- `removeTmpBestEffort` は `noexcept` とし、内部でも `std::error_code` 版の削除だけを使う（R5-5）。
- `writeMeasuredLocked` の外側の `catch` は lock 取得の失敗だけを扱う。lock が取れていない時点で tmp は存在しない。
- **置換成功後の記録は atomic store だけ**であり、例外もメモリ確保も伴わない。r3 の「map 挿入が置換後に失敗する」問題は発生しない。
- `slot == kNoClosureSlot` のときは G1 を適用せずに書き込み、`unregisteredSlotWrites` を計上する。
- 置換の後に例外が起きた場合（起こらない想定）、tmp は既に rename で消えているため `removeTmpBestEffort` は何もしない。dst は有効な JSON のままである。

### 9.2 stream の成功判定

1. `create_directories` の `error_code` が空。
2. `ofstream` が開いた。
3. `write` と `flush` の後で `file.good()`。
4. `close()` の後で `file.fail()` が偽。
5. 読み戻しサイズが 1 B 以上 256 KiB 以下。

tmp の存在やサイズだけで成功としない。

### 9.3 JSON の検証（`generatedAtNs` を含む）

`parseAndValidate` は次の順で検査する。

1. `juce::JSON::parse (juce::String::fromUTF8 (text), parsed)` が `Result::ok()`（`JUCE/modules/juce_core/json/juce_JSON.cpp` の 2 引数版は構文エラーを `Result` で返し、assert しない）。
2. `parsed.isObject()`。
3. `schema == "closure_graph_v1"`。
4. `status` が `valid` / `invalid` で `expected.valid` と一致。
5. `closureId` / `nodeCount` / `edgeCount` / `externalMutableDependencies` が `expected` と一致。
6. `runId` / `runToken` が `expected` と一致。
7. **`generatedAtNs` が整数で、正で、`expected.generatedAtNs` と一致**。
8. **`publishTicket` が整数で、1 以上で、`expected.publishTicket` と一致**。
9. `invalid` のとき `validationErrors` が配列。

#### 整数の型と範囲（§18 の項目 4 の条件）

JUCE の `var` は型ごとに `isInt` / `isInt64` / `isDouble` を持つ（`juce_Variant.cpp:555-561`）。JSON のパーサは、int に収まる整数を `isInt`、収まらない整数を `isInt64`、小数・指数・int64 を超える値を `isDouble` にする（`juce_JSON.cpp:840-844` の自己テストと同じ規則）。

| 判定 | 扱い |
| --- | --- |
| `isInt()` または `isInt64()` | 整数として受理し、`static_cast<std::uint64_t>` の前に非負を確認する |
| `isDouble()` | **拒否**（小数・指数表記・int64 超過） |
| 文字列 / 真偽値 / 配列 / オブジェクト / 欠落 | 拒否 |

- `generatedAtNs` は `> 0`、`publishTicket` は `>= 1` を要求する。0 はどちらも欠落と同じ扱いにする。
- `generatedAtNs` の範囲は `1 .. INT64_MAX` とする（steady clock の ns は 3e14 程度で収まる）。
- 失敗理由は `parse_failed` / `expectation_mismatch` に分ける。型・範囲の失敗は `expectation_mismatch` に含める。

### 9.4 置換

`std::filesystem::rename(tmp, dst, ec)` を試し、失敗したら 2 ms 待って 1 回だけ再試行する。成功しなければ `replaceFailure_` を計上し、tmp を削除する。`dst` は削除しない。

- 規格上、`rename` は既存の非ディレクトリを置換する。本リポジトリでも毎秒の置換に使っている（`AudioEngine.Commit.cpp:725`、`ISREvidenceExporter.cpp:798`、`ISRShutdown.cpp:310`）。
- Windows では AV・共有違反・読み取り専用で失敗し得る。失敗時は旧 artifact が残る。
- `dst` を削除してから rename する経路は作らない。

### 9.5 tmp の後始末

書き込み前の削除、open/write/flush/close 失敗時、検証失敗時、置換失敗時のすべてで tmp を削除する。成功時は rename で消える。成否は tmp の存在で判定しない。

## 10. run identity と鮮度管理

### 10.1 4 層の識別

| 層 | 識別子 | 決め方 | 用途 |
| --- | --- | --- | --- |
| プロセス | `processToken` | `<pid>-<開始 steady ns の 16 進>`。1 回だけ生成 | プロセスをまたぐ stale |
| runtime evidence run | `runId` | `CONVO_ISR_RUNTIME_RUN_ID`、未設定なら `runtime-local` | verifier と manifest の照合 |
| テストケース | `scopeId` | `beginEvidenceScope()` の単調増加値。production は 0 | 同一プロセス内の stale |
| Engine | `engineInstanceId_` | `AudioEngine.CtorDtor.cpp:78` | 診断ログのみ |
| 最新 publish | `publishTicket` | `acquireEvidenceTicket()` | G2 の判定 |

`runToken = processToken + "#" + scopeId`。

### 10.2 scope

- production は `beginEvidenceScope()` を呼ばない（0 のまま）。
- harness はテストケース先頭で scope を進める。
- `scopeId` は `beginEvidenceScope()` / `currentEvidenceScopeId()` / `ClosurePublishRegistration` / `PendingClosureEvidence` のすべてで `std::uint64_t` を使う（R5-3。単調増加値なので 64 ビットで統一する）。`note` は `currentEvidenceScopeId()` を pending に保存し、flush は pending の scope で token を作る（publish 後に scope が変わっても帰属が変わらない）。

### 10.3 metadata の所有（r3 から維持）

```cpp
struct ClosureArtifactMetadata
{
    std::string runId;        // 所有
    std::string runToken;     // 所有
    std::uint64_t generatedAtNs = 0;
    std::uint64_t publishTicket = 0;
};
```

`std::string_view` は使わない。一時 `std::string` を渡すと初期化式の終了時点で参照先が破棄される。所有にすれば flush のスコープ内で安全であり、例外時も `catch` に入るまで生存する。

### 10.4 鮮度判定の順序

| 順 | 条件 | measured | reason |
| --- | --- | --- | --- |
| 1 | ファイル無し / 空 | false | `not_written_in_this_run` / `empty_file` |
| 2 | JSON 不正 | false | `malformed_json` |
| 3 | provenance 無し | false | `provenance_missing` |
| 4 | provenance != runtime | false | `provenance_<値>` |
| 5 | `runId` 無し / 不一致 | false | `run_id_missing` / `run_id_mismatch` |
| 6 | **`generatedAtNs` 無し / 非正** | false | `generated_at_missing`（内訳は `generatedAtMissing` / `generatedAtInvalid`） |
| 7 | `status == not_measured` | false | `status_not_measured` |
| 8 | `runToken` 不一致 | false | `run_token_mismatch` |
| 9 | **`publishTicket` 無し** | false | `publish_ticket_missing` |
| 10 | **`publishTicket != latestIssued`** | false | `publish_ticket_mismatch` |
| 11 | slot 未登録 | false | `publish_ticket_unregistered` |
| 12 | すべて一致 | true | 空 |

順序は既存 consistency verifier（provenance → runId → generatedAtNs → status。`isr-verify-evidence-consistency.ps1:105-137`）と整合させる。`status` を runToken / publishTicket より先に置くため、placeholder の理由は `status_not_measured` として残る（placeholder は runToken も publishTicket も持たないが、status で先に止まる）。

`generatedAtNs` の reason は verifier と同じ `generated_at_missing` に統一する（I3）。欠落と非整数・非正の区別は Store のカウンタ（`generatedAtMissing` / `generatedAtInvalid`）と診断ログだけで持つ。manifest の語彙を増やすと、既存 verifier が知らない reason が artifact に載るためである。T17 の assess 側も `generated_at_missing` を期待し、`generatedAtInvalid` カウンタで内訳を確認する（R5-1）。書き込み前の `parseAndValidate` が不正値を `expectation_mismatch` として拒否するのは別の境界であり、そちらは変更しない。


### 10.5 manifest

`artifactDetail[]` の closure 行は snapshot から作る。`measured` / `provenance` / `status` / `reason` / `exists`。manifest の schema とキー集合は変えない。

### 10.6 stale の扱い

今回のスコープで書いていない artifact は、exporter が書き換えない（placeholder も metadata 補完もしない）。削除もしない。`measured=false` と理由だけを記録する。

### 10.7 `closureId`

`generation`（u64）→ `closureId`（u32、`generation != 0 ? generation : 1`）。2^32 の倍数で 0 になり `invalid`。順序には使わない（`ticket` と Engine 内 `sequenceId` を使う）。

### 10.8 verifier 互換

| verifier | 検査 | closure の対応 |
| --- | --- | --- |
| v3 | `schema` / `status` / `descriptorCoverageComplete` / `externalMutableDependencies` | 変更なし |
| v10 | `status` / `nodeCount` / `edgeCount` / `validationErrors` | 変更なし |
| provenance | schema / provenance / `runId == manifest.runtimeRunId` / `status != not_measured` | writer が `runId` を書く |
| consistency | provenance / `runId` / **`generatedAtNs` の存在と正数** / `status` | writer が `generatedAtNs` を書く（§9.3） |
| backlog-specfixed | パスと schema | 変更なし |

`runToken` と `publishTicket` はどの verifier も読まない。schema 文字列は変えない。

**実装時の訂正（2026-11-26）**: v10（`isr-verify-v10.ps1`）は closure artifact ではなく
`runtime_budget_report.json`（schema `runtime_budget_report_v1`）を検証する（スクリプトの
`-ArtifactName "runtime_budget_report.json"` で固定）。closure を検証するのは v3 だけである。
上の表の v10 行は設計時の誤りであり、実測で v3 と v10 の対象が別であることを確認した。

## 11. EvidenceExporter との連携

### 11.1 流れ

```cpp
const bool isClosure = (std::string_view (name) == "closure_graph.json");

if (isClosure)
{
    const auto placeholder = withRuntimeMetadata (content, runId, generatedAtNs, true);
    const auto snapshot = ClosureArtifactStore::instance()
                              .inspectAndEnsurePlaceholder (path, placeholder);
    appendDetail (name, snapshot);     // exists / measured / provenance / status / reason
    continue;
}

const bool exists = fileExistsAndNonEmpty (path);
if (! exists) { writeTextFile (path, withRuntimeMetadata (content, runId, generatedAtNs, true)); }
else { ensureArtifactRuntimeMetadata (path, runId, generatedAtNs); }
const auto assessment = assessArtifact (path, exists);
```

### 11.2 `exists` の古い値を使わない

Store の `inspectAndEnsurePlaceholder` は 1 つの mutex 区間で「存在確認 → 必要なら placeholder 書き込み → 読み戻し → 鮮度判定」を行う。`exists` を mutex の外で取って後から assessment に渡す経路は closure には無い。`exists` の取り直しだけでは、取得と評価の間に writer が割り込む窓が残る。

### 11.3 placeholder と実測

| 順序 | 結果 |
| --- | --- |
| placeholder → 実測 | 最終は実測 |
| 実測 → exporter | placeholder を書かない。snapshot が実測を評価 |
| 同時 | mutex で直列化。完全な JSON だけが残る |

placeholder の書き込みも tmp + rename で行う。

### 11.4 exporter は実測を placeholder に戻さない

placeholder を書くのは存在しないときだけ。実測があるときは書き込みを呼ばない。T2c で byte 一致を固定する。

### 11.5 evidence root の所有者・保証範囲・切り替え（T14・T21）

#### 11.5.1 root を作る箇所（現物）

`current_path() / "evidence"` を直接組み立てる箇所は、HEAD `0752b808` に 16 行ある（うち 1 行は `current_path (ec)` の別表記）。

| ファイル:行 | 出力 | 区分 |
| --- | --- | --- |
| `AudioEngine.Commit.cpp:699` | `epoch_reclaim_audit.json`（711）、`retire_timeline.json`（732）、`world_retirement_telemetry.json`（762） | **対象** |
| `ISREvidenceExporter.cpp:24-27` | manifest と全 artifact（`closure_graph.json` を含む） | **対象** |
| `WorldLifecycleAudit.cpp:10` | `world_lifecycle_audit.json` | **対象** |
| `AudioEngine.Processing.ReleaseResources.cpp:962` | `retire_trace_shutdown_last.json` | 対象外 |
| `ISRDebugRuntime.cpp:62 / 72 / 85 / 159 / 173 / 235` | `atomic_dotcall_scan.json`、`ownership_closure_check.json`、`hb_violation_report.json`、`hb_graph_trace.json`、`shadow_compare_cadence.json` | 対象外 |
| `ISRHB.cpp:158` | `reader_registry_final.json` | 対象外 |
| `ISRShutdown.cpp:189 / 190 / 319` | `shutdown_trace.json`（tmp と代替 path を含む） | 対象外 |
| `RetireLatencyTeardownReporter.h:132` | `retire_latency_post_teardown.json` | 対象外 |
| `ISRClosureGraphWalker.cpp:36` | `closure_graph.json`（metadata 無しの fallback） | **削除**（S3） |

#### 11.5.2 保証範囲（6 経路）

**本設計が root 隔離を保証するのは、evidence tick が書く 6 つの書き込み経路**である。経路 2 は複数ファイルを含むため、「6 ファイル」と呼ぶと実態と合わない。「6 経路」と呼ぶ（R9-3）。

| # | 経路 | T21 で存在を確認するファイル | 備考 |
| --- | --- | --- | --- |
| 1 | closure の flush | `closure_graph.json` | `ClosureArtifactStore::writeMeasured` |
| 2 | exporter | `evidence_manifest.json` | 他の 16 artifact も同じ root だが、T21 は manifest だけを確認し、個別の存在は verifier に任せる |
| 3 | tick（直接） | `epoch_reclaim_audit.json` | `emitEvidenceTickNonRt` |
| 4 | tick（直接） | `retire_timeline.json` | `worldAuthority_.lifetime().emitRetireTimeline` |
| 5 | tick（直接） | `world_retirement_telemetry.json` | `emitEvidenceTickNonRt` |
| 6 | tick（経由） | `world_lifecycle_audit.json` | `WorldLifecycleAudit::tryDumpPeriodic(root)` |

- T21 はこの 6 ファイルが `tempA` にだけ存在することを確認する。経路 2 の残りのファイルは「root が同じであること」だけを保証する。
- 対象外（停止・teardown・Debug 診断）は `current_path()/evidence` のまま残す。理由は、evidence tick の外で動き、停止経路の診断であり、closure 証跡とは寿命も用途も違うためである。
- **「テストがリポジトリの `evidence/` を書き換えない」は、T14・T21 の経路（start / publish / timer / flush）に限る。** 停止経路を含むテスト（T5a・T5b）は、対象外の診断出力によりリポジトリの `evidence/` を更新し得る。
- 対象を増やす場合は、この表と §14.4 の S17 の基準値を同時に更新する。

#### 11.5.3 root の所有者と参照 API

| 層 | 所有者 | 参照 |
| --- | --- | --- |
| Engine | `evidenceRoot_`（`evidenceRootGate_` が排他） | `emitEvidenceTickNonRt`、`setEvidenceRootForTest` |
| 既定 | `convo::isr::artifactRoot()` | Engine の構築時、`MainApplication` |
| exporter | 引数 `root`（既定 `artifactRoot()`） | `exportEvidence(..., root)`、`writeLiveRuntimeEvidence(..., root)` |
| closure | `evidenceRoot_ / "closure_graph.json"` | `closureEvidenceOutputPath_`（guard 保持中だけ更新） |

- r5.2 までの `setArtifactRootForTest` / `clearArtifactRootForTest` / `artifactRootOverrideForTest` は**廃止**する。process 全体の可変な上書きは持たない。
- `writeLiveRuntimeEvidence` の root 引数は既定 `artifactRoot()` なので、production の `MainApplication` は引数なしのまま動く。テストで隔離するときだけ root を渡す。Engine の root とは独立である（live 証跡は Engine の外で 1 回書く）。
- `WorldLifecycleAudit::tryDumpPeriodic` は root を引数で受け取る（既定引数なし。呼出し元は 1 か所）。
  - **実装時の訂正（2026-11-26）**: 呼出し元は **2 か所**である。tick 側の
    `AudioEngine.Commit.cpp:1442` と、health 強制ダンプ側の `AudioEngine.Timer.cpp:1931`。
    health 経路は `evidenceRootGate_` を保持して `evidenceRoot_` を読む。T21 は 6 ファイル目を
    テスト専用 seam `dumpWorldLifecycleAuditForTest()` で生成し、tempA に 6 ファイルが揃い
    tempB に無いことを確認する（本番の 60 秒間引きは変えない）。
- `artifactRoot()` は「既定の root を返す関数」として残す。対象外の直接出力はこの関数を使わない（§14.4 の S17 で増加を検出する）。

#### 11.5.4 emit は root を読む区間ずっと gate を保持する（R8-1）

r5.3 は「root を短時間コピーして mutex を解放し、その後 I/O」としていた。コピーした root で 1 tick 内の出力先は揃うが、**切り替え側は I/O の完了を待てない**。r5.4 では emit が gate を保持したまま書き切る。

```cpp
void AudioEngine::emitEvidenceTickNonRt (bool force) noexcept
{
    ... 間引きの判定（変更なし）...

    // 切り替え中は tick ごと行わない（新規受付を閉じている）
    if (! evidenceRootGate_.enter())
        return;

    GateLeave gateLeave { evidenceRootGate_ };      // 全 writer の完了まで gate を保持

    const std::filesystem::path& evidenceRoot = evidenceRoot_;   // gate が排他するので直接読める

    ... // epoch_reclaim_audit.json、retire_timeline.json
    evidenceExporter_.exportEvidence (telemetryPtr, 0,
                                      convo::isr::isForceEvidenceEmission(), evidenceRoot);
    worldLifecycleAudit_.tryDumpPeriodic (evidenceRoot);
    ... // world_retirement_telemetry.json
}
```

- `evidenceRoot_` は gate が閉じている間だけ書き換わる。emit は gate を保持している間だけ読むため、コピーの寿命を考えなくてよい。
- gate が閉じている間の tick は**丸ごと省略**する。production は gate を閉じないため、この分岐はテスト専用である。
- 5 種類の書き込みはすべて `evidenceRoot` を使う。書き込み中に root が変わることはない。

#### 11.5.5 EvidenceRootGate と切り替え（R8-1・R8-2・R9-1・R9-2）

```cpp
class EvidenceRootGate
{
public:
    // begin 用。active_ と noteInFlight_ を同じ区間で立てる（R9-1 の指摘）
    [[nodiscard]] bool enterPublish() noexcept
    {
        try
        {
            std::lock_guard<std::mutex> lock (mutex_);
            if (closing_)
                return false;
            ++active_;
            ++noteInFlight_;
            return true;
        }
        catch (...)
        {
            bumpGateFailure();
            return false;
        }
    }

    // begin の終端。noteInFlight_ は descriptor まで残す
    void leavePublish() noexcept
    {
        try
        {
            {
                std::lock_guard<std::mutex> lock (mutex_);
                if (active_ > 0) --active_;
                else bumpGateFailure();
            }
            condition_.notify_all();
        }
        catch (...) { bumpGateFailure(); }
    }

    // emit 用
    [[nodiscard]] bool enter() noexcept
    {
        try
        {
            std::lock_guard<std::mutex> lock (mutex_);
            if (closing_)
                return false;
            ++active_;
            return true;
        }
        catch (...) { bumpGateFailure(); return false; }
    }

    void leave() noexcept
    {
        try
        {
            {
                std::lock_guard<std::mutex> lock (mutex_);
                if (active_ > 0) --active_;
                else bumpGateFailure();
            }
            condition_.notify_all();
        }
        catch (...) { bumpGateFailure(); }
    }

    void noteEnd() noexcept
    {
        try
        {
            {
                std::lock_guard<std::mutex> lock (mutex_);
                if (noteInFlight_ > 0) --noteInFlight_;
                else bumpGateFailure();
            }
            condition_.notify_all();
        }
        catch (...) { bumpGateFailure(); }
    }

    [[nodiscard]] bool closeAndDrain (std::chrono::milliseconds timeout) noexcept
    {
        try
        {
            std::unique_lock<std::mutex> lock (mutex_);
            closing_ = true;
            return condition_.wait_for (lock, timeout, [this]
            {
                return active_ == 0 && noteInFlight_ == 0;
            });
        }
        catch (...)
        {
            bumpGateFailure();
            try
            {
                std::lock_guard<std::mutex> lock (mutex_);
                closing_ = false;
            }
            catch (...) { /* 閉じたまま。以後の切り替えは timeout で失敗する */ }
            return false;
        }
    }

    [[nodiscard]] bool open() noexcept           // 失敗の計上は呼出し側（R11-1）
    {
        if (consumeFailNextOpenForTest())        // テスト専用（マクロの内側）
            return false;                        // closing_ は変えない

        try
        {
            {
                std::lock_guard<std::mutex> lock (mutex_);
                closing_ = false;
            }
            condition_.notify_all();
            return true;
        }
        catch (...)
        {
            return false;                        // 閉じたまま（fail-closed）。計上しない
        }
    }

private:
    void bumpGateFailure() noexcept
    {
        convo::fetchAddAtomic (gateFailure_, std::uint64_t { 1 }, std::memory_order_relaxed);
    }

    std::mutex mutex_;
    std::condition_variable condition_;      // テスト用の切り替えでだけ待つ
    std::atomic<std::uint64_t> gateFailure_ { 0 };
    bool closing_ = false;
    int active_ = 0;                         // emit と begin の実行中
    int noteInFlight_ = 0;                   // begin 済みで descriptor 未完の publish 証跡
};
```

**失敗時の振る舞い（R9-2）**

| 関数 | 例外・異常 | 状態 | 結果 |
| --- | --- | --- | --- |
| `enterPublish` / `enter` | mutex 取得の例外 | 変化なし | `gateFailure_` +1、呼出し側はその tick / 登録を省略 |
| `leavePublish` / `leave` | mutex 取得の例外 | `active_` が残る | `gateFailure_` +1。以後の切り替えは drain の timeout で失敗する（無限待ちにはしない） |
| `noteEnd` | mutex 取得の例外 | `noteInFlight_` が残る | 同上 |
| `closeAndDrain` | 例外 | `closing_` を戻す（戻せなければ閉じたまま） | false。呼出し側は何も変えずに戻る |
| `open` | mutex 取得の例外 / 注入 | `closing_` が立ったまま | false を返すだけ。**計上は呼出し側**が `gateFailure_` と `reopenFailure_` を各 1 |

- `leave` などでカウンタが残った場合、**待つ側は必ず timeout で戻る**（`wait_for`）。永久に待つ経路は作らない。
- カウンタが残ったEngineでは、以後の `setEvidenceRootForTest` が失敗し続ける。テストは `restoreFailures()==0` と `gateFailure_==0` を要求するため、失敗は検出される。

**切り替え（R9-1 の例外安全を含む）**

```cpp
bool AudioEngine::setEvidenceRootForTest (const std::filesystem::path& root,
                                          std::chrono::milliseconds timeout)
{
    // (1) flush を排除する（既存の guard）
    if (! tryAcquireClosureFlushGuard (timeout))
    {
        bumpRootSwitchFailure();
        return false;
    }
    FlushGuardRelease guardRelease { *this };

    // gate は閉じたまま本体を実行し、最後に 1 回だけ開く（R10-2）
    const bool switched = [&]() -> bool
    {
        // (2) 新規受付を閉じ、emit と publish 証跡登録が 0 になるまで待つ
        if (! evidenceRootGate_.closeAndDrain (timeout))
        {
            bumpRootSwitchFailure();
            return false;
        }

        // (3) begin 済みの publish 証跡を旧 root へ書き切る（guard 保持前提の flush 本体）
        flushClosureEvidenceLocked (true);

        // (4) pending と inFlight が空でなければ中止（root は変えない）
        if (! lockClosureEvidence())
        {
            bumpRootSwitchFailure();
            return false;
        }
        const bool empty = ! closureEvidencePending_.present && ! closureEvidenceInFlightActive_;
        closureEvidenceMutex_.unlock();
        if (! empty)
        {
            bumpRootSwitchFailure();
            return false;
        }

        // (5) 新 root・新 path・新 slot をローカルで作る。ここで失敗しても状態は不変
        std::filesystem::path newRoot;
        std::filesystem::path newOutputPath;
        std::uint32_t newSlot = convo::isr::kNoClosureSlot;
        try
        {
            newRoot = root;
            newOutputPath = root / "closure_graph.json";
            newSlot = convo::isr::ClosureArtifactStore::instance().registerPath (newOutputPath);
        }
        catch (...)
        {
            bumpRootSwitchFailure();
            return false;                               // 3 つとも変更しない
        }

        if (newSlot == convo::isr::kNoClosureSlot)      // slot 容量超過も失敗として扱う
        {
            bumpSlotExhausted();
            bumpRootSwitchFailure();
            return false;                               // 3 つとも変更しない
        }

        // (6) 例外を投げない一括更新（path の swap は noexcept）
        evidenceRoot_.swap (newRoot);
        closureEvidenceOutputPath_.swap (newOutputPath);
        closureEvidenceSlot_ = newSlot;
        return true;
    }();

    // (7) 再開は 1 回だけ。失敗したら 2 つのカウンタへ 1 回ずつ計上する（open は計上しない）
    if (! evidenceRootGate_.open())
    {
        bumpGateFailure();
        bumpReopenFailure();
    }
    return switched;                     // 「3 メンバを差し替えたか」
}
```

- **戻り値の意味**: `true` は「`evidenceRoot_` / `closureEvidenceOutputPath_` / `closureEvidenceSlot_` の 3 つを差し替えた」ことを表す。gate の再開は別の事実であり、`open()` の成否で `reopenFailure` を計上する（R10-2）。
- `open()` が失敗した場合、gate は閉じたままである。emit と publish 登録は拒否される（fail-closed）。差し替えは取り消さない。次の `setEvidenceRootForTest` は `closeAndDrain` からやり直すため、そこで回復できる。
- **メンバを先に書き換えない。** 新 root・新 path・新 slot をローカルで完成させ、成功したときだけ `swap` で入れ替える。
- `registerPath` の `kNoClosureSlot` は切り替え失敗として扱う（R9-1）。`closureEvidenceSlotExhaustedCount_` に残す。
- `std::filesystem::path::swap` は `noexcept` なので、最後の更新は例外を投げない。
- 失敗した場合は 3 つとも元のまま。gate と guard は RAII で戻る。
- slot 登録は drain の後に行うため、中止した切り替えで slot を消費しない。

**同期の順序**

1. guard を取る。
2. gate を閉じ、`active_` と `noteInFlight_` が 0 になるまで待つ。
3. 旧 root へ flush する。
4. pending と inFlight が空であることを確認する。
5. 新 root・新 path・新 slot をローカルで作る（slot 容量超過は失敗）。
6. `swap` で確定し、gate を開き、guard を解放する。

**失敗時の状態**

| 失敗箇所 | pending | root / path / slot | gate | カウンタ |
| --- | --- | --- | --- | --- |
| guard 取得（timeout） | 不変 | 不変 | **そのまま**（`open()` を呼ばない） | `rootSwitchFailure` +1 |
| drain（timeout・例外） | 不変 | 不変 | 開く | `rootSwitchFailure` +1 |
| flush 失敗（空確認で中止） | 復元される | 不変 | 開く | flush のカウンタ、`rootSwitchFailure` +1 |
| 空確認の失敗 | 不変 | 不変 | 開く | `rootSwitchFailure` +1 |
| ローカル構築・slot 登録の例外 | 空 | 不変 | 開く | `rootSwitchFailure` +1 |
| slot 容量超過 | 空 | 不変 | 開く | `slotExhausted` +1、`rootSwitchFailure` +1 |
| 差し替え成功 | 空 | 新 root | 開く | 0（成功） |
| `open()` 失敗（**差し替え前・後のどちらでも**） | その時点の値 | その時点の値 | **閉じたまま** | `gateFailure` +1、`reopenFailure` +1 |

- 差し替え前の失敗でも、guard 取得失敗を除いて最後に `open()` を 1 回呼ぶ。したがって「差し替え前の失敗」でも gate が閉じたまま残ることがある。
- 表の gate 列が「開く」の行は、`open()` が成功した場合を書いている。`open()` も失敗した場合は最後の行（閉じたまま、`gateFailure` / `reopenFailure` が各 +1）になる。
- 戻り値・3 メンバ・gate・カウンタの 5 状態は §13.4 の表にまとめる。
- 差し替えに成功していれば、`open()` が失敗しても戻り値は true である（再開は別の事実）。


**デッドロックと待ち時間**

- `closeAndDrain` は gate の mutex を待つだけ。emit は gate の mutex を I/O 中に保持しない。
- `noteInFlight_` は descriptor が必ず減算する（`NoteEnd`）。カウンタが残った場合も timeout で戻る。
- timeout の既定は 2 秒（テスト用）。

#### 11.5.6 テスト用 RAII

```cpp
class ArtifactRootScopeForTest
{
public:
    // 構築は noexcept にしない（path のコピーと代入が例外を投げ得る。R7-3）
    ArtifactRootScopeForTest (AudioEngine& engine, const std::filesystem::path& root)
        : engine_ (engine)
        , previousPath_ (engine.closureEvidenceOutputPathForTest())
    {
        if (convo::exchangeAtomic (activeFlag(), true, std::memory_order_acq_rel))
        {
            convo::fetchAddAtomic (nestedRejections(), 1u, std::memory_order_relaxed);
            active_ = false;                    // 何も変えない（fail-closed）
            return;
        }

        active_ = true;
        try
        {
            const auto reopenBefore = engine_.reopenFailureCountForTest();
            swapped_ = engine_.setEvidenceRootForTest (root, std::chrono::milliseconds (2000));
            reopened_ = (engine_.reopenFailureCountForTest() == reopenBefore);
        }
        catch (...)
        {
            // 構築が例外で終わると dtor は呼ばれない。フラグをここで戻して再送出する（R9-1）
            convo::publishAtomic (activeFlag(), false, std::memory_order_release);
            active_ = false;
            throw;
        }
    }

    ~ArtifactRootScopeForTest() noexcept
    {
        if (! active_)
            return;

        try
        {
            const auto previousRoot = previousPath_.empty()
                                          ? convo::isr::artifactRoot()
                                          : previousPath_.parent_path();
            const auto reopenBefore = engine_.reopenFailureCountForTest();
            const bool restored = engine_.setEvidenceRootForTest (previousRoot,
                                                                  std::chrono::milliseconds (2000));
            const bool reopened = (engine_.reopenFailureCountForTest() == reopenBefore);
            if (! restored || ! reopened)
                convo::fetchAddAtomic (restoreFailures(), 1u, std::memory_order_relaxed);
        }
        catch (...) { convo::fetchAddAtomic (restoreFailures(), 1u, std::memory_order_relaxed); }

        convo::publishAtomic (activeFlag(), false, std::memory_order_release);
    }

    ArtifactRootScopeForTest (const ArtifactRootScopeForTest&) = delete;
    ArtifactRootScopeForTest& operator= (const ArtifactRootScopeForTest&) = delete;

    // 差し替えと再開の両方が成功したときだけ true（R11-3）
    [[nodiscard]] bool valid() const noexcept { return active_ && swapped_ && reopened_; }
    [[nodiscard]] bool swapped() const noexcept { return swapped_; }       // 診断用
    [[nodiscard]] bool reopened() const noexcept { return reopened_; }     // 診断用

    static std::atomic<bool>& activeFlag();
    static std::atomic<std::uint32_t>& nestedRejections();
    static std::atomic<std::uint32_t>& restoreFailures();

private:
    AudioEngine& engine_;
    std::filesystem::path previousPath_;    // closure_graph.json を含むファイル path
    bool active_ = false;
    bool swapped_ = false;
    bool reopened_ = false;
};
```

- 復元は `setEvidenceRootForTest` の 1 回で行う。同関数が drain・flush・空確認を済ませてから差し替えるため、単独の force flush では得られない完了保証がある（R7-2）。戻り値が true でも `reopenFailure` が増えていれば失敗として数える（R10-2）。
- `valid()` は「3 メンバの差し替え」と「gate の再開」の両方を要求する（R11-3）。再開に失敗した scope は `valid()==false` になり、`REQUIRE(scope.valid())` で停止する。差し替えだけが済んだ状態は `swapped()` で読める。
- 復元時の判定も同じ 2 条件（`restored` と `reopenFailure` の差分）を使う。
- **構築に `noexcept` を付けない**（R7-3）。dtor だけ `noexcept` とし、内部で捕捉して `restoreFailures()` に残す。
- ネストは許可しない。2 つ目は状態を変えずに拒否する。

#### 11.5.7 テストの書き方

```cpp
{
    ArtifactRootScopeForTest scope (engine, tempDir);
    REQUIRE (scope.valid());
    ... publish / timerCallback / 確認 ...
}
REQUIRE (convo::consumeAtomic (ArtifactRootScopeForTest::restoreFailures()) == 0);
```

- T14 は cwd を変えない（指摘 A7 の不承認に対応）。
- T21 は 6 種類の artifact を `tempA` で確認し、`tempB` とリポジトリの `evidence/` に漏れが無いことを確認する。
- T21e・T21f は emit の I/O 中、T21g は begin 後 descriptor 前の競合を固定する（§13.2）。
- production では誰も `setEvidenceRootForTest` も pause 用の seam も呼ばない。

## 12. Timer / shutdown の呼び出し順序

### 12.1 Timer

```cpp
flushClosureEvidenceNonRt (false);
emitEvidenceTickNonRt (false);
```

- exporter は `emitEvidenceTickNonRt` の内部（`Commit.cpp:746`）で走る。flush を先に置くことで、同じ tick の実測が assessment に載る。
- `emitEvidenceTickNonRt` の 1 秒間引き（`Commit.cpp:690-697`）は変更しない。**publish callback も `emitEvidenceTickNonRt(false)` を呼ぶ（459 行）ため、publish 直後の tick は間引かれ得る**。T14 は「publish 直後に必ず manifest が更新される」ことを期待しない。T14 では `resetEvidenceEmitThrottleForTest()` で間引きを解除してから `timerCallback()` を呼ぶ（§13.4）。
- publish callback と precheck 拒否から flush を呼ばない。`emitEvidenceTickNonRt` の呼出し元集合は変えない。
- `emitEvidenceTickNonRt` は先頭で `evidenceRootGate_.enter()` を試し、実行中として数えたまま 5 種類の書き込みを終える（§11.5.4）。publish の begin 側は `enterPublish()` を使い、`active_` と `noteInFlight_` を同時に立てる。書き込み中は root が変わらない。
- publish callback では、emit の前に ticket の登録（§6.6.1）だけを行う。このため同じ callback の exporter は、登録済みでまだ書かれていない publish を `publish_ticket_mismatch` として観測する（§7.7 の過渡状態）。

### 12.2 `releaseResources`

237 `shutdownCoordinatorLoop()`（join）→ 238 `stopRebuildThread()` → 238 の直後に `flushClosureEvidenceNonRt(true)` → 422 / 896 / 994 の `emitEvidenceTickNonRt(true)`。force flush は 238 の後なので exporter は実測を見る。

早期 return（57 / 67 / 75 / 81）では 238 に到達しない。この場合は dtor が保証する。

### 12.3 `~AudioEngine`

189 `stopTimer()` → 198 join → 199 `stopRebuildThread()` → 199 の直後に `flushClosureEvidenceNonRt(true)`。publish は 198 で止まっているため、199 で pending を取り切れる。

### 12.4 最終 exporter

終了処理の `MainApplication::shutdown` は 288 live export → 314 `mainWindow.reset()`（dtor の flush を含む）→ 343 最終 `exportEvidence`。dtor の flush は最終 exporter より前に完了する。

### 12.5 重複・失敗

- 2 回目の force flush は pending が無いため何も書かない（`lastFlushTicks_` も動かさない）。
- flush の失敗はカウンタとログだけを残し、`releaseResources` の戻り値・例外・phase 遷移に影響しない。
- 既存 artifact は失敗時に変更されない。

## 13. テスト設計 T1〜T21

T1〜T10 を維持し、r3・r4 レビューの指摘に対応する T11〜T20 を加える。

### 13.1 配置と実行単位

`PublishPipelineIntegrationTests.cpp` の `main`（1504-1946）の構造に合わせる。

| 位置 | 制約 |
| --- | --- |
| `main` 冒頭（`--n1-analysis` の直後） | `parseHarnessSuiteSelector`（1600）と `argc > 1` の soak 分岐（1731-1736）より前に `--closure-evidence` を処理する |
| 既定スイート（1740-1833） | `testCallerDestroyTerminalDisposition()`（1932）より前に、純粋テストと軽いテストを置く |
| `--closure-evidence` | `runClosureEvidenceTests()` を呼び `0/1` を返す。`_exit` は使わない |

| テスト | 実行単位 |
| --- | --- |
| T1 / T2b / T3c / T6b / T6c / T15 / T18 | ctest 既定 |
| T2 / T3a / T3b / T4 / T5a / T5b / T6 / T7a / T7f / T8 / T11 / T12b / T12c / T13 / T14 / T19 / T21 / T21c / T21d / T21e / T21f / T21g / T21i / T21j / T21k / T21l / T21h（最後） | `--closure-evidence` |
| T2c / T5c / T7b〜T7e / T12a / T16 / T17 / T20 / T21b | `ISREvidenceExporterTests` |
| T9 | 手動（実装後に runId と結果を記録） |
| T10 | 静的（`git grep` と PowerShell 検証） |


harness の全テストは出力先と exporter root を `std::filesystem::temp_directory_path() / ("convopeq-closure-evidence-" + <pid> + "-" + <case>)` に注入する。**cwd は変えない**。

**実装時の補足（2026-11-26）**: 各 harness は `start()` の前に `setEvidenceRootForTest()` で
test root を設定する。`start()` の初期 publish を既定 root（`current_path()/evidence`）へ
flush させないためである。start 直後の pending は test root へ `flushNowForTest(true)` で
drain してから検証を始める。

manifest の `artifactDetail` を読むテスト（T12b / T12c / T13 / T14 / T19）だけ、既存の強制証跡
モード `setForceEvidenceEmission(true)` を RAII（`ForceEvidenceScope`）で有効にする。スコープ
終了時に以前の値へ戻し、Release の通常動作（`minimalEvidence`）は変えない。強制モードの外で
`minimalEvidence: true` かつ `artifactDetail` なしであることをテストで検査する。

### 13.2 テスト表

| # | 目的 | 手順 | 期待 |
| --- | --- | --- | --- |
| T1 | bootstrap のみでは書かない | 未初期化 engine。事前に置いた artifact を出力先に指定し `flushNowForTest(true)` | 内容と mtime が不変。`hasPendingForTest()==false`。`writeSuccess==0` |
| T2 | publish 成功後に実測を書く | start → rebuild publish を待つ → `flushNowForTest(true)` | `status=valid`、`nodeCount>=1`、`descriptorCoverageComplete=true`、`externalMutableDependencies=0`、`closureId==generation`、`provenance=runtime`、`runId` / `runToken` / `generatedAtNs` / `publishTicket` が現行値 |
| T2b | 抽出の等価性 | `buildDescriptorForTest` に 12 通りの World | node 数・nodeId・payloadTier・7 属性・edges・`closureId` が独立期待値と一致 |
| T2c | exporter が実測を壊さない | 一時 root に現在 token・現在 ticket の実測 artifact を置き `exportEvidence` を 2 回 | byte 一致。`measured=true` |
| T3a | precheck 拒否 | `firstIrDryCrossfadePending=true` かつ `fadingRuntimeUuid=0` の World で `runPublicationPrecheckNonRt` を直接呼ぶ | `false`、reject カウンタ +1、pending 無し、artifact 不変 |
| T3b | production admission 拒否 | (a) admission 閉鎖中の `commitRuntimePublication`、(b) `sequenceId=0` の intent | `didPublish` に到達しない。pending 無し。artifact 不変 |
| T3c | `fading == active` | `noteWorldForTest` に `runtimeUuid=5, fadingRuntimeUuid=5` の World | node 2（active + transition）、edges 1 本、`Valid`。artifact の `nodeCount=2`、`status=valid` |
| T4 | 複数 publish と世代 | 2 回 publish。間に flush を挟む／挟まない | artifact の `closureId` が最後の publish の `generation`。古い ticket が巻き戻さない |
| T5a | 通常終了の flush | publish 直後に `throttleTimerFlushForTest()` → `releaseResources()` | 238 の force flush だけで artifact が存在し `writeSuccess==1`。pending 空 |
| T5b | release を経ない dtor flush | publish → `releaseResources()` → `injectPendingForTest`（新 generation）→ engine 破棄 | dtor の flush で `closureId` が注入値に一致。pending 空 |
| T5c | stale の判定 | 他 token の artifact を置き `exportEvidence` | `measured=false`、`reason=run_token_mismatch`、内容と mtime 不変 |
| T6 | invalid descriptor の出力 | `injectPendingForTest`（空 nodes）→ `flushNowForTest(true)` | `status=invalid`、`validationErrors` 1 要素、`writeSuccess==1` |
| T6b | 検証器の等価性（§5.6 の 20 入力） | 既存 validator と新 validator | `Valid` か否かが一致 |
| T6c | 上限の分類（§5.6 の 5 入力） | 新 validator | `TooManyNodes` / `TooManyEdges` / `TooLarge` / `Invalid`（奇数 35）/ `Valid`。実数が一致 |
| T7 | 書き込み失敗 | 親をファイルにする | 例外なし、`writeFailure>=1`、旧 artifact byte 一致、pending 復元、tmp なし |
| T8 | 遅延測定 | 第15章 | 記録のみ |
| T9 | 既存 verifier | v3 / v10 を生成 artifact に適用 | 条件を変えずに PASS |
| T10 | 静的検査 | 第14章 | 成功 |
| T11 | Engine ごとに別の出力先 | A(P1) / B(P2)。A の ticket < B | 両方存在。どちらも skip されない |
| T12a | 書き込み順（Store 直接） | `writeMeasured(t1)` → `writeMeasured(t2)` → `writeMeasured(t1)` | 1・2 回目は `Written`、3 回目は `SkippedByNewerTicket`。ファイルは t2 の内容 |
| T12b | 最新登録の証跡なし | A(t1) publish → flush 成功 → B(t2) publish（flush しない）→ `emitEvidenceNowForTest(true)` | artifact は A。`measured=false`、`publish_ticket_mismatch`。B の pending は存在する |
| T12c | 後発 flush で回復 | T12b の後で B を flush → exporter | artifact は B。`measured=true` |

| T13 | 同一プロセス内 scope | scope 1 で publish → flush → `beginEvidenceScope()` → inspection | `measured=false`、`run_token_mismatch`。ファイル不変 |
| T14 | Timer の順序 | `setEvidenceRootForTest(temp)` → start → publish → `resetEvidenceEmitThrottleForTest()` → `timerCallback()` を 2 回（1 秒以内） | 1 回目で artifact が存在し manifest の closure が `measured=true`。2 回目は manifest の mtime 不変 |
| T15 | metadata の所有 | `ClosureArtifactMetadata` が `std::string` であることを `static_assert`。render 結果に値が含まれる | コンパイル時に所有型。JSON の値が一致 |
| T16 | exporter と writer の交錯 | 書き込みスレッド（ticket 増加）と読取りスレッド（inspection）を 200 回 | 常に完全な JSON。`malformed_json` を観測しない。最終は最大 ticket |
| T17 | `generatedAtNs` の検証 | (a) 欠落 (b) 0 (c) 負 (d) 非整数（文字列）(e) 正常 | (a)〜(d) は書き込み検証で `expectation_mismatch` となり書かない。assess は 4 つとも `measured=false`、reason `generated_at_missing`（内訳はカウンタ）。 (e) は書けて `measured=true` |

| T18 | `validateGraph` の副作用なし | walker の `validateGraph` を有効 descriptor で呼び、一時 root と `current_path()/evidence` に新規ファイルが無いことを確認 | ファイルが作られない |
| T19 | 登録が emit より前（B1） | A publish → flush → 実測を確認 → `resetEvidenceEmitThrottleForTest()` → B publish（callback 内の emit を走らせる）→ `emitEvidenceNowForTest(true)` | B publish の直後の時点で `latestIssued==t2`、artifact は A(t1)、`measured=false`、`publish_ticket_mismatch`。B の flush 後は `measured=true` |
| T20 | tmp の取り違えが無い（B2） | 2 スレッドが同じ Store に 500 回ずつ書く。A は常に壊れた JSON（`parseFailure`）、B は常に正しい JSON（別 path）。各 500 回の終了後 | B の artifact は常に完全な JSON。A の path に B の tmp が残らない。`storeException==0`。両者の内容が混ざらない |
| T21 | root の復元と 6 経路の網羅（R5-4・R6-3・R7-1・R9-3） | 復元値を記録 → `ArtifactRootScopeForTest(engine, tempA)` → publish と `timerCallbackForTest()` を 2 回 → scope 終了 → 復元値を再取得。続けて `tempB` の scope で 1 回 publish → 終了 | scope 中は 6 ファイル（`closure_graph.json`・`evidence_manifest.json`・`epoch_reclaim_audit.json`・`retire_timeline.json`・`world_retirement_telemetry.json`・`world_lifecycle_audit.json`）が `tempA` にだけある。終了後は Engine の出力先が記録値へ戻り、`tempB` の出力は `tempB` にだけある。リポジトリの `evidence/` は開始前の一覧と一致する。`restoreFailures()` の差分が 0 |
| T21b | プロセス単位の初期値（R5-4） | exporter テストの最初のケースで、`artifactRoot()` と Engine の既定出力先を読む | どちらも既定値。process 全体の上書きが存在しないため、前のテストの影響を受けない |
| T21c | ネストの拒否（R6-2） | 外側 scope の中で 2 つ目の scope を作る | 2 つ目は `valid()==false`、`nestedRejections()==1`、Engine の root は外側の値のまま |
| T21d | 切り替えの fail-closed（R7-2） | `holdFlushGuardForTest()` で flush guard を保持 → その状態で scope を終了 → guard を解放 → 手動で復元 | dtor は復元できず `restoreFailures()==1`、Engine の root は `tempA` のまま。guard 解放後の復元は成功し、`closureEvidenceRootSwitchFailureCount` が 1 以上 |
| T21e | emit 中の切り替え（短い timeout・R8-1） | 別スレッドで `emitEvidenceNowForTest(true)` を実行し、`pauseEmitInsideIoForTest()` で I/O 中に止める → `setEvidenceRootForTest(tempB, 100ms)` → 再開 → join | 切り替えは false、`rootSwitchFailure` +1、root は `tempA` のまま、`tempB` にファイルが無い。emit の 5 種類は `tempA` に揃う |
| T21f | emit 中の切り替え（長い timeout・R8-1） | 別スレッドで `emitEvidenceNowForTest(true)` を `pauseEmitInsideIoForTest()` で止める → 別スレッドで `setEvidenceRootForTest(tempB, 2s)` → 再開 → 両方 join | 切り替えは emit の完了後に true。emit の出力は `tempA` にだけあり、`tempB` に無い。root は `tempB` |
| T21g | begin 後 descriptor 前の切り替え（R8-2） | 別スレッドで `noteWorldForTest(world)` を実行し、`pausePublishBetweenBeginAndDescriptorForTest()` で止める → `setEvidenceRootForTest(tempB, 200ms)` → 再開 → 再度 `setEvidenceRootForTest(tempB, 2s)` | 1 回目は false（`noteInFlight>0`）、root は `tempA` のまま。2 回目は成功し、その publish の artifact が `tempA` に書かれている（`publishTicket` が一致）。`tempB` に closure は無い |
| T21h | slot 容量超過の切り替え失敗（R9-1） | Store に 64 経路を登録して容量を埋める → `setEvidenceRootForTest(tempB, 500ms)` | false、`slotExhausted` の差分 +1、Engine の root・出力先・slot は不変。このテストは `--closure-evidence` の最後に実行する（容量を消費するため） |
| T21i | 差し替え失敗の例外注入（R9-1） | `failNextRegisterPathForTest()` を armed にして `setEvidenceRootForTest(tempB, 2s)` → 例外が外へ出ないこと、root・出力先・slot が不変であること、`rootSwitchFailure` の差分 +1 を確認。続けて同じ Engine で `tempB` への切り替えを再実行 | 1 回目は false で状態不変、2 回目は true。`ArtifactRootScopeForTest` の `valid()` が false になった場合も、scope 終了後に `activeFlag()` が false に戻る（差分で確認） |
| T21j | begin 中の drain 不可（R8-2 の固定） | 別スレッドで `noteWorldForTest(world)` を実行し、`pausePublishAfterTicketRegistrationForTest()` で ticket 登録直後に止める → `setEvidenceRootForTest(tempB, 200ms)` → 再開 | 切り替えは false（`active_` が 0 でない）、Engine の root は不変。再開後は登録済み ticket の pending が flush され、`tempA` の artifact と ticket が一致する |
| T21k | 同一 path 再登録の slot 維持（R10-1） | `tempA` を登録して ticket 100 を書く → scope を閉じ、`tempB` の scope を経て `tempA` へ戻す → `slotForPathForTest(tempA/closure_graph.json)` を比較 → ticket 99 で `writeMeasured` | slot 番号が最初と同じ。`latestIssued` と `lastWritten` が維持され、ticket 99 は `SkippedByNewerTicket`。`slotCount_` が増えない |
| T21l | open 失敗の fail-closed と回復（R11-2・R12-1・R13-2） | (a) `failNextGateOpenForTest()` を armed にして `setEvidenceRootForTest(tempB, 2s)` → `emitEvidenceNowForTest(true)` と `noteWorldForTest(world)` を試す → arm なしで `setEvidenceRootForTest(tempC, 2s)` → `emitEvidenceNowForTest(true)`。(b) armed のまま `ArtifactRootScopeForTest scope(engine, tempD)` を作り、`scope.swapped()` / `scope.reopened()` / `scope.valid()` を読み、scope を閉じる。(c) `failNextRegisterPathForTest()` と `failNextGateOpenForTest()` を同時に armed にして `setEvidenceRootForTest(tempE, 2s)` → 注入なしで再試行 | (a) 1 回目は true、`gateFailure` と `reopenFailure` が各 +1、gate は閉じており emit も登録も行われない（`tempB` にファイルが無い）。2 回目は true で gate が開き、emit が `tempC` に 6 経路を書く。(b) `swapped()==true`、`reopened()==false`、`valid()==false`。破棄時は復元に成功し、`restoreFailures()` の差分 0、`isGateClosedForTest()==false`、`evidenceRootSnapshotForTest()` が scope 前の値に一致する。(c) 1 回目は false、`rootSwitchFailure` / `gateFailure` / `reopenFailure` が各 +1、3 メンバは不変、gate は閉じたまま。2 回目は true で gate が開き、root が `tempE` に変わる |


### 13.3 複数 Engine と scope のシナリオ

```
beginEvidenceScope() → T2   (engine A, P1)        token #1, ticket 1
beginEvidenceScope() → T4   (engine B, P1)        token #2, ticket 2
beginEvidenceScope() → T11  (A2: P1 / B2: P2)
beginEvidenceScope() → T12b, T12c (A3 / B3: Pshare)（同じ slot を共有）
beginEvidenceScope() → T19  (A4 / B4: Pshare)（登録順を固定）
beginEvidenceScope() → T5a, T5b
```

- T4 の開始時に P1 に残る T2 の artifact は token が違い、ticket も小さい。T4 が publish するまで `measured=false`、publish 後は ticket 2 が latest になり `measured=true`。
- T11 は P1 と P2 で slot が別。互いの ticket を参照しない。
- T12b は「登録は済んだが flush が済んでいない」、T12c は「後発 flush で回復する」、T19 は「登録が emit より前である」ことを固定する。T12a は Store を直接叩くため、Engine も scope も使わない。
- ticket を共有するテスト（T12b・T19）は、publish を逐次に呼んで登録順を固定する。並行に呼ぶと `latestIssued` は登録順で決まるため、期待値が実行ごとに変わる。
- T21・T21c・T21d は root の復元、6 種類の artifact の隔離、ネスト拒否、切り替えの fail-closed を固定する。


### 13.4 テスト専用 seam

| seam | 用途 |
| --- | --- |
| `setEvidenceRootForTest(root, timeout)` | root と出力先を差し替える。戻り値は 5 状態（下記） |
| `closureEvidenceOutputPathForTest()` | `closureEvidenceOutputPath_` の読み取り（RAII の復元値・T21） |
| `evidenceRootSnapshotForTest()` | 現在の `evidenceRoot_` をコピーで返す（T21） |
| `resetEvidenceEmitThrottleForTest()` | `rtAuxMutable_.lastEvidenceEmitHighResTicks` を 0 に戻し、次の `emitEvidenceTickNonRt` を必ず実行させる（T14） |
| `flushNowForTest(force)` | `flushClosureEvidenceNonRt(force)` |
| `timerCallbackForTest()` | `timerCallback()`（`AudioEngine.h:1330` は friend から呼べる。`DeferredPublicationTestAccess.h:304` に前例） |
| `noteWorldForTest(world)` | `noteClosurePublishBeginNonRt` → `noteClosureEvidenceDescriptorNonRt` の順に呼ぶ（T2b・T3c） |
| `injectPendingForTest(descriptor, generation, sequenceId)` | pending 注入。ticket と scope は注入時に採番し `notePublishedTicket` も呼ぶ |
| `hasPendingForTest()` | pending の有無 |
| `setEnabledForTest(bool)` | `note` の無効化（T8） |
| `throttleTimerFlushForTest()` | `lastFlushTicks_` を現在時刻にして timer 経路の flush を 1 秒止める（T5a） |
| `buildDescriptorForTest(world)` | builder の直接呼出し（T2b） |
| `countersForTest()` | engine と Store のカウンタ |
| `runPrecheckForTest(world)` | `runPublicationPrecheckNonRt`（T3a） |
| `emitEvidenceNowForTest(force)` | `emitEvidenceTickNonRt(force)`。**flush を伴わない**（T12b・T19） |
| `holdFlushGuardForTest()` / `releaseFlushGuardForTest()` | flush guard をテストから保持・解放する（T21d） |
| `pauseEmitInsideIoForTest()` / `resumeEmitInsideIoForTest()` | emit の I/O 中で待つ（T21e・T21f）。`CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS` の内側だけに存在 |
| `pausePublishBetweenBeginAndDescriptorForTest()` / `resumePublishEvidenceForTest()` | begin と descriptor の間で待つ（T21g）。同上 |
| `pausePublishAfterTicketRegistrationForTest()` / `resumePublishEvidenceForTest()` | begin の ticket 登録直後で待つ（T21j）。同上 |
| `failNextRegisterPathForTest()` | `ClosureArtifactStore::registerPath` を 1 回だけ例外にする（T21i）。Store のテスト専用 seam |
| `slotExhaustedCountForTest()` | `closureEvidenceSlotExhaustedCount_` を読む（T21h） |
| `reopenFailureCountForTest()` | `closureEvidenceReopenFailureCount_` を読む（RAII の復元判定・T21） |
| `failNextGateOpenForTest()` | 次の `open()` を 1 回だけ失敗させる（T21l・T21i の補助）。`CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS` の内側 |
| `isGateClosedForTest()` | gate の `closing_` を読む（T21l） |
| `gateFailureCountForTest()` | `gateFailure_` を読む（T21l） |
| `slotForPathForTest(path)` | 正規化済み path の slot 番号を返す（T21k） |


`setEvidenceRootForTest` の戻り値と gate の状態は、次の **5 状態**で表す（R13-1）。

| # | 状態 | 戻り値 | 3 メンバ | gate | カウンタ |
| --- | --- | --- | --- | --- | --- |
| 1 | guard 取得失敗 | false | 変更なし | そのまま（`open()` を呼ばない） | `rootSwitchFailure` +1 |
| 2 | gate 閉鎖後、差し替え前の失敗・再開成功 | false | 変更なし | 開く | `rootSwitchFailure` +1（slot 容量超過なら `slotExhausted` +1 も） |
| 3 | gate 閉鎖後、差し替え前の失敗・再開失敗 | false | 変更なし | 閉じたまま | `rootSwitchFailure` +1（slot 容量超過なら `slotExhausted` +1 も）、さらに `gateFailure` +1、`reopenFailure` +1 |
| 4 | 差し替え成功・再開失敗 | **true** | 変更済み | 閉じたまま | `gateFailure` +1、`reopenFailure` +1 |
| 5 | 差し替え成功・再開成功 | true | 変更済み | 開く | 増えない |

- **加算の規則**（R13-3(2)）。差し替え側の失敗では必ず `rootSwitchFailure` が +1 する。slot 容量超過のときは、それに**加えて** `slotExhausted` が +1 する（`/` の選択ではない）。その後に `open()` も失敗したときは、さらに `gateFailure` と `reopenFailure` が各 +1 する。
- `rootSwitchFailure` は差し替え側の失敗、`gateFailure` / `reopenFailure` は再開側の失敗であり、**別のカウンタ**である。状態 3 では両方が増える。
- 状態 1 だけは gate を閉じていないため `open()` を呼ばない。
- 状態 3・4 では gate が閉じたまま残る。次の `setEvidenceRootForTest` が `closeAndDrain` からやり直すため、そこで回復できる（T21l）。


identity の操作は Engine の seam を経由せず `ISREvidenceRunIdentity.h` を直接呼ぶ（`beginEvidenceScope()`、`evidenceRunTokenForScope()`）。

| ヘルパー | 用途 |
| --- | --- |
| `ArtifactRootScopeForTest(AudioEngine&, path)` | テスト側の RAII。構築で `setEvidenceRootForTest`、破棄で復元を呼ぶ。ネストは拒否する。`ClosureEvidenceTests.cpp` と `ISREvidenceExporterTests.cpp` に同じ構造体を置く（include 経路を増やさない） |


### 13.5 既存 main の制約

- `testCallerDestroyTerminalDisposition()`（1932）より後にテストを置かない。
- `--closure-evidence` は `return` で終了し、`_exit` を使わない。
- すべてのテストで cwd を変更しない。実行前後の `std::filesystem::current_path()` を比較して
  検査する（実装時の補足・2026-11-26）。リポジトリの `evidence/closure_graph.json` も
  mtime と内容の両方で不変を検査する。
- `STG8_ONLY=d2b` との同時指定は冒頭の分岐が先に評価されるため対象外。

## 14. CI 静的検証との整合

### 14.1 関数抽出の制約

`isr-verify-partial-semantic-update-prohibition.ps1:44-48` と `isr-verify-semantic-validity.ps1:42-46` は次の正規表現で precheck 本体を抽出する。

```
(?s)\[\[nodiscard\]\]\s+bool\s+AudioEngine::runPublicationPrecheckNonRt\(.*?\)\s+noexcept\s*\{(?<body>.*?)\n\}\s*\nvoid\s+AudioEngine::onRuntimePublishedNonRt
```

配置規則:

1. `runPublicationPrecheckNonRt`（141-326）と `onRuntimePublishedNonRt`（332-460）の間に新規メソッドを置かない。
2. 新規メソッドは `emitEvidenceTickNonRt`（688）の直前、`onRuntimeRetiredNonRt`（462-）の終端より後にまとめる。
3. `onRuntimePublishedNonRt` の内部に足すのは、**emit の直前の登録 1 行**と**末尾の構築 1 行**の 2 行だけにする。
4. `onRuntimePublishedNonRt(const RuntimePublishWorld& world)` のシグネチャ文字列を変えない。

4. `onRuntimePublishedNonRt(const RuntimePublishWorld& world)` のシグネチャ文字列を変えない。

### 14.2 atomic dot-call

- 新規カウンタは `std::atomic<std::uint64_t>` と `convo::fetchAddAtomic(..., relaxed)`。
- `latestIssued` の CAS は `convo::compareExchangeAtomic` を使う。
- `.load` / `.store` / `.fetch_add` を production に書かない。`seq_cst` を書かない。

### 14.3 実行する検証

| # | コマンド | 期待 |
| --- | --- | --- |
| V1 | `pwsh -File .github/scripts/isr-verify-partial-semantic-update-prohibition.ps1` | PASS |
| V2 | `pwsh -File .github/scripts/isr-verify-semantic-validity.ps1` | PASS |
| V3 | `pwsh -File .github/scripts/isr-verify-runtime-admission.ps1` | PASS |
| V4 | `pwsh -File .github/scripts/check-src-atomic-dotcall.ps1` | 実装前の 81 件を超えない |
| V5 | `pwsh -File .github/scripts/isr-verify-publication-atomicity.ps1` | PASS |
| V6 | `pwsh -File .github/scripts/isr-verify-runtime-world-identity.ps1` | PASS |

V4 の 81 件は本設計の作成時に実行して確認した（`RetirePerEntryRecorder.h`・`DeferredDeletionQueue.h`・`RetirePerEntryDump.cpp` の既存分）。

### 14.4 T10 の静的検査

| # | 検査 | 期待 |
| --- | --- | --- |
| S1 | `git grep -n "flushClosureEvidenceNonRt" -- src` | 6 行（宣言・定義・Timer・ReleaseResources・CtorDtor・seam） |
| S2 | `git grep -c "emitEvidenceTickNonRt" -- src` | 各ファイルの件数が実装前と一致（付録 B） |
| S3 | `git grep -n "emitClosureArtifact" -- src` | **0 行**（walker から書き込み API を削除した） |
| S4 | `git grep -n "writeMeasured\|inspectAndEnsurePlaceholder" -- src` | Store の定義 2、engine 1、exporter 1 のみ |
| S5 | `git grep -n "lastWrittenSequence_\|lastTicketByPath_" -- src` | 0 行 |
| S6 | `git grep -n "std::string_view" -- src/audioengine/ISRClosureGraphWalker.h` | `ClosureArtifactMetadata` に `string_view` が無い |
| S7 | `git grep -n "publishTicket" -- src` | 生成（walker）、検証（Store）、判定（Store）、期待値（flush）に限定 |
| S8 | `git grep -n "setArtifactRootForTest\|clearArtifactRootForTest\|artifactRootOverrideForTest" -- src` | **0 行**（r5.3 で廃止） |
| S9 | `git grep -n "tmpPathForCleanup_" -- src` | **0 行**（B2） |
| S10 | `onRuntimePublishedNonRt` の本体を抽出し、`noteClosurePublishBeginNonRt` の行 < `emitEvidenceTickNonRt` の行 | 登録が emit より前（B1） |
| S11 | `git grep -n "noteClosureEvidenceDescriptorNonRt\|noteClosurePublishBeginNonRt" -- src` | 宣言 2、定義 2、呼出し 2 のみ |
| S12 | `git grep -n -A1 "removeTmpBestEffort" -- src` | 宣言が `noexcept`、削除は `std::error_code` 版のみ |
| S13 | `git grep -n "scopeId" -- src/audioengine/ISREvidenceRunIdentity.h src/audioengine/ISRClosureArtifactStore.h src/audioengine/AudioEngine.h` | `scopeId` の型がすべて `std::uint64_t` |
| S14 | `git grep -n "closureEvidenceOutputPathForTest\|evidenceRootSnapshotForTest\|holdFlushGuardForTest" -- src` | 定義 3 と、RAII・T21 からの参照のみ（production から呼ばない） |
| S15 | `git grep -n "current_path" -- src/audioengine/AudioEngine.Commit.cpp src/audioengine/WorldLifecycleAudit.cpp` | **0 行**（変更後）。in-scope で既定 root を組み立てるのは `ISREvidenceExporter.cpp` の `artifactRoot()` 1 か所だけ |
| S16 | `emitEvidenceTickNonRt` の本体を抽出し `current_path` を検索 | 0 行（root は gate 保持中に `evidenceRoot_` をメンバ参照で使う） |
| S17 | `git grep -n "current_path" -- src/audioengine` の対象外合計 | **12 行**（`ReleaseResources.cpp` 1、`ISRDebugRuntime.cpp` 6、`ISRHB.cpp` 1、`ISRShutdown.cpp` 3、`RetireLatencyTeardownReporter.h` 1）。増加は新しい直接出力としてレビューする |
| S18 | `git grep -n "evidenceRootGate_" -- src` | 定義 1、`enterPublish` / `leavePublish` / `enter` / `leave` / `noteEnd` / `closeAndDrain` / `open` の呼出しのみ。`noteBegin` と `evidenceRootMutex_` は 0 行 |
| S19 | `git grep -n "enterPublish" -- src` / `git grep -n "gate_.noteBegin" -- src` | `enterPublish` は定義 1 と begin の 1 回。`noteBegin` は 0（統合済み） |
| S20 | `git grep -n "evidenceRoot_ =" -- src` / `git grep -n "evidenceRoot_.swap" -- src` | 代入は構築時の 1 か所だけ。切り替えは `swap` のみ |
| S21 | `git grep -n "evidenceRootGate_.open" -- src` / `git grep -n "bool open" -- src/audioengine/AudioEngine.h` | `open` は bool を返し、呼出しは差し替えの最後の 1 回だけ。`open` の内側で `gateFailure` を計上しない |
| S22 | `git grep -n "swapped_ && reopened_" -- src` | 1 行（`valid()` の定義）。差し替えと再開を分けて判定している |
S19 の**実装時の訂正（2026-11-26）**: `enterPublish` の出現は 5 行（定義 1、呼出し 2 =
`noteClosurePublishBeginNonRt` と M8 用のテスト専用 `gateCycleForTest`、コメント 2）。
設計時の「定義 1 と begin の 1 回」はテスト専用 seam を数えていない。



## 15. 性能測定

### 15.1 測定点と目標（既存の目標を維持）

| # | 対象 | 回数 | 目標 |
| --- | --- | --- | --- |
| M1 | descriptor builder | 各 10,000 | p99 < 10 µs |
| M2 | `validateClosureGraphNoAlloc` | 10,000 | p99 < 2 µs（参考） |
| M3 | note の pending 格納（mutex + swap + CAS） | 10,000 | p99 < 5 µs（参考） |
| M4 | `onRuntimePublishedNonRt` 全体 | 各 200 | 増分 p99 < 20 µs |
| M5 | `flushClosureEvidenceNonRt` 全体 | 1,000 | p99 < 2 ms |
| M6 | `timerCallback` 全体 | 各 100 | p99 増分 < 3 ms |
| M7 | dtor の flush | 5 | < 5 ms |

### 15.2 M5 の成立条件（指摘 A6）

各反復で次を満たすこと。

1. 新しい pending を注入する（ticket は直前より大きい）。
2. 注入時に `notePublishedTicket` も呼び、`latestIssued` を進める（進めないと `measured` の判定が動かず、G2 の経路を測れない）。
3. `flushNowForTest(true)` を呼ぶ。
4. 戻り値相当のカウンタで `writeSuccess` が +1 されている。
5. artifact の `publishTicket` が注入した ticket と一致する。
6. 直前の内容と異なる（`closureId` を変える）。

1〜4 が 1,000 回すべて成立しなければ、その測定は無効として報告する（部分的な `SkippedByNewerTicket` や空 flush を含む平均は出さない）。


### 15.3 M4 と M6 の条件

- M4 は `setEnabledForTest(true)` と `(false)` の 2 構成で publish 200 回ずつ。増分は合計差 / 200 と p99 差の両方で報告する。**M4 は実装受け入れの必須条件**であり、p99 の増分が 20 µs を超える場合は gate の取得方法を見直してから完了とする。
- M8（gate のオーバーヘッド）は `enterPublish` + `leavePublish` + `noteEnd` を 10,000 回。p99 < 1 µs を目標とし、production でも通る経路であることを確認する。
- M6 は `resetEvidenceEmitThrottleForTest()` を使い、flush と exporter が実際に走った tick を対象にする。走らなかった tick は分母から除き、その件数を併記する。
- 測定は Debug harness で行い、Release harness があれば再測する。他のビルド・テストと同時に走らせない。

### 15.4 変更しない基準

50 ms の retire latency 閾値、`N_req=59`、safety-regression、既存 verifier の閾値は変更しない。

## 16. 変更対象ファイル一覧

| ファイル | 種別 | 変更内容 |
| --- | --- | --- |
| `src/audioengine/ISRClosure.h` | 変更（追加のみ） | 5 状態の enum、`ClosureValidationResult`、上限定数、`validateClosureGraphNoAlloc` |
| `src/audioengine/ISRClosure.cpp` | 変更（追加のみ） | 確保なし・反復 DFS の実装 |
| `src/audioengine/ISRClosureGraphWalker.h` | 変更 | **`emitClosureArtifact` を削除**、`validateGraph` を検証のみに、`renderClosureArtifact` を追加、metadata は `std::string` 所有 |
| `src/audioengine/ISRClosureGraphWalker.cpp` | 変更 | JSON 生成を render へ移す。書き込みコードを削除 |
| `src/audioengine/ISRClosureArtifactStore.h` / `.cpp` | 新規 | slot テーブル（同一 path は既存 slot）、G1/G2、tmp + 検証 + rename、placeholder、snapshot。テスト専用 `failNextRegisterPathForTest` / `slotForPathForTest` |
| `src/audioengine/ISREvidenceRunIdentity.h` / `.cpp` | 新規 | processToken / runId / scope / runToken / ticket / nowNs |
| `src/audioengine/ISREvidenceExporter.cpp` | 変更 | closure 分岐を snapshot 経由に。`exportEvidence` と `writeLiveRuntimeEvidence` に root 引数（既定 `artifactRoot()`）を追加 |
| `src/audioengine/ISREvidenceExporter.h` | 変更 | `artifactRoot()` と、`exportEvidence` / `writeLiveRuntimeEvidence` の root 引数を宣言 |
| `src/audioengine/AudioEngine.h` | 変更 | 宣言、pending（ticket / scopeId）、inFlight、guard、slot、カウンタ（`rootSwitchFailure` / `slotExhausted` / `gateFailure` / `reopenFailure`）、`evidenceRoot_`、`EvidenceRootGate`、friend、seam（`setEvidenceRootForTest` / `closureEvidenceOutputPathForTest` / `evidenceRootSnapshotForTest` / `holdFlushGuardForTest` / `flushNowForTest` / `emitEvidenceNowForTest`）、pause hook（`CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS` の内側） |
| `src/audioengine/AudioEngine.Commit.cpp` | 変更 | 登録（emit の直前。`enterPublish` / `leavePublish`）、構築（末尾。`NoteEnd`）、emit の gate 保持と root 直読み、flush、write 補助 |
| `src/audioengine/WorldLifecycleAudit.h` / `.cpp` | 変更 | `tryDumpPeriodic(evidenceRoot)` に root を引数で渡す（固定の `current_path()/evidence` を廃止） |
| `src/audioengine/AudioEngine.Timer.cpp` | 変更（1 行追加） | flush を emit の前に置く |
| `src/audioengine/AudioEngine.Processing.ReleaseResources.cpp` | 変更（1 行） | 238 の直後に force flush |
| `src/audioengine/AudioEngine.CtorDtor.cpp` | 変更（1 行） | 199 の直後に force flush |
| `src/tests/AudioEngineHarness/ClosureEvidenceTests.cpp` | 新規 | T1〜T8・T11〜T15・T18・T19・T21・T21c〜T21l。`ArtifactRootScopeForTest` をローカルに持つ |
| `src/tests/AudioEngineHarness/PublishPipelineIntegrationTests.cpp` | 変更 | `--closure-evidence` の分岐、既定スイートへの純粋テスト |
| `src/tests/ISREvidenceExporterTests.cpp` | 変更 | T2c / T5c / T7b〜T7e / T12a / T16 / T17 / T20 / T21b、A-1 への `runToken` / `publishTicket` / `generatedAtNs` 追加、`ArtifactRootScopeForTest` をローカルに持つ |
| `CMakeLists.txt` | 変更 | 下記 |

### 16.1 CMake

| 箇所 | 変更 |
| --- | --- |
| `CONVOPEQ_ALL_SOURCES`（1968-） | `ISRClosureArtifactStore.cpp` と `ISREvidenceRunIdentity.cpp` を追加（`ConvoPeq` と `AudioEngineHarness` の両方に効く） |
| `AudioEngineHarness`（2780-2828） | `ClosureEvidenceTests.cpp` を追加 |
| `ISREvidenceExporterTests`（1521-1524） | `ISRClosureArtifactStore.cpp` と `ISREvidenceRunIdentity.cpp` を追加。juce_core は既存リンク（1542-1544）、include（1528）、definitions（1534-1537）は変更不要 |

テストターゲットの `ISREvidenceExporterTests` は walker をリンクしない（Store が JSON 文字列を受け取り、`renderClosureArtifact` はテストから呼ばない）。A-1 の fixture は `runId` / `runToken` / `generatedAtNs` / `publishTicket` を持つ実測 artifact を書き、`measured=true` を維持する。 root の上書きは `ArtifactRootScopeForTest` で解除し、T21b でプロセス開始時の既定値を確認する。

## 17. 既存仕様・gate の不変条件

| 対象 | 不変条件 |
| --- | --- |
| publish | 成否・順序・authority・metadata 確定・admission policy を変えない |
| `didPublish` / `willRetire` / `retire` | 順序と条件を変えない |
| precheck | 意味・拒否条件・state 遷移・reject カウンタを変えない。**書き込みだけを除く** |
| `emitEvidenceTickNonRt` | 本体・1 秒間引き・呼出し元集合を変えない（Timer 内の順序だけ変える） |
| verifier | v3 / v10 / provenance / consistency の条件・閾値・必須キー集合を変えない |
| schema | `closure_graph_v1` と `evidence_manifest_v1` を変えない |
| retire latency | 50 ms と `N_req=59` を変えない |
| evidence | 既存 run の証跡を上書き・削除しない |
| walker | ファイル書き込み API を持たない |
| ticket の登録 | 同じ publish callback の `emitEvidenceTickNonRt` より前。descriptor 構築の成否に依存しない |
| ticket の順序 | `acquireEvidenceTicket()` の発行順。物理的な publish 完了順を主張しない |
| 空 topology | その publish は `latestIssued` を進めない（§7.11） |
| tmp | path は書き込み呼出しのローカル変数。削除は `fileMutex_` の内側。`removeTmpBestEffort` は `noexcept` |
| evidence root | exporter と tick が同じ `artifactRoot()` を使う |
| root scope | Engine の出力先と exporter の上書きを同時に保存し、両方を復元する。ネストは拒否する |
| root の所有者 | Engine の `evidenceRoot_` 1 つ。process 全体の可変な上書きを持たない |
| root を使う書き手 | tick の 5 種類の書き込み（§4）と closure の flush が同じ root を使う |
| root の切り替え | flush guard → gate の順。emit と noteInFlight が 0 になるまで待ち、flush と空確認の後に差し替える。guard 取得失敗は false（gate はそのまま）、それ以外の差し替え前失敗は false で gate を開き直す（失敗すれば閉じたまま）。差し替え後は再開失敗でも true |
| root 隔離の範囲 | evidence tick の 6 経路。T21 は 6 ファイルを確認し、対象外は §11.5.1 の一覧 |
| 差し替えの原子性 | 新 root・新 path・新 slot をローカルで作り、成功時だけ `swap` で確定する |
| slot 容量超過 | `kNoClosureSlot` は切り替え失敗。3 つとも変更しない |
| gate の失敗 | 全関数が例外を握る。待ちは timeout 付きで、無限待ちにしない |
| 同一 path | 同じ slot を返し、`latestIssued` / `lastWritten` / `slotCount_` を変えない（§7.9） |
| gate 再開 | `open()` は bool を返すだけ。計上は呼出し側が 1 回行う |
| 計上 | 失敗を観測した側が 1 回だけ数える（二重計上しない） |
| RAII の `valid()` | 差し替えと再開の両方を要求する |
| 戻り値 | 差し替え前の失敗は false、差し替え成功は再開失敗でも true（5 状態で記述する） |


## 18. 実装着手前の確認事項

r5.9 レビューでは、§18.1 の 10 項目すべてが承認され、R13-3 の 2 点だけが実装着手前の修正として残った。

| 項目 | 判断 |
| --- | --- |
| §13.4 の 5 状態 | 承認 |
| §11.5.5 の gate 列と再開失敗 | 承認 |
| T21l(a)(b)(c) | 承認 |
| `open()` の計上責務 | 承認 |
| `valid()` と診断アクセサ | 承認 |
| `registerPath` と T21k | 承認 |
| `enterPublish` / `leavePublish` と S18・S19 | 承認 |
| M4 必須条件・M8 | 承認 |
| 空 topology と ticket 発行順 | 承認 |
| T21h の最後への配置 | 承認 |
| R13-3(1) 旧「3 状態」の記述 | 修正が必要 |
| R13-3(2) カウンタ説明の精度 | 修正が必要 |

r5.10 の対応は次のとおりである。

| 指摘 | r5.10 の対応 |
| --- | --- |
| R13-3(1) 旧「3 状態」 | §13.4 の seam 一覧を「5 状態（下記）」に、§17 の不変条件を「5 状態で記述する」に直した。§2 の R12-2 行は当時の要求の履歴なので変更していない |
| R13-3(2) カウンタ | 5 状態表の状態 2・3 を「`rootSwitchFailure` +1（slot 容量超過なら `slotExhausted` +1 も）」に直し、表の下に加算の規則（`slotExhausted` は `rootSwitchFailure` に追加される）を書いた |

### 18.1 最終確認をお願いする事項

1. §13.4 の 5 状態と、状態 2・3 のカウンタ（`rootSwitchFailure` に `slotExhausted` が加算される）と加算の規則（§13.4）。
2. §11.5.5 の失敗表が gate 列を持ち、`open()` 失敗が差し替え前・後の両方にあり得ると明記されていること（§11.5.5）。
3. T21l の (a)(b)(c)（c は失敗の重なりと回復）（§13.2）。
4. `open()` は失敗を返すだけで、計上は呼出し側が 1 回行うこと（§11.5.5）。
5. `valid()` が差し替えと再開の両方を要求し、`swapped()` / `reopened()` で内訳を読めること（§11.5.6）。
6. `registerPath` の 5 点の契約と T21k（§7.9・§13.2）。
7. `enterPublish` / `leavePublish` への統一と S18・S19（§14.4）。
8. M4 を実装受け入れの必須条件とし、M8 を追加すること（§15.3）。
9. 空 topology の定義と、ticket を「発行順」とすること（§7.3・§7.11）。
10. T21h を `--closure-evidence` の最後に実行すること（§13.1）。
11. §13.4 の seam 一覧・§17 の不変条件に「3 状態」の記述が残っていないこと（§13.4・§17）。

承認が得られるまで `src/` と CMake は変更しない。

## 付録 A. 参照したソースファイル

| ファイル | 確認した内容 |
| --- | --- |
| `src/audioengine/AudioEngine.h` | `RuntimeState`（150-230）、`timerCallback`（1330）、`engineInstanceId_`（6209）、`publicationSequenceCounter_`（2644）、採番（4008）、bridge（4054-4072）、`closureGraphWalker_`（6079）、friend（4198-4223） |
| `src/audioengine/AudioEngine.CtorDtor.cpp` | `engineInstanceId_`（78）、dtor（182-199）、clear bridge（421-426） |
| `src/audioengine/AudioEngine.Commit.cpp` | precheck（141-326）、早期 return（256-257）、descriptor（259-306）、tier（308-314）、`validateGraph`（316）、`onRuntimePublishedNonRt`（332-460）、publish の emit（459 行。関数の最終文）、tick の root（699 行）と 5 種類の書き込み（711 / 732 / 746 / 747 / 762 行）、`emitEvidenceTickNonRt`（688-）、tmp+rename（708-730） |
| `src/audioengine/AudioEngine.Init.cpp` | bootstrap の validate/publish（56-99） |
| `src/audioengine/AudioEngine.Timer.cpp` | `timerCallback`（584-）、emit（706） |
| `src/audioengine/AudioEngine.Processing.ReleaseResources.cpp` | 早期 return（57/67/75/81）、join（237）、stopRebuild（238）、emit（422/896/994） |
| `src/audioengine/AudioEngine.Processing.PrepareToPlay.cpp` | production publish が `commitRuntimePublication` 経由であること（171-182） |
| `src/audioengine/RuntimePublishExecutor.h` | `executePublish`（20-77） |
| `src/core/RuntimePublicationCoordinator.h` | `RuntimePublishAuthority::publishWorld` と validate（109-126）、production の実体が無いこと |
| `src/audioengine/ISRClosure.h` / `.cpp` | validator（10-99）、確保（22/47/78） |
| `src/audioengine/ISRClosureGraphWalker.h` / `.cpp` | `validateGraph`（20-29）と `emitClosureArtifact`（31-） |
| `src/audioengine/ISREvidenceExporter.cpp` | `writeTextFile`（29-40）、`nowNs`（62-68）、`runtimeRunId`（101-108）、`ensureArtifactRuntimeMetadata`（155-171）、`assessArtifact`（227-275）、placeholder（484-499）、ループ（544-584） |
| `src/tests/AudioEngineHarness/DeferredPublicationTestAccess.h` | friend から private を呼ぶ前例（297-312） |
| `src/tests/AudioEngineHarness/PublishPipelineIntegrationTests.cpp` | `main`（1504-1946）、selector（1218-1253、1600）、既定スイート（1740-1833）、`_exit`（1932-1944） |
| `src/tests/ISREvidenceExporterTests.cpp` | 一時 root（97-110）、A-1（114-163） |
| `CMakeLists.txt` | exporter テスト（1520-1544）、`CONVOPEQ_ALL_SOURCES`（1968-）、harness（2780-2828） |
| `.github/scripts/isr-verify-evidence-consistency.ps1` | `generatedAtNs` の要求（129-131） |
| `.github/scripts/isr-verify-evidence-provenance.ps1` | 必須集合（123-139）、measured（149-157）、runId（195-197） |
| `.github/scripts/isr-verify-partial-semantic-update-prohibition.ps1` / `isr-verify-semantic-validity.ps1` | precheck 本体の正規表現 |
| `.github/scripts/check-src-atomic-dotcall.ps1` | 禁止パターンと免除 |
| `JUCE/modules/juce_core/json/juce_JSON.cpp` | `JSON::parse (const String&, var&)` が `Result` を返す |

| `src/audioengine/AudioEngine.Processing.ReleaseResources.cpp` | 962 行の `current_path() / "evidence"`（`retire_trace_shutdown_last.json`）。対象外 |
| `src/audioengine/ISRDebugRuntime.cpp` | 62 / 72 / 85 / 159 / 173 / 235 行の診断 artifact。対象外 |
| `src/audioengine/ISRHB.cpp` / `ISRShutdown.cpp` / `RetireLatencyTeardownReporter.h` | `reader_registry_final.json`（158）、`shutdown_trace.json`（189 / 190 / 319）、`retire_latency_post_teardown.json`（132）。対象外 |
| `src/audioengine/WorldLifecycleAudit.cpp` | `tryDumpPeriodic` の出力先（10 行）が `current_path() / "evidence"` 固定であること |
| `src/audioengine/RuntimeBuilder.cpp` | `buildRuntimePublishWorld`（162-）、topology の写像（220-221）。`nullptr, nullptr` 指定で `runtimeUuid` と `fadingRuntimeUuid` が 0 になること |
| `JUCE/modules/juce_core/containers/juce_Variant.cpp` | `var::isInt` / `isInt64` / `isDouble`（555-561）、Int64 型のフラグ（201） |
| `JUCE/modules/juce_core/json/juce_JSON.cpp` | `parseNumber`（248-）、自己テスト（840-844）。int と int64 の使い分け |

## 付録 B. 実装前の grep 基準値（`0752b808`）

| パターン | ファイル:件数 |
| --- | --- |
| `emitEvidenceTickNonRt` | `AudioEngine.Commit.cpp:6`、`ReleaseResources.cpp:3`、`AudioEngine.Timer.cpp:6`、`AudioEngine.h:1`、`RuntimeHealthMonitor.cpp:1`、`WorldLifecycleAudit.h:1` |
| `emitClosureArtifact` | `ISRClosureGraphWalker.cpp:2`、`ISRClosureGraphWalker.h:1`（実装後は 0） |
| `validateGraph` | `ISRClosureGraphWalker.cpp:1`、`ISRClosureGraphWalker.h:1`、`AudioEngine.Commit.cpp:1` |
| `validateClosureGraph` | `ISRClosure.cpp:3`、`ISRClosure.h:1`、`ISRClosureGraphWalker.cpp:1`、`ISRRuntimePublicationCoordinator.cpp:1` |
| `flushClosureEvidence` | 0 |
| `publishTicket` | 0 |
| `setArtifactRootForTest` | 0 |
| `tmpPathForCleanup_` | 0（r4 で追加したが r5 で廃止） |
| `noteClosurePublishBeginNonRt` | 0 |
| `noteClosureEvidenceDescriptorNonRt` | 0 |
| `emitEvidenceNowForTest` | 0 |
| `artifactRoot` | `ISREvidenceExporter.cpp:7`（実装後は定義 1 が加わり、`AudioEngine.Commit.cpp:1` が加わる） |

T10 の S2 は実装後に `emitEvidenceTickNonRt` のファイル別件数がこの表と一致することを確認する。
