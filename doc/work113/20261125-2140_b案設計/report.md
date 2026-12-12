# 段階2 — 案 (b) 修正版の実装設計（実装は未承認）

> **改訂あり**: レビュー指摘 2 点（tick への flush 組み込み、`noexcept` builder）を反映した
> **v2 が `doc/work113/20261125-2146_b案設計v2/report.md`**。実装は v2 に従う。本書は履歴として残す。

- 作成: 2026-11-25 21:40
- 対象 HEAD: `53e39ce6`（ブランチ `impl/per-entry-20261125`、worktree clean、`git diff --check` clean）
- 位置づけ: **設計のみ**。`src/` は 1 行も変更していない。アプリ起動・追加測定も行っていない。
- 前提: 前回の実測（`doc/work113/20261125-2117_段階2実測/report.md`）で「`--cli-ir` では publish が起きず、
  さらに `runPublicationPrecheckNonRt` は production publish から呼ばれていない」ことを確認済み。
  本設計は Owner の方式判断（案 (b) の修正版）を受けて、実装可能な粒度まで落としたものである。

## 1. 前提の再確認（現物の全数）

| 要素 | 現物 |
| --- | --- |
| closure を書く唯一の関数 | `ClosureGraphWalker::emitClosureArtifact`（`ISRClosureGraphWalker.cpp:31`） |
| その呼出し元 | `ClosureGraphWalker::validateGraph`（同 24 行）のみ |
| `validateGraph` の呼出し元 | `AudioEngine::runPublicationPrecheckNonRt`（`AudioEngine.Commit.cpp:316`）のみ |
| `runPublicationPrecheckNonRt` の呼出し元 | `RuntimePublicationBridge::validatePublicationNonRt`（`AudioEngine.h:4066`）のみ |
| `validatePublicationNonRt` の呼出し元 | `AudioEngine.Init.cpp:69`（bootstrap）＋ `RuntimePublishAuthority<>::publishWorld`（`core/RuntimePublicationCoordinator.h:120`。**tests のみ**） |
| production の publish | `RuntimePublishExecutor::executePublish`（`RuntimePublishExecutor.h:20`）→ `authority.publish`（60 行）→ `bridge.didPublishRuntimeNonRt`（74 行）→ `willRetire` / `retire`（75-76 行）。validate は呼ばない |
| `didPublishRuntimeNonRt` の実体 | `AudioEngine::onRuntimePublishedNonRt`（`AudioEngine.Commit.cpp:332-460`）。末尾 459 行で `emitEvidenceTickNonRt(false)` |
| bootstrap World | `RuntimeBuilder::createBootstrapWorld`（`RuntimeBuilder.cpp:87-90`）で `runtimeUuid=0` / `fadingRuntimeUuid=0` |
| 1 秒 tick | `emitEvidenceTickNonRt(bool force)`（`AudioEngine.Commit.cpp:688`）。内部で 1 秒に間引く。force=true は `Commit.cpp:171`（precheck 拒否時）、`ReleaseResources.cpp:422/896/994`、`Timer.cpp:1028/1924/1947/2088` |
| 終了順 | `MainApplication::shutdown` は `emitLiveRuntimeEvidence()`（288 行）→ `mainWindow.reset()`（314 行、engine teardown）→ 最終 `exportEvidence`（343 行） |

## 2. 採用方式

**案 (b) 修正版**を採用する。publish の成否・順序・metadata には一切触れず、**publish 成功後に
immutable World から descriptor を作り、1 秒 tick で証跡化する**。

| 案 | 判断 | 根拠（コード） |
| --- | --- | --- |
| (a) publish 前 validate | 採らない | `RuntimeWorldAuthority::publish` は commit（metadata bake）→ publishAndSwap の順で、その直前の検査は metadata 確定前になる。`runPublicationPrecheckNonRt` は `semanticTransactionState` を Building にし（`Commit.cpp:157`）、拒否時に状態遷移と reject カウンタを更新する（159-173）ため、証跡目的で呼ぶと publish の意味論が変わる |
| **(b) publish 成功後に証跡** | **採用** | `executePublish` は成功時のみ `didPublishRuntimeNonRt(*newWorld)` を呼ぶ（`RuntimePublishExecutor.h:69-77`）。ここで観測する World は実際に swap 済みで immutable（`sealRecursively` は publish 前） |
| (c) exporter で再構成 | 採らない | 生成主体が exporter になり `provenance=runtime` の主張が変わる。B-11 A-1（生成主体が名乗る）と衝突する |

## 3. 実装設計

### 3.1 変更ファイル（予定）

| ファイル | 変更 |
| --- | --- |
| `src/audioengine/AudioEngine.Commit.cpp` | descriptor 構築の抽出、`onRuntimePublishedNonRt` からの pending 記録、tick での書き出し |
| `src/audioengine/AudioEngine.h` | 新規メソッド宣言、pending 用メンバ（mutex・descriptor・valid・出力先） |
| `src/tests/AudioEngineHarness/PublishPipelineIntegrationTests.cpp`（または新規 `ClosureEvidenceTests.cpp`） | §5 のテスト |

`ISRClosureGraphWalker.*`、`ISRClosure.*`、`RuntimePublishExecutor.h`、`RuntimeWorldAuthority` は変更しない。

### 3.2 descriptor 構築の抽出（実装条件 1）

`Commit.cpp:259-315` のブロックを次のメソッドへ移す（**挙動は同一**）。

```cpp
// AudioEngine.h（private）
[[nodiscard]] convo::isr::PayloadClosureDescriptor
buildClosureDescriptorFromWorld (const RuntimePublishWorld& world) const noexcept;
```

- 移す内容: `hasActive` / `hasFading` / `hasTransitionNext` の判定（252-257 は precheck 側に残す）、
  `closureId = generation != 0 ? generation : 1`（260-262）、node 生成（269-296）、edges（298-306）。
- precheck 側は `const auto closure = buildClosureDescriptorFromWorld (world);` に置換し、
  `validateGraph` と `precheckRuntimePublication` の呼出し順序・戻り値は変えない（316-320）。
- `world` は `const`、戻り値は値（vector 2 本のコピー／move）。publish 経路の確保は NonRT のみ。

### 3.3 publish 成功時の pending 記録（実装条件 2・3・4・7）

`onRuntimePublishedNonRt` の**末尾**（`emitEvidenceTickNonRt(false)` の後）に追加する。

```cpp
void AudioEngine::noteClosureEvidenceForPublishedWorldNonRt (const RuntimePublishWorld& world) noexcept
{
    // bootstrap / 空 topology は対象外（closure を作らない）
    if (world.topology.runtimeUuid == 0u && world.topology.fadingRuntimeUuid == 0u)
        return;

    try
    {
        auto closure = buildClosureDescriptorFromWorld (world);
        const bool valid = convo::isr::ClosureValidator{}.validateClosureGraph (closure);
        std::lock_guard<std::mutex> lock (closureEvidenceMutex_);
        closureEvidencePending_ = PendingClosureEvidence{ std::move (closure), valid, {}, true };
    }
    catch (...)
    {
        // 証跡生成の失敗は publish 済み World の処理に影響させない
    }
}
```

- `closureId` が 0 の World（generation 0）は `validateClosureGraph` が false を返すため `status=invalid` になる。
  bootstrap は topology 0 で先に除外する（条件 3）。
- publish が失敗した場合は `didPublish` が呼ばれないため pending も立たない（条件 4）。
- publish の戻り値・順序・metadata には触れない（条件 7）。

### 3.4 1 秒 tick での書き出し（実装条件 8・9）

`emitEvidenceTickNonRt` の間引き判定（`Commit.cpp:694-697`）を通過した後、既存の書き出し群の前に置く。

```cpp
    // ★ 段階2: publish 成功時に控えた closure を、1 秒 tick（＝publish 後処理の外）で書き出す。
    {
        PendingClosureEvidence pending{};
        {
            std::lock_guard<std::mutex> lock (closureEvidenceMutex_);
            if (closureEvidencePending_.valid)
            {
                pending = std::move (closureEvidencePending_);
                closureEvidencePending_ = PendingClosureEvidence{};
            }
        }

        if (pending.valid)
        {
            try
            {
                closureGraphWalker_.emitClosureArtifact (pending.closure, pending.validClosure,
                                                         pending.error, closureEvidenceOutputPath_);
            }
            catch (...)
            {
                // 出力失敗でも publish / retire を壊さない
            }
        }
    }
```

- 書き出しは **1 秒に 1 回**で、publish 直後の `willRetire` / `retire` の前には置かない（条件 8）。
- `emitEvidenceTickNonRt` は `noexcept` なので、内部の `try/catch` で完結させる（条件 9）。
- mutex は「pending の取り出し」だけに使い、ファイル I/O はロック外で行う。
- tick は publish 以外（`Timer.cpp:706` の定期呼び出し、`ReleaseResources` の force 呼び出し）からも入るため、
  publish が止まっても pending は 1 秒以内に書かれる。

### 3.5 shutdown での flush（実装条件 8 の担保）

- `ReleaseResources.cpp:422/896/994` と `Timer.cpp:1028/1924/1947/2088` が `emitEvidenceTickNonRt(true)` を
  呼ぶため、engine teardown 中に pending が flush される。
- 順序は `MainApplication::shutdown` の `mainWindow.reset()`（314 行、teardown）→ 最終 `exportEvidence`（343 行）
  なので、**最終 manifest の評価より前に artifact が存在する**。
- 実装時に「pending が残ったまま teardown が終わる経路」がないことをテストで確認する（§5 T5）。

### 3.6 同期と所有権

| 項目 | 設計 |
| --- | --- |
| 書き手 | CoordinatorLoop（NonRT worker）。`onRuntimePublishedNonRt` |
| 読み手 | 1 秒 tick（publish 経路・Timer・teardown のいずれか） |
| 共有 | `std::mutex` ＋ `PendingClosureEvidence{ PayloadClosureDescriptor closure; bool validClosure; std::string error; bool valid; }` |
| RT | 触れない（RT 経路に mutex も確保も追加しない） |
| 例外 | 構築・検証・出力をそれぞれ `try/catch(...)` で囲む（`noexcept` 関数の契約維持） |

### 3.7 出力先のテスト seam（実装条件 9 の試験用）

`ClosureGraphWalker::emitClosureArtifact` は `outputPath` を受け取れる（`ISRClosureGraphWalker.h:14`）。
engine に `std::filesystem::path closureEvidenceOutputPath_{}`（既定は空 = `current_path()/evidence/`）を持たせ、
テストからのみ差し替える。製品経路では空のままで挙動は変わらない。

### 3.8 証跡の主張範囲（Owner 指摘の反映）

現行 descriptor の node 属性は固定値（`kind=1, ownership=2, mutability=1, lifetime=2, hbDomain=1,
authority=1, allocator=1`。`Commit.cpp:269-281`）であり、実オブジェクトの ownership graph を走査した
ものではない。したがって本 artifact の主張は**「published World の topology から射影した closure」**で
あり、完全な ownership graph の測定ではない。この限定を次に残す。

- 実装コメント（`buildClosureDescriptorFromWorld` の直上）に明記する。
- 報告書（段階2 完了報告）に明記する。
- artifact の schema は変えない（`claimScope` 等の追加は v3/v10 の条件変更を伴うため、今回の範囲外）。

## 4. 実装条件への対応

| # | 条件 | 対応 |
| --- | --- | --- |
| 1 | descriptor 構築を独立関数へ | §3.2 `buildClosureDescriptorFromWorld` |
| 2 | publish 成功後の immutable World から構築 | §3.3 `onRuntimePublishedNonRt`（`didPublish` 経由、seal 済み） |
| 3 | bootstrap を対象外 | §3.3 の topology 0 早期 return（＋`closureId` 検証で二重に排除） |
| 4 | publish 失敗時は生成しない | `didPublish` が呼ばれないため pending が立たない |
| 5 | `runPublicationPrecheckNonRt` を呼ばない | 呼ばない（新規関数は precheck を参照しない） |
| 6 | `precheckRuntimePublication` を証跡目的で呼ばない | 呼ばない（`ClosureValidator::validateClosureGraph` のみ） |
| 7 | publish 成否を変えない | `onRuntimePublishedNonRt` は publish 完了後に呼ばれる。戻り値なし・例外は握る |
| 8 | 出力が後処理を妨げない | descriptor 構築のみ publish 経路、I/O は 1 秒 tick（§3.4） |
| 9 | 例外で publish/retire を壊さない | 全段 `try/catch(...)`、`noexcept` 維持 |
| 10 | bootstrap の空 World で既存 artifact を上書きしない | topology 0 で早期 return（§3.3） |

## 5. 検証計画（Owner の 7 ケース＋追加）

テストは `AudioEngineHarness`（実 AudioEngine＋CoordinatorLoop を起動する既存ターゲット）に置く。
`PublishPipelineIntegrationTests.cpp` と同じ main 形式（`bool testXxx()`）。

| # | 試験 | 手段 | 期待 |
| --- | --- | --- | --- |
| T1 | bootstrap World | engine 初期化のみ → tick(force) | `closure_graph.json` が walker 由来で生成されない（存在しない、または既存ファイルが不変） |
| T2 | production publish 成功 | rebuild を要求し publish 完了を待つ → tick(force) | artifact が存在し `status=valid`、`nodeCount>=1`、`descriptorCoverageComplete=true`、`externalMutableDependencies=0`、`closureId == generation` |
| T3 | publish 失敗 | 不正 closure（空 nodes）を publish させる、または拒否条件を作る | artifact を生成しない（mtime 不変）／publish の reject は従来どおり |
| T4 | 複数回 publish | 2 回 publish し、tick の間に差し込む | 2 回目の generation が artifact の `closureId` と一致（最新 publish を表す） |
| T5 | teardown での flush | publish 直後に teardown（tick を明示的に呼ばない） | 最終 manifest の前に artifact が存在（pending が残らない） |
| T6 | closure validation 失敗 | 不正 descriptor を注入（テスト seam） | publish は成功のまま（store が新しい World）、artifact は `status=invalid` |
| T7 | 出力失敗 | `closureEvidenceOutputPath` をディレクトリに向ける | 例外を投げず、publish も retire も完了する |
| T8 | 遅延測定 | §6 | publish 経路に I/O が無いこと、tick の増分が閾値内 |
| T9 | 既存条件の維持 | 生成 artifact に `isr-verify-v3.ps1` / `isr-verify-v10-ownership-cycle.ps1` | 既存条件のまま PASS（緩和しない） |

T9 は「artifact が生成できたこと」と「gate が通ること」を分けて記録する。

## 6. 遅延測定

Owner 指摘の「CoordinatorLoop の遅延」を、I/O と構築を分けて測る。

| 測定点 | 方法 | 目標 |
| --- | --- | --- |
| descriptor 構築（publish 経路に入る唯一の処理） | harness 内で `buildClosureDescriptorFromWorld` を 10,000 回呼び、p50/p99 を出す | p99 < 10 µs（確保 2 回のみ） |
| artifact 書き出し（tick） | `emitClosureArtifact` を temp path に 1,000 回呼ぶ | p99 < 2 ms |
| publish 経路の増分 | rebuild 連続 publish で `didPublish` 前後の `steady_clock` 差を、closure 証跡あり／なしで比較（なしはテスト用に `closureEvidenceOutputPath` ではなく pending を無効化する seam を使う） | p99 の増分 < 20 µs（I/O が入っていないことの確認） |
| tick の増分 | `emitEvidenceTickNonRt` の所要時間を 100 回計測 | p99 の増分 < 3 ms |

**retire latency への影響**: 既存の 50 ms 問題（`queue` 68 件中 40 件超）に対し、本変更は publish 経路に
I/O を足さず、tick は 1 秒に 1 回・数 KB の書き込みである。測定結果は段階3（retire latency emitter）の
判断材料として報告する。**閾値・判定条件は変更しない。**

## 7. ビルドとテスト

| 手順 | コマンド |
| --- | --- |
| ビルド（Debug） | `build.bat Debug msvc`（既存手順。PATH から Octave の mingw64 を外す） |
| 対象テスト | `build\Debug\AudioEngineHarness.exe closure-evidence`（新規フラグ。既存 main に分岐追加） |
| 既存回帰 | `ctest -C Debug`（現行 72 本の登録。新規ターゲットを足す場合は登録数が増える） |
| 証跡ゲート | `pwsh -File .github/scripts/isr-verify-v3.ps1`、`isr-verify-v10-ownership-cycle.ps1` |

`AudioEngineHarness` は 1 本の exe にシナリオを足す形式のため、新規ターゲットを増やさずに T1〜T8 を
`--flag` で呼べる形にする（ctest 登録数の変更を最小化）。

## 8. 生成 artifact が満たす値（v3 / v10 との整合）

| フィールド | 値 |
| --- | --- |
| `schema` | `closure_graph_v1` |
| `provenance` | `runtime`（walker が書く） |
| `status` | `valid`（`ClosureValidator` を通った場合） |
| `nodeCount` | 1〜3（active / fading / transition） |
| `edgeCount` | 0〜2 |
| `descriptorCoverageComplete` | `true`（全属性が非 0） |
| `externalMutableDependencies` | 0 |
| `runId` / `generatedAtNs` | exporter が補完（既存 `withRuntimeMetadata`） |

v3 は `descriptorCoverageComplete=true` と `externalMutableDependencies=0` と `status!=invalid` を要求するため、
上表を満たせば**条件を変えずに**通る。

## 9. 既知の限界・リスク

1. **主張範囲**: §3.8 のとおり topology projection であり、実オブジェクト ownership graph ではない。
2. **最新 publish のみ**: pending は 1 スロット。1 秒以内に複数 publish があると最後の 1 件だけが残る
   （artifact は 1 ファイルなので、上書きされる従来挙動と同等）。中間 publish の記録が必要なら別設計。
3. **測定は近似**: publish 経路の増分は harness の連続 publish で測る。実運用の p99 は段階3の
   測定基盤（per-entry）で確認する。
4. **`--cli-ir` 単独では publish が起きない**という前回の実測結果は変わらない。段階2 の実測では
   `--cli-rebuild` を併用するか、init rebuild が active な World を公開することを確かめる（§10）。
5. **テスト seam**（`closureEvidenceOutputPath`）は製品コードに残る。既定値では挙動が変わらないが、
   露出を最小にする（private ＋ テスト用 friend か、`CONVOPEQ_TEST_SEAMS` の内側に置く）。

## 10. 承認をお願いしたい事項（段階分離）

Owner の推奨どおり、次の 2 段階に分ける。

1. **今回の承認対象（案）**: 案 (b) 修正版の `src/` 実装＋ビルド＋ローカルテスト（T1〜T9）。
   アプリ起動を伴う実測は含めない。
2. **実装結果の確認後の別承認**: runtime evidence collector の実測 1 回。そのときの引数は
   `--verify-runtime-evidence-live --cli-run --cli-exit-ms 3000 --cli-ir sampledata/impulse.wav`
   に `--cli-rebuild` を加えた形を第一候補とする（IR ロード後の rebuild で active を持つ World を publish させる）。
   `--cli-rebuild` の追加は collector 側の 1 行で、`src/` の変更を伴わない。

実装に着手してよいかの判断をお願いします。承認が得られるまで `src/` は変更しません。
