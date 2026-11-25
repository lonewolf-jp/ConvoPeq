# 段階2 — 案 (b) 修正版の実装設計 v2（レビュー指摘 2 点を反映・実装は未承認）

- 改訂: 2026-11-25 21:46
- 対象 HEAD: `402b43f7`（ブランチ `impl/per-entry-20261125`、worktree clean、`git diff --check` clean）
- 位置づけ: **設計のみ**。`src/` は変更していない。ビルド・アプリ起動・実測も行っていない。
- 前版: `doc/work113/20261125-2140_b案設計/report.md`（本書が改訂版。前版は履歴として残す）

## 0. レビュー指摘への対応（要修正 2 点）

| # | 指摘 | 対応 |
| --- | --- | --- |
| 1 | `emitEvidenceTickNonRt()` に closure の flush を入れると、publish callback（`Commit.cpp:459`）と precheck 拒否（`Commit.cpp:171`）から到達するため「publish 経路に I/O を入れない」保証が崩れる | **専用 flush 経路に分離した**。汎用 tick からは closure の取り出しも書き出しも行わない。呼出しは「Timer の定期処理」「CoordinatorLoop join 後の teardown」「`~AudioEngine`（join 後）」の 3 箇所だけにし、publish callback と precheck 拒否からは**到達不能**にした（§3.4、§3.5） |
| 2 | `buildClosureDescriptorFromWorld` を `noexcept` にすると、`push_back` の例外が呼出し元に伝播せず `std::terminate()` になり、外側の `try/catch` が機能しない | **builder から `noexcept` を外した**。`noteClosureEvidenceForPublishedWorldNonRt`（`noexcept`）の `try/catch(...)` で構築・検証を捕捉する。`runPublicationPrecheckNonRt` の `noexcept` は既存契約のまま維持し、そこでの allocation failure が terminate になる挙動は**既存仕様で今回変更しない**（§3.6） |

その他のレビュー所見（T1〜T9 の具体化、`emitClosureArtifact` の出力失敗時の期待動作）は §5・§3.7 に反映した。

## 1. 前提の再確認（現物・変更なし）

| 要素 | 現物 |
| --- | --- |
| closure を書く唯一の関数 | `ClosureGraphWalker::emitClosureArtifact`（`ISRClosureGraphWalker.cpp:31`） |
| その呼出し元 | `ClosureGraphWalker::validateGraph`（同 24 行）のみ |
| `validateGraph` の呼出し元 | `AudioEngine::runPublicationPrecheckNonRt`（`AudioEngine.Commit.cpp:316`）のみ |
| `runPublicationPrecheckNonRt` の呼出し元 | `RuntimePublicationBridge::validatePublicationNonRt`（`AudioEngine.h:4066`）のみ |
| `validatePublicationNonRt` の呼出し元 | `AudioEngine.Init.cpp:69`（bootstrap）＋ `RuntimePublishAuthority<>::publishWorld`（`core/RuntimePublicationCoordinator.h:120`。**tests のみ**） |
| production publish | `RuntimePublishExecutor::executePublish` → `authority.publish`（`RuntimePublishExecutor.h:60`）→ `bridge.didPublishRuntimeNonRt`（74 行）→ `willRetire` / `retire`（75-76 行）。validate は呼ばない |
| `didPublish` の実体 | `AudioEngine::onRuntimePublishedNonRt`（`AudioEngine.Commit.cpp:332-460`、末尾 459 行で `emitEvidenceTickNonRt(false)`） |
| `emitEvidenceTickNonRt` の呼出し元 | `Commit.cpp:171`（precheck 拒否）／`Commit.cpp:459`（publish callback）／`Commit.cpp:651`／`ReleaseResources.cpp:422,896,994`／`Timer.cpp:706,1028,1924,1947,2088` |
| bootstrap World | `RuntimeBuilder::createBootstrapWorld`（`RuntimeBuilder.cpp:87-90`）で `runtimeUuid=0` / `fadingRuntimeUuid=0` |
| CoordinatorLoop の停止 | `shutdownCoordinatorLoop()`（`AudioEngine.Threading.cpp:434` の start と対、join は `CtorDtor.cpp:198` と `ReleaseResources.cpp:237`） |
| `~AudioEngine` の順序 | `CtorDtor.cpp:198` join → `199` `stopRebuildThread()` → 以降 drain |
| `releaseResources` の順序 | `237` join → `238` `stopRebuildThread()` → drain 群 → `991` ShutdownComplete → `992` `emitShutdownTrace()` → `994` tick(force) |
| `releaseResourcesForReconfigure` | CoordinatorLoop を止めない（`ReleaseResources.cpp:1021-1043`）→ flush 不要 |

## 2. 採用方式（変更なし）

**案 (b) 修正版**。publish 成功後の immutable World から descriptor を構築し、**publish callback の外**で証跡化する。
publish の成否・順序・metadata には触れない。

| 案 | 判断 | 根拠 |
| --- | --- | --- |
| (a) publish 前 validate | 採らない | `runPublicationPrecheckNonRt` は `semanticTransactionState` を Building にし（`Commit.cpp:157`）、拒否時に Rejected 遷移＋reject カウンタ＋tick(force) を行う（159-173）。metadata 確定前の検査にもなる |
| **(b) publish 成功後に証跡** | **採用** | `executePublish` は成功時のみ `didPublishRuntimeNonRt(*newWorld)` を呼ぶ（`RuntimePublishExecutor.h:69-77`） |
| (c) exporter で再構成 | 採らない | 生成主体が exporter になり `provenance=runtime` の主張が変わる（B-11 A-1 と衝突） |

## 3. 実装設計（改訂）

### 3.1 変更ファイル（予定）

| ファイル | 変更 |
| --- | --- |
| `src/audioengine/AudioEngine.Commit.cpp` | descriptor 構築の抽出、pending 記録（`onRuntimePublishedNonRt`）、専用 flush の実装、**tick には追加しない** |
| `src/audioengine/AudioEngine.h` | 新規メソッド宣言（builder / note / flush）、pending・mutex・出力先・失敗カウンタのメンバ |
| `src/audioengine/AudioEngine.Timer.cpp` | 定期処理（`timerCallback`、706 行の直後）から flush(false) を 1 行呼ぶ |
| `src/audioengine/AudioEngine.Processing.ReleaseResources.cpp` | `238` の直後（join 後）に flush(true) を 1 行呼ぶ |
| `src/audioengine/AudioEngine.CtorDtor.cpp` | `199` の直後（join 後）に flush(true) を 1 行呼ぶ |
| `src/tests/AudioEngineHarness/…` | §5 のテスト（T1〜T9） |

`ISRClosureGraphWalker.*`、`ISRClosure.*`、`RuntimePublishExecutor.h`、`RuntimeWorldAuthority`、`emitEvidenceTickNonRt` の本体は変更しない。

### 3.2 descriptor 構築の抽出（条件 1）

```cpp
// AudioEngine.h（private）— noexcept を付けない（vector の push_back が例外を投げ得る）
[[nodiscard]] convo::isr::PayloadClosureDescriptor
buildClosureDescriptorFromWorld (const RuntimePublishWorld& world) const;
```

- `Commit.cpp:259-315` のブロック（`closureId`、node 3 種、edges）をそのまま移す。`hasActive/hasFading/hasTransitionNext` の
  判定（252-257 の早期 return）は precheck 側に残す。
- precheck 側は `const auto closure = buildClosureDescriptorFromWorld (world);` に置換するだけ。
  `validateGraph` → `precheckRuntimePublication` の順序（316-317）、戻り値、`semanticTransactionState` の遷移は不変。
- **抽出の等価性**は T2b で固定する（同一 World から precheck 経由と新関数で得た descriptor の `closureId` / node 属性 /
  edges が一致）。

### 3.3 publish 成功時の pending 記録（条件 2・3・4・7）

`onRuntimePublishedNonRt` の**末尾**（459 行の `emitEvidenceTickNonRt(false)` の後）で、**記録だけ**行う。I/O はしない。

```cpp
void AudioEngine::noteClosureEvidenceForPublishedWorldNonRt (const RuntimePublishWorld& world) noexcept
{
    // bootstrap / 空 topology は対象外（既存 artifact に触れない）
    if (world.topology.runtimeUuid == 0u && world.topology.fadingRuntimeUuid == 0u)
        return;

    try
    {
        auto closure = buildClosureDescriptorFromWorld (world);     // ← 例外はここで捕捉する
        const bool valid = convo::isr::ClosureValidator{}.validateClosureGraph (closure);
        std::lock_guard<std::mutex> lock (closureEvidenceMutex_);
        closureEvidencePending_ = PendingClosureEvidence{ std::move (closure), valid, {}, true };
    }
    catch (...)
    {
        convo::fetchAddAtomic (closureEvidenceBuildFailureCount_, std::uint64_t{1}, std::memory_order_relaxed);
        // publish 済み World の処理には影響させない
    }
}
```

- `noteClosureEvidenceForPublishedWorldNonRt` は `noexcept`（内部の try/catch で完結）。呼出し先の builder は
  `noexcept` でないため、例外はここで確実に捕捉できる（指摘 2 の修正）。
- bootstrap は topology 0 で先に除外し、pending も既存 artifact も触らない（条件 3・10）。
- publish 失敗時は `didPublish` が呼ばれないため pending は立たない（条件 4）。
- publish の戻り値・順序・metadata を変えない（条件 7）。

### 3.4 専用 flush（条件 8）— 汎用 tick には入れない

```cpp
// AudioEngine.h（private）
void flushClosureEvidenceNonRt (bool force) noexcept;
```

```cpp
void AudioEngine::flushClosureEvidenceNonRt (bool force) noexcept
{
    PendingClosureEvidence pending{};
    {
        std::lock_guard<std::mutex> lock (closureEvidenceMutex_);
        if (! closureEvidencePending_.valid)
            return;                                   // pending が無ければ何もしない（I/O も時刻も触らない）

        const auto nowTicks = juce::Time::getHighResolutionTicks();
        if (! force && (nowTicks - closureEvidenceLastFlushTicks_) < juce::Time::secondsToHighResolutionTicks (1.0))
            return;                                   // 定期経路は 1 秒に 1 回まで

        closureEvidenceLastFlushTicks_ = nowTicks;
        pending = std::move (closureEvidencePending_);
        closureEvidencePending_ = PendingClosureEvidence{};
    }

    try { writeClosureEvidenceArtifact (pending); }   // §3.7（tmp + rename、失敗はカウンタ）
    catch (...) { convo::fetchAddAtomic (closureEvidenceWriteFailureCount_, std::uint64_t{1}, std::memory_order_relaxed); }
}
```

**呼出し元（この 3 箇所だけ）**:

| 箇所 | 引数 | 理由 |
| --- | --- | --- |
| `AudioEngine.Timer.cpp` の `timerCallback`（706 行 `emitEvidenceTickNonRt(false)` の直後） | `false` | MessageThread・100 ms 周期。publish callback ではない |
| `AudioEngine.Processing.ReleaseResources.cpp` の `238`（`stopRebuildThread()`）直後 | `true` | `237` で CoordinatorLoop を join 済み＝以後 publish は発生しない。pending の取りこぼしを防ぐ |
| `AudioEngine.CtorDtor.cpp` の `199`（`stopRebuildThread()`）直後 | `true` | `releaseResources` を経ない異常系の dtor 経路。`198` で join 済み |

- `emitEvidenceTickNonRt` の本体は**一切変更しない**。したがって `Commit.cpp:171`（precheck 拒否）と
  `Commit.cpp:459`（publish callback）から closure の I/O には到達しない。
- `releaseResourcesForReconfigure`（`1021-1043`）は CoordinatorLoop を止めないため flush を追加しない
  （pending は Timer 経路で書かれる）。
- **到達不能性は grep で確認できる不変条件**にする:
  `git grep -n flushClosureEvidenceNonRt -- src` の結果が上表の 3 箇所＋宣言・定義のみであること。

### 3.5 teardown の順序（T5 の根拠）

`AudioEngine::releaseResources()`（`ReleaseResources.cpp:34-1020`）:

1. `237` `shutdownCoordinatorLoop()` — **CoordinatorLoop を join**（in-flight の `executePublish` はここで完了する）
2. `238` `stopRebuildThread()`
3. `238` の直後に `flushClosureEvidenceNonRt(true)`（本書で追加）
4. `250` `joinProducers()` → drain 群 → `991` ShutdownComplete → `992` `emitShutdownTrace()` → `994` tick(force)

join 後は publish が発生しないため、3 で pending を取り切れば取りこぼしはない。artifact は最終
`exportEvidence`（`MainApplication.cpp:343`、`mainWindow.reset()` の後）より前に確定する。

`~AudioEngine`（`CtorDtor.cpp:178-`）: `198` join → `199` stopRebuildThread → `199` 直後に flush(true) → 以降 drain。

### 3.6 `noexcept` の扱い（指摘 2 の修正）

| 関数 | noexcept | 理由 |
| --- | --- | --- |
| `buildClosureDescriptorFromWorld` | **付けない** | `std::vector::push_back` が例外を投げ得る。付けると `std::terminate` になり捕捉できない |
| `noteClosureEvidenceForPublishedWorldNonRt` | 付ける | 内部 `try/catch(...)` で構築・検証の例外を捕捉する |
| `flushClosureEvidenceNonRt` | 付ける | 内部 `try/catch(...)`（I/O と rename） |
| `runPublicationPrecheckNonRt` | **既存のまま**（`Commit.cpp:141`） | 既存契約を変えない。**この関数の中で builder が投げた場合は従来どおり terminate**
（既存のインライン構築と同じ挙動）。この点は今回の変更で改善したとは扱わず、既存仕様として記録する |

### 3.7 出力と失敗時の期待動作（T7）

`emitClosureArtifact` は開けない場合に黙って return する（戻り値なし）。そのため engine 側で **tmp に書いて rename** し、
成否を判定する。

```
path = closureEvidenceOutputPath_（既定: current_path()/evidence/closure_graph.json）
tmp  = path + ".tmp"
create_directories(path.parent_path())
closureGraphWalker_.emitClosureArtifact (closure, valid, {}, tmp)
if (exists(tmp) && file_size(tmp) > 0) rename(tmp, path)    // 成功
else { remove(tmp); closureEvidenceWriteFailureCount_++ }
```

| 事象 | 期待動作 |
| --- | --- |
| 親ディレクトリを作れない／tmp を開けない | artifact を**置き換えない**。失敗カウンタ +1。例外を投げない。publish / retire は完了する |
| rename 失敗 | tmp を削除し、失敗カウンタ +1。artifact は旧内容のまま |
| 旧 artifact が残っている | 変更しない（stale）。`closureId`（generation）で古さを判別できる。**この点は残余リスク**（§9） |
| 成功 | `runId` / `generatedAtNs` は既存 exporter が補完する（`withRuntimeMetadata`） |

失敗カウンタ（`closureEvidenceWriteFailureCount_` / `closureEvidenceBuildFailureCount_`）は atomic で保持し、
テストから読めるようにする（製品では診断用。artifact の schema は変えない）。

### 3.8 出力先とテスト seam

`closureEvidenceOutputPath_`（既定 `current_path()/evidence/closure_graph.json`）を engine が持ち、テストからのみ差し替える。
walker の `outputPath` 引数を使うため、`current_path()` への依存は engine 側 1 箇所に閉じる。

### 3.9 証跡の主張範囲（変更なし）

node 属性は固定値（`kind=1, ownership=2, mutability=1, lifetime=2, hbDomain=1, authority=1, allocator=1`。
`Commit.cpp:269-281`）であり、**「published World の topology projection」**であって実オブジェクトの
ownership graph ではない。実装コメントと完了報告に明記し、schema は変えない。

## 4. 条件への対応（改訂）

| # | 条件 | 対応 |
| --- | --- | --- |
| 1 | descriptor 構築を独立関数へ | §3.2（`noexcept` なし） |
| 2 | publish 成功後の immutable World から構築 | §3.3（`didPublish` 経由、seal 済み） |
| 3 | bootstrap を対象外 | §3.3 の topology 0 早期 return（＋`closureId` 検証） |
| 4 | publish 失敗時は生成しない | `didPublish` が呼ばれないため pending が立たない |
| 5 | precheck を呼ばない | 呼ばない（builder と `ClosureValidator` のみ） |
| 6 | `precheckRuntimePublication` を証跡目的で呼ばない | 呼ばない |
| 7 | publish 成否を変えない | `onRuntimePublishedNonRt` は publish 完了後。戻り値なし・例外は捕捉 |
| 8 | 出力が後処理を妨げない | **専用 flush**（§3.4）。publish callback と precheck 拒否から到達不能。呼出しは Timer / join 後 teardown / dtor の 3 箇所 |
| 9 | 例外で publish/retire を壊さない | builder は `noexcept` なし＋呼出し側で捕捉、flush も捕捉、`noexcept` 契約維持 |
| 10 | bootstrap で既存 artifact を上書きしない | topology 0 で return（pending も作らない） |

## 5. 検証計画（改訂）

`AudioEngineHarness` に `closure-evidence` シナリオを追加（既存 main にフラグ追加。新規ターゲットは作らない）。

| # | 試験 | 期待 |
| --- | --- | --- |
| T1 | bootstrap のみ（publish なし）→ flush(true) | artifact を**生成しない**。既存ファイルを置いた状態でも**内容・mtime が不変**（条件 10） |
| T2 | rebuild publish 成功 → flush(true) | `status=valid`、`nodeCount>=1`、`descriptorCoverageComplete=true`、`externalMutableDependencies=0`、`closureId == generation`、`provenance=runtime` |
| T2b | 抽出の等価性 | 同一 World に対し precheck 経由の descriptor と `buildClosureDescriptorFromWorld` の戻り値が一致（`closureId` / node 7 属性 / edges） |
| T3 | publish 拒否（dry_crossfade 等の拒否条件を作る）→ flush(true) | pending が作られず artifact 不変。拒否の戻り値・reject カウンタは従来どおり |
| T4 | 2 回 publish し、間に flush を挟む／挟まない | 単一スロットの上書きが起き、artifact の `closureId` が**最後に publish された generation** と一致 |
| T5 | 最終 publish 直後に teardown（明示 flush なし） | `releaseResources` の join 後 flush で artifact が存在。`MainApplication` の最終 export より前に確定 |
| T6 | validation 失敗（空 nodes の descriptor を注入） | publish は成功（新しい World が swap 済み）、artifact は `status=invalid`、失敗カウンタは 0 |
| T7 | 出力失敗（出力先の親をファイルにして create_directories を失敗させる） | 例外なし、publish/retire 完了、失敗カウンタ +1、artifact 不変 |
| T8 | 遅延測定（§6） | publish 経路に closure I/O が無い。flush の増分が閾値内 |
| T9 | 生成 artifact に `isr-verify-v3.ps1` / `isr-verify-v10-ownership-cycle.ps1` | 既存条件のまま PASS（条件・閾値は変更しない） |

追加の静的確認（T10 相当）:

- `git grep -n flushClosureEvidenceNonRt -- src` が §3.4 の 3 箇所＋宣言/定義のみ。
- `git grep -n emitEvidenceTickNonRt -- src` の呼出し元に変更が無い（tick 本体も無変更）。

## 6. 遅延測定（改訂）

| 測定点 | 方法 | 目標 |
| --- | --- | --- |
| descriptor 構築（publish 経路で唯一増える処理） | harness で 10,000 回、p50/p99 | p99 < 10 µs |
| publish 経路に I/O が無いこと | `didPublish` 前後の `steady_clock` 差を closure pending あり／なしで比較（テスト seam で pending を無効化） | 差が測定誤差内（p99 < 20 µs） |
| 専用 flush（MessageThread） | `flushClosureEvidenceNonRt(true)` を 1,000 回（tmp+rename 込み） | p99 < 2 ms |
| Timer tick への影響 | `timerCallback` 全体の所要時間を 100 回、flush あり／なしで比較 | p99 の増分 < 3 ms |
| teardown への影響 | `releaseResources` の所要時間を flush あり／なしで比較 | 増分 < 5 ms（I/O 1 回分） |

retire latency への影響: 本変更は publish 経路に I/O を足さず、CoordinatorLoop の callback 内でも書かない。
既存の 50 ms 問題（`queue` 68 件中 40 件超）に対する追加要因にならないことを上表で示す。**閾値・判定条件は変更しない。**

## 7. ビルドとテスト（変更なし）

`build.bat Debug msvc` → `build\Debug\AudioEngineHarness.exe closure-evidence` → `ctest -C Debug`（現行 72 本）。
verifier は `pwsh -File .github/scripts/isr-verify-v3.ps1` と `isr-verify-v10-ownership-cycle.ps1`。

## 8. 生成 artifact が満たす値（変更なし）

`schema=closure_graph_v1`、`provenance=runtime`、`status=valid`、`nodeCount` 1〜3、`edgeCount` 0〜2、
`descriptorCoverageComplete=true`、`externalMutableDependencies=0`、`runId` / `generatedAtNs` は exporter が補完。
v3 の要求（coverage=true、deps=0、status!=invalid）を条件変更なしで満たす。

## 9. 残余リスク（改訂）

1. **主張範囲**: topology projection であり、実オブジェクト ownership graph ではない。
2. **単一スロット**: 1 秒以内の複数 publish は最後の 1 件だけが残る（artifact が 1 ファイルである従来挙動と同じ）。
3. **stale artifact**: 出力失敗時に旧 artifact が残ると、exporter が `runId` / `generatedAtNs` を補完して
   「今回の run の実測」に見える。`closureId`（generation）で判別できるが、gate はそこを見ない。別課題として記録する。
4. **precheck 側の allocation failure**: builder が `noexcept` でないため、precheck（`noexcept`）内で例外が出ると
   terminate する。**既存のインライン構築と同じ挙動**で、今回の変更で改善も悪化もしない。
5. **測定は近似**: publish 経路の増分は harness の連続 publish で測る。実運用の p99 は段階3で確認する。
6. **`--cli-ir` 単独では publish が起きない**: 前回の実測結果は変わらない。段階2 の実測では `--cli-rebuild` を
   併用するか、init rebuild が active な World を公開することを確かめる。

## 10. 承認をお願いしたい事項

前版と同じ段階分離を提案する。

1. **今回の承認対象（案）**: 案 (b) 修正版（本書 v2）の `src/` 実装＋ビルド＋T1〜T10。
   アプリ起動を伴う実測は含めない。
2. **実装結果の確認後の別承認**: runtime evidence collector の実測 1 回。引数は
   `--verify-runtime-evidence-live --cli-run --cli-exit-ms 3000 --cli-ir sampledata/impulse.wav --cli-rebuild`
   を第一候補とする（collector 1 行・`src/` 変更なし）。

承認が得られるまで `src/` は変更しない。
