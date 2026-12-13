# 段階2 — 案 (b) 修正版の実装設計 v2（レビュー指摘 2 点を反映・実装は未承認）

- 初版: 2026-11-25 21:46
- 改訂 r2: 2026-11-25 22:05（teardown の早期 return 精査、抽出範囲の訂正、T5 の分割）
- 確認した作業ツリー: `d639e763`（ブランチ `impl/per-entry-20261125`、worktree clean、`git diff --check` clean）。本書の改訂コミットはこの次
- 位置づけ: **設計のみ**。`src/` は変更していない。ビルド・アプリ起動・実測も行っていない。
- 前版: `doc/work113/20261125-2140_b案設計/report.md`（v1。レビューで 2 点差し戻され、本書で修正した）

## 0. レビュー指摘への対応

| # | 指摘 | 対応 |
| --- | --- | --- |
| 1 | `emitEvidenceTickNonRt()` に closure の flush を入れると、publish callback（`Commit.cpp:459`）と precheck 拒否（`Commit.cpp:171`）から到達するため「publish 経路に I/O を入れない」保証が崩れる | **専用 flush に分離した**。汎用 tick からは closure の取り出しも書き出しも行わない。呼出しは「`timerCallback`」「`releaseResources` の CoordinatorLoop join 直後」「`~AudioEngine` の join 直後」の 3 箇所だけで、publish callback と precheck 拒否からは**到達不能**（§3.4・§3.5）。到達不能性は grep で検査できる形にした |
| 2 | `buildClosureDescriptorFromWorld` を `noexcept` にすると `push_back` の例外が `std::terminate()` になり、外側の `try/catch` が機能しない | **builder から `noexcept` を外した**。`noteClosureEvidenceForPublishedWorldNonRt`（`noexcept`）の `try/catch(...)` で構築・検証を捕捉する。`runPublicationPrecheckNonRt` の `noexcept` は既存契約のまま維持し、そこでの allocation failure が terminate になる挙動は**既存仕様で今回変更しない**（§3.6） |
| 3 | T1 は既存 artifact を変更しないことまで確認する | T1 に「既存ファイルの内容・mtime が不変」を追加（§5） |
| 4 | T2 は抽出後の node / edge が既存と一致すること | T2b を追加（同一 World で precheck 経路と新関数の descriptor を比較）（§5） |
| 5 | T3 は `didPublishRuntimeNonRt()` が呼ばれない場合に pending が生成されないこと | §5 T3 に明記 |
| 6 | T4 は pending の上書きと generation の対応 | §5 T4 で generation 一致を確認 |
| 7 | T5 は `ReleaseResources` の最終 tick と CoordinatorLoop の停止・join の順序を現物コードで明記 | §3.5 で行番号付きに整理し、**早期 return 4 箇所**と dtor 経路の関係まで書いた。T5 を T5a / T5b に分割（§5） |
| 8 | T6 は publish 成功と validation 失敗を独立させる | §5 T6 で「store は新しい World のまま」「artifact は `status=invalid`」を別々に検査 |
| 9 | T7 は `emitClosureArtifact()` が開けない場合に黙って return するため、失敗時の期待動作を明確に | §3.7 で tmp + rename 方式にし、失敗カウンタと「旧 artifact を置き換えない」を定義（§5 T7） |
| 10 | T8 は publish 経路と専用 flush を分けて測る | §6 で 5 項目に分離（publish 経路に closure I/O が無いことの確認を含む） |
| 11 | T9 は v3 / v10 の条件・閾値を変えない | §5 T9・§8 で維持を明記 |
| 12 | §3・§5・§6 の再提示 | 本書 §3・§5・§6 |

## 1. 前提（現物・すべて行番号付きで確認済み）

| 要素 | 現物 |
| --- | --- |
| closure を書く唯一の関数 | `ClosureGraphWalker::emitClosureArtifact`（`ISRClosureGraphWalker.cpp:31`） |
| 出力先の決定 | `outputPath` が空なら `current_path()/evidence/closure_graph.json`（同 37-39） |
| 書き込み方式 | `create_directories(path.parent_path())` → `std::ofstream(path, binary\|trunc)`。開けなければ**黙って return**（同 41-47） |
| その呼出し元 | `ClosureGraphWalker::validateGraph`（同 24）のみ |
| `validateGraph` の呼出し元 | `AudioEngine::runPublicationPrecheckNonRt`（`AudioEngine.Commit.cpp:316`）のみ |
| `runPublicationPrecheckNonRt` の呼出し元 | `RuntimePublicationBridge::validatePublicationNonRt`（`AudioEngine.h:4066`）のみ |
| `validatePublicationNonRt` の呼出し元 | `AudioEngine.Init.cpp:69`（bootstrap）＋ `RuntimePublishAuthority<>::publishWorld`（`core/RuntimePublicationCoordinator.h:120`。**tests のみ**） |
| production publish | `PublishExecutor::executePublish`（`RuntimePublishExecutor.h:20`）→ `authority.publish`（60）→ `didPublishRuntimeNonRt(*newWorld)`（74）→ `willRetire`（75）→ `retire`（76）。validate は呼ばない |
| `didPublish` の実体 | `AudioEngine::onRuntimePublishedNonRt(const RuntimePublishWorld&)`（`AudioEngine.Commit.cpp:332`）。末尾 459 行で `emitEvidenceTickNonRt(false)` |
| descriptor 構築の現物 | `Commit.cpp:259-306`（`closureId` 260-262、node 3 種 283-296、edges 298-306）。**308-314 の `TieredPayloadDescriptor` は別物**で precheck 側に残す |
| node 属性 | 固定値 `kind=1, ownership=2, mutability=1, lifetime=2, hbDomain=1, authority=1, allocator=1`（269-281） |
| `hasTransitionNext` の定義 | `world.topology.fadingRuntimeUuid != 0`（226）。**hasFading と同じ導出**（既存の癖。抽出でもそのまま保持する） |
| precheck の早期 return | `!hasActive && !hasFading && !hasTransitionNext` → `true`（256-257）。`hasTransitionNext` が fading 由来なので、実質「`runtimeUuid==0 && fadingRuntimeUuid==0`」 |
| bootstrap World | `RuntimeBuilder::createBootstrapWorld`（`RuntimeBuilder.cpp:87-90`）で `runtimeUuid=0` / `fadingRuntimeUuid=0` |
| 1 秒 tick | `AudioEngine::emitEvidenceTickNonRt(bool force)`（`Commit.cpp:688`）。呼出し元は `Commit.cpp:171`（precheck 拒否）／`459`（publish callback）／`651`／`ReleaseResources.cpp:422,896,994`／`Timer.cpp:706,1028,1924,1947,2088` |
| Timer | `startTimer(100)`（`AudioEngine.Init.cpp:131`）、`stopTimer()`（`CtorDtor.cpp:189`）。`timerCallback`（`Timer.cpp:584`）は 706 行に到達するまで `return` を持たない |
| CoordinatorLoop の停止 | `shutdownCoordinatorLoop()`。呼出しは `ReleaseResources.cpp:237` と `CtorDtor.cpp:198` |
| `releaseResources` の早期 return | **57**（reconfigure pass）／**67**（Destroyed）／**75**（Unprepared）／**81**（Releasing）。238 行の flush は**これらを通過した通常経路でしか走らない** |
| `~AudioEngine` の順序 | 182 位相設定 → 185 `requestShutdown` → 189 `stopTimer()` → 198 `shutdownCoordinatorLoop()` → 199 `stopRebuildThread()` → 以降 drain |
| `releaseResources` の末尾 | 991 `ShutdownComplete` → 992 `emitShutdownTrace()` → 994 `emitEvidenceTickNonRt(true)` |
| 最終 manifest | `MainApplication::shutdown` は 288 `emitLiveRuntimeEvidence()` → 314 `mainWindow.reset()`（engine teardown）→ 343 最終 `exportEvidence` |
| 既存 artifact へのメタデータ補完 | `ensureArtifactRuntimeMetadata`（`ISREvidenceExporter.cpp:155-171`）が `runId` / `generatedAtNs` を補う。`provenance` は書き換えない（`withRuntimeMetadata` 120-139） |

## 2. 採用方式（変更なし）

**案 (b) 修正版**。publish 成功後の immutable World から descriptor を構築し、**publish callback の外**で証跡化する。
publish の成否・順序・metadata には触れない。

| 案 | 判断 | 根拠 |
| --- | --- | --- |
| (a) publish 前 validate | 採らない | `runPublicationPrecheckNonRt` は `semanticTransactionState` を Building にし（157）、拒否時に Rejected 遷移＋reject カウンタ＋tick(force) を行う（159-173）。metadata 確定前の検査にもなる |
| **(b) publish 成功後に証跡** | **採用** | `executePublish` は `committed==true` のときだけ `didPublishRuntimeNonRt(*newWorld)` を呼ぶ（`RuntimePublishExecutor.h:69-77`） |
| (c) exporter で再構成 | 採らない | 生成主体が exporter になり `provenance=runtime` の主張が変わる（B-11 A-1 と衝突） |

## 3. 実装設計

### 3.1 変更ファイル（予定）

| ファイル | 変更 |
| --- | --- |
| `src/audioengine/AudioEngine.Commit.cpp` | descriptor 構築の抽出（259-306）、pending 記録（`onRuntimePublishedNonRt` の末尾）、専用 flush の定義。**`emitEvidenceTickNonRt` の本体は無変更** |
| `src/audioengine/AudioEngine.h` | 新規メソッド宣言（builder / note / flush / write）、pending・mutex・出力先・失敗カウンタのメンバ |
| `src/audioengine/AudioEngine.Timer.cpp` | `timerCallback` の 706 行直後に `flushClosureEvidenceNonRt(false)` を 1 行 |
| `src/audioengine/AudioEngine.Processing.ReleaseResources.cpp` | 238 行（`stopRebuildThread()`）直後に `flushClosureEvidenceNonRt(true)` を 1 行 |
| `src/audioengine/AudioEngine.CtorDtor.cpp` | 199 行（`stopRebuildThread()`）直後に `flushClosureEvidenceNonRt(true)` を 1 行 |
| `src/tests/AudioEngineHarness/…` | §5 のシナリオ（既存 main にフラグ追加） |

`ISRClosureGraphWalker.*`、`ISRClosure.*`、`RuntimePublishExecutor.h`、`ISRRuntimeWorldAuthority.*`、`emitEvidenceTickNonRt` の本体は変更しない。

### 3.2 descriptor 構築の抽出（条件 1）

```cpp
// AudioEngine.h（private）— noexcept を付けない（vector の push_back が例外を投げ得る）
[[nodiscard]] convo::isr::PayloadClosureDescriptor
buildClosureDescriptorFromWorld (const RuntimePublishWorld& world) const;
```

- 移す範囲は **`Commit.cpp:259-306` だけ**（`closureId`、`hasActive` / `hasFading` / `hasTransitionNext` の導出、node 3 種、edges）。
- precheck 側に残すもの: 252-257 の早期 return、308-314 の `TieredPayloadDescriptor` 構築、316-320 の
  `validateGraph` → `precheckRuntimePublication` と拒否判定、322-324 の `Committed` 遷移。
- precheck 側の置換は `const auto closure = buildClosureDescriptorFromWorld (world);` の 1 行のみ。
  判定順序・戻り値・`semanticTransactionState` の遷移は変えない。
- `hasTransitionNext` は `fadingRuntimeUuid != 0` 由来（226）という既存の導出を**そのまま**関数内に置く。
  ここを直すと node 数と edges が変わり、v3 の想定（`nodeCount` 1〜3）を外れる可能性があるため、今回は触らない。
- **抽出の等価性は T2b で固定する**（同一 World から precheck 経由で得た descriptor と新関数の戻り値を比較）。

### 3.3 publish 成功時の pending 記録（条件 2・3・4・7）

`onRuntimePublishedNonRt` の**末尾**（459 行の `emitEvidenceTickNonRt(false)` の後）で、**記録だけ**行う。I/O はしない。

```cpp
void AudioEngine::noteClosureEvidenceForPublishedWorldNonRt (const RuntimePublishWorld& world) noexcept
{
    // 256-257 と同じ条件（hasTransitionNext は fadingRuntimeUuid 由来なので、実質この 2 つ）
    if (world.topology.runtimeUuid == 0u && world.topology.fadingRuntimeUuid == 0u)
        return;                                   // bootstrap・空 topology は既存 artifact に触れない

    try
    {
        auto closure = buildClosureDescriptorFromWorld (world);      // 例外はここで捕捉する
        if (closure.nodes.empty())
            return;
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

- builder は `noexcept` でないため、構築の例外はこの `catch` で確実に捕まる（指摘 2 の修正）。
- **descriptor の構築はロックの外**。ロック内は vector 2 本の move 代入だけで、占有時間は O(1)。
- bootstrap は topology 0 で先に除外し、pending も既存 artifact も触らない（条件 3・10）。
- publish 失敗時は `didPublish` が呼ばれないため pending は立たない（条件 4）。
- publish の戻り値・順序・metadata を変えない（条件 7）。この関数は値を返さず、例外も外へ出さない。
- 補足: production publish は precheck を通らないため、precheck が拒否する topology（`fading==active`）が
  publish され得る。この場合 builder は 288 行のガードで fading node を作らず、transition node だけを作る
  （`closureId=generation`、node 2 個、edges 1 本）ので、`ClosureValidator` は通る。T3 で確認する。

### 3.4 専用 flush（条件 8）— 汎用 tick には入れない

```cpp
// AudioEngine.h（private）
void flushClosureEvidenceNonRt (bool force) noexcept;

void AudioEngine::flushClosureEvidenceNonRt (bool force) noexcept
{
    PendingClosureEvidence pending{};
    {
        std::lock_guard<std::mutex> lock (closureEvidenceMutex_);
        if (! closureEvidencePending_.valid)
            return;                                   // pending が無ければ時刻も触らない

        const auto nowTicks = juce::Time::getHighResolutionTicks();
        if (! force && (nowTicks - closureEvidenceLastFlushTicks_)
                          < juce::Time::secondsToHighResolutionTicks (1.0))
            return;                                   // 定期経路は 1 秒に 1 回まで

        closureEvidenceLastFlushTicks_ = nowTicks;
        pending = std::move (closureEvidencePending_);
        closureEvidencePending_ = PendingClosureEvidence{};
    }

    try { writeClosureEvidenceArtifact (pending); }    // §3.7（tmp + rename）
    catch (...) { convo::fetchAddAtomic (closureEvidenceWriteFailureCount_, std::uint64_t{1},
                                        std::memory_order_relaxed); }
}
```

**呼出し元はこの 3 箇所だけ**:

| 箇所 | 引数 | 理由 |
| --- | --- | --- |
| `AudioEngine.Timer.cpp:706` の直後（`timerCallback` 内） | `false` | MessageThread・100 ms 周期。JUCE Timer の callback であり publish 経路ではない |
| `AudioEngine.Processing.ReleaseResources.cpp:238` 直後 | `true` | 237 の `shutdownCoordinatorLoop()` で join 済み＝以後 publish は起きない。pending の取りこぼしを防ぐ |
| `AudioEngine.CtorDtor.cpp:199` 直後 | `true` | 198 の join 後。`releaseResources` を通らない異常系と、`releaseResources` が早期 return した場合の最終保証 |

**到達不能性（レビュー確認対象）**:

- `emitEvidenceTickNonRt` の本体を**一切変更しない**。したがって `Commit.cpp:171`（precheck 拒否）と
  `Commit.cpp:459`（publish callback）から closure の取り出し・書き出しには到達しない。
- 専用 flush の呼出し元は上の 3 箇所のみ。いずれも publish callback の呼出し連鎖の外にある
  （`timerCallback` = JUCE Timer、`releaseResources` / `~AudioEngine` = 停止経路）。
- 検査コマンドと期待結果:
  `git grep -n flushClosureEvidenceNonRt -- src` → **宣言 1・定義 1・呼出し 3** の 5 行のみ。
  `git grep -n emitEvidenceTickNonRt -- src` → 呼出し元の集合が §1 の表と一致（今回の変更で増減しない）。
- `releaseResourcesForReconfigure`（1021-1043）は CoordinatorLoop を止めないため flush を追加しない
  （pending は `timerCallback` 経路で書かれる）。

### 3.5 teardown の順序と早期 return（T5 の根拠）

`AudioEngine::releaseResources()`（`ReleaseResources.cpp:34-1020`）:

1. 50 `terminalReleaseRequested_` を exchange。false なら 56 `releaseResourcesForReconfigure()` → **57 return**
2. 61-90 lifecycle を `Releasing` へ CAS。**67**（Destroyed）／**75**（Unprepared）／**81**（Releasing）で return
3. 95-233 shutdown phase・admission 閉鎖・publish 系の後処理
4. **237** `shutdownCoordinatorLoop()`（CoordinatorLoop を join。in-flight の `executePublish` はここで完了する）
5. **238** `stopRebuildThread()`
6. **238 の直後に `flushClosureEvidenceNonRt(true)`**（本書で追加）
7. 250 `joinProducers()` → drain 群 → 991 `ShutdownComplete` → 992 `emitShutdownTrace()` → 994 `emitEvidenceTickNonRt(true)`

`AudioEngine::~AudioEngine()`（`CtorDtor.cpp:170-`）:

1. 182-185 phase 設定・`requestShutdown`
2. **189** `stopTimer()`（以後 `timerCallback` は走らない）
3. **198** `shutdownCoordinatorLoop()`
4. **199** `stopRebuildThread()`
5. **199 の直後に `flushClosureEvidenceNonRt(true)`**（本書で追加）
6. 以降 drain（`drainAll` 等）

**早期 return の扱い（重要）**: `releaseResources` は 57 / 67 / 75 / 81 で返り得るため、238 の flush は
**通常経路でしか走らない**。最終保証は `~AudioEngine` の 199 直後の flush である。理由:

- アプリ終了は `MainApplication::shutdown` の 314 `mainWindow.reset()` で engine が破棄されるため、
  `releaseResources` の経路にかかわらず dtor は必ず走る。
- 189 の `stopTimer()` で Timer 経路は閉じるので、199 の flush が**最後の書き出し機会**になる。
- 最終 `exportEvidence` は 343（dtor の後）なので、artifact は manifest 評価より前に確定する。

したがって T5 は「通常経路（238）」と「早期 return 経路（dtor 199 のみ）」の 2 ケースに分ける。

### 3.6 `noexcept` の扱い（指摘 2 の修正）

| 関数 | noexcept | 理由 |
| --- | --- | --- |
| `buildClosureDescriptorFromWorld` | **付けない** | `std::vector::push_back` が例外を投げ得る。付けると `std::terminate` になり捕捉できない |
| `noteClosureEvidenceForPublishedWorldNonRt` | 付ける | 内部 `try/catch(...)` で構築・検証の例外を捕捉する |
| `flushClosureEvidenceNonRt` | 付ける | 内部 `try/catch(...)`（tmp 書き込み・rename） |
| `writeClosureEvidenceArtifact` | 付ける | filesystem の `error_code` 版だけを使い、例外を投げない。失敗は戻り値とカウンタで表す |
| `runPublicationPrecheckNonRt` | **既存のまま**（`Commit.cpp:141`） | 既存契約を変えない。この関数の中で builder が投げた場合は従来どおり terminate（既存のインライン構築と同じ）。**今回の変更で改善したとは扱わない** |

### 3.7 出力と失敗時の期待動作（T7）

`emitClosureArtifact` は `std::ofstream(path, trunc)` で**対象ファイルを直接切り詰める**ため、失敗時に
旧 artifact が壊れ得る。engine 側で tmp に書いてから rename する。

```
path = closureEvidenceOutputPath_（既定: current_path()/evidence/closure_graph.json）
tmp  = path に ".tmp" を足した名前（同一ディレクトリ）
closureGraphWalker_.emitClosureArtifact (closure, valid, {}, tmp)
tmp が存在しサイズ > 0 → error_code 付き rename(tmp, path) → 成功なら完了
それ以外             → remove(tmp) → closureEvidenceWriteFailureCount_ += 1
```

| 事象 | 期待動作 |
| --- | --- |
| 親ディレクトリを作れない／tmp を開けない | artifact を**置き換えない**。失敗カウンタ +1。例外を投げない。publish / retire は完了する |
| rename 失敗 | tmp を削除し、失敗カウンタ +1。artifact は旧内容のまま |
| 旧 artifact が残っている | 変更しない（stale）。`closureId`（generation）で古さを判別できる。**残余リスク**（§9-3） |
| 成功 | `runId` / `generatedAtNs` は既存 exporter（`ensureArtifactRuntimeMetadata`）が補完する |

失敗カウンタは atomic（`closureEvidenceBuildFailureCount_` / `closureEvidenceWriteFailureCount_`）で保持し、
テストから読む。artifact の schema は変えない。

### 3.8 出力先のテスト seam

`closureEvidenceOutputPath_`（既定は空＝walker の既定 `current_path()/evidence/closure_graph.json`）を engine が持ち、
テストからのみ差し替える。`current_path()` への依存は engine 側 1 箇所に閉じる。

### 3.9 証跡の主張範囲（変更なし）

node 属性は固定値（§1 の表）であり、**「published World の topology projection」**であって実オブジェクトの
ownership graph ではない。実装コメントと完了報告に明記し、schema は変えない（`claimScope` の追加は
v3 / v10 の条件変更を伴うため今回の範囲外）。

## 4. 条件への対応

| # | 条件 | 対応 |
| --- | --- | --- |
| 1 | descriptor 構築を独立関数へ | §3.2（範囲 259-306、`noexcept` なし、T2b で等価性） |
| 2 | publish 成功後の immutable World から構築 | §3.3（`didPublish` 経由。`sealRecursively` は publish 前 58 行） |
| 3 | bootstrap を対象外 | §3.3 の topology 0 早期 return（256-257 と同条件） |
| 4 | publish 失敗時は生成しない | `didPublish` が呼ばれないため pending が立たない |
| 5 | `runPublicationPrecheckNonRt` を呼ばない | 呼ばない（builder と `ClosureValidator` のみ） |
| 6 | `precheckRuntimePublication` を証跡目的で呼ばない | 呼ばない |
| 7 | publish 成否を変えない | `onRuntimePublishedNonRt` は publish 完了後。戻り値なし・例外は捕捉 |
| 8 | 出力が後処理を妨げない | 専用 flush（§3.4）。publish callback と precheck 拒否から到達不能。呼出しは 3 箇所 |
| 9 | 例外で publish/retire を壊さない | builder は `noexcept` なし＋呼出し側で捕捉、flush も捕捉、`noexcept` 契約維持 |
| 10 | bootstrap で既存 artifact を上書きしない | topology 0 で return（pending も作らない）。T1 でファイル不変を確認 |

## 5. 検証計画

`AudioEngineHarness` に `closure-evidence` シナリオを追加する（既存 main にフラグ追加。新規ターゲットは作らず、
ctest 登録数は 72 のまま）。テスト seam は `closureEvidenceOutputPath_` と失敗カウンタの読み出しだけ。

| # | 試験 | 期待 |
| --- | --- | --- |
| T1 | bootstrap のみ（publish なし）→ flush(true) | artifact を**生成しない**。既存ファイルを置いた状態でも**内容と mtime が不変** |
| T2 | rebuild publish 成功 → flush(true) | `status=valid`、`nodeCount>=1`、`descriptorCoverageComplete=true`、`externalMutableDependencies=0`、`closureId == generation`、`provenance=runtime` |
| T2b | 抽出の等価性 | 同一 World に対し precheck 経由の descriptor と `buildClosureDescriptorFromWorld` の戻り値が一致（`closureId` / node の nodeId・payloadTier・7 属性 / edges 列） |
| T3 | publish 拒否（early return 条件または `dry_crossfade_pending_without_transition` を作る）→ flush(true) | pending が作られず artifact 不変。拒否の戻り値と `publicationRejectCount_` は従来どおり |
| T4 | 2 回 publish し、間に flush を挟む／挟まない | 単一スロットの上書きが起き、artifact の `closureId` が**最後に publish された generation** と一致 |
| T5a | rebuild publish 直後に `releaseResources()`（明示 flush なし・Timer を止める） | 238 の flush で artifact が存在。`stopTimer()` 後でも書けている |
| T5b | `releaseResources` を早期 return させる（未 prepare 相当）→ dtor | 199 の flush で artifact が存在。pending が取り残されない |
| T6 | validation 失敗（空 nodes の descriptor を注入する seam） | publish は成功（store は新しい World）、artifact は `status=invalid`、`closureEvidenceWriteFailureCount_` は 0 |
| T7 | 出力失敗（親 path をファイルにして `create_directories` を失敗させる） | 例外なし、publish / retire 完了、失敗カウンタ +1、artifact は旧内容のまま |
| T8 | 遅延測定（§6） | publish 経路に closure I/O が無い。flush の増分が閾値内 |
| T9 | 生成 artifact に `isr-verify-v3.ps1` / `isr-verify-v10-ownership-cycle.ps1` | 既存条件のまま PASS（条件・閾値は変更しない） |
| T10 | 静的検査 | `git grep -n flushClosureEvidenceNonRt -- src` が 5 行（宣言・定義・呼出し 3）。`emitEvidenceTickNonRt` の呼出し元集合が §1 と一致 |

## 6. 遅延測定

| 測定点 | 方法 | 目標 |
| --- | --- | --- |
| descriptor 構築（publish 経路で唯一増える処理） | harness で 10,000 回、p50 / p99 | p99 < 10 µs |
| **publish 経路に closure I/O が無いこと** | `executePublish` の `didPublish` 前後の `steady_clock` 差を、pending 有効／無効の 2 構成で比較（無効化はテスト seam） | 差が測定誤差内（p99 の差 < 20 µs） |
| 専用 flush（MessageThread・tmp + rename 込み） | `flushClosureEvidenceNonRt(true)` を 1,000 回 | p99 < 2 ms |
| `timerCallback` への影響 | `timerCallback` 全体の所要時間を 100 回、flush あり／なしで比較 | p99 の増分 < 3 ms |
| teardown への影響 | dtor の flush 区間（join 後 1 回）を個別計測 | < 5 ms |

publish 経路の測定は「closure の I/O が混入していないこと」の確認が目的である。retire latency の既存課題
（`queue` 68 件中 40 件が 50 ms 超）に対する追加要因にならないことをこの表で示す。
**閾値・判定条件は変更しない。**

## 7. ビルドとテスト

`build.bat Debug msvc`（PATH から Octave の mingw64 を外す）→ `build\Debug\AudioEngineHarness.exe closure-evidence`
→ `ctest -C Debug`（現行 72 本）。verifier は `pwsh -File .github/scripts/isr-verify-v3.ps1` と
`pwsh -File .github/scripts/isr-verify-v10-ownership-cycle.ps1`。

## 8. 生成 artifact が満たす値（v3 / v10 との整合）

`schema=closure_graph_v1`、`provenance=runtime`、`status=valid`、`nodeCount` 1〜3、`edgeCount` 0〜2、
`descriptorCoverageComplete=true`、`externalMutableDependencies=0`、`runId` / `generatedAtNs` は exporter が補完。
v3 の要求（coverage=true、deps=0、status != invalid）を**条件変更なしで**満たす。

## 9. 残余リスク

1. **主張範囲**: topology projection であり、実オブジェクト ownership graph ではない。
2. **単一スロット**: 1 秒以内の複数 publish は最後の 1 件だけが残る（artifact が 1 ファイルである従来挙動と同じ）。
3. **stale artifact**: 出力失敗時に旧 artifact が残ると、exporter が `runId` / `generatedAtNs` を補完して
   今回の run の実測に見える。`closureId`（generation）で判別できるが gate はそこを見ない。別課題として記録する。
4. **precheck 側の allocation failure**: builder が `noexcept` でないため、precheck（`noexcept`）内で例外が出ると
   terminate する。**既存のインライン構築と同じ挙動**で、今回の変更で改善も悪化もしない。
5. **測定は近似**: publish 経路の増分は harness の連続 publish で測る。実運用の p99 は段階3で確認する。
6. **`--cli-ir` 単独では publish が起きない**: 前回の実測結果は変わらない。段階2 の実測では `--cli-rebuild` を
   併用するか、init rebuild が active な World を公開することを確かめる。

## 10. 承認をお願いしたい事項

前版と同じ段階分離を提案する。

1. **今回の承認対象（案）**: 案 (b) 修正版（本書 v2 r2）の `src/` 実装＋ビルド＋T1〜T10。
   アプリ起動を伴う実測は含めない。
2. **実装結果の確認後の別承認**: runtime evidence collector の実測 1 回。引数は
   `--verify-runtime-evidence-live --cli-run --cli-exit-ms 3000 --cli-ir sampledata/impulse.wav --cli-rebuild`
   を第一候補とする（collector 1 行・`src/` 変更なし）。

承認が得られるまで `src/` は変更しない。
