# B-11 設計レビュー — 実測生成経路の調査と接続設計

- 作業日時: 2026-11-25 16:30
- 対象ブランチ: `impl/per-entry-20261125`。基準コミット `26c5b33f` からの差分に本稿を含む（差分ファイルは `phase2-<commit>.patch`）
- 範囲: **設計・調査のみ**。コード変更、B-11 gate 変更、測定、Push、PR、merge は行っていない。
- 対象 artifact: `closure_graph.json`、`retire_latency_report.json`、`payload_tier_report.json`
- 状態: 本文書の §8 の 6 項目は **Owner 判断で確定済み**。確定内容と段階 1 の実装計画は
  `doc/work113/20261125-1740_B11方針と計画/`（`report.md` / `stage1_plan.md`）にある。
- 参照: `doc/work113/20261124-0200_B11一覧/report.md`、`doc/work113/20261124-1330_B11実装/report.md`、`doc/work113/20261125-1520_Phase2測定/report.md`

## 1. 結論（要約）

1. **`closure_graph.json` は実測 emitter を既に持っている。** 足りないのは「実測が走る run」である。現在のシナリオ実行は IR を渡さないため世界の publish が起きず、placeholder のまま残る。シナリオに実 publish を 1 回入れれば、コード変更なしで実測になる可能性が高い（実 publish の発生は実装フェーズで確認する）。
2. **`retire_latency_report.json` は判定器を既に持っている。** `HBVerifierRuntime::evaluateRetireDelay()` が 50 ms・N_req=59 の判定を実装し、その結果は既に `hb_violation_report.json` の `scenarioResults` に入っている。独立ファイルとして書く経路だけが無い。
3. **`payload_tier_report.json` は実測の対象が未定義である。** tier 検証は descriptor 単位で存在し、closure ノードは `payloadTier` を持つが、`ClosureValidator` は tier を見ていない。検証器が要求する family `retireSlot` / tier `MutableAuthority` は**ソース上に存在しない**（placeholder 文字列だけ）。ここは「何を測るか」の決定が先に要る。
4. **runtime evidence の実行経路そのものが現在動かない。** `isr-run-tiered-verification.ps1:186` が存在しない `isr-verify-evidence-consistency.ps1` を呼ぶ（保護ツリーで未追跡だった WIP を、統合時に意図的に除外した記録がある）。さらに `scenarioRun` を true にする箇所がリポジトリ内に無い（collector は「無ければ false を補完」するだけで、既存値は保持する）ため、`retire_latency_report.json` と `payload_tier_report.json` の必須条件は**到達不能**である。
5. **実測を接続すると、現状のビルドは gate に合格しない可能性が高い。** 50 ms 基準は既存の記録でも不成立（Phase 2 A の EQ queue は 60 件中 40 件が 50 ms 超、最大 891.1 ms）。`isr-verify-safety-regression.ps1` の基準値 `publicationLatencyP99Ratio: 1` に対し、`withinThreshold=false` は 2 として評価され 5% 許容を超える。**「実測を接続する」と「gate を通す」は別の決定**である。

## 2. 現行の生成経路（コードに基づく事実）

### 2.1 `closure_graph.json`

| 項目 | 事実 | 根拠 |
| --- | --- | --- |
| 実測 emitter | `ClosureGraphWalker::emitClosureArtifact()` | `src/audioengine/ISRClosureGraphWalker.cpp:31` |
| 呼出し元 | `validateGraph()` | 同 `:21`（`:24` で emit） |
| その呼出し元 | `AudioEngine::runPublicationPrecheckNonRt()` | `src/audioengine/AudioEngine.Commit.cpp:316` |
| 到達経路 | `RuntimePublicationCoordinator::publishWorld()` → `validatePublicationNonRt()` → `runPublicationPrecheckNonRt()` | `src/core/RuntimePublicationCoordinator.h:120`、`AudioEngine.h:4066`、`AudioEngine.Commit.cpp:141` |
| 早期 return | active / fading / transition のいずれも無ければ emit しない | `AudioEngine.Commit.cpp:256-257` |
| 出力先 | `current_path()/evidence/closure_graph.json` | `ISRClosureGraphWalker.cpp:35-38` |
| 書くフィールド | `provenance="runtime"`、`buildMode`、`timestamp_ns`、`status`（valid / invalid）、`closureId`、`nodeCount`、`edgeCount`、`descriptorCoverageComplete`、`externalMutableDependencies`、`validationErrors` | 同 `:68-105` |
| 書かないフィールド | `runId`、`generatedAtNs` | 同上（exporter が後で補う） |
| placeholder | `status=not_measured` を exporter が書く（walker が書かなかった場合） | `ISREvidenceExporter.cpp:485` |

exporter は既存ファイルの `runId` / `generatedAtNs` だけを補い、`provenance` は書き換えない（`ISREvidenceExporter.cpp:155-171`）。したがって **walker が 1 回でも走れば、そのファイルは `measured=true` の条件を満たす**（`assessArtifact` `:227-270`）。

publish は `publishWorld()` が唯一の物理 gateway であり、IR のロード／リロード時にも通る（`AudioEngine.Timer.cpp:1209-1221` の idle publish 等）。**シナリオが IR を渡していないこと**が、実測が残らない理由である（Phase 2 の実行引数は `--cli-run --cli-exit-ms 20000` のみ）。

### 2.2 `retire_latency_report.json`

| 項目 | 事実 | 根拠 |
| --- | --- | --- |
| 独立ファイルを書く主体 | **無い** | `git grep` で `retire_latency_report` の書き手は placeholder・seed・fallback・fixture のみ |
| 判定の実装 | `HBVerifierRuntime::evaluateRetireDelay()` | `src/audioengine/ISRHB.cpp:690-770` |
| 判定の入力 | `RetireLatencyRecorder::instance()` の runtime 段、normal path（sync / drain / queue / quarantine）の最大値 | 同 `:695-736` |
| 閾値 | `RetireLatencyRecorder::kThresholdNs = 50'000'000` | `src/audioengine/ISRRetireLatency.h:49` |
| 必要観測数 | `kNReq = 59`（`ceil(ln(0.05)/ln(0.95))`） | `ISRHB.cpp:692-693` |
| 判定不能の扱い | `insufficient=true` と理由（overflow / pending / 観測不足） | 同 `:744-759` |
| 現在の行き先 | `runScenarioSuite()` の 1 要素として `hb_violation_report.json` に記録 | `ISRHB.cpp:626-634`、`:176` |
| その書出し | `DebugRuntime::emitCIArtifacts()`（Debug / CI / 強制証跡のみ、1 秒間引き） | `ISRDebugRuntime.cpp:142-165`、`AudioEngine.Commit.cpp:454-458` |
| 報告書を書く既存の前例 | `RetireLatencyTeardownReporter` → `evidence/retire_latency_post_teardown.json` | `src/audioengine/RetireLatencyTeardownReporter.h` |

Phase 2 の Release 実行でも `retire_latency_post_teardown.json` は書かれていた（`requests=133 / completions=133 / overflow=0 / idExhausted=0 / pending=0`）。**記録器は動いており、足りないのは判定結果を独立 artifact として書く 1 箇所だけ**である。

### 2.3 `payload_tier_report.json`

| 項目 | 事実 | 根拠 |
| --- | --- | --- |
| 独立ファイルを書く主体 | **無い** | placeholder・seed・fallback・fixture のみ |
| tier 検証の実装 | `PayloadTierValidator::isPublishAllowed()` / `explainPublishReject()` | `src/audioengine/ISRPayloadTier.cpp:53-81` |
| 呼出し元 | `RuntimeIntentCoordinator::precheckPublish()`（closure 検証の直後） | `src/audioengine/ISRRuntimePublicationCoordinator.cpp:32-48` |
| 拒否の記録 | `lastRejectCode_` に `InvalidPayloadTier` を 1 つだけ保持（累積カウンタは無い） | 同 `:41-47`、`ISRRuntimePublicationCoordinator.h:997-1006` |
| closure ノードの tier | `ClosureNodeRef::payloadTier` に保持される | `src/audioengine/ISRClosure.h:21` |
| tier の検証 | `ClosureValidator::validateClosureGraph()` は `payloadTier` を**見ていない** | `src/audioengine/ISRClosure.cpp:10-95` |
| 検証器が要求する family | `activeNode` / `fadingNode` / `transitionNext` / `retireSlot` | `.github/scripts/isr-verify-v4.ps1` |
| `retireSlot` の tier | placeholder・seed は `MutableAuthority` と書くが、**`MutableAuthority` はソースに存在しない**（`PayloadTier` は InlineImmutable / ImmutableShared / ExternalPinned / RTLocalOnly / Forbidden / Invalid） | `ISRPayloadTier.h:18-25` と `ISREvidenceExporter.cpp:495` |

つまり現行の `families` は**測定値ではなく宣言値**である。実測に置き換えるには「何を tier 違反として数えるか」と「`retireSlot` をどう扱うか」を先に決める必要がある。

## 3. ゲート側の現状

### 3.1 必須条件（provenance 検証器）

`isr-verify-evidence-provenance.ps1` の runtime モードは、manifest の自己申告から必須集合を作る（`:110-136`）。

| 区分 | artifact | 条件 |
| --- | --- | --- |
| 常時必須 | `mutation_fault_trace.json`、`closure_graph.json`、`retire_timeline.json`、`shutdown_trace.json` | 常に |
| Debug / CI 必須 | `hb_graph_trace.json`、`hb_violation_report.json` | `proofLevel` が `partial` / `full` |
| CI シナリオ必須 | `retire_latency_report.json`、`payload_tier_report.json` | manifest の `scenarioRun` が true |
| live 必須 | `live_runtime_evidence.json` | 要求、またはファイルが存在 |
| 条件付き | `publication_failure_log.json`、`publication_progress_log.json`、`deferred_health.json` | 未測定なら `reason` 必須 |

合格条件は「manifest の `measured=true`」だけでなく、実ファイルを読み直して `provenance=runtime`、`runId` 一致、`generatedAtNs>0`、`status!=not_measured` を確認する（`:139-190`）。`proofLevel=off` で HB を measured と申告すると矛盾として拒否する（`:192-199`）。

### 3.2 実行経路（なぜ今動かないか）

`isr-run-tiered-verification.ps1` の `-RequireRuntimeEvidence` は次の順で走る（`:173-187`）。

1. `isr-generate-runtime-evidence.ps1` — fixture を `evidence/` に書く（`provenance=synthesized` / `status=not_measured`）。
2. `isr-run-runtime-evidence.ps1 -AllowSynthesis` — **先に `evidence/*.json` を全削除**（`:11`）し、exe を `--verify-runtime-evidence-live --cli-run --cli-exit-ms 3000` で起動（`:44`）。live が書かれなければ `--verify-runtime-evidence` で 1 回だけ起動（`:61`）。欠けた artifact を fallback で補う（`:295-301`）。
3. `isr-verify-evidence-consistency.ps1 -EvidenceRoot ...` — **このファイルは存在しない**（`:186`）。

事実確認:

- `git ls-files .github/scripts` に `isr-verify-evidence-consistency.ps1` は無い。参照は `isr-run-tiered-verification.ps1:186` の 1 箇所だけ。
- `doc/work113/20261124-0030_反映計画/mapping.tsv` の 58 行目に `untracked U2 .github/scripts/isr-verify-evidence-consistency.ps1`（B-11 の証跡分離・**除外**）と記録されている。保護ツリーの未追跡 WIP を統合しなかった結果、呼出しだけが残っている。
- したがって `-RequireRuntimeEvidence` は 3 で即座に停止する。**B-11 の runtime gate は現在 1 度も完走していない。**
- `-AllowSynthesis` は呼出し側だけにあり、`isr-run-runtime-evidence.ps1` に `param` ブロックが無いため `$args` に落ちる。**実質無効**（黙って無視される。エラーにならない）。fallback は常に実行される。
- `scenarioRun` は collector が **manifest に無ければ false を補完**する（`:262-264`）。既存値は保持するので「常に強制」ではない。ただし **true を書く箇所がリポジトリ内に無い**ため結果は false になり、`retire_latency_report.json` / `payload_tier_report.json` の必須条件は**到達不能**。本質は「シナリオを実行して実行済みを宣言する主体が無いこと」である。
- collector は全 artifact の `runId` を `-Force` で上書きする（`:370`）。実測 emitter が正しい `runId` を書いていても、別 run の残骸が同じ `runId` に書き換わる穴である（今回の 3 artifact の本質ではないが、実測の同一性を主張するなら塞ぐべき）。
- CI からの起動は `workflow_dispatch` の `requireRuntimeEvidence` のみ（`isr-verification.yml:17-21`、既定 false）。PR / schedule は seed 経路である。

### 3.3 artifact ごとの検証器（フィールド要求）

| artifact | 検証器 | 要求 |
| --- | --- | --- |
| `closure_graph.json` | `isr-verify-v3.ps1` | `status` が generated / valid / invalid、`descriptorCoverageComplete=true`、`externalMutableDependencies=0`、invalid は拒否 |
| `closure_graph.json` | `isr-verify-v10-ownership-cycle.ps1` | `status`、`nodeCount` / `edgeCount` 非負、`validationErrors` 配列、invalid は拒否 |
| `retire_latency_report.json` | `isr-verify-v7.ps1` | `withinThreshold` が bool かつ true、`retire_timeline.json` が v1 / v2 で必須フィールドを持つ |
| `payload_tier_report.json` | `isr-verify-v4.ps1` | `status` が generated / **ok**、`families` に 4 種すべて、`violations=0` |
| `payload_tier_report.json` | `isr-verify-v9.ps1` | `status` が **generated のみ**、`violations=0`、`rtLocalLeaks=0` |
| `retire_latency_report.json` | `isr-verify-safety-regression.ps1` | `withinThreshold=true` → 1、false → 2、無し → 1。基準は 1、許容は ×1.05 |
| 3 種すべて | `isr-verify-evidence-provenance.ps1` | 上記 §3.1 |

**v4 と v9 で `status` の許容値が違う**（v4 は `ok` も許すが v9 は `generated` のみ）。実測 emitter は `generated` を書く必要がある。walker は `valid` / `invalid` を書くので v3 / v10 と整合する（こちらは変更不要）。

## 4. artifact 別の実測可能性と不足

| artifact | 実測できるか | 何が足りないか | 阻害要因 |
| --- | --- | --- | --- |
| `closure_graph.json` | **できる**（emitter 既存） | 実 publish を含むシナリオ。`runId` / `generatedAtNs` は exporter が補うので追加不要 | シナリオが IR を渡していない（`--cli-ir` 無し）。publish が 0 回なら placeholder のまま |
| `retire_latency_report.json` | **できる**（判定器既存） | 判定結果を独立ファイルとして書く emitter 1 箇所。`generated` 相当の `status` 語彙、`provenance`、`runId` | 判定器は Debug / CI / 強制証跡でしか走らない。Release の通常実行では `emitCIArtifacts()` が早期 return する |
| `payload_tier_report.json` | **条件付き** | 「何を違反として数えるか」の定義。`families` を観測値にするか宣言にするかの決定 | `retireSlot` / `MutableAuthority` がコードに無い。`ClosureValidator` はノード tier を検証しない。累積違反カウンタが無い |

### 4.1 `closure_graph.json` — 生成主体・経路・必須条件

- **実測生成主体**は `ClosureGraphWalker`（`emitClosureArtifact`）。呼出しは publish の前処理 1 箇所だけで、RT スレッドは通らない。
- **transition publish が無い run でも書かれる。** 発行条件は「active または fading の runtime を持つ世界が publish されること」である（`AudioEngine.Commit.cpp:252-296`）。`hasFading` と `hasTransitionNext` は同じ値（`fadingRuntimeUuid != 0`）なので、遷移の有無で分かれるのは「transition ノードを持つか」だけであり、emit 自体は止まらない。したがって「transition publish でしか書かれない」という以前の記述は不正確で、正しくは **「active / fading のどちらも無い世界の publish では書かれない」**（起動直後の bootstrap 世界がこれに当たる可能性が高い）。
- **必須条件の扱い（推奨: 常時必須のまま）**。条件付き必須（例: manifest の `publicationObserved` が true のときだけ必須）にすると、「publish が無かった run」が closure を検証せずに証明を名乗れる。closure の検証は publish 経路の安全性そのものなので、証明を名乗る run は publish を 1 回は行うべきである。よって **常時必須を維持し、シナリオ側に publish を入れる**のが筋が通る。publish を行わない run は `proofLevel` を下げて自己申告する。

### 4.2 `retire_latency_report.json` — per-entry 記録との関係・CI との接続

- **per-entry 記録（v6.6）と報告書は別物である。** per-entry は成分分解（`driverWait` / `ebrPublishWait` / `ebrReaderWait` / `execWait`）と分布（p50 / p95 / 100 ms 超の率）を与える診断であり、判定はしていない。報告書の `withinThreshold` は既存の 50 ms 判定（runtime 段・normal path・`N_req=59`・**最大値**）であり、百分位から再計算してはならない。再計算すると基準の意味が変わる。
- **`insufficient` を合格に読み替えない。** 観測が 59 件未満、`pending>0`、`overflow>0`、`idExhausted>0` は「判定不能」であり、`withinThreshold` を true にも false にもしない扱いが要る（現行の `HBScenarioResult` は `passed=false` + `insufficient=true` + `reason`）。artifact では `status` を `insufficient` にするか、`withinThreshold` を書かずに理由だけ書くかを決める必要がある。v7 は `withinThreshold` が bool で true を要求するため、**判定不能のまま v7 を通す道は無い**（＝観測数を満たすシナリオが必須）。
- **既存 CI シナリオランナーとの接続可能性。** 現行の `isr-run-runtime-evidence.ps1` はアプリを 1 回起動するだけで、シナリオを実行しない（`--cli-run --cli-exit-ms 3000`）。Phase 2 A の 20 秒で `requests=133` だったので、**3 秒では 59 件に届かない見込み**であり、接続するには実行時間の延長（または publish / 再構築を駆動するシナリオ）が要る。これは実装フェーズで実測して確定する。

### 4.3 `payload_tier_report.json` — 測定対象・タイミング・fixture との区別

- **測定対象（案）**は 2 つ。(a) `precheckPublish()` が `InvalidPayloadTier` で拒否した回数（累積）、(b) 実際に publish された closure のノード tier（`ClosureNodeRef::payloadTier`）。現行は (a) が最後の 1 件しか残らず、(b) は closure から読めるが誰も読んでいない。
- **測定タイミング**は publish 前処理（非 RT）。RT スレッドには何も足さない。ファイル書出しは既存の終了処理（`emitCIArtifacts` 相当）に置く。
- **fixture / fallback と実測の区別**は既存の 3 層で足りる。seed は `provenance=seed`、生成スクリプトと collector の fallback は `provenance=synthesized` + `status=not_measured`、アプリの placeholder は `provenance=runtime` だが `status=not_measured`。`assessArtifact` は **`status=not_measured` を未測定に落とす**ので、placeholder が provenance だけ名乗っても measured にはならない（`ISREvidenceExporter.cpp:267-270`）。実測 emitter は `provenance=runtime` かつ `status!="not_measured"` を書く必要がある。
- **未解決**は §5.3 と §8-1 のとおり `retireSlot` の扱い。ここが決まらないと「実測」の定義が確定しない。

## 5. 実測生成方式の比較

評価軸: 実測と言えるか / RT への追加負荷 / 変更範囲 / gate との整合 / 再現性。

### 5.1 `closure_graph.json`

| 案 | 内容 | 実測 | RT 負荷 | 変更範囲 | 評価 |
| --- | --- | --- | --- | --- | --- |
| **A（推奨）** | 既存 walker のまま、シナリオに実 publish を入れる（`--cli-ir <IR> --cli-ir-reload-count N`） | ○ | なし（既存経路） | シナリオ・CI スクリプトのみ。C++ 変更なし | 最小。publish が起きることの確認が条件 |
| B | 起動時に空の closure を 1 回 emit する | △（実データでない） | なし | `AudioEngine` 初期化 | 「publish が無い run でも measured」になり、未測定と測定済みを混同する。不採用 |
| C | 外部スクリプトがソースから再構成する | × | なし | 大 | provenance を runtime と名乗れない。不採用 |

### 5.2 `retire_latency_report.json`

| 案 | 内容 | 実測 | RT 負荷 | 変更範囲 | 評価 |
| --- | --- | --- | --- | --- | --- |
| **A-1（推奨）** | 既存 `evaluateRetireDelay()` の結果を独立 artifact としても書く（`hb_violation_report.json` と同じ値を共有） | ○ | なし（非 RT の終了処理） | emitter 1 関数＋呼出し 1 箇所 | 判定の二重定義を作らない。`insufficient` も理由ごと残せる |
| A-2 | per-entry summary（`retire_split_summary.json`）から集計する | ○（別経路） | なし | dump の拡張 | 記録は既にあるが、判定基準（50 ms・N_req=59・normal path）が別実装になる。二重定義になる |
| B | CI スクリプトが JSONL を集計して書く | △ | なし | スクリプト | provenance が script になる。現行規則では `runtime` と名乗れない |
| C | 新しい評価器を作る | ○ | なし | 大 | `evaluateRetireDelay` と重複する。不採用 |

**A-1 の注意**: `emitCIArtifacts()` は Release で早期 return するため、Release の通常実行では判定が出ない。実測を出すには強制証跡モード（`--verify-runtime-evidence-live`）または Debug / CI ビルドが要る。Phase 2 の Release 実行で判定が残らなかったのはこの理由である。

### 5.3 `payload_tier_report.json`

| 案 | 内容 | 実測 | RT 負荷 | 変更範囲 | 評価 |
| --- | --- | --- | --- | --- | --- |
| **A（推奨・条件付き）** | `precheckPublish()` の観測を数える。`violations` = descriptor 拒否（`InvalidPayloadTier`）の累積、`families` = 直近 closure のノード tier | ○（観測範囲で） | なし（非 RT の publish 前処理） | 累積カウンタ＋emitter | `retireSlot` は closure に現れないため **4 種を観測値だけで埋められない** |
| B | closure walker と同時に 1 ファイルで書く | ○ | なし | walker | A と同じ問題（`retireSlot`）を抱える。ファイル I/O が publish 前処理に増える |
| C | `families` を「宣言 + 観測」に分ける（観測できたものだけ `observed: true`） | ○ | なし | emitter | v4 は name / tier の存在しか見ないため、宣言を残しつつ観測を併記できる。**現実的** |
| D | fixture のまま | × | なし | なし | 不可（未測定を測定として扱う） |

**未解決**: `retireSlot` / `MutableAuthority` を「宣言」として残すか、観測対象（retire 経路の payload tier）を新設するか。前者は v4 を通せるが「実測」の主張が弱くなる。後者は設計追加が要る。

## 6. 必須条件と検証器の対応表

| artifact | 必須になる条件 | 生成主体（実測） | 検証器 | 現在の状態 |
| --- | --- | --- | --- | --- |
| `closure_graph.json` | 常時（runtime モード） | `ClosureGraphWalker`（publish 前処理） | provenance、v3、v10-ownership-cycle | emitter あり。シナリオに publish が無く未測定 |
| `retire_latency_report.json` | `scenarioRun=true` のとき | **無し**（判定器 `evaluateRetireDelay` はある） | provenance、v7、safety-regression（間接） | 生成主体なし。`scenarioRun` は常に false |
| `payload_tier_report.json` | `scenarioRun=true` のとき | **無し**（検証器 `isPublishAllowed` はある） | provenance、v4、v9、validator-tiering（存在確認）、gate-wiring（テキスト） | 生成主体なし。`retireSlot` の定義が未決 |

補足: `scenarioRun` の宣言主体は実測 runner に限る（確定方針 3）。`isr-verify-validator-tiering.ps1:181-182` は `evidence/payload_tier_report.json` の存在と schema を前提にする（実測かは見ない）。`isr-verify-gate-wiring.ps1:960` は tier runner のテキストに `payload_tier_report.json` が含まれることを検査する。

## 7. 実装前の変更範囲とテスト計画（承認単位で分割）

以下は**提案**であり、着手の承認は別途。

### 7.1 段階 1: runtime evidence 経路の修復（3 artifact の前提）

| 対象 | 変更 | 理由 |
| --- | --- | --- |
| `isr-run-tiered-verification.ps1:186` | 呼出しを外す、または検査内容を既存の検証器（provenance / evidence-hierarchy）へ置き換える | 存在しないスクリプトを呼んで停止する |
| `isr-run-runtime-evidence.ps1` | `param([switch]$AllowSynthesis)` を追加し、fallback をそのフラグでのみ実行する | 現在は無効引数で、常に fallback が走る |
| `isr-run-runtime-evidence.ps1:370` | `runId` の `-Force` 上書きをやめ、不一致は失敗にする | 別 run の残骸を実測として通す穴 |
| `scenarioRun` | 実測シナリオを回す runner だけが true を宣言する | 必須条件が到達不能なまま |

テスト: `.github/scripts/test-isr-verify-evidence-provenance.ps1` の既存 13 ケースに、`scenarioRun=true` で 2 artifact が実測のとき合格、未測定のとき拒否のケースを追加する。既存ケースの期待値は変えない。

### 7.2 段階 2: `closure_graph.json` を実測で出す

| 対象 | 変更 | 備考 |
| --- | --- | --- |
| シナリオ実行（CI スクリプト） | `--cli-ir sampledata/impulse.wav --cli-ir-reload-count <N>` を追加 | C++ 変更なし |
| 確認項目 | `evidence/closure_graph.json` が `provenance=runtime` / `status=valid` / `runId` 一致で `measured=true` | 実 publish が起きることの確認 |

テスト: 実行後に `isr-verify-v3.ps1`、`isr-verify-v10-ownership-cycle.ps1`、provenance 検証器を通す。publish が 0 回だった場合は**未測定のまま**にする（空 closure を書かない）。

### 7.3 段階 3: `retire_latency_report.json` を実測で出す

| 対象 | 変更 | 備考 |
| --- | --- | --- |
| `ISRDebugRuntime.cpp` または終了処理 | `evaluateRetireDelay()` の結果を `evidence/retire_latency_report.json` に書く | `status="generated"`、`provenance="runtime"`、`runId`、`generatedAtNs`、`withinThreshold`、`required=59`、`observations`、`maxLatencyNs`、`insufficient`、`reason` |
| 呼出し位置 | `emitCIArtifacts()` の `hb_violation_report.json` 書出しの直後（同じ判定を共有） | 追加の RT 負荷なし |

テスト:
1. 判定器の単体（既存の harness 経路）で、合格・閾値超過・観測不足の 3 状態が artifact に正しく写ること。
2. `ISREvidenceExporterTests` に、emitter が書いた場合は `measured=true`、書かない場合は `false` で `reason` が残ることを追加する。
3. **閾値・N_req・normal path の集合を変えない**ことを差分で確認する。

### 7.4 段階 4: `payload_tier_report.json` を実測で出す（定義決定後）

| 対象 | 変更 | 備考 |
| --- | --- | --- |
| `RuntimeIntentCoordinator::precheckPublish()` | `InvalidPayloadTier` の累積カウンタ（非 RT・atomic）を追加 | 現在は最後の 1 件しか残らない |
| 新 emitter | `violations`（累積）、`families`（観測 + 宣言の区別）を書く | `status="generated"` |
| `families` の扱い | `retireSlot` を宣言として残すか、観測を新設するかは §8 の判断待ち | |

テスト: tier 拒否を強制する経路で累積が 1 増えること、正常 publish で増えないこと、`families` が closure の観測と一致すること。v4 / v9 の両方を通す（`status="generated"`）。

## 8. 未解決の論点（Owner 判断が必要）

> 2026-11-25 に 6 項目すべて判断が示され、確定した。決定内容と実装への帰結は
> `doc/work113/20261125-1740_B11方針と計画/report.md` §1 を参照。以下は判断前の整理として残す。

1. **`retireSlot` / `MutableAuthority` の扱い。** ソースに存在しない tier を「宣言」として残すか、観測対象を新設するか。v4 の要求を満たすだけなら宣言で足りるが、実測の主張は弱くなる。
2. **50 ms 基準と実測の不一致。** 実測を接続すると `withinThreshold=false` になり、`isr-verify-safety-regression.ps1`（基準 1、許容 ×1.05）と `isr-verify-v7.ps1` が落ちる見込み。基準を変えるのか、判定を「実測したが基準未達」として記録するのか、gate の合否と測定を分離するのか。
3. **`scenarioRun` を誰が true にするか。** 実測シナリオを回す runner の新設（または既存 runner へのシナリオ追加）と、その runner を CI のどこで回すか。
4. **`isr-verify-evidence-consistency.ps1` を新設するか、呼出しを外すか。** 保護ツリーの WIP を復元する場合は内容のレビューが要る。
5. **Release の通常実行で retire latency を測るか。** 現行は `emitCIArtifacts()` が Release で早期 return する。Release でも測るなら、強制証跡モードを通常運用に広げる判断が要る（I/O と所要時間の増加を伴う）。
6. **collector の `runId` 上書き（`:370`）を塞ぐか。** 実測の同一性を gate の主張にするなら塞ぐべき。

## 9. 推奨する実施順序

1. 段階 1（経路の修復）。これをしないと、他の 3 artifact を実測にしても gate は動かない。
2. 段階 2（`closure_graph.json`）。C++ 変更なしで実測にできる見込みが最も高い。
3. 段階 3（`retire_latency_report.json`）。判定器が既存なので実装量が小さい。ただし §8-2 の判断を先に得る。
4. 段階 4（`payload_tier_report.json`）。§8-1 の決定後。
5. gate の必須条件変更は、1〜4 の実測が揃った後（今回は未承認のまま）。

各段階は独立に承認・検証できる。段階 2 と 3 は並行可能。

## 10. 調査の再現手順

```powershell
# 生成主体の確認
git grep -n -e closure_graph -e retire_latency_report -e payload_tier_report -- src/audioengine src/tests .github

# closure_graph の到達経路
git grep -n -e runPublicationPrecheckNonRt -e validatePublicationNonRt -- src
git grep -n -e publishWorld -- src

# retire latency の判定器
git grep -n -e evaluateRetireDelay -e runScenarioSuite -e emitCIArtifacts -- src

# payload tier の検証と家族名
git grep -n -e isPublishAllowed -e explainPublishReject -e MutableAuthority -- src

# ゲートの必須集合と実行経路
Get-Content .github/scripts/isr-verify-evidence-provenance.ps1
Get-Content .github/scripts/isr-run-tiered-verification.ps1 | Select-Object -Skip 170 -First 20
git ls-files .github/scripts | Select-String consistency   # 0 件
```

## 11. この調査で確認していないこと

- 実 publish が `--cli-ir` で確実に起きること（実行による確認は測定に当たるため未実施）。
- `evaluateRetireDelay()` の実際の判定結果（`withinThreshold` の値そのもの）。Phase 2 の per-entry 記録からの推定にとどまる。
- `isr-verify-v4.ps1` / `v9.ps1` を実測 artifact に対して実行した結果（実測 artifact がまだ存在しない）。
- 保護ツリーの `isr-verify-evidence-consistency.ps1` の内容（統合時に除外済みで、このクローンには無い）。
