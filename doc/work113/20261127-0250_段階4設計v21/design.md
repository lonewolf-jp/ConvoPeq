# ConvoPeq Stage4 改訂設計書 v2.1（確定版）

payload_tier_report.json 実測 producer と検証契約

- 基準HEAD: `7a69cdbbe3dd6a4f167533aadc4e82673bed07bb`
- 対象ブランチ: `impl/per-entry-20261125`
- 作成日: 2026-11-27
- 状態: 確定（Owner 実装承認済み）
- 版: v2.1（v2 を Owner 決定に合わせて確定したもの）

---

## 1. 目的と設計原則

Stage4 では、既存の `payload_tier_report.json` placeholder を、実際の publication precheck と
publish 済み closure に基づく実測 artifact に置き換える。

達成すること。

1. Aggregate payload tier validation の実測結果を記録する。
2. 実際に publish された closure の family role と tier を観測する。
3. `retireSlot` / `MutableAuthority` を廃止し、現行 PayloadTier enum と B-11 に一致させる。
4. 未測定・合成・不完全な証跡を実測として扱わない。
5. RT callback に mutex・動的確保・ファイル I/O を導入しない。
6. 既存の Release 通常経路の無書込み契約を維持する。
7. `isr-verify-common.ps1`、`isr-verify-evidence-provenance.ps1`、
   `isr-verify-evidence-consistency.ps1`、`isr-verify-proof-scope.ps1` を変更しない。

### 1.1 変更しない不変条件

- `PayloadTier` enum は現行 6 値のまま。新 tier は追加しない。
- `MutableAuthority` は導入しない。
- family role 観測と aggregate validator 結果を混同しない。
- closure node ごとの tier validator 実行結果を捏造しない。
- 空トポロジ publish を tier 評価成功として扱わない。
- 累積カウンタの更新欠落・集計不変条件の不成立を成功として扱わない
  （v2 の「overflow や観測欠落を成功として扱わない」をこの意味に確定した。§2.2）。
- `isr-verify-common.ps1` は変更しない。
- `isr-verify-evidence-provenance.ps1` は変更しない。
- `isr-verify-evidence-consistency.ps1` の C6 を `scenarioId` 検証の唯一の正とする。
- `isr-verify-proof-scope.ps1` は変更しない。
- `isr-verify-validator-tiering.ps1` は変更しない（§2.1）。
- Stage B sandbox と既存 repository `evidence/` は変更しない。

---

## 2. 確定した設計判断

### 2.1 generatedAtNs の時刻基準

- C++ runtime artifact と manifest の `generatedAtNs` は既存実装と同じ **steady_clock 基準**を維持する。
- payload producer は既存の `convo::isr::evidenceNowNs()`（`steady_clock`）を使用する。
- `system_clock` による Unix epoch への変更は行わない。
- `isr-verify-validator-tiering.ps1` は変更しない。
- 同スクリプトが `hb_violation_report.json` と `payload_tier_report.json` の双方を Unix epoch として
  解釈する一方、C++ runtime artifact は steady clock を使用しているという不一致は、
  **全 C++ artifact・manifest 横断の既知独立課題**として記録する。
- この問題は Stage4 の実装範囲外とする。Stage4 の検証でこの不一致に起因する結果が出た場合は、
  他の結果と分けて報告し、修正しない。

### 2.2 履歴 overflow と measurement completeness

集計値と詳細履歴を分離する。

- `families[].observations`、`violations`、`rtLocalLeaks`、`aggregateValidation`、`nodeTierScan` は、
  固定長履歴リングとは独立した**累積カウンタ**から生成する。
- 履歴リングの飽和回数を `historyOverflowCount` として出力する。
- リング overflow だけでは `measurementComplete=false` にしない。
- `measurementComplete=false` とするのは次の場合に限る。
  - 累積カウンタの更新欠落（保存則の不成立）
  - 集計不変条件の不成立
  - snapshot の不整合
  - 観測記録自体の失敗（descriptor 構築例外、role 解決不能、tier の重複矛盾）

`historyOverflowCount > 0` は report に残すが、合否は変えない。
「詳細履歴が欠けたこと」と「測定値が欠けたこと」を区別する。

### 2.3 aggregate validation と violations の計数規則

`aggregateValidation` は次を持つ（すべて累積）。

| field | 意味 |
| --- | --- |
| `descriptorCount` | aggregate descriptor を生成した回数 |
| `evaluated` | tier validator まで実行した回数 |
| `notEvaluated` | descriptor は生成したが tier 評価へ到達しなかった回数（closure 不正） |
| `accepted` | tier validator が許可した回数 |
| `rejected` | tier validator が拒否した回数（全理由の合計） |
| `skippedEmptyTopology` | トポロジが無く descriptor を作らなかった回数 |
| `rejectedInvalidTier` | `InvalidTier` |
| `rejectedForbiddenTier` | `ForbiddenTier` |
| `rejectedRtLocalLeak` | `RTLocalLeak` |
| `rejectedExternalPinnedWithoutLifetime` | `ExternalPinnedWithoutLifetime` |
| `rejectedInlineImmutableWithExternalResource` | `InlineImmutableWithExternalResource` |

不変条件。

- `descriptorCount == evaluated + notEvaluated`
- `evaluated == accepted + rejected`
- `rejected == rejectedInvalidTier + rejectedForbiddenTier + rejectedRtLocalLeak
  + rejectedExternalPinnedWithoutLifetime + rejectedInlineImmutableWithExternalResource`

空トポロジの早期 return は `notEvaluated` に混ぜず、`skippedEmptyTopology` として独立に数える。

計数式。

- `rtLocalLeaks = aggregateValidation.rejectedRtLocalLeak + nodeTierScan.rtLocalOnlyCount`
- `violations = aggregateValidation.rejected + nodeTierScan.forbiddenCount
  + nodeTierScan.invalidCount + nodeTierScan.rtLocalOnlyCount`

正常な precheck 拒否は publish を防ぐ正常動作であるが、Stage4 の安全性検査では
「拒否された不正要求」として集計する。`aggregateValidation.rejected` と node scan は
対象が異なる（前者は aggregate descriptor、後者は公開 closure node）ため重複計上しない。

上記の式と不変条件は producer の自己検査だけでなく、v9 でも検査する。

### 2.4 family observation

対象 family は `activeNode` / `fadingNode` / `transitionNext` の 3 種類に限定する。

- `observations` は「その family を含む publish イベント数」であり、node 数ではない。
- 観測数が 0 の family は `families[]` に出力しない。
- family と node tier の観測は descriptor 構築直後に行う。pending descriptor の flush 時に
  集計してはならない（単一 pending slot が後続 publish で上書きされるため）。
- `fadingNode` と `transitionNext` は同じ `fadingRuntimeUuid` 由来の別 role であり、
  別 payload object として二重計上しない。world 上の性質は
  `familyObservations.fadingAndTransitionNextShareRuntimeUuid` として別に表す。

### 2.5 v4 の transition 整合性

v4 は次の 4 規則をすべて要求する。

1. `topologyPublishCount >= 1` の場合、`activeNode.observations >= 1`。
2. `transitionObserved=true` の場合、`fadingNode` と `transitionNext` が存在し、双方の
   observations が 1 以上。
3. `transitionObserved=false` の場合、`fadingNode` と `transitionNext` は出力されない。
4. `transitionNext` が存在する場合、`fadingNode` も存在する。

さらに、未知 family 名・未知 tier 名を拒否する。
`retireSlot`、`MutableAuthority`、`RTLocalOnly`、`Forbidden`、`Invalid` は明示的に拒否する。

### 2.6 B-11 #7 の読み替え

provenance verifier を変更しないことに伴い、runtime manifest に列挙される
`payload_tier_report.json` は `scenarioRun=false` の場合も常時実測必須とする。

ゼロ観測の場合は producer が `status=not_measured` と `reason=no_topology_published` を
正直に出力し、既存の strict gate によって FAIL させる。
この読み替えは緩和ではなく厳格化である。

---

## 3. Artifact 契約

### 3.1 schema

`payload_tier_report_v1`（既存を維持）。

### 3.2 フィールド

| field | 型 | 意味 |
| --- | --- | --- |
| `artifact` | string | `payload_tier_report.json` |
| `schema` | string | `payload_tier_report_v1` |
| `status` | string | `generated` または `not_measured` |
| `provenance` | string | 実測 producer は `runtime` |
| `runId` | string | runtime evidence run ID |
| `processToken` | string | producer process identity |
| `generatedAtNs` | integer | 生成時刻（steady clock、§2.1） |
| `transitionObserved` | boolean | transition role を実際に観測したか |
| `topologyPublishCount` | integer | トポロジを持つ publish の観測数 |
| `measurementComplete` | boolean | 必要な観測を欠落なく完了したか |
| `reason` | string | 未測定・不完全時の理由（生成時は空） |
| `families` | array | family 別の publish 観測集計（観測 0 の family は含めない） |
| `familyObservations` | object | 3 family のカウンタと world 性質 |
| `aggregateValidation` | object | aggregate precheck の評価集計（§2.3） |
| `nodeTierScan` | object | 公開 closure の tier 走査結果 |
| `historyOverflowCount` | integer | 履歴リングの飽和回数 |
| `historyRetained` | integer | 履歴リングに保持した件数 |
| `violations` | integer | §2.3 の式 |
| `rtLocalLeaks` | integer | §2.3 の式 |

`nodeTierScan` は `nodeCount` / `rtLocalOnlyCount` / `forbiddenCount` / `invalidCount` /
`externalPinnedCount` を持つ。`ExternalPinned` は `ClosureNodeRef` に lifetime 属性が無いため
違反にも合格にも数えず、観測値としてのみ計上する。

### 3.3 status と measurementComplete

producer の出力は次の 2 種類だけとする。

| 状態 | status | measurementComplete | reason |
| --- | --- | --- | --- |
| 測定成立 | `generated` | `true` | 空 |
| トポロジ 0 件 | `not_measured` | `false` | `no_topology_published` |
| 観測不完全 | `not_measured` | `false` | `observation_incomplete` |

`generated` と `measurementComplete=false` の組み合わせは producer から出さない。
v9 の `measurementComplete` 検査は、改変・破損された report に対する防御的検査として維持する。

実測された tier 違反がある場合は `status=generated` のまま `violations` / `rtLocalLeaks` に反映し、
v9 が FAIL させる。実測 FAIL を `not_measured` に置き換えない。

### 3.4 completeness の判定式

producer は snapshot から次を検査し、すべて成立したときだけ `measurementComplete=true` とする。

1. `precheckCalls == descriptorCount + skippedEmptyTopology`
2. `descriptorCount == evaluated + notEvaluated`
3. `evaluated == accepted + rejected`
4. `rejected == 理由別カウンタの合計`
5. `nodeCount == activeObservations + fadingObservations + transitionObservations`
6. `observationFailures == 0`（descriptor 構築例外、role 解決不能）
7. `familyTierConflicts == 0`（同じ role に異なる tier を観測）

`historyOverflowCount` はこの判定に含めない（§2.2）。

---

## 4. 記録モデルと実装構成

### 4.1 記録対象

- topology を持つ precheck（`runPublicationPrecheckNonRt`）
- publish 成功後の closure descriptor（`noteClosureEvidenceDescriptorNonRt` の構築直後）

空トポロジ publish はレコードを生成せず、`skippedEmptyTopology` だけを増やす。

### 4.2 aggregate の記録

- `RuntimeIntentCoordinator::precheckPublishDetailed()` を追加し、次を返す。
  - closure validation を実行したか（`closureValidated`）
  - closure validation の結果（`closureValid`）
  - tier validation を実行したか（`tierEvaluated`）
  - tier reject reason（`tierRejectReason`）
  - aggregate 全体の許可（`allowed`）
- 既存 `precheckPublish()` は互換 wrapper として残す。
- `closureValid` は precheck 内 `ClosureValidator` の結果を唯一の根拠とする。walker の結果は
  admission gate として独立に維持し、aggregate validation の測定値として二重計上しない。
- 同じ closure に対して walker と precheck 内 validator の結果が食い違った場合は、
  producer の観測失敗として計上する（`observationFailures`）。

### 4.3 family / node tier の記録

- `noteClosureEvidenceDescriptorNonRt()` の `makeClosureDescriptorFromWorld()` 直後に、
  world の topology と descriptor から role と tier を読んで記録する。
- role の出現条件は closure builder と同一（`runtimeUuid != 0`、`fadingRuntimeUuid != 0` と
  その不一致）。node 数が role 数の合計と一致しない場合は role を確定せず観測失敗とする。
- 空 descriptor は観測失敗として計上する。
- `noteWorldForTest()` / `notePublishDescriptorForTest()` は production と同じ関数を通るため、
  観測カウンタの意味は本番経路と変わらない。
- closure evidence の登録が行われなかった（ticket 0）トポロジ付き publish は、
  `observationSkipped` として数える（測定失敗にはしない。§2.2 の限定列挙に従う）。

### 4.4 カウンタと履歴リング

- family は 3 種類なので enum 添字の固定長配列を使う。`std::map<std::string, ...>` は使わない。
- publish 経路に新たな動的確保を持ち込まない（descriptor 構築以外の確保を足さない）。
- Stage 2 の M4 `< 20 µs` 契約を悪化させない。
- RT callback に mutex・動的確保・ファイル I/O を導入しない。記録 API は
  atomic の加算だけで、ロックも確保もしない。
- 履歴リングは容量 512 の固定長で、飽和時は既存記録を上書きせず `historyOverflowCount` を増やす。
  リング内容は JSON に含めない（集計値が正であり、内容は診断用の保持に限る）。

### 4.5 producer の呼び出し位置

- `emitFinalRetireEvidenceNonRt()` と同型の `emitFinalPayloadTierEvidenceNonRt()` を新設し、
  独自に evidence gate を取得して、gate 保持中に flush する。
- `~AudioEngine` では `drainAll` → `emitFinalRetireEvidenceNonRt` →
  `emitFinalPayloadTierEvidenceNonRt` → `dumpAll` → `exportFinalEvidenceManifestNonRt` の順に 1 回。
- `exportFinalEvidenceManifestNonRt()` は独自に gate を取得するため、保持区間は重ならない。
- 定期出力は `emitCIArtifacts()` の Release 早期 return を通過した側
  （`emitDebugEvidenceArtifactsNonRt` の証跡有効分岐）で行う。
- 通常 Release 経路では書き込まない（`isEvidenceEmissionEnabledNow()` で早期 return）。
  Debug / CI / force-evidence の既存ポリシーに従う。
- 出力は temp file → サイズ検査 → atomic rename。失敗時は temp と既存 artifact を消し、
  stale を今回の実測として残さない。

---

## 5. Exporter と provenance

### 5.1 artifact ownership

- `payload_tier_report.json` は producer 所有とする。
- exporter が既存 payload report に `runId` / `generatedAtNs` / `provenance` を後付けしない。
- `artifactSource("payload_tier_report.json")` は `runtime` とする。
- Debug evidence allowlist に payload report を追加する。ただし現行の Debug 構成では
  `buildMode` が `CI` になる場合があるため、allowlist 追加だけで現行構成の出力が
  保証されるとは記載しない。将来の Debug 構成に対する許可と、現行 CI 構成での実測結果を区別する。
- ファイルが無い場合の placeholder は exporter が書く（`status=not_measured`、
  `measurementComplete=false`、`families=[]`、`reason` 付き）。実測値は生成しない。

### 5.2 processToken と runId

`assessRetireLatencyArtifact` と同じ考え方で payload report にも独立照合を実装する。

- `processToken` が存在する場合は現在プロセスの token と一致すること。
- `runId` は必ず存在し、今回の runId と一致すること。
- どちらかが不一致なら `measured=false`。
- 欠落・不正値は fail-closed（`measured=false`）。

`assessArtifact` が provenance しか見ない分岐に payload report を放置しない。

### 5.3 manifest

- `artifactDetail[].measured` は、実測 provenance と run identity が確認できた場合だけ true。
- payload report は exporter の metadata repair 対象から除外する。

---

## 6. 検証器 v4 / v9

### 6.1 v4

- 必須: `status`、`families`、`violations`、`topologyPublishCount`、`transitionObserved`。
- `status` は `generated` / `ok` を許容し、`not_measured` を拒否する（common 段階で拒否）。
- 必須 family は `activeNode`。`fadingNode` / `transitionNext` は `transitionObserved` に応じて要求。
- 未知 family・未知 tier・禁止 family/tier を拒否する。
- family ごとの許可 tier は `activeNode: InlineImmutable`、`fadingNode` / `transitionNext`:
  `ImmutableShared`。
- family 名・tier 名の欠落、重複、未知値を拒否する。
- `violations` は必須の非負整数で 0 を要求する。
- `topologyPublishCount`、`transitionObserved`、family observations の整合性（§2.5 の 4 規則）を検査する。
- `retireSlot` / `MutableAuthority` を必須 family として扱わない。

### 6.2 v9

- manifest 依存を新設しない。payload report 単体を検証する。
- 必須: `status`、`violations`、`rtLocalLeaks`、`measurementComplete`、`transitionObserved`、
  `topologyPublishCount`、`families`、`familyObservations`、`aggregateValidation`、`nodeTierScan`。
- `status=generated`、`measurementComplete=true`、`violations==0`、`rtLocalLeaks==0` を要求する。
- §2.3 の 3 不変条件と §2.3 の 2 計数式、`rejected` の理由別合計一致を検査する。
- family 集計の整合性（§2.5 の 4 規則と `nodeCount` の一致）を検査する。
- 型不正・負値・欠落は FAIL。

### 6.3 self-test

v4 / v9 の専用 self-test を追加する。新しい検証器として gate registry に登録しない。

### 6.4 変更禁止

`isr-verify-common.ps1`、`isr-verify-evidence-provenance.ps1`、
`isr-verify-evidence-consistency.ps1`、`isr-verify-proof-scope.ps1`、
`isr-verify-validator-tiering.ps1` は変更しない。

---

## 7. seed / synthesis scripts

### 7.1 seed

`isr-seed-evidence.ps1` は新 schema に合わせる。

- `status=generated`、`measurementComplete=true`、`violations=0`、`rtLocalLeaks=0`。
- family は `activeNode` のみ（`transitionObserved=false`）。遷移を実測していない seed で
  fading/transition を捏造しない。
- `retireSlot` / `MutableAuthority` を出力しない。
- v4 / v9 の不変条件と計数式を満たす。
- 生成時刻は既存 Standard tier の validator-tiering SLA 契約に適合する（epoch ns）。

### 7.2 synthesis fallback

`isr-generate-runtime-evidence.ps1` と `isr-run-runtime-evidence.ps1` は旧 family 定義から
`retireSlot` / `MutableAuthority` を除去し、新 schema のフィールドを整える。
合成物は `provenance=synthesized` / `status=not_measured` を維持し、実測を装わない。
runtime producer の `provenance=runtime` と混同しない。

---

## 8. テスト計画

C++。

- recorder: aggregate の保存則、理由別カウンタ、closure 不正の notEvaluated、空トポロジ分離。
- 計数式: `violations` / `rtLocalLeaks`、node scan と aggregate の非重複。
- family: active のみ、transition あり、role と tier の対応、二重計上しないこと。
- 0 件 `not_measured`、不完全時の fail-closed。
- 履歴リング飽和と累積カウンタの独立性。
- engine 統合: precheck 記録、publish 観測、teardown で root に report が出ること。
- exporter: producer 所有（metadata 再付与なし）、processToken / runId の一致・不一致。
- Release 通常経路の無書込み（述語と、証跡無効時の早期 return）。
- Debug / CI / force-evidence の既存ポリシーとの整合。

PowerShell self-test。

- valid fixture が PASS。
- `not_measured`、未知 family / tier、`retireSlot` / `MutableAuthority` が FAIL。
- `transitionObserved` の双方向整合、`topologyPublishCount` と activeNode の整合。
- `violations` / `rtLocalLeaks` の不一致が FAIL。
- `aggregateValidation` の不変条件破綻が FAIL。
- `measurementComplete=false` が FAIL。

すべてリポジトリ外の TEMP cwd で実行する。

---

## 9. ビルド・検証計画

- Release / Debug ビルド。
- C++ tests（新規 + R3 + closure + publish pipeline + exporter）。
- v4 / v9 self-test、proof-scope。
- 一時コピー上の Standard tier（コピー元・コピー先・Stage B sandbox・保護ツリーが
  互いに異なることを確認してから実行）。
- 既存ゲートの閾値・条件は緩和しない。

---

## 10. 変更対象

- `src/audioengine/ISRPayloadTierEvidence.h` / `.cpp`（新規 producer / recorder）
- `src/audioengine/ISRRuntimePublicationCoordinator.h` / `.cpp`（詳細 precheck）
- `src/audioengine/AudioEngine.h` / `AudioEngine.Commit.cpp` / `AudioEngine.CtorDtor.cpp`
- `src/audioengine/ISREvidenceExporter.cpp`（ownership / processToken / runId / source / allowlist）
- `.github/scripts/isr-verify-v4.ps1` / `isr-verify-v9.ps1`
- `.github/scripts/test-isr-verify-v4.ps1` / `test-isr-verify-v9.ps1`（新規 self-test）
- `.github/scripts/isr-seed-evidence.ps1` / `isr-generate-runtime-evidence.ps1` /
  `isr-run-runtime-evidence.ps1`
- `CMakeLists.txt`（source / test 登録）
- `src/tests/AudioEngineHarness/PayloadTierEvidenceTests.cpp`（新規）
- `src/tests/AudioEngineHarness/PublishPipelineIntegrationTests.cpp`（実行分岐）
- `src/tests/AudioEngineHarness/RetireLatencyReportTests.cpp`（R3-18）
- `src/tests/ISREvidenceExporterTests.cpp`
- 本設計書と実装報告書

## 11. 変更禁止

- `isr-verify-common.ps1`、`isr-verify-evidence-provenance.ps1`、
  `isr-verify-evidence-consistency.ps1`、`isr-verify-proof-scope.ps1`、
  `isr-verify-validator-tiering.ps1`
- Stage3 の 50 ms 閾値と `N_req=59`
- Release 通常経路の無書込み契約
- Stage B sandbox、repository `evidence/`、保護ツリー
- `isr-verify-v7.ps1` 等の既存性能・安全性ゲートの閾値

---

## 12. 既知の課題（Stage4 の範囲外）

1. `generatedAtNs` の steady clock と `isr-verify-validator-tiering.ps1` の Unix epoch 解釈の不一致
   （§2.1）。全 C++ artifact・manifest 横断の独立課題。
2. エンジン停止経路の `current_path()/evidence` 固定
   （`ISRShutdown::emitShutdownTrace`、`ISRHB.cpp`、`AudioEngine.Processing.ReleaseResources.cpp`）。
3. `check-audioengine-lint.ps1` と `check-src-atomic-dotcall.ps1` の既存違反（段階1由来）。
