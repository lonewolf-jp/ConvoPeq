# B-11 段階3・段階4 実装設計案（読み取り専用レビュー）

- 作成日: 2026-11-26
- 対象ブランチ / HEAD: `impl/per-entry-20261125` / `b537d97f2754c57e5d021189594ce809290251dc`
- 基準方針: `doc/work113/20261125-1740_B11方針と計画/report.md` §1、§1.1〜1.3、§6
- Stage B 実測: `stage2-live-20261126-01`（本ディレクトリの `stage2-live-20261126.md`）
- 制約: この文書はソース監査に基づく設計案。作成時点で `src/`、`.github/scripts/`、ビルド、実行証跡は変更していない。実装着手・gate変更・ビルド・live run は別途承認を要する。

## 1. 設計上の固定条件

1. 50ms retire latency threshold を変更しない。
2. `N_req=59` を変更しない。
3. 測定対象経路を変更しない。`Sync / Drain / Queue / Quarantine` が通常経路。終了時の `DrainAll` は通常経路に混ぜない。
4. 実測値が基準を超えた場合は `withinThreshold=false` として出す。FAIL を PASS に読み替えない。
5. Release 通常実行には新たな証跡I/Oを追加しない。emitter は `DebugRuntime::emitCIArtifacts()` の既存の Debug / CI / force-evidence 分岐内に置く。
6. `scenarioRun` はシナリオを実行する runner のみが宣言する。collector は true を宣言しない。
7. `retireSlot` を payload family として追加しない。`MutableAuthority` tier を新設しない。
8. 静的 family 一覧、設計上の期待値、seed、placeholder を実測として記録しない。
9. `isr-verify-evidence-provenance.ps1`、v4、v7 などの strict gate を通すために閾値・必須性・measured 判定を緩めない。

## 2. 現行コードの確認結果

### 2.1 retire latency

- `src/audioengine/ISRRetireLatency.h` の `RetireLatencyRecorder` は固定容量の計測スロットと atomic counter を持つ。`Path` は `Sync / Drain / DrainAll / Queue / QueueOverflow / Quarantine`。
- `StageStats` は requests / completions / pending / overflow / idExhausted / unmatchedCompletions / recordMisses / post-shutdown counters と、経路別の count / overThreshold / maxNs を保持する。
- `runtimeStage()` は `captureRuntimeStage()` が保存した runtime stage を返す。`snapshot()` は詳細観測・分類情報を含むが、動的配列を持つため、非RTの証跡生成側だけで使用する。
- `src/audioengine/ISRHB.cpp` の `HBVerifierRuntime::evaluateRetireDelay()` は `runtimeStage()` を基準に、stage が無い場合のみ snapshot から fallback を組み立てる。
- 同関数は `N_req=59`、通常経路4種の合計観測数、最大遅延、overflow / idExhausted / pending を判定し、`HBScenarioResult` を返す。50ms超過は `latency_exceeds_threshold` で fail。
- `HBVerifierRuntime::emitViolationReport()` は同じ scenario suite を JSON に出力し、今回の Stage B では `retire_delay` max約5.74秒 / 134観測 / required59 の実測FAILを記録した。
- `src/audioengine/ISREvidenceExporter.cpp` の artifact table は現状 `retire_latency_report.json` を `not_measured` placeholder としている。
- `src/audioengine/ISRDebugRuntime.cpp::emitCIArtifacts()` は Release かつ force evidence 無効なら早期 return する。現在は HB trace / violation report と cadence report を生成する。
- `AudioEngine.Commit.cpp` の publish path は一定間隔で `emitCIArtifacts()` を呼び、非RT evidence tick で exporter を呼ぶ。exporter は既存 artifact が存在すれば placeholder で上書きせず、実測 metadata を補完して manifest の `artifactDetail` を評価する。この「実測 producer が先、manifest exporter が後」の順序を維持する。

### 2.2 payload tier

- `src/audioengine/ISRPayloadTier.h/.cpp` の `PayloadTier` は `InlineImmutable / ImmutableShared / ExternalPinned / RTLocalOnly / Forbidden / Invalid`。現行 enum に `MutableAuthority` は無い。
- `TieredPayloadDescriptor` は `tier / requiresRT / hasExternalResource / pinnedLifetime` を持つ。`PayloadTierValidator::explainPublishReject()` は Invalid / Forbidden / RTLocalOnly / ExternalPinnedWithoutLifetime / InlineImmutableWithExternalResource を拒否理由として返す。
- `isPublishAllowed()` と `isDeferredReclaimRequired()` は上記 descriptor の実判定API。
- `RuntimeIntentCoordinator::precheckPublish()` は実際の publish precheck で closure validation と `PayloadTierValidator::isPublishAllowed()` を呼ぶ。拒否時は `lastRejectCode_` に InvalidClosure / InvalidPayloadTier を保存する。
- `AudioEngine.Commit.cpp` の precheck は実際の `RuntimePublishWorld` から closure descriptor を構築する。`buildClosureDescriptorFromWorld()` は active role を `InlineImmutable`、fading / transition role を `ImmutableShared` として closure nodes に格納する。
- 同関数では `hasTransitionNext` が `hasFading` と同じ `fadingRuntimeUuid != 0` から導出されるため、fadingNode と transitionNext は同じ runtime UUID に由来する別 role node である。レポートは別 role として出す場合も、独立した runtime object と誤認させない補足を持つべき。
- これとは別に precheck 用 `TieredPayloadDescriptor` は単一の aggregate descriptor であり、tier は `hasTransitionNext` によって ImmutableShared / InlineImmutable に決まる。`PayloadTierValidator` は family 別descriptorを検証していない。
- `ISREvidenceExporter.cpp` の現行 `payload_tier_report.json` placeholder は activeNode / fadingNode / transitionNext に加えて `retireSlot: MutableAuthority` を固定列挙している。これは方針と実際の計測に反するため、実測 producer導入時に撤去対象となる。
- `isr-verify-validator-tiering.ps1` は artifact の timestamp / schema / SLA freshness も確認する。producer は `generatedAtNs` または `generatedAt` を出力し、現行 SLA 契約と整合させる必要がある。

## 3. 段階3：retire_latency_report producer

### 3.1 推奨配置・データフロー

1. 主たる生成入口は `DebugRuntime::emitCIArtifacts()` とする。既存の Release early-return より後で、HB violation report の評価と同じ runtime stage を参照できる位置に置く。
2. 判定ロジックを二重実装しない。`evaluateRetireDelay()` が返す `HBScenarioResult` と同一の計測 snapshot を producer と HB violation report が共有する。必要なら評価結果を返す共通関数へ小さく抽出し、閾値・対象経路・required count の意味を変えない。
3. artifact は `artifactRoot()/retire_latency_report.json` に非RTで出力する。temp file → close / write check → atomic rename の既存 evidence 書込み規約に合わせる。
4. exporter は producer 実行後に呼ばれる既存順序を利用する。producer が成功した実測ファイルを exporter が placeholder で上書きしないこと、manifest の `artifactDetail.measured=true` / `provenance=runtime` になることを確認する。
5. Debug / CI / force-evidence のみ実行し、通常 Release は書き込まない。既存の force-evidence 分岐を再利用し、新規の Release opt-in は追加しない。

### 3.2 推奨 artifact 契約

schema は現行 `retire_latency_report_v1` を維持する。最低限、以下を含める。

| field | 内容 |
| --- | --- |
| `artifact` / `schema` | 固定名 / `retire_latency_report_v1` |
| `status` | 計測が有効なら `measured`。計測不能は理由付き `not_measured` とし、成功扱いにしない |
| `provenance` / `generatedAtNs` / `runId` | runtime metadata。既存 `reapplyRuntimeMetadata` 等の共通処理を利用 |
| `thresholdNs` | 50,000,000 |
| `requiredObservations` | 59 |
| `observations` / `maxLatencyNs` | HB 判定と同じ通常経路集計 |
| `withinThreshold` | HB 判定結果をそのまま反映 |
| `passed` / `reason` | HB scenario の判定・理由 |
| `paths` | Sync / Drain / Queue / Quarantine ごとの count / overThreshold / maxNs |
| `completeness` | stage.valid、requests / completions / pending、overflow、idExhausted、unmatchedCompletions、recordMisses、postShutdown counters |

`withinThreshold` は「計測値が閾値内か」を表し、証跡生成成功とは別の意味にする。Stage B 相当の遅延が再現した場合は `status=measured` かつ `withinThreshold=false` / `passed=false` を出力する。計測値の欠落・stage invalid・overflow 等は測定不完全として明示し、0値で埋めて合格にしない。

### 3.3 段階3テスト計画

| ID | 条件 | 期待結果 |
| --- | --- | --- |
| R3-01 | 59以上の正常観測、最大50ms以下、pending=0 | measured / withinThreshold=true / passed=true |
| R3-02 | 59以上の観測、最大50ms超 | measured / withinThreshold=false / passed=false。閾値は変更しない |
| R3-03 | 観測数58以下 | insufficient_observations。合格にしない |
| R3-04 | pending > 0 | incomplete_requests。合格にしない |
| R3-05 | overflow / idExhausted > 0 | observation_overflow。合格にしない |
| R3-06 | DrainAll のみ遅延が大きい | 通常経路の最大値・観測数へ混入しない |
| R3-07 | 経路別 count / max / overThreshold | HB violation report の同一 snapshot / 集計と一致 |
| R3-08 | stage invalid / recorder 未初期化 | not_measured または明示的計測不能。ゼロ値で PASS しない |
| R3-09 | Debug / CI / force-evidence | artifact が生成され、metadata と manifest detail が runtime/measured |
| R3-10 | 通常 Release（force evidence=false） | retire latency artifact の新規書込みを行わない |
| R3-11 | 書込み失敗 / rename失敗 | manifest が stale artifact を measured と誤認しない。エラーを記録し fail closed |
| R3-12 | HB report と retire report の比較 | threshold / required / observations / max / pass / reason が一致 |

実装前に、`captureRuntimeStage()` と `captureFinalStage()` の呼出順、`emitViolationReport()` 内の評価時点、publish時の1秒間引きとの関係を追加確認する。測定母数が59に達するよう実行時間を延ばすだけの変更は行わず、必要なら実行時間校正を別承認の測定作業として扱う。

## 4. 段階4：payload_tier_report producer

### 4.1 観測モデル

artifact は「family の期待値一覧」ではなく、実際の publish precheck / closure descriptor から得た観測記録にする。次の2つを混同しない。

- **family role観測**: `buildClosureDescriptorFromWorld()` が実 World topology から構築した closure node の role / payloadTier。active / fading / transition の有無と実 node の tier を記録する。
- **aggregate publish descriptor判定**: `RuntimeIntentCoordinator::precheckPublish()` に渡された単一 `TieredPayloadDescriptor` を、実際に使用した `PayloadTierValidator` で評価した結果（`explainPublishReject` / `isPublishAllowed` / `isDeferredReclaimRequired`）。

現状、aggregate descriptor は family ごとの validator descriptor ではない。従って aggregate の判定を family 個々の判定として複製してはならない。family ごとの tier を記録する場合は、同じ実 World から構築された closure nodes の値を出典として明記する。実際の validator を追加で呼ぶ場合も、family 別 descriptor を新設した事実・入力値・呼出し結果を明示し、既存の publish acceptance 判定を置き換えない。

### 4.2 family と tier の扱い

| family role | 出典 | 記録条件 |
| --- | --- | --- |
| `activeNode` | 実 World の active topology / closure node | active node が実際に構築された場合に記録。publish topology を持つ観測では必須 |
| `fadingNode` | 実 World の fading topology / closure node | 実際に fading node が構築された場合のみ記録 |
| `transitionNext` | 実 World の transition role / closure node | 実際に transition role node が構築された場合のみ記録。fading と同一 UUID 由来であることを明示 |
| `retireSlot` | 対象外 | family に含めない。別名・代替 tier も作らない |

fading / transition が無い run では `transitionObserved=false` とし、該当 family が無いことを異常にしない。遷移が観測された run では `transitionObserved=true` とし、fading / transition role の両方が存在することを検査する。これは B-11 方針書 §1.1 の推奨案(a)に対応する。

### 4.3 推奨 artifact 契約

schema は `payload_tier_report_v1` を維持する。最低限、次を持つ。

- `status=measured`、`provenance=runtime`、`generatedAtNs`、`runId`
- `publishObservationCount`、`acceptedCount`、`rejectedCount`、`violations`
- `transitionObserved` と、その判定根拠（実 topology / closure node の観測）
- `families[]`: 実際に観測した family role、tier、role の出典、実 node の識別子、存在有無。固定の4件配列を出さない
- `aggregateDescriptor`: tier / requiresRT / hasExternalResource / pinnedLifetime
- `validatorResults`: `explainPublishReject` の reason、`isPublishAllowed`、`isDeferredReclaimRequired`
- `completeness`: 観測した publish 数、記録欠落数、overflow / invalid descriptor 等

`violations` は実際の拒否・不正 tier 等の観測から算出する。静的 family 欠落や `retireSlot` の不存在を違反にしない。測定対象 publish が0件の場合は `not_measured` と理由を出し、空配列の `measured` にしない。

### 4.4 実装位置と副作用制約

1. family role と tier の出典は `AudioEngine.Commit.cpp::buildClosureDescriptorFromWorld()` の実 closure descriptor とする。
2. aggregate descriptor の判定結果は `RuntimeIntentCoordinator::precheckPublish()` の実 validator 呼出しから記録する。判定結果の再計算だけを別の synthetic descriptor で行わない。
3. 記録は bounded / non-RT の専用 recorder または同等の固定容量集計に限定し、RT callback に mutex、動的確保、ファイルI/Oを導入しない。
4. publish precheck の戻り値、reject code、publication ordering、closure validation の意味を変更しない。
5. artifact の書込みは `DebugRuntime::emitCIArtifacts()` / 非RT evidence export 経路に限定し、通常 Release には追加しない。
6. exporter の placeholder は実測 producer が成功した場合にのみ置き換わるようにし、失敗・0観測・未初期化で既存の stale artifact を実測扱いしない。

## 5. 検証器・manifest の整合

- `isr-verify-evidence-provenance.ps1` は現行 strict gate を維持する。required artifact が `not_measured` なら FAIL。
- `isr-verify-v7.ps1` が retire latency の `withinThreshold=true` を要求するなら、Stage B 同様の実測違反 run は意図どおり FAIL する。producer実装のためにこの条件を弱めない。
- `isr-verify-v4.ps1` は activeNode を常時要求し、遷移を申告した run では fadingNode / transitionNext を要求する形が方針書 §1.1(a) と整合する。ただし既存 verifier の引数・入力・現行ルールを再確認し、変更は段階4実装承認に含める。
- `isr-verify-validator-tiering.ps1` の timestamp / schema / SLA freshness と整合させる。
- manifest の `artifactDetail` で両 artifact が `exists=true`、`measured=true`、`provenance=runtime` となることを検査する。artifact本文だけでなく manifest もテストする。

## 6. テスト・受入れ順序

1. producer単体テスト（入力fixtureを明示し、runtime測定とsynthetic test fixtureを区別）。
2. exporterテスト（実測ファイルの上書き防止、metadata補完、manifest detail、atomic write、失敗時 fail closed）。
3. verifier fixture（measured true/false、runId mismatch、timestamp欠落、transition有無、family欠落、retireSlot混入、withinThreshold false）。
4. Debug / CI の統合テスト。通常 Release の無書込みと force-evidence の書込みを別ケースで確認。
5. live run は設計・テストが合格した後に別承認で実施する。既存 Stage B evidence を再利用する場合はコピーで行い、原証跡を変更しない。
6. 最後に provenance / consistency / v4 / v7 / validator-tiering の全 gate を実測証跡に適用し、B-11 全体の判定を更新する。

## 7. 実装前に解決すべき確認事項

- Stage3: runtimeStage / finalStage の capture timing と HB report の snapshot identity を確定する。
- Stage3: `recordMisses` / `unmatchedCompletions` をどの completeness field と gate 条件に反映するかを既存 B-11 契約と照合する。新しい fail 条件を無断で追加しない。
- Stage4: closure node family role の情報源と aggregate validator descriptor を同一 artifact 内で明確に区別する。
- Stage4: fadingNode / transitionNext が同一 UUID 由来である現行モデルを、verifier の family presence 条件と矛盾なく表現する。
- Stage4: bounded recorder の容量・overflow・reset/lifetime・multi-engine scope を決め、観測漏れを measured=true にしない。
- 両段階: metadata付与責任、出力順、既存 artifact の残存・stale判定をテストで確定する。

## 8. 結論

段階3は既存の `RetireLatencyRecorder` と `HBVerifierRuntime::evaluateRetireDelay()` を共通の計測根拠として使うのが最小かつ整合的である。新しい測定ロジックを別実装せず、Stage Bで確認した約5.74秒の違反をそのまま report に出す。

段階4は closure node の実 topology role と、単一 aggregate `TieredPayloadDescriptor` の validator 判定を分離して記録する必要がある。現状の placeholder family 配列を実測へ転用せず、`retireSlot` / `MutableAuthority` を導入しない。

本案は実装承認ではない。特に段階4の観測モデルと verifier の遷移条件について Owner の設計承認を得てから実装に着手する。
