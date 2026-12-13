# B-11 実装: measured の意味修正・実行モード別の必須集合・全 artifact 生成・telemetry 接続

- 作業日時: 2026-11-24 13:30
- 対象: `main` `d5f26926` から分岐したブランチ `feat/b11-a1-measured-20261124`（A-1）と `feat/b11-a2-verify-20261124`（A-2〜A-5）
- 状態: **PR は未作成**（作業指示の制約 8「PR の作成・マージは別途承認を得る」に従う）。
  `feat/b11-a2-verify-20261124` は `feat/b11-a1-measured-20261124` の上に積んでいる（A-1 を含む）
- 参照: `doc/work113/20261124-0200_B11一覧/report.md`

## 結論

A-1〜A-5 を実装し、ローカルで検証した。measured の意味、実行モード別の必須集合、fixture と fallback の扱い、telemetry の接続は意図どおり動く。

一方、**厳格な runtime evidence gate は現状のリポジトリでは合格できない**ことが実測で分かった。理由は 3 つあり、いずれも実装の不足ではなく「測定の生成側が存在しない」ことによる。判定を合格に読み替えず、ここに記録して判断を仰ぐ。

1. `closure_graph.json` は payload の transition publish でしか書かれない。CLI の証跡 run（IR リロードを含む 6 秒）でも placeholder のままだった。
2. `retire_latency_report.json` と `payload_tier_report.json` を実測するスクリプトが無い。書いているのは seed・fixture・fallback だけで、いずれも測定値ではない。
3. `shutdown_trace.json` は実測 emitter が `shutdown_trace_v4`、placeholder / seed / 検証器が `v1` を前提にしていた。実測値は v4 なので、検証器が v1 固定のままだと本物の trace を弾く。

## 実装

### A-1 measured の意味

`artifactDetail[].measured` は「ファイルが存在する」ではなく「その run の実測由来である」を意味するように変えた。

- 判定は artifact 自身の `provenance`、`status`、`runId`、`generatedAtNs` から行う。
- `provenance` が `runtime` 以外、欠落、JSON 不正、`status=not_measured`、必須メタデータ欠落はすべて未測定に倒す。
- `artifactDetail` に `exists`、`provenance`、`status`、`reason` を追加し、manifest と実ファイルが黙って食い違わないようにした。
- **エクスポータは既存ファイルの provenance を書き換えない。** 以前は `provenance` が無い artifact に `runtime` を付けていた。provenance は生成主体の申告なので、5 つの実測 emitter（closure graph、HB trace、HB 違反レポート、retire timeline、shutdown trace）が自分で `runtime` と書くようにした。出所不明のファイルは `unattributed` として未測定に落ちる。

検証: `ISREvidenceExporterTests`（新規、ctest 登録）が 21 項目を確認する。runtime は実測、seed は未測定、`status=not_measured` は未測定、ファイル欠落は未測定、JSON 不正・provenance 欠落・未知の provenance は未測定、既存の `runId` / `generatedAtNs` を書き換えない、を含む。

### A-2 検証器の実行モード別必須集合

`isr-verify-evidence-provenance.ps1` の runtime モードを書き換えた。

| 区分 | artifact | 条件 |
| --- | --- | --- |
| 常時必須 | `mutation_fault_trace.json`、`closure_graph.json`、`retire_timeline.json`、`shutdown_trace.json` | 常に |
| Debug / CI 必須 | `hb_graph_trace.json`、`hb_violation_report.json` | `proofLevel` が `partial` / `full` |
| CI シナリオ必須 | `retire_latency_report.json`、`payload_tier_report.json` | manifest の `scenarioRun` が true |
| live 必須 | `live_runtime_evidence.json` | 要求された、またはファイルが存在する |
| 条件付き | `publication_failure_log.json`、`publication_progress_log.json`、`deferred_health.json` | 未測定なら `reason` 必須 |

- 必須 artifact は manifest の `artifactDetail` で `measured=true` であること。
- 加えて実ファイルを読み直し、`provenance=runtime`、`runId` が manifest と一致、`generatedAtNs>0`、`status` が `not_measured` でないことを確認する（manifest の申告だけを信用しない）。
- `shutdown_trace.json` は v1 と v4 の両方を許す（上記 3 の理由）。

検証: `.github/scripts/test-isr-verify-evidence-provenance.ps1`（新規）が fixture リポジトリを 13 個作り、verifier を子プロセスで実行する。合格 5 件、拒否 8 件がすべて期待どおり。

### A-5 Release の HB と proof scope

- `proofLevel=off`（通常の Release）では HB を必須集合に入れない。
- 同時に、`proofLevel=off` なのに HB が `measured=true` と申告されたら**矛盾として拒否**する。未測定と「違反なし」を同一視しないための規則。
- 強制証跡モードの run は `proofLevel=full` を自己申告する。proof scope 検証器（`isr-verify-proof-scope.ps1`）は引き続き PASS。

### A-3 CI runtime evidence の生成

- `--verify-runtime-evidence-live` の run だけ、プロセス内の強制証跡モードを有効にする。`AudioEngine::Commit` の export がそのフラグを読む。
- フラグはプロセス終了まで維持し、`MainApplication::shutdown()` の最後（`mainWindow.reset()` の後）で解除する。
- 終了処理の後に manifest を書き直す。`Commit` 時点では `shutdown_trace.json` がまだ placeholder で、実測値と manifest が食い違うため。
- 収集スクリプト `isr-run-runtime-evidence.ps1` は、まず live で実行し、live 証跡が書かれなかった場合だけ従来の exporter 単体モードへ落ちる。live では `--cli-run --cli-exit-ms 3000` を使う。
- 実行終了後にフラグが残らないこと（プロセス終了と shutdown 末尾の解除の二重）を確認した。

### A-2 の付随修正: fixture と fallback を実測と名乗らせない

- `isr-generate-runtime-evidence.ps1` は固定値の fixture を作る。これを `provenance=synthesized`、`status=not_measured`、`synthesized=true`、`reason` 付きに変えた。
- `isr-run-runtime-evidence.ps1` の fallback も同じ扱いにし、**全 artifact の provenance を `runtime` に上書きする処理を削除**した。これが無いと、gate は fixture だけで通過できてしまう。
- 収集スクリプトが補った artifact にも `artifactDetail` を与え、manifest とファイルの整合を保つ。

**PR 分割の変更**: 作業指示の分割案では B11-2（A-2/A-5）と B11-3（A-3）が別 PR だったが、A-2 だけを入れると strict runtime gate が「測定が無い」で赤になり、A-3 だけでは gate が fixture を通したままになる。ゲートと生成側は同時に変える必要があるため、1 ブランチにまとめた。

### A-4 TelemetrySnapshot の接続

- `AudioEngine::emitEvidenceTickNonRt`（非 RT・1 秒周期）で `runtimeOrchestrator_->telemetryRecorder().captureSnapshot()` を取得し、Exporter に渡す。RT 経路にはロックも確保も追加していない。
- snapshot が無い run は、空ファイルではなく `status=not_measured` と理由を書く。
- snapshot がある run は `status=measured` と件数を書く（record 0 件でも「測定して 0 件」として正直に表す）。

検証（ローカル実測）: Release ビルドで `--verify-runtime-evidence-live --cli-run --cli-exit-ms 4000` を実行し、manifest が次のようになることを確認した。

| artifact | measured | 内容 |
| --- | --- | --- |
| `mutation_fault_trace.json` | true | 実行カウンタから生成 |
| `hb_graph_trace.json` | true | eventCount 1（強制モードで実イベントを記録） |
| `hb_violation_report.json` | true | status は `violation`（要解釈・下記） |
| `retire_timeline.json` | true | totalTransitions 12 |
| `shutdown_trace.json` | true | v4、phase 10、verified true |
| `publication_failure_log.json` | true | 0 件（測定して 0 件） |
| `publication_progress_log.json` | true | 0 件 |
| `deferred_health.json` | true | 0 件 |
| `live_runtime_evidence.json` | true | process 観測 |
| `closure_graph.json` | false | `status_not_measured`（transition publish が無い） |
| `retire_latency_report.json` | false | `status_not_measured`（producer 不在） |
| `payload_tier_report.json` | false | `status_not_measured`（producer 不在） |

## 検証

| 項目 | 結果 |
| --- | --- |
| `ISREvidenceExporterTests` | 21 項目すべて PASS |
| `test-isr-verify-evidence-provenance.ps1` | 13 ケース PASS（合格 5・拒否 8） |
| Release `ctest` | 70/70（新規テスト 1 件を含む） |
| Debug ビルド（`ConvoPeq` と `ISREvidenceExporterTests`） | 成功（110 ステップ） |
| Debug の `ISREvidenceExporterTests` | PASS（ctest -C Debug で 1/1） |
| `isr-verify-proof-scope.ps1` | PASS |
| `isr-verify-gate-wiring.ps1` | PASS |
| seed モードの provenance 検証（既定 CI 経路） | PASS（8 artifact + manifest） |
| `isr-run-tiered-verification.ps1 -Tier standard` | 完走。160 PASS / 0 FAIL（初回は inventory 未生成で停止したため `isr-generate-authority-inventory.ps1` を実行してから再実行） |

## 決定と未解決

決定:

- 判定不能・未測定は合格にしない。fixture と fallback は `synthesized` と明示し、gate の合格条件に使えない。
- `shutdown_trace.json` は v1 と v4 の両方を許す。v1 は placeholder / seed、v4 は実測 emitter の形式である。
- B11-2 と B11-3 は 1 ブランチにまとめる（上記）。

未解決（Owner 判断が必要）:

1. **`closure_graph.json` の生成経路。** `ClosureGraphWalker::validateGraph()` は `runPublicationPrecheckNonRt()` の中だけで呼ばれ、CLI 証跡 run では publish が precheck を通過しても closure が書かれなかった。常時必須にするなら生成経路の接続が要る。条件付き（transition があった run だけ必須）にする選択肢もある。
2. **`retire_latency_report.json` / `payload_tier_report.json` の実測者。** 現状の書き手は seed・fixture・fallback だけである。CI シナリオランナーを作るのか、`scenarioRun=true` を名乗る run を作らないのかを決める必要がある。
3. **CI で live を回すための音声デバイス。** `isr-verification.yml` は `windows-latest` で、ASan ジョブだけが VB-CABLE を入れる。live 証跡を既定で取るなら、同じセットアップが必要になる。
4. **`hb_violation_report.json` の `status=violation`。** 強制モードの live run で記録済み trace を評価した結果が `violation` になった。HB シナリオスイートの期待値なのか、実装上の違反なのかは未判定である（B-11 の範囲外として記録）。

## 再現手順

```bat
cmake --build build --config Release --target ConvoPeq ISREvidenceExporterTests
build\ISREvidenceExporterTests_artefacts\Release\ISREvidenceExporterTests.exe
pwsh -NoProfile -File .github\scripts\test-isr-verify-evidence-provenance.ps1

set CONVO_ISR_RUNTIME_RUN_ID=live-local-1
build\ConvoPeq_artefacts\Release\ConvoPeq.exe --verify-runtime-evidence-live --cli-run --cli-exit-ms 4000
```

live の実行はカレントディレクトリの `evidence\` に書く。リポジトリ直下で実行すると `evidence\` が更新される（`.gitignore` 対象）。
