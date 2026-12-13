# B-11 方針の確定（6 項目）と段階 1 の実装計画

- 作業日時: 2026-11-25 17:40
- 対象ブランチ: `impl/per-entry-20261125`（基準コミット `26c5b33f`、直前の設計レビューは `79278759`）
- 位置づけ: **設計方針の確定**と**段階 1 の実装計画**。実装・測定・gate 変更・Push・PR・merge は行っていない。
- 関連: `doc/work113/20261125-1630_B11設計/report.md`（設計レビュー）、`doc/work113/20261125-1740_B11方針と計画/stage1_plan.md`（実装計画の詳細）

## 1. 確定した方針

Owner の推奨を設計方針として確定する。以下は「決めたこと」であり、実装の承認ではない。

| # | 論点 | 確定 | 設計への帰結 |
| --- | --- | --- | --- |
| 1 | `retireSlot` / `MutableAuthority` | **v4 の必須 family から外す。新しい観測対象として定義しない** | `families` は観測結果のみ。宣言は別フィールドまたはポリシー側へ。`MutableAuthority` という tier を作らない |
| 2 | 50 ms 基準と実測の不一致 | **基準は維持し、実測結果をそのまま fail として扱う** | `withinThreshold` は判定器の値をそのまま書く。計測のために閾値・`N_req`・対象経路を動かさない |
| 3 | `scenarioRun` の宣言主体 | **実際にシナリオを実行する runner に限定する** | collector は true を宣言しない（現行どおり）。未実行なら false。`true` なのに根拠（`scenarioId`）や実測 artifact が無い場合は検証で落とす。`false` で実測があるのは矛盾としない |
| 4 | evidence consistency script | **新設する。runner への接続はテスト完了後** | 呼出し箇所（`isr-run-tiered-verification.ps1:186`）は既にある。スクリプトを実装し、フィクスチャ試験を通してから経路を有効とみなす |
| 5 | Release 通常実行での retire latency 測定 | **通常 Release 経路には追加しない** | emitter は `emitCIArtifacts` / 最終違反レポート経路（Debug・CI・強制証跡）にだけ置く。通常 Release は何も書かない |
| 6 | collector の `runId` 上書き | **上書き禁止。欠落は補完、不一致は fail** | `-Force` を外し、既存値と `runtimeRunId` を比較する |

### 1.1 方針 1 の補足（transition が無い run の扱い）

`retireSlot` を外すと、v4 の必須 family は `activeNode` / `fadingNode` / `transitionNext` になる。ただし `fadingNode` と `transitionNext` は**遷移が起きた run にしか現れない**（`AudioEngine.Commit.cpp:288-296`）。定常 publish では `activeNode` だけである。

したがって v4 を「3 種すべて必須」にすると、遷移の無い run が落ちる。設計としては次のどちらかを選ぶ必要がある（段階 4 の承認事項）。

- **(a)** `activeNode` は常時必須、`fadingNode` / `transitionNext` は「遷移を観測した」と artifact が申告したときだけ必須（artifact に `transitionObserved` を持たせる）。
- **(b)** `families` は観測結果なので、v4 は「`activeNode` が存在し、観測された family の tier が有効値であること」だけを検査する。

推奨は **(a)**。遷移を観測したのに family が欠けている状態を検出でき、遷移の無い run を不当に落とさない。**(b)** は検査が弱すぎて、`families` を空にしても通る。

### 1.2 方針 2 の帰結（承知しておくべき影響）

`withinThreshold=false` をそのまま書くと、strict runtime evidence の run では次が落ちる。

- `isr-verify-v7.ps1`（`withinThreshold` が true であることを要求）
- `isr-verify-safety-regression.ps1`（`publicationLatencyP99Ratio` が基準 1 の ×1.05 を超える）

これは**測定の正しさと gate の合否を分離した結果**であり、不具合ではない。PR の通常 CI は seed 経路（`requireRuntimeEvidence` 既定 false）なので影響しない。影響するのは `workflow_dispatch` で `requireRuntimeEvidence=true` を指定した run だけである。段階 3 の完了報告では、この run が落ちることを「想定どおり」と明記する。

### 1.3 方針 5 の帰結（どこに置くか）

`DebugRuntime::emitCIArtifacts()` は Release で早期 return する（`ISRDebugRuntime.cpp:147-149`）。強制証跡モード（`--verify-runtime-evidence-live`）では `isForceEvidenceEmission()` が真なので通る。したがって emitter をこの系列に置けば「通常 Release では書かない／証跡モードでは書く」が既存の分岐だけで成立する。新しいフラグも新しい I/O 経路も要らない。

## 2. 前回報告の訂正（Owner 指摘の受容）

**訂正**: 「collector が `scenarioRun` を false に固定する」は誤り。実際は「manifest に `scenarioRun` が無ければ false を補完する」であり、既存値は保持される（`isr-run-runtime-evidence.ps1:262-264`）。

正しい理解は次のとおり。

- `isr-generate-runtime-evidence.ps1:142` が fixture の manifest に `scenarioRun = $false` を書く。
- `isr-run-runtime-evidence.ps1` は項目が無ければ false を補完する（既存値は保持）。
- **リポジトリ内に true を書く箇所が無い**ため、結果として常に false になる。

したがって本質は「collector が false を強制していること」ではなく、**シナリオを実行する主体が存在せず、実行済みを宣言する主体も無いこと**である。設計レビュー報告書の該当箇所と AGENTS.md を訂正した。

## 3. 段階 1 の前提として新たに判明した欠陥

段階 1 の計画を作る過程で、`-RequireRuntimeEvidence` の経路に**4 つ目の欠陥**を見つけた。

`isr-run-tiered-verification.ps1:185` は検査対象を `evidence/runs/<runId>/evidence` としているが、**このディレクトリを作る処理がリポジトリ内に無い**（`git grep` で該当は 185 行と 186 行だけ）。collector は `evidence/` 直下に書く。つまり consistency script を新設しても、渡される先は空である。

段階 1 では、この 4 点（存在しない呼出し先、無効な `-AllowSynthesis`、`runId` の上書き、per-run ディレクトリの不在）をまとめて直す。詳細は `stage1_plan.md`。

## 4. 段階 1 の範囲（要約）

| 項目 | 内容 | 変更するファイル |
| --- | --- | --- |
| S1-1 | `isr-verify-evidence-consistency.ps1` の新設とフィクスチャ試験 | `.github/scripts/`（新規 2） |
| S1-2 | `-AllowSynthesis` の明示的な parameter 化（既定は fail-closed） | `isr-run-runtime-evidence.ps1`、`isr-run-tiered-verification.ps1` |
| S1-3 | `runId` の不一致検出（`-Force` 廃止） | `isr-run-runtime-evidence.ps1` |
| S1-4 | per-run evidence ディレクトリの作成（copy）と `-EvidenceRoot` の整合 | `isr-run-runtime-evidence.ps1` |
| S1-5 | `scenarioRun` の宣言責任の整理（collector は true を宣言しない、矛盾は検証で落とす） | `isr-run-runtime-evidence.ps1`（コメント）、`isr-verify-evidence-consistency.ps1` |

C++ の変更は無い。artifact の生成もしない。閾値・`N_req`・`measured` の定義も変えない。

## 5. 段階 1 の完了条件

1. `-RequireRuntimeEvidence` の経路が、artifact が未測定でも**理由を伴って最後まで走る**（停止しない）。
2. 実測 artifact が 1 つも無い run では、provenance 検証器が**未測定として落とす**（合格に読み替えない）。
3. `runId` の混在、`synthesized` の洗浄、`scenarioRun` と実測の矛盾を、新設スクリプトが検出して落とす。
4. 新設スクリプトのフィクスチャ試験が全ケース通る。
5. PR の通常 CI（seed 経路）の結果が変わらない。

## 6. 段階 1 のあとの見通し

段階 2（`closure_graph.json`）は C++ 変更なしで到達できる見込みで、段階 1 の完了が前提になる。段階 3（`retire_latency_report.json`）は emitter 1 箇所で足りるが、`N_req=59` を満たす実行時間の校正が要る（校正は測定なので別承認）。段階 4（`payload_tier_report.json`）は §1.1 の (a)/(b) の決定と、v4 の変更承認が先になる。
