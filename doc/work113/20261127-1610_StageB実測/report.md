# C案 Stage B（Phase 5 / Phase 6）実測 完了報告

実行日時: 2026-11-27 16:04:26〜16:05:20
Run ID: `stage4-live-20261127-01`
sandbox: `C:\VSC_Project\isr-sandbox\stage4-live-20261127-01`
固定 commit: `78e9e5125ab05af710ceb7e756e17ef7f2606316`
Phase 6 ラッパー: `35CC14E5019FD09D19A91F1007436C770F74EF7E3C6038D9A85FC0BBE9BE0F24`（実行前に一致を確認）

## 1. 結論

**Stage B は計画上の期待結果をすべて満たして完了した。** 停止条件に該当した項目は無い。

- Phase 5 は exit 0、gate は `status=ok` で 12 条件がすべて成立した。APPDATA は完全復元され、マニフェストも一致した。
- Live Runtime は ASIO（Voicemeeter Virtual ASIO）192000 Hz / 1024 samples で成立し、callback は 1,378 回、IR もロードされた。closure graph は `valid` で nodeCount 3。
- Phase 6 は必須 7 検証器がすべて PASS。v7 は retire 遅延 5.751878 s による仕様どおりの FAIL、safety-regression は publicationLatencyP99 の 1 violation による仕様どおりの FAIL。
- 証跡の増分は `evidence_consistency_report.json` 1 件（1,102 B）だけで、consistency 完了後の差分は 0 件。宣言した `evidenceUnchanged` は `true`。
- 再実行、再ビルド、証跡の改変は行っていない。

## 2. Phase 5 の gate（§10.1）

実行コマンド（1 回のみ）:

```powershell
pwsh -NoProfile -File "<SB>\run_stageB.ps1" -SandboxRoot "<SB>" -RunId "stage4-live-20261127-01"
```

| 項目 | 実測 |
| --- | --- |
| 終了コード | 0（`reports\phase5_exit.txt` に `Phase5ExitCode=0`） |
| 所要 | 17.13 秒（pwsh 起動を含む）。ランナー開始 16:04:26.09、gate 保存 16:04:42.64 |
| schema | `stageB_gate_v1` |
| runId | `stage4-live-20261127-01` |
| status | `ok` |
| precheckOk / manifestBeforeOk / backupOk / seedOk | すべて true |
| collectorExitCode | 0 |
| restoreOk / manifestMatch | ともに true |
| holdPreserved | false |
| errors | `[]` |
| APPDATA のファイル数 / 合計バイト | 32 / 1,115,827,423 |

`reports\stageB_gate.json` の SHA-256 は `37009D99846CD655D5FA837632317F4DB38B55ABC97B42518F2F7F41AB1F29B3`。

## 3. Live Runtime の成立条件（§10.2）

| 対象 | 実測 | 判定 |
| --- | --- | --- |
| `live_runtime_evidence.json` の provenance / status | `runtime` / `measured` | OK |
| engineInitialized | true | OK |
| audioCallbackCount | 1,378 | OK |
| irLoaded / irLength | true / 51,794 | OK |
| deviceType / deviceName | `ASIO` / `Voicemeeter Virtual ASIO` | OK |
| sampleRateHz / blockSamples | 192,000 / 1,024 | OK |
| runId | `stage4-live-20261127-01` | OK |
| `closure_graph.json` の status / nodeCount / edgeCount | `valid` / 3 / 2 | OK |
| closure の runId / publishTicket | 一致 / 5 | OK |
| `payload_tier_report.json` | `status=generated`、`measurementComplete=true`、`topologyPublishCount=5`、`transitionObserved=true`、`violations=0`、`rtLocalLeaks=0` | OK |
| payload の family | activeNode 5（InlineImmutable）、fadingNode 1、transitionNext 1（ImmutableShared） | OK |
| `retire_latency_report.json` | `status=measured`、observations 134、`withinThreshold=false`、最大 5,751,878,000 ns | 実測（FAIL 想定） |
| `world_lifecycle_audit.json` | publishedCount 1、retiredCount 0、activeWorldCount 1 | OK |
| `evidence_manifest.json` | `generationMode=runtime`、`runtimeRunId` 一致、artifact 26 件、`proofLevel=full`、`buildMode=CI`、`scenarioRun=false` | OK |
| artifactDetail の measured | 主要 8 artifact（closure / hb trace / hb violation / retire timeline / shutdown / retire latency / payload tier / live runtime）がすべて `measured=true`、provenance `runtime` | OK |

アプリの実行区間は 07:04:28.830Z から 07:04:40.236Z（11.41 秒）、終了コード 0。

## 4. 必須 7 検証器（§10.3）

| 検証器 | exit | 主な出力 |
| --- | ---: | --- |
| v3 | 0 | `[PASS] closure_graph.json schema=closure_graph_v1` |
| v4 | 0 | `[PASS] payload_tier_report.json`、`[PASS] payload tier family contract verified` |
| v6 | 0 | `[PASS] shutdown_trace.json schema=shutdown_trace_v1\|shutdown_trace_v4` |
| v9 | 0 | `[PASS] payload tier aggregate contract verified` |
| v10-ownership-cycle | 0 | `[PASS] ownership cycle gate` |
| evidence-provenance | 0 | `[PASS] evidence provenance gate (runtime mode)` |
| evidence-consistency | 0 | `[PASS] evidence consistency gate (C1-C7)` |

`stageB_phase6_summary.json` の `requiredExits` も 7 件すべて 0。Phase 6 の終了コードは 0。

## 5. v7 の想定 FAIL（§10.4）

| 項目 | 実測 |
| --- | --- |
| exit | 1 |
| メッセージ | `Retire latency threshold exceeded` |
| `withinThreshold` | false |
| observations / required | 134 / 59（59 以上を満たす） |
| 最大遅延 | 5,751,878,000 ns（5.751878 s） |
| 閾値 | 50,000,000 ns（変更なし） |
| 経路 | queue 132 件（50 ms 超 101）、drain 1 件（超 1）、sync 1 件（超 0）、quarantine 0 |
| 完備性 | requests 260 / completions 260 / pending 0 / overflow 0 |

50 ms 閾値と N_req=59 は変更していない。FAIL を PASS に変える修正も行っていない。

## 6. safety-regression の想定 FAIL（§10.5）

隔離先 `reports\safety-check-work\repo\` で実行し、ライブ `repo\evidence` には書き込ませていない。

| 入力 | 状態 |
| --- | --- |
| `retire_latency_report.json` | あり（`repo\evidence` から複製） |
| `rebuild_admission_8_1_metrics_report.json` | 不在（補充なし） |
| `observe_shim_usage_report.json` | 不在（補充なし） |
| `cleanup_deferred_report.json` | 不在（補充なし） |
| `trigger_audit_report.json` | 不在（補充なし） |
| `safety_regression_remeasure_report.json` | 不在（補充なし） |

| 項目 | 実測 |
| --- | --- |
| exit | 1 |
| `publicationLatencyP99Ratio` | 2 |
| baseline ratio / threshold | 1 / 1.05 |
| `publicationLatencyP99` | false |
| `safetyPass` | false |
| violations | 1（`publication latency p99 ratio regressed: current=2 threshold=1.05 baseline=1`） |
| 出力 | `outputs\safety_regression_report.json`（2,090 B）、`outputs\safety_failure_window_history.json`（276 B） |

ライブ証跡には出力 2 ファイルを置いていない（証跡の増分は consistency レポートのみ）。

## 7. engine teardown manifest（§10.6）

`repo\logs\live.log`（385 行、26,688 B）で確認した。

| 行 | 内容 |
| --- | --- |
| 47 | `[CLI] Applied order mode: conv-peq` |
| 176 | `[CLI_IR] isIRLoaded=1 irLen=51794` |
| 178 / 186 | `[CLI_REBUILD] isIRLoaded=1 irLen=51794` / `[CLI_REBUILD] Forced rebuild intent submitted` |
| 364 | `[DIAG] ~AudioEngine: shutdown sequence complete exit` |
| 382 | `[D123] SHUTDOWN: mainWindow.reset() completed` |
| 383 | `[verify-runtime-evidence-live] final manifest written by engine teardown engineId=1` |
| 385 | `[D123] LOGGER_DETACH / SHUTDOWN_END` |

- `by fallback` を含む行は 0 件（`fallback` の語も 0 件）。
- 対象エンジンは 1 個で、`~AudioEngine` の shutdown 完了後に final manifest が書かれている。
- 制約: ログにはエンジン生成時の engineId を出す行が無いため、「engineId=1 が shutdown 対象である」ことは、単一エンジンの実行と `~AudioEngine` 完了直後の manifest 行という順序で確認した。これ以上の照合はログに情報が無い。

## 8. APPDATA の復元とマニフェスト一致（§10.7）

| 確認 | 結果 |
| --- | --- |
| 退避前 / 復元後のマニフェスト | 33 行（ヘッダ + 32 ファイル）で完全一致。SHA-256 はどちらも `E6FED8F4D950F51F92F7DDDFB8B0A8A4CD475F17FD3794CA33A709887B287BBA` |
| 復元後の APPDATA と Phase 0 の保存マニフェスト | 32 ファイルのパス・サイズ・SHA-256 がすべて一致 |
| hold | 残っていない |
| `userdata\appdata-after-stage4-live-20261127-01` | 存在（3 エントリ） |
| ConvoPeq プロセス | 0 件 |

## 9. generatedAtNs の未解決事項（§10.8）

- runtime 側の artifact は steady clock 系の値（例: `live_runtime_evidence.json` の `generatedAtNs=22832475223200`、約 6.3 時間）を書く。
- `retire_latency_post_teardown.json` は `generatedAtNs=1795763080270000000` で、Unix epoch 系の値である。
- この不一致は Stage B では修正していない。`isr-verify-validator-tiering.ps1` は sandbox に配置されておらず、必須 7 本にも含まれないため実行していない。SLA 判定の結果は本報告の PASS / FAIL とは分離している。

## 10. 証跡の一覧と SHA-256（§10.9）

`repo\evidence` は 55 ファイル（直下 28、`runs\stage4-live-20261127-01\evidence` 27）。全 55 行の SHA-256 は `reports\stageB_evidence_hashes.tsv`（6,326 B、`519369CF62F66BBABB4D5C5184227170B027EA55AB388DF08A795EBF9E942E71`）に記録した。直下 28 ファイルは次のとおり。

| ファイル | サイズ | SHA-256 |
| --- | ---: | --- |
| `atomic_dotcall_scan.json` | 149 | `3BFA558B1D5476A2D74EFFF298DD52B319BC649A3F0F1A5B9A9813668A4E916C` |
| `closure_graph.json` | 446 | `ED752FD937214BD8770F4DF61179C180627ED9F025BAE81ED57CD51F60E5295D` |
| `deferred_health.json` | 307 | `042F6BA544B1787FD08CB4DAACE39C2D3E4726029E0B02F7FFAAFA28DBA5240C` |
| `epoch_reclaim_audit.json` | 172 | `4B21746FAF72DB291D12430C475232E52BDD21DF936B01F369BA01E2701B5C4F` |
| `evidence_consistency_report.json` | 1,102 | `2F4CE3B503002EB73020FDBAF4C93797A2873C8D3B61976BAFC5FBDC56A7146F` |
| `evidence_manifest.json` | 7,153 | `1150E9FB319DE442D9826A72AB3793A6A12529014948A4754F6A91D260BB6D21` |
| `hb_graph_trace.json` | 1,314 | `FC9A8040D4FBD178E29EEC90A027320D8287EB4E83BE7F29CC9828B318086862` |
| `hb_violation_report.json` | 77,644 | `6706ADE2C6F46CDE8B8D9C1B57710B11FEB6F16152F2DEE52C0110E3E52B88E9` |
| `live_runtime_evidence.json` | 714 | `5BA765271E34E189F188FD4289BE92B13228DBDE09952A83422D3DE12801ACAD` |
| `mutation_fault_trace.json` | 271 | `34DCB79B23D3853E823FD5023C080632804F69481A970165DFFBDD4C28A81844` |
| `ownership_closure_check.json` | 146 | `1973995A1301550C9C7AFE387DB09BCB71F15222A4542FA6C9B832A17F349FB5` |
| `payload_tier_report.json` | 1,491 | `20ACEEF736EF6B9D67595E3F64EFD2D011164704555B9BA17633D78842BBAEEE` |
| `publication_failure_log.json` | 290 | `52B8706A190D6A7309DD6FE015CF05823110A904A042018F62063E348DB658F9` |
| `publication_progress_log.json` | 455 | `2D65C899C69CB6C2C441732619FF5ECE07AC17C78925023563D5F0044F0CD6E3` |
| `reader_registry_final.json` | 466 | `59844B48297377AB8199A2825437A881B63874E81C52CB7131CD31F31BF5C956` |
| `reader_registry_post_teardown.json` | 473 | `8F1EDE0165F6831190796BD83FCF9CE40423701BB06C24154D0EC9BF0526704C` |
| `recovery_trace.json` | 686 | `4C161ABEB4937799B1C4FF2F600FACF6AB13F806E65027E5BCC7DEFC78FFEE49` |
| `retire_latency_guard_instances.json` | 1,107 | `78B94EA4638FFEC92D66A412C7FC500C7F1015B3B698A3A2567B21808C034CF0` |
| `retire_latency_post_teardown.json` | 2,056 | `31538D5835D9480C5FD0911E0B98AE4D4A813ABDB85C8AF4CE5B9F3EE47B750D` |
| `retire_latency_reader_holds.json` | 558 | `BE8CB6B586DE14A17C265232696D9CB5BDA74FB66A835488E706D5771C60CAA7` |
| `retire_latency_report.json` | 1,264 | `9C783F780E2F680073E41F938AE58C61B0F4B7BF81787ACC7909F1944911F3EC` |
| `retire_timeline.json` | 1,215 | `D61E77C5245580A8B3496736FC60AC2B64DB19DD04A82DDDEB248BED85E03DA6` |
| `runtime_budget_report.json` | 552 | `5B4CF664FF22BFB45CA2CB4FF88241809C521573AC4A201E13FEE7442A65932A` |
| `runtime_snapshot.json` | 330 | `7CA9E1D5434BF84D0FC5ADAB864E28F0A4DB378EE74D18AFEA8B1EBBDF982B7A` |
| `shadow_compare_cadence.json` | 374 | `5BBD8577C24BB00A8E36A4BB38423B6DC0F8040500ECB4A712D9C81B7060B66B` |
| `shutdown_trace.json` | 1,792 | `8C614CE14D68C82C106080AA27853A341EC09220C7F552C51B30068D68F3C0F1` |
| `world_lifecycle_audit.json` | 582 | `0F9A45FD7857ECA37ED60A13EEDA0403A12FA999D3C89643BF13F03D0332CBFC` |
| `world_retirement_telemetry.json` | 451 | `9FDDDFBFAFE719B996023CE321C68501C2A58C48B2ADBA669B573BD4F759C0A9` |

`runs\stage4-live-20261127-01\evidence` の 27 ファイルは Phase 5 終了時点の直下コピーで、`evidence_manifest.json` の SHA-256 は `1150E9FB319DE442D9826A72AB3793A6A12529014948A4754F6A91D260BB6D21`（直下と同一）。

実行記録は次のとおり。

| ファイル | サイズ | SHA-256 |
| --- | ---: | --- |
| `stageB_gate.json` | 640 | `37009D99846CD655D5FA837632317F4DB38B55ABC97B42518F2F7F41AB1F29B3` |
| `stageB_run.log` | 2,653 | `F77A59F90092913A3954EFF113F0B58ECF67F6C4249DF29F2554392C39BDE4D6` |
| `stageB_collector.log` | 1,149 | `568A6094DC4F5583B086F1D63B598A583727A0CD9F45F630A53AD4FD981E78AD` |
| `stageB_verifiers.log` | 2,944 | `D45BEC8C6C60ABDA7223E819F2965B947DD35EB17592AEF0A341BD9FCC26A79A` |
| `stageB_phase6_summary.json` | 1,952 | `BFE38E9132066062A97C0C07FBF878C4FC859ADEF77CC8427CECF58B99B4FBB7` |
| `phase5_exit.txt` | 17 | `7817B2DBB2E33673042589DFE17A2CBA5AD8C8CE06BF340EE65A667EC25BEB04` |
| `phase5_stdout.log` | 2,634 | `94F67ECBD92468B04BDDA4D1842EB75E95A1DD03CB45C7B13D2D0955C49B5729` |
| `phase6_stdout.log` | 642 | `7161E968F7A52A6EFACA2C40A63125CBAC078354E1AF0C4ED356C576830195C7` |
| `appdata_manifest_before.tsv` | 3,428 | `E6FED8F4D950F51F92F7DDDFB8B0A8A4CD475F17FD3794CA33A709887B287BBA` |
| `appdata_manifest_after.tsv` | 3,428 | `E6FED8F4D950F51F92F7DDDFB8B0A8A4CD475F17FD3794CA33A709887B287BBA` |
| `safety-check-work\inputs.tsv` | 340 | `5EA17AC0AD2FEE077022A2F7011C1693EDF8DFC4007B9AB4CCDFF5149AF04B7F` |
| `safety-check-work\outputs\safety_regression_report.json` | 2,090 | `97EAF3C7A86F6DF75783F255C0AB3C7E68CE5A5EFFE1F5DE44436DA7D5D3DEBC` |
| `safety-check-work\outputs\safety_failure_window_history.json` | 276 | `1E1D938F3635D7098771BEF92555A07031A276CA023C0604E49C9383F6738841` |

Stage A の記録（`phase4_script_hashes.tsv`、`phase4_collector.diff`、`phase1_source_manifest_pre/post/postbuild.tsv`、`phase4b_runner_update.json`）は変更せずに残している。

### 10.1 証跡の不変性

| 区間 | 結果 |
| --- | --- |
| Phase 6 開始前 → consistency 直後 | 54 → 55 ファイル。増分は `evidence_consistency_report.json`（1,102 B）のみ。削除・サイズ変更・ハッシュ変更・想定外の新規は 0 |
| consistency 直後 → Phase 6 終了 | 55 → 55。追加・削除・サイズ・ハッシュの差分 0 |
| Phase 6 開始前 → 終了 | 増分は同じ 1 件のみ、他は不変 |

## 11. 停止条件への該当（§10.10）

| 停止条件 | 該当 |
| --- | --- |
| Phase 0 の前提不一致 | 無し（実行直前に全項目を再確認） |
| source / exe / IR / collector / verifier のハッシュ不一致 | 無し |
| Phase 5 の exit 非 0 | 無し（0） |
| gate status が `ok` 以外 | 無し（`ok`） |
| APPDATA 復元失敗 | 無し |
| APPDATA マニフェスト不一致 | 無し |
| callback count = 0 | 無し（1,378） |
| engineInitialized = false | 無し（true） |
| irLoaded = false | 無し（true） |
| closure 未測定 / runId 不一致 | 無し（valid、nodeCount 3、runId 一致） |
| payload topologyPublishCount = 0 | 無し（5） |
| v3 / v4 / v6 / v9 / v10 / provenance / consistency の FAIL | 無し（7 / 7 PASS） |
| engine teardown manifest 行の欠落 | 無し（383 行目） |
| fallback manifest 行の出現 | 無し（0 件） |
| safety 隔離コピーの入力・出力不備 | 無し（出力 2 ファイルを保存） |
| holdPreserved = true | 無し（false） |

## 12. 補足と新たに判明した点

- **アプリが `build-verify\ConvoPeq_artefacts\Debug` に 2 ファイルを作った**。`ConvoPeq.log`（13,809 B、JUCE ログ）と `asio_blacklist.txt`（104 B）である。blacklist の中身は `BRAVO-HD` と `ASIO4ALL` で、Voicemeeter は含まれない。いずれも実行時の副産物で、証跡ではない。
- `repo` の増分は 56 ファイル（証跡 55 + `logs\live.log`）。
- `hb_violation_report.json` は `status=violation`、`violations=["scenario_failed:retire_delay"]`。scenarioResults は forced_reorder / epoch_lag / observe_race が pass、retire_delay が fail（observations 134、最大 5,751,878,000 ns）。§9.1 の retire 遅延と同じ実測であり、必須 7 本の PASS とは独立である。
- `source` 7,403 ファイル、`run_stageB.ps1`（`2949D73F…`）、検証器 11 本（`phase4_script_hashes.tsv` と 11 / 11 一致）は不変。統合ツリーの HEAD は `78e9e512` のまま。
- 証跡は改変していない。追加された `evidence_consistency_report.json` は consistency 検証器の正規出力である。

## 13. 判定

**Stage B 完了。** 必須 7 検証器 PASS、v7 と safety-regression は仕様どおりの FAIL、APPDATA は完全復元、final manifest は engine teardown が書き、fallback は使われていない。

再実行はしない。sandbox は証跡とともに保持する。
