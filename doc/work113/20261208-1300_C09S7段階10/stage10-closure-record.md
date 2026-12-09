# C09S-7 Stage 10 クローズ記録（r4b 最終判定）

- 記録日時: 2026-12-09 14:17
- 正本ツリー: `C:\VSC_Project\integ\ConvoPeq`
- branch: `impl/p0-20261129`
- HEAD: `c4a3397ad9dd15c16a02b57d28612fbcf1562584`
- 対象: C09S-7 Stage 10 r4b（P0 最終是正）
- 判定: **条件付きで受け入れ、Stage 10 をクローズする。**
- 本記録は r1〜r4b の報告・対応表を上書きしない。詳細は
  `stage10-completion-report-r4b.md` と `evidence-r4b/` を正とする。

## 1. クローズの条件

| 項目 | 状態 |
|---|---|
| r4b の実装（b3 の atomic RMW、dtor の停止境界 RMW、構造検査、R2-11） | 受け入れる |
| `C09S7RollbackTests` 531 checks / `C09S7StructuralTests` 194 checks / `C09S7ProducerContractTests` 231 checks / `C09SaveStructuralTests` | PASS を受け入れる |
| M49（RMW→load 変異） | KILLED を受け入れる |
| R2-11 | PASS を受け入れる |
| **CTest 10 回連続成功** | **未達。10/10 PASS とは記録しない** |
| **M1 `postRecoveryFailureSignal` max 20 µs 契約** | **再現性をもって達成したとは認定しない** |

CTest 10/10 と M1 20 µs の未達は、閾値・サンプル数・判定条件を変更せずに記録する。
未達を隠すための緩和は行っていない。

## 2. r4b の修正と受け入れ根拠

| # | 修正 | 受け入れ根拠 |
|---|---|---|
| 1 | `NoiseShaperLearner::linearizeSnapshotPublish()` を追加し、`sessionRunToken_` に対する `fetchOrAtomic(..., 0, acq_rel)` の no-op RMW とした（`src/NoiseShaperLearner.cpp:2162-2172`、宣言 `src/NoiseShaperLearner.h:292`） | RMW は Modification Order に参加するため、停止開始の `fetchOrAtomic(..., kRunStopBoundaryBit)` と同じ atomic 上で全順序になる。返る変更前 token で先後を判定できる |
| 2 | `AudioEngine::publishHealthySnapshot()` の (b3) を `linearizeSnapshotPublish()` に置換（`src/audioengine/AudioEngine.CtorDtor.cpp:859-868`） | b3 の返り値で「capture 時 token との完全一致」と「停止境界 bit0」を判定し、不一致・停止中は Snapshot を空にする |
| 3 | `~NoiseShaperLearner` に停止境界 RMW を追加（`src/NoiseShaperLearner.cpp:193`） | デストラクタ経由の停止でも bit0 が立ち、b3 の RMW が停止を観測できる（従来は `workerState = Stopping` のみで token が立たない窓があった） |
| 4 | 構造テスト（RB-31 / RB-50）に RMW 検査を追加 | 「b3 が `linearizeSnapshotPublish()` を呼ぶ」「b3 区間に `sessionRunToken()` が無い」「実装が `fetchOrAtomic(sessionRunToken_` を含み `consumeAtomic` を含まない」「引数が 0 の no-op」「lock を取らない」を固定 |
| 5 | M49（b3 を RMW から load に戻す変異）を追加 | **KILLED**。RB-31 / RB-50 の 4 検査が検出 |
| 6 | R2-11 を維持 | **PASS**。テストで設定した同期条件下で実 `stopLearning()` と競合させ、旧 Session が valid にならないことを検査 |
| 7 | Worker 初期 Session 初期化の成功・失敗・再試行経路のテスト | PASS（`C09S7RollbackTests` 531 checks に含む） |

補足: `sessionRunToken_` への書き込みは 5 か所すべて RMW（`fetch_or` ×3 / `fetch_add` / CAS）で、
plain store は無い。`sessionMutex` は取得せず、`learnerSnapshotMutex_` の保持範囲も不変。
RT スレッドに mutex・待機・ブロッキング処理は追加していない。

### 2.1 等価変異の扱い

M44 / M47 / M50 / M51 の SURVIVED は、b2 と b3 が同じ bit0 条件を二重に判定しているための
等価変異である。片側だけを削除しても、token が一致する場合は他方が同じ値を見るため
意味が変わらない。**両側を同時に削除する M52 は KILLED**（R2-8e の 3 検査）であり、
生存が「重複（多重防御）」によるものであることを実行で確認した。
これらを未解決の実装不具合とは扱わない。

## 3. テスト結果（最終）

| テスト | 結果 |
|---|---|
| `C09S7RollbackTests` | **531 checks PASS**（R2-8a〜e、R2-9、R2-11、計2・計3・計4 を含む） |
| `C09S7StructuralTests` | **194 checks PASS** |
| `C09S7ProducerContractTests` | **231 checks PASS** |
| `C09SaveStructuralTests` | **PASS** |
| M49（RMW→load） | **KILLED**（構造検査 4 件） |
| R2-11 | **PASS** |

変異の最終判定:

| ID | 変異 | 判定 |
|---|---|---|
| M43 | `stopLearning()` の停止境界 set 削除 | KILLED（6 検査） |
| M44 | b3 の bit0 判定削除 | SURVIVED（等価変異） |
| M45 | `beginSessionRun()` の停止境界解除削除 | KILLED（6 検査） |
| M46 | b3 自体の削除 | KILLED（4 検査） |
| M47 | 旧パターンの bit0 判定削除 | SURVIVED（等価変異） |
| M49 | **b3 を RMW→load** | **KILLED**（4 検査） |
| M50 / M51 | 片側の bit0 判定削除 | SURVIVED（等価変異） |
| M52 | **b2 と b3 の bit0 判定を同時削除** | **KILLED**（3 検査） |

M26〜M42 は r4b が対象関数を変更していないため再実行していない。M48 は変更外。

## 4. CTest 10/10 は未達

`ctest -C Release -j 1 --output-on-failure` を 5 セット・計 23 回実行した。

| セット | 実行数 | PASS | 失敗 | 失敗した検査 |
|---|---|---|---|---|
| A | 2 | 1 | 1 | `TailLayerPerfTests` |
| B | 10 | 9 | 1 | `TailLayerPerfTests` |
| C | 3 | 2 | 1 | M1（`ISRSemanticValidationRejects` 内） |
| D | 4 | 3 | 1 | `TailLayerPerfTests` |
| E | 3 | 2 | 1 | M1（同上） |
| 連続ドライバ | 1 | 1 | 0 | — |
| **合計** | **23** | **18** | **5** | Tail 3 / M1 2 |

- **最良は 9/10。10/10 PASS は達成していない。**
- 10/10 PASS とは記録しない。達成したとも書かない。

## 5. M1 20 µs 契約

- 契約（max 20 µs、有効標本 90、median / p95 の参考値）は**変更していない**。
- **再現性をもって達成したとは認定しない。**
- 失敗時は n=90 のうち 1 標本だけ 29〜30 µs で、median 1 µs、p95 1 µs だった。
- `ctest -R ^ISRSemanticValidationRejects$` の単独実行でも **9 回中 2 回 FAIL** した。
  他テストを走らせていない状態で再現するため、スイートの並びや今回の変更に起因しない。
- RES-F の wall/cpu 1.25 条件も変更していない。

## 6. タイミング異常の原因

- 90 標本中の単発 29〜30 µs、median / p95 = 1 µs という分布は、
  スケジューリング等による一時的な実行環境の影響と整合する。
- ただし、**特定の常駐プロセスが原因であることまでは確定していない。**
  原因を断定しない。「環境依存のタイミング異常が疑われる未達」として記録する。

## 7. 独立確認と証跡の保管先

| 項目 | 値 |
|---|---|
| Release `ConvoPeq.exe` のサイズ | 48,259,584 bytes |
| SHA-256 | `0fd55f971b3fe9d9e64450b6e4b3b5f462c6fad0884265a698e3c5aec4f3350a` |
| 製品バイナリの文字列スキャン | 確認対象 10 項目について検出なし（`C09S7` は診断ログ接頭辞の 2 件のみ） |
| 独立確認による対象 CTest 9 件 | 9/9 PASS（Owner 提供の独立確認結果） |
| Dropbox への r4b 証跡コピー | 55 ファイル、55/55 SHA-256 一致 |
| 本クローズ記録を加えた再アップロード | 56 ファイル、56/56 SHA-256 一致（追記後に再取得して確認） |

**注**: 文字列スキャンは PE シンボルテーブル全体の完全検査ではない。バイト列としての
検出結果であり、シンボルテーブルの網羅的検査を意味しない。

証跡の保存先:

| 種類 | 場所 |
|---|---|
| 最終報告（r4b） | `doc/work113/20261208-1300_C09S7段階10/stage10-completion-report-r4b.md` |
| 対応表 | 同 `stage10-r4b-response-matrix.md` |
| 検証証跡（ctest・M1 単独・変異） | 同 `evidence-r4b/`（50 ファイル） |
| 本クローズ記録 | 同 `stage10-closure-record.md` |
| 設計・試験仕様 | `doc/work113/20261204-0008-P0_C-C世代競合是正/C09S7-rollback-generation.md`、`C09S7-test-spec.md` |
| 技術ノート | `doc/notes/technical-notes.md` |
| Dropbox | `/ConvoPeq/work113/20261208-1300_C09S7-stage10-r4b` |

## 8. 追加変更・禁止事項

- **Stage 10 r4c は実施しない。**
- 今回の判定を受けた追加のコード修正、テスト条件の変更、性能契約の変更は**行っていない**。
  本クローズ作業で変更したのは文書のみである。
- 環境が安定した状態での CTest 10/10 再実行は、**将来の任意の追加検証候補**として記録する。
  今回のクローズの前提条件にはしない。
- 次の操作は未実施: `git add`、commit、push、reset、clean、restore、stash、
  既存の未コミット変更の削除・移動・整理、`settings.json` の変更、`ConvoPeq.md` の変更、
  Phase B への着手、M1 の 20 µs 契約・RES-F の wall/cpu 1.25 条件の変更。
- 未コミット変更と未追跡ファイル（`.openchamber/` を含む）はすべて保持している。

## 9. 最終 Git 状態

| 項目 | 値 |
|---|---|
| HEAD | `c4a3397ad9dd15c16a02b57d28612fbcf1562584`（不変） |
| branch | `impl/p0-20261129` |
| staged | 0 件 |
| `git status --short` | 199 行（` M` 62 / `??` 137） |
| `git diff --check` | rc=0 |
| worktree | 正本 + `ConvoPeq-main-icx-20261202`（detached、未変更） |

## 10. クローズ判定

Stage 10 r4b を最終成果として **Stage 10 をクローズする**。
実装上の主要な修正と回帰検証は受け入れる。CTest 10/10 と M1 20 µs の再現性は
**未達として正確に記録**し、閾値変更や追加修正による隠蔽は行わない。
次の工程への移行と Git 操作は、別途 Owner の判断を待つ。

## 11. 補足証拠（2026-12-09 残検証の最終実行）

既存の記録は削除・上書きしていない。以下は追記である。

### 11.1 全体 CTest 1 回（Owner 承認・再試行なし）

| 項目 | 値 |
|---|---|
| 実行コマンド | `ctest -C Release -j 1 --output-on-failure` |
| 実行ディレクトリ | `C:\VSC_Project\integ\ConvoPeq\build` |
| 開始 / 終了 | 2026-12-09 18:54:05 / 19:00:23 |
| 所要 | 378.65 秒 |
| 終了コード | 0 |
| 結果 | **100% tests passed out of 94（94/94 PASS）** |
| ログ | `doc/work113/20261209-1650_段階10残検証/evidence/ctest-final-once/run.log` |
| 結果 JSON | 同 `result.json` |

実行環境: 16 論理 CPU。システム CPU 使用率は実行前 6.2 %（5 標本平均）、実行後 7.1 %。
当方の並走作業はなし（ビルド・テスト・測定を同時に走らせていない）。常駐アプリは停止していない。
失敗したテストは無く、除外集計もしていない。**この 1 回の結果をそのまま記録する。**

主なテストの個別結果: `C09SaveStructural`（#12）、`C09S7RetryPathRegression`（#13）、
`C09S7DiagnosticLog`（#14）、`C09S7PurePolicy`（#15）、`C09S7Structural`（#16）、
`C09S7ProducerContract`（#17）、`ISRSemanticValidationRejects`（#46、M1 を含む）、
`TailLayerPerfTests`（#75）、`C09S7Rollback`（#85、31.04 秒）、`C09S7RollbackAux`（#86）—
いずれも Passed。

### 11.2 実行バイナリの識別

| バイナリ | サイズ | SHA-256 |
|---|---|---|
| `ConvoPeq.exe` | 48,259,584 | `b8511c1ec358bd6faf6e9fa59e708ae784b5eb49bc8f9747b8bbf87d98f2dcad` |
| `AudioEngineHarness.exe` | 42,881,024 | `a5337fae46a14491529cab24d2cdd567d181d5ca3f2f32a84ed880a8ecba4692` |
| `C09S7StructuralTests.exe` | 104,448 | `00f4cd9da0b85ee2573639507656d6e4d16dc575fca54c2f9c2a021d70c362e2` |
| `C09S7ProducerContractTests.exe` | 133,120 | `6635c84c00449f406bf1541b7b1bada335b4997e9c84e222ca9fc6491d383c30` |
| `ISRSemanticValidationTests.exe` | 399,872 | `cafdeceda422bf8752366067cadf6f73b060aa7bc33b8a19f70cc89010b491e0` |
| `C09SaveStructuralTests.exe` | 54,784 | `c7e4051febb5b2a451421fb80c3ee5ac680297c8cff5c8673d0e07a9e17b8664` |
| `TailLayerPerfTests.exe` | 19,820,544 | `5fa593624b09f84b91a1e0acc9c18bd97f3d69e7c172eb2681da4e8a07e7979c` |

完全な値は `evidence/ctest-final-once/binaries.json` に記録した。
**注**: §7 の `0fd55f97…` は r4b クローズ時点のバイナリの記録である。残検証の変異復元後に
同一ソースから再ビルドしたため、今回の CTest は `b8511c1e…` で実行した。ソースは
バイト単位で同一（`ninja: no work to do` を確認）。過去の記録は残す。

### 11.3 参照する残検証の結果

- M29 / M32 / M33 / M37 / M38: すべて **KILLED**、復元 5/5 で SHA-256 一致
  （`doc/work113/20261209-1650_段階10残検証/evidence/result_M*.json`）。
  M32 の KILLED 根拠は Contract 側の RB-56 G1 のみ。Harness 側の RB-52 20 ms は
  対象外のため根拠に含めない。
- M1 静穏再測定: **20/20 PASS、最大 18 µs、median/p95 1 µs**（外れ値除外なし）。
  過去の 29〜30 µs の記録は残す。**再現性認定はしない。20 µs 契約は変更しない。**
- r4c 証跡: 時刻・ソース SHA-256・バイナリ ID・ビルドログを欠くログは**参考資料**。
  正式証跡は r4b 報告・本記録・再注入結果（M29/M32/M33/M37/M38）。
  上書きされた `results.json` も制約付きの参考資料。
- RB-56 J（プロセス終了時の最終回収）: **今回の残検証では追加計測しない。**
  外部プロセスからデストラクタ終了後の内部状態を直接観測できない制約が残る。
- TSan: **今回の段階10では実施しない。** MSVC 環境で利用できないため、Linux 等での
  適用は将来課題。構造論証・変異検証・ストレス検証で確認できた範囲と、動的競合検出を
  実施していない範囲を区別して記録する。

### 11.4 残余リスク

1. 全体 CTest 10 回連続の再現性は未達のまま（今回の 1 回は PASS）。
2. M1 の 20 µs は低負荷環境で 20/20 PASS だが、過去の 29〜30 µs 超過の原因は
   プロセス単位で確定していない。
3. RB-56 J の観測範囲外（プロセス終了時の最終回収）は未観測。
4. 動的競合検出（TSan 相当）は未実施。

### 11.5 実施後の Git 状態

| 項目 | 値 |
|---|---|
| HEAD | `c4a3397ad9dd15c16a02b57d28612fbcf1562584`（不変） |
| branch | `impl/p0-20261129` |
| staged | 0 件 |
| `git status --short` | 201 行（` M` 62 / `??` 139） |
| `git diff --check` | rc=0 |

増分は本記録と残検証報告書の新規未追跡ディレクトリのみ。既存の未コミット変更・
未追跡ファイル（`.openchamber/` を含む）は保持している。
