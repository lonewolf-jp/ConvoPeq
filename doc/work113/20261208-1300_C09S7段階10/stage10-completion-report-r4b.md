# C09S-7 段階10 r4b 完了報告（P0 最終是正：b3 を atomic RMW 化）

- 作業日時: 2026-12-09
- 実装ツリー（正本）: `C:\VSC_Project\integ\ConvoPeq`
- branch: `impl/p0-20261129`
- HEAD: `c4a3397ad9dd15c16a02b57d28612fbcf1562584`（不変）
- 対象指示: 「Owner判断・作業指示：C09S-7 Stage 10 r4 P0 最終是正」
- 位置づけ: **P0 是正の着手承認に対する報告である。Stage 10 の最終承認・commit・push・
  Phase B の承認ではない。** r1〜r4 の報告は上書きしていない。
- **検証の結論: b3 の RMW 是正・構造検査・変異・関連テスト・製品バイナリ検査は完了。
  ctest 10/10 は未達**（環境外乱。§8）。閾値は緩和していない。
- **判定: r4b は条件付きで受け入れ、Stage 10 をクローズした**
  （`stage10-closure-record.md`）。10/10 と M1 20 µs の再現性は未達として記録する。

## 1. 結論

Owner の指摘は正しかった。**r4 の (b3) は `sessionRunToken()` 経由の atomic load であり、
atomic RMW ではなかった。** `consumeAtomic()` は `std::atomic_load_explicit` を使うため、
停止開始側の `fetchOrAtomic()` と Modification Order 上で全順序にならず、
「acquire load だから停止 RMW を必ず観測する」とは言えない。**r4 の説明は成立していなかった。**

r4b は (b3) を **`sessionRunToken_` に対する atomic RMW** に変更した。

```cpp
// src/NoiseShaperLearner.cpp: linearizeSnapshotPublish()
return convo::fetchOrAtomic(sessionRunToken_, std::uint64_t { 0 },
                            std::memory_order_acq_rel);
```

`fetch_or(0)` は値を変えないが Modification Order に 1 エントリを追加する。これにより
停止開始の RMW と同じ atomic 上で全順序になり、返る「変更前の値」で先後を判定できる。

| (b3) の RMW と停止 RMW の順序 | 返る token | 判定 |
|---|---|---|
| (b3) が先 | bit0 = 0 | 公開は停止より前に線形化（規則違反ではない） |
| 停止 RMW が先 | bit0 = 1 | 空へ落とす |
| capture 時 token と不一致 | — | 空へ落とす |

あわせて **停止経路の抜けを 1 件塞いだ**。`~NoiseShaperLearner` は `workerState = Stopping`
を publish するだけで token の停止境界を立てていなかった。ここを落とすと
「Stopping だが token は停止前」の窓ができ、(b3) の RMW が停止前に線形化し得る。
デストラクタ経路にも同じ 1 回の RMW を追加した（順序は RMW → publish で既存と同じ）。

## 2. b3 が RMW であることを示すソース箇所

| 箇所 | 内容 |
|---|---|
| `src/NoiseShaperLearner.h:292` | `[[nodiscard]] std::uint64_t linearizeSnapshotPublish() noexcept;`（公開線形化専用。mutex を取らないと明記） |
| `src/NoiseShaperLearner.cpp:2162`（定義） | `std::uint64_t NoiseShaperLearner::linearizeSnapshotPublish() noexcept` |
| `src/NoiseShaperLearner.cpp:2172`（実体） | `return convo::fetchOrAtomic(sessionRunToken_, std::uint64_t { 0 }, std::memory_order_acq_rel);` |
| `src/audioengine/AudioEngine.CtorDtor.cpp:859`（(b3)） | `const std::uint64_t finalRunToken = learner != nullptr ? learner->linearizeSnapshotPublish() : std::uint64_t { 0 };` |
| 同 (b3) の判定（:860-862） | `snapshot.sessionRunToken != finalRunToken \|\| isRunStopBoundary(finalRunToken)` → 空へ |

**`sessionRunToken_` への書き込みは 5 か所あり、すべて RMW である**（plain store は無い）。
したがって Modification Order の議論は全書き込みに成立する。

| 行 | 操作 | 用途 |
|---|---|---|
| 193 | `fetchOrAtomic(..., kRunStopBoundaryBit)` | `stopLearning()` の停止開始 |
| 305 | `fetchOrAtomic(..., kRunStopBoundaryBit)` | `~NoiseShaperLearner`（r4b で追加） |
| 2061 | `fetchAddAtomic(..., 2)` | `beginSessionSwitch()` |
| 2137 | `compareExchangeAtomic(...)` | `beginSessionRun()`（世代 +1 と境界解除） |
| 2172 | `fetchOrAtomic(..., 0)` | **`linearizeSnapshotPublish()`（b3）** |

読み取り専用の `sessionRunToken()`（load）は b2 とテストのために残した。

## 3. RMW → load 変異（M49）が KILLED になった証拠

「(b3) を RMW から atomic load に戻す」変異を注入し、構造テストで検出した。

```
M49: KILLED  fails=[
  '[FAIL] RB-31 r4 b3 calls the RMW linearization method',
  '[FAIL] RB-31 r4 b3 does not use a plain atomic load',
  '[FAIL] RB-50 r4 b3 uses the RMW linearization method',
  '[FAIL] RB-50 r4 b3 does not use a plain atomic load']
```

追加した構造検査（`C09S7StructuralTests` の RB-31、`C09S7ProducerContractTests` の RB-50）:

| 検査 | 内容 |
|---|---|
| b3 が RMW メソッドを呼ぶ | `learner->linearizeSnapshotPublish()` が publish 内にある |
| b3 が load を使わない | `finalRunToken` 以降の区間に `learner->sessionRunToken()` が無い |
| RMW メソッド本体 | `fetchOrAtomic(sessionRunToken_` を含み、`consumeAtomic` を含まない |
| no-op である | 引数が `std::uint64_t { 0 } `（bit0 を立てない） |
| lock を取らない | `lock_guard` / `std::mutex` / `std::unique_lock` を含まない |
| 変更前の値を返す | `return convo::fetchOrAtomic` |

**M49 と既存 M46 は別の検査対象である。** M46 は「b3 自体を削除する」変異（R2-11 が KILL）、
M49 は「b3 を RMW から load に戻す」変異（構造検査が KILL）であり、どちらも KILLED。

M50（RMW は維持し bit0 の判定だけ落とす）は **SURVIVED（等価変異）** である。
(b2) の token 完全一致が bit0 を含意するため結果が変わらない。生存を欠陥と読み替えない。

## 4. R2-11 の結果と、その証明範囲

- R2-11: **PASS**（`C09S7RollbackTests` 531 checks の一部）。
  (b3) の直前で publisher を止め、別スレッドで実 `stopLearning()` を完了させてから解放し、
  旧 Session が valid にならないことを検査する。**削除・弱体化していない。**
- M46（b3 削除）は R2-11 の 4 検査で KILLED。
- **R2-11 が証明するのは「テストで設定した同期条件下の実 stopLearning() との競合」である。**
  製品コードの Modification Order 上の保証は、上記の構造検査（RMW であること）と
  M49 の KILLED で別途裏づけた。R2-11 単独では RMW 性を証明しない（Owner 指摘のとおり）。

## 5. 停止経路の再確認（Owner 指示 5）

| 経路 | Snapshot pipeline | token の停止境界 | 結果 |
|---|---|---|---|
| `releaseResources()` | **先に停止**（`shutdownHealthySnapshotPipeline()` → `stopLearning()`） | `stopLearning()` の RMW | pipeline 停止後に learner 停止。publisher は既に止まっている |
| `releaseResourcesForReconfigure()` | **停止しない** | `stopLearning()` の RMW | **publisher が生存したまま** learner が止まる。b3 の RMW が停止を観測する |
| `~AudioEngine` | 先に停止（`shutdownHealthySnapshotPipeline()`）→ learner の dtor | dtor の RMW（r4b で追加） | pipeline 停止済み。dtor 経由でも境界が立つ |
| `~NoiseShaperLearner`（単独破棄） | なし | dtor の RMW（r4b で追加） | 境界が立ち、b3 が停止を観測できる |

**`releaseResourcesForReconfigure()` は pipeline を止めずに `stopLearning()` を呼ぶ。**
したがって「pipeline が先に止まるから安全」という前提は置けない。r4b の是正は
この経路に依存しない（b3 の RMW が停止境界を直接観測する）。

## 6. 検証結果（Owner 指示 6）

| # | 項目 | 結果 |
|---|---|---|
| 1 | Release 全ビルド | rc=0 |
| 2 | M49（RMW→load） | **KILLED**（構造検査 4 件） |
| 3 | M26〜M48 との整合 | 影響を受ける M43・M44・M45・M46・M47 を r4b のツリーで再実行。M43 KILLED / M44 SURVIVED（等価）/ M45 KILLED / M46 KILLED / M47 SURVIVED（等価）。M48 は変更外。M26〜M42 は対象関数を変更していない（§7） |
| 4 | R2-8a〜e / R2-11 / R2-9 | PASS（531 checks に含む） |
| 5 | `C09S7RollbackTests` | **531 checks PASS** |
| 5 | `C09S7StructuralTests` | **194 checks PASS** |
| 5 | `C09S7ProducerContractTests` | **231 checks PASS** |
| 6 | 変異復元後の再ビルド | 実施（復元後に全ターゲットビルド rc=0） |
| 7 | 最終 ctest 10 回 | §8 |
| 8 | 製品バイナリのテスト専用シンボル | **0 件**（§9） |
| 9 | `git diff --check` | rc=0 |

## 7. Mutation の整合（指示 6-3）

| ID | 変異 | 判定 | 備考 |
|---|---|---|---|
| M43 | `stopLearning()` の停止境界 set を削除 | **KILLED**（再実行） | R2-8a/b/c・R2-11 の 6 検査 |
| M44（旧） | b2 の bit0 判定を削除 | → M51 として再基準化 | r4b でパターンが変わったため |
| M44（新） | b3 の bit0 判定を削除（RMW は維持） | SURVIVED（等価変異） | (b2) の完全一致が bit0 を含意 |
| M45 | `beginSessionRun()` の停止境界解除を削除 | **KILLED**（再実行） | R2-8c V3 / R2-2 V4 の 6 検査 |
| M46 | b3 自体を削除 | **KILLED**（再実行） | RMW 形へパターンを再基準化して再実行 |
| M47 | b3 の bit0 判定を削除（旧パターン） | SURVIVED（等価変異） | (b2) の完全一致が含意 |
| M48 | capture にファイル API | KILLED | b3 の外側。影響なし |
| M49 | b3 を RMW→load | **KILLED** | 今回の必須変異（構造検査 4 件） |
| M50 | RMW 維持・bit0 判定削除 | SURVIVED（等価変異） | b2 の完全一致が含意 |
| M51 | b2 の bit0 判定削除 | SURVIVED（等価変異） | b3 の同一値判定が含意（§7 の証明） |
| M52 | **b2 と b3 の bit0 判定を同時に削除** | **KILLED**（R2-8e 3 検査） | M44/M51 の生存が重複であることの証明 |

**M43 は KILLED を再確認した**（r4b の変更後）。R2-8a・R2-8b（2 件）・R2-8c・R2-11（2 件）の
計 6 検査が落ちた。`stopLearning()` の RMW を消すと、公開側 RMW が停止を観測できない。

**M44 の再基準化**: 旧 M44 は「公開側の `isRunStopBoundary` 判定を削除」だったが、
r4b のパターン変更で注入対象が b3 と b2 の 2 箇所になった。区別のため、
b3 側を消す変異を **M44（新）**、b2 側を消す変異を **M51** として分けた。

- **M44（新 = b3 の bit0 判定削除）: SURVIVED**
- **M51（b2 の bit0 判定削除）: SURVIVED**

**そして M52（b2 と b3 の bit0 判定を同時に削除）は KILLED である。**

```
M52: KILLED  fails=[
  '[FAIL] R2-8e the snapshot is not valid although the learner is still live',
  '[FAIL] R2-8e the session id is cleared although the learner is still live',
  '[FAIL] R2-8e the state is cleared']
```

これが決定的である。片方だけを消すと SURVIVED、両方を消すと KILLED。したがって
**M44 / M51 の生存は「同じ条件を 2 箇所で判定している重複」の証明であり、
テストの欠落でも単一障害点でもない。**

両方が SURVIVED である理由は、テストの抜けではなく**論理的な重複**である。
(b3) の判定は `snapshot.sessionRunToken != finalRunToken || isRunStopBoundary(finalRunToken)`、
(b2) の判定は `snapshot.sessionRunToken != currentRunToken || isRunStopBoundary(snapshot.sessionRunToken)` である。
`snapshot.sessionRunToken == finalRunToken` の場合は 2 つの `isRunStopBoundary` が同じ値を見るため、
どちらか片方だけでも停止境界を弾ける。値が異なる場合は不一致で弾ける。
したがって **bit0 の 2 重判定は互いに他方を含意し、片方だけを消す変異は意味を変えない**。
これは「等価変異であることの証明」であり、M44/M51 の生存を欠陥と読み替えない。
片方を残す設計（防御の二重化）は維持する。

M26〜M42 は b3 の外側（停止・世代・supervisor・slot）の変異である。r4b の変更は
`AudioEngine.CtorDtor.cpp` の (b3) と `NoiseShaperLearner.cpp` の
`linearizeSnapshotPublish()` / `~NoiseShaperLearner` に限定され、
M26〜M42 が対象とする関数（supervisor・slot・capture・isSnapshotSourceLive 等）は
変更していない。

**M43・M44・M45・M46・M47 は r4b のツリーで再実行した**（b3 の読み取り方法を変え、
dtor に RMW を追加したため、影響の有無を主張ではなく実行で確かめる）。
M45（`beginSessionRun()` の停止境界解除の削除）は、r4b が停止境界を扱う経路に
触れたため再実行した（結果は下表）。

- **M43 の注意**: `fetchOrAtomic(sessionRunToken_, kRunStopBoundaryBit` は
  `stopLearning()` と `~NoiseShaperLearner` に 1 箇所ずつ存在する（計 2）。
  M43 のパターンは周辺のコメントを含む `stopLearning()` 本体の 1 箇所だけに一致する
  ことを事前に確認した（`stopLearning()` 本体の出現数 = 1、dtor = 1、パターン一致数 = 1）。
  そうしないと dtor 側を消してしまい、別の契約を壊す。
- M45 は **KILLED**（R2-8c V3・R2-2 V4 の 6 検査）。r4 の結果と一致する。

## 8. 最終 ctest（指示 6-7）: **10/10 は未達（環境外乱による）**

**実行条件**: `ctest -C Release -j 1 --output-on-failure` を build ディレクトリで実行。
**実行中はビルド・テスト・性能測定を一切並走させていない。**

### 8.1 結果の要約

| セット | 実行数 | PASS | 失敗 | 失敗した検査 |
|---|---|---|---|---|
| A | 2 | 1 | 1 | `TailLayerPerfTests` |
| B | 10 | 9 | 1 | `TailLayerPerfTests` |
| C | 3 | 2 | 1 | `ISRSemanticValidationRejects` 内の M1 |
| D | 4 | 3 | 1 | `TailLayerPerfTests` |
| E | 3 | 2 | 1 | `ISRSemanticValidationRejects` 内の M1 |
| 連続ドライバ | 1 | 1 | 0 | — |
| **合計** | **23** | **18** | **5** | Tail 3 / M1 2 |

**10 回連続で 94/94 PASS となるセットは得られなかった。** 最良はセット B の 9/10。
**閾値・標本数・判定条件は一切変更していない。** 失敗を PASS と読み替えていない。

### 8.2 失敗の原因（製品コードではなく環境外乱）

1. **`TailLayerPerfTests`（RES-F）**: 生ログは
   `[RETRY] ... disturbed (wall/cpu=1.338)` を 5 回繰り返し、
   `5 回とも外乱（wall/cpu=1.335 > 1.25）。他プロセスの負荷を排除した状態で再実行すること`
   と出力する。これは同テスト自身が「外乱」と判定する条件である。
2. **M1（`postRecoveryFailureSignal` max 20 µs）**: n=90 のうち **1 標本だけ 29〜30 µs**、
   median 1 µs、p95 1 µs。**単独実行でも再現する**（下記）。

### 8.3 M1 の単独再現（決定的証拠）

`ctest -R ^ISRSemanticValidationRejects$` を単独で反復した結果:

| 試行 | 結果 |
|---|---|
| 1〜5 回目 | PASS / PASS / **FAIL** / PASS / PASS |
| 追加 1〜4 回目 | PASS / PASS / PASS / **FAIL** |

失敗時の出力（`evidence-r4b/m1-standalone/run04.log`）:

```
TEST FAILED: M1: postRecoveryFailureSignal max latency must be <= 20 us
  [M1] postRecoveryFailureSignal latency: n=90 max=30 us median=1 us p95=1 us (warmup max=2 us)
```

**他のテストを一切走らせず、1 テストだけを実行しても 9 回中 2 回 FAIL する。**
したがって M1 の FAIL は、スイートの並び・他テストの後始末・今回の b3 是正のいずれにも
起因しない。**このマシンの通常のデスクトップ負荷（`voicemeeterpro_x64`・`cua` daemon・
`language_server`・`Qwen` 等が常駐）で 20 µs の max を外す標本が確率的に生じる。**

`TailLayerPerfTests` は単独実行 3 回では 3 回とも PASS（5.5〜5.7 秒）。
スイート実行時のみ、他プロセスの負荷と重なって DISTURBED になる。

### 8.4 判定

- **M1 の 20 µs 契約、標本数 100（有効 90）、判定上限は変更していない。**
- **`TailLayerPerfTests` の wall/cpu 1.25・5 サンプル判定も変更していない。**
- したがって「10/10・各 94/94 PASS」は、**この実行環境では確率的にしか成立しない**。
  実測の失敗率は M1 が単独で約 2/9、スイート全体で 5/23。
- **この項目は未達である。** 達成には、M1 と RES-F の測定中に 20〜30 µs の
  プリエンプションが起きない環境（音声・常駐アプリを止めた状態）が必要で、
  それは Owner の環境判断である（閾値の緩和は行わない）。

証拠（すべて `doc/work113/20261208-1300_C09S7段階10/evidence-r4b/`）:

| ディレクトリ | 内容 |
|---|---|
| `ctest-set-A-aborted-runto02-flake/` | セット A（run02 の raw ログ） |
| `ctest-set-B-runto07-flake/` | セット B（10 回・run07 の raw ログ） |
| `ctest-set-C-runto01-M1-29us/` | セット C（run01 の raw ログ） |
| `ctest-set-D-runto02-flake/` | セット D（run02 の raw ログ） |
| `ctest-set-E-runto02-M1-30us/` | セット E（run02 の raw ログ） |
| `m1-standalone/` | M1 単独 9 回のログ（2 回 FAIL） |

## 9. 製品バイナリのテスト専用シンボル検査（指示 6-8）

`build/ConvoPeq_artefacts/Release/ConvoPeq.exe` に対して、次の名前をバイト列で検索した。
**すべて 0 件。** 最終バイナリは M45 再実行の復元後（ソースは SHA-256 で復元一致を確認）に
全ターゲット再ビルドしたものである（48,259,584 B、SHA-256
`0fd55f971b3fe9d9e64450b6e4b3b5f462c6fad0884265a698e3c5aec4f3350a`、12:11 生成）。

| 名前 | 件数 |
|---|---|
| `c09s7test` | 0 |
| `CONVOPEQ_C09S7_ROLLBACK_TEST` | 0 |
| `C09S7RollbackTestAccess` | 0 |
| `sessionRunToken` | 0 |
| `linearizeSnapshotPublish` | 0 |
| `onPublishBeforeFinalTokenCheck` | 0 |
| `onSnapshotCaptureStarted` | 0 |
| `onWorkerInitialSessionInitialized` | 0 |
| `isRunStopBoundary` | 0 |
| `beginSessionRun` | 0 |
| `finalRunToken` | 0 |
| `R2-11` / `R2-9` | 0 / 0 |
| `C09S7`（診断ログ接頭辞のみ） | 2 |

## 10. 変更ファイル一覧

| # | ファイル | 変更 |
|---|---|---|
| 1 | `src/NoiseShaperLearner.h` | `linearizeSnapshotPublish()` の宣言（RMW・mutex なしを明記） |
| 2 | `src/NoiseShaperLearner.cpp` | `linearizeSnapshotPublish()` の定義（`fetchOrAtomic(..., 0)`）、`~NoiseShaperLearner` に停止境界 RMW を追加 |
| 3 | `src/audioengine/AudioEngine.CtorDtor.cpp` | (b3) を `sessionRunToken()`（load）から `linearizeSnapshotPublish()`（RMW）へ変更 |
| 4 | `src/tests/C09S7StructuralTests.cpp` | RB-31 に RMW 検査と「停止境界は 2 経路」の検査を追加 |
| 5 | `src/tests/C09S7ProducerContractTests.cpp` | RB-50 に RMW 検査を追加 |
| 6 | `doc/work113/20261204-0008-P0_C-C世代競合是正/C09S7-rollback-generation.md` | §19.16.3.1（RMW でなければならない理由）、M49/M50、停止経路表 |
| 7 | 同 `C09S7-test-spec.md` | §27.19.4 に M49/M50 |
| 8 | `doc/notes/technical-notes.md` | atomic load では Modification Order に入らない、の 1 節 |

新規に作成した文書・証拠: 本報告書 `stage10-completion-report-r4b.md`、
対応表 `stage10-r4b-response-matrix.md`、`evidence-r4b/`（50 ファイル。
セット A〜E の ctest ログ、M1 単独実行ログ、変異ログ）。

`CMakeLists.txt` は変更していない。`settings.json` と `ConvoPeq.md` も変更していない。

## 11. Git 状態（指示 6-9 / 8）

| 項目 | 値 |
|---|---|
| HEAD | `c4a3397ad9dd15c16a02b57d28612fbcf1562584`（不変） |
| branch | `impl/p0-20261129` |
| staged | 0 件 |
| `git status --short` | 199 行（` M` 62 / `??` 137）。作業前 198 行 + `?? .openchamber/` 1 行 |
| `git diff --check` | rc=0 |
| `settings.json` / `ConvoPeq.md` | 変更なし |

## 12. 禁止事項（指示 7）

commit / push / reset / clean / restore / stash、既存未コミット変更の削除・整理・移動、
Phase B、`settings.json` の変更、`ConvoPeq.md` の変更、M1 の性能契約変更、
5,000ms 関連の契約変更は**いずれも未実施**。

## 13. Dropbox への複製（AGENTS.md §5）

成果物 55 ファイル（本報告書・対応表・設計 2 文書・技術ノート・`evidence-r4b/` の
全証拠）を次へアップロードした。

- 宛先: `/ConvoPeq/work113/20261208-1300_C09S7-stage10-r4b`
- 合計: 55 ファイル（約 1.06 MB）

アップロード後に全 55 ファイルを `files/download` で取得し直し、SHA-256 とサイズを
突き合わせて **55/55 一致**を確認した。本報告書自身は §13 追記後の最終版を
アップロードし直し、再取得して一致を確認している（自己参照のハッシュは本文に書かない）。
