# C09S-7 段階10 r4b — Owner 指示「P0 最終是正」の対応表

- 作業日時: 2026-12-09
- 正本ツリー: `C:\VSC_Project\integ\ConvoPeq`
- branch: `impl/p0-20261129` / HEAD: `c4a3397ad9dd15c16a02b57d28612fbcf1562584`（不変）
- 位置づけ: **P0 是正の着手承認に対する報告である。Stage 10 の最終承認・commit・push・
  Phase B の承認ではない。** r1〜r4 の報告・対応表は上書きしていない。
- 判定: r4b は条件付きで受け入れ、Stage 10 をクローズ（`stage10-closure-record.md`）
- 詳細: `stage10-completion-report-r4b.md`

## 1. Owner 指示と結果

| # | 指示 | 結果 |
|---|---|---|
| 1 | b3 を `sessionRunToken_` に対する RMW にする | 実施（`linearizeSnapshotPublish()` = `fetchOrAtomic(..., 0, acq_rel)`） |
| 2 | 返る変更前 token で①完全一致②bit0 を判定 | 実施（判定式は従来と同じ。読み取りだけ RMW 化） |
| 3 | `sessionMutex` を取らない | 維持（RMW は atomic 1 語のみ） |
| 4 | `learnerSnapshotMutex_` の保持範囲を維持 | 維持（lock 内・write 直前の位置は不変） |
| 5 | RT に新規 mutex / 待機を入れない | 維持（公開経路専用。RT は呼ばない） |
| 6 | 読み取り専用 `sessionRunToken()` を残す | 維持（b2 とテストが使用） |
| 7 | 構造テスト: b3 が RMW であることを検査 | 実施（RB-31 / RB-50。M49 が KILLED） |
| 8 | 変異: b3 を RMW から load に戻す → 必ず KILLED | **KILLED**（4 検査） |
| 9 | R2-11 を削除・弱体化しない | 維持（PASS・531 checks の一部） |
| 10 | M46 と RMW→load 変異を別の検査対象とする | 別 ID（M46 = b3 削除 / M49 = RMW→load） |
| 11 | 停止経路を特定経路に依存させない | 3 経路を確認。`releaseResourcesForReconfigure()` は pipeline を止めない。`~NoiseShaperLearner` の境界漏れを修正 |

## 2. 判定 4 条件（Owner 指定）

| # | 条件 | 実装 |
|---|---|---|
| 1 | b3 の RMW が停止 RMW より前 → 公開は停止前に線形化 | 返る token の bit0 = 0。`sessionRunToken` の完全一致が成立すれば公開 |
| 2 | 停止 RMW が先 → bit0 が立っており空 | `isRunStopBoundary(finalRunToken)` で空へ |
| 3 | token 不一致でも空 | `snapshot.sessionRunToken != finalRunToken` で空へ |
| 4 | 停止中は valid にしない | `sessionId == 0` のまま（`LearnedStateSnapshot{}`） |

## 3. 変更ファイル

| # | ファイル | 変更 |
|---|---|---|
| 1 | `src/NoiseShaperLearner.h` | `linearizeSnapshotPublish()` 宣言 |
| 2 | `src/NoiseShaperLearner.cpp` | 同定義（`fetchOrAtomic(..., 0)`）、`~NoiseShaperLearner` に停止境界 RMW |
| 3 | `src/audioengine/AudioEngine.CtorDtor.cpp` | b3 を load → RMW へ |
| 4 | `src/tests/C09S7StructuralTests.cpp` | RB-31 の RMW 検査・停止境界 2 経路の検査 |
| 5 | `src/tests/C09S7ProducerContractTests.cpp` | RB-50 の RMW 検査 |
| 6 | `C09S7-rollback-generation.md` | §19.16.3.1、§19.16.5（停止経路）、M49/M50 |
| 7 | `C09S7-test-spec.md` | §27.19.4 に M49/M50 |
| 8 | `doc/notes/technical-notes.md` | 2 節（atomic load の誤り、停止境界の網羅） |

`CMakeLists.txt`・`settings.json`・`ConvoPeq.md` は変更していない。

## 4. 変異の判定（r4b のツリーで再実行したもの）

| ID | 変異 | 判定 |
|---|---|---|
| M43 | `stopLearning()` の境界 set 削除 | KILLED（6 検査） |
| M44 | b3 の bit0 判定削除 | SURVIVED（等価変異） |
| M45 | `beginSessionRun()` の停止境界解除削除 | KILLED（6 検査） |
| M46 | b3 自体の削除 | KILLED（4 検査） |
| M47 | 旧パターンの bit0 削除 | SURVIVED（等価変異） |
| M49 | **b3 を RMW→load** | **KILLED**（4 検査） |
| M50 | RMW 維持・bit0 削除 | SURVIVED（等価変異） |
| M51 | b2 の bit0 判定削除 | SURVIVED（等価変異。b3 の同一値判定が含意） |
| M52 | **b2 と b3 の bit0 判定を同時に削除** | **KILLED**（R2-8e 3 検査）。M44/M51 の生存＝重複の証明 |

## 5. ctest 10/10 の状態

**未達。** 5 セット・計 23 回を実行し、18 PASS / 5 FAIL。内訳は
`TailLayerPerfTests` 3 件（外乱）と `ISRSemanticValidationRejects` 内の M1 2 件
（max 29〜30 µs、median 1 µs）。M1 は**単独実行でも 9 回中 2 回 FAIL** し、
環境のプリエンプションで再現する。閾値・標本数・判定条件は変更していない。
詳細と証拠は `stage10-completion-report-r4b.md` §8。

## 6. 禁止操作

commit / push / reset / clean / restore / stash、既存未コミット変更の削除・整理・移動、
Phase B、`settings.json` の変更、`ConvoPeq.md` の変更、M1 の性能契約変更、
5,000ms 関連の契約変更は**いずれも未実施**。
