# Phase 1 レビュー対応（第 8 版）— 決定的な再利用シナリオ試験の追加

- 作業日時: 2026-11-25 13:49
- 仕様基準: v6.6 承認版 + `SPEC-DELTA-v6.7.md`
- ブランチ: `impl/per-entry-20261125`
- 前版: `doc/work113/20261125-1327_レビュー対応7/report.md`

## 1. 今回追加したもの

第 7 版で consumer claim を入れ、ご指摘の 4 点（初回評価者の保護・occupant の保護・`peekHead` の保護・`atomic_ref` の要件）はコード上そろっていた。ただし、ご指摘の**決定的な競合試験**（A を初回評価の確定直後に停止させ、その間に B に dequeue を試させ、同じ物理スロットを再利用させる）が無かった。今回それを追加した。

## 2. 決定的な再利用シナリオ試験（新規）

初回評価を確定した直後に consumer を停止させる継ぎ目（テスト専用）を使い、次の順序を実際に作る。

| 段階 | 期待 | 実測 |
| --- | --- | --- |
| A が初回評価を確定して停止する | 停止する | 停止した |
| その間に B が `reclaim()` を呼ぶ | 0（dequeue しない） | 0 |
| その間のキュー件数 | 1 のまま（解放されない） | 1 |
| その間の deleter | 0 回 | 0 回 |
| その間の `peekHead()` | false（payload を読まない） | false |
| A を再開する | 1 件回収 | 1 件回収 |
| deleter | 1 回 | 1 回 |
| slot 0 の付随値（E1） | 確定済み・epoch 111 | 確定済み・111 |
| 容量 1 周ぶんを流して同じ slot 0 に E2 を載せる | 再利用できる | 再利用した |
| E2 の付随値 | 確定済み・epoch 222・`stamp` の seq が E2 の seq | 一致 |
| 初回評価の確定回数 | occupant ごとに 1 回（E2 で +1） | +1 |

つまり、ご指摘の手順 4〜7（B の dequeue、producer の再利用、D の記録、A の遅れた書き込み）は**手順 4 の時点で成立しない**。A が claim を保持している間、B は dequeue できず、スロットも解放されない。A の書き込みは claim の内側で終わるため、E2 の付随値（epoch 222）が残る。

### 2.1 継ぎ目の扱い

継ぎ目は `CONVOPEQ_PER_ENTRY_TEST_SEAMS` を定義したテストターゲット（`RetirePerEntryPublishEpochTests`）にだけ存在する。製品ビルドでは `invokeCapturePauseHook()` が空の inline 関数になり、フックの変数自体も存在しない。既存の `RetirePerEntryRecorderTests` と同じ方式である。

### 2.2 変異試験

`reclaim()` から claim の取得・解放を削除すると、この試験を含む **8 件**が FAIL する。

```
[FAIL] no other consumer dequeues while the claim is held
[FAIL] the head stays in the queue while the claim is held
[FAIL] the deleter does not run while the claim is held
[FAIL] the head is reclaimed after the claim is released
[FAIL] a second consumer cannot dequeue while the first evaluator is stopped
[FAIL] the slot is not released while the first evaluator is stopped
[FAIL] the deleter does not run while the first evaluator is stopped
[FAIL] the stopped consumer reclaims after it resumes
```

claim を戻すと 0 件に戻る。変異版のファイルは元に戻し、SHA-256 の一致を確認した。

## 3. ご指摘 4 点への回答

| ご指摘 | 回答 |
| --- | --- |
| 1. 初回評価者の保護 | claim は評価の先頭で取り、付随値の公開と `stamp` の release の後にだけ dequeue へ進む。保持中は他の `reclaim()` が先頭で 0 を返す（2.2 の 1〜4 行目で検証） |
| 2. occupant の保護 | claim は seq の解放（`scanPos + kQueueSize` の publish）まで保持する。producer の再利用条件は `seq == pos` なので、payload の読み取り中に再利用は起きない。2 の試験で slot 0 を再利用し、新しい occupant の付随値が残ることを確認した |
| 3. `peekHead` の保護 | `peekHead()` も同じ claim を取る。取れないときは false を返し、payload を読まない（2 の試験で検証） |
| 4. `atomic_ref` の要件 | `is_always_lock_free=1`、`required_alignment=8`、`alignof=8`、`sizeof=56`、`offsetof(firstScanTsNs)=48`。`48 % 8 == 0`、`56 % 8 == 0` を `static_assert` で固定 |

## 4. 検証

| 検証 | 結果 |
| --- | --- |
| 決定的再利用シナリオ（2 の表） | 全項目 PASS |
| claim を外す変異版 | 8 件 FAIL（戻すと 0 件） |
| 8 consumer × 300 head の確定回数 | 300（維持） |
| 20,000 件 × 3 consumer の再利用試験 | freed 20,000・`firstScanCaptureWins` 20,000（維持） |
| テスト 10 回連続実行 | 失敗 0 |
| `ctest -C Release` | 72/72 PASS（196.0 秒） |
| `sizeof`（Release / 診断 ON） | 246,080 / 278,848（ベースと一致） |
| 計測無効 / 有効の `operator new`（prepare / 256 サイクル） | 0 / 0、1 / 0 |

### 4.1 12 秒実行 × 3

| 指標 | 1 回目 | 2 回目 | 3 回目 |
| --- | --- | --- | --- |
| 経過時間 | 14.63 s | 14.61 s | 14.63 s |
| EQ `path=queue` 件数 | 60 | 60 | 60 |
| EQ queue 50 ms 超 / 100 ms 超 | 40 / 40 | 40 / 40 | 40 / 40 |
| EQ queue 最大 | 787.9 ms | 785.9 ms | 788.2 ms |
| EQ `ebrWait` 最大 | 607.6 ms | 589.9 ms | 597.2 ms |
| EngineISR 50 ms 超 / 最大 | 0 / 41.3 ms | 0 / 33.8 ms | 0 / 43.9 ms |
| lag 件数 / p50 / 最大 | 6 / 36.7 ms / 51.7 ms | 6 / 38.1 ms / 58.9 ms | 6 / 40.3 ms / 55.8 ms |
| sample 書き込み / 破棄 | 81,768 / 0 | 71,878 / 0 | 91,828 / 0 |

計測無効時は 13.93 秒。

## 5. 残る課題

1. **公開待ちの分離**: `ebrPublishWait` は 0 のまま。公開駆動シナリオ（Phase 2 の B）で評価する。
2. **tick の走査詳細**: `tryReclaim` が結果を返さないため未取得。`tickSplitAvailable=false` を維持。
3. **`scanThread`** の Coordinator / ReleaseResources / Destructor: `Unknown`。
4. **publish の `source` / `headIdAtPublish`**: Unknown / 不明。
5. **TSan**: MSVC で未実施。claim の排他は決定的試験と変異試験で示したが、TSan の代替にはしない。
6. **診断 ON のフルビルド**: 単体 TU のコンパイルのみ。
7. **claim の公平性**: 取れなかった呼出しは 0 を返すだけなので、特定の consumer が連続で負ける可能性は残る（進行は次の呼出しで保証される）。

## 6. 仕様の扱い

v6.6 の 4 ファイルは変更していない。試験の継ぎ目はテストターゲットだけの定義であり、製品の仕様には影響しない。`SPEC-DELTA-v6.7.md` §6 に、決定的シナリオで確認した内容を追記した。
