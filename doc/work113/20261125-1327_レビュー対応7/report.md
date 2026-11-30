# Phase 1 レビュー対応（第 7 版）— consumer の所有権と payload の保護

- 作業日時: 2026-11-25 13:27
- 仕様基準: v6.6 承認版 + `SPEC-DELTA-v6.7.md`
- ブランチ: `impl/per-entry-20261125`
- 前版: `doc/work113/20261125-1248_レビュー対応6/report.md`

## 1. 認めた問題

R7 で残した 3 点を、いずれもそのまま認める。

1. **付随値の occupant 間整合**: 初回評価の CAS に勝った consumer が付随値を書く前に停止し、別の consumer が dequeue してスロットが再利用されると、古い書き込みが新 occupant の付随値と stamp を上書きし得る。
2. **payload の読み取りとスロット解放**: `reclaim()` は payload を読む前に dequeue の排他を取っていない。seq の前後比較は値の整合性確認であって、スロット再利用との競合を排除しない。
3. **`atomic_ref` の実装要件**: アライメントと lock-free をコンパイル時に保証していない。

## 2. 採用した保護: consumer claim

1 と 2 は同じ原因（consumer が評価から seq 解放までを排他していない）なので、同じ仕組みで解いた。

**規則**: `reclaim()` は先頭で claim を 1 回だけ取り、評価・dequeue・seq の解放・deleter の実行までをその claim の内側で行う。claim を取れなかった呼出しは**何もせず 0 を返す**（待たない・スピンしない・ロックしない）。解放は RAII（`ConsumerClaimGuard`）で行う。

```cpp
if (! tryClaimConsumer (consumerClaim_))   // exchange(true, acquire)
    return 0;
ConsumerClaimGuard claim (consumerClaim_); // 戻りで store(false, release)
```

これで次の 2 点が同時に成立する。

| 保護したいこと | 成立する理由 |
| --- | --- |
| 初回評価者が付随値を公開し終えるまで、他 consumer が dequeue・解放できない | claim 保持中は他の `reclaim()` が先頭で 0 を返す |
| seq を確認した consumer が payload を読み終えるまで、producer がスロットを再利用できない | producer の再利用条件は `seq == pos`。consumer は dequeue 成功時に `seq + kQueueSize` を publish するまで claim を保持する |

指摘の実行順序は、2 で止まる。A が claim を持っている間、B の `reclaim()` は 0 を返すので dequeue できず、スロットも解放されない。したがって 4〜7（B の dequeue、producer の再利用、D の記録、A の遅れた書き込み）は起こらない。

R7 で入れた仕組みはそのまま残している。初回評価の確定は `firstScanTsNs` の CAS（0 → 時刻）1 点で、stamp は `(seq << 1) | 1` の 1 種類だけ、付随値は stamp が seq と一致するときだけ読む。claim はその上位に「同時に 1 人」を与える。

**`peekHead()`** も payload を読むため、同じ claim を取る。取れなければ **false（観測できなかった）** を返し、推定値は出さない。診断の呼出し側は false を「取得できず」として扱う。

**`drainAllUnsafe()`** は shutdown 専用で、producer join 済み・consumer 1 本という既存の前提を変えていない（claim は取らない）。

### 2.1 影響

- 製品の通常経路は consumer が 1 本なので、claim は常に取れる。挙動は変わらない。
- キュー満杯時の同期 reclaim（RT 側から入る経路）が claim を取れなかった場合は、その 1 回を諦める。従来も「1 回だけ試す」設計なので、退避ストアへ回る挙動は同じである。
- claim は `reclaim()` の呼出しごとに `exchange` 1 回（および解放の store 1 回）。評価ループの内側には追加していない。
- `sizeof(DeferredDeletionQueue)` はベースと一致したまま（claim の 1 バイトは既存パディングに収まった）。

## 3. `atomic_ref` の実装要件

対象ビルドで次を実測し、`static_assert` で固定した。

| 項目 | 実測値 |
| --- | --- |
| `atomic_ref<uint64_t>::is_always_lock_free` | 1 |
| `atomic_ref<uint64_t>::required_alignment` | 8 |
| `alignof(DeletionEntry)` | 8 |
| `sizeof(DeletionEntry)` | 56 |
| `offsetof(DeletionEntry, firstScanTsNs)` | 48 |

`48 % 8 == 0`、`56 % 8 == 0`、`8 >= 8` なので、配列の全要素が要件を満たす。次の 4 つを `DeletionEntry` の定義直後に置いた。

- `atomic_ref<uint64_t>::is_always_lock_free`
- `required_alignment <= alignof(DeletionEntry)`
- `offsetof(DeletionEntry, firstScanTsNs) % required_alignment == 0`
- `sizeof(DeletionEntry) % required_alignment == 0`（配列要素の間隔）

## 4. 試験

### 4.1 決定的な排他試験（新規）

claim を外から取り、その状態で別スレッドに `reclaim()` を呼ばせる。

| 検査 | 結果 |
| --- | --- |
| claim 保持中の別 consumer の `reclaim()` | 0（dequeue しない） |
| claim 保持中のキュー件数 | 1 のまま（解放されない） |
| claim 保持中の deleter 実行 | 0 回 |
| claim 保持中の `peekHead()` | false（payload を読まない） |
| claim 解放後の `reclaim()` | 1（解放される） |
| claim 解放後の deleter | 1 回 |

**変異試験**: `reclaim()` から claim の取得と解放を削除すると、上の 6 件のうち 4 件が FAIL する（「別 consumer が dequeue しない」「件数が 1 のまま」「deleter が走らない」「解放後に 1 件回収」）。claim を戻すと全件 PASS に戻ることを確認した。

### 4.2 スロット再利用を挟む試験（新規）

1 producer が 20,000 件を enqueue し、3 consumer が回収する。キュー容量は 4096 なので、実行中にスロットが何度も再利用される。

| 検査 | 結果 |
| --- | --- |
| deleter の実行回数 | 20,000（ちょうど 1 回ずつ） |
| 終了時のキュー件数 | 0 |
| 初回評価の確定回数（`firstScanCaptureWins`） | **20,000**（occupant ごとに 1 回） |

### 4.3 反復と全体

| 検証 | 結果 |
| --- | --- |
| `RetirePerEntryPublishEpochTests` の 10 回連続実行 | 失敗 0 |
| 8 consumer × 300 head の確定回数 | 300（R7 から維持） |
| `ctest -C Release` | 72/72 PASS（200.4 秒） |
| 計測無効時の `operator new` | prepare 0 / 256 サイクル 0 |
| 計測有効時の `operator new` | prepare 1 / 256 サイクル 0 |
| `sizeof`（Release / 診断 ON） | 246,080 / 278,848（ベースと一致） |

### 4.4 12 秒実行 × 3

| 指標 | 1 回目 | 2 回目 | 3 回目 |
| --- | --- | --- | --- |
| 経過時間 | 14.64 s | 14.65 s | 14.65 s |
| EQ `path=queue` 件数 | 60 | 60 | 60 |
| EQ queue 50 ms 超 / 100 ms 超 | 40 / 40 | 40 / 40 | 40 / 40 |
| EQ queue 最大 | 786.5 ms | 763.1 ms | 801.0 ms |
| EQ `ebrWait` 最大 | 591.7 ms | 580.7 ms | 607.0 ms |
| EngineISR 50 ms 超 / 最大 | 0 / 33.7 ms | 0 / 34.1 ms | 0 / 41.7 ms |
| lag 件数 / p50 / 最大 | 6 / 37.3 ms / 51.6 ms | 6 / 38.9 ms / 51.2 ms | 6 / 38.7 ms / 52.4 ms |
| sample 書き込み / 破棄 | 70,708 / 0 | 74,298 / 0 | 86,830 / 0 |

計測無効時は 13.93 秒。ピーク Working Set（8 秒）は無効 399,290,368 B、有効 535,207,936 B。無効側のピークは実行ごとに 399〜445 MB で振れる（前回は 445 MB）。

## 5. 残る課題

1. **公開待ちの分離**: `ebrPublishWait` は 0 のまま。公開駆動シナリオ（Phase 2 の B）で評価する。
2. **tick の走査詳細**: `tryReclaim` が結果を返さないため未取得。`tickSplitAvailable=false` を維持。
3. **`scanThread`** の Coordinator / ReleaseResources / Destructor: `Unknown`。
4. **publish の `source` / `headIdAtPublish`**: Unknown / 不明。
5. **TSan**: MSVC で未実施。claim の排他は論理と決定的試験で示したが、TSan の代替にはしない。
6. **診断 ON のフルビルド**: 単体 TU のコンパイルのみ。
7. **claim の公平性**: 取れなかった呼出しは 0 を返すだけなので、特定の consumer が連続で負ける可能性は残る（進行は次の呼出しで保証される）。

## 6. 仕様の扱い

v6.6 の 4 ファイルは変更していない。consumer claim と `atomic_ref` の要件は `SPEC-DELTA-v6.7.md` §6 に追記した。
