# Phase 1 レビュー対応（第 9 版）— テスト API の隔離と consumer claim の契約化

- 作業日時: 2026-11-25 14:22
- 仕様基準: v6.6 承認版 + `SPEC-DELTA-v6.7.md`
- ブランチ: `impl/per-entry-20261125`
- 前版: `doc/work113/20261125-1349_レビュー対応8/report.md`

## 1. 指摘 A: テスト専用 API が製品ビルドに露出していた

**修正**: `tryClaimConsumerForTest()` / `releaseConsumerClaimForTest()` を `#if defined(CONVOPEQ_PER_ENTRY_TEST_SEAMS)` の内側へ移した。これで `RetirePerEntryPublishEpochTests` だけが使え、製品ビルドには存在しない。

**検証（ネガティブコンパイル）**: マクロを定義しない TU から `q.tryClaimConsumerForTest()` を呼ぶと、コンパイルが失敗する。

```
neg_probe.cpp(6): error C2039: 'tryClaimConsumerForTest': 'DeferredDeletionQueue' のメンバーではありません
```

`RetirePerEntryPublishEpochTests` は引き続き同じ API を使い、全項目 PASS している。

## 2. 指摘 B: consumer claim の進行保証と仕様の整合

**認める**: 現在の方式は非待機の try-lock 型ゲートであり、consumer 側の lock-free progress を保証しない。保持者が停止すれば、その間の他の consumer は 0 を返して進めない。これは「公平性」ではなく進行保証の性質である。

### 2.1 クラスの契約に明記した内容

`src/DeferredDeletionQueue.h` の先頭コメントを「削除キュー（producer はロックフリー MPMC / consumer は 1 回に 1 人）」に改め、次を契約として書いた。

- `enqueue` は Vyukov 型の lock-free MPMC。producer は待たない。
- `reclaim` は 1 回の呼出しにつき 1 consumer。冒頭の claim は `exchange` 1 回の非待機ゲートで、取れなければ 0 を返して即座に戻る。
- **consumer 側は lock-free progress を保証しない**。claim 保持者が停止すると、その間の他の consumer は回収を進められない。
- これは意図した設計判断である。理由は 2 つ。
  1. `reclaim` は payload を読んでから dequeue するため、payload の寿命が consumer の排他に依存する（seq の前後比較だけではスロット再利用を排除できない）。
  2. 製品の回収ドライバは 1 本（メッセージスレッドのタイマーと shutdown 経路）であり、並列回収を要求していない。ゲートはキュー満杯時の同期 reclaim など想定外の同時呼出しに対する安全装置であって、並列性能の機構ではない。
- ゲートは deleter の実行中も保持する（スロットの寿命と解放順序を 1 か所で扱うため）。deleter は DSP ノードの破棄で短い、という前提に立つ。
- `drainAllUnsafe`（shutdown 専用）は producer join 済み・consumer 1 本の前提でゲートを取らない。

「ロックフリー MPMC」という従来の説明は **enqueue 側の性質**を指すものとし、`reclaim` の性質ではないことを明記して整合を取った。

### 2.2 観測手段

claim を取れなかった回数を `consumerClaimBusyCount()`（プロセス全体・単調増加）で観測できるようにした。製品の通常運転はドライバが 1 本なので 0 のままである。決定的試験では、claim 保持中の別 consumer の呼出しが 1 回だけ計上されることを確認している。

### 2.3 今回は変更しなかった点（明示）

- deleter をゲートの外へ出す案は採らなかった。`reclaim` は 1 回の呼出しで複数 entry を回収し、ループの各反復で claim を保持し続ける構造なので、deleter だけを外すには「回収の後半で claim を解放して再取得する」か「deleter を呼出しの最後まで遅延させる」必要があり、解放順序とスロット寿命の扱いが複雑になる。現時点の前提（deleter は短い・ドライバは 1 本）では、契約に明記する方を選んだ。
- 進行保証を強める案（claim の所有者交代・ticket・待機付き取得）は、いずれも待機かスピンを導入するため採らなかった。将来必要になった場合の候補として記録する。

## 3. 検証

| 検証 | 結果 |
| --- | --- |
| ネガティブコンパイル（テスト API が製品に無い） | C2039 で失敗（期待どおり） |
| テスト側の claim 試験（`tryClaimConsumerForTest` を使用） | 全項目 PASS |
| `consumerClaimBusyCount()` の計上 | 拒否 1 回を確認 |
| `RetirePerEntryPublishEpochTests` 10 回連続 | 失敗 0（前版から維持） |
| `ctest -C Release` | 72/72 PASS（204.5 秒） |
| `sizeof`（Release / 診断 ON） | 246,080 / 278,848（ベースと一致、変化なし） |
| 計測無効 / 有効の `operator new`（prepare / 256 サイクル） | 0 / 0、1 / 0 |

`consumerClaimBusyCount_` は `static inline` のプロセス全体カウンタなので、オブジェクトサイズは増えない（`sizeof` がベースと一致することを再確認した）。

### 3.1 12 秒実行 × 3

| 指標 | 1 回目 | 2 回目 | 3 回目 |
| --- | --- | --- | --- |
| 経過時間 | 14.63 s | 14.63 s | 14.65 s |
| EQ `path=queue` 件数 | 60 | 60 | 60 |
| EQ queue 50 ms 超 / 100 ms 超 | 40 / 40 | 40 / 40 | 40 / 40 |
| EQ queue 最大 | 765.5 ms | 774.8 ms | 834.3 ms |
| EQ `ebrWait` 最大 | 576.5 ms | 593.7 ms | 627.2 ms |
| EngineISR 50 ms 超 / 最大 | 0 / 44.5 ms | 0 / 42.6 ms | 0 / 49.0 ms |
| lag 件数 / p50 / 最大 | 6 / 35.3 ms / 59.1 ms | 6 / 37.5 ms / 52.0 ms | 6 / 46.1 ms / 55.6 ms |
| sample 書き込み / 破棄 | 87,878 / 0 | 86,962 / 0 | 98,018 / 0 |

計測無効時は 13.95 秒。

## 4. 残る課題

1. **公開待ちの分離**: `ebrPublishWait` は 0 のまま。公開駆動シナリオ（Phase 2 の B）で評価する。
2. **tick の走査詳細**: `tryReclaim` が結果を返さないため未取得。`tickSplitAvailable=false` を維持。
3. **`scanThread`** の Coordinator / ReleaseResources / Destructor: `Unknown`。
4. **publish の `source` / `headIdAtPublish`**: Unknown / 不明。
5. **TSan**: MSVC で未実施。claim の排他は決定的試験と変異試験で示したが、TSan の代替にはしない。
6. **診断 ON のフルビルド**: 単体 TU のコンパイルのみ。
7. **consumer の進行保証**: 非待機ゲートのため、保持者の停止中は他 consumer が進めない（契約に明記）。強める場合は待機か所有者交代が必要になる。

## 5. 仕様の扱い

v6.6 の 4 ファイルは変更していない。進行保証の契約とテスト API の隔離は `SPEC-DELTA-v6.7.md` §6 に追記した。
