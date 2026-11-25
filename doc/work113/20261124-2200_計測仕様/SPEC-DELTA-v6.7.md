# 計測仕様 v6.7（差分）— sample 容量と lag の同時刻規則

- 日付: 2026-11-25
- 対象: v6.6 承認版の §2.1（Recorder のメモリ上限）と §5.5（`safeObservationLag`）
- 承認: Owner（sample 容量は 2026-11-25 のレビューで承認。同時刻規則も同じレビューで指示）
- v6.6 のファイル（`spec.md` / `criteria.md` / `check_additivity.py` / `APPROVAL.md`）は変更しない。本書が差分の正である。

## 1. 変更内容

| 項目 | v6.6 | v6.7 |
| --- | --- | --- |
| safety sample リングの容量 | 1 本 64 件 | **1 本 262,144 件（2^18）** |
| 本数 | 8 本 | 8 本（変更なし） |
| `PerSampleRecord` のサイズ | 48 B | 48 B（変更なし） |
| sample リングの合計 | 24 KiB | **96 MiB**（100,663,296 B） |
| Recorder 全体のメモリ上限（計測有効時） | 1.5 MiB 未満 | **約 100 MiB** |
| 確保の条件 | 計測有効時のみ・非 RT | 同じ |

entry（8 × 1024）、tick（1 × 1024）、publish（4 × 128）の容量は変更しない。

## 2. 根拠

12 秒の実測で sample の書き込みは 73,484〜119,708 件だった。20 秒に延ばすと単純計算で約 199,513 件になる。262,144 件はこれを約 31% 上回る。余裕を 3 割みた計算である。

`PerSampleRecord` は 48 B だ。したがって 262,144 × 48 × 8 = 100,663,296 B、すなわち 96 MiB になる。

## 3. 維持する条件

- **間引きは行わない。** 「reclaim の呼出しごとに 1 件」を維持する。
- 計測を有効にした場合だけ確保する。製品の通常運転では確保しない。
- 確保に失敗した場合は計測を無効にし、既存動作を維持する（stderr に 1 行残す）。
- リングは書き手ごとに 1 本を使う方式を変えない（1 本に集中しても欠測しない容量にした）。

## 4. 検証

| 検証 | 結果 |
| --- | --- |
| summary の `sampleRingCapacity` | 262,144 |
| summary の `sampleRingBytes` | 100,663,296 |
| 12 秒実行の sample 書き込み / 保持 / 破棄 | 80,428〜109,878 / 同数 / 0 |
| プロセスのピーク Working Set（8 秒実行） | 計測無効 448,815,104 B / 有効 547,708,928 B（差 98,893,824 B ≈ 94.3 MiB） |

Working Set の差が 96 MiB をわずかに下回るのは、未使用ページが常駐しないためである。容量そのものは summary の値で確認できる。

## 5. `safeObservationLag` の同時刻規則

**規則**: 偽の観測と真の観測が同じ時刻にある場合、`safeObservationLag = 0` を**有効値**として扱う。

- `safeTs` は「最初に真を観測した時刻」である。
- `lastFalse` は `ts <= safeTs` を満たす最後の偽観測である（同時刻を含む）。
- したがって同時刻の偽・真が揃えば `lag = safeTs - lastFalse = 0` になり、未算出ではない。
- 真より後の偽（`ts > safeTs`）は候補にしない。
- 0 は実測値として統計に含め、`safeObservationLagValid = true` と数える。算出できた entry が 0 件のときだけ `null` を出す。

## 6. 計測領域の配置と並行規則

**配置**: 初回評価の付随値（minReaderEpoch / currentEpoch / valid）は、計測が有効なときだけ確保するヒープ領域（`PerEntryScanSnapshot`、4096 × 40 B ＋ カウンタ 8 B = 163,848 B）に置く。初回評価時刻そのものは `DeletionEntry::firstScanTsNs` に残す。キュー本体はポインタ 1 個だけを持ち、`sizeof(DeferredDeletionQueue)` は計測の有無で変わらない。確保は `EpochDomain` の構築時に 1 回だけ行い、`reclaim()` と `enqueue()` は確保しない。

**確定規則**: `reclaim()` は 1 本のキューに対して複数スレッドから呼ばれ得る（キュー満杯時の同期 reclaim が別スレッドから入る）。初回評価の確定は次の 1 点だけで行う。

- `entry.firstScanTsNs` の `compare_exchange(0 → 初回評価時刻)`。0 から非 0 に変わるため、2 人が同時に成功することはない。
- 敗者は CAS が返した既存値を受け取り、独自の値は書かない。
- 確定した 1 人が付随値を書き、`stamp = (enqueue の seq << 1) | 1` を release で 1 回だけ公開する。stamp に「記録中」の状態は無い（期待値と書き込み値が一致する CAS を作らないため）。
- 読み手は stamp を acquire で読み、一致したときだけ付随値を読む。一致しなければ未確定（`currentEpochValid = false`）とし、推定値は入れない。
- `entry.firstScanTsNs` は計測の有効・無効・領域確保失敗のすべてで `std::atomic_ref` 経由にする（`DeletionEntry` はトリビアルコピー可能のまま）。
- `atomic_ref` の実装要件（`is_always_lock_free`、`required_alignment` と `offsetof` / `sizeof` の整合）を `static_assert` で固定する。
- ロックとスピンは使わない。

**consumer の所有権**: `reclaim()` は payload を読む前に dequeue の排他を取っていないため、別 consumer が先に dequeue してスロットが再利用され得る（R7 レビューで確認）。そこで評価から seq 解放までを 1 つの claim で覆う。

- `reclaim()` は先頭で claim を 1 回だけ取る（`exchange`）。取れない呼出しは何もせず 0 を返す（待たない・スピンしない）。
- claim は評価・dequeue・seq の解放・deleter の実行まで保持し、RAII で解放する。
- producer のスロット再利用条件は `seq == pos` なので、claim 保持中は payload の読み取りと再利用が重ならない。
- `peekHead()` も同じ claim を取る。取れないときは false（観測できなかった）を返し、推定値は出さない。
- `drainAllUnsafe()` は shutdown 専用（producer join 済み・consumer 1 本）の前提を変えない。

**進行保証（契約）**: consumer claim は非待機の排他ゲートであり、consumer 側の lock-free progress を保証しない。

- `enqueue` は Vyukov 型の lock-free MPMC（producer は待たない）。
- `reclaim` は 1 回の呼出しにつき 1 consumer。claim を取れない呼出しは 0 を返して即座に戻る。
- **claim 保持者が停止している間は、他の consumer による回収が進まない。**
- これは意図した設計判断である。`reclaim` は payload を読んでから dequeue するため、payload の寿命が consumer の排他に依存する（seq の前後比較だけではスロット再利用を排除できない）。製品の回収ドライバは 1 本であり、並列回収を要求していない。ゲートは想定外の同時呼出し（キュー満杯時の同期 reclaim など）に対する安全装置である。
- ゲートは deleter の実行中も保持する（スロットの寿命と解放順序を 1 か所で扱うため）。deleter は DSP ノードの破棄で短い、という前提に立つ。
- 「ロックフリー MPMC」は **enqueue 側の性質**を指し、`reclaim` の性質ではない。
- claim を取れなかった回数は `consumerClaimBusyCount()`（プロセス全体・単調増加・通常運転は 0）で観測できる。

**決定的な確認**（テストターゲットだけの継ぎ目 `CONVOPEQ_PER_ENTRY_TEST_SEAMS` を使う）:

1. 初回評価を確定した直後に A を停止させる。
2. その間に B の `reclaim()` が 0 を返し、キュー件数が変わらず、deleter も走らないこと。
3. その間の `peekHead()` が false を返すこと。
4. A を再開して 1 件回収できること。
5. 同じ物理スロットを次の occupant に再利用し、付随値が新しい occupant のもの（epoch と seq）に入れ替わること。

継ぎ目は製品ビルドには存在しない（`invokeCapturePauseHook()` は空の inline 関数になり、フック変数・`tryClaimConsumerForTest()`・`releaseConsumerClaimForTest()`・`readFirstScanPairForTest()` も存在しない）。

## 7. 影響

- 計測を有効にしたプロセスは約 96 MiB を追加で保持する。プロセス終了まで解放しない（v6.6 §2.7 の寿命契約は変えない）。
- 通常運転（環境変数なし）のメモリと性能は変わらない。ここは変更前と同じである。
- 同時刻規則により、`safeObservationLag` の 0 は「ずれが無かった実測値」を意味する。未算出（`null`）とは別である。
- 計測領域は計測が有効なときだけ確保する（1 キューあたり 163,848 B）。通常運転では追加の確保も追加のメモリも発生せず、時刻アクセスの種類だけが atomic になる。
- consumer claim は `reclaim()` 1 回につき `exchange` 1 回と `store` 1 回を加える。評価ループの内側には追加しない。

