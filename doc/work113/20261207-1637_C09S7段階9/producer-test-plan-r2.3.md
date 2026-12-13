# C09S-7 段階9: Snapshot Producer 接続のテスト計画（修正版 r2.3）

- 作成日時: 2026-12-08
- 版: 第 5 版（r2.2 に対する Owner 指摘 §3.1〜§3.6・§4 を反映）
- 状態: **計画のみ。テストコードは変更していない。**
- 対応する設計: `producer-connection-design-r2.3.md`
- 照合先: 正規ツリー `C:\VSC_Project\ConvoPeq`（HEAD `4d476d5c`、branch `main`）。
  **このツリーは C09S-7 段階6〜8 を含まない**ため、RB-50 の一部は本作業ツリーの
  実装を前提にした検査として書く（§2.8 の冒頭）

## 0. 本計画の範囲と読み方

1. 既存 RB への影響（RB-9 だけ期待値を変える）
2. 新規 RB-44〜RB-52 の仕様（r1 の 9 本を修正）
3. 新規 RB-53〜RB-58 の仕様（r2 で追加した 6 本）
4. テスト用 seam の設計
5. 実行入口・所要時間・変異試験

各 RB は「目的 / 手順 / 期待結果 / 合格条件 / FAIL 条件 / 保証範囲」を必ず持つ。
**見出しだけの節は作らない。** 合格条件が書けない検査は、検査として成立していない。

r1 では次の 7 か所が見出しだけで中身が無かった。r2 ではそれぞれに検査内容と
合格条件を書いた。

| r1 の位置 | 見出し | r2 の該当 |
|---|---|---|
| 94 | FAIL 条件（RB-44） | §2.2 |
| 176 | 合格条件（RB-46） | §2.4 |
| 212 | 失敗とみなす条件（RB-48） | §2.6 |
| 231 | 落とす条件（RB-49） | §2.7 |
| 241 | 要求される結果（RB-50） | §2.8 |
| 255 | 期待結果（RB-51） | §2.9 |
| 281 | FAIL 条件（RB-52） | §2.10 |

## 0.1 r2.1 で変えた検査

| 指摘 | 検査 | 変えた内容 |
|---|---|---|
| P0-1 CAS 上限 | RB-55 C7、§4.1 seam | CAS 上限を 8 に統一。C7 は 8 を 1 に落として検査する |
| P0-1 実行時間契約 | RB-55 C7（計測）、§4.3 観測点 | 20 マイクロ秒の絶対上限、100 標本の最大値、包含範囲を §4.3 に固定 |
| P0-2 worker 寿命 | RB-56 A・D・F | supervisor の adopt/reap を観測。engine が worker を所有しないことを構造で検査 |
| P0-2 shared_ptr | RB-56 A | `std::atomic<std::shared_ptr>` であること、`reset()` が無いことを構造で検査 |
| P0-2 shutdown 完了 | RB-56 B・G1 | 状態機械と `exchange` の勝者 1 つを検査 |
| RB-45 retry 定義 | RB-45 §2.3 | （r2.1 の変更。r2.3 で Owner の確定により L1/L2 に差し替え。§0.2 の 6 番を参照） |
| RB-55 C2 終端後 | RB-55 C2 | 終端直前で合計 4、終端後は 0 を期待 |
| P1-2 遅延契約 | RB-52 | 「Message Thread の 1 周期」と明記。取得までの上限は主張しない |
| P1-3 fallback 削除 | RB-58 C・D | fallback が存在しないことと、所有権回収の契約を検査 |
| Learner 停止 | RB-50 A・B | 停止後の invalid を shutdown 側の書き込みで検査。epoch の前後一致を見る |
| P1-1 同時実行 | RB-56 G2 | request と stop の同時実行、および重複 shutdown |
| P0-1（r2.1 から維持） | RB-55（C1〜C7）と構造（設計 §4.4 の写し） | 呼び出し鎖を構造で固定し、CAS 上限 C7 を追加 |
| P0-2 | RB-56（§3.5） | A〜F の 6 手順に全面改訂。`waitForThreadToExit` + `detach` の契約を検査 |
| P1-1 | RB-56 B/C（§3.5） | 停止完了後に slot が空であること、`detach` 後に `withOwner` が false であることを追加 |
| P1-2 | RB-46・RB-52・RB-56 B | 通知を前提にしない（50 ms ポーリング）。r2 に `notified_` を前提にした検査は無かったため、検査の削除は無い。RB-56 B に「停止後に `latest_` が 0」を追加 |
| P1-3 | RB-58（§3.7） | fallback の契約（S1 のまま・deref しない・signal を出す）を検査 |
| P1-4 | RB-45（§2.3） | （r2.2 の 4 サイクル案は r2.3 で L1/L2 の 2 層に差し替え。§0.2 を参照） |
| P2 | RB-55 C1/C4（§3.4） | `pending == 2` に固定。競合の期待値は C2 に集約 |

r2 の 12 方針に対応する検査（RB-44、RB-46〜RB-54、RB-57）は変えない。

各指摘の 9 項目（問題の内容 / 現行設計の不十分点 / 採用方針 / 不採用案と理由 /
既存契約への影響 / 実装時の処理順序 / テスト方法 / 合格条件 / 残る未解決事項）は
設計 `producer-connection-design-r2.1.md` の §0.1 に指摘ごとにまとめた。
本書はそのうち「テスト方法」と「合格条件」を RB として具体化したものである。

## 0.2 r2.3 で変えた検査

r2.3 は r2.2 の 58 本の検査のうち、次の 8 本を差し替えた。それ以外は変えない。

| # | 指摘 | 検査 | r2.2 | r2.3 |
|---|---|---|---|---|
| 1 | §3.1 supervisor の 8 項目 | RB-56 A〜J | A〜G の 7 手順 | 10 手順に増やし、ID・遅延回収・複数 Engine・起動失敗・プロセス終了を独立させた |
| 2 | §3.2 valid の条件 | RB-50 | A・B の 2 ケース | V1〜V5 の 5 ケース + B。V2（停止後の publish）を追加 |
| 3 | §3.3 線形化点 | RB-50 V5 | 無し | 「2 回目の epoch 確認直後、書き込み直前に shutdown」を追加 |
| 4 | §3.3 B のデッドロック | RB-50 B | `sessionMutex` 保持のまま shutdown | 3 スレッド構成に変え、shutdown が mutex を取らないことを検査 |
| 5 | §3.4 enqueue と commit | RB-44（追加検査） | commit 成否の 2 分岐だけ | P1（`Published` の出現が 1 か所）を追加。`onPublishCommitted` の呼び出し 0 回も見る |
| 6 | §3.5 retry 契約 | RB-45 | 4 attempt を期待 | L1（予算非依存）と L2（予算依存・未確定）に分割。L2 は書かない |
| 7 | §4-6 `start(nullptr)` | RB-56 A・D | 回収の起動に `start(nullptr)` | `reapCompleted()` に変え、`start(nullptr)` の出現 0 件を構造で検査 |
| 8 | §4-10 実待ち時間 | RB-52・RB-50 B・RB-55 C7 | 実行時間だけ | 実待ち時間と mutex 保持時間を別の記録項目にした |

**変えない検査**: RB-46〜RB-49、RB-51、RB-53〜RB-55（C1〜C7）、RB-57、RB-58。
RB-9 は期待値の承認待ちのまま（段階8 §2.2 の条件）。

## 1. 既存テストへの影響

### 1.1 変更する: RB-9

| 項目 | 現行 | 改訂後 |
|---|---|---|
| `NoiseShaperLearner.cpp` の参照 | 0 | 0（不変） |
| `AudioEngine.h` の宣言 | 1 | 1（引数の型が変わる） |
| `AudioEngine.CtorDtor.cpp` の定義 | 1 | 1 |
| `RuntimePublicationOrchestrator.cpp` の呼び出し | 0 | **1** |
| `AudioEngine.Init.cpp` の呼び出し | 0 | 0（明示的に検査） |
| `uint64_t worldId` を引数に取る | 取る | 取らない（明示的に検査） |

現行の `C09S7StructuralTests.cpp:243-249` は 3 点だけを見ている。
`orchestratorCpp` と `engineInit` を読む行が無いため、2 行の追加が要る。

**この変更は未承認である。** 段階8 の回答 §2.2 が「Producer 接続方式が確定し、
接続実装を明示承認した場合に限り、同一作業範囲で改訂する」としており、
r2 は方式を確定させた段階にすぎない。

### 1.2 期待値を変えないもの

RB-1〜RB-8、RB-10〜RB-43 は変更しない。照合・適用・署名・再試行の契約は
Producer の実行方式に依存しない。

### 1.3 参照先だけ更新するもの

| テスト | 変更 | 理由 |
|---|---|---|
| RB-27 | producer の `isValid` 判定が worker へ移る | 検査する述語は同じ。関数名の参照先だけ更新 |
| RB-31 | worker のシンボルが増える | フック非混入の検査対象に追加 |
| `PublishPipelineIntegrationTests` | `onPublishCommitted` の呼び出し形が変わる | 呼び出しを `onPublishCommitted` + `onPublishProcessed` の 2 行に |

## 2. 新規 RB-44〜RB-52

### 2.1 一覧

| ID | 目的 | 種別 | 対象 |
|---|---|---|---|
| RB-44 | commit 成功時だけ Healthy 通知する | 構造 + runtime | `executePublish` の分岐 |
| RB-45 | commit 失敗で Obligation が `Published` にならない（L1）。attempt 上限は未確定（L2） | runtime | Obligation 状態機械 |
| RB-46 | 単一スロットの coalescing（sentinel 含む） | pure | `HealthyPublicationSlot` |
| RB-47 | `sessionId == 0` の Snapshot が invalid | runtime | producer |
| RB-48 | producer が `sessionId == 0` で `isValid = true` にしない | runtime | producer |
| RB-49 | valid → invalid で旧 valid が残らない | runtime | producer |
| RB-50 | Snapshot valid の 5 ケース（V1〜V5）+ デッドロックしない B | runtime | producer |
| RB-51 | Bootstrap が通知を出さない | 構造 | `AudioEngine.Init.cpp` |
| RB-52 | worker が CoordinatorLoop / Message Thread を止めない | runtime（計測） | worker |

### 2.2 RB-44: commit 成功時だけ通知する

**目的**: Healthy 通知が commit 成立のときだけ行われることを固定する。
Owner 取得失敗（S1）と commit 不成立（S2）を別の入力で確かめる。

**手順（構造検査）**

1. `RuntimePublishExecutor.h` を読む。
2. `onPublishCommitted` の呼び出しが `commitSucceeded` の真の分岐にだけ現れることを
   テキスト位置で確認する。
3. `onPublishCommitFailed` の呼び出しが偽の分岐にだけ現れることを確認する。
4. `stateOwner_` / `notifyHealthyPublication` の呼び出しが 2 つの分岐の外に
   無いことを確認する。

**手順（runtime・S2）**

1. `CONVOPEQ_C09S7_PRODUCER_TEST` の seam で、次の publish の `sequenceId` を
   直前の commit 済み sequence より小さくする（§3.1）。
2. Recovery ではない publish（`recoveryObligationId == 0`）を 1 回投入する。
3. `notifyHealthyPublication` の呼び出し回数をカウンタで読む。
4. `publishReceiptCompleted` を待つ（250 ms 以内）。

**手順（runtime・S1）**

1. seam で `OwnerChannel` の key を敢えてずらし、`take` を失敗させる。
2. 同じく publish を 1 回投入する。
3. 同じ 2 つを読む。

**期待結果**

| 項目 | S2（commit 不成立） | S1（Owner 不在） |
|---|---|---|
| `notifyHealthyPublication` の呼び出し | 0 | 0 |
| Receipt の完了 | 250 ms 以内に true | 250 ms 以内に true |
| `onPublishCompleted` の呼び出し | 0 | 0 |
| `advanceRetireEpoch` の呼び出し | 0 | 0 |
| `onPublishCommitFailed` の呼び出し | 1 | 1 |
| `cause` | `CommitRejected` | `OwnerUnavailable` |
| `lastKnownGoodNoiseShaper_` の `publicationSequence` | 変化なし | 変化なし |
| `lastKnownGoodNoiseShaper_` の `isValid` | 変化なし | 変化なし |

**合格条件**

- 上の 8 項目がすべて一致する。
- S1 と S2 で `cause` が異なる。
- `onPublishCommitFailed` の呼び出しが 1 回である（0 でも 2 でも FAIL）。

**FAIL 条件**

- `notifyHealthyPublication` が 1 回以上呼ばれた。
- Receipt が完了しない（250 ms 待って false）。
- DSP 遷移または epoch 前進が実行された。
- S1 と S2 で `cause` が同じ値になった（区別が消えている）。
- `onPublishCommitFailed` が 0 回または 2 回呼ばれた。

**保証範囲**

- S2 の再現は monotonicity violation を注入した人工的な経路である。実際に
  単調性違反が起きる頻度は計測していない。
- S1 の再現は key をずらす人工的な経路である。製品で S1 が起きる頻度は未計測。
- 「DSP 遷移を止めた」ことは呼び出し回数で見ている。遷移の副作用
  （activate の完了など）は別途 RB-56 の寿命検査で見る。

### 2.3 RB-45: retry 予算の実経路（r2.3 で期待値を保留）

**目的**: commit 失敗が Recovery Obligation を `Published` にしないこと、および
失敗を重ねたときに既存の予算で初めて終端になることを、実際の publish 経路で固定する。

#### 2.3.1 r2.2 の誤りと r2.3 の立場

r2.2 は「初回 1 + retry 3 = 4 attempt」と確定した。**Owner はこれを否決し、
「初回 1 + retry 最大 4 = 最大 5 attempt」と確定した。**

ところが正規ツリーの実装は 5 attempt を受け付けない。予算の算術は設計 §2.3.2 の
とおりであり、4 attempt 目で終端する。**したがって r2.3 は「5 attempt を期待する
検査」を書かない。** 書くと、実装を変えていないのに検査だけが FAIL する。

r2.3 の RB-45 は次の 2 層に分ける。

| 層 | 内容 | 状態 |
|---|---|---|
| L1（予算非依存） | commit 失敗が `Published` にならず、signal と裁定を通ること。attempt の回数に依存しない | 今すぐ書ける |
| L2（予算依存） | 何 attempt 目で終端するか | **Owner の判断（J1）待ち。未確定** |

#### 2.3.2 L1: 予算に依存しない検査（確定）

**手順**

1. Recovery Intent（`recoveryObligationId != 0`）を投入し、obligation を Live にする
   （`pending = 0`、`adjudicated = 0`）。**obligation は最終 slot（`kCapacity - 1`）に置く。**
2. その publish を commit 失敗させる（seam S2: 次の publish の sequenceId を後退）。
3. `executePublish` が `onPublishCommitFailed(..., CommitRejected)` を呼び、
   `postRecoveryFailureSignal(id)` が 1 回発行されることを観測する。
4. `adjudicateRecoveryFailureSignals()` を 1 回駆動する。
5. カウンタを読む。

**期待結果（L1）**

| # | 確認 | 期待値 |
|---|---|---|
| 1 | その publish の commit | false |
| 2 | `resolveRecoveryObligation(_, Published)` の呼び出し | **0 回** |
| 3 | `postRecoveryFailureSignal` の呼び出し | 1 回 |
| 4 | 裁定後の `adjudicated` | 1 |
| 5 | 裁定後の `pending` | 0 |
| 6 | 裁定後の `state` | Live（予算に達していない） |
| 7 | `recoveryRetryExhaustedCount` | 0 |
| 8 | その publish の `onPublishCommitted` 呼び出し | 0 回 |
| 9 | その publish の DSP 遷移 | 0 回 |
| 10 | その publish の `advanceRetireEpoch` | 0 回 |

**L1 は attempt の回数に依存しない。** 1 回の commit 失敗で「`Published` にしない・
signal を出す・裁定が 1 進める」ことだけを見る。

#### 2.3.3 L2: 予算依存の検査（未確定。書かない）

**r2.3 は L2 の期待値を書かない。** 理由を明示する。

| 案（設計 §2.3.3） | 終端する attempt | L2 の期待値 |
|---|---|---|
| 現行のまま（`>= 4`） | 4 | 合計 4 attempt、retry 3 |
| A（定数を 5 へ） | 5 | 合計 5 attempt、retry 4 |
| B（判定を `> 4` へ） | 5 | 合計 5 attempt、retry 4 |

**Owner が J1 を決めるまで、どれが正しいかは決まらない。**
決まっていない期待値を検査として書くと、実装の正しさではなく
設計者の推測を検査することになる。

**J1 の判断後に書くこと（予約）**

- attempt 数を数える観測点（`RB-45` 専用。既存の `rebuildTakeCount_` は使わない）。
- 各 attempt の `pending` / `adjudicated` / `delivery` / `state` の推移表。
- 終端の attempt 番号と `recoveryRetryExhaustedCount`。
- 逆順（裁定が先）の期待値。

#### 2.3.4 合格条件

- **L1 の 10 項目が一致する。**
- L2 は「未確定」と記録されていること。**未確定を PASS と書かない。**
- `RecoveryOutcome::Failed` を解決した呼び出しが、L1 の範囲では 0 回である。

#### 2.3.5 FAIL 条件

- L1 の 2 番で `Published` が 1 回以上呼ばれる（commit 失敗を公開扱いしている）。
- L1 の 8〜10 番のいずれかが 0 でない（commit 失敗時に遷移・前進している）。
- L1 の 3 番が 0 回（signal が失われた）。
- 裁定後に `adjudicated` が 1 でない。
- L2 に数値の期待値が書かれている（未確定なのに確定として書いた）。

#### 2.3.6 保証範囲

- L1 は予算定数に依存しない。定数を変えても L1 の期待値は変わらない。
- L2 は予算定数と判定式に依存する。J1 の判断後に確定する。
- commit 失敗の原因は単調性違反に限定する。他の `Faulted` 原因は RB-57 の範囲。
- **「最大 5 attempt」は r2.3 では検査しない。** 実装が 4 attempt で終端するため、
  5 attempt を期待する検査は現時点で FAIL する。これは実装の欠陥ではなく、
  予算の意味が未決であることの現れである（設計 §2.3.3）。

### 2.4 RB-46: 単一スロットの coalescing

**目的**: 取りこぼし・逆転・古い上書きが起きないこと、および sentinel の
扱いが仕様どおりであることを pure で固定する。エンジンもスレッドも起動しない。

**対象**: `HealthyPublicationSlot`（`src/audioengine/HealthyPublicationSlot.h`）。

**手順 1: 取りこぼし**

```
slot.request(5)                    == true
slot.tryTake(0, out)               == true,  out == 5
```

**手順 2: coalescing**

```
slot.request(5)                    == true
slot.request(6)                    == true
slot.request(7)                    == true
slot.tryTake(0, out)               == true,  out == 7
slot.tryTake(7, out)               == false
```

**手順 3: 逆転しない**

```
slot.request(7)                    == true
slot.request(5)                    == false   // 古い要求は受理しない
slot.tryTake(0, out)               == true,  out == 7
```

**手順 4: 消費済みより古い要求**

```
slot.request(7)                    == true
slot.tryTake(0, out)               == true,  out == 7
slot.request(6)                    == false
slot.tryTake(7, out)               == false
```

**手順 5: wraparound**

```
slot.request(UINT64_MAX - 1)       == true
slot.request(UINT64_MAX)           == true
slot.tryTake(0, out)               == true,  out == UINT64_MAX
slot.request(1)                    == true    // wrap
slot.tryTake(UINT64_MAX, out)      == true,  out == 1
```

**手順 6: sentinel**

```
slot.tryTake(0, out)               == false   // 初期状態
slot.request(0)                    == false   // 0 は受理しない
slot.tryTake(0, out)               == false   // 状態が変わっていない
slot.request(1)                    == true
```

**手順 7: 初回の受理**

```
slot.request(3)                    == true    // latest_ == 0 から 3 を受理
slot.tryTake(0, out)               == true,  out == 3
```

**手順 8: 同時要求（2 スレッド）**

```
// スレッド A: request(1..N) を順に
// スレッド B: tryTake を繰り返す
// 期待: out の値は単調増加し、N が最終的に観測される
```

**手順 9: 停止後の空（P1-1 の slot 部分。同時実行は RB-56 B/C で見る）**

```
slot.request(9)                    == true
slot.stopAccepting()
slot.tryTake(0, out)               == false   // latest_ が 0 に戻っている
slot.request(10)                   == false   // 停止中は受理しない
slot.isStopping()                  == true
```

**合格条件**

- 手順 1〜7、9 の各行が左辺の期待値と一致する。
- 手順 8 で、観測した `out` の列が `isAfter` の意味で単調増加し、
  最終値が `N` である。
- 手順 8 を 1,000 回繰り返して 1 回も破れない。
- 手順 6 の後、`droppedZero` カウンタが 1 である。
- 手順 9 の後、`droppedStopping` カウンタが 1 である。
- 手順 4 の後、`droppedNotNewer` カウンタが 1 である（`request(6)` の拒否）。

**FAIL 条件**

- 手順 2 で `tryTake(0)` が `5` を返した（coalescing していない）。
- 手順 3 で `request(5)` が `true` を返した、または `tryTake` が `5` を返した。
- 手順 5 で `1` が取り出せない（modular 比較の欠陥）。
- 手順 6 で `request(0)` が `true` を返した、または `tryTake` が 0 を返した。
- 手順 8 で `out` が後退した、または最終値が `N` でない。
- 手順 9 で `9` が取り出せる。
- 手順 9 で `request(10)` が true（停止中に受理している）。

**保証範囲**

- 手順 8 は 2 スレッドの競合を確率的に突く。すべての interleaving を網羅しない。
  「観測した範囲で破れない」ことを示す。
- メモリオーダーの正しさは、この検査では直接見ない。TSan での実行は別途必要。

**変異試験**: `isAfter` を `>` に置き換えると手順 5 が FAIL する。
`request` を無条件上書きにすると手順 3 が FAIL する。
`seq == 0` の検査を消すと手順 6 が FAIL する。

### 2.5 RB-47: `sessionId == 0` は invalid

**前提**: `CONVOPEQ_APPDATA_DIR` を一時ディレクトリへ設定し、実環境を汚さない。
Learner のセッション状態を制御できる seam（既存の `C09S7RollbackTestAccess`）を使う。

**手順**

1. Learner を `Active` でない状態（`Empty` / `Failed`）にする。
2. worker を起動し、`notifyHealthyPublication(seq)` を 1 回呼ぶ。
3. worker が 1 回処理するまで待つ（最大 500 ms。判定には使わない）。
4. `lastKnownGoodNoiseShaper_` を test access で読む。

**期待結果**

| 項目 | 期待値 |
|---|---|
| `sessionId` | 0 |
| `isValid` | false |
| `state.bestCoefficients` | すべて 0 |
| `publicationSequence` | 通知した seq |

**合格条件**

- 4 項目が一致する。
- 通知から読み取りまでに 500 ms を超えなかった（超えたらハングとして FAIL）。

**FAIL 条件**

- `isValid` が true。
- `publicationSequence` が 0 のまま（worker が処理していない）。
- `state` に前回の値が残っている。

**保証範囲**

- Learner を `Empty` にする経路はテスト用 seam であり、製品の起動経路ではない。
- 「500 ms 以内」は判定ではなくハング検出である。

### 2.6 RB-48: producer が `sessionId == 0` で `isValid = true` にしない

**目的**: 1 回の確認ではなく、繰り返しても `isValid` が立たないことを固定する。
r1 は「10 回通知する」とだけ書き、何をもって失敗とするかが空だった。

**手順**

1. Learner を `Active` でない状態にする。
2. `seq` を 1 から 10 まで増やしながら `notifyHealthyPublication` を 10 回呼ぶ。
3. 各回の後に worker の処理完了を待ち、`isValid` と `publicationSequence` を読む。

**期待結果**

| 回 | `publicationSequence` | `isValid` |
|---|---|---|
| 1〜10 | 呼んだ seq と一致 | すべて false |

**合格条件**

- 10 回すべてで `publicationSequence` が呼んだ seq と一致する
  （間引かれていない。coalescing は worker が追いつかない場合に起きるが、
  1 回ずつ待つので起きない）。
- 10 回すべてで `isValid` が false である。
- `sessionId` が 10 回すべて 0 である。

**FAIL 条件**

- どれか 1 回でも `isValid` が true。
- `publicationSequence` が呼んだ seq と一致しない回がある（順序か欠落の欠陥）。
- `sessionId` が 0 以外になった回がある。

**保証範囲**

- 10 回という回数に根拠は無い。1 回でも起き得る欠陥を、偶発に頼らず出すための
  反復である。「10 回で起きなければ起きない」とは主張しない。

### 2.7 RB-49: valid → invalid で旧 valid が残らない

**目的**: 正常値の後に invalid が来たとき、古い正常値が残らないことを固定する（Q5）。

**手順**

1. セッション A を `Active` にし、`notifyHealthyPublication(1)` を呼ぶ。
2. worker の処理後、`isValid == true` / `sessionId == A` を確認する。
3. セッションを `Failed` にする。
4. `notifyHealthyPublication(2)` を呼ぶ。
5. worker の処理後、`lastKnownGoodNoiseShaper_` を読む。

**期待結果**

| 項目 | 期待値 |
|---|---|
| `isValid` | **false** |
| `sessionId` | 0 |
| `state.bestCoefficients` | すべて 0 |
| `publicationSequence` | 2 |

**合格条件**

- 4 項目が一致する。
- その後に Restore を 1 回駆動し、`applyLearnerRollbackFromSnapshot()` が
  `InvalidSnapshotSession` で拒否することを確認する（適用されない）。

**FAIL 条件**

- `isValid` が true のまま（旧値を保持している）。
- `sessionId` が A のまま。
- `publicationSequence` が 1 のまま（invalid を書いていない）。
- Restore が適用してしまう。

**保証範囲**

- セッションを `Failed` にする操作は test access 経由である。
- 実際のデバイス切替で同じ順序が起きるかは、この検査では見ない。

### 2.8 RB-50: Snapshot valid の 5 ケース（r2.3 で全面改訂）

**目的**: 「停止後に古い valid Snapshot が残る・再公開される」実装を検出する。

**前提の明示**: この節は**本作業ツリー `C:\VSC_Project\integ\ConvoPeq` の実装**を
前提にする。正規ツリー `C:\VSC_Project\ConvoPeq` には `currentSession_` も
`captureLearnedStateSnapshot()` も `sessionMutex` も存在しないため、正規ツリーでは
この節の検査を実行できない（設計 §5.4.2・§5.5）。

**r2.2 の欠陥は 3 つある。**

1. `isValid = (sessionId != 0)` だけを見た。停止後も `isRunning()` が false に
   なることを条件に入れていなかった。
2. 2 ケース（A・B）しか無く、**停止後の通常 publish** と**古い worker の遅延完了**を
   検査していなかった。
3. B が「`sessionMutex` を保持したまま shutdown を呼ぶ」手順であり、**相互待ちになる。**

r2.3 は 5 ケースに増やし、B を 3 スレッド構成へ変える。

#### ケース V1: 学習中の publish は valid

**手順**

1. 学習を `Running` にする（`isRunning() == true`）。
2. `notifyHealthyPublication(1)` を呼ぶ。
3. worker の処理完了を待つ（`request` の受理と `publishHealthySnapshot` の完了を
   観測点で確認する）。
4. `lastKnownGoodNoiseShaper_` を読む。

**期待結果（V1）**

| 項目 | 期待値 |
|---|---|
| `isValid` | true |
| `sessionId` | 0 でない |
| `publicationSequence` | 1 |
| `sampleRateHz` / `bitDepth` / `adaptiveCoeffBankIndex` | 4 要素がすべて書かれている |
| `state` | Learner の現在状態 |

#### ケース V2: 停止後の通常 publish で古い valid を再公開しない（r2.3 で追加）

**このケースが r2.2 で抜けていた中心である。**

**手順**

1. V1 と同じ手順で `isValid == true` の状態を作る。
2. `stopLearning()` を呼ぶ（`progress.status` が `Idle` になる）。
3. `isRunning() == false` であることを確認する。
4. **`shutdownHealthySnapshotPipeline()` を呼ばずに**、通常の publish を成立させる。
   （実装では `releaseResources` の idle publish #4 が `stopLearning()` の後に来る。
   `AudioEngine.Processing.ReleaseResources.cpp:151` → `:225`。）
5. `publishHealthySnapshot` が呼ばれたことを観測点で確認する。
6. `lastKnownGoodNoiseShaper_` を読む。

**期待結果（V2）**

| 項目 | 期待値 | 根拠 |
|---|---|---|
| `publishHealthySnapshot` の呼び出し | 1 回（受理はされる） | slot は開いている |
| 書き込みが行われたか | **行われる**（invalid として） | invalid でも書く（古い valid を残さない） |
| `isValid` | **false** | `isRunning() == false` |
| `sessionId` | **0** | invalid の書き込み |
| `publicationSequence` | 手順 4 の publish の seq | 前進する |
| 古い `sessionId` が残っているか | **残っていない** | 4 要素をまとめて書き換える |

#### ケース V3: shutdown 後は invalid（r2.2 の A を維持）

**手順**

1. V1 で `isValid == true` を作り、`healthySnapshotEpoch()` を `E0` として記録する。
2. `shutdownHealthySnapshotPipeline()` を呼ぶ。
3. 戻り値と、`learnerSnapshotMutex_` 下の `lastKnownGoodNoiseShaper_` を読む。
4. `notifyHealthyPublication(2)` を呼ぶ。
5. worker がいた場合、その処理後に再度読む。

**期待結果（V3）**

| 項目 | 期待値 | 根拠 |
|---|---|---|
| 手順 2 の戻り値 | `Stopped` または `DetachedRunning` | 設計 §2.5.6 |
| 手順 2 直後の `healthySnapshotEpoch()` | `E0 + 1` | 停止が世代を進める |
| 手順 3 の `isValid` | **false** | `publishInvalidSnapshotOnShutdown()` |
| 手順 3 の `sessionId` | 0 | 同上 |
| 手順 4 の戻り値 | **false** | `slot().stopAccepting()` 済み |
| 手順 5 の `isValid` | false（変化しない） | 停止後の要求は受理されない |
| 手順 5 の `publicationSequence` | 手順 3 と同じ | 上書きされない |

#### ケース V4: 古い worker の遅延完了で valid に戻せない（r2.3 で追加）

**手順**

1. worker A を起動し、`WorkerId` を記録する（`idA`）。
2. worker A の `publishHealthySnapshot` を seam で保留する（`learnerSnapshotMutex_` の
   手前で待たせる）。
3. `shutdownHealthySnapshotPipeline()` を呼ぶ（T3 で待たされる）。
4. `healthySnapshotWorkerId_` を無効化したことを確認する。
5. 新しい worker B を起動する（`idB`。`idA != idB`）。
6. seam を解除し、worker A を完了させる。
7. `lastKnownGoodNoiseShaper_` を読む。

**期待結果（V4）**

| 項目 | 期待値 |
|---|---|
| `idA != idB` | true（ID は再利用しない） |
| worker A の書き込み | **行われない**（epoch 不一致または ID 不一致） |
| `isValid` | worker B の書き込み結果のみ |
| `publicationSequence` | worker A の seq に後退しない |
| `abandonedObjectCount` / `reapedObjectCount` | A の回収が記録される |

#### ケース V5: 2 回目の epoch 確認直後に shutdown（r2.3 で追加。Owner 指示 §3.3）

**このケースが r2.2 の線形化点の穴を突く。**

**手順**

1. worker を起動する。
2. `publishHealthySnapshot` の中の「epoch を読み直した直後・書き込みの直前」に
   1 回だけ待たせる seam を有効にする（`learnerSnapshotMutex_` の**内側**）。
3. worker が seam に到達したことを確認する。
4. 別スレッドから `shutdownHealthySnapshotPipeline()` を呼ぶ。
5. seam を解除する。
6. `lastKnownGoodNoiseShaper_` を読む。

**期待結果（V5）**

| 項目 | 期待値 | 根拠 |
|---|---|---|
| `publishHealthySnapshot` の戻り値 | **false** | epoch 不一致（設計 §3.9.3 の (a)） |
| 書き込みが行われたか | **行われない** | (a) と (e) が同じ臨界区間 |
| `isValid` | false（shutdown の invalid 書き込みのまま） | §3.9.3 の契約 3 |
| `publicationSequence` | shutdown の invalid 書き込みの値 | 巻き戻らない |

**r2.2 の方式（epoch を前後 2 回読む）では、この手順で書き込みが起きた。**
2 回目の確認が済んだ後に shutdown が入ると、epoch を進めても書き込みは止まらない。
r2.3 は (a) と (e) を同じ mutex 区間に入れたため、止まる。

#### ケース B: `sessionMutex` 保持中の shutdown がデッドロックしない（r2.3 で手順を変更）

r2.2 の B は「`sessionMutex` を保持したまま shutdown を呼ぶ」手順であり、
相互待ちになった。r2.3 は**保持したまま呼ばないこと**を検査する。

**手順（3 スレッド構成）**

1. スレッド S1 が `sessionMutex`（本作業ツリーの `NoiseShaperLearner` のセッション
   ロック）を保持し、`loadLearnedState` 相当の I/O を模した待ちを作る（seam）。
2. スレッド S2（worker）が `publishHealthySnapshot` に入り、`learnerSnapshotMutex_`
   を取った後、`captureLearnedStateSnapshot` の中でセッションロックを待つ。
3. スレッド S3（shutdown）が `shutdownHealthySnapshotPipeline()` を呼び、
   `detach()` で in-flight 0 を待つ。
4. S1 の seam を解除する（セッションロックが解放される）。
5. S2 が完了し、S3 の `detach()` が戻る。

**期待結果（B）**

| 項目 | 期待値 | 根拠 |
|---|---|---|
| S3 の `detach()` | 戻る（上限なし。S1 の解除後） | T3 に上限を置かない（設計 §2.5.6） |
| S3 が `sessionMutex` を取ったか | **0 回**（seam でカウント） | ロック順序（設計 §4.5.2） |
| S3 が `learnerSnapshotMutex_` を取ったか | **0 回** | 同上 |
| 相互待ちの検出 | 無し（タイムアウトで FAIL にしない。完了を待つ） | 循環しない |
| S2 の書き込み | epoch 不一致で行われない | 手順 3 で epoch が進む |
| `isValid` | false | 同上 |

**タイムアウトで判定しない理由**: T3 に上限が無いため、「N 秒で戻らなければ FAIL」は
設計違反の検査になる。代わりに「S1 の解除後に戻る」ことを検査し、戻らない場合は
テスト基盤のハングとして扱う（`--timeout` で打ち切る）。

**注意**: 手順 1 の「`sessionMutex` を保持したまま shutdown を呼ぶ」は
**設計違反**であり、検査しない。呼ぶと相互待ちになることを設計 §2.5.6 に書いた。

#### 合格条件

- V1 の 5 項目、V2 の 6 項目、V3 の 7 項目、V4 の 5 項目、V5 の 4 項目、
  B の 6 項目が一致する。
- V1〜V5 と B をそれぞれ独立したケースとして実行する（同じプロセスで連続実行しない）。
- V2 と V5 を必ず含める（r2.2 で抜けていたケース）。

#### FAIL 条件

- V1 で `isValid` が false（学習中なのに invalid）。
- V2 で `isValid` が true（停止後に古い valid を再公開した）。
- V2 で `sessionId` が 0 でない（古い session が残った）。
- V3 の手順 4 で `notifyHealthyPublication` が true（停止後の受理）。
- V3 の手順 5 で `publicationSequence` が進む。
- V4 で古い worker A の書き込みが行われる。
- V4 で `idA == idB`（ID が再利用された）。
- V5 で `publishHealthySnapshot` が true を返す（epoch 確認と書き込みが分離している）。
- V5 で書き込みが行われる。
- B で S3 が `sessionMutex` または `learnerSnapshotMutex_` を取る。
- B で S1 の解除後に `detach()` が戻らない（循環している）。

#### 保証範囲

- V1〜V5 と B は本作業ツリーの実装を前提にする（冒頭の「前提の明示」）。
- 正規ツリーで実行する場合は、`currentSession_`・`captureLearnedStateSnapshot`・
  `sessionMutex` を持つ実装へ更新してから行う。**更新前に「正規ツリーで PASS」と
  書かない。**
- V4 の seam と V5 の seam はテスト専用であり、製品には残さない（§4.1）。
- 本 RB は Learner の内部状態を変更しない。`stopLearning()` の呼び出しは V2 だけで行う。

### 2.9 RB-51: Bootstrap が通知しない

**目的**: 起動時の同期 publish が Producer 通知の経路に入らないことを固定する。
r1 は「1 件でも現れたら FAIL」とだけ書き、何を数えるかが曖昧だった。

**手順（構造検査）**

1. `AudioEngine.Init.cpp` を読む。
2. `notifyHealthyPublication` の参照が 0 件であることを確認する。
3. `onPublishCommitted` の参照が 0 件であることを確認する。
4. `worldAuthority_.publish(` の呼び出しが 1 件存在することを確認する
   （Bootstrap の経路自体が消えていないことの確認）。
5. `RuntimePublicationOrchestrator.cpp` の `notifyHealthyPublication` の呼び出しが
   1 件であることを確認する。

**期待結果**

| チェック | 期待値 |
|---|---|
| `engineInit` の `notifyHealthyPublication` | 0 |
| `engineInit` の `onPublishCommitted` | 0 |
| `engineInit` の `worldAuthority_.publish(` | 1 |
| `orchestratorCpp` の `notifyHealthyPublication` | 1 |

**合格条件**

- 4 項目が一致する。
- 手順 4 が 1 件であること（0 件なら Bootstrap が消えており、別の欠陥である）。

**FAIL 条件**

- 手順 2 または 3 が 0 でない。
- 手順 4 が 0（Bootstrap の publish が無い）または 2 以上（二重 publish）。
- 手順 5 が 1 でない。

**保証範囲**

- ソーステキストの検査であり、実行時の経路を証明しない。実行時の Bootstrap は
  RB-47 の前提（engine を prepare しない）で回避している。

### 2.10 RB-52: worker が CoordinatorLoop / Message Thread を止めない

**目的**: 取得を別スレッドへ出した結果、CoordinatorLoop と Message Thread の
実行時間が伸びないことを計測で確認する。

**手順**

1. エンジンを起動し、学習を有効にする。
2. 10 秒間、publish を 1 秒間隔で 10 回発生させる。
3. `runCoordinatorPhase` の 1 回あたりの実行時間を測る。
4. `timerCallback` の 1 回あたりの実行時間を測る。
5. 10 秒間の最大値を記録する。
6. 同じ計測を、worker を止めた状態でも 1 回行う（比較の基準）。

**計測点**

| 計測 | 方法 | 追加実装 |
|---|---|---|
| `runCoordinatorPhase` | 関数の入口と出口で `steady_clock` を読み、差を記録 | 計測専用の atomic（`CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS` の内側） |
| `timerCallback` | 既存の `s_timerExecStartMs` と末尾の差分（`AudioEngine.Timer.cpp:1177-1180`、`:2340-2371`） | **不要**（既存） |

`runCoordinatorPhase` の計測点は r1 では「既存の計測点を使う」と書いたが、
実測したところ `runCoordinatorPhase` 全体の実行時間を記録する点は無かった
（`coordinatorPhaseTick_` は回数のみ、`diagPhaseMutex_` の待ちは別）。
したがって計測用の atomic を 1 つ足す。診断ガードの内側に置く。

**上限（測定前に固定する）**

| 計測 | 上限 | 根拠 |
|---|---|---|
| `runCoordinatorPhase` の最大実行時間 | **20 ms** | 1 ms 周期の 20 周分。Receipt 待ちの上限が 250 ms なので、1 回の遅延が待ち時間の 8% を超えない。既存の診断ロックの予算 100 ms より厳しい。**CoordinatorLoop の 1 フェーズであり、worker の取得（`T_fetch`）は含まない** |
| `timerCallback` の最大実行時間 | **50 ms** | **Message Thread の 1 周期**の対象値。周期 100 ms（`AudioEngine.Init.cpp:131` の `startTimer(100)`）の半分。残り 50 ms を他のメッセージ処理に残す。**worker のポーリング周期 50 ms とは別物である**（設計 §2.4.4） |

**記録項目（r2.3 で追加。Owner 指示 §4 の 10）**

実行時間だけでは「どこで待ったか」が分からない。次の 4 つを別に記録する。

| 記録 | 対象 | 意味 |
|---|---|---|
| `runCoordinatorPhase` の実行時間 | 入口から出口まで | 上限 20 ms の判定に使う |
| **`notifyHealthyPublication` の実待ち時間** | `slot().request()` の mutex 待ち | worker が slot を長く保持していないかを見る |
| **`notifyHealthyPublication` の保持時間** | slot の mutex を保持した時間 | 1 publish あたりの slot 更新コスト |
| `timerCallback` の実行時間 | 既存の計測点 | 上限 50 ms の判定に使う |

**「実待ち時間」と「保持時間」を分ける理由**: 両方が大きいと「slot が重い」、
待ちだけ大きいと「他のスレッドが長く保持している」、保持だけ大きいと
「自分の処理が重い」と切り分けられる。1 つの数値では区別できない。

**合格条件**

- `runCoordinatorPhase` の最大値が 20 ms 以下。
- `timerCallback` の最大値が 50 ms 以下。
- worker を止めた基準計測と比べて、`runCoordinatorPhase` の最大値の増加が
  5 ms 以内。
- **`notifyHealthyPublication` の実待ち時間の最大値が 1 ms 未満**
  （CoordinatorLoop の 1 周期。slot の mutex は数命令の臨界区間であり、
  1 ms を超える待ちは設計違反）。

**FAIL 条件**

- 上限を 1 回でも超えた。
- 基準計測に対して 5 ms を超えて増えた（worker が CoordinatorLoop の時間を
  奪っている）。
- 計測中に publish が 10 回未満しか発生しなかった（測定条件が成立していない。
  これは FAIL ではなく「測定不成立」として記録し、再測定する）。

**保証範囲**

- この検査は「観測した範囲で上限を超えない」ことを示す。すべての環境で
  保証するものではない。
- 上限 20 ms / 50 ms は**測定前に固定した**。測定後に都合よく動かさない。
  動かす必要が出たら、変更前の値と変更理由を別の記録に残す。
- 負荷は 10 秒間で 10 回の publish である。実際の運用より軽い可能性がある。
  高負荷時の値は別途測る。
- 計測は Release ビルドで行う。Debug は診断コードで遅くなる。

## 3. 新規 RB-53〜RB-58（r2 で追加。r2.3 で RB-54・RB-55・RB-56 を改訂）

### 3.1 一覧

| ID | 目的 | 種別 | 対象 |
|---|---|---|---|
| RB-53 | Receipt が成功・失敗の双方で 1 回だけ | runtime + 構造 | `executePublish` の末尾 |
| RB-54 | Receipt と commit 進捗が独立 | runtime | `onPublishProcessed` / `onPublishCommitted` |
| RB-55 | Failure Signal の複数 Producer 競合 | runtime（2 スレッド） | `postRecoveryFailureSignal` / `adjudicate` |
| RB-56 | worker の停止・join と寿命保証 | pure + 構造 + runtime | 停止順序と Learner 破棄 |
| RB-57 | `Faulted` の回復（連続失敗と分離） | runtime | `commit()` の再遷移 |
| RB-58 | Owner 取得失敗と commit 失敗の区別 | runtime + 構造 | 3 状態の分離 |

### 3.2 RB-53: Receipt は成功・失敗の双方で 1 回だけ

**目的**: `onPublishProcessed` へ移したことにより、Receipt が二重にも欠落にも
ならないことを固定する。

**手順（構造検査）**

1. `RuntimePublishExecutor.h` の `executePublish` 本体を抽出する。
2. `onPublishProcessed` の呼び出しが 2 件であることを確認する
   （成功分岐と失敗分岐に 1 件ずつ）。
3. `onPublishCommitted` と `onPublishCommitFailed` の本体に
   `notifyPublishReceipt` と `onPublishProcessed` が無いことを確認する。

**手順（runtime）**

1. commit が成功する publish を 1 回投入し、`waitForPublishReceipt(seq, 250)` を待つ。
2. commit が失敗する publish を 1 回投入し、同じく待つ。
3. `PublishReceiptWaiter` の完了回数を観測カウンタで読む。

**期待結果**

| 経路 | Receipt の完了 | 完了回数 |
|---|---|---|
| commit 成功 | 250 ms 以内に true | 1 |
| commit 失敗 | 250 ms 以内に true | 1 |

**合格条件**

- 両方の経路で Receipt が完了する。
- 各経路の完了回数が 1 である。
- 構造検査の 3 項目が一致する。

**FAIL 条件**

- 失敗経路で Receipt が完了しない（250 ms で false）。
- どちらかの経路で完了回数が 0 または 2。
- `onPublishCommitted` か `onPublishCommitFailed` が Receipt を送っている。

**保証範囲**

- `complete()` は watermark の最大値更新なので、2 回呼ばれても観測が変わらない。
  回数はテスト専用のフックで数える。フックは `CONVOPEQ_C09S7_PRODUCER_TEST` の
  内側に置き、製品には残さない。

### 3.3 RB-54: Receipt と commit 進捗が独立

**目的**: Receipt が commit していない publish で completed を進めないこと、
commit 進捗が Receipt の完了に依存しないことを固定する。

**手順（A: 失敗経路で commit 進捗が動かない）**

1. `m_lastObservedSequence` と `m_lastProgressTimestampUs` の初期値を読む。
2. commit が失敗する publish を投入する。
3. Receipt の完了を待つ。
4. 2 つの値を再度読む。

**手順（B: 成功経路で両方が動く）**

1. commit が成功する publish を投入する。
2. Receipt を待たずに 2 つの値を読む（Receipt の前後で読む）。
3. Receipt の完了後にもう一度読む。

**期待結果**

| 検査 | 期待値 |
|---|---|
| A の `m_lastObservedSequence` | 変化なし |
| A の `m_lastProgressTimestampUs` | 変化なし |
| A の Receipt | 完了する |
| B の `m_lastObservedSequence` | 投入した seq になる |
| B の `m_lastProgressTimestampUs` | 増える |
| B の Receipt 前後 | 値が同じ（Receipt が進捗を書かない） |

**合格条件**

- 6 項目が一致する。

**FAIL 条件**

- A で `m_lastObservedSequence` が進んだ（Receipt と進捗が同居している）。
- A で Receipt が完了しない。
- B の Receipt 前後で `m_lastProgressTimestampUs` が変わった（順序が逆）。

**手順（C: `Published` の解決点が 1 か所であること。r2.3 で追加。Owner 指示 §3.4）**

1. 正規ツリーの `src/` を走査し、`RecoveryOutcome::Published` の出現を数える。
2. それぞれの出現が、次のどれに属するかを分類する。
   - `onPublishCommitted`（`RuntimePublicationOrchestrator.cpp`）
   - `trySubmitImpl` の enqueue 成功直後（`:353`）
   - その他（テスト・初期化・診断）
3. `src/tests/` を除いた製品コードで、`Published` を渡す呼び出しが
   `onPublishCommitted` の中の 1 件だけであることを確認する。
4. `trySubmitImpl` の `:353` に `Published` が無いことを確認する。

**期待結果（C）**

| 項目 | 期待値 | 根拠 |
|---|---|---|
| 製品コードの `Published` の出現 | **1 件**（`onPublishCommitted`） | 設計 §3.4.2 (c) |
| `trySubmitImpl` の enqueue 成功直後 | **0 件** | 設計 §3.4.2 (b) |
| テストコードの出現 | 制限しない | 検査用の直接呼び出しは残る |

**C が無いと何が起きるか**: `trySubmitImpl:353` の `Published` が復活しても、
A・B の検査は通る。A は `onPublishCommitted` の失敗経路を見ており、
`:353` は admission が通った経路で別に走るためである。r2.2 はこの検査を持たず、
`:353` を見落とした。

**保証範囲**

- B の「Receipt 前後で値が同じ」は、`onPublishCommitted` が
  `onPublishProcessed` より先に呼ばれる実装順序に依存する。順序を変えたら
  この検査も変える。
- `m_lastObservedSequence` は `updateProgressObservation()` が Timer からも
  更新する。テストでは Timer を止めて測る。
- C は構造検査であり、実行時の呼び出し回数は見ない。実行時の検査は
  RB-44 の S2（`onPublishCommitted` の呼び出し 0 回）が担う。

### 3.4 RB-55: Failure Signal の複数 Producer 競合

**目的**: `postRecoveryFailureSignal` を複数のスレッドから呼んだときに、
signal が失われない・二重に数えない・終端済みの obligation に届かないことを固定する。
**CAS を使っていることを安全の根拠にしない。** 観測できる振る舞いで確かめる。

**r2 の欠陥（P2）**: C1/C4 の期待値を「`pending == 2`、1 になる場合は裁定に
先を越された場合であり、どちらも合格」と書いた。1 を合格にすると、
「片方の signal が消えた」場合と「裁定が先に走った」場合を区別できない。
adjudication を回さない手順で 1 が観測されたら、それは signal の喪失である。

**r2.1 の方式**: 競合を種類ごとに分け、adjudication の有無を手順で固定する。

**競合の一覧**

| # | 競合 | 手順で adjudication を回すか | 主に何を見るか |
|---|---|---|---|
| C1 | 同時発行 | 回さない | signal の喪失が無いこと（`pending == 2`） |
| C2 | 発行と裁定 | 回す（明示） | 裁定が先か発行が先かの 2 結果を区別 |
| C3 | 発行と終端 | 回さない（終端は明示） | 終端済みに届かないこと |
| C4 | 重複発行 | 回さない | 2 経路の signal が両方数えられること（`pending == 2`） |
| C5 | 取りこぼし（slot 再利用） | 回さない | 古い id の signal が再利用先に届かないこと |
| C6 | 終端化の競合 | 回さない（終端 2 本） | `liveCount` が 2 減らないこと |
| C7 | CAS 上限 | 回さない | 上限超過の signal が捨てられ、`pending` が増えないこと |

**手順（C1: 同時発行・adjudication なし）**

1. obligation を Live にする（`pending = 0`、`adjudicated = 0`）。
2. 2 スレッドから同じ id で `postRecoveryFailureSignal` を 1 回ずつ同時に呼ぶ。
   裁定は**駆動しない**。
3. 両方が戻るまで待つ。
4. `peekLifecycleForTest(id)` を読む。

**期待結果（C1）**

| 項目 | 期待値 |
|---|---|
| `pending` | **2** |
| `adjudicated` | 0 |
| `state` | Live |
| `recoveryFailureSignalSaturatedCount` | 0 |
| `recoveryFailureSignalDroppedTerminalCount` | 0 |
| `recoveryFailureSignalDroppedStaleCount` | 0 |

`pending == 1` は FAIL である。裁定を回していないので、1 になる原因は
「片方の signal が消えた」以外に無い。

**手順（C4: 重複発行・adjudication なし）**

1. obligation を Live にする。
2. 経路 A（`onPublishCommitFailed` 相当）から signal を 1 回、経路 B
   （`trySubmitImpl` 失敗相当）から signal を 1 回、順に呼ぶ。
3. `peekLifecycleForTest(id)` を読む。

**期待結果（C4）**

| 項目 | 期待値 |
|---|---|
| `pending` | **2**（C1 と同じ値に統一する） |
| `adjudicated` | 0 |
| `state` | Live |

C1 と C4 を同じ `pending == 2` にする理由は、どちらも「2 つの発行が両方数えられた」
ことを示す検査であり、期待値を変える理由が無いためである。

**手順（C2: 発行と裁定の競合。競合の検証はここに集約する）**

1. `pending = 3` / `adjudicated = 0` の状態を作る。
2. 次の 2 つを同時に走らせる。
   - 裁定スレッド: `adjudicateRecoveryFailureSignals()` を 1 回。
   - 発行スレッド: `postRecoveryFailureSignal(id)` を 1 回。
3. 両方が戻るまで待つ。
4. `state`、`liveCount`、`adjudicated`、`pending` を読む。

**期待結果（C2）**

終端後は `resolve()` が `pending` と `adjudicated` を 0 に戻す
（正規ツリー `ISRRuntimePublicationCoordinator.h:543-566`）。したがって
**累積 4 は終端直前で観測し、終端後は 0 を期待する。**

| 順序 | 終端直前の `adjudicated + pending` | 終端後の `pending` | 終端後の `adjudicated` | `state` | `liveCount` | `recoveryRetryExhaustedCount` |
|---|---|---|---|---|---|---|
| 発行が先（4 を観測して裁定） | 4 | **0** | **0** | ResolvedFailed | 1 減る | 1 |
| 裁定が先（3 を drain してから発行） | 4（3 drain 後 +1。終端しない） | 1 | 3 | Live | 不変 | 0 |

**終端直前の観測方法**

裁定スレッドが `resolve` に入る直前に `peekLifecycleForTest(id)` を読む必要がある。
テストでは次の順で行う。

1. `pending = 3` / `adjudicated = 0` の状態を作る。
2. 発行スレッドを先に完了させる（`pending = 4` / `adjudicated = 0`）。
   - この時点で `peekLifecycleForTest` を読み、`adjudicated + pending == 4` を確認する。
3. その後に裁定スレッドを 1 回走らせる。
4. 終端後の値を読む（`pending == 0`、`adjudicated == 0`）。

「同時」の 2 結果を確率的に待つのではなく、**発行を先に完了させてから裁定を
1 回走らせる**。この順序で「累積 4 を観測して裁定が終端する」経路を決定的に通せる。
逆順（裁定が先）の結果は、`pending = 3` で裁定だけを先に走らせて観測する。

| 逆順の手順 | 期待 |
|---|---|
| `pending = 3` で裁定を 1 回 | `adjudicated = 3`、`pending = 0`、`state = Live` |
| その後 signal を 1 回 | `pending = 1`、`adjudicated = 3` |
| さらに裁定を 1 回 | `adjudicated + pending = 4` で終端 → `pending = 0`、`adjudicated = 0`、`state = ResolvedFailed` |

**C2 の中心的な期待値は「終端遷移の前後で合計が保存されること」である。**

| 時点 | 合計 | 内訳 |
|---|---|---|
| 終端直前 | 4 | `adjudicated 3` + `pending 1` |
| 終端後 | 0 | `adjudicated 0` + `pending 0`（`resolve` の reset 契約） |

「終端後も `adjudicated == 4`」を期待してはならない。現行実装と矛盾する。

**手順（C3 / C6: 発行と終端の競合）**

1. obligation を Live にする。
2. 終端スレッドが `resolveRecoveryObligation(id, Failed)` を呼ぶ。
3. 同時に発行スレッドが `postRecoveryFailureSignal(id)` を呼ぶ。
4. 両方が戻るまで待つ。
5. `state`、`liveCount`、`recoveryFailureSignalDroppedTerminalCount` を読む。

**期待結果（C3 / C6）**

| 項目 | 期待値 |
|---|---|
| `state` | ResolvedFailed |
| `liveCount` | 投入前より 1 少ない（2 減らない） |
| `recoveryFailureSignalDroppedTerminalCount` | 0 または 1（発行が終端に勝ったか負けたかで決まる） |

**手順（C5: slot 再利用）**

1. obligation A を終端させ、slot を解放する。
2. 新しい obligation B を同じ slot に置く。
3. A の id で `postRecoveryFailureSignal` を呼ぶ。
4. B の `pending` を読む。

**期待結果（C5）**

| 項目 | 期待値 |
|---|---|
| B の `pending` | 0（A の signal が B に届かない） |
| `recoveryFailureSignalDroppedStaleCount` | 1 |

**手順（C7: CAS 上限。r2.1 で追加）**

`kMaxRecoverySignalCasRetries` を 1 に落としたテスト seam（§4.1）を使う。

1. obligation を Live にする（`pending = 0`）。
2. 1 スレッドが `postRecoveryFailureSignal` の中で CAS を保留する seam を有効にする
   （CAS の直前に 1 回だけ待たせる）。
3. 2 スレッドから同じ id で signal を 1 回ずつ同時に呼ぶ。
4. 両方が戻るまで待つ。
5. `pending` と `recoveryFailureSignalCasExhaustedCount` を読む。
6. `kMaxRecoverySignalCasRetries` を 8 に戻し、C1 と同じ 2 スレッド同時発行を
   100 標本行う。各呼び出しの直前と直後で `steady_clock` を読み、マイクロ秒を記録する。
   **測定条件は設計 §5.3.1 の 6 項目に従う。** 要点だけ再掲する。
   - obligation を**最終 slot（`kCapacity - 1`）**に置く（最悪ケース）。
   - CAS 回数は**成功を含む総試行回数**で数える。
   - `steady_clock` の分解能を先に測り、**1 マイクロ秒未満は 1 マイクロ秒に切り上げる**。
   - 最初の 10 標本は捨て、捨てた側の最大値も記録する。
   - **実待ち時間**（他スレッドの CAS を待った合計）と**保持時間**（自分が CAS を
     保持した合計）を別に記録する。

**期待結果（C7）**

| 項目 | 期待値 |
|---|---|
| `pending` | 1 または 2（CAS を取れた側だけが加算） |
| `recoveryFailureSignalCasExhaustedCount` | 1（上限で捨てた側が 1） |
| `state` | Live |
| `pending + casExhausted` | 2（signal が消えたわけではない） |
| 手順 6 の最大値 | **以下 20 マイクロ秒**（設計 §2.8.5 で測定前に固定） |
| 手順 6 の標本数 | 100（うち最初の 10 は捨てる） |
| 手順 6 の obligation の slot | `kCapacity - 1`（最終） |
| 手順 6 の CAS 回数 | 成功を含む総試行回数で数える |
| 手順 6 の記録 | 最大値・中央値・95 パーセンタイル・**捨てた 10 の最大値**・実待ち時間・保持時間 |

**合格条件**

- C1 で `pending == 2`、`adjudicated == 0`、`state == Live`。
- C4 で `pending == 2`。
- C2 で終端直前の `adjudicated + pending == 4`、終端後の `pending == 0` かつ
  `adjudicated == 0`。逆順では `adjudicated == 3` と `pending == 0` の状態を経る。
- C3/C6 で `liveCount` が 2 減らない。
- C5 で B の `pending` が 0。
- C7 で `pending + recoveryFailureSignalCasExhaustedCount == 2`。
- C7 の手順 6 で最大値 以下 20 マイクロ秒。超えたら FAIL（上限を動かさない）。
- C7 で「32 load + 8 CAS」で説明できない桁が出たら FAIL（設計 §0.1.8 の実装不可条件 1）。
- すべてのケースを 100 回繰り返し、同じ判定になる（確率的な破れが無い）。

**FAIL 条件**

- C1/C4 で `pending` が 1（signal が 1 つ消えた）。
- C2 で終端直前の合計が 3 または 5。
- C2 で終端後に `adjudicated != 0`（現行 `resolve()` の reset 契約に反する）。
- C3/C6 で `liveCount` が 2 減る、または減らない。
- C5 で B の `pending` が 1 以上になる（古い signal が再利用先へ届いた）。
- C7 で `pending + casExhausted` が 1（上限で捨てた signal が数えられていない）。
- C7 の手順 6 で最大値 > 20 マイクロ秒。
- C7 の手順 6 で 100 標本に満たない（測定不成立として再測定する。FAIL にはしない）。
- 100 回の反復で 1 回でも判定が変わる。

**保証範囲**

- 2 スレッドの同時呼び出しであり、3 本以上の競合は扱わない。
- 実装は full-word CAS を使うが、この検査は「CAS があるから安全」を根拠にしない。
  観測した振る舞いだけを根拠にする。
- 反復 100 回は interleaving の網羅ではない。「100 回で破れない」ことを示す。
- C7 の「CAS を保留する seam」はテスト専用であり、製品には残さない（§4.1）。
- 実行時間の上限（設計 §5.3 の計1）はこの RB では判定しない。計測だけ行い記録する。
- **100 標本の最大値は絶対保証ではない。** 「この条件で 100 回測った範囲では超えなかった」
  ことを示すだけであり、すべての実行で 20 マイクロ秒以下になることの証明ではない
  （設計 §2.8.5 (8)）。

### 3.5 RB-56: supervisor の 8 項目と shutdown（r2.3 で全面改訂）

**目的**: Owner 指摘 §3.1 の 8 項目と §4 の確認事項を、実行時の観測で固定する。

1. worker ごとの一意 ID（再利用しない）
2. 停止は対象を一意に指定する
3. timeout は終了確認まで保持する
4. 遅延回収の条件と主体が決まっている
5. 複数 Engine で相互干渉しない
6. Pipeline・Engine 関連データの寿命を保証する
7. 起動失敗を Running として公開しない
8. プロセス終了時の最終回収契約

#### 手順 A: 構造（8 項目のうち 1・2・4・7 を静的に見る）

| 検査 | 期待 |
|---|---|
| `AudioEngine` のメンバに `std::unique_ptr<HealthySnapshotWorker>` | 0 件 |
| `HealthySnapshotWorkerSupervisor` のメンバに `std::unique_ptr<HealthySnapshotWorker>` | 0 件（`Entry` の中に 1 件） |
| `supervisor.start` の戻り値の型 | `WorkerId` |
| `startThread()` の戻り値を確認しているか | している（`if (!raw->startThread()) return WorkerId{};`） |
| `startThread()` 成功後の `isThreadRunning()` 確認 | あり |
| `stopAndWait` の第 1 引数 | `WorkerId` |
| `reapCompleted()` が存在する | あり |
| `healthySnapshotPipeline_` の型 | `std::atomic<std::shared_ptr<...>>` |
| `healthySnapshotPipeline_` への `reset()` | 0 件（`exchange(nullptr)` を使う） |
| `shutdownHealthySnapshotPipeline` の中の `stopThread` | 0 件 |
| `shutdownHealthySnapshotPipeline` の中の `waitForThreadToExit` | 0 件（supervisor の中に 1 件） |
| `unique_ptr::release()` の出現 | プロセス終了の回収 1 件だけ |

**期待結果（A）**: 12 項目すべて一致。1 つでも不一致なら FAIL。

#### 手順 B: 受付停止と slot の収束

1. pipeline を起動し、`notifyHealthyPublication(5)` を 1 回呼ぶ（受理される）。
2. `slot().stopAccepting()` を呼ぶ。
3. `slot().request(6)` を呼ぶ（拒否される）。
4. `slot().tryTake(0, out)` を 2 回呼ぶ。

**期待結果（B）**

| 操作 | 期待値 |
|---|---|
| 手順 1 の戻り値 | true |
| 手順 3 の戻り値 | false |
| 手順 4（1 回目） | false（停止が `latest_` を 0 にした） |
| 手順 4（2 回目） | false |
| `droppedStopping` カウンタ | 1 |

#### 手順 C: 停止と取得の競合（1 項目 6）

1. `publishHealthySnapshot` が `learnerSnapshotMutex_` で待つ状態を作る（seam）。
2. worker が取得に入ったことを確認する。
3. `shutdownHealthySnapshotPipeline()` を呼ぶ。
4. seam を解除する。
5. `stopAndWait` の戻り値、`detach` の前後で `withOwner()` の戻り値、
   `healthySnapshotEpoch()` の変化を読む。

**期待結果（C）**

| 項目 | 期待値 |
|---|---|
| `stopAndWait` の `exitConfirmed` | true（2 秒以内に抜ける） |
| 取得した snapshot の公開 | epoch が変わっていなければ 1 回行われる |
| epoch が取得中に変わった場合 | 公開しない（破棄） |
| `detach()` 後の `withOwner()` | false |
| `detach()` 後の `AudioEngine` メンバ参照 | 0 回（seam でカウント） |
| `detach()` の完了 | S1 の解除後（上限を主張しない） |

#### 手順 D: 終了しない worker の adopt と遅延回収（項目 3・4・8）

**固定する条件**: worker の `run()` が `threadShouldExit()` を見ないループを
2 秒以上回る seam を有効にする。**この seam は製品に残さない。**

1. pipeline を起動し、`stopAndWait(id, 2000)` が `exitConfirmed == false` を返すことを
   確認する。
2. 戻り値と `isRegistered(id)`、`workerObjectAlive(id)` を読む。
3. `AudioEngine` のデストラクタまで実行する。
4. `workerObjectAlive(id)`、`adoptedObjectCount`、`reapedObjectCount`、
   `abandonedObjectCount` を読む。
5. seam を解除して worker を終了させる。
6. `reapCompleted()` を呼び、`reapedObjectCount` を読む。

**期待結果（D）**

| 項目 | 期待値 | 根拠 |
|---|---|---|
| 手順 1 の `exitConfirmed` | false（終了しなかった） | T2 の上限 2000 ms |
| 手順 2 の `isRegistered(id)` | **true**（entry が残る） | 項目 3: timeout は終了確認まで保持 |
| 手順 2 の `workerObjectAlive(id)` | true | 同上 |
| `AudioEngine` の破棄 | 完了する（クラッシュしない） | 項目 6 |
| 手順 4 の `reapedObjectCount` | **0**（engine が delete していない） | 項目 4 |
| 手順 4 の `workerObjectAlive(id)` | **true**（supervisor が保持） | 項目 4 |
| 手順 6 の `reapedObjectCount` | **1** | 項目 4 |
| 手順 6 の `workerObjectAlive(id)` | false | 項目 4 |

**「回収の起動に `start(nullptr)` を使わない」の検査**: 手順 6 は `reapCompleted()` を
呼ぶ。`start(nullptr)` を呼ばない。呼んだ場合は構造検査（A）で FAIL にする
（`supervisor.start(nullptr)` の出現 0 件）。

#### 手順 E: `~AudioEngine` の経路（破棄後の engine を参照しない）

1. engine を構築し、pipeline と worker を起動する（`releaseResources` を呼ばない）。
2. そのまま `~AudioEngine` を実行する。
3. **engine のメモリを参照しない。** 観測は supervisor のカウンタだけで行う。
4. `shutdownHealthySnapshotPipeline()` を、**別の engine インスタンスに対して**
   もう一度呼ぶ（同じ engine を参照しない）。

**期待結果（E）**

| 項目 | 期待値 |
|---|---|
| `~AudioEngine` の完了 | クラッシュしない |
| `detach` の呼び出し回数 | 1（`~AudioEngine` の経路で 1 回） |
| 破棄後の engine 参照 | **0 回**（seam でカウント。参照したら FAIL） |
| 別 engine の `shutdownHealthySnapshotPipeline()` | その engine の状態を返す（`NotStarted` など）。影響を受けない |

**r2.2 の E は「破棄後にもう一度 `shutdownHealthySnapshotPipeline()` を呼ぶ」手順で、
破棄済みの engine を参照していた。** r2.3 は参照しない形に変えた。

#### 手順 F: 8 項目の一括検査

| # | 項目 | 検査方法 |
|---|---|---|
| 1 | worker ごとの一意 ID | A（型）+ H（2 engine で ID が異なる） |
| 2 | 停止は対象を一意に指定 | H（片方だけ止まる） |
| 3 | timeout は終了確認まで保持 | D（entry が残る） |
| 4 | 遅延回収の条件と主体 | D（`reapCompleted` で回収） |
| 5 | 複数 Engine で相互干渉しない | H |
| 6 | Pipeline・Engine データの寿命 | C・E |
| 7 | 起動失敗を Running として公開しない | I |
| 8 | プロセス終了時の最終回収 | D・J |

#### 手順 G: 同時 shutdown と同時 request/stop（Owner 指示 §4 の 3）

**G1: shutdown の同時呼び出し**

1. engine を起動し、pipeline を `Running` にする。
2. 2 スレッドから同時に `shutdownHealthySnapshotPipeline()` を 1 回ずつ呼ぶ。
3. 両方の戻り値、`detach` の回数、`slot().isStopping()`、`healthySnapshotPipeline_.load()` を読む。

| 項目 | 期待値 |
|---|---|
| 2 つの戻り値 | どちらも `Stopped` か `DetachedRunning`。`Stopping` を返した側は無い |
| 2 つの戻り値 | 同一値である |
| `detach` の呼び出し回数 | 1 |
| `slot().isStopping()` | true |
| `healthySnapshotPipeline_.load()` | nullptr |
| 停止処理の実行回数（seam） | 1 |

**G2: request と stop の同時実行**

1. engine と worker を起動する。
2. スレッド A から `notifyHealthyPublication(seq)` を 1〜100 まで繰り返す。
   スレッド B から `shutdownHealthySnapshotPipeline()` を 1 回呼ぶ。同時に開始する。
3. 両方が戻るまで待つ。
4. 次を読む。

| 項目 | 期待値 |
|---|---|
| stop 完了後に slot が空 | `slot().tryTake(0, out) == false` |
| stop 完了後の request が拒否 | `slot().request(101) == false` |
| 競合 request が stop 完了後に残らない | `latest_ == 0`（`peekLatestForTest()`） |
| 重複 shutdown で停止完了状態が壊れない | G1 と同じ `Stopped` / `DetachedRunning` |
| 停止処理の実行回数 | 1 |

1,000 回繰り返して 1 回も破れないこと。

#### 手順 H: 複数 Engine で相互干渉しない（r2.3 で追加。項目 5）

1. 同じプロセスで `AudioEngine` を 2 つ構築する（`engine1`、`engine2`）。
2. 両方で `startHealthySnapshotPipeline()` を呼び、`WorkerId` を記録する（`id1`、`id2`）。
3. `id1 != id2` であることを確認する。
4. `engine1` の `shutdownHealthySnapshotPipeline()` を呼ぶ。
5. `engine2` の `workerObjectAlive(id2)` と `isRegistered(id2)` を読む。
6. `engine2` の pipeline で `notifyHealthyPublication(1)` を呼び、受理されることを確認する。
7. `engine2` の `shutdownHealthySnapshotPipeline()` を呼ぶ。

**期待結果（H）**

| 項目 | 期待値 |
|---|---|
| 手順 3 の `id1 != id2` | true |
| 手順 5 の `workerObjectAlive(id2)` | **true**（engine1 の停止で止まらない） |
| 手順 5 の `isRegistered(id2)` | true |
| 手順 6 の `notifyHealthyPublication` | true（engine2 は動いている） |
| 手順 7 の戻り値 | `Stopped` または `DetachedRunning` |
| `adoptedObjectCount` | 2（2 つの worker を adopt した） |
| `reapedObjectCount` | 2（両方回収した） |

**r2.2 は単一 worker 前提だったため、2 つ目の engine が起動すると 1 つ目を止めるか
起動を拒否するしかなかった。** r2.3 は ID ごとに独立するため、両方が動く。

#### 手順 I: 起動失敗を Running として公開しない（r2.3 で追加。項目 7）

1. `startThread()` が false を返す seam を有効にする。
2. `startHealthySnapshotPipeline()` を呼ぶ。
3. `snapshotPipelineState_`、`healthySnapshotPipeline_.load()`、
   `healthySnapshotWorkerId_.valid()` を読む。
4. 通常の起動に戻して、もう一度 `startHealthySnapshotPipeline()` を呼ぶ。

**期待結果（I）**

| 項目 | 期待値 |
|---|---|
| 手順 3 の `snapshotPipelineState_` | **`NotStarted`**（`Running` ではない） |
| 手順 3 の `healthySnapshotPipeline_.load()` | nullptr |
| 手順 3 の `healthySnapshotWorkerId_.valid()` | false |
| `adoptedObjectCount` | 0（entry を作っていない） |
| 手順 4 の状態 | `Running`（通常起動は成功する） |

#### 手順 J: プロセス終了時の最終回収（r2.3 で追加。項目 8）

**この手順は独立した実行ファイル（`C09S7WorkerShutdown`）で行う。**

1. engine を構築し、worker を起動する（`threadShouldExit()` を見ない seam を有効）。
2. `releaseResources` も `~AudioEngine` も呼ばずに、`main` から戻る
   （supervisor の static 破棄を走らせる）。
3. プロセスの終了コードと、ログに残した `abandonedObjectCount` / `reapedObjectCount` を読む。

**期待結果（J）**

| 項目 | 期待値 |
|---|---|
| プロセスの終了 | ハングしない（`kProcessExitWaitMs × entry 数` 以内） |
| 終了を確認できた entry | `reapedObjectCount` が増える |
| 終了を確認できなかった entry | `abandonedObjectCount` が増え、ログに残る |
| クラッシュ | しない（走行中 Thread を破棄しない） |

#### 合格条件

- A の 12 項目、B の 5 項目、C の 6 項目、D の 8 項目、E の 4 項目、
  F の 8 項目、G1 の 6 項目、G2 の 5 項目、H の 7 項目、I の 5 項目、
  J の 4 項目が一致する。
- D・E・J でクラッシュもリーク検出も無い。
- G2 を 1,000 回繰り返して同じ判定になる。

#### FAIL 条件

- A で engine が worker の `unique_ptr` を持つ。
- A で `healthySnapshotPipeline_` に `reset()` がある。
- A で `supervisor.start(nullptr)` がある。
- A で `unique_ptr::release()` がプロセス終了の 1 件以外にある。
- B の手順 4 が true（停止後も slot に値が残る）。
- C で `stopAndWait` が 2 秒を超える、または epoch が変わったのに公開される。
- D で entry が消える（timeout で破棄している）。
- D で dtor 直後に `reapedObjectCount` が 1（engine が delete した）。
- E で破棄後の engine を参照する。
- H で engine1 の停止により engine2 の worker が止まる。
- I で `Running` が公開される。
- J でハングする、またはクラッシュする。

#### 保証範囲

- A/C/I の「2 秒以内」は設計値であり、実時間の保証ではない。
- C の `detach()` に上限を置かない（設計 §2.5.6 の T3）。
- D・E・J はプロセスを終了させるため独立した target（`C09S7WorkerShutdown`）で実行する。
- D の「残留する確保」は、ASan のリークレポートではなく supervisor の
  adopt/reap/abandoned カウンタで判定する。
- G2 の「同時」は OS のスケジューラ次第であり、全 interleaving を網羅しない。
  1,000 回で破れないことを示す。
- F の 8 項目は設計 §2.5.4 の写しである。設計を変えたらこの表も直す。

### 3.6 RB-57: `Faulted` の回復（連続失敗と分離）

**目的**: `Faulted` が不可逆ではないことを固定し、**連続失敗テスト（RB-45）とは
別の検査**として扱う。r1 は `Faulted` を回復不能と書いており、この検査自体が
無かった。

**手順（A: 1 回の失敗から回復する）**

1. `sequenceId` を後退させた publish を 1 回投入し、`CoordinatorState::Faulted` に
   なることを確認する。
2. 正しい（直前より大きい）`sequenceId` で publish を 1 回投入する。
3. commit の成立を確認する。
4. `getState()` を読む。

**期待結果（A）**

| 項目 | 期待値 |
|---|---|
| 手順 1 の `getState()` | `Faulted` |
| 手順 3 の commit | 成立する（`committed == true`） |
| 手順 4 の `getState()` | `Ready` |
| 手順 3 の Healthy 通知 | 1 回 |
| 手順 3 の Receipt | 完了する |

**手順（B: 回復しない場合との区別）**

1. `sequenceId` を後退させた publish を 2 回投入する。
2. 2 回目の後に `getState()` を読む。

**期待結果（B）**

| 項目 | 期待値 |
|---|---|
| 2 回目の `committed` | false |
| `getState()` | `Faulted` |
| `postRecoveryFailureSignal` の呼び出し | 2 回（S2 の経路が 2 回動く） |

**手順（C: shutdown 後の `Faulted` は別物）**

`ShutdownScheduler::markShutdownComplete()` が drain 失敗時に `Faulted` を書く経路は、
A の「回復する `Faulted`」とは意味が違う。この経路を A の検査に混ぜない。
C は shutdown の異常終了を見る検査であり、本 RB の対象外とする（設計 §1.3）。

**合格条件**

- A の 5 項目が一致する。
- B の 3 項目が一致する。
- A と B を別のケースとして実行し、片方の PASS をもう片方の根拠にしない。

**FAIL 条件**

- A で `getState()` が `Ready` に戻らない（不可逆として実装している）。
- A で commit が成立しない（回復経路が無い）。
- B で 1 回目に `ResolvedFailed` になる（`Faulted` を早期終端に使っている）。

**保証範囲**

- A の回復は、`commit()` が `Ready` を書く経路（`:135`）に依存する。
  この経路を消す変更が入れば A は FAIL する。それが目的である。
- `Faulted` の原因は単調性違反に限定している。境界や null world による
  `Faulted` は別の入力であり、本 RB では扱わない。

### 3.7 RB-58: Owner 取得失敗と commit 失敗の区別（r2.3 でも維持）

**目的**: `hasOwner == false` と `committed == false` を同じ扱いにしないこと、
および **`executePublish` に fallback が無いこと**を固定する。

#### 手順（A: 3 状態の分離・構造）

1. `RuntimePublishExecutor.h` の `executePublish` を読む。
2. `publishInvoked` と `publishCommitted` の宣言が `if (hasOwner)` の外にあることを
   確認する。
3. `committed` の宣言が `if (hasOwner)` の内側にあり、外から参照されていないことを
   確認する。
4. `cause` の決定が `hasOwner` で分岐していることを確認する。

**期待結果（A）**: 4 項目が一致する。

**FAIL 条件（A）**: `committed` を `if (hasOwner)` の外から参照している。

#### 手順（B: 振る舞いの区別）

1. S1（Owner 不在）と S2（commit 不成立）を 1 回ずつ作る。
2. 各経路で `onPublishCommitFailed` の `cause` を記録する。
3. 各経路で DSP 遷移の呼び出し回数を記録する。
4. 各経路で Receipt と `postRecoveryFailureSignal` の回数を記録する。

**期待結果（B）**

| 項目 | S1 | S2 |
|---|---|---|
| `cause` | `OwnerUnavailable` | `CommitRejected` |
| DSP 遷移 | 0 | 0 |
| Receipt | 1 | 1 |
| `postRecoveryFailureSignal`（id != 0 のとき） | 1 | 1 |

**FAIL 条件（B）**: S1 と S2 の `cause` が同じ、または S1 で DSP 遷移が起きる。

#### 手順（C: fallback が存在しないこと。P1-3 の r2.3 版）

r2.1 は「fallback を維持し、S1 のまま扱う」ことを検査した。r2.2 は fallback を
削除するため、**存在しないことを検査する**（設計 §3.8.3）。

1. `RuntimePublishExecutor.h` の `executePublish` を読む。
2. 次が 0 件であることを確認する。
   - `registry().lookup`
   - `p.newWorld`
   - `intent.payload.publish.newWorld`

**期待結果（C）**

| 検査 | 期待値 | 理由 |
|---|---|---|
| `executePublish` 内の `registry().lookup` | 0 件 | fallback を削除した（設計 §3.8.3） |
| `executePublish` 内の `p.newWorld` | 0 件 | 同上 |
| `executePublish` 内の `newWorld` の代入元 | `owner.get()` だけ | 所有権は owner のみ |
| `hasOwner == false` のときの `newWorld` 参照 | 0 件 | S1 では参照しない |
| `unregister(seqId)` | 1 件 | registry の後始末は残る |

**補足**: `PendingPublishRegistry::lookup` 自体は残る（`ISRSoakTests` が
registry の単体契約として使う）。消えるのは `executePublish` からの呼び出しだけである。
この区別を検査に含めるため、`RuntimeWorldAuthority.h` の `lookup` 定義の存在は
確認しない。

**手順（D: 所有権回収の契約。構造）**

1. `AudioEngine.h` の `enqueueRuntimePublicationFireAndForget` を読む。
2. `ownerChannel().enqueue` が失敗した分岐で `take` による取り戻しがあることを
   確認する。
3. `enqueuePublicationIntent` が失敗した分岐でも同じ取り戻しがあることを確認する。
4. `OwnerChannel::take` が key 不一致で slot を drain しないことを確認する
   （`OwnerChannel.h`）。

**期待結果（D）**

| 検査 | 期待値 |
|---|---|
| enqueue 失敗時の `take` | 1 件以上（`CallerDestroy` を返す経路） |
| intent queue full 時の `take` | 1 件以上 |
| `take` の key 不一致の扱い | `continue`（drain しない） |
| `drainAllNonRt` の呼び出し | `ReleaseResources.cpp` に 1 件以上 |

**合格条件**

- A の 4 項目、B の 4 項目、C の 5 項目、D の 4 項目が一致する。

**FAIL 条件**

- A で `committed` がスコープ外参照。
- B で S1 と S2 の `cause` が同じ。
- C で `executePublish` に `lookup` または `p.newWorld` が残る。
- D で取り戻しの `take` が 0 件。

**保証範囲**

- C の「0 件」はソーステキストの検査である。`executePublish` の外
  （`enqueueRuntimePublicationFireAndForget`）で `newWorld` を設定するのは
  正常であり、検査対象外とする。
- S1 の再現は seam による人工的な経路である。
- D は所有権の回収責任が「enqueue 側」と「OwnerChannel の drain」に分かれることを
  固定する。実際の解放タイミングは RB-56 の範囲ではない。

## 4. テスト用 seam の設計

### 4.1 commit 失敗を強制する seam

```cpp
#if defined(CONVOPEQ_C09S7_PRODUCER_TEST)
// テスト専用: 次の publish の sequenceId を意図的に後退させる。
// monotonicity violation を起こし、CoordinatorState::Faulted にする。
void setNextPublicationSequenceForTest(convo::isr::PublicationSequenceId seq) noexcept;

// テスト専用: 次の take で OwnerChannel の key を 1 つずらす。
// hasOwner == false を作る。
void skewNextOwnerChannelKeyForTest() noexcept;

// テスト専用: Receipt の完了回数を数える。
std::uint64_t publishReceiptCompletionCountForTest() noexcept;

// テスト専用: Learner の破棄回数を数える。
std::uint64_t learnerDestroyCountForTest() noexcept;

// テスト専用: 破棄後の engine への参照回数を数える（RB-56 E）。
std::atomic<std::uint64_t>& engineReferenceAfterDestroyCountForTest() noexcept;

// テスト専用: worker の run() を「終了要求を無視する」ループに差し替える（RB-56 D・J）。
void setWorkerIgnoreExitRequestForTest(bool ignore) noexcept;

// テスト専用: startThread() を失敗させる（RB-56 I。§2.5.4 項目 7）。
void setWorkerStartFailureForTest(bool fail) noexcept;

// テスト専用: publishHealthySnapshot の「epoch を読み直した直後・書き込みの直前」で
//   1 回だけ待たせる（RB-50 V5）。
void setHealthySnapshotPauseAfterEpochCheckForTest(bool pause) noexcept;

// テスト専用: publishHealthySnapshot の learnerSnapshotMutex_ 取得の手前で待たせる
//   （RB-50 V4・RB-56 C）。
void setHealthySnapshotPauseBeforeLockForTest(bool pause) noexcept;

// テスト専用: sessionMutex を外部から保持する（RB-50 B の 3 スレッド構成）。
void holdSessionMutexForTest(bool hold) noexcept;

// テスト専用: supervisor の実行回数を数える（RB-56 G1）。
std::uint64_t supervisoryStopRunCountForTest() noexcept;

// テスト専用: shutdown の実行回数を数える（RB-56 G1/G2）。
std::uint64_t snapshotShutdownRunCountForTest() noexcept;

// テスト専用: `sessionMutex` の保持区間の内訳（RB-50 B / 設計 計4）。
struct SessionMutexTimingForTest { std::uint64_t totalUs; std::uint64_t xmlIoUs; };
SessionMutexTimingForTest sessionMutexTimingForTest() noexcept;
#endif
```

**要件**

| 要件 | 対応 |
|---|---|
| テスト専用であること | `CONVOPEQ_C09S7_PRODUCER_TEST` ガード |
| 製品に残さないこと | ガード外では宣言も定義も無い。RB-31 と同じ方式で検査 |
| 製品の動作を変えないこと | ガード外では関数自体が存在しない |
| テスト後に戻せること | 状態は次の publish で自然に戻る（§RB-57） |

`CMakeLists.txt` の `AudioEngineHarness` に
`CONVOPEQ_C09S7_PRODUCER_TEST=1` を追加する（`CONVOPEQ_C09S7_ROLLBACK_TEST=1` と
同じ場所、`:3166` の近く）。

**`HealthySnapshotWorkerSupervisor` は製品コードである。** テスト用の
`workerObjectAlive` / `adoptedObjectCount` / `reapedObjectCount` は
`CONVOPEQ_C09S7_PRODUCER_TEST` の外にも置く（診断用の読み取り専用 API として
常設する）。RB-56 D の adopt/reap を製品コードの分岐なしで観測するためである。

### 4.2 `HealthyPublicationSlot` と `HealthySnapshotPipeline` の純粋化

`HealthyPublicationSlot` は `AudioEngine` に依存しない純粋クラスとして
`src/audioengine/HealthyPublicationSlot.h` に置く。依存は `std::mutex`・
`std::atomic` と `SequenceArithmetic.h` の `isAfter` だけである。エンジンも
スレッドも起動せずに RB-46 と RB-56 B の slot 部分を実行できる。

`HealthySnapshotPipeline` は `src/audioengine/HealthySnapshotPipeline.h` に置く。
`AudioEngine*` を前方宣言で受け、`attach` / `detach` / `withOwner` だけを持つ。
依存は `std::mutex`・`std::condition_variable`・`std::shared_ptr` である。
RB-56 D は「`withOwner` が false になること」を engine 抜きで検査できる。
`HealthyPublicationSlot` を値で持つ。

r2 は `HealthyPublicationSlot` だけを純粋化し、worker が `AudioEngine&` を持つ形
だった。pipeline を分離したことで、RB-56 の D（engine の破棄可否）を
engine の実物を使わずに検査できるようになった。

### 4.3 worker の観測点

| 観測点 | 用途 | 追加 |
|---|---|---|
| `timerCallback` の実行時間 | RB-52 | 既存（`AudioEngine.Timer.cpp:1177-1180`、`:2340-2371`） |
| `runCoordinatorPhase` の実行時間 | RB-52 | **追加**（診断ガードの内側に atomic 1 個） |
| Receipt の完了回数 | RB-53 | 追加（テストフック） |
| Learner の破棄回数 | RB-56 D/E | 追加（テストフック） |
| `detach` の呼び出し回数 | RB-56 D/E | 追加（テストフック） |
| `withOwner` の false 返却回数 | RB-56 C/D | 追加（テストフック） |
| 再試行 publish の件数 | RB-45 | 追加（RB-45 専用。既存カウンタは使わない） |
| `postRecoveryFailureSignal` の実行時間 | RB-55 C7 / 設計 計1 | 追加（テスト側で挟む。製品コードに計測を入れない） |
| `recoveryFailureSignalCasExhaustedCount` | RB-55 C7 | 追加（T1 の分類カウンタ） |
| supervisor の `adoptedObjectCount` / `reapedObjectCount` | RB-56 A・D・F | 追加（supervisor の観測 API） |
| `workerObjectAlive()` | RB-56 D・F | 追加（同上） |
| `healthySnapshotEpoch()` | RB-50 B、RB-56 C | 追加（engine の世代カウンタ。読みのみ） |
| shutdown の実行回数（seam） | RB-56 G1・G2 | 追加（`exchange` の勝者を数える） |
| `snapshotPipelineState_` の戻り値 | RB-56 B・G1・G2 | API の戻り値（追加の観測点ではない） |
| `sessionMutex` の保持時間と XML I/O の内訳 | 設計 計4 | 追加（`resetLearningSession` の入口と出口、`loadLearnedStateUnlocked` の入口と出口） |
| **実待ち時間と保持時間**（計1・計2・計3・計4） | 設計 §5.3.1 | 追加（計測点ごとに 2 つの値を別々に記録する） |
| `abandonedObjectCount` | RB-56 D・J | 追加（supervisor の観測 API。終了確認できずに手放した数を数える） |
| `isRegistered(id)` | RB-56 D・H | 追加（同上。entry が残っているか） |
| `healthySnapshotWorkerId_` の有効性 | RB-50 V4、RB-56 I | 追加（読みのみ） |

**RB-52 の 50 ms と設計 計2 の 200 ms は別物である。** 前者は Message Thread の
1 周期、後者は worker の停止反映遅延である。取り違えないよう、RB-52 の期待値には
「Message Thread の 1 周期」と明記する（設計 §2.4.4）。

## 5. 実行入口と所要時間

### 5.1 入口

| テスト | 入口 | コマンド |
|---|---|---|
| RB-9 / RB-44（構造） / RB-51 / RB-53（構造） / RB-56（A・F） / RB-58（構造） / RB-55（呼び出し鎖の構造） | `C09S7Structural` | `ctest -R C09S7Structural` |
| RB-46 / RB-56（B の slot 部分） | `C09S7PurePolicy` | `ctest -R C09S7PurePolicy` |
| RB-44（runtime） / RB-45 / RB-47〜RB-50 / RB-53（runtime） / RB-54 / RB-57 / RB-58（runtime） / RB-56（C・G） | `C09S7Rollback` | `ctest -R C09S7Rollback` |
| RB-52 | `C09S7Rollback` の末尾 | 同上 |
| RB-55 | `ISRSemanticValidationTests` と同じ入口 | `ctest -R ISRSemanticValidationRejects` |
| RB-56（D・E: 終了しない worker と `~AudioEngine`）、RB-56（G1: 同時 shutdown） | 独立プロセスが必要なため専用の実行 | `ctest -R C09S7WorkerShutdown` |

RB-55 は coordinator を直接操作するため、既存の `ISRSemanticValidationTests` と
同じ形態（engine を起動せず coordinator だけを作る）にする。
RB-56（D・E）だけはプロセスを終了させるため、独立した target にする。D は
「終了しない worker」を、E は「`releaseResources` を通らない `~AudioEngine`」を作る。
2 つは別プロセスで実行する（片方の後始末がもう片方に影響しないように）。

### 5.2 所要時間の見積もり

| テスト | 見積 | 根拠 |
|---|---|---|
| RB-9（構造） | 0.01 秒 | テキスト検査 |
| RB-44（構造 + runtime 2 経路） | 3 秒 | engine 起動 2 回 + Intent 投入 |
| RB-45（L1 の 10 項目 + L2 は未確定） | 3 秒 | 1 回の commit 失敗 + 裁定 1 回 |
| RB-46（9 手順 + 1,000 回反復） | 1 秒 | pure |
| RB-47〜RB-50 | 各 3 秒 | engine 起動 + Learner 起動 |
| RB-51（構造） | 0.01 秒 | テキスト検査 |
| RB-52（10 秒 × 2 条件） | 25 秒 | 測定 20 秒 + 起動/停止 |
| RB-53（構造 + runtime 2 経路） | 3 秒 | engine 起動 2 回 |
| RB-54（A + B） | 3 秒 | engine 起動 1 回 |
| RB-55（7 競合 × 100 回 + C7 計測 100 標本） | 13 秒 | 2 スレッド × 700 回 + 計測 |
| RB-56（A〜J の 10 手順） | A 0.02 秒、B 0.1 秒、C 3 秒、D 5 秒、E 5 秒、F 0.02 秒、G1 3 秒、G2 10 秒、H 6 秒、I 1 秒、J 5 秒 | D・E・J は独立プロセス |
| RB-57（A + B） | 4 秒 | engine 起動 2 回 |
| RB-58（構造 + runtime 2 経路） | 3 秒 | engine 起動 2 回 |

合計: 約 99 秒。`C09S7Rollback` は 24.67 秒から約 69 秒になる見込み。
`C09S7WorkerShutdown` は 18 秒（D・E・J の 3 手順）。
総テスト時間は 252 秒から約 337 秒に増える。

### 5.3 直列実行の維持

既存の方針どおり直列で実行する。RB-52 の計測は他の負荷に敏感なので、
`C09S7Rollback` の中で最後に実行する。

## 6. 変異試験

### 6.1 変異の一覧

| ID | 変異 | 検出するテスト |
|---|---|---|
| M1 | commit 失敗でも Healthy 通知する | RB-44 |
| M2 | commit 失敗でも `Published` で解決する | RB-45 |
| M3 | commit 失敗で `Failed` にする | RB-45（1 サイクル目で終端） |
| M4 | `request` を無条件上書きにする | RB-46 手順 3 |
| M5 | `isAfter` を `>` に置き換える | RB-46 手順 5 |
| M6 | `seq == 0` の検査を消す | RB-46 手順 6 |
| M7 | `isValid = usable` を `isValid = true` にする | RB-47 / RB-48 |
| M8 | invalid のときに書かない | RB-49 / RB-50 |
| M9 | Bootstrap から通知する | RB-51 |
| M10 | CoordinatorLoop で直接取得する | RB-52 |
| M11 | `onPublishProcessed` を成功分岐だけに置く | RB-53 |
| M12 | `onPublishCommitted` の中で Receipt も送る | RB-54（B の前後比較） |
| M13 | `postRecoveryFailureSignal` の終端チェックを消す | RB-55（C3/C6） |
| M14 | 停止で learner を破棄しない（r2 のリーク方式に戻す） | RB-56（D: Learner 破棄カウンタ 1 を要求） |
| M15 | `Faulted` を回復不能として早期終端する | RB-57（A） |
| M16 | `hasOwner` と `committed` を同じ bool に潰す | RB-58（B） |
| M17 | `committed` を `if (hasOwner)` の外へ出す（スコープ違反） | RB-58（A） |
| M18 | 停止手順を `stopThread` に戻す | RB-56（A: `stopThread` 0 件を要求） |
| M19 | `stopAccepting` を `latest_` の clear より前に分ける（線形化点を 2 つにする） | RB-56（B） |
| M20 | `request` の停止判定を削る | RB-46 手順 9 / RB-56（B） |
| M21 | `detach` を呼ばない | RB-56（C/D/E: `withOwner` false を要求） |
| M22 | fallback で得た `newWorld` を `publish()` に渡す | RB-58（C） |
| M23 | `postRecoveryFailureSignal` の CAS 再試行を無制限に戻す | RB-55（C7）/ 構造（§4.4） |
| M24 | redrive を呼ばずに signal だけ出す（r2 の (A) に戻す） | RB-45（再試行 publish の件数） |
| M25 | C1 の `pending` を 1 に落とす（signal を 1 つ捨てる） | RB-55（C1） |
| M26 | worker を engine の `unique_ptr` で持つ（r2.1 の形に戻す） | RB-56（A: engine が worker を持たない検査） |
| M27 | `healthySnapshotPipeline_` を `std::shared_ptr` に戻す | RB-56（A: atomic であることの検査） |
| M28 | timeout 時に `unique_ptr::release()` で放置する | RB-56（D: `reapedObjectCount` が残らない） |
| M29 | shutdown の状態機械を atomic フラグ 1 個に戻す | RB-56（G1: 二重実行される／戻り値が `Stopping` になる） |
| M30 | `resolve()` の終端で `adjudicated` を残す変更を入れる | RB-55（C2: 終端後 0 の検査） |
| M31 | 初回 attempt を retry に数えて 3 attempt で終端する | RB-45 L2（J1 の判断後に書く。現時点では未確定） |
| M32 | 停止後の invalid 書き込みを消す | RB-50（A: 停止後 `isValid == false`） |
| M33 | epoch の読み直しを「書き込みの外」に出す | RB-50（V5: 2 回目の確認直後に shutdown） |
| M34 | `executePublish` に fallback を戻す | RB-58（C: `lookup` 0 件の検査） |
| M35 | `slot().stopAccepting()` から `latest_ = 0` を消す | RB-56（B: 停止後 slot 空） |
| M36 | `isValid` から `isRunning()` を外す（r2.2 の条件に戻す） | RB-50（V2: 停止後の publish で valid になる） |
| M37 | 停止後に valid を再公開する（epoch も `isRunning()` も見ない） | RB-50（V2・V3） |
| M38 | worker ID の照合を消す | RB-50（V4: 古い worker が書き込む） |
| M39 | `stopAndWait` から ID 引数を外す（今いる worker を止める形に戻す） | RB-56（H: engine1 の停止で engine2 が止まる） |
| M40 | 起動失敗でも `Running` を公開する | RB-56（I: `NotStarted` のまま） |
| M41 | timeout false で entry を消す（終了確認せず破棄する） | RB-56（D: entry が残らない） |
| M42 | `trySubmitImpl:353` の `Published` 解決を戻す | RB-54（C: 製品コードで `Published` が 1 件だけ） |

### 6.2 実行方法

段階8 の F2 変異試験と同じ方式。

1. 製品ソースの SHA-256 を記録し、リポジトリ外へバックアップする。
2. 変異を 1 つ注入してビルドする。
3. 対象テストを実行し、FAIL することを確認する。
4. バックアップから復元し、SHA-256 の一致を確認する。
5. 全変異の後にベースライン（変異なし）が PASS することを確認する。

### 6.3 判定

- 変異ごとに対象テストが FAIL すれば「判別力がある」。
- 対象テストが PASS したら「判別力が無い」として記録し、テストを書き直す。
- 別のテストが FAIL した場合は、そのテストの依存範囲を記録する。

## 7. 既存テストとの分担

| 契約 | 検査するテスト | 重複しない理由 |
|---|---|---|
| 4 要素の照合 | RB-1〜RB-7（既存） | Producer の実行方式に依存しない |
| `sessionMutex` の内側で照合・適用 | RB-8（既存） | 同上 |
| Producer の呼び出し位置 | RB-9（改訂） | 位置の検査 |
| 3 状態の分離 | RB-58（新規） | `hasOwner` と `committed` の区別 |
| commit 成否と 3 責務 | RB-44 / RB-45（新規） | 分岐の検査と状態機械 |
| Receipt の一意性 | RB-53（新規） | 回数の検査 |
| Receipt と進捗の独立 | RB-54（新規） | 2 つの値の独立 |
| coalescing | RB-46（新規） | スロットの純粋契約 |
| invalid の扱い | RB-27（既存）+ RB-47〜RB-50（新規） | 既存は条件の存在、新規は遷移 |
| Bootstrap 除外 | RB-51（新規） | 経路の検査 |
| スレッドを止めない | RB-52（新規） | 実行時計測 |
| Failure Signal の競合 | RB-55（新規） | 複数 Producer |
| worker の寿命 | RB-56（新規） | 停止順序と `detach`。AudioEngine 全体の破棄可否 |
| Failure Signal の呼び出し鎖 | RB-55 構造（新規） | スレッドの種別を構造で固定 |
| worker オブジェクトの所有権 | RB-56 A（新規） | supervisor が持つことを構造で固定 |
| shutdown の完了契約 | RB-56 G1（新規） | 同時呼び出しと状態機械 |
| 停止後の Snapshot | RB-50（改訂） | 5 ケース（V1〜V5）。valid の条件・線形化点・古い worker |
| supervisor の ID と寿命 | RB-56 A・D・H・I・J（改訂） | 8 項目を 1 つずつ |
| 複数 Engine の独立 | RB-56 H（新規） | 2 つの engine が干渉しない |
| 起動失敗の扱い | RB-56 I（新規） | `NotStarted` のまま |
| プロセス終了時の回収 | RB-56 J（新規） | 独立プロセスで `abandonedObjectCount` |
| fallback の不在 | RB-58 C（改訂） | 削除後の構造検査 |
| 所有権回収 | RB-58 D（改訂） | enqueue 側の取り戻しと OwnerChannel |
| `Faulted` の回復 | RB-57（新規） | 状態遷移 |

## 8. 実施していないこと

- テストコードの変更・追加
- 新規テストの実装
- 変異試験の実行
- テストの実行（コード変更が無いため）
- Release ビルドと ctest
- ASan / TSan での実行
- RB-52 の実測（上限は測定前に固定した値であり、まだ測っていない）
- 正規ツリーでの RB-50 の実行（正規ツリーに `currentSession_` 等が無いため。§2.8 冒頭）
- RB-45 L2 の期待値の確定（Owner の判断 J1 待ち）
- 計2・計4 の実測（測定方法と記録項目だけを固定した）
