# C09S-7 段階9: Snapshot Producer 接続の設計（修正版 r2.3）

- 作成日時: 2026-12-08
- 版: 第 5 版（r2.2 に対する Owner 指摘 §3.1〜§3.6・§4 を反映）
- 対象: Owner 回答（2026-12-08 第 3 次）の指摘（§3.1〜§3.6、§4 の 10 項目）
- 状態: **設計提案。製品コード・テストコード・規範文書は変更していない。**
- 照合した正規ソース: Owner 指定の `C:\VSC_Project\ConvoPeq`
  （HEAD `4d476d5c65261fd975de2606f4d8b5c843cd86e1`、branch `main`、
  最終コミット 2026-11-14 18:22:13、`ConvoPeq.md` 生成 2026-11-14 15:27:23）。
  **このツリーは C09S-7 段階6〜8 の成果物を含まない。** 照合結果と、それによる
  設計主張の検証可否は §5.4・§5.5 と報告書 §5 に分けて書いた。
- 前提: 段階9 r1 の骨格（専用 worker・単一 latest スロット・3 責務分離・
  識別子 `PublicationSequenceId`）と r2 の 12 方針は Owner 承認済み。
  r2.3 はその骨格を変えず、r2.2 の 6 つの Critical 指摘と 10 の確認事項だけを直す。
- 版の関係: r1（7 文書）・r2（5 文書）・r2.1（5 文書）・r2.2（5 文書）はすべて
  別ファイルとして残している。r2.3 は r2.2 を置き換えるのではなく、差分を追える形で並置する。

## 0. 修正版で変えた点

r2 の 12 方針は維持する。r2.1 は r2 レビューの指摘だけを直す。

| # | 指摘 | r2 の状態 | r2.1 の修正 | 節 |
|---|---|---|---|---|
| P0-1 | Failure Signal の RT 安全性 | 「ISR から呼ぶ」と読める記述のまま。走査 32 回・CAS 無制限の根拠が無い | 案B（NonRT 限定）を採用。呼び出し鎖を固定し、CAS 再試行を 8 回で打ち切る（設計候補）。案A の不採用理由を明記 | §2.8 |
| P0-2 | worker の停止と寿命 | `stopThread(2000)` の false を「生存」と読み、リークを選ぶ設計 | `AudioEngine` を参照しない `HealthySnapshotPipeline` に分離。`shared_ptr` の最後の所有者を worker 自身にし、timeout は `detach()` して破棄を延期する | §2.5、§3.6、§3.7 |
| P1-1 | request 受付と停止の線形化点 | 線形化点が無く、停止後も slot に値が残り得る | in-flight カウンタで R1〜R5 / S1〜S4 を定義し、停止完了後に slot が空であることを証明 | §4.3 |
| P1-2 | 起床方式 | 通知と 50 ms 待ちが混在し、`notify()` の RT 安全性を確認していない | 50 ms ポーリングを正式採用。新規要求の通知を削除し、停止時だけ起床する | §3.6、§3.7 |
| P1-3 | OwnerChannel fallback の契約 | 契約が無く、維持か廃止か不明 | 維持する。所有権の代替経路には使わない。S1 の扱いと製品経路で未使用の理由を明記 | §3.8 |
| P1-4 | RB-45 が signal 4 回の検査になっている | 状態機械の値だけを見る A と、部分的な B | redrive → publish → commit 失敗 → signal → 裁定を 4 サイクル実際に回す統合テストへ全面改訂 | テスト §2.3 |
| P2 | RB-55 C1/C4 の期待値が「1 か 2」 | adjudication なしでも 1 を許していた | C1/C4 は `pending == 2` に固定。競合は C2 に集約し、順序ごとの期待値を明記 | テスト §3.4 |

r2 の 12 方針（commit 失敗時の DSP 遷移・epoch 前進の禁止、3 事実の区別、
3 責務の分離、`postRecoveryFailureSignal` と 4 回 retry、`RecoveryOutcome` を
増やさないこと、`Faulted` の非可逆性の否定、idle publish を Healthy に含むこと、
worker 1 本、sequence 0 の sentinel、RB-9 の 5 点、RB-52 の 20/50 ms）は変えない。

## 0.1 各指摘の 9 項目対応

Owner 指示「各指摘に必ず記載」の 9 項目を、指摘ごとに示す。
本文の記述がこの表のとおりに揃っていることを、レビューで確認できるようにする。

### 0.1.1 P0-1（Failure Signal の RT 安全性）

| 項目 | 記載 |
|---|---|
| 問題の内容 | §2.8.1。r2 は呼び出し元スレッド・走査上限・CAS 上限・競合時の挙動を書いていない |
| 現行設計の不十分点 | §2.8.1。同上 |
| 採用方針 | §2.8.3 の案B（NonRT 限定 + 上限付き CAS） |
| 不採用案と理由 | §2.8.3 の案A（32 slot 走査と無制限 CAS の最悪時間を証明できない） |
| 既存契約への影響 | §5.1（CAS 上限の行）、§4.4（呼び出し鎖）。既存の「CL-only placement」と整合する |
| 実装時の処理順序 | §2.8.3 の項目 2・3・4・5、§4.4 の 5 検査 |
| テスト方法 | テスト §3.4 の C1〜C7、テスト §3.5 の A（構造検査） |
| 合格条件 | テスト §3.4 の合格条件と §4.4 の 5 項目 |
| 残る未解決事項 | §2.8.5 と §5.3 計1。`postRecoveryFailureSignal` の実行時間は未測定。測定方法は RB-55 の 2 スレッド同時発行 100 標本の最大値。判定は測定前に固定した絶対上限 20 マイクロ秒。**測定が終わるまで CAS 上限 8 を確定値として実装しない** |

### 0.1.2 P0-2（worker の停止・寿命）

| 項目 | 記載 |
|---|---|
| 問題の内容 | §2.5.1。`stopThread` の false を「生存」と読み、リークを正常系にした |
| 現行設計の不十分点 | §2.5.1 の 2 点（強制終了後の状態は不明、`~AudioEngine` が Learner を破棄できない） |
| 採用方針 | §2.5.2（`HealthySnapshotPipeline` の 2 段構え）、§3.7（`waitForThreadToExit` + `detach`） |
| 不採用案と理由 | §5「修正しなかった指摘」の 2 行（`detach` 無し案、r2 のリーク案） |
| 既存契約への影響 | §5.1（停止要求の行）、§5.2（RB-56 の行）。`releaseResources` と `~AudioEngine` の両経路から冪等に呼ぶ |
| 実装時の処理順序 | §2.5.3 の項目 4・5・9、§3.7 の 1〜6 |
| テスト方法 | テスト §3.5 の A〜F（A は構造、D/E は独立プロセス） |
| 合格条件 | テスト §3.5 の A〜F の全項目 |
| 残る未解決事項 | §5.3 計2。停止反映遅延は未測定。測定方法は停止要求から `waitForThreadToExit` が true を返すまでの 100 回の最大値。判定は 200 ms 未満。**超えたら 50 ms ポーリングの根拠を再検討するまで実装を進めない** |

### 0.1.3 P1-1（request 受付と停止の線形化点）

| 項目 | 記載 |
|---|---|
| 問題の内容 | §4.3 の導入。r2 は atomic 2 個で判定と更新が別の点になり、停止後に値が残り得た |
| 現行設計の不十分点 | §4.3 の導入。同上 |
| 採用方針 | §4.3（mutex 1 個）、§2.7（`request` と `stopAccepting` が同じ mutex を取る） |
| 不採用案と理由 | 設計 r2 の atomic 2 個。理由は §4.3 の S2 と R2 の順序が保証できないこと |
| 既存契約への影響 | §5.1（停止完了後の `latest_` の行）。`notifyHealthyPublication` の戻り値の意味は変えない |
| 実装時の処理順序 | §2.7 の `request`（停止判定 → sentinel → 単調比較 → 代入）、`stopAccepting`（`stopping_` → `latest_ = 0`）|
| テスト方法 | テスト §3.5 B（収束）・C（同時実行）、テスト §2.4 手順 9 |
| 合格条件 | テスト §3.5 B の 5 項目、C の 6 項目 |
| 残る未解決事項 | なし。4 性質を §4.3 で証明した |

### 0.1.4 P1-2（起床方式）

| 項目 | 記載 |
|---|---|
| 問題の内容 | §2.4.3 の導入。r2 は通知と 50 ms 待ちを混在させ、通知の必要性を確認していない |
| 現行設計の不十分点 | §2.4.3 の導入。同上 |
| 採用方針 | §2.4.3 の案A（50 ms ポーリングのみ）、§3.6 の `run()`、§3.7 の停止時 `notify()` |
| 不採用案と理由 | §2.4.3 の案B（上限が OS の signal 配送遅延に変わる、呼び出し鎖の検証対象が広がる） |
| 既存契約への影響 | §5.1（新規要求の通知の行）。`notified_` と起床フラグを持たない |
| 実装時の処理順序 | §3.6 の `run()` の 4 手順（`wait(50)` → 停止確認 → `tryTake` → `withOwner`） |
| テスト方法 | テスト §2.10（RB-52 の計測）、§3.5 C（停止反映遅延） |
| 合格条件 | RB-52 の上限 20 ms / 50 ms、§3.5 C の 2 秒以内 |
| 残る未解決事項 | §5.3 計3。RB-52 の上限は測定前の固定値。**超えたらポーリング周期を短くするのではなく、取得 1 回分の短縮を先に検討する** |

### 0.1.5 P1-3（OwnerChannel fallback の契約）

| 項目 | 記載 |
|---|---|
| 問題の内容 | §3.8.1。r2 は契約を書かず、維持か廃止か不明だった |
| 現行設計の不十分点 | §3.8.1。同上 |
| 採用方針 | §3.8.2（維持する。S1 のまま、`publish()` に渡さない、deref しない、signal を出す） |
| 不採用案と理由 | §3.8.2 の「廃止した場合の影響」。診断の材料が減るため維持する |
| 既存契約への影響 | §3.8.2（`hasOwner == true` の経路は不変）、§2.1 の S1 の扱い |
| 実装時の処理順序 | §3.8.3（`unregister` は現行どおり。所有者は enqueue 側に残る） |
| テスト方法 | テスト §3.7 C（fallback の契約）・D（`hasOwner == true` で読まない） |
| 合格条件 | テスト §3.7 C の 8 項目、D の 1 項目 |
| 残る未解決事項 | なし。維持と確定した |

### 0.1.6 P1-4（RB-45 の 4 サイクル）

| 項目 | 記載 |
|---|---|
| 問題の内容 | テスト §2.3 の導入。r2 は signal 4 回を retry 4 回の証明にしていた |
| 現行設計の不十分点 | テスト §2.3 の導入。同上 |
| 採用方針 | テスト §2.3（redrive → 再投入 → commit 失敗 → signal → 裁定の実経路 4 周） |
| 不採用案と理由 | テスト §2.3 の「r2 との違い」表の 1・2 行 |
| 既存契約への影響 | `postRecoveryFailureSignal` の呼び出し回数は増えない。`redriveDeferredRecoveryObligations` を各サイクルで 1 回呼ぶ |
| 実装時の処理順序 | テスト §2.3 の 1〜6 |
| テスト方法 | テスト §2.3 の 12 項目 |
| 合格条件 | テスト §2.3 の合格条件（再試行 publish の件数と順序を含む） |
| 残る未解決事項 | なし。手順と期待値を確定した |

### 0.1.7 P2（RB-55 C1/C4）

| 項目 | 記載 |
|---|---|
| 問題の内容 | テスト §3.4 の導入。r2 は `pending == 1` も合格にしていた |
| 現行設計の不十分点 | テスト §3.4 の導入。同上 |
| 採用方針 | テスト §3.4（C1/C4 とも `pending == 2`、競合は C2 に集約、C7 を追加） |
| 不採用案と理由 | テスト §3.4 の「r2 の欠陥」。1 を許すと signal の喪失と裁定の先行を区別できない |
| 既存契約への影響 | なし。テストの期待値だけを変える |
| 実装時の処理順序 | テスト §3.4 の C1・C4（adjudication を回さない） |
| テスト方法 | テスト §3.4 の C1・C4・C2・C7 |
| 合格条件 | C1/C4 の `pending == 2`、C2 の `adjudicated + pending == 4`、C7 の `pending + casExhausted == 2` |
| 残る未解決事項 | なし。期待値を確定した |

### 0.1.8 実装不可条件（3 つ）

次の 3 つは「測定してから確定する」項目に由来する停止条件である。1 つでも
該当したら実装を止め、設計へ戻す。

1. 計1 の測定値が「32 load + 8 CAS」で説明できない桁になっている
   （CAS 以外の待ちが入っている疑い）。
2. 計2 の測定値が 200 ms を超えている
   （worker の停止が 50 ms ポーリングで説明できない）。
3. RB-56 D の seam で `detach()` が戻らない
   （in-flight が 0 にならない経路がある）。

測定前の現時点では、いずれも未確定である。未確定の値を確定値として実装に
埋め込まないことを、この表で固定する。

### 0.1.9 r2.1 レビューで追加された指摘（Owner 指示 §2.1〜§3.3）

r2.1 の 7 指摘（P0-1 / P0-2 / P1-1〜P1-4 / P2）は §0.1.1〜§0.1.7 のとおり。
r2.1 レビューで追加された 6 件を、同じ 9 項目で示す。

#### 0.1.9.1 CAS 上限の不一致と絶対時間上限（§2.1）

| 項目 | 記載 |
|---|---|
| 問題の内容 | r2.1 §0 の表が「CAS を 4 回で打ち切る」、§2.8.3 が「`kMaxRecoverySignalCasRetries = 8`」。実装値とテスト期待値に関わる契約なので、2 つの値が併存してはならない |
| 現行設計の不十分点 | 上記の不一致。加えて実行時間の上限が「1 桁マイクロ秒台」と曖昧で、計測開始点・終了点・包含範囲・周期との関係が無い |
| 採用方針 | CAS 上限は **8** に統一（8 は設計候補）。絶対時間上限は測定前に **20 マイクロ秒** と固定。計測点と包含範囲を §2.8.5 で確定 |
| 不採用案と理由 | CAS 上限 4（`kMaxObligationConsecutiveFailures` と混同しやすい。retry budget と CAS 再試行は別の量である）。上限を「1 ms 周期の半分」にする案（周期は時間予算の根拠にならない。§2.8.5 (3)） |
| 既存契約への影響 | 4 回 retry 契約（`kMaxObligationConsecutiveFailures = 4`）は変えない。CAS 再試行回数は別の定数として新設する |
| 実装時の処理順序 | 32 slot 走査（1 回）→ 対象 slot の CAS → 成功なら return、失敗なら最大 8 回まで再試行 → 超過なら分類カウンタを増やして return |
| テスト方法 | RB-55 C7（`kMaxRecoverySignalCasRetries` を 1 に落とした seam）+ 計1（100 標本の最大値） |
| 合格条件 | 全文書で 8 が一致。計1 の最大値 以下 20 マイクロ秒 |
| 残る未解決事項 | 計1 は未測定。**測定が終わるまで 8 を確定値として実装しない。** 20 マイクロ秒を超えたら上限を動かさず設計を見直す（§0.1.8 の実装不可条件 1） |

#### 0.1.9.2 worker オブジェクトの寿命（§2.2 の 1〜4）

| 項目 | 記載 |
|---|---|
| 問題の内容 | r2.1 §3.7 は `waitForThreadToExit` が false のとき `healthySnapshotWorker_`（engine の `unique_ptr`）を保持する。engine の破棄時に走行中 `juce::Thread` を delete する |
| 現行設計の不十分点 | pipeline の `shared_ptr` 化は pipeline の寿命を守るだけで、worker オブジェクトの寿命は engine が握ったまま。`~Thread` は `jassert(!isThreadRunning())` の後 `stopThread(-1)` を呼ぶため、走行中の破棄は強制終了経路に落ちる |
| 採用方針 | `HealthySnapshotWorkerSupervisor`（process 寿命の関数内 static）が worker の `unique_ptr` を所有する。engine は worker を所有しない。timeout 時は supervisor が保持し、次の `start`/`stopAndWait`/プロセス終了で回収する |
| 不採用案と理由 | `unique_ptr::release()` で放置する案（恒久リークであり正常系の寿命設計にしない、と Owner が明示）。engine が持ち続ける案（破棄時に走行中 Thread を delete する）。外部 reaper スレッドを別に立てる案（reaper 自身の寿命管理が同じ問題を抱える） |
| 既存契約への影響 | `AudioEngine` のメンバから `std::unique_ptr<HealthySnapshotWorker>` が消える。`shutdownHealthySnapshotPipeline` の戻り値が bool から `SnapshotPipelineState` に変わる |
| 実装時の処理順序 | §3.7 の 4 段（受付停止 → supervisor.stopAndWait → detach → 状態確定） |
| テスト方法 | RB-56 A（構造）、D（timeout 時の adopt）、E（`~AudioEngine` 経路） |
| 合格条件 | RB-56 の A/D/E が一致。走行中 Thread の delete が 0 回 |
| 残る未解決事項 | なし。supervisor の実装配置だけは実装時に決める（設計判断ではない） |

#### 0.1.9.3 shared_ptr メンバの並行 copy/reset（§2.2 の 5）

| 項目 | 記載 |
|---|---|
| 問題の内容 | r2.1 は `std::shared_ptr` メンバを「コピーして reset」する。CoordinatorLoop 側のコピーと Message Thread 側の reset が並行すると data race |
| 現行設計の不十分点 | `std::shared_ptr` の同時読み書きは未定義。atomic な停止フラグでは「誰が停止処理を実行するか」も決まらない |
| 採用方針 | `std::atomic<std::shared_ptr<HealthySnapshotPipeline>>`。`load()` でコピー、`exchange(nullptr)` で 1 回だけ取り出す。MSVC STL が `atomic<shared_ptr>` を特殊化している（`<memory>`） |
| 不採用案と理由 | `std::mutex` で `shared_ptr` の読み書きを保護する案（`notifyHealthyPublication` が CoordinatorLoop から呼ばれ、ロック保持時間は短いが、`exchange` の線形化点が別に要る）。`weak_ptr` + `mutex` 案（`load` がロックを取る） |
| 既存契約への影響 | `healthySnapshotPipeline_` の型が変わる。`notifyHealthyPublication` は `load()` を 1 回呼ぶ |
| 実装時の処理順序 | `load()` → slot 操作。`exchange(nullptr)` が非 null を返した側だけが停止処理を実行 |
| テスト方法 | RB-56 G（同時 shutdown）で `exchange` の勝者が 1 つであることを観測 |
| 合格条件 | 二重 shutdown で停止処理の実行回数が 1。TSan で data race が無い |
| 残る未解決事項 | TSan 実行は別項目（§6）。実装後に測る |

#### 0.1.9.4 shutdown の状態管理と完了契約（§2.2 の 6・7）

| 項目 | 記載 |
|---|---|
| 問題の内容 | r2.1 は atomic フラグ 1 個で「停止中」を表す。停止が完了したか、同時に 2 回呼ばれたらどうなるかを保証できない |
| 現行設計の不十分点 | 同上。戻り値 bool の false の意味も未定義 |
| 採用方針 | `NotStarted` / `Running` / `Stopping` / `Stopped` / `DetachedRunning` の 5 状態と `snapshotShutdownMutex_`。`exchange(nullptr)` を停止の線形化点にし、非 null を取った側だけが状態を進める。戻り値は `SnapshotPipelineState` |
| 不採用案と理由 | atomic フラグ + CAS 案（状態が 2 値しかなく「完了」を表せない）。`std::once_flag` 案（2 回目以降の戻り値が取れない） |
| 既存契約への影響 | `releaseResources` と `~AudioEngine` の両方から呼ばれる。2 回目は完了状態を返して何もしない |
| 実装時の処理順序 | mutex 取得 → 完了状態なら return → `exchange` → `Stopping` → slot 停止 → supervisor 停止 → detach → `Stopped`/`DetachedRunning` |
| テスト方法 | RB-56 B/C/G |
| 合格条件 | 戻り値が `Stopped` か `DetachedRunning` のどちらか（`Stopping` で戻らない）。2 回目の呼び出しで状態が変わらない |
| 残る未解決事項 | なし |

#### 0.1.9.5 RB-45 の retry 契約（§2.3）

| 項目 | 記載 |
|---|---|
| 問題の内容 | r2.1 の 4 サイクルは 1 回目が Recovery Intent の初回投入であり、retry publish は 3 回。Owner は「初回投入と retry を区別し、各サイクルの実経路とカウンタ推移を示す」ことを要求 |
| 現行設計の不十分点 | 「4 サイクル」という語が「4 回の失敗」と「4 回の retry」のどちらを意味するか書いていない |
| 採用方針 | **Owner の確定は「初回 1 + retry 最大 4 = 最大 5 attempt」。** r2.3 はこの契約を削減せずに採る。現行 `kMaxObligationConsecutiveFailures = 4` では 5 attempt が成立しないため、予算の算術（§2.3.2）を示し、A/B/C の 3 案を並置して Owner の判断を求める（§2.3.3） |
| 不採用案と理由 | r2.2 の「初回 1 + retry 3 = 4 attempt」は不採用（Owner が明示的に否決）。retry を削減して予算に合わせる案も不採用（Owner が「予算が成立しない場合も retry を削減しない」と指示）。新しい `RecoveryOutcome` を足す案も不採用（Owner が明示的に禁止） |
| 既存契約への影響 | 予算の意味が変わる可能性がある（案 A/B の場合）。RB-55 C2 と RB-57 の期待値も連動して変わる |
| 実装時の処理順序 | テスト §2.3 の S0（初回）→ C2〜C5（retry 最大 4） |
| テスト方法 | テスト §2.3。**attempt 上限が未確定であることを明示した検査**にする |
| 合格条件 | Owner の判断（J1）後に確定する。判断までは「5 attempt を期待する」とも「4 attempt を期待する」とも書かない |
| 残る未解決事項 | **あり。J1（retry 予算の選択）。** 解決済みとして扱わない |

#### 0.1.9.6 RB-55 C2 の終端後カウンタ（§2.4）

| 項目 | 記載 |
|---|---|
| 問題の内容 | r2.1 の C2 は終端後に `adjudicated == 4` を期待する |
| 現行設計の不十分点 | 現行 `RecoveryAdmissionTable::resolve()` は終端 CAS で `pending = 0` と `adjudicated = 0` を同時に書く（正規ツリー `ISRRuntimePublicationCoordinator.h:543-566` の `desired.pending = 0; desired.adjudicated = 0;`）。終端後に 4 は観測できない |
| 採用方針 | 累積 4 は **終端直前** に観測する。終端後は `pending == 0`、`adjudicated == 0` を期待値にする |
| 不採用案と理由 | 現行実装を変えて終端後も `adjudicated` を残す案（単一 −1 authority の CAS を分割することになり、D152 T3 の設計を壊す） |
| 既存契約への影響 | なし。テストの期待値を実装に合わせる |
| 実装時の処理順序 | C2 の手順で「裁定スレッドが `resolve` に入る直前」に `peekLifecycleForTest` で `adjudicated + pending == 4` を読む |
| テスト方法 | テスト §3.4 C2 |
| 合格条件 | 終端直前の合計が 4、終端後が `pending == 0` かつ `adjudicated == 0` |
| 残る未解決事項 | なし |


## 0.2 r2.1 からの変更点（r2.2。r2.3 でも維持）

r2.2 は r2.1 の骨格を変えず、Owner 指摘 8 項目を直す。

| # | 指摘 | r2.1 の状態 | r2.2 の修正 | 節 |
|---|---|---|---|---|
| 1 | P0-1 CAS 上限の不一致 | §0 の表が「CAS を 4 回で打ち切る」、§2.8.3 が「8」 | 全文書を 8 に統一し、8 は設計候補であることを明記。絶対時間上限の契約を新設 | §2.8.3、§2.8.5 |
| 2 | P0-1 実行時間契約 | 上限が「1 桁マイクロ秒台」と曖昧。測定開始点・終了点・包含範囲が無い | 計測点・包含範囲・1 ms 周期との関係・16 バイト atomic の考慮・絶対上限 20 マイクロ秒・100 標本の合否を固定 | §2.8.5 |
| 3 | P0-2 worker オブジェクトの寿命 | `waitForThreadToExit` が false のとき engine の `unique_ptr` を保持。破棄時に走行中 Thread を delete する | `HealthySnapshotWorkerSupervisor`（プロセス寿命）へ所有権を移す。engine は Thread オブジェクトを持たない | §2.5.2、§2.5.4、§3.7 |
| 4 | P0-2 shared_ptr の copy/reset 競合 | 「コピーして reset」を並行に行う設計 | `std::atomic<std::shared_ptr<Pipeline>>` に変更。load/exchange で安全に読み書き | §2.5.3 |
| 5 | P0-2 shutdown の完了契約 | atomic フラグ 1 個で「停止中」を表す | `NotStarted` / `Stopping` / `Stopped` / `DetachedRunning` の状態機械と、`shutdownMutex_` による直列化を新設 | §2.5.5 |
| 6 | P0-2 RB-56 D/E | r2.1 の寿命設計に追随していない | supervisor の adopt/reap を観測する期待値へ改訂し、G（同時 shutdown）を追加 | テスト §3.5 |
| 7 | RB-45 の retry 契約 | 4 サイクル中 1 回目が初回投入で、retry publish は 3 回 | （r2.2 の変更。r2.3 で Owner の確定により差し替え。§2.3・§0.3 の 5 番を参照） | テスト §2.3 |
| 8 | RB-55 C2 の終端後カウンタ | 終端後に `adjudicated == 4` を期待 | 現行 `resolve()` が終端時に `pending` と `adjudicated` を 0 にすることを確認。累積 4 は終端直前で観測する | テスト §3.4 |
| 9 | P1-2 遅延契約 | 「要求から Snapshot 取得まで 50 ms 以下」と読める | 50 ms はポーリング周期であると定義。取得処理中の要求と T_fetch を含めた上限式を示す | §2.4.4 |
| 10 | P1-3 fallback | 診断目的で維持とだけ書いた | 診断 consumer が存在しないことを確認し、削除を推奨。所有権回収の全経路を契約化 | §3.8 |
| 11 | Learner 停止後の Snapshot | 「停止中は `capture` が `sessionId = 0` を返す」と書いたが、現行 `stopLearning()` は `lifecycle` を変えない | 現行ソースで反例を確認。engine 側の明示的 invalidate と世代カウンタで契約を作り直す | §3.9、§4.5 |
| 12 | `pipeline->request()` の不整合 | §3.5 が `pipeline->request()`、クラス定義は `slot().request()` | `pipeline->slot().request()` に統一。forwarder は設けない | §3.5 |
| 13 | `fetch_add` のロック内外 | 本文は「ロックの外」、コードは内側 | コードに合わせて「臨界区間の内側」に統一し、その理由を書く | §2.7 |
| 14 | P1-1 同時実行 | 逐次 stop 後 request と取得中 stop だけ | 同時 request/stop、重複 shutdown を RB-56 G で検証 | テスト §3.5 G |
| 15 | 最新ソース照合 | 過去の記述を根拠にした | 作業ツリーの実ファイル 16 件を SHA-256 と git blob で同定し、該当行を報告 | §5.4、報告 §5 |

## 0.3 r2.2 からの変更点（r2.3）

r2.3 は r2.2 の骨格を変えず、Owner 指摘の 6 つの Critical と 10 の確認事項を直す。
r2.2 の 23 の方針（§0.2 の表）のうち、retry 契約（19 番）と RB-45 の意味（7 番）は
r2.3 で置き換える。それ以外は維持する。

| # | 指摘 | r2.2 の状態 | r2.3 の修正 | 節 |
|---|---|---|---|---|
| 1 | §3.1 supervisor の 8 項目 | supervisor が worker を 1 個だけ持ち、停止対象を指定できず、起動失敗を Running として公開していた | worker ID で引く登録簿に変え、8 項目を 1 つずつ契約にした。回収の主体と条件を明記 | §2.5.4、§3.7 |
| 2 | §3.2 `stopLearning()` が `lifecycle` を変えない | `lifecycle == Active` を valid の根拠から外したが、停止後の通常 publish で古い valid が再公開される経路が残った | valid の条件を「`sessionId != 0` かつ `isRunning()`」にし、4 ケースを設計と試験で固定 | §2.4、§3.9.3、§4.5 |
| 3 | §3.3 epoch 確認と書き込みの線形化点 | epoch を前後 2 回読み、間に書き込みを置いた。2 回目の確認と書き込みが分離していた | `learnerSnapshotMutex_` の 1 臨界区間で「epoch の読み・worker ID の照合・4 要素と `isValid` の書き込み」を行う。RB-50 に「2 回目の確認直後、書き込み直前に shutdown」を追加 | §3.9.3、§4.5、試験 §2.8 |
| 4 | §3.4 enqueue 成功を commit 成功として扱わない | 3 責務に分けたが、`trySubmit` の Route A が enqueue 成功で `Published` を解決する経路を残した | 実経路 4 段を並べ、`Published` の解決点を 1 か所に固定。Route A の解決を削除する変更を明示 | §3.4 |
| 5 | §3.5 retry 契約 | 「初回 1 + retry 3 = 4 attempt」と確定していた | **Owner の確定は「初回 1 + retry 最大 4 = 最大 5 attempt」**。現行 `kMaxObligationConsecutiveFailures = 4` では 5 attempt が成立しないため、予算の算術を示して Owner 判断を求める | §2.3 |
| 6 | §3.6 照合先 | integ ツリーを現行実装の証拠にしていた | 正規ツリー `C:\VSC_Project\ConvoPeq` で照合し、検証できた主張とできない主張を分けた | §5.4、§5.5 |
| 7 | §4-1 shutdown 全体の時間契約 | 2 秒を shutdown 全体の上限のように読める記述が残った | T1〜T4 の 4 区間に分け、上限を区間ごとに定義。T3 は上限なしと明記 | §2.5.6 |
| 8 | §4-2 `waitForThreadToExit(2000)` | 引数の意味を書いていなかった | worker 1 本の待ちであり全体の上限ではないと明記。ポーリング粒度 2 ms と `>` 比較による超過も書く | §2.5.6 |
| 9 | §4-3 RB-50 B のデッドロック | `sessionMutex` を保持したまま shutdown を呼ぶ手順だった | 保持したまま呼ぶと相互待ちになることを契約違反とし、試験手順を 3 スレッド構成に変えた | §2.5.6、試験 §2.8 |
| 10 | §4-4 RB-56 D〜G2 の試験条件 | timeout・残留・遅延回収・複数 Engine・プロセス終了の条件が曖昧 | 各手順に「何を固定し、何を観測するか」を書き、複数 Engine とプロセス終了を独立の手順にした | 試験 §3.5 |
| 11 | §4-5 RB-56 E の破棄後参照 | 破棄後の engine を参照し得る手順だった | 参照しない形に変え、観測は supervisor のカウンタだけで行う | 試験 §3.5 E |
| 12 | §4-6 `supervisor.start(nullptr)` | 回収の起動に使っていた | 回収専用の `reapCompleted()` を新設し、worker を作らない回収経路にした | §2.5.4、試験 §3.5 D |
| 13 | §4-7 `wait(50)` | 50 ms 待ちを実時間の保証のように書いた | 「要求から取得まで」の保証ではないと明記。起床は通知でも周期でもない | §2.4.4 |
| 14 | §4-8 計1 の測定方法 | 標本数・切り捨て誤差・CAS 回数の数え方・slot 配置が未定義 | 最終 slot に obligation を置くこと、CAS は総試行回数であること、分解能と丸めを固定 | §2.8.5 |
| 15 | §4-9 100 標本の最大値 | 絶対保証と読める記述が残った | 「観測した 100 標本の最大値」であり絶対保証ではないと明記 | §2.8.5 |
| 16 | §4-10 計2・計4・RB-52 | 実待ち時間と mutex 保持時間を記録していなかった | 3 つすべてに「実待ち時間」と「保持時間」を記録項目として追加 | §5.3、試験 §2.10 |

r2.2 の 23 の方針のうち、次は維持する。commit 失敗時の DSP 遷移と epoch 前進の禁止、
Recovery を `postRecoveryFailureSignal` 経由にすること、通常の idle publish も Healthy の
対象にすること（Bootstrap だけ除外）、通知の入口で `sessionId != 0` を条件にしないこと、
invalid で古い valid を上書きすること、専用 worker 1 本、Q3 Timer consume 案と
Q5 keep-last-good 案を採用しないこと、RB-9 は接続実装時に再承認すること、
`Faulted` を不可逆と仮定しないこと、`unique_ptr::release()` を通常の回収手段にしないこと。

---

---

## 1. 前提

### 1.1 現行の経路

ISR publish の完了通知は `RuntimePublishExecutor.h` の 1 か所だけである。
`executePublish` は `authority.publish()` を呼び、その後に DSP 遷移
（`ctx.transition.onPublishCompleted`）、`advanceRetireEpoch()`、
`onPublishCommitted()` を並べている。前の 2 つは `if (committed)` の外側にあり、
commit の成否に関わらず実行される（実測: `if (committed)` は文字位置 4508 で開き
4971 で閉じ、`onPublishCompleted` は 6371 にある）。

`onPublishCommitted` は 3 つの仕事を 1 つの関数で行っている。

- `m_lastObservedSequence` と `m_lastProgressTimestampUs` の更新
- `notifyPublishReceipt(seqId)`（Receipt）
- `resolveRecoveryObligation(id, Published)`（Recovery Obligation）

### 1.2 commit が成立しない条件

`RuntimeWorldAuthority::publish()` が `committed = false` を返すのは、
`coordinator_.commit(...)` の直後に `coordinator_.getState() == Faulted` を
観測した場合である（`RuntimeWorldAuthority.h:304-308`）。`commit()` が
`Faulted` を書くのは 2 か所で、境界が `NonRTWorld` でないか `newWorld` が null の
場合（`:98-101`）と、単調性違反の場合（`:116-121`）である。ほかに
`publish()` の入口で `nullptr` を返す 3 経路（owner null・world null・
`sequenceId == 0`）があるが、これは `committed` を評価する前に戻る。

`hasOwner == false` の場合、`publish()` 自体が呼ばれない。この 2 つは
別の事実であり、同じ「失敗」として扱うと原因の切り分けができなくなる。

### 1.3 `Faulted` は不可逆ではない（r1 の訂正）

r1 は「`Faulted` は回復不能であり、4 回 retry は無意味」と書いた。これは誤りである。

`RuntimeIntentCoordinator::commit()` は、妥当な入力を受けると
`Publishing` を書き（`:124`）、公開 metadata を焼いたあと `Ready` を書く（`:135`）。
`Faulted` を書く経路はどれも「その回の commit を中止した」ことを表すだけで、
状態を固定する仕組みは無い。したがって、次に正しい入力で commit が成立すれば
状態は `Ready` に戻る。

`Faulted` が実質的な終端になるのは、その後に commit が二度と来ない場合だけである。
具体的には `ShutdownScheduler::markShutdownComplete()` が drain 失敗時に
`Faulted` を書く経路（`:630`）で、これは shutdown の後なので次の publish は無い。

この訂正により、`committed == false` に対する 4 回 retry は「無意味な繰り返し」では
なくなる。同じ不正な sequence を 4 回投げれば 4 回失敗するが、それは retry budget の
設計どおりの振る舞いであり、途中で正しい入力に戻れば回復する。

---

## 2. 承認済みの設計判断

### 2.1 3 状態の分離（`hasOwner` / `publish()` 実行 / `committed`）

commit の結果を 1 つの bool に潰さない。次の 3 つを別々に保持する。

| 記号 | 意味 | 決まる時点 |
|---|---|---|
| `hasOwner` | `authority.ownerChannel().take(key)` が owner を返したか | 関数の先頭 |
| `publishInvoked` | `authority.publish()` を実際に呼んだか | `if (hasOwner)` の内側 |
| `committed` | `publish()` が commit を成立させたか（out 引数） | `publish()` の戻り時 |

`publishInvoked` は `hasOwner` と一致する（`publish()` を呼ぶのは `hasOwner` の
内側だけである）。それでも分けて持つのは、将来 `publish()` の呼び出し条件が
変わったときに、`hasOwner` の意味を書き換えずに済ませるためである。

状態は 3 通りに落ちる。

| 状態 | `hasOwner` | `publishInvoked` | `committed` | 何が起きたか |
|---|---|---|---|---|
| S1 | false | false | 未評価 | Owner を取得できなかった |
| S2 | true | true | false | `publish()` を呼んだが commit が成立しなかった |
| S3 | true | true | true | commit が成立した |

S1 が起きる原因は、OwnerChannel の key 不一致、owner の喪失、enqueue と take の
間の競合である。fallback の契約は §3.8 で確定する。製品の enqueue 経路は
`AudioEngine::enqueueRuntimePublicationFireAndForget`（`AudioEngine.h:6534`）の
1 か所だけで、同じ key で owner を積んでから intent を積む。したがって S1 は
「正常に到達する経路」ではなく、所有権が失われた異常である。registry と
payload からの `newWorld` 復元は、OwnerChannel へ移行する前の経路を残すための
ものであり、現在の製品経路では使われない。

**状態ごとの動作**

| 状態 | Receipt | Recovery Obligation | Healthy 通知 | DSP 遷移 / epoch 前進 |
|---|---|---|---|---|
| S1 | 1 回通知する | `postRecoveryFailureSignal` | 通知しない | 行わない |
| S2 | 1 回通知する | `postRecoveryFailureSignal` | 通知しない | 行わない |
| S3・`obligationId == 0` | 1 回通知する | 何もしない（`resolve` は id 0 で即 false） | 通知する | 行う |
| S3・`obligationId != 0` | 1 回通知する | `Published` で解決する | 通知する | 行う |
| Bootstrap publish | 対象外 | 対象外 | 通知しない（§2.4） | 既存どおり行う |

S1 と S2 で DSP 遷移を止めるのは動作変更である。現行は commit が成立していない
world に対しても `onPublishCompleted` を呼び、新しい DSP を activate している。
S1 では owner を取得できていないため、DSP を activate しても対応する world が
公開されない。S2 では world が `publish()` の中で破棄されるため、`*newWorld` を
参照すると dangling になる（`RuntimePublishExecutor.h:65-67` のコメントが警告している）。
どちらも止める理由になる。

**擬似コード（状態をブロックの外へ写す）**

```cpp
// 提案: RuntimePublishExecutor.h
//   committed を if (hasOwner) の内側で宣言したまま外から参照しない。
//   3 つの事実を外側の変数へ写してから判定する。
const bool hasOwner = static_cast<bool>(owner);
bool publishInvoked  = false;
bool publishCommitted = false;

RuntimeState* oldWorld = nullptr;
if (hasOwner)
{
    const_cast<RuntimeState*>(owner.get())->sealRecursively();
    bool committed = false;                 // publish() の out 引数（スコープは内側）
    publishInvoked = true;
    oldWorld = authority.publish(std::move(owner), metadata, &committed);
    publishCommitted = committed;           // ★ 内側で確定し、外側の変数へ写す
    if (committed)
    {
        bridge.didPublishRuntimeNonRt(*newWorld);
        bridge.willRetireRuntimeNonRt(oldWorld);
        bridge.retirePublishedRuntimeWorldNonRt(oldWorld, false);
    }
}

authority.registry().unregister(intent.sequenceId);

const bool commitSucceeded = publishInvoked && publishCommitted;
```

`publishCommitted` を写す 1 行が要点である。`committed` という名前を外側へ
持ち出すと、S1 のときに「未評価」と「false」の区別が消える。写す変数名を
`publishCommitted` に変えておけば、S1 では初期値 `false` のままであることが
「`publish()` を呼んでいない」を意味すると読める。

### 2.2 3 責務の分離と Receipt の一意性

`onPublishCommitted` から Receipt を外す。3 つの関数に分ける。

| 関数 | 呼ぶ条件 | 行うこと | 行わないこと |
|---|---|---|---|
| `onPublishProcessed(seqId)` | 常に 1 回 | `notifyPublishReceipt(seqId)` | `m_lastObservedSequence` / `m_lastProgressTimestampUs` の更新、Obligation、Healthy |
| `onPublishCommitted(seqId, obligationId)` | commit 成立時 | commit 進捗の更新、`resolveRecoveryObligation(_, Published)`、Healthy 通知の要求 | Receipt、`onPublishProcessed` の呼び出し |
| `onPublishCommitFailed(seqId, obligationId, cause)` | commit 不成立時 | `postRecoveryFailureSignal(obligationId)` | Receipt、`onPublishProcessed` の呼び出し、commit 進捗の更新 |

**Receipt を `onPublishCommitted` に入れない理由**は 2 つある。

1 つは、Receipt の意味が「commit した」ではなく「intent を処理し終えた」だからである。
`PublishReceiptWaiter::waitFor(seqId)` は intent がキューから取り出されて処理が
終わったことを待つ。commit が失敗しても intent は消費済みであり、Receipt を送らないと
呼び出し側は 250 ms 待ってタイムアウトする（`AudioEngine.h:6607`）。
2 つめは、commit の進捗を更新する関数と Receipt を送る関数を分けておくと、
「commit していないのに completed が進む」という取り違えを構造で防げるためである。
`PublishReceiptWaiter` のコメントは committed と completed を別 semantic として
明示している（`AudioEngine.h:4723-4724`）。分離はその宣言に実装を合わせる作業でもある。

**`onPublishCommitted` が `onPublishProcessed` を内包してはならない。** 内包すると
呼び出し順が 1 か所に隠れ、失敗経路で Receipt を落とす変更が入りやすくなる。
呼び出し側が 2 つの関数を順に呼ぶ形にしておけば、片方の呼び出しを消したときに
構造テストで検出できる。

**呼び出し順序**

成功経路:

1. commit の成立を確認する（`commitSucceeded`）
2. `ctx.transition.onPublishCompleted(...)` で DSP を遷移させる
3. `ctx.engine.advanceRetireEpoch()` で retire epoch を進める
4. `onPublishCommitted(seqId, obligationId)` を呼ぶ
5. `onPublishProcessed(seqId)` を呼ぶ

失敗経路:

1. commit の不成立を確認する（`!commitSucceeded`）
2. `onPublishCommitFailed(seqId, obligationId, cause)` を呼ぶ
3. `onPublishProcessed(seqId)` を呼ぶ

Receipt を最後に置くのは、Receipt を受けた producer が「処理が全部終わった」と
みなして次の publish を積むためである。Receipt を先に送ると、DSP 遷移と epoch 前進が
終わる前に次の intent が入り、`commitRuntimePublication` の待ちが早く解ける。
順序を後ろに固定すれば、Receipt の到達は tail の完了を意味する。

**Receipt が常に 1 回であること**は、2 つの分岐が排他で、それぞれが
`onPublishProcessed` を 1 回だけ呼ぶことで成り立つ。分岐の外に置くと 2 回呼ぶ形に
変形できてしまうため、分岐の内側に置く。

### 2.3 commit 失敗時の Recovery Obligation と retry 予算（r2.3 で契約を差し替え）

commit 不成立のとき、Recovery Obligation は `Published` にしない。`Failed` にもしない。

- `RecoveryOutcome` の値を増やさない。現在の 5 値（`Published` / `Failed` /
  `StaleSuperseded` / `Retry` / `ShutdownDiscarded`）をそのまま使う。
- commit 失敗を直接 `Failed` にしない。`Failed` は retry 予算の枯渇だけを表す
  （`ISRRuntimePublicationCoordinator.cpp:1102-1135` の `resolveRecoveryObligation` と、
  `:1189-1218` の裁定で `Failed` を渡す 1 か所だけ）。
- `postRecoveryFailureSignal(obligationId)` を呼ぶ。obligation は `Live` のまま残り、
  `adjudicateRecoveryFailureSignals()` が予算を進める。
- `obligationId == 0`（通常 publish）では `postRecoveryFailureSignal` が
  入口で return する（`:1145-1150`）。分岐を足さなくてよい。

既存の `trySubmitImpl` の publish 失敗経路（`RuntimePublicationOrchestrator.cpp:344`）も
同じ関数を呼んでいる。commit 失敗を同じ扱いにすることで、失敗クラスごとの処理が 1 本になる。

この関数をどのスレッドから呼ぶか、走査と CAS の上限をどうするかは §2.8 で確定する。

#### 2.3.1 Owner 確定の契約（r2.2 から変更）

**retry 契約は「初回 1 回 + retry 最大 4 回 = 合計最大 5 attempt」である。**
r2.2 が書いた「初回 1 + retry 3 = 4 attempt」は不採用とする。

| 語 | 定義（r2.3） |
|---|---|
| 初回 attempt | Recovery Intent を最初に投入し、publish して commit を試みる 1 回 |
| retry attempt | 初回失敗の後に redrive で再投入され、publish して commit を試みる各回 |
| retry 回数 | 初回失敗の後に許される再投入の回数。**最大 4** |
| 合計 attempt | 初回 1 + retry 最大 4 = **最大 5** |
| 終端 | 合計 attempt の上限に達した裁定で `ResolvedFailed` |

Owner 指示のとおり、**予算が成立しない場合でも retry を削減しない。**
削減して「4 attempt で辻褄を合わせる」ことはしない。成立しないなら、
成立しないという事実と算術を明示して判断を求める。これが本章の結論である。

#### 2.3.2 現行実装の予算算術（正規ツリーで確認）

正規ツリー `C:\VSC_Project\ConvoPeq` の実装は、5 attempt を受け付けない。

| 事実 | 実測位置 |
|---|---|
| 予算定数は 4 | `ISRRuntimePublicationCoordinator.h:436` の `static constexpr std::uint8_t kMaxObligationConsecutiveFailures = 4;` |
| 裁定は `adjudicated + pending >= 4` で終端する | `ISRRuntimePublicationCoordinator.cpp:1200-1205` |
| 予算の加算は「裁定のたびに `adjudicated` へ移す」方式 | 同 `:1207-1212`。`pending` を 0 にし `adjudicated = a2` にする CAS |
| 終端 CAS は `pending` と `adjudicated` を 0 に戻す | `ISRRuntimePublicationCoordinator.h:543-566` |

この実装で attempt を数えると次のようになる。

| attempt | commit | signal 後の `pending` | 裁定後 `adjudicated` | 裁定後 `pending` | 状態 |
|---|---|---|---|---|---|
| 1（初回） | 失敗 | 1 | 1 | 0 | Live |
| 2（retry 1） | 失敗 | 1 | 2 | 0 | Live |
| 3（retry 2） | 失敗 | 1 | 3 | 0 | Live |
| 4（retry 3） | 失敗 | 1 | 3 + 1 = 4 → 終端 | 0 | ResolvedFailed |

**4 attempt 目で終端する。** 5 attempt 目に到達する経路が無い。
`kMaxObligationConsecutiveFailures = 4` は「失敗 4 回で終端」であり、
「retry を 4 回許す」ではない。ここが r2.2 の読み違いである。

#### 2.3.3 予算が成立しないことの明示（Owner 判断を求める）

**retry 最大 4 を成立させるには、予算の意味を変える必要がある。** 選択肢は 3 つあり、
どれも設計者だけでは決められない。r2.3 は決めずに並置する。

| 案 | 変更内容 | 帰結 | 懸念 |
|---|---|---|---|
| A | `kMaxObligationConsecutiveFailures` を 4 から 5 へ上げる | 初回 1 + retry 4 = 5 attempt が成立する | 定数の意味が「許容する連続失敗回数」から「合計 attempt 数」へ変わる。既存の RB-55 C2（終端直前で 4）と RB-57 の期待値も同時に変わる。1 つの obligation が `Live` のまま保持される時間が 1 attempt 分延びる |
| B | 終端判定を `adjudicated + pending >= 4` から `adjudicated + pending > 4` へ変える | 5 回目の裁定で初めて終端する | 「4 回失敗したら終端」という現行の意味が「5 回失敗したら終端」に変わる。定数名と判定式が食い違うため、定数名も変える必要がある |
| C | 「retry 4 回」を「初回を含む 5 attempt のうち、初回以外の 4 回」と読み替えず、Owner が 4 attempt へ戻す | 予算を変えない | Owner が r2.2 の 4 attempt 案を明示的に否決しているため、この案は Owner の再判断になる |

**r2.3 の立場**: retry を削減しない。予算の算術を示し、A・B・C のどれを採るかを
Owner の判断に委ねる。判断があるまで、テスト計画の RB-45 は
「5 attempt を期待する検査」として書かず、「attempt 上限が未確定である」ことを
明示した検査にする（試験 §2.3）。

**この節は未解決事項である。** 解決済みとして扱わない。§5.3 の未解決一覧にも再掲する。

### 2.4 Healthy の対象と Snapshot valid の条件（r2.3 で条件を差し替え）

**通常の idle publish は Healthy の対象に含める。** `releaseResources` の idle publish #4 は
DSP の実体を持たない world だが（`AudioEngine.Processing.ReleaseResources.cpp:224-228`）、
「publish が成立した」事実は同じである。除外すると、起動直後から最初の IR 付き publish までの間、
Snapshot が 1 つも作られない。その間の Restore は `InvalidSnapshotSession` で拒否されるため、
結果は「rollback できない」になる。含めれば、少なくとも Learner の現在状態は記録される。

**Bootstrap publish は対象外とする。** Bootstrap は CoordinatorLoop の起動前に行う
同期 publish であり、`executePublish` を通らない。したがって `onPublishCommitted` も通らない。
除外は条件分岐ではなく経路の構造で成り立っている。この構造は r2.2 から変えない。

**通知の入口で `sessionId != 0` を条件にしない。** r1 は `notifyHealthyPublication` の入口で
`noiseShaperLearner->isRunning()` を確認し、false なら何もしない形にしていた。これをやめると、
次の 3 点が変わる。

1. 通知の入口が「受け付けたか」だけを返す純粋な操作になる。
2. `sessionId` と `isRunning()` の判定、および invalid 上書きが worker の 1 か所に集まる。
3. 学習停止中でも `publicationSequence` が進む（Q5 の「古い値を残さない」と一致）。

#### 2.4.1 valid の条件（r2.3 の中心）

**r2.2 の欠陥**: r2.2 は `isValid = (snapshot.sessionId != 0)` とした。ところが
現行 `stopLearning()` は `currentSession_.lifecycle` を変えない（§3.9.1）。
さらに `captureLearnedStateSnapshot()` は `lifecycle == Active` の間 `sessionId != 0` を返す。
したがって次の連鎖が起きる。

1. 学習を停止する（`stopLearning()`）。`lifecycle` は `Active` のまま。
2. 通常の publish が成立し、`notifyHealthyPublication` が呼ばれる。
3. worker が取得し、`sessionId != 0` なので `isValid = true` で書く。
4. **停止済みなのに、古い session の valid な Snapshot が再公開される。**

r2.2 の shutdown 時の invalid 書き込み（契約 2）は、この経路を塞がない。
shutdown の後に publish が成立すれば、また valid が書かれるためである。
`publicationSequence` の後退防止も効かない。sequence は前進しているためである。

**r2.3 の条件**: valid は次の論理積とする。

```cpp
// 提案: AudioEngine::publishHealthySnapshot
const bool learnerRunning = engine.noiseShaperLearner != nullptr
                         && engine.noiseShaperLearner->isRunning();
const bool valid = (snapshot.sessionId != 0) && learnerRunning;
```

- `isRunning()` は `progress.status == Running || WaitingForAudio` である
  （`NoiseShaperLearner.cpp:381-385`）。
- `stopLearning()` は `progress.status` を `Idle` にする（同 `:196-207`）。
  したがって停止後は `isRunning() == false` になり、`valid == false` になる。
- **`isRunning()` は 2 つの atomic の読みであり、`stopLearning()` の完了後に
  false になることが保証される。** `stopLearning()` 自身が `progress.status` を
  `Idle` に書いてから戻るためである。
- **`lifecycle` を根拠にしない。** 現行実装が `stopLearning()` で `lifecycle` を
  変えないという事実（§3.9.1）を前提にしても、条件は成立する。

**なぜ入口ではなく worker で判定するか**: 通知の入口で `isRunning()` を見ると、
「受け付けたか」の意味が状態依存になる。§2.4 の 3 点（純粋な受付、判定の 1 か所集約、
停止中も sequence が進む）を保つため、判定は worker の書き込み直前 1 か所に置く。

#### 2.4.2 4 つのケース（設計と試験で保証する）

| # | ケース | 期待 | 根拠 |
|---|---|---|---|
| V1 | 学習中に publish が成立した | `isValid == true`、`sessionId != 0` | `sessionId != 0` かつ `isRunning() == true` |
| V2 | 停止後の通常 publish が成立した | `isValid == false`、古い valid を再公開しない | `isRunning() == false`。`lifecycle` は `Active` のままだが条件に入らない |
| V3 | shutdown 後の publish | `isValid == false` | slot が `stopAccepting()` 済みで `request` が false。worker も `withOwner()` が false |
| V4 | 古い worker の遅延完了 | `isValid` を `true` に戻せない | 書き込みは `learnerSnapshotMutex_` の内側で、epoch と worker ID を照合してから行う（§3.9.3）。照合に失敗したら書かない |

**V2 が r2.2 で抜けていたケースである。** V2 は「停止後に publish が成立する」という、
実際に起こる順序（`releaseResources` の idle publish #4 は `stopLearning()` の後にある。
`AudioEngine.Processing.ReleaseResources.cpp:151` と `:225`）を突く。

**V4 は「古い worker」を工程で規定する。** 停止要求を出した後に、別の worker が
起動して同じ pipeline に書く可能性は、supervisor が worker ID で書き込みを照合する
ことで排除する（§2.5.4 の項目 6）。

#### 2.4.3 P1-2: 起床方式は 50 ms ポーリングを正式採用

r2 は `wait(50)` と `notify()` を混在させ、通知経路を残したまま「50 ms の
タイムアウトで回復する」と書いた。通知の必要性と RT 安全性を確認しないまま
両方を持つのは設計として不十分である。

**案A（採用）: 50 ms ポーリングのみ。新規要求の通知は行わない。**

| 項目 | 決め |
|---|---|
| 起床 | `wait(50)` のタイムアウトのみ。`notify()` は停止要求のときだけ呼ぶ |
| 最大取得遅延 | 50 ms + 取得 1 回分。要求から Snapshot 更新までの上限 |
| 50 ms の根拠 | 1) 既存 Timer 周期 100 ms（`AudioEngine.Init.cpp:131`）の半分であり、Timer 経由で読む経路より遅くならない。2) `commitRuntimePublication` の receipt 待ち上限 250 ms の 1/5。3) 停止要求の反映遅延の上限でもあり、`waitForThreadToExit(2000)` の 1/40 |
| `notified_` | 持たない。r2 設計の §2.7 に `notified_`（atomic bool）が実在したため、削除する |
| 不要な atomic | `pendingNotify_` のような起床フラグを置かない。`latest_` の比較だけで足りる |
| shutdown 時の起床 | `shutdownHealthySnapshotPipeline()` が `signalThreadShouldExit()` の後に `notify()` を 1 回呼ぶ。待ちを 50 ms 短縮するためだけであり、正しさは timeout が保証する（§3.7） |
| 終了条件 | `threadShouldExit()`、または抽出直前の `slot.isStopping()`。取得中は中断しない（§4.3） |
| 要求の取りこぼし | `latest_` は単調な最大値なので、50 ms 以内の複数要求は最新 1 個に coalesce される。失われるのは「古い seq を取得する機会」だけであり、最新は必ず取得される |

`juce::Thread::notify()` は `defaultEvent.signal()` を呼ぶだけである
（`juce_Thread.cpp:305-308`）。呼ぶ側のスレッドが NonRT である以上、この signal は
待ちを短縮する効果しか持たない。それでも新規要求のたびに呼ばないのは、
**呼ぶ必要が無いから**である。50 ms のポーリングで上限が決まっており、
通知を足しても上限は変わらず、「どちらの経路で起きたか」を説明する状態が増えるだけである。

**案B（不採用）: 要求ごとに `notify()` して即時起床。**

不採用の理由は 2 つある。1 つは、上限が 50 ms から「OS の signal 配送遅延」に
変わり、その遅延をこの設計では保証できないこと。2 つめは、`notify()` を
`onPublishCommitted`（CoordinatorLoop 上）から呼ぶと、待機側と signal 側が交差する
経路が増え、P0-1 で整理した呼び出し鎖の検証対象が広がることである。
即時性が必要になった時点で、遅延の実測とセットで再検討する。

#### 2.4.4 P1-2: 遅延契約（50 ms の意味）

r2.1 は「最大取得遅延は 50 ms + 取得 1 回分」と書いたが、これでは
「要求から Snapshot 取得までが 50 ms 以下」と読める。実際は超え得る。
何が 50 ms で、何が 50 ms でないかを分けて書く。

**50 ms が意味するもの**

50 ms は **worker のポーリング待機周期** である。`wait(50)` のタイムアウト値であり、
それ以上の意味を持たない「待ちの上限」ではない。

**区間の定義**

| 記号 | 区間 | 値 |
|---|---|---|
| T_wait | `wait(50)` が返るまでの待ち | 以下 50 ms（`notify()` で短縮され得る） |
| T_take | `wait` 復帰から `tryTake` が seq を返すまで | マイクロ秒未満（mutex 1 個の比較と代入） |
| T_fetch | `withOwner()` 内の Snapshot 取得と公開 | `captureLearnedStateSnapshot()` 1 回 + `publishHealthySnapshot` 1 回。**上限を主張しない** |
| T_gap | `tryTake` が false だった場合の次周回までの余分 | 0（同じ周回で `wait` に戻る） |

**request 受付から Snapshot 取得までの遅延**

要求が `slot().request(seq)` で受理されてから Snapshot が公開されるまでの時間を
`T_deliver` とすると、次の 3 通りがある。

| 要求の到着時点 | `T_deliver` |
|---|---|
| worker が `wait(50)` 中 | `以下 50 ms + T_take + T_fetch`（残り待ち + 処理） |
| worker が `T_fetch` 中 | `T_fetch` の残り + `T_wait`（以下 50 ms）+ `T_take` + 次の `T_fetch`。**最大で `2 × T_fetch + 50 ms`** |
| worker が停止処理中 | 取得しない（受理されても epoch 不一致で破棄。§3.9.3） |

したがって **「要求から取得まで 50 ms 以下」は主張しない。** 主張するのは
「新しい seq の処理を開始するまでの待ちは最大 50 ms + T_take」であり、
`T_fetch` は含まない。

**処理中に到着した要求の扱い**

`slot_` は単一 latest なので、`T_fetch` 中に届いた複数の要求は最新 1 個に
coalesce される。現在の処理が終わると `lastHandled` を更新して次の周回に入り、
そこで最新を 1 回だけ取る。**取りこぼしは無い**（最新は必ず取る）。
遅延は「現在の処理 1 回分 + 待ち 1 周」になる。

**Snapshot 取得処理時間の扱い**

`T_fetch` は `sessionMutex` を待つ時間を含む。`sessionMutex` の保持には
`resetLearningSession()` の XML I/O が含まれ得る（§3.9.2）。したがって
`T_fetch` に上限は置かない。代わりに次の 2 つで扱う。

1. `T_fetch` 中の `slot().request()` は受理するが、書くのは次周回（上の coalescing）。
2. `detach()` は in-flight 0 を待つため、`T_fetch` の最長は `detach()` の待ち時間になる。
   shutdown は `sessionMutex` を保持しないため、相互待ちにならない（§2.5.2）。

**stop 通知による wait 解除と停止完了までの時間**

- `signalThreadShouldExit()` + `notify()` で `wait(50)` は即座に解除される。
  残り待ちは 0 に近づくが、**保証はしない**（`notify()` の配送は OS 依存）。
- 停止完了は `waitForThreadToExit(2000)` が true を返した時点、または false でも
  `detach()` が戻った時点である（§2.5.6 の完了契約）。上限は 2000 ms + `detach()`。
- `detach()` は in-flight 0 を待つため、`T_fetch` 中なら 1 回分待つ。

**RB-52 の 20 ms / 50 ms との整合**

| RB-52 の計測 | 対象 | この節の記号との関係 |
|---|---|---|
| `runCoordinatorPhase` の最大実行時間 以下 20 ms | CoordinatorLoop の 1 フェーズ | `notifyHealthyPublication` の slot 更新は含む（マイクロ秒未満）。`T_fetch` は含まない（別スレッド） |
| `timerCallback` の最大実行時間 以下 50 ms | Message Thread の 1 周期 | `T_fetch` は含まない（別スレッド） |

**RB-52 の 50 ms と本節の 50 ms は別物である。** 前者は Message Thread の
周期 100 ms の半分、後者は worker のポーリング周期である。同じ数値だが
対象が違う。取り違えないよう、RB-52 の期待値には「Message Thread の 1 周期」と
明記する。


### 2.5 実行主体（専用 worker 1 本）と寿命

状態の取得は専用の NonRT worker スレッド 1 本で行う。CoordinatorLoop から直接
取得しない。Message Thread の Timer でも行わない。既存の `g_saveThreadPool(1)` にも
積まない。複数本の worker も作らない。

不採用の理由は r1 の比較表から変わらない。要点だけ置く。

- CoordinatorLoop で直接取得すると `sessionMutex` の待ちが publish の完了通知に乗る。
- Timer で取得すると Message Thread が止まる。Restore も同じスレッドなので、
  取得中は復旧判断が止まる。
- `g_saveThreadPool` は保存 I/O と競合し、`juce::ThreadPool` は実行順序を約束しない。
- 複数本にすると、順序を守るために結局 1 本目の完了を待つことになる。

#### 2.5.1 r2 の欠陥

r2 は停止を `stopThread(2000)` の 3 行で書き、戻り値 `false` を「スレッドが生存して
いる」と読んで、その場合に Learner と mutex を破棄しない（終了時リーク）とした。
これは 2 点で誤りである。

1. `stopThread(timeout)` の `false` は「待ち時間内に終了しなかった」であり、その直後に
   `killThread()` で**強制終了**している（`JUCE/modules/juce_core/threads/juce_Thread.cpp:245-277`）。
   したがって `false` の後、そのスレッドが動作中とも停止済みとも言えない。どちらも保証しない。
   強制終了されたスレッドは mutex を保持したまま死に得る。
2. 「破棄しない」を正常系に持ち込むと、`~AudioEngine` は Learner を破棄できず、
   `releaseResources` の後続処理にも分岐が要る。リークを正常系の選択肢にした設計である。

**r2.1 は `stopThread` を使わない。** `signalThreadShouldExit()` → `notify()` →
`waitForThreadToExit(timeout)` の順にし、強制終了の経路を持たない。終了しない場合は
後述の `detach()` で安全性を確保して先へ進む。

#### 2.5.2 r2.1 の方式（worker に `AudioEngine` を参照させない）

worker が `AudioEngine&` を持つ限り、「worker が終わったか分からない」は
「`AudioEngine` を破棄してよいか分からない」に直結する。参照を持たせない形に変える。

| 構成物 | 役割 | 持つもの |
|---|---|---|
| `HealthyPublicationSlot` | 最新 sequence 1 個の受け渡し | atomic と mutex のみ。`AudioEngine` 非依存 |
| `HealthySnapshotPipeline` | slot、停止状態、`AudioEngine*` の所有者 | `owner_`、`ownerMutex_`、in-flight 数 |
| `HealthySnapshotWorker`（`juce::Thread`） | 起床して取得する | `std::shared_ptr<HealthySnapshotPipeline>` を**値で**持つ。`AudioEngine&` は持たない |
| `AudioEngine` | 通知を出す | `std::atomic<std::shared_ptr<HealthySnapshotPipeline>>` と `WorkerId`（worker は所有しない） |

`HealthySnapshotPipeline` の `owner_` へのアクセスは `withOwner()` の中だけで行う。
`detach()` は `owner_ = nullptr` にしたうえで、実行中の `withOwner()` が 0 になるまで
待つ。この契約は既存の `OwnerLease`（`src/core/OwnerLease.h`、4,476 B、本作業ツリーでは
未追跡）の `detach()` と同じ形である（`owner_` を消して `inFlight_ == 0` を待つ。
`:64-69`）。**`OwnerLease.h` は正規ツリーに存在しない**（§5.4.2）ため、
「既存の共通部品を使う」とは書かない。同じ契約を `HealthySnapshotPipeline` に
持たせる、という意味である。

**寿命の証明**

1. worker は自分が持つ `shared_ptr` により pipeline の寿命を自分で延ばす。
   したがって worker が動いている間に pipeline が破棄されることはない。
2. `AudioEngine` は `detach()` を呼んでから自分の `shared_ptr` を手放す。`detach()` が
   戻った時点で `owner_` は null であり、worker が `AudioEngine` のメンバに触れる経路は
   `withOwner()` が false を返すことで閉じている。
3. したがって `AudioEngine` は `detach()` の後、worker の生死に関係なく
   Learner・`learnerSnapshotMutex_`・snapshot を破棄できる。
4. T2（2000 ms）で worker が終わらなくても、残るのは pipeline（mutex 1 個・
   `atomic`・`owner_`）と supervisor の entry だけであり、world も Learner も残らない。
   プロセス終了時は §2.5.4 項目 8 の契約で回収する。
5. `detach()` の待ち時間（T3）に**上限を置かない**。in-flight 中の
   `publishHealthySnapshot()` が `learnerSnapshotMutex_` と Learner のセッションロックを
   待つ可能性があり、その保持に XML I/O が含まれ得るためである（§3.9.2）。
   `detach()` を呼ぶ側は `learnerSnapshotMutex_` も Learner のセッションロックも
   保持しない（§4.5.2 のロック順序）。保持したまま呼ぶと相互待ちになる。

#### 2.5.3 10 項目の確定

| # | 項目 | 決め |
|---|---|---|
| 1 | 依存対象一覧 | worker が触れてよいのは `noiseShaperLearner`（null 確認と `captureLearnedStateSnapshot()`）、`learnerSnapshotMutex_` と `lastKnownGoodNoiseShaper_`（`publishHealthySnapshot` 経由）、`publicationSequenceCounter_`（読みのみ）、`isShutdownInProgress()`。これ以外のメンバに触れない |
| 2 | `AudioEngine` 本体の寿命保証 | `detach()` が戻った時点で `owner_ == nullptr`。以後の `withOwner()` は false を返し、engine のメンバを参照しない。engine の破棄は detach の後に無条件で進めてよい |
| 3 | 一体保持方式 | worker が pipeline を `shared_ptr` で保持し、pipeline が engine を detach 可能な形で保持する。worker は engine を保持しない。この向きが要点である（engine → worker の一方向参照にしない） |
| 4 | `releaseResources` | `:147`（`stopLearning()` の `:151` より前）で `shutdownHealthySnapshotPipeline()` を呼ぶ。以後 `notifyHealthyPublication` は false を返す |
| 5 | `~AudioEngine` | `runtimePublicationBridge_.requestShutdown()`（`:205`）の直後で呼ぶ。`releaseResources` 経由で既に停止済みなら冪等に何もしない |
| 6 | timeout false の扱い | `waitForThreadToExit` の false は「待ち時間内に終了しなかった」。kill しない。`detach()` は無条件に実行する。`exited` は観測値として保存するだけで、破棄の可否に使わない |
| 7 | 実際に終了するまで破棄しない仕組み | 2 段構え。(a) pipeline は worker が `shared_ptr` で保持する。(b) **worker オブジェクトは process 寿命の supervisor が所有する**（§2.5.4）。engine はどちらも所有しないため、detach 後ただちに破棄してよい |
| 8 | タイムアウト後も動作中の安全な shutdown 継続条件 | `detach()` が戻っていること（in-flight 0 を観測したこと）。これが満たされれば、worker が動作中でも engine の破棄を続けてよい |
| 9 | `stopLearning` との順序 | shutdown → `waitForThreadToExit` → `detach` → `stopLearning`。`detach` が in-flight を待つので、`stopLearning` の `workerThread.join()` と交差しない |
| 10 | メンバ宣言順と破棄順 | `healthySnapshotPipeline_`（`std::atomic<std::shared_ptr<...>>`）だけを `noiseShaperLearner`（`:3261`）より後に宣言する。worker の `unique_ptr` は engine に置かない（supervisor が所有）。破棄の正しさは状態機械と `detach` が担い、宣言順は根拠にしない |

`waitForThreadToExit` は強制終了しない（`juce_Thread.cpp:227-243`）。`stopThread` との
違いはここだけであり、r2.1 はその違いを設計の前提に据える。

#### 2.5.4 worker の所有者と 8 項目の契約（r2.3 で全面改訂）

r2.2 の supervisor は、worker を 1 個だけ持つ形だった。この形には 8 つの穴がある。
r2.3 は 1 つずつ塞ぐ。**`retiredWorkers_` のような退避用の配列へ移すだけでは不十分である。**
退避しても「誰が・いつ・何を根拠に回収するか」が決まらないためである。

##### 項目 1: worker ごとの一意 ID

supervisor は worker を ID で引く登録簿にする。ID は単調増加で再利用しない。

```cpp
// 提案: HealthySnapshotWorkerSupervisor.h（AudioEngine 非依存）
struct WorkerId
{
    std::uint64_t value = 0;   // 0 は無効。1 から単調増加。再利用しない
    [[nodiscard]] bool valid() const noexcept { return value != 0; }
};

class HealthySnapshotWorkerSupervisor
{
public:
    static HealthySnapshotWorkerSupervisor& instance() noexcept;

    // 起動。成功したときだけ有効な ID を返す。失敗時は ID 0。
    //   startThread() が false を返したら登録しない（項目 7）。
    [[nodiscard]] WorkerId start(std::shared_ptr<HealthySnapshotPipeline> pipeline) noexcept;

    // 停止。対象を ID で一意に指定する（項目 2）。timeout は終了確認まで保持する（項目 3）。
    [[nodiscard]] ShutdownResult stopAndWait(WorkerId id, int timeoutMs) noexcept;

    // 遅延回収。終了確認済みの entry だけを破棄する（項目 3・4）。
    [[nodiscard]] std::size_t reapCompleted() noexcept;

    [[nodiscard]] bool isRegistered(WorkerId id) const noexcept;
    [[nodiscard]] bool workerObjectAlive(WorkerId id) const noexcept;
    [[nodiscard]] std::uint64_t adoptedObjectCount() const noexcept;
    [[nodiscard]] std::uint64_t reapedObjectCount() const noexcept;
    [[nodiscard]] std::uint64_t abandonedObjectCount() const noexcept;
};
```

ID を導入する理由は 3 つある。

1. **停止対象を一意に指定できる。** 「今いる worker を止める」形では、停止要求の後・
   回収の前に別の worker が起動すると、停止がそちらへ届く。
2. **遅延完了した古い worker の書き込みを照合で弾ける。** §3.9.3 の書き込みは
   `workerId` の照合を含む。
3. **複数 Engine で相互干渉しない**（項目 5）。engine は自分が受け取った ID だけを持つ。

##### 項目 2: 停止は対象を一意に指定する

`stopAndWait(id, timeoutMs)` は、その ID の entry だけを止める。

- 他の ID の entry には触れない（signal も notify もしない）。
- 存在しない ID、または ID 0 を渡された場合は `ShutdownResult{found=false}` を返す。
  推測で「今いる worker」を止めない。

##### 項目 3: timeout は終了確認まで保持する

`timeoutMs` は「待つ時間」であり、「諦める条件」ではない。**未終了という事実は
終了を確認するまで entry に残す。**

```cpp
struct Entry
{
    WorkerId id{};
    std::unique_ptr<HealthySnapshotWorker> worker;   // supervisor が所有
    std::shared_ptr<HealthySnapshotPipeline> pipeline;
    bool stopRequested = false;    // signal + notify を発行済み
    bool exitConfirmed = false;    // waitForThreadToExit が true を観測した
    std::uint64_t stopRequestedAtMs = 0;
};
```

- `stopAndWait` が `false`（未終了）を返しても、`stopRequested = true` を残す。
  `stopRequested` を戻したり、entry を消したりしない。
- `exitConfirmed` が true になった entry だけが回収の対象になる（項目 4）。
- **`timeout` を「あきらめて破棄する期限」として使わない。** 破棄してよいのは
  終了を確認した後だけである。

##### 項目 4: 遅延回収の条件と主体

| 項目 | 決め |
|---|---|
| 条件 | `entry.stopRequested == true` かつ `entry.worker->isThreadRunning() == false` |
| 主体 | `supervisor.reapCompleted()` を呼んだスレッド。**worker 自身ではない** |
| 呼ぶ時点 | (a) engine の `start()` の直前、(b) engine の `stopAndWait` の後、(c) supervisor の static 破棄（プロセス終了） |
| 破棄するもの | `entry.worker`（`unique_ptr`）だけ。`pipeline` は shared_ptr の参照が消えるまで残る |
| 記録 | `reapedObjectCount` を 1 増やす |

**worker が自分自身を delete しない。** `juce::Thread::launch` の自己削除方式は使わない。
`run()` の最後で `delete this` をすると、supervisor の `unique_ptr` と二重所有者になる。

##### 項目 5: 複数 Engine で相互干渉しない

- entry は ID ごとに独立である。登録簿は `std::map<WorkerId, Entry>` または
  `std::vector<Entry>` で持つ。1 プロセスに複数の `AudioEngine` が存在しても、
  それぞれが自分の ID の entry だけを操作する。
- `stopAndWait(id)` は ID 一致の entry だけを止める。他の engine の worker は動かない。
- **「プロセスに 1 本だけ」という制約は置かない。** r2.2 は単一 worker を前提にしていたため、
  2 つ目の engine が起動すると 1 つ目の worker を止めるか、起動を拒否するしかなかった。
  r2.3 はどちらもしない。
- `instance()` が単一でも、その中の entry は複数でよい。単一なのは**登録簿**であり、
  **worker** ではない。

##### 項目 6: Pipeline・Engine 関連データの寿命保証

entry が `shared_ptr<HealthySnapshotPipeline>` を持つため、worker が動いている間は
pipeline が生存する。engine のデータは pipeline の `owner_` 越しにしか触れない。

| データ | 所有者 | 寿命の終わり |
|---|---|---|
| `HealthySnapshotWorker` | supervisor の entry | `reapCompleted()` が終了確認後に破棄 |
| `HealthySnapshotPipeline` | worker の `shared_ptr` と engine の `std::atomic<std::shared_ptr>` | 両方の参照が消えた時点 |
| `AudioEngine` 本体 | 呼び出し側 | `detach()` が戻った後に破棄してよい |
| `noiseShaperLearner` / `learnerSnapshotMutex_` / `lastKnownGoodNoiseShaper_` | `AudioEngine` | engine と同じ |

`detach()` が戻った時点で `owner_ == nullptr` かつ `inFlight_ == 0` である（§3.6）。
以後 worker が `withOwner()` を呼んでも false であり、engine のメンバを参照しない。
**entry が pipeline を保持し続けても、engine は保持しない。** この向きが要点である。

##### 項目 7: 起動失敗時は Running として公開しない

```cpp
WorkerId HealthySnapshotWorkerSupervisor::start(std::shared_ptr<HealthySnapshotPipeline> pipeline) noexcept
{
    std::lock_guard<std::mutex> lock(mutex_);
    (void) reapCompletedLocked();                    // 先に終了済みを回収

    auto worker = std::make_unique<HealthySnapshotWorker>(std::move(pipeline));
    HealthySnapshotWorker* raw = worker.get();
    if (!raw->startThread())                          // ★ 起動できなかった
        return WorkerId{};                            //   登録しない・ID を返さない

    // 起動直後に動いていることを確認する。startThread が true でも、
    // 直後に終了している場合は「起動していない」と同じ扱いにする。
    if (!raw->isThreadRunning())
    {
        (void) raw->waitForThreadToExit(0);
        return WorkerId{};                            //   登録しない
    }

    Entry e;
    e.id = WorkerId{ nextId_++ };
    e.worker = std::move(worker);
    e.pipeline = raw->pipelineForSupervisor();        // 所有は worker と共有
    entries_.push_back(std::move(e));
    convo::fetchAddAtomic(adoptedObjectCount_, std::uint64_t{1}, std::memory_order_release);
    return entries_.back().id;
}
```

- **`startThread()` が false のとき、engine は `Running` を公開しない。**
  `startHealthySnapshotPipeline()` は戻り値の `WorkerId` を見て状態を決める。
  無効 ID なら `snapshotPipelineState_` は `NotStarted` のままにする（§3.7）。
- 登録簿に入れる前に起動確認をするため、「Running として公開されたが worker がいない」
  状態は作られない。

##### 項目 8: プロセス終了時の最終回収契約

supervisor の static 破棄で、残っている entry を次の順で処理する。

1. 各 entry に `signalThreadShouldExit()` と `notify()` を発行する。
2. 終了を `waitForThreadToExit(kProcessExitWaitMs)` で待つ。合計の待ちは
   **`kProcessExitWaitMs × entry 数` を上限**とする（1 entry あたり 500 ms を提案）。
3. 終了を確認した entry は `unique_ptr` を破棄する（`reapedObjectCount`）。
4. **終了を確認できなかった entry は破棄しない。** `unique_ptr::release()` で手放し、
   `abandonedObjectCount` を増やしてログに残す。

**4 の理由**: 走行中の `juce::Thread` を破棄すると `~Thread` が `stopThread(-1)` を呼び、
無期限に待つか強制終了する（`juce_core/threads/juce_Thread.cpp:43-58`）。
プロセス終了時点では OS がアドレス空間を回収するため、**意図的に手放す方が安全**である。
`unique_ptr::release()` を通常の回収手段にはしない（Owner 方針）。ここは
「プロセス終了時に限った最終手段」であり、通常経路の `reapCompleted()` は
終了確認後だけ `reset()` する。

**8 項目のまとめ**

| # | 契約 | 検査（試験 §3.5） |
|---|---|---|
| 1 | worker ごとに一意 ID。再利用しない | ID の単調増加と重複なし（A） |
| 2 | 停止は ID で一意に指定 | 2 engine で片方だけ止まる（H） |
| 3 | timeout は終了確認まで保持 | 未終了 entry が残り、後で回収される（D） |
| 4 | 遅延回収の条件と主体が決まっている | `reapCompleted` の呼び出しで `reapedObjectCount` が増える（D） |
| 5 | 複数 Engine で相互干渉しない | 2 engine の同時起動・停止（H） |
| 6 | Pipeline・Engine データの寿命 | `detach` 後の engine 参照 0 回（C・E） |
| 7 | 起動失敗を Running として公開しない | `startThread` 失敗 seam で `NotStarted` のまま（I） |
| 8 | プロセス終了時の最終回収 | 終了確認後は破棄、未確認は手放して計数（D・J） |

#### 2.5.5 shared_ptr メンバの並行 copy/reset（P0-2）

r2.1 は `std::shared_ptr<HealthySnapshotPipeline> healthySnapshotPipeline_` を
「コピーして reset」していた。Producer 側（`notifyHealthyPublication`、
CoordinatorLoop 上）のコピーと、Consumer 側（shutdown、Message Thread）の
`reset()` は同じ `shared_ptr` オブジェクトへの並行アクセスであり、
`std::shared_ptr` の同時読み書きは data race である。

**r2.2 の方式: `std::atomic<std::shared_ptr<...>>` を使う。**

```cpp
// 提案: AudioEngine.h
std::atomic<std::shared_ptr<HealthySnapshotPipeline>> healthySnapshotPipeline_{nullptr};
```

MSVC の STL は `std::atomic<std::shared_ptr<T>>` を特殊化しており、
内部で参照カウントのロックを使って `load` / `store` / `exchange` を安全にする
（`<memory>` の `struct atomic<shared_ptr<_Ty>>`。`is_always_lock_free = false`）。
C++20 で標準化された型であり、`SharedPtrAtomic` の自作は不要である。

| 操作 | 使う API | 理由 |
|---|---|---|
| `notifyHealthyPublication` が pipeline を取る | `load()` | 参照カウントを 1 増やしたコピーを取る。pipeline の破棄はこのコピーが消えるまで延期される |
| shutdown が pipeline を取る | `exchange(nullptr)` | 1 回だけ取り出し、以後の `load()` は nullptr を返す。二重 shutdown の片方だけが pipeline を得る |
| 起動が pipeline を入れる | `store(pipeline)` | engine の初期化は 1 回だけ |

`exchange(nullptr)` が「停止の線形化点」になる。返り値が nullptr なら
「他の呼び出しが既に取り出した」＝「停止処理は既に走っている」と判定できる。
atomic な停止フラグだけでは、この「誰が停止処理を実行するか」を決められない。

**`shared_ptr` の参照カウント操作は NonRT である。** `notifyHealthyPublication` は
CoordinatorLoop（NonRT）から呼ばれるため、参照カウントの atomic RMW を含めて
NonRT の制約で問題ない。RT スレッドからは呼ばない（§2.8.2 の呼び出し鎖）。

#### 2.5.6 shutdown の状態管理・時間契約・デッドロック条件（r2.3 で全面改訂）

atomic フラグ 1 個では「停止中」しか表せず、「停止が完了したか」「同時に 2 回
呼ばれたらどうなるか」を保証できない。状態機械と mutex を置く。

```cpp
enum class SnapshotPipelineState : std::uint8_t
{
    NotStarted = 0,     // 未起動。shutdown は即座に NotStarted を返す
    Running,            // worker が動いている
    Stopping,           // 停止処理を実行中（1 スレッドだけが入る）
    Stopped,            // 停止完了。detach 済み。以後 request は false
    DetachedRunning     // timeout で終了しなかった。detach 済み。worker は supervisor が保持
};
```

| 遷移 | 条件 | 実行者 |
|---|---|---|
| `NotStarted → Running` | `supervisor.start()` が有効 ID を返した | Message Thread（初期化） |
| `NotStarted → NotStarted` | `supervisor.start()` が無効 ID を返した | 同上（起動失敗を公開しない） |
| `Running → Stopping` | `exchange(nullptr)` が非 null を返した | 最初の shutdown 呼び出し |
| `Stopping → Stopped` | `waitForThreadToExit` が true | 同上 |
| `Stopping → DetachedRunning` | `waitForThreadToExit` が false | 同上 |
| それ以外 | `exchange(nullptr)` が nullptr | 何もせず、既存の状態を返す |

```cpp
// 提案: AudioEngine
[[nodiscard]] SnapshotPipelineState AudioEngine::shutdownHealthySnapshotPipeline() noexcept
{
    std::lock_guard<std::mutex> lock(snapshotShutdownMutex_);   // 同時呼び出しを直列化

    if (snapshotPipelineState_ == SnapshotPipelineState::Stopped
        || snapshotPipelineState_ == SnapshotPipelineState::DetachedRunning)
        return snapshotPipelineState_;                            // 冪等

    const std::shared_ptr<HealthySnapshotPipeline> pipeline = healthySnapshotPipeline_.exchange(nullptr);

    if (snapshotPipelineState_ == SnapshotPipelineState::NotStarted && pipeline == nullptr)
        return SnapshotPipelineState::NotStarted;                 // 起動していない

    const WorkerId id = healthySnapshotWorkerId_;                 // 自分の worker だけを止める
    healthySnapshotWorkerId_ = WorkerId{};

    snapshotPipelineState_ = SnapshotPipelineState::Stopping;      // T1 の開始

    if (pipeline != nullptr)
        pipeline->slot().stopAccepting();                          // 以後 request は false

    const auto result = HealthySnapshotWorkerSupervisor::instance()
                            .stopAndWait(id, kSnapshotStopWaitMs); // 対象を一意に指定

    if (pipeline != nullptr)
        pipeline->detach();                                        // in-flight 0 を待つ

    (void) HealthySnapshotWorkerSupervisor::instance().reapCompleted();

    snapshotPipelineState_ = result.exitConfirmed
        ? SnapshotPipelineState::Stopped
        : SnapshotPipelineState::DetachedRunning;
    return snapshotPipelineState_;
}
```

##### shutdown 全体の時間契約（r2.3 で 4 区間に分割）

r2.2 は「2 秒」を shutdown 全体の上限のように読める形で書いた。**そうではない。**
shutdown 全体を T1〜T4 に分け、上限を区間ごとに定義する。

| 区間 | 内容 | 上限 | 備考 |
|---|---|---|---|
| T1 | `stopAccepting()` と `detach()` の前段（状態機械の遷移、`exchange`、flag 操作） | 上限なし（マイクロ秒台。mutex 待ちを含む） | `snapshotShutdownMutex_` の保持は T1〜T4 全体 |
| T2 | `supervisor.stopAndWait(id, 2000)` の待ち | **2000 ms + 観測粒度** | 「worker 1 本の終了待ち」の上限 |
| T3 | `pipeline->detach()` の待ち | **上限なし** | in-flight 中の `captureLearnedStateSnapshot()` の完了を待つ。`sessionMutex` の保持に XML I/O が含まれ得る（§3.9.2） |
| T4 | `reapCompleted()` と状態確定 | 上限なし（終了確認済み entry の破棄のみ） | 終了確認済み entry が無ければ即座に戻る |

**`shutdownHealthySnapshotPipeline()` 全体の上限は T2 + T3 + T4 であり、
T3 に上限を置かないため全体にも上限を置かない。** これが r2.3 の結論である。
「2 秒で shutdown が終わる」とは書かない。

##### `waitForThreadToExit(2000)` は shutdown 全体の 2 秒上限ではない

`juce::Thread::waitForThreadToExit` の実装（`juce_core/threads/juce_Thread.cpp:227-243`）は
次のとおりである。

```cpp
auto timeoutEnd = Time::getMillisecondCounter() + (uint32) timeOutMilliseconds;
while (isThreadRunning())
{
    if (timeOutMilliseconds >= 0 && Time::getMillisecondCounter() > timeoutEnd)
        return false;
    sleep (2);                       // ★ 2 ms 粒度
}
return true;
```

読み取れる事実は 3 つある。

1. **待つ対象は 1 本の worker だけである。** `detach()` も T4 も含まない。
2. **観測粒度は 2 ms である。** したがって 2000 ms を指定しても、実際に戻るのは
   2000 ms より後になり得る。比較が `>` であるため、境界値でも 1 回多く回る。
   上限は「2000 ms + 最大 1 周期（2 ms）」であり、これを T2 の上限に含めた。
3. **false は「終了しなかった」であり、「強制終了した」ではない。**
   `stopThread` と違い `killThread` を呼ばない（同 `:245-277` との差分）。
   したがって false の後も worker は動作中であり得る。だから `detach()` が要る。

##### `sessionMutex` を保持したまま shutdown を呼ぶとデッドロックする

RB-50 B（試験 §2.8）で「`sessionMutex` を保持したまま shutdown を呼ぶ」手順を
r2.2 が書いていた。**この手順は相互待ちになる。**

| 順序 | 何が起きるか |
|---|---|
| 1 | 呼び出しスレッドが `sessionMutex` を保持する |
| 2 | そのスレッドが `shutdownHealthySnapshotPipeline()` を呼ぶ |
| 3 | shutdown が `pipeline->detach()` で in-flight 0 を待つ |
| 4 | in-flight 中の worker は `captureLearnedStateSnapshot()` の中で `sessionMutex` を待っている |
| 5 | 1 の保持が解けないため 4 が進まず、4 が終わらないため 3 が戻らない |

**契約違反とする。** `shutdownHealthySnapshotPipeline()` と `detach()` の呼び出し側は、
`sessionMutex` と `learnerSnapshotMutex_` を保持してはならない。

- 現行の呼び出し位置（`AudioEngine.Processing.ReleaseResources.cpp:151` の
  `stopLearning()` の前、および `~AudioEngine`）は、どちらの mutex も保持していない。
- `stopLearning()` 自身は `sessionMutex` を取らない（§3.9.1）。したがって
  shutdown → `stopLearning()` の順序でも相互待ちにならない。
- 試験では 3 スレッド構成にして、間接保持でも再現しないことを確かめる（試験 §2.8 B）。

**完了契約**

- `shutdownHealthySnapshotPipeline()` が戻った時点で、次が保証される。
  1. `healthySnapshotPipeline_` は nullptr（`exchange` 済み）。
  2. slot は `stopAccepting()` 済みで、`request` は false を返す。
  3. pipeline は `detach()` 済みで、`withOwner()` は false を返す。
  4. 戻り値は `NotStarted` / `Stopped` / `DetachedRunning` のいずれかであり、
     `Stopping` で戻ることはない。
  5. **T2 の後に worker が終了していなくても、engine を破棄してよい**
     （`detach()` 済みであり、worker は engine を参照しない）。
- `releaseResources` と `~AudioEngine` の両方から呼ばれても、2 回目は
  `Stopped` / `DetachedRunning` を返して何もしない（冪等）。
- mutex は「同時に 2 スレッドが入った場合に片方を待たせる」ためだけに使う。
  保持時間は T1〜T4 全体であり、どちらも NonRT である。

**`NotStarted` と `DetachedRunning` の区別が要る理由**

`NotStarted` は「worker が一度も起動していない」であり、`DetachedRunning` は
「起動したが timeout で終了しなかった」である。前者は supervisor に entry が無い。
後者は entry が残っている。この区別が無いと、RB-56 が「残留物があるか」を判定できない。

### 2.6 RB-9 の期待値

RB-9 の期待値を次の 5 点に固定する。**これは方針の承認であり、テストコードの
変更は別途承認を要する。**

| 対象 | 期待値 | 検査方法 |
|---|---|---|
| `NoiseShaperLearner.cpp` の参照 | 0 | `countOf(cpp, "notifyHealthyPublication") == 0` |
| `AudioEngine.h` の宣言 | 1 | `countOf(engineHdr, ...) == 1` |
| `AudioEngine.CtorDtor.cpp` の定義 | 1 | `countOf(engineCtor, ...) == 1` |
| `RuntimePublicationOrchestrator.cpp` の呼び出し | 1 | `countOf(orchestratorCpp, ...) == 1` |
| `AudioEngine.Init.cpp` の呼び出し | 0 | `countOf(engineInit, ...) == 0` |

現在の `C09S7StructuralTests.cpp:243-249` は 3 点だけを見ている。
`cpp` が 0、`engineHdr` が 1、`engineCtor` が 1 である。r2 は 2 点を足す。
`orchestratorCpp` を読む行と `engineInit` を読む行を追加する必要がある。

「宣言 1・定義 1・呼び出し 1」の 3 つが揃うと、参照は必ず 3 件になる。
`worldId` を引数に取らないことは、宣言の文字列に `uint64_t worldId` が
現れないことで検査する。

### 2.7 単一 latest スロットの仕様（sequence 0 の sentinel）

`HealthyPublicationSlot` は `std::mutex` 1 個と `PublicationSequenceId` 1 個で作る。
`PublicationSequenceId` は `std::uint64_t` の別名である
（`ISRRuntimeSemanticSchema.h:198`）。r2 は atomic 2 個（`latest_` と `notified_`）で
書いたが、r2.1 では §4.3 の線形化点を 1 か所にするために mutex 1 個へ変える。

**sequence 0 は sentinel とする。** publish の sequence は 1 から始まる
（`reserveRuntimePublicationIdentity()` が `fetch_add(1) + 1` を返す）。
0 は「まだ何も要求されていない」を表す予約値であり、要求として受理しない。

```cpp
// 提案: src/audioengine/HealthyPublicationSlot.h（エンジン非依存・純粋クラス）
class HealthyPublicationSlot
{
public:
    // 戻り値: 受理したら true。false の理由はカウンタで区別する。
    bool request(convo::isr::PublicationSequenceId seq) noexcept
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (seq == 0)                     // ★ sentinel は受理しない
        {
            droppedZero_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        if (stopping_)
        {
            droppedStopping_.fetch_add(1, std::memory_order_relaxed);
            return false;                 // ★ 停止中は slot に触らない（§4.3）
        }
        // latest_ == 0 は「初回」。それ以外は latest_ より後の seq だけを受理する。
        if (latest_ != 0 && !convo::isr::isAfter(seq, latest_))
        {
            droppedNotNewer_.fetch_add(1, std::memory_order_relaxed);
            return false;                 // 同一 / 古い
        }
        latest_ = seq;
        return true;
    }

    // 戻り値: 取り出せたら true。out に seq を書く。latest_ は消さない。
    bool tryTake(convo::isr::PublicationSequenceId lastHandled,
                 convo::isr::PublicationSequenceId& out) noexcept
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (latest_ == 0)                             // 要求なし
            return false;
        if (lastHandled != 0 && !convo::isr::isAfter(latest_, lastHandled))
            return false;                             // 消費済み / 古い
        out = latest_;
        return true;
    }

    // 停止。同じ mutex の中で stopping_ を立てて latest_ を 0 にする。
    void stopAccepting() noexcept
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
        latest_ = 0;
    }

    [[nodiscard]] bool isStopping() const noexcept
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return stopping_;
    }

private:
    mutable std::mutex mutex_;
    convo::isr::PublicationSequenceId latest_ = 0;   // 0 は空
    bool stopping_ = false;
    std::atomic<std::uint64_t> droppedZero_{0};       // 診断専用（ロック不要）
    std::atomic<std::uint64_t> droppedNotNewer_{0};
    std::atomic<std::uint64_t> droppedStopping_{0};
};
```

`stopAccepting()` と `request()` が同じ `mutex_` を取るため、停止完了後に
`latest_ != 0` になる経路が無い（§4.3 の S1〜S4 / R1〜R5）。

`tryTake` は `latest_` を消さない。理由は、消すと「取り出した後に古い seq が
`request` で受理される」状態が生まれ、RB-46 手順 4（消費済みより古い要求を
拒否し続ける）と矛盾するためである。ワーカーは `lastHandled` を持つので、
同じ seq を二度処理することはない。`latest_` が 0 になるのは
`stopAccepting()` だけである。

したがって「停止完了後に slot が空」は `latest_ == 0` であり、
「取り出し済みだが値が残っている」は `latest_ == 最後に受理した seq` である。
この 2 つは区別でき、後者はワーカーの `lastHandled` と一致していれば問題ない。

**診断カウンタ**（`droppedZero_` / `droppedNotNewer_` / `droppedStopping_`）は
atomic のまま持つ。理由は、失敗の内訳を数えるだけで状態遷移に使わないためである。

r2.1 は「ロックの外で `fetch_add` する」と書いたが、§2.7 のコードは
`mutex_` を取った直後に `fetch_add` している（ロックの内側）。**コードに合わせて
「臨界区間の内側」に統一する。** 内側に置く理由は次の 3 点である。

1. 内訳と状態遷移を同じ臨界区間で観測できる。外に出すと「拒否されたのに
   カウンタが増えていない」瞬間が観測され得る。
2. `request` の臨界区間は数命令であり、`fetch_add` 1 回を加えても
   オーダーは変わらない。
3. 計測点（RB-52）で「slot 更新の時間」を測るとき、カウンタを外に出すと
   測る範囲が曖昧になる。

`fetch_add` を lock-free のまま外に置きたい場合は、`request` が false を返した
後に呼び出し側で数える形に変える。r2.2 は内側で統一する。

### 2.8 P0-1: Failure Signal の RT 安全性

#### 2.8.1 r2 の欠陥

r2 は「commit 失敗時は `postRecoveryFailureSignal` を呼ぶ（§2.3）」とだけ書き、
呼び出し元スレッド・走査回数の上限・CAS 再試行の上限・競合が続いたときの挙動を
書いていない。P0-1 の「Failure Signal の RT 安全性」に対して、設計の答えが無い。

#### 2.8.2 前提の確定（現行ローカルソースで確認）

`executePublish` は `ISRRuntimePublicationCoordinator_ProcessIntent.cpp:155` から
呼ばれ、`processIntent` は `AudioEngine::runCoordinatorPhase`
（`AudioEngine.Threading.cpp:551`）を経て `CoordinatorLoop::run`
（`ISRCoordinatorLoop.cpp:43`）が実行する。`CoordinatorLoop` は
`juce::Thread` であり、`kIntervalMs = 1` の NonRT スレッドである
（`ISRCoordinatorLoop.cpp:45-51`）。

したがって **段階9 で `postRecoveryFailureSignal` を呼ぶ場所は
CoordinatorLoop（NonRT）と RebuildThread（NonRT）だけであり、オーディオスレッド
（RT）ではない。** 既存の関数の前提も「Producer = RebuildThread /
Consumer = CoordinatorLoop」である（`ISRRuntimePublicationCoordinator.cpp:1152`、
`ISRRuntimePublicationCoordinator.h:623`）。

それでも RT 安全性の議論を省略しない。理由は 2 つある。

1. `resolveRecoveryObligation` は「Callable from ISR (onPublishCommitted)」と
   明記されている（`ISRRuntimePublicationCoordinator.h:614-618`）。同じ関数群を
   「NonRT だから無条件に安全」と扱うと既存の記載と衝突する。
2. `RecoveryLifecycleWord` は 16 バイトであり、MSVC では
   `std::atomic<16B>` が STL の lock-pool 実装になる（`h:79-83`）。
   `is_lock_free() == false` が正確な報告である。つまり CAS は
   spin-lock を内側に持つ。「lock-free だから短い」という根拠は使えない。

#### 2.8.3 採用: 案B（NonRT 限定 + 上限付き CAS）

**案A（ISR 直接発行）は採用しない。** 案A を採るには、32 slot の全走査と
無制限 CAS 再試行を含む実行時間の上限を、競合の最悪ケースで示す必要がある。
lock-pool 実装の CAS は競合時に spin し、その待ち時間は他スレッドの
クリティカルセクション長に依存する。上限を示すには、全 CAS 保持者の最長保持時間を
別途証明する必要があり、この設計の範囲を超える。

案A を将来検討する場合の必須条件（記録として残す）:

- slot 走査の最大回数と、その回数で「対象 obligation が見つからない」ことが
  正しい判定になる根拠。
- CAS 再試行の最大回数と、上限に達したときの分類。
- 競合が継続した場合の挙動（signal を捨てるか、呼び出し元へ戻すか）。
- ISR 実行時間の上限値と、その根拠（測定方法を含む）。

**案B の全 9 項目**

| # | 項目 | 決め |
|---|---|---|
| 1 | 発行スレッド | CoordinatorLoop（`onPublishCommitFailed` 経由）と RebuildThread（既存の `trySubmitImpl` 失敗経路）。オーディオスレッドからは呼ばない |
| 2 | 呼び出し鎖の固定 | CoordinatorLoop → `runCoordinatorPhase` → `processIntent` → `executePublish` → `onPublishCommitFailed` → `postRecoveryFailureSignal`。この鎖を構造検査で固定する（§4.4） |
| 3 | 走査回数 | `recoveryAdmissions_.kCapacity`（32）。関数に入った時点で 1 回だけ全 slot を走査し、対象 id を見つけたらその slot だけを CAS で更新する。見つからなければ走査を繰り返さない |
| 4 | CAS 再試行上限 | `kMaxObligationConsecutiveFailures`（4）とは別に `kMaxRecoverySignalCasRetries = 8` を新設する。8 回失敗したら signal を捨て、`recoveryFailureSignalCasExhaustedCount_` を 1 増やす |
| 5 | 競合継続時の挙動 | 捨てる。捨てた事実はカウンタで観測できる。捨てた signal は次の失敗で再び発行され得る。「捨てたから obligation が終端しない」は起きない。終端は retry budget の枯渇だけが起こす |
| 6 | 重複 | 同じ失敗に対して 2 経路が signal を出し得る（C4）。`pending` は 2 増える。これは仕様であり、`adjudicated + pending` の合計で budget を数える設計と整合する |
| 7 | 取りこぼし | slot 再利用後に古い id で呼ばれた場合は `droppedStale`、終端済みなら `droppedTerminal`。既存の分類をそのまま使う |
| 8 | 失敗時の扱い | 「signal を 1 つも積めなかった」は失敗ではない。積めなかった理由をカウンタで分類し、呼び出し元へエラーを返さない（`noexcept`、void） |
| 9 | 実行時間の上限と根拠 | 経路の上限は「32 回の acquire load + 8 回の 16 バイト CAS」。CAS 1 回の保持時間は 16 バイトの compare/copy であり、他スレッドが同じ word を保持するのは `commit` / `adjudicate` / `resolve` の各 1 CAS 分である。絶対上限は測定前に 20 マイクロ秒と固定した（§2.8.5 の (5)）。実測は計1 |

**無制限ループの排除**

現行は `for (;;)` で CAS が成功するまで再試行する（`:1170-1189`）。r2.1 では
再試行回数に上限を置く。上限を置いても安全である理由は、signal が「失われても
次の失敗で再発行される観測値」であり、obligation の終端判定は `adjudicate` の
累積で決まるためである。signal を 1 つ失うと budget の進行が 1 遅れるが、
それは retry 回数が 1 回増える方向であり、早期終端（危険側）には働かない。

**「通常は短時間」と書かない理由**

走査 32 回は「slot 数 × 1 load」であり、CAS 8 回は「同じ word を触る他スレッドの
保持時間」に依存する。後者はこの設計だけでは上限を決められない。したがって
r2.1 は経路の上限（32 load + 8 CAS）を固定し、時間の上限は実測項目として
§5.3 に残す。実測前に「通常は短時間」と書かない。

#### 2.8.4 最悪競合の検証方法

RB-55（テスト計画 §3.4）を次の形にする。

- C1/C4 は adjudication を挟まず `pending == 2` を要求する（P2）。1 を許すと
  「片方の signal が消えた」場合と「裁定に先を越された」場合が区別できない。
- C2 に「発行と裁定の競合」を集約し、裁定が先か発行が先かで期待値を分ける。
- C7「CAS 上限」を追加する。`kMaxRecoverySignalCasRetries` を 1 に落とした seam で、
  2 スレッド同時発行の片方が `casExhausted` で捨てられることを観測する。
  捨てられた側の `pending` が増えないことと、obligation が `Live` のままであることを見る。

「CAS があるから安全」を根拠にしない。観測できる振る舞い（`pending`、
`adjudicated`、各カウンタ）だけを根拠にする。

---

#### 2.8.5 実行時間契約（r2.3 で計測条件を固定）

Owner 指示の 6 項目を 1 つずつ固定する。**測定前に絶対上限を決め、
測定後に動かさない。**

**(1) 計測開始点・終了点**

```cpp
// 計測は関数の内側ではなく、呼び出し側で挟む。関数に計測コードを入れない。
const auto t0 = std::chrono::steady_clock::now();
coordinator->postRecoveryFailureSignal(obligationId);
const auto t1 = std::chrono::steady_clock::now();
const auto elapsedUs = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
```

- 開始点: 呼び出し側が `postRecoveryFailureSignal` へ入る直前。
- 終了点: 関数が戻った直後。
- 計測は RB-55 の C7 にだけ置く。製品コードに計測コードを入れない
  （計測のための分岐や atomic を製品経路に足さない）。

**(2) 計測対象に含める処理・含めない処理**

| 含める | 含めない |
|---|---|
| 引数検査（`obligationId == 0`） | `std::chrono::steady_clock::now()` 自体のコスト |
| 32 slot の acquire load 走査 | テスト側のループ・記録・`peekLifecycleForTest` |
| 対象 slot の 16 バイト CAS 再試行（最大 8 回） | 競合を作るための別スレッドの待機 |
| 失敗分類カウンタの `fetch_add` | ログ出力（製品経路に無い） |
| 関数からの return | RB-55 の 100 回反復の外側 |

**(3) CoordinatorLoop の周期と時間予算の関係**

CoordinatorLoop の 1 ms 周期（`ISRCoordinatorLoop.cpp:45-51` の `kIntervalMs = 1`）は
**参考情報**であり、上限の根拠にしない。理由は 2 つある。

1. 1 周期に複数の intent を処理する。`processIntent` は 1 回の
   `runCoordinatorPhase` でキューを drain するため、1 周期あたりの
   Failure Signal 呼び出し回数は 1 に固定されない。
2. `waitForDrainSignalOrTimeout(1)` は「1 ms 待つ」であり、周期の保証ではない。
   OS のスケジューラ次第で遅れる。

時間予算は「1 回の呼び出し」に対して定義する。周期との関係は
**「1 回の上限 × 1 周期あたりの最大呼び出し回数 以下 周期の一部」** として
別途見積もる。この見積もりは設計の前提ではなく、実装後の観測項目とする。

**(4) 16 バイト atomic の実装方式と競合待ち時間**

`RecoveryLifecycleWord` は 16 バイトであり、MSVC の
`std::atomic<16B>` は STL の lock-pool（`_Atomic_storage` の spinlock）を使う。
`is_lock_free() == false` が正確な報告である（`ISRRuntimePublicationCoordinator.h:79-83`）。
つまり CAS は「spinlock を取る → 16 バイトを compare/copy → 解放」であり、
競合時の待ち時間は **他スレッドのクリティカルセクション長** に依存する。

同じ word を触る経路は次の 4 つである。

| 経路 | 呼び出し元 | 保持する処理 |
|---|---|---|
| `tryInsert` | CoordinatorLoop | payload 書き込み + CAS |
| `postRecoveryFailureSignal` | CoordinatorLoop / RebuildThread | CAS 1 回 |
| `adjudicateRecoveryFailureSignals` | CoordinatorLoop | CAS 1 回 |
| `resolve` | CoordinatorLoop / RebuildThread | CAS 1 回 |

CoordinatorLoop 上の 3 経路は同一スレッドで直列化される。RebuildThread の 2 経路
だけが CoordinatorLoop と競合し得る。したがって CAS の待ち時間の上限は
**RebuildThread が word を保持する最長時間** で決まり、それ以上は待たない。
この「最長時間」は payload 書き込みを含まない（`postRecoveryFailureSignal` と
`resolve` は word の compare/copy だけ）。設計はこの事実を前提にし、
実測値（計1）で桁を確認する。

**(5) 測定前に固定する絶対上限**

| 項目 | 値 | 根拠 |
|---|---|---|
| `postRecoveryFailureSignal` の 1 回あたり絶対上限 | **20 マイクロ秒** | 32 回の acquire load と 8 回の 16 バイト CAS は、どちらも マイクロ秒未満で終わる規模である。20 マイクロ秒は「lock-pool の競合が 1 桁 マイクロ秒に収まる」ことを要求する上限であり、これを超えるなら CAS 以外の待ち（ページフォルト・スケジューラ・別ロック）が入っていると判断できる |
| 判定に使う統計量 | 100 標本の**最大値** | 平均では裾を見逃す |

**この 20 マイクロ秒はハードリアルタイム保証ではない。** 実測最大値が 20 マイクロ秒を
下回っても「観測した範囲で下回った」だけであり、すべての環境・すべての競合で
保証するものではない。逆に 20 マイクロ秒を超えた場合は、上限を動かさずに設計を
見直す（§0.1.8 の実装不可条件 1）。

**(6) 100 回の測定と合否**

| 項目 | 決め |
|---|---|
| 標本数 | 100 回。2 スレッド同時発行（C1 と同じ形）を 100 周期 |
| 記録 | 各標本の マイクロ秒、最大値、中央値、95 パーセンタイル |
| 合格 | 最大値 以下 20 マイクロ秒 |
| 不合格 | 最大値 > 20 マイクロ秒。設計見直し（上限は動かさない） |
| 再測定 | 不合格時に同じ条件で再測定しない。条件を変えたら別の記録として残す |
| 環境 | Release ビルド。Debug は `jassert` と診断コードで遅い |

測定は実装後に行う。現時点では未測定であり、20 マイクロ秒は**測定前に固定した
設計目標**である。この区別を報告書にも書く。

**(7) r2.3 で追加した 4 つの固定条件（Owner 指示 §4 の 8・9）**

r2.2 は標本数と上限だけを決め、次の 4 つを書いていなかった。r2.3 で固定する。

| 条件 | r2.3 の決め | 決めないとどうなるか |
|---|---|---|
| obligation を置く slot | **最終 slot（`kCapacity - 1`）に固定** | 走査は 32 slot を先頭から見るため、先頭に置くと 1 回目の load で見つかり最良ケースを測ってしまう。最終 slot が最悪ケース（32 回目の load）であり、上限の根拠になる |
| CAS 回数の数え方 | **`compare_exchange_strong` の総試行回数**（成功 1 回 + 失敗 n 回）。上限 8 はこの総数 | 「失敗 8 回まで」と読むと、成功を含めて 9 回になり、上限が 1 回緩む。総試行で数える |
| 切り捨て誤差 | `steady_clock` の分解能を先に測る。**1 マイクロ秒未満は 1 マイクロ秒に切り上げる** | `duration_cast<microseconds>` は切り捨てるため、0.9 マイクロ秒が 0 マイクロ秒になり、最大値が過小に出る。切り上げに固定する |
| 標本の扱い | 100 標本のうち**最初の 10 標本を捨てる**（ウォームアップ）。捨てた 10 の最大値も記録する | 初回はページフォルトと分岐予測の影響を受ける。捨てる数を決めないと、捨てるかどうかが結果を見てから変わり得る |

**この 4 つは測定前に固定する。** 測定後に「最終 slot では大きすぎたので中央に変える」
のような変更をしない。変更が必要になったら、別の測定として記録する。

**(8) 100 標本の最大値は絶対保証ではない**

r2.2 は「最大値 以下 20 マイクロ秒」とだけ書き、これが何を意味するかを
限定していなかった。r2.3 は次を明記する。

- 100 標本の最大値は、**観測した 100 回のうちの最大**である。
- これは「すべての実行で 20 マイクロ秒以下になる」ことの証明ではない。
  負荷・CPU・OS の状態が変われば超え得る。
- したがって合格の意味は「この条件で 100 回測った範囲では超えなかった」であり、
  ハードリアルタイムの保証ではない。
- 逆に 20 マイクロ秒を超えた場合は、上限を動かさずに設計を見直す
  （§0.1.8 の実装不可条件 1）。

---

## 3. 実装の形

### 3.1 `executePublish` の末尾

```cpp
// 提案: RuntimePublishExecutor.h（§2.1 の続き）
if (commitSucceeded)
{
    ctx.transition.onPublishCompleted(
        newResolved.valid ? static_cast<AudioEngine::DSPCore*>(newResolved.instance) : nullptr,
        oldResolved.valid ? static_cast<AudioEngine::DSPCore*>(oldResolved.instance) : nullptr,
        p.decision.oldHandle, decision, lifetimeMgr);
    ctx.engine.advanceRetireEpoch();
    ctx.engine.runtimeOrchestrator_->onPublishCommitted(
        intent.sequenceId, intent.payload.publish.recoveryObligationId);
    ctx.engine.runtimeOrchestrator_->onPublishProcessed(intent.sequenceId);
}
else
{
    // S1: Owner 不在 / S2: commit 不成立。原因は cause で区別する。
    const auto cause = hasOwner ? PublishCompletionCause::CommitRejected
                                : PublishCompletionCause::OwnerUnavailable;
    ctx.engine.runtimeOrchestrator_->onPublishCommitFailed(
        intent.sequenceId, intent.payload.publish.recoveryObligationId, cause);
    ctx.engine.runtimeOrchestrator_->onPublishProcessed(intent.sequenceId);
}
```

`PublishCompletionCause` は診断用の新しい型であり、`RecoveryOutcome` とは別である。
`RecoveryOutcome` の値は増やさない。

```cpp
// 提案: RuntimePublicationOrchestrator.h
enum class PublishCompletionCause : std::uint8_t
{
    OwnerUnavailable = 0,   // S1: OwnerChannel から取得できなかった
    CommitRejected          // S2: publish() が commit を成立させなかった
};
```

### 3.2 `onPublishProcessed`

```cpp
void RuntimePublicationOrchestrator::onPublishProcessed(PublicationSequenceId seqId) noexcept
{
    // Receipt だけ。commit 進捗も Obligation も Healthy も触らない。
    engine_.notifyPublishReceipt(seqId);
}
```

### 3.3 `onPublishCommitted`

```cpp
void RuntimePublicationOrchestrator::onPublishCommitted(PublicationSequenceId seqId,
                                                        std::uint64_t recoveryObligationId) noexcept
{
    // commit 進捗（commit が成立した事実だけを反映する）
    convo::publishAtomic(m_lastObservedSequence, seqId, std::memory_order_release);
    convo::publishAtomic(m_lastProgressTimestampUs, getCurrentTimeUs(), std::memory_order_release);

    // Recovery Obligation（id 0 は resolve 側で即 false）
    engine_.runtimePublicationBridge_.resolveRecoveryObligation(
        recoveryObligationId, RuntimeIntentCoordinator::RecoveryOutcome::Published);

    // Healthy 通知の要求（実際の取得は worker）
    (void) engine_.notifyHealthyPublication(seqId);
}
```

`notifyPublishReceipt` は呼ばない。`onPublishProcessed` も呼ばない。

### 3.4 `onPublishCommitFailed` と Receipt の責務（r2.3 で実経路を固定）

`onPublishCommitFailed` の形は r2.2 から変えない。r2.3 は**その前段の実経路**を固定する。

#### 3.4.1 実経路 4 段（正規ツリーで確認した行番号）

`commitRuntimePublication()` → `PublicationExecutor` → `RuntimePublicationOrchestrator` →
`resolveRecoveryObligation()` の順に、何が「成功」と呼ばれているかを並べる。

| 段 | 関数 | 正規ツリーでの位置 | 何を「成功」と呼んでいるか |
|---|---|---|---|
| 1 | `AudioEngine::commitRuntimePublication` | `AudioEngine.h:5276-5310` | **enqueue の成功**。`:5289` の `enqueueRuntimePublicationFireAndForget` が `{ Success, Transferred }` を返したこと。commit ではない |
| 2 | `AudioEngine::enqueueRuntimePublicationFireAndForget` | `AudioEngine.h:5123-5271` | `enqueuePublicationIntent` が true を返したこと（`:5243`）。ここでも commit はしていない |
| 3 | `PublicationExecutor::publishImpl` | `PublicationExecutor.cpp:19-105` | `PublishStageResultTraits::isCommitted(result.stage)` が true だったこと（`:69`）。`isCommitted` は `stage == Success` であり（`AudioEngine.h:4051-4055`）、段 1 の enqueue 成功をそのまま「commit 済み」と読む |
| 4 | `RuntimePublicationOrchestrator::trySubmitImpl` | `RuntimePublicationOrchestrator.cpp:307-308` → `:353` | `executor_.publish` が `PublishResult::Success` を返したこと。その直後の `:353` で `resolveRecoveryObligation(id, Published)` を呼ぶ |
| 5 | `RuntimeIntentCoordinator::resolveRecoveryObligation` | `ISRRuntimePublicationCoordinator.cpp:1102-1135` | `Published` を `ResolvedSuccess` に写し、`recoveryAdmissions_.resolve()` が CAS に勝てば obligation を終端する |

**この 5 段のどこにも「`authority.publish()` が `committed == true` を返した」という
検査が無い。** 段 3 の `isCommitted` は名前だけが commit であり、実際には
enqueue の成否を見ている。したがって **enqueue に成功して commit に失敗した publish は、
段 4 で `Published` として解決される。** これが Owner 指摘 §3.4 の実体である。

r2.2 は段 4 の `onPublishCommitted`（`RuntimePublicationOrchestrator.cpp:376-388`）から
Receipt と `Published` を外す設計にしたが、段 4 の **`:353` の解決**を見落としていた。
`:353` は `trySubmitImpl` の中にあり、`onPublishCommitted` とは別の経路である。

#### 3.4.2 r2.3 の変更（3 点）

**(a) 段 3 の `isCommitted` を「enqueue 成功」と読むことをやめる。**

`PublishStageResultTraits::isCommitted` の名前と意味を分ける。enqueue の成否は
`PublishStageResult::Success` のままにするが、**commit の成否を表す別の値を
`PublishCommitResult` に足す。**

```cpp
// 提案: AudioEngine.h
struct PublishCommitResult {
    convo::PublishStageResult stage;        // enqueue の結果（既存の意味を変えない）
    OwnershipDisposition ownership = OwnershipDisposition::None;
    bool commitConfirmed = false;           // ★ 追加: commit が成立したことを確認したか
};
```

- `enqueueRuntimePublicationFireAndForget` の成功時は `commitConfirmed = false` で返す
  （enqueue しただけで commit はまだ）。
- `commitRuntimePublication` は receipt を待った後、`orchestrator` が記録した
  commit 結果を読んで `commitConfirmed` を埋める。
- **`commitConfirmed` を「receipt が来た」で埋めない。** receipt は「intent を処理し終えた」
  であり、commit の成否ではない（`AudioEngine.h:4136-4158` の INV-ISR-05 が
  committed ≠ completed を明示している）。

**(b) 段 4 の `:353` の `Published` 解決を削除する。**

```cpp
// 現行（正規ツリー RuntimePublicationOrchestrator.cpp:350-353）
juce::Logger::writeToLog("[DIAG] trySubmit: executor_.publish SUCCEEDED gen=" ...);
engine_.runtimePublicationBridge_.resolveRecoveryObligation(
    req.recoveryObligationId, RuntimeIntentCoordinator::RecoveryOutcome::Published);   // ← 削除
```

削除する理由は、`executor_.publish` の成功が enqueue の成功だからである。
`Published` の解決は、commit が成立したことを観測した 1 か所だけが行う。

**(c) `Published` の解決点を 1 か所に固定する。**

| 解決点 | いつ呼ぶか | 呼び出し回数 |
|---|---|---|
| `RuntimePublicationOrchestrator::onPublishCommitted` | `executePublish` が `committed == true` を観測した時（ISR tail） | obligation ごとに最大 1 回 |
| `onPublishCommitFailed` → `postRecoveryFailureSignal` | `committed == false` を観測した時（ISR tail） | attempt ごとに 1 回 |
| `trySubmitImpl` の `Rejected*` 分岐（`:402-405`） | admission で拒否された時 | 拒否ごとに 1 回（`Published` 以外） |

**`Published` を出すのは 1 行目だけである。** 2 行目は `Published` を出さない。
3 行目も `Published` を出さない（`RejectedShutdown` など別の outcome）。

#### 3.4.3 Receipt の責務と呼び出し回数

Owner 指摘の「Receipt の責務と呼び出し回数を排他分岐込みで明確化」を表にする。

| 経路 | 条件 | `onPublishProcessed`（Receipt） | `onPublishCommitted` | `onPublishCommitFailed` | `Published` 解決 |
|---|---|---|---|---|---|
| K1 | `hasOwner == true` かつ `committed == true` | **1 回** | 1 回 | 0 回 | **1 回** |
| K2 | `hasOwner == true` かつ `committed == false` | **1 回** | 0 回 | 1 回 | 0 回 |
| K3 | `hasOwner == false`（S1） | **1 回** | 0 回 | 1 回（`OwnerUnavailable`） | 0 回 |
| K4 | admission 拒否（publish に到達しない） | **0 回** | 0 回 | 0 回 | 0 回 |

- K1〜K3 は `executePublish` の中の排他分岐であり、**それぞれが `onPublishProcessed` を
  1 回だけ呼ぶ**。分岐の外に置かない（r2.2 の §2.2 から維持）。
- **K4 は Receipt を送らない。** publish に到達していないため、producer は
  `commitRuntimePublication` の enqueue 時点で既に戻っている（`:5258` の
  `{ Failed, CallerDestroy }` 経路）。Receipt を待つ経路に無い。
- **`commitRuntimePublication` の receipt 待ち（`:5300-5307`）は K1〜K3 のすべてで成立する。**
  `waitForPublishReceipt` は Receipt が来れば true、来なければ 250 ms で timeout する。
  commit が失敗しても Receipt は来るため、**timeout は「Receipt が無い」ことを意味し、
  「commit が失敗した」ことを意味しない。** この 2 つを取り違えない。
- **Receipt の到着は commit の成立を意味しない。** `commitConfirmed` は別に読む（(a)）。

#### 3.4.4 commit 失敗時に行わないこと（r2.2 から維持）

commit が成立しなかったとき、次を**行わない**。

| 行わないこと | 理由 |
|---|---|
| DSP 遷移（`ctx.transition.onPublishCompleted`） | 公開されていない DSP を activate しない |
| Retire Epoch の前進（`advanceRetireEpoch`） | 公開されていない world のために retire を進めない |
| `Published` としての obligation 解決 | §3.4.2 (b)(c) |
| Healthy 通知（`notifyHealthyPublication`） | commit していない publish を Healthy にしない |
| commit 進捗の更新（`m_lastObservedSequence` / `m_lastProgressTimestampUs`） | commit していない |

**逆に、行うこと**は `postRecoveryFailureSignal(obligationId)` の 1 つだけである。
`RecoveryOutcome` の値を増やさない。`Failed` も直接は出さない（予算枯渇の裁定だけが出す）。

#### 3.4.5 証明の形（実装後に検査する命題）

「commit 失敗時に `Published` として解決されない」を、次の 3 つの命題に分ける。
試験 §3.3（RB-54）と §2.2（RB-44）がこれを検査する。

| # | 命題 | 検査方法 |
|---|---|---|
| P1 | `Published` を渡す呼び出しは、`committed == true` を観測した後にだけ存在する | 構造: `RecoveryOutcome::Published` の出現が `onPublishCommitted` の 1 か所だけ |
| P2 | commit 失敗の publish では `onPublishCommitted` が呼ばれない | 実行: seam で commit を失敗させ、`onPublishCommitted` の呼び出し回数 0 を観測 |
| P3 | commit 失敗の publish では `postRecoveryFailureSignal` が 1 回だけ呼ばれる | 実行: 同上、signal 回数 1 を観測 |

**P1 は「enqueue 成功＝commit 成功」の混同を構造で排除する検査である。**
r2.2 は P2 と P3 だけを書いており、P1 が無かった。P1 が無いと、
`trySubmitImpl` の `:353` のような別経路が復活しても検出できない。

### 3.5 `notifyHealthyPublication`（r2.3）

```cpp
// 提案: AudioEngine.h
[[nodiscard]] bool notifyHealthyPublication(
    convo::isr::PublicationSequenceId publishedSequence) noexcept;
```

```cpp
bool AudioEngine::notifyHealthyPublication(
    convo::isr::PublicationSequenceId publishedSequence) noexcept
{
    // 入口では sessionId も isRunning() も見ない。判定と invalid 上書きは worker の責務。
    // 停止判定と slot 更新の線形化点は slot().request() の内側 1 か所（§4.3）。
    //   ★ r2.1 は pipeline->request() と書いていたが、クラス定義に forwarder は無い。
    //     呼び出しは pipeline->slot().request() に統一する（Owner 指示 §3.2）。
    const std::shared_ptr<HealthySnapshotPipeline> pipeline = healthySnapshotPipeline_.load();
    if (pipeline == nullptr)
        return false;                                  // 未起動 / 停止済み
    return pipeline->slot().request(publishedSequence);
}
```

**API の統一**

| 呼び出し | r2.1 | r2.2 |
|---|---|---|
| 受付 | `pipeline->request(seq)`（クラス定義に無い） | `pipeline->slot().request(seq)` |
| 停止 | `pipeline->stopAccepting()`（同上） | `pipeline->slot().stopAccepting()` |
| 状態 | `pipeline->isStopping()`（同上） | `pipeline->slot().isStopping()` |

`HealthySnapshotPipeline` に forwarder は設けない。理由は、forwarder を置くと
「pipeline が受付の責務を持つ」ように読め、責務表（§2.2）と食い違うためである。
pipeline の責務は engine 参照の attach/detach/withOwner だけであり、
受付は slot の責務である。

`healthySnapshotPipeline_.load()` は `std::atomic<std::shared_ptr>` の load であり、
参照カウントを 1 増やしたコピーを返す（C++20）。`pipeline` の寿命はこのローカル
コピーが保持するため、直後に shutdown が `exchange(nullptr)` しても
`slot().request()` は安全である（§2.5.5）。

r2 は `request` を「atomic の更新だけ」と書いた。atomic 1 個では
「停止判定」と「slot 更新」が別の線形化点になり、停止完了後に値が残り得る（P1-1）。
mutex 1 個にまとめて 1 点にする。競合の範囲は 1 publish の完了通知であり、
CoordinatorLoop の 1 ms 周期に対して無視できる。

**学習停止中も slot は開いている（r2.3）。** 通知の入口で `isRunning()` を見ないため
（§2.4）、学習を停止しても `notifyHealthyPublication` は受理し得る。受理された要求は
worker が取得し、`publishHealthySnapshot` が `isRunning() == false` を見て
`isValid = false` で書く（V2）。**受理と valid は別である。** 入口で止めない理由は
「停止中でも `publicationSequence` を進め、古い valid を残さない」ためである。

### 3.6 `HealthySnapshotPipeline` と `HealthySnapshotWorker`

```cpp
// 提案: HealthyPublicationSlot.h（AudioEngine 非依存）
//   本体は §2.7 に書いた。ここでは利用面だけを再掲する。
class HealthyPublicationSlot
{
public:
    [[nodiscard]] bool request(convo::isr::PublicationSequenceId seq) noexcept;   // 受理
    [[nodiscard]] bool tryTake(convo::isr::PublicationSequenceId lastHandled,
                              convo::isr::PublicationSequenceId& out) noexcept;   // 取出
    void stopAccepting() noexcept;                 // 受付停止。latest_ を 0 にする
    [[nodiscard]] bool isStopping() const noexcept;
private:
    mutable std::mutex mutex_;                     // request / tryTake / stopAccepting の直列化
    convo::isr::PublicationSequenceId latest_ = 0; // 0 は空
    bool stopping_ = false;
    std::atomic<std::uint64_t> droppedZero_{0};     // 臨界区間の内側で加算（§2.7）
    std::atomic<std::uint64_t> droppedNotNewer_{0};
    std::atomic<std::uint64_t> droppedStopping_{0};
};

// 提案: HealthySnapshotPipeline.h（AudioEngine* を withOwner で持つ）
class HealthySnapshotPipeline
{
public:
    void attach(AudioEngine* owner) noexcept;

    // 以後の withOwner() を no-op にし、実行中の withOwner() の完了を待つ。
    // 戻ったとき owner_ == nullptr かつ inFlight_ == 0 である。
    void detach() noexcept;

    template <typename Fn>
    bool withOwner(Fn&& fn);       // OwnerLease と同じ契約（detach で in-flight を待つ）

    HealthyPublicationSlot& slot() noexcept;       // 受付と停止は slot が持つ

private:
    mutable std::mutex ownerMutex_;
    std::condition_variable drained_;
    AudioEngine* owner_ = nullptr;
    std::size_t inFlight_ = 0;
    HealthyPublicationSlot slot_;
};

// 提案: HealthySnapshotWorker.h
class HealthySnapshotWorker : public juce::Thread
{
public:
    // pipeline を値で持つ。AudioEngine& は持たない。
    explicit HealthySnapshotWorker(std::shared_ptr<HealthySnapshotPipeline> pipeline) noexcept;
    void run() override;
private:
    std::shared_ptr<HealthySnapshotPipeline> pipeline_;   // 寿命は worker が延ばす
};

// 提案: HealthySnapshotWorkerSupervisor.h（§2.5.4 の契約を型で表す）
//   worker オブジェクトの所有者。engine は所有しない。
struct ShutdownResult
{
    bool found = false;            // 指定 ID の entry が存在した
    bool exitConfirmed = false;    // waitForThreadToExit が true を観測した
};

class HealthySnapshotWorkerSupervisor
{
public:
    static HealthySnapshotWorkerSupervisor& instance() noexcept;

    // 起動。失敗時は WorkerId{}（value == 0）を返し、entry を残さない（§2.5.4 項目 7）。
    [[nodiscard]] WorkerId start(std::shared_ptr<HealthySnapshotPipeline> pipeline) noexcept;

    // 停止。対象を ID で一意に指定する（項目 2）。timeout は終了確認まで保持する（項目 3）。
    [[nodiscard]] ShutdownResult stopAndWait(WorkerId id, int timeoutMs) noexcept;

    // 遅延回収。終了確認済みの entry だけを破棄する（項目 4）。
    [[nodiscard]] std::size_t reapCompleted() noexcept;

    [[nodiscard]] bool isRegistered(WorkerId id) const noexcept;
    [[nodiscard]] bool workerObjectAlive(WorkerId id) const noexcept;
    [[nodiscard]] std::uint64_t adoptedObjectCount() const noexcept;
    [[nodiscard]] std::uint64_t reapedObjectCount() const noexcept;
    [[nodiscard]] std::uint64_t abandonedObjectCount() const noexcept;

private:
    struct Entry
    {
        WorkerId id{};
        std::unique_ptr<HealthySnapshotWorker> worker;
        std::shared_ptr<HealthySnapshotPipeline> pipeline;
        bool stopRequested = false;
        bool exitConfirmed = false;
        std::uint64_t stopRequestedAtMs = 0;
    };

    mutable std::mutex mutex_;
    std::vector<Entry> entries_;          // ID ごとに独立（複数 Engine で共有しても干渉しない）
    std::uint64_t nextId_ = 1;            // 単調増加。再利用しない
};
```

`run()` は次の形にする。`withOwner()` が false を返したら何もせず抜ける。
engine のメンバに触れるのは `withOwner()` の中だけである。

```cpp
void HealthySnapshotWorker::run()
{
    convo::isr::PublicationSequenceId lastHandled = 0;
    while (!threadShouldExit())
    {
        // 通知は待たない。50 ms のポーリングだけ（§2.4.3 の案A）。
        wait(50);
        if (threadShouldExit())
            break;

        auto& slot = pipeline_->slot();
        if (slot.isStopping())
            break;                              // 受付停止後は取得を始めない

        convo::isr::PublicationSequenceId seq = 0;
        if (!slot.tryTake(lastHandled, seq))
            continue;

        // epoch はここで 1 回だけ読む。書き込み側でもう一度読み直す（§3.9.3 の契約 2）。
        const auto ran = pipeline_->withOwner([&](AudioEngine& engine) noexcept
        {
            if (engine.isShutdownInProgress())
                return;
            const auto epochAtTake = engine.healthySnapshotEpoch();
            engine.publishHealthySnapshot(workerId_, epochAtTake, seq);
        });
        if (!ran)
            break;                              // detach 済み: engine を触れない
        lastHandled = seq;
    }
}
```

**r2.2 との違い**: r2.2 は `captureLearnerSnapshotForHealthyPublication()` を
`withOwner()` の中で呼び、取得の前後で epoch を 2 回読んで比較した。
r2.3 は取得そのものを `publishHealthySnapshot()` の内側（`learnerSnapshotMutex_` の
臨界区間）へ移した。epoch の読み直しと書き込みが同じ区間に入るため、
「2 回目の確認直後に shutdown」の窓が無い（§3.9.3）。

`publishHealthySnapshot()` は §3.9.3 の契約 2 に示したとおりである。要点だけ再掲する。

- `learnerSnapshotMutex_` を取る（線形化点）。
- その内側で epoch を読み直し、`epochAtTake` と一致しなければ書かない。
- `healthySnapshotWorkerId_` と `writerId` を照合し、一致しなければ書かない。
- `noiseShaperLearner->isRunning()` を読み、`isValid = (sessionId != 0 && isRunning)`。
- `publicationSequence` が後退するなら書かない。
- 4 要素・state・`isValid` をまとめて書く。invalid でも書く。

### 3.7 起動と停止の手順（r2.3）

```cpp
// 提案: AudioEngine
//   releaseResources の stopLearning() より前（:147 付近）で停止を呼ぶ。
//   ~AudioEngine では requestShutdown()（:205 付近）の直後で呼ぶ。
//   2 回目以降は冪等（§2.5.6 の状態機械）。

// --- 起動時 ---
void AudioEngine::startHealthySnapshotPipeline() noexcept
{
    auto pipeline = std::make_shared<HealthySnapshotPipeline>();
    pipeline->attach(this);
    healthySnapshotPipeline_.store(pipeline);                 // atomic store

    // ★ 起動失敗を Running として公開しない（§2.5.4 項目 7）。
    const WorkerId id = HealthySnapshotWorkerSupervisor::instance().start(pipeline);
    if (!id.valid())
    {
        healthySnapshotPipeline_.store(nullptr);               // 起動しなかったので戻す
        snapshotPipelineState_ = SnapshotPipelineState::NotStarted;
        return;
    }

    healthySnapshotWorkerId_ = id;                            // 自分の worker の ID を保持
    snapshotPipelineState_ = SnapshotPipelineState::Running;
}
```

| 段 | 処理 | 対象 | 失敗時の扱い |
|---|---|---|---|
| 1 | `supervisor.start(pipeline)` | worker の起動 | 無効 ID を返したら `NotStarted` のまま。engine は Running を公開しない |
| 2 | `slot().stopAccepting()` | 受付 | 失敗しない（void）。以後 `request` は false |
| 3 | `epoch` の前進（`fetchAdd(+1)`） | 停止の世代 | 失敗しない。以後の書き込みは epoch 不一致で弾かれる |
| 4 | `supervisor.stopAndWait(id, 2000)` | 自分が起動した worker だけ | false は「終了しなかった」であり「失敗」ではない。entry は残す |
| 5 | `pipeline->detach()` | engine 参照 | 戻るまで待つ。in-flight 0 を観測して戻る |
| 6 | `supervisor.reapCompleted()` | 終了済み entry | 終了確認済みだけを破棄する |
| 7 | 状態確定（`Stopped` / `DetachedRunning`） | 状態機械 | - |

**r2.2 との違い**

| 項目 | r2.2 | r2.3 |
|---|---|---|
| worker の所有者 | supervisor（1 個の `unique_ptr`） | supervisor（ID ごとの entry） |
| 停止の対象指定 | 引数なし（今いる worker） | `WorkerId` で一意に指定 |
| 起動失敗 | 考慮なし（常に Running） | 無効 ID を返し、`NotStarted` のまま |
| 遅延回収 | 次の `start` か `stopAndWait` | `reapCompleted()` を明示的に呼ぶ |
| 複数 Engine | 単一 worker 前提で干渉 | ID ごとに独立 |
| プロセス終了 | `stopThread(-1)` で待つ | 終了確認後は破棄、未確認は手放して計数 |
| 停止の時間契約 | 「2 秒」とだけ | T1〜T4 に分割。T3 は上限なし |
| `NotStarted` の意味 | 「worker が一度も起動していない」だけ | 起動失敗も含む |
| 状態の値 | 5 値（`NotStarted`/`Running`/`Stopping`/`Stopped`/`DetachedRunning`） | 同じ 5 値（意味を明確化） |

### 3.8 P1-3: OwnerChannel fallback の契約（r2.3）

#### 3.8.1 現行の fallback（現行ソースで確認）

`executePublish` は owner を取得できなかった場合、次の順で `newWorld` を復元する。

```cpp
// 現行: RuntimePublishExecutor.h:42-45
const auto* newWorld = owner ? owner.get()
                             : static_cast<const RuntimeState*>(authority.registry().lookup(intent.sequenceId));
if (newWorld == nullptr)
    newWorld = static_cast<const RuntimeState*>(p.newWorld);
```

`registry.lookup` は `PendingPublishRegistry::lookup`（`RuntimeWorldAuthority.h:51-61`）
であり、64 entry の全走査である（`kPendingPublishCapacity = 64`）。`p.newWorld` は
enqueue 時に必ず設定される（`AudioEngine.h:6555`）。

#### 3.8.2 診断 consumer は存在しない（Owner 指示 §2.6）

r2.1 は「診断のために維持する」と書いた。現行ソースで確認したところ、
**fallback で得た参照を読む診断 consumer は存在しない。**

| 確認 | 結果 |
|---|---|
| `registry().lookup` の呼び出し | `RuntimePublishExecutor.h:43` の 1 か所だけ。返り値は `publish()` の引数決定にのみ使われる |
| fallback 値のログ出力 | 無い。`newWorld` を読むのは `bridge.didPublishRuntimeNonRt(*newWorld)`（commit 成功時のみ）と `D127_TAIL` の診断（同じく commit 成功時のみ） |
| fallback 値の診断カウンタへの加算 | 無い |
| `hasOwner == false` の診断 | `onPublishCommitFailed(..., OwnerUnavailable)` の `cause` のみ |

つまり、S1 で fallback が非 null を返しても、**その値はどこにも記録されず、
どこにも表示されない**。`publish()` は `hasOwner` が false なので呼ばれない。
「診断対象を特定するため」という r2.1 の説明は、現行コードに受け皿が無い。

#### 3.8.3 r2.2 の提案: fallback を削除する

**提案: `executePublish` の 2 段 fallback を削除し、`owner` だけを使う。**

```cpp
// 提案: RuntimePublishExecutor.h
auto owner = authority.ownerChannel().take(key);
const bool hasOwner = static_cast<bool>(owner);

// fallback を削除。S1 では newWorld を参照しない（DSP 遷移もしない）。
RuntimeState* oldWorld = nullptr;
if (hasOwner)
{
    /* 既存どおり。*newWorld は owner から取る。 */
}
authority.registry().unregister(intent.sequenceId);
```

**削除する理由**

1. 診断 consumer が無い（§3.8.2）。残す実益が無い。
2. fallback が非 null を返しても `publish()` に渡さない（r2.1 と同じ）ため、
   動作に影響しない。
3. `registry().lookup` は 64 entry の全走査であり、S1 のたびに払うコストが
   見返り（無い）に対して高い。
4. `p.newWorld` の参照を残すと、「owner が無くても world はある」という誤読を招く。
   所有権が enqueue 側にあることを型で表すには、`owner` だけを持つ方が正しい。

**削除の影響**

| 経路 | 影響 |
|---|---|
| S3（commit 成立） | 無し。`owner.get()` を使う（現行どおり） |
| S1（Owner 不在） | `newWorld` を参照しない。DSP 遷移もしない。`unregister` は現行どおり |
| S2（commit 不成立） | 無し。`publish()` が world を破棄する |
| `PendingPublishRegistry` | `registerPublish`/`unregister` は残る（enqueue 側が使う）。`lookup` の呼び出しだけが消える |

`PendingPublishRegistry::lookup` 自体を消すかは別判断とする。テスト
（`ISRSoakTests.cpp:415-453`）が `lookup` を直接使っており、そちらは
registry の単体契約として残す価値がある。r2.2 は「`executePublish` からの
呼び出しを消す」までを提案する。

#### 3.8.4 所有権回収の契約（維持する部分）

fallback を削除しても、S1 の所有権回収は変わらない。契約を明示する。

| 事象 | owner の所在 | 回収責任 |
|---|---|---|
| enqueue 成功 → take 成功（S3） | `executePublish` が取得し、`publish()` へ move | `publish()` が消費 |
| enqueue 成功 → take 失敗（S1） | OwnerChannel の slot に残る | **OwnerChannel が保持し続ける。** `drainAllNonRt` が shutdown 時に回収する（`AudioEngine.Processing.ReleaseResources.cpp:1045-1061`） |
| enqueue 失敗（channel full / key 重複） | 呼び出し側（`enqueueRuntimePublicationFireAndForget`）が `take` で取り戻し、`CallerDestroy` を返す | enqueue 側の `ScopeExit` rollback（`AudioEngine.h:6577-6583`） |
| enqueue 後の intent queue full | enqueue 側が `take` で取り戻す（`AudioEngine.h:6579-6583`） | 同上 |

**key mismatch の扱い**: `OwnerChannel::take` は key が一致しない slot を
drain しない（`OwnerChannel.h:107-108`）。したがって S1 で owner が slot に
残ったままでも、別の key の take が誤ってそれを取得することはない。
残った owner は `drainAllNonRt`（shutdown、producer/consumer 静止後）だけが回収する。

**pending registry の unregister と owner 所有権の関係**

`unregister` は registry の entry を消すだけで、owner の所有権に触れない。
r2.1 の fallback は「owner が無いときに registry から world を探す」経路だったため、
この 2 つが同じ世界を指すように見えた。fallback を削除すると、
`unregister` は「registry の後始末」だけになり、所有権の話と分離される。

### 3.9 Snapshot 取得時の Learner 停止契約（Owner 指示 §3.2・§3.3）

#### 3.9.1 本作業ツリーで確認した事実（r2.1 の前提の誤り）

**この節の行番号はすべて本作業ツリー `C:\VSC_Project\integ\ConvoPeq` のものである。**
正規ツリー `C:\VSC_Project\ConvoPeq` には `currentSession_` も
`captureLearnedStateSnapshot()` も存在しないため、この節の事実は正規ツリーでは
確認できない（§5.4.2・§5.5）。

r2.1 は「学習停止中は `captureLearnedStateSnapshot()` が `sessionId = 0` を
返すため、結果として invalid になる」と書いた。**現行ソースではこれは成り立たない。**

`NoiseShaperLearner::stopLearning()`（`NoiseShaperLearner.cpp:280-291`）は
`workerState` と `progress.status` を `Idle` にし、`pendingResume` と
`errorMessage` をクリアするだけで、`currentSession_.lifecycle` を変えない。

```cpp
// 現行: NoiseShaperLearner.cpp:280-291
void NoiseShaperLearner::stopLearning()
{
    convo::publishAtomic(workerState, WorkerState::Stopping, ...);
    shutdownWorkerThread();
    convo::publishAtomic(workerState, WorkerState::Idle, ...);
    convo::publishAtomic(pendingResume, false, ...);
    convo::publishAtomic(progress.status, Status::Idle, ...);
    convo::publishAtomic(errorMessage, nullptr, ...);
    // currentSession_.lifecycle は触らない
}
```

`currentSession_.lifecycle` を `Active` 以外へ書く経路は `abortSessionInitialization()`
（`:2019-2030` → `Failed`）だけであり、`stopLearning()` は通らない。
したがって **停止後も `lifecycle == Active` が残り、`captureLearnedStateSnapshot()`
は `sessionId != 0` の Snapshot を返し続ける**（`NoiseShaperLearner.cpp:2650-2658`）。

r2.1 の「停止中は invalid」は、`isRunning()` を別途見ることを前提にした記述だった。
しかし §2.4 で「通知入口では `isRunning()` を見ない」と決めたため、
worker が `isRunning()` を見ない限り、停止後も valid な Snapshot が書かれる。
r2.1 の RB-50（学習停止中も invalid で上書き）は、この設計では通らない。

#### 3.9.2 本作業ツリーでの第 2 の事実: `sessionMutex` 保持中の XML I/O

**この節の行番号も本作業ツリーのものである。** 正規ツリーの
`resetLearningSession()`（`:1148-1178`）は `historyMutex` だけを取り、
XML の読み込みを行わない。**`sessionMutex` は本作業ツリーの C09S-7 段階6〜8 で
追加されたものであり、正規ツリーには無い。**

`captureLearnedStateSnapshot()` は `sessionMutex` を保持したまま `getState()` を
呼ぶ（`NoiseShaperLearner.cpp:2645-2647`）。`getState()` は `optimizerMutex` を取る。
この経路自体は短い。しかし `resetLearningSession()` は **同じ `sessionMutex` を
保持したまま** `loadLearnedStateUnlocked()` を呼び、その中で
`convo::safeinput::parseXmlFile(file)` を実行する（`:2179`、`:2233`、`:2693`）。

つまり `sessionMutex` の保持時間には **XML のファイル I/O とパースが含まれる**。
worker が `captureLearnedStateSnapshot()` で `sessionMutex` を待つと、
待ち時間は「XML 1 回分」になり得る。r2.1 の §2.5.2 は「in-flight 0 を待つ時間は
`captureLearnedStateSnapshot()` 1 回分」と書いたが、実際は
「XML パース 1 回分を含み得る」であり、過小評価だった。

#### 3.9.3 r2.3 の契約（epoch の確認と書き込みを同じ臨界区間に入れる）

r2.2 は epoch を「取得の前」と「取得の後」の 2 回読み、その後に書き込みを置いた。
**2 回目の確認と書き込みが別の操作であり、その間に shutdown が入れる。**
r2.3 は確認と書き込みを 1 つの臨界区間に入れ、線形化点を 1 か所にする。

**契約 1: engine が停止の世代を持つ。**

```cpp
// 提案: AudioEngine
std::atomic<std::uint64_t> healthySnapshotEpoch_{0};   // shutdown ごとに +1
[[nodiscard]] std::uint64_t healthySnapshotEpoch() const noexcept;
```

- shutdown は `snapshotPipelineState_ = Stopping` の直後（`stopAccepting()` の前）に
  `fetchAdd(+1)` する。以後の取得は epoch 不一致で拒否される。
- epoch は単調増加で、巻き戻さない。0 は「shutdown が一度も起きていない」を表す。

**契約 2: 確認と書き込みを 1 臨界区間に入れる（r2.3 の中心）。**

```cpp
// 提案: AudioEngine
//   worker から呼ばれる。epoch の読み直しと書き込みを同じ mutex で囲む。
bool AudioEngine::publishHealthySnapshot(WorkerId writerId,
                                         std::uint64_t epochAtTake,
                                         PublicationSequenceId publishedSequence) noexcept
{
    const std::lock_guard<std::mutex> lock(learnerSnapshotMutex_);   // ★ 線形化点

    // (a) shutdown が始まっていないか。epoch は mutex の内側で読む。
    if (convo::consumeAtomic(healthySnapshotEpoch_, std::memory_order_acquire) != epochAtTake)
        return false;                                    // 取得中に停止が始まった

    // (b) 自分が今の worker か。古い worker の遅延完了をここで弾く。
    if (!healthySnapshotWorkerId_.valid() || healthySnapshotWorkerId_.value != writerId.value)
        return false;

    // (c) Learner が動いているか。lifecycle ではなく isRunning() を見る（§2.4.1）。
    const bool learnerRunning = noiseShaperLearner != nullptr
                             && noiseShaperLearner->isRunning();

    const auto snapshot = noiseShaperLearner != nullptr
                        ? noiseShaperLearner->captureLearnedStateSnapshot()
                        : convo::LearnerStateSnapshot{};

    const bool valid = (snapshot.sessionId != 0) && learnerRunning;

    // (d) 単調性。後退する sequence は書かない。
    if (lastKnownGoodNoiseShaper_.publicationSequence != 0
        && !convo::isr::isAfter(publishedSequence,
                                lastKnownGoodNoiseShaper_.publicationSequence))
        return false;

    // (e) 4 要素・state・isValid をまとめて書く。invalid でも書く（古い valid を残さない）。
    lastKnownGoodNoiseShaper_.sessionId = snapshot.sessionId;
    lastKnownGoodNoiseShaper_.sampleRateHz = snapshot.sampleRateHz;
    lastKnownGoodNoiseShaper_.bitDepth = snapshot.bitDepth;
    lastKnownGoodNoiseShaper_.adaptiveCoeffBankIndex = snapshot.adaptiveCoeffBankIndex;
    lastKnownGoodNoiseShaper_.state = snapshot.state;
    lastKnownGoodNoiseShaper_.timestampUs = convo::getCurrentTimeUs();
    lastKnownGoodNoiseShaper_.publicationSequence = publishedSequence;
    lastKnownGoodNoiseShaper_.isValid = valid;
    return true;
}
```

**なぜこれで「2 回目の確認と書き込みの間に shutdown」を排除できるか**

`shutdown` は epoch を進めた後に `detach()` で in-flight 0 を待つ。in-flight とは
`publishHealthySnapshot` の実行中を指す（§3.6 の `withOwner()` の内側）。
一方 `publishHealthySnapshot` は `learnerSnapshotMutex_` の中で epoch を読み、
同じ区間で書く。したがって次の 2 つは同時に成立しない。

- shutdown が epoch を進めた（＝ 取得を無効化した）
- その取得が書き込みを完了した（＝ 古い valid を公開した）

shutdown が epoch を進めた時点で in-flight の取得は (a) で false を返す。
逆に取得が (a) を通過して書き込みを終えたなら、shutdown の epoch 前進は
その後に起きる。`detach()` は in-flight が 0 になるまで戻らないため、
shutdown が完了状態を確定した後に古い書き込みが現れることはない。

**契約 3: 停止後の最初の取得で invalid を明示的に書く。**

- shutdown は `detach()` の前に `publishInvalidSnapshotOnShutdown()` を 1 回呼ぶ。
  `isValid = false`、`sessionId = 0`、`publicationSequence` は現在値を維持する。
- これは停止時点で「古い valid が残っている」状態を消すためである。
  以後の publish は slot が閉じているため受理されない（V3）。
- **この 1 回だけは `updated by shutdown` であり、worker ID の照合を通さない。**
  shutdown 自身が書くため、writer の照合は不要である。epoch は既に進んでいるため、
  worker からの書き込みは (a) で弾かれる。

**契約 4: 停止後に publish が成立しても valid を再公開しない（V2）。**

- `stopLearning()` の後も publish は成立し得る（`releaseResources` の idle publish #4 は
  `stopLearning()` の後にある）。このとき `notifyHealthyPublication` は slot が閉じて
  いなければ受理し得る。
- しかし (c) の `learnerRunning` が false になるため、`valid` は false になる。
  **古い sessionId を持つ valid な Snapshot は再公開されない。**
- shutdown 後は slot 自体が閉じているため、そもそも受理されない（V3）。

**契約 5: 古い worker の遅延完了で valid に戻せない（V4）。**

- (b) の worker ID 照合により、`healthySnapshotWorkerId_` が指す現在の worker 以外は
  書けない。
- shutdown は `healthySnapshotWorkerId_` を無効化してから `detach()` する。
  したがって遅延完了した古い worker は (b) で弾かれる。
- さらに shutdown 後の再起動では新しい ID が払い出されるため、古い ID の
  書き込みは一致しない。

**契約 6: `sessionMutex` の待ち時間は上限を置かない。**

- `captureLearnedStateSnapshot()` は `sessionMutex` を取り、その内側で `getState()` を
  呼ぶ（現行実装は `stateAuthority_` 経由。§3.9.2）。
- `sessionMutex` の保持には XML I/O が含まれ得る。`detach()` の待ちに上限を置かない。
- 代わりに、`shutdown` と `detach()` の呼び出し側が `sessionMutex` も
  `learnerSnapshotMutex_` も保持しないことを条件にする（§2.5.6）。
  **保持したまま呼ぶと相互待ちになる。**

**RB-50 の期待値（r2.3）**

| ケース | 期待 | 検査 |
|---|---|---|
| V1 学習中の publish | `isValid == true`、`sessionId != 0` | `learnerRunning == true` |
| V2 停止後の publish | `isValid == false`、`sessionId == 0`。古い valid を再公開しない | `learnerRunning == false` |
| V3 shutdown 後の publish | `request` が false。`isValid == false` | slot が閉じている |
| V4 古い worker の遅延完了 | `isValid` を true に戻せない | epoch 不一致または worker ID 不一致 |
| V5（追加）2 回目の epoch 確認直後に shutdown | 書き込みは起きない | §4.5 の線形化点 |

**V5 が r2.2 で抜けていたケースである。** r2.2 は epoch を確認した後に書き込みを
置いていたため、「確認が通った直後、書き込みの直前に shutdown」で
古い valid が公開され得た。r2.3 は (a) と (e) を同じ mutex 区間に入れたため、
この窓が無い。

---

## 4. なぜこの形で安全か

### 4.1 Receipt が 1 回であること

`executePublish` の末尾は 2 分岐で、それぞれが `onPublishProcessed` を 1 回だけ呼ぶ。
分岐の外に置かないため、両方を通ることはない。`onPublishCommitted` と
`onPublishCommitFailed` は Receipt を送らない。したがって、1 つの intent に対して
`notifyPublishReceipt` は 1 回だけ呼ばれる。

`PublishReceiptWaiter::complete` は watermark の最大値更新であり、
仮に 2 回呼ばれても観測は変わらない（正規ツリー `AudioEngine.h:4159-4185` の
`PublishReceiptWaiter`。`complete` は `isAfter` で最大値だけを更新する）。それでも
「1 回」を構造で保つのは、将来 `complete` に副作用が足されたときに
二重実行を避けるためである。

**K1〜K4 の排他（§3.4.3）を 1 つの表にまとめる。**

| 経路 | Receipt | `Published` | 備考 |
|---|---|---|---|
| K1 commit 成立 | 1 回 | 1 回 | `onPublishCommitted` が両方を担う |
| K2 commit 不成立 | 1 回 | 0 回 | `onPublishCommitFailed` は Receipt を出さない |
| K3 Owner 不在 | 1 回 | 0 回 | K2 と同じ関数。cause だけが違う |
| K4 admission 拒否 | 0 回 | 0 回 | publish に到達しない |

**Receipt は K1〜K3 で合計 1 回、`Published` は K1 でだけ 1 回である。**
この 2 つは独立であり、「Receipt が来た＝commit した」ではない。
`commitRuntimePublication` の 250 ms timeout は Receipt の不在を意味するが、
commit の不成立を意味しない（§3.4.3）。

### 4.2 取りこぼし・逆転・上書き

3 つの性質を、r2.1 の方式（mutex 1 個で受付と線形化、50 ms ポーリング）で示す。

- 取りこぼしが無い: `request` は受理した seq を `latest_` の最大値として保持する。
  worker は 50 ms ごとに `tryTake` を呼ぶ。通知を出さないため「通知喪失」という
  失敗モードが存在しない。50 ms 以内の複数要求は最新 1 個に coalesce されるが、
  最新は必ず取得される（失われるのは古い seq を取得する機会だけ）。
- 逆転が無い: `latest_` は後退しない（`request` の更新条件が単調）。worker は
  `lastHandled` で単調に絞り、1 本だけなので書き込み順は seq の昇順になる。
- 古い上書きが無い: 上と同じ。加えて `publishHealthySnapshot` が書き込み直前に
  `lastKnownGoodNoiseShaper_.publicationSequence` と比較し、後退するなら書かない。

### 4.3 P1-1: request 受付と停止の線形化点

r2 は「`request` が `stopping_` を先に読み、true なら slot に触らない」と書いた。
atomic 1 個ずつでは、停止判定と slot 更新の間に別の線形化点が挟まり、
「停止完了後に値が残る」場合を排除できなかった。r2.1 は 1 つの mutex の中で
両方を決め、線形化点を 1 か所にする。

**線形化点**: `HealthyPublicationSlot::request` / `tryTake` / `clear` は
同じ `mutex_` を取る。`stopAccepting()` も同じ `mutex_` を取って `stopping_` を
立てたうえで `latest_ = 0` にする。したがって次の 2 つは同時に成立しない。

- 停止完了後に `latest_ != 0` であること。
- 停止完了後に受理された request があること（受理されるには `stopping_ == false`
  を mutex 内で観測する必要があり、停止はその後に `stopping_ = true` を書く）。

**R1〜R5 / S1〜S4 の定義**

| 記号 | 事象 |
|---|---|
| R1 | `request(seq)` が mutex を取る |
| R2 | `request` が `stopping_ == false` を観測する |
| R3 | `request` が `latest_` を更新する |
| R4 | `request` が `true` を返す（受理） |
| R5 | `request` が `false` を返す（拒否） |
| S1 | `stopAccepting()` が mutex を取る |
| S2 | `stopAccepting()` が `stopping_ = true` を書く |
| S3 | `stopAccepting()` が `latest_ = 0` を書く |
| S4 | `stopAccepting()` が mutex を解放する（停止完了） |

**停止開始後の拒否**: S2 の後に R1 が来た場合、R2 は `stopping_ == true` を観測し、
R3 は起きず R5 になる。S2 と R2 の順序は mutex が決めるため、中間状態は無い。

**停止完了後に slot が空**: S3 は S4 より前に必ず起きる（同じ mutex 内）。S4 の後に
`latest_ != 0` になるには R3 が必要であり、R3 には R2（`stopping_ == false`）が必要で
ある。S2 の後に R2 は成立しない。したがって S4 の後は `latest_ == 0` が保たれる。

**同時実行でも残らない**: R1 が S1 より先なら、R3 の後に S3 が 0 を書く（停止完了時は 0）。
S1 が R1 より先なら、R2 が false になり R3 は起きない。どちらの順でも S4 の後に
`latest_ != 0` にはならない。

**停止中 request を成功扱いしない**: `request` の戻り値は R4/R5 であり、R4 は
R2 かつ R3 のときだけ返る。S2 の後に R4 は返らない。`notifyHealthyPublication` の
戻り値（`request` の戻り値）が true であることは「受理した」を意味し、停止中は
必ず false になる。

**worker が取得中に停止した場合**

`tryTake` が返した後、`withOwner()` の中の取得は中断しない。停止は
「次の取得を始めない」意味に限定する。理由は、`sessionMutex` を保持したまま
中断すると Learner の内部状態を壊し得るためである。1 回分を終える方が安全で、
所要は `captureLearnedStateSnapshot()` 1 回分に収まる。

| 時点 | 起きること | 安全である理由 |
|---|---|---|
| R1 の前後どちらで S1 が来ても | 上記の 4 性質で `latest_ == 0` に収束 | mutex 1 個が線形化点 |
| worker が `tryTake` 後・取得前に停止 | `isStopping()` を見て取得を始めない | 停止は「次の取得を始めない」 |
| worker が取得中に停止 | 1 回分の取得と公開を終えてから抜ける | 中断しない設計（上記） |
| 停止後に `detach` | `withOwner()` が false を返す | pipeline の契約（§2.5.2） |
| 同時に `stopAccepting()` が 2 回来る | 2 回目は `latest_` を再び 0 にするだけ | 同じ mutex。1 回目で 0 になっており、2 回目も 0 |
| 同時に shutdown が 2 回来る | `exchange(nullptr)` の勝者 1 つだけが停止処理を実行。敗者は完了状態を観測して戻る | §2.5.5 と §2.5.6 |

**Owner 指示 §3.3 の 4 項目との対応**

| 要求 | どこで保証するか |
|---|---|
| stop 完了後に slot が空 | S3（`stopAccepting` が `latest_ = 0`）と S4（mutex 解放）が同一臨界区間 |
| stop 完了後の request が拒否 | R2 が `stopping_ == true` を観測し R5 を返す |
| 競合 request が stop 完了後に slot へ残らない | R3 には R2 が必要。S2 の後に R2 は成立しない |
| 重複 shutdown で停止完了状態が壊れない | `exchange(nullptr)` の勝者だけが状態を進める（§2.5.6） |
| request と stop の**同時実行** | RB-56 G で、2 スレッドから同時に呼び、完了後に上記 4 項目を確認 |

### 4.4 P0-1 の呼び出し鎖を構造で固定する

`postRecoveryFailureSignal` の呼び出し元が NonRT であることを、実行時ではなく
構造で検査する（RB-55 の構造部分）。

| 検査 | 期待 |
|---|---|
| `RuntimePublishExecutor.h` の `onPublishCommitFailed` 呼び出し | 1 件。`executePublish` の中 |
| `runCoordinatorPhase` から `processIntent` への呼び出し | 1 件（`AudioEngine.Threading.cpp`） |
| `CoordinatorLoop::run` から `runCoordinatorPhase` への呼び出し | 1 件（`ISRCoordinatorLoop.cpp`） |
| `postRecoveryFailureSignal` の製品呼び出し元 | `RuntimePublicationOrchestrator.cpp` と `AudioEngine.RebuildDispatch.cpp` のみ |
| `postRecoveryFailureSignal` の CAS 再試行ループ | `kMaxRecoverySignalCasRetries` で有界。`for (;;)` が無い |

最後の 1 行は、実装後に `for (;;)` が復活したら FAIL する検査である。
r2.1 の設計が「無制限再試行を排除する」と決めたことを、文言ではなく
コードの形で検査する。

### 4.5 Learner 停止と Snapshot 取得の競合安全性（Owner 指示 §3.2・§3.3）

**何が安全でないか。** `captureLearnedStateSnapshot()` はセッション情報と State を
1 つの世代として切り出す。`resetLearningSession()` は同じロックを保持したまま
XML の I/O を行う。`stopLearning()` は学習スレッドを join するが、
セッションのロックは取らない。

したがって「Snapshot 取得」と「セッション切り替え」は直列化され、
「Snapshot 取得」と「学習スレッド停止」は直列化されない。後者を安全にするのが
r2.3 の課題である。r2.2 は epoch を前後 2 回読む方式でこれを解こうとしたが、
2 回目の確認と書き込みの間に窓が残った（§3.9.3）。

#### 4.5.1 線形化点を 1 か所にする（H1〜H6）

`publishHealthySnapshot()` の `learnerSnapshotMutex_` を線形化点とする。
事象を次の記号で表す。

| 記号 | 事象 |
|---|---|
| H1 | worker が `learnerSnapshotMutex_` を取る |
| H2 | worker が epoch を読み直し、`epochAtTake` と一致することを観測する |
| H3 | worker が `healthySnapshotWorkerId_` と `writerId` の一致を観測する |
| H4 | worker が `isRunning()` を読み、`isValid` を決める |
| H5 | worker が 4 要素・state・`isValid` を書く |
| H6 | worker が `learnerSnapshotMutex_` を解放する |
| S1 | shutdown が epoch を `fetchAdd(+1)` する |
| S2 | shutdown が `healthySnapshotWorkerId_` を無効化する |
| S3 | shutdown が `detach()` で in-flight 0 を待つ |
| S4 | shutdown が完了状態を確定する |

**命題 1: S1 の後に H5 は起きない。**
H5 には H1〜H4 が必要である。H2 は epoch が `epochAtTake` と等しいことを要求する。
S1 は epoch を進めるので、S1 の後に H2 が成立することはない（単調増加）。
したがって S1 の後に H5 は起きない。

**命題 2: S1 の前に H1 が起きた場合、S1 は H6 を待つ。**
S3（`detach()`）は in-flight、すなわち H1〜H6 の実行中を待つ。
shutdown は push 型ではないため、S1 は H6 を待たない。しかし **S4 は S3 の後にしか
来ない**ため、「shutdown が完了した」と「古い H5 が起きた」は両立しない。
これが r2.3 の安全性の根拠である。

**命題 3: 古い worker は H3 で弾かれる。**
S2 が `healthySnapshotWorkerId_` を無効化した後、古い worker の H3 は一致しない。
新しい worker が起動しても ID が異なるため、古い ID の H3 は一致しない。
ID は再利用しない（§2.5.4 項目 1）ので、ABA も起きない。

**命題 4: 停止後の publish は valid を再公開しない。**
H4 が `isRunning() == false` を観測するため `isValid = false` になる（V2）。
`lifecycle` が `Active` のままでも、この命題は成立する（§2.4.1）。

#### 4.5.2 RB-50 B のデッドロックを設計で排除する

r2.2 の RB-50 B は「`sessionMutex` を保持したまま shutdown を呼ぶ」手順だった。
これは §2.5.6 に書いたとおり相互待ちになる。設計側で 2 つを固定する。

1. **`shutdownHealthySnapshotPipeline()` は `learnerSnapshotMutex_` を取らない。**
   shutdown が取るのは `snapshotShutdownMutex_` だけである。取得側は
   `learnerSnapshotMutex_` を取り、その内側で Learner のセッションロックを待つ。
   ロックの順序は「外側 = `learnerSnapshotMutex_`、内側 = Learner のロック」で固定する。
2. **`detach()` は `learnerSnapshotMutex_` を取らない。** `detach()` は pipeline の
   `ownerMutex_` だけを取る。取得側が `learnerSnapshotMutex_` を保持したまま
   `withOwner()` の内側にいるが、`detach()` はその完了を待つだけで、
   `learnerSnapshotMutex_` を要求しない。したがって循環しない。

**ロック順序の全体**

| 順序 | ロック | 取る主体 |
|---|---|---|
| 1 | `snapshotShutdownMutex_` | shutdown のみ |
| 2 | `ownerMutex_`（pipeline） | `withOwner()` と `detach()` |
| 3 | `learnerSnapshotMutex_` | `publishHealthySnapshot()` と `publishInvalidSnapshotOnShutdown()` |
| 4 | Learner のセッションロック（`stateAuthority_` 経由） | `captureLearnedStateSnapshot()` の内側 |

**shutdown は 1 だけを取り、2 は `detach()` の中で取り、3 と 4 は取らない。**
取得側は 2 → 3 → 4 の順に取る。順序が一方向であり、循環しない。

#### 4.5.3 4 ケースの保証（設計側の根拠）

| ケース | 保証する命題 | 試験 |
|---|---|---|
| V1 学習中に valid | 命題 1〜4 のいずれも発動しない | RB-50 A |
| V2 停止後の publish で古い valid を再公開しない | 命題 4 | RB-50 C（新設） |
| V3 shutdown 後は invalid | S1・S2・S3 と slot の `stopAccepting()` | RB-50 A |
| V4 古い worker の遅延完了で valid に戻せない | 命題 3 | RB-50 D（新設） |
| V5 2 回目の epoch 確認直後に shutdown | 命題 1（H2 と H5 が同じ区間） | RB-50 E（新設） |

**V2・V4・V5 が r2.2 で抜けていたケースである。** r2.2 の RB-50 は A と B の
2 ケースしか持たず、B はデッドロックする手順だった。r2.3 は 5 ケースに増やし、
B を「3 スレッド構成で相互待ちにならないこと」の検査に変える（試験 §2.8）。

---

## 5. 影響

### 5.1 動作変更点

| 変更 | 現行 | r2.2 | 影響 |
|---|---|---|---|
| commit 失敗時の DSP 遷移 | 実行する | 実行しない | 公開されていない DSP を activate しない |
| commit 失敗時の epoch 前進 | 実行する | 実行しない | retire の前進が 1 回減る。次の成功 publish で進む |
| commit 失敗時の Receipt | `onPublishCommitted` 経由で送る | `onPublishProcessed` から送る | 送る事実は変わらない |
| commit 失敗時の commit 進捗 | 更新する | 更新しない | 30 秒進まないと停滞として観測される。失敗が続く状態は停滞なので意図どおり |
| `hasOwner == false` の DSP 遷移 | 実行する | 実行しない | 所有権を失った publish で DSP を activate しない |
| idle publish の Healthy | 対象外（未接続） | 対象 | 起動直後から Snapshot が作られる |
| 通知入口の `isRunning()` | 確認する（r1 案） | 確認しない | 判定が worker に集まる |
| 停止要求 | r2 案: `stopThread(2000)`（false で強制終了） | `waitForThreadToExit(2000)`（強制終了しない）+ `detach` | engine を待たせない |
| **worker オブジェクトの所有者** | r2.1 案: engine の `unique_ptr` | **supervisor（process 寿命）** | 走行中 Thread を engine の dtor で delete しない |
| **pipeline メンバの型** | r2.1 案: `std::shared_ptr` | **`std::atomic<std::shared_ptr>`** | copy/reset の data race を消す |
| **shutdown の直列化** | r2.1 案: atomic フラグ | **状態機械 + mutex + `exchange` 線形化点** | 重複呼び出しで完了状態が壊れない |
| **shutdown の戻り値** | r2.1 案: bool（意味が曖昧） | **`SnapshotPipelineState`（5 値）** | 呼び出し側が停止完了を確認できる |
| 停止完了後の `latest_` | r2 案: 保証なし（atomic 2 個） | mutex 1 個で 0 に収束（§4.3） | 停止後に古い要求が残らない |
| 新規要求の通知 | r2 案: 通知と 50 ms 待ちの併用 | 呼ばない（50 ms ポーリング） | 待ちの周期が固定される（取得までの上限ではない。§2.4.4） |
| `postRecoveryFailureSignal` の CAS 再試行 | 無限（`for (;;)`） | 最大 8 回。超過は捨てて計数 | 呼び出し元が有界時間で戻る |
| **`executePublish` の fallback** | 現行: 2 段 fallback | **削除** | S1 で `newWorld` を参照しない（§3.8.3） |
| **停止後の Snapshot** | 現行: 古い valid が残る | **shutdown が invalid を 1 回書き、以後の書き込みは epoch と worker ID の照合で破棄** | 停止後に古い sessionId が残らない（§3.9.3） |
| **valid の条件** | r2.2: `sessionId != 0` | **`sessionId != 0` かつ `isRunning()`** | 停止後の通常 publish で古い valid を再公開しない（V2。§2.4.1） |
| **epoch 確認と書き込み** | r2.2: 前後 2 回の比較の後に書き込み | **同じ mutex の 1 臨界区間** | 「2 回目の確認直後に shutdown」の窓を無くす（V5。§3.9.3） |
| **`Published` の解決点** | 現行: enqueue 成功（`trySubmitImpl:353`）と ISR tail の 2 か所 | **ISR tail の 1 か所だけ** | enqueue 成功を commit 成功として扱わない（§3.4.2） |
| **`PublishCommitResult`** | 現行: `stage` と `ownership` | **`commitConfirmed` を追加** | receipt と commit の成否を分ける（§3.4.2 (a)） |
| **停止の対象指定** | r2.2: 引数なし | **`WorkerId` で一意に指定** | 別 engine の worker を止めない（§2.5.4 項目 2） |
| **起動失敗** | r2.2: 常に Running | **無効 ID を返し `NotStarted` のまま** | 起動していない worker を Running として公開しない（§2.5.4 項目 7） |
| **遅延回収** | r2.2: 次の start / stopAndWait | **`reapCompleted()` を明示的に呼ぶ** | 回収の主体と条件を固定する（§2.5.4 項目 4） |
| **プロセス終了** | r2.2: `stopThread(-1)` で待つ | **終了確認後は破棄、未確認は手放して計数** | 走行中 Thread の破棄で無期限に待たない（§2.5.4 項目 8） |
| **`fetch_add` の位置** | r2.1: 本文は「ロックの外」 | **臨界区間の内側（コードに一致）** | 内訳と状態遷移が同じ区間で観測できる |

4 行目の「停滞として観測される」は、`isPublicationStalled()` が
`m_lastProgressTimestampUs` を見るためである（`RuntimePublicationOrchestrator.h:285-289`）。
`updateProgressObservation()` は Timer から `getLastCommittedPublicationSequence()` を
読んで同じ 2 つを更新する経路を持つので、commit が成立すればそちらでも進む。
失敗が続く間だけ停滞と判定される。

### 5.2 既存テストへの影響

| テスト | 影響 | 対応 |
|---|---|---|
| RB-9（構造） | 期待値が 3 点から 5 点になる | §2.6。承認後に更新 |
| RB-27（producer の `isValid` 条件） | 判定が worker へ移る | 検査する述語は同じ。参照先を更新 |
| RB-31（フック非混入） | worker / supervisor のシンボルが増える | 検査対象に追加 |
| `C09S7Rollback` | Restore 経路は変わらない | 追加チェックで RB-53〜RB-58 を入れる |
| `PublishPipelineIntegrationTests` | `onPublishCommitted` の呼び出し形が変わる | 呼び出しを更新 |
| `AudioEngineHarness` の publish 系 | `committed` 分岐の意味が変わる | 期待値を再確認 |
| RB-45 | **Owner 確定は「初回 1 + retry 最大 4 = 最大 5 attempt」。現行予算 4 では成立しないため、期待値を確定できない（§2.3.3）** | テスト計画 §2.3 の改訂。Owner 判断（J1）待ち |
| RB-50 | 5 ケースに増やす（V1〜V5）。valid の条件が `isRunning()` を含む。B は 3 スレッド構成へ | テスト計画 §2.8 の改訂 |
| RB-55 | C1/C4 は `pending == 2`。C2 の終端後は 0 | テスト計画 §3.4 の改訂 |
| RB-56 | ID 付き supervisor・`reapCompleted`・複数 Engine・プロセス終了・起動失敗を追加 | テスト計画 §3.5 の改訂 |
| RB-58 | fallback を削除するため、C（fallback の契約）を「fallback が無いこと」の検査に変える | テスト計画 §3.7 の改訂 |

### 5.3 実装前に確定する項目

「実装時に決める」という先送りをしない。**測定してから確定する項目**、
**Owner の判断を待つ項目**、**実装の配置だけを決める項目**に分ける。

#### 5.3.1 測定してから確定する項目（4 つ）

Owner 指示 §4 の 10 項目のうち、計1・計2・計4・RB-52 の 4 つに
「実待ち時間」と「mutex 保持時間」を記録項目として追加した。

| # | 項目 | 測定方法 | 判定条件 | 追加した記録項目 |
|---|---|---|---|---|
| 計1 | `postRecoveryFailureSignal` の実行時間 | RB-55 の C1 と同じ 2 スレッド同時発行。**obligation を最終 slot（`kCapacity - 1`）に置く**。100 標本。呼び出しの直前と直後で `steady_clock`。Release | 最大値 以下 **20 マイクロ秒**（§2.8.5 で測定前に固定） | **実待ち時間**（CAS が他スレッドを待った合計）と**保持時間**（自分が CAS を保持した合計）を別に記録する |
| 計2 | worker の停止反映遅延 | 停止要求から `waitForThreadToExit(2000)` が true を返すまでの 100 回。**`request` の発行時刻・worker の `tryTake` 時刻・`publishHealthySnapshot` の完了時刻を別々に記録する** | 最大値 < 200 ms | **実待ち時間**（T2 の実測）と **`learnerSnapshotMutex_` の保持時間**（T3 の内訳）を別に記録する |
| 計3 | RB-52 の 20 ms / 50 ms | 試験 §2.10 のとおり | 上限を超えないこと | **`notifyHealthyPublication` の実待ち時間**（slot の mutex 待ち）を記録する |
| 計4 | `sessionMutex` の保持時間のうち I/O の割合 | `resetLearningSession` のセッションロック保持区間を 100 回測り、XML の読み込み区間を内訳として記録 | I/O が保持時間の 90% を超えるなら、I/O をロックの外へ出す設計変更を検討 | **実待ち時間**（取得側が待った合計）と**保持時間**（自分が保持した合計）を別に記録する |

**計1 の測定条件を r2.3 で固定する（Owner 指示 §4 の 8・9）。**

| 条件 | 決め | 理由 |
|---|---|---|
| obligation の slot | **最終 slot（`kCapacity - 1`）に置く** | 走査は 32 slot を先頭から見るため、最終 slot が最悪ケース（32 回目の load で見つかる）になる。中央や先頭に置くと最良ケースを測ってしまう |
| CAS 回数の数え方 | **`compare_exchange_strong` の総試行回数**（成功 1 回 + 失敗 n 回） | 「CAS 8 回」は成功を含む総試行である。失敗回数だけを数えると 1 回多く許すことになる |
| 切り捨て誤差 | `steady_clock` の分解能を先に測り、**1 マイクロ秒未満は 1 マイクロ秒に切り上げる**（切り捨てない） | `duration_cast<microseconds>` は切り捨てるため、0.9 マイクロ秒が 0 マイクロ秒になる。丸めを固定して過小評価を防ぐ |
| 標本数 | 100。**うち最初の 10 標本は捨てる**（ウォームアップ） | 初回はページフォルトと分岐予測の影響が大きい。捨てる数を事前に固定する |
| 記録 | 各標本の マイクロ秒、最大値、中央値、95 パーセンタイル、**捨てた 10 標本の最大値** | 捨てた側に外れ値があれば、それも残す |
| 環境 | Release。Debug は `jassert` と診断コードで遅い | r2.2 から維持 |

**100 標本の最大値を絶対保証と混同しない。** 100 標本の最大値は「観測した 100 回の
うちの最大」であり、すべての実行で 20 マイクロ秒以下になることの証明ではない。
この区別を報告書と規範改訂案にも書く。

#### 5.3.2 Owner の判断を待つ項目

| # | 項目 | 選択肢 | 決まらないと困ること |
|---|---|---|---|
| J1 | retry 予算（§2.3.3） | A: 定数を 5 へ / B: 判定式を `> 4` へ / C: 4 attempt へ戻す | RB-45 の期待値と RB-55 C2・RB-57 の期待値が確定しない。規範改訂案 §27 の RB-45 も書けない（§27 は規範文書の節番号であり、本設計の節ではない） |
| J2 | RB-9 の期待値を 5 点に変える承認 | 承認 / 保留 | 段階8 §2.2 の条件に該当する。承認が無いと RB-9 を更新できない |
| J3 | 正規ツリーに C09S-7 段階6〜8 が無いことの扱い（§5.4.2） | 正規ツリーを更新してから照合 / 別の正規ツリーを指定 / 段階6〜8 を前提にしない範囲で承認 | 設計主張のうち、段階6〜8 の成果物に依存する部分は正規ツリーで検証できない |

#### 5.3.3 実装の配置だけを決める項目（測定不要）

- `HealthyPublicationSlot.h` / `HealthySnapshotPipeline.h` / `HealthySnapshotWorker.h` /
  `HealthySnapshotWorkerSupervisor.h` のファイル配置と CMake への登録。
  4 つとも `AudioEngine` 非依存で単体テスト可能な形にする。
- `PublishCompletionCause` の名前と値（`RecoveryOutcome` とは別型）。
- `PublishCommitResult::commitConfirmed` の追加位置（`AudioEngine.h` の
  `PublishCommitResult` の中）。
- `kMaxRecoverySignalCasRetries` の置き場所（`ISRRuntimePublicationCoordinator.h` の
  `kMaxObligationConsecutiveFailures` の隣）。
- `healthySnapshotPipelineStopped`・`healthySnapshotEpoch_`・`healthySnapshotWorkerId_`
  の宣言位置（`coordinatorLoopStopped` と同じ群）。
- `snapshotPipelineState_` と `snapshotShutdownMutex_` の宣言位置。

### 5.4 正規ソースツリーとの照合（Owner 指示 §3.6）

**照合先は Owner 指定の `C:\VSC_Project\ConvoPeq` である。**
`C:\VSC_Project\integ\ConvoPeq`（本作業ツリー）と同一視しない。
r2.2 は本作業ツリーで照合しており、これは Owner が否定した。

#### 5.4.1 正規ツリーの同定

| 項目 | 値 |
|---|---|
| 絶対パス | `C:\VSC_Project\ConvoPeq` |
| Git HEAD | `4d476d5c65261fd975de2606f4d8b5c843cd86e1` |
| branch | `main` |
| HEAD の日時と件名 | 2026-11-14 18:22:13 +0900 / `Merge pull request #210 from lonewolf-jp/fix/d8-stack-frame` |
| `git status --short` | 197 行（` M` 43 / `??` 154 / staged 0） |
| `git diff --check` | **rc=2**。`ConvoPeq.md:67180` に trailing whitespace が 1 件（既存の未追跡変更由来。本作業では触れていない） |
| `ConvoPeq.md` | 7,067,912 B、SHA-256 `d51edc1abf4eea037dfa63013395725a60117ea7e0850936b1e4c7105363ec16`、ヘッダの生成日時 **2026-11-14 15:27:23** |
| `ConvoPeq.md` の網羅性 | 生成日時が HEAD（同日 18:22）より前であり、HEAD の変更を含まない。`split/` ディレクトリは存在しない |
| リモート | `origin` = `https://github.com/lonewolf-jp/ConvoPeq.git` |
| `origin/main` | `c5336589`（2026-11-30 19:32:47）。正規ツリーの HEAD は `origin/main` の祖先であり、**289 コミット遅れている** |

#### 5.4.2 正規ツリーは C09S-7 段階6〜8 を含まない（重大な前提の食い違い）

正規ツリーを検索した結果、**C09S-7 段階6〜8 の成果物が存在しない。**

| 検索対象 | 正規ツリー | 本作業ツリー（integ） |
|---|---|---|
| `src/core/OwnerLease.h` | **存在しない** | 存在する（未追跡 `??`、4,476 B） |
| `src/tests/C09S7StructuralTests.cpp` | **存在しない** | 存在する（未追跡 `??`、40,499 B） |
| `src/tests/**/*C09S7*` | **0 件** | 5 件 |
| `currentSession_`（`src/` 全体） | **0 件** | 存在する |
| `SessionLifecycle` | **0 件** | 存在する |
| `captureLearnedStateSnapshot` | **0 件** | 存在する |
| `sessionMutex` | **0 件** | 存在する |
| `HealthySnapshotPipeline` / `HealthySnapshotWorker` / `HealthyPublicationSlot` | **0 件** | 0 件（提案のみ） |
| `postRecoveryFailureSignal` | 存在する | 存在する |
| `RecoveryAdmissionTable` | 存在する | 存在する |
| `doc/**/*C09S7*.md` | **0 件** | 存在する（規範文書 2 本を含む） |
| `applyLearnerRollbackFromSnapshot` | 0 件 | 0 件 |
| `RollbackSessionKey` | 0 件 | 存在する |

**正規ツリーの `NoiseShaperLearner.cpp` は 75,699 B（1,680 行）であり、
`stopLearning()` は `:196-207`、`isRunning()` は `:381-385`、`resetLearningSession()` は
`:1148`、`loadLearnedState()` は `:1512` にある。`currentSession_` を持たない。
本作業ツリーの同ファイルは 141,224 B であり、C09S-7 段階6〜8 の変更を含む。**

したがって、r2.2 が現行実装として引用した次の 3 つの事実は、
**正規ツリーでは検証できない。**
- `currentSession_.lifecycle` が `Active` のままであること
- `captureLearnedStateSnapshot()` が `sessionId = 0` を返す条件
- `sessionMutex` を保持したまま XML I/O を行うこと

**この食い違いを隠さない。** 設計主張のうち、この 3 つに依存する部分は
「本作業ツリーで確認した事実」と明記し、正規ツリーでの確認済みとは書かない。

#### 5.4.3 正規ツリーで確認できた事実（設計の根拠になるもの）

| # | 確認 | 正規ツリーでの位置 | 設計への影響 | 検証可否 |
|---|---|---|---|---|
| 1 | `postRecoveryFailureSignal` の入口で `obligationId == 0` を弾く | `ISRRuntimePublicationCoordinator.cpp:1145-1150` | §2.3 の「分岐を足さなくてよい」 | 検証済み |
| 2 | 予算定数は 4 | `ISRRuntimePublicationCoordinator.h:436` | §2.3.2 の算術 | 検証済み |
| 3 | 裁定は `adjudicated + pending >= 4` で終端 | `ISRRuntimePublicationCoordinator.cpp:1200-1205` | §2.3.2 | 検証済み |
| 4 | 終端 CAS は `pending`/`adjudicated` を 0 に戻す | `ISRRuntimePublicationCoordinator.h:543-566` | 試験 RB-55 C2 | 検証済み |
| 5 | `RecoveryLifecycleWord` は 16 B・`alignas(16)` | `ISRRuntimePublicationCoordinator.h:84-98` | §2.8.5 の lock-pool 前提 | 検証済み |
| 6 | `PublicationsExecutor::publishImpl` の `isCommitted` は enqueue の成否 | `PublicationExecutor.cpp:69` / `AudioEngine.h:4051-4055` | §3.4.1 の段 3 | 検証済み |
| 7 | `trySubmitImpl` が enqueue 成功で `Published` を解決 | `RuntimePublicationOrchestrator.cpp:350-353` | §3.4.2 (b) | 検証済み |
| 8 | `onPublishCommitted` が Receipt と `Published` を無条件に行う | `RuntimePublicationOrchestrator.cpp:376-388` | §3.4.3 | 検証済み |
| 9 | `commitRuntimePublication` の receipt 待ちは 250 ms | `AudioEngine.h:5282`・`:5300-5307` | §3.4.3 の timeout の意味 | 検証済み |
| 10 | `PublishReceiptWaiter` は committed ≠ completed を明示 | `AudioEngine.h:4136-4158`（INV-ISR-05） | §3.4.2 (a) | 検証済み |
| 11 | `releaseResources` は `stopLearning()`（`:151`）の後に idle publish #4（`:225`）を行う | `AudioEngine.Processing.ReleaseResources.cpp:151`・`:224-228` | §2.4.2 の V2 が実在の順序であること | 検証済み |
| 12 | `~AudioEngine` は `shutdownCoordinatorLoop()`（`:176`）→ `stopRebuildThread()`（`:177`）の順 | `AudioEngine.CtorDtor.cpp:176-177` | §3.7 の停止位置 | 検証済み |
| 13 | `isRunning()` は `progress.status == Running \|\| WaitingForAudio` | `NoiseShaperLearner.cpp:381-385` | §2.4.1 の valid 条件 | 検証済み |
| 14 | `stopLearning()` は `progress.status` を `Idle` にする | `NoiseShaperLearner.cpp:196-207` | §2.4.1 の V2 が成立する根拠 | 検証済み |
| 15 | `stopLearning()` はセッションのロックを取らない | `NoiseShaperLearner.cpp:196-224`（`shutdownWorkerThread` を含む） | §4.5.2 のデッドロック条件 | 検証済み |
| 16 | `resetLearningSession()` は `historyMutex` だけを取る | `NoiseShaperLearner.cpp:1148-1178` | §4.5 のロック順序 | 検証済み |
| 17 | `RuntimeWorldAuthority::publish()` は `commit()` の後に `Faulted` を見て `committed = false` を返す | `RuntimeWorldAuthority.h:299-308` | §1.2 の commit 失敗条件 | 検証済み |
| 18 | JUCE の `waitForThreadToExit` は 2 ms 粒度・`>` 比較 | `JUCE/modules/juce_core/threads/juce_Thread.cpp:227-243` | §2.5.6 の T2 上限 | 検証済み |
| 19 | JUCE の `~Thread` は `jassert` の後 `stopThread(-1)` | 同 `:43-58` | §2.5.4 項目 8 | 検証済み |
| 20 | `CMakeLists.txt` は C++20 | `CMakeLists.txt:1259` | `std::atomic<std::shared_ptr>` | 検証済み |
| 21 | `HealthySnapshotPipeline` 等は存在しない | `src/` 全体の検索で 0 件 | 新規に作る | 検証済み |
| 22 | 正規ツリーに `split/` が無い | ディレクトリ一覧 | `ConvoPeq.md` の分割版は未生成 | 検証済み |

#### 5.4.4 照合したファイルの同定（SHA-256）

| ファイル | サイズ | SHA-256 |
|---|---|---|
| `src/audioengine/RuntimePublishExecutor.h` | 7,580 | `8448d5de09ce04bb1835fd7e9e891d8dff58585c572e2f9e88c10c0b8712bff3` |
| `src/audioengine/RuntimePublicationOrchestrator.cpp` | 65,615 | `065751561defae9e8b57f873da87a8d284caefa3d8e5e90997928e56bb6a8ab5` |
| `src/audioengine/RuntimePublicationOrchestrator.h` | 23,157 | `84792e8dc02963627c3eec4d5cdf27321b434e0bb7135ede1f7e068d41e75f56` |
| `src/audioengine/ISRRuntimePublicationCoordinator.cpp` | 98,772 | `ca50901604c8a4e4d8caa02e1f524775d64da69f6d43e746e664d54da8ee8b9e` |
| `src/audioengine/ISRRuntimePublicationCoordinator.h` | 87,931 | `45fbb27408e9c14a0feecef7626573ce5a44dcbfb1772d7e9b56585daee68e92` |
| `src/audioengine/RuntimeWorldAuthority.h` | 21,935 | `afbc520220e45b02e141bd52b7beee78e604d5046bd295e22f2d73115622fb52` |
| `src/audioengine/OwnerChannel.h` | 7,562 | `fa3e229542fa7dcc3d9826188af661be72261fb1782eec954756caadd70d842f` |
| `src/audioengine/PublicationExecutor.h` | 2,477 | `1cf5b72b05cab4339e6f4a775294eff39cb0b62892242077aec7ff3fd35158c3` |
| `src/audioengine/PublicationExecutor.cpp` | 5,025 | `2e494d3808f8d3dafa034e285e062a92f9dff130560ef7de77d3ebf71bc84191` |
| `src/audioengine/ISRCoordinatorLoop.cpp` | 1,485 | `d9215cff2aa4d8b60d82dc486d1c7b25cf3133fcb7ec7118ccdc307d031f7267` |
| `src/audioengine/AudioEngine.h` | 328,862 | `9839ffb1da84df67239ef21f48492d2c240e8185963606de779e8205b5a64b0f` |
| `src/audioengine/AudioEngine.CtorDtor.cpp` | 26,478 | `2c60805d921bb17bae935eccd7686b7c74d592c6e3df294493fecd6470abb8a0` |
| `src/audioengine/AudioEngine.Processing.ReleaseResources.cpp` | 62,428 | `772e75949e8142c5195b4403e0a62cc7b3462809eb93627ddde5c02fb694fbde` |
| `src/audioengine/AudioEngine.Threading.cpp` | 28,433 | `3b69afa5e348ee7df8fa56f13b625af43bf95b670544fd9cfab8281fb02585d9` |
| `src/NoiseShaperLearner.cpp` | 75,699 | `8b02b5caf1517d74caf9fb30b79a1838fa0ce289a85dd4850ca94eed1495734c` |
| `src/NoiseShaperLearner.h` | 13,627 | `fb0f9b92dedfdd7ee24aa2dab1429c278f0fa9f63bfadbdefff1f1f268394c97` |
| `CMakeLists.txt` | 144,643 | `fde337f96772ffcf90dbb746aac8bca807336e933fc1d6f781f00194dd53a02b` |
| `ConvoPeq.md` | 7,067,912 | `d51edc1abf4eea037dfa63013395725a60117ea7e0850936b1e4c7105363ec16` |
| `JUCE/modules/juce_core/threads/juce_Thread.cpp` | 15,947 | `5a63969a8d97cc3476122712ca7e086176c6c236bf6fa8e337369216b1681deb` |

#### 5.4.5 正規ツリーと本作業ツリーの差分（同一でないことの記録）

| ファイル | 正規ツリー | 本作業ツリー | 判定 |
|---|---|---|---|
| `src/audioengine/RuntimePublishExecutor.h` | 7,580 | 7,580 | **同一** |
| `src/audioengine/RuntimeWorldAuthority.h` | 21,935 | 21,935 | **同一** |
| `src/audioengine/OwnerChannel.h` | 7,562 | 7,562 | **同一** |
| `src/audioengine/PublicationExecutor.h` / `.cpp` | 2,477 / 5,025 | 2,477 / 5,025 | **同一** |
| `JUCE/.../juce_Thread.cpp` | 15,947 | 15,947 | **同一** |
| `src/audioengine/RuntimePublicationOrchestrator.cpp` | 65,615 | 70,083 | 異なる |
| `src/audioengine/RuntimePublicationOrchestrator.h` | 23,157 | 25,781 | 異なる |
| `src/audioengine/ISRRuntimePublicationCoordinator.cpp` | 98,772 | 99,422 | 異なる |
| `src/audioengine/ISRRuntimePublicationCoordinator.h` | 87,931 | 88,896 | 異なる |
| `src/audioengine/AudioEngine.h` | 328,862 | 420,352 | 異なる |
| `src/audioengine/AudioEngine.CtorDtor.cpp` | 26,478 | 46,171 | 異なる |
| `src/audioengine/AudioEngine.Processing.ReleaseResources.cpp` | 62,428 | 74,362 | 異なる |
| `src/audioengine/AudioEngine.Threading.cpp` | 28,433 | 37,745 | 異なる |
| `src/audioengine/ISRCoordinatorLoop.cpp` | 1,485 | 1,727 | 異なる |
| `src/NoiseShaperLearner.cpp` | 75,699 | 141,224 | 異なる |
| `src/NoiseShaperLearner.h` | 13,627 | 29,770 | 異なる |
| `CMakeLists.txt` | 144,643 | 181,603 | 異なる |
| `ConvoPeq.md` | 7,067,912 | 8,539,162 | 異なる |
| `src/core/OwnerLease.h` | **無い** | 4,476 | 本作業ツリーのみ |
| `src/tests/C09S7StructuralTests.cpp` | **無い** | 40,499 | 本作業ツリーのみ |

**同一のファイルは 6 件、異なるファイルは 13 件、本作業ツリーのみは 2 件である。**
「同一だから同じ実装」とは言えない。差分のあるファイルについては、
正規ツリーの行番号で主張を書いた（§5.4.3）。

### 5.5 検証できなかった主張（正直な記載）

| 主張 | 依存する前提 | 正規ツリーでの状態 | 扱い |
|---|---|---|---|
| `stopLearning()` 後も `currentSession_.lifecycle` が `Active` | 段階6〜8 の `currentSession_` の導入 | **存在しない** | 本作業ツリーで確認した事実として扱う。正規ツリーで確認済みとは書かない |
| `captureLearnedStateSnapshot()` が `sessionId != 0` を返し続ける | 同上 | **存在しない** | 同上 |
| `sessionMutex` の保持に XML I/O が含まれる | 同上 | **存在しない**（`resetLearningSession` は `historyMutex` だけを取る） | 同上 |
| 停止後に古い valid が残る／再公開される | 上記 3 つ | **検証できない** | 設計の 4 ケース（V1〜V4）は、C09S-7 段階6〜8 を前提にした契約として提示する。前提が変わればケースも変わる |
| `learnerSnapshotMutex_` が存在する | 段階6〜8 の追加 | **存在しない**（正規ツリーに 0 件） | 新規に追加する提案として扱う |

**結論**: 正規ツリーは C09S-7 段階6〜8 の成果物を含まないため、
本設計の中心（valid の条件・4 ケース・線形化点）は**正規ツリーだけでは検証できない**。
本設計を正規ツリーに対して有効とするには、次のどれかが必要である。

1. 正規ツリーを C09S-7 段階6〜8 の成果物を含む状態へ更新する（Owner の判断）。
2. 別の正規ツリーを指定する（Owner の判断）。
3. 段階6〜8 を前提にしない範囲（§3.4 の commit 経路・§2.3 の retry 予算・
   §2.5.6 の JUCE 契約）だけを承認し、valid と 4 ケースは保留する。

**この 3 つのどれを採るかは Owner の判断である（§5.3.2 の J3）。**

---

## 6. 本ラウンドで実施していないこと

- 製品コードの変更
- テストコードの変更・追加
- 規範文書への改訂適用
- RB-9 期待値変更の実施
- commit / push / reset / clean / restore / stash
- `ConvoPeq.md` の再生成
- Release ビルドと ctest（コード変更が無いため）
- 並行状態での契約検証、ASan、TSan
- 計1〜計4 の実測（§5.3）
- 正規ツリーの更新、およびその他のツリーの照合（§5.4.2 の J3 が未決）
- retry 予算の変更（§2.3.3 の J1 が未決）

## 7. 用語

| 用語 | 意味 |
|---|---|
| publish | 新しい音声処理の構成を確定し、演奏中の処理へ差し替える操作 |
| commit | 差し替えを確定させる段階。ここを通らないと音に反映されない |
| Receipt | intent を処理し終えたことを producer へ知らせる通知 |
| Obligation | Recovery の再試行義務。Live の間は再配送の対象 |
| Healthy 通知 | 正常に commit された publish を Learner の記録係へ知らせること |
| slot | 最新の sequence を 1 つだけ保持する受け渡し口 |
| sentinel | 特別な意味を持つ予約値。ここでは sequence 0 |
| coalescing | 短時間に届いた複数の要求を最新の 1 つにまとめること |
| supervisor | worker オブジェクトの所有者。プロセス寿命で 1 つだけ存在する |
| detach | pipeline の engine 参照を切り、in-flight の完了を待つ操作 |
| 線形化点 | 並行する操作の順序が確定する 1 点。ここでは mutex または `exchange` |
| epoch | 停止の世代番号。書き込みの直前に読み直して一致すれば「停止していない」 |
| WorkerId | supervisor が払い出す worker の識別子。単調増加で再利用しない |
| 登録簿 | supervisor が ID ごとに entry を持つ表。複数 Engine で共有しても干渉しない |
| `reapCompleted` | 終了確認済みの entry だけを破棄する操作。回収の主体は呼び出したスレッド |
| `commitConfirmed` | enqueue ではなく commit が成立したことを表す値。Receipt とは別 |
