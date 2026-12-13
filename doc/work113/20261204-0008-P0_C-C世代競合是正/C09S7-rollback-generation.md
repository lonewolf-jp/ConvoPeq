# C09S-7: Timer rollback スナップショットの世代整合性（設計 第 6 版・第 9 次改訂 = 段階10 実装反映・r2）

- 対象 HEAD: `c4a3397ad9dd15c16a02b57d28612fbcf1562584` / branch `impl/p0-20261129`
- 対象: `src/audioengine/AudioEngine.h`、`src/audioengine/AudioEngine.CtorDtor.cpp`、
  `src/audioengine/AudioEngine.Timer.cpp`、`src/NoiseShaperLearner.h`、`src/NoiseShaperLearner.cpp`
- 位置づけ: C-09 の **別課題**。C09S-1〜C09S-6（保存処理の改善）とは前提も対象も異なる。
- **段階10（2026-12-08）で製品実装とテスト実装を完了した。** 段階9 までは設計・
  テスト仕様のみであり、製品ソースを変更していなかった。段階10 の実装内容は
  §19 に固定し、§7.4 と §9.4 を実装に合わせて改訂した。
- 第 6 版の変更: 独立レビューで残った問題 A / B / C を解消した。
  1. **問題 A**: `captureSessionSignature()` の取得失敗が全 0 の署名になり、
     正規化で bank 0・44100 Hz のセッションとして初期化され得た。取得結果を
     **明示的な状態型**（`SignatureCaptureStatus` / `SignatureCaptureResult`）に変え、
     失敗は初期化拒否へ伝播させる（§4.5.2、§4.6、§4.7）。
  2. **問題 B**: 初期化失敗時に以前の `SessionSignature` が残り、切替前の
     snapshot が有効と判定され得た。署名を **生存状態**
     （`SessionLifecycle`: Empty / Initializing / Active / Failed）と組で持ち、
     切替開始時に無効化する（§4.6、§4.7）。
  3. **問題 C**: RB-22 の並走テストは確率的で、PASS が完全な一貫性を証明しない。
     確率的テストは補助として残し、**競合タイミングを固定する deterministic test**
     を RB-28 / RB-29 として追加する（§9.10、`C09S7-test-spec.md`）。
  テストは RB-24〜RB-43 を追加（RB-1〜RB-23 は改番・削除しない）。
- 第 5 版の記録: 変更前の全文を `C09S7-rollback-generation-v5-archive.md` に
  バイト単位で保持している（SHA-256 `4637ddbf…`）。第 3 版・第 4 版の記録は
  `C09S7-rereview.md` の付録にある。第 5 版の記述で第 6 版が置き換えた箇所は
  §17 の変更表に列挙する。
- 第 5 次改訂（2026-12-05）: 独立レビューの指摘 4 件を反映した。
  1. 比較用の正規化呼び出しを `toKey()` 経由の `RollbackSessionKey` に統一し、
     引数数・引数型・戻り値型・namespace を一致させた（RB-32 B-11〜B-16）。
  2. resume を「初回起動の値」と「失敗系列で維持する値」に分離した。
     `SessionInitRetryState.resume` は直前に失敗した試行の値を持ち、
     `advanceRetryAfterFailure()` が失敗のたびに更新する（§4.7.3.1、RB-39）。
  3. RB-33 #12 の期待値を正規化の優先順位に合わせて `44100` / `Wait` に直し、
     段 3（実デバイスレート）は #12a で別に固定した（§4.7.4、RB-33）。
  4. 停止応答を「25 ms = 実装のスライス幅」「200 ms = テストの合格上限」
     「25 ms の実時間保証は未証明」の 3 つに分けて統一した（§4.7.4、RB-35）。
- 第 6 次改訂（2026-12-05）: 第 5 次改訂に対する独立レビューの指摘 6 件を反映した。
  改訂前の 3 文書は `archive-v6r5/` にバイト単位で保全している（SHA-256 は
  `v6r6-review-response.md` §7）。
  1. `engineRateHz()` の所属と数値変換を確定した。`AudioEngine&` を引数に取る
     ファイルローカル関数とし、`captureSessionSignature()` と同じ共通変換
     `checkedRateHz()` を使う。NaN / ±無限 / 0 以下 / int 範囲外を
     「取得失敗」として扱う（§4.7.3、§6.2.4）。
  2. RB-32 B-4 を「学習本体は `sameAsActive` の内側」から
     「`activeSession` がある間は到達する」へ直し、D-4 / D-5 と整合させた。
     経路 A（Captured + 同一）と経路 B（Unstable + activeSession あり）の
     両方から学習本体へ到達する（§4.7.3、§9.11）。
  3. `sessionMutex` の取得責務を現行ソースに合わせた。`resetLearningSession()`
     は自前で取得し、`beginSessionSwitch()` / `commitSessionInitialized()` /
      `abortSessionInitialization()` は呼び出し側が保持する（§5.1、§4.6.3）。
  4. 比較用正規化の責務を `evaluateSessionInitRetry()` の内部に集約し、
     `SessionInitRetryInput.candidate` の意味を「正規化前の実測キー」に固定した。
     正規化は `evaluateSessionInitRetry()` が 1 回だけ行い、冪等性を RB-33 #19 で
     固定する（§4.7.3.1、§4.7.4）。
  5. HardReset の `sessionId = 0` 互換を新しい制御フローへ組み込み、
     `drainCaptureQueue()` の識別条件との整合を明記した（§4.7.3、RB-40）。
  6. 文書内の参照ずれ・条件文の不一致を修正した（§9.12.1、§9.12.5、§1.5、
     `I-2`、§15.1）。RB-1〜RB-41 の番号は変更していない。
- 第 7 次改訂（2026-12-05）: 第 6 次改訂に対する独立レビューの指摘 6 件
  （R6-01〜R6-06）を反映した。改訂前の 4 文書は `archive-v6r6/` に
  バイト単位で保全している（SHA-256 は `v6r7-review-response.md` §7）。
  1. RB-33 #20 を、条件 2 が stability だけでなく正規化後レートの有効性も
     要求することを判別できる入力へ直した（§9.12.1、仕様 §11.3）。
  2. `makeDrainSession()` の呼び出しを 3 引数形へ統一し、契約を §9.14 に
     明記した（R6-02 / R6-04）。
  3. §4.7.3 のメインループを `makeDrainSession()` を使う標準形へ揃え、
     §4.7.3 内に重複していた標準形のコードを参照へ縮約した（R6-03）。
  4. RB-40 #4 の期待値を「戻り値は `activeKey` のまま」と「呼び出し側は
     初期化経路へ進む」の二面に分けた（R6-04）。
  5. §9.15 の構造検査参照を B-19 から B-20 へ、対応表の配置記述を
     `makeDrainSession()` = `SessionInitRetryPolicy.h` /
     `checkedRateHz()` = `NoiseShaperLearner.cpp` の無名 namespace へ直した
     （R6-05）。
  6. 条件 2 の説明を「stability だけ」から「stability + 正規化後レートの
     有効性」へ直した（R6-01 / R6-06）。製品ソース・テストコード・ビルドは
     変更していない。RB-1〜RB-41 の番号は変更していない。
- 第 8 次改訂（2026-12-06）: C09S7-9 の Owner 判断（HardReset 関連 2 点）を
  反映した。改訂前の 4 文書は `archive-v6r7/` にバイト単位で保全している
  （SHA-256 は `C09S7-9-review-response.md` §7）。
  1. **是正 A（正規化済み candidate の共有）**: 1 周分の比較・再試行判定・
     HardReset 判定で使う candidate を `evaluateSessionInitRetry()` の内部で
     1 回だけ正規化し、戻り値 `SessionInitRetryEvaluation.normalizedCandidate`
     として返す。`makeDrainSession()` / `advanceDrainSession()` はこの値を
     受け取り、正規化を再実行しない。0 Hz + 有効 bank の fallback でも
     比較側と HardReset 側が同じ代表値を見る（§4.7.3.1）。
  2. **是正 B（HardReset 後の wildcard 維持）**: `activeSession`（実測の識別
     情報）、HardReset 検出状態、drain 用 wildcard 状態を分離した。wildcard は
     `Unstable` が続いても維持し、論理セッション（3 要素）の変更・初期化失敗・
     ワーカー終了で解除する。2 回目以降の HardReset は世代を進めて区別する
     （§4.7.3.2、RB-42）。
  3. 製品ソース・テストコード・ビルド設定・`ConvoPeq.md` は変更していない。
     RB-1〜RB-41 の番号を維持し、RB-42 / RB-43 を追加した。
- 第 8 次改訂 R1（2026-12-06・v6r8 レビュー対応）: 次の 5 点だけを限定是正した。
  1. RB-43 #6 の入力を bank 180（範囲外）へ変更し、3 段正規化・比較結果・drain ID
     の論理矛盾を解消した（§9.17）。
  2. RB-34 #17 を設計書 §9.12.2 へ同期した。
  3. `recordSessionInitFailure()` の旧 2 引数表記を 3 引数へ統一した（§4.7.3.1）。
  4. RB-34 の件数・行数の記載を「17 ケース・バックオフ表 #1〜#9・責務表 #10〜#17」
     として明確化した。
  5. 末尾改行を 1 個に統一した（内容の変更なし）。
- 第 9 次改訂の追補（2026-12-08・段階10 r2 の限定是正）: 独立検証で見つかった 3 点を
  実装と規範の両方で是正した。新しい設計判断の追加ではなく、§7.4 と §19 の
  記述を実装の形へ合わせる作業である（§19.14）。
  1. **是正 #1**: `healthySnapshotWorkerId_` を `std::atomic<std::uint64_t>` にし、
     `consumeAtomic()` / `publishAtomic()` だけで読み書きする。起動は
     `reserve()` → `publishWriter()` → `launch()` の 3 段とし、ID 公開前に worker が
     要求を処理する窓を無くす（§19.14.1）。
  2. **是正 #2**: `publishHealthySnapshot()` は `learnerSnapshotMutex_` の外で
     Learner の稼働確認と Snapshot 取得を行い、mutex の内側では公開条件の再確認と
     メモリコピーだけを行う（§7.4.3、§19.14.2）。
  3. **是正 #3**: Learner 停止中は `captureLearnedStateSnapshot()` を呼ばず、
     空の `LearnedStateSnapshot{}` を公開する。停止の「開始」は
     `workerState == Stopping` で判定する（§7.4.4、§19.14.3）。
  4. M1（`postRecoveryFailureSignal` の max 20 マイクロ秒）の性能契約は
     **変更していない**（§19.9 のまま）。
- 第 5 版の変更（履歴）: Owner 指示（2026-12-04 追加）に従い、次の 4 点を追加した。
  1. 範囲外 bank の sample rate fallback で **0 Hz / 非有限値を後続処理へ渡さない**
     fail-closed 方針（§6.2 規則 2、§6.2.3）。
  2. snapshot 側・current 側それぞれの **SessionSignature 内部整合性検査**
     （§4.3、§4.4）。4 要素の単純一致だけでは不十分である。
  3. `captureSessionSignature()` の **取得時点の整合性**（二重読み + 整合性検証 +
     再取得、§4.5）。
  4. 定数一致の `static_assert` 採用と配置（§6.9）。
- 第 4 版の変更（履歴）: `adaptiveCoeffBankIndex` を複合バンク番号として扱い、
  サンプルレートバンク数での clamp／範囲判定を撤回した。正規化で不正値を
  別バンクへ変換しない規則へ改め、fallback は複合番号から成分を分解して求める。
  C09S7-10 の判断を受け、テスト用フックをテストビルド限定へ変更した。
- 第 3 版の変更（履歴）: 方針 2 を条件付き採用し、4 要素の照合と適用を単一
  `sessionMutex` 区間へ統合した。

## 1. 結論

現行の Timer rollback は、保存済みの Learner State を無条件に `setState()` する。
snapshot は session の識別情報を持たず、適用時に照合しない。したがって
**セッション A の State が snapshot に残ったままセッション B へ切り替わり、
その後に rollback が走ると、A 由来の State が B の Learner へ適用される**。

第 6 版の設計は次の 14 点で構成する（12・13 は第 8 次改訂で、14 は段階10 で追加）。

1. rollback snapshot に **4 要素**（`sessionId` / `sampleRateHz` / `bitDepth` /
   `adaptiveCoeffBankIndex`）を持たせ、適用時に現行セッションと照合する。
2. 照合と適用を **単一の `sessionMutex` 臨界区間**で行う。二段階方式
   （照合 → mutex 解放 → `setState()`）は TOCTOU 競合が残るため採用しない。
3. `SessionSignature` を 4 要素の **唯一の正本**とし、`sessionSampleRate` /
   `sessionBitDepth` / `currentSessionId` の分散管理を廃止する。
4. **署名の内部整合性**（`sampleRateHz` ⇔ `srBank`、`bitDepth` ⇔ `bdIdx`、
   `modeIdx` の範囲）を snapshot 側・current 側の両方で独立に検査する。
   4 要素が一致していても、内部不整合な署名は `Match` にしない（§4.3）。
5. **取得結果を状態として表す**（第 6 版・問題 A）。`captureSessionSignature()` は
   `SignatureCaptureResult` を返し、`status` が `Captured` のときだけ署名を
   有効とする。`Unstable` は初期化拒否へ伝播させ、全 0 の署名を
   正常値として後続へ渡さない（§4.5.2、§4.6）。
6. **署名を生存状態と組で持つ**（第 6 版・問題 B）。`SessionLifecycle` は
   `Empty` / `Initializing` / `Active` / `Failed` の 4 状態であり、セッション切替の
   開始時に `Initializing`（署名は無効）へ遷移する。初期化が成功したときだけ
   `Active` と新しい署名を同じ臨界区間で公開する。失敗時は `Failed` のまま
   署名を無効に保つ（§4.6、§4.7）。
7. `lastKnownGoodNoiseShaper_` 全体を **AudioEngine 側 mutex** で保護し、
   producer / consumer の双方で「learner API を呼ぶ前に AudioEngine mutex を
   解放する」規則を守る。
8. **競合タイミングを固定する deterministic test**（第 6 版・問題 C）で、
   取得途中のセッション変更と初期化失敗を再現可能に検証する。RB-22 の
   確率的テストは補助として残すが、PASS を完全な一貫性の証明とは扱わない
   （§9.10）。
9. `notifyHealthyPublication()` は **`RuntimePublicationOrchestrator::onPublishCommitted()`
   から 1 件だけ呼ぶ**（段階9 で承認し、段階10 で実装した。段階8 までは 0 件を維持していた）。
   呼び出しは commit が成立したとき（`hasOwner == true` かつ `committed == true`）に限る。
   Owner を取得できなかった場合と commit が成立しなかった場合は呼ばない。
   Bootstrap publish からは呼ばない。
   引数は `worldId` ではなく `PublicationSequenceId` とする（§19.1）。
   呼び出しは CoordinatorLoop を止めないよう、専用 worker への通知要求のみを行う
   （§19.3）。Snapshot の取得は worker が実行する。

   Receipt は commit の成否に関わらず 1 回通知する（`onPublishProcessed`）。
   Recovery Obligation の `Published` 解決は commit 成立時だけ行う。
   Healthy 通知も commit 成立時だけ行う。
10. **学習ワーカーは有効なセッションがあるときだけ学習する**（第 6 版・問題 A）。
    `activeSession` を `std::optional` にし、初期化失敗時に `reset()` する。
    初回失敗時は Multi-start へ進まず、`Failed` の間は
    `drainCaptureQueue()` / `buildTrainingSegments()` / 評価を呼ばない（§4.7.3）。
11. **初期化失敗の再試行は条件付きにする**（第 6 版）。同一条件では
    250 ms〜5 s の上限付きバックオフまで待つ。署名・取得安定性・実デバイス
    レートの変化は、**ワーカーが次に再試行ゲートを評価した時点**で判定する。
    待機中の条件変化を検知して待機を打ち切る機構は持たないため、バックオフ
    待機中に条件が回復しても最大 5 秒の遅延が生じ得る（§4.7.4）。
    停止要求は待機中でも次のスライス境界で確認する。実装のスライス幅は 25 ms、
    テストの合格上限は 200 ms である（§4.7.4、RB-35）。
12. **1 周の正規化済み candidate を 1 つだけ作る**（第 8 次改訂・是正 A）。
    `evaluateSessionInitRetry()` が `SessionInitRetryEvaluation`（判定 +
    正規化済み candidate）を返し、セッション同一性の比較・HardReset 判定・
    失敗記録が同じ値を使う。ワーカーは正規化しない（§4.7.3.1）。
    この契約を RB-43 が値で固定する。
13. **HardReset 後の drain wildcard を状態として保持する**（第 8 次改訂・是正 B）。
    `activeSession`（実測の識別情報）・HardReset 検出状態・drain 用 wildcard を
    分離し、`Unstable` が複数周続いても wildcard を失わない。解除は論理
    セッション（3 要素）の変更、`activeSession` の喪失、ワーカー終了だけである
    （§4.7.3.2、RB-42）。
14. **Snapshot Producer 接続を実装する**（段階10）。commit が成立した publish の
    sequence を単一スロットへ要求し、専用 worker が Snapshot を取得して公開する。
    valid は `sessionId != 0` かつ `isSnapshotSourceLive()` であり、取得は
    `learnerSnapshotMutex_` の外で行い、epoch の読み直しと書き込みは同じ臨界区間で
    行う（§19、§7.4）。worker の ID は atomic であり、起動前に公開する（段階10 r2）。

本書は**実装承認ではない**。実装開始は別途 Owner の判断を要する。

## 2. 現行コードの確認（実測）

### 2.1 rollback snapshot の型と生成

`src/audioengine/AudioEngine.h:3237-3244`（private）:

```cpp
struct LearnerStateSnapshot {
    convo::NoiseShaperLearnerState state;
    uint64_t timestampUs{0};
    uint64_t publicationSequence{0};
    bool isValid{false};
};
LearnerStateSnapshot lastKnownGoodNoiseShaper_;
```

保持する情報は State / timestamp / publicationSequence / isValid の 4 つで、
セッション識別情報は無い。

生成は `AudioEngine::notifyHealthyPublication()`（`AudioEngine.CtorDtor.cpp:707-723`）
の 1 箇所だけである。

### 2.2 rollback の適用

`AudioEngine::executeRecoveryAction(RecoveryAction::Restore)`
（`AudioEngine.Timer.cpp:2600-2623`）:

```cpp
if (lastKnownGoodNoiseShaper_.isValid && noiseShaperLearner)
    noiseShaperLearner->setState(lastKnownGoodNoiseShaper_.state);
```

照合は `isValid` と非 null のみ。セッション照合は無い。

### 2.3 呼び出し元の実測

`notifyHealthyPublication()` の参照は、宣言（`AudioEngine.h:1780`）と
定義（`AudioEngine.CtorDtor.cpp:707`）の **2 件だけ**で、呼び出し元は 0 件。
現行ツリーでは `lastKnownGoodNoiseShaper_.isValid` は常に `false` であり、
Timer rollback の Learner 適用は実行されない。

これは「設計が正しい」ことを意味しない。呼び出しを追加した時点で経路が有効に
なるため、設計の正しさは専用テストで固定する必要がある（RB-9）。

### 2.4 `setState()` の契約

`NoiseShaperLearner::setState()`（`NoiseShaperLearner.cpp:428-447`）は
`optimizerMutex` を取り、optimizer state・bestCoefficients・progress を更新する。
session 情報は書かない（B-07(a)）。この契約は変更しない。
C09S-7 はこの契約の上に、rollback 側の照合を追加する。

### 2.5 セッション情報の現行の持ち方

現行は 4 要素が **3 つのメンバーに分散**している。

| 正本（`SessionSignature`） | 現行メンバー | 備考 |
|---|---|---|
| `sampleRateHz`（`int`） | `double sessionSampleRate` | 型が異なる二重管理 |
| `bitDepth`（`int`） | `int sessionBitDepth` | 二重管理 |
| `adaptiveCoeffBankIndex`（`int`） | メンバー無し | 学習ワーカーのローカルにのみ存在 |
| `sessionId`（`uint64_t`） | `uint64_t currentSessionId` | 二重管理 |

さらに正規化規則が分散している。

- `captureSessionSignature()`（`NoiseShaperLearner.cpp:1197-1209`）は
  `static_cast<int>(currentSampleRate + 0.5)` で整数化する。
- `resetLearningSession()`（同 `:1232-1237`）は `sampleRateHz <= 0` のとき
  `getAdaptiveSampleRateBankHz()` の double を fallback に使い、
  `bitDepth <= 0` のとき `kAdaptiveBitDepthValues[0]`（16）を使う。
- bank index の範囲 clamp は `AudioEngine.Learning.cpp` の無名 namespace に
  あり、learner からは再利用できない。

### 2.6 `adaptiveCoeffBankIndex` は複合バンク番号である（第 4 版で追加・実測）

`AudioEngine::getAdaptiveCoeffBankIndex()`（`AudioEngine.Learning.cpp:386-392`）は
次の複合インデックスを返す。

```
adaptiveCoeffBankIndex = (srBank * kAdaptiveBitDepthCount + bdIdx) * kLearningModeCount + modeIdx
```

実測した定数（`AudioEngine.h:9-21`）:

| 定数 | 値 | 意味 |
|---|---|---|
| `kAdaptiveNoiseShaperSampleRateBankCount` | 10 | サンプルレートバンク数 |
| `kAdaptiveBitDepthCount` | 3 | ビット深度段数（16 / 24 / 32） |
| `kLearningModeCount` | 6 | 学習モード数（Shortest〜Continuous） |
| `kNumAdaptiveCoeffBanks` | **180** | 複合バンクの総数（10 × 3 × 6） |

したがって `SessionSignature::adaptiveCoeffBankIndex` と
`AudioEngine::currentAdaptiveCoeffBankIndex` の有効範囲は **`[0, 180)`** である。
`0..9` は「サンプルレートバンク番号」であり、複合バンク番号の一部でしかない。

**第 3 版の誤り**: 第 3 版 §4.3 は `adaptiveCoeffBankIndex >= 10` を無効、
§6.2 は `[0, 10)` へ clamp としていた。これはサンプルレートバンク番号と複合
バンク番号の混同であり、正常な bank 10〜179 を誤って拒否し、さらに
`getAdaptiveSampleRateBankHz()` へ複合番号を渡すと内部 clamp により
**常に 768000 Hz（bank 9）** を返す。第 4 版で全面撤回する。

複合番号から成分を取り出す式:

```
srBankIndex = adaptiveCoeffBankIndex / (kAdaptiveBitDepthCount * kLearningModeCount)   // 18 で割る
bdIndex     = (adaptiveCoeffBankIndex / kLearningModeCount) % kAdaptiveBitDepthCount    // 6 で割った余りを 3 で割る
modeIndex   = adaptiveCoeffBankIndex % kLearningModeCount
```

`adaptiveCoeffBankIndex` が `[0, 180)` の外にある場合、これらの式は意味を持たない。
成分分解は**範囲検査の後**にだけ行う。

現行のバンク選択処理との整合（実測）:

- `captureSessionSignature()` は `currentAdaptiveCoeffBankIndex` をそのまま読む
  （複合番号）。`sampleRateHz` は `currentSampleRate + 0.5` の整数化で独立に取る。
- `resolveAdaptiveCoeffBankIndex(double)` は sample rate を 10 バンクへ最近傍解決する。
- `getAdaptiveBitDepthIndex(int)` は 16→0 / 24→1 / 32→2 へ写す。
- 3 つを合成した値が複合バンク番号であり、`sampleRateHz` / `bitDepth` /
  `adaptiveCoeffBankIndex` は**独立な 3 要素ではなく、整合していなければならない
  3 要素**である。照合で 3 要素すべてを比較するのはこの整合を保証するためである。


## 3. 採用する設計方針（方針 2・条件付き）

「セッション A の rollback snapshot が B に適用される」問題に対し、
**方針 2（世代識別子を追加し、適用時に照合する）を条件付きで採用**する。

不採用の方針と理由:

| 方針 | 内容 | 判断 |
|---|---|---|
| 1 | 適用を許容しリスクとして記録 | 不採用。A の係数・`bestScore`・`iteration` が B に適用され、UI と実進捗が食い違う |
| 3 | セッション切替時に snapshot を無効化 | 不採用。learner → engine の通知経路が新たに必要になり、変更範囲が広がる |
| **2** | **snapshot に 4 要素を持たせ、適用時に照合** | **採用（条件付き）** |

条件は次の 3 つである。

1. 照合と適用を単一の `sessionMutex` 区間で行う（§5.2）。
2. `SessionSignature` を 4 要素の唯一の正本にする（§6）。
3. AudioEngine 側 snapshot を mutex で保護し、ロック順序を守る（§7）。

## 4. セッション同一性の定義

### 4.1 4 要素の一致

ロールバック適用の可否は、次の 4 要素の**全てが一致**する場合だけ許可する。

| 要素 | 型 | 意味 |
|---|---|---|
| `sessionId` | `std::uint64_t` | `dsp->currentCaptureSessionId`。DSP 差し替えで変わる |
| `sampleRateHz` | `int` | 学習の前提。異なれば係数の意味が変わる |
| `bitDepth` | `int` | 同上 |
| `adaptiveCoeffBankIndex` | `int` | 学習対象のバンク。**複合番号**（`0..179`、§2.6） |

### 4.2 `sessionId == 0` は常に無効

`sessionId == 0` は「未束縛」を表す無効値として扱う。

- snapshot 側が 0 → **適用拒否**。
- 現在側が 0 → **適用拒否**。
- **両側が 0 でも一致と認めない。**

`drainCaptureQueue()` の `sessionIdCompatible`（0 をワイルドカードにする）とは
**異なる**規則である。前者は音声ブロックの受け入れ、後者は学習状態の適用であり、
要求が違う。この差異を実装コメントに明記する。

### 4.2.1 「現在側」の意味

照合の「現在側」は **learner が現在学習しているセッション**（`currentSession_.signature`。`lifecycle == Active` のときだけ有効）
であり、AudioEngine の設定値（`currentSampleRate` / `currentAdaptiveCoeffBankIndex`）
ではない。

この区別は重要である。学習モードを切り替えた直後は、engine の bank index が
変わっていても learner の optimizer は旧バンクの状態を保持している。この窓では
旧バンクの snapshot を適用するのが正しく、engine 側の設定に合わせて拒否すると
かえって不整合になる。`currentSession_` は `resetLearningSession()` で
だけ更新されるため、「learner が実際に切り替えた時点」と一致する。

### 4.2.2 初期状態は fail-closed

`currentSession_` の既定値は `Empty`（署名は全 0）である。learner の最初の
`resetLearningSession()` より前は `sessionId == 0` のため、照合は
`InvalidCurrentSession` を返し、rollback は拒否される。fail-closed であり、
意図した動作である。

### 4.3 基本の無効条件と内部整合性（第 5 版で拡張）

「有効な署名」は次の 2 段で判定する。**両方を満たさなければ無効**である。

#### 4.3.1 基本の無効条件（値域）

正規化後の値が次を満たさない場合は「無効」として適用拒否する。

- `sampleRateHz <= 0`
- `bitDepth <= 0`
- `adaptiveCoeffBankIndex < 0` または `>= kNumAdaptiveCoeffBanks`（**180**）

**`sessionId == 0` は値域条件に含めない**。`sessionId` は DSP の RCU 読みであり、
`Captured` でも 0 になり得る（§4.5.2）。`isConsistentSessionKey()` は
`sessionId` を見ず、「値域 + 内部整合」だけを判定する。`sessionId == 0` の拒否は
照合（§4.2）で `InvalidSnapshotSession` / `InvalidCurrentSession` として行う。
この分離により、`sessionId == 0` で初期化されたセッションは `Active` になり得るが、
rollback は必ず拒否される（§4.5.2 の記述と一致）。

これに加えて、第 5 版では値そのものの**有限性**も要求する。

- `std::isfinite(static_cast<double>(sampleRateHz))` は `int` なので常に真
  （`int` に NaN は無い）。ただし fallback 計算の途中で `double` を経由するため、
  `double` の段階で有限性を検査する（§6.2 規則 2）。
- `bitDepth` は `int` なので有限性の検査は不要。

#### 4.3.2 内部整合性（第 5 版で追加）

`adaptiveCoeffBankIndex` は複合バンク番号（§2.6）であり、`sampleRateHz` と
`bitDepth` は**その番号から導出される値と整合していなければならない**。
4 要素の単純一致だけでは、両側に同じ不整合値が入った場合に `Match` に
なり得る。したがって **snapshot 側と current 側のそれぞれについて**、
次を独立に検証する。

**検査順（範囲外 bank を先に成分分解しない）**

1. `adaptiveCoeffBankIndex` が `[0, kNumAdaptiveCoeffBanks)` にあるか。
   範囲外なら**成分分解を行わず**、その署名を無効とする。
2. 範囲内のときだけ成分を求める:
   `srBank = bank / 18`、`bdIdx = (bank / 6) % 3`、`modeIdx = bank % 6`。
3. `bdIdx` と `bitDepth` の対応を検査する（§4.3.3）。
4. `srBank` と `sampleRateHz` の対応を検査する（§4.3.4）。
5. `modeIdx` が `[0, kLearningModeCount)` にあることを検査する（§4.3.5）。

各検査の詳細は次項以降に示す。**1 つでも満たさなければ、その署名は無効**で
あり、4 要素の比較に進まない。

#### 4.3.3 bitDepth と bdIdx の整合性（第 5 版で追加）

現行の対応は `getAdaptiveBitDepthIndex()`（`AudioEngine.Learning.cpp:379-384`）で
決まる。

| `bitDepth` | `getAdaptiveBitDepthIndex()` |
|---|---|
| `<= 16` | 0 |
| `<= 24` | 1 |
| それ以外（`<= 32`） | 2 |

すなわち 16→0 / 24→1 / 32→2 である。複合番号から求めた `bdIdx` と、
`bitDepth` を `getAdaptiveBitDepthIndex()` に通した結果が一致しなければ無効。

```cpp
// 純粋関数内の判定（getAdaptiveBitDepthIndex と同じ規則を値で持つ）
const int bdIdxFromValue = (bitDepth <= 16) ? 0 : (bitDepth <= 24 ? 1 : 2);
if (bdIdxFromValue != bdIdxFromBank) return Invalid;
```

**16 bit fallback の扱い**: 現行 `resetLearningSession()` は `bitDepth <= 0` のとき
`kAdaptiveBitDepthValues[0]`（16）で埋める（`NoiseShaperLearner.cpp:1235-1237`）。
この fallback は維持する。16 は `bdIdx = 0` に対応するため、bank が
`bdIdx = 0` の範囲（`bank % 18 < 6`）にある限り整合する。bank が `bdIdx != 0` の
範囲にあるのに `bitDepth <= 0` だった場合は、fallback の 16 と bank の bdIdx が
食い違うため**無効**になる。これは意図した fail-closed である
（現行の fallback が「bank と無関係に 16 を入れる」ことの帰結）。

#### 4.3.4 sampleRateHz と srBank の整合性（第 5 版で追加）

**単純な「bank の代表値と完全一致」では判定しない。** 現行の bank 選択は
最近傍であり、`captureSessionSignature()` の整数化とも丸めが異なる。

現行の実装（実測）:

| 関数 | 規則 |
|---|---|
| `resolveAdaptiveCoeffBankIndex(double)`（`AudioEngine.Learning.cpp:361-377`） | 10 個の代表値との**絶対距離が最小**の bank を選ぶ。同距離なら**先に見つかった方**（小さい bank）が残る（`<` 比較） |
| `getAdaptiveSampleRateBankHz(int)`（同 `:356-359`） | 代表値を返す。範囲外は 0〜9 へ clamp |
| `captureSessionSignature()`（`NoiseShaperLearner.cpp:1200`） | `static_cast<int>(currentSampleRate + 0.5)` で整数化（正数前提の四捨五入） |

代表値は
`44100 / 48000 / 88200 / 96000 / 176400 / 192000 / 352800 / 384000 / 705600 / 768000`。

したがって整合性の判定は「最近傍が `srBank` と一致するか」で行う。これは
`resolveAdaptiveCoeffBankIndex()` と同じ規則であり、境界の丸め差も吸収する。

```cpp
// 署名の sampleRateHz（整数）から最近傍 bank を求める。
// resolveAdaptiveCoeffBankIndex() と同じ「絶対距離最小・同距離は小さい bank」。
// 純粋関数内に代表値テーブルを持つ（AudioEngine.h を include しない）。
int nearestBankOf(int sampleRateHz) noexcept;
// 判定
if (nearestBankOf(sampleRateHz) != srBank) return Invalid;
```

**境界の扱い（明示）**: 代表値のちょうど中間（例 46100 Hz は 44100 と 48000 の
中間）では、`resolveAdaptiveCoeffBankIndex()` の `<` 比較により**小さい bank**
（44100）が選ばれる。`nearestBankOf()` も同じ規則にする。距離が等しい場合に
大きい bank を選ぶ実装は不一致を生むため、RB-21 で固定する。

**`int` 化の丸め**: 第 6 次改訂では `captureSessionSignature()` も `checkedRateHz()`
（§6.2.4）を通す。`std::llround()` は正の値で「0.5 を遠ざける」ため、現行の
`static_cast<int>(sr + 0.5)` と同じ結果になる。`sr <= 0` のときは
`kRateCaptureFailed` になり、§6.2 の fallback 経路に入るため、ここでは
`sampleRateHz > 0` を前提にしてよい。

#### 4.3.5 modeIdx の有効性（第 5 版で追加）

`modeIdx = bank % 6` は `0..5` の範囲に必ず収まる（`bank` が `[0,180)` のため）。
したがって**追加の範囲検査は数学的に不要**である。

ただし、この事実を設計に明記しておく。`kLearningModeCount` が 6 から変わった
場合（例 8 モードへ拡張）は、`bank / 18` と `bank % 6` の式自体が変わるため、
定数一致の `static_assert`（§6.9）で検出する。

**重要な制約**: 現行の `SessionSignature`（`NoiseShaperLearner.h:222-228`）には
**独立した learning mode フィールドが存在しない**。`modeIdx` は bank 番号の
成分としてしか存在しない。したがって「mode の値そのものを照合する」設計には
できない。modeIdx は「bank の分解結果が整合しているか」の一部としてのみ扱う。

**第 3 版からの修正**: `adaptiveCoeffBankIndex` の上限を
`kAdaptiveNoiseShaperSampleRateBankCount`（10）から `kNumAdaptiveCoeffBanks`
（180）へ改めた。`adaptiveCoeffBankIndex` は複合バンク番号（§2.6）であり、
10 は「有効な複合番号」である。第 3 版の規則では bank 10〜179 をすべて
無効と誤判定し、正常なセッションの rollback を拒否していた。

境界値の扱い:

| 値 | 判定 | 成分（srBank / bdIdx / modeIdx） | 意味 |
|---|---|---|---|
| `-1` | 無効 | ― | 負数 |
| `0` | 有効 | 0 / 0 / 0 | 44100 Hz / 16 bit / Shortest |
| `9` | 有効 | 0 / 1 / 3 | 44100 Hz / 24 bit / Long |
| `10` | 有効 | 0 / 1 / 4 | 44100 Hz / 24 bit / Ultra |
| `17` | 有効 | 0 / 2 / 5 | 44100 Hz / 32 bit / Continuous（srBank 0 の末尾） |
| `18` | 有効 | 1 / 0 / 0 | 48000 Hz / 16 bit / Shortest（srBank 1 の先頭） |
| `179` | 有効 | 9 / 2 / 5 | 768000 Hz / 32 bit / Continuous（最大） |
| `180` | 無効 | ― | `kNumAdaptiveCoeffBanks` 以上 |

**注意**: `9` と `10` はどちらも srBank 0（44100 Hz）である。複合番号の
サンプルレート成分が変わるのは `17 → 18` の境界である。第 3 版の
「10 が上限」という誤りは、この 2 つの境界（bd/mode の境界と sr の境界）を
混同したことに由来する。

`sampleRateHz` と `bitDepth` は複合バンク番号から独立に取得される値であり、
照合では 3 要素を独立に比較する。3 要素が同時に整合していない snapshot は
一致しないため、誤適用は起きない。

**`kNumAdaptiveCoeffBanks` の重複定義を避ける**: `RollbackSessionMatch.h` は
`AudioEngine.h` を include できない（RT 経路の依存を持ち込まない方針）。
そのため同ヘッダに `kRollbackCoeffBankCount = 180` を置き、値の一致を
RB-13（構造テスト）で固定する。片方だけ変更されたらテストが落ちる。

### 4.4 純粋関数としての照合（第 5 版で拡張）

照合規則は純粋関数に切り出し、製品とテストで共有する。

```cpp
// src/audioengine/RollbackSessionMatch.h（新規・純粋ヘッダ）
// AudioEngine.h は include しない（RT 経路の依存を持ち込まない）。
inline constexpr int kRollbackCoeffBankCount = 180;   // == kNumAdaptiveCoeffBanks
inline constexpr int kRollbackSampleRateBankCount = 10;
inline constexpr int kRollbackBitDepthCount = 3;
inline constexpr int kRollbackLearningModeCount = 6;

struct RollbackSessionKey
{
    std::uint64_t sessionId = 0;
    int sampleRateHz = 0;
    int bitDepth = 0;
    int adaptiveCoeffBankIndex = 0;
};

enum class RollbackMatchResult : std::uint8_t
{
    Match = 0,
    InvalidSnapshotSession,   // snapshot 側が無効（値域 or 内部不整合）
    InvalidCurrentSession,    // 現在側が無効（値域 or 内部不整合）
    Mismatch                  // 両側とも有効だが 4 要素のいずれかが不一致
};

// 署名 1 つが「値域内かつ内部整合」かを判定する純粋関数。
// sampleRateHz <= 0 / bitDepth <= 0 / bank 範囲外 / rate⇔srBank / bitDepth⇔bdIdx
// のいずれかに違反すれば false。sessionId は見ない（照合側で判定する）。
[[nodiscard]] bool isConsistentSessionKey(const RollbackSessionKey& key) noexcept;

RollbackMatchResult evaluateRollbackSessionMatch(const RollbackSessionKey& snapshot,
                                                 const RollbackSessionKey& current) noexcept;
```

**判定順（固定）**:

1. snapshot 側の**値域**判定 → だめなら `InvalidSnapshotSession`
2. snapshot 側の**内部整合性**判定 → だめなら `InvalidSnapshotSession`
3. current 側の**値域**判定 → だめなら `InvalidCurrentSession`
4. current 側の**内部整合性**判定 → だめなら `InvalidCurrentSession`
5. 4 要素の一致判定 → `Match` / `Mismatch`

この順序により、次を一意に固定できる。

| ケース | 結果 |
|---|---|
| snapshot の `sessionId == 0`（現在側は非 0） | `InvalidSnapshotSession`（RB-6） |
| 両側 `sessionId == 0` | `InvalidSnapshotSession`（RB-7。両側 0 を一致と認めない） |
| snapshot の bank が 180 | `InvalidSnapshotSession`（RB-11） |
| **両側に同じ不整合署名** | `InvalidSnapshotSession`（RB-19）。`Match` にしない |
| snapshot は整合・current は不整合（同じ値） | `InvalidCurrentSession`（RB-16 / RB-18） |
| 両側とも整合だが値が違う | `Mismatch`（RB-2〜RB-5） |

**`Match` になるのは「両側とも値域を満たし、両側とも内部整合で、4 要素が一致」
する場合だけ**である。4 要素の比較だけを行う実装は不合格（RB-19 が検出する）。

**enum を増やさない理由**: 内部不整合は「その署名が無効」である点で値域違反と
同じ扱いにする。`InvalidSnapshotSession` / `InvalidCurrentSession` の 2 つで
「どちら側が悪いか」は区別でき、ログの reason としても十分である。新しい enum を
増やすと既存 RB-6 / RB-7 / RB-11 / RB-12 の期待値を書き換える必要が生じるため、
第 5 版では追加しない。

`kRollbackCoeffBankCount` などの値は `AudioEngine.h` の定数と一致させる。
純粋ヘッダは `AudioEngine.h` を include しないため、値の一致は
`static_assert`（§6.9）と RB-13（構造テスト）の二段で固定する。

### 4.5 `captureSessionSignature()` の取得整合性（第 5 版で追加）

`captureSessionSignature()`（`NoiseShaperLearner.cpp:1197-1209`）は
`currentSampleRate` / `ditherBitDepth` / `currentAdaptiveCoeffBankIndex` を
**別々の atomic から独立に読む**。したがって設定変更と競合すると、異なる時点の
値が 1 つの署名に混在し得る。

**第 6 版の変更**: 戻り値を `SignatureCaptureResult` にし、`status` で
「取得できたか」を表す。`resetLearningSession()` の引数も
`SignatureCaptureResult` に変える（§6.2 のコード断片）。呼び出し元は
`workerThreadMain` の 2 箇所だけであり、どちらも結果をそのまま渡す。

#### 4.5.1 現行の更新経路（実測）

| 値 | 書き込み元 | 順序 |
|---|---|---|
| `currentSampleRate` | `prepareToPlay`（`:153`）と `releaseResources`（`:143` で 0.0） | `currentSampleRate` を書く → 後段で `selectAdaptiveCoeffBankForCurrentSettings()`（`:199`） |
| `ditherBitDepth` | `setDitherBitDepth`（`AudioEngine.Parameters.cpp:425`） | `ditherBitDepth` を書く → `selectAdaptiveCoeffBankForCurrentSettings()`（`:432`） |
| `currentAdaptiveCoeffBankIndex` | `selectAdaptiveCoeffBankForCurrentSettings()`（`AudioEngine.Learning.cpp:420`） | 上記 2 つの**後**に再計算して書く |

**3 つの atomic は同時に更新されない。** 書き込み順は「rate / bitDepth →
bankIndex」であり、bankIndex が最後に追いつく。したがって取得がこの窓に入ると、
新しい rate と古い bankIndex の組み合わせが観測され得る。

#### 4.5.2 採用する方式: 明示的な取得状態 + 二重読み + 再取得（第 6 版で改訂）

第 5 版は 3 回失敗時に全フィールド 0 の `SessionSignature` を返していた。これは
「取得失敗」と「bank 0 の正常なセッション」を区別できず、後段の正規化で
44100 Hz の学習セッションとして初期化され得た（**問題 A**）。第 6 版は戻り値を
**状態付きの結果型**に変え、失敗を署名として表現しない。

```cpp
// NoiseShaperLearner.h（private）
enum class SignatureCaptureStatus : std::uint8_t
{
    Captured = 0,   // 3 要素が 2 回連続で一致した。signature は実測値
    Unstable        // 3 回とも 2 回連続で一致しなかった。signature は不定
};

struct SignatureCaptureResult
{
    SignatureCaptureStatus status = SignatureCaptureStatus::Unstable;
    SessionSignature signature{};   // status == Captured のときだけ読んでよい
};
```

`kSignatureCaptureAttempts` は `NoiseShaperLearner` の private
`static constexpr int = 3` とする（マクロにしない）。

`signature` を `Captured` 以外で読むことは契約違反とする（RB-29 で固定する）。
型で強制はしないが、`resetLearningSession()` は `status` を最初に検査し、
`Unstable` なら `signature` に触れずに失敗経路へ入る。

**`Captured` の署名に `sessionId == 0` が入る場合**: `sessionId` は DSP の
RCU 読みであり、DSP 差し替え中は 0 になり得る（実測: `currentCaptureSessionId`
の既定値は 0、`AudioEngine.h:1031`）。`Captured` は「3 要素が安定していた」
ことだけを意味するため、`sessionId == 0` でも `Captured` になる。この場合は
§4.7.2 のゲートを通した後、`Active` にしても rollback は `sessionId == 0` の
規則（§4.2）で拒否される。**取得の成否と `sessionId` の有効性は別**である
（問題 A-8 の「`sessionId != 0` を成功条件にしない」に対応）。

```cpp
SignatureCaptureResult captureSessionSignature() noexcept
{
    for (int attempt = 0; attempt < kSignatureCaptureAttempts; ++attempt)  // 3
    {
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
        convo::c09s7test::onSignatureCaptureStage(attempt * 2);       // テスト専用（§9.10）
#endif
        const SessionSignature first = readSessionSignatureAtomics();
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
        convo::c09s7test::onSignatureCaptureStage(attempt * 2 + 1);   // テスト専用（§9.10）
#endif
        const SessionSignature second = readSessionSignatureAtomics();
        if (!sameThreeFields(first, second))
            continue;                      // 読みの途中で更新された
        return { SignatureCaptureStatus::Captured, first };
    }
    return { SignatureCaptureStatus::Unstable, SessionSignature{} };
}
```

**成功の判定は `status == Captured` だけ**である。`sampleRateHz != 0` や
`sessionId != 0` を成功条件にしない（問題 A-8）。`sampleRateHz == 0` は
`releaseResources()` 後の正当な実測値であり、`Captured` になり得る。その場合は
§6.2.3 の段 2 / 段 3 がレートを決め、決まらなければ初期化拒否になる。

**内部整合性の検査を取得ループから外した理由（第 6 版）**: 第 5 版は
`isConsistentSessionKey()` を再取得条件に含めていた。そのため「安定して読めたが
内部不整合」の署名も 3 回後に全 0 へ置き換わり、問題 A の bank 0 化を招いた。
第 6 版は**取得（stability）と内容の妥当性（consistency）を分離**する。
`Captured` は「その時点の実測値が安定していた」ことだけを意味し、内容が有効かは
`SessionLifecycle`（§4.6）と照合（§4.4）で別に判定する。これにより、実測値を
捏造値で置き換える経路がなくなる。

**「安定」の意味（正確に）**: 2 回の読みが 3 要素で一致したことは、その 2 回の
間に値が変わらなかったことを意味する。書き込みが
「rate → bankIndex」の順で起きる場合、2 回の読みが同じでも「rate は新・
bankIndex は旧」の状態を観測し得る（書き込みが両者の間で止まっていれば、
その組み合わせは安定して観測できる）。したがって `Captured` は
「混合していない」ことを意味しない。混合の検出は §4.7.2 の整合性ゲートが行う。

#### 4.5.3 残存する制約（明示）

取得の安定性（2 回連続一致）だけでは、次の窓は排除できない。

- 書き込みが `currentSampleRate` と `currentAdaptiveCoeffBankIndex` の間で
  停止し、しかもその組み合わせが**偶然に内部整合**になる場合。
  例: rate が 44100 から 88200 へ変わり、bank がまだ srBank 0 のまま。
  `nearestBankOf(88200) == 2` なので srBank 0 とは不整合になり、§4.7.2 の
  整合性ゲートで検出できる。
- rate が 44100 → 43000（どちらも srBank 0 の範囲）のように、**最近傍 bank が
  変わらない範囲**の変更中は、3 要素は整合したまま観測される。この場合は
  使われるレートが 44100 でも 43000 でも srBank 0 として同じ扱いになるため、
  学習・rollback の意味は変わらない。

つまり、`nearestBankOf()` の結果が変わるときは整合性ゲートで検出され、
変わらないときは bankIndex の遅れが意味を持たない。この論証は
「rate → bankIndex の書き込み順」に依存する（§6.7-8 で実装時に確認する）。

`releaseResources()` が `currentSampleRate = 0.0` を書いた直後は、
`sampleRateHz` が 0 の `Captured` 署名になり得る。これは §6.2.3 の段 2 / 段 3 で
レートを決め、決まらなければ初期化拒否になる（0 Hz を後続へ渡さない）。

**保証できない範囲（明示）**: 次の 3 つは本設計でも保証しない。

1. 3 つの atomic の読みが同一時刻のスナップショットであること。個別の atomic を
   読む以上、読みの間に起きた変更を「同時に見た」ことは保証できない。保証するのは
   「2 回連続で同じ値が読めた」ことと「その値が内部整合であること」までである。
2. 内部整合な混合署名を 100% 排除すること。上記の「最近傍 bank が変わらない範囲」
   では混合が残り得る。実害がないことを論証で示すにとどまる。
3. 将来 `selectAdaptiveCoeffBankForCurrentSettings()` の呼び出し位置が変わった場合の
   性質。書き込み順が変われば §4.5.3 の論証は成立しない（RB-31 で構造を固定する）。

#### 4.5.4 実装時の確認事項

1. `readSessionSignatureAtomics()` は `acquire` で読む（既存と同じ）。
2. `sameThreeFields()` は `sampleRateHz` / `bitDepth` / `adaptiveCoeffBankIndex` の
   3 つを比較する。`sessionId` は DSP の RCU 読みなので、再取得の判定には
   使わない（DSP 差し替えは別の整合性軸であり、`sessionId == 0` は照合で拒否される）。
3. 再取得回数は 3 回で固定する（`kSignatureCaptureAttempts`）。無限ループにしない。
4. `Unstable` を返した場合、呼び出し側は**署名を正規化しない**。§4.6.3 の
   失敗経路へ入り、初期化を拒否する。全 0 の署名を作って正規化する経路を残さない。
5. **RT スレッドへの影響なし**。`captureSessionSignature()` は学習ワーカーから
   呼ばれ、音声スレッドからは呼ばれない（実測: 呼び出し元は `workerThreadMain` の
   2 箇所のみ）。テスト用フック（§9.10）も同じスレッドでだけ動く。

### 4.6 セッション生存状態（第 6 版で追加・問題 B）

**第 5 版の欠陥**: 初期化に失敗したとき `currentSessionSignature_` を更新せず
return した。するとセッション A の署名が残り、A の snapshot が「現在のセッション」
と一致して rollback が許可される。次の遷移で誤適用が起きる。

1. セッション A の初期化が成功し、`currentSessionSignature_ = A`。
2. A の rollback snapshot が取得される。
3. セッション B への切替が始まる。
4. B の初期化に失敗する（レート不明など）。
5. `currentSessionSignature_` は A のまま残る。
6. A の snapshot を適用すると `Match` になり、A の State が B の Learner へ入る。

第 6 版は「署名」と「その署名が現在有効か」を分離し、**生存状態**を同じ
臨界区間で管理する。

```cpp
// NoiseShaperLearner.h（private）
enum class SessionLifecycle : std::uint8_t
{
    Empty = 0,       // 初期状態。まだ一度も初期化していない
    Initializing,    // 切替開始。署名は無効。rollback 照合に使ってはならない
    Active,          // 初期化成功。signature が有効
    Failed           // 初期化失敗。署名は無効。次の切替まで維持する
};

struct SessionState
{
    SessionLifecycle lifecycle = SessionLifecycle::Empty;
    SessionSignature signature{};   // lifecycle == Active のときだけ有効
    std::uint64_t generation = 0;   // 遷移ごとに +1（テストの観測用）
    SessionInitFailureReason lastFailure = SessionInitFailureReason::None;
};

SessionState currentSession_;      // sessionMutex が保護する
```

`SessionInitFailureReason` は再試行制御（§4.7.4）と共用する純粋型で、
`src/audioengine/SessionInitRetryPolicy.h`（新規・純粋）に置く。

```cpp
enum class SessionInitFailureReason : std::uint8_t
{
    None = 0,
    UnstableCapture,        // 取得が Unstable
    NoValidSampleRate,      // レートを確定できない
    InconsistentSignature   // 値域または内部整合性の違反
};
```

`lastFailure` は `lifecycle == Failed` のときだけ `None` 以外になる。
`beginSessionSwitch()` と `commitSessionInitialized()` が `None` に戻し、
`abortSessionInitialization(reason)` が理由を記録する。これにより、
ワーカーは `errorMessage` の文字列を解析せずに失敗理由を得られる。

`currentSessionSignature_` という単独メンバーは置かない。署名と状態が別々に
更新される余地を残さないため、**1 つの構造体**にする。

#### 4.6.1 遷移規則

| 遷移 | 契機 | `lifecycle` | `signature` | `lastFailure` | `generation` |
|---|---|---|---|---|---|
| 初期 | 構築 | `Empty` | 全 0 | `None` | 0 |
| Empty → Initializing | `beginSessionSwitch()`（切替開始） | `Initializing` | 全 0 にクリア | `None` | +1 |
| Initializing → Active | `commitSessionInitialized(sig)`（初期化成功の最終点） | `Active` | `sig` | `None` | +1 |
| Initializing → Failed | `abortSessionInitialization(reason)`（初期化失敗） | `Failed` | 全 0 のまま | `reason` | +1 |
| Active → Initializing | 次の切替開始 | `Initializing` | 全 0 にクリア | `None` | +1 |
| Failed → Initializing | 次の切替開始（再試行を含む） | `Initializing` | 全 0 にクリア | `None` | +1 |

**不変条件**:

- `lifecycle != Active` のとき `signature` は全 0 である。
- `lifecycle == Active` のときだけ `signature` を照合に使う。
- `lastFailure != None` は `lifecycle == Failed` のときだけである。
- 遷移は必ず `sessionMutex` の下で行い、`signature` / `lifecycle` /
  `lastFailure` を同じ臨界区間で更新する。片方だけ更新される瞬間を作らない。

#### 4.6.2 rollback 照合との関係

`tryApplyRollbackSnapshot()` は `sessionMutex` を取った直後に
`currentSession_` を読む。

```cpp
const SessionState current = currentSession_;   // sessionMutex 保持中
if (current.lifecycle != SessionLifecycle::Active)
    return { false, RollbackMatchResult::InvalidCurrentSession };
const auto result = evaluateRollbackSessionMatch(snapshot, toKey(current.signature));
```

`Initializing` / `Failed` / `Empty` はすべて `InvalidCurrentSession` として拒否する。
**初期化中と初期化失敗のどちらでも rollback は許可されない**（問題 B-2 / B-3）。
理由は、その時点の Learner がどのセッションの State を保持しているか確定できない
ためである。`Failed` を `Active` と誤認する経路を作らない。

#### 4.6.3 初期化失敗時の制御フロー

`resetLearningSession(const SignatureCaptureResult& captured, bool resume)` を
次の順に変える。**`sessionMutex` はこの関数自身が、現行コードと同じ位置
（`segmentBuffer->clear()` とカウンタ初期化の後、`:1244`）で取得する。** 呼び出し側
（`workerThreadMain`）は事前に取得しない（§5.1 の責務表）。下の 1〜6 を
同じ臨界区間で実行する。ロックの外にある前段（`:1213-1230`）は第 5 版から
変えない。この区間では `lifecycle` はまだ旧状態のままであり、旧セッションに
対する rollback は引き続き正当である（切替はまだ始まっていない）。

**初期化中に使う署名は、引数 `captured` を正規化したローカル値 `target` である。**
`currentSession_.signature` は `commitSessionInitialized()` まで全 0 なので、
下の 4・5 で `currentSession_` を参照してはならない。

1. `beginSessionSwitch()` を呼び、`Initializing` へ遷移して署名をクリアする。
   **取得結果の検査より前**に行う（前セッションの署名を先に消す）。
2. `captured.status` を検査する。`Unstable` なら
   `abortSessionInitialization(SessionInitFailureReason::UnstableCapture)` を呼び、
   `Status::Error` と
   `setErrorMessage("Learning session rejected: unstable session signature")` を
   設定して return する。`captured.signature` には触れない。
   `configureEvaluationContexts()` も初期係数計算も呼ばない。
3. `normalized = normalizeSessionSignature(captured.signature)` を作る。
   `normalizeSessionSignature()` の内部で §6.2.3 の 3 段 fallback が走り、
   bitDepth の補完も行われる。戻ってきた `normalized.sampleRateHz` が 0
   （＝ 3 段すべて不成立）なら
   `abortSessionInitialization(SessionInitFailureReason::NoValidSampleRate)` を呼び、
   `Status::Error` と
   `setErrorMessage("Learning session rejected: no valid sample rate")` を設定して
   return する。レートの再計算はしない（正規化が決めた値をそのまま使う）。
4. `normalized` が `isConsistentSessionKey(toKey(normalized))` を満たすか検査する
   （§4.7.2 の検査 3）。満たさなければ
   `abortSessionInitialization(SessionInitFailureReason::InconsistentSignature)` を呼び、
   `setErrorMessage("Learning session rejected: inconsistent session signature")` を
   設定して return する。
5. ここまで到達したときだけ `configureEvaluationContexts(normalized のレート)` を
   呼び、`loadLearnedStateUnlocked(stateFile, normalized)` / `setState()` /
   初期係数計算（`normalized` の rate と bitDepth を使う）を行う。
   `currentSession_` はまだ `Initializing` で全 0 なので参照しない。
6. すべて成功したら `commitSessionInitialized(normalized)` を呼び、
   `Active` と署名を同時に公開する。

**失敗経路では `Active` に遷移しない。** したがって以前のセッションの署名が
残ることはない（`beginSessionSwitch()` が先にクリアするため）。問題 B の
シナリオは `Failed` で止まり、A の snapshot は `InvalidCurrentSession` になる。

**`Status::Error` を残す理由**: `Failed` は Learner の内部状態であり、
UI と既存ログは `progress.status` / `errorMessage` を見ている。両方を設定して
初めて「学習が始まっていない」ことが既存の観測点から分かる。片方だけにしない。

**`beginSessionSwitch()` を `resume` 分岐より前に置く理由**: `resume=true` の
再初期化でも同じ失敗があり得る（問題 B は再初期化経路で顕在化した）。`resume` の
有無で署名の無効化を分岐させない。`resume` は「State を復元するか」だけを
制御し、「前の署名を残すか」は制御しない。

#### 4.6.4 失敗時の戻り値・状態表現

`resetLearningSession()` は `void` のままにする（既存の呼び出し元 2 箇所を
変えない）。失敗は次の 3 つで観測できる。

| 表現 | 内容 | 観測方法 |
|---|---|---|
| `SessionLifecycle::Failed` | セッションが有効でない | `C09S7RollbackTestAccess::lifecycle()` |
| `SessionInitFailureReason` | 失敗の種類（再試行制御に使う） | `C09S7RollbackTestAccess::lastFailureReason()` |
| `progress.status == Status::Error` | 学習が開始していない | 既存の公開 API |
| `errorMessage` | 失敗理由の文字列 | `getErrorMessage()` |

**成功の判定に `sampleRateHz != 0` を使わない**（問題 A-8）。`sampleRateHz == 0`
は `releaseResources()` 後の正当な実測値であり、`Active` になり得ないのは
「レートが確定しなかった」場合だけである。判定は `lifecycle` と
`Status::Error` の有無で行う。

### 4.7 初期化の全経路での一貫性（第 6 版で追加）

問題 A と B は、どちらも「取得・初期化の途中状態が後続へ漏れる」ことで起きる。
第 6 版は経路ごとに次の不変条件を置く。

#### 4.7.1 経路の全数

| # | 経路 | 入口 | 署名の取得 | 失敗時の状態 |
|---|---|---|---|---|
| 1 | 学習ワーカー初回 | `workerThreadMain` `:805` → `resetLearningSession` | `captureSessionSignature()` | `Failed` |
| 2 | 学習ワーカー再初期化 | `workerThreadMain` `:967` → `resetLearningSession` | 同上 | `Failed` |
| 3 | rollback 適用 | Timer → `tryApplyRollbackSnapshot` | `currentSession_` を読むだけ | 状態を変えない |
| 4 | 保存 | worker → `captureLearnedStateSnapshot` | `currentSession_` を読むだけ | 状態を変えない |
| 5 | 停止 | `stopLearning` / デストラクタ | 取得しない | 状態を変えない |

経路 1 / 2 だけが `lifecycle` を `Initializing` へ動かす。3 / 4 / 5 は読むだけで、
遷移を起こさない。

経路 2 の失敗を扱うときの追加規則（§4.7.3）: ワーカーは `activeSession` を
`resetLearningSession()` の**成功後**にだけ更新し、失敗時は `reset()` する。
学習処理（`drainCaptureQueue()` / `buildTrainingSegments()`）は
`activeSession` がある間だけ呼ぶ。待機は §4.7.4 の再試行ゲートに従う。

#### 4.7.2 取得から公開までの整合性ゲート

経路 1 / 2 は、`Initializing` の間に次の 3 つを順に検査する。1 つでも満たさなければ
`Failed` へ落とす。

| # | 検査 | 不合格の意味 |
|---|---|---|
| 1 | `status == Captured` | 取得が安定しなかった（問題 A） |
| 2 | レートが確定した（§6.2.3 の段 1〜3） | 0 Hz / 非有限を後続へ渡せない |
| 3 | 正規化後の署名が `isConsistentSessionKey()` を満たす | rate ⇔ srBank、bitDepth ⇔ bdIdx が食い違う |

**検査 3 を「初期化の前提条件」に置く理由**: 第 5 版は内部不整合を照合時だけに
判定していた。そのため不整合な署名で学習セッションを開始し、その署名を
`Active` として公開し得た。第 6 版は不整合な署名を `Active` にしない。

**第 5 版との違い（履歴）**: 第 5 版は範囲外 bank について「学習は開始できるが
rollback は拒否する」という組み合わせを許していた（§6.2.2 の旧記述）。
第 6 版はこの組み合わせを**廃止**し、範囲外 bank も検査 3 で `Failed` にする。
学習自体を開始しないため、「学習はするが rollback は拒否する」状態は
第 6 版には存在しない。第 5 版の判断は §11-7 と §17.4 に履歴として残す。

#### 4.7.3 学習ワーカーの初期化と比較ループ（第 6 版で改訂）

`workerThreadMain` は初回初期化（`:805`）と再初期化（`:967`）の 2 か所で
初期化する。第 6 版は両方を同じ規則で扱う。

**ワーカーのローカル状態**（クラスメンバーを増やさない）:

| 変数 | 型 | 意味 |
|---|---|---|
| `activeSession` | `std::optional<SessionSignature>` | 有効なセッションがあるときだけ値を持つ。`Failed` 後は `nullopt` |
| `retryState` | `convo::SessionInitRetryState` | 失敗した署名・理由・外部条件・バックオフ（§4.7.4） |
| `multiStartPending` | `bool` | 初回成功時に 1 回だけ Multi-start を実行するためのフラグ |
| `drainState` | `convo::DrainSessionState` | HardReset 後の drain 用 wildcard を周をまたいで保持する（§4.7.3.2） |
| `initialResume` | `bool` | 初回起動時に `pendingResume` から読んだ値。初回試行と Multi-start の可否にだけ使う。**失敗系列の resume は `retryState` が持つ**（§4.7.3.1） |

**正規化の境界（重要）**: `activeSession` に入る署名は**常に正規化済み**である
（`resetLearningSession()` の成功後に `currentActiveSignature()` で読む）。
一方 `captured.signature` は**正規化前**の実測値である。したがって両者を
直接比較してはならない。比較は次の 3 段で行う（§4.7.3.1）。

1. 両辺を `toKey()`（§5.3.1）で `convo::RollbackSessionKey` にする。
2. 候補側は `evaluateSessionInitRetry()` が内部で 1 回だけ正規化し、
   戻り値 `normalizedCandidate` として返す。**ワーカーは
   `normalizeForComparison()` を直接呼ばない**（是正 A。二重正規化の禁止）。
3. `convo::sameSessionForCompare()` で 3 要素を比べる。同じ
   `normalizedCandidate` を HardReset 判定（§4.7.3.2）にも渡す。

`SessionSignature` を `normalizeForComparison()` へ直接渡さない。同関数の引数は
`convo::RollbackSessionKey` で、戻り値も `convo::RollbackSessionKey` である。

**共通の初期化関数**:

```cpp
// true = Active になった / false = Failed
bool initializeSession(const SignatureCaptureResult& captured, bool resume)
{
    resetLearningSession(captured, resume);
    return isCurrentSessionActive();
}
```

`resetLearningSession()` の戻り値は `void` のままなので、成功判定は直後の
`isCurrentSessionActive()` で行う。初期化の成否を `sampleRateHz != 0` で
判定しない（問題 A-8）。

**`initializeSession()` に渡す `captured` は、候補の `RollbackSessionKey` では
なく `SignatureCaptureResult` である**。`resetLearningSession()` が
`status` を検査して `Unstable` を拒否するため、変換した key だけを渡すと
問題 A の防御が消える。`toKey()` は比較にだけ使い、初期化には元の
`captured` を渡す。この 2 つを混同しない。

**初回経路（`:805`）**:

```cpp
// 初回起動時の resume 値。初回試行と Multi-start の可否に使う（§4.7.3.1）。
const bool initialResume =
    convo::exchangeAtomic(pendingResume, false, std::memory_order_acquire);

bool multiStartPending = !initialResume
    && convo::consumeAtomic(settings.cmaesRestarts, std::memory_order_acquire) > 1;
const SignatureCaptureResult first = captureSessionSignature();
convo::SessionInitRetryState retryState;
convo::DrainSessionState drainState {};   // HardReset 後の wildcard（§4.7.3.2）

if (initializeSession(first, initialResume))
{
    SessionSignature active;
    currentActiveSignature(active);
    activeSession = active;                  // 正規化済み署名を保持
}
else
{
    // 初回失敗。activeSession には何も入れない（nullopt のまま）。
    retryState = makeInitialRetryState(
        makeSessionInitRetryInput(engine, first, steadyClockMs(),
                                  initialResume),
        lastInitFailureReason());
}
```

初回失敗時は **Multi-start へ進まない**。`multiStartPending` は true のまま
保持し、最初に初期化が成功した時点で 1 回だけ実行する。失敗した署名を
`activeSession` に入れない（`nullopt` のまま）。

**メインループ**:

```cpp
for (;;)
{
    if (convo::consumeAtomic(stopRequested, std::memory_order_acquire)
        || stopToken.stop_requested())
        break;

    // Multi-start の可否と pending 更新は純粋関数で決める（§4.7.5）。
    const convo::MultiStartDecision ms =
        convo::decideMultiStartRun(multiStartPending, activeSession.has_value());
    if (ms.shouldRun)
        runMultiStart(*activeSession, stopToken);   // 初回成功後に 1 回だけ
    multiStartPending = ms.nextPending;

    const SignatureCaptureResult captured = captureSessionSignature();

    // この周の「比較・再試行判定・HardReset 判定」で共有する唯一の candidate。
    // 正規化は evaluateSessionInitRetry() の内部で 1 回だけ行い、戻り値に載る
    // （是正 A）。Unstable では candidate を作らない（retryEval は既定値のまま）。
    convo::SessionInitRetryEvaluation retryEval {};
    convo::SessionInitRetryInput retryInput {};
    bool sameAsActive = false;

    if (captured.status == SignatureCaptureStatus::Captured)
    {
        // resume は「この試行が何を意味するか」で決める（§4.7.3.1）。
        const bool retryResume = convo::nextAttemptResume(
            activeSession.has_value(), retryState, initialResume);

        retryInput = makeSessionInitRetryInput(engine, captured,
                                              steadyClockMs(), retryResume);
        retryEval = convo::evaluateSessionInitRetry(retryState, retryInput);

        // 比較も HardReset 判定も、同じ正規化済み candidate を使う。
        // ここで normalizeForComparison() を呼ばない（二重正規化の禁止）。
        sameAsActive = activeSession.has_value()
            && convo::sameSessionForCompare(toKey(*activeSession),
                                            retryEval.normalizedCandidate);

        if (!sameAsActive)
        {
            // 経路 D: セッション変更、または有効なセッションが無い。
            if (retryEval.decision == convo::SessionInitRetryDecision::Wait)
            {
                if (!waitForRetryOrStop(retryState.nextAttemptMs, stopToken))
                    break;
                continue;
            }

            if (initializeSession(captured, retryResume))
            {
                SessionSignature active;
                currentActiveSignature(active);
                activeSession = active;
                drainState = {};   // 論理セッションが変わった（wildcard を引き継がない）
                convo::clearSessionInitRetry(retryState);
                continue;   // 次の周で Multi-start（必要なら）と学習へ
            }

            activeSession.reset();   // Failed。旧セッションも有効ではない
            drainState = {};         // 学習対象が消えた
            retryState = advanceRetryAfterFailure(
                retryState, retryInput, retryEval.normalizedCandidate,
                lastInitFailureReason());
            continue;
        }
    }

    // ここへ到達するのは経路 A（Captured + 同一）または経路 B（Unstable +
    // activeSession あり）。経路 C は次のガードで待機し、経路 E / F は
    // 上の初期化経路で continue する。
    if (!activeSession.has_value())
    {
        // 経路 C: まだ初期化できていない。取得の回復を待つだけ（初期化しない）。
        if (!waitForRetryOrStop(
                steadyClockMs() + convo::kSessionInitRetryPollIntervalMs,
                stopToken))
            break;
        continue;
    }

    // HardReset 後の drain wildcard（§4.7.3.2）。状態は周をまたいで保持する。
    // Captured のときだけ、上で 1 回だけ正規化した candidate を渡す。
    // Unstable では candidate を参照しない（取得結果を正規化しない）。
    const convo::DrainSessionDecision drainDecision =
        convo::advanceDrainSession(drainState, toKey(*activeSession),
                                   captured.status == SignatureCaptureStatus::Captured,
                                   retryEval.normalizedCandidate);
    drainState = drainDecision.nextState;

    SessionSignature drainSession = *activeSession;
    drainSession.sessionId = drainDecision.drainSessionId;

    // 学習本体（drainCaptureQueue(drainSession) / buildTrainingSegments / 評価）。
    ...
}
```
**補助関数**（`NoiseShaperLearner` の private。型はすべて `convo::` 修飾）：

| 関数 | 戻り値 | 役割 |
|---|---|---|
| `makeSessionInitRetryInput(AudioEngine&, captured, nowMs, resume)` | `convo::SessionInitRetryInput` | `captured` から `candidate`（`toKey()` のみ。**正規化しない**）・`captureIsStable`・`resume`・`engineRateHz(engine)` を埋める |
| `makeInitialRetryState(input, reason)` | `convo::SessionInitRetryState` | 初回失敗の状態を作る（`armed = true`、`resume = input.resume`、`backoffMs = 250`、`nextAttemptMs = now + 250`、`reason = reason`） |
| `advanceRetryAfterFailure(state, input, normalizedCandidate, reason)` | `convo::SessionInitRetryState`（値） | `state.reason = reason;` と `state.resume = input.resume;` を設定してから `convo::recordSessionInitFailure(state, input, normalizedCandidate)` を呼び、値を返す |
| `engineRateHz(const AudioEngine&)` | `int`（失敗時は `convo::kRateCaptureFailed`） | `engine.getSampleRate()` を共通の `checkedRateHz()` で整数化する。NaN / ±無限 / 0 以下 / `int` 範囲外は「取得失敗」の番兵を返す（§6.2.4） |
| `steadyClockMs()` | `std::uint64_t` | `std::chrono::steady_clock` の単調時刻を ms で返す。`nextAttemptMs` と比較する |

**`makeDrainSession()` / `advanceDrainSession()` は上の表に含めない**。これらは
`SessionInitRetryPolicy.h` に置く `convo` 名前空間の純粋関数であり、Learner の
private 補助関数ではない。ワーカーは学習本体の直前に `advanceDrainSession()` を
毎周呼び、`Captured` のときだけ `retryEval.normalizedCandidate` を渡す。
`activeSession` は書き換えない（§4.7.3.2、§9.14、RB-42）。

**`engineRateHz()` の配置（第 6 次改訂で確定）**: `AudioEngine&` を引数に取る
**`NoiseShaperLearner.cpp` のファイルローカル関数**とする。クラスのメンバーに
しない（`sizeof` もレイアウトも変えない）。引数なしで `engine` メンバーに触る
記述は誤りであり、この形に統一する。`AudioEngine` の include は
`NoiseShaperLearner.cpp` が既に持つ。

```cpp
namespace {
// captureSessionSignature() と engineRateHz() が共有する唯一の変換規則。
// 変換不能は「実測値 0」ではなく「取得失敗」として返す（§6.2.4）。
[[nodiscard]] int checkedRateHz(double hz) noexcept
{
    if (!std::isfinite(hz)) return convo::kRateCaptureFailed;
    if (hz <= 0.0)          return convo::kRateCaptureFailed;
    // llround の定義域へ入る前に、int で表せない大きさを弾く（2^31 = 2147483648）。
    if (hz >= 2147483648.0) return convo::kRateCaptureFailed;
    const long long rounded = std::llround(hz);   // 丸め後も範囲を再確認する
    if (rounded <= 0 || rounded > std::numeric_limits<int>::max())
        return convo::kRateCaptureFailed;
    return static_cast<int>(rounded);
}

[[nodiscard]] int engineRateHz(const AudioEngine& engine) noexcept
{
    return checkedRateHz(engine.getSampleRate());
}
} // namespace
```

`std::llround` を使うのは `hz` が `int` の上限直下でも `int` へ変換する前に
`long long` で受けるためである。`static_cast<int>(hz + 0.5)` は範囲外で
未定義動作になるので使わない。

**第 6 次改訂の設計判断**: `engineRateHz()` の失敗は `Unstable` ではなく
「外部レートを確定できない」として扱う。`SessionInitRetryInput.engineRateHz` には
`kRateCaptureFailed`（`std::numeric_limits<int>::min()`）を入れ、
`normalizeForComparison()` はこの値を「段 3 不成立」として扱う（§6.2.3）。
`0` を正常なサンプルレートとして渡さない。

**失敗理由と resume の更新責務（第 4 次改訂で明示・第 5 次改訂で拡張）**:
`state.reason` と `state.resume` を更新するのは `makeInitialRetryState()`（初回）
と `advanceRetryAfterFailure()`（2 回目以降）である。
`convo::recordSessionInitFailure()` は**どちらも変更しない**
（`armed` / `failedKey` / `failedEngineRateHz` / `backoffMs` / `nextAttemptMs`
だけを更新する）。この分担により、純粋関数は「いつ・どれだけ待つか」だけを
扱い、失敗の種類と resume は Learner 側が渡す。

**`state.resume` を毎回の失敗で書き換える理由**: resume は「その試行が
新規開始だったか再開だったか」を表す。初回失敗の値を持ち続けると、
「A で成功 → B へ変更して resume=true で再初期化 → B 失敗」のあと、
次回の再試行が初回の resume=false に戻ってしまう。失敗のたびに
`input.resume`（その試行で実際に使った値）を記録することで、同じ失敗系列の
中では直前の試行と同じ意味を保つ（§4.7.3.1 の表）。

`recordSessionInitFailure()`（`convo` 名前空間の純粋関数）が参照を取って
`void` を返す点は変えない。Learner 側の `advanceRetryAfterFailure()` は
「理由を設定してから純粋関数へ渡す」薄いラッパーである。

**規則**:

| 取得結果 | `activeSession` | 動作 | 理由 |
|---|---|---|---|
| `Unstable` | なし | 初期化しない。`kSessionInitRetryPollIntervalMs` 待つ | 失敗を初期化の入力にしない（問題 A） |
| `Unstable` | あり | セッション変更の判定も再試行ゲート評価もせず、`waitForRetryOrStop()` も呼ばない。現状のセッションで学習を続ける | 取得できない間も学習を止めない（第 5 版から維持）。待機を挟むと学習周期が落ちる |
| `Captured` + 同一 | あり | 学習本体 | 既存の挙動を維持 |
| `Captured` + 変更 | あり / なし | 再試行ゲートを評価し、許されたら初期化 | 同一条件の空転を防ぐ（§4.7.4） |
| 初期化成功 | ― | `activeSession` を設定し、ゲートをクリア | 成功時だけ有効な署名を持つ |
| 初期化失敗 | ― | `activeSession.reset()`。ゲートに理由と resume を記録 | `Failed` の間は学習しない |

**`activeSession.reset()` を失敗時に必ず行う理由**: `resetLearningSession()` は
`segmentBuffer->clear()` とカウンタ初期化を行った後に `Failed` になる。
旧セッション A の State はもう Learner に残っていない。`activeSession` に A を
残して学習を続けると、`Failed` の Learner へ A のセッションのブロックを流す
ことになる。`Failed` は「学習しない」を意味するため、旧セッションも無効化する。

**`activeSession.reset()` は `retryState` を消さない**。resume を失敗系列で
維持するため、`activeSession`（署名の保持）と `retryState`（失敗の記録）は
別の寿命を持つ。`activeSession` を消しても `retryState.resume` は残る
（§4.7.3.1 の段 5）。`clearSessionInitRetry()` を呼ぶのは初期化成功時だけである。

**`Unstable` で学習を止めない理由**: `activeSession` があるときの `Unstable` は
「まだ取得できていないだけ」であり、現在のセッションは壊れていない。ここで
学習を止めると、設定変更が落ち着くまでの数周期分の学習機会を失う。第 5 版の
「`Unstable` が続く間は現状維持」という判断をそのまま残す。`activeSession` が
無いときの `Unstable` は初期化できない状態なので、待機して再取得する。

**`drainCaptureQueue()` / `buildTrainingSegments()` / `evaluatePopulation()` の
前提（第 6 次改訂で修正）**: これらは **`activeSession.has_value()` のときだけ**
呼ぶ。`sameAsActive` は入口条件ではない。理由は、`Unstable` かつ
`activeSession` がある場合も学習を続ける方針（上の表）だからである。
`sameAsActive` を学習本体の唯一の入口にすると、`Unstable` + `activeSession` の
経路で学習が止まる（RB-32 B-4 の旧記述と D-4 / D-5 の矛盾）。

学習本体へ到達する経路は次の 2 つだけである。

| 経路 | 条件 | 学習本体 |
|---|---|---|
| A | `Captured` かつ `sameAsActive == true` | 到達する |
| B | `Unstable` かつ `activeSession.has_value()` | 到達する |

次の経路では到達しない。

| 経路 | 条件 |
|---|---|
| C | `Unstable` かつ `activeSession` なし（初期化前） |
| D | `Captured` かつ `!sameAsActive`（セッション変更、初期化へ進む） |
| E | 初期化失敗後の `Failed`（`activeSession` は `nullopt`） |
| F | `activeSession` が存在しない任意の状態 |

構造検査は RB-32 の B-4（経路 A/B）と D-1〜D-9（経路 C〜F と HardReset）で
固定する。
`sameAsActive` の分岐の**外側**に学習本体を置き、その手前で
「`activeSession` がない → 待機して `continue`」にする形を標準とする。
待機するのは経路 C だけであり、経路 E / F は初期化経路で `continue` する。

**標準形のコードは §4.7.3 のメインループ 1 か所に集約した（第 7 次改訂）。**
重複するコードをここへ再掲しない。この節の経路 A〜F と §4.7.4 の規則は、
§4.7.3 のコードを読むときの検査観点として使う。

- `sameAsActive` は初期化の判断にだけ使い、学習本体の入口は
  `activeSession` の有無で決める。
- 学習本体の直前に `advanceDrainSession()` を通し、`sessionId` だけが変わった
  場合のワイルドカードを drain 用ローカルへ適用する。状態は周をまたいで保持し、
  `Unstable` でも失わない（§4.7.3.2、RB-40 / RB-42）。
- 経路 C（`Unstable` + `activeSession` なし）は
  `kSessionInitRetryPollIntervalMs` 待って再取得する。経路 E / F は
  初期化経路で `continue` するため、このガードへは到達しない。

**初期失敗後の待機状態**:

| 項目 | 状態 |
|---|---|
| `lifecycle` | `Failed` |
| `signature` | 全 0 |
| `lastFailure` | 失敗理由（`SessionInitFailureReason`） |
| `progress.status` | `Status::Error` を維持（`WaitingForAudio` に戻さない） |
| `activeSession` | `nullopt` |
| 学習処理 | 呼ばない |
| 再試行 | §4.7.4 のゲートに従う |
| 停止 | 待機中でも `stopRequested` / `stopToken` で中断 |

`progress.status` を `WaitingForAudio` に戻さないのは、UI とログに
「学習が始まっていない」ことを残すためである。再試行が成功した時点で
`resetLearningSession()` が `WaitingForAudio` を設定する。

**`progress.status` と `errorMessage` の更新頻度**: 失敗のたびに更新するが、
再試行の間隔はバックオフで空く（最小 250 ms、定常 5 s）。毎周期の更新には
ならない。`errorMessage` に失敗回数は入れない（同じ文言を維持し、UI の
ちらつきを避ける）。失敗回数が必要なら `generation` と `lastFailure` から
導出できる。

**`resume` の扱い（再試行時・第 5 次改訂で全面改訂）**: resume は
「その初期化が何を意味するか」で決める。**「再試行だから `true`」とはしない。**

| 状況 | `resume` | 根拠 |
|---|---|---|
| 初回起動（`pendingResume` が false） | false | 進捗を 0 から始める |
| 初回起動（`pendingResume` が true） | true | 保存済み State を復元する |
| 初回失敗後の再試行（`activeSession` なし） | 直前に失敗した試行と同じ値 | 同じ失敗系列の継続。直前の試行が持っていた意味を保つ |
| セッション変更後の再初期化（`activeSession` あり） | true | 学習の継続であり、復元を試みる |

第 4 次改訂は再試行を一律 `resume=true` としていた。これは
「A で成功 → B へ変更（`resume=true`）→ B 失敗 → 再試行」では正しいが、
「初回起動が新規（`resume=false`）→ 初回失敗 → 再試行」で新規開始が
「再開」に化ける。したがって再試行の値は、初回の値ではなく
**直前に失敗した試行の値**を使う（§4.7.3.1）。Multi-start は
`multiStartPending` が true のままなら初回成功後に 1 回だけ実行する。

**旧記述との関係（履歴）**: 第 6 版初稿の「再試行は初期化のやり直しなので
`resume=true` を使う」は撤回した。現行仕様ではない。第 4 次改訂の
`activeSession ? true : retryState.resume` も、`retryState.resume` の意味が
「初回起動値」だったため、この 8 段シーケンスを満たさない。§17.7 に履歴を残す。

**Multi-start を初回成功後に移した理由**: 初回失敗時に Multi-start へ進むと、
`drainCaptureQueue()` / `buildTrainingSegments()` / `evaluatePopulation()` が
`Failed` の Learner に対して走る。ガードを Multi-start の入口だけに置くと、
将来 Multi-start の中に別の学習入口が増えたときに漏れる。`activeSession` を
唯一の入口条件にすることで、学習処理全体を 1 か所で守る。

#### 4.7.3.1 比較用の正規化と resume の保持（第 4 次改訂で追加・第 5 次改訂で再設計・第 6 次改訂で責務を固定・第 8 次改訂で共有値を返す形へ）

**指摘 1（正規化前後の比較）**: 初稿は `activeSession`（正規化済み）と
`captured.signature`（正規化前）を直接比較し、しかも `bitDepth` を比較対象から
落としていた。この 2 つは別々の欠陥である。

| 欠陥 | 症状 |
|---|---|
| 正規化前後を比較 | 0 Hz を bank 代表値で埋めて初期化に成功した直後、次の周で `captured.signature` は再び 0 Hz。`sameAsActive` が偽になり、同じセッションで再初期化を繰り返す |
| `bitDepth` を比較しない | `bitDepth` だけを変更してもセッション変更として検出されず、学習が古い係数のまま続く |

修正は 2 つ。

1. **比較用の正規化**: `captured.signature` を、`resetLearningSession()` が
   使うのと同じ規則（§6.2）で正規化してから比較する。正規化関数は
   `normalizeSessionSignature()` と同じ実装を共有し、`engine.getSampleRate()`
   を引数に取る点だけ差し替える。**新しい正規化規則を作らない。**
2. **比較する 3 要素**: `sampleRateHz` / `bitDepth` / `adaptiveCoeffBankIndex`。
   `sessionId` は比較しない（DSP 差し替えで 0 になり得る。§4.7.4 と同じ）。
3. **共有（第 8 次改訂・是正 A）**: 正規化済み candidate を
   `evaluateSessionInitRetry()` の戻り値に載せ、`sameAsActive` の比較と
   HardReset 判定（`advanceDrainSession()`）が**同じ値**を使う。
   ワーカーは `normalizeForComparison()` を呼ばない。

```cpp
// SessionInitRetryPolicy.h（純粋。§4.7.4 と同じヘッダ）
namespace convo
{
// 変換不能を表す番兵。0 を「有効なレート」と誤解させない。
inline constexpr int kRateCaptureFailed = std::numeric_limits<int>::min();

// 比較用の正規化。規則は NoiseShaperLearner::normalizeSessionSignature() と同一で、
// 代表値テーブルと bitDepth の補完だけを行う（bank は変更しない）。
// engineRateHz が kRateCaptureFailed のときは段 3 を不成立として扱う。
// 冪等: 正規化済みのキーへ再適用しても値は変わらない（RB-33 #19）。
[[nodiscard]] RollbackSessionKey normalizeForComparison(
    const RollbackSessionKey& raw, int engineRateHz) noexcept;

// 正規化済みキー同士の比較。正規化は再適用しない。
[[nodiscard]] constexpr bool isSameRetryCandidate(
    const RollbackSessionKey& failedKey, const RollbackSessionKey& candidate) noexcept;

// 3 要素の比較。sessionId は見ない（activeSession との同一性判定用）。
[[nodiscard]] constexpr bool sameSessionForCompare(
    const RollbackSessionKey& a, const RollbackSessionKey& b) noexcept
{
    return a.sampleRateHz == b.sampleRateHz
        && a.bitDepth == b.bitDepth
        && a.adaptiveCoeffBankIndex == b.adaptiveCoeffBankIndex;
}
}
```

`normalizeForComparison()` は `normalizeSessionSignature()` の判定順
（署名値 → 有効 bank の代表値 → 実デバイスレート）をそのまま使う。
`engineRateHz` を渡すのは、純粋関数から `AudioEngine` を呼ばないためである。
`normalizeForComparison()` は「レートの確定」と「bitDepth の補完」だけを行う。
署名の値域・内部整合性の判定は行わない。`captured.status` の検査もしない
（呼び出し側が `Captured` のときだけ呼ぶ）。戻り値は
`convo::RollbackSessionKey` で、`sampleRateHz == 0` は「レートを確定できなかった」
ことを表す（§6.2 と同じ表現）。

**引数と戻り値の型（宣言とコード例の一致）**:

| 項目 | 型 | 備考 |
|---|---|---|
| 第 1 引数 `raw` | `const convo::RollbackSessionKey&` | `SessionSignature` を直接渡さない。呼び出し側で `toKey()` を通す |
| 第 2 引数 `engineRateHz` | `int` | `engineRateHz(engine)`（ファイルローカル関数）の戻り値。`kRateCaptureFailed` は段 3 不成立 |
| 戻り値 | `convo::RollbackSessionKey` | `sameSessionForCompare()` の引数型と一致する |

`toKey()` は `NoiseShaperLearner` の private static（§5.3.1）であり、
`SessionSignature` → `RollbackSessionKey` の変換だけを行う。
`convo::RollbackSessionKey` から `convo` 名前空間の関数を呼ぶ形に統一し、
`SessionSignature` が `convo` 名前空間へ漏れないようにする。

**正規化の責務（第 6 次改訂で確定・第 8 次改訂で共有値を追加）**: **比較に
使う正規化は `evaluateSessionInitRetry()` の内部で 1 回だけ**行い、その値を
戻り値 `SessionInitRetryEvaluation.normalizedCandidate` として返す。
`failedKey` の記録は `makeInitialRetryState()`（初回）と
`recordSessionInitFailure()`（再試行。評価結果の値を受け取る）が行う。
呼び出し側もテスト側も正規化済みの入力を作ることを必須条件にしない。
`SessionInitRetryInput.candidate` は **正規化前の実測キー**であり、
`captured.signature` を `toKey()` しただけの値を入れる。名前で誤解しないよう、
次の表を正とする。

| 値 | 型 | 正規化 | 生成元 |
|---|---|---|---|
| `captured.signature` | `SessionSignature` | **しない**（実測値） | `captureSessionSignature()` |
| `SessionInitRetryInput.candidate` | `convo::RollbackSessionKey` | **前**（実測のまま） | `makeSessionInitRetryInput()` は `toKey()` だけを行う |
| `SessionInitRetryInput.engineRateHz` | `int` | ― | `engineRateHz(engine)` の戻り値 |
| `SessionInitRetryEvaluation.normalizedCandidate` | `convo::RollbackSessionKey` | **済み** | `evaluateSessionInitRetry()` が 1 回だけ適用した値。`sameAsActive`・HardReset 判定・失敗記録で共有する |
| `SessionInitRetryState.failedKey` | `convo::RollbackSessionKey` | **済み** | 初回は `makeInitialRetryState()` が、再試行は `recordSessionInitFailure()` が評価結果の値を格納 |
| `activeSession` | `SessionSignature` | **済み**（`commitSessionInitialized()` が正規化値を保持） | `resetLearningSession()` 成功後 |

**正規化の優先順位（単一）**: `toKey()`（`SessionSignature` → `RollbackSessionKey`）
→ `normalizeForComparison(key, engineRateHz)`（レートと bitDepth の確定）
→ `isSameRetryCandidate()`（正規化済み同士の 3 要素比較）。比較のための
正規化は `evaluateSessionInitRetry()` の中の 1 回だけで、その結果を
`normalizedCandidate` として返す。`failedKey` の記録は
`makeInitialRetryState()`（初回）と `recordSessionInitFailure()`（評価結果を
受け取る）が行う。

```cpp
// SessionInitRetryPolicy.cpp（純粋）
SessionInitRetryEvaluation evaluateSessionInitRetry(
    const SessionInitRetryState& state, const SessionInitRetryInput& input) noexcept
{
    SessionInitRetryEvaluation result;
    // 正規化はここで 1 回だけ。入力は実測値のままでよい。
    // 戻り値に載せ、呼び出し側の sameAsActive 比較・HardReset 判定・
    // 失敗記録が同じ値を使う（是正 A）。
    result.normalizedCandidate =
        normalizeForComparison(input.candidate, input.engineRateHz);

    if (!state.armed)
    {
        result.decision = SessionInitRetryDecision::Attempt;   // 条件 1
        return result;
    }

    const RollbackSessionKey& candidate = result.normalizedCandidate;

    // UnstableCapture からの回復（条件 2）: 取得が安定し（captureIsStable）、
    // かつ正規化後の候補レートが有効（> 0 かつ != kRateCaptureFailed）のときだけ。
    if (state.reason == SessionInitFailureReason::UnstableCapture && input.captureIsStable
        && candidate.sampleRateHz > 0
        && candidate.sampleRateHz != kRateCaptureFailed)
    {
        result.decision = SessionInitRetryDecision::Attempt;
        return result;
    }

    // 署名の変化（条件 3）。failedKey は記録時に正規化済み。
    if (!isSameRetryCandidate(state.failedKey, candidate))
    {
        result.decision = SessionInitRetryDecision::Attempt;
        return result;
    }

    // 外部レートの回復（条件 4）。
    if (state.reason == SessionInitFailureReason::NoValidSampleRate
        && input.engineRateHz != kRateCaptureFailed
        && input.engineRateHz > 0
        && input.engineRateHz != state.failedEngineRateHz)
    {
        result.decision = SessionInitRetryDecision::Attempt;
        return result;
    }

    if (input.nowMs >= state.nextAttemptMs)            // 条件 5
        result.decision = SessionInitRetryDecision::Attempt;
    else
        result.decision = SessionInitRetryDecision::Wait;

    return result;
}
```

**正規化を `if (!state.armed)` より前に置く理由（第 8 次改訂）**: ワーカーは
`Captured` の周で、ゲートが未武装でも `sameAsActive` の比較と HardReset 判定に
正規化済み candidate を必要とする。早期 return の後で正規化すると、経路 A では
戻り値に candidate が無く、ワーカーが別途正規化するしかない（v6r7 の二重正規化）。
したがって正規化は関数の入口で 1 回だけ行い、全経路で
`result.normalizedCandidate` を返す。

**戻り値の型（第 8 次改訂）**: `SessionInitRetryEvaluation`（§4.7.4）。
`decision` と `normalizedCandidate` を 1 つの値で返す。判定だけを見るテストは
`.decision` を比較する（RB-33）。`SessionInitRetryEvaluation` を返す形にしても、
判定の条件と順序は変えない。

`recordSessionInitFailure()` は、`evaluateSessionInitRetry()` が返した
`normalizedCandidate` をそのまま `failedKey` に記録する。**再正規化しない。**
これにより、1 周の candidate の正規化は 1 回だけになり、比較・HardReset 判定・
失敗記録が同じ値を使う。`makeInitialRetryState()` はループ外（初回失敗）で
評価結果を持たないため、そこだけ `normalizeForComparison()` を 1 回呼ぶ。

**冪等性**: `normalizeForComparison()` は、正規化済みのキーへ再度適用しても
値が変わらない（`sampleRateHz > 0` かつ `bitDepth > 0` なら段 1 がそのまま返る）。
この性質を RB-33 #19 で固定する。呼び出し側が誤って 2 回適用しても
比較結果は変わらないが、**正規化を実行してよいのは次の 2 か所だけ**である。

1. `evaluateSessionInitRetry()`（その周の candidate。1 回だけ。戻り値に載せる）
2. `makeInitialRetryState()`（初回失敗時の `failedKey` の記録。1 回だけ）

`recordSessionInitFailure()`、`advanceRetryAfterFailure()`、
`advanceDrainSession()`、`makeDrainSession()`、`workerThreadMain` は
`normalizeForComparison()` を呼ばない。`makeSessionInitRetryInput()` は
`toKey()` だけを行い、正規化しない。

`engineRateHz` が `kRateCaptureFailed` のとき、`normalizeForComparison()` は
段 3 を不成立として扱い、段 1・段 2 で決まらなければ `sampleRateHz == 0` を返す。
`kRateCaptureFailed` を rate として比較に使わない（§6.2.4）。

**0 Hz の再初期化が止まる理由**: 初期化に成功した `activeSession` は
`sampleRateHz` が代表値（例 44100）で `bitDepth` が補完済みである。次の周の
`captured.signature` は 0 Hz でも、`normalizeForComparison()` が同じ代表値を
返すため 3 要素が一致する。したがって `sameAsActive == true` になり、
再初期化しない。

**`activeSession` との同一性比較（ワーカーの `sameAsActive`）**: ワーカーは
`retryEval.normalizedCandidate` をそのまま使う。`activeSession` は既に
正規化済みで、候補側は `evaluateSessionInitRetry()` が正規化した値だからである。
**ワーカー自身は `normalizeForComparison()` を呼ばない。** 同じ
`normalizedCandidate` を `advanceDrainSession()`（§4.7.3.2）にも渡す。
`retryInput.candidate` は実測値のまま渡す（上の表）。

**bitDepth 単独変更の検出**: `bitDepth` を比較に含めるため、`bitDepth` だけが
変わった場合は `sameAsActive == false` になり、再試行ゲートを経て再初期化する。
`bitDepth` の変更は `adaptiveCoeffBankIndex` の bdIdx とも連動するが、
比較は 3 要素の独立比較なので、どちらか一方だけが変わっても検出できる。

**指摘 2（resume の意味論・第 5 次改訂で再設計）**: 初稿は
`retryResume = activeSession.has_value() || retryState.armed` としていた。
初回失敗後は `armed == true` なので、**初回起動が `resume=false` でも再試行が
`resume=true` になる**。現行 `resetLearningSession()` は `resume` で
進捗カウンタの初期化と Engine 側 State の復元を切り替えるため、これは
「新規開始のつもりが再開になる」挙動の変化である。

第 4 次改訂は「初回の `pendingResume` を保持し、再試行でもその値を使う」で
直したが、**この修正では別の系列が壊れる**。必須シーケンスは次の 8 段である。

| # | 出来事 | `activeSession` | その試行の `resume` | 失敗後の `retryState.resume` |
|---|---|---|---|---|
| 1 | 初回起動。`pendingResume = false` | なし | false | ―（まだ失敗していない） |
| 2 | A の初期化に成功 | A | false | 未武装（`armed = false`） |
| 3 | 設定変更で B を検出 | A | true（セッション変更） | 未武装のまま |
| 4 | B の再初期化に失敗 | A → `nullopt` | true | **true** |
| 5 | `activeSession.reset()`。次周の再試行 | なし | true | true（維持） |
| 6 | 再試行に失敗（同一条件） | なし | true | true（維持） |
| 7 | 条件が回復し再試行に成功 | C | true | クリア（`armed = false`。`resume` は保持） |
| 8 | 以後のセッション変更 | C | true | ― |

段 5 が問題である。第 4 次改訂の規則（「初回の値を維持」）では、段 5 の
再試行が**初回起動の false** に戻る。すると `resetLearningSession()` が
進捗カウンタを 0 に戻し、B まで積んだ学習が「新規開始」として捨てられる。
かといって「常に true」にすると段 1〜2 の新規起動が再開に化ける（初稿の欠陥）。

したがって resume を 2 つに分ける。

| 値 | 意味 | 保持する場所 |
|---|---|---|
| `initialResume` | 初回起動時に `pendingResume` から読んだ値 | ワーカーのローカル `const bool` |
| `retryState.resume` | **直前に失敗した試行で実際に使った値** | `SessionInitRetryState` |

```cpp
struct SessionInitRetryState
{
    bool armed = false;
    bool resume = false;      // ★ 直前に失敗した試行で使った resume（§4.7.3.1）
    RollbackSessionKey failedKey{};   // 正規化済み（evaluateSessionInitRetry が記録）
    SessionInitFailureReason reason = SessionInitFailureReason::None;
    int failedEngineRateHz = 0;
    std::uint64_t backoffMs = 0;
    std::uint64_t nextAttemptMs = 0;
};
```

選択規則は純粋関数にする。`activeSession` の有無だけで分け、`armed` の
有無で「初回か再試行か」を区別する。

```cpp
// SessionInitRetryPolicy.h（純粋・ヘッダオンリー）
[[nodiscard]] constexpr bool nextAttemptResume(
    bool hasActiveSession, const SessionInitRetryState& state,
    bool initialResume) noexcept
{
    if (hasActiveSession)
        return true;                 // セッション変更: 復元を試みる（従来どおり）
    if (state.armed)
        return state.resume;         // 失敗系列の再試行: 直前の試行と同じ値
    return initialResume;            // 初回試行
}
```

| 状況 | `hasActiveSession` | `armed` | 返す値 |
|---|---|---|---|
| 初回試行 | false | false | `initialResume` |
| 初回失敗後の再試行 | false | true | `state.resume`（直前に失敗した試行の値） |
| セッション変更（A が Active） | true | false | true |
| セッション変更の失敗後 | false | true | `state.resume`（= true） |

**`state.resume` を失敗のたびに更新する**。`advanceRetryAfterFailure()` が
`state.resume = input.resume;` を設定してから
`convo::recordSessionInitFailure(state, input, normalizedCandidate)` を呼ぶ。
`normalizedCandidate` は同じ周の `evaluateSessionInitRetry()` が返した値である
（是正 A。再正規化しない）。
`recordSessionInitFailure()` は `resume` を変更しない（§4.7.4 の責務表）。
これにより段 4→5→6 で true が維持される。

**`clearSessionInitRetry()` は `resume` を保持する**（`armed` だけを false に
する）。成功した系列の resume は次の初期化で使わないが、値を消すと
「未武装かつ resume が既定 false」の状態と区別できず、RB-34 #12 の
「保持する」という契約も満たせない。次の初期化は `nextAttemptResume()` が
`armed == false` かつ `hasActiveSession == true` なら true を返すため、
保持値が誤用されることはない。

**履歴（第 4 次改訂の記述は現行仕様ではない）**: §17.6 の表 3 行目にある
`retryResume = activeSession ? true : retryState.resume` は第 4 次改訂の
記述であり、第 5 次改訂で `nextAttemptResume()` に置き換えた。第 4 次改訂の
表「初回失敗後の再試行 = 初回と同じ値」も同じ理由で現行仕様ではない。
履歴として §17.7 に残す。

#### 4.7.3.2 HardReset 後の drain wildcard 状態（第 8 次改訂・是正 B）

**v6r7 の欠陥**: v6r7 は `drainSession` を毎周 `*activeSession` のコピーから作り、
`Captured` のときだけ `makeDrainSession()` を適用していた。HardReset を検出した
直後に `Unstable` が来ると、`drainSession.sessionId` が `activeSession` の旧 ID に
戻り、新 DSP のブロックが `droppedBySession` に計上される。`Unstable` が複数周
続くと、その間ずっと新 DSP のブロックが落ちる。これは「`Unstable` +
`activeSession` ありでは学習を続ける」方針（§4.7.3）と矛盾する。

**分離する 3 つの状態**:

| # | 状態 | 保持するもの | 禁止事項 |
|---|---|---|---|
| 1 | `activeSession` | 学習セッションの実測・確定済み識別情報（4 要素） | HardReset 検出のために `Unstable` 中も書き換えない。`sessionId` を 0 にしない |
| 2 | HardReset 検出状態 | wildcard を開始したこと、最後に観測した新 DSP の `sessionId`、HardReset の世代 | `Unstable` で失わない。3 要素が変わったら破棄する |
| 3 | drain 用 wildcard 状態 | `drainCaptureQueue()` に渡す `sessionId`（active の ID か 0） | 学習本体のローカルに閉じる。`activeSession` へ書き戻さない |

**型（`SessionInitRetryPolicy.h`・純粋）**:

```cpp
struct DrainSessionState
{
    bool wildcard = false;                    // false: active の ID を使う
    std::uint64_t lastObservedSessionId = 0;  // wildcard 中に観測した新 DSP の ID
    std::uint32_t hardResetGeneration = 0;    // 同一 activeSession 中の HardReset 回数
};

struct DrainSessionDecision
{
    std::uint64_t drainSessionId = 0;         // drainCaptureQueue に渡す sessionId
    DrainSessionState nextState {};
};

// normalizedCandidate は evaluateSessionInitRetry() が返した正規化済みの値。
// この関数は正規化しない（是正 A の共有値をそのまま使う）。
[[nodiscard]] DrainSessionDecision advanceDrainSession(
    const DrainSessionState& state,
    const RollbackSessionKey& activeKey,
    bool capturedIsStable,
    const RollbackSessionKey& normalizedCandidate) noexcept;
```

**契約**:

- `normalizedCandidate` は `evaluateSessionInitRetry()` が返した値である。
  `advanceDrainSession()` は `normalizeForComparison()` を呼ばない。
- `capturedIsStable == false` のとき `normalizedCandidate` を参照しない。
  `nextState = state`、`drainSessionId = state.wildcard ? 0 : activeKey.sessionId`。
  `Unstable` の署名を正規化・参照しない（I-2）。
- `activeKey.sessionId == 0` のときは常に `drainSessionId = 0`、
  `nextState = {}`（既に任意を受け入れる。検出する意味がない）。
- 3 要素が異なる（`sameSessionForCompare(activeKey, normalizedCandidate) == false`）
  ときは `nextState = {}`、`drainSessionId = activeKey.sessionId` を返す。
  ワーカーは同じ周で既に初期化経路へ入っているため、この分岐は状態機械の
  防御である（初期化経路も `drainState = {}` で解除する。RB-42 #6a〜#6c、RB-32 D-9）。
  二重の解除は「どちらか一方が抜けても旧ブロックを受け入れない」ための保険であり、
  同じ保証を 2 つのテストで主張するものではない。
- 3 要素が同一で `capturedIsStable == true` のとき:

| 条件 | 遷移 | `drainSessionId` |
|---|---|---|
| 候補の `sessionId == 0`（観測なし） | 状態を変えない | wildcard なら 0、そうでなければ active の ID |
| `wildcard == false` かつ候補 ID が active と同じ | 状態を変えない（通常） | active の ID |
| `wildcard == false` かつ候補 ID が active と異なる | **開始**: `wildcard = true`、`lastObserved = 候補 ID`、`hardResetGeneration += 1` | 0 |
| `wildcard == true` かつ候補 ID が `lastObserved` と同じ | 同じ新 DSP。維持 | 0 |
| `wildcard == true` かつ候補 ID が `lastObserved` と異なる | **次の HardReset**: `lastObserved = 候補 ID`、`hardResetGeneration += 1` | 0 |

**開始判定の単一性**: `advanceDrainSession()` の開始条件は
`makeDrainSession(activeKey, capturedIsStable, normalizedCandidate).sessionId == 0`
をそのまま使う。同じ条件を 2 か所に書かない。`advanceDrainSession()` が追加する
のは、状態の保持・`lastObservedSessionId` の更新・世代の加算だけである。

**開始・維持・解除の条件（明示）**:

| 操作 | 条件 | 遷移 |
|---|---|---|
| 開始 | `Captured`・3 要素同一・候補 ID が非 0・active の ID と異なる | `wildcard = true`、世代 +1、drain ID 0 |
| 維持 | `Unstable`（`Captured` でない） | 状態をそのまま。drain ID は wildcard なら 0 のまま |
| 維持 | `Captured`・3 要素同一・候補 ID が 0 または `lastObserved` と同じ | 状態をそのまま |
| 再開始（次の HardReset） | `Captured`・3 要素同一・wildcard 中に別の非 0 ID を観測 | `lastObserved` 更新、世代 +1、drain ID 0 |
| 解除 | 論理セッション（3 要素）の変更を検出し、初期化を実行する（成功・失敗の両方） | `drainState = {}`（`Wait` で初期化しなかった周では状態を保持するが、drain へは進まない） |
| 解除 | 初期化失敗で `activeSession` を失う | `drainState = {}` |
| 解除 | ワーカー終了 | ローカル状態の破棄（明示処理なし） |

**解除を「`Captured` が 1 回得られたこと」にしない理由**: `drainCaptureQueue()`
の識別は `block.sessionId == session.sessionId` であり、wildcard を解除して
`drainSession.sessionId` を `activeSession` の旧 ID に戻すと、**新 DSP の
ブロックが再び落ちる**。旧 DSP の遅延ブロックが尽きたことを `DrainStats` から
観測する手段は無く（内訳は sessionId 別でない）、1 回の `Captured` では
旧・新の到着が入れ替わる窓を排除できない。したがって wildcard は
**論理セッション（3 要素）が同じ間は維持する**。3 要素が変われば、旧ブロックを
受け入れてはならないので必ず解除する（RB-42 #6、RB-40 #4）。

**次の HardReset との区別**: `lastObservedSessionId` と `hardResetGeneration` を
持つため、2 回目の HardReset は「同じ wildcard の継続」ではなく「新しい検出」
として状態が変わる。drain ID はどちらも 0 だが、テストは世代と `lastObserved` の
変化で 2 つを区別できる（RB-42 #5）。

**`activeSession` を書き換えない理由**: `activeSession.sessionId` は rollback の
現在側署名であり、0 は無効値である（§4.2）。現行ソースのように
`activeSession.sessionId = 0` と書くと、そのセッションの rollback が
`InvalidCurrentSession` で拒否される。wildcard は drain 専用のローカル状態に
閉じ、`activeSession` は初期化時に確定した実測値のまま保持する。

**現行ソースとの関係**: 現行 `NoiseShaperLearner.cpp:977-981` は
`activeSession.sessionId` 自体を 0 にするため、`Unstable` が来ても wildcard が
残る（ただし rollback 署名は壊れる）。第 8 次改訂は「drain の受理範囲は同じ、
`activeSession` は壊さない」形へ分離したものである。`Unstable` 中の受理は
現行と同じで、論理セッションが変わったときだけ解除する。

#### 4.7.4 初期化失敗の再試行制御（第 6 版で追加）

同一条件での再初期化空転を防ぐ。判定は純粋関数にし、ワーカーは値を受け取る
だけにする。型と定数は `src/audioengine/SessionInitRetryPolicy.h`（新規・純粋）に
置く。`RollbackSessionKey` を再利用する。

```cpp
namespace convo
{
inline constexpr std::uint64_t kSessionInitRetryInitialDelayMs = 250;
inline constexpr std::uint64_t kSessionInitRetryMaxDelayMs     = 5000;
inline constexpr std::uint64_t kSessionInitRetryPollIntervalMs = 25;

struct SessionInitRetryState
{
    bool armed = false;
    bool resume = false;                  // 直前に失敗した試行で使った resume（§4.7.3.1）
    RollbackSessionKey failedKey{};       // 比較用に正規化済み（§4.7.3.1）
    SessionInitFailureReason reason = SessionInitFailureReason::None;
    int failedEngineRateHz = 0;           // 外部 fallback 入力
    std::uint64_t backoffMs = 0;
    std::uint64_t nextAttemptMs = 0;      // steady_clock の ms
};

struct SessionInitRetryInput
{
    RollbackSessionKey candidate{};       // 実測のまま（正規化は evaluateSessionInitRetry が行う）
    int engineRateHz = 0;                 // kRateCaptureFailed は「外部レート不明」
    bool captureIsStable = false;         // Captured のとき true
    bool resume = false;                  // この試行で実際に使った resume（§4.7.3.1）
    std::uint64_t nowMs = 0;
};

enum class SessionInitRetryDecision : std::uint8_t { Attempt, Wait };

// 1 回の評価結果。decision と、その判定で使った正規化済み candidate を
// 1 つの値で返す（第 8 次改訂・是正 A）。ワーカーは normalizedCandidate を
// sameAsActive の比較・HardReset 判定・失敗記録で共有する。
struct SessionInitRetryEvaluation
{
    SessionInitRetryDecision decision = SessionInitRetryDecision::Wait;
    RollbackSessionKey normalizedCandidate {};   // 正規化済み（§4.7.3.1）
};

// 再試行で使う resume の選択 nextAttemptResume() もこのヘッダに置く
// （定義は §4.7.3.1。ヘッダオンリーで、状態を変更しない）。

// candidate の正規化はこの関数の内部で 1 回だけ行う（§4.7.3.1）。
// state.reason は読むだけで、変更しない。
[[nodiscard]] SessionInitRetryEvaluation evaluateSessionInitRetry(
    const SessionInitRetryState&, const SessionInitRetryInput&) noexcept;

// armed / failedKey / failedEngineRateHz / backoffMs / nextAttemptMs を更新する。
// failedKey には、evaluateSessionInitRetry() が返した正規化済み candidate を
// そのまま記録する（再正規化しない）。
// reason と resume は変更しない（呼び出し側が設定する。§4.7.3 補助関数）。
void recordSessionInitFailure(SessionInitRetryState&,
                              const SessionInitRetryInput&,
                              const RollbackSessionKey& normalizedCandidate) noexcept;

// armed = false、backoffMs = 0、nextAttemptMs = 0 に戻す。
// resume は保持する（RB-34 #12 の契約。値の誤用は nextAttemptResume() が防ぐ）。
void clearSessionInitRetry(SessionInitRetryState&) noexcept;
}
```

**フィールドの生成元と更新責務（第 4 次改訂で明示）**:

| フィールド | 初回（`makeInitialRetryState`） | 失敗時（`advanceRetryAfterFailure`） | 純粋関数（`recordSessionInitFailure`） | 成功時（`clearSessionInitRetry`） |
|---|---|---|---|---|
| `armed` | true | 変更しない | true | false |
| `resume` | `input.resume` | **`input.resume` を設定** | 変更しない | 変更しない |
| `failedKey` | `input.candidate` を**正規化した値** | 変更しない | 引数 `normalizedCandidate`（再正規化しない） | 変更しない |
| `reason` | 引数 `reason` | **引数 `reason` を設定** | 変更しない | 変更しない |
| `failedEngineRateHz` | `input.engineRateHz` | 変更しない | `input.engineRateHz` | 変更しない |
| `backoffMs` | 250 | 変更しない | 倍にする（上限 5000） | 0 |
| `nextAttemptMs` | `nowMs + 250` | 変更しない | `nowMs + backoffMs` | 0 |

**`failedKey` の正規化（第 6 次改訂・第 8 次改訂で共有値へ）**:
`makeInitialRetryState()` は、`input.candidate`（実測値）を
`normalizeForComparison(candidate, input.engineRateHz)` に通した値を
`failedKey` に記録する。`recordSessionInitFailure()` は、呼び出し側が渡した
`normalizedCandidate`（`evaluateSessionInitRetry()` の戻り値）をそのまま記録し、
再正規化しない。`input.candidate` をそのまま `failedKey` に入れない
（0 Hz の実測値と代表値が不一致になり、再初期化が止まらなくなる。RB-33 #11）。
**正規化の実行は `evaluateSessionInitRetry()` と `makeInitialRetryState()` の
2 か所だけ**である。`workerThreadMain` も `recordSessionInitFailure()` も
`normalizeForComparison()` を呼ばない（§4.7.3.1、B-17）。

`makeInitialRetryState(input, reason)` の `resume` は `input.resume` から取る。
`input.resume` は `makeSessionInitRetryInput(…, initialResume)` で埋められる。

`reason` と `resume` を更新するのは Learner 側の 2 関数だけである。純粋関数
`recordSessionInitFailure()` に `reason` を渡す設計にはしない。理由は、
`reason` の生成元が `SessionState.lastFailure`（`sessionMutex` 下で読む）であり、
純粋関数へ渡す前に Learner 側で読む必要があるためである。

`resume` も同じ理由で Learner 側が設定する。`SessionInitRetryInput.resume` は
「この試行で実際に使った値」であり、`advanceRetryAfterFailure()` が
`state.resume = input.resume;` として記録する（§4.7.3.1 の 8 段シーケンス）。

**再試行を許可する条件**（いずれか 1 つ）:

| # | 条件 | 意味 |
|---|---|---|
| 1 | ゲート未武装 | 初回の試行 |
| 2 | 失敗理由が `UnstableCapture` で、今回の取得が `Captured`、かつ正規化後の候補レートが有効（`> 0` かつ `!= kRateCaptureFailed`） | 取得の安定性が回復し、正規化後レートも確定した（**この理由のときだけ**。stability だけでは成立しない） |
| 3 | 候補の `sampleRateHz` / `bitDepth` / `adaptiveCoeffBankIndex` が失敗時と異なる | 設定変更で条件が変わった。比較は**比較用に正規化した値**で行う（§4.7.3.1）。正規化は段 1（署名値）→ 段 2（有効 bank の代表値）→ 段 3（実デバイスレート）の順で決まるため、bank が有効なら **engine rate を変えても候補の rate は変わらない**。段 3 の回復を検出できるのは条件 4 だけである |
| 4 | 失敗理由が `NoValidSampleRate` で、`engineRateHz(engine)` が失敗時と異なり、`kRateCaptureFailed` でなく正 | fallback の外部入力が回復した |
| 5 | `nowMs >= nextAttemptMs` | バックオフ満了（条件変化を検出できない場合の保険） |

`sessionId` は比較に使わない。DSP 差し替えで 0 になり得るためである
（既存ループも `sessionId` の変化では再初期化しない）。

**条件 3 の比較値（正規化の統一）**: `failedKey` と `candidate` はどちらも
`convo::normalizeForComparison()` を通した値である。0 Hz のまま保存すると
「0 Hz の実測値」と「代表値で埋めた `activeSession`」が常に不一致になり、
再初期化が止まらない。正規化を比較の前に行うことで、この空転を防ぐ。

**正規化の優先順位が条件 3 と条件 4 の分担を決める（第 5 次改訂で明記）**:
正規化は段 1（署名の `sampleRateHz`）→ 段 2（有効 bank の代表値）→
段 3（`engine.getSampleRate()`）の順で rate を決める（§6.2.3）。したがって
**bank が `[0, 180)` にある限り、engine rate が変化しても正規化後の
`sampleRateHz` は段 2 の代表値のまま変わらない**。この場合に engine rate の
回復を検出するのは条件 4 であり、条件 3 ではない。

- 条件 3 が検出するのは「署名の 3 要素（bank を含む）の変化」である。
- 条件 4 が検出するのは「`NoValidSampleRate` で失敗した後、engine rate が
  失敗時と異なり、有限かつ正になったこと」である。
- bank が範囲外のときは段 2 が不成立なので、engine rate の変化は正規化後の
  rate も変える。したがって **同じ入力で条件 3 と条件 4 の両方が成立する**。
  どちらも `Attempt` を返すため結論は同じだが、テストの期待値を書くときは
  「どちらの条件で `Attempt` になったか」を混同しない。
- 範囲外 bank の署名は `Active` にはならない（§4.7.2 の検査 3）が、
  `failedKey` には記録され得る。初回失敗の `failedKey` が bank 180 で、
  次の取得が有効 bank なら、条件 3 が bank の変化として `Attempt` を返す。

この分担を RB-33 の #12 / #12a で固定する。

**条件変化を判定する時点（重要・第 6 版の追加レビュー反映）**:

条件 2〜4 は、**ワーカーが次に `evaluateSessionInitRetry()` を呼んだ時点**の
入力で判定する。待機中に atomic を監視して条件変化を検知し、`waitForRetryOrStop()`
を打ち切る機構は持たない。

| 項目 | 第 6 版の挙動 |
|---|---|
| 待機中に条件が回復した場合 | 待機は中断されない。次回試行期限まで待つ（最大 `kSessionInitRetryMaxDelayMs` = 5,000 ms） |
| 条件変化の検出 | 次回のゲート評価時（`evaluateSessionInitRetry()` の呼び出し時） |
| 待機を中断できるもの | 停止要求（`stopRequested` / `stopToken.stop_requested()`）だけ |
| `kSessionInitRetryPollIntervalMs` = 25 ms の役割 | `waitForRetryOrStop()` の**停止要求を検出するためのスライス幅**。バックオフ待機中にセッション条件を監視する周期ではない。なお §4.7.3 の「有効セッションなし + `Unstable`」の経路は、取得の回復を待つために同じ定数を再取得の間隔として使う（バックオフ待機ではない。RB-38 検査 4a の対象外） |

この設計判断は、第 4 次改訂の指示に「待機中の条件変化を検知して即時に wake
する機構は追加しない」とあったことを受けて記述している。**「最大 5 秒の遅延を
許容する」ことを Owner が明示承認した記録は、本リポジトリの文書には無い。**
したがって本節は「遅延の上限は 5,000 ms である」という設計上の帰結だけを
述べ、「許容すると承認された」とは書かない。承認の有無は §12.2 の未決事項に
残す。

設計上の理由は次のとおり。待機中に条件変化を監視するには atomic のポーリング、
条件通知、または待機の wake 機構が必要になり、学習ワーカーへ新しい同期機構を
追加することになる。追加しない場合の帰結として、最大 `kSessionInitRetryMaxDelayMs`
= 5,000 ms の遅延が生じる。

**遅延の上限**: バックオフの最大間隔が 5,000 ms なので、待機中に条件が
回復してから実際に再試行するまでの遅延は最大 5,000 ms である。停止要求の
反映は次の 3 つを区別する（第 5 次改訂で統一）。

| 値 | 意味 | 保証 |
|---|---|---|
| 25 ms | `kSessionInitRetryPollIntervalMs`。実装が待機を刻むスライス幅 | 実装の設計値。実時間の上限ではない |
| 200 ms | RB-35 の合格上限。停止要求から `false` が返るまでの実測値に課す上限 | テストの判定条件 |
| 25 ms の実時間保証 | 「停止要求から 25 ms 以内に戻る」こと | **証明しない**。OS のスケジューリングで遅延し得る |

設計が主張するのは「待機は 1 回の長い `sleep_for` ではなく、25 ms 以下の
スライスで停止を確認する」ことだけである。25 ms という数値が実時間の
上限であるとは書かない（RB-35 の測定値の扱い、§9.12.3）。

**バックオフ**:

| 項目 | 値・規則 |
|---|---|
| 初回の再試行間隔 | 250 ms |
| 倍率 | 2 |
| 最大間隔 | 5,000 ms |
| 間隔の更新 | 失敗のたびに `nextAttemptMs = nowMs + backoffMs` |
| 同一条件の連続失敗 | `backoffMs = min(backoffMs * 2, 5000)` |
| 成功時 | ゲートをクリア（`armed = false`、`backoffMs = 0`） |
| 条件変化（条件 2〜4）で許可された試行 | 失敗しても `backoffMs` を 250 に戻す |
| バックオフ満了（条件 5）で許可された試行 | 同一条件なら倍にする |

試行時刻の例: 0 ms（初回）→ 250 → 750 → 1,750 → 3,750 → 7,750 →
12,750 → …（間隔 250 / 500 / 1,000 / 2,000 / 4,000 / 5,000 / 5,000）。
定常状態の試行は 5 秒に 1 回である。

**外部条件を engine rate に限定する理由**: 初期化に必要な外部入力は
`engine.getSampleRate()` だけである。`sampleRateHz` / `bitDepth` /
`adaptiveCoeffBankIndex` は署名に含まれ、条件 3 で比較される。代表値テーブルは
定数であり変化しない。したがって「署名に含まれない外部条件」は engine rate
だけで足りる。

**失敗理由を `lastFailure` に持つ理由**: `errorMessage` の文字列比較は
文言変更に弱い。`SessionState.lastFailure` に列挙値で持つことで、
再試行制御とテストが文字列に依存しない。

**停止の扱い**: `waitForRetryOrStop(deadlineMs, stopToken)` は
`NoiseShaperLearner` の private メンバー関数である（RT スレッドは通らない）。
`kSessionInitRetryPollIntervalMs` 以下のスライスで `stopRequested` と
`stopToken.stop_requested()` を確認する。停止要求があれば `false` を返し、
ワーカーはループを抜ける。バックオフ中でも停止要求は**次のスライス境界**で
確認する。実装のスライス幅は 25 ms、RB-35 の合格上限は 200 ms であり、
25 ms という実時間は保証しない（上の表）。この関数は学習ワーカーだけが呼び、
RT スレッドは通らない。

**`waitForRetryOrStop()` が確認しないもの（明示）**: この関数はセッション条件
（取得の安定性、署名、engine rate）を**確認しない**。待機の目的は「期限まで
待つこと」と「停止に応じること」だけであり、条件変化で早期に復帰することは
設計に含まない。将来この挙動を変える場合は、`SessionInitRetryInput` の
追加条件と RB-33 / RB-35 の両方を見直す必要がある。

**単純な永久拒否にしない理由**: 同じ署名を永久に拒否すると、fallback 条件が
後から回復するケース（`releaseResources()` 後にデバイスレートが確定する、
設定 UI が同じ値へ戻る）で再初期化できなくなる。条件 2〜4 は次回のゲート評価で
再試行を許可し、条件を検出できない場合も条件 5 で 1 回試す。上限付きバックオフ
なので、失敗状態でのロック取得・バッファクリア・状態遷移・エラー通知の反復は
定常 5 秒に 1 回までに抑えられる。

**「条件変化による再試行」の意味（誤読の防止）**: 条件 2〜4 は「待機を打ち切る
権利」ではなく「次のゲート評価で `Attempt` を返す権利」である。したがって、
待機中に条件が回復した場合でも再試行は次回期限までずれる。この 2 つを混同した
記述を本書と `C09S7-test-spec.md` に置かない。

#### 4.7.5 Multi-start の実行可否と pending 状態遷移（純粋関数・第 6 版）

Multi-start の実行可否と `multiStartPending` の更新を、ワーカーの分岐から
切り離して純粋関数にする。これにより、初回初期化失敗時に pending が維持され、
初回成功後にだけ実行対象になることを、構造検査ではなく値のテストで固定できる。

```cpp
// src/audioengine/MultiStartGate.h（新規・純粋。ヘッダのみ）
namespace convo
{
struct MultiStartDecision
{
    bool shouldRun = false;      // この周で Multi-start を実行するか
    bool nextPending = false;    // 実行後の multiStartPending
};

// 副作用なし。同じ入力に対して常に同じ結果を返す。
[[nodiscard]] constexpr MultiStartDecision
decideMultiStartRun(bool multiStartPending, bool hasActiveSession) noexcept
{
    const bool run = multiStartPending && hasActiveSession;
    return { run, run ? false : multiStartPending };
}
}
```

| `multiStartPending` | `hasActiveSession` | `shouldRun` | `nextPending` |
|---|---|---|---|
| true | false | false | true |
| true | true | true | false |
| false | true | false | false |
| false | false | false | false |

**ワーカー側の使い方**:

```cpp
const MultiStartDecision ms = convo::decideMultiStartRun(
    multiStartPending, activeSession.has_value());
if (ms.shouldRun)
    runMultiStart(*activeSession, stopToken);
multiStartPending = ms.nextPending;
```

**規則**:

| 項目 | 内容 |
|---|---|
| 初回初期化失敗 | `hasActiveSession == false` なので `shouldRun == false`、`nextPending == true`。pending を維持する |
| 初回初期化成功 | 次にループ先頭へ戻った周で `shouldRun == true`、`nextPending == false` |
| 2 回目以降 | `multiStartPending == false` なので実行しない |
| 実行の失敗 | 純粋関数は「実行対象か」だけを決める。`runMultiStart()` の内部が成功したかは判定しない |

**「実行対象」と「実行成功」の区別（重要）**: `decideMultiStartRun()` が返す
`shouldRun == true` は「Multi-start を呼んでよい」ことだけを意味する。
`runMultiStart()` の内部（セグメント収集、評価、`setState()` による復元）が
成功したことは保証しない。したがって `nextPending = false` は「実行を試みた」
ことを表し、「Multi-start が完了した」ことは表さない。`runMultiStart()` が
途中で停止した場合も pending は false になる（再実行しない）。この制約を
`C09S7-test-spec.md` の RB-36 に明記する。

**失敗を再試行しない理由**: Multi-start は「初回起動時に複数シードを試す」
補助機能であり、失敗しても通常の学習は継続する。再試行すると、停止要求で
中断した Multi-start を再び走らせることになり、停止の意味が薄れる。
`multiStartPending` は「まだ 1 回も試していない」ことだけを表す。

**クラスメンバーにしない理由**: `multiStartPending` はワーカーのローカル変数
である（§4.7.3）。`decideMultiStartRun()` は値を受け取って値を返すだけなので、
`NoiseShaperLearner` のレイアウトを変えない。`<cstdint>` も不要で、
ヘッダオンリーで完結する。

#### 4.7.6 不変条件の一覧（テストで固定する）

| ID | 不変条件 | 固定するテスト |
|---|---|---|
| I-1 | `lifecycle != Active` なら `signature` は全 0 | RB-24、RB-27 |
| I-2 | `Unstable` の署名を正規化・公開しない。`Unstable` かつ `activeSession` がある場合も、その署名を `normalizeForComparison()` へ渡さない | RB-24、RB-29、RB-32 D |
| I-3 | 初期化失敗後も `lifecycle` は `Active` にならない | RB-25、RB-26 |
| I-4 | `lifecycle != Active` の間 rollback は拒否される | RB-26、RB-28 |
| I-5 | `Active` の署名は `isConsistentSessionKey()` を満たす | RB-25、RB-30 |
| I-6 | 失敗経路で `configureEvaluationContexts()` を呼ばない | RB-24、RB-25 |
| I-7 | 失敗経路で初期係数計算を実行しない | RB-24、RB-25 |
| I-8 | 失敗経路で `currentSession_` に前セッションの値が残らない | RB-25、RB-27 |
| I-9 | 初期化失敗時にワーカーが有効な `activeSession` を持たない | RB-25、RB-32 |
| I-10 | `Failed` の間、学習処理（drain / build / evaluate）を呼ばない | RB-32 |
| I-11 | 同一失敗条件ではバックオフ満了まで再初期化しない | RB-33、RB-34 |
| I-12 | 失敗条件が変われば、次回のゲート評価で再初期化が許可される | RB-33 |
| I-13 | 停止要求はバックオフ待機を次のスライス境界（実装値 25 ms）で中断する。実時間の上限は RB-35 が 200 ms で判定する | RB-35 |
| I-14 | 待機中に条件変化を監視しない（判定は次回ゲート評価時） | RB-37、RB-38 |
| I-15 | Multi-start は pending かつ有効セッションのときだけ 1 回実行対象になる | RB-36 |
| I-16 | 失敗系列の再試行は、直前に失敗した試行と同じ `resume` を使う | RB-34、RB-39 |
| I-17 | 比較は `RollbackSessionKey` にそろえてから行い、`SessionSignature` を直接 `normalizeForComparison()` へ渡さない | RB-32 B-11〜B-16 |
| I-18 | `Unstable` かつ `activeSession` がある間も学習本体へ到達する（`sameAsActive` を唯一の入口にしない） | RB-32 B-4、D-4〜D-8 |
| I-19 | `resetLearningSession()` は `sessionMutex` を内部取得し、呼び出し側は取得しない | RB-32 A-7 / B-18、§4.6.3 |
| I-20 | 浮動小数点から整数へのレート変換は `checkedRateHz()` に集約し、NaN / ±無限 / 0 以下 / `int` 範囲外を取得失敗として扱う | RB-41 |
| I-21 | HardReset で `sessionId` だけが変わった場合、学習 drain 用のローカルキーだけを `sessionId = 0` にして学習を継続する（`activeSession` は書き換えない） | RB-40、RB-32 D-9 |
| I-22 | 1 周の candidate の正規化は `evaluateSessionInitRetry()` の内部で 1 回だけ行い、戻り値 `normalizedCandidate` を `sameAsActive`・HardReset 判定・失敗記録で共有する。ワーカーと `recordSessionInitFailure()` は再正規化しない | RB-33、RB-43、RB-42、RB-32 B-17 |
| I-23 | HardReset 後の drain wildcard は `Unstable` が続いても失わない。解除は論理セッション（3 要素）の変更、`activeSession` の喪失、ワーカー終了だけである | RB-42、RB-32 D-9 |
| I-24 | 2 回目以降の HardReset は `lastObservedSessionId` と `hardResetGeneration` で前回と区別する。3 要素が変わった場合は wildcard を引き継がない | RB-42 #5 / #6、RB-40 #4 |

I-9〜I-17 を追加したため、RB-32〜RB-39 を新設する（§9.11〜§9.13）。
第 6 次改訂で I-18〜I-21 を追加し、RB-40（HardReset 互換）と
RB-41（レート変換境界）を新設する。第 8 次改訂で I-22〜I-24 を追加し、
RB-42（HardReset 後の wildcard 維持）を新設する。RB-1〜RB-39 の番号は
変更せず、RB-40 / RB-41 / RB-42 を追加する。

## 5. Learner 側の適用 API

### 5.1 API

```cpp
// NoiseShaperLearner.h（public。AudioEngine の Timer から呼ぶ）
struct RollbackApplyOutcome
{
    bool applied = false;
    RollbackMatchResult result = RollbackMatchResult::Mismatch;
};

[[nodiscard]] RollbackApplyOutcome
tryApplyRollbackSnapshot(const State& state,
                         const RollbackSessionKey& snapshotSession) noexcept;
```

`RollbackSessionKey` は §4.4 の型を使う。`State` は既存の
`convo::NoiseShaperLearnerState`（`using State`）。

**第 6 版で追加する非公開 API（§4.6・§4.7）**:

| 関数 | 役割 | 呼び出し元 |
|---|---|---|
| `beginSessionSwitch()` | `lifecycle` を `Initializing` にし、署名を全 0 にクリアする | `resetLearningSession()` の先頭 |
| `commitSessionInitialized(const SessionSignature&)` | `Active` と正規化済み署名を同時公開する | `resetLearningSession()` の成功時のみ |
| `abortSessionInitialization(SessionInitFailureReason)` | `Failed` にし、署名を全 0・`lastFailure` に理由を記録する | `resetLearningSession()` の全失敗経路 |
| `isCurrentSessionActive() const` | `currentSession_.lifecycle == Active` を `sessionMutex` 下で返す | `workerThreadMain` の初期化直後（§4.7.3） |
| `currentActiveSignature(SessionSignature& out) const` | `Active` なら正規化済み署名を `out` へコピーして true | `workerThreadMain` の成功後（§4.7.3） |
| `lastInitFailureReason() const` | `currentSession_.lastFailure` を `sessionMutex` 下で返す | `workerThreadMain` の失敗直後（§4.7.3） |
| `waitForRetryOrStop(deadlineMs, stopToken) const` | 25 ms 以下のスライスで停止を確認しながら期限まで待つ（25 ms は実装値であり実時間の保証ではない）。停止なら false | `workerThreadMain` の再試行待機（§4.7.4） |

`resetLearningSession()` 自身の宣言も、第 6 版で引数型が変わる。

```cpp
// private。セッション切替の副作用を持つ初期化。
// ★ sessionMutex はこの関数が内部で取得する（第 6 次改訂で現行ソースに合わせた）。
void resetLearningSession(const SignatureCaptureResult& captured, bool resume) noexcept;
```

戻り値は `void` のまま変えない（呼び出し元 2 箇所の制御を変えない）。失敗は
`currentSession_.lifecycle`・`currentSession_.lastFailure`・`progress.status`・
`errorMessage` で観測する。

`beginSessionSwitch()` / `commitSessionInitialized()` /
`abortSessionInitialization()` は `sessionMutex` を**呼び出し側が保持している**
前提の private 関数とする。
内部で `sessionMutex` を取らない（非再帰 mutex の自己デッドロックを避ける）。

**ロック取得責務（第 6 次改訂・現行ソース準拠）**:

| 関数 | `sessionMutex` |
|---|---|
| `resetLearningSession()` | **関数内部で取得する**（`NoiseShaperLearner.cpp:1244` と同じ位置） |
| `beginSessionSwitch()` | 呼び出し側が保持（`resetLearningSession()` が保持した区間の内側） |
| `commitSessionInitialized()` | 呼び出し側が保持 |
| `abortSessionInitialization()` | 呼び出し側が保持 |
| `isCurrentSessionActive()` / `currentActiveSignature()` / `lastInitFailureReason()` | 各関数が内部で取得する |
| `tryApplyRollbackSnapshot()` | 関数内部で取得する |
| `captureLearnedStateSnapshot()` / `loadLearnedState()` | 関数内部で取得する |
| `normalizeSessionSignature()` / `normalizeForComparison()` | 取得しない（純粋。呼び出し側の区間内で動く） |

**禁止**: `resetLearningSession()` を呼ぶ前に呼び出し側が `sessionMutex` を
取得してはならない（非再帰 mutex の二重取得でデッドロックする）。
`workerThreadMain` は `sessionMutex` を保持せずに `resetLearningSession()` を
呼ぶ（現行 `:811` / `:972` と同じ）。

`resetLearningSession()` は**自分で** `sessionMutex` を取り、その 1 つの臨界区間で
`beginSessionSwitch()` → 取得検査 → レート確定 → 初期化 → `commitSessionInitialized()`
または `abortSessionInitialization()` を実行する。遷移の途中で mutex を解放しない。
ロックを取る位置は現行コードと同じ（前段の `segmentBuffer->clear()` とカウンタ
初期化の後、`NoiseShaperLearner.cpp:1244`）。前段は現行どおりロック外に置く
（§4.6.3 の注記と同じ）。

### 5.2 単一 `sessionMutex` 区間（必須条件）

実装は次の 5 段階を **1 つの `sessionMutex` 臨界区間**で行う。

```cpp
NoiseShaperLearner::RollbackApplyOutcome
NoiseShaperLearner::tryApplyRollbackSnapshot(const State& state,
                                             const RollbackSessionKey& snapshotSession) noexcept
{
    std::lock_guard<std::mutex> sessionLock(sessionMutex);
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    convo::c09s7test::onSessionCriticalSectionEntered(*this);   // テスト専用（§5.4）
#endif

    // 1. 現在のセッション生存状態を取得する（正本から）。
    //    Active でなければ、その署名は存在しないものとして拒否する（§4.6.2）。
    const SessionState current = currentSession_;
    if (current.lifecycle != SessionLifecycle::Active)
        return { false, RollbackMatchResult::InvalidCurrentSession };

    // 2. snapshot 側と現在側の 4 要素を照合する。
    // 3. sessionId == 0 を含む無効条件を判定する（純粋関数）。
    const auto result = evaluateRollbackSessionMatch(
        snapshotSession, toKey(current.signature));
    if (result != RollbackMatchResult::Match)
        return { false, result };

    // 4. 一致した場合に限り State を適用する。
    //    setState() は内部で optimizerMutex を取るため、
    //    ロック順序は sessionMutex → optimizerMutex になる。
    setState(state);

    // 5. mutex を解放する（スコープ離脱）。
    return { true, RollbackMatchResult::Match };
}
```

**二段階方式を禁止する。** 照合 API が `sessionMutex` を取って 4 要素を比較し、
mutex を解放してから `setState()` を呼ぶ方式では、照合完了から適用までの間に
`resetLearningSession()` が走る TOCTOU 競合が残る。

### 5.3 ロック順序

- 既存の順序 `sessionMutex → optimizerMutex` を維持する。
- `setState()` は `optimizerMutex` のみを取る。`sessionMutex` を保持したまま
  `setState()` を呼ぶことは、この順序に一致する。
- 逆方向（`optimizerMutex` 保持中に `sessionMutex` を取る）経路を追加しない。
- `setState()` の責務は変更しない（session 情報を書かない、progress と
  optimizer を更新する、epoch を進める）。
- `getState()` / `setState()` は `sessionMutex` を取らない。この非対称性が
  デッドロックを防ぐ（C09S-3 と同じ前提）。

### 5.3.1 補助関数（第 4 版で明示）

| 関数 | 所属 | 役割 |
|---|---|---|
| `toKey(const SessionSignature&)` | `NoiseShaperLearner` private（static） | 署名を `RollbackSessionKey` へ詰め替える。`SessionSignature` が private なので純粋ヘッダには置けない。ロック不要（値のコピーのみ） |
| `normalizeSessionSignature(raw)` | `NoiseShaperLearner` private | 4 要素の正規化（§6.2）。呼び出し側が `sessionMutex` を保持 |
| `beginSessionSwitch()` / `commitSessionInitialized()` / `abortSessionInitialization()` | `NoiseShaperLearner` private | §4.6 の遷移。呼び出し側が `sessionMutex` を保持 |
| `toRollbackSessionKey(const LearnerStateSnapshot&)` | `AudioEngine` private（static） | `LearnerStateSnapshot` の 4 要素を `RollbackSessionKey` へ変換する。ロック不要（ローカルコピーに対して動く） |

第 5 版の `currentSessionKeyLocked()` は廃止した。署名を裸で持たなくなり、
`currentSession_.signature` を `Active` 検査の後でだけ `toKey()` に渡す形へ
一本化したためである（問題 B の再発防止）。

`evaluateRollbackSessionMatch()` は純粋関数なので、どちらの型からも同じ値の
`RollbackSessionKey` を作れば結果は同じである。型の変換点を 2 つに限定し、
照合ロジックを 1 か所に保つ。

### 5.4 テスト用の順序固定 seam（第 4 版で全面改訂・C09S7-10 対応）

**Owner 判断（2026-12-04）: 製品オブジェクトへの `std::function` テストフック常設は
不承認。テストビルド限定の方式とする。**

第 3 版は `std::function<void()> sessionMutexHookForTest_` を private メンバーとして
常設する設計だった。これは (a) 製品オブジェクトに不要なメンバーが残る、
(b) `std::function` の生成・破棄・型消去が製品ヘッダへ入る、という 2 点で
不承認となった。第 4 版は次の方式へ変更する。

#### 5.4.1 方式: コンパイル時シーム + リンク時フック（メンバー無し）

製品ヘッダにメンバーを置かない。`CONVOPEQ_C09S7_ROLLBACK_TEST` を定義した
**テストターゲットの TU だけ**が、フック関数の宣言と定義を持つ。

```cpp
// NoiseShaperLearner.h（製品ヘッダ）
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
namespace convo::c09s7test
{
    // 定義は RB テスト TU に置く。テストターゲットで未定義ならリンクエラー
    // （= フックを有効にしたまま定義を忘れる事故を、実行時ではなくリンク時に落とす）。
    void onSessionCriticalSectionEntered(const NoiseShaperLearner& learner) noexcept;
}
#endif
```

```cpp
// NoiseShaperLearner.cpp
NoiseShaperLearner::RollbackApplyOutcome
NoiseShaperLearner::tryApplyRollbackSnapshot(...) noexcept
{
    std::lock_guard<std::mutex> sessionLock(sessionMutex);
#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)
    convo::c09s7test::onSessionCriticalSectionEntered(*this);
#endif
    ...
}
```

`resetLearningSession()` も同じ位置（`sessionMutex` 取得直後）に同じ 1 行を置く。

**第 6 版で追加するフック 2 つ**（`onSignatureCaptureStage` /
`onSessionLifecycleChanged`）も同じコンパイル時シームの内側に置く。宣言と呼び出しの
全体は §9.10.1 にまとめた。3 つとも同じ規則（製品 TU には宣言も呼び出しも無い）に
従う。RB-31 が 3 つすべてを検査する。

製品ビルド（`ConvoPeq` ターゲット）はマクロ未定義のため、**宣言・呼び出し・
メンバーのいずれも存在しない**。プリプロセッサで消えるので、製品バイナリに
フックの痕跡は残らない。`std::function` も使わない。

#### 5.4.2 フック本体（テスト TU のみ）

```cpp
// src/tests/AudioEngineHarness/C09S7RollbackTests.cpp（新規・テスト専用）
namespace convo::c09s7test
{
    namespace
    {
        std::atomic<void (*)(const NoiseShaperLearner&)> g_hook { nullptr };
    }

    void onSessionCriticalSectionEntered(const NoiseShaperLearner& learner) noexcept
    {
        if (auto* hook = g_hook.load(std::memory_order_acquire))
            hook(learner);   // 待機はテスト側の責務。製品側は nullptr チェックのみ。
    }
}
```

- フックは `std::atomic` の関数ポインタ 1 個。テストが `nullptr` のときは
  1 回の load で終わる。
- 呼び出し位置は `sessionMutex` 取得**直後**、照合の**前**。したがって
  フックが返るまで、そのスレッドは `sessionMutex` を保持している。
- フックは RT 経路ではない（`resetLearningSession` は学習ワーカー／
  `tryApplyRollbackSnapshot` は Timer スレッド）。音声スレッドは通らない。

#### 5.4.3 private アクセスの扱い

RB-8 は `resetLearningSession()`（private）と `currentSession_`（private）を
直接使う。既存の `NoiseShaperRestoreSyncTestAccess`（`NoiseShaperLearner.h:63-71`、
friend 宣言は `:212`）は**無条件の friend 宣言**であり、データメンバーも
実行時分岐も持たない（`AudioEngine.h:4590-4594` と同じ方針）。同じ形で
テスト専用アクセスを 1 つ追加する。

```cpp
// NoiseShaperLearner.h（無条件。friend 宣言のみでバイナリに影響しない）
struct C09S7RollbackTestAccess;   // 前方宣言
// class 内: friend struct C09S7RollbackTestAccess;
```

定義は `src/tests/AudioEngineHarness/C09S7RollbackTests.cpp` にだけ置く。
製品 TU には定義が無い。friend 宣言は型検査にのみ影響し、sizeof も
レイアウトも変えない。

#### 5.4.4 再帰取得の確認（第 3 版から維持）

フックは **公開 API の入口 1 回**だけ呼ぶ。実測した現行コードでは、
`resetLearningSession()` が保持中に呼ぶ `configureEvaluationContexts()` /
`loadLearnedStateUnlocked()` / `setState()` はいずれも `sessionMutex` を取らない。
`buildTrainingSegments()` は `currentSessionSampleRate()` 経由で取るが、
これは学習ワーカーが `sessionMutex` を保持していない文脈で呼ぶ。
したがって再帰取得は発生せず、1 回の API 呼び出しにつきフックは 1 回である。

`tryApplyRollbackSnapshot()` は保持中に `setState()`（`optimizerMutex` のみ）を
呼ぶ。`sessionMutex` の再取得は無い。

### 5.5 フックが製品へ漏れないことの担保

| 担保 | 方法 |
|---|---|
| 製品ターゲットがマクロを定義しない | `target_compile_definitions` を `AudioEngineHarness` にだけ書く。RB-13 で CMakeLists を検査 |
| 製品ヘッダにメンバーが無い | メンバーを追加しない設計。RB-13 で `std::function` / `sessionMutexHookForTest_` の不在を検査 |
| フック宣言がマクロ内にある | RB-13 で `#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)` の内側にあることを検査 |
| テストターゲットで定義漏れが無い | 未定義ならリンクエラー（実行時ではなくビルド時に検出） |

## 6. `SessionSignature` の一元管理（必須条件）

### 6.1 正本

Learner 側に次を置き、4 要素の唯一の正本とする。

```cpp
// private。sessionMutex が保護する。
SessionState currentSession_;   // §4.6 の型。lifecycle と署名を 1 つに束ねる
```

`SessionSignature` は既存の型（`NoiseShaperLearner.h:222-228`）を使う。
署名の型は新しく作らない。新しく作るのは `SessionLifecycle` / `SessionState`
（§4.6）と `SignatureCaptureStatus` / `SignatureCaptureResult`（§4.5.2）だけで、
いずれも署名そのものの表現を変えない。

**第 5 版からの変更**: `SessionSignature currentSessionSignature_;` を単独で
置く案を撤回した。署名と有効性が別々に更新されると、問題 B（前セッションの署名が
残る）を型で防げないためである。`currentSession_.signature` だけが正本であり、
`currentSession_.lifecycle` が `Active` でなければ読んではならない。

### 6.2 正規化規則の集約（第 4 版で全面改訂）

正規化を 1 か所に集約する。

```cpp
// private。sessionMutex は取らない（呼び出し側の既存区間の内側で動く純粋処理）。
[[nodiscard]] SessionSignature normalizeSessionSignature(
    const SessionSignature& raw) const noexcept;
```

`resetLearningSession()` の引数は §5.1 のとおり `SignatureCaptureResult` へ変わる
（宣言は §5.1 に置く）。

**原則: 不正値を clamp しない。** 正規化は「値を別の有効値へ読み替える」処理ではなく
「不足値を補い、範囲外値はそのまま保持して照合で無効と判定させる」処理である。
クランプすると、壊れた snapshot が別の有効バンクへ化けて誤適用の危険が生じる
（Owner 指示 2026-12-04）。

規則は次の順で適用する。

| 順 | 要素 | 規則 |
|---|---|---|
| 1 | `adaptiveCoeffBankIndex` | **変更しない**。`raw.adaptiveCoeffBankIndex` をそのまま保持する。範囲判定は照合（§4.3）で行う |
| 2 | `sampleRateHz` | `raw.sampleRateHz > 0` ならその値。そうでなければ §6.2.3 の 3 段 fallback に従う |
| 3 | `bitDepth` | `raw.bitDepth > 0` ならその値。そうでなければ `kAdaptiveBitDepthValues[0]`（16）。**現行 `resetLearningSession()` と同じ fallback を維持する**（後述） |
| 4 | `sessionId` | `raw.sessionId`（0 は無効値として保持し、照合で拒否する） |

**レート確定の失敗表現**: 段 1〜3 のすべてが不成立のとき、
`normalizeSessionSignature()` は `sampleRateHz == 0` の署名を返す。0 は
「レートを確定できなかった」ことを意味し、呼び出し側（`resetLearningSession()`）
が `Failed` にする。**`normalizeSessionSignature()` 自体は失敗を `bool` で
返さない**。署名の `sampleRateHz == 0` が唯一の失敗表現である。これは
「`sampleRateHz` は 0 か正の整数であり、0 は実測され得る（`releaseResources`
直後）が、正規化を通した後は必ず正になる」という不変条件で成立する。
RB-14 はこの不変条件を、RB-30 は `Failed` を固定する。

**第 6 版の制約（重要）**: `normalizeSessionSignature()` は
`SignatureCaptureResult::status == Captured` の結果にだけ適用する。
`Unstable` を正規化してはならない（問題 A-3）。`Unstable` は署名ではなく
失敗であり、正規化の入力にできない。関数の引数を `SessionSignature` のままに
しているのは、正規化が「署名の値」だけを扱う純粋な処理だからである。
呼び出し側（`resetLearningSession()`）が `status` を先に検査する契約を守る。
RB-24 と RB-29 がこの契約を固定する。

**第 3 版からの修正点（3 つ）**:

1. 第 3 版は規則 1 で `[0, kAdaptiveNoiseShaperSampleRateBankCount)` へ clamp して
   いた。これはサンプルレートバンク数（10）と複合バンク数（180）の混同である
   （§2.6）。clamp を廃止し、範囲外はそのまま保持する。
2. 第 3 版は clamp 後の値を `getAdaptiveSampleRateBankHz()` へ渡していた。
   複合番号を渡すと内部 clamp（`AudioEngine.Learning.cpp:298-305`）で常に
   bank 9 = 768000 Hz になる。**複合番号を成分へ分解してから**渡す。
3. 範囲外 bank のときは、その bank から sample rate を導出しない。
   代わりに §6.2.3 の 3 段 fallback（署名値 → 有効 bank の代表値 →
   実デバイスレート → 拒否）に従う。第 4 版は「実デバイスレートを使う」だけで
   0 Hz を排除できていなかった（`releaseResources` が 0.0 を publish する）。

`engine.getSampleRate()` は `currentSampleRate` の `consumeAtomic` であり
（`AudioEngine.h:1397`）、`sessionMutex` も `bank.stateMutex` も取らない。
`sessionMutex` 保持中に呼んでよい（§6.2.3）。

**範囲外 bank の扱い（第 6 版で変更）**: fallback で sample rate を埋めても、
`adaptiveCoeffBankIndex` は範囲外のまま保持する。第 5 版はここで
「学習は開始できるが rollback はしない」としたが、第 6 版は §4.7.2 の検査 3 で
範囲外 bank を `Failed` にする。`normalizeSessionSignature()` 自体は bank を
変更しないため、純粋関数テスト（RB-14）では従来どおり「bank は入力のまま、
sampleRate は fallback で決まる」ことを確認できる。`resetLearningSession()`
経由の挙動は RB-30 が `Failed` として固定する。

`bitDepth` の fallback を複合番号の成分にしない理由: 現行
`resetLearningSession()`（`NoiseShaperLearner.cpp:1235-1237`）は
`kAdaptiveBitDepthValues[0]`（16）固定である。`ditherBitDepth` の既定値は 0
（`AudioEngine.h:2767`）なのでこの fallback は**到達し得る**。ここを
`(idx / kLearningModeCount) % kAdaptiveBitDepthCount` に変えると、
`ditherBitDepth == 0` の起動直後で 16 以外の値が選ばれ、C09S-3 で受け入れた
挙動が変わる。したがって現行どおり 16 を維持する（Owner 指示の「必要なら」
に該当しないと判断した。判断理由をここに残す）。

`std::lround` を使う理由: bank のサンプルレートはすべて整数 Hz
（44100 / 48000 / 88200 / 96000 / 176400 / 192000 / 352800 / 384000 /
705600 / 768000）であり、`lround` は値を変えない。非整数のデバイスレートは
`captureSessionSignature()` の `+0.5` 整数化で既に丸められているため、
ここで新たな丸め誤差は生じない。

### 6.2.1 `std::lround` と `<cmath>`

上述のとおり `normalizeSessionSignature()` は `std::lround` を使う。
`NoiseShaperLearner.cpp` は現在 `<cmath>` を明示 include していない
（`<algorithm>` / `<chrono>` / `<cstring>` / `<limits>` / `<numeric>` / `<vector>`）。
`<cmath>` の明示 include を追加する。推移的 include に依存しない。

### 6.2.2 範囲外 bank が既存 engine API に渡る危険（第 4 版で追加）

`adaptiveCoeffBankIndex` を clamp しない方針にすると、範囲外の bank が
既存の engine API へそのまま渡る。実測すると、次の 3 つは**内部で clamp する**。

| API | 実装 | 範囲外を渡すと |
|---|---|---|
| `getAdaptiveSampleRateBankHz(int)` | `AudioEngine.Learning.cpp:356-359` | `clampAdaptiveBankIndex_helpers()` で 0〜9 へ → bank 9（768000 Hz） |
| `getAdaptiveCoeffBankForIndex(int)` | 同 `:394-408` | 0 または 179 へ clamp |
| `getAdaptiveNoiseShaperState(int, ...)` | 同 `:650-658` | `getAdaptiveCoeffBankForIndex()` 経由で clamp → **別バンクの State を読む** |

`resetLearningSession()` は `:1262` / `:1270` で `session.adaptiveCoeffBankIndex` を
そのまま `getAdaptiveNoiseShaperState()` へ渡している。範囲外 bank では
**bank 179 の State を「自分の State」として読み込む**危険がある。

設計判断:

- 正規化（§6.2）は bank を変更しない。
- 第 6 版では、範囲外 bank の署名は §4.7.2 の整合性ゲートで `Failed` になる。
  したがって `resetLearningSession()` が範囲外 bank で resume 読み込みへ
  進むことはない。ゲートを通過した（＝ bank が `[0,180)` の）署名だけが
  `getAdaptiveNoiseShaperState()` を呼ぶ。
- 保険として、`resume` 用の `getAdaptiveNoiseShaperState()` 呼び出しにも
  **bank が `[0,180)` であることの明示検査**を置く。ゲートの検査と二重になるが、
  将来ゲートの順序が変わっても clamp 経路へ落ちないようにする。
- この条件分岐を追加しても、`sampleRateHz > 0` かつ bank が有効な通常経路の
  挙動は変わらない（RB-1 と RB-14 で固定）。

**clamp する API を呼ばないことが重要**である。clamp は「不正値を黙って
別の有効値として扱う」ため、C09S-7 が排除したい挙動そのものである。

**第 6 版での扱いの変更**: 第 5 版は「範囲外 bank でも実デバイスレートで学習を
開始し、rollback だけ拒否する」としていた。第 6 版は範囲外 bank を `Failed` に
する（§4.7.2 の検査 3）。理由は、範囲外 bank の署名を `Active` として公開すると
「どのバンクの State を保持しているか」が確定しないまま学習が進むためである。
RB-30 がこの差を固定する。

### 6.2.3 範囲外 bank / 不正レートの 3 段 fallback（第 5 版で追加）

**第 4 版の誤り**: 第 4 版は「bank が範囲外なら `engine.getSampleRate()` を使う」と
した。しかし `AudioEngine::releaseResources()` は
`convo::publishAtomic(currentSampleRate, 0.0, ...)` を実行する
（`AudioEngine.Processing.ReleaseResources.cpp:143`、実測）。したがって
`engine.getSampleRate()` は **0.0 を返し得る**。第 4 版の記述では、
範囲外 bank + `sampleRateHz <= 0` + `engine.getSampleRate() == 0.0` のとき
正規化後の `sampleRateHz` も 0 になり、0 Hz が
`configureEvaluationContexts()` と初期係数計算へ渡ってしまう。

**第 5 版の方針**: sample rate の決定を 3 段にし、**有限かつ正数の値しか
後続処理へ渡さない**。どの段でも確保できなければ学習セッションの初期化を
拒否する（fail-closed）。

```cpp
// normalizeSessionSignature() の中の sampleRate 決定（概念コード）
double resolveSessionSampleRateHz(const SessionSignature& raw,
                                  double engineRate) noexcept
{
    // 段 1: 署名が持つ値（int なので常に有限。正数のみ採用）
    if (raw.sampleRateHz > 0)
        return static_cast<double>(raw.sampleRateHz);

    // 段 2: bank が有効なら、その srBank の代表値（整数 Hz）
    if (raw.adaptiveCoeffBankIndex >= 0
        && raw.adaptiveCoeffBankIndex < kNumAdaptiveCoeffBanks)
    {
        const int srBank = raw.adaptiveCoeffBankIndex / 18;
        const double bankHz = AudioEngine::getAdaptiveSampleRateBankHz(srBank);
        if (std::isfinite(bankHz) && bankHz > 0.0)
            return bankHz;
    }

    // 段 3: 実デバイスレート（0.0 を返し得る点に注意）
    if (std::isfinite(engineRate) && engineRate > 0.0)
        return engineRate;

    // 段 4: 確保できない → 0.0 を返し、呼び出し側が初期化を拒否する
    return 0.0;
}
```

**判定の順序と根拠**:

| 段 | 値 | 根拠 |
|---|---|---|
| 1 | `raw.sampleRateHz` | 署名が既に持つ値。最も優先する（呼び出し元の意図） |
| 2 | bank の代表値 | **範囲内 bank のときだけ**使う。代表値は整数 Hz で有限・正数が保証される（テーブルは 44100〜768000 の 10 個） |
| 3 | `engine.getSampleRate()` | 実デバイスレート。**`releaseResources` 後は 0.0 になり得る**ため、`isfinite && > 0` を必ず検査する |
| 4 | なし（0.0） | 学習セッションの初期化を拒否する |

**段 2 を段 3 より先に置く理由**: 範囲内 bank があるなら、その bank の代表値は
「そのセッションが使うべきレート」として確定している。`engine.getSampleRate()` は
ティアダウン中に 0 になるため、より信頼できる段 2 を先に使う。

**段 4 に落ちた場合の扱い（fail-closed）**: `resetLearningSession()` は
`resolveSessionSampleRateHz()` の結果が `> 0` でない場合、**State の適用も
評価コンテキストの設定も行わずに return する**。

```cpp
const double sessionRate = resolveSessionSampleRateHz(session, engine.getSampleRate());
if (!(std::isfinite(sessionRate) && sessionRate > 0.0))
{
    // 学習レートを確定できない。0 Hz を configureEvaluationContexts へ渡さない。
    // lifecycle を Failed にし、署名を全 0 に保ち、理由を記録する。
    abortSessionInitialization(SessionInitFailureReason::NoValidSampleRate);
    convo::publishAtomic(progress.status, Status::Error, std::memory_order_release);
    setErrorMessage("Learning session rejected: no valid sample rate");
    return;
}
```

**`Active` にしない理由**: レートが確定しないセッションを
「現在のセッション」として記録すると、後続の照合が誤った基準で動く。
`abortSessionInitialization()` で `Failed` にし署名を全 0 に保つため、
rollback は `InvalidCurrentSession` で拒否される（§4.6.2）。
第 5 版の「更新しないだけ」では前の署名が残り、この拒否が成立しなかった
（問題 B）。

**0 Hz を「別の数値へ置き換える」ことをしない理由**: 44100 や 48000 を
勝手に補うと、実際のデバイスレートと異なるレートで学習した係数が作られ、
その係数が誤ったバンクへ保存され得る。レートが分からないときは
「学習しない」が正しい。これは §11 の残存リスク（機会損失）として受け入れる。

**NaN / 無限大 / 負数の扱い**:

| 入力 | 扱い |
|---|---|
| `raw.sampleRateHz <= 0` | 段 1 を不採用（`int` なので NaN/Inf はあり得ない） |
| `engineRate` が NaN | `std::isfinite` が偽 → 段 3 不採用 |
| `engineRate` が +Inf / -Inf | `std::isfinite` が偽 → 段 3 不採用 |
| `engineRate` が負数 | `> 0.0` が偽 → 段 3 不採用 |
| `engineRate == 0.0` | `> 0.0` が偽 → 段 3 不採用 |
| 外部レートが `int` 上限超（`>= 2^31`） | 段 3 不採用（`checkedRateHz()` の範囲検査） |
| `engineRate` が丸め後に `int` 上限超 | 段 3 不採用（`llround` 後の再検査） |
| `engineRateHz == kRateCaptureFailed` | 段 3 不採用（`normalizeForComparison()` の明示検査） |
| `bankHz` が非有限 | テーブルは定数なので起こらないが、`isfinite` を明示的に検査する |

`AudioEngine::prepareToPlay()` は入力 `sampleRate` を
`std::isfinite` と `<= SAFE_MAX_SAMPLE_RATE` で検証し、不正なら 48000 に
置き換える（`AudioEngine.Processing.PrepareToPlay.cpp:137-141`、実測）。
したがって `currentSampleRate` に非有限値が入ることは通常ないが、
`releaseResources` の 0.0 は正常経路で入る。fallback 側で防御する。

### 6.2.4 浮動小数点から整数への共通変換（第 6 次改訂で追加）

現行 `captureSessionSignature()`（`NoiseShaperLearner.cpp:1200`）は
`static_cast<int>(consumeAtomic(currentSampleRate) + 0.5)` で整数化している。
この式は次の入力で **未定義動作**になる。

| 入力 | 現行式の結果 |
|---|---|
| NaN | 未定義動作（実装依存の値） |
| ±Inf | 未定義動作 |
| `INT_MAX` を超える値 | 未定義動作 |
| 負の大きな値 | 未定義動作（実装依存） |
| 0 以下 | 0 または負。bank fallback の入力として「実測 0 Hz」と区別できない |

`engineRateHz()` だけを直して終わらせない。**両方を同じ `checkedRateHz()` に
通す**。`checkedRateHz()` は §4.7.3 に示したファイルローカル関数であり、
`captureSessionSignature()` も `readSessionSignatureAtomics()` の中でこれを使う。

```cpp
// readSessionSignatureAtomics()（第 6 次改訂）
SessionSignature readSessionSignatureAtomics() const noexcept
{
    SessionSignature s;
    // sampleRateHz は checkedRateHz() の結果。失敗は kRateCaptureFailed。
    s.sampleRateHz = checkedRateHz(engine.getSampleRate());
    s.bitDepth     = engine.getDitherBitDepth();
    s.adaptiveCoeffBankIndex = consumeAtomic(engine.currentAdaptiveCoeffBankIndex, ...);
    // sessionId は従来どおり DSP の RCU 読み
    ...
    return s;
}
```

**`kRateCaptureFailed` の扱い（状態遷移）**:

| 段 | 挙動 |
|---|---|
| 取得（`captureSessionSignature()`） | `sampleRateHz == kRateCaptureFailed` でも `Captured` を返せる（3 要素が安定していれば）。失敗は正規化で判定する |
| 正規化（`normalizeSessionSignature()`） | 段 1 不成立 → 段 2（bank 代表値）→ 段 3 は `kRateCaptureFailed` を不成立として扱う |
| ゲート（`resetLearningSession()`） | 正規化後 `sampleRateHz <= 0` または `== kRateCaptureFailed` なら `NoValidSampleRate` で `Failed` |
| 再試行（`evaluateSessionInitRetry()`） | `captureIsStable` が真でも、正規化後の `candidate.sampleRateHz` が有効（`> 0` かつ `!= kRateCaptureFailed`）でなければ条件 2 は成立せず、他の条件も成立しなければ `Wait`。条件 2 は stability と正規化後レートの両方を要求する |

**`SignatureCaptureStatus` との関係**: `Captured` は「3 要素が 2 回連続で
一致した」ことだけを意味する。rate が `kRateCaptureFailed` でも、その値が
安定していれば `Captured` である。**取得の成否（stability）と rate の確定は
別**であり、この分離は §4.5.2 / 問題 A-8 の方針と同じである。

**`SignatureCaptureResult` の契約と矛盾しない**: `signature.sampleRateHz` は
`Captured` のときだけ読んでよい。`kRateCaptureFailed` は「読んだ結果が
変換不能」を表す値であり、`0` と同様に「有効なレートではない」。`0` を
正常なレートとして扱わない規則（§6.2.3）を、負の番兵にも拡張しただけである。

**UI・ログへの影響**: `sampleRateHz == kRateCaptureFailed` を
`juce::String` に出すと大きな負数になる。ログでは
`(sampleRateHz == kRateCaptureFailed) ? "unavailable" : String(sampleRateHz)`
と表示する。保存 XML には書かない（`Active` にしか保存しないため）。

### 6.3 `double` が必要な箇所

`precomputeMaskingThresholds()`、`getAdaptiveCoefficientsForSampleRateAndBitDepth()`、
`configureEvaluationContexts()`、XML の `sampleRate` 属性は `double` を要求する。

正本から一意に導出する accessor を 1 つ置く。

```cpp
// sessionMutex を取る（既存 currentSessionSampleRate() の実装を変更）。
// Active でなければ 0.0 を返す（保存・表示用。初期化中の全 0 を「レート 0」と
// して返すのは正しい）。
[[nodiscard]] double currentSessionSampleRate() const noexcept
{
    std::lock_guard<std::mutex> sessionLock(sessionMutex);
    if (currentSession_.lifecycle != SessionLifecycle::Active)
        return 0.0;
    return static_cast<double>(currentSession_.signature.sampleRateHz);
}
```

`bitDepth` の参照は実測で 3 箇所だけである
（`NoiseShaperLearner.cpp:1277`、`:1605`、`:1658`）。3 箇所とも
`sessionMutex` 保持中か、`sessionMutex` を保持する関数から呼ばれる
（`resetLearningSession()`、`captureLearnedStateSnapshot()`、
`loadLearnedStateUnlocked()`）。いずれも正本のフィールドを直接読めるため、
`currentSessionBitDepth()` という accessor は **追加しない**。公開面を増やさない。

**第 6 版の注意**: `loadLearnedStateUnlocked()` は `resetLearningSession()` の
`Initializing` 区間から呼ばれる。この時点では `currentSession_.signature` は
**まだ新セッションの値ではない**（`commitSessionInitialized()` 前）。したがって
`loadLearnedStateUnlocked()` の比較対象は、引数で受け取った正規化済み署名にする。

**既存の宣言は消さず、オーバーロードを追加する**（既存テストの文字列検査を
壊さないため。§10.3 で詳述）。

```cpp
// 既存。currentSession_ が Active のときだけ有効（公開 wrapper 用）
bool loadLearnedStateUnlocked(const juce::File& file);

// 第 6 版で追加。Initializing 区間から呼ぶ（sessionMutex 保持中）
bool loadLearnedStateUnlocked(const juce::File& file,
                              const SessionSignature& target) noexcept;
```

比較は `target.sampleRateHz` / `target.bitDepth` に対して行う。`currentSession_`
を読むと、`Initializing`（全 0）との比較になり、保存済み State が常に不一致に
なる。この変更を §6.5 の参照表に反映する。

**1 引数版の役割（第 6 版）**: 既存の公開 wrapper `loadLearnedState()` は
ユーザー操作（保存済み State の明示読み込み）から呼ばれる。この経路では
「現在アクティブなセッション」と比較するのが正しい。したがって 1 引数版は
`Active` のときだけ `target = currentSession_.signature` を渡し、`Active` で
なければ何も読まずに `false` を返す。`Initializing` 中の暗黙読み込みは行わない。

`C09SaveStructuralTests` の検査との関係:

| 検査 | 内容 | オーバーロード追加の影響 |
|---|---|---|
| N-12 | `resetLearningSession` 本体が `loadLearnedStateUnlocked` を含む | 含む（2 引数版の呼び出し）。PASS |
| N-12 | 本体に `loadLearnedState(stateFile)` が無い | 無い。PASS |
| N-12 | 本体に `std::lock_guard<std::mutex> sessionLock(sessionMutex)` がある | 維持。PASS |
| 公開 wrapper 分離 | ヘッダに `bool loadLearnedStateUnlocked(const juce::File& file);` がある | 1 引数版を残すため PASS |
| N-12 の slice 長 4000 | `resetLearningSession` の定義から 4000 バイトを走査 | **要確認**。第 6 版は検査が増えるため、`loadLearnedStateUnlocked` の呼び出しが 4000 バイト以内に収まるよう実装時に確認する。超える場合は slice 長の変更が必要（C09S-1〜C09S-6 の受入れ範囲は不変） |

`sampleRateHz` だけ accessor を置く理由は、`precomputeMaskingThresholds()` が
学習ワーカーの `sessionMutex` 非保持文脈から呼ばれるためである
（`NoiseShaperLearner.cpp:1422`）。ここだけはロック付き accessor が要る。

**デッドロック禁止（重要）**: `std::mutex` は非再帰である。`sessionMutex` を
保持している関数から `currentSessionSampleRate()` を呼ぶと自己デッドロックする。
C09S-7 の実装では次の 4 箇所が `sessionMutex` 保持中であり、いずれも
`currentSession_.signature` を直読みする。

| 関数 | 保持 | 直読みするフィールド |
|---|---|---|
| `resetLearningSession()` | **内部で取得** | ローカルの `normalized`（`currentSession_` は `Initializing` 中なので読まない） |
| `loadLearnedStateUnlocked(file, target)` | 呼び出し側が保持 | 引数 `target`。`currentSession_` を読まない |
| `loadLearnedStateUnlocked(file)`（1 引数版） | 保持 | `currentSession_.lifecycle` と `.signature`（`Active` のときだけ） |
| `captureLearnedStateSnapshot()` | 保持 | `currentSession_` の 4 要素（`Active` のときだけ） |
| `tryApplyRollbackSnapshot()` | 保持 | `currentSession_` の `lifecycle` と 4 要素 |

第 6 版で `resetLearningSession()` と 2 引数版 `loadLearnedStateUnlocked()` は
`currentSession_` を読まない形に変わった。これにより、`Initializing`（全 0）を
「現在のセッション」として誤って使う経路がなくなる。

`captureLearnedStateSnapshot()` は `lifecycle == Active` でない場合、署名を
全 0 として返す。保存ジョブは `sessionId` を書かない（§6.6）ため、保存内容には
影響しない。`sampleRate` / `bitDepth` は `Active` のときだけ署名から読み、
そうでなければ現行と同じく 0 にする（保存形式は変えない）。

`currentSessionSampleRate()` を呼んでよいのは `buildTrainingSegments()` の
`:1422` だけである（`sessionMutex` 非保持）。この境界を RB-9 の構造検査に含める:
「`resetLearningSession` / `loadLearnedStateUnlocked` / `captureLearnedStateSnapshot` /
`tryApplyRollbackSnapshot` の本体に `currentSessionSampleRate()` が現れないこと」。

### 6.4 既存メンバーの扱い

| 現行メンバー | 扱い |
|---|---|
| `double sessionSampleRate` | **廃止**。`currentSession_.signature.sampleRateHz` へ統合 |
| `int sessionBitDepth` | **廃止**。同上 |
| `uint64_t currentSessionId` | **廃止**。同上 |
| `mutable std::mutex sessionMutex` | **維持**（保護対象を `currentSession_` に変更） |

### 6.5 参照箇所の監査（設計段階）

現行ソースの全参照を列挙する。実装時に再確認し、漏れが無いことを構造テストで
固定する。

| 箇所 | 現行 | 変更後 |
|---|---|---|
| `NoiseShaperLearner.cpp:1246-1248` `resetLearningSession()` | 3 メンバーへ代入 | `beginSessionSwitch()` → 検査 → `commitSessionInitialized(normalizeSessionSignature(...))`（§4.6.3） |
| `:1250` `configureEvaluationContexts()` | `sessionSampleRateVal` | `static_cast<double>(currentSession_.signature.sampleRateHz)` |
| `:1277` `getAdaptiveCoefficientsForSampleRateAndBitDepth()` | メンバー 2 つ | `currentSession_.signature.sampleRateHz` と `.bitDepth` の**直読み**。ロック付き accessor を呼ばない（`sessionMutex` 保持中のため） |
| `:1422` `precomputeMaskingThresholds()` | `currentSessionSampleRate()` | 変更なし（accessor の中身が変わる） |
| `:1596-1610` `captureLearnedStateSnapshot()` | メンバー 3 つ | `currentSession_` から 4 要素をコピー（`Active` のときだけ） |
| `:1624-1658` `loadLearnedStateUnlocked()` | `sessionSampleRate` / `sessionBitDepth` と比較 | **引数 `target` の署名**と比較（`double` へ変換して `> 0.1` 判定は維持）。`currentSession_` を読まない（`Initializing` 中は全 0 のため） |
| `:1658` 比較の丸め | `std::abs(saved - sessionSampleRate) > 0.1` | `std::abs(saved - static_cast<double>(target.sampleRateHz)) > 0.1`（同値） |
| `:1616-1622` `loadLearnedState()` wrapper | `loadLearnedStateUnlocked(file)` | 保存済み State 単体の読み込みなので、`currentSession_.lifecycle == Active` のときだけ `target = currentSession_.signature` を渡す。`Active` でなければ読み込まない（false を返す） |
| `workerThreadMain` `:805` / `:967` | `SessionSignature` を受けて `resetLearningSession` へ渡す | `SignatureCaptureResult` をそのまま `resetLearningSession` へ渡す（シグネチャが変わる） |
| `:1211-1288` `resetLearningSession()` の resume 読み込み | bank の有効性を検査しない | bank が `[0,180)` のときだけ resume 読み込み（§6.2.2） |

`adaptiveCoeffBankIndex` は正本に含めることで、`resetLearningSession()` の
fallback 計算と snapshot の照合が同じ値を使う。

**第 4 版で追加した監査（複合バンク番号の伝播）**: `adaptiveCoeffBankIndex` を
正本へ入れると、次の 3 経路が同じ複合番号を参照することを確認する必要がある。

| 経路 | 現行 | 変更後 |
|---|---|---|
| `captureSessionSignature()` `:1197-1208` | `currentAdaptiveCoeffBankIndex`（複合）をそのまま読む | 変更なし。複合番号のまま正本へ入る |
| `resetLearningSession()` `:1262` / `:1270` | `engine.getAdaptiveNoiseShaperState(session.adaptiveCoeffBankIndex, ...)`（複合） | **bank が `[0,180)` のときだけ呼ぶ**。範囲外なら resume をスキップして初期係数へ（§6.2.2）。`getAdaptiveCoeffBankForIndex` の clamp に頼らない |
| `resetLearningSession()` `:1234` の sample rate fallback | `getAdaptiveSampleRateBankHz(session.adaptiveCoeffBankIndex)`（**複合番号を渡している**。内部 clamp で 768000 Hz になる潜在不具合） | 成分分解して `srBank` を渡す（§6.2 規則 2）。**ここが第 4 版の実質的な挙動修正点** |

2 番目と 3 番目は第 3 版まで見落としていた既存の不整合である。`sampleRateHz > 0` の
通常経路では fallback に入らないため実害は出ていないが、`sampleRateHz <= 0` の
ブロック（DSP 未確定）では誤った 768000 Hz が学習レートになる。C09S-7 の
正規化一元化で同時に直す。**この修正は fallback 経路のみで、通常経路の値は
変えない**（RB-14 で固定）。

### 6.6 保存形式への影響

**なし**。`learned_state.xml` の属性名・型・値は変更しない。

- `sampleRate` は `static_cast<double>(sig.sampleRateHz)` を書く。現行の
  `sessionSampleRate` は `static_cast<double>(session.sampleRateHz)`（fallback 時は
  整数 Hz の bank 値）であり、値は一致する。
- `bitDepth` は `sig.bitDepth` を書く。現行の `sessionBitDepth` と同値。
- `sessionId` は **保存しない**（保存形式を変えない）。C09S-4（案 A）の
  「古い保存 Snapshot の許容」も変更しない。

### 6.7 実装時の追加確認（RB ID ではない）

1. `captureLearnedStateSnapshot()` の `sampleRate` / `bitDepth` が、統合前と
   同一の値になること（XML の byte 比較ではなく属性値の比較）。
2. `loadLearnedStateUnlocked()` の不一致判定が、統合前と同じ閾値
   （`> 0.1`）で同じ結果になること。
3. 正規化規則が 1 か所だけであること（構造テスト: 正規化関数以外に
   `getAdaptiveSampleRateBankHz` / `kAdaptiveBitDepthValues` の直接参照が無い）。
4. `adaptiveCoeffBankIndex` の範囲定数が 2 か所（`AudioEngine.h` の
   `kNumAdaptiveCoeffBanks` と `RollbackSessionMatch.h` の
   `kRollbackCoeffBankCount`）だけであり、両者が 180 で一致すること（RB-13）。
5. `adaptiveCoeffBankIndex` を `kAdaptiveNoiseShaperSampleRateBankCount` と
   比較している箇所が、C09S-7 で追加したコードに無いこと。
   `AudioEngine.Learning.cpp` の既存比較（サンプルレートバンクの clamp）は
   そのまま残る（別の意味で正しい）。混同していないことを grep で確認する。
6. `normalizeSessionSignature()` が `adaptiveCoeffBankIndex` を書き換えないこと
   （RB-11 の戻り値検査）。
7. **代表値テーブルと bitDepth 規則が現行と一致すること（第 5 版で追加）**。
   `RollbackSessionMatch.h` に複製する 10 個の Hz（44100〜768000）が
   `AudioEngine.Learning.cpp:286-290` の
   `kAdaptiveSupportedSampleRatesHz_helpers` と一致し、
   `nearestBankOf()` の同距離規則が `resolveAdaptiveCoeffBankIndex()` の
   `<` 比較（小さい bank が残る）と一致することを、実装時に 1 行ずつ突き合わせる。
   bitDepth 規則も `getAdaptiveBitDepthIndex()`（`:379-384`）と一致させる。
8. **書き込み順が変わっていないこと（第 5 版で追加）**。
   `currentSampleRate` / `ditherBitDepth` の書き込み後に
   `selectAdaptiveCoeffBankForCurrentSettings()` が呼ばれる順序
   （`PrepareToPlay.cpp:153` → `:199`、`Parameters.cpp:425` → `:432`）が
   維持されていること。この順序が §4.5.3 の論証の前提である。
9. **`captureSessionSignature()` の呼び出し元が音声スレッドに無いこと
   （第 5 版で追加）**。実測では `workerThreadMain` の 2 箇所（`:805`、`:967`）
   のみ。RT スレッドから呼ばれるようになると、再取得ループが RT を圧迫する。
10. **`resetLearningSession()` が `sessionMutex` を全区間で保持すること
    （第 6 版で追加）**。`beginSessionSwitch()` から `commitSessionInitialized()`
    または `abortSessionInitialization()` まで、同じ臨界区間であること。
    これが崩れると `Initializing` が他スレッドから観測可能になり、
    §9.10.5 の「初期化中の rollback は存在しない」という保証が失われる。
    RB-26 の構造検査で固定する。
11. **`captureLearnedStateSnapshot()` の `isValid` 条件（第 6 版で追加）**。
    署名の `sessionId != 0` かつ `lifecycle == Active` のときだけ
    `isValid = true` にする。`sessionId == 0` の snapshot を公開しない。
12. **`C09S7RollbackTestAccess::setLifecycle()` がテスト TU にだけ定義されて
    いること（第 6 版で追加）**。製品 TU に定義が無ければリンクも通らない。
    RB-31 の構造検査に含める。
13. **`SessionInitRetryPolicy.h` が純粋であること（第 6 版で追加）**。
    `<cstdint>` と `RollbackSessionMatch.h` 以外を include しない。
    時計・スレッド・atomic を持たない。時間は `std::uint64_t` の ms で受け取る。
    RB-33 / RB-34 が値を固定する。
14. **`waitForRetryOrStop()` が RT スレッドから呼ばれないこと（第 6 版で追加）**。
    学習ワーカーの再試行待機だけで使う。音声スレッドから呼ばれる経路を
    作らない（`grep` で呼び出し元を確認する）。
15. **`MultiStartGate.h` が純粋であること（第 6 版の第 2 次改訂で追加）**。
    `constexpr` 関数 1 つと構造体 1 つだけ。include を持たない。
    時計・スレッド・atomic を持たない。`multiStartPending` と
    `activeSession` の有無だけを受け取る。RB-36 が値を固定する。
16. **`decideMultiStartRun()` の戻り値を使い忘れないこと（第 6 版の第 2 次改訂）**。
    ワーカーは `ms.shouldRun` で実行し、`multiStartPending = ms.nextPending;` を
    必ず代入する。代入を忘れると pending が false にならず、毎周実行対象になる。
    RB-32 A-6 と RB-36 の段階 4〜5 で固定する。

### 6.8 使用しない型・API（第 4 版）

| 項目 | 判断 |
|---|---|
| `currentSessionBitDepth()` | 追加しない。参照 3 箇所はいずれも `sessionMutex` 保持中で、正本のフィールドを直読みできる（§6.3） |
| `sessionMutexHookForTest_` | 追加しない（C09S7-10 不承認）。コンパイル時シームへ変更（§5.4） |
| `captureRollbackSessionKey()` | 追加しない。`LearnedStateSnapshot` に `adaptiveCoeffBankIndex` を追加して 1 回の取得にまとめる（§7.4） |

### 6.9 定数一致の `static_assert`（第 5 版で採用）

**採用する。** ただし値の一致だけを保証し、署名の内部整合性は保証しない。
役割を RB-13 と分担する。

#### 6.9.1 宣言位置（実測）

`kNumAdaptiveCoeffBanks` は `src/audioengine/AudioEngine.h:18-21` にあり、
**グローバル名前空間**の `static constexpr int` である（`class AudioEngine` は
同ファイル 615 行目から始まるため、クラスメンバーではない）。

```cpp
// AudioEngine.h:9-21（実測）
static constexpr int kAdaptiveNoiseShaperOrder = 9;
static constexpr int kAdaptiveNoiseShaperSampleRateBankCount = 10;
static constexpr int kAdaptiveBitDepthCount = 3;
inline constexpr int kAdaptiveBitDepthValues[kAdaptiveBitDepthCount] = {16, 24, 32};
static constexpr int kLearningModeCount = 6;

static constexpr int kNumAdaptiveCoeffBanks =
    kAdaptiveNoiseShaperSampleRateBankCount
    * kAdaptiveBitDepthCount
    * kLearningModeCount;
```

**`AudioEngine::kNumAdaptiveCoeffBanks` という修飾名は存在しない。** 設計・実装で
この qualified name を書いてはならない（コンパイルエラーになる）。

#### 6.9.2 配置

`RollbackSessionMatch.h` は `AudioEngine.h` を include しない（RT 依存を持ち込まない）。
したがって `static_assert` は **`AudioEngine.h` を include している TU** に置く。
採用するのは `src/NoiseShaperLearner.cpp`（`AudioEngine.h` を include 済み、
実測 `:3`）である。

```cpp
// src/NoiseShaperLearner.cpp（include 群の直後）
#include "audioengine/RollbackSessionMatch.h"
#include "AudioEngine.h"

// ★ C09S-7: 純粋ヘッダの定数が AudioEngine.h の実定数と一致することを固定する。
//   RollbackSessionMatch.h は RT 依存を避けるため AudioEngine.h を include しない。
//   値が食い違ったらコンパイル時に落とす（RB-13 の実行を待たない）。
static_assert(kRollbackCoeffBankCount == kNumAdaptiveCoeffBanks,
              "C09S-7: kRollbackCoeffBankCount must equal kNumAdaptiveCoeffBanks");
static_assert(kRollbackSampleRateBankCount == kAdaptiveNoiseShaperSampleRateBankCount,
              "C09S-7: sample rate bank count mismatch");
static_assert(kRollbackBitDepthCount == kAdaptiveBitDepthCount,
              "C09S-7: bit depth count mismatch");
static_assert(kRollbackLearningModeCount == kLearningModeCount,
              "C09S-7: learning mode count mismatch");
```

#### 6.9.3 RB-13 との役割分担

| 手段 | 検出できること | 検出できないこと |
|---|---|---|
| `static_assert`（コンパイル時） | 定数値の不一致。ビルドすれば必ず検査される | 署名の内部整合性、実際の bank 選択規則との一致 |
| RB-13（構造テスト） | `AudioEngine.h` と純粋ヘッダの**両方に定数が存在する**こと、`#if` ガードの内側にあること、`std::function` メンバーが無いこと | 値の一致（テキスト比較では数式の評価結果を保証できない） |
| RB-10〜RB-12 / RB-15〜RB-20（純粋関数テスト） | 判定ロジックが仕様どおりであること | 定数のずれ（テスト側も同じ定数を使うため） |

3 つは重複ではなく**層が違う**。`static_assert` は「ビルドしただけで落ちる」
最も早い検出点であり、RB-13 は「定数が両方に存在し、片方が消えていないこと」を
固定する。両方必要である。

#### 6.9.4 採用しなかった代替案

| 案 | 不採用の理由 |
|---|---|
| `RollbackSessionMatch.h` が `AudioEngine.h` を include する | RT 経路のヘッダに `AudioEngine.h`（JUCE・多数の依存）を持ち込む。`<cstdint>` のみという既存方針を壊す |
| 純粋ヘッダに定数を置かず、呼び出し側が値を渡す | `evaluateRollbackSessionMatch()` の引数が増え、純粋関数の責務がぼやける。テストも定数を渡す必要が生じる |
| 定数を 1 か所（`AudioEngine.h`）に統合し、純粋ヘッダはそれを参照 | include できない以上不可能。`static_assert` が最善の妥協 |

## 7. AudioEngine 側 snapshot の保護（必須条件）

### 7.1 型

```cpp
struct LearnerStateSnapshot
{
    convo::NoiseShaperLearnerState state;
    // ★ C09S-7: 4 要素のセッション識別情報。
    std::uint64_t sessionId{0};
    int sampleRateHz{0};
    int bitDepth{0};
    int adaptiveCoeffBankIndex{0};
    uint64_t timestampUs{0};
    uint64_t publicationSequence{0};
    bool isValid{false};
};

std::mutex learnerSnapshotMutex_;              // 新規
LearnerStateSnapshot lastKnownGoodNoiseShaper_; // mutex が保護
```

`learnerSnapshotMutex_` は `lastKnownGoodNoiseShaper_` だけを保護する。
他のメンバーをこの mutex の内側で触らない。

`AudioEngine.h` は `NoiseShaperLearner.h` を include しない（実測: 前方宣言と
`std::unique_ptr<NoiseShaperLearner>` のみ）。したがって
`LearnerStateSnapshot` が `RollbackSessionKey` を直接持つには
`RollbackSessionMatch.h` を include する必要がある。同ヘッダは
`<cstdint>` のみなので、`AudioEngine.h` の依存を重くしない。

代替案として 4 要素を素の `uint64_t` / `int` で `LearnerStateSnapshot` に
直接置き、`toRollbackSessionKey()` で詰め替える形でもよい。実装時は
「`AudioEngine.h` の include を増やさない」方を優先する。どちらでも
`evaluateRollbackSessionMatch()` の入力は同じ値になる。

### 7.2 ロック規則（双方向の禁止）

- **AudioEngine 側 snapshot mutex を保持したまま Learner の API を呼ばない。**
- 取得側（producer）: Learner から State と 4 要素を取得し終えてから、
  `learnerSnapshotMutex_` を取って snapshot 全体を 1 単位で公開する。
- 適用側（consumer）: `learnerSnapshotMutex_` の下で snapshot 全体をローカルへ
  コピーし、mutex を解放してから `tryApplyRollbackSnapshot()` を呼ぶ。
- 逆方向（Learner の mutex 保持中に AudioEngine 側 mutex を取る）経路を作らない。

### 7.2.1 mutex の全数と取得順序（第 4 版で追加・実測）

C09S-7 が関与する mutex は 4 つである。実測した取得関係をすべて挙げる。

| mutex | 所有 | C09S-7 での役割 |
|---|---|---|
| `NoiseShaperLearner::sessionMutex` | Learner | 正本 4 要素の保護、照合と適用の一体化 |
| `NoiseShaperLearner::optimizerMutex` | Learner | `getState()` / `setState()` の保護（既存） |
| `AudioEngine::learnerSnapshotMutex_` | AudioEngine | `lastKnownGoodNoiseShaper_` 全体の保護（新規） |
| `AdaptiveCoeffBankSlot::stateMutex` | AudioEngine | bank ごとの State（既存） |

取得順序（矢印は「保持したまま次を取る」）:

| 経路 | 順序 | 実測 |
|---|---|---|
| `tryApplyRollbackSnapshot()` | `sessionMutex` → `optimizerMutex` | `setState()` が `optimizerMutex` を取る（`NoiseShaperLearner.cpp:431`） |
| `resetLearningSession()` | `sessionMutex` → `optimizerMutex` | 同（`:1264` の `setState`） |
| `resetLearningSession()` の resume 読み込み | `sessionMutex` → `bank.stateMutex` | `getAdaptiveNoiseShaperState()` が `bank.stateMutex` を取る（`AudioEngine.Learning.cpp:655`） |
| `captureLearnedStateSnapshot()` | `sessionMutex` → `optimizerMutex` | `getState()`（`:1603`） |
| `notifyHealthyPublication()` | なし → `learnerSnapshotMutex_` | Learner 取得は mutex 非保持（§7.4） |
| `applyLearnerRollbackFromSnapshot()` | `learnerSnapshotMutex_` のみ | 解放後に `tryApplyRollbackSnapshot()` |

**循環が無いことの根拠**:

1. `learnerSnapshotMutex_` は他の mutex と**入れ子にならない**。producer は
   Learner 取得を終えてから取り、consumer は解放してから Learner を呼ぶ。
   したがって `learnerSnapshotMutex_` を含む循環は構成できない。
2. `sessionMutex → optimizerMutex` と `sessionMutex → bank.stateMutex` は
   どちらも `sessionMutex` が先である。逆方向（`optimizerMutex` 保持中に
   `sessionMutex`、または `bank.stateMutex` 保持中に `sessionMutex`）の経路は
   実測で存在しない。`getState()` / `setState()` は `sessionMutex` を取らず、
   `getAdaptiveNoiseShaperState()` / `setAdaptiveNoiseShaperState()` は
   Learner を呼ばない。
3. `optimizerMutex` と `bank.stateMutex` の間に取得関係は無い。

C09S-7 で追加する経路は 1 と 2 の範囲に収まり、新しい入れ子を作らない。
この表を実装時に再測し、RB-9 / RB-13 の構造検査に
「`applyLearnerRollbackFromSnapshot` の本体で `tryApplyRollbackSnapshot` が
`learnerSnapshotMutex_` のスコープ外にあること」を含める。

この規則により、ロック順序は常に
`sessionMutex → optimizerMutex`（および `sessionMutex → bank.stateMutex`）と
`learnerSnapshotMutex_`（独立）になり、循環待ちが生じない。

### 7.3 適用処理の切り出し

Timer の `Restore` から呼ぶ処理を 1 つの private メソッドにまとめ、
`executeRecoveryAction()` はそれを呼ぶだけにする（テスト可能性のため）。

```cpp
// AudioEngine private
void applyLearnerRollbackFromSnapshot() noexcept;   // Timer Restore から呼ぶ
```

処理:

1. `learnerSnapshotMutex_` を取り、`lastKnownGoodNoiseShaper_` 全体をローカルへ
   コピーする。`isValid == false` なら何もせず戻る。
2. mutex を解放する。
3. `noiseShaperLearner` が非 null なら
   `tryApplyRollbackSnapshot(local.state, toRollbackSessionKey(local))` を呼ぶ。
4. 結果が `Match` 以外なら §8 の制限付きログを出す。

`executeRecoveryAction(RecoveryAction::Restore)` の Learner 部分は
`applyLearnerRollbackFromSnapshot();` の 1 行になる。

### 7.4 producer 側

#### 7.4.1 呼び出し位置

`RuntimePublicationOrchestrator::onPublishCommitted()` から
`notifyHealthyPublication(publishedSequence)` を 1 回呼ぶ。
`executePublish` の `committed` が真の分岐の中だけであり、
偽の分岐（`onPublishCommitFailed`）からは呼ばない（§19.2）。

Bootstrap publish（`AudioEngine::initialize()`）からは呼ばない（§19.4）。

#### 7.4.2 実行主体

`notifyHealthyPublication` は Snapshot を取得しない。
単一スロット（`HealthyPublicationSlot`）に sequence を記録するだけであり、
メモリ確保も I/O も行わない。ロックは 1 個（slot の `mutex_`）だけを取り、
「停止中なら拒否」と「後退していなければ記録」を同じ臨界区間で行う。
入口で `sessionId` や `isRunning()` を見ない。判定は worker が行う。

呼び出しは `pipeline->slot().request(seq)` とする（`HealthySnapshotPipeline` に
forwarder は置かない）。`healthySnapshotPipeline_` は
`std::atomic<std::shared_ptr<...>>` であり、`load()` でコピーを取る。

**遅延の意味**: 50 ms は **worker のポーリング待機周期** である。
「要求から Snapshot 取得までの上限」ではない。取得処理（`T_fetch`）中に届いた
要求は最新 1 個に coalesce され、次の周回で処理される。したがって遅延は
最大で `2 × T_fetch + 50 ms` になり得る。取得処理の時間に上限は置かない
（`sessionMutex` の保持に XML I/O が含まれ得るため）。

Snapshot の取得は `HealthySnapshotWorker`（専用の NonRT スレッド 1 本）が行う。
CoordinatorLoop と Message Thread のどちらも停止させない（§19.3）。

**停止との競合**: 受付と停止の線形化点は slot の `mutex_` 1 か所である。
停止完了後に `latest_ != 0` になる経路は無い（§4.3 の R1〜R5 / S1〜S4）。

#### 7.4.3 取得順序（段階10 r2 で変更）

worker は次の順で処理する。

1. `learnerSnapshotMutex_` を**取らずに** `isSnapshotSourceLive()` を読む
   （atomic 2 個。§7.4.4）。
2. 生きているときだけ `captureLearnedStateSnapshot()` を呼ぶ。
   `sessionMutex` → `optimizerMutex` の順は既存のまま。**この取得は
   `learnerSnapshotMutex_` の外である。**
3. 取得後に `isSnapshotSourceLive()` を読み直す。取得中に停止が始まっていれば、
   取得した値は「停止前の世代」であり公開しない（空へ落とす）。
4. `learnerSnapshotMutex_` を取る（**ここが公開の線形化点**）。取得は既に終わっており、
   この区間で `sessionMutex`・`optimizerMutex`・I/O を待たない。
5. **その内側で** epoch を読み直し、取得開始時の値と一致することを確認する。
6. **その内側で** `healthySnapshotWorkerId_` と自分の `WorkerId` の一致を確認する。
7. **その内側で** 公開条件（停止の開始を含む）を再確認し、満たさなければ空へ落とす。
8. **同じ区間で** 4 要素・state・`isValid` を書く。
9. `publicationSequence` が後退する場合は書かない。

**なぜ取得を外へ出すか**（是正 #2）: r1 は `learnerSnapshotMutex_` を保持したまま
`captureLearnedStateSnapshot()` を呼んでいた。取得は `sessionMutex` を取り、状況により
XML parse I/O の影響を受ける。Message Thread が同じ mutex を取る経路
（`snapshotView()` / `applyLearnerRollbackFromSnapshot()`）は、その間ずっと待つ。

**epoch の確認と書き込みを同じ臨界区間に入れる**（段階10 の変更）。
段階9 r2.2 は「取得の前後で epoch を 2 回読む」形であり、2 回目の確認と
書き込みの間に shutdown が入れた（§19.11）。

**ロック順序**は `learnerSnapshotMutex_` → Learner のセッションロックに固定する。
取得を外へ出したため、本関数が 3 番目を `learnerSnapshotMutex_` の内側で取ることは
無い（入れ子は 1 段だけ）。shutdown はこの 2 つを取らない（§19.12）。

#### 7.4.4 isValid の条件（段階10 r2 で変更）

`isValid = (snapshot.sessionId != 0) && learnerRunning`。
`learnerRunning` は公開の臨界区間で読み直した `isSnapshotSourceLive()` である。

- `sessionId == 0` または `learnerRunning == false` のときも **書き込む**
  （旧 Snapshot を残さない。§19.5）。空へ落とした場合も同じ経路で書くため、
  `sessionId == 0` / `state == {}` / `isValid == false` が同時に成立する。
- **`lifecycle` を条件にしない。** 現行 `stopLearning()` は
  `currentSession_.lifecycle` を変えないため、`lifecycle == Active` を valid の
  根拠にすると、停止後の通常 publish で古い valid を再公開する
  （§19.11 の V2）。
- **`isRunning()` だけを条件にしない。** `isRunning()` は
  `progress.status == Running || WaitingForAudio` であり、`stopLearning()` は
  最初に `workerState = Stopping` を publish し、`join` の後に
  `progress.status = Idle` を publish する。したがって **join 中は
  `isRunning()` が true のまま**であり、r1 の条件では停止開始後に取得した
  Snapshot を valid として公開し得た（是正 #3）。
- `isSnapshotSourceLive()` は `workerState == Stopping` を false とし、
  さらに `isRunning()` との論理積を取る。停止の「開始」と「完了」の両方で false に
  なる。`Starting` は除外しない（r2.3 の valid 契約を変えない）。

4 つのケース（V1〜V4）と追加の V5 は §19.11 に固定した。
r2 は V2 を「停止開始中」と「停止完了後」に分け、取得中に停止が始まる
R2-6 を加えた。

#### 7.4.4.1 Session run 世代の照合（段階10 r3 で追加）

r2 の公開条件（epoch・`WorkerId`・`isSnapshotSourceLive()`）は「その時点で
学習が走っているか」しか見ない。**停止を挟まずに Session だけが差し替わる経路**
（`resetLearningSession()` / `beginSessionSwitch()` の直後に、新しい Session が
`WaitingForAudio` で live のままになる）では、3 条件がすべて成立し、旧 Session の
capture が新 Session の Snapshot として公開され得る。Owner が示した再現手順は
「capture A → 公開前に Session B 開始 → B が Starting/WaitingForAudio →
A の capture が live 判定を通過して公開される」である。

これを **Session run 世代**で閉じる。

- `NoiseShaperLearner` に `std::atomic<std::uint64_t> sessionRunGeneration_` を持つ。
  加算は **`startLearning()` / `stopLearning()` / `beginSessionSwitch()` の 3 か所だけ**。
  - `startLearning()`: `pendingResume` を書いた直後（`progress.status` を
    `WaitingForAudio` にする前）。この時点より前の capture は新 run のものではない。
  - `stopLearning()`: `workerState = Stopping` を書く前。停止開始後の公開を、
    live 判定に頼らず世代でも弾く（二重防御）。
  - `beginSessionSwitch()`: `sessionMutex` の内側。capture も `sessionMutex` の
    内側で世代を読むため、Session 切替と capture はこの mutex で直列化される。
- `captureLearnedStateSnapshot()` は `sessionMutex` を取った直後、**状態を読む前**に
  世代を読み、`LearnedStateSnapshot::sessionGeneration` に記録する。状態を読んだ後に
  読むと、停止後の世代を拾って停止前の状態を「現在」と誤認する余地が残る。
- `publishHealthySnapshot()` は `learnerSnapshotMutex_` の内側（epoch・`WorkerId` の
  確認後、live の再確認前）で `learner->sessionRunGeneration()` と比較し、
  不一致なら Snapshot を空へ落とす。**`sessionMutex` は取らない**（atomic 1 個の
  読み）。したがってロック順序 `learnerSnapshotMutex_` → Learner のセッションロック
  は変わらず、入れ子も増えない。
- `sessionGeneration` は XML に書かない（保存形式を変えない。§10.2）。
- `Starting` を一律に拒否しない契約は変えない。`isSnapshotSourceLive()` は
  `Starting` を除外しない。世代は「capture した run と同じか」だけを見る。

`currentSession_.generation`（E8 の観測ログ用、`sessionMutex` 保護）とは別物である。
`currentSession_.generation` は `begin/commit/abort` で進むが、`startLearning()` /
`stopLearning()` では進まないため、run の同一性の判定には使えない。

#### 7.4.5 上書き防止

公開時に、既存の `publicationSequence` と比較して
**後退する場合は書かない**（二重防御。worker の単調フィルタが一次防御）。
比較は `cur == 0 || isAfter(seq, cur)` で行う。`0` は「まだ記録が無い」を表す。

#### 7.4.6 停止と寿命

停止は `slot().stopAccepting()` → epoch の前進 → `supervisor.stopAndWait(id, 2000)`
→ `HealthySnapshotPipeline::detach()` → `supervisor.reapCompleted()` の順に行う。
`stopThread` は使わない（timeout 超過時に強制終了するため。§19.3）。

- **停止対象は `WorkerId` で一意に指定する。** 「今いる worker」を止める形にしない。
- **timeout は終了確認まで保持する。** false は「終了しなかった」であり、
  entry を破棄する理由にしない。
- worker は `AudioEngine&` を持たず、`shared_ptr<HealthySnapshotPipeline>` を持つ。
- `detach()` が戻れば engine は依存対象を破棄できる。`waitForThreadToExit` が
  false でも破棄を延期しない。
- **`shutdownHealthySnapshotPipeline()` の全体に上限を置かない。** T2（worker 1 本の
  待ち、2000 ms + 観測粒度）以外に、T3（`detach()`、上限なし）を含むためである
  （§19.12）。

## 8. 不一致時の処理

- 4 要素のいずれかが不一致、または無効条件に該当する場合は **rollback を拒否**する。
- 拒否時に State を部分適用しない。最適化状態・係数・progress のいずれも
  書き換えない。
- 現在のセッション識別情報を書き換えない（`currentSession_` を
  snapshot の値で上書きしない）。
- `diagLog` で診断情報を 1 行記録する。内容は
  `[RECOVERY] Learner rollback rejected: reason=<enum> snapshotSession=<id>/<hz>/<bits>/<bank> currentSession=<id>/<hz>/<bits>/<bank>`
  の形式とし、数値は 10 進で出す。
- **ログ頻度を制限する。** 同一 Recovery 世代（`m_restoreGeneration_`）かつ
  同一 reason では 1 回だけ出す。実装は次の 2 つのメンバーで行う。
  - `std::uint64_t learnerRollbackLoggedGeneration_{0};`
  - `RollbackMatchResult learnerRollbackLoggedReason_{Match};`
  これらは `learnerSnapshotMutex_` の下で読み書きする（snapshot と同時に
  更新される小さな状態であり、別 mutex を増やさない）。

- `m_restoreGeneration_` の取得は `convo::consumeAtomic(m_restoreGeneration_,
  std::memory_order_acquire)` で行う（C09S7-12 で承認）。実測で
  `m_restoreGeneration_` は `std::atomic<uint64_t>`（`AudioEngine.h:6875`）であり、
  `AudioEngine.Timer.cpp:2607` の `++m_restoreGeneration_`（read-modify-write）と
  `AudioEngine.CtorDtor.cpp:133` の acquire 読みと並走する。既存と同じ
  accessor（`consumeAtomic`）を使い、生の `operator++` 以外の新しい触り方を
  導入しない。
- 判定と記録は `learnerSnapshotMutex_` の同一臨界区間で行う。
  `m_restoreGeneration_` の読み → 比較 → 記録が分離すると、同じ世代で
  2 回出る競合が残る。

### 8.1 ログの例

```
[RECOVERY] Learner rollback rejected: reason=Mismatch snapshotSession=42/48000/24/24 currentSession=43/48000/24/24
[RECOVERY] Learner rollback rejected: reason=InvalidSnapshotSession snapshotSession=0/0/0/0 currentSession=43/48000/24/24
```

`reason` は `RollbackMatchResult` の列挙子名を文字列化する
（`Match` は拒否ではないので出ない）。`snapshotSession` / `currentSession` の
4 値は `sessionId/sampleRateHz/bitDepth/adaptiveCoeffBankIndex` の順である。

## 9. テスト仕様（RB-1〜RB-58）

既存の N-1〜N-13 と番号を衝突させない。rollback 専用に **RB-1〜RB-9** を
割り当て、第 4 版で境界値・fallback・フック検査の **RB-10〜RB-14**、
第 5 版で内部整合性・取得整合性・定数一致の **RB-15〜RB-23** を追加した。
第 6 版で問題 A / B / C に対応する **RB-24〜RB-39** を追加し、第 6 次改訂で
**RB-40 / RB-41**、第 8 次改訂で **RB-42 / RB-43** を追加する（`N-14` / `N-15` は
C09S-4 の案 B 用の予約であり使わない）。

RB-1〜RB-23 は**削除も改番もしない**。履歴として保持する。第 6 版で記述を
更新するのは RB-22 だけで、期待値は変えない（§9.7.2 に理由を書く）。

**第 6 版・第 6 次改訂で追加する RB の一覧**（詳細と実行手順は `C09S7-test-spec.md`）:

| ID | 問題 | 検証内容 | 種別 |
|---|---|---|---|
| RB-24 | A | `Unstable` を初期化拒否へ伝播させ、正規化・係数計算・`configureEvaluationContexts` を呼ばない | runtime |
| RB-25 | A / B | セッション B の初期化失敗（レート不明）後に A の署名が残らず、A の snapshot が拒否される | runtime |
| RB-26 | B | 非 `Active`（`Initializing` / `Failed` / `Empty`）のいずれでも rollback が `InvalidCurrentSession` で拒否される | runtime（状態を直接設定） |
| RB-27 | B | `Initializing` / `Failed` / `Empty` のすべてで `signature` が全 0 である | runtime |
| RB-28 | C | 1 回目の読みの後・2 回目の読みの前で bitDepth を書き換え、`Captured` だが不整合な署名を `Active` にしない | runtime（フックで固定） |
| RB-29 | A / C | `Unstable` の `signature` を読まない契約と、取得段階フックの順序 | runtime + 構造 |
| RB-30 | A / B | `Active` の署名が `isConsistentSessionKey()` を満たす（不整合なら `Failed`） | runtime |
| RB-31 | C | テスト用フックが製品ターゲットに存在しない（`onSignatureCaptureStage` / `onSessionLifecycleChanged` を含む） | 構造 |
| RB-32 | A / B | 初回・再初期化の失敗時に学習処理へ進まない（経路別） | 構造 |
| RB-33 | A / B | 再試行ゲートの判定（条件変化・バックオフ満了・sessionId 無視）。連続シーケンスは RB-37 | pure |
| RB-34 | A / B | バックオフの間隔（250 ms〜5 s）とリセット条件 | pure |
| RB-35 | A / B | バックオフ待機中でも停止要求で中断する | runtime |
| RB-36 | A / B | Multi-start の実行可否と `multiStartPending` の遷移 | pure |
| RB-37 | A / B | `Unstable` / `Captured` の連続シーケンスで状態が引き継がれる | pure |
| RB-38 | A / B | 待機中に条件変化を監視しない（次のゲート評価まで待つ） | pure + 構造 |
| RB-39 | A / B | 失敗系列の再試行で `resume` が維持される | pure |
| RB-40 | B | HardReset の `sessionId = 0` 互換（1 回分の開始規則）と `drainCaptureQueue()` の識別 | pure + 構造 |
| RB-41 | A | `checkedRateHz()` の境界（NaN / ±無限 / 0 以下 / `int` 範囲外） | pure |
| RB-42 | B | HardReset 後の drain wildcard を複数周維持し、セッション変更で解除する | pure + 構造 |
| RB-43 | B | 正規化済み candidate を比較と HardReset 判定で共有する（fallback 含む） | pure |

### 9.1 基本仕様（RB-1〜RB-9）

| ID | 検証内容 | 期待結果 |
|---|---|---|
| RB-1 | 有効な同一 4 要素の snapshot を適用（bank 0 / 9 / 10 / 179 の 4 ケース） | 適用成功。`applied == true`、`result == Match`。`bestCoefficients` / `bestScore` / `iteration` が snapshot の値になる |
| RB-2 | セッション A から B へ切替後に A の snapshot を適用 | 適用拒否。`applied == false`、`result == Mismatch`。B の State が変わらない |
| RB-3 | `sampleRateHz` のみ不一致 | 適用拒否（`Mismatch`） |
| RB-4 | `bitDepth` のみ不一致 | 適用拒否（`Mismatch`） |
| RB-5 | `adaptiveCoeffBankIndex` のみ不一致（両方とも有効範囲内） | 適用拒否（`Mismatch`） |
| RB-6 | snapshot 側 `sessionId == 0`（現在側は非 0） | 適用拒否（`InvalidSnapshotSession`） |
| RB-7 | snapshot 側・現在側とも `sessionId == 0` | 適用拒否（`InvalidSnapshotSession`）。0 同士を一致と認めない |
| RB-8 | `resetLearningSession()` との競合 | 両方の実行順序を deterministic に検証（§9.3） |
| RB-9 | `notifyHealthyPublication()` の src 呼び出し | 0 件を維持（§9.4） |

### 9.2 RB-2 の判別力

RB-2 は「照合が常に true の変種」で **FAIL する**ことを確認してから PASS とする。

手順:

1. `evaluateRollbackSessionMatch()` が常に `Match` を返す変種を一時適用する。
2. RB-2 を実行し、`applied == true` となり State が A の値へ書き換わることを
   記録する（FAIL）。
3. 変種を戻し、RB-2 が PASS することを記録する。
4. `src` に一時マーカーが残っていないことを確認する。

変種の適用と復元は 1 ファイル内で完結させ、実行ログとともに
`tests/C09S7-RB-evidence.md` に記録する。

RB-3〜RB-7 も同じ変種で FAIL する（`Match` を返すため）。RB-2 の記録に
代表させ、RB-3〜RB-7 は変種で全件 FAIL することを 1 回の実行で確認する。
RB-10〜RB-12（境界値）も同じ変種で FAIL する（無効値でも `Match` を返すため）。

### 9.3 RB-8 の競合テスト（両順序・deterministic）

`sleep` を使わない。§5.4 のコンパイル時シームで順序を固定する。フックは
`sessionMutex` 取得直後に呼ばれるため、フックが返るまでそのスレッドが
mutex を保持していることが保証される。

準備:

- Learner をセッション A で初期化し、A の snapshot を作る。
- フックはテスト側の `Gate`（`std::mutex` + `std::condition_variable` +
  状態フラグ）を待つ関数ポインタ。`std::atomic` で差し替える。
- **reset は実ワーカーを起動せず、テストが管理するスレッドから
  `C09S7RollbackTestAccess::resetLearningSession(learner, captured(learner, sig), resume)`
  を直接呼ぶ。** 実ワーカーを使うと、reset の呼び出し時点をテストが制御できず
  「どちらが先に mutex を取るか」を固定できない。したがって RB-8 は
  `start()` を呼ばない（ワーカースレッドを生成しない）。
- `resetLearningSession()` は内部で `loadLearnedStateUnlocked()` を呼び
  `appDataRoot()` 配下の `learned_state.xml` を読む。テストは
  `CONVOPEQ_APPDATA_DIR` を一時ディレクトリへ隔離する（`AppDataRoot.h:28`）。
  実 `%APPDATA%\ConvoPeq` を汚さない。

**パターン A（rollback が先に sessionMutex を取得）**

1. テストが適用スレッドを起動する。フックが「適用側が mutex を保持した」ことを
   記録して待機する。
2. テストが reset スレッドを起動する。reset は `sessionMutex` で待たされる。
3. テストが適用側を解放する。照合は A と一致し、適用が成功する。
4. その後 reset が走り、B へ切り替わる。
5. 検証: 適用が成功した時点のセッションは A。State は A の snapshot と一致。
   イベント順序は「apply が mutex を取得 → apply 完了 → reset が mutex を取得」。

**パターン B（reset が先に sessionMutex を取得）**

1. テストが reset スレッドを起動する。フックが「reset 側が mutex を保持した」ことを
   記録して待機する。
2. テストが適用スレッドを起動する。適用は `sessionMutex` で待たされる。
3. テストが reset を解放する。reset が B へ切り替え、`currentSession_` を
   `Active` / B にする。
4. 適用側が mutex を取得し、A の snapshot と B の現行セッションを照合して
   不一致で拒否する。
5. 検証: `applied == false`、`result == Mismatch`、B の State が変わらない。
   イベント順序は「reset が mutex を取得 → reset 完了 → apply が mutex を取得」。

両パターンとも、フックは「mutex を取得した後・照合の前」に 1 回だけ呼ばれる。
テストはフック内で待機し、相手スレッドを起動してから待機を解除する。
したがって「どちらが先に mutex を取得したか」はフックの通し番号で一意に決まり、
`sleep` もタイムアウト待ちも使わない。デッドロックを避けるため、テストの
メインスレッドはフック内で待機しない。

両パターンで次を記録する。

- mutex 取得順序（フックが記録する単調増加のシーケンス番号）
- 適用可否と `RollbackMatchResult`
- 適用後の `currentSession_`（`lifecycle` と署名。B のまま／A のまま）

「最終状態だけを確認する」テストにしない。取得順序と適用可否の関係を
アサーションで固定する。

**RB-8 が検出する具体的な失敗**:

| 失敗の型 | RB-8 でどう現れるか |
|---|---|
| 二段階方式（照合 → mutex 解放 → `setState()`） | パターン B で `reset` が照合と適用の間に割り込み、`applied == true` かつ B の State が A で上書きされる（FAIL） |
| `sessionMutex` を取らずに適用 | パターン A / B のどちらでも順序が固定できず、フックの通し番号が期待と一致しない（FAIL） |
| フックを `sessionMutex` 取得前に呼ぶ | パターン A で reset が先に mutex を取り、`applied == false` になる（FAIL） |
| フックを 2 回以上呼ぶ | 通し番号が飛び、期待する 2 件（A: apply→reset、B: reset→apply）にならない（FAIL） |

`resetLearningSession()` は `sessionMutex` 保持中に `setState()`（`optimizerMutex`）を
呼ぶ。パターン A では「apply が `sessionMutex` → `optimizerMutex` を取り、
解放後に reset が同じ順で取る」。パターン B では「reset が `sessionMutex` →
`optimizerMutex` を取り、解放後に apply が `sessionMutex` を取って照合で拒否する」。
どちらも同じ順序であり、逆順取得は発生しない。この事実も RB-8 の記録に含める。

### 9.4 RB-9 の構造テスト

`src/` 全体を走査し、次を確認する。

- `notifyHealthyPublication` の参照は、宣言 1 件・定義 1 件・
  **呼び出し 1 件**（`RuntimePublicationOrchestrator.cpp` のみ）である。
- Learner（`NoiseShaperLearner.cpp`）からは呼ばない（0 件を維持）。
- Bootstrap（`AudioEngine.Init.cpp`）からは呼ばない（0 件）。
- 引数に `worldId` を取らない（`PublicationSequenceId` である）。
- 呼び出しは commit 成立の分岐の内側にあり、失敗の分岐には無い。
- `executeRecoveryAction(RecoveryAction::Restore)` が Learner の `setState()` を
  直接呼ばず、`applyLearnerRollbackFromSnapshot()` を呼ぶ。
- `applyLearnerRollbackFromSnapshot()` が `learnerSnapshotMutex_` を解放してから
  `tryApplyRollbackSnapshot()` を呼ぶ（mutex の内側に Learner API が無い）。
- `tryApplyRollbackSnapshot()` の本体で `sessionMutex` の取得が
  `evaluateRollbackSessionMatch` と `setState` より前に現れ、両方が同じ関数本体内に
  あること（関数境界を越えて mutex を解放する二段階方式を検出する）。
- `resetLearningSession` / `loadLearnedStateUnlocked` / `captureLearnedStateSnapshot` /
  `tryApplyRollbackSnapshot` の各本体に `currentSessionSampleRate()` が
  **現れない**こと（非再帰 mutex の自己デッドロック防止。§6.3）。
- 上記はソーステキストの順序検査であり、実行時の排他を証明するものではない。
  実行時の排他は RB-8 の 2 パターンで確認する。

### 9.5 境界値仕様（RB-10〜RB-12・第 4 版で追加）

`evaluateRollbackSessionMatch()` を直接呼ぶ純粋関数テストとして実装する
（エンジンもスレッドも起動しない）。snapshot 側と current 側を同一の有効な
4 要素にそろえ、bank 番号だけを変えて判定を確認する。

| ID | `adaptiveCoeffBankIndex` | 期待結果 | 何を固定するか |
|---|---|---|---|
| RB-10 | `0`, `9`, `10`, `179` | すべて `Match` | 正常な複合バンク番号を誤って拒否しない |
| RB-11 | `180`, `181`, `1000` | `InvalidSnapshotSession` | 上限以上を無効として拒否する |
| RB-12 | `-1`, `-100` | `InvalidSnapshotSession` | 負数を無効として拒否する |

**RB-10 が第 3 版の誤りの直接の検出器である。** 第 3 版の規則
（`>= kAdaptiveNoiseShaperSampleRateBankCount` を無効）では bank 10〜179 が
`InvalidSnapshotSession` になり、RB-10 は FAIL する。第 4 版の規則で PASS する。
したがって RB-10 は「仕様の回帰テスト」として機能する。

**RB-11 / RB-12 は clamp の不在を固定する。** 正規化が bank 180 を 179 へ
clamp していたら、`evaluateRollbackSessionMatch()` には 179 が渡り `Match` に
なってしまう。RB-11 は正規化を経由した値で判定する（`normalizeSessionSignature()`
を通してから照合する）ことで、clamp の混入を検出する。

**「clamp しない」ことの直接検査**: RB-11 のケースで
`normalizeSessionSignature()` の戻り値の `adaptiveCoeffBankIndex` が
**入力と等しい**（180 のまま）ことをアサートする。179 に変わっていたら FAIL。

### 9.6 成分分解と fallback の仕様（RB-13・RB-14・第 4 版で追加）

| ID | 検証内容 | 期待結果 |
|---|---|---|
| RB-13 | フックが製品版に残らないこと | (a) `NoiseShaperLearner.h` / `.cpp` に `sessionMutexHookForTest_` と `std::function` フックが無い、(b) フック宣言が `CONVOPEQ_C09S7_ROLLBACK_TEST` の `#if` 内にある、(c) `CMakeLists.txt` でこのマクロを定義するのは `AudioEngineHarness` だけ |
| RB-14 | 複合バンク番号から導出する sample rate fallback が正しいこと | bank `0` → 44100、`9` → 44100、`10` → 44100、`17` → 44100、`18` → 48000、`19` → 48000、`179` → 768000。bank `180` / `-1` は bank を変更せず、sampleRate は実デバイスレート（`engine.getSampleRate()`）になる |

RB-14 は `normalizeSessionSignature()` を直接呼ぶ（`sessionMutex` 保持は
テスト側で行う）。成分分解の式
`srBank = bank / (kAdaptiveBitDepthCount * kLearningModeCount)` を固定する。
同じケースで、範囲外 bank のときに `getAdaptiveNoiseShaperState()` が
呼ばれないこと（§6.2.2 の resume ガード）も確認する。`C09S7RollbackTestAccess`
で bank を範囲外に設定し、`resetLearningSession()` 後に
`bestCoefficients` が初期係数のままであることを見る。

判別力を持たせるための境界の選び方:

- `bank 17` と `bank 18` の対が **除数 18 の境界**である。17 は srBank 0
  （44100）、18 は srBank 1（48000）。除数を 10 や 6 に誤る実装では
  17 が 48000 側に落ちるため FAIL する。
- `bank 9` と `bank 10` の対は **srBank が変わらない**ことを固定する。
  「10 がサンプルレート境界」という第 3 版の誤解を検出する。
- `bank 179` は最大値であることを固定する。
- `bank 180` / `-1` は、sampleRate が実デバイスレートで埋まっても
  **bank が入力のまま**であることを固定する。ここで bank が 0 や 179 に
  変わっていたら FAIL（clamp の混入）。さらに同じ key を
  `evaluateRollbackSessionMatch()` に渡して `InvalidSnapshotSession` に
  なることを固定する（不正バンクが有効扱いされない）。

### 9.7 内部整合性のテスト（RB-15〜RB-23・第 5 版で追加）

RB-1〜RB-14 は削除も改番もしない。RB-15 以降を追加する。

#### 9.7.1 内部整合性（RB-15〜RB-20）

すべて `evaluateRollbackSessionMatch()` を直接呼ぶ純粋関数テスト。
エンジンもスレッドも起動しない。

準備: 次の「正しい署名」を基準にする。

| 要素 | 値 | 備考 |
|---|---|---|
| `sessionId` | 42 | 非 0 |
| `sampleRateHz` | 48000 | srBank 1 の代表値 |
| `bitDepth` | 24 | bdIdx 1 |
| `adaptiveCoeffBankIndex` | `(1*3+1)*6+0 = 24` | srBank 1 / bdIdx 1 / mode 0 |

| ID | 入力 | 期待結果 | 何を固定するか |
|---|---|---|---|
| RB-15 | snapshot の `sampleRateHz` だけ 44100 に変える（bank 24 の srBank は 1 = 48000） | `InvalidSnapshotSession` | snapshot 側の sampleRate ⇔ srBank 不整合 |
| RB-16 | current の `sampleRateHz` だけ 44100 に変える（snapshot は正しい） | `InvalidCurrentSession` | current 側の同不整合。両側が同じでも別々に検査される |
| RB-17 | snapshot の `bitDepth` だけ 32 に変える（bank 24 の bdIdx は 1 = 24 bit） | `InvalidSnapshotSession` | snapshot 側の bitDepth ⇔ bdIdx 不整合 |
| RB-18 | current の `bitDepth` だけ 32 に変える | `InvalidCurrentSession` | current 側の同不整合 |
| RB-19 | **snapshot と current の両方**を同じ不整合値（`sampleRateHz` 44100 / bank 24）にする | `InvalidSnapshotSession`（`Match` にしない） | **最重要**。単純な 4 要素比較だけの実装はここで `Match` を返して FAIL する |
| RB-20 | snapshot を「rate 不整合」、current を「bitDepth 不整合」にする | `InvalidSnapshotSession`（snapshot を先に検査するため） | 判定順の固定。両側とも不整合でも snapshot 側の理由が優先される |

**RB-19 の位置づけ**: 本書の核心である。「4 要素が一致しているか」だけを見る実装は、
両側に同じ壊れた署名が入ると `Match` を返し、壊れた bank 番号に基づく State を
適用してしまう。内部整合性の検査はこの穴を塞ぐ。

**RB-16 / RB-18 が current 側の検査を固定する理由**: snapshot だけを検査する実装は
RB-15 / RB-17 を通ってしまう。current 側は「learner が実際に切り替えた署名」なので、
ここが壊れていれば rollback を拒否する必要がある。

#### 9.7.2 境界と取得整合性（RB-21 / RB-22）

| ID | 入力 | 期待結果 | 何を固定するか |
|---|---|---|---|
| RB-21 | `sampleRateHz` を bank 選択境界の前後に置き、`nearestBankOf()` の結果と `srBank` を一致させる。境界は全 9 ペア（例 44100/48000 の 46050、48000/88200 の 68100） | 中間値は**小さい bank** に解決される。`resolveAdaptiveCoeffBankIndex()` の実測と同じ結果 | §4.3.4 の「同距離は小さい bank」規則 |
| RB-22 | `captureSessionSignature()` を、3 つの atomic を交互に書き換えるスレッドと並走させて多数回呼ぶ | `Captured` として返った署名が**すべて 4 要素の値域を満たす**こと（`sampleRateHz > 0` / `bitDepth > 0` / `bank ∈ [0, 180)`）。内部整合までは要求しない（§4.5.3 の残存窓）。`Unstable` は署名を伴わない | §4.5.2 の二重読み + 状態付き取得。**補助的な競合検出** |

**RB-21 の具体的な期待値**（実測した代表値から計算）:

| `sampleRateHz` | 最近傍 bank | srBank | 判定 |
|---|---|---|---|
| 44100 | 0 | 0 | 整合 |
| 46049 | 0 | 0 | 整合（44100 との距離 1949 < 48000 との距離 1951） |
| 46050 | 0 | 0 | 整合（距離が等しい 1950 / 1950 → 小さい bank） |
| 46051 | 1 | 1 | 整合（48000 との距離 1949 < 44100 との距離 1951） |
| 48000 | 1 | 1 | 整合 |

`46050` は 44100 と 48000 の**同距離点**である（44100 + 1950 = 48000 - 1950）。
隣接ペアの差がすべて偶数なので、同距離点は 9 ペアすべてに整数で存在する
（実測: 46050 / 68100 / 92100 / 136200 / 184200 / 272400 / 368400 / 544800 / 736800）。

`nearestBankOf()` が `<=` で大きい bank を選ぶ実装は、これらの点で
`resolveAdaptiveCoeffBankIndex()` の `<` 比較と食い違う。RB-21 は 9 点すべてを
固定する（1 点だけでは、たまたま一致する実装を見逃す）。

**RB-22 の判定方法**: 「`Captured` として返った署名が 4 要素の値域を満たさない
（取得結果として壊れている）ものが 1 件でもあれば FAIL」とする。呼び出し回数は
10,000 回程度。`sleep` を使わず、書き換えスレッドは `std::atomic` の store を
繰り返すだけにする。**FAIL したら実装の欠陥**である。既定スイートには入れず
opt-in のままにする（§9.8）。

**第 6 版で RB-22 の位置づけを明確化した（期待値は変えない）**: RB-22 は
**補助的な競合検出**であり、PASS しても「取得の完全な一貫性」を証明しない。
次の 3 つは RB-22 では検出できない、または検出を保証できない。

1. 書き込みが 2 つの atomic の間で停止し、しかも偶然に内部整合になるケース。
   §4.5.3 のとおり、その場合は srBank が変わらない範囲に限られ実害がない。
2. `Captured` の署名が「混合していない」こと。RB-22 が見るのは値域であり、
   混合の有無ではない。
3. タイミング依存の欠陥の再現。10,000 回の反復は確率を上げるだけで、
   特定の順序を固定しない。

したがって第 6 版は、**競合タイミングを固定する deterministic test** を
RB-28 / RB-29 として追加する（§9.10）。RB-22 を「回数を増やせば解決する」
扱いにはしない。RB-22 の PASS は「明白な破壊が無い」ことの記録にとどめる。

#### 9.7.3 RB-14 の拡張（0 Hz / 非有限）

RB-14 のケース表を次のとおり拡張する（既存 8 ケースは保持）。

| ケース | bank | `engine.getSampleRate()` | `raw.sampleRateHz` | `normalizeSessionSignature()` の結果 |
|---|---:|---:|---:|---|
| 通常の範囲外 bank | 180 | 48000.0 | 0 | 実デバイスレート 48000。bank は 180 のまま |
| 負数 bank | -1 | 48000.0 | 0 | 実デバイスレート 48000。bank は -1 のまま |
| **0 Hz** | 180 | 0.0 | 0 | **sampleRate 0.0**（拒否の判断は呼び出し側） |
| **負数レート** | 180 | -48000.0 | 0 | **sampleRate 0.0**（同上） |
| **NaN** | 180 | NaN | 0 | **sampleRate 0.0**（同上） |
| **無限大** | 180 | +Inf | 0 | **sampleRate 0.0**（同上） |
| **有効 bank + 0 Hz** | 24 | 0.0 | 0 | bank 24 の代表値 48000 を使う（段 2 が先） |

最後の行が重要である。**有効な bank があるなら、`engine.getSampleRate()` が
0 でも代表値で学習を開始できる**。段 2 を段 3 より先に置いた理由がこれで固定される。

**RB-14 と RB-30 の役割分担（第 6 版）**: RB-14 は `normalizeSessionSignature()`
（純粋関数）が「0 Hz を返さない」「bank を変えない」ことを固定する。
`resetLearningSession()` 経由で `Failed` になることは RB-30 が固定する。
第 6 版では範囲外 bank が §4.7.2 の検査 3 で `Failed` になるため、
RB-14 の 1 行目・2 行目の「実デバイスレートで埋まる」は**正規化の結果**であり、
学習が開始することを意味しない。

RB-14 で引き続き検証する点（第 4 版から維持）:

- bank index を変更しないこと（clamp しない）。
- 範囲外 bank を有効な bank として扱わないこと
  （`isConsistentSessionKey()` が偽を返す）。
- `getAdaptiveNoiseShaperState()` を範囲外 bank に対して呼ばないこと。
- 0 Hz や非有限値が `configureEvaluationContexts()` と初期係数計算へ
  到達しないこと（`C09S7RollbackTestAccess` で呼び出し回数を記録する）。

**RB-14 の `normalizeSessionSignature()` は 0.0 を返し得る（第 6 版）**。
`normalizeSessionSignature()` は「fail-closed の判断」をせず、レートが決まらなければ
`sampleRateHz == 0` を返す（§6.2）。失敗の判定は `resetLearningSession()` が行う。
RB-14 の表で「sampleRate 0.0（拒否の判断は呼び出し側）」と書いたのはこの分離を
指す。RB-14 の最後の 4 行（0 Hz / 負数 / NaN / Inf）が、この分離を固定する。

#### 9.7.4 RB-23（static_assert と定数一致）

| ID | 検証内容 | 期待結果 |
|---|---|---|
| RB-23 | 4 つの `static_assert` が `NoiseShaperLearner.cpp` にあり、`kRollback*` と `k*` の対応が取れていること。かつ `AudioEngine::kNumAdaptiveCoeffBanks` という qualified name が `src/` に存在しないこと | 構造テストで PASS。qualified name が現れたら FAIL（存在しない名前である） |

RB-23 は「コンパイル時に既に保証されていること」を二重に確認するのではなく、
**配置と名前の誤り**を検出する。`static_assert` 自体は定数が一致しなければ
コンパイルが通らないため、テストで値を再検査する必要はない。

### 9.8 各 RB の実行形態（pure / runtime）

| RB | 種別 | 何を起動するか |
|---|---|---|
| RB-1〜RB-5 | runtime（Learner 実体） | Learner を `start()` せず構築し、`tryApplyRollbackSnapshot()` を直接呼ぶ |
| RB-6、RB-7 | runtime（Learner 実体） | 同上。`sessionId == 0` を作るため `C09S7RollbackTestAccess` で現在側 signature を設定する |
| RB-8 | runtime（2 スレッド） | `resetLearningSession()` と `tryApplyRollbackSnapshot()` をテスト管理スレッドから呼ぶ |
| RB-9 | 構造 | ソース走査のみ |
| RB-10〜RB-12 | pure | `evaluateRollbackSessionMatch()` のみ |
| RB-13 | 構造 | ソース走査のみ |
| RB-14 | pure + runtime | `normalizeSessionSignature()` を呼ぶため Learner 実体が要るが、スレッドは起動しない |
| RB-15〜RB-21 | pure | `evaluateRollbackSessionMatch()` / `nearestBankOf()` のみ |
| RB-22 | runtime（2 スレッド） | `captureSessionSignature()` と atomic 書き換えを並走させる。10,000 回。補助的な競合検出であり、PASS は完全な一貫性の証明ではない |
| RB-23 | 構造 | ソース走査のみ |
| RB-24 | runtime（Learner 実体） | `captureSessionSignature()` を `Unstable` に固定するテストフックを使い、`resetLearningSession()` の失敗経路を観測する |
| RB-25 | runtime（Learner 実体） | A 初期化 → A snapshot → B 初期化失敗 → A snapshot 適用、の直列シナリオ |
| RB-26 | runtime（状態を直接設定） | `setLifecycle()` で `Initializing` / `Failed` / `Empty` を作り、rollback がすべて `InvalidCurrentSession` になることを固定する（`Initializing` は `sessionMutex` の全区間保持により外部から観測できないため、競合再現はしない） |
| RB-27 | runtime（Learner 実体） | `Empty` / `Initializing` / `Failed` の各状態で署名が全 0 であることを直接観測する |
| RB-28 | runtime（フックで固定） | 取得の読みの間に bankIndex を書き換え、`Captured` でも `Active` にならないことを観測する |
| RB-29 | runtime + 構造 | `Unstable` の `signature` を読まないことと、取得段階フックの呼び出し順 |
| RB-30 | runtime（Learner 実体） | 不整合な署名で初期化を試み、`Failed` になり `Active` にならないこと |
| RB-31 | 構造 | テスト用フックが製品ターゲットに無いこと（`CMakeLists.txt` とソースの両方） |
| RB-32 | 構造 | 初回・再初期化の失敗時に学習処理へ進まないこと（経路別） |
| RB-33 | pure | 再試行ゲートの判定 |
| RB-34 | pure | バックオフの間隔とリセット |
| RB-35 | runtime（待機のみ） | 停止要求によるバックオフ中断 |
| RB-36 | pure | Multi-start の実行可否と pending 遷移 |
| RB-37 | pure | `Unstable` / `Captured` の連続シーケンス |
| RB-38 | pure + 構造 | 待機中に条件変化を監視しないこと |
| RB-39 | pure | 失敗系列の再試行で resume が維持されること（8 段シーケンス） |
| RB-40 | pure + 構造 | HardReset の `sessionId = 0` 互換（1 回分の開始規則）と `drainCaptureQueue()` の識別 |
| RB-41 | pure | `checkedRateHz()` の境界（NaN / ±無限 / 0 以下 / `int` 範囲外） |
| RB-42 | pure + 構造 | HardReset 後の wildcard 維持（複数周）と解除条件 |
| RB-43 | pure | 正規化済み candidate の共有（比較と HardReset 判定の一致） |

RB-1〜RB-7・RB-14 はエンジンを `initialize()` / `prepareToPlay()` しない。
`resetLearningSession()` を使う RB-8 だけは `appDataRoot()` の隔離が要る。
`AudioEngine` のデストラクタは未 `prepare` だと shutdown を待つ既知事項があるため、
既存 `NoiseShaperRestoreSyncTests` と同じくプロセス終了で回収する
（`NoiseShaperRestoreSyncTests.cpp:71-73` の実測コメント）。

### 9.9 既存テストへの影響と実行形態

- RB-1〜RB-8・RB-10〜RB-22 は `AudioEngineHarness` の opt-in 入口
  `CONVOPEQ_C09S7_ROLLBACK_TEST=1`（C09S7-13 で承認）で実行する。既存の
  `CONVOPEQ_NS_RESTORE_SYNC_TEST` と同じ方式とし、既定スイートへ追加しない。
  RB-10〜RB-12・RB-15〜RB-21 は純粋関数テストなので、同じ opt-in 入口の中で
  最初に実行する（エンジン生成前）。
  RB-14 は `normalizeSessionSignature()` が `AudioEngine` の定数を参照するため
  Learner 実体を要するが、スレッドは起動しない（§9.8）。
  RB-22 は 10,000 回の並走があるため、既定スイートには入れない。
- RB-24〜RB-30 は RB-1〜RB-8 と同じ opt-in 入口（`CONVOPEQ_C09S7_ROLLBACK_TEST=1`）
  で実行する。`sleep` を使わず、フックで待機点を固定する（§9.10）。
- RB-9・RB-13・RB-23・RB-31・RB-32 は構造テストとして独立 target で実行する
  （`C09S7StructuralTests`）。既定スイートに含める（ソース走査のみで軽い）。
- RB-33 / RB-34 / RB-36 / RB-37 / RB-39 は pure テスト、RB-35 は待機のみの
  runtime テスト、RB-38 は pure + 構造テスト。いずれも opt-in 入口
  （`CONVOPEQ_C09S7_ROLLBACK_TEST=1`）で実行し、Learner もエンジンも起動しない。
- 既存テストへの影響: `C09SaveStructuralTests` には次の 3 検査がある
  （`C09SaveStructuralTests.cpp:177-185`、**N-10 とは別の無名ブロック**）。
  - `double sessionSampleRate = 0.0;` の宣言存在
  - `int sessionBitDepth = 0;` の宣言存在
  - `uint64_t currentSessionId = 0;` の宣言存在

  §6.4 でこれらを廃止するため、**この 3 アサーションを `SessionState
  currentSession_;` の宣言検査へ置き換える必要がある**。実装時の必須変更であり、
  C09S-1〜C09S-6 の受入れ範囲を変更しない（検査対象の名前が変わるだけ）。
  N-10 本体（`setState` が session 情報を書かないことの検査）は、置換後も
  意味が保たれる（`setState` は引き続き `currentSession_` を書かない）。

### 9.10 deterministic test の設計（第 6 版・問題 C）

RB-22 の並走テストは確率的であり、PASS は完全な一貫性を証明しない。第 6 版は
**競合タイミングを固定する**テストを追加する。固定には §5.4 のコンパイル時シーム
（`CONVOPEQ_C09S7_ROLLBACK_TEST`）を使い、製品ビルドには待機点を置かない。

#### 9.10.1 追加するフック

```cpp
// NoiseShaperLearner.h（#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST) の内側）
namespace convo::c09s7test
{
    // 取得ループの各読みの直前に呼ぶ。stage は 0 始まりの読みの通し番号。
    void onSignatureCaptureStage(int stage) noexcept;

    // lifecycle の遷移直後に呼ぶ。from / to は遷移前後の値（SessionLifecycle を
    // int にキャストして渡す。private enum を外の名前空間から名指しできないため）。
    void onSessionLifecycleChanged(int from, int to) noexcept;

    // sessionMutex 取得直後（既存。§5.4）。
    void onSessionCriticalSectionEntered(const NoiseShaperLearner& learner) noexcept;
}
#endif
```

3 つとも**テストが設定した関数ポインタを呼ぶだけ**で、製品ビルドでは宣言も
呼び出しも存在しない。`onSignatureCaptureStage` は取得ループの中で呼ぶが、
`std::atomic` の load 1 回と nullptr 判定だけであり、フックが nullptr の
ときのコストは無視できる（製品ビルドではプリプロセッサで消える）。

**失敗経路の観測用カウンタ**: RB-24 / RB-25 / RB-28 / RB-29 は
「`configureEvaluationContexts()` と初期係数計算が呼ばれていないこと」を
確認する。テストビルド限定で `configureCallCount` /
`initialCoeffCallCount` を用意する。実装方法は、`resetLearningSession()` の
該当箇所で `#if defined(...)` の内側でカウンタを増やす方式とする。
製品ビルドではカウンタの宣言も加算も存在しない（RB-31 が検査する）。

#### 9.10.2 RB-28: 取得途中の書き換えを固定する

**固定するタイミング**: 1 回目の取得の 2 読みの間（stage 1  = 2 回目の読みの
直前）。フックは各読みの直前に呼ばれるため、ここで待機すれば「1 回目は旧値、
2 回目は新値」という順序を確実に作れる。

| 段階 | 実行主体 | 動作 |
|---|---|---|
| 1 | テスト | `onSignatureCaptureStage(1)` に「1 回だけ待機する」フックを設定する |
| 2 | テスト | 取得スレッドを起動する |
| 3 | 取得スレッド | 1 回目の読みを終え、stage 1 のフックで待機する |
| 4 | テスト | 待機を確認してから、`ditherBitDepth` を書き換える（bank の bdIdx と食い違う値） |
| 5 | テスト | 待機を解除する |
| 6 | 取得スレッド | 1 回目の 2 読みが一致しないため再取得する。2 回目・3 回目は待機せず、新しい値で 2 読みが一致し `Captured` を返す |
| 7 | テスト | その `Captured` を `resetLearningSession()` へ渡し、`Active` にならないことを確認する |

**`Captured` でありながら不整合**という状態を、確率ではなく順序で作るのが
このテストの要点である。取得（stability）と妥当性（consistency）が分離されて
いることの直接の検証になる。

**期待結果**: ライフサイクルは `Failed`、`progress.status == Status::Error`、
`configureEvaluationContexts()` の呼び出し回数は 0、初期係数計算の呼び出し回数は 0、
`currentSession_` の署名は全 0。rollback を試すと `InvalidCurrentSession`。

**FAIL 条件**: 次のいずれかが起きたら FAIL。

- `lifecycle == Active` になった（不整合な署名を公開した）。
- `configureEvaluationContexts()` が呼ばれた（0 Hz・不整合レートで初期化した）。
- 初期係数計算が走った（不正な署名で学習を開始した）。
- `currentSession_.signature` に A の値が残った。
- `Captured` の署名をそのまま `Active` にした（整合性ゲートを通していない）。

**何を検出できるか**: 「取得が安定していても内容が混合し得る」ことを、
確率ではなく順序で再現する。第 5 版の実装（`Captured` を無条件で `Active`）は
このテストで FAIL する。

#### 9.10.3 RB-29: `Unstable` の扱いを固定する

**固定するタイミング**: 3 回の取得すべてで 2 読みが一致しないよう、
`onSignatureCaptureStage` のたびに 3 つの atomic のいずれかを書き換える。

| 段階 | 実行主体 | 動作 |
|---|---|---|
| 1 | テスト | `onSignatureCaptureStage` のたびに `ditherBitDepth` を 24 ⇔ 32 で切り替えるフックを設定する（6 回とも値が変わる） |
| 2 | テスト | `captureSessionSignature()` を呼ぶ（`resetLearningSession()` は取得しない。§4.7.3） |
| 3 | 取得 | 3 回とも 2 読みが一致せず `Unstable` を返す |
| 4 | テスト | その結果を `resetLearningSession()` へ渡し、失敗経路を観測する（ライフサイクル、status、呼び出し回数、署名） |

**期待結果**: `lifecycle == Failed`、`Status::Error`、
`errorMessage == "Learning session rejected: unstable session signature"`、
`configureEvaluationContexts()` 0 回、初期係数計算 0 回、署名は全 0。

**FAIL 条件**:

- `Unstable` の `signature` を正規化した（構造テストで
  `normalizeSessionSignature(capture.signature)` の直接呼び出しが無いことも検査）。
- 全 0 の署名を `Active` として公開した（問題 A の再発）。
- 44100 Hz のセッションとして初期化した（問題 A の症状そのもの）。

**構造検査（同じ RB-29 に含める）**: `resetLearningSession()` の本体で
`status` の検査が `normalizeSessionSignature` より前に現れること。
`CAPTURED` / `UNSTABLE` の判定を `sampleRateHz != 0` で代用していないこと。

#### 9.10.4 RB-25: A → B 失敗 → A snapshot を固定する

`sleep` もスレッドも使わない直列テスト。

| 段階 | 動作 | 観測 |
|---|---|---|
| 1 | A の署名で初期化する（レート既知） | `lifecycle == Active`、署名は A |
| 2 | A の snapshot（4 要素 + State）を作る | `isValid == true` 相当 |
| 3 | B の署名で初期化する。レートを不明（`0` / 非有限）にする | `lifecycle == Failed`、署名は全 0 |
| 4 | A の snapshot を `tryApplyRollbackSnapshot()` に渡す | `applied == false`、`result == InvalidCurrentSession` |
| 5 | Learner の State を観測する | A の State が復元されていない |
| 6 | 署名が A でないことを確認する | `currentSession_.signature.sessionId == 0` |

段 3 の「レート不明」は、テスト用アクセスで `currentSampleRate = 0.0`、
`ditherBitDepth = 0` にし、`sigB.sampleRateHz = 0`、`sigB.adaptiveCoeffBankIndex = 180`
（範囲外）を渡して作る。§6.2.3 の段 2（有効 bank の代表値）も段 3（実デバイス
レート）も成立しないため、正規化は `sampleRateHz == 0` を返し、初期化が拒否される。

**FAIL 条件**:

- `applied == true`（前セッションの snapshot を適用した）。
- `currentSession_` に A の署名が残った。
- `lifecycle` が `Active` のまま（失敗を反映していない）。

このシナリオは Owner 指示の必須テストそのものである（§4.6 の 6 段遷移）。

#### 9.10.5 RB-26: `Initializing` 中の rollback を固定する

**第 6 版で判明した誤り**: 当初は「B の初期化を別スレッドで開始し、
`Initializing` への遷移をフックで観測してから rollback を試す」とした。
これは成立しない。`resetLearningSession()` は `beginSessionSwitch()` から
`commitSessionInitialized()` まで `sessionMutex` を保持し続けるため、
他スレッドが `Initializing` を観測することはなく、フックで待機すれば
`tryApplyRollbackSnapshot()` が `sessionMutex` で待ってデッドロックする。

**第 6 版の結論**: `Initializing` は**外部から観測できない状態**である。
これは弱点ではなく、設計の保証そのものである。

| 時点 | rollback が見る状態 | 結果 |
|---|---|---|
| 切替前 | `Active`（旧セッション） | 旧 snapshot は照合で判定（適用可） |
| 切替中 | **観測不能**（`sessionMutex` で直列化） | rollback は待たされる |
| 切替成功後 | `Active`（新セッション） | 旧 snapshot は `Mismatch` |
| 切替失敗後 | `Failed`（署名全 0） | 旧 snapshot は `InvalidCurrentSession` |

したがって RB-26 は、競合を再現するテストではなく、**状態ごとの判定を固定する
テスト**にする。`Initializing` はテスト用アクセスで直接設定する。

1. `C09S7RollbackTestAccess::setLifecycle(learner, Initializing, sigZero)` で
   `Initializing`（署名全 0）にする。
2. A の snapshot を `applyRollback()` に渡す。
3. `applied == false`、`result == InvalidCurrentSession` を確認する。
4. 同じ手順を `Failed` / `Empty` でも行い、3 状態すべてが
   `InvalidCurrentSession` になることを確認する。
5. `Active` に戻し、同じ snapshot が `Mismatch` になる（`InvalidCurrentSession`
   ではない）ことを確認する。これは「非 `Active` を `Active` と誤認していない」
   ことの対照実験になる。

**FAIL 条件**: 非 `Active` のいずれかで `applied == true`、または
`result != InvalidCurrentSession`（`Mismatch` も FAIL。現在側を有効と扱った
ことを意味する）。

**直列化の保証を固定する構造検査**: `resetLearningSession()` の本体で
`beginSessionSwitch()` と `commitSessionInitialized()` が同じ
`std::lock_guard<std::mutex> sessionLock(sessionMutex)` の内側にあることを
`C09S7StructuralTests` で検査する。これが崩れると `Initializing` が外部へ漏れ、
本節の前提が失われる。

#### 9.10.6 保証範囲と限界

deterministic test が保証するのは「**固定した順序で**不整合を公開しないこと」で
あり、すべての順序を網羅するものではない。網羅できない範囲は次のとおり。

| 保証できないこと | 理由 | 代替 |
|---|---|---|
| 3 つの atomic の同時性 | 個別 atomic の読みでは同時性を保証できない | §4.5.3 の論証と RB-22 の補助検出 |
| `selectAdaptiveCoeffBankForCurrentSettings()` の将来の変更 | 書き込み順が変われば論証が崩れる | RB-31 の構造検査で呼び出し位置を固定 |
| 実デバイス由来の非整数レートの全パターン | 代表値 10 個の最近傍で丸めるため | RB-21 の境界 9 点 |
| `sessionId` の RCU 読みとの同時性 | 別の整合性軸として分離している | RB-6 / RB-7 の `sessionId == 0` 拒否 |

**テスト回数を増やすことを解決策にしない**。RB-22 の 10,000 回は補助であり、
RB-28 / RB-29 の順序固定が主たる検証である。この位置づけを
`C09S7-test-spec.md` §9.6 に明記する。

**`Initializing` を外部から観測できないこと（§9.10.5）は保証の一部である**。
`resetLearningSession()` が `sessionMutex` を全区間で保持するため、rollback は
切替の途中状態を見ない。この性質が構造検査（RB-26 §4.6）で固定される限り、
「初期化中の rollback」という競合は存在しない。存在しない競合を確率的に
探すテストは書かない。

### 9.11 RB-32: 初期化失敗時に学習処理へ進まない（構造・第 6 版）

初回経路と再初期化経路を**別々に**検査する。片方の PASS をもう片方の保証に
しない。ソース走査のみで、スレッドもエンジンも起動しない。

**A. 初回経路（`:805` 付近）**

| # | 検査 | 期待 |
|---|---|---|
| A-1 | 最初の `resetLearningSession(` の直後に `isCurrentSessionActive()` がある | ある |
| A-2 | 失敗分岐で `activeSession` に値を入れない（`activeSession =` が成功分岐にだけある） | 成功分岐のみ |
| A-3 | Multi-start の実行条件に `multiStartPending` と `activeSession` の両方が含まれる | 含む |
| A-4 | 失敗分岐から Multi-start ブロックへ fall-through しない（`else` または早期 `continue`） | fall-through しない |
| A-5 | 失敗分岐の範囲に `drainCaptureQueue` / `buildTrainingSegments` / `evaluatePopulation` が無い | 無い |
| A-6 | `multiStartPending` が初回成功後にだけ false になる | 成功後 |
| A-7 | `resetLearningSession(` の直前に `sessionMutex` の `lock_guard` が無い | 無い |

**B. 再初期化経路（`:967` 付近）**

| # | 検査 | 期待 |
|---|---|---|
| B-1 | `resetLearningSession(` の直後に `isCurrentSessionActive()` がある | ある |
| B-2 | 失敗時に `activeSession.reset()` がある | ある |
| B-3 | `evaluateSessionInitRetry(` が `resetLearningSession(` より前に現れる | 前にある |
| B-4 | 学習本体（`drainCaptureQueue` / `buildTrainingSegments`）が `activeSession.has_value()` のガードの後ろにあり、`sameAsActive` の `if` の内側だけに閉じていない | 閉じていない（経路 A/B の両方から到達） |
| B-5 | 再試行待機に `waitForRetryOrStop(` がある | ある |
| B-6 | `activeSession =` が再初期化成功後にだけある | 成功後のみ |
| B-7 | `Captured` の分岐で `evaluateSessionInitRetry(` を 1 回呼び、戻り値 `SessionInitRetryEvaluation` を受ける | 1 回 |
| B-8 | 比較に `bitDepth` が含まれる（`sameSessionForCompare` か同等の 3 要素比較） | 含む |
| B-9 | 再試行の `resume` が `convo::nextAttemptResume(activeSession.has_value(), retryState, initialResume)` の形 | この形 |
| B-10 | `captured.signature` を直接 `activeSession` と比較していない | 直接比較しない |
| B-11 | `SessionInitRetryInput.candidate` が `toKey(` の戻り値（`convo::RollbackSessionKey`）であり、`SessionSignature` を直接入れていない | `RollbackSessionKey` |
| B-12 | `SessionInitRetryInput.engineRateHz` が `engineRateHz(engine)` の戻り値（`int`）であり、`AudioEngine` を直接渡していない | `int` |
| B-13 | `sameSessionForCompare(` の第 2 引数が `retryEval.normalizedCandidate`（`SessionInitRetryEvaluation` のメンバー）である | 評価結果の値 |
| B-14 | `sameSessionForCompare(` の第 1 引数が `toKey(*activeSession)` である | `toKey` 経由 |
| B-15 | `advanceDrainSession(` の第 4 引数が `retryEval.normalizedCandidate` である（`toKey(captured.signature)` を直接渡していない） | 評価結果の値 |
| B-16 | `evaluateSessionInitRetry` / `sameSessionForCompare` / `advanceDrainSession` の呼び出しが `convo::` 修飾、または `toKey` がメンバー関数として無修飾（他は `convo::`） | この形 |
| B-17 | 正規化の実行が `evaluateSessionInitRetry()` と `makeInitialRetryState()` の 2 か所だけ。`workerThreadMain` / `recordSessionInitFailure` / `advanceRetryAfterFailure` / `advanceDrainSession` / `makeDrainSession` に `normalizeForComparison(` が無い | 2 か所 |
| B-18 | `resetLearningSession(` の直前に `sessionMutex` の `lock_guard` が無い（内部取得の契約） | 無い |
| B-19 | `engineRateHz(` の宣言が `int engineRateHz(const AudioEngine&)` であり、ファイルローカル（無名 namespace）にある | この形 |
| B-20 | `checkedRateHz(` の定義が 1 か所だけで、`captureSessionSignature()` と `engineRateHz()` の両方がそれを呼ぶ | 1 か所 |

**C. 共通**

| # | 検査 | 期待 |
|---|---|---|
| C-1 | 再試行経路に固定 5 ms の `sleep_for` が無い | 無い |
| C-2 | `kSessionInitRetryInitialDelayMs` / `kSessionInitRetryMaxDelayMs` を参照する | 参照する |
| C-3 | `waitForRetryOrStop` が `stopRequested` と `stopToken.stop_requested()` を確認する | 確認する |
| C-4 | `advanceRetryAfterFailure` が純粋関数を呼んでから `state.resume =` と `state.reason =` を設定する（呼び出し前の state で回復判定するため） | この順序 |
| C-5 | 再試行型の参照が `convo::` 修飾されている | 修飾する |

**C-4 の順序（段階7 で規範を実装へ同期した）**: `recordSessionInitFailure()` は
**呼び出し前の state** で条件 2〜4 の回復を判定する。`reason` を先に上書きすると、
`UnstableCapture` からの回復（条件 2）と `NoValidSampleRate` からの回復（条件 4）が
判定できなくなる。したがって `advanceRetryAfterFailure()` は
「記録 → `resume` 設定 → `reason` 設定」の順でなければならない。
これは段階0〜4 で修正した不具合2（`reason` 上書き順序）の帰結であり、
現在の実装が正しい。Owner 判断（段階7 承認 §1.1）でこの順序を規範とする。

**D. `Unstable` + `activeSession` ありの分岐（第 4 次改訂で追加）**

`Unstable` で `activeSession` がある場合の分岐を、RB-37 の pure テストとは
別に構造で固定する。RB-37 はテストモデルの連続動作であり、実ワーカーの分岐を
実行しない。したがって実コードの形はここで検査する。

| # | 検査 | 期待 |
|---|---|---|
| D-1 | `evaluateSessionInitRetry(` の呼び出しが `captured.status == Captured` の内側にだけあり、`Unstable` + `activeSession` ありの経路から呼ばれない | 呼ばれない |
| D-2 | 再試行ゲート用の `waitForRetryOrStop(retryState.nextAttemptMs, …)` が `Unstable` + `activeSession` ありの経路に無い（経路 C の `kSessionInitRetryPollIntervalMs` 待機は別物） | 無い |
| D-3 | `Unstable` + `activeSession` ありの経路が `activeSession.reset()` を呼ばない | 呼ばない |
| D-4 | `Unstable` + `activeSession` ありの経路から学習本体（`drainCaptureQueue` / `buildTrainingSegments`）へ到達する | 到達する |
| D-5 | `Unstable` + `activeSession` ありの経路に `continue` が無い（学習へ落ちる） | 無い |
| D-6 | 学習本体の直前に `if (!activeSession.has_value())` のガードがあり、値が無ければ待機（`waitForRetryOrStop(`）して `continue` する | ある |
| D-7 | 学習本体の呼び出しが `sameAsActive` の `if` の内側に無い（外側にある） | 外側 |
| D-8 | 経路 C（`Unstable` + `activeSession` なし）が `kSessionInitRetryPollIntervalMs` の待機付きで `continue` する（`captured.status != Captured` の分岐から fall-through した先のガードで行う） | 待機付き `continue` |
| D-9 | HardReset の wildcard（RB-40 / RB-42）が学習本体の手前にあり、`convo::advanceDrainSession(` の戻り値 `drainSessionId` だけをローカルの `SessionSignature drainSession` へ適用し、`activeSession` を書き換えていない。呼び出しは毎周行い、`normalizedCandidate` は `Captured` のときだけ意味を持つ | ローカルのみ、毎周 |

**実装時の識別子**: 表の文字列は設計上の名前である。実装時に名前を変える場合は、
この表と `C09S7-test-spec.md` の検査文字列を同時に確定する（RB-31 と同じ扱い）。
識別子を変えたまま検査を残すと、構造テストが空振りする。

**B-11〜B-16 を追加した理由（第 5 次改訂）**: 第 4 次改訂のコード例は
`SessionSignature` を `normalizeForComparison(const RollbackSessionKey&, int)` へ
直接渡していた。引数数（1 個）・引数型・戻り値型の 3 点が宣言と一致せず、
そのまま実装するとコンパイルできない。B-11〜B-16 は「コード例の型が宣言と
一致すること」を構造で固定する。RB-33 は純粋関数の値だけを検査するため、
この不一致を検出できない。

**B-17〜B-20 を追加した理由（第 6 次改訂）**: 第 5 次改訂の文書間照合で、
(1) 正規化の適用回数が「呼び出し側で 1 回」か「比較関数が毎回」かが曖昧、
(2) `resetLearningSession()` の mutex 取得責務が設計書とテスト仕様で逆、
(3) `engineRateHz()` の宣言と実際の呼び出し形が不一致、
という 3 点が見つかった。B-17〜B-20 は、実装が 1 つの形に定まることを
構造で固定する。B-12 の期待値は「`engineRateHz()` ではなく
`engineRateHz(engine)` の戻り値」に直した。

**A-7 / B-18 を追加した理由（第 6 次改訂）**: `resetLearningSession()` は
現行ソース（`NoiseShaperLearner.cpp:1244`）で自ら `sessionMutex` を取る。
呼び出し側が事前に取ると非再帰 mutex の二重取得でデッドロックする。
構造検査で「直前の `lock_guard` が無い」ことを固定する。

**B-7 / B-11〜B-17 を第 8 次改訂で更新した理由**: 是正 A により、
ワーカーは `normalizeForComparison()` を呼ばず、`evaluateSessionInitRetry()` が
返した `normalizedCandidate` を比較・HardReset 判定・失敗記録で共有する。
旧 B-7 / B-11〜B-16 は「ワーカーが正規化する」形を前提にしていたため、
新しい API（`SessionInitRetryEvaluation`）に合わせて検査内容を置き換えた。
B-17 は「正規化の実行が 2 か所だけ」に強化した。失敗記録の共有は RB-32 B-17 と RB-43 が固定する。

**配線検査を RB-42 S-1〜S-8 に置く理由（第 8 次改訂・是正 B）**: v6r7 は `drainSession` を
毎周作り直していたため、HardReset 後の `Unstable` で wildcard が失われた。
`drainState` がループの外で保持され、`nextState` で更新されること（RB-42 S-1 / S-5）、
セッション遷移で解除されること、`activeSession` を書き換えないこと
（RB-42 S-8）を構造で固定する。状態機械の値は RB-42 が固定する。

**FAIL 条件**: いずれかの検査が期待と異なる。

**この RB が保証しないこと**: 実行時のスレッド動作。RB-33 / RB-34 が再試行
ポリシーを、RB-35 が停止を実行時に検証する。RB-37 はテストモデルの連続動作で
あり、実ワーカーの分岐を実行しない。RB-32 は「コードの形」、RB-37 は「判断の
連続」を固定し、**RB-37 の PASS を実ワーカーの `Unstable` 分岐の保証に
しない**。

### 9.12 再試行制御のテスト（RB-33〜RB-35・第 6 版）

**手順の正は `C09S7-test-spec.md` §11〜§13** とする。本節と同書の表は同一の
内容でなければならない。片方を変更したら、もう片方も同じ変更をする
（`C09S7-test-spec.md` の 0.1 節の対応表に含める）。

#### 9.12.1 RB-33: 再試行ゲートの判定（pure）

`evaluateSessionInitRetry()` を直接呼ぶ。Learner もスレッドも起動しない。
戻り値は `SessionInitRetryEvaluation` であり、表の「期待」は `.decision` を比較する
（第 8 次改訂）。`.normalizedCandidate` は同じ RB-33 の #21 / #22 で固定する
（仕様 §11.2 と同じ表。既存の構造テスト N-1〜N-13 とは別系統である）。

| # | 入力 | 期待 |
|---|---|---|
| 21 | 未武装・候補 `0 Hz / 24 / bank 0`・`engineRateHz = 44100` | `normalizedCandidate.sampleRateHz == 44100`（早期 return でも正規化済みの値を返す） |
| 22 | #11 と同じ入力 | `normalizedCandidate` = 44100/24/bank 0（`failedKey` と同じ値） |

#21 が `0` なら、ワーカーは `sameAsActive` の比較に使える candidate を
受け取れない（v6r7 の二重正規化が再発する）。

| # | 状態 | 入力 | 期待 |
|---|---|---|---|
| 1 | 未武装 | 任意 | `Attempt` |
| 2 | 武装（`InconsistentSignature`、`failedKey` = 44100/24/bank 0、次回 250） | t=100、候補 44100/24/bank 0 | `Wait` |
| 3 | 同上 | t=250、候補 44100/24/bank 0 | `Attempt` |
| 4 | 同上 | t=100、候補 48000/24/bank 0（rate だけ違う） | `Attempt` |
| 5 | 同上 | t=100、候補 44100/32/bank 0（bitDepth だけ違う） | `Attempt` |
| 6 | 同上 | t=100、候補 44100/24/bank 1（bank だけ違う） | `Attempt` |
| 7 | 武装（`UnstableCapture`、`failedKey` = 44100/24/bank 0） | t=1、候補 44100/24/bank 0、`captureIsStable = true` | `Attempt`（条件 2。stability と正規化後レートの両方が成立） |
| 8 | 武装（`NoValidSampleRate`、`failedKey` = 44100/24/bank 0、`failedEngineRateHz` = 0） | t=1、候補 44100/24/bank 0、`engineRateHz` = 48000 | `Attempt`（署名は同一。条件 4 だけで成立） |
| 9 | 同上 | t=1、候補 44100/24/bank 0、`engineRateHz` = 0（変化なし） | `Wait`（署名も engine rate も変わらない） |
| 10 | 武装（`sessionId` だけ違う） | t=100、key の他 3 要素は同じ | `Wait` |
| 11 | 武装（`InconsistentSignature`、`failedKey` = 44100/24/bank 0） | t=100、候補 `0 Hz / 24 / bank 0`、`engineRateHz = 44100` | `Wait`（正規化後 44100/24/bank 0 で一致） |
| 12 | 同上 | t=100、候補 `0 Hz / 24 / bank 0`、`engineRateHz = 48000` | **`Wait`**（正規化後 44100/24/bank 0。段 2 が段 3 より先） |
| 12a | 武装（`NoValidSampleRate`、`failedKey` = 0/24/bank 180、`failedEngineRateHz` = 0） | t=1、候補 `0 Hz / 24 / bank 180`、`engineRateHz = 48000` | `Attempt`（段 2 不成立 → 段 3 で 48000。条件 3 と条件 4 の両方が成立） |
| 13 | 武装（`InconsistentSignature`、`failedKey` = 44100/24/bank 0） | t=100、候補 44100/32/bank 0（bitDepth だけ違う） | `Attempt`（bitDepth が変わった） |
| 19 | 冪等性: 正規化済み key（44100/24/bank 0） | `normalizeForComparison()` を 2 回適用 | 2 回目も 44100/24/bank 0（値が変わらない） |
| 20 | 武装（`UnstableCapture`、`failedKey` = 0/24/bank 180、次回 250） | t=100、候補 `0 Hz / 24 / bank 180`、`engineRateHz = kRateCaptureFailed`、`captureIsStable = true` | `Wait`（条件 2 は stability に加えて正規化後レートの有効性を要求する。bank 180 は段 2 不成立、engine rate も取得失敗なので正規化後は 0 Hz） |

**#11〜#13 の意味（第 4 次改訂で追加・第 5 次改訂で #12 を修正）**:
正規化前の値（0 Hz）で比較すると #11 が `Attempt` になり、同じセッションで
再初期化を繰り返す。比較用の正規化を必須にすることで #11 が `Wait` になる。
#13 は `bitDepth` を比較対象に含めることを固定する（含めない実装では `Wait`
になり FAIL）。

**#12 を `Wait` に直した理由（第 5 次改訂）**: 第 4 次改訂は #12 の期待を
`Attempt`（「engine rate が 48000 に変わったので正規化後も 48000」）として
いたが、これは §6.2.3 の優先順位と矛盾する。候補の bank が 0（有効）なので
段 2 が成立し、正規化後の `sampleRateHz` は bank 0 の代表値 **44100** になる。
engine rate の 48000 は段 3 まで使われない。したがって期待は `Wait` である。

**#12a を追加した理由**: 段 3（実デバイスレート）の回復は、段 2 が不成立の
ときだけ rate を変える。その条件を固定するため、bank を範囲外（180）にした
`NoValidSampleRate` のケースを置く。条件 4 が engine rate の変化を検出し、
`Attempt` を返す。**#8 との重複ではない**。#8 は「署名が同一で、条件 4 の
engine rate 変化だけが成立する」ケースである（`failedKey` の rate が既に
非 0 なので、正規化しても段 1 のまま変わらない）。#12a は「段 2 が不成立で
候補の正規化結果が 0 → 48000 に変わる」ケースであり、正規化の優先順位
（段 2 が段 3 より先）を検証する。#8 だけでは優先順位を検証できない。

**#20 の意味（第 7 次改訂）**: 条件 2 は「取得状態が安定したこと」
（`captureIsStable`）だけでは成立しない。「正規化後の候補レートが有効であること」
も同時に要求する。#20 は bank 180（範囲外）と `engineRateHz = kRateCaptureFailed`
の組合せで正規化後レートを 0 Hz にし、stability だけでは `Attempt` に
ならないことを固定する。bank 0（有効）を使うと段 2 が 44100 を返し、
条件 2 が成立してしまうため、このケースには使えない。

**`convo::sameSessionForCompare()` の単独テスト**（同じ RB-33 に含める）:

| # | a | b | 期待 |
|---|---|---|---|
| 14 | 44100/24/bank 0 | 44100/24/bank 0 | true |
| 15 | 44100/24/bank 0 | 44100/32/bank 0 | false |
| 16 | 44100/24/bank 0 | 48000/24/bank 0 | false |
| 17 | 44100/24/bank 0 | 44100/24/bank 1 | false |
| 18 | sessionId 42 / 44100/24/bank 0 | sessionId 0 / 44100/24/bank 0 | true（sessionId は見ない） |

FAIL 条件: いずれかの期待と異なる。特に #10 が `Attempt` なら、DSP 差し替えの
たびに再初期化する実装になっている。#11 が `Attempt` なら正規化前比較、
#15 が true なら `bitDepth` の比較漏れ、#18 が false なら `sessionId` の
混入である。

#### 9.12.2 RB-34: バックオフの間隔とリセット（pure）

`recordSessionInitFailure()` と `evaluateSessionInitRetry()` を交互に呼び、
`nextAttemptMs` を観測する。

| # | 操作 | 期待する `backoffMs` | 期待する `nextAttemptMs` |
|---|---|---|---|
| 1 | t=0 で同一条件の失敗 | 250 | 250 |
| 2 | t=250 で同一条件の失敗 | 500 | 750 |
| 3 | t=750 で同一条件の失敗 | 1,000 | 1,750 |
| 4 | t=1,750 で同一条件の失敗 | 2,000 | 3,750 |
| 5 | t=3,750 で同一条件の失敗 | 4,000 | 7,750 |
| 6 | t=7,750 で同一条件の失敗 | 5,000 | 12,750 |
| 7 | t=12,750 で同一条件の失敗 | 5,000 | 17,750 |
| 8 | 条件変化（key 変更）後の失敗 | 250 | t+250 |
| 9 | 成功（`clearSessionInitRetry`） | 0 | 0 |

**失敗理由と resume の責務（同じ RB-34 に含める）**:

RB-34 は 2 つの表で構成する。バックオフ表が #1〜#9、責務表が #10〜#17 で、
合計 17 ケースである。表のヘッダ行と区切り行はケースに数えない。

| # | 操作 | 期待 |
|---|---|---|
| 10 | `state.reason = InconsistentSignature` にしてから `recordSessionInitFailure()` を呼ぶ | `state.reason` は `InconsistentSignature` のまま（純粋関数は変更しない） |
| 11 | `state.resume = false` にしてから `recordSessionInitFailure()` を呼ぶ | `state.resume` は false のまま（純粋関数は変更しない） |
| 12 | `clearSessionInitRetry()` を呼ぶ | `armed=false`、`backoffMs=0`、`nextAttemptMs=0`。`resume` は保持 |
| 13 | `nextAttemptResume(false, state, false)`（未武装・初回） | `false` |
| 14 | `nextAttemptResume(true, state, false)`（Active あり） | `true` |
| 15 | `state.armed = true`、`state.resume = true` で `nextAttemptResume(false, state, false)` | `true`（失敗系列の値を維持） |
| 16 | `state.armed = true`、`state.resume = false` で `nextAttemptResume(false, state, true)` | `false`（初回値で上書きしない） |
| 17 | 候補 `0 Hz / 24 / bank 0`、`engineRateHz = 44100` で評価し、その `normalizedCandidate` を `recordSessionInitFailure()` へ渡す | `state.failedKey` = 44100/24/bank 0（渡した値がそのまま入る。再正規化しない） |

FAIL 条件:

- #1〜#17 のいずれかの値が異なる。`backoffMs` が 5,000 を超えた場合も FAIL。
- `recordSessionInitFailure()` が `reason` または `resume` を書き換える。
- `clearSessionInitRetry()` が `resume` を false に戻す。
- `nextAttemptResume()` が #13〜#16 と異なる値を返す。
- #17 で `state.failedKey` が評価結果の `normalizedCandidate` と異なる（再正規化している、
  または実測値をそのまま入れている）。

**RB-34 が保証しないこと**: 失敗理由の値そのもの（RB-33 / RB-37 が扱う）と、
`advanceRetryAfterFailure()` が `reason` を設定する順序（RB-32 C-4 が構造で
検査する。純粋関数を呼んでから設定する）。RB-34 は「純粋関数が reason と resume を
変更しないこと」と「resume の選択規則が値で正しいこと」を固定する。

#### 9.12.3 RB-35: バックオフ待機中の停止（runtime）

`waitForRetryOrStop(deadlineMs, stopToken)` を直接呼ぶ。Learner は起動しない。
**待機開始後に別スレッドから停止要求を出し、`false` が返るまでの時間を測る。**
呼び出し前から停止済みのケースだけでは、待機中の応答性を検証できない。

| # | 前提 | 操作 | 期待 |
|---|---|---|---|
| 1 | 停止なし、deadline = now + 5,000 ms | 待機スレッドを起動し、50 ms 後に別スレッドから `request_stop()` | `false` を返す。停止要求から **200 ms 以内** |
| 2 | 停止なし、deadline = now + 5,000 ms | 待機スレッドを起動し、500 ms 後に `request_stop()` | `false` を返す。停止要求から **200 ms 以内** |
| 3 | 停止なし、deadline = now + 30 ms | 待機のみ | 20〜200 ms 後に `true` |
| 4 | 停止なし、deadline = now（期限切れ） | 待機のみ | 直ちに `true` |
| 5 | 呼び出し前から停止済み、deadline = now + 5,000 ms | 待機のみ | 直ちに `false`（100 ms 以内） |

**25 ms / 200 ms / 実時間保証の区別（第 5 次改訂で統一）**:

| 値 | 意味 | この RB での扱い |
|---|---|---|
| 25 ms | `kSessionInitRetryPollIntervalMs`。実装が待機を刻むスライス幅 | 実装の設計値。**実時間の上限としては要求しない** |
| 200 ms | 停止要求から `false` が返るまでの実測値に課す合格上限 | **FAIL 判定はこの値だけ** |
| 25 ms の実時間保証 | 「停止要求から 25 ms 以内に戻る」こと | **証明しない**。OS のスケジューリング（タイマ分解能、起床遅延、負荷）で遅れ得る |

実測値はログに残す。25 ms を大きく超えた場合は実装のスライス幅か待機方法
（`sleep_for` を 1 回だけ呼んでいないか）を疑うが、それ自体を FAIL にはしない。
本節と `C09S7-test-spec.md` §13、報告書でこの 3 つの意味を統一する。

**`#1` / `#2` が検出する欠陥**:

| 欠陥 | 症状 |
|---|---|
| 待機を 1 回の `sleep_for(deadline - now)` で行う | 停止要求後も期限まで戻らず、200 ms を大きく超える |
| スライス幅が 25 ms より大きい（例 250 ms） | 検出遅延がスライス幅に比例して増える |
| `stopToken` を見ずに `stopRequested` だけを見る | `request_stop()` だけでは止まらず、200 ms を超える |

FAIL 条件: #1 / #2 が `true` を返す、または停止要求から 200 ms を超える。
#3 が 20 ms 未満または 200 ms を超える。#4 が `false`。#5 が 100 ms を超える、
または `true` を返す。

**RB-35 が保証しないこと**: ワーカースレッド全体の停止時間（学習本体の処理時間を
含む）。ここで測るのは `waitForRetryOrStop()` 単体の応答である。

#### 9.12.4 RB-38: 待機中に条件変化を監視しないこと（pure + 構造）

**固定する内容**: `evaluateSessionInitRetry()` が「呼ばれた時点の入力」だけで
判定し、待機中に条件を監視する機構がないことを固定する。RB-33 の個別ケースとは
別に、待機とゲート評価の関係を明示する。

| # | 検査 | 期待 |
|---|---|---|
| 1 | `evaluateSessionInitRetry()` の引数が 2 つ（状態と入力）だけ | 2 引数 |
| 2 | 入力に `nowMs` があり、ゲートは時刻を引数で受け取る | 受け取る |
| 3 | `waitForRetryOrStop()` に条件（署名・取得状態・engine rate）を渡す引数が無い | 無い |
| 4 | `waitForRetryOrStop()` の本体に `captureSessionSignature()` が無い（構造） | 無い |
| 4a | 「`activeSession` なし + `Unstable`」の経路が `waitForRetryOrStop()` の戻り値だけを見て再取得する（条件判定をしない。構造） | 条件判定をしない |
| 5 | 待機中に条件が変化しても、`evaluateSessionInitRetry()` が呼ばれるまで `Attempt` にならない（判定は呼び出し時のみ） | 呼び出し時のみ |

検査 1〜2 と 5 は pure、検査 3〜4a は構造（ソース走査）で行う。1 つの RB に
pure と構造を混在させるが、実行時スレッドは起動しない。

**検査 4a の位置づけ**: 取得が `Unstable` の間は初期化を試みず、再取得を待つ。
これはバックオフ待機ではなく取得の回復待ちであり、再取得の間隔に
`kSessionInitRetryPollIntervalMs` を使う。条件を読まない点は同じだが、
§4.7.4 のゲート評価とは別の経路である。

**FAIL 条件**: 待機関数が条件を受け取る、または待機中に条件を読む構造になって
いる。これは「待機中の条件変化で即時 wake する」設計へ変更されたことを意味し、
Owner 判断（§14.2）と矛盾する。

#### 9.12.5 RB-39: 失敗系列で resume が維持されること（pure）

`nextAttemptResume()` と `SessionInitRetryState.resume` の遷移を、8 段の
必須シーケンスで固定する。Learner は起動しない。

**選択規則**（§4.7.3.1。第 5 次改訂で `nextAttemptResume()` に置き換え）:

```cpp
const bool retryResume = convo::nextAttemptResume(
    activeSession.has_value(), retryState, initialResume);
```

**必須シーケンス（A → B 変更 → B 失敗 → 再試行）**:

| 段 | 出来事 | `activeSession` | `retryState.armed` | 試行の `resume` | 試行後 `retryState.resume` |
|---|---|---|---|---|---|
| 1 | 初回起動（`initialResume = false`） | なし | false | false | ―（失敗していない） |
| 2 | A の初期化に成功 | A | false | false | ― |
| 3 | 設定変更で B を検出し再初期化 | A | false | **true** | ― |
| 4 | B の再初期化に失敗 | A → `nullopt` | true | true | **true** |
| 5 | 次の周の再試行（同一条件・バックオフ満了） | なし | true | **true** | true |
| 6 | 再試行に失敗 | なし | true | true | true |
| 7 | 条件が回復し再試行に成功 | C | false（クリア） | true | true（保持） |
| 8 | 以後のセッション変更 | C | false | true | ― |

**段 5 が要点**: `activeSession` が消えても `retryState.resume` が true を
保つため、再試行が `initialResume = false` に戻らない。第 4 次改訂の規則
（「初回の値を維持」）ではここが false になり、B まで積んだ学習が新規開始と
して捨てられる。

**経路別の値**:

| # | 経路 | `initialResume` | `activeSession` | `armed` | `state.resume` | `nextAttemptResume()` |
|---|---|---|---|---|---|---|
| 1 | 初回試行（新規） | false | なし | false | ― | **false** |
| 2 | 初回試行（再開） | true | なし | false | ― | **true** |
| 3 | 初回失敗後の再試行（新規系列） | false | なし | true | false | **false** |
| 4 | 初回失敗後の再試行（再開系列） | true | なし | true | true | **true** |
| 5 | セッション変更（A が Active） | 任意 | あり | false | ― | **true** |
| 6 | セッション変更の失敗後 | 任意 | なし | true | true | **true** |
| 7 | 成功後の次系列（`armed=false`、`resume` 保持） | 任意 | あり | false | true | **true** |

**`resetLearningSession()` の resume 依存（実測）**: 現行実装では
`resume == false` のとき進捗カウンタ（`accumulatedPlaybackSeconds` /
`historyCount` / `progress.iteration` など）を 0 に戻し、`resume == true` では
戻さない。また `resume == true` では `engine.getAdaptiveNoiseShaperState()` から
State を復元する（`:1262`、`:1270`）。したがって #1（新規の初回）が true に
なると進捗が 0 に戻らず、#5 / #6 が false になると B まで積んだ学習が捨てられる。

**FAIL 条件**:

- 段 1 / 段 2 で `resume` が true（新規開始が再開に化ける）。
- 段 3 / 段 5 で `resume` が false（セッション変更・失敗系列の継続が失われる）。
- 段 4 / 段 5 / 段 6 で `retryState.resume` が false に戻る。
- `clearSessionInitRetry()` が `resume` を false に戻す（保持の契約違反）。
- `nextAttemptResume()` が上の経路別表と異なる値を返す。

**RB-39 が保証しないこと**: 実際の `resetLearningSession()` の進捗リセットと
Engine 復元の正しさ（C09S-1〜C09S-6 の範囲）。ここでは「渡す値の選択」だけを
固定する。

#### 9.12.6 実行形態

| RB | 種別 | 起動するもの |
|---|---|---|
| RB-32 | 構造 | なし（ソース走査） |
| RB-33 | pure | なし |
| RB-34 | pure | なし |
| RB-35 | runtime（待機のみ・2 スレッド） | 待機スレッドと停止要求スレッド。Learner もエンジンも起動しない |
| RB-36 | pure | なし（`decideMultiStartRun()` の値テスト） |
| RB-37 | pure | なし（`SessionInitRetryState` を引き継ぐ連続シーケンス） |
| RB-38 | pure + 構造 | なし（純粋判定とソース走査） |
| RB-39 | pure | なし（resume の選択規則） |
| RB-40 | pure + 構造 | なし（`makeDrainSession()` の値とソース走査） |
| RB-41 | pure | なし（`checkedRateHz()` の境界） |
| RB-42 | pure + 構造 | なし（`advanceDrainSession()` の状態遷移とソース走査） |
| RB-43 | pure | なし（`evaluateSessionInitRetry()` / `makeDrainSession()` の値） |

### 9.13 Multi-start と連続シーケンスのテスト（RB-36 / RB-37・第 6 版）

**手順の正は `C09S7-test-spec.md` の §14（RB-36）/ §15（RB-37）** とする。
本節と同書の表は同一でなければならない。

#### 9.13.1 RB-36: Multi-start の実行可否と pending 遷移（pure）

`convo::decideMultiStartRun()` を直接呼ぶ。Learner もスレッドも起動しない。

| # | `multiStartPending` | `hasActiveSession` | `shouldRun` | `nextPending` |
|---|---|---|---|---|
| 1 | true | false | false | true |
| 2 | true | true | true | false |
| 3 | false | true | false | false |
| 4 | false | false | false | false |

**シーケンス（状態を引き継ぐ）**:

| 段階 | 出来事 | 入力 | `shouldRun` | 次へ渡す `nextPending` |
|---|---|---|---|---|
| 1 | 初期状態 | (true, false) | false | true |
| 2 | 初回初期化失敗 | (true, false) | false | true |
| 3 | 初回初期化成功 | (true, true) | true | false |
| 4 | Multi-start 実行後の周 | (false, true) | false | false |
| 5 | 以後の周 | (false, true) | false | false |

**保証範囲**:

| 保証すること | 保証しないこと |
|---|---|
| 4 入力の組み合わせで `shouldRun` と `nextPending` が表どおり | `runMultiStart()` の内部が成功したこと |
| 初回失敗で pending が維持されること（段階 2） | Multi-start の評価結果・復元の正しさ |
| 初回成功後に 1 回だけ実行対象になること（段階 3〜4） | 実行中の停止要求への応答 |
| 2 回目以降に実行対象にならないこと（段階 5） | `multiStartPending` の実際の変数が同じ順で更新されること（RB-32 A が構造で担保） |

**FAIL 条件**: 表と異なる。特に段階 2 で `nextPending == false` になると、
初回失敗時に「実行済み」と誤記録され、初回成功後に Multi-start が走らない。

#### 9.13.2 RB-37:  `Unstable` と `Captured` の連続シーケンス（pure）

`SessionInitRetryState` と「有効なセッションの有無」を引き継ぎ、
ワーカーの 1 周分の判断を順に適用する。`evaluateSessionInitRetry()` と
`recordSessionInitFailure()` を直接呼ぶ（Learner は起動しない）。

**A. `activeSession` が有効な場合**（再試行ゲートを評価しない経路）:

| 段階 | 取得 | `activeSession` | ゲート評価 | `waitForRetryOrStop` | `retryState` |
|---|---|---|---|---|---|
| 1 | `Captured`（A） | 確立 | しない（同一） | 呼ばない | 未武装のまま |
| 2 | `Unstable` | 維持 | **しない** | **呼ばない** | 未武装のまま |
| 3 | `Captured`（A） | 維持 | しない（同一） | 呼ばない | 未武装のまま |
| 4 | `Unstable` | 維持 | **しない** | **呼ばない** | 未武装のまま |
| 5 | `Captured`（A） | 維持 | しない（同一） | 呼ばない | 未武装のまま |

期待結果:

- `Unstable` の間はセッション変更判定も再初期化ゲート評価もしない。
- `waitForRetryOrStop()` を呼ばない（待機しない）。
- `activeSession` を維持し、学習を継続する。
- 振動だけでは `retryState` が変化しない（バックオフのリセットも発生しない）。

**B. 初期化失敗後で `activeSession` が無い場合**:

初期失敗理由は `InconsistentSignature`（取得は `Captured` だった）とする。
時刻はすべて同一の単調時計（ms）である。

| 段階 | 時刻 | 出来事 | ゲート評価 | 待機 | 期待 |
|---|---|---|---|---|---|
| 1 | 0 | セッション A の初期化失敗（`InconsistentSignature`） | ― | ― | `armed=true`、`backoffMs=250`、`nextAttemptMs=250` |
| 2 | 100 | `Unstable` | しない | `kSessionInitRetryPollIntervalMs` スライスで再取得 | `backoffMs=250` のまま。`waitForRetryOrStop` は 25 ms だけ（実時間の保証ではない） |
| 3 | 110 | `Captured`（A） | **する** | ― | **`Wait`**（110 < 250。署名同一、失敗理由は `UnstableCapture` ではない） |
| 4 | 300 | `Captured`（A） | **する** | ― | `Attempt`（300 ≧ 250、条件 5）。再初期化は同一条件で失敗 |
| 5 | 300 | 再初期化失敗 | ― | ― | `backoffMs=500`、`nextAttemptMs=800` |
| 6 | 400 | `Unstable` | しない | `kSessionInitRetryPollIntervalMs` スライスで再取得 | `backoffMs=500` のまま |
| 7 | 410 | `Captured`（A） | **する** | ― | **`Wait`**（410 < 800。取得の回復だけでは戻らない） |
| 8 | 810 | `Captured`（A） | **する** | ― | `Attempt`（810 ≧ 800、条件 5） |

**段階 3 / 7 が要点**: どちらも「`Unstable` → `Captured` に戻った直後」だが、
`Wait` である。取得状態の回復だけではバックオフはリセットされない。
`Attempt` になるのは、満了（段階 4 / 8）または署名・engine rate の実際の変化が
あったときだけである。

**取得回復と失敗理由の対応（誤読の防止）**: 条件 2 が成立するのは、失敗理由が
`UnstableCapture` のときだけである。`InconsistentSignature` の失敗では、
取得が `Captured` に戻っても条件 2 は成立しない。

| 初期失敗理由 | `Captured` に戻ったとき | 250 ms に戻るか |
|---|---|---|
| `UnstableCapture` | 条件 2 成立 | 戻る（次回の失敗時に 250 から再開） |
| `InconsistentSignature` | 条件 2 不成立、署名同一 | 戻らない（満了まで `Wait`） |
| `NoValidSampleRate` | 条件 2 不成立、engine rate 同一 | 戻らない（満了まで `Wait`） |

**テストモデルであること（第 4 次改訂で明示）**: RB-37 は、テスト側で
ワーカーの分岐（§4.7.3 の規則表）を再現する pure テストである。
**実ワーカーの `workerThreadMain()` を実行しない。** したがって RB-37 の PASS は
「テストモデルの連続動作が表どおり」であることだけを示し、実コードが同じ分岐を
持つことは保証しない。実コードの分岐（特に `Unstable` + `activeSession` ありで
ゲート評価も待機もしないこと）は RB-32 D が構造で固定する。

**FAIL 条件**:

- A で `Unstable` の間にゲート評価または `waitForRetryOrStop()` が呼ばれる。
- A の振動で `retryState.armed` が変化する。
- B の段階 3 または 7 で `Attempt` になる（取得回復だけでバックオフがリセットされた）。
- B の段階 4 または 8 で `Wait` になる（満了しても試さない）。
- B で `InconsistentSignature` の失敗が `UnstableCapture` の回復として扱われる。

**保証範囲**:

| 保証すること | 保証しないこと |
|---|---|
| **テストモデル**の連続動作が表どおり | 実ワーカーの `workerThreadMain()` の動作 |
| `SessionInitRetryState` を引き継いだ判定が表どおり | 実ワーカーのスレッド順序 |
| 取得回復だけではバックオフがリセットされないこと | 実時間の 25 ms 精度（段階 2 / 6 の待機は値の検証に含めない。RB-35 が 200 ms 上限で実測する） |
| 満了で `Attempt` になること | `waitForRetryOrStop()` の実待機（RB-35 が担当） |
| 失敗理由ごとに条件 2 の成立が異なること | `runMultiStart()` の内部動作 |
| テスト内で再現した分岐の判断 | 実コードの分岐の存在（RB-32 D が構造で担保） |


### 9.14 RB-40: HardReset の `sessionId = 0` 互換（第 6 次改訂で追加・第 8 次改訂で共有値へ）

**目的**: DSP が HardReset で差し替わると `sessionId` だけが変わる。現行
`workerThreadMain`（`NoiseShaperLearner.cpp:977-981`）はこの場合に
`activeSession.sessionId = 0` として蓄積を捨てずに学習を続ける。
第 6 版の新しい制御フローでも同じ受理範囲を維持し、`drainCaptureQueue()` の
識別条件と矛盾しないことを固定する。第 8 次改訂では、判定に使う candidate を
`evaluateSessionInitRetry()` が返した正規化済みの値に限定し（是正 A）、
複数周の維持は RB-42 が担当する。

**現行ソースの事実**:

| 箇所 | 内容 |
|---|---|
| `NoiseShaperLearner.cpp:967-976` | `sampleRateHz` または `adaptiveCoeffBankIndex` が変わったら `resetLearningSession(activeSession, true)` して `continue` |
| `NoiseShaperLearner.cpp:977-981` | **`sessionId` だけ**が変わったら `activeSession.sessionId = 0`（蓄積は維持） |
| `NoiseShaperLearner.cpp:1299-1301` | `drainCaptureQueue()` の識別: `session.sessionId == 0 \|\| block.sessionId == 0 \|\| block.sessionId == session.sessionId` |

`sessionId = 0` は「任意の sessionId を受け入れる」ワイルドカードである。
旧 DSP と新 DSP の両方から到着するブロックが、同じ学習バッファに入る。

**設計（第 6 次改訂・第 7 次改訂・第 8 次改訂）**: 学習本体の直前に、次の順で適用する。

1. 学習本体へ進む条件は `activeSession.has_value()`（§4.7.3 の経路 A/B）。
2. `Captured` かつ `retryEval.normalizedCandidate.sessionId` が
   `activeSession->sessionId` と異なり、かつ **rate / bitDepth / bank は同一**
   のとき、`makeDrainSession()` が `sessionId = 0` を返す。
   候補は **正規化済み**（0 Hz + 有効 bank の fallback でも代表値で比較する）。
3. それ以外は `activeKey` をそのまま返す（`sessionId` を 0 にしない）。
4. ワーカーは `advanceDrainSession()`（§4.7.3.2）に状態を渡し、戻り値の
   `drainSessionId` だけを `*activeSession` のコピーへ適用する。
   `activeSession` 自体は書き換えない。wildcard は drain 用のローカル状態に
   閉じる（RB-42）。

**`makeDrainSession()` の契約（第 7 次改訂で明記・第 8 次改訂で候補の条件を追加）**:

```cpp
// SessionInitRetryPolicy.h（純粋関数。NoiseShaperLearner のメンバーにしない）
[[nodiscard]] convo::RollbackSessionKey makeDrainSession(
    const convo::RollbackSessionKey& activeKey,
    bool capturedIsStable,
    const convo::RollbackSessionKey& normalizedCandidate) noexcept;
```

- 戻り値は常に `activeKey` のコピーである。入力は変更しない。
- `capturedIsStable == true` かつ `normalizedCandidate.sessionId != 0` かつ
  `normalizedCandidate.sessionId != activeKey.sessionId` かつ
  `sameSessionForCompare(activeKey, normalizedCandidate) == true` のときだけ、
  戻り値の `sessionId` を 0 にする。
- それ以外（rate / bitDepth / bank の変更を含む）は `activeKey` をそのまま返す。
  `sessionId` を 0 にしない。
- `capturedIsStable == false` のとき `normalizedCandidate` は参照せず、
  `activeKey` をそのまま返す。RB-40 #6 はこの規則を、合成したキーを直接渡して
  固定する。ワーカーは `advanceDrainSession()` を毎周呼ぶが、
  `makeDrainSession()` の開始判定は `Captured` のときだけ意味を持つ。
- **`normalizedCandidate` は `evaluateSessionInitRetry()` が返した値でなければ
  ならない。** この関数は `normalizeForComparison()` を呼ばない（再正規化の
  禁止）。`SessionInitRetryInput.candidate`（実測値）をそのまま渡すと、
  0 Hz + 有効 bank の fallback で `sameSessionForCompare()` が偽になり、
  HardReset を検出できない（RB-43 #2 / #4 が固定する）。
- `sameSessionForCompare()` は `sessionId` を除く 3 要素だけを比較する。
  `Unstable` の取得結果は渡さない（I-2）。
- 呼び出し側は、戻り値の `sessionId` だけを `*activeSession` のコピーへ適用する。
  3 要素が変わった場合は `sameAsActive` が偽になり初期化経路へ進むため、
  この関数の戻り値で drain しない（RB-32 D-9）。

**旧DSP・新DSPのブロックの扱い**:

| ブロックの出所 | `block.sessionId` | `drainSession.sessionId` | 結果 |
|---|---|---|---|
| HardReset 前の旧DSP（遅延到着） | 旧 ID（非 0） | 0 | 受理（ワイルドカード） |
| HardReset 後の新DSP | 新 ID（非 0） | 0 | 受理 |
| sessionId を持たない経路 | 0 | 0 | 受理（既存仕様どおり） |
| 3 要素が変わった後の古いブロック | 旧 ID | 新セッションの ID | `drainCaptureQueue()` が `droppedBySession` に計上 |

3 要素が変わった場合は初期化経路へ進むため、`drainSession.sessionId = 0` を
適用しない。したがって「セッション変更後も旧ブロックを受け入れる」という
誤った拡大は起きない。

**`activeSession` を書き換えない理由**: `activeSession.sessionId` は rollback の
現在側署名であり、0 は無効値である（§4.2）。現行ソースのように 0 を書き込むと、
そのセッションの rollback が `InvalidCurrentSession` で拒否される。また、
書き換えると「初期化時に確定した識別情報」と「現在の DSP インスタンス」の
区別が失われる。`activeSession.sessionId` は実測値のまま保持し、drain の
ワイルドカードはローカル状態（RB-42）に閉じる。

**テスト**:

| # | 入力 | 期待 |
|---|---|---|
| 1 | 同一セッション（`sessionId` も同じ） | `drain.sessionId == activeKey.sessionId`（従来どおり） |
| 2 | `sessionId` だけ違う（HardReset 直後、正規化済み候補） | `drain.sessionId == 0` |
| 3 | HardReset 前の旧DSPのブロックが遅延到着（#2 と同じ drain） | `acceptedBlocks` に計上される |
| 4 | rate も変わった（`activeKey` = 44100/24/bank 0、候補 = 48000/24/bank 0、`capturedIsStable = true`） | 戻り値は `activeKey` のまま（`sessionId` を 0 にしない）。呼び出し側は drain せず初期化経路へ進む（RB-32 D-9 の構造検査） |
| 5 | `activeKey.sessionId == 0`（active 側が 0） | `drain.sessionId == 0`（既存仕様どおり受理） |
| 6 | `capturedIsStable == false`（`Unstable`） | `drain.sessionId == activeKey.sessionId`（新しい sessionId を観測していないので 0 にしない） |
| 7 | `candidate.sessionId == 0`、`activeKey.sessionId != 0` | `drain.sessionId == activeKey.sessionId`（候補の 0 を新しい ID と誤認しない。`drainCaptureQueue()` は block 側の 0 を受理する） |

**FAIL 条件**: #2 で `drainSession.sessionId != 0`（学習停止）、#4 で
`drainSession.sessionId == 0`（セッション識別の破壊）、#6 で
`drainSession.sessionId == 0`（取得不能な `Unstable` で識別を失う）、#7 で
`drainSession.sessionId == 0`（候補の 0 を新しい ID と誤認する）、
`activeSession`（入力）の `sessionId` が呼び出し後に書き換わる
（rollback 署名の破壊・HardReset 検出不能）。

**正規化済み candidate を渡す契約の検証は RB-43**（§9.17）が担当する。
RB-40 の 7 行構成と #1〜#7 の期待値は第 7 次改訂から変えない。

**保証しないこと**: 実ワーカーの実行と、複数周にわたる wildcard の維持。
RB-40 は `drainSession` の**1 回分の決定規則**を純粋関数
（`makeDrainSession()`）として値で固定する。正規化済み candidate を渡す契約は
RB-43（比較と HardReset 判定の一致）、複数周の状態遷移は RB-42、`workerThreadMain` の配線は RB-32 D の
構造検査で見る。同じ保証を複数の RB で主張しない。

### 9.15 RB-41: レート変換の境界（第 6 次改訂で追加）

**目的**: `checkedRateHz()` が NaN / ±無限 / 0 以下 / `int` 範囲外を
未定義動作なしに「取得失敗」へ落とすことを固定する。

**手順**: `convo::c09s7test::checkedRateHzForTest(double)`（テスト TU のみ）を
直接呼ぶ。製品ではファイルローカル関数であるため、テスト用に同じ実装を
呼ぶ薄いラッパーを `#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)` の内側に置く。
実装が 1 か所であることは RB-32 B-20 で構造検査する。

| # | 入力 | 期待 |
|---|---|---|
| 1 | `48000.0` | `48000` |
| 2 | `48000.4` | `48000` |
| 3 | `48000.5` | `48001`（`std::llround` は 0.5 を遠ざける） |
| 4 | `0.0` | `convo::kRateCaptureFailed` |
| 5 | `-1.0` | `convo::kRateCaptureFailed` |
| 6 | `NaN` | `convo::kRateCaptureFailed` |
| 7 | `+Inf` / `-Inf` | `convo::kRateCaptureFailed` |
| 8 | `2147483647.0`（`INT_MAX`） | `2147483647` |
| 9 | `2147483648.0`（`INT_MAX + 1`） | `convo::kRateCaptureFailed` |
| 10 | `1e300` | `convo::kRateCaptureFailed` |

**FAIL 条件**: #4〜#7 で `0` を返す（不正値を正常なレートとして扱う）、
#9 / #10 で負値や不定値を返す（`int` 変換の未定義動作）、
#8 で `kRateCaptureFailed` を返す（許容範囲の取りこぼし）。

**保証しないこと**: `engine.getSampleRate()` 自体の値の妥当性
（`AudioEngine::prepareToPlay()` の検証に依存する。§6.2.3）。

### 9.16 RB-42: HardReset 後の drain wildcard 維持（状態機械・pure + 構造・第 8 次改訂で追加）

**目的**: HardReset を検出した後に `Unstable` が 1 回または複数回発生しても、
新 DSP のブロックを破棄しないこと。drain 用 wildcard を周をまたいで維持し、
論理セッション（3 要素）の変更・初期化失敗で解除することを値で固定する。

**責務の分担（重複しない）**:

| テスト | 固定するもの |
|---|---|
| RB-40 | `makeDrainSession()` の**1 回分の開始規則**（active と候補の ID が違い、3 要素が同じなら 0） |
| RB-42 | `advanceDrainSession()` の**複数周の状態遷移**（維持・解除・世代） |
| RB-32 D-9 | `workerThreadMain` の**配線**（状態をループ外で保持し、ローカル drain にだけ適用する） |
| RB-37 | 再試行ゲートの**連続判定**（drain は扱わない） |

RB-42 は RB-40 の開始規則を再主張しない。開始判定は
`makeDrainSession()` の戻り値をそのまま使う（§4.7.3.2）。

**手順（pure）**: `convo::DrainSessionState` と
`convo::advanceDrainSession()`（`SessionInitRetryPolicy.h`）を直接呼ぶ。
`activeKey` は 44100/24/bank 0/sessionId 42、新しい DSP の候補は同じ 3 要素で
sessionId 99 とする。`normalizedCandidate` は
`evaluateSessionInitRetry()` が返した値（または同じ値）を渡す。

| # | 初期状態 | `capturedIsStable` | `normalizedCandidate` | 期待 |
|---|---|---|---|---|
| 1 | `{}`（未検出） | true | 44100/24/bank 0/99 | `drainSessionId == 0`、next = `{wildcard=true, lastObserved=99, generation=1}` |
| 2 | #1 の next | false | 44100/24/bank 0/123（参照されたら別 HardReset になる値） | `drainSessionId == 0`、next は #1 の next と等しい（候補を参照しない） |
| 3 | #1 の next | false を 3 周 | 同上 | 各周で `drainSessionId == 0`、next は不変（複数周の `Unstable` で失わない） |
| 4 | #1 の next | true | 44100/24/bank 0/99 | `drainSessionId == 0`、next は不変（同じ新 DSP。比較・学習は通常どおり再開） |
| 5 | #4 の next | true | 44100/24/bank 0/123 | `drainSessionId == 0`、next = `{true, 123, 2}`（次の HardReset を世代で区別） |
| 6a | #1 の next | true | 48000/24/bank 0/99 | `drainSessionId == 42`（0 にしない）、next = `{}`（rate 変更で解除） |
| 6b | #1 の next | true | 44100/32/bank 0/99 | `drainSessionId == 42`、next = `{}`（bitDepth 変更で解除） |
| 6c | #1 の next | true | 44100/24/bank 1/99 | `drainSessionId == 42`、next = `{}`（bank 変更で解除） |
| 7 | ― | ― | ― | `activeSession` が無い経路では呼ばない（RB-32 D-6 / D-8 が構造で固定） |
| 8 | #1 の next | true | 44100/24/bank 0/0 | `drainSessionId == 0`、next は不変（ID 未観測で解除しない） |
| 9 | `{}`、active の sessionId = 0 | true | 任意 | `drainSessionId == 0`、next = `{}`（既に任意受理。状態を持たない） |
| 10 | #1 の next | false | 48000/24/bank 0/123（3 要素が違う値） | `drainSessionId == 0`、next は不変（`Unstable` 中は 3 要素を判定しない） |

**構造検査（同じ RB-42 に含める）**:

| # | 検査 | 期待 |
|---|---|---|
| S-1 | `convo::DrainSessionState drainState` がメインループの `for (;;)` の外で宣言されている | 外 |
| S-2 | `advanceDrainSession(` の呼び出しが `if (!activeSession.has_value())` ガードの後ろ、`drainCaptureQueue(` の前にある | この順 |
| S-3 | `advanceDrainSession(` の第 4 引数が `retryEval.normalizedCandidate` である | 評価結果の値 |
| S-4 | 第 3 引数が `captured.status == SignatureCaptureStatus::Captured` である | この形 |
| S-5 | `drainState = drainDecision.nextState;` がある | ある |
| S-6 | 再初期化成功と失敗の両方に `drainState = {}` がある | 両方 |
| S-7 | `workerThreadMain` に `normalizeForComparison(` が無い | 無い |
| S-8 | `workerThreadMain` に `activeSession.sessionId =` が無い | 無い |

**FAIL 条件**:

- #1 / #8 / #9 で `drainSessionId != 0`（HardReset 後に新 DSP のブロックを落とす）。
- #2 / #3 / #10 で `drainSessionId != 0`、または next が初期状態から変わる
  （`Unstable` で wildcard を失う、または `Unstable` の候補を参照する）。
- #4 で next が `{true, 99, 1}` と異なる（同じ新 DSP を次の HardReset と誤認する）。
- #5 で `generation` が増えない、または `lastObserved` が 123 にならない
  （2 回目の HardReset を前回と区別できない）。
- #6a〜#6c で `drainSessionId == 0`、または next が `{}` でない
  （セッション変更後も旧ブロックを受け入れる）。
- #8 で next が変わる（ID 未観測で wildcard を解除する）。
- #9 で next が `{}` でない、または `drainSessionId != 0`。
- S-1〜S-8 のいずれかが欠ける。

**保証しないこと**: 実ワーカーの `workerThreadMain()` の実行、実際の
オーディオブロックの到着順序、`drainCaptureQueue()` の `DrainStats` の値。
RB-42 は状態機械の値と、ワーカーがその状態を保持・適用する形だけを固定する。
「旧 DSP の遅延ブロックが必ず受理される」ことは、状態機械が drain ID 0 を
返すことと RB-40 #3 の runtime 補助で示すが、到着順序の保証ではない。

### 9.17 RB-43: 正規化済み candidate の共有（pure・第 8 次改訂で追加）

**目的**: 是正 A の契約を値で固定する。1 周の candidate の正規化は
`evaluateSessionInitRetry()` の 1 回だけで、戻り値 `normalizedCandidate` を
比較側（`sameSessionForCompare`）と HardReset 判定側（`makeDrainSession`）が
共有することを、**2 つの入口の結果が一致する**ことで示す。

**責務（RB-40 / RB-42 との分担）**:

| テスト | 固定するもの |
|---|---|
| RB-33 | 判定（`decision`）と `normalizedCandidate` の値（#21 / #22） |
| RB-40 | `makeDrainSession()` の 1 回分の開始規則 |
| RB-42 | 複数周の wildcard 状態遷移 |
| **RB-43** | **同じ 1 周の入力から、比較結果と HardReset 判定が同じ正規化値を経由すること** |

**手順（pure）**: `src/audioengine/SessionInitRetryPolicy.h` だけを使う。
Learner もスレッドも起動しない。`engineRateHz = 44100` とし、
`activeKey` = 44100/24/bank 0/sessionId 42 を固定する。

| # | 実測 `captured.signature` | 手順 | 期待 |
|---|---|---|---|
| 1 | 44100/24/bank 0/sessionId 42 | `normalizeForComparison()` → `sameSessionForCompare(activeKey, normalized)` = true、`makeDrainSession(activeKey, true, normalized).sessionId == 42` | 比較 true、drain ID は active のまま |
| 2 | `0 Hz / 24 / bank 0`/sessionId 99 | 正規化 → 比較 true、`makeDrainSession(activeKey, true, normalized).sessionId == 0` | 比較 true、drain ID 0（fallback 後も HardReset を検出） |
| 3 | `0 Hz / 0 / bank 0`/sessionId 99（`activeKey` は 44100/24/bank 0/42） | 正規化（bitDepth → 16）→ 比較 false | 比較 false、初期化経路へ（誤って drain 0 にしない） |
| 4 | `0 Hz / 24 / bank 0`/sessionId 99 を **正規化せず** `makeDrainSession()` へ渡す | `makeDrainSession(activeKey, true, raw)` | `sessionId == 42`（開始しない）。#2 と対で「正規化済みの値を使う」ことを判別する |
| 5 | `evaluateSessionInitRetry()` の戻り値（未武装、`0 Hz / 24 / bank 0`/99、`engineRateHz=44100`） | `normalizedCandidate` を比較と `makeDrainSession()` に渡す | #2 と同じ結果（未武装の早期 return でも正規化済み） |
| 6 | `engineRateHz = kRateCaptureFailed`、`0 Hz / 24 / bank 180`/sessionId 99 | 正規化 → `sampleRateHz == 0`、`makeDrainSession(activeKey, true, normalized).sessionId == 42` | 比較 false（`sampleRateHz` も `adaptiveCoeffBankIndex` も active と異なる）、drain ID 42（wildcard を開始しない） |

**FAIL 条件**:

- #2 / #5 で比較が false、または drain ID が 0 でない。
- #3 で比較が true（bitDepth fallback の結果を同一視している）。
- #4 で drain ID が 0（正規化前の値でも開始してしまい、正規化の共有が無くても
  通る実装になっている）。
- #6 で比較が true、または drain ID が 0（bank 180 の範囲外を fallback して
  44100 に読み替え、`kRateCaptureFailed` を有効なレートとして扱っている）。

**#6 の 3 段正規化（v6r8 R1）**: 入力は `sampleRateHz = 0`、`bitDepth = 24`、
`adaptiveCoeffBankIndex = 180`（範囲外）、`engineRateHz = kRateCaptureFailed` である。

| 段 | 判定 | 理由 |
|---|---|---|
| 1 | 不成立 | 署名の `sampleRateHz` が 0 |
| 2 | 不成立 | bank 180 が `[0, 180)` の外で代表値を導出できない |
| 3 | 不成立 | `engineRateHz` が `kRateCaptureFailed`（レート変換不能） |

したがって正規化後の `sampleRateHz` は 0 である。activeKey（44100/24/bank 0）とは
`sampleRateHz` も `adaptiveCoeffBankIndex` も異なるため、`sameSessionForCompare()`
は偽になる。`makeDrainSession()` は `activeKey` をそのまま返すので、drain ID は 42、
HardReset の wildcard は開始しない。

**v6r8 の誤り（v6r8 R1 で修正）**: v6r8 の #6 は bank 0（有効）を使っていた。
段 2 が成立して正規化後は 44100/24/bank 0 になり、比較 true・drain ID 0 となって
「比較 false・drain ID 42」という期待と矛盾していた。Owner 判断（2026-12-06）に
従い、範囲外 bank 180 へ変更して入力条件と期待値を一致させた。このテストの目的は
「レートを確定できない candidate を有効な activeKey と同一視しないこと」である。

**保証しないこと**: `normalizeForComparison()` の規則そのもの（§6.2 / RB-14）と、
ワーカーの配線（RB-32 B-17）。RB-43 は「同じ 1 周の値が 2 つの入口で
一致するか」だけを固定する。

### 9.18 段階10 で追加した RB（RB-44〜RB-58）

段階10 の Producer 接続に対する検査は RB-44〜RB-58 である。仕様は
`C09S7-test-spec.md` §27 に固定した。実装先は次のとおり。

| RB | 実装ターゲット | 主な検査 |
|---|---|---|
| RB-44 | `C09S7ProducerContractTests` | commit 成立時だけ通知する（S1/S2 の排他） |
| RB-45 | `C09S7ProducerContractTests` / `ISRSemanticValidationTests` | 予算 5 attempt、Builder-local との分離、K の境界 |
| RB-46 | `C09S7ProducerContractTests` | 単一スロットの coalescing・逆転・sentinel |
| RB-47 / RB-48 / RB-49 | `AudioEngineHarness`（`C09S7RollbackTests`） | `sessionId == 0` は invalid、旧 valid を残さない |
| RB-50 | `AudioEngineHarness` | valid の 5 ケース（V1〜V5） |
| RB-51 | `C09S7StructuralTests` / `C09S7ProducerContractTests` | Bootstrap が通知しない |
| RB-52 | `AudioEngineHarness` | worker が CoordinatorLoop を止めない |
| RB-53 / RB-54 | `C09S7ProducerContractTests` | Receipt 1 回、commit 進捗との独立、Published の 1 か所 |
| RB-55 | `ISRSemanticValidationTests` / `C09S7ProducerContractTests` | 複数 Producer 競合と CAS 上限 |
| RB-56 | `C09S7ProducerContractTests` / `AudioEngineHarness` | supervisor の 8 項目と shutdown |
| RB-57 | `AudioEngineHarness` | `Faulted` の回復 |
| RB-58 | `C09S7ProducerContractTests` | S1/S2 の区別と fallback の不在 |

### 9.19 J1=A の 5 attempt 化で変えた既存テスト

K=4 を前提にしていた既存テストは、検証する不変条件を確認したうえで 5 attempt 契約へ
更新した。不変条件を弱めた箇所は無い。

| テスト | 変更内容 |
|---|---|
| `T-R18-5` | K-1 = 4 で Live、5 回目で終端に変更 |
| `T-R18-12` | slot 再利用の前に 5 回で枯渇させる |
| `T-R20-3` | 4 回目で Live のまま、5 回目で終端を追加 |
| `T-R20-4` | 枯渇に 5 回必要 |
| `T-R21-1` | 枯渇を 5 回で作る |
| `T-R21-3` | 5 回目で終端 |
| `T-P2-5` / `T-P3-5` | 周回数を 4 / 3 に変更（K=5 で終端） |
| `NT-3` | saturation は 6 件目。`pending` の上限は 5 |
| `KB-1`〜`KB-5` | 新規追加（4 回目で終端しないことの独立した境界テストを含む） |

## 10. 実装する場合の変更候補（第 6 版）

> **履歴**: この表は第 6 版時点の候補である。段階10 で実装済みであり、
> 段階10 r2 で 3 点（WorkerId の atomic 化と起動ゲート、取得の lock 外への移動、
> 停止中の空 Snapshot）を是正した。現在の実装は §19.14 を正とする。
> 「呼び出しは追加しない（0 件維持）」は第 6 版時点の記述であり、段階10 で
> `onPublishCommitted` から 1 件だけ呼ぶ形に変わっている（§1 項目 9）。

| ファイル | 変更 | 備考 |
|---|---|---|
| `src/audioengine/RollbackSessionMatch.h` | **新規**。`kRollbackCoeffBankCount` ほか 4 定数、`RollbackSessionKey`、`RollbackMatchResult`、`isConsistentSessionKey()`、`evaluateRollbackSessionMatch()`、`nearestBankOf()`（すべて純粋）。`<cstdint>` と `<cmath>` のみ | RT ヘッダから include しても `<functional>` を持ち込まない |
| `src/NoiseShaperLearner.h` | `currentSession_`（`SessionState`、`lastFailure` を含む）、`SessionLifecycle`、`SignatureCaptureStatus` / `SignatureCaptureResult`、`normalizeSessionSignature()`、`beginSessionSwitch()` / `commitSessionInitialized()` / `abortSessionInitialization(reason)` / `isCurrentSessionActive()` / `currentActiveSignature()` / `lastInitFailureReason()`、`tryApplyRollbackSnapshot()`、`RollbackApplyOutcome`、`LearnedStateSnapshot` に `adaptiveCoeffBankIndex`、`loadLearnedStateUnlocked()` の 2 引数オーバーロード、`C09S7RollbackTestAccess` の friend 宣言（無条件）。`sessionSampleRate` / `sessionBitDepth` / `currentSessionId` を廃止 | **`sessionMutexHookForTest_` は追加しない**（§5.4）。**`SessionInitRetryState` をメンバーにしない**（ワーカーのローカル変数） |
| `src/NoiseShaperLearner.cpp` | `normalizeSessionSignature()` の実装、遷移関数と `isCurrentSessionActive()` / `currentActiveSignature()` / `lastInitFailureReason()` の実装、`resetLearningSession()` の **状態遷移 + 3 段 fallback + 初期化拒否**（`sessionMutex` は内部取得）、`captureSessionSignature()` の **状態付き取得 + `checkedRateHz()`**、`captureLearnedStateSnapshot()` / `loadLearnedStateUnlocked()` の参照変更、`workerThreadMain` の **初回ガード + Multi-start の位置移動 + `activeSession` の optional 化 + 再試行ゲート + `waitForRetryOrStop()` + HardReset の `sessionId = 0` 互換**、`tryApplyRollbackSnapshot()` の実装、`<cmath>` include、`engineRateHz(const AudioEngine&)` / `checkedRateHz()` / `steadyClockMs()` のファイルローカル関数、**4 つの `static_assert`** | フック呼び出しは `#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)` の内側。`SessionInitRetryState` はローカル変数。`checkedRateHz()` を `captureSessionSignature()` と `engineRateHz()` で共有する（§6.2.4） |
| `src/audioengine/AudioEngine.h` | `LearnerStateSnapshot` に 4 要素、`learnerSnapshotMutex_`、`applyLearnerRollbackFromSnapshot()`、ログ制限用の 2 メンバー、`C09S7EngineTestAccess` の friend 宣言（無条件） | 既存 `std::mutex` と同型なのでレイアウト変更は C09S-7 の範囲内。friend 宣言はレイアウトを変えない |
| `src/audioengine/AudioEngine.CtorDtor.cpp` | `notifyHealthyPublication()` の Learner 部分を「先に取得、後で mutex 下に公開」へ変更 | **呼び出しは追加しない**（0 件維持） |
| `src/audioengine/AudioEngine.Timer.cpp` | `Restore` の Learner 部分を `applyLearnerRollbackFromSnapshot()` へ置換 | 既存の `setState()` 直呼びを消す |
| `src/tests/AudioEngineHarness/C09S7RollbackTests.cpp` | **新規**。RB-1〜RB-8・RB-10〜RB-22・RB-24〜RB-30・RB-33〜RB-35・RB-40・RB-42・RB-43、フック本体（3 つ）、`C09S7RollbackTestAccess` の定義 | opt-in。RB-33〜RB-35 は純粋型と待機関数だけを使うため、この TU から実行しても Learner を起動しない |
| `src/tests/AudioEngineHarness/PublishPipelineIntegrationTests.cpp` | `main` に `CONVOPEQ_C09S7_ROLLBACK_TEST` / `CONVOPEQ_C09S7_DETERMINISTIC_TEST` の分岐を追加 | 既存 `CONVOPEQ_NS_RESTORE_SYNC_TEST` と同じ形 |
| `src/tests/C09S7StructuralTests.cpp` | **新規**。RB-9・RB-13・RB-23・RB-31・RB-32・RB-42 の構造検査 S-1〜S-8 | 新規 target |
| `src/audioengine/SessionInitRetryPolicy.h` | **新規**。`SessionInitFailureReason`、`SessionInitRetryState` / `Input` / `Decision` / `Evaluation`、`evaluateSessionInitRetry()` / `recordSessionInitFailure()` / `clearSessionInitRetry()` / `nextAttemptResume()` / `makeDrainSession()` / `DrainSessionState` / `DrainSessionDecision` / `advanceDrainSession()`、3 定数（すべて純粋） | `RollbackSessionMatch.h` の `RollbackSessionKey` を再利用。`<cstdint>` のみ |
| `src/audioengine/MultiStartGate.h` | **新規**。`MultiStartDecision`、`decideMultiStartRun(bool, bool)`（`constexpr`・純粋・ヘッダオンリー） | `<cstdint>` も不要。RB-36 が 4 ケースと状態遷移を固定する |
| `src/tests/AudioEngineHarness/C09S7TestAccess.h` | **新規**。`C09S7RollbackTestAccess` と `C09S7EngineTestAccess` の宣言。`configureCallCount` / `initialCoeffCallCount` のカウンタは `#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)` の内側 | 定義はテスト TU のみ。RB-31 が検査 |
| `src/tests/C09SaveStructuralTests.cpp` | `sessionSampleRate` / `sessionBitDepth` / `currentSessionId` の宣言検査 3 件（`:177-185`）を `currentSession_` へ置換。N-10 本体は変更しない | C09S-1〜C09S-6 の受入れ範囲は不変 |
| `CMakeLists.txt` | `C09S7StructuralTests` target 追加、`AudioEngineHarness` に `CONVOPEQ_C09S7_ROLLBACK_TEST=1` を追加 | **`ConvoPeq` target には定義しない** |

### 10.1 製品バイナリへの影響

`CONVOPEQ_C09S7_ROLLBACK_TEST` は `AudioEngineHarness` の
`target_compile_definitions` にだけ追加する（`CMakeLists.txt:3097-3124` の
テスト専用定義ブロックと同じ場所）。`ConvoPeq` target
（`CMakeLists.txt:2392-2424`）には定義しない。

したがって製品 TU では `convo::c09s7test::onSessionCriticalSectionEntered` /
`onSignatureCaptureStage` / `onSessionLifecycleChanged` の宣言・呼び出しの
両方がプリプロセッサで除去され、フックのシンボルも `std::function` メンバーも
製品バイナリに存在しない。

deterministic test（§9.10）は同じマクロで有効になる。テスト用の待機点は
**テストビルドのフック関数呼び出しだけ**であり、製品コードに待機・分岐・
追加メンバーを置かない。RB-31 がこの境界を構造テストで固定する。

### 10.2 `LearnerStateSnapshot` のフィールド追加が保存処理へ与える影響（C09S7-11 対応）

`LearnerStateSnapshot` は `AudioEngine` の private 型であり、保存処理
（`convo::writeLearnedStateFile`）が受け取るのは
`NoiseShaperLearner::LearnedStateSnapshot` という**別の型**である（実測:
`NoiseShaperLearner.cpp:1570`）。名前が似ているが無関係である。

`NoiseShaperLearner::LearnedStateSnapshot` への `adaptiveCoeffBankIndex` 追加は
C09S7-11 で承認済み。`writeLearnedStateFile()` は
`state` / `sampleRate` / `bitDepth` のみを読み（`:1577-1581`）、新フィールドを
参照しない。したがって XML の属性・値・順序は変わらない。

既存の構造テスト N-1 / N-13 は `snapshot.sampleRate` と `snapshot.bitDepth` の
使用を検査しており、フィールド追加を検出しない（メンバー追加は検査対象外）。
実装時に `C09SaveStructuralTests` を実行して確認する。

**`AudioEngine::LearnerStateSnapshot` に追加する 4 要素は保存処理と無関係**で
ある。保存処理の型と混同しないよう、実装時はコメントで区別する。

### 10.3 `loadLearnedStateUnlocked()` のオーバーロード追加（第 6 版）

§6.3 のとおり、`Initializing` 区間から呼ぶために 2 引数版を追加する。

```cpp
// NoiseShaperLearner.h（private のまま）
bool loadLearnedStateUnlocked(const juce::File& file);                          // 既存
bool loadLearnedStateUnlocked(const juce::File& file,
                              const SessionSignature& target) noexcept;          // 追加
```

1 引数版は既存の公開 wrapper `loadLearnedState()` 専用に残す。実装は
「`currentSession_.lifecycle == Active` なら `currentSession_.signature` を
target にして 2 引数版へ委譲し、そうでなければ false」とする。2 引数版が実体で、
比較は `target` に対して行う。

**既存テストとの整合**: `C09SaveStructuralTests` の次の検査は 1 引数版の宣言を
文字列で探すため、**オーバーロードを追加しても PASS する**。

| 検査 | 期待する文字列 | 追加後の状態 |
|---|---|---|
| ヘッダ宣言の非連結 | `bool loadLearnedState(const juce::File& file);\n    bool loadLearnedStateUnlocked` が**無い**こと | 変えない。公開 wrapper と Unlocked 版の間には現在もコメント行があり、2 引数版は Unlocked 版の後ろに置くため、この隣接パターンは現れない |
| Unlocked 宣言の存在 | `bool loadLearnedStateUnlocked(const juce::File& file);` | そのまま存在。PASS |
| wrapper が Unlocked へ委譲 | wrapper 本体に `loadLearnedStateUnlocked` を含む | 含む。PASS |

**注意**: 1 引数版の宣言を削除したり、2 引数版だけにすると、上記 2・3 番目の
検査が FAIL する。**1 引数版は残す**。この制約は C09S-1〜C09S-6 の受入れ範囲を
変えないためのものである。

### 10.4 再試行制御を製品クラスのメンバーにしない理由（第 6 版）

`SessionInitRetryState` は `workerThreadMain` のローカル変数にする。
クラスのメンバーにしない理由は 3 つ。

1. 学習ワーカーだけが読み書きする状態であり、`sessionMutex` の保護対象に
   含める必要がない（含めると不要な競合を作る）。
2. クラスのレイアウトを変えない。`NoiseShaperLearner` はオーディオ経路から
   参照されるため、メンバー追加は最小にする。
3. ワーカーが終了すれば状態も消える。`stopLearning()` / 再 `start()` で
   古いバックオフが残らない。

`SessionInitRetryState` 自体は `SessionInitRetryPolicy.h` の純粋型であり、
追加のヒープ確保もスレッドも持たない。`std::optional<SessionSignature>` も
ローカル変数であり、`sizeof` は署名 1 個分だけ増える（ワーカーのスタック上）。

## 11. 残存リスク

1. **rollback の機会損失**: セッションが変わると rollback を拒否するため、
   復旧できない場合がある。意図した動作（誤った State を適用しない）だが、
   復旧成功率は下がる。
2. **`sessionId == 0` の厳格化**: 0 を一切許可しないため、DSP 未確定の間に
   取得した snapshot は常に無効になる。安全側だが、起動直後の rollback は
   効かない。
3. **呼び出し元 0 件**: `notifyHealthyPublication()` を有効化するまで本設計の
   効果は発現しない。RB-9 で事実を固定する。
4. **bankIndex の意味**: 学習モードを変えると bankIndex も変わるため、
   モード切替後の rollback は拒否される。安全側の設計である。
5. **正本統合の回帰リスク**: `sessionSampleRate` の `double` を `int` の正本へ
   統合するため、非整数のデバイスレートを扱う構成では丸めが変わり得る。
   現行の `captureSessionSignature()` が既に `+0.5` で整数化しているため
   実害は無いが、実装時に §6.7 の 3 点を確認する。
6. **fallback 修正の挙動変化（第 4 版で追加）**: `sampleRateHz <= 0` かつ
   `adaptiveCoeffBankIndex >= 10` のとき、現行は 768000 Hz を fallback にして
   いた（`getAdaptiveSampleRateBankHz()` の内部 clamp による）。第 4 版は
   成分分解で正しいサンプルレートを使う。**これは意図した挙動修正**であり、
   `sampleRateHz > 0` の通常経路には影響しない。RB-14 で固定する。
   ただし「業務上 768000 Hz で学習していた」運用があれば値が変わるため、
   実装時に `--cli-log-file` のログで fallback 経路の発火有無を確認する。
7. **範囲外 bank での学習レート（第 4 版で追加・第 6 版で変更）**: `sampleRateHz <= 0`
   かつ bank が範囲外のとき、`normalizeSessionSignature()` は sampleRate を
   実デバイスレートで埋めるが bank は範囲外のまま残す。第 6 版では
   `resetLearningSession()` が §4.7.2 の検査 3 でこれを `Failed` にするため、
   そのセッションは学習を開始しない。第 5 版の「学習は開始できるが rollback は
   拒否」から変更した理由は、範囲外 bank の署名を `Active` にすると保持して
   いる State のバンクが確定しないためである。RB-14 が正規化の結果を、
   RB-30 が `Failed` を固定する。
8. **境界値の重複定義（第 4 版で追加）**: `kRollbackCoeffBankCount = 180` を
   `AudioEngine.h` の `kNumAdaptiveCoeffBanks` と別に持つ。ヘッダ依存を
   切るための意図的な重複であり、`static_assert`（§6.9）と RB-13 で一致を
   固定する。片方だけ変更するとコンパイルが通らない。
9. **範囲外 bank での resume 読み込み（第 4 版で追加・第 6 版で変更）**:
   範囲外 bank では `getAdaptiveNoiseShaperState()` による resume をスキップする
   （§6.2.2）。第 6 版では §4.7.2 の検査 3 により、そもそも `Active` に
   ならないため resume 経路へ入らない。**第 5 版はこのとき「初期係数から学習を
   開始し、rollback だけ拒否する」としていたが、第 6 版は学習自体を開始しない。**
   したがって当該セッションは `Failed` のままで、再試行ゲート（§4.7.4）が
   署名かレートの変化を検出するまで学習しない。安全側の設計である。
10. **フックのリンク依存（第 4 版で追加）**: `CONVOPEQ_C09S7_ROLLBACK_TEST` を
   定義するターゲットがフック本体を定義し忘れるとリンクエラーになる。
   これは意図した設計（実行時に無音で無効化されるより、ビルド時に落とす）だが、
   Harness のソース一覧を編集するときに注意が要る。

11. **レート不明時の学習拒否（第 5 版で追加）**: §6.2.3 の 3 段 fallback が
   すべて失敗すると、そのセッションは学習を開始しない（`Status::Error`）。
   これは 0 Hz を後続へ渡さないための fail-closed であり、意図した挙動である。
   発生し得るのは「`releaseResources()` 直後（`currentSampleRate == 0.0`）かつ
   署名の sample rate が 0 かつ bank が範囲外」という組み合わせだけで、
   通常運用では到達しない。実装時に `--cli-log-file` で
   `Learning session rejected: no valid sample rate` の出現有無を確認する。

12. **内部整合性検査の保守性（第 5 版で追加）**: `RollbackSessionMatch.h` は
   `AudioEngine.h` を include しないため、代表値テーブル（10 個の Hz）と
   bitDepth の対応規則を **純粋ヘッダ側に複製**する。定数は `static_assert`
   で一致を固定するが、代表値テーブルの中身と `getAdaptiveBitDepthIndex()` の
   規則は値の比較では自動検証できない。RB-21 / RB-23 で代表値の境界を固定し、
   実装時に`AudioEngine.Learning.cpp` の 2 関数と突き合わせる（§6.7-7）。

13. **取得整合性の残存窓（第 5 版で追加）**: §4.5.3 のとおり、二重読み +
   整合性検証でも「rate の変化が srBank を変えない範囲」では bankIndex の
   遅れを検出できない。ただしその場合 srBank が変わらないため実害がない。
   この論証は「rate → bankIndex の書き込み順」に依存する。実装時に
   `selectAdaptiveCoeffBankForCurrentSettings()` の呼び出し位置が変わっていない
   ことを確認する（§6.7-8）。

14. **取得失敗時の学習停止（第 6 版で追加・問題 A）**: `Unstable` が 3 回続くと
    そのセッションは学習を開始しない（`Failed`）。設定変更が激しい環境では
    学習機会を失う。これは 0 Hz や bank 0 の捏造より安全側であり、意図した
    挙動である。実装時に `--cli-log-file` で
    `Learning session rejected: unstable session signature` の出現頻度を確認する。

15. **`Failed` が続く間の rollback 拒否（第 6 版で追加・問題 B）**:
    `Failed` の間は rollback が拒否される。`Failed` が続く長さは失敗の種類と
    再試行の成否で変わる。`Unstable` が続く間は初期化を試みないため `Failed` の
    ままであり、`Captured` に戻れば条件変化として再試行する（§4.7.4 条件 2）。
    レート不明・不整合も、条件変化またはバックオフ満了で再試行し、成功すれば
    `Active` へ回復する。連続失敗時の再試行は 250 ms〜5 s の上限付き
    バックオフに従う（§11-17）。どちらの場合も rollback は `Failed` の間ずっと
    拒否される。UI からの明示再初期化は設計に含めない。

16. **`SessionLifecycle` の状態追加コスト（第 6 版で追加）**: `SessionState` を
    1 つの構造体にしたため、`SessionSignature` を直接公開していた箇所
    （`captureLearnedStateSnapshot()` など）は `lifecycle` の検査を伴う。
    検査漏れは RB-27 / RB-30 で検出するが、新しい参照箇所を追加するときは
    「`Active` のときだけ署名を読む」規則を守る必要がある。

17. **失敗セッションでの再試行（第 6 版で追加・問題 A）**: 初期化に失敗すると、
    ワーカーは `activeSession` を持たず、§4.7.4 のゲートに従って再試行する。
    同一条件の連続失敗では 250 ms → 500 ms → 1 s → 2 s → 4 s → 5 s と間隔を
    空け、定常状態は 5 秒に 1 回である。条件の変化は次回のゲート評価時に判定する
    ため、待機中に条件が回復しても最大 5 秒の遅延が生じる（§4.7.4）。
    `Failed` の間は学習処理（drain / build / evaluate）を呼ばない。
    停止要求は待機中でも次のスライス境界（実装値 25 ms、RB-35 の合格上限は
    200 ms）で確認する。25 ms という実時間は保証しない。
    実装時は `--cli-log-file` で
    `Learning session rejected: ...` の出現頻度を確認する。
    この再試行は §11-15 の記述と整合する。15 は「rollback を追加の手段で
    回復させない」話であり、17 は「学習セッション初期化の再試行」の話である。

18. **再試行の条件検出漏れ（第 6 版で追加）**: 再試行ゲートは、署名の 3 要素と
    engine rate の変化だけを「条件変化」として検出する。`ditherBitDepth` や
    bank は署名に含まれるため検出できるが、`selectAdaptiveCoeffBankForCurrentSettings()`
    の将来変更や、代表値テーブルの変更は署名の見た目を変えずに意味を変え得る。
    その場合はバックオフ満了（最大 5 秒）で 1 回試すため、永久に再試行不能には
    ならない。条件検出を増やす場合は、`SessionInitRetryInput` に外部条件を
    追加し、RB-33 の表を拡張する。

## 12. 未解決事項（実装前に Owner 判断を要する）

第 4 版で C09S7-9〜C09S7-13 のうち 4 件が確定した。残る判断は 1 件である。
第 6 版では、追加した設計判断（§12.5）をすべて「Owner 判断を要さない」範囲に
置いた。判断を要するのは C09S7-9 だけである。

### 12.1 確定した事項（Owner 判断 2026-12-04）

| ID | 事項 | 確定内容 |
|---|---|---|
| C09S7-10 | テスト用フックの配置 | **製品オブジェクトへの常設は不承認**。`CONVOPEQ_C09S7_ROLLBACK_TEST` によるコンパイル時シームとする（§5.4） |
| C09S7-11 | `LearnedStateSnapshot` に `adaptiveCoeffBankIndex` を追加 | **承認**。保存ジョブは同フィールドを参照しない（§10.2） |
| C09S7-12 | 不一致ログ | **承認**。`diagLog` 1 行、Recovery 世代＋reason で頻度制限。`m_restoreGeneration_` は `std::atomic<uint64_t>` として安全に取得する（§8） |
| C09S7-13 | RB の opt-in 入口名 | **`CONVOPEQ_C09S7_ROLLBACK_TEST` を承認**（§9.8） |

### 12.2 残る未決事項

| ID | 事項 | 本書の案 | 状態 |
|---|---|---|---|
| C09S7-9 | 実装開始の可否 | 本書は設計のみ。実装は別途承認 | **保留**（Owner が第 6 版を確認後に判断） |
| 7 | バックオフ待機中の条件変化による最大 5,000 ms の遅延を、仕様として許容してよいか | 待機中は条件を監視しない（§4.7.4）。遅延の上限は 5,000 ms | **未確認**。指示に「即時 wake する機構は追加しない」とあるが、「5 秒の遅延を許容する」ことの明示承認は確認できていない。設計は「監視しない」で固定し、遅延の許容可否だけを残す |
| 8 | `kSessionInitRetryMaxDelayMs = 5000` を製品仕様として確定してよいか | 設計上の上限として 5,000 ms を置く。初回 250 ms、倍率 2 の上限 | **Owner 判断待ち**。5,000 ms は「バックオフの最大待機候補」であり、製品仕様としての許容は未確定。25 ms / 200 ms とは意味が別（§4.7.4 の表） |

### 12.3 第 5 版で新たに生じた確認事項

Owner 判断ではなく、実装時の確認事項である。

| # | 事項 | 確認方法 |
|---|---|---|
| 1 | 第 3 版の bank 上限 10 という記述が他の文書に残っていないこと | `grep -rn "kAdaptiveNoiseShaperSampleRateBankCount" doc/` で設計記述を確認 |
| 2 | fallback 修正が既存運用の学習レートを変えないこと | `--cli-log-file` のログで fallback 発火有無を確認（§11-6） |
| 3 | `kRollbackCoeffBankCount` と `kNumAdaptiveCoeffBanks` の一致 | `static_assert`（§6.9）と RB-13 / RB-23 |
| 4 | 代表値テーブルと bitDepth 規則が `AudioEngine.Learning.cpp` と一致すること | §6.7-7。実装時に 1 行ずつ突き合わせ |
| 5 | 書き込み順（rate → bankIndex）が維持されていること | §6.7-8。`selectAdaptiveCoeffBankForCurrentSettings()` の呼び出し位置 |
| 6 | `captureSessionSignature()` の呼び出し元が音声スレッドに無いこと | §6.7-9。`grep -rn captureSessionSignature src/` |

### 12.4 第 5 版で確定させた設計判断（Owner 判断を要さない）

| 項目 | 判断 | 根拠 |
|---|---|---|
| 0 Hz / 非有限レートの扱い | **初期化拒否**（fail-closed）。代替値を捏造しない | §6.2.3。誤ったレートで学習した係数を作らないため |
| fallback の優先順 | 署名値 → 有効 bank の代表値 → 実デバイスレート → 拒否 | §6.2.3。有効 bank の代表値は確定情報であり、実デバイスレートはティアダウン中に 0 になる |
| 内部整合性の判定 | snapshot 側・current 側を独立に検査し、両方整合のときだけ 4 要素を比較 | §4.3.2。両側に同じ不整合値が入る穴（RB-19）を塞ぐ |
| `RollbackMatchResult` の enum | **追加しない**。内部不整合は `InvalidSnapshotSession` / `InvalidCurrentSession` に含める | §4.4。既存 RB-6/7/11/12 の期待値を変えないため |
| sampleRate ⇔ srBank の判定 | 「最近傍 bank が一致するか」で判定。完全一致にしない | §4.3.4。`resolveAdaptiveCoeffBankIndex()` が最近傍であり、丸め差を吸収する必要がある |
| bitDepth ⇔ bdIdx の判定 | `getAdaptiveBitDepthIndex()` と同じ規則（16→0 / 24→1 / 32→2） | §4.3.3 |
| 16 bit fallback | 維持する | §4.3.3。既存挙動を変えない |
| 取得整合性 | 二重読み + 取得状態（`Captured` / `Unstable`）で表す。RT に mutex を足さない | §4.5.2 |
| `static_assert` | **採用**。`NoiseShaperLearner.cpp`（`AudioEngine.h` include 済み）に 4 本 | §6.9 |

### 12.5 第 6 版で確定させた設計判断（Owner 判断を要さない）

| 項目 | 判断 | 根拠 |
|---|---|---|
| 取得失敗の表現 | `SignatureCaptureResult`（`status` + `signature`）を返す。全 0 の署名で失敗を表さない | §4.5.2。問題 A の直接原因を除去する |
| 取得ループの判定 | 2 読みの一致（stability）だけを見る。内部整合性は公開前のゲートで判定する | §4.5.2、§4.7.2。取得と妥当性を分離し、実測値を捏造値で置き換えない |
| 署名の保持 | `SessionState`（`lifecycle` + `signature` + `generation` + `lastFailure`）に統合する | §4.6。問題 B を型で防ぐ |
| セッション切替時の扱い | 開始時に `Initializing` へ遷移し署名を全 0 にする。成功時だけ `Active` と新署名を公開する | §4.6.1。前セッションの署名を残さない |
| 初期化失敗時の扱い | `Failed` にし、署名を全 0・`lastFailure` に理由を記録する。学習処理は呼ばない | §4.6.3、§4.7.3。誤った署名を公開しないことを優先する |
| 初期化失敗後の再試行 | 条件変化・取得安定化・外部レート回復・バックオフ満了を、次回のゲート評価時に判定して再試行する。待機中は条件を監視しない | §4.7.4。空転を防ぎつつ、条件回復で再試行できるようにする。待機の上限は 5,000 ms（許容の明示承認は未取得。§12.2-7） |
| バックオフ | 初回 250 ms、倍率 2、最大 5,000 ms。成功または実際の条件変化（次回評価時）で 250 ms に戻す | §4.7.4、RB-34 |
| 失敗理由の保持 | `errorMessage` の文字列ではなく `SessionInitFailureReason` を `SessionState.lastFailure` に持つ | §4.6、§4.7.4。文言変更に依存しない |
| ワーカーの有効セッション | `std::optional<SessionSignature>` にし、失敗時に `reset()` する | §4.7.3。`Failed` 中に旧セッションで学習しない |
| resume の意味 | `initialResume`（初回起動値）と `retryState.resume`（失敗系列の直前値）を分ける。選択は `nextAttemptResume()` | §4.7.3.1。初回失敗後もセッション変更後の再試行も、直前の意味を保つ |
| 比較用の型（第 8 次改訂で更新） | `toKey()` で `RollbackSessionKey` にそろえ、`evaluateSessionInitRetry()` が 1 回だけ正規化した `normalizedCandidate` を `sameSessionForCompare()` と `advanceDrainSession()` に渡す | §4.7.3.1。宣言とコード例の型を一致させ、正規化の実行を 2 か所（`evaluateSessionInitRetry()` / `makeInitialRetryState()`）に限定する |
| 停止応答の数値 | 25 ms は実装のスライス幅、200 ms は RB-35 の合格上限。25 ms の実時間は保証しない | §4.7.4、§9.12.3。設計値と実測の上限を混同しない |
| Multi-start | 初回成功後に 1 回だけ実行する。初回失敗時は実行しない | §4.7.3 |
| 範囲外 bank の初期化 | `Failed` にする（学習を開始しない） | §4.7.2。第 5 版の「学習はするが rollback は拒否」から変更 |
| RB-22 の位置づけ | 補助的な競合検出。PASS を完全な一貫性の証明にしない | §9.7.2。確率的テストの限界を明記する |
| deterministic test | 取得段階とライフサイクル遷移のフックで順序を固定する（RB-28 / RB-29） | §9.10。競合を確率ではなく順序で再現する |
| テスト用フック | 3 つともコンパイル時シームの内側。製品ビルドに待機点を置かない | §9.10.1、RB-31 |

### 12.6 第 8 次改訂で確定させた設計判断（Owner 判断を要さない）

| 項目 | 判断 | 根拠 |
|---|---|---|
| 正規化済み candidate の共有 | `evaluateSessionInitRetry()` が `SessionInitRetryEvaluation` を返し、`normalizedCandidate` を比較・HardReset 判定・失敗記録で共有する。ワーカーは正規化しない | §4.7.3.1、RB-43、RB-32 B-17。0 Hz fallback で比較側と HardReset 側が食い違わない |
| HardReset 後の wildcard の保持 | `DrainSessionState` を周をまたいで保持し、`Unstable` では候補を参照しない。解除は論理セッション変更・`activeSession` 喪失・終了だけ | §4.7.3.2、RB-42。`Captured` 1 回では旧 DSP の遅延ブロックの枯渇を観測できない |
| `activeSession` の不変 | `sessionId` を 0 に書き換えない。wildcard は drain 専用のローカル状態に閉じる | §4.2（rollback の現在側署名は 0 を無効とする）、RB-32 D-9、RB-42 S-8 |
| 2 回目以降の HardReset | `lastObservedSessionId` と `hardResetGeneration` で区別する。drain ID は 0 のまま | §4.7.3.2、RB-42 #5 |
| 5,000 ms の扱い | 変更しない。製品仕様化・遅延許容は Owner 判断待ちのまま | §12.2-7 / §12.2-8。第 8 次改訂の承認範囲外 |

## 13. 再レビュー結果（第 5 版・設計自己点検の記録）

> **履歴**: 本章は第 5 版時点の自己点検記録である。第 6 版の自己点検は §18 にあり、
> 本章は削除せず履歴として保持する。章内の「RB-15〜RB-22」などの記述は
> 第 5 版当時の範囲を指す。

実装開始前に、本書を次の観点で点検した。すべて本文へ反映済みである。

### 13.1 Owner 追加指示（2026-12-04）への対応

| 指示 | 反映 | 判定 |
|---|---|---|
| 0 Hz 問題の修正 | §6.2.3 の 3 段 fallback + 初期化拒否 | 満たす |
| `std::isfinite(rate) && rate > 0.0` の明示 | §6.2.3 の表とコード | 満たす |
| 0 / 負数 / NaN / 無限大を学習レートにしない | §6.2.3 の表、RB-14 拡張 | 満たす |
| 不正 bank を clamp しない | §6.2 規則 1（第 4 版から維持） | 満たす |
| fallback 失敗で不正 bank を有効扱いしない | §6.2.3（bank は範囲外のまま）+ §4.3.2 | 満たす |
| 実デバイスレート取得不能時の方針確定 | 初期化拒否（fail-closed）に確定 | 満たす |
| SessionSignature 内部整合性の独立検証 | §4.3.2〜§4.3.5 | 満たす |
| sampleRate ⇔ srBank を現行規則に合わせる | §4.3.4（最近傍・同距離は小さい bank） | 満たす |
| bitDepth ⇔ bdIdx の対応 | §4.3.3（16→0 / 24→1 / 32→2） | 満たす |
| modeIdx の範囲と分解順序 | §4.3.5（範囲外は分解しない） | 満たす |
| 独立 mode フィールドの有無の確認 | 「存在しない」と実測・明記（§4.3.5） | 満たす |
| snapshot/current 両方の検証順序 | §4.4 の 5 段判定 | 満たす |
| enum 追加の必要性の明記 | 追加しない理由を §4.4 に記載 | 満たす |
| captureSessionSignature の取得整合性 | §4.5（二重読み + 検証 + 再取得） | 満たす |
| 設定更新経路の調査 | §4.5.1 の表（実測） | 満たす |
| RT に mutex を追加しない | §4.5.2（atomic 読みのみ） | 満たす |
| 完全な一貫性が無理な場合の制約明示 | §4.5.3 と §11-13 | 満たす |
| RB-15〜RB-22 の追加 | §9.7 | 満たす |
| RB-1〜RB-14 を保持 | 改番・削除なし（§9 冒頭に明記） | 満たす |
| static_assert の検討 | 採用（§6.9）。宣言位置と名前空間を実測 | 満たす |
| `AudioEngine::kNumAdaptiveCoeffBanks` を使わない | §6.9.1 に「存在しない」と明記、RB-23 | 満たす |
| RB-13 との役割分担 | §6.9.3 の表 | 満たす |
| 既存条件の維持 | §7 の全項目を変更していない（§13.3 で再確認） | 満たす |

### 13.2 第 5 版の自己点検で見つけて直した点

| # | 見つけた問題 | 修正 |
|---|---|---|
| 1 | §6.2.3 を §6.2.1 の直後に挿入してしまい、正規化規則の表と `bitDepth` fallback の説明の間に割り込んだ | 節の順序を直し、§6.2.2 の後（§6.3 の前）へ移動した |
| 2 | §6.2 の「第 3 版からの修正点 3」が第 4 版の古い fallback 記述のままだった | 3 段 fallback を参照する記述へ更新した |
| 3 | §9.7 と §9.8 の番号が衝突し、「各 RB の実行形態」の見出しが消えていた | §9.7（新規）/ §9.8（実行形態）/ §9.9（既存テストへの影響）へ振り直した |
| 4 | §4.3.3〜§4.3.5 を `###` で書いていた（§4.3 の子であるべき） | `####` へ修正した |
| 5 | §9 の見出しが「RB-1〜RB-14」のままだった | 「RB-1〜RB-23」へ更新し、RB-1〜RB-14 を保持すると明記した |
| 6 | RB-14 の既存 8 ケース表と、追加する 0 Hz ケース表が別々になっていた | §9.7.3 に統合表として示し、既存ケースを保持した |

### 13.3 必須条件の再確認（第 4 版から全項目維持）

| 観点 | 点検内容 | 結果 |
|---|---|---|
| 4 要素の同一性 | `sessionId` / `sampleRateHz` / `bitDepth` / `adaptiveCoeffBankIndex` | 維持（§4.1） |
| `sessionId == 0` | 両側 0 でも拒否 | 維持（§4.2、RB-6 / RB-7） |
| 単一 `sessionMutex` 区間 | 照合と適用を一体化 | 維持（§5.2） |
| ロック順序 | `sessionMutex → optimizerMutex` | 維持（§5.3） |
| `setState()` の責務 | 変更しない | 維持（§5.3） |
| 正本の一元化 | `currentSession_`（`SessionState`） | 第 6 版で `lifecycle` と束ねた（§6.1） |
| AudioEngine 側 mutex | `lastKnownGoodNoiseShaper_` 全体 | 維持（§7.1） |
| AudioEngine mutex 保持中の Learner API | 呼ばない | 維持（§7.2） |
| `notifyHealthyPublication()` | 呼び出し 0 件を維持 | 維持（§7.4、RB-9） |
| 不一致時の部分適用 | しない | 維持（§8） |
| 不正 bank の clamp | しない | 維持（§6.2 規則 1） |
| 範囲外 bank の resume | `getAdaptiveNoiseShaperState()` を呼ばない | 維持（§6.2.2） |
| テスト用フック | コンパイル時シームのみ | 維持（§5.4） |
| 保存形式 | `learned_state.xml` を変更しない | 維持（§6.6） |
| bitDepth fallback | 16 bit を維持 | 維持（§4.3.3、§6.2） |
| RB-1〜RB-14 | 改番・削除しない | 維持（§9 冒頭） |

### 13.4 第 4 版の記録（履歴・削除せず保持）

第 4 版で確認した 10 条件（複合バンク番号の有効範囲、clamp 禁止、成分分解、
フックのテストビルド限定、保存形式不変など）は、第 5 版でもすべて維持している。
第 4 版の自己点検で直した 10 点（正規化順序、現在側の定義、初期 fail-closed、
0 Hz 経路、engine API の clamp、自己デッドロック、RB-9 の性質など）も同様に
維持している。詳細は `C09S7-rereview.md` の付録 §9〜§10 にある。

### 13.5 再レビューで残した判断

- `RollbackMatchResult` に enum を追加しない理由は §4.4 に書いた。既存 RB の
  期待値を変えないことを優先した。
- `nearestBankOf()` と `getAdaptiveBitDepthIndex()` の規則を純粋ヘッダへ複製する
  ことは、`AudioEngine.h` を include しない方針の帰結である。`static_assert` は
  定数しか守れないため、代表値の境界は RB-21 で固定する（§11-12）。
- RB-22（取得整合性の並走テスト）は確率的なテストであり、FAIL は欠陥だが
  PASS は完全な一貫性を証明しない。この性質を §9.7.2 に明記した。
- 0 Hz 時に「学習しない」判断は、機会損失を許容する。代替レートを捏造するより
  安全である（§6.2.3、§11-11）。

## 14. Owner 指示への対応表（第 6 版）

### 14.1 2026-12-05 の追加指示（第 6 版の根拠）

| Owner 指示 | 本書の該当 | 判定 |
|---|---|---|
| 問題 A: 取得失敗と bank 0 を区別する | §4.5.2（`SignatureCaptureStatus`）、RB-24 | 満たす |
| A: 3 回失敗を明示的に伝達する | §4.5.2（`Unstable`）、RB-29 | 満たす |
| A: 失敗を bank 0 / 44100 の fallback にしない | §4.6.3、§6.2、RB-24 | 満たす |
| A: 失敗時に `configureEvaluationContexts()` を呼ばない | §4.6.3、RB-24 | 満たす |
| A: 失敗時に初期係数計算をしない | §4.6.3、RB-24 | 満たす |
| A: 失敗時に初期化を拒否する | §4.6.3（`Failed`）、RB-24 | 満たす |
| A: rollback 可能な署名を公開しない | §4.6.2 | 満たす |
| A: `sampleRateHz != 0` で成功判定しない | §4.6.4、RB-29 の構造検査 | 満たす |
| A: 失敗時の戻り値・状態・制御フローを明確化 | §4.6.3、§4.6.4、§4.7.1 | 満たす |
| B: 切替開始時に署名を無効化する | §4.6.1（`beginSessionSwitch()`） | 満たす |
| B: 初期化中は rollback 対象にしない | §4.6.2、RB-26 | 満たす |
| B: 失敗時も無効を維持する | §4.6.3（`Failed`） | 満たす |
| B: 成功時だけ新署名を公開する | §4.6.1（`commitSessionInitialized()`） | 満たす |
| B: 古い署名で rollback を許可しない | §4.6.2、RB-25 | 満たす |
| B: 切替・無効化・失敗・拒否を deterministic test で検証 | RB-25 / RB-26 / RB-27 | 満たす |
| B: A 初期化 → A snapshot → B 切替 → B 失敗 → A snapshot → `applied == false` → `InvalidCurrentSession` → A の State 不復元 → 署名に A が残らない | §9.10.4、`C09S7-test-spec.md` §3 | 満たす |
| B: ロック順序 `sessionMutex → optimizerMutex` の維持 | §5.3、§7.2.1、§17.2 | 満たす |
| B: AudioEngine snapshot mutex との逆向きロックを作らない | §7.2、§7.2.1 | 満たす |
| C: RB-22 を残す | §9.7.2 | 満たす |
| C: RB-22 の PASS を完全な一貫性の証明にしない | §9.7.2、§9.10.6、`C09S7-test-spec.md` §9.6 | 満たす |
| C: 競合タイミングを固定する deterministic test を追加 | §9.10、RB-28 / RB-29 | 満たす |
| C: 混在署名を有効な署名として公開しないことを検証 | RB-28（§9.10.2） | 満たす |
| C: フックを製品ビルドに含めない | §9.10.1、RB-31 | 満たす |
| C: 保証できない範囲を明記し、回数増加で解決扱いしない | §9.10.6、§4.5.3 | 満たす |
| RB-1〜RB-23 を維持し、追加は RB-24 以降 | §9 冒頭、§18.3 | 満たす |
| 初回起動経路の `Failed` ガード漏れを修正 | §4.7.3（`activeSession` を唯一の入口条件、Multi-start を初回成功後へ）、RB-32 A | 満たす |
| 初回失敗時に Multi-start へ進まない | §4.7.3、RB-32 A-3 / A-4 | 満たす |
| 初回失敗時に学習処理へ進まない | §4.7.3、RB-32 A-5 | 満たす |
| 失敗した署名を有効な `activeSession` として扱わない | §4.7.3（`optional` + `reset()`） | 満たす |
| 初回失敗後の待機状態と再初期化条件を明記 | §4.7.3「初期失敗後の待機状態」、§4.7.4 | 満たす |
| 停止要求で再試行を中断 | §4.7.4（`waitForRetryOrStop()`）、RB-35 | 満たす |
| 同一条件での再初期化空転を防ぐ | §4.7.4（再試行ゲート + バックオフ）、RB-33 / RB-34 | 満たす |
| 失敗した署名と失敗理由を保持 | §4.6（`SessionState.lastFailure`）、§4.7.4（`SessionInitRetryState`） | 満たす |
| 条件変化で再試行できる | §4.7.4 条件 2〜4、RB-33 | 満たす |
| 単純な永久拒否にしない | §4.7.4（条件 5 のバックオフ満了） | 満たす |
| バックオフの初期間隔・最大間隔・リセット条件を明記 | §4.7.4 の表、RB-34 | 満たす |
| 再試行中は学習処理に進まない | §4.7.3（`activeSession` 必須）、RB-32 B-4 | 満たす |
| §4.7.2 の範囲外 bank の旧記述を修正 | §4.7.2（第 5 版の判断を履歴として明示） | 満たす |
| 初回経路と再初期化経路を別々に検証 | RB-32 の A / B、`C09S7-test-spec.md` §10.3 / §10.4 | 満たす |
| 構造検査と実行時テストを区別 | §9.11 / §9.12、`C09S7-test-spec.md` の 10.7 節 | 満たす |
| 製品ソース・テスト・`CMakeLists.txt` を変更しない | 本ラウンドは文書のみ（§15） | 満たす |

### 14.1a 2026-12-05 の第 2 次追加指示（第 4 次改訂の根拠・履歴）

| Owner 指示 | 本書の該当 | 判定 |
|---|---|---|
| 待機中の条件変化を検知して即時 wake する機構を追加しない | §4.7.4「条件変化を判定する時点」、§9.12.4（RB-38） | 満たす |
| 「条件変化で即時に再試行」の記述を修正 | §1-11、§4.7.4、§11-17、§12.5、§18.4 | 満たす |
| 条件変化は次回のゲート評価時に判定する | §4.7.4 の表、RB-37 | 満たす |
| 待機中は最大 5 秒の遅延が生じ得る | §4.7.4「遅延の上限」 | 満たす |
| 25 ms スライスは停止検出専用 | §4.7.4「条件変化を判定する時点」、RB-38 検査 3〜4a | 満たす |
| RB-33 の条件変化ケースで「評価時点」と「即時 wake なし」を区別 | RB-37、RB-38 | 満たす |
| `Unstable` + `activeSession` ありの現行設計を維持 | §4.7.3 の規則表、RB-37 A | 満たす |
| 連続シーケンステスト（activeSession あり / なし）を追加 | RB-37 A / B | 満たす |
| 取得回復と別理由の回復を混同しない | RB-37 の失敗理由別表 | 満たす |
| Multi-start の状態遷移を純粋関数にする | §4.7.5、`MultiStartGate.h`、RB-36 | 満たす |
| 実行可否と pending 更新を分離しない | `MultiStartDecision`（`shouldRun` + `nextPending` を同時に返す） | 満たす |
| 初回失敗で pending 維持、初回成功後にのみ実行 | §4.7.5 の表、RB-36 のシーケンス | 満たす |
| 「実行対象」と「実行成功」を区別 | §4.7.5「実行対象と実行成功の区別」、RB-36 の保証範囲 | 満たす |
| 純粋関数テストだけで Multi-start 内部の成功を保証しない | RB-36 の保証範囲表、RB-32 A（構造） | 満たす |
| RB-32 A の構造検査を維持 | RB-32 A-1〜A-6 を変更しない | 満たす |
| バックオフの 250 ms / 倍率 2 / 最大 5,000 ms を維持 | §4.7.4、RB-34 を変更しない | 満たす |
| RB-34 / RB-35 の目的と期待結果を変えない | RB-34 は既存 9 ケースを維持し、責務確認 3 ケースを追加。RB-35 は既存 3 ケースを維持し、待機中の停止 2 ケースを追加 | 満たす |
| 過去の設計判断・レビュー履歴を削除しない | §17.4 に撤回・追加の履歴を追記 | 満たす |

### 14.1b 2026-12-05 の第 3 次追加指示（第 5 次改訂の根拠）

| Owner 指示 | 本書の該当 | 判定 |
|---|---|---|
| §4.7.3 のコード例の引数数・型・戻り値型・namespace を宣言と一致させる | §4.7.3「正規化の境界」、§4.7.3.1 の正規化の規則、RB-32 B-11〜B-16 | 満たす |
| 変換方向（`SessionSignature` → `RollbackSessionKey`）と比較関数の引数型を固定する | §4.7.3 の 3 段、§5.3.1 の `toKey()`、RB-32 B-11〜B-16 | 満たす |
| resume を「初回起動 resume」と「失敗系列で維持する resume」に分離する | §4.7.3.1 の 8 段シーケンス、`nextAttemptResume()`、RB-39 | 満たす |
| 必須シーケンス（初回 false → A 成功 → B 変更 → B 再初期化 true → B 失敗 → `activeSession.reset()` → 次回再試行も true → 成功）を固定する | §4.7.3.1、RB-39 §17.3 | 満たす |
| 「再試行は初期化のやり直しなので `resume=true`」の旧記述を修正する | §4.7.3「`resume` の扱い」、§17.7 の 2 行目（履歴として明示） | 満たす |
| RB-33 #12 の期待値を正規化の優先順位と一致させる | §9.12.1 #12 を `Wait` に修正、#12a を追加 | 満たす |
| 条件 4 の検証目的と #8 との重複を明記する | §4.7.4「正規化の優先順位が条件 3 と条件 4 の分担を決める」、§9.12.1 の #12a の説明 | 満たす |
| 25 ms / 200 ms / 実時間保証なしの 3 つを統一する | §1-11、§4.7.4、§9.12.3、§11-17、RB-35 | 満たす |
| RB-36〜RB-38 と既存 RB を削除・簡略化しない | §17.7 の「削除・改番した RB は無い」、§9.12.6 | 満たす |
| 5,000 ms の許容は Owner 判断待ちのままにする | §12.2-7（未確認のまま） | 満たす |

### 14.2 2026-12-04 の追加指示（第 5 版の根拠・履歴）

| Owner 指示 | 本書の該当 |
|---|---|
| 0 Hz を後続処理へ渡さない | §6.2.3、RB-14 拡張 |
| `std::isfinite(rate) && rate > 0.0` | §6.2.3 |
| 実デバイスレート不能時は fail-closed | §6.2.3（初期化拒否） |
| 単なる置換ではなく正当化を説明 | §6.2.3（置換しない理由） |
| 内部整合性を両側で独立検証 | §4.3.2、§4.4 |
| sampleRate ⇔ srBank は現行規則に合わせる | §4.3.4 |
| bitDepth ⇔ bdIdx の対応と 16 bit fallback 維持 | §4.3.3 |
| modeIdx の範囲と分解順序 | §4.3.5 |
| 独立 mode フィールドの有無を確認 | §4.3.5（存在しない） |
| 5 段の判定順序 | §4.4 |
| 拒否時に部分適用・session 書き換えをしない | §8（第 4 版から維持） |
| 取得整合性の設計 | §4.5 |
| 設定更新経路の調査 | §4.5.1 |
| RT に mutex を追加しない | §4.5.2 |
| 完全一貫が無理な場合の制約明示 | §4.5.3、§11-13 |
| RB-15〜RB-22 の追加 | §9.7 |
| RB-1〜RB-14 を保持 | §9 冒頭 |
| static_assert の検討と配置 | §6.9 |
| `AudioEngine::kNumAdaptiveCoeffBanks` を使わない | §6.9.1、RB-23 |
| RB-13 との役割分担 | §6.9.3 |
| 製品ソース・テスト・CMakeLists を変更しない | 本ラウンドは文書のみ（§15） |

### 14.3 2026-12-04 の当初指示（維持）

| Owner 指示 | 本書の該当 |
|---|---|
| 方針 2 を条件付き採用 | §3 |
| 4 要素すべての一致を要求 | §4.1 |
| `sessionId == 0` は両側 0 でも拒否 | §4.2、§4.4、RB-6 / RB-7 |
| 照合と適用を単一 `sessionMutex` 区間で実行 | §5.2 |
| `sessionMutex → optimizerMutex` の維持 | §5.3 |
| `setState()` の責務を変更しない | §5.3 |
| RB-8 を両順序で deterministic に検証 | §9.3 |
| `SessionSignature` を 4 要素の唯一の正本に | §6.1〜§6.3 |
| 個別メンバーの廃止と参照監査 | §6.4、§6.5 |
| 正規化規則の一元化 | §6.2 |
| 保存形式・永続化動作を変えない | §6.6、§10.2 |
| snapshot に 4 要素を追加 | §7.1 |
| snapshot 全体の mutex 保護 | §7.1、§7.2 |
| AudioEngine mutex 保持中に Learner API を呼ばない | §7.2、§7.3 |
| `notifyHealthyPublication()` の呼び出しを追加しない | §7.4、§9.4、RB-9 |
| 不一致は拒否＋制限付きログ、部分適用しない | §8 |
| RB-1〜RB-9 を設計・テスト仕様へ反映 | §9.1 |
| RB-10〜RB-14（境界値・fallback・フック検査）を追加 | §9.5、§9.6 |

## 15. 本ラウンドで変更していないもの

| 対象 | 状態 |
|---|---|
| 製品ソース（`src/NoiseShaperLearner.h/.cpp`、`src/audioengine/AudioEngine.h`、`.CtorDtor.cpp`、`.Timer.cpp` ほか） | **変更なし** |
| テストコード（`C09SaveStructuralTests.cpp`、`PublishPipelineIntegrationTests.cpp` ほか） | **変更なし** |
| `CMakeLists.txt` | **変更なし** |
| Phase B の測定・測定バイナリ・`settings.json`・`campaign3.csv` | **変更なし** |
| `notifyHealthyPublication()` の呼び出し追加 | 段階10 で実装（`onPublishCommitted` の 1 件のみ） |
| 段階9 の設計（Producer 接続の設計・仕様・テスト計画） | 文書のみ（製品コードは段階9 では未変更） |
| C09S-7 の製品実装開始 | **未実施** |
| Git（commit / push / merge / reset / clean / stash / branch 切替） | **未実施** |

### 15.1 参照先の定義（第 6 次改訂）

`C09S7-test-spec.md` の節番号は同書の現在の構成に従う。
`onSessionLifecycleChanged` の引数型 `int` の理由は
**`C09S7-test-spec.md` §1.5 の表の直後**にある（同書 §21.1 の項目 3 にも
同じ記述がある）。設計書内から参照するときは `C09S7-test-spec.md` の §1.5 を
正とする。旧版が指していた「本書 15.1 節 項目 3」は RB-37 の節であり、該当しない。

### 15.2 本ラウンドで実行していない検証（第 6 次改訂）

| 項目 | 状態 |
|---|---|
| 製品コードのコンパイル | **未実行** |
| 製品コードの実行・ctest | **未実行** |
| 新設 RB（RB-40 / RB-41 / RB-42 / RB-43）の実装 | **未実行**（仕様のみ） |
| 既存 RB の再実行 | **未実行** |
| `ConvoPeq.md` の再生成 | **未実行**（§15 のとおり） |

したがって、本改訂は「文書の静的整合性」までしか保証しない。
実装時に RB-40 / RB-41 / RB-42 / RB-43 のテストを新規に追加する必要がある。

`ConvoPeq.md` は第 5 版の作業時に再生成し、サイズと SHA-256 を記録したうえで
作業前の版へ完全復元した（§16）。**第 6 版の作業では `ConvoPeq.md` を
再生成していない。** したがって AGENTS.md §5 の分割・再結合・Dropbox コピーは
第 6 版では発生しない。第 5 版時に適用しなかった理由は §16.6 のとおりで、
記録されていない。

## 16. 作業開始時の再生成記録（2026-12-04 監査指摘により訂正）

> **履歴**: 本章は第 5 版の作業時の記録である。第 6 版の作業では `ConvoPeq.md` を
> 再生成していない（§15）。本章は削除せず履歴として保持する。

> **訂正の範囲**: 本章は作業記録の訂正であり、**設計内容（§1〜§15）は変更していない**。
> 初版には次の 4 点の不備があった。(1) 再生成物を後続検証で参照せず、保全もしなかった
> ことを書いていなかった。(2) Generated 時刻を記録していなかった。(3) 再生成直後の
> FRESH と復元後の正本の STALE を区別していなかった。(4)「`git diff --stat` も空」は
> 誤りだった（パス無しでは空にならない）。詳細は `C09S7-audit-record.md`。

### 16.1 生成物の実測値

| 版 | ファイル数 | EOL | サイズ | SHA-256 |
|---|---:|---|---:|---|
| 作業前・復元後（正本） | 452 | LF | 8,539,162 B | `f74b15b7d90b41b75f59aa1a0be0bb53afae23ddbd7b0c3f69b171c2a137438b` |
| 再生成版（LF 換算） | 466 | LF | 8,862,802 B | `5eacf6ad257046af13125bb62f30a7750e2623a313a2e0b7672a3527f107feaf` |
| 再生成版（Windows 出力実物） | 466 | CRLF | 9,063,582 B | `069b9fad3216a4403bd98d4ca8916c4921919768df64c37d69167f890ca98737` |

- CRLF による増分は 200,780 B（9,063,582 − 8,862,802）。
- 作業前と再生成後実物の差 524,420 B には、ファイル数 +14 と EOL 差が混在する。
  この差をソース内容の増加量として扱わない。EOL を揃えた比較は LF 換算値を用いる。
- EOL 方針との関係: `.gitattributes` は `*.md text eol=lf`、
  `scripts/preflight/verify_canonical_source.ps1` は既定 `NORMALIZED_LF` を
  正常形とする。一方 `output_sourcecode_markdown.py:160` は
  `open(out_path, 'w', encoding='utf-8')` で開くため Windows では CRLF を出力する。
  生成直後のファイルは正本の正常形（LF）と EOL が異なる。復元で LF の作業前版に
  戻したため、この不整合は発生していない。

### 16.2 Generated 時刻と再現性

- Generated: `2026-12-04 20:28:16`
- 対象ルート: `C:\VSC_Project\integ\ConvoPeq`
- 対象ファイル数: 466
- この時刻を使った再構成で、上表のサイズ・SHA-256 が一致した（再現性の確認）。
- この一致は、過去のコマンド実行時刻そのものが暗号学的に証明されたことを意味しない。

### 16.3 再生成物の利用・保全（事実）

| 項目 | 事実 |
|---|---|
| 生成コマンド | `python output_sourcecode_markdown.py --no-archive` |
| プロジェクト内アーカイブへの保存 | していない（`doc/ConvoPeqMD/` に 20:28 の版は無い） |
| 後続の現行ソース実測での参照 | していない。実測は `src/` の実ファイルを直接読んだ |
| 再生成物の実体の保全 | していない |
| 正本の扱い | 作業前の版へ復元（サイズ・SHA-256 とも一致） |

- 引用 13 箇所は実ファイルと照合して一致したが、再生成物を経由した確認ではない。
- **判断**: 「最新の `ConvoPeq.md` を参照する」という要件に対して、この手順は
  一貫性・監査可能性が不足していた。

### 16.4 FRESH / STALE の区別

**再生成直後（当時）**: `NEWER_SRC_COUNT 0` / `STATUS FRESH`

**復元後の現在の正本（2026-12-04 再測定）**:
`baseline Generated 2026-11-29 17:02:52` / `NEWER_SRC_COUNT 62` / `STATUS STALE`

- FRESH は「その時点で検査対象ファイルの mtime が Generated より新しくない」ことの
  判定であり、内容の完全一致や将来の鮮度を保証しない。

### 16.5 復元確認に使ったコマンド（訂正）

| 確認 | コマンド | 結果 |
|---|---|---|
| 追跡状態に変化が無いこと | `git status --porcelain -- ConvoPeq.md` | 空 |
| 未ステージ差分が無いこと | `git diff --stat -- ConvoPeq.md` | 空 |
| パス無しの全体差分（参考） | `git diff --stat` | `48 files changed, 4271 insertions(+), 514 deletions(-)`（既存の未コミット変更） |

初版の「`git diff --stat` も空」は誤りである。空だったのはパス限定の
`git diff --stat -- ConvoPeq.md` である。

### 16.6 AGENTS.md §5 との整合性（事実）

| §5 の要求 | 実施 |
|---|---|
| 1 ファイル 2 MB 以下への分割 | **未実施** |
| `split/ConvoPeq_partNN.md` の生成 | **未実施** |
| 再結合による一致確認 | **未実施** |
| Dropbox への成果物コピー | **未実施** |

- 当時の記録から、§5 を適用しなかった理由は確認できない。
  **適用除外の根拠は記録されていない**ものとして扱う。推測で補わない。
- 今回の訂正作業では `ConvoPeq.md` を新たに生成していないため、§5 の要件は発生しない。

## 17. 第 6 版の変更点（問題 A / B / C の解消）

第 5 版からの設計変更を列挙する。**設計内容の変更であり、製品ソースは変更していない。**

### 17.1 問題 A: 取得失敗が bank 0 に化ける

| # | 第 5 版 | 第 6 版 | 該当 |
|---|---|---|---|
| A-1 | 3 回失敗で全フィールド 0 の `SessionSignature` を返す | `SignatureCaptureResult` を返し、`status == Unstable` で失敗を表す | §4.5.2 |
| A-2 | 取得失敗と bank 0 を区別できない | `status` で区別する。`signature` は `Captured` でのみ有効 | §4.5.2 |
| A-3 | 全 0 の署名を正規化して初期化に進む | `Unstable` は正規化しない。初期化を拒否する | §4.6.3、§6.2 |
| A-4 | 0 Hz でも bank 0 の代表値 44100 で初期化し得る | `Failed` にし、44100 のセッションを作らない | §4.6.3 |
| A-5 | 失敗時も `configureEvaluationContexts()` を呼び得る | 失敗経路では呼ばない（検査を先に置く） | §4.6.3 |
| A-6 | 失敗時も初期係数計算を実行し得る | 失敗経路では実行しない | §4.6.3 |
| A-7 | rollback 可能な署名を公開し得る | `Active` のみが rollback 対象。失敗時は `Failed` | §4.6.2 |
| A-8 | `sampleRateHz != 0` を成功条件にし得る | 成功条件は `status == Captured` と整合性ゲートのみ | §4.6.4、§4.7.2 |

**取得ループから `isConsistentSessionKey()` を外した**ことも問題 A の解消に含む。
第 5 版は「安定だが不整合」を再取得条件にしていたため、3 回後に全 0 へ
置き換わり bank 0 化を招いた。第 6 版は取得（stability）と内容の妥当性
（consistency）を分離し、後者を §4.7.2 のゲートで判定する。

### 17.2 問題 B: 初期化失敗時に前の署名が残る

| # | 第 5 版 | 第 6 版 | 該当 |
|---|---|---|---|
| B-1 | `currentSessionSignature_` を単独で保持 | `SessionState`（`lifecycle` + 署名）に統合 | §6.1 |
| B-2 | 切替開始時に無効化しない | `beginSessionSwitch()` で `Initializing` にし、署名を全 0 にする | §4.6.1 |
| B-3 | 初期化中も前の署名で照合し得る | `lifecycle != Active` は `InvalidCurrentSession` | §4.6.2 |
| B-4 | 失敗時は「更新しない」だけで前の値が残る | `abortSessionInitialization()` で `Failed`。署名は全 0 のまま | §4.6.3 |
| B-5 | 成功時にだけ新署名を公開する保証が弱い | `commitSessionInitialized()` で `Active` と署名を同時公開 | §4.6.1 |
| B-6 | 古い署名で rollback が許可され得る | B-2〜B-4 により許可されない | §4.6.2、RB-25 |

**ロック順序は変更しない**。`sessionMutex → optimizerMutex` を維持し、
`learnerSnapshotMutex_` との入れ子を作らない（§5.3、§7.2.1）。
`beginSessionSwitch()` / `commitSessionInitialized()` /
`abortSessionInitialization()` は `sessionMutex` 保持中に呼ぶ private 関数であり、
内部で別の mutex を取らない。AudioEngine 側 snapshot mutex を保持したまま
Learner API を呼ぶ経路も追加しない（§7.2）。

### 17.3 問題 C: RB-22 が確率的である

| # | 第 5 版 | 第 6 版 | 該当 |
|---|---|---|---|
| C-1 | RB-22 の PASS を一貫性の証拠として扱い得る | 補助的な競合検出と明記。PASS は完全な一貫性を証明しない | §9.7.2 |
| C-2 | 競合タイミングを固定するテストが無い | RB-28 / RB-29 を追加 | §9.10.2、§9.10.3 |
| C-3 | 混在署名を公開しないことの検証が無い | RB-28 で `Active` にならないことを固定 | §9.10.2 |
| C-4 | 取得段階のフックが無い | `onSignatureCaptureStage` / `onSessionLifecycleChanged` を追加 | §9.10.1 |
| C-5 | 製品ビルドとの境界が RB-13 のみ | RB-31 で 3 つのフックすべてを検査 | §9.10.1、RB-31 |
| C-6 | 限界の記述が「実害なし」の論証のみ | 保証できること／できないことを表で分離 | §9.10.6 |

### 17.4 第 5 版の記述を置き換えた箇所

| 第 5 版の記述 | 第 6 版での扱い |
|---|---|
| §4.5.2 の「全フィールド 0 を返す」コード | 状態付きの結果型へ全面差し替え（§4.5.2） |
| §4.5.4-4「3 回失敗時は全 0。学習は fallback で開始できる」 | 撤回。`Unstable` は初期化拒否（§4.5.4-4） |
| §6.1 の `currentSessionSignature_` 単独メンバー | `SessionState currentSession_` へ変更（§6.1） |
| §9.7.2 の RB-22 の位置づけ | 期待値は維持し、補助であることを明記（§9.7.2） |
| §11-13「実用上十分」 | 保証範囲を明示する記述へ補強（§4.5.3、§9.10.6） |
| §4.7.3 の「不変条件の一覧」だけだった | §4.7.3 に学習ワーカーの初期化・比較ループを追加し、不変条件を §4.7.6 へ移動（§4.7.5 は Multi-start の純粋関数） |
| 第 6 版初稿の「失敗時は 5 ms 待って次周期」 | 撤回。同一条件で毎秒最大 200 回の再初期化になる。§4.7.4 の再試行ゲートとバックオフ（250 ms〜5 s）へ置換 |
| 第 6 版初稿の「初回は `resetLearningSession()` 後に Multi-start へ進む」 | 撤回。初回失敗時に学習処理へ進む。`activeSession` を唯一の入口条件にし、初回成功後へ移動（§4.7.3） |
| 第 6 版初稿の「再初期化失敗時は旧 `activeSession` を保持」 | 撤回。`Failed` の Learner に旧セッションのブロックを流す。失敗時に `activeSession.reset()`（§4.7.3） |
| §6.2.2 / §11-7 の「範囲外 bank でも学習は開始できる」 | 撤回。`Failed` にして学習を開始しない（§6.2.2、§11-7、RB-30） |
| 第 6 版の初稿 §9.10.5「`Initializing` 中の rollback を別スレッドで再現する」 | 撤回。`sessionMutex` の全区間保持により `Initializing` は外部から観測できず、その手順はデッドロックする。§9.10.5 を「状態ごとの判定を直接固定する」形へ全面差し替え |
| 第 6 版の初稿 RB-28「1 回目の 2 読み一致後に bankIndex を書き換える」 | 修正。`Captured` を返した後に書き換えても取得結果は変わらない。待機点を「1 回目の読みの後・2 回目の読みの前」へ移し、2 回目の読みを新値にした |

### 17.5 第 6 版の第 2 次改訂（2026-12-05・追加レビュー対応）

| # | 改訂前（第 6 版初稿） | 改訂後 | 理由 |
|---|---|---|---|
| 1 | 「署名・取得安定性・実デバイスレートの変化を検出したら即時に再試行する」 | 条件変化は次回のゲート評価時に判定する。待機中は監視しない | 待機中に条件を監視する同期機構を追加しないという Owner 判断 |
| 2 | 条件変化による早期 wake があり得る記述 | 待機は停止要求でのみ中断する。待機の上限は 5,000 ms | 指示「即時 wake する機構は追加しない」への対応 |
| 3 | `Unstable` + `activeSession` ありの待機条件が曖昧 | ゲート評価も待機もしないことを明記。RB-37 A で固定 | 学習周期を落とさない |
| 4 | 連続シーケンスの検証が無い | RB-37（A: activeSession あり / B: なし）を追加 | 個別ケースでは振動時の挙動を固定できない |
| 5 | Multi-start の可否が構造検査だけ | `decideMultiStartRun()` を純粋関数にし、RB-36 を追加 | 状態遷移を値で固定する |
| 6 | 「実行対象になった」と「実行成功」の区別が無い | §4.7.5 と RB-36 に保証範囲を分離 | 純粋関数テストの過大解釈を防ぐ |
| 7 | 待機関数が条件を監視していないことを明示していない | RB-38 を追加 | 設計意図をテストで固定する |

**RB-36〜RB-38 は今回の追加分であり、RB-1〜RB-35 の意味を変えない。**
RB-34 / RB-35 の表は変更していない（バックオフの値と停止の期待値を維持）。

### 17.6 第 6 版の第 4 次改訂（2026-12-05・再レビュー対応）

| # | 改訂前 | 改訂後 | 理由 |
|---|---|---|---|
| 1 | `activeSession`（正規化済み）と `captured.signature`（正規化前）を直接比較 | `normalizeForComparison()` で候補を正規化してから比較 | 0 Hz の fallback 後に同一セッションで再初期化を繰り返す欠陥 |
| 2 | 比較対象が `sampleRateHz` と `adaptiveCoeffBankIndex` の 2 要素 | 3 要素（`bitDepth` を追加）。`sessionId` は除外 | `bitDepth` 単独変更を検出できない欠陥 |
| 3 | `retryResume = activeSession.has_value() \|\| retryState.armed` | 第 4 次改訂: `activeSession ? true : retryState.resume`。第 5 次改訂: `nextAttemptResume()`（§17.7） | 初回 `resume=false` が再試行で `true` に化ける欠陥 |
| 4 | 当時の `recordSessionInitFailure()`（2 引数版）が理由も記録するように読めた | 純粋関数は `reason` と `resume` を変更しない。Learner 側の 2 関数が設定する（現行は 3 引数版） | 責務の不明確さ |
| 5 | §4.7.3 のコードが再試行型を無修飾で使用 | `convo::` 修飾に統一 | namespace の整合 |
| 6 | RB-35 が「呼び出し前から停止済み」だけを検証 | 待機開始後に `request_stop()` する 2 ケースを追加し、200 ms 上限で判定 | 待機中の応答性を検証できていなかった |
| 7 | RB-37 の PASS を実ワーカーの保証と読める記述 | RB-37 を「テストモデル」と明記。実コードの分岐は RB-32 D で構造検査 | 保証範囲の混同 |
| 8 | 「最大 5 秒の遅延を許容する」を Owner 判断として記載 | 「待機の上限は 5,000 ms」という設計上の帰結に修正。許容の明示承認は §12.2-7 に未確認として記録 | 承認記録が確認できない |

**追加した RB**: RB-39（resume の維持）。RB-32 に B-7〜B-10 と D-1〜D-5、
RB-33 に #11〜#18、RB-34 に #10〜#12 を追加した。RB-34 / RB-35 の既存ケースは
削除・改番していない。**この表の 3 行目は第 4 次改訂の記録であり、現行仕様では
ない。** 第 5 次改訂の内容は §17.7 に追記した。

第 5 版の全文は `C09S7-rollback-generation-v5-archive.md` にある。
第 3 版・第 4 版の自己点検記録は `C09S7-rereview.md` の付録に保持している。

### 17.7 第 6 版の第 5 次改訂（2026-12-05・独立レビュー対応）

| # | 改訂前（第 4 次改訂） | 改訂後（第 5 次改訂） | 理由 |
|---|---|---|---|
| 1 | §4.7.3 のコード例が `SessionSignature` を `normalizeForComparison(const RollbackSessionKey&, int)` へ直接渡していた | `toKey()` で両辺を `RollbackSessionKey` に変換し、候補だけ `normalizeForComparison(…, engineRateHz())` へ渡す。比較は `sameSessionForCompare(toKey(*activeSession), candidate)` | 引数数（1 個→2 個）・引数型・戻り値型が宣言と一致せず、そのままではコンパイルできない |
| 2 | `retryState.resume` が「初回起動の `pendingResume`」を保持し、再試行は常にその値を使う | `initialResume`（初回起動値）と `retryState.resume`（失敗系列の直前値）に分離。選択は `nextAttemptResume()` | A 成功 → B 変更（resume=true）→ B 失敗 → 再試行で、初回の false に戻り進捗が捨てられる欠陥 |
| 3 | `advanceRetryAfterFailure()` は `reason` だけを設定し、`resume` は変更しない | `state.reason` と `state.resume` の両方を設定する。`recordSessionInitFailure()` は両方とも変更しない | 失敗系列で resume を維持するには、失敗のたびに「その試行で使った値」を記録する必要がある |
| 4 | RB-33 #12 の期待が `Attempt`（engine 48000 で正規化後 48000） | #12 は `Wait`（bank 0 が有効なので段 2 の 44100）。段 3 の回復は #12a（bank 180、`NoValidSampleRate`）で固定 | 正規化の優先順位（段 1→2→3）と矛盾していた |
| 5 | 25 ms が「停止応答の上限」と読める記述が §1・§4.7.4・§9.12.3 に混在 | 25 ms = 実装のスライス幅、200 ms = RB-35 の合格上限、25 ms の実時間保証は未証明、の 3 つに分離 | 設計値と実測の合格上限の混同 |
| 6 | RB-32 の型整合検査が B-10 まで | B-11〜B-16 を追加（`toKey()` 経由、引数型・戻り値型、`sameSessionForCompare()` の両引数型、namespace） | コード例の型不一致を構造で検出できなかった |
| 7 | RB-39 が 4 経路の表だけ | 8 段の必須シーケンス（A 成功 → B 変更 → B 失敗 → 再試行）と 7 経路の値表を追加 | 失敗系列で resume が維持されることを固定する |
| 8 | RB-34 が resume の選択規則を検証しない | #13〜#16（`nextAttemptResume()` の 4 ケース）を追加 | 純粋関数にした選択規則を値で固定する |

**削除・改番した RB は無い。** RB-32 の A-1〜A-6、B-1〜B-10、C-1〜C-3・C-5、
D-1〜D-5、RB-33 の #1〜#11・#13〜#18、RB-34 の #1〜#12、RB-35 の #1〜#5、
RB-36〜RB-38、RB-39 の既存記述はそのまま維持した。今回の追加は
RB-32 の B-11〜B-16、RB-34 の #13〜#16、RB-38 の検査 4a、RB-39 の 8 段
シーケンスである。RB-33 の #12 は期待値だけを修正し、#12a を追加した。
RB-33 の #14〜#18 は `sameSessionForCompare()` の単独テストで、番号を変えない。

**第 5 次改訂で置き換えた第 4 次改訂の記述**: 上の表 1〜3 行目が該当する。
§17.6 の 3 行目は第 4 次改訂の記録として残し、現行仕様ではないことを明記した。

### 17.8 第 6 版の第 6 次改訂（2026-12-05・独立レビュー 6 件対応）

改訂前の 3 文書は `archive-v6r5/` にバイト単位で保全した（SHA-256 は
`v6r6-review-response.md` §7）。

| # | 指摘 | 改訂前（第 5 次改訂） | 改訂後（第 6 次改訂） | 理由 |
|---|---|---|---|---|
| 1 | `engineRateHz()` の所属 | ファイルローカル関数と書きながら、引数なしで `engine` メンバーへアクセスする記述 | `int engineRateHz(const AudioEngine&)` に統一。`checkedRateHz()` を追加し、`captureSessionSignature()` と共有 | そのままではコンパイルできない。片方だけ直すと NaN / 範囲外の扱いが経路で食い違う |
| 2 | RB-32 B-4 の学習本体到達条件 | 「`sameAsActive` の分岐内」と限定。D-4 / D-5（`Unstable` + `activeSession` ありで学習）と矛盾 | 学習本体の入口を `activeSession.has_value()` に変更。経路 A〜F を表で定義。B-4 を「`sameAsActive` の内側だけに閉じていない」に修正 | `Unstable` で学習が止まる / 構造検査が実装と食い違う |
| 3 | `sessionMutex` の取得責務 | 設計書は「呼び出し側が保持」、テスト仕様は「テストアクセスが内部取得」。現行ソースは `resetLearningSession()` が内部取得 | `resetLearningSession()` 内部取得へ統一。遷移関数は呼び出し側保持。呼び出し側の事前取得を禁止 | 非再帰 mutex の二重取得でデッドロックする |
| 4 | 比較用正規化の責務 | 「候補を正規化して比較」とだけ書き、呼び出し側が正規化する前提と読めた | `evaluateSessionInitRetry()` の内部で 1 回だけ正規化。`candidate` を「正規化前の実測キー」と定義。`isSameRetryCandidate()` を追加 | 正規化の二重適用・比較順序の不一致を防ぐ |
| 5 | HardReset の `sessionId = 0` | 新しいコード例から落ちていた | 学習本体の手前に `drainSession.sessionId = 0` を復元。`activeSession` は書き換えない | HardReset 後に学習が止まる / 旧DSP のブロックが落ちる |
| 6 | 文書参照と条件文 | RB-33 #8/#13 の「key K」表記、`I-2` が `Unstable` + activeSession を対象外と読めた、`onSessionLifecycleChanged` の §15.1 参照、`resetLearningSession` のロック契約 | `failedKey` に統一、`I-2` を限定明記、§1.5 へ参照修正、§5.1 にロック表を追加 | 参照先の誤りと条件の取りこぼし |

**削除・改番した RB は無い。** RB-1〜RB-39 の番号と既存記述は維持した。
追加したのは RB-40（HardReset 互換）と RB-41（レート変換境界）、
RB-32 の B-17〜B-20、D-6〜D-9、RB-33 の #19 である。
RB-32 の B-4 は期待値を修正し、番号は変えない。RB-33 の #8 / #13 は
表記だけを `failedKey` に直し、期待値は変えない。

**第 6 次改訂で置き換えた第 5 次改訂の記述**: 上の表 1〜6 行目が該当する。
§17.7 は履歴として残し、現行仕様ではないことを明記した。

### 17.9 第 6 版の第 7 次改訂（2026-12-05・独立レビュー 6 件対応）

改訂前の 4 文書は `archive-v6r6/` にバイト単位で保全した（SHA-256 は
`v6r7-review-response.md` §7）。

| # | 指摘 | 改訂前（第 6 次改訂） | 改訂後（第 7 次改訂） | 理由 |
|---|---|---|---|---|
| R6-01 | RB-33 #20 の入力が期待を判別できない | bank 0（有効）+ `kRateCaptureFailed`。段 2 が 44100 を返すため条件 2 が成立し、`Wait` 期待と矛盾 | `failedKey` / 候補を bank 180（範囲外）へ変更。条件 2 の説明も「stability だけ」から「stability + 正規化後レートの有効性」へ修正 | 入力どおりに実装すると `Attempt` になり、テストが FAIL する |
| R6-02 | `makeDrainSession()` の呼び出しが 2 引数 | 仕様 §18.3 が `makeDrainSession(activeSession, captured)`、宣言は 3 引数 | 呼び出しを `makeDrainSession(activeKey, capturedIsStable, candidate)` に統一。宣言・設計 §9.14・仕様 §18.3/§18.4 を一致 | そのままではコンパイルできない |
| R6-03 | メインループが 2 か所に重複 | §4.7.3 のメインループは `makeDrainSession()` を呼ばず、§4.7.3 内の標準形と二重記載 | §4.7.3 のメインループを唯一の標準形へ更新。重複コードは参照へ縮約 | 実装者がどちらを写すかで HardReset 互換の有無が変わる |
| R6-04 | RB-40 #4 の期待が「drain を生成しない」 | rate 変更時に `drain` 自体を作らないと読めた | 「戻り値は `activeKey` のまま（`sessionId` を 0 にしない）」と「呼び出し側は drain せず初期化経路へ進む（RB-32 D-9）」の二面に修正。契約を §9.14 に追加 | 純粋関数は常に値を返すため「生成しない」は実装できない |
| R6-05 | 構造検査の参照と配置の誤記 | §9.15 が「実装が 1 か所」を B-19 と記載。対応表が `checkedRateHz()` を `SessionInitRetryPolicy.h` と記載 | B-20 へ修正。対応表を `makeDrainSession()` = `SessionInitRetryPolicy.h`、`checkedRateHz()` = `NoiseShaperLearner.cpp` の無名 namespace へ修正 | 参照先が別の検査を指し、配置も実装と異なる |
| R6-06 | 条件 2 の説明がコードと不一致 | 「取得の安定性が回復した」を stability のみと説明 | stability + 正規化後レートの有効性の 2 条件として統一（§4.7.4、§6.2.4、RB-33 #20） | コードは rate の有効性も要求している |

**削除・改番した RB は無い。** RB-1〜RB-41 の番号と既存記述は維持した。
第 7 次改訂は文書だけを変更し、製品ソース・テストコード・ビルド設定・
`ConvoPeq.md` は変更していない。

### 17.10 第 6 版の第 8 次改訂（2026-12-06・C09S7-9 Owner 判断）

改訂前の 4 文書は `archive-v6r7/` にバイト単位で保全した（SHA-256 は
`C09S7-9-review-response.md` §7）。承認された範囲は HardReset 関連の 2 点だけで、
R6-01〜R6-06・RB-40 の 7 行・Multi-start / resume・mutex 責務・25 ms / 200 ms・
5,000 ms の記述は変えていない。RB-32 は B-7 / B-11〜B-17 と D-9 の検査内容を
新しい API に合わせた（41 行のまま）。RB-33 には #21 / #22、RB-34 には #17 を
追加した（既存の期待値は不変）。

| # | 指摘 | 改訂前（第 7 次改訂） | 改訂後（第 8 次改訂） | 理由 |
|---|---|---|---|---|
| R8-A | 正規化済み candidate が比較と HardReset 判定で別 | `evaluateSessionInitRetry()` が内部で正規化して捨て、ワーカーが `sameAsActive` 用に `normalizeForComparison()` を再実行。`makeDrainSession()` には実測の `toKey(captured.signature)` を渡していた | `evaluateSessionInitRetry()` が `SessionInitRetryEvaluation { decision, normalizedCandidate }` を返し、`sameAsActive`・`advanceDrainSession()`・`recordSessionInitFailure()` が同じ値を使う。正規化の実行は 2 か所（`evaluateSessionInitRetry()` / `makeInitialRetryState()`）だけ | 0 Hz + 有効 bank の fallback で比較側と HardReset 側の値が食い違い、HardReset を検出できない |
| R8-B | HardReset 後の `Unstable` で wildcard が失われる | `drainSession` を毎周 `*activeSession` のコピーから作り、`Captured` のときだけ `makeDrainSession()` を適用。`Unstable` では `activeSession.sessionId` に戻る | `DrainSessionState` を周をまたいで保持し、`advanceDrainSession()` で維持・解除・世代更新を決める。解除は論理セッション（3 要素）の変更、`activeSession` の喪失、ワーカー終了だけ | `Unstable` が続く間、新 DSP のブロックが `droppedBySession` に計上される |
| R8-C | `activeSession.sessionId = 0` が rollback 署名を壊す | 現行ソースの互換として `activeSession` 自体を 0 にする案が残っていた | `activeSession` は実測値のまま。wildcard は drain 専用の `DrainSessionState` に閉じる。`workerThreadMain` に `activeSession.sessionId =` を置かない（RB-42 S-8） | `sessionId == 0` の現在側署名は rollback で `InvalidCurrentSession` になる（§4.2） |

**追加・変更したテスト**:

| テスト | 変更 |
|---|---|
| RB-40 | 契約の候補を `normalizedCandidate` に変更（#1〜#7 の期待は不変）。0 Hz fallback での開始・正規化前の値を渡した場合の検出は RB-43 |
| RB-42 | **新設**。12 ケース（複数周の維持、次の HardReset、3 要素変更での解除、ID 未観測、active が 0、`Unstable` 中に 3 要素が変わっても参照しない）と構造検査 S-1〜S-8 |
| RB-43 | **新設**。6 ケース（比較と HardReset 判定が同じ正規化値を経由すること、bitDepth fallback、`kRateCaptureFailed`） |
| RB-32 B-7 / B-11〜B-17 | 是正 A に合わせて検査内容を置換（行数は不変） |
| RB-32 D-9 | `advanceDrainSession()` の形へ（行数は不変）。配線の検査は RB-42 S-1〜S-8 |
| RB-33 | 判定表の #1〜#20 は変えない。`evaluateSessionInitRetry()` の戻り値が `SessionInitRetryEvaluation` になったため、テストは `.decision` を比較する。#21 / #22 を追加（§9.12.1 の注記） |
| RB-34 | #17 を追加（評価結果の `normalizedCandidate` が `failedKey` に入る） |
| RB-35〜RB-41 | 変更なし（RB-40 の契約名を除く） |

**削除・改番した RB は無い。** RB-1〜RB-41 の番号と既存記述を維持し、RB-42 を
追加した。第 8 次改訂は文書だけを変更し、製品ソース・テストコード・
ビルド設定・`ConvoPeq.md` は変更していない。

## 18. 第 6 版の自己点検


実装開始前に、第 6 版を次の観点で点検した。結果は本文へ反映済みである。

### 18.1 問題 A / B / C の必須要件への対応

| 要件 | 反映 | 判定 |
|---|---|---|
| A-0 失敗後にワーカーが学習を続けない | `activeSession` を `optional` にし、失敗時に `reset()`。RB-32（§4.7.3、§9.11） | 満たす |
| A-0b 初回失敗時に Multi-start へ進まない | Multi-start を初回成功後へ移動。RB-32 A（§4.7.3） | 満たす |
| A-0c 同一条件の再初期化を繰り返さない | 再試行ゲートとバックオフ（§4.7.4）。RB-33 / RB-34 | 満たす |
| A-0d 条件変化で再試行できる | 条件 2〜4（§4.7.4）。RB-33 | 満たす |
| A-0e バックオフ中でも停止できる | `waitForRetryOrStop()`（§4.7.4）。RB-35 | 満たす |
| A-0f 待機中に条件を監視しない | §4.7.4。RB-38 | 満たす |
| A-0g `Unstable` / `Captured` の連続した振動で学習を止めない | §4.7.3。RB-37 A | 満たす |
| A-0h 取得回復だけでバックオフを戻さない | §4.7.4、RB-37 B | 満たす |
| A-0i Multi-start の pending 遷移 | §4.7.5、RB-36 | 満たす |
| A-1 取得失敗と正常な bank 0 を区別 | `SignatureCaptureStatus` で区別（§4.5.2） | 満たす |
| A-2 3 回失敗を明示的に伝達 | `Unstable` を返す（§4.5.2） | 満たす |
| A-3 失敗を bank 0 / 44100 の fallback にしない | `Unstable` は正規化しない（§6.2） | 満たす |
| A-4 失敗時に `configureEvaluationContexts()` を呼ばない | 検査を先に置く（§4.6.3） | 満たす |
| A-5 失敗時に初期係数計算をしない | 同上 | 満たす |
| A-6 失敗時に初期化を拒否 | `Failed` + `Status::Error`（§4.6.3） | 満たす |
| A-7 rollback 可能な署名を公開しない | `Active` のみ（§4.6.2） | 満たす |
| A-8 `sampleRateHz != 0` で成功判定しない | `status` と整合性ゲートで判定（§4.6.4） | 満たす |
| B-1 切替開始で署名を無効化 | `beginSessionSwitch()`（§4.6.1） | 満たす |
| B-2 初期化中は rollback 対象にしない | `Initializing` は拒否（§4.6.2） | 満たす |
| B-3 失敗時も無効を維持 | `Failed` は拒否（§4.6.3） | 満たす |
| B-4 成功時だけ新署名を公開 | `commitSessionInitialized()`（§4.6.1） | 満たす |
| B-5 古い署名で rollback を許可しない | B-1〜B-4 の帰結（§4.6.2） | 満たす |
| B-6 deterministic test で検証 | RB-25 / RB-26 / RB-27（§9.10）。RB-26 は状態ごとの判定を直接固定する方式へ変更（`Initializing` は観測不能） | 満たす |
| C-1 RB-22 を残す | 維持（§9.7.2） | 満たす |
| C-2 PASS を完全な証明にしない | 明記（§9.7.2、§9.10.6） | 満たす |
| C-3 競合タイミングを固定するテスト | RB-28 / RB-29（§9.10） | 満たす |
| C-4 混在署名を公開しないことを検証 | RB-28（§9.10.2） | 満たす |
| C-5 フックをテストビルド限定 | `#if defined(...)` の内側（§9.10.1）、RB-31 | 満たす |

### 18.2 必須シナリオ（Owner 指示）の充足

| 段階 | 期待 | 固定するテスト |
|---|---|---|
| A の正常初期化 | `Active` | RB-25 手順 2 |
| A の snapshot 取得 | 4 要素 + State | RB-25 手順 3 |
| B への切替開始 | `Initializing`（内部状態。外部からは観測不能） | RB-25 手順 4 |
| B の初期化失敗 | `Failed` | RB-25 手順 5 |
| A の snapshot を rollback API へ | `applied == false` | RB-25 手順 6 |
| 拒否結果 | `InvalidCurrentSession` | RB-25 手順 7 |
| A の State が復元されない | 不変 | RB-25 手順 8 |
| 現在の署名に A が残らない | 全 0 | RB-25 手順 9、RB-27 |

B への切替開始時点の `Initializing` は、`sessionMutex` の全区間保持により
他スレッドからは観測できない（§9.10.5）。`Failed` になった後の状態だけが
外部から観測可能であり、RB-25 はその状態で rollback を試す。

### 18.3 番号と相互参照

- RB 番号は RB-1〜RB-43 まで連続している（欠番なし）。
- 追加した RB-24〜RB-43 は `C09S7-test-spec.md` の 2 節〜21 節と対応する。
- `currentSessionSignature_` は第 5 版の欠陥を説明する記述と、置換箇所の
  対応表（§17.4、§18.1）にだけ残す。設計の現行記述では `currentSession_` を
  使う。`grep -c` で数えると、履歴記述と自己点検の両方が該当する。
- 節番号は §1〜§18 まで連続している（§9.10、§4.6、§4.7、§17、§18 が新規）。
  §17 の内部は §17.1〜§17.10 まで連続している（§17.7 が第 5 次改訂、
  §17.8 が第 6 次改訂、§17.9 が第 7 次改訂、§17.10 が第 8 次改訂）。

### 18.4 第 6 版で残した判断

- `resetLearningSession()` の戻り値は `void` のままにした。呼び出し元 2 箇所の
  変更を増やさず、失敗は `lifecycle` / `lastFailure` / `Status::Error` で観測する
  （§4.6.4）。
- `Failed` からの再試行は、無条件の自動再試行ではなく条件付きにした。
  同一条件ではバックオフ（250 ms〜5 s）まで待ち、条件変化は次回のゲート評価時に
  判定する（§4.7.4）。「永久に拒否する」設計にはしない。
- `resetLearningSession()` の失敗をワーカーが検出するため、`isCurrentSessionActive()`
  を追加した。戻り値を `void` のまま保ち、既存の呼び出し構造を変えない
  （§4.7.3、§5.1）。
- 取得の完全な一貫性は保証しない。保証範囲を §9.10.6 に明記した。
- `SessionLifecycle` を `SessionSignature` と別の enum にした。署名の型を
  変えないことで、保存形式・既存テストへの影響を最小にした（§6.6）。
- resume を `initialResume` と `retryState.resume` に分けた。1 つの bool で
  「初回起動」と「失敗系列の継続」を兼ねると、どちらかが必ず壊れる
  （§4.7.3.1 の 8 段シーケンス）。
- `nextAttemptResume()` を純粋関数にした。ワーカーの分岐に 3 項演算子を
  直書きすると、RB-39 の 8 段を値で固定できない（§4.7.4）。
- RB-26 は競合再現テストではなく、状態ごとの判定を直接固定するテストにした。
  `Initializing` は `sessionMutex` の全区間保持により観測できないため、
  再現テストはデッドロックする（§9.10.5）。
- `onSessionLifecycleChanged` の引数は `int` にした。`SessionLifecycle` は
  `NoiseShaperLearner` の private enum であり、外側の名前空間から名指しできない
  （`C09S7-test-spec.md` §1.5 の表の直後）。
- 待機中の条件変化を監視する機構は追加しない。条件変化は次回のゲート評価時に
  判定し、待機の上限は 5,000 ms である（§4.7.4、RB-37 / RB-38）。
  遅延の許容についての明示承認は未取得（§12.2-7）。
  `kSessionInitRetryMaxDelayMs = 5000` の製品仕様化も未確定（§12.2-8）。
- Multi-start の可否は `decideMultiStartRun()` の純粋関数にした。実行可否と
  pending 更新を 1 つの戻り値にまとめ、判断のずれを作らない（§4.7.5、RB-36）。
- `engineRateHz()` は `AudioEngine&` を取るファイルローカル関数にした。
  メンバーにすると `sizeof` が変わり、`SessionSignature` の型移行と
  保存形式の検証が同時に崩れるためである（§4.7.3）。
- レートの整数化は `checkedRateHz()` に集約し、`captureSessionSignature()` と
  `engineRateHz()` で共有する。片方だけを直すと、取得経路と再試行経路で
  NaN / 範囲外の扱いが食い違う（§6.2.4）。
- HardReset の `sessionId = 0` 互換は残した。現行 `NoiseShaperLearner.cpp:977-981`
  の受理範囲を新しい制御フローへ移した。第 8 次改訂で、`activeSession` を
  書き換えずに drain 用の状態機械（RB-42）で維持する形へ分離した（§4.7.3.2、
  RB-40 / RB-42）。

### 18.5 第 6 次改訂の自己点検（独立レビュー指摘への対応）

| # | 指摘 | 対応 | 検証 |
|---|---|---|---|
| 1 | `engineRateHz()` がメンバーにアクセスできない | `AudioEngine&` 引数のファイルローカル関数へ。`captureSessionSignature()` と共通の `checkedRateHz()` を追加 | RB-41 の判定表 10 行（#1〜#10）、RB-32 B-19 / B-20 |
| 2 | RB-32 B-4 が `sameAsActive` の内側限定で D-4/D-5 と矛盾 | 学習本体の入口を `activeSession` の有無に変更。経路 A/B/C/D/E/F を表で固定 | RB-32 B-4、D-1〜D-9 |
| 3 | `sessionMutex` の取得責務が文書で不一致 | `resetLearningSession()` 内部取得へ統一。呼び出し側の事前取得を禁止 | RB-32 B-18、§4.6 の注記、§5.1 の表 |
| 4 | 比較用正規化の責務が不明瞭 | `evaluateSessionInitRetry()` の内部で 1 回だけ正規化。`candidate` を「正規化前の実測キー」と定義 | RB-32 B-17、RB-33 #19（冪等性） |
| 5 | HardReset の `sessionId = 0` がコード例から消えた | `workerThreadMain` の学習本体手前に復元。`drainCaptureQueue()` の識別条件と対で明記 | RB-40 の 7 ケース |
| 6 | 参照ずれ・条件文の不一致 | RB-33 #8/#13 の `failedKey` 表記、`onSessionLifecycleChanged` の §1.5 参照、`I-2` の限定、§15.1 の参照先を修正 | `v6r6-review-response.md` §3 |

**この自己点検は文書の整合性だけを確認した。** 製品コードのコンパイル・
実行・テストは行っていない（§15.2）。

### 18.6 第 7 次改訂の自己点検（独立レビュー指摘への対応）

| # | 指摘 | 対応 | 検証 |
|---|---|---|---|
| R6-01 | RB-33 #20 の入力と条件 2 の説明 | #20 を bank 180 + `kRateCaptureFailed` へ変更。条件 2 を stability + 正規化後レートの有効性として説明 | RB-33 #20、#7、#12a、§4.7.4 の条件表 |
| R6-02 | `makeDrainSession()` の引数不一致 | 呼び出しを 3 引数へ統一。宣言・契約・判定表を一致 | `makeDrainSession(` の全出現（設計 §4.7.3 / §9.14、仕様 §1.6 / §18.3 / §18.4） |
| R6-03 | メインループの二重記載 | §4.7.3 を唯一の標準形へ更新。§4.7.3 内の重複コードを参照へ縮約 | §4.7.3 のコード 1 か所、経路 A〜F の表との一致 |
| R6-04 | RB-40 #4 の期待 | 「戻り値は `activeKey` のまま」と「呼び出し側は初期化経路へ」に分離。契約を §9.14 に追加 | RB-40 #1〜#7、§18.4 の #4、設計 §9.14 の契約 |
| R6-05 | 参照・配置の誤記 | §9.15 を B-20 へ。対応表の配置を実装どおりに修正 | B-19 / B-20 の定義（§9.11）、`checkedRateHz()` の配置（§4.7.3、§6.2.4） |
| R6-06 | 条件 2 の説明の統一 | §4.7.4 のコードコメント・条件表、§6.2.4、RB-33 #20 を同じ表現へ統一 | 3 文書の「条件 2」記述の相互照合 |

**この自己点検も文書の整合性だけを確認した。** 製品コードのコンパイル・
実行・テストは行っていない（§15.2）。

### 18.7 第 8 次改訂の自己点検（C09S7-9 の 2 点）

| # | 観点 | 結果 | 根拠 |
|---|---|---|---|
| 1 | 正規化済み candidate を一度だけ生成し、比較と HardReset 判定で共有しているか | **満たす** | §4.7.3 のコードは `retryEval.normalizedCandidate` だけを使う。ワーカーに `normalizeForComparison(` が無い（B-17 / S-7） |
| 2 | 正規化を二重実行していないか | **満たす** | 実行は `evaluateSessionInitRetry()` と `makeInitialRetryState()` の 2 か所。`recordSessionInitFailure()` は値を受け取るだけ（B-17） |
| 3 | 0 Hz + 有効 bank の fallback で HardReset を検出できるか | **満たす** | RB-43 #2 が正規化後の 44100 で `sessionId = 0` を返すことを固定。#4 が正規化前の値を渡す誤実装を検出する |
| 4 | `Unstable` の取得結果を正規化・参照しないか | **満たす** | `Captured` の分岐の外では `retryEval` が既定値のまま。`advanceDrainSession()` は `capturedIsStable == false` で候補を参照しない（RB-42 #2 / #3 / #10、I-2） |
| 5 | HardReset 後の `Unstable` で wildcard を維持するか | **満たす** | `DrainSessionState` をループ外に置き、`nextState` で更新（S-1 / S-5）。RB-42 #2 / #3 |
| 6 | wildcard の解除条件が明確か | **満たす** | §4.7.3.2 の表で「開始・維持・再開始・解除」を列挙。解除は 3 要素変更・`activeSession` 喪失・終了だけ。RB-42 #6a〜#6c / #11 |
| 7 | 次の HardReset を前回と区別できるか | **満たす** | `lastObservedSessionId` と `hardResetGeneration`。RB-42 #5 |
| 8 | `activeSession` を書き換えていないか | **満たす** | S-8 と RB-40 の FAIL 条件。`drainSession` はローカルコピー |
| 9 | RB-32 / RB-40 との責務分担が重複していないか | **満たす** | RB-40 は 1 回分の開始規則、RB-42 は複数周の状態遷移、RB-32 D は配線（§9.16 の表） |
| 10 | 既存の RB 番号・記述を不用意に変えていないか | **満たす** | 追加は RB-42 / RB-43。RB-33 の判定表と RB-34〜RB-41 の期待値は不変。RB-40 は契約の候補名の変更だけで #1〜#7 の期待値は不変 |

**未解決のまま残した点**: `kSessionInitRetryMaxDelayMs = 5000` の製品仕様化と
最大 5,000 ms の遅延許容は Owner 判断待ちである（§12.2-7 / §12.2-8）。
第 8 次改訂はこの 2 点に触れていない。

## 19. Snapshot Producer 接続（段階10 実装）

本章は段階9 の設計（`doc/work113/20261207-1637_C09S7段階9/producer-connection-design-r2.3.md`）
を段階10 で実装した結果を規範として固定する。**本章の記述は実装済みであり、
規範として有効である。** 段階9 の設計文書は実装前の提案であり、実装で確定した
差分は本章が正である。

### 19.1 API と識別子

```cpp
[[nodiscard]] bool AudioEngine::notifyHealthyPublication(
    convo::isr::PublicationSequenceId publishedSequence) noexcept;
```

- 引数は `worldId` ではなく `PublicationSequenceId` である。commit した publish の
  sequence をそのまま渡す。
- 戻り値は「slot が受理したか」である。拒否は異常ではない（停止済み・古い・
  sentinel）。

### 19.2 3 状態と 3 責務

`executePublish` は commit の成否で排他分岐する。commit とは
`authority.publish()` が `committed == true` を返したことだけを指す。
enqueue の成功（facade の戻り値）は commit の成立ではない。

| 経路 | 条件 | `onPublishProcessed`（Receipt） | `onPublishCommitted` | `onPublishCommitFailed` | `Published` 解決 |
|---|---|---|---|---|---|
| K1 | `hasOwner == true` かつ `committed == true` | 1 回 | 1 回 | 0 回 | 1 回 |
| K2 | `hasOwner == true` かつ `committed == false` | 1 回 | 0 回 | 1 回 | 0 回 |
| K3 | `hasOwner == false`（S1） | 1 回 | 0 回 | 1 回（`OwnerUnavailable`） | 0 回 |
| K4 | admission 拒否（publish に到達しない） | 0 回 | 0 回 | 0 回 | 0 回 |

`Published` を出すのは K1 の 1 か所だけである。`trySubmitImpl` の enqueue 成功では
出さない（段階9 以前の欠陥を閉じた）。

### 19.3 実行方式

- 専用 worker 1 本（`HealthySnapshotWorker`、非 RT）。50 ms ポーリング。
- 単一 latest スロット（`HealthyPublicationSlot`）。`std::mutex` 1 個が
  受付と停止の線形化点である。
- `sequence 0` は sentinel であり受理しない。
- 停止は `slot().stopAccepting()` → epoch 前進 → `supervisor.stopAndWait(id, 2000)`
  → `detach()` → `reapCompleted()` の順である。`stopThread` は使わない。
- worker の所有者は process 寿命の supervisor である。engine は `WorkerId` だけを持つ。

### 19.4 Healthy の対象

idle publish を含む。Bootstrap publish は含まない。除外は経路の構造で成り立つ
（`initialize()` は `onPublishCommitted` を通らない）。

### 19.5 invalid 契約

`isValid = (sessionId != 0) && isSnapshotSourceLive()`。invalid でも 4 要素・state・
`isValid` をまとめて書き、旧 Snapshot を残さない。`isSnapshotSourceLive()` は
`workerState == Stopping` を false とし、`isRunning()` との論理積を取る（§7.4.4）。

### 19.6 2 つの sequence

`S_notify` は `notifyHealthyPublication` に渡した sequence、`S_snapshot` は
実際に公開した `publicationSequence` である。`S_snapshot := S_notify` であり、
coalescing により中間の値は公開されない。

### 19.7 `Faulted` と retry

`Faulted` は回復可能である（次の正しい commit で `Ready` に戻る）。
Retry 予算は **初回 attempt 1 回 + retry 最大 4 回 = 合計 最大 5 attempt** であり、
5 回目の連続 Failure Signal を裁定した時点で `ResolvedFailed` になる
（`kMaxObligationConsecutiveFailures = 5`）。

**Builder-local の retry/spin guard は別ドメインである。**
`AudioEngine.RebuildDispatch.cpp` の `kMaxRecoveryConsecutiveFailures = 4` は
Builder のスピン防止であり、obligation-level の K=5 とは別のカウンタである。
片方を他方に合わせない。Site 3 の `kMaxWarmupConsecutiveRetries = 3` も別ドメインである。

### 19.8 測定してから確定する項目

計1（`postRecoveryFailureSignal` の実行時間）・計2（worker の停止反映遅延）・
計3（RB-52 の 20 ms / 50 ms）・計4（`sessionMutex` 保持時間の I/O 割合）は
測定方法と判定条件を測定前に固定した。上限は測定後に動かさない。

### 19.9 Failure Signal

- 呼び出し鎖: CoordinatorLoop → `onPublishCommitFailed` → `postRecoveryFailureSignal`、
  および RebuildThread → `trySubmitImpl` 失敗 → `postRecoveryFailureSignal`。
- 走査は `recoveryAdmissions_.kCapacity`（32）を 1 回だけ。
- CAS 再試行の上限は `kMaxRecoverySignalCasRetries = 8`（総試行回数）。
  上限超過は `recoveryFailureSignalCasExhaustedCount_` で観測できる。
- 絶対時間上限は 20 マイクロ秒（100 標本の最大値）。
  **100 標本の最大値は「観測した 100 回の最大」であり、ハードリアルタイム保証ではない。**

### 19.10 OwnerChannel fallback

`executePublish` の 2 段 fallback（`registry().lookup` → `p.newWorld`）を削除した。
S1（`hasOwner == false`）では `newWorld` を参照せず、DSP 遷移もしない。
所有権回収は enqueue 側と `drainAllNonRt` が担う。

### 19.11 Learner 停止と Snapshot

5 ケース（V1〜V5）を固定し、段階10 r2 で V2a / V2b / V6 を追加した。

| ケース | 期待 |
|---|---|
| V1 学習中の publish | `isValid == true`、`sessionId != 0` |
| V2 停止後の通常 publish | `isValid == false`、`sessionId == 0`、sequence は前進 |
| V3 shutdown 後 | `request` が false。`isValid == false`。sequence は巻き戻らない |
| V4 古い worker の遅延完了 | `isValid` を true に戻せない |
| V5 2 回目の epoch 確認直後に shutdown | 書き込みは起きない |
| V2a 停止開始中の publish（r2） | `isValid == false`、`sessionId == 0`、`state == {}`、sequence は前進 |
| V2b 停止完了後の publish（r2） | 同上 |
| V6 取得中に停止が始まる（r2） | 取得済みの Snapshot は公開しない（空へ落とす） |

取得（`captureLearnedStateSnapshot`）は `learnerSnapshotMutex_` の外で行い、
epoch の読み直し・worker ID の照合・`isValid` の決定・書き込みは
`learnerSnapshotMutex_` の同じ臨界区間で行う（§7.4.3）。

### 19.12 supervisor の 8 項目

1. worker ごとの一意 ID（単調増加・再利用なし）
2. 停止は `WorkerId` で一意に指定する
3. timeout は終了確認まで保持する（entry を消さない）
4. 遅延回収は `reapCompleted()` を呼んだスレッドが、終了確認済みの entry だけを破棄する
5. 複数 Engine で相互干渉しない（entry は ID ごとに独立）
6. pipeline は worker と engine が `shared_ptr` で共有し、engine 参照は `detach` で閉じる
7. 起動失敗は `Running` として公開しない（無効 ID を返し entry を残さない）
8. プロセス終了時は終了確認後に破棄し、未確認は手放して計数する

### 19.13 commit の確認

`PublishCommitResult::commitConfirmed` は「commit が成立したことを観測したか」である。
receipt の到着では埋めない。比較は **等値**（`lastCommitObservedSequence_ == seqId`）で
行う。watermark 比較（`>= seqId`）にすると、後退した seqId の publish まで
commit 済みと誤判定する（RB-57 A が検出した）。


### 19.14 段階10 r2 の限定是正

Owner 判断（2026-12-08）で承認された 3 点である。M1 の性能契約は変更しない。

#### 19.14.1 是正 #1: WorkerId の同期と起動順序

- `AudioEngine::healthySnapshotWorkerId_` は `std::atomic<std::uint64_t>`。
  無効値は `0` であり、`WorkerId` との比較は `currentWriter == 0 ||
  currentWriter != writerId.value` で行う。
- 読み書きは `convo::consumeAtomic()` / `convo::publishAtomic()` だけを使う
  （`audioengine-lint` の atomic-dot-call 規則）。
- 起動順序は 3 段である。`reserve()` が ID を確定し worker オブジェクトを作る
  （スレッドは動かない）。`pipeline->publishWriter(id)` と
  `publishAtomic(healthySnapshotWorkerId_, id.value)` を **launch より前に** 置く。
  `launch()` は `publishedWriterValue() != reservation.id.value` なら
  **スレッドを開始せず** 無効 ID を返す（fail-closed）。
- worker 側も `run()` の先頭で `publishedWriterValue() != id_.value || ! id_.valid()`
  を確かめ、不一致なら 1 件も処理せず戻る。ループ先頭でも同じ照合を行い、
  writer が変わったら降りる。したがって古い worker が新しい worker の要求を
  誤って許可することはない。
- 停止は `shutdownHealthySnapshotPipeline()` が ID を `0` へ戻してから
  `stopAccepting()`・`publishWriter(WorkerId{})`・epoch 前進・`stopAndWait(id)` の
  順に進む。ID の単調増加（`nextId_` は再利用しない）が世代の混同を防ぐ。

#### 19.14.2 是正 #2: ロック保持範囲

- `publishHealthySnapshot()` は `learnerSnapshotMutex_` の**外**で
  `isSnapshotSourceLive()` を読み、生きているときだけ
  `captureLearnedStateSnapshot()` を呼ぶ。取得は `sessionMutex` を取り、
  状況により XML parse I/O の影響を受けるが、その間 `learnerSnapshotMutex_` は
  保持しない。
- 取得後に `isSnapshotSourceLive()` を読み直し、取得中に停止が始まっていれば
  取得値を空へ落とす。
- `learnerSnapshotMutex_` の内側で行うのは、epoch の読み直し（(a)）、
  writer ID の照合（(b)）、公開条件の再確認（(c)）、sequence 単調性の確認（(d)）、
  取得済みの値のメモリコピー（(e)）だけである。
- したがって Message Thread が `snapshotView()` /
  `applyLearnerRollbackFromSnapshot()` で同じ mutex を取る経路は、取得 1 回分
  （場合により I/O 1 回分）待たされない。

#### 19.14.3 是正 #3: 停止中の空 Snapshot

- `NoiseShaperLearner::isSnapshotSourceLive()` を追加した。`workerState ==
  Stopping` なら false、そうでなければ `isRunning()` と同じ判定である。
  atomic 2 個の読みであり、`sessionMutex` も `optimizerMutex` も取らない。
- 停止中の公開は `sessionId == 0` / `state == {}` / `isValid == false` を同時に
  満たす。invalid でも 4 要素・state・`isValid` をまとめて書く規約（§19.5）は
  維持する。
- `stopLearning()` は `workerState = Stopping` を先に publish し、`join` の後に
  `progress.status = Idle` を publish する。`isRunning()` だけを見ると join 中は
  true のままであるため、r1 は停止開始後に取得した Snapshot を valid として
  公開し得た。`isSnapshotSourceLive()` はこの区間で false になる。
- 停止完了後（`progress.status == Idle`）も false である。再学習を開始すると
  `WaitingForAudio` になり、新しい Session の Snapshot が公開される。

#### 19.14.4 r2 で追加した検証

| ID | 内容 | 実行 |
|---|---|---|
| R2-1 | 起動ゲート。ID 未公開では `launch()` がスレッドを開始しない。起動・停止・再起動の 3 巡で ID が単調増加する | `AudioEngineHarness`（`CONVOPEQ_C09S7_ROLLBACK_TEST=1`） |
| R2-2 | 学習中は valid、停止開始中と停止完了後は空、再学習後は新しい Session が valid | 同上 |
| R2-3 | 取得中に epoch・WriterId が変わったら公開しない。sequence は前進しない | 同上 |
| R2-4 | 取得中に `learnerSnapshotMutex_` を取れる（待ち時間を記録。合否は 1 ms 未満） | 同上 |
| R2-5 | WorkerId の並行読み書きで読みが常に有効値である | 同上 |
| R2-6 | 取得中に停止が始まったら、その Snapshot を公開しない | 同上 |
| RB-56 A r2 | 構造: ID が atomic、`reserve` / `launch` / `publishWriter` の存在、ゲートが `startThread()` より前、capture が lock より前 | `C09S7ProducerContractTests` |
| M36〜M39 | 変異試験。上記 4 点を狙う | 変異ドライバ（§19.14.5） |

#### 19.14.5 変異試験 M36〜M39

| ID | 変異 | 判定 | 検出した検査 |
|---|---|---|---|
| M36 | `healthySnapshotWorkerId_` を非 atomic に戻す | KILLED | RB-56 A（`std::atomic<std::uint64_t>` であること） |
| M37 | capture を `learnerSnapshotMutex_` の内側へ戻す | KILLED | RB-50 r2（capture が lock より前） |
| M38 | 取得後の停止確認を消す | KILLED | R2-6（停止中に取得した Snapshot を公開しない） |
| M39 | `isSnapshotSourceLive()` から `Stopping` 判定を消す | KILLED | R2-2 V2（停止開始中は isValid=false / sessionId=0 / state 空） |

M26〜M35（段階10 r1 の 10 件）も再確認し、すべて KILLED である。

### 19.15 段階10 r3 の限定是正（2026-12-08）

r2 のレビューで Owner が P0 として挙げた 2 点（テストの決定論化・Session 世代競合の
再現と修正）に対応した。是正 #1・#2 は承認済みであり設計変更しない。是正 #3 は
部分承認（停止判定は維持し、完了扱いにしない）。

#### 19.15.1 Worker 初回初期化の完了通知（設計 §5.4.1）

- 追加した seam: `convo::c09s7test::onWorkerInitialSessionInitialized(bool active)`。
  `workerThreadMain()` の初回 `initializeSession()` の直後に呼ぶ。`#if` の内側だけで
  宣言・呼び出し・定義が存在し、製品ビルドには現れない（RB-31 が検査する）。
- 追加した seam: `convo::c09s7test::onSnapshotCaptureCompleted()`。
  `publishHealthySnapshot()` の capture 完了直後（`learnerSnapshotMutex_` の外）に
  呼ぶ。capture と公開の間に停止・Session 切替を差し込むための点である。
- テスト側は condition_variable で通知を待つ。`isRunning()` と固定 sleep に
  依存しない。フックの設置と解除は RAII（`WorkerInitHookGuard` /
  `CaptureGateGuard`）で行い、timeout・途中 return でも解除する。
- 対象テスト（R2-2 V1/V4、R2-3、R2-4、R2-6、RB-50 V1）の順序を
  「`startLearning()` → 初回初期化の完了待ち → `resetLearningSession()`」へ変えた。
  r2 までの「reset → start」は、worker の初回 `initializeSession()` が後から
  Session を上書きし、間欠 FAIL を起こしていた。

#### 19.15.2 Session run 世代（設計 §7.4.4.1）

- `sessionRunGeneration_`（atomic）を追加し、`startLearning()` / `stopLearning()` /
  `beginSessionSwitch()` の 3 か所だけで加算する。
- capture は `sessionMutex` の内側・状態を読む前に世代を記録する。
- 公開は `learnerSnapshotMutex_` の内側で世代を照合し、不一致なら空へ落とす。
  `sessionMutex` を取らないため、ロック順序と保持範囲は変わらない。
- `LearnedStateSnapshot::sessionGeneration` は XML に書かない。

#### 19.15.3 r3 で追加した検証

| ID | 内容 | 実行 |
|---|---|---|
| R2-7 | capture A → 停止せず Session B へ差し替え → 公開。A は空へ落ち、次の publish で B が公開される | `AudioEngineHarness` |
| RB-31 r3 | 新 hook 2 件の宣言・呼び出しが `#if` の内側、定義はテスト TU だけ。世代の加算点が 3 か所、公開側が世代を比較する | `C09S7StructuralTests` |
| M40〜M42 | 世代照合の削除・加算点の削除・capture の世代記録削除を狙う変異 | 変異ドライバ |

M40〜M42 は 3 件とも KILLED、復元 3 件とも SHA-256 一致である。詳細は段階10 r3
報告書（`doc/work113/20261208-1300_C09S7段階10/stage10-completion-report-r3.md`）
§4・§8 に記録した。

### 19.16 段階10 r4: 停止開始の線形化点（2026-12-09）

r3 の run 世代は「Session の切替」と「停止・再開」を 1 つのカウンタで表していたが、
**停止開始が 2 つの atomic に分かれていた**。

```
stopLearning():
  1. sessionRunGeneration_ += 1        ← (a)
  2. workerState = Stopping            ← (b)
  3. shutdownWorkerThread()            ← join
```

(a) と (b) の間に capture が始まると、その capture は **新しい世代**と
**まだ Active のままの旧 Session**を組み合わせて記録する。この capture が
(b) の後に公開されると、live 判定は `workerState == Stopping` で false になるため
r3 の条件でも落ちるが、公開側の判定順序（live 再確認 → 世代照合）によっては
「世代は一致・live は取得時点で true」という組み合わせが残る。Owner の指摘は
この窓である。

#### 19.16.1 採用方式: run token（世代 + 停止境界の 1 語）

`std::atomic<std::uint64_t> sessionRunToken_` を新設し、次のように定義する。

| ビット | 意味 |
|---|---|
| bit0 | 停止境界（1 = 停止開始済み。`startLearning()` まで下りない） |
| bit1〜 | run 世代（`token >> 1`） |

- `startLearning()`: `beginSessionRun()` が **1 回の CAS** で
  `(token & ~1) + 2` を書く。世代 +1 と停止境界の解除を同時に行い、途中状態を作らない。
- `stopLearning()`: `fetchOrAtomic(sessionRunToken_, 1)` の **1 回の RMW** で
  停止境界を立てる。**これが停止開始の唯一の線形化点である。**
- `beginSessionSwitch()`: `fetchAddAtomic(sessionRunToken_, 2)` で世代だけ進める
  （停止境界は変えない。停止中の Session 切替でも停止は続いている）。
- `captureLearnedStateSnapshot()`: `sessionMutex` の内側・状態を読む前に
  token をそのまま `LearnedStateSnapshot::sessionRunToken` に記録する。
- `publishHealthySnapshot()`: `learnerSnapshotMutex_` の内側で、**token の完全一致**と
  **capture 時点の bit0 == 0** を 1 回の読みで検査する。不一致なら空へ落とす。

#### 19.16.2 なぜ 1 語にするのか（複数 atomic の個別読みで足りない理由）

`sessionRunGeneration_` と `workerState` を個別に読む方式では、次の 2 つの読みの間に
停止開始が入る順序を排除できない。

```
capture:  g  = generation.load()      // 旧世代
stop:     generation += 1             // 新世代
stop:     workerState = Stopping
capture:  live = isSnapshotSourceLive()   // false → 公開されない（これは防げる）
```

逆順（capture が新世代を読む）では次が起きる。

```
stop:     generation += 1             // 新世代（この直後に capture が読む）
capture:  g  = generation.load()      // 新世代
capture:  state = getState()          // 旧 Session のまま（まだ Active）
stop:     workerState = Stopping
publish:  世代一致・live は「取得時点」で判定すると true
```

公開側が live を **取得後**に読み直せば false になるが、その読み直しと公開の間に
再開（`startLearning()`）が入ると true に戻る。1 語の token なら、capture が読む値と
公開が読む値のどちらも「停止境界を含む」ため、この往復を 1 回の比較で閉じられる。

**複数 atomic の個別読みで足りない理由は、読みの間隔に停止開始が入れることである。**
2 つの atomic を同じ順序で読んでも、その 2 つの読みの間は不可分ではない。
1 語にまとめれば、停止開始（RMW 1 回）と capture の読み（1 回）の前後関係が
**全順序**になる。

#### 19.16.3 公開側の 5 つのタイミング（Owner 指示 B）

| # | タイミング | 結果 | 根拠 |
|---|---|---|---|
| 1 | live 判定の直前に停止開始 | 公開されない | live が false（`workerState == Stopping`） |
| 2 | live 判定の直後・token 照合の前に停止開始 | 公開されない | token 不一致（capture 時の bit0 = 0、現在の bit0 = 1） |
| 3 | token 照合の直後・公開の前に停止開始 | 公開されない | 公開の線形化点である最終照合 (b3) が **atomic RMW** であり、停止開始の RMW と同じ Modification Order に並ぶ（§19.16.3.1） |
| 4 | capture 開始後・完了前に停止開始 | 公開されない | capture が読む token は bit0 = 1（停止後）であり、`isRunStopBoundary` で落ちる |
| 5 | capture 完了後・公開前に停止開始 | 公開されない | token 不一致（#2 と同じ） |

#3 は (b3) の最終 token 照合で閉じる。#3 で「停止開始 → 即再開」が入る場合も、
再開（`beginSessionRun()` の CAS）が世代を進めるため token 不一致で落ちる。
live 再確認（c）は残すが、#3 の閉止は (b3) が担う（どちらか一方に依存しない）。

**#3 を閉じる（r4 後半で修正）**: 当初は「live 再確認（c）を公開の線形化点とする」
説明で妥協していたが、それでは (c) の後・書き込み（e）の前に停止が入ると、
**停止開始後に旧 Session が valid のまま書かれる**。実際に `stopLearning()` は
`releaseResources`（Message Thread）などから呼ばれ、書き込みと並走し得る。
そこで **write の直前に token をもう一度読む (b3) を追加し、これを公開の線形化点にした。**

```
(a) epoch 再読み
(b) worker ID 照合
(b2) token 照合（capture 時点）
(c) live 再確認
(b3) ★ 最終 token 照合（lock 内・write の直前）  ← 公開の線形化点
(d) 単調性
(e) 5 フィールドの書き込み
```

#### 19.16.3.1 (b3) は atomic RMW でなければならない（Owner 是正 2026-12-09）

**当初の (b3) は `sessionRunToken()`（= `std::atomic_load_explicit`）だった。これは誤りである。**
load は Modification Order に参加しないため、`stopLearning()` の `fetchOrAtomic()` と
「どちらが先か」を全順序で決められない。acquire load は「観測した値以降との同期」を
保証するだけで、**同時に走る RMW を必ず観測する保証はない**。したがって
「停止開始 → 旧 Session の valid 公開」を load だけでは排除できない。

そこで (b3) を **`sessionRunToken_` に対する atomic RMW** に変更した。

```cpp
// NoiseShaperLearner::linearizeSnapshotPublish()
return convo::fetchOrAtomic(sessionRunToken_, std::uint64_t { 0 },
                            std::memory_order_acq_rel);
```

`fetch_or(0)` は値を変えないが、Modification Order に 1 エントリを追加する。
これにより停止開始の RMW と **同じ atomic 上で全順序**になり、返る「変更前の値」で
どちらが先かを判定できる。

| (b3) の RMW と停止 RMW の順序 | 返る token | 判定 |
|---|---|---|
| (b3) が先 | bit0 = 0（停止前の値） | 公開は停止より前に線形化（規則違反ではない） |
| 停止 RMW が先 | bit0 = 1（停止後の値） | 空へ落とす（停止中の Snapshot を公開しない） |
| capture 時 token と不一致 | — | 空へ落とす |

- `sessionMutex` は取らない（atomic 1 個の RMW）。ロック順序は変わらない。
- RT スレッドはこのメソッドを呼ばない（公開経路専用）。
- 読み取り専用の `sessionRunToken()` は残す（b2 とテストが使う）。

**停止経路の網羅（Owner 指示 5）**: 停止境界を立てるのは次の 3 経路である。
いずれも token の bit0 を立てるため、b3 の RMW が停止を観測できる。

| 経路 | token の bit0 | 順序 |
|---|---|---|
| `stopLearning()`（`releaseResources` / `releaseResourcesForReconfigure` / パラメータ変更 / キュー経由） | `fetchOrAtomic(..., 1)` | RMW → `workerState = Stopping` |
| `~NoiseShaperLearner` | `fetchOrAtomic(..., 1)` を追加（r4b） | RMW → `Stopping` → join |
| `~AudioEngine` | Snapshot pipeline を先に停止（`shutdownHealthySnapshotPipeline`）→ learner の dtor | 同上 |

`releaseResourcesForReconfigure()` は **Snapshot pipeline を止めずに** `stopLearning()` を
呼ぶ（publisher が生存し続ける）。したがって「pipeline が先に止まるから安全」という
前提は置けない。b3 の RMW はこの経路でも停止を観測する。

「(b3) の RMW の後・(e) の前に停止が入る」余地は残るが、その場合も (b3) は停止より前に
線形化しているので**公開は停止より前に確定済み**であり、古い valid が残ることはない
（停止後は `releaseResources` と次回 publish が invalid を書く。設計 §3.7 契約 3）。

R2-11 はテストで設定した同期条件下の実 `stopLearning()` との競合を検査する。
**Modification Order 上の保証は、構造テスト（RB-31 / RB-50 の RMW 検査）と
変異 M49（RMW→load に戻す）が KILLED であることで別途裏づける。**

読み手は `learnerSnapshotMutex_` を取るため、書き込みは途中状態（torn）を見せない。

#### 19.16.4 維持する契約（Owner 指示 D）

- ロック順序は `learnerSnapshotMutex_` → Learner のセッションロックのまま。
  公開側は token 照合で `sessionMutex` を取らない。
- `learnerSnapshotMutex_` の保持範囲は増えない（atomic 1 回の読みのみ）。
- Worker 停止・join の契約は変えない（`shutdownWorkerThread()` は無変更）。
- RT スレッドは `sessionRunToken_` を読まない。待機・ロック・動的メモリを持ち込まない。
- 製品ビルドにテスト専用フックを含めない（`#if` の内側だけ）。

#### 19.16.5 r4 で追加した検証

| ID | 内容 | 実行 |
|---|---|---|
| R2-8a | capture 開始**直前**に**実際の** `stopLearning()` → capture は停止境界付き token を記録し、公開されない | `AudioEngineHarness` |
| R2-8b | capture 完了直後に**実際の** `stopLearning()` → 旧 capture は token 不一致で公開されない | 同上 |
| R2-8c | 停止 → 再開 → 新 Session 確定。停止境界が解除され、新 Session B が公開される | 同上 |
| R2-8d | 停止前の capture を保持したまま再開。旧 capture の token は新 run と一致せず、B だけが公開される | 同上 |
| R2-8e | 停止境界の set だけを行い、`workerState` は Running のまま。live が true でも公開されない（1 語化の直接証拠） | 同上 |
| R2-11 | 公開を最終 token 照合 (b3) の直前で止め、**実際の `stopLearning()`** を別スレッドで完了させる（停止境界は公開の write より前）。解放後、旧 Session は valid にならない | 同上 |
| RB-31 r4 | token の更新点（start の CAS 1・stop の OR 1・switch の ADD 1）、公開側の token 比較と停止境界判定 | `C09S7StructuralTests` |

#### 19.16.6 変異試験 M43〜M45

| ID | 変異 | 期待 |
|---|---|---|
| M43 | `stopLearning()` の停止境界 set を削除（世代も進めない） | **KILLED**（R2-8a・R2-8b・R2-8c V2 の 4 検査） |
| M44 | 公開側の `isRunStopBoundary` 判定を削除（r4 時点。b3 追加前） | **KILLED**（R2-8e の 3 検査） |
| M44 新 | (b3) の bit0 判定だけ削除（r4b のツリー） | SURVIVED（等価変異）。(b2) が同条件を含意 |
| M51 | (b2) の bit0 判定だけ削除（r4b のツリー） | SURVIVED（等価変異）。(b3) が同条件を含意 |
| M52 | **両方の bit0 判定を同時に削除** | **KILLED**（R2-8e 3 検査）。M44新/M51 の生存が重複であることの証明 |
| M45 | `beginSessionRun()` の停止境界解除を削除 | **KILLED**（R2-8c V3・R2-2 V4 の 6 検査） |
| M46 | 公開の最終 token 照合 (b3) を削除 | **KILLED**（R2-11） |
| M47 | (b3) の停止境界判定だけを削除（token 一致のみ） | **SURVIVED（等価変異）**・下記 |
| M48 | `captureLearnedStateSnapshot()` にファイル API を挿入 | **KILLED**（RB-50 r4「capture does no file I/O」） |
| M49 | (b3) を RMW から atomic load に戻す | **KILLED**（RB-31 / RB-50 の「b3 is an RMW」検査。4 件） |
| M50 | RMW は維持し、bit0 の判定だけ落とす | **SURVIVED（等価変異）**。(b2) の token 完全一致が bit0 を含意 |

**M47 が SURVIVED である理由（等価変異の証明）**: 停止開始は token の bit0 を
**1 回の RMW** で立て、他のビット（世代）を変えない。したがって
「capture 時の token == 現在の token」が成り立つなら、capture は停止開始より前に読んでおり、
(b2) の照合で `isRunStopBoundary(snapshot.sessionRunToken) == false` が既に成立している。
すなわち (b3) の停止境界判定は (b2) の判定に**含意される**。

| capture 時 bit0 | 停止開始との順序 | 現在の token | (b2) | (b3) の境界判定 |
|---|---|---|---|---|
| 0 | capture が先 | 一致（bit0=0） | 通過 | 通過（冗長） |
| 1 | 停止が先 | 不一致（bit0=1） | 不一致で落ちる | — |

どちらの行でも (b3) の境界判定は結果を変えない。**M47 は等価変異であり、
生存はテストの穴ではない。** (b3) は将来「停止境界だけを立てる別操作」が増えた場合の
防御として残すが、**M47 の生存を「未検出の欠陥」と書かない。**

### 19.17 段階10 r4: 初回初期化通知の active 値（2026-12-09）

`onWorkerInitialSessionInitialized(bool active)` は「初回 `initializeSession()` が
**完了した**こと」を通知する。`active` は「確定した Session が Active か」であり、
この 2 つは別である。

- 待機条件は **完了だけ** にする。`active == true` を待つと、初期化に失敗する構成で
  永久に待つ（今回のテストは失敗経路も検証する）。
- Retry では通知を出さない。通知は worker 起動 1 回につき 1 回であり、
  Retry の成功は `isCurrentSessionActive()` の変化で観測する。
- したがって、テストが「初期化処理の完了」と「Session が Active になったこと」を
  混同しないように、`active` の値を記録して経路ごとに検査する。

| 経路 | 通知 | active | Session |
|---|---|---|---|
| 初回成功 | 1 回 | true | Active |
| 初回失敗 | 1 回 | false | 非 Active（Failed） |
| 失敗 → Retry → 成功 | 初回のみ | false（初回の値） | Retry 後に Active |

R2-9 がこの 3 経路を実行時に検査する。Retry 成功はレートと bank を実測値へ戻して
`isCurrentSessionActive()` の変化で観測する。

**初回失敗の作り方（実測で確定）**: レートを 0 にするだけでは失敗しない。
`normalizeSessionSignature()` は bank が範囲内なら代表レート（48000 Hz）へ
フォールバックするため、初期化は成功する（R2-9 V2 の初版がこれで誤って PASS した）。
`NoValidSampleRate`（正規化の段 4・確定不能）へ落とすには **bank も範囲外**に
する必要がある。R2-9 V2/V3 は `sampleRate = 0` と `adaptiveCoeffBankIndex = -1` の
組合せで失敗させる。

