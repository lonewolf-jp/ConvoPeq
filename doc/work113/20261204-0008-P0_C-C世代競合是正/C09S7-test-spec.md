# C09S-7 テスト仕様書（第 6 版 第 9 次改訂 = 段階10 実装対応・r2）

- 対象設計書: `C09S7-rollback-generation.md`（第 6 版 第 9 次改訂）
- 対象 HEAD: `c4a3397ad9dd15c16a02b57d28612fbcf1562584` / branch `impl/p0-20261129`
- 位置づけ: 段階10（2026-12-08）でテストコードの実装を完了した。段階9 までは
  **テスト仕様のみ**であり、テストコード・製品ソース・`CMakeLists.txt` を
  変更していなかった。段階10 の実装内容は §27 に固定した。
- 目的: 第 6 版で追加した RB-24〜RB-41 の実行手順・期待結果・FAIL 条件を、
  実装者がそのまま実装できる粒度で定義する。RB-1〜RB-23 は設計書 §9 を
  正とし、本書では第 6 版で意味が変わる RB-22 の扱いだけを補足する。
- 番号: RB-1〜RB-58。RB-1〜RB-39 は改番・削除しない。RB-40 / RB-41 が
  第 6 次改訂の追加分。第 7 次改訂は RB 番号を追加・削除・改番せず、
  RB-40 にケース #7 を追加しただけである。第 8 次改訂は RB-42 / RB-43 を
  追加した（RB-40 の期待値は不変）。
- 第 8 次改訂 R1（2026-12-06・v6r8 レビュー対応）: RB-43 #6 の入力と期待値を
  3 段正規化に沿って修正し（§21.4）、RB-34 の 17 ケース構成を明記した（§12.4）。
- 段階10 r2（2026-12-08）: Owner 判断で承認された 3 点の限定是正に合わせ、
  §27.6 / §27.11 / §27.16 を実装へ同期し、§27.17（R2-1〜R2-6）を追加した。
  M1（max 20 マイクロ秒）の性能契約は変更していない。RB 番号は変更していない。

## 0. 本仕様の適用範囲

| 範囲 | 内容 |
|---|---|
| 詳細を定めるもの | RB-24〜RB-43（第 6 版で追加、RB-40 / RB-41 は第 6 次改訂、RB-42 / RB-43 は第 8 次改訂） |
| 設計書を正とするもの | RB-1〜RB-23（第 5 版までに確定。本書は変更しない） |
| 補足するもの | RB-22（第 6 版での位置づけの明確化。期待値は変えない） |

RB-1〜RB-23 の手順・期待値は `C09S7-rollback-generation.md` §9.1〜§9.9 を参照する。
本書は、第 6 版で追加した状態型（`SignatureCaptureResult` / `SessionState`）と
deterministic test の実装可能性を、実装者が再解釈なしに実装できる粒度で書く。

### 0.1 第 5 版からの変更点（テスト仕様）

変更点 1〜15 が初稿〜第 3 次改訂、16〜19 が第 4 次改訂、20〜23 が
第 5 次改訂、24〜30 が第 6 次改訂、31〜36 が第 7 次改訂
（独立レビュー 6 件対応）、37〜43 が第 8 次改訂、44〜49 が段階10 r2 の
限定是正（2026-12-08）である。

| # | 第 5 版 | 第 6 版 | 理由 |
|---|---|---|---|
| 1 | RB-22 の PASS を一貫性の証拠として扱い得た | 補助的な競合検出と明記（§9.6） | 確率的テストの限界（問題 C） |
| 2 | 取得失敗の検証が無い | RB-24（`Unstable` の拒否）、RB-29（`Unstable` の扱い） | 問題 A |
| 3 | 初期化失敗後の前署名の検証が無い | RB-25（A → B 失敗 → A snapshot 拒否）、RB-27（非 `Active` の署名） | 問題 B |
| 4 | 取得途中の混在の検証が無い | RB-28（取得段階フックで順序固定） | 問題 C |
| 5 | `Active` の署名の整合性検証が無い | RB-30（不整合なら `Failed`） | 問題 A / B |
| 6 | フックの検査が 1 つだけ | RB-31（3 つのフックと `CMakeLists.txt`） | 問題 C |
| 7 | テスト用アクセスが `Learner` 側だけ | `C09S7EngineTestAccess` を追加（§1.4） | RB-25 / RB-28 / RB-30 で engine の atomic を操作する |
| 8 | 範囲外 bank で「学習は開始できる」前提 | RB-30 で `Failed` を固定（RB-14 は正規化のみ） | 問題 A の帰結 |
| 9 | 初期化失敗後のワーカー動作の検証が無い | RB-32（初回・再初期化を別々に構造検査） | 問題 A / B |
| 10 | 初回失敗時に Multi-start へ進む | RB-32 A（`activeSession` を唯一の入口条件にする） | 問題 A |
| 11 | 同一条件で 5 ms 周期の再初期化を繰り返す | RB-33 / RB-34（条件変化と上限付きバックオフ） | 問題 A |
| 12 | バックオフ中の停止を検証しない | RB-35（停止要求で次のスライス境界に中断。合格上限 200 ms、実装スライス 25 ms） | 問題 A / B |
| 13 | 条件変化で待機が打ち切られる前提だった | RB-38（待機中は監視しない）。RB-33 §11.4 で判定時点を明記 | 第 6 版第 2 次改訂の Owner 判断 |
| 14 | `Unstable` / `Captured` の連続遷移の検証が無い | RB-37（A: activeSession あり / B: なし） | 振動時の挙動を固定する |
| 15 | Multi-start の可否が構造検査だけ | RB-36（`decideMultiStartRun()` の純粋関数テスト） | 状態遷移を値で固定する |
| 16 | 正規化前後の署名を直接比較し、bitDepth も比較していない | RB-33 #11〜#18、RB-32 B-7〜B-10（第 5 次改訂で B-11〜B-16 を追加） | 0 Hz fallback 後の空転と bitDepth 変更の見逃しを防ぐ |
| 17 | 初回 `resume=false` が再試行で true に化ける | RB-39、RB-32 B-9 | 新規開始と再開を混同しない |
| 18 | RB-35 が待機中の停止を検証していない | RB-35 #1 / #2（待機開始後に `request_stop()`） | 応答性を実測する |
| 19 | RB-37 の PASS を実ワーカーの保証と読める | RB-37 を「テストモデル」と明記。RB-32 D が実コードを検査 | 保証範囲の混同を防ぐ |
| 20 | 正規化関数の引数型・戻り値型がコード例と宣言で不一致 | RB-32 B-11〜B-16（`toKey()` 経由の `RollbackSessionKey`、引数 2 個） | そのままではコンパイルできない |
| 21 | 失敗系列の再試行で resume が初回値に戻る | `nextAttemptResume()`、RB-39 の 8 段シーケンス、RB-34 #13〜#16 | B まで積んだ学習が捨てられる |
| 22 | RB-33 #12 の期待が正規化の優先順位と矛盾 | #12 を `Wait`（段 2 の 44100）に修正し、#12a（段 3）を追加 | 段 1→2→3 の順序を守る |
| 23 | 25 ms が停止応答の上限と読める | 25 ms = 実装スライス、200 ms = 合格上限、実時間保証なしの 3 つに分離 | 設計値と実測の混同 |
| 24 | `engineRateHz()` がメンバーへアクセスできない型・配置 | `int engineRateHz(const AudioEngine&)` のファイルローカル関数へ。`checkedRateHz()` を追加し `captureSessionSignature()` と共有 | そのままではコンパイルできない |
| 25 | RB-32 B-4 が `sameAsActive` 内側限定で D-4/D-5 と矛盾 | B-4 を「`activeSession` ガードの後ろ」に修正。学習本体の入口を `activeSession` の有無へ | `Unstable` + active で学習が止まる |
| 26 | `sessionMutex` の取得責務が文書で不一致 | `resetLearningSession()` 内部取得へ統一。テストアクセスの契約を修正（§1.4） | 非再帰 mutex の二重取得 |
| 27 | 比較用正規化の責務が不明瞭 | `evaluateSessionInitRetry()` の内部で 1 回だけ正規化。`candidate` を「正規化前の実測キー」と定義。#19 で冪等性 | 二重適用・比較順序の不一致 |
| 28 | HardReset の `sessionId = 0` が仕様から欠落 | RB-40 を追加し、`drainCaptureQueue()` の識別条件と対で固定 | HardReset 後に学習が止まる |
| 29 | レート変換の NaN / 範囲外が未定義 | RB-41（`checkedRateHz()` の 10 ケース）を追加 | 未定義動作 |
| 30 | 文書の参照ずれ・条件文の不一致 | RB-33 #8/#13 の `failedKey` 表記、`I-2` の限定、§1.5 参照の修正 | 参照先の誤り |
| 31 | RB-33 #20 の入力が条件 2 を判別できない | #20 を bank 180 + `kRateCaptureFailed` へ変更し、条件 2 の説明を rate の有効性込みに修正 | 入力どおりでは `Attempt` になり FAIL する |
| 32 | `makeDrainSession()` の呼び出しが 2 引数 | 3 引数へ統一し、契約を §18.3 に追加 | 宣言と不一致でコンパイルできない |
| 33 | メインループの標準形が 2 か所 | 設計書 §4.7.3 を唯一の標準形へ。本書は設計書を参照 | 実装の写し間違い |
| 34 | RB-40 #4 の期待が「drain を生成しない」 | 「戻り値は `activeKey` のまま」と「呼び出し側は初期化経路へ」に分離 | 純粋関数は常に値を返す |
| 35 | 設計書 §9.15 の構造検査参照が B-19（本書 §19.2 は B-20 で正） | 設計書を B-20 へ統一。対応表の `checkedRateHz()` の配置も修正 | 参照先の誤り |
| 36 | 条件 2 の説明が stability だけ | stability + 正規化後レートの有効性へ統一 | コードとの不一致 |
| 37 | 正規化済み candidate が比較と HardReset 判定で別 | `SessionInitRetryEvaluation` を返し、`normalizedCandidate` を共有。ワーカーは正規化しない（§11.3 の注記、§18.3） | 0 Hz fallback で HardReset を検出できない |
| 38 | HardReset 後の `Unstable` で wildcard が失われる | RB-42 を追加し、`DrainSessionState` の複数周遷移を固定 | 新 DSP のブロックが `droppedBySession` に計上される |
| 39 | HardReset 判定の候補が正規化前 | RB-40 の契約を `normalizedCandidate` へ。fallback 共有の検出は RB-43 | 比較側と判定側の値が食い違う |
| 40 | `activeSession.sessionId = 0` が rollback 署名を壊す | RB-32 D-9 と RB-42 S-8 で「書き換えない」を構造検査 | `InvalidCurrentSession` で rollback が拒否される |
| 41 | 2 回目の HardReset を区別できない | RB-42 #5 で `lastObservedSessionId` と `hardResetGeneration` を固定 | 前回の wildcard を引き継ぐ |
| 42 | 解除条件が「`Captured` 1 回」と読める | RB-42 #2〜#6 と §20.4 で解除条件を明示 | 新 DSP のブロックを落とす |
| 43 | 比較と HardReset 判定の一致を値で示していない | RB-43 を追加（同じ正規化値を 2 つの入口に通す） | 片側だけ正規化する実装を検出できない |
| 44 | R2-1〜R2-6 が存在しない | §27.17 を新設（起動ゲート・停止中の空・stale 拒否・lock 範囲・ID 並行・取得中停止） | 是正 #1〜#3 の実行時検証が必要 |
| 45 | RB-50 の valid 条件が `isRunning()` のまま | §27.6 を `isSnapshotSourceLive()` に直し、V2 を V2a / V2b に分割 | join 中も `isRunning()` は true（是正 #3） |
| 46 | RB-56 A に r2 の構造検査が無い | §27.11 に atomic 型・3 段起動・ゲート位置・capture 位置を追加 | M36 / M37 を KILLED にする |
| 47 | 変異表が M26〜M35 で止まっている | §27.16 に M36〜M39 を追加 | r2 の 4 点を狙う |
| 48 | 停止の判定点が文書に無い | §27.6 に `workerState == Stopping` を明記 | 停止「開始」を観測できる唯一の点 |
| 49 | lock の待ち時間を記録していない | §27.17 R2-4 で待ち時間を記録（合否は 1 ms 未満） | 取得が lock の外にあることの実行時の証拠 |

**第 7 次改訂（2026-12-05）**で、RB-33 #20 の入力と条件 2 の説明、
`makeDrainSession()` の呼び出し、RB-40 #4 の期待値を修正した。
RB 番号は変えない。設計書 §17.9 と本節の変更点 31〜36 が対応する。

**第 8 次改訂（2026-12-06）**で、RB-42 / RB-43 を追加し、RB-32 の
B-7 / B-11〜B-17 と D-9 の検査内容を新しい API に合わせて置換した（行数は不変）。
RB-34 に #17 を追加した。RB-33 の判定表・期待値、RB-34〜RB-41 の期待値は
変えない（RB-33 は戻り値の `.decision` を比較し、#21 / #22 を追加）。
設計書 §17.10・§18.7 と本節の変更点 37〜43 が対応する。

**RB-33〜RB-35、RB-37、RB-39 の判定表は設計書 §9.12 / §9.13 と同一である。**
第 5 次改訂（2026-12-05）で、RB-32 に B-11〜B-16、RB-33 に #12 の修正と #12a、
RB-34 に #13〜#16、RB-39 に 8 段シーケンスを追加した。設計書 §17.7 と
本節の変更点 20〜23 が対応する。
第 6 次改訂（2026-12-05）で、RB-32 に B-17〜B-20・D-6〜D-9、RB-33 に #19、
RB-40 / RB-41 を追加した。RB-32 の B-4 は期待値を修正し、番号は変えない。
設計書 §17.8 と本節の変更点 24〜30 が対応する。
RB-36 の 4 ケースとシーケンスも設計書 §9.13.1 と同一である。片方を変更したら、
もう片方も同じ変更をする。

**RB-1〜RB-21、RB-23 の手順・期待値は変更しない。** 第 6 版で意味が変わるのは
RB-14 の位置づけ（正規化の結果と初期化の可否を分離）と RB-22 の位置づけだけで、
どちらも期待値そのものは変えない。

## 1. 前提と共通事項

### 1.1 実行入口

| 入口 | 対象 | 起動方法 |
|---|---|---|
| `AudioEngineHarness`（opt-in） | RB-1〜RB-8、RB-10〜RB-22、RB-24〜RB-30、RB-47〜RB-50、RB-52、RB-56（H・I）、RB-57 | 環境変数 `CONVOPEQ_C09S7_ROLLBACK_TEST=1` |
| `C09S7StructuralTests` | RB-9、RB-13、RB-23、RB-31、RB-32 | `ctest -R C09S7Structural` |
| `C09S7ProducerContractTests`（段階10 で追加） | RB-44、RB-45、RB-46、RB-49（構造）、RB-53、RB-54、RB-55（構造）、RB-56（A・D・G1）、RB-58 | `ctest -R C09S7ProducerContract` |
| `ISRSemanticValidationTests` | RB-45（K の境界）、RB-55（C1・C2・C4・C7）、計1（§27.14 の実行時間） | `ctest -R ISRSemanticValidationRejects` |
| 既存の `AudioEngineHarness` スイート | 上記以外 | 変更しない |

既定スイートへは追加しない。RB-24〜RB-30 は `Learner` 実体とスレッドを使うため、
既存の `CONVOPEQ_NS_RESTORE_SYNC_TEST` と同じ opt-in 方式にする。

### 1.2 環境の隔離

- `CONVOPEQ_APPDATA_DIR` を一時ディレクトリへ設定する。実 `%APPDATA%\ConvoPeq` を
  汚さない（`AppDataRoot.h:28`）。
- `AudioEngine` は `initialize()` / `prepareToPlay()` を呼ばない。未 prepare の
  デストラクタが shutdown を待つ既知事項があるため、既存
  `NoiseShaperRestoreSyncTests` と同じくプロセス終了で回収する
  （`NoiseShaperRestoreSyncTests.cpp:71-73` の実測コメント）。
- 各 RB は独立したプロセス起動で実行する。前の RB の状態を持ち越さない。

### 1.3 待機とタイミング

- `sleep` / `sleep_for` を待機目的で使わない。同期はフック + `std::condition_variable`
  で行う。
- タイムアウトを設ける場合は「テストのハング検出」のみに使い、判定には使わない。
  タイムアウトで FAIL したら「順序が想定と違う」として記録する。
- フックの待機はテストのメインスレッドで行わない（デッドロック回避）。

### 1.4 テスト用アクセス

`C09S7RollbackTestAccess`（`Learner` 側）と `C09S7EngineTestAccess`（engine 側）の
2 つを置く。どちらも friend 宣言は無条件、定義はテスト TU のみである。

`C09S7RollbackTestAccess`（friend 宣言は無条件、定義はテスト TU のみ）に次を置く。
設計書 §5.4.3 の方針を維持する。

| 関数 | 用途 | `sessionMutex` |
|---|---|---|
| `resetLearningSession(learner, result, resume)` | private の初期化を直接呼ぶ。`result` は `SignatureCaptureResult`。`Captured` を作る補助として `captured(learner, sig)` を置く | **取得しない**（関数内部で取得する） |
| `signature(learner)` | `currentSession_.signature` を読む | 取得しない（読む側で `sessionMutex` を取る） |
| `lifecycle(learner)` | `currentSession_.lifecycle` を読む | 取得しない（同上） |
| `generation(learner)` | `currentSession_.generation` を読む | 取得しない（同上） |
| `applyRollback(learner, state, key)` | `tryApplyRollbackSnapshot()` を呼ぶ | 取得しない（関数内部で取得する） |
| `configureCallCount(learner)` | `configureEvaluationContexts()` の呼び出し回数 | 不要（`#if` 内の静的カウンタ） |
| `initialCoeffCallCount(learner)` | 初期係数計算の呼び出し回数 | 不要（同上） |
| `setLifecycle(learner, lifecycle, sig)` | `currentSession_` を直接設定する（RB-26 / RB-27 / RB-30） | **取得しない**（テスト TU が直接書く。製品経路ではない） |
| `beginSessionSwitch(learner)` / `abortSessionInitialization(learner, reason)` / `commitSessionInitialized(learner, sig)` | mutex 保持前提の遷移関数を呼ぶ（RB-27 は `Failed` を作る） | **取得する**（テストアクセス側で `lock_guard` を取ってから呼ぶ） |
| `waitForRetryOrStop(deadlineMs, stopToken)` | 再試行待機を直接呼ぶ（RB-35） | 不要 |
| `makeSessionInitRetryInput(engine, captured, nowMs, resume)` | RB-33 の入力を組み立てる補助（設計書 §4.7.3）。`toKey()` だけを行い、正規化はしない | 取得しない（純粋） |
| `makeInitialRetryState(input, reason)` | 初回失敗の状態を作る補助。`resume` は `input.resume` から取る（設計書 §4.7.3） | 不要 |
| `advanceRetryAfterFailure(state, input, normalizedCandidate, reason)` | 失敗を記録して次の状態を返す補助。`reason` と `resume` を設定し、`normalizedCandidate` をそのまま渡す（設計書 §4.7.3） | 不要 |
| `isConsistentSignature(learner)` | `isConsistentSessionKey(toKey(currentSession_.signature))` を返す（RB-30） | 取得しない（読む側で取る） |
| `captureSessionSignature(learner)` | private の取得関数を直接呼ぶ（RB-28 / RB-29） | 取得しない（関数は mutex を取らない） |
| `captured(learner, sig)` | `{ Captured, sig }` を作る（RB-24 / RB-25 / RB-26 / RB-30） | 不要 |
| `unstable()` | `{ Unstable, {} }` を作る（RB-24 / RB-29） | 不要 |
| `checkedRateHzForTest(double)` | `checkedRateHz()` を直接呼ぶ薄いラッパー（RB-41） | 不要 |

`AudioEngine` 側にも 1 つテスト用アクセスを置く。設計書 §10 に記載する。

| 関数 | 用途 |
|---|---|
| `C09S7EngineTestAccess::setSampleRate(engine, double)` | RB-25 / RB-28 / RB-30 で `currentSampleRate` を 0.0 や NaN にする |
| `C09S7EngineTestAccess::setDitherBitDepth(engine, int)` | 同上（`setDitherBitDepth()` を経由せず atomic を直接設定する） |
| `C09S7EngineTestAccess::setAdaptiveBankIndex(engine, int)` | RB-28 で取得途中の bank を書き換える |

friend 宣言は無条件（`AudioEngine.h:4597-4610` の既存テストアクセスと同じ方針）。
定義はテスト TU にだけ置き、製品 TU には存在しない。RB-31 の検査対象に含める。

`configureCallCount` / `initialCoeffCallCount` はテスト専用のカウンタであり、
製品 TU には存在しない。`#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)` の内側に置く。

**`setLifecycle()` の扱い**: この関数は遷移関数を経由せず `currentSession_` を
直接書くため、I-1（`lifecycle != Active` なら署名は全 0）を破る状態も作れる。
RB-26 は「非 `Active` のときに consumer がどう振る舞うか」を固定するテストで
あり、不正な状態を意図的に作る必要がある。**テスト用途に限定し、`Active` の
場合は `sig` を渡す、非 `Active` の場合は `sig` を全 0 にする、という 2 つの
使い方だけを許す**（RB-31 の構造検査で、`setLifecycle` の定義がテスト TU に
だけあることを確認する）。

**`sessionMutex` の取得責務（第 6 次改訂で現行ソースに合わせた）**:

| 呼び出し | mutex |
|---|---|
| `C09S7RollbackTestAccess::resetLearningSession()` | **取らない**（`NoiseShaperLearner::resetLearningSession()` が内部で取得する。`NoiseShaperLearner.cpp:1244`） |
| `beginSessionSwitch()` / `abortSessionInitialization()` / `commitSessionInitialized()` | テストアクセス側で `std::lock_guard<std::mutex>` を取ってから呼ぶ（非再帰 mutex の二重取得を避ける） |
| `signature()` / `lifecycle()` / `generation()` / `isConsistentSignature()` | テストアクセス側で `sessionMutex` を取ってから `currentSession_` を読む |
| `applyRollback()` | 取らない（`tryApplyRollbackSnapshot()` が内部で取得する） |
| `captureSessionSignature()` | 取らない（関数は mutex を取らない） |
| `setLifecycle()` | テストアクセス側で `sessionMutex` を取ってから `currentSession_` を書く |

**禁止**: `resetLearningSession()` を呼ぶ前にテストが `sessionMutex` を取ること。
製品コードの `sessionMutex` は非再帰 `std::mutex` であり、二重取得はデッドロックする。
`setLifecycle()` は製品の遷移関数を経由せず直接書くため、テスト TU にだけ定義し、
`C09S7StructuralTests` で「`setLifecycle` の定義がテスト TU にだけ存在する」ことを
検査する（RB-31）。

### 1.5 テスト用フック（設計書 §9.10.1 の要約）

```cpp
namespace convo::c09s7test
{
    void onSignatureCaptureStage(int stage) noexcept;
    void onSessionLifecycleChanged(int from, int to) noexcept;   // SessionLifecycle の値
    void onSessionCriticalSectionEntered(const NoiseShaperLearner& learner) noexcept;
}
```

`onSessionLifecycleChanged` の引数を `int` にする理由は本書 §21.1 の項目 3 にある
（設計書では §15.1 に同じ記述を置いている）。`SessionLifecycle` は
`NoiseShaperLearner` の private enum であり、`convo::c09s7test` からは名前を
解決できないため、値渡しにする。

3 つとも関数ポインタ 1 個の `std::atomic` で差し替える。`nullptr` のときは
1 回の load で終わる。製品ビルドでは宣言も呼び出しも存在しない（RB-31）。

### 1.6 再試行制御の型（設計書 §4.7.4）

RB-33 / RB-34 が使う純粋型。`src/audioengine/SessionInitRetryPolicy.h` に置く。

| 名前 | 用途 |
|---|---|
| `SessionInitFailureReason` | `None` / `UnstableCapture` / `NoValidSampleRate` / `InconsistentSignature` |
| `kRateCaptureFailed` | `std::numeric_limits<int>::min()`。レート変換不能の番兵 |
| `SessionInitRetryState` | `armed` / `resume` / `failedKey` / `reason` / `failedEngineRateHz` / `backoffMs` / `nextAttemptMs` |
| `SessionInitRetryInput` | `candidate`（`RollbackSessionKey`）/ `engineRateHz` / `captureIsStable` / `resume` / `nowMs` |
| `SessionInitRetryDecision` | `Attempt` / `Wait` |
| `SessionInitRetryEvaluation` | `decision` と `normalizedCandidate`（正規化済みキー）。第 8 次改訂で追加 |
| `evaluateSessionInitRetry()` | 状態と入力から `SessionInitRetryEvaluation` を返す。正規化は内部で 1 回だけ |
| `recordSessionInitFailure(state, input, normalizedCandidate)` | 失敗を記録し、バックオフを進める。`failedKey` には渡された値をそのまま入れる（再正規化しない） |
| `clearSessionInitRetry()` | 成功時にゲートをクリアする（`armed = false`、`backoffMs = 0`。`resume` は保持） |
| `nextAttemptResume()` | `(hasActiveSession, state, initialResume)` から再試行の `resume` を返す（pure・状態を変更しない） |
| `normalizeForComparison(raw, engineRateHz)` | `RollbackSessionKey` を受け取り、同じ型を返す比較用の正規化（設計書 §4.7.3.1）。実行するのは `evaluateSessionInitRetry()` と `makeInitialRetryState()` の 2 か所だけ。`recordSessionInitFailure()` は評価済みの値を記録する |
| `sameSessionForCompare(a, b)` | `RollbackSessionKey` 2 つを受け取り、3 要素を比較する（`sessionId` は見ない） |
| `makeDrainSession(activeKey, capturedIsStable, candidate)` | 学習 drain 用のキーを返す。HardReset の `sessionId = 0` 互換を含む（RB-40） |
| `toKey(signature)` | `SessionSignature` → `RollbackSessionKey` の変換（Learner 側の private static） |

定数は `kSessionInitRetryInitialDelayMs = 250`、
`kSessionInitRetryMaxDelayMs = 5000`、`kSessionInitRetryPollIntervalMs = 25`。

Multi-start の判断は `src/audioengine/MultiStartGate.h`（新規・純粋）に置く。

| 名前 | 用途 |
|---|---|
| `MultiStartDecision` | `shouldRun`（実行可否）と `nextPending`（次の pending） |
| `decideMultiStartRun(bool multiStartPending, bool hasActiveSession)` | 4 入力の組み合わせを返す `constexpr` 純粋関数 |

`shouldRun` と `nextPending` は 1 回の呼び出しで同時に返る。呼び出し側が
片方だけ使うと判断がずれるため、2 つの関数に分けない（RB-36 が固定）。

`SessionState.lastFailure`（`NoiseShaperLearner` の private）は
`SessionInitFailureReason` を持つ。テストからは
`C09S7RollbackTestAccess::lastFailureReason(learner)` で読む。
`errorMessage` の文字列比較はしない（文言変更に弱いため）。


## 2. RB-24: `Unstable` の初期化拒否（問題 A）

### 2.1 目的

取得失敗（`Unstable`）が bank 0 / 44100 Hz の初期化に化けないことを固定する。

### 2.2 手順

1. `Learner` を構築する（`start()` は呼ばない）。
2. `resetLearningSession()` は引数の `SignatureCaptureResult` をそのまま使うため、
   関数内で `captureSessionSignature()` は呼ばれない（呼び出し元である
   `workerThreadMain` が取得する設計）。RB-24 は引数で `Unstable` を直接渡す。
3. `C09S7RollbackTestAccess::resetLearningSession(learner, unstable(), false)` を呼ぶ。
   取得結果を `Unstable` に固定したまま、初期化を直接呼ぶ。
   比較用に `sigA`（48000 / 24 / bank 24 / sessionId 42）を用意し、
   呼び出し後に署名が `sigA` と一致しないことも確認する。
4. 直後に次を観測する。
   - `lifecycle(learner)`
   - `progress.status`
   - `getErrorMessage()`
   - `configureCallCount(learner)`
   - `initialCoeffCallCount(learner)`
   - `signature(learner)` の 4 要素
5. `applyRollback(learner, stateA, keyA)` を呼び、`applied` と `result` を観測する。

### 2.3 期待結果

| 観測項目 | 期待値 |
|---|---|
| `lifecycle` | `SessionLifecycle::Failed` |
| `progress.status` | `Status::Error` |
| `errorMessage` | `"Learning session rejected: unstable session signature"` |
| `configureCallCount` | 0 |
| `initialCoeffCallCount` | 0 |
| `signature` | 全 0（`sessionId` / `sampleRateHz` / `bitDepth` / `bank`） |
| `applied` | `false` |
| `result` | `InvalidCurrentSession` |

### 2.4 FAIL 条件

- `lifecycle` が `Active` または `Initializing` のまま。
- `configureCallCount` または `initialCoeffCallCount` が 1 以上。
- `signature.sampleRateHz == 44100`（bank 0 の代表値で初期化した）。
- `signature.sessionId != 0`（失敗を署名として公開した）。
- `applied == true`。

### 2.5 判別力（変種テスト）

「`Unstable` を全 0 の署名として扱う」変種を一時適用すると、この RB は
`signature.sampleRateHz == 44100` または `initialCoeffCallCount > 0` で FAIL する。
変種の適用と復元は 1 ファイル内で完結させ、`src` にマーカーが残っていないことを
確認する。記録は `tests/C09S7-RB-evidence.md` に行う。

## 3. RB-25: A → B 失敗 → A snapshot 拒否（問題 A / B）

### 3.1 目的

Owner 指示の必須シナリオを 1 つの直列テストで固定する。

### 3.2 手順

1. `Learner` を構築する（`start()` は呼ばない）。
2. **A の正常初期化**: `resetLearningSession(learner, captured(learner, sigA), false)`
   を呼ぶ。
   `sigA` はレート既知（48000）、bank 24（srBank 1 / bdIdx 1 / mode 0）、
   `sessionId 42`。
3. **A の snapshot 取得**: `captureLearnedStateSnapshot()` を呼び、
   4 要素と State を保持する。State は `bestScore = 11.0`、
   `iteration = 7` など A 固有の値にする。
4. **B への切替開始**: レート不明の状態を作る。`AudioEngine` の
   `currentSampleRate` は既定 48000.0 なので、テスト用アクセス
   `C09S7EngineTestAccess`（friend 宣言は無条件、定義はテスト TU のみ）で
   0.0 にする。`ditherBitDepth` も 0 にする。
   `resetLearningSession(learner, captured(learner, sigB), true)` を呼ぶ。
   `sigB` は `sessionId 43`、`sampleRateHz 0`、bank 180（範囲外）。
   段 2（有効 bank の代表値）も段 3（実デバイスレート）も成立しないため、
   段 4 の初期化拒否に落ちる。
5. **B の初期化失敗の確認**: `lifecycle`、`Status`、`signature` を観測する。
6. **A の snapshot を適用**: `applyRollback(learner, stateA, keyA)` を呼ぶ。
7. **拒否の確認**: `applied`、`result` を観測する。
8. **State の確認**: `getState()` で `bestScore` / `iteration` を読み、
   A の値が復元されていないことを確認する。
9. **署名の確認**: `signature(learner)` が A の値でないことを確認する。

### 3.3 期待結果

| 段階 | 観測項目 | 期待値 |
|---|---|---|
| 2 | `lifecycle` | `Active` |
| 2 | `signature` | `sigA` と一致 |
| 4 | `lifecycle` | `Failed` |
| 4 | `signature` | 全 0 |
| 4 | `progress.status` | `Status::Error` |
| 4 | `errorMessage` | `"Learning session rejected: no valid sample rate"` |
| 6 | `applied` | `false` |
| 6 | `result` | `InvalidCurrentSession` |
| 8 | `bestScore` | A の 11.0 ではない（0 のまま、または直前の値） |
| 9 | `signature.sessionId` | 42 ではない（0） |

### 3.4 FAIL 条件

- 段階 4 で `lifecycle` が `Active` のまま（失敗を反映していない）。
- 段階 6 で `applied == true`（前セッションの snapshot を適用した）。
- 段階 8 で `bestScore == 11.0`（A の State が復元された）。
- 段階 9 で `signature.sessionId == 42`（A の署名が残った）。

### 3.5 判別力

第 5 版の実装（失敗時に `currentSessionSignature_` を更新しないだけ）は、
段階 6 で `Match` を返し `applied == true` になる。この RB はその実装で FAIL する。

## 4. RB-26: `Initializing` 中の rollback 拒否（問題 B）

### 4.1 目的

切替開始から初期化完了までの間、rollback が許可されないことを
deterministic に固定する。

### 4.2 前提: `Initializing` は外部から観測できない

`resetLearningSession()` は `beginSessionSwitch()` から
`commitSessionInitialized()` まで `sessionMutex` を保持し続ける。
`tryApplyRollbackSnapshot()` も同じ mutex を取るため、**他スレッドが
`Initializing` を観測することはない**。切替中に rollback を試みると mutex で
待たされ、切替完了後の状態で判定される。

当初は「別スレッドで初期化を開始し、`onSessionLifecycleChanged` で
`Initializing` を観測してから rollback を試す」手順を書いたが、これは
mutex 待ちでデッドロックする。**第 6 版ではこの手順を撤回する。**

### 4.3 手順（状態ごとの判定を直接固定する）

1. `Learner` を構築する。
2. `C09S7RollbackTestAccess::setLifecycle(learner, Initializing, zeroSignature)` で
   `Initializing`（署名全 0）を直接作る。
3. A の snapshot を `applyRollback()` に渡し、`applied` と `result` を観測する。
4. 同じ手順を `Failed` / `Empty` でも繰り返す。
5. `C09S7RollbackTestAccess::setLifecycle(learner, Active, sigA)` で `Active` にし、
   同じ A の snapshot を渡す。`applied == true`、`result == Match` を確認する。
6. `setLifecycle` で `Active` + `sigB` にし、A の snapshot を渡す。
   `applied == false`、`result == Mismatch` を確認する。

### 4.4 期待結果

| 段階 | `lifecycle` | `applied` | `result` |
|---|---|---|---|
| 3 | `Initializing` | `false` | `InvalidCurrentSession` |
| 4 | `Failed` | `false` | `InvalidCurrentSession` |
| 4 | `Empty` | `false` | `InvalidCurrentSession` |
| 5 | `Active` + sigA | `true` | `Match` |
| 6 | `Active` + sigB | `false` | `Mismatch` |

### 4.5 FAIL 条件

- 非 `Active` のいずれかで `applied == true`。
- 非 `Active` のいずれかで `result == Mismatch`。
  `Mismatch` は「現在側が有効だが値が違う」を意味し、非 `Active` を
  `Active` として扱ったことになる。
- 段階 5 で `result != Match`（対照実験が成立していない。テスト実装の誤り）。
- 段階 6 で `result != Mismatch`（同上）。

### 4.6 直列化の構造検査

`resetLearningSession()` の本体で `beginSessionSwitch()` と
`commitSessionInitialized()` が同じ `sessionMutex` の臨界区間にあることを
`C09S7StructuralTests` で検査する。これが崩れると `Initializing` が他スレッドから
観測可能になり、本節の前提が失われる。具体的には、両方の呼び出しが
`std::lock_guard<std::mutex> sessionLock(sessionMutex)` の出現位置より後、
関数末尾より前にあることを検査する。

## 5. RB-27: 非 `Active` 状態の署名が全 0（問題 B）

### 5.1 目的

`Empty` / `Initializing` / `Failed` のすべてで署名が全 0 であることを直接観測する。

### 5.2 手順

1. `Learner` を構築した直後（`Empty`）に `lifecycle` と `signature` を観測する。
2. `C09S7RollbackTestAccess::beginSessionSwitch(learner)` を呼び
   （`sessionMutex` はテストアクセス側で取る）、`Initializing` の署名を観測する。
3. `C09S7RollbackTestAccess::abortSessionInitialization(learner)` を呼び、
   `Failed` の署名を観測する。
4. 各段階で `signature` の 4 要素がすべて 0 であることを確認する。
5. `generation` が段階ごとに単調増加していることを確認する
   （`Empty` の初期値 n に対し、遷移ごとに +1）。

### 5.3 期待結果

| 段階 | `lifecycle` | `signature` | `generation` |
|---|---|---|---|
| 1 | `Empty` | 全 0 | 0 |
| 2 | `Initializing` | 全 0 | 1 |
| 3 | `Failed` | 全 0 | 2 |

### 5.4 FAIL 条件

- いずれかの段階で署名のいずれかの要素が非 0。
- `generation` が増加しない（遷移を記録していない）。
- `Empty` の段階で `lifecycle` が `Active`。

### 5.5 producer 側の追加確認（設計書 §7.4）

設計書 §7.4 は「`lifecycle == Active` かつ `sessionId != 0` のときだけ
`isValid = true` にする」と定めた。これを RB-27 に含めて確認する。

1. `Failed` 状態で `captureLearnedStateSnapshot()` を呼び、署名が全 0 であることを
   確認する。
2. その snapshot を `AudioEngine::lastKnownGoodNoiseShaper_` へ入れる経路
   （`notifyHealthyPublication()` 相当）を模擬し、`isValid` が `true` に
   ならないことを確認する。
3. `Active` かつ `sessionId != 0` のときだけ `isValid == true` になることを
   同じ手順で確認する。

**FAIL 条件**: `Failed` の snapshot が `isValid == true` になった。

## 6. RB-28: 取得途中の書き換え（問題 C）

### 6.1 目的

「取得が安定していても内容が混合し得る」ことを順序で再現し、混在署名を
`Active` にしないことを固定する。

### 6.2 固定するタイミング

1 回目の取得の 2 読みの間（stage 1 = 2 回目の読みの直前）。

```
onSignatureCaptureStage(0) → read #1 → onSignatureCaptureStage(1) → 待機
                                                        ↑ ここで ditherBitDepth を書き換える
待機解除 → read #1'（新値） → 不一致 → 再取得
          → read #2 / #2' 一致 → return { Captured, 2 回目の値 }
```

### 6.3 手順

1. `Learner` を構築する。`C09S7EngineTestAccess` で
   `currentSampleRate = 48000`、`ditherBitDepth = 24`、
   `currentAdaptiveCoeffBankIndex = 24` に設定する（整合する組合せ）。
2. `onSignatureCaptureStage` に「stage 1 で待機する」フックを設定する。
3. 取得スレッドを起動し、`C09S7RollbackTestAccess::captureSessionSignature(learner)`
   を呼ぶ（`resetLearningSession` は取得しない。設計書 §4.7.3）。
4. フックが stage 1 で待機していることを確認する。
5. メインスレッドで `ditherBitDepth` だけを 32 に書き換える。
   `C09S7EngineTestAccess::setDitherBitDepth` は atomic を直接設定するため、
   `selectAdaptiveCoeffBankForCurrentSettings()` による bank の再計算は起きない。
   bank は 24（bdIdx 1 = 24-bit）のままである。これは実装の
   「`ditherBitDepth` を書いた直後、bank を再計算する前」の窓と同じ状態である。
6. 待機を解除する。
7. 取得スレッドは 1 回目の不一致で再取得する。2 回目・3 回目の読みは
   (48000, 32, 24) で一致するため `Captured` を返す。**この署名は内部不整合**
   （bitDepth 32 は bdIdx 2 を要求するが bank 24 は bdIdx 1）である。
8. 取得スレッドの戻り値（`Captured` の署名）をメインスレッドで
   `resetLearningSession(learner, result, false)` へ渡す。
9. `resetLearningSession` の完了後、`lifecycle`、`Status`、呼び出し回数、
   署名を観測する。

### 6.4 期待結果

| 観測項目 | 期待値 |
|---|---|
| `captureSessionSignature()` の戻り | `status == Captured`（読みは一致） |
| `lifecycle` | `Failed`（整合性ゲートで不合格） |
| `progress.status` | `Status::Error` |
| `errorMessage` | `"Learning session rejected: inconsistent session signature"` |
| `configureCallCount` | 0 |
| `initialCoeffCallCount` | 0 |
| `signature` | 全 0 |

### 6.5 FAIL 条件

- `lifecycle == Active`（不整合な署名を公開した）。
- `configureCallCount > 0`（不整合なレートで初期化した）。
- `lifecycle == Active` かつ `signature.bitDepth == 32` かつ
  `signature.adaptiveCoeffBankIndex == 24`（不整合な署名を公開した）。
- `captureSessionSignature()` が `Unstable` を返した（このテストの前提が崩れている。
  テスト実装の誤りとして扱う）。

### 6.6 何を検出できるか

- 第 5 版の「`Captured` を無条件で `Active`」実装は FAIL する。
- 「取得ループに整合性検査を戻す」実装では、2 回目の読みが不整合なため
  `Unstable` になり、期待値（`Captured`）と一致しない。したがって
  取得（stability）と妥当性（consistency）の分離が実装されていることを
  このテストで固定できる。
- 「`Captured` を無条件で `Active`」実装は `lifecycle == Active` になり FAIL する。

## 7. RB-29: `Unstable` の扱いとフック順序（問題 A / C）

### 7.1 目的

`Unstable` の `signature` を読まないこと、および取得段階フックの順序を固定する。

### 7.2 手順（runtime）

1. `Learner` を構築する。`C09S7EngineTestAccess` で
   `currentSampleRate = 48000`、`ditherBitDepth = 24`、bank 24 に設定する
   （整合する組合せ）。
2. `onSignatureCaptureStage` に「呼ばれるたびに `ditherBitDepth` を
   24 と 32 の間で切り替える」フックを設定する。各読みの直前で値が変わるため、
   2 読みは必ず不一致になる。
3. `C09S7RollbackTestAccess::captureSessionSignature(learner)` を呼び、
   `Unstable` が返ることを確認する（取得ループの検証）。
4. その `Unstable` の結果を `resetLearningSession(learner, result, false)` へ渡す。
5. `lifecycle`、`Status`、`errorMessage`、呼び出し回数、署名を観測する。

### 7.3 期待結果（runtime）

| 観測項目 | 期待値 |
|---|---|
| 取得の戻り | `Unstable` |
| `onSignatureCaptureStage` の呼び出し回数 | 6（3 回 × 2 読み） |
| `lifecycle` | `Failed` |
| `progress.status` | `Status::Error` |
| `errorMessage` | `"Learning session rejected: unstable session signature"` |
| `configureCallCount` | 0 |
| `initialCoeffCallCount` | 0 |
| `signature` | 全 0 |

### 7.4 構造検査（同じ RB-29 に含める）

`C09S7StructuralTests` で次を検査する。

| 検査 | 期待 |
|---|---|
| `resetLearningSession` の本体で `status` の検査が `normalizeSessionSignature` より前に現れる | 前にある |
| `Unstable` の `signature` を `normalizeSessionSignature` へ渡す直接呼び出しが無い | 無い |
| `captureSessionSignature()` の成功判定に `sampleRateHz != 0` を使っていない | 使っていない |
| 成功判定が `SignatureCaptureStatus::Captured` である | そうなっている |
| `onSignatureCaptureStage` の呼び出しが取得ループ内で 2 回（各読みの前） | 2 回 |
| 取得ループが `isConsistentSessionKey()` を再取得条件にしていない | していない（§4.5.2） |
| `kSignatureCaptureAttempts` が 3 である | 3 |

### 7.5 FAIL 条件

- `Unstable` の署名を正規化した（構造検査で検出）。
- `sampleRateHz != 0` を成功条件にした（構造検査で検出）。
- `signature` が全 0 でない。
- フックの呼び出し回数が 6 でない。

## 8. RB-30: `Active` の署名は内部整合（問題 A / B）

### 8.1 目的

`Active` になった署名が必ず `isConsistentSessionKey()` を満たすことを固定する。

### 8.2 手順

1. `Learner` を構築する。`C09S7EngineTestAccess` で `currentSampleRate = 48000`、
   `ditherBitDepth = 24`、bank 24 に設定する（段 3 の fallback を発動させない）。
2. 次の 4 つの組合せを `captured(learner, sig)` で包み、
   `resetLearningSession` へ渡す。
   - 整合: 48000 / 24 / bank 24（srBank 1 / bdIdx 1 / mode 0）
   - rate 不整合: 44100 / 24 / bank 24（44100 は srBank 0、bank 24 は srBank 1）
   - bitDepth 不整合: 48000 / 32 / bank 24（32 は bdIdx 2、bank 24 は bdIdx 1）
   - bank 範囲外: 48000 / 24 / bank 180
3. 各ケースで `lifecycle` と `signature` を観測する。
4. `lifecycle == Active` のケースだけ `isConsistentSignature(learner)` が真で
   あることを確認する。`toKey()` は `SessionSignature` が private のため
   テストアクセス側で評価する。
5. 整合ケースで `configureCallCount == 1`、`initialCoeffCallCount` が 1 以上で
   あることも確認する（対照実験。失敗ケースとの差が「初期化を実行したか」で
   あることを示す）。

### 8.3 期待結果

| ケース | `lifecycle` | `isConsistentSessionKey` | `errorMessage` |
|---|---|---|---|
| 整合 | `Active` | 真 | 変化なし。`configureCallCount == 1` |
| rate 不整合 | `Failed` | ― | `"Learning session rejected: inconsistent session signature"` |
| bitDepth 不整合 | `Failed` | ― | 同上 |
| bank 範囲外 | `Failed` | ― | 同上 |

### 8.4 FAIL 条件

- 不整合なケースで `Active` になった。
- `Active` の署名が `isConsistentSessionKey()` を満たさない。
- 不整合なケースで `configureCallCount` または `initialCoeffCallCount` が 1 以上。
- 不整合なケースで `signature` が全 0 でない。

### 8.5 補足

bank 範囲外のケースは、第 5 版では「学習は開始できるが rollback は拒否」だった。
第 6 版は `Failed` にして学習自体を開始しない。この差は意図した変更であり、
§17.1 の A-4 / A-5 に対応する。既存 RB-14 の「範囲外 bank で学習レートを
実デバイスレートで埋める」ケースは、`normalizeSessionSignature()` を直接呼ぶ
純粋関数テストとして残す（`resetLearningSession` 経由の挙動は RB-30 が上書きする）。

## 9. RB-31: テスト用フックの製品非混入（問題 C）

### 9.1 目的

3 つのフックが製品ターゲットに存在しないことを構造テストで固定する。

### 9.2 手順

`src/` と `CMakeLists.txt` を読み、次の表を順に検査する。実行時のスレッドも
エンジンも起動しない。検査は `C09S7StructuralTests` の 1 ケースとして行う。

### 9.3 検査項目（10 項目）

| # | 検査 | 期待 |
|---|---|---|
| 1 | `CMakeLists.txt` で `CONVOPEQ_C09S7_ROLLBACK_TEST` を定義する target が `AudioEngineHarness` だけ | 1 target |
| 2 | `ConvoPeq` target に同マクロの定義が無い | 無い |
| 3 | `NoiseShaperLearner.h` のフック宣言が `#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)` の内側 | 内側 |
| 4 | `onSignatureCaptureStage` / `onSessionLifecycleChanged` / `onSessionCriticalSectionEntered` の宣言が 3 つとも同 `#if` の内側 | 内側 |
| 5 | `NoiseShaperLearner.h` に `std::function` メンバーが無い | 無い |
| 6 | `sessionMutexHookForTest_` が存在しない | 無い |
| 7 | `configureCallCount` / `initialCoeffCallCount` が `#if` の内側 | 内側 |
| 8 | 取得ループの `onSignatureCaptureStage` 呼び出しが `#if` の内側 | 内側 |
| 9 | `C09S7EngineTestAccess` が friend 宣言だけで、データメンバーを追加していない | 宣言のみ |
| 10 | `configureCallCount` / `initialCoeffCallCount` の加算が `#if` の内側 | 内側 |

### 9.4 期待結果

| 検査 | 期待 |
|---|---|
| マクロを定義する target | `AudioEngineHarness` の 1 つだけ |
| フック宣言の位置 | 3 つとも `#if defined(CONVOPEQ_C09S7_ROLLBACK_TEST)` の内側 |
| `std::function` メンバー | 0 件 |
| `sessionMutexHookForTest_` | 0 件 |
| `C09S7EngineTestAccess` | friend 宣言のみ（データメンバー 0） |
| カウンタの加算 | `#if` の内側 |

### 9.5 FAIL 条件

- いずれかのフックが `#if` の外にある。
- 製品 target がマクロを定義している。
- 製品ヘッダにテスト専用メンバーが残っている。
- カウンタの加算が `#if` の外にある。

### 9.6 RB-22 の補足（第 6 版での位置づけ）

RB-22 の期待値は変えない。第 6 版で変えるのは**位置づけの記述**だけである。

| 項目 | 第 5 版 | 第 6 版 |
|---|---|---|
| 判定 | 「内部整合でない署名が 1 件でも返ったら FAIL」 | 「`Captured` として返った署名が値域を満たさないものが 1 件でもあれば FAIL」 |
| PASS の意味 | 明示なし | **補助的な競合検出**。完全な一貫性を証明しない |
| 回数 | 10,000 回 | 10,000 回（変更なし） |
| 既定スイート | 入れない | 入れない（変更なし） |
| 主たる検証 | RB-22 | RB-28 / RB-29（順序固定） |

`Captured` の署名に対する値域検査は、`isConsistentSessionKey()` ではなく
**4 要素の値域**（`sampleRateHz > 0`、`bitDepth > 0`、`bank ∈ [0, 180)`）で行う。
内部整合まで要求すると、§4.5.3 の「最近傍 bank が変わらない範囲」の混合を
FAIL 扱いにしてしまい、実装が過剰に拒否する。RB-22 は「明白な破壊が無い」
ことの記録にとどめる。

## 10. RB-32: 初期化失敗時に学習処理へ進まない（構造・問題 A / B）

### 10.1 目的

初回経路と再初期化経路を**別々に**検査し、どちらも失敗時に学習処理へ
進まないことを固定する。片方の PASS をもう片方の保証にしない。

### 10.2 背景

第 6 版初稿は、初回経路で `resetLearningSession()` の直後に成功判定をせず、
再初期化経路では失敗時に旧 `activeSession` を保持していた。どちらも
`Failed` の Learner に対して `drainCaptureQueue()` / `buildTrainingSegments()`
を続け得る。§4.6.3 の「失敗時は学習を開始しない」が破れる。

### 10.3 検査 A: 初回経路（`:805` 付近）

`src/NoiseShaperLearner.cpp` の `workerThreadMain` を走査する。

| # | 検査 | 期待 |
|---|---|---|
| A-1 | 最初の `resetLearningSession(` の直後に `isCurrentSessionActive()` がある | ある |
| A-2 | 失敗分岐で `activeSession` に値を入れない（`activeSession =` が成功分岐にだけある） | 成功分岐のみ |
| A-3 | Multi-start の実行条件に `multiStartPending` と `activeSession` の両方が含まれる | 含む |
| A-4 | 失敗分岐から Multi-start ブロックへ fall-through しない（`else` または早期 `continue`） | fall-through しない |
| A-5 | 失敗分岐の範囲に `drainCaptureQueue` / `buildTrainingSegments` / `evaluatePopulation` が無い | 無い |
| A-6 | `multiStartPending` が初回成功後にだけ false になる | 成功後 |
| A-7 | `resetLearningSession(` の直前に `sessionMutex` の `lock_guard` が無い | 無い |

### 10.4 検査 B: 再初期化経路（`:967` 付近）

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

### 10.5 検査 C: 共通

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

### 10.5a 検査 D: `Unstable` + `activeSession` ありの分岐（第 4 次改訂・第 6 次改訂で拡張）

RB-37 はテスト側で分岐を再現する pure テストであり、実ワーカーの
`workerThreadMain()` を実行しない。したがって実コードの形はここで検査する。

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
設計書 §9.11 と本節の検査文字列を同時に確定する。識別子だけ変えて検査を
残すと空振りする。

### 10.6 期待結果と FAIL 条件

| 検査 | 期待 |
|---|---|
| A-1〜A-7 | すべて満たす |
| B-1〜B-20 | すべて満たす |
| C-1〜C-5 | すべて満たす |
| D-1〜D-9 | すべて満たす |

FAIL 条件:

- A のいずれかが欠ける（初回失敗時に Multi-start / 学習へ進む）。
- B のいずれかが欠ける（再初期化失敗時に旧セッションで学習する、または
  比較・resume の扱いが誤っている）。
- B-11〜B-16 が欠ける（比較の型が宣言と一致せず、コンパイルできないか、
  暗黙変換で別の値を比較している）。
- B-17 / B-18 / B-19 / B-20 が欠ける（正規化の二重適用、mutex の二重取得、
  `engineRateHz()` の配置・共有違反）。
- C のいずれかが欠ける（5 ms 空転が残る、または停止を確認しない）。
- D-1〜D-5 のいずれかが欠ける（`Unstable` + `activeSession` ありで待機や
  ゲート評価が混入し、学習が止まる）。
- D-6〜D-9 が欠ける（`activeSession` の無い経路が学習へ落ちる、
  `sameAsActive` の内側に閉じている、HardReset の wildcard 状態が周をまたが
  ない、`activeSession` を壊す）。

### 10.7 実行時テストとの分担

RB-32 は「コードの形」だけを固定する。再試行ゲートの判断は RB-33、バックオフの
数値は RB-34、停止は RB-35 が実行時に固定する。**初回経路の実行時テストは
行わない**。理由は、実ワーカーを起動して初回初期化だけを失敗させる
deterministic なシームが無く、製品コードへ待機点を追加すると RB-31 の
「製品ビルドにテスト用の待機点を置かない」と衝突するためである。
この限界を PASS の根拠に含めない。

## 11. RB-33: 再試行ゲートの判定（pure）

### 11.1 目的

`evaluateSessionInitRetry()` の判定を固定する。Learner もスレッドも起動しない。
**連続する状態遷移**は RB-37 が担当する。RB-33 は 1 回の呼び出しの判定だけを
固定し、複数周にまたがる振る舞いの保証とは扱わない。

### 11.2 手順

`src/audioengine/SessionInitRetryPolicy.h` を include し、表の状態と入力を
直接構築して戻り値を比較する。時刻は `std::uint64_t` の ms で渡す。

**戻り値（第 8 次改訂）**: `evaluateSessionInitRetry()` は
`SessionInitRetryEvaluation` を返す。表の「期待」は `result.decision` の値である。
`result.normalizedCandidate` は `.decision` の比較とは別に、次の 2 点を固定する。

| # | 入力 | 期待 |
|---|---|---|
| 21 | 未武装・候補 `0 Hz / 24 / bank 0`・`engineRateHz = 44100` | `normalizedCandidate.sampleRateHz == 44100`（早期 return でも正規化済みの値を返す） |
| 22 | #11 と同じ入力 | `normalizedCandidate` = 44100/24/bank 0（`failedKey` と同じ値） |

#21 が `0` なら、ワーカーは `sameAsActive` の比較に使える candidate を
受け取れない（v6r7 の二重正規化が再発する）。

### 11.3 判定表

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

**#12 を `Wait` に直した理由（第 5 次改訂）**: 候補の bank が 0（有効）なので
正規化の段 2 が成立し、正規化後の `sampleRateHz` は bank 0 の代表値 **44100**
になる。`engineRateHz = 48000` は段 3 まで使われない。第 4 次改訂の期待
`Attempt` は §6.2.3 の優先順位と矛盾していた。

**#12a の役割**: 段 3（実デバイスレート）の回復は、段 2 が不成立のときだけ
比較値を変える。その条件を bank 180（範囲外）+ `NoValidSampleRate` で固定する。
この入力では正規化後の rate が 0 → 48000 に変わるため、**条件 3 と条件 4 の
両方が成立する**。結論は `Attempt` で同じだが、どちらの条件で成立したかを
混同しない。

**#8 との重複ではない**。#8 は「署名が同一で、条件 4 の engine rate 変化だけが
成立する」ケースである（`failedKey` の rate が既に非 0 なので、正規化しても
段 1 のまま変わらない）。#12a は「段 2 が不成立で候補の正規化結果が
0 → 48000 に変わる」ケースであり、正規化の優先順位（段 2 が段 3 より先）を
検証する。#8 だけでは優先順位を検証できない。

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

### 11.4 条件変化の判定時点（第 2 次改訂で追加）

RB-33 の #4〜#6（署名の変化）と #8（engine rate の回復）が `Attempt` になるのは、
**その入力で `evaluateSessionInitRetry()` を呼んだ時点**である。待機中に条件が
変化して自動的に `Attempt` になることを意味しない。

| 誤解 | 正しい理解 |
|---|---|
| 条件が変わると待機が打ち切られる | 待機は期限まで続く。次にゲートを評価したとき `Attempt` になる |
| ゲートは条件を常時監視する | ゲートは呼ばれた瞬間の入力だけを見る（純粋関数） |
| 25 ms は条件の監視周期 | 25 ms は停止要求を検出するためのスライス幅（実装値。実時間の上限ではない） |

この区別を固定するテストは RB-38 である。

### 11.5 FAIL 条件

- いずれかの期待と異なる。
- #10 が `Attempt`（DSP 差し替えのたびに再初期化する）。
- #11 が `Attempt`（正規化前の値で比較している）。
- #12 が `Attempt`（段 2 を飛ばして engine rate を使っている）。
- #12a が `Wait`（段 3 の回復を検出できていない）。
- #15 が true（`bitDepth` の比較漏れ）。
- #18 が false（`sessionId` を比較に混入させている）。
- 条件変化の判定時点について、待機中の即時再試行を前提にした期待値になっている。
- #21 / #22 で `normalizedCandidate` が 0 Hz のまま（未武装経路で正規化されていない、
  または正規化前の値を返している）。

## 12. RB-34: バックオフの間隔とリセット（pure）

### 12.1 目的

同一条件の連続失敗で再試行間隔が設計どおりに増え、上限で止まり、
成功または条件変化で初期値に戻ることを固定する。

### 12.2 手順

`src/audioengine/SessionInitRetryPolicy.h` を include する。
`recordSessionInitFailure()` と `evaluateSessionInitRetry()` を交互に呼び、
`backoffMs` と `nextAttemptMs` を観測する。#13〜#16 は `nextAttemptResume()` を
直接呼び、状態を変更しないことも確認する。

`recordSessionInitFailure()` の第 3 引数には、直前の
`evaluateSessionInitRetry()` が返した `normalizedCandidate` を渡す（第 8 次改訂）。
`failedKey` が評価値と一致することを #17 で確認する。

### 12.3 期待値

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

### 12.4 失敗理由と resume の責務（第 4 次改訂で追加・第 5 次改訂で拡張）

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

RB-34 は 2 つの表で構成する。バックオフ表が #1〜#9、責務表が #10〜#17 で、
合計 17 ケースである。表のヘッダ行と区切り行はケースに数えない。

`reason` と `resume` を設定するのは Learner 側の `makeInitialRetryState()` と
`advanceRetryAfterFailure()` である。純粋関数 `recordSessionInitFailure()` は
`reason` も `resume` も変更しない。`nextAttemptResume()` は状態を変更せず、
`(hasActiveSession, armed, state.resume, initialResume)` だけで値を決める。

### 12.5 FAIL 条件

- いずれかの値が異なる。
- `backoffMs` が 5,000 を超える。
- 成功後に `armed` が true のまま、または `backoffMs` が 0 でない。
- `recordSessionInitFailure()` が `reason` または `resume` を書き換える。
- #17 で `state.failedKey` が評価結果と異なる（再正規化している、または
  実測値をそのまま入れている）。
- `clearSessionInitRetry()` が `resume` を false に戻す。
- `nextAttemptResume()` が #13〜#16 と異なる値を返す。

### 12.6 保証範囲

RB-34 は「純粋関数が `reason` と `resume` を変更しないこと」「resume の選択規則
（`nextAttemptResume()`）が値で正しいこと」「バックオフの数値」を固定する。
`advanceRetryAfterFailure()` が `reason` と `resume` を設定する順序は RB-32 C-4
が構造で検査する。

## 13. RB-35: バックオフ待機中の停止（runtime）

### 13.1 目的

待機の**途中**に停止要求が出た場合に、`waitForRetryOrStop()` が速やかに
`false` を返すことを固定する。呼び出し前から停止済みのケースだけでは、
待機中の応答性を検証できない。

### 13.2 手順

Learner もエンジンも起動しない。待機スレッドと停止要求スレッドの 2 本だけを
使い、経過時間を `std::chrono::steady_clock` で測る。`sleep` で停止を模擬しない
（実際に `std::stop_source::request_stop()` を別スレッドから呼ぶ）。

| # | 前提 | 操作 | 期待 |
|---|---|---|---|
| 1 | 停止なし、deadline = now + 5,000 ms | 待機スレッドを起動し、50 ms 後に別スレッドから `request_stop()` | `false` を返す。停止要求から **200 ms 以内** |
| 2 | 停止なし、deadline = now + 5,000 ms | 待機スレッドを起動し、500 ms 後に `request_stop()` | `false` を返す。停止要求から **200 ms 以内** |
| 3 | 停止なし、deadline = now + 30 ms | 待機のみ | 20〜200 ms 後に `true` |
| 4 | 停止なし、deadline = now（期限切れ） | 待機のみ | 直ちに `true` |
| 5 | 呼び出し前から停止済み、deadline = now + 5,000 ms | 待機のみ | 直ちに `false`（100 ms 以内） |

### 13.3 測定値と設計値の扱い

3 つの数値を区別する（第 5 次改訂で統一）。

| 値 | 意味 | 扱い |
|---|---|---|
| 25 ms | `kSessionInitRetryPollIntervalMs`。実装が待機を刻むスライス幅 | 実装の設計値。**実時間の上限としては要求しない** |
| 200 ms | 停止要求から `false` が返るまでの実測値に課す合格上限 | **FAIL 判定はこの値だけ** |
| 25 ms の実時間保証 | 「停止要求から 25 ms 以内に戻る」こと | **証明しない**。OS のスケジューリング（タイマ分解能、起床遅延、負荷）で遅れ得る |

- 実測値をログに残す。25 ms を大きく超える場合は、実装のスライス幅か待機方法
  （`sleep_for` を 1 回だけ呼んでいないか）を疑う。ただしテストの FAIL には
  しない。
- `#1` と `#2` は「待機開始からの経過」ではなく「`request_stop()` を呼んだ
  瞬間からの経過」で測る。待機開始からの時間で判定すると、50 ms 待つケースと
  500 ms 待つケースで基準がずれる。
- 設計が主張するのは「待機を 1 回の長い `sleep_for` で行わず、25 ms 以下の
  スライスで停止を確認する」ことだけである。25 ms という数値を実時間の上限と
  して要求しない。

### 13.4 検出する欠陥

| 欠陥 | 症状 |
|---|---|
| 待機を 1 回の `sleep_for(deadline - now)` で行う | 停止要求後も期限まで戻らず、200 ms を大きく超える |
| スライス幅が 25 ms より大きい（例 250 ms） | 検出遅延がスライス幅に比例して増え、200 ms を超え得る |
| `stopToken` を見ずに `stopRequested` だけを見る | `request_stop()` だけでは止まらず、200 ms を超える |

### 13.5 FAIL 条件

- #1 / #2 が `true` を返す、または停止要求から 200 ms を超える。
- #3 が 20 ms 未満、または 200 ms を超える。
- #4 が `false` を返す。
- #5 が 100 ms を超える、または `true` を返す。

### 13.6 実行形態と保証範囲

Learner もエンジンも起動しない。待機のみのテストである。ワーカースレッド全体の
停止時間（学習本体の処理時間を含む）は保証しない。ここで測るのは
`waitForRetryOrStop()` 単体の応答である。

**25 ms の実時間は保証しない**。合格判定は 200 ms を上限とし、25 ms は
実装が待機を刻むスライス幅としてだけ設計に現れる。RB-35 の PASS を
「停止要求から 25 ms 以内に戻る」ことの証明にしない。

## 14. RB-36: Multi-start の実行可否と pending 遷移（pure）

### 14.1 目的

`convo::decideMultiStartRun()` の値を固定する。Learner もスレッドも起動しない。
構造検査（RB-32 A）が「ワーカーのコードの形」を見るのに対し、この RB は
「判断の値」を見る。**役割を混同しない。**

### 14.2 手順

`src/audioengine/MultiStartGate.h` を include し、4 つの入力の組み合わせで
`shouldRun` と `nextPending` を比較する。次に、戻り値を次の呼び出しへ
引き継ぐシーケンスを実行する。

### 14.3 判定表

| # | `multiStartPending` | `hasActiveSession` | `shouldRun` | `nextPending` |
|---|---|---|---|---|
| 1 | true | false | false | true |
| 2 | true | true | true | false |
| 3 | false | true | false | false |
| 4 | false | false | false | false |

### 14.4 シーケンス

| 段階 | 出来事 | 入力 | `shouldRun` | 次へ渡す `nextPending` |
|---|---|---|---|---|
| 1 | 初期状態 | (true, false) | false | true |
| 2 | 初回初期化失敗 | (true, false) | false | true |
| 3 | 初回初期化成功 | (true, true) | true | false |
| 4 | Multi-start 実行後の周 | (false, true) | false | false |
| 5 | 以後の周 | (false, true) | false | false |

### 14.5 保証範囲

| この RB が保証すること | 保証しないこと |
|---|---|
| 4 入力の値が表どおり | `runMultiStart()` の内部が成功したこと |
| 初回失敗で pending が維持されること | Multi-start の評価結果・`setState()` 復元の正しさ |
| 初回成功後に 1 回だけ実行対象になること | 実行中の停止要求への応答 |
| 2 回目以降に実行対象にならないこと | ワーカーの変数が実際に同じ順で更新されること（RB-32 A-6 が構造で担保） |

**「実行対象」と「実行成功」の区別**: `shouldRun == true` は
「`runMultiStart()` を呼んでよい」ことだけを意味する。`nextPending == false` は
「試行した」ことを表し、「Multi-start が完了した」ことを表さない。
純粋関数テストの PASS を Multi-start 内部の成功の証明にしない。

### 14.6 FAIL 条件

- 判定表のいずれかが異なる。
- 段階 2 で `nextPending == false`（初回失敗を「実行済み」と誤記録する）。
- 段階 4 または 5 で `shouldRun == true`（毎周実行する）。
- `decideMultiStartRun()` が副作用を持つ（同じ入力で異なる結果を返す）。

## 15. RB-37: `Unstable` / `Captured` の連続シーケンス（pure）

### 15.1 目的

複数周にまたがる状態遷移を、`SessionInitRetryState` を引き継いで検証する。
RB-33 が 1 回の判定、RB-37 が連続した判定である。

### 15.2 手順

`SessionInitRetryState` をローカルに置き、各段階で
`evaluateSessionInitRetry()` と `recordSessionInitFailure()` を直接呼ぶ。
「取得結果」と「`activeSession` の有無」はテスト側の変数として管理し、
ワーカーの分岐（§4.7.3 の規則表）をテスト内で再現する。Learner は起動しない。

**これはテストモデルである。** 実ワーカーの `workerThreadMain()` を実行しない
ため、PASS は「モデルが表どおり」であることだけを示す。実コードの分岐
（`Unstable` + `activeSession` ありでゲート評価も待機もしないこと）は
RB-32 D-1〜D-5 が構造で検査する。

### 15.3 A: `activeSession` が有効な場合

| 段階 | 取得 | `activeSession` | ゲート評価 | `waitForRetryOrStop` | `retryState` |
|---|---|---|---|---|---|
| 1 | `Captured`（A） | 確立 | しない（同一） | 呼ばない | 未武装のまま |
| 2 | `Unstable` | 維持 | **しない** | **呼ばない** | 未武装のまま |
| 3 | `Captured`（A） | 維持 | しない（同一） | 呼ばない | 未武装のまま |
| 4 | `Unstable` | 維持 | **しない** | **呼ばない** | 未武装のまま |
| 5 | `Captured`（A） | 維持 | しない（同一） | 呼ばない | 未武装のまま |

期待結果:

- `Unstable` の間はセッション変更判定も再初期化ゲート評価もしない。
- `waitForRetryOrStop()` を呼ばない。
- `activeSession` を維持し、学習を継続する。
- 振動だけでは `retryState` が変化しない（バックオフのリセットも発生しない）。

**この経路に待機処理が混入していないこと**を、段階 2 / 4 で
`waitForRetryOrStop` の呼び出し回数 0 として固定する。

### 15.4 B: 初期化失敗後で `activeSession` が無い場合

初期失敗理由は `InconsistentSignature`（取得は `Captured` だった）とする。
時刻は同一の単調時計（ms）。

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

### 15.5 失敗理由による違い

| 初期失敗理由 | `Captured` に戻ったとき | 250 ms に戻るか |
|---|---|---|
| `UnstableCapture` | 条件 2 成立 | 戻る（次回の失敗時に 250 から再開） |
| `InconsistentSignature` | 条件 2 不成立、署名同一 | 戻らない（満了まで `Wait`） |
| `NoValidSampleRate` | 条件 2 不成立、engine rate 同一 | 戻らない（満了まで `Wait`） |

**`UnstableCapture` からの回復と、`InconsistentSignature` 等からの回復を
混同しない。** 条件 2 は失敗理由が `UnstableCapture` のときだけ成立する。

### 15.6 変種

| 変種 | 段階 3 の時刻 | 期待 | 何を固定するか |
|---|---|---|---|
| B-1（既定） | 110（250 より前） | `Wait` | 取得回復だけではバックオフをリセットしない |
| B-2 | 300（満了後） | `Attempt` | 満了すれば同一条件でも試す（条件 5） |

### 15.7 FAIL 条件

- A で `Unstable` の間にゲート評価または `waitForRetryOrStop()` が呼ばれる。
- A の振動で `retryState.armed` が変化する。
- B の段階 3 または 7 で `Attempt` になる。
- B の段階 4 または 8 で `Wait` になる。
- B で `InconsistentSignature` の失敗が `UnstableCapture` の回復として扱われる。

### 15.8 保証範囲

**RB-37 はテストモデルの連続動作を検証する pure テストである。** テスト側で
ワーカーの分岐（設計書 §4.7.3 の規則表）を再現するが、
`workerThreadMain()` を実行するものではない。したがって RB-37 の PASS を
実ワーカーの `Unstable` 分岐の保証にしない。実コードの分岐は RB-32 D が
構造で固定する。

| 保証すること | 保証しないこと |
|---|---|
| **テストモデル**の連続動作が表どおり | 実ワーカーの `workerThreadMain()` の動作 |
| `SessionInitRetryState` を引き継ぐ連続判定が表どおり | 実ワーカーのスレッド順序 |
| 取得回復だけではバックオフがリセットされないこと | 実時間の 25 ms 精度（RB-35 が 200 ms 上限で実測する） |
| 満了で `Attempt` になること | `waitForRetryOrStop()` の実待機（RB-35 が担当） |
| 失敗理由ごとに条件 2 の成立が異なること | `runMultiStart()` の内部動作 |
| テスト内で再現した分岐の判断 | 実コードの分岐の存在（RB-32 D が構造で担保） |

## 16. RB-38: 待機中に条件変化を監視しないこと（pure + 構造）

### 16.1 目的

待機関数がセッション条件を監視しないことを固定する。設計は「待機中に条件変化を
監視しない（指示による）」であり、その帰結として待機の上限が 5,000 ms になる。
**「5,000 ms の遅延を許容する」ことの明示承認は未確認**（設計書 §12.2-7）。
ここで固定するのは実装の形だけであり、遅延の許容可否は判断しない。

### 16.2 手順

pure 検査（1・2・5）と構造検査（3・4・4a）を 1 つの RB に含める。
スレッドも Learner も起動しない。

### 16.3 検査項目

| # | 種別 | 検査 | 期待 |
|---|---|---|---|
| 1 | pure | `evaluateSessionInitRetry()` の引数が 2 つ（状態と入力）だけ | 2 引数 |
| 2 | pure | 入力に `nowMs` があり、時刻を引数で受け取る | 受け取る |
| 3 | 構造 | `waitForRetryOrStop()` の宣言に条件（署名・取得状態・engine rate）を渡す引数が無い | 無い |
| 4 | 構造 | `waitForRetryOrStop()` の本体に `captureSessionSignature()` が無い | 無い |
| 4a | 構造 | 「`activeSession` なし + `Unstable`」の経路が `waitForRetryOrStop()` の戻り値だけを見て再取得する（条件判定をしない） | 条件判定をしない |
| 5 | pure | 待機中に条件が変わっても、次の評価まで `Attempt` にならない | 次の評価まで `Wait` のまま |

**検査 4a の位置づけ**: 取得が `Unstable` の間は、初期化を試みずに再取得を
待つ。この待機はバックオフ待機ではなく取得の回復待ちであり、
`kSessionInitRetryPollIntervalMs` を再取得の間隔として使う。条件（署名・
engine rate）を読まない点は同じだが、§4.7.4 のゲート評価とは別の経路である。

### 16.4 FAIL 条件

- 待機関数が条件を受け取る、または待機中に条件を読む構造になっている。
- 検査 5 で、入力を作り直さずに `Attempt` に変わる（状態が内部で更新される）。

## 17. RB-39: 失敗系列で resume が維持されること（pure）

### 17.1 目的

resume を「初回起動の値」と「失敗系列の直前値」に分け、A の成功後に B へ
変更して失敗した場合でも、再試行が同じ意味を保つことを固定する。
現行 `resetLearningSession()` は `resume` で進捗カウンタの初期化と Engine 側
State の復元を切り替える。ここが誤ると、B まで積んだ学習が「新規開始」として
捨てられるか、新規開始が「再開」に化ける。

### 17.2 手順

`convo::nextAttemptResume()` と `SessionInitRetryState.resume` の遷移を
直接検証する。Learner は起動しない。

選択規則（設計書 §4.7.3.1）:

```cpp
const bool retryResume = convo::nextAttemptResume(
    activeSession.has_value(), retryState, initialResume);
```

### 17.3 必須シーケンス（A → B 変更 → B 失敗 → 再試行）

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

### 17.4 経路別の値

| # | 経路 | `initialResume` | `activeSession` | `armed` | `state.resume` | `nextAttemptResume()` |
|---|---|---|---|---|---|---|
| 1 | 初回試行（新規） | false | なし | false | ― | **false** |
| 2 | 初回試行（再開） | true | なし | false | ― | **true** |
| 3 | 初回失敗後の再試行（新規系列） | false | なし | true | false | **false** |
| 4 | 初回失敗後の再試行（再開系列） | true | なし | true | true | **true** |
| 5 | セッション変更（A が Active） | 任意 | あり | false | ― | **true** |
| 6 | セッション変更の失敗後 | 任意 | なし | true | true | **true** |
| 7 | 成功後の次系列（`armed=false`、`resume` 保持） | 任意 | あり | false | true | **true** |

### 17.5 FAIL 条件

- 段 1 / 段 2 で `resume` が true（新規開始が再開に化ける）。
- 段 3 / 段 5 で `resume` が false（セッション変更・失敗系列の継続が失われる）。
- 段 4 / 段 5 / 段 6 で `retryState.resume` が false に戻る。
- `clearSessionInitRetry()` が `resume` を false に戻す（保持の契約違反）。
- 経路別の値が表と異なる。

### 17.6 保証範囲

RB-39 は「渡す値の選択」だけを固定する。`resetLearningSession()` の進捗
リセットと Engine 復元の正しさ（C09S-1〜C09S-6 の範囲）は保証しない。
`SessionInitRetryState.resume` を実際に更新するのは Learner 側の
`advanceRetryAfterFailure()` であり、その順序は RB-32 C-4 が構造で検査する。
RB-39 が固定する不変条件は設計書 §4.7.6 の I-16 である。

## 18. RB-40: HardReset の `sessionId = 0` 互換（pure + 構造）

### 18.1 目的

DSP が HardReset で差し替わると `sessionId` だけが変わる。現行
`workerThreadMain`（`NoiseShaperLearner.cpp:977-981`）はこの場合に
`activeSession.sessionId = 0` として蓄積を捨てずに学習を続ける。
第 6 版の新しい制御フローでも同じ挙動を維持し、`drainCaptureQueue()` の
識別条件（`NoiseShaperLearner.cpp:1299-1301`）と矛盾しないことを固定する。

### 18.2 前提（現行ソースの実測）

**第 8 次改訂での追加**: この RB は `makeDrainSession()` の**1 回分の開始規則**だけを
固定する。複数周にわたる wildcard の維持・解除・世代は RB-42 が固定する。
`candidate` は `evaluateSessionInitRetry()` が返した `normalizedCandidate` である
（実測の `toKey(captured.signature)` を直接渡さない。fallback 後の開始は
§21 の RB-43 が固定する）。

| 箇所 | 内容 |
|---|---|
| `NoiseShaperLearner.cpp:967-976` | `sampleRateHz` または `adaptiveCoeffBankIndex` が変わったら `resetLearningSession(activeSession, true)` して `continue` |
| `NoiseShaperLearner.cpp:977-981` | **`sessionId` だけ**が変わったら `activeSession.sessionId = 0`（蓄積は維持） |
| `NoiseShaperLearner.cpp:1299-1301` | `drainCaptureQueue()`: `session.sessionId == 0 \|\| block.sessionId == 0 \|\| block.sessionId == session.sessionId` |

`sessionId = 0` は「任意の sessionId を受け入れる」ワイルドカードである。

### 18.3 手順（pure）

`convo::makeDrainSession(activeKey, capturedIsStable, normalizedCandidate)`（純粋関数・
`SessionInitRetryPolicy.h` に置く）を直接呼ぶ。Learner もスレッドも起動しない。
`activeKey` は `toKey(*activeSession)`、`capturedIsStable` は
`captured.status == Captured`、`normalizedCandidate` は
`evaluateSessionInitRetry()` の戻り値である。テストで直接作る場合は
`normalizeForComparison(toKey(sig), engineRateHz)` を 1 回だけ通した値を渡す。

```cpp
// activeKey は activeSession のキー、normalizedCandidate は評価済みのキー。
// この関数は正規化しない。activeSession の sessionId は書き換えない。
[[nodiscard]] convo::RollbackSessionKey makeDrainSession(
    const convo::RollbackSessionKey& activeKey,
    bool capturedIsStable,
    const convo::RollbackSessionKey& normalizedCandidate) noexcept;
```

**契約**:

- 戻り値は常に `activeKey` のコピーである。入力は変更しない。
- `capturedIsStable == true` かつ `normalizedCandidate.sessionId != 0` かつ
  `normalizedCandidate.sessionId != activeKey.sessionId` かつ
  `sameSessionForCompare(activeKey, normalizedCandidate) == true` のときだけ、
  戻り値の `sessionId` を 0 にする。
- それ以外（rate / bitDepth / bank の変更を含む）は `activeKey` をそのまま返す。
  `sessionId` を 0 にしない。
- `capturedIsStable == false` のとき `normalizedCandidate` は参照せず、
  `activeKey` をそのまま返す。RB-40 #6 はこの規則を、合成したキーを直接渡して
  固定する。ワーカーは `advanceDrainSession()` を毎周呼ぶが、開始判定は
  `Captured` のときだけ意味を持つ。
- **`normalizedCandidate` は `evaluateSessionInitRetry()` が返した値でなければ
  ならない。** この関数は `normalizeForComparison()` を呼ばない（再正規化の
  禁止。RB-32 B-17）。`sameSessionForCompare()` は `sessionId` を除く 3 要素だけを
  比較する。`Unstable` の取得結果は渡さない（I-2）。
- 呼び出し側は、戻り値の `sessionId` だけを `*activeSession` のコピーへ適用する。
  3 要素が変わった場合は `sameAsActive` が偽になり初期化経路へ進むため、
  この関数の戻り値で drain しない（RB-32 D-9）。

### 18.4 判定表

| # | 入力 | 期待 |
|---|---|---|
| 1 | 同一セッション（`sessionId` も同じ） | `drain.sessionId == activeKey.sessionId`（従来どおり） |
| 2 | `sessionId` だけ違う（HardReset 直後、正規化済み候補） | `drain.sessionId == 0` |
| 3 | HardReset 前の旧DSPのブロックが遅延到着（#2 と同じ drain） | `acceptedBlocks` に計上される |
| 4 | rate も変わった（`activeKey` = 44100/24/bank 0、候補 = 48000/24/bank 0、`capturedIsStable = true`） | 戻り値は `activeKey` のまま（`sessionId` を 0 にしない）。呼び出し側は drain せず初期化経路へ進む（RB-32 D-9 の構造検査） |
| 5 | `activeKey.sessionId == 0`（active 側が 0） | `drain.sessionId == 0`（既存仕様どおり受理） |
| 6 | `capturedIsStable == false`（`Unstable`） | `drain.sessionId == activeKey.sessionId`（新しい sessionId を観測していないので 0 にしない） |
| 7 | `candidate.sessionId == 0`、`activeKey.sessionId != 0` | `drain.sessionId == activeKey.sessionId`（候補の 0 を新しい ID と誤認しない。`drainCaptureQueue()` は block 側の 0 を受理する） |


### 18.5 検証（runtime 補助）

`AudioEngineHarness` の opt-in で、`drainCaptureQueue()` に直接
「旧 ID のブロック」と「新 ID のブロック」を積み、`DrainStats` を観測する。
`session.sessionId == 0` なら両方が `acceptedBlocks`、非 0 なら片方が
`droppedBySession` になることを確認する。この runtime テストは
記録用であり、合否は §18.4 の pure テストで判定する。

### 18.6 FAIL 条件

- #2 で `drain.sessionId != 0`（HardReset 後に学習が止まる）。
- #4 で `drain.sessionId == 0`（セッション識別の破壊。旧セッションのブロックを
  新セッションへ混入させる）。
- `activeSession`（入力）の `sessionId` が呼び出し後に書き換わっている
  （次周の HardReset 検出が壊れる）。
- #6 で `drain.sessionId == 0`（取得不能な `Unstable` で識別を失う）。
- #7 で `drain.sessionId == 0`（候補の 0 を新しい ID と誤認する）。

### 18.7 保証範囲

- 保証する: `makeDrainSession()` の**1 回分の開始規則**と、
  `activeSession` を書き換えないこと。
- 保証しない: 実ワーカーの `workerThreadMain()` の配線（RB-32 D-9 と RB-42 S-1〜S-8 が
  構造で検査）、複数周にわたる wildcard の維持（RB-42）、実際のオーディオ
  ブロックの到着順序。RB-40 と RB-42 で同じ保証を重複して主張しない。

## 19. RB-41: レート変換の境界（pure）

### 19.1 目的

`checkedRateHz()` が NaN / ±無限 / 0 以下 / `int` 範囲外を未定義動作なしに
「取得失敗」へ落とすことを固定する。

### 19.2 手順

`convo::c09s7test::checkedRateHzForTest(double)`（テスト TU のみの薄い
ラッパー）を直接呼ぶ。製品では `NoiseShaperLearner.cpp` の無名 namespace に
ある `checkedRateHz()` を呼ぶ。実装が 1 か所であることは RB-32 B-20 が
構造で検査する。

### 19.3 判定表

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

### 19.4 FAIL 条件

- #4〜#7 で `0` を返す（不正値を正常なレートとして扱う）。
- #9 / #10 で負値や不定値を返す（`int` 変換の未定義動作）。
- #8 で `kRateCaptureFailed` を返す（許容範囲の取りこぼし）。
- `kRateCaptureFailed` を `normalizeForComparison()` の rate として比較に使う
  （RB-33 #12a と設計書 §6.2.4 の違反）。

### 19.5 保証範囲

- 保証する: 変換関数の値域と番兵。
- 保証しない: `engine.getSampleRate()` 自体の値の妥当性（`prepareToPlay()` の
  検証に依存する。設計書 §6.2.3）。

## 20. RB-42: HardReset 後の drain wildcard 維持（状態機械・pure + 構造）

### 20.1 目的

HardReset を検出した後に `Unstable` が 1 回または複数回発生しても、新 DSP の
ブロックを破棄しないこと。drain 用 wildcard を周をまたいで維持し、論理セッション
（3 要素）の変更・初期化失敗で解除することを値で固定する。

### 20.2 責務の分担（重複しない）

| テスト | 固定するもの |
|---|---|
| RB-40 | `makeDrainSession()` の**1 回分の開始規則** |
| RB-42 | `advanceDrainSession()` の**複数周の状態遷移**（維持・解除・世代） |
| RB-32 D-9 | `workerThreadMain` の**配線**（状態をループ外で保持し、ローカル drain にだけ適用する） |
| RB-37 | 再試行ゲートの**連続判定**（drain は扱わない） |

RB-42 は RB-40 の開始規則を再主張しない。開始判定は `makeDrainSession()` の
戻り値をそのまま使う（設計書 §4.7.3.2）。

### 20.3 手順（pure）

`src/audioengine/SessionInitRetryPolicy.h` を include し、
`convo::DrainSessionState` と `convo::advanceDrainSession()` を直接呼ぶ。
Learner もスレッドも起動しない。`activeKey` は 44100/24/bank 0/sessionId 42、
新しい DSP の候補は同じ 3 要素で sessionId 99 とする。`normalizedCandidate` は
`evaluateSessionInitRetry()` が返した値（または同じ値）を渡す。

```cpp
struct DrainSessionState
{
    bool wildcard = false;
    std::uint64_t lastObservedSessionId = 0;
    std::uint32_t hardResetGeneration = 0;
};

struct DrainSessionDecision
{
    std::uint64_t drainSessionId = 0;
    DrainSessionState nextState {};
};

[[nodiscard]] DrainSessionDecision advanceDrainSession(
    const DrainSessionState& state,
    const RollbackSessionKey& activeKey,
    bool capturedIsStable,
    const RollbackSessionKey& normalizedCandidate) noexcept;
```

### 20.4 判定表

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

### 20.5 構造検査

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

### 20.6 FAIL 条件

- #1 / #8 / #9 で `drainSessionId != 0`（HardReset 後に新 DSP のブロックを落とす）。
- #2 / #3 / #10 で `drainSessionId != 0`、または next が初期状態から変わる
  （`Unstable` で wildcard を失う、または `Unstable` の候補を参照する）。
- #4 で next が `{true, 99, 1}` と異なる（同じ新 DSP を次の HardReset と誤認する）。
- #5 で `generation` が増えない、または `lastObserved` が 123 にならない。
- #6a〜#6c で `drainSessionId == 0`、または next が `{}` でない。
- #8 で next が変わる（ID 未観測で wildcard を解除する）。
- #9 で next が `{}` でない、または `drainSessionId != 0`。
- S-1〜S-8 のいずれかが欠ける。

### 20.7 保証範囲

- 保証する: `advanceDrainSession()` の状態遷移の値と、ワーカーが状態を
  ループ外で保持・適用する形。
- 保証しない: 実ワーカーの `workerThreadMain()` の実行、実際のオーディオブロックの
  到着順序、`drainCaptureQueue()` の `DrainStats` の値。「旧 DSP の遅延ブロックが
  必ず受理される」ことは、状態機械が drain ID 0 を返すことと RB-40 #3 の
  runtime 補助で示すが、到着順序の保証ではない。

## 21. RB-43: 正規化済み candidate の共有（pure）

### 21.1 目的

是正 A の契約を値で固定する。1 周の candidate の正規化は
`evaluateSessionInitRetry()` の 1 回だけで、戻り値 `normalizedCandidate` を
比較（`sameSessionForCompare`）と HardReset 判定（`makeDrainSession`）が
共有することを、**2 つの入口の結果が一致する**ことで示す。

### 21.2 責務（RB-33 / RB-40 / RB-42 との分担）

| テスト | 固定するもの |
|---|---|
| RB-33 | 判定（`decision`）と `normalizedCandidate` の値（#21 / #22） |
| RB-40 | `makeDrainSession()` の 1 回分の開始規則 |
| RB-42 | 複数周の wildcard 状態遷移 |
| **RB-43** | **同じ 1 周の入力から、比較結果と HardReset 判定が同じ正規化値を経由すること** |

### 21.3 手順（pure）

`src/audioengine/SessionInitRetryPolicy.h` だけを使う。Learner もスレッドも
起動しない。`engineRateHz = 44100`、`activeKey` = 44100/24/bank 0/sessionId 42。

### 21.4 判定表

| # | 実測 `captured.signature` | 手順 | 期待 |
|---|---|---|---|
| 1 | 44100/24/bank 0/sessionId 42 | `normalizeForComparison()` → `sameSessionForCompare(activeKey, normalized)` = true、`makeDrainSession(activeKey, true, normalized).sessionId == 42` | 比較 true、drain ID は active のまま |
| 2 | `0 Hz / 24 / bank 0`/sessionId 99 | 正規化 → 比較 true、`makeDrainSession(activeKey, true, normalized).sessionId == 0` | 比較 true、drain ID 0（fallback 後も HardReset を検出） |
| 3 | `0 Hz / 0 / bank 0`/sessionId 99（`activeKey` は 44100/24/bank 0/42） | 正規化（bitDepth → 16）→ 比較 false | 比較 false、初期化経路へ（誤って drain 0 にしない） |
| 4 | `0 Hz / 24 / bank 0`/sessionId 99 を **正規化せず** `makeDrainSession()` へ渡す | `makeDrainSession(activeKey, true, raw)` | `sessionId == 42`（開始しない）。#2 と対で「正規化済みの値を使う」ことを判別する |
| 5 | `evaluateSessionInitRetry()` の戻り値（未武装、`0 Hz / 24 / bank 0`/99、`engineRateHz=44100`） | `normalizedCandidate` を比較と `makeDrainSession()` に渡す | #2 と同じ結果（未武装の早期 return でも正規化済み） |
| 6 | `engineRateHz = kRateCaptureFailed`、`0 Hz / 24 / bank 180`/sessionId 99 | 正規化 → `sampleRateHz == 0`、`makeDrainSession(activeKey, true, normalized).sessionId == 42` | 比較 false（`sampleRateHz` も `adaptiveCoeffBankIndex` も active と異なる）、drain ID 42（wildcard を開始しない） |

### 21.5 FAIL 条件

- #2 / #5 で比較が false、または drain ID が 0 でない。
- #3 で比較が true（bitDepth fallback の結果を同一視している）。
- #4 で drain ID が 0（正規化前の値でも開始してしまう）。
- #6 で比較が true、または drain ID が 0（bank 180 の範囲外を fallback して
  44100 に読み替え、`kRateCaptureFailed` を有効なレートとして扱っている）。

**#6 の 3 段正規化（v6r8 R1）**: 入力は `sampleRateHz = 0`、`bitDepth = 24`、
`adaptiveCoeffBankIndex = 180`（範囲外）、`engineRateHz = kRateCaptureFailed`。

| 段 | 判定 | 理由 |
|---|---|---|
| 1 | 不成立 | 署名の `sampleRateHz` が 0 |
| 2 | 不成立 | bank 180 が `[0, 180)` の外で代表値を導出できない |
| 3 | 不成立 | `engineRateHz` が `kRateCaptureFailed`（レート変換不能） |

正規化後の `sampleRateHz` は 0。activeKey（44100/24/bank 0）とは `sampleRateHz` も
`adaptiveCoeffBankIndex` も異なるため比較は偽、`makeDrainSession()` は `activeKey` を
返すので drain ID は 42、wildcard は開始しない。目的は「レートを確定できない
candidate を有効な activeKey と同一視しないこと」の確認である。

**v6r8 の誤り（v6r8 R1 で修正）**: v6r8 は bank 0（有効）を使っていたため、段 2 が
成立して正規化後 44100/24/bank 0 になり、期待（比較 false・drain ID 42）と
矛盾していた。範囲外 bank 180 へ変更し、入力条件・正規化結果・比較結果・drain ID を
一致させた。

### 21.6 保証範囲

- 保証する: 同じ 1 周の入力に対する比較結果と HardReset 判定が、同じ正規化値を
  経由して一致すること。
- 保証しない: `normalizeForComparison()` の規則そのもの（設計書 §6.2 / RB-14）と、
  ワーカーの配線（RB-32 B-17）。

## 22. 実行順序と所要時間


| 順 | RB | 種別 | 目安 |
|---|---|---|---|
| 1 | RB-10〜RB-12、RB-15〜RB-21、RB-33、RB-34、RB-36、RB-37、RB-38、RB-39、RB-40（pure 部）、RB-41、RB-42（pure 部）、RB-43 | pure | 即時 |
| 2 | RB-35 | runtime（待機のみ・2 スレッド） | 2 秒未満（#1 の 50 ms + #2 の 500 ms + #3 の 30 ms を含む） |
| 3 | RB-24、RB-25、RB-27、RB-30 | runtime（直列） | 各 1 秒未満 |
| 4 | RB-28、RB-29、RB-26 | runtime（フック・2 スレッド） | 各 1 秒未満 |
| 5 | RB-1〜RB-8、RB-14 | runtime | 既存 |
| 6 | RB-22 | runtime（10,000 回） | 数秒 |
| 7 | RB-9、RB-13、RB-23、RB-31、RB-32、RB-38 の構造検査、RB-40 の構造検査、RB-42 の構造検査 | 構造 | 即時 |

pure テストを最初に実行し、エンジン生成前に失敗を出す。RB-33 / RB-34 / RB-37 /
RB-39 / RB-40 / RB-42 / RB-43 は `SessionInitRetryPolicy.h`、RB-36 は
`MultiStartGate.h` だけで完結するため、Learner の生成より前に置く。
RB-38 は pure 検査を先に実行し、構造検査は RB-32 と同じ走査で行う。
RB-35 は Learner を生成しない。フックを使うテストは `AudioEngine` の生成後に
行う。

**RB-32 の A（初回経路）と B（再初期化経路）は別々に実行し、個別に PASS/FAIL を
判定する。** 1 つの assertion にまとめない。片方の PASS をもう片方の保証に
しないためである。

## 23. 未解決事項と保証範囲

### 23.1 未解決事項

| # | 事項 | 現状 |
|---|---|---|
| 1 | `SessionLifecycle` / `SignatureCaptureStatus` の名称・値 | 設計は 4 状態 / 2 状態で固定。名前は実装時に確定してよい（RB-31 の検査文字列も同時に確定する） |
| 2 | `configureCallCount` / `initialCoeffCallCount` の実装方法 | `#if` 内の静的カウンタで固定（§1.4）。テスト用アクセスはカウンタを読むだけ |
| 3 | `onSessionLifecycleChanged` の引数型 | `SessionLifecycle`（`NoiseShaperLearner` 内の private enum）をそのまま渡せないため、`int` で渡す。§1.5 の宣言を `int from, int to` に読み替える |
| 4 | RB-25 の「B の初期化失敗」の作り方 | `C09S7EngineTestAccess::setSampleRate(engine, 0.0)` と `setDitherBitDepth(engine, 0)` で固定（§1.4） |
| 5 | `makeDrainSession()` / `advanceDrainSession()` の配置 | 純粋関数として `SessionInitRetryPolicy.h` に置く。RB-40 / RB-43 は `makeDrainSession()`、RB-42 は `advanceDrainSession()` を呼ぶ |
| 6 | `checkedRateHz()` のテスト入口 | 無名 namespace の関数を直接呼べないため、テスト TU に `checkedRateHzForTest()` を置く（`#if` の内側） |

項目 3 の理由: `convo::c09s7test` は `NoiseShaperLearner` の外側の名前空間であり、
private な `SessionLifecycle` を引数型にすると、テスト TU から名前を解決できない。
`int` にキャストして渡し、テスト側で同じ値の列挙へ戻す。値の対応は
`static_assert` で固定する（`SessionLifecycle` の値を変更したらコンパイルが落ちる）。

### 23.2 段階10（Snapshot Producer 接続）の未解決事項

**未解決事項は無い。** 段階9 で「Owner の判断を待つ」としていた 3 項目は次のとおり
解決した。

| 項目 | 解決 |
|---|---|
| J1 retry 予算 | **J1=A**（定数を 5 へ）。初回 1 + retry 最大 4 = 最大 5 attempt |
| J2 RB-9 の 5 点化 | **承認**。`C09S7StructuralTests` を 157 checks に更新 |
| J3 正規ツリー | **本作業ツリー `C:\VSC_Project\integ\ConvoPeq` を正本とする**（`C:\VSC_Project\ConvoPeq` は旧ベースラインとして保全） |

段階9 で「測定してから確定する」としていた 4 項目は §27 に実測値を記録した。
上限は測定前に固定した値であり、測定後に動かしていない。

### 23.3 段階10 で保証できない範囲（追記）

- `runCoordinatorPhase` の実行時間は、観測した 3 バーストの範囲で 20 ms 以下である。
  すべての環境・すべての負荷で保証しない。
- `postRecoveryFailureSignal` の 20 マイクロ秒 は 100 標本の最大値に対する判定であり、
  ハードリアルタイム保証ではない。
- 起動失敗を人工的に作る seam は製品に置いていない。RB-56 I は未起動 engine の
  状態で同じ契約（`NotStarted` を公開する）を確認する。
- RB-56 J（プロセス終了時の最終回収）は独立プロセスでの実行を要するため、
  本段階では supervisor の dtor の構造（`release()` は 1 件だけ）で固定した。
  プロセス終了を伴う実行は未実施である。
- RB-50 B（`sessionMutex` 保持中の shutdown がデッドロックしないこと）は
  r3 までロック順序の構造（shutdown が `learnerSnapshotMutex_` も `sessionMutex` も
  取らないこと）で固定していた。r4 で 3 スレッド構成の実行を追加した（§27.20.2）。
  期限 30 秒で全スレッドが戻ることを検査する。デッドロックを「無い」と証明する
  ものではなく、この構成・この回数で観測されなかったことの記録である。

### 23.4 保証できない範囲（第 6 版から維持）

- 3 つの atomic の読みの同時性（設計書 §4.5.3）。
- `selectAdaptiveCoeffBankForCurrentSettings()` の将来の変更（RB-31 で構造を固定）。
- 実デバイス由来の非整数レートの全パターン（RB-21 の 9 点で代表）。
- `sessionId` の RCU 読みとの同時性（RB-6 / RB-7 で `sessionId == 0` を拒否）。
- 初回経路の実行時の Multi-start 抑止（RB-32 A は構造のみ、RB-36 は判断の値のみ。§10.7 に理由）。
- 実ワーカーのスレッドスケジューリング（RB-35 は待機関数を直接呼ぶ）。
- 待機中の条件変化による早期再開（設計に含まない。§11.4、RB-38）。
- 待機の最大 5,000 ms を仕様として許容してよいか（設計書 §12.2-7 で未確認）。
- `kSessionInitRetryMaxDelayMs = 5000` を製品仕様として確定してよいか（設計書 §12.2-8。Owner 判断待ち）。
- 停止要求から 25 ms 以内に戻ること（設計値であり実時間の保証ではない。RB-35 は 200 ms 上限で判定する）。
- `runMultiStart()` の内部成功（RB-36 は実行対象の判断だけを固定する）。
- 実ワーカーの `Unstable` 分岐（RB-37 はテストモデル。RB-32 D が構造で検査）。
- `resetLearningSession()` の進捗リセットと Engine 復元の正しさ（RB-39 は値の選択だけ）。
- 失敗系列の resume が実際の `advanceRetryAfterFailure()` で記録されること（RB-32 C-4 が構造で検査する）。
- 実ワーカーでの HardReset ブロック受理（RB-40 は `makeDrainSession()` の値と構造だけ。実オーディオの到着順序は保証しない）。
- HardReset 後の複数周の状態遷移（RB-42 は状態機械の値と配線の形だけ。実ワーカーの実行ではない）。
- `engine.getSampleRate()` 自体の値（RB-41 は変換関数だけ。`prepareToPlay()` の検証に依存する）。

RB-28 / RB-29 は「固定した順序で不整合を公開しない」ことを示す。すべての順序を
網羅するものではない。この限界を PASS の根拠に含めない。

## 24. 参照

- 設計: `C09S7-rollback-generation.md`（第 6 版 第 8 次改訂）
  - §4.5.2 取得結果の型
  - §4.6 セッション生存状態
  - §4.7 初期化の全経路での一貫性
  - §4.7.3 学習ワーカーの初期化と比較ループ（経路 A〜F）
  - §6.2.4 浮動小数点から整数への共通変換
  - §9.10 deterministic test の設計
  - §9.11 初期化失敗時に学習処理へ進まないこと
  - §9.12 再試行制御のテスト
  - §9.13 Multi-start と連続シーケンスのテスト
  - §9.14 RB-40（HardReset 互換）
  - §9.15 RB-41（レート変換境界）
  - §9.16 RB-42（HardReset 後の wildcard 維持）
  - §9.17 RB-43（正規化済み candidate の共有）
  - §4.7.3.1 比較用の正規化と resume の保持
  - §17.8 第 6 次改訂の変更点
  - §17.9 第 7 次改訂の変更点
- 第 5 版の全文: `C09S7-rollback-generation-v5-archive.md`
- 第 5 次改訂の全文: `archive-v6r5/`（第 6 次改訂の直前スナップショット）
- 第 6 次改訂の全文: `archive-v6r6/`（第 7 次改訂の直前スナップショット）
- 第 7 次改訂の全文: `archive-v6r7/`（第 8 次改訂の直前スナップショット）
- 第 5 版の再レビュー記録: `C09S7-rereview.md`
- 第 6 次改訂の対応表: `v6r6-review-response.md`
- 第 7 次改訂の対応表: `v6r7-review-response.md`
- 第 8 次改訂の対応表: `C09S7-9-review-response.md`

## 25. 第 7 次改訂の自己点検

| # | 指摘 | 対応 | 検証 |
|---|---|---|---|
| R6-01 | RB-33 #20 の入力と条件 2 の説明 | #20 を bank 180 + `kRateCaptureFailed` へ変更。条件 2 を stability + 正規化後レートの有効性として説明 | 設計 §9.12.1 の #7 / #20 / #12a と一致 |
| R6-02 | `makeDrainSession()` の引数不一致 | 呼び出しを 3 引数へ統一。§18.3 の宣言・契約と §18.4 の表を一致 | `makeDrainSession(` の全出現（§1.6 / §18.3 / §18.4） |
| R6-03 | メインループの二重記載 | 設計書 §4.7.3 を唯一の標準形とし、本書は設計書を参照 | 本書にメインループのコードを再掲していないこと |
| R6-04 | RB-40 #4 の期待 | 「戻り値は `activeKey` のまま」と「呼び出し側は初期化経路へ」に分離 | §18.4 の #4 と設計 §9.14 の契約が一致 |
| R6-05 | 参照・配置の誤記 | 本書 §19.2 は B-20 のままで正。設計側を B-20 へ統一 | B-19 / B-20 の定義（設計 §9.11） |
| R6-06 | 条件 2 の説明の統一 | §11.3 の #7 / #20 と注記を設計書と同じ表現へ統一 | 設計 §4.7.4 / §6.2.4 との相互照合 |

**この自己点検は文書の整合性だけを確認した。** テストコードの実装・変更・
実行は行っていない。

## 26. 第 8 次改訂の自己点検（C09S7-9 の 2 点）

| # | 観点 | 結果 | 検証 |
|---|---|---|---|
| 1 | 正規化済み candidate を 1 度だけ作り、比較と HardReset 判定で共有する | 満たす | §11.3 #21 / #22、§12.4 #17、§21.4、§10.4 B-7 / B-13 / B-15 / B-17 |
| 2 | 正規化を二重実行しない | 満たす | B-17（実行は 2 か所だけ）、S-7（ワーカーに無い） |
| 3 | 0 Hz + 有効 bank の fallback で HardReset を検出できる | 満たす | §21.4 #2 / #4（RB-43） |
| 4 | `Unstable` で candidate を参照しない | 満たす | §20.4 #2 / #3 / #12 |
| 5 | `Unstable` が複数周続いても wildcard を維持する | 満たす | §20.4 #3（3 周）、S-1 / S-5 |
| 6 | 解除条件が明確 | 満たす | §20.4 #6a〜#6c / #9、S-6 |
| 7 | 次の HardReset を区別できる | 満たす | §20.4 #5（`lastObserved` と `generation`） |
| 8 | `activeSession` を書き換えない | 満たす | §10.5a D-9、§20.5 S-8、§18.6 |
| 9 | RB-32 / RB-40 / RB-42 の責務が重複しない | 満たす | §20.2 の分担表。RB-40 は開始規則、RB-42 は状態遷移、RB-32 は配線 |
| 10 | 既存 RB の期待値を不用意に変えていない | 満たす | RB-33 の判定表・RB-34〜RB-41 の期待値は不変。RB-40 は契約の候補名の変更のみ |

**変えていないもの**: RB-32 の A-1〜A-7、RB-33 の #1〜#20（`.decision` の比較へ
読み替えるだけ）、RB-34 の #1〜#16（#17 は追加）、RB-35〜RB-39、RB-41 の期待値。
5,000 ms の扱い（設計書 §12.2-7 / §12.2-8）も変えていない。

**この自己点検は文書の整合性だけを確認した。** テストコードの実装・変更・
実行は行っていない。

## 27. RB-44〜RB-58（段階10 実装）

段階9 のテスト計画（`doc/work113/20261207-1637_C09S7段階9/producer-test-plan-r2.3.md`）
を段階10 で実装した。本節は実装済みの期待値を固定する。

### 27.1 RB-44: commit 成立時だけ通知する

- **構造**: `executePublish` の `if (committed)` の中だけが `onPublishCommitted` を
  呼び、`else` の中だけが `onPublishCommitFailed` を呼ぶ。分岐の外にどちらも無い。
- **期待**: S1（Owner 不在）と S2（commit 不成立）で Healthy 通知 0 回・
  DSP 遷移 0 回・epoch 前進 0 回・Receipt 1 回。
- **実装**: `C09S7ProducerContractTests`（構造）、`AudioEngineHarness`（実行時）。

### 27.2 RB-45: retry 予算は 5 attempt

- **L1（予算非依存）**: `kMaxObligationConsecutiveFailures == 5`。
  saturation と裁定の終端が同じ K を参照する。Builder-local は 4 のまま。
  Site 3 の warmup は 3 のまま。
- **L2（予算依存・J1=A で確定）**: 初回 attempt 1 + retry 最大 4 = 最大 5 attempt。
  1〜4 回目で `ResolvedFailed` にならない。5 回目でなる。
- **境界テスト（KB-1〜KB-5）**: `ISRSemanticValidationTests`。
  4 回目で終端しないことを独立した検査として持つ。
- **期待**: 上の全項目が一致する。

### 27.3 RB-46: 単一スロット

9 手順（取りこぼし・coalescing・逆転・消費済みより古い要求・wraparound・sentinel・
初回受理・同時要求 1,000 回・停止後の空）。`C09S7ProducerContractTests`。

**期待**: 各手順の左辺が一致し、同時要求 1,000 回で `isAfter` の単調性が破れず、
最終値が N に到達する。

### 27.4 RB-47 / RB-48: `sessionId == 0` は invalid

- Learner が停止中（`isRunning() == false`）のとき、`publishHealthySnapshot` は
  `sessionId == 0` / `isValid == false` を書く。
- 10 回繰り返しても `isValid` は立たない。
- **注意**: 書き込みには有効な `WorkerId` が必要である（§27.11 の契約 (b)）。
  テストは worker を起動してから直接書き込む。

### 27.5 RB-49: valid → invalid で旧 valid が残らない

`isValid` は必ず書かれる。単調性の検査は書き込みより前にある。
shutdown は `isValid = false` と `sessionId = 0` を書く。

適用の拒否は **engine の入口**（`AudioEngine::applyLearnerRollbackFromSnapshot()`）で
検査する（段階10 r3 で harness 側の検査を修正）。learner の
`tryApplyRollbackSnapshot()` を直接呼ぶと、engine の `hasSnapshot`（`isValid`）ゲートを
迂回するため、RB-49 の主張（invalidate 後の適用拒否）を検査できない。
r2 の harness はこれを直接呼んでおり、「拒否された」という結果が
偶発的な Session 上書き（`sessionId == 0`）に依存していた。r3 は
`applyLearnerRollbackFromSnapshot()` を通し、適用後も State が変わらないこと
（`bestScore` が一致し、snapshot の値が入らないこと）で判定する。

### 27.6 RB-50: valid の 5 ケース（r2 で V2 を分割）

valid の条件は `sessionId != 0` かつ `isSnapshotSourceLive()` である。r2 で
`isRunning()` から `isSnapshotSourceLive()` へ変えた理由は、`stopLearning()` が
`workerState = Stopping` を先に publish し、`join` の後に `progress.status = Idle` を
publish するため、**join 中は `isRunning()` が true のまま**になるからである。
`isSnapshotSourceLive()` は `workerState == Stopping` を false とし、さらに
`isRunning()` との論理積を取る。atomic 2 個の読みであり `sessionMutex` を取らない。

| ケース | 期待 | 実装 |
|---|---|---|
| V1 学習中 | `isValid == true`、`sessionId != 0`、4 要素が書かれる | `AudioEngineHarness` |
| V2a 停止開始中（`workerState == Stopping`、`progress.status` は `WaitingForAudio`） | `isValid == false`、`sessionId == 0`、`state == {}`、sequence 前進 | 同上（r2 で追加） |
| V2b 停止完了後 | 同上 | 同上 |
| V3 shutdown 後 | 戻り値 `Stopped`/`DetachedRunning`、epoch +1、`isValid == false`、以後の通知は false | 同上 |
| V4 古い worker | ID 不一致・epoch 不一致のどちらでも書けない | 同上 |
| V5 epoch 再確認直後 | 古い epoch の書き込みは拒否される | 同上 |
| V6 取得中に停止が始まる（r2） | 取得済みの Snapshot を公開しない（空へ落とす） | 同上（R2-6） |

V2a の前提は「`isRunning()` は true のまま」である。テストは
`C09S7RollbackTestAccess::setWorkerStateStopping()` で `Stopping` だけを作り、
`isRunning() == true` と `isSnapshotSourceLive() == false` を同時に検査する
（R2-2 V2）。

### 27.7 RB-51: Bootstrap が通知しない

`AudioEngine.Init.cpp` の `notifyHealthyPublication` が 0 件、
`onPublishCommitted` が 0 件、`worldAuthority_.publish(` が 1 件。
起動直後の snapshot は `publicationSequence == 0` かつ `isValid == false`。

### 27.8 RB-52: worker が CoordinatorLoop を止めない

- 上限は測定前に固定した（測定後に動かさない）: `runCoordinatorPhase` 20 ms、
  `timerCallback` 50 ms、`notifyHealthyPublication` の slot 待ち 1 ms、
  worker 追加による増加 5 ms。
- 測定点は関数の入口と出口であり、worker の取得（`T_fetch`）を含まない。
- **測定手順**: 各バーストを新品の engine で測る。`runCoordinatorPhase` の実行時間は
  publish の累積（retire backlog）で伸びるため、同じ engine で複数バーストを流すと
  worker の有無と backlog の成長が交絡する。
- **実測値（2026-12-08, Release）**: `runCoordinatorPhase` の最大は
  worker なし 3,297〜3,873 マイクロ秒 / worker あり 3,103〜3,919 マイクロ秒。
  増加は 5 ms 以内。`notifyHealthyPublication` の slot 待ちは 0〜13 マイクロ秒。
- **保証範囲**: 観測した範囲で上限を超えないことのみ。すべての環境を保証しない。

### 27.9 RB-53 / RB-54: Receipt と commit 進捗

- `onPublishProcessed` は `executePublish` に 1 回だけ現れる（分岐の外）。
- `onPublishCommitted` も `onPublishCommitFailed` も Receipt を送らない。
- `onPublishProcessed` は commit 進捗・Obligation・Healthy を触らない。
- 製品コードで `RecoveryOutcome::Published` を渡すのは `onPublishCommitted` の 1 件だけ。

### 27.10 RB-55: 複数 Producer 競合

- **C1**: 2 スレッド同時発行・裁定なし → `pending == 2`。50 回反復。
- **C4**: 2 経路から順に発行・裁定なし → `pending == 2`。
- **C2**: 発行が先（`adjudicated + pending == 4` → 4 では終端しない）、
  5 個目で終端（`pending == 0` / `adjudicated == 0`）、
  裁定が先（`adjudicated == 3` / `pending == 1` で Live）。
- **C7**: 予算 1 で 200 周期 → `pending + casExhausted == 2` が全周期で成立。
  既定予算 8 では `pending == 2` かつ `casExhausted == 0`。
- **計1（§27.14）**: 100 標本の最大値 以下 20 マイクロ秒。

### 27.11 RB-56: supervisor の 8 項目と shutdown

| 手順 | 期待 | 実装 |
|---|---|---|
| A 構造 | engine は worker を所有しない（`WorkerId` だけ）。pipeline は `atomic<shared_ptr>`。回収は `reset()`、`release()` は dtor の 1 件だけ | `C09S7ProducerContractTests` |
| A2 構造（r2） | `healthySnapshotWorkerId_` が `std::atomic<std::uint64_t>`（無効値 0）。非 atomic の `WorkerId` ではない | `C09S7ProducerContractTests` |
| A3 構造（r2） | `reserve()` が ID を確定しスレッドを開始しない。`launch()` は `publishedWriterValue() != reservation.id.value` なら無効 ID を返し、その判定が `startThread()` より前にある | 同上 |
| A4 構造（r2） | worker の `run()` 先頭が `publishedWriterValue() != id_.value` を確かめ、`slot.tryTake` より前にある | 同上 |
| A5 構造（r2） | `publishHealthySnapshot()` の `captureLearnedStateSnapshot()` が `lock_guard<std::mutex> lock(learnerSnapshotMutex_)` より前にある | 同上 |
| B 受付停止 | 停止後 `latest_ == 0`、`request` は false | 同上 / `AudioEngineHarness` |
| C 停止と取得の競合 | 同時 shutdown 4 本が全て同じ状態を返す | `AudioEngineHarness` |
| D 遅延回収 | `reapCompleted()` は終了確認済みだけを破棄。no-op でカウンタが動かない | 同上 |
| G1 冪等 | 2 回目は既存状態を返す。`Stopping` で戻らない | `C09S7ProducerContractTests` |
| H 複数 Engine | ID が独立。engine1 の停止で engine2 の worker が止まらない。両方回収される | `AudioEngineHarness` |
| I 起動失敗 | 未起動 engine は `NotStarted`・`WorkerId` 0・pipeline null。通常起動は `Running` | 同上 |

### 27.12 RB-57: `Faulted` の回復

単調性違反の publish は `commitConfirmed == false`、その次の正しい publish は
`commitConfirmed == true`。**`commitConfirmed` の比較は等値**である
（watermark 比較にすると後退した seqId を commit 済みと誤判定する）。

### 27.13 RB-58: S1/S2 の区別と fallback の不在

- `committed` は `if (hasOwner)` の外で宣言される。
- `cause` は `hasOwner` で分岐する（`OwnerUnavailable` / `CommitRejected`）。
- `executePublish` に `registry().lookup` も `p.newWorld` も無い。
- `newWorld` の唯一の出所は `owner.get()`。
- `unregister` は 1 件残る。
- 所有権の移譲は enqueue 成功時だけ（`owner.release()`）。

### 27.14 計1: `postRecoveryFailureSignal` の実行時間

- **測定条件（測定前に固定）**: obligation を最終 slot に置く / 100 標本 /
  最初の 10 標本を捨てる / 1 マイクロ秒 未満は切り上げ / CAS は総試行回数 / Release /
  計測は呼び出しの直前から直後まで（`join` と競合用の待機を含めない）。
- **上限**: 20 マイクロ秒。測定後に動かさない。
- **実測値（2026-12-08, Release）**: n=90、最大 1〜3 マイクロ秒、中央値 1 マイクロ秒、p95 1 マイクロ秒、
  ウォームアップ最大 1 マイクロ秒。
- **保証範囲**: 100 標本の最大値は「観測した 100 回の最大」であり、
  ハードリアルタイム保証ではない。

### 27.15 J1=A で変更した既存テスト

設計書 §9.19 の表と同じ。不変条件を弱めた箇所は無い。

### 27.16 変異試験 M26〜M39

| ID | 変異 | 検出したテスト |
|---|---|---|
| M26 | worker を engine の `unique_ptr` で持つ | RB-56 A（engine が worker を所有しない） |
| M27 | pipeline を `std::shared_ptr` に戻す | RB-56 A（atomic であること） |
| M28 | 回収で `unique_ptr::release()` する | RB-56 A（`release()` は dtor の 1 件だけ） |
| M29 | shutdown の冪等判定を消す | RB-56 G1 |
| M30 | `resolve()` の終端で `adjudicated` を残す | RB-55 C2 / KB-4 |
| M31 | K を 3 にする | KB-1 / `T-P2-5`（K=5 で終端） |
| M32 | 停止時の invalid 書き込みを消す | RB-49 / RB-56 G1 |
| M33 | epoch の読み直しを消す | RB-50 V5（鎖の内側にあること） |
| M34 | `executePublish` に fallback を戻す | RB-58 C |
| M35 | `stopAccepting` で `latest_ = 0` を消す | RB-46 手順 9 / RB-56 B |
| M36 | `healthySnapshotWorkerId_` を非 atomic に戻す | RB-56 A r2（`std::atomic<std::uint64_t>`） |
| M37 | capture を `learnerSnapshotMutex_` の内側へ戻す | RB-50 r2（capture が lock より前） |
| M38 | 取得後の停止確認を消す | R2-6 |
| M39 | `isSnapshotSourceLive()` から `Stopping` 判定を消す | R2-2 V2 |

全 14 件（M26〜M39）が KILLED（対象テストが FAIL）である。変異は 1 件ずつ注入し、
復元後に SHA-256 の一致を確認した。M36〜M39 は段階10 r2 で追加した 4 件である。


### 27.17 R2-1〜R2-6: 段階10 r2 の限定是正（2026-12-08）

実行入口は `AudioEngineHarness`（`CONVOPEQ_C09S7_ROLLBACK_TEST=1`）。各ケースは
独立した `AudioEngine` を作り、`CONVOPEQ_APPDATA_DIR` を一時ディレクトリへ隔離する。

| ID | 手順 | 期待 | FAIL 条件 |
|---|---|---|---|
| R2-1 | `supervisor.reserve()` だけを呼び、`launch()` を呼ばない。次に `publishWriter()` の後に `launch()` する。起動・停止・再起動を 3 巡する | reserve では ID が公開されない。未公開の `launch()` はスレッドを開始せず無効 ID を返す。公開後の `launch()` は成功し ID が一致する。3 巡の ID が狭義単調増加 | 未公開で `launch()` が成功する / ID が再利用される / 停止後に登録が残る |
| R2-2 | V1 学習中、V2 停止開始中（`setWorkerStateStopping`）、V3 停止完了後、V4 再学習後の 4 点で publish する | V1 は valid かつ `sessionId != 0` で state が入る。V2 / V3 は `isValid == false`・`sessionId == 0`・state 全 0・sequence は前進。V4 は新しい `sessionId` で valid | V2 で `isRunning()` が false になる（前提が崩れている）/ V2 で古い state が残る / V4 が valid にならない |
| R2-3 | 1 件目を現在の ID・epoch で publish する。次に epoch を 1 進めて古い epoch で publish する。次に writer ID を差し替えて古い ID で publish する。最後に現在の値で publish する | 1 件目は受理。古い epoch は拒否され sequence は 1 のまま。古い ID も拒否。最後は受理され sequence 4 | 拒否されるべき書き込みが sequence を進める / valid を落とす |
| R2-4 | 別スレッドが `sessionMutex` を保持している間に publish を走らせ、その最中に `snapshotView()` が `learnerSnapshotMutex_` を取れるか測る | publish はまだ capture の中にある（テスト窓が有効）。`snapshotView()` は 1 ms 未満で取れる。`releaseHold` 後に publish が完了し sequence が 1 になる | lock が取得できない / 待ち時間が 1 ms 以上 / publish が完了しない |
| R2-5 | 1 スレッドが engine の `WorkerId` を書き、別スレッドが読み続ける。併せて publish の受理判定が同じ値で一貫することを見る | 読みは常に 0 か書いた値のいずれか。受理判定は ID と一致する | 読みが 0 でも書いた値でもない値になる / 受理判定が値と食い違う |
| R2-6 | `sessionMutex` を保持して capture を止め、その状態で `workerState` を `Stopping` にして公開を試みる | 取得済みの Snapshot は公開されない（`sessionId == 0` / `state == {}` / `isValid == false`） | 停止中に取得した state が公開される |

R2-4 の待ち時間は**記録であり、性能の合否判定ではない**。合否に使うのは
「1 ms 未満で取れること」と「publish が capture の中にあること」の 2 点だけである。

R2-2 V2 は「停止の開始」を作るために `C09S7RollbackTestAccess::setWorkerStateStopping()`
を使う。これは `workerState` だけを `Stopping` にし、`progress.status` は
`WaitingForAudio` のまま残す。したがって `isRunning() == true` と
`isSnapshotSourceLive() == false` が同時に成立し、r1 の条件では検出できない
状態を固定できる。

### 27.18 R3: Worker 初期化と Session 世代（段階10 r3、2026-12-08）

r2 のレビューで判明した 2 つの穴を閉じるための検証である。

#### 27.18.1 決定論的な待機（設計 §5.4.1 / §19.15.1）

r2 の R2-2 V1/V4・R2-3・R2-4・R2-6・RB-50 V1 は「`resetLearningSession()` →
`startLearning()`」の順で Session を設定していた。worker の初回
`initializeSession()` は `startLearning()` の後に走るため、テストが設定した
Session を後から上書きし得る。これが間欠 FAIL の原因であった。

r3 は順序を「`startLearning()` → 初回初期化の完了通知を待つ →
`resetLearningSession()`」へ変える。待機は `isRunning()` でも固定 sleep でもなく、
製品コードが初回初期化の直後に出す `onWorkerInitialSessionInitialized(bool)` で行う。

| 項目 | 契約 |
|---|---|
| 通知の位置 | 初回 `initializeSession()` の直後（`activeSession` の確定後） |
| 通知の回数 | worker の起動 1 回につき 1 回（初回のみ。再試行経路では出さない） |
| 待機の上限 | 5 秒。超えたら FAIL（吊られない） |
| フックの解除 | RAII。timeout・途中 return・例外でも解除する |
| 製品ビルド | 宣言・呼び出し・定義がすべて消える（RB-31 が検査） |

#### 27.18.2 R2-7: Session 世代競合（設計 §7.4.4.1 / §19.15.2）

| 項目 | 内容 |
|---|---|
| 目的 | 停止を挟まずに Session が差し替わったとき、旧 Session の capture を公開しない |
| 手順 1 | Session A（101）を Active にし、state に識別値を入れる |
| 手順 2 | capture が現在の run 世代を記録することを単体で確認する |
| 手順 3 | publish を別スレッドで開始し、`onSnapshotCaptureCompleted()` で capture 直後に止める |
| 手順 4 | 停止せず Session B（202）へ差し替える。learner は live のままである |
| 手順 5 | 公開を再開する |
| 期待 | A の Snapshot は `isValid == false`・`sessionId == 0`・state 空。sequence は前進する |
| 対照 | 次の publish（同じ世代）で B が valid に公開される（空化が恒久化しない） |
| FAIL 条件 | A の `sessionId` / state が公開される。または B が公開されない |

世代照合を消すと手順 5 で A が公開され、R2-7 が FAIL する（M40）。
`startLearning()` / `stopLearning()` / `beginSessionSwitch()` の加算を消すと、
世代が進まず A が公開される（M41 / M42）。

#### 27.18.3 変異試験 M40〜M42

| ID | 変異 | 期待 |
|---|---|---|
| M40 | `publishHealthySnapshot` の世代比較を削除 | KILLED（R2-7） |
| M41 | `beginSessionSwitch()` の世代加算を削除 | KILLED（R2-7） |
| M42 | `captureLearnedStateSnapshot()` の世代記録を削除 | KILLED（RB-50 V1・R2-2 V1。世代が常に 0 になり正規の公開も空へ落ちる） |

### 27.19 R4: 停止開始の線形化点と実際の stopLearning()（2026-12-09）

#### 27.19.1 run token（設計 §19.16.1）

`sessionRunToken_` は **1 語** で「停止境界（bit0）」と「run 世代（bit1〜）」を持つ。

| 操作 | RMW | 意味 |
|---|---|---|
| `startLearning()` | CAS 1 回（`(t & ~1) + 2`） | 世代 +1 と停止境界の解除を同時に行う |
| `stopLearning()` | OR 1 回（`t | 1`） | 停止開始。これが唯一の線形化点 |
| `beginSessionSwitch()` | ADD 1 回（`t + 2`） | 世代だけ進める（停止境界は変えない） |

capture は token をそのまま記録し、公開は token の完全一致と capture 時の
bit0 == 0 を 1 回の読みで検査する。

#### 27.19.2 R2-8: 実際の stopLearning() の 5 ケース

| ID | 手順 | 期待 | FAIL 条件 |
|---|---|---|---|
| R2-8a | capture 開始直前の seam で止める → **実際の `stopLearning()`** → seam 解放 | capture は停止境界付き token を記録し、公開されない（`isValid=false`・`sessionId=0`・state 空）。`runToken` の bit0 が立つ | 旧 Session が公開される / bit0 が立たない |
| R2-8b | capture 完了直後の seam で止める → **実際の `stopLearning()`** → seam 解放 | 旧 capture は token 不一致で公開されない。token が停止前後で変わる | 旧 Session が公開される / token が変わらない |
| R2-8c | 学習 → publish（A 有効）→ **実際の `stopLearning()`** → publish（空）→ **実際の `startLearning()`** → 新 Session B → publish | 停止後は空、再開後は B が valid。A の state（iteration 51 / mean 0.5）を持ち越さない | B が公開されない / A の state が混入する |
| R2-8d | 停止前の capture を保持 → **実際の `stopLearning()`** → **実際の `startLearning()`** → 新 Session B | 旧 capture の token と世代は新 run と一致しない。新 run の capture は B を公開する | 旧 capture が公開される |
| R2-8e | 停止境界の set **だけ**（`workerState` は Running のまま）→ publish | live が true でも公開されない（1 語化の直接証拠） | 公開される |
| R2-11 | 公開を最終 token 照合の直前で止める → **実際の `stopLearning()`** を別スレッドで完了（停止境界は write より前）→ 解放 | 旧 Session は valid にならない（sessionId=0・state 空）。公開は invalid を書く | 旧 Session が valid のまま残る |

R2-8e が Owner 指摘の窓を直接突く。r3 の方式（世代加算と Stopping 公開が別 atomic）では
この状態で live が true になり、旧 Session が公開され得た。

#### 27.19.3 R2-9: 初回初期化通知の active 値（設計 §19.17）

| ID | 手順 | 期待 |
|---|---|---|
| R2-9 V1 | engine の実測レート・bank を与えて初期化 | 通知が来る。`active == true`。Session は Active |
| R2-9 V2 | レート 0 + **範囲外 bank** で初期化 | 通知が来る（完了は通知される）。`active == false`。Session は非 Active |
| R2-9 V3 | V2 の失敗後、レートと bank を実測値へ戻して Retry | 初回通知の `active` は false のまま。Retry 後の Session は Active |

**V2 の条件**: レート 0 だけでは失敗しない。`normalizeSessionSignature()` は bank が
範囲内なら代表レート（48000 Hz）へフォールバックするため、初期化が成功する
（実測で確認）。正規化の段 4（確定不能）へ落とすには bank も範囲外にする必要がある。

#### 27.19.4 変異試験 M43〜M50（M47 / M50 は等価変異）

| ID | 変異 | 期待 |
|---|---|---|
| M43 | `stopLearning()` の停止境界 set を削除 | KILLED（R2-8a・R2-8b・R2-8c V2 の 4 検査） |
| M44 | 公開側の `isRunStopBoundary` 判定を削除（r4 時点） | KILLED（R2-8e の 3 検査） |
| M44 新 | (b3) の bit0 判定だけ削除（r4b のツリー） | SURVIVED（等価変異） |
| M51 | (b2) の bit0 判定だけ削除（r4b のツリー） | SURVIVED（等価変異） |
| M52 | 両方の bit0 判定を同時に削除 | **KILLED**（R2-8e 3 検査）。生存＝重複の証明 |
| M45 | `beginSessionRun()` の停止境界解除を削除 | KILLED（R2-8c V3・R2-2 V4 の 6 検査） |
| M46 | 公開の最終 token 照合 (b3) を削除 | **KILLED**（R2-11） |
| M47 | (b3) の停止境界判定を削除 | **SURVIVED（等価変異）**。(b2) の token 完全一致が同じ条件を含意するため、結果を変えない（設計 §19.16.6 に証明） |
| M48 | `captureLearnedStateSnapshot()` にファイル API を挿入 | **KILLED**（RB-50 r4「capture does no file I/O」） |
| M49 | (b3) を RMW から atomic load に戻す | **KILLED**（RB-31 / RB-50「b3 is an RMW」の 4 検査） |
| M50 | RMW は維持し bit0 の判定だけ落とす | **SURVIVED（等価変異）**。(b2) の完全一致が bit0 を含意 |

### 27.20 R4: 残作業の測定（2026-12-09）

#### 27.20.1 RB-56 E: `~AudioEngine` 経路

`shutdownPipeline` を呼ばずに `AudioEngine` を破棄する。デストラクタの
detach-and-reap 契約（設計 §19.12）を実行時に確かめる。

| 検査 | 期待 |
|---|---|
| 破棄前 | worker が起動し、supervisor に登録されている |
| 破棄後 | entry が消え、worker オブジェクトが存在せず、reaped が +1 |

#### 27.20.2 RB-50 B: 3 スレッドのデッドロック検査

3 スレッドを同時に走らせ、期限内に全員が戻ることを確かめる。

| スレッド | 操作 |
|---|---|
| T1 | `publishHealthySnapshot`（capture → lock → write） |
| T2 | `snapshotView`（`learnerSnapshotMutex_`） |
| T3 | `captureLearnedStateSnapshot`（`sessionMutex` → `optimizerMutex`） |

各 200 回。期限 30 秒。デッドロックすれば期限で FAIL し、`_Exit(3)` で
テストプロセスを終了させる（吊らせない）。T1 の受理は sequence の単調性に
依存するため、戻り値は合否に使わない（受理 1 件以上だけを確認）。

#### 27.20.3 計3: `timerCallback` の 50 ms

測定方法は測定前に固定した。

- 対象は `AudioEngine::timerCallback()`。テストは `timerCallbackForTest()` で包む
- 測るのは呼び出しの直前から戻った直後まで
- 標本 20、最初の 5 をウォームアップとして捨てる
- 判定は最大値 <= 50 ms（周期 100 ms の半分）
- 1 マイクロ秒未満は切り上げる

診断 OFF ビルドでは製品の計測点（`s_timerExecStartMs`）が
`#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS` の内側にあり使えないため、
テスト側で同じ関数を包んで測る。**製品コードは変更しない。**

#### 27.20.4 計2: worker の停止反映遅延

- `stopLearning()` の直前から戻った直後までを測る
- 標本 10。中央値と最大値を記録する
- **合否の上限は設けない**（設計 §19.8 の「測定してから確定する項目」）

#### 27.20.5 計4: `sessionMutex` 保持時間の I/O 割合

**未実施**。`captureLearnedStateSnapshot()` の `sessionMutex` 保持区間のうち、
XML parse I/O が占める割合を測るには、`loadLearnedStateUnlocked` の I/O 区間へ
計測点を追加する必要がある。これは製品コードの変更であり、r4 の範囲
（停止開始の線形化点）を超える。**未実施の理由として記録し、PASS とは書かない。**

#### 27.20.6 実測結果（r4 の実行）

| 項目 | 実測 | 判定 |
|---|---|---|
| 計3 `timerCallback` | n=15（20 標本・5 捨て）。3 回で max 8 µs / 3 µs / 2 µs | 50 ms 以内（PASS） |
| 計2 停止反映遅延 | n=10。3 回で max 6345 µs / 6094 µs / 6295 µs | 上限なし（記録のみ） |
| `C09S7RollbackTests` | 531 checks | PASS |
| `C09S7StructuralTests` | 181 checks | PASS |
| 直列 ctest × 10 | 94/94 を 10 回 | `evidence-r4/ctest-repeat.md` |
| RB-56 E | entry 消滅・worker 消滅・reaped +1 | PASS |
| RB-50 B | 3 スレッド × 200 回が 30 秒以内に完了 | PASS（この構成で観測されないことの記録） |

計2 の約 5.7〜6.3 ms は `stopLearning()` が `shutdownWorkerThread()` の join を
含むためである（`isSnapshotSourceLive()` は停止境界の RMW 直後に false になるが、
`stopLearning()` 全体は worker の終了を待つ）。**停止の観測（live 判定）は join を
待たない**という設計（§19.16）と矛盾しない。

**測定時の注意**: M1（20 µs）と perf 系は負荷に弱い。ctest の反復と
`C09S7RollbackTests` を並走させると `ISRSemanticValidationRejects` が落ちた（実測）。
並走させずに測る。

#### 27.20.7 計4 の前提の訂正（2026-12-09 実測）

当初は「`captureLearnedStateSnapshot()` の `sessionMutex` 保持区間に XML parse I/O が
含まれる」と定義していたが、**含まれない**。ソース確認の結果は次のとおり。

| 関数 | `sessionMutex` | 中身 |
|---|---|---|
| `captureLearnedStateSnapshot()` | 取る | atomic の読み + `getState()`（`optimizerMutex`）+ `currentSession_` のコピー。ファイル API を呼ばない |
| `loadLearnedStateUnlocked()` | 呼び出し側が保持 | XML の読み込み。呼ぶのは worker の `initializeSession()` だけ |

したがって計4 は「公開経路の `sessionMutex` 保持時間そのもの」を測る形へ置き換えた。

- 測定: `captureLearnedStateSnapshot()` の実行時間、標本 10。上限なし。
- I/O 割合: **0 %**（構造。RB-50 r4 が関数本体にファイル API が無いことを検査する）。
- 製品コードは変更していない（テスト側で関数を包むだけ）。
