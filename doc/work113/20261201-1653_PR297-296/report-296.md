# Issue #296 作業報告 — A2-T1 の計測を engine の回収ループから分離

作業日時: 2026-12-01 / 作業名称: PR297-296
対象: `src/tests/AudioEngineHarness/V11EngineRetireProtectionTests.cpp`
PR: #299

## 1. 調査対象のファイルと関数

- `src/tests/AudioEngineHarness/V11EngineRetireProtectionTests.cpp`
  - `checkA2ProbeRetirePath()`（旧 2668 行〜）が A2-T1 本体。`pendingAfter != pendingBefore + 1
    || epochAfter != epochBefore + 1` を `[A2-T1] FAIL: funnel did not run` として落とす。
  - 同じファイルの `checkT10cProductionProviderPath()`（2400 行〜）は**構造が同一**で、
    同じ共有 domain を使い、同じ 2 つのデルタを検査する（quarantine の検査が加わる）。
- `src/tests/AudioEngineHarness/DeferredPublicationTestAccess.h:580`
  - `epochDomain(AudioEngine&)` が engine の `m_epochDomain` を返す。
- `src/core/SnapshotCoordinator.cpp:109-146` `resetFadeStateAndRetireTarget()`
  - `exchangeTarget(nullptr)` → `publishEpoch()`（131 行）→ `recordRequest` →
    `enqueueRetire`（139 行）の順。**publish が enqueue より先**。
- `src/audioengine/AudioEngine.CtorDtor.cpp:92`
  - `m_retireRouter = std::make_unique<ISRRetireRouter>(m_epochDomain, ...)`。
    つまり engine の router は**テストが使うのと同じ domain/キュー**を持つ。
- `src/audioengine/AudioEngine.Threading.cpp:549-701` `runCoordinatorPhase()`
  - 末尾で `driveRetireReclaimFromCoordinator()`（698）→ `drainDeferredRetireQueues(false)`（700）。
- `src/audioengine/AudioEngine.Retire.cpp:84-86` `drainDeferredRetireQueues()`
  - `m_retireRouter->tryReclaim()` と `m_coordinator.reclaim(...)` を実行する。
- `src/audioengine/ISRCoordinatorLoop.cpp:31-52`
  - CoordinatorLoop は 1 ms 周期で `runCoordinatorPhase()` を呼ぶ。
- `src/DeferredDeletionQueue.h:679-684` `sizeApprox()`
  - `enqueuePos - dequeuePos`。回収されれば即 0 に戻る。

## 2. 根本原因（実測で確定）

### 症状
CI（`RelWithDebInfo ASan (MSVC, /MD)`）で断続的に:
```
[A2-T1] FAIL: funnel did not run (ring 0->0, epoch 4->5)
FAIL: checkA2ProbeRetirePath (A2 T1)
```
ローカルの Release では同一バイナリが PASS する。

### 機序
A2-T1 は計測対象の domain を**稼働中の engine から借りていた**:
```cpp
convo::EpochDomain& domain = DeferredPublicationTestAccess::epochDomain(e);
```
この domain は engine の `m_epochDomain` そのものであり（`AudioEngine.CtorDtor.cpp:92`）、
engine の `CoordinatorLoop` が 1 ms ごとに `runCoordinatorPhase()` の末尾で
`m_retireRouter->tryReclaim()` と `m_coordinator.reclaim(...)` を実行して**同じキューを消費する**。

`resetFadeStateAndRetireTarget()` は epoch を公開してから enqueue する（`SnapshotCoordinator.cpp:131,139`）。
したがって engine の回収が新しい epoch を観測すると、テストが `pendingAfter` を読む前に
entry を dequeue できる。このとき:

- ring（`enqueuePos - dequeuePos`）= **0 → 0**（enqueue 済みだが回収済み）
- epoch = **N → N+1**（publish は成立している）

となり、「epoch は進んだのに ring が増えない」という CI のログと完全に一致する。
**不具合ではなく、計測区間に無関係な並行 consumer が入ったことによる計測の競合**である。

### 直接の実証
共有 domain を使う修正前のコードに、呼び出し直後 300 ms 待つ一時プローブを入れて計測:

```
[A2-T1] ... funnel ring 0->1, epoch 4->5      ← 呼び出し直後（期待どおり）
after 300ms: ring=0 epoch=8                   ← engine が回収した
```

ring が 1 → 0 に戻り、epoch は 5 → 8 に進んだ。**engine が同じキューを回収している**ことの直接証拠。

### なぜ CI だけか
Release は計測区間が短く、標本を取る前に窓が閉じる。ASan は低速で窓が広がるため、
回収が標本の間に入る。同じ CI 実行で T10-c が PASS していたのは、T10-c が
「サンプルするだけ」で entry を保持しないため（同じ構造・同じ domain でも競合の窓が狭い）。

## 3. 修正内容

`checkA2ProbeRetirePath()` の domain を、engine 共有から**テスト専用**へ変更した。

```cpp
// 変更前
convo::EpochDomain& domain = DeferredPublicationTestAccess::epochDomain(e);

// 変更後
auto domainStorage = std::make_unique<convo::EpochDomain>(convo::RetireDomainId::Unknown);
convo::EpochDomain& domain = *domainStorage;
```

- heap 確保にした理由: `EpochDomain` は退役キュー（約 230 KB）を内包し、スタックに置くと
  このテスト実行ファイルで不足する（本リポジトリの既知の 0xC00000FD）。
- harness は**起動したまま**にした。T1 は「T10-c と同じ実行条件下での funnel」を測るため、
  engine・スレッドは動かし、**assertion が標本する domain だけ**をテスト所有にする。
- 同一ファイル内の `checkReaderFenceContract()` / `checkQuarantineContract()` が
  既に使っているパターン（`std::make_unique<convo::EpochDomain>`）に合わせた。

**緩和していない点**（指示の禁止事項への対応）:
- 同じ 2 つのデルタを検査したまま（`pendingBefore + 1`、`epochBefore + 1`）。
- `probeActiveDuringCall` と `allocations != 0` の検査もそのまま。
- sleep / 固定待機で隠していない（プローブは調査時にのみ使用し、**コミット前に除去**）。
- テストを skip せず、CI 対象から除外していない。ASan の条件も変えていない。
- 製品コードは無変更（Timer・quarantine/retire の意味・enqueue 失敗の扱いすべて不変）。
  `DeferredDeletionQueue` / `EpochDomain` / `SnapshotCoordinator` の挙動は変わらない。

## 4. 変更ファイル一覧

- `src/tests/AudioEngineHarness/V11EngineRetireProtectionTests.cpp`（+31 −2 行、1 ファイルのみ）

## 5. ビルド

- `cmake --build build --config Release --target AudioEngineHarness` → 成功（EXITCODE=0）。
- 全ターゲット `cmake --build build --config Release` → 成功（EXITCODE=0、759 ステップ）。
- 前提: MSVC 14.52 / MKL / IPP、`JuceHeader.h` を先に生成（既知の生成順問題を回避）。

## 6. ctest

最新 main `8aa03abb` に rebase 後:
```
ctest --test-dir build -C Release  ->  100% tests passed out of 79
```
他テストへの副作用なし。

## 7. ASan（本修正の主検証）

ローカルには RelWithDebInfo/ASan の構成が無いため、ASan は CI の実測に委ねた。
PR #299 の `RelWithDebInfo ASan (MSVC, /MD)`（run `46603455255` / job `142490168384`）で確認した。

```
71/79 Test #71: AudioEngineHarness ........................   Passed  193.50 sec
...
100% tests passed out of 79
AddressSanitizer レポート: 0 件
ASAN_OPTIONS=halt_on_error=1:abort_on_error=1:detect_leaks=0（既存設定・変更なし）
```

**A2-T1 を含む `AudioEngineHarness` が ASan で PASS した。** 修正前は同じ構成で
`[A2-T1] FAIL: funnel did not run (ring 0->0, epoch 4->5)` が出ていた。
ASan の条件は緩めていない（除外・時間延長・ASAN_OPTIONS の変更はいずれも無し）。

## 8. ISR Verification

製品コード（`src/audioengine` / `src/core`）を変更していないため、ISR の不変条件への影響はない。
- RT 経路に追加した処理は無い（テストのみ）。
- lock / malloc / delete を RT に追加していない。
- Publish 後 immutable、Retire は Epoch 経由、Observer の副作用なし、いずれも不変。
- Shutdown の Drain 順序も不変。

テスト側の変更がゲートに与える影響は、PR #299 の CI で確認した。`isr-verify`（standard tier）は
**SUCCESS**、失敗 0。`lint-audioengine` / `compliance-list-md` も SUCCESS である。

## 9. 検証（競合条件が成立しなくなったこと）

| 確認項目 | 結果 |
|---|---|
| target が Timer に消費されない | 専用 domain のため engine の `tryReclaim` / `m_coordinator.reclaim` の対象外 |
| enqueue が期待どおり | `ring 0->1`（3 回連続で同一） |
| ring/epoch が期待値 | `ring 0->1`, `epoch 1->2`（専用 domain の初期 epoch=1） |
| 意図しない quarantine 無し | `Q/E/T=0/0/0`（T10-c で確認、A2-T1 も同経路） |
| 終了時の所有権と寿命 | `harness.stop()` → `domain.drainAll()` の順で従来どおり |

### 実測（Release、プローブ有効、3 回連続）
```
[A2-T1] retire path allocations: 0 (probe active, funnel ring 0->1, epoch 1->2)
rc=0 / rc=0 / rc=0
```

### 干渉の排除（300 ms 待機プローブ、コミット前に除去）
```
[A2-T1] ... funnel ring 0->1, epoch 1->2
after 300ms: ring=1 epoch=2      ← 保持されたまま（修正前は ring=0 epoch=8）
```

### T10-c は不変
```
[T10-c] production provider (EpochDomain): ring 0 -> 1, epoch 4 -> 5, Q/E/T=0/0/0
[T10-c] production provider path: PASS (lock-free ring, no quarantine)
```
T10-c は engine 共有 domain のまま（`epoch 4->5` がその証拠）。変更していない。

### 変異試験（検出力の確認）
funnel 呼び出しを `if (false)` で無効化すると:
```
[A2-T1] FAIL: funnel did not run (ring 0->0, epoch 1->1)
rc=1
```
**assertion は今も実際に判定している**（テストを通すだけの変更ではない）。
この出力形状は元の CI 失敗（`ring 0->0, epoch 4->5`）と同型であり、
報告された症状が「funnel が標本窓で走らなかった」ことに由来することも裏づける。

## 10. PR とマージコミット / main HEAD

- PR: **#299** `test(isr): isolate the A2-T1 funnel measurement from the engine's reclaim loop`
  （https://github.com/lonewolf-jp/ConvoPeq/pull/299）
- base: main `8aa03abb`（#297 のマージ後）に rebase 済み。head `38030863`。
- CI（head `38030863`）: **20 チェックすべて SUCCESS、失敗 0**（`isr-verify` / `Windows MSVC / Release` /
  `RelWithDebInfo ASan (MSVC, /MD)` / `lint-audioengine` / `compliance-list-md` / CodeQL 4 言語 /
  TSan / authority 系）。mergeStateStatus = **CLEAN**。
- レビュー: Graphify「Looks safe to merge · Merge confidence 5/5、No issues reported」。
  CodeRabbit はインライン指摘 0（リポジトリのスター数が 10 未満のため自動レビュー対象外の仕様）。
- マージ: squash、**`1362a64957970ae46365523b3e88234515bb3c88`**
- マージ後 main HEAD: `1362a64957970ae46365523b3e88234515bb3c88`
- Issue #296: マージで **CLOSED**（自動）

## 11. 残存課題・リスク

- **A2-T1 が測らなくなったもの**: 「engine の回収と競合したときに funnel が正しく動くか」は
  本テストの対象外になった。T1 の主眼（enqueue 1 件・epoch 1 進・確保 0）は維持している。
  競合そのものを検証したくなった場合は、別テストとして明示的に設計する必要がある
  （暗黙に計測区間へ入る状態を残すべきではない）。
- **同型のリスクが他に残る**: engine 共有 domain を計測に使うテストは、同じ理由で
  断続的に落ち得る。今回は A2-T1 のみを修正した。T10-c は構造上窓が狭く、現時点で
  再現していないため変更していない（変更すると「本番 provider 経路」という主張が弱くなる）。
- **ASan の再現性**: ローカルに ASan 構成が無いため、ASan での反復確認は CI 依存である。
  1 回の SUCCESS は「その実行で再現しなかった」ことを示すにとどまる。
- **根本的な改善案（未実施）**: テスト専用の入口で engine の回収ドライバを止めれば、
  「本番と同じ domain のまま干渉だけ除く」形になる。ただし製品コードにテスト専用の
  制御を足すことになるため、本修正では採らなかった。
