# Issue #318 調査・修正報告 — v11_14 stress の ASan timing 依存

- 作業日時: 2026-12-14 14:00 (JST)
- 作業場所: `C:\VSC_Project\integ\ConvoPeq-issue318`（専用 worktree）
- ブランチ: `test/issue318-v11-asan-timing`
- 作業開始時の GitHub main: `b032f1ce976a2964bfaf366cb9ed7e126a8deb62`
- 開始 HEAD: `b032f1ce`（作業開始時点の main 先端）
- commit / push / PR 作成 / Issue 変更: 未実施（本報告で停止）
- 本版は Owner の追加修正指示（初回観測の成否を合格条件に組み込む）を反映した最終提出版である。

## 0. 結論

原因は**テスト側の timing 前提**である。製品側の処理遅延を示す証拠は得られなかった。

- `v11_14` の unprotected 検出は、`magic` を 2 回読む間の**実質 1〜2 サイクル**の窓に
  quarantine drain の deleter 実行が重なることを要求する。`std::this_thread::yield()` は
  Windows では `SwitchToThread` であり、別コアで動く writer に譲らないため窓を広げない。
- 実測の検出率は **1.0〜1.6 × 10⁻⁴ / read**（ASan、50,000 read で 5〜8 件）。
  0 件になる確率は Poisson 近似で 0.03〜0.7% 程度だが、CI ランナーの負荷で writer が
  遅くなるほど低下する。PR #314 ASan attempt 1 の失敗は
  `detector did not fire (reads=50000 timeout=0)` で、まさにこの裾である。
- 製品側は 50,000 quarantine / 50,000 deleter 実行 / resident 0 / allocations=freed で
  健全であり、drain の停滞やロック保持の異常は観測されなかった。
- 修正は、**保護なし経路の初回観測だけ**を bounded wait にして確定的にし、その成否を
  合格条件に組み込んだ。50,000 × 2 の反復数、従来の `detections > 0` / `== 0` /
  `enterFail == 0` / `reclaims > 0`、quarantine 残留・allocation 一致の条件は維持し、
  追加で `armFreedObserved == 1` を必須とした。
- 追加修正後は ASan 3/3 で PASS（det=5/7/7、`armFreedObserved=1`）。Release も PASS（det=32）。
  逆に bounded wait を意図的に 0 ms にした negative control では、後続で `detections=4` が
  発生しても `armFreedObserved=0` のため FAIL することを確認した。

## 1. 作業環境の確認

| 項目 | 値 |
|---|---|
| `git worktree list` | 既存 9 worktree（正本 `ConvoPeq` は `7171da21`、変更なし） |
| GitHub main | `b032f1ce`（`git ls-remote gh refs/heads/main`） |
| ローカル `origin` | `C:\VSC_Project\ConvoPeq` を指し、main は `4d476d5c`（GitHub と不一致） |
| 起点 | `gh/main` = `b032f1ce` を使用（`git fetch gh main`） |
| 新規 worktree | `C:\VSC_Project\integ\ConvoPeq-issue318` |
| ブランチ | `test/issue318-v11-asan-timing`（`gh/main` から作成） |
| 既存 worktree の変更 | なし |

注意: `origin` はローカル正本を指すため、その main は GitHub より古い。GitHub の先端は
`gh` remote で確認した。`origin/main` を起点にすると古い tree になるため採用していない。

## 2. 変更したファイル

| ファイル | 変更 |
|---|---|
| `src/tests/AudioEngineHarness/V11ReaderReacquireTests.cpp` | +157 / −4 |
| `doc/work113/20261214-1400_Issue318/report.md` | 本報告（untracked） |
| `doc/work113/20261214-1400_Issue318/evidence/*` | 計測ログ（`evidence/` は .gitignore 対象） |

製品コード（`src/audioengine`、`src/core` 等）は**変更していない**。
`git diff --name-only` の非テスト変更は 0 件。

## 3. 変更前のテスト構造と timing 上の問題

`v11RunStress(registeredBeforeClose, 50000)`:

- 保護なし（`registeredBeforeClose=false`）: reader 登録を閉じてから起動。guard は必ず失敗し、
  `enterFail` が 50,000 になる。writer は 50,000 回の exchange → quarantine → publish →
  drain を行う。drain は `minReaderEpoch` より古い entry の deleter を実行し、payload の
  `magic` を `kV11FreedMagic` に変える。
- reader は各反復で `world` を load し、`magic` を m1 → `yield()` → m2 の順に読む。
  m1 か m2 が valid でなければ `detections++`。
- 合格条件は unprotected の `detections > 0`。つまり「保護なし reader が解放済み marker を
  観測できる」ことの positive control を、確率的な競合に委ねている。
  最終版では、初回観測が bounded wait 内に成立したこと（`armFreedObserved == 1`）も必須条件に
  加えた。後続反復の検出は初回観測の失敗を救済しない。

問題は 2 点。

1. `yield()` は `SwitchToThread` で、同一プロセッサに実行可能なスレッドがある場合しか
   譲らない。16 論理 CPU 上で writer は別コアにいるため、m1→m2 の窓は実質 1〜2 サイクル。
2. reader は writer より 5〜6 倍速く 50,000 read を終える。writer の free は reader の
   観測中にしか検出されないため、窓の狭さがそのまま検出率の低さになる。

## 4. 第1段階: 計測（修正前）

計測は合格条件に使わない。反復数・合格条件は変更していない。
計測用に追加したのは、run 開始からの経過マイクロ秒、reader/writer の区間、overlap、
writer 完了前後の read 数、drain の deleter 実行回数、handshake 待ち、最終 drain 前の
quarantine resident である。

計測自体のオーバーヘッド: read ごとに atomic 1 回（writer 完了フラグ）と deleter ごとに
atomic 1 回を追加している。したがって下の数値は無計測時の実行特性と同一ではない。
それでも reader が writer より先に完走する傾向と、検出率が 10⁻⁴ 台であることは、
計測の有無に依存しない（修正前の CI 失敗も同じ傾向を示す）。

### 4.1 ASan 3 回（修正前）

| run | reads | det | enterFail | reclaims | freedByDeleter | reader span | writer span | overlap | readsBefore | timeout |
|---|---|---|---|---|---|---|---|---|---|---|
| asan_1 | 50,000 | **7** | 50,000 | 50,000 | 50,000 | 29,782 µs | 189,161 µs | 29,782 µs | 50,000 | 0 |
| asan_2 | 50,000 | **6** | 50,000 | 50,000 | 50,000 | 27,572 µs | 155,272 µs | 27,572 µs | 50,000 | 0 |
| asan_3 | 50,000 | **8** | 50,000 | 50,000 | 50,000 | 26,835 µs | 161,281 µs | 26,835 µs | 50,000 | 0 |

- 3/3 PASS。handshake は readyWait 165〜264 µs、startWait 7〜11 µs で、3 秒上限に対して十分。
- `freedByDeleter=50,000`、`qBeforeFinalDrain=0`、`alloc=freed=50,001`。
  quarantine の残留も allocation の不一致もない。
- **reader は writer より先に完走**し、overlap は reader の全区間。writer は reader 終了後も
  約 130〜160 ms 動き続ける。この間の free は観測されない。
- 検出率は 1.2〜1.6 × 10⁻⁴ / read。50,000 read で期待値 6〜8。

### 4.2 Release 1 回（修正前）

| run | reads | det | reader span | writer span | overlap | readsBefore |
|---|---|---|---|---|---|---|
| release_1 | 50,000 | 38 | 21,881 µs | 34,898 µs | 21,881 µs | 50,000 |

Release は writer が ASan より速く、reader との速度差が小さいため検出率が高い
（7.6 × 10⁻⁴ / read）。

### 4.3 PR #314 ASan attempt 1 の失敗（実ログ）

```
83/93 Test #83: AudioEngineHarness ........................***Failed  168.42 sec
v11_14: detector did not fire on the unprotected path (reads=50000 timeout=0)
99% tests passed, 1 tests failed out of 93
```

`reads=50000`、`timeout=0`。reader は完走しており、handshake でも allocation でもない。
**検出窓に free が 1 度も重ならなかった**という失敗である。

## 5. Reader / Writer の相対的な進行状況

ASan（修正前・修正後とも同じ傾向）:

- reader span: 26〜30 ms。writer span: 155〜189 ms。
- overlap は reader の全区間（reader の開始・終了が writer の区間内）。
- `readsAfterWriterDone=0`。つまり **reader が先に完走**し、writer だけが残る。
- 「writer が先に完走」「並行して進行」「重ならない」のいずれでもない。
  並行はしているが、reader の観測時間が writer の retire 処理の 15〜17% に限られる。

この進行状況そのものは失敗の直接原因ではない。検出率は「read 数 × 窓 ÷ writer の free 間隔」で
決まり、実測は 50,000 × (約 0.5 ns ÷ 約 3.5 µs) ≈ 7 と一致する。窓が狭いことが主因である。

## 6. 第2段階: 原因の切り分け

### A. テスト側（該当）

- 検出は `magic` の 2 回読みの間に deleter が走ることに依存する。窓は 1〜2 サイクル。
- `yield()` は別コアの writer に譲らないため、意図した「window を広げる」効果がない。
- 50,000 read あたり 6〜8 件で、0 件は確率的な裾。CI ランナーが遅いほど悪化する。
- 製品の drain は 50,000 回すべて deleter を実行しており、「free が来ない」のではない。

### B. 製品側（証拠なし）

- `freedByDeleter=50,000`、`reclaims=50,000`、`qResident=0`、`alloc=freed`。
- `enterFail` は保護なし経路で 50,000（設計どおり）、保護あり経路で 0。
- ASan 下でも writer の 1 反復は約 3〜3.6 µs で安定しており、ロック保持や再試行の異常を示す
  計測値はない。
- したがって製品欠陥とは断定しない。**製品コードは変更しない。**

## 7. 実施した修正

`v11RunStress` の reader に、**保護なし経路の初回観測だけ**の bounded wait を追加した。

```cpp
if (!armedFirstObservation && !registeredBeforeClose)
{
    const auto armBegin = std::chrono::steady_clock::now();
    const auto armDeadline = armBegin + std::chrono::milliseconds(1000);
    while (p->magic.load(std::memory_order_acquire) == kV11ValidMagic
           && std::chrono::steady_clock::now() < armDeadline)
    {
        std::this_thread::yield();
    }
    const bool freed = p->magic.load(std::memory_order_acquire) != kV11ValidMagic;
    ...
}
```

- reader が実際に保持している payload が、実 quarantine drain の deleter で
  `kV11FreedMagic` になるまで待つ。到達すればその後の m2 で FREED marker を観測する。
- 待ち時間は実測 1〜12 µs（writer の free 間隔と同程度）。1 秒で打ち切る。
  打ち切られた場合は `armFreedObserved=0` となり、最終版では明示的に FAIL する。
  後続反復で検出されても救済しない。
- 保護あり経路（`registeredBeforeClose=true`）は arm しない。`armWaitUs=-1`、
  `armFreedObserved=0`、`detections=0` を確認した。
- 反復数（50,000 × 2）、従来の合格条件、quarantine 残留・allocation 一致の条件は維持し、
  `armFreedObserved == 1` を追加の必須条件とした。

意味の維持: 検出は「保護なし reader が実 drain の FREED marker を観測する」という従来の
対象そのものである。変更したのは、その観測が 1〜2 サイクルの偶然に依存しないようにした点だけ。
初回以外の 49,999 回は従来どおり競合に任せており、stress の性質は保っている。

計測出力（`[V11_METRIC]`）自体は判定用にパースしない。ただし、その元になる
`armFreedObserved` と `armWaitUs` は結果構造体に保持し、合格条件と失敗ログに直接使う。

## 8. 修正後の検証

### 8.1 ビルド

| 構成 | 結果 |
|---|---|
| Release（`build-rel`、`AudioEngineHarness`） | 成功（exit 0） |
| RelWithDebInfo + ASan（`build-asan`、`AudioEngineHarness`） | 成功（exit 0） |

MKL/IPP は oneAPI 2026.2（`MKLROOT` / `IPPROOT` / `CMAKE_PREFIX_PATH`）で構成。
JuceHeader.h は `ConvoPeq_artefacts/JuceLibraryCode/JuceHeader.h` を先に生成した。

### 8.2 Release / ASan 実行（追加修正前）

以下は、bounded wait と計測だけを入れた時点の記録であり、最終合格条件とは区別する。

| run | 構成 | exit | det (unprotected) | det (protected) | armWaitUs | armFreedObserved |
|---|---|---|---|---|---|---|
| release_arm | Release | 0 | 25 | 0 | 1 | 1 |
| asan_arm_1 | ASan | 0 | 9 | 0 | 6 | 1 |
| asan_arm_2 | ASan | 0 | 10 | 0 | 12 | 1 |
| asan_arm_3 | ASan | 0 | 11 | 0 | 9 | 1 |

- ASan 3/3 PASS。`armFreedObserved=1` は、初回観測が実際の deleter 実行を観測したことの証拠。
- protected は全 run で `det=0`、`enterFail=0`、`reclaims=49,999〜50,000`、`qResident=0`、
  `alloc=freed`。
- handshake は readyWait 194〜271 µs、startWait 7〜20 µs。timeout なし。

参考（arm の計測を入れる前の修正版）: ASan det=8/5/12、Release det=13 で、いずれも PASS。
arm を入れても検出数は同水準で、下限だけが 1 に固定された。

### 8.3 追加修正後（初回観測を合格条件化）の実行結果

`checkV11StressConcurrency()`（`V11ReaderReacquireTests.cpp:1191` 付近）を次の条件に変更した。

```cpp
if (unprotected.detections <= 0 || unprotected.armFreedObserved != 1)
{
    std::printf("  v11_14: unprotected first observation failed"
                " (detections=%lld armFreedObserved=%d armWaitUs=%lld"
                " reads=%lld timeout=%d)\n", ...);
    return false;
}
```

bounded wait の上限（1,000 ms）は変更していない。初回観測が期限内に成立しなかった場合は、
後続反復で検出されても FAIL する。

| run | 構成 | exit | det | enterFail | reclaims | freedByDeleter | armWaitUs | armFreedObserved | protected det / enterFail / reclaims |
|---|---|---|---|---|---|---|---|---|---|
| release_final | Release | 0 | 32 | 50,000 | 50,000 | 50,000 | 2 | 1 | 0 / 0 / 50,000 |
| asan_final_1 | ASan | 0 | 5 | 50,000 | 50,000 | 50,000 | 7 | 1 | 0 / 0 / 50,000 |
| asan_final_2 | ASan | 0 | 7 | 50,000 | 50,000 | 50,000 | 6 | 1 | 0 / 0 / 50,000 |
| asan_final_3 | ASan | 0 | 7 | 50,000 | 50,000 | 50,000 | 7 | 1 | 0 / 0 / 50,000 |

- 全 run で `qResident=0`、`qBeforeFinalDrain=0`、`alloc=50,001`、`freed=50,001`。
- handshake は readyWait 79〜374 µs、startWait 1〜16 µs。timeout なし。
- 実行時間は Release 129.9 秒、ASan 191.8 / 193.7 / 222.6 秒。

### 8.4 Negative control（初回観測失敗で FAIL すること）

追加修正の意味を、bounded wait の期限を一時的に 0 ms に変更して ASan で確認した。

```text
[V11_METRIC] unprotected reads=50000 det=4 ... armWaitUs=0 armFreedObserved=0
v11_14: unprotected first observation failed (detections=4 armFreedObserved=0 armWaitUs=0 reads=50000 timeout=0)
FAIL: checkV11StressConcurrency
[RUNNER] exit=1
```

後続反復で `detections=4` が発生しても、初回観測の失敗により FAIL する。
確認後、期限は 1,000 ms に戻し、ASan を再ビルドした（最終差分に一時変更は含まれない）。

## 9. 品質ゲート

| ゲート | 結果 |
|---|---|
| `check-audioengine-lint.ps1` | PASS（LINT-AE-001/002/003/005/006/007/008/009/010/011/012/013/014） |
| `check-src-atomic-dotcall.ps1` | PASS（336 files scanned） |
| `isr-verify-c1-c15-minimal.ps1` | PASS（manual checks pending=0） |
| `git diff --check` | PASS |

## 10. 未実施項目と残存リスク

- ASan は修正後 3 回のみ。統計的な再現率の評価には回数が足りない。ただし初回観測は
  構成的に確定しており、残り 49,999 回の検出有無は合否に影響しない。
  なお、原因の結論は 3 回の結果だけに依拠していない。窓が 1〜2 サイクルであること、
  `SwitchToThread` が別コアに譲らないこと、det/read が 10⁻⁴ 台で一致すること、
  attempt 1 の失敗ログ（reads=50000, timeout=0）が同じ機構を指している。
- arm の 1 秒上限は変更していない。実測の初回観測は 2〜12 µs で上限には十分余裕があるが、
  期限内に成立しなかった場合は最終版では PASS させず、明示的に FAIL させる。
  失敗ログには `detections`、`armFreedObserved`、`armWaitUs`、`reads` を残す。
- 本修正は「検出の確率」を上げるのではなく、**初回の観測を確定**させる。stress 中の自然な
  検出頻度は従来と同水準（5〜12 件）で、これは引き続き確率的である。
- CI（GitHub Actions）での本修正の実行は未実施・未確認。PR 作成後に確認が必要。
- TSan は未実施。未実施を PASS とは扱わない。
- 全 93 テストの CTest は未実施（`AudioEngineHarness` 単体のみ実行）。
- 製品側の変更は行っていない。M1 の sample count / threshold / warmup / decision condition は
  変更していない。
- `reclaims` は「drain による quarantine resident の減少数」であり、物理 delete ではない。
  `V11Ledger::freeAll()`（alloc=freed=50,001）と区別して記録した。

## 11. 差分とログ

- 差分: `git diff` は `src/tests/AudioEngineHarness/V11ReaderReacquireTests.cpp` の +157 / −4 のみ。
  製品コードの変更なし。一時的な negative control 変更は復元済みで、最終差分に含まれない。
- ログ（ローカル、`evidence/` は .gitignore 対象）:
  - `evidence/asan_1.log`〜`asan_3.log`（修正前 ASan 3 回）
  - `evidence/release_1.log`（修正前 Release）
  - `evidence/asan_arm_1.log`〜`asan_arm_3.log`（合格条件化前 ASan 3 回）
  - `evidence/release_arm.log`（合格条件化前 Release）
  - `evidence/asan_final_1.log`〜`asan_final_3.log`（最終版 ASan 3 回）
  - `evidence/release_final.log`（最終版 Release）
  - `evidence/asan_negative_arm_timeout.log`（negative control、exit 1）
  - `evidence/metrics_all.txt`、`evidence/ci_attempt1_v11_failure.txt`
  - `evidence/issue318.diff`、`evidence/gate_final_*.log`、`evidence/build_summary.txt`

## 12. 判定

- 原因: **テスト側**（検出窓が 1〜2 サイクルで、`yield` が広げない）。
- 製品側: **異常の証拠なし**（変更しない）。
- 受入: 最終版で ASan 3/3 PASS（`armFreedObserved=1` を必須条件化）。
  初回観測を失敗させた negative control では、後続検出があっても FAIL することを確認した。
- 未実施: TSan、全 93 テストの CTest、GitHub Actions CI は未実施・未確認であり、PASS とは扱わない。
- 次: Owner の最終確認後、commit / push / PR の指示を待つ。本報告では停止する。
