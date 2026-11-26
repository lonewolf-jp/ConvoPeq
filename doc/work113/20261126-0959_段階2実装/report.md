# 段階2 closure evidence 実測化の実装

- 作成: 2026-11-26 09:59
- 作業ツリー: `C:\VSC_Project\integ\ConvoPeq`
- branch: `impl/per-entry-20261125`
- HEAD: `0752b808fa41341c4e2a10a8be547484a6881a53`
- 設計: `doc/work113/20261126-0905_b案設計v3r510/report.md`（v3 r5.10・最終承認済み）

## 1. 概要

段階2（`evidence/closure_graph.json` の実測化）を設計 v3 r5.10 の全範囲で実装した。
publish 成功後の immutable World から descriptor を構築し、MessageThread / shutdown で flush する。
書き込み・placeholder・鮮度判定は新設の `ClosureArtifactStore` が単独で所有し、walker から
ファイル書き込み API を削除した。これにより precheck（publish 前）から artifact を書く経路は無くなった。

## 2. 変更したファイル

| ファイル | 種別 | 内容 |
| --- | --- | --- |
| `src/audioengine/ISRClosure.h` / `.cpp` | 変更（追加） | 5 状態の enum、`ClosureValidationResult`、上限定数、`validateClosureGraphNoAlloc`（確保なし・反復 DFS） |
| `src/audioengine/ISRClosureArtifactStore.h` / `.cpp` | 新規 | slot テーブル（同一 path は既存 slot）、G1 / G2、tmp + 検証 + rename、placeholder、snapshot |
| `src/audioengine/ISREvidenceRunIdentity.h` / `.cpp` | 新規 | processToken / runId / scope / runToken / ticket / nowNs |
| `src/audioengine/ISRClosureGraphWalker.h` / `.cpp` | 変更 | `emitClosureArtifact` を削除、`validateGraph` を検証のみに、`renderClosureArtifact` を追加 |
| `src/audioengine/ISREvidenceExporter.h` / `.cpp` | 変更 | `artifactRoot()` を公開、root 引数、closure を snapshot 経由に |
| `src/audioengine/WorldLifecycleAudit.h` / `.cpp` | 変更 | `emitSnapshot` / `tryDumpPeriodic` が root を受け取る |
| `src/audioengine/AudioEngine.h` | 変更 | pending / inFlight / guard / gate / slot / カウンタ / root、seam |
| `src/audioengine/AudioEngine.Commit.cpp` | 変更 | 登録（emit の前）、descriptor 構築（末尾）、flush、root 切替、write 補助 |
| `src/audioengine/AudioEngine.Timer.cpp` | 変更 | flush を emit の前、health 経路の dump を root 指定 |
| `src/audioengine/AudioEngine.Processing.ReleaseResources.cpp` | 変更 | 238 の直後に force flush |
| `src/audioengine/AudioEngine.CtorDtor.cpp` | 変更 | 199 の直後に force flush、root の初期化 |
| `src/tests/AudioEngineHarness/ClosureEvidenceTests.cpp` | 新規 | T1〜T21（pure 4 種は既定スイート、他は `--closure-evidence`） |
| `src/tests/AudioEngineHarness/PublishPipelineIntegrationTests.cpp` | 変更 | `--closure-evidence` 分岐、pure テストの呼出し |
| `src/tests/ISREvidenceExporterTests.cpp` | 変更 | T2c / T5c / T7b〜T7e / T12a / T16 / T17 / T20 / T21b |
| `CMakeLists.txt` | 変更 | 新規 2 ソース、テストソース、テスト用マクロ |

コミット対象は 16 ファイル（`CMakeLists.txt`、`src/audioengine` 13、`src/tests` 2。+1985 / −148）と
新規 5 ファイル（実装 4・テスト 1）。作業ツリー全体では `AGENTS.md` を含む 17 ファイル（+2012 / −148）だが、
`AGENTS.md` はローカル環境固有の変更を含むためコミット対象から除外する（§9.1）。

## 3. 実装の要点

- **precheck からの書き込み除去**: `ClosureGraphWalker::validateGraph` は検証だけを行い、
  `emitClosureArtifact` を削除した。`git grep emitClosureArtifact -- src` は 0 行。
- **登録と構築の分離**: `noteClosurePublishBeginNonRt`（ticket 採番 + `latestIssued` の CAS max、
  emit より前）と `noteClosureEvidenceDescriptorNonRt`（descriptor 構築 + pending 格納、関数末尾）。
  publish callback 内で I/O をしない。
- **flush**: `flushClosureEvidenceNonRt`（guard 取得 → `flushClosureEvidenceLocked`）。
  Timer は `flush → emit` の順、`releaseResources` と `~AudioEngine` は force flush。
  1 秒間引きは pending を保持したまま行う。
- **G1 / G2**: `lastWritten`（巻き戻し防止）と `latestIssued`（最新登録 publish の証跡）を分ける。
  manifest の closure 行は `publishTicket == latestIssued` を含む鮮度判定の結果を使う。
- **Store**: 固定長 64 slot、同一正規化 path は既存 slot（`latestIssued` / `lastWritten` /
  `slotCount_` を変えない）、tmp は呼出しローカル、`writeMeasured` /
  `inspectAndEnsurePlaceholder` は `noexcept`。
- **evidence root**: Engine の `evidenceRoot_` が唯一の所有者。`EvidenceRootGate` が emit と
  publish 証跡登録を数え、切替は「guard → gate 閉 → drain → 旧 root へ flush → 空確認 →
  ローカル構築 + slot 登録 → swap → open」の順。`open()` は失敗を返すだけで、計上は呼出し側。
- **validator**: 上限（node 8 / edge pair 16）を超えた入力は `TooMany*` / `TooLarge` として
  「検査していない」ことを表し、invalid と偽って書かない。

### 3.1 実装承認時の必須条件 5 点への適合

| 条件 | 実装 | 検証 |
| --- | --- | --- |
| `open()` 自身は計上せず、呼出し側で 1 回 | `EvidenceRootGate::open()` は `closing_` を戻すだけで、どのカウンタにも触れない（`AudioEngine.h:4159`〜`4178`）。計上は呼出し側の `bumpGateFailure()` 1 回だけ（`AudioEngine.Commit.cpp:1088`〜`1092`） | T21l(a) で `gateFailure` が +1 のまま、回復後も増えないことを確認 |
| 差し替え前の失敗と gate 再開失敗を独立 | `rootSwitchFailure` は差し替え側の 6 経路（`1022` / `1033` / `1043` / `1052` / `1069` / `1076`）だけ、`gateFailure` + `reopenFailure` は再開失敗（`1090` / `1091`）だけ。slot 容量超過は `slotExhausted`（`1075`）を追加計上 | T21l(c) が両系統を同時に注入し、`rootSwitchFailure` / `gateFailure` / `reopenFailure` がそれぞれ +1 になることを確認 |
| `valid()` は差し替えと再開の両方を要求 | `active_ && swapped_ && reopened_`（`ClosureEvidenceTests.cpp:251`）。`reopened_` は `reopenFailureCount` が増えなかったことで判定 | T21l(b) で `swapped()==true` / `reopened()==false` / `valid()==false` を確認 |
| T21l(c) の同時失敗注入と回復 | `failNextRegisterPath` と `failNextGateOpen` を同時に注入し、root / path / slot が不変・gate が閉のままを確認した後に再試行して回復（`ClosureEvidenceTests.cpp:1969`〜`1997`） | 326 チェック中で PASS |
| M4 の増分 p99 < 20 µs を必須条件 | テストが `enabledP99 - disabledP99 < 20.0` を assert（`ClosureEvidenceTests.cpp:1048`） | Debug 18.80 / 4.80 / 4.80 µs、Release 0.40 / 0.20 µs で合格 |

## 4. 設計からの逸脱・実装時に判明した点

| # | 内容 | 対応 |
| --- | --- | --- |
| D-1 | `tryDumpPeriodic` の呼出し元は 1 か所ではなく 2 か所（`Commit.cpp` の tick と `Timer.cpp:1925` の health 強制ダンプ） | 両方 root 引数化。health 経路は gate を保持して `evidenceRoot_` を読む |
| D-2 | `world_lifecycle_audit.json` は 60 秒間引きのため、tick 2 回では T21 の 6 経路が揃わない | テスト専用 seam `dumpWorldLifecycleAuditForTest()` を追加（本番の間引きは不変） |
| D-3 | precheck の closure 構築を `buildClosureDescriptorFromWorld` へ抽出（設計は builder 共有を前提） | precheck の意味・順序・拒否条件は不変。T2b で builder の独立期待値を固定 |
| D-4 | 設計表の seam に加えて、`notePublishBeginForTest` / `notePublishDescriptorForTest` / `latestIssuedTicketForTest` / `gateActiveCountForTest` / `gateNoteInFlightForTest` / `lastIssuedEvidenceTicket` を追加 | すべてテスト専用。`latestIssuedTicketForTest` は `CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS` の内側だけ |
| D-5 | T2b は「Engine の builder」を呼ぶため `--closure-evidence` に置いた（設計は既定スイート） | 既定スイートには T6b / T6c / T15 / T18 を置いた |
| D-6 | T3b（admission 拒否）の配置 | `T21h` が slot テーブル（64）を埋めるため、T3b を T21h より前に実行する。T3b は自前の harness を使い、`closeAdmission()` 後に publish が受理されず pending も残らないことを確認する |
| D-7 | 性能測定の合否 | M4 / M8 / M1 / M2 を assert し、M3 / M5 / M6 は実測値の記録に留めた。Debug では M3（4.4〜12.5 µs）が参考目標の上下に振れ、M5（4.02〜8.63 ms）は Release でも 3.74〜10.53 ms で目標を満たさない（Owner Waive 承認済み）。M7 は計測用の seam が無く未測定 |
| D-8 | 設計 T3b の (b)（`sequenceId=0` の intent）が未実装だった | `RuntimeState::createForBuilder` で World を組み、`sequenceId` だけ 0 にして facade に渡す。admission を閉じる前に実行し、`trySubmitImpl` の `seqId == 0` 拒否で publish されないこと、pending と artifact が変化しないことを確認（admission 拒否と原因を混同しない） |
| D-9 | harness の `start()` が idle publish を作り、最初の `setEvidenceRootForTest` がその pending を既定 root（`current_path()/evidence`）へ flush していた（従来は実行全体を一時 cwd に変更して回避していた） | cwd は変更しない（設計 §13.5）。各 harness は `start()` の前に `setEvidenceRootForTest` で test root を設定し、start 直後の pending は `flushNowForTest(true)` で test root へ drain する。T21h は先に temp root を設定してから slot を埋める。実行前後で cwd と `evidence/closure_graph.json` の mtime・内容を比較する |
| D-10 | M6 の測定が設計 §15.3 と一致していなかった（全 tick を p99 の母数にしていた） | テスト専用 seam `resetTimerFlushThrottleForTest()` を追加して 1 秒間引きを解除し、**flush が実際に走った tick だけ**を母数にした。pending ありの脚は 100/100 tick で flush が走ることを検査 |
| D-11 | 設計書の呼出し経路・静的件数が実装と食い違っていた | 設計 §11.5.3 に「実装時の訂正」を追記（`tryDumpPeriodic` の呼出しは 2 か所 = tick と health）。§14.4 の S19 も実装値（`enterPublish` 5 行 = 定義 1・呼出し 2・コメント 2）へ訂正 |
| D-12 | Release の `--closure-evidence` が manifest の `artifactDetail` 不在で 9 件失敗していた | `artifactDetail` を読む T12b / T12c / T13 / T14 / T19 だけ、既存の `setForceEvidenceEmission(true)`（live 検証と同じ強制証跡モード）を RAII で有効にする。Release の通常動作は `minimalEvidence` のまま。強制モードの外で minimal であることをテストで検査する |

## 5. テスト結果

### 5.1 ビルド（Debug / MSVC 14.52）

| ターゲット | 結果 |
| --- | --- |
| `ConvoPeq` | 成功（エラー 0） |
| `AudioEngineHarness` | 成功 |
| `ISREvidenceExporterTests` | 成功 |
| `AsioBlacklistSetupTests` / `RetirePerEntryRecorderTests` / `RetirePerEntryPublishEpochTests` | 成功（ctest の未ビルド分を追加ビルド） |

### 5.2 closure evidence（`AudioEngineHarness --closure-evidence`）

- 336 チェックすべて OK（FAIL 0、終了コード 0）。T3a / T3b(a)(b) / M1〜M3 / M5 / M6 の追加後も
  複数回実行して同じ結果になった。cwd を変更せず、リポジトリの `evidence/` を書き換えないことも
  毎回検査している。
- 主な確認:
  - T2 / T2b / T3c: descriptor の内容（node / edge / closureId / 7 属性）と builder の独立期待値。
  - T3a: precheck 拒否では pending も artifact も変化しない。
  - T3b(a): admission を閉じると publish は受理されず（`Success` 以外）、pending も残らない。
  - T3b(b): `sequenceId=0` の World は admission が開いていても facade で拒否され、
    pending も artifact も変化しない。
  - T4: 世代の更新と G1（古い ticket は書かない）。
  - T6 / T7: invalid descriptor の出力、置換失敗時の pending 復元・tmp 残存なし。
  - T11 / T12b / T12c / T13 / T19: 複数 root、過渡状態の `publish_ticket_mismatch`、scope の stale、
    登録が emit より前であること。
  - T21 / T21c〜T21l: 6 経路の root 隔離、ネスト拒否、fail-closed、emit/publish 中の切替、
    slot 維持、open 失敗、slot 容量超過。
  - cwd 不変: 実行前後の `std::filesystem::current_path()` が一致（`cwd is unchanged`）。
  - repository evidence: `evidence/closure_graph.json` の mtime と内容（全文比較）が実行前後で一致。
  - manifest 構成: Debug は `artifactDetail` を持ち、Release は強制モードの外で
    `minimalEvidence: true` かつ `artifactDetail` なし。
  - T5a / T5b: `releaseResources` と dtor の force flush。
  - T14: Timer の flush → emit の順（1 秒間引きで 2 回目は書かない）。
- T8（flush 全体・Debug）: p50 = 3.00〜5.00 ms、p99 = 4.19〜10.10 ms（n=200、複数回の実測。
  実行ごとの差が大きく、同一バイナリでも p99 が 2 倍以上動く）。
- M1（descriptor builder・Debug）: p50 = 1.8〜1.9 µs、p99 = 3.4〜3.8 µs（10,000 回、目標 10 µs 未満）。
- M2（no-alloc validator・Debug）: p50 = 0.10 µs、p99 = 0.20〜0.30 µs（10,000 回、参考目標 2 µs 未満）。
- M3（pending の格納・Debug）: p50 = 1.9〜2.0 µs、p99 = 4.4〜12.5 µs（10,000 回）。参考目標の 5 µs を
  Debug では超える。mutex の取得と `PayloadClosureDescriptor` の移動を含むため、実装の欠陥ではなく
  Debug の実行速度に由来する値と判断した（Release では 0.2〜0.3 µs。注記のみで合否にはしていない）。
- M4（publish 証跡の増分・Debug・**実装受け入れの必須条件**）: 6 回の実測で増分 p99 は
  **2.90〜18.80 µs**（最悪 18.80）。disabled の p99 は 0.10〜0.20 µs。
  すべて 20 µs 未満で合格。ただし最悪値 18.80 µs の余裕は約 1.2 µs しかなく、Debug の
  測定ぶれを考えると余裕は小さい。平均の差は約 2.7〜3.0 µs 対 0.02〜0.09 µs（各 200 回）。
- M5（flush 全体・Debug・n=1,000）: p50 = 2.8〜5.7 ms、p99 = 4.02〜8.63 ms。§15.2 の前提条件は
  1,000 回すべて成立（`writeSuccess` が毎回 +1、artifact の `publishTicket` と `closureId` が一致、
  前回と内容が異なる）。目標の 2 ms は満たさない（Release も同じ。§5.5）。T8 と同じ I/O 経路の値であり、
  注記のみで合否にはしていない。
- M6（`timerCallback` 全体・Debug・各 100 tick）: 設計 §15.3 に合わせ、1 秒間引きを解除して
  **flush が実際に走った tick だけ**を母数にした（pending ありの脚は 100/100 tick で flush）。
  最新の実測は pending なし p50 = 31.92 ms / p99 = 57.83 ms、pending あり p50 = 36.38 ms /
  p99 = 49.10 ms。差は p99 で −8.72 ms、p50 で +4.46 ms だった。p99 は tick 自身の尾部
  （retire 回収など）のばらつきに支配されて負になり、flush の増分を読めない。p50 の差は
  M5 の flush と同程度で整合する。**p99 増分は判断不能**として記録する。
- M8（gate の 1 サイクル・Debug）: p50 = 0.10 µs、p99 = 0.20〜0.30 µs（10,000 回、目標 1 µs 未満）。

### 5.3 exporter（`ISREvidenceExporterTests`）

- 57 チェックすべて PASS（終了コード 0）。対象は A-1〜A-7、T2c、T5c、T7b〜T7e、T12a、T16、
  T17、T20、T21b。Release の同じテストも 57/57 PASS（終了コード 0）。

### 5.4 ctest（Debug）

- **70/71 PASS**（256.6 秒）。失敗は `RetirePerEntryPublishEpochTests` の 1 件だけで、
  0xC00000FD（stack overflow）。`src/tests/RetirePerEntryPublishEpochTests.cpp:95` が
  `EpochDomain`（約 230 KB）をスタックに置く既存の構成要因であり、本変更の前後で同じ
  （AGENTS.md の既知の Debug 構成の失敗と同じ種類）。ロジック不良ではない。
- 既定スイートの `AudioEngineHarness`（pure テスト T6b / T6c / T15 / T18 を含む）は PASS。
- 初回の ctest では 3 件が `Not Run`（未ビルドのターゲット）だったため、当該 3 ターゲットを
  追加ビルドしてから再実行した。
- 最終ソースで ctest を再実行した。`AudioEngineHarness` は 3 回目（アイドル状態・単独）と
  最終確認（単独）に PASS（193.35 秒 / 193.10 秒、1/1、終了コード 0）。
  `ISREvidenceExporterTests` は単独で PASS（6.37 秒、1/1、終了コード 0）。
  失敗は 2 回あり、1 回目はビルド同時実行中の `STG-6-D1`、2 回目は `checkV11Concurrency`。
  どちらも負荷・確率依存のテストで、アイドル状態の単独実行では再現しなかった。無条件に
  既知問題として除外はせず、実行条件（同時ビルドの有無）と再現しなかった事実を記録する。
  既定スイートは `--closure-evidence` の追加テストの影響を受けない。

### 5.5 Release ビルド（MSVC 14.52・同一 `build` ツリー）

| ターゲット | 結果 |
| --- | --- |
| `AudioEngineHarness`（Release） | 成功（192 ステップ、エラー 0、警告は既存の C4834 のみ） |
| `ISREvidenceExporterTests`（Release） | 成功・全チェック PASS（`=== ALL TESTS PASSED ===`、終了コード 0） |

- Release の `--closure-evidence` は **336 OK / 0 FAIL（終了コード 0）**。`artifactDetail` を読む
  T12b / T12c / T13 / T14 / T19 だけ、既存の強制証跡モード（`setForceEvidenceEmission(true)`）を
  RAII で有効にしている。強制モードの外では `minimalEvidence: true` かつ `artifactDetail` なしで
  あることを同じ実行で検査する（`Release keeps minimalEvidence outside forced tests` /
  `Release minimal manifest has no artifactDetail`）。
- Release の測定値（複数回の実行から取得。M6 は測定方法の修正後だけを使う）:

| # | Debug | Release |
| --- | --- | --- |
| M1 builder p99 | 3.4〜3.8 µs | 0.1〜0.2 µs |
| M2 validator p99 | 0.2〜0.3 µs | 0.1 µs |
| M3 pending 格納 p99 | 4.4〜12.5 µs | 0.2〜0.3 µs（参考目標 5 µs を満たす） |
| M4 増分 p99 | 2.90〜18.80 µs | **0.10 / 0.20 / 0.40 µs** |
| M5 flush p99 | 4.02〜8.63 ms | 3.74〜10.53 ms |
| M6 増分 p99 | −8.72 ms（母数 100/100、p50 +4.46） | **+6.36 ms**（p99 13.09→19.45、p50 +2.57）／ −0.36 ms（p99 29.45→29.09、p50 +5.81）／+3.13 ms（p99 27.84→30.97、p50 +5.26）。母数はいずれも 100/100 |
| M8 gate p99 | 0.20〜0.30 µs | 0.10 µs |

- M6 は測定方法を設計 §15.3 に合わせた後の値である（それ以前の実行は全 tick を母数にしていた
  ため比較に使わない）。Release は修正前の記録値が p99 13.09 → 19.45 ms（増分 +6.36）、
  p50 8.95 → 11.52 ms（+2.57）。今回の再測は p99 29.45 → 29.09 ms（増分 −0.36）、
  p50 14.39 → 20.20 ms（+5.81）。p99 は実行環境のばらつきが大きく、増分は安定しない。
  **目標 3 ms は満たしていない（または判定不能）**。**Owner Waive 承認済み（2026-11-26）**。
  承認条件は次のとおり。
  - M5 / M6 は MessageThread 上の非 RT 経路の測定であり、RT callback の処理時間を測ったものではない。
  - RT callback へ直接同期ファイル I/O を持ち込んでいないこと、必須条件 M4 が合格していること
    （Debug 最悪 18.80 µs、Release 0.10〜0.40 µs）を受容判断の材料とする。
  - MessageThread 上の同期 I/O による UI 応答性・MessageThread 滞留の残余リスクは認識したうえで
    受容する。将来、UI 応答性や MessageThread 滞留に問題が確認された場合は M5 / M6 を再評価する。
  - この Waive は目標未達を免除する判断であり、実測値を合格値へ変更しない。原因（ファイルシステム、
    ウイルス対策など）は未検証であり、断定しない。
- 最新の再測は p99 27.84 → 30.97 ms（増分 +3.13）、p50 14.19 → 19.45 ms（+5.26）だった。
- M3 が Release で 0.2〜0.3 µs になることから、Debug の 4〜12 µs は Debug 実行の速度に由来すると
  確認できた。M5 は Release でも p50 2.74〜5.38 ms / p99 3.74〜10.53 ms で、目標の 2 ms を超える。
  1 KB の書き込み・読み戻し・rename の実時間が支配している。原因の切り分け（ファイルシステム、
  ウイルス対策の走査など）は未実施であり、特定の要因を主因と断定しない。設計 §15.1 の目標値は
  満たしていない。M5 / M6 は MessageThread 上の経路の測定であり、RT スレッドの処理時間は
  本測定の対象外である（RT への影響を測った値ではない）。
- Release でも実行前後でリポジトリの `evidence/closure_graph.json` は変化しなかった
  （「repository evidence is not modified by this run」が PASS）。
- 必須条件の M4 は Debug で判定し、Release でも再測した。どちらも 20 µs 未満である。

## 6. 静的検証

| # | 検査 | 結果 |
| --- | --- | --- |
| S1 | `flushClosureEvidenceNonRt` の出現 | 6 行（設計どおり） |
| S2 | `emitEvidenceTickNonRt` のファイル別件数 | `AudioEngine.h` のみ +1（`emitEvidenceNowForTest` の inline seam）。他は設計の基準値と一致 |
| S3 | `emitClosureArtifact` | 0 行 |
| S5 | `lastWrittenSequence_` / `lastTicketByPath_` | 0 行 |
| S8 | 旧 root 上書き API | 0 行 |
| S9 | `tmpPathForCleanup_` | 0 行 |
| S15 | `current_path`（`Commit.cpp` / `WorldLifecycleAudit.cpp`） | 0 行（`ISREvidenceExporter.cpp` の `artifactRoot()` 1 か所だけ） |
| S16 | `emitEvidenceTickNonRt` 内の `current_path` | 0 行（`evidenceRoot_` をメンバ参照） |
| S17 | 対象外の `current_path` | 12 行（`src` 全体の 18 行から、`ISREvidenceExporter.cpp` の 1 行・コメント 2 行・テスト 3 行を除いた数。設計の基準値と同じ） |
| S18 / S19 | `evidenceRootGate_` / `noteBegin` | `noteBegin` 0 行。gate の呼出しは設計の関数のみ |
| S20 | `evidenceRoot_ =` / `evidenceRoot_.swap` | 構築時 1 / `swap` 1 |
| S21 | `evidenceRootGate_.open` | 差し替えの最後の 1 回だけ |
| S22 | `swapped_ && reopened_` | 1（テスト側の `valid()`。`src/tests` は未追跡のため `git grep` では 0 に見える） |

- `check-src-atomic-dotcall.ps1`: **81 件（実装前と同数）**。新規コードは `convo::*Atomic` のみ。
- cwd 変更 API の不在: `ClosureEvidenceTests.cpp` の `current_path` は 5 行すべて読み取り
  （既定 root の参照と実行前後の比較）。`current_path(<path>)` で設定する行は 0。
- `isr-verify-partial-semantic-update-prohibition.ps1` / `isr-verify-semantic-validity.ps1`:
  `runPublicationPrecheckNonRt` の本体抽出は **HEAD でも失敗する既存の WARN**（deferred）。実装前後で同じ。
- `isr-verify-runtime-admission.ps1`: 既存の WARN のみ。
- `isr-verify-publication-atomicity.ps1`: PASS。
- `isr-verify-runtime-world-identity.ps1`: PASS。
- T9（既存 verifier を生成 artifact に適用）: verifier ごとに検証対象が違うため、2 本を別々に実行した。
  - `isr-verify-v3.ps1` → `evidence/closure_graph.json`（`provenance=runtime` / `status=valid` /
    `nodeCount=1` / `edgeCount=0` / `descriptorCoverageComplete=true` /
    `externalMutableDependencies=0`）を検証し PASS（終了コード 0）。
  - `isr-verify-v10.ps1` → `evidence/runtime_budget_report.json`（schema `runtime_budget_report_v1`、
    `artifactTotalBytes=18598`）を検証し PASS（終了コード 0）。
  - **v10 は closure_graph を検証しない**（`isr-verify-v10.ps1` は `-ArtifactName
    "runtime_budget_report.json"` を固定）。検証条件・閾値は変更していない。

## 7. 未実施・残余

| 項目 | 状態 |
| --- | --- |
| M4（publish の増分 p99 < 20 µs） | **Debug 2.90〜18.80 µs、Release 0.10〜0.40 µs（合格）**。各 200 回。Debug 最悪値の余裕は約 1.2 µs |
| M8（gate p99 < 1 µs） | **Debug 0.20〜0.30 µs / Release 0.10 µs（合格）**。10,000 回 |
| M1（builder p99 < 10 µs） | **Debug 3.4〜3.8 µs / Release 0.1〜0.2 µs（合格）**。10,000 回 |
| M2（validator p99 < 2 µs） | **Debug 0.20〜0.30 µs / Release 0.10 µs（合格）**。10,000 回 |
| M3（pending 格納 p99 < 5 µs・参考） | Debug 4.4〜12.5 µs / Release 0.2〜0.3 µs。Debug は実行により参考目標の上下に振れる（合否条件ではない） |
| M5（flush p99 < 2 ms） | Debug 4.02〜8.63 ms / Release 3.74〜10.53 ms。**目標を満たさない。Owner Waive 承認済み（2026-11-26）**。実測値は合格へ変更しない。前提条件は 1,000/1,000 成立 |
| M6（timerCallback の増分 p99 < 3 ms） | **目標を満たさない／判定不能。Owner Waive 承認済み（2026-11-26）**。Release は記録値 +6.36 ms（p99 13.09→19.45）、再測 −0.36 ms（p99 29.45→29.09）、最新再測 +3.13 ms（p99 27.84→30.97）。p50 増分は +2.57〜+5.81 ms。Debug は −8.72 ms。母数は flush 実行 tick 100/100（設計 §15.3 の方式） |
| M7（dtor の flush < 5 ms） | 未測定。dtor の flush 区間だけを計時する seam が無く、5 回の Engine 生成破棄は harness の起動コストが大きい。同じ書き込み経路は M5 で p99 4.02〜8.63 ms（Release 3.74〜10.53 ms）を実測している |
| T3b（admission 拒否） | 実装済み・PASS。(a) admission 閉鎖、(b) `sequenceId=0` の 2 経路 |
| Release ビルド | 成功。`--closure-evidence` は **336 OK / 0 FAIL / 終了コード 0** |
| cwd 不変 | Debug / Release とも PASS（実行前後の `current_path()` 比較）。cwd を設定するコードは無い |
| リポジトリ `evidence/` の保護 | Debug / Release とも mtime と内容（全文比較）が不変 |
| Release minimal evidence | 強制モードの外で `minimalEvidence: true` / `artifactDetail` なしを確認（Debug / Release の manifest 構成チェック） |
| TSan | MSVC では不可（既知） |
| `RetirePerEntryPublishEpochTests`（Debug） | 0xC00000FD（stack overflow）。`EpochDomain` をスタックに置く既存の構成要因（`src/tests/RetirePerEntryPublishEpochTests.cpp:95`）で、本変更とは無関係 |

## 8. 再現手順

```
build.bat Debug msvc            # または既存 build/ で cmake --build build --config Debug --target ConvoPeq
build\Debug\AudioEngineHarness.exe --closure-evidence
build\ISREvidenceExporterTests_artefacts\Debug\ISREvidenceExporterTests.exe
cd build && ctest -C Debug
```

Release の確認:

```
cmake --build build --config Release --target AudioEngineHarness ISREvidenceExporterTests
build\Release\AudioEngineHarness.exe --closure-evidence        # 336 OK / 0 FAIL（exit 0）
build\ISREvidenceExporterTests_artefacts\Release\ISREvidenceExporterTests.exe
```

Release でも `--closure-evidence` は 336 OK / 0 FAIL で終了する。`artifactDetail` を読む
T12b / T12c / T13 / T14 / T19 だけが強制証跡モード（`setForceEvidenceEmission(true)`）を
RAII で有効にし、それ以外の区間は `minimalEvidence` のままである。

## 9. 作業ツリーと引き渡し

| 項目 | 状態 |
| --- | --- |
| 実装ツリー | `C:\VSC_Project\integ\ConvoPeq`（branch `impl/per-entry-20261125`、HEAD `0752b808`、未コミット 37 件） |
| `C:\VSC_Project\ConvoPeq` | 凍結した保護ツリー（HEAD `4d476d5c`、2026-11-14）。読み取り専用で参照し、変更していない |
| 統合先 | `integ\ConvoPeq`。AGENTS.md の「日常の作業は integ（main）で行う。保護ツリーは読み取り専用」に従う |
| 実装の反映 | commit / push / PR / merge は指示がないため未実施。実装は作業ツリーに未コミットで存在する |
| `ConvoPeq.md` | 最新の取得可能版は 2026-11-24 生成で、本実装を含まない。再生成（と 2 MB 分割・Dropbox 配置）はコミット後のリリース作業として残す。未コミットの実装を 6 MB 級の生成物へ固定しないため、今回は生成していない |

- 検証したのは `integ\ConvoPeq` の作業ツリーである。`C:\VSC_Project\ConvoPeq` の HEAD とは
  別物であり、そちらには本実装は入っていない。
- 設計書の実装時訂正（`tryDumpPeriodic` の呼出し 2 か所、S19 の `enterPublish` 件数）は
  `doc/work113/20261126-0905_b案設計v3r510/report.md` の §11.5.3 と §14.4 に追記した。

### 9.1 コミット対象（提案・未 stage）

| 区分 | ファイル | 理由 |
| --- | --- | --- |
| 既存変更（13） | `src/audioengine/` の `AudioEngine.Commit.cpp` / `AudioEngine.CtorDtor.cpp` / `AudioEngine.Processing.ReleaseResources.cpp` / `AudioEngine.Timer.cpp` / `AudioEngine.h` / `ISRClosure.cpp` / `ISRClosure.h` / `ISRClosureGraphWalker.cpp` / `ISRClosureGraphWalker.h` / `ISREvidenceExporter.cpp` / `ISREvidenceExporter.h` / `WorldLifecycleAudit.cpp` / `WorldLifecycleAudit.h` | 段階2の実装本体 |
| 既存変更（1） | `CMakeLists.txt` | 新規ソース・テスト・テスト用マクロの登録 |
| 既存変更（2） | `src/tests/AudioEngineHarness/PublishPipelineIntegrationTests.cpp` / `src/tests/ISREvidenceExporterTests.cpp` | `--closure-evidence` 分岐と Store 直接テスト |
| 新規（4） | `src/audioengine/ISRClosureArtifactStore.cpp` / `.h` / `ISREvidenceRunIdentity.cpp` / `.h` | 段階2の新規実装 |
| 新規（1） | `src/tests/AudioEngineHarness/ClosureEvidenceTests.cpp` | T1〜T21・M1〜M8 のテスト |
| 確定文書（2） | `doc/work113/20261126-0905_b案設計v3r510/report.md` / `doc/work113/20261126-0959_段階2実装/report.md` | 確定版の設計書と実装報告書 |

コミット対象外:

| ファイル | 理由 |
| --- | --- |
| `AGENTS.md` | ローカル環境固有の測定メモを含むため。変更は破棄せずローカルに保持する |
| `doc/work113/20261125-2256_b案設計v3/` 〜 `20261126-0856_b案設計v3r59/`（13 ディレクトリ） | 途中版の設計ドラフト。確定版ではない |
| `doc/work113/20261126-0959_段階2実装/dir.txt` | 報告書生成時の作業用ファイル（内容は report.md のパスのみ）。削除はせず除外のみ |
| `evidence/` | 実行時証跡（git 管理外）。実行前後で不変を確認済み |
| `build/` ほか生成物 | ビルド成果物 |

## 9.2 2026-11-26 Stage B 実測と Waive 反映の追補

- 本報告 §5.5 / §7 に記載した M5 / M6 の Owner Waive（2026-11-26）は、目標未達を合格へ読み替えない条件付き受容として反映済み。実測値と残余リスクはそのまま保持する。
- Stage B（Phase 5〜9）の live 実測は `stage2-live-20261126-01` として別報告 `doc/work113/20261126-段階2受入_段階3-4設計/stage2-live-20261126.md` に記録した。
- 段階2の受入れ対象は `closure_graph.json` の実測化に限定し、status=valid / provenance=runtime / nodeCount=3 / edgeCount=2 / publishTicket=5 をもって GO とする。
- Stage B の `retire_delay` は max 約5.74秒 / 134観測 / required 59 / 50ms閾値超過の実測FAIL。段階3の producer はこの値を fail のまま出力する。
- IR geometry は UnknownSourceGeometry のため検証不能のまま許可された。完全な IR geometry contract の検証成立とは扱わない。
- `stageB_gate.json` の `G1_exitCode=null` は集計記録欠落。collector log の exitCode=0 と区別して保持する。
- この追補時点の作業ツリーは branch `impl/per-entry-20261125` / HEAD `b537d97f2754c57e5d021189594ce809290251dc`。本追補は文書更新のみであり、`src/`、`.github/scripts/`、既存 `evidence/` は変更していない。
