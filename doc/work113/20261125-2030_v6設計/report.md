# `isr-verify-v6.ps1` の v1 / v4 両対応 — 設計（実装は別承認）

- 作成: 2026-11-25 20:30
- 対象: `impl/per-entry-20261125`（HEAD `8ef8868c`）
- 位置づけ: **設計のみ**。`.github/scripts` も `src/` も変更していない。実装は別承認。
- 発端: strict runtime evidence の通し確認で `isr-verify-v6.ps1` が
  `Schema mismatch for shutdown_trace.json. expected=shutdown_trace_v1 actual=shutdown_trace_v4` で停止した
  （`doc/work113/20261125-1940_段階1追試/report.md` §3.6）。

## 1. 結論

- `isr-verify-v6.ps1` は `shutdown_trace_v1` と `shutdown_trace_v4` の**両方を受け入れる**。
- v4 の `verified` は**そのまま成功判定に使える**。理由は §2.2 のとおり、emitter が
  `verified = (transitionViolations == 0 && sh1〜sh6 がすべて 0)` として書いているため。
- v4 では `verified` だけでなく **`transitionViolations` も明示的に検査する**（非負整数かつ 0）。
- **`healthState` は `verified` の代替条件にしない**（別の観測情報であり、片方が他方を含意しない）。
- 実装は `isr-verify-common.ps1` の `-Schema` を**複数値対応**にし、v6 から 2 値を渡す。単一 schema の
  呼出し 11 本は挙動もメッセージも変わらない（§5.3 で実測）。
- この変更で strict run の v6 は通る（実装後に確認）。**tier 全体は依然として失敗する**。当初は次の停止を
  v7 と予測したが、実測では v3（`closure_graph` の placeholder）だった。§8.1 に訂正を書く。
  gate を緩める変更ではない。

## 2. 現状の実装（実測で確認した事実）

### 2.1 v6

```powershell
$data = . "$PSScriptRoot\isr-verify-common.ps1" -ArtifactName "shutdown_trace.json" -Schema "shutdown_trace_v1" `
        -RequiredKeys @("phase", "verified", "sh1_callbackCount", ... "sh6_postStopEnqueueCount")
```

`isr-verify-common.ps1` は `[string]$Schema` を受け取り、`if ($data.schema -ne $Schema) { throw ... }`（122 行）で
**単一値の完全一致**を要求する。v6 側の追加検査は次の 5 つ。

1. `sh1`〜`sh6` が非負整数
2. `sh5_lateCallbackCount == 0`
3. `sh6_postStopEnqueueCount == 0`
4. `verified` が boolean
5. `verified == true`

### 2.2 実測 emitter が書く v4（`src/audioengine/ISRShutdown.cpp`）

| 行 | 内容 |
| --- | --- |
| 250 | `boundedComplete = (sh1 == 0 && sh2 == 0 && sh3 == 0 && sh4 == 0 && sh5 == 0 && sh6 == 0)` |
| 262 | `"schema": "shutdown_trace_v4"` |
| 271 | `"transitionViolations": <uint32>` |
| 272〜277 | `sh1_callbackCount` 〜 `sh6_postStopEnqueueCount`（**キー名は v1 と同一**） |
| 299 | `"verified": (violations == 0 && boundedComplete) ? true : false` |
| 264 | `"provenance": "runtime"` |

v4 は `phase` / `verified` / `sh1`〜`sh6` をすべて持ち、しかも `verified` の定義が「遷移違反 0 かつ 6 種の
teardown カウンタ全 0」である。**したがって v4 用に別の成功判定を新設する必要はない。**

### 2.3 v1 を書く 2 経路（どちらも残る）

| 経路 | schema | 特徴 |
| --- | --- | --- |
| 実測 emitter が trace を書けなかった場合の placeholder（`ISREvidenceExporter.cpp:493`） | `shutdown_trace_v1` | `status: not_measured`、`verified: false`、`transitionViolations` なし |
| seed / 合成（`isr-seed-evidence.ps1:90`、`isr-generate-runtime-evidence.ps1:74`、`isr-run-runtime-evidence.ps1:181`） | `shutdown_trace_v1` | CI の通常経路。`provenance` は seed / synthesized |

**placeholder は v6 で従来どおり失敗する（`verified=false`）。** 「trace が無い run は合格させない」という
現在の意味を変えない。v4 を受け入れるのは「実測 trace がある run」だけである。

## 3. 決定事項（2026-11-25 Owner 判断）

| 項目 | 決定 |
| --- | --- |
| schema | v1 と v4 の両方を受け入れる |
| `verified` | v1 / v4 とも boolean 必須、true 必須 |
| `phase` | v1 / v4 とも非負整数 |
| `sh1`〜`sh6` | v1 / v4 とも非負整数（キー名は共通） |
| `sh5` / `sh6` | v1 / v4 とも 0 必須 |
| `transitionViolations` | v4 では非負整数かつ 0 を明示的に確認。v1 には存在しないので要求しない |
| `healthState` | `verified` の代替条件にしない |
| 実装方式 | `isr-verify-common.ps1` の `Schema` を複数値対応にし、v6 から 2 値を渡す |
| 単一 schema 指定 | 既存のまま維持できる形にする。他の verifier への影響をテストする |

## 4. 仕様（v6 の判定）

```
1. artifact が存在し、JSON として読めること
2. schema ∈ {shutdown_trace_v1, shutdown_trace_v4}
3. 必須キー: phase, verified, sh1_callbackCount, sh2_activeCrossfade,
             sh3_pendingRetire, sh4_observerCount, sh5_lateCallbackCount,
             sh6_postStopEnqueueCount
4. phase は非負整数
5. sh1〜sh6 は非負整数
6. sh5 == 0（音声停止後の遅延 callback が無い）
7. sh6 == 0（停止後の retire enqueue が無い）
8. verified は boolean かつ true
9. schema == shutdown_trace_v4 のときだけ:
   transitionViolations が存在し、非負整数かつ 0
10. healthState は判定に使わない
```

## 5. 実装設計

### 5.1 `isr-verify-common.ps1`

```powershell
param(
    [Parameter(Mandatory = $true)][string]$ArtifactName,
    [Parameter(Mandatory = $true)][string[]]$Schema,      # ← [string] から変更
    [string[]]$RequiredKeys = @()
)
...
if ($Schema -notcontains [string]$data.schema) {
    throw "Schema mismatch for $ArtifactName. expected=$($Schema -join '|') actual=$($data.schema)"
}
...
Write-Host "[PASS] $ArtifactName schema=$($Schema -join '|')"
```

- 単一値の呼出しでは `($Schema -join '|')` が元の文字列と同一になるため、**成功ログも例外メッセージも
  文字単位で変わらない**。
- 変更点は 4 行（param の型、比較 1 行、メッセージ 2 箇所）。パス解決・`RequiredKeys`・
  `ISR_REQUIRE_RUNTIME_EVIDENCE` の扱いには触らない（200 本超の呼出し元への波及を避ける）。

### 5.2 `isr-verify-v6.ps1`

```powershell
$data = . "$PSScriptRoot\isr-verify-common.ps1" -ArtifactName "shutdown_trace.json" `
        -Schema @("shutdown_trace_v4", "shutdown_trace_v1") `
        -RequiredKeys @(...8 keys...)

... 既存の phase / sh1〜sh6 / sh5 / sh6 / verified の検査は不変 ...

if ([string]$data.schema -eq 'shutdown_trace_v4') {
    Assert-HasProperty -Object $data -Name 'transitionViolations'
    Assert-NonNegativeInteger -Value $data.transitionViolations -FieldName 'transitionViolations'
    if ([long]$data.transitionViolations -gt 0) {
        throw "Shutdown transition violations detected. count=$($data.transitionViolations)"
    }
}
```

- schema で分岐する（プロパティの有無で分岐しない）。v1 に `transitionViolations` が無いことは仕様であり、
  「在れば見る」形にすると将来 v4 からキーが落ちたときに黙って素通りする。
- `verified` の検査は v1 / v4 で同一のコードを通す。

### 5.3 後方互換（実測）

| 確認 | 結果 |
| --- | --- |
| `-Schema` に文字列 1 個を渡すと `[string[]]` にどう束縛されるか | `type=String[] count=1 joined=shutdown_trace_v4`（要素 1 の配列になる） |
| スクリプト内から `-Schema @('shutdown_trace_v1','shutdown_trace_v4')` | `type=String[] count=2 joined=shutdown_trace_v1\|shutdown_trace_v4` |
| `pwsh -File x.ps1 -Schema a,b` | `count=1 joined=a,b`（**`-File` 経由では配列を要素に分けられない**） |

3 行目は制約として記録する。v6 は**スクリプト内から dot-source する**ので影響しない。CLI から集合を渡す
必要が出た場合は `-Command` 経由か、スクリプト内で配列を組む形にする。

### 5.4 `-Schema` を渡している呼出し元（13 本）

| 渡し方 | 本数 | 影響 |
| --- | ---: | --- |
| 文字列リテラル 1 個（`"closure_graph_v1"` など） | 11 | なし（§5.3 の 1 行目） |
| ハッシュテーブルの値（`$schemaByArtifact[...]`、provenance 検証器の 2 箇所） | 2 | なし（値は文字列 1 個） |

`isr-verify-evidence-provenance.ps1` は既に `$shutdownTraceSchemas = @('shutdown_trace_v1','shutdown_trace_v4')` を
自前で持っている（B-11 A-2）。共通化するかは別判断とし、今回は**v6 だけ**を直す（provenance 側は動作実績があり、
触ると strict 経路の検証をやり直す必要がある）。

## 6. 代替案と不採用理由

| 案 | 内容 | 判断 |
| --- | --- | --- |
| (a) 採用 | common の `-Schema` を複数値化 | 変更が 4 行に閉じ、既存呼出しのメッセージも不変 |
| (b) | provenance 検証器と同じく、v6 が自前で artifact を解決して schema 集合を判定する | **不採用**。`Resolve-EvidencePath` / manifest の strict 検査を複製することになり、2 箇所で挙動がずれる |
| (c) | v6 の呼出しを 2 回（v1 で失敗したら v4 で再試行） | **不採用**。失敗ログが 2 本出て、どの schema で通ったかが曖昧になる |
| (d) | emitter を v1 に戻す | **不採用**。v4 は `transitionViolations` と `blockingReasonStats` を持ち、情報が減る |

## 7. テスト

### 7.1 ケース（Owner 指定の 7 件）

| # | 入力 | 期待 |
| --- | --- | --- |
| T1 | v1 正常（`verified=true`、sh1〜sh6=0） | PASS |
| T2 | v4 正常（`verified=true`、`transitionViolations=0`、sh1〜sh6=0） | PASS |
| T3 | v4 で `verified=false` | FAIL（`Shutdown FSM verification failed`） |
| T4 | v4 で `transitionViolations=1` | FAIL（`Shutdown transition violations detected`） |
| T5 | v4 で `sh3_pendingRetire=2`（sh1〜sh6 のいずれか非 0） | FAIL（`verified=false` 側で落ちることを確認） |
| T6 | v4 から `verified` を欠落 | FAIL（`Missing required property 'verified'`） |
| T7 | 未知 schema（`shutdown_trace_v9`） | FAIL（`Schema mismatch ... expected=shutdown_trace_v4\|shutdown_trace_v1`） |

T5 は「sh カウンタが非 0 なら `verified` も false になる」という emitter の関係を使う。カウンタだけ非 0 で
`verified=true` という矛盾入力も 1 件足す（v6 は `sh5`/`sh6` を直接見るので、`sh5=1, verified=true` で落ちる）。

### 7.2 ハーネス方式（実測で成立を確認）

`isr-verify-common.ps1` は `$PSScriptRoot\..\..\evidence` を解決するため、`-EvidenceRoot` を受け取れない。
テストは**一時ディレクトリに同じレイアウトを複製**する。

```
<temp>/.github/scripts/isr-verify-common.ps1
<temp>/.github/scripts/isr-verify-v6.ps1
<temp>/evidence/shutdown_trace.json
```

実測: この構成で現行 v6 を実行すると
`Schema mismatch for shutdown_trace.json. expected=shutdown_trace_v1 actual=shutdown_trace_v4`（rc 1）を再現した。
**リポジトリの `evidence/` を汚さず、バックアップ／復元も不要**である。実装後は同じハーネスで T1〜T7 を回す。

### 7.3 回帰

| # | 内容 | 合格条件 |
| --- | --- | --- |
| R1 | `-Schema` 単一値の 11 本を一時ツリーで実行（代表 3 本＋`isr-verify-evidence-provenance.ps1`） | 変更前と同じ判定・同じメッセージ |
| R2 | strict 経路の再実行（`-Tier standard -RequireRuntimeEvidence`） | v6 が PASS し、停止点が v7 へ移る（§8） |
| R3 | `isr-verify-verifier-selftest.ps1` / `test-isr-verify-evidence-consistency.ps1` / `test-isr-verify-evidence-provenance.ps1` | 現行の PASS 数を維持（1 / 16 / 12） |

## 8. 影響の予測（今回の strict run に対する v6）

`evidence/runs/stage1-strict-20261125/evidence/shutdown_trace.json` の実値:

| 項目 | 値 | v6 の判定 |
| --- | --- | --- |
| schema | `shutdown_trace_v4` | 受理 |
| phase | 10（`ShutdownComplete`） | 非負 OK |
| transitionViolations | 0 | OK |
| sh1〜sh6 | すべて 0 | OK |
| verified | true | OK |

→ **v6 は PASS する見込み**（実装後に確認済み。`doc/work113/20261125-2023_v6実装/report.md`）。

### 8.1 実測による訂正（2026-11-25 20:23）

上の予測は「v6 の次に v7 が走る」と仮定していたが、**実測では v6 の次に走ったのは v3 だった**。

- strict 再実行（`stage1-v6-20261125`）は 42 本を実行し、v6（18 番目）は
  `[PASS] shutdown_trace.json schema=shutdown_trace_v1|shutdown_trace_v4` で通過した。
- 停止点は 42 番目の `isr-verify-v3.ps1` で、理由は `closure_graph.json` が `status=not_measured`
  （IR 未ロードで publish が 0 回）。**v7 には到達していない。**
- v7 を単独で実行すると実測どおり `Retire latency threshold exceeded`
  （`queue` 68 件中 40 件が 50 ms 超、最大 967.55 ms）。

したがって「停止点が schema の不整合から実測側へ移る」という結論自体は正しいが、**次の関門は
`closure_graph`（段階 2）であって v7（段階 3）ではない**。実行順は smoke ブロック 41 本（v6 は 18 番目）の後に
standard ブロックが続き、**その先頭が v3（全体 42 番目）**、v7 は同ブロックの 4 番目（全体 45 番目）である。
v3 が通るまで v7 は実行されないため、v7 の閾値超過は同一証跡に対する**単体実行**で確認した。

## 9. 範囲外・別途の検討事項

| 項目 | 状態 |
| --- | --- |
| `isr-verify-backlog-specfixed-residual.ps1:76` が `shutdown_trace_v1` を仕様表として列挙 | v4 を足すかは別判断（spec/backlog の台帳であり、実行時の schema 検査ではない） |
| provenance 検証器の `$shutdownTraceSchemas` との共通化 | 別判断。今回は v6 のみ |
| `isr-verify-v3/v4/v9/v10` の `status=not_measured` 拒否 | 仕様どおり（placeholder を合格にしない）。段階 2〜4 で実測化する |
| `payload_tier_report.json` の family 見直し（`retireSlot`） | 段階 4 の設計レビュー |
| v6 の実装着手 | **未承認**。本設計の承認後に着手する |

## 10. 変更予定ファイル（実装時）

| ファイル | 変更 |
| --- | --- |
| `.github/scripts/isr-verify-common.ps1` | `-Schema` の複数値対応（4 行） |
| `.github/scripts/isr-verify-v6.ps1` | 2 schema の指定、v4 の `transitionViolations` 検査を追加 |
| `.github/scripts/test-isr-verify-v6.ps1`（新規） | T1〜T7 ＋ 矛盾入力 1 件。一時ツリーで実行 |
| `AGENTS.md` | 決定と実測（v6 PASS → v7 で停止）を追記 |
