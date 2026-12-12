# 計測仕様の改訂履歴

- 対象: `spec.md`（per-entry 計測）、`criteria.md`（測定仕様と合否状態）、`check_additivity.py`（参照モデル）
- 場所: `doc/work113/20261124-2200_計測仕様/`
- 状態: **未承認**（レビュー待ち）。実装・測定・B-11 gate 変更・PR は別の承認事項

## 改訂の一覧

| 版 | 日時 | 主な変更 |
| --- | --- | --- |
| v1 | 2026-11-24 22:00 | 初版。既存リングの拡張、tick / publish リング、3 成分分解 |
| v2 | 2026-11-24 22:25 | `static_assert` の上限を 640 KiB と明記、承認の単位を追加 |
| v3 | 2026-11-24 22:40 | `tickWait` と `stallWait` の重複を解消（cadence / stall の 2 分割、端点規則） |
| v4 | 2026-11-24 22:55 | admission protocol、publish / sample の domain、`publishIndex`、EBR の観測点と式 |
| v5 | 2026-11-24 23:05 | RT 経路を計測対象外、entry リングの所有権、wrap-safe `isOlder`、`currentEpochAtScan` |
| v6 | 2026-11-24 23:12 | writer slot の再利用、リング容量、0 を欠測にしない、dump 順、criteria の式、参照モデル |
| v6.1 | 2026-11-24 23:26 | 2.4 の容量を 1024 に修正、非タイマー走査と 3 残差を参照モデルへ追加、reset と TLS の世代管理 |
| v6.2 | 2026-11-24 23:37 | 世代確認を admission の後に固定、reset 後の再開条件、古い TLS を解放しない規則、時刻の整合 |
| v6.3 | 2026-11-24 23:52 | TLS のスロット・世代をリング種別ごとに独立管理、7 章の加算式に `nonTimerWait` |
| v6.4 | 2026-11-25 00:01 | TLS 終了時の解放に admission を適用（closed / 世代不一致では触らない） |
| v6.5 | 2026-11-25 00:20 | Recorder の記憶領域をプロセス終了まで保持（TLS デストラクタの寿命を保証） |
| v6.6 | 2026-11-25 00:27 | 参照モデルの TLS 終了処理を admission の開始・判定・終了に分割（仕様本文は v6.5 のまま） |

## v6 で直した点（レビュー A〜F）

- **A. writer slot**: `fetch_add` の ticket をやめ、`slotFree` の CAS で空きを取る。返却と再利用を両立し、`totalWrites` はスロットに属する。
- **B. entry リング容量**: 5 実行保持の記述を撤回。1 実行の最大 836 件と、1 本に 806 件が偏る場合を考慮し、8 × 1024 件（最大 1.25 MiB）。
- **C. epoch の 0**: `0` を欠測の番兵にしない。`currentEpochValid` と `t0Source` で区別する。
- **D. dump の統合順**: `effectiveT0`（未記録なら要求時刻）で並べる。`enqueueDelay` は未測定を明示する。
- **E. criteria**: `nonTimerWait` を加算式に追加し、非タイマー走査では tick 系を 0 にする。
- **F. 参照モデル**: tick 境界の説明、`seq_cst` のコメント、epoch 0 の正当性、スロット再利用のテストを追加。

## 参照モデルの確認範囲

- 確認する: 加算性、端点 5 ケース、`headId` の 4 状態、`latency` の恒等式と順序不整合、EBR の 6 分岐、非タイマー走査、3 残差、wrap-safe 比較、epoch 0、RT フォールバック、admission の 3 順序、スロット再利用、リング巡回、ランダム 50,000 ケース。
- 確認しない: C++ のメモリモデル上の安全性、複数スレッドの同時実行、`publishIndex` の参照整合性。これらは実装側の TSan・反復試験で確認する。
