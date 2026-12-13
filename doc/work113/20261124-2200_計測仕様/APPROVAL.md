# 計測仕様 v6.6 の承認記録

- 日時: 2026-11-25 00:31（JST）
- 対象: `spec.md`（v6.5 本文）と `check_additivity.py`（v6.6 修正）、`criteria.md`
- 版: v6.6（HEAD `26caafc3`、MANIFEST 2026-11-25 00:28）
- 承認者: Owner レビュー（v6.6 レビュー結果）

## 承認された内容

| 項目 | 状態 |
| --- | --- |
| v6.5 の測定仕様本文 | 承認 |
| Recorder のプロセス寿命契約（2.7） | 承認 |
| TLS 終了時の admission | 承認 |
| reset との交差処理 | 承認 |
| v6.6 参照モデルの修正 | 承認 |
| EQ / EngineISR の測定基準 | 変更なし |
| B-11 strict runtime gate | 未達を維持 |

## 固定したファイル

| ファイル | サイズ | SHA-256 |
| --- | --- | --- |
| `spec.md` | 50,220 B | `73847cc6b1b08f3dc7a324b345bab7a6bdd9ba71330b77b5626c58cec24276ea` |
| `criteria.md` | 8,528 B | `c47b0fc1d9b3836fd5a60a3c2940ebac3dd54f74bdcbd6193dd099b32343a70e` |
| `check_additivity.py` | 27,034 B | `51d2846529a4d7354fc1ba86ddf41455292c3fd8c7f3d84f2d897b098ad11e6c` |
| `CHANGELOG.md` | 3,461 B | `b0460308621d31b9d10371d5d212aac502591e52ddea8a8022d3471a9310bc24` |

## 承認の範囲外（別承認）

- 実装着手
- 測定の実施
- B-11 gate・判定基準の変更
- PR の作成・push・merge

参照モデルは逐次モデルであり、C++ のメモリモデルや複数スレッドの同時実行を証明しない。実装時の TSan・反復試験・同時実行試験は別途必要である。
