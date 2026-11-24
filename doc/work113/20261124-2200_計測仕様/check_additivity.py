"""spec.md 5.2 の分解をそのまま実装し、加算性と非負性を確認する参照モデル。

実装（C++）の検証ではない。定義の整合だけを見る。
    python check_additivity.py
"""

import random


def decompose(t0, t1, ticks, period=100.0, tolerance=5.0, states=None, heads=None, self_id=7):
    """driverWait を tickWait / queueWait / stallWait / scanDelay に分ける。

    ticks は t0 <= t < t1 を満たす昇順のティック時刻。
    states は各ティックの stopReason、heads は各ティックの headId。
    """
    assert all(t0 <= x < t1 for x in ticks), "ticks must satisfy t0 <= t < t1"
    parts = dict(tickWait=0.0, queueWait=0.0, stallWait=0.0,
                 scanDelay=0.0, noTickResidual=0.0)
    prev = t0
    for i, x in enumerate(ticks):
        gap = x - prev
        cadence = min(gap, period + tolerance)
        stall = max(0.0, gap - (period + tolerance))
        state = states[i] if states else "ScannedToEnd"
        head = heads[i] if heads else None
        blocked_by_other = state == "HeadBlocked" and head not in (None, self_id)
        if state == "Budget" or blocked_by_other:
            parts["queueWait"] += cadence
        else:
            parts["tickWait"] += cadence
        parts["stallWait"] += stall
        prev = x
    if ticks:
        parts["scanDelay"] = t1 - ticks[-1]
    else:
        parts["noTickResidual"] = t1 - t0
    return parts


def total(parts):
    return sum(parts.values())


def check_example():
    parts = decompose(0, 550, [100, 200, 500])
    assert parts == {"tickWait": 305.0, "queueWait": 0.0, "stallWait": 195.0,
                     "scanDelay": 50.0, "noTickResidual": 0.0}, parts
    assert total(parts) == 550


def check_boundaries():
    for t0, t1, ticks in [(0, 100, []), (0, 105, [104.999999]), (0, 100, [0])]:
        parts = decompose(t0, t1, ticks)
        assert abs(total(parts) - (t1 - t0)) < 1e-6, (t0, t1, ticks, parts)
        assert all(v >= 0 for v in parts.values())


def check_random(n=50000, seed=7):
    random.seed(seed)
    for _ in range(n):
        count = random.randint(0, 8)
        ticks = sorted(random.uniform(0, 2000) for _ in range(count))
        t1 = (max(ticks) + random.uniform(0, 50)) if ticks else random.uniform(0, 200)
        states = [random.choice(["NotRun", "ScannedToEnd", "Budget", "HeadBlocked"])
                  for _ in ticks]
        heads = [random.choice([7, 99, None]) for _ in ticks]
        parts = decompose(0, t1, ticks, states=states, heads=heads)
        assert abs(total(parts) - t1) < 1e-9, (t1, ticks, states, parts)
        assert all(v >= -1e-12 for v in parts.values()), parts


def check_attribution():
    # 別 entry が先頭で止まったティックは queueWait へ
    parts = decompose(0, 550, [100, 200, 500],
                      states=["HeadBlocked"] * 3, heads=[99, 99, 99])
    assert parts["queueWait"] == 305.0 and parts["tickWait"] == 0.0, parts
    # 自分の headId なら tickWait のまま（t1 はそのティックなので起こらない前提）
    parts = decompose(0, 550, [100, 200, 500],
                      states=["HeadBlocked"] * 3, heads=[7, 7, 7])
    assert parts["tickWait"] == 305.0 and parts["queueWait"] == 0.0, parts
    # Budget は queueWait
    parts = decompose(0, 550, [100, 200, 500], states=["Budget"] * 3)
    assert parts["queueWait"] == 305.0, parts


if __name__ == "__main__":
    check_example()
    check_boundaries()
    check_attribution()
    check_random()
    print("ok: example, boundaries, attribution, 50000 random cases")
