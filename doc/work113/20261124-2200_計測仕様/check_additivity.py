"""spec.md 5.2 / 5.3 / 5.5 の定義を参照実装し、加算性・端点・帰属・リング規約を確認する。

実装（C++）の検証ではない。定義の整合だけを見る。
    python check_additivity.py
"""

import random

P = 100.0      # タイマー周期 (ms)
T = 5.0        # 許容 (ms)
SELF_ID = 7


def filter_ticks(t0, t1, ticks):
    """t0 <= tau <= t1 を満たすティックだけを使う（t1 と同時も含む）。"""
    return [x for x in ticks if t0 <= x <= t1]


def decompose(t0, t1, ticks, period=P, tolerance=T, states=None, heads=None,
              self_id=SELF_ID):
    """driverWait を tickWait / queueWait / stallWait / scanDelay に分ける。

    ticks は t0 <= tau < t1 を満たす昇順のティック時刻。
    states は各ティックの stopReason、heads は各ティックの headId
    （None = 不明、0 = 先頭なし = HeadBlocked では不正）。
    """
    ticks = filter_ticks(t0, t1, ticks)
    parts = dict(tickWait=0.0, queueWait=0.0, stallWait=0.0,
                 scanDelay=0.0, noTickResidual=0.0)
    counters = dict(headUnknown=0, headInvalid=0)
    prev = t0
    for i, x in enumerate(ticks):
        gap = x - prev
        cadence = min(gap, period + tolerance)
        stall = max(0.0, gap - (period + tolerance))
        state = states[i] if states else "ScannedToEnd"
        head = heads[i] if heads else None

        blocked = state == "HeadBlocked"
        if blocked and head == 0:
            counters["headInvalid"] += 1
            parts["tickWait"] += cadence
        elif blocked and head is None:
            counters["headUnknown"] += 1
            parts["tickWait"] += cadence
        elif blocked and head != self_id:
            parts["queueWait"] += cadence
        elif blocked and head == self_id:
            parts["tickWait"] += cadence
        elif state == "Budget":
            parts["queueWait"] += cadence
        else:
            parts["tickWait"] += cadence
        parts["stallWait"] += stall
        prev = x
    if ticks:
        parts["scanDelay"] = t1 - ticks[-1]
    else:
        parts["noTickResidual"] = t1 - t0
    return parts, counters


def total(parts):
    return sum(parts.values())


def check_example():
    parts, counters = decompose(0, 550, [100, 200, 500])
    assert parts == {"tickWait": 305.0, "queueWait": 0.0, "stallWait": 195.0,
                     "scanDelay": 50.0, "noTickResidual": 0.0}, parts
    assert total(parts) == 550 and counters == {"headUnknown": 0, "headInvalid": 0}


def check_endpoints():
    # 1) ティックが t0 と同時
    parts, _ = decompose(0, 100, [0])
    assert parts["tickWait"] == 0.0 and parts["scanDelay"] == 100.0, parts
    # 2) ティックが t1 と同時 -> cadence に入り、scanDelay は 0
    parts, _ = decompose(0, 100, [100])
    assert parts["tickWait"] == 100.0 and parts["scanDelay"] == 0.0, parts
    # 3) ギャップが P+T ちょうど -> stall 0、cadence は P+T
    parts, _ = decompose(0, P + T, [P + T])
    assert parts["stallWait"] == 0.0 and parts["tickWait"] == P + T, parts
    # 4) ギャップが P+T+1ns -> stall 1ns
    parts, _ = decompose(0, P + T + 1e-6, [P + T + 1e-6])
    assert abs(parts["stallWait"] - 1e-6) < 1e-12, parts
    # 5) ティック 0 件
    parts, _ = decompose(0, 55, [])
    assert parts["noTickResidual"] == 55.0 and total(parts) == 55.0, parts
    for parts, _ in [decompose(0, 550, [100, 200, 500])]:
        assert all(v >= 0 for v in parts.values())


def check_attribution():
    # 別 entry が先頭で停止 -> queueWait
    parts, c = decompose(0, 550, [100, 200, 500],
                         states=["HeadBlocked"] * 3, heads=[99, 99, 99])
    assert parts["queueWait"] == 305.0 and parts["tickWait"] == 0.0, parts
    # 自分が先頭で停止 -> tickWait（tick 入口 < firstScan なので起こる）
    parts, c = decompose(0, 550, [100, 200, 500],
                         states=["HeadBlocked"] * 3, heads=[SELF_ID] * 3)
    assert parts["tickWait"] == 305.0 and parts["queueWait"] == 0.0, parts
    assert c == {"headUnknown": 0, "headInvalid": 0}, c
    # 不明 -> tickWait + headUnknown
    parts, c = decompose(0, 550, [100, 200, 500],
                         states=["HeadBlocked"] * 3, heads=[None] * 3)
    assert parts["tickWait"] == 305.0 and c["headUnknown"] == 3, (parts, c)
    # 0（先頭なし）は HeadBlocked では不正 -> tickWait + headInvalid
    parts, c = decompose(0, 550, [100, 200, 500],
                         states=["HeadBlocked"] * 3, heads=[0] * 3)
    assert parts["tickWait"] == 305.0 and c["headInvalid"] == 3, (parts, c)
    # Budget -> queueWait
    parts, _ = decompose(0, 550, [100, 200, 500], states=["Budget"] * 3)
    assert parts["queueWait"] == 305.0, parts


def latency_parts(request_ms, published_ms, first_scan_ms, safe_ms, completion_ms):
    """5.3 の全体の和。順序不整合は理由を返す（0 埋めしない）。"""
    if published_ms and published_ms < request_ms:
        return {"error": "publishedOrder"}
    origin = published_ms or request_ms
    if first_scan_ms < origin:
        return {"error": "scanBeforePublish"}
    if safe_ms < first_scan_ms:
        return {"error": "safeBeforeScan"}
    if completion_ms < safe_ms:
        return {"error": "completeBeforeSafe"}
    return {
        "enqueueDelay": origin - request_ms,
        "driverWait": first_scan_ms - origin,
        "ebrWait": safe_ms - first_scan_ms,
        "execWait": completion_ms - safe_ms,
    }


def check_latency_identity():
    parts = latency_parts(0.0, 2.0, 552.0, 600.0, 601.0)
    assert parts == {"enqueueDelay": 2.0, "driverWait": 550.0,
                     "ebrWait": 48.0, "execWait": 1.0}, parts
    assert abs(sum(parts.values()) - 601.0) < 1e-9
    # published 未記録 -> request 起点、enqueueDelay 0
    parts = latency_parts(0.0, 0.0, 550.0, 560.0, 561.0)
    assert parts["enqueueDelay"] == 0.0 and parts["driverWait"] == 550.0, parts
    # 順序不整合は理由付きで落とす
    assert latency_parts(5.0, 4.0, 10.0, 20.0, 21.0) == {"error": "publishedOrder"}
    assert latency_parts(0.0, 4.0, 3.0, 20.0, 21.0) == {"error": "scanBeforePublish"}
    assert latency_parts(0.0, 4.0, 10.0, 9.0, 21.0) == {"error": "safeBeforeScan"}
    assert latency_parts(0.0, 4.0, 10.0, 20.0, 19.0) == {"error": "completeBeforeSafe"}


def check_ebr_split():
    def split(first_scan, safe_condition, publishes, epoch_after, entry_epoch=3):
        t_pub = None
        for ts, after in publishes:
            if ts >= first_scan and after > entry_epoch:
                t_pub = ts
                break
        if t_pub is None or t_pub > safe_condition:
            return 0.0, safe_condition - first_scan
        return t_pub - first_scan, safe_condition - t_pub

    # 公開 -> Reader の順（両方必要）
    pub, reader = split(0, 250, [(100, 4)], 4)
    assert pub == 100 and reader == 150, (pub, reader)
    # Reader が先（公開は後）-> 公開待ち 0
    pub, reader = split(0, 120, [(300, 4)], 4)
    assert pub == 0 and reader == 120, (pub, reader)
    # 公開が不要（評価時にすでに新しい epoch）-> 公開待ち 0
    pub, reader = split(0, 90, [], 4)
    assert pub == 0 and reader == 90


class Ring:
    """単一書き手リングの規約（2.6）を Python で模す。"""

    def __init__(self, capacity=512):
        self.capacity = capacity
        self.payload = [None] * capacity
        self.total = 0          # totalWrites
        self.inflight = 0
        self.closed = False

    def write(self, value, pause=False):
        if self.closed:
            return False
        self.inflight += 1
        index = self.total
        self.payload[index % self.capacity] = value
        self.total = index + 1
        if pause:
            return "paused"         # 書き手がここで止まった状態
        self.inflight -= 1
        return True

    def dump(self, timeout_ok=True):
        read = min(self.total, self.capacity)
        if self.inflight != 0:
            return [], read if timeout_ok else 0
        start = self.total - read
        return [self.payload[i % self.capacity] for i in range(start, self.total)], 0


def check_ring():
    r = Ring(capacity=8)
    for i in range(20):
        assert r.write(i)
    out, skipped = r.dump()
    assert out == list(range(12, 20)), out          # 最新 8 件
    assert skipped == 0, skipped
    # 書き込み中のリングは読まず、読まなかった件数を数える
    r2 = Ring(capacity=8)
    r2.write("a", pause=True)
    out, skipped = r2.dump()
    assert out == [] and skipped == 1, (out, skipped)
    # 閉じた後に新しい書き込みは入らない
    r2.closed = True
    assert r2.write("b") is False and r2.total == 1


def check_random(n=50000, seed=7):
    random.seed(seed)
    for _ in range(n):
        count = random.randint(0, 8)
        ticks = sorted(random.uniform(0, 2000) for _ in range(count))
        t1 = (max(ticks) + random.uniform(0, 50)) if ticks else random.uniform(0, 200)
        states = [random.choice(["NotRun", "ScannedToEnd", "Budget", "HeadBlocked"])
                  for _ in ticks]
        heads = [random.choice([SELF_ID, 99, None, 0]) for _ in ticks]
        parts, counters = decompose(0, t1, ticks, states=states, heads=heads)
        assert abs(total(parts) - t1) < 1e-9, (t1, ticks, states, parts)
        assert all(v >= -1e-12 for v in parts.values()), parts
        assert all(v >= 0 for v in counters.values()), counters


if __name__ == "__main__":
    check_example()
    check_endpoints()
    check_attribution()
    check_latency_identity()
    check_ebr_split()
    check_ring()
    check_random()
    print("ok: example, 5 endpoints, attribution (4 head states), latency identity,"
          " ebr split, ring reuse, 50000 random cases")
