"""spec.md 5.2 / 5.3 / 5.5 と 2.6 の定義を参照実装し、加算性・端点・帰属・EBR 分岐・
admission protocol の順序を確認する（並行性の証明ではない）。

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


def filter_samples(t0, t1, ticks, states=None, heads=None):
    """ticks / states / heads を同じ条件・同じ位置対応で絞る（5.2）。

    states / heads は ticks と同じ長さで、同じ添字が同じティックを指す。
    片方だけを絞ると、フィルタ後の添字が別のティックの状態を指す。
    長さが違う入力は、位置対応が壊れているので黙って受け付けない。
    """
    if states is not None and len(states) != len(ticks):
        raise ValueError("states length %d != ticks length %d"
                         % (len(states), len(ticks)))
    if heads is not None and len(heads) != len(ticks):
        raise ValueError("heads length %d != ticks length %d"
                         % (len(heads), len(ticks)))
    kept = []
    for i, x in enumerate(ticks):
        if t0 <= x <= t1:
            kept.append((x,
                         states[i] if states is not None else "ScannedToEnd",
                         heads[i] if heads is not None else None))
    return kept


def decompose(t0, t1, ticks, period=P, tolerance=T, states=None, heads=None,
              self_id=SELF_ID, scan_thread="EngineTimerCallback"):
    """driverWait を成分に分ける（5.2）。

    scan_thread が EngineTimerCallback 以外なら、ティックとの対応が無いので
    nonTimerWait = driverWait とし、tick 系はすべて 0 にする。
    返す dict には residual（driverWait の残差）を含める。0 を期待する。
    """
    samples = filter_samples(t0, t1, ticks, states, heads)
    parts = dict(tickWait=0.0, queueWait=0.0, stallWait=0.0,
                 scanDelay=0.0, noTickResidual=0.0, nonTimerWait=0.0,
                 residual=0.0)
    counters = dict(headUnknown=0, headInvalid=0)

    if scan_thread != "EngineTimerCallback":
        parts["nonTimerWait"] = t1 - t0
        return parts, counters

    prev = t0
    for x, state, head in samples:
        gap = x - prev
        cadence = min(gap, period + tolerance)
        stall = max(0.0, gap - (period + tolerance))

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
    if samples:
        parts["scanDelay"] = t1 - samples[-1][0]
    else:
        parts["noTickResidual"] = t1 - t0

    inside = (parts["tickWait"] + parts["queueWait"] + parts["stallWait"]
              + parts["scanDelay"] + parts["noTickResidual"]
              + parts["nonTimerWait"])
    parts["residual"] = (t1 - t0) - inside
    return parts, counters


def total(parts):
    return sum(parts.values())


def check_example():
    parts, counters = decompose(0, 550, [100, 200, 500])
    assert parts == {"tickWait": 305.0, "queueWait": 0.0, "stallWait": 195.0,
                     "scanDelay": 50.0, "noTickResidual": 0.0,
                     "nonTimerWait": 0.0, "residual": 0.0}, parts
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


def check_alignment():
    # 窓外の tick が先頭にあると、フィルタ前後で添字がずれる。
    # states / heads を ticks と同じ位置対応で絞らないと、100 の tick に
    # 先頭（窓外）の Budget が付き、queueWait に誤計上される。
    parts, c = decompose(0, 150, [-5, 100],
                         states=["Budget", "ScannedToEnd"],
                         heads=[None, None])
    assert parts["tickWait"] == 100.0 and parts["queueWait"] == 0.0, parts
    assert parts["scanDelay"] == 50.0 and parts["residual"] == 0.0, parts
    assert c == {"headUnknown": 0, "headInvalid": 0}, c
    # 同じ位置対応で HeadBlocked の head も追随する
    parts, _ = decompose(0, 150, [-5, 100],
                         states=["ScannedToEnd", "HeadBlocked"],
                         heads=[None, 99])
    assert parts["queueWait"] == 100.0 and parts["tickWait"] == 0.0, parts
    # 長さの不整合は黙って受け付けない（位置対応が壊れている）
    for kwargs in ({"states": ["ScannedToEnd"]}, {"heads": [None]}):
        try:
            decompose(0, 150, [-5, 100], **kwargs)
        except ValueError:
            continue
        raise AssertionError("length mismatch accepted: %r" % (kwargs,))


def latency_parts(request_ms, published_ms, first_scan_ms, safe_ms, completion_ms,
                  measured_total_ms=None):
    """5.3 の全体の和。順序不整合は理由を返す（0 埋めしない）。

    ``residualTotal`` は「別経路で独立に記録された合計」（measured_total_ms）が
    ある場合だけ計算する。4 成分は request / published / first_scan / safe /
    completion の差から作られるため、その和は completion - request と構成上
    一致する。独立観測が無いときに (completion - request) から引くと、常に 0 の
    恒等式になり検査にならない。その場合は None を返し、0 として「一致した」
    ことにしない。
    """
    if published_ms and published_ms < request_ms:
        return {"error": "publishedOrder"}
    origin = published_ms or request_ms
    if first_scan_ms < origin:
        return {"error": "scanBeforePublish"}
    if safe_ms < first_scan_ms:
        return {"error": "safeBeforeScan"}
    if completion_ms < safe_ms:
        return {"error": "completeBeforeSafe"}
    enqueue = origin - request_ms
    driver = first_scan_ms - origin
    ebr = safe_ms - first_scan_ms
    exe = completion_ms - safe_ms
    if measured_total_ms is None:
        residual = None
    else:
        residual = measured_total_ms - (enqueue + driver + ebr + exe)
    return {
        "enqueueDelay": enqueue,
        "driverWait": driver,
        "ebrWait": ebr,
        "execWait": exe,
        "enqueueDelayMeasured": published_ms != 0,
        "residualTotal": residual,
        "residualTotalIndependent": measured_total_ms is not None,
    }


def check_latency_identity():
    parts = latency_parts(0.0, 2.0, 552.0, 600.0, 601.0)
    assert parts["enqueueDelay"] == 2.0 and parts["driverWait"] == 550.0, parts
    assert parts["ebrWait"] == 48.0 and parts["execWait"] == 1.0, parts
    # 独立した合計観測が無い: 残差は None（0 を「検査済み」にしない）
    assert parts["residualTotal"] is None, parts
    assert parts["residualTotalIndependent"] is False, parts
    assert parts["enqueueDelayMeasured"] is True, parts
    # 成分の和が completion - request を再現すること（検査ではなく構成の確認）
    assert abs(sum(parts[k] for k in ("enqueueDelay", "driverWait",
                                      "ebrWait", "execWait")) - 601.0) < 1e-9
    # 独立に記録された合計が一致する場合だけ残差 0
    parts = latency_parts(0.0, 2.0, 552.0, 600.0, 601.0, measured_total_ms=601.0)
    assert parts["residualTotal"] == 0.0 and parts["residualTotalIndependent"] is True, parts
    # 独立観測がずれれば残差は 0 にならない（この検査は失敗し得る）
    parts = latency_parts(0.0, 2.0, 552.0, 600.0, 601.0, measured_total_ms=604.0)
    assert parts["residualTotal"] == 3.0, parts
    # published 未記録 -> request 起点、enqueueDelay 0、未測定
    parts = latency_parts(0.0, 0.0, 550.0, 560.0, 561.0)
    assert parts["enqueueDelay"] == 0.0 and parts["driverWait"] == 550.0, parts
    assert parts["enqueueDelayMeasured"] is False and parts["residualTotal"] is None, parts
    # 順序不整合は理由付きで落とす
    assert latency_parts(5.0, 4.0, 10.0, 20.0, 21.0) == {"error": "publishedOrder"}
    assert latency_parts(0.0, 4.0, 3.0, 20.0, 21.0) == {"error": "scanBeforePublish"}
    assert latency_parts(0.0, 4.0, 10.0, 9.0, 21.0) == {"error": "safeBeforeScan"}
    assert latency_parts(0.0, 4.0, 10.0, 20.0, 19.0) == {"error": "completeBeforeSafe"}


def check_non_timer():
    parts, _ = decompose(0, 550, [100, 200, 500], scan_thread="WaitForDrain")
    assert parts["nonTimerWait"] == 550.0, parts
    for k in ("tickWait", "queueWait", "stallWait", "scanDelay", "noTickResidual"):
        assert parts[k] == 0.0, (k, parts)
    assert parts["residual"] == 0.0 and total(parts) == 550.0, parts


def check_residuals():
    # driverWait の残差はタイマー走査で 0
    for ticks, states, heads in [([100, 200, 500], None, None),
                                 ([100, 200, 500], ["HeadBlocked"] * 3, [99, 99, 99]),
                                 ([], None, None)]:
        parts, _ = decompose(0, 550, ticks, states=states, heads=heads)
        assert parts["residual"] == 0.0, parts
        assert abs(total(parts) - 550.0) < 1e-9, parts
    # ebrWait の残差は 0（公開待ち + Reader 待ち）
    r = ebr_split(0, 5, 5, 5, samples=[(50, 5, 1), (150, 6, 1)],
                  publishes=[(100, 5, 6, 5, 1, 1)])
    assert r["ebrPublishWait"] + r["ebrReaderWait"] == 150.0, r


U64_MASK = (1 << 64) - 1
U64_HALF = 1 << 63


def is_older(a, b):
    """C++ の isOlder(a, b) = static_cast<int64_t>(a - b) < 0 と同じ。"""
    return ((a - b) & U64_MASK) >= U64_HALF


def ebr_split(first_scan, entry_epoch, min_reader_at_scan, current_epoch_at_scan,
              samples, publishes, destroy_ts=None, domain=1, current_epoch_valid=True):
    """5.5 の式。samples は (ts, minReaderEpoch, domain)、
    publishes は (ts, epochBefore, epochAfter, minReaderEpochAfter, publishIndex, domain)。"""
    if is_older(entry_epoch, min_reader_at_scan):
        return {"kind": "immediate", "ebrPublishWait": 0.0, "ebrReaderWait": 0.0,
                "safeConditionTs": first_scan, "publishIndexAtSafe": 0}

    safe_ts = []
    for ts, mre, d in samples:
        if d == domain and ts >= first_scan and is_older(entry_epoch, mre):
            safe_ts.append(ts)
    for ts, _before, _after, mrea, _idx, d in publishes:
        if d == domain and ts >= first_scan and is_older(entry_epoch, mrea):
            safe_ts.append(ts)

    if not safe_ts:
        if destroy_ts is None:
            # 観測サンプルも publish も無く、破棄時刻も未確定。安全時刻は決められない。
            # None を時刻として差し引かず（旧実装は TypeError）、計算可能な値の
            # ふりをしない。待ち時間は publish 側も含めて未確定として返す。
            out = {"kind": "unavailable", "ebrPublishWait": None,
                   "ebrReaderWait": None, "safeConditionTs": None,
                   "publishIndexAtSafe": 0, "safeTimeUnavailable": True}
            if not current_epoch_valid:
                out["currentEpochMissing"] = True
            return out
        safe = destroy_ts
        kind = "destroy_only"
    else:
        safe = min(safe_ts)
        kind = "observed"

    if current_epoch_valid and is_older(entry_epoch, current_epoch_at_scan):
        t_pub, pub_index = first_scan, 0
    else:
        candidates = [(ts, idx) for ts, _b, after, _m, idx, d in publishes
                      if d == domain and ts >= first_scan and is_older(entry_epoch, after)]
        t_pub, pub_index = min(candidates) if candidates else (None, 0)

    if t_pub is not None and t_pub <= safe:
        return {"kind": kind, "ebrPublishWait": t_pub - first_scan,
                "ebrReaderWait": safe - t_pub, "safeConditionTs": safe,
                "publishIndexAtSafe": pub_index}
    out = {"kind": kind, "ebrPublishWait": 0.0,
           "ebrReaderWait": safe - first_scan, "safeConditionTs": safe,
           "publishIndexAtSafe": 0, "safeWithoutPublish": True}
    if not current_epoch_valid:
        out["currentEpochMissing"] = True
    return out


def check_ebr_split():
    # 1) 初回評価時点ですでに安全 -> どちらも 0（規則 1）
    r = ebr_split(0, 5, min_reader_at_scan=6, current_epoch_at_scan=5,
                  samples=[], publishes=[])
    assert r == {"kind": "immediate", "ebrPublishWait": 0.0, "ebrReaderWait": 0.0,
                 "safeConditionTs": 0, "publishIndexAtSafe": 0}, r
    # 2) 公開してから Reader が追い越す
    r = ebr_split(0, 5, min_reader_at_scan=5, current_epoch_at_scan=5,
                  samples=[(50, 5, 1), (150, 6, 1)],
                  publishes=[(100, 5, 6, 5, 1, 1)])
    assert r["ebrPublishWait"] == 100 and r["ebrReaderWait"] == 50, r
    assert r["publishIndexAtSafe"] == 1 and r["kind"] == "observed", r
    # 3) Reader が公開より先に追い越す
    r = ebr_split(0, 5, min_reader_at_scan=5, current_epoch_at_scan=5,
                  samples=[(50, 6, 1)],
                  publishes=[(100, 5, 5, 5, 1, 1)])
    assert r["ebrPublishWait"] == 0 and r["ebrReaderWait"] == 50, r
    assert r.get("safeWithoutPublish") is True and r["publishIndexAtSafe"] == 0, r
    # 2b) 公開は不要（評価時点で currentEpoch が既に新しい）が Reader はまだ
    r = ebr_split(0, 5, min_reader_at_scan=5, current_epoch_at_scan=6,
                  samples=[(50, 6, 1)], publishes=[])
    assert r["ebrPublishWait"] == 0 and r["ebrReaderWait"] == 50, r
    assert r["publishIndexAtSafe"] == 0, r
    # 4) 別ドメインの publish は使わない
    r = ebr_split(0, 5, min_reader_at_scan=5, current_epoch_at_scan=5,
                  samples=[(150, 6, 1)],
                  publishes=[(100, 5, 6, 5, 1, 2)])
    assert r["ebrPublishWait"] == 0 and r["ebrReaderWait"] == 150, r
    # 5) 観測が無ければ破棄時刻で代用（過大になる）
    r = ebr_split(0, 5, min_reader_at_scan=5, current_epoch_at_scan=5,
                  samples=[(50, 5, 1)], publishes=[], destroy_ts=200)
    assert r["kind"] == "destroy_only" and r["ebrReaderWait"] == 200, r
    # 6) 観測も publish も無く destroy も未確定 -> 安全時刻は決められない。
    #    旧実装は None - first_scan で TypeError。unavailable として返す。
    r = ebr_split(0, 5, min_reader_at_scan=5, current_epoch_at_scan=5,
                  samples=[], publishes=[])
    assert r["kind"] == "unavailable" and r.get("safeTimeUnavailable") is True, r
    assert r["ebrPublishWait"] is None and r["ebrReaderWait"] is None, r
    assert r["safeConditionTs"] is None, r
    # 7) 同条件で currentEpoch 欠測も同時に報告する
    r = ebr_split(0, 5, min_reader_at_scan=5, current_epoch_at_scan=0,
                  samples=[], publishes=[], current_epoch_valid=False)
    assert r["kind"] == "unavailable" and r.get("currentEpochMissing") is True, r


class Ring:
    """2.6 の admission protocol を逐次で模す（並行性の証明ではない）。"""

    def __init__(self, capacity=4):
        self.capacity = capacity
        self.payload = [None] * capacity
        self.total = 0
        self.inflight = 0
        self.closed = False

    def writer_enter(self):
        self.inflight += 1          # seq_cst

    def writer_check_closed(self):
        return self.closed          # seq_cst

    def writer_payload(self, value, index):
        self.payload[index % self.capacity] = value

    def writer_publish(self, index):
        self.total = index + 1      # release

    def writer_exit(self):
        self.inflight -= 1          # release

    def dumper_close(self):
        self.closed = True          # seq_cst

    def dumper_wait(self):
        return self.inflight == 0   # seq_cst（仕様 2.6）

    def dumper_copy(self):
        read = min(self.total, self.capacity)
        if self.inflight != 0:      # 待ちがタイムアウトした場合
            return [], read
        start = self.total - read
        return [self.payload[i % self.capacity] for i in range(start, self.total)], 0


def simulate(order, value=1):
    r = Ring(capacity=4)
    index = None
    result = None
    waited = None
    for step in order:
        if step == "w_enter":
            r.writer_enter()
        elif step == "w_check":
            if r.writer_check_closed():
                r.writer_exit()
                index = "closed"
        elif step == "w_payload":
            if index != "closed":
                index = r.total
                r.writer_payload(value, index)
        elif step == "w_publish":
            if index not in (None, "closed"):
                r.writer_publish(index)
                r.writer_exit()
                index = "done"
        elif step == "d_close":
            r.dumper_close()
        elif step == "d_wait":
            waited = r.dumper_wait()
        elif step == "d_copy":
            if waited is False:
                result = ([], min(r.total, r.capacity))   # 待ちがタイムアウト
            else:
                result = r.dumper_copy()
    return r, result


def check_ring():
    # 閉鎖前に書き終えた entry は読める
    r, res = simulate(["w_enter", "w_check", "w_payload", "w_publish",
                       "d_close", "d_wait", "d_copy"])
    assert r.total == 1 and res == ([1], 0), (r.total, res)
    # 書き込み中に閉鎖 -> 読み手は 0 を見ない（待ちがタイムアウト）
    r, res = simulate(["w_enter", "w_check", "d_close", "d_wait",
                       "w_payload", "w_publish", "d_copy"])
    assert res == ([], 1), res
    # 閉鎖後に入口へ来た書き手はペイロードに触れない
    r, res = simulate(["d_close", "w_enter", "w_check", "w_payload", "d_copy"])
    assert r.payload[0] is None and r.total == 0, (r.payload, r.total)
    assert res == ([], 0), res
    # 巡回で最新だけ残る
    r = Ring(capacity=4)
    for i in range(10):
        r.writer_enter(); assert not r.writer_check_closed()
        r.writer_payload(i, r.total); r.writer_publish(r.total); r.writer_exit()
    out, skipped = r.dumper_copy()
    assert out == [6, 7, 8, 9] and skipped == 0, (out, skipped)


def check_epoch_compare():
    assert is_older(5, 5) is False
    assert is_older(4, 5) is True
    assert is_older(U64_MASK, 0) is True            # 最大値は 0 より古い（周回）
    assert is_older(0, U64_MASK) is False
    # 半周差は両方向とも「古い」と判定される（区別できない）。差は 2^63 未満に保つ前提。
    assert is_older(U64_HALF, 0) is True
    assert is_older(0, U64_HALF) is True


def check_rt_path():
    # publishedTs 未記録（RT 経路）は enqueueDelay 0、driverWait は request 起点
    parts = latency_parts(10.0, 0.0, 60.0, 70.0, 71.0)
    assert parts["enqueueDelay"] == 0.0 and parts["driverWait"] == 50.0, parts


def check_epoch_zero_valid():
    # currentEpoch == 0 は周回後の正当な値。欠測と混同しない。
    r = ebr_split(0, U64_MASK, min_reader_at_scan=U64_MASK,
                  current_epoch_at_scan=0,
                  samples=[(50, 0, 1)], publishes=[])
    assert r["ebrPublishWait"] == 0 and r["ebrReaderWait"] == 50, r
    assert "currentEpochMissing" not in r, r
    # 取得できなかった場合だけ欠測として扱う
    r = ebr_split(0, 5, min_reader_at_scan=5, current_epoch_at_scan=0,
                  samples=[(50, 6, 1)], publishes=[], current_epoch_valid=False)
    assert r.get("currentEpochMissing") is True, r


class SlotPool:
    """空きスロットの CAS 取得・返却（2.6）。"""

    def __init__(self, n=8):
        self.free = [True] * n

    def acquire(self):
        for i, is_free in enumerate(self.free):
            if is_free:
                self.free[i] = False
                return i
        return None

    def release(self, i):
        self.free[i] = True


def check_slot_reuse():
    pool = SlotPool(2)
    rings = [Ring(capacity=4), Ring(capacity=4)]
    a = pool.acquire(); b = pool.acquire()
    assert (a, b) == (0, 1) and pool.acquire() is None   # 3 人目は overflow
    def write(ring, value):
        ring.writer_enter()
        assert not ring.writer_check_closed()
        ring.writer_payload(value, ring.total)
        ring.writer_publish(ring.total)
        ring.writer_exit()

    write(rings[a], "x"); pool.release(a)
    c = pool.acquire()
    assert c == 0                                       # 返却したスロットを再利用
    write(rings[c], "y")                                # totalWrites は引き継ぐ
    assert rings[c].total == 2 and rings[c].payload[1] == "y", rings[c].total


class RecorderState:
    """reset と admission の順序（2.6）を逐次で模す。並行性の証明ではない。"""

    def __init__(self, slots=2):
        self.closed = False
        self.inflight = 0
        self.generation = 0
        self.free = [True] * slots
        self.reset_deferred = 0

    # reset side
    def reset_close(self):
        self.closed = True

    def reset_wait(self):
        return self.inflight == 0

    def reset_bump(self):
        assert self.closed
        self.generation += 1
        self.free = [True] * len(self.free)

    # writer side
    def writer_enter(self):
        self.inflight += 1

    def writer_closed(self):
        return self.closed

    def writer_generation(self):
        return self.generation

    def writer_acquire(self):
        for i, is_free in enumerate(self.free):
            if is_free:
                self.free[i] = False
                return i
        return None

    def writer_discard_tls(self):
        """TLS を空にするだけ。slotFree には触れない。"""
        return None

    def writer_exit(self):
        self.inflight -= 1

    def writer_exit_enter(self):
        """TLS 終了処理の admission 開始（inflight++）。"""
        self.inflight += 1

    def writer_exit_admitted(self):
        """admission 開始後に closed を読む。"""
        return not self.closed

    def writer_exit_finish(self, slot, gen, admitted):
        """admission の終了。closed / 世代不一致ではスロットに触らない。"""
        if not admitted:
            result = "closed"
        elif self.generation != gen:
            result = "stale"
        else:
            self.free[slot] = True
            result = "released"
        self.inflight -= 1
        return result

    def writer_exit_release(self, slot, gen):
        """begin から finish までを続けて行う短縮形（割り込みなし）。"""
        self.writer_exit_enter()
        return self.writer_exit_finish(slot, gen, self.writer_exit_admitted())


def check_reset_order():
    # 書き手が admission を通った後、reset は inflight 0 を待てないので世代を進めない
    r = RecorderState()
    r.writer_enter()
    assert r.writer_closed() is False
    gen_seen = r.writer_generation()
    r.reset_close()
    assert r.reset_wait() is False          # 書き込み中は待てない
    r.reset_deferred += 1
    assert r.generation == gen_seen, "reset must not bump while a writer is in flight"

    # 書き手が抜けた後だけ reset が世代を進める
    r.writer_exit()
    assert r.reset_wait() is True
    r.reset_bump()
    assert r.generation == gen_seen + 1 and all(r.free)

    # reset 後は closed のまま。有効化が false に戻すまで書き込みは入らない
    r.writer_enter()
    assert r.writer_closed() is True
    r.writer_exit()

    # 古い TLS（世代 0）は世代不一致で捨て、再取得する。捨てる際に slotFree を触らない
    r.enable = None
    r.closed = False                        # 有効化が完了した状態を模す
    tls_slot, tls_gen = 0, gen_seen         # 古い TLS
    r.writer_enter()
    assert r.writer_closed() is False
    if r.writer_generation() != tls_gen:
        r.writer_discard_tls()
        assert sum(r.free) == 2, "discarding stale TLS must not free a slot"
        new_slot = r.writer_acquire()
        assert new_slot == 0 and sum(r.free) == 1
    r.writer_exit()
    assert r.inflight == 0


def check_tls_exit():
    r = RecorderState(2)
    # A が slot 0（世代 0）を取って終了（いったん TLS を保持したまま）
    r.writer_enter(); a = r.writer_acquire(); gen_a = r.writer_generation(); r.writer_exit()
    assert a == 0

    # reset 成功 -> 世代 1、全スロット空き。B が slot 0 を取る
    r.reset_close(); assert r.reset_wait() is True; r.reset_bump(); r.closed = False
    r.writer_enter(); b = r.writer_acquire(); assert b == 0 and r.writer_generation() == gen_a + 1; r.writer_exit()

    # 古い TLS（世代 0）の終了処理は slot 0 を解放してはいけない
    assert r.writer_exit_release(a, gen_a) == "stale"
    assert r.free[0] is False, "stale TLS must not free a slot owned by B"

    # 次の書き手 C は別スロットを取り、B と衝突しない
    r.writer_enter(); c = r.writer_acquire(); r.writer_exit()
    assert c == 1 and b != c

    # closed 中の終了処理は触らない
    r2 = RecorderState(1)
    r2.writer_enter(); s0 = r2.writer_acquire(); g0 = r2.writer_generation(); r2.writer_exit()
    r2.reset_close()
    before = list(r2.free)
    assert r2.writer_exit_release(s0, g0) == "closed"
    assert r2.free == before

    # 終了処理が inflight を増やした直後に reset が閉鎖する順序
    r4 = RecorderState(1)
    r4.writer_enter(); s4 = r4.writer_acquire(); g4 = r4.writer_generation(); r4.writer_exit()
    r4.writer_exit_enter()               # TLS 終了処理が inflight を 1 増やす
    r4.reset_close()                     # その直後に reset が閉鎖する
    assert r4.reset_wait() is False      # 終了処理が入っているので reset は進めない
    admitted = r4.writer_exit_admitted()  # 終了処理が closed を読む
    assert admitted is False
    before4 = list(r4.free)
    assert r4.writer_exit_finish(s4, g4, admitted) == "closed"
    assert r4.free == before4 and r4.inflight == 0
    assert r4.reset_wait() is True
    r4.reset_bump()
    assert r4.generation == g4 + 1

    # 世代が一致していれば解放する
    r3 = RecorderState(1)
    r3.writer_enter(); s1 = r3.writer_acquire(); g1 = r3.writer_generation(); r3.writer_exit()
    assert r3.writer_exit_release(s1, g1) == "released" and r3.free[s1] is True


def check_per_ring_tls():
    """TLS のスロットと世代がリング種別ごとに独立であること（2.6）。"""
    rings = {"entry": RecorderState(2), "tick": RecorderState(1)}
    tls = {}
    for name, r in rings.items():
        r.writer_enter()
        assert r.writer_closed() is False
        tls[name] = (r.writer_acquire(), r.writer_generation())
        r.writer_exit()
    assert tls == {"entry": (0, 0), "tick": (0, 0)}, tls   # 種別が違えば同じ番号でよい

    # entry の inflight は tick の reset 判定に影響しない
    rings["entry"].writer_enter()
    assert rings["tick"].reset_wait() is True
    rings["entry"].writer_exit()

    # 種別ごとに reset し、古い TLS を種別単位で取り直す
    for r in rings.values():
        r.reset_close()
        assert r.reset_wait() is True
        r.reset_bump()
        r.closed = False
    for name, r in rings.items():
        slot, gen = tls[name]
        r.writer_enter()
        if r.writer_generation() != gen:
            r.writer_discard_tls()
            assert sum(r.free) == len(r.free)
            assert r.writer_acquire() == slot
        r.writer_exit()
    assert sum(rings["entry"].free) == 1 and sum(rings["tick"].free) == 0   # 取得済み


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
        assert abs(parts["residual"]) < 1e-9, parts
        assert all(v >= -1e-12 for v in parts.values()), parts
        assert all(v >= 0 for v in counters.values()), counters


if __name__ == "__main__":
    check_example()
    check_endpoints()
    check_attribution()
    check_alignment()
    check_latency_identity()
    check_ebr_split()
    check_epoch_compare()
    check_rt_path()
    check_epoch_zero_valid()
    check_non_timer()
    check_residuals()
    check_reset_order()
    check_per_ring_tls()
    check_tls_exit()
    check_slot_reuse()
    check_ring()
    check_random()
    print("ok: example, 5 endpoints, attribution (4 head states), alignment,"
          " latency identity,"
          " ebr split (immediate/publish-first/reader-first/no-publish/domain/destroy),"
          " wrap-safe epoch compare, epoch zero validity, non-timer split, residuals,"
          " reset order, per-ring tls, tls exit,"
          " rt path fallback,"
          " slot reuse, admission interleavings,"
          " ring reuse, 50000 random cases")
