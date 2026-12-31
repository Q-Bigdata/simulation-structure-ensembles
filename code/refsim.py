"""Reference simulators for the four benchmark systems.

Each simulator implements every structural reading considered in the paper,
selected by keyword flags.  The *true* reading of each system (the one that
generates the synthetic "real-world" data) is given in TRUTH.

All simulators share the contract given to the LLM generators:
    simulate(params: dict, seed: int) -> dict of two floats
"""
from __future__ import annotations

import heapq
from collections import deque

import numpy as np

# ---------------------------------------------------------------------------
# True structural readings and true input parameters
# ---------------------------------------------------------------------------
TRUTH = {
    "A": dict(line="jsq", patience="renege"),
    "B": dict(prio="nonpreempt", followup="rejoin_repeat"),
    "C": dict(batch="greedy", inspect="single"),
    "D": dict(review="position", shortage="lost"),
}
THETA_TRUE = {
    "A": {"arrival_rate": 27.0, "mean_service": 6.0},
    "B": {"arrival_rate": 5.5, "mean_service": 15.0},
    "C": {"arrival_rate": 4.0, "cycle_time": 40.0},
    "D": {"mean_demand": 8.0},
}
KPIS = {
    "A": ("mean_wait", "frac_lost"),
    "B": ("mean_time_nonurgent", "mean_wait_urgent"),
    "C": ("mean_flow_time", "mean_batch_size"),
    "D": ("fill_rate", "mean_on_hand"),
}
# Reading grids: every combination is a reference model
READINGS = {
    "A": [dict(line=l, patience=p) for l in ("jsq", "pooled", "random")
          for p in ("renege", "balk")],
    "B": [dict(prio=p, followup=f) for p in ("nonpreempt", "preempt")
          for f in ("rejoin_repeat", "rejoin_once", "immediate_repeat",
                    "immediate_once")],
    # (inspecting a whole batch together in 6 minutes is behaviourally
    #  identical to the parallel reading and is therefore not listed)
    "C": [dict(batch=b, inspect=i) for b in ("greedy", "full")
          for i in ("single", "parallel")],
    "D": [dict(review=r, shortage=s) for r in ("position", "onhand")
          for s in ("lost", "backorder")],
}


def reading_name(system: str, r: dict) -> str:
    return "+".join(str(r[k]) for k in sorted(r))


def _poisson_arrivals(rng, rate_per_min, horizon):
    out = []
    t = 0.0
    if rate_per_min <= 0:
        return out
    while True:
        t += rng.exponential(1.0 / rate_per_min)
        if t >= horizon:
            return out
        out.append(t)


# ---------------------------------------------------------------------------
# System A: bank branch, three tellers, patience 10 minutes
# ---------------------------------------------------------------------------
def sim_A(params, seed, line="jsq", patience="renege"):
    rng = np.random.default_rng(seed)
    lam = params["arrival_rate"] / 60.0
    ms = params["mean_service"]
    T, c, P = 480.0, 3, 10.0
    arr = _poisson_arrivals(rng, lam, T)
    n = len(arr)
    if n == 0:
        return {"mean_wait": 0.0, "frac_lost": 0.0}
    waits = np.zeros(n)
    lost = np.zeros(n, dtype=bool)
    if line == "pooled":
        free = [0.0] * c            # server free times (heap)
        heapq.heapify(free)
        starts = deque()            # start times of joined, not yet started
        for i, a in enumerate(arr):
            if patience == "balk":
                while starts and starts[0] <= a:
                    starts.popleft()
                busy = sum(1 for f in free if f > a)
                if busy >= c:
                    exp_wait = (len(starts) + 1) * ms / c
                    if exp_wait > P:
                        lost[i] = True
                        waits[i] = 0.0
                        continue
            s = max(a, free[0])
            if patience == "renege" and s - a > P:
                lost[i] = True
                waits[i] = P
                continue
            heapq.heapreplace(free, s + rng.exponential(ms))
            waits[i] = s - a
            if patience == "balk":
                starts.append(s)
    else:
        free = [0.0] * c            # per-line server free time
        exits = [[] for _ in range(c)]  # exit times of customers in line
        for i, a in enumerate(arr):
            counts = []
            for k in range(c):
                exits[k] = [e for e in exits[k] if e > a]
                counts.append(len(exits[k]))
            if line == "jsq":
                m = min(counts)
                cand = [k for k in range(c) if counts[k] == m]
                k = cand[rng.integers(len(cand))] if len(cand) > 1 else cand[0]
            else:  # random
                k = int(rng.integers(c))
            if patience == "balk" and counts[k] * ms > P:
                lost[i] = True
                waits[i] = 0.0
                continue
            s = max(a, free[k])
            if patience == "renege" and s - a > P:
                lost[i] = True
                waits[i] = P
                exits[k].append(a + P)
                continue
            d = s + rng.exponential(ms)
            free[k] = d
            exits[k].append(d)
            waits[i] = s - a
    return {"mean_wait": float(waits.mean()), "frac_lost": float(lost.mean())}


# ---------------------------------------------------------------------------
# System B: walk-in clinic, two doctors, two priority classes, follow-ups
# ---------------------------------------------------------------------------
def sim_B(params, seed, prio="nonpreempt", followup="rejoin_repeat"):
    rng = np.random.default_rng(seed)
    lam = params["arrival_rate"] / 60.0
    ms = params["mean_service"]
    T, ndoc, p_urg, p_fu = 600.0, 2, 0.3, 0.2
    arr = _poisson_arrivals(rng, lam, T)
    n = len(arr)
    urgent = rng.random(n) < p_urg
    first_start = np.full(n, np.nan)
    done = np.full(n, np.nan)
    nconsult = np.zeros(n, dtype=int)
    qU, qN = deque(), deque()        # entries: (pid, remaining or None)
    doc_pid = [None] * ndoc
    doc_end = [0.0] * ndoc
    doc_ver = [0] * ndoc
    ev = []                          # (time, seq, kind, data)
    seq = 0
    for i, a in enumerate(arr):
        ev.append((a, seq, "arr", i)); seq += 1
    heapq.heapify(ev)

    def start(d, pid, t, remaining=None):
        nonlocal seq
        if np.isnan(first_start[pid]):
            first_start[pid] = t
        dur = rng.exponential(ms) if remaining is None else remaining
        if remaining is None:
            nconsult[pid] += 1
        doc_pid[d] = pid
        doc_end[d] = t + dur
        doc_ver[d] += 1
        heapq.heappush(ev, (t + dur, seq, "dep", (d, doc_ver[d]))); seq += 1

    def dispatch(t):
        for d in range(ndoc):
            if doc_pid[d] is None:
                if qU:
                    pid, rem = qU.popleft(); start(d, pid, t, rem)
                elif qN:
                    pid, rem = qN.popleft(); start(d, pid, t, rem)

    while ev:
        t, _, kind, data = heapq.heappop(ev)
        if kind == "arr":
            pid = data
            if urgent[pid]:
                qU.append((pid, None))
                if prio == "preempt" and all(p is not None for p in doc_pid):
                    # preempt the non-urgent consult with most time remaining;
                    # it resumes later at the head of the non-urgent line
                    cands = [d for d in range(ndoc) if not urgent[doc_pid[d]]]
                    if cands:
                        d = max(cands, key=lambda dd: doc_end[dd])
                        vp = doc_pid[d]
                        rem = doc_end[d] - t
                        qN.appendleft((vp, rem))
                        doc_pid[d] = None
                        doc_ver[d] += 1  # cancels its departure event
            else:
                qN.append((pid, None))
            dispatch(t)
        else:
            d, ver = data
            if ver != doc_ver[d]:
                continue
            pid = doc_pid[d]
            doc_pid[d] = None
            repeat = followup.endswith("repeat")
            need = (rng.random() < p_fu) and (repeat or nconsult[pid] == 1)
            if need and followup.startswith("immediate"):
                start(d, pid, t)
            elif need:
                (qU if urgent[pid] else qN).append((pid, None))
                dispatch(t)
            else:
                done[pid] = t
                dispatch(t)
    nu = ~urgent
    out_n = float(np.mean(done[nu] - np.asarray(arr)[nu])) if nu.any() else 0.0
    out_u = float(np.mean(first_start[urgent] - np.asarray(arr)[urgent])) if urgent.any() else 0.0
    return {"mean_time_nonurgent": out_n, "mean_wait_urgent": out_u}


# ---------------------------------------------------------------------------
# System C: batch heat-treatment oven with inspection and rework
# ---------------------------------------------------------------------------
def sim_C(params, seed, batch="greedy", inspect="single"):
    rng = np.random.default_rng(seed)
    lam = params["arrival_rate"] / 60.0
    cyc = params["cycle_time"]
    T, cap, t_insp, p_fail = 960.0, 4, 6.0, 0.1
    arr = _poisson_arrivals(rng, lam, T)
    n = len(arr)
    if n == 0:
        return {"mean_flow_time": 0.0, "mean_batch_size": 0.0}
    passed = np.full(n, np.nan)
    buf = deque()
    oven_busy = False
    insp_free = 0.0
    batches = []
    ev = []
    seq = 0
    for i, a in enumerate(arr):
        ev.append((a, seq, "arr", i)); seq += 1
    heapq.heapify(ev)

    def try_start(t):
        nonlocal oven_busy, seq
        if oven_busy or not buf:
            return
        if batch == "full" and len(buf) < cap and t < T:
            return
        k = min(cap, len(buf))
        parts = [buf.popleft() for _ in range(k)]
        batches.append(k)
        oven_busy = True
        heapq.heappush(ev, (t + cyc, seq, "cyc", parts)); seq += 1

    while ev:
        t, _, kind, data = heapq.heappop(ev)
        if kind == "arr":
            buf.append(data)
            try_start(t)
        elif kind == "end_shift":
            try_start(t)
        elif kind == "cyc":
            oven_busy = False
            parts = data
            if inspect == "single":
                for pid in parts:
                    s = max(t, insp_free)
                    insp_free = s + t_insp
                    heapq.heappush(ev, (insp_free, seq, "insp", pid)); seq += 1
            elif inspect == "parallel":
                for pid in parts:
                    heapq.heappush(ev, (t + t_insp, seq, "insp", pid)); seq += 1
            else:  # whole batch inspected together
                for pid in parts:
                    heapq.heappush(ev, (t + t_insp, seq, "insp", pid)); seq += 1
            try_start(t)
        elif kind == "insp":
            pid = data
            if rng.random() < p_fail:
                buf.append(pid)
                try_start(t)
            else:
                passed[pid] = t
        if kind == "arr" and not any(e[2] == "arr" for e in ev):
            # last arrival processed: from the end of the shift on, partial
            # batches may start (relevant only for the full-batch reading)
            heapq.heappush(ev, (T, seq, "end_shift", None)); seq += 1
    flow = passed - np.asarray(arr)
    return {"mean_flow_time": float(np.mean(flow)),
            "mean_batch_size": float(np.mean(batches)) if batches else 0.0}


# ---------------------------------------------------------------------------
# System D: periodic-review (s, S) inventory, 120 days
# ---------------------------------------------------------------------------
def sim_D(params, seed, review="position", shortage="lost"):
    rng = np.random.default_rng(seed)
    mu = params["mean_demand"]
    days, s_lvl, S_lvl, L = 120, 20, 60, 3
    on_hand, backlog = 60, 0
    pipeline = {}                    # arrival day -> qty
    dem = rng.poisson(mu, size=days)
    tot_dem = met = 0
    end_stock = np.zeros(days)
    for t in range(days):
        q = pipeline.pop(t, 0)
        on_hand += q
        if backlog > 0 and on_hand > 0:
            fill = min(backlog, on_hand)
            backlog -= fill
            on_hand -= fill
        d = int(dem[t])
        tot_dem += d
        m = min(d, on_hand)
        met += m
        on_hand -= m
        if shortage == "backorder":
            backlog += d - m
        end_stock[t] = on_hand
        on_order = sum(pipeline.values())
        level = on_hand + on_order - backlog if review == "position" else on_hand
        if level < s_lvl:
            pipeline[t + L] = pipeline.get(t + L, 0) + (S_lvl - level)
    fr = met / tot_dem if tot_dem > 0 else 1.0
    return {"fill_rate": float(fr), "mean_on_hand": float(end_stock.mean())}


SIMS = {"A": sim_A, "B": sim_B, "C": sim_C, "D": sim_D}


def make_reference(system: str, reading: dict):
    f = SIMS[system]

    def simulate(params, seed):
        return f(params, seed, **reading)
    simulate.__name__ = f"ref_{system}_{reading_name(system, reading)}"
    return simulate


def truth_simulator(system: str):
    return make_reference(system, TRUTH[system])
