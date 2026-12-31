"""Run many model files through run_model.py, two at a time, with timeouts.

Two passes are made:
  outputs/runs_common  common seeds for every model (exact fingerprints)
  outputs/runs         model-specific seed offsets (independent streams,
                       used for all estimation)
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

CODE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.dirname(CODE)


def out_dir(common):
    return os.path.join(REP, "outputs", "runs_common" if common else "runs")


def seed_offset(tag, system):
    """Distinct offset per (model, system); 10**9 apart, far larger than any
    seed range used inside harness.run_all."""
    s = "ABCD".index(system)
    if tag.startswith("ref_"):
        sys.path.insert(0, CODE)
        import refsim
        names = [refsim.reading_name(system, r) for r in refsim.READINGS[system]]
        k = 1000 + names.index(tag[4:])
    elif tag.startswith("s"):          # isolated regeneration runs (revision)
        k = 5000 + int(tag[1:])
    else:
        k = int(tag[1:])
    return (k * 4 + s + 1) * 10 ** 9


def run_one(target, system, mode, tag, common=False, timeout=1500):
    od = out_dir(common)
    os.makedirs(od, exist_ok=True)
    out = os.path.join(od, f"{tag}_{system}.json")
    if os.path.exists(out):
        return tag, system, json.load(open(out)).get("status")
    off = 0 if common else seed_offset(tag, system)
    try:
        subprocess.run([sys.executable, "-I", os.path.join(CODE, "run_model.py"),
                        target, system, mode, out, str(off)],
                       timeout=timeout, capture_output=True, check=False)
        if not os.path.exists(out):
            json.dump({"target": target, "system": system, "mode": mode,
                       "status": "fail_error", "reason": "no output (crash)"}, open(out, "w"))
    except subprocess.TimeoutExpired:
        json.dump({"target": target, "system": system, "mode": mode,
                   "status": "fail_timeout", "reason": f">{timeout}s"}, open(out, "w"))
    return tag, system, json.load(open(out)).get("status")


def run_many(jobs, workers=2, common=False):
    """jobs: list of (target, system, mode, tag)."""
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda j: run_one(*j, common=common), jobs))
