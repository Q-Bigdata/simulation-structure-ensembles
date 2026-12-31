"""Run the 168 programs of the isolated regeneration experiment.

Each program is run in its own subprocess (run_model.py, mode "iso") twice:
  outputs/runs_isolated         model-specific seed offsets (estimation)
  outputs/runs_isolated_common  common seeds (behavioural fingerprints)

Usage: python -I code/batch_isolated.py
"""
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

CODE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.dirname(CODE)
sys.path.insert(0, CODE)
from batch import seed_offset  # noqa: E402


def run_one(run, system, common, timeout=1500):
    od = os.path.join(REP, "outputs", "runs_isolated_common" if common else "runs_isolated")
    os.makedirs(od, exist_ok=True)
    out = os.path.join(od, f"{run}_{system}.json")
    if os.path.exists(out):
        return run, system, json.load(open(out)).get("status")
    target = os.path.join(REP, "generated_models_isolated", run, f"sys{system}.py")
    off = 0 if common else seed_offset(run, system)
    try:
        subprocess.run([sys.executable, "-I", os.path.join(CODE, "run_model.py"),
                        target, system, "iso", out, str(off)],
                       timeout=timeout, capture_output=True, check=False)
        if not os.path.exists(out):
            json.dump({"target": target, "system": system, "mode": "iso",
                       "status": "fail_error", "reason": "no output (crash)"}, open(out, "w"))
    except subprocess.TimeoutExpired:
        json.dump({"target": target, "system": system, "mode": "iso",
                   "status": "fail_timeout", "reason": f">{timeout}s"}, open(out, "w"))
    return run, system, json.load(open(out)).get("status")


def main():
    plan = list(csv.DictReader(open(os.path.join(REP, "specs", "run_plan_isolated.csv"))))
    jobs = [(r["run"], r["system"], c) for c in (False, True) for r in plan]
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(lambda j: run_one(*j), jobs))
    from collections import Counter
    print(Counter((s, c) for (_, _, s), (_, _, c) in zip(res, jobs)))


if __name__ == "__main__":
    main()
