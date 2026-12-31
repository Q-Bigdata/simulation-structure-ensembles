"""Run one model file in isolation: static check, contract tests, simulations.

Usage: python -I run_model.py <model.py | ref:SYSTEM:reading-json> <system> <mode> <out.json>
mode is "base" (nominal + what-if + design grid), "arm" (nominal only) or "iso" (isolated design).
"""
import json
import sys
import time
import traceback

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness  # noqa: E402
import refsim   # noqa: E402


def main():
    target, system, mode, out_path = sys.argv[1:5]
    seed_offset = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    rec = {"target": target, "system": system, "mode": mode}
    try:
        if target.startswith("ref:"):
            reading = json.loads(target.split(":", 2)[2])
            sim = refsim.make_reference(system, reading)
            rec["static"] = {"bad_imports": [], "model_id": "reference", "has_simulate": True}
        else:
            st = harness.static_check(target)
            rec["static"] = st
            if st["bad_imports"] or not st["has_simulate"]:
                rec["status"] = "fail_static"
                json.dump(rec, open(out_path, "w"))
                return
            mod = harness.load_module(target)
            sim = mod.simulate
        t0 = time.time()
        ok, why = harness.contract_tests(sim, system)
        rec["contract_seconds"] = time.time() - t0
        if not ok:
            rec["status"] = "fail_contract"
            rec["reason"] = why
            json.dump(rec, open(out_path, "w"))
            return
        rec["runs"] = harness.run_all(sim, system, mode, seed_offset)
        rec["status"] = "ok"
    except Exception as e:  # any crash of generated code is a test failure
        rec["status"] = "fail_error"
        rec["reason"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-2000:]
    json.dump(rec, open(out_path, "w"))


if __name__ == "__main__":
    main()
