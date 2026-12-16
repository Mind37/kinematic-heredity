"""Clone-contact check in Tierra (unbiased stochastic _remix, fresh seeds 1200-1207).

Tests whether contact imprinting alone (shed_nothing=True, contact=1.0) can drive cumulative
adaptation from a single slow clone (speed 60, 200k steps) without any write-back or copy rule,
paired seed-for-seed against q2c-w0.0 from runs/tierra-h4-unbiased-20261216/.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np

ANALYSIS_DIR = Path(__file__).resolve().parent
BASE_DIR = ANALYSIS_DIR.parent / "runs" / "tierra-h4-unbiased-20261216"
OUT_DIR = ANALYSIS_DIR.parent / "runs" / "tierra-clone-contact-20261216"
SEEDS = list(range(1200, 1208))


def _run_one(job: dict) -> dict:
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    sys.path.insert(0, str(ANALYSIS_DIR))
    from tierra_remix_audit import _metrics, _patch_tierra_remix
    _patch_tierra_remix("stoch")
    from alife_research import tierra
    from alife_research.tierra_heredity import Heredity, HeredityDish

    p = tierra.TierraParams(**job["params"])
    h = Heredity(**job["heredity"])
    t0 = time.perf_counter()
    dish = HeredityDish.build(p, h)
    dish.advance(job["steps"])
    wall = time.perf_counter() - t0
    b = dish.births_array()

    bdir = OUT_DIR / "births"
    bdir.mkdir(parents=True, exist_ok=True)
    np.save(bdir / f"{job['key']}.npy", b)

    m = _metrics(b, job["steps"])
    m["key"] = job["key"]
    m["seed"] = job["seed"]
    m["steps"] = job["steps"]
    m["wall_s"] = round(wall, 1)
    return m


def main():
    sys.path.insert(0, str(ANALYSIS_DIR))
    from tierra_h2_maps import T2, clone

    jobs = []
    for s in SEEDS:
        c = clone(s)
        jobs.append({
            "key": f"clone-k1.0-s{s}",
            "seed": s,
            "steps": 200_000,
            "params": {**T2, "seed": s, "starts": [c] * T2["bots"]},
            "heredity": {"shed_nothing": True, "contact": 1.0, "background": c},
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Running clone-contact check: {len(jobs)} dishes (seeds {SEEDS[0]}-{SEEDS[-1]}, 200k steps) on 8 workers...", flush=True)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(8) as pool:
        results = list(pool.map(_run_one, jobs))
    results.sort(key=lambda r: r["seed"])
    wall = time.perf_counter() - t0

    # Compare against saved q2c-w0.0 baseline on identical seeds 1200-1207
    base = json.loads((BASE_DIR / "confirm.json").read_text())
    w0_by_seed = {r["seed"]: r for r in base["results"] if r["arm"] == "q2c-w0.0"}

    def stat(vals):
        a = np.array(vals, float)
        return {"mean": round(float(a.mean()), 4), "se": round(float(a.std(ddof=1) / np.sqrt(len(a))), 4), "vals": [round(float(x), 4) for x in a]}

    summary = {k: stat([r[k] for r in results]) for k in ("h_spd_full", "h_spd_bin10k", "h_col_bin10k", "spd_climb", "col_climb", "spd_start", "spd_end", "births")}
    paired_climb = np.array([r["spd_climb"] - w0_by_seed[r["seed"]]["spd_climb"] for r in results], float)
    paired_end = np.array([r["spd_end"] - w0_by_seed[r["seed"]]["spd_end"] for r in results], float)
    paired_h = np.array([r["h_spd_bin10k"] - w0_by_seed[r["seed"]]["h_spd_bin10k"] for r in results], float)
    paired_col = np.array([r["col_climb"] - w0_by_seed[r["seed"]]["col_climb"] for r in results], float)

    def ptest(d):
        m = float(d.mean())
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        t = m / se if se > 0 else float("inf")
        return {"mean": round(m, 4), "se": round(se, 4), "t": round(t, 2)}

    paired = {
        "spd_climb_vs_w0": ptest(paired_climb),
        "spd_end_vs_w0": ptest(paired_end),
        "h_spd_bin10k_vs_w0": ptest(paired_h),
        "col_climb_vs_w0": ptest(paired_col),
    }
    out = {"total_wall_s": round(wall, 1), "seeds": SEEDS, "summary": summary, "paired_vs_q2c_w0": paired, "results": results}
    out_path = OUT_DIR / "clone_contact.json"
    out_path.write_text(json.dumps(out, indent=2))

    print(f"\nClone-contact check complete in {wall:.1f} s ({wall / 60:.1f} min). Saved to {out_path}\n")
    for r in results:
        print(
            f"  s{r['seed']}: h_full={r['h_spd_full']:+.3f} h_b10k={r['h_spd_bin10k']:+.3f} "
            f"hc_b10k={r['h_col_bin10k']:+.3f} spd {r['spd_start']:5.1f}->{r['spd_end']:5.1f} "
            f"spd_clm={r['spd_climb']:+5.1f} col_clm={r['col_climb']:+5.1f} ({r['wall_s']:.0f}s)"
        )
    print("\nSummary (n=8):")
    for k, v in summary.items():
        print(f"  {k:<14} {v['mean']:+.3f} ± {v['se']:.3f}")
    print("\nPaired vs q2c-w0.0 (same seeds 1200-1207):")
    for k, v in paired.items():
        print(f"  {k:<20} {v['mean']:+.3f} ± {v['se']:.3f}  t={v['t']:+.2f}")


if __name__ == "__main__":
    main()
