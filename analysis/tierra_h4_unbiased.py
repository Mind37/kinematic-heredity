"""Corrected Tierra emergent-heredity confirmation (ideas10 #1 correction / ideas10 #2 cross-check).

Fresh seeds 1200-1207 (8 seeds, disjoint from M0/M1/M2/M4), unbiased stochastic _remix,
reporting both full-run and within-10k-step detrended heritability alongside speed and neutral color climbs.

Arms (40 dishes, T2's dish, background color 128):
  q2c-w0.0   clone founders (speed 60), writeback 0, 200k steps
  q2c-w1.0   clone founders (speed 60), writeback 1, 200k steps
  q3-k0.0    varied founders, shed_nothing, contact 0, 100k steps
  q3-k0.1    varied founders, shed_nothing, contact 0.1, 100k steps
  q3-k1.0    varied founders, shed_nothing, contact 1.0, 100k steps

Pre-registered predictions (from the 2026-12-16 audit):
  - Write-back (q2c-w1.0 vs q2c-w0.0): VANISHES once _remix is unbiased (within-bin h near 0, speed climb near 0).
  - Contact (q3-k0.1 and q3-k1.0 vs q3-k0.0): HOLDS (within-bin h_spd and h_col well above control at >= 3 SE).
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
OUT_DIR = ANALYSIS_DIR.parent / "runs" / "tierra-h4-unbiased-20261216"
SEEDS = list(range(1200, 1208))
BG = [0, 128, 128, 128, 128]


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
    m["arm"] = job["arm"]
    m["seed"] = job["seed"]
    m["steps"] = job["steps"]
    m["wall_s"] = round(wall, 1)
    return m


def _summarize(results: list[dict]) -> dict:
    arms = ["q2c-w0.0", "q2c-w1.0", "q3-k0.0", "q3-k0.1", "q3-k1.0"]
    summary = {}
    for arm in arms:
        rows = [r for r in results if r["arm"] == arm]
        def stat(key):
            vs = np.array([r[key] for r in rows if r[key] is not None and np.isfinite(r[key])], float)
            if not len(vs):
                return {"mean": None, "se": None, "n": 0}
            return {
                "mean": round(float(vs.mean()), 4),
                "se": round(float(vs.std(ddof=1) / np.sqrt(len(vs))), 4) if len(vs) > 1 else 0.0,
                "n": int(len(vs)),
                "vals": [round(float(v), 4) for v in vs],
            }
        summary[arm] = {
            k: stat(k) for k in ("h_spd_full", "h_col_full", "h_spd_bin10k", "h_col_bin10k",
                                 "spd_climb", "col_climb", "turn_climb", "spd_start", "spd_end", "births")
        }

    def contrast(a: str, b: str, key: str) -> dict:
        sa, sb = summary[a][key], summary[b][key]
        diff = sa["mean"] - sb["mean"]
        se = float(np.hypot(sa["se"], sb["se"]))
        z = diff / se if se > 0 else float("inf")
        verdict = "HOLDS" if z >= 3.0 else ("FLIPS" if z <= -3.0 else "VANISHES")
        return {"diff": round(diff, 4), "se": round(se, 4), "z": round(z, 2), "verdict": verdict}

    contrasts = {
        "writeback_h_bin10k": contrast("q2c-w1.0", "q2c-w0.0", "h_spd_bin10k"),
        "writeback_h_full": contrast("q2c-w1.0", "q2c-w0.0", "h_spd_full"),
        "writeback_spd_climb": contrast("q2c-w1.0", "q2c-w0.0", "spd_climb"),
        "writeback_col_climb": contrast("q2c-w1.0", "q2c-w0.0", "col_climb"),
        "contact_0.1_h_bin10k": contrast("q3-k0.1", "q3-k0.0", "h_spd_bin10k"),
        "contact_0.1_h_col_bin10k": contrast("q3-k0.1", "q3-k0.0", "h_col_bin10k"),
        "contact_1.0_h_bin10k": contrast("q3-k1.0", "q3-k0.0", "h_spd_bin10k"),
        "contact_1.0_h_col_bin10k": contrast("q3-k1.0", "q3-k0.0", "h_col_bin10k"),
        "contact_1.0_h_full": contrast("q3-k1.0", "q3-k0.0", "h_spd_full"),
        "contact_1.0_spd_climb": contrast("q3-k1.0", "q3-k0.0", "spd_climb"),
    }
    return {"arms": summary, "contrasts": contrasts}


def main():
    sys.path.insert(0, str(ANALYSIS_DIR))
    from tierra_h2_maps import T2, clone

    jobs = []
    for s in SEEDS:
        c = clone(s)
        for w in (0.0, 1.0):
            jobs.append({
                "key": f"q2c-w{w}-s{s}", "arm": f"q2c-w{w}", "seed": s, "steps": 200_000,
                "params": {**T2, "seed": s, "starts": [c] * T2["bots"]},
                "heredity": {"writeback": w, "background": c},
            })
        for k in (0.0, 0.1, 1.0):
            jobs.append({
                "key": f"q3-k{k}-s{s}", "arm": f"q3-k{k}", "seed": s, "steps": 100_000,
                "params": {**T2, "seed": s},
                "heredity": {"shed_nothing": True, "contact": k, "background": BG},
            })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Running Tierra unbiased _remix confirmation: {len(jobs)} dishes (seeds {SEEDS[0]}-{SEEDS[-1]}) on 8 workers...", flush=True)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    results: list[dict] = []
    with ctx.Pool(8) as pool:
        for r in pool.imap_unordered(_run_one, jobs):
            results.append(r)
            print(
                f"  done {r['key']:<18} | h_full={r['h_spd_full']:+.3f} h_b10k={r['h_spd_bin10k']:+.3f} "
                f"hc_b10k={r['h_col_bin10k']:+.3f} spd_clm={r['spd_climb']:+5.1f} col_clm={r['col_climb']:+5.1f} ({r['wall_s']:.0f}s)",
                flush=True,
            )
    arm_order = ["q2c-w0.0", "q2c-w1.0", "q3-k0.0", "q3-k0.1", "q3-k1.0"]
    results.sort(key=lambda r: (arm_order.index(r["arm"]), r["seed"]))
    wall = time.perf_counter() - t0
    summary = _summarize(results)
    out_path = OUT_DIR / "confirm.json"
    out_path.write_text(json.dumps({
        "total_wall_s": round(wall, 1),
        "seeds": SEEDS,
        "remix": "stochastic_unbiased",
        "summary": summary,
        "results": results,
    }, indent=2))

    print(f"\nTierra confirmation complete in {wall:.1f} s ({wall / 60:.1f} min). Saved to {out_path}\n")
    print(f"{'Arm':<10} {'h_full':>15} {'h_b10k':>15} {'hc_b10k':>15} {'spd_clm':>15} {'col_clm':>15} {'spd_end':>12}")
    print("-" * 102)
    for arm in arm_order:
        s = summary["arms"][arm]
        def fmt(k, p=3):
            return f"{s[k]['mean']:+.{p}f} ± {s[k]['se']:.{p}f}"
        print(
            f"{arm:<10} {fmt('h_spd_full'):>15} {fmt('h_spd_bin10k'):>15} {fmt('h_col_bin10k'):>15} "
            f"{fmt('spd_climb', 1):>15} {fmt('col_climb', 1):>15} {s['spd_end']['mean']:6.1f} ± {s['spd_end']['se']:.1f}"
        )
    print("\nContrasts (>= 3 SE counts):")
    for k, v in summary["contrasts"].items():
        print(f"  {k:<26} diff={v['diff']:+.4f} ± {v['se']:.4f}  z={v['z']:+.2f}  -> {v['verdict']}")


if __name__ == "__main__":
    main()
