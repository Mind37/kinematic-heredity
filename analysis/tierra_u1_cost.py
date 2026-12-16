"""Biobot Tierra U1 (tierra-followup2-plan.md, experiment 1): does a mild cost of speed keep adaptation going?

Pre-registered in the plan's Status section (U1) before any dish ran. T2's research dish (hatch cap, life 4,800,
N = 128), 400,000 steps, seeds 600-607 (founders shared by every dish of a seed), three cell supplies (60k, 80k,
100k) and three arms: imprint-builder at mutation 16 with speed cost 0 and with speed cost 250 per mille, and the
no-inheritance control. 72 dishes, then T5's late-vs-founder assay for each inheriting arm and supply (8 x 40,000).

Primary: per seed, the sustained slope (mean newborn speed against the dish's founders, per tenth, over tenths 4-10
of the 400,000-step run) at cost 250 minus cost 0, averaged over the supplies where both dishes have it; the test is
on the 8 seed values and passes at t >= 2.6.

Run from alife/research: python analysis/tierra_u1_cost.py [--root runs/tierra-u1-cost-<time>] (resumes).
Writes u1.json in the run folder and prints the table.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import tierra_u_outcomes as u

SEEDS = u.SEEDS["U1"]
CELLS = (60_000, 80_000, 100_000)
COSTS = (0, 250)
STEPS = 400_000
MUTATION = 16
# Secondary window: T8's hint came from steps 60,000-200,000; in 20 bins of this run those are bins 4-10.
WINDOWS = {"t8_window": (20, 4, 10)}


def arm_key(cells: int, cost: int | None) -> str:
    return f"control-n{cells // 1000}k" if cost is None else f"n{cells // 1000}k-c{cost}"


def arm_params(cells: int, cost: int | None) -> dict:
    if cost is None:
        return {**u.DISH, "cells": cells, "mutation": 0, "channel": 0}
    return {**u.DISH, "cells": cells, "mutation": MUTATION, "speed_cost": cost, "channel": u.CHANNEL}


ARMS = [(n, c) for n in CELLS for c in (*COSTS, None)]


def dish_jobs() -> list[dict]:
    return [{"key": f"{arm_key(n, c)}-s{s}", "steps": STEPS, "params": {**arm_params(n, c), "seed": s}}
            for n, c in ARMS for s in SEEDS]


def analyze(root: Path) -> dict:
    dishes = u.load(root / "dishes")
    m = {k: u.per_dish(d, windows=WINDOWS, price_trait="speed") for k, d in dishes.items()}
    shares = u.load_assays(root / "assays")
    by = lambda c: {(s, n): m[f"{arm_key(n, c)}-s{s}"] for n in CELLS for s in SEEDS if f"{arm_key(n, c)}-s{s}" in m}
    c0, c250, ctl = by(0), by(250), by(None)
    keys = ("shift", "sustained", "t8_window", "late_mean", "price_after_sorting", "price_w1")
    out = {"primary": u.paired(c250, c0, "sustained", strata=CELLS)}
    out["primary"]["score"] = u.score(out["primary"])
    out["pooled"] = {k: u.paired(c250, c0, k, strata=CELLS) for k in keys}
    out["per_supply"] = {}
    for n in CELLS:
        pick = lambda arm: {s: arm[(s, n)] for s in SEEDS if (s, n) in arm}
        a, b, c = pick(c250), pick(c0), pick(ctl)
        out["per_supply"][n] = {
            "c250_vs_c0": {k: u.paired(a, b, k) for k in keys},
            "c250_vs_control": {k: u.paired(a, c, k) for k in ("shift", "sustained", "t8_window")},
            "c0_vs_control": {k: u.paired(b, c, k) for k in ("shift", "sustained", "t8_window")},
            "assay": {cost: u.assay_summary(shares.get(arm_key(n, cost), [])) for cost in COSTS},
            "arms": {name: {"persisting": sum(r["alive_end"] > 0 for r in arm.values()),
                            "alive_end": float(np.mean([r["alive_end"] for r in arm.values()])),
                            "births": float(np.mean([r["births"] for r in arm.values()])),
                            "bimodal": sum(r["bimodal"] for r in arm.values()),
                            "late_near_bounds": float(np.nanmean([r["late_near_bounds"] for r in arm.values()])),
                            "late_mean": float(np.nanmean([r["late_mean"] for r in arm.values()])),
                            "trajectory": np.nanmean([r["t"] for r in arm.values()], axis=0).round(1).tolist()}
                     for name, arm in (("c0", b), ("c250", a), ("control", c)) if arm},
        }
    out["dishes"] = len(dishes)
    return out


def report(out: dict) -> None:
    f = lambda v, d=1: "-" if v["mean"] is None else (
        f"{v['mean']:+.{d}f} ± {v['se']:.{d}f} (t {v['t']:+.2f}, n {v['n']})" if v["t"] is not None else f"{v['mean']:+.{d}f}")
    p = out["primary"]
    print(f"\nPRIMARY  sustained slope, cost 250 minus cost 0, averaged over supplies per seed: {f(p, 2)}  [{p['score']}]")
    print("  seed values:", [round(x, 2) for x in p["seed_values"]])
    print("\npooled over supplies (cost 250 minus cost 0):")
    for k, v in out["pooled"].items():
        print(f"  {k:22} {f(v, 2)}")
    for n, e in out["per_supply"].items():
        print(f"\n{n // 1000}k cells")
        for k, v in e["c250_vs_c0"].items():
            print(f"  c250-c0   {k:22} {f(v, 2)}")
        for name in ("c250_vs_control", "c0_vs_control"):
            print(f"  {name:16} " + "  ".join(f"{k} {f(v)}" for k, v in e[name].items()))
        for cost, v in e["assay"].items():
            print(f"  assay c{cost}: late share {f(v, 2)}")
        for name, a in e["arms"].items():
            print(f"  {name:8} persisting {a['persisting']}/8, alive {a['alive_end']:.1f}, births {a['births']:.0f}, "
                  f"bimodal {a['bimodal']}, near bounds {a['late_near_bounds']:.2f}, trajectory {a['trajectory']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    root = Path(args.root) if args.root else Path("runs") / f"tierra-u1-cost-{time.strftime('%Y%m%d-%H%M%S')}"
    if not args.analyze_only:
        u.run(dish_jobs(), root / "dishes", args.workers, u.save_dish(root / "dishes"))
        dishes = u.load(root / "dishes")
        jobs = []
        for n in CELLS:
            for c in COSTS:
                src = [dishes[f"{arm_key(n, c)}-s{s}"] for s in SEEDS if f"{arm_key(n, c)}-s{s}" in dishes]
                jobs += u.assay_jobs(arm_key(n, c), src, arm_params(n, c))
        (root / "assays").mkdir(parents=True, exist_ok=True)
        u.run(jobs, root / "assays", args.workers, u.save_assay(root / "assays"))
    out = analyze(root)
    (root / "u1.json").write_text(json.dumps(out, indent=2, default=float))
    report(out)


if __name__ == "__main__":
    main()
