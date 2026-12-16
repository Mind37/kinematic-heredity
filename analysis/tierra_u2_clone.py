"""Biobot Tierra U2 (tierra-followup2-plan.md, experiment 2): can new mutations alone carry adaptation?

Pre-registered in the plan's Status section (U2) before any dish ran. Every founder in a dish is one clone: a
sphere's shape (the shape every imprint-builder newborn gets), speed gene 60, turn and color drawn from the seed and
shared. `orphans` is off in every arm, so a pile no bot touched waits for a builder instead of hatching a random bot
(U2's pilot: one such hatch at step 70 brought in a speed-170 bot whose lineage took over a mutation-0 clone).
T2's research dish at 100k cells, 200,000 steps, seeds 610-617, imprint-builder. Arms:
  clone-m0    clonal founders, mutation 0: the baseline; nothing can change
  clone-m4, clone-m16, clone-m48    clonal founders, mutation 4, 16, 48
  varied-m16  the usual random founders, mutation 16: the comparison
  control     clonal founders, no inheritance: reference only (its newborns are random)
48 dishes.

Primary: per dish, the least-squares slope of mean newborn speed (minus the founders') over tenths 1-10; clone-m16
minus clone-m0, paired by seed; passes at t >= 2.6, positive.

Sweeps (secondary): in 40 bins of 5,000 steps, the deepest non-founder bot from which at least half of the bin's
newborns descend, along the recorded parent (the builder). Each distinct such bot is a sweep; its origin is its
birth, its time to 50% the end of the first bin in which half of the newborns descend from it. Its effect on a trait
is its value minus its parent's (the mutation that founded the sweep). Selection shows as sweeps whose speed effects
are positive more often than their color effects (color is a neutral marker that mutates the same way).

Run from alife/research: python analysis/tierra_u2_clone.py [--root runs/tierra-u2-clone-<time>] (resumes).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import tierra_u_outcomes as u
from alife_research import tierra

SEEDS = u.SEEDS["U2"]
CELLS = 100_000
STEPS = 200_000
CLONE_SPEED = 60
ARMS = {"clone-m0": (True, 0, u.CHANNEL), "clone-m4": (True, 4, u.CHANNEL), "clone-m16": (True, 16, u.CHANNEL),
        "clone-m48": (True, 48, u.CHANNEL), "varied-m16": (False, 16, u.CHANNEL), "control": (True, 0, 0)}
TURN, COLOR = u.COLUMN["turn"], u.COLUMN["color"]
SWEEP_BINS = 40


def clone(seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return [*tierra.SPHERE, CLONE_SPEED, int(rng.integers(256)), int(rng.integers(256))]


def dish_jobs() -> list[dict]:
    jobs = []
    for name, (cloned, mutation, channel) in ARMS.items():
        for s in SEEDS:
            params = {**u.DISH, "cells": CELLS, "mutation": mutation, "channel": channel, "seed": s, "orphans": False}
            if cloned:
                params["starts"] = [clone(s)] * u.DISH["bots"]
            jobs.append({"key": f"{name}-s{s}", "steps": STEPS, "params": params})
    return jobs


def sweeps(births: np.ndarray, end: int, bins: int = SWEEP_BINS) -> list[dict]:
    """Distinct deepest non-founder ancestors of at least half of a bin's newborns (see the module docstring)."""
    slot = births[:, 0]
    row = {int(s): i for i, s in enumerate(slot)}
    parent = np.array([row.get(int(p), -1) if p else -1 for p in births[:, 2]])
    gen = births[:, 6]
    edges = np.linspace(0, end, bins + 1)
    found: dict[int, dict] = {}
    for a, b in zip(edges[:-1], edges[1:]):
        kids = np.flatnonzero((births[:, 1] > a) & (births[:, 1] <= b))
        if len(kids) < 4:
            continue
        count: dict[int, int] = {}
        for k in kids:
            i = k
            while i >= 0:
                count[i] = count.get(i, 0) + 1
                i = parent[i]
        half = [i for i, c in count.items() if 2 * c >= len(kids)]
        for i in half:  # first bin in which each ancestor holds half
            if births[i, 1] > 0 and i not in found:
                found[i] = {"fifty": float(b), "deepest": False}
        if not half:  # before the lineages coalesce, no single ancestor holds half
            continue
        deepest = max(half, key=lambda i: gen[i])
        if births[deepest, 1] > 0:
            found[deepest]["deepest"] = True
    out = []
    for i, f in found.items():
        if not f["deepest"]:
            continue
        p = parent[i]
        born = int(births[i, 1])
        out.append({"born": born, "to_fifty": f["fifty"] - born,
                    **{f"d_{name}": float(births[i, c] - births[p, c]) if p >= 0 else np.nan
                       for name, c in (("speed", u.SPEED), ("turn", TURN), ("color", COLOR))}})
    return sorted(out, key=lambda x: x["born"])


def per_dish(d: dict) -> dict:
    births, end = d["births"], d["steps"]
    out = u.per_dish(d, price_trait="speed")
    t = out["t"]
    out["climb"] = u.slope(t, 1, 10)
    out["color_climb"] = u.slope(u.trajectory(births, end, COLOR), 1, 10)
    out["turn_climb"] = u.slope(u.trajectory(births, end, TURN), 1, 10)
    out["late_level"] = float(np.nanmean(t[7:])) if np.isfinite(t[7:]).any() else np.nan  # tenths 8-10
    out["generations"] = int(births[:, 6].max())
    out["sweeps"] = sweeps(births, end)
    complete = __import__("alife_research.tierra_runs", fromlist=["lives"]).lives(births, d["deaths"], end)["complete"]
    from alife_research import tierra_price as tp
    edges = np.linspace(0, end, 6).astype(int)
    out["price_all"] = float(np.nanmean([tp.cohort_price(births, complete, tp.MAPPINGS["recorded"], "speed", a, b)["change"]
                                         for a, b in zip(edges[:-1], edges[1:])]))
    return out


def analyze(root: Path) -> dict:
    dishes = u.load(root / "dishes")
    m = {k: per_dish(d) for k, d in dishes.items()}
    arm = lambda name: {s: m[f"{name}-s{s}"] for s in SEEDS if f"{name}-s{s}" in m}
    base = arm("clone-m0")
    out = {"primary": u.paired(arm("clone-m16"), base, "climb")}
    out["primary"]["score"] = u.score(out["primary"])
    out["primary"]["seed_values"] = [m[f"clone-m16-s{s}"]["climb"] - base[s]["climb"] for s in SEEDS
                                     if s in base and f"clone-m16-s{s}" in m]
    out["arms"] = {}
    for name in ARMS:
        a = arm(name)
        sw = [x for r in a.values() for x in r["sweeps"]]
        sign = lambda key: float(np.mean([x[key] > 0 for x in sw if np.isfinite(x[key]) and x[key] != 0])) \
            if any(np.isfinite(x[key]) and x[key] != 0 for x in sw) else None
        out["arms"][name] = {
            "vs_clone_m0": {k: u.paired(a, base, k) for k in ("climb", "late_level", "shift")},
            "climb": u.t_test(r["climb"] for r in a.values()),
            "color_climb": u.t_test(r["color_climb"] for r in a.values()),
            "abs_color_climb": float(np.nanmean([abs(r["color_climb"]) for r in a.values()])),
            "turn_climb": u.t_test(r["turn_climb"] for r in a.values()),
            "late_level": u.t_test(r["late_level"] for r in a.values()),
            "price_all": u.t_test(r["price_all"] for r in a.values()),
            "trajectory": np.nanmean([r["t"] for r in a.values()], axis=0).round(1).tolist(),
            "persisting": sum(r["alive_end"] > 0 for r in a.values()), "dishes": len(a),
            "alive_end": float(np.mean([r["alive_end"] for r in a.values()])),
            "generations": float(np.mean([r["generations"] for r in a.values()])),
            "sweeps_per_dish": float(np.mean([len(r["sweeps"]) for r in a.values()])),
            "sweep_to_fifty": float(np.mean([x["to_fifty"] for x in sw])) if sw else None,
            "sweep_d_speed": float(np.nanmean([x["d_speed"] for x in sw])) if sw else None,
            "sweep_d_color": float(np.nanmean([x["d_color"] for x in sw])) if sw else None,
            "sweep_speed_up_share": sign("d_speed"), "sweep_color_up_share": sign("d_color"),
            "sweeps": len(sw),
        }
    out["dishes"] = len(dishes)
    return out


def report(out: dict) -> None:
    f = lambda v, d=2: "-" if v["mean"] is None else (
        f"{v['mean']:+.{d}f} ± {v['se']:.{d}f} (t {v['t']:+.2f}, n {v['n']})" if v.get("t") is not None else f"{v['mean']:+.{d}f}")
    p = out["primary"]
    print(f"\nPRIMARY  speed slope over tenths 1-10, clone-m16 minus clone-m0: {f(p)}  [{p['score']}]")
    print("  seed values:", [round(x, 2) for x in p["seed_values"]])
    for name, a in out["arms"].items():
        print(f"\n{name}: persisting {a['persisting']}/{a['dishes']}, alive {a['alive_end']:.1f}, generations "
              f"{a['generations']:.0f}")
        print(f"  speed trajectory {a['trajectory']}")
        print(f"  climb {f(a['climb'])}; late level {f(a['late_level'], 1)}; Price per cohort {f(a['price_all'])}")
        print(f"  vs clone-m0: " + "  ".join(f"{k} {f(v)}" for k, v in a["vs_clone_m0"].items()))
        print(f"  drift check: color climb {f(a['color_climb'])} (mean |color climb| {a['abs_color_climb']:.2f}); "
              f"turn climb {f(a['turn_climb'])}")
        g = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
        print(f"  sweeps {a['sweeps']} ({a['sweeps_per_dish']:.1f} per dish), origin to 50% {g(a['sweep_to_fifty'], 0)} "
              f"steps; founding mutation: speed {g(a['sweep_d_speed'])}, color {g(a['sweep_d_color'])}; "
              f"share positive: speed {g(a['sweep_speed_up_share'])}, color {g(a['sweep_color_up_share'])}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--replication", action="store_true",
                    help="the registered replication: seeds 710-717, the primary's two arms only")
    args = ap.parse_args()
    global SEEDS, ARMS
    if args.replication:
        SEEDS = range(SEEDS.start + u.REPLICATION, SEEDS.stop + u.REPLICATION)
        ARMS = {k: ARMS[k] for k in ("clone-m0", "clone-m16")}
    name = "tierra-u2-replication" if args.replication else "tierra-u2-clone"
    root = Path(args.root) if args.root else Path("runs") / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    if not args.analyze_only:
        u.run(dish_jobs(), root / "dishes", args.workers, u.save_dish(root / "dishes"))
    out = analyze(root)
    (root / "u2.json").write_text(json.dumps(out, indent=2, default=float))
    report(out)


if __name__ == "__main__":
    main()
