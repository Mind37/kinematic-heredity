"""Biobot Tierra U3 (tierra-followup2-plan.md, experiment 3, Decision D option b): a trait without a ceiling.

Pre-registered in the plan's Status section (U3) before any dish ran. Skill (`tierra.py`, research only) is an
integer with no top or floor, carried beside the genome, passed with behavior under imprint-builder and stepping by
+-step at each birth. It multiplies lifespan by 1 + a ln(1 + s) - c s (its tangent below 0), relative to the founders'
skill 0. T2's research dish at 100k cells, imprint-builder, mutation 16, the usual random founders, 400,000 steps,
seeds 620-627. Arms (a = 0.25):
  log-1     payoff, no cost, step 1 (the plan's design (b))
  log-5     payoff, no cost, step 5
  ceiling-5 payoff with cost c = a/6 per level (best value a/c - 1 = 5), step 5
  neutral   no payoff (a = c = 0), step 1. Skill then does nothing, so the dish is the same whatever the step: its
            step-5 path is exactly 5 times its step-1 path, and it serves as the neutral arm for both.
32 dishes.

Primary: the slope of mean newborn skill per tenth over tenths 4-10, log-1 minus neutral, paired by seed; passes at
t >= 2.6, positive. Key secondary (set after the pilot): the same for log-5 minus 5 x neutral; and log-5 minus
ceiling-5 (the plan's direct comparison). Run from alife/research: python analysis/tierra_u3_skill.py [--root ...]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import tierra_u_outcomes as u
from alife_research import tierra_runs as tr

SEEDS = u.SEEDS["U3"]
STEPS = 400_000
A = 0.25
ARMS = {"log-1": (A, 0.0, 1), "log-5": (A, 0.0, 5), "ceiling-5": (A, A / 6, 5), "neutral": (0.0, 0.0, 1)}
SKILL = 15  # column of the augmented birth array


def dish_jobs() -> list[dict]:
    return [{"key": f"{name}-s{s}", "steps": STEPS,
             "params": {**u.DISH, "cells": 100_000, "mutation": 16, "channel": u.CHANNEL, "seed": s,
                        "skill_gain": a, "skill_cost": c, "skill_step": k}}
            for name, (a, c, k) in ARMS.items() for s in SEEDS]


def per_dish(d: dict, scale: int = 1) -> dict:
    births = np.column_stack([d["births"], d["skills"].astype(np.int64) * scale])
    end = d["steps"]
    t = u.trajectory(births, end, SKILL)
    L = tr.lives(d["births"], d["deaths"], end)
    edges = np.linspace(0, end, 11)
    alive = [int(((L["born"] <= b) & ((L["died"] > b) | ~L["complete"])).sum()) for b in edges[1:]]
    per_tenth = [int(((births[:, 1] > a) & (births[:, 1] <= b)).sum()) for a, b in zip(edges[:-1], edges[1:])]
    late = births[births[:, 1] > 0.9 * end, SKILL].astype(float)
    return {"t": t, "sustained": u.slope(t, 4, 10), "early": u.slope(t, 1, 3, minimum=2),
            "late_level": float(np.nanmean(t[7:])), "late_sd": float(late.std()) if len(late) else np.nan,
            "alive": alive, "births": per_tenth, "generations": int(d["births"][:, 6].max()),
            "speed_shift": u.per_dish(d)["shift"], "alive_end": alive[-1]}


def analyze(root: Path) -> dict:
    dishes = u.load(root / "dishes")
    get = lambda name, scale=1: {s: per_dish(dishes[f"{name}-s{s}"], scale) for s in SEEDS
                                 if f"{name}-s{s}" in dishes}
    arms = {name: get(name) for name in ARMS}
    neutral5 = get("neutral", 5)
    out = {"primary": u.paired(arms["log-1"], arms["neutral"], "sustained")}
    out["primary"]["score"] = u.score(out["primary"])
    out["log5_vs_neutral5"] = {k: u.paired(arms["log-5"], neutral5, k) for k in ("sustained", "late_level", "early")}
    out["log5_vs_ceiling5"] = {k: u.paired(arms["log-5"], arms["ceiling-5"], k) for k in ("sustained", "late_level")}
    out["log1_vs_neutral"] = {k: u.paired(arms["log-1"], arms["neutral"], k) for k in ("late_level", "early")}
    out["arms"] = {}
    for name, a in [*arms.items(), ("neutral x5", neutral5)]:
        out["arms"][name] = {
            "trajectory": np.nanmean([r["t"] for r in a.values()], axis=0).round(1).tolist(),
            "sustained": u.t_test(r["sustained"] for r in a.values()),
            "late_level": u.t_test(r["late_level"] for r in a.values()),
            "late_sd": float(np.nanmean([r["late_sd"] for r in a.values()])),
            "alive": np.mean([r["alive"] for r in a.values()], axis=0).round(1).tolist(),
            "births": np.mean([r["births"] for r in a.values()], axis=0).round(0).tolist(),
            "generations": float(np.mean([r["generations"] for r in a.values()])),
            "persisting": sum(r["alive_end"] > 0 for r in a.values()), "dishes": len(a),
            "speed_shift": u.t_test(r["speed_shift"] for r in a.values())}
    out["dishes"] = len(dishes)
    return out


def report(out: dict) -> None:
    f = lambda v, d=2: "-" if v["mean"] is None else (
        f"{v['mean']:+.{d}f} ± {v['se']:.{d}f} (t {v['t']:+.2f}, n {v['n']})" if v.get("t") is not None else f"{v['mean']:+.{d}f}")
    p = out["primary"]
    print(f"\nPRIMARY  skill slope over tenths 4-10, log-1 minus neutral: {f(p)}  [{p['score']}]")
    for title in ("log1_vs_neutral", "log5_vs_neutral5", "log5_vs_ceiling5"):
        print(f"\n{title}")
        for k, v in out[title].items():
            print(f"  {k:12} {f(v)}")
    for name, a in out["arms"].items():
        print(f"\n{name}: persisting {a['persisting']}/{a['dishes']}, generations {a['generations']:.0f}, "
              f"speed shift {f(a['speed_shift'], 1)}")
        print(f"  skill by tenth {a['trajectory']}  (late sd {a['late_sd']:.1f})")
        print(f"  sustained {f(a['sustained'])}; late level {f(a['late_level'], 1)}")
        print(f"  bots alive by tenth {a['alive']}")
        print(f"  births by tenth {a['births']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--replication", action="store_true", help="the registered replication: seeds 720-727")
    args = ap.parse_args()
    global SEEDS
    if args.replication:
        SEEDS = range(SEEDS.start + u.REPLICATION, SEEDS.stop + u.REPLICATION)
    name = "tierra-u3-replication" if args.replication else "tierra-u3-skill"
    root = Path(args.root) if args.root else Path("runs") / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    if not args.analyze_only:
        u.run(dish_jobs(), root / "dishes", args.workers, u.save_dish(root / "dishes"))
    out = analyze(root)
    (root / "u3.json").write_text(json.dumps(out, indent=2, default=float))
    report(out)


if __name__ == "__main__":
    main()
