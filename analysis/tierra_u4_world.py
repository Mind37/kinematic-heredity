"""Biobot Tierra U4 (tierra-followup2-plan.md, experiment 4): a world that keeps changing.

Pre-registered in the plan's Status section (U4) before any dish ran. The speed cost (`speed_cost`, per mille of
lifespan lost at speed 255) switches between 0 and 750 every P steps (`cost_period`, research only): a bot born in an
even period pays nothing, one born in an odd period pays 750, so the dish starts without the cost. T2's research dish
at 100k cells, imprint-builder, mutation 16, the usual random founders, 400,000 steps, seeds 630-637. Arms:
  switch-10k   P = 10,000 (39 switches)
  switch-25k   P = 25,000 (15 switches): the primary arm
  switch-50k   P = 50,000 (7 switches)
  constant     cost 375 throughout (the time-average), measured at P = 25,000's boundaries: the floor
  control      no inheritance (channel 0), P = 25,000: reference only
40 dishes.

Response to switch j (j = 1 .. n-1, n = 400,000 / P intervals): the absolute change in mean newborn speed from the
last fifth of interval j to the last fifth of interval j+1. A level needs at least 5 births, otherwise it is missing.

Primary: at P = 25,000, per seed R = mean response over switches 6-10 / mean over switches 1-2; tested on log R
across the seeds, with a two-sided 95% interval (t, n - 1). Recurs: the interval for R lies wholly above 0.5.
Shrinks: wholly below 1. Both: shrinks but holds above half. Neither: undecided. A seed missing any of these
responses drops out; fewer than 6 seeds left is undecided. Tracking: the signed late response (the change in the
direction the cost pushes, down when it turns on and up when it turns off, averaged over switches 6-10) minus the
constant arm's at the same boundaries, paired by seed, must reach t >= 2.6, or the verdict is "no tracking at late
switches", whatever R is. (The plan compared absolute responses with the floor; the smoke run, seed 999 outside the
block, showed a constant dish's level wandering 30-80 between intervals, so an absolute response has a large floor
from noise alone. A signed response averages that noise to zero. Changed before any U4 dish.)

Run from alife/research: python analysis/tierra_u4_world.py [--root ...] [--analyze-only] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

import tierra_u_outcomes as u

SEEDS = u.SEEDS["U4"]
STEPS = 400_000
CELLS = 100_000
COST = 750
ARMS = {"switch-10k": (COST, 10_000, u.CHANNEL), "switch-25k": (COST, 25_000, u.CHANNEL),
        "switch-50k": (COST, 50_000, u.CHANNEL), "constant": (COST // 2, 0, u.CHANNEL),
        "control": (COST, 25_000, 0)}
MEASURE_PERIOD = {"constant": 25_000}  # arms without a switch are measured at P = 25,000's boundaries
WINDOWS = {10_000: ((6, 10), (1, 2)), 25_000: ((6, 10), (1, 2)), 50_000: ((5, 7), (1, 2))}  # late, early switches
MIN_BIRTHS = 5


def dish_jobs(seeds=None, steps: int = STEPS, arms=None) -> list[dict]:
    """Jobs for the given seeds and arms; by default the module's current SEEDS and ARMS (read at call time, so the
    --replication override applies)."""
    seeds = SEEDS if seeds is None else seeds
    arms = ARMS if arms is None else arms
    return [{"key": f"{name}-s{s}", "steps": steps,
             "params": {**u.DISH, "cells": CELLS, "mutation": 16, "channel": channel, "seed": s,
                        "speed_cost": cost, "cost_period": period}}
            for name, (cost, period, channel) in arms.items() for s in seeds]


def levels(births: np.ndarray, end: int, period: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per interval: mean and sd of newborn speed over its last fifth, and the births there (NaN if too few)."""
    n = end // period
    mean, sd, count = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)
    for k in range(n):
        a, b = k * period + 0.8 * period, (k + 1) * period
        x = births[(births[:, 1] > a) & (births[:, 1] <= b), u.SPEED].astype(float)
        count[k] = len(x)
        if len(x) >= MIN_BIRTHS:
            mean[k], sd[k] = x.mean(), x.std()
    return mean, sd, count


def lags(births: np.ndarray, end: int, period: int, level: np.ndarray, bins: int = 10) -> list[float]:
    """Per switch, the fraction of the next interval until newborn speed (in tenths of it) first passes halfway
    from the old level to the new one; NaN if it never does or a level is missing."""
    out = []
    for j in range(1, len(level)):
        old, new = level[j - 1], level[j]
        if not (np.isfinite(old) and np.isfinite(new)) or old == new:
            out.append(np.nan)
            continue
        half, lag = (old + new) / 2, np.nan
        for i in range(bins):
            a, b = j * period + i * period / bins, j * period + (i + 1) * period / bins
            x = births[(births[:, 1] > a) & (births[:, 1] <= b), u.SPEED]
            if len(x) and (x.mean() - half) * np.sign(new - old) >= 0:
                lag = (i + 1) / bins
                break
        out.append(lag)
    return out


def window_mean(r: np.ndarray, first: int, last: int) -> float:
    """Mean response over switches first..last (1-indexed); NaN if any is missing or out of range."""
    if last > len(r):
        return np.nan
    w = r[first - 1:last]
    return float(w.mean()) if np.isfinite(w).all() else np.nan


def per_dish(d: dict, period: int) -> dict:
    b, end = d["births"], d["steps"]
    level, sd, count = levels(b, end, period)
    signed = np.diff(level)
    r = np.abs(signed)
    late_w, early_w = WINDOWS.get(period, ((6, 10), (1, 2)))
    late, early = window_mean(r, *late_w), window_mean(r, *early_w)
    # cost turns on at odd switches (into an odd period) and off at even ones; expected direction: down, then up
    expected = np.array([-1 if j % 2 else 1 for j in range(1, len(level))])
    toward = signed * expected  # positive: moved the way the cost points
    agree = [float(np.sign(s) == e) for s, e in zip(signed, expected) if np.isfinite(s) and s != 0]
    edges = np.linspace(0, end, 11)
    return {"level": level.round(1).tolist(), "sd": sd.round(1).tolist(), "count": count.tolist(),
            "response": r.round(2).tolist(), "late": late, "early": early, "toward": toward.round(2).tolist(),
            "late_signed": window_mean(toward, *late_w), "early_signed": window_mean(toward, *early_w),
            "log_r": float(np.log(late / early)) if np.isfinite(late) and np.isfinite(early) and late > 0 and early > 0
            else np.nan,
            "all": float(np.nanmean(r)) if np.isfinite(r).any() else np.nan,
            "direction": float(np.mean(agree)) if agree else np.nan,
            "lag": float(np.nanmean(lags(b, end, period, level))) if len(level) > 1 else np.nan,
            "sd_early": float(np.nanmean(sd[:2])), "sd_late": float(np.nanmean(sd[5:10])) if len(sd) > 5 else np.nan,
            "births": [int(((b[:, 1] > a) & (b[:, 1] <= c)).sum()) for a, c in zip(edges[:-1], edges[1:])],
            "generations": int(b[:, 6].max())}


def ratio_test(values: list[float]) -> dict:
    """The interval for R from log R across seeds, and the registered verdict (without the tracking condition)."""
    v = np.array([x for x in values if np.isfinite(x)])
    out = {"n": len(v), "log_r": v.round(3).tolist()}
    if len(v) < 6:
        return {**out, "verdict": "undecided (fewer than 6 seeds)"}
    m, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
    q = float(stats.t.ppf(0.975, len(v) - 1))
    lo, hi = np.exp(m - q * se), np.exp(m + q * se)
    recurs, shrinks = lo > 0.5, hi < 1
    verdict = ("shrinks but holds above half" if recurs and shrinks else "recurs" if recurs
               else "shrinks" if shrinks else "undecided")
    return {**out, "R": float(np.exp(m)), "low": float(lo), "high": float(hi), "verdict": verdict}


def analyze(root: Path) -> dict:
    dishes = u.load(root / "dishes")
    arms = {}
    for name, (_, period, _) in ARMS.items():
        P = MEASURE_PERIOD.get(name, period)
        arms[name] = {s: per_dish(dishes[f"{name}-s{s}"], P) for s in SEEDS if f"{name}-s{s}" in dishes}
    out = {"primary": ratio_test([r["log_r"] for r in arms["switch-25k"].values()])}
    track = u.paired(arms["switch-25k"], arms["constant"], "late_signed")
    out["tracking_late"] = track
    out["tracking_early"] = u.paired(arms["switch-25k"], arms["constant"], "early_signed")
    out["absolute_vs_floor"] = {k: u.paired(arms["switch-25k"], arms["constant"], k) for k in ("early", "late")}
    tracked = track["t"] is not None and track["t"] >= u.THRESHOLD
    out["primary"]["tracking"] = tracked
    out["primary"]["final"] = out["primary"]["verdict"] if tracked else "no tracking at late switches"
    out["secondary"] = {name: ratio_test([r["log_r"] for r in arms[name].values()])
                        for name in ("switch-10k", "switch-50k", "control") if name in arms}
    out["arms"] = {}
    for name, a in arms.items():
        rows = list(a.values())
        mean = lambda key: np.nanmean([r[key] for r in rows], axis=0).round(1).tolist()
        out["arms"][name] = {
            "dishes": len(rows), "level": mean("level"), "sd": mean("sd"), "response": mean("response"),
            "early": u.t_test(r["early"] for r in rows), "late": u.t_test(r["late"] for r in rows),
            "toward": mean("toward"), "early_signed": u.t_test(r["early_signed"] for r in rows),
            "late_signed": u.t_test(r["late_signed"] for r in rows),
            "all": u.t_test(r["all"] for r in rows), "direction": u.t_test(r["direction"] for r in rows),
            "lag": u.t_test(r["lag"] for r in rows), "sd_early": u.t_test(r["sd_early"] for r in rows),
            "sd_late": u.t_test(r["sd_late"] for r in rows), "births": mean("births"),
            "generations": float(np.mean([r["generations"] for r in rows])),
            "persisting": sum(r["count"][-1] > 0 for r in rows)}
    out["dishes"] = len(dishes)
    return out


def report(out: dict) -> None:
    f = lambda v, d=2: "-" if v["mean"] is None else (
        f"{v['mean']:+.{d}f} ± {v['se']:.{d}f} (t {v['t']:+.2f}, n {v['n']})" if v.get("t") is not None
        else f"{v['mean']:+.{d}f} (n {v['n']})")
    r = lambda p: (f"R {p['R']:.2f} [{p['low']:.2f}, {p['high']:.2f}], n {p['n']}: {p['verdict']}" if "R" in p
                   else f"n {p['n']}: {p['verdict']}")
    p = out["primary"]
    print(f"\nPRIMARY  P = 25,000, response over switches 6-10 / 1-2: {r(p)}")
    print(f"  tracking at late switches (vs constant): {f(out['tracking_late'])} -> {'yes' if p['tracking'] else 'no'}")
    print(f"  tracking at early switches (vs constant): {f(out['tracking_early'])}")
    print("  absolute response vs constant: " + "  ".join(f"{k} {f(v)}" for k, v in out["absolute_vs_floor"].items()))
    print(f"  FINAL: {p['final']}")
    for name, v in out["secondary"].items():
        print(f"  {name}: {r(v)}")
    for name, a in out["arms"].items():
        print(f"\n{name}: {a['dishes']} dishes, persisting {a['persisting']}, generations {a['generations']:.0f}")
        print(f"  level by interval {a['level']}")
        print(f"  sd by interval    {a['sd']}")
        print(f"  response by switch {a['response']}")
        print(f"  early {f(a['early'], 1)}; late {f(a['late'], 1)}; all {f(a['all'], 1)}")
        print(f"  toward the cost by switch {a['toward']}")
        print(f"  signed early {f(a['early_signed'], 1)}; signed late {f(a['late_signed'], 1)}")
        print(f"  direction agrees {f(a['direction'])}; lag (fraction of interval) {f(a['lag'])}")
        print(f"  sd early {f(a['sd_early'], 1)}; sd late {f(a['sd_late'], 1)}; births by tenth {a['births']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="code check only: seed 999, 100,000 steps, two arms")
    ap.add_argument("--replication", action="store_true",
                    help="the registered replication: seeds 730-737, switch-25k and constant only")
    args = ap.parse_args()
    global SEEDS, ARMS
    if args.smoke:
        SEEDS = [999]
        root = Path(args.root or "runs/tierra-u4-smoke")
        u.run(dish_jobs(SEEDS, 100_000, {k: ARMS[k] for k in ("switch-10k", "constant")}), root / "dishes",
              args.workers, u.save_dish(root / "dishes"))
        d = u.load(root / "dishes")
        for key, dish in d.items():
            m = per_dish(dish, 10_000)
            print(key, {k: m[k] for k in ("response", "toward", "early", "early_signed", "log_r", "direction", "lag")})
        return
    if args.replication:
        SEEDS = range(SEEDS.start + u.REPLICATION, SEEDS.stop + u.REPLICATION)
        ARMS = {k: ARMS[k] for k in ("switch-25k", "constant")}
    name = "tierra-u4-replication" if args.replication else "tierra-u4-world"
    root = Path(args.root) if args.root else Path("runs") / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    if not args.analyze_only:
        u.run(dish_jobs(), root / "dishes", args.workers, u.save_dish(root / "dishes"))
    out = analyze(root)
    (root / "u4.json").write_text(json.dumps(out, indent=2, default=float))
    report(out)


if __name__ == "__main__":
    main()
