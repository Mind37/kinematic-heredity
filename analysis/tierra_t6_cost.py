"""Biobot Tierra T6 (tierra-followup-plan.md): a cost of speed. Does speed still climb to the top of its range, and
can slow and fast bots coexist?

Prediction (written before running). A bot's lifetime output is roughly its rate of winning piles, which rises with
speed and saturates, times its lifespan, which the cost shortens in proportion to speed. That product has an
interior optimum, so speed should settle below the bound: stabilizing selection toward one intermediate speed, not
coexistence. Coexistence of distinct slow and fast types needs negative frequency dependence (fast bots doing best
when rare among slow ones). T5 found speed's advantage is competitive (a larger share of a fixed supply of piles),
which makes that plausible, so the test looks for a bimodal late speed distribution, not only a lower mean.

Imprint and imprint-builder at mutation 16, speed costs 250, 500 and 750 per mille at speed 255, 8 seeds (T4's
seeds, so T4's runs are the no-cost reference), T2's dish, 200,000 steps. Measures per dish: newborn speed against
the dish's own founders by tenth of the run; in the last tenth, the mean and sd of speed and the bimodality
coefficient (skew^2 + 1) / (excess kurtosis + 3 (n - 1)^2 / ((n - 2)(n - 3))), above about 0.555 suggesting two
modes; bots alive; mean realized lifespan of bots that died in the last tenth.

Run from alife/research: python analysis/tierra_t6_cost.py --reference runs/tierra-t4-rules-full-<time>
Saves each dish under runs/tierra-t6-cost-<time>/dishes (readable by tierra-price) and writes cost.json."""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from alife_research import tierra, tierra_runs as tr

CHANNELS = ("imprint", "imprint-builder")
COSTS = (250, 500, 750)
DISH = {"cells": 100_000, "life": 4800, "hatch_cap": True, "hatch_mass": 600, "mutation": 16, "bots": 8}
SPEED = 12  # birth log column


def bimodality(x: np.ndarray) -> float:
    n = len(x)
    if n < 4 or x.std() == 0:
        return float("nan")
    z = (x - x.mean()) / x.std()
    skew, kurt = float(np.mean(z ** 3)), float(np.mean(z ** 4) - 3)
    return (skew ** 2 + 1) / (kurt + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))


def measure(births: np.ndarray, deaths: np.ndarray, end: int) -> dict:
    founders = births[births[:, 1] == 0, SPEED].astype(float)
    edges = np.linspace(0, end, 11)
    trajectory = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = births[(births[:, 1] > a) & (births[:, 1] <= b), SPEED]
        trajectory.append(float(s.mean() - founders.mean()) if len(s) else float("nan"))
    late = births[births[:, 1] > 0.9 * end, SPEED].astype(float)
    born = {int(s): int(t) for s, t in births[:, :2]}
    lifespans = [t - born[int(s)] for s, t in deaths if t > 0.9 * end and born[int(s)] > 0]
    dead = set(deaths[:, 0].tolist())
    return {"trajectory": trajectory, "late_speed": float(late.mean()), "late_sd": float(late.std()),
            "bimodality": bimodality(late), "late_slow_share": float((late < 96).mean()),
            "late_fast_share": float((late >= 192).mean()), "alive_end": int(sum(int(s) not in dead for s in births[:, 0])),
            "lifespan_late": float(np.mean(lifespans)) if lifespans else float("nan"),
            "founders_speed": float(founders.mean())}


def summarize(rows: list[dict]) -> dict:
    out = {k: tr._mean_se(r[k] for r in rows) for k in rows[0] if k != "trajectory"}
    traj = np.array([r["trajectory"] for r in rows])
    out["trajectory"] = np.nanmean(traj, axis=0).round(1).tolist()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="T4's run folder (the no-cost reference, same seeds)")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    jobs = [{"key": f"c{tierra.CHANNELS.index(ch)}-cost{c}-s{s}", "steps": args.steps,
             "params": {**DISH, "channel": tierra.CHANNELS.index(ch), "seed": 100 + s, "speed_cost": c}}
            for ch in CHANNELS for c in COSTS for s in range(args.seeds)]
    root = Path("runs") / f"tierra-t6-cost-{time.strftime('%Y%m%d-%H%M%S')}"
    (root / "dishes").mkdir(parents=True)
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    groups: dict[str, list[dict]] = {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, out in enumerate(pool.imap_unordered(tr.simulate, jobs), 1):
            np.savez(root / "dishes" / f"{out['key']}.npz", births=out["births"], deaths=out["deaths"],
                     steps=out["steps"], params=json.dumps(out["params"]), pile_mean=out["pile_mean"])
            p = out["params"]
            groups.setdefault(f"{tierra.CHANNELS[p['channel']]}/cost{p['speed_cost']}", []).append(
                measure(out["births"], out["deaths"], out["steps"]))
            print(f"{k}/{len(jobs)} {out['key']}", flush=True)
    for d in tr.load_dishes(Path(args.reference)):
        name = tierra.CHANNELS[d["params"]["channel"]]
        if name in CHANNELS and d["params"]["mutation"] == 16 and d["params"]["seed"] < 100 + args.seeds:
            groups.setdefault(f"{name}/cost0", []).append(measure(d["births"], d["deaths"], d["steps"]))
    summary = {k: summarize(v) for k, v in sorted(groups.items())}
    (root / "cost.json").write_text(json.dumps({"reference": args.reference, "summary": summary}, indent=2))
    f = lambda v, d=1: ("-" if v["mean"] is None else f"{v['mean']:.{d}f}"
                        + (f" ± {v['se']:.{d}f}" if v["se"] is not None else ""))
    print(f"{'condition':26} {'late speed':>13} {'late sd':>11} {'bimodality':>12} {'slow/fast':>10} {'alive':>10}"
          f" {'lifespan':>14}  speed vs founders by tenth")
    for k, s in summary.items():
        print(f"{k:26} {f(s['late_speed']):>13} {f(s['late_sd']):>11} {f(s['bimodality'], 2):>12} "
              f"{s['late_slow_share']['mean']:.2f}/{s['late_fast_share']['mean']:.2f} {f(s['alive_end']):>10} "
              f"{f(s['lifespan_late'], 0):>14}  " + " ".join(f"{x:+.0f}" for x in s["trajectory"]))


if __name__ == "__main__":
    main()
