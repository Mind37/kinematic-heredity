"""Biobot Tierra T8 (tierra-followup-plan.md, experiment 7): a phase diagram of evolutionary behaviour in the model.

Two 2D slices under imprint-builder (the rule with the strongest response in T4-T7), T2's dish otherwise
(hatch cap, life 4,800, N = 128), 8 fresh seeds (500-507) shared by every cell, 200,000 steps:
  fidelity x population    mutation 0, 8, 16, 48, 128 x cells 30,000, 40,000, 60,000, 80,000, 100,000; no cost
  population x selection   cells (as above) x speed cost 0, 250, 500, 750 per mille; mutation 16
The cost-0 column of the second slice is the mutation-16 row of the first. A control (no inheritance) runs at each
cell supply with the same seeds; every outcome is paired by seed against the control at the same cell supply. Its
newborns are random, so the cost does not change them and the cost-0 control serves every cost.

The population dial is narrow: at N = 128 the cell supply moves the steady population from a few bots to about 40
(T2: 14 at 40,000 cells, 36-40 at 80,000-100,000, a ceiling near 46).

Outcomes per cell (speed against the dish's own founders, by tenth of the run; pass marks t >= 2.6 as in T7):
  1 shift        mean of tenths 1-3 minus the control's; reported with its sign (sorting, from T7: the response
                 takes about three tenths)
  2 sustained    the slope over tenths 4-10 minus the control's; a positive pass is continuing improvement, a
                 negative one a decline
  3 assay        the late bots' share of offspring against founder-like bots in T5's late-vs-founder assay, run in
                 the cell's own dish (8 replicates, one source dish each, 40,000 steps); passes above 0.5
  4 persistence  dishes with bots alive at the end; diversification: dishes whose late speed distribution has a
                 bimodality coefficient above 0.555
Heuristic: per dish, N (mean bots alive over tenths 1-3) x s (the selection gradient on speed, relative fitness
per sd, over complete lives born in tenths 1-3, offspring under the recorded parent) x h (the offspring-on-parent
regression of speed over the same births); selection is expected to beat drift above about 1.

Run from alife/research: python analysis/tierra_t8_phase.py [--root runs/tierra-t8-phase-<time>] (resumes: dishes
and assays already saved are skipped). Writes phase.json in the run folder and prints the grids."""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from alife_research import tierra, tierra_runs as tr
from tierra_t5_assay import genomes, measure as assay_measure
from tierra_t6_cost import bimodality

THRESHOLD = 2.6
SEEDS = range(500, 508)
CELLS = (30_000, 40_000, 60_000, 80_000, 100_000)
MUTATIONS = (0, 8, 16, 48, 128)
COSTS = (0, 250, 500, 750)
CHANNEL = tierra.CHANNELS.index("imprint-builder")
DISH = {"life": 4800, "hatch_cap": True, "hatch_mass": 600, "bots": 8}
STEPS = 200_000
ASSAY_STEPS = 40_000
SPEED = 12


def cell_key(cells: int, mutation: int, cost: int) -> str:
    return f"n{cells // 1000}k-m{mutation}-c{cost}"


def cells_grid() -> list[tuple[int, int, int]]:
    grid = [(n, m, 0) for n in CELLS for m in MUTATIONS]
    return grid + [(n, 16, c) for n in CELLS for c in COSTS if c]


def dish_jobs() -> list[dict]:
    jobs = [{"key": f"{cell_key(n, m, c)}-s{s}", "steps": STEPS,
             "params": {**DISH, "cells": n, "mutation": m, "speed_cost": c, "channel": CHANNEL, "seed": s}}
            for n, m, c in cells_grid() for s in SEEDS]
    return jobs + [{"key": f"control-n{n // 1000}k-s{s}", "steps": STEPS,
                    "params": {**DISH, "cells": n, "mutation": 0, "channel": 0, "seed": s}}
                   for n in CELLS for s in SEEDS]


def run(jobs: list[dict], folder: Path, workers: int, save) -> None:
    todo = [j for j in jobs if not (folder / f"{j['key']}.npz").exists()]
    print(f"{len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)
    if not todo:
        return
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, out in enumerate(pool.imap_unordered(tr.simulate, todo), 1):
            save(out)
            print(f"{time.strftime('%H:%M:%S')} {k}/{len(todo)} {out['key']}", flush=True)


def save_dish(folder: Path):
    def save(out: dict) -> None:
        np.savez(folder / f"{out['key']}.npz", births=out["births"], deaths=out["deaths"], steps=out["steps"],
                 params=json.dumps(out["params"]), pile_mean=out["pile_mean"])
    return save


def save_assay(folder: Path):
    def save(out: dict) -> None:
        (folder / f"{out['key']}.json").write_text(json.dumps(assay_measure(out)))
    (folder).mkdir(exist_ok=True)
    return save


def tenths(births: np.ndarray, end: int) -> np.ndarray:
    edges = np.linspace(0, end, 11)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = births[(births[:, 1] > a) & (births[:, 1] <= b), SPEED]
        out.append(s.mean() if len(s) else np.nan)
    return np.array(out) - births[births[:, 1] == 0, SPEED].mean()


def fit(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(y)
    return float(np.polyfit(x[ok], y[ok], 1)[0]) if ok.sum() >= 3 else np.nan


def heuristic(births: np.ndarray, deaths: np.ndarray, end: int) -> dict:
    L = tr.lives(births, deaths, end)
    window = 0.3 * end
    times = np.arange(0, int(window), 1000)
    alive = np.array([((L["born"] <= t) & (L["died"] > t)).sum() for t in times])
    early = (L["born"] <= window) & L["complete"]
    z, w = L["traits"][early, SPEED - 10], L["kids"][early].astype(float)
    if early.sum() < 5 or z.std() == 0 or w.mean() == 0:
        s = np.nan
    else:
        s = float(np.cov(w, z, bias=True)[0, 1] / (w.mean() * z.var()) * z.std())
    kids = (L["born"] > 0) & (L["born"] <= window) & (L["parent"] > 0)
    parents = np.array([L["index"][int(p)] for p in L["parent"][kids]], int)
    zc, zp = births[kids, SPEED].astype(float), births[parents, SPEED].astype(float) if len(parents) else np.array([])
    h = float(np.polyfit(zp, zc, 1)[0]) if len(zp) > 2 and zp.std() > 0 else np.nan
    n = float(alive.mean())
    return {"N": n, "s": s, "h": h, "Nsh": n * s * h if np.isfinite(s) and np.isfinite(h) else np.nan}


def per_dish(d: dict) -> dict:
    births, deaths, end = d["births"], d["deaths"], d["steps"]
    t = tenths(births, end)
    dead = set(deaths[:, 0].tolist())
    alive_end = sum(int(s) not in dead for s in births[:, 0])
    late = births[births[:, 1] > 0.9 * end, SPEED].astype(float)
    return {"t": t, "shift": float(np.nanmean(t[:3])) if np.isfinite(t[:3]).any() else np.nan,
            "sustained": fit(np.arange(4, 11), t[3:]), "alive_end": alive_end,
            "bimodal": bool(bimodality(late) > 0.555) if len(late) >= 4 else False,
            "late_sd": float(late.std()) if len(late) else np.nan, **heuristic(births, deaths, end)}


def paired(rows: dict[int, dict], controls: dict[int, dict], key: str) -> dict:
    v = np.array([r[key] - controls[s][key] for s, r in rows.items()
                  if s in controls and np.isfinite(r[key]) and np.isfinite(controls[s][key])])
    if len(v) < 2:
        return {"mean": float(v.mean()) if len(v) else None, "se": None, "t": None, "n": len(v)}
    se = float(v.std(ddof=1) / np.sqrt(len(v)))
    return {"mean": float(v.mean()), "se": se, "t": float(v.mean() / se) if se > 0 else None, "n": len(v)}


def score(v: dict, two_sided: bool = True) -> str:
    if v["t"] is None:
        return "?"
    if v["t"] >= THRESHOLD:
        return "+"
    if two_sided and v["t"] <= -THRESHOLD:
        return "-"
    return "0"


def assay_jobs(dishes: dict) -> list[dict]:
    jobs = []
    for n, m, c in cells_grid():
        key = cell_key(n, m, c)
        pools = [d["births"][d["births"][:, 1] > 0.9 * d["steps"], 10:15] for s in SEEDS
                 if (d := dishes.get(f"{key}-s{s}")) is not None]
        pools = [p for p in pools if len(p)]
        if not pools:
            continue
        for r in range(len(SEEDS)):
            g = genomes(pools[r % len(pools)], np.random.default_rng(10_000 + r))
            jobs.append({"key": f"{key}|late-vs-founder|{r}", "steps": ASSAY_STEPS,
                         "params": {**DISH, "cells": n, "mutation": m, "speed_cost": c, "channel": CHANNEL,
                                    "seed": 300 + r, "bots": 16, "starts": g["late"][:8] + g["founder"][:8]}})
    return jobs


def load(folder: Path) -> dict[str, dict]:
    out = {}
    for path in sorted(folder.glob("*.npz")):
        z = np.load(path)
        out[path.stem] = {"births": z["births"], "deaths": z["deaths"], "steps": int(z["steps"])}
    return out


def analyze(root: Path) -> dict:
    dishes = load(root / "dishes")
    measured = {k: per_dish(d) for k, d in dishes.items()}
    assays: dict[str, list[float]] = {}
    for path in (root / "assays").glob("*.json"):
        share = json.loads(path.read_text()).get("late_offspring_share")
        assays.setdefault(path.stem.split("|")[0], []).append(share)
    out = {}
    for n in CELLS:
        controls = {s: measured[f"control-n{n // 1000}k-s{s}"] for s in SEEDS if f"control-n{n // 1000}k-s{s}" in measured}
        for m, c in [(m, 0) for m in MUTATIONS] + [(16, c) for c in COSTS if c]:
            key = cell_key(n, m, c)
            rows = {s: measured[f"{key}-s{s}"] for s in SEEDS if f"{key}-s{s}" in measured}
            shares = np.array([x for x in assays.get(key, []) if x is not None and np.isfinite(x)])
            se = float(shares.std(ddof=1) / np.sqrt(len(shares))) if len(shares) > 1 else None
            assay = {"mean": float(shares.mean()) if len(shares) else None, "se": se, "n": len(shares),
                     "t": float((shares.mean() - 0.5) / se) if se else None}
            entry = {"cells": n, "mutation": m, "cost": c, "dishes": len(rows),
                     "shift": paired(rows, controls, "shift"), "sustained": paired(rows, controls, "sustained"),
                     "assay": assay, "persisting": sum(r["alive_end"] > 0 for r in rows.values()),
                     "bimodal": sum(r["bimodal"] for r in rows.values()),
                     "trajectory": np.nanmean([r["t"] for r in rows.values()], axis=0).round(1).tolist(),
                     **{k: tr._mean_se(r[k] for r in rows.values()) for k in ("N", "s", "h", "Nsh", "alive_end",
                                                                               "late_sd")}}
            entry["scores"] = {"shift": score(entry["shift"]), "sustained": score(entry["sustained"]),
                               "assay": score(assay, two_sided=False)}
            out[key] = entry
    out["controls"] = {n: {k: tr._mean_se(measured[f"control-n{n // 1000}k-s{s}"][k] for s in SEEDS
                                          if f"control-n{n // 1000}k-s{s}" in measured) for k in ("N", "alive_end")}
                       for n in CELLS}
    return out


def report(out: dict) -> None:
    f = lambda v, d=0: "-" if v["mean"] is None else f"{v['mean']:+.{d}f}"
    for title, rows, cols, label in (
            ("fidelity x population (mutation down, cells across)", MUTATIONS, CELLS, lambda r, n: cell_key(n, r, 0)),
            ("population x selection (cost down, cells across)", COSTS, CELLS, lambda r, n: cell_key(n, 16, r))):
        print(f"\n{title}\n  cell: shift / sustained slope / assay share  [scores]  alive at end  N.s.h")
        print("  " + "".join(f"{n // 1000:>34}k" for n in cols))
        for r in rows:
            cells = [out[label(r, n)] for n in cols]
            print(f"  {r:>4} " + "".join(
                f"{f(e['shift']):>5}/{f(e['sustained'], 1):>5}/"
                f"{'-' if e['assay']['mean'] is None else format(e['assay']['mean'], '.2f'):>4} "
                f"[{e['scores']['shift']}{e['scores']['sustained']}{e['scores']['assay']}] "
                f"{e['persisting']}/{e['dishes']} {f(e['alive_end'])[1:]:>3} "
                f"{'-' if e['Nsh']['mean'] is None else format(e['Nsh']['mean'], '.1f'):>4}"
                for e in cells))
    print("\ncontrol bots alive at the end by cells:",
          {n: round(v["alive_end"]["mean"] or 0, 1) for n, v in out["controls"].items()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="resume an existing run folder")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    root = Path(args.root) if args.root else Path("runs") / f"tierra-t8-phase-{time.strftime('%Y%m%d-%H%M%S')}"
    (root / "dishes").mkdir(parents=True, exist_ok=True)
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    if not args.analyze_only:
        print(f"{root}: dishes", flush=True)
        run(dish_jobs(), root / "dishes", args.workers, save_dish(root / "dishes"))
        print("assays", flush=True)
        save = save_assay(root / "assays")
        jobs = [j for j in assay_jobs(load(root / "dishes"))
                if not (root / "assays" / f"{j['key']}.json").exists()]
        run_assays = [{**j} for j in jobs]
        if run_assays:
            with mp.get_context("spawn").Pool(args.workers) as pool:
                for k, out in enumerate(pool.imap_unordered(tr.simulate, run_assays), 1):
                    save(out)
                    print(f"{time.strftime('%H:%M:%S')} assay {k}/{len(run_assays)} {out['key']}", flush=True)
    out = analyze(root)
    (root / "phase.json").write_text(json.dumps(out, indent=2, default=float))
    report(out)


if __name__ == "__main__":
    main()
