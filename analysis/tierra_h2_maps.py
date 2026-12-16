"""ideas10-1-plan.md M2: exploratory maps on development seeds 1000-1005 (M4 uses a fresh, disjoint block).

Stages (each dish appended to <root>/dishes.jsonl as it finishes; rerunning with the same --root skips done dishes):
  screen  residence screen: lifespan {2400, 4800, 9600} x hatch mass {400, 600, 900}, plain carry, 2 seeds, 100k steps.
          Picks Q1's two settings (residence times at least 2x apart) and a third for M4
  q2      write-back w in {0, 0.5, 1}, no forgetting, T2's dish:
            varied founders (the usual random genomes), 100k steps
            clone founders (U2's clone: a sphere, speed 60, turn and color from the seed; loose cells start at the
            clone's state), 200k steps, so only developmental noise written back can be selected
  q3      shed-nothing (dying bots' cells carry background), contact k in {0, 0.01, 0.03, 0.1, 0.3, 1}, T2's dish
  q1      memory: halflife in {2500, 5000, 10000, 20000, 40000, 80000, none} at the settings given by --settings
          ("life:hatch_mass,life:hatch_mass"), --q1-steps steps
  q1b     M2b, Q1 redesigned: the same half-lives at lifespans 2400 and 9600, hatch mass 600, 30 lifespans each;
          loose cells' background color 128 (color has no effect on behaviour; this makes it a clean neutral trait)
          and each dish's birth log saved to <root>/births/<key>.npy
  q1c     M2c: lifespan 4800, hatch mass 600, drift base {200, 400, 800} (how fast loose cells spread), half-lives
          {10000, 20000, 40000, 80000, none}, 150k steps, background color 128, birth logs saved
  mix     M2c's spreading measure: the same three bases, plain carry, a central patch of loose cells (radius 12, the
          release radius) tagged at step 30,000, 3 seeds, 90k steps; each dish records the patch's mean squared
          distance from its start every scan (kept every 500 steps in the output)

T2's dish: 100,000 cells, lifespan 4,800, hatch mass 600, hatch cap, mutation 16, 8 founders.

Per dish: heritability (offspring on parent) for speed by builder and last toucher, for turn and color by builder;
Little's residence W; births; bots alive at the end; newborn speed sd and shift (against founders) in the second half;
the slope of mean newborn speed (minus founders') over tenths 1-10, per 100k steps (U2's primary measure).

Run from alife/research:
  python analysis/tierra_h2_maps.py --stages screen,q2,q3 [--root runs/tierra-h2-maps-<time>]
  python analysis/tierra_h2_maps.py --stages q1 --settings 2400:600,9600:600 --root runs/tierra-h2-maps-<time>"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

SEEDS = range(1000, 1006)
T2 = {"cells": 100_000, "life": 4800, "hatch_mass": 600, "hatch_cap": True, "mutation": 16, "bots": 8}
CLONE_SPEED = 60
HALFLIVES = (2500, 5000, 10000, 20000, 40000, 80000, None)


def clone(seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return [0, 128, CLONE_SPEED, int(rng.integers(256)), int(rng.integers(256))]


def jobs_for(stage: str, settings=None, q1_steps: int = 100_000) -> list[dict]:
    jobs = []
    if stage == "screen":
        for life in (2400, 4800, 9600):
            for mass in (400, 600, 900):
                for s in SEEDS[:2]:
                    jobs.append({"key": f"screen-l{life}-m{mass}-s{s}", "steps": 100_000,
                                 "params": {**T2, "life": life, "hatch_mass": mass, "seed": s}, "heredity": {}})
    elif stage == "q2":
        for w in (0.0, 0.5, 1.0):
            for s in SEEDS:
                jobs.append({"key": f"q2-varied-w{w}-s{s}", "steps": 100_000, "params": {**T2, "seed": s},
                             "heredity": {"writeback": w}})
                c = clone(s)
                jobs.append({"key": f"q2-clone-w{w}-s{s}", "steps": 200_000,
                             "params": {**T2, "seed": s, "starts": [c] * T2["bots"]},
                             "heredity": {"writeback": w, "background": c}})
    elif stage == "q3":
        for k in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0):
            for s in SEEDS:
                jobs.append({"key": f"q3-k{k}-s{s}", "steps": 100_000, "params": {**T2, "seed": s},
                             "heredity": {"shed_nothing": True, "contact": k}})
    elif stage == "q1b":
        for life in (2400, 9600):
            for hl in HALFLIVES:
                for s in SEEDS:
                    jobs.append({"key": f"q1b-l{life}-h{hl}-s{s}", "steps": 30 * life, "save_births": True,
                                 "params": {**T2, "life": life, "seed": s},
                                 "heredity": {"halflife": float(hl) if hl else None,
                                              "background": [0, 128, 128, 128, 128]}})
    elif stage == "q1c":
        for base in (200, 400, 800):
            for hl in (10000, 20000, 40000, 80000, None):
                for s in SEEDS:
                    jobs.append({"key": f"q1c-b{base}-h{hl}-s{s}", "steps": 150_000, "save_births": True,
                                 "params": {**T2, "base": base, "seed": s},
                                 "heredity": {"halflife": float(hl) if hl else None,
                                              "background": [0, 128, 128, 128, 128]}})
    elif stage == "mix":
        for base in (200, 400, 800):
            for s in SEEDS[:3]:
                jobs.append({"key": f"mix-b{base}-s{s}", "steps": 90_000, "params": {**T2, "base": base, "seed": s},
                             "heredity": {"patch_at": 30_000}})
    elif stage == "q1":
        for life, mass in settings:
            for hl in HALFLIVES:
                for s in SEEDS:
                    jobs.append({"key": f"q1-l{life}-m{mass}-h{hl}-s{s}", "steps": q1_steps,
                                 "params": {**T2, "life": life, "hatch_mass": mass, "seed": s},
                                 "heredity": {"halflife": float(hl) if hl else None}})
    return jobs


def tenths_slope(births: np.ndarray, end: int) -> float:
    founders = births[births[:, 1] == 0, 12].astype(float).mean()
    edges = np.linspace(0, end, 11)
    means = [births[(births[:, 1] > a) & (births[:, 1] <= b), 12].mean() - founders
             for a, b in zip(edges[:-1], edges[1:]) if ((births[:, 1] > a) & (births[:, 1] <= b)).any()]
    if len(means) < 3:
        return float("nan")
    x = np.arange(len(means), dtype=float)
    return float(np.polyfit(x, means, 1)[0] * 10 * 100_000 / end)  # change per 100k steps


def simulate(job: dict) -> dict:
    from alife_research import tierra
    from alife_research.tierra_heredity import Heredity, HeredityDish, heritability
    params = {**job["params"], "channel": tierra.CHANNELS.index("carry")}
    if "starts" in params:
        params["starts"] = tuple(tuple(g) for g in params["starts"])
    h = {**job["heredity"]}
    if h.get("background") is not None:
        h["background"] = tuple(h["background"])
    t0 = time.time()
    dish = HeredityDish.build(tierra.TierraParams(**params), Heredity(**h))
    dish.advance(job["steps"])
    b = dish.births_array()
    end = dish.t
    if job.get("save_births"):
        folder = Path(job["root"]) / "births"
        folder.mkdir(exist_ok=True)
        np.save(folder / f"{job['key']}.npy", b)
    founders = b[b[:, 1] == 0, 12].astype(float)
    late = b[b[:, 1] > end // 2, 12].astype(float)
    return {"key": job["key"], "params": {k: v for k, v in job["params"].items() if k != "starts"},
            "heredity": job["heredity"], "steps": end, "seconds": round(time.time() - t0, 1),
            "births": int(len(b)), "alive_end": len(dish.bots),
            "h_speed": heritability(b), "h_speed_toucher": heritability(b, by="toucher"),
            "h_turn": heritability(b, "turn"), "h_color": heritability(b, "color"),
            "residence": dish.residence_little(),
            "late_sd": float(late.std()) if len(late) else float("nan"),
            "late_shift": float(late.mean() - founders.mean()) if len(late) else float("nan"),
            "tenths_slope": tenths_slope(b, end),
            **({"patch": [list(row) for row in dish.patch if row[0] - dish.h.patch_at <= 5000 or (row[0] - dish.h.patch_at) % 500 == 0]}
               if dish.h.patch_at is not None else {})}


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--stages", default="screen,q2,q3")
    a.add_argument("--settings", default="")
    a.add_argument("--q1-steps", type=int, default=100_000)
    a.add_argument("--root", default="")
    a.add_argument("--workers", type=int, default=8)
    args = a.parse_args()
    root = Path(args.root) if args.root else Path("runs") / f"tierra-h2-maps-{time.strftime('%Y%m%d-%H%M%S')}"
    root.mkdir(parents=True, exist_ok=True)
    settings = [tuple(int(v) for v in pair.split(":")) for pair in args.settings.split(",") if pair]
    jobs = [j for st in args.stages.split(",") for j in jobs_for(st, settings, args.q1_steps)]
    out = root / "dishes.jsonl"
    done = {json.loads(line)["key"] for line in out.read_text().splitlines()} if out.exists() else set()
    todo = [{**j, "root": str(root)} for j in jobs if j["key"] not in done]
    todo.sort(key=lambda j: -j["steps"])  # long dishes first, so the pool finishes together
    print(f"{root}: {len(jobs)} dishes, {len(done & {j['key'] for j in jobs})} done, {len(todo)} to run", flush=True)
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool, out.open("a") as f:
        for k, r in enumerate(pool.imap_unordered(simulate, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{k}/{len(todo)} {time.time() - t0:.0f}s {r['key']} h={r['h_speed']:.2f} W={r['residence']:.0f}",
                  flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
