"""Biobot Tierra, second follow-up (tierra-followup2-plan.md, U0): the shared outcomes, tests and runner for U1-U9.

T8's outcomes (`tierra_t8_phase.py`), generalized to any trait column and any arm:
  trajectory   mean newborn trait per bin of the run (tenths by default), minus the dish's own founders' mean
  shift        mean of bins 1-3
  sustained    least-squares slope over bins 4-10 (per bin), or any window given as (first, last), numbered from 1
  persistence  bots alive at the end
  bimodal      the late (last tenth) distribution's bimodality coefficient above 0.555, with the share of late values
               within 8 units of a gene bound beside it (T8's clipping artifact at mutation 128)
  Price        the exact cohort decomposition (`tierra_price.cohort_price`) under the recorded parent, per cohort
               (founders, w1-w5), for any trait; `after_sorting` is the mean change over w2-w5
  assay        T5's late-vs-founder assay in any dish, measured by `tierra_t5_assay.measure`
Paired tests: per seed, arm minus baseline, optionally averaged over strata (cell supplies) within each seed first,
so the test is on one value per seed; passes at t >= 2.6 (T7, T8).

Seeds (fresh; the first follow-up used 100-107, 200-215, 300-315 for assays, 400-407 and 500-507): see SEEDS.

Run from alife/research. Dry run, which reproduces T8's phase.json from its saved dishes and assays:
    python analysis/tierra_u_outcomes.py --dry-run runs/tierra-t8-phase-20261101-113251
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from alife_research import tierra, tierra_price as tp, tierra_runs as tr
from tierra_t5_assay import genomes, measure as assay_measure
from tierra_t6_cost import bimodality

THRESHOLD = 2.6
COLUMN = {name: 10 + i for i, name in enumerate(tr.TRAIT_NAMES)}  # birth-array column per trait
SPEED = COLUMN["speed"]
GENE_MAX = 255
# Fresh seeds per milestone, fixed before any U run. A pass is replicated on the milestone's +100 block.
SEEDS = {"U1": range(600, 608), "U2": range(610, 618), "U3": range(620, 628), "U4": range(630, 638),
         "U5": range(640, 648), "U6": range(650, 658), "U7": range(660, 668), "U8": range(670, 678),
         "U9": range(680, 688)}
REPLICATION = 100  # offset: U1's replication seeds are 700-707, and so on
ASSAY_SEED = 900  # assays use 900 + replicate (the first follow-up's assays used 300 + replicate)
DISH = {"life": 4800, "hatch_cap": True, "hatch_mass": 600, "bots": 8}  # T2's research dish (cells set per job)
CHANNEL = tierra.CHANNELS.index("imprint-builder")


# --- per dish ---------------------------------------------------------------------------------------------------

def trajectory(births: np.ndarray, end: int, column: int = SPEED, bins: int = 10) -> np.ndarray:
    """Mean newborn trait per bin of the run, minus the founders' mean (NaN where a bin has no births)."""
    edges = np.linspace(0, end, bins + 1)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = births[(births[:, 1] > a) & (births[:, 1] <= b), column]
        out.append(s.mean() if len(s) else np.nan)
    return np.array(out) - births[births[:, 1] == 0, column].mean()


def slope(t: np.ndarray, first: int, last: int, minimum: int = 3) -> float:
    """Least-squares slope of t over bins first..last (numbered from 1), per bin; NaN with fewer finite bins."""
    x, y = np.arange(first, last + 1), t[first - 1:last]
    ok = np.isfinite(y)
    return float(np.polyfit(x[ok], y[ok], 1)[0]) if ok.sum() >= minimum else np.nan


def near_bounds(x: np.ndarray, margin: int = 8) -> float:
    return float(((x <= margin) | (x >= GENE_MAX - margin)).mean()) if len(x) else np.nan


def price_cohorts(births: np.ndarray, deaths: np.ndarray, end: int, trait: str = "speed") -> dict:
    complete = tr.lives(births, deaths, end)["complete"]
    out = {label: tp.cohort_price(births, complete, tp.MAPPINGS["recorded"], trait, a, b)
           for label, a, b in tp.cohorts(end)}
    later = [out[k]["change"] for k in ("w2", "w3", "w4", "w5")]
    out["after_sorting"] = float(np.nanmean(later)) if np.isfinite(later).any() else np.nan
    return out


def per_dish(d: dict, column: int = SPEED, windows: dict[str, tuple[int, int, int]] | None = None,
             price_trait: str | None = None) -> dict:
    """T8's outcomes for one dish. `windows` adds slopes: name -> (bins, first, last), e.g. ("t8", 20, 4, 10)."""
    births, deaths, end = d["births"], d["deaths"], d["steps"]
    t = trajectory(births, end, column)
    dead = set(deaths[:, 0].tolist())
    late = births[births[:, 1] > 0.9 * end, column].astype(float)
    out = {"t": t, "shift": float(np.nanmean(t[:3])) if np.isfinite(t[:3]).any() else np.nan,
           "sustained": slope(t, 4, 10), "alive_end": sum(int(s) not in dead for s in births[:, 0]),
           "births": int((births[:, 1] > 0).sum()),
           "bimodal": bool(bimodality(late) > 0.555) if len(late) >= 4 else False,
           "late_near_bounds": near_bounds(late), "late_mean": float(late.mean()) if len(late) else np.nan,
           "late_sd": float(late.std()) if len(late) else np.nan}
    for name, (bins, first, last) in (windows or {}).items():
        out[name] = slope(trajectory(births, end, column, bins), first, last)
    if price_trait:
        p = price_cohorts(births, deaths, end, price_trait)
        out["price_after_sorting"] = p["after_sorting"]
        out["price_w1"] = p["w1"]["change"]
    return out


# --- tests ------------------------------------------------------------------------------------------------------

def t_test(v: Iterable[float]) -> dict:
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) < 2:
        return {"mean": float(v.mean()) if len(v) else None, "se": None, "t": None, "n": len(v)}
    se = float(v.std(ddof=1) / np.sqrt(len(v)))
    return {"mean": float(v.mean()), "se": se, "t": float(v.mean() / se) if se > 0 else None, "n": len(v)}


def paired(arm: dict, base: dict, key: str, strata: Iterable | None = None) -> dict:
    """Arm minus baseline per seed. arm and base map (seed) or (seed, stratum) to per-dish outcomes. With strata,
    each seed's differences are averaged over the strata where both are finite, and the test is on the seed values."""
    if strata is None:
        return t_test(arm[s][key] - base[s][key] for s in arm if s in base)
    strata = list(strata)
    seeds = sorted({k[0] for k in arm})
    values, per = [], {}
    for s in seeds:
        d = [arm[(s, x)][key] - base[(s, x)][key] for x in strata if (s, x) in arm and (s, x) in base
             and np.isfinite(arm[(s, x)][key]) and np.isfinite(base[(s, x)][key])]
        per[s] = d
        if d:
            values.append(float(np.mean(d)))
    out = t_test(values)
    out["seed_values"] = values
    return out


def score(v: dict, two_sided: bool = True) -> str:
    if v.get("t") is None:
        return "?"
    if v["t"] >= THRESHOLD:
        return "+"
    if two_sided and v["t"] <= -THRESHOLD:
        return "-"
    return "0"


def assay_summary(shares: Iterable[float]) -> dict:
    s = np.array([x for x in shares if x is not None and np.isfinite(x)])
    se = float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else None
    return {"mean": float(s.mean()) if len(s) else None, "se": se, "n": len(s),
            "t": float((s.mean() - 0.5) / se) if se else None}


# --- jobs, running and loading ----------------------------------------------------------------------------------

def assay_jobs(key: str, dishes: list[dict], params: dict, replicates: int = 8, steps: int = 40_000) -> list[dict]:
    """T5's late-vs-founder assay in a condition's own dish: per replicate, 8 bots from one source dish's last tenth
    against 8 founder-like bots (random behavior, a sphere's shape)."""
    pools = [d["births"][d["births"][:, 1] > 0.9 * d["steps"], 10:15] for d in dishes]
    pools = [p for p in pools if len(p)]
    jobs = []
    for r in range(replicates if pools else 0):
        g = genomes(pools[r % len(pools)], np.random.default_rng(10_000 + r))
        jobs.append({"key": f"{key}|late-vs-founder|{r}", "steps": steps,
                     "params": {**params, "seed": ASSAY_SEED + r, "bots": 16,
                                "starts": g["late"][:8] + g["founder"][:8]}})
    return jobs


def run(jobs: list[dict], folder: Path, workers: int, save: Callable[[dict], None]) -> None:
    """Runs the jobs not already saved in `folder` (resumable), in spawned workers with single-threaded XLA."""
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    folder.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not any(folder.glob(f"{j['key']}.*"))]
    print(f"{folder.name}: {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)
    if not todo:
        return
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, out in enumerate(pool.imap_unordered(tr.simulate, todo), 1):
            save(out)
            eta = (time.time() - t0) / k * (len(todo) - k) / 60
            print(f"{time.strftime('%H:%M:%S')} {k}/{len(todo)} {out['key']} (about {eta:.0f} min left)", flush=True)


def save_dish(folder: Path) -> Callable[[dict], None]:
    def save(out: dict) -> None:
        np.savez(folder / f"{out['key']}.npz", births=out["births"], deaths=out["deaths"], steps=out["steps"],
                 params=json.dumps(out["params"]), pile_mean=out["pile_mean"],
                 skills=out.get("skills", np.zeros(0, np.int32)))
    return save


def save_assay(folder: Path) -> Callable[[dict], None]:
    def save(out: dict) -> None:
        (folder / f"{out['key']}.json").write_text(json.dumps(assay_measure(out)))
    return save


def load(folder: Path) -> dict[str, dict]:
    out = {}
    for path in sorted(folder.glob("*.npz")):
        z = np.load(path)
        out[path.stem] = {"births": z["births"], "deaths": z["deaths"], "steps": int(z["steps"]),
                          "params": json.loads(str(z["params"])),
                          "skills": z["skills"] if "skills" in z.files else None}
    return out


def load_assays(folder: Path) -> dict[str, list[float]]:
    shares: dict[str, list[float]] = {}
    for path in folder.glob("*.json"):
        shares.setdefault(path.stem.split("|")[0], []).append(json.loads(path.read_text()).get("late_offspring_share"))
    return shares


# --- the dry run on T8 ------------------------------------------------------------------------------------------

def dry_run(root: Path) -> int:
    """Recomputes T8's grid (shift, sustained, persistence, bimodality, assay) with this module and compares it with
    T8's own phase.json. Returns the number of mismatches."""
    import tierra_t8_phase as t8
    saved = json.loads((root / "phase.json").read_text())
    dishes = load(root / "dishes")
    measured = {k: per_dish(d, price_trait="speed") for k, d in dishes.items()}
    shares = load_assays(root / "assays")
    bad = 0
    for n in t8.CELLS:
        base = {s: measured[f"control-n{n // 1000}k-s{s}"] for s in t8.SEEDS}
        for m, c in [(m, 0) for m in t8.MUTATIONS] + [(16, c) for c in t8.COSTS if c]:
            key = t8.cell_key(n, m, c)
            arm = {s: measured[f"{key}-s{s}"] for s in t8.SEEDS}
            mine = {"shift": paired(arm, base, "shift"), "sustained": paired(arm, base, "sustained"),
                    "assay": assay_summary(shares.get(key, [])),
                    "persisting": sum(r["alive_end"] > 0 for r in arm.values()),
                    "bimodal": sum(r["bimodal"] for r in arm.values())}
            ref = saved[key]
            for k in ("shift", "sustained", "assay"):
                for f in ("mean", "t"):
                    a, b = mine[k][f], ref[k][f]
                    if (a is None) != (b is None) or (a is not None and not np.isclose(a, b, rtol=1e-9, atol=1e-9)):
                        bad += 1
                        print(f"mismatch {key} {k}.{f}: {a} vs {b}")
            for k in ("persisting", "bimodal"):
                if mine[k] != ref[k]:
                    bad += 1
                    print(f"mismatch {key} {k}: {mine[k]} vs {ref[k]}")
    # The Price split after sorting at cost 0 and 250, mutation 16 (new: T8 didn't report it).
    for c in (0, 250):
        v = [measured[f"{t8.cell_key(n, 16, c)}-s{s}"]["price_after_sorting"] for n in t8.CELLS[2:] for s in t8.SEEDS]
        print(f"Price change per cohort after sorting (w2-w5), mutation 16, cost {c}, 60k-100k: "
              f"{np.nanmean(v):+.2f} (across {np.isfinite(v).sum()} dishes)")
    hint = {s: measured[f"{t8.cell_key(60_000, 16, 250)}-s{s}"] for s in t8.SEEDS}
    print("T8's hint (60k, cost 250, sustained vs control):", paired(hint, {s: measured[f"control-n60k-s{s}"]
                                                                      for s in t8.SEEDS}, "sustained"))
    print(f"{len(saved) - 1} cells compared, {bad} mismatches")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", required=True, help="T8's run folder")
    args = ap.parse_args()
    raise SystemExit(1 if dry_run(Path(args.dry_run)) else 0)


if __name__ == "__main__":
    main()
