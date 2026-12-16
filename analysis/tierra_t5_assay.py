"""Biobot Tierra T5 (tierra-followup-plan.md): do late-run bots out-reproduce founder-like bots, and by more than
their speed alone gives?

Late bots are sampled from the last tenth of T4's runs (imprint and imprint-builder at mutation 16, T2's dish).
Founder-like bots are spheres (as every imprint offspring is) with random behaviour and color, the founders'
distribution. Speed-matched bots are founder-like with their speed set to a late bot's. Each assay starts 16 bots in
T2's dish under the channel the late bots evolved in, at mutation 16, for 40,000 steps:
  late-vs-founder   8 late + 8 founder-like          late-alone      16 late
  late-vs-matched   8 late + 8 speed-matched         founder-alone   16 founder-like
                                                     matched-alone   16 speed-matched
Measures per dish: each group's offspring per starting bot (its founders' direct offspring under the recorded
parent), its share of those offspring, and its share of the lineages alive at the end (bots whose recorded-parent
line goes back to it). Alone: offspring per starting bot and bots alive at the end. A replicate uses the same dish
seed (lattice and starting places) in every assay, and the same sampled genomes.

Run from alife/research: python analysis/tierra_t5_assay.py --source runs/tierra-t4-rules-full-<time>
Writes runs/tierra-t5-assay-<time>/assay.json and prints a table."""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from alife_research import tierra, tierra_runs as tr

CHANNELS = ("imprint", "imprint-builder")
MUTATION = 16
DISH = {"cells": 100_000, "life": 4800, "hatch_cap": True, "hatch_mass": 600, "mutation": MUTATION}
ASSAYS = {"late-vs-founder": ("late", "founder"), "late-vs-matched": ("late", "matched"),
          "late-alone": ("late",), "founder-alone": ("founder",), "matched-alone": ("matched",)}


def late_pools(source: Path) -> dict[str, list[np.ndarray]]:
    """Per channel, per source dish, the genomes of bots born in the last tenth of the run."""
    pools: dict[str, list[np.ndarray]] = {c: [] for c in CHANNELS}
    for d in tr.load_dishes(source):
        name = tierra.CHANNELS[d["params"]["channel"]]
        if name in pools and d["params"]["mutation"] == MUTATION:
            b = d["births"]
            pools[name].append(b[b[:, 1] > 0.9 * d["steps"], 10:15])
    return pools


def genomes(pool: np.ndarray, rng: np.random.Generator) -> dict[str, list[list[int]]]:
    late = pool[rng.choice(len(pool), 16, replace=len(pool) < 16)].tolist()
    founder = [[*tierra.SPHERE, *rng.integers(0, 256, 3).tolist()] for _ in range(16)]
    matched = [[g[0], g[1], late[i][2], g[3], g[4]] for i, g in enumerate(founder)]
    return {"late": late, "founder": founder, "matched": matched}


def jobs_for(pools: dict, replicates: int, steps: int, channels=CHANNELS, assays=tuple(ASSAYS)) -> list[dict]:
    jobs = []
    for channel in channels:
        for r in range(replicates):
            rng = np.random.default_rng(1000 * tierra.CHANNELS.index(channel) + r)
            g = genomes(pools[channel][r % len(pools[channel])], rng)
            for assay in assays:
                groups = ASSAYS[assay]
                starts = g[groups[0]][:8] + g[groups[1]][:8] if len(groups) == 2 else g[groups[0]]
                jobs.append({"key": f"{channel}|{assay}|{r}", "steps": steps,
                             "params": {**DISH, "channel": tierra.CHANNELS.index(channel), "seed": 300 + r, "bots": 16,
                                        "starts": starts}})
    return jobs


def measure(out: dict) -> dict:
    """Per group (first 8 starting bots, last 8; or all 16 alone): offspring per starting bot, share of founders'
    offspring, share of the lineages alive at the end."""
    _, assay, _ = out["key"].split("|")
    births, deaths = out["births"], out["deaths"]
    groups = ASSAYS[assay]
    founder_group = np.where(np.arange(16) < 8, 0, 1) if len(groups) == 2 else np.zeros(16, int)
    rows = tr.founder_rows(births)
    is_founder = births[:, 1] == 0
    slot_group = {int(births[i, 0]): founder_group[i] for i in np.flatnonzero(is_founder)}
    kids = np.array([slot_group.get(int(p), -1) for p in births[:, 2]])
    dead = set(deaths[:, 0].tolist())
    alive = np.array([int(s) not in dead for s in births[:, 0]])
    line = np.where(rows < 16, founder_group[np.minimum(rows, 15)], -1)
    result = {"alive_end": int(alive.sum()), "births": int((births[:, 1] > 0).sum())}
    for k, name in enumerate(groups):
        n = int((founder_group == k).sum())
        result[f"{name}_offspring_per_bot"] = float((kids == k).sum() / n)
        result[f"{name}_lineage_share"] = float((alive & (line == k)).sum() / max(alive.sum(), 1))
    if len(groups) == 2:
        a, b = (kids == 0).sum(), (kids == 1).sum()
        result[f"{groups[0]}_offspring_share"] = float(a / (a + b)) if a + b else float("nan")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="T4's run folder")
    ap.add_argument("--replicates", type=int, default=16)
    ap.add_argument("--steps", type=int, default=40_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--channels", nargs="+", default=list(CHANNELS), choices=CHANNELS)
    ap.add_argument("--assays", nargs="+", default=list(ASSAYS), choices=list(ASSAYS))
    args = ap.parse_args()
    jobs = jobs_for(late_pools(Path(args.source)), args.replicates, args.steps, args.channels, args.assays)
    root = Path("runs") / f"tierra-t5-assay-{time.strftime('%Y%m%d-%H%M%S')}"
    root.mkdir(parents=True)
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    results: dict[str, list[dict]] = {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, out in enumerate(pool.imap_unordered(tr.simulate, jobs), 1):
            channel, assay, _ = out["key"].split("|")
            results.setdefault(f"{channel}|{assay}", []).append(measure(out))
            print(f"{k}/{len(jobs)} {out['key']}", flush=True)
    summary = {key: {m: tr._mean_se(r[m] for r in rows) for m in rows[0]} for key, rows in sorted(results.items())}
    (root / "assay.json").write_text(json.dumps({"source": args.source, "steps": args.steps,
                                                 "replicates": args.replicates, "summary": summary}, indent=2))
    f = lambda v: f"{v['mean']:.2f} ± {v['se']:.2f}" if v["se"] is not None else f"{v['mean']:.2f}"
    for key, s in summary.items():
        print(key)
        for m, v in s.items():
            print(f"  {m:32} {f(v)}")


if __name__ == "__main__":
    main()
