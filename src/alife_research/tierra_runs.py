"""Biobot Tierra sweeps and the evolution measures.

`alife-research tierra-sweep` runs a grid of dishes in worker processes. Each finished dish is saved to
`dishes/<key>.npz` (its birth and death logs) and summarized in one line of `results.jsonl`, so progress shows while
the sweep runs and `--resume` skips dishes already done. When every dish is in, the sweep is analyzed into
`summary.json` and, with `--publish`, the page's `tierra-results.bin`.

Three kinds of sweep (the config's `kind`):
  evolution  channel x mutation x seed, the research test: which heredity produces Darwinian evolution?
  shape      fixed-genome dishes of spheres and of Pac-Men, for calibrating the arena against phase 1's result
             that Pac-Men replicate better
  diagnose   the evolution grid with the dish diagnostics on (tierra.Diagnostics), for finding why populations run
             down (tierra-followup-plan.md T1); analyzed by `analyze_diagnose`

The measures, computed from the logs (bots are asexual, so a parent-offspring slope estimates h^2 directly):
  heritability   for each trait, the slope of offspring on parent; for fitness (offspring count), the same slope
                 among bots that lived out their lives, after subtracting the mean count of bots born in the same
                 window (so a dish-wide boom or bust doesn't read as heritable)
  response       each trait's mean over the last third of births minus the mean of the dish's own founders (the
                 bots alive at step 0). Every condition with a given seed starts from the same founders, whose
                 sample mean is far from the expected 127.5 (eight draws), so the expected baseline mixes founder
                 sampling into the response; it is kept, labeled, as `vs_expected`. Also the paired diagnostic
                 speed minus marker: the speed response less the color marker's in the same dish (a neutral marker
                 linked to behavior can hitchhike with a successful lineage, so this is a diagnostic, not a full
                 drift control). It is left out for carry-over, whose marker isn't neutral: the dish's starting
                 loose cells carry a default genome (sphere, speed 128, turn 128, color 0), and carry-over offspring
                 average their pile's cells, so every trait is pulled towards that material; births in the last third of the run (how productive the dish has become, whoever
                 gets the credit); and the trend of fitness over birth time. Only inherited traits can respond: under the control and
                 imprint, offspring are spheres (mouth 0, size 128) whatever their parents. Fitness, generations and
                 the trend depend on who counts as the parent (the last toucher under imprint, the builder
                 otherwise), which moves credit between cohorts; late births don't, so they are the fairer
                 comparison across channels.
  activity       Bedau-Packard evolutionary activity: genotypes (each trait in four bands) accumulate activity
                 for every step a bot of that genotype is alive. The control channel, where nothing is inherited,
                 is the neutral shadow: a genotype counts as adaptive when its activity beats the 95th percentile
                 of the control's at the same mutation rate.
  phylogeny      deepest generation, founding lineages still alive, how long lineages persist
The control must show no heritability; the summary records whether it does.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from alife_research.runs import Run

TRAIT_NAMES = ("mouth", "size", "speed", "turn", "color")
TRAITS = slice(10, 15)
WINDOW = 2400  # steps: the window for detrending fitness, about one lifespan
LEVELS = 4  # bands per trait for activity genotypes
BINS = 20  # time bins for trajectories


# --- running dishes ---

def simulate(job: dict) -> dict:
    """Runs one dish. Imported lazily so worker processes set their thread limits before JAX loads."""
    from alife_research import tierra
    params = {k: (tuple(v) if k == "start" and v is not None else
                  tuple(tuple(g) for g in v) if k == "starts" and v is not None else v)
              for k, v in job["params"].items()}
    dish = tierra.Dish.create(tierra.TierraParams(**params))
    if job.get("diagnose"):
        dish.diag = tierra.Diagnostics()
    dish.advance(job["steps"])
    out = {"key": job["key"], "params": job["params"], "steps": dish.t, "births": dish.births_array(),
           "deaths": np.array(dish.deaths, np.int32).reshape(-1, 2), "alive": len(dish.bots),
           "pile_mean": np.array(dish.pile_means, np.int32).reshape(-1, 1 + tierra.TRAITS),
           "skills": np.array(dish.skills, np.int32)}
    if dish.diag:
        out["diag"] = dish.diag.array()
    return out


def evolution_jobs(p: dict, seed0: int) -> list[dict]:
    """Every heredity channel at every mutation rate. The control inherits nothing, so mutation can't affect it: it
    runs once, with `control_seeds` seeds, and serves as the control for every mutation rate."""
    base = {k: v for k, v in p.items()
            if k not in ("channels", "mutations", "seeds", "control_seeds", "steps", "kind")}
    jobs = [{"key": f"c0-s{s}", "steps": p["steps"], "params": {**base, "channel": 0, "mutation": 0, "seed": seed0 + s}}
            for s in range(p.get("control_seeds", p["seeds"]))] if 0 in p["channels"] else []
    jobs += [{"key": f"c{c}-m{m}-s{s}", "steps": p["steps"],
              "params": {**base, "channel": c, "mutation": m, "seed": seed0 + s}}
             for c in p["channels"] if c for m in p["mutations"] for s in range(p["seeds"])]
    return jobs


def shape_jobs(p: dict, seed0: int) -> list[dict]:
    jobs = []
    for i, variant in enumerate(p["variants"]):
        for mouth in p["mouths"]:
            for s in range(p["seeds"]):
                jobs.append({"key": f"v{i}-mouth{mouth}-s{s}", "steps": p["steps"],
                             "params": {**variant, "channel": 1, "mutation": 0, "seed": seed0 + s,
                                        "start": [mouth, 128, 128, 128, 0]}})
    return jobs


def run_sweep(run_: Run, workers: int, publish_dir: str | None) -> dict:
    p = dict(run_.config.params)
    kind = p.get("kind", "evolution")
    jobs = (shape_jobs if kind == "shape" else evolution_jobs)(p, run_.config.seed)
    if kind == "diagnose":
        jobs = [{**j, "diagnose": True} for j in jobs]
    dishes = run_.root / "dishes"
    dishes.mkdir(exist_ok=True)
    results = run_.root / "results.jsonl"
    done = {json.loads(line)["key"] for line in results.read_text().splitlines()} if results.exists() else set()
    todo = [j for j in jobs if j["key"] not in done]
    run_.log(f"{kind} sweep: {len(jobs)} dishes, {len(done)} already done, {len(todo)} to run on {workers} workers")
    # One thread per worker: the kernel is small, and spawned workers inherit this before JAX loads.
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, out in enumerate(pool.imap_unordered(simulate, todo), 1):
            np.savez(dishes / f"{out['key']}.npz", births=out["births"], deaths=out["deaths"],
                     steps=out["steps"], params=json.dumps(out["params"]), pile_mean=out["pile_mean"],
                     **({"diag": out["diag"]} if "diag" in out else {}))
            line = {"key": out["key"], "params": out["params"], "steps": out["steps"], "births": len(out["births"]),
                    "deaths": len(out["deaths"]), "alive": out["alive"]}
            with open(results, "a") as f:
                f.write(json.dumps(line) + "\n")
            run_.log(f"{k}/{len(todo)} {out['key']}: {line['births']} births, {line['alive']} alive")
    if kind == "shape":
        summary = analyze_shape(run_.root)
    elif kind == "diagnose":
        summary = analyze_diagnose(run_.root)
    else:
        summary = analyze_evolution(run_.root, publish_dir)
    (run_.root / "summary.json").write_text(json.dumps(summary, indent=2))
    run_.log("summary written")
    return summary


def load_dishes(root: Path) -> list[dict]:
    out = []
    for path in sorted((root / "dishes").glob("*.npz")):
        with np.load(path) as z:
            out.append({"key": path.stem, "births": z["births"], "deaths": z["deaths"], "steps": int(z["steps"]),
                        "params": json.loads(str(z["params"])), "diag": z["diag"] if "diag" in z else None,
                        "pile_mean": z["pile_mean"] if "pile_mean" in z else None})
    return out


# --- measures ---

def lives(births: np.ndarray, deaths: np.ndarray, end: int) -> dict[str, np.ndarray]:
    """Per bot, in birth order: slot, born, died (end if still alive), parent, generation, traits, offspring count,
    and whether its life is complete (it died before the end, so its offspring count is final)."""
    slot = births[:, 0]
    died = np.full(len(births), end)
    index = {int(s): i for i, s in enumerate(slot)}
    for s, t in deaths:
        died[index[int(s)]] = t
    kids = np.bincount([index[int(p)] for p in births[:, 2] if p], minlength=len(births))
    return {"slot": slot, "born": births[:, 1], "died": died, "parent": births[:, 2], "generation": births[:, 6],
            "traits": births[:, TRAITS].astype(float), "kids": kids, "complete": died < end, "index": index}


def slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    """OLS slope of y on x, its standard error and n; nan when x doesn't vary."""
    n = len(x)
    if n < 3 or np.var(x) == 0:
        return float("nan"), float("nan"), n
    if np.var(y) == 0:
        return 0.0, 0.0, n
    b = np.cov(x, y, bias=True)[0, 1] / np.var(x)
    resid = y - y.mean() - b * (x - x.mean())
    se = np.sqrt(resid.var() * n / (n - 2) / (np.var(x) * n))
    return float(b), float(se), n


def heritability(L: dict) -> dict:
    has = np.array([p in L["index"] for p in L["parent"]]) & (L["parent"] > 0)
    child = np.flatnonzero(has)
    parent = np.array([L["index"][int(p)] for p in L["parent"][child]], int)
    out = {}
    for t, name in enumerate(TRAIT_NAMES):
        b, se, n = slope(L["traits"][parent, t], L["traits"][child, t])
        out[name] = {"h2": b, "se": se, "n": n}
    # Fitness: detrended offspring counts, both lives complete.
    window = L["born"] // WINDOW
    resid = L["kids"].astype(float)
    for w in np.unique(window):
        sel = (window == w) & L["complete"]
        if sel.any():
            resid = np.where(window == w, resid - L["kids"][sel].mean(), resid)
    both = L["complete"][child] & L["complete"][parent]
    b, se, n = slope(resid[parent[both]], resid[child[both]])
    out["fitness"] = {"h2": b, "se": se, "n": n}
    return out


EXPECTED = 127.5  # founders draw every trait uniformly from 0-255


def response(L: dict, end: int) -> dict:
    # Against the dish's own founders: conditions sharing a seed share founders, so their sampling noise (about 26
    # units for eight founders) is common to them, not part of any channel's response.
    late = (L["born"] > 0) & (L["born"] >= 2 * end // 3)
    founders = L["born"] == 0
    out = {"founders": {}, "vs_expected": {}}
    for t, name in enumerate(TRAIT_NAMES):
        late_mean = float(L["traits"][late, t].mean()) if late.any() else float("nan")
        out["founders"][name] = float(L["traits"][founders, t].mean())
        out[name] = late_mean - out["founders"][name]
        out["vs_expected"][name] = late_mean - EXPECTED
    out["speed_minus_marker"] = out["speed"] - out["color"]
    b, se, n = slope(L["born"][L["complete"]] / 10_000, L["kids"][L["complete"]].astype(float))
    out["fitness_trend"] = {"per_10k_steps": b, "se": se, "n": n}
    out["late_births"] = int((L["born"] >= 2 * end // 3).sum())
    return out


def trajectories(L: dict, end: int) -> dict[str, np.ndarray]:
    """Per time bin: bots alive at the bin's midpoint, and the mean traits of bots born in the bin."""
    edges = np.linspace(0, end, BINS + 1)
    mid = (edges[:-1] + edges[1:]) / 2
    alive = np.array([((L["born"] <= t) & (L["died"] > t)).sum() for t in mid], float)
    traits = np.full((BINS, len(TRAIT_NAMES)), np.nan)
    for i in range(BINS):
        sel = (L["born"] >= edges[i]) & (L["born"] < edges[i + 1]) & (L["born"] > 0)
        if sel.any():
            traits[i] = L["traits"][sel].mean(axis=0)
    return {"alive": alive, "traits": traits}


def genotypes(L: dict) -> np.ndarray:
    bands = np.minimum(L["traits"].astype(int) * LEVELS // 256, LEVELS - 1)
    return (bands * LEVELS ** np.arange(len(TRAIT_NAMES))).sum(axis=1)


def activity(L: dict, end: int, points: int = BINS) -> dict:
    """Cumulative activity of each genotype (bot-steps alive), sampled at `points` times."""
    g = genotypes(L)
    ids, inverse = np.unique(g, return_inverse=True)
    times = np.linspace(0, end, points + 1)[1:]
    a = np.zeros((len(ids), points))
    for k, t in enumerate(times):
        a[:, k] = np.bincount(inverse, weights=np.clip(np.minimum(L["died"], t) - L["born"], 0, None),
                              minlength=len(ids))
    present = np.array([len(np.unique(g[(L["born"] <= t) & (L["died"] > t)])) for t in times])
    return {"ids": ids, "waves": a, "times": times, "diversity": present, "final": a[:, -1]}


def founder_rows(births: np.ndarray) -> np.ndarray:
    """Per birth, the row of the founder its recorded-parent line goes back to (its own row for a founder, or for
    a birth whose pile nobody touched, which starts a line of its own)."""
    index = {int(s): i for i, s in enumerate(births[:, 0])}
    out = np.arange(len(births))
    for i, p in enumerate(births[:, 2]):
        if p and int(p) in index:
            out[i] = out[index[int(p)]]  # parents are born before their offspring, so already resolved
    return out


def phylogeny(L: dict, end: int) -> dict:
    founder = np.zeros(len(L["slot"]), int)
    for i in range(len(L["slot"])):
        p = L["parent"][i]
        founder[i] = founder[L["index"][int(p)]] if p and int(p) in L["index"] else i
    alive = L["died"] >= end
    last = {}
    for i in range(len(L["slot"])):
        last[founder[i]] = max(last.get(founder[i], 0), int(L["died"][i]))
    parents = L["kids"][L["kids"] > 0]
    return {"max_generation": int(L["generation"].max()),
            "mean_generation_alive": float(L["generation"][alive].mean()) if alive.any() else 0.0,
            "founder_lineages_alive": int(len(np.unique(founder[alive]))),
            "lineage_persistence": float(np.mean(list(last.values()))) / end,
            "children_per_parent": float(parents.mean()) if len(parents) else 0.0,
            "births": int(len(L["slot"])), "extinct": bool(not alive.any())}


# --- analysis ---

def _mean_se(values) -> dict:
    v = np.array([x for x in values if np.isfinite(x)], float)
    if not len(v):
        return {"mean": None, "se": None, "n": 0}
    return {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None,
            "n": int(len(v))}


def analyze_evolution(root: Path, publish_dir: str | None = None) -> dict:
    from alife_research import tierra
    dishes = load_dishes(root)
    measured = []
    for d in dishes:
        L = lives(d["births"], d["deaths"], d["steps"])
        measured.append({"params": d["params"], "steps": d["steps"], "h": heritability(L), "r": response(L, d["steps"]),
                         "phylo": phylogeny(L, d["steps"]), "traj": trajectories(L, d["steps"]),
                         "act": activity(L, d["steps"])})
    control = [m for m in measured if m["params"]["channel"] == 0]
    pooled = np.concatenate([m["act"]["final"] for m in control]) if control else np.array([np.inf])
    threshold = float(np.percentile(pooled, 95))
    control_fitness = _mean_se(m["h"]["fitness"]["h2"] for m in control)
    control_late = _mean_se(m["r"]["late_births"] for m in control)
    groups = [("none", None, control)] if control else []
    for ch in sorted({m["params"]["channel"] for m in measured} - {0}):
        for mut in sorted({m["params"]["mutation"] for m in measured if m["params"]["channel"] == ch}):
            groups.append((tierra.CHANNELS[ch], mut, [m for m in measured
                                                      if m["params"]["channel"] == ch and m["params"]["mutation"] == mut]))
    conditions = []
    for name, mut, group in groups:
        fitness = _mean_se(m["h"]["fitness"]["h2"] for m in group)
        cond = {"channel": name, "mutation": mut, "dishes": len(group),
                "heritability": {k: _mean_se(m["h"][k]["h2"] for m in group) for k in (*TRAIT_NAMES, "fitness")},
                "fitness_vs_control": _difference(fitness, control_fitness),
                "response": {k: _mean_se(m["r"][k] for m in group) for k in TRAIT_NAMES},
                "response_vs_expected": {k: _mean_se(m["r"]["vs_expected"][k] for m in group) for k in TRAIT_NAMES},
                "founders": {k: _mean_se(m["r"]["founders"][k] for m in group) for k in TRAIT_NAMES},
                "speed_minus_marker": _mean_se(m["r"]["speed_minus_marker"] for m in group if name != "carry"),
                "fitness_trend": _mean_se(m["r"]["fitness_trend"]["per_10k_steps"] for m in group),
                "late_births": _mean_se(m["r"]["late_births"] for m in group),
                "late_births_vs_control": _difference(_mean_se(m["r"]["late_births"] for m in group), control_late),
                "phylogeny": {k: _mean_se(m["phylo"][k] for m in group)
                              for k in ("max_generation", "founder_lineages_alive", "lineage_persistence",
                                        "children_per_parent", "births")},
                "extinct": int(sum(m["phylo"]["extinct"] for m in group)),
                "activity_threshold": threshold,
                "adaptive_genotypes": _mean_se((m["act"]["final"] > threshold).sum() for m in group),
                "diversity_end": _mean_se(m["act"]["diversity"][-1] for m in group)}
        conditions.append(cond)
    summary = {"dishes": len(measured), "steps": measured[0]["steps"] if measured else 0, "conditions": conditions,
               "speed_minus_marker_by_channel": by_seed(measured, "speed_minus_marker"),
               "control_check": control_check(conditions)}
    if publish_dir:
        export_results(Path(publish_dir) / "tierra-results.bin", measured, summary)
    return summary


def by_seed(measured: list[dict], key: str) -> dict:
    """A response measure pooled over mutation sizes per channel, with the seed as the unit: each seed's dishes
    (which share founders) are averaged first, then mean and standard error across seeds. Carry-over is left out
    (its marker isn't neutral; see the module docstring)."""
    from alife_research import tierra
    out = {}
    for ch in sorted({m["params"]["channel"] for m in measured} - {tierra.CHANNELS.index("carry")}):
        seeds: dict[int, list[float]] = {}
        for m in measured:
            if m["params"]["channel"] == ch and np.isfinite(m["r"][key]):
                seeds.setdefault(m["params"]["seed"], []).append(m["r"][key])
        out[tierra.CHANNELS[ch]] = _mean_se(np.mean(v) for v in seeds.values())
    return out


def _difference(a: dict, b: dict) -> dict:
    if a["mean"] is None or b["mean"] is None:
        return {"mean": None, "se": None}
    return {"mean": a["mean"] - b["mean"], "se": float(np.hypot(a["se"] or 0, b["se"] or 0))}


def control_check(conditions: list[dict]) -> dict:
    """The control passes nothing on, so every trait's heritability must be indistinguishable from zero (within
    2.5 se, or 0.05). Fitness is left out: parents and offspring hatch near each other and compete for the same
    cells, which correlates their offspring counts without any inheritance. That baseline is reported, and each
    channel's fitness heritability is also given relative to it."""
    failures = []
    for c in conditions:
        if c["channel"] != "none":
            continue
        for k, v in c["heritability"].items():
            if v["mean"] is None or k == "fitness":
                continue
            bound = max(0.05, 2.5 * (v["se"] or 0))
            if abs(v["mean"]) > bound:
                failures.append(f"{k} h2 = {v['mean']:.3f} +- {v['se']:.3f}")
    return {"passed": not failures, "failures": failures}


def export_results(path: Path, measured: list[dict], summary: dict) -> None:
    """Per channel x mutation, mean trajectories across seeds, and one dish's activity waves per channel."""
    from alife_research import tierra
    from alife_research.export import write_export
    arrays = {}
    for c in summary["conditions"]:
        ch = tierra.CHANNELS.index(c["channel"])
        group = [m for m in measured if m["params"]["channel"] == ch
                 and (ch == 0 or m["params"]["mutation"] == c["mutation"])]
        key = c["channel"] if ch == 0 else f"{c['channel']}/m{c['mutation']}"
        arrays[f"{key}/alive"] = np.nanmean([m["traj"]["alive"] for m in group], axis=0).astype(np.float32)
        with np.errstate(all="ignore"):
            arrays[f"{key}/traits"] = np.nanmean([m["traj"]["traits"] for m in group], axis=0).astype(np.float32)
        # The seed with the most births shows the activity waves: its 24 most active genotypes.
        best = max(group, key=lambda m: m["phylo"]["births"])
        order = np.argsort(best["act"]["final"])[::-1][:24]
        arrays[f"{key}/waves"] = best["act"]["waves"][order].astype(np.float32)
    meta = {"kind": "tierra-results", "summary": summary, "traits": list(TRAIT_NAMES), "bins": BINS}
    write_export(path, arrays, json.loads(json.dumps(meta, allow_nan=False, default=float)))


def analyze_shape(root: Path) -> dict:
    """Hatches per dish for each variant and mouth, mean and standard error across seeds."""
    rows: dict[tuple[str, int], list[int]] = {}
    for d in load_dishes(root):
        p = d["params"]
        variant = json.dumps({k: v for k, v in p.items() if k not in ("channel", "mutation", "seed", "start")},
                             sort_keys=True)
        rows.setdefault((variant, p["start"][0]), []).append(len(d["births"]) - p.get("bots", 8))
    out = []
    for variant in sorted({v for v, _ in rows}):
        entry = {"variant": json.loads(variant)}
        for (v, mouth), hatches in rows.items():
            if v == variant:
                entry[f"mouth{mouth}"] = _mean_se(hatches)
        mouths = sorted(m for v, m in rows if v == variant)
        if len(mouths) == 2 and entry[f"mouth{mouths[0]}"]["mean"]:
            entry["ratio"] = entry[f"mouth{mouths[1]}"]["mean"] / entry[f"mouth{mouths[0]}"]["mean"]
        out.append(entry)
    return {"variants": sorted(out, key=lambda e: -e.get("ratio", 0))}


# --- the population run-down (diagnose sweeps) ---

PHASES = 10  # equal slices of the run for the diagnostics' time course


def effective_parents(L: dict, start: int, stop: int) -> tuple[int, float]:
    """Births in [start, stop) by their recorded parent: how many distinct parents, and the effective number of
    parents (sum k)^2 / sum k^2, which falls below the count when a few parents leave most of the offspring."""
    sel = (L["born"] >= start) & (L["born"] < stop) & (L["parent"] > 0)
    k = np.unique(L["parent"][sel], return_counts=True)[1].astype(float)
    return len(k), float(k.sum() ** 2 / (k ** 2).sum()) if len(k) else 0.0


def analyze_diagnose(root: Path) -> dict:
    """Per channel x mutation, the diagnostics' time course over PHASES slices of the run (means over dishes) and
    the population measures: bots alive (arithmetic and harmonic mean over the slice, which a bottleneck pulls
    down), births, the effective number of parents, and from the birth log each hatch's mass and its distance from
    the dish's centre."""
    from alife_research import tierra
    dishes = [d for d in load_dishes(root) if d["diag"] is not None]
    fields = tierra.SNAPSHOT_FIELDS
    groups: dict[str, list[dict]] = {}
    for d in dishes:
        p = d["params"]
        groups.setdefault(f"{tierra.CHANNELS[p['channel']]}/m{p['mutation']}", []).append(d)
    out = {}
    for name, group in sorted(groups.items()):
        end = group[0]["steps"]
        edges = np.linspace(0, end, PHASES + 1)
        per_dish = []
        for d in group:
            rows = d["diag"]
            L = lives(d["births"], d["deaths"], end)
            phases = []
            for a, b in zip(edges[:-1], edges[1:]):
                sel = (rows[:, 0] > a) & (rows[:, 0] <= b)
                ph = {k: float(rows[sel, i].mean()) for i, k in enumerate(fields) if k != "step"}
                # Counts are per snapshot interval: report them as totals over the slice.
                for k in (*tierra.PILE_STATUS, *tierra.LOST_REASONS):
                    ph[k] = float(rows[sel, fields.index(k)].sum())
                alive = rows[sel, fields.index("alive")].astype(float)
                ph["alive_harmonic"] = float(len(alive) / np.sum(1 / np.maximum(alive, 1e-9))) if alive.all() else 0.0
                born = (L["born"] >= a) & (L["born"] < b) & (L["born"] > 0)
                ph["births"] = float(born.sum())
                # Where hatches happen and how much material each takes (birth log columns: mass, x, y).
                rows_b = d["births"][born]
                radius = np.hypot(2 * rows_b[:, 8] + 1 - tierra.N, 2 * rows_b[:, 9] + 1 - tierra.N) / 2
                ph["hatch_mass"] = float(rows_b[:, 7].mean()) if len(rows_b) else float("nan")
                ph["birth_radius"] = float(radius.mean()) if len(rows_b) else float("nan")
                ph["parents"], ph["effective_parents"] = effective_parents(L, a, b)
                phases.append(ph)
            per_dish.append(phases)
        keys = list(per_dish[0][0])
        out[name] = {"dishes": len(group), "phase_edges": edges.tolist(),
                     "phases": [{k: _mean_se(dish[i][k] for dish in per_dish) for k in keys} for i in range(PHASES)]}
    return {"dishes": len(dishes), "conditions": out}
