"""Biobot Tierra, ancestry and the Price decomposition (tierra-followup-plan.md, T3).

Ancestry. A birth can have three sources (point 6 of the plan): the builder, the bot that pushed most of the pile's
cells (birth column 3); the last toucher (column 4); and its material, the mean genome of the cells it took
(`pile_mean`, logged since T3). The genealogy's recorded parent (column 2) is the toucher under imprint and the
builder otherwise. A mapping picks one bot column as "the parent"; material has no single bot, so it is measured as
transmission from the pile mean.

The Price decomposition, exact for a cohort. The parents P are the bots born in a window whose lives are complete,
so their offspring counts are final (the founders are their own cohort). Parent i has trait z_i and fitness w_i, its
number of offspring under the mapping, and those offspring are O. With means over P,

    mean(O) - mean(P) = Cov(w, z) / mean(w)  +  E(w dz) / mean(w)

where dz_i is the mean trait of i's offspring minus z_i (weight zero when w_i = 0). The first term is selection:
parents that leave more offspring differ in the trait. The second is transmission: offspring differ from their own
parent (mutation, the bounds of the trait, or a trait that isn't passed on). Both depend on the mapping: the same
births read as selection under one parent definition can read as transmission under another. The breeder's
approximation S h^2 (S the selection term, h^2 the offspring-on-parent slope) is reported beside it, labeled.

Re-hatches. In dishes without the hatch cap, a big bot's release hatches again (T1). A birth 60-100 steps after a
death, with 0.95-1.6 times the dead bot's mass, is flagged as a probable re-hatch (about 6% of births match by
chance). Each decomposition is also given without the flagged births as offspring (they stay in their cohort as
parents). Capped dishes aren't flagged: every bot there has the same mass, so the test can't tell.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from alife_research import tierra
from alife_research.tierra_runs import TRAIT_NAMES, _mean_se, lives, load_dishes

TRAIT_COLUMN = {name: 10 + i for i, name in enumerate(TRAIT_NAMES)}
MAPPINGS = {"builder": 3, "toucher": 4, "recorded": 2}  # recorded: the copied bot, whatever the rule
WINDOWS = 5  # cohorts after the founders: equal windows of the run
BOUND_BINS = 8  # bins of the source trait (32 units each) for mutation at the bounds
# What each channel copies, and from whom: its source column, or "pile" for the pile mean.
COPIES = {"mold": (("mouth", "size", "color"), "builder"), "imprint": (("speed", "turn", "color"), "toucher"),
          "carry": (TRAIT_NAMES, "pile"), "imprint-random": (("speed", "turn", "color"), "recorded"),
          "imprint-builder": (("speed", "turn", "color"), "recorded")}


def price(z: np.ndarray, w: np.ndarray, child_mean: np.ndarray) -> dict:
    """The Price terms for parents with traits z, offspring counts w and mean offspring traits child_mean (any value
    where w is 0). Returns the observed change (offspring mean minus parent mean), its two terms, and n."""
    w = w.astype(float)
    if len(z) == 0 or w.sum() == 0:
        return {"change": float("nan"), "selection": float("nan"), "transmission": float("nan"), "parents": len(z),
                "offspring": 0}
    wbar, zbar = w.mean(), z.mean()
    dz = np.where(w > 0, child_mean - z, 0.0)
    offspring_mean = float(np.sum(np.where(w > 0, w * child_mean, 0.0)) / w.sum())
    return {"change": offspring_mean - zbar, "selection": float((np.mean(w * z) - wbar * zbar) / wbar),
            "transmission": float(np.mean(w * dz) / wbar), "parents": len(z), "offspring": int(w.sum())}


def rehatch_flags(births: np.ndarray, deaths: np.ndarray) -> np.ndarray:
    """Per birth, whether it is a probable re-hatch (see the module docstring)."""
    mass = {int(r[0]): int(r[7]) for r in births}
    dead = sorted((int(t), mass[int(s)]) for s, t in deaths)
    times = np.array([t for t, _ in dead]) if dead else np.zeros(0, int)
    flags = np.zeros(len(births), bool)
    for i, r in enumerate(births):
        t, m = int(r[1]), int(r[7])
        if t == 0:
            continue
        lo, hi = np.searchsorted(times, t - 100), np.searchsorted(times, t - 60, side="right")
        flags[i] = any(0.95 <= m / dead[k][1] <= 1.6 for k in range(lo, hi))
    return flags


def cohort_price(births: np.ndarray, complete: np.ndarray, column: int, trait: str, start: int, stop: int,
                 exclude: np.ndarray | None = None) -> dict:
    """The Price terms for the cohort born in [start, stop) (founders: start = stop = 0) with complete lives
    (`complete`, per birth), parents defined by birth `column`. `exclude` marks births not counted as offspring.
    Adds the breeder's approximation. Slots are assigned in increasing order, so a slot's row is a binary search."""
    t = TRAIT_COLUMN[trait]
    slots, born, source = births[:, 0], births[:, 1], births[:, column]
    cohort = (born == 0) if stop == 0 else (born >= start) & (born < stop) & (born > 0)
    is_parent = cohort & complete
    pos = np.minimum(np.searchsorted(slots, source), len(slots) - 1)
    kid = (source > 0) & (slots[pos] == source) & is_parent[pos]
    if exclude is not None:
        kid &= ~exclude
    parents = np.flatnonzero(is_parent)
    w = np.bincount(pos[kid], minlength=len(births))[parents].astype(float)
    # (bincount returns integers for an empty selection, so cast)
    total = np.bincount(pos[kid], weights=births[kid, t].astype(float), minlength=len(births))[parents].astype(float)
    z = births[parents, t].astype(float)
    out = price(z, w, np.divide(total, w, out=np.zeros_like(total), where=w > 0))
    x, y = births[pos[kid], t].astype(float), births[kid, t].astype(float)
    h2 = float(np.cov(x, y, bias=True)[0, 1] / np.var(x)) if len(x) >= 3 and np.var(x) > 0 else float("nan")
    out["breeder"] = out["selection"] * h2 if np.isfinite(h2) and np.isfinite(out["selection"]) else float("nan")
    return out


def cohorts(end: int) -> list[tuple[str, int, int]]:
    edges = np.linspace(0, end, WINDOWS + 1).astype(int)
    return [("founders", 0, 0)] + [(f"w{i + 1}", int(a), int(b)) for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]


def bounds_profile(births: np.ndarray, pile_mean: np.ndarray | None, channel: str) -> dict:
    """Realized change (offspring minus source) for each copied trait, summed and counted per bin of the source's
    value, so dishes can be pooled."""
    if channel not in COPIES:
        return {}
    traits, source = COPIES[channel]
    out = {}
    if source == "pile":
        if pile_mean is None or not len(pile_mean):
            return {}
        by_slot = {int(r[0]): r[1:] for r in pile_mean}
        rows = [(births[i], by_slot[int(births[i, 0])]) for i in range(len(births)) if int(births[i, 0]) in by_slot]
    else:
        index = {int(s): i for i, s in enumerate(births[:, 0])}
        col = MAPPINGS[source]
        rows = [(r, births[index[int(r[col])], 10:15]) for r in births if r[1] > 0 and int(r[col]) in index]
    for name in traits:
        k = TRAIT_NAMES.index(name)
        sums, counts = np.zeros(BOUND_BINS), np.zeros(BOUND_BINS)
        for child, src in rows:
            b = min(int(src[k]) * BOUND_BINS // 256, BOUND_BINS - 1)
            sums[b] += float(child[10 + k]) - float(src[k])
            counts[b] += 1
        out[name] = {"sum": sums.tolist(), "count": counts.tolist()}
    return out


def builders_vs_copied(births: np.ndarray, deaths: np.ndarray, end: int) -> dict:
    """Under imprint: how often the last toucher isn't the builder, whether bots that build are the ones copied
    (correlation across complete lives of piles built and offspring copied), and the toucher's speed minus the
    builder's, averaged over births."""
    hatched = births[(births[:, 1] > 0) & (births[:, 3] > 0) & (births[:, 4] > 0)]
    if not len(hatched):
        return {}
    L = lives(births, deaths, end)
    done = {int(s) for s, c in zip(births[:, 0], L["complete"]) if c}
    built = {s: 0 for s in done}
    copied = {s: 0 for s in done}
    for r in hatched:
        if int(r[3]) in built:
            built[int(r[3])] += 1
        if int(r[4]) in copied:
            copied[int(r[4])] += 1
    a, b = np.array([built[s] for s in done], float), np.array([copied[s] for s in done], float)
    index = {int(s): i for i, s in enumerate(births[:, 0])}
    speed = TRAIT_COLUMN["speed"]
    gap = [float(births[index[int(r[4])], speed]) - float(births[index[int(r[3])], speed]) for r in hatched]
    return {"toucher_not_builder": float(np.mean(hatched[:, 3] != hatched[:, 4])),
            "built_copied_correlation": float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan"),
            "toucher_minus_builder_speed": float(np.mean(gap))}


def pile_transmission(births: np.ndarray, pile_mean: np.ndarray | None) -> dict:
    """Per trait: the offspring-on-pile-mean slope (how faithfully the material's average reaches the offspring), the
    offspring-on-recorded-parent slope beside it (how well the genealogy stands for the source), and the spread of
    offspring against the spread of pile means."""
    if pile_mean is None or not len(pile_mean):
        return {}
    index = {int(s): i for i, s in enumerate(births[:, 0])}
    rows = [(index[int(r[0])], r[1:]) for r in pile_mean if int(r[0]) in index]
    out = {}
    for k, name in enumerate(TRAIT_NAMES):
        child = np.array([births[i, 10 + k] for i, _ in rows], float)
        pile = np.array([m[k] for _, m in rows], float)
        parent = np.array([births[index[int(births[i, 2])], 10 + k] if int(births[i, 2]) in index else np.nan
                           for i, _ in rows], float)
        ok = np.isfinite(parent)
        slope = lambda x, y: float(np.cov(x, y, bias=True)[0, 1] / np.var(x)) if len(x) > 2 and np.var(x) > 0 else float("nan")
        out[name] = {"on_pile": slope(pile, child), "on_parent": slope(parent[ok], child[ok]),
                     "offspring_sd": float(child.std()), "pile_sd": float(pile.std())}
    return out


def analyze_dish(d: dict) -> dict:
    p = d["params"]
    channel = tierra.CHANNELS[p["channel"]]
    births, deaths, end = d["births"], d["deaths"], d["steps"]
    flags = None if p.get("hatch_cap") else rehatch_flags(births, deaths)
    out = {"channel": channel, "mutation": p["mutation"], "seed": p["seed"], "price": {},
           "rehatch_share": float(flags[births[:, 1] > 0].mean()) if flags is not None and (births[:, 1] > 0).any() else None,
           "bounds": bounds_profile(births, d.get("pile_mean"), channel),
           "pile": pile_transmission(births, d.get("pile_mean"))}
    if channel == "imprint":
        out["builders_vs_copied"] = builders_vs_copied(births, deaths, end)
    complete = lives(births, deaths, end)["complete"]
    for mapping, column in MAPPINGS.items():
        for name in TRAIT_NAMES:
            for label, a, b in cohorts(end):
                key = f"{mapping}/{name}/{label}"
                out["price"][key] = cohort_price(births, complete, column, name, a, b)
                if flags is not None:
                    out["price"][key + "/no-rehatch"] = cohort_price(births, complete, column, name, a, b, flags)
    return out


def recorded(channel: str) -> str:
    """The mapping that matches the genealogy's recorded parent (the copied bot) for a channel."""
    return {"imprint": "toucher", "imprint-random": "recorded", "imprint-builder": "builder"}.get(channel, "builder")


def summarize(dishes: list[dict]) -> dict:
    """Mean and standard error across dishes (seeds) per channel x mutation: every Price entry, the founders cohort
    and the later cohorts pooled per dish, re-hatch shares, builders against copied bots, pile transmission, and the
    bounds profile pooled over dishes."""
    groups: dict[str, list[dict]] = {}
    for d in dishes:
        groups.setdefault(f"{d['channel']}/m{d['mutation']}", []).append(d)
    out = {}
    for name, group in sorted(groups.items()):
        keys = group[0]["price"].keys()
        entry = {"dishes": len(group), "recorded_parent": recorded(group[0]["channel"]),
                 "price": {k: {t: _mean_se(g["price"][k][t] for g in group)
                               for t in ("change", "selection", "transmission", "breeder")} for k in keys}}
        # Later cohorts pooled within each dish (the mean of w1..w5), then across dishes.
        for mapping in MAPPINGS:
            for trait in TRAIT_NAMES:
                for suffix in ("", "/no-rehatch"):
                    ks = [f"{mapping}/{trait}/w{i + 1}{suffix}" for i in range(WINDOWS)]
                    if ks[0] not in group[0]["price"]:
                        continue
                    entry["price"][f"{mapping}/{trait}/later{suffix}"] = {
                        t: _mean_se(np.nanmean([g["price"][k][t] for k in ks]) for g in group)
                        for t in ("change", "selection", "transmission", "breeder")}
        # Dishes that died out before any hatch have no entries for these; they are left out.
        shares = [g["rehatch_share"] for g in group if g["rehatch_share"] is not None]
        if shares:
            entry["rehatch_share"] = _mean_se(shares)
        with_b = [g["builders_vs_copied"] for g in group if g.get("builders_vs_copied")]
        if with_b:
            entry["builders_vs_copied"] = {k: _mean_se(b[k] for b in with_b) for k in with_b[0]}
        with_p = [g["pile"] for g in group if g["pile"]]
        if with_p:
            entry["pile"] = {t: {k: _mean_se(q[t][k] for q in with_p) for k in with_p[0][t]} for t in TRAIT_NAMES}
        with_bounds = [g["bounds"] for g in group if g["bounds"]]
        if with_bounds:
            entry["bounds"] = {}
            for t in with_bounds[0]:
                s = np.sum([b[t]["sum"] for b in with_bounds], axis=0)
                c = np.sum([b[t]["count"] for b in with_bounds], axis=0)
                entry["bounds"][t] = {"mean_change": np.divide(s, c, out=np.full_like(s, np.nan), where=c > 0).tolist(),
                                      "count": c.astype(int).tolist()}
        out[name] = entry
    return out


def analyze(root: Path, workers: int = 1) -> dict:
    """Decomposes every dish of a sweep's run folder; writes price.json there."""
    dishes = load_dishes(root)
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            per_dish = pool.map(analyze_dish, dishes)
    else:
        per_dish = [analyze_dish(d) for d in dishes]
    summary = {"run": str(root), "windows": WINDOWS, "conditions": summarize(per_dish)}
    (root / "price.json").write_text(json.dumps(summary, indent=1, allow_nan=True))
    return summary


def report(summary: dict) -> str:
    """A readable digest: for each condition, speed and the color marker under the recorded parent (and, for
    imprint, the builder), founders and later cohorts, with and without probable re-hatches; then re-hatch shares,
    builders against copied bots, pile transmission and mutation at the bounds."""
    f = lambda v: "   nan" if v["mean"] is None else f"{v['mean']:+6.1f}" + (f" ± {v['se']:4.1f}" if v["se"] else "")
    lines = []
    for name, c in summary["conditions"].items():
        lines.append(f"{name}  ({c['dishes']} dishes; recorded parent: {c['recorded_parent']})")
        mappings = [c["recorded_parent"]] + {"toucher": ["builder"], "recorded": ["toucher", "builder"],
                                             "builder": ["toucher"] if name.startswith("imprint") else []}[c["recorded_parent"]]
        for mapping in mappings:
            for trait in ("speed", "color"):
                for suffix in ("", "/no-rehatch"):
                    if f"{mapping}/{trait}/founders{suffix}" not in c["price"]:
                        continue
                    for cohort in ("founders", "later"):
                        p = c["price"][f"{mapping}/{trait}/{cohort}{suffix}"]
                        lines.append(f"  {mapping:8} {trait:6} {cohort:9}{' excl. re-hatches' if suffix else '':17}"
                                     f" change {f(p['change'])}  selection {f(p['selection'])}"
                                     f"  transmission {f(p['transmission'])}  breeder {f(p['breeder'])}")
        if "rehatch_share" in c:
            lines.append(f"  probable re-hatches: {c['rehatch_share']['mean']:.0%} of births")
        if "builders_vs_copied" in c:
            b = c["builders_vs_copied"]
            lines.append(f"  toucher isn't the builder in {b['toucher_not_builder']['mean']:.0%} of births; piles built vs"
                         f" offspring copied, correlation {b['built_copied_correlation']['mean']:+.2f}; toucher minus"
                         f" builder speed {f(b['toucher_minus_builder_speed'])}")
        if "pile" in c:
            for t in TRAIT_NAMES:
                q = c["pile"][t]
                lines.append(f"  pile {t:6}: offspring on pile mean {q['on_pile']['mean']:.2f}, on recorded parent"
                             f" {q['on_parent']['mean']:.2f}; sd offspring {q['offspring_sd']['mean']:.1f},"
                             f" pile means {q['pile_sd']['mean']:.1f}")
        for t, b in c.get("bounds", {}).items():
            cells = " ".join("  .  " if not n else f"{m:+5.1f}" for m, n in zip(b["mean_change"], b["count"]))
            lines.append(f"  bounds {t:6} (change by source value, 0-255 in 8 bins): {cells}")
        lines.append("")
    return "\n".join(lines)
