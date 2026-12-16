"""Heredity probe in the fixed Replication Arena (alife/ideas10-2-plan.md).

Stage A: find a (cells, lifespan, mouth) setting that holds >= 10 bots over the second half of a
600 s run, has births in every 100 s bin, and produces >= 100 parent-offspring pairs in <= 2,000 s.
Plain carry dish: pack=6, dt=1/60, writeback=1, halflife=None, contact=0, backend="c".
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np

from alife_research.arena import Arena, ArenaParams, BIRTH_FIELDS, heritability


RUN_DIR = Path(__file__).resolve().parents[1] / "runs" / "arena-probe-20261215"


def _parent_pair_count(births: np.ndarray) -> int:
    if len(births) == 0:
        return 0
    slots = set(int(r[0]) for r in births)
    kids = births[(births[:, 1] > 0) & (births[:, 2] > 0)]
    return sum(1 for s in kids[:, 2] if int(s) in slots)


def run_stage_a_dish(job: dict) -> dict:
    cells = job["cells"]
    life = job["life"]
    mouth = job["mouth"]
    hatch_mass = job.get("hatch_mass", 600)
    death_scatter = job.get("death_scatter", 1.0)
    hatch_cap = job.get("hatch_cap", False)
    seed = job["seed"]
    duration = job["duration"]
    dt = job["dt"]
    label = job.get("label") or f"{'pacman' if mouth > 0 else 'sphere'}_c{cells // 1000}k_l{int(life)}"

    p = ArenaParams(
        cells=cells,
        bots=8,
        mouth=mouth,
        hatch_mass=hatch_mass,
        dt=dt,
        life=life,
        pack=6,
        writeback=1.0,
        halflife=None,
        contact=0.0,
        shed_nothing=False,
        death_scatter=death_scatter,
        hatch_cap=hatch_cap,
        seed=seed,
        backend="c",
    )
    t0 = time.perf_counter()
    a = Arena(p)
    bot_counts: list[tuple[float, int]] = [(0.0, len(a.bots))]
    status = "ok"
    step_chunk = 25.0
    elapsed = 0.0
    try:
        while elapsed < duration - 1e-9:
            chunk = min(step_chunk, duration - elapsed)
            a.advance(chunk)
            elapsed += chunk
            bot_counts.append((round(elapsed, 1), len(a.bots)))
    except RuntimeError as exc:
        status = f"error:{exc}"
    wall = time.perf_counter() - t0

    births = a.births_array()
    hatched = births[births[:, 1] > 0] if len(births) else births
    bins = [int(((hatched[:, 1] >= 100 * k) & (hatched[:, 1] < 100 * (k + 1))).sum()) for k in range(6)]
    if len(hatched):
        bins[-1] += int((hatched[:, 1] >= 600).sum())

    second_half_bots = [c for t, c in bot_counts if t >= duration / 2]
    min_bots_2h = int(min(second_half_bots)) if second_half_bots else 0
    mean_bots_2h = float(np.mean(second_half_bots)) if second_half_bots else 0.0
    max_bots = int(max(c for _, c in bot_counts))

    total_pairs = _parent_pair_count(births)
    # Pairs hatched in the second half (steady-state rate)
    slots = set(int(r[0]) for r in births) if len(births) else set()
    kids_2h = hatched[(hatched[:, 1] >= duration / 2) & (hatched[:, 2] > 0)] if len(hatched) else hatched
    pairs_2h = sum(1 for s in kids_2h[:, 2] if int(s) in slots)

    # Project pairs in 2,000 s conservatively using total and steady-state rates
    proj_2000_total = total_pairs * (2000.0 / duration)
    proj_2000_steady = total_pairs + pairs_2h * ((2000.0 - duration) / (duration / 2))

    passes = (
        status == "ok"
        and min_bots_2h >= 10
        and all(b > 0 for b in bins)
        and proj_2000_steady >= 100.0
    )

    h_spd = heritability(births, "speed")
    h_col = heritability(births, "color")
    max_mass = int(hatched[:, 4].max()) if len(hatched) else 0
    recycled_births = int((np.abs(hatched[:, 8] - 128.0) > 1e-6).sum()) if len(hatched) else 0

    # Save birth log
    bdir = RUN_DIR / f"{job.get('stage', 'stage_a')}_births"
    bdir.mkdir(parents=True, exist_ok=True)
    np.save(bdir / f"{label}_s{seed}.npy", births)

    return {
        "label": label,
        "mouth": mouth,
        "cells": cells,
        "life": life,
        "hatch_mass": hatch_mass,
        "death_scatter": death_scatter,
        "hatch_cap": hatch_cap,
        "seed": seed,
        "duration": duration,
        "dt": dt,
        "status": status,
        "wall_s": round(wall, 1),
        "rate_s_per_sims": round(wall / max(elapsed, 1.0), 3),
        "total_births": int(len(hatched)),
        "total_pairs": int(total_pairs),
        "pairs_2h": int(pairs_2h),
        "recycled_births": recycled_births,
        "max_mass": max_mass,
        "proj_2000_total": round(proj_2000_total, 1),
        "proj_2000_steady": round(proj_2000_steady, 1),
        "births_per_100s": bins,
        "min_bots_2h": min_bots_2h,
        "mean_bots_2h": round(mean_bots_2h, 1),
        "max_bots": max_bots,
        "end_bots": int(len(a.bots)),
        "max_gen": int(hatched[:, 3].max()) if len(hatched) else 0,
        "h_speed": None if np.isnan(h_spd) else round(float(h_spd), 3),
        "h_color": None if np.isnan(h_col) else round(float(h_col), 3),
        "passes": bool(passes),
        "bot_trace": bot_counts,
    }


def _heritability_window(births: np.ndarray, trait: str, t_min: float = 0.0) -> float:
    """Slope of offspring trait on parent trait for births with time >= t_min."""
    col = BIRTH_FIELDS.index(f"g_{trait}")
    value = {int(r[0]): r[col] for r in births}
    kids = births[(births[:, 1] > 0) & (births[:, 1] >= t_min) & (births[:, 2] > 0)]
    kids = kids[[int(s) in value for s in kids[:, 2]]]
    if len(kids) < 3:
        return float("nan")
    x = np.array([value[int(s)] for s in kids[:, 2]])
    y = kids[:, col]
    vx = x.var(ddof=1)
    return float(np.cov(x, y)[0, 1] / vx) if vx > 0 else float("nan")


def _climb_slope(births: np.ndarray, trait: str, duration: float) -> float:
    """Least-squares slope of mean newborn trait (minus founders' mean) over 10 tenths, per 1,000 s."""
    col = BIRTH_FIELDS.index(f"g_{trait}")
    founders = births[births[:, 1] == 0]
    hatched = births[births[:, 1] > 0]
    if len(founders) == 0 or len(hatched) == 0:
        return float("nan")
    f_mean = float(founders[:, col].mean())
    xs, ys = [], []
    step = duration / 10.0
    for k in range(10):
        lo, hi = k * step, (k + 1) * step
        sub = hatched[(hatched[:, 1] >= lo) & (hatched[:, 1] < hi if k < 9 else hatched[:, 1] <= hi)]
        if len(sub) > 0:
            xs.append((k + 0.5) * step / 1000.0)  # in thousands of seconds
            ys.append(float(sub[:, col].mean()) - f_mean)
    if len(xs) < 3:
        return float("nan")
    x = np.array(xs)
    y = np.array(ys)
    return float(np.polyfit(x, y, 1)[0])


def _heritability_detrended(births: np.ndarray, trait: str, bin_width: float = 200.0) -> float:
    """Within-time-bin parent-offspring slope (removes dish-wide temporal drift)."""
    col = BIRTH_FIELDS.index(f"g_{trait}")
    value = {int(r[0]): r[col] for r in births}
    kids = births[(births[:, 1] > 0) & (births[:, 2] > 0)]
    xs, ys, ts = [], [], []
    for r in kids:
        p = int(r[2])
        if p in value:
            xs.append(value[p])
            ys.append(float(r[col]))
            ts.append(float(r[1]))
    if len(xs) < 10:
        return float("nan")
    xs_a, ys_a, ts_a = np.array(xs), np.array(ys), np.array(ts)
    bins = np.floor(ts_a / bin_width).astype(int)
    dx, dy = [], []
    for bn in np.unique(bins):
        m = bins == bn
        if m.sum() >= 4:
            dx.append(xs_a[m] - xs_a[m].mean())
            dy.append(ys_a[m] - ys_a[m].mean())
    if not dx:
        return float("nan")
    dxa, dya = np.concatenate(dx), np.concatenate(dy)
    vx = dxa.var(ddof=1)
    return float(np.cov(dxa, dya)[0, 1] / vx) if vx > 0 else float("nan")


def _h_cell_window(births: np.ndarray, trait: str, t_min: float = 0.0) -> float:
    """Slope of newborn cell_state on parent genome for births with time >= t_min."""
    gcol = BIRTH_FIELDS.index(f"g_{trait}")
    ccol = BIRTH_FIELDS.index(f"c_{trait}")
    value = {int(r[0]): r[gcol] for r in births}
    kids = births[(births[:, 1] > 0) & (births[:, 1] >= t_min) & (births[:, 2] > 0)]
    kids = kids[[int(s) in value for s in kids[:, 2]]]
    if len(kids) < 3:
        return float("nan")
    x = np.array([value[int(s)] for s in kids[:, 2]])
    y = kids[:, ccol]
    vx = x.var(ddof=1)
    return float(np.cov(x, y)[0, 1] / vx) if vx > 0 else float("nan")


def run_stage_b_dish(job: dict) -> dict:
    arm = job["arm"]
    seed = job["seed"]
    duration = job["duration"]
    dt = job["dt"]
    rng_init = np.random.default_rng(seed)

    if arm in ("clone_w0", "clone_w1"):
        turn = int(rng_init.integers(0, 256))
        color = int(rng_init.integers(0, 256))
        starts = ((60, turn, color),)
        background = (60.0, float(turn), float(color))
        writeback = 0.0 if arm == "clone_w0" else 1.0
        shed_nothing = False
        contact = 0.0
    else:
        starts = tuple(tuple(int(v) for v in rng_init.integers(0, 256, 3)) for _ in range(8))
        background = (128.0, 128.0, 128.0)
        writeback = 1.0
        shed_nothing = True
        contact = 0.0 if arm == "contact_0" else 1.0

    p = ArenaParams(
        cells=job["cells"],
        bots=8,
        mouth=50.0,
        hatch_mass=job["hatch_mass"],
        dt=dt,
        life=job["life"],
        mutation=16.0,
        pack=6,
        halflife=None,
        writeback=writeback,
        contact=contact,
        shed_nothing=shed_nothing,
        background=background,
        starts=starts,
        death_scatter=job["death_scatter"],
        hatch_cap=job["hatch_cap"],
        seed=seed,
        backend="c",
    )

    t0 = time.perf_counter()
    a = Arena(p)
    bot_counts: list[tuple[float, int]] = [(0.0, len(a.bots))]
    status = "ok"
    elapsed = 0.0
    chunk = 50.0
    try:
        while elapsed < duration - 1e-9:
            step = min(chunk, duration - elapsed)
            a.advance(step)
            elapsed += step
            bot_counts.append((round(elapsed, 1), len(a.bots)))
    except RuntimeError as exc:
        status = f"error:{exc}"
    wall = time.perf_counter() - t0

    births = a.births_array()
    hatched = births[births[:, 1] > 0] if len(births) else births
    hatched_2h = hatched[hatched[:, 1] >= duration / 2] if len(hatched) else hatched
    total_pairs = _parent_pair_count(births)
    parent_share = float((hatched[:, 2] > 0).mean()) if len(hatched) else 0.0

    second_half_bots = [c for t, c in bot_counts if t >= duration / 2]
    bdir = RUN_DIR / job.get("births_subdir", "stage_b_births")
    bdir.mkdir(parents=True, exist_ok=True)
    np.save(bdir / f"{arm}_s{seed}.npy", births)

    def _clean(v: float) -> float | None:
        return None if np.isnan(v) else round(float(v), 4)

    late = hatched[hatched[:, 1] >= 0.8 * duration] if len(hatched) else hatched
    f_speed = float(births[births[:, 1] == 0, 5].mean())
    late_speed = float(late[:, 5].mean()) if len(late) else float("nan")
    speed_sd_2h = float(hatched_2h[:, 5].std(ddof=1)) if len(hatched_2h) > 1 else float("nan")

    return {
        "arm": arm,
        "seed": seed,
        "status": status,
        "wall_s": round(wall, 1),
        "births": int(len(hatched)),
        "pairs": int(total_pairs),
        "births_2h": int(len(hatched_2h)),
        "parent_share": round(parent_share, 4),
        "min_bots_2h": int(min(second_half_bots)) if second_half_bots else 0,
        "mean_bots_2h": round(float(np.mean(second_half_bots)), 1) if second_half_bots else 0.0,
        "end_bots": int(len(a.bots)),
        "max_gen": int(hatched[:, 3].max()) if len(hatched) else 0,
        "h_speed": _clean(_heritability_window(births, "speed", 0.0)),
        "h_color": _clean(_heritability_window(births, "color", 0.0)),
        "h_turn": _clean(_heritability_window(births, "turn", 0.0)),
        "h_speed_bin200": _clean(_heritability_detrended(births, "speed", 200.0)),
        "h_color_bin200": _clean(_heritability_detrended(births, "color", 200.0)),
        "h_cell_2h": _clean(_h_cell_window(births, "speed", duration / 2)),
        "h_cell_col_2h": _clean(_h_cell_window(births, "color", duration / 2)),
        "h_speed_2h": _clean(_heritability_window(births, "speed", duration / 2)),
        "h_color_2h": _clean(_heritability_window(births, "color", duration / 2)),
        "h_turn_2h": _clean(_heritability_window(births, "turn", duration / 2)),
        "climb_speed": _clean(_climb_slope(births, "speed", duration)),
        "climb_color": _clean(_climb_slope(births, "color", duration)),
        "founder_speed": round(f_speed, 2),
        "late_speed": _clean(late_speed),
        "speed_sd_2h": _clean(speed_sd_2h),
    }


def _summarize_stage_b(results: list[dict]) -> dict:
    arms = ["clone_w0", "clone_w1", "contact_0", "contact_1"]
    summary = {}
    for arm in arms:
        rows = [r for r in results if r["arm"] == arm]
        def stat(key):
            vals = [r[key] for r in rows if r[key] is not None]
            if not vals:
                return {"mean": None, "se": None, "n": 0, "vals": []}
            arr = np.array(vals, float)
            se = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
            return {"mean": round(float(arr.mean()), 4), "se": round(se, 4), "n": len(arr), "vals": [round(float(v), 4) for v in arr]}
        summary[arm] = {
            k: stat(k) for k in ("h_speed", "h_color", "h_turn", "h_speed_bin200", "h_color_bin200",
                                 "h_cell_2h", "h_cell_col_2h", "h_speed_2h", "h_color_2h",
                                 "climb_speed", "climb_color", "births", "pairs", "parent_share",
                                 "mean_bots_2h", "late_speed", "speed_sd_2h")
        }

    def contrast(a: str, b: str, key: str) -> dict:
        sa, sb = summary[a][key], summary[b][key]
        if sa["mean"] is None or sb["mean"] is None:
            return {"diff": None, "z": None, "verdict": "missing"}
        diff = sa["mean"] - sb["mean"]
        denom = float(np.hypot(sa["se"], sb["se"]))
        z = diff / denom if denom > 0 else float("inf")
        verdict = "HOLDS" if z >= 3.0 else ("FLIPS" if z <= -3.0 else "VANISHES")
        return {"diff": round(diff, 4), "se": round(denom, 4), "z": round(z, 2), "verdict": verdict}

    contrasts = {
        "writeback_h_speed_all": contrast("clone_w1", "clone_w0", "h_speed"),
        "writeback_h_speed_bin200": contrast("clone_w1", "clone_w0", "h_speed_bin200"),
        "writeback_h_cell_2h": contrast("clone_w1", "clone_w0", "h_cell_2h"),
        "writeback_h_speed_2h": contrast("clone_w1", "clone_w0", "h_speed_2h"),
        "writeback_climb_speed": contrast("clone_w1", "clone_w0", "climb_speed"),
        "contact_h_speed_all": contrast("contact_1", "contact_0", "h_speed"),
        "contact_h_speed_bin200": contrast("contact_1", "contact_0", "h_speed_bin200"),
        "contact_h_color_bin200": contrast("contact_1", "contact_0", "h_color_bin200"),
        "contact_h_cell_2h": contrast("contact_1", "contact_0", "h_cell_2h"),
        "contact_h_speed_2h": contrast("contact_1", "contact_0", "h_speed_2h"),
        "contact_h_color_2h": contrast("contact_1", "contact_0", "h_color_2h"),
        "contact_climb_speed": contrast("contact_1", "contact_0", "climb_speed"),
    }
    return {"arms": summary, "contrasts": contrasts}


def _heritability_range(births: np.ndarray, trait: str, t_min: float, t_max: float) -> float:
    """Slope of offspring trait on parent trait for births in [t_min, t_max]."""
    col = BIRTH_FIELDS.index(f"g_{trait}")
    value = {int(r[0]): r[col] for r in births}
    kids = births[(births[:, 1] > 0) & (births[:, 1] >= t_min) & (births[:, 1] <= t_max) & (births[:, 2] > 0)]
    kids = kids[[int(s) in value for s in kids[:, 2]]]
    if len(kids) < 3:
        return float("nan")
    x = np.array([value[int(s)] for s in kids[:, 2]])
    y = kids[:, col]
    vx = x.var(ddof=1)
    return float(np.cov(x, y)[0, 1] / vx) if vx > 0 else float("nan")


def _h_cell_range(births: np.ndarray, trait: str, t_min: float, t_max: float) -> float:
    """Slope of newborn cell_state on parent genome for births in [t_min, t_max]."""
    gcol = BIRTH_FIELDS.index(f"g_{trait}")
    ccol = BIRTH_FIELDS.index(f"c_{trait}")
    value = {int(r[0]): r[gcol] for r in births}
    kids = births[(births[:, 1] > 0) & (births[:, 1] >= t_min) & (births[:, 1] <= t_max) & (births[:, 2] > 0)]
    kids = kids[[int(s) in value for s in kids[:, 2]]]
    if len(kids) < 3:
        return float("nan")
    x = np.array([value[int(s)] for s in kids[:, 2]])
    y = kids[:, ccol]
    vx = x.var(ddof=1)
    return float(np.cov(x, y)[0, 1] / vx) if vx > 0 else float("nan")


def _spatial_state_corr(pos: np.ndarray, alive: np.ndarray, state: np.ndarray, radius: float = 0.10, samples: int = 1500) -> float:
    """Correlation of loose-cell speed state between neighboring cells (< radius) vs dish-wide variance."""
    idx = np.flatnonzero(alive)
    if len(idx) < 200:
        return float("nan")
    s = state[idx, 0]
    var = float(s.var())
    if var < 1e-8:
        return 0.0
    p = pos[idx]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(idx), size=min(samples, len(idx)), replace=False)
    mu = float(s.mean())
    ds = s - mu
    num, den = 0.0, 0.0
    for i in pick:
        d2 = (p[:, 0] - p[i, 0]) ** 2 + (p[:, 1] - p[i, 1]) ** 2
        nbr = (d2 > 0) & (d2 < radius * radius)
        if nbr.any():
            num += ds[i] * float(ds[nbr].mean())
            den += 1.0
    return float(num / (den * var)) if den > 10 else float("nan")


def run_stage_b2_dish(job: dict) -> dict:
    arm = job["arm"]
    seed = job["seed"]
    duration = job["duration"]
    dt = job["dt"]
    rng_init = np.random.default_rng(seed)
    turn = int(rng_init.integers(0, 256))
    color = int(rng_init.integers(0, 256))
    if arm == "local_turn":
        turn = 200  # steady curved arc so turning radius ~0.10

    p = ArenaParams(
        cells=40_000,
        bots=8,
        mouth=50.0,
        hatch_mass=350,
        dt=dt,
        life=200.0,
        mutation=16.0,
        pack=6,
        halflife=None,
        writeback=1.0,
        contact=0.0,
        shed_nothing=False,
        background=(60.0, float(turn), float(color)),
        starts=((60, turn, color),),
        death_scatter=job["death_scatter"],
        hatch_cap=True,
        turn_scale=job["turn_scale"],
        seed=seed,
        backend="c",
    )

    t0 = time.perf_counter()
    a = Arena(p)
    elapsed = 0.0
    bot_counts: list[tuple[float, int]] = [(0.0, len(a.bots))]
    spatial_mid = float("nan")
    while elapsed < duration - 1e-9:
        step = min(100.0, duration - elapsed)
        a.advance(step)
        elapsed += step
        bot_counts.append((round(elapsed, 1), len(a.bots)))
        if abs(elapsed - duration / 2) < 1e-6:
            spatial_mid = _spatial_state_corr(a.pos, a.alive, a.state)
    spatial_end = _spatial_state_corr(a.pos, a.alive, a.state)
    wall = time.perf_counter() - t0

    births = a.births_array()
    hatched = births[births[:, 1] > 0] if len(births) else births
    late = hatched[hatched[:, 1] >= duration / 2] if len(hatched) else hatched
    last_q = hatched[hatched[:, 1] >= 0.75 * duration] if len(hatched) else hatched
    bdir = RUN_DIR / "stage_b2_births"
    bdir.mkdir(parents=True, exist_ok=True)
    np.save(bdir / f"{arm}_s{seed}.npy", births)

    def _c(v: float) -> float | None:
        return None if np.isnan(v) else round(float(v), 4)

    recycled_last_q = float((np.abs(last_q[:, 8] - 60.0) > 1e-6).mean()) if len(last_q) else 0.0
    return {
        "arm": arm,
        "seed": seed,
        "wall_s": round(wall, 1),
        "births": int(len(hatched)),
        "births_2h": int(len(late)),
        "mean_bots_2h": round(float(np.mean([c for t, c in bot_counts if t >= duration / 2])), 1),
        "end_bots": int(len(a.bots)),
        "max_gen": int(hatched[:, 3].max()) if len(hatched) else 0,
        "h_spd_1h": _c(_heritability_range(births, "speed", 0.0, duration / 2)),
        "h_spd_2h": _c(_heritability_range(births, "speed", duration / 2, duration)),
        "h_col_2h": _c(_heritability_range(births, "color", duration / 2, duration)),
        "h_cell_2h": _c(_h_cell_range(births, "speed", duration / 2, duration)),
        "h_cell_col_2h": _c(_h_cell_range(births, "color", duration / 2, duration)),
        "c_spd_sd_lastq": _c(float(last_q[:, 8].std()) if len(last_q) > 1 else float("nan")),
        "c_spd_mean_lastq": _c(float(last_q[:, 8].mean()) if len(last_q) else float("nan")),
        "late_speed": _c(float(last_q[:, 5].mean()) if len(last_q) else float("nan")),
        "climb_speed": _c(_climb_slope(births, "speed", duration)),
        "spatial_corr_mid": _c(spatial_mid),
        "spatial_corr_end": _c(spatial_end),
        "recycled_lastq": round(recycled_last_q, 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["a", "a2", "b", "b2", "confirm"], default="a")
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    default_dur = {"a": 600.0, "a2": 600.0, "b": 2000.0, "b2": 4000.0, "confirm": 2000.0}[args.stage]
    duration = args.duration if args.duration is not None else default_dur

    if args.stage == "b2":
        jobs = (
            [{"arm": "long_4000s", "seed": s, "death_scatter": 2.5, "turn_scale": 1.0, "duration": duration, "dt": args.dt} for s in (21, 22, 23, 24)]
            + [{"arm": "local_turn", "seed": s, "death_scatter": 2.5, "turn_scale": 4.0, "duration": duration, "dt": args.dt} for s in (21, 22)]
            + [{"arm": "tight_death", "seed": s, "death_scatter": 1.0, "turn_scale": 1.0, "duration": duration, "dt": args.dt} for s in (21, 22)]
        )
        print(f"Running Stage B2 write-back diagnostic: {len(jobs)} dishes, duration={duration}s, dt={args.dt:.5f}, workers={args.workers}", flush=True)
        t0 = time.perf_counter()
        results: list[dict] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_stage_b2_dish, j) for j in jobs]
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                print(
                    f"  done {r['arm']:<12} s{r['seed']} | births={r['births']:3d} bots={r['mean_bots_2h']:4.1f} "
                    f"h_2h={str(r['h_spd_2h']):>7} h_cell2h={str(r['h_cell_2h']):>7} h_ccol={str(r['h_cell_col_2h']):>7} "
                    f"c_sd={str(r['c_spd_sd_lastq']):>5} late={str(r['late_speed']):>5} "
                    f"sp_corr={str(r['spatial_corr_end']):>6} ({r['wall_s']:.0f}s)",
                    flush=True,
                )
        arm_order = ["long_4000s", "local_turn", "tight_death"]
        results.sort(key=lambda r: (arm_order.index(r["arm"]), r["seed"]))
        total_wall = time.perf_counter() - t0
        out_path = RUN_DIR / "stage_b2.json"
        out_path.write_text(json.dumps({"total_wall_s": round(total_wall, 1), "results": results}, indent=2))
        print(f"\nStage B2 complete in {total_wall:.1f} s ({total_wall / 60:.1f} min). Saved to {out_path}\n")
        for arm in arm_order:
            rows = [r for r in results if r["arm"] == arm]
            def m(k):
                vs = [r[k] for r in rows if r[k] is not None]
                return f"{np.mean(vs):.3f} ± {np.std(vs, ddof=1)/np.sqrt(len(vs)):.3f}" if len(vs) > 1 else (f"{vs[0]:.3f}" if vs else "nan")
            print(
                f"{arm:<12} (n={len(rows)}) | births={np.mean([r['births'] for r in rows]):5.1f} "
                f"h_2h={m('h_spd_2h')} h_cell2h={m('h_cell_2h')} h_ccol2h={m('h_cell_col_2h')} "
                f"late={m('late_speed')} sp_corr={m('spatial_corr_end')}"
            )
        return

    if args.stage in ("b", "confirm"):
        seeds = [21, 22, 23, 24] if args.stage == "b" else list(range(31, 39))
        births_subdir = "stage_b_births" if args.stage == "b" else "confirm_births"
        out_name = "stage_b.json" if args.stage == "b" else "confirm.json"
        arms = ["clone_w0", "clone_w1", "contact_0", "contact_1"]
        jobs = [
            {
                "arm": arm,
                "seed": s,
                "cells": 40_000,
                "hatch_mass": 350,
                "life": 200.0,
                "death_scatter": 2.5,
                "hatch_cap": True,
                "duration": duration,
                "dt": args.dt,
                "births_subdir": births_subdir,
            }
            for arm in arms
            for s in seeds
        ]
        print(
            f"Running Stage {args.stage.upper()}: {len(jobs)} dishes (4 arms x seeds {seeds}), "
            f"c40k_hm350_l200_sc2.5, duration={duration}s, dt={args.dt:.5f}, workers={args.workers}",
            flush=True,
        )
        t0 = time.perf_counter()
        results: list[dict] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_stage_b_dish, j) for j in jobs]
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                print(
                    f"  done {r['arm']:<10} s{r['seed']} | births={r['births']:3d} bots={r['mean_bots_2h']:4.1f} "
                    f"h_all={str(r['h_speed']):>7} h_b200={str(r['h_speed_bin200']):>7} h_cell={str(r['h_cell_2h']):>7} "
                    f"hc_b200={str(r['h_color_bin200']):>7} climb={str(r['climb_speed']):>7} ({r['wall_s']:.0f}s)",
                    flush=True,
                )
        results.sort(key=lambda r: (arms.index(r["arm"]), r["seed"]))
        total_wall = time.perf_counter() - t0
        summary = _summarize_stage_b(results)
        out_path = RUN_DIR / out_name
        out_path.write_text(json.dumps({
            "total_wall_s": round(total_wall, 1),
            "seeds": seeds,
            "setting": {"cells": 40_000, "hatch_mass": 350, "life": 200.0, "death_scatter": 2.5, "hatch_cap": True, "pack": 6, "dt": args.dt, "duration": duration},
            "summary": summary,
            "results": results,
        }, indent=2))

        print(f"\nStage {args.stage.upper()} complete in {total_wall:.1f} s ({total_wall / 60:.1f} min). Saved to {out_path}\n")
        print(f"{'Arm':<11} {'Births':>8} {'h_all':>15} {'h_b200':>15} {'h_cell(2h)':>15} {'hc_b200':>15} {'climb/1ks':>14}")
        print("-" * 98)
        for arm in arms:
            s = summary["arms"][arm]
            def fmt(k, p=3):
                m, e = s[k]["mean"], s[k]["se"]
                return f"{m:+.{p}f} ± {e:.{p}f}" if m is not None else "nan"
            print(
                f"{arm:<11} {s['births']['mean']:8.1f} {fmt('h_speed'):>15} {fmt('h_speed_bin200'):>15} "
                f"{fmt('h_cell_2h'):>15} {fmt('h_color_bin200'):>15} {fmt('climb_speed', 1):>14}"
            )
        print("\nContrasts (>= 3 SE counts):")
        for k, v in summary["contrasts"].items():
            print(f"  {k:<26} diff={v['diff']} ± {v.get('se')}  z={v['z']}  -> {v['verdict']}")
        return

    jobs = []
    if args.stage == "a":
        for mouth in (50.0, 0.0):
            for cells in (40_000, 60_000):
                for life in (300.0, 600.0):
                    jobs.append({
                        "stage": "stage_a",
                        "mouth": mouth,
                        "cells": cells,
                        "life": life,
                        "seed": args.seed,
                        "duration": duration,
                        "dt": args.dt,
                    })
    else:
        specs = [
            ("c40k_hm350_l200_sc2.5", 40_000, 350, 200.0, 2.5, True),
            ("c40k_hm350_l300_sc2.5", 40_000, 350, 300.0, 2.5, True),
            ("c40k_hm450_l200_sc2.5", 40_000, 450, 200.0, 2.5, True),
            ("c40k_hm450_l300_sc2.5", 40_000, 450, 300.0, 2.5, True),
            ("c40k_hm450_l400_sc2.5", 40_000, 450, 400.0, 2.5, True),
            ("c40k_hm550_l300_sc2.5", 40_000, 550, 300.0, 2.5, True),
            ("c30k_hm350_l300_sc2.5", 30_000, 350, 300.0, 2.5, True),
            ("c40k_hm450_l300_sc1.0", 40_000, 450, 300.0, 1.0, True),
        ]
        for label, cells, hm, life, sc, cap in specs:
            jobs.append({
                "stage": "stage_a2",
                "label": label,
                "mouth": 50.0,
                "cells": cells,
                "hatch_mass": hm,
                "life": life,
                "death_scatter": sc,
                "hatch_cap": cap,
                "seed": args.seed,
                "duration": duration,
                "dt": args.dt,
            })

    print(f"Running Stage {args.stage.upper()}: {len(jobs)} dishes, duration={duration}s, dt={args.dt:.5f}, seed={args.seed}, workers={args.workers}", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(run_stage_a_dish, jobs))
    total_wall = time.perf_counter() - t0

    out_path = RUN_DIR / f"stage_{args.stage}.json"
    out_path.write_text(json.dumps({"total_wall_s": round(total_wall, 1), "results": results}, indent=2))

    print(f"\nStage {args.stage.upper()} complete in {total_wall:.1f} s ({total_wall / 60:.1f} min). Saved to {out_path}\n")
    hdr = f"{'Setting':<24} {'Pass':<4} {'Bots(min/avg/end)':<17} {'Brth':>4} {'Pair':>4} {'Recy':>4} {'Proj2k':>6} {'Gen':>3} {'MaxM':>4} {'h_spd':>6} {'100s bins':<24} {'Wall':>5}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        bots_s = f"{r['min_bots_2h']}/{r['mean_bots_2h']}/{r['end_bots']}"
        hs = f"{r['h_speed']:.2f}" if r["h_speed"] is not None else "nan"
        print(
            f"{r['label']:<24} {'YES' if r['passes'] else 'no':<4} {bots_s:<17} "
            f"{r['total_births']:>4} {r['total_pairs']:>4} {r['recycled_births']:>4} {r['proj_2000_steady']:>6.0f} "
            f"{r['max_gen']:>3} {r['max_mass']:>4} {hs:>6} {str(r['births_per_100s']):<24} {r['wall_s']:>4.0f}s"
        )
        if r["status"] != "ok":
            print(f"   STATUS: {r['status']}")


if __name__ == "__main__":
    main()
