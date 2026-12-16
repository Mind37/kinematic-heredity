"""Audit of Tierra's _remix upward-rounding bias (ideas10 #1 / ideas10 #2 cross-check).

Runs 8 dishes on M4's exact seeds (1100, 1101) comparing:
  - q2c-w1.0 with round-half-to-even _remix (200k steps)
  - q2c-w1.0 with unbiased stochastic _remix (200k steps)
  - q1-hNone with unbiased stochastic _remix (150k steps)
  - q3-k1.0 (contact) with unbiased stochastic _remix (100k steps)

Compares each directly against the saved M4 birth logs in runs/tierra-h4-test-20261126/births/.
Does not modify tierra.py or any browser parity files.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np

ANALYSIS_DIR = Path(__file__).resolve().parent
M4_BIRTHS = ANALYSIS_DIR.parent / "runs" / "tierra-h4-test-20261126" / "births"
OUT_DIR = ANALYSIS_DIR.parent / "runs" / "tierra-remix-audit-20261216"


def _metrics(b: np.ndarray, steps: int) -> dict:
    from alife_research import tierra

    slot_i = tierra.BIRTH_FIELDS.index("slot")
    step_i = tierra.BIRTH_FIELDS.index("step")
    builder_i = tierra.BIRTH_FIELDS.index("builder")
    spd_i = tierra.BIRTH_FIELDS.index("speed")
    col_i = tierra.BIRTH_FIELDS.index("color")
    turn_i = tierra.BIRTH_FIELDS.index("turn")

    kids = b[(b[:, step_i] > 0) & (b[:, builder_i] > 0)]
    spd_map = {int(r[slot_i]): float(r[spd_i]) for r in b}
    col_map = {int(r[slot_i]): float(r[col_i]) for r in b}

    def sl(x, y):
        return float(np.cov(x, y)[0, 1] / x.var(ddof=1)) if len(x) > 5 and x.var() > 0 else float("nan")

    xs = np.array([spd_map[int(r[builder_i])] for r in kids if int(r[builder_i]) in spd_map])
    ys = np.array([float(r[spd_i]) for r in kids if int(r[builder_i]) in spd_map])
    xc = np.array([col_map[int(r[builder_i])] for r in kids if int(r[builder_i]) in col_map])
    yc = np.array([float(r[col_i]) for r in kids if int(r[builder_i]) in col_map])
    ts = np.array([int(r[step_i]) for r in kids if int(r[builder_i]) in spd_map])

    bins = ts // 10000
    dxs, dys, dxc, dyc = [], [], [], []
    for bn in np.unique(bins):
        m = bins == bn
        if m.sum() >= 10:
            dxs.append(xs[m] - xs[m].mean())
            dys.append(ys[m] - ys[m].mean())
            dxc.append(xc[m] - xc[m].mean())
            dyc.append(yc[m] - yc[m].mean())
    h_spd_bin = sl(np.concatenate(dxs), np.concatenate(dys)) if dxs else float("nan")
    h_col_bin = sl(np.concatenate(dxc), np.concatenate(dyc)) if dxc else float("nan")

    def climb(col):
        hatched = b[b[:, step_i] > 0]
        xs_c, ys_c = [], []
        for k in range(10):
            lo, hi = k * steps / 10, (k + 1) * steps / 10
            sub = hatched[(hatched[:, step_i] >= lo) & (hatched[:, step_i] <= hi)]
            if len(sub):
                xs_c.append((k + 0.5) * steps / 10 / 100000.0)
                ys_c.append(float(sub[:, col].mean()))
        return float(np.polyfit(xs_c, ys_c, 1)[0]) if len(xs_c) >= 3 else float("nan")

    hatched = b[b[:, step_i] > 0]
    early = hatched[hatched[:, step_i] < steps * 0.1]
    late = hatched[hatched[:, step_i] >= steps * 0.9]
    return {
        "births": int(len(hatched)),
        "spd_climb": round(climb(spd_i), 2),
        "col_climb": round(climb(col_i), 2),
        "turn_climb": round(climb(turn_i), 2),
        "h_spd_full": round(sl(xs, ys), 3),
        "h_col_full": round(sl(xc, yc), 3),
        "h_spd_bin10k": round(h_spd_bin, 3),
        "h_col_bin10k": round(h_col_bin, 3),
        "spd_start": round(float(early[:, spd_i].mean()), 1) if len(early) else None,
        "spd_end": round(float(late[:, spd_i].mean()), 1) if len(late) else None,
        "col_start": round(float(early[:, col_i].mean()), 1) if len(early) else None,
        "col_end": round(float(late[:, col_i].mean()), 1) if len(late) else None,
    }


def _patch_tierra_remix(mode: str):
    """Patch tierra._remix (or _sweep/_drift) inside this worker process before JIT compilation."""
    from functools import partial
    import jax
    import jax.numpy as jnp
    from alife_research import tierra

    if mode == "even":
        def _remix_even(count, weighted):
            safe = jnp.maximum(count, 1)[:, None]
            q = weighted // safe
            rem = weighted - q * safe
            up = (2 * rem > safe) | ((2 * rem == safe) & ((q & 1) == 1))
            return jnp.where(count[:, None] > 0, q + up.astype(jnp.int32), 0)

        tierra._remix = _remix_even
    elif mode == "stoch":
        def _remix_stoch(count, weighted, seed, t, tag):
            safe = jnp.maximum(count, 1)[:, None]
            q = weighted // safe
            rem = weighted - q * safe
            sites = jnp.arange(count.shape[0], dtype=jnp.int32)[:, None]
            traits = jnp.arange(weighted.shape[1], dtype=jnp.int32)[None, :]
            h = tierra._rnd(seed, tag, t, sites * 8 + traits)
            u = (h % safe.astype(jnp.uint32)).astype(jnp.int32)
            up = u < rem
            return jnp.where(count[:, None] > 0, q + up.astype(jnp.int32), 0)

        def _sweep_stoch(t, seed, b, cells, genome, toucher, touch_step):
            sites = tierra.N * tierra.N
            alive = b["slot"] > 0
            h = b["H"] >> 8
            cos, sin = tierra._COS[h][:, None], tierra._COS[(h + 192) & 255][:, None]
            cx, cy = (b["X"] >> 8)[:, None], (b["Y"] >> 8)[:, None]
            dx, dy = jnp.asarray(tierra.OFFSETS[:, 0])[None, :], jnp.asarray(tierra.OFFSETS[:, 1])[None, :]
            px, py = cx + dx, cy + dy
            in_grid = (px >= 0) & (px < tierra.N) & (py >= 0) & (py < tierra.N)
            s = jnp.clip(py, 0, tierra.N - 1) * tierra.N + jnp.clip(px, 0, tierra.N - 1)
            r, m = b["r"][:, None], b["m"][:, None]
            d2 = dx * dx + dy * dy
            valid = alive[:, None] & in_grid & (d2 <= r * r) & tierra._DISH[s]
            along, across = dx * cos + dy * sin, dy * cos - dx * sin
            wedge = (m > 0) & (along > 0) & (jnp.abs(across) * tierra._COS[m] < along * tierra._COS[(m + 192) & 255])
            body = valid
            slot = jnp.broadcast_to(b["slot"][:, None], body.shape)
            claim = jnp.full(sites + 1, jnp.iinfo(jnp.int32).max, jnp.int32).at[jnp.where(body, s, sites)].min(slot)
            owner = body & (claim[s] == slot)

            side = jnp.where(across >= 0, 1, -1)
            rho = tierra._isqrt(d2 * 1048576)
            ux, uy = (dx * 1048576) // jnp.maximum(rho, 1), (dy * 1048576) // jnp.maximum(rho, 1)
            k = (h[:, None] + side * m) & 255
            wc, ws = tierra._COS[k], tierra._COS[(k + 192) & 255]
            proj = dx * wc + dy * ws
            d_side = jnp.abs(dx * ws - dy * wc)
            toward_mouth = (m > 0) & (proj > 0) & (d_side < r * 1024 - rho)
            kk = (h[:, None] + side * (m - 64)) & 255
            ux, uy = jnp.where(toward_mouth, tierra._COS[kk], ux), jnp.where(toward_mouth, tierra._COS[(kk + 192) & 255], uy)
            ahead = wedge | ((dx == 0) & (dy == 0))
            ux, uy = jnp.where(ahead, cos, ux), jnp.where(ahead, sin, uy)
            bits = tierra._rnd(seed, tierra.PUSH, t, s)
            sx, sy = tierra._dither(ux, (bits & 1023).astype(jnp.int32)), tierra._dither(uy, ((bits >> 10) & 1023).astype(jnp.int32))
            qx, qy = px + sx, py + sy
            q = jnp.clip(qy, 0, tierra.N - 1) * tierra.N + jnp.clip(qx, 0, tierra.N - 1)
            ok = (qx >= 0) & (qx < tierra.N) & (qy >= 0) & (qy < tierra.N) & tierra._DISH[q]
            dest = jnp.arange(sites + 1).at[jnp.where(owner, s, sites)].set(jnp.where(ok, q, s))[:sites]

            moved = (dest != jnp.arange(sites)) & (cells > 0)
            new_cells = jnp.zeros(sites, jnp.int32).at[dest].add(cells)
            new_genome = _remix_stoch(new_cells, jnp.zeros((sites, tierra.TRAITS), jnp.int32).at[dest].add(genome * cells[:, None]), seed, t, 91)
            pusher = jnp.full(sites, -1, jnp.int32).at[dest].max(jnp.where(moved, claim[:sites], -1))
            touched = pusher >= 0
            return new_cells, new_genome, jnp.where(touched, pusher, toucher), jnp.where(touched, t, touch_step)

        def _drift_stoch(t, seed, p, cells, genome):
            sites = tierra.N * tierra.N
            grid = cells.reshape(tierra.N, tierra.N)
            pad = jnp.pad(grid, 1)
            n4 = (pad[1:-1, 2:] + pad[1:-1, :-2] + pad[2:, 1:-1] + pad[:-2, 1:-1]).reshape(-1)
            base = (p["base"] * 16) // (16 + p["stick"] * n4)
            h = tierra._rnd(seed, tierra.DRIFT, t, jnp.arange(sites))
            amount = (cells * base + (h & 0xFFFF).astype(jnp.int32)) >> 16
            spill = jnp.maximum(cells - p["cap"], 0) >> 2
            amount = jnp.minimum(amount, cells - 4 * spill)
            xs, ys = jnp.arange(sites) % tierra.N, jnp.arange(sites) // tierra.N
            d = ((h >> 16) & 3).astype(jnp.int32)
            stay = cells
            arrivals = []
            for k in range(4):
                x, y = xs + tierra._DX[k], ys + tierra._DY[k]
                q = jnp.clip(y, 0, tierra.N - 1) * tierra.N + jnp.clip(x, 0, tierra.N - 1)
                ok = (x >= 0) & (x < tierra.N) & (y >= 0) & (y < tierra.N) & tierra._DISH[q]
                out = jnp.where(ok, spill + jnp.where(d == k, amount, 0), 0)
                stay = stay - out
                arrivals.append((q, out))
            new_cells, weighted = stay, genome * stay[:, None]
            for q, out in arrivals:
                new_cells = new_cells.at[q].add(out)
                weighted = weighted.at[q].add(genome * out[:, None])
            return new_cells, _remix_stoch(new_cells, weighted, seed, t, 92)

        tierra._sweep = _sweep_stoch
        tierra._drift = _drift_stoch

    @partial(jax.jit, static_argnames=("steps",))
    def _advance_kernel_patched(state, t0, seed, p, steps: int):
        def body(i, st):
            t = t0 + i
            bots = tierra._move_bots(t, seed, p["tumble"], st["bots"])
            cells, genome, toucher, touch_step = tierra._sweep(t, seed, bots, st["cells"], st["genome"], st["toucher"], st["touch_step"])
            cells, genome = tierra._drift(t, seed, p, cells, genome)
            return {"bots": bots, "cells": cells, "genome": genome, "toucher": toucher, "touch_step": touch_step}
        return jax.lax.fori_loop(0, steps, body, state)

    tierra.advance_kernel = _advance_kernel_patched


def _run_one(job: dict) -> dict:
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    sys.path.insert(0, str(ANALYSIS_DIR))
    _patch_tierra_remix(job["mode"])
    from alife_research import tierra
    from alife_research.tierra_heredity import Heredity, HeredityDish

    p = tierra.TierraParams(**job["params"])
    h = Heredity(**job["heredity"])
    t0 = time.perf_counter()
    dish = HeredityDish.build(p, h)
    dish.advance(job["steps"])
    wall = time.perf_counter() - t0
    b = dish.births_array()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / f"{job['key']}.npy", b)
    m = _metrics(b, job["steps"])
    m["key"] = job["key"]
    m["m4_ref"] = job["m4_ref"]
    m["mode"] = job["mode"]
    m["steps"] = job["steps"]
    m["wall_s"] = round(wall, 1)
    return m


def main():
    sys.path.insert(0, str(ANALYSIS_DIR))
    from tierra_h2_maps import T2, clone

    BG = [0, 128, 128, 128, 128]
    jobs = []
    for s in (1100, 1101):
        c = clone(s)
        jobs.append({
            "key": f"q2c-w1.0-even-s{s}", "m4_ref": f"q2c-w1.0-s{s}", "mode": "even", "steps": 200_000,
            "params": {**T2, "seed": s, "starts": [c] * T2["bots"]},
            "heredity": {"writeback": 1.0, "background": c},
        })
        jobs.append({
            "key": f"q2c-w1.0-stoch-s{s}", "m4_ref": f"q2c-w1.0-s{s}", "mode": "stoch", "steps": 200_000,
            "params": {**T2, "seed": s, "starts": [c] * T2["bots"]},
            "heredity": {"writeback": 1.0, "background": c},
        })
        jobs.append({
            "key": f"q1-hNone-stoch-s{s}", "m4_ref": f"q1-hNone-s{s}", "mode": "stoch", "steps": 150_000,
            "params": {**T2, "seed": s},
            "heredity": {"halflife": None, "background": BG},
        })
        jobs.append({
            "key": f"q3-k1.0-stoch-s{s}", "m4_ref": f"q3-k1.0-s{s}", "mode": "stoch", "steps": 100_000,
            "params": {**T2, "seed": s},
            "heredity": {"shed_nothing": True, "contact": 1.0, "background": BG},
        })

    print(f"Running Tierra unbiased _remix audit: {len(jobs)} dishes on 8 workers...", flush=True)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(8) as pool:
        results = list(pool.map(_run_one, jobs))
    wall = time.perf_counter() - t0

    # Compute matching metrics on saved M4 originals for direct comparison
    m4_orig = {}
    for r in results:
        ref = r["m4_ref"]
        if ref not in m4_orig:
            f = M4_BIRTHS / f"{ref}.npy"
            if f.exists():
                m4_orig[ref] = _metrics(np.load(f), r["steps"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "audit.json").write_text(json.dumps({"total_wall_s": round(wall, 1), "results": results, "m4_orig": m4_orig}, indent=2))

    print(f"\nAudit complete in {wall:.1f} s ({wall / 60:.1f} min).\n")
    hdr = f"{'Dish':<24} {'spd_clm':>7} {'col_clm':>7} {'trn_clm':>7} {'h_full':>7} {'h_b10k':>7} {'hc_b10k':>7} {'spd(s->e)':>12} {'col(s->e)':>12} {'Wall':>5}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        ref = r["m4_ref"]
        o = m4_orig.get(ref)
        if o:
            print(
                f"{'M4 ' + ref:<24} {o['spd_climb']:+7.1f} {o['col_climb']:+7.1f} {o['turn_climb']:+7.1f} "
                f"{o['h_spd_full']:+7.3f} {o['h_spd_bin10k']:+7.3f} {o['h_col_bin10k']:+7.3f} "
                f"{str(o['spd_start'])+'->'+str(o['spd_end']):>12} {str(o['col_start'])+'->'+str(o['col_end']):>12} {'ref':>5}"
            )
        print(
            f"{r['key']:<24} {r['spd_climb']:+7.1f} {r['col_climb']:+7.1f} {r['turn_climb']:+7.1f} "
            f"{r['h_spd_full']:+7.3f} {r['h_spd_bin10k']:+7.3f} {r['h_col_bin10k']:+7.3f} "
            f"{str(r['spd_start'])+'->'+str(r['spd_end']):>12} {str(r['col_start'])+'->'+str(r['col_end']):>12} {r['wall_s']:4.0f}s"
        )
        print()


if __name__ == "__main__":
    main()
