"""Follow-up confirmation for clonal contact-mediated inheritance in Tierra (unbiased stochastic _remix).

Addresses evaluation items 5A, 5B, and 5C:
  A. Independent fresh-seed replication on disjoint seeds 1300-1307 (8 dishes, 200k steps, clone speed 60,
     shed_nothing=True, contact=1.0, unbiased stochastic _remix).
  B. Exact cohort Price equation split (Delta z_bar = Cov(w, z)/w_bar + E(w Delta z)/w_bar) on both
     the original block (1200-1207) and the replication block (1300-1307), for speed and neutral color.
  C. Direct competition assay (16 replicates late-vs-clone + 8 replicates late-vs-matched, 40k steps each,
     under the same contact k=1.0, shed_nothing=True, unbiased _remix dish) testing whether late bots
     from 1200-1207 out-reproduce clone-speed-60 rivals and whether the edge is carried by speed.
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
ORIG_DIR = ANALYSIS_DIR.parent / "runs" / "tierra-clone-contact-20261216"
OUT_DIR = ANALYSIS_DIR.parent / "runs" / "tierra-clone-contact-followup-20261216"
REP_SEEDS = list(range(1300, 1308))
TRAIT_IDX = {"speed": 12, "color": 14}


def price_split(b: np.ndarray, steps: int, trait: str = "speed", n_cohorts: int = 10) -> dict:
    """Exact cohort Price decomposition across time windows using recorded parent (col 2, builder).

    For each cohort of bots born in [t0, t1) (stopping 10k steps before end so lives are complete),
    computes:
      total        = mean_offspring_z - mean_cohort_z
      selection    = Cov(w_i, z_i) / w_bar
      transmission = E(w_i * (z_off_i - z_i)) / w_bar
    """
    col = TRAIT_IDX[trait]
    slots = b[:, 0].astype(int)
    born = b[:, 1].astype(int)
    parent = b[:, 2].astype(int)
    z = b[:, col].astype(float)

    # Map parent slot -> list of offspring indices (excluding founders)
    kids_of: dict[int, list[int]] = {}
    for i in range(len(b)):
        if born[i] > 0 and parent[i] > 0:
            kids_of.setdefault(int(parent[i]), []).append(i)

    # Cohorts across [0, steps - 10_000) so parent lives are complete (max life ~6000 steps)
    cutoff = steps - 10_000
    edges = np.linspace(0, cutoff, n_cohorts + 1, dtype=int)
    totals, sels, trans = [], [], []
    for k in range(n_cohorts):
        if k == 0:
            idx = np.flatnonzero((born >= edges[k]) & (born < edges[k + 1]))
        else:
            idx = np.flatnonzero((born >= edges[k]) & (born < edges[k + 1]))
        if len(idx) < 5:
            continue
        w = np.array([len(kids_of.get(int(slots[i]), ())) for i in idx], float)
        w_bar = float(w.mean())
        if w_bar <= 0:
            continue
        zi = z[idx]
        z_bar = float(zi.mean())
        dz = np.zeros(len(idx), float)
        all_off = []
        for j, i in enumerate(idx):
            ks = kids_of.get(int(slots[i]), ())
            if ks:
                off_z = z[ks]
                dz[j] = float(off_z.mean() - zi[j])
                all_off.extend(off_z.tolist())
        sel = float(np.mean((w - w_bar) * (zi - z_bar)) / w_bar)
        tr = float(np.mean(w * dz) / w_bar)
        tot = float(np.mean(all_off) - z_bar)
        totals.append(tot)
        sels.append(sel)
        trans.append(tr)
    return {
        "n_cohorts": len(totals),
        "total_mean": round(float(np.mean(totals)), 4) if totals else float("nan"),
        "selection_mean": round(float(np.mean(sels)), 4) if sels else float("nan"),
        "transmission_mean": round(float(np.mean(trans)), 4) if trans else float("nan"),
        "total_sum": round(float(np.sum(totals)), 3),
        "selection_sum": round(float(np.sum(sels)), 3),
        "transmission_sum": round(float(np.sum(trans)), 3),
    }


def _run_rep(job: dict) -> dict:
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    sys.path.insert(0, str(ANALYSIS_DIR))
    from tierra_remix_audit import _metrics, _patch_tierra_remix
    _patch_tierra_remix("stoch")
    from alife_research import tierra
    from alife_research.tierra_heredity import Heredity, HeredityDish

    p = tierra.TierraParams(**job["params"])
    h = Heredity(**job["heredity"])
    t0 = time.perf_counter()
    dish = HeredityDish.build(p, h)
    dish.advance(job["steps"])
    wall = time.perf_counter() - t0
    b = dish.births_array()

    bdir = OUT_DIR / "births"
    bdir.mkdir(parents=True, exist_ok=True)
    np.save(bdir / f"{job['key']}.npy", b)

    m = _metrics(b, job["steps"])
    m["key"] = job["key"]
    m["seed"] = job["seed"]
    m["steps"] = job["steps"]
    m["wall_s"] = round(wall, 1)
    m["price_speed"] = price_split(b, job["steps"], "speed")
    m["price_color"] = price_split(b, job["steps"], "color")
    return m


def _run_assay(job: dict) -> dict:
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    sys.path.insert(0, str(ANALYSIS_DIR))
    from tierra_remix_audit import _patch_tierra_remix
    _patch_tierra_remix("stoch")
    from alife_research import tierra
    from alife_research.tierra_heredity import Heredity, HeredityDish

    p = tierra.TierraParams(**job["params"])
    h = Heredity(**job["heredity"])
    t0 = time.perf_counter()
    dish = HeredityDish.build(p, h)
    dish.advance(job["steps"])
    wall = time.perf_counter() - t0
    b = dish.births_array()

    # First 8 founders are group 0 (late), next 8 are group 1 (clone or speed-matched)
    is_f = b[:, 1] == 0
    f_slots = b[is_f, 0].astype(int)
    slot_grp = {int(s): (0 if i < 8 else 1) for i, s in enumerate(f_slots)}
    kids_g0 = int(sum(1 for i in range(len(b)) if b[i, 1] > 0 and slot_grp.get(int(b[i, 2]), -1) == 0))
    kids_g1 = int(sum(1 for i in range(len(b)) if b[i, 1] > 0 and slot_grp.get(int(b[i, 2]), -1) == 1))
    tot = kids_g0 + kids_g1
    share = kids_g0 / tot if tot > 0 else float("nan")

    # Builder-attributed share (col 3) as cross-check
    b_g0 = int(sum(1 for i in range(len(b)) if b[i, 1] > 0 and slot_grp.get(int(b[i, 3]), -1) == 0))
    b_g1 = int(sum(1 for i in range(len(b)) if b[i, 1] > 0 and slot_grp.get(int(b[i, 3]), -1) == 1))
    b_share = b_g0 / (b_g0 + b_g1) if (b_g0 + b_g1) > 0 else float("nan")

    return {
        "key": job["key"],
        "assay": job["assay"],
        "rep": job["rep"],
        "late_kids": kids_g0,
        "rival_kids": kids_g1,
        "late_share": round(float(share), 4),
        "late_builder_share": round(float(b_share), 4),
        "total_births": int((b[:, 1] > 0).sum()),
        "wall_s": round(wall, 1),
    }


def summarize_vals(vals):
    a = np.array(vals, float)
    a = a[np.isfinite(a)]
    m = float(a.mean())
    se = float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0
    t = m / se if se > 0 else float("inf")
    return {"mean": round(m, 4), "se": round(se, 4), "t": round(t, 2), "n": int(len(a)),
            "vals": [round(float(x), 4) for x in a]}


def main():
    sys.path.insert(0, str(ANALYSIS_DIR))
    from tierra_h2_maps import T2, clone

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Part B1: Price split on already-saved original 1200-1207 runs ---
    orig_price_spd, orig_price_col = [], []
    late_pools = []
    for s in range(1200, 1208):
        b = np.load(ORIG_DIR / "births" / f"clone-k1.0-s{s}.npy")
        orig_price_spd.append(price_split(b, 200_000, "speed"))
        orig_price_col.append(price_split(b, 200_000, "color"))
        late_pools.append(b[b[:, 1] >= 180_000, 10:15])

    print("=== Part B (Original 1200-1207 Price Split) ===", flush=True)
    for label, arr in (("speed", orig_price_spd), ("color", orig_price_col)):
        tot = summarize_vals([x["total_mean"] for x in arr])
        sel = summarize_vals([x["selection_mean"] for x in arr])
        tr = summarize_vals([x["transmission_mean"] for x in arr])
        print(
            f"  {label:5s}: total={tot['mean']:+.3f}±{tot['se']:.3f} (t={tot['t']:+.2f})  "
            f"selection={sel['mean']:+.3f}±{sel['se']:.3f} (t={sel['t']:+.2f})  "
            f"transmission={tr['mean']:+.3f}±{tr['se']:.3f} (t={tr['t']:+.2f})",
            flush=True,
        )

    # --- Part A: Independent replication on disjoint seeds 1300-1307 ---
    rep_jobs = []
    for s in REP_SEEDS:
        c = clone(s)
        rep_jobs.append({
            "key": f"clone-k1.0-rep-s{s}",
            "seed": s,
            "steps": 200_000,
            "params": {**T2, "seed": s, "starts": [c] * T2["bots"]},
            "heredity": {"shed_nothing": True, "contact": 1.0, "background": c},
        })

    # --- Part C: Competition assay (16 late-vs-clone + 8 late-vs-matched, 40k steps each) ---
    assay_jobs = []
    for assay_name, n_reps in (("late-vs-clone", 16), ("late-vs-matched", 8)):
        for r in range(n_reps):
            src_idx = r % len(late_pools)
            rng = np.random.default_rng(7000 + (0 if assay_name == "late-vs-clone" else 100) + r)
            pool = late_pools[src_idx]
            late = pool[rng.choice(len(pool), 8, replace=len(pool) < 8)].tolist()
            c_base = clone(1200 + src_idx)
            if assay_name == "late-vs-clone":
                rivals = [list(c_base) for _ in range(8)]
            else:
                rivals = [[c_base[0], c_base[1], int(late[i][2]), c_base[3], c_base[4]] for i in range(8)]
            starts = late + rivals
            assay_jobs.append({
                "key": f"{assay_name}-r{r}",
                "assay": assay_name,
                "rep": r,
                "steps": 40_000,
                "params": {**T2, "bots": 16, "seed": 500 + r, "starts": starts},
                "heredity": {"shed_nothing": True, "contact": 1.0, "background": c_base},
            })

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    print(f"\nRunning Part A (8 fresh-seed replications 1300-1307, 200k steps) on 8 workers...", flush=True)
    with ctx.Pool(8) as pool:
        rep_results = list(pool.map(_run_rep, rep_jobs))
    rep_results.sort(key=lambda r: r["seed"])
    t_rep = time.perf_counter() - t0
    print(f"Part A finished in {t_rep:.1f}s ({t_rep/60:.1f} min).", flush=True)

    t1 = time.perf_counter()
    print(f"\nRunning Part C ({len(assay_jobs)} competition assay dishes, 40k steps) on 8 workers...", flush=True)
    with ctx.Pool(8) as pool:
        assay_results = list(pool.map(_run_assay, assay_jobs))
    t_assay = time.perf_counter() - t1
    print(f"Part C finished in {t_assay:.1f}s ({t_assay/60:.1f} min).", flush=True)

    rep_summary = {
        k: summarize_vals([r[k] for r in rep_results])
        for k in ("h_spd_full", "h_spd_bin10k", "h_col_bin10k", "spd_climb", "col_climb", "spd_start", "spd_end", "births")
    }
    rep_summary["spd_gain_above_60"] = summarize_vals([r["spd_end"] - 60.0 for r in rep_results])
    rep_summary["spd_minus_col_climb"] = summarize_vals([r["spd_climb"] - r["col_climb"] for r in rep_results])

    price_summary = {
        "orig_speed": {
            "total": summarize_vals([x["total_mean"] for x in orig_price_spd]),
            "selection": summarize_vals([x["selection_mean"] for x in orig_price_spd]),
            "transmission": summarize_vals([x["transmission_mean"] for x in orig_price_spd]),
        },
        "orig_color": {
            "total": summarize_vals([x["total_mean"] for x in orig_price_col]),
            "selection": summarize_vals([x["selection_mean"] for x in orig_price_col]),
            "transmission": summarize_vals([x["transmission_mean"] for x in orig_price_col]),
        },
        "rep_speed": {
            "total": summarize_vals([r["price_speed"]["total_mean"] for r in rep_results]),
            "selection": summarize_vals([r["price_speed"]["selection_mean"] for r in rep_results]),
            "transmission": summarize_vals([r["price_speed"]["transmission_mean"] for r in rep_results]),
        },
        "rep_color": {
            "total": summarize_vals([r["price_color"]["total_mean"] for r in rep_results]),
            "selection": summarize_vals([r["price_color"]["selection_mean"] for r in rep_results]),
            "transmission": summarize_vals([r["price_color"]["transmission_mean"] for r in rep_results]),
        },
    }

    assay_summary = {}
    for name in ("late-vs-clone", "late-vs-matched"):
        sub = [x for x in assay_results if x["assay"] == name]
        shares = [x["late_share"] for x in sub]
        excess = [x["late_share"] - 0.5 for x in sub]
        assay_summary[name] = {
            "late_share": summarize_vals(shares),
            "excess_over_0.5": summarize_vals(excess),
            "late_builder_share": summarize_vals([x["late_builder_share"] for x in sub]),
        }

    out = {
        "total_wall_s": round(time.perf_counter() - t0, 1),
        "rep_seeds": REP_SEEDS,
        "rep_summary": rep_summary,
        "rep_results": rep_results,
        "price_summary": price_summary,
        "assay_summary": assay_summary,
        "assay_results": assay_results,
    }
    out_path = OUT_DIR / "followup.json"
    out_path.write_text(json.dumps(out, indent=2))

    print("\n=== Part A Summary (Replication 1300-1307, n=8) ===")
    for k in ("h_spd_bin10k", "h_col_bin10k", "spd_start", "spd_end", "spd_gain_above_60", "spd_climb", "col_climb", "spd_minus_col_climb"):
        v = rep_summary[k]
        print(f"  {k:<20} {v['mean']:+.3f} ± {v['se']:.3f}  (t={v['t']:+.2f})")

    print("\n=== Part B Summary (Price Split, per cohort) ===")
    for k, v in price_summary.items():
        print(
            f"  {k:<11} total={v['total']['mean']:+.3f}±{v['total']['se']:.3f} "
            f"sel={v['selection']['mean']:+.3f}±{v['selection']['se']:.3f} (t={v['selection']['t']:+.2f}) "
            f"trans={v['transmission']['mean']:+.3f}±{v['transmission']['se']:.3f} (t={v['transmission']['t']:+.2f})"
        )

    print("\n=== Part C Summary (Competition Assay) ===")
    for name, v in assay_summary.items():
        s = v["late_share"]
        e = v["excess_over_0.5"]
        print(f"  {name:<16} share={s['mean']:.3f} ± {s['se']:.3f} (excess t={e['t']:+.2f}, n={s['n']})")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
