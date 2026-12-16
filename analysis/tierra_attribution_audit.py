"""Verify sensitivity of clonal contact-transfer heritability and Price split to parental attribution
(builder col 3 vs. last toucher col 4) across both 8-seed blocks (1200-1207 and 1300-1307),
plus source-clustered uncertainty for the 40k-step competition assay.

Reads only already-saved birth logs; runs no new simulations.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "runs"
ORIG_BDIR = RUNS / "tierra-clone-contact-20261216" / "births"
REP_BDIR = RUNS / "tierra-clone-contact-followup-20261216" / "births"
FOLLOWUP_JSON = RUNS / "tierra-clone-contact-followup-20261216" / "followup.json"
OUT_JSON = RUNS / "tierra-clone-contact-followup-20261216" / "attribution_audit.json"

TRAIT_COL = {"speed": 12, "color": 14}


def h_bin10k(b: np.ndarray, pcol: int, tcol: int) -> float:
    slots = {int(r[0]): float(r[tcol]) for r in b}
    kids = b[(b[:, 1] > 0) & (b[:, pcol] > 0)]
    xs = np.array([slots[int(r[pcol])] for r in kids if int(r[pcol]) in slots], float)
    ys = np.array([float(r[tcol]) for r in kids if int(r[pcol]) in slots], float)
    ts = np.array([int(r[1]) for r in kids if int(r[pcol]) in slots], int)
    bins = ts // 10_000
    dxs, dys = [], []
    for bn in np.unique(bins):
        m = bins == bn
        if m.sum() >= 10:
            dxs.append(xs[m] - xs[m].mean())
            dys.append(ys[m] - ys[m].mean())
    dxa, dya = np.concatenate(dxs), np.concatenate(dys)
    return float(np.cov(dxa, dya)[0, 1] / dxa.var(ddof=1))


def price_split_col(b: np.ndarray, pcol: int, tcol: int, steps: int = 200_000, n_cohorts: int = 10) -> dict:
    slots = b[:, 0].astype(int)
    born = b[:, 1].astype(int)
    parent = b[:, pcol].astype(int)
    z = b[:, tcol].astype(float)

    kids_of: dict[int, list[int]] = {}
    for i in range(len(b)):
        if born[i] > 0 and parent[i] > 0:
            kids_of.setdefault(int(parent[i]), []).append(i)

    cutoff = steps - 10_000
    edges = np.linspace(0, cutoff, n_cohorts + 1, dtype=int)
    totals, sels, trans = [], [], []
    for k in range(n_cohorts):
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
        totals.append(float(np.mean(all_off) - z_bar))
        sels.append(float(np.mean((w - w_bar) * (zi - z_bar)) / w_bar))
        trans.append(float(np.mean(w * dz) / w_bar))
    return {
        "total": float(np.mean(totals)),
        "selection": float(np.mean(sels)),
        "transmission": float(np.mean(trans)),
    }


def joint_distinct_reg(b: np.ndarray, tcol: int) -> tuple[float, float, int]:
    """Within-10k-bin joint OLS of offspring trait on BOTH builder and last-toucher trait,
    excluding all births where builder == last_toucher.
    """
    slots = {int(r[0]): float(r[tcol]) for r in b}
    kids = b[(b[:, 1] > 0) & (b[:, 3] > 0) & (b[:, 4] > 0) & (b[:, 3] != b[:, 4])]
    xb, xt, y, ts = [], [], [], []
    for r in kids:
        bi, ti = int(r[3]), int(r[4])
        if bi in slots and ti in slots:
            xb.append(slots[bi])
            xt.append(slots[ti])
            y.append(float(r[tcol]))
            ts.append(int(r[1]))
    xb = np.array(xb, float)
    xt = np.array(xt, float)
    y = np.array(y, float)
    ts = np.array(ts, int)
    bins = ts // 10_000
    dxb, dxt, dy = [], [], []
    for bn in np.unique(bins):
        m = bins == bn
        if m.sum() >= 10:
            dxb.append(xb[m] - xb[m].mean())
            dxt.append(xt[m] - xt[m].mean())
            dy.append(y[m] - y[m].mean())
    X = np.column_stack([np.concatenate(dxb), np.concatenate(dxt)])
    Y = np.concatenate(dy)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return float(coef[0]), float(coef[1]), int(len(Y))


def offset_bootstrap(sels: list[float], trs: list[float], n_boot: int = 10_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    s = np.array(sels, float)
    t = np.array(trs, float)
    point = float(-t.mean() / s.mean())
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    ratios = -t[idx].mean(axis=1) / s[idx].mean(axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"point": round(point, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def ms(vals):
    a = np.array(vals, float)
    m = float(a.mean())
    se = float(a.std(ddof=1) / np.sqrt(len(a)))
    t = m / se if se > 0 else float("inf")
    return {"mean": round(m, 4), "se": round(se, 4), "t": round(t, 2)}


def analyze_block(bdir: Path, pattern: str) -> dict:
    files = sorted(bdir.glob(pattern))
    disagree = []
    out = {}
    for role, pcol in (("builder", 3), ("toucher", 4)):
        out[role] = {}
        for trait, tcol in TRAIT_COL.items():
            hs, tots, sels, trs = [], [], [], []
            for f in files:
                b = np.load(f)
                if role == "builder" and trait == "speed":
                    kids = b[(b[:, 1] > 0) & (b[:, 3] > 0) & (b[:, 4] > 0)]
                    disagree.append(float((kids[:, 3] != kids[:, 4]).mean()))
                hs.append(h_bin10k(b, pcol, tcol))
                ps = price_split_col(b, pcol, tcol)
                tots.append(ps["total"])
                sels.append(ps["selection"])
                trs.append(ps["transmission"])
            out[role][trait] = {
                "h_bin10k": ms(hs),
                "total": ms(tots),
                "selection": ms(sels),
                "transmission": ms(trs),
            }
    out["builder_toucher_disagree"] = ms(disagree)
    # Joint regression excluding same-parent births
    out["joint_distinct"] = {}
    for trait, tcol in TRAIT_COL.items():
        bs, ts_c = [], []
        for f in files:
            b = np.load(f)
            cb, ct, _ = joint_distinct_reg(b, tcol)
            bs.append(cb)
            ts_c.append(ct)
        out["joint_distinct"][trait] = {"builder_coef": ms(bs), "toucher_coef": ms(ts_c)}
    # Bootstrap CI for builder speed transmission offset fraction (-tr / sel)
    b_sels = [price_split_col(np.load(f), 3, TRAIT_COL["speed"])["selection"] for f in files]
    b_trs = [price_split_col(np.load(f), 3, TRAIT_COL["speed"])["transmission"] for f in files]
    out["builder_speed_offset_fraction"] = offset_bootstrap(b_sels, b_trs)
    return out


def main():
    orig = analyze_block(ORIG_BDIR, "clone-k1.0-s*.npy")
    rep = analyze_block(REP_BDIR, "clone-k1.0-rep-s*.npy")

    # Source-clustered SE for late-vs-clone (16 replicates across 8 source dishes: rep r uses source r % 8)
    fu = json.loads(FOLLOWUP_JSON.read_text())
    lvc = [x for x in fu["assay_results"] if x["assay"] == "late-vs-clone"]
    by_src = {}
    for x in lvc:
        by_src.setdefault(x["rep"] % 8, []).append(x["late_share"])
    src_means = [float(np.mean(v)) for _, v in sorted(by_src.items())]
    lvc_clustered = ms(src_means)
    lvc_clustered_excess = ms([m - 0.5 for m in src_means])

    res = {
        "orig_1200_1207": orig,
        "rep_1300_1307": rep,
        "late_vs_clone_clustered": {"share": lvc_clustered, "excess": lvc_clustered_excess},
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))

    for name, blk in (("Original (1200-1207)", orig), ("Replication (1300-1307)", rep)):
        d = blk["builder_toucher_disagree"]
        print(f"=== {name} (builder != toucher in {d['mean']*100:.1f}% ± {d['se']*100:.1f}% of births) ===")
        for role in ("builder", "toucher"):
            sp = blk[role]["speed"]
            co = blk[role]["color"]
            print(
                f"  {role:7s} speed: h={sp['h_bin10k']['mean']:+.3f}±{sp['h_bin10k']['se']:.3f}  "
                f"sel={sp['selection']['mean']:+.3f}±{sp['selection']['se']:.3f} (t={sp['selection']['t']:+.2f})  "
                f"tr={sp['transmission']['mean']:+.3f}±{sp['transmission']['se']:.3f}  "
                f"tot={sp['total']['mean']:+.3f}±{sp['total']['se']:.3f}"
            )
            print(
                f"  {role:7s} color: h={co['h_bin10k']['mean']:+.3f}±{co['h_bin10k']['se']:.3f}  "
                f"sel={co['selection']['mean']:+.3f}±{co['selection']['se']:.3f}  "
                f"tr={co['transmission']['mean']:+.3f}±{co['transmission']['se']:.3f}"
            )
    print(
        f"\nlate-vs-clone clustered by source dish (n=8): "
        f"{lvc_clustered['mean']:.3f} ± {lvc_clustered['se']:.3f} (excess t={lvc_clustered_excess['t']:+.2f})"
    )
    print("\n=== Joint regression (excluding builder == last_toucher) & offset bootstrap ===")
    for name, blk in (("Original (1200-1207)", orig), ("Replication (1300-1307)", rep)):
        js = blk["joint_distinct"]["speed"]
        jc = blk["joint_distinct"]["color"]
        ob = blk["builder_speed_offset_fraction"]
        print(
            f"  {name}: speed builder={js['builder_coef']['mean']:+.3f}±{js['builder_coef']['se']:.3f}  "
            f"toucher={js['toucher_coef']['mean']:+.3f}±{js['toucher_coef']['se']:.3f} | "
            f"color builder={jc['builder_coef']['mean']:+.3f}±{jc['builder_coef']['se']:.3f}  "
            f"toucher={jc['toucher_coef']['mean']:+.3f}±{jc['toucher_coef']['se']:.3f}"
        )
        print(f"    builder offset fraction: {ob['point']*100:.1f}% (95% CI {ob['ci95'][0]*100:.0f}%–{ob['ci95'][1]*100:.0f}%)")


if __name__ == "__main__":
    main()
