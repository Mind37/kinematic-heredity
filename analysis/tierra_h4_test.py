"""ideas10-1-plan.md M4: the pre-registered test (see the plan's "Pre-registration" section), fresh seeds 1100-1111.

Arms (252 dishes, T2's dish, background color 128, every birth log saved):
  q1       half-life {10000, 20000, 40000, 80000, none}, 150k steps
  q2c      clone founders (U2's clone; loose cells at the clone's state), writeback {0, 0.25, 0.5, 1}, 200k steps
  q2v      varied founders, writeback {0, 1}, 100k steps
  q3       shed-nothing, contact {0, 0.01, 0.03, 0.1, 1}, 100k steps
Dishes run through tierra_h2_maps.simulate (same measures as M2). After the runs, the pre-registered rows are
evaluated and written to <root>/test.json.

Run from alife/research:
  python analysis/tierra_h4_test.py [--root runs/tierra-h4-test-<time>]        # runs (resumable), then evaluates
  python analysis/tierra_h4_test.py --root runs/tierra-h4-test-<time> --evaluate-only"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from tierra_h2_maps import T2, clone, simulate

SEEDS = range(1100, 1112)
BG = [0, 128, 128, 128, 128]
HALFLIVES = (10000, 20000, 40000, 80000, None)
CLONE_W = (0.0, 0.25, 0.5, 1.0)
VARIED_W = (0.0, 1.0)
CONTACT = (0.0, 0.01, 0.03, 0.1, 1.0)
CLIMB_PER_H = 59.0  # M2's clone arms, least squares through the origin


def jobs() -> list[dict]:
    out = []
    for s in SEEDS:
        for hl in HALFLIVES:
            out.append({"key": f"q1-h{hl}-s{s}", "steps": 150_000, "params": {**T2, "seed": s},
                        "heredity": {"halflife": float(hl) if hl else None, "background": BG}})
        c = clone(s)
        for w in CLONE_W:
            out.append({"key": f"q2c-w{w}-s{s}", "steps": 200_000,
                        "params": {**T2, "seed": s, "starts": [c] * T2["bots"]},
                        "heredity": {"writeback": w, "background": c}})
        for w in VARIED_W:
            out.append({"key": f"q2v-w{w}-s{s}", "steps": 100_000, "params": {**T2, "seed": s},
                        "heredity": {"writeback": w, "background": BG}})
        for k in CONTACT:
            out.append({"key": f"q3-k{k}-s{s}", "steps": 100_000, "params": {**T2, "seed": s},
                        "heredity": {"shed_nothing": True, "contact": k, "background": BG}})
    return [{**j, "save_births": True} for j in out]


# --- evaluation ---------------------------------------------------------------------------------------------------

def arm(rows: dict, prefix: str, measure: str) -> dict:
    v = np.array([r[measure] for k, r in rows.items() if k.rsplit("-s", 1)[0] == prefix], float)
    n_all = len(v)
    v = v[np.isfinite(v)]
    return {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))), "n": len(v), "missing": n_all - len(v)}


def diff(a: dict, b: dict) -> dict:
    z = (a["mean"] - b["mean"]) / np.hypot(a["se"], b["se"])
    return {"a": a["mean"], "b": b["mean"], "z": float(z), "pass": bool(z >= 3)}


def below(a: dict, x: float) -> dict:
    return {"mean": a["mean"], "upper": a["mean"] + 3 * a["se"], "limit": x, "pass": bool(a["mean"] + 3 * a["se"] < x)}


def halfway(rel: dict) -> float:
    hl = [10000, 20000, 40000, 80000]
    for lo, hi in zip(hl[:-1], hl[1:]):
        if rel[lo] < 0.5 <= rel[hi]:
            f = (0.5 - rel[lo]) / (rel[hi] - rel[lo])
            return float(np.exp(np.log(lo) + f * (np.log(hi) - np.log(lo))))
    return float("nan")


def evaluate(root: Path) -> dict:
    rows = {r["key"]: r for r in map(json.loads, (root / "dishes.jsonl").read_text().splitlines())}
    h = lambda p: arm(rows, p, "h_speed")
    climb = lambda p: arm(rows, p, "tenths_slope")
    out = {}
    # Q1
    none = h("q1-hNone")
    rel = {hl: h(f"q1-h{hl}")["mean"] / none["mean"] for hl in HALFLIVES[:-1]}
    band = {10000: (0.06, 0.12), 20000: (0.23, 0.31), 40000: (0.49, 0.58), 80000: (0.70, 0.81)}
    hw = halfway(rel)
    out["Q1a"] = {"halfway": hw, "range": [30000, 45000], "pass": bool(30000 <= hw <= 45000)}
    out["Q1b"] = {"relative": {str(k): v for k, v in rel.items()},
                  "inside": int(sum(band[k][0] <= v <= band[k][1] for k, v in rel.items()))}
    out["Q1c"] = {"h_none": none, "inside": bool(0.53 <= none["mean"] <= 0.61)}
    out["Q1_arms"] = {str(hl): {"h": h(f"q1-h{hl}"), "climb": climb(f"q1-h{hl}"),
                                "h_color": arm(rows, f"q1-h{hl}", "h_color")} for hl in HALFLIVES}
    # Q2
    c = {w: {"h": h(f"q2c-w{w}"), "climb": climb(f"q2c-w{w}"), "h_color": arm(rows, f"q2c-w{w}", "h_color")}
         for w in CLONE_W}
    v = {w: {"h": h(f"q2v-w{w}"), "climb": climb(f"q2v-w{w}")} for w in VARIED_W}
    out["Q2a"] = diff(c[1.0]["climb"], c[0.0]["climb"])
    b1, b2 = below(c[0.0]["climb"], 5), below(c[0.0]["h"], 0.08)
    out["Q2b"] = {"climb": b1, "h": b2, "pass": b1["pass"] and b2["pass"]}
    above0 = {"mean": v[0.0]["climb"]["mean"], "z": v[0.0]["climb"]["mean"] / v[0.0]["climb"]["se"]}
    above0["pass"] = bool(above0["z"] >= 3)
    lower = diff(v[1.0]["climb"], v[0.0]["climb"])
    out["Q2c"] = {"above_zero": above0, "below_w1": lower, "pass": above0["pass"] and lower["pass"]}
    out["Q2d"] = {str(w): {"h_speed": c[w]["h"]["mean"], "h_color": c[w]["h_color"]["mean"],
                           "within": bool(abs(c[w]["h"]["mean"] - c[w]["h_color"]["mean"]) <= 0.05)}
                  for w in CLONE_W[1:]}
    out["Q2_arms"] = {"clone": {str(w): x for w, x in c.items()}, "varied": {str(w): x for w, x in v.items()}}
    # Q3
    k = {kk: {"h": h(f"q3-k{kk}"), "climb": climb(f"q3-k{kk}"), "h_toucher": arm(rows, f"q3-k{kk}", "h_speed_toucher"),
              "h_color": arm(rows, f"q3-k{kk}", "h_color")} for kk in CONTACT}
    out["Q3a"] = diff(k[1.0]["h"], k[0.0]["h"])
    out["Q3b"] = diff(k[0.1]["h"], k[0.0]["h"])
    out["Q3c"] = below(k[0.0]["h"], 0.08)
    above = [kk for kk in CONTACT[1:] if diff(k[kk]["h"], k[0.0]["h"])["pass"]]
    out["Q3d"] = {"smallest_k_above_control": min(above) if above else None,
                  "z": {str(kk): diff(k[kk]["h"], k[0.0]["h"])["z"] for kk in CONTACT[1:]},
                  "as_predicted": bool(above and min(above) <= 0.03)}
    out["Q3_arms"] = {str(kk): x for kk, x in k.items()}
    # Q4
    pred = CLIMB_PER_H * c[0.25]["h"]["mean"]
    got = c[0.25]["climb"]["mean"]
    out["Q4a"] = {"h": c[0.25]["h"]["mean"], "predicted_climb": pred, "climb": got, "ratio": got / pred,
                  "pass": bool(0.75 <= got / pred <= 1.25)}
    means = [c[w]["climb"]["mean"] for w in CLONE_W]
    hs = [c[w]["h"]["mean"] for w in CLONE_W]
    out["Q4b"] = {"climb": means, "h": hs, "pass": bool(all(np.diff(means) > 0) and all(np.diff(hs) > 0))}
    lost = [key for key, r in rows.items() if not np.isfinite(r["tenths_slope"])]
    out["missing_climb"] = lost
    out["dishes"] = len(rows)
    return out


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--root", default="")
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--evaluate-only", action="store_true")
    args = a.parse_args()
    root = Path(args.root) if args.root else Path("runs") / f"tierra-h4-test-{time.strftime('%Y%m%d-%H%M%S')}"
    root.mkdir(parents=True, exist_ok=True)
    out = root / "dishes.jsonl"
    if not args.evaluate_only:
        all_jobs = jobs()
        done = {json.loads(line)["key"] for line in out.read_text().splitlines()} if out.exists() else set()
        todo = [{**j, "root": str(root)} for j in all_jobs if j["key"] not in done]
        todo.sort(key=lambda j: -j["steps"])
        print(f"{root}: {len(all_jobs)} dishes, {len(done)} done, {len(todo)} to run", flush=True)
        os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
        t0 = time.time()
        with mp.get_context("spawn").Pool(args.workers) as pool, out.open("a") as f:
            for n, r in enumerate(pool.imap_unordered(simulate, todo), 1):
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"{n}/{len(todo)} {time.time() - t0:.0f}s {r['key']} h={r['h_speed']:.2f} "
                      f"climb={r['tenths_slope']:.1f}", flush=True)
        print(f"done in {time.time() - t0:.0f} s", flush=True)
    result = evaluate(root)
    (root / "test.json").write_text(json.dumps(result, indent=1))
    for key in ("Q1a", "Q2a", "Q2b", "Q2c", "Q3a", "Q3b", "Q3c", "Q4a", "Q4b"):
        print(key, "PASS" if result[key]["pass"] else "FAIL")
    print(f"wrote {root / 'test.json'}")


if __name__ == "__main__":
    main()
