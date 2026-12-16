"""Biobot Tierra T7 (tierra-followup-plan.md): the pre-registered test, computed exactly as registered.

Primary, per condition (imprint, imprint-builder) at mutation 16, main block, paired with the same seed's control
(with the amendment recorded in the plan before any T7 result: the windows cover the climb, after sorting and
before the trait's bound):
  S1  per dish, the least-squares slope of mean newborn speed per tenth of the run over tenths 2-5; passes if the
      mean of (condition - control) over seeds is positive with t >= 2.6
  S2  per dish, the Price change of cohort w2 under the recorded parent; same pass rule
The originally registered windows (S1 over tenths 2-10, S2 over cohorts w2-w5) are reported as secondary.
  S3  (imprint-builder) the late bots' share of offspring against founder-like bots in T5's assay; passes if above
      0.5 with t >= 2.6
Secondary (no pass mark): mutation 48's level held (mean newborn speed in tenths 6-10 minus own founders, paired
with the control); the replication block's S1 and S2 signs; speed minus color in the last third; extinctions.

Run from alife/research:
  python analysis/tierra_t7_test.py --main runs/tierra-t7-full-<time> --replication runs/tierra-t7-replication-<time>
      --assay runs/tierra-t5-assay-<time>/assay.json
Writes t7.json in the main block's folder and prints the table."""
import argparse
import json
from pathlib import Path

import numpy as np

from alife_research import tierra, tierra_price as tp, tierra_runs as tr

THRESHOLD = 2.6
SPEED = 12
COLOR = 14


def tenths(births: np.ndarray, end: int) -> np.ndarray:
    edges = np.linspace(0, end, 11)
    return np.array([births[(births[:, 1] > a) & (births[:, 1] <= b), SPEED].mean()
                     if ((births[:, 1] > a) & (births[:, 1] <= b)).any() else np.nan for a, b in zip(edges[:-1], edges[1:])])


def per_dish(d: dict) -> dict:
    births, deaths, end = d["births"], d["deaths"], d["steps"]
    t = tenths(births, end)

    def slope(first: int, last: int) -> float:  # tenths numbered from 1
        x = np.arange(first, last + 1)
        y = t[first - 1:last]
        ok = np.isfinite(y)
        return float(np.polyfit(x[ok], y[ok], 1)[0]) if ok.sum() >= 2 else np.nan

    complete = tr.lives(births, deaths, end)["complete"]
    changes = {label: tp.cohort_price(births, complete, tp.MAPPINGS["recorded"], "speed", a, b)["change"]
               for label, a, b in tp.cohorts(end)}
    later = [changes[k] for k in ("w2", "w3", "w4", "w5")]
    s1, s1_registered = slope(2, 5), slope(2, 10)
    s2 = float(changes["w2"])
    s2_registered = float(np.nanmean(later)) if np.isfinite(later).any() else np.nan
    founders = births[births[:, 1] == 0]
    late = births[births[:, 1] >= 2 * end // 3]
    marker = (float(late[:, SPEED].mean() - founders[:, SPEED].mean())
              - float(late[:, COLOR].mean() - founders[:, COLOR].mean())) if len(late) else np.nan
    dead = set(deaths[:, 0].tolist())
    return {"s1": s1, "s2": s2, "s1_registered": s1_registered, "s2_registered": s2_registered, "level": float(np.nanmean(t[5:]) - founders[:, SPEED].mean()),
            "speed_minus_marker": marker, "extinct": all(int(s) in dead for s in births[:, 0])}


def load(folder: Path) -> dict[tuple[str, int, int], dict]:
    out = {}
    for d in tr.load_dishes(folder):
        p = d["params"]
        out[(tierra.CHANNELS[p["channel"]], p["mutation"], p["seed"])] = per_dish(d)
    return out


def paired(results: dict, channel: str, mutation: int, key: str) -> dict:
    diffs = [r[key] - results[("none", 0, seed)][key] for (c, m, seed), r in results.items()
             if c == channel and m == mutation and ("none", 0, seed) in results
             and np.isfinite(r[key]) and np.isfinite(results[("none", 0, seed)][key])]
    v = np.array(diffs)
    mean, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
    return {"mean": mean, "se": se, "t": mean / se if se > 0 else float("inf"), "n": len(v)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--replication", required=True)
    ap.add_argument("--assay", required=True, help="assay.json from T5's script run on the main block")
    args = ap.parse_args()
    main_r, rep_r = load(Path(args.main)), load(Path(args.replication))
    assay = json.loads(Path(args.assay).read_text())["summary"]
    out = {"threshold": THRESHOLD, "primary": {}, "secondary": {}}
    for channel in ("imprint", "imprint-builder"):
        entry = {k: paired(main_r, channel, 16, k) for k in ("s1", "s2")}
        for k in ("s1", "s2"):
            entry[k]["pass"] = entry[k]["mean"] > 0 and entry[k]["t"] >= THRESHOLD
        if channel == "imprint-builder":
            share = assay["imprint-builder|late-vs-founder"]["late_offspring_share"]
            t = (share["mean"] - 0.5) / share["se"]
            entry["s3"] = {"mean": share["mean"], "se": share["se"], "t": t, "n": share["n"],
                           "pass": share["mean"] > 0.5 and t >= THRESHOLD}
        entry["confirmed"] = all(entry[k]["pass"] for k in entry if k.startswith("s"))
        out["primary"][channel] = entry
        out["secondary"][channel] = {
            "m48_level": paired(main_r, channel, 48, "level"),
            "replication_s1": paired(rep_r, channel, 16, "s1"), "replication_s2": paired(rep_r, channel, 16, "s2"),
            "s1_registered": paired(main_r, channel, 16, "s1_registered"),
            "s2_registered": paired(main_r, channel, 16, "s2_registered"),
            "speed_minus_marker": tr._mean_se(r["speed_minus_marker"] for (c, m, _), r in main_r.items()
                                              if c == channel and m == 16)}
    out["secondary"]["extinct"] = {"main": sum(r["extinct"] for r in main_r.values()), "main_dishes": len(main_r),
                                   "replication": sum(r["extinct"] for r in rep_r.values()),
                                   "replication_dishes": len(rep_r)}
    (Path(args.main) / "t7.json").write_text(json.dumps(out, indent=2))
    f = lambda v: f"{v['mean']:+.2f} ± {v['se']:.2f} (t {v['t']:.1f}, n {v['n']})"
    for channel, e in out["primary"].items():
        print(f"{channel}: {'CONFIRMED' if e['confirmed'] else 'not confirmed'}")
        for k in ("s1", "s2", "s3"):
            if k in e:
                print(f"  {k.upper()} {f(e[k])}  {'pass' if e[k]['pass'] else 'fail'}")
        sec = out["secondary"][channel]
        print(f"  secondary: mutation 48 level {f(sec['m48_level'])}; replication S1 {f(sec['replication_s1'])},"
              f" S2 {f(sec['replication_s2'])}; speed minus marker {sec['speed_minus_marker']['mean']:+.1f}")
        print(f"  as originally registered: S1 (tenths 2-10) {f(sec['s1_registered'])}, S2 (w2-w5)"
              f" {f(sec['s2_registered'])}")
    print(f"extinct: {out['secondary']['extinct']}")


if __name__ == "__main__":
    main()
