"""U0's shared outcomes (analysis/tierra_u_outcomes.py): windows, paired tests with strata, the bound check."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import tierra_u_outcomes as u  # noqa: E402


def births(rows):
    """rows: (born, speed); slots 1.., other columns zero."""
    b = np.zeros((len(rows), 15), np.int64)
    for i, (t, s) in enumerate(rows):
        b[i, 0], b[i, 1], b[i, u.SPEED] = i + 1, t, s
    return b


def test_trajectory_is_relative_to_founders_and_binned():
    b = births([(0, 100), (0, 120)] + [(k * 10 + 5, 110 + k) for k in range(10)])
    t = u.trajectory(b, 100)
    assert np.allclose(t, np.arange(10))  # founders' mean 110; one newborn per tenth
    assert np.isclose(u.slope(t, 4, 10), 1.0)
    assert np.isclose(u.slope(u.trajectory(b, 100, bins=20), 1, 20, minimum=3), 0.5)


def test_slope_needs_three_finite_bins():
    t = np.array([0, 0, 0, 1.0, np.nan, np.nan, np.nan, np.nan, np.nan, 2.0])
    assert np.isnan(u.slope(t, 4, 10))
    t[5] = 1.5
    assert np.isfinite(u.slope(t, 4, 10))


def test_paired_averages_strata_within_seed():
    arm = {(s, x): {"v": s + x} for s in range(4) for x in (1, 2, 3)}
    base = {(s, x): {"v": 0.0} for s in range(4) for x in (1, 2, 3)}
    base[(0, 3)]["v"] = np.nan  # seed 0 averages strata 1 and 2 only
    out = u.paired(arm, base, "v", strata=(1, 2, 3))
    assert out["n"] == 4
    assert np.allclose(out["seed_values"], [1.5, 3, 4, 5])
    flat = u.paired({0: {"v": 2.0}, 1: {"v": 4.0}}, {0: {"v": 1.0}, 1: {"v": 1.0}}, "v")
    assert flat["n"] == 2 and np.isclose(flat["mean"], 2.0)


def test_score_and_bounds():
    assert u.score({"t": 2.6}) == "+" and u.score({"t": -3}) == "-" and u.score({"t": -3}, False) == "0"
    assert u.score({"t": None}) == "?"
    assert np.isclose(u.near_bounds(np.array([0, 8, 9, 246, 247, 255])), 4 / 6)


def test_seed_blocks_are_fresh_and_disjoint():
    used = set(range(100, 108)) | set(range(200, 216)) | set(range(300, 316)) | set(range(400, 408)) | set(range(500, 508))
    blocks = [set(r) for r in u.SEEDS.values()]
    blocks += [{s + u.REPLICATION for s in b} for b in blocks]
    assert all(not (b & used) for b in blocks)
    assert sum(len(b) for b in blocks) == len(set().union(*blocks))


def test_sweeps_find_the_deepest_majority_ancestor():
    import tierra_u2_clone as u2
    rows = [(1, 0, 0, 100, 50), (2, 0, 0, 100, 50),  # founders: slot, born, parent, speed, color
            (3, 10, 1, 110, 48)]  # the mutant founding the sweep: +10 speed, -2 color
    slot = 4
    for k in range(8):  # bin 2 (steps 50-100): 6 of 8 newborns descend from slot 3
        rows.append((slot, 60 + k, 3 if k < 6 else 2, 110, 48)); slot += 1
    b = np.zeros((len(rows), 15), np.int64)
    for i, (s, t, p, sp, c) in enumerate(rows):
        b[i, 0], b[i, 1], b[i, 2], b[i, u.SPEED], b[i, u2.COLOR] = s, t, p, sp, c
        b[i, 6] = 0 if p == 0 else (1 if s == 3 or p == 2 else 2)
    sw = u2.sweeps(b, 200, bins=4)
    assert len(sw) == 1
    assert sw[0]["born"] == 10 and sw[0]["to_fifty"] == 90
    assert sw[0]["d_speed"] == 10 and sw[0]["d_color"] == -2
