import numpy as np

from alife_research import tierra_runs as tr


def lineage(h2: float, n: int = 3000, seed: int = 0):
    """Synthetic births: 50 founders, then each bot's parent is an earlier bot and its speed is h2 * parent's +
    (1 - h2) * 128 + noise, so the parent-offspring slope is h2. Lifespans are 100 steps."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        slot = i + 1
        if i < 50:
            parent, born, gen, speed = 0, 0, 0, rng.uniform(0, 255)
        else:
            j = rng.integers(max(0, i - 200), i)
            parent, born, gen = rows[j][0], i, rows[j][6] + 1
            speed = h2 * rows[j][12] + (1 - h2) * 128 + rng.normal(0, 20)
        rows.append([slot, born, parent, parent, parent, 1, gen, 600, 0, 0, 0, 128, int(np.clip(speed, 0, 255)), 128,
                     int(rng.integers(0, 256))])
    births = np.array(rows, np.int32)
    deaths = np.stack([births[:, 0], births[:, 1] + 100], axis=1)
    end = int(births[:, 1].max()) + 50
    return births, deaths[deaths[:, 1] < end], end


def test_heritability_recovers_the_built_in_slope():
    for h2 in (0.0, 0.5, 0.9):
        L = tr.lives(*lineage(h2))
        h = tr.heritability(L)
        assert abs(h["speed"]["h2"] - h2) < 4 * h["speed"]["se"] + 0.03, (h2, h["speed"])
        assert abs(h["color"]["h2"]) < 4 * h["color"]["se"] + 0.03  # random marker
        assert np.isnan(h["mouth"]["h2"])  # never varies


def test_slope_handles_degenerate_input():
    assert np.isnan(tr.slope(np.ones(10), np.arange(10.0))[0])
    assert tr.slope(np.arange(10.0), np.ones(10))[0] == 0.0


def test_lives_count_offspring_and_completeness():
    births, deaths, end = lineage(0.5, n=400)
    L = tr.lives(births, deaths, end)
    assert L["kids"].sum() == (births[:, 2] > 0).sum()
    assert (L["complete"] == (L["died"] < end)).all()


def test_activity_sums_lifetimes_per_genotype():
    births, deaths, end = lineage(0.5, n=400)
    L = tr.lives(births, deaths, end)
    a = tr.activity(L, end)
    assert np.isclose(a["final"].sum(), (L["died"] - L["born"]).sum())
    assert (np.diff(a["waves"], axis=1) >= 0).all()


def test_phylogeny_of_a_chain():
    rows = [[k + 1, k * 10, k, k, k, 1, k, 600, 0, 0, 0, 128, 128, 128, 0] for k in range(6)]
    births = np.array(rows, np.int32)
    deaths = np.array([[k + 1, k * 10 + 15] for k in range(5)], np.int32)
    L = tr.lives(births, deaths, 100)
    ph = tr.phylogeny(L, 100)
    assert ph["max_generation"] == 5 and ph["founder_lineages_alive"] == 1 and ph["children_per_parent"] == 1.0


def test_control_check_flags_heritability():
    ok = {"channel": "none", "mutation": None,
          "heritability": {"speed": {"mean": 0.01, "se": 0.02}, "fitness": {"mean": -0.1, "se": 0.02}}}
    bad = {"channel": "none", "mutation": None, "heritability": {"speed": {"mean": 0.4, "se": 0.05}}}
    assert tr.control_check([ok])["passed"]
    assert not tr.control_check([bad])["passed"]


def founders_and_late(founder_speed: int, late_speed: int, founder_color: int, late_color: int):
    """Eight founders at step 0 and eight offspring late in a 300-step run, with set speeds and colors."""
    rows = [[k + 1, 0, 0, 0, 0, 2, 0, 600, 0, 0, 0, 128, founder_speed, 128, founder_color] for k in range(8)]
    rows += [[9 + k, 250, 1, 1, 1, 2, 1, 600, 0, 0, 0, 128, late_speed, 128, late_color] for k in range(8)]
    births = np.array(rows, np.int32)
    return tr.lives(births, np.zeros((0, 2), np.int32), 300)


def test_response_is_measured_against_the_dishs_own_founders():
    r = tr.response(founders_and_late(founder_speed=100, late_speed=160, founder_color=140, late_color=150), 300)
    assert r["founders"]["speed"] == 100 and r["speed"] == 60
    assert r["vs_expected"]["speed"] == 160 - tr.EXPECTED  # the old baseline, kept and labeled
    assert r["color"] == 10 and r["speed_minus_marker"] == 50


def test_by_seed_averages_a_seeds_dishes_before_pooling():
    def dish(seed, value):
        return {"params": {"channel": 2, "seed": seed}, "r": {"speed_minus_marker": value}}
    # Seed 1's two dishes (sharing founders) count once, as their mean, 20; seed 2 gives 40.
    pooled = tr.by_seed([dish(1, 10.0), dish(1, 30.0), dish(2, 40.0)], "speed_minus_marker")["imprint"]
    assert pooled["n"] == 2 and pooled["mean"] == 30.0


def test_effective_parents_falls_with_unequal_offspring():
    # Parent 1 has three offspring and parent 2 one: two parents, (3 + 1)^2 / (9 + 1) = 1.6 effective.
    rows = [[1, 0, 0, 0, 0, 2, 0, 600, 0, 0, 0, 128, 128, 128, 0], [2, 0, 0, 0, 0, 2, 0, 600, 0, 0, 0, 128, 128, 128, 0]]
    rows += [[3 + k, 100, 1 if k < 3 else 2, 0, 0, 2, 1, 600, 0, 0, 0, 128, 128, 128, 0] for k in range(4)]
    L = tr.lives(np.array(rows, np.int32), np.zeros((0, 2), np.int32), 300)
    assert tr.effective_parents(L, 0, 300) == (2, 1.6)
    # Even contributions: as many effective parents as parents.
    rows[-1][2] = 2; rows[-2][2] = 2
    L = tr.lives(np.array(rows, np.int32), np.zeros((0, 2), np.int32), 300)
    assert tr.effective_parents(L, 0, 300) == (2, 2.0)


def test_founder_rows_follow_the_recorded_parent_line():
    # Founders 1 and 2; 3 is 1's child, 4 is 3's, 5 is 2's; 6 hatched from an untouched pile (no parent).
    rows = [[1, 0, 0], [2, 0, 0], [3, 10, 1], [4, 20, 3], [5, 30, 2], [6, 40, 0]]
    births = np.array([r + [0] * 12 for r in rows], np.int32)
    np.testing.assert_array_equal(tr.founder_rows(births), [0, 1, 0, 0, 1, 5])
