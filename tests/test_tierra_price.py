import numpy as np

from alife_research import tierra_price as tp
from alife_research.tierra_runs import lives


def row(slot, step, parent=0, builder=0, toucher=0, mass=600, speed=128, color=0):
    return [slot, step, parent, builder, toucher, 2, 0, mass, 64, 64, 0, 128, speed, 128, color]


def test_price_on_a_worked_example():
    # Parents with speeds 100 and 200 leave 1 and 3 offspring; the first's child is 110, the second's 190, 200, 210.
    # Offspring mean 177.5 against parents' 150: change 27.5 = selection 25 (Cov(w, z) = 50, mean w = 2) +
    # transmission 2.5 (E(w dz) = (1 * 10 + 3 * 0) / 2 = 5, over mean w).
    out = tp.price(np.array([100.0, 200.0]), np.array([1, 3]), np.array([110.0, 200.0]))
    assert np.isclose(out["change"], 27.5) and np.isclose(out["selection"], 25.0)
    assert np.isclose(out["transmission"], 2.5) and out["offspring"] == 4


def random_genealogy(seed=0, n=600, end=6000):
    """Founders at step 0, then births whose builder and toucher are random earlier bots; offspring copy the
    toucher's speed with noise; lifespans 300 steps."""
    rng = np.random.default_rng(seed)
    rows = [row(k + 1, 0, speed=int(rng.integers(0, 256))) for k in range(10)]
    for k in range(10, n):
        step = int(10 + k * (end - 400) / n)
        alive = [r for r in rows if r[1] <= step < r[1] + 300]
        b, t = (alive[int(rng.integers(len(alive)))] for _ in range(2))
        speed = int(np.clip(t[12] + rng.normal(0, 10), 0, 255))
        rows.append(row(k + 1, step, parent=t[0], builder=b[0], toucher=t[0], speed=speed))
    births = np.array(rows, np.int32)
    deaths = np.stack([births[:, 0], births[:, 1] + 300], axis=1)
    return births, deaths[deaths[:, 1] < end], end


def test_cohort_price_reconstructs_the_change_exactly():
    births, deaths, end = random_genealogy()
    complete = lives(births, deaths, end)["complete"]
    for column in tp.MAPPINGS.values():
        for label, a, b in tp.cohorts(end):
            out = tp.cohort_price(births, complete, column, "speed", a, b)
            if not np.isfinite(out["change"]):
                continue
            assert np.isclose(out["change"], out["selection"] + out["transmission"]), (label, out)
            # And the change is what it says: the offspring's mean minus the complete cohort's mean.
            born = births[:, 1]
            cohort = (born == 0) if b == 0 else (born >= a) & (born < b) & (born > 0)
            parents = set(births[cohort & complete, 0].tolist())
            kids = np.isin(births[:, column], list(parents)) & (births[:, column] > 0)
            expected = births[kids, 12].mean() - births[cohort & complete, 12].mean()
            assert np.isclose(out["change"], expected)


def test_exact_copies_are_all_selection_under_their_own_mapping():
    births, deaths, end = random_genealogy()
    births[10:, 12] = [births[np.flatnonzero(births[:, 0] == t)[0], 12] for t in births[10:, 4]]  # no noise
    complete = lives(births, deaths, end)["complete"]
    out = tp.cohort_price(births, complete, tp.MAPPINGS["toucher"], "speed", 0, 0)
    assert np.isclose(out["transmission"], 0.0) and np.isclose(out["change"], out["selection"])
    # Read through the builder instead, the same copying shows up partly as transmission.
    other = tp.cohort_price(births, complete, tp.MAPPINGS["builder"], "speed", 0, 0)
    assert abs(other["transmission"]) > 1


def test_rehatch_flags_a_birth_one_maturation_after_a_like_death():
    births = np.array([row(1, 0, mass=3000), row(2, 0), row(3, 165, builder=2, mass=3050), row(4, 400, builder=2)],
                      np.int32)
    deaths = np.array([[1, 100]], np.int32)
    np.testing.assert_array_equal(tp.rehatch_flags(births, deaths), [False, False, True, False])


def test_builders_vs_copied():
    # Bot 1 builds both piles; bot 2 is copied both times and is faster by 50.
    births = np.array([row(1, 0, speed=100), row(2, 0, speed=150), row(3, 50, 2, 1, 2), row(4, 80, 2, 1, 2)], np.int32)
    out = tp.builders_vs_copied(births, np.array([[1, 200], [2, 200], [3, 300], [4, 300]], np.int32), 1000)
    assert out["toucher_not_builder"] == 1.0 and out["toucher_minus_builder_speed"] == 50.0


def test_pile_transmission_of_a_faithful_copy():
    births = np.array([row(1, 0)] + [row(2 + k, 10 + k, 1, 1, 1, speed=40 * k, color=5) for k in range(5)], np.int32)
    pile = np.array([[2 + k, 0, 128, 40 * k, 128, 9] for k in range(5)], np.int32)
    out = tp.pile_transmission(births, pile)
    assert np.isclose(out["speed"]["on_pile"], 1.0) and np.isnan(out["speed"]["on_parent"])
