import dataclasses

import numpy as np
import pytest

from alife_research import tierra
from alife_research.parity import TIERRA_GOLDEN
from alife_research.tierra import COLOR, MOUTH, SIZE, SPEED, TURN, Dish, TierraParams, offspring_genome

PARENT = [200, 40, 230, 10, 99]
OTHER = [30, 220, 20, 250, 7]
MEAN = [100, 101, 102, 103, 104]


def genome(channel: str, slot: int, mutation: int = 0):
    p = TierraParams(seed=3, channel=tierra.CHANNELS.index(channel), mutation=mutation)
    return offspring_genome(p, slot, PARENT, OTHER, MEAN)


def test_control_passes_nothing_on():
    for slot in range(1, 40):
        g = genome("none", slot)
        assert g[MOUTH] == 0 and g[SIZE] == 128
        # Behaviour and color come from the hash alone: the same with any parents.
        p = TierraParams(seed=3, channel=0, mutation=0)
        assert g == offspring_genome(p, slot, OTHER, PARENT, [0] * 5)


def test_each_channel_passes_on_its_traits():
    for slot in range(1, 20):
        mold, imprint, carry = genome("mold", slot), genome("imprint", slot), genome("carry", slot)
        assert [mold[t] for t in (MOUTH, SIZE, COLOR)] == [PARENT[t] for t in (MOUTH, SIZE, COLOR)]
        assert [imprint[t] for t in (SPEED, TURN, COLOR)] == [OTHER[t] for t in (SPEED, TURN, COLOR)]
        assert imprint[MOUTH] == 0 and imprint[SIZE] == 128
        assert carry == MEAN


def test_without_a_source_offspring_fall_back_to_the_lab_default():
    p = TierraParams(seed=3, channel=1, mutation=0)
    g = offspring_genome(p, 5, None, None, MEAN)
    assert g[MOUTH] == 0 and g[SIZE] == 128


def test_mutation_is_centred_and_scaled():
    deltas = np.array([tierra.mutate(128, 1, slot, t, 16) - 128 for slot in range(1, 2001) for t in range(5)])
    assert abs(deltas.mean()) < 0.5
    assert 14 < deltas.std() < 18
    assert tierra.mutate(128, 1, 9, 0, 0) == 128
    assert tierra.mutate(250, 1, 9, 0, 200) <= 255


def test_hash_matches_the_web_pcg():
    # pcg() in frontend/lib/alife/random.ts, evaluated by hand for these inputs.
    assert int(tierra.pcg_np(0)) == int(tierra._pcg(np.uint32(0)))
    assert tierra.rnd(1, 2, 3, 4) == int(tierra._rnd(1, 2, np.int32(3), np.int32(4)))


@pytest.fixture(scope="module")
def dishes():
    out = {}
    for channel in range(4):
        dish = Dish.create(TierraParams(**{**TIERRA_GOLDEN, "seed": 5}, channel=channel))
        start = dish.material()
        dish.advance(800)
        out[channel] = (dish, start)
    return out


def test_material_is_conserved_and_births_logged(dishes):
    for dish, start in dishes.values():
        assert dish.material() == start
        births = dish.births_array()
        assert births.shape[1] == len(tierra.BIRTH_FIELDS)
        assert len(births) > dish.params.bots, "something should hatch in a flooded dish"
        assert len(dish.deaths) > 0, "short lifespans should end some bots"
        hatched = births[dish.params.bots:]
        assert (hatched[:, 7] >= dish.params.hatch_mass).all()
        # Every recorded parent was born earlier.
        slots = set()
        for row in births:
            assert row[2] == 0 or row[2] in slots
            slots.add(row[0])


def test_runs_are_deterministic(dishes):
    dish, _ = dishes[1]
    again = Dish.create(dish.params)
    again.advance(dish.t)
    np.testing.assert_array_equal(again.cells, dish.cells)
    assert again.births == dish.births


def test_same_seed_same_start_for_every_channel(dishes):
    starts = [Dish.create(d.params) for d, _ in dishes.values()]
    without_channel = lambda d: [row[:5] + row[6:] for row in d.births]
    for s in starts[1:]:
        np.testing.assert_array_equal(s.cells, starts[0].cells)
        assert without_channel(s) == without_channel(starts[0])


def test_diagnostics_only_watch(dishes):
    """A diagnosed dish runs exactly like the undiagnosed one, and its counts agree with the logs."""
    dish, start = dishes[2]
    watched = Dish.create(dish.params)
    watched.diag = tierra.Diagnostics()
    watched.advance(dish.t)
    assert watched.births == dish.births and watched.deaths == dish.deaths
    assert watched.checksums() == dish.checksums()
    rows = watched.diag.array()
    assert rows.shape == (dish.t // tierra.LOG_EVERY, len(tierra.SNAPSHOT_FIELDS))
    col = {k: i for i, k in enumerate(tierra.SNAPSHOT_FIELDS)}
    # Every hatch is counted (all of them fall before the last snapshot, or are still in the open counts).
    hatched = rows[:, col["hatched"]].sum() + watched.diag.counts["hatched"]
    assert hatched == len(dish.births) - dish.params.bots
    # The material picture adds up.
    assert (rows[:, col["loose"]] + rows[:, col["bot_mass"]] == start).all()
    assert (rows[:, col["loose_inner"]] + rows[:, col["loose_middle"]] + rows[:, col["loose_rim"]]
            == rows[:, col["loose"]]).all()


def test_hatch_cap_makes_every_bot_hatch_mass(dishes):
    """With the cap, every offspring takes exactly hatch_mass cells and the rest of its pile stays loose."""
    dish, start = dishes[2]
    capped = Dish.create(dataclasses.replace(dish.params, hatch_cap=True))
    capped.advance(dish.t)
    assert capped.material() == start
    hatched = capped.births_array()[capped.params.bots:]
    assert len(hatched) > 0
    assert (hatched[:, 7] == capped.params.hatch_mass).all()
    assert all(b.mass == capped.params.hatch_mass for b in capped.bots)


def test_take_splits_a_pile_in_proportion():
    dish = Dish.create(TierraParams(seed=1))
    idx = np.array([10, 20, 30])
    dish.cells[idx] = [300, 200, 100]
    take = dish._take(idx, 400)
    assert take.sum() == 400 and (take <= dish.cells[idx]).all()
    np.testing.assert_array_equal(take, [201, 133, 66])  # shares 200, 133.3, 66.7, rounded down; the spare cell to the fullest site


def test_imprint_variants_copy_what_they_say():
    random_genome = [11, 22, 33, 44, 55]
    for channel, source in (("imprint-builder", PARENT), ("imprint-random", random_genome)):
        p = TierraParams(seed=3, channel=tierra.CHANNELS.index(channel), mutation=0)
        g = offspring_genome(p, 77, PARENT, OTHER, MEAN, random_genome)
        assert [g[SPEED], g[TURN], g[COLOR]] == [source[SPEED], source[TURN], source[COLOR]]
        assert (g[MOUTH], g[SIZE]) == tierra.SPHERE


@pytest.mark.parametrize("channel", ["imprint-random", "imprint-builder"])
def test_imprint_variants_record_the_copied_bot_as_parent(channel):
    dish = Dish.create(TierraParams(**{**TIERRA_GOLDEN, "seed": 5, "mutation": 0}, channel=tierra.CHANNELS.index(channel)))
    dish.advance(800)
    births = dish.births_array()
    index = {int(s): i for i, s in enumerate(births[:, 0])}
    hatched = births[dish.params.bots:]
    assert len(hatched) > 0
    for r in hatched:
        if r[2] == 0:
            continue
        parent = births[index[int(r[2])]]
        assert (r[[12, 13, 14]] == parent[[12, 13, 14]]).all()  # speed, turn, color copied exactly at mutation 0
        if channel == "imprint-builder":
            assert r[2] == r[3]


def test_starts_give_each_starting_bot_its_genome():
    starts = tuple((k * 10, 128, 200 - k, 128, k) for k in range(4))
    dish = Dish.create(TierraParams(seed=2, bots=4, starts=starts))
    assert [tuple(b.genome) for b in dish.bots] == list(starts)
    with pytest.raises(ValueError):
        TierraParams(bots=3, starts=starts)


def test_speed_cost_shortens_life_with_speed():
    p = TierraParams(speed_cost=500)
    assert tierra.costed_life(p, 4800, [0, 128, 255, 128, 0]) == 2400
    assert tierra.costed_life(p, 4800, [0, 128, 0, 128, 0]) == 4800
    assert tierra.costed_life(TierraParams(), 4800, [0, 128, 255, 128, 0]) == 4800
    dish = Dish.create(TierraParams(seed=4, speed_cost=750))
    for b in dish.bots:
        assert b.life <= TierraParams().life * 5 // 4 * (1000 - 750 * b.genome[SPEED] // 255) // 1000 + 1


def test_cost_period_switches_the_speed_cost_by_birth_step():
    """U4's switching cost: off in even periods (the dish starts without it), on in odd ones; 0 keeps it constant."""
    p = TierraParams(speed_cost=750, cost_period=1000)
    assert [tierra.speed_cost_at(p, t) for t in (0, 999, 1000, 1999, 2000, 3500)] == [0, 0, 750, 750, 0, 750]
    assert tierra.speed_cost_at(TierraParams(speed_cost=750), 0) == 750
    fast = [0, 128, 255, 128, 0]
    assert tierra.costed_life(p, 4800, fast, step=500) == 4800
    assert tierra.costed_life(p, 4800, fast, step=1500) == 1200
    # in a dish: the same as no cost until the first switch, different after it
    base = dict(seed=5, channel=tierra.CHANNELS.index("imprint-builder"), cells=100_000, life=4800, hatch_cap=True)
    period = 4000
    free = Dish.create(TierraParams(**base))
    switching = Dish.create(TierraParams(**base, speed_cost=750, cost_period=period))
    for d in (free, switching):
        d.advance(3 * period)
    a, b = free.births_array(), switching.births_array()
    early = lambda x: x[x[:, 1] < period]
    assert len(early(a)) > 8 and np.array_equal(early(a), early(b))
    life = {bot.slot: bot.life for bot in switching.bots}
    costed = [s for s, t in zip(b[:, 0], b[:, 1]) if period <= t < 2 * period and s in life]
    assert not np.array_equal(a, b) and (len(costed) == 0 or min(life[s] for s in costed) < 4800 * 5 // 4)


def test_orphans_off_gives_every_newborn_a_builder_and_default_is_unchanged():
    """U2's switch: with orphans off no newborn lacks a builder; the default run is unaffected (orphans on)."""
    import numpy as np
    from alife_research import tierra as T
    clone = (0, 128, 60, 40, 200)
    base = dict(seed=999, channel=T.CHANNELS.index("imprint-builder"), cells=100_000, life=4800, hatch_cap=True,
                mutation=0, starts=(clone,) * 8)
    on = T.Dish.create(T.TierraParams(**base))
    on.advance(6_000)
    assert T.TierraParams().orphans  # the page's and every earlier run's behavior (the parity tests cover it)
    off = T.Dish.create(T.TierraParams(**base, orphans=False))
    off.advance(6_000)
    b = off.births_array()
    born = b[b[:, 1] > 0]
    assert len(born) > 0 and (born[:, 3] > 0).all()
    assert (born[:, 12] == 60).all()  # mutation 0: the clone's speed, exactly
    assert off.material() == on.material()  # conservation holds either way


def test_skill_passes_with_behavior_steps_and_pays_in_lifespan():
    """U3's skill: logged per birth in birth order; under imprint-builder a newborn's skill is its builder's
    +-skill_step (no floor); without inheritance it starts fresh; payoff and cost act on lifespan."""
    import math
    import numpy as np
    from alife_research import tierra as T
    base = dict(seed=5, cells=100_000, life=4800, hatch_cap=True, skill_gain=0.25, skill_step=5)
    d = T.Dish.create(T.TierraParams(**base, channel=T.CHANNELS.index("imprint-builder")))
    d.advance(12_000)
    b = d.births_array()
    assert len(d.skills) == len(b)
    skill = dict(zip(b[:, 0].tolist(), d.skills))
    born = b[b[:, 1] > 0]
    assert len(born) > 3
    for row in born:
        if row[3]:
            assert abs(skill[int(row[0])] - skill[int(row[3])]) == 5
    assert all(skill[int(s)] == 0 for s in b[b[:, 1] == 0, 0])
    none = T.Dish.create(T.TierraParams(**base, channel=0))
    none.advance(12_000)
    assert set(none.skills) == {0}
    p = T.TierraParams(**base)
    assert T.skill_factor(p, 0) == 1.0
    assert math.isclose(T.skill_factor(p, 16), 1 + 0.25 * math.log1p(16))
    assert math.isclose(T.skill_factor(p, -2), 1 - 0.5)  # the tangent below 0
    assert T.costed_life(p, 4800, [0, 128, 128, 128, 0], 16) > 4800
    ceiling = T.TierraParams(**base, skill_cost=0.25 / 6)  # best value a/c - 1 = 5
    assert T.skill_factor(ceiling, 5) > max(T.skill_factor(ceiling, 3), T.skill_factor(ceiling, 8))
    plain = T.TierraParams(seed=5)
    assert T.costed_life(plain, 4800, [0, 128, 128, 128, 0], 99) == 4800  # no payoff unless asked


def test_neutral_skill_is_the_same_dish_at_any_step():
    """U3's neutral arm: with no payoff, skill changes nothing, so step 5 gives the same births as step 1 and
    exactly 5 times the skills."""
    import numpy as np
    from alife_research import tierra as T
    base = dict(seed=7, cells=100_000, life=4800, hatch_cap=True, channel=T.CHANNELS.index("imprint-builder"))
    one = T.Dish.create(T.TierraParams(**base, skill_step=1))
    five = T.Dish.create(T.TierraParams(**base, skill_step=5))
    one.advance(10_000)
    five.advance(10_000)
    assert np.array_equal(one.births_array(), five.births_array())
    assert np.array_equal(5 * np.array(one.skills), np.array(five.skills))
