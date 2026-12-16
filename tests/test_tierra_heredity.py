import numpy as np

from alife_research import tierra
from alife_research.tierra import Dish, TierraParams
from alife_research.tierra_heredity import BACKGROUND, Heredity, HeredityDish, heritability, stochastic_round

SMALL = {"cells": 40_000, "bots": 8, "hatch_mass": 600, "life": 2400, "hatch_cap": True, "mutation": 16}


def carry_params(seed: int = 1) -> TierraParams:
    return TierraParams(**SMALL, seed=seed, channel=tierra.CHANNELS.index("carry"))


def test_defaults_match_carry_birth_for_birth():
    p = carry_params()
    plain = Dish.create(p)
    plain.advance(6000)
    ours = HeredityDish.build(p, Heredity())
    ours.advance(6000)
    assert len(plain.births) > 8  # some hatches happened
    np.testing.assert_array_equal(plain.births_array(), ours.births_array())
    assert plain.pile_means == ours.pile_means
    np.testing.assert_array_equal(plain.cells, ours.cells)
    np.testing.assert_array_equal(plain.genome, ours.genome)


def test_build_forces_the_carry_channel():
    p = TierraParams(**SMALL, seed=1, channel=tierra.CHANNELS.index("imprint"))
    assert tierra.CHANNELS[HeredityDish.build(p, Heredity()).params.channel] == "carry"


def test_shed_nothing_without_contact_leaves_every_pile_at_background():
    dish = HeredityDish.build(carry_params(2), Heredity(shed_nothing=True))
    dish.advance(8000)
    assert len(dish.pile_means) > 3
    means = np.array(dish.pile_means)[:, 1:]
    np.testing.assert_array_equal(means, np.broadcast_to(BACKGROUND.astype(int), means.shape))


def test_stochastic_rounding_is_unbiased():
    rng = np.random.default_rng(0)
    x = np.full(200_000, 10.3)
    assert abs(stochastic_round(x, rng).mean() - 10.3) < 0.01
    assert set(np.unique(stochastic_round(x, rng))) == {10, 11}


def test_memory_relaxes_toward_background_and_conserves_cells():
    dish = HeredityDish.build(carry_params(3), Heredity(halflife=100.0))
    site = int(np.flatnonzero(dish.cells)[0])
    dish.genome[site] = [255, 255, 255, 255, 255]
    before = dish.material()
    for _ in range(40):  # 400 steps = 4 half-lives, applied without moving anything
        dish._memory()
    assert dish.material() == before
    np.testing.assert_allclose(dish.genome[site], BACKGROUND + (255 - BACKGROUND) / 16, atol=4)


def test_contact_moves_pushed_cells_toward_the_pusher():
    dish = HeredityDish.build(carry_params(4), Heredity(contact=1.0))
    bot = dish.bots[0]
    site = int(np.flatnonzero(dish.cells)[0])
    dish.toucher[site], dish.touch_step[site] = bot.slot, 50
    dish._contact(since=40)
    np.testing.assert_array_equal(dish.genome[site], bot.genome)
    other = int(np.flatnonzero(dish.cells)[1])
    dish.toucher[other], dish.touch_step[other] = bot.slot, 30  # pushed before the interval: untouched
    kept = dish.genome[other].copy()
    dish._contact(since=40)
    np.testing.assert_array_equal(dish.genome[other], kept)


def test_writeback_zero_releases_cell_state_not_behaviour():
    dish = HeredityDish.build(carry_params(5), Heredity(writeback=0.0))
    bot = dish.bots[0]
    dish.cell_state[bot.slot] = [10, 20, 30, 40, 50]
    bot.genome = [200, 200, 200, 200, 200]
    dish.cells[:] = 0
    dish.genome[:] = 0
    dish._release(bot)
    live = dish.cells > 0
    assert live.sum() > 0
    np.testing.assert_array_equal(np.unique(dish.genome[live], axis=0), [[10, 20, 30, 40, 50]])
    assert bot.genome == [200, 200, 200, 200, 200]  # restored after the release


def test_all_processes_on_conserve_material():
    dish = HeredityDish.build(carry_params(6), Heredity(halflife=2000.0, writeback=0.5, contact=0.1))
    before = dish.material()
    dish.advance(6000)
    assert dish.material() == before
    assert len(dish.births) > 8


def test_tracer_falls_only_as_piles_take_cells():
    dish = HeredityDish.build(carry_params(7), Heredity(tracer_at=2000))
    dish.advance(10_000)
    t, s = np.array(dish.tracer).T
    assert t[0] == 2000 and s[0] > 0
    residual, left = dish.residence_tracer()
    assert 0 < left < 1 and residual > 0
    # Tagged mass may wobble by rounding but has no source: it never rises much above its start.
    assert s.max() <= s[0] * 1.02
    assert np.isfinite(dish.residence_little())


def test_heritability_of_a_perfect_copy_is_one():
    births = np.zeros((4, len(tierra.BIRTH_FIELDS)), np.int32)
    births[:, 0] = [1, 2, 3, 4]
    births[:, 1] = [0, 0, 10, 20]
    births[:, 3] = [0, 0, 1, 2]
    births[:, 12] = [50, 150, 50, 150]
    births = np.vstack([births, [[5, 30, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 50, 0, 0],
                                 [6, 40, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 150, 0, 0]]])
    assert abs(heritability(births) - 1.0) < 1e-9


def test_background_sets_founding_cells_and_what_memory_relaxes_to():
    clone = (0, 128, 60, 90, 33)
    dish = HeredityDish.build(carry_params(8), Heredity(halflife=100.0, background=clone))
    live = dish.cells > 0
    np.testing.assert_array_equal(np.unique(dish.genome[live], axis=0), [clone])
    dish._memory()
    np.testing.assert_array_equal(np.unique(dish.genome[live], axis=0), [clone])  # already at background: unchanged


def test_patch_spreads_from_the_centre():
    dish = HeredityDish.build(carry_params(9), Heredity(patch_at=1000, patch_radius=8))
    dish.advance(6000)
    t, mass, msd = np.array(dish.patch).T
    assert t[0] == 1000 and mass[0] > 0
    assert msd[0] < 8 ** 2  # starts inside the patch
    assert msd[-1] > 2 * msd[0]  # and spreads
