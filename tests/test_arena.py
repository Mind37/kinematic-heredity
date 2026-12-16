"""Parity, conservation, and heredity checks for the Replication Arena C kernel."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alife_research.arena import (
    Arena,
    ArenaParams,
    MAX_BOTS,
    STICKINESS_MAX,
    advance_kernel,
    advance_kernel_c,
)


def _extract_jax_noise(key, steps: int, nact: int, n: int):
    """Replay the exact PRNG splits used inside arena.advance_kernel to feed the C kernel."""
    bot_noise = np.zeros((steps, nact), np.float32)
    cell_noise = np.zeros((steps, n, 2), np.float32)
    for s in range(steps):
        key, kb, kc = jax.random.split(key, 3)
        bn = np.asarray(jax.random.normal(kb, (MAX_BOTS,)), np.float32)
        cn = np.asarray(jax.random.normal(kc, (n, 2)), np.float32)
        bot_noise[s] = bn[:nact]
        cell_noise[s] = cn
    return bot_noise, cell_noise


@pytest.mark.parametrize("pack", [0, 6])
@pytest.mark.parametrize("mouth", [0.0, 50.0])
def test_c_kernel_exact_one_step_parity_with_jax(pack: int, mouth: float):
    """With identical Gaussian draws, 1 step of C and JAX matches to ~1e-6 float32 precision."""
    n = 4000
    steps = 1
    dt = 1.0 / 60.0
    stick = 0.3 * STICKINESS_MAX
    cap = 12
    rng = np.random.default_rng(42 + pack + int(mouth))

    # Cluster cells densely near bots so repulsion, stickiness, spill, bot pushing, and wall bounce all trigger
    r = np.sqrt(rng.random(n)) * 0.99
    a = rng.random(n) * 2 * np.pi
    pos0 = np.stack([r * np.cos(a), r * np.sin(a)], -1).astype(np.float32)
    pos0[:300] = (rng.normal(0, 0.02, (300, 2))).astype(np.float32)
    alive0 = np.ones(n, dtype=bool)
    alive0[-100:] = False
    pos0[-100:] = 5.0
    ts0 = np.zeros(n, np.int32)
    tt0 = np.full(n, -1, np.int32)

    nact = 10
    bots_dict = {k: np.zeros(MAX_BOTS, np.float32) for k in ("x", "y", "heading", "turn", "speed", "mouth")}
    bots_dict["slot"] = np.zeros(MAX_BOTS, np.int32)
    bots_dict["active"] = np.zeros(MAX_BOTS, bool)
    bx0 = np.array([0.0, 0.05, -0.05, 0.94, -0.94, 0.3, -0.3, 0.02, -0.02, 0.5], np.float32)
    by0 = np.array([0.0, 0.02, -0.02, 0.0, 0.1, 0.4, -0.4, 0.06, -0.06, -0.5], np.float32)
    bh0 = rng.uniform(0, 2 * np.pi, nact).astype(np.float32)
    bt0 = rng.uniform(-0.4, 0.4, nact).astype(np.float32)
    bs0 = rng.uniform(0.6, 1.4, nact).astype(np.float32)
    bm0 = np.full(nact, np.radians(mouth), np.float32)
    bsl0 = np.arange(1, nact + 1, dtype=np.int32)

    bots_dict["x"][:nact] = bx0
    bots_dict["y"][:nact] = by0
    bots_dict["heading"][:nact] = bh0
    bots_dict["turn"][:nact] = bt0
    bots_dict["speed"][:nact] = bs0
    bots_dict["mouth"][:nact] = bm0
    bots_dict["slot"][:nact] = bsl0
    bots_dict["active"][:nact] = True

    key = jax.random.PRNGKey(123)
    bot_noise, cell_noise = _extract_jax_noise(key, steps, nact, n)

    j_pos, j_ts, j_tt, j_bots, _, j_over = advance_kernel(
        jnp.asarray(pos0), jnp.asarray(alive0), jnp.asarray(ts0), jnp.asarray(tt0),
        {k: jnp.asarray(v) for k, v in bots_dict.items()},
        key, jnp.int32(10), jnp.float32(dt), jnp.float32(stick),
        steps=steps, cap=cap, pack=pack,
    )
    j_pos = np.asarray(j_pos)
    j_ts = np.asarray(j_ts)
    j_tt = np.asarray(j_tt)
    j_over_sum = int(np.asarray(j_over).sum())

    c_pos = pos0.copy()
    c_ts = ts0.copy()
    c_tt = tt0.copy()
    c_bx, c_by, c_bh = bx0.copy(), by0.copy(), bh0.copy()
    dummy_rng = np.array([1, 2, 3, 4], dtype=np.uint64)
    c_over = advance_kernel_c(
        c_pos, alive0, c_ts, c_tt,
        c_bx, c_by, c_bh, bt0, bs0, bm0, bsl0,
        10, dt, stick, steps, cap, pack, dummy_rng,
        bot_noise=bot_noise, cell_noise=cell_noise,
    )

    np.testing.assert_allclose(c_bx, np.asarray(j_bots["x"])[:nact], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(c_by, np.asarray(j_bots["y"])[:nact], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(c_bh, np.asarray(j_bots["heading"])[:nact], atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(c_pos[~alive0], pos0[~alive0])
    np.testing.assert_allclose(c_pos[alive0], j_pos[alive0], atol=5e-6)
    np.testing.assert_array_equal(c_ts, j_ts)
    np.testing.assert_array_equal(c_tt, j_tt)
    assert c_over == j_over_sum


def test_c_kernel_multistep_bots_and_bulk_parity():
    """Over 30 steps (one scan interval), bot trajectories and bulk cells agree tightly with JAX."""
    n = 4000
    steps = 30
    dt = 1.0 / 60.0
    stick = 0.3 * STICKINESS_MAX
    rng = np.random.default_rng(99)
    r = np.sqrt(rng.random(n)) * 0.97
    a = rng.random(n) * 2 * np.pi
    pos0 = np.stack([r * np.cos(a), r * np.sin(a)], -1).astype(np.float32)
    alive0 = np.ones(n, dtype=bool)
    ts0 = np.zeros(n, np.int32)
    tt0 = np.full(n, -1, np.int32)

    nact = 8
    bots_dict = {k: np.zeros(MAX_BOTS, np.float32) for k in ("x", "y", "heading", "turn", "speed", "mouth")}
    bots_dict["slot"] = np.zeros(MAX_BOTS, np.int32)
    bots_dict["active"] = np.zeros(MAX_BOTS, bool)
    bx0 = rng.uniform(-0.7, 0.7, nact).astype(np.float32)
    by0 = rng.uniform(-0.7, 0.7, nact).astype(np.float32)
    bh0 = rng.uniform(0, 2 * np.pi, nact).astype(np.float32)
    bt0 = rng.uniform(-0.4, 0.4, nact).astype(np.float32)
    bs0 = rng.uniform(0.6, 1.4, nact).astype(np.float32)
    bm0 = np.full(nact, np.radians(50.0), np.float32)
    bsl0 = np.arange(1, nact + 1, dtype=np.int32)
    bots_dict["x"][:nact], bots_dict["y"][:nact], bots_dict["heading"][:nact] = bx0, by0, bh0
    bots_dict["turn"][:nact], bots_dict["speed"][:nact], bots_dict["mouth"][:nact] = bt0, bs0, bm0
    bots_dict["slot"][:nact], bots_dict["active"][:nact] = bsl0, True

    key = jax.random.PRNGKey(77)
    bot_noise, cell_noise = _extract_jax_noise(key, steps, nact, n)

    j_pos, j_ts, j_tt, j_bots, _, _ = advance_kernel(
        jnp.asarray(pos0), jnp.asarray(alive0), jnp.asarray(ts0), jnp.asarray(tt0),
        {k: jnp.asarray(v) for k, v in bots_dict.items()},
        key, jnp.int32(0), jnp.float32(dt), jnp.float32(stick),
        steps=steps, cap=12, pack=6,
    )
    c_pos, c_ts, c_tt = pos0.copy(), ts0.copy(), tt0.copy()
    c_bx, c_by, c_bh = bx0.copy(), by0.copy(), bh0.copy()
    advance_kernel_c(
        c_pos, alive0, c_ts, c_tt,
        c_bx, c_by, c_bh, bt0, bs0, bm0, bsl0,
        0, dt, stick, steps, 12, 6, np.array([1, 2, 3, 4], dtype=np.uint64),
        bot_noise=bot_noise, cell_noise=cell_noise,
    )

    np.testing.assert_allclose(c_bx, np.asarray(j_bots["x"])[:nact], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(c_by, np.asarray(j_bots["y"])[:nact], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(c_bh, np.asarray(j_bots["heading"])[:nact], atol=1e-5, rtol=1e-5)
    diff = np.abs(c_pos - np.asarray(j_pos)).max(axis=1)
    assert np.median(diff) < 1e-6
    assert np.percentile(diff, 99.0) < 1e-5
    assert (c_ts == np.asarray(j_ts)).mean() > 0.998


def test_c_arena_determinism_and_conservation():
    """Same seed reproduces identical runs, and total cell mass is conserved through births and deaths."""
    p = ArenaParams(cells=10_000, bots=8, mouth=50.0, hatch_mass=200, life=20.0, pack=6, seed=7, backend="c")
    a1 = Arena(p)
    a2 = Arena(p)
    a1.advance(40.0)
    a2.advance(40.0)

    np.testing.assert_array_equal(a1.pos, a2.pos)
    np.testing.assert_array_equal(a1.alive, a2.alive)
    np.testing.assert_array_equal(a1.births_array(), a2.births_array())

    # Material conservation: loose cells + cells inside living bots == total cells
    in_bots = sum(len(b.body) for b in a1.bots)
    assert a1.loose() + in_bots == p.cells


def test_c_arena_heredity_rules():
    """shed_nothing with contact=0 keeps all piles at background; writeback=0 releases cell_state, not genome."""
    p_shed = ArenaParams(
        cells=10_000, bots=8, mouth=50.0, hatch_mass=180, life=15.0,
        pack=6, shed_nothing=True, contact=0.0, seed=11, backend="c",
    )
    a = Arena(p_shed)
    a.advance(30.0)
    # Every loose cell must remain exactly at background
    assert np.allclose(a.state[a.alive], a.bg)

    # writeback=0: construct a bot with distinct cell_state vs genome and kill it
    p_wb = ArenaParams(
        cells=2_000, bots=1, mouth=50.0, life=1.0, pack=6, writeback=0.0, seed=12, backend="c",
    )
    aw = Arena(p_wb)
    idx = np.arange(50, dtype=np.int64)
    aw.alive[idx] = False
    aw.bots[0].body = idx
    aw.bots[0].cell_state = np.array([10.0, 20.0, 30.0])
    aw.bots[0].genome = np.array([200.0, 210.0, 220.0])
    aw.advance(1.5)
    assert len(aw.bots) == 0
    assert np.all(aw.alive[idx])
    np.testing.assert_allclose(aw.state[idx], np.broadcast_to(np.array([10.0, 20.0, 30.0]), (50, 3)))


def test_c_arena_hatch_cap_and_death_scatter():
    """hatch_cap limits each newborn's body to hatch_mass while preserving exact mass conservation."""
    p = ArenaParams(
        cells=10_000, bots=8, mouth=50.0, hatch_mass=180, life=20.0,
        pack=6, death_scatter=2.5, hatch_cap=True, seed=7, backend="c",
    )
    a = Arena(p)
    a.advance(40.0)
    assert a.loose() + sum(len(b.body) for b in a.bots) == p.cells
    births = a.births_array()
    hatched = births[births[:, 1] > 0]
    if len(hatched):
        assert int(hatched[:, 4].max()) <= p.hatch_mass
