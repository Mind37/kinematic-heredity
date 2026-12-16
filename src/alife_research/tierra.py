"""Biobot Tierra: the Replication Arena as an integer lattice, with heritable bots, turnover and heredity channels.

Phase 1's arena moved 40k particles on the GPU. Evolving it for many generations needs something much cheaper, so
here loose cells are counts on a 128 x 128 lattice and bots move in fixed point. Everything is integer arithmetic
and the PCG hash, and every parallel write is a sum, minimum or maximum, so the browser twin
(frontend/lib/alife/tierra/arena.ts) reproduces a run exactly, hatch for hatch. /alife/parity checks that.

The lattice
  Site s = y * N + x. A site is in the dish when (2x + 1 - N)^2 + (2y + 1 - N)^2 <= (2 * 62)^2. Each site holds a
  count of loose cells and their mean genome (five integers 0-255, rounded), which is what carry-over heredity reads.
  A site also remembers the bot that last pushed cells into it (`toucher`) and the step it did (`touch_step`).

Bots
  Position in 1/256 of a site, heading in 1/256 of a heading unit (256 units to a turn). Angles use one integer
  table, COS[k] = floor(1024 cos(2 pi k / 256) + 1/2), with sin k = COS[(k + 192) & 255]. The genome decodes to:
    0 mouth   wedge half-angle m = (g * 50 + 127) // 255 heading units (0 to about 70 degrees)
    1 size    radius r = 3 + (g * 3 + 127) // 255 sites (3 to 6)
    2 speed   v = 40 + (g * 60 + 127) // 255, in 1/256 site per step (about 3 to 8 sites per second)
    3 turn    the heading changes by g - 128 (1/256 heading units) each step, so bots swim in arcs
    4 color   a marker with no effect, so lineages show in the dish

One step (20 steps to a simulated second)
  1. Bots turn by their bias plus jitter, (rnd % 7001) - 3500, now and then reverse (once every `tumble` steps
     on average: run and tumble, which is what makes a Pac-Man leave its load behind as a pile), and move
     v * COS >> 10. A move is undone, and the bot
     turned around, if its disk would leave the dish or it would move closer to another bot it overlaps.
  2. Sweeping. Each site of a bot's disk (radius r, around its centre site) belongs to the lowest-slot bot covering
     it, and its cells all move one lattice step: forward along the heading in the mouth wedge (the mouth's back
     pushes its load ahead) and at the centre; elsewhere toward the body's nearest edge, outward from the centre or
     across into the mouth when the mouth's side is closer. The step is dithered (each axis moves with probability
     equal to that component of the direction), so on average cells move along the true direction. So a Pac-Man
     pushes a mound ahead between its horns and leaves it behind when it turns away, while cells slide around a
     sphere's convex front.
  3. Loose cells drift. Each site sends some cells to one random neighbour (a base fraction, smaller when the
     neighbours are crowded: stickiness, which holds piles together), and an eighth of any excess over CAP to each
     of its four neighbours, so heaps spread out to packing density.
  Genomes ride along: every move recomputes each site's mean genome, rounded.

Every DETECT steps (half a simulated second), on the host
  1. Bots past their lifespan fall apart: their mass scatters evenly over a disk of radius RELEASE as loose cells
     carrying their genome (thin enough not to count as a pile). Total material (loose cells plus bot masses) is
     conserved.
  2. Piles: a site is dense when its 3 x 3 sum is clearly above the loose background. Ridges that bots plow are as
     dense as piles but thin, so a pile grows from core sites, dense sites whose whole (2 core + 1)^2 neighbourhood
     is dense (7 x 7 by default). Cores join 4-connected, and each core group claims the dense sites within `core`
     of it (groups in order of their first site, row-major; a site goes to the first group that reaches it). A
     pile becomes a candidate if it has at least `hatch_mass` cells, is compact, and no bot is near it; a candidate
     that holds for MATURE steps hatches. Its cells are consumed and become the new bot's mass. With `hatch_cap`
     (research runs only; off on the page, see tierra-followup-plan.md T1-T2) it takes exactly `hatch_mass` cells,
     the same share of each site's cells (largest remainders to the fullest sites), and leaves the rest loose. Every
     bot then holds `hatch_mass` cells, so a dead bot's release is always the thin scatter intended above; without
     the cap, a big pile makes a big bot whose release is itself a pile, and it re-hatches with all that mass.
  3. The offspring's genome depends on the channel:
       none     (control) a sphere with random behaviour and color, as in the lab
       mold     shape (mouth, size) and color from the pile's builder, the bot that pushed most of its cells
       imprint  behaviour (speed, turn) and color from the bot that touched the pile last; a sphere's shape
       carry    every trait from the mean genome of the pile's cells (blending inheritance)
     Research-only variants of imprint (T4 of tierra-followup-plan.md; not in the browser twin, so not on the page
     or in the parity check), which change only whose behaviour is copied:
       imprint-random   from a random one of the pile's touchers (the distinct last touchers of its sites, chosen
                        by the hatch hash), so being last to touch no longer matters
       imprint-builder  from the pile's builder, so copying follows construction
     Inherited traits get a mutation of about `mutation` units (a sum of four bytes, scaled and rounded). The
     genealogical parent is the bot whose traits were copied: the last toucher under imprint, the chosen toucher
     or the builder under its variants, otherwise the builder, including in the control, so the family tree always exists; only what passes down it changes.
  With `speed_cost` (research only, T6), a bot's drawn lifespan is shortened in proportion to its speed gene:
  life * (1000 - speed_cost * speed // 255) // 1000, so at speed_cost 500 the fastest bots live half as long.
  With `cost_period` P > 0 (research only, tierra-followup2-plan.md U4) the cost switches on and off: a bot born at
  step t pays speed_cost when (t // P) is odd and nothing when it is even, so the dish starts without the cost and
  it changes every P steps. A lifespan is drawn at birth, so a switch acts through newborns.
  A pile no bot has touched hatches a bot with random behavior (no source to copy), which brings fresh standing
  variation into any dish. With `orphans` off (research only, tierra-followup2-plan.md U2) such a pile keeps
  maturing but doesn't hatch until a bot touches it, so every newborn has a parent.
  With `skill_gain` or `skill_cost` (research only, tierra-followup2-plan.md U3) each bot carries an integer skill
  level with no top or floor, beside its genome (logged in `skills`, in birth order, not in the birth log). It
  passes with behavior under the imprint channels, stepping by +/-`skill_step` at each birth, and multiplies the
  drawn lifespan by the payoff 1 + a ln(1 + s) - c s (continued linearly below 0) relative to `skill_start`'s: a
  payoff with no ceiling when c is 0. Skill is tracked in every run; with a and c both 0 it does nothing (a
  neutral marker).
  Every birth and death is logged, and for every hatch the mean genome of the cells it took (`pile_means`: the
  offspring's material source, what carry-over copies; kept apart from the birth log, which the browser twin
  matches).

Diagnostics (optional; `Dish.diag`, used by the population run-down study, tierra-followup-plan.md T1)
  Read-only bookkeeping in the scan, with no random draws, so a diagnosed dish runs exactly like any other. Each
  scan classifies every pile: too small (under `hatch_mass`), not compact, a bot near, maturing, hatched, or held
  back because the dish is full (MAX_BOTS). A candidate seen at the previous scan that doesn't continue is lost:
  a bot came near it, it degraded (now too small or not compact), or no pile is left there. Every LOG_EVERY steps a
  snapshot records the counts since the last one and the material picture: bots alive, loose cells and bot mass,
  loose cells by distance from the centre (inner < 46, middle < 56, rim), cells in dense sites, and the piles'
  number, total mass, largest mass and how many reach `hatch_mass`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

N = 128
DISH_RADIUS = 62
MAX_BOTS = 128
STEPS_PER_SECOND = 20
DETECT = 10
MATURE = 60
MIN_COMPACTNESS = 0.65
REACH = 6  # the largest bot radius; sweeping looks at a (2 REACH + 1)^2 patch around each bot
RELEASE = 12  # a dead bot's cells scatter over a disk this many sites in radius
TRAITS = 5
MOUTH, SIZE, SPEED, TURN, COLOR = range(TRAITS)
SPHERE = (0, 128)  # mouth and size of a lab-default offspring
CHANNELS = ("none", "mold", "imprint", "carry", "imprint-random", "imprint-builder")
PAGE_CHANNELS = 4  # the first four are the page's, in the browser twin and the parity check
IMPRINTS = ("imprint", "imprint-random", "imprint-builder")
# Births log columns.
BIRTH_FIELDS = ("slot", "step", "parent", "builder", "toucher", "channel", "generation", "mass", "x", "y",
                "mouth", "size", "speed", "turn", "color")

COS = np.array([math.floor(1024 * math.cos(2 * math.pi * k / 256) + 0.5) for k in range(256)], np.int32)
_x = np.arange(N)
_inside = ((2 * _x[None, :] + 1 - N) ** 2 + (2 * _x[:, None] + 1 - N) ** 2) <= (2 * DISH_RADIUS) ** 2
DISH = _inside.reshape(-1)
DISH_SITES = np.flatnonzero(DISH)
INNER_SITES = np.flatnonzero((((2 * _x[None, :] + 1 - N) ** 2 + (2 * _x[:, None] + 1 - N) ** 2) <= (2 * 46) ** 2)
                             .reshape(-1))
OFFSETS = np.array([(dx, dy) for dy in range(-REACH, REACH + 1) for dx in range(-REACH, REACH + 1)], np.int32)
GOLDEN = np.uint32(0x9E3779B1)
# Distance of each site's centre from the dish's centre, for the diagnostics' rings.
RHO = (np.hypot(2 * _x[None, :] + 1 - N, 2 * _x[:, None] + 1 - N) / 2).reshape(-1)
LOG_EVERY = 200  # steps between diagnostic snapshots (ten simulated seconds)
PILE_STATUS = ("small", "sparse", "bot_near", "maturing", "hatched", "full")
LOST_REASONS = ("lost_bot_near", "lost_degraded", "lost_gone")
SNAPSHOT_FIELDS = ("step", "alive", "loose", "bot_mass", "loose_inner", "loose_middle", "loose_rim", "dense_cells",
                   "piles", "pile_mass", "largest_pile", "big_piles", *PILE_STATUS, *LOST_REASONS)


@dataclass(frozen=True)
class TierraParams:
    seed: int = 0
    channel: int = 0  # index into CHANNELS
    mutation: int = 16  # mutation size, in trait units (0-255)
    cells: int = 40_000
    bots: int = 8
    hatch_mass: int = 600
    life: int = 2400  # mean lifespan in steps (spread +-25%)
    stick: int = 8  # how much crowded neighbours hold cells back
    base: int = 400  # fraction of a site's cells that drift each step, in 1/65536
    cap: int = 10  # cells a site holds before the excess spills over
    core: int = 3  # a pile's core sites have a dense (2 core + 1)^2 neighbourhood, which ridges lack
    tumble: int = 200  # a bot reverses on average once every this many steps (0: never)
    hatch_cap: bool = False  # hatch exactly hatch_mass cells and leave the rest (research only; see the docstring)
    release: int = RELEASE  # radius a dead bot's cells scatter over (research runs vary it; the page uses RELEASE)
    start: tuple[int, ...] | None = None  # every starting bot's genome; random when None
    starts: tuple[tuple[int, ...], ...] | None = None  # one genome per starting bot (research: the T5 assay)
    speed_cost: int = 0  # per mille of lifespan lost at speed 255, in proportion to speed (research: T6)
    cost_period: int = 0  # >0: speed_cost applies only to bots born while (step // cost_period) is odd (research: U4)
    orphans: bool = True  # untouched piles hatch random bots; False: they wait until a bot touches them (research: U2)
    skill_gain: float = 0.0  # a: lifespan x (1 + a ln(1 + skill) - c skill), relative to skill_start (research: U3)
    skill_cost: float = 0.0  # c, per level of skill
    skill_start: int = 0  # every founder's skill, and a newborn's when nothing is inherited
    skill_step: int = 1  # skill moves by +step or -step at each inheriting birth

    def __post_init__(self):
        if not 0 <= self.channel < len(CHANNELS):
            raise ValueError(f"channel must be 0-{len(CHANNELS) - 1}")
        if self.starts is not None and len(self.starts) != self.bots:
            raise ValueError("starts needs one genome per starting bot")


# --- hashing ---------------------------------------------------------------------------------------------------

def pcg_np(v):
    """The PCG hash on numpy uint32 arrays (wrapping), as pcg() in frontend/lib/alife/random.ts."""
    v = np.asarray(v, np.uint32)
    with np.errstate(over="ignore"):
        s = v * np.uint32(747796405) + np.uint32(2891336453)
        w = ((s >> ((s >> np.uint32(28)) + np.uint32(4))) ^ s) * np.uint32(277803737)
    return (w >> np.uint32(22)) ^ w


def rnd_np(seed: int, stream: int, a, b):
    """A hash of (seed, stream, a, b): the one random source for host code, as rnd() in arena.ts."""
    with np.errstate(over="ignore"):
        h = pcg_np(np.uint32(seed & 0xFFFFFFFF) + np.uint32(stream) * GOLDEN)
    h = pcg_np(h ^ np.asarray(a, np.int64).astype(np.uint32))
    return pcg_np(h ^ np.asarray(b, np.int64).astype(np.uint32))


def rnd(seed: int, stream: int, a: int, b: int) -> int:
    return int(rnd_np(seed, stream, a, b))


def _pcg(v):
    s = v * jnp.uint32(747796405) + jnp.uint32(2891336453)
    w = ((s >> ((s >> 28) + 4)) ^ s) * jnp.uint32(277803737)
    return (w >> 22) ^ w


def _rnd(seed, stream: int, a, b):
    h = _pcg(jnp.asarray(seed, jnp.uint32) + jnp.uint32(stream) * jnp.uint32(GOLDEN))
    h = _pcg(h ^ jnp.asarray(a).astype(jnp.uint32))
    return _pcg(h ^ jnp.asarray(b).astype(jnp.uint32))


# Streams: what each hash draws.
INIT_CELLS, INIT_BOTS, TURN_JITTER, DRIFT, HATCH, MUTATE, PUSH, TUMBLE = 1, 2, 3, 4, 5, 6, 7, 8


# --- genome ----------------------------------------------------------------------------------------------------

def decode(genome) -> tuple[int, int, int, int]:
    """(mouth m, radius r, speed v, turn bias) from a genome."""
    g = [int(x) for x in genome]
    return ((g[MOUTH] * 50 + 127) // 255, 3 + (g[SIZE] * 3 + 127) // 255, 40 + (g[SPEED] * 60 + 127) // 255,
            g[TURN] - 128)


def mutate(value: int, seed: int, slot: int, trait: int, sigma: int) -> int:
    """Adds about N(0, sigma^2): the sum of a hash's four bytes, centred and scaled (sd of the sum is about 148)."""
    h = rnd(seed, MUTATE, slot, trait)
    u = (h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + (h >> 24)
    return min(255, max(0, value + ((u - 510) * sigma + 74) // 148))  # rounded, so mutation has no drift


def skill_payoff(p: TierraParams, s: int) -> float:
    """1 + a ln(1 + s) - c s for s >= 0; below 0 the log is continued by its tangent at 0, 1 + a s - c s, so skill
    has no floor and unbiased mutation stays unbiased."""
    return 1 + (p.skill_gain * math.log1p(s) if s >= 0 else p.skill_gain * s) - p.skill_cost * s


def skill_factor(p: TierraParams, skill: int) -> float:
    """Lifespan multiplier for a skill level: the payoff relative to skill_start's, at least 1/20."""
    f = lambda s: skill_payoff(p, s)
    return max(0.05, f(skill) / f(p.skill_start))


def speed_cost_at(p: TierraParams, step: int) -> int:
    """The speed cost a bot born at `step` pays: speed_cost, or with cost_period > 0, speed_cost in odd periods and
    0 in even ones."""
    if p.cost_period > 0 and (step // p.cost_period) % 2 == 0:
        return 0
    return p.speed_cost


def costed_life(p: TierraParams, life: int, genome, skill: int | None = None, step: int = 0) -> int:
    """A drawn lifespan after the cost of speed at birth step `step` (unchanged when speed_cost is 0) and the payoff
    of skill (unchanged when skill_gain and skill_cost are 0); at least one step."""
    cost = speed_cost_at(p, step)
    if cost:
        life = max(1, life * (1000 - cost * int(genome[SPEED]) // 255) // 1000)
    if (p.skill_gain or p.skill_cost) and skill is not None:
        life = max(1, int(life * skill_factor(p, skill)))
    return life


def offspring_skill(p: TierraParams, slot: int, source_skill: int | None) -> int:
    """Skill passes with the behavior it rides on (the imprint channels), stepping by +skill_step or -skill_step at
    random (no floor); otherwise a newborn starts at skill_start."""
    if source_skill is None or CHANNELS[p.channel] not in IMPRINTS:
        return p.skill_start
    return source_skill + (p.skill_step if rnd(p.seed, MUTATE, slot, 16) & 1 else -p.skill_step)


def offspring_genome(p: TierraParams, slot: int, builder_genome, toucher_genome, pile_mean,
                     random_genome=None) -> list[int]:
    """The new bot's genome. `builder_genome`, `toucher_genome` and `random_genome` (a random toucher's, for
    imprint-random) are None when no bot touched the pile."""
    random = [rnd(p.seed, HATCH, slot, 2 + t) & 255 for t in range(TRAITS)]
    genome = list(random)
    genome[MOUTH], genome[SIZE] = SPHERE
    inherited: list[int] = []
    channel = CHANNELS[p.channel]
    if channel == "mold" and builder_genome is not None:
        inherited = [MOUTH, SIZE, COLOR]
        source = builder_genome
    elif channel in IMPRINTS:
        source = {"imprint": toucher_genome, "imprint-random": random_genome,
                  "imprint-builder": builder_genome}[channel]
        inherited = [SPEED, TURN, COLOR] if source is not None else []
    elif channel == "carry":
        inherited = list(range(TRAITS))
        source = pile_mean
    for t in inherited:
        genome[t] = mutate(int(source[t]), p.seed, slot, t, p.mutation)
    return genome


# --- the step kernel (JAX) -------------------------------------------------------------------------------------

_COS = jnp.asarray(COS)
_DISH = jnp.asarray(DISH)


def _isqrt(x):
    r = jnp.floor(jnp.sqrt(x.astype(jnp.float32))).astype(jnp.int32)
    r = jnp.where(r * r > x, r - 1, r)
    return jnp.where((r + 1) * (r + 1) <= x, r + 1, r)


def _dither(u, bits):
    """A lattice step along one axis whose average is the unit-vector component u (x1024): sign(u) with probability
    |u| / 1024, using 10 random bits. Snapping to the nearest of 8 directions instead would make a sphere's bow wave
    an artificially stable load; dithered, cells off the axis slide around a convex front, as particles do."""
    return jnp.where(bits < jnp.abs(u), jnp.sign(u), 0)


def _move_bots(t, seed, tumble, b):
    alive = b["slot"] > 0
    jitter = (_rnd(seed, TURN_JITTER, t, b["slot"]) % 7001).astype(jnp.int32) - 3500
    reverse = (tumble > 0) & ((_rnd(seed, TUMBLE, t, b["slot"]) % jnp.maximum(tumble, 1).astype(jnp.uint32)) == 0)
    heading = jnp.mod(b["H"] + b["turn"] + jitter + jnp.where(reverse, 32768, 0), 65536)
    h = heading >> 8
    cos, sin = _COS[h], _COS[(h + 192) & 255]
    x2, y2 = b["X"] + ((b["v"] * cos) >> 10), b["Y"] + ((b["v"] * sin) >> 10)
    cx, cy, nx, ny = b["X"] >> 8, b["Y"] >> 8, x2 >> 8, y2 >> 8
    limit = 2 * (DISH_RADIUS - b["r"])
    wall = (2 * nx + 1 - N) ** 2 + (2 * ny + 1 - N) ** 2 > limit * limit
    d_new = (nx[:, None] - cx[None, :]) ** 2 + (ny[:, None] - cy[None, :]) ** 2
    d_old = (cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2
    reach = (b["r"][:, None] + b["r"][None, :]) ** 2
    others = alive[None, :] & ~jnp.eye(MAX_BOTS, dtype=bool)
    hit = jnp.any(others & (d_new < reach) & (d_new < d_old), axis=1)
    block = wall | hit
    return {**b,
            "X": jnp.where(alive & ~block, x2, b["X"]),
            "Y": jnp.where(alive & ~block, y2, b["Y"]),
            "H": jnp.where(alive, jnp.where(block, jnp.mod(heading + 32768, 65536), heading), b["H"]),
            "age": b["age"] + alive.astype(jnp.int32)}


def _remix(count, weighted):
    """Mean genome per site, rounded, from genome-weighted sums; 0 where a site is empty."""
    safe = jnp.maximum(count, 1)[:, None]
    return jnp.where(count[:, None] > 0, (weighted + safe // 2) // safe, 0)


def _sweep(t, seed, b, cells, genome, toucher, touch_step):
    sites = N * N
    alive = b["slot"] > 0
    h = b["H"] >> 8
    cos, sin = _COS[h][:, None], _COS[(h + 192) & 255][:, None]
    cx, cy = (b["X"] >> 8)[:, None], (b["Y"] >> 8)[:, None]
    dx, dy = jnp.asarray(OFFSETS[:, 0])[None, :], jnp.asarray(OFFSETS[:, 1])[None, :]
    px, py = cx + dx, cy + dy
    in_grid = (px >= 0) & (px < N) & (py >= 0) & (py < N)
    s = jnp.clip(py, 0, N - 1) * N + jnp.clip(px, 0, N - 1)
    r, m = b["r"][:, None], b["m"][:, None]
    d2 = dx * dx + dy * dy
    valid = alive[:, None] & in_grid & (d2 <= r * r) & _DISH[s]
    along, across = dx * cos + dy * sin, dy * cos - dx * sin
    wedge = (m > 0) & (along > 0) & (jnp.abs(across) * _COS[m] < along * _COS[(m + 192) & 255])
    body = valid
    slot = jnp.broadcast_to(b["slot"][:, None], body.shape)
    claim = jnp.full(sites + 1, jnp.iinfo(jnp.int32).max, jnp.int32).at[jnp.where(body, s, sites)].min(slot)
    owner = body & (claim[s] == slot)

    # Push direction (a unit vector x1024): outward by default; across into the mouth when the mouth's side is nearer
    # than the rim; along the heading at the centre.
    side = jnp.where(across >= 0, 1, -1)
    rho = _isqrt(d2 * 1048576)
    ux, uy = (dx * 1048576) // jnp.maximum(rho, 1), (dy * 1048576) // jnp.maximum(rho, 1)
    k = (h[:, None] + side * m) & 255
    wc, ws = _COS[k], _COS[(k + 192) & 255]
    proj = dx * wc + dy * ws
    d_side = jnp.abs(dx * ws - dy * wc)
    toward_mouth = (m > 0) & (proj > 0) & (d_side < r * 1024 - rho)
    kk = (h[:, None] + side * (m - 64)) & 255
    ux, uy = jnp.where(toward_mouth, _COS[kk], ux), jnp.where(toward_mouth, _COS[(kk + 192) & 255], uy)
    ahead = wedge | ((dx == 0) & (dy == 0))
    ux, uy = jnp.where(ahead, cos, ux), jnp.where(ahead, sin, uy)
    bits = _rnd(seed, PUSH, t, s)
    sx, sy = _dither(ux, (bits & 1023).astype(jnp.int32)), _dither(uy, ((bits >> 10) & 1023).astype(jnp.int32))
    qx, qy = px + sx, py + sy
    q = jnp.clip(qy, 0, N - 1) * N + jnp.clip(qx, 0, N - 1)
    ok = (qx >= 0) & (qx < N) & (qy >= 0) & (qy < N) & _DISH[q]
    dest = jnp.arange(sites + 1).at[jnp.where(owner, s, sites)].set(jnp.where(ok, q, s))[:sites]

    moved = (dest != jnp.arange(sites)) & (cells > 0)
    new_cells = jnp.zeros(sites, jnp.int32).at[dest].add(cells)
    new_genome = _remix(new_cells, jnp.zeros((sites, TRAITS), jnp.int32).at[dest].add(genome * cells[:, None]))
    pusher = jnp.full(sites, -1, jnp.int32).at[dest].max(jnp.where(moved, claim[:sites], -1))
    touched = pusher >= 0
    return new_cells, new_genome, jnp.where(touched, pusher, toucher), jnp.where(touched, t, touch_step)


_DX = jnp.array([1, -1, 0, 0], jnp.int32)
_DY = jnp.array([0, 0, 1, -1], jnp.int32)


def _drift(t, seed, p, cells, genome):
    sites = N * N
    grid = cells.reshape(N, N)
    pad = jnp.pad(grid, 1)
    n4 = (pad[1:-1, 2:] + pad[1:-1, :-2] + pad[2:, 1:-1] + pad[:-2, 1:-1]).reshape(-1)
    base = (p["base"] * 16) // (16 + p["stick"] * n4)
    h = _rnd(seed, DRIFT, t, jnp.arange(sites))
    amount = (cells * base + (h & 0xFFFF).astype(jnp.int32)) >> 16
    spill = jnp.maximum(cells - p["cap"], 0) >> 2  # to each neighbour
    amount = jnp.minimum(amount, cells - 4 * spill)
    xs, ys = jnp.arange(sites) % N, jnp.arange(sites) // N
    d = ((h >> 16) & 3).astype(jnp.int32)
    stay = cells
    arrivals = []
    for k in range(4):
        x, y = xs + _DX[k], ys + _DY[k]
        q = jnp.clip(y, 0, N - 1) * N + jnp.clip(x, 0, N - 1)
        ok = (x >= 0) & (x < N) & (y >= 0) & (y < N) & _DISH[q]
        out = jnp.where(ok, spill + jnp.where(d == k, amount, 0), 0)
        stay = stay - out
        arrivals.append((q, out))
    new_cells, weighted = stay, genome * stay[:, None]
    for q, out in arrivals:
        new_cells = new_cells.at[q].add(out)
        weighted = weighted.at[q].add(genome * out[:, None])
    return new_cells, _remix(new_cells, weighted)


@partial(jax.jit, static_argnames=("steps",))
def advance_kernel(state, t0, seed, p, steps: int):
    """Runs `steps` lattice steps from step t0. `state` holds the lattice and the bot table; `p` the drift
    parameters (base, stick, cap)."""
    def body(i, st):
        t = t0 + i
        bots = _move_bots(t, seed, p["tumble"], st["bots"])
        cells, genome, toucher, touch_step = _sweep(t, seed, bots, st["cells"], st["genome"], st["toucher"],
                                                    st["touch_step"])
        cells, genome = _drift(t, seed, p, cells, genome)
        return {"bots": bots, "cells": cells, "genome": genome, "toucher": toucher, "touch_step": touch_step}
    return jax.lax.fori_loop(0, steps, body, state)


# --- the dish (host) -------------------------------------------------------------------------------------------

def _near(dx: float, dy: float, reach: float, inclusive: bool = False) -> bool:
    """Float comparisons written out the same way as in arena.ts, so both round identically."""
    d2, r2 = dx * dx + dy * dy, reach * reach
    return d2 <= r2 if inclusive else d2 < r2


@dataclass
class Bot:
    slot: int
    X: int
    Y: int
    H: int
    genome: list[int]
    life: int
    age: int
    mass: int
    generation: int
    skill: int = 0


@dataclass
class Candidate:
    x: float
    y: float
    age: int


@dataclass
class Diagnostics:
    """Counts since the last snapshot, and the snapshots (rows of SNAPSHOT_FIELDS)."""
    counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(PILE_STATUS + LOST_REASONS, 0))
    rows: list[list[int]] = field(default_factory=list)

    def array(self) -> np.ndarray:
        return np.array(self.rows, np.int64).reshape(-1, len(SNAPSHOT_FIELDS))


@dataclass
class Dish:
    """One dish: the lattice, the living bots, and the logs. `advance()` runs it forward."""
    params: TierraParams
    t: int = 0
    cells: np.ndarray = field(default=None)
    genome: np.ndarray = field(default=None)
    toucher: np.ndarray = field(default=None)
    touch_step: np.ndarray = field(default=None)
    bots: list[Bot] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    births: list[list[int]] = field(default_factory=list)
    deaths: list[tuple[int, int]] = field(default_factory=list)
    next_slot: int = 1
    # Every bot ever, by slot: genome and generation (offspring read them after the parent has died).
    history: dict[int, tuple[list[int], int]] = field(default_factory=dict)
    diag: Diagnostics | None = None  # read-only bookkeeping, when set (see the module docstring)
    pile_means: list[list[int]] = field(default_factory=list)  # per hatch: slot, then the taken cells' mean genome
    skills: list[int] = field(default_factory=list)  # per birth, in birth order: skill (U3; kept off the birth log)
    skill_of: dict[int, int] = field(default_factory=dict)

    @classmethod
    def create(cls, p: TierraParams) -> "Dish":
        dish = cls(p)
        picks = DISH_SITES[rnd_np(p.seed, INIT_CELLS, np.arange(p.cells), 0) % len(DISH_SITES)]
        dish.cells = np.bincount(picks, minlength=N * N).astype(np.int32)
        dish.genome = np.zeros((N * N, TRAITS), np.int32)
        dish.genome[dish.cells > 0] = [*SPHERE, 128, 128, 0]
        dish.toucher = np.zeros(N * N, np.int32)
        dish.touch_step = np.full(N * N, -1, np.int32)
        for k in range(p.bots):
            site = int(INNER_SITES[rnd(p.seed, INIT_BOTS, k, 0) % len(INNER_SITES)])
            genome = (list(p.starts[k]) if p.starts else list(p.start) if p.start
                      else [rnd(p.seed, INIT_BOTS, k, 2 + t) & 255 for t in range(TRAITS)])
            life = costed_life(p, p.life * 3 // 4 + rnd(p.seed, INIT_BOTS, k, 7) % (p.life // 2 + 1), genome,
                               p.skill_start)
            bot = Bot(dish.next_slot, (site % N) * 256 + 128, (site // N) * 256 + 128,
                      (rnd(p.seed, INIT_BOTS, k, 1) % 256) * 256, genome, life,
                      rnd(p.seed, INIT_BOTS, k, 8) % life, p.hatch_mass, 0, p.skill_start)
            dish.add_bot(bot, parent=0, builder=0, toucher=0)
        return dish

    def add_bot(self, bot: Bot, parent: int, builder: int, toucher: int) -> None:
        self.bots.append(bot)
        self.history[bot.slot] = (bot.genome, bot.generation)
        self.skills.append(bot.skill)
        self.skill_of[bot.slot] = bot.skill
        self.next_slot = max(self.next_slot, bot.slot + 1)
        self.births.append([bot.slot, self.t, parent, builder, toucher, self.params.channel, bot.generation,
                            bot.mass, bot.X >> 8, bot.Y >> 8, *bot.genome])

    # Lattice state for the kernel and back.
    def _state(self):
        table = {k: np.zeros(MAX_BOTS, np.int32) for k in ("slot", "X", "Y", "H", "r", "m", "v", "turn", "age")}
        for i, bot in enumerate(self.bots):
            m, r, v, turn = decode(bot.genome)
            for k, val in (("slot", bot.slot), ("X", bot.X), ("Y", bot.Y), ("H", bot.H), ("r", r), ("m", m),
                           ("v", v), ("turn", turn), ("age", bot.age)):
                table[k][i] = val
        return {"bots": table, "cells": self.cells, "genome": self.genome, "toucher": self.toucher,
                "touch_step": self.touch_step}

    def _load(self, state) -> None:
        b = {k: np.asarray(v) for k, v in state["bots"].items()}
        for i, bot in enumerate(self.bots):
            bot.X, bot.Y, bot.H, bot.age = int(b["X"][i]), int(b["Y"][i]), int(b["H"][i]), int(b["age"][i])
        self.cells = np.array(state["cells"])
        self.genome = np.array(state["genome"])
        self.toucher = np.array(state["toucher"])
        self.touch_step = np.array(state["touch_step"])

    def advance(self, steps: int) -> None:
        """Runs whole scan intervals: `steps` is rounded up to a multiple of DETECT."""
        p = self.params
        drift = {"base": jnp.int32(p.base), "stick": jnp.int32(p.stick), "cap": jnp.int32(p.cap),
                 "tumble": jnp.int32(p.tumble)}
        for _ in range(-(-steps // DETECT)):
            self._load(advance_kernel(self._state(), jnp.int32(self.t), jnp.uint32(p.seed), drift, DETECT))
            self.t += DETECT
            self.scan()

    # --- the scan ---

    def _disk_sites(self, bot: Bot, r: int) -> list[int]:
        cx, cy = bot.X >> 8, bot.Y >> 8
        out = []
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                x, y = cx + dx, cy + dy
                if dx * dx + dy * dy <= r * r and 0 <= x < N and 0 <= y < N and DISH[y * N + x]:
                    out.append(y * N + x)
        return out

    def _release(self, bot: Bot) -> None:
        sites = self._disk_sites(bot, self.params.release)
        share, extra = divmod(bot.mass, len(sites))
        for i, s in enumerate(sites):
            add = share + (1 if i < extra else 0)
            c = int(self.cells[s])
            total = c + add
            if total:
                self.genome[s] = [(int(self.genome[s][t]) * c + bot.genome[t] * add + total // 2) // total
                                  for t in range(TRAITS)]
            self.cells[s] = total

    def dense(self) -> np.ndarray:
        """Sites whose 3 x 3 sum is clearly above the loose background."""
        cells = self.cells.astype(np.int64)
        grid = np.pad(cells.reshape(N, N), 1)
        box = sum(grid[1 + dy:1 + dy + N, 1 + dx:1 + dx + N] for dy in (-1, 0, 1) for dx in (-1, 0, 1)).reshape(-1)
        live = int(cells.sum())
        d = len(DISH_SITES)
        return DISH & (box * 10 * d >= 9 * min(80 * d, max(40 * d, 18 * live)))

    def piles(self) -> list[dict]:
        """Connected dense regions, in order of their first site (row-major), with integer moments."""
        cells = self.cells.astype(np.int64)
        dense = self.dense()
        core_r = self.params.core
        wide = 2 * core_r + 1
        dpad = np.pad(dense.reshape(N, N).astype(np.int32), core_r)
        around = sum(dpad[dy:dy + N, dx:dx + N] for dy in range(wide) for dx in range(wide)).reshape(-1)
        core = dense & (around == wide * wide)
        seen = np.zeros(N * N, bool)
        claimed = np.zeros(N * N, bool)
        piles = []
        for start in np.flatnonzero(core):
            if seen[start]:
                continue
            seen[start] = True
            queue = [int(start)]
            for s in queue:
                x, y = s % N, s // N
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if 0 <= nx < N and 0 <= ny < N:
                        q = ny * N + nx
                        if core[q] and not seen[q]:
                            seen[q] = True
                            queue.append(q)
            members = []
            for s in queue:
                x, y = s % N, s // N
                for ny in range(max(0, y - core_r), min(N, y + core_r + 1)):
                    for nx in range(max(0, x - core_r), min(N, x + core_r + 1)):
                        q = ny * N + nx
                        if dense[q] and not claimed[q]:
                            claimed[q] = True
                            members.append(q)
            idx = np.array(sorted(members))
            c = cells[idx]
            xs, ys = idx % N, idx // N
            piles.append({"sites": idx, "mass": int(c.sum()), "sx": int((c * xs).sum()), "sy": int((c * ys).sum()),
                          "sxx": int((c * (xs * xs + ys * ys)).sum()), "area": len(idx)})
        return piles

    def _pile_sources(self, pile) -> tuple[int, int]:
        """(builder, last toucher) slots of a pile, 0 when nobody touched it."""
        idx = pile["sites"]
        votes: dict[int, int] = {}
        last = (-1, 0)
        for s in idx:
            who = int(self.toucher[s])
            if who:
                votes[who] = votes.get(who, 0) + int(self.cells[s])
                last = max(last, (int(self.touch_step[s]), who))
        builder = min(votes, key=lambda k: (-votes[k], k)) if votes else 0
        return builder, last[1]

    def _random_toucher(self, idx: np.ndarray, slot: int) -> int:
        """One of the distinct last touchers of a pile's sites, picked by the hatch hash (0 when none)."""
        whos = sorted({int(w) for w in self.toucher[idx] if w})
        return whos[rnd(self.params.seed, HATCH, slot, 7) % len(whos)] if whos else 0

    def scan(self) -> None:
        p = self.params
        survivors = []
        for bot in self.bots:
            if bot.age >= bot.life:
                self._release(bot)
                self.deaths.append((bot.slot, self.t))
            else:
                survivors.append(bot)
        self.bots = survivors

        found = []
        piles = self.piles()
        failed = []  # (x, y, status) of piles that aren't candidates, for the diagnostics
        for pile in piles:
            mass = pile["mass"]
            if mass == 0:  # dense by its neighbours but holding no cells itself (rare; it crashed U3's first run)
                continue
            x, y = pile["sx"] / mass, pile["sy"] / mass
            if mass < p.hatch_mass:
                failed.append((x + 0.5, y + 0.5, "small"))
                continue
            spread = pile["sxx"] / mass - (x * x + y * y) + 1 / 6
            if pile["area"] / (2 * math.pi) < MIN_COMPACTNESS * spread:
                failed.append((x + 0.5, y + 0.5, "sparse"))
                continue
            radius = math.sqrt(pile["area"] / math.pi)
            px, py = x + 0.5, y + 0.5
            if any(_near(b.X / 256 - px, b.Y / 256 - py, decode(b.genome)[1] + radius + 1) for b in self.bots):
                failed.append((px, py, "bot_near"))
                continue
            previous = next((c for c in self.candidates if _near(c.x - px, c.y - py, 2.0, inclusive=True)), None)
            found.append((pile, Candidate(px, py, previous.age + DETECT if previous else 0)))

        previous_candidates = self.candidates
        self.candidates = []
        hatched = []
        for pile, cand in found:
            if cand.age < MATURE or len(self.bots) >= MAX_BOTS:
                self.candidates.append(cand)
                if self.diag:
                    self.diag.counts["maturing" if cand.age < MATURE else "full"] += 1
                continue
            if not p.orphans and self._pile_sources(pile)[0] == 0:
                self.candidates.append(cand)  # an untouched pile keeps maturing but waits for a builder
                if self.diag:
                    self.diag.counts["orphan"] = self.diag.counts.get("orphan", 0) + 1
                continue
            hatched.append(pile)
            self.hatch(pile)
        if self.diag:
            self._diagnose(piles, failed, found, previous_candidates, len(hatched))

    def _diagnose(self, piles, failed, found, previous_candidates, hatched: int) -> None:
        """Updates the diagnostics after a scan (reads state only). `piles` and `failed` are from before hatching."""
        counts = self.diag.counts
        counts["hatched"] += hatched
        for _, _, status in failed:
            counts[status] += 1
        # A previous candidate is lost when no candidate continues it (within the same 2 sites the scan uses).
        for c in previous_candidates:
            if any(_near(c.x - n.x, c.y - n.y, 2.0, inclusive=True) for _, n in found):
                continue
            there = next((status for x, y, status in failed if _near(c.x - x, c.y - y, 2.0, inclusive=True)), None)
            counts["lost_bot_near" if there == "bot_near" else "lost_degraded" if there else "lost_gone"] += 1
        if self.t % LOG_EVERY:
            return
        cells = self.cells.astype(np.int64)
        masses = [pl["mass"] for pl in piles]
        row = {"step": self.t, "alive": len(self.bots), "loose": int(cells.sum()),
               "bot_mass": sum(b.mass for b in self.bots),
               "loose_inner": int(cells[RHO < 46].sum()), "loose_middle": int(cells[(RHO >= 46) & (RHO < 56)].sum()),
               "loose_rim": int(cells[RHO >= 56].sum()), "dense_cells": int(cells[self.dense()].sum()),
               "piles": len(piles), "pile_mass": int(sum(masses)), "largest_pile": int(max(masses, default=0)),
               "big_piles": int(sum(m >= self.params.hatch_mass for m in masses)), **counts}
        self.diag.rows.append([row[k] for k in SNAPSHOT_FIELDS])
        self.diag.counts = dict.fromkeys(PILE_STATUS + LOST_REASONS, 0)

    def _take(self, idx: np.ndarray, amount: int) -> np.ndarray:
        """Per site of `idx`, how many cells to take so the total is `amount`: the same share of each site, with
        the remainder one cell each to the fullest sites (ties to the lower site index)."""
        cells = self.cells[idx].astype(np.int64)
        take = cells * amount // int(cells.sum())
        short = amount - int(take.sum())
        order = np.lexsort((idx, -cells))  # fullest first, then by site
        take[order[:short]] += 1
        return take

    def hatch(self, pile) -> None:
        p = self.params
        idx = pile["sites"]
        builder, toucher = self._pile_sources(pile)
        weights = self._take(idx, p.hatch_mass) if p.hatch_cap else self.cells[idx].astype(np.int64)
        mass = int(weights.sum())
        sums = (self.genome[idx].astype(np.int64) * weights[:, None]).sum(axis=0)
        mean = [(int(v) + mass // 2) // mass for v in sums]
        slot = self.next_slot
        channel = CHANNELS[p.channel]
        chosen = self._random_toucher(idx, slot) if channel == "imprint-random" else 0
        genome = offspring_genome(p, slot, self.history[builder][0] if builder else None,
                                  self.history[toucher][0] if toucher else None, mean,
                                  self.history[chosen][0] if chosen else None)
        source = {"imprint": toucher, "imprint-random": chosen}.get(channel, builder)
        parent = source if source else builder
        generation = self.history[parent][1] + 1 if parent else 0
        whole = pile["mass"]
        cx, cy = (2 * pile["sx"] + whole) // (2 * whole), (2 * pile["sy"] + whole) // (2 * whole)
        skill = offspring_skill(p, slot, self.skill_of.get(source) if source else None)
        life = costed_life(p, p.life * 3 // 4 + rnd(p.seed, HATCH, slot, 1) % (p.life // 2 + 1), genome, skill,
                           self.t)
        self.cells[idx] -= weights.astype(self.cells.dtype)
        self.genome[idx[self.cells[idx] == 0]] = 0
        bot = Bot(slot, cx * 256 + 128, cy * 256 + 128, (rnd(p.seed, HATCH, slot, 0) % 256) * 256, genome, life, 0,
                  mass, generation, skill)
        self.add_bot(bot, parent=parent, builder=builder, toucher=toucher)
        self.pile_means.append([slot, *mean])

    # --- summaries ---

    def material(self) -> int:
        return int(self.cells.sum()) + sum(b.mass for b in self.bots)

    def births_array(self) -> np.ndarray:
        return np.array(self.births, np.int32).reshape(-1, len(BIRTH_FIELDS))

    def bots_array(self) -> np.ndarray:
        """Living bots: slot, X, Y, H, age, life, mass, generation, genome."""
        return np.array([[b.slot, b.X, b.Y, b.H, b.age, b.life, b.mass, b.generation, *b.genome] for b in self.bots],
                        np.int32).reshape(-1, 8 + TRAITS)


    def checksums(self) -> dict[str, int]:
        """Order-independent hashes of the lattice arrays, as checksum() in arena.ts: sum over i of
        pcg(value_i + pcg(i)), mod 2^32. The parity check compares these instead of shipping whole lattices."""
        def digest(values) -> int:
            v = np.asarray(values).reshape(-1).astype(np.int64).astype(np.uint32)
            with np.errstate(over="ignore"):
                h = pcg_np(v + pcg_np(np.arange(len(v), dtype=np.uint32)))
            return int(h.astype(np.uint64).sum() % 2**32)
        return {"cells": digest(self.cells), "genome": digest(self.genome), "toucher": digest(self.toucher),
                "touch_step": digest(self.touch_step)}


def params_dict(p: TierraParams) -> dict:
    return asdict(p)
