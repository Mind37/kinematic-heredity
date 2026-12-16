"""The Replication Arena's rules in JAX, with heredity (alife/ideas10-2-plan.md).

A port of the browser engine (frontend/lib/alife/replication: engine.ts, bots.ts, piles.ts, shaders.ts) for batch
research. It is NOT a parity twin: the browser uses Math.random and float32 GPU arithmetic, so no run can be matched
step for step. What is kept, rule for rule:

  cells    particles in the unit dish: Brownian motion (D = 5e-6), soft repulsion inside one cell radius
           (r = 0.005, strength 0.03), a sticky pull from r to 2r (0.006 x stickiness), pushed out of any bot body
           they overlap (signed distance to a disk with a Pac-Man wedge), reflected at the dish edge
  bots     radius 0.045, speed 0.12 per second, steady turning plus rotational diffusion 0.4, pushed apart in pairs,
           turned back at the wall
  piles    every 0.5 s: cells binned on a 128 grid, 3 x 3 smoothing, the threshold min(8, max(4, 1.8 x mean)),
           4-connected regions; a region of mass >= hatch_mass, compactness >= 0.65 and no bot within
           radius + 0.01 is a candidate; a candidate that stays one for 3 s hatches, taking every cell within its
           radius + 0.008. Its parent is the slot that most recently touched most of its mass (the Arena's vote)
  limits   at most 8 hatches per scan, as the engine's MAX_KILLS

Deliberate differences from the browser (each needed for the heredity study or for batch speed):
  - Bots have genomes: speed, turn and a neutral color, 0-255 as in Tierra. Speed scales the bot's speed by
    (40 + 60 g / 255) / 70 (Tierra's mapping, 0.57x to 1.43x); turn sets the steady turning rate to
    0.4 (g - 128) / 128 rad/s; color does nothing. The browser draws turning at random and has one speed.
  - Bots can die (`life` seconds; None = immortal, as in the browser). A dying bot releases the cells it was built
    from uniformly over its own disk, so material turns over. The browser's bots never die and cells are used up.
  - Every cell carries a state (speed, turn, color as floats). A hatching bot's cell state is the mean state of
    the cells it took; its genome is that plus a mutation draw N(0, mutation^2), rounded and clipped.
  - Memory, write-back, contact and shed-nothing as in tierra_heredity.py, applied at each scan (0.5 s).
  - Bots push each other apart simultaneously (Jacobi) rather than pair by pair in order (Gauss-Seidel).
  - dt is fixed (default 1/60 s, a browser frame at speed 1).
  - Optional crowding limit (`pack`, cells per 0.01 x 0.01 bin): at the start of each step, cells in over-packed
    bins move half a bin down the gradient of the blurred excess; then the step runs as usual. The browser runs
    the same rule as a separate pass before its step shader (shaders.ts SPILL_SHADER). The browser's rule lets cells overlap without limit,
    so a Pac-Man's mouth heap grows to thousands of cells (ideas10-2-plan.md, Convergence check).
Founders are created without cells (as in the browser), so they release nothing when they die.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
import ctypes
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

CELL_RADIUS = 0.005
DIFFUSION = 5e-6
REPULSION = 0.03
STICKINESS_MAX = 0.006
BOT_RADIUS = 0.045
BOT_SPEED = 0.12
ROT_DIFF = 0.4
DETECT = 0.5
MATURE = 3.0
MIN_COMPACTNESS = 0.65
MAX_KILLS = 8
PILE_GRID = 128
MAX_BOTS = 256
BIN = 2 * CELL_RADIUS  # neighbour bins: one interaction range
NBIN = int(np.ceil(2 / BIN)) + 2  # dish [-1, 1] plus a margin bin each side
TRAITS = 3  # speed, turn, color
SPEED, TURN, COLOR = 0, 1, 2
BACKGROUND = (128.0, 128.0, 128.0)


@dataclass(frozen=True)
class ArenaParams:
    cells: int = 40_000
    bots: int = 8
    mouth: float = 50.0  # degrees, every bot (shape is not inherited here)
    stickiness: float = 0.3
    hatch_mass: int = 600
    dt: float = 1 / 60
    life: float | None = None  # seconds; None = immortal (the browser)
    mutation: float = 16.0
    seed: int = 0
    capacity: int = 12  # cells per neighbour bin considered (overflow is counted)
    pack: int = 0  # most cells per 0.01 bin before crowding pressure spills them; 0 = the browser's rule (no limit)
    # heredity
    halflife: float | None = None
    writeback: float = 1.0
    contact: float = 0.0
    shed_nothing: bool = False
    background: tuple[float, ...] = BACKGROUND
    starts: tuple[tuple[int, ...], ...] | None = None  # founders' genomes; None = random
    death_scatter: float = 1.0  # multiplier on BOT_RADIUS when releasing a dying bot's cells
    hatch_cap: bool = False  # if True, take at most hatch_mass nearest cells per hatch (excess stays loose)
    turn_scale: float = 1.0  # multiplier on bot turning rate (higher = tighter local circles)
    backend: str = "c"  # "c" (fast compiled kernel) or "jax" (reference kernel)


# --- geometry -------------------------------------------------------------------------------------------------

def _sd_pie(px, py, cx, cy, r):
    qx = jnp.abs(px)
    l = jnp.hypot(qx, py) - r
    t = jnp.clip(qx * cx + py * cy, 0.0, r)
    m = jnp.hypot(qx - cx * t, py - cy * t)
    return jnp.maximum(l, m * jnp.sign(cy * qx - cx * py))


def sd_bot(px, py, r, m):
    """bots.ts sdBot: a disk of radius r with a wedge of half-angle m cut out around +x."""
    disk = jnp.hypot(px, py) - r
    wedge = _sd_pie(py, px, jnp.sin(m), jnp.cos(m), 2.0 * r)
    return jnp.where(m <= 0.0, disk, jnp.maximum(disk, -wedge))


# --- the step kernel ------------------------------------------------------------------------------------------

def _bin_of(pos, alive):
    b = jnp.clip(jnp.floor((pos + 1.0) / BIN).astype(jnp.int32) + 1, 0, NBIN - 1)
    flat = b[:, 1] * NBIN + b[:, 0]
    return jnp.where(alive, flat, NBIN * NBIN)  # dead cells in a sentinel bin


def _neighbour_pass(pos, alive, cap, pair):
    """Sums pair(d, dist, ok) -> (n, cap, 2) contributions over neighbours in the 3 x 3 bins around each live cell.
    Returns the sum and the overflow count (cells beyond `cap` in a neighbouring bin)."""
    n = pos.shape[0]
    flat = _bin_of(pos, alive)
    order = jnp.argsort(flat)
    starts = jnp.searchsorted(flat[order], jnp.arange(NBIN * NBIN + 1), side="left")
    bx, by = flat % NBIN, flat // NBIN
    total = jnp.zeros_like(pos)
    over = jnp.zeros(n, jnp.int32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nb = jnp.clip(by + dy, 0, NBIN - 1) * NBIN + jnp.clip(bx + dx, 0, NBIN - 1)
            nb = jnp.where(alive, nb, NBIN * NBIN)
            s, e = starts[nb], starts[jnp.minimum(nb + 1, NBIN * NBIN)]
            over = over + jnp.maximum(e - s - cap, 0)
            idx = s[:, None] + jnp.arange(cap)[None, :]
            ok = idx < e[:, None]
            j = order[jnp.clip(idx, 0, n - 1)]
            d = pos[:, None, :] - pos[j]
            dist = jnp.sqrt((d ** 2).sum(-1))
            ok = ok & (j != jnp.arange(n)[:, None]) & (dist > 0)
            total = total + pair(d, dist, ok).sum(1)
    return total, over


def _cell_forces(pos, alive, stick, cap):
    r = CELL_RADIUS

    def pair(d, dist, ok):
        ok = ok & (dist < 2 * r)
        u = d / jnp.where(ok, dist, 1.0)[..., None]
        f = jnp.where(dist < r, (1 - dist / r) * REPULSION, -(1 - jnp.abs(dist - 1.5 * r) / (0.5 * r)) * stick)
        return jnp.where(ok, f, 0.0)[..., None] * u

    return _neighbour_pass(pos, alive, cap, pair)


def _spill(pos, alive, pack):
    """Crowding pressure: cells in a neighbour bin (0.01 wide) beyond `pack` (about the most that fit without
    overlapping) are an excess. The excess is blurred (three passes of a 5-tap box in each direction, so a
    uniformly over-packed patch becomes a dome), and every cell in an over-packed bin moves half a bin per step down
    the dome's gradient: an over-packed heap spills outward at 0.3 per second, faster than a bot (0.12) can push it
    in."""
    flat = _bin_of(pos, alive)
    counts = jnp.bincount(flat, length=NBIN * NBIN + 1)[:-1].reshape(NBIN, NBIN).astype(jnp.float32)
    e = jnp.maximum(counts - pack, 0.0)
    blur = e
    for _ in range(3):
        blur = sum(jnp.roll(blur, k, 0) for k in (-2, -1, 0, 1, 2)) / 5
        blur = sum(jnp.roll(blur, k, 1) for k in (-2, -1, 0, 1, 2)) / 5
    gx = (jnp.roll(blur, -1, 1) - jnp.roll(blur, 1, 1)) / 2
    gy = (jnp.roll(blur, -1, 0) - jnp.roll(blur, 1, 0)) / 2
    f = jnp.minimum(flat, NBIN * NBIN - 1)
    g = jnp.stack([gx.ravel()[f], gy.ravel()[f]], -1)
    norm = jnp.sqrt((g ** 2).sum(-1, keepdims=True))
    crowded = (e.ravel()[f] > 0)[:, None] & alive[:, None] & (norm > 1e-9)
    return pos + jnp.where(crowded, -g / jnp.maximum(norm, 1e-9) * 0.5 * BIN, 0.0)


@partial(jax.jit, static_argnames=("steps", "cap", "pack"))
def advance_kernel(pos, alive, touch_slot, touch_step, bots, key, step0, dt, stick, steps: int, cap: int,
                   pack: int = 0):
    """`steps` steps of cells and bots. bots: dict of arrays (MAX_BOTS,) x, y, heading, turn, speed, mouth, slot,
    active. Returns the new state, the per-step overflow count (cells beyond `cap` in a neighbour bin)."""
    r = CELL_RADIUS

    def move_bots(b, k):
        act = b["active"]
        heading = b["heading"] + b["turn"] * dt + jax.random.normal(k, b["heading"].shape) * jnp.sqrt(2 * ROT_DIFF * dt)
        x = b["x"] + jnp.cos(heading) * BOT_SPEED * b["speed"] * dt
        y = b["y"] + jnp.sin(heading) * BOT_SPEED * b["speed"] * dt
        dx = x[None, :] - x[:, None]
        dy = y[None, :] - y[:, None]
        d = jnp.hypot(dx, dy)
        pair = act[:, None] & act[None, :] & (d > 0) & (d < 2 * BOT_RADIUS)
        push = jnp.where(pair, (2 * BOT_RADIUS - d) / 2 / jnp.where(d > 0, d, 1.0), 0.0)
        x = x - (dx * push).sum(1)
        y = y - (dy * push).sum(1)
        rr = jnp.hypot(x, y)
        lim = 1 - BOT_RADIUS
        out = rr > lim
        nx, ny = x / jnp.where(rr > 0, rr, 1.0), y / jnp.where(rr > 0, rr, 1.0)
        x = jnp.where(out, nx * lim, x)
        y = jnp.where(out, ny * lim, y)
        along = jnp.cos(heading) * nx + jnp.sin(heading) * ny
        flip = out & (along > 0)
        hx = jnp.cos(heading) - 2 * along * nx
        hy = jnp.sin(heading) - 2 * along * ny
        heading = jnp.where(flip, jnp.arctan2(hy, hx), heading)
        return {**b, "x": jnp.where(act, x, b["x"]), "y": jnp.where(act, y, b["y"]),
                "heading": jnp.where(act, heading, b["heading"])}

    def one(carry, s):
        pos, touch_slot, touch_step, b, key = carry
        key, kb, kc = jax.random.split(key, 3)
        b = move_bots(b, kb)
        if pack > 0:  # crowding pressure first, as the browser's separate pass, then the usual step
            pos = _spill(pos, alive, pack)
        drift, over = _cell_forces(pos, alive, stick, cap)
        nxt = pos + drift * dt + jax.random.normal(kc, pos.shape) * jnp.sqrt(2 * DIFFUSION * dt)
        nact = b["active"].sum()

        def push_one(k, st):
            nxt, ts = st
            ch, sh = jnp.cos(b["heading"][k]), jnp.sin(b["heading"][k])
            rx, ry = nxt[:, 0] - b["x"][k], nxt[:, 1] - b["y"][k]
            lx, ly = ch * rx + sh * ry, -sh * rx + ch * ry
            m = b["mouth"][k]
            dist = sd_bot(lx, ly, BOT_RADIUS, m)
            e = 0.001
            gx = sd_bot(lx + e, ly, BOT_RADIUS, m) - sd_bot(lx - e, ly, BOT_RADIUS, m)
            gy = sd_bot(lx, ly + e, BOT_RADIUS, m) - sd_bot(lx, ly - e, BOT_RADIUS, m)
            small = gx * gx + gy * gy < 1e-12
            gx, gy = jnp.where(small, lx, gx), jnp.where(small, ly, gy)
            nrm = jnp.hypot(gx, gy)
            nrm = jnp.where(nrm > 0, nrm, 1.0)
            nlx, nly = gx / nrm, gy / nrm
            hit = (dist < r) & alive
            amt = jnp.where(hit, r - dist, 0.0)
            nxt = nxt + jnp.stack([(ch * nlx - sh * nly) * amt, (sh * nlx + ch * nly) * amt], -1)
            ts = jnp.where(hit, b["slot"][k], ts)
            return nxt, ts

        # active bots are kept at the front of the arrays
        nxt, ts = jax.lax.fori_loop(0, nact, push_one, (nxt, jnp.zeros_like(touch_slot)))
        rr = jnp.hypot(nxt[:, 0], nxt[:, 1])
        scale = jnp.where(rr > 1.0, jnp.maximum(2.0 - rr, 0.0) / jnp.where(rr > 0, rr, 1.0), 1.0)
        nxt = nxt * scale[:, None]
        pos = jnp.where(alive[:, None], nxt, pos)
        touched = (ts > 0) & alive
        touch_slot = jnp.where(touched, ts, touch_slot)
        touch_step = jnp.where(touched, step0 + s, touch_step)
        return (pos, touch_slot, touch_step, b, key), over.sum()

    (pos, touch_slot, touch_step, bots, key), over = jax.lax.scan(
        one, (pos, touch_slot, touch_step, bots, key), jnp.arange(steps))
    return pos, touch_slot, touch_step, bots, key, over


# --- fast C step kernel (arena_c.c) ---------------------------------------------------------------------------

_C_LIB: ctypes.CDLL | None = None


def _load_c_lib() -> ctypes.CDLL:
    global _C_LIB
    if _C_LIB is not None:
        return _C_LIB
    here = Path(__file__).resolve().parent
    src = here / "arena_c.c"
    lib_path = here / "libarena.so"
    if not lib_path.exists() or lib_path.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            ["clang", "-O3", "-fno-math-errno", "-shared", "-fPIC", "-o", str(lib_path), str(src), "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(str(lib_path))
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    lib.arena_advance.argtypes = [
        ctypes.c_int, f32p, u8p, i32p, i32p,
        ctypes.c_int, f32p, f32p, f32p, f32p, f32p, f32p, i32p,
        ctypes.c_int32, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        u64p, f32p, f32p,
    ]
    lib.arena_advance.restype = ctypes.c_int64
    _C_LIB = lib
    return lib


def advance_kernel_c(
    pos: np.ndarray,
    alive: np.ndarray,
    touch_slot: np.ndarray,
    touch_step: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    bheading: np.ndarray,
    bturn: np.ndarray,
    bspeed: np.ndarray,
    bmouth: np.ndarray,
    bslot: np.ndarray,
    step0: int,
    dt: float,
    stick: float,
    steps: int,
    cap: int,
    pack: int,
    rng_state: np.ndarray,
    bot_noise: np.ndarray | None = None,
    cell_noise: np.ndarray | None = None,
) -> int:
    """In-place C equivalent of advance_kernel. Optional bot_noise/cell_noise allow exact parity tests."""
    lib = _load_c_lib()
    n = pos.shape[0]
    nact = bx.shape[0]
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    bn_ptr = bot_noise.ctypes.data_as(f32p) if bot_noise is not None else ctypes.cast(0, f32p)
    cn_ptr = cell_noise.ctypes.data_as(f32p) if cell_noise is not None else ctypes.cast(0, f32p)
    return int(lib.arena_advance(
        n,
        pos.ctypes.data_as(f32p),
        alive.ctypes.data_as(u8p),
        touch_slot.ctypes.data_as(i32p),
        touch_step.ctypes.data_as(i32p),
        nact,
        bx.ctypes.data_as(f32p),
        by.ctypes.data_as(f32p),
        bheading.ctypes.data_as(f32p),
        bturn.ctypes.data_as(f32p),
        bspeed.ctypes.data_as(f32p),
        bmouth.ctypes.data_as(f32p),
        bslot.ctypes.data_as(i32p),
        int(step0),
        float(dt),
        float(stick),
        int(steps),
        int(cap),
        int(pack),
        rng_state.ctypes.data_as(u64p),
        bn_ptr,
        cn_ptr,
    ))


# --- piles (piles.ts) -----------------------------------------------------------------------------------------

def find_piles(pos: np.ndarray, alive: np.ndarray, touch_key: np.ndarray) -> list[dict]:
    """piles.ts findPiles on the live cells. touch_key: (quarter-second stamp << 10 | slot) per cell, 0 untouched."""
    n = PILE_GRID
    cell = 2 / n
    p = pos[alive]
    g = np.clip(np.floor((p + 1.0) * 0.5 * n).astype(int), 0, n - 1)
    flat = g[:, 1] * n + g[:, 0]
    density = np.bincount(flat, minlength=n * n).astype(np.float64)
    toucher = np.zeros(n * n, np.int64)
    np.maximum.at(toucher, flat, touch_key[alive])
    d2 = density.reshape(n, n)
    smooth = np.zeros_like(d2)
    smooth[1:-1, 1:-1] = sum(d2[1 + dy:n - 1 + dy, 1 + dx:n - 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9
    mean = alive.sum() / (np.pi / (cell * cell))
    threshold = min(8.0, max(4.0, 1.8 * mean))
    labels, count = ndimage.label(smooth >= threshold)  # 4-connected, as the flood fill
    piles = []
    if not count:
        return piles
    lab = labels.ravel()
    centres = -1 + (np.arange(n) + 0.5) * cell
    px = np.tile(centres, n)
    py = np.repeat(centres, n)
    sel = lab > 0
    L = lab[sel]
    m = density[sel]
    mass = np.bincount(L, m, count + 1)
    sx = np.bincount(L, m * px[sel], count + 1)
    sy = np.bincount(L, m * py[sel], count + 1)
    sxx = np.bincount(L, m * (px[sel] ** 2 + py[sel] ** 2), count + 1)
    ncell = np.bincount(L, minlength=count + 1)
    slots = toucher[sel] & 0x3FF
    for k in range(1, count + 1):
        if mass[k] == 0:
            continue
        x, y = sx[k] / mass[k], sy[k] / mass[k]
        spread = sxx[k] / mass[k] - (x * x + y * y) + cell * cell / 6
        area = ncell[k] * cell * cell
        mine = (L == k) & (slots > 0)
        parent = 0
        if mine.any():
            w = np.bincount(slots[mine], m[mine])
            parent = int(np.argmax(w))  # ties go to the lower slot (the browser keeps the first seen)
        piles.append({"x": x, "y": y, "mass": float(mass[k]), "radius": float(np.sqrt(area / np.pi)),
                      "compactness": float(min(1.0, area / (2 * np.pi) / max(spread, 1e-9))), "parent": parent})
    return piles


# --- the dish -------------------------------------------------------------------------------------------------

BIRTH_FIELDS = ("slot", "time", "parent", "generation", "mass", "g_speed", "g_turn", "g_color",
                "c_speed", "c_turn", "c_color")


@dataclass
class Bot:
    slot: int
    genome: np.ndarray  # behaviour, 0-255
    cell_state: np.ndarray
    born: float
    generation: int
    body: np.ndarray  # cell indices it was built from
    x: float
    y: float
    heading: float


class Arena:
    def __init__(self, p: ArenaParams):
        self.p = p
        self.rng = np.random.default_rng(p.seed)
        self.key = jax.random.PRNGKey(p.seed) if p.backend == "jax" else None
        self.c_rng = np.random.default_rng(p.seed + 0x9E3779B9).integers(
            0, np.uint64(2**63 - 1), size=4, dtype=np.uint64
        ) | np.uint64(1)
        n = p.cells
        r = np.sqrt(self.rng.random(n)) * 0.97
        a = self.rng.random(n) * 2 * np.pi
        self.pos = np.stack([r * np.cos(a), r * np.sin(a)], -1).astype(np.float32)
        self.alive = np.ones(n, bool)
        self.touch_slot = np.zeros(n, np.int32)
        self.touch_step = np.full(n, -1, np.int32)
        self.state = np.tile(np.array(p.background, np.float64), (n, 1))
        self.bg = np.array(p.background, np.float64)
        self.step = 0
        self.t = 0.0
        self.bots: list[Bot] = []
        self.next_slot = 1
        self.births: list[list[float]] = []
        self.candidates: list[dict] = []
        self.last_scan_step = 0
        self.overflow = 0
        self.loose_sum = 0.0
        self.scans = 0
        for k in range(p.bots):
            g = np.array(p.starts[k % len(p.starts)] if p.starts else self.rng.integers(0, 256, TRAITS), float)
            rr, aa = np.sqrt(self.rng.random()) * 0.75, self.rng.random() * 2 * np.pi
            self._add_bot(g, g.copy(), rr * np.cos(aa), rr * np.sin(aa), 0, np.zeros(0, np.int64), parent=0, mass=0)

    # bots

    def _add_bot(self, genome, cell_state, x, y, generation, body, parent, mass):
        b = Bot(self.next_slot, genome, cell_state, self.t, generation, body, x, y, self.rng.random() * 2 * np.pi)
        self.next_slot += 1
        self.bots.append(b)
        self.births.append([b.slot, self.t, parent, generation, mass, *genome, *cell_state])

    def _bot_arrays(self):
        B = MAX_BOTS
        out = {k: np.zeros(B, np.float32) for k in ("x", "y", "heading", "turn", "speed", "mouth")}
        out["slot"] = np.zeros(B, np.int32)
        out["active"] = np.zeros(B, bool)
        for i, b in enumerate(self.bots):
            out["x"][i], out["y"][i], out["heading"][i] = b.x, b.y, b.heading
            out["turn"][i] = 0.4 * self.p.turn_scale * (b.genome[TURN] - 128) / 128
            out["speed"][i] = (40 + 60 * b.genome[SPEED] / 255) / 70
            out["mouth"][i] = np.radians(self.p.mouth)
            out["slot"][i] = b.slot
            out["active"][i] = True
        return {k: jnp.asarray(v) for k, v in out.items()}

    # the loop

    def advance(self, seconds: float) -> None:
        per_scan = int(round(DETECT / self.p.dt))
        stick = self.p.stickiness * STICKINESS_MAX
        for _ in range(int(np.ceil(seconds / DETECT))):
            if len(self.bots) > MAX_BOTS:
                raise RuntimeError("too many bots")
            if self.p.backend == "c":
                nact = len(self.bots)
                bx = np.array([bot.x for bot in self.bots], np.float32)
                by = np.array([bot.y for bot in self.bots], np.float32)
                bh = np.array([bot.heading for bot in self.bots], np.float32)
                bt = np.array([0.4 * self.p.turn_scale * (bot.genome[TURN] - 128) / 128 for bot in self.bots], np.float32)
                bs = np.array([(40 + 60 * bot.genome[SPEED] / 255) / 70 for bot in self.bots], np.float32)
                bm = np.full(nact, np.radians(self.p.mouth), np.float32)
                bsl = np.array([bot.slot for bot in self.bots], np.int32)
                self.overflow += advance_kernel_c(
                    self.pos, self.alive, self.touch_slot, self.touch_step,
                    bx, by, bh, bt, bs, bm, bsl,
                    self.step, self.p.dt, stick, per_scan, self.p.capacity, self.p.pack, self.c_rng,
                )
                for i, bot in enumerate(self.bots):
                    bot.x, bot.y, bot.heading = float(bx[i]), float(by[i]), float(bh[i])
            else:
                b = self._bot_arrays()
                pos, ts, tt, b, self.key, over = advance_kernel(
                    jnp.asarray(self.pos), jnp.asarray(self.alive), jnp.asarray(self.touch_slot),
                    jnp.asarray(self.touch_step), b, self.key, jnp.int32(self.step), jnp.float32(self.p.dt),
                    jnp.float32(stick), steps=per_scan, cap=self.p.capacity, pack=self.p.pack)
                self.pos, self.touch_slot, self.touch_step = np.array(pos), np.array(ts), np.array(tt)
                self.overflow += int(np.asarray(over).sum())
                bx, by, bh = np.asarray(b["x"]), np.asarray(b["y"]), np.asarray(b["heading"])
                for i, bot in enumerate(self.bots):
                    bot.x, bot.y, bot.heading = float(bx[i]), float(by[i]), float(bh[i])
            since = self.last_scan_step
            self.step += per_scan
            self.t = self.step * self.p.dt
            self._processes(since)
            self._deaths()
            self._scan()
            self.last_scan_step = self.step
            self.loose_sum += self.alive.sum()
            self.scans += 1

    def _processes(self, since: int) -> None:
        p = self.p
        if p.halflife is not None:
            keep = 0.5 ** (DETECT / p.halflife)
            a = self.alive
            self.state[a] = self.bg + (self.state[a] - self.bg) * keep
        if p.contact:
            genome = {b.slot: b.genome for b in self.bots}
            hit = self.alive & (self.touch_step >= since) & np.isin(self.touch_slot, list(genome))
            idx = np.flatnonzero(hit)
            if len(idx):
                target = np.array([genome[int(s)] for s in self.touch_slot[idx]])
                self.state[idx] += (target - self.state[idx]) * p.contact

    def _deaths(self) -> None:
        if self.p.life is None:
            return
        keep = []
        for b in self.bots:
            if self.t - b.born < self.p.life:
                keep.append(b)
                continue
            idx = b.body
            if len(idx):
                r = np.sqrt(self.rng.random(len(idx))) * (BOT_RADIUS * self.p.death_scatter)
                a = self.rng.random(len(idx)) * 2 * np.pi
                p = np.stack([b.x + r * np.cos(a), b.y + r * np.sin(a)], -1)
                rr = np.hypot(p[:, 0], p[:, 1])
                p = np.where((rr > 0.98)[:, None], p / rr[:, None] * 0.98, p)
                self.pos[idx] = p
                self.alive[idx] = True
                self.touch_slot[idx] = 0
                self.touch_step[idx] = -1
                if self.p.shed_nothing:
                    self.state[idx] = self.bg
                else:
                    self.state[idx] = b.cell_state + (b.genome - b.cell_state) * self.p.writeback
        self.bots = keep

    def _scan(self) -> None:
        p = self.p
        stamp = np.where(self.touch_step >= 0, np.floor(self.touch_step * p.dt * 4).astype(np.int64), 0)
        key = np.where(self.touch_slot > 0, (stamp << 10) | (self.touch_slot.astype(np.int64) & 0x3FF), 0)
        piles = find_piles(self.pos, self.alive, key)
        nxt = []
        for pile in piles:
            if pile["mass"] < p.hatch_mass or pile["compactness"] < MIN_COMPACTNESS:
                continue
            if any(np.hypot(b.x - pile["x"], b.y - pile["y"]) < BOT_RADIUS + pile["radius"] + 0.01 for b in self.bots):
                continue
            prev = next((c for c in self.candidates if np.hypot(c["x"] - pile["x"], c["y"] - pile["y"]) < 0.04), None)
            nxt.append({**pile, "age": prev["age"] + DETECT if prev else 0.0,
                        "parent": pile["parent"] or (prev["parent"] if prev else 0)})
        self.candidates = []
        kills = 0
        for c in nxt:
            if c["age"] < MATURE or len(self.bots) >= MAX_BOTS or kills >= MAX_KILLS:
                self.candidates.append(c)
                continue
            kills += 1
            d = np.hypot(self.pos[:, 0] - c["x"], self.pos[:, 1] - c["y"])
            idx = np.flatnonzero(self.alive & (d < c["radius"] + 0.008))
            if not len(idx):
                continue
            if p.hatch_cap and len(idx) > p.hatch_mass:
                idx = idx[np.argsort(d[idx])[:p.hatch_mass]]
            cs = self.state[idx].mean(0)
            g = np.clip(np.rint(cs + self.rng.normal(0, p.mutation, TRAITS)), 0, 255)
            parent = next((b for b in self.bots if b.slot == c["parent"]), None)
            gen = parent.generation + 1 if parent else (self._generation_of(c["parent"]) + 1 if c["parent"] else 0)
            self.alive[idx] = False
            self.pos[idx] = 5.0  # parked outside the dish
            self._add_bot(g, cs, c["x"], c["y"], gen, idx, c["parent"], len(idx))

    def _generation_of(self, slot: int) -> int:
        for row in self.births:
            if row[0] == slot:
                return int(row[3])
        return 0

    # summaries

    def births_array(self) -> np.ndarray:
        return np.array(self.births, np.float64).reshape(-1, len(BIRTH_FIELDS))

    def loose(self) -> int:
        return int(self.alive.sum())


def heritability(births: np.ndarray, trait: str = "speed") -> float:
    """Slope of offspring genome on parent genome (the pile's toucher vote), over hatched births with a parent."""
    col = BIRTH_FIELDS.index(f"g_{trait}")
    value = {int(r[0]): r[col] for r in births}
    kids = births[(births[:, 1] > 0) & (births[:, 2] > 0)]
    kids = kids[[int(s) in value for s in kids[:, 2]]]
    if len(kids) < 3:
        return float("nan")
    x = np.array([value[int(s)] for s in kids[:, 2]])
    y = kids[:, col]
    return float(np.cov(x, y)[0, 1] / x.var(ddof=1)) if x.var() > 0 else float("nan")
