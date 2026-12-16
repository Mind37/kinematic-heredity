"""Heritability that emerges (alife/ideas10-1-plan.md): Biobot Tierra's carry dish with no copy rule fixed in advance.

Research only. A subclass of tierra.Dish, so tierra.py, the browser twin and /alife/parity are untouched; the dish
always runs the carry channel underneath, and three graded processes decide how much of a parent reaches its cells:

  cell state   each site's mean genome (tierra.Dish.genome), read as the state of the loose cells there. Founding
               loose cells carry BACKGROUND, as in every Tierra dish, or `background` when set (a clone dish sets
               it to the clone, so loose cells don't pull offspring toward speed 128)
  development  a pile hatches as in Tierra; the bot's cell state is the mean state of the cells it took (pile_means)
               and its behaviour (its genome) is that plus Tierra's mutation draw, the only new variation
  memory       loose cells' state relaxes toward BACKGROUND with half-life `halflife` steps, applied every DETECT steps
               (None: no forgetting)
  write-back   a dying bot's cells carry its cell state moved a fraction `writeback` toward its behaviour (1: its
               behaviour, as carry; 0: developmental noise stays in the body)
  contact      every DETECT steps, cells at sites a living bot pushed into since the last scan move a fraction
               `contact` toward that bot's behaviour (0: off)
  shed_nothing a dying bot's cells carry BACKGROUND, so contact is the only route from parent to cells

All five traits follow the same processes, as carry's do. Memory and contact use stochastic rounding from numpy's
seeded generator (not the PCG hash), so these dishes have no browser twin. With writeback 1, halflife None, contact 0
and shed_nothing off, a HeredityDish matches the carry dish birth for birth (tested).

Residence time of a loose cell, two ways:
  Little's law  mean loose cells / rate cells are hatched (`residence_little`), from per-scan totals
  tracer pulse  with `tracer_at` set (and memory, contact and shed_nothing off), every loose cell's color is set to 255
               at that step and released cells carry color 0, so the tagged loose mass S(t) = sum(cells * color) / 255
               falls only as piles take tagged cells. Mean residual time = integral of S / S(0). For exponential
               residence it equals Little's W; much larger means a heavy tail (cells that wait a very long time).
               Color has no effect on behaviour, so the tracer doesn't change the dish's dynamics.
  patch spread  with `patch_at` set (same restrictions), loose cells' color is set to 255 within `patch_radius` of
               the dish's centre and 0 elsewhere at that step; released cells carry color 0. Every scan records the
               tagged mass and its mean squared distance from the patch's starting centroid (`patch`), so the
               spreading of a released patch of cells (by drift and by bots pushing) can be timed (ideas10-1-plan
               M2c).
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from alife_research import tierra
from alife_research.tierra import COLOR, DETECT, TRAITS, Dish, TierraParams

BACKGROUND = np.array([0, 128, 128, 128, 0], np.float64)  # what every founding loose cell carries (Dish.create)


@dataclass(frozen=True)
class Heredity:
    halflife: float | None = None  # steps; None = no forgetting
    writeback: float = 1.0
    contact: float = 0.0
    shed_nothing: bool = False
    tracer_at: int | None = None  # step at which loose cells are tagged (residence check only)
    patch_at: int | None = None  # step at which a central patch of loose cells is tagged (spreading check only)
    patch_radius: int = 12
    rng_seed: int = 0
    background: tuple[int, ...] | None = None  # founding loose cells' state; None = BACKGROUND (clone dishes: the clone)

    def __post_init__(self):
        if not 0 <= self.writeback <= 1 or not 0 <= self.contact <= 1:
            raise ValueError("writeback and contact are fractions in [0, 1]")
        tagging = self.tracer_at is not None or self.patch_at is not None
        if tagging and (self.halflife is not None or self.contact or self.shed_nothing):
            raise ValueError("the tracer needs memory, contact and shed_nothing off (they would rewrite color)")


def stochastic_round(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    lo = np.floor(x)
    return (lo + (rng.random(x.shape) < x - lo)).astype(np.int32)


class HeredityDish(Dish):
    """A carry dish with memory, write-back and contact. Build with HeredityDish.build(params, heredity)."""

    @classmethod
    def build(cls, p: TierraParams, h: Heredity) -> "HeredityDish":
        if tierra.CHANNELS[p.channel] != "carry":
            p = TierraParams(**{**tierra.params_dict(p), "channel": tierra.CHANNELS.index("carry")})
        dish = cls.create(p)
        dish.h = h
        dish.bg = np.array(h.background if h.background is not None else BACKGROUND, np.float64)
        if h.background is not None:
            dish.genome[dish.cells > 0] = np.array(h.background, np.int32)
        dish.rng = np.random.default_rng(10_007 * p.seed + h.rng_seed)
        dish.cell_state = {b.slot: list(b.genome) for b in dish.bots}  # founders' cells carry their genome
        dish.loose_sum = 0  # sum over scans of loose cells (for Little's law)
        dish.scans = 0
        dish.tracer: list[tuple[int, float]] = []
        dish.patch: list[tuple[int, float, float]] = []  # (step, tagged mass, mean squared distance from start)
        return dish

    # --- the processes ---

    def _memory(self) -> None:
        keep = 0.5 ** (DETECT / self.h.halflife)
        live = self.cells > 0
        g = self.genome[live].astype(np.float64)
        self.genome[live] = stochastic_round(self.bg + (g - self.bg) * keep, self.rng)

    def _contact(self, since: int) -> None:
        behaviour = {b.slot: b.genome for b in self.bots}
        sites = np.flatnonzero((self.touch_step >= since) & (self.cells > 0) & np.isin(self.toucher, list(behaviour)))
        if not len(sites):
            return
        target = np.array([behaviour[int(w)] for w in self.toucher[sites]], np.float64)
        g = self.genome[sites].astype(np.float64)
        self.genome[sites] = stochastic_round(g + (target - g) * self.h.contact, self.rng)

    def _release(self, bot) -> None:
        if self.h.shed_nothing:
            state = [int(v) for v in self.bg]
        else:
            cs = np.array(self.cell_state.pop(bot.slot), np.float64)
            state = [int(v) for v in np.rint(cs + (np.array(bot.genome, np.float64) - cs) * self.h.writeback)]
        if self.h.tracer_at is not None or self.h.patch_at is not None:
            state[COLOR] = 0
        kept, bot.genome = bot.genome, state
        try:
            super()._release(bot)
        finally:
            bot.genome = kept

    def hatch(self, pile) -> None:
        super().hatch(pile)
        slot, *mean = self.pile_means[-1]
        self.cell_state[slot] = mean

    # --- the step loop (tierra.Dish.advance with the processes between the kernel and the scan) ---

    def advance(self, steps: int) -> None:
        p = self.params
        drift = {"base": jnp.int32(p.base), "stick": jnp.int32(p.stick), "cap": jnp.int32(p.cap),
                 "tumble": jnp.int32(p.tumble)}
        for _ in range(-(-steps // DETECT)):
            since = self.t
            self._load(tierra.advance_kernel(self._state(), jnp.int32(self.t), jnp.uint32(p.seed), drift, DETECT))
            self.t += DETECT
            if self.h.halflife is not None:
                self._memory()
            if self.h.contact:
                self._contact(since)
            if self.h.tracer_at is not None:
                if self.t == self.h.tracer_at:
                    self.genome[self.cells > 0, COLOR] = 255
                if self.t >= self.h.tracer_at:
                    self.tracer.append((self.t, float((self.cells * self.genome[:, COLOR]).sum()) / 255))
            if self.h.patch_at is not None:
                self._patch()
            self.loose_sum += int(self.cells.sum())
            self.scans += 1
            self.scan()

    def _patch(self) -> None:
        xs, ys = np.arange(tierra.N * tierra.N) % tierra.N, np.arange(tierra.N * tierra.N) // tierra.N
        if self.t == self.h.patch_at:
            c = (tierra.N - 1) / 2
            inside = (xs - c) ** 2 + (ys - c) ** 2 <= self.h.patch_radius ** 2
            self.genome[:, COLOR] = np.where(inside & (self.cells > 0), 255, 0)
            w = self.cells * inside
            self.patch_origin = (float((w * xs).sum() / w.sum()), float((w * ys).sum() / w.sum()))
        if self.t >= self.h.patch_at:
            w = self.cells * self.genome[:, COLOR] / 255
            ox, oy = self.patch_origin
            msd = float((w * ((xs - ox) ** 2 + (ys - oy) ** 2)).sum() / max(w.sum(), 1e-9))
            self.patch.append((self.t, float(w.sum()), msd))

    # --- summaries ---

    def residence_little(self) -> float:
        """Mean loose cells over the run / cells hatched per step (steps). Births at step 0 are founders, not hatches."""
        b = self.births_array()
        hatched = int(b[b[:, 1] > 0, 7].sum())  # mass column
        return (self.loose_sum / max(self.scans, 1)) / (hatched / self.t) if hatched else float("inf")

    def residence_tracer(self) -> tuple[float, float]:
        """(mean residual time from the pulse in steps, tagged share left at the end)."""
        if not self.tracer:
            return float("nan"), float("nan")
        t, s = np.array(self.tracer).T
        s0 = s[0]
        return float(np.sum(s[:-1] * np.diff(t)) / s0), float(s[-1] / s0)


SPEED_COL, PARENT_COL, BUILDER_COL, TOUCHER_COL = 12, 2, 3, 4
TRAIT_COL = {"speed": 12, "turn": 13, "color": 14}


def slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.cov(x, y)[0, 1] / x.var(ddof=1)) if len(x) > 2 and x.var() > 0 else float("nan")


def heritability(births: np.ndarray, trait: str = "speed", by: str = "builder") -> float:
    """Slope of offspring trait on its parent's (builder or last toucher), over births with that parent."""
    col = TRAIT_COL[trait]
    who = {"builder": BUILDER_COL, "toucher": TOUCHER_COL}[by]
    value = {int(s): int(v) for s, v in zip(births[:, 0], births[:, col])}
    kids = births[(births[:, 1] > 0) & (births[:, who] > 0)]
    return slope(np.array([value[int(p)] for p in kids[:, who]], float), kids[:, col].astype(float))
