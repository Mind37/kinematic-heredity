# When does kinematic replication support evolution? A cross-simulator study of heredity and adaptation

Bill Parker, Mind37, December 2026.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25306459.svg)](https://doi.org/10.5281/zenodo.25306459)

The Zenodo archive [10.5281/zenodo.25306459](https://doi.org/10.5281/zenodo.25306459) always resolves to the latest
version.

Interactive experiment and documentation: [mind37.com/alife/tierra](https://mind37.com/alife/tierra) ·
Paper landing page: [mind37.com/papers/kinematic-heredity](https://mind37.com/papers/kinematic-heredity)

This repository holds the 17-page paper [`kinematic-heredity-paper.pdf`](kinematic-heredity-paper.pdf), its LaTeX
source and figure-generation code, both 2D kinematic self-replication simulators (*Biobot Tierra* and the continuous-particle
*Replication Arena* with its verified C step kernel), unit tests, pre-registered plan documents, analysis scripts, and
compact experimental summary JSONs.

> **Scope note:** All results concern two 2D computational models inspired by the xenobot and bioelectric memory work of
> Michael Levin, Josh Bongard, Sam Kriegman, Douglas Blackiston, and collaborators. None is a claim that real frog or
> human cells implement the modeled transfer rules.

## Summary of findings

- **Explicit inheritance (Biobot Tierra, T0–T9 & U1–U4):** Directly copying the pile builder's swimming speed produces
  real competitive adaptation (58–60% offspring share against founder-like rivals, with no detectable increase in total
  dish output), but only one round of sorting standing variation followed by a plateau across a 360-dish phase diagram.
  Pre-registered follow-up tests show that clonal founders accumulate new mutations up to the same speed optimum
  (`60 → 218.5`), an unbounded lifespan-enhancing trait climbs continuously where a ceilinged control stops, and a
  switching speed cost produces tracking oscillation without accumulation.
- **Numerical artifacts exposed by cross-simulator docking:** Testing local cell-state transfer across two independently
  built physics engines exposed real numerical artifacts in *both* simulators: unbounded mouth-apex overlap and
  time-step dependence in the continuous Arena (fixed by a crowding spill limit `pack = 6` and fixed `dt = 1/60 s`),
  and an upward integer-rounding bias in Tierra's `_remix` (`(weighted + safe // 2) // safe`) combined with pooled
  full-run regression that had generated a convincing but spurious quantitative theory of passive write-back adaptation.
- **Passive recycling vs. active contact transfer across both simulators:** After correcting both engines, fresh-seed
  confirmations (40 Tierra dishes, 32 Arena dishes) agree on the qualitative physical distinction: passive recycling of
  cell state from dying bots produces no detectable excess heredity over control once cells mix (`z = +0.97` in Tierra,
  `z = −0.75` in the Arena), whereas local contact transfer during assembly (`s' = s + k(b − s)`) produces substantial,
  trait-blind organism-level heritability in both models (`h = 0.438 ± 0.016` in Tierra; `h = 0.227 ± 0.014` in the
  Arena, matched by a neutral color marker).
- **Distributed ancestry and clonal evolution in Tierra:** In follow-up clonal runs (16/16 seeds climbing above speed
  60 across two disjoint 8-seed blocks, `60 → 82.0` and `60 → 90.5`, neutral color flat; untested so far in the Arena),
  operational parent–offspring resemblance remains nearly unchanged whether parenthood is assigned to the pile's builder
  or its last toucher (despite the two differing in ~75% of births, with both carrying independent predictive signal in
  a joint regression excluding same-parent births), whereas the Price equation split between selection and transmission
  depends strongly on parental attribution.

## Repository layout

- `kinematic-heredity-paper.pdf`, `kinematic-heredity-paper.tex`, `build.sh`, `make_figures.py`, `figures/` — paper
  PDF, LaTeX source, and vector figure generation from `results/*.json`.
- `src/alife_research/` — both simulators:
  - `tierra.py` (original integer lattice simulator; preserves the original `_remix` so the rounding audit can be
    reproduced alongside the unbiased stochastic patch), `tierra_heredity.py`, `tierra_price.py`, `tierra_runs.py`
  - `arena.py` and `arena_c.c` (continuous-particle Replication Arena and compiled C step kernel, ~12.2× faster than JAX
    with `< 5e-6` float32 step parity)
- `tests/` — unit tests for both simulators (`test_arena.py`, `test_tierra.py`, `test_tierra_heredity.py`,
  `test_tierra_price.py`, `test_tierra_runs.py`, `test_tierra_u_outcomes.py`).
- `analysis/` — experiment, audit, confirmation, and follow-up scripts (`tierra_t5_assay.py`, `tierra_t7_test.py`,
  `tierra_t8_phase.py`, `tierra_u1_cost.py`–`tierra_u4_world.py`, `tierra_remix_audit.py`, `tierra_h4_unbiased.py`,
  `tierra_clone_contact.py`, `tierra_clone_contact_followup.py`, `tierra_attribution_audit.py`, `arena_probe.py`).
- `plans/` — pre-registration and correction records (`ideas10-1-plan.md`, `ideas10-2-plan.md`).
- `results/` — compact JSON summaries of all experiments and figure trajectories (no large binary birth logs).

## Setup and verification

Requires Python 3.11+ and a C compiler (`clang` or `gcc`) to compile `arena_c.c` on first run.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e ".[dev]"
pytest
```

All tests—including exact 1-step parity between the JAX and C Arena kernels (`tests/test_arena.py`), mass conservation,
determinism, Tierra heredity channels, Price equation splits, and U-series outcome statistics—should pass.

### Rebuilding the figures and PDF

With [Tectonic](https://tectonic-typesetting.github.io/) installed:

```sh
sh build.sh
```

This regenerates all five vector figures in `figures/` from the compact summaries in `results/` and compiles
`kinematic-heredity-paper.pdf`.

### Re-running the key confirmations

To re-run the main simulations from scratch (CPU, 8 workers):

```sh
# Tierra rounding audit (~5 min)
python3 analysis/tierra_remix_audit.py

# Tierra unbiased fresh-seed confirmation (40 dishes, ~30 min)
python3 analysis/tierra_h4_unbiased.py

# Tierra clonal contact check (8 dishes, ~11 min) & independent replication + assays (~20 min)
python3 analysis/tierra_clone_contact.py
python3 analysis/tierra_clone_contact_followup.py
python3 analysis/tierra_attribution_audit.py

# Fixed Arena fresh-seed confirmation (32 dishes, ~90 min)
python3 analysis/arena_probe.py --stage confirm
```

## License and citation

Code: MIT License (see [`LICENSE`](LICENSE)). The paper is © 2026 Bill Parker and is included so the archive is
self-contained.

If you use this work, please cite the paper and this repository (see [`CITATION.cff`](CITATION.cff)).
