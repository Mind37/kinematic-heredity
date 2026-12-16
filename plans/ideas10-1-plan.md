# Plan: Heritability That Emerges (ideas10 #1)

## Correction and current interpretation — 16 December 2026

This correction supersedes the Q1 (memory), Q2 (write-back), and Q4 (payoff) conclusions in the 26 November 2026
notes below. The original M0–M4 record is preserved as history, not silently rewritten.

**What went wrong (caught by cross-simulator testing in [ideas10-2-plan.md](ideas10-2-plan.md)).** When the same
write-back and contact tests were run in the fixed continuous-particle Replication Arena, contact held while
write-back vanished (`h ≈ 0`, climb `≈ 0`). Auditing Tierra's saved M4 birth logs
(`runs/tierra-h4-test-20261126/births/`) exposed two interlocking artifacts:

1. **Upward integer-rounding bias in `tierra._remix`.** In `tierra.py`, `_remix` computes
   `(weighted + safe // 2) // safe`, which rounds half-integers upward on every even cell count. Whenever loose cells
   carry differing integers (`w > 0`), repeated mixing in `_sweep` and `_drift` injects a steady upward ramp into
   **every** gene—including the completely neutral `color` marker and `turn`:
   - `q2c-w0.0` (all cells identical at 60, no mixing): speed `+0.26 ± 0.12`, color `-0.14 ± 0.18`, turn `-0.12 ± 0.22`;
   - `q2c-w0.25`: speed `+20.11 ± 0.18`, **color `+18.33 ± 0.91`**, turn `+16.26 ± 1.66`;
   - `q2c-w0.50`: speed `+29.31 ± 0.30`, **color `+25.71 ± 1.96`**, turn `+22.51 ± 2.90`;
   - `q2c-w1.00`: speed `+43.96 ± 0.50`, **color `+36.01 ± 4.03`**, turn `+30.20 ± 4.85`;
   - `q1-hNone`: speed `+46.64 ± 0.49`, **color `+47.81 ± 0.75`**, turn `+46.66 ± 0.50`.
2. **Temporal confounding in pooled heritability.** Regressing offspring on parent pooled across the entire
   150k–200k-step ramp turned that shared upward trend into an apparent `h = 0.71` (`q2c-w1.0`) and `0.55`
   (`q1-hNone`). Detrending within 10,000-step bins drops those slopes to `0.01–0.05`. By contrast, contact (`q3-k1.0`)
   retains strong within-bin heritability (`0.41–0.46`, matched by neutral color).

**Unbiased `_remix` audit and fresh-seed confirmation (16 December 2026).**
- **Audit on M4 seeds 1100–1101** (`analysis/tierra_remix_audit.py`, output in
  `runs/tierra-remix-audit-20261216/audit.json`): replacing `_remix` with either round-half-to-even or unbiased
  stochastic rounding immediately eliminates the write-back climb and heritability (`q2c-w1.0` speed climb `-0.9` to
  `+0.6`, `h_full` `-0.04` to `+0.04`; `q1-hNone` speed climb `-0.8` to `-0.4`, `h_full` `-0.02`), while contact
  (`q3-k1.0`) remains strongly heritable (`h_full` `+0.37` to `+0.43`, within-10k-bin `+0.35` to `+0.36`).
- **Fresh-seed confirmation** (`analysis/tierra_h4_unbiased.py`, 40 dishes on fresh seeds `1200–1207`, unbiased
  stochastic `_remix`, output in `runs/tierra-h4-unbiased-20261216/confirm.json`):

| Arm (n = 8 fresh seeds) | `h_spd` (full) | `h_spd` (10k bin) | `h_col` (10k bin) | Speed climb / 100k | Color climb / 100k |
|---|---:|---:|---:|---:|---:|
| `q2c-w0.0` (clone, no write-back) | `+0.003 ± 0.006` | `-0.003 ± 0.006` | `-0.002 ± 0.007` | `+0.2 ± 0.2` | `+0.0 ± 0.2` |
| `q2c-w1.0` (clone, full write-back) | `+0.021 ± 0.008` | `+0.006 ± 0.008` | `+0.005 ± 0.009` | `+0.9 ± 0.8` | `+2.4 ± 1.2` |
| `q3-k0.0` (shed-nothing, no contact) | `+0.007 ± 0.009` | `+0.003 ± 0.009` | `-0.014 ± 0.011` | `-0.2 ± 0.4` | `+0.6 ± 0.7` |
| `q3-k0.1` (shed-nothing, contact 0.1) | `+0.282 ± 0.008` | `+0.229 ± 0.010` | `+0.217 ± 0.011` | `+3.6 ± 5.4` | `+5.7 ± 4.2` |
| `q3-k1.0` (shed-nothing, contact 1.0) | `+0.485 ± 0.022` | `+0.438 ± 0.016` | `+0.414 ± 0.019` | `+10.2 ± 6.4` | `+6.8 ± 6.7` |

**Revised status of claims:**
- **Q1 (memory timescale), Q2 (write-back climb), and Q4 (`climb = 59 × h`) are withdrawn.** With unbiased mixing,
  write-back from dying bots alone produces no measurable within-generation heritability (`z = +0.97`) and no climb
  (`z = +0.86`).
- **Q3 (contact alone) holds strongly** (`k = 0.1`: `z = +17.2` on speed, `+14.6` on color; `k = 1.0`: `z = +24.0` on
  speed, `+19.7` on color) and replicates in the fixed Replication Arena ([ideas10-2-plan.md](ideas10-2-plan.md)).
  Speed climb from varied founders over 100k steps (`+10.2 ± 6.4`, `z = +1.62`) is not confirmed at 3 SE.
- **Clonal contact follow-up (`analysis/tierra_clone_contact.py` & `analysis/tierra_clone_contact_followup.py`, unbiased stochastic `_remix`, `shed_nothing=True`, `contact=1.0`, clone speed 60, 200k steps):**
  - *Initial block (`1200–1207`, paired vs. `q2c-w0.0`):* 8/8 seeds climbed (`64.8–115.3`, mean `82.0 ± 6.2`, paired `+22.01 ± 6.05`, `t = +3.64`; paired slope `+11.07 ± 3.49` / 100k, `t = +3.18`; `h_spd_bin10k = +0.401 ± 0.011`; neutral color climb `+1.61 ± 4.22`, `t = +0.38`). Cohort Price split: speed total `+0.365 ± 0.099` (`t = +3.68`) = selection `+0.868 ± 0.230` (`t = +3.78`) + transmission `-0.503 ± 0.207` (`t = -2.43`); neutral color total `+0.023 ± 0.102` (`t = +0.23`).
  - *Independent replication (`1300–1307`, disjoint seeds):* 8/8 seeds climbed (`70.4–113.0`, mean `90.5 ± 4.5`, gain above 60 `t = +6.84`; slope `+15.53 ± 2.54` / 100k, `t = +6.12`; `h_spd_bin10k = +0.423 ± 0.009`; neutral color climb `+0.43 ± 3.35`, `t = +0.13`; paired speed − color `t = +3.58`). Replicated Price split: speed total `+0.460 ± 0.092` (`t = +5.00`) = selection `+1.076 ± 0.217` (`t = +4.97`) + transmission `-0.616 ± 0.211` (`t = -2.92`); neutral color selection `+0.009 ± 0.159` (`t = +0.05`).
  - *40k-step competition assay (`1200–1207` late bots vs. clone-60 rivals, n = 16; vs. speed-matched, n = 8):* `late-vs-clone` share `0.478 ± 0.030` (`t = -0.74`, n.s.); `late-vs-matched` `0.559 ± 0.020` (`t = +2.91`). Therefore reported accurately as replicated, selection-driven directional change rather than an assay-confirmed competitive edge at 200k steps.
- **Unaffected studies:** Biobot Tierra's original imprint findings, first follow-up (T0–T9), and second follow-up
  (U1–U4) used `imprint` / `imprint-builder` (direct genome copying, never `_remix`) and are unaffected.
- **Public presentation:** `/alife/tierra` and `/docs/biobot-tierra` are updated to withdraw Q1/Q2/Q4 and present the
  corrected two-simulator results.

## Historical plan and execution record — 26 November 2026

Date: 26 November 2026 (written after the M0 probe passed; see `ideas10.md`, "M0 result"). M1 to M4 done the same day; M4 passed every pre-registered pass/fail row (later superseded by the 16 December 2026 correction above). M5a (results section on the Tierra page and docs, no live dish) built the same day.

Idea #1 of `ideas10.md`. Every Biobot Tierra channel passes traits by a copy rule: when a pile hatches, the new bot
is given numbers from a chosen source. This plan removes the copy and asks when heredity appears anyway. A bot is
built from loose cells; its behaviour is set by the state those cells carry; cells pick up state from the body they
were in, can pick it up from a bot that pushes them, and lose it while they lie loose. Whether offspring resemble
their parents is then **measured, not assumed**. It is a model study on Tierra's lattice, not a claim about real
cells.

| Builds on | What carries over |
|---|---|
| Biobot Tierra (`tierra.py`, the T and U series) | The dish (T2: 100,000 cells, lifespan 4,800, hatch cap), the carry channel, birth logs, `pile_means`, the competitive assay (T5), the U0 outcome code (`tierra_u_outcomes.py`), pre-registration and fresh seed blocks |
| The M0 probe (`research/analysis/tierra_heritability_probe.py`) | The subclass pattern (no change to `tierra.py`), the heritability measure, stochastic rounding for decay, the numbers below |
| A Thousand Xenobots (ideas07) and Tierra U6 | Material and layout that outlast the bots that made them; #4 of `ideas10.md` asks the environment's half of the question |

What's new:
- **Three graded transfer processes instead of one copy rule:** memory while loose, write-back from body to cells,
  and adoption on contact. Each has a rate; heredity is whatever they produce together.
- **Heritability, variation and adaptation as outputs,** measured side by side, so the trade-off between them is a
  result rather than an assumption.
- **A timescale to find:** how long a cell's state has to last for heredity to appear. The first guess (the mean
  time a cell waits loose) was refuted in M2; M2b tests lifespan (see M2 results).

## In plain language

Written 26 November 2026 for readers new to the project, from a conversation while M2b was running.

### The dish

A simulated petri dish holds **loose cells**, scattered like dust, and **bots**, small swimming bodies that push
the cells around as they move. When bots push enough cells into a tight pile and the pile is left alone for a
while, it becomes a new bot: the dish's version of reproduction. Bots die after a set lifespan, and their cells
scatter back into the dish, where later bots can push them into new piles.

It is loosely modelled on xenobots, living machines made from frog cells, which really do sweep loose cells into
piles that become new xenobots (Kriegman et al., PNAS 2021).

### The question

Real xenobots reproduce this way, but offspring don't resemble their parents: every new one is the same default
ball. Without that resemblance (heredity) there is nothing for selection to build on, so nothing evolves. The
question is **under what conditions offspring would start to resemble their parents with no rule telling them to.**

In the dish each cell carries a small **state** that affects how fast a bot built from it will swim. When a bot
dies, its cells carry its swimming style back into the dish. If a later pile is made largely of those cells, the new
bot swims like the old one: heredity arising from the cells, not from a rule.

### How resemblance is measured

For every new bot, its swimming speed is compared with its parent's. The number reported (h) is the slope of one on
the other: 0 means knowing the parent's speed tells you nothing about the child's, 1 means a perfect copy, and values
in between mean partial resemblance, like height in human families.

### Why cells would remember their state at all

**In the model, because we built it in.** A cell's state is set by the body it lives in (write-back) and, in one
version, by the bot that pushes it (contact). What happens to that state while the cell lies loose is a choice. The
simplest choice, keep it forever, is unrealistic, so the plan adds **memory**: the state fades back to a neutral
default with a chosen half-life. Remembering is the assumption; forgetting is how the study measures how much the
assumption matters. So far (M0, M2): heredity needs the state to last a long time, and if it fades within about one
bot lifetime, offspring don't resemble their parents at all.

**In real cells it is plausible.** Cells carry states that outlast the situation that set them (sources cited from
the project's earlier notes; not rechecked here):
- **Electrical state.** Cells hold a membrane voltage, and tissues form voltage patterns. In flatworms, briefly
  changing that pattern made them regrow two heads, and they kept doing so in later rounds of cutting with no change
  to their DNA (Durant et al., Biophysical Journal 2017).
- **Gene activity.** Which genes a cell has switched on can persist through marks on its DNA and the proteins around
  it. Cells in human anthrobots changed the activity of thousands of genes after assembling into bots (Gumuskaya et
  al., Advanced Science 2025).
- **Cilia settings.** The beating hairs that make xenobots swim have a direction and a beat rate that depend partly
  on a cell's surroundings.
- **Lasting change in xenobots themselves.** Basal xenobots changed their behaviour for a long time after a brief
  exposure to some chemicals, with no nerve cells involved (Pai, Traer, Sperry, Zeng and Levin, bioRxiv, March 2026;
  preprint).

**What isn't known.** No one has shown that a frog cell leaving one xenobot carries anything into the next that
changes how it swims, how long such a state would last in a loose cell, or whether being inside a swimming body sets
it at all.

**What the study can and can't say.** It can't say whether real cells remember. It can say what would have to be
true for heredity to appear: what has to be passed on, and roughly for how long, in units a lab can look for.

### What M2b is testing, in these terms

Cells need a long memory, but long compared with what? The first guess, the time a cell lies loose before being
picked up, was wrong (M2). The current guess is **the bots' lifespan**: if cells must remember for some number of
lifetimes, doubling the lifespan should double the memory needed for the same resemblance. M2b runs dishes where bots
live twice as long (9,600 steps) and half as long (2,400) as in the standard dish (4,800).

A partial reading while M2b ran (4 of 7 half-lives done at lifespan 9,600):

| How long cells remember (half-life) | h, lifespan 9,600 | h, lifespan 4,800 (M2) |
|---|---|---|
| 2,500 steps | 0.01 | 0.01 |
| 5,000 | 0.01 | 0.01–0.04 |
| 10,000 | 0.02 | 0.06–0.07 |
| 20,000 | 0.15 | 0.15–0.16 |

If lifespan set the scale, the long-lived dish at a half-life of 20,000 would look like the standard dish at 10,000
(about 0.07); it shows 0.15. That hints against the lifespan idea, but it isn't yet a fair comparison: long-lived
dishes seemed to have a lower ceiling (about 0.2 with perfect memory in the residence screen, against about 0.55), and the
fair comparison is the fraction of each dish's own ceiling reached. That needs M2b's perfect-memory dishes, which had
not finished at the time of writing.

**After M2b finished (same day):** the ceiling worry was wrong (an artifact of the screen's short runs, see the
screen's corrected note). Run for 30 lifespans, long-lived bots' perfect-memory resemblance is 0.74, not 0.2, and at a
half-life of 20,000 they reach 20% of it against 27% for the standard dish. Both reach half their ceiling at a
half-life of about 36,000–38,000 steps, although one lifespan is twice the other. So lifespan does not set the scale
either; the memory needed is roughly a fixed amount of time in this dish. See "M2b results".

## What M0 found (26 November 2026)

T2's dish, mutation 16, 6 seeds, 100,000 steps (full table in `ideas10.md`):

| Arm | Offspring on parent (h) | Speed shift, 2nd half |
|---|---|---|
| none | 0.01 ± 0.01 | +0.6 ± 8.7 |
| imprint-builder | 0.97 ± 0.00 | +87 ± 13 |
| carry | 0.35 ± 0.03 | +37 ± 10 |
| carry, loose half-life 20,000 steps | 0.12 ± 0.02 | +21 ± 10 |
| carry, loose half-life 5,000 | 0.03 ± 0.01 | +8 ± 9 |
| carry, loose half-life 1,000 | 0.01 ± 0.01 | +2 ± 9 |

- The measure works at this population size (each dish's slope is tight at about 850 births).
- Heritability falls steeply but not instantly as loose cells forget, and is gone by a half-life of about one
  lifespan. Adaptation falls with it.
- Even with no forgetting, carry passes on about a third of a parent's deviation: piles dilute the builder's cells
  with others' and with founding background. Blending leaves newborn speed sd about 16 against 74 in the control.

## The question

**When no rule copies anything, how much do offspring resemble their parents, and what sets it? Specifically:**

1. **Memory.** Is heritability through material set by the ratio of a loose cell's memory (half-life) to its
   residence time in the loose pool, so that dishes of different density fall on one curve? (Refuted in M2; neither
   the wait nor lifespan sets the scale. M4 replicates the scale descriptively; see Pre-registration.)
2. **Write-back.** If the body does not write its own behaviour back into its cells (developmental variation stays
   in the body, as soma does), does adaptation stop at sorting the founders' variation?
3. **Contact.** Can adoption on contact alone (shed cells carry nothing) produce heredity, and is there a threshold
   rate?
4. **The payoff.** Above what heritability does adaptation appear, and does it go beyond sorting (the U2 clone test)?

Why this version:
- **No prior study found** that measures heritability as an outcome in replicators that build offspring from
  material in their surroundings (`ideas10.md`, M0 (a)). The nearest are Vasas, Szathmáry and Santos (PNAS 2010:
  compositional genomes in GARD are too inaccurate to evolve), ecological scaffolding (Black, Bourrat and Rainey,
  Nature Ecology and Evolution 2020), and the emergence of multicellular heritability in clonal groups (Genes 2023).
- **The room for an effect is shown,** not hoped for: M0's heritability spans 0 to 0.35 across one knob.
- **Question 1 is a general claim with a yardstick:** a collapse onto one curve either happens or doesn't, and it
  can be checked at a density never used to find it.

## M1 results (26 November 2026)

Code: `research/src/alife_research/tierra_heredity.py` (`HeredityDish`, a subclass of `tierra.Dish`; `tierra.py`
unchanged), tests in `research/tests/test_tierra_heredity.py` (10 pass, 25 s), run script
`research/analysis/tierra_h1_model.py`, output in `research/runs/tierra-h1-model-20261126-092013/`.

**Tests.** With the defaults the dish matches the carry dish birth for birth, pile for pile and site for site over
6,000 steps. Shed-nothing without contact leaves every pile exactly at background. Stochastic rounding is unbiased;
memory relaxes toward background at the set half-life; contact moves only cells pushed in the last interval;
write-back 0 releases cell state, not behaviour; material is conserved with every process on. The tracer dish also
matched the plain carry dish birth for birth (same seeds), confirming that tagging color changes nothing else.

**Timing** (T2's dish, 100,000 steps, 8 dishes in parallel): plain carry 228 s per dish; every process on 238–241 s,
about 5% more. M2's estimate stands.

**Residence time** (two seeds each; mean residual from a pulse tagged at step 20,000):

| Cells | Little's W (steps) | Pulse mean residual (steps) | Tagged share left at 100,000 | Births |
|---|---|---|---|---|
| 60,000 | 15,310, 15,350 | 20,630, 20,410 | 3% | 546, 547 |
| 100,000 | 15,310, 15,290 | 23,300, 22,620 | 6% | 880, 882 |

- **Residence is about 15,300 steps, about 3.2 lifespans, and does not depend on density.** With fewer cells, the
  dish makes proportionally fewer bots and hatches, so loose cells and throughput fall together. This breaks the
  plan's original Q1 test (60,000 against 100,000 cells), which would have compared two dishes with the same
  residence. Q1 now varies residence through lifespan and hatch mass, chosen by a residence screen at the start of
  M2, and adds lifespan as the rival time scale.
- **The pulse's mean residual is 1.35–1.5 times Little's W:** a moderately heavier tail than exponential (for which
  they'd be equal), not one dominated by stuck cells; 3–6% of tagged cells remained after 80,000 steps, so the
  residual is slightly underestimated. Little's W is used as the statistic.
- **It fits M0:** a half-life of 20,000 steps (about 1.3 W) kept about a third of carry's heritability, and 5,000
  (about W/3) almost none. That is the pattern Q1 predicts, though M0 had only one residence time.

**Heritability, for orientation only** (two seeds): carry 0.29 and 0.49 by builder (M0's six seeds: 0.35 ± 0.03), and
0.35 and 0.65 with every process on, where contact likely adds a route. Turn's slope 0.12–0.45. Per-dish spread is
large enough that M2's six seeds per setting are the minimum.

## M2 residence screen (26 November 2026)

Plain carry, 100,000 steps, seeds 1000–1001 (`research/analysis/tierra_h2_maps.py --stages screen`, output in
`research/runs/tierra-h2-maps-20261126/`). Little's W in steps (both seeds), and heritability of speed by builder:

| Lifespan | Hatch mass 400 | 600 | 900 |
|---|---|---|---|
| 2,400 | W 14,900–15,000; h 0.47, 0.50 | W 10,100–10,400; h 0.55, 0.53 | W 7,300–7,700; h 0.58, 0.48 |
| 4,800 | W 23,700–24,000; h 0.29, 0.41 | W 15,500–15,900; h 0.34, 0.37 | W 11,400–11,500; h 0.29, 0.40 |
| 9,600 | W 38,200–39,300; h 0.24, 0.25 | W 25,000–25,100; h 0.21, 0.14 | W 17,800–18,000; h 0.13, 0.22 |

- **Residence is very repeatable** (within 2% between seeds) and spans 7,300 to 39,000 steps: it rises with lifespan
  and falls with hatch mass.
- **Heritability with no forgetting falls with lifespan** (about 0.5, 0.35, 0.2), and barely moves with hatch mass.
  *Corrected by M2b:* this was an artifact of the screen's fixed 100,000 steps, which is 42 lifespans at 2,400 but
  only 10 at 9,600, too few for the founding background to wash out. Run for 30 lifespans each, heritability with no
  forgetting *rises* with lifespan: 0.34, about 0.57, 0.74.
  So Q1 must compare **relative heritability**, h(half-life) / h(no forgetting) at the same setting, not raw slopes.
- **Q1's settings:** lifespan 4,800 with hatch mass 400 (W about 23,800) and 900 (W about 11,400). Same lifespan,
  wait 2.1× apart, so the wait is separated from lifespan directly. 150,000 steps, so the longer wait still gets about
  six residence times.
- **M4's held-out setting (proposed):** lifespan 2,400, hatch mass 400 (W about 15,000, W/lifespan 6.2, outside the
  training settings' 2.4–5.0). The two hypotheses predict differently there: if the wait sets the scale, its curve
  falls between the training curves; if lifespan does, it keeps heritability to much shorter half-lives.

## M2 results (26 November 2026): GO, with Q1 redesigned

156 dishes, development seeds 1000–1005, 6,958 s on 8 workers; per-dish summaries in
`research/runs/tierra-h2-maps-20261126/dishes.jsonl`. Means ± standard error over 6 seeds. "h" is the slope of
offspring speed on the builder's; "climb" is the slope of mean newborn speed over tenths of the run, per 100,000 steps.

### Q1, memory: the wait does not set the scale

Lifespan 4,800, 150,000 steps; hatch mass 400 (wait W about 23,000 steps) against 900 (W about 11,000):

| Half-life | h, W 23k | h, W 11k | Relative h, W 23k | Relative h, W 11k | Climb, W 23k | Climb, W 11k |
|---|---|---|---|---|---|---|
| 2,500 | 0.01 ± 0.01 | 0.02 ± 0.01 | 0.02 | 0.03 | 0.7 | 0.8 |
| 5,000 | 0.01 ± 0.01 | 0.04 ± 0.01 | 0.02 | 0.07 | 2.3 | 2.3 |
| 10,000 | 0.07 ± 0.01 | 0.06 ± 0.02 | 0.13 | 0.10 | 6.5 | 7.3 |
| 20,000 | 0.15 ± 0.01 | 0.16 ± 0.01 | 0.27 | 0.27 | 15.4 | 16.7 |
| 40,000 | 0.30 ± 0.01 | 0.32 ± 0.02 | 0.55 | 0.54 | 26.5 | 29.3 |
| 80,000 | 0.41 ± 0.02 | 0.45 ± 0.03 | 0.75 | 0.76 | 33.9 | 38.1 |
| none | 0.55 ± 0.01 | 0.59 ± 0.03 | 1 | 1 | 45.6 | 50.2 |

- **The two curves are the same against half-life.** If the mean wait set the scale, the shorter-wait dish would keep
  about twice the relative heritability at each half-life; it keeps the same. The hypothesis as planned is wrong,
  found before pre-registration.
- **The scale is long:** heritability is halved at a half-life of about 35,000 steps, about 7 lifespans, three times
  the shorter wait. A cell's state has to outlast many generations, not one wait.
- **A likely reason.** The builder is often alive when its pile hatches, so its own cells can't be in the pile.
  Parent and offspring resemble each other because both are built from a local patch of cells shed by their
  lineage; that patch's state is what memory erodes. If so, the scale is set by how long a lineage's cells stay
  local and in use (generations and spatial mixing), not by the average wait. Lifespan was the same in both
  settings, so M2 can't separate this from lifespan.
- **Adaptation tracks heritability throughout:** the climb rises from about 1 to about 48 along the series, in step
  with h.

### Q2, write-back: confirmed

T2's dish (lifespan 4,800, hatch mass 600), no forgetting. Clone founders (speed 60, loose cells at the clone's
state), 200,000 steps; varied founders, 100,000 steps:

| Write-back | Clone: h speed | Clone: h color | Clone: climb | Varied: h | Varied: climb |
|---|---|---|---|---|---|
| 0 | 0.01 ± 0.02 | −0.01 ± 0.01 | 0.0 ± 0.2 | 0.04 ± 0.01 | 7.6 ± 1.1 |
| 0.5 | 0.54 ± 0.01 | 0.53 ± 0.01 | 29.3 ± 0.3 | 0.22 ± 0.01 | 35.3 ± 1.3 |
| 1 | 0.72 ± 0.01 | 0.71 ± 0.01 | 44.3 ± 1.0 | 0.38 ± 0.01 | 51.8 ± 0.9 |

- **From a clone, without write-back nothing is heritable and nothing climbs**, in all six seeds. With write-back,
  speed climbs from new variation alone, faster with more write-back. The prediction holds by a wide margin.
- **Color, which nothing selects, is exactly as heritable as speed in clone dishes:** the processes pass every trait
  equally, and speed climbs because selection acts on what passes.
- **With varied founders and no write-back,** a small climb (7.6) and h 0.04 remain: selection sorts the founders'
  own variation, carried in the founders' shed cells, then stops. This also bounds how much resemblance a shared
  patch of founder cells produces on its own (about 0.04).

### Q3, contact alone: heredity without any shed cells

Shed-nothing (dying bots' cells carry background), T2's dish:

| Contact k | h speed | h by last toucher | h color | Climb | Newborn speed sd |
|---|---|---|---|---|---|
| 0 | 0.02 ± 0.02 | 0.01 ± 0.01 | 0.00 ± 0.01 | 1.1 ± 1.0 | 16.0 |
| 0.01 | 0.07 ± 0.01 | 0.08 ± 0.02 | −0.01 ± 0.01 | 12.3 ± 2.2 | 16.4 |
| 0.03 | 0.21 ± 0.04 | 0.19 ± 0.02 | 0.07 ± 0.02 | 22.7 ± 3.5 | 17.4 |
| 0.1 | 0.40 ± 0.02 | 0.34 ± 0.03 | 0.22 ± 0.03 | 29.6 ± 5.1 | 19.0 |
| 0.3 | 0.51 ± 0.04 | 0.42 ± 0.04 | 0.36 ± 0.03 | 24.3 ± 7.7 | 20.8 |
| 1 | 0.61 ± 0.04 | 0.56 ± 0.04 | 0.46 ± 0.03 | 42.4 ± 10.4 | 22.9 |

- **Contact alone produces heredity as strong as carry's,** smoothly with no threshold. The smallest rate above the
  control by 3 standard errors is k = 0.03 (k = 0.01 is about 2.3).
- **Contact keeps more variation** than any other route (sd up to 23 against 16), and its climbs are the noisiest
  between seeds (± 10 at k = 1).

### Color as the neutral reference: an artifact to fix

In dishes with varied founders, color's heritability is below speed's (0.38 against 0.55 with no forgetting). In clone
dishes they are equal. The difference is the background: founding loose cells carry color 0 while founders' colors
average 128, so dilution and memory pull color toward 0 from far away, while speed's background (128) sits near the
founders' mean. Color does not affect behaviour, so setting the background color to 128 for M4 changes nothing else
and makes color a clean neutral reference.

### Go/no-go: GO

Q2 and Q3 each show effects far beyond 3 standard errors. Q1's planned hypothesis is refuted, and replaced:

**Q1 revised (M2b, before pre-registration):** does relative heritability collapse against half-life / lifespan
(generation time)? Run the same seven half-lives at lifespans 2,400 and 9,600 (hatch mass 600), 6 development seeds,
run length 30 lifespans (72,000 and 288,000 steps). If the curves collapse against half-life / lifespan, M4 predicts a
held-out lifespan (7,200) on fresh seeds. If they collapse against raw half-life instead, the scale is something
absolute in this dish (for example how fast cells spread), and M4 tests that by changing drift (`base`) instead.

### Changes for M4

- Save every dish's birth log (M2 saved summaries only), so drift in color and sweeps can be checked afterwards.
- Background color 128 (see above).
- Fresh seed block 1100–1111 (12 seeds), disjoint from M0 (0–5), M1 (100–101) and M2 (1000–1005).

## M2b results (26 November 2026): not lifespan either; the scale is roughly fixed

Lifespans 2,400 and 9,600 (hatch mass 600), 30 lifespans each (72,000 and 288,000 steps), the seven half-lives, 6
development seeds, background color 128; 84 dishes in 4,728 s. Summaries in
`research/runs/tierra-h2-maps-20261126/dishes.jsonl` (keys `q1b-…`), birth logs in `…/births/`. M2's lifespan-4,800
curves (150,000 steps, 31 lifespans) beside them. Relative h is h / h with no forgetting at the same setting.

| Half-life | Lifespan 2,400 | 4,800 (hatch 400) | 4,800 (hatch 900) | 9,600 |
|---|---|---|---|---|
| 2,500 | 0.04 | 0.01 | 0.04 | 0.01 |
| 5,000 | 0.09 | 0.03 | 0.06 | 0.02 |
| 10,000 | 0.19 | 0.13 | 0.11 | 0.03 |
| 20,000 | 0.43 | 0.27 | 0.26 | 0.20 |
| 40,000 | 0.61 | 0.55 | 0.54 | 0.52 |
| 80,000 | 0.77 | 0.74 | 0.77 | 0.75 |
| h with no forgetting | 0.34 ± 0.02 | 0.55 ± 0.01 | 0.59 ± 0.03 | 0.74 ± 0.00 |
| Half-life at relative h 0.5 (interpolated) | about 25,000 | about 36,000 | about 37,000 | about 38,000 |
| … in lifespans | about 10 | about 7.5 | about 7.7 | about 4 |
| … in mean waits (W) | about 2.5 (W 10,000) | about 1.5 (W 24,600) | about 3.2 (W 11,600) | about 1.3 (W 29,300) |

- **Not lifespan.** A fourfold change in lifespan moves the half-way point from about 10 lifespans to about 4. If
  lifespan set the scale, that number would be the same at every lifespan.
- **Not the mean wait** (M2 already showed this; the last row confirms it across lifespans).
- **Roughly a fixed time.** In raw steps the half-way point is about 36,000–38,000 for lifespans 4,800 and 9,600 and
  about 25,000 for 2,400: a factor of 1.5 over a fourfold change in lifespan, against 2.6 in lifespans. Short
  lifespans need somewhat less memory, but most of the scale is fixed by something else in the dish.
- **The ceiling rises with lifespan** (0.34, about 0.57, 0.74) when runs are matched in lifespans. Longer-lived bots
  leave more resemblance with perfect memory, plausibly because each lineage holds a patch of the dish for longer.
- **Color now behaves as a neutral reference.** With background color 128, its heritability follows speed's (at
  9,600 with no forgetting, 0.71 against 0.74), as in M2's clone dishes.

**Reading.** The fixed scale fits M2's guess about the mechanism: parent and offspring resemble each other because
both are built from a local patch of cells their lineage shed, and memory has to outlast that patch's working life.
That life would be set mostly by how fast loose cells spread and mix, which none of the settings so far changed. The
direct test is to change how fast cells spread (`base`, the fraction of a site's cells that drift each step) and see
whether the half-way point moves with the mixing time.

**Proposed M2c:** lifespan 4,800, hatch mass 600, drift `base` at 200, 400 (the default) and 800, half-lives
{10,000, 20,000, 40,000, 80,000, none}, 6 development seeds, 150,000 steps (90 dishes, about 1.5 hours), plus a
measured mixing time per setting (how long a released patch of cells takes to spread to a given radius, with the
tracer). If the half-way point scales with mixing time, that is Q1's answer and M4 predicts a held-out `base`. If it
doesn't, Q1 is reported as "a fixed scale whose cause wasn't found", and M4 tests Q2 and Q3 only.

## M2c results (26 November 2026): the drift knob doesn't change spreading; inconclusive

Drift `base` 200, 400 (default) and 800 at lifespan 4,800, hatch mass 600; 99 dishes in 4,267 s (keys `mix-…` and
`q1c-…` in `research/runs/tierra-h2-maps-20261126/dishes.jsonl`, birth logs in `…/births/`). New in the model: a
patch tracer (`patch_at`), which tags loose cells within 12 sites of the dish's centre by color and follows their
mean squared distance from where they started.

**Spreading** (3 seeds per base; mean squared distance in sites², tagged at step 30,000):

| Base | At tagging | +500 steps | +2,000 | +5,000 | +20,000 | Steps to reach 400 (RMS 20 sites) |
|---|---|---|---|---|---|---|
| 200 | 64–81 | 240–319 | 690–780 | 1,220–1,350 | 1,900–1,970 | 820–900 |
| 400 | 52–79 | 113–262 | 590–770 | 1,080–1,320 | 1,870–2,080 | 870–1,330 |
| 800 | 57–72 | 222–287 | 670–730 | 1,370–1,480 | 1,950–2,040 | 780–1,080 |

A patch is spread across the whole dish (about 1,920 for cells spread evenly over it) within about 20,000 steps
whatever the base: half of that spread in about 3,000–5,000 steps.

**Memory maps** (relative h, 6 seeds):

| Half-life | Base 200 | 400 | 800 |
|---|---|---|---|
| 10,000 | 0.08 | 0.10 | 0.10 |
| 20,000 | 0.26 | 0.30 | 0.25 |
| 40,000 | 0.53 | 0.54 | 0.55 |
| 80,000 | 0.74 | 0.75 | 0.78 |
| h with no forgetting | 0.57 ± 0.02 | 0.58 ± 0.01 | 0.58 ± 0.01 |

Births (about 1,260), bots alive, and the mean wait (about 16,200) are also the same at all three bases.

**Reading.**
- **The manipulation failed, so the test is inconclusive, not negative.** A fourfold change in `base` changed
  neither how fast a patch spreads nor anything else in the dish. Most loose cells sit in crowded sites, where
  stickiness and the overflow rule (`cap`) set how they move, and bots pushing moves cells much faster than drift.
  `base` only acts on the thin scatter between, which doesn't matter.
- **The scale is compared with whole-dish mixing:** a released patch is fully mixed in about 20,000 steps, and
  memory needs a half-life of about 36,000 steps to keep half the resemblance. The two are of the same order, which
  is consistent with the local-patch reading but doesn't test it.
- **A tracer caveat.** One base-400 dish's tagged mass rose to 1.22 times its start, which can't happen with exact
  bookkeeping. Each site stores its cells' mean color rounded to an integer, and repeated rounding where a few tagged
  cells mix with many untagged ones can inflate the tag. Spreading curves are affected less than mass, but M1's
  residence tracer has the same weakness; Little's law (no tracer) is unaffected.

**Recommendation: stop chasing Q1's cause.** Changing how fast cells really spread means changing stickiness, the
overflow cap or how bots push, and each of those changes pile formation and the whole dish, so no clean single-knob
test is left. Report Q1 descriptively: memory must last about 36,000 steps (about 7 lifespans, about twice the
whole-dish mixing time) to keep half the resemblance; the scale is set neither by the mean wait nor by lifespan, and
its cause wasn't isolated. In M4, Q1 becomes a replication of the standard dish's curve on fresh seeds; Q2 and Q3,
both clear in M2, become the main tests.

## Model

All of it research-only, as a subclass of `tierra.Dish` (as the probe is), so `tierra.py`, the page and the parity
check are untouched.

### Cell state

- Each site already holds a count of loose cells and their mean genome (`genome`, five integers). This plan reads
  the genome as **cell state**: speed and turn are the behavioural state; color stays a neutral marker for drift.
  All five traits, mouth and size included, follow the same processes, as carry's do (founders keep Tierra's random
  shapes, so M0's dishes and these are comparable).
- Founding loose cells carry the background state `[0, 128, 128, 128, 0]`, as now.

### Development

- A pile hatches as in Tierra. The new bot's **cell state** is the mean state of the cells it took (`pile_means`).
- Its **behaviour** is that state plus developmental noise of size `mutation` (Tierra's mutation draw). The noise is
  the only new variation in the dish.

### The three transfer processes

| Process | Rate | What it does | Limits |
|---|---|---|---|
| **Memory** | half-life `h` steps | Loose cells' state relaxes toward the background after every scan (DETECT steps), with stochastic rounding (the probe's method) | `h` = ∞: no forgetting |
| **Write-back** | `w`, 0 to 1 | When a bot dies, its released cells carry its cell state moved a fraction `w` toward its behaviour | `w` = 1 with `h` = ∞ is today's carry; `w` = 0 keeps developmental noise out of the cells |
| **Contact** | `k`, 0 to 1 per scan | Cells at sites a bot pushed since the last scan (`toucher`, `touch_step`) move a fraction `k` toward that bot's behaviour | `k` = 0: off |

A fourth arm, **shed-nothing**, releases a dead bot's cells at the background state, so contact is the only route.

### Attribution

- **Builder** (the bot that pushed most of the pile's cells), as Tierra records it.
- **Last toucher**, as Tierra records it, reported beside the builder.
- **Cell source** (Decision B, **dropped in M1**): tracking which bots supplied each site's cells would mean carrying
  per-source weights through the JAX sweep and drift kernels, which remix cells inside the jitted step. That is a
  kernel change, not a run-time cost. In M1's dishes the builder and last-toucher slopes agree closely (0.29 and 0.39,
  0.49 and 0.47 on two carry dishes), so the two recorded attributions are used.

### Measures (per dish)

- **Heritability:** the slope of offspring behaviour on parent behaviour, by builder and by last toucher, for speed
  and turn; color's slope as the neutral reference.
- **Residence time:** mean time a cell spends loose before a pile takes it, from Little's law (mean loose cells
  divided by the rate cells are hatched). M1 checked it against a tracer pulse (see M1 results): the tail is
  moderately heavier than exponential, not dominated by stuck cells, so Little's W is the statistic.
- **Variation:** sd of newborn speed in the second half.
- **Adaptation:** newborn speed shift in the second half against the founders, and the T5 competitive assay
  (descendants against founders in a fresh dish).
- **Sorting against accumulation:** the U2 design (start from one clone, so only new variation can be selected) for
  the arms that adapt.

## Pre-registration (M3, fixed 26 November 2026, before any M4 dish runs)

Written after M2, M2b and M2c, from development seeds 1000–1005 only. Nothing below changes once M4 starts; anything
not listed here is reported as exploratory.

### Design

- **Seeds:** fresh block 1100–1111 (12 seeds), never used before (M0 used 0–5, M1 100–101, M2 1000–1005).
- **Dish:** T2's (100,000 cells, lifespan 4,800, hatch mass 600, hatch cap, mutation 16, 8 founders), carry channel
  under the heredity processes.
- **Background:** founding loose cells `[0, 128, 128, 128, 128]` (color 128, so color is a clean neutral trait);
  clone dishes use the clone's state, as in M2.
- **Every dish saves its birth log** beside its summary.
- **Arms** (192 dishes, about 2.3 hours on 8 workers at M2's measured rate):

| Test | Arms | Steps | Dishes |
|---|---|---|---|
| Q1, memory | half-life 10,000, 20,000, 40,000, 80,000, none | 150,000 | 60 |
| Q2, write-back, clone founders | `w` 0, 0.25, 0.5, 1; no forgetting | 200,000 | 48 |
| Q2, write-back, varied founders | `w` 0, 1; no forgetting | 100,000 | 24 |
| Q3, contact | shed-nothing with `k` 0, 0.01, 0.03, 0.1, 1 | 100,000 | 60 |
| Q4, payoff | no new dishes: the Q2 clone arms (`w` 0.25 never run before) | | |

The competitive assay planned earlier is dropped: in clone dishes the climb already measures accumulation from new
variation directly (U2's primary measure), and an assay would mix in the channel the assay dish runs.

### Measures and the decision rule

- **h:** the slope of offspring speed on the builder's speed, over births with a builder (as in M2). Turn, color and
  the last toucher's slope are reported beside it.
- **Climb:** the slope of mean newborn speed (minus the founders' mean) over the run's tenths, per 100,000 steps.
- **Relative h (Q1):** an arm's mean h divided by the no-forgetting arm's mean h.
- **Half-way point (Q1):** the half-life at which relative h crosses 0.5, interpolated linearly in log half-life
  between the two neighbouring arms.
- **Arm summary:** mean over the 12 seeds ± standard error (sd / √12).
- **A difference between two arms counts** if (mean A − mean B) / √(SE A² + SE B²) ≥ 3, unpaired.
- **"Below x"** means the arm's mean + 3 SE is below x.
- **Missing values:** a dish whose bots all die keeps its h and loses its climb if fewer than 3 tenths have births.
  Such dishes are listed and nothing is rerun.

### Predictions and pass rules

**Q1, memory (a replication, descriptive claim).** M2–M2c found that memory must last about 36,000 steps to keep half
the resemblance, and that neither the mean wait nor lifespan sets that scale.
- **Q1a (pass/fail):** the half-way point falls between 30,000 and 45,000 steps. (M2c's 18 standard dishes give
  36,200; resampling them 12 at a time gives a 95% range of 33,000–41,000.)
- **Q1b (reported):** relative h at each half-life falls inside M2c's resampled 95% range: 0.06–0.12 (10,000),
  0.23–0.31 (20,000), 0.49–0.58 (40,000), 0.70–0.81 (80,000). The count of the 4 that do is reported.
- **Q1c (reported):** h with no forgetting is 0.53–0.61 (M2c: 0.57).
- **The cause of the scale is not tested.** The local-patch reading (parent and offspring built from the same
  lineage's patch of shed cells, which mixes across the dish in about 20,000 steps) stays a hypothesis.

**Q2, write-back.**
- **Q2a (pass/fail, the main claim):** from a clone, the climb with `w` = 1 exceeds the climb with `w` = 0. (M2: 44.3
  against 0.0.)
- **Q2b (pass/fail):** from a clone with `w` = 0, nothing adapts: the climb is below 5 per 100,000 steps and h is
  below 0.08. (M2: climb 0.0, sd 0.4; h 0.01, sd 0.04.)
- **Q2c (pass/fail):** with varied founders and `w` = 0, selection sorts the founders' variation and stops. The climb
  is above 0, and below the `w` = 1 climb. (M2: 7.6 and 51.8.)
- **Q2d (reported):** in the clone arms with `w` > 0, color's h is within 0.05 of speed's: the processes pass every
  trait equally. (M2: 0.53 against 0.54, 0.71 against 0.72.)

**Q3, contact alone (shed-nothing).**
- **Q3a (pass/fail, the main claim):** h at `k` = 1 is above h at `k` = 0. (M2: 0.61 against 0.02.)
- **Q3b (pass/fail):** h at `k` = 0.1 is above h at `k` = 0. (M2: 0.40.)
- **Q3c (pass/fail):** with no contact, shed-nothing has no heredity: h at `k` = 0 is below 0.08. (M2: 0.02, sd 0.04.)
- **Q3d (reported):** the smallest `k` above the control. The prediction is 0.03 or less, and no threshold. (M2 had
  0.03 at 6 seeds; 0.01 stood 2.3 SE above the control, so at 12 seeds it is expected near 3.)

**Q4, the payoff: adaptation from new variation tracks heritability.**
- **Q4a (pass/fail):** in clone dishes, climb is proportional to h. M2's two clone arms with write-back give about
  59 per unit of h (the least-squares slope through the origin: 29.3 at h 0.54, 44.3 at h 0.72). The `w` = 0.25 arm
  has never been run, and its climb falls within ±25% of 59 × its own measured h.
- **Q4b (pass/fail):** the four clone arms' climbs are ordered as their h are (`w` 0 < 0.25 < 0.5 < 1, in mean
  climb).
- **Q4c (reported):** with Q2b, adaptation from new variation is zero below h 0.08. Climb against h is also plotted
  across every M4 arm. Varied-founder arms are expected above the clone line, because they also sort the founders'
  variation.

### What counts as the result

- **Q2a, Q3a and Q4a carry the plan's claims**, in order:
  - without write-back, nothing new is inherited;
  - contact alone can create heredity;
  - adaptation from new variation scales with the heritability that emerges.
- **The other pass/fail rows** are checks on those claims.
- **Q1 is a replication** of a descriptive scale.
- **Reporting:** every row is reported, passed or not, with its value. A failed main claim is reported as the
  result, not rerun.
- **Scope:** this is one 2D dish with one selected trait, and the processes are invented rules with rates. The
  claims are about how graded transfer turns into heredity in this dish, not about heredity arising from nothing.

## M4 results (26 November 2026): every pass/fail row passes

192 dishes on fresh seeds 1100–1111, 8,386 s on 8 workers. Dish summaries are in
`research/runs/tierra-h4-test-20261126/dishes.jsonl`, birth logs in `…/births/`, and every pre-registered row in
`…/test.json` (`analysis/tierra_h4_test.py`). Means ± standard error over 12 seeds. No dish lost its climb.

| Row | Rule | Result | |
|---|---|---|---|
| **Q1a** | half-way point 30,000–45,000 steps | 37,700 | **pass** |
| Q1b | relative h inside M2c's ranges | 0.08, 0.26, 0.52, 0.73: 4 of 4 | reported |
| Q1c | h with no forgetting 0.53–0.61 | 0.544 ± 0.012 | inside |
| **Q2a** | clone climb, `w` 1 > `w` 0 | 44.0 ± 0.5 against 0.26 ± 0.12 (85 SE) | **pass** |
| Q2b | clone, `w` 0: climb < 5, h < 0.08 | climb 0.26 (upper 0.62), h −0.01 (upper 0.01) | **pass** |
| Q2c | varied, `w` 0: climb > 0 and < `w` 1's | 7.7 ± 0.6 (13 SE above 0), against 46.6 | **pass** |
| Q2d | clone: color's h within 0.05 of speed's | `w` 0.25: 0.31 vs 0.35; 0.5: 0.49 vs 0.53; 1: 0.62 vs 0.71 | 2 of 3 |
| **Q3a** | h at `k` 1 > `k` 0 | 0.52 ± 0.02 against −0.01 ± 0.01 (27 SE) | **pass** |
| Q3b | h at `k` 0.1 > `k` 0 | 0.34 ± 0.02 (19 SE) | **pass** |
| Q3c | h at `k` 0 < 0.08 | −0.01 (upper 0.02) | **pass** |
| Q3d | smallest `k` above control ≤ 0.03 | 0.01 (4.3 SE) | as predicted |
| **Q4a** | clone `w` 0.25: climb within ±25% of 59 × h | h 0.354 predicts 20.9; got 20.1 ± 0.2 (96%) | **pass** |
| Q4b | clone climbs ordered as h | 0.3 < 20.1 < 29.3 < 44.0; h −0.01 < 0.35 < 0.53 < 0.71 | **pass** |

All arms:

| Arm | h | Climb |
|---|---|---|
| Q1 half-life 10,000 / 20,000 / 40,000 / 80,000 / none | 0.045 / 0.140 / 0.284 / 0.396 / 0.544 | 7.0 / 15.9 / 26.7 / 35.0 / 46.6 |
| Q2 clone `w` 0 / 0.25 / 0.5 / 1 | −0.01 / 0.35 / 0.53 / 0.71 | 0.3 / 20.1 / 29.3 / 44.0 |
| Q2 varied `w` 0 / 1 | 0.00 / 0.33 | 7.7 / 46.6 |
| Q3 `k` 0 / 0.01 / 0.03 / 0.1 / 1 | −0.01 / 0.06 / 0.17 / 0.34 / 0.52 | 0.7 / 9.2 / 13.7 / 22.2 / 23.4 |

**Reading.**
- **The three claims hold on fresh seeds.**
  - Without write-back, nothing new is inherited: from a clone, h is 0 and nothing climbs.
  - Contact alone creates heredity, with no threshold: the smallest rate tried, `k` 0.01, is already above the
    control.
  - Adaptation from new variation scales with the heritability that emerges. The 25% write-back arm, never run
    before, climbed within 4% of the rate predicted from its measured h alone.
- **Q1 replicates.** Memory must last about 38,000 steps (about 8 lifespans) to keep half the resemblance. That
  is within 5% of development's 36,000, and every point of the curve falls inside its range.
- **The color fix worked where it was aimed.** With background color 128, color's h equals speed's in varied
  dishes (0.55 against 0.54 with no forgetting; in M2, with background color 0, it was 0.52 against 0.57).
- **Q2d failed at full write-back** (0.62 against 0.71), one of its three arms. A likely reason: at `w` 1 speed is
  selected strongly and climbs from 60 toward the middle of its range, while color, which nothing selects, wanders
  near 128. A wider spread of parent values gives a cleaner slope. This is a reading after the fact, not tested.
- **Contact dishes climb less than M2's** at the top rates (23 against 42 at `k` 1), with large seed-to-seed spread
  (± 4.7). No row tested this, and h is close to M2's (0.52 against 0.61). Contact climbs flatten above `k` 0.1,
  while h keeps rising.

## Where it lives

### Site (Decision A)

A new section of the **Biobot Tierra page** (recommended): "Where heredity comes from", with sliders for memory,
write-back and contact beside the dish, and the result curves. Its own docs topic or a section in
`/docs/biobot-tierra`.

A page needs the three processes in the browser twin with exact parity. That means replacing numpy's generator with
the PCG hash for stochastic rounding, and moving memory and contact into the step kernel or the scan in both
implementations. That is M5, only if M4 gives a result worth showing.

### Code layout

```
alife/research/src/alife_research/tierra_heredity.py   # HeredityDish(tierra.Dish): memory, write-back, contact,
                                                         # shed-nothing, provenance, residence tracking
alife/research/analysis/tierra_heritability_probe.py     # M0 (exists)
alife/research/analysis/tierra_h1_model.py               # M1
alife/research/analysis/tierra_h2_maps.py                # M2, M2b, M2c
alife/research/analysis/tierra_h4_test.py                # M4
alife/research/tests/test_tierra_heredity.py
```

## What you see (if M5 runs)

- The dish, with loose cells colored by their state, so a dead bot's cells show as a fading patch of its color.
- Three sliders: how long cells remember, how much the body writes back, how much a push imprints.
- A live readout of heritability (parent against offspring, as a scatter that fills as bots hatch).
- The result: heritability against memory half-life, and climb against heritability in clone dishes.

## Page controls

Seed, cells, the three rates, shed-nothing on or off, speed of play. Share link. Steady visuals only.

## Milestones

Times are **machine run time on this laptop** (Apple M4, 10 cores; JAX on the CPU), from M0's timing: about 4
minutes per 100,000-step dish per worker, 8 workers.

| | Milestone | What runs | Machine time (estimated) | Done when |
|---|---|---|---|---|
| M0 | Literature and probe | Done 26 November 2026 | 22 minutes | **Passed** (see `ideas10.md`) |
| M1 | The model | Tests: with `w` = 1, `h` = ∞, `k` = 0 the dish matches carry birth for birth; with shed-nothing and no contact every pile is at background; decay with stochastic rounding is unbiased; contact and write-back unit checks; material conserved with every process on; Little's-law residence against a tracer pulse on full dishes. Timing | **4 minutes** (8 full dishes) | **Done 26 November 2026** (see M1 results): 10 tests pass; Decision B settled (builder and last toucher); Q1 redesigned |
| M2 | Maps (exploratory). **Done 26 November 2026: GO; Q1 redesigned. M2b (lifespan): not lifespan. M2c (drift): inconclusive, the knob did not change spreading; Q1 reported descriptively** | First a residence screen: lifespan {2,400, 4,800, 9,600} × hatch mass {400, 600, 900}, 2 seeds (18 dishes, about 10 minutes), to pick Q1's settings. Q1: `h` ∈ {2,500, 5,000, 10,000, 20,000, 40,000, 80,000, ∞} × the two chosen settings × 6 seeds (84 dishes). Q2: `w` ∈ {0, 0.5, 1} × 6 seeds, plus clone starts. Q3: shed-nothing, `k` ∈ {0, 0.01, 0.03, 0.1, 0.3, 1} × 6 seeds | **about 1.5 hours** | **Go/no-go:** Q1's curves collapse visibly against `h / residence` better than against `h`, or Q2 or Q3 shows an effect beyond 3 standard errors. If none does, stop and write up M0 and M2 as a negative result |
| M3 | Pre-register | Nothing | none | **Done 26 November 2026:** see Pre-registration |
| M4 | The test | Fresh seeds 1100–1111: 192 dishes as pre-registered (Q1 replication, Q2 clone and varied, Q3 contact; Q4 from the clone arms) | **2.3 hours** (8,386 s) | **Done 26 November 2026: every pass/fail row passes** (see M4 results) |
| M5 | Page (only if M4 is worth showing) | Browser twin of the three processes with the PCG hash; parity; page section; docs | **under 30 minutes** of machine time | Parity passing; section and docs live after the user deploys |
| M5a | Results section (split from M5) | `analysis/tierra_h5_export.py` → `frontend/public/alife/data/tierra-heredity.json`; `components/alife/tierra-heredity.tsx` (test table, clone climb, memory curve, climb against h); a "Where heredity comes from" section on the Tierra page, a paragraph in its conclusion, and docs (results and limits) | none | **Built 26 November 2026**, checked on the dev server; live after the user deploys |

The whole plan is about 5 hours of machine time; coding M1 is the main cost.

## Controls

- **none** (no transfer at all) and **carry** (the copy rule) bracket every map.
- **Color**, a neutral trait, gives the heritability of a trait selection doesn't act on: the transfer processes'
  heritability without selection's help.
- **Clone starts** (U2) separate sorting from accumulation.
- **Background turnover:** report the founding background's share of loose cells over time, since dilution by
  background is one of the things capping heritability early in a run.

## Risks

- **The rules are still rules.** Memory, write-back and contact are invented processes with rates. The claim is that
  heredity is a measured consequence of graded transfer, not that it arises from nothing; the page and docs say so.
- **The answer may be "always weak".** Vasas et al. found compositional inheritance too inaccurate to evolve. If
  every arm stays below about 0.35, that is the result, and a useful one for xenobots; M2's go/no-go allows it.
- **Residence time may be ill-defined.** Cells at the rim may never be hatched; a mean dominated by them would break
  the Q1 collapse for a boring reason. M1 measures the distribution and M3 fixes which statistic to use.
- **Founding background.** 100,000 neutral cells dilute every pile early on. Runs must be long enough for turnover,
  or results reported per tenth of the run.
- **One dish, one trait under selection.** Speed is the only selected trait, and the dish is 2D. Claims stay there.
- **Provenance cost.** Tracking sources per site is host-side Python and may slow the scan. Decision B allows
  dropping it and using the builder only.

## Pending decisions

- **A. Where it lives:** a section of the Biobot Tierra page (recommended), or a page of its own.
- **B. Parent by cell source:** settled in M1: not built (it needs a kernel change); builder and last toucher are
  reported.
- **C. Traits:** speed and turn (recommended; turn is barely selected, so it shows transfer without selection), or
  speed only.
- **D. Contact (Q3):** run it in M2 as planned (recommended), or leave it until Q1 and Q2 are read.

## Open questions

- In the lab, what would each rate correspond to? A candidate mapping for the docs, every row a guess:
  memory, how long a dissociated cell keeps a state (bioelectric, epigenetic, ciliary) while loose; residence, how
  long cells wait in a replication dish before a pile takes them; write-back, whether a bot's activity changes its
  own cells' state; contact, whether being pushed by a bot changes a cell's state.
- Does a structured environment (ideas10 #4) lengthen residence near piles and so raise heritability?
- Would heritability rise if piles drew mainly on one bot's shed cells, for example with a smaller release radius?
