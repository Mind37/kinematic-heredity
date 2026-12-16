# ideas10 #2: does a result survive a change of simulator? Heredity in the Replication Arena

Date: 26 November 2026. Status: **Complete (16 December 2026).** M0 found the Arena's Pac-Man advantage was a time-step artifact; Option 1 (crowding limit, fixed step) fixed it on 27 November 2026. A fast C step kernel (`arena_c.c`, 12.2× parallel speedup, exact 1-step parity with JAX) enabled Stage A/A2, Stage B/B2, and pre-registered fresh-seed confirmation in both simulators. The cross-simulator test exposed an upward integer-rounding bias in Tierra's `_remix` that drove Q1/Q2/Q4 of `ideas10-1-plan.md`. With both models fixed, **both simulators agree**: write-back from dying bots alone vanishes (`h ≈ 0`, no climb), while **contact imprinting alone holds strongly in both** (`h = 0.44` in Tierra, `0.23` in Arena).

**Summary.** `ideas10.md` #2 asks which biobot conclusions survive a change of simulator. Its first test case is
the result of `ideas10-1-plan.md`, which passed a pre-registered test in Biobot Tierra:
- heredity emerges by degrees from how much state passes between bodies and cells;
- without write-back nothing new is inherited;
- contact alone creates heredity;
- adaptation from new variation scales with the heritability that emerges.

This plan asks whether those claims hold in the Replication Arena, a second, independently built model of the same
system with different mechanics, or which mechanic decides them.

## Why the Arena, and what differs

The Arena (`/alife/replication`, `frontend/lib/alife/replication`) was built in phase 1. It differs from Tierra in
exactly the places that might matter for heredity:

| | Tierra | Arena |
|---|---|---|
| Cells | counts on a 128 × 128 lattice | separate particles in a continuous dish |
| A cell's state | the **mean** of its site (cells mix by averaging, rounded to integers) | **its own** (no averaging until a pile hatches) |
| Movement of loose cells | drift with stickiness and a packing cap | Brownian motion, soft repulsion, a sticky pull |
| Pushing | each site under a bot moves its cells one dithered step | cells overlapping a body are projected out along its surface |
| Piles | the lattice scan | density grid, connected regions, compactness, 3 s untouched |
| Parent | builder (most pushes) and last toucher | the slot that most recently touched most of the pile's mass |
| Bot death | lifespan, cells released | **none**: cells are used up |

No result is carried across: the heredity processes are added to the Arena's rules, not to Tierra's.

## Prior work (M0 (a))

- **Docking and replication of agent-based models** is established in the social sciences: Axtell et al. 1996,
  Wilensky and Rand 2007, Edmonds and Hales 2003. Reimplementations often find errors, and docked models agree
  distributionally rather than exactly.
- **Nothing comparable was found for biobots or kinematic replication.** The closest particle work is on
  emergent replicators that pass information between generations (autopoietic vesicles, arXiv 2311.10761), and it
  doesn't measure heritability.
- **The angle that's new:** the same pre-registered claim, tested in two independently built simulators of one
  living system, with the mechanics that differ named.

## The port (built in M0)

`alife/research/src/alife_research/arena.py` ports the Arena's rules to JAX for batch runs:
- cells, bots and pile finding follow the browser engine rule for rule (constants and formulas in the module's
  docstring);
- it is not a parity twin, because the browser uses `Math.random` and float32 GPU arithmetic.

Deliberate changes, each needed for this study:
- **Genomes:** bots get speed, turn and a neutral color (0–255), with Tierra's speed mapping (0.57× to 1.43×).
- **Lifespans:** a dying bot releases the cells it was built from over its own disk, so material turns over. The
  browser's bots are immortal.
- **Cell state:** every cell carries a state. A hatching bot's cell state is the mean of the cells it took, and its
  genome is that plus a mutation draw.
- **The processes:** memory, write-back, contact and shed-nothing as in Tierra's study, applied at each pile scan
  (every 0.5 s).
- **Fidelity details:** bots push each other apart simultaneously. Each cell feels at most 12 cells per
  neighbouring bin (see below).

## M0 findings so far

- **Speed:** about 1.8 s of wall time per simulated second at 40,000 cells, with all cores on one dish. That is
  slow: Tierra's research dish runs about 40 lifespans in 4 minutes per worker.
- **Pac-Man apex compression (a finding about the Arena itself).** With a mouth, hundreds of cells (400–700 within
  5 seconds) pile into a 0.01 × 0.01 spot at the apex of each bot's wedge. Spheres never exceed about 16 there.
  - The cause: both faces of the wedge project cells toward the apex. Inside the heap the repulsion from all sides
    cancels, so nothing stops cells overlapping.
  - It is not caused by the port's neighbour cap: caps of 24 and 40 give the same.
  - The browser uses the same rules, so it very likely does the same; still to confirm there. If so, part of the
    Arena's Pac-Man advantage may come from letting cells overlap, which is exactly the kind of modelling choice
    idea #2 is about.

## M0 result (26 November 2026): NO-GO for the heredity test; the Arena's replication depends on its time step

**Hatch rate in the port** (fixed dt 1/60 s, 40,000 or 70,000 cells, immortal bots, 240 s, 2 seeds; births by the
end):

| | Mouth 50° (Pac-Man) | Sphere |
|---|---|---|
| 40,000 cells | 1, 1 | 7, 6 |
| 70,000 cells | 0, 1 | 33, 38 |

This is the opposite of the Arena's claim that Pac-Man parents replicate further.

**The browser, same presets** (run on the dev server in Chrome, one run each):
- spheres: 6 births by 145 s;
- Pac-Man: 3 births by 59 s, 5 by 100 s, generation 2.

The browser's Pac-Man bots visibly carry a bright heap in their mouths, so the apex compression is real there too.

**The cause is the time step.** The browser steps at the frame's real duration, capped at 1/30 s. A slow tab
(this one ran at about half real time) steps at 1/30. Port diagnostics, seed 1, 120 s:

| | Births, dt 1/60 | Births, dt 1/30 | Largest pile at 120 s, dt 1/60 / 1/30 |
|---|---|---|---|
| Pac-Man | 0 | 3 | 8,554 / 3,774 |
| Sphere | 1 | 3 | 1,218 / 958 |

At dt 1/60, every Pac-Man bot keeps its own heap for the whole run. Eight piles above the hatch mass travel in eight
mouths, never left alone, so nothing hatches, while the heap grows past 8,500 cells. At dt 1/30 the bots drop
their heaps as they turn, and the port matches the browser (3 births against the browser's 3–5 in a similar
time).

**Reading.**
- **The Arena's dynamics are not converged in the time step.** Whether a Pac-Man keeps or drops its heap, and so
  whether Pac-Man out-replicates spheres, depends on dt. The browser's dt depends on the viewer's frame rate, so
  the page's headline comparison can come out differently on a fast machine (60 fps, dt 1/60: heaps kept, almost
  no Pac-Man births) and on a slow one.
- The likely mechanism: cells are projected out of the body after each step. A larger step turns the bot further
  per step, so cells in the mouth slip past the wedge's edge instead of being pushed along it.
- **This is a result for idea #2 itself, of the kind it was written to find:** the Arena's best-known claim
  depends on a numerical choice (step size), on top of the modelling choice that lets cells overlap at the apex.
- **Running the heredity test on this model would test a moving target**, so the test is stopped here as planned.
  The port (`alife_research/arena.py`) is kept for the follow-ups below.

**Recommended next steps** (none started):
1. **Fix the Arena page (needs the user's decision, since it changes the live site).** Use a fixed physics step,
   with as many substeps as the frame needs. Choose the step from a convergence check: dt 1/30, 1/60 and 1/120 in
   the port. Then recheck the Pac-Man preset's description against what the converged model does.
2. **Convergence check in the port** (about an hour of machine time): births and heap retention at three time
   steps, 3 seeds, Pac-Man and sphere.
3. **Idea #2 continues with a sounder second model.** Either fix the Arena's step and stop cells overlapping (a
   hard-core repulsion), then rerun this probe; or use a different independent model.

## Convergence check (27 November 2026): the converged Arena has no Pac-Man advantage

The browser-like dish: 40,000 cells and 8 immortal bots of one speed, turning ±0.1–0.4 rad/s as the browser draws
it. Mouth 50° or a sphere; dt 1/30, 1/60 and 1/120 s; seeds 11–13; 150 s. Logs are in
`research/runs/arena-probe/converge.log`. "Carried" is the share of piles over the hatch mass that sit within reach
of a bot, which counts heaps held in a mouth.

| | dt | Births by 150 s (3 seeds) | Largest pile at 150 s | Carried |
|---|---|---|---|---|
| Sphere | 1/30 | 4, 2, 4 | 850–970 | 0.19–0.34 |
| Sphere | 1/60 | 2, 1, 2 | 830–1,160 | 0.28–0.33 |
| Sphere | 1/120 | 0, 4, 7 | 980–1,500 | 0.27 |
| Pac-Man | 1/30 | 1, 2, 3 | 4,250–4,380 | 0.98–0.99 |
| Pac-Man | 1/60 | 0, 0, 0 | 5,660–6,690 | 1.00 |
| Pac-Man | 1/120 | 0, 0, 0 | 5,820–7,040 | 1.00 |

**Reading.**
- **Spheres are converged:** about 2–4 births by 150 s and a quarter of big piles near a bot, at every step, within
  seed noise.
- **Pac-Man converges by dt 1/60, to no replication.** Every bot keeps a heap of 6,000–7,000 cells in its mouth for
  the whole run, and nothing hatches.
  - Only the coarsest step, 1/30 s, lets heaps slip out, giving 1–3 births. That is what a slow browser tab
    produces.
  - Even then Pac-Man doesn't beat spheres.
- **So the Arena's Pac-Man advantage is a numerical artifact.** The browser steps by frame time:
  - at a smooth 60 fps it steps at 1/60, and Pac-Man parents should hardly replicate;
  - on a slow machine (dt capped at 1/30) they replicate about as well as spheres.
  
  The preset text ("C-shaped parents … leave much bigger piles behind, so replication goes further") matches
  neither.
- **The root cause is physical, not numerical.** Cells may overlap without limit at the apex of the wedge, so a
  mouth holds thousands of cells (a heap of 6,000 cells in a body that holds about 600 when it hatches). Real cells
  can't do that. Lab C-shapes carry a limited load and deposit it as they turn. A smaller step only makes the
  projection more faithful to a rule that is itself unphysical.

**Options for the Arena page** (the user's decision: they change the live site):
1. **Model fix (recommended):** stop cells overlapping. Use a hard-core repulsion, or a cap on cells per small area
   that spills the excess. Use a fixed physics step (1/60 s, substepped as frames need), then re-check in the port
   whether Pac-Man out-replicates spheres. If it does, the page's claim stands on a sound model; if not, the preset
   text changes.
2. **Minimum change:** a fixed step of 1/60 s, so every viewer sees the same dish, and preset text rewritten to say
   what that dish shows: C-shaped parents hoard cells in their mouths and rarely leave a pile. That is honest but
   contradicts the lab result.
3. **No change now:** note the dependence in the Arena's docs.

**For idea #2:** a concrete first row of the claim × simulator table. "The C shape replicates further" holds in the
lab, fails in the converged Arena, and only appears there through a coarse time step. It vanishes in Tierra, as
found earlier. In both simulators it depends on how pushing and crowding are modelled.

## Option 1 done (27 November 2026): a crowding limit and a fixed step restore the shape effect

The user chose option 1.
- **The rule (port `pack`, browser `PACK`):** at the start of each step, cells are counted in 0.01-wide squares,
  and the count above 6 is the excess. The excess is blurred (three rounds of a 5-wide box in each direction), and
  every cell in an over-full square moves half a square down the blurred slope, so an over-packed patch spills
  outward at 0.3 per second.
- **Abandoned attempt:** a relaxed one-pass hard core did not work. Inside a heap the pushes cancel, and the worst
  square still held about 1,460 cells.
- **Effect:** the densest square at a Pac-Man's mouth falls from about 1,400 cells to about 45. Pac-Man bots now
  drop their heaps: the share of big piles near a bot is 0.3–0.5, as for spheres, against 1.00 before.

| Births by 150 s (seeds 11–13) | Pac-Man | Spheres |
|---|---|---|
| No limit, dt 1/60 (before) | 0, 0, 0 | 2, 1, 2 |
| Limit applied after the bots, dt 1/30 | 1, 7, 4 | 0, 1, 0 |
| Limit applied after the bots, dt 1/60 | 6, 5, 4 | 1, 0, 1 |
| **Limit first, as the browser runs it, dt 1/60** | **5, 4, 2** | **1, 0, 1** |

The comparison no longer depends on the step. Spheres replicate less than without the limit, because piles can't
be packed beyond what fits.

**Browser** (`frontend/lib/alife/replication`):
- `shaders.ts` adds three shaders: EXCESS, PRESSURE (blur) and SPILL.
- `engine.ts` runs them before each step and uses a fixed step of 1/60 s, with as many substeps per frame as the
  elapsed time times the speed needs (at most 8, so a slow machine runs slower rather than coarser).
- Checked on the dev server in Chrome, one run each, 853 simulated seconds:
  - Pac-Man: 12 hatches, generation 2;
  - spheres: 2 hatches, generation 1;
  - no console errors, and no heaps visible in the mouths.

The preset texts still describe what the dish does, so they are unchanged. The docs (`replication-arena.tsx`) now
describe the fixed step, the crowding limit and this check.

**For idea #2's table:**
- "The C shape replicates further" holds in the lab.
- It holds in the Arena only once cells can't overlap. Before the fix, it appeared only at a coarse time step.
- It vanishes in Tierra.

So it depends on how crowding and pushing are modelled. The heredity test in the fixed Arena is the next decision.

## M0 probe (as planned before the result)

Superseded by "The heredity probe in the fixed Arena" below; kept as the record of the original plan.

1. **Hatch rate:** births per simulated minute at 40,000 and 70,000 cells, mouth 50° against a sphere, with
   immortal bots, as in the browser. Two seeds each, 240 s.
2. **Validation:** the port reproduces the Arena's qualitative claim that Pac-Man parents replicate further than
   spheres.
3. **Turnover:** with a lifespan, does the dish hold a population over many generations?
4. **Feasibility:** at the measured speed, the cost of the four arms the heredity test needs (clone write-back 0
   against 1, contact alone 0 against 1).

**Go** if replication is steady with turnover and one dish of about 20 generations costs under about 2 hours on
one worker. Otherwise first speed up the port (a coarser neighbour grid, fewer cells with a smaller hatch mass) or
stop and report the apex finding.

## The heredity probe in the fixed Arena (proposed, not started)

This replaces the probe above, which was written before the Arena needed fixing. Every dish uses the fixed model:
the crowding limit (`pack` 6) and a fixed step of 1/60 s.

### What it asks

Do the two clearest claims of `ideas10-1-plan.md` hold in a second, independently built simulator?
- **Write-back (Q2a there):** starting from a clone, offspring resemble their parents only if a dying body writes
  its own variation back into its cells. With no write-back, the resemblance is about 0.
- **Contact alone (Q3a there):** when dying bots release blank cells, cells taking on some of the state of the bot
  that pushes them are enough to create resemblance.

The memory claim (Q1) and the payoff (Q4) need many generations, so they wait for M2 if the probe passes.

### Why the answer could differ from Tierra

- **Cells keep their own state.** In Tierra a site's cells share one rounded average. Here each cell keeps its
  state until a pile hatches, and the offspring takes the average of its pile.
- **Cells barely spread on their own.** Diffusion is slow: a loose cell wanders about one bot radius (0.045) in 100
  s. A dead bot's cells stay as a local patch until bots push them around. So resemblance could be higher than in
  Tierra, and memory could matter less.
- **Different parent.** The parent is the bot that most recently touched most of the pile's cells (the Arena's
  vote), not Tierra's builder. That bot may have pushed in cells from many sources.
- **Different hatching rules.** The mouth, compactness and "untouched for 3 s" rules change which cells end up
  in a pile.

### Stage A: a dish that keeps a population (about 1.5 hours)

Bots must die so their cells return. The lifespan and cell supply have to give a steady population with enough
births. Plain carry dish: write-back 1, no memory, no contact. Mouth 50°, not inherited: Pac-Man replicates more,
which gives more births per hour. 600 simulated seconds, 1 seed each.

| Cells | Lifespan 300 s | Lifespan 600 s |
|---|---|---|
| 40,000 | dish | dish |
| 60,000 | dish | dish |

Four dishes, plus the same four with spheres as a fallback in case Pac-Man populations crash. Eight dishes at
about 7.2 s of wall time per simulated second per core (measured) is about 72 minutes on 8 workers.

**Passes if** a setting keeps at least 10 bots alive over the second half of the run, with births in every 100 s,
and its birth rate gives at least 100 parent–offspring pairs in a dish of 2,000 s or less.

### Stage B: the probe (four arms)

Stage A's setting; 4 development seeds per arm (21–24, used nowhere else); the length set by stage A to reach
about 100 pairs per dish.

| Arm | Founders | Heredity | Prediction from Tierra |
|---|---|---|---|
| Clone, write-back 0 | 8 identical bots (speed 60, loose cells at the clone's state) | write-back 0 | h ≈ 0 |
| Clone, write-back 1 | the same | write-back 1 | h well above 0 (Tierra: 0.71) |
| Shed-nothing, contact 0 | random genomes | dying bots release background cells | h ≈ 0 |
| Shed-nothing, contact 1 | random genomes | the same, contact 1 | h above 0 (Tierra: 0.52) |

**Measures** (per dish, pooled over the 4 seeds by mean ± SE):
- h, the slope of offspring speed on the parent's speed, with color's slope beside it as the neutral reference;
- births, bots alive and the parent share (births with a parent vote);
- the climb in speed, reported only, since a probe this short can't test it.

**Readings**, using Tierra's rule that a difference counts at 3 standard errors:
- **Holds:** the write-back 1 arm's h exceeds write-back 0's, and contact 1's exceeds contact 0's.
- **Vanishes:** the difference is under 3 SE.
- **Flips:** the difference is 3 SE or more in the opposite direction.

**Probe go:** both claims hold, or one holds and the other's failure has a cause that can be named (for example, the
parent vote picks the wrong bot). Then M1 (tests) and M2 (maps) follow, as in the milestones below.

### Cost, and the risk that dominates it

Stage B is the cost. At about 7.2 s of wall time per simulated second, a 2,000 s dish takes about 4 hours on one
core. Sixteen dishes on 8 workers is about 8 hours. A longer dish, if births are slower, scales the same way.
Options if stage A shows that's too slow:
- **A step of 1/30 s for research runs.** With the crowding limit, the 1/30 and 1/60 s results agreed in the
  checks, and 1/30 roughly halves the cost. This needs a short check that h agrees at both steps.
- **A smaller dish:** 20,000–30,000 cells with the hatch mass scaled down in proportion. Each step is cheaper and
  the turnover faster, but it is a different dish from the page's.
- **Profiling the port.** The neighbour search runs 9 gathers per cell per step, and nothing has been optimized.

If even these leave stage B above about a night of machine time, the probe stops there. The result to report is
then that the Arena is too slow for heredity statistics on this hardware, and idea #2 moves to another simulator.

## C kernel, Stage A/B, Tierra audit, and fresh-seed confirmation (15–16 December 2026)

### Fast C step kernel (`arena_c.c`) and tests (`test_arena.py`)
- Replaced the JAX CPU step loop in `arena.py` with a compiled C shared library (`arena_c.c` → `libarena.so`,
  `clang -O3 -fno-math-errno`, `backend="c"` default, `backend="jax"` retained as reference): O(N) stable counting
  sort, actual-bin-count neighbor loop, and bounding-circle filter for bot pushing.
- **Verification (`tests/test_arena.py`, 8/8 passing):** with shared Gaussian draws from JAX's PRNG, 1-step positions
  and bot states match JAX to `< 5e-6` float32 tolerance with identical `touch_slot`, `touch_step`, and `overflow`
  counts across `pack = 0/6` and `mouth = 0/50`; 30-step bulk parity holds; determinism, exact mass conservation,
  `shed_nothing`, `writeback = 0`, `hatch_cap`, and `death_scatter` all pass.
- **Measured speed (Apple M4, 8 workers, 40,000 cells, `pack = 6`, `dt = 1/60 s`):** `0.588 s` wall per simulated
  second per worker (**12.2× faster** than JAX's `7.2 s` in parallel). Reproduced Option 1 in 90 s: Pac-Man
  `[11, 5, 8, 2]` births vs. Spheres `[0, 0, 0, 0]` by 150 s.

### Stage A and Stage A2: steady population without self-rehatching
- **Stage A** (`analysis/arena_probe.py --stage a`, `runs/arena-probe-20261215/stage_a.json`, 9.0 min, seed 20):
  60k cells collapsed to 2–3 births (high density threshold + `pack = 6` merges blobs below compactness 0.65); spheres
  had 0 births in all 4 settings; `pacman_c40k_l300` was best (17 births, 4 generations, 7–11 bots) but below the 10-bot
  / 100-pair target. Inspecting its birth log caught dead-bot self-rehatching and mass snowballing (`649 → 1,573`),
  analogous to Tierra T1.
- **Stage A2** (`--stage a2`, `stage_a2.json`, 5.8 min, seed 20): added opt-in `hatch_cap = True` (take at most
  `hatch_mass` nearest cells) and `death_scatter = 2.5` (disperse dying bots' cells to 2.5× `BOT_RADIUS`, below the
  hatch threshold so living bots must sweep them back into piles). Four of 8 settings passed; **`c40k_hm350_l200_sc2.5`**
  (`cells = 40,000`, `hatch_mass = 350`, `life = 200 s`, `death_scatter = 2.5`, `hatch_cap = True`, `pack = 6`,
  `dt = 1/60`) held 17–21 bots (mean 19.1), 64 births in 600 s (37 recycled, max mass 350), projecting ~200 pairs in
  2,000 s.

### Stage B and Stage B2: contact holds, write-back vanishes—and exposes a bug in Tierra
- **Stage B** (`--stage b`, `stage_b.json`, 40.0 min, dev seeds `21–24`, 16 dishes × 2,000 s):
  - **Contact (`contact_1` vs. `contact_0`): HOLDS.** `h_speed = 0.217 ± 0.036` vs. `-0.020 ± 0.013` (`z = 6.17`);
    `h_color = 0.272 ± 0.061`; `h_cell` (pile cell state on parent genome, 2nd half) `= +0.243 ± 0.015` (`z = 16`).
  - **Write-back (`clone_w1` vs. `clone_w0`): VANISHES.** `h_speed = 0.033 ± 0.035` vs. `0.009 ± 0.018` (`z = 0.61`),
    `h_cell = +0.007 ± 0.015`, `climb = -0.9` vs. `-0.9` — even though `clone_w1` injected cell-state variance
    (`c_spd_sd = 4.0` vs. `0.0`) and speed selection was positive in all 16 dishes (`sel_S = +2.75`).
- **Stage B2 diagnostic** (`--stage b2`, `stage_b2.json`, 37.8 min, dev seeds `21–24`, 4,000 s = 20 lifespans):
  - `long_4000s` (n = 4, `sc = 2.5`): `h_2h = +0.012 ± 0.024`, `h_cell = +0.009 ± 0.006`, late speed `59.3`.
  - `local_turn` (n = 2, `turn_scale = 4.0`, `sc = 2.5`): `h_2h = -0.137 ± 0.077`, `h_cell = -0.001 ± 0.002`, late
    speed `61.2`.
  - `tight_death` (n = 2, `sc = 1.0`): `h_2h = +0.186 ± 0.051`, `h_cell = +0.203 ± 0.020`, late speed `62.4`. Splitting
    by parent status showed **100% of `tight_death`'s `h` came from dead bots self-rehatching 0–20 s after death**
    (`h_cell = +0.64`, 44–59 births), while living-parent hatches stayed at `h_cell = 0.00`—producing zero adaptive climb.
- **Tierra audit triggered by Stage B2** (`analysis/tierra_remix_audit.py`, `runs/tierra-remix-audit-20261216/audit.json`,
  9.6 min): inspecting Tierra's saved M4 birth logs revealed that `tierra._remix`'s round-half-up `(weighted + safe // 2) // safe`
  drove an upward ramp in *every* trait—including neutral `color` (`+47.8` in `q1-hNone`, `+36.0` in `q2c-w1.0`)—and
  pooling regression across that 200k-step ramp created spurious `h = 0.71` (`0.02` within 10k-step bins). Replacing
  `_remix` with either round-half-to-even or unbiased stochastic rounding on seeds `1100–1101` collapsed Tierra's
  `q2c-w1.0` and `q1-hNone` to `h ≈ 0.00` and climb `≈ 0`, while `q3-k1.0` (contact) stayed strongly heritable
  (`h_bin10k = 0.35–0.36`).

### Fresh-seed confirmation in both simulators (16 December 2026)

1. **Biobot Tierra, unbiased stochastic `_remix`** (`analysis/tierra_h4_unbiased.py`,
   `runs/tierra-h4-unbiased-20261216/confirm.json`, 40 dishes, 8 fresh seeds `1200–1207`, 39.9 min):
   - Write-back (`q2c-w1.0` vs. `q2c-w0.0`): **VANISHES** (`h_bin10k = +0.006 ± 0.008` vs. `-0.003 ± 0.006`, `z = +0.97`;
     speed climb `+0.9 ± 0.8` vs. `+0.2 ± 0.2`, `z = +0.86`).
   - Contact (`q3-k0.1`, `q3-k1.0` vs. `q3-k0.0`): **HOLDS** (`k = 0.1`: `h_bin10k = +0.229 ± 0.010`, `z = +17.2`,
     color `+0.217`, `z = +14.6`; `k = 1.0`: `h_bin10k = +0.438 ± 0.016`, `z = +24.0`, color `+0.414`, `z = +19.7`).
     Speed climb at `k = 1.0` (`+10.2 ± 6.4`, `z = +1.62`) is not confirmed at 3 SE.

2. **Fixed Replication Arena** (`analysis/arena_probe.py --stage confirm`,
   `runs/arena-probe-20261215/confirm.json`, 32 dishes, 8 fresh seeds `31–38`, 2,000 s, `dt = 1/60`, 88.7 min):
   - Write-back (`clone_w1` vs. `clone_w0`): **VANISHES** (`h_bin200 = -0.029 ± 0.021` vs. `+0.002 ± 0.034`, `z = -0.75`;
     `h_all = -0.007 ± 0.018` vs. `+0.020 ± 0.036`, `z = -0.69`; `h_cell = +0.024 ± 0.018`, `z = +1.28`; climb
     `+0.6 ± 0.6` vs. `+0.8 ± 0.8`, `z = -0.21`).
   - Contact (`contact_1` vs. `contact_0`): **HOLDS** (`h_bin200 = +0.227 ± 0.014` vs. `-0.013 ± 0.017`, **`z = +11.01`**;
     neutral color `h_bin200 = +0.182 ± 0.018` vs. `-0.024 ± 0.016`, **`z = +8.72`**; `h_all = +0.274 ± 0.019`,
     **`z = +11.81`**; `h_cell = +0.233 ± 0.012`, **`z = +19.41`**). Speed climb (`+0.4 ± 3.3`, `z = -0.15`) is not
     confirmed in 2,000 s.

### Claim × Simulator summary (final)

| Claim | Real xenobots | Biobot Tierra (lattice, unbiased `_remix`) | Fixed Replication Arena (particles, `pack = 6`, `dt = 1/60`) |
|---|---|---|---|
| **C-shape (Pac-Man) out-replicates spheres** | Holds (Kriegman et al. 2021) | **Vanishes** | **Holds** (only once crowding limit + fixed step prevent apex overlap) |
| **Write-back from dying bots alone creates heredity** | Unknown | **Vanishes** (`h_bin10k = +0.006 ± 0.008`, `z = +0.97`; climb `+0.9`) | **Vanishes** (`h_bin200 = -0.029 ± 0.021`, `z = -0.75`; climb `+0.6`) |
| **Contact imprinting while sweeping creates heredity** | Unknown | **Holds** (`h_bin10k = +0.438 ± 0.016`, `z = +24.0`; color `+0.414`) | **Holds** (`h_bin200 = +0.227 ± 0.014`, `z = +11.0`; color `+0.182`) |

## Milestones (completed)

| | Milestone | Done when |
|---|---|---|
| M0 | Port, literature, probe | **Done 26–27 Nov 2026:** Arena step/apex artifact found and fixed (Option 1) |
| M1 | C kernel & model checks | **Done 15 Dec 2026:** `arena_c.c` (12.2× parallel speedup), 8/8 parity & invariant tests pass |
| M2 | Population screen & dev probe | **Done 15–16 Dec 2026:** Stage A/A2 (`c40k_hm350_l200_sc2.5`), Stage B/B2, Tierra `_remix` audit |
| M3–M4 | Fresh-seed confirmation (both models) | **Done 16 Dec 2026:** 40 Tierra dishes (`1200–1207`) + 32 Arena dishes (`31–38`); both models agree |
| M5 | Write-up & page update | **Done 16 Dec 2026:** Correction + Claim × Simulator section on `/alife/tierra` and `/docs/biobot-tierra` |
