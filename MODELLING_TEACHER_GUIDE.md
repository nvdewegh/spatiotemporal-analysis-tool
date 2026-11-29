# Modelling area: teacher guide

The Modelling area extends SAMTool with three rule-based models: a cellular automaton and two agent-based models. Students generate patterns or movement data from explicit assumptions and then analyse those outputs with the existing analysis tools. A generated pattern is evidence about the implemented model, not proof that the same mechanism explains a real population.

Inverse PDP is not part of this extension. It will receive a separate specification. The forward PDP implementation is unchanged.

## Where it is

Sidebar → **Area → Modelling**. No dataset is needed. Inside: **Cellular automata** and **Agent-based modelling** (→ *Ant foraging*, *Pedestrian corridor*). The learning activities are in the *Learning activities* expander below each model. Each model also has an expander with its entities, environment, rules, what emerges and its assumptions.

## Classroom demonstrations

Each model has a **Load demonstration** button at the top of its settings column. It applies a complete, tested configuration, clears earlier comparisons and batches, and pauses at step 0.

- **Game of Life:**
  1. Choose *Course example: 3 × 5 blinker*, *Glider* or *Gosper glider gun*, then press **Load demonstration**. All three use B3/S23, Moore radius 1, synchronous updates and a bounded grid.
  2. For the blinker, press **Step** twice: (1,1), (1,2), (1,3) → (0,2), (1,2), (2,2) → back again. Then press **Reset**.
  3. For the glider, press **Step** four times (or **Run** 4): the pattern has moved one cell down and one to the right.
- **Ant foraging:** press **Load demonstration** (default layout, 50 ants, seed 1), then **Run** and **Pause**. Use *Inspect one ant* to follow a single ant, and *Compare* to show the runs without pheromone following and with stronger evaporation.
- **Pedestrian corridor:** press **Load demonstration** (mixed counterflow, 80 pedestrians, seed 1), then **Run** and **Pause**. Open *Compare* to set the baseline against the run without a passing-side preference. Present the outcome as partial directional streams, not permanent lanes.

Each model keeps its settings while you visit another model or the Analysis area. Changing a setting during playback pauses the run; press **Initialise** to apply it.

## Course components and their controls

| Course element | Implemented controls |
|---|---|
| **CA: framework** | Grid height and width (1–150); bounded (permanently dead exterior) or toroidal boundary |
| **CA: initial conditions** | Presets, initial live-cell probability and seed (random preset), click-to-toggle cells or *Cell editor* |
| **CA: update sequence** | Synchronous (canonical), sequential row-major, sequential seeded random order |
| **CA: cells** | Fixed square locations with binary states |
| **CA: neighbourhood** | Moore r = 1, von Neumann r = 1, extended Moore r = 2 or 3 |
| **CA: rules** | Birth (B) and survival (S) counts, B3/S23 baseline, validated against the neighbourhood size |
| **MAS: agents** | Ants (ID, position, heading, searching/returning); pedestrians (ID, position, destination direction, movement probability, waiting counter) |
| **MAS: environment** | Ants: nest, two finite food sources, optional wall, pheromone field, nest beacon. Pedestrians: corridor with walls, open ends, optional bottleneck |
| **MAS: rules** | Ants: exploration probability, pheromone following and sensitivity, deposit, diffusion, evaporation. Pedestrians: look-ahead, avoidance, alignment, passing-side preference, movement probability, noise |

## Taken from the course versus chosen for the implementation

**From the course material** (as summarised in the implementation brief; slides 1–18 of the AJ2627 modelling hand-out and syllabus sections 3.1–3.2):
- the six CA components;
- B3/S23;
- the exact 3 × 5 blinker example: (1,1), (1,2), (1,3) → (0,2), (1,2), (2,2) → back again;
- the ideas of parallelism, locality, homogeneity, oscillation, emergence, gliders and glider guns, and the difference between pattern movement and individual movement;
- MAS as agents, environment and rules, with identifiable agents, goals, local autonomous decisions and interaction;
- ant exploration, food, traces and reinforcement;
- pedestrian counterflow and local avoidance;
- the static/dynamic environment convention.

**Chosen for this implementation** (not quotations from the lecture):
- the bounded/toroidal edge conventions and the minimum toroidal size 2r + 1;
- the definitions of the sequential update modes;
- all numerical defaults, which are demonstration settings (ants: 50 ants, exploration 0.1, sensitivity 20, deposit 1, diffusion 0.1, evaporation 0.02, 100 food units per source; pedestrians: 60 × 12 corridor, 80 initial walkers, arrival attempts 1.0 per tick, movement probability 0.9, look-ahead 4, avoidance 1, alignment 1, passing 1, noise 0.05);
- the nest-beacon homing;
- the pedestrian scoring function and conflict rules;
- the mixing index S.

## Model conventions

- **CA:** `grid[row, column]`. Row 0 is the top row, as in the course example. Synchronous updates compute every next state from the previous snapshot into a new buffer. Random sequential: each sweep visits every cell once, in a fresh seeded permutation, and applies each update immediately. Counters (births, deaths, cells changed) compare the state before and after a whole generation or sweep.
- **Ants:**
  - **Space and time:** discrete space (cells) and discrete time (ticks). Actions are the three cells ahead, or turning round. Ants may share cells: the model studies foraging, not crowding.
  - **Searching:** ants never know where food is. Trails come only from returning ants' deposits.
  - **Returning:** ants follow a static nest beacon, i.e. the path distance to the nest around obstacles. It tells them which neighbouring cell is closer to the nest. This is a simplified homing assumption.
  - **Pheromone:** `P ← (1 − d) P + d · mean(P over accessible neighbours)`, then `P ← (1 − e) P`. Walls and edges are not neighbours. Deposits are sensed from the next tick.
  - **Environment convention:** under the course convention the environment is static, because the ants cause its changes. The pheromone field also evaporates and diffuses autonomously.
- **Pedestrians:**
  - **Status:** a simplified grid teaching model, not the social force model of Helbing and Molnár (1995).
  - **Moves:** at most one cell per tick. Diagonal moves count as one step, with the same longitudinal progress as a forward move. Speed classes are movement probabilities.
  - **Conflicts:** everyone decides from the same snapshot. Moving into a cell that is being vacated is not allowed (conservative), so head-on swaps are impossible. Crossing diagonals in a 2 × 2 block are refused. Same-target conflicts are resolved in a seeded random order, and the loser stays.
  - **No lanes built in:** there are no lane centres, lane assignments or global controller.
- **Mixing index:** `S = Σ_rows |n_right − n_left| / Σ_rows (n_right + n_left)`, over a window of sampled ticks and the whole corridor length. It measures directional segregation by row. It depends on the binning, the window and the balance, and it does not count lanes. Small populations give S > 0 by chance.

## Tested demonstration results (empirical, not invariants)

Ant foraging, base layout, defaults, food delivered after 400 ticks:

| Seed | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Pheromone following | 69 | 89 | 73 | 67 |
| No following | 50 | 62 | 55 | 48 |
| Evaporation 0.2 | 54 | 45 | 64 | 60 |

Pedestrian corridor, *Mixed counterflow* preset (ongoing arrivals), S over the last 100 ticks after 400 ticks:

| Seed | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Defaults | 0.46 | 0.34 | 0.45 | 0.43 |
| No passing preference | 0.31 | 0.20 | 0.15 | 0.25 |
| Weak anticipation, no alignment or passing | 0.13 | 0.13 | 0.15 | 0.15 |

These values were measured during implementation. Directional segregation develops from mixed positions with the default settings, but it varies with seed and remains partial: there are streams, not perfect permanent lanes. The *Compare* expanders reproduce these runs for any seed. Bottleneck and denser presets were checked for invariants and gave S ≈ 0.55 and 0.49 (seed 1).

## Data hand-off

*Use this run for analysis* writes `config,tst,obj,x,y` and reads it back through the app's own loader (`utils.load_data`). The analysis views therefore see the same columns as for an upload. The observed dataset is kept, and **Return to observed data** restores it. Results for the previous dataset are cleared. Replicate batches (2–8 runs; config = replicate number) support comparisons across configurations. With *Same initial population*, every replicate starts from the same agents and differs only in its dynamics seed. Pedestrian batches can be limited to agents present at every tick (complete support). Records are never padded or interpolated.

## Limits

| Item | Limit |
|---|---|
| CA grid | 150 × 150 cells; 5 000 updates per run; stored states thinned (halved) beyond 400 |
| Ants | 300 ants, 100 × 100 grid, 3 000 ticks |
| Pedestrians | 400 agents, 120 × 40 corridor, 2 000 ticks |
| Replicate batches | 8 replicates, 400 000 trajectory rows (an estimate is shown before running) |

Simulation histories are kept only in the user's own server session, never in browser storage. Model settings are not saved automatically in the browser; use *Save or load settings*.

## Tests

From `streamlit_deploy/`:

```bash
PYTHONPATH=. python -m pytest tests/test_modelling_engines.py tests/test_modelling_app.py
```
