# QTC, inverse PDP and inverse QTC: teacher guide

The whole demonstration uses one saved dataset, the **overtaking example**:
- object 1 (k) starts 4 m behind object 2 (l) and 1 m to the side;
- k moves at 1.0 m/s and l at 0.5 m/s, both along +x;
- k passes l at tst 8;
- 13 observations, 1 s apart; coordinates in metres.

No upload is needed. Seeds and outcomes below were checked by automated tests and in the browser on 29 November 2026.

## Demonstration: where to click

1. **Forward QTC.** On the start page, press **Or load the QTC overtaking example**. The app opens *Analysis → QTC* (C21, ε = 0), already computed.
   - The *Events* table shows three events: (−, +, −, +) for tst 1–7, (0, 0, −, +) at tst 8, and (+, −, −, +) for tst 9–11.
   - Press **Play** to move the time cursor; the matrix, explanations and timeline follow it.
   - Press **Store configuration Config_1 as QTC target**.
2. **Forward PDP and the course heuristic.** Choose *Area → Modelling → Inverse PDP*.
   - Choose the preset **Overtaking, full episode**, then press **Freeze target**. The *Matrices* section shows the forward PDP: one window over all 13 timestamps.
   - Press **Initialise**, then **Step**. The manual proposal moves 1@2 by (1.5, 0).
     - The candidate (3.5, 1) passes 1@3 in x, so 2 cells differ.
     - The halved step (0.75, 0) gives (2.75, 1): *accepted after 1 halving*.
   - Choose *Compare with: Last rejected candidate* to show the 2 differing cells.
3. **Several alternatives.** Set *Proposal* to *Random (seeded)*, *N* to 30, and press **Run 30** (seed 1): 15 distinct configurations.
   - Many moves fail, because the overtaking data contain **exact ties**: equal y within each object, and some equal x values between the objects. Point out the notes in the history.
4. **Hit-and-Run on the same target.** Set *Method* to *Hit-and-Run*, then press **Sample** (seed 1, 10 samples): 10 distinct samples, each confirmed by the forward PDP.
   - The descriptor table shows 7 x-ties and 24 y-ties removed before sampling.
5. **Inverse QTC.** Choose *Modelling → Inverse QTC*, keep *Overtaking preset* (C21), then press **Freeze target**, **Initialise** and **Generate** (seed 1): 5 distinct outputs.
   - Every output has 0 mismatched steps.
   - Observations 7–9 do not move, because the exact zeros at tst 8 fix them.
   - Optional: open *Smooth playback (visual interpolation only)*.
6. **Analysis of generated data.** In *Inverse PDP* (course heuristic), press **Use for analysis**. Then choose *Analysis Method → PDP Analysis*, set *Window length* to 13 and press **Compute PDP Analysis**.
   - Every distance is 0: the generated configurations are indistinguishable from the original under this PDP.
   - The downloaded CSV (`config,tst,obj,x,y`) can also be uploaded again later.
7. **Restore.** Press **Return to observed data** in the sidebar. Your own uploaded file, if any, comes back.

**Fallback.** If the live app is unavailable, upload one of the precomputed files in `docs/examples/`:
- `overtaking_fallback_course_heuristic.csv`
- `overtaking_fallback_hit_and_run.csv`
- `overtaking_fallback_inverse_qtc.csv`

In each file, config 0 is the original and configs 1–3 are generated with the seeds above. These files are precomputed examples, not live results; a test checks that they still match the app.

## The QTC definition used

**Discrete, centred observations:** each symbol at step i uses the observations at i−1 and i+1, so the first and last timestamps are *undefined*. Undefined is never shown as 0.

| Component | Value | − | + |
|---|---|---|---|
| A | distance of k(i+1) to l(i) minus distance of k(i−1) to l(i) | k moves towards l | k moves away from l |
| B | the same for l, relative to k(i) | l moves towards k | l moves away from k |
| D | sideways displacement of k across the line from k to l | k moves left | k moves right |
| E | sideways displacement of l across the line from l to k | l moves left | l moves right |

- **Variants:** QTC-B21 = (A, B); QTC-C21 = (A, B, D, E).
- **One rule for every component:** `+` if the value > ε, `−` if the value < −ε, `0` if |value| ≤ ε.
- **Two thresholds:** ε for A, B and ε for D, E, both in coordinate units (here metres), over the **two sampling intervals** from t−1 to t+1.
- **Default ε = 0:** a 0 then needs an exact equality.
- **Left and right:** x to the right, y upwards.
- **Pair order:** k is the object with the lower ID. The (l, k) entry is the reversed tuple, with A ↔ B and D ↔ E swapped.

## Course heuristic versus Hit-and-Run (inverse PDP)

| | Course heuristic (default) | Hit-and-Run (separate method) |
|---|---|---|
| Idea | Move one observation or a rigid block; if the matrices change, halve the step in the same direction; keep the previous configuration when the budget runs out | Sample inside the convex region of all x values and all y values that reproduce the target |
| One step changes | one observation or one block | every free coordinate |
| Typical result | stays near the original | spreads through the whole region |
| Exact ties | that direction is blocked and the move is reported | tied coordinates are removed before sampling |
| Output | accepted moves and distinct configurations | samples of one Markov chain (not independent, not claimed to be fully mixed) |
| Validation | every acceptance confirmed by SAMTool's forward PDP | every sample confirmed by SAMTool's forward PDP |

Neither method samples all solutions uniformly. In both, a failure within a budget does not prove that a target is impossible.

## Which settings each method supports

| Setting | Course heuristic | Hit-and-Run | Inverse QTC |
|---|---|---|---|
| Reference system | G2 (x, y) | G2 (x, y) | — |
| Variants | Fundamental, Buffer, Rough, Buffer + Rough | Fundamental, Rough | B21, C21 |
| Windows | any window length | full episode only (window = all timestamps) | — |
| External points | fixed | fixed (anchors) | — |
| Fixed observations | fixed objects (via *Movable objects*) | anchored objects, endpoints | any observations, endpoints |
| Not supported | R2, R4, C4 | Buffer variants, local windows, R2, R4, C4 | more than one pair |

Unsupported combinations are disabled in the app, with an explanation.

## Why qualitative validity is not realistic movement

A generated trajectory reproduces the **target relations** exactly: the same PDP matrices, or the same QTC sequence. Nothing else is constrained except the bounds and fixed observations. Speeds, accelerations, smoothness, collisions and the court or road geometry are not part of the target, so a valid output can zigzag or jump. Inverse QTC with σ = 0.36 m shows this clearly.

Two practical consequences:
- If many valid outputs look implausible, the representation leaves out a distinction that matters. Discuss which extra constraint, or which other descriptor, would capture it.
- Smooth playback draws straight lines between samples for viewing only. QTC is defined at the sampled observations, so the animation is not evidence that the relation holds between them.
