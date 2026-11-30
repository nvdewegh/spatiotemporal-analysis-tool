# SAMTool QTC and inverse: progress

## Status

| Step | Scope | Status |
|---|---|---|
| 1 | Tested QTC engine (B21, C21) and a basic QTC analysis view | Done, 29 November 2026 (local, not pushed or deployed) |
| 2 | Complete QTC analysis interface: all pairs, cursor and playback, matrices, events, exports, target record, overtaking example | Done, 29 November 2026 (local, not pushed or deployed) |
| 3 | Inverse PDP by local movement and step halving (Modelling area) | Done, 29 November 2026 (local, not pushed or deployed) |
| 4 | Inverse QTC for one pair (Modelling area): seeded walk, editor search | Done, 29 November 2026 (local, not pushed or deployed) |
| 5 | Hit-and-Run as a separate inverse PDP method (full-episode G2, Fundamental/Rough) | Done, 29 November 2026 (local, not pushed or deployed) |
| 6 | Integrated teaching workflow verified; teacher guide, classroom seeds, fallback files | Done, 29 November 2026 (local, not pushed or deployed) |

## Source provenance

- **Repository:** https://github.ugent.be/cartogis/qtc_explorer
- **Revision:** `a1e7954583c94c9c483c051c80a8942b07965194`. This was taken from a local download, `qtc_explorer-main.zip`, whose archive comment is this commit ID. The GitHub repository was not accessed directly.
- **File and functions:** `explorer/qtc_explorer.html`, functions `stepVals`, `seqRel` and `sgn`.
- **Source parity:** checked against the source code. The formulas below are line-by-line ports of `stepVals`. The symbol rule is `sgn(v, eps)`. The test `test_matches_source_formula_on_example` checks a hand-computed step.
- **Review document:** the "SAMTool QTC and inverse implementation review" was not found in the workspace when this step was implemented. Its formulas in "Discrete, centred observations" were therefore not compared separately; the implementation follows the source. If the review differs from the source, reconcile the two in step 2.
- **Runtime:** the application does not access GitHub. The engine is self-contained Python and NumPy code.

## Conventions

Two objects **k** and **l** are observed at n ≥ 3 common, equally spaced timestamps. For each interior step i (1 ≤ i ≤ n − 2):

- dk = k[i+1] − k[i−1]
- dl = l[i+1] − l[i−1]
- u = (l[i] − k[i]) / |l[i] − k[i]|
- u × d = u_x d_y − u_y d_x

| Component | Value | − | + |
|---|---|---|---|
| A | \|k[i+1] − l[i]\| − \|k[i−1] − l[i]\| | k moves towards l's position at step i | k moves away from it |
| B | \|l[i+1] − k[i]\| − \|l[i−1] − k[i]\| | l moves towards k's position at step i | l moves away from it |
| D | −(u × dk) | k moves to the left of the line k → l | k moves to the right of it |
| E | u × dl | l moves to the left of the line l → k | l moves to the right of it |

- **Variants:** QTC-B21 = (A, B); QTC-C21 = (A, B, D, E). The prototype's fixed eight observations are generalised to any n ≥ 3.
- **One symbolisation rule** is used for calculation, validation and display:
  - `+` if v > ε
  - `−` if v < −ε
  - `0` if |v| ≤ ε, so a value exactly on the threshold gives `0`.
- **Stable bands:** two thresholds are declared.
  - **ε for A, B** is a change of distance.
  - **ε for D, E** is a sideways displacement.
  - Both are in the data's coordinate units (for example metres) and are accumulated over the two sampling intervals from t − 1 to t + 1. They are not rates per second.
  - The default is 0.
- **Left and right** assume x to the right and y upwards.
- **Endpoints:** under the centred rule the first and last timestamps are undefined, so there are n − 2 tuples.
- **Coincident points:** if k and l coincide at a step, the line between them is undefined. D, E and the tuple are then undefined at that step, and a warning names the timestamps. A and B remain defined.
- **Pair reversal:** swapping k and l exchanges A ↔ B and D ↔ E.
- **Constant-separation translation along the pair line:** this gives (−, +), because k approaches l's position and l moves away from k's position. It does not give one neutral distance symbol.

## Validation (no silent interpolation)

`qtc.prepare_pair` rejects the input, with a message, when:

- k and l are the same object;
- an object has no observations in the configuration and time window;
- a timestamp or coordinate is missing or non-finite;
- an object has more than one observation at a timestamp;
- k and l are not observed at the same timestamps;
- there are fewer than 3 common observations;
- the timestamps are not equally spaced (a gap).

Gaps are never filled. `qtc.compute` also rejects:

- non-finite coordinates;
- mismatched shapes;
- unknown variants;
- negative, non-finite or non-numeric thresholds.

## Implemented scope

- **`streamlit_deploy/modules/qtc.py`** is the engine and is independent of Streamlit. It provides:
  - `component_values`, `symbol`, `compute` (returning a `QTCResult` with a table and a tuple sequence) and `prepare_pair`;
  - the provenance constants.
- **`streamlit_deploy/modules/qtc_ui.py`** is the view, under **Analysis method → QTC**. It:
  - uses the sidebar's configuration and object selections;
  - offers a configuration, object k, object l, a time window, the variant and both thresholds;
  - shows the pair's trajectories on the court, the tuple sequence and a table of component values and symbols;
  - offers a CSV download of that table.
- **`streamlit_deploy/streamlit_visualization.py`:**
  - "QTC" has been added to the main Analysis selector;
  - the old single-symbol distance-change demonstration under *Extra → QTC* has been removed. It used a fixed 0.5 m threshold and its time range was not defined in that view.

Not included: QTC-B22 and C21 with the speed symbol C, QTC-C22 (F), multiple pairs, conceptual neighbourhoods and inverse QTC.

## Tests

From `streamlit_deploy/`:

```bash
PYTHONPATH=. python -m pytest tests/test_qtc.py tests/test_qtc_app.py
```

- **`tests/test_qtc.py` (35 tests).** It covers:
  - approaching, separating and stationary motion;
  - one object moving;
  - constant-separation translation, which gives (−, +);
  - lateral motion to the left and right, and parallel sideways motion;
  - rotation, translation and scale invariance;
  - pair reversal;
  - a hand-computed source formula;
  - lengths 3, 4, 8 and 50, with undefined endpoints;
  - symbol and threshold boundaries, including the separate side threshold;
  - invalid thresholds, variants and shapes;
  - non-finite coordinates;
  - coincident points;
  - the data-frame validations: gaps, mismatched timestamps, duplicates, too few observations, non-finite values, a missing configuration and the same object twice.
- **`tests/test_qtc_app.py` (4 AppTest tests).** It checks that:
  - QTC is a main method and the old demonstration has gone;
  - B21 and C21 give the expected sequences;
  - pair reversal works in the view;
  - the threshold widget works;
  - gap and same-object errors are shown, with no sequence.

## Step 2: complete analysis interface

**Calculation convention:** unchanged from step 1. The formula version `qtc-discrete-centred-v1` is recorded in every export.

### Engine additions (`modules/qtc.py`)

- **Object identity and pair order:**
  - objects are sorted by ID, numerically when all IDs are numbers (so 2 comes before 10);
  - each unordered pair is computed once, as (k, l), with k the earlier object;
  - in a matrix, the row is k and the column is l. The entry (l, k) is the reversed tuple (A ↔ B, D ↔ E), which matches computing (l, k) directly. A test checks this.
- **`analyse`:** analyses every pair of the selected objects in every selected configuration.
  - **Workload limits:** 10 objects per configuration (45 pairs) and 200,000 pair observations in total (configurations × pairs × timestamps); there is no separate limit on the number of configurations. Derived tables (events, matrix sequence, exports) are computed once per result. If a limit is exceeded, the analysis refuses with a message.
  - **Pair validation:** each pair is validated as in step 1. A pair that fails validation is reported, and its matrix entries are `undefined`. The other pairs are still computed.
- **Undefined versus neutral:**
  - `undefined` is never shown as, or merged with, the neutral `0`;
  - each observation has a status: `defined`, `endpoint`, `coincident`, `not observed` or `invalid pair`;
  - in CSV exports undefined values are empty.
- **Valid observations:** these are the timestamps at which at least one pair has a defined tuple. The time cursor and the matrix sequence use only these timestamps.
- **Events:** consecutive identical full matrices are merged into one event. An event:
  - keeps `start_tst`, `end_tst`, `n_observations` and `sampled_span` (end − start);
  - also records `next_start_tst`;
  - does not infer the exact time of a change, which lies somewhere between an event's end and the next event's start;
  - is broken where valid samples are not adjacent on the sampling grid.

  A matrix containing `undefined` entries is a matrix of its own.
- **Exports:**
  - *Observations (CSV)* and *Events (CSV)*: per-row columns for the variant, formula version, both thresholds, coordinate and time units, pair ordering, dataset name and dataset fingerprint;
  - *Everything (JSON)*: the full metadata (calculation mode, symbol rule, source-code provenance and data provenance), plus for each configuration its timestamps, sampling step, observations and events.
- **Units:** units are recorded as given, including `unknown`.
  - Uploads default to `unknown` for both coordinates and time.
  - Modelling runs default to `cell` and `tick`.
  - The example uses `m` and `s`.
  - The user can edit the units in the view.
- **`QTCTarget`:** an immutable record (frozen dataclass of scalars and tuples, hashable) for the inverse interface. It holds:
  - the dataset fingerprint and source;
  - the configuration and the object order;
  - the pairs;
  - all timestamps and the observations as (tst, x, y) per object;
  - the variant, both thresholds and the units;
  - the sampling step;
  - per pair, the tuple at every observation (None at undefined ones) and the support, i.e. the timestamps with a defined tuple;
  - the calculation mode and the formula version.

  `signature` is the SHA-256 hash of its JSON.
- **Overtaking preset:** `overtaking_preset()` and `OVERTAKING_META`. Object 1 (k) starts at (0, 1) and moves at 1.0 m/s; object 2 (l) starts at (4, 0) and moves at 0.5 m/s, both along +x. There are 13 observations, tst 0–12 s, 1 s apart, in metres. k passes l at tst 8. In C21 the events are:
  - (−, +, −, +) for tst 1–7;
  - (0, 0, −, +) at tst 8;
  - (+, −, −, +) for tst 9–11.

### View (`modules/qtc_ui.py`)

- **Compute QTC** stores the result together with a settings signature. The signature covers the dataset fingerprint, configurations, objects, variant, ε for A, B, ε for D, E (C21 only), the time window and both units.
  - If any of these settings changes, the old result is kept but a **Stale result** warning names the changed settings, and the exports and *Store as target* button are disabled until the next computation.
  - Loading another dataset removes the result.
  - A stored target is never changed.
- **Display:** the view shows:
  - the configuration and the selected pair;
  - a time cursor over the valid observations, with **Play/Pause** (a fragment advancing at the chosen interval) and **First**;
  - the static trajectories of all objects, with markers at the cursor (k blue, l red, other objects grey);
  - the QTC matrix at the cursor;
  - plain-English explanations and raw component values for the selected pair, with the raw values of all pairs in an expander;
  - the component and tuple timeline of the selected pair, with ±ε bands and a cursor line;
  - the pair's table and tuple sequence;
  - the matrix sequence;
  - the events;
  - the exports, and *Store configuration … as QTC target*.
- **The example:** *Load overtaking example* appears in the QTC view and on the landing page when no data are loaded. It loads the example through the simulated-dataset mechanism, so the observed data are kept and *Return to observed data* works. It opens QTC with C21 and ε = 0, already computed. The banners say "example", with metres and seconds.

### Tests

- **`tests/test_qtc.py`: 47 tests.** It adds:
  - stable ordering;
  - all pairs and matrix reversal, compared with a direct computation;
  - endpoints treated as undefined, not neutral;
  - invalid pairs;
  - numerical-to-display consistency on random data;
  - event compression on the preset, and events with undefined entries;
  - workload limits;
  - export metadata (CSV and JSON);
  - immutability and completeness of the target;
  - the explanations;
  - the preset.
- **`tests/test_qtc_app.py`: 8 AppTest tests.** They cover:
  - the main-method entry;
  - the example from the landing page, with three events and storing a target;
  - pair selection and the matrix;
  - displayed symbols matching the numbers;
  - the cursor moving the explanations, and Play/Pause;
  - stale marking (ε, units) with disabled exports and target, and B21 ignoring ε for D, E;
  - invalid pairs reported while the other pairs are kept;
  - unknown units for uploads.
- **Interactive check:** done locally in headless Chrome, driven over the DevTools protocol:
  1. password;
  2. landing-page example button;
  3. the view rendered without exceptions, with the matrix, explanations and timeline;
  4. Play moved the cursor from tst 1 to tst 8 in about 5 s.

  Screenshots were inspected. Not checked: other browsers, and Football or Tennis courts with this view.

### Known limitations

- Pairs require identical, equally spaced timestamps for both objects. A pair whose objects are sampled differently is reported as invalid, never resampled.
- The event breaks use the smallest step in a configuration as its sampling step.
- Playback redraws the cursor-linked part (trajectories, matrix, explanations, timeline) every interval. With 10 objects and long series this may be slow.
- The target stores one configuration. Inverse QTC (step 3 and later) will consume it.
- B22, C21 with C, and C22 are still not implemented.

## Step 3: inverse PDP by local movement and step halving

**Sources consulted:**
- the step-3 brief (the seven-step algorithm);
- PDP syllabus AY2627, Chapter 12, in `03Theory/AJ2627/.PDP_authoring_v01/syllabus.md`, sections 12.1–12.9:
  - 12.3 gives the worked example;
  - 12.4 the heuristic;
  - 12.5 warns against assuming the feasible region is a box or that halving always succeeds;
  - 12.7 covers rigid blocks.

**Not consulted:**
- the review document, which is still not in the workspace;
- the modelling slides 20–37. `05Handouts/AJ2627/AY2627_modelling_(3_1_to_3_3)_notes_review_NVdW_v02.pptx` exists but was not opened in this step.

**Where:** Modelling → **Inverse PDP**. The engine is `modules/pdp_inverse.py` (no Streamlit); the view is `modules/pdp_inverse_ui.py`.

### Target (frozen)

`PDPTarget` is a frozen, hashable dataclass. It stores:
- the source, dataset fingerprint and configuration;
- the object order;
- the exact timestamps, i.e. the temporal support;
- the observations as (obj, tst, x, y), in labelled order (tst, then object);
- the window length and variant;
- the Buffer (x, y) and Rough (x, y) values;
- the fixed external points (name, x, y);
- the reference system;
- the coordinate and time units;
- the target x and y matrices of every window, and the row labels of every window;
- the formula version `pdp-inverse-local-halving-v1`.

A target can come from three places:
- **Course example 12.3:** A, B, C at one timestamp, window 1, only B moves.
- **Overtaking:** the QTC preset, window 3.
- **Landmark and buffers:** two objects, 4 timestamps, one fixed external landmark, Buffer + Rough (buffer 0.5 in x and y, rough 0.2), window 2.
- **An existing PDP result:** the settings of the last completed PDP analysis (configuration, objects, time window, window length, buffer, rough and external points), for one chosen configuration and variant. It is refused if that analysis was computed on other data.

Validation rules:
- every object must be observed exactly once at every timestamp;
- coordinates must be finite;
- the window length must be between 1 and the number of timestamps;
- limits: 120 observations, and 80 rows per window matrix.

Nothing is interpolated.

### Supported combinations

- **Supported:** G2 (x, y) with the Fundamental, Buffer, Rough and Buffer + Rough variants, with or without external points.
- **Disabled, with an explanation shown:** R2, R4 and C4. Their descriptors are projections onto reference flows; recomputing them for moved points, and the external descriptor values, has not been verified through the forward pipeline for inverse search.

### Algorithm (`InverseRun`)

1. Start from the last valid configuration. Initially this is the original observations, and their reproduction of the target is checked on Initialise.
2. Select one observation or a rigid block. Selections and proposals are seeded random, or manual for Step. A rigid block is `block_length` consecutive observations of one movable object.
3. Propose a displacement. A random proposal has a uniform direction and length = the proposal size.
4. Recompute the complete forward representation:
   - external points are added and stay fixed;
   - buffer subpoints are regenerated from the moved observations, using `apply_buffer_to_trajectories`, which also buffers external points as the pipeline does;
   - every window and both descriptors are recomputed with `sort_points` and `compute_inequality_matrix`.
5. Accept only if every cell of every target matrix matches. Each acceptance is confirmed by SAMTool's forward evaluator, `_compute_pdp_distance_matrix_uncached`: the distance between the original and the candidate must be 0. A disagreement raises an error rather than accepting.
6. Otherwise halve the *original* displacement in the same direction, d₀/2ʰ for h = 0 … budget, and retry. Attempts outside the bounds are halved too.
7. On exhaustion, keep the previous valid configuration and record the failed move with all its attempts. The last rejected candidate is kept for display.

Cases handled explicitly, with no box assumption and no guarantee that halving succeeds:
- **Exact ties:** with zero Rough, an `=` cell between a selected point (including its buffer subpoints) and a point outside the selection forbids any movement along that descriptor.
  - That component of the proposal is set to 0, with a note naming the tie.
  - If every component is fixed, the move is *blocked* without evaluation.
  - Rigid moves of all tied points together keep the tie.
  - With Rough > 0, an `=` cell is a tolerance band, not a tie.
- **Unchanged outputs:** if a halved displacement no longer changes any coordinate (floating point), the move stops as "failed: halving no longer changes the coordinates".
- **Counts:** the record separates moves, accepted moves, failed moves, attempts and distinct configurations, as the syllabus 12.4 recommends.

### Interface

The view offers:
- the target source and **Freeze target**;
- the move type (single observation or rigid block, with block length);
- movable objects, seed, bounds, proposal size and halving budget;
- the proposal type (random seeded, or manual observation or block with dx, dy);
- **Initialise**, **Step**, **Run N** and **Reset**;
- metrics;
- the original (dashed) and generated (solid) trajectories, with bounds, fixed landmarks and the last rejected candidate;
- the target matrices next to the current configuration or the last rejected candidate, per window and descriptor, with the differing cells;
- the proposal and halving history, one row per attempt.

**Stale settings:** changing any search setting, or freezing another target, shows **Settings changed**. Step, Run, Reset, the exports and the hand-off are then disabled until Initialise. Freezing a target removes the previous run.

**Exports and hand-off:**
- *Generated trajectories (CSV)*: `config,tst,obj,x,y`. Config 0 = the original observations; configs 1..k = the distinct accepted configurations, in order. The original units are kept.
- *Provenance and settings (JSON)*: the target specification and signature, the search settings, the counts, the units and the source.
- *Use for analysis*: reuses the simulated-dataset hand-off. The uploaded dataset is kept and restored with **Return to observed data**, and the banners say "generated by inverse PDP".

### Deterministic teaching example (syllabus 12.3)

Modelling → Inverse PDP → Preset *Course example 12.3* → **Freeze target** → **Initialise** → **Step**. The manual proposal (5, 0) for observation 2@0 is preset.

| Halving | Displacement | Candidate B | Outcome |
|---|---|---|---|
| 0 | (5, 0) | (6, 1) | 2 x-cells differ from the target (B would exceed C) |
| 1 | (2.5, 0) | (3.5, 1) | all target matrices match, confirmed by the forward evaluator |

A and C stay at (0, 0) and (4, 3). *Compare with: Last rejected candidate* shows the 2 differing x-cells of (6, 1).

### Tests

- **`tests/test_pdp_inverse.py`: 26 tests.** They cover:
  - round trip for every preset;
  - agreement with the forward evaluator on random candidates: same accept/reject decision, and the distance equals the summed code differences;
  - target immutability and completeness;
  - the course example;
  - exhausted searches;
  - out-of-bounds halving;
  - unchanged output;
  - exact ties: a component fixed, a blocked move, tied points moved together, and Rough not counted as a tie;
  - rigid blocks: translation, the corresponding single-point move rejected, seeded determinism and reset;
  - buffers: a margin rejecting a move the Fundamental variant accepts, and subpoints regenerated;
  - fixed landmarks constraining and never moving;
  - unsupported systems;
  - target and settings validation;
  - exports;
  - settings identity.
- **`tests/test_pdp_inverse_app.py`: 5 AppTest tests.** They cover:
  - the course example through the interface, including Reset;
  - Run N, and stale settings with disabled buttons, then reinitialising, then a new target clearing the run;
  - a target from a PDP result (Buffer, external point) and the R2 refusal;
  - a PDP result from other data being refused;
  - the hand-off keeping and restoring the observed data.
- **Interactive check:** headless Chrome, driven over the DevTools protocol. Modelling → Inverse PDP → Freeze → Initialise → Step showed "accepted after 1 halving" with no exceptions. The screenshot was inspected: trajectories, matrices with 0 differing cells, and the two-row history.

### Known limitations

- Only G2 is supported. R2, R4 and C4 are disabled until their projection step is verified for inverse search.
- A target holds one configuration and one variant at a time.
- Random proposals have a fixed length. Halving only shortens the move in the same direction; it never changes the direction. The search is local and not a uniform sample of the solution space. Hit-and-Run is not implemented.
- Exact ties are detected from the target matrices. A tie involving a buffered external point is handled like any other point outside the selection.
- Each evaluation rebuilds the pipeline's data frames. Run N is limited to 200 moves and the budget to 30 halvings.
- Motion plausibility (speed, continuity, collisions) is not checked; only the bounds are.

## Step 4: inverse QTC (one pair)

**Where:** Modelling → **Inverse QTC**. The engine is `modules/qtc_inverse.py` (no Streamlit); the view is `modules/qtc_inverse_ui.py`.

**Source:** the explorer's `stepsOf`, `seqOK`, `walk`, `search` and `objective`, from `explorer/qtc_explorer.html` at revision a1e7954. The symbols are never re-implemented: every symbol comes from the step-1 engine (`qtc.component_values`, `qtc.symbol`, `qtc.tuple_text`). Generation, validation and display therefore share:
- one threshold rule;
- one rule for undefined endpoints and coincident points;
- the target's variant, thresholds, timestamps and pair order.

The only engine change: `component_values` takes an optional `scale`. Local three-observation checks then use the full trajectory's tolerance for "k and l coincide", so they agree exactly with the full computation. A test checks this.

The B21 polygon generator is not used; its constant-relation motion family is more restricted.

### Target

`PairTarget` is frozen. It stores:
- the source and the source signature;
- k and l, in the target order;
- the timestamps;
- the K and L observations;
- the variant;
- ε for A, B and ε for D, E;
- the units;
- the target tuple per timestamp: None at the endpoints and at coincident steps;
- the calculation mode and the formula version.

It can come from:
- the overtaking preset (step 2), as C21 or B21, with ε = 0;
- one ordered pair of the QTC target stored in Analysis → QTC.

A target from another calculation mode or formula version is refused, as is one whose observations do not reproduce its stored sequence.

### Walk (generation)

- **Settings (`WalkSettings`):** seed; proposal size σ, in coordinate units; proposals per output (the proposal budget, up to 20,000); generation budget (walks per Generate, up to 50); bounds; fixed observations of k and l; fixed endpoints; duplicate tolerance.
- **Moves:** one free observation j is jittered at a time. The move is rejected if it leaves the bounds, or if any step in `stepsOf(j)` = {j−1, j, j+1} would get a different tuple than the target. Walks continue from the last valid state.
- **Validation:** every output is checked against the full forward sequence (`qtc.compute`) before it is accepted. A failure, which never occurs in the tests, restores the previous state and is counted.
- **Duplicates:** an output within the duplicate tolerance (maximum coordinate difference) of the original or of an earlier output is a duplicate. If a Generate produces no new output, the view says **"No distinct alternative found within the budget."**
- **Diagnostics:** for each output, the maximum and mean displacement (overall, for k and for l) and the number of moved observations. Counts: proposals, accepted moves, rejections (symbol change, out of bounds), walks, distinct outputs, duplicates and full-validation rejections.
- **Exact zeros:** with ε = 0, a `0` symbol requires an exact zero. In the overtaking preset the (0, 0, −, +) step at tst 8 therefore locks observations 7, 8 and 9 of both objects, and the walk moves the rest.

### Advanced target editor

- Edit the tuple of any interior step. All tuples of the variant can be chosen and, for C21, "undefined (k and l coincide)". The endpoints stay undefined.
- **Search:** a bounded stochastic descent on the explorer's hinge violation, with a margin of min(0.002 · span, ε/4) and annealing. A coincident target step adds the distance between k and l. Fixed observations and bounds are respected.
- A solution is claimed only when the full forward sequence equals the edited target.
- If the budget is exhausted, the view reports the remaining violation and the steps that still differ, and says that this does not prove the target is impossible.
- A found result can be exported as CSV and JSON.

### Interface

The view shows:
- the target, and its sequence;
- the settings;
- **Initialise**, **Generate** and **Reset**;
- metrics;
- a selector for the original or any output, with the original (dashed) and generated (solid) trajectories;
- a table of target against current symbols, with the mismatch count;
- the displacement diagnostics;
- the generation log;
- *Smooth playback*: a Plotly animation with linear interpolation. Its caption says it is a visual aid only and not evidence of continuous-time QTC validity;
- the exports, the hand-off and the editor.

**Stale settings:** a changed setting or target shows **Settings changed**, and Generate, Reset, the exports and the hand-off are disabled until Initialise.

**Exports and hand-off:**
- CSV `config,tst,obj,x,y`: config 0 = the original, 1..k = the distinct outputs. Units are kept.
- JSON: the target sequence, the variant, the thresholds, the pair order, the counts and the diagnostics.
- *Use for analysis*: the simulated-dataset hand-off, with a banner saying "generated by inverse QTC". **Return to observed data** restores the upload.

### Demonstration route

1. Modelling → **Inverse QTC**.
2. Keep *Overtaking preset* (C21) and press **Freeze target**.
3. Press **Initialise**, then **Generate**: 5 distinct outputs (seed 1), all with 0 mismatched steps.
4. Use *Show* to step through the outputs.
5. Fix every observation, press **Initialise** and **Generate** again: "No distinct alternative found within the budget", with 5 duplicates.
6. Advanced editor: step 8 → (+, −, −, +), then **Search**: solved after 61 iterations and confirmed by the full forward sequence.
7. Advanced editor: step 4 → "undefined (k and l coincide)", then **Search**: not found within the budget, and the view says this does not prove impossibility.

### Tests

- **`tests/test_qtc_inverse.py`: 16 tests.** They cover:
  - the target record;
  - a pair from a multi-object target, with the explicit order enforced;
  - 5 distinct outputs, each validated by the full forward sequence, within bounds and pairwise different;
  - reproducibility per seed, and reset;
  - observations locked by the exact zeros;
  - fixed observations and endpoints;
  - duplicates and "no distinct alternative", including a walk that cannot accept any move;
  - duplicates of an earlier output;
  - bounds;
  - local checks equal to the full forward sequence (200 random cases);
  - settings validation;
  - an edited target solved and confirmed;
  - an unsolved coincidence target, where the budget is exhausted;
  - an impossible edit with everything fixed;
  - endpoint rules for edits;
  - exports.
- **`tests/test_qtc_inverse_app.py`: 4 AppTest tests.** They cover:
  - the preset route, Generate and the symbol table;
  - fixed observations, stale settings, "No distinct alternative" and the disabled hand-off;
  - the editor, found and unsolved;
  - a stored QTC target from Analysis → QTC, with pair selection, unknown units, the hand-off and restoring the observed data.
- **Interactive check:** headless Chrome showed the preset route with 5 distinct outputs, 0 mismatched steps and no exceptions. The screenshot was inspected.

### Known limitations

- Only two objects (one pair) are handled.
- The walk is a local Markov chain from the original. Outputs are compatible examples, not a uniform sample of all solutions, and successive outputs are correlated.
- Exact-zero and coincident steps (ε = 0) lock their observations. An edited coincidence target is practically unreachable by random search.
- Motion plausibility (speed, smoothness) is not constrained, apart from bounds and fixed observations.
- Playback is linear interpolation for display only.

## Step 5: Hit-and-Run inverse PDP (separate method)

**Where:** Modelling → Inverse PDP → *Method*. **Course heuristic** stays the default; **Hit-and-Run (adapted from pdp-lib; separate method)** is the alternative. The engine is `modules/pdp_hitandrun.py` (no Streamlit); the interface is in `modules/pdp_inverse_ui.py`.

### Source provenance

- **Repository:** https://github.ugent.be/raromero/pdp-lib, revision `d7ee1c8cb13d9d971ee59736a6c721f17a39fb08` (HEAD of `main` on 29 November 2026).
- **Files:** `src/pdp_lib/inverse.py` (`sample_pdp`, `_constraints`, `_hit_and_run`) and `tests/test_inverse_pdp.py`.
- **Access:** cloned once into a temporary folder for reading and for running its tests. SAMTool does not import or download it at runtime.
- **Licence:** **no licence file at that revision.** The code is adapted with attribution; reuse should be confirmed with the author.
- **Upstream tests:** `tests/test_inverse_pdp.py` passes against the upstream code (5 passed).
- **Review document:** still not available, so its compatibility findings were not read. The conventions below were checked directly against both code bases.

### Adapters

- **Sign:** `library_sign = samtool_code − 1` under identical indexing. SAMTool: 0 = row < column, 1 = equal within Rough, 2 = row > column. Library: −1 / 0 / +1 for v_i − v_j < −tol, |·| ≤ tol, > tol. The tie boundary |d| = tol is equal in both conventions, which a test checks.
- **Order:** SAMTool uses time-major order (tst, then object, from `sort_points`); the library uses object-major order (object, then tst). They are mapped through observation identities (object, tst, observation or external). `to_library` and `to_samtool` permute both matrix axes with the same permutation and round-trip exactly.
- **Descriptors:** x and y are sampled separately, since G2 descriptors have independent constraints, and then combined per observation identity.
- **Validation:** every combined candidate is validated by SAMTool's forward PDP. All matrix cells must match and `_compute_pdp_distance_matrix_uncached` must give distance 0. A failed candidate is rejected and counted.

### Constraints, implied equalities and the freeze case

- **Constraint graph:** every relation of one descriptor is a difference constraint.
  - Strict relations require a difference ≥ tol + margin; the margin is a recorded setting, 1e-6 by default.
  - Equal relations require |difference| ≤ tol.
  - Bounds and anchors are constraints against a fixed origin.
- **Feasibility:** all-pairs shortest paths in this graph give a negative cycle when no configuration exists.
- **Implied equalities:** i and j are tied (constant difference) when D[i, j] + D[j, i] = 0. This holds for **any** tolerance; the library only collapses exact ties when tol = 0.
  - Tied coordinates, and coordinates tied to the origin (implied fixed), are removed before sampling. Hit-and-Run runs in the remaining free dimensions.
  - The feasible start is the midpoint of the maximal and minimal solutions. The original is used when it satisfies the margin.
- **Freeze case:** tol 1, target from [0, 1, 2, 4], anchors z0 = 0 and z2 = 2.
  - Upstream: all 8 samples were exactly [0, 1, 2, 4] (reproduced at d7ee1c8).
  - Here: z1 = 1 is detected as implied-fixed and z3 is sampled on (3, 8]. 12 of 12 samples are distinct.
- **No counting of repeats:** repeated or unchanged outputs (the original, or an earlier sample) are reported as duplicates and never counted. If none are distinct, the view says **No distinct alternative found**.
- **Infeasibility diagnosis:** the cause is attributed by relaxing one thing at a time:
  - anchors removed;
  - very wide bounds;
  - margin 1e-12.

  The view then reports either that bounds, anchors or the margin cause it ("the target itself is feasible without them"), or that the target itself is infeasible.

### Supported combinations

- **Enabled:** G2 (x, y), Fundamental or Rough, **full episode** (window = all timestamps), no buffers. External points are fixed anchors.
- **Disabled, with an explanation:**
  - Buffer and Buffer + Rough: SAMTool's margin points with their own roles are not pdp-lib's widened-tolerance buffer, and no translation is attempted.
  - Local windows: overlapping window matrices are not yet sampled jointly.
  - R2, R4 and C4: geometrically coupled projections are never sampled independently.

### Interface

The view offers:
- seed, samples, burn-in, thinning and strictness margin;
- bounds;
- anchored objects and fixed endpoints;
- a counter of requested, distinct, duplicate and rejected samples;
- a per-descriptor report: coordinates, anchored, implied fixed, implied ties removed, free dimensions, zero-width chords and the library round trip;
- the trajectories of each sample;
- a table per sample: differing cells, forward distance, maximum and mean displacement, and outcome;
- the exports (CSV `config,tst,obj,x,y`, and JSON with the source revision, settings, reports and units) and the hand-off (uploaded data kept).

The caption says that samples are successive Markov-chain states after burn-in and thinning, not independent or fully mixed. Changed settings mark the result stale and disable the exports and the hand-off.

New preset: **Two walkers, full episode, Rough (both methods)**. Two objects, 4 timestamps, window 4, Rough 0.3 m, G2.

### Comparison on the same supported target

Preset *Two walkers, full episode, Rough*, bounds (−1, 4) × (−1, 4), seed 1:

| | Course heuristic (40 moves, proposal 0.5, budget 10) | Hit-and-Run (40 samples, burn-in 500, thinning 10) |
|---|---|---|
| Distinct configurations | 40 (40 accepted moves, 143 attempts) | 40 (0 duplicates, 0 rejected) |
| Forward distance to the target | 0 for all | 0 for all |
| Mean of the maximum displacement | 0.71 m | 1.22 m |
| Observations moved relative to the original | 6.9 of 8 on average | 8 of 8 |
| Time | 0.2 s | 0.2 s |

Both reproduce the target exactly. The heuristic changes one observation per move and stays nearer the original. Hit-and-Run moves every free coordinate per step, inside the full convex region. Neither is claimed to be a uniform sample of the solution space.

### Tests

- **Upstream:** `tests/test_inverse_pdp.py` at d7ee1c8: 5 passed (run in a temporary folder).
- **`tests/test_pdp_hitandrun.py`: 15 tests.** They cover:
  - sign = code − 1, and the tie boundary;
  - the time-major to object-major permutation of both axes, with a round trip;
  - the freeze case;
  - exact ties collapsed;
  - infeasible systems;
  - two upstream tests adapted (rough samples distinct and reproducing; fixed coordinates exact);
  - supported and disabled combinations;
  - every sample validated through SAMTool, reproducibility per seed;
  - unchanged outputs never counted;
  - anchors and external landmarks fixed;
  - infeasibility attributed to bounds or margin;
  - unsupported runs;
  - both methods on the same target.
- **`tests/test_pdp_inverse_app.py`: +2 tests (7 in total).** They cover:
  - the method is separate (course heuristic by default);
  - disabled for local windows, sampling, stale settings, and "No distinct alternative" when everything is anchored;
  - the hand-off with source provenance, and restoring the observed data.
- **Interactive check:** headless Chrome on Modelling → Inverse PDP → Freeze (course example) → Hit-and-Run → Sample showed 10 distinct samples, all with forward distance 0, and no exceptions. The screenshot was inspected.

### Known limitations

- Only full-episode targets are supported. Local windows, buffers and R/C need jointly coupled constraints that are not implemented.
- Implied-equality detection is exact for difference constraints with a numerical tolerance of 1e-9 times the coordinate scale. Floyd–Warshall is O(n³) per descriptor (n ≤ 120 observations plus external points).
- The samples are correlated Markov-chain states. No mixing diagnostics are computed.

## Step 6: integrated teaching workflow

### Changes

- **New inverse PDP preset *Overtaking, full episode*.** The saved overtaking data with window 13, Fundamental, G2. Both inverse PDP methods support it. Its manual proposal, 1@2 by (1.5, 0), shows a rejection followed by a successful halving. This lets one dataset carry the whole demonstration; the window-3 preset was not supported by Hit-and-Run.
- **`qtc_inverse.default_settings(target)`.** The inverse QTC defaults after *Freeze target* (σ = 3 % of the span, bounds = data range ± 30 % of the span) are now one function, shared by the view and the classroom example.
- **`modules/classroom_example.py`.** Holds the classroom seeds and rebuilds the precomputed fallback files `docs/examples/overtaking_fallback_{course_heuristic,hit_and_run,inverse_qtc}.csv`. Each file is uploadable (`config,tst,obj,x,y`): config 0 is the original, configs 1–3 are generated.
- **Inverse PDP introduction.** It now names both methods and says that PDP validity does not imply realistic movement.
- **Documentation.**
  - `docs/QTC_INVERSE_TEACHER_GUIDE.md` (new): where to click, the QTC definition and thresholds, the course heuristic versus Hit-and-Run, supported settings, and why qualitative validity is not realistic movement.
  - `START_HERE.md`: QTC for every pair, the two inverse model families, and the classroom example.

**Note on forward PDP:** *PDP Analysis* compares configurations, so it needs at least two; the saved preset has one. Forward PDP of the preset is therefore shown as the target matrices in Inverse PDP. After the hand-off, PDP Analysis across the original (config 0) and the generated configurations gives distance 0 for every pair, which is a useful verification.

### Verified classroom example (seeds and outcomes)

| Step | Settings | Outcome |
|---|---|---|
| QTC analysis | C21, ε = 0 | 3 events: (−, +, −, +) tst 1–7, (0, 0, −, +) tst 8, (+, −, −, +) tst 9–11 |
| Course heuristic, manual Step | 1@2 by (1.5, 0), budget 10 | (3.5, 1): 2 x-cells differ; (2.75, 1) accepted after 1 halving |
| Course heuristic, Run 30 | seed 1, proposal 1.5, bounds (−2, 14) × (−3, 4) | 15 distinct configurations (many moves blocked by exact ties) |
| Hit-and-Run | seed 1, 10 samples, burn-in 500, thinning 10, margin 1e-6 | 10 distinct samples, 0 rejected; 7 x-ties and 24 y-ties removed; 19 + 2 free dimensions |
| Inverse QTC | seed 1, σ 0.36 m, 300 proposals per output, 5 outputs | 5 distinct outputs, 0 mismatched steps, 0 full-validation rejections |
| PDP Analysis of the hand-off | window 13, Fundamental | every distance 0 |

### Tests (automated)

**`tests/test_teaching_workflow.py`: 4 AppTest and numerical tests.**
- **Full classroom sequence, without an uploaded file:**
  - the example from the landing page;
  - QTC events, Play/Pause, storing the QTC target;
  - inverse PDP with the full-episode preset: rejection, halving, the last-rejected-candidate view with 2 differing cells, Run 30;
  - Hit-and-Run, 10 samples;
  - inverse QTC, 5 outputs with 0 mismatches, the live defaults equal to the classroom example;
  - the hand-off, then PDP Analysis with window 13: every distance 0.
- **Export, reload and restore:**
  - an uploaded dataset;
  - inverse QTC outputs exported and handed off, with units in metres;
  - **Return to observed data** restoring the upload;
  - the exported CSV uploaded in a new session and analysed with QTC: every configuration has the target sequence.
- **Fallback files:** they match the seeded methods, and every configuration has forward PDP distance 0 or the target QTC sequence.
- **Classroom seeds:** stable.

**Existing regression tests:** the full suite was run (results below). It covers CA, the agent models, PDP analysis, QTC, both inverse PDP methods and inverse QTC.

### Manual inspection (browser, not automated)

Headless Chrome on a local copy of the app, driven over the DevTools protocol, with screenshots inspected:
1. password;
2. *Or load the QTC overtaking example*: the QTC view with matrix, explanations and timeline;
3. Modelling → Inverse PDP → preset *Overtaking, full episode* (chosen from the dropdown) → Freeze → Initialise → Step: "accepted after 1 halving". The trajectory plot marks the rejected candidate with a red ×, and *Last rejected candidate* shows 2 differing cells in the 26 × 26 x-matrix;
4. Hit-and-Run → Sample: 10 distinct samples.

No exceptions occurred. Inverse QTC and the QTC playback were inspected in the browser in steps 2 and 4.

**Not inspected manually:** other browsers, phone widths, Football or Tennis courts in these views, and the deployed app.

### Remaining limitations

- The forward *PDP Analysis* view needs at least two configurations, so the single-configuration preset is shown there only after the hand-off.
- The 26 × 26 matrices of the full-episode preset are dense on small screens.
- The method limits of steps 3–5 still apply: Hit-and-Run handles full-episode G2 Fundamental or Rough only; inverse QTC handles one pair; R/C targets are not supported by the inverse methods.
- The review document and the modelling slides 20–37 were not consulted.
- pdp-lib reuse terms are unconfirmed (no licence file at d7ee1c8).

## Remaining steps

The detailed plan is in the implementation review. Open points that this step makes visible:

1. Reconcile the review's "Discrete, centred observations" formulas with this source port.
2. Add further variants: B22 and C21 with C (speed), and possibly C22.
3. Inverse QTC for more than two objects (all pairs of a configuration).
4. Inverse PDP: verify R2, R4 and C4 for inverse search; Hit-and-Run for local windows, buffers and R/C (joint constraints).
5. Confirm the reuse terms of pdp-lib (no licence file at d7ee1c8).
