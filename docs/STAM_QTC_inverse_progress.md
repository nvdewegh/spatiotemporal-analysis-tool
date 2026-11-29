# SAMTool QTC and inverse: progress

## Status

| Step | Scope | Status |
|---|---|---|
| 1 | Tested QTC engine (B21, C21) and a basic QTC analysis view | Done, 29 November 2026 (local, not pushed or deployed) |
| 2 | Complete QTC analysis interface: all pairs, cursor and playback, matrices, events, exports, target record, overtaking example | Done, 29 November 2026 (local, not pushed or deployed) |
| 3 | Inverse PDP by local movement and step halving (Modelling area) | Done, 29 November 2026 (local, not pushed or deployed) |
| 4 and later | As set out in the implementation review | Not started |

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
  - **Workload limits:** 20 configurations, 10 objects per configuration (45 pairs) and 100,000 pair observations in total. If a limit is exceeded, the analysis refuses with a message.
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

## Remaining steps

The detailed plan is in the implementation review. Open points that this step makes visible:

1. Reconcile the review's "Discrete, centred observations" formulas with this source port.
2. Add further variants: B22 and C21 with C (speed), and possibly C22.
3. Inverse QTC: given a target tuple sequence (the step 2 `QTCTarget`), explore which trajectories realise it. The prototype provides `seqOK`, `search` and `walk`.
4. Inverse PDP: verify R2, R4 and C4 for inverse search; Hit-and-Run sampling (not implemented in step 3).
