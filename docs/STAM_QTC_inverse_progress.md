# SAMTool QTC and inverse: progress

## Status

| Step | Scope | Status |
|---|---|---|
| 1 | Tested QTC engine (B21, C21) and a basic QTC analysis view | Done, 29 November 2026 (local, not pushed or deployed) |
| 2 | Complete QTC analysis interface: all pairs, cursor and playback, matrices, events, exports, target record, overtaking example | Done, 29 November 2026 (local, not pushed or deployed) |
| 3 and later | As set out in the implementation review | Not started |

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

## Remaining steps

The detailed plan is in the implementation review. Open points that this step makes visible:

1. Reconcile the review's "Discrete, centred observations" formulas with this source port.
2. Add further variants: B22 and C21 with C (speed), and possibly C22.
3. Inverse QTC: given a target tuple sequence, explore which trajectories realise it. The prototype provides `seqOK`, `search` and `walk`.
