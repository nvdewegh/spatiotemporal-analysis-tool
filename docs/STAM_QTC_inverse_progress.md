# SAMTool QTC and inverse: progress

## Status

| Step | Scope | Status |
|---|---|---|
| 1 | Tested QTC engine (B21, C21) and a basic QTC analysis view | Done, 29 November 2026 (local, not pushed or deployed) |
| 2 and later | As set out in the implementation review | Not started |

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

## Remaining steps

The detailed plan is in the implementation review. Open points that this step makes visible:

1. Reconcile the review's "Discrete, centred observations" formulas with this source port.
2. Add further variants: B22 and C21 with C (speed), and possibly C22.
3. Analyse several pairs or a whole configuration, with summaries of the sequences.
4. Inverse QTC: given a target tuple sequence, explore which trajectories realise it. The prototype provides `seqOK`, `search` and `walk`.
