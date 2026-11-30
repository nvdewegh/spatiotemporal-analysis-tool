"""
Inverse QTC for one pair (k, l): generate other trajectories with the same discrete, centred QTC sequence.

Adapted from the combined QTC explorer (qtc_explorer.html, revision a1e7954): stepsOf, seqOK, walk and search.
The calculation itself is never re-implemented here: every symbol comes from modules/qtc (component_values,
symbol, tuple_text), so generation, validation and display share one threshold rule, one undefined/coincident
convention, the target's variant, thresholds, timestamps and pair order.

- walk: a seeded random walk inside the set of trajectory pairs with the target sequence. One free observation
  is jittered at a time (Gaussian, sigma in coordinate units); the proposal is rejected when it leaves the
  bounds or changes any of the steps it affects (stepsOf: j-1, j, j+1). Every generated output is then checked
  against the FULL forward sequence (qtc.compute) before it is accepted.
- search (advanced target editor): bounded stochastic descent on the total violation of an edited target, as
  in the explorer's objective. A result is claimed only after the full forward sequence equals the edited
  target. Budget exhaustion means "no solution found within the budget", not "impossible".

Not used: the B21 polygon generator (constant-relation motion), whose motion family is more restricted.
"""
import hashlib
import json
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from modules import qtc

FORMULA_VERSION = 'qtc-inverse-walk-v1'
MAX_OBSERVATIONS = 400          # per object
MAX_PROPOSALS = 20_000          # per walk (one output)
MAX_OUTPUTS = 50
MAX_SEARCH_ITERATIONS = 200_000


# ------------------------------------------------------------------------ the frozen pair target
@dataclass(frozen=True)
class PairTarget:
    source: str
    source_signature: str
    k: str
    l: str
    timestamps: tuple
    K: tuple                     # ((x, y), ...) of k at each timestamp
    L: tuple
    variant: str
    eps_distance: float
    eps_side: float
    coordinate_unit: str
    time_unit: str
    tuples: tuple                # target tuple per timestamp; None = undefined (endpoints, coincidence)
    mode: str = qtc.CALCULATION_MODE
    formula_version: str = qtc.FORMULA_VERSION

    @property
    def n(self):
        return len(self.timestamps)

    @property
    def K0(self):
        return np.array(self.K, float)

    @property
    def L0(self):
        return np.array(self.L, float)

    @property
    def signature(self):
        return hashlib.sha256(json.dumps(_clean(asdict(self)), sort_keys=True).encode()).hexdigest()

    def edited(self, tuples):
        """A copy with another target sequence (endpoints stay undefined)."""
        tuples = tuple(tuples)
        if len(tuples) != self.n or tuples[0] is not None or tuples[-1] is not None:
            raise ValueError('An edited target keeps the same length and undefined endpoints.')
        d = asdict(self)
        d['tuples'] = tuples
        d['source'] = self.source + ' (edited)'
        return PairTarget(**d)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def forward_tuples(target, K, L):
    """The authority: the full forward QTC sequence (step 1 engine) with the target's settings."""
    res = qtc.compute(K, L, target.variant, target.eps_distance,
                      target.eps_side if target.variant == 'C21' else None, np.array(target.timestamps))
    return tuple(qtc.as_text(v) for v in res.table['tuple'])


def mismatch_steps(target, tuples):
    return [i for i, (a, b) in enumerate(zip(target.tuples, tuples)) if a != b]


def from_qtc_target(qt, k=None, l=None):
    """(PairTarget, errors) from a step 2 QTCTarget; (k, l) must be one of its ordered pairs."""
    if qt.mode != qtc.CALCULATION_MODE or qt.formula_version != qtc.FORMULA_VERSION:
        return None, ['This target was made with another QTC calculation mode or formula version.']
    pairs = list(qt.pairs)
    if not pairs:
        return None, ['The target has no pairs.']
    k, l = (k, l) if k is not None else pairs[0]
    if (k, l) not in pairs:
        return None, [f'({k}, {l}) is not an ordered pair of the target; the pair order is {pairs}.']
    p = pairs.index((k, l))
    seq = qt.tuples[p]
    if not seq:
        return None, [f'Pair {k}–{l} failed validation in the QTC analysis, so it has no sequence.']
    ts = tuple(t for t, _ in seq)
    if len(ts) > MAX_OBSERVATIONS:
        return None, [f'At most {MAX_OBSERVATIONS} observations per object.']
    obs = {o: {t: (x, y) for t, x, y in rows} for o, rows in zip(qt.objects, qt.observations)}
    try:
        K = tuple(obs[k][t] for t in ts)
        L = tuple(obs[l][t] for t in ts)
    except KeyError:
        return None, ['The target observations do not cover the pair timestamps.']
    pt = PairTarget(source=f'QTC target ({qt.source}, configuration {qt.config})', source_signature=qt.signature,
                    k=k, l=l, timestamps=ts, K=K, L=L, variant=qt.variant, eps_distance=qt.eps_distance,
                    eps_side=qt.eps_side if qt.eps_side is not None else 0.0, coordinate_unit=qt.coordinate_unit,
                    time_unit=qt.time_unit, tuples=tuple(v for _, v in seq))
    if forward_tuples(pt, pt.K0, pt.L0) != pt.tuples:
        return None, ['The stored observations do not reproduce the stored sequence with the stored settings.']
    return pt, []


def overtaking_target(variant='C21', eps_distance=0.0, eps_side=0.0):
    """The saved overtaking preset (step 2) as a pair target."""
    df = qtc.overtaking_preset()
    df['config_source'] = df['config'].astype(str)
    a = qtc.analyse(df, ['1'], [1, 2], variant, eps_distance, eps_side)[0]
    meta = qtc.OVERTAKING_META
    qt = qtc.make_target(a, df, eps_distance, eps_side, meta['coordinate_unit'], meta['time_unit'],
                         'preset:overtaking', qtc.OVERTAKING_LABEL)
    pt, errors = from_qtc_target(qt)
    if errors:
        raise ValueError(errors)
    return pt


# ------------------------------------------------------------------------ local checks (stepsOf / seqOK)
def steps_of(j, n):
    """Interior steps whose symbols use observation j (explorer: stepsOf)."""
    return [i for i in (j - 1, j, j + 1) if 1 <= i <= n - 2]


def local_tuples(target, K, L, steps, scale):
    """Tuples at the given interior steps, by the step 1 engine on 3-observation slices."""
    comps = qtc.VARIANTS[target.variant]
    out = {}
    for i in steps:
        v = qtc.component_values(K[i - 1:i + 2], L[i - 1:i + 2], scale=scale)[1]
        vals = dict(zip('ABDE', v))
        syms = [qtc.symbol(vals[c], target.eps_distance if c in 'AB' else target.eps_side) for c in comps]
        out[i] = qtc.tuple_text(syms)
    return out


def seq_ok(target, K, L, steps, scale):
    """True when every given step has its target tuple (explorer: seqOK with margin 0)."""
    got = local_tuples(target, K, L, steps, scale)
    return all(got[i] == target.tuples[i] for i in steps)


# ------------------------------------------------------------------------ settings
@dataclass(frozen=True)
class WalkSettings:
    seed: int = 1
    sigma: float = 0.2                    # proposal standard deviation (coordinate units)
    proposals_per_output: int = 300       # walk length between two outputs
    generation_budget: int = 10           # outputs (walks) per Generate
    bounds: tuple = (-10.0, 10.0, -10.0, 10.0)
    fixed_k: tuple = ()                   # indices of fixed observations of k
    fixed_l: tuple = ()
    fix_endpoints: bool = False
    duplicate_tolerance: float = 1e-6     # max coordinate difference for two outputs to count as the same

    def validate(self, target):
        e = []
        if not (np.isfinite(self.sigma) and self.sigma > 0):
            e.append('The proposal size (sigma) must be > 0.')
        if not 1 <= self.proposals_per_output <= MAX_PROPOSALS:
            e.append(f'Proposals per output: 1 to {MAX_PROPOSALS}.')
        if not 1 <= self.generation_budget <= MAX_OUTPUTS:
            e.append(f'Generation budget: 1 to {MAX_OUTPUTS} outputs.')
        x0, x1, y0, y1 = self.bounds
        if not (np.all(np.isfinite(self.bounds)) and x0 < x1 and y0 < y1):
            e.append('Bounds need xmin < xmax and ymin < ymax.')
        else:
            P = np.r_[target.K0, target.L0]
            if not ((P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)).all():
                e.append('The original observations must lie inside the bounds (the walk starts there).')
        if any(not 0 <= i < target.n for i in self.fixed_k + self.fixed_l):
            e.append('Fixed observations must be indices of the target.')
        if not (self.duplicate_tolerance >= 0):
            e.append('The duplicate tolerance must be >= 0.')
        return e

    def free(self, target):
        """[(object 0/1, index)] of observations the walk may move."""
        fixed = {0: set(self.fixed_k), 1: set(self.fixed_l)}
        if self.fix_endpoints:
            for o in (0, 1):
                fixed[o] |= {0, target.n - 1}
        return [(o, j) for o in (0, 1) for j in range(target.n) if j not in fixed[o]]


def default_settings(target, seed=1):
    """The view's defaults after Freeze target: sigma = 3 % of the span, bounds = data range +- 30 % of the span."""
    P = np.r_[target.K0, target.L0]
    span = max(float(np.ptp(P[:, 0])), float(np.ptp(P[:, 1])), 1.0)
    bounds = (float(P[:, 0].min() - 0.3 * span), float(P[:, 0].max() + 0.3 * span),
              float(P[:, 1].min() - 0.3 * span), float(P[:, 1].max() + 0.3 * span))
    return WalkSettings(seed=seed, sigma=round(0.03 * span, 4), proposals_per_output=300, generation_budget=5,
                        bounds=bounds)


def _inside(p, bounds):
    x0, x1, y0, y1 = bounds
    return x0 <= p[0] <= x1 and y0 <= p[1] <= y1


# ------------------------------------------------------------------------ the walk
class WalkRun:
    """Seeded random walk that keeps the target sequence; collects distinct, fully validated outputs."""

    def __init__(self, target, settings):
        errors = settings.validate(target)
        if errors:
            raise ValueError(errors)
        if forward_tuples(target, target.K0, target.L0) != target.tuples:
            raise ValueError('The original observations do not reproduce the target sequence.')
        self.target, self.settings = target, settings
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.settings.seed)
        self.K, self.L = self.target.K0.copy(), self.target.L0.copy()
        self.outputs = []            # distinct outputs: dicts with K, L, diagnostics
        self.log = []                # one record per generated output (walk)
        self.n_proposals = self.n_accepted = self.n_out_of_bounds = self.n_rejected = 0
        self.n_duplicates = self.n_full_rejections = 0
        self.message = ''

    def _walk(self):
        s, t = self.settings, self.target
        free = s.free(t)
        acc = 0
        if not free:
            return 0
        for _ in range(s.proposals_per_output):
            o, j = free[int(self.rng.integers(len(free)))]
            arr = self.K if o == 0 else self.L
            old = arr[j].copy()
            new = old + s.sigma * self.rng.standard_normal(2)
            self.n_proposals += 1
            if not _inside(new, s.bounds):
                self.n_out_of_bounds += 1
                continue
            arr[j] = new
            scale = qtc.coincidence_scale(self.K, self.L)
            if seq_ok(t, self.K, self.L, steps_of(j, t.n), scale):
                acc += 1
                self.n_accepted += 1
            else:
                arr[j] = old
                self.n_rejected += 1
        return acc

    def is_duplicate(self, K, L):
        tol = self.settings.duplicate_tolerance
        same = lambda A, B: np.max(np.abs(A - B)) <= tol
        if same(K, self.target.K0) and same(L, self.target.L0):
            return 'the original observations'
        for i, out in enumerate(self.outputs, start=1):
            if same(K, out['K']) and same(L, out['L']):
                return f'output {i}'
        return None

    def diagnostics(self, K, L):
        dk = np.hypot(*(K - self.target.K0).T)
        dl = np.hypot(*(L - self.target.L0).T)
        d = np.r_[dk, dl]
        return {'max_displacement': float(d.max()), 'mean_displacement': float(d.mean()),
                'max_displacement_k': float(dk.max()), 'max_displacement_l': float(dl.max()),
                'moved_observations': int((d > self.settings.duplicate_tolerance).sum())}

    def generate(self, n=None):
        """
        Up to n distinct outputs (default: the generation budget), using at most generation_budget walks.
        Each walk continues from the last valid state; its result must pass the full forward validation.
        """
        s, t = self.settings, self.target
        want = s.generation_budget if n is None else int(min(max(n, 1), s.generation_budget))
        new = 0
        for w in range(s.generation_budget):
            if new >= want:
                break
            before = (self.K.copy(), self.L.copy())
            acc = self._walk()
            rec = {'walk': len(self.log) + 1, 'accepted_moves': acc}
            seq = forward_tuples(t, self.K, self.L)
            if seq != t.tuples:                       # never expected: local checks use the same engine
                self.K, self.L = before
                self.n_full_rejections += 1
                rec.update(outcome='rejected by the full forward validation; previous state kept',
                           mismatched_steps=len(mismatch_steps(t, seq)))
                self.log.append(rec)
                continue
            dup = self.is_duplicate(self.K, self.L)
            if dup:
                self.n_duplicates += 1
                rec.update(outcome=f'duplicate of {dup}', mismatched_steps=0)
            else:
                diag = self.diagnostics(self.K, self.L)
                self.outputs.append({'K': self.K.copy(), 'L': self.L.copy(), **diag})
                new += 1
                rec.update(outcome=f'distinct output {len(self.outputs)} (validated: full sequence equal)',
                           mismatched_steps=0, **diag)
            self.log.append(rec)
        self.message = ('No distinct alternative found within the budget.' if new == 0 else
                        f'{new} distinct output(s) generated.')
        return new

    def counts(self):
        return {'proposals': self.n_proposals, 'accepted_moves': self.n_accepted,
                'rejected_symbol_change': self.n_rejected, 'rejected_out_of_bounds': self.n_out_of_bounds,
                'walks': len(self.log), 'distinct_outputs': len(self.outputs), 'duplicates': self.n_duplicates,
                'full_validation_rejections': self.n_full_rejections}

    def log_table(self):
        return pd.DataFrame(self.log)

    # -- exports
    def trajectories(self):
        """config,tst,obj,x,y: config 0 = original, 1..k = distinct outputs."""
        rows = []
        configs = [(self.target.K0, self.target.L0)] + [(o['K'], o['L']) for o in self.outputs]
        for c, (K, L) in enumerate(configs):
            for obj, P in ((self.target.k, K), (self.target.l, L)):
                for t, (x, y) in zip(self.target.timestamps, P):
                    rows.append((c, t, obj, float(x), float(y)))
        return pd.DataFrame(rows, columns=['config', 'tst', 'obj', 'x', 'y'])

    def metadata(self, provenance=None):
        t = self.target
        return _clean({
            'format': 'samtool-qtc-inverse', 'formula_version': FORMULA_VERSION,
            'method': 'seeded random walk preserving the target sequence (explorer walk/stepsOf/seqOK), full '
                      'forward validation of every output',
            'qtc_formula_version': t.formula_version, 'calculation_mode': t.mode, 'variant': t.variant,
            'thresholds': {'eps_distance_AB': t.eps_distance, 'eps_side_DE': t.eps_side if t.variant == 'C21' else None,
                           'unit': f'{t.coordinate_unit} per two sampling intervals'},
            'symbol_rule': qtc.SYMBOL_RULE, 'pair': {'k': t.k, 'l': t.l, 'ordering': qtc.PAIR_ORDERING},
            'timestamps': t.timestamps, 'target_sequence': t.tuples, 'target_signature': t.signature,
            'source': t.source, 'coordinate_unit': t.coordinate_unit, 'time_unit': t.time_unit,
            'settings': asdict(self.settings), 'counts': self.counts(),
            'outputs': [{k: v for k, v in o.items() if k not in ('K', 'L')} for o in self.outputs],
            'trajectory_configs': '0 = original observations; 1..k = distinct generated outputs',
            'provenance': provenance or {},
        })


# ------------------------------------------------------------------------ advanced: violation-reducing search
def _violation(target, K, L, margin):
    """Total hinge violation of the target sequence (explorer: objective). Undefined targets need coincidence."""
    comps = qtc.VARIANTS[target.variant]
    vals = qtc.component_values(K, L)
    f = 0.0
    for i in range(1, target.n - 1):
        want = target.tuples[i]
        if want is None:                     # a coincident (undefined) step needs k and l to coincide
            f += float(np.hypot(*(L[i] - K[i])))
            continue
        syms = want.strip('()').split(', ')
        v = dict(zip('ABDE', vals[i]))
        for c, sym in zip(comps, syms):
            eps = target.eps_distance if c in 'AB' else target.eps_side
            x = v[c]
            if not np.isfinite(x):           # coincident where a symbol is wanted
                f += eps + margin + 1.0
            elif sym == '0':
                f += max(0.0, abs(x) - max(eps - margin, 0.0))
            else:
                sgn = 1 if sym == '+' else -1
                f += max(0.0, eps + margin - sgn * x)
    return f


def search(target, K0, L0, settings, iterations=20_000, margin=None):
    """
    Bounded stochastic descent on the violation of target.tuples (explorer: search). Returns a dict with
    'found' (bool), 'K', 'L', 'violation', 'iterations', 'history' (violation every 500 iterations) and
    'mismatched_steps' of the full forward sequence. A solution is claimed only when the full forward sequence
    equals the target. Not finding one within the budget does not prove that none exists.
    """
    iterations = int(min(max(iterations, 1), MAX_SEARCH_ITERATIONS))
    rng = np.random.default_rng(settings.seed)
    K, L = np.array(K0, float).copy(), np.array(L0, float).copy()
    span = max(float(np.ptp(np.r_[K, L][:, 0])), float(np.ptp(np.r_[K, L][:, 1])), 1e-9)
    margin = min(0.002 * span, target.eps_distance / 4 if target.eps_distance else 0.002 * span) if margin is None else margin
    free = settings.free(target)
    f = _violation(target, K, L, margin)
    sig0 = settings.sigma
    sig = sig0
    history = [(0, f)]
    it = 0
    for it in range(1, iterations + 1):
        if f == 0 or not free:
            break
        if it % 1500 == 0:
            sig = sig * 0.6 if sig > sig0 * 0.06 else sig0      # anneal, then restart the step size
        o, j = free[int(rng.integers(len(free)))]
        arr = K if o == 0 else L
        old = arr[j].copy()
        new = old + sig * rng.standard_normal(2)
        if not _inside(new, settings.bounds):
            continue
        arr[j] = new
        f2 = _violation(target, K, L, margin)
        if f2 <= f:
            f = f2
        else:
            arr[j] = old
        if it % 500 == 0:
            history.append((it, f))
    seq = forward_tuples(target, K, L)
    bad = mismatch_steps(target, seq)
    return {'found': not bad, 'K': K, 'L': L, 'violation': f, 'iterations': it, 'history': history,
            'mismatched_steps': bad, 'sequence': seq}
