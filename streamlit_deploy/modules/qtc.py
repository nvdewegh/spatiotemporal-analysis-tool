"""
Qualitative Trajectory Calculus (QTC) for a pair of sampled trajectories k and l (no Streamlit).

Discrete, centred observations, ported from stepVals/seqRel in qtc_explorer (explorer/qtc_explorer.html,
revision a1e7954583c94c9c483c051c80a8942b07965194) and generalised from 8 positions to any length n >= 3.
For an interior step i (1 <= i <= n-2), with dk = k[i+1] - k[i-1], dl = l[i+1] - l[i-1] and u the unit
vector from k[i] to l[i]:

    A = |k[i+1] - l[i]| - |k[i-1] - l[i]|     k towards (-) / away from (+) l's position at step i
    B = |l[i+1] - k[i]| - |l[i-1] - k[i]|     l towards (-) / away from (+) k's position at step i
    D = -(u x dk)                             k moves to the left (-) / right (+) of the line k -> l
    E =  (u x dl)                             l moves to the left (-) / right (+) of the line l -> k

(u x d = u_x d_y - u_y d_x; left/right assume x to the right and y upwards.) The endpoints 0 and n-1 have
no previous or next observation and stay undefined. One symbolisation rule is used everywhere:

    symbol(v, eps) = '+' if v > eps, '-' if v < -eps, '0' if |v| <= eps   (so |v| == eps gives '0')

eps is a stable band in the data's coordinate units: for A and B a change of distance, for D and E a
lateral displacement, both accumulated over the two sampling intervals from step i-1 to i+1.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SOURCE_REPOSITORY = 'https://github.ugent.be/cartogis/qtc_explorer'
SOURCE_REVISION = 'a1e7954583c94c9c483c051c80a8942b07965194'
SOURCE_FILE = 'explorer/qtc_explorer.html (stepVals, seqRel)'

VARIANTS = {'B21': ('A', 'B'), 'C21': ('A', 'B', 'D', 'E')}
VARIANT_LABELS = {'B21': 'QTC-B21: (A, B)', 'C21': 'QTC-C21: (A, B, D, E)'}
COMPONENT_LABELS = {
    'A': 'A: k towards (-) or away from (+) the position of l',
    'B': 'B: l towards (-) or away from (+) the position of k',
    'D': 'D: k to the left (-) or right (+) of the line from k to l',
    'E': 'E: l to the left (-) or right (+) of the line from l to k',
}
MIN_OBSERVATIONS = 3
SPACING_RTOL = 1e-9
COINCIDENT_TOL = 1e-12


def symbol(value, eps):
    """'+', '-' or '0' (|value| <= eps); None for an undefined (NaN) value."""
    if value is None or not np.isfinite(value):
        return None
    return '+' if value > eps else '-' if value < -eps else '0'


def as_text(value):
    """A symbol or tuple, or None when undefined. pandas 3 stores a missing text value as NaN, not None."""
    return value if isinstance(value, str) else None


def text_column(values):
    """An object column that keeps None as None (pandas 3 would otherwise turn it into NaN)."""
    return pd.Series(list(values), dtype=object)


def tuple_text(symbols):
    """('-', '+') -> '(-, +)'; None if any symbol is undefined."""
    symbols = [as_text(s) for s in symbols]
    return None if any(s is None for s in symbols) else '(' + ', '.join(symbols) + ')'


def component_values(K, L, scale=None):
    """
    (n, 4) array of A, B, D, E for positions K, L of shape (n, 2). Rows 0 and n-1 are NaN (centred rule).
    D and E are NaN where k and l coincide at step i (the line k-l is undefined); A and B stay defined.
    """
    K, L = np.asarray(K, float), np.asarray(L, float)
    n = len(K)
    out = np.full((n, 4), np.nan)
    if n < MIN_OBSERVATIONS:
        return out
    k, l = K[1:-1], L[1:-1]
    km, kp, lm, lp = K[:-2], K[2:], L[:-2], L[2:]
    dk, dl = kp - km, lp - lm
    out[1:-1, 0] = np.hypot(*(kp - l).T) - np.hypot(*(km - l).T)
    out[1:-1, 1] = np.hypot(*(lp - k).T) - np.hypot(*(lm - k).T)
    r = l - k
    rn = np.hypot(*r.T)
    if scale is None:     # a slice of a longer trajectory passes the full trajectory's scale (same tolerance)
        scale = coincidence_scale(K, L)
    ok = rn > COINCIDENT_TOL * scale
    u = np.zeros_like(r)
    u[ok] = r[ok] / rn[ok, None]
    cross_k = u[:, 0] * dk[:, 1] - u[:, 1] * dk[:, 0]
    cross_l = u[:, 0] * dl[:, 1] - u[:, 1] * dl[:, 0]
    out[1:-1, 2] = np.where(ok, -cross_k, np.nan)
    out[1:-1, 3] = np.where(ok, cross_l, np.nan)
    return out


def coincidence_scale(K, L):
    return max(1.0, float(np.nanmax(np.abs(np.r_[np.ravel(K), np.ravel(L)]))))


@dataclass
class QTCResult:
    variant: str
    eps_distance: float
    eps_side: float
    tst: np.ndarray
    table: pd.DataFrame          # tst, component values, symbols and tuple per observation
    warnings: list = field(default_factory=list)

    @property
    def components(self):
        return VARIANTS[self.variant]

    @property
    def tuples(self):
        """Tuples at the interior steps, in time order (None where a component is undefined)."""
        return [as_text(v) for v in self.table['tuple'].iloc[1:-1]]

    def sequence_text(self):
        return ' '.join(t if t is not None else '(undefined)' for t in self.tuples)


def _check_eps(eps, name):
    if isinstance(eps, bool) or not isinstance(eps, (int, float, np.floating)) or not np.isfinite(eps) or eps < 0:
        raise ValueError(f'{name} must be a finite number >= 0 (got {eps!r}).')
    return float(eps)


def compute(K, L, variant='B21', eps_distance=0.0, eps_side=None, tst=None):
    """
    QTC for validated, equally spaced, common observations K, L (n x 2). eps_distance applies to A and B,
    eps_side to D and E (defaults to eps_distance). Raises ValueError on invalid input.
    """
    if variant not in VARIANTS:
        raise ValueError(f'Unknown QTC variant {variant!r}; supported: {", ".join(VARIANTS)}.')
    eps_d = _check_eps(eps_distance, 'The distance threshold')
    eps_s = eps_d if eps_side is None else _check_eps(eps_side, 'The side threshold')
    K, L = np.asarray(K, float), np.asarray(L, float)
    if K.ndim != 2 or K.shape[1] != 2 or K.shape != L.shape:
        raise ValueError('K and L must both have shape (n, 2).')
    if len(K) < MIN_OBSERVATIONS:
        raise ValueError(f'At least {MIN_OBSERVATIONS} common observations are needed (got {len(K)}).')
    if not (np.isfinite(K).all() and np.isfinite(L).all()):
        raise ValueError('All coordinates must be finite.')
    tst = np.arange(len(K), dtype=float) if tst is None else np.asarray(tst, float)
    vals = component_values(K, L)
    comps = VARIANTS[variant]
    table = pd.DataFrame({'tst': tst})
    for j, c in enumerate('ABDE'):
        if c in comps:
            table[c] = vals[:, j]
    for c in comps:
        eps = eps_d if c in 'AB' else eps_s
        table[f'q{c}'] = text_column(symbol(v, eps) for v in table[c])
    table['tuple'] = text_column(tuple_text(row) for row in table[[f'q{c}' for c in comps]].itertuples(index=False))
    warnings = []
    if 'D' in comps:
        bad = [t for t in table['tst'].iloc[1:-1][table['D'].iloc[1:-1].isna()]]
        if bad:
            warnings.append('k and l coincide at tst ' + ', '.join(f'{t:g}' for t in bad)
                            + ': the line between them is undefined there, so D and E (and the tuple) are undefined.')
    return QTCResult(variant, eps_d, eps_s, tst, table, warnings)


def prepare_pair(df, config, obj_k, obj_l, start=None, end=None):
    """
    Validated observations of objects k and l in one configuration (columns config_source, obj, tst, x, y).
    Returns (tst, K, L, errors). Nothing is interpolated: both objects must have the same, equally spaced
    timestamps in the window, without duplicates, gaps or non-finite coordinates.
    """
    errors = []
    if obj_k == obj_l:
        return None, None, None, ['Choose two different objects for k and l.']
    sel = df[df['config_source'] == config]
    if start is not None:
        sel = sel[sel['tst'] >= start]
    if end is not None:
        sel = sel[sel['tst'] <= end]
    parts = {}
    for name, obj in (('k', obj_k), ('l', obj_l)):
        p = sel[sel['obj'] == obj][['tst', 'x', 'y']].astype(float).sort_values('tst', kind='stable')
        if p.empty:
            errors.append(f'Object {obj} ({name}) has no observations in this configuration and time window.')
            continue
        if not np.isfinite(p.to_numpy()).all():
            errors.append(f'Object {obj} ({name}) has missing or non-finite timestamps or coordinates.')
        dup = p['tst'][p['tst'].duplicated()].unique()
        if len(dup):
            errors.append(f'Object {obj} ({name}) has more than one observation at tst '
                          + ', '.join(f'{t:g}' for t in dup[:10]) + '.')
        parts[name] = p
    if errors:
        return None, None, None, errors
    tk, tl = parts['k']['tst'].to_numpy(), parts['l']['tst'].to_numpy()
    only_k, only_l = np.setdiff1d(tk, tl), np.setdiff1d(tl, tk)
    if len(only_k) or len(only_l):
        msg = 'k and l are not observed at the same timestamps (no interpolation is done).'
        if len(only_k):
            msg += ' Only k: ' + ', '.join(f'{t:g}' for t in only_k[:10]) + '.'
        if len(only_l):
            msg += ' Only l: ' + ', '.join(f'{t:g}' for t in only_l[:10]) + '.'
        return None, None, None, [msg]
    if len(tk) < MIN_OBSERVATIONS:
        return None, None, None, [f'At least {MIN_OBSERVATIONS} common observations are needed; '
                                  f'this window has {len(tk)}.']
    steps = np.diff(tk)
    dt = float(np.median(steps))
    irregular = ~np.isclose(steps, dt, rtol=SPACING_RTOL, atol=0)
    if irregular.any():
        i = int(np.argmax(irregular))
        return None, None, None, [f'Timestamps are not equally spaced (usual step {dt:g}, but {tk[i]:g} -> '
                                  f'{tk[i + 1]:g}). Gaps are not filled; choose a window without gaps.']
    K = parts['k'][['x', 'y']].to_numpy()
    L = parts['l'][['x', 'y']].to_numpy()
    return tk, K, L, []


# ======================================================================== step 2: all pairs, events, targets
import hashlib
import json
from dataclasses import asdict

FORMULA_VERSION = 'qtc-discrete-centred-v1'
CALCULATION_MODE = 'discrete, centred observations (previous and next sample)'
SYMBOL_RULE = "'+' if value > eps, '-' if value < -eps, '0' if |value| <= eps; undefined values have no symbol"
PAIR_ORDERING = ('objects are sorted by ID (numerically when all IDs are numbers); each unordered pair is '
                 'computed once as (k, l) with k the earlier object; a matrix row is k and a column is l, and '
                 'the entry for (l, k) is the reversed tuple (A <-> B, D <-> E)')
UNDEFINED = 'undefined'
MAX_OBJECTS_PER_CONFIG = 10
MAX_PAIR_OBSERVATIONS = 200_000   # the workload guard: configurations x pairs x timestamps

STATUS_TEXT = {
    'defined': 'defined',
    'endpoint': 'undefined: first or last observation of the pair (centred rule needs a previous and next one)',
    'coincident': 'undefined: k and l coincide, so the line between them (D, E) is undefined',
    'not observed': 'undefined: the pair is not observed at this timestamp',
    'invalid pair': 'undefined: the pair failed validation (see the messages)',
}


class WorkloadError(ValueError):
    pass


def object_order(objects):
    """Stable object identity order: numeric IDs numerically, otherwise as text."""
    objs = list(dict.fromkeys(objects))
    try:
        return sorted(objs, key=float)
    except (TypeError, ValueError):
        return sorted(objs, key=str)


def ordered_pairs(objects):
    o = object_order(objects)
    return [(o[i], o[j]) for i in range(len(o)) for j in range(i + 1, len(o))]


def reverse_tuple(t, variant):
    """Tuple for (l, k) from the tuple for (k, l): A <-> B and D <-> E. None stays None."""
    if t is None:
        return None
    s = t.strip('()').split(', ')
    idx = {'B21': (1, 0), 'C21': (1, 0, 3, 2)}[variant]
    return '(' + ', '.join(s[i] for i in idx) + ')'


def _fmt(v):
    return f'{v:g}' if isinstance(v, (int, float, np.floating, np.integer)) else str(v)


@dataclass
class PairOutcome:
    k: object
    l: object
    result: object = None        # QTCResult, or None when the pair failed validation
    errors: list = field(default_factory=list)

    @property
    def label(self):
        return f'{_fmt(self.k)}–{_fmt(self.l)}'

    def at(self, t):
        """(tuple or None, status, row or None) at timestamp t."""
        if self.result is None:
            return None, 'invalid pair', None
        tab = self.result.table
        hit = np.flatnonzero(np.isclose(tab['tst'].to_numpy(), t, rtol=0, atol=1e-9))
        if not len(hit):
            return None, 'not observed', None
        i = int(hit[0])
        row = tab.iloc[i]
        if i == 0 or i == len(tab) - 1:
            return None, 'endpoint', row
        if as_text(row['tuple']) is None:
            return None, 'coincident', row
        return as_text(row['tuple']), 'defined', row


@dataclass
class ConfigAnalysis:
    config: object
    variant: str
    objects: list
    pairs: list                  # PairOutcome, in pair order
    timestamps: np.ndarray       # every observed timestamp of the selected objects in the window
    dt: float = None             # sampling step (None if it cannot be determined)
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def _memo(self, name, build):
        """A result is never changed after analyse(), so derived tables are computed once per result."""
        if name not in self._cache:
            self._cache[name] = build()
        value = self._cache[name]
        return value.copy() if isinstance(value, (pd.DataFrame, list)) else value

    def valid_timestamps(self):
        return self._memo('valid_timestamps', self._valid_timestamps)

    def _valid_timestamps(self):
        """Timestamps at which at least one pair has a defined tuple."""
        return [t for t in self.timestamps if any(p.at(t)[1] == 'defined' for p in self.pairs)]

    def pair(self, k, l):
        for p in self.pairs:
            if (p.k, p.l) == (k, l):
                return p
        raise KeyError((k, l))

    def matrix_at(self, t):
        m = pd.DataFrame('·', index=[_fmt(o) for o in self.objects], columns=[_fmt(o) for o in self.objects])
        for p in self.pairs:
            tup = p.at(t)[0]
            m.loc[_fmt(p.k), _fmt(p.l)] = tup or UNDEFINED
            m.loc[_fmt(p.l), _fmt(p.k)] = reverse_tuple(tup, self.variant) or UNDEFINED
        m.index.name = 'k \\ l'
        return m

    def matrix_sequence(self):
        return self._memo('matrix_sequence', self._matrix_sequence)

    def _matrix_sequence(self):
        """One row per valid timestamp; one column per ordered pair (k–l); tuples or 'undefined'."""
        rows = [{'tst': t, **{p.label: p.at(t)[0] or UNDEFINED for p in self.pairs}} for t in self.valid_timestamps()]
        return pd.DataFrame(rows, columns=['tst'] + [p.label for p in self.pairs])

    def events(self):
        return self._memo('events', self._events)

    def _events(self):
        """
        Consecutive identical full matrices merged. Support = the sampled timestamps of the run; the exact
        transition time between two events is not inferred (it lies between end_tst and the next start_tst).
        A run is also broken where valid samples are not adjacent on the sampling grid.
        """
        seq = self.matrix_sequence()
        labels = [p.label for p in self.pairs]
        out = []
        for _, row in seq.iterrows():
            key = tuple(row[labels])
            t = float(row['tst'])
            adjacent = bool(out) and self.dt is not None and np.isclose(t - out[-1]['end_tst'], self.dt,
                                                                        rtol=1e-9, atol=1e-12)
            if out and out[-1]['_key'] == key and adjacent:
                out[-1]['end_tst'] = t
                out[-1]['n_observations'] += 1
            else:
                out.append({'_key': key, 'start_tst': t, 'end_tst': t, 'n_observations': 1})
        events = []
        for i, e in enumerate(out):
            nxt = out[i + 1]['start_tst'] if i + 1 < len(out) else None
            events.append({'config': _fmt(self.config), 'event': i + 1, 'start_tst': e['start_tst'],
                           'end_tst': e['end_tst'], 'n_observations': e['n_observations'],
                           'sampled_span': e['end_tst'] - e['start_tst'], 'next_start_tst': nxt,
                           **dict(zip(labels, e['_key']))})
        return pd.DataFrame(events)

    def long_table(self):
        return self._memo('long_table', self._long_table)

    def _long_table(self):
        rows = []
        comps = VARIANTS[self.variant]
        for p in self.pairs:
            for t in self.timestamps:
                tup, status, row = p.at(t)
                if status == 'not observed':
                    continue
                r = {'config': _fmt(self.config), 'tst': float(t), 'k': _fmt(p.k), 'l': _fmt(p.l)}
                for c in comps:
                    r[c] = float(row[c]) if row is not None and np.isfinite(row[c]) else None
                for c in comps:
                    r[f'q{c}'] = as_text(row[f'q{c}']) if row is not None and status == 'defined' else None
                r['tuple'] = tup
                r['status'] = status
                rows.append(r)
        return pd.DataFrame(rows)


def check_workload(df, configs, objects):
    total = 0
    for c in configs:
        sub = df[(df['config_source'] == c) & df['obj'].isin(objects)]
        n_obj = sub['obj'].nunique()
        if n_obj > MAX_OBJECTS_PER_CONFIG:
            raise WorkloadError(f'At most {MAX_OBJECTS_PER_CONFIG} objects per configuration '
                                f'(configuration {_fmt(c)} has {n_obj} selected objects).')
        n_pairs = n_obj * (n_obj - 1) // 2
        total += n_pairs * sub['tst'].nunique()
    if total > MAX_PAIR_OBSERVATIONS:
        raise WorkloadError(f'Too much work: {total:,} pair observations (limit {MAX_PAIR_OBSERVATIONS:,}). '
                            'Select fewer objects, configurations or a shorter time window.')


def analyse(df, configs, objects, variant='B21', eps_distance=0.0, eps_side=None, start=None, end=None):
    """All ordered pairs of the selected objects in each selected configuration. Raises WorkloadError."""
    sel = df[df['config_source'].isin(configs) & df['obj'].isin(objects)]
    if start is not None:
        sel = sel[sel['tst'] >= start]
    if end is not None:
        sel = sel[sel['tst'] <= end]
    check_workload(sel, configs, objects)
    out = []
    for c in configs:
        sub = sel[sel['config_source'] == c]
        objs = object_order(sub['obj'].unique())
        pairs = []
        for k, l in ordered_pairs(objs):
            tst, K, L, errors = prepare_pair(sub, c, k, l)
            if errors:
                pairs.append(PairOutcome(k, l, None, errors))
            else:
                pairs.append(PairOutcome(k, l, compute(K, L, variant, eps_distance, eps_side, tst)))
        ts = np.sort(sub['tst'].astype(float).unique())
        steps = np.diff(ts)
        dt = float(steps.min()) if len(steps) else None
        out.append(ConfigAnalysis(c, variant, objs, pairs, ts, dt))
    return out


# ------------------------------------------------------------------------ metadata and exports
def export_metadata(variant, eps_distance, eps_side, coordinate_unit, time_unit, provenance):
    return {
        'format': 'samtool-qtc', 'formula_version': FORMULA_VERSION, 'calculation_mode': CALCULATION_MODE,
        'variant': variant, 'components': list(VARIANTS[variant]),
        'thresholds': {'eps_distance_AB': eps_distance, 'eps_side_DE': eps_side if variant == 'C21' else None,
                       'unit': f'{coordinate_unit} (accumulated over the two sampling intervals t-1 to t+1)'},
        'symbol_rule': SYMBOL_RULE, 'coordinate_unit': coordinate_unit, 'time_unit': time_unit,
        'pair_ordering': PAIR_ORDERING, 'endpoints': 'undefined (centred rule)',
        'transition_times': 'not inferred: a change lies somewhere between two sampled timestamps',
        'source_code': {'repository': SOURCE_REPOSITORY, 'revision': SOURCE_REVISION, 'file': SOURCE_FILE},
        'provenance': provenance,
    }


def _with_meta(df, meta):
    df = df.copy()
    flat = {'variant': meta['variant'], 'formula_version': meta['formula_version'],
            'eps_distance_AB': meta['thresholds']['eps_distance_AB'],
            'eps_side_DE': meta['thresholds']['eps_side_DE'], 'coordinate_unit': meta['coordinate_unit'],
            'time_unit': meta['time_unit'], 'pair_ordering': 'k = earlier object ID; (l,k) = reversed tuple',
            'dataset': meta['provenance'].get('source'),
            'dataset_fingerprint': meta['provenance'].get('dataset_fingerprint')}
    for k, v in flat.items():
        df[k] = v
    return df


def observations_csv(analyses, meta):
    return _with_meta(pd.concat([a.long_table() for a in analyses], ignore_index=True), meta).to_csv(index=False)


def events_csv(analyses, meta):
    frames = [a.events().melt(id_vars=['config', 'event', 'start_tst', 'end_tst', 'n_observations',
                                       'sampled_span', 'next_start_tst'], var_name='pair', value_name='tuple')
              for a in analyses if len(a.valid_timestamps())]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return _with_meta(df, meta).to_csv(index=False)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


def analysis_json(analyses, meta):
    configs = []
    for a in analyses:
        configs.append({'config': _fmt(a.config), 'objects': [_fmt(o) for o in a.objects],
                        'pairs': [{'k': _fmt(p.k), 'l': _fmt(p.l), 'errors': p.errors} for p in a.pairs],
                        'timestamps': list(a.timestamps), 'sampling_step': a.dt,
                        'observations': a.long_table().to_dict('records'),
                        'events': a.events().to_dict('records') if len(a.valid_timestamps()) else []})
    return json.dumps(_clean({**meta, 'configurations': configs}), indent=2)


# ------------------------------------------------------------------------ immutable target record
@dataclass(frozen=True)
class QTCTarget:
    """
    A QTC description to be reproduced later (inverse QTC). Immutable: every field is a scalar or a tuple.
    observations: per object (in object order) a tuple of (tst, x, y). tuples: per pair, a tuple of
    (tst, tuple text or None) over the pair's observations, with endpoints None. support: per pair, the
    timestamps with a defined tuple.
    """
    dataset_fingerprint: str
    source: str
    config: str
    objects: tuple
    pairs: tuple
    timestamps: tuple
    observations: tuple
    variant: str
    eps_distance: float
    eps_side: object
    coordinate_unit: str
    time_unit: str
    sampling_step: object
    tuples: tuple
    support: tuple
    mode: str = CALCULATION_MODE
    formula_version: str = FORMULA_VERSION

    def to_dict(self):
        return _clean(asdict(self))

    def to_json(self):
        return json.dumps(self.to_dict(), indent=2)

    @property
    def signature(self):
        return hashlib.sha256(self.to_json().encode()).hexdigest()


def make_target(analysis, df, eps_distance, eps_side, coordinate_unit, time_unit, fingerprint, source):
    a = analysis
    sub = df[(df['config_source'] == a.config) & df['obj'].isin(a.objects)]
    sub = sub[sub['tst'].astype(float).isin(a.timestamps)]
    obs = []
    for o in a.objects:
        p = sub[sub['obj'] == o].sort_values('tst')
        obs.append(tuple((float(t), float(x), float(y)) for t, x, y in p[['tst', 'x', 'y']].to_numpy()))
    tuples, support = [], []
    for p in a.pairs:
        if p.result is None:
            tuples.append(())
            support.append(())
            continue
        tab = p.result.table
        seq = tuple((float(t), p.at(t)[0]) for t in tab['tst'])
        tuples.append(seq)
        support.append(tuple(t for t, v in seq if v is not None))
    return QTCTarget(
        dataset_fingerprint=fingerprint, source=str(source), config=_fmt(a.config),
        objects=tuple(_fmt(o) for o in a.objects), pairs=tuple((_fmt(p.k), _fmt(p.l)) for p in a.pairs),
        timestamps=tuple(float(t) for t in a.timestamps), observations=tuple(obs), variant=a.variant,
        eps_distance=float(eps_distance), eps_side=float(eps_side) if a.variant == 'C21' else None,
        coordinate_unit=coordinate_unit, time_unit=time_unit, sampling_step=a.dt,
        tuples=tuple(tuples), support=tuple(support))


# ------------------------------------------------------------------------ overtaking preset
OVERTAKING_LABEL = 'QTC example: overtaking (2 objects, metres, 1 s sampling)'
OVERTAKING_META = {
    'description': ('Object 1 (k) starts 4 m behind object 2 (l), 1 m to the side, and overtakes it: '
                    'k moves at 1.0 m/s, l at 0.5 m/s, both along +x; k passes l at tst 8.'),
    'coordinate_unit': 'm', 'time_unit': 's', 'sampling_interval': 1.0, 'n_observations': 13,
    'objects': {'1': 'k, fast (1.0 m/s), y = 1 m', '2': 'l, slow (0.5 m/s), y = 0 m'},
    'used_for': 'QTC analysis and the later inverse QTC demonstrations',
}


def overtaking_preset():
    """config,tst,obj,x,y: 13 observations at tst 0..12 s (1 s apart), coordinates in metres."""
    t = np.arange(13, dtype=float)
    rows = [(1, ti, 1, 0.0 + 1.0 * ti, 1.0) for ti in t] + [(1, ti, 2, 4.0 + 0.5 * ti, 0.0) for ti in t]
    return pd.DataFrame(rows, columns=['config', 'tst', 'obj', 'x', 'y'])


# ------------------------------------------------------------------------ plain-English explanations
def unit_text(unit):
    return 'coordinate units (unit unknown)' if not unit or unit == 'unknown' else unit


def explain_component(c, value, sym, k, l, eps, unit):
    """One sentence for component c of pair (k, l); sym is the symbol shown (None = undefined)."""
    k, l, u = _fmt(k), _fmt(l), unit_text(unit)
    if sym is None or value is None or not np.isfinite(value):
        return f'{c} is undefined here: no symbol (this is not the neutral 0).'
    who, other = (k, l) if c in 'AD' else (l, k)
    band = f'stable band ±{eps:g} {u}'
    if c in 'AB':
        if sym == '0':
            return (f'{c} = 0: object {who} keeps its distance to the position of object {other} (change '
                    f'{value:+.4g} {u} from the previous to the next sample, within the {band}).')
        verb = 'towards' if sym == '-' else 'away from'
        return (f'{c} = {sym}: object {who} moves {verb} the position of object {other} (distance change '
                f'{value:+.4g} {u} from the previous to the next sample, beyond the {band}).')
    line = f'the line from object {who} to object {other}'
    if sym == '0':
        return (f'{c} = 0: object {who} does not move noticeably sideways relative to {line} (sideways '
                f'displacement {value:+.4g} {u}, within the {band}).')
    side = 'left' if sym == '-' else 'right'
    return (f'{c} = {sym}: object {who} moves to the {side} of {line} (sideways displacement {abs(value):.4g} '
            f'{u} over the previous to the next sample, beyond the {band}; x right, y up).')
