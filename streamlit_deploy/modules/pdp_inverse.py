"""
Inverse PDP by local movement and step halving (course Chapter 12; no Streamlit).

A target is the complete forward PDP specification of one configuration: labelled observation order,
exact temporal support, window length, variant, Buffer and Rough values, fixed external points and the
reference system, together with the target inequality matrices of every window. The search:

1. starts from the last valid configuration (initially the original observations);
2. selects one indexed observation or a rigid block (consecutive observations of one object);
3. proposes a displacement;
4. recomputes the complete declared forward PDP representation (externals added, buffer subpoints
   regenerated from the moved observations, all windows and descriptors);
5. accepts only if every target matrix matches exactly;
6. otherwise halves the ORIGINAL displacement in the same direction and retries, within a finite budget;
7. on exhaustion keeps the previous valid configuration and records the failed move.

Authority: every acceptance is confirmed by SAMTool's forward evaluator
(pdp_analysis._compute_pdp_distance_matrix_uncached, distance 0 between the original and the candidate
configuration). Rejections use the same building blocks (add_external_points_to_data,
apply_buffer_to_trajectories, sort_points, compute_inequality_matrix); tests check that both agree.

No assumption is made that the feasible region is a box or that halving reaches it: a move may fail,
an exact tie can forbid any movement along a descriptor, and a displacement can become too small to
change a coordinate at all. Each of these outcomes is recorded explicitly.
"""
import hashlib
import json
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from modules import pdp_analysis as pdp

FORMULA_VERSION = 'pdp-inverse-local-halving-v1'
DESCRIPTORS = ('x', 'y')
VARIANTS = ('fundamental', 'buffer', 'rough', 'buffer_rough')
VARIANT_LABELS = {'fundamental': 'Fundamental', 'buffer': 'Buffer', 'rough': 'Rough', 'buffer_rough': 'Buffer + Rough'}
SUPPORTED_SYSTEMS = ('G2',)
UNSUPPORTED_REASON = {
    'R2': ('R2 descriptors are projections onto straight reference flows that are rebuilt from the dataset. '
           'The inverse search has not been verified against that projection step (moved points would need '
           'their descriptor columns recomputed and external points their descriptor values), so it is '
           'disabled. Use G2 (x, y).'),
    'R4': ('R4 uses four projection descriptors on reference flows; this combination has not been verified '
           'through the forward pipeline for inverse search, so it is disabled. Use G2 (x, y).'),
    'C4': ('C4 uses curved (polyline) projections, under which even a rigid translation can change the '
           'internal order; this combination has not been verified through the forward pipeline for inverse '
           'search, so it is disabled. Use G2 (x, y).'),
}
MAX_OBSERVATIONS = 120          # indexed observations (objects x timestamps)
MAX_WINDOW_POINTS = 80          # matrix size per window, including buffer subpoints and external points
MAX_BUDGET = 30
MAX_RUN = 200
MAX_SNAPSHOTS = 200
REL = {0: '<', 1: '=', 2: '>'}


def supported(reference_system, variant):
    """(ok, reason) for a combination; only verified combinations are allowed."""
    if reference_system not in SUPPORTED_SYSTEMS:
        return False, UNSUPPORTED_REASON.get(reference_system, f'Reference system {reference_system!r} is not supported.')
    if variant not in VARIANTS:
        return False, f'Unknown PDP variant {variant!r}.'
    return True, ''


def _sort_objects(objects):
    objs = list(dict.fromkeys(objects))
    try:
        return sorted(objs, key=float)
    except (TypeError, ValueError):
        return sorted(objs, key=str)


def obs_label(obj, tst):
    return f'{obj}@{tst:g}'


# ------------------------------------------------------------------------ target
@dataclass(frozen=True)
class PDPTarget:
    source: str
    dataset_fingerprint: str
    config: str
    objects: tuple
    timestamps: tuple
    observations: tuple          # ((obj, tst, x, y), ...) in labelled order: by tst, then object
    window: int
    variant: str
    buffer: tuple                # (bx, by), used only by Buffer variants
    rough: tuple                 # (rx, ry), used only by Rough variants
    external: tuple              # ((name, x, y), ...), fixed
    reference_system: str
    coordinate_unit: str
    time_unit: str
    matrices: tuple              # per window: (x matrix, y matrix) as nested tuples of 0/1/2
    point_labels: tuple          # per window: row labels (observation, buffer subpoint or external point)
    formula_version: str = FORMULA_VERSION

    @property
    def n(self):
        return len(self.observations)

    @property
    def original_xy(self):
        return np.array([[o[2], o[3]] for o in self.observations], float)

    @property
    def uses_buffer(self):
        return self.variant in pdp.BUFFER_VARIANTS

    @property
    def uses_rough(self):
        return self.variant in pdp.ROUGH_VARIANTS

    def effective_buffer(self):
        return self.buffer if self.uses_buffer else (0.0, 0.0)

    def effective_rough(self):
        return self.rough if self.uses_rough else (0.0, 0.0)

    def to_dict(self):
        d = asdict(self)
        d['matrices'] = f'{len(self.matrices)} windows x {len(DESCRIPTORS)} descriptors (omitted)'
        return _clean(d)

    @property
    def signature(self):
        return hashlib.sha256(json.dumps(_clean(asdict(self)), sort_keys=True).encode()).hexdigest()


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def _frame(target_like, xy, config='c', with_index=False):
    objs = [o[0] for o in target_like.observations]
    tst = [o[1] for o in target_like.observations]
    df = pd.DataFrame({'config_source': config, 'tst': tst, 'obj': objs, 'x': xy[:, 0], 'y': xy[:, 1]})
    if with_index:
        df['_obs'] = np.arange(len(df), dtype=float)
    return df


def forward(spec, xy):
    """
    Matrices of every window for positions xy (n x 2, observation order), built exactly as the forward
    pipeline builds them. Returns (list of (x matrix, y matrix), list of row-label tuples,
    list of row-observation-index arrays (NaN for external points)).
    """
    df = _frame(spec, np.asarray(xy, float), with_index=True)
    ts = list(spec.timestamps)
    if spec.external:
        df = pdp.add_external_points_to_data(df, [tuple(p) for p in spec.external], ts)
    if spec.variant in pdp.BUFFER_VARIANTS:
        bx, by = spec.buffer
        df = pdp.apply_buffer_to_trajectories(df, bx, by)
    rx, ry = spec.effective_rough()
    cols = ['tst', 'obj'] + (['sub_order'] if 'sub_order' in df.columns else [])
    mats, labels, rows = [], [], []
    for w in range(len(ts) - spec.window + 1):
        times = ts[w:w + spec.window]
        wd = pdp.sort_points(df[df['tst'].isin(times)], cols)
        mats.append((pdp.compute_inequality_matrix(wd['x'].values, wd['x'].values, spec.window, rx),
                     pdp.compute_inequality_matrix(wd['y'].values, wd['y'].values, spec.window, ry)))
        sub = wd['sub_type'] if 'sub_type' in wd.columns else pd.Series('orig', index=wd.index)
        ext = wd['external_name'] if 'external_name' in wd.columns else pd.Series('', index=wd.index)
        is_ext = (wd['is_external'].fillna(False).astype(bool) if 'is_external' in wd.columns
                  else pd.Series(False, index=wd.index))
        lab = []
        for o, t, s, e, x in zip(wd['obj'], wd['tst'], sub, ext, is_ext):
            # The forward pipeline buffers external points too, so their sub_type can be left/right/...
            suffix = '' if s in ('orig', 'external', None) or pd.isna(s) else pdp.SUBPOINT_SUFFIX.get(s, f'_{s}')
            lab.append((f'ext:{e}@{t:g}' if x else obs_label(o, t)) + suffix)
        labels.append(tuple(lab))
        rows.append(pd.to_numeric(wd['_obs'], errors='coerce').to_numpy(float))
    return mats, labels, rows


def authority_distance(spec, xy):
    """Raw PDP distance between the original observations and xy by SAMTool's forward evaluator."""
    a = _frame(spec, spec.original_xy, '__target__')
    b = _frame(spec, np.asarray(xy, float), '__candidate__')
    bx, by = spec.effective_buffer()
    rx, ry = spec.effective_rough()
    dm, _, comps = pdp._compute_pdp_distance_matrix_uncached(
        pd.concat([a, b], ignore_index=True), ['__target__', '__candidate__'], list(spec.objects),
        min(spec.timestamps), max(spec.timestamps), spec.window, bx, by, rx, ry, spec.variant,
        tuple(tuple(p) for p in spec.external) or None)
    return float(dm[0, 1]), {k: float(v[0, 1]) for k, v in comps.items()}


def _as_tuple(m):
    return tuple(tuple(int(v) for v in row) for row in m)


def make_target(df, config, objects, start, end, window, variant, buffer=(0.0, 0.0), rough=(0.0, 0.0),
                external=(), reference_system='G2', source='', fingerprint='', coordinate_unit='unknown',
                time_unit='unknown'):
    """(PDPTarget, errors). Validates the specification; nothing is interpolated or padded."""
    ok, reason = supported(reference_system, variant)
    if not ok:
        return None, [reason]
    errors = []
    try:
        window = int(window)
        buffer = tuple(float(b) for b in buffer)
        rough = tuple(float(r) for r in rough)
        external = tuple((str(n), float(x), float(y)) for n, x, y in external)
    except (TypeError, ValueError) as exc:
        return None, [f'Invalid setting: {exc}']
    if len(buffer) != 2 or len(rough) != 2:
        return None, ['Buffer and Rough need one value for x and one for y.']
    if not all(np.isfinite(v) and v >= 0 for v in buffer + rough):
        errors.append('Buffer and Rough values must be finite and >= 0.')
    if not all(np.isfinite(x) and np.isfinite(y) for _, x, y in external):
        errors.append('External points need finite coordinates.')
    objects = _sort_objects(objects)
    if not objects:
        errors.append('Select at least one object.')
    sel = df[(df['config_source'] == config) & df['obj'].isin(objects)]
    sel = sel[(sel['tst'] >= start) & (sel['tst'] <= end)]
    ts = sorted(sel['tst'].astype(float).unique())
    if errors:
        return None, errors
    if not len(ts):
        return None, ['No observations of the selected objects in this configuration and time window.']
    obs = []
    for t in ts:
        for o in objects:
            hit = sel[(sel['tst'].astype(float) == t) & (sel['obj'] == o)]
            if len(hit) != 1:
                errors.append(f'Object {o} has {len(hit)} observations at tst {t:g}; PDP needs exactly one per '
                              'object and timestamp (nothing is interpolated).')
                continue
            x, y = float(hit['x'].iloc[0]), float(hit['y'].iloc[0])
            if not (np.isfinite(x) and np.isfinite(y)):
                errors.append(f'Object {o} has a non-finite coordinate at tst {t:g}.')
            obs.append((o, float(t), x, y))
    if errors:
        return None, errors[:10]
    if window < 1 or window > len(ts):
        return None, [f'The window length must be between 1 and the number of timestamps ({len(ts)}).']
    if len(obs) > MAX_OBSERVATIONS:
        return None, [f'At most {MAX_OBSERVATIONS} indexed observations (this target has {len(obs)}).']
    per_point = 1 + 2 * ((buffer[0] > 0) + (buffer[1] > 0)) if variant in pdp.BUFFER_VARIANTS else 1
    size = window * (len(objects) * per_point + len(external))
    if size > MAX_WINDOW_POINTS:
        return None, [f'Each window matrix would have {size} rows (limit {MAX_WINDOW_POINTS}); use fewer objects, '
                      'a shorter window or fewer buffer directions.']

    class _Spec:     # minimal stand-in so forward() can build the frozen matrices
        pass
    spec = _Spec()
    spec.observations, spec.timestamps, spec.window, spec.variant = tuple(obs), tuple(ts), window, variant
    spec.buffer, spec.external = buffer, external
    spec.effective_rough = lambda: rough if variant in pdp.ROUGH_VARIANTS else (0.0, 0.0)
    mats, labels, _ = forward(spec, np.array([[o[2], o[3]] for o in obs], float))
    target = PDPTarget(source=str(source), dataset_fingerprint=str(fingerprint), config=str(config),
                       objects=tuple(objects), timestamps=tuple(ts), observations=tuple(obs), window=window,
                       variant=variant, buffer=buffer, rough=rough, external=external,
                       reference_system=reference_system, coordinate_unit=coordinate_unit or 'unknown',
                       time_unit=time_unit or 'unknown',
                       matrices=tuple((_as_tuple(mx), _as_tuple(my)) for mx, my in mats),
                       point_labels=tuple(labels))
    return target, []


def mismatches(target, mats):
    """Per window and descriptor: boolean array of cells that differ from the target."""
    return [tuple(np.asarray(m) != np.asarray(t) for m, t in zip(cur, tgt)) for cur, tgt in zip(mats, target.matrices)]


def n_mismatched(diff):
    return int(sum(int(d.sum()) for w in diff for d in w))


# ------------------------------------------------------------------------ presets
PRESETS = {
    'course_12_3': {
        'label': 'Course example 12.3: A < B < C (one timestamp, B moves)',
        'description': ('A = object 1 at (0, 0), B = object 2 at (1, 1), C = object 3 at (4, 3); one timestamp, '
                        'window 1, Fundamental, G2 (x, y). Only B moves. Manual proposal (5, 0): (6, 1) fails on x, '
                        'the halved step (2.5, 0) gives (3.5, 1), which reproduces the target.'),
        'rows': [(1, 0, 1, 0.0, 0.0), (1, 0, 2, 1.0, 1.0), (1, 0, 3, 4.0, 3.0)],
        'window': 1, 'variant': 'fundamental', 'buffer': (0.0, 0.0), 'rough': (0.0, 0.0), 'external': (),
        'unit': 'unknown', 'time_unit': 'unknown', 'movable': (2,), 'bounds': (-1.0, 8.0, -1.0, 5.0),
        'step': 5.0, 'manual': (2, 0, 5.0, 0.0),   # (object, timestamp index, dx, dy)
    },
    'overtaking': {
        'label': 'Overtaking (2 objects, 13 timestamps, metres, window 3)',
        'description': ('The QTC overtaking example (object 1 overtakes object 2; 1 s sampling, metres) as a '
                        'PDP target: window 3, Fundamental, G2. Both objects may move; blocks keep 3 consecutive '
                        'observations rigid.'),
        'rows': None, 'window': 3, 'variant': 'fundamental', 'buffer': (0.0, 0.0), 'rough': (0.0, 0.0),
        'external': (), 'unit': 'm', 'time_unit': 's', 'movable': (1, 2), 'bounds': (-2.0, 14.0, -3.0, 4.0),
        'step': 1.0, 'manual': None,
    },
    'overtaking_full': {
        'label': 'Overtaking, full episode (classroom example; both methods)',
        'description': ('The saved QTC overtaking example (object 1 overtakes object 2; 13 observations, 1 s apart, '
                        'metres) as a PDP target over the whole episode: window 13, Fundamental, G2. Supported by the '
                        'course heuristic and by Hit-and-Run. Manual proposal: move 1@2 by (1.5, 0): (3.5, 1) passes '
                        '1@3 in x and is rejected; the halved step (0.75, 0) gives (2.75, 1), which is accepted.'),
        'rows': None, 'window': 13, 'variant': 'fundamental', 'buffer': (0.0, 0.0), 'rough': (0.0, 0.0),
        'external': (), 'unit': 'm', 'time_unit': 's', 'movable': (1, 2), 'bounds': (-2.0, 14.0, -3.0, 4.0),
        'step': 1.5, 'manual': (1, 2, 1.5, 0.0),
    },
    'full_episode_rough': {
        'label': 'Two walkers, full episode, Rough (both methods)',
        'description': ('Two objects over 4 timestamps (1 s apart, metres), one window covering the whole episode '
                        '(window 4), Rough 0.3 m in x and y, G2. Supported by the course heuristic and by '
                        'Hit-and-Run, so the two methods can be compared on the same target.'),
        'rows': [(1, t, 1, 0.8 * t, 0.5 + 0.6 * t) for t in range(4)] + [(1, t, 2, 3.0 - 0.4 * t, 2.5 - 0.2 * t) for t in range(4)],
        'window': 4, 'variant': 'rough', 'buffer': (0.0, 0.0), 'rough': (0.3, 0.3), 'external': (),
        'unit': 'm', 'time_unit': 's', 'movable': (1, 2), 'bounds': (-1.0, 4.0, -1.0, 4.0), 'step': 0.5,
        'manual': None,
    },
    'landmark_buffer': {
        'label': 'Two walkers, a fixed landmark and buffers (window 2)',
        'description': ('Two objects over 4 timestamps with one fixed external landmark at (2, 2), Buffer + Rough '
                        '(buffer 0.5 m in x and y, rough 0.2 m), window 2. The landmark never moves; buffer '
                        'subpoints are regenerated from every moved observation.'),
        'rows': [(1, t, 1, 0.5 * t, 0.0 + 0.8 * t) for t in range(4)] + [(1, t, 2, 4.0 - 0.6 * t, 3.5) for t in range(4)],
        'window': 2, 'variant': 'buffer_rough', 'buffer': (0.5, 0.5), 'rough': (0.2, 0.2),
        'external': (('landmark', 2.0, 2.0),), 'unit': 'm', 'time_unit': 's', 'movable': (1, 2),
        'bounds': (-2.0, 6.0, -2.0, 6.0), 'step': 0.8, 'manual': None,
    },
}


def preset_frame(key):
    p = PRESETS[key]
    if p['rows'] is None:
        from modules import qtc
        df = qtc.overtaking_preset()
    else:
        df = pd.DataFrame(p['rows'], columns=['config', 'tst', 'obj', 'x', 'y'])
    df = df.copy()
    df['config_source'] = df['config'].astype(str)
    return df


def preset_target(key):
    p = PRESETS[key]
    df = preset_frame(key)
    target, errors = make_target(df, '1', sorted(df['obj'].unique()), df['tst'].min(), df['tst'].max(),
                                 p['window'], p['variant'], p['buffer'], p['rough'], p['external'], 'G2',
                                 source=f'preset:{key}', fingerprint=f'preset:{key}',
                                 coordinate_unit=p['unit'], time_unit=p['time_unit'])
    if errors:
        raise ValueError(errors)
    return target


# ------------------------------------------------------------------------ search
@dataclass(frozen=True)
class SearchSettings:
    mode: str = 'point'                  # 'point' or 'block'
    block_length: int = 3
    movable: tuple = ()                  # object IDs that may move (empty: all)
    seed: int = 1
    bounds: tuple = (-10.0, 10.0, -10.0, 10.0)    # xmin, xmax, ymin, ymax for moved observations
    step: float = 1.0                    # length of the original proposed displacement
    budget: int = 10                     # number of halvings after the first attempt

    def validate(self, target):
        e = []
        if self.mode not in ('point', 'block'):
            e.append("Mode must be 'point' or 'block'.")
        if not 0 <= self.budget <= MAX_BUDGET:
            e.append(f'The halving budget must be between 0 and {MAX_BUDGET}.')
        if not (np.isfinite(self.step) and self.step > 0):
            e.append('The proposal size must be > 0.')
        x0, x1, y0, y1 = self.bounds
        if not (np.all(np.isfinite(self.bounds)) and x0 < x1 and y0 < y1):
            e.append('Bounds need xmin < xmax and ymin < ymax.')
        movable = self.movable or target.objects
        if not set(movable) <= set(target.objects) or not movable:
            e.append('Movable objects must be objects of the target.')
        if self.mode == 'block' and not 1 <= self.block_length <= len(target.timestamps):
            e.append(f'The block length must be between 1 and {len(target.timestamps)}.')
        xy = target.original_xy
        idx = [i for i, o in enumerate(target.observations) if o[0] in movable]
        if idx and not ((xy[idx, 0] >= x0) & (xy[idx, 0] <= x1) & (xy[idx, 1] >= y0) & (xy[idx, 1] <= y1)).all():
            e.append('The original movable observations must lie inside the bounds (the search starts there).')
        return e


class InverseRun:
    """Local-movement and step-halving search for one frozen target."""

    def __init__(self, target, settings):
        errors = settings.validate(target)
        if errors:
            raise ValueError(errors)
        self.target, self.settings = target, settings
        self.reset()

    # -- state
    def reset(self):
        self.rng = np.random.default_rng(self.settings.seed)
        self.xy = self.target.original_xy.copy()
        self.history = []
        self.snapshots = [self.xy.copy()]       # distinct accepted configurations; [0] = original
        self.last_candidate = None              # (xy, diff, rows) of the last rejected candidate
        self.n_attempts = self.n_accepted = 0
        mats, _, self._rows = forward(self.target, self.xy)
        diff = mismatches(self.target, mats)
        if n_mismatched(diff):
            raise RuntimeError('The original observations do not reproduce the frozen target matrices.')
        dist, _ = authority_distance(self.target, self.xy)
        if dist != 0:
            raise RuntimeError('The forward evaluator does not reproduce the target from the original observations.')

    @property
    def movable_objects(self):
        return self.settings.movable or self.target.objects

    def movable_indices(self):
        return [i for i, o in enumerate(self.target.observations) if o[0] in self.movable_objects]

    def blocks(self):
        """(object, first timestamp index): rigid blocks of block_length consecutive observations."""
        L = self.settings.block_length
        return [(o, s) for o in self.movable_objects for s in range(len(self.target.timestamps) - L + 1)]

    def block_rows(self, obj, start):
        times = self.target.timestamps[start:start + self.settings.block_length]
        return [i for i, o in enumerate(self.target.observations) if o[0] == obj and o[1] in times]

    def describe_rows(self, rows):
        obs = self.target.observations
        if len(rows) == 1:
            return obs_label(obs[rows[0]][0], obs[rows[0]][1])
        return f'block object {obs[rows[0]][0]}, tst {obs[rows[0]][1]:g}–{obs[rows[-1]][1]:g}'

    # -- exact ties
    def tied_descriptors(self, rows):
        """
        Descriptors along which the selected rows may not move at all: with zero Rough, an '=' entry between a
        point derived from a selected observation and a point outside the selection (another observation,
        its buffer subpoint or an external point) is an exact equality that any nonzero displacement along that
        descriptor breaks. Returns {descriptor: example 'label = label'}.
        """
        rough = self.target.effective_rough()
        sel = set(rows)
        out = {}
        for w, (mats, labels) in enumerate(zip(self.target.matrices, self.target.point_labels)):
            r = self._rows[w]
            inside = np.array([(not np.isnan(v)) and int(v) in sel for v in r])
            for d, (name, m) in enumerate(zip(DESCRIPTORS, mats)):
                if rough[d] > 0 or name in out:
                    continue
                m = np.asarray(m)
                hit = np.argwhere((m == 1) & inside[:, None] & ~inside[None, :])
                if len(hit):
                    i, j = hit[0]
                    out[name] = f'{labels[i]} = {labels[j]} ({name})'
        return out

    # -- one move
    def _select(self):
        if self.settings.mode == 'point':
            idx = self.movable_indices()
            return [idx[int(self.rng.integers(len(idx)))]]
        b = self.blocks()
        o, s = b[int(self.rng.integers(len(b)))]
        return self.block_rows(o, s)

    def _evaluate(self, cand):
        mats, _, _ = forward(self.target, cand)
        diff = mismatches(self.target, mats)
        return n_mismatched(diff), diff

    def step(self, rows=None, displacement=None):
        """
        One move. rows/displacement: manual selection and proposal (else seeded random). Returns the record.
        """
        s, t = self.settings, self.target
        rows = sorted(rows) if rows is not None else self._select()
        if displacement is None:
            angle = self.rng.uniform(0, 2 * np.pi)
            displacement = (s.step * np.cos(angle), s.step * np.sin(angle))
        d0 = np.array(displacement, float)
        rec = {'move': len(self.history) + 1, 'rows': tuple(rows), 'selection': self.describe_rows(rows),
               'proposal': tuple(float(v) for v in d0), 'notes': [], 'attempts': []}
        ties = self.tied_descriptors(rows)
        for d, name in enumerate(DESCRIPTORS):
            if name in ties and d0[d] != 0:
                rec['notes'].append(f'{name} component set to 0: exact tie {ties[name]} must stay an equality.')
                d0[d] = 0.0
        rec['used_direction'] = tuple(float(v) for v in d0)
        if not np.any(d0):
            rec['outcome'] = ('blocked: exact ties fix every descriptor of this selection' if ties
                              else 'blocked: zero displacement proposed')
            rec['accepted'] = False
            self.history.append(rec)
            return rec
        x0, x1, y0, y1 = s.bounds
        rec['outcome'], rec['accepted'] = f'failed: no valid candidate within {s.budget} halvings', False
        for h in range(s.budget + 1):
            d = d0 / (2 ** h)
            cand = self.xy.copy()
            cand[rows] += d
            att = {'halving': h, 'dx': float(d[0]), 'dy': float(d[1])}
            self.n_attempts += 1
            if np.array_equal(cand[rows], self.xy[rows]):
                att['outcome'] = 'unchanged: displacement too small to change any coordinate'
                rec['attempts'].append(att)
                rec['outcome'] = 'failed: halving no longer changes the coordinates'
                break
            pts = cand[rows]
            if not ((pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)).all():
                att['outcome'], att['mismatched'] = 'outside bounds', None
                rec['attempts'].append(att)
                continue
            k, diff = self._evaluate(cand)
            att['mismatched'] = k
            att['by_descriptor'] = {name: int(sum(int(w[i].sum()) for w in diff)) for i, name in enumerate(DESCRIPTORS)}
            if k:
                self.last_candidate = (cand.copy(), diff, rows)       # last REJECTED candidate, for display
                att['outcome'] = f'{k} matrix cells differ from the target'
                rec['attempts'].append(att)
                continue
            dist, _ = authority_distance(t, cand)
            if dist != 0:
                raise RuntimeError(f'Forward evaluators disagree (distance {dist}); candidate not accepted.')
            att['outcome'] = 'all target matrices match (confirmed by the forward PDP evaluator)'
            rec['attempts'].append(att)
            self.xy = cand
            self.n_accepted += 1
            rec['accepted'] = True
            rec['outcome'] = 'accepted' + (f' after {h} halving' + ('s' if h != 1 else '') if h else ' (first attempt)')
            if not any(np.array_equal(cand, s_) for s_ in self.snapshots) and len(self.snapshots) < MAX_SNAPSHOTS:
                self.snapshots.append(cand.copy())
            break
        self.history.append(rec)
        return rec

    def run(self, n):
        n = int(min(max(n, 0), MAX_RUN))
        return [self.step() for _ in range(n)]

    # -- summaries and exports
    def counts(self):
        moves = len(self.history)
        return {'moves': moves, 'accepted_moves': self.n_accepted, 'failed_moves': moves - self.n_accepted,
                'evaluated_or_tested_attempts': self.n_attempts, 'distinct_configurations': len(self.snapshots) - 1}

    def history_table(self):
        rows = []
        for r in self.history:
            if not r['attempts']:
                rows.append({'move': r['move'], 'selection': r['selection'], 'halving': None, 'dx': None, 'dy': None,
                             'attempt outcome': '', 'move outcome': r['outcome'], 'notes': ' '.join(r['notes'])})
            for a in r['attempts']:
                rows.append({'move': r['move'], 'selection': r['selection'], 'halving': a['halving'],
                             'dx': a['dx'], 'dy': a['dy'], 'attempt outcome': a['outcome'],
                             'move outcome': r['outcome'], 'notes': ' '.join(r['notes'])})
        return pd.DataFrame(rows, columns=['move', 'selection', 'halving', 'dx', 'dy', 'attempt outcome',
                                           'move outcome', 'notes'])

    def metadata(self, provenance=None):
        return _clean({
            'format': 'samtool-pdp-inverse', 'formula_version': FORMULA_VERSION,
            'method': 'local movement with step halving (course Chapter 12); exact matrix matching',
            'target': self.target.to_dict(), 'target_signature': self.target.signature,
            'search': asdict(self.settings), 'counts': self.counts(),
            'coordinate_unit': self.target.coordinate_unit, 'time_unit': self.target.time_unit,
            'trajectory_configs': '0 = original observations; 1..k = distinct accepted configurations in order',
            'external_points': 'fixed; not included in the trajectory CSV',
            'provenance': provenance or {},
        })

    def trajectories(self):
        """config,tst,obj,x,y: config 0 = original, 1..k = distinct accepted configurations."""
        rows = []
        for c, xy in enumerate(self.snapshots):
            for (o, t, _, _), (x, y) in zip(self.target.observations, xy):
                rows.append((c, t, o, float(x), float(y)))
        return pd.DataFrame(rows, columns=['config', 'tst', 'obj', 'x', 'y'])

    def trajectories_csv(self):
        return self.trajectories().to_csv(index=False)
