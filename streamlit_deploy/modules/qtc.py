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


def tuple_text(symbols):
    """('-', '+') -> '(-, +)'; None if any symbol is undefined."""
    return None if any(s is None for s in symbols) else '(' + ', '.join(symbols) + ')'


def component_values(K, L):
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
    scale = max(1.0, float(np.nanmax(np.abs(np.r_[K.ravel(), L.ravel()]))))
    ok = rn > COINCIDENT_TOL * scale
    u = np.zeros_like(r)
    u[ok] = r[ok] / rn[ok, None]
    cross_k = u[:, 0] * dk[:, 1] - u[:, 1] * dk[:, 0]
    cross_l = u[:, 0] * dl[:, 1] - u[:, 1] * dl[:, 0]
    out[1:-1, 2] = np.where(ok, -cross_k, np.nan)
    out[1:-1, 3] = np.where(ok, cross_l, np.nan)
    return out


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
        return list(self.table['tuple'].iloc[1:-1])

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
        table[f'q{c}'] = [symbol(v, eps) for v in table[c]]
    table['tuple'] = [tuple_text(row) for row in table[[f'q{c}' for c in comps]].itertuples(index=False)]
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
