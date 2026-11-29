"""
Hit-and-Run sampling for inverse PDP (a separately labelled alternative to the course heuristic; no Streamlit).

Source (adapted, not imported; no runtime dependency on the repository):
    https://github.ugent.be/raromero/pdp-lib  revision d7ee1c8cb13d9d971ee59736a6c721f17a39fb08
    src/pdp_lib/inverse.py (sample_pdp, _constraints, _hit_and_run) and tests/test_inverse_pdp.py.
    The repository had no licence file at that revision; reuse is by attribution within the project.

Library convention: sign[i, j] = -1 if v_i - v_j < -tol, 0 if |v_i - v_j| <= tol, +1 if v_i - v_j > tol.
SAMTool convention (pdp_analysis.compute_inequality_matrix): code[i, j] = 0 (row < column), 1 (equal within
Rough), 2 (row > column). Under identical indexing: library_sign = samtool_code - 1.

Every PDP relation of one descriptor is a difference constraint x_i - x_j <= c (strict relations use
tol + margin), and bounds and anchors are constraints against a fixed origin. Unlike the library, which only
collapses exact ties when tol == 0, implied equalities are found exactly for any tolerance: i and j are tied
(x_j - x_i is constant) iff the shortest paths satisfy D[i, j] + D[j, i] = 0 in the difference-constraint
graph. Tied coordinates are removed before sampling (they would freeze Hit-and-Run: the known case is
tol = 1, target from [0, 1, 2, 4], anchors z0 = 0 and z2 = 2, which force z1 = 1 while z3 stays free).
A negative cycle means that no configuration exists under the given bounds, anchors and margin.

Scope: full-episode G2 (one window covering every timestamp), Fundamental or Rough, no buffers. External
points are fixed anchors. x and y are sampled separately (in G2 they are separate descriptors with
independent constraints) and every combined candidate is validated by SAMTool's forward PDP.
"""
from dataclasses import dataclass, asdict

import numpy as np

from modules import pdp_inverse as inv

SOURCE = {'repository': 'https://github.ugent.be/raromero/pdp-lib',
          'revision': 'd7ee1c8cb13d9d971ee59736a6c721f17a39fb08',
          'files': 'src/pdp_lib/inverse.py; tests/test_inverse_pdp.py',
          'licence': 'no licence file at this revision; adapted with attribution'}
METHOD_VERSION = 'pdp-hit-and-run-v1'
MAX_SAMPLES = 200
MAX_STEPS = 200_000
EQ_TOL = 1e-9


# ------------------------------------------------------------------------ adapters
def samtool_to_library(codes):
    """SAMTool codes 0/1/2 -> library signs -1/0/+1 (identical indexing)."""
    return np.asarray(codes, int) - 1


def library_to_samtool(signs):
    return np.asarray(signs, int) + 1


def library_sign_matrix(values, tol):
    """The library's forward rule (pdp_lib.core.precedence_matrix)."""
    v = np.asarray(values, float)
    d = v[:, None] - v[None, :]
    return np.where(np.abs(d) > tol, np.sign(d), 0.0).astype(int)


def object_major_order(identities):
    """Library order: by object, then time. identities are (obj, tst, kind) in SAMTool (time-major) order."""
    def key(k):
        obj, tst, kind = identities[k]
        try:
            o = (0, float(obj), '')
        except (TypeError, ValueError):
            o = (0, float('inf'), str(obj))
        return (kind != 'obs', o, tst)
    return sorted(range(len(identities)), key=key)


def to_library(codes, perm):
    """Permute both axes consistently: library[p, q] = samtool_code[perm[p], perm[q]] - 1."""
    return samtool_to_library(np.asarray(codes)[np.ix_(perm, perm)])


def to_samtool(signs, perm):
    inverse = np.empty_like(np.asarray(perm))
    inverse[perm] = np.arange(len(perm))
    return library_to_samtool(np.asarray(signs)[np.ix_(inverse, inverse)])


# ------------------------------------------------------------------------ difference constraints
def _edges(M, tol, margin, lower, upper, fixed):
    """Edges (a, b, w) meaning x_b - x_a <= w; node n is the origin (value 0)."""
    n = len(M)
    o = n
    E = []
    for i in range(n):
        E += [(o, i, upper[i]), (i, o, -lower[i])]
    for i, v in fixed.items():
        E += [(o, i, v), (i, o, -v)]
    s = tol + margin
    for i in range(n):
        for j in range(i + 1, n):
            if M[i, j] > 0:            # v_i - v_j >= s  ->  v_j - v_i <= -s
                E.append((i, j, -s))
            elif M[i, j] < 0:          # v_j - v_i >= s  ->  v_i - v_j <= -s
                E.append((j, i, -s))
            else:                      # |v_i - v_j| <= tol
                E += [(i, j, tol), (j, i, tol)]
    return E


def shortest_paths(n_nodes, edges):
    D = np.full((n_nodes, n_nodes), np.inf)
    np.fill_diagonal(D, 0.0)
    for a, b, w in edges:
        D[a, b] = min(D[a, b], w)
    for k in range(n_nodes):
        D = np.minimum(D, D[:, k:k + 1] + D[k:k + 1, :])
    return D


@dataclass
class Reduction:
    feasible: bool
    n: int
    classes: list          # list of index lists; classes[0] may be the origin class (fixed values)
    rep: np.ndarray        # representative free variable per coordinate (-1 = constant)
    offset: np.ndarray     # x_i = y[rep[i]] + offset[i]   (or the constant when rep[i] == -1)
    free: int              # dimension of the sampled region
    implied_fixed: list    # coordinates fixed although not anchored
    tied_pairs: int        # implied equality relations removed (pairs within free classes)
    D: np.ndarray = None


def reduce(M, tol, margin, lower, upper, fixed):
    n = len(M)
    D = shortest_paths(n + 1, _edges(M, tol, margin, lower, upper, fixed))
    scale = max(1.0, float(np.nanmax(np.abs(np.r_[lower, upper]))))
    if np.any(np.diag(D) < -EQ_TOL * scale):
        return Reduction(False, n, [], np.full(n, -1), np.zeros(n), 0, [], 0, D)
    o = n
    tied = (np.abs(D + D.T) <= EQ_TOL * scale)
    rep = np.full(n, -1)
    offset = np.zeros(n)
    seen = np.zeros(n + 1, bool)
    classes = []
    implied_fixed = []
    # the origin class: constants
    origin_class = [i for i in range(n) if tied[o, i]]
    for i in origin_class:
        offset[i] = D[o, i]
        seen[i] = True
        if i not in fixed:
            implied_fixed.append(i)
    free_reps = []
    tied_pairs = 0
    for i in range(n):
        if seen[i]:
            continue
        members = [j for j in range(n) if not seen[j] and tied[i, j]]
        for j in members:
            seen[j] = True
            rep[j] = len(free_reps)
            offset[j] = D[i, j]             # x_j = x_i + D[i, j]
        tied_pairs += len(members) - 1
        free_reps.append(i)
        classes.append(members)
    return Reduction(True, n, [origin_class] + classes, rep, offset, len(free_reps), implied_fixed, tied_pairs, D)


def _reduced_system(red, edges):
    """A y <= b over the free representatives."""
    rows, lim = [], []
    n = red.n
    for a, b, w in edges:
        coef = np.zeros(red.free)
        const = 0.0
        for node, sign in ((b, 1.0), (a, -1.0)):
            if node == n:
                continue
            if red.rep[node] < 0:
                const += sign * red.offset[node]
            else:
                coef[red.rep[node]] += sign
                const += sign * red.offset[node]
        if np.any(coef):
            rows.append(coef)
            lim.append(w - const)
    return np.array(rows).reshape(-1, red.free), np.array(lim)


def expand(red, y):
    x = red.offset.copy()
    mask = red.rep >= 0
    x[mask] += y[red.rep[mask]]
    return x


def _hit_and_run(A, b, start, scale, n_samples, burn_in, thin, rng):
    """Adapted from pdp_lib.inverse._hit_and_run (uniform hit-and-run with diagonal preconditioning)."""
    x = np.asarray(start, float).copy()
    scale = np.maximum(np.asarray(scale, float), 1e-12)
    sA = A * scale
    out = np.empty((n_samples, len(x)))
    kept = 0
    zero_chords = 0
    for step in range(burn_in + n_samples * thin):
        d = rng.normal(size=len(x))
        d /= np.linalg.norm(d)
        proj = sA @ d
        slack = np.maximum(b - A @ x, 0.0)
        pos, neg = proj > 1e-12, proj < -1e-12
        hi = np.min(slack[pos] / proj[pos]) if pos.any() else np.inf
        lo = np.max(slack[neg] / proj[neg]) if neg.any() else -np.inf
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise RuntimeError('sampling region is unbounded')
        if hi < lo - 1e-10:
            raise RuntimeError('numerical error while computing a hit-and-run chord')
        if hi - lo <= 1e-14:
            zero_chords += 1
        x = x + rng.uniform(lo, hi) * scale * d
        if step >= burn_in and (step - burn_in) % thin == 0:
            out[kept] = x
            kept += 1
    return out, zero_chords


def sample_descriptor(M, tol, lower, upper, fixed, margin, n_samples, burn_in, thin, rng, initial=None):
    """
    Samples (n_samples x n) reproducing library matrix M (round trip checked), plus a report.
    Raises ValueError when infeasible.
    """
    n = len(M)
    lower = np.broadcast_to(lower, (n,)).astype(float)
    upper = np.broadcast_to(upper, (n,)).astype(float)
    red = reduce(M, tol, margin, lower, upper, fixed)
    if not red.feasible:
        raise ValueError('infeasible')
    edges = _edges(M, tol, margin, lower, upper, fixed)
    report = {'coordinates': n, 'anchored': len(fixed), 'implied_fixed': len(red.implied_fixed),
              'implied_ties_removed': red.tied_pairs, 'free_dimensions': red.free, 'zero_width_chords': 0}
    if red.free == 0:
        x = expand(red, np.zeros(0))
        return np.repeat(x[None, :], n_samples, axis=0), report
    A, b = _reduced_system(red, edges)
    # feasible start: midpoint of the maximal and minimal solutions (both satisfy every constraint)
    x_max = red.D[n, :n]
    x_min = -red.D[:n, n]
    y0 = np.zeros(red.free)
    for k, members in enumerate(red.classes[1:]):
        i = members[0]
        y0[k] = 0.5 * (x_max[i] + x_min[i])
    if initial is not None:
        cand = np.array([initial[m[0]] for m in red.classes[1:]])
        if np.all(A @ cand <= b + 1e-12) and np.allclose(expand(red, cand), initial, atol=1e-9):
            y0 = cand
    span = np.array([x_max[m[0]] - x_min[m[0]] for m in red.classes[1:]])
    ys, zc = _hit_and_run(A, b, y0, span, n_samples, burn_in, thin, rng)
    report['zero_width_chords'] = zc
    return np.array([expand(red, y) for y in ys]), report


# ------------------------------------------------------------------------ support and settings
def supported(target):
    """(ok, reason) for Hit-and-Run on a frozen PDPTarget."""
    if target.reference_system != 'G2':
        return False, ('Hit-and-Run supports G2 (x, y) only. R/C descriptors are geometrically coupled '
                       'projections and are not sampled independently.')
    if target.variant not in ('fundamental', 'rough'):
        return False, ('Hit-and-Run is disabled for Buffer variants: SAMTool\'s buffer adds margin points with '
                       'their own roles, which pdp-lib\'s widened-tolerance buffer does not represent. No '
                       'translation between the two is attempted.')
    if target.window != len(target.timestamps):
        return False, (f'Hit-and-Run supports full-episode targets only (one window covering all '
                       f'{len(target.timestamps)} timestamps); this target uses local windows of length '
                       f'{target.window}, whose overlapping matrices are not yet sampled jointly.')
    return True, ''


@dataclass(frozen=True)
class HRSettings:
    seed: int = 1
    n_samples: int = 10
    burn_in: int = 500
    thin: int = 10
    margin: float = 1e-6
    bounds: tuple = (-10.0, 10.0, -10.0, 10.0)
    anchored_objects: tuple = ()        # every observation of these objects stays fixed
    fix_endpoints: bool = False         # first and last observation of every object stay fixed
    duplicate_tolerance: float = 1e-9

    def validate(self, target):
        e = []
        if not 1 <= self.n_samples <= MAX_SAMPLES:
            e.append(f'Samples: 1 to {MAX_SAMPLES}.')
        if self.burn_in < 0 or self.thin < 1 or self.burn_in + self.n_samples * self.thin > MAX_STEPS:
            e.append(f'Burn-in >= 0, thinning >= 1 and at most {MAX_STEPS} steps in total.')
        if not (np.isfinite(self.margin) and self.margin > 0):
            e.append('The strictness margin must be > 0.')
        x0, x1, y0, y1 = self.bounds
        if not (np.all(np.isfinite(self.bounds)) and x0 < x1 and y0 < y1):
            e.append('Bounds need finite xmin < xmax and ymin < ymax.')
        return e


def _anchors(target, s):
    obs = target.observations
    first = {o: min(t for ob, t, _, _ in obs if ob == o) for o in target.objects}
    last = {o: max(t for ob, t, _, _ in obs if ob == o) for o in target.objects}
    return {i for i, (o, t, _, _) in enumerate(obs)
            if o in s.anchored_objects or (s.fix_endpoints and t in (first[o], last[o]))}


def _identities(target):
    """(obj, tst, kind) for every matrix row of the single full-episode window, in SAMTool order."""
    _, _, rows = inv.forward(target, target.original_xy)
    ident = []
    for r, lab in zip(rows[0], target.point_labels[0]):
        if np.isnan(r):
            name, t = lab[4:].rsplit('@', 1)
            ident.append((name, float(t), 'ext'))
        else:
            o, t, _, _ = target.observations[int(r)]
            ident.append((o, t, 'obs'))
    return ident, rows[0]


def diagnose(target, s):
    """Which restriction (anchors, bounds, margin) removes feasibility; None if feasible."""
    def feasible(settings):
        try:
            for d in range(2):
                _prepare(target, settings, d, check_only=True)
            return True
        except ValueError:
            return False
    if feasible(s):
        return None
    causes = []
    wide = (-1e6, 1e6, -1e6, 1e6)
    from dataclasses import replace
    if feasible(replace(s, anchored_objects=(), fix_endpoints=False)):
        causes.append('anchors (fixed objects or endpoints)')
    if feasible(replace(s, bounds=wide)):
        causes.append('bounds')
    if feasible(replace(s, margin=1e-12)):
        causes.append('strictness margin')
    if not causes and feasible(replace(s, anchored_objects=(), fix_endpoints=False, bounds=wide, margin=1e-12)):
        causes.append('the combination of anchors, bounds and margin')
    if not causes:
        return 'The target itself is infeasible (no configuration reproduces it even without restrictions).'
    return 'Infeasible because of ' + ' / '.join(causes) + '; the target itself is feasible without them.'


def _prepare(target, s, d, check_only=False):
    ident, rows = _identities(target)
    perm = object_major_order(ident)
    codes = np.asarray(target.matrices[0][d])
    M = to_library(codes, perm)
    tol = target.effective_rough()[d]
    lo, hi = (s.bounds[0], s.bounds[1]) if d == 0 else (s.bounds[2], s.bounds[3])
    anchors = _anchors(target, s)
    ext = {e[0]: (e[1], e[2]) for e in target.external}
    values = np.empty(len(perm))
    fixed = {}
    lower, upper = np.full(len(perm), lo), np.full(len(perm), hi)
    for p, sam in enumerate(perm):
        obj, t, kind = ident[sam]
        if kind == 'ext':
            v = ext[obj][d]
            fixed[p] = v
            lower[p], upper[p] = min(lo, v), max(hi, v)          # landmarks may lie outside the sampling bounds
        else:
            v = target.observations[int(rows[sam])][2 + d]
            if int(rows[sam]) in anchors:
                fixed[p] = v
                lower[p], upper[p] = min(lo, v), max(hi, v)
        values[p] = v
    if check_only:
        red = reduce(M, tol, s.margin, lower, upper, fixed)
        if not red.feasible:
            raise ValueError('infeasible')
        return None
    return ident, rows, perm, M, tol, lower, upper, fixed, values


# ------------------------------------------------------------------------ the sampler
def run(target, s):
    """
    Hit-and-Run samples for a supported target. Returns a dict with 'status', 'message', 'samples' (list of
    accepted distinct (n, 2) arrays), per-sample records, per-descriptor reports and counts.
    """
    ok, reason = supported(target)
    if not ok:
        return {'status': 'unsupported', 'message': reason, 'samples': [], 'records': [], 'reports': {}, 'counts': {}}
    errors = s.validate(target)
    if errors:
        return {'status': 'invalid', 'message': ' '.join(errors), 'samples': [], 'records': [], 'reports': {}, 'counts': {}}
    why = diagnose(target, s)
    if why:
        return {'status': 'infeasible', 'message': why, 'samples': [], 'records': [], 'reports': {}, 'counts': {}}
    rng = np.random.default_rng(s.seed)
    n = target.n
    coords = np.zeros((s.n_samples, n, 2))
    reports = {}
    for d, name in enumerate(inv.DESCRIPTORS):
        ident, rows, perm, M, tol, lower, upper, fixed, values = _prepare(target, s, d)
        samples, rep = sample_descriptor(M, tol, lower, upper, fixed, s.margin, s.n_samples, s.burn_in, s.thin,
                                         rng, initial=values)
        rep['library_round_trip'] = bool(all(np.array_equal(library_sign_matrix(v, tol), M) for v in samples))
        reports[name] = rep
        for p, sam in enumerate(perm):
            if ident[sam][2] == 'obs':
                coords[:, int(rows[sam]), d] = samples[:, p]
    original = target.original_xy
    accepted, records = [], []
    for k in range(s.n_samples):
        xy = coords[k]
        mats, _, _ = inv.forward(target, xy)
        cells = inv.n_mismatched(inv.mismatches(target, mats))
        dist = inv.authority_distance(target, xy)[0] if cells == 0 else None
        rec = {'sample': k + 1, 'differing_cells': cells, 'forward_distance': dist}
        disp = np.hypot(*(xy - original).T)
        rec.update(max_displacement=float(disp.max()), mean_displacement=float(disp.mean()))
        if cells or dist != 0:
            rec['outcome'] = 'rejected: SAMTool forward PDP differs from the target'
        else:
            same = lambda a, b: np.max(np.abs(a - b)) <= s.duplicate_tolerance
            if same(xy, original):
                rec['outcome'] = 'duplicate of the original (not counted)'
            elif any(same(xy, a) for a in accepted):
                rec['outcome'] = 'duplicate of an earlier sample (not counted)'
            else:
                accepted.append(xy.copy())
                rec['outcome'] = f'distinct sample {len(accepted)} (target equality confirmed)'
        records.append(rec)
    counts = {'requested': s.n_samples, 'distinct': len(accepted),
              'duplicates': sum('duplicate' in r['outcome'] for r in records),
              'rejected_by_forward_pdp': sum(r['outcome'].startswith('rejected') for r in records)}
    message = (f"{len(accepted)} distinct sample(s) reproduce the target." if accepted else
               'No distinct alternative found: every sample repeated the original or an earlier sample.')
    return {'status': 'ok', 'message': message, 'samples': accepted, 'records': records, 'reports': reports,
            'counts': counts}


def trajectories(target, samples):
    import pandas as pd
    rows = []
    for c, xy in enumerate([target.original_xy] + list(samples)):
        for (o, t, _, _), (x, y) in zip(target.observations, xy):
            rows.append((c, t, o, float(x), float(y)))
    return pd.DataFrame(rows, columns=['config', 'tst', 'obj', 'x', 'y'])


def metadata(target, s, result, provenance=None):
    return inv._clean({
        'format': 'samtool-pdp-inverse-hit-and-run', 'method_version': METHOD_VERSION, 'source': SOURCE,
        'method': 'Hit-and-Run on the convex feasible set of each descriptor (x, y sampled separately, implied '
                  'equalities removed), every combined candidate validated by SAMTool forward PDP',
        'independence': 'successive Markov-chain states after burn-in and thinning; not claimed independent or '
                        'fully mixed',
        'target': target.to_dict(), 'target_signature': target.signature, 'settings': asdict(s),
        'descriptor_reports': result['reports'], 'counts': result['counts'], 'samples': result['records'],
        'coordinate_unit': target.coordinate_unit, 'time_unit': target.time_unit,
        'trajectory_configs': '0 = original observations; 1..k = distinct accepted samples',
        'provenance': provenance or {},
    })
