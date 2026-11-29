"""Hit-and-Run for inverse PDP (modules/pdp_hitandrun.py): adapters, freeze case, support, comparison."""
import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

from modules import pdp_analysis as pdp
from modules import pdp_hitandrun as hr
from modules import pdp_inverse as inv

warnings.filterwarnings('ignore', category=FutureWarning)
rng = lambda seed: np.random.default_rng(seed)


def frame(rows):
    df = pd.DataFrame(rows, columns=['config', 'tst', 'obj', 'x', 'y'])
    df['config_source'] = df['config'].astype(str)
    return df


def target_of(rows, window=None, variant='fundamental', rough=(0, 0), external=(), buffer=(0, 0)):
    df = frame(rows)
    window = window or df.tst.nunique()
    t, e = inv.make_target(df, '1', sorted(df.obj.unique()), df.tst.min(), df.tst.max(), window, variant,
                           buffer, rough, external)
    assert not e, e
    return t


# ---------------------------------------------------------------- adapters
def test_sign_is_code_minus_one_under_identical_indexing():
    v = np.array([0.0, 0.2, 1.5, 1.5, 3.0, 2.9])
    for tol in (0.0, 0.3):
        codes = pdp.compute_inequality_matrix(v, v, 1, tol)
        assert np.array_equal(hr.samtool_to_library(codes), hr.library_sign_matrix(v, tol))
        assert np.array_equal(hr.library_to_samtool(hr.library_sign_matrix(v, tol)), codes)


def test_tie_boundary_agrees():
    v = np.array([0.0, 0.5, 1.0000001])
    codes = pdp.compute_inequality_matrix(v, v, 1, 0.5)      # |0 - 0.5| == 0.5 is a tie in both conventions
    assert codes[0, 1] == 1 and hr.library_sign_matrix(v, 0.5)[0, 1] == 0
    assert np.array_equal(hr.samtool_to_library(codes), hr.library_sign_matrix(v, 0.5))


def test_time_major_to_object_major_permutes_both_axes():
    rows = [(1, t, o, float(3 * o + t), float(o - t)) for t in range(3) for o in (2, 1)]
    t = target_of(rows)
    ident, obs_rows = hr._identities(t)
    assert [i[:2] for i in ident] == [(1, 0.0), (2, 0.0), (1, 1.0), (2, 1.0), (1, 2.0), (2, 2.0)]   # time-major
    perm = hr.object_major_order(ident)
    assert [ident[p][:2] for p in perm] == [(1, 0.0), (1, 1.0), (1, 2.0), (2, 0.0), (2, 1.0), (2, 2.0)]
    codes = np.asarray(t.matrices[0][0])
    lib = hr.to_library(codes, perm)
    xs_object_major = np.array([t.observations[int(obs_rows[p])][2] for p in perm])
    assert np.array_equal(lib, hr.library_sign_matrix(xs_object_major, 0.0))
    assert np.array_equal(hr.to_samtool(lib, perm), codes)
    assert np.array_equal(lib, -lib.T)


# ---------------------------------------------------------------- the freeze case and implied equalities
def test_freeze_case_is_removed_before_sampling():
    o = np.array([0.0, 1.0, 2.0, 4.0])
    M = hr.library_sign_matrix(o, 1.0)
    samples, rep = hr.sample_descriptor(M, 1.0, -1.0, 8.0, {0: 0.0, 2: 2.0}, 1e-6, 12, 50, 5, rng(1), initial=o)
    assert np.all(samples[:, 0] == 0.0) and np.all(samples[:, 2] == 2.0)
    assert np.all(samples[:, 1] == 1.0)                        # forced by |z1 - 0| <= 1 and |z1 - 2| <= 1
    assert rep['implied_fixed'] == 1 and rep['free_dimensions'] == 1
    assert len(np.unique(samples[:, 3])) == 12 and samples[:, 3].min() > 3.0 and samples[:, 3].max() <= 8.0
    assert all(np.array_equal(hr.library_sign_matrix(s, 1.0), M) for s in samples)


def test_exact_ties_are_collapsed():
    o = np.array([2.0, 0.0, 2.0, 1.0])
    M = hr.library_sign_matrix(o, 0.0)
    samples, rep = hr.sample_descriptor(M, 0.0, -2.0, 3.0, {}, 1e-6, 10, 100, 5, rng(11))
    assert np.all(samples[:, 0] == samples[:, 2]) and rep['implied_ties_removed'] == 1
    assert all(np.array_equal(hr.library_sign_matrix(s, 0.0), M) for s in samples)


def test_infeasible_systems_are_detected():
    cyc = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])          # a < b, b < c, c < a
    assert not hr.reduce(cyc, 0.0, 1e-6, np.full(3, -5.0), np.full(3, 5.0), {}).feasible
    M = hr.library_sign_matrix([0.0, 2.0], 1.0)
    with pytest.raises(ValueError, match='infeasible'):
        hr.sample_descriptor(M, 1.0, 0.0, 0.5, {}, 1e-6, 2, 10, 1, rng(0))


# ---------------------------------------------------------------- upstream tests (tests/test_inverse_pdp.py), adapted
def test_upstream_rough_samples_reproduce_and_are_distinct():
    o = np.array([0.0, 0.2, 1.5, 3.0])
    M = hr.library_sign_matrix(o, 0.5)
    s, _ = hr.sample_descriptor(M, 0.5, -1.0, 4.0, {}, 1e-6, 20, 100, 10, rng(7), initial=o)
    assert s.shape == (20, 4) and np.unique(s, axis=0).shape[0] == 20
    assert all(np.array_equal(hr.library_sign_matrix(v, 0.5), M) for v in s)


def test_upstream_fixed_coordinates_stay_exact():
    o = np.array([0.0, 1.0, 2.0, 3.0])
    M = hr.library_sign_matrix(o, 0.0)
    s, _ = hr.sample_descriptor(M, 0.0, -1.0, 4.0, {0: 0.0, 3: 3.0}, 1e-6, 12, 50, 10, rng(5), initial=o)
    assert np.all(s[:, 0] == 0.0) and np.all(s[:, 3] == 3.0) and np.unique(s[:, 1:3], axis=0).shape[0] > 1


# ---------------------------------------------------------------- support
def test_supported_combinations():
    full = target_of([(1, t, o, float(t + o), float(o)) for t in range(3) for o in (1, 2)])
    assert hr.supported(full) == (True, '')
    rough = inv.preset_target('full_episode_rough')
    assert hr.supported(rough)[0]
    ok, why = hr.supported(inv.preset_target('overtaking'))
    assert not ok and 'local windows' in why
    ok, why = hr.supported(inv.preset_target('landmark_buffer'))
    assert not ok and 'Buffer' in why
    buf = target_of([(1, t, o, float(t + o), float(o)) for t in range(3) for o in (1, 2)], variant='buffer',
                    buffer=(0.2, 0.2))
    assert not hr.supported(buf)[0]
    ok, why = hr.supported(dataclasses.replace(full, reference_system='C4'))
    assert not ok and 'G2' in why


# ---------------------------------------------------------------- full runs through SAMTool
def test_run_validates_every_sample_through_samtool():
    t = inv.preset_target('full_episode_rough')
    s = hr.HRSettings(seed=3, n_samples=15, bounds=(-1, 4, -1, 4))
    r = hr.run(t, s)
    assert r['status'] == 'ok' and r['counts']['distinct'] == 15 and r['counts']['rejected_by_forward_pdp'] == 0
    for xy in r['samples']:
        assert inv.authority_distance(t, xy)[0] == 0
        assert inv.n_mismatched(inv.mismatches(t, inv.forward(t, xy)[0])) == 0
    assert all(rec['max_displacement'] > 0 for rec in r['records'])
    assert r['reports']['x']['library_round_trip'] and r['reports']['y']['library_round_trip']
    again = hr.run(t, s)
    assert all(np.array_equal(a, b) for a, b in zip(r['samples'], again['samples']))      # reproducible
    other = hr.run(t, dataclasses.replace(s, seed=4))
    assert not np.array_equal(r['samples'][0], other['samples'][0])


def test_unchanged_outputs_are_never_counted():
    t = inv.preset_target('full_episode_rough')
    r = hr.run(t, hr.HRSettings(n_samples=5, bounds=(-1, 4, -1, 4), anchored_objects=(1, 2)))
    assert r['counts']['distinct'] == 0 and r['counts']['duplicates'] == 5 and not r['samples']
    assert r['message'].startswith('No distinct alternative found')
    assert r['reports']['x']['free_dimensions'] == 0


def test_anchors_and_external_landmarks_stay_fixed():
    rows = [(1, t, o, float(t) + 2 * o, 1.0 + 0.5 * t * o) for t in range(3) for o in (1, 2)]
    t = target_of(rows, external=(('L', 1.5, 2.2),))
    r = hr.run(t, hr.HRSettings(seed=2, n_samples=8, bounds=(-1, 8, -1, 5), anchored_objects=(1,), fix_endpoints=True))
    assert r['status'] == 'ok' and r['counts']['distinct'] > 0
    idx1 = [i for i, o in enumerate(t.observations) if o[0] == 1]
    ends2 = [i for i, o in enumerate(t.observations) if o[0] == 2 and o[1] in (0.0, 2.0)]
    for xy in r['samples']:
        assert np.array_equal(xy[idx1 + ends2], t.original_xy[idx1 + ends2])
        assert inv.authority_distance(t, xy)[0] == 0
    assert t.external == (('L', 1.5, 2.2),)


def test_infeasibility_is_attributed_to_its_cause():
    t = inv.preset_target('full_episode_rough')
    tight = hr.run(t, hr.HRSettings(bounds=(0.5, 1.0, -1, 4)))              # x of every point inside [0.5, 1]
    assert tight['status'] == 'infeasible' and 'bounds' in tight['message'] and 'target itself is feasible' in tight['message']
    wide_margin = hr.run(t, hr.HRSettings(bounds=(-1, 4, -1, 4), margin=5.0))
    assert wide_margin['status'] == 'infeasible' and 'margin' in wide_margin['message']


def test_unsupported_run_returns_reason():
    r = hr.run(inv.preset_target('overtaking'), hr.HRSettings())
    assert r['status'] == 'unsupported' and not r['samples']


# ---------------------------------------------------------------- the two methods on the same target
def test_both_methods_reproduce_the_same_target():
    t = inv.preset_target('full_episode_rough')
    bounds = (-1.0, 4.0, -1.0, 4.0)
    course = inv.InverseRun(t, inv.SearchSettings(seed=1, bounds=bounds, step=0.5, budget=10, movable=(1, 2)))
    course.run(40)
    h = hr.run(t, hr.HRSettings(seed=1, n_samples=40, bounds=bounds))
    configs_course = course.snapshots[1:]
    assert configs_course and h['samples']
    for xy in configs_course + h['samples']:
        assert inv.authority_distance(t, xy)[0] == 0
    disp = lambda xys: np.mean([np.hypot(*(xy - t.original_xy).T).max() for xy in xys])
    # both explore; Hit-and-Run moves every free coordinate per sample, the heuristic one observation per move
    assert disp(h['samples']) > 0 and disp(configs_course) > 0
    moved_per_sample = np.mean([(np.hypot(*(xy - t.original_xy).T) > 1e-9).sum() for xy in h['samples']])
    assert moved_per_sample == t.n
