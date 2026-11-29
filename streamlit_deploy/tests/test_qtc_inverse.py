"""Inverse QTC engine (modules/qtc_inverse.py): walk, duplicates, fixed observations, editor search."""
import dataclasses
import io
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from modules import qtc
from modules import qtc_inverse as qi

warnings.filterwarnings('ignore', category=FutureWarning)
BOUNDS = (-2.0, 14.0, -3.0, 4.0)


def settings(**kw):
    kw.setdefault('bounds', BOUNDS)
    kw.setdefault('sigma', 0.2)
    kw.setdefault('proposals_per_output', 200)
    kw.setdefault('generation_budget', 5)
    return qi.WalkSettings(**kw)


@pytest.fixture(scope='module')
def target():
    return qi.overtaking_target()


# ---------------------------------------------------------------- target
def test_overtaking_target_preserves_the_step2_record(target):
    assert (target.k, target.l) == ('1', '2') and target.variant == 'C21'
    assert target.eps_distance == 0.0 and target.eps_side == 0.0
    assert target.timestamps == tuple(float(i) for i in range(13))
    assert target.tuples[0] is None and target.tuples[-1] is None and target.tuples[8] == '(0, 0, -, +)'
    assert target.coordinate_unit == 'm' and target.time_unit == 's'
    assert target.mode == qtc.CALCULATION_MODE and target.formula_version == qtc.FORMULA_VERSION
    with pytest.raises(dataclasses.FrozenInstanceError):
        target.variant = 'B21'


def test_pair_from_a_multi_object_qtc_target():
    rows = []
    for t in range(6):
        rows += [('c', 1, t, float(t), 0.0), ('c', 2, t, 3.0 + 0.5 * t, 1.0), ('c', 3, t, 10.0, 0.2 * t)]
    df = pd.DataFrame(rows, columns=['config_source', 'obj', 'tst', 'x', 'y'])
    a = qtc.analyse(df, ['c'], [1, 2, 3], 'B21', 0.05)[0]
    qt = qtc.make_target(a, df, 0.05, None, 'm', 's', 'fp', 'test')
    pt, errors = qi.from_qtc_target(qt, '1', '3')
    assert not errors and (pt.k, pt.l) == ('1', '3') and pt.variant == 'B21' and pt.eps_distance == 0.05
    assert pt.tuples == tuple(v for _, v in qt.tuples[1])
    assert qi.from_qtc_target(qt, '3', '1')[1]                     # explicit order: (3, 1) is not a stored pair


# ---------------------------------------------------------------- walk
def test_several_distinct_valid_outputs(target):
    r = qi.WalkRun(target, settings(seed=1))
    assert r.generate() == 5
    outs = r.outputs
    assert len(outs) == 5 and r.message == '5 distinct output(s) generated.'
    for o in outs:
        assert qi.forward_tuples(target, o['K'], o['L']) == target.tuples       # full forward validation
        assert o['max_displacement'] > 0.1
        P = np.r_[o['K'], o['L']]
        assert (P[:, 0] >= BOUNDS[0]).all() and (P[:, 0] <= BOUNDS[1]).all()
    for i in range(5):
        for j in range(i + 1, 5):
            assert np.max(np.abs(outs[i]['K'] - outs[j]['K'])) > 1e-3
    c = r.counts()
    assert c['accepted_moves'] > 0 and c['rejected_symbol_change'] > 0 and c['full_validation_rejections'] == 0


def test_reproducible_with_the_same_seed(target):
    a, b = qi.WalkRun(target, settings(seed=4)), qi.WalkRun(target, settings(seed=4))
    a.generate(), b.generate()
    assert all(np.array_equal(x['K'], y['K']) and np.array_equal(x['L'], y['L']) for x, y in zip(a.outputs, b.outputs))
    c = qi.WalkRun(target, settings(seed=5))
    c.generate()
    assert not np.array_equal(a.outputs[0]['K'], c.outputs[0]['K'])
    a.reset()
    assert not a.outputs and np.array_equal(a.K, target.K0)
    a.generate()
    assert np.array_equal(a.outputs[0]['K'], b.outputs[0]['K'])


def test_exact_zero_symbols_lock_their_observations(target):
    # with eps = 0, the (0, 0, -, +) step at tst 8 needs exact zeros: observations 7, 8, 9 cannot move
    r = qi.WalkRun(target, settings(seed=2, proposals_per_output=500))
    r.generate()
    for o in r.outputs:
        assert np.array_equal(o['K'][7:10], target.K0[7:10]) and np.array_equal(o['L'][7:10], target.L0[7:10])


def test_fixed_observations_and_endpoints(target):
    s = settings(seed=3, fixed_k=(2, 5), fixed_l=(4,), fix_endpoints=True)
    r = qi.WalkRun(target, s)
    r.generate()
    assert r.outputs
    for o in r.outputs:
        assert np.array_equal(o['K'][[0, 2, 5, 12]], target.K0[[0, 2, 5, 12]])
        assert np.array_equal(o['L'][[0, 4, 12]], target.L0[[0, 4, 12]])
    assert (0, 3) in s.free(target) and (0, 2) not in s.free(target) and (1, 12) not in s.free(target)


def test_duplicates_and_no_distinct_alternative(target):
    # every observation fixed: each walk returns the original -> duplicates, no distinct alternative
    s = settings(fixed_k=tuple(range(13)), fixed_l=tuple(range(13)), generation_budget=3)
    r = qi.WalkRun(target, s)
    assert r.generate() == 0
    assert r.message == 'No distinct alternative found within the budget.'
    assert r.counts()['duplicates'] == 3 and all(e['outcome'] == 'duplicate of the original observations' for e in r.log)
    # only one free observation, whose moves all fail: also no distinct output
    free = [i for i in range(13) if i != 8]
    r2 = qi.WalkRun(target, settings(fixed_k=tuple(range(13)), fixed_l=tuple(free), generation_budget=2))
    assert r2.generate() == 0 and r2.counts()['accepted_moves'] == 0


def test_duplicate_of_an_earlier_output(target):
    r = qi.WalkRun(target, settings(seed=6, generation_budget=2))
    r.generate()
    out = r.outputs[0]
    assert r.is_duplicate(out['K'] + 1e-9, out['L']) == 'output 1'
    assert r.is_duplicate(target.K0, target.L0) == 'the original observations'
    assert r.is_duplicate(out['K'] + 1e-3, out['L']) is None


def test_bounds_are_respected(target):
    tight = (-0.5, 12.5, -0.2, 1.2)
    r = qi.WalkRun(target, settings(seed=7, bounds=tight, sigma=0.5))
    r.generate()
    assert r.counts()['rejected_out_of_bounds'] > 0
    for o in r.outputs:
        P = np.r_[o['K'], o['L']]
        assert (P[:, 1] >= -0.2).all() and (P[:, 1] <= 1.2).all()


def test_local_check_equals_full_forward(target):
    rng = np.random.default_rng(0)
    for _ in range(200):
        K, L = target.K0 + rng.normal(scale=0.3, size=(13, 2)), target.L0.copy()
        full = qi.forward_tuples(target, K, L)
        local = qi.local_tuples(target, K, L, range(1, 12), qtc.coincidence_scale(K, L))
        assert all(local[i] == full[i] for i in range(1, 12))


def test_settings_validation(target):
    assert settings(bounds=(5, 1, 0, 1)).validate(target)
    assert settings(bounds=(0, 3, -3, 4)).validate(target)                  # original outside
    assert settings(sigma=0).validate(target) and settings(generation_budget=0).validate(target)
    assert settings(fixed_k=(99,)).validate(target)
    with pytest.raises(ValueError):
        qi.WalkRun(target, settings(sigma=-1))


# ---------------------------------------------------------------- editor search
def test_edited_target_is_solved_and_confirmed(target):
    tu = list(target.tuples)
    tu[8] = '(+, -, -, +)'                      # remove the exact-tie step
    edited = target.edited(tu)
    res = qi.search(edited, target.K0, target.L0, settings(seed=1), iterations=20000)
    assert res['found'] and not res['mismatched_steps']
    assert qi.forward_tuples(edited, res['K'], res['L']) == edited.tuples


def test_unsolved_edited_target_reports_budget_not_impossibility(target):
    tu = list(target.tuples)
    tu[4] = None                                # require exact coincidence of k and l at tst 4
    edited = target.edited(tu)
    res = qi.search(edited, target.K0, target.L0, settings(seed=1), iterations=3000)
    assert not res['found'] and res['mismatched_steps'] and res['violation'] > 0
    assert res['iterations'] == 3000


def test_impossible_edit_with_everything_fixed(target):
    tu = list(target.tuples)
    tu[3] = '(+, +, +, +)'
    edited = target.edited(tu)
    s = settings(fixed_k=tuple(range(13)), fixed_l=tuple(range(13)))
    res = qi.search(edited, target.K0, target.L0, s, iterations=500)
    assert not res['found'] and res['mismatched_steps'] == [3]
    assert np.array_equal(res['K'], target.K0)


def test_edited_target_keeps_endpoints_undefined(target):
    with pytest.raises(ValueError):
        target.edited(['(-, +, -, +)'] + list(target.tuples[1:]))
    with pytest.raises(ValueError):
        target.edited(target.tuples[:-1])


# ---------------------------------------------------------------- exports
def test_exports(target):
    r = qi.WalkRun(target, settings(seed=1, generation_budget=3))
    r.generate()
    df = pd.read_csv(io.StringIO(r.trajectories().to_csv(index=False)))
    assert list(df.columns) == ['config', 'tst', 'obj', 'x', 'y'] and sorted(df.config.unique()) == [0, 1, 2, 3]
    assert len(df) == 4 * 2 * 13
    meta = r.metadata({'source': 'x'})
    json.dumps(meta)
    assert meta['coordinate_unit'] == 'm' and meta['time_unit'] == 's' and meta['variant'] == 'C21'
    assert meta['thresholds']['eps_side_DE'] == 0.0 and meta['pair']['k'] == '1'
    assert meta['target_sequence'][8] == '(0, 0, -, +)' and meta['target_sequence'][0] is None
    assert meta['counts']['distinct_outputs'] == 3 and len(meta['outputs']) == 3
