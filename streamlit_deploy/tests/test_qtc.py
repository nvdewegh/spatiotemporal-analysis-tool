"""QTC engine (modules/qtc.py): discrete, centred B21 and C21 observations, symbolisation and validation."""
import io
import numpy as np
import pandas as pd
import pytest

from modules import qtc


def line(p0, v, n=6):
    return np.array(p0, float) + np.outer(np.arange(n), v)


def tuples(K, L, variant='C21', eps=0.0, eps_side=None):
    return qtc.compute(K, L, variant, eps, eps_side).tuples


K0, L0 = (0.0, 0.0), (10.0, 0.0)      # k on the left, l on the right; the line k -> l points along +x


# ---------------------------------------------------------------- basic motion

def test_both_approaching():
    assert set(tuples(line(K0, (1, 0)), line(L0, (-1, 0)), 'B21')) == {'(-, -)'}


def test_both_separating():
    assert set(tuples(line(K0, (-1, 0)), line(L0, (1, 0)), 'B21')) == {'(+, +)'}


def test_stationary_pair_is_all_zero():
    assert set(tuples(line(K0, (0, 0)), line(L0, (0, 0)))) == {'(0, 0, 0, 0)'}


def test_one_moving_other_stationary():
    assert set(tuples(line(K0, (1, 0)), line(L0, (0, 0)))) == {'(-, 0, 0, 0)'}


def test_constant_separation_translation_along_pair_line_is_minus_plus():
    # k follows l at a constant distance: k approaches l's position, l moves away from k's position
    K, L = line(K0, (1, 0)), line(L0, (1, 0))
    assert np.allclose(np.hypot(*(L - K).T), 10)
    assert set(tuples(K, L, 'B21')) == {'(-, +)'}
    assert set(tuples(K, L, 'C21')) == {'(-, +, 0, 0)'}


def test_lateral_motion_left_and_right():
    # y upwards: +y is to the left of k -> l (along +x) and to the right of l -> k (along -x)
    res = qtc.compute(line(K0, (0, 1)), line(L0, (0, 0)), 'C21')
    assert set(res.tuples) == {'(+, 0, -, 0)'}          # moving sideways increases the distance slightly
    assert set(tuples(line(K0, (0, -1)), line(L0, (0, 0)))) == {'(+, 0, +, 0)'}
    assert set(tuples(line(K0, (0, 0)), line(L0, (0, 1)))) == {'(0, +, 0, +)'}
    assert set(tuples(line(K0, (0, 0)), line(L0, (0, -1)))) == {'(0, +, 0, -)'}


def test_parallel_sideways_translation():
    # both move +y side by side: k to its left, l to its right; the distance to the other's current
    # position is the same one step before and after, so A and B are 0
    assert set(tuples(line(K0, (0, 1)), line(L0, (0, 1)))) == {'(0, 0, -, +)'}


def test_invariant_under_rotation_translation_and_scale():
    rng = np.random.default_rng(3)
    K, L = rng.normal(size=(12, 2)), rng.normal(size=(12, 2)) + 3
    a = np.deg2rad(37)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    f = lambda P: 2.5 * P @ R.T + [100, -40]
    assert tuples(K, L) == tuples(f(K), f(L))


def test_pair_reversal_swaps_components():
    rng = np.random.default_rng(7)
    K, L = rng.normal(size=(15, 2)), rng.normal(size=(15, 2)) + 2
    kl = qtc.compute(K, L, 'C21').table
    lk = qtc.compute(L, K, 'C21').table
    for a, b in (('qA', 'qB'), ('qB', 'qA'), ('qD', 'qE'), ('qE', 'qD')):
        assert list(kl[a].iloc[1:-1]) == list(lk[b].iloc[1:-1])
    np.testing.assert_allclose(kl[['A', 'B', 'D', 'E']].iloc[1:-1].to_numpy(),
                               lk[['B', 'A', 'E', 'D']].iloc[1:-1].to_numpy())


def test_matches_source_formula_on_example():
    # hand-computed from stepVals at step 1 of K = (0,0),(1,1),(3,1); L = (4,0),(4,2),(5,5)
    K = np.array([[0, 0], [1, 1], [3, 1]], float)
    L = np.array([[4, 0], [4, 2], [5, 5]], float)
    A, B, D, E = qtc.component_values(K, L)[1]
    assert A == pytest.approx(np.hypot(1, 1) - np.hypot(4, 2))
    assert B == pytest.approx(np.hypot(4, 4) - np.hypot(3, 1))
    u = np.array([3, 1]) / np.hypot(3, 1)
    assert D == pytest.approx(-(u[0] * 1 - u[1] * 3))
    assert E == pytest.approx(u[0] * 5 - u[1] * 1)


# ---------------------------------------------------------------- lengths and endpoints

@pytest.mark.parametrize('n', [3, 4, 8, 50])
def test_arbitrary_length_endpoints_undefined(n):
    res = qtc.compute(line(K0, (1, 0), n), line(L0, (-1, 0), n), 'B21')
    assert len(res.table) == n and len(res.tuples) == n - 2
    assert res.table['tuple'].iloc[0] is None and res.table['tuple'].iloc[-1] is None
    assert res.table[['A', 'B']].iloc[[0, -1]].isna().all().all()


def test_too_short_raises():
    with pytest.raises(ValueError, match='At least 3'):
        qtc.compute(line(K0, (1, 0), 2), line(L0, (1, 0), 2))


# ---------------------------------------------------------------- symbolisation and thresholds

def test_symbol_rule_boundaries():
    assert qtc.symbol(0.5, 0.5) == '0' and qtc.symbol(-0.5, 0.5) == '0'
    assert qtc.symbol(0.5000001, 0.5) == '+' and qtc.symbol(-0.5000001, 0.5) == '-'
    assert qtc.symbol(0.0, 0.0) == '0' and qtc.symbol(1e-15, 0.0) == '+'
    assert qtc.symbol(np.nan, 1) is None


def test_threshold_boundary_in_compute():
    # k moves 0.25 per interval towards a stationary l: A = -0.5 over two intervals
    K, L = line(K0, (0.25, 0)), line(L0, (0, 0))
    assert set(tuples(K, L, 'B21', 0.5)) == {'(0, 0)'}          # |A| == eps -> 0
    assert set(tuples(K, L, 'B21', 0.4999)) == {'(-, 0)'}
    assert set(tuples(K, L, 'B21', 0.0)) == {'(-, 0)'}


def test_separate_side_threshold():
    K, L = line(K0, (0, 0.25)), line(L0, (0, 0))               # lateral displacement 0.5 per two intervals
    assert set(tuples(K, L, 'C21', 0.1, 0.5)) == {'(0, 0, 0, 0)'}   # A tiny (+0.0125) and |D| == eps
    assert set(tuples(K, L, 'C21', 0.0, 0.49)) == {'(+, 0, -, 0)'}


@pytest.mark.parametrize('eps', [-0.1, np.nan, np.inf, True, 'x'])
def test_invalid_threshold(eps):
    with pytest.raises(ValueError):
        qtc.compute(line(K0, (1, 0)), line(L0, (1, 0)), 'B21', eps)


def test_invalid_variant_and_shapes():
    with pytest.raises(ValueError, match='variant'):
        qtc.compute(line(K0, (1, 0)), line(L0, (1, 0)), 'C22')
    with pytest.raises(ValueError, match='shape'):
        qtc.compute(line(K0, (1, 0), 5), line(L0, (1, 0), 6))


def test_non_finite_coordinates_rejected():
    K = line(K0, (1, 0))
    K[2, 1] = np.nan
    with pytest.raises(ValueError, match='finite'):
        qtc.compute(K, line(L0, (1, 0)))


def test_coincident_points_leave_side_undefined():
    K = line((0, 0), (1, 0), 5)
    L = line((4, 0), (-1, 0), 5)                 # they meet at (2, 0) at step 2
    res = qtc.compute(K, L, 'C21')
    row = res.table.iloc[2]
    assert np.isfinite(row['A']) and np.isnan(row['D']) and np.isnan(row['E'])
    assert row['tuple'] is None and res.warnings
    assert qtc.compute(K, L, 'B21').tuples[1] == '(0, 0)'    # passing through: symmetric distances


# ---------------------------------------------------------------- validation of data frames

def frame(rows):
    return pd.DataFrame(rows, columns=['config_source', 'obj', 'tst', 'x', 'y'])


def pair_rows(times_k, times_l=None, cfg='c1'):
    times_l = times_k if times_l is None else times_l
    return ([(cfg, 1, t, float(t), 0.0) for t in times_k] + [(cfg, 2, t, 30.0 - t, 0.0) for t in times_l])


def test_prepare_pair_valid_and_unordered():
    rows = pair_rows([0, 2, 4, 6, 8])
    df = frame(rows[::-1])
    tst, K, L, errors = qtc.prepare_pair(df, 'c1', 1, 2)
    assert not errors and list(tst) == [0, 2, 4, 6, 8]
    assert set(qtc.compute(K, L, 'B21', 0, tst=tst).tuples) == {'(-, -)'}


def test_prepare_pair_time_window():
    tst, K, L, errors = qtc.prepare_pair(frame(pair_rows(range(10))), 'c1', 1, 2, 2, 6)
    assert not errors and list(tst) == [2, 3, 4, 5, 6]


@pytest.mark.parametrize('rows, message', [
    (pair_rows([0, 1, 2, 4, 5]), 'not equally spaced'),
    (pair_rows([0, 1, 2, 3], [0, 1, 3, 4]), 'same timestamps'),
    (pair_rows([0, 1, 2, 2, 3]), 'more than one observation'),
    (pair_rows([0, 1]), 'At least 3'),
    (pair_rows([0, 1, 2]) + [('c1', 1, 3, np.nan, 0.0), ('c1', 2, 3, 0.0, 0.0)], 'non-finite'),
    (pair_rows([0, 1, 2], cfg='other'), 'no observations'),
])
def test_prepare_pair_rejects(rows, message):
    tst, K, L, errors = qtc.prepare_pair(frame(rows), 'c1', 1, 2)
    assert K is None and any(message in e for e in errors), errors


def test_prepare_pair_same_object():
    assert qtc.prepare_pair(frame(pair_rows([0, 1, 2])), 'c1', 1, 1)[3]


# ================================================================ step 2: all pairs, matrices, events, targets
import dataclasses
import json


def preset_frame():
    df = qtc.overtaking_preset()
    df['config_source'] = df['config'].astype(str)
    return df


def three_objects(gap_obj=None):
    rows = []
    for t in range(8):
        rows += [('c', 3, t, 10.0 - t, 0.0), ('c', 1, t, 0.0, 0.0), ('c', 2, t, 5.0, 3.0)]
    df = frame(rows)
    if gap_obj is not None:
        df = df[~((df.obj == gap_obj) & (df.tst == 4))]
    return df


def test_ordered_pairs_and_stable_identity():
    assert qtc.object_order([10, 2, 1]) == [1, 2, 10]               # numeric, not '10' < '2'
    assert qtc.object_order(['b', 'a']) == ['a', 'b']
    assert qtc.ordered_pairs([3, 1, 2]) == [(1, 2), (1, 3), (2, 3)]


def test_analyse_all_pairs_and_matrix_reversal():
    a = qtc.analyse(three_objects(), ['c'], [1, 2, 3], 'C21')[0]
    assert [(p.k, p.l) for p in a.pairs] == [(1, 2), (1, 3), (2, 3)]
    m = a.matrix_at(3.0)
    assert m.loc['1', '3'] == '(0, -, 0, 0)'                       # object 3 approaches object 1
    assert m.loc['3', '1'] == qtc.reverse_tuple('(0, -, 0, 0)', 'C21') == '(-, 0, 0, 0)'
    assert m.loc['2', '2'] == '·'
    direct = qtc.compute(three_objects().query('obj == 3').sort_values('tst')[['x', 'y']].to_numpy(),
                         three_objects().query('obj == 1').sort_values('tst')[['x', 'y']].to_numpy(), 'C21')
    assert direct.tuples[2] == m.loc['3', '1']                      # computing (3, 1) directly agrees


def test_endpoints_are_undefined_not_neutral():
    a = qtc.analyse(three_objects(), ['c'], [1, 2], 'B21')[0]       # 1 and 2 are both stationary: all 0
    assert a.pair(1, 2).at(0.0)[:2] == (None, 'endpoint')
    assert a.pair(1, 2).at(1.0)[:2] == ('(0, 0)', 'defined')
    assert a.matrix_at(0.0).loc['1', '2'] == qtc.UNDEFINED
    assert a.valid_timestamps() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_invalid_pair_is_undefined_and_others_still_computed():
    a = qtc.analyse(three_objects(gap_obj=3), ['c'], [1, 2, 3], 'B21')[0]
    assert a.pair(1, 3).result is None and a.pair(1, 3).errors
    assert a.pair(1, 2).result is not None
    assert a.matrix_at(2.0).loc['1', '3'] == qtc.UNDEFINED
    assert a.pair(1, 3).at(2.0)[1] == 'invalid pair'


def test_numerical_to_display_consistency():
    rng = np.random.default_rng(11)
    rows = [('c', o, t, *rng.normal(size=2) * 3 + o) for o in (1, 2, 3) for t in range(10)]
    a = qtc.analyse(frame(rows), ['c'], [1, 2, 3], 'C21', 0.3, 0.2)[0]
    lt = a.long_table()
    for _, r in lt[lt.status == 'defined'].iterrows():
        syms = [qtc.symbol(r[c], 0.3 if c in 'AB' else 0.2) for c in 'ABDE']
        assert [r[f'q{c}'] for c in 'ABDE'] == syms
        assert r['tuple'] == qtc.tuple_text(syms)
    seq = a.matrix_sequence()
    for _, r in seq.iterrows():
        for p in a.pairs:
            assert r[p.label] == (p.at(r['tst'])[0] or qtc.UNDEFINED)


def test_event_compression_preset():
    a = qtc.analyse(preset_frame(), ['1'], [1, 2], 'C21')[0]
    ev = a.events()
    assert list(ev['1–2']) == ['(-, +, -, +)', '(0, 0, -, +)', '(+, -, -, +)']
    assert list(ev.start_tst) == [1, 8, 9] and list(ev.end_tst) == [7, 8, 11]
    assert list(ev.n_observations) == [7, 1, 3] and list(ev.sampled_span) == [6, 0, 2]
    assert ev.n_observations.sum() == len(a.valid_timestamps())     # support is retained exactly
    assert list(ev.next_start_tst[:2]) == [8, 9] and pd.isna(ev.next_start_tst.iloc[-1])


def test_events_with_undefined_entries():
    # k reaches l at tst 3 and passes: tst 3 has no defined tuple, so it belongs to no event
    K = line((0, 0), (1, 0), 7)
    L = line((3, 0), (0, 0), 7)
    rows = [('c', 1, t, *K[t]) for t in range(7)] + [('c', 2, t, *L[t]) for t in range(7)]
    ev = qtc.analyse(frame(rows), ['c'], [1, 2], 'C21')[0].events()
    assert list(ev.start_tst) == [1, 4] and list(ev.end_tst) == [2, 5] and list(ev.next_start_tst[:1]) == [4]
    # with a third object the matrix at tst 3 is valid but contains 'undefined': its own event
    rows += [('c', 3, t, 0.0, 9.0) for t in range(7)]
    a = qtc.analyse(frame(rows), ['c'], [1, 2, 3], 'C21')[0]
    ev = a.events()
    mid = ev[ev.start_tst == 3].iloc[0]
    assert mid['1–2'] == qtc.UNDEFINED and mid.n_observations == 1
    assert a.matrix_at(3.0).loc['1', '2'] == qtc.UNDEFINED and a.matrix_at(3.0).loc['1', '3'] != qtc.UNDEFINED


def test_workload_limits():
    rows = [('c', o, t, float(o), float(t)) for o in range(qtc.MAX_OBJECTS_PER_CONFIG + 1) for t in range(3)]
    with pytest.raises(qtc.WorkloadError, match='objects per configuration'):
        qtc.analyse(frame(rows), ['c'], list(range(20)))
    # no limit on the number of configurations: 26 small ones are fine
    many = frame([(f'x{i}', o, t, float(o), float(t)) for i in range(26) for o in range(2) for t in range(5)])
    assert len(qtc.analyse(many, [f'x{i}' for i in range(26)], [0, 1])) == 26
    # the pair-observation budget still applies
    n_t = qtc.MAX_PAIR_OBSERVATIONS // 45 + 1
    big = frame([('b', o, t, float(o), float(t)) for o in range(10) for t in range(n_t)])
    with pytest.raises(qtc.WorkloadError, match='pair observations'):
        qtc.analyse(big, ['b'], list(range(10)))


def test_derived_tables_are_computed_once_and_not_shared():
    a = qtc.analyse(preset_frame(), ['1'], [1, 2], 'C21')[0]
    first = a.events()
    first.iloc[0, 0] = 'changed'
    assert a.events().iloc[0, 0] != 'changed'
    assert set(a._cache) >= {'events', 'matrix_sequence', 'valid_timestamps'}


def test_exports_carry_metadata():
    df = preset_frame()
    analyses = qtc.analyse(df, ['1'], [1, 2], 'C21', 0.1, 0.05)
    meta = qtc.export_metadata('C21', 0.1, 0.05, 'm', 's', {'source': 'example', 'dataset_fingerprint': 'abc'})
    obs = pd.read_csv(io.StringIO(qtc.observations_csv(analyses, meta)))
    for col in ('variant', 'formula_version', 'eps_distance_AB', 'eps_side_DE', 'coordinate_unit', 'time_unit',
                'pair_ordering', 'dataset', 'dataset_fingerprint', 'tst', 'k', 'l', 'status'):
        assert col in obs.columns, col
    assert set(obs.variant) == {'C21'} and set(obs.coordinate_unit) == {'m'}
    assert set(obs.formula_version) == {qtc.FORMULA_VERSION}
    assert obs.loc[obs.status == 'endpoint', 'tuple'].isna().all()   # undefined stays empty, never '0'
    ev = pd.read_csv(io.StringIO(qtc.events_csv(analyses, meta)))
    assert list(ev.tuple) == ['(-, +, -, +)', '(0, 0, -, +)', '(+, -, -, +)'] and 'sampled_span' in ev
    j = json.loads(qtc.analysis_json(analyses, meta))
    assert j['variant'] == 'C21' and j['thresholds']['eps_side_DE'] == 0.05 and j['time_unit'] == 's'
    assert j['pair_ordering'] == qtc.PAIR_ORDERING and j['provenance']['source'] == 'example'
    assert j['configurations'][0]['timestamps'][0] == 0 and len(j['configurations'][0]['events']) == 3
    b21 = qtc.export_metadata('B21', 0.1, 0.05, 'unknown', 'unknown', {})
    assert b21['thresholds']['eps_side_DE'] is None and b21['coordinate_unit'] == 'unknown'


def test_target_record_is_immutable_and_complete():
    df = preset_frame()
    a = qtc.analyse(df, ['1'], [1, 2], 'C21', 0.0, 0.0)[0]
    t = qtc.make_target(a, df, 0.0, 0.0, 'm', 's', 'fp123', 'example')
    with pytest.raises(dataclasses.FrozenInstanceError):
        t.variant = 'B21'
    assert t.objects == ('1', '2') and t.pairs == (('1', '2'),)
    assert len(t.observations) == 2 and len(t.observations[0]) == 13 and t.observations[0][3] == (3.0, 3.0, 1.0)
    assert t.timestamps == tuple(float(i) for i in range(13)) and t.sampling_step == 1.0
    assert t.support[0] == tuple(float(i) for i in range(1, 12))
    assert t.tuples[0][0] == (0.0, None) and t.tuples[0][8] == (8.0, '(0, 0, -, +)')
    assert (t.dataset_fingerprint, t.coordinate_unit, t.time_unit) == ('fp123', 'm', 's')
    assert t.formula_version == qtc.FORMULA_VERSION and t.mode == qtc.CALCULATION_MODE
    hash(t)                                                          # only hashable (immutable) parts
    assert json.loads(t.to_json())['eps_side'] == 0.0
    t2 = qtc.make_target(qtc.analyse(df, ['1'], [1, 2], 'C21', 0.5, 0.0)[0], df, 0.5, 0.0, 'm', 's', 'fp123', 'x')
    assert t2.signature != t.signature


def test_explanations_match_symbols():
    assert 'towards' in qtc.explain_component('A', -0.4, '-', 1, 2, 0.1, 'm')
    assert 'away from' in qtc.explain_component('B', 0.4, '+', 1, 2, 0.1, 'm')
    assert 'keeps its distance' in qtc.explain_component('A', 0.05, '0', 1, 2, 0.1, 'm')
    assert 'left' in qtc.explain_component('D', -1, '-', 1, 2, 0, 'm')
    assert 'right' in qtc.explain_component('E', 1, '+', 1, 2, 0, 'm')
    assert 'not the neutral 0' in qtc.explain_component('A', None, None, 1, 2, 0, 'm')
    assert 'unit unknown' in qtc.explain_component('A', -1, '-', 1, 2, 0, 'unknown')


def test_overtaking_preset_is_explicit():
    df = qtc.overtaking_preset()
    assert list(df.columns) == ['config', 'tst', 'obj', 'x', 'y'] and set(df.obj) == {1, 2}
    assert np.allclose(np.diff(sorted(df.tst.unique())), qtc.OVERTAKING_META['sampling_interval'])
    assert qtc.OVERTAKING_META['coordinate_unit'] == 'm' and qtc.OVERTAKING_META['time_unit'] == 's'
