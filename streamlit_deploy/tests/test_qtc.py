"""QTC engine (modules/qtc.py): discrete, centred B21 and C21 observations, symbolisation and validation."""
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
