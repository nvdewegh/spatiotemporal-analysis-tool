"""Inverse PDP engine (modules/pdp_inverse.py): local movement with step halving against the forward PDP."""
import dataclasses
import io
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from modules import pdp_analysis as pdp
from modules import pdp_inverse as inv

warnings.filterwarnings('ignore', category=FutureWarning)


def frame(rows):
    df = pd.DataFrame(rows, columns=['config', 'tst', 'obj', 'x', 'y'])
    df['config_source'] = df['config'].astype(str)
    return df


def target_of(rows, window=1, variant='fundamental', buffer=(0, 0), rough=(0, 0), external=()):
    df = frame(rows)
    t, errors = inv.make_target(df, '1', sorted(df.obj.unique()), df.tst.min(), df.tst.max(), window, variant,
                                buffer, rough, external)
    assert not errors, errors
    return t


def run_of(t, **kw):
    kw.setdefault('bounds', (-50.0, 50.0, -50.0, 50.0))
    return inv.InverseRun(t, inv.SearchSettings(**kw))


COURSE = [(1, 0, 1, 0.0, 0.0), (1, 0, 2, 1.0, 1.0), (1, 0, 3, 4.0, 3.0)]


# ---------------------------------------------------------------- round trip and authority
@pytest.mark.parametrize('key', list(inv.PRESETS))
def test_round_trip_presets(key):
    t = inv.preset_target(key)
    mats, labels, _ = inv.forward(t, t.original_xy)
    assert inv.n_mismatched(inv.mismatches(t, mats)) == 0 and tuple(labels) == t.point_labels
    assert inv.authority_distance(t, t.original_xy)[0] == 0
    assert len(t.matrices) == len(t.timestamps) - t.window + 1


@pytest.mark.parametrize('key', list(inv.PRESETS))
def test_own_matrices_agree_with_forward_evaluator(key):
    t = inv.preset_target(key)
    rng = np.random.default_rng(4)
    agreements = set()
    for i in range(30):
        scale = [0.0, 0.002, 0.05, 0.5, 1.5][i % 5]
        cand = t.original_xy + rng.normal(scale=scale, size=t.original_xy.shape) * (rng.random(t.n) < 0.4)[:, None]
        mats = inv.forward(t, cand)[0]
        k = inv.n_mismatched(inv.mismatches(t, mats))
        dist, comps = inv.authority_distance(t, cand)
        assert (k == 0) == (dist == 0)
        # the evaluator sums |code difference| (1 or 2 per cell) over every window and descriptor
        assert dist == sum(int(np.abs(np.asarray(m) - np.asarray(g)).sum())
                           for cur, tgt in zip(mats, t.matrices) for m, g in zip(cur, tgt))
        agreements.add(k == 0)
    assert agreements == {True, False}


def test_target_is_frozen_and_complete():
    t = inv.preset_target('landmark_buffer')
    with pytest.raises(dataclasses.FrozenInstanceError):
        t.window = 3
    hash(t)
    assert t.variant == 'buffer_rough' and t.buffer == (0.5, 0.5) and t.rough == (0.2, 0.2)
    assert t.external == (('landmark', 2.0, 2.0),) and t.timestamps == (0.0, 1.0, 2.0, 3.0)
    assert [o[:2] for o in t.observations[:3]] == [(1, 0.0), (2, 0.0), (1, 1.0)]     # labelled order: tst, object
    assert 'ext:landmark@0' in t.point_labels[0] and 'ext:landmark@0_L' in t.point_labels[0]
    assert any(lab.endswith('_L') for lab in t.point_labels[0])
    assert t.coordinate_unit == 'm' and t.signature == inv.preset_target('landmark_buffer').signature


# ---------------------------------------------------------------- the course example and halving
def test_course_example_halving():
    t = inv.preset_target('course_12_3')
    r = run_of(t, movable=(2,), step=5, budget=5, bounds=(-1, 8, -1, 5))
    rec = r.step(rows=[1], displacement=(5, 0))
    a = rec['attempts']
    assert (a[0]['dx'], a[0]['by_descriptor']) == (5.0, {'x': 2, 'y': 0})        # (6, 1): x-order fails
    assert a[1]['dx'] == 2.5 and a[1]['mismatched'] == 0
    assert rec['accepted'] and rec['outcome'] == 'accepted after 1 halving'
    assert tuple(r.xy[1]) == (3.5, 1.0) and tuple(r.xy[0]) == (0, 0) and tuple(r.xy[2]) == (4, 3)
    assert tuple(r.last_candidate[0][1]) == (6.0, 1.0)          # the rejected (6, 1) stays available for display


def test_exhausted_search_keeps_previous_configuration():
    t = target_of(COURSE)
    r = run_of(t, movable=(2,), budget=2)
    before = r.xy.copy()
    rec = r.step(rows=[1], displacement=(-40, 0))          # 1 - 40/4 = -9 still < 0: every attempt fails
    assert not rec['accepted'] and len(rec['attempts']) == 3
    assert [a['dx'] for a in rec['attempts']] == [-40, -20, -10]
    assert rec['outcome'] == 'failed: no valid candidate within 2 halvings'
    assert np.array_equal(r.xy, before) and r.counts()['failed_moves'] == 1
    assert r.last_candidate is not None                  # the rejected candidate is still shown


def test_out_of_bounds_attempts_are_halved():
    t = target_of(COURSE)
    r = run_of(t, movable=(2,), budget=4, bounds=(-1, 8, -1, 1.5))
    rec = r.step(rows=[1], displacement=(0, 1.5))           # y 2.5 is outside; 1.75 outside; 1.375 inside
    assert [a['outcome'] for a in rec['attempts'][:2]] == ['outside bounds', 'outside bounds']
    assert rec['accepted'] and r.xy[1, 1] == pytest.approx(1.375)


def test_unchanged_output_is_explicit():
    t = target_of(COURSE)
    r = run_of(t, movable=(2,), budget=5)
    rec = r.step(rows=[1], displacement=(1e-20, 0))
    assert not rec['accepted'] and rec['outcome'] == 'failed: halving no longer changes the coordinates'
    assert rec['attempts'][0]['outcome'].startswith('unchanged') and len(rec['attempts']) == 1


# ---------------------------------------------------------------- exact ties
TIE = [(1, 0, 1, 0.0, 0.0), (1, 0, 2, 2.0, 1.0), (1, 0, 3, 2.0, 3.0)]      # x of objects 2 and 3 are equal


def test_exact_tie_fixes_that_descriptor():
    t = target_of(TIE)
    r = run_of(t, movable=(2,), budget=3)
    assert set(r.tied_descriptors([1])) == {'x'}
    rec = r.step(rows=[1], displacement=(0.3, 0.4))
    assert rec['used_direction'] == (0.0, 0.4) and 'exact tie' in rec['notes'][0]
    assert rec['accepted'] and r.xy[1, 0] == 2.0 and r.xy[1, 1] == pytest.approx(1.4)
    blocked = r.step(rows=[1], displacement=(0.3, 0.0))
    assert not blocked['accepted'] and blocked['attempts'] == [] and blocked['outcome'].startswith('blocked')


def test_moving_both_tied_points_together_keeps_the_tie():
    t = target_of(TIE)
    r = run_of(t, movable=(2, 3), budget=3)
    assert r.tied_descriptors([1, 2]) == {}
    rec = r.step(rows=[1, 2], displacement=(0.5, 0.0))
    assert rec['accepted'] and r.xy[1, 0] == r.xy[2, 0] == 2.5


def test_rough_tolerance_is_not_an_exact_tie():
    t = target_of(TIE, variant='rough', rough=(0.1, 0.1))
    r = run_of(t, movable=(2,), budget=3)
    assert r.tied_descriptors([1]) == {}
    rec = r.step(rows=[1], displacement=(0.08, 0.0))         # stays within the rough band
    assert rec['accepted'] and r.xy[1, 0] == pytest.approx(2.08)


# ---------------------------------------------------------------- rigid blocks
def test_rigid_block_translation():
    rows = [(1, t, 1, float(t), 0.3 * t * t) for t in range(5)] + [(1, t, 2, 10.0, 5.0) for t in range(5)]
    t = target_of(rows, window=5)
    r = run_of(t, mode='block', block_length=5, movable=(1,), budget=0)
    block = r.block_rows(1, 0)
    assert len(block) == 5 and all(t.observations[i][0] == 1 for i in block)
    rec = r.step(rows=block, displacement=(1.0, 0.1))
    assert rec['accepted']
    assert np.allclose(r.xy[block] - t.original_xy[block], [1.0, 0.1])          # every point moved by the same vector
    assert np.array_equal(r.xy[[i for i in range(t.n) if i not in block]], t.original_xy[[i for i in range(t.n) if i not in block]])
    single = run_of(t, movable=(1,), budget=0).step(rows=[block[2]], displacement=(1.0, 0.1))
    assert not single['accepted']                                                # the same move of one point breaks the order


def test_block_selection_is_seeded():
    t = inv.preset_target('overtaking')
    a = run_of(t, mode='block', block_length=3, seed=7, bounds=(-2, 14, -3, 4), step=1.0)
    b = run_of(t, mode='block', block_length=3, seed=7, bounds=(-2, 14, -3, 4), step=1.0)
    a.run(15), b.run(15)
    assert a.history_table().equals(b.history_table()) and np.array_equal(a.xy, b.xy)
    for rec in a.history:
        obs = [t.observations[i] for i in rec['rows']]
        assert len({o[0] for o in obs}) == 1 and len(obs) == 3                 # one object, 3 consecutive
    a.reset()
    assert np.array_equal(a.xy, t.original_xy) and not a.history


# ---------------------------------------------------------------- buffers and landmarks
TWO = [(1, 0, 1, 0.0, 0.0), (1, 0, 2, 1.0, 0.0)]


def test_buffer_margin_rejects_a_move_the_fundamental_accepts():
    fund = run_of(target_of(TWO), movable=(2,), budget=0)
    buf = run_of(target_of(TWO, variant='buffer', buffer=(0.4, 0.0)), movable=(2,), budget=0)
    assert fund.step(rows=[1], displacement=(-0.5, 0))['accepted']               # 0.5 > 0: order kept
    rec = buf.step(rows=[1], displacement=(-0.5, 0))                              # 0.5 - 0.4 < 0 + 0.4: margins swap
    assert not rec['accepted'] and rec['attempts'][0]['by_descriptor']['x'] > 0


def test_buffer_subpoints_regenerated_from_moved_observations():
    t = target_of(TWO, variant='buffer', buffer=(0.4, 0.2))
    r = run_of(t, movable=(2,), budget=0)
    assert r.step(rows=[1], displacement=(1.0, 0.0))['accepted']
    df = inv._frame(t, r.xy, with_index=True)
    buffered = pdp.apply_buffer_to_trajectories(df, 0.4, 0.2)
    sub = buffered[buffered['_obs'] == 1].set_index('sub_type')
    assert sub.loc['left', 'x'] == pytest.approx(1.6) and sub.loc['right', 'x'] == pytest.approx(2.4)
    assert sub.loc['top', 'y'] == pytest.approx(0.2)
    mats, labels, _ = inv.forward(t, r.xy)
    assert labels[0] == t.point_labels[0] and inv.n_mismatched(inv.mismatches(t, mats)) == 0


def test_external_landmarks_stay_fixed_and_constrain():
    t = target_of(TWO, external=(('L', 0.5, 5.0),))
    r = run_of(t, movable=(1, 2), budget=0)
    rec = r.step(rows=[0], displacement=(1.0, 0.0))            # object 1 to x = 1.0 passes the landmark x = 0.5
    assert not rec['accepted']
    r.run(30)
    assert t.external == (('L', 0.5, 5.0),)
    mats, labels, rows = inv.forward(t, r.xy)
    i = list(labels[0]).index('ext:L@0')
    assert np.isnan(rows[0][i])                                  # never an indexed (movable) observation
    lt = inv.preset_target('landmark_buffer')
    lr = run_of(lt, movable=(1, 2), bounds=(-2, 6, -2, 6), step=0.8, budget=6, seed=2)
    lr.run(20)
    assert lr.counts()['accepted_moves'] > 0 and inv.authority_distance(lt, lr.xy)[0] == 0


# ---------------------------------------------------------------- validation and support
@pytest.mark.parametrize('system', ['R2', 'R4', 'C4'])
def test_unsupported_reference_systems(system):
    ok, reason = inv.supported(system, 'fundamental')
    assert not ok and 'verified' in reason and 'G2' in reason
    t, errors = inv.make_target(frame(COURSE), '1', [1, 2, 3], 0, 0, 1, 'fundamental', reference_system=system)
    assert t is None and errors == [reason]


def test_target_validation():
    df = frame(COURSE + [(1, 0, 2, 9.0, 9.0)])
    assert 'exactly one' in inv.make_target(df, '1', [1, 2, 3], 0, 0, 1, 'fundamental')[1][0]
    df = frame([(1, 0, 1, 0.0, 0.0), (1, 1, 1, 1.0, 0.0), (1, 0, 2, 1.0, 1.0)])
    assert 'exactly one' in inv.make_target(df, '1', [1, 2], 0, 1, 1, 'fundamental')[1][0]
    assert 'window length' in inv.make_target(frame(COURSE), '1', [1, 2, 3], 0, 0, 2, 'fundamental')[1][0]
    assert inv.make_target(frame(COURSE), '1', [1, 2, 3], 0, 0, 1, 'buffer', buffer=(-1, 0))[1]
    big = [(1, t, o, float(t), float(o)) for t in range(30) for o in range(5)]
    assert 'At most' in inv.make_target(frame(big), '1', list(range(5)), 0, 29, 1, 'fundamental')[1][0]


def test_search_settings_validation():
    t = target_of(COURSE)
    assert inv.SearchSettings(bounds=(5, 1, 0, 1)).validate(t)
    assert inv.SearchSettings(bounds=(-10, 10, -10, 10), budget=99).validate(t)
    assert inv.SearchSettings(bounds=(2, 10, -10, 10)).validate(t)            # original outside the bounds
    assert inv.SearchSettings(bounds=(-10, 10, -10, 10), movable=(9,)).validate(t)
    with pytest.raises(ValueError):
        inv.InverseRun(t, inv.SearchSettings(step=0))


# ---------------------------------------------------------------- exports and stale settings
def test_exports():
    t = inv.preset_target('overtaking')
    r = run_of(t, bounds=(-2, 14, -3, 4), step=1.0, seed=5)
    r.run(10)
    df = pd.read_csv(io.StringIO(r.trajectories_csv()))
    assert list(df.columns) == ['config', 'tst', 'obj', 'x', 'y']
    k = r.counts()['distinct_configurations']
    assert sorted(df.config.unique()) == list(range(k + 1)) and len(df) == (k + 1) * t.n
    orig = df[df.config == 0].sort_values(['tst', 'obj'])
    assert np.allclose(orig[['x', 'y']].to_numpy(), t.original_xy)
    for c in range(1, k + 1):
        xy = df[df.config == c].sort_values(['tst', 'obj'])[['x', 'y']].to_numpy()
        assert inv.authority_distance(t, xy)[0] == 0
    meta = r.metadata({'source': 'x'})
    json.dumps(meta)
    assert meta['coordinate_unit'] == 'm' and meta['time_unit'] == 's' and meta['target_signature'] == t.signature
    assert meta['search']['seed'] == 5 and meta['counts']['moves'] == 10 and meta['formula_version'] == inv.FORMULA_VERSION


def test_run_signature_changes_with_settings():
    a = inv.SearchSettings(bounds=(-1, 8, -1, 5), budget=5)
    assert a == inv.SearchSettings(bounds=(-1, 8, -1, 5), budget=5)
    assert a != dataclasses.replace(a, budget=4) and a != dataclasses.replace(a, seed=2)
    assert inv.preset_target('course_12_3').signature != inv.preset_target('overtaking').signature
