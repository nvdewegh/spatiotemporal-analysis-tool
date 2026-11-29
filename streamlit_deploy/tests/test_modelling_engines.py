"""
Numerical checks of the Modelling engines (Game of Life / CA experiments, ant foraging, pedestrian corridor)
and of the settings/CSV round trips. Run from streamlit_deploy/ (PYTHONPATH=.).
"""
import json

import numpy as np
import pandas as pd
import pytest

from modules import modelling_ca as ca, modelling_ants as ants, modelling_pedestrians as ped, modelling_io as mio


def grid_from(cells, h, w):
    g = np.zeros((h, w), dtype=np.uint8)
    for r, c in cells:
        g[r, c] = 1
    return g


def life(**kw):
    return ca.CAConfig(**{'preset': 'empty', 'height': 30, 'width': 40, **kw})


# ------------------------------------------------------------------------------------------ Game of Life
def test_course_blinker_exact():
    run = ca.CARun(ca.CAConfig())
    assert ca.live_cells(run.grid) == [(1, 1), (1, 2), (1, 3)]
    run.advance(1)
    assert ca.live_cells(run.grid) == [(0, 2), (1, 2), (2, 2)]
    run.advance(1)
    assert np.array_equal(run.grid, run.initial)
    assert run.recurrence == (0, 2)


def test_block_blinker_glider():
    b = ca.CARun(ca.CAConfig(preset='block', height=8, width=8))
    b.advance(5)
    assert np.array_equal(b.grid, b.initial)
    k = ca.CARun(ca.CAConfig(preset='blinker', height=7, width=7))
    k.advance(1)
    assert not np.array_equal(k.grid, k.initial)
    k.advance(1)
    assert np.array_equal(k.grid, k.initial)
    g = ca.CARun(ca.CAConfig(preset='glider', height=20, width=20))
    g.advance(4)
    assert ca.translation_between(g.initial, g.grid) == (1, 1)
    assert not np.array_equal(g.initial, g.grid)       # translated, not an exact recurrence


def test_birth_survival_death_rules():
    cfg = life(height=5, width=5)
    lone = ca.step(grid_from([(2, 2)], 5, 5), cfg)
    assert lone.sum() == 0                                           # underpopulation
    born = ca.step(grid_from([(1, 1), (1, 3), (3, 2)], 5, 5), cfg)
    assert born[2, 2] == 1                                           # exactly three neighbours
    crowd = grid_from([(2, 2), (1, 1), (1, 2), (1, 3), (2, 1)], 5, 5)
    assert ca.neighbour_counts(crowd)[2, 2] == 4
    assert ca.step(crowd, cfg)[2, 2] == 0                            # overcrowding
    assert ca.rule_applied(1, 4, {3}, {2, 3}) == 'death by overcrowding'
    assert ca.rule_applied(1, 1, {3}, {2, 3}) == 'death by underpopulation'


def test_synchronous_uses_old_snapshot():
    g = grid_from([(1, 1), (1, 2), (1, 3)], 3, 5)
    before = g.copy()
    new = ca.step(g, ca.CAConfig())
    assert np.array_equal(g, before) and new is not g
    # Sequential row-major differs from synchronous for the same start
    seq = ca.step(g, ca.CAConfig(update='row_major'))
    assert not np.array_equal(seq, new)


def test_sequential_definitions():
    g = grid_from([(1, 1), (1, 2), (1, 3)], 3, 5)
    # Row-major by hand: visit (0,0)..(2,4), applying every update immediately
    manual = g.copy()
    for r in range(3):
        for c in range(5):
            n = ca.neighbour_counts(manual)[r, c]
            manual[r, c] = ca.next_state_of(manual[r, c], n, {3}, {2, 3})
    assert np.array_equal(ca.step(g, ca.CAConfig(update='row_major')), manual)
    cfg = ca.CAConfig(preset='random', height=20, width=20, update='random_sequential', seed=5)
    a, b = ca.CARun(cfg), ca.CARun(cfg)
    a.advance(7)
    b.advance(3)
    b.advance(4)
    assert np.array_equal(a.grid, b.grid)                            # batches = uninterrupted
    a.reset()
    assert np.array_equal(a.grid, a.initial) and a.generation == 0
    a.advance(7)
    assert np.array_equal(a.grid, b.grid)                            # reset also resets the generator


def test_random_initialisation_repeatable():
    cfg = ca.CAConfig(preset='random', height=30, width=30, seed=11, density=0.4)
    assert np.array_equal(ca.initial_grid(cfg), ca.initial_grid(cfg))
    assert not np.array_equal(ca.initial_grid(cfg), ca.initial_grid(ca.CAConfig(**{**cfg.__dict__, 'seed': 12})))
    assert 0.3 < ca.initial_grid(cfg).mean() < 0.5


def test_neighbourhoods_and_boundaries():
    g = np.ones((7, 7), dtype=np.uint8)
    assert ca.neighbour_counts(g, 'moore')[3, 3] == 8
    assert ca.neighbour_counts(g, 'von_neumann')[3, 3] == 4
    assert ca.neighbour_counts(g, 'moore_ext', 2)[3, 3] == 24
    assert ca.neighbour_counts(g, 'moore_ext', 3)[3, 3] == 48
    assert ca.neighbour_counts(g, 'moore')[0, 0] == 3                # bounded corner
    assert ca.neighbour_counts(g, 'moore', boundary='toroidal')[0, 0] == 8
    one = grid_from([(0, 0)], 5, 5)
    t = ca.neighbour_counts(one, boundary='toroidal')
    assert t[4, 4] == 1 and t[0, 0] == 0                             # wraps, centre never counts itself
    # Smallest legal toroidal grid: every wrapped neighbour distinct
    small = np.ones((5, 5), dtype=np.uint8)
    assert (ca.neighbour_counts(small, 'moore_ext', 2, 'toroidal') == 24).all()
    assert ca.validate(ca.CAConfig(preset='empty', height=4, width=4, neighbourhood='moore_ext', radius=2,
                                   boundary='toroidal'))
    assert ca.validate(ca.CAConfig(preset='empty', height=2, width=5, boundary='toroidal'))
    assert ca.validate(ca.CAConfig(preset='empty', height=9, width=9, neighbourhood='von_neumann', birth=(5,)))
    assert ca.validate(ca.CAConfig(preset='gosper_gun', height=10, width=20))   # would crop: refused


def test_gosper_gun_emits_gliders():
    run = ca.CARun(ca.CAConfig(preset='gosper_gun', height=60, width=80))
    pops = []
    for _ in range(4):
        pops.append(int(run.grid.sum()))
        run.advance(30)
    assert pops == [36, 41, 46, 51]                                  # one 5-cell glider per 30 generations
    gun_box = (slice(0, 11), slice(0, 40))   # gun rows 2-10; the newest glider is leaving below row 10
    assert np.array_equal(run.grid[gun_box], run.initial[gun_box])   # the gun itself returns every period


def test_ca_metrics():
    run = ca.CARun(ca.CAConfig())
    run.advance(1)
    m = run.metrics[-1]
    assert (m['births'], m['deaths'], m['cells_changed'], m['population']) == (2, 2, 4, 3)
    assert m['density'] == pytest.approx(3 / 15)


# ------------------------------------------------------------------------------------------ ants
@pytest.mark.parametrize('layout', ['two_sources', 'obstacle'])
def test_ants_invariants_and_reproducibility(layout):
    cfg = ants.AntConfig(layout=layout, n_ants=40, seed=3)
    a, b = ants.AntRun(cfg), ants.AntRun(cfg)
    a.advance(300)
    b.advance(120)
    b.advance(180)
    assert a.delivered == b.delivered and np.array_equal(a.row, b.row) and np.allclose(a.pheromone, b.pheromone)
    for m in a.metrics:
        assert m['food_remaining'] + m['carried'] + m['delivered'] == a.initial_food
        assert m['searching'] + m['returning'] == cfg.n_ants
    assert np.isfinite(a.pheromone).all() and (a.pheromone >= 0).all()
    assert (a.pheromone[~a.open] == 0).all() and a.open[a.row, a.col].all()
    assert list(a.ids) == list(range(1, 41))
    assert a.delivered > 0                                          # the homing rule reaches the nest
    tr = a.trajectories()
    assert tr.groupby('tst')['obj'].nunique().eq(40).all()
    a.reset()
    c = ants.AntRun(cfg)
    assert np.array_equal(a.row, c.row) and a.tick == 0 and a.delivered == 0


def test_pheromone_update_definition():
    open_ = np.ones((5, 5), dtype=bool)
    p = np.zeros((5, 5))
    p[2, 2] = 10.0
    out = ants.update_pheromone(p, open_, 0.0, 0.1)
    assert np.allclose(out, p * 0.9)                                # pure evaporation
    d = ants.update_pheromone(p, open_, 0.5, 0.0)
    assert d[2, 2] == pytest.approx(5.0) and d[1, 1] == pytest.approx(0.5 * 10 / 8)
    assert d.max() <= p.max()
    open_[2, 3] = False
    d = ants.update_pheromone(p, open_, 0.5, 0.0)
    assert d[2, 3] == 0                                              # obstacles hold no pheromone
    assert d[2, 2] == pytest.approx(5.0) and d[1, 2] == pytest.approx(0.5 * 10 / 7)   # (1,2): 7 accessible neighbours
    for _ in range(50):
        p = ants.update_pheromone(p, np.ones((5, 5), bool), 0.3, 0.05)
    assert np.isfinite(p).all() and (p >= 0).all()


def test_food_arbitration_never_creates_food():
    cfg = ants.AntConfig(n_ants=5, seed=1, food_per_source=9)
    run = ants.AntRun(cfg)
    src = run.sources[0]
    run.food[:] = 0
    run.food[src['row'], src['col']] = 2
    run.initial_food = 2
    run.row[:] = src['row']
    run.col[:] = src['col'] - 1
    run.heading[:] = 0                                              # all step onto the same food cell
    run.exploration = 0
    run.cfg.exploration = 0.0
    run.advance(1)
    moved_on = int(((run.row == src['row']) & (run.col == src['col'])).sum())
    assert run.food.sum() + run.carried + run.delivered == 2
    assert run.carried == min(2, moved_on)


def test_ants_without_deposits_evaporate():
    cfg = ants.AntConfig(n_ants=1, deposit=0.0)
    run = ants.AntRun(cfg)
    run.pheromone[20, 20] = 5.0
    total = run.pheromone.sum()
    run.advance(3)
    assert run.pheromone.sum() < total


# ------------------------------------------------------------------------------------------ pedestrians
def check_ped_state(run):
    occ = set()
    for a in run.agents.values():
        assert 0 <= a['row'] < run.open.shape[0] and 0 <= a['col'] < run.open.shape[1]
        assert run.open[a['row'], a['col']]
        assert (a['row'], a['col']) not in occ
        occ.add((a['row'], a['col']))


@pytest.mark.parametrize('preset', list(ped.PRESETS))
def test_pedestrian_invariants(preset):
    p = ped.PRESETS[preset]
    cfg = ped.PedConfig(preset=preset, length=p['length'], width=p['width'], n_agents=p['n_agents'],
                        obstacle=p['obstacle'], seed=4)
    run = ped.PedRun(cfg)
    prev = {i: (a['row'], a['col']) for i, a in run.agents.items()}
    for _ in range(150):
        run.advance(1)
        check_ped_state(run)
        cur = {i: (a['row'], a['col']) for i, a in run.agents.items()}
        moves = {i: (prev[i], cur[i]) for i in cur if i in prev and prev[i] != cur[i]}
        for i, (a0, a1) in moves.items():
            assert max(abs(a0[0] - a1[0]), abs(a0[1] - a1[1])) == 1
        ends = {}
        for i, (a0, a1) in moves.items():
            assert (a1, a0) not in ends                             # no head-on swap
            ends[(a0, a1)] = i
            if a0[0] != a1[0] and a0[1] != a1[1]:
                cross = ((a1[0], a0[1]), (a0[0], a1[1]))
                assert cross not in ends and cross[::-1] not in ends   # no crossing diagonals
        prev = cur
        m = run.metrics[-1]
        assert m['active'] + m['exits_total'] == cfg.n_agents + run.arrivals
        assert m['active'] == len(run.agents) == m['active_right'] + m['active_left']
    ids = sorted(run.agents)
    assert len(set(ids)) == len(ids) and max(ids, default=0) < run.next_id


def test_pedestrian_reproducible_and_batched():
    cfg = ped.PedConfig(seed=9)
    a, b = ped.PedRun(cfg), ped.PedRun(cfg)
    a.advance(80)
    for _ in range(4):
        b.advance(20)
    assert a.agents == b.agents and a.metrics == b.metrics
    a.reset()
    assert a.agents == ped.PedRun(cfg).agents and a.tick == 0


def test_pedestrian_crossing_conflict_resolution():
    cfg = ped.PedConfig(n_agents=0, arrival_rate=0.0, length=20, width=4, noise=0.0, p_move=1.0, passing=0.0,
                        alignment=0.0, avoidance=0.0)
    run = ped.PedRun(cfg)
    # Two walkers facing each other with blocked forward cells: both would like the same free diagonal cells
    run.agents = {1: {'row': 1, 'col': 5, 'dir': 1, 'p_move': 1.0, 'wait': 0},
                  2: {'row': 1, 'col': 6, 'dir': -1, 'p_move': 1.0, 'wait': 0}}
    run.next_id = 3
    run.advance(1)
    check_ped_state(run)
    a, b = run.agents[1], run.agents[2]
    assert not (a['col'] == 6 and b['col'] == 5 and a['row'] == b['row'] == 1)


def test_metrics_zero_population():
    run = ped.PedRun(ped.PedConfig(n_agents=0, arrival_rate=0.0))
    run.advance(3)
    m = run.metrics[-1]
    assert m['fraction_waiting'] == 0 and m['mean_forward_progress'] == 0 and np.isnan(m['mixing_index_instant'])


def test_mixing_index_definition():
    g = np.zeros((3, 4), dtype=np.int8)
    g[0, :2] = 1
    g[2, :2] = -1
    assert ped.mixing_index([g]) == 1.0
    g[0, 2] = -1                                                    # row 0: 2 right, 1 left
    assert ped.mixing_index([g]) == pytest.approx((1 + 2) / 5)
    assert np.isnan(ped.mixing_index([np.zeros((3, 4), np.int8)]))


def test_lane_demonstration_preset_is_recorded():
    """Empirical demonstration (not an invariant): documented seeds, settings and measured outcomes."""
    results = {}
    for name, kw in {'baseline': {}, 'no passing': {'passing': 0.0}}.items():
        values = []
        for seed in (1, 2, 3, 4):
            run = ped.PedRun(ped.PedConfig(seed=seed, **kw))
            run.advance(400)
            values.append(ped.mixing_index(ped.dir_grids_from_traj(run, 100)))
        results[name] = np.mean(values)
    assert results['baseline'] > results['no passing']             # mean over the four documented seeds


# ------------------------------------------------------------------------------------------ IO
@pytest.mark.parametrize('model,cfg', [(ca.MODEL_ID, ca.CAConfig(preset='random', height=12, width=9, birth=(3, 6))),
                                       (ants.MODEL_ID, ants.AntConfig(n_ants=7, evaporation=0.3)),
                                       (ped.MODEL_ID, ped.PedConfig(n_agents=20, passing=0.0))])
def test_settings_round_trip(model, cfg):
    text = mio.settings_json(model, cfg)
    back, errors = mio.parse_settings(text, model)
    assert not errors and back.to_dict() == cfg.to_dict()
    data = json.loads(text)
    assert data['model'] == model and data['schema_version'] == mio.SCHEMA_VERSION


@pytest.mark.parametrize('text', ['not json', '{}', json.dumps({'format': 'samtool-model-settings', 'schema_version': 99}),
                                  json.dumps({'format': 'samtool-model-settings', 'schema_version': 1,
                                              'model': 'ant_foraging', 'settings': {}}),
                                  json.dumps({'format': 'samtool-model-settings', 'schema_version': 1,
                                              'model': 'pedestrian_corridor', 'settings': {'n_agents': 'many'}}),
                                  json.dumps({'format': 'samtool-model-settings', 'schema_version': 1,
                                              'model': 'pedestrian_corridor', 'settings': {'balance': 3.0}}),
                                  json.dumps({'format': 'samtool-model-settings', 'schema_version': 1,
                                              'model': 'pedestrian_corridor', 'settings': {'bogus': 1}})])
def test_malformed_settings_rejected(text):
    cfg, errors = mio.parse_settings(text, ped.MODEL_ID)
    assert cfg is None and errors


@pytest.mark.parametrize('make', [lambda: ants.AntRun(ants.AntConfig(n_ants=12), config_id=3),
                                  lambda: ped.PedRun(ped.PedConfig(n_agents=30), config_id=2)])
def test_trajectory_csv_reloads_through_app_loader(make):
    run = make()
    run.advance(40)
    traj = run.trajectories()
    csv = mio.trajectory_csv(traj)
    assert csv.splitlines()[0] == 'config,tst,obj,x,y'
    df = mio.load_through_app_loader(csv)
    assert set(['config', 'obj', 'rally_id', 'x', 'y', 'tst', 'config_source']) <= set(df.columns)
    assert (df.config == run.config_id).all() and df.config_source.iloc[0] == f'Config_{run.config_id}'
    merged = traj.merge(df, on=['tst', 'obj'], suffixes=('', '_l'))
    assert len(merged) == len(traj) == len(df)
    assert np.allclose(merged.x, merged.x_l) and np.allclose(merged.y, merged.y_l)
    assert df.groupby(['config', 'obj'])['rally_id'].nunique().eq(1).all()
    assert 0 in set(df.tst)


def test_complete_support_drops_partial_agents():
    df = pd.DataFrame({'config': [1, 1, 1, 1, 2, 2], 'tst': [0, 1, 0, 1, 0, 1], 'obj': [1, 1, 2, 3, 1, 1],
                       'x': 0.5, 'y': 0.5})
    out = mio.complete_support(df, 0, 1)
    assert sorted(set(map(tuple, out[['config', 'obj']].values))) == [(1, 1), (2, 1)]


# ------------------------------------------------------------------------------------------ classroom fixes
def test_rule_explanations_follow_active_rule():
    assert ca.rule_applied(1, 1, {3}, {2, 3}) == 'death by underpopulation'
    assert ca.rule_applied(1, 4, {3}, {2, 3}) == 'death by overcrowding'
    # Non-contiguous survival set: no under/overpopulation labels
    assert ca.rule_applied(1, 3, {3}, {2, 4}) == 'death: 3 is not in the survival set S24'
    assert ca.rule_applied(1, 2, {3}, set()) == 'death: 2 is not in the survival set S'
    assert ca.rule_applied(0, 6, {3, 6}, {2, 3}) == 'birth'
    text = ca.rule_explanation((3, 6), (2, 3))
    assert text.startswith('B36/S23') and '3 or 6' in text and 'fewer than 2' in text
    assert 'not one unbroken range' in ca.rule_explanation((3,), (1, 4))


def test_batch_row_estimate_uses_each_models_population():
    est = mio.batch_row_estimate(ants.MODEL_ID, ants.AntConfig(), 200, 4)
    assert est == 50 * 201 * 4                                    # n_ants, not n_agents
    closed = ped.PedConfig(arrival_rate=0.0)
    assert mio.batch_row_estimate(ped.MODEL_ID, closed, 200, 4) == 80 * 201 * 4
    assert mio.batch_row_estimate(ped.MODEL_ID, ped.PedConfig(), 200, 4) >= 80 * 201 * 4


@pytest.mark.parametrize('model,field,value', [(ants.MODEL_ID, 'sensitivity', 150.0), (ants.MODEL_ID, 'deposit', 9.0),
                                               (ants.MODEL_ID, 'seed', 10**10), (ped.MODEL_ID, 'p_move', 0.05),
                                               (ped.MODEL_ID, 'seed', 10**10), (ca.MODEL_ID, 'seed', 10**10)])
def test_values_outside_widget_limits_are_rejected(model, field, value):
    text = json.dumps({'format': 'samtool-model-settings', 'schema_version': 1, 'model': model,
                       'settings': {field: value}})
    cfg, errors = mio.parse_settings(text, model)
    assert cfg is None and errors
