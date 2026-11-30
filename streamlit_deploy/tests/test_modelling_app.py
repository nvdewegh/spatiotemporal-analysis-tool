"""
Modelling area inside the running app (Streamlit AppTest): reachable without a dataset, playback controls,
reruns that do not advance time, separate sessions, settings import, and the hand-off of a simulated run to
the analysis views (and back to the observed dataset). Run from streamlit_deploy/ (PYTHONPATH=.).
"""
import io
import json
import os
import warnings

import pandas as pd
import pytest
import streamlit
from streamlit.testing.v1 import AppTest

warnings.filterwarnings('ignore')
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'streamlit_visualization.py')


def ok(at):
    assert not at.exception, [e.message for e in at.exception]


@pytest.fixture
def upload(monkeypatch):
    current = {'path': None}

    def uploader(label, *a, **k):
        if not label.startswith('Upload CSV') or current['path'] is None:
            return None if not label.startswith('Upload CSV') else []
        f = io.BytesIO(open(current['path'], 'rb').read())
        f.name = os.path.basename(current['path'])
        return [f]

    monkeypatch.setattr(streamlit, 'file_uploader', uploader)
    return current


def new_session():
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state['password_correct'] = True
    at.run()
    ok(at)
    return at


def to_model(at, family, sub=None):
    at.radio(key='app_area').set_value('Modelling').run()
    ok(at)
    at.radio(key='mdl_family').set_value(family).run()
    ok(at)
    if sub:
        at.radio(key='mdl_abm').set_value(sub).run()
        ok(at)


def click(at, key):
    at.button(key=key).click().run()
    ok(at)


def run_of(at, model):
    return at.session_state[f'mdl_state_{model}']['run']


@pytest.mark.parametrize('family,sub,model', [('Cellular automata', None, 'cellular_automata'),
                                              ('Agent-based modelling', 'Ant foraging', 'ant_foraging'),
                                              ('Agent-based modelling', 'Pedestrian corridor', 'pedestrian_corridor')])
def test_models_reachable_and_controls(upload, family, sub, model):
    at = new_session()
    assert at.session_state['data'] is None
    to_model(at, family, sub)
    click(at, f'btn_init_{model}')
    run = run_of(at, model)
    t = lambda: run_of(at, model).generation if model == 'cellular_automata' else run_of(at, model).tick
    assert t() == 0
    click(at, f'btn_step_{model}')
    assert t() == 1
    click(at, f'btn_runn_{model}')
    assert t() == 11
    # ordinary reruns, view changes and expander widgets do not advance the run
    at.run()
    at.run()
    assert t() == 11
    click(at, f'btn_play_{model}')                 # start playback (fragment), then pause
    assert at.session_state[f'mdl_state_{model}']['playing']
    click(at, f'btn_play_{model}')
    assert not at.session_state[f'mdl_state_{model}']['playing']
    paused_at = t()
    at.run()
    assert t() == paused_at
    click(at, f'btn_reset_{model}')
    assert t() == 0


def test_course_blinker_in_app_and_pending_settings(upload):
    at = new_session()
    to_model(at, 'Cellular automata')
    run = run_of(at, 'cellular_automata')
    assert run.cfg.preset == 'course_blinker'
    assert any('Live-neighbour counts' in m.value for m in at.markdown)
    click(at, 'btn_step_cellular_automata')
    from modules import modelling_ca as ca
    assert ca.live_cells(run_of(at, 'cellular_automata').grid) == [(0, 2), (1, 2), (2, 2)]
    # Pending change: the displayed run keeps its own settings until Initialise
    at.selectbox(key='mdl_cellular_automata_preset').set_value('glider').run()
    ok(at)
    assert run_of(at, 'cellular_automata').cfg.preset == 'course_blinker'
    assert any('changed since this run was initialised' in w.value for w in at.warning)
    click(at, 'btn_init_cellular_automata')
    assert run_of(at, 'cellular_automata').cfg.preset == 'glider' and run_of(at, 'cellular_automata').grid.shape == (20, 20)
    # Cell editor: toggling starts a new run from the edited state
    at.number_input(key='mdl_ca_edit_r').set_value(10).run()
    at.number_input(key='mdl_ca_edit_c').set_value(10).run()
    click(at, 'btn_ca_toggle')
    r = run_of(at, 'cellular_automata')
    assert r.edited and r.grid[10, 10] == 1 and r.generation == 0


def test_sessions_are_independent(upload):
    a, b = new_session(), new_session()
    to_model(a, 'Agent-based modelling', 'Ant foraging')
    to_model(b, 'Agent-based modelling', 'Ant foraging')
    click(a, 'btn_init_ant_foraging')
    click(b, 'btn_init_ant_foraging')
    click(a, 'btn_runn_ant_foraging')
    assert run_of(a, 'ant_foraging').tick == 10 and run_of(b, 'ant_foraging').tick == 0
    assert run_of(a, 'ant_foraging') is not run_of(b, 'ant_foraging')


def test_settings_import_valid_and_malformed(upload):
    at = new_session()
    to_model(at, 'Agent-based modelling', 'Pedestrian corridor')
    click(at, 'btn_init_pedestrian_corridor')
    before = run_of(at, 'pedestrian_corridor')
    at.text_area(key='mdl_import_pedestrian_corridor').set_value('{"format": "nonsense"}').run()
    click(at, 'btn_imp_pedestrian_corridor')
    assert at.error and run_of(at, 'pedestrian_corridor') is before
    assert at.session_state['mdl_pedestrian_corridor_passing'] == 1.0
    good = json.dumps({'format': 'samtool-model-settings', 'schema_version': 1, 'model': 'pedestrian_corridor',
                       'settings': {'passing': 0.0, 'seed': 7}})
    at.text_area(key='mdl_import_pedestrian_corridor').set_value(good).run()
    click(at, 'btn_imp_pedestrian_corridor')
    assert at.session_state['mdl_pedestrian_corridor_passing'] == 0.0
    assert run_of(at, 'pedestrian_corridor') is before            # pending only, until Initialise
    click(at, 'btn_init_pedestrian_corridor')
    assert run_of(at, 'pedestrian_corridor').cfg.seed == 7


def write_observed(path):
    rows = [(c, t, o, 1.0 * o + t, 2.0 * o) for c in range(3) for t in range(6) for o in range(4)]
    pd.DataFrame(rows, columns=['conID', 'tstID', 'poiID', 'x', 'y']).to_csv(path, index=False)
    return str(path)


def test_handoff_to_analysis_and_back(upload, tmp_path):
    upload['path'] = write_observed(tmp_path / 'observed.csv')
    at = new_session()
    observed = at.session_state['data']
    assert len(observed) == 72
    at.selectbox(key='analysis_method').set_value('Clustering').run()
    ok(at)
    to_model(at, 'Agent-based modelling', 'Ant foraging')
    assert at.session_state['data'] is not None and len(at.session_state['data']) == 72   # observed data kept
    click(at, 'btn_init_ant_foraging')
    click(at, 'btn_runn_ant_foraging')
    at.button(key='btn_use_ant_foraging').click().run()
    ok(at)
    s = at.session_state
    assert s['app_area'] == 'Analysis' and s['simulated_dataset']['label'].startswith('Simulated')
    sim = s['data']
    assert len(sim) == 50 * 11 and set(sim.obj) == set(range(1, 51)) and 'rally_id' in sim.columns
    assert s['analysis_method'] == 'Visual Exploration'               # opening baseline applied, old results cleared
    for _ in range(2):                                              # the observed upload does not overwrite it
        at.run()
        ok(at)
        assert len(at.session_state['data']) == 550
    for method in ['Visual Exploration', 'Clustering', 'Sequence Analysis', 'Outlier Detection']:
        at.selectbox(key='analysis_method').set_value(method).run()
        ok(at)
    # the run is still there when going back to Modelling
    to_model(at, 'Agent-based modelling', 'Ant foraging')
    assert run_of(at, 'ant_foraging').tick == 10
    at.radio(key='app_area').set_value('Analysis').run()
    click(at, 'btn_return_observed')
    at.run()
    ok(at)
    assert 'simulated_dataset' not in at.session_state
    assert len(at.session_state['data']) == 72 and at.session_state['analysis_method'] == 'Visual Exploration'


def test_pedestrian_batch_handoff(upload):
    at = new_session()
    to_model(at, 'Agent-based modelling', 'Pedestrian corridor')
    click(at, 'btn_init_pedestrian_corridor')
    at.number_input(key='mdl_nrep_pedestrian_corridor').set_value(3).run()
    at.number_input(key='mdl_reptick_pedestrian_corridor').set_value(20).run()
    click(at, 'btn_rep_pedestrian_corridor')
    batch = at.session_state['mdl_state_pedestrian_corridor']['batch']
    df = batch['df']
    assert sorted(df.config.unique()) == [1, 2, 3]
    # complete support: every kept agent present at all 21 ticks of its replicate
    assert df.groupby(['config', 'obj'])['tst'].nunique().eq(21).all()
    at.button(key='btn_usebatch_pedestrian_corridor').click().run()
    ok(at)
    data = at.session_state['data']
    assert sorted(data.config_source.unique()) == ['Config_1', 'Config_2', 'Config_3']
    at.selectbox(key='analysis_method').set_value('PDP Analysis').run()
    ok(at)


# ------------------------------------------------------------------------------------------ classroom fixes
def test_ca_settings_survive_switching_models(upload):
    """Confirmed problem: glider with seed 23 -> ABM -> back showed the blinker and seed 1 in the controls."""
    at = new_session()
    to_model(at, 'Cellular automata')
    at.selectbox(key='mdl_cellular_automata_preset').set_value('glider').run()
    at.number_input(key='mdl_cellular_automata_seed').set_value(23).run()
    click(at, 'btn_init_cellular_automata')
    at.radio(key='mdl_family').set_value('Agent-based modelling').run()
    ok(at)
    at.radio(key='mdl_family').set_value('Cellular automata').run()
    ok(at)
    s = at.session_state
    assert s['mdl_cellular_automata_preset'] == 'glider' and s['mdl_cellular_automata_seed'] == 23
    assert run_of(at, 'cellular_automata').cfg.preset == 'glider'
    assert not any('changed since this run was initialised' in w.value for w in at.warning)


def test_ant_and_pedestrian_settings_survive_switching(upload):
    at = new_session()
    to_model(at, 'Agent-based modelling', 'Ant foraging')
    at.number_input(key='mdl_ant_foraging_seed').set_value(5).run()
    at.radio(key='mdl_abm').set_value('Pedestrian corridor').run()
    at.number_input(key='mdl_pedestrian_corridor_seed').set_value(8).run()
    at.radio(key='app_area').set_value('Analysis').run()
    ok(at)
    to_model(at, 'Agent-based modelling', 'Ant foraging')
    assert at.session_state['mdl_ant_foraging_seed'] == 5
    at.radio(key='mdl_abm').set_value('Pedestrian corridor').run()
    assert at.session_state['mdl_pedestrian_corridor_seed'] == 8


def test_stale_ca_comparison_is_not_shown(upload):
    """Confirmed problem: a blinker comparison stayed visible after initialising a glider."""
    at = new_session()
    to_model(at, 'Cellular automata')
    click(at, 'btn_ca_cmp')
    assert at.session_state['mdl_ca_cmp']
    at.selectbox(key='mdl_cellular_automata_preset').set_value('glider').run()
    click(at, 'btn_init_cellular_automata')
    assert 'mdl_ca_cmp' not in at.session_state
    assert not any('run A' in str(getattr(c, 'proto', '')) for c in at.get('plotly_chart'))
    # an edited initial state also invalidates a comparison
    click(at, 'btn_ca_cmp')
    click(at, 'btn_ca_toggle')
    assert 'mdl_ca_cmp' not in at.session_state


def test_demonstrations_restore_canonical_life(upload):
    at = new_session()
    to_model(at, 'Cellular automata')
    # an earlier experiment with another automaton (B2 is valid for von Neumann's 4 neighbours; B36 would not be,
    # and then Initialise is rightly disabled)
    at.text_input(key='mdl_cellular_automata_birth').set_value('2').run()
    at.selectbox(key='mdl_cellular_automata_neighbourhood').set_value('von_neumann').run()
    at.selectbox(key='mdl_cellular_automata_update').set_value('random_sequential').run()
    at.radio(key='mdl_cellular_automata_boundary').set_value('toroidal').run()
    click(at, 'btn_init_cellular_automata')
    click(at, 'btn_ca_cmp')
    click(at, 'btn_play_cellular_automata')
    from modules import modelling_ca as ca
    for demo, shape in (('course_blinker', (3, 5)), ('glider', (20, 20)), ('gosper_gun', (60, 80))):
        at.selectbox(key='mdl_ca_demo').set_value(demo).run()
        click(at, 'btn_demo_ca')
        r = run_of(at, 'cellular_automata')
        assert (r.cfg.preset, r.grid.shape, r.generation) == (demo, shape, 0)
        assert (r.cfg.birth, r.cfg.survival, r.cfg.neighbourhood, r.cfg.update, r.cfg.boundary) == \
            ((3,), (2, 3), 'moore', 'synchronous', 'bounded')
        assert not at.session_state['mdl_state_cellular_automata']['playing']
        assert 'mdl_ca_cmp' not in at.session_state
        assert not any('changed since this run was initialised' in w.value for w in at.warning)
    # course blinker route: step twice, reset
    at.selectbox(key='mdl_ca_demo').set_value('course_blinker').run()
    click(at, 'btn_demo_ca')
    click(at, 'btn_step_cellular_automata')
    assert ca.live_cells(run_of(at, 'cellular_automata').grid) == [(0, 2), (1, 2), (2, 2)]
    click(at, 'btn_step_cellular_automata')
    assert ca.live_cells(run_of(at, 'cellular_automata').grid) == [(1, 1), (1, 2), (1, 3)]
    click(at, 'btn_reset_cellular_automata')
    assert run_of(at, 'cellular_automata').generation == 0
    # glider route: four generations = diagonal translation by one cell
    at.selectbox(key='mdl_ca_demo').set_value('glider').run()
    click(at, 'btn_demo_ca')
    for _ in range(4):
        click(at, 'btn_step_cellular_automata')
    r = run_of(at, 'cellular_automata')
    assert ca.translation_between(r.initial, r.grid) == (1, 1)


def test_ant_demo_route(upload):
    at = new_session()
    to_model(at, 'Agent-based modelling', 'Ant foraging')
    at.number_input(key='mdl_ant_foraging_seed').set_value(9).run()
    click(at, 'btn_demo_ants')
    r = run_of(at, 'ant_foraging')
    assert (r.cfg.n_ants, r.cfg.seed, r.cfg.layout, r.tick) == (50, 1, 'two_sources', 0)
    assert at.session_state['mdl_ant_foraging_seed'] == 1
    click(at, 'btn_play_ant_foraging')
    click(at, 'btn_play_ant_foraging')
    click(at, 'btn_runn_ant_foraging')
    at.number_input(key='mdl_ant_selected').set_value(3).run()
    ok(at)
    assert any('Ant 3' in m.value for m in at.markdown)
    click(at, 'btn_ant_cmp')
    assert at.session_state['mdl_ant_cmp']
    click(at, 'btn_reset_ant_foraging')
    assert run_of(at, 'ant_foraging').tick == 0
    # a new demonstration drops the comparison and the selected ant
    click(at, 'btn_demo_ants')
    assert 'mdl_ant_cmp' not in at.session_state and at.session_state['mdl_ant_selected'] == 0


def test_pedestrian_demo_route_and_stale_batch(upload):
    at = new_session()
    to_model(at, 'Agent-based modelling', 'Pedestrian corridor')
    click(at, 'btn_demo_ped')
    r = run_of(at, 'pedestrian_corridor')
    assert (r.cfg.preset, r.cfg.n_agents, r.cfg.seed, r.tick) == ('mixed', 80, 1, 0)
    click(at, 'btn_play_pedestrian_corridor')
    click(at, 'btn_play_pedestrian_corridor')
    click(at, 'btn_step_pedestrian_corridor')
    at.number_input(key='mdl_ped_cmp_ticks').set_value(50).run()
    click(at, 'btn_ped_cmp')
    df = at.session_state['mdl_ped_cmp']['data'][0]
    assert list(df.variant)[:2] == ['settings of this run', 'no passing preference']
    at.number_input(key='mdl_nrep_pedestrian_corridor').set_value(2).run()
    at.number_input(key='mdl_reptick_pedestrian_corridor').set_value(10).run()
    click(at, 'btn_rep_pedestrian_corridor')
    assert at.session_state['mdl_state_pedestrian_corridor'].get('batch')
    at.number_input(key='mdl_pedestrian_corridor_seed').set_value(2).run()
    click(at, 'btn_init_pedestrian_corridor')
    assert 'batch' not in at.session_state['mdl_state_pedestrian_corridor']
    assert 'mdl_ped_cmp' not in at.session_state


def test_structural_change_pauses_playback(upload):
    at = new_session()
    to_model(at, 'Agent-based modelling', 'Ant foraging')
    click(at, 'btn_demo_ants')
    click(at, 'btn_play_ant_foraging')
    at.number_input(key='mdl_ant_foraging_n_ants').set_value(80).run()
    ok(at)
    assert not at.session_state['mdl_state_ant_foraging']['playing']
    assert run_of(at, 'ant_foraging').cfg.n_ants == 50              # never applied to the old run


@pytest.mark.parametrize('model,family,sub,settings', [
    ('ant_foraging', 'Agent-based modelling', 'Ant foraging', {'evaporation': 0.9}),
    ('ant_foraging', 'Agent-based modelling', 'Ant foraging', {'sensitivity': 100.0, 'deposit': 5.0, 'diffusion': 1.0}),
    ('pedestrian_corridor', 'Agent-based modelling', 'Pedestrian corridor', {'p_move': 0.1, 'noise': 5.0}),
    ('cellular_automata', 'Cellular automata', None, {'seed': 10**9, 'density': 1.0})])
def test_import_of_extreme_valid_values_renders(upload, model, family, sub, settings):
    """Confirmed problem: importing evaporation 0.9 crashed the interface (slider maximum 0.5)."""
    at = new_session()
    to_model(at, family, sub)
    text = json.dumps({'format': 'samtool-model-settings', 'schema_version': 1, 'model': model, 'settings': settings})
    at.text_area(key=f'mdl_import_{model}').set_value(text).run()
    click(at, f'btn_imp_{model}')
    for name, value in settings.items():
        assert at.session_state[f'mdl_{model}_{name}'] == value
    click(at, f'btn_init_{model}')


def test_rejected_import_keeps_working_state(upload):
    at = new_session()
    to_model(at, 'Agent-based modelling', 'Ant foraging')
    click(at, 'btn_demo_ants')
    before = run_of(at, 'ant_foraging')
    bad = json.dumps({'format': 'samtool-model-settings', 'schema_version': 1, 'model': 'ant_foraging',
                      'settings': {'evaporation': 1.5}})
    at.text_area(key='mdl_import_ant_foraging').set_value(bad).run()
    click(at, 'btn_imp_ant_foraging')
    assert at.error and at.session_state['mdl_ant_foraging_evaporation'] == 0.02
    assert run_of(at, 'ant_foraging') is before


def test_ant_batch_estimate_is_shown_and_enforced(upload):
    at = new_session()
    to_model(at, 'Agent-based modelling', 'Ant foraging')
    click(at, 'btn_demo_ants')
    assert any('Estimated rows: at most about 40,200' in c.value for c in at.caption)
    at.number_input(key='mdl_ant_foraging_n_ants').set_value(300).run()
    click(at, 'btn_init_ant_foraging')
    at.number_input(key='mdl_nrep_ant_foraging').set_value(8).run()
    at.number_input(key='mdl_reptick_ant_foraging').set_value(1000).run()
    ok(at)
    assert at.button(key='btn_rep_ant_foraging').disabled
