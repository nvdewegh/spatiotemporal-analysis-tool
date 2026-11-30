"""Modelling → Inverse PDP (Streamlit AppTest): targets, Step/Run/Reset, stale settings, hand-off."""
import io
import os
import warnings

import pandas as pd
import pytest
import streamlit
from streamlit.testing.v1 import AppTest

from modules import pdp_analysis as pdp

warnings.filterwarnings('ignore', category=FutureWarning)
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'streamlit_visualization.py')


@pytest.fixture
def upload(monkeypatch, tmp_path):
    rows = [(c, t, o, 1.0 * o + 0.5 * t + c, 2.0 * o + 0.3 * t) for c in range(2) for t in range(5) for o in range(3)]
    path = tmp_path / 'obs.csv'
    pd.DataFrame(rows, columns=['conID', 'tstID', 'poiID', 'x', 'y']).to_csv(path, index=False)

    def uploader(label, *a, **k):
        if not label.startswith('Upload CSV'):
            return None
        f = io.BytesIO(path.read_bytes())
        f.name = 'obs.csv'
        return [f]

    monkeypatch.setattr(streamlit, 'file_uploader', uploader)


def ok(at):
    assert not at.exception, [e.message for e in at.exception]


def new_session():
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state['password_correct'] = True
    at.run()
    ok(at)
    return at


def to_inverse(at):
    at.radio(key='app_area').set_value('Modelling').run()
    at.radio(key='mdl_family').set_value('Inverse PDP').run()
    ok(at)


def click(at, key):
    at.button(key=key).click().run()
    ok(at)


def run(at):
    return at.session_state['inv_state']['run']


def test_course_example_in_the_interface():
    at = new_session()
    to_inverse(at)
    click(at, 'inv_freeze')
    assert at.session_state['inv_proposal'] == 'Manual' and at.session_state['inv_manual_obs'] == '2@0'
    click(at, 'inv_init')
    click(at, 'inv_step')
    r = run(at)
    assert tuple(r.xy[1]) == (3.5, 1.0)
    assert any('accepted after 1 halving' in s.value for s in at.success)
    hist = [d.value for d in at.dataframe if 'halving' in d.value.columns][0]
    assert list(hist['halving']) == [0, 1] and hist['attempt outcome'][0] == '2 matrix cells differ from the target'
    click(at, 'inv_reset')
    assert tuple(run(at).xy[1]) == (1.0, 1.0) and not run(at).history


def test_run_n_and_stale_settings():
    at = new_session()
    to_inverse(at)
    at.selectbox(key='inv_preset').set_value('overtaking').run()
    click(at, 'inv_freeze')
    click(at, 'inv_init')
    at.number_input(key='inv_n').set_value(12).run()
    click(at, 'inv_runn')
    r = run(at)
    assert r.counts()['moves'] == 12
    at.number_input(key='inv_seed').set_value(9).run()
    ok(at)
    assert any('Settings changed' in w.value for w in at.warning)
    for key in ('inv_step', 'inv_runn', 'inv_reset', 'inv_use'):
        assert at.button(key=key).disabled, key
    assert run(at) is r                                     # kept, only marked stale
    click(at, 'inv_init')
    assert not any('Settings changed' in w.value for w in at.warning) and run(at).settings.seed == 9
    # freezing another target clears the run
    at.selectbox(key='inv_preset').set_value('landmark_buffer').run()
    click(at, 'inv_freeze')
    assert 'inv_state' not in at.session_state


def test_pdp_result_target_and_unsupported_system(upload):
    at = new_session()
    s = at.session_state
    settings = {'filename': 'obs.csv', 'configs': list(s['config_sources']), 'objects': [0, 1, 2], 'start': 0.0,
                'end': 4.0, 'window': 2, 'variants': ['fundamental', 'buffer'], 'buffer': (0.2, 0.2), 'rough': None,
                'external': [('mark', 3.0, 3.0)], 'reference': {'system': 'R2'}}
    s['pdp_run_settings'] = settings
    s['pdp_run_signature'] = (pdp._data_fingerprint(s['data']),)
    to_inverse(at)
    at.radio(key='inv_source').set_value('Existing PDP result').run()
    ok(at)
    assert any('Unsupported combination' in e.value and 'R2' in e.value for e in at.error)
    assert at.button(key='inv_freeze').disabled
    at.session_state['pdp_run_settings'] = dict(settings, reference={'system': 'G2'})
    at.run()
    at.selectbox(key='inv_pdp_variant').set_value('buffer').run()
    click(at, 'inv_freeze')
    t = at.session_state['inv_target']
    assert t.variant == 'buffer' and t.buffer == (0.2, 0.2) and t.external == (('mark', 3.0, 3.0),)
    assert t.window == 2 and len(t.observations) == 15 and t.coordinate_unit == 'unknown'
    click(at, 'inv_init')
    at.radio(key='inv_proposal').set_value('Random (seeded)').run()
    click(at, 'inv_runn')
    assert run(at).counts()['moves'] == 10


def test_stale_pdp_result_is_refused(upload):
    at = new_session()
    at.session_state['pdp_run_settings'] = {'configs': [], 'objects': [], 'reference': {}}
    at.session_state['pdp_run_signature'] = (12345,)
    to_inverse(at)
    at.radio(key='inv_source').set_value('Existing PDP result').run()
    assert any('other data' in i.value for i in at.info) and at.button(key='inv_freeze').disabled


def test_handoff_keeps_observed_data(upload):
    at = new_session()
    observed = len(at.session_state['data'])
    to_inverse(at)
    click(at, 'inv_freeze')
    click(at, 'inv_init')
    click(at, 'inv_step')
    click(at, 'inv_use')
    s = at.session_state
    assert s['app_area'] == 'Analysis' and s['simulated_dataset']['metadata']['inverse_pdp']
    assert sorted(s['data']['obj'].unique()) == [1, 2, 3] and s['data']['config_source'].nunique() == 2
    assert any('generated by inverse PDP' in i.value for i in at.info)
    for _ in range(2):
        at.run()
        assert s['data']['config_source'].nunique() == 2          # the upload does not overwrite it
    click(at, 'btn_return_observed')
    at.run()
    assert len(at.session_state['data']) == observed


HR = 'Hit-and-Run (adapted from pdp-lib; separate method)'


def test_hit_and_run_method_is_separate_and_gated():
    at = new_session()
    to_inverse(at)
    at.selectbox(key='inv_preset').set_value('overtaking').run()
    click(at, 'inv_freeze')
    assert at.radio(key='inv_method').value.startswith('Course heuristic')        # default teaching method
    at.radio(key='inv_method').set_value(HR).run()
    ok(at)
    assert any('Hit-and-Run is disabled' in e.value and 'full-episode' in e.value for e in at.error)
    assert not [b for b in at.button if b.key == 'hr_sample']
    at.selectbox(key='inv_preset').set_value('full_episode_rough').run()
    click(at, 'inv_freeze')
    click(at, 'hr_sample')
    r = at.session_state['inv_hr']['result']
    assert r['status'] == 'ok' and r['counts']['distinct'] == 10
    assert any('10 distinct sample(s)' in s.value for s in at.success)
    at.number_input(key='hr_seed').set_value(2).run()
    assert any('Settings changed' in w.value for w in at.warning) and at.button(key='hr_use').disabled
    click(at, 'hr_sample')
    at.multiselect(key='hr_anchor').set_value([1, 2]).run()
    click(at, 'hr_sample')
    assert at.session_state['inv_hr']['result']['counts']['distinct'] == 0
    assert any('No distinct alternative' in w.value for w in at.warning)


def test_hit_and_run_handoff_keeps_observed_data(upload):
    at = new_session()
    observed = len(at.session_state['data'])
    to_inverse(at)
    at.selectbox(key='inv_preset').set_value('full_episode_rough').run()
    click(at, 'inv_freeze')
    at.radio(key='inv_method').set_value(HR).run()
    click(at, 'hr_sample')
    click(at, 'hr_use')
    s = at.session_state
    assert s['app_area'] == 'Analysis' and s['data']['config_source'].nunique() == 11
    assert s['simulated_dataset']['metadata']['source']['revision'].startswith('d7ee1c8')
    click(at, 'btn_return_observed')
    at.run()
    assert len(at.session_state['data']) == observed


def test_settings_survive_method_and_family_switches():
    at = new_session()
    to_inverse(at)
    at.selectbox(key='inv_preset').set_value('overtaking_full').run()
    click(at, 'inv_freeze')
    at.number_input(key='inv_seed').set_value(4).run()
    at.number_input(key='inv_budget').set_value(6).run()
    click(at, 'inv_init')
    click(at, 'inv_step')
    at.radio(key='inv_method').set_value(HR).run()                  # the heuristic's widgets are hidden now
    at.number_input(key='hr_n').set_value(7).run()
    at.radio(key='mdl_family').set_value('Inverse QTC').run()       # another model family
    at.radio(key='mdl_family').set_value('Inverse PDP').run()
    assert at.radio(key='inv_method').value == HR and at.number_input(key='hr_n').value == 7
    at.radio(key='inv_method').set_value('Course heuristic: local movement and step halving (default)').run()
    ok(at)
    assert at.number_input(key='inv_seed').value == 4 and at.number_input(key='inv_budget').value == 6
    assert not any('Settings changed' in w.value for w in at.warning)
    assert not at.button(key='inv_use').disabled
