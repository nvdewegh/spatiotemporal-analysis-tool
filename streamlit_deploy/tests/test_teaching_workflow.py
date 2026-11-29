"""
The integrated classroom workflow on the saved two-object overtaking preset (Streamlit AppTest + engines):
forward QTC/PDP, course-method inverse PDP (rejection and halving), several PDP alternatives, Hit-and-Run on the
same target, inverse QTC, export/reload/analysis of generated trajectories, and restoring an uploaded dataset.
"""
import io
import os
import warnings

import numpy as np
import pandas as pd
import pytest
import streamlit
from streamlit.testing.v1 import AppTest

from modules import classroom_example as ce
from modules import pdp_inverse as inv
from modules import qtc_inverse as qi

warnings.filterwarnings('ignore', category=FutureWarning)
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'streamlit_visualization.py')
DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'docs', 'examples')
HR = 'Hit-and-Run (adapted from pdp-lib; separate method)'


def ok(at):
    assert not at.exception, [e.message for e in at.exception]


def click(at, key):
    at.button(key=key).click().run()
    ok(at)


def session():
    at = AppTest.from_file(APP, default_timeout=600)
    at.session_state['password_correct'] = True
    at.run()
    ok(at)
    return at


def to_family(at, family):
    at.radio(key='app_area').set_value('Modelling').run()
    at.radio(key='mdl_family').set_value(family).run()
    ok(at)


@pytest.fixture
def upload(monkeypatch):
    state = {'path': None}

    def uploader(label, *a, **k):
        if not label.startswith('Upload CSV') or state['path'] is None:
            return None
        f = io.BytesIO(open(state['path'], 'rb').read())
        f.name = os.path.basename(state['path'])
        return [f]

    monkeypatch.setattr(streamlit, 'file_uploader', uploader)
    return state


def test_classroom_sequence_without_an_uploaded_file():
    at = session()
    assert at.session_state['data'] is None
    # 1. forward QTC on the saved example (landing-page button, no upload)
    click(at, 'qtc_load_example_landing')
    assert at.session_state['analysis_method'] == 'QTC' and at.session_state['qtc_unit'] == 'm'
    ev = [d.value for d in at.dataframe if 'sampled_span' in d.value.columns][0]
    assert list(ev['1–2']) == ['(-, +, -, +)', '(0, 0, -, +)', '(+, -, -, +)']
    click(at, 'qtc_play_btn')                                    # playback starts and pauses
    assert at.session_state['qtc_playing']
    click(at, 'qtc_play_btn')
    click(at, 'qtc_store_target')

    # 1-3. forward PDP target and course-method inverse PDP on the same data
    to_family(at, 'Inverse PDP')
    at.selectbox(key='inv_preset').set_value('overtaking_full').run()
    click(at, 'inv_freeze')
    t = at.session_state['inv_target']
    assert t.window == 13 and t.n == 26 and t.coordinate_unit == 'm' and len(t.matrices) == 1
    assert at.session_state['inv_manual_obs'] == '1@2' and at.session_state['inv_proposal'] == 'Manual'
    click(at, 'inv_init')
    click(at, 'inv_step')
    run = at.session_state['inv_state']['run']
    first = run.history[0]
    assert first['attempts'][0]['outcome'] == '2 matrix cells differ from the target'
    assert first['outcome'] == 'accepted after 1 halving' and tuple(run.xy[4]) == (2.75, 1.0)
    at.radio(key='inv_compare').set_value('Last rejected candidate').run()
    ok(at)
    assert any('Differing cells in all windows: 2' in c.value for c in at.caption)
    at.radio(key='inv_proposal').set_value('Random (seeded)').run()
    at.number_input(key='inv_n').set_value(ce.COURSE_RUN_N).run()
    click(at, 'inv_runn')
    assert run.counts()['distinct_configurations'] >= 5

    # 4. Hit-and-Run against the same supported target
    at.radio(key='inv_method').set_value(HR).run()
    click(at, 'hr_sample')
    res = at.session_state['inv_hr']['result']
    assert res['status'] == 'ok' and res['counts']['distinct'] == 10 and res['counts']['rejected_by_forward_pdp'] == 0
    assert res['reports']['y']['implied_ties_removed'] == 24

    # 5. inverse QTC: distinct alternatives, zero mismatches
    to_family(at, 'Inverse QTC')
    click(at, 'qi_freeze')
    click(at, 'qi_init')
    click(at, 'qi_generate')
    q = at.session_state['qi_state']['run']
    assert q.counts()['distinct_outputs'] == 5
    assert q.settings == qi.default_settings(q.target) and q.settings.sigma == 0.36     # fallback = live defaults
    _, ref = ce.inverse_qtc()
    assert all(np.allclose(a['K'], b['K']) for a, b in zip(q.outputs, ref.outputs))
    for o in q.outputs:
        assert qi.forward_tuples(q.target, o['K'], o['L']) == q.target.tuples
    tab = [d.value for d in at.dataframe if 'match' in d.value.columns][0]
    assert set(tab['match']) == {'yes'}

    # 6. generated trajectories to analysis: PDP Analysis finds distance 0 to the original for every config
    to_family(at, 'Inverse PDP')
    at.radio(key='inv_method').set_value('Course heuristic: local movement and step halving (default)').run()
    click(at, 'inv_use')
    s = at.session_state
    assert s['app_area'] == 'Analysis' and s['data']['config_source'].nunique() == run.counts()['distinct_configurations'] + 1
    at.selectbox(key='analysis_method').set_value('PDP Analysis').run()
    at.slider(key='pdp_window').set_value(13).run()
    click(at, 'compute_pdp')
    dm = np.asarray(s['pdp_results_all']['fundamental'])           # variant -> configuration distance matrix
    assert dm.shape == (s['data']['config_source'].nunique(),) * 2 and np.all(dm == 0)


def test_export_reload_and_restore_uploaded_dataset(upload, tmp_path):
    # an uploaded observed dataset
    observed = tmp_path / 'observed.csv'
    pd.DataFrame([(1, t, o, 1.0 * o + t, 2.0 * o) for t in range(5) for o in range(3)],
                 columns=['conID', 'tstID', 'poiID', 'x', 'y']).to_csv(observed, index=False)
    upload['path'] = str(observed)
    at = session()
    n_observed = len(at.session_state['data'])
    # the inverse presets work independently of the upload
    to_family(at, 'Inverse QTC')
    click(at, 'qi_freeze')
    click(at, 'qi_init')
    click(at, 'qi_generate')
    run = at.session_state['qi_state']['run']
    exported = tmp_path / 'generated.csv'
    exported.write_text(run.trajectories().to_csv(index=False))
    click(at, 'qi_use')
    assert len(at.session_state['data']) == 6 * 26 and at.session_state['simulated_dataset']['metadata']['coordinate_unit'] == 'm'
    # 7. restore the uploaded dataset
    at.radio(key='app_area').set_value('Analysis').run()
    click(at, 'btn_return_observed')
    at.run()
    assert len(at.session_state['data']) == n_observed and 'simulated_dataset' not in at.session_state
    # 6. reload the exported CSV as an upload and analyse it with QTC
    upload['path'] = str(exported)
    at2 = session()
    assert len(at2.session_state['data']) == 6 * 26
    at2.multiselect(key='sidebar_objects').set_value([1, 2]).run()
    at2.multiselect(key='sidebar_configs').set_value(list(at2.session_state['config_sources'])).run()
    at2.selectbox(key='analysis_method').set_value('QTC').run()
    at2.radio(key='qtc_variant').set_value('C21').run()
    click(at2, 'qtc_compute')
    res = at2.session_state['qtc_result']
    target = qi.overtaking_target()
    for a in res['analyses']:                                          # every config has the target sequence
        p = a.pair(1, 2)
        assert tuple(p.result.table['tuple']) == target.tuples


def test_saved_fallback_files_match_the_seeded_methods():
    for name, df in ce.fallback_files().items():
        saved = pd.read_csv(os.path.join(DOCS, name))
        assert list(saved.columns) == ['config', 'tst', 'obj', 'x', 'y']
        assert np.allclose(saved[['x', 'y']].to_numpy(), df[['x', 'y']].to_numpy(), atol=1e-9), name
        assert (saved['config'].to_numpy() == df['config'].astype(int).to_numpy()).all()
        assert np.allclose(saved['tst'].to_numpy(), df['tst'].astype(float).to_numpy())
        assert (saved['obj'].astype(str).to_numpy() == df['obj'].astype(str).to_numpy()).all()
    t = inv.preset_target(ce.PDP_PRESET)
    for name in ('overtaking_fallback_course_heuristic.csv', 'overtaking_fallback_hit_and_run.csv'):
        saved = pd.read_csv(os.path.join(DOCS, name))
        for c, g in saved.groupby('config'):
            g = g.sort_values(['tst', 'obj'])
            assert inv.authority_distance(t, g[['x', 'y']].to_numpy())[0] == 0
    qt = qi.overtaking_target()
    saved = pd.read_csv(os.path.join(DOCS, 'overtaking_fallback_inverse_qtc.csv'))
    for c, g in saved.groupby('config'):
        K = g[g.obj == 1].sort_values('tst')[['x', 'y']].to_numpy()
        L = g[g.obj == 2].sort_values('tst')[['x', 'y']].to_numpy()
        assert qi.forward_tuples(qt, K, L) == qt.tuples


def test_classroom_seeds_are_stable():
    t, run, manual = ce.course_run()
    assert manual['outcome'] == 'accepted after 1 halving' and manual['attempts'][0]['by_descriptor'] == {'x': 2, 'y': 0}
    assert run.counts()['distinct_configurations'] == 15
    _, res = ce.hit_and_run()
    assert res['counts']['distinct'] == 10
    _, q = ce.inverse_qtc()
    assert q.counts()['distinct_outputs'] == 5 and q.counts()['full_validation_rejections'] == 0
