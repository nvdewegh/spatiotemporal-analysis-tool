"""QTC entry in the Analysis selector (Streamlit AppTest): all pairs, cursor, events, stale results, example."""
import io
import os

import numpy as np
import pandas as pd
import pytest
import streamlit
from streamlit.testing.v1 import AppTest

from modules import qtc

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'streamlit_visualization.py')


@pytest.fixture
def upload(monkeypatch, tmp_path):
    # 0 follows 1 along +x at a constant distance; 2 stands still with a gap at tst 3; 3 moves up
    rows = [(1, t, 0, 1.0 * t, 5.0) for t in range(6)] + [(1, t, 1, 4.0 + t, 5.0) for t in range(6)]
    rows += [(1, t, 2, 2.0, 1.0) for t in range(6) if t != 3]
    rows += [(1, t, 3, 20.0, 0.5 * t) for t in range(6)]
    path = tmp_path / 'pair.csv'
    pd.DataFrame(rows, columns=['conID', 'tstID', 'poiID', 'x', 'y']).to_csv(path, index=False)
    state = {'on': True}

    def uploader(label, *a, **k):
        if not label.startswith('Upload CSV') or not state['on']:
            return None
        f = io.BytesIO(path.read_bytes())
        f.name = 'pair.csv'
        return [f]

    monkeypatch.setattr(streamlit, 'file_uploader', uploader)
    return state


def seq(at):
    codes = [c.value for c in at.code if c.language != 'json']
    return codes[0] if codes else None


def ok(at):
    assert not at.exception, [e.message for e in at.exception]


def downloads(at):
    return {e.proto.label: e.proto.disabled for e in at.get('download_button')
            if e.proto.label in ('Observations (CSV)', 'Events (CSV)', 'Everything (JSON)')}


def frame_with(at, column):
    for d in at.dataframe:
        if column in d.value.columns:
            return d.value
    return None


def open_qtc(objects=(0, 1, 3)):
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state['password_correct'] = True
    at.run()
    ok(at)
    at.multiselect(key='sidebar_objects').set_value(list(objects)).run()
    at.selectbox(key='analysis_method').set_value('QTC').run()
    ok(at)
    return at


def compute(at):
    at.button(key='qtc_compute').click().run()
    ok(at)


def test_qtc_is_a_main_method_and_old_demo_is_gone():
    src = open(APP, encoding='utf-8').read()
    assert '"QTC"' in src.split('ANALYSIS_METHODS = ')[1].split(']')[0]
    assert 'selected_extra_method == "QTC"' not in src and 'run_qtc' not in src


def test_overtaking_example_from_the_landing_page():
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state['password_correct'] = True
    at.run()
    at.button(key='qtc_load_example_landing').click().run()
    ok(at)
    s = at.session_state
    assert s['analysis_method'] == 'QTC' and s['qtc_unit'] == 'm' and s['qtc_time_unit'] == 's'
    assert seq(at).split(' (+')[0].startswith('(-, +, -, +)')
    ev = frame_with(at, 'sampled_span')
    assert list(ev['1–2']) == ['(-, +, -, +)', '(0, 0, -, +)', '(+, -, -, +)']
    assert not at.warning or all('Stale' not in w.value for w in at.warning)
    assert not any(downloads(at).values())
    at.button(key='qtc_store_target').click().run()
    ok(at)
    target = s['qtc_target']
    assert target.config == 'Config_1' and target.coordinate_unit == 'm' and target.variant == 'C21'
    assert target.source == qtc.OVERTAKING_LABEL


def test_all_pairs_selected_pair_and_matrix(upload):
    at = open_qtc()
    compute(at)
    pairs = at.selectbox(key='qtc_pair').options
    assert pairs == ['k = 0, l = 1', 'k = 0, l = 3', 'k = 1, l = 3']
    assert seq(at) == ' '.join(['(-, +)'] * 4)
    at.selectbox(key='qtc_pair').set_value('k = 0, l = 3').run()
    ok(at)
    pair_seq = seq(at)
    assert pair_seq != ' '.join(['(-, +)'] * 4)
    m = frame_with(at, '3')
    assert m.loc['0', '1'] == '(-, +)' and m.loc['1', '0'] == '(+, -)'       # (l, k) = reversed tuple
    ms = frame_with(at, '0–3')
    assert list(ms.columns) == ['tst', '0–1', '0–3', '1–3'] and len(ms) == 4


def test_numbers_and_displayed_symbols_agree(upload):
    at = open_qtc()
    at.number_input(key='qtc_eps_distance').set_value(0.5).run()
    compute(at)
    at.selectbox(key='qtc_pair').set_value('k = 1, l = 3').run()
    tab = frame_with(at, 'A symbol')
    inner = tab.iloc[1:-1]
    for _, r in inner.iterrows():
        assert r['A symbol'] == qtc.symbol(r['A'], 0.5) and r['B symbol'] == qtc.symbol(r['B'], 0.5)
    assert pd.isna(tab.iloc[0]['tuple']) and tab.iloc[0]['status'] == 'endpoint'


def test_cursor_moves_matrix_and_explanations(upload):
    at = open_qtc()
    compute(at)
    assert at.select_slider(key='qtc_cursor').options == ['tst 1', 'tst 2', 'tst 3', 'tst 4']
    at.select_slider(key='qtc_cursor').set_value(3.0).run()
    ok(at)
    text = ' '.join(m.value for m in at.markdown)
    assert 'at tst 3' in text and 'moves towards the position of object 1' in text
    at.button(key='qtc_play_btn').click().run()
    ok(at)
    assert at.session_state['qtc_playing']
    at.button(key='qtc_play_btn').click().run()
    ok(at)
    assert not at.session_state['qtc_playing']


def test_changed_settings_mark_result_stale(upload):
    at = open_qtc()
    at.radio(key='qtc_variant').set_value('C21').run()
    compute(at)
    before = at.session_state['qtc_result']
    assert not any(downloads(at).values())
    at.number_input(key='qtc_eps_side').set_value(0.2).run()
    ok(at)
    assert any('Stale result' in w.value and 'eps side' in w.value for w in at.warning)
    assert all(downloads(at).values()) and at.button(key='qtc_store_target').disabled
    assert at.session_state['qtc_result'] is before                 # old result kept, only marked
    at.text_input(key='qtc_unit').set_value('m').run()
    assert any('coordinate unit' in w.value for w in at.warning)
    compute(at)
    assert not any('Stale result' in w.value for w in at.warning)
    assert not any(downloads(at).values())
    # B21 ignores the side threshold: a B21 result stays current when eps D, E differs (set while C21 was shown)
    at.radio(key='qtc_variant').set_value('B21').run()
    compute(at)
    at.radio(key='qtc_variant').set_value('C21').run()
    at.number_input(key='qtc_eps_side').set_value(0.4).run()
    at.radio(key='qtc_variant').set_value('B21').run()
    ok(at)
    assert at.number_input(key='qtc_eps_side').value == 0.4
    assert not any('Stale result' in w.value for w in at.warning)


def test_invalid_pairs_are_reported_and_others_kept(upload):
    at = open_qtc(objects=(0, 1, 2))
    compute(at)
    assert any('0–2' in e.value and 'same timestamps' in e.value for e in at.error)
    m = frame_with(at, '2')
    assert m.loc['0', '2'] == 'undefined' and m.loc['0', '1'] == '(-, +)'


def test_units_default_to_unknown_for_uploads(upload):
    at = open_qtc()
    assert at.session_state['qtc_unit'] == 'unknown'
    compute(at)
    assert at.session_state['qtc_result']['meta']['coordinate_unit'] == 'unknown'
