"""QTC entry in the Analysis selector (Streamlit AppTest): pair selection, tuple sequence and validation."""
import io
import os

import pandas as pd
import pytest
import streamlit
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'streamlit_visualization.py')


@pytest.fixture
def upload(monkeypatch, tmp_path):
    # object 0 follows object 1 along +x at a constant distance; object 2 has a gap at tst 3
    rows = [(1, t, 0, 1.0 * t, 5.0) for t in range(6)] + [(1, t, 1, 4.0 + t, 5.0) for t in range(6)]
    rows += [(1, t, 2, 2.0, 1.0) for t in range(6) if t != 3]
    path = tmp_path / 'pair.csv'
    pd.DataFrame(rows, columns=['conID', 'tstID', 'poiID', 'x', 'y']).to_csv(path, index=False)

    def uploader(label, *a, **k):
        if not label.startswith('Upload CSV'):
            return None
        f = io.BytesIO(path.read_bytes())
        f.name = 'pair.csv'
        return [f]

    monkeypatch.setattr(streamlit, 'file_uploader', uploader)


def seq(at):
    codes = [c.value for c in at.code if c.language != 'json']
    return codes[0] if codes else None


def ok(at):
    assert not at.exception, [e.message for e in at.exception]


def open_qtc():
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state['password_correct'] = True
    at.run()
    ok(at)
    at.multiselect(key='sidebar_objects').set_value([0, 1, 2]).run()
    at.selectbox(key='analysis_method').set_value('QTC').run()
    ok(at)
    return at


def test_qtc_is_a_main_method_and_old_demo_is_gone(upload):
    src = open(APP, encoding='utf-8').read()
    assert '"QTC"' in src.split('ANALYSIS_METHODS = ')[1].split(']')[0]
    assert 'selected_extra_method == "QTC"' not in src and 'run_qtc' not in src


def test_qtc_pair_sequence_and_variants(upload):
    at = open_qtc()
    assert at.selectbox(key='qtc_obj_k').value == 0 and at.selectbox(key='qtc_obj_l').value == 1
    assert seq(at) == ' '.join(['(-, +)'] * 4)
    assert not at.error
    at.radio(key='qtc_variant').set_value('C21').run()
    ok(at)
    assert seq(at) == ' '.join(['(-, +, 0, 0)'] * 4)
    at.selectbox(key='qtc_obj_k').set_value(1).run()
    at.selectbox(key='qtc_obj_l').set_value(0).run()
    ok(at)
    assert seq(at) == ' '.join(['(+, -, 0, 0)'] * 4)          # pair reversal swaps A and B


def test_qtc_threshold_widget(upload):
    at = open_qtc()
    at.number_input(key='qtc_eps_distance').set_value(2.0).run()     # |A| = |B| = 2 over two intervals
    ok(at)
    assert seq(at) == ' '.join(['(0, 0)'] * 4)


def test_qtc_reports_gaps_without_interpolating(upload):
    at = open_qtc()
    at.selectbox(key='qtc_obj_l').set_value(2).run()
    ok(at)
    assert any('same timestamps' in e.value for e in at.error) and seq(at) is None
    at.selectbox(key='qtc_obj_l').set_value(0).run()
    ok(at)
    assert any('different objects' in e.value for e in at.error)
