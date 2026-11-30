"""
QTC analysis view (Analysis → QTC): every pair of the selected objects in the selected configurations.
Results are computed on request and tied to a settings signature, so a changed setting marks them stale.
"""
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from modules import qtc, sequence_analysis

RESULT_KEY = 'qtc_result'
TARGET_KEY = 'qtc_target'
HAS_FRAGMENT = hasattr(st, 'fragment')
K_COLOUR, L_COLOUR, OTHER_COLOUR = '#1f77b4', '#d62728', '#9a9a9a'
SYMBOL_COLOUR = {'-': '#1f77b4', '0': '#555555', '+': '#d62728'}


# ---------------------------------------------------------------- example and settings
def load_example(use_dataset):
    """Button callback: make the overtaking preset the active dataset and open QTC on it."""
    df = qtc.overtaking_preset()
    use_dataset(df.to_csv(index=False), qtc.OVERTAKING_LABEL, dict(qtc.OVERTAKING_META, qtc_example='overtaking'))
    s = st.session_state
    if s.get('simulated_dataset', {}).get('label') != qtc.OVERTAKING_LABEL:
        return
    s.analysis_method = 'QTC'
    s.qtc_variant = 'C21'
    s.qtc_eps_distance = s.qtc_eps_side = 0.0
    s.pop(RESULT_KEY, None)
    s['_qtc_compute_now'] = True


def _unit_defaults():
    """Coordinate/time units follow the dataset: example metadata, simulated cells/ticks, else unknown."""
    s = st.session_state
    fp = s.get('dataset_fingerprint')
    if s.get('_qtc_units_for') == fp and 'qtc_unit' in s:
        return
    meta = (s.get('simulated_dataset') or {}).get('metadata') or {}
    if 'coordinate_unit' in meta:
        s.qtc_unit, s.qtc_time_unit = meta['coordinate_unit'], meta.get('time_unit', 'unknown')
    elif s.get('simulated_dataset'):
        s.qtc_unit, s.qtc_time_unit = 'cell', 'tick'
    else:
        s.qtc_unit, s.qtc_time_unit = 'unknown', 'unknown'
    s._qtc_units_for = fp


def _provenance():
    s = st.session_state
    sim = s.get('simulated_dataset')
    out = {'source': s.get('filename') or 'unknown', 'dataset_fingerprint': s.get('dataset_fingerprint'),
           'simulated_or_example': bool(sim)}
    if sim:
        out['generator_metadata'] = sim.get('metadata')
    return out


def _settings(configs, objects, variant, eps_d, eps_s, window, unit, time_unit):
    return {'dataset_fingerprint': st.session_state.get('dataset_fingerprint'),
            'configs': tuple(map(str, configs)), 'objects': tuple(map(str, qtc.object_order(objects))),
            'variant': variant, 'eps_distance': float(eps_d),
            'eps_side': float(eps_s) if variant == 'C21' else None,
            'window': tuple(window) if window else None, 'coordinate_unit': unit, 'time_unit': time_unit}


def _default(key, value):
    return {} if key in st.session_state else {'value': value}


def _keep_valid(key, options):
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]


# ---------------------------------------------------------------- figures
def _trajectory_figure(df, a, pair, t, court_type, create_pitch_figure):
    fig = create_pitch_figure(court_type)
    sub = df[(df['config_source'] == a.config) & df['obj'].isin(a.objects)]
    sub = sub[sub['tst'].astype(float).isin(a.timestamps)]
    for o in a.objects:
        p = sub[sub['obj'] == o].sort_values('tst')
        role = 'k' if o == pair.k else 'l' if o == pair.l else None
        colour = K_COLOUR if role == 'k' else L_COLOUR if role == 'l' else OTHER_COLOUR
        name = f'object {qtc._fmt(o)}' + (f' ({role})' if role else '')
        fig.add_trace(go.Scatter(x=p['x'], y=p['y'], mode='lines+markers', name=name,
                                 line=dict(color=colour, width=3 if role else 1),
                                 marker=dict(size=4 if role else 3, color=colour), customdata=p['tst'],
                                 hovertemplate='tst %{customdata:g}<br>(%{x:.3g}, %{y:.3g})<extra>' + name + '</extra>'))
        now = p[np.isclose(p['tst'].astype(float), t)]
        if len(now):
            fig.add_trace(go.Scatter(x=now['x'], y=now['y'], mode='markers+text', text=[qtc._fmt(o)],
                                     textposition='top center', showlegend=False, hoverinfo='skip',
                                     marker=dict(size=14 if role else 10, color=colour, line=dict(color='black', width=1))))
    return fig


def _timeline_figure(pair, variant, eps_d, eps_s, t, unit):
    comps = qtc.VARIANTS[variant]
    tab = pair.result.table
    fig = make_subplots(rows=len(comps), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=[qtc.COMPONENT_LABELS[c] for c in comps])
    for i, c in enumerate(comps, start=1):
        eps = eps_d if c in 'AB' else eps_s
        sym = [qtc.as_text(v) for v in tab[f'q{c}']]
        fig.add_trace(go.Scatter(x=tab['tst'], y=tab[c], mode='lines+markers+text', showlegend=False,
                                 text=[s or '' for s in sym], textposition='top center', connectgaps=False,
                                 line=dict(color='#bbbbbb'),
                                 marker=dict(size=8, color=[SYMBOL_COLOUR.get(s, 'white') for s in sym],
                                             line=dict(color='#555555', width=1)),
                                 hovertemplate='tst %{x:g}<br>' + c + ' = %{y:.4g}<extra></extra>'), row=i, col=1)
        for y in (eps, -eps):
            fig.add_hline(y=y, line=dict(color='#888888', dash='dot', width=1), row=i, col=1)
        fig.update_yaxes(title_text=c, row=i, col=1)
    fig.add_vline(x=t, line=dict(color='black', width=1.5))
    fig.update_layout(height=150 * len(comps) + 60, margin=dict(l=50, r=10, t=40, b=30),
                      xaxis_title=None)
    fig.update_xaxes(title_text=f'tst ({qtc.unit_text(st.session_state.get("qtc_time_unit"))})',
                     row=len(comps), col=1)
    return fig


# ---------------------------------------------------------------- cursor-linked part
def _cursor_view(df, a, pair, valid, res, court_type, create_pitch_figure, render_chart, playing):
    s = st.session_state
    if playing:
        state = s.setdefault('_qtc_play', {'last': 0.0})
        interval = float(s.get('qtc_play_interval', 0.6))
        now = time.time()
        if now - state['last'] >= 0.8 * interval:
            i = valid.index(s['qtc_cursor']) if s.get('qtc_cursor') in valid else -1
            if i + 1 >= len(valid):
                s.qtc_playing = False
                st.rerun()
            s.qtc_cursor = valid[i + 1]
            state['last'] = now
    _keep_valid('qtc_cursor', valid)
    t = st.select_slider("Time cursor (valid observations)", options=valid, key='qtc_cursor',
                         format_func=lambda v: f'tst {v:g}',
                         help="Only observations where at least one pair has a defined tuple. Nothing is shown "
                              "between samples: QTC does not infer when a change happens.")
    unit = res['settings']['coordinate_unit']
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(f"**Trajectories** (configuration {qtc._fmt(a.config)}, markers at tst {t:g})")
        render_chart(_trajectory_figure(df, a, pair, t, court_type, create_pitch_figure),
                     use_container_width=True)
    with c2:
        st.markdown(f"**QTC matrix at tst {t:g}** (row k, column l)")
        st.dataframe(a.matrix_at(t), width='stretch')
        st.caption("'undefined' means no symbol could be computed; it is not the neutral 0.")
    tup, status, row = pair.at(t)
    st.markdown(f"**Selected pair k = object {qtc._fmt(pair.k)}, l = object {qtc._fmt(pair.l)} at tst {t:g}:** "
                f"`{tup or qtc.UNDEFINED}`")
    if status != 'defined':
        st.caption(qtc.STATUS_TEXT[status])
    if row is not None:
        for c in qtc.VARIANTS[a.variant]:
            sym = qtc.as_text(row[f'q{c}']) if status == 'defined' else None
            eps = res['settings']['eps_distance'] if c in 'AB' else res['settings']['eps_side']
            st.markdown('- ' + qtc.explain_component(c, row[c], sym, pair.k, pair.l, eps, unit))
    raw = pd.DataFrame([{'pair (k–l)': p.label, **{c: (r[c] if r is not None else np.nan)
                                                   for c in qtc.VARIANTS[a.variant]},
                         'tuple': tp or qtc.UNDEFINED, 'status': stt}
                        for p in a.pairs for tp, stt, r in [p.at(t)]])
    with st.expander(f"Raw component values of all pairs at tst {t:g} ({qtc.unit_text(unit)})"):
        st.dataframe(raw.style.format({c: '{:.4f}' for c in qtc.VARIANTS[a.variant]}, na_rep=qtc.UNDEFINED),
                     hide_index=True, width='stretch')
    if pair.result is not None:
        st.markdown("**Component and tuple timeline of the selected pair**")
        st.plotly_chart(_timeline_figure(pair, a.variant, res['settings']['eps_distance'],
                                         res['settings']['eps_side'], t, unit), width='stretch',
                        key=f'qtc_timeline_{"play" if playing else "static"}')
        st.caption("Filled markers carry the symbol (blue −, grey 0, red +); dotted lines are ±ε. Points without "
                   "a marker are undefined (endpoints or coincident points).")


# ---------------------------------------------------------------- entry point
def render(df, court_type, create_pitch_figure, render_chart, use_dataset):
    s = st.session_state
    st.header("QTC (Qualitative Trajectory Calculus)")
    st.markdown(
        "QTC describes how two moving objects **k** and **l** move relative to each other with symbols −, 0 "
        "and +. Every symbol at a timestamp uses the previous and next observation (centred rule), so the "
        "first and last observations have no symbol. All pairs of the selected objects are computed.")
    st.button("Load overtaking example", key='qtc_load_example', on_click=load_example, args=(use_dataset,),
              help="Two objects, 13 observations 1 s apart, coordinates in metres; object 1 overtakes object 2. "
                   "Your own dataset is kept: use 'Return to observed data' in the sidebar.")
    configs = list(s.get('shared_selected_configs') or [])
    objects = list(s.get('shared_selected_objects') or [])
    _unit_defaults()

    v1, v2, v3 = st.columns(3)
    variant = v1.radio("Variant", list(qtc.VARIANTS), format_func=qtc.VARIANT_LABELS.get, key='qtc_variant')
    eps_d = v2.number_input("Stable band ε for A, B", min_value=0.0, step=0.01, format="%.3f",
                            **_default('qtc_eps_distance', 0.0), key='qtc_eps_distance',
                            help="Change of distance over the two sampling intervals from t−1 to t+1, in the "
                                 "coordinate unit. |value| ≤ ε gives 0.")
    eps_s = v3.number_input("Stable band ε for D, E", min_value=0.0, step=0.01, format="%.3f",
                            **_default('qtc_eps_side', 0.0), key='qtc_eps_side', disabled=variant != 'C21',
                            help="Sideways displacement over the two sampling intervals from t−1 to t+1, in "
                                 "the coordinate unit. |value| ≤ ε gives 0.")
    u1, u2 = st.columns(2)
    unit = u1.text_input("Coordinate unit", key='qtc_unit',
                         help="Recorded in exports and targets. 'unknown' when the data do not say.").strip() or 'unknown'
    time_unit = u2.text_input("Time unit of tst", key='qtc_time_unit').strip() or 'unknown'
    st.caption("Symbol rule for every component: + if value > ε, − if value < −ε, 0 if |value| ≤ ε. "
               f"Thresholds are in {qtc.unit_text(unit)} per two sampling intervals, not per second. "
               "Left and right assume x to the right and y upwards. Pair order: k is the object with the "
               "lower ID; the matrix entry (l, k) is the reversed tuple.")
    window = sequence_analysis.time_window_inputs(st, df, 'qtc_start', 'qtc_end')

    if not configs:
        st.warning("Select at least one configuration in the sidebar.")
        return
    if len(objects) < 2:
        st.warning("QTC needs pairs: select at least two objects in the sidebar.")
        return
    if window is None:
        return
    current = _settings(configs, objects, variant, eps_d, eps_s, window, unit, time_unit)
    st.caption(f"Limits: {qtc.MAX_OBJECTS_PER_CONFIG} objects per configuration and "
               f"{qtc.MAX_PAIR_OBSERVATIONS:,} pair observations in total (configurations × pairs × timestamps).")
    if st.button("Compute QTC", key='qtc_compute', type='primary') or s.pop('_qtc_compute_now', False):
        try:
            analyses = qtc.analyse(df, configs, objects, variant, eps_d, eps_s, *window)
        except qtc.WorkloadError as exc:
            st.error(str(exc))
            s.pop(RESULT_KEY, None)
            return
        s[RESULT_KEY] = {'settings': current, 'analyses': analyses,
                         'meta': qtc.export_metadata(variant, float(eps_d), float(eps_s) if variant == 'C21' else None,
                                                     unit, time_unit, _provenance())}
        s.qtc_playing = False
    res = s.get(RESULT_KEY)
    if res is None:
        st.info("Press **Compute QTC** to compute all pairs with these settings.")
        return
    stale = res['settings'] != current
    if stale:
        changed = [k.replace('_', ' ') for k in current if current[k] != res['settings'][k]]
        st.warning("**Stale result.** These results were computed with earlier settings (changed: "
                   + ", ".join(changed) + "). Press **Compute QTC** to update; exports and targets are disabled "
                   "until then.")
    _show(df, res, stale, court_type, create_pitch_figure, render_chart)


def _show(df, res, stale, court_type, create_pitch_figure, render_chart):
    s = st.session_state
    analyses = res['analyses']
    for a in analyses:
        for p in a.pairs:
            for e in p.errors:
                st.error(f"Configuration {qtc._fmt(a.config)}, pair {p.label}: {e}")
            if p.result is not None:
                for w in p.result.warnings:
                    st.warning(f"Configuration {qtc._fmt(a.config)}, pair {p.label}: {w}")
    usable = [a for a in analyses if a.valid_timestamps()]
    if not usable:
        st.error("No pair has a defined QTC tuple with these selections.")
        return
    labels = {qtc._fmt(a.config): a for a in usable}
    _keep_valid('qtc_view_config', list(labels))
    p1, p2 = st.columns(2)
    a = labels[p1.selectbox("Configuration shown", list(labels), key='qtc_view_config')]
    pair_labels = {f'k = {qtc._fmt(p.k)}, l = {qtc._fmt(p.l)}': p for p in a.pairs}
    _keep_valid('qtc_pair', list(pair_labels))
    pair = pair_labels[p2.selectbox("Pair", list(pair_labels), key='qtc_pair')]
    valid = a.valid_timestamps()

    b1, b2, b3 = st.columns([1, 1, 2])
    playing = bool(s.get('qtc_playing')) and HAS_FRAGMENT
    if b1.button("Pause" if playing else "Play", key='qtc_play_btn'):
        s.qtc_playing = not playing
        if s.qtc_playing and s.get('qtc_cursor') == valid[-1]:
            s.qtc_cursor = valid[0]
        st.rerun()
    if b2.button("First", key='qtc_first'):
        s.qtc_cursor = valid[0]
    b3.select_slider("Playback interval (s)", options=[0.3, 0.6, 1.0, 2.0],
                     **_default('qtc_play_interval', 0.6), key='qtc_play_interval')

    args = (df, a, pair, valid, res, court_type, create_pitch_figure, render_chart)
    if playing:
        @st.fragment(run_every=float(s.get('qtc_play_interval', 0.6)))
        def live():
            _cursor_view(*args, playing=bool(s.get('qtc_playing')))
        live()
    else:
        _cursor_view(*args, playing=False)

    comps = qtc.VARIANTS[a.variant]
    st.subheader("Selected pair: component values and tuples")
    if pair.result is None:
        st.info("This pair failed validation, so it has no values.")
    else:
        tab = pair.result.table.copy()
        tab['status'] = [pair.at(t)[1] for t in tab['tst']]
        tab['tuple'] = qtc.text_column(qtc.as_text(v) if st_ == 'defined' else None
                                       for v, st_ in zip(tab['tuple'], tab['status']))
        shown = tab.rename(columns={f'q{c}': f'{c} symbol' for c in comps})
        st.dataframe(shown.style.format({c: '{:.4f}' for c in comps}, na_rep=qtc.UNDEFINED)
                     .format({'tuple': lambda v: qtc.as_text(v) or qtc.UNDEFINED,
                              **{f'{c} symbol': (lambda v: qtc.as_text(v) or qtc.UNDEFINED) for c in comps}}),
                     hide_index=True, width='stretch')
        st.markdown("**Tuple sequence**")
        st.code(pair.result.sequence_text(), language=None)

    st.subheader("Matrix sequence (all sampled valid observations)")
    st.caption("One row per sampled observation; one column per pair k–l (row of the matrix k, column l).")
    st.dataframe(a.matrix_sequence(), hide_index=True, width='stretch')

    st.subheader("Events")
    st.caption("Consecutive identical full matrices are merged. Start and end are the first and last sampled "
               "timestamps of the event; the sampled span is end − start. The exact moment of a change is not "
               "inferred: it lies somewhere between an event's end and the next event's start.")
    st.dataframe(a.events(), hide_index=True, width='stretch')

    st.subheader("Export and target")
    meta = res['meta']
    if 'exports' not in res:   # built once per result, not on every rerun
        res['exports'] = {'obs': qtc.observations_csv(analyses, meta), 'events': qtc.events_csv(analyses, meta),
                          'json': qtc.analysis_json(analyses, meta)}
    exports = res['exports']
    e1, e2, e3 = st.columns(3)
    e1.download_button("Observations (CSV)", exports['obs'], file_name='qtc_observations.csv',
                       mime='text/csv', key='qtc_dl_obs', disabled=stale)
    e2.download_button("Events (CSV)", exports['events'], file_name='qtc_events.csv',
                       mime='text/csv', key='qtc_dl_events', disabled=stale)
    e3.download_button("Everything (JSON)", exports['json'], file_name='qtc_analysis.json',
                       mime='application/json', key='qtc_dl_json', disabled=stale)
    st_ = res['settings']
    if st.button(f"Store configuration {qtc._fmt(a.config)} as QTC target", key='qtc_store_target', disabled=stale,
                 help="An immutable record of the input, observations, pair order, variant, thresholds and "
                      "temporal support, for the inverse QTC interface."):
        s[TARGET_KEY] = qtc.make_target(a, df, st_['eps_distance'], st_['eps_side'], st_['coordinate_unit'],
                                        st_['time_unit'], st_['dataset_fingerprint'], meta['provenance']['source'])
    target = s.get(TARGET_KEY)
    if target is not None:
        same = (target.dataset_fingerprint == st_['dataset_fingerprint'] and target.variant == st_['variant']
                and target.eps_distance == st_['eps_distance'] and target.eps_side == st_['eps_side'])
        st.success(f"Stored target: configuration {target.config}, {target.variant}, objects "
                   f"{', '.join(target.objects)}, {len(target.timestamps)} observations "
                   f"(signature {target.signature[:12]}).")
        if stale or not same:
            st.caption("The stored target was made from other settings than the current result; it is kept "
                       "unchanged.")
        st.download_button("Target (JSON)", target.to_json(), file_name='qtc_target.json',
                           mime='application/json', key='qtc_dl_target')
