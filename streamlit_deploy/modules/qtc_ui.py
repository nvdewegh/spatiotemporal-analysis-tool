"""QTC analysis view (Analysis → QTC): one pair of objects, trajectories, component values and tuple sequence."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules import qtc, sequence_analysis

COLOURS = {'k': '#1f77b4', 'l': '#d62728'}


def _keep_valid(key, options):
    if st.session_state.get(key) not in options:
        st.session_state.pop(key, None)


def render(df, court_type, create_pitch_figure, render_chart):
    st.header("QTC (Qualitative Trajectory Calculus)")
    st.markdown(
        "QTC describes how two moving objects **k** and **l** move relative to each other, with symbols "
        "−, 0 and +. Each symbol at a timestamp is computed from the previous and next observation "
        "(centred rule), so the first and last timestamps have no symbol.")
    configs = list(st.session_state.get('shared_selected_configs') or [])
    objects = list(st.session_state.get('shared_selected_objects') or [])
    if not configs:
        st.warning("Select at least one configuration in the sidebar.")
        return
    if len(objects) < 2:
        st.warning("QTC needs a pair: select at least two objects in the sidebar.")
        return

    c1, c2, c3 = st.columns(3)
    _keep_valid('qtc_config', configs)
    config = c1.selectbox("Configuration", configs, key='qtc_config')
    _keep_valid('qtc_obj_k', objects)
    obj_k = c2.selectbox("Object k", objects, index=0, key='qtc_obj_k')
    _keep_valid('qtc_obj_l', objects)
    obj_l = c3.selectbox("Object l", objects, index=1, key='qtc_obj_l')
    window = sequence_analysis.time_window_inputs(st, df, 'qtc_start', 'qtc_end')

    v1, v2, v3 = st.columns(3)
    variant = v1.radio("Variant", list(qtc.VARIANTS), format_func=qtc.VARIANT_LABELS.get, key='qtc_variant')
    eps_d = v2.number_input("Stable band ε for A, B", min_value=0.0, value=0.0, step=0.01, format="%.3f",
                            key='qtc_eps_distance',
                            help="Change of distance, in the data's coordinate units, over the two sampling "
                                 "intervals from t−1 to t+1. |value| ≤ ε gives 0.")
    eps_s = v3.number_input("Stable band ε for D, E", min_value=0.0, value=0.0, step=0.01, format="%.3f",
                            key='qtc_eps_side', disabled=variant != 'C21',
                            help="Sideways displacement, in the data's coordinate units, over the two sampling "
                                 "intervals from t−1 to t+1. |value| ≤ ε gives 0.")
    st.caption("Rule for every component: + if value > ε, − if value < −ε, 0 if |value| ≤ ε. "
               "The thresholds are in coordinate units (e.g. metres for tennis data) per two sampling "
               "intervals, not per second. Left and right assume x to the right and y upwards.")
    if window is None:
        return
    start, end = window

    tst, K, L, errors = qtc.prepare_pair(df, config, obj_k, obj_l, start, end)
    if errors:
        for e in errors:
            st.error(e)
        return
    res = qtc.compute(K, L, variant, eps_d, eps_s, tst)
    for w in res.warnings:
        st.warning(w)

    st.subheader("Trajectories")
    fig = create_pitch_figure(court_type)
    for name, obj, P in (('k', obj_k, K), ('l', obj_l, L)):
        fig.add_trace(go.Scatter(x=P[:, 0], y=P[:, 1], mode='lines+markers', name=f'{name} = object {obj}',
                                 line=dict(color=COLOURS[name], width=2), marker=dict(size=5),
                                 customdata=tst, hovertemplate='tst %{customdata:g}<br>(%{x:.2f}, %{y:.2f})'))
        fig.add_trace(go.Scatter(x=[P[0, 0]], y=[P[0, 1]], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(size=11, symbol='circle-open', color=COLOURS[name])))
    render_chart(fig, f"QTC pair: object {obj_k} (k) and object {obj_l} (l), configuration {config}",
                 use_container_width=(court_type == 'Football'))
    st.caption("Open circles mark the first observation.")

    st.subheader("Tuple sequence")
    st.code(res.sequence_text(), language=None)
    st.caption(f"{len(res.tuples)} tuples for {len(tst)} observations (tst {tst[1]:g} to {tst[-2]:g}).")

    st.subheader("Component values")
    for c in res.components:
        st.markdown(f"- {qtc.COMPONENT_LABELS[c]}")
    shown = res.table.rename(columns={f'q{c}': f'{c} symbol' for c in res.components})
    st.dataframe(shown.style.format({c: '{:.4f}' for c in res.components}, na_rep='undefined')
                 .format({'tuple': lambda t: t or 'undefined'}),
                 hide_index=True, width='stretch')
    st.download_button("Download QTC table (CSV)", res.table.to_csv(index=False),
                       file_name=f'qtc_{variant}_{config}_{obj_k}_{obj_l}.csv', mime='text/csv',
                       key='qtc_download')
