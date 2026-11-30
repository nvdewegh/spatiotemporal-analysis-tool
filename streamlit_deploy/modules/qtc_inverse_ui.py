"""Modelling → Inverse QTC: generate other trajectory pairs with the same QTC sequence (one pair k, l)."""
import itertools
import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules import qtc
from modules import qtc_inverse as qi

TARGET_KEY, STATE_KEY, SEARCH_KEY = 'qi_target', 'qi_state', 'qi_search'
SRC_PRESET, SRC_QTC = 'Overtaking preset', 'Stored QTC target (Analysis → QTC)'
UNDEF = 'undefined (k and l coincide)'
K_COL, L_COL = '#1f77b4', '#d62728'


def _default(key, value):
    return {} if key in st.session_state else {'value': value}


def _unit(u):
    return 'coordinate units (unknown)' if not u or u == 'unknown' else u


# ---------------------------------------------------------------- target
def freeze_target():
    s = st.session_state
    for k in (STATE_KEY, SEARCH_KEY, 'qi_message', 'qi_edits', 'qi_show', '_qi_show_n'):
        s.pop(k, None)
    if s.get('qi_source', SRC_PRESET) == SRC_PRESET:
        target = qi.overtaking_target(s.get('qi_preset_variant', 'C21'))
    else:
        qt = s.get('qtc_target')
        if qt is None:
            s.qi_message = 'No stored QTC target.'
            return
        pair = s.get('qi_pair') or '–'.join(qt.pairs[0])
        k, l = pair.split('–')
        target, errors = qi.from_qtc_target(qt, k, l)
        if errors:
            s.qi_message = ' '.join(errors)
            return
    s[TARGET_KEY] = target
    d = qi.default_settings(target)
    s.qi_xmin, s.qi_xmax, s.qi_ymin, s.qi_ymax = d.bounds
    s.qi_sigma = d.sigma
    s.qi_seed, s.qi_proposals, s.qi_budget = d.seed, d.proposals_per_output, d.generation_budget
    s.qi_fix_k, s.qi_fix_l, s.qi_fix_ends, s.qi_dup_tol = [], [], False, 1e-6


def _source_panel():
    s = st.session_state
    source = st.radio('Target source', [SRC_PRESET, SRC_QTC], horizontal=True, key='qi_source')
    can, why = True, ''
    if source == SRC_PRESET:
        st.radio('Variant', list(qtc.VARIANTS), format_func=qtc.VARIANT_LABELS.get, horizontal=True,
                 key='qi_preset_variant', index=list(qtc.VARIANTS).index('C21'))
        st.caption(qtc.OVERTAKING_META['description'] + ' 13 observations, 1 s apart, metres; ε = 0 for every '
                   'component, exactly as in Analysis → QTC.')
    else:
        qt = s.get('qtc_target')
        if qt is None:
            st.info('No stored QTC target. In Analysis → QTC, press **Compute QTC**, then **Store configuration … as '
                    'QTC target**.')
            can, why = False, 'No stored QTC target.'
        else:
            labels = ['–'.join(p) for p in qt.pairs]
            if s.get('qi_pair') not in labels:
                s.pop('qi_pair', None)
            st.selectbox('Pair (k–l, in the target order)', labels, key='qi_pair')
            st.caption(f'Stored target: configuration {qt.config} of {qt.source}, {qt.variant}, ε = '
                       f'{qt.eps_distance:g} / {qt.eps_side if qt.eps_side is not None else "–"}, units '
                       f'{qt.coordinate_unit}, {len(qt.timestamps)} timestamps.')
    st.button('Freeze target', key='qi_freeze', on_click=freeze_target, disabled=not can, type='primary', help=why or None)
    if s.get('qi_message'):
        st.error(s.qi_message)


# ---------------------------------------------------------------- settings
def _settings_panel(t):
    c = st.columns(4)
    seed = c[0].number_input('Seed', 0, 10**9, step=1, key='qi_seed')
    sigma = c[1].number_input(f'Proposal size σ ({_unit(t.coordinate_unit)})', min_value=1e-9, step=0.05,
                              format='%.4f', key='qi_sigma',
                              help='Standard deviation of the Gaussian jitter of one observation.')
    props = c[2].number_input('Proposals per output', 1, qi.MAX_PROPOSALS, step=50, key='qi_proposals',
                              help='Walk length between two outputs (proposal budget).')
    budget = c[3].number_input('Generation budget (outputs)', 1, qi.MAX_OUTPUTS, step=1, key='qi_budget',
                               help='Maximum number of walks per Generate.')
    b = st.columns(4)
    bounds = tuple(float(b[i].number_input(lbl, step=0.5, format='%.3f', key=k)) for i, (lbl, k) in
                   enumerate((('x min', 'qi_xmin'), ('x max', 'qi_xmax'), ('y min', 'qi_ymin'), ('y max', 'qi_ymax'))))
    f = st.columns([2, 2, 1, 1])
    labels = [f'{v:g}' for v in t.timestamps]
    fk = f[0].multiselect(f'Fixed observations of k (object {t.k}), tst', labels, key='qi_fix_k')
    fl = f[1].multiselect(f'Fixed observations of l (object {t.l}), tst', labels, key='qi_fix_l')
    ends = f[2].checkbox('Fix endpoints', key='qi_fix_ends', help='First and last observation of both objects.')
    tol = f[3].number_input('Duplicate tolerance', min_value=0.0, format='%.2e', key='qi_dup_tol',
                            help='Two outputs with every coordinate within this distance count as the same.')
    return qi.WalkSettings(seed=int(seed), sigma=float(sigma), proposals_per_output=int(props),
                           generation_budget=int(budget), bounds=bounds,
                           fixed_k=tuple(labels.index(v) for v in fk), fixed_l=tuple(labels.index(v) for v in fl),
                           fix_endpoints=bool(ends), duplicate_tolerance=float(tol))


# ---------------------------------------------------------------- figures and tables
def _traj_figure(t, K, L, title, bounds):
    fig = go.Figure()
    x0, x1, y0, y1 = bounds
    fig.add_shape(type='rect', x0=x0, x1=x1, y0=y0, y1=y1, line=dict(color='#bbbbbb', dash='dot'))
    for name, P0, P, col in (('k', t.K0, K, K_COL), ('l', t.L0, L, L_COL)):
        obj = t.k if name == 'k' else t.l
        fig.add_trace(go.Scatter(x=P0[:, 0], y=P0[:, 1], mode='lines+markers', name=f'{name} = {obj} original',
                                 line=dict(color=col, dash='dash', width=1), marker=dict(symbol='circle-open', size=6),
                                 opacity=0.6))
        fig.add_trace(go.Scatter(x=P[:, 0], y=P[:, 1], mode='lines+markers+text', name=f'{name} = {obj} {title}',
                                 line=dict(color=col, width=2), marker=dict(size=7),
                                 text=[f'{v:g}' for v in t.timestamps], textposition='top center',
                                 textfont=dict(size=9)))
    fig.update_layout(height=420, margin=dict(l=40, r=10, t=30, b=30), legend=dict(orientation='h', y=-0.2),
                      xaxis_title=f'x ({_unit(t.coordinate_unit)})', yaxis_title=f'y ({_unit(t.coordinate_unit)})')
    fig.update_yaxes(scaleanchor='x', scaleratio=1)
    return fig


def _symbols_table(target_tuples, t, K, L):
    seq = qi.forward_tuples(t, K, L)
    rows = [{'tst': ts, 'target': a or 'undefined', 'current': b or 'undefined',
             'match': 'yes' if a == b else 'NO'} for ts, a, b in zip(t.timestamps, target_tuples, seq)]
    return pd.DataFrame(rows), sum(a != b for a, b in zip(target_tuples, seq))


def _playback_figure(t, K, L, substeps=6):
    """Plotly animation with linear interpolation between samples: a visual aid only."""
    frames, n = [], t.n
    for i in range(n - 1):
        for s in range(substeps if i < n - 2 else substeps + 1):
            a = s / substeps
            k, l = (1 - a) * K[i] + a * K[i + 1], (1 - a) * L[i] + a * L[i + 1]
            tv = (1 - a) * t.timestamps[i] + a * t.timestamps[i + 1]
            frames.append(go.Frame(name=f'{tv:.2f}', data=[go.Scatter(x=[k[0]], y=[k[1]]), go.Scatter(x=[l[0]], y=[l[1]])],
                                   traces=[2, 3]))
    fig = go.Figure(data=[go.Scatter(x=K[:, 0], y=K[:, 1], mode='lines', line=dict(color=K_COL, width=1), name='k'),
                          go.Scatter(x=L[:, 0], y=L[:, 1], mode='lines', line=dict(color=L_COL, width=1), name='l'),
                          go.Scatter(x=[K[0, 0]], y=[K[0, 1]], mode='markers', marker=dict(size=14, color=K_COL), showlegend=False),
                          go.Scatter(x=[L[0, 0]], y=[L[0, 1]], mode='markers', marker=dict(size=14, color=L_COL), showlegend=False)],
                    frames=frames)
    fig.update_layout(height=380, margin=dict(l=40, r=10, t=30, b=30),
                      updatemenus=[dict(type='buttons', showactive=False, x=0, y=1.12, buttons=[
                          dict(label='Play', method='animate', args=[None, dict(frame=dict(duration=80, redraw=False),
                                                                                  fromcurrent=True, transition=dict(duration=0))]),
                          dict(label='Pause', method='animate', args=[[None], dict(mode='immediate')])])])
    fig.update_yaxes(scaleanchor='x', scaleratio=1)
    return fig


# ---------------------------------------------------------------- entry point
def render(use_for_analysis):
    s = st.session_state
    st.markdown(
        'Inverse QTC generates other trajectories of the same pair (k, l) that have exactly the **target QTC '
        'sequence**, with the same variant, thresholds, timestamps, pair order and discrete centred rule. A seeded '
        'random walk moves one free observation at a time and keeps a move only if the symbols it affects are '
        'unchanged; every output is then validated against the full forward sequence. Outputs are compatible '
        'examples, not a uniform sample of all solutions.')
    with st.expander('Target', expanded=TARGET_KEY not in s):
        _source_panel()
    t = s.get(TARGET_KEY)
    if t is None:
        st.info('Choose a target source and press **Freeze target**.')
        return
    st.success(f'**Frozen target** ({t.source}): k = object {t.k}, l = object {t.l}, {t.n} observations (tst '
               f'{t.timestamps[0]:g}–{t.timestamps[-1]:g}), {qtc.VARIANT_LABELS[t.variant]}, ε A,B = {t.eps_distance:g}'
               + (f', ε D,E = {t.eps_side:g}' if t.variant == 'C21' else '') +
               f'; units {t.coordinate_unit}, time {t.time_unit}.')
    st.code(' '.join(v or '·' for v in t.tuples[1:-1]), language=None)
    settings = _settings_panel(t)
    errors = settings.validate(t)
    for e in errors:
        st.error(e)
    state = s.get(STATE_KEY)
    stale = state is not None and (state['settings'] != settings or state['target_signature'] != t.signature)
    b = st.columns([1, 1, 1, 3])
    if b[0].button('Initialise', key='qi_init', disabled=bool(errors), type='primary'):
        s[STATE_KEY] = state = {'run': qi.WalkRun(t, settings), 'settings': settings, 'target_signature': t.signature}
        stale = False
    can = state is not None and not stale
    if b[1].button('Generate', key='qi_generate', disabled=not can,
                   help='Up to the generation budget of walks; each walk continues from the last valid state.'):
        state['run'].generate()
    if b[2].button('Reset', key='qi_reset', disabled=not can, help='Back to the original observations; the seed restarts.'):
        state['run'].reset()
    if state is None:
        st.info('Press **Initialise**, then **Generate**.')
    else:
        if stale:
            st.warning('**Settings changed.** The outputs below used earlier settings or another target. Press '
                       '**Initialise** to start again; Generate, Reset, exports and the hand-off are disabled until then.')
        _show(state['run'], use_for_analysis, stale)
    _editor(t, settings, errors)


def _show(run, use_for_analysis, stale):
    t = run.target
    c = run.counts()
    m = st.columns(6)
    for col, (label, key) in zip(m, (('Proposals', 'proposals'), ('Accepted moves', 'accepted_moves'),
                                     ('Walks', 'walks'), ('Distinct outputs', 'distinct_outputs'),
                                     ('Duplicates', 'duplicates'), ('Rejected (symbols)', 'rejected_symbol_change'))):
        col.metric(label, c[key])
    if run.message:
        (st.success if c['distinct_outputs'] and 'No distinct' not in run.message else st.warning)(run.message)
    choices = ['0: original'] + [f'{i}: output {i}' for i in range(1, len(run.outputs) + 1)]
    s = st.session_state
    if s.get('qi_show') not in choices or s.get('_qi_show_n') != len(choices):
        s.qi_show = choices[-1]                 # after Generate or Reset, show the newest output
    s._qi_show_n = len(choices)
    pick = st.selectbox('Show', choices, key='qi_show')
    i = int(pick.split(':')[0])
    K, L = (t.K0, t.L0) if i == 0 else (run.outputs[i - 1]['K'], run.outputs[i - 1]['L'])
    st.plotly_chart(_traj_figure(t, K, L, 'original' if i == 0 else f'output {i}', run.settings.bounds),
                    width='stretch', key='qi_traj')
    st.caption('Dashed: original observations; solid: the shown output; numbers are timestamps; dotted rectangle: bounds.')
    tab, bad = _symbols_table(t.tuples, t, K, L)
    st.markdown(f'**Target and current symbols** (mismatched steps: {bad})')
    st.dataframe(tab, hide_index=True, width='stretch')
    if i:
        o = run.outputs[i - 1]
        st.caption(f"Displacement from the original: max {o['max_displacement']:.4g}, mean {o['mean_displacement']:.4g} "
                   f"{_unit(t.coordinate_unit)}; {o['moved_observations']} of {2 * t.n} observations moved.")
    with st.expander('Smooth playback (visual interpolation only)'):
        st.caption('Positions between samples are linear interpolations drawn for viewing. QTC here is defined only at '
                   'the sampled observations: the animation is not evidence that the sequence holds in continuous time.')
        st.plotly_chart(_playback_figure(t, K, L), width='stretch', key='qi_play')
    st.markdown('**Generation log**')
    st.dataframe(run.log_table(), hide_index=True, width='stretch')

    prov = {'source': t.source, 'dataset': st.session_state.get('filename')}
    meta = run.metadata(prov)
    e = st.columns(3)
    csv = run.trajectories().to_csv(index=False)
    e[0].download_button('Generated trajectories (CSV)', csv, file_name='qtc_inverse_trajectories.csv', mime='text/csv',
                         key='qi_dl_csv', disabled=stale)
    e[1].download_button('Provenance and settings (JSON)', json.dumps(meta, indent=2),
                         file_name='qtc_inverse_metadata.json', mime='application/json', key='qi_dl_meta', disabled=stale)
    e[2].button('Use for analysis', key='qi_use', disabled=stale or not run.outputs, on_click=use_for_analysis,
                args=(csv, f'Inverse QTC: {t.source}, {len(run.outputs)} output(s)',
                      dict(meta, inverse_qtc=True, coordinate_unit=t.coordinate_unit, time_unit=t.time_unit)),
                help='Opens Analysis on config 0 (original) and the outputs; your uploaded dataset is kept '
                     '("Return to observed data").')


# ---------------------------------------------------------------- advanced target editor
def _tuple_options(variant):
    comps = qtc.VARIANTS[variant]
    opts = ['(' + ', '.join(p) + ')' for p in itertools.product('-0+', repeat=len(comps))]
    return opts + ([UNDEF] if variant == 'C21' else [])


def _editor(t, settings, errors):
    s = st.session_state
    with st.expander('Advanced: edit the target and search'):
        st.caption('Change symbols of the target, then run a bounded search that reduces the total violation '
                   '(from the explorer). A solution is claimed only after the full forward sequence equals the edited '
                   'target. Exhausting the budget means no solution was found within it, not that none exists.')
        edits = s.setdefault('qi_edits', {})
        labels = [f'{v:g}' for v in t.timestamps[1:-1]]
        c = st.columns([1, 2, 1, 1])
        step = c[0].selectbox('Step (tst)', labels, key='qi_edit_step')
        idx = labels.index(step) + 1
        current = edits.get(idx, t.tuples[idx])
        opts = _tuple_options(t.variant)
        cur_label = current if current is not None else UNDEF
        if s.get('_qi_edit_for') != idx:
            s.qi_edit_value = cur_label if cur_label in opts else opts[0]
            s._qi_edit_for = idx
        value = c[1].selectbox('New tuple', opts, key='qi_edit_value')
        if c[2].button('Apply edit', key='qi_edit_apply'):
            new = None if value == UNDEF else value
            if new == t.tuples[idx]:
                edits.pop(idx, None)
            else:
                edits[idx] = new
            s.pop(SEARCH_KEY, None)
        if c[3].button('Clear edits', key='qi_edit_clear'):
            edits.clear()
            s.pop(SEARCH_KEY, None)
        tuples = [edits.get(i, v) for i, v in enumerate(t.tuples)]
        if edits:
            st.markdown('Edited steps: ' + ', '.join(f'tst {t.timestamps[i]:g}: {t.tuples[i] or "undefined"} → '
                                                      f'{v or "undefined"}' for i, v in sorted(edits.items())))
        else:
            st.caption('No edits: the search target equals the frozen target.')
        d = st.columns([1, 2])
        iters = d[0].number_input('Iteration budget', 100, qi.MAX_SEARCH_ITERATIONS, step=1000, key='qi_iters',
                                  **_default('qi_iters', 20_000))
        if d[1].button('Search', key='qi_search_btn', disabled=bool(errors)):
            target = t.edited(tuples)
            res = qi.search(target, t.K0, t.L0, settings, iterations=int(iters))
            s[SEARCH_KEY] = {'result': res, 'tuples': tuple(tuples), 'settings': settings, 'iterations': int(iters),
                             'target': target}
        sr = s.get(SEARCH_KEY)
        if sr is None:
            return
        res, target = sr['result'], sr['target']
        if sr['tuples'] != tuple(tuples) or sr['settings'] != settings:
            st.warning('The edits or settings changed since this search; search again.')
        if res['found']:
            st.success(f"Solution found after {res['iterations']} iterations and confirmed: the full forward "
                       'sequence equals the edited target.')
        else:
            st.warning(f"No solution found within {sr['iterations']} iterations (remaining violation "
                       f"{res['violation']:.3g}; {len(res['mismatched_steps'])} step(s) still differ). This does not "
                       'prove that the edited target is impossible.')
        st.plotly_chart(_traj_figure(t, res['K'], res['L'], 'search result', settings.bounds), width='stretch',
                        key='qi_search_traj')
        tab, _ = _symbols_table(target.tuples, target, res['K'], res['L'])
        st.dataframe(tab, hide_index=True, width='stretch')
        if res['found']:
            rows = []
            for cfg, (K, L) in enumerate(((t.K0, t.L0), (res['K'], res['L']))):
                for obj, P in ((t.k, K), (t.l, L)):
                    rows += [(cfg, ts, obj, float(x), float(y)) for ts, (x, y) in zip(t.timestamps, P)]
            meta = qi._clean({'format': 'samtool-qtc-inverse-search', 'edited_target_sequence': target.tuples,
                              'original_target_sequence': t.tuples, 'variant': t.variant,
                              'eps_distance_AB': t.eps_distance, 'eps_side_DE': t.eps_side,
                              'coordinate_unit': t.coordinate_unit, 'time_unit': t.time_unit,
                              'settings': asdict(settings), 'iterations': res['iterations'],
                              'trajectory_configs': '0 = original observations; 1 = search result for the edited target'})
            csv = pd.DataFrame(rows, columns=['config', 'tst', 'obj', 'x', 'y']).to_csv(index=False)
            st.download_button('Search result (CSV)', csv, file_name='qtc_inverse_search.csv', mime='text/csv',
                               key='qi_dl_search')
            st.download_button('Search provenance (JSON)', json.dumps(meta, indent=2),
                               file_name='qtc_inverse_search.json', mime='application/json', key='qi_dl_search_meta')
