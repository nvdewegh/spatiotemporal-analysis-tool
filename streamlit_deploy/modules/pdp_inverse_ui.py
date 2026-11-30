"""Modelling → Inverse PDP: freeze a PDP target, then search by local movement and step halving."""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from modules import pdp_analysis as pdp
from modules import pdp_inverse as inv
from modules import pdp_hitandrun as hr

TARGET_KEY, STATE_KEY, HR_KEY = 'inv_target', 'inv_state', 'inv_hr'
METHOD_COURSE = 'Course heuristic: local movement and step halving (default)'
METHOD_HR = 'Hit-and-Run (adapted from pdp-lib; separate method)'
SRC_PRESET, SRC_PDP = 'Preset', 'Existing PDP result'
MODE_LABELS = {'point': 'Single observation', 'block': 'Rigid block (consecutive observations of one object)'}
COLOURS = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e', '#8c564b', '#e377c2', '#17becf']


def _unit(u, kind='coordinate units'):
    return f'{kind} (unknown)' if not u or u == 'unknown' else u


def _default(key, value):
    return {} if key in st.session_state else {'value': value}


# ---------------------------------------------------------------- target sources
def _pdp_result_spec():
    """(spec dict or None, message). Uses the settings of the last completed PDP analysis."""
    s = st.session_state
    settings, signature, df = s.get('pdp_run_settings'), s.get('pdp_run_signature'), s.get('data')
    if not settings or signature is None or df is None:
        return None, ('No completed PDP analysis in this session. Run Analysis → PDP Analysis first, or use a '
                      'preset.')
    if signature[0] != pdp._data_fingerprint(df):
        return None, 'The last PDP analysis was computed on other data; run it again on the current dataset.'
    system = (settings.get('reference') or {}).get('system', 'G2')
    return {'settings': settings, 'system': system}, ''


def _units():
    meta = ((st.session_state.get('simulated_dataset') or {}).get('metadata') or {})
    if 'coordinate_unit' in meta:
        return meta['coordinate_unit'], meta.get('time_unit', 'unknown')
    if st.session_state.get('simulated_dataset'):
        return 'cell', 'tick'
    return 'unknown', 'unknown'


def _apply_search_defaults(target, preset=None):
    s = st.session_state
    xy = target.original_xy
    span = max(float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])), 1.0)
    bounds = preset['bounds'] if preset else (float(xy[:, 0].min() - 0.5 * span), float(xy[:, 0].max() + 0.5 * span),
                                              float(xy[:, 1].min() - 0.5 * span), float(xy[:, 1].max() + 0.5 * span))
    s.inv_xmin, s.inv_xmax, s.inv_ymin, s.inv_ymax = map(float, bounds)
    s.inv_movable = list(preset['movable']) if preset else list(target.objects)
    s.inv_size = float(preset['step']) if preset else round(0.25 * span, 3)
    s.inv_budget, s.inv_seed, s.inv_mode = 10, 1, 'point'
    s.inv_block_len = min(3, len(target.timestamps))
    manual = preset.get('manual') if preset else None
    s.inv_proposal = 'Manual' if manual else 'Random (seeded)'
    if manual:
        obj, ti, dx, dy = manual
        s.inv_manual_obs = inv.obs_label(obj, target.timestamps[ti])
        s.inv_dx, s.inv_dy = float(dx), float(dy)


def freeze_target():
    """Button callback: freeze the target from the chosen source; clears any earlier run."""
    s = st.session_state
    s.pop(STATE_KEY, None)
    s.pop(HR_KEY, None)
    s.pop('inv_message', None)
    for key in ('hr_anchor', 'hr_show', 'inv_window', 'inv_manual_block'):     # options depend on the target
        s.pop(key, None)
    if s.get('inv_source', SRC_PRESET) == SRC_PRESET:
        key = s.get('inv_preset', 'course_12_3')
        target = inv.preset_target(key)
        s[TARGET_KEY] = target
        _apply_search_defaults(target, inv.PRESETS[key])
        return
    spec, msg = _pdp_result_spec()
    if spec is None:
        s.inv_message = msg
        return
    st_ = spec['settings']
    variant = s.get('inv_pdp_variant')
    unit, time_unit = _units()
    target, errors = inv.make_target(
        s.data, s.get('inv_pdp_config'), st_['objects'], st_['start'], st_['end'], st_['window'], variant,
        tuple(st_['buffer']) if st_.get('buffer') is not None and not isinstance(st_['buffer'], dict) else (0.0, 0.0),
        tuple(st_['rough']) if st_.get('rough') is not None and not isinstance(st_['rough'], dict) else (0.0, 0.0),
        tuple(tuple(p) for p in st_.get('external') or ()), spec['system'],
        source=f"PDP result ({st_.get('filename')})", fingerprint=s.get('dataset_fingerprint') or '',
        coordinate_unit=unit, time_unit=time_unit)
    if errors:
        s.inv_message = ' '.join(errors)
        return
    s[TARGET_KEY] = target
    _apply_search_defaults(target)


def _source_panel():
    s = st.session_state
    source = st.radio('Target source', [SRC_PRESET, SRC_PDP], horizontal=True, key='inv_source')
    can_freeze, why = True, ''
    if source == SRC_PRESET:
        key = st.selectbox('Preset', list(inv.PRESETS), format_func=lambda k: inv.PRESETS[k]['label'], key='inv_preset')
        st.caption(inv.PRESETS[key]['description'])
    else:
        spec, msg = _pdp_result_spec()
        if spec is None:
            st.info(msg)
            can_freeze, why = False, msg
        else:
            st_ = spec['settings']
            for key, options in (('inv_pdp_config', list(st_['configs'])), ('inv_pdp_variant', list(st_['variants']))):
                if key in s and s[key] not in options:
                    del s[key]
            c1, c2 = st.columns(2)
            c1.selectbox('Configuration', list(st_['configs']), key='inv_pdp_config')
            c2.selectbox('Variant', list(st_['variants']), format_func=inv.VARIANT_LABELS.get, key='inv_pdp_variant')
            ok, reason = inv.supported(spec['system'], s.get('inv_pdp_variant'))
            st.caption(f"From the last PDP analysis of {st_.get('filename')}: objects {', '.join(map(str, st_['objects']))}, "
                       f"tst {st_['start']:g}–{st_['end']:g}, window {st_['window']}, reference system {spec['system']}, "
                       f"buffer {st_.get('buffer')}, rough {st_.get('rough')}, "
                       f"{len(st_.get('external') or [])} external point(s).")
            if not ok:
                st.error('Unsupported combination: ' + reason)
                can_freeze, why = False, reason
    st.button('Freeze target', key='inv_freeze', on_click=freeze_target, disabled=not can_freeze, type='primary',
              help=why or 'Records the complete forward PDP specification and its target matrices.')
    msg = s.get('inv_message')
    if msg:
        st.error(msg)


def _target_summary(t):
    bx, by = t.effective_buffer()
    rx, ry = t.effective_rough()
    st.success(f"**Frozen target** ({t.source}): configuration {t.config}, objects {', '.join(map(str, t.objects))}, "
               f"{len(t.timestamps)} timestamps (tst {t.timestamps[0]:g}–{t.timestamps[-1]:g}), window {t.window}, "
               f"{len(t.matrices)} window(s), {inv.VARIANT_LABELS[t.variant]}, {t.reference_system} (x, y), "
               f"buffer ({bx:g}, {by:g}), rough ({rx:g}, {ry:g}), {len(t.external)} fixed external point(s); "
               f"units: {t.coordinate_unit}, time {t.time_unit}.")


# ---------------------------------------------------------------- search settings
def _settings_panel(t):
    s = st.session_state
    c1, c2, c3 = st.columns(3)
    mode = c1.radio('Move', list(MODE_LABELS), format_func=MODE_LABELS.get, key='inv_mode')
    block_len = c1.number_input('Block length (observations)', 1, len(t.timestamps), step=1, key='inv_block_len',
                                disabled=mode != 'block')
    movable = c2.multiselect('Movable objects', list(t.objects), key='inv_movable',
                             help='The other objects and all external points stay fixed.')
    seed = c2.number_input('Seed', 0, 10**9, step=1, key='inv_seed')
    step = c3.number_input('Proposal size (displacement length)', min_value=1e-6, step=0.1, format='%.4f', key='inv_size')
    budget = c3.number_input('Halving budget', 0, inv.MAX_BUDGET, step=1, key='inv_budget',
                             help='Number of halvings after the first attempt; then the move fails and the previous '
                                  'valid configuration is kept.')
    b = st.columns(4)
    bounds = tuple(float(b[i].number_input(lbl, step=0.5, format='%.3f', key=k)) for i, (lbl, k) in
                   enumerate((('x min', 'inv_xmin'), ('x max', 'inv_xmax'), ('y min', 'inv_ymin'), ('y max', 'inv_ymax'))))
    st.caption(f'Bounds apply to moved observations, in {_unit(t.coordinate_unit)}. They are a declared restriction, not '
               'part of the PDP matrices.')
    return inv.SearchSettings(mode=mode, block_length=int(block_len), movable=tuple(movable), seed=int(seed),
                              bounds=bounds, step=float(step), budget=int(budget))


def _manual_panel(t, settings):
    """Proposal controls; returns (rows, displacement) for a manual proposal or (None, None)."""
    s = st.session_state
    proposal = st.radio('Proposal', ['Random (seeded)', 'Manual'], horizontal=True, key='inv_proposal')
    if proposal != 'Manual':
        return None, None
    movable = settings.movable or t.objects
    c1, c2, c3 = st.columns([2, 1, 1])
    if settings.mode == 'point':
        options = [inv.obs_label(o, tt) for o, tt, _, _ in t.observations if o in movable]
        if s.get('inv_manual_obs') not in options:
            s.pop('inv_manual_obs', None)
        if not options:
            return None, None
        label = c1.selectbox('Observation', options, key='inv_manual_obs')
        rows = [i for i, (o, tt, _, _) in enumerate(t.observations) if inv.obs_label(o, tt) == label]
    else:
        L = settings.block_length
        options = [f'object {o}, from tst {t.timestamps[k]:g}' for o in movable
                   for k in range(len(t.timestamps) - L + 1)]
        if s.get('inv_manual_block') not in options:
            s.pop('inv_manual_block', None)
        if not options:
            return None, None
        choice = c1.selectbox('Block', options, key='inv_manual_block')
        o_txt, k_txt = choice[len('object '):].split(', from tst ')
        obj = next(o for o in movable if str(o) == o_txt)
        k = next(i for i, tt in enumerate(t.timestamps) if f'{tt:g}' == k_txt)
        times = t.timestamps[k:k + L]
        rows = [i for i, (o, tt, _, _) in enumerate(t.observations) if o == obj and tt in times]
    dx = c2.number_input('dx', step=0.5, format='%.4f', key='inv_dx', **_default('inv_dx', 1.0))
    dy = c3.number_input('dy', step=0.5, format='%.4f', key='inv_dy', **_default('inv_dy', 0.0))
    return rows, (float(dx), float(dy))


# ---------------------------------------------------------------- figures
def _trajectory_figure(run):
    t = run.target
    fig = go.Figure()
    orig, cur = t.original_xy, run.xy
    x0, x1, y0, y1 = run.settings.bounds
    fig.add_shape(type='rect', x0=x0, x1=x1, y0=y0, y1=y1, line=dict(color='#bbbbbb', dash='dot'))
    for k, o in enumerate(t.objects):
        idx = [i for i, ob in enumerate(t.observations) if ob[0] == o]
        col = COLOURS[k % len(COLOURS)]
        fig.add_trace(go.Scatter(x=orig[idx, 0], y=orig[idx, 1], mode='lines+markers', name=f'object {o} original',
                                 line=dict(color=col, dash='dash', width=1), marker=dict(size=6, symbol='circle-open'),
                                 opacity=0.6))
        fig.add_trace(go.Scatter(x=cur[idx, 0], y=cur[idx, 1], mode='lines+markers+text', name=f'object {o} generated',
                                 line=dict(color=col, width=2), marker=dict(size=8),
                                 text=[f'{t.observations[i][1]:g}' for i in idx], textposition='top center'))
    if t.external:
        fig.add_trace(go.Scatter(x=[p[1] for p in t.external], y=[p[2] for p in t.external], mode='markers+text',
                                 text=[p[0] for p in t.external], textposition='bottom center', name='external (fixed)',
                                 marker=dict(symbol='star', size=14, color='black')))
    if run.last_candidate is not None:
        cand, _, rows = run.last_candidate
        fig.add_trace(go.Scatter(x=cand[rows, 0], y=cand[rows, 1], mode='markers', name='last rejected candidate',
                                 marker=dict(symbol='x', size=11, color='#e74c3c')))
    fig.update_layout(height=430, margin=dict(l=40, r=10, t=30, b=30),
                      xaxis_title=f'x ({t.coordinate_unit})', yaxis_title=f'y ({t.coordinate_unit})',
                      legend=dict(orientation='h', y=-0.2))
    fig.update_yaxes(scaleanchor='x', scaleratio=1)
    return fig


def _matrix_figure(target, w, compared, title):
    labels = list(target.point_labels[w])
    titles = []
    for d in inv.DESCRIPTORS:
        titles += [f'{d}: target', f'{d}: {title}', f'{d}: differing cells']
    fig = make_subplots(rows=2, cols=3, horizontal_spacing=0.07, vertical_spacing=0.14, subplot_titles=titles)
    scale = [[0, pdp.INEQ_COLORS[0]], [0.333, pdp.INEQ_COLORS[0]], [0.333, pdp.INEQ_COLORS[1]],
             [0.667, pdp.INEQ_COLORS[1]], [0.667, pdp.INEQ_COLORS[2]], [1, pdp.INEQ_COLORS[2]]]
    for r, d in enumerate(inv.DESCRIPTORS, start=1):
        tm, cm = np.asarray(target.matrices[w][r - 1]), np.asarray(compared[r - 1])
        for c, m in ((1, tm), (2, cm)):
            fig.add_trace(go.Heatmap(z=m, x=labels, y=labels, zmin=0, zmax=2, colorscale=scale, showscale=False,
                                     text=[[inv.REL[int(v)] for v in row] for row in m], texttemplate='%{text}',
                                     hovertemplate='%{y} vs %{x}: %{text}<extra></extra>'), row=r, col=c)
        diff = (tm != cm).astype(int)
        fig.add_trace(go.Heatmap(z=diff, x=labels, y=labels, zmin=0, zmax=1, showscale=False,
                                 colorscale=[[0, '#f4f4f4'], [1, '#e65100']],
                                 hovertemplate='%{y} vs %{x}: ' + '%{z}<extra>1 = differs</extra>'), row=r, col=3)
    n = len(labels)
    fig.update_yaxes(autorange='reversed')
    fig.update_layout(height=max(420, 2 * (60 + 26 * n)), margin=dict(l=60, r=10, t=40, b=40))
    return fig


# ---------------------------------------------------------------- entry point
def render(use_for_analysis):
    s = st.session_state
    st.markdown(
        'Inverse PDP generates configurations that reproduce a **frozen target** PDP representation exactly '
        '(course Chapter 12). Starting from the original observations, one observation or a rigid block is '
        'moved; the complete forward PDP representation is recomputed (external points fixed, buffer subpoints '
        'regenerated from the moved observations) and the move is accepted only if every target matrix matches. '
        'Otherwise the original displacement is halved in the same direction, within a finite budget (the course '
        'heuristic, the default). *Hit-and-Run* is a separate method for supported targets. Every result is a '
        'compatible configuration, not the original and not a uniform sample of all solutions; PDP validity alone '
        'says nothing about realistic speed or smoothness.')
    with st.expander('Target', expanded=TARGET_KEY not in s):
        _source_panel()
    target = s.get(TARGET_KEY)
    if target is None:
        st.info('Choose a target source and press **Freeze target**.')
        return
    _target_summary(target)
    method = st.radio('Method', [METHOD_COURSE, METHOD_HR], key='inv_method',
                      help='The course heuristic is the default teaching method. Hit-and-Run is a separately '
                           'labelled sampler adapted from pdp-lib, for supported targets only.')
    if method == METHOD_HR:
        _render_hit_and_run(target, use_for_analysis)
        return
    settings = _settings_panel(target)
    rows, disp = _manual_panel(target, settings)
    errors = settings.validate(target)
    for e in errors:
        st.error(e)
    state = s.get(STATE_KEY)
    stale = state is not None and (state['settings'] != settings or state['target_signature'] != target.signature)
    b = st.columns([1, 1, 1, 1, 2])
    if b[0].button('Initialise', key='inv_init', disabled=bool(errors), type='primary'):
        s[STATE_KEY] = state = {'run': inv.InverseRun(target, settings), 'settings': settings,
                                'target_signature': target.signature}
        stale = False
    can_act = state is not None and not stale
    n = b[3].number_input('N', 1, inv.MAX_RUN, step=1, key='inv_n', **_default('inv_n', 10),
                          label_visibility='collapsed')
    if b[1].button('Step', key='inv_step', disabled=not can_act):
        state['run'].step(rows, disp)
    if b[2].button(f'Run {int(n)}', key='inv_runn', disabled=not can_act,
                   help='Seeded random proposals (a manual proposal is used by Step only).'):
        state['run'].run(int(n))
    if b[4].button('Reset', key='inv_reset', disabled=not can_act,
                   help='Back to the original observations; the seed restarts.'):
        state['run'].reset()
    if state is None:
        st.info('Press **Initialise** to start a search from the original observations with these settings.')
        return
    if stale:
        st.warning('**Settings changed.** The search below used earlier settings or another target. Press '
                   '**Initialise** to start again with the current settings; Step, Run and Reset are disabled until then.')
    _show(state['run'], use_for_analysis, stale)


def _show(run, use_for_analysis, stale):
    t = run.target
    c = run.counts()
    m = st.columns(5)
    m[0].metric('Moves', c['moves'])
    m[1].metric('Accepted', c['accepted_moves'])
    m[2].metric('Failed', c['failed_moves'])
    m[3].metric('Attempts', c['evaluated_or_tested_attempts'])
    m[4].metric('Distinct configurations', c['distinct_configurations'])
    if run.history:
        last = run.history[-1]
        msg = f"Move {last['move']} ({last['selection']}, proposal ({last['proposal'][0]:.4g}, {last['proposal'][1]:.4g})): {last['outcome']}."
        (st.success if last['accepted'] else st.warning)(msg)
        for note in last['notes']:
            st.caption(note)
    st.plotly_chart(_trajectory_figure(run), width='stretch', key='inv_traj')
    st.caption('Dashed: original observations; solid: current generated configuration (the last valid one); '
               'numbers are timestamps; dotted rectangle: bounds.')

    st.subheader('Matrices')
    c1, c2 = st.columns([1, 2])
    nw = len(t.matrices)
    w = int(c1.number_input('Window', 1, nw, step=1, key='inv_window', **_default('inv_window', 1))) - 1 if nw > 1 else 0
    options = ['Current configuration'] + (['Last rejected candidate'] if run.last_candidate is not None else [])
    what = c2.radio('Compare the target with', options, horizontal=True, key='inv_compare')
    xy = run.last_candidate[0] if what == 'Last rejected candidate' else run.xy
    mats, _, _ = inv.forward(t, xy)
    st.caption(f'Window {w + 1} of {nw}: tst {t.timestamps[w]:g}–{t.timestamps[w + t.window - 1]:g}. '
               '< row before column, = equal (within Rough), > row after column. Labels: object@tst, buffer '
               'subpoints _L/_R/_B/_U, ext: fixed external points.')
    st.plotly_chart(_matrix_figure(t, w, mats[w], 'current' if what.startswith('Current') else 'candidate'),
                    width='stretch', key='inv_mats')
    diff = inv.mismatches(t, mats)
    st.caption(f'Differing cells in all windows: {inv.n_mismatched(diff)}.')

    st.subheader('Proposal and halving history')
    st.dataframe(run.history_table(), hide_index=True, width='stretch')

    st.subheader('Export and analysis')
    s = st.session_state
    prov = {'source': t.source, 'dataset': s.get('filename'), 'dataset_fingerprint': t.dataset_fingerprint}
    meta = run.metadata(prov)
    e = st.columns(3)
    e[0].download_button('Generated trajectories (CSV)', run.trajectories_csv(), file_name='pdp_inverse_trajectories.csv',
                         mime='text/csv', key='inv_dl_csv', disabled=stale)
    e[1].download_button('Provenance and settings (JSON)', json.dumps(meta, indent=2),
                         file_name='pdp_inverse_metadata.json', mime='application/json', key='inv_dl_meta',
                         disabled=stale)
    label = f"Inverse PDP: {t.source}, {c['distinct_configurations']} generated configuration(s)"
    e[2].button('Use for analysis', key='inv_use', disabled=stale, on_click=use_for_analysis,
                args=(run.trajectories_csv(), label, dict(meta, coordinate_unit=t.coordinate_unit,
                                                          time_unit=t.time_unit, inverse_pdp=True,
                                                          description='config 0 = original observations; '
                                                                      'configs 1..k = generated configurations.')),
                help='Opens the Analysis area on config 0 (original) and the generated configurations; your '
                     'uploaded dataset is kept ("Return to observed data").')
    st.caption('CSV: config,tst,obj,x,y (config 0 = original observations, 1..k = distinct accepted configurations in '
               f'order), coordinates in {_unit(t.coordinate_unit)}, tst in {_unit(t.time_unit, "time units")}. External points stay fixed and are '
               'listed in the JSON.')


# ---------------------------------------------------------------- Hit-and-Run (separate method)
def _hr_settings(t):
    s = st.session_state
    ok, reason = hr.supported(t)
    if not ok:
        st.error('Hit-and-Run is disabled for this target. ' + reason)
        st.caption('Supported: G2 (x, y), Fundamental or Rough, one window covering the whole episode, no buffers; '
                   'external points act as fixed anchors. Use the course heuristic for the other targets.')
        return None
    c = st.columns(5)
    seed = c[0].number_input('Seed', 0, 10**9, step=1, key='hr_seed', **_default('hr_seed', 1))
    n = c[1].number_input('Samples', 1, hr.MAX_SAMPLES, step=1, key='hr_n', **_default('hr_n', 10))
    burn = c[2].number_input('Burn-in steps', 0, hr.MAX_STEPS, step=100, key='hr_burn', **_default('hr_burn', 500))
    thin = c[3].number_input('Thinning', 1, 1000, step=1, key='hr_thin', **_default('hr_thin', 10))
    margin = c[4].number_input('Strictness margin', min_value=1e-12, format='%.1e', key='hr_margin',
                               **_default('hr_margin', 1e-6),
                               help='Strict relations (< and >) are sampled with a difference of at least Rough + '
                                    'margin, away from the tie boundary. Recorded in the export.')
    b = st.columns(4)
    bounds = tuple(float(b[i].number_input(lbl, step=0.5, format='%.3f', key=k)) for i, (lbl, k) in
                   enumerate((('x min', 'inv_xmin'), ('x max', 'inv_xmax'), ('y min', 'inv_ymin'), ('y max', 'inv_ymax'))))
    a = st.columns([3, 1])
    default_anchor = [o for o in t.objects if o not in (s.get('inv_movable') or t.objects)]
    anchored = a[0].multiselect('Anchored objects (all observations fixed)', list(t.objects), key='hr_anchor',
                                **({} if 'hr_anchor' in s else {'default': default_anchor}))
    ends = a[1].checkbox('Fix endpoints', key='hr_ends', help='First and last observation of every object.')
    return hr.HRSettings(seed=int(seed), n_samples=int(n), burn_in=int(burn), thin=int(thin), margin=float(margin),
                         bounds=bounds, anchored_objects=tuple(anchored), fix_endpoints=bool(ends))


def _render_hit_and_run(t, use_for_analysis):
    s = st.session_state
    st.caption('Hit-and-Run samples the convex set of x values and the convex set of y values that reproduce the '
               'target (G2 descriptors are independent), after removing every coordinate difference the constraints '
               'force to be constant. Each combined candidate is accepted only if SAMTool\'s forward PDP reproduces '
               'every target matrix. Samples are successive states of one Markov chain after burn-in and thinning: '
               'they are not claimed to be independent or fully mixed.')
    settings = _hr_settings(t)
    if settings is None:
        return
    errors = settings.validate(t)
    for e in errors:
        st.error(e)
    if st.button('Sample', key='hr_sample', type='primary', disabled=bool(errors)):
        s[HR_KEY] = {'result': hr.run(t, settings), 'settings': settings, 'target_signature': t.signature}
    res = s.get(HR_KEY)
    if res is None:
        st.info('Press **Sample**.')
        return
    stale = res['settings'] != settings or res['target_signature'] != t.signature
    if stale:
        st.warning('**Settings changed.** These samples used earlier settings; press **Sample** again. Exports and '
                   'the hand-off are disabled until then.')
    r = res['result']
    if r['status'] != 'ok':
        st.error(r['message'])
        return
    c = r['counts']
    m = st.columns(4)
    m[0].metric('Requested', c['requested'])
    m[1].metric('Distinct samples', c['distinct'])
    m[2].metric('Duplicates (not counted)', c['duplicates'])
    m[3].metric('Rejected by forward PDP', c['rejected_by_forward_pdp'])
    (st.success if c['distinct'] else st.warning)(r['message'])
    rep = pd.DataFrame(r['reports']).T
    rep.index.name = 'descriptor'
    st.markdown('**Sampled region per descriptor**')
    st.dataframe(rep, width='stretch')
    st.caption('implied_fixed: coordinates the constraints fix although they are not anchored; '
               'implied_ties_removed: coordinates tied to another one (constant difference), removed before sampling; '
               'free_dimensions: dimension actually sampled.')
    samples = r['samples']
    if samples:
        opts = [f'{i}' for i in range(1, len(samples) + 1)]
        if s.get('hr_show') not in opts:
            s.pop('hr_show', None)
        k = int(st.selectbox('Show sample', opts, key='hr_show'))
        fake = type('R', (), {})()
        fake.target, fake.xy, fake.last_candidate = t, samples[k - 1], None
        fake.settings = type('S', (), {'bounds': settings.bounds})()
        st.plotly_chart(_trajectory_figure(fake), width='stretch', key='hr_traj')
    st.markdown('**Samples**')
    st.dataframe(pd.DataFrame(r['records']), hide_index=True, width='stretch')
    meta = hr.metadata(t, settings, r, {'source': t.source, 'dataset': s.get('filename')})
    csv = hr.trajectories(t, samples).to_csv(index=False)
    e = st.columns(3)
    e[0].download_button('Samples (CSV)', csv, file_name='pdp_hit_and_run_samples.csv', mime='text/csv',
                         key='hr_dl_csv', disabled=stale)
    e[1].download_button('Provenance and settings (JSON)', json.dumps(meta, indent=2),
                         file_name='pdp_hit_and_run_metadata.json', mime='application/json', key='hr_dl_meta',
                         disabled=stale)
    e[2].button('Use for analysis', key='hr_use', disabled=stale or not samples, on_click=use_for_analysis,
                args=(csv, f'Inverse PDP (Hit-and-Run): {t.source}, {len(samples)} sample(s)',
                      dict(meta, inverse_pdp=True, coordinate_unit=t.coordinate_unit, time_unit=t.time_unit)))
