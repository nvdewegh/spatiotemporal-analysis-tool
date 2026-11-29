"""
Modelling area of SAMTool (Streamlit rendering only; the numerical engines are in modelling_ca,
modelling_ants and modelling_pedestrians).

State: every model keeps its own dict in ``st.session_state`` (``mdl_state_<model>``) holding the
displayed run, the playing flag and comparison/batch results. Nothing is global, so sessions never
share a run. Pending settings are the widget values; the displayed run keeps the configuration that
produced it. A run only advances through Run / Step / Run N steps (or while playing): view changes,
downloads and other reruns never advance it.
"""
import json
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules import modelling_ca as ca, modelling_ants as ants, modelling_pedestrians as ped, modelling_io as mio

AREA_CA, AREA_ABM = 'Cellular automata', 'Agent-based modelling'
AREA_INV = 'Inverse PDP'
AREA_IQTC = 'Inverse QTC'
ABM_ANTS, ABM_PED = 'Ant foraging', 'Pedestrian corridor'
ALIVE, DEAD, GRID_LINE = '#1f2937', '#eef2f7', '#c3ccd8'
BLUE, ORANGE, RED, GREY = '#2563eb', '#ea580c', '#dc2626', '#6b7280'
HAS_FRAGMENT = hasattr(st, 'fragment')


# ======================================================================================== shared helpers
def _state(model):
    return st.session_state.setdefault(f'mdl_state_{model}', {'run': None, 'playing': False, 'last': 0.0})


def _wkey(model, field):
    return f'mdl_{model}_{field}'


def _set_default(model, cfg):
    """
    Give every settings widget its value: the model's remembered settings when Streamlit has dropped the
    widget state (after visiting another model), otherwise the default.
    """
    saved = st.session_state.get(f'mdl_saved_{model}', {})
    for name, value in cfg.to_dict().items():
        key = _wkey(model, name)
        if key not in st.session_state:
            value = saved.get(name, value)
            st.session_state[key] = ','.join(map(str, value)) if isinstance(value, list) else value


def _remember(model, cfg):
    """Keep the current widget values outside Streamlit's temporary widget state."""
    st.session_state[f'mdl_saved_{model}'] = {name: st.session_state[_wkey(model, name)] for name in cfg.to_dict()}


# Results that belong to one source run (comparison / batch) and selections that refer to its agents
RESULT_KEYS = {'cellular_automata': ['mdl_ca_cmp'], 'ant_foraging': ['mdl_ant_cmp', 'mdl_ant_selected'],
               'pedestrian_corridor': ['mdl_ped_cmp', 'mdl_ped_selected']}


def _clear_results(model):
    for key in RESULT_KEYS[model]:
        st.session_state.pop(key, None)
    _state(model).pop('batch', None)


def _run_signature(run):
    """Identifies the source of derived results: the full settings plus the exact initial state."""
    initial = getattr(run, 'initial', None)
    return (json.dumps(run.cfg.to_dict(), sort_keys=True),
            None if initial is None else hash(initial.tobytes()))


def _current_result(key, run):
    """A stored comparison only while it belongs to the displayed run; an outdated one is discarded."""
    res = st.session_state.get(key)
    if not isinstance(res, dict) or res.get('sig') != _run_signature(run):
        st.session_state.pop(key, None)
        return None
    return res['data']


def _load_demo(model, cfg, run):
    """Button callback: apply a complete, documented configuration and start it paused at step 0."""
    _apply_settings_to_widgets(model, cfg)
    _remember(model, cfg)
    state = _state(model)
    state['run'], state['playing'] = run, False
    _clear_results(model)
    st.session_state[f'mdl_demo_msg_{model}'] = True


def _apply_settings_to_widgets(model, cfg):
    for name, value in cfg.to_dict().items():
        st.session_state[_wkey(model, name)] = ','.join(map(str, value)) if isinstance(value, list) else value


def _settings_box(model, cfg_pending):
    """Export / import of model settings (applied to the pending settings; Initialise to run them)."""
    with st.expander('Save or load settings'):
        text = mio.settings_json(model, cfg_pending)
        st.download_button('Download settings (JSON)', text, file_name=f'samtool_{model}_settings.json',
                           mime='application/json', key=f'dl_set_{model}')
        st.text_area('Paste settings to import', key=f'mdl_import_{model}', height=100)

        def do_import():
            cfg, errors = mio.parse_settings(st.session_state.get(f'mdl_import_{model}', ''), model)
            if errors:
                st.session_state[f'mdl_import_msg_{model}'] = ('error', 'Settings not imported; nothing changed.\n\n- '
                                                               + '\n- '.join(errors))
            else:
                _apply_settings_to_widgets(model, cfg)
                st.session_state[f'mdl_import_msg_{model}'] = ('ok', 'Settings imported as pending settings. '
                                                               'Press Initialise to start a run with them.')
        st.button('Import settings', key=f'btn_imp_{model}', on_click=do_import)
        msg = st.session_state.pop(f'mdl_import_msg_{model}', None)
        if msg:
            (st.error if msg[0] == 'error' else st.success)(msg[1])


def _playback(model, state, cfg_pending, errors, make_run, unit):
    """Initialise / Run-Pause / Step / Reset / Run N steps. Returns the current run (or None)."""
    run = state['run']
    if run is not None and state['playing'] and run.cfg.to_dict() != cfg_pending.to_dict():
        state['playing'] = False
        st.info('Playback paused because a setting changed. Press **Initialise** to run the new settings.')
    if st.session_state.pop(f'mdl_demo_msg_{model}', False):
        st.success('Demonstration loaded and paused at its initial state.')
    c = st.columns([1.2, 1, 1, 1, 1.3, 1])
    if c[0].button('Initialise', key=f'btn_init_{model}', type='primary', disabled=bool(errors),
                   help='Start a new run from the pending settings'):
        state['run'], state['playing'] = make_run(cfg_pending), False
        _clear_results(model)
        run = state['run']
    playing = state['playing']
    if c[1].button('Pause' if playing else 'Run', key=f'btn_play_{model}', disabled=run is None or not HAS_FRAGMENT):
        state['playing'] = not playing
        state['last'] = 0.0
    if c[2].button('Step', key=f'btn_step_{model}', disabled=run is None):
        state['playing'] = False
        run.advance(1)
    if c[3].button('Reset', key=f'btn_reset_{model}', disabled=run is None,
                   help='Back to the exact initial state of this run (same seed)'):
        state['playing'] = False
        run.reset()
    n_steps = c[4].number_input(f'{unit.capitalize()}s', 1, 1000, 10, key=f'mdl_nsteps_{model}',
                                label_visibility='collapsed')
    if c[5].button(f'Run {int(n_steps)}', key=f'btn_runn_{model}', disabled=run is None):
        state['playing'] = False
        run.advance(int(n_steps))
    with st.expander('Playback speed (display only)'):
        s = st.session_state
        st.slider('Seconds between frames', 0.1, 2.0, step=0.1, key=f'mdl_interval_{model}',
                  **({} if f'mdl_interval_{model}' in s else {'value': 0.4}))
        st.slider(f'{unit.capitalize()}s per frame', 1, 20, key=f'mdl_perframe_{model}',
                  **({} if f'mdl_perframe_{model}' in s else {'value': 1}))
        st.caption('Playback speed only changes how often the view is redrawn. The simulated sequence is '
                   'identical however fast or slowly it is shown.')
    if errors:
        st.error('Pending settings cannot be run:\n\n- ' + '\n- '.join(errors))
    if run is not None and run.cfg.to_dict() != cfg_pending.to_dict():
        st.warning('The settings above have changed since this run was initialised. The view still shows the '
                   'run produced by its own settings. Press **Initialise** to start a new run with the new settings.')
    if not HAS_FRAGMENT:
        st.caption('Continuous playback needs a newer Streamlit; use Step or Run N instead.')
    return state['run']


def _live(model, state, draw):
    """Draw the view; while playing, redraw in a fragment that advances the run at the display rate."""
    run = state['run']
    if run is None:
        st.info('Press **Initialise** to create a run from the settings.')
        return
    if not (state['playing'] and HAS_FRAGMENT):
        draw(run, False)
        return
    interval = float(st.session_state.get(f'mdl_interval_{model}', 0.4))
    per_frame = int(st.session_state.get(f'mdl_perframe_{model}', 1))

    @st.fragment(run_every=interval)
    def frame():
        now = time.time()
        if state['playing'] and now - state['last'] >= 0.8 * interval:     # other reruns do not advance it
            run.advance(per_frame)
            state['last'] = now
        if run.at_limit:
            state['playing'] = False
            st.rerun()
        draw(run, True)
    frame()


def _line(df, x, ys, title, ytitle, colours=None, height=240):
    fig = go.Figure()
    for k, y in enumerate(ys):
        fig.add_trace(go.Scatter(x=df[x], y=df[y], mode='lines', name=y.replace('_', ' '),
                                 line=dict(color=(colours or [None] * len(ys))[k], dash=['solid', 'dash', 'dot'][k % 3])))
    fig.update_layout(title=title, height=height, margin=dict(l=40, r=10, t=40, b=30), xaxis_title=x,
                      yaxis_title=ytitle, legend=dict(orientation='h', y=-0.3))
    return fig


def _explain(entities, environment, rules, emerges, assumptions):
    with st.expander('About this model: entities, environment, rules, what emerges, assumptions'):
        for title, text in (('Entities', entities), ('Environment', environment), ('Rules', rules),
                            ('What emerges', emerges), ('Assumptions', assumptions)):
            st.markdown(f'**{title}.** {text}')


# ======================================================================================== entry point
def render(use_for_analysis):
    """``use_for_analysis(csv_text, label, metadata)`` hands a simulated dataset to the analysis area."""
    st.header('Modelling')
    st.caption('Acquisition → analysis → modelling. A simulation generates outcomes from explicit assumptions; '
               'a pattern it produces is evidence about the implemented model, not proof that the same mechanism '
               'explains a real population.')
    family = st.radio('Model family', [AREA_CA, AREA_ABM, AREA_INV, AREA_IQTC], horizontal=True, key='mdl_family')
    if family == AREA_IQTC:
        from modules import qtc_inverse_ui
        qtc_inverse_ui.render(use_for_analysis)
        return
    if family == AREA_INV:
        from modules import pdp_inverse_ui
        pdp_inverse_ui.render(use_for_analysis)
        return
    if family == AREA_CA:
        render_ca()
    else:
        sub = st.radio('Agent-based model', [ABM_ANTS, ABM_PED], horizontal=True, key='mdl_abm')
        st.caption('Both examples use a grid for the environment, yet every agent keeps its own identity and makes '
                   'its own local decisions. CA and ABM can overlap in some formulations, especially when an agent '
                   'model uses a cellular environment (the ants\' pheromone field is such a cellular component).')
        if sub == ABM_ANTS:
            render_ants(use_for_analysis)
        else:
            render_pedestrians(use_for_analysis)
    with st.expander('Learning activities'):
        st.markdown(ACTIVITIES)


ACTIVITIES = """
1. **3 × 5 blinker.** Predict the next generation of the course example, check the neighbour-count table, then press *Step*.
2. **Glider.** Run the glider for four generations. Explain why the pattern appears to move while no fixed cell travels.
3. **Update sequence.** Keep the initial state fixed and compare synchronous with sequential updates (or Moore with von Neumann neighbours) in *Compare two settings*.
4. **Ants.** Run the comparison with and without pheromone following, then with stronger evaporation. What does the pheromone field contribute?
5. **Pedestrians.** Start from mixed positions, change one local interaction setting and compare exits and directional mixing.
6. **Hand-off.** Send a sampled agent run to an analysis method (e.g. Clustering or Visual Exploration) and explain what the result reveals about the simulated rules, rather than about real ants or people.

Write down your prediction **before** running each experiment.
"""


# ======================================================================================== cellular automata
CA_M = ca.MODEL_ID


def _ca_preset_changed():
    p = ca.PRESETS[st.session_state[_wkey(CA_M, 'preset')]]
    st.session_state[_wkey(CA_M, 'height')] = p['height']
    st.session_state[_wkey(CA_M, 'width')] = p['width']
    if 'boundary' in p:
        st.session_state[_wkey(CA_M, 'boundary')] = p['boundary']


CA_DEMOS = ('course_blinker', 'glider', 'gosper_gun')


def _load_ca_demo():
    preset = st.session_state.get('mdl_ca_demo', 'course_blinker')
    p = ca.PRESETS[preset]
    cfg = ca.CAConfig(preset=preset, height=p['height'], width=p['width'], boundary='bounded')  # B3/S23, Moore, synchronous
    _load_demo(CA_M, cfg, ca.CARun(cfg))
    st.session_state[f'mdl_perframe_{CA_M}'] = 1
    st.session_state[f'mdl_interval_{CA_M}'] = 0.5 if preset == 'course_blinker' else 0.3


def _ca_pending():
    s = st.session_state
    k = lambda f: s[_wkey(CA_M, f)]
    try:
        birth, survival = ca.parse_counts(k('birth')), ca.parse_counts(k('survival'))
        errors = []
    except ValueError:
        birth, survival, errors = (3,), (2, 3), ['Birth and survival must be lists of whole numbers, e.g. 3 or 2,3.']
    cfg = ca.CAConfig(preset=k('preset'), height=int(k('height')), width=int(k('width')), boundary=k('boundary'),
                      neighbourhood=k('neighbourhood'), radius=int(k('radius')), birth=birth, survival=survival,
                      update=k('update'), seed=int(k('seed')), density=float(k('density')))
    return cfg, errors + ca.validate(cfg)


def ca_grid_figure(grid, height=520):
    h, w = grid.shape
    if h * w <= 80 * 80:
        rows, cols = np.indices((h, w))
        alive = grid.ravel().astype(bool)
        size = max(3, min(46, int((height - 80) / max(h, w * 0.75)) - 1))
        fig = go.Figure(go.Scatter(
            x=cols.ravel(), y=rows.ravel(), mode='markers',
            marker=dict(symbol='square', size=size, color=np.where(alive, ALIVE, DEAD), line=dict(width=0.5, color=GRID_LINE)),
            customdata=np.where(alive, 'alive', 'dead'),
            hovertemplate='row %{y}, column %{x}: %{customdata}<extra></extra>', showlegend=False))
    else:
        fig = go.Figure(go.Heatmap(z=grid, colorscale=[[0, DEAD], [1, ALIVE]], showscale=False, zmin=0, zmax=1,
                                   hovertemplate='row %{y}, column %{x}: %{z}<extra></extra>'))
    fig.update_xaxes(title='column', range=[-0.5, w - 0.5], dtick=1 if w <= 20 else None, side='top',
                     showgrid=False, zeroline=False)
    fig.update_yaxes(title='row', range=[h - 0.5, -0.5], dtick=1 if h <= 20 else None, scaleanchor='x',
                     showgrid=False, zeroline=False)
    fig.update_layout(height=height, margin=dict(l=40, r=10, t=40, b=10), plot_bgcolor='white', dragmode=False)
    return fig


def render_ca():
    state = _state(CA_M)
    _set_default(CA_M, ca.CAConfig())
    st.subheader('Cellular automata: Game of Life and experiments')
    left, right = st.columns([1, 2.6])
    with left:
        st.markdown('**Classroom demonstration**')
        st.selectbox('Demonstration', list(CA_DEMOS), format_func=lambda p: ca.PRESETS[p]['label'],
                     key='mdl_ca_demo', label_visibility='collapsed')
        st.button('Load demonstration', key='btn_demo_ca', on_click=_load_ca_demo, use_container_width=True,
                  help='Canonical Game of Life (B3/S23, Moore radius 1, synchronous, bounded) with the '
                       'demonstration\'s own grid size; paused at generation 0')
        st.divider()
        st.selectbox('Preset', list(ca.PRESETS), format_func=lambda p: ca.PRESETS[p]['label'],
                     key=_wkey(CA_M, 'preset'), on_change=_ca_preset_changed)
        st.markdown('**Rule** (B = birth, S = survival)')
        b1, b2 = st.columns(2)
        b1.text_input('Birth counts B', key=_wkey(CA_M, 'birth'))
        b2.text_input('Survival counts S', key=_wkey(CA_M, 'survival'))
        try:
            st.caption(ca.rule_explanation(ca.parse_counts(st.session_state[_wkey(CA_M, 'birth')]),
                                           ca.parse_counts(st.session_state[_wkey(CA_M, 'survival')])))
        except ValueError:
            st.caption('Enter whole numbers, e.g. 3 for B and 2,3 for S.')
        st.radio('Boundary', ca.BOUNDARIES, key=_wkey(CA_M, 'boundary'), horizontal=True,
                 format_func={'bounded': 'Bounded (dead exterior)', 'toroidal': 'Toroidal (wrap-around)'}.get)
        with st.expander('Advanced: other automata and initial conditions'):
            st.caption('Changing these defines another automaton; only Moore radius 1, B3/S23 and synchronous '
                       'updates is canonical Game of Life.')
            g1, g2 = st.columns(2)
            g1.number_input('Grid height (rows)', 1, ca.MAX_SIDE, key=_wkey(CA_M, 'height'))
            g2.number_input('Grid width (columns)', 1, ca.MAX_SIDE, key=_wkey(CA_M, 'width'))
            st.selectbox('Neighbourhood', ca.NEIGHBOURHOODS, format_func=ca.NEIGHBOURHOOD_LABELS.get,
                         key=_wkey(CA_M, 'neighbourhood'))
            st.selectbox('Extended Moore radius', [2, 3], key=_wkey(CA_M, 'radius'),
                         help='Used only by the extended Moore neighbourhood')
            st.selectbox('Update sequence', ca.UPDATES, format_func=ca.UPDATE_LABELS.get, key=_wkey(CA_M, 'update'))
            st.caption('Random sequential: every cell is visited once per sweep, in a fresh seeded permutation, and '
                       'each update is applied immediately. Sequential modes count sweeps, not generations.')
            st.slider('Initial live-cell probability (random preset)', 0.0, 1.0, step=0.05, key=_wkey(CA_M, 'density'))
            st.number_input('Seed', 0, ca.MAX_SEED, key=_wkey(CA_M, 'seed'))
    cfg_pending, errors = _ca_pending()
    _remember(CA_M, cfg_pending)
    with right:
        run = _playback(CA_M, state, cfg_pending, errors, lambda c: ca.CARun(c), 'step')
        if state['run'] is None and not errors:
            state['run'] = ca.CARun(cfg_pending)
            run = state['run']
        _live(CA_M, state, _ca_draw)
    if run is not None and not state['playing']:
        _ca_small_tables(run)
        _ca_edit(state, run)
        _ca_compare(run)
        _ca_downloads(run)
    _settings_box(CA_M, cfg_pending)
    _explain('Cells on fixed square locations, each dead or alive. Cells do not move; only states change.',
             'A finite rectangle of cells. Bounded: cells beyond the edge count as permanently dead (the course\'s '
             'finite rectangle; the edge convention is an implementation choice). Toroidal: edges wrap around.',
             'Every cell applies the same local rule to its own neighbourhood (locality, homogeneity) and, in the '
             'canonical mode, all cells update at once from the same previous snapshot (parallelism).',
             'Stable blocks, oscillators (the blinker has period 2), gliders whose pattern is translated one cell '
             'diagonally every four generations, and glider guns that keep emitting gliders. A glider is a moving '
             'pattern; no individual cell travels.',
             'Binary states, square cells, two dimensions. The wider taxonomy also includes other dimensions, '
             'hexagonal or triangular cells and multi-state systems (forest fires, cyclic competition, Langton\'s '
             'loops); these are not implemented here. The Game of Life (Conway, 1970) made CA widely known; CA had '
             'been studied before. A glider gun is a supplied starting arrangement; random initial states rarely '
             'produce one.')
    with st.expander('The six CA components in this tool'):
        st.markdown(CA_COMPONENTS)


CA_COMPONENTS = """
| Component | Controls |
|---|---|
| Framework | Grid height and width, bounded or toroidal boundary |
| Initial conditions | Presets, random density and seed, click-to-toggle editing |
| Update sequence | Synchronous (canonical), row-major sequential, seeded random sequential |
| Cells | Fixed square locations with binary states (dead / alive) |
| Neighbourhood | Moore r = 1, von Neumann r = 1, extended Moore r = 2 or 3 (centre always excluded) |
| Rules | Birth and survival counts (B3/S23 baseline), validated against the neighbourhood size |
"""


def _ca_draw(run, live):
    cfg = run.cfg
    m = run.metrics[-1]
    canonical = (cfg.neighbourhood == 'moore' and cfg.birth == (3,) and cfg.survival == (2, 3) and cfg.update == 'synchronous')
    st.markdown(f"**{ca.PRESETS[cfg.preset]['label']}**" + (' (edited)' if run.edited else '') +
                f" · **{run.unit.capitalize()} {run.generation}** · rule **{ca.rule_text(cfg.birth, cfg.survival)}** · "
                f"{ca.NEIGHBOURHOOD_LABELS[cfg.neighbourhood].split(',')[0]}"
                f"{' r = ' + str(cfg.radius) if cfg.neighbourhood == 'moore_ext' else ''} · {cfg.boundary} boundary · "
                f"{ca.UPDATE_LABELS[cfg.update].lower()}" + (f" · seed {cfg.seed}" if cfg.preset == 'random' or cfg.update == 'random_sequential' else '')
                + ('' if canonical else ' · *experimental automaton*'))
    fig = ca_grid_figure(run.grid)
    nonce = st.session_state.setdefault('mdl_ca_edit_nonce', 0)
    if live or run.grid.size > 80 * 80:
        st.plotly_chart(fig, use_container_width=True, key=None if live else 'ca_grid_static')
    else:
        ev = st.plotly_chart(fig, use_container_width=True, on_select='rerun', selection_mode='points',
                             key=f'ca_grid_{nonce}')
        pts = (ev or {}).get('selection', {}).get('points', []) if isinstance(ev, dict) else getattr(getattr(ev, 'selection', None), 'points', [])
        if pts:
            r, c = int(round(pts[0]['y'])), int(round(pts[0]['x']))
            _ca_toggle(r, c)
            st.session_state.mdl_ca_edit_nonce = nonce + 1
            st.rerun()
        st.caption('Dark square = alive, light square = dead. Click a cell (while paused) to toggle it.')
    cols = st.columns(5)
    for col, (label, key) in zip(cols, [('Population', 'population'), ('Density', 'density'), ('Births', 'births'),
                                        ('Deaths', 'deaths'), ('Cells changed', 'cells_changed')]):
        col.metric(label, f"{m[key]:.3f}" if key == 'density' else m[key])
    if run.recurrence and not live:
        a, b = run.recurrence
        st.caption(f'Exact state recurrence: the state of {run.unit} {b} equals that of {run.unit} {a} '
                   f'(period {b - a}). A translated pattern such as a glider is not an exact recurrence.')
    if run.at_limit:
        st.warning(f'Limit of {ca.MAX_GENERATIONS_PER_RUN} updates reached; results so far are kept.')


def _ca_toggle(r, c):
    state = _state(CA_M)
    run = state['run']
    if run is None or not (0 <= r < run.grid.shape[0] and 0 <= c < run.grid.shape[1]):
        return
    g = run.grid.copy()
    g[r, c] ^= 1
    state['run'] = ca.CARun(run.cfg, initial=g, edited=True)        # the edited state is a new initial state
    state['playing'] = False


def _ca_edit(state, run):
    with st.expander('Cell editor and inspector'):
        h, w = run.grid.shape
        e1, e2, e3 = st.columns(3)
        r = e1.number_input('Row', 0, h - 1, 0, key='mdl_ca_edit_r')
        c = e2.number_input('Column', 0, w - 1, 0, key='mdl_ca_edit_c')
        if e3.button('Toggle cell', key='btn_ca_toggle'):
            _ca_toggle(int(r), int(c))
            st.rerun()
        counts = ca.neighbour_counts(run.grid, run.cfg.neighbourhood, run.cfg.radius, run.cfg.boundary)
        alive = int(run.grid[r, c])
        n = int(counts[r, c])
        nxt = ca.next_state_of(alive, n, set(run.cfg.birth), set(run.cfg.survival)) if run.cfg.update == 'synchronous' else None
        st.markdown(f"Cell (row {r}, column {c}): **{'alive' if alive else 'dead'}**, {n} live neighbours, rule "
                    f"applied: **{ca.rule_applied(alive, n, set(run.cfg.birth), set(run.cfg.survival))}**"
                    + (f", next state **{'alive' if nxt else 'dead'}**." if nxt is not None else
                       ' (in sequential modes the count may change during the sweep).'))
        st.caption('Editing starts a new run from the edited state at step 0 (an edited initial state). '
                   'It is recorded in the metadata export.')


def _ca_small_tables(run):
    h, w = run.grid.shape
    if h * w > 15 * 15:
        return
    counts = ca.neighbour_counts(run.grid, run.cfg.neighbourhood, run.cfg.radius, run.cfg.boundary)
    nxt = ca.step(run.grid, ca.CAConfig(**{**run.cfg.to_dict(), 'update': 'synchronous',
                                          'birth': run.cfg.birth, 'survival': run.cfg.survival}))
    idx = pd.Index(range(h), name='row')
    cols = [f'col {c}' for c in range(w)]
    t1, t2 = st.columns(2)
    t1.markdown('**Live-neighbour counts**')
    t1.dataframe(pd.DataFrame(counts, index=idx, columns=cols), use_container_width=True)
    t2.markdown('**Predicted next state (synchronous)**')
    labels = np.vectorize(lambda a, b: ('alive' if b else 'dead') + (' (born)' if b and not a else ' (dies)' if a and not b else ''))
    t2.dataframe(pd.DataFrame(labels(run.grid, nxt), index=idx, columns=cols), use_container_width=True)
    st.caption(ca.rule_explanation(run.cfg.birth, run.cfg.survival))


def _ca_compare(run):
    with st.expander('Compare two settings from the same initial state'):
        setting = st.selectbox('Setting to change', ['update', 'neighbourhood', 'boundary'], key='mdl_ca_cmp_setting')
        options = {'update': ca.UPDATES, 'neighbourhood': ca.NEIGHBOURHOODS, 'boundary': ca.BOUNDARIES}[setting]
        alt = st.selectbox('Alternative value', [o for o in options if o != getattr(run.cfg, setting)], key='mdl_ca_cmp_value')
        n = st.number_input('Updates for both runs', 1, 500, 10, key='mdl_ca_cmp_n')
        if st.button('Run comparison', key='btn_ca_cmp'):
            alt_cfg = ca.CAConfig.from_dict({**run.cfg.to_dict(), setting: alt})
            errs = ca.validate(alt_cfg)
            if errs:
                st.error('\n'.join(errs))
            else:
                a, b = ca.CARun(run.cfg, initial=run.initial, edited=True), ca.CARun(alt_cfg, initial=run.initial, edited=True)
                a.advance(n)
                b.advance(n)
                st.session_state.mdl_ca_cmp = {'sig': _run_signature(run), 'data': (a, b, setting)}
        res = _current_result('mdl_ca_cmp', run)
        if res:
            a, b, setting = res
            c1, c2 = st.columns(2)
            for col, r_ in ((c1, a), (c2, b)):
                col.markdown(f"**{setting}: {getattr(r_.cfg, setting)}** — {r_.unit} {r_.generation}, "
                             f"population {r_.metrics[-1]['population']}")
                col.plotly_chart(ca_grid_figure(r_.grid, 340), use_container_width=True, key=f'ca_cmp_{id(r_)}')
            if 'update' == setting:
                st.caption('Different semantics: a synchronous generation computes every cell from the same old '
                           'snapshot; a sequential sweep lets later cells see updates already made earlier in the sweep.')
            dfm = pd.DataFrame({'step': [m['generation'] for m in a.metrics],
                                'run A': [m['population'] for m in a.metrics], 'run B': [m['population'] for m in b.metrics]})
            st.plotly_chart(_line(dfm, 'step', ['run A', 'run B'], 'Live cells per update', 'live cells', [ALIVE, ORANGE]),
                            use_container_width=True, key='ca_cmp_line')


def _ca_downloads(run):
    with st.expander('Download this run'):
        meta = mio.metadata(CA_M, run.cfg, run)
        d1, d2, d3 = st.columns(3)
        d1.download_button('Grid states (CSV)', mio.ca_states_csv(run), 'ca_states.csv', 'text/csv', key='dl_ca_states')
        d2.download_button('Metrics (CSV)', mio.metrics_csv(run.metrics), 'ca_metrics.csv', 'text/csv', key='dl_ca_metrics')
        d3.download_button('Metadata (JSON)', json.dumps(meta, indent=2), 'ca_metadata.json', 'application/json', key='dl_ca_meta')
        st.caption(f'Grid states list the live cells (generation,row,col) of every stored state; stored every '
                   f'{run.state_every} update(s). Live cells are not persistent moving objects, so CA output is not '
                   'offered as trajectories; tracking gliders would need a separate pattern-tracking method.')
        dfm = pd.DataFrame(run.metrics)
        st.plotly_chart(_line(dfm, 'generation', ['population', 'births', 'deaths'], 'Population, births and deaths',
                              'cells', [ALIVE, BLUE, RED]), use_container_width=True, key='ca_metrics_line')


# ======================================================================================== agent models, shared
def _pending(model, cls):
    s = st.session_state
    d = {}
    for name, value in cls().to_dict().items():
        v = s[_wkey(model, name)]
        d[name] = type(value)(v)
    cfg = cls.from_dict(d)
    return cfg


def _export_and_handoff(model, state, run, use_for_analysis, label, filter_support=False):
    with st.expander('Export and use for analysis', expanded=False):
        meta = mio.metadata(model, run.cfg, run)
        traj = run.trajectories()
        csv = mio.trajectory_csv(traj)
        d1, d2, d3 = st.columns(3)
        d1.download_button('Download trajectories (CSV)', csv, f'{model}_trajectories.csv', 'text/csv', key=f'dl_tr_{model}')
        d2.download_button('Metrics per tick (CSV)', mio.metrics_csv(run.metrics, run.config_id), f'{model}_metrics.csv',
                           'text/csv', key=f'dl_me_{model}')
        d3.download_button('Settings and metadata (JSON)', json.dumps(meta, indent=2), f'{model}_metadata.json',
                           'application/json', key=f'dl_md_{model}')
        st.caption(f'Columns config,tst,obj,x,y: config = run, tst = tick, obj = agent ID, x/y = cell centres in cell '
                   f'units ({mio.COORDINATES}). Sampled every {run.cfg.sample_every} tick(s); {len(traj):,} rows. '
                   'Simulated data: no metres or seconds.')
        st.button('Use this run for analysis', key=f'btn_use_{model}', type='primary',
                  on_click=use_for_analysis, args=(csv, f'Simulated: {label}, seed {run.cfg.seed}, {run.tick} ticks', meta))
        st.divider()
        st.markdown('**Replicate batch** (for comparisons across configurations, e.g. clustering or forward PDP)')
        b1, b2, b3 = st.columns(3)
        n_rep = b1.number_input('Replicates', 2, mio.MAX_REPLICATES, 4, key=f'mdl_nrep_{model}')
        ticks = b2.number_input('Ticks per replicate', 10, 1000, 200, key=f'mdl_reptick_{model}')
        paired = b3.checkbox('Same initial population', value=True, key=f'mdl_paired_{model}',
                             help='Every replicate starts from the initial state of the base seed; only the seed '
                                  'of the dynamics differs (seed + replicate number). Needed for paired comparisons '
                                  'of the same agent IDs, e.g. forward PDP.')
        est = mio.batch_row_estimate(model, run.cfg, int(ticks), int(n_rep))
        too_large = est > mio.MAX_TRAJECTORY_ROWS
        st.caption(f'Estimated rows: at most about {est:,} (limit {mio.MAX_TRAJECTORY_ROWS:,}).')
        if too_large:
            st.warning('This batch would exceed the row limit. Use fewer replicates or ticks, or a larger '
                       'sampling interval.')
        if st.button('Run replicate batch', key=f'btn_rep_{model}', disabled=too_large) and not too_large:
            frames, manifest, metrics = [], [], []
            for k in range(int(n_rep)):
                cfg_k = type(run.cfg).from_dict({**run.cfg.to_dict(), 'seed': run.cfg.seed + k})
                if model == ped.MODEL_ID:
                    r_ = ped.PedRun(cfg_k, config_id=k + 1, init_seed=run.cfg.seed if paired else None)
                else:
                    r_ = ants.AntRun(cfg_k, config_id=k + 1)
                    if paired:
                        r_ = _ant_paired(cfg_k, run.cfg.seed, k + 1)
                r_.advance(int(ticks))
                frames.append(r_.trajectories())
                metrics.append(pd.DataFrame(r_.metrics).assign(config=k + 1))
                manifest.append({'config': k + 1, 'dynamics_seed': cfg_k.seed,
                                 'initial_state_seed': run.cfg.seed if paired else cfg_k.seed, 'ticks': int(ticks)})
            df = pd.concat(frames, ignore_index=True)
            if filter_support and st.session_state.get(f'mdl_support_{model}', True):
                df = mio.complete_support(df, 0, int(ticks))
            state['batch'] = {'df': df, 'manifest': manifest, 'metrics': pd.concat(metrics, ignore_index=True),
                              'settings': run.cfg.to_dict(), 'paired': paired, 'ticks': int(ticks)}
        if filter_support:
            st.checkbox('Keep only agents present at every sampled tick of the batch (complete support)', value=True,
                        key=f'mdl_support_{model}',
                        help='Pedestrians who enter late or exit early have shorter records. They are removed rather '
                             'than padded with invented positions. Applied when the batch is run.')
        batch = state.get('batch')
        if batch and batch['settings'] != run.cfg.to_dict():
            state.pop('batch', None)          # produced by other settings: never shown as current
            batch = None
        if batch:
            df = batch['df']
            st.success(f"Batch: {len(batch['manifest'])} replicates, {df.obj.nunique() if len(df) else 0} agent IDs, "
                       f"{len(df):,} rows.")
            man = {'simulated_data': True, 'model': model, 'schema_version': mio.SCHEMA_VERSION,
                   'settings': batch['settings'], 'paired_initial_state': batch['paired'],
                   'replicates': batch['manifest'], 'coordinates': mio.COORDINATES,
                   'complete_support_filter': bool(filter_support and st.session_state.get(f'mdl_support_{model}', True))}
            bcsv = mio.trajectory_csv(df)
            c1, c2, c3 = st.columns(3)
            c1.download_button('Batch trajectories (CSV)', bcsv, f'{model}_batch.csv', 'text/csv', key=f'dl_btr_{model}')
            c2.download_button('Batch metrics (CSV)', batch['metrics'].to_csv(index=False), f'{model}_batch_metrics.csv',
                               'text/csv', key=f'dl_bme_{model}')
            c3.download_button('Run manifest (JSON)', json.dumps(man, indent=2), f'{model}_manifest.json',
                               'application/json', key=f'dl_bman_{model}')
            st.button('Use replicate batch for analysis', key=f'btn_usebatch_{model}', disabled=len(df) == 0,
                      on_click=use_for_analysis, args=(bcsv, f"Simulated: {label}, {len(batch['manifest'])} replicates", man))
        st.caption('Forward PDP compares configurations; it needs the same agent IDs over the same ticks in every '
                   'configuration. Use a paired batch (same initial population). New arrivals in one run are never '
                   'matched with unrelated agents of another run.')


def _ant_paired(cfg, init_seed, config_id):
    """Ant run whose initial positions/headings come from ``init_seed`` and dynamics from ``cfg.seed``."""
    base = ants.AntRun(ants.AntConfig.from_dict({**cfg.to_dict(), 'seed': init_seed}), config_id=config_id)
    r_ = ants.AntRun(cfg, config_id=config_id)
    r_.row, r_.col, r_.heading = base.row.copy(), base.col.copy(), base.heading.copy()
    r_.traj = [r_._traj_rows()]
    r_.initial_seed = init_seed
    return r_


# ======================================================================================== ants
ANT_M = ants.MODEL_ID


def _load_ant_demo():
    cfg = ants.AntConfig()            # tested defaults: two sources, 50 ants, seed 1, pheromone following
    _load_demo(ANT_M, cfg, ants.AntRun(cfg))
    st.session_state[f'mdl_interval_{ANT_M}'] = 0.3
    st.session_state[f'mdl_perframe_{ANT_M}'] = 2


def render_ants(use_for_analysis):
    state = _state(ANT_M)
    _set_default(ANT_M, ants.AntConfig())
    st.subheader('Agent-based modelling: ant foraging')
    left, right = st.columns([1, 2.6])
    k = lambda f: _wkey(ANT_M, f)
    with left:
        st.button('Load demonstration', key='btn_demo_ants', on_click=_load_ant_demo, use_container_width=True,
                  help='Tested default layout (two food sources), 50 ants, seed 1, pheromone following on; '
                       'paused at tick 0')
        st.divider()
        st.selectbox('Layout', list(ants.LAYOUTS), format_func=ants.LAYOUTS.get, key=k('layout'))
        st.number_input('Ants', 1, ants.MAX_ANTS, key=k('n_ants'))
        st.number_input('Seed', 0, ants.MAX_SEED, key=k('seed'))
        st.checkbox('Searching ants follow pheromone', key=k('follow_pheromone'))
        st.slider('Exploration probability', 0.0, 1.0, step=0.05, key=k('exploration'),
                  help='Chance per tick that a searching ant ignores pheromone and picks a random cell ahead')
        st.slider('Evaporation per tick', 0.0, 1.0, step=0.01, key=k('evaporation'))
        with st.expander('Advanced (demonstration settings)'):
            st.slider('Pheromone sensitivity', 0.0, ants.MAX_SENSITIVITY, step=1.0, key=k('sensitivity'))
            st.slider('Deposit per tick (returning ant)', 0.0, ants.MAX_DEPOSIT, step=0.1, key=k('deposit'))
            st.slider('Diffusion fraction', 0.0, 1.0, step=0.05, key=k('diffusion'))
            st.number_input('Food per source', 1, 1000, key=k('food_per_source'))
            st.number_input('Near source: columns from nest', 6, ants.MAX_SIDE, key=k('near_distance'))
            st.number_input('Far source: columns from nest', 7, ants.MAX_SIDE, key=k('far_distance'))
            g1, g2 = st.columns(2)
            g1.number_input('Width', 30, ants.MAX_SIDE, key=k('width'))
            g2.number_input('Height', 20, ants.MAX_SIDE, key=k('height'))
            st.number_input('Trajectory sampling (every n ticks)', 1, 50, key=k('sample_every'))
    cfg_pending = _pending(ANT_M, ants.AntConfig)
    _remember(ANT_M, cfg_pending)
    errors = ants.validate(cfg_pending)
    with right:
        run = _playback(ANT_M, state, cfg_pending, errors, lambda c: ants.AntRun(c), 'tick')
        _live(ANT_M, state, _ant_draw)
    if run is not None and not state['playing']:
        _ant_inspect(run)
        _ant_charts(run)
        _ant_compare(run)
        _export_and_handoff(ANT_M, state, run, use_for_analysis, 'ant foraging')
    _settings_box(ANT_M, cfg_pending)
    _explain('Ants with a stable ID, position, heading and state (searching or returning with one unit of food).',
             'A grid with a nest, finite food sources, optional obstacles, a pheromone field and a static nest beacon. '
             'Under the course convention the environment is static unless something external changes it; changes '
             'made by the ants (deposits, food taken) do not make it dynamic. Independently of that convention, the '
             'pheromone field also evaporates and diffuses autonomously every tick.',
             'Searching: random exploration mixed with following pheromone in the three cells ahead. Food: take one '
             'unit and turn back. Returning: step to the neighbouring cell nearest the nest along accessible cells '
             '(nest beacon) and deposit pheromone. Nest: deliver and resume searching. Then the pheromone field '
             'diffuses and evaporates. Deposits are sensed from the next tick.',
             'Trails between nest and food, built and reinforced by many ants without any ant knowing a route: '
             'indirect interaction through traces in the environment (stigmergy).',
             'Fixed behavioural rules (no learning). Ants may share cells (foraging, not crowding). The nest beacon is '
             'a simplified homing assumption, not a complete model of navigation. Settings are demonstration values, '
             'not measured ant parameters. Trails are not guaranteed to be shortest paths.')
    with st.expander('Model details (for teachers)'):
        st.markdown(ants.__doc__)


def _ant_figure(run, height=470, selected=None):
    h, w = run.open.shape
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=np.sqrt(run.pheromone), x=np.arange(w) + 0.5, y=np.arange(h) + 0.5,
                             colorscale='Greens', showscale=True, colorbar=dict(title='√ pheromone', len=0.6),
                             hovertemplate='x %{x}, y %{y}<extra>pheromone</extra>', zmin=0))
    obst = np.argwhere(~run.open)
    if len(obst):
        fig.add_trace(go.Scatter(x=obst[:, 1] + 0.5, y=obst[:, 0] + 0.5, mode='markers', name='obstacle',
                                 marker=dict(symbol='square', size=8, color=GREY)))
    nest = np.argwhere(run.nest)
    fig.add_trace(go.Scatter(x=nest[:, 1] + 0.5, y=nest[:, 0] + 0.5, mode='markers', name='nest',
                             marker=dict(symbol='square-open', size=10, color='#7c3aed', line=dict(width=2))))
    for src, name in zip(run.sources, ('near food', 'far food')):
        r, c = src['row'], src['col']
        left = int(run.food[r - 1:r + 2, c - 1:c + 2].sum())
        fig.add_trace(go.Scatter(x=[c + 0.5], y=[r + 0.5], mode='markers+text', name=name, text=[f'{name}: {left}'],
                                 textposition='top center', marker=dict(symbol='diamond', size=16 if left else 9,
                                                                         color='#ca8a04' if left else 'white',
                                                                         line=dict(width=1.5, color='#854d0e'))))
    for mask, name, sym, colour in ((~run.returning, 'searching ant', 'circle', BLUE),
                                    (run.returning, 'returning ant (carrying food)', 'triangle-up', RED)):
        fig.add_trace(go.Scatter(x=run.col[mask] + 0.5, y=run.row[mask] + 0.5, mode='markers', name=name,
                                 text=[f'ant {i}' for i in run.ids[mask]], hovertemplate='%{text}<extra></extra>',
                                 marker=dict(symbol=sym, size=7, color=colour, line=dict(width=0.5, color='white'))))
    if selected:
        tr = run.trajectories()
        tr = tr[tr.obj == selected]
        fig.add_trace(go.Scatter(x=tr.x, y=tr.y, mode='lines', name=f'trail of ant {selected}',
                                 line=dict(color='black', width=1.5, dash='dot')))
    fig.update_xaxes(range=[0, w], title='x (cells)', showgrid=False)
    fig.update_yaxes(range=[0, h], title='y (cells)', scaleanchor='x', showgrid=False)
    fig.update_layout(height=height, margin=dict(l=40, r=10, t=10, b=30), legend=dict(orientation='h', y=-0.15),
                      plot_bgcolor='white')
    return fig


def _ant_draw(run, live):
    m = run.metrics[-1]
    st.markdown(f"**{ants.LAYOUTS[run.cfg.layout]}**, {run.cfg.n_ants} ants, pheromone following "
                f"{'on' if run.cfg.follow_pheromone else 'off'}  \n"
                f"**Tick {run.tick}** · seed {run.cfg.seed} · delivered **{m['delivered']}** · searching {m['searching']} "
                f"· returning {m['returning']} · food remaining {m['food_remaining']} of {run.initial_food}")
    sel = st.session_state.get('mdl_ant_selected') if not live else None
    st.plotly_chart(_ant_figure(run, selected=sel), use_container_width=True, key=None if live else 'ant_fig')
    if run.at_limit:
        st.warning(f'Limit of {ants.MAX_TICKS} ticks reached; results so far are kept.')


def _ant_inspect(run):
    with st.expander('Inspect one ant'):
        i = st.number_input('Ant ID (shows its trail on the map)', 0, len(run.ids), 0, key='mdl_ant_selected',
                            help='0 = none')
        if i:
            j = i - 1
            st.markdown(f"Ant {i}: cell (x {run.col[j] + 0.5}, y {run.row[j] + 0.5}), heading {45 * int(run.heading[j])}° "
                        f"(0° = +x, anticlockwise), **{'returning with food' if run.returning[j] else 'searching'}**.")
            inp = run.last_inputs.get(int(i))
            if inp:
                st.markdown('Decision inputs at the last tick:')
                st.json(inp)


def _ant_charts(run):
    dfm = pd.DataFrame(run.metrics)
    c1, c2 = st.columns(2)
    c1.plotly_chart(_line(dfm, 'tick', ['delivered'], 'Food delivered to the nest', 'units', [RED]),
                    use_container_width=True, key='ant_deliv')
    c2.plotly_chart(_line(dfm, 'tick', ['searching', 'returning'], 'Searching and returning ants', 'ants', [BLUE, RED]),
                    use_container_width=True, key='ant_counts')


def _ant_compare(run):
    with st.expander('Compare: pheromone following, no following, stronger evaporation'):
        ticks = st.number_input('Ticks', 50, 1500, 400, key='mdl_ant_cmp_ticks')
        evap = st.slider('Stronger evaporation', 0.0, 1.0, 0.2, 0.01, key='mdl_ant_cmp_evap')
        if st.button('Run comparison', key='btn_ant_cmp'):
            base = run.cfg.to_dict()
            variants = {'pheromone following': {**base, 'follow_pheromone': True},
                        'no pheromone following': {**base, 'follow_pheromone': False},
                        f'evaporation {evap:g}': {**base, 'follow_pheromone': True, 'evaporation': evap}}
            out = {}
            for name, d in variants.items():
                r_ = ants.AntRun(ants.AntConfig.from_dict(d))
                r_.advance(int(ticks))
                out[name] = [m['delivered'] for m in r_.metrics]
            st.session_state.mdl_ant_cmp = {'sig': _run_signature(run), 'data': (out, run.cfg.seed, int(ticks))}
        res = _current_result('mdl_ant_cmp', run)
        if res:
            out, seed, ticks = res
            df = pd.DataFrame(out)
            df['tick'] = range(len(df))
            st.plotly_chart(_line(df, 'tick', list(out), f'Delivered food, same layout, population and seed {seed}',
                                  'units', [RED, GREY, BLUE], 300), use_container_width=True, key='ant_cmp_line')
            st.caption('One seed only. Repeat with other seeds before drawing conclusions: no setting is guaranteed to '
                       'win on every seed, and trails need not be the shortest paths.')


# ======================================================================================== pedestrians
PED_M = ped.MODEL_ID


def _ped_preset_changed():
    p = ped.PRESETS[st.session_state[_wkey(PED_M, 'preset')]]
    for f in ('length', 'width', 'n_agents', 'obstacle'):
        st.session_state[_wkey(PED_M, f)] = p[f]


def _load_ped_demo():
    cfg = ped.PedConfig()             # tested 'mixed' preset defaults, seed 1
    _load_demo(PED_M, cfg, ped.PedRun(cfg))
    st.session_state[f'mdl_interval_{PED_M}'] = 0.3
    st.session_state[f'mdl_perframe_{PED_M}'] = 1


def render_pedestrians(use_for_analysis):
    state = _state(PED_M)
    _set_default(PED_M, ped.PedConfig())
    st.subheader('Agent-based modelling: pedestrians in a corridor')
    left, right = st.columns([1, 2.6])
    k = lambda f: _wkey(PED_M, f)
    with left:
        st.button('Load demonstration', key='btn_demo_ped', on_click=_load_ped_demo, use_container_width=True,
                  help='Tested mixed-counterflow preset: 60 × 12 cells, 80 initial pedestrians, ongoing arrivals, '
                       'seed 1; paused at tick 0')
        st.divider()
        st.selectbox('Preset', list(ped.PRESETS), format_func=lambda p: ped.PRESETS[p]['label'], key=k('preset'),
                     on_change=_ped_preset_changed)
        st.number_input('Initial pedestrians', 0, ped.MAX_AGENTS, key=k('n_agents'))
        st.slider('Arrival attempts per tick', 0.0, 1.0, step=0.05, key=k('arrival_rate'))
        st.slider('Fraction walking to the right', 0.0, 1.0, step=0.05, key=k('balance'))
        st.number_input('Seed', 0, ped.MAX_SEED, key=k('seed'))
        st.slider('Passing-side preference (own right)', 0.0, 5.0, step=0.1, key=k('passing'))
        st.slider('Look-ahead (cells)', 0, 10, key=k('look_ahead'))
        with st.expander('Advanced (demonstration settings)'):
            st.slider('Movement probability', 0.1, 1.0, step=0.05, key=k('p_move'),
                      help='Chance per tick of attempting a move (a speed class); never more than one cell per tick')
            st.slider('Avoidance of opposing pedestrians', 0.0, 5.0, step=0.1, key=k('avoidance'))
            st.slider('Alignment with same-direction pedestrians', 0.0, 5.0, step=0.1, key=k('alignment'))
            st.slider('Movement noise', 0.0, 5.0, step=0.05, key=k('noise'))
            g1, g2 = st.columns(2)
            g1.number_input('Length (cells)', 20, ped.MAX_LENGTH, key=k('length'))
            g2.number_input('Width (cells)', 3, ped.MAX_WIDTH, key=k('width'))
            st.selectbox('Obstacle', ['none', 'bottleneck'], key=k('obstacle'))
            st.number_input('Trajectory sampling (every n ticks)', 1, 50, key=k('sample_every'))
    cfg_pending = _pending(PED_M, ped.PedConfig)
    _remember(PED_M, cfg_pending)
    errors = ped.validate(cfg_pending)
    with right:
        run = _playback(PED_M, state, cfg_pending, errors, lambda c: ped.PedRun(c), 'tick')
        _live(PED_M, state, _ped_draw)
    if run is not None and not state['playing']:
        _ped_views(run)
        _ped_compare(run)
        _export_and_handoff(PED_M, state, run, use_for_analysis, 'pedestrian corridor', filter_support=True)
    _settings_box(PED_M, cfg_pending)
    _explain('Pedestrians with a stable ID, position, destination (left or right end), movement probability and a '
             'waiting counter.',
             'A rectangular corridor with impermeable side walls, open ends and an optional bottleneck. The '
             'environment does not change by itself (static under the course convention).',
             'Every tick each pedestrian scores a small set of actions (stay, forward, forward-diagonal, sideways) '
             'by progress, avoidance of opposing walkers ahead (look-ahead), alignment with same-direction walkers, '
             'a preference for passing on their own right and a little noise. All choose from the same snapshot; '
             'conflicts are resolved in a seeded random order (one person per cell, no swaps, no crossing diagonals).',
             'Partial directional streams that form, merge and break up, and congestion at the bottleneck. They are '
             'not permanent lanes. Lanes are not programmed: there '
             'are no lane centres, no lane assignment and no global controller; whether and how clearly they form '
             'depends on settings, density and seed.',
             'Discrete space, discrete time and a finite action set: a simplified teaching model, not the continuous '
             'social force model of Helbing and Molnár (1995). Passing on the right is a behavioural assumption. '
             'Units are cells and ticks, not metres and seconds.')
    with st.expander('Model details (for teachers)'):
        st.markdown(ped.__doc__)


def _ped_figure(run, height=330, selected=()):
    H, L = run.open.shape
    fig = go.Figure()
    for y0, y1 in ((-1, 0), (H, H + 1)):
        fig.add_shape(type='rect', x0=0, x1=L, y0=y0, y1=y1, fillcolor=GREY, line_width=0, layer='below')
    obst = np.argwhere(~run.open)
    if len(obst):
        fig.add_trace(go.Scatter(x=obst[:, 1] + 0.5, y=obst[:, 0] + 0.5, mode='markers', name='obstacle',
                                 marker=dict(symbol='square', size=11, color=GREY)))
    for d, name, sym, colour in ((1, 'walking right →', 'triangle-right', BLUE), (-1, '← walking left', 'triangle-left', ORANGE)):
        ag = [(i, a) for i, a in run.agents.items() if a['dir'] == d]
        fig.add_trace(go.Scatter(x=[a['col'] + 0.5 for _, a in ag], y=[a['row'] + 0.5 for _, a in ag], mode='markers',
                                 name=name, text=[f'person {i}, waited {a["wait"]}' for i, a in ag],
                                 hovertemplate='%{text}<extra></extra>', marker=dict(symbol=sym, size=10, color=colour)))
    if selected:
        tr = run.trajectories()
        for i in selected:
            t = tr[tr.obj == i]
            fig.add_trace(go.Scatter(x=t.x, y=t.y, mode='lines', name=f'trajectory {i}', line=dict(width=1.5, color='black')))
    fig.update_xaxes(range=[0, L], title='x (cells)', showgrid=False)
    fig.update_yaxes(range=[-1, H + 1], title='y (cells)', scaleanchor='x', showgrid=False)
    fig.update_layout(height=height, margin=dict(l=40, r=10, t=10, b=30), legend=dict(orientation='h', y=-0.35),
                      plot_bgcolor='white')
    return fig


def _ped_draw(run, live):
    m = run.metrics[-1]
    st.markdown(f"**{ped.PRESETS[run.cfg.preset]['label']}**, {run.cfg.length} × {run.cfg.width} cells  \n"
                f"**Tick {run.tick}** · seed {run.cfg.seed} · active {m['active']} (→ {m['active_right']}, "
                f"← {m['active_left']}) · exits {m['exits_total']} · failed arrivals {m['failed_arrivals']}")
    sel = tuple(st.session_state.get('mdl_ped_selected', ())) if not live else ()
    st.plotly_chart(_ped_figure(run, selected=sel), use_container_width=True, key=None if live else 'ped_fig')
    if run.at_limit:
        st.warning(f'Limit of {ped.MAX_TICKS} ticks reached; results so far are kept.')


def _ped_views(run):
    ids = sorted({int(r[1]) for block in run.traj for r in block})
    st.multiselect('Show trajectories of pedestrians', ids, key='mdl_ped_selected', max_selections=10)
    window = st.slider('Time window for density and mixing (sampled ticks)', 1, 200, 50, key='mdl_ped_window')
    grids = ped.dir_grids_from_traj(run, window)
    nr = sum((g == 1).astype(int) for g in grids)
    nl = sum((g == -1).astype(int) for g in grids)
    tot = nr + nl
    net = np.where(tot > 0, (nr - nl) / np.maximum(tot, 1), np.nan)
    H, L = run.open.shape
    fig = go.Figure(go.Heatmap(z=net, x=np.arange(L) + 0.5, y=np.arange(H) + 0.5, zmin=-1, zmax=1,
                               colorscale=[[0, ORANGE], [0.5, '#f5f5f5'], [1, BLUE]],
                               colorbar=dict(title='→ minus ←', tickvals=[-1, 0, 1], ticktext=['all ←', 'mixed', 'all →']),
                               hovertemplate='x %{x}, y %{y}: %{z:.2f}<extra></extra>'))
    fig.update_yaxes(scaleanchor='x', title='y (cells)')
    fig.update_xaxes(title='x (cells)')
    fig.update_layout(height=280, margin=dict(l=40, r=10, t=30, b=30),
                      title=f'Direction of occupancy over the last {len(grids)} sampled ticks')
    st.plotly_chart(fig, use_container_width=True, key='ped_density')
    S = ped.mixing_index(grids)
    st.metric('Directional segregation S (window)', 'n/a (no pedestrians)' if np.isnan(S) else f'{S:.2f}')
    st.caption('S = Σ_rows |n_right − n_left| / Σ_rows (n_right + n_left), summed over the window and the whole '
               'corridor length; one band = one row. 1 = every row used by one direction only, near 0 = evenly mixed '
               'rows. Small populations give values above 0 by chance. S depends on the binning, window and '
               'directional balance (a one-direction run scores 1 trivially) and does not count lanes or test their '
               'stability.')
    dfm = pd.DataFrame(run.metrics)
    c1, c2 = st.columns(2)
    c1.plotly_chart(_line(dfm, 'tick', ['exits_right', 'exits_left'], 'Cumulative exits', 'pedestrians', [BLUE, ORANGE]),
                    use_container_width=True, key='ped_exits')
    c2.plotly_chart(_line(dfm, 'tick', ['mean_forward_progress', 'fraction_waiting'], 'Flow per tick',
                          'cells per tick / fraction', [BLUE, RED]), use_container_width=True, key='ped_flow')
    st.caption('Mean forward progress = cells advanced towards the destination per pedestrian per tick (exits count '
               'as 1). Fraction waiting = pedestrians who attempted a move but stayed, divided by those present at '
               'the start of the tick (0 when nobody was present).')


def _ped_compare(run):
    with st.expander('Compare: baseline versus weaker local interaction'):
        ticks = st.number_input('Ticks', 50, 1000, 400, key='mdl_ped_cmp_ticks')
        window = st.number_input('Window for S (last ticks)', 10, 200, 100, key='mdl_ped_cmp_win')
        if st.button('Run comparison', key='btn_ped_cmp'):
            base = run.cfg.to_dict()
            variants = {'settings of this run': base, 'no passing preference': {**base, 'passing': 0.0},
                        'weak anticipation, no alignment or passing': {**base, 'avoidance': 0.2, 'alignment': 0.0, 'passing': 0.0}}
            rows = []
            for name, d in variants.items():
                r_ = ped.PedRun(ped.PedConfig.from_dict(d))
                r_.advance(int(ticks))
                rows.append({'variant': name, 'S (last window)': round(ped.mixing_index(ped.dir_grids_from_traj(r_, int(window))), 3),
                             'exits': r_.metrics[-1]['exits_total'],
                             'mean fraction waiting': round(float(np.mean([m['fraction_waiting'] for m in r_.metrics[1:]])), 3)})
            st.session_state.mdl_ped_cmp = {'sig': _run_signature(run), 'data': (pd.DataFrame(rows), run.cfg.seed, int(ticks))}
        res = _current_result('mdl_ped_cmp', run)
        if res:
            df, seed, ticks = res
            st.dataframe(df, hide_index=True, use_container_width=True)
            st.caption(f'Same corridor, initial population and seed {seed}, {ticks} ticks. Higher S means more '
                       'segregated directional streams. Expect partial streams that form, merge and break up, not '
                       'permanent lanes; results vary with seed and density, so check several seeds.')
