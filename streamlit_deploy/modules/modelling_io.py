"""
Settings import/export, data exports and the hand-off of simulated trajectories to the analysis
loader (no Streamlit rendering).

Trajectory CSV: exactly ``config,tst,obj,x,y`` (config = run or replicate, tst = tick, obj = stable
agent ID, x/y = cell-centre coordinates in cell units, y upwards). The hand-off writes that CSV and
reads it back through ``utils.load_data`` so the analysis views receive the same internal columns
(config_source, rally_id, ...) as for an uploaded file.
"""
import dataclasses
import io
import json

import numpy as np
import pandas as pd

from modules import modelling_ca as ca, modelling_ants as ants, modelling_pedestrians as ped

SETTINGS_FORMAT = 'samtool-model-settings'
SCHEMA_VERSION = 1
MAX_TRAJECTORY_ROWS = 400_000
MAX_REPLICATES = 8
COORDINATES = ('x = column index + 0.5, y = row index + 0.5 (cell centres, cell units); '
               'row 0 is the bottom row, x to the right, y upwards')
ENGINES = {ca.MODEL_ID: (ca.CAConfig, ca.validate), ants.MODEL_ID: (ants.AntConfig, ants.validate),
           ped.MODEL_ID: (ped.PedConfig, ped.validate)}


def settings_json(model_id, cfg):
    return json.dumps({'format': SETTINGS_FORMAT, 'schema_version': SCHEMA_VERSION, 'model': model_id,
                       'settings': cfg.to_dict()}, indent=2)


def parse_settings(text, model_id):
    """(config, errors). Never raises; on any error the config is None."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError) as exc:
        return None, [f'Not valid JSON: {exc}']
    if not isinstance(data, dict) or data.get('format') != SETTINGS_FORMAT:
        return None, ['This is not a SAMTool model settings file.']
    if data.get('schema_version') != SCHEMA_VERSION:
        return None, [f"Unsupported schema version {data.get('schema_version')!r} (expected {SCHEMA_VERSION})."]
    if data.get('model') != model_id:
        return None, [f"These settings belong to model '{data.get('model')}', not '{model_id}'."]
    settings = data.get('settings')
    cls, validate = ENGINES[model_id]
    if not isinstance(settings, dict):
        return None, ['Missing settings.']
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(settings) - set(fields))
    if unknown:
        return None, [f'Unknown settings: {", ".join(unknown)}.']
    default = cls()
    clean = {}
    for name, value in settings.items():
        expected = type(getattr(default, name))
        if expected is bool:
            ok = isinstance(value, bool)
        elif expected is int:
            ok = isinstance(value, int) and not isinstance(value, bool)
        elif expected is float:
            ok = isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)
            value = float(value) if ok else value
        elif expected is tuple:
            ok = isinstance(value, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
        else:
            ok = isinstance(value, expected)
        if not ok:
            return None, [f"Setting '{name}' has the wrong type."]
        clean[name] = value
    cfg = cls.from_dict({**default.to_dict(), **clean})
    errors = validate(cfg)
    return (None, errors) if errors else (cfg, [])


def metadata(model_id, cfg, run, extra=None):
    meta = {'simulated_data': True, 'model': model_id, 'schema_version': SCHEMA_VERSION,
            'seed': cfg.seed, 'settings': cfg.to_dict(),
            'initial_state': 'reproduced exactly from the settings (model, preset/layout and seed)',
            'time_step': '1 tick (no physical duration)', 'space_unit': 'cell (no physical length)',
            'exported_at': pd.Timestamp.now().isoformat(timespec='seconds')}
    if model_id == ca.MODEL_ID:
        meta.update(update_semantics=ca.UPDATE_LABELS[cfg.update],
                    counter=run.unit, generations_run=run.generation,
                    rule=ca.rule_text(cfg.birth, cfg.survival), boundary=cfg.boundary,
                    neighbourhood=ca.NEIGHBOURHOOD_LABELS[cfg.neighbourhood],
                    coordinates='grid[row, column]; row 0 is the top row', edited_initial_state=run.edited,
                    initial_live_cells=ca.live_cells(run.initial) if run.edited or cfg.preset == 'random' else None,
                    stored_state_interval=run.state_every)
    else:
        meta.update(coordinates=COORDINATES, ticks_run=run.tick, sampling_interval_ticks=cfg.sample_every,
                    config_id=run.config_id,
                    update_semantics=('all agents decide from the state at the start of the tick; see the '
                                      'model documentation for the order of sub-steps'))
        if model_id == ped.MODEL_ID:
            meta['initial_population_seed'] = run.init_seed
    meta.update(extra or {})
    return meta


def trajectory_csv(df):
    return df[['config', 'tst', 'obj', 'x', 'y']].to_csv(index=False)


def metrics_csv(metrics, config_id=None):
    df = pd.DataFrame(metrics)
    if config_id is not None:
        df.insert(0, 'config', config_id)
    return df.to_csv(index=False)


def ca_states_csv(run):
    """Live cells of each stored state: generation,row,col (thinning interval in the metadata)."""
    rows = [(g, r, c) for g, s in sorted(run.states.items()) for r, c in ca.live_cells(s)]
    return pd.DataFrame(rows, columns=['generation', 'row', 'col']).to_csv(index=False)


def load_through_app_loader(csv_text):
    """Read a trajectory CSV with the application's own loader (same internal contract as an upload)."""
    from modules import utils
    buf = io.BytesIO(csv_text.encode('utf-8'))
    buf.name = 'simulated.csv'
    return utils.load_data(buf, update_state=False, show_success=False)


def complete_support(df, start, end):
    """Keep only agents present at every sampled tick of [start, end] in their own run (no padding)."""
    w = df[(df.tst >= start) & (df.tst <= end)]
    ticks = w.groupby('config').tst.nunique()
    n = w.groupby(['config', 'obj']).tst.nunique()
    keep = [(c, o) for (c, o), k in n.items() if k == ticks[c]]
    idx = pd.MultiIndex.from_frame(w[['config', 'obj']])
    return w[idx.isin(keep)].reset_index(drop=True)


def estimate_rows(n_agents, ticks, sample_every, replicates=1):
    return int(n_agents * (ticks // sample_every + 1) * replicates)


def batch_row_estimate(model_id, cfg, ticks, replicates):
    """
    Upper estimate of trajectory rows for a replicate batch. Ants: constant population (n_ants).
    Pedestrians: the initial population, or with arrivals the most that can be present at once
    (accessible cells, capped by the agent limit).
    """
    if model_id == ants.MODEL_ID:
        n = cfg.n_ants
    elif model_id == ped.MODEL_ID:
        n = cfg.n_agents
        if cfg.arrival_rate > 0:
            n = max(n, min(ped.MAX_AGENTS, int(ped.build_open(cfg).sum())))
    else:
        raise ValueError(f'No trajectories for model {model_id!r}')
    return estimate_rows(n, ticks, cfg.sample_every, replicates)
