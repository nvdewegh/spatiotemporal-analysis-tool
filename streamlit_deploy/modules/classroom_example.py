"""
The verified classroom example: the saved two-object overtaking preset through every QTC/PDP inverse method,
with fixed seeds. classroom_fallback() rebuilds the precomputed fallback files
docs/examples/overtaking_fallback_<method>.csv (config,tst,obj,x,y; uploadable; a test checks that the saved
files still match).
"""
import numpy as np
import pandas as pd

from modules import pdp_hitandrun as hr
from modules import pdp_inverse as inv
from modules import qtc_inverse as qi

PDP_PRESET = 'overtaking_full'
BOUNDS = (-2.0, 14.0, -3.0, 4.0)
SEEDS = {'course_heuristic': 1, 'hit_and_run': 1, 'inverse_qtc': 1}
COURSE_RUN_N = 30
HR_SAMPLES = 10
QTC_OUTPUTS = 5


def course_run():
    t = inv.preset_target(PDP_PRESET)
    r = inv.InverseRun(t, inv.SearchSettings(seed=SEEDS['course_heuristic'], bounds=BOUNDS, step=1.5, budget=10,
                                             movable=(1, 2)))
    i = next(k for k, o in enumerate(t.observations) if o[:2] == (1, 2.0))
    manual = r.step(rows=[i], displacement=(1.5, 0.0))
    r.run(COURSE_RUN_N)
    return t, r, manual


def hit_and_run():
    t = inv.preset_target(PDP_PRESET)
    return t, hr.run(t, hr.HRSettings(seed=SEEDS['hit_and_run'], n_samples=HR_SAMPLES, bounds=BOUNDS))


def inverse_qtc():
    """Exactly the app's defaults after Freeze target (sigma 0.36 m, bounds about (-3.6, 15.6) x (-3.6, 4.6))."""
    t = qi.overtaking_target()
    r = qi.WalkRun(t, qi.default_settings(t, seed=SEEDS['inverse_qtc']))
    r.generate()
    return t, r


def classroom_fallback():
    """method,config,tst,obj,x,y with config 0 = the original observations of every method."""
    frames = []
    t, run, _ = course_run()
    for c, xy in enumerate(run.snapshots[:4]):
        frames.append(_rows('course_heuristic', c, t.observations, xy))
    t2, res = hit_and_run()
    for c, xy in enumerate([t2.original_xy] + res['samples'][:3]):
        frames.append(_rows('hit_and_run', c, t2.observations, xy))
    qt, qrun = inverse_qtc()
    df = qrun.trajectories()
    df = df[df['config'] <= 3].copy()
    df.insert(0, 'method', 'inverse_qtc')
    frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out['x'] = out['x'].round(9)
    out['y'] = out['y'].round(9)
    return out


def _rows(method, config, observations, xy):
    return pd.DataFrame([(method, config, t, o, float(x), float(y)) for (o, t, _, _), (x, y) in zip(observations, xy)],
                        columns=['method', 'config', 'tst', 'obj', 'x', 'y'])


FALLBACK_FILES = {m: f'overtaking_fallback_{m}.csv' for m in ('course_heuristic', 'hit_and_run', 'inverse_qtc')}


def fallback_files():
    """{file name: DataFrame config,tst,obj,x,y}: config 0 = original, 1-3 = generated."""
    df = classroom_fallback()
    return {FALLBACK_FILES[m]: g.drop(columns='method').reset_index(drop=True) for m, g in df.groupby('method')}
