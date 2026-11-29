"""
Pedestrian counterflow in a corridor: a simplified grid-based teaching ABM (no Streamlit).
It is NOT an implementation of the (continuous, force-based) social force model.

Space: corridor of ``length`` columns (x, longitudinal) by ``width`` rows (y, lateral) of square cells;
rows outside 0..width-1 are impermeable walls; obstacle cells are impermeable too. Row 0 is the BOTTOM
row. Exported positions are cell centres x = col + 0.5, y = row + 0.5 (cell units). Time: discrete
ticks. Actions (finite set): stay, forward, forward-diagonal (left / right), lateral step (left /
right). Every move covers one cell in Chebyshev distance per tick, so a diagonal step has the same
longitudinal progress as a forward step (its Euclidean length sqrt(2) is not slowed down).
Speed classes are movement probabilities: each tick an agent attempts a move with probability
``p_move`` (it never moves more than one cell per tick).

Entities: pedestrians with a stable ID, position, destination direction (+1 = towards the right end,
-1 = towards the left end), movement probability and waiting counter.

Decision (all agents from the same occupancy snapshot at the start of the tick):
  score(candidate) = progress * w_progress                    (1 for forward / diagonal, 0 otherwise)
                   - avoidance * opposing(candidate row)      (opposite-direction agents in the
                                                               look-ahead cells of that row, weight 1/k)
                   + alignment * same(candidate row)          (same-direction agents ahead, weight 1/k)
                   + passing * side(candidate)                (+1 for a step to the walker's own right,
                                                               only when an opposing agent is ahead in the
                                                               current row within the look-ahead)
                   - 0.1 for stay, + noise * U(0, 1)          (seeded tie-breaking / movement noise)
Candidates into walls, obstacles or cells occupied in the snapshot are excluded (conservative rule:
no moves into cells that are being vacated), which also excludes head-on swaps.
Conflict resolution: agents are visited in a fresh seeded random order; a proposal is accepted when
its target is not already claimed and its diagonal does not cross an accepted diagonal in the same
2 x 2 block. A losing agent stays. Waiting = attempted a move this tick but ended in the same cell.

Open ends: an agent that steps forward beyond its destination end leaves (exit). Optional arrivals:
each tick, at each end, an arrival is attempted with probability ``arrival_rate`` (split by the
directional balance); it enters a random entrance cell in column 0 / length-1 and fails when that cell
is occupied (counted as a failed arrival). New arrivals receive new IDs.
"""
from dataclasses import dataclass, asdict

import numpy as np

MODEL_ID = 'pedestrian_corridor'
MAX_AGENTS = 400
MAX_TICKS = 2000
MAX_LENGTH, MAX_WIDTH = 120, 40
MAX_SEED = 10**9
PRESETS = {
    'mixed': {'label': 'Mixed counterflow', 'length': 60, 'width': 12, 'n_agents': 80, 'obstacle': 'none'},
    'dense': {'label': 'Denser counterflow', 'length': 60, 'width': 12, 'n_agents': 200, 'obstacle': 'none'},
    'bottleneck': {'label': 'Bottleneck', 'length': 60, 'width': 12, 'n_agents': 80, 'obstacle': 'bottleneck'},
}
# candidate actions (drow, dcol multiplier of direction): lateral rows are relative to the grid
ACTIONS = [('stay', 0, 0), ('forward', 0, 1), ('diag_up', 1, 1), ('diag_down', -1, 1), ('up', 1, 0), ('down', -1, 0)]


@dataclass
class PedConfig:
    preset: str = 'mixed'
    length: int = 60
    width: int = 12
    n_agents: int = 80
    balance: float = 0.5            # fraction travelling to the right
    p_move: float = 0.9
    look_ahead: int = 4
    avoidance: float = 1.0
    alignment: float = 1.0
    passing: float = 1.0
    noise: float = 0.05
    obstacle: str = 'none'
    arrival_rate: float = 1.0       # arrival attempts per tick (both ends together)
    seed: int = 1
    sample_every: int = 1

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return PedConfig(**{k: v for k, v in d.items() if k in PedConfig.__dataclass_fields__})


def validate(cfg):
    e = []
    if cfg.preset not in PRESETS:
        e.append(f"Unknown preset '{cfg.preset}'.")
    if cfg.obstacle not in ('none', 'bottleneck'):
        e.append(f"Unknown obstacle layout '{cfg.obstacle}'.")
    if not (20 <= cfg.length <= MAX_LENGTH and 3 <= cfg.width <= MAX_WIDTH):
        e.append(f'Length must lie between 20 and {MAX_LENGTH}, width between 3 and {MAX_WIDTH}.')
    if not 0 <= cfg.n_agents <= MAX_AGENTS:
        e.append(f'Initial population must lie between 0 and {MAX_AGENTS}.')
    elif not e and cfg.n_agents > 0.7 * len(np.argwhere(build_open(cfg))):
        e.append('Initial population exceeds 70% of the accessible cells; reduce it or enlarge the corridor.')
    if not 0.1 <= cfg.p_move <= 1.0:
        e.append('Movement probability must lie between 0.1 and 1.')
    for name in ('balance', 'arrival_rate'):
        if not 0.0 <= getattr(cfg, name) <= 1.0:
            e.append(f'{name} must lie between 0 and 1.')
    if not 0 <= cfg.look_ahead <= 10:
        e.append('Look-ahead must lie between 0 and 10 cells.')
    for name in ('avoidance', 'alignment', 'passing', 'noise'):
        if not 0.0 <= getattr(cfg, name) <= 5.0:
            e.append(f'{name} must lie between 0 and 5.')
    if not 1 <= cfg.sample_every <= 50:
        e.append('Sampling interval must lie between 1 and 50 ticks.')
    if not isinstance(cfg.seed, int) or not 0 <= cfg.seed <= MAX_SEED:
        e.append(f'The seed must be a whole number between 0 and {MAX_SEED:,}.')
    return e


def build_open(cfg):
    open_ = np.ones((cfg.width, cfg.length), dtype=bool)        # [row, col]
    if cfg.obstacle == 'bottleneck':
        mid = cfg.length // 2
        gap = max(2, cfg.width // 3)
        lo = (cfg.width - gap) // 2
        open_[:lo, mid - 1:mid + 2] = False
        open_[lo + gap:, mid - 1:mid + 2] = False
    return open_


class PedRun:
    def __init__(self, cfg, config_id=1, init_seed=None):
        self.cfg = cfg
        self.config_id = config_id
        self.init_seed = cfg.seed if init_seed is None else init_seed
        self.reset()

    def reset(self):
        cfg = self.cfg
        self.open = build_open(cfg)
        rng_init = np.random.default_rng([self.init_seed, 0])
        self.rng = np.random.default_rng([cfg.seed, 1])
        cells = np.argwhere(self.open)
        pick = cells[rng_init.choice(len(cells), size=cfg.n_agents, replace=False)] if cfg.n_agents else np.zeros((0, 2), int)
        self.agents = {}
        for k, (r, c) in enumerate(pick):
            d = 1 if rng_init.random() < cfg.balance else -1
            self.agents[k + 1] = {'row': int(r), 'col': int(c), 'dir': d, 'p_move': cfg.p_move, 'wait': 0}
        self.next_id = cfg.n_agents + 1
        self.tick = 0
        self.exits = {1: 0, -1: 0}
        self.arrivals = 0
        self.failed_arrivals = 0
        self.metrics = [self._metrics_row(progress=0, attempted=0, waiting=0)]
        self.traj = [self._traj_rows()]

    def occupancy(self):
        occ = np.zeros(self.open.shape, dtype=np.int32)       # 0 empty, otherwise agent id
        for i, a in self.agents.items():
            occ[a['row'], a['col']] = i
        return occ

    def _dirgrid(self):
        g = np.zeros(self.open.shape, dtype=np.int8)
        for a in self.agents.values():
            g[a['row'], a['col']] = a['dir']
        return g

    def _score(self, a, dr, dc, dirs):
        cfg = self.cfg
        r, c, d = a['row'], a['col'], a['dir']
        nr = r + dr
        opp = same = 0.0
        L = self.open.shape[1]
        for k in range(1, cfg.look_ahead + 1):
            cc = c + d * k
            if not 0 <= cc < L:
                break
            v = dirs[nr, cc]
            if v == -d:
                opp += 1.0 / k
            elif v == d:
                same += 1.0 / k
        side = 0.0
        if dr != 0 and cfg.passing > 0:
            ahead_opp = any(0 <= c + d * k < L and dirs[r, c + d * k] == -d for k in range(1, max(1, cfg.look_ahead) + 1))
            if ahead_opp:
                side = 1.0 if (-d * dr) > 0 else -1.0        # own right: row decreases when moving to +x
        progress = 1.0 if dc else 0.0
        return progress - cfg.avoidance * opp + cfg.alignment * same + cfg.passing * side - (0.1 if (dr, dc) == (0, 0) else 0)

    def advance(self, n=1):
        n = max(0, min(int(n), MAX_TICKS - self.tick))
        for _ in range(n):
            self._tick()
        return n

    def _tick(self):
        cfg, rng = self.cfg, self.rng
        H, L = self.open.shape
        occ = self.occupancy()
        dirs = self._dirgrid()
        proposals = {}
        attempted = set()
        ids = sorted(self.agents)
        for i in ids:
            a = self.agents[i]
            if rng.random() >= a['p_move']:
                continue
            attempted.add(i)
            best, best_s = None, -np.inf
            for name, dr, dcm in ACTIONS:
                dc = dcm * a['dir']
                nr, nc = a['row'] + dr, a['col'] + dc
                if not 0 <= nr < H:
                    continue                                  # side walls
                if nc < 0 or nc >= L:
                    if dcm and dr == 0 and ((nc >= L and a['dir'] == 1) or (nc < 0 and a['dir'] == -1)):
                        s = 2.0 + rng.random() * cfg.noise    # leaving through the destination end
                        if s > best_s:
                            best, best_s = ('exit', nr, nc), s
                    continue
                if not self.open[nr, nc] or (occ[nr, nc] and (dr, dc) != (0, 0)):
                    continue
                s = self._score(a, dr, dc, dirs) + cfg.noise * rng.random()
                if s > best_s:
                    best, best_s = (name, nr, nc), s
            if best and best[0] != 'stay':
                proposals[i] = best
        # conflict resolution in a seeded random order
        claimed, accepted_diag, moved = set(), set(), {}
        for i in rng.permutation(ids) if ids else []:
            i = int(i)
            if i not in proposals:
                continue
            kind, nr, nc = proposals[i]
            if kind == 'exit':
                moved[i] = 'exit'
                continue
            if (nr, nc) in claimed:
                continue
            a = self.agents[i]
            if a['row'] != nr and a['col'] != nc:
                other = frozenset({(nr, a['col']), (a['row'], nc)})      # the crossing diagonal of the 2x2 block
                if other in accepted_diag:
                    continue
                accepted_diag.add(frozenset({(a['row'], a['col']), (nr, nc)}))
            claimed.add((nr, nc))
            moved[i] = (nr, nc)
        progress = 0
        waiting = 0
        for i in ids:
            a = self.agents[i]
            m = moved.get(i)
            if m == 'exit':
                progress += 1
                self.exits[a['dir']] += 1
                del self.agents[i]
            elif m:
                progress += (m[1] - a['col']) * a['dir']
                a['row'], a['col'] = m
                a['wait'] = 0
            elif i in attempted:
                waiting += 1
                a['wait'] += 1
        n_active_before = len(ids)
        self._arrive()
        self.tick += 1
        self.metrics.append(self._metrics_row(progress, len(attempted), waiting, n_active_before))
        if self.tick % cfg.sample_every == 0:
            self.traj.append(self._traj_rows())

    def _arrive(self):
        cfg, rng = self.cfg, self.rng
        if cfg.arrival_rate <= 0:
            return
        H, L = self.open.shape
        occ = self.occupancy()
        for d, col, share in ((1, 0, cfg.balance), (-1, L - 1, 1 - cfg.balance)):
            if rng.random() < cfg.arrival_rate * share:
                r = int(rng.integers(H))
                if self.open[r, col] and not occ[r, col] and len(self.agents) < MAX_AGENTS:
                    self.agents[self.next_id] = {'row': r, 'col': col, 'dir': d, 'p_move': cfg.p_move, 'wait': 0}
                    occ[r, col] = self.next_id
                    self.next_id += 1
                    self.arrivals += 1
                else:
                    self.failed_arrivals += 1

    def _metrics_row(self, progress, attempted, waiting, n_before=0):
        n = len(self.agents)
        return {'tick': self.tick, 'active': n,
                'active_right': sum(a['dir'] == 1 for a in self.agents.values()),
                'active_left': sum(a['dir'] == -1 for a in self.agents.values()),
                'exits_total': self.exits[1] + self.exits[-1], 'exits_right': self.exits[1],
                'exits_left': self.exits[-1], 'arrivals': self.arrivals, 'failed_arrivals': self.failed_arrivals,
                'mean_forward_progress': (progress / n_before) if n_before else 0.0,
                'fraction_waiting': (waiting / n_before) if n_before else 0.0,
                'mixing_index_instant': mixing_index([self._dirgrid()])}

    def _traj_rows(self):
        return [(self.tick, i, a['col'] + 0.5, a['row'] + 0.5, a['dir']) for i, a in sorted(self.agents.items())]

    def trajectories(self):
        import pandas as pd
        rows = [r for block in self.traj for r in block]
        df = pd.DataFrame(rows, columns=['tst', 'obj', 'x', 'y', 'direction'])
        df.insert(0, 'config', self.config_id)
        return df.astype({'tst': int, 'obj': int, 'direction': int})

    @property
    def at_limit(self):
        return self.tick >= MAX_TICKS


def mixing_index(dir_grids, col_range=None):
    """
    Directional segregation by lateral band (one band = one row), aggregated over the given grids
    (a time window) and columns ``col_range`` = (start, stop):
        S = sum_b |n_right,b - n_left,b| / sum_b (n_right,b + n_left,b)
    i.e. the population-weighted mean of |n_R - n_L| / (n_R + n_L) over occupied bands.
    1 = every row holds one direction only; values near 0 = rows evenly mixed. Returns NaN when no
    agent is present. It measures segregation by row, not the number or stability of lanes, and depends
    on the binning, window and directional balance (a unidirectional run scores 1 trivially).
    """
    nr = nl = None
    for g in dir_grids:
        g = g if col_range is None else g[:, col_range[0]:col_range[1]]
        r_, l_ = (g == 1).sum(axis=1), (g == -1).sum(axis=1)
        nr = r_ if nr is None else nr + r_
        nl = l_ if nl is None else nl + l_
    if nr is None:
        return float('nan')
    total = (nr + nl).sum()
    return float(np.abs(nr - nl).sum() / total) if total else float('nan')


def dir_grids_from_traj(run, last_ticks):
    """Direction grids of the last ``last_ticks`` sampled ticks (for the windowed mixing index)."""
    H, L = run.open.shape
    out = []
    for block in run.traj[-last_ticks:]:
        g = np.zeros((H, L), dtype=np.int8)
        for _, _, x, y, d in block:
            g[int(y), int(x)] = d
        out.append(g)
    return out
