"""
Ant foraging: a small grid-based agent-based model (no Streamlit).

Space: a ``height`` x ``width`` grid of square cells; ``row`` 0 is the BOTTOM row. An ant at (row, col)
is exported at the cell centre x = col + 0.5, y = row + 0.5 (cell units, y upwards). Time: one tick per
update. Actions: move to one of the three cells ahead (heading, heading +/- 45 degrees), or turn round.

Entities: ants with a stable ID, position, heading (8 compass directions) and state (searching /
returning, carrying one food unit when returning).
Environment: a nest, finite food sources, impermeable obstacles, a pheromone field (a cellular
component inside this agent model: each cell holds a concentration that changes by deposition,
diffusion and evaporation) and a fixed nest beacon (see homing below).

Step sequence of one tick (all ants decide from the pheromone field as it was at the start of the
tick; deposits made in this tick are sensed from the next tick on):
1. Searching ants: with probability ``exploration`` choose uniformly among accessible cells ahead;
   otherwise choose with weights forward_bias(ahead=2, sides=1) * (1 + sensitivity * pheromone).
   With pheromone following disabled, the weights ignore pheromone.
2. An ant that is on a food cell takes one unit if any is left (ants on the same cell are served in a
   seeded random order, so food is never created) and becomes a returning ant, turning round.
3. Returning ants move to the accessible neighbouring cell (of 8) with the lowest nest-beacon value,
   ties broken at random, and deposit ``deposit`` pheromone on the cell they arrive at.
   The nest beacon is a static field of path distances to the nest around obstacles (like a nest
   scent). It tells a returning ant which neighbouring cell is closer to the nest; it carries no
   information about food. It is a simplified homing assumption, not a model of real ant navigation.
4. A returning ant inside the nest delivers its unit (delivered + 1) and resumes searching.
5. Pheromone update over accessible cells:  P <- (1 - d) P + d * mean(P over accessible 8-neighbours),
   then P <- (1 - e) P. Out-of-grid and obstacle cells are not neighbours (no flux through walls,
   reflecting edges) and always hold 0. The update is a convex mixing, so values stay finite and
   non-negative and the maximum never increases through diffusion.
Ants may share cells: the model studies foraging, not crowding.
Searching ants never receive the route to food; trails arise only from returning ants' deposits.
"""
from collections import deque
from dataclasses import dataclass, asdict

import numpy as np

MODEL_ID = 'ant_foraging'
MAX_ANTS = 300
MAX_TICKS = 3000
MAX_SIDE = 100
MAX_SEED = 10**9
MAX_SENSITIVITY = 100.0
MAX_DEPOSIT = 5.0
HEADINGS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]   # (drow, dcol), 45-degree steps
LAYOUTS = {'two_sources': 'Two food sources at different distances',
           'obstacle': 'Two food sources with a wall in front of the near source'}


@dataclass
class AntConfig:
    layout: str = 'two_sources'
    width: int = 60
    height: int = 40
    n_ants: int = 50
    seed: int = 1
    exploration: float = 0.1
    follow_pheromone: bool = True
    sensitivity: float = 20.0
    deposit: float = 1.0
    diffusion: float = 0.1
    evaporation: float = 0.02
    food_per_source: int = 100
    near_distance: int = 16       # columns from the nest centre to the near food source
    far_distance: int = 40        # columns from the nest centre to the far food source
    sample_every: int = 1

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return AntConfig(**{k: v for k, v in d.items() if k in AntConfig.__dataclass_fields__})


def validate(cfg):
    e = []
    if cfg.layout not in LAYOUTS:
        e.append(f"Unknown layout '{cfg.layout}'.")
    if not (30 <= cfg.width <= MAX_SIDE and 20 <= cfg.height <= MAX_SIDE):
        e.append(f'Width must lie between 30 and {MAX_SIDE}, height between 20 and {MAX_SIDE}.')
    if not 1 <= cfg.n_ants <= MAX_ANTS:
        e.append(f'Population must lie between 1 and {MAX_ANTS}.')
    for name in ('exploration', 'diffusion', 'evaporation'):
        if not 0.0 <= getattr(cfg, name) <= 1.0:
            e.append(f'{name.capitalize()} must be a fraction between 0 and 1.')
    if not 0 <= cfg.sensitivity <= MAX_SENSITIVITY:
        e.append(f'Pheromone sensitivity must lie between 0 and {MAX_SENSITIVITY:g}.')
    if not 0 <= cfg.deposit <= MAX_DEPOSIT:
        e.append(f'Deposit must lie between 0 and {MAX_DEPOSIT:g}.')
    if not (6 <= cfg.near_distance <= MAX_SIDE and 7 <= cfg.far_distance <= MAX_SIDE):
        e.append(f'Food distances must lie between 6 and {MAX_SIDE} columns.')
    if not 1 <= cfg.food_per_source <= 1000:
        e.append('Food per source must lie between 1 and 1000.')
    if not 1 <= cfg.sample_every <= 50:
        e.append('Sampling interval must lie between 1 and 50 ticks.')
    if not isinstance(cfg.seed, int) or not 0 <= cfg.seed <= MAX_SEED:
        e.append(f'The seed must be a whole number between 0 and {MAX_SEED:,}.')
    if not e:
        nest_c = 6
        if not (nest_c + 6 <= nest_c + cfg.near_distance < nest_c + cfg.far_distance <= cfg.width - 4):
            e.append('Food distances must satisfy 6 <= near < far and leave the far source inside the grid.')
    return e


def build_environment(cfg):
    """Accessible mask, nest mask, food amounts (all [row, col]) and the nest beacon."""
    h, w = cfg.height, cfg.width
    open_ = np.ones((h, w), dtype=bool)
    nest = np.zeros((h, w), dtype=bool)
    food = np.zeros((h, w), dtype=np.int32)
    nr, nc = h // 2, 6
    nest[nr - 1:nr + 2, nc - 1:nc + 2] = True
    near = (min(h - 3, nr + h // 4), nc + cfg.near_distance)
    far = (max(2, nr - h // 4), nc + cfg.far_distance)
    sources = []
    for (r, c) in (near, far):
        cells = [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
        per = np.full(len(cells), cfg.food_per_source // len(cells))
        per[:cfg.food_per_source % len(cells)] += 1
        for (rr, cc), q in zip(cells, per):
            food[rr, cc] = q
        sources.append({'row': r, 'col': c})
    if cfg.layout == 'obstacle':
        wc = (nc + near[1]) // 2
        open_[near[0] - 6:min(h, near[0] + 7), wc] = False      # vertical wall between nest and near food
    beacon = _distance_field(open_, nest)
    return open_, nest, food, beacon, sources


def _distance_field(open_, targets):
    h, w = open_.shape
    dist = np.full((h, w), np.inf)
    q = deque()
    for r, c in zip(*np.nonzero(targets)):
        dist[r, c] = 0
        q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in HEADINGS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and open_[rr, cc] and dist[rr, cc] == np.inf:
                dist[rr, cc] = dist[r, c] + 1
                q.append((rr, cc))
    return dist


def neighbour_mean(field, open_):
    """Mean of ``field`` over accessible 8-neighbours of each cell (0 where a cell has none)."""
    h, w = field.shape
    f = np.pad(np.where(open_, field, 0.0), 1)
    o = np.pad(open_.astype(float), 1)
    s = np.zeros((h, w))
    n = np.zeros((h, w))
    for dr, dc in HEADINGS:
        s += f[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
        n += o[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
    return np.divide(s, n, out=np.zeros_like(s), where=n > 0)


def update_pheromone(p, open_, diffusion, evaporation):
    mixed = (1.0 - diffusion) * p + diffusion * neighbour_mean(p, open_)
    out = np.where(open_, mixed * (1.0 - evaporation), 0.0)
    return np.clip(out, 0.0, None)


class AntRun:
    def __init__(self, cfg, config_id=1):
        self.cfg = cfg
        self.config_id = config_id
        self.reset()

    def reset(self):
        cfg = self.cfg
        self.open, self.nest, self.food, self.beacon, self.sources = build_environment(cfg)
        self.initial_food = int(self.food.sum())
        rng_init = np.random.default_rng([cfg.seed, 0])
        self.rng = np.random.default_rng([cfg.seed, 1])
        nest_cells = np.argwhere(self.nest)
        pick = nest_cells[rng_init.integers(0, len(nest_cells), cfg.n_ants)]
        self.ids = np.arange(1, cfg.n_ants + 1)
        self.row = pick[:, 0].astype(int)
        self.col = pick[:, 1].astype(int)
        self.heading = rng_init.integers(0, 8, cfg.n_ants)
        self.returning = np.zeros(cfg.n_ants, dtype=bool)
        self.pheromone = np.zeros(self.open.shape)
        self.tick = 0
        self.delivered = 0
        self.last_inputs = {}
        self.metrics = [self._metrics_row()]
        self.traj = [self._traj_rows()]
        self.truncated = False

    # ------------------------------------------------------------------------- one tick
    def _accessible(self, r, c):
        h, w = self.open.shape
        return 0 <= r < h and 0 <= c < w and self.open[r, c]

    def _search_move(self, i, snapshot):
        cfg, rng = self.cfg, self.rng
        options = []
        for turn, bias in ((0, 2.0), (-1, 1.0), (1, 1.0)):
            hd = (self.heading[i] + turn) % 8
            r, c = self.row[i] + HEADINGS[hd][0], self.col[i] + HEADINGS[hd][1]
            if self._accessible(r, c):
                ph = float(snapshot[r, c])
                wgt = bias * (1.0 + cfg.sensitivity * ph) if cfg.follow_pheromone else bias
                options.append((hd, r, c, ph, wgt))
        explored = bool(rng.random() < cfg.exploration)
        if not options:
            self.heading[i] = (self.heading[i] + 4) % 8
            choice = None
        elif explored:
            choice = options[int(rng.integers(len(options)))]
        else:
            wts = np.array([o[4] for o in options])
            choice = options[int(rng.choice(len(options), p=wts / wts.sum()))]
        if choice:
            self.heading[i], self.row[i], self.col[i] = choice[0], choice[1], choice[2]
        return {'options': [{'heading_deg': 45 * o[0], 'pheromone': round(o[3], 4), 'weight': round(o[4], 3)}
                            for o in options], 'random_exploration': explored}

    def _return_move(self, i):
        best, cands = None, []
        for hd, (dr, dc) in enumerate(HEADINGS):
            r, c = self.row[i] + dr, self.col[i] + dc
            if self._accessible(r, c):
                cands.append((self.beacon[r, c], hd, r, c))
        m = min(b for b, *_ in cands)
        ties = [x for x in cands if x[0] == m]
        _, hd, r, c = ties[int(self.rng.integers(len(ties)))]
        self.heading[i], self.row[i], self.col[i] = hd, r, c
        return {'nest_beacon_here': float(self.beacon[self.row[i], self.col[i]])}

    def advance(self, n=1):
        n = max(0, min(int(n), MAX_TICKS - self.tick))
        for _ in range(n):
            self._tick()
        return n

    def _tick(self):
        cfg = self.cfg
        snapshot = self.pheromone.copy()
        deposits = np.zeros_like(self.pheromone)
        inputs = {}
        for i in self.rng.permutation(len(self.ids)):
            if self.returning[i]:
                inputs[int(self.ids[i])] = self._return_move(i)
                deposits[self.row[i], self.col[i]] += cfg.deposit
            else:
                inputs[int(self.ids[i])] = self._search_move(i, snapshot)
        # food pickup, arbitrated in a seeded random order
        for i in self.rng.permutation(len(self.ids)):
            r, c = self.row[i], self.col[i]
            if not self.returning[i] and self.food[r, c] > 0:
                self.food[r, c] -= 1
                self.returning[i] = True
                self.heading[i] = (self.heading[i] + 4) % 8
            elif self.returning[i] and self.nest[r, c]:
                self.returning[i] = False
                self.delivered += 1
                self.heading[i] = (self.heading[i] + 4) % 8
        self.pheromone = update_pheromone(self.pheromone + deposits, self.open, cfg.diffusion, cfg.evaporation)
        self.tick += 1
        self.last_inputs = inputs
        self.metrics.append(self._metrics_row())
        if self.tick % cfg.sample_every == 0:
            self.traj.append(self._traj_rows())

    # ------------------------------------------------------------------------- records
    def _metrics_row(self):
        ret = int(self.returning.sum())
        return {'tick': self.tick, 'delivered': self.delivered, 'carried': ret, 'food_remaining': int(self.food.sum()),
                'searching': len(self.ids) - ret, 'returning': ret, 'pheromone_total': float(self.pheromone.sum()),
                'pheromone_max': float(self.pheromone.max())}

    def _traj_rows(self):
        return np.column_stack([np.full(len(self.ids), self.tick), self.ids, self.col + 0.5, self.row + 0.5,
                                self.returning.astype(int)])

    @property
    def carried(self):
        return int(self.returning.sum())

    def trajectories(self):
        """DataFrame config,tst,obj,x,y (+ state) of the sampled positions."""
        import pandas as pd
        a = np.vstack(self.traj)
        df = pd.DataFrame({'config': self.config_id, 'tst': a[:, 0].astype(int), 'obj': a[:, 1].astype(int),
                           'x': a[:, 2], 'y': a[:, 3], 'returning': a[:, 4].astype(int)})
        return df

    @property
    def at_limit(self):
        return self.tick >= MAX_TICKS
