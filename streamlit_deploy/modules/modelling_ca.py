"""
Cellular automata engine (no Streamlit): Conway's Game of Life and the course's component experiments.

Grid convention: a NumPy array ``grid[row, column]`` of 0 (dead) / 1 (alive). Row 0 is the TOP row
(as in the course's 3 x 5 example); column 0 is the left column. Rendering uses the same row/column
labels, so coordinates are never swapped with plotted x/y.

Six components and their implementation:
- Framework: ``height`` x ``width`` square grid; boundary 'bounded' (permanently dead exterior cells)
  or 'toroidal' (wrap-around; requires height and width >= 2 * radius + 1 so that every neighbour
  offset reaches a distinct cell and no offset wraps onto the centre cell).
- Initial conditions: presets, seeded random density, manual edits.
- Update sequence: 'synchronous' (canonical; every next state from the same previous snapshot, written
  into a new buffer), 'row_major' (each sweep visits cells row by row, left to right, applying every
  update immediately) and 'random_sequential' (each sweep visits every cell exactly once in a fresh
  seeded permutation, applying updates immediately).
- Cells: binary states on fixed square locations.
- Neighbourhood: 'moore' (radius 1, 8 cells), 'von_neumann' (radius 1, 4 cells), 'moore_ext'
  (radius 2 or 3: 24 or 48 cells). The centre cell is never counted.
- Rules: birth / survival neighbour counts (Conway's B3/S23 baseline).

Counters per update (generation or sweep): births = dead -> alive cells, deaths = alive -> dead cells,
cells changed = births + deaths, all measured by comparing the state before and after the whole
update. In sequential modes a cell is visited once per sweep, so it changes at most once per sweep.
"""
from dataclasses import dataclass, field, asdict

import numpy as np

MODEL_ID = 'cellular_automata'
MAX_SIDE = 150
MAX_SEED = 10**9
MAX_GENERATIONS_PER_RUN = 5000
MAX_STORED_STATES = 400          # grid snapshots kept for export (older ones are thinned predictably)

BOUNDARIES = ('bounded', 'toroidal')
NEIGHBOURHOODS = ('moore', 'von_neumann', 'moore_ext')
UPDATES = ('synchronous', 'row_major', 'random_sequential')
UPDATE_LABELS = {'synchronous': 'Synchronous (canonical)', 'row_major': 'Sequential, fixed row-major order',
                 'random_sequential': 'Sequential, seeded random order'}
NEIGHBOURHOOD_LABELS = {'moore': 'Moore, radius 1 (8 neighbours)', 'von_neumann': 'von Neumann, radius 1 (4)',
                        'moore_ext': 'Extended Moore, radius 2 or 3'}


# --------------------------------------------------------------------------------------------- patterns
def _cells(text):
    """Cells from a picture: '#' or 'O' is alive; returns [(row, col)]."""
    return [(r, c) for r, line in enumerate(text.strip('\n').split('\n')) for c, ch in enumerate(line) if ch in '#O']


GLIDER = [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]           # moves down-right (+1 row, +1 column) per 4 generations
BLOCK = [(0, 0), (0, 1), (1, 0), (1, 1)]
BLINKER = [(0, 0), (0, 1), (0, 2)]
# Gosper glider gun (period 30), 9 rows x 36 columns, emits gliders travelling down-right
GOSPER_GUN = _cells("""
........................O...........
......................O.O...........
............OO......OO............OO
...........O...O....OO............OO
OO........O.....O...OO..............
OO........O...O.OO....O.O...........
..........O.....O.......O...........
...........O...O....................
............OO......................
""")

PRESETS = {
    'course_blinker': {'label': 'Course example: 3 × 5 blinker', 'height': 3, 'width': 5,
                       'cells': [(1, 1), (1, 2), (1, 3)], 'boundary': 'bounded'},
    'empty': {'label': 'Empty grid', 'height': 30, 'width': 40, 'cells': []},
    'block': {'label': 'Stable 2 × 2 block', 'height': 8, 'width': 8, 'cells': [(r + 3, c + 3) for r, c in BLOCK]},
    'blinker': {'label': 'Blinker (period 2)', 'height': 7, 'width': 7, 'cells': [(3, c + 2) for _, c in BLINKER]},
    'glider': {'label': 'Glider', 'height': 20, 'width': 20, 'cells': [(r + 1, c + 1) for r, c in GLIDER]},
    'gosper_gun': {'label': 'Gosper glider gun', 'height': 60, 'width': 80,
                   'cells': [(r + 2, c + 2) for r, c in GOSPER_GUN]},
    'random': {'label': 'Seeded random state', 'height': 40, 'width': 60, 'cells': None},
}


@dataclass
class CAConfig:
    preset: str = 'course_blinker'
    height: int = 3
    width: int = 5
    boundary: str = 'bounded'
    neighbourhood: str = 'moore'
    radius: int = 2               # used only by the extended Moore neighbourhood
    birth: tuple = (3,)
    survival: tuple = (2, 3)
    update: str = 'synchronous'
    seed: int = 1
    density: float = 0.3

    def to_dict(self):
        d = asdict(self)
        d['birth'], d['survival'] = list(self.birth), list(self.survival)
        return d

    @staticmethod
    def from_dict(d):
        cfg = CAConfig(**{k: v for k, v in d.items() if k in CAConfig.__dataclass_fields__})
        cfg.birth, cfg.survival = tuple(sorted(int(v) for v in cfg.birth)), tuple(sorted(int(v) for v in cfg.survival))
        return cfg


def effective_radius(neighbourhood, radius):
    return int(radius) if neighbourhood == 'moore_ext' else 1


def offsets(neighbourhood, radius=1):
    """Neighbour offsets (dr, dc), centre excluded."""
    r = effective_radius(neighbourhood, radius)
    out = []
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            if (dr, dc) == (0, 0):
                continue
            if neighbourhood == 'von_neumann' and abs(dr) + abs(dc) > 1:
                continue
            out.append((dr, dc))
    return out


def max_neighbours(neighbourhood, radius=1):
    return len(offsets(neighbourhood, radius))


def rule_text(birth, survival):
    return 'B' + ''.join(str(b) for b in sorted(birth)) + '/S' + ''.join(str(s) for s in sorted(survival))


def parse_counts(text):
    """'2,3' or '23' -> (2, 3); raises ValueError on anything else."""
    text = str(text).strip()
    if not text:
        return ()
    parts = [p for p in text.replace(' ', ',').split(',') if p] if (',' in text or ' ' in text) else list(text)
    return tuple(sorted({int(p) for p in parts}))


def validate(cfg):
    """List of problems (empty when the configuration can be run)."""
    errors = []
    if cfg.preset not in PRESETS:
        errors.append(f"Unknown preset '{cfg.preset}'.")
    if cfg.boundary not in BOUNDARIES:
        errors.append(f"Unknown boundary '{cfg.boundary}'.")
    if cfg.neighbourhood not in NEIGHBOURHOODS:
        errors.append(f"Unknown neighbourhood '{cfg.neighbourhood}'.")
    if cfg.update not in UPDATES:
        errors.append(f"Unknown update sequence '{cfg.update}'.")
    if errors:
        return errors
    if cfg.radius not in (2, 3):
        errors.append('The extended Moore radius must be 2 or 3.')
    if not (1 <= cfg.height <= MAX_SIDE and 1 <= cfg.width <= MAX_SIDE):
        errors.append(f'Grid height and width must be between 1 and {MAX_SIDE}.')
    r = effective_radius(cfg.neighbourhood, cfg.radius)
    if cfg.boundary == 'toroidal' and min(cfg.height, cfg.width) < 2 * r + 1:
        errors.append(f'A toroidal grid needs height and width of at least {2 * r + 1} for radius {r}, '
                      'so that no neighbour is counted twice and the centre never counts itself.')
    m = max_neighbours(cfg.neighbourhood, cfg.radius)
    for name, values in (('Birth', cfg.birth), ('Survival', cfg.survival)):
        if any(v < 0 or v > m for v in values):
            errors.append(f'{name} counts must lie between 0 and {m} for the selected neighbourhood.')
    if not 0.0 <= cfg.density <= 1.0:
        errors.append('Initial live-cell probability must lie between 0 and 1.')
    if not isinstance(cfg.seed, int) or not 0 <= cfg.seed <= MAX_SEED:
        errors.append(f'The seed must be a whole number between 0 and {MAX_SEED:,}.')
    preset = PRESETS.get(cfg.preset)
    if preset and preset['cells']:
        h = max(r for r, _ in preset['cells']) + 1
        w = max(c for _, c in preset['cells']) + 1
        if h > cfg.height or w > cfg.width:
            errors.append(f"The preset needs at least {h} rows and {w} columns; it would otherwise be cropped.")
    return errors


def initial_grid(cfg):
    """The reproducible initial state of a configuration."""
    preset = PRESETS[cfg.preset]
    grid = np.zeros((cfg.height, cfg.width), dtype=np.uint8)
    if preset['cells'] is None:
        rng = np.random.default_rng([cfg.seed, 0])
        grid[:] = rng.random((cfg.height, cfg.width)) < cfg.density
    else:
        for r, c in preset['cells']:
            grid[r, c] = 1
    return grid


# --------------------------------------------------------------------------------------------- dynamics
def neighbour_counts(grid, neighbourhood='moore', radius=1, boundary='bounded'):
    """Live-neighbour count of every cell (centre excluded)."""
    h, w = grid.shape
    g = grid.astype(np.int16)
    counts = np.zeros((h, w), dtype=np.int16)
    offs = offsets(neighbourhood, radius)
    if boundary == 'toroidal':
        for dr, dc in offs:
            counts += np.roll(np.roll(g, -dr, axis=0), -dc, axis=1)
    else:
        r = effective_radius(neighbourhood, radius)
        p = np.pad(g, r)
        for dr, dc in offs:
            counts += p[r + dr:r + dr + h, r + dc:r + dc + w]
    return counts


def next_state_of(alive, count, birth, survival):
    return 1 if (count in survival if alive else count in birth) else 0


def _counts_text(values):
    values = sorted(values)
    if not values:
        return 'no count'
    if len(values) == 1:
        return f'exactly {values[0]}'
    return ', '.join(map(str, values[:-1])) + f' or {values[-1]}'


def _contiguous(values):
    values = sorted(values)
    return bool(values) and values == list(range(values[0], values[-1] + 1))


def rule_applied(alive, count, birth, survival):
    """
    Short explanation of the rule that decides a cell's next state, derived from the active rule.
    Underpopulation / overcrowding are named only when the survival set is one unbroken range of counts
    (as in S23); otherwise the death is explained as a count outside the survival set.
    """
    if alive:
        if count in survival:
            return 'survival'
        if _contiguous(survival):
            return 'death by underpopulation' if count < min(survival) else 'death by overcrowding'
        return f'death: {count} is not in the survival set S{"".join(map(str, sorted(survival)))}'
    return 'birth' if count in birth else 'stays dead'


def rule_explanation(birth, survival):
    """One-sentence reading of a B/S rule, e.g. for B3/S23."""
    text = (f'{rule_text(birth, survival)}: a dead cell with {_counts_text(birth)} live neighbours is born; '
            f'a live cell with {_counts_text(survival)} live neighbours survives; every other cell is dead in the '
            'next step.')
    if _contiguous(survival):
        text += (f' Live cells with fewer than {min(survival)} neighbours die of underpopulation, with more than '
                 f'{max(survival)} of overcrowding.')
    elif survival:
        text += ' The survival set is not one unbroken range, so deaths are simply counts outside that set.'
    return text


def _step_synchronous(grid, cfg):
    counts = neighbour_counts(grid, cfg.neighbourhood, cfg.radius, cfg.boundary)
    born = (grid == 0) & np.isin(counts, cfg.birth)
    keep = (grid == 1) & np.isin(counts, cfg.survival)
    return (born | keep).astype(np.uint8)          # new buffer: the old grid is never modified


def _step_sequential(grid, cfg, order):
    """Visit cells in ``order`` (flat indices), applying each update immediately; counts kept incrementally."""
    g = grid.copy()
    h, w = g.shape
    counts = neighbour_counts(g, cfg.neighbourhood, cfg.radius, cfg.boundary).astype(np.int32)
    offs = offsets(cfg.neighbourhood, cfg.radius)
    birth, survival = set(cfg.birth), set(cfg.survival)
    toroidal = cfg.boundary == 'toroidal'
    for idx in order:
        r, c = divmod(int(idx), w)
        new = next_state_of(g[r, c], counts[r, c], birth, survival)
        if new != g[r, c]:
            g[r, c] = new
            delta = 1 if new else -1
            for dr, dc in offs:
                rr, cc = r + dr, c + dc
                if toroidal:
                    counts[rr % h, cc % w] += delta
                elif 0 <= rr < h and 0 <= cc < w:
                    counts[rr, cc] += delta
    return g


def step(grid, cfg, rng=None):
    """One generation (synchronous) or one sweep (sequential). Returns the new grid."""
    if cfg.update == 'synchronous':
        return _step_synchronous(grid, cfg)
    n = grid.size
    order = np.arange(n) if cfg.update == 'row_major' else rng.permutation(n)
    return _step_sequential(grid, cfg, order)


def update_metrics(before, after):
    births = int(((before == 0) & (after == 1)).sum())
    deaths = int(((before == 1) & (after == 0)).sum())
    pop = int(after.sum())
    return {'population': pop, 'density': pop / after.size, 'births': births, 'deaths': deaths,
            'cells_changed': births + deaths}


class CARun:
    """One run: configuration, exact initial state, its own seeded generator, current state and metrics."""

    def __init__(self, cfg, initial=None, edited=False):
        self.cfg = cfg
        self.initial = (initial_grid(cfg) if initial is None else np.asarray(initial, dtype=np.uint8)).copy()
        self.edited = edited
        self.reset()

    def reset(self):
        self.grid = self.initial.copy()
        self.rng = np.random.default_rng([self.cfg.seed, 1])      # update-order generator (random sequential)
        self.generation = 0
        pop = int(self.grid.sum())
        self.metrics = [{'generation': 0, 'population': pop, 'density': pop / self.grid.size,
                         'births': 0, 'deaths': 0, 'cells_changed': 0}]
        self.states = {0: self.grid.copy()}
        self.state_every = 1
        self.seen = {self.grid.tobytes(): 0}
        self.recurrence = None

    def advance(self, n=1):
        n = max(0, min(int(n), MAX_GENERATIONS_PER_RUN - self.generation))
        for _ in range(n):
            before = self.grid
            self.grid = step(before, self.cfg, self.rng)
            self.generation += 1
            m = update_metrics(before, self.grid)
            m['generation'] = self.generation
            self.metrics.append(m)
            self._store_state()
            key = self.grid.tobytes()
            if self.recurrence is None and key in self.seen:
                self.recurrence = (self.seen[key], self.generation)
            elif len(self.seen) < 2000:
                self.seen.setdefault(key, self.generation)
        return n

    def _store_state(self):
        if self.generation % self.state_every == 0:
            self.states[self.generation] = self.grid.copy()
        if len(self.states) > MAX_STORED_STATES:            # thin predictably: keep every other stored state
            self.state_every *= 2
            self.states = {g: s for g, s in self.states.items() if g % self.state_every == 0}

    @property
    def at_limit(self):
        return self.generation >= MAX_GENERATIONS_PER_RUN

    @property
    def unit(self):
        return 'generation' if self.cfg.update == 'synchronous' else 'sweep'


def live_cells(grid):
    return sorted((int(r), int(c)) for r, c in zip(*np.nonzero(grid)))


def translation_between(a, b):
    """(dr, dc) when grid ``b`` contains exactly the live pattern of ``a`` shifted; otherwise None."""
    ca, cb = live_cells(a), live_cells(b)
    if not ca or len(ca) != len(cb):
        return None
    dr, dc = cb[0][0] - ca[0][0], cb[0][1] - ca[0][1]
    return (dr, dc) if [(r + dr, c + dc) for r, c in ca] == cb else None
