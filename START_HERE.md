# SAMTool – getting started

SAMTool is a Streamlit web application for exploring and analysing spatiotemporal trajectory data (e.g. tennis, football or micro-traffic movements). It offers the following analysis methods, selectable in the sidebar:

- **Visual Exploration** – static and animated trajectories, time point view, average positions
- **Clustering** – hierarchical clustering (feature-based, Chamfer and DTW distances), dendrogram, MDS
- **Association Rules**
- **Sequence Analysis**
- **PDP Analysis** – Point Descriptor Precedence (fundamental, buffer and rough variants)
- **Outlier Detection**
- **Heat Maps**
- **QTC** – Qualitative Trajectory Calculus (QTC-B21 and QTC-C21) for every pair of the selected objects, with playback, events and exports; see `docs/QTC_INVERSE_TEACHER_GUIDE.md`

A second area, **Modelling** (sidebar: *Area → Modelling*), generates patterns and movement data from explicit rules. It needs no uploaded file. See section 3 below.

This repository always contains the most recent version of the code – the same version that runs online at **https://samtool.streamlit.app**. If you only want to try the tool, that link is enough: no installation needed.

Please do not change this repository directly: send suggestions or problems to the author. You are welcome to experiment with your own copy (download or fork).

> The older `README.md` and the other `.md` files describe individual features in more depth, but some parts are outdated (notably the data format). Where they differ, follow this file.

---

## 1. Run it on your own computer

You need **Python 3.10 or newer**. Download the code (**Code → Download ZIP** on GitHub, or `git clone https://github.com/nvdewegh/spatiotemporal-analysis-tool.git`), open a terminal in the downloaded folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_deploy/streamlit_visualization.py
```

The app opens in your browser (usually at http://localhost:8501). Next time, only the `source …` and `streamlit run …` lines are needed. Stop the app with **Ctrl+C** in the terminal.

## 2. Prepare your data

Upload a CSV file via the sidebar. The standard format is one row per object per timestamp, with these five columns **in this order**:

| Column | Meaning |
|---|---|
| `config` | Configuration / episode ID (e.g. a rally or traffic scene) |
| `tst` | Timestamp |
| `obj` | Object ID (e.g. player, ball, road user) |
| `x` | x coordinate |
| `y` | y coordinate |

Example:

```csv
config,tst,obj,x,y
1,0,1,3.20,0.50
1,0,2,4.10,22.80
1,1,1,3.35,0.90
1,1,2,4.05,22.10
```

A sixth column is optional: either a configuration name or an events column.

**Timestamps** are shown as given in the data (e.g. `TST 12`), with no unit assumed. You need to know your data's temporal resolution yourself (e.g. 24 Hz).

**Court type** (sidebar): choose *No selection* for data without a pitch (such as micro-traffic), or *Tennis* / *Football* to draw that court in the plots.

## 3. Modelling

Choose **Area → Modelling** at the top of the sidebar. Five model families are available (the first three are simulations, the last two generate data from a qualitative target):

- **Cellular automata**: Conway's Game of Life (B3/S23, synchronous updates), with presets (*Course example: 3 × 5 blinker*, empty grid, block, blinker, glider, Gosper glider gun, seeded random state) and experiments with the six CA components (grid size, boundary, neighbourhood, birth/survival rule, update sequence).
- **Agent-based modelling → Ant foraging**: ants search, collect food, return to the nest and leave pheromone trails.
- **Agent-based modelling → Pedestrian corridor**: two groups walk in opposite directions in a corridor.
- **Inverse PDP**: generates configurations with exactly the same PDP matrices as a frozen target (a preset or your last PDP analysis). The default is the course heuristic: local movement and step halving. **Hit-and-Run** is a separately labelled alternative for supported targets.
- **Inverse QTC**: generates other trajectories of one pair with exactly the same QTC sequence (the overtaking preset, or a target stored in Analysis → QTC).

Every model has **Initialise** (start a run from the settings shown), **Run / Pause**, **Step**, **Reset** (back to the exact initial state) and **Run N**. If you change a setting, the view keeps showing the old run, with a warning, until you press **Initialise**. Playback speed changes only the display, never the simulated result. *Save or load settings* exports or imports the settings as JSON (with model identifier and schema version).

**Units.** Simulated data are in **cells** and **ticks**, not metres or seconds.

**Exports** (under *Export and use for analysis* for the agent models):

| File | Content |
|---|---|
| Trajectories (CSV) | `config,tst,obj,x,y`: config = run or replicate, tst = tick (from 0), obj = agent ID, x/y = cell centre (column + 0.5, row + 0.5; y upwards) |
| Metrics per tick (CSV) | e.g. food delivered, exits, mean forward progress, fraction waiting |
| Settings and metadata (JSON) | model, version, seed, all settings, coordinate convention, sampling interval, `simulated_data: true` |
| Run manifest (JSON) | seeds and settings of each replicate in a batch |

The Game of Life exports grid states (`generation,row,col` of the live cells), metrics and metadata. Its live cells are not moving objects, so it has no trajectory export.

**Analysing a simulation.** *Use this run for analysis* (or *Use replicate batch for analysis*) makes the simulated data the active dataset and switches to the Analysis area. The sidebar then shows that the data are simulated. Your uploaded dataset is kept, and **Return to observed data** restores it. Results computed for the other dataset are cleared when you switch. Use a **replicate batch** (several configurations) for methods that compare configurations, such as Clustering or PDP. For forward PDP, tick *Same initial population* so that every configuration contains the same agent IDs. For pedestrians, keep *complete support*: walkers who enter late or leave early are removed, not padded with invented positions.

More background for teachers: `MODELLING_TEACHER_GUIDE.md`.

### QTC and inverse methods: classroom example

*Analysis → QTC* computes QTC-B21 or QTC-C21 for every pair of the selected objects. The saved **overtaking example** has 2 objects, 13 observations 1 s apart, in metres. To load it without uploading anything, press **Or load the QTC overtaking example** on the start page, or **Load overtaking example** in the QTC view.

The same data serve all inverse methods:
- *Inverse PDP*: preset *Overtaking, full episode*;
- *Inverse QTC*: preset *Overtaking*.

Generated trajectories go to Analysis with **Use for analysis**. **Return to observed data** brings back your own upload.

- Teacher guide with the click-by-click demonstration: `docs/QTC_INVERSE_TEACHER_GUIDE.md`.
- Conventions, provenance and tests: `docs/STAM_QTC_inverse_progress.md`.
- Precomputed fallback files: `docs/examples/`.

## 4. Where things are in the code

```
streamlit_deploy/
├── streamlit_visualization.py   main app: sidebar, page layout, visual exploration, court drawing
├── modules/
│   ├── utils.py                 data loading (load_data) and helper functions
│   ├── common.py                shared chart rendering
│   ├── clustering.py            clustering
│   ├── association_rules.py     association rules
│   ├── sequence_analysis.py     sequence analysis
│   ├── pdp_analysis.py          PDP analysis
│   ├── outlier_detection.py     outlier detection
│   ├── modelling_ca.py          cellular automata engine (Game of Life)
│   ├── modelling_ants.py        ant foraging engine
│   ├── modelling_pedestrians.py pedestrian corridor engine
│   ├── modelling_io.py          model settings, exports, hand-off to the loader
│   └── modelling_ui.py          Modelling area (Streamlit interface)
└── tests/                       tests (run from streamlit_deploy/: python -m pytest tests)
requirements.txt                 Python packages needed
```

## 5. Making changes

1. Edit the relevant file (see above).
2. With the app running, Streamlit notices the change. Click **Rerun** in the browser (or press **R**) to see the result.
3. If something breaks, the error appears in the browser and in the terminal.

The files in the top-level folder (`association_rules_functions.py`, `insert_association_rules.py`, …), `PDP/` and `STPrisms/` are older helper scripts. The app does not use them.

## 6. Common problems

- **`command not found: streamlit`** – the virtual environment is not active. Run the `source .venv/bin/activate` line first.
- **`ModuleNotFoundError`** – run `pip install -r requirements.txt` again inside the active environment.
- **Data does not load correctly** – check that the columns follow the order in section 2.
