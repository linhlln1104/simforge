<h1 align="center">Simforge</h1>

<p align="center">
  <b>Five simulated control problems. One command each. Every scorecard can be reproduced.</b>
</p>

<p align="center">
  <a href=".github/workflows/tests.yml"><img src="https://github.com/linhlln1104/simforge/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="assets/readme/badge-python.svg" alt="Python 3.11 to 3.13">
  <img src="assets/readme/badge-device.svg" alt="runs on CPU">
  <img src="assets/readme/badge-demos.svg" alt="5 demos">
  <a href="#license"><img src="assets/readme/badge-license.svg" alt="MIT license"></a>
</p>

<p align="center">
  <img src="assets/readme/hero.gif" width="100%" alt="The five demos replaying case 42: elevator dispatch, robot coverage, bakery inventory, queue autoscaling and EV charging. In each demo the learned policy is on the left and the baseline on the right">
</p>

<p align="center">
  <a href="#the-demos">The demos</a> ·
  <a href="#results">Results</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#development">Development</a> ·
  <a href="#license">License</a>
</p>

Each demo puts a policy learned in simulation next to a hand-written rule, gives both exactly the same
case and replays them side by side. Change the scenario in the browser, or run one command to get a
video, a JSON report and a CSV table.

## Why it is worth a look

- **Clear baselines.** Every problem has two hand-written rules and three independent training runs
  with seeds 11, 22 and 33, all scored on the same 48 cases. Rules with tunable parameters are
  calibrated on separate cases.
- **Open about what falls short.** No demo currently meets the full criteria set before scoring. Each
  README reports wins, ties, losses and the limits of the simulation. Four include a command that
  replays their worst loss. EV charging has no losses, so it replays a tie.
- **Scorecards guarded by tests.** The test suite rescores all 48 cases of every demo and fails if the
  table in that demo's README is off by a single digit.
- **Runs on a CPU.** Trained weights are included. A default run takes about 3 to 5.5 seconds on a
  desktop machine, video export included.
- **One core, thin projects.** A demo holds only its simulation rules, controllers and drawing code.
  Configuration, command line, video, scoring and UI live in [core/](core/).

## The demos

Each tile is a real replay of case 42. Click it for the full README, with the command, the method, the
results and the limitations. Lower is better for every number below.

### Operations and service

<table>
<tr>
<td width="33%" valign="top">
<a href="projects/elevator-dispatch"><img src="assets/elevator-dispatch/thumb.gif" width="288" alt="Two eight-floor buildings, each with two elevator cars picking up passengers"></a><br>
<b><a href="projects/elevator-dispatch">elevator-dispatch</a></b><br>
<sub>Chooses which car answers each call to keep waits short.<br>Mean wait: <b>14.07 to 14.38 s, best baseline 14.97 s</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/inventory-control"><img src="assets/inventory-control/thumb.gif" width="288" alt="Two bakery counters with trays sorted by shelf life"></a><br>
<b><a href="projects/inventory-control">inventory-control</a></b><br>
<sub>Orders enough trays for tomorrow without throwing bread away.<br>Cost per day: <b>17.467 to 17.483, best baseline 17.476</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/queue-autoscaling"><img src="assets/queue-autoscaling/thumb.gif" width="288" alt="A request queue and the number of active workers over time"></a><br>
<b><a href="projects/queue-autoscaling">queue-autoscaling</a></b><br>
<sub>Adds and removes workers while keeping latency within limits.<br>Worker-seconds per case: <b>9,512.5 to 9,610, best baseline 9,450</b></sub>
</td>
</tr>
</table>

### Robotics and energy

<table>
<tr>
<td width="33%" valign="top">
<a href="projects/robot-coverage"><img src="assets/robot-coverage/thumb.gif" width="288" alt="Two robots cleaning the same grid-shaped room"></a><br>
<b><a href="projects/robot-coverage">robot-coverage</a></b><br>
<sub>Cleans as much floor as one battery allows, then docks.<br>Floor missed: <b>36.8 to 38.1%, best baseline 37.0%</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/ev-charging"><img src="assets/ev-charging/thumb.gif" width="288" alt="Four charging bays sharing power between parked vehicles"></a><br>
<b><a href="projects/ev-charging">ev-charging</a></b><br>
<sub>Splits limited power across four bays before vehicles depart.<br>Shortfall per case: <b>30.78 to 30.79 kWh, best baseline 30.91 kWh</b></sub>
</td>
<td width="33%"></td>
</tr>
</table>

## Results

**No demo meets the full experimental criteria yet.** To pass, every seed must have a better mean than
both baselines, all three seeds must beat both baselines in at least 20 of the same 48 cases, and all
service limits must hold.

| Demo | Metric | B1 | B2 | Seed 11 | Seed 22 | Seed 33 | Joint wins |
|---|---|---:|---:|---:|---:|---:|---:|
| [elevator-dispatch](projects/elevator-dispatch) | Wait per passenger (s) | 16.504 | 14.970 | 14.168 | 14.380 | 14.074 | 16/48 |
| [inventory-control](projects/inventory-control) | Cost per day | 17.520 | 17.476 | 17.467 | 17.483 | 17.471 | 14/48 |
| [queue-autoscaling](projects/queue-autoscaling) | Worker-seconds per case | 14,813.125 | 9,450.000 | 9,512.500 | 9,610.000 | 9,576.875 | 0/48 |
| [robot-coverage](projects/robot-coverage) | Floor missed (%) | 37.330 | 37.044 | 36.827 | 38.083 | 36.951 | 3/48 |
| [ev-charging](projects/ev-charging) | Shortfall per case (kWh) | 31.786 | 30.911 | 30.781 | 30.781 | 30.786 | 10/48 |

Lower is better in every row, and every case carries equal weight. **B1** and **B2** are the two
hand-written rules for that problem. **Joint wins** counts the cases where all three seeds beat both
baselines. Ties do not count as wins.

- **elevator-dispatch** comes closest. All three seeds beat both baselines on average, but they win
  jointly in only 16 cases.
- **ev-charging** also has a better mean for every seed. However, at least one baseline is already
  optimal in 37 cases, so only 11 could be won at all.
- **inventory-control** and **robot-coverage** each have a seed with a worse mean than the best baseline.
- **queue-autoscaling** loses. No seed is cheaper than B2 on average.

The elevator demo is scored on 48 new schedules, 91000–91047. The other four reproduce cases
90000–90047 of an earlier pilot, so they are not independent evidence. Each problem has its own case
generator. The data splits and scoring rules are in each demo's `PROTOCOL.md`. All figures apply to the
simulations only.

## Quickstart

Requires Python 3.11 to 3.13. Run everything from the repository root.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate        Linux/macOS: source .venv/bin/activate
python -m pip install -e .
python app.py
```

The app has one tab per demo. Open the printed address, choose a scenario and select **Run
simulation**. It listens only on `127.0.0.1`, starting from port 7860. Use `--port` to change the port,
`--project robot-coverage` to open a single demo and Ctrl+C to stop.

To run one demo from the command line:

```bash
python projects/elevator-dispatch/run.py
```

| Demo | Command | Default scenario | Time per run |
|---|---|---|---:|
| elevator-dispatch | `python projects/elevator-dispatch/run.py` | mixed traffic | 5.0 s |
| inventory-control | `python projects/inventory-control/run.py` | promotions | 4.1 s |
| queue-autoscaling | `python projects/queue-autoscaling/run.py` | flash crowd | 2.8 s |
| robot-coverage | `python projects/robot-coverage/run.py` | clutter | 5.4 s |
| ev-charging | `python projects/ev-charging/run.py` | mid-session derating | 3.1 s |

The defaults are case 42, seed 11 and baseline B2. Times were measured on Windows with a busy Intel Core
i5-14600K, from launching the command to having every file. Results go to `outputs/<demo>/`:

| File | Content |
|---|---|
| `comparison.mp4` | both controllers side by side on the same case |
| `summary.json` | the scenario, frame count and every metric |
| `summary.csv` | one row per controller |

Every demo accepts these flags:

| Flag | Meaning |
|---|---|
| `--case` | case ID, each value generates a different case |
| `--group` | scenario, four per demo |
| `--seed` | trained weights to use: 11, 22 or 33 |
| `--baseline` | `b1` or `b2` |
| `--policy` | another weights file, such as one you retrained |
| `--output-dir` | a separate results folder for this run |
| `--fps` | video playback rate |
| `--config` | another YAML configuration file |

### Rescore and retrain

Replace `robot-coverage` with the name of any demo.

```bash
python projects/robot-coverage/evaluate.py
python projects/robot-coverage/train.py
python projects/robot-coverage/evaluate.py --policy outputs/robot-coverage/training/policy.zip --output-dir outputs/robot-retrained
```

The first command scores all 48 cases and writes `cases.csv`, `evaluation.json` and `results.md` to
`outputs/<demo>/evaluation/`. Training saves new weights to `outputs/<demo>/training/` and never
overwrites the bundled ones.

| Demo | Method | What is learned | Training time per seed |
|---|---|---|---:|
| elevator-dispatch | Double DQN | a neural network with hidden layers of 48 and 32 | 81–94 s |
| inventory-control | CEM | 12 ordering coefficients | 0.8 s |
| queue-autoscaling | CEM | 8 scaling coefficients | 2.9–3.2 s |
| robot-coverage | CEM | 17 route-ranking coefficients | 8.2 s |
| ev-charging | CEM | 11 power-allocation coefficients | 1.8–2.2 s |

The cross-entropy method (CEM) samples many sets of coefficients, keeps the best ones and samples again
around them. The four CEM demos need only NumPy. Retraining the elevator policy also needs PyTorch,
installed with `python -m pip install -e ".[train]"`. The times exclude baseline calibration, final
scoring and video export.

## How it works

```mermaid
flowchart LR
    C["case ID + scenario"] --> E["simulation rules<br/>env.py"]
    E --> A["learned policy<br/>policy.zip"]
    E --> B["baselines<br/>b1, b2"]
    A -- "one case" --> R["replay<br/>core.runner"]
    B -- "one case" --> R
    R --> V["comparison.mp4"]
    R --> J["summary.json<br/>summary.csv"]
    A -- "48 cases" --> S["scoring<br/>core.evaluate"]
    B -- "48 cases" --> S
    S --> T["cases.csv<br/>evaluation.json<br/>results.md"]
    R --> G["Gradio app"]
```

```
simforge/
├── core/                 shared building blocks, independent of any one problem
│   ├── envs.py           runs a full episode, the policy sees only its observation
│   ├── evaluate.py       case-by-case comparison: wins, ties, losses and joint wins
│   ├── benchmark.py      scorecards as CSV, JSON and Markdown
│   ├── policy.py         Q-network inference in NumPy, loads numeric arrays only
│   ├── train.py          Double DQN training in PyTorch
│   ├── bundle.py         CEM coefficients stored as compressed JSON
│   ├── runner.py         frames and metrics -> MP4, JSON and CSV
│   ├── video.py          H.264 export and GIF previews
│   ├── report.py         JSON and CSV writers
│   ├── config.py, cli.py typed YAML configuration and shared command-line flags
│   ├── demo.py, app.py   the Gradio UI, on 127.0.0.1 only
│   └── new.py            python -m core.new NAME: the skeleton of a new demo
├── projects/<name>/      README, PROTOCOL, config.yaml, env.py, baselines.py, train.py, evaluate.py, run.py, app.py
├── assets/<name>/        demo.gif, thumb.gif and policy.zip
├── assets/readme/        the banner and badges of this page
├── tests/                tests for the shared code and the elevator demo
├── app.py                every demo in one page
└── pyproject.toml
```

Three conventions keep the comparisons fair and the code small:

1. **Same case, same rules.** The case ID and scenario determine the entire input. Both controllers use
   one simulator, and neither sees anything that has not happened yet. Every `env.py` reconciles its own
   totals. For example, every passenger must arrive, and trays ordered must equal trays sold plus
   trays discarded.
2. **Separate data.** Each `PROTOCOL.md` lists the cases used for training, checkpoint selection,
   baseline calibration and scoring. The example case 42 is not in any scoring set.
3. **Weights are only numbers.** `policy.zip` holds NumPy arrays or JSON coefficients and no executable
   code. Even so, load only files from sources you trust.

To add a problem of your own, see [projects/README.md](projects/README.md).

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
python -m pytest
```

The tests use the bundled weights and never retrain. They check the simulation rules against small
hand-computed cases, rescore the 48 benchmark cases and compare the result with the published tables.
The [CI workflow](.github/workflows/tests.yml) is set up to run these steps on Python 3.11 to 3.13, on
Linux and Windows, and then to score and render all five demos.

The published figures were measured with Python 3.12, NumPy 2.5 and PyTorch 2.16 (CPU) on Windows 11.

Every image here comes from real output. `core.video.write_gif` samples each `demo.gif` and `thumb.gif`
from the `comparison.mp4` of the default case. The banner combines the five `demo.gif` files.

## License

The code is released under the [MIT License](LICENSE). All data in the demos is generated by the
simulators, with no third-party datasets.

The main dependencies have permissive licenses: Gymnasium and PyYAML (MIT), OpenCV and Gradio
(Apache-2.0), Pillow (MIT-CMU), NumPy and PyTorch (BSD-3-Clause, with some parts under other permissive
licenses). `imageio-ffmpeg` is BSD-2-Clause but ships an FFmpeg binary licensed under the GPL.
