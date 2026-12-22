<sub>[Simforge](../README.md) › Adding a demo</sub>

# Adding a demo

A demo is one folder in `projects/` that owns its simulation rules, controllers and drawing code. The
code in [core/](../core/) only handles observations, policy functions, frames and result tables, so it
never needs to know what a floor, a car or a passenger is.

**Contents:** [Getting started](#getting-started) · [Layout](#layout) · [What core provides](#what-core-provides) · [Declaring the demo](#declaring-the-demo) · [Registering the package](#registering-the-package) · [Experimental procedure](#experimental-procedure) · [The demo README](#the-demo-readme) · [Before you call it done](#before-you-call-it-done)

## Getting started

Run from the repository root after [installing the project](../README.md#quickstart):

```bash
python -m core.new my-project --dry-run
python -m core.new my-project
python projects/my-project/run.py
```

The first command only lists the files it would create. Names use lowercase letters, digits and hyphens.
The command refuses to overwrite an existing folder. The new skeleton only checks its configuration. The
simulation itself is up to you.

Pick an existing demo to follow:

- [robot-coverage](robot-coverage) for two baselines, three seeds and coefficients learned with CEM. It
  is the shortest template.
- [elevator-dispatch](elevator-dispatch) for a Gymnasium environment trained with Double DQN. Problems
  with a different kind of action do not need this algorithm.

## Layout

```
projects/<name>/
├── README.md        problem, GIF, commands, results, worst loss, limitations
├── PROTOCOL.md      rules, data splits and criteria, fixed before scoring
├── config.yaml      defaults, with paths relative to this file
├── env.py           simulation rules and case generator
├── baselines.py     the two reference rules and their calibration
├── experiment.py    loads the policies and runs one case per controller
├── train.py         training and checkpoint selection, never opens the scoring cases
├── evaluate.py      scores the whole set and writes the scorecard
├── render.py        draws the side-by-side frames
├── run.py           command line: python projects/<name>/run.py
├── app.py           UI: python projects/<name>/app.py
└── checks.py        tests specific to this demo
assets/<name>/
├── policy.zip       small weights file, numbers only
├── demo.gif         sampled from real output
└── thumb.gif        tile for the main page
```

`core.new` creates the README, `config.yaml`, `env.py`, `baselines.py`, `train.py`, `evaluate.py` and
`run.py`. Add the remaining files as you need them. Videos, tables and logs produced at run time go to
`outputs/<name>/`, which git ignores.

## What core provides

| Module | Use it for |
|---|---|
| `core.envs` | `rollout` plays one full Gymnasium episode, sums the reward and fails if the episode is truncated |
| `core.config`, `core.cli` | typed YAML settings that reject unknown keys, with command-line overrides |
| `core.demo` | one declaration that drives both the command line and the UI |
| `core.runner` | `replay` turns frames and metrics into `comparison.mp4`, `summary.json` and `summary.csv` |
| `core.evaluate` | `compare` computes means, wins, ties, losses and joint wins |
| `core.benchmark` | `publish` writes `cases.csv`, `evaluation.json` and the Markdown scorecard |
| `core.bundle` | saves and loads CEM coefficients as compressed JSON |
| `core.policy`, `core.train` | a Q-network for two symmetric actions, with NumPy inference and PyTorch training |
| `core.video` | `write_video` exports H.264, `write_gif` makes previews |
| `core.report` | JSON and CSV writers |
| `core.app` | opens Gradio on `127.0.0.1` only, with analytics off |

Paths in a YAML file are relative to that file. Paths given on the command line are relative to the
current directory.

## Declaring the demo

In `run.py`, create a `core.demo.Demo` named `DEMO` with these fields:

| Field | Content |
|---|---|
| `project` | the demo's folder |
| `title`, `description` | the name and summary shown in the UI |
| `groups` | scenario keys and their display names |
| `baselines` | `b1` and `b2` with their display names |
| `metrics` | the metrics shown in the results table |
| `objective`, `unit` | the primary metric, lower is better, and its unit |
| `simulate` | runs both controllers on one case and returns the result of `core.runner.replay` |

`app.py` must define `TITLE`, `panel(api_name=...)` and `main(port=None)`. Copy
[robot-coverage/app.py](robot-coverage/app.py) as a starting point. The launcher in the repository root
finds every folder that contains this file:

```bash
python app.py --project my-project
```

## Registering the package

Every demo has files named `env.py`, `render.py` and `experiment.py`. To load several demos in one
process, each needs its own package name. In [pyproject.toml](../pyproject.toml), add
`"simforge.my_project"` to the existing `packages` list and add this line under
`[tool.setuptools.package-dir]`:

```toml
"simforge.my_project" = "projects/my-project"
```

Reinstall, then import the demo by its package name:

```bash
python -m pip install -e ".[dev]"
```

```python
from simforge.my_project import env
```

## Experimental procedure

1. **Decide before tuning.** Record the metric, limits, failure conditions and scoring cases in
   `PROTOCOL.md`.
2. **Split by case.** Cases for training, checkpoint selection, baseline calibration and scoring must
   not overlap. Changing the network's initial seed is not a data split.
3. **Use only observable information.** No controller may see anything that has not happened yet. Check
   the environment against small hand-computed cases, and account for requests that never finish.
4. **Tune the baselines properly.** Choose two rules a practitioner would use, calibrate them on their
   own cases and freeze them.
5. **Train three times independently** with seeds 11, 22 and 33. Select checkpoints on validation cases,
   never on the scoring set.
6. **Score once.** The current demos score 48 cases and require at least 20 where all three seeds beat
   both baselines. Once the results are known, any change to the policy needs a new scoring set.
7. **Report losses too.** State whether the criteria were met, and include the worst loss with a command
   to replay it.

## The demo README

The existing READMEs share one order so readers can find things quickly:

1. A link back to the main page, the title and a short statement of the problem.
2. A GIF from real output, with alt text.
3. A one-row table with the metric, the range over the three seeds, the best baseline, joint wins and
   the verdict.
4. **Quickstart**, **Interactive app**, **Configuration** and **How it works**.
5. **Results**, with the contents of the generated `results.md` pasted unchanged.
6. **Worst loss** with its replay command, then **Retraining** and **Limitations**.

Never edit a scorecard by hand. The tests compare the README with a fresh scoring run and fail on a
single different character.

## Before you call it done

- [ ] `python projects/<name>/run.py` works right after installation, without retraining.
- [ ] `python projects/<name>/evaluate.py` reproduces the tables in the README.
- [ ] `checks.py` tests the simulation rules and the scorecard, without retraining.
- [ ] You have watched the video of the worst loss from start to finish.
- [ ] The README states the limits of the simulation.
- [ ] No public file contains paths or data from your machine.
- [ ] The demo is in the gallery, results table and command table of the [main README](../README.md).
- [ ] `ruff check .`, `ruff format --check .` and `python -m pytest` all pass.
