<sub>[Simforge](../../README.md) › Robotics and energy</sub>

# Robot coverage

A cleaning robot can see only part of the room. With 124 units of battery, it has to clean as much floor as
possible and still make it back to its dock. Every change of direction costs one extra unit.

<p align="center"><img src="../../assets/robot-coverage/demo.gif" alt="Two robots cleaning the same grid-shaped room. Colored cells are cleaned floor, X marks an obstacle and H marks the dock. Below are the cells cleaned, the share missed and the battery left"></p>

| Metric over 48 maps | Three trained seeds | Best baseline | Joint wins | Verdict |
|---|---|---|---|---|
| Floor missed | 36.8 to 38.1% | 37.0% (B2) | 3/48, needs 20 | **not passed** |

**Pipeline:** sense nearby cells → find the nearest unclean cells → the policy ranks the routes → check that
enough battery is left to return → move on, or head home.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Results](#results-on-48-maps) · [Worst loss](#worst-loss) · [Retraining](#retraining) · [Limitations](#limitations)

## Quickstart

From the repository root, after [installing the project](../../README.md#quickstart):

```bash
python projects/robot-coverage/run.py
```

The command uses the bundled weights and writes to `outputs/robot-coverage/`:

| File | Content |
|---|---|
| `comparison.mp4` | both robots on the same map, one unit of battery per motion frame |
| `summary.json` | the scenario and the metrics of both controllers |
| `summary.csv` | share missed, cells cleaned, battery used, revisits and whether the robot docked |

Output for map 42, the clutter scenario:

```
s11 missed=44.762 | clean=58 | reachable=105 | energy=123 | revisits=35
b2 missed=37.143 | clean=66 | reachable=105 | energy=122 | revisits=27
```

The learned policy loses this one. It cleans 58 of 105 cells, while B2 cleans 66. Both return to the dock.
This run took 5.44 seconds, including Python startup and video export.

In the video, dark cells are unknown, grey cells are floor the robot has seen, green or yellow cells are
cleaned floor and the black trail is the recent path. The dock counts as cleaned from the start.
**Revisits** (`revisits`) counts how often the robot crosses a cell it has already cleaned.

## Interactive app

```bash
python projects/robot-coverage/app.py
```

Open the printed address, choose a scenario, case ID, seed and baseline, then select **Run simulation**.
The page shows the video, a comparison table and CSV and JSON downloads. Each run gets its own folder in
`outputs/robot-coverage/app/`.

## Configuration

Defaults live in [config.yaml](config.yaml). Every key has a command-line flag of the same name, except
that `output_dir` is written `--output-dir`.

| Key | Default | Meaning |
|---|---|---|
| `case` | `42` | map ID |
| `group` | `clutter` | `furniture` clusters, `partitions`, scattered `clutter`, connected `rooms` |
| `seed` | `11` | learned coefficients 11, 22 or 33 |
| `baseline` | `b2` | baseline `b1` or `b2` |
| `fps` | `10` | video playback rate |
| `policy` | `assets/robot-coverage/policy.zip` | coefficients file |
| `output_dir` | `outputs/robot-coverage` | where results are written |

## How it works

**Environment.** The room is a 14 × 10 grid with the dock in the bottom-left corner. Moving one cell costs
one unit of battery, and each change of direction costs one more. The robot senses adjacent cells and the
cells just beyond them through open space. It does not know how many cells are reachable, or where the
obstacles outside its explored area are.

**Choosing a route.** The robot looks for the nearest unclean cells, travelling over floor it has already
cleaned. When several are equally near, the policy decides which one to visit. Before heading to a cell, the
robot must have enough battery left for a specific route back to the dock. When no valid choice remains, it
returns. This rule applies to every controller, so no robot is ever stranded.

**The two baselines.**

- **B1** sweeps in a zigzag and avoids turns.
- **B2** prefers the route with the fewest turns, then applies secondary criteria.

**The learned policy** describes each route with 17 features, multiplies them by 17 coefficients and picks
the highest sum. The cross-entropy method (CEM) finds the coefficients by sampling many sets, keeping the
best ones and sampling again around them.

## Results on 48 maps

```bash
python projects/robot-coverage/evaluate.py
```

This command writes `cases.csv`, `evaluation.json` and `results.md` to
`outputs/robot-coverage/evaluation/`.

| Controller | Mean ± SD (%) | Wins | Ties | Losses |
|---|---:|---:|---:|---:|
| b1 | 37.3305 ± 8.4375 | — | — | — |
| b2 | 37.0435 ± 8.0753 | — | — | — |
| s11 | 36.8274 ± 8.3003 | 14 | 11 | 23 |
| s22 | 38.0828 ± 8.6216 | 8 | 12 | 28 |
| s33 | 36.9508 ± 8.4006 | 13 | 11 | 24 |

| Scenario | b1 | b2 | s11 | s22 | s33 | Joint wins |
|---|---:|---:|---:|---:|---:|---:|
| furniture | 26.0197 | 27.3308 | 26.1000 | 27.2500 | 26.3139 | 1/12 |
| partitions | 41.6799 | 41.6830 | 43.3912 | 43.8861 | 41.8200 | 1/12 |
| clutter | 41.2745 | 38.1692 | 36.6134 | 39.9883 | 36.8101 | 0/12 |
| rooms | 40.3478 | 40.9913 | 41.2049 | 41.2068 | 42.8591 | 1/12 |

**Not passed.** All three seeds beat both baselines in 3/48 cases.

The metric is the percentage of reachable floor the robot **missed**, so lower is better. **s11**, **s22**
and **s33** are three independently learned sets of coefficients. SD is the sample standard deviation across
maps. Each case is compared with whichever baseline scored lower on it.

- Seed 22 has a worse mean than both baselines. The standard deviation of the three seed means is 0.692
  percentage points, more than the gap between the best seed and B2.
- All three seeds win together only on maps 90009, 90015 and 90016, below the threshold of 20 in the
  [protocol](PROTOCOL.md).
- All 240 runs return to the dock within budget.
- This scoring set is reused from the original pilot, so it is not independent evidence.

## Worst loss

In case 90011, seed 11 circles in the lower corner and then has to return the way it came. Of 116 cells it
cleans 59, while B1 cleans 84 and B2 cleans 78.

```bash
python projects/robot-coverage/run.py --case 90011 --group rooms --seed 11 --baseline b1 --output-dir outputs/robot-loss
```

## Retraining

```bash
python projects/robot-coverage/baselines.py
python projects/robot-coverage/train.py
python projects/robot-coverage/evaluate.py --policy outputs/robot-coverage/training/policy.zip --output-dir outputs/robot-retrained
python -m pytest projects/robot-coverage/checks.py
```

| Seed | Selected generation | Training and selection time |
|---|---:|---:|
| 11 | 20 | 8.19 s |
| 22 | 8 | 8.24 s |
| 33 | 8 | 8.20 s |

Measured on Windows with Python 3.12.10 and a busy Intel Core i5-14600K with one compute thread, excluding
baseline calibration. Retrained coefficients are saved separately, along with `training.json`. The [bundled
file](../../assets/robot-coverage/policy.zip) is just compressed JSON.

## Limitations

- When only one cell is nearest, the policy has nothing to choose. This limits how much it can learn.
- The battery reserve can send the robot home even though a farther area with fewer turns was still
  affordable.
- The grid map does not model wheel slip, inertia, sensor noise or recharging. Nothing has been tested on a
  real robot.
