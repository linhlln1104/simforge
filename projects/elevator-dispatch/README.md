<sub>[Simforge](../../README.md) › Operations and service</sub>

# Elevator dispatch

An eight-floor building has two elevator cars with six places each. When someone calls, should the
nearest car answer, or is a slower pickup worth it to keep everyone else from waiting longer?

<p align="center"><img src="../../assets/elevator-dispatch/demo.gif" alt="Two eight-floor buildings serving the same passenger schedule. The DQN dispatches on the left and rule B2 on the right. Below each building are the number of people waiting, passengers delivered and the average wait"></p>

| Metric over 48 schedules | Three trained seeds | Best baseline | Joint wins | Verdict |
|---|---|---|---|---|
| Mean wait | 14.07 to 14.38 s | 14.97 s (B2) | 16/48, needs 20 | **not passed** |

**Pipeline:** a passenger calls → the DQN or a rule scores both cars → the call is assigned to one car →
that car sweeps in its direction, picking up and dropping off passengers.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Results](#results-on-48-new-schedules) · [Worst loss](#worst-loss) · [Retraining](#retraining) · [Limitations](#limitations)

## Quickstart

From the repository root, after [installing the project](../../README.md#quickstart):

```bash
python projects/elevator-dispatch/run.py
```

The command uses the bundled weights and writes to `outputs/elevator-dispatch/`:

| File | Content |
|---|---|
| `comparison.mp4` | both controllers side by side, one simulated second per frame, 10× real time by default |
| `summary.json` | the scenario and the metrics of both controllers |
| `summary.csv` | passengers, mean wait, p95 wait, longest wait and journey time |

Output for schedule 42, with 114 passengers in mixed traffic:

```
s11: 114 riders | mean wait 16.333 s | p95 37 s | max 46 s
b2: 114 riders | mean wait 17.860 s | p95 42 s | max 54 s
```

This run took 5.02 seconds on Windows with a busy CPU. Schedule 42 was chosen in advance and is not part
of the scoring set.

In the video, the letter A or B next to a queue shows the assigned car. The small chart plots the number
of people waiting over the last 90 seconds. **Avg wait so far** is the total time waited divided by the
number of passengers who have appeared.

To try another schedule:

```bash
python projects/elevator-dispatch/run.py --group down --intensity 1.15 --seed 33 --baseline b1 --case 45
```

## Interactive app

```bash
python projects/elevator-dispatch/app.py
```

Open the printed address, choose a traffic pattern, intensity, schedule ID, seed and baseline, then
select **Run simulation**. The page shows the video, a comparison table and CSV and JSON downloads. Each
run gets its own folder in `outputs/elevator-dispatch/app/`.

## Configuration

Defaults live in [config.yaml](config.yaml). Every key has a command-line flag of the same name, except
that `output_dir` is written `--output-dir`.

| Key | Default | Meaning |
|---|---|---|
| `case` | `42` | passenger schedule ID |
| `group` | `mixed` | `up` mostly upward, `down` mostly downward, `mixed` both, `reversal` switches from up to down after 4 minutes |
| `intensity` | `1.0` | traffic relative to the base rate, from 0.5 to 1.3 |
| `seed` | `11` | trained weights 11, 22 or 33 |
| `baseline` | `b2` | baseline `b1` or `b2` |
| `fps` | `10` | video playback rate |
| `policy` | `assets/elevator-dispatch/policy.zip` | weights file |
| `output_dir` | `outputs/elevator-dispatch` | where results are written |

## How it works

**Environment.** Passengers arrive for 480 seconds, and the simulation runs until the last one reaches
their floor. Travelling one floor takes two seconds and each stop takes four. A car keeps sweeping in its
current direction and reverses only when no work is left ahead. Every controller shares these movement
rules. They differ only in how they assign calls.

**What the controller sees.** Passengers on the same floor going the same way share one call button.
Destinations become known only once passengers board. If a car is full, those left behind are dispatched
again one second later and keep their original arrival time.

**The two baselines.**

- **B1** estimates the pickup time and adds 1.5 seconds for each person already on board.
- **B2** takes the pickup time and adds 1.5 times the extra waiting and 0.1 times the extra riding it
  causes other passengers.

The rules assume a new passenger travels 1.0 and 0.75 of the remaining distance in the call direction,
respectively. `python projects/elevator-dispatch/baselines.py` repeats the search over 20 and 48
configurations on schedules 100–111, then picks among the six best candidates on schedules 120–147.

**The trained network.** The [observation](observations.py) has 28 features per car, including load,
direction, a route forecast, the age of the new call, and the longest and mean waits of the people already
assigned to that car. The network scores both car orderings with the same weights, through two ReLU hidden
layers of 48 and 32 units. Its output is added to a precomputed forecast score, so the network only learns
a correction.

**Reconciliation.** The environment compares the number of people waiting, summed over every second, with
the sum of individual waiting times. The two must be equal.

## Results on 48 new schedules

**Not passed.** Every seed has a lower mean than both baselines. However, all three seeds win together on
only 16 schedules, below the threshold of 20 in the [locked protocol](PROTOCOL.md). Every controller
delivers all 4,792 passengers.

```bash
python projects/elevator-dispatch/evaluate.py --replay-worst
```

This command regenerates the two tables below in `outputs/elevator-dispatch/evaluation/results.md`.
`cases.csv` records every schedule. `evaluation.json` lists each seed's losses and the joint wins. Leave
out `--replay-worst` if you only need the numbers.

| Controller | Wait ± SD (s) | Mean p95 (s) | Max (s) | Journey (s) | W / T / L |
|---|---:|---:|---:|---:|---:|
| b1 | 16.504 ± 5.834 | 48.479 | 291 | 32.477 | — |
| b2 | 14.970 ± 4.980 | 37.479 | 134 | 30.967 | — |
| s11 | 14.168 ± 4.084 | 36.521 | 136 | 30.425 | 23 / 0 / 25 |
| s22 | 14.380 ± 4.246 | 37.167 | 144 | 30.605 | 25 / 1 / 22 |
| s33 | 14.074 ± 3.864 | 36.604 | 132 | 30.266 | 25 / 0 / 23 |

| Traffic | b1 | b2 | s11 | s22 | s33 | Joint |
|---|---:|---:|---:|---:|---:|---:|
| up | 13.085 | 12.226 | 12.444 | 12.554 | 12.261 | 1/12 |
| down | 19.289 | 14.523 | 13.961 | 13.920 | 14.062 | 6/12 |
| mixed | 17.283 | 15.812 | 15.630 | 16.258 | 15.249 | 2/12 |
| reversal | 16.360 | 17.320 | 14.638 | 14.788 | 14.724 | 7/12 |

Lower is better. **s11**, **s22** and **s33** are three independently trained networks.

| Column | Definition |
|---|---|
| Wait ± SD | time from arrival to boarding, averaged within each schedule and then equally over the 48 schedules, with the sample standard deviation across schedules |
| Mean p95 | mean of the 48 per-schedule 95th percentiles |
| Max | longest wait of any single passenger |
| Journey | time from the call to leaving the elevator |
| W / T / L | schedules won, tied and lost against the better baseline on each schedule, before rounding |
| Joint | schedules where all three seeds beat both baselines |

**Weak spots.** All three seeds beat B2 on down traffic, but all three trail it on up traffic. Seed 22 also
trails B2 on mixed traffic. The longest wait under seed 22 is 144 seconds, compared with 134 under B2. The
sample standard deviation of the three seed means is 0.157 seconds.

**How much does the network contribute?** With the trained part switched off, ranking by the precomputed
forecast score alone already gives a mean wait of 14.396 seconds. Training lowers it by a further 0.228,
0.016 and 0.322 seconds for the three seeds. Most of the improvement over B2 therefore comes from the
forecast score, not from the network.

## Worst loss

Seed 22 loses to B2 by the widest margin on schedule 91016. Both deliver all 129 passengers.

| | Mean wait | p95 | Waiting at 06:21 | Waiting at 06:32 |
|---|---:|---:|---:|---:|
| DQN seed 22 | 27.822 s | 63 s | 13 | 19 |
| B2 | 21.481 s | 47 s | 2 | 10 |

At 06:21, 11 of the 13 people waiting on the DQN side had called from the lobby. After the scoring command
above, the video is in `outputs/elevator-dispatch/evaluation/worst/comparison.mp4`. You can also replay it
with:

```bash
python projects/elevator-dispatch/run.py --case 91016 --group up --seed 22 --baseline b2 --output-dir outputs/loss
```

## Retraining

```bash
python -m pip install -e ".[train]"
python projects/elevator-dispatch/train.py
python projects/elevator-dispatch/evaluate.py --policy outputs/elevator-dispatch/training/policy.zip --output-dir outputs/retrained
```

The retrained model is saved separately from the [bundled weights](../../assets/elevator-dispatch/policy.zip).
Training also writes `training.json` with validation scores and timings.

| Seed | Training episodes | Selected checkpoint | Decisions | Training and selection time |
|---|---:|---:|---:|---:|
| 11 | 1,600 | 800 | 100,939 | 91.786 s |
| 22 | 1,600 | 1,400 | 101,608 | 94.290 s |
| 33 | 1,600 | 1,200 | 101,014 | 81.089 s |

Measured with Python 3.12.10, PyTorch 2.16.0 (CPU), NumPy 2.5.5 and Gymnasium 1.4.0 on Windows, on a busy
Intel Core i5-14600K with one compute thread. No GPU comparison has been made. Times exclude baseline
calibration, final scoring and video export.

- **Data.** Each seed samples schedules 12000–23999, balanced across the four traffic patterns. Every 200
  episodes it is measured on the 64 schedules 24000–24063, and the checkpoint with the lowest mean is kept.
- **Algorithm.** [Double DQN](../../core/train.py) picks the next action with the online network and values
  it with the target network, which is updated every 250 optimizer steps. The replay buffer holds 32,768
  steps, the batch size is 96 and the discount factor is 0.90.
- **Reward.** The base reward is minus the number of seconds passengers wait. Training adds the difference
  in forecast waiting cost between two states and divides by 24. Before discounting, the total still equals
  the base cost divided by 24.

## Limitations

- The simulation assumes the number of people waiting can be measured. It has no sensor error, no
  passengers giving up, no breakdowns, no acceleration and no boarding time that depends on group size.
- The scoring set 91000–91047 has 12 schedules per traffic pattern, all from one synthetic generator. No
  other building has been tested, so three seeds and four patterns say little about real-world performance.
- The earlier CEM pilot used schedules 90000–90047. Because the scoring set changed, the two rounds cannot
  be compared directly.
- A next attempt should let both cars serve one long lobby queue, give the baselines the same option and
  lock a new scoring set before training.
