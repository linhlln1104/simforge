<sub>[Simforge](../../README.md) › Operations and service</sub>

# Queue autoscaling

A sudden burst of requests makes a queue grow quickly, but every extra worker needs 30 seconds to start
before it can help. How many workers should run, and when, to pay as little as possible while keeping
latency within limits?

<p align="center"><img src="../../assets/queue-autoscaling/demo.gif" alt="A chart of the shared request traffic at the top. Below it, two controllers with their active workers, queue length and the age of the oldest waiting request"></p>

| Metric over 48 traces | Three trained seeds | Best baseline | Joint wins | Verdict |
|---|---|---|---|---|
| Paid worker-seconds per case | 9,512.5 to 9,610 | 9,450 (B2) | 0/48, needs 20 | **not passed** |

**Pipeline:** requests join the queue → every 15 seconds, the controller chooses the number of workers →
new workers spend 30 paid seconds starting → ready workers serve requests in arrival order.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Results](#results-on-48-traffic-traces) · [Worst loss](#worst-loss) · [Retraining](#retraining) · [Limitations](#limitations)

## Quickstart

From the repository root, after [installing the project](../../README.md#quickstart):

```bash
python projects/queue-autoscaling/run.py
```

The command uses the bundled weights and writes to `outputs/queue-autoscaling/`:

| File | Content |
|---|---|
| `comparison.mp4` | both controllers on the same traffic trace, 15 simulated seconds per step |
| `summary.json` | the scenario and the metrics of both controllers |
| `summary.csv` | worker-seconds, requests, P95, late requests and whether a limit was violated |

Output for case 42, a flash crowd:

```
s11 cost=9840 | n=2969 | p95=54 | late_pct=0 | violation=0
b2 cost=9750 | n=2969 | p95=57 | late_pct=0 | violation=0
```

CEM spends 90 more worker-seconds to respond slightly faster. This run took 2.81 seconds on Windows with a
busy CPU.

In the video, the chart at the top is the shared incoming traffic, and both columns use the same scales.
Green cells are ready workers and amber cells are workers still starting. The last two seconds hold the
final result. **Pass** and **Miss** show whether that case stayed within both service limits.

## Interactive app

```bash
python projects/queue-autoscaling/app.py
```

Open the printed address, choose a scenario, case ID, seed and baseline, then select **Run simulation**.
The page shows the video, a comparison table and CSV and JSON downloads. Each run gets its own folder in
`outputs/queue-autoscaling/app/`.

## Configuration

Defaults live in [config.yaml](config.yaml). Every key has a command-line flag of the same name, except
that `output_dir` is written `--output-dir`.

| Key | Default | Meaning |
|---|---|---|
| `case` | `42` | traffic trace ID |
| `group` | `flash` | `steady` traffic, `peak` one smooth peak, `flash` a sudden surge, `double` two peaks |
| `seed` | `11` | learned coefficients 11, 22 or 33 |
| `baseline` | `b2` | baseline `b1` or `b2` |
| `fps` | `10` | video playback rate |
| `policy` | `assets/queue-autoscaling/policy.zip` | coefficients file |
| `output_dir` | `outputs/queue-autoscaling` | where results are written |

## How it works

**Environment.** Requests arrive for 20 minutes, then the simulation runs until the queue is empty. A worker
serves one request in three seconds. Each case starts with eight workers and may use from 1 to 32. Workers
that are starting are already paid for and cannot be cancelled.

**Service limits.** P95 is the time within which at least 95% of requests finish, including the three
seconds of service. Every case must keep P95 at or below 60 seconds, with at most 1% of requests over 90
seconds.

**What the controller sees.** Every 15 seconds it receives the number of ready and starting workers, the
work just completed, the number of waiting requests, the arrival rate and the age of the oldest request.
Neither side sees future traffic.

**The two baselines.**

- **B1** keeps worker utilization around 70%.
- **B2** provides one worker for every 30 waiting requests, plus a reserve based on the arrival rate.

Both hold the highest recommendation of the last few periods so they do not shut workers down too early.

**The learned policy** is a linear function with eight coefficients over the same signals, rounded up to a
number of workers. The cross-entropy method (CEM) finds the coefficients by sampling many sets, keeping the
best ones and sampling again around them.

## Results on 48 traffic traces

```bash
python projects/queue-autoscaling/evaluate.py
```

This command writes `cases.csv`, `evaluation.json` and `results.md` to
`outputs/queue-autoscaling/evaluation/`. The JSON file lists each seed's losses under
`methods.<seed>.losses`.

| Controller | Mean ± SD (worker-seconds) | Wins | Ties | Losses |
|---|---:|---:|---:|---:|
| b1 | 14813.1250 ± 3307.6666 | — | — | — |
| b2 | 9450.0000 ± 2263.4513 | — | — | — |
| s11 | 9512.5000 ± 2254.3603 | 7 | 2 | 39 |
| s22 | 9610.0000 ± 2259.2349 | 1 | 0 | 47 |
| s33 | 9576.8750 ± 2271.1199 | 3 | 0 | 45 |

| Scenario | b1 | b2 | s11 | s22 | s33 | Joint wins |
|---|---:|---:|---:|---:|---:|---:|
| steady | 11158.7500 | 6890.0000 | 6928.7500 | 7028.7500 | 6993.7500 | 0/12 |
| peak | 18592.5000 | 11982.5000 | 12005.0000 | 12086.2500 | 12107.5000 | 0/12 |
| flash | 13560.0000 | 8747.5000 | 8843.7500 | 8956.2500 | 8876.2500 | 0/12 |
| double | 15941.2500 | 10180.0000 | 10272.5000 | 10368.7500 | 10330.0000 | 0/12 |

**Not passed.** All three seeds beat both baselines in 0/48 cases.

Lower is better. **s11**, **s22** and **s33** are three independently learned sets of coefficients. SD is
the sample standard deviation across traces. Wins, ties and losses are counted against the cheaper baseline
in each case.

**B2 clearly wins on cost.** All three seeds cost more than B2 in all four traffic scenarios. In return,
they respond faster than B2 on mean P95:

| Controller | Mean P95 | Highest P95 | Cases in violation |
|---|---:|---:|---:|
| b1 · Utilization target | 16.31 s | 69 s | 2 |
| b2 · Backlog per worker | 51.56 s | 57 s | 0 |
| s11 | 47.50 s | 60 s | 0 |
| s22 | 47.19 s | 57 s | 0 |
| s33 | 43.81 s | 57 s | 0 |

B1 exceeds the P95 limit in cases 90018 and 90046. No request takes longer than 90 seconds. Every
controller serves all 139,977 requests. The sample standard deviation of the three CEM means is 49.58
worker-seconds.

## Worst loss

CEM loses to B2 on cost by the widest margin in case 90027. Both complete 2,905 requests.

| | Worker-seconds | P95 | Peak queue |
|---|---:|---:|---:|
| CEM seed 22 | 9,870 | 48 s | 254 requests |
| B2 | 9,540 | 54 s | 269 requests |

```bash
python projects/queue-autoscaling/run.py --case 90027 --group double --seed 22 --baseline b2 --output-dir outputs/queue-autoscaling/loss
```

## Retraining

```bash
python projects/queue-autoscaling/train.py
python projects/queue-autoscaling/evaluate.py --policy outputs/queue-autoscaling/training/policy.zip --output-dir outputs/queue-autoscaling/retrained
```

`train.py` saves the new coefficients and `training.json` to `outputs/queue-autoscaling/training/`, separate
from the [bundled file](../../assets/queue-autoscaling/policy.zip). To run only the calibration of the two
baselines, use `python projects/queue-autoscaling/baselines.py`. The [protocol](PROTOCOL.md) documents the
trace splits, the scoring and the model selection.

| Seed | Selected generation | Training and selection time |
|---|---:|---:|
| 11 | 16 | 3.133 s |
| 22 | 17 | 2.887 s |
| 33 | 14 | 3.243 s |

Measured on Windows with Python 3.12 and a busy Intel Core i5-14600K with one compute thread, excluding
baseline calibration, final scoring and video export. Retraining reproduced the original pilot's
coefficients and its entire scorecard exactly.

## Limitations

- This is a simulation with synthetic data and no real infrastructure. It is not evidence of savings on a
  production system.
- All workers are identical, every request takes three seconds and the price per worker is fixed.
- The 48 scoring traces are reused from the earlier pilot, so this is a reproduction rather than an
  independent test.
- Changing the startup time or adding request types calls for a newly locked protocol and new traces.
