<sub>[Simforge](../../README.md) › Robotics and energy</sub>

# EV charging

Four charging bays share a limited power supply. Every 5 minutes, the site must decide how much power each
vehicle gets, so that as little energy as possible is still missing when vehicles leave.

<p align="center"><img src="../../assets/ev-charging/demo.gif" alt="Two four-bay charging sites with the same vehicle arrivals. Each row is one vehicle with the energy received, its current power and the time left. Below are the vehicles fully charged and the total shortfall"></p>

| Metric over 48 cases | Three trained seeds | Best baseline | Joint wins | Verdict |
|---|---|---|---|---|
| Shortfall per case | 30.78 to 30.79 kWh | 30.91 kWh (B2) | 10/48, needs 20 | **not passed** |

**Pipeline:** a vehicle plugs in and declares its departure → every 5 minutes, the policy scores each 3 kW
block → the highest-scoring blocks are supplied within the power limit → any missing energy is counted when
the vehicle leaves.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Results](#results-on-48-cases) · [Why 20 wins are out of reach](#why-20-wins-are-out-of-reach) · [A tie](#a-tie) · [Retraining](#retraining) · [Limitations](#limitations)

## Quickstart

From the repository root, after [installing the project](../../README.md#quickstart):

```bash
python projects/ev-charging/run.py
```

The command uses the bundled weights and writes to `outputs/ev-charging/`:

| File | Content |
|---|---|
| `comparison.mp4` | both allocations for the same arrivals, half a second of video per 5-minute step |
| `summary.json` | the scenario and the metrics of both controllers |
| `summary.csv` | vehicles, energy requested, shortfall, requests met, largest single shortfall and cost |

Output for case 42, with derating partway through the session:

```
s11 shortfall=33.75 | met=1 | n=22 | worst=3.25 | cost=28.24
b2 shortfall=33.75 | met=5 | n=22 | worst=3.75 | cost=28.24
```

The 22 vehicles request 164.75 kWh, and both controllers fall 33.75 kWh short. They share the shortfall
differently. CEM fully charges only one vehicle but leaves none more than 3.25 kWh short, while B2 fully
charges five. This run took 3.14 seconds, including Python startup and video export.

In the video, the horizontal bar is the share of the request already met, and the small cells are the 3 kW
blocks supplied in that step. Shortfall is added only when a vehicle leaves. Both charts share one scale.

## Interactive app

```bash
python projects/ev-charging/app.py
```

Open the printed address, choose a scenario, case ID, seed and baseline, then select **Run simulation**.
The page shows the video, a comparison table and CSV and JSON downloads. Each run gets its own folder in
`outputs/ev-charging/app/`.

## Configuration

Defaults live in [config.yaml](config.yaml). Every key has a command-line flag of the same name, except
that `output_dir` is written `--output-dir`.

| Key | Default | Meaning |
|---|---|---|
| `case` | `42` | arrival schedule ID |
| `group` | `derating` | `steady` arrivals, `rush` hour, `derating` partway through the session, `mixed-priority` vehicles with different urgency |
| `seed` | `11` | learned coefficients 11, 22 or 33 |
| `baseline` | `b2` | baseline `b1` or `b2` |
| `fps` | `10` | video playback rate |
| `policy` | `assets/ev-charging/policy.zip` | coefficients file |
| `output_dir` | `outputs/ev-charging` | where results are written |

## How it works

**Environment.** A case lasts 72 steps of 5 minutes. Power is supplied in 3 kW blocks, each worth 0.25 kWh
per step. A vehicle can take at most two, three or four blocks. The total may not exceed the power available
to the site.

**What the controller sees.** It knows which vehicles are plugged in, how much each still needs, when each
will leave and how much power is available now. It does not know which vehicles are coming or how much power
the next step will have.

**The two baselines.**

- **B1** serves the earliest departure first (EDF).
- **B2** serves the vehicle with the least slack first (LLF). Slack is the time left minus the time needed
  to finish charging.

**The learned policy** uses 11 coefficients to score each block of power. The cross-entropy method (CEM)
finds them by sampling many sets, keeping the best ones and sampling again around them.

## Results on 48 cases

```bash
python projects/ev-charging/evaluate.py
```

This command writes to `outputs/ev-charging/evaluation/`: `cases.csv` for each case, `oracle.csv` for the
offline optimum, and `evaluation.json` and `results.md` for the summary.

| Controller | Mean ± SD (kWh/case) | Wins | Ties | Losses |
|---|---:|---:|---:|---:|
| b1 | 31.7865 ± 18.7683 | — | — | — |
| b2 | 30.9115 ± 19.2058 | — | — | — |
| s11 | 30.7812 ± 19.2660 | 11 | 37 | 0 |
| s22 | 30.7812 ± 19.2660 | 11 | 37 | 0 |
| s33 | 30.7865 ± 19.2609 | 10 | 38 | 0 |

| Scenario | b1 | b2 | s11 | s22 | s33 | Joint wins |
|---|---:|---:|---:|---:|---:|---:|
| steady | 4.5208 | 3.3542 | 3.1875 | 3.1875 | 3.1875 | 3/12 |
| rush | 48.0833 | 47.6875 | 47.6667 | 47.6667 | 47.6667 | 1/12 |
| derating | 30.3125 | 28.6042 | 28.2708 | 28.2708 | 28.2917 | 6/12 |
| mixed-priority | 44.2292 | 44.0000 | 44.0000 | 44.0000 | 44.0000 | 0/12 |

**Not passed.** All three seeds beat both baselines in 10/48 cases.

The metric is the total energy still missing when vehicles leave, so lower is better. **s11**, **s22** and
**s33** are three independently learned sets of coefficients. SD is the sample standard deviation across the
48 cases. Wins, ties and losses are counted against the better baseline in each case.

No seed loses a single case, but most are ties. The standard deviation of the three seed means is 0.0030
kWh. Judged by the number of vehicles fully charged, EDF is far better:

| Controller | Vehicles fully charged, mean per case |
|---|---:|
| B1 (EDF) | 51.74% |
| B2 (LLF) | 33.61% |
| Seed 11 | 33.37% |
| Seed 22 | 34.14% |
| Seed 33 | 33.53% |

## Why 20 wins are out of reach

Every controller serves the same 1,342 vehicles, which request 7,419 kWh in total. A [maximum-flow
audit](audit.py) computes the lowest possible shortfall when the whole schedule is known in advance:

- At least 41 cases must fall short however power is allocated. The minimum shortfall averages 30.7708 kWh
  over the 48 cases, very close to the score of all three seeds.
- In 37 cases, at least one baseline already reaches this minimum. Only 11 cases are left where beating both
  is possible.

Measured by total shortfall alone, the two simple rules have therefore almost solved this problem. The
repository keeps the pilot's original [criteria and scoring set](PROTOCOL.md) instead of lowering the bar.

## A tie

In case 90011, CEM seed 11 and EDF both fall 30.5 kWh short, exactly the minimum. They divide the power very
differently:

| | Fully charged | Largest single shortfall |
|---|---:|---:|
| CEM seed 11 | 2/37 | 1.75 kWh |
| B1 (EDF) | 18/37 | 4 kWh |

```bash
python projects/ev-charging/run.py --case 90011 --group mixed-priority --seed 11 --baseline b1 --output-dir outputs/ev-tie
```

## Retraining

```bash
python projects/ev-charging/train.py
python projects/ev-charging/evaluate.py --policy outputs/ev-charging/training/policy.zip --output-dir outputs/ev-retrained
python -m pytest projects/ev-charging/checks.py
```

Each seed runs 24 generations, then picks a checkpoint on 96 separate schedules.

| Seed | Training and selection time |
|---|---:|
| 11 | 1.81 s |
| 22 | 2.09 s |
| 33 | 2.16 s |

Measured on Windows with Python 3.12.10 and a busy Intel Core i5-14600K with one compute thread. Retrained
coefficients and timings are in `outputs/ev-charging/training/`. The [bundled
file](../../assets/ev-charging/policy.zip) is just compressed JSON.

## Limitations

- The simulation assumes vehicles leave on time. It has no queue outside the site, no energy losses and no
  drop in power as a battery fills up.
- Costs use an invented price.
- The scoring set is reused to check the port. Nothing has been tested on real arrivals or real chargers.
