<sub>[Simforge](../../README.md) › Operations and service</sub>

# Bakery inventory

How many trays should a bakery order to cover tomorrow's demand without throwing away expired bread? Two
counters face the same customers for eight weeks. The left one orders with learned coefficients, the right
one follows a conventional rule.

<p align="center"><img src="../../assets/inventory-control/demo.gif" alt="Two bakery counters on the same selling day. Each icon is one tray, sorted by days of shelf life left. Below are the total cost and cost per day of each counter"></p>

| Metric over 48 schedules | Three trained seeds | Best baseline | Joint wins | Verdict |
|---|---|---|---|---|
| Cost per day | 17.467 to 17.483 units | 17.476 units (B2) | 14/48, needs 20 | **not passed** |

**Pipeline:** check the stock and promotion calendar in the evening → order 0 to 55 trays for the morning →
sell the trays closest to expiry first → discard expired trays → settle the day's costs.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Results](#results-on-48-schedules) · [Where the savings come from](#where-the-savings-come-from) · [Worst loss](#worst-loss) · [Retraining](#retraining) · [Limitations](#limitations)

## Quickstart

From the repository root, after [installing the project](../../README.md#quickstart):

```bash
python projects/inventory-control/run.py
```

The command uses the bundled weights and writes to `outputs/inventory-control/`:

| File | Content |
|---|---|
| `comparison.mp4` | 56 selling days at both counters, 33.5 seconds long |
| `summary.json` | the scenario and the metrics of both controllers |
| `summary.csv` | cost per day, demand, trays ordered, unserved and discarded, and fill rate |

Output for schedule 42 in the promotion scenario:

```
s11 cost=22.127 | demand=1160 | lost=2 | waste=0 | fill_pct=99.828
b2 cost=22.131 | demand=1160 | lost=1 | waste=2 | fill_pct=99.914
```

The two are nearly equal. CEM runs short by two trays and discards none, while B2 runs short by one and
discards two. This run took 4.09 seconds on a busy CPU.

In the video, each bread icon is one tray. The three shelves group trays by days of shelf life left. A
hollow outline is a tray that was sold and a red X is a tray that was discarded. The frames show the order
in which stock leaves during the day, not the times customers arrive.

To try another schedule:

```bash
python projects/inventory-control/run.py --case 45 --group weekend --seed 33 --baseline b1
```

## Interactive app

```bash
python projects/inventory-control/app.py
```

Open the printed address, choose a scenario, case ID, seed and baseline, then select **Run simulation**.
The page shows the video, a comparison table and CSV and JSON downloads. Each run gets its own folder in
`outputs/inventory-control/app/`.

## Configuration

Defaults live in [config.yaml](config.yaml). Every key has a command-line flag of the same name, except
that `output_dir` is written `--output-dir`.

| Key | Default | Meaning |
|---|---|---|
| `case` | `42` | demand schedule ID |
| `group` | `promotion` | `steady` demand, `weekend` peaks, `promotion` days, `level-shift` in demand partway through |
| `seed` | `11` | learned coefficients 11, 22 or 33 |
| `baseline` | `b2` | baseline `b1` or `b2` |
| `fps` | `12` | video playback rate |
| `policy` | `assets/inventory-control/policy.zip` | coefficients file |
| `output_dir` | `outputs/inventory-control` | where results are written |

## How it works

**Environment.** A tray can be sold for three days, including the day it is delivered. Trays closest to
expiry are sold first. After day 56 the shop closes and discards everything left.

| Item | Cost per tray |
|---|---:|
| Purchase | 1 |
| Holding for one night | 0.12 |
| Disposal, on top of the purchase price | 0.60 |
| Unserved demand | 6 |

**What the controller sees.** When ordering, every controller knows the day of the week, the promotion
calendar, the expected demand level, the days remaining and the number of trays by expiry date. Tomorrow's
actual demand is revealed only after the shop closes.

**The two baselines.**

- **B1** orders up to a target stock level set by the calendar, adjusted for recent demand.
- **B2** also accounts for the risk that older batches expire.

**The learned policy** uses 12 coefficients to compute a target stock level from the same information. The
cross-entropy method (CEM) finds them by sampling many sets, keeping the best ones and sampling again
around them.

## Results on 48 schedules

```bash
python projects/inventory-control/evaluate.py
```

This command regenerates the two tables below in `outputs/inventory-control/evaluation/results.md`.
`cases.csv` records every schedule, `evaluation.json` lists each seed's losses and `ledger.csv` holds the
tray-by-tray reconciliation.

| Controller | Mean ± SD (cost units/day) | Wins | Ties | Losses |
|---|---:|---:|---:|---:|
| b1 | 17.5201 ± 4.2602 | — | — | — |
| b2 | 17.4760 ± 4.2203 | — | — | — |
| s11 | 17.4667 ± 4.2119 | 23 | 0 | 25 |
| s22 | 17.4826 ± 4.2477 | 24 | 0 | 24 |
| s33 | 17.4708 ± 4.2193 | 27 | 0 | 21 |

| Scenario | b1 | b2 | s11 | s22 | s33 | Joint wins |
|---|---:|---:|---:|---:|---:|---:|
| steady | 14.6773 | 14.6388 | 14.6694 | 14.6479 | 14.7012 | 3/12 |
| weekend | 17.3064 | 17.2481 | 17.2033 | 17.2610 | 17.2129 | 5/12 |
| promotion | 19.9499 | 19.8774 | 19.8672 | 19.8979 | 19.8864 | 4/12 |
| level-shift | 18.1467 | 18.1398 | 18.1269 | 18.1238 | 18.0829 | 2/12 |

**Not passed.** All three seeds beat both baselines in 14/48 cases.

Lower is better. **s11**, **s22** and **s33** are three independently learned sets of coefficients. SD is
the sample standard deviation across schedules. Wins, ties and losses are counted against the cheaper
baseline on each schedule.

The differences between controllers are very small. Seed 22 costs more than B2 on average, and 14 joint
wins fall below the threshold of 20 in the [scoring protocol](PROTOCOL.md). The standard deviation of the
three seed means is 0.00827 units per day. All five controllers serve more than 95% of demand on average
and more than 90% on every schedule.

These schedules are reused from the original experiment to check that the code was ported correctly, so they
are not independent evidence.

## Where the savings come from

Every controller faces a total demand of 42,663 trays. The cost column runs through day 55, before the shop
closes, averaged over schedules. The other columns are total trays over the 48 schedules.

| Controller | Cost through day 55 | Expired | Discarded at closing | Unserved, whole period | Unserved on day 56 |
|---|---:|---:|---:|---:|---:|
| B1 | 958.428 | 52 | 299 | 217 | 13 |
| B2 | 957.437 | 67 | 266 | 171 | 18 |
| Seed 11 | 957.536 | 67 | 213 | 189 | 33 |
| Seed 22 | 959.845 | 56 | 228 | 214 | 26 |
| Seed 33 | 959.618 | 65 | 200 | 196 | 33 |

**The advantage lies in the final day.** Through day 55, all three seeds cost more than B2. Seeds 11 and 33
become cheaper than B2 only after closing on day 56. Seed 11 and B2 both let 67 trays expire naturally. The
53 fewer trays that seed 11 discards are bread that was still fresh when the shop shut down.

`python projects/inventory-control/audit.py` reconciles these figures after scoring.

## Worst loss

CEM loses by the widest margin on schedule 90014. The final day alone accounts for 19 of the 21.68 units
that separate the two over the whole period.

| Day 56, demand of 40 trays | Left from the day before | Delivered | Unserved |
|---|---:|---:|---:|
| CEM seed 11 | 4 | 28 | 8 |
| B1 | 3 | 33 | 4 |

```bash
python projects/inventory-control/run.py --case 90014 --group promotion --seed 11 --baseline b1 --output-dir outputs/inventory-control/loss
```

## Retraining

```bash
python projects/inventory-control/baselines.py
python projects/inventory-control/train.py
python projects/inventory-control/evaluate.py --policy outputs/inventory-control/training/policy.zip --output-dir outputs/inventory-control/retrained
```

B1 and B2 are searched over 255 and 816 configurations, respectively. The training command rechecks both
baselines itself. Each seed runs 36 CEM iterations with 40 candidates on 64 schedules each, then picks one
of nine checkpoints on 192 separate schedules.

| Seed | Training and selection time |
|---|---:|
| 11 | 0.772 s |
| 22 | 0.776 s |
| 33 | 0.794 s |

Measured on Windows with Python 3.12.10, NumPy 2.5.5 and a busy Intel Core i5-14600K, excluding baseline
calibration, scoring and video export. `training.json` stores the timings of each run. Retrained
coefficients are saved separately from the [bundled file](../../assets/inventory-control/policy.zip), which
is just compressed JSON.

## Limitations

- Demand is synthetic and the costs are assumptions.
- The shop knows its closing date in advance. A bakery that stays open has no final-day advantage like the
  one above.
- After closing, the shop learns how many customers it could not serve. Real shops usually lack that data.
- Testing for a long-term benefit needs a new experiment with an unannounced end date and a value for bread
  that can still be sold.
