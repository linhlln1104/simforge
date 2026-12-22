# Bakery inventory · Scoring protocol

This version ports the original CEM experiment to Simforge. All parameters and scoring schedules are unchanged. The scores were already seen in the earlier pilot, so any change to the controller needs new scoring schedules.

## One run

- Start with an empty shop. Order 0–55 whole trays before each selling day, delivered at the start of that day. Shelf life is three days, including the delivery day. Sell the batch closest to expiry first. After day 56, discard everything left, even if it could still be sold, and leave no order undelivered.
- Every controller knows the day of the week, the promotion calendar, the expected demand level, the days remaining and the number of trays by expiry date. After each day, reveal the total demand, including the part the shop could not serve. Never provide the actual demand of the coming day when an order is placed.
- The primary score is the cost over 56 days divided by 56. Each tray purchased costs 1 unit. Holding a tray for one night costs 0.12. Discarding a tray costs an extra 0.60, and each unserved tray costs 6. The fill rate is the total number of trays sold divided by the total number requested.
- Reconcile by the expiry date of every tray. Trays received must equal trays sold plus trays discarded. Check expired trays separately from trays discarded because the simulation ended.

## Training and calibration

1. Search B1 over 255 configurations of the calendar-based stock target. Search B2 over 816 configurations that also cover expiry risk, forecast smoothing and the buffer held before closing day. Use only the 192 calibration schedules 20000 to 20191.
2. Repeat independently with seeds 11, 22 and 33. Each run has 36 CEM iterations. Each iteration draws 64 distinct schedules from one block of 100 consecutive schedules within 10000 to 13599. Generate 40 sets of coefficients from 20 antithetic noise pairs. Use the eight best candidates to update the mean and standard deviation of the coefficient distribution.
3. During training and selection, add a penalty to the mean cost: 60 times the shortfall below a mean fill rate of 0.95, plus 12 times the mean per-case shortfall below 0.90. Select on the calibration set among nine checkpoints, saved every four iterations. Report cost and service conditions separately in the final scoring.

## Final scoring

Use exactly the 48 schedules 90000 to 90047. Every controller faces the same demand on each schedule. There are 12 schedules for each of the four scenarios: steady demand, weekend peaks, promotions and a level shift partway through.

Each seed must have a lower mean cost than both baselines, with equal weight per schedule. On at least 20 schedules, all three seeds must beat both baselines before rounding. Ties do not count as wins. The fill rate must be at least 95% averaged equally over schedules, and at least 90% on every schedule.
