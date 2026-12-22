# Queue autoscaling · Experimental protocol

This is a reproduction of an earlier CEM pilot. The trace generator, number of training generations, baselines, service conditions and the previously scored traces 90000–90047 are unchanged. The reproduced result is not an independent test on new data.

## Order of events

1. Each case starts with eight workers and may use from 1 to 32. Poisson request traffic lasts 1,200 seconds. In each three-second step, new requests join the back of the queue. Each active worker serves at most one request, in arrival order.
2. At the end of each 15-second interval, the controller receives the number of ready workers, the number starting, the requests served in the interval, the requests still waiting, the arrival rate per three-second step, its exponential moving average with factor 0.5, the change in rate between two intervals and the age of the oldest request. It never receives the trace ID or future data.
3. The policy proposes a target number of workers. New workers are billed from the next interval, and each needs two paid intervals to start. A startup cannot be cancelled. Removing ready workers takes effect in the next interval, but at least one worker always stays.
4. Bill every ready or starting worker for the full interval, including the first interval in which a new worker is active. After arrivals stop, continue until the queue is empty and no worker is starting. Check the number of completed requests, and reconcile the count of late requests with individual latencies.

## Baselines and learned policy

- **B1** divides the mean number of busy workers in the interval by the target utilization. **B2** divides the waiting requests by a per-worker target and adds a reserve based on the smoothed arrival rate. Both round up, hold the highest value within a recent window and obey the same scaling limits.
- [Calibrate the baselines](baselines.py) on the 48 traces 1200–1247. Search 72 configurations of B1 and 168 of B2. Prefer fewer violating cases, then fewer worker-seconds and finally a higher reward. The selected B1 uses 70% with a three-interval window. B2 uses 30 requests per worker, a reserve factor of 0.5 and a two-interval window.
- [CEM](train.py) learns the eight coefficients of a linear function, whose output is rounded up and clipped to the scaling limits. Three independent runs use seeds 11, 22 and 33. Each run has 18 generations of 18 candidates. All candidates in a generation share the same 12 traces from 3000–3319, three per scenario. The five best candidates update the distribution. Evaluate the center of each generation on the 32 traces 2000–2031, then select with the same order of preference as for the baselines.
- The reward for a case is minus the sum of the cost in thousands of worker-seconds, 100 points for a service violation, 500 times the excess of the share over 60 seconds above 0.025, and 2,000 times the excess of the share over 90 seconds above 0.003. The last two terms count only when positive. In scoring, report cost and service quality separately.

## Criteria

Score 12 traces per scenario from 90000–90047, with all five controllers paired on the same input. Average the total worker-seconds equally over traces. Each seed must be cheaper than both baselines on average over the scoring set, and on at least 20 traces all three seeds must be cheaper than both. Ties do not count as wins. Every learned policy must keep P95 at or below 60 seconds, with at most 1% of requests over 90 seconds, on every trace. Keep the whole trace even when a baseline exceeds a limit. Do not reselect parameters on this set.
