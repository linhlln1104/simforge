# Robot coverage · Scoring protocol

The rules and scoring set of the CEM pilot are unchanged. Porting the code to this project adds no independent evidence.

- Maps are 14 × 10 with the dock in the bottom-left corner. Score only cells connected to the dock. The robot senses adjacent cells and the cells just beyond them through open cells. The controller knows neither the total number of reachable cells nor the obstacles outside its explored area.
- Run a breadth-first search over cleaned floor to the nearest unclean cells. Each policy ranks the candidates at equal distance. Moving one cell costs one unit. Every change of direction after the first step costs one more, including turning back.
- Each choice of target must leave enough battery for a route home over cleaned floor. If no valid candidate remains, follow the reserved route. The budget is 124. The robot must return to the dock without exceeding the budget or hitting a wall.
- b1 sweeps in a zigzag, with 12 configurations of axis, direction and turn cost. b2 prefers fewer turns, with 8 ranking configurations. Rank them on the 32 maps 1000–1031, then choose among the top four on the 64 maps 2000–2063.
- Each of the seeds 11, 22 and 33 runs 20 CEM generations. Each generation has 14 candidates on 12 maps, balanced across the four scenarios, from IDs 400–995. The four candidates with the highest coverage update the distribution. Save a checkpoint every four generations and choose the best on 2000–2063.
- Score exactly the 48 maps 90000–90047, 12 per scenario, with equal weight. Check that no scoring map duplicates a development map. All three seeds must miss less floor on average than both baselines, and must beat both together on at least 20 maps. Ties do not count as wins.
