# CFR poker solver

A C++20 solver that learns unexploitable poker strategies by playing against itself, using counterfactual regret minimization (CFR). It has no dependencies.

![Exploitability against work for four CFR variants](convergence.png)

**Exploitability** is what a perfect opponent would win from the strategy per hand. Zero is a Nash equilibrium. After visiting about 7 million tree nodes in Leduc poker:

| Variant | Exploitability (chips per hand) |
|---|---:|
| Sampled (external-sampling MCCFR) | 0.0357 |
| Vanilla CFR | 0.0072 |
| CFR+ | 0.00008 |
| DCFR | 0.00004 |

## Run it

```sh
cmake -S . -B build && cmake --build build
./build/test_solver
./build/cfr solve --game kuhn --iters 10000    # small enough to check by hand
./build/cfr play --iters 1000                  # play Leduc against the solution
./build/cfr bench --ranks 13 --raises 3 --iters 100 --threads 8
./build/cfr converge --iters 2000 > results.csv && python plot.py
```

## How it works

1. `games.cpp` expands the game into a flat tree. Kuhn has 12 information sets (situations a player can tell apart) and Leduc has 288.
2. `solver.cpp` walks the tree and records, for each situation, how much better each action would have done than the current strategy. That is the regret.
3. The next strategy plays actions in proportion to their positive regret. The *average* of all strategies converges to equilibrium.
4. The best-response code measures how far away it still is.

## Decisions worth knowing

- **The solver knows no poker.** It only sees a tree, so adding a game means writing one function in `games.cpp`.
- **Suits are merged.** They never matter in Leduc, so deals are grouped by rank and weighted. This shrinks the tree without changing the answer.
- **Any thread count gives bit-identical results.** An earlier version gave each thread its own totals, and results drifted between runs, because floating-point sums depend on order and CFR+ amplifies tiny differences near zero. Work is now split into fixed chunks that merge in a fixed order.
- **The best response picks one action per information set.** Picking per tree node would let it see hidden cards and overstate exploitability.

## How it is checked

- Kuhn's value is −1/18, and its known equilibrium family holds: the first player bets a king three times as often as a jack.
- Leduc's value comes out at −0.0856, the published figure.
- The threaded code passes ThreadSanitizer.

## Limits

It stores the whole tree, so it cannot scale to Texas Hold'em. That would need card abstraction and subgame solving. Sampled CFR looks worst here because Leduc is tiny. Its advantage appears in games too big to walk in full.

## References

- Zinkevich et al., *Regret Minimization in Games with Incomplete Information* (2007)
- Lanctot et al., *Monte Carlo Sampling for Regret Minimization in Extensive Games* (2009)
- Tammelin, *Solving Large Imperfect Information Games Using CFR+* (2014)
- Brown and Sandholm, *Solving Imperfect-Information Games via Discounted Regret Minimization* (2019)
