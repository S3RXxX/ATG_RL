"""Experiment 03: two-agent common-payoff games, H/(l ln 2) = log2 min-rank vs exact D.

Random games with private inputs |X| = |Y| in {2, 3, 4}, |A1| = |A2| = 2, integer
payoffs in {0, 1, 2}. Writes experiments/results/exp03.csv and prints a summary.

Run: uv run python experiments/exp03_games_logrank_vs_cc.py
"""

import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np

from atg_rl.marl.matrix_games import CommonPayoffGame

N_PER_SIZE, SEED, MAX_SEL = 150, 0, 4096


def main() -> None:
    rng = np.random.default_rng(SEED)
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    rows, skipped = [], 0
    for n in (2, 3, 4):
        for _ in range(N_PER_SIZE):
            g = CommonPayoffGame.random(n, n, 2, 2, rng)
            if g.n_selections() > MAX_SEL:
                skipped += 1
                continue
            lr, _ = g.min_log_rank()
            rows.append([n, g.n_selections(), lr / math.log(2), g.communication_complexity()])
    with open(out / "exp03.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "n_selections", "log2_min_rank", "D"])
        w.writerows(rows)
    print(f"{len(rows)} games ({skipped} skipped: > {MAX_SEL} optimal selections)")
    for n in (2, 3, 4):
        sub = [r for r in rows if r[0] == n]
        gaps = [r[3] - r[2] for r in sub]
        tight = sum(abs(gp) < 1e-9 for gp in gaps)
        dist = dict(sorted(Counter(r[3] for r in sub).items()))
        print(
            f"n={n}: {len(sub)} games; D distribution {dist}; "
            f"log2 rank = D in {tight}; max gap {max(gaps):.3f} bits"
        )
    assert all(r[2] <= r[3] + 1e-9 for r in rows)


if __name__ == "__main__":
    main()
