"""Experiment 04: three agents on the unit triangle (decision D8).

A. All 512 affine games over Z/2 (a_i = sum_j A[i, j] x_j, unique optimum): exact H from
   the cut formula versus exact blackboard complexity D.
B. Random games, |X_i| = |A_i| = 2, payoffs in {0, 1, 2}, at most 512 optimal selections:
   min over selections of the lower and of the upper bound of Prop. `prop:three-agent`
   versus D.
Values in bits (H / ln 2). Writes experiments/results/exp04a.csv, exp04b.csv.

Run: uv run python experiments/exp04_three_agents_triangle.py
"""

import csv
import math
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from atg_rl.geometry import mean_width
from atg_rl.marl.three_agent import ThreeAgentGame
from atg_rl.rl.tabular import UNIT_TRIANGLE

N_RANDOM, SEED, MAX_SEL = 200, 0, 512
LN2 = math.log(2)
W = mean_width(UNIT_TRIANGLE)


def affine_game(A) -> ThreeAgentGame:
    grid = np.indices((2, 2, 2))
    F = [np.broadcast_to(sum(A[i][j] * grid[j] for j in range(3)) % 2, (2, 2, 2)) for i in range(3)]
    return ThreeAgentGame.from_functions(F, (2, 2, 2))


def main() -> None:
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)

    rows_a = []
    for bits in product((0, 1), repeat=9):
        A = np.array(bits).reshape(3, 3)
        g = affine_game(A)
        (s,) = list(g.selections())
        rows_a.append([*bits, g.H(s) / LN2, g.communication_complexity(), *g.flattening_ranks(s)])
    with open(out / "exp04a.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [*(f"A{i}{j}" for i in range(3) for j in range(3)), "H_bits", "D", "r0", "r1", "r2"]
        )
        w.writerows(rows_a)
    pairs = Counter((round(r[9], 6), r[10]) for r in rows_a)
    print("A. affine games: (H bits, D) -> count")
    for (h, d), c in sorted(pairs.items()):
        print(f"   H = {h:.3f}, D = {d}: {c}   (W*D = {W * d:.2f})")
    assert all(r[9] <= W * r[10] + 1e-9 for r in rows_a)

    rng = np.random.default_rng(SEED)
    rows_b, skipped = [], 0
    while len(rows_b) < N_RANDOM:
        g = ThreeAgentGame.random((2, 2, 2), (2, 2, 2), rng)
        if g.n_selections() > MAX_SEL:
            skipped += 1
            continue
        lo = up = math.inf
        for s in g.selections():
            b = g.h_bounds(s, sharp=False)  # Prop. `prop:three-agent` only (exp07: sharp)
            lo, up = min(lo, b.lower), min(up, b.upper)
        rows_b.append([g.n_selections(), lo / LN2, up / LN2, g.communication_complexity()])
    with open(out / "exp04b.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n_selections", "min_lower_bits", "min_upper_bits", "D"])
        w.writerows(rows_b)
    print(f"B. {len(rows_b)} random games ({skipped} skipped: > {MAX_SEL} selections)")
    for d in sorted({r[3] for r in rows_b}):
        sub = [r for r in rows_b if r[3] == d]
        print(
            f"   D = {d}: {len(sub)} games; min lower in [{min(r[1] for r in sub):.3f}, "
            f"{max(r[1] for r in sub):.3f}]; min upper in [{min(r[2] for r in sub):.3f}, "
            f"{max(r[2] for r in sub):.3f}]; W*D = {W * d:.2f}"
        )
    assert all(r[1] <= W * r[3] + 1e-9 for r in rows_b)


if __name__ == "__main__":
    main()
