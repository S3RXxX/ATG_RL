"""Experiment 05: three agents, distance-weighted network protocols (decision D10).

Unit triangle, |X_i| = |A_i| = 2. C_p2p = least cost of a fixed-schedule point-to-point
protocol (cost = number of bits, all edges have length 1); C_bc = the same with broadcast
bits of cost W = 1.5 allowed. Cut = min_sigma sum_v c_v log2 r_v (Prop. `prop:network`).
A. All 512 affine games over Z/2 (unique optimum; H/ln 2 = cut by the cut formula).
B. Random games (payoffs in {0, 1, 2}, at most 256 optimal selections).
Writes experiments/results/exp05a.csv, exp05b.csv.

Run: uv run python experiments/exp05_network_cost.py
"""

import csv
import math
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from atg_rl.marl.network import cut_bound, min_cut_bound, network_cost
from atg_rl.marl.three_agent import ThreeAgentGame

N_RANDOM, SEED, MAX_SEL, MAX_COST = 100, 0, 256, 6.0
LN2 = math.log(2)


def affine_game(A) -> ThreeAgentGame:
    g = np.indices((2, 2, 2))
    F = [np.broadcast_to(sum(A[i][j] * g[j] for j in range(3)) % 2, (2, 2, 2)) for i in range(3)]
    return ThreeAgentGame.from_functions(F, (2, 2, 2))


def r(v: float) -> float:
    return round(v, 6)


def main() -> None:
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)

    rows_a = []
    for bits in product((0, 1), repeat=9):
        g = affine_game(np.array(bits).reshape(3, 3))
        (s,) = list(g.selections())
        h = g.H(s) / LN2
        assert abs(h - cut_bound(g, s)) < 1e-9
        rows_a.append([*bits, r(h), r(network_cost(g)), r(network_cost(g, broadcast=True))])
    with open(out / "exp05a.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([*(f"A{i}{j}" for i in range(3) for j in range(3)), "H_bits", "C_p2p", "C_bc"])
        w.writerows(rows_a)
    print("A. affine games: (H bits = cut, C_p2p, C_bc) -> count")
    for k, c in sorted(Counter(tuple(x[9:]) for x in rows_a).items()):
        print(f"   {k}: {c}")
    print(
        f"   C_p2p = H in {sum(x[9] == x[10] for x in rows_a)}/512; "
        f"C_bc = H in {sum(x[9] == x[11] for x in rows_a)}/512"
    )
    assert all(x[9] <= x[11] + 1e-9 <= x[10] + 2e-9 for x in rows_a)

    rng = np.random.default_rng(SEED)
    rows_b, skipped = [], 0
    while len(rows_b) < N_RANDOM:
        g = ThreeAgentGame.random((2, 2, 2), (2, 2, 2), rng)
        if g.n_selections() > MAX_SEL:
            skipped += 1
            continue
        lo = min(g.h_bounds(s, unit=False, sharp=False).lower for s in g.selections()) / LN2
        rows_b.append(
            [
                g.n_selections(),
                r(lo),
                r(min_cut_bound(g)),
                r(network_cost(g, max_cost=MAX_COST)),
                r(network_cost(g, broadcast=True, max_cost=MAX_COST)),
                g.communication_complexity(),
            ]
        )
    with open(out / "exp05b.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n_selections", "min_H_lower_bits", "cut", "C_p2p", "C_bc", "D_bb"])
        w.writerows(rows_b)
    print(f"B. {len(rows_b)} random games ({skipped} skipped: > {MAX_SEL} selections)")
    for k, c in sorted(Counter(tuple(x[2:5]) for x in rows_b).items()):
        print(f"   (cut, C_p2p, C_bc) = {k}: {c}")
    print(
        f"   min H lower bound <= cut in {sum(x[1] <= x[2] + 1e-9 for x in rows_b)}/{len(rows_b)}"
    )
    assert all(x[1] <= x[2] + 1e-9 <= x[4] + 2e-9 for x in rows_b)


if __name__ == "__main__":
    main()
