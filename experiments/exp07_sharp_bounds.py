"""Experiment 07: the sharp bounds of Prop. `prop:sharp-bounds` versus the earlier ones.

A. The 200 random MDPs of experiment 02 (same seed): bounds on H(T_f) before/after, and
   the cut value sum_v c_v log r_v.
B. The first 100 random three-agent games of experiment 04 (same seed): min over optimal
   selections of the lower and of the upper bound, before/after.
Unit triangle, natural logs. Writes experiments/results/exp07a.csv, exp07b.csv.

Run: uv run python experiments/exp07_sharp_bounds.py
"""

import csv
import math
from pathlib import Path

import numpy as np

from atg_rl.marl.three_agent import ThreeAgentGame
from atg_rl.rl.bounds import h_bounds
from atg_rl.rl.tabular import DeterministicMDP

N_MDPS, N_GAMES, MAX_SEL = 200, 100, 512


def cut_value(ranks) -> float:
    return 0.5 * sum(math.log(r) for r in ranks)


def main() -> None:
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)

    rng = np.random.default_rng(0)  # as in experiment 02
    rows_a = []
    for _ in range(N_MDPS):
        M = DeterministicMDP.random(5, 2, rng)
        rng.integers(0, 3, size=(5, 2))  # rewards drawn in experiment 02
        old, new = h_bounds(M, sharp=False), h_bounds(M)
        fr = M.flattening_ranks()
        rows_a.append([old.lower, old.upper, new.lower, new.upper, cut_value(fr.values())])
    with open(out / "exp07a.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["old_lower", "old_upper", "new_lower", "new_upper", "cut"])
        w.writerows(rows_a)
    A = np.array(rows_a)
    gap_old, gap_new = A[:, 1] - A[:, 0], A[:, 3] - A[:, 2]
    print(f"A. {N_MDPS} MDPs 5x2")
    print(
        f"   mean gap {gap_old.mean():.3f} -> {gap_new.mean():.3f}; "
        f"median relative gap {np.median(gap_old / A[:, 1]):.3f} -> "
        f"{np.median(gap_new / A[:, 3]):.3f}"
    )
    print(
        f"   lower improved {np.sum(A[:, 2] > A[:, 0] + 1e-9)}, upper improved "
        f"{np.sum(A[:, 3] < A[:, 1] - 1e-9)}, exact {np.sum(gap_new < 1e-9)}"
    )
    print(
        f"   upper < cut in {np.sum(A[:, 3] < A[:, 4] - 1e-9)}; lower > cut in "
        f"{np.sum(A[:, 2] > A[:, 4] + 1e-9)}"
    )
    assert np.all(A[:, 2] >= A[:, 0] - 1e-9) and np.all(A[:, 3] <= A[:, 1] + 1e-9)
    assert np.all(A[:, 2] <= A[:, 4] + 1e-9)  # Prop. `prop:sharp-bounds` (5)

    rng = np.random.default_rng(0)  # as in experiment 04, part B
    rows_b = []
    while len(rows_b) < N_GAMES:
        g = ThreeAgentGame.random((2, 2, 2), (2, 2, 2), rng)
        if g.n_selections() > MAX_SEL:
            continue
        lo_o = up_o = lo_n = up_n = cut = math.inf
        n_exact = 0
        for s in g.selections():
            bo, bn = g.h_bounds(s, sharp=False), g.h_bounds(s)
            lo_o, up_o = min(lo_o, bo.lower), min(up_o, bo.upper)
            lo_n, up_n = min(lo_n, bn.lower), min(up_n, bn.upper)
            cut = min(cut, cut_value(g.flattening_ranks(s)))
            n_exact += bn.gap < 1e-9
        rows_b.append([lo_o, up_o, lo_n, up_n, cut, n_exact, g.n_selections()])
    with open(out / "exp07b.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "min_old_lower",
                "min_old_upper",
                "min_new_lower",
                "min_new_upper",
                "min_cut",
                "n_exact_selections",
                "n_selections",
            ]
        )
        w.writerows(rows_b)
    B = np.array(rows_b)
    print(f"B. {N_GAMES} three-agent games")
    print(
        f"   mean gap of min-bounds {np.mean(B[:, 1] - B[:, 0]):.3f} -> "
        f"{np.mean(B[:, 3] - B[:, 2]):.3f}"
    )
    print(
        f"   min lower improved {np.sum(B[:, 2] > B[:, 0] + 1e-9)}, min upper improved "
        f"{np.sum(B[:, 3] < B[:, 1] - 1e-9)}"
    )
    print(f"   selections with exact H: {int(B[:, 5].sum())} of {int(B[:, 6].sum())}")
    print(f"   games where min upper < min cut: {np.sum(B[:, 3] < B[:, 4] - 1e-9)}")


if __name__ == "__main__":
    main()
