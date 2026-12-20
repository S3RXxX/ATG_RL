"""Experiment 01: H on deterministic MDPs vs flattening ranks (Phase 2, D1/D2/D5).

For every affine MDP f(s,a) = alpha s + beta a (mod n) with n <= N_MAX, m <= M_MAX,
compute the three flattening ranks and H under placements (a) and (b), and check
Corollary `cor:mdp-code`. For random deterministic MDPs, report how often f is affine
(only then is H determined).  Writes experiments/results/exp01.csv.

Run: uv run python experiments/exp01_codes_vs_ranks.py
"""

import csv
import math
from pathlib import Path

import numpy as np

from atg_rl.rl.tabular import DeterministicMDP

N_MAX, M_MAX, N_RANDOM, SEED = 8, 4, 2000, 0
PLACEMENT_B = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])


def main() -> None:
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    rows, max_err = [], 0.0
    for n in range(2, N_MAX + 1):
        for m in range(1, M_MAX + 1):
            for al in range(n):
                for be in range(n):
                    if (be * m) % n:
                        continue
                    M = DeterministicMDP.affine(n, m, al, be)
                    r = M.flattening_ranks()
                    Ha, Hb = M.H(), M.H(PLACEMENT_B)
                    pred_a = 0.5 * sum(math.log(v) for v in r.values())
                    pred_b = math.log(r["s'"])
                    max_err = max(max_err, abs(Ha - pred_a), abs(Hb - pred_b))
                    rows.append([n, m, al, be, r["s"], r["a"], r["s'"], Ha, Hb])
    with open(out / "exp01.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "m", "alpha", "beta", "r_s", "r_a", "rank_P", "H_triangle", "H_b"])
        w.writerows(rows)
    rng = np.random.default_rng(SEED)
    affine = sum(DeterministicMDP.random(4, 2, rng).as_code() is not None for _ in range(N_RANDOM))
    print(f"{len(rows)} affine MDPs; max |H - Corollary| = {max_err:.2e}")
    print(f"random 4x2 deterministic MDPs that are affine: {affine}/{N_RANDOM}")


if __name__ == "__main__":
    main()
