"""Experiment 06: VDN / QMIX / IGM classes versus the greedy-action tensor (decision D11).

A. Single-state 3x3 matrix games (|T_i| = 1), payoffs in {0..4}: class frequencies.
   Here every optimal selection is constant, so min_sigma H = 0 always.
B. Two agents with private histories |T_i| = 2, |U_i| = 2, payoffs in {0, 1, 2}:
   class frequencies, min_sigma log2 rank M_sigma (= H / (l ln 2)), D, and the regret of
   the best factored greedy policy, mean_tau [max_u Q(tau, u) - Q(tau, g(tau))].
Writes experiments/results/exp06a.csv, exp06b.csv.

Run: uv run python experiments/exp06_factorisation_classes.py
"""

import csv
import math
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from atg_rl.marl.factorization import (
    qmix_representable,
    strong_igm,
    vdn_representable,
    weak_igm,
)
from atg_rl.marl.matrix_games import CommonPayoffGame

N, SEED = 300, 0


def classes(Q, n):
    return (
        vdn_representable(Q, n),
        qmix_representable(Q, n),
        strong_igm(Q, n),
        weak_igm(Q, n),
    )


def factored_regret(g: CommonPayoffGame) -> float:
    best = math.inf
    for g1 in product(range(g.nA1), repeat=g.nX):
        for g2 in product(range(g.nA2), repeat=g.nY):
            loss = np.mean(
                [
                    g.u[x, y].max() - g.u[x, y, g1[x], g2[y]]
                    for x in range(g.nX)
                    for y in range(g.nY)
                ]
            )
            best = min(best, float(loss))
    return best


def report(name, rows):
    c = Counter(tuple(r[:4]) for r in rows)
    print(f"{name}: (VDN, QMIX, strong IGM, weak IGM) -> count")
    for k, v in sorted(c.items(), reverse=True):
        print(f"   {tuple(int(b) for b in k)}: {v}")


def main() -> None:
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    rows_a = [classes(rng.integers(0, 5, size=(1, 1, 3, 3)), 2) for _ in range(N)]
    with open(out / "exp06a.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["vdn", "qmix", "strong_igm", "weak_igm"])
        w.writerows(rows_a)
    report("A. single-state 3x3", rows_a)
    assert all(r[3] for r in rows_a)

    rows_b = []
    while len(rows_b) < N:
        g = CommonPayoffGame.random(2, 2, 2, 2, rng)
        if g.n_selections() > 4096:
            continue
        lr, _ = g.min_log_rank()
        rows_b.append(
            [*classes(g.u, 2), lr / math.log(2), g.communication_complexity(), factored_regret(g)]
        )
    with open(out / "exp06b.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["vdn", "qmix", "strong_igm", "weak_igm", "log2_min_rank", "D", "regret"])
        w.writerows(rows_b)
    report("B. private histories 2x2", rows_b)
    for r in rows_b:
        assert r[3] == (r[4] == 0.0) == (r[5] == 0) == (r[6] == 0.0)
    hard = [r for r in rows_b if not r[3]]
    lr = np.array([r[4] for r in hard])
    rg = np.array([r[6] for r in hard])
    print(f"   not weakly IGM: {len(hard)}; log2 min rank values {sorted(set(np.round(lr, 3)))}")
    print(f"   corr(log2 min rank, regret) among them = {np.corrcoef(lr, rg)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
