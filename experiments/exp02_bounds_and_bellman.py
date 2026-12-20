"""Experiment 02: how tightly do the axioms pin H on random deterministic MDPs, and how
do the bounds compare with rank(P) and the aggregated Bellman rank? (Phase 2, Q10, D6)

Unit-triangle placement (D1(a)). For each random MDP: lower/upper bounds on H, the three
flattening ranks, and the Bellman rank for the identity aggregation and a 2-block one.
Writes experiments/results/exp02.csv and prints a summary.

Run: uv run python experiments/exp02_bounds_and_bellman.py
"""

import csv
import math
from pathlib import Path

import numpy as np

from atg_rl.rl.bellman import EpisodicMDP, aggregated_bellman_rank
from atg_rl.rl.bounds import h_bounds
from atg_rl.rl.tabular import DeterministicMDP

N_MDPS, N_STATES, N_ACTIONS, HORIZON, SEED = 200, 5, 2, 3, 0


def main() -> None:
    rng = np.random.default_rng(SEED)
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    rows = []
    for i in range(N_MDPS):
        M = DeterministicMDP.random(N_STATES, N_ACTIONS, rng)
        env = EpisodicMDP(M, rng.integers(0, 3, size=(N_STATES, N_ACTIONS)), HORIZON)
        b = h_bounds(M, sharp=False)  # bounds of Prop. `prop:H-bounds` only (exp07: sharp)
        fr = M.flattening_ranks()
        br_id = aggregated_bellman_rank(env, np.arange(N_STATES))
        br_2 = aggregated_bellman_rank(env, np.arange(N_STATES) % 2)
        best_lo = max(b.lower_parts, key=b.lower_parts.get)
        best_up = min(b.upper_parts, key=b.upper_parts.get)
        rows.append(
            [
                i,
                fr["s"],
                fr["a"],
                fr["s'"],
                b.lower,
                b.upper,
                b.gap,
                best_lo,
                best_up,
                br_id,
                br_2,
                M.as_code() is not None,
            ]
        )
    with open(out / "exp02.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "i",
                "r_s",
                "r_a",
                "rank_P",
                "H_lower",
                "H_upper",
                "gap",
                "best_lower",
                "best_upper",
                "bellman_rank_id",
                "bellman_rank_2block",
                "is_code",
            ]
        )
        w.writerows(rows)
    gaps = np.array([r[6] for r in rows])
    ups = np.array([r[5] for r in rows])
    los = np.array([r[4] for r in rows])
    print(f"{N_MDPS} random MDPs, |S|={N_STATES}, |A|={N_ACTIONS}, unit triangle")
    print(
        f"H lower bound: mean {los.mean():.3f}, upper: mean {ups.mean():.3f} "
        f"(log|S| = {math.log(N_STATES):.3f})"
    )
    print(f"gap / upper: median {np.median(gaps / ups):.2f}, max {np.max(gaps / ups):.2f}")
    for col, name in ((7, "best lower"), (8, "best upper")):
        names, counts = np.unique([r[col] for r in rows], return_counts=True)
        print(f"{name}: " + ", ".join(f"{n} x{c}" for n, c in zip(names, counts, strict=True)))
    rp = np.array([r[3] for r in rows])
    bid = np.array([r[9] for r in rows])
    b2 = np.array([r[10] for r in rows])
    print(
        f"rank P values: {sorted(set(rp.tolist()))}; Bellman rank (id) values: "
        f"{sorted(set(bid.tolist()))}; (2-block): {sorted(set(b2.tolist()))}"
    )
    print(
        f"corr(H_upper, rank_P) = {np.corrcoef(ups, rp)[0, 1]:.2f}; "
        f"corr(H_lower, Bellman id) = {np.corrcoef(los, bid)[0, 1]:.2f}"
    )


if __name__ == "__main__":
    main()
