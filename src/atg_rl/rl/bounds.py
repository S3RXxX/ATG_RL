"""Two-sided bounds on H(T_f) for arbitrary deterministic MDPs (Phase 2, Q10).

Every bound follows from the axioms of [ERH, Sec. 4.2] (proofs: thesis, Proposition
`prop:H-bounds`), so it holds for *every* geometric tensor functional:

* local linear maps cannot increase H (restriction);
* additivity on tensor products; a nonzero vector leg is trivial;
* a nonzero matrix with legs at distance l has H = l log rank   [ERH Sec. 2.4, 4.2];
* the shared label D_S(r) has H = W(S) log r;
* folding (ERH eq. (4.2)): H(sum_{j<=M} T_j) <= max_j H(T_j) + W(S) log M.

Legs (s, a, s') sit at points x_s, x_a, x_s'.  Natural logs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ..codes import exact_rank
from ..geometry import mean_width
from .tabular import UNIT_TRIANGLE, DeterministicMDP

__all__ = ["HBounds", "h_bounds", "max_induced_matching"]


def _dist(p, q) -> float:
    return float(np.linalg.norm(np.asarray(p, float) - np.asarray(q, float)))


def _generic_contraction_rank(
    T: np.ndarray, axis: int, rng: np.random.Generator, trials: int = 3
) -> int:
    """max over a few integer covectors v of rank(sum_k v_k T[..k..]) along ``axis``.
    Any v gives a valid lower bound; random v gives the generic (maximal) rank w.h.p."""
    best = 0
    for _ in range(trials):
        v = rng.integers(1, 10**6, size=T.shape[axis])
        best = max(best, exact_rank(np.tensordot(T, v, axes=([axis], [0]))))
    return best


def max_induced_matching(mdp: DeterministicMDP) -> int:
    """Largest r such that the unit (GHZ) tensor <r> is a coordinate restriction of T_f:
    pairs (s_i, a_i) with distinct s_i, distinct a_i, distinct z_i = f(s_i, a_i), and
    f(s_i, a_j) not in {z_k} for i != j.  Brute force (small MDPs only)."""
    f = mdp.f
    pairs = [(s, a) for s in range(mdp.n_states) for a in range(mdp.n_actions)]
    best = 0

    def ok(chosen, s, a) -> bool:
        z = f[s, a]
        zs = {f[t, b] for t, b in chosen}
        if z in zs or any(t == s or b == a for t, b in chosen):
            return False
        zs.add(z)
        allc = [*chosen, (s, a)]
        return all(f[t, b] not in zs for t, _ in allc for _, b in allc if (t, b) not in allc)

    def dfs(start: int, chosen: list) -> None:
        nonlocal best
        best = max(best, len(chosen))
        if len(chosen) + (len(pairs) - start) <= best:
            return
        for k in range(start, len(pairs)):
            s, a = pairs[k]
            if ok(chosen, s, a):
                dfs(k + 1, [*chosen, (s, a)])

    dfs(0, [])
    return best


def _fermat_route(points, weights) -> tuple[float, np.ndarray]:
    """min_p sum_i w_i |p - x_i| (weighted Fermat-Weber); any p gives a valid bound."""
    pts = np.asarray(points, float)
    w = np.asarray(weights, float)

    def obj(p):
        return float(np.sum(w * np.linalg.norm(pts - p, axis=1)))

    cands = [*pts, np.average(pts, axis=0, weights=w + 1e-12)]
    best_p = min(cands, key=obj)
    res = minimize(obj, best_p, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12})
    p = res.x if obj(res.x) < obj(best_p) else np.asarray(best_p)
    return obj(p), p


@dataclass
class HBounds:
    lower: float
    upper: float
    lower_parts: dict[str, float]
    upper_parts: dict[str, float]

    @property
    def gap(self) -> float:
        return self.upper - self.lower


def h_bounds(
    mdp: DeterministicMDP,
    points: np.ndarray = UNIT_TRIANGLE,
    seed: int = 0,
    matching: bool = True,
    sharp: bool = True,
) -> HBounds:
    """Lower and upper bounds on H(T_f) valid for every geometric tensor functional.
    With ``sharp`` the bounds of thesis Prop. `prop:sharp-bounds` are added."""
    xs, xa, xz = np.asarray(points, float).reshape(3, 2)
    W = mean_width(np.array([xs, xa, xz]))
    T = mdp.transition_tensor()
    f = mdp.f
    rng = np.random.default_rng(seed)
    nS, nA = mdp.n_states, mdp.n_actions
    image = np.unique(f)
    log = math.log

    # slice ranks (exact)
    rank_by_a = [len(np.unique(f[:, a])) for a in range(nA)]  # s|s' matrix for fixed a
    rank_by_s = [len(np.unique(f[s, :])) for s in range(nS)]  # a|s' matrix for fixed s
    rank_by_z = [exact_rank((f == z).astype(np.int64)) for z in image]  # s|a for fixed s'

    lower = {
        # restriction by a covector on one leg -> a matrix on the other two
        "contract a": _dist(xs, xz) * log(_generic_contraction_rank(T, 1, rng)),
        "contract s": _dist(xa, xz) * log(_generic_contraction_rank(T, 0, rng)),
        "contract s'": _dist(xs, xa) * log(_generic_contraction_rank(T, 2, rng)),
        "zero": 0.0,
    }
    if matching:
        lower["unit tensor"] = W * log(max_induced_matching(mdp))
    upper = {
        # folding over slices (ERH eq. (4.2))
        "fold over a": _dist(xs, xz) * log(max(rank_by_a)) + W * log(nA),
        "fold over s": _dist(xa, xz) * log(max(rank_by_s)) + W * log(nS),
        "fold over s'": _dist(xs, xa) * log(max(rank_by_z)) + W * log(len(image)),
    }
    # two coincident legs: T_f is a matrix across the remaining leg, H = l log rank
    fr = None
    for (p, q, r_leg), name in (((xs, xa, 2), "s'"), ((xs, xz, 1), "a"), ((xa, xz, 0), "s")):
        if _dist(p, q) == 0.0:
            fr = fr or mdp.flattening_ranks()
            other = {2: xz, 1: xa, 0: xs}[r_leg]
            exact = _dist(p, other) * log(fr[name])
            lower[f"matrix across {name}"] = exact
            upper[f"matrix across {name}"] = exact
    route, _ = _fermat_route([xs, xa, xz], [log(nS), log(nA), log(len(image))])
    upper["route via Fermat point"] = route
    if sharp and len({tuple(map(float, p)) for p in (xs, xa, xz)}) == 3:
        from ..tensor3 import bounds3

        b3 = bounds3({(s, a, int(f[s, a])) for s in range(nS) for a in range(nA)}, points, seed)
        lower["direct sums (sharp)"] = b3.lower
        upper["components + soft fold (sharp)"] = b3.upper
    return HBounds(max(lower.values()), min(upper.values()), lower, upper)
