"""Three-agent common-payoff games on a triangle (Phase 3, decision D8).

Agent i in {0, 1, 2} sees x_i in X_i and plays a_i in A_i; all receive u[x0, x1, x2, a0, a1, a2].
An optimal selection sigma maps each input profile x to a joint action in Opt(x).

Placed tensor (ours; placements D7/D8): legs x_i and a_i at the vertex P_i,
    T_sigma = sum_x (x)_i e_{(x_i, sigma_i(x))}  in  (x)_i Q^{X_i x A_i}.
Grouped at the three points it is a 3-party tensor; its flattening ranks r_i (agent i
against the other two) and its contractions give the bounds of thesis Proposition
`prop:three-agent`. H is exact when the support is an affine coset (cut formula).

Communication: deterministic number-in-hand blackboard protocols (every bit is seen by all
agents). D(u) = least worst-case number of bits, exact by recursion over boxes (tiny games).
"""

from __future__ import annotations

import math
from functools import cache
from itertools import combinations, product

import numpy as np

from ..codes import coset_code, cut_formula_H, flattening_rank
from ..geometry import mean_width
from ..placed_tensor import NotDetermined
from ..rl.bounds import HBounds, _fermat_route, _generic_contraction_rank
from ..rl.tabular import UNIT_TRIANGLE
from ..tensor3 import bounds3

__all__ = ["ThreeAgentGame", "max_unit_restriction"]


def _dist(p, q) -> float:
    return float(np.linalg.norm(np.asarray(p, float) - np.asarray(q, float)))


def max_unit_restriction(support: set[tuple[int, int, int]]) -> int:
    """Largest r such that coordinate projections restrict the 0/1 tensor with this support
    to the unit tensor <r>: triples t^1..t^r, pairwise distinct in every coordinate, with no
    other support element in the box of their coordinates.  Brute force (small only)."""
    elems = sorted(support)
    best = 0

    def ok(chosen) -> bool:
        boxes = [{t[k] for t in chosen} for k in range(3)]
        inside = [t for t in elems if all(t[k] in boxes[k] for k in range(3))]
        return len(inside) == len(chosen)

    def dfs(start: int, chosen: list) -> None:
        nonlocal best
        best = max(best, len(chosen))
        for k in range(start, len(elems)):
            t = elems[k]
            if any(t[c] == s[c] for s in chosen for c in range(3)):
                continue
            new = [*chosen, t]
            if ok(new):
                dfs(k + 1, new)

    dfs(0, [])
    return best


class ThreeAgentGame:
    def __init__(self, u: np.ndarray, tol: float = 1e-12):
        self.u = np.asarray(u, dtype=float)
        if self.u.ndim != 6:
            raise ValueError("u must have shape (|X0|, |X1|, |X2|, |A0|, |A1|, |A2|)")
        self.nX = self.u.shape[:3]
        self.nA = self.u.shape[3:]
        self.profiles = list(product(*(range(n) for n in self.nX)))
        self.opt: dict[tuple, frozenset[tuple[int, int, int]]] = {}
        for x in self.profiles:
            m = self.u[x].max()
            self.opt[x] = frozenset(
                tuple(int(v) for v in a)
                for a in zip(*np.nonzero(self.u[x] >= m - tol), strict=True)
            )

    # -- constructors ---------------------------------------------------------
    @classmethod
    def from_functions(cls, F, nA) -> ThreeAgentGame:
        """Payoff 1 iff a_i = F[i][x] for all i: a unique optimum. F[i] has shape nX."""
        F = [np.asarray(Fi) for Fi in F]
        u = np.zeros((*F[0].shape, *nA))
        for x in product(*(range(n) for n in F[0].shape)):
            u[(*x, *(int(Fi[x]) for Fi in F))] = 1.0
        return cls(u)

    @classmethod
    def random(cls, nX, nA, rng: np.random.Generator, levels: int = 3) -> ThreeAgentGame:
        return cls(rng.integers(0, levels, size=(*nX, *nA)))

    # -- selections and the placed tensor ---------------------------------------
    def n_selections(self) -> int:
        return math.prod(len(v) for v in self.opt.values())

    def selections(self):
        for choice in product(*(sorted(self.opt[x]) for x in self.profiles)):
            yield dict(zip(self.profiles, choice, strict=True))

    def support(self, sigma) -> set[tuple[int, int, int]]:
        """Support of T_sigma as triples of agent coordinates (x_i, a_i) -> x_i*|A_i| + a_i."""
        return {tuple(x[i] * self.nA[i] + a[i] for i in range(3)) for x, a in sigma.items()}

    def tensor(self, sigma) -> np.ndarray:
        """T_sigma grouped at the three vertices: shape (|X_i||A_i|)_i, entries 0/1."""
        T = np.zeros(tuple(self.nX[i] * self.nA[i] for i in range(3)), dtype=np.int64)
        for t in self.support(sigma):
            T[t] = 1
        return T

    def flattening_ranks(self, sigma) -> tuple[int, int, int]:
        T = self.tensor(sigma)
        return tuple(flattening_rank(T, [i]) for i in range(3))

    def as_code(self, sigma):
        """The code if supp T_sigma is an affine coset in prod_i (Z/|X_i| x Z/|A_i|) under the
        standard labelling (coordinates x_0, a_0, x_1, a_1, x_2, a_2); else None."""
        moduli = [m for i in range(3) for m in (self.nX[i], self.nA[i])]
        elems = [tuple(v for i in range(3) for v in (x[i], a[i])) for x, a in sigma.items()]
        return coset_code(moduli, elems)

    def H(self, sigma, points=UNIT_TRIANGLE) -> float:
        """Exact H(T_sigma) when the support is an affine coset; NotDetermined otherwise."""
        code = self.as_code(sigma)
        if code is None:
            raise NotDetermined("support of T_sigma is not an affine coset; use h_bounds")
        P = np.asarray(points, float).reshape(3, 2)
        return cut_formula_H(code, np.repeat(P, 2, axis=0))

    def h_bounds(
        self, sigma, points=UNIT_TRIANGLE, seed: int = 0, unit: bool = True, sharp: bool = True
    ) -> HBounds:
        """Bounds of Propositions `prop:three-agent` and, with ``sharp``, `prop:sharp-bounds`
        (valid for every geometric functional)."""
        P = np.asarray(points, float).reshape(3, 2)
        W = mean_width(P)
        T = self.tensor(sigma)
        r = self.flattening_ranks(sigma)
        rng = np.random.default_rng(seed)
        log = math.log
        lower: dict[str, float] = {"zero": 0.0}
        upper: dict[str, float] = {}
        for z in range(3):
            v, w = (k for k in range(3) if k != z)
            d = _dist(P[v], P[w])
            lower[f"contract at {z}"] = d * log(_generic_contraction_rank(T, z, rng))
            upper[f"fold over {z}"] = d * log(min(r[v], r[w])) + W * log(r[z])
        if unit:
            lower["unit tensor"] = W * log(max_unit_restriction(self.support(sigma)))
        route, _ = _fermat_route(P, [log(k) for k in r])
        upper["route via Fermat point"] = route
        if sharp:
            b3 = bounds3(self.support(sigma), P, seed=seed)
            lower["direct sums (sharp)"] = b3.lower
            upper["components + soft fold (sharp)"] = b3.upper
        code = self.as_code(sigma)
        if code is not None:
            exact = cut_formula_H(code, np.repeat(P, 2, axis=0))
            lower["code"] = upper["code"] = exact
        return HBounds(max(lower.values()), min(upper.values()), lower, upper)

    # -- blackboard communication complexity -------------------------------------
    def _leaf_ok(self, box) -> bool:
        """Exist g_i: B_i -> A_i with (g_0(x_0), g_1(x_1), g_2(x_2)) in Opt(x) on the box."""
        B0, B1, B2 = (sorted(b) for b in box)
        for g0 in product(range(self.nA[0]), repeat=len(B0)):
            for g1 in product(range(self.nA[1]), repeat=len(B1)):
                if all(
                    any(
                        all(
                            (g0[i], g1[j], a2) in self.opt[x0, x1, x2]
                            for i, x0 in enumerate(B0)
                            for j, x1 in enumerate(B1)
                        )
                        for a2 in range(self.nA[2])
                    )
                    for x2 in B2
                ):
                    return True
        return False

    def communication_complexity(self) -> int:
        """Deterministic number-in-hand blackboard complexity D(u) in bits (exact)."""

        @cache
        def cost(box) -> int:
            if self._leaf_ok(box):
                return 0
            best = math.inf
            for side in range(3):
                items = sorted(box[side])
                if len(items) < 2:
                    continue
                first, rest = items[0], items[1:]
                for k in range(len(rest)):
                    for extra in combinations(rest, k):  # S0 = {first} + extra, S1 != {}
                        S0 = frozenset((first, *extra))
                        S1 = box[side] - S0
                        b0, b1 = list(box), list(box)
                        b0[side], b1[side] = S0, S1
                        c = 1 + max(cost(tuple(b0)), cost(tuple(b1)))
                        best = min(best, c)
                        if best == 1:
                            return 1
            return int(best)

        return cost(tuple(frozenset(range(n)) for n in self.nX))

    def zero_communication_possible(self) -> bool:
        return self._leaf_ok(tuple(frozenset(range(n)) for n in self.nX))
