"""Two-agent common-payoff games with private inputs (Phase 3, decision D3).

Agent 1 sees x in X, agent 2 sees y in Y; both receive u[x, y, a1, a2]. A joint policy
that attains the centralised optimum at every (x, y) is a *selection*
sigma(x, y) = (a1, a2) in Opt(x, y) = argmax u[x, y, ., .].

Placed tensor (ours; placement D7): legs x and a1 at the point P1 of agent 1, legs y and
a2 at P2, |P1 - P2| = l:
    T_sigma = sum_{x,y} e_x (x) e_{sigma_1(x,y)} (x) e_y (x) e_{sigma_2(x,y)}.
Grouped at two points it is the matrix M_sigma[(x, a1), (y, a2)], so
H(T_sigma) = l log rank M_sigma for every geometric functional (rank over Q).

Communication: a deterministic protocol in which both agents end with their part of an
optimal joint action. D(u) = least worst-case number of bits (exact, by recursion over
rectangles; small games only).
"""

from __future__ import annotations

import math
from functools import cache
from itertools import product

import numpy as np

from ..codes import exact_rank

__all__ = ["CommonPayoffGame"]


class CommonPayoffGame:
    def __init__(self, u: np.ndarray, tol: float = 1e-12):
        self.u = np.asarray(u, dtype=float)
        if self.u.ndim != 4:
            raise ValueError("u must have shape (|X|, |Y|, |A1|, |A2|)")
        self.nX, self.nY, self.nA1, self.nA2 = self.u.shape
        self.opt: dict[tuple[int, int], frozenset[tuple[int, int]]] = {}
        for x, y in product(range(self.nX), range(self.nY)):
            m = self.u[x, y].max()
            self.opt[x, y] = frozenset(
                (int(a), int(b)) for a, b in zip(*np.nonzero(self.u[x, y] >= m - tol), strict=True)
            )

    # -- constructors -------------------------------------------------------
    @classmethod
    def from_functions(cls, F1, F2, nA1: int, nA2: int) -> CommonPayoffGame:
        """Payoff 1 iff a1 = F1[x, y] and a2 = F2[x, y]: a unique optimum."""
        F1, F2 = np.asarray(F1), np.asarray(F2)
        u = np.zeros((*F1.shape, nA1, nA2))
        for x, y in product(range(F1.shape[0]), range(F1.shape[1])):
            u[x, y, F1[x, y], F2[x, y]] = 1.0
        return cls(u)

    @classmethod
    def random(
        cls, nX, nY, nA1, nA2, rng: np.random.Generator, levels: int = 3
    ) -> CommonPayoffGame:
        """Integer payoffs in {0..levels-1} (ties, hence several optima, are possible)."""
        return cls(rng.integers(0, levels, size=(nX, nY, nA1, nA2)))

    # -- selections and the placed tensor ------------------------------------
    def selections(self):
        """Iterate over all optimal selections sigma : (x, y) -> (a1, a2)."""
        keys = list(product(range(self.nX), range(self.nY)))
        for choice in product(*(sorted(self.opt[k]) for k in keys)):
            yield dict(zip(keys, choice, strict=True))

    def n_selections(self) -> int:
        return math.prod(len(v) for v in self.opt.values())

    def matrix(self, sigma) -> np.ndarray:
        """M_sigma[(x, a1), (y, a2)] = [sigma(x, y) = (a1, a2)]."""
        M = np.zeros((self.nX * self.nA1, self.nY * self.nA2), dtype=np.int64)
        for (x, y), (a1, a2) in sigma.items():
            M[x * self.nA1 + a1, y * self.nA2 + a2] = 1
        return M

    def H(self, sigma, distance: float = 1.0) -> float:
        """H(T_sigma) = l log rank M_sigma (natural log)."""
        return distance * math.log(exact_rank(self.matrix(sigma)))

    def min_log_rank(self, max_selections: int = 200_000) -> tuple[float, dict]:
        """min over optimal selections of log rank M_sigma (brute force)."""
        if self.n_selections() > max_selections:
            raise ValueError("too many selections for brute force")
        best, arg = math.inf, None
        for sigma in self.selections():
            v = math.log(exact_rank(self.matrix(sigma)))
            if v < best:
                best, arg = v, sigma
        return best, arg

    # -- communication complexity ---------------------------------------------
    def _leaf_ok(self, A: frozenset, B: frozenset) -> bool:
        """Exist g1: A -> A1, g2: B -> A2 with (g1(x), g2(y)) in Opt(x, y) on A x B."""
        A_l, B_l = sorted(A), sorted(B)
        for g1 in product(range(self.nA1), repeat=len(A_l)):
            if all(
                any(
                    all((g1[i], b) in self.opt[x, y] for i, x in enumerate(A_l))
                    for b in range(self.nA2)
                )
                for y in B_l
            ):
                return True
        return False

    def communication_complexity(self) -> int:
        """Deterministic communication complexity D(u) in bits (exact)."""

        @cache
        def cost(A: frozenset, B: frozenset) -> int:
            if self._leaf_ok(A, B):
                return 0
            best = math.inf
            for side, S in ((0, A), (1, B)):
                items = sorted(S)
                if len(items) < 2:
                    continue
                first, rest = items[0], items[1:]
                # unordered splits {S0, S1}: fix `first` in S0
                for mask in range(2 ** len(rest) - 1):  # S1 non-empty
                    S0 = frozenset([first] + [r for k, r in enumerate(rest) if mask >> k & 1])
                    S1 = S - S0
                    if side == 0:
                        c = 1 + max(cost(S0, B), cost(S1, B))
                    else:
                        c = 1 + max(cost(A, S0), cost(A, S1))
                    best = min(best, c)
                    if best == 1:
                        return 1
            return int(best)

        return cost(frozenset(range(self.nX)), frozenset(range(self.nY)))

    def zero_communication_possible(self) -> bool:
        return self._leaf_ok(frozenset(range(self.nX)), frozenset(range(self.nY)))
