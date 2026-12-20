"""Deterministic tabular MDPs and their transition tensors (Phase 2).

Decisions D1, D5 (notes/DECISIONS.md): deterministic dynamics s' = f(s, a) as the
{0,1} transition tensor  T_f = sum_{s,a} e_s (x) e_a (x) e_{f(s,a)},  with legs s, a, s'
placed at the three vertices of a unit equilateral triangle (D1(a)); fallback D1(b):
(s, a) grouped at O, s' at D.

H(T_f) is determined (via the claimed [ATG, Thm. A.1]) when T_f is an abelian code,
i.e. states and actions carry cyclic group structures and f is a homomorphism:
    S = Z/n, A = Z/m, f(s, a) = alpha s + beta a  (mod n),  with beta * m = 0 (mod n).
For other f, `H_triangle` raises NotDetermined.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..codes import AbelianCode, cut_formula_H, flattening_rank
from ..placed_tensor import NotDetermined

UNIT_TRIANGLE = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3) / 2]])
"""Positions of the legs (s, a, s') under decision D1(a)."""

__all__ = ["UNIT_TRIANGLE", "DeterministicMDP"]


@dataclass
class DeterministicMDP:
    """s' = f[s, a] with f an (n_states, n_actions) integer array."""

    f: np.ndarray

    def __post_init__(self) -> None:
        self.f = np.asarray(self.f, dtype=np.int64)
        if self.f.ndim != 2:
            raise ValueError("f must have shape (n_states, n_actions)")
        if self.f.min() < 0 or self.f.max() >= self.n_states:
            raise ValueError("f must map into range(n_states)")

    @property
    def n_states(self) -> int:
        return self.f.shape[0]

    @property
    def n_actions(self) -> int:
        return self.f.shape[1]

    # -- constructors ------------------------------------------------------
    @classmethod
    def affine(cls, n: int, m: int, alpha: int, beta: int) -> DeterministicMDP:
        """S = Z/n, A = Z/m, f(s, a) = alpha s + beta a mod n (requires beta m = 0 mod n)."""
        if (beta * m) % n:
            raise ValueError("beta * m must vanish mod n for f to be a homomorphism")
        s = np.arange(n)[:, None]
        a = np.arange(m)[None, :]
        return cls((alpha * s + beta * a) % n)

    @classmethod
    def random(cls, n: int, m: int, rng: np.random.Generator) -> DeterministicMDP:
        return cls(rng.integers(0, n, size=(n, m)))

    # -- tensors and ranks -------------------------------------------------
    def transition_tensor(self) -> np.ndarray:
        """T[s, a, s'] = 1 iff s' = f(s, a)."""
        T = np.zeros((self.n_states, self.n_actions, self.n_states), dtype=np.int64)
        s, a = np.indices(self.f.shape)
        T[s, a, self.f] = 1
        return T

    def flattening_ranks(self) -> dict[str, int]:
        """Ranks over Q of the three flattenings: s | (a,s'), a | (s,s'), s' | (s,a).
        The last is rank(P) for P in R^{(S x A) x S}, the low-rank-MDP rank."""
        T = self.transition_tensor()
        return {
            "s": flattening_rank(T, [0]),
            "a": flattening_rank(T, [1]),
            "s'": flattening_rank(T, [2]),
        }

    def as_code(self) -> AbelianCode | None:
        """The code {(s, a, f(s,a) - gamma)} if f(s, a) = alpha s + beta a + gamma (mod n)
        is affine for the *given* labelling Z/n x Z/m -> Z/n; else None.

        A coset of a code has the same cut ranks [ATG, Thm. A.1, last sentence], and the
        shift by gamma is a relabelling of s' anyway. None is conservative: an f that is
        a homomorphism only after relabelling is not recognised.
        """
        n, m = self.n_states, self.n_actions
        gamma = int(self.f[0, 0])
        alpha = (int(self.f[1, 0]) - gamma) % n if n > 1 else 0
        beta = (int(self.f[0, 1]) - gamma) % n if m > 1 else 0
        if (beta * m) % n:
            return None
        lin = DeterministicMDP.affine(n, m, alpha, beta).f
        if not np.array_equal(self.f, (lin + gamma) % n):
            return None
        return AbelianCode((n, m, n), [(1, 0, alpha), (0, 1, beta)])

    # -- the functional -----------------------------------------------------
    def H(self, points: np.ndarray = UNIT_TRIANGLE) -> float:
        """H(T_f) with legs (s, a, s') at ``points``; only for homomorphic f
        (via the claimed [ATG, Thm. A.1])."""
        code = self.as_code()
        if code is None:
            raise NotDetermined(
                "H(T_f) is determined here only when f is a homomorphism "
                "of cyclic groups (abelian code)"
            )
        return cut_formula_H(code, points)
