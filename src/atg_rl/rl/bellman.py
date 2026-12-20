"""Bellman rank of episodic deterministic MDPs for state-aggregation function classes.

Decision D6 (notes/DECISIONS.md). Definition: Jiang, Krishnamurthy, Agarwal, Langford,
Schapire, ICML 2017 (PMLR 70:1704-1713), arXiv:1610.09512 Definitions 2 and 5 (verified
2026-12-20; MDPs enter with contexts x_h = (s, h) and f(x_{H+1}, .) = 0). For Q-functions
f = (f_1..f_H) with greedy policy pi_f,

    E(f, pi, h) = E[ f_h(x_h, a_h) - r(x_h, a_h) - f_{h+1}(x_{h+1}, a_{h+1})
                     | a_{1:h-1} ~ pi,  a_h, a_{h+1} ~ pi_f ],      f_{H+1} = 0,

and the Bellman rank is max_h rank of the matrix [E(f, pi_{f'}, h)]_{f', f in F}.

They take f and rewards in [0, 1]; ranks are unchanged here (reward scaling preserves the
spans below, and the open-cone argument works inside the box).

Function class (ours): F_phi = { f_h(s, a) = theta_h[phi(s), a] : theta_h in R^{k x A} }
for an aggregation phi : S -> {0..k-1}.  Greedy policies are exactly the block-constant
deterministic policies.

Exact computation. E(f, pi_{f'}, h) = <d_h^{pi_{f'}}, g_f>, with d_h the state
distribution at level h and g_f(x) the Bellman residual of f at x under pi_f. Hence the
rank is dim span{ D g } where the rows of D span {d_h^pi} and g ranges over a spanning
set of {g_f}. For fixed greedy policies (pi_h, pi_{h+1}) the parameters with these greedy
actions form a non-empty open cone, so the g_f's span the same space as the affine map
theta -> L_pi theta - r_pi on all theta: span{ r_pi, columns of L_pi }.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from ..codes import exact_rank
from .tabular import DeterministicMDP

__all__ = ["EpisodicMDP", "aggregated_bellman_rank", "block_policies"]


@dataclass
class EpisodicMDP:
    """Deterministic dynamics ``mdp.f``, integer rewards ``reward[s, a]``, horizon, and a
    fixed initial state."""

    mdp: DeterministicMDP
    reward: np.ndarray
    horizon: int
    init_state: int = 0

    def __post_init__(self) -> None:
        self.reward = np.asarray(self.reward, dtype=np.int64)
        if self.reward.shape != self.mdp.f.shape:
            raise ValueError("reward must have shape (n_states, n_actions)")
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")


def block_policies(phi: np.ndarray, n_actions: int) -> list[np.ndarray]:
    """All deterministic policies constant on the blocks of phi, as arrays over states."""
    phi = np.asarray(phi)
    k = int(phi.max()) + 1
    return [np.asarray(choice)[phi] for choice in product(range(n_actions), repeat=k)]


def _span_basis(vectors: list[np.ndarray]) -> list[np.ndarray]:
    """Greedy subset of ``vectors`` that is a basis of their span (exact)."""
    basis: list[np.ndarray] = []
    for v in vectors:
        if exact_rank(np.array([*basis, v])) > len(basis):
            basis.append(v)
    return basis


def _state_distribution_spans(env: EpisodicMDP, policies) -> list[list[np.ndarray]]:
    """For h = 1..H, a basis (integer vectors) of span{ d_h^pi : pi in class }."""
    nS = env.mdp.n_states
    d1 = np.zeros(nS, dtype=np.int64)
    d1[env.init_state] = 1
    spans = [[d1]]
    for _ in range(1, env.horizon):
        new = []
        for d in spans[-1]:
            for pi in policies:
                nxt = np.zeros(nS, dtype=np.int64)
                np.add.at(nxt, env.mdp.f[np.arange(nS), pi], d)
                new.append(nxt)
        spans.append(_span_basis(new))
    return spans


def _residual_spanning_set(env: EpisodicMDP, phi: np.ndarray, h: int, policies) -> list[np.ndarray]:
    """Spanning set of {g_f : f in F_phi} at level h (1-based), vectors over states."""
    nS, nA = env.mdp.n_states, env.mdp.n_actions
    k = int(np.max(phi)) + 1
    last = h == env.horizon
    vecs: list[np.ndarray] = []
    next_policies = [None] if last else policies
    for pi_h in policies:
        x = np.arange(nS)
        a = pi_h
        x2 = env.mdp.f[x, a]
        vecs.append(-env.reward[x, a])  # -r_pi
        for pi_n in next_policies:
            # L_pi theta: +theta_h[phi(x), a] - theta_{h+1}[phi(x'), pi_{h+1}(x')]
            n_par = k * nA * (1 if last else 2)
            L = np.zeros((nS, n_par), dtype=np.int64)
            L[x, phi[x] * nA + a] += 1
            if not last:
                L[x, k * nA + phi[x2] * nA + pi_n[x2]] -= 1
            vecs.extend(L.T)
    return vecs


def aggregated_bellman_rank(env: EpisodicMDP, phi, per_level: bool = False):
    """Bellman rank of ``env`` for the class F_phi (exact, small instances only)."""
    phi = np.asarray(phi, dtype=np.int64)
    if phi.shape != (env.mdp.n_states,):
        raise ValueError("phi must assign a block to every state")
    policies = block_policies(phi, env.mdp.n_actions)
    D_spans = _state_distribution_spans(env, policies)
    ranks = []
    for h in range(1, env.horizon + 1):
        D = np.array(D_spans[h - 1])
        G = np.array(_residual_spanning_set(env, phi, h, policies))
        ranks.append(exact_rank(D @ G.T))
    return ranks if per_level else max(ranks)
