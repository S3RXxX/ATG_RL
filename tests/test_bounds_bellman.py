"""Tests for the H bounds (thesis Prop. prop:H-bounds) and aggregated Bellman rank."""

import math

import numpy as np
import pytest

from atg_rl.rl.bellman import EpisodicMDP, aggregated_bellman_rank, block_policies
from atg_rl.rl.bounds import h_bounds, max_induced_matching
from atg_rl.rl.tabular import UNIT_TRIANGLE, DeterministicMDP

PLACEMENT_B = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])


# --- bounds on H ---------------------------------------------------------------


@pytest.mark.parametrize(
    "n,m,al,be",
    [
        (2, 2, 1, 1),
        (3, 3, 1, 1),
        (4, 2, 1, 2),
        (6, 3, 2, 2),
        (5, 5, 0, 1),
        (4, 4, 1, 0),
        (6, 2, 5, 3),
    ],
)
def test_bounds_bracket_exact_value_on_codes(n, m, al, be):
    M = DeterministicMDP.affine(n, m, al, be)
    rng = np.random.default_rng(n * 100 + m)
    for pts in (UNIT_TRIANGLE, PLACEMENT_B, rng.normal(size=(3, 2))):
        b = h_bounds(M, pts)
        H = M.H(pts)
        assert b.lower <= H + 1e-9 <= b.upper + 2e-9


def test_cyclic_example_values():
    n = 5
    b = h_bounds(DeterministicMDP.affine(n, n, 1, 1))
    assert b.lower == pytest.approx(math.log(n))  # circulant contraction
    assert b.upper == pytest.approx(math.sqrt(3) * math.log(n), rel=1e-6)  # Fermat point
    assert b.lower < 1.5 * math.log(n) < b.upper


def test_placement_b_is_exact_for_every_mdp():
    # (s, a) at O, s' at D: contraction and folding over s' do not apply, but the
    # matrix (s,a)|s' gives H = log rank P exactly; bounds must contain it.
    rng = np.random.default_rng(1)
    for _ in range(20):
        M = DeterministicMDP.random(4, 3, rng)
        b = h_bounds(M, PLACEMENT_B)
        rankP = M.flattening_ranks()["s'"]
        assert b.lower == pytest.approx(math.log(rankP))
        assert b.upper == pytest.approx(math.log(rankP))


@pytest.mark.parametrize("seed", range(15))
def test_bounds_ordered_on_random_mdps(seed):
    rng = np.random.default_rng(seed)
    M = DeterministicMDP.random(int(rng.integers(2, 6)), int(rng.integers(1, 4)), rng)
    b = h_bounds(M, rng.normal(size=(3, 2)))
    assert 0.0 <= b.lower <= b.upper + 1e-9


def test_induced_matching_small_cases():
    # identity-like f(s, a) = s with one action: the wire s - s' holds no unit tensor
    # beyond what the a-leg allows: a single action means r = 1
    assert max_induced_matching(DeterministicMDP.affine(4, 1, 1, 0)) == 1
    # f(s, a) = s on S = A = Z/3: pairs (s, s) -> s give a diagonal? f(s_i, a_j) = s_i is
    # in Z0, so no: r = 1
    assert max_induced_matching(DeterministicMDP.affine(3, 3, 1, 0)) == 1
    # (0,0) -> 0 and (1,1) -> 1 with cross terms f(0,1) = f(1,0) = 2 outside {0, 1}
    M = DeterministicMDP(np.array([[0, 2], [2, 1], [2, 2]]))
    assert max_induced_matching(M) == 2


# --- aggregated Bellman rank --------------------------------------------------


def brute_force_bellman_matrix(env, phi, h, n_samples, rng):
    """E(f, pi_{f'}, h) evaluated by running the deterministic episode."""
    nA = env.mdp.n_actions
    k = int(np.max(phi)) + 1
    thetas = [rng.normal(size=(env.horizon + 1, k, nA)) for _ in range(n_samples)]
    for th in thetas:
        th[env.horizon] = 0.0  # f_{H+1} = 0

    def greedy(th, level, s):
        return int(np.argmax(th[level - 1, phi[s]]))

    def val(th, level, s, a):
        return th[level - 1, phi[s], a]

    E = np.zeros((n_samples, n_samples))
    for i, thp in enumerate(thetas):  # roll-in policy pi_{f'}
        s = env.init_state
        for level in range(1, h):
            s = env.mdp.f[s, greedy(thp, level, s)]
        for j, th in enumerate(thetas):  # f
            a = greedy(th, h, s)
            s2 = env.mdp.f[s, a]
            nxt = 0.0 if h == env.horizon else val(th, h + 1, s2, greedy(th, h + 1, s2))
            E[i, j] = val(th, h, s, a) - env.reward[s, a] - nxt
    return E


@pytest.mark.parametrize("seed", range(4))
def test_bellman_rank_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    nS, nA = 4, 2
    env = EpisodicMDP(
        DeterministicMDP.random(nS, nA, rng), rng.integers(0, 3, size=(nS, nA)), horizon=3
    )
    phi = np.array([0, 0, 1, 1])
    exact = aggregated_bellman_rank(env, phi, per_level=True)
    for h in range(1, 4):
        E = brute_force_bellman_matrix(env, phi, h, 60, rng)
        assert np.linalg.matrix_rank(E, tol=1e-8) == exact[h - 1]


@pytest.mark.parametrize("seed", range(6))
def test_bellman_rank_structural_bounds(seed):
    rng = np.random.default_rng(10 + seed)
    nS, nA = 5, 2
    M = DeterministicMDP.random(nS, nA, rng)
    env = EpisodicMDP(M, rng.integers(0, 4, size=(nS, nA)), horizon=4)
    rankP = M.flattening_ranks()["s'"]
    fine = np.arange(nS)
    coarse = np.array([0, 0, 1, 1, 1])
    r_fine = aggregated_bellman_rank(env, fine, per_level=True)
    r_coarse = aggregated_bellman_rank(env, coarse, per_level=True)
    assert r_fine[0] <= 1 and r_coarse[0] <= 1  # one initial state
    for h in range(1, 4):
        assert r_fine[h] <= min(nS, rankP)
    # F_coarse is a subclass of F_fine
    assert all(c <= f for c, f in zip(r_coarse, r_fine, strict=True))


def test_block_policies_count():
    assert len(block_policies(np.array([0, 1, 1, 2]), 2)) == 8
