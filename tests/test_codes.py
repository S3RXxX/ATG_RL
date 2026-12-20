"""Tests for the Gaussian cut formula [ATG, App. A, Thm. A.1] and Phase 2 MDP tensors."""

import itertools
import math

import numpy as np
import pytest

from atg_rl.codes import (
    AbelianCode,
    all_cuts,
    cut_formula_H,
    flattening_rank,
    triangle_coefficients,
)
from atg_rl.geometry import mean_width
from atg_rl.placed_tensor import NotDetermined
from atg_rl.rl.tabular import UNIT_TRIANGLE, DeterministicMDP

rng = np.random.default_rng(7)


def ghz(q: int, k: int) -> AbelianCode:
    """Shared q-valued label on k coordinates: the diagonal subgroup of (Z/q)^k."""
    return AbelianCode((q,) * k, [(1,) * k])


def random_code(moduli, n_gens, seed):
    r = np.random.default_rng(seed)
    gens = [tuple(int(r.integers(0, m)) for m in moduli) for _ in range(n_gens)]
    return AbelianCode(tuple(moduli), gens)


# --- the cut-rank formula agrees with exact matrix ranks -------------------


@pytest.mark.parametrize("seed", range(12))
def test_cut_rank_formula_equals_matrix_rank(seed):
    r = np.random.default_rng(seed)
    moduli = tuple(int(v) for v in r.choice([2, 3, 4, 6], size=int(r.integers(2, 5))))
    C = random_code(moduli, int(r.integers(1, 4)), seed)
    T = C.tensor()
    for S in all_cuts(len(moduli)):
        assert C.cut_rank(S) == flattening_rank(T, S)


# --- known values ------------------------------------------------------------


@pytest.mark.parametrize("q,k", [(2, 2), (3, 3), (5, 4), (4, 6)])
def test_shared_label_gives_width_times_log_q(q, k):
    # [ERH, Sec. 4.2] / [EUC, Thm. 5.3]: H(D_S(q)) = W(S) log q
    pts = rng.normal(size=(k, 2))
    assert cut_formula_H(ghz(q, k), pts) == pytest.approx(mean_width(pts) * math.log(q))


def test_wire_gives_distance_times_log_rank():
    # [ATG, after Thm. A.1]: two points at distance s give s log r_T
    pts = np.array([[0.0, 0.0], [3.0, 4.0]])
    assert cut_formula_H(ghz(7, 2), pts) == pytest.approx(5 * math.log(7))


def test_independent_wires_add():
    # product of a wire A-B (q=2) and a wire B-C (q=3), coordinates (A, B1, B2, C)
    C = AbelianCode((2, 2, 3, 3), [(1, 1, 0, 0), (0, 0, 1, 1)])
    A, B, Cpt = UNIT_TRIANGLE
    pts = [A, B, B, Cpt]
    assert cut_formula_H(C, pts) == pytest.approx(math.log(2) + math.log(3))


def test_three_independent_bits_on_triangle_cost_perimeter():
    # [EUC, Fig. 1]: three edge wires cost P (vs P/2 for one common bit)
    A, B, C = UNIT_TRIANGLE
    code = AbelianCode((2,) * 6, [(1, 1, 0, 0, 0, 0), (0, 0, 1, 1, 0, 0), (0, 0, 0, 0, 1, 1)])
    pts = [A, B, B, C, C, A]
    assert cut_formula_H(code, pts) == pytest.approx(3 * math.log(2))
    assert cut_formula_H(ghz(2, 3), UNIT_TRIANGLE) == pytest.approx(1.5 * math.log(2))


def test_all_legs_at_one_point_gives_zero():
    C = random_code((3, 3, 3), 2, 1)
    assert cut_formula_H(C, [[1.0, 1.0]] * 3) == 0.0


def test_homogeneous_and_isometry_invariant():
    C = random_code((2, 4, 4, 2), 3, 5)
    pts = rng.normal(size=(4, 2))
    c, s = math.cos(1.1), math.sin(1.1)
    R = np.array([[c, -s], [s, c]])
    H0 = cut_formula_H(C, pts)
    assert cut_formula_H(C, 2.5 * pts) == pytest.approx(2.5 * H0)
    assert cut_formula_H(C, pts @ R.T + [3.0, -1.0]) == pytest.approx(H0)


def test_matches_monte_carlo_of_gaussian_formula():
    # independent check of the planar rewriting (OPEN_QUESTIONS Q5)
    C = random_code((2, 3, 6, 2), 3, 11)
    x = rng.normal(size=(4, 2))
    g = np.random.default_rng(3).normal(size=(200_000, 2))
    proj = g @ x.T
    order = np.argsort(proj, axis=1)
    sp = np.take_along_axis(proj, order, axis=1)
    acc = np.zeros(len(g))
    cache = {}
    for k in range(3):
        gaps = sp[:, k + 1] - sp[:, k]
        for row in np.unique(order[:, k + 1 :], axis=0):
            key = frozenset(row.tolist())
            if key not in cache:
                cache[key] = math.log(C.cut_rank(sorted(key)))
            mask = np.all(order[:, k + 1 :] == row, axis=1)
            acc[mask] += cache[key] * gaps[mask]
    mc = math.sqrt(2 * math.pi) / 2 * acc.mean()
    assert mc == pytest.approx(cut_formula_H(C, x), rel=1e-2)


# --- Proposition (triangle): H = sum_v c_v log r_v -------------------------


@pytest.mark.parametrize("seed", range(10))
def test_triangle_proposition(seed):
    r = np.random.default_rng(100 + seed)
    moduli = tuple(int(v) for v in r.choice([2, 3, 4, 6], size=3))
    C = random_code(moduli, int(r.integers(1, 4)), 100 + seed)
    pts = r.normal(size=(3, 2))
    c = triangle_coefficients(pts)
    pred = sum(c[v] * math.log(C.cut_rank([v])) for v in range(3))
    assert cut_formula_H(C, pts) == pytest.approx(pred)


def test_triangle_coefficients():
    np.testing.assert_allclose(triangle_coefficients(UNIT_TRIANGLE), [0.5, 0.5, 0.5])
    # collinear A - B - C: the middle point is never isolated
    np.testing.assert_allclose(triangle_coefficients([[0, 0], [1, 0], [3, 0]]), [1, 0, 2])


# --- deterministic MDPs -----------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_cyclic_mdp(n):
    # s' = s + a mod n: every flattening has rank n, so H = (3/2) log n on the triangle
    M = DeterministicMDP.affine(n, n, 1, 1)
    assert M.flattening_ranks() == {"s": n, "a": n, "s'": n}
    assert M.H() == pytest.approx(1.5 * math.log(n))


@pytest.mark.parametrize("n,m", [(3, 2), (4, 4)])
def test_action_ignored_mdp(n, m):
    # s' = s: wire s - s' plus a free a-leg, H = |s s'| log n = log n
    M = DeterministicMDP.affine(n, m, 1, 0)
    assert M.flattening_ranks() == {"s": n, "a": 1, "s'": n}
    assert M.H() == pytest.approx(math.log(n))


def test_state_ignored_mdp():
    # s' = a (n = m): wire a - s', free s-leg
    M = DeterministicMDP.affine(4, 4, 0, 1)
    assert M.flattening_ranks() == {"s": 1, "a": 4, "s'": 4}
    assert M.H() == pytest.approx(math.log(4))


def test_affine_offset_is_recognised():
    M = DeterministicMDP((DeterministicMDP.affine(6, 3, 5, 2).f + 4) % 6)
    assert M.as_code() is not None
    assert M.H() == pytest.approx(DeterministicMDP.affine(6, 3, 5, 2).H())


def test_placement_b_gives_log_rank_P():
    # D1(b): (s, a) grouped at O, s' at D  =>  H = log rank(P) for codes
    for n, m, al, be in [(4, 2, 1, 2), (6, 3, 2, 2), (5, 5, 0, 1), (6, 6, 3, 1)]:
        M = DeterministicMDP.affine(n, m, al, be)
        pts = [[0, 0], [0, 0], [1, 0]]
        assert M.H(np.array(pts, float)) == pytest.approx(math.log(M.flattening_ranks()["s'"]))


def test_codes_match_flattening_ranks():
    for n, m in itertools.product([2, 4, 6], [1, 2, 3]):
        for al in range(n):
            for be in range(n):
                if (be * m) % n:
                    continue
                M = DeterministicMDP.affine(n, m, al, be)
                C = M.as_code()
                fr = M.flattening_ranks()
                assert [C.cut_rank([v]) for v in range(3)] == [fr["s"], fr["a"], fr["s'"]]


def test_non_homomorphic_mdp_not_determined():
    M = DeterministicMDP(np.array([[0, 1], [0, 0], [2, 1]]))
    assert M.as_code() is None
    with pytest.raises(NotDetermined):
        M.H()


def test_bisimulation_quotient_lowers_H():
    # thesis Prop. `prop:rl-basic` (3): f = s + a mod 4, phi = mod 2 is a bisimulation
    from atg_rl.rl.tabular import DeterministicMDP

    f = DeterministicMDP.affine(4, 4, 1, 1)
    q = DeterministicMDP.affine(2, 4, 1, 1)  # quotient: (s mod 2) + a mod 2
    assert all(q.f[s % 2, a] == f.f[s, a] % 2 for s in range(4) for a in range(4))
    assert q.H() < f.H()
