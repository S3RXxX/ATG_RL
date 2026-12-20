import math

import numpy as np
import pytest

from atg_rl.geometry import mean_width
from atg_rl.marl.three_agent import ThreeAgentGame, max_unit_restriction
from atg_rl.placed_tensor import NotDetermined
from atg_rl.rl.tabular import UNIT_TRIANGLE

LN2 = math.log(2)
W_TRI = mean_width(UNIT_TRIANGLE)


def _game(rule, n=2):
    grid = np.indices((n,) * 3)
    F = [np.broadcast_to(rule(i, *grid), (n,) * 3) for i in range(3)]
    return ThreeAgentGame.from_functions(F, (n,) * 3)


def _only(game):
    (s,) = list(game.selections())
    return s


def test_unit_triangle_width():
    assert W_TRI == pytest.approx(1.5)


def test_cyclic_game_is_three_wires():
    # a_0 = x_1, a_1 = x_2, a_2 = x_0: each agent needs one neighbour's bit
    g = _game(lambda i, a, b, c: (b, c, a)[i])
    s = _only(g)
    assert g.flattening_ranks(s) == (4, 4, 4)
    assert g.H(s) == pytest.approx(3 * LN2)  # = three unit wires carrying one bit
    assert g.communication_complexity() == 3
    b = g.h_bounds(s)
    assert b.lower == pytest.approx(b.upper)
    assert b.upper_parts["route via Fermat point"] > 3 * LN2


def test_broadcast_game_is_ghz():
    # everybody plays x_0: T_sigma is equivalent to the unit tensor <2>
    g = _game(lambda i, a, b, c: a)
    s = _only(g)
    assert g.flattening_ranks(s) == (2, 2, 2)
    assert g.H(s) == pytest.approx(W_TRI * LN2)
    # the unit-tensor bound alone already gives the exact value
    assert g.h_bounds(s).lower_parts["unit tensor"] == pytest.approx(W_TRI * LN2)
    assert g.communication_complexity() == 1  # tight: H = W ln2 D


def test_parity_sum_game():
    # every agent must output x_0 + x_1 + x_2 mod 2
    g = _game(lambda i, a, b, c: (a + b + c) % 2)
    s = _only(g)
    assert g.as_code(s) is not None
    assert g.H(s) <= W_TRI * LN2 * g.communication_complexity() + 1e-12


def test_non_coset_not_determined():
    g = _game(lambda i, a, b, c: (a * b, 0, 0)[i])  # AND is not affine
    s = _only(g)
    assert g.as_code(s) is None
    with pytest.raises(NotDetermined):
        g.H(s)


def test_unit_restriction_examples():
    assert max_unit_restriction({(0, 0, 0), (1, 1, 1)}) == 2
    assert max_unit_restriction({(1, 0, 0), (0, 1, 0), (0, 0, 1)}) == 1  # W state
    assert max_unit_restriction({(i, i, i) for i in range(4)} | {(0, 1, 2)}) == 3


@pytest.mark.parametrize("seed", range(12))
def test_bounds_bracket_codes(seed):
    rng = np.random.default_rng(seed)
    A = rng.integers(0, 2, size=(3, 3))
    c = rng.integers(0, 2, size=3)
    g = _game(lambda i, a, b, cc: (A[i, 0] * a + A[i, 1] * b + A[i, 2] * cc + c[i]) % 2)
    s = _only(g)
    h = g.H(s)
    b = g.h_bounds(s)
    lo = max(v for k, v in b.lower_parts.items() if k != "code")
    hi = min(v for k, v in b.upper_parts.items() if k != "code")
    assert lo - 1e-9 <= h <= hi + 1e-9
    # three-point proposition on the unit triangle: H = (1/2) sum log r_v
    assert h == pytest.approx(0.5 * sum(math.log(r) for r in g.flattening_ranks(s)))
    assert h <= W_TRI * LN2 * g.communication_complexity() + 1e-9


def _random_games(k, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < k:
        g = ThreeAgentGame.random((2, 2, 2), (2, 2, 2), rng)
        if g.n_selections() <= 512:
            out.append(g)
    return out


@pytest.mark.parametrize("g", _random_games(15))
def test_proposition_consequences(g):
    D = g.communication_complexity()
    best_rank = math.inf
    best_lower = math.inf
    for s in g.selections():
        best_rank = min(best_rank, max(g.flattening_ranks(s)))
        best_lower = min(best_lower, g.h_bounds(s, unit=False).lower)
    assert math.log2(best_rank) <= D + 1e-12  # flattening ranks <= 2^D
    assert best_lower <= W_TRI * LN2 * D + 1e-9  # lower <= H <= W ln2 D
    # zero communication <=> some selection is a product <=> min H = 0
    assert (D == 0) == (best_rank == 1) == (best_lower == 0.0)
