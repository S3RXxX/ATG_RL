"""Tests for Phase 3 two-agent common-payoff games (thesis Prop. prop:logrank-comm)."""

import math

import numpy as np
import pytest

from atg_rl.marl.matrix_games import CommonPayoffGame


def eq_game(n: int) -> CommonPayoffGame:
    F = (np.arange(n)[:, None] == np.arange(n)[None, :]).astype(int)
    return CommonPayoffGame.from_functions(F, F, 2, 2)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_equality_communication_complexity(n):
    # both agents must learn EQ(x, y): D = ceil(log2 n) + 1 (classical; one output already
    # needs it, and "send x, reply the bit" achieves it)
    assert eq_game(n).communication_complexity() == math.ceil(math.log2(n)) + 1


def test_decomposable_game_needs_no_communication():
    nX, nY = 3, 4
    F1 = np.repeat(np.arange(nX)[:, None] % 2, nY, axis=1)  # depends on x only
    F2 = np.repeat(np.arange(nY)[None, :] % 3, nX, axis=0)  # depends on y only
    g = CommonPayoffGame.from_functions(F1, F2, 2, 3)
    assert g.communication_complexity() == 0
    assert g.zero_communication_possible()
    lr, _ = g.min_log_rank()
    assert lr == pytest.approx(0.0)


@pytest.mark.parametrize("seed", range(25))
def test_log_rank_lower_bounds_communication(seed):
    rng = np.random.default_rng(seed)
    nX, nY = int(rng.integers(2, 4)), int(rng.integers(2, 4))
    g = CommonPayoffGame.random(nX, nY, 2, 2, rng)
    if g.n_selections() > 5000:
        pytest.skip("too many selections")
    D = g.communication_complexity()
    lr, _ = g.min_log_rank()
    assert lr / math.log(2) <= D + 1e-9  # Proposition: H / (l ln 2) <= D
    # zero communication  <=>  some optimal selection has rank 1  <=>  H = 0
    assert (D == 0) == (abs(lr) < 1e-12)


def test_H_scales_with_distance():
    g = eq_game(3)
    sigma = next(g.selections())
    assert g.H(sigma, 2.5) == pytest.approx(2.5 * g.H(sigma, 1.0))


def test_equality_rank():
    # M_sigma for EQ_n: block a1 = a2 = 1 is I_n, block a1 = a2 = 0 is J - I (invertible
    # for n >= 2), other blocks zero: rank 2n, so log2 rank = log2 n + 1 <= D, with
    # equality iff n is a power of two
    for n in (2, 3, 4, 5):
        g = eq_game(n)
        sigma = next(g.selections())
        assert round(math.exp(g.H(sigma))) == 2 * n
