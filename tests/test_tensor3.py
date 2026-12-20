import math

import numpy as np
import pytest

from atg_rl.rl.tabular import UNIT_TRIANGLE
from atg_rl.tensor3 import _flat_rank, bounds3, components, soft

LN2 = math.log(2)
W = 1.5


def cut_value(sup):
    return 0.5 * sum(math.log(_flat_rank(frozenset(sup), k)) for k in range(3))


def test_soft():
    assert soft([0.0, 0.0], W) == pytest.approx(W * LN2)
    assert soft([1.0], W) == 1.0
    assert soft([1.0, 2.0], 0) == 2.0


def test_components():
    sup = {(0, 0, 0), (1, 1, 0), (2, 2, 1), (3, 3, 2)}
    assert sorted(len(c) for c in components(sup)) == [1, 1, 2]


def test_direct_sum_of_two_matrices_below_cut_value():
    # I_2 on legs (0,1) with a vector at leg 2, plus I_2 on legs (1,2) with a vector at leg 0
    sup = {(0, 0, 0), (1, 1, 0), (2, 2, 1), (2, 3, 2)}
    b = bounds3(sup, UNIT_TRIANGLE)
    assert b.exact and b.n_components == 2
    assert b.lower == pytest.approx((W + 1) * LN2)  # = W log(2 * 2^(1/W))
    assert cut_value(sup) == pytest.approx(math.log(6))
    assert b.upper < cut_value(sup)  # thesis Prop. `prop:direct-sum-cut`


def test_ghz_and_slices_exact():
    assert bounds3({(i, i, i) for i in range(3)}, UNIT_TRIANGLE).lower == pytest.approx(
        W * math.log(3)
    )
    b = bounds3({(i, i, 0) for i in range(3)}, UNIT_TRIANGLE)
    assert b.exact and b.upper == pytest.approx(math.log(3))


def test_w_state():
    b = bounds3({(1, 0, 0), (0, 1, 0), (0, 0, 1)}, UNIT_TRIANGLE)
    assert b.lower == pytest.approx(LN2)  # contraction
    assert b.upper == pytest.approx(math.sqrt(3) * LN2)  # route via the centre


@pytest.mark.parametrize("seed", range(40))
def test_lower_never_exceeds_cut_value(seed):
    # Hoelder: every certified lower bound is <= sum_v c_v log r_v (thesis Prop.)
    rng = np.random.default_rng(seed)
    n = rng.integers(2, 5, size=3)
    sup = {tuple(int(rng.integers(0, n[i])) for i in range(3)) for _ in range(rng.integers(2, 9))}
    b = bounds3(sup, UNIT_TRIANGLE, seed=seed)
    assert b.lower <= b.upper + 1e-9
    assert b.lower <= cut_value(sup) + 1e-9


def test_non_equilateral_slice():
    pts = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
    b = bounds3({(0, 0, 0), (1, 1, 0)}, pts)  # I_2 on legs 0, 1 at distance 3
    assert b.exact and b.lower == pytest.approx(3 * LN2)
