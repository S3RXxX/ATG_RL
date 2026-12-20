import math

import numpy as np
import pytest

from atg_rl.marl.network import bit_costs, cut_bound, min_cut_bound, network_cost
from atg_rl.marl.three_agent import ThreeAgentGame

LN2 = math.log(2)


def _game(rule):
    g = np.indices((2, 2, 2))
    F = [np.broadcast_to(rule(i, *g), (2, 2, 2)) for i in range(3)]
    return ThreeAgentGame.from_functions(F, (2, 2, 2))


CASES = {
    # name: (rule, point-to-point cost, cost with broadcasts, cut bound = H/ln2)
    "cycle": (lambda i, a, b, c: (b, c, a)[i], 3, 3, 3),
    "broadcast": (lambda i, a, b, c: a, 2, 1.5, 1.5),
    "parity to one": (lambda i, a, b, c: (0 * a, 0 * a, (a + b) % 2)[i], 2, 2, 1.5),
    "parity to all": (lambda i, a, b, c: (a + b + c) % 2, 4, 3.5, 3),
}


@pytest.mark.parametrize("name", CASES)
def test_examples(name):
    rule, c_p2p, c_bc, cut = CASES[name]
    g = _game(rule)
    (s,) = list(g.selections())
    assert network_cost(g) == pytest.approx(c_p2p)
    assert network_cost(g, broadcast=True) == pytest.approx(c_bc)
    assert cut_bound(g, s) == pytest.approx(cut)
    assert g.H(s) / LN2 == pytest.approx(cut)  # codes: H equals the cut bound


def test_bit_costs_are_widths():
    c = bit_costs(broadcast=True)
    assert c[0, (1,)] == pytest.approx(1.0)
    assert c[0, (1, 2)] == pytest.approx(1.5)
    assert len(c) == 9


def test_zero_cost_iff_zero_communication():
    g = _game(lambda i, a, b, c: (a, b, c)[i])
    assert network_cost(g) == 0 and g.zero_communication_possible()


def _random_games(k, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < k:
        g = ThreeAgentGame.random((2, 2, 2), (2, 2, 2), rng)
        if g.n_selections() <= 256:
            out.append(g)
    return out


@pytest.mark.parametrize("g", _random_games(8))
def test_cut_bound_and_orderings(g):
    p2p = network_cost(g, max_cost=6)
    bc = network_cost(g, broadcast=True, max_cost=6)
    assert bc <= p2p + 1e-9  # more message types can only help
    assert min_cut_bound(g) <= bc + 1e-9  # Prop. network (2)


def test_non_equilateral_triangle():
    pts = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    g = _game(lambda i, a, b, c: (0 * a, a, 0 * a)[i])  # agent 1 needs x_0
    (s,) = list(g.selections())
    assert network_cost(g, pts) == pytest.approx(2.0)  # one bit along an edge of length 2
    assert cut_bound(g, s, pts) == pytest.approx(2.0)
    assert g.H(s, pts) / LN2 == pytest.approx(2.0)
