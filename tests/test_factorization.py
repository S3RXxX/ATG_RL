import numpy as np
import pytest

from atg_rl.marl.factorization import (
    qmix_representable,
    strong_igm,
    vdn_representable,
    weak_igm,
)
from atg_rl.marl.matrix_games import CommonPayoffGame
from atg_rl.marl.three_agent import ThreeAgentGame

# [Son et al. 2019, Sec. 3.5, Table 1(a)]: single-state matrix game
QTRAN_GAME = np.array([[8, -12, -12], [-12, 0, 0], [-12, 0, 0]], dtype=float)


def single_state(M):
    return np.asarray(M, float)[None, None]  # |T_1| = |T_2| = 1


def test_qtran_matrix_game():
    Q = single_state(QTRAN_GAME)
    assert not vdn_representable(Q, 2)
    assert not qmix_representable(Q, 2)  # non-monotone (thesis Remark)
    assert strong_igm(Q, 2) and weak_igm(Q, 2)  # unique optimum (A, A)
    g = CommonPayoffGame(Q.reshape(1, 1, 3, 3))
    assert g.min_log_rank()[0] == 0.0  # the greedy tensor has H = 0


def test_class_examples():
    additive = single_state([[0, 1], [2, 3]])
    monotone = single_state([[0, 1], [1, 3]])  # not additive: 0 + 3 != 1 + 1
    assert vdn_representable(additive, 2) and qmix_representable(additive, 2)
    assert not vdn_representable(monotone, 2) and qmix_representable(monotone, 2)
    # max-mixing is monotone but its argmax set {(0,1),(1,0),(1,1)} is not a product
    maxmix = single_state([[0, 1], [1, 1]])
    assert qmix_representable(maxmix, 2) and not strong_igm(maxmix, 2) and weak_igm(maxmix, 2)


def test_partial_observability_breaks_igm():
    # agents must both play [x = y] (equality game with private bits)
    Q = np.zeros((2, 2, 2, 2))
    for x in range(2):
        for y in range(2):
            Q[x, y, int(x == y), int(x == y)] = 1
    assert not weak_igm(Q, 2) and not qmix_representable(Q, 2)
    g = CommonPayoffGame(Q)
    assert g.min_log_rank()[0] > 0 and g.communication_complexity() == 2


def test_vdn_local_histories():
    rng = np.random.default_rng(0)
    Q1, Q2 = rng.normal(size=(3, 2)), rng.normal(size=(2, 3))
    Q = Q1[:, None, :, None] + Q2[None, :, None, :]
    assert vdn_representable(Q, 2) and qmix_representable(Q, 2) and strong_igm(Q, 2)
    Q[0, 0, 0, 0] += 1.0
    assert not vdn_representable(Q, 2)


@pytest.mark.parametrize("seed", range(20))
def test_hierarchy_and_greedy_tensor_two_agents(seed):
    rng = np.random.default_rng(seed)
    g = CommonPayoffGame.random(2, 2, 2, 2, rng)
    Q = g.u
    vdn, qmix, s_igm, w_igm = (
        vdn_representable(Q, 2),
        qmix_representable(Q, 2),
        strong_igm(Q, 2),
        weak_igm(Q, 2),
    )
    assert (not vdn or qmix) and (not qmix or w_igm) and (not s_igm or w_igm)
    if g.n_selections() <= 4096:
        assert w_igm == (g.min_log_rank()[0] == 0.0)
    assert w_igm == g.zero_communication_possible()


@pytest.mark.parametrize("seed", range(6))
def test_weak_igm_three_agents(seed):
    rng = np.random.default_rng(seed)
    g = ThreeAgentGame.random((2, 2, 2), (2, 2, 2), rng)
    w = weak_igm(g.u, 3)
    assert w == g.zero_communication_possible()
    if qmix_representable(g.u, 3):
        assert w
    if g.n_selections() <= 256:
        best = min(max(g.flattening_ranks(s)) for s in g.selections())
        assert w == (best == 1)
