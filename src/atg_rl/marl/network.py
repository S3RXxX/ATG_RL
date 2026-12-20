"""Distance-weighted network protocols for three agents (Phase 3, decision D9).

A protocol has a *fixed schedule*: a sequence of one-bit messages, each with a sender i and
a receiver set R (a single agent j for point-to-point; both others for a broadcast). The
content of a message is a function of the sender's view (own input and bits received so
far). At the end agent v outputs a_v as a function of its view. The protocol solves u if
the joint output is in Opt(x) for every x.

Cost of a bit = W({P_i} u R) (ours): the edge length d_ij for point-to-point, W(S) for a
broadcast. C(u) = least total cost. Thesis Proposition `prop:network`:
    H(T_sigma) <= (ln 2) C   and   sum_v c_v log2 r_v(sigma) <= C
for the selection sigma induced by any such protocol.

The search is exact over views: a state is, for each agent, the partition of the input
profiles into its view classes; a message from i refines the receivers' partitions by a
union of i's classes. Dijkstra over states (tiny games only).
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from ..codes import triangle_coefficients
from ..geometry import mean_width
from ..rl.tabular import UNIT_TRIANGLE
from .three_agent import ThreeAgentGame

__all__ = ["bit_costs", "cut_bound", "min_cut_bound", "network_cost"]


def _canon(labels) -> tuple[int, ...]:
    """Relabel a partition (class id per profile) by order of first appearance."""
    seen: dict[int, int] = {}
    return tuple(seen.setdefault(c, len(seen)) for c in labels)


def bit_costs(points=UNIT_TRIANGLE, broadcast: bool = False) -> dict:
    """Messages (sender, receivers) -> cost W({P_sender} u receivers)."""
    P = np.asarray(points, float).reshape(3, 2)
    out = {}
    for i in range(3):
        others = [j for j in range(3) if j != i]
        for j in others:
            out[i, (j,)] = float(np.linalg.norm(P[i] - P[j]))
        if broadcast:
            out[i, tuple(others)] = mean_width(P)
    return out


def _solvable(game: ThreeAgentGame, parts) -> bool:
    """Exist g_v : classes of v -> A_v with (g_0, g_1, g_2) in Opt(x) for all profiles x."""
    profiles = game.profiles
    assign: list[dict[int, int]] = [{}, {}, {}]

    def rec(k: int) -> bool:
        if k == len(profiles):
            return True
        x = profiles[k]
        cls = [parts[v][k] for v in range(3)]
        for a in game.opt[x]:
            ok, added = True, []
            for v in range(3):
                cur = assign[v].get(cls[v])
                if cur is None:
                    assign[v][cls[v]] = a[v]
                    added.append(v)
                elif cur != a[v]:
                    ok = False
                    break
            if ok and rec(k + 1):
                return True
            for v in added:
                del assign[v][cls[v]]
        return False

    return rec(0)


def network_cost(
    game: ThreeAgentGame,
    points=UNIT_TRIANGLE,
    broadcast: bool = False,
    max_cost: float = math.inf,
) -> float:
    """Exact least cost C(u) of a fixed-schedule protocol (math.inf if above max_cost)."""
    costs = bit_costs(points, broadcast)
    start = tuple(_canon(x[v] for x in game.profiles) for v in range(3))
    dist = {start: 0.0}
    heap = [(0.0, start)]
    while heap:
        c, parts = heapq.heappop(heap)
        if c > dist.get(parts, math.inf) + 1e-12:
            continue
        if _solvable(game, parts):
            return c
        for (i, R), w in costs.items():
            nc = c + w
            if nc > max_cost + 1e-12:
                continue
            k = max(parts[i]) + 1  # number of view classes of the sender
            # nontrivial bits = unions of sender classes, up to complement (class 0 -> bit 0)
            for mask in range(1, 2 ** (k - 1)):
                bit = [0, *((mask >> (cl - 1)) & 1 for cl in range(1, k))]
                msg = [bit[cl] for cl in parts[i]]
                new = list(parts)
                changed = False
                for j in R:
                    refined = _canon(zip(parts[j], msg, strict=True))
                    if refined != parts[j]:
                        new[j] = refined
                        changed = True
                if not changed:
                    continue
                key = tuple(new)
                if nc < dist.get(key, math.inf) - 1e-12:
                    dist[key] = nc
                    heapq.heappush(heap, (nc, key))
    return math.inf


def cut_bound(game: ThreeAgentGame, sigma, points=UNIT_TRIANGLE) -> float:
    """sum_v c_v log2 r_v(sigma): lower bound on the cost of any protocol inducing sigma."""
    c = triangle_coefficients(points)
    return float(
        sum(cv * math.log2(r) for cv, r in zip(c, game.flattening_ranks(sigma), strict=True))
    )


def min_cut_bound(game: ThreeAgentGame, points=UNIT_TRIANGLE) -> float:
    return min(cut_bound(game, s, points) for s in game.selections())
