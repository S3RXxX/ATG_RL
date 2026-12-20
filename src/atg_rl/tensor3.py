"""Bounds on H for 0/1 tensors with three placed legs (thesis Prop. `prop:sharp-bounds`).

A 0/1 tensor is given by its support, a set of triples t = (t_0, t_1, t_2) of coordinates;
leg k sits at the point P_k (three distinct points, S = {P_0, P_1, P_2}, W = W(S)).
Every bound holds for every geometric tensor functional obeying [ERH, Sec. 4.2]:

* direct sums on S combine values by soft_W(c_j) = W log sum_j exp(c_j / W)  (exact);
* adding tensors in the same spaces: H(sum_j T_j) <= soft_W(H(T_j))  [ERH eq. (4.2)];
* movement bound [ERH eq. (4.1)]; local maps do not increase H; matrices, shared labels.

Main tools (ours, from those rules):
1. a tensor is the direct sum of its connected components (entries linked when they share
   a coordinate on some leg), so H(T) = soft_W(H(components));
2. upper: partition the support into "slice pieces" (one leg constant), each a matrix with
   a vector leg, and fold softly; the partition is optimised by local search;
3. lower: restrict by coordinate projections, then split into components and combine
   lower bounds softly;
4. exact pieces: one leg constant (a matrix), or a permuted diagonal (a shared label).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .codes import exact_rank
from .geometry import mean_width

__all__ = ["Bounds3", "bounds3", "components", "soft"]

Triple = tuple[int, int, int]


def soft(values: Iterable[float], w: float) -> float:
    vals = [v for v in values if v != -math.inf]
    if not vals:
        return -math.inf
    if w == 0:
        return max(vals)
    m = max(vals)
    return m + w * math.log(sum(math.exp((v - m) / w) for v in vals))


def components(support: Iterable[Triple]) -> list[frozenset[Triple]]:
    """Connected components: entries are linked when they share a coordinate on a leg."""
    support = list(support)
    parent = list(range(len(support)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict[tuple[int, int], int] = {}
    for i, t in enumerate(support):
        for k in range(3):
            j = first.setdefault((k, t[k]), i)
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
    groups: dict[int, set[Triple]] = {}
    for i, t in enumerate(support):
        groups.setdefault(find(i), set()).add(t)
    return [frozenset(g) for g in groups.values()]


def _matrix(block: Iterable[Triple], v: int, w: int) -> np.ndarray:
    block = list(block)
    rows = sorted({t[v] for t in block})
    cols = sorted({t[w] for t in block})
    ri = {c: i for i, c in enumerate(rows)}
    ci = {c: i for i, c in enumerate(cols)}
    M = np.zeros((len(rows), len(cols)), dtype=np.int64)
    for t in block:
        M[ri[t[v]], ci[t[w]]] += 1
    return M


@lru_cache(maxsize=200_000)
def _pair_rank(block: frozenset[Triple], v: int, w: int) -> int:
    """Rank of the matrix on legs v, w obtained by summing over the third leg."""
    return exact_rank(_matrix(block, v, w))


@lru_cache(maxsize=200_000)
def _flat_rank(block: frozenset[Triple], k: int) -> int:
    """Rank of the 0/1 tensor across leg k | other two legs."""
    block = list(block)
    rows = sorted({t[k] for t in block})
    others = [j for j in range(3) if j != k]
    cols = sorted({(t[others[0]], t[others[1]]) for t in block})
    ri = {c: i for i, c in enumerate(rows)}
    ci = {c: i for i, c in enumerate(cols)}
    M = np.zeros((len(rows), len(cols)), dtype=np.int64)
    for t in block:
        M[ri[t[k]], ci[t[others[0]], t[others[1]]]] = 1
    return exact_rank(M)


class _Geom:
    def __init__(self, points):
        self.P = np.asarray(points, float).reshape(3, 2)
        self.W = mean_width(self.P)
        self.d = [
            [float(np.linalg.norm(self.P[i] - self.P[j])) for j in range(3)] for i in range(3)
        ]

    def other(self, z: int) -> tuple[int, int]:
        v, w = (k for k in range(3) if k != z)
        return v, w


def _exact(block: frozenset[Triple], g: _Geom) -> float | None:
    """Exact value for a slice (one leg constant) or a permuted diagonal; else None."""
    for z in range(3):
        if len({t[z] for t in block}) == 1:
            v, w = g.other(z)
            return g.d[v][w] * math.log(_pair_rank(block, v, w))
    if all(len({t[k] for t in block}) == len(block) for k in range(3)):
        return g.W * math.log(len(block))
    return None


def _contraction_lower(block: frozenset[Triple], g: _Geom, rng) -> float:
    """max_z d_vw log rank(T x_z xi) for a random integer covector xi (any xi is valid)."""
    best = 0.0
    for z in range(3):
        v, w = g.other(z)
        coords = sorted({t[z] for t in block})
        xi = {
            c: int(x) for c, x in zip(coords, rng.integers(1, 10**6, size=len(coords)), strict=True)
        }
        rows = sorted({t[v] for t in block})
        cols = sorted({t[w] for t in block})
        ri = {c: i for i, c in enumerate(rows)}
        ci = {c: i for i, c in enumerate(cols)}
        M = np.zeros((len(rows), len(cols)), dtype=object)
        for t in block:
            M[ri[t[v]], ci[t[w]]] += xi[t[z]]
        best = max(best, g.d[v][w] * math.log(exact_rank(M)))
    return best


def _movement_lower(block: frozenset[Triple], g: _Geom) -> float:
    """Move leg v onto leg w: H >= d_wz log r_z - d_vw log r_v  [ERH eq. (4.1)]."""
    r = [_flat_rank(block, k) for k in range(3)]
    best = 0.0
    for v in range(3):
        for w in range(3):
            if v == w:
                continue
            z = 3 - v - w
            best = max(best, g.d[w][z] * math.log(r[z]) - g.d[v][w] * math.log(r[v]))
    return best


def _route_upper(block: frozenset[Triple], g: _Geom) -> float:
    from .rl.bounds import _fermat_route

    r = [_flat_rank(block, k) for k in range(3)]
    if max(r) == 1:
        return 0.0
    val, _ = _fermat_route(g.P, [math.log(x) for x in r])
    return val


def _partition_upper(block: frozenset[Triple], g: _Geom, sweeps: int = 4) -> float:
    """Soft folding over a partition of the support into slice pieces (local search)."""
    entries = sorted(block)

    def piece_value(z: int, members: frozenset[Triple]) -> float:
        v, w = g.other(z)
        return g.d[v][w] * math.log(_pair_rank(members, v, w))

    def objective(assign: list[int]) -> float:
        pieces: dict[tuple[int, int], set[Triple]] = {}
        for t, z in zip(entries, assign, strict=True):
            pieces.setdefault((z, t[z]), set()).add(t)
        return sum(math.exp(piece_value(z, frozenset(m)) / g.W) for (z, _), m in pieces.items())

    best_assign, best_obj = None, math.inf
    for z0 in range(3):
        a = [z0] * len(entries)
        obj = objective(a)
        for _ in range(sweeps):
            improved = False
            for i in range(len(entries)):
                for z in range(3):
                    if z == a[i]:
                        continue
                    old = a[i]
                    a[i] = z
                    o = objective(a)
                    if o < obj - 1e-12:
                        obj, improved = o, True
                    else:
                        a[i] = old
            if not improved:
                break
        if obj < best_obj:
            best_obj, best_assign = obj, list(a)
    assert best_assign is not None
    return g.W * math.log(best_obj)


def _block_bounds(block: frozenset[Triple], g: _Geom, rng) -> tuple[float, float]:
    ex = _exact(block, g)
    if ex is not None:
        return ex, ex
    lo = max(_contraction_lower(block, g, rng), _movement_lower(block, g), 0.0)
    up = min(_route_upper(block, g), _partition_upper(block, g))
    return lo, up


def _restriction_lower(support: frozenset[Triple], g: _Geom, rng, restarts: int = 4) -> float:
    """Greedy coordinate deletions; value = soft_W of lower bounds of the components."""

    def value(sup: frozenset[Triple]) -> float:
        if not sup:
            return -math.inf
        vals = []
        for c in components(sup):
            ex = _exact(c, g)
            vals.append(ex if ex is not None else _contraction_lower(c, g, rng))
        return soft(vals, g.W)

    best = value(support)
    coords = sorted({(k, t[k]) for t in support for k in range(3)})
    for rep in range(restarts):
        cur = support
        cur_val = value(cur)
        order = list(coords)
        if rep:
            rng.shuffle(order)
        while True:
            step = None
            for k, c in order:
                nxt = frozenset(t for t in cur if t[k] != c)
                if nxt and nxt != cur:
                    vv = value(nxt)
                    if vv > cur_val + 1e-12:
                        step, cur_val = nxt, vv
                        if rep:
                            break
            if step is None:
                break
            cur = step
        best = max(best, cur_val)
    return best


@dataclass
class Bounds3:
    lower: float
    upper: float
    n_components: int

    @property
    def exact(self) -> bool:
        return abs(self.upper - self.lower) < 1e-9


def bounds3(support: Iterable[Triple], points, seed: int = 0, restriction: bool = True) -> Bounds3:
    """Lower and upper bounds on H of the 0/1 tensor with this support at ``points``."""
    sup = frozenset(tuple(int(x) for x in t) for t in support)
    if not sup:
        return Bounds3(-math.inf, -math.inf, 0)
    g = _Geom(points)
    rng = np.random.default_rng(seed)
    comps = components(sup)
    pairs = [_block_bounds(c, g, rng) for c in comps]
    lower = soft([p[0] for p in pairs], g.W)
    upper = soft([p[1] for p in pairs], g.W)
    # whole-tensor alternatives (valid as well)
    upper = min(upper, _route_upper(sup, g))
    if restriction:
        lower = max(lower, _restriction_lower(sup, g, rng))
    return Bounds3(lower, upper, len(comps))
