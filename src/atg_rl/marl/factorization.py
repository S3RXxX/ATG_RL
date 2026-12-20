"""Value factorisation classes versus the greedy-action tensor (Phase 4, decision D11).

A one-step joint action-value table Q[tau_1..tau_n, u_1..u_n] (local histories tau_i, actions
u_i) is the payoff of a common-payoff game with private inputs, so the greedy-action tensor
T_sigma of Phase 3 applies. Classes (exact, finite tables):

* VDN [Sunehag et al. 2017, Sec. 3]: Q = sum_i Q_i(tau_i, u_i).
* QMIX [Rashid et al. 2018, Sec. 4, eqs. (4)-(5)]: Q(tau, u) = f_tau(Q_1(tau_1, u_1), ...,
  Q_n(tau_n, u_n)) with f_tau non-decreasing in each argument (f_tau may depend on the joint
  history / state, as the hypernetworks allow).
* strong IGM [Son et al. 2019, Def. 1]: argmax_u Q(tau, .) = prod_i argmax Q_i(tau_i, .).
* weak IGM (ours): some tuple of local functions g_i(tau_i) is a joint argmax at every tau,
  i.e. zero communication suffices; equivalently min_sigma H(T_sigma) = 0 (thesis Prop.
  `prop:igm`).
"""

from __future__ import annotations

from itertools import product

import numpy as np

__all__ = [
    "argmax_sets",
    "qmix_representable",
    "strong_igm",
    "vdn_representable",
    "weak_igm",
]


def _split(Q: np.ndarray, n: int):
    Q = np.asarray(Q, dtype=float)
    if Q.ndim != 2 * n:
        raise ValueError("Q must have shape (|T_1|..|T_n|, |U_1|..|U_n|)")
    return Q, Q.shape[:n], Q.shape[n:]


def argmax_sets(Q: np.ndarray, n: int, tol: float = 1e-9) -> dict:
    Q, nT, _ = _split(Q, n)
    out = {}
    for tau in product(*(range(k) for k in nT)):
        m = Q[tau].max()
        out[tau] = frozenset(
            tuple(int(v) for v in u) for u in zip(*np.nonzero(Q[tau] >= m - tol), strict=True)
        )
    return out


def vdn_representable(Q: np.ndarray, n: int, tol: float = 1e-9) -> bool:
    """Exact additive decomposition Q = sum_i Q_i(tau_i, u_i) (least squares, zero residual)."""
    Q, nT, nU = _split(Q, n)
    blocks = [(i, t, a) for i in range(n) for t in range(nT[i]) for a in range(nU[i])]
    col = {b: k for k, b in enumerate(blocks)}
    rows, rhs = [], []
    for tau in product(*(range(k) for k in nT)):
        for u in product(*(range(k) for k in nU)):
            r = np.zeros(len(blocks))
            for i in range(n):
                r[col[i, tau[i], u[i]]] = 1.0
            rows.append(r)
            rhs.append(Q[(*tau, *u)])
    A, b = np.array(rows), np.array(rhs)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    return bool(np.max(np.abs(A @ x - b)) <= tol * max(1.0, np.max(np.abs(b))))


def _weak_orders(k: int):
    """All weak orders on {0..k-1} as rank vectors (ties allowed), up to relabelling."""
    seen = set()
    for ranks in product(range(k), repeat=k):
        used = sorted(set(ranks))
        canon = tuple(used.index(r) for r in ranks)
        if canon not in seen:
            seen.add(canon)
            yield canon


def qmix_representable(Q: np.ndarray, n: int, tol: float = 1e-9) -> bool:
    """Exists Q_i and non-decreasing f_tau with Q(tau, u) = f_tau(Q_1(tau_1, u_1), ...).

    Only the weak order that Q_i(tau_i, .) induces on U_i matters. Given the orders, f_tau
    exists iff q(u) <= q(u') coordinatewise implies Q(tau, u) <= Q(tau, u') (equal points
    then get equal values, and a monotone extension of a monotone function on a finite set
    exists). Brute force over the orders (tiny tables only)."""
    Q, nT, nU = _split(Q, n)
    slots = [(i, t) for i in range(n) for t in range(nT[i])]
    orders = [list(_weak_orders(nU[i])) for i, _ in slots]
    taus = list(product(*(range(k) for k in nT)))
    us = list(product(*(range(k) for k in nU)))
    pairs = [(u, v) for u in us for v in us if u != v]
    for choice in product(*orders):
        rank = dict(zip(slots, choice, strict=True))
        ok = True
        for tau in taus:
            q = {u: tuple(rank[i, tau[i]][u[i]] for i in range(n)) for u in us}
            for u, v in pairs:
                if all(a <= b for a, b in zip(q[u], q[v], strict=True)) and (
                    Q[(*tau, *u)] > Q[(*tau, *v)] + tol
                ):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return True
    return False


def strong_igm(Q: np.ndarray, n: int, tol: float = 1e-9) -> bool:
    """argmax_u Q(tau, .) = prod_i O_i(tau_i) for non-empty sets O_i depending on tau_i only."""
    opt = argmax_sets(Q, n, tol)
    local: dict[tuple[int, int], frozenset] = {}
    for tau, S in opt.items():
        proj = [frozenset(u[i] for u in S) for i in range(n)]
        if len(S) != np.prod([len(p) for p in proj]):
            return False
        for i in range(n):
            if local.setdefault((i, tau[i]), proj[i]) != proj[i]:
                return False
    return True


def weak_igm(Q: np.ndarray, n: int, tol: float = 1e-9) -> bool:
    """Exist g_i(tau_i) with (g_1(tau_1), ..., g_n(tau_n)) in argmax Q(tau, .) for all tau."""
    opt = argmax_sets(Q, n, tol)
    taus = list(opt)
    assign: dict[tuple[int, int], int] = {}

    def rec(k: int) -> bool:
        if k == len(taus):
            return True
        tau = taus[k]
        for u in opt[tau]:
            added, ok = [], True
            for i in range(n):
                cur = assign.get((i, tau[i]))
                if cur is None:
                    assign[i, tau[i]] = u[i]
                    added.append((i, tau[i]))
                elif cur != u[i]:
                    ok = False
                    break
            if ok and rec(k + 1):
                return True
            for key in added:
                del assign[key]
        return False

    return rec(0)
