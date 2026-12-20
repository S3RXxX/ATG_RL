"""Centered label tensors (placed {0,1}-tensors) and the few functional values
that the ATG axioms determine exactly.

Source: [ERH] Sec. 4.1, Definition 4.1 (centered label tensors), Sec. 4.2
(functionals), Sec. 5.1 (excess per output), Sec. 2.7 (single-output toy).
See ``notes/atg_core.md`` for the verified statements.

What is and is not computable
-----------------------------
The geometric tensor functional H (and its residue-field analogue J) is an
*abstract* functional whose existence is claimed in [ERH]/[EUC]; no algorithm
for evaluating it on arbitrary tensors is given.  The axioms do pin it down on
shared labels (GHZ tensors):  H(D_S(r)) = W(S) log r  [ERH, Sec. 4.2],
[EUC, Thm. 1.1(1), Thm. 5.3].  This module therefore evaluates H only on label
tensors that reduce to a single shared label, and raises
:class:`NotDetermined` otherwise.  Do not extend that silently.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .geometry import DirectionMeasure, as_points, mean_width

ORIGIN = (0.0, 0.0)
D = (1.0, 0.0)  # the point D = (1, 0) of [ERH, Sec. 4.2]

__all__ = [
    "ORIGIN",
    "CenteredLabelTensor",
    "D",
    "Leg",
    "NotDetermined",
    "excess_per_output_shared_label",
]


class NotDetermined(NotImplementedError):  # noqa: N818 (name mirrors the maths)
    """The ATG axioms (as extracted so far) do not determine this value."""


@dataclass(frozen=True)
class Leg:
    """One leg e_{f(i)} of a centered label tensor, placed at ``point``."""

    name: str
    values: tuple[Hashable, ...]
    point: tuple[float, float]

    def is_injective(self) -> bool:
        return len(set(self.values)) == len(self.values)

    def is_constant(self) -> bool:
        return len(set(self.values)) <= 1


def _pt(p: Sequence[float]) -> tuple[float, float]:
    arr = as_points(p)[0]
    return (float(arr[0]), float(arr[1]))


@dataclass
class CenteredLabelTensor:
    """T = sum_{i in I} e_i (x) (x)_a e_{f_a(i)}, with the label leg e_i at O.

    ``n_labels`` = |I|; labels are 0..n-1.  Each further leg carries a signal
    f_a : I -> alphabet and sits at a point of R^2 (possibly O).
    """

    n_labels: int
    legs: list[Leg] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.n_labels < 1:
            raise ValueError("label set must be non-empty")
        for leg in self.legs:
            self._check(leg)

    def _check(self, leg: Leg) -> None:
        if len(leg.values) != self.n_labels:
            raise ValueError(
                f"leg {leg.name!r} has {len(leg.values)} values, expected {self.n_labels}"
            )

    # -- construction -------------------------------------------------------
    def with_leg(
        self, name: str, values: Sequence[Hashable], point: Sequence[float]
    ) -> CenteredLabelTensor:
        """Append a leg e_{values(i)} at ``point`` ("copying" a signal, [ERH, Sec. 2.4])."""
        leg = Leg(name, tuple(values), _pt(point))
        self._check(leg)
        return CenteredLabelTensor(self.n_labels, [*self.legs, leg])

    # -- structure -----------------------------------------------------------
    def points(self) -> list[tuple[float, float]]:
        """All occupied points, the label leg's O first."""
        pts = [ORIGIN]
        for leg in self.legs:
            if leg.point not in pts:
                pts.append(leg.point)
        return pts

    def _keys_at(self, point: tuple[float, float]) -> list[tuple]:
        """Basis index available at ``point`` for each label i."""
        at = [leg for leg in self.legs if leg.point == point]
        keys = []
        for i in range(self.n_labels):
            k: tuple = tuple(leg.values[i] for leg in at)
            if point == ORIGIN:
                k = (i, *k)
            keys.append(k)
        return keys

    def holds_at(self, signal: Sequence[Hashable], point: Sequence[float]) -> bool:
        """A point holds a signal if the signal is a function of the basis
        indices available there [ERH, Def. 4.1]."""
        keys = self._keys_at(_pt(point))
        seen: dict[tuple, Hashable] = {}
        for k, s in zip(keys, signal, strict=True):
            if k in seen and seen[k] != s:
                return False
            seen[k] = s
        return True

    def holds_on(self, signal: Sequence[Hashable], vertices: Sequence[Sequence[float]]) -> bool:
        """A polytope holds a signal if all its vertices do [ERH, Def. 4.1]."""
        return all(self.holds_at(signal, v) for v in vertices)

    def shared_label_support(self) -> list[tuple[float, float]] | None:
        """If T is, up to local relabelling and removal of trivial legs, the
        shared label D_S(n) of [ERH, Sec. 4.1], return S; else None.

        Sufficient condition used: every leg is injective in i (so its basis
        index determines the label) or constant in i (a trivial factor).
        """
        S = [ORIGIN]
        for leg in self.legs:
            if leg.is_constant() and self.n_labels > 1:
                continue
            if not leg.is_injective():
                return None
            if leg.point not in S:
                S.append(leg.point)
        return S

    # -- functional values fixed by the axioms -------------------------------
    def H(self, mu: DirectionMeasure | None = None, base: float | None = None) -> float:
        """Value of any geometric tensor functional on T, *when determined*.

        Implemented only for shared labels: H(D_S(n)) = W(S) log n
        ([ERH, Sec. 4.2]: "the direct-sum rule now gives W(S) log r for D_S(r)
        for both functionals").  The same value is returned for J.
        """
        S = self.shared_label_support()
        if S is None:
            raise NotDetermined(
                "H is fixed by the axioms only on shared labels; this tensor is not one"
            )
        logn = math.log(self.n_labels) if base is None else math.log(self.n_labels, base)
        return mean_width(np.array(S), mu) * logn


def excess_per_output_shared_label(
    T: CenteredLabelTensor,
    output_names: Sequence[str],
    final_point: Sequence[float] = (D[0] / 100.0, D[1] / 100.0),
    mu: DirectionMeasure | None = None,
) -> float:
    """e(T) = (J(T^+) - H(T) - B_low) / n  [ERH, eq. (5.1)] in the special
    case with *no low signals* (B_low = 0) where T and T^+ are shared labels.

    T^+ appends a final copy of every output at ``final_point`` (D/100 in
    [ERH]).  Raises :class:`NotDetermined` outside this case.
    """
    if not output_names:
        raise ValueError("need at least one output (n >= 1)")
    by_name = {leg.name: leg for leg in T.legs}
    Tplus = T
    for j, name in enumerate(output_names):
        leg = by_name[name]
        Tplus = Tplus.with_leg(f"{name}^final[{j}]", leg.values, final_point)
    return (Tplus.H(mu) - T.H(mu) - 0.0) / len(output_names)
