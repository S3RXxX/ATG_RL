"""Planar convex geometry for the non-arithmetic core of ATG.

Everything here is elementary convex geometry; nothing depends on the ATG
claims themselves.  The *conventions* (which measure, which logarithm) follow
the primary sources and are documented in ``notes/atg_core.md``:

* Support function  h_S(P) = max_{x in S} x . P            [ERH, Sec. 4.2]
* Width             W(S)   = \\int h_S d mu                  [ERH, Sec. 4.2]
* mu = "half arc length on the unit circle"                 [ERH, Sec. 4.2]
  so that W({x, y}) = |x - y| and, for a convex polygon,
  W = perimeter / 2 (a segment counted twice).  This equals the Gaussian
  mean width normalised to give a segment its length        [EUC, Sec. 5].
* Copy increment    (log q) (W(K u {V}) - W(K))
  = (log q) \\int (V . P - h_K(P))_+ d mu                    [ERH, eq. (5.1)]
  Exact for an independent q-valued shared (GHZ) label; only an *upper
  bound* on the increase of the functional in general        [EUC, Prop. 5.2].

[ERH] = openai/math, preprints/The-extended-Riemann-hypothesis-for-Dedekind-
        zeta-functions-December-11-2026 (section numbers of paper.pdf).
[EUC] = openai/math, preprints/Euclidean-geometry-in-the-asymptotic-spectrum-
        of-tensors-November-24-2026.

The measure is pluggable (:class:`DirectionMeasure`) so that alternative
choices can be explored; the default is the one verified from [ERH].
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

TWO_PI = 2.0 * math.pi

__all__ = [
    "HALF_ARC_LENGTH",
    "AtomicMeasure",
    "DensityMeasure",
    "DirectionMeasure",
    "PiecewiseConstantMeasure",
    "UniformMeasure",
    "as_points",
    "convex_hull",
    "copy_cost",
    "copy_cost_integral",
    "in_hull",
    "mean_width",
    "normal_cone_arcs",
    "perimeter",
    "support_function",
]


# ---------------------------------------------------------------------------
# Points and hulls
# ---------------------------------------------------------------------------


def as_points(points: ArrayLike) -> NDArray[np.float64]:
    """Return ``points`` as a non-empty float array of shape (n, 2)."""
    arr = np.asarray(points, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"expected planar points of shape (n, 2), got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("the point set must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("points must be finite")
    return arr


def _cross(o: NDArray, a: NDArray, b: NDArray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def convex_hull(points: ArrayLike, tol: float = 1e-12) -> NDArray[np.float64]:
    """Vertices of the convex hull, counter-clockwise, without repeated or
    collinear points (Andrew's monotone chain).

    Returns an array of shape (m, 2) with m = 1 (a point), m = 2 (a segment)
    or m >= 3 (a proper polygon).  ``tol`` is a relative tolerance used to
    discard (near-)collinear points; it is scaled by the squared diameter.
    """
    pts = as_points(points)
    uniq = np.unique(pts, axis=0)  # lexicographic sort by (x, y)
    if len(uniq) == 1:
        return uniq.copy()
    span = float(np.max(np.ptp(uniq, axis=0)))
    eps = tol * max(span, 1.0) ** 2

    def half(seq: Iterable[NDArray]) -> list[NDArray]:
        chain: list[NDArray] = []
        for p in seq:
            while len(chain) >= 2 and _cross(chain[-2], chain[-1], p) <= eps:
                chain.pop()
            chain.append(p)
        return chain

    lower = half(uniq)
    upper = half(uniq[::-1])
    hull = lower[:-1] + upper[:-1]
    return np.array(hull, dtype=float)


def perimeter(points: ArrayLike) -> float:
    """Perimeter of conv(points); a segment counts twice, a point is 0."""
    hull = convex_hull(points)
    if len(hull) == 1:
        return 0.0
    rolled = np.roll(hull, -1, axis=0)
    return float(np.sum(np.linalg.norm(rolled - hull, axis=1)))


def in_hull(point: ArrayLike, points: ArrayLike, tol: float = 1e-12) -> bool:
    """True iff ``point`` lies in conv(points) (boundary included, up to tol)."""
    p = as_points(point)[0]
    hull = convex_hull(points)
    scale = max(1.0, float(np.max(np.abs(np.vstack([hull, p[None, :]])))))
    eps = tol * scale**2
    if len(hull) == 1:
        return bool(np.linalg.norm(p - hull[0]) <= math.sqrt(eps))
    if len(hull) == 2:
        a, b = hull
        if abs(_cross(a, b, p)) > eps * max(1.0, float(np.linalg.norm(b - a))):
            return False
        t = float(np.dot(p - a, b - a) / np.dot(b - a, b - a))
        return -tol <= t <= 1.0 + tol
    m = len(hull)
    return all(_cross(hull[i], hull[(i + 1) % m], p) >= -eps for i in range(m))


# ---------------------------------------------------------------------------
# Support function and normal cones
# ---------------------------------------------------------------------------


def support_function(points: ArrayLike, P: ArrayLike) -> NDArray[np.float64] | float:
    """h_S(P) = max_{x in S} x . P, vectorised over momenta ``P``.

    ``P`` may be a single vector (shape (2,)) or an array of shape (k, 2).
    ``P`` is *not* required to be a unit vector: h_S is positively
    homogeneous of degree one, which [ERH] uses for momenta P = (s, r).
    """
    pts = as_points(points)
    Q = np.asarray(P, dtype=float)
    vals = Q @ pts.T  # (..., n)
    out = np.max(vals, axis=-1)
    return float(out) if np.ndim(out) == 0 else out


def normal_cone_arcs(hull: NDArray[np.float64]) -> list[tuple[NDArray, float, float]]:
    """For a CCW hull, return ``(vertex, a, b)`` with a <= b, b - a in (0, 2pi],
    where the angular interval [a, b] (mod 2pi) is the set of unit directions
    u(theta) = (cos theta, sin theta) at which ``vertex`` attains h_K.
    The arcs partition the circle (up to endpoints).
    """
    m = len(hull)
    if m == 1:
        return [(hull[0], 0.0, TWO_PI)]
    # outward normal angle of edge i -> i+1 (CCW orientation): (e_y, -e_x)
    normals = []
    for i in range(m):
        e = hull[(i + 1) % m] - hull[i]
        normals.append(math.atan2(-e[0], e[1]))
    arcs = []
    for i in range(m):
        a = normals[i - 1]  # normal of edge (i-1 -> i)
        b = normals[i]  # normal of edge (i -> i+1)
        while b < a:
            b += TWO_PI
        arcs.append((hull[i], a, b))
    return arcs


# ---------------------------------------------------------------------------
# Measures on directions
# ---------------------------------------------------------------------------


class DirectionMeasure(ABC):
    """A finite positive Borel measure mu on the unit circle.

    The width of a compact set S is W_mu(S) = \\int h_S d mu.
    """

    @abstractmethod
    def integrate_support(self, hull: NDArray[np.float64]) -> float:
        """\\int h_K d mu for K = conv(hull)."""

    @property
    @abstractmethod
    def total_mass(self) -> float:
        """mu(S^1)."""


class _ArcMeasure(DirectionMeasure):
    """Measures that can integrate r cos(theta - phi) exactly over arcs."""

    @abstractmethod
    def integrate_sinusoid(self, r: float, phi: float, a: float, b: float) -> float:
        """\\int_a^b r cos(theta - phi) d mu(theta), with a <= b <= a + 2pi."""

    def integrate_support(self, hull: NDArray[np.float64]) -> float:
        total = 0.0
        for v, a, b in normal_cone_arcs(hull):
            r = float(math.hypot(v[0], v[1]))
            if r == 0.0:
                continue
            phi = math.atan2(v[1], v[0])
            total += self.integrate_sinusoid(r, phi, a, b)
        return total


class UniformMeasure(_ArcMeasure):
    """Rotation-invariant measure with the given total mass.

    Since \\int_0^{2pi} h_K(theta) d theta = perimeter(K) for planar compact
    convex K, W(K) = total_mass * perimeter(K) / (2 pi).

    * ``UniformMeasure.half_arc_length()`` (mass pi): the measure of [ERH,
      Sec. 4.2]; W = perimeter / 2, W(segment) = its length.  DEFAULT.
    * ``UniformMeasure.cauchy()`` (mass 2): W = perimeter / pi, the classical
      (unnormalised) planar mean width of Cauchy's formula.
    * ``UniformMeasure.probability()`` (mass 1): mean of h over directions,
      W = perimeter / (2 pi).
    """

    def __init__(self, total_mass: float = math.pi):
        if total_mass <= 0:
            raise ValueError("total mass must be positive")
        self._mass = float(total_mass)
        self.density = self._mass / TWO_PI

    @classmethod
    def half_arc_length(cls) -> UniformMeasure:
        return cls(math.pi)

    @classmethod
    def cauchy(cls) -> UniformMeasure:
        return cls(2.0)

    @classmethod
    def probability(cls) -> UniformMeasure:
        return cls(1.0)

    @property
    def total_mass(self) -> float:
        return self._mass

    def integrate_sinusoid(self, r: float, phi: float, a: float, b: float) -> float:
        return self.density * r * (math.sin(b - phi) - math.sin(a - phi))

    def __repr__(self) -> str:
        return f"UniformMeasure(total_mass={self._mass!r})"


class PiecewiseConstantMeasure(_ArcMeasure):
    """Density ``densities[j]`` (w.r.t. d theta) on [breaks[j], breaks[j+1]).

    ``breaks`` must start at 0, be increasing and end at 2pi.  Integration is
    exact.  Useful for anisotropic or cone-restricted measures.
    """

    def __init__(self, breaks: Sequence[float], densities: Sequence[float]):
        br = np.asarray(breaks, dtype=float)
        de = np.asarray(densities, dtype=float)
        if len(br) != len(de) + 1:
            raise ValueError("need len(breaks) == len(densities) + 1")
        if not (math.isclose(br[0], 0.0) and math.isclose(br[-1], TWO_PI)):
            raise ValueError("breaks must start at 0 and end at 2*pi")
        if np.any(np.diff(br) <= 0):
            raise ValueError("breaks must be strictly increasing")
        if np.any(de < 0):
            raise ValueError("densities must be non-negative")
        self.breaks, self.densities = br, de

    @property
    def total_mass(self) -> float:
        return float(np.sum(np.diff(self.breaks) * self.densities))

    def integrate_sinusoid(self, r: float, phi: float, a: float, b: float) -> float:
        total = 0.0
        # shift the arc so that it starts in [0, 2pi); it may wrap once.
        shift = math.floor(a / TWO_PI) * TWO_PI
        a0, b0 = a - shift, b - shift
        for k in (0, 1):  # pieces [lo + 2pi k, hi + 2pi k]
            off = k * TWO_PI
            for j, d in enumerate(self.densities):
                if d == 0.0:
                    continue
                lo = max(a0, self.breaks[j] + off)
                hi = min(b0, self.breaks[j + 1] + off)
                if hi > lo:
                    total += d * r * (math.sin(hi + shift - phi) - math.sin(lo + shift - phi))
        return total


class DensityMeasure(_ArcMeasure):
    """Measure with a continuous density f(theta) >= 0 w.r.t. d theta,
    integrated numerically (scipy.integrate.quad) on each normal-cone arc."""

    def __init__(self, density: Callable[[float], float], mass_quad_points: int = 4096):
        self.density = density
        th = (np.arange(mass_quad_points) + 0.5) * TWO_PI / mass_quad_points
        self._mass = float(np.mean([density(t) for t in th]) * TWO_PI)

    @property
    def total_mass(self) -> float:
        return self._mass

    def integrate_sinusoid(self, r: float, phi: float, a: float, b: float) -> float:
        from scipy.integrate import quad

        val, _ = quad(lambda t: r * math.cos(t - phi) * self.density(t), a, b, limit=200)
        return float(val)


class AtomicMeasure(DirectionMeasure):
    """mu = sum_k w_k delta_{u_k}; the u_k need not be unit vectors
    (they are treated as momenta P_k)."""

    def __init__(self, momenta: ArrayLike, weights: ArrayLike):
        self.momenta = np.asarray(momenta, dtype=float).reshape(-1, 2)
        self.weights = np.asarray(weights, dtype=float).reshape(-1)
        if len(self.momenta) != len(self.weights):
            raise ValueError("momenta and weights must have equal length")
        if np.any(self.weights < 0):
            raise ValueError("weights must be non-negative")

    @classmethod
    def from_angles(cls, angles: ArrayLike, weights: ArrayLike) -> AtomicMeasure:
        th = np.asarray(angles, dtype=float)
        return cls(np.stack([np.cos(th), np.sin(th)], axis=1), weights)

    @classmethod
    def midpoint_rule(cls, n: int, total_mass: float = math.pi) -> AtomicMeasure:
        """Discretisation of :class:`UniformMeasure` by n equally spaced atoms."""
        th = (np.arange(n) + 0.5) * TWO_PI / n
        return cls.from_angles(th, np.full(n, total_mass / n))

    @property
    def total_mass(self) -> float:
        return float(np.sum(self.weights))

    def integrate_support(self, hull: NDArray[np.float64]) -> float:
        h = np.max(self.momenta @ hull.T, axis=1)
        return float(np.dot(self.weights, h))


HALF_ARC_LENGTH: DirectionMeasure = UniformMeasure.half_arc_length()
"""Default measure: half arc length on S^1 [ERH, Sec. 4.2] (verified)."""


# ---------------------------------------------------------------------------
# Width and copy cost
# ---------------------------------------------------------------------------


def mean_width(points: ArrayLike, mu: DirectionMeasure | None = None) -> float:
    """W_mu(conv(points)) = \\int h d mu.  Default mu: half arc length.

    With the default, W({x, y}) = |x - y| and W(polygon) = perimeter / 2.
    Note: W depends on the reference point only through mu's first moment;
    it is translation invariant iff \\int u d mu(u) = 0 (true for uniform mu).
    """
    mu = HALF_ARC_LENGTH if mu is None else mu
    return mu.integrate_support(convex_hull(points))


def _log(q: float, base: float | None) -> float:
    if q < 1:
        raise ValueError("alphabet size q must be >= 1")
    return math.log(q) if base is None else math.log(q, base)


def copy_cost(
    K: ArrayLike,
    V: ArrayLike,
    q: float,
    mu: DirectionMeasure | None = None,
    base: float | None = None,
) -> float:
    """(log q) * (W(K u {V}) - W(K)).

    Natural log by default, as in [ERH, Sec. 4.2]; pass ``base=2`` for the
    base-two convention of [EUC].  For an *independent* q-valued shared label
    held on the vertices of K this is the exact increase of the functional
    when the label is copied to V; for a general signal it is an upper bound
    [EUC, Prop. 5.2], [ERH, Sec. 5.1].  Zero iff V adds nothing to h_K on
    supp(mu); for uniform mu, zero iff V in conv(K).
    """
    Kp = as_points(K)
    Vp = as_points(V)
    return _log(q, base) * (mean_width(np.vstack([Kp, Vp]), mu) - mean_width(Kp, mu))


def copy_cost_integral(
    K: ArrayLike,
    V: ArrayLike,
    q: float,
    mu: AtomicMeasure,
    base: float | None = None,
) -> float:
    """(log q) * \\int (V . P - h_K(P))_+ d mu(P), evaluated directly for an
    atomic mu.  Identical to :func:`copy_cost` because
    h_{K u {V}} = max(h_K, V . P); kept separate as an independent check of
    the identity stated after [ERH, eq. (5.1)]."""
    Kp = as_points(K)
    Vp = as_points(V)[0]
    hK = np.max(mu.momenta @ Kp.T, axis=1)
    gain = np.maximum(mu.momenta @ Vp - hK, 0.0)
    return _log(q, base) * float(np.dot(mu.weights, gain))
