"""Tests for atg_rl.geometry.

Known answers come from [ERH, Sec. 2.4 and 4.2] and [EUC, Thm. 5.3]; see
notes/atg_core.md.
"""

import itertools
import math

import numpy as np
import pytest

from atg_rl.geometry import (
    HALF_ARC_LENGTH,
    AtomicMeasure,
    DensityMeasure,
    PiecewiseConstantMeasure,
    UniformMeasure,
    convex_hull,
    copy_cost,
    copy_cost_integral,
    in_hull,
    mean_width,
    perimeter,
    support_function,
)

rng = np.random.default_rng(20261220)


def random_points(n: int, scale: float = 3.0) -> np.ndarray:
    return rng.normal(size=(n, 2)) * scale


EQ_TRIANGLE = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3) / 2]])


# --- hulls ------------------------------------------------------------------


def test_hull_square_with_interior_and_collinear_points():
    pts = [[0, 0], [2, 0], [2, 2], [0, 2], [1, 1], [1, 0], [0, 1], [2, 2]]
    hull = convex_hull(pts)
    assert len(hull) == 4
    assert {tuple(p) for p in hull} == {(0, 0), (2, 0), (2, 2), (0, 2)}
    # counter-clockwise: positive signed area
    x, y = hull[:, 0], hull[:, 1]
    assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) == pytest.approx(4.0)


def test_hull_degenerate_cases():
    assert convex_hull([[1, 2]]).shape == (1, 2)
    assert convex_hull([[1, 2], [1, 2]]).shape == (1, 2)
    seg = convex_hull([[0, 0], [0.01, 0], [1, 0], [0.5, 0]])
    assert {tuple(p) for p in seg} == {(0.0, 0.0), (1.0, 0.0)}


def test_perimeter_counts_segment_twice():
    assert perimeter([[0, 0], [3, 4]]) == pytest.approx(10.0)
    assert perimeter([[5, 5]]) == 0.0


def test_in_hull():
    assert in_hull([0.01, 0.0], [[0, 0], [1, 0]])
    assert not in_hull([0.5, 0.001], [[0, 0], [1, 0]])
    assert in_hull([0.5, 0.2], EQ_TRIANGLE)
    assert in_hull([0.5, 0.0], EQ_TRIANGLE)  # boundary
    assert not in_hull([0.5, -0.01], EQ_TRIANGLE)


# --- support function -------------------------------------------------------


def test_support_function_basic():
    K = [[0, 0], [1, 0], [0, 1]]
    assert support_function(K, [1, 1]) == pytest.approx(1.0)
    assert support_function(K, [-1, -1]) == pytest.approx(0.0)
    vals = support_function(K, [[2, 0], [0, 3], [1, -1]])
    np.testing.assert_allclose(vals, [2.0, 3.0, 1.0])


def test_support_function_homogeneous_and_sublinear():
    K = random_points(7)
    P, Q = rng.normal(size=2), rng.normal(size=2)
    assert support_function(K, 2.5 * P) == pytest.approx(2.5 * support_function(K, P))
    assert support_function(K, P + Q) <= support_function(K, P) + support_function(K, Q) + 1e-12


# --- mean width: verified normalisation ------------------------------------


def test_default_measure_is_half_arc_length():
    assert HALF_ARC_LENGTH.total_mass == pytest.approx(math.pi)


@pytest.mark.parametrize("p,q", [((0, 0), (1, 0)), ((1, 2), (-3, 5)), ((0, 0), (0, 0.3))])
def test_width_of_pair_is_distance(p, q):
    # [ERH, Sec. 4.2]: W({x, y}) = |x - y|
    assert mean_width([p, q]) == pytest.approx(math.dist(p, q))


def test_width_of_equilateral_triangle_is_half_perimeter():
    # [EUC, abstract / Fig. 1]; [ERH, Sec. 2.4]: unit triangle -> 3/2
    assert mean_width(EQ_TRIANGLE) == pytest.approx(1.5)


def test_width_of_point_is_zero():
    assert mean_width([[3.0, -1.0]]) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_uniform_measures_vs_perimeter(seed):
    pts = np.random.default_rng(seed).normal(size=(12, 2))
    per = perimeter(pts)
    assert mean_width(pts) == pytest.approx(per / 2)  # ERH convention
    assert mean_width(pts, UniformMeasure.cauchy()) == pytest.approx(per / math.pi)  # Cauchy
    assert mean_width(pts, UniformMeasure.probability()) == pytest.approx(per / (2 * math.pi))


@pytest.mark.parametrize("seed", range(3))
def test_exact_width_matches_quadrature(seed):
    pts = np.random.default_rng(100 + seed).normal(size=(9, 2)) * 2
    quad = AtomicMeasure.midpoint_rule(20000)
    assert mean_width(pts, quad) == pytest.approx(mean_width(pts), rel=1e-6)


def test_width_matches_gaussian_formula():
    # [EUC, Sec. 1 and 5]: W(S) = sqrt(2 pi) E max_s <g, s>, g ~ N(0, I_2)
    pts = np.random.default_rng(7).normal(size=(6, 2))
    g = np.random.default_rng(8).normal(size=(400_000, 2))
    mc = math.sqrt(2 * math.pi) * np.mean(np.max(g @ pts.T, axis=1))
    assert mc == pytest.approx(mean_width(pts), rel=5e-3)


def test_width_invariances():
    pts = random_points(8)
    W = mean_width(pts)
    t = np.array([4.0, -7.0])
    c, s = math.cos(0.7), math.sin(0.7)
    R = np.array([[c, -s], [s, c]])
    assert mean_width(pts + t) == pytest.approx(W)
    assert mean_width(pts @ R.T) == pytest.approx(W)
    assert mean_width(3.0 * pts) == pytest.approx(3.0 * W)


def test_width_monotone_under_inclusion():
    for _ in range(20):
        K = random_points(5)
        L = np.vstack([K, random_points(3)])
        assert mean_width(K) <= mean_width(L) + 1e-12


def test_width_submodular_on_intersecting_sets():
    # [EUC, Prop. 5.2]; also pointwise from h_{AuB} + h_{AnB} <= h_A + h_B
    for _ in range(50):
        C = random_points(2)
        A = np.vstack([C, random_points(3)])
        B = np.vstack([C, random_points(3)])
        lhs = mean_width(np.vstack([A, B])) + mean_width(C)
        assert lhs <= mean_width(A) + mean_width(B) + 1e-9


def test_width_minkowski_additive():
    A, B = random_points(5), random_points(4)
    AB = (A[:, None, :] + B[None, :, :]).reshape(-1, 2)
    assert mean_width(AB) == pytest.approx(mean_width(A) + mean_width(B))


# --- pluggable measures -----------------------------------------------------


def test_piecewise_constant_uniform_agrees_with_uniform():
    mu = PiecewiseConstantMeasure([0, 1.0, 2.5, 2 * math.pi], [0.5, 0.5, 0.5])
    pts = random_points(10)
    assert mu.total_mass == pytest.approx(math.pi)
    assert mean_width(pts, mu) == pytest.approx(mean_width(pts))


def test_piecewise_constant_anisotropic_matches_quadrature():
    breaks = [0, 0.4, 2.0, 4.0, 2 * math.pi]
    dens = [1.3, 0.0, 0.7, 2.1]
    mu = PiecewiseConstantMeasure(breaks, dens)
    # midpoint rule on each constant piece separately (second-order accurate)
    ths, ws = [], []
    for a, b, d in zip(breaks[:-1], breaks[1:], dens, strict=True):
        n = 20000
        ths.append(a + (np.arange(n) + 0.5) * (b - a) / n)
        ws.append(np.full(n, d * (b - a) / n))
    quad = AtomicMeasure.from_angles(np.concatenate(ths), np.concatenate(ws))
    for _ in range(3):
        pts = random_points(7) + 5.0  # off-centre, so translation matters
        assert mean_width(pts, mu) == pytest.approx(mean_width(pts, quad), rel=1e-5)


def test_density_measure_matches_uniform():
    mu = DensityMeasure(lambda t: 0.5)
    pts = random_points(6)
    assert mu.total_mass == pytest.approx(math.pi)
    assert mean_width(pts, mu) == pytest.approx(mean_width(pts), rel=1e-8)


def test_non_centred_measure_is_not_translation_invariant():
    mu = AtomicMeasure.from_angles([0.0], [1.0])  # a single momentum (1, 0)
    pts = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert mean_width(pts + np.array([2.0, 0.0]), mu) == pytest.approx(mean_width(pts, mu) + 2.0)


# --- copy cost --------------------------------------------------------------


def test_copy_inside_hull_is_free():
    for _ in range(20):
        K = random_points(6)
        w = rng.dirichlet(np.ones(len(K)))
        V = w @ K
        assert copy_cost(K, V, q=7) == pytest.approx(0.0, abs=1e-9)


def test_copy_on_segment_is_free_and_third_vertex_costs_half():
    # [ERH, Sec. 2.4]: start at two points one unit apart; a copy on the
    # segment leaves H at log q; a copy at the third vertex of a unit
    # equilateral triangle raises it to (3/2) log q.
    q = 5
    K = EQ_TRIANGLE[:2]
    assert copy_cost(K, [0.01, 0.0], q) == pytest.approx(0.0, abs=1e-12)
    assert copy_cost(K, EQ_TRIANGLE[2], q) == pytest.approx(0.5 * math.log(q))
    assert copy_cost(K, EQ_TRIANGLE[2], 2, base=2) == pytest.approx(0.5)


def test_copy_outside_hull_costs_positive():
    K = EQ_TRIANGLE
    assert copy_cost(K, [0.5, -0.1], q=2) > 0


def test_copy_cost_equals_positive_part_integral():
    # identity after [ERH, eq. (5.1)]: W(K u V) - W(K) = int (V.P - h_K)_+ dmu
    mu = AtomicMeasure.midpoint_rule(5000)
    for _ in range(10):
        K, V = random_points(5), random_points(1)[0] * 2
        assert copy_cost_integral(K, V, 3, mu) == pytest.approx(copy_cost(K, V, 3, mu), abs=1e-9)


def test_copy_cost_antitone_in_holding_set():
    # K subset K'  =>  cost(K', V) <= cost(K, V)   (diminishing returns)
    for _ in range(30):
        K = random_points(4)
        K2 = np.vstack([K, random_points(2)])
        V = random_points(1)[0] * 2
        assert copy_cost(K2, V, 4) <= copy_cost(K, V, 4) + 1e-9


def test_copy_cost_monotone_along_ray_from_hull():
    # moving V further out along a ray from a point of K never decreases cost
    K = random_points(5)
    c = K.mean(axis=0)
    d = rng.normal(size=2)
    costs = [copy_cost(K, c + t * d, 3) for t in np.linspace(0, 10, 41)]
    assert all(b >= a - 1e-9 for a, b in itertools.pairwise(costs))


def test_copy_cost_bounded_by_distance_to_hull_point():
    # W(K u V) - W(K) <= W({x, V}) = |x - V| for any x in K (submodularity)
    for _ in range(20):
        K, V = random_points(5), random_points(1)[0] * 2
        bound = min(np.linalg.norm(K - V, axis=1))
        assert copy_cost(K, V, math.e) <= bound + 1e-9


def test_copy_cost_rejects_bad_alphabet():
    with pytest.raises(ValueError):
        copy_cost([[0, 0]], [1, 0], q=0)
