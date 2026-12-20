"""Known-answer tests for centered label tensors.

Toy case [ERH, Sec. 2.7, first paragraph]: one output ranging over 0..q-1,
held at the origin and at D = (1, 0), no residue copies, final copy at D/100.
Then H(T) = J(T^+) = log q and e(T) = 0.
"""

import math

import pytest

from atg_rl.placed_tensor import (
    ORIGIN,
    CenteredLabelTensor,
    D,
    NotDetermined,
    excess_per_output_shared_label,
)


def toy(q: int) -> CenteredLabelTensor:
    # labels i = 0..q-1, output y(i) = i, with a leg for y at D
    return CenteredLabelTensor(q).with_leg("y", list(range(q)), D)


@pytest.mark.parametrize("q", [2, 3, 7, 101])
def test_erh_toy_case(q):
    T = toy(q)
    y = list(range(q))
    assert T.holds_on(y, [ORIGIN, D])  # held at O and at D
    assert T.H() == pytest.approx(math.log(q))
    e = excess_per_output_shared_label(T, ["y"])  # final copy at D/100
    assert e == pytest.approx(0.0, abs=1e-12)


def test_toy_final_copy_off_segment_is_not_free():
    # Contrast (not from the source): a final copy at the third vertex of the
    # unit equilateral triangle would give e = (1/2) log q in this formula.
    q = 4
    e = excess_per_output_shared_label(toy(q), ["y"], final_point=(0.5, math.sqrt(3) / 2))
    assert e == pytest.approx(0.5 * math.log(q))


def test_wire_value():
    # [ERH, Sec. 4 intro]: r x r identity with legs l apart has value l log r
    T = CenteredLabelTensor(6).with_leg("y", range(6), (0.0, 2.5))
    assert T.H() == pytest.approx(2.5 * math.log(6))


def test_holding():
    # label (i, j) encoded as i = 0..5; signal f(i) = i % 2 placed at V
    T = CenteredLabelTensor(6).with_leg("f", [i % 2 for i in range(6)], (1.0, 1.0))
    parity = [i % 2 for i in range(6)]
    assert T.holds_at(parity, ORIGIN)  # the label determines every signal
    assert T.holds_at(parity, (1.0, 1.0))
    assert not T.holds_at(list(range(6)), (1.0, 1.0))
    assert not T.holds_at(parity, (5.0, 5.0))  # empty point holds only constants
    assert T.holds_at([0] * 6, (5.0, 5.0))


def test_H_not_determined_for_non_shared_label():
    T = CenteredLabelTensor(4).with_leg("f", [0, 0, 1, 1], (1.0, 0.0))
    with pytest.raises(NotDetermined):
        T.H()


def test_constant_leg_is_trivial():
    T = toy(5).with_leg("c", [3] * 5, (9.0, 9.0))
    assert T.H() == pytest.approx(math.log(5))


def test_leg_length_checked():
    with pytest.raises(ValueError):
        CenteredLabelTensor(3).with_leg("y", [0, 1], D)
