/-
Cost identity and cut bound for three-agent network protocols
(thesis Prop. `prop:network` (1)–(2), the arithmetic part).

Three agents with pairwise distances `d i j`. The triangle coefficients
`coef d v = (d v w + d v z - d w z) / 2` satisfy `coef v + coef w = d v w` and sum to the
half perimeter, which is the width of the triangle (thesis Prop. `prop:perimeter`).
A message with participant set `Q` (sender and receivers, `2 ≤ |Q|`) costs `price d Q`:
the distance for a pair, the half perimeter for all three agents.
-/
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Fintype.Powerset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases
import Mathlib.Algebra.Order.BigOperators.Group.Finset

namespace ATGLean.Network

open Finset

variable (d : Fin 3 → Fin 3 → ℝ)

/-- Half perimeter `(d01 + d02 + d12) / 2`. -/
noncomputable def halfPerimeter : ℝ := (d 0 1 + d 0 2 + d 1 2) / 2

/-- Triangle coefficients `c_v`. -/
noncomputable def coef : Fin 3 → ℝ
  | 0 => (d 0 1 + d 0 2 - d 1 2) / 2
  | 1 => (d 0 1 + d 1 2 - d 0 2) / 2
  | 2 => (d 0 2 + d 1 2 - d 0 1) / 2

/-- Price of one bit with participant set `Q`. -/
noncomputable def price (Q : Finset (Fin 3)) : ℝ :=
  if 0 ∈ Q ∧ 1 ∈ Q ∧ 2 ∈ Q then halfPerimeter d
  else if 0 ∈ Q ∧ 1 ∈ Q then d 0 1
  else if 0 ∈ Q ∧ 2 ∈ Q then d 0 2
  else if 1 ∈ Q ∧ 2 ∈ Q then d 1 2
  else 0

theorem coef_nonneg
    (h01 : d 0 1 ≤ d 0 2 + d 1 2) (h02 : d 0 2 ≤ d 0 1 + d 1 2) (h12 : d 1 2 ≤ d 0 1 + d 0 2)
    (v : Fin 3) : 0 ≤ coef d v := by
  fin_cases v <;> simp [coef] <;> linarith

theorem sum_coef : ∑ v, coef d v = halfPerimeter d := by
  simp [Fin.sum_univ_three, coef, halfPerimeter]; ring

/-- `price Q = ∑_{v ∈ Q} c_v` for every participant set with at least two agents. -/
theorem price_eq_sum (Q : Finset (Fin 3)) (hQ : 2 ≤ Q.card) :
    price d Q = ∑ v ∈ Q, coef d v := by
  fin_cases Q <;> simp_all [price, coef, halfPerimeter] <;> ring

/-- Number of messages in which agent `v` takes part. -/
def incident (msgs : List (Finset (Fin 3))) (v : Fin 3) : ℕ :=
  msgs.countP (fun Q => v ∈ Q)

/-- Cost identity: `C(π) = ∑_v c_v B_v` (thesis Prop. `prop:network` (1)). -/
theorem cost_identity (msgs : List (Finset (Fin 3))) (h : ∀ Q ∈ msgs, 2 ≤ Q.card) :
    (msgs.map (price d)).sum = ∑ v, coef d v * (incident msgs v : ℝ) := by
  induction msgs with
  | nil => simp [incident]
  | cons Q rest ih =>
    have hQ := h Q (by simp)
    have hr := ih (fun Q' hQ' => h Q' (by simp [hQ']))
    simp only [List.map_cons, List.sum_cons, hr, price_eq_sum d Q hQ, incident,
      List.countP_cons]
    rw [← Finset.sum_filter_add_sum_filter_not univ (· ∈ Q)]
    simp only [Fin.sum_univ_three, Finset.sum_filter]
    fin_cases Q <;> simp_all [incident] <;> ring

/-- Cut bound: if `log₂ r_v ≤ B_v` for every agent, then `∑_v c_v log₂ r_v ≤ C(π)`
(thesis Prop. `prop:network` (2), given the rank inequality). -/
theorem cut_bound
    (h01 : d 0 1 ≤ d 0 2 + d 1 2) (h02 : d 0 2 ≤ d 0 1 + d 1 2) (h12 : d 1 2 ≤ d 0 1 + d 0 2)
    (msgs : List (Finset (Fin 3))) (h : ∀ Q ∈ msgs, 2 ≤ Q.card)
    (L : Fin 3 → ℝ) (hL : ∀ v, L v ≤ incident msgs v) :
    ∑ v, coef d v * L v ≤ (msgs.map (price d)).sum := by
  rw [cost_identity d msgs h]
  exact Finset.sum_le_sum fun v _ =>
    mul_le_mul_of_nonneg_left (hL v) (coef_nonneg d h01 h02 h12 v)

end ATGLean.Network
