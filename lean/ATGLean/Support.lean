/-
Support functions of finite planar sets, discrete-measure widths and the
copy increment.

Mechanizes the elementary convex-geometry facts used by the non-arithmetic
core of ATG (see `notes/atg_core.md`):

* `supp S P = max_{x ∈ S} x · P`                       ([ERH, §4.2])
* `width μ S = ∑ₖ wₖ · supp S Pₖ` for a *discrete* measure μ = ∑ₖ wₖ δ_{Pₖ}
  with nonnegative weights. (The source uses half arc length on the circle;
  the general-measure version is open, see `notes/OPEN_QUESTIONS.md`.)
* copy increment  `width (insert V K) - width K = ∑ₖ wₖ (V · Pₖ - supp K Pₖ)₊`
  (the identity stated after [ERH, eq. (5.1)]).

Nothing here depends on any ATG claim.
-/
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Group.MinMax
import Mathlib.Algebra.BigOperators.Ring.Finset

namespace ATGLean

/-- Points and momenta in the plane. -/
abbrev Pt := ℝ × ℝ

/-- Euclidean pairing `x · P`. -/
def dot (x P : Pt) : ℝ := x.1 * P.1 + x.2 * P.2

/-- Support function `h_S(P) = max_{x ∈ S} x · P` of a nonempty finite set. -/
noncomputable def supp (S : Finset Pt) (hS : S.Nonempty) (P : Pt) : ℝ :=
  S.sup' hS (fun x => dot x P)

section Support

variable {S K A B : Finset Pt}

theorem le_supp (hS : S.Nonempty) {x : Pt} (hx : x ∈ S) (P : Pt) :
    dot x P ≤ supp S hS P :=
  Finset.le_sup' (fun x => dot x P) hx

theorem supp_le_iff (hS : S.Nonempty) (P : Pt) (c : ℝ) :
    supp S hS P ≤ c ↔ ∀ x ∈ S, dot x P ≤ c :=
  Finset.sup'_le_iff hS _

/-- Monotonicity under inclusion. -/
theorem supp_mono (hA : A.Nonempty) (hAB : A ⊆ B) (P : Pt) :
    supp A hA P ≤ supp B (hA.mono hAB) P :=
  Finset.sup'_mono _ hAB hA

/-- `h_{A ∪ B} = max h_A h_B`. -/
theorem supp_union (hA : A.Nonempty) (hB : B.Nonempty) (P : Pt) :
    supp (A ∪ B) (hA.mono Finset.subset_union_left) P = max (supp A hA P) (supp B hB P) :=
  (Finset.sup'_union hA hB _).trans (by rfl)

/-- Adjoining a point: `h_{K ∪ {V}} = max (V · P) h_K`. -/
theorem supp_insert (hK : K.Nonempty) (V P : Pt) :
    supp (insert V K) (Finset.insert_nonempty V K) P = max (dot V P) (supp K hK P) :=
  (Finset.sup'_insert hK _).trans (by rfl)

/-- Pointwise submodularity on intersecting sets:
`h_{A ∪ B} + h_{A ∩ B} ≤ h_A + h_B`. -/
theorem supp_submodular (hI : (A ∩ B).Nonempty) (P : Pt) :
    supp (A ∪ B) (hI.mono (Finset.inter_subset_left.trans Finset.subset_union_left)) P
      + supp (A ∩ B) hI P
      ≤ supp A (hI.mono Finset.inter_subset_left) P
        + supp B (hI.mono Finset.inter_subset_right) P := by
  have hA : A.Nonempty := hI.mono Finset.inter_subset_left
  have hB : B.Nonempty := hI.mono Finset.inter_subset_right
  rw [supp_union hA hB]
  have h1 := supp_mono hI Finset.inter_subset_left P
  have h2 := supp_mono hI Finset.inter_subset_right P
  rcases le_total (supp A hA P) (supp B hB P) with h | h
  · rw [max_eq_right h]; linarith
  · rw [max_eq_left h]; linarith

/-- The pointwise copy increment is the positive part `(V · P - h_K(P))₊`. -/
theorem supp_insert_sub (hK : K.Nonempty) (V P : Pt) :
    supp (insert V K) (Finset.insert_nonempty V K) P - supp K hK P
      = max (dot V P - supp K hK P) 0 := by
  rw [supp_insert hK, ← max_sub_sub_right, sub_self]

/-! ### Convex combinations -/

theorem dot_sum {ι : Type*} (s : Finset ι) (w : ι → ℝ) (x : ι → Pt) (P : Pt) :
    dot (∑ i ∈ s, w i • x i) P = ∑ i ∈ s, w i * dot (x i) P := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [dot]
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, ← ih]
    simp only [dot, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
    ring

/-- A convex combination of points of `K` never exceeds `h_K`. -/
theorem dot_convexCombination_le (hK : K.Nonempty) {ι : Type*} (s : Finset ι)
    (w : ι → ℝ) (x : ι → Pt) (hw : ∀ i ∈ s, 0 ≤ w i) (hw1 : ∑ i ∈ s, w i = 1)
    (hx : ∀ i ∈ s, x i ∈ K) (P : Pt) :
    dot (∑ i ∈ s, w i • x i) P ≤ supp K hK P := by
  rw [dot_sum]
  calc ∑ i ∈ s, w i * dot (x i) P
      ≤ ∑ i ∈ s, w i * supp K hK P :=
        Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (le_supp hK (hx i hi) P) (hw i hi)
    _ = supp K hK P := by rw [← Finset.sum_mul, hw1, one_mul]

end Support

/-! ### Widths for discrete measures -/

/-- A discrete measure `∑ₖ wₖ δ_{Pₖ}` on momenta, with nonnegative weights. -/
structure DiscreteMeasure (ι : Type*) where
  atoms : Finset ι
  momentum : ι → Pt
  weight : ι → ℝ
  weight_nonneg : ∀ k, 0 ≤ weight k

namespace DiscreteMeasure

variable {ι : Type*} (μ : DiscreteMeasure ι) {S K A B : Finset Pt}

/-- `W_μ(S) = ∫ h_S dμ`. -/
noncomputable def width (S : Finset Pt) (hS : S.Nonempty) : ℝ :=
  ∑ k ∈ μ.atoms, μ.weight k * supp S hS (μ.momentum k)

/-- Copy increment of adjoining `V` to `K` (to be multiplied by `log q`). -/
noncomputable def copyIncrement (K : Finset Pt) (hK : K.Nonempty) (V : Pt) : ℝ :=
  μ.width (insert V K) (Finset.insert_nonempty V K) - μ.width K hK

theorem width_mono (hA : A.Nonempty) (hAB : A ⊆ B) :
    μ.width A hA ≤ μ.width B (hA.mono hAB) :=
  Finset.sum_le_sum fun k _ =>
    mul_le_mul_of_nonneg_left (supp_mono hA hAB _) (μ.weight_nonneg k)

theorem width_submodular (hI : (A ∩ B).Nonempty) :
    μ.width (A ∪ B) (hI.mono (Finset.inter_subset_left.trans Finset.subset_union_left))
      + μ.width (A ∩ B) hI
      ≤ μ.width A (hI.mono Finset.inter_subset_left)
        + μ.width B (hI.mono Finset.inter_subset_right) := by
  unfold width
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun k _ => ?_
  rw [← mul_add, ← mul_add]
  exact mul_le_mul_of_nonneg_left (supp_submodular hI _) (μ.weight_nonneg k)

/-- The identity after [ERH, eq. (5.1)]:
`W(K ∪ {V}) - W(K) = ∫ (V · P - h_K(P))₊ dμ`. -/
theorem copyIncrement_eq (hK : K.Nonempty) (V : Pt) :
    μ.copyIncrement K hK V
      = ∑ k ∈ μ.atoms, μ.weight k * max (dot V (μ.momentum k) - supp K hK (μ.momentum k)) 0 := by
  unfold copyIncrement width
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [← mul_sub, supp_insert_sub hK]

theorem copyIncrement_nonneg (hK : K.Nonempty) (V : Pt) : 0 ≤ μ.copyIncrement K hK V := by
  rw [copyIncrement_eq]
  exact Finset.sum_nonneg fun k _ => mul_nonneg (μ.weight_nonneg k) (le_max_right _ _)

/-- Diminishing returns: holding the signal on more points never makes a copy dearer. -/
theorem copyIncrement_antitone (hA : A.Nonempty) (hAB : A ⊆ B) (V : Pt) :
    μ.copyIncrement B (hA.mono hAB) V ≤ μ.copyIncrement A hA V := by
  rw [copyIncrement_eq, copyIncrement_eq]
  refine Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left ?_ (μ.weight_nonneg k)
  exact max_le_max (by linarith [supp_mono hA hAB (μ.momentum k)]) le_rfl

/-- A copy to a convex combination of held points is free, for every discrete μ. -/
theorem copyIncrement_convexCombination (hK : K.Nonempty) {ι' : Type*} (s : Finset ι')
    (w : ι' → ℝ) (x : ι' → Pt) (hw : ∀ i ∈ s, 0 ≤ w i) (hw1 : ∑ i ∈ s, w i = 1)
    (hx : ∀ i ∈ s, x i ∈ K) :
    μ.copyIncrement K hK (∑ i ∈ s, w i • x i) = 0 := by
  rw [copyIncrement_eq]
  refine Finset.sum_eq_zero fun k _ => ?_
  rw [max_eq_right (sub_nonpos.mpr (dot_convexCombination_le hK s w x hw hw1 hx _)), mul_zero]

end DiscreteMeasure

end ATGLean
