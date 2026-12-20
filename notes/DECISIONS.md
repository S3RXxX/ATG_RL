# Modelling decisions

Format: **Dn [status] title** — choice, rationale, who decided, date.
Status: *decided* (by the user, or a technical default the user may revisit) or *pending*.

## Technical defaults (Session 1, revisable)

**D0 [decided, technical] Default measure μ = half arc length on S¹.**
Verified from [ERH §4.2]. W = perimeter/2. The measure stays pluggable
(`geometry.DirectionMeasure`): `UniformMeasure` (any mass), `PiecewiseConstantMeasure`
(exact), `DensityMeasure` (numeric), `AtomicMeasure` (finite momenta). The brief asked for a
"uniform, provisional" default; the source settles it, so it is no longer provisional.
2026-12-20.

**D0b [decided, technical] Natural logarithms** in code, as in [ERH]; `base=2` is
available for [EUC]/[ATG] values. 2026-12-20.

**D0c [decided, technical] H only where the axioms force it.** `CenteredLabelTensor.H`
raises `NotDetermined` outside shared labels. No heuristic H. 2026-12-20.

**D0d [decided, technical] Lean in ℝ × ℝ with discrete measures**, minimal Mathlib imports,
Mathlib `v4.37.1` (Lean 4.37.1). 2026-12-20.

## Pending: need the user's decision before Phase 2–3

**D1 [decided by user, 2026-12-20] Placement of legs for P(s′|s,a).**
Start with s, a, s′ at the three vertices of a unit equilateral triangle (as the sources
place the two inputs and the output of a bilinear map, [ERH §2.4]). If that does not yield
results, fall back to (s,a) grouped at O and s′ at D (matrix view).

**D2 [decided by user, 2026-12-20] RL measures compared first:** matrix/tensor rank of the
transition tensor and Bellman rank (both computable on tabular examples). Bellman–Eluder
dimension and witness rank later.

**D3 [decided by user, 2026-12-20] First MARL setting:** 2-agent cooperative (common-payoff)
matrix games; compare copy cost with the deterministic communication complexity of the
coordination function. Dec-POMDP toys afterwards.

**D4 [pending] Characteristic-free replacement for J and "mod α" in e(T).** User asked what
J := H would mean (answered in chat 2026-12-20; recommendation: J := H, with residue copies
replaced by chosen coarsening maps).

**D5 [decided by user, 2026-12-20] Which RL objects.** Start with (a) deterministic MDPs,
s′ = f(s,a), as label tensors, and (b) group-structured dynamics (abelian codes, via the
Gaussian cut formula [ATG App. A, Thm. A.1]). (c) general stochastic P (bounds only) later.

(Options for each are listed in the Session 1 report and will be recorded here once
chosen.)
