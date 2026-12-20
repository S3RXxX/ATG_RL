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

**D1 [pending] Placement of legs for P(s′|s,a) and Q(s,a).**
**D2 [pending] Which RL complexity measures to compare against first.**
**D3 [pending] Which MARL setting first.**
**D4 [pending] Characteristic-free replacement for J and "mod α" in e(T).**
**D5 [pending] Real-valued objects (probabilities, Q-values) vs. {0,1} label tensors.**

(Options for each are listed in the Session 1 report and will be recorded here once
chosen.)
