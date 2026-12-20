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

## Modelling decisions for Phase 2–3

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

**D4 [decided by user, 2026-12-20] J := H, with residue copies replaced by coarsening maps.**
e(T) := (H(T⁺) − H(T) − B_low)/n, where T⁺ adds, for each low signal x_i, a leg for
φ_i(x_i) at V_i (φ_i a chosen coarsening map, e.g. a state aggregation or an observation
function) and a final copy of each output at the reader point (D/100 in [ERH]), and
B_low = Σ_i (log |range φ_i|)(W(K_i ∪ {V_i}) − W(K_i)). Rationale: the reduction loss
H − J and the arithmetic upper bound [ERH Thm 5.5] have no RL meaning; what remains is the
price per output of gathering the outputs at a reader, beyond a prepaid allowance. This is
**our** definition, not the sources'; results about it are ours. Elementary consequences
(ours): −B_low/n ≤ e(T) (dropping a leg is a local map), and e(T) = 0 when every output is
held on a set whose hull contains the reader.

**D5 [decided by user, 2026-12-20] Which RL objects.** Start with (a) deterministic MDPs,
s′ = f(s,a), as label tensors, and (b) group-structured dynamics (abelian codes, via the
Gaussian cut formula [ATG App. A, Thm. A.1]). (c) general stochastic P (bounds only) later.

**D6 [decided by user, 2026-12-20] Bellman rank function class: state aggregation.**
F_φ = {f_h(s,a) = θ_h[φ(s), a]} for an aggregation φ : S → [k], episodic deterministic
MDPs with a fixed initial state, greedy policies with a tie rule depending only on the
action values. Implemented exactly in `atg_rl.rl.bellman` (thesis Prop. `prop:bellman`).
Links to D4: the same aggregations can serve as coarsening maps.

**D7 [decided: proposed by Claude, confirmed by user, 2026-12-20] Placement for agents.** Each agent's input leg and action leg sit at that agent's point (P1, P2), at
distance l (two agents; for three agents see D8). Rationale: an agent's local map acts exactly on what it observes and controls,
so tensor restriction = local computation. Consequence: T_σ is a matrix and H = l log rank
(thesis Prop. `prop:logrank-comm`).

**D8 [decided by user, 2026-12-20] Three agents on a triangle.** Agent i at vertex P_i of a
triangle (unit equilateral by default), with its input and action legs (D7). Compared first
with deterministic number-in-hand *blackboard* communication (every bit is seen by all
agents), the direct extension of D3. A point-to-point (private channel) model is the
alternative; see Q15.


**D9 [decided by user, 2026-12-20] Field Q.** All ranks and tensors are over Q (resolves Q16
for the thesis). Values may differ over other fields (parity example, thesis remark after
Prop. `prop:three-agent`).

**D10 [decided by user, 2026-12-20; details proposed by Claude and confirmed by user, incl. fixed schedule] Point-to-point comparison.**
Three agents, deterministic protocols with a *fixed schedule* of one-bit messages; content
depends on the sender's view. A bit with participants Q (sender plus receivers) costs
W(Q): d_ij for point-to-point, W(S) for a broadcast (optional variant). Rationale: this is
exactly the ATG price of a shared label on Q, so the cost of a protocol is the value of
the message tensors it uses. Adaptive schedules (who speaks next depends on the inputs)
are not covered; for blackboard they are (Prop. `prop:three-agent`(3)).

**D11 [decided by user, 2026-12-20; details proposed by Claude] Phase 4 placement: greedy-
action tensor.** For a joint action-value table Q(τ, u) with local histories τ_i, place
the greedy tensor T_σ of an argmax selection σ, exactly as in Phase 3 (Q is the common
payoff, τ_i the private input of agent i). Details (ours): one-step tables; QMIX mixing
f_τ may depend on the joint history (the most permissive reading of "state" in [QMIX
Sec. 4]); IGM in two forms, strong (= [QTRAN Def. 1], set equality) and weak (some tuple of
local greedy choices is jointly optimal).
