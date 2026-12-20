# ATG core: extracted definitions (Phase 1, in progress)

Keys ([ERH], [EUC], [ATG], …) are defined in `sources.md`. Every item is tagged:

- **verified**: stated as here in the cited passage, which was read;
- **paraphrase**: faithful summary of a read passage, wording ours;
- **unclear**: not yet pinned down from a source;
- **ours**: our own observation or proof, not from the sources.

All ATG results are **claimed** results of unrefereed preprints.

---

## 0. Corrections to the kickoff brief

| Brief says | Source says | Status |
|---|---|---|
| "don't assume μ is the uniform measure … the paper integrates over cones with weight s·dμ" | μ **is** rotation invariant: "Let dμ be half arc length on the unit circle" [ERH §4.2, tex l.2248]. The weight `s(P) dμ` over a cone appears only in the **budget condition** (5.3) on low signals [ERH §5.2, tex l.2779–2783], not in W. | verified |
| "planar Cauchy formula (mean width = perimeter/π)" | With half arc length, W = **perimeter / 2** (segment counted twice), so W({x,y}) = \|x−y\|. This is the mean width *normalized to give a segment its length* [EUC abstract; §5]. Cauchy's perimeter/π is the same up to the factor 2/π. | verified (normalization); identity W = per/2 is ours, elementary |
| "(log q)·(W(K∪{V}) − W(K))" is the copy **cost** | It is the **exact** increase only for an *independent* q-valued shared (GHZ) label; for a general signal it is an **upper bound** on the increase [ERH §5.1 after (5.1); Lemma 6.1 (Reveal); EUC Prop. 5.2]. | verified |
| e(T) ≥ c·⌊√log m⌋ | Thm. 5.6: e(T) ≥ (Δ log q / 100)·A − o(A), A = ⌊√(log m)⌋, Δ = ½∫₂³ dt/(1+t²)^{3/2} > 0. | verified |
| logs | [ERH] uses natural logs (§4.2); [EUC] and [ATG] use log₂. | verified |
| "Strassen's spectrum supplies the log-sum-exp structure behind H" | Direct sums on S combine values by `soft_w(c_j) = w log Σ exp(c_j / w)`, w = W(S) [ERH §4.2]; and T ↦ exp(p(T)/W(S)) is a Strassen spectral point on S [ERH §4.2, "Connection with the asymptotic spectrum"]. "Soft log-rank" is the brief's phrase, not the sources'. | verified |

---

## 1. Placed tensors

**Definition (placed tensor)** [ERH §4.1, tex l.2189–2201] — verified.
A placed tensor over a field k is T ∈ ⊗_{i=1}^b k^{r_i} with a point x_i ∈ ℝ² for each
leg i. Legs at one point are grouped by tensor product. Allowed bookkeeping: reorder legs
with their points, permute basis coordinates, insert/remove trivial 1-dimensional legs.
A **tensor restriction** applies a separate linear map to the grouped space at each point
(a **local map** acts at one point; maps may change dimension). Products/powers are tensor
products grouped pointwise.
[EUC Thm. 1.1] works more generally with placements in any real Hilbert space.

**Direct sum and shared label** [ERH §4.1, l.2203–2214] — verified.
A direct sum is taken over a chosen finite set S ⊇ points of the summands; summands get
disjoint coordinate blocks at *every* point of S. The shared label (GHZ / diagonal tensor)
is D_S(r) = Σ_{j=1}^r ⊗_{x∈S} e_j. With |S| = 2 it is a **wire**.

**Definition 4.1 (centered label tensor)** [ERH, l.2216–2229] — verified.
T = Σ_{i∈I} e_i ⊗ ⊗_a e_{f_a(i)}, I finite non-empty, f_a with finite alphabets, first leg at
O = (0,0), others anywhere (O allowed). i is a *label*; any function of i is a *signal*.
A point **holds** a signal if the signal can be decoded there as a function of the
available basis indices; a polytope holds a signal if all its vertices do.
Entries are in {0,1}. Implemented: `atg_rl.placed_tensor.CenteredLabelTensor`.

**Copying** [ERH §2.4, l.795–797] — verified. Appending e_{y(i)} to each summand records y.

**Together vs. separately** [ERH §2.4, l.799–848] — paraphrase.
If summands w, z of y = w + z are grouped at one point, one local map can append y; if they
sit at separate points, no single local map acts jointly on both labels. The sources then
measure what a copy contributes by the change of H.

## 2. Momenta, support function, width

[ERH §4.2, l.2247–2261] — verified.
D = (1,0). A dual variable P = (s, r) is a *momentum*. μ = half arc length on the unit
circle. For non-empty compact S ⊂ ℝ²:

  h_S(P) = max_{x∈S} x·P,   W(S) = ∫ h_S dμ.

W depends only on conv S, is translation invariant, W({x,y}) = |x−y|. For finite S this is
the mean-width diversity of Bryant–Tupper.

[EUC §5, `ew.tex` l.140–159] — verified. In ℝ^D,
W(K) = √(2π) E s_K(G) = ∫_{S^{D−1}} s_K dσ_D, G ~ N(0, I_D), σ_D rotation invariant,
normalized so a segment has its own length.

Consequences (ours, elementary; tested in `tests/test_geometry.py`):
- planar: W(K) = perimeter(K)/2; unit equilateral triangle: 3/2;
- W is monotone, Minkowski-additive, 1-homogeneous, rotation/translation invariant;
- W is submodular on intersecting sets (pointwise: h_{A∪B} + h_{A∩B} ≤ h_A + h_B; also
  [EUC Prop. 5.2]); mechanized for discrete μ in `lean/ATGLean/Support.lean`.

Other uses of momenta: the tag test (§5.3) looks at P with s(P) = 1 and uses a
compactified momentum plane 𝓜 with gap G = 3/4 [ERH notation table, l.1513] — **unclear**
(not yet read; arithmetic part).

## 3. Functionals H and J

[ERH §4.2, l.2263–2318] — verified (as axioms). Natural logs. A tensor functional p is
real-valued on non-zero placed tensors, −∞ at 0, respects the leg conventions, and:
1. additive on tensor products;
2. jointly convex in leg positions for a fixed non-zero tensor;
3. movement bound |p(T;x) − p(T;y)| ≤ Σ_i |x_i − y_i| log r_i;
4. direct sum on S: p(⊕_j T_j) = soft_{W(S)}(p(T_j)), soft_w(c) = w log Σ_j exp(c_j/w)
   (w > 0), max_j c_j (w = 0);
5. **geometric** (H in char. 0, J over the residue field): 1-homogeneous under positive
   dilations; local linear maps cannot increase it.
   (Finite-place functional 𝓟: 𝓟(cT) = 𝓟(T) + λ log|c|_v; arithmetic, out of scope.)

Derived in [ERH]: p(D_S(r)) = W(S) log r for both functionals; folding bound
p(Σ_{j≤M} T_j) ≤ soft_{W(S)}(p(T_j)) ≤ max_j p(T_j) + W(S) log M (eq. 4.2, both
inequalities verified, ERH `main.tex` l.2305–2312); H ≥ 0 on non-zero tensors; H = 0
when all legs coincide; H(r×r identity, legs ℓ apart) = ℓ log r.

**Existence** is claimed in [ERH Thm. 4.2], [EUC Thm. 1.1], [ATG Thm. 1.1]. [EUC Thm.
5.3] (verified statement): on a Euclidean flat, the price of a common q-valued label on V is
(log q)·W(V), for *every* compatible spectral system — the shared-label value is forced.

**What is computable** (important for experiments):
- H on shared labels and their tensor products (forced; implemented, `CenteredLabelTensor.H`).
- **[ATG App. A, Thm. A.1, Gaussian cut formula]** — verified statement. For an abelian
  code tensor T_C = Σ_{c∈C} ⊗_j e_{c_j}, C ≤ Π_j A_j a subgroup of finite abelian groups,
  *every* spectral system gives
  H(T; x) = (√(2π)/2) E_g ∫_ℝ log r_T({j : g·x_j > t}) dt, g ~ N(0, I_d),
  with cut rank r_{T_C}(S) = |π_S C|·|π_{J∖S} C| / |C| (log₂ there), statement at ATG
  `main.tex` l.7023–7039. Planar form (ours, proved in thesis Lemma `lem:planar-cut`):
  H = ¼ ∫₀^{2π} ∫_ℝ log r(u_θ,t) dt dθ = ½ ∫_{S¹}∫_ℝ log r dt dμ (μ half arc length).
  Implemented exactly: `atg_rl.codes.cut_formula_H`. Assumption: Q5b.
- General tensors: **not** determined by the axioms as far as we know (`NotDetermined`).
  [EUC §1]: averaging log cut ranks is not a spectral point in general.

**Strassen connection** [ERH §4.2, l.2328–2340] — verified. On a fixed finite set of ≥ 2
parties, A ≤ B if local maps take B to A. A spectral point is order-preserving, to ℝ_{≥0},
preserving 0, 1, ⊗, ⊕. For S of positive diameter, T ↦ exp(p(T)/W(S)) is a spectral point.

## 4. Copy increment

[EUC Prop. 5.2] — verified. If T carries the same q-valued basis label at each site of I
and T′ appends a copy at z ∉ I, then H(T′) ≤ H(T) + (δ(I ∪ {z}) − δ(I)) log q
(δ = price of the binary diagonal; = W by Thm. 5.3 on flats).

[ERH Lemma 6.1, Reveal] — verified. For finite ∅ ≠ S ⊆ T, a value from a d-element alphabet
available at every point of S: copying it to T increases either geometric functional by at
most (W(T) − W(S)) log d.

[ERH §5.1, after (5.1)] — verified. ∫ (V·P − h_K(P))_+ dμ = W(K ∪ {V}) − W(K); equality of
the increase for an independent GHZ label. Consequence: a copy into conv K is free.
Implemented: `geometry.copy_cost`, `geometry.copy_cost_integral`.

## 5. Outputs, appending, e(T)

[ERH §5.1, l.2680–2737] — verified (arithmetic data stripped where marked).
Low signals x_i held on polytopes K_i ∋ O, with points V_i = v_i D, v_i > 0. Outputs
y_1..y_n (each output index a *lane*). T⁺ = T with a leg for x_i mod α at V_i (*low
residue copies*, arithmetic) and a leg for each y at D/100 (*final copies*).

  B_low = (log q) Σ_i ∫ (V_i·P − h_{K_i}(P))_+ dμ(P),
  e(T)  = (J(T⁺) − H(T) − B_low) / n.            (5.1)

Non-arithmetic reading (ours): with no low signals, e(T) = (J(T⁺) − H(T))/n measures the
gain per output from appending final copies at D/100. The *meaning* of J (residue field
F_q, "mod α") is arithmetic; a characteristic-free substitute is an open modelling
question (OPEN_QUESTIONS Q3).

The two bounds — verified statements, arithmetic hypotheses: Thm. 5.5 (prime excess ⇒
e(T) ≤ o(1) on every admissible family), Thm. 5.6 (geometric construction ⇒ e(T) ≥
(Δ log q/100) A − o(A)). Admissibility (Def. 5.3, tag test) — **unclear**, arithmetic.

## 6. Known-answer toy case

[ERH §2.7, first paragraph, tex l.1228–1235] — verified, quoted:
"Take one output ranging over 0,…,q−1, held at the origin and at D=(1,0), with no residue
copies. … the final copy at D/100 lies on the same segment, so H(T)=J(T⁺)=log q and e(T)=0."

Our derivation from the axioms (ours): T = D_{{O,D}}(q) (label leg at O, y = i at D), so
H(T) = W({O,D}) log q = log q; T⁺ = D_{{O,D,D/100}}(q), W of the collinear set is 1, so
J(T⁺) = log q; B_low = 0; e(T) = 0. Test: `tests/test_placed_tensor.py::test_erh_toy_case`.

## 7. Open items for Phase 1
See `OPEN_QUESTIONS.md` Q1–Q6.
