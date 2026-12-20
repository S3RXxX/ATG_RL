# Open questions

Format: **Qn (status)** question — what would settle it.

## Sources and access

**Q0 (resolved 2026-12-20).** Eto's two Hexagon preprints were downloaded from
hexagonmath.org into `notes/papers/` (PDFs gitignored). The ResearchGate record behind the
DOI refuses automated access; not needed, the Hexagon copy is the same title and author.
Remaining: read [ETO] in full as a cross-check of `atg_core.md` (it is a secondary source).

**Q0b (resolved 2026-12-20).** `cache.mathlib.org` is now allowed in this repo's cloud
environment ("ATG_RL"), so `lake exe cache get` can fetch Mathlib binaries. CI uses
`leanprover/lean-action` with the cache (green on GitHub).

## Phase 1 (extraction)

**Q1 (open).** Which tensors beyond shared labels and abelian codes have H fixed by the
axioms? [ATG App. A Thm. A.1] covers codes (subgroups of products of finite abelian
groups). A general centered label tensor is a code only when its signals are group
homomorphisms of the label. → Read [EUC] §§2–3 (prices calculus) and [ATG] App. A–B.

**Q2 (open).** Is the cut-rank integral an upper or lower bound on H for general label
tensors? [EUC §1] says averaging log cut ranks is not a spectral point in general, but not
which inequality (if any) holds. → Read [EUC] §§2–4.

**Q3 (open; modelling).** e(T) uses J over the residue field F_q and "x mod α". What is the
right characteristic-free analogue for RL? Candidates: (a) J := H (then e(T) is the H-gain
of final copies minus allowance); (b) keep a coarsening map in place of reduction mod α.
→ Needs a decision (DECISIONS D4).

**Q4 (open).** Admissibility (Def. 5.3, tag test), the budget (5.3) and the role of the
momentum plane 𝓜 and gap G = 3/4. Purely arithmetic, or does part survive? → Read
[ERH] §§5.2–5.3 and Part III.

**Q5 (resolved 2026-12-20).** Planar rewriting H = ¼∫₀^{2π} G(u_θ) dθ (thesis Lemma
`lem:planar-cut`, proof complete given [ATG Thm. A.1]); implemented exactly in
`atg_rl.codes.cut_formula_H`, checked against shared labels, products of wires and a
Monte Carlo evaluation of the Gaussian form.

**Q5b (open).** [ATG Thm. A.1] is stated for "ordinary spectral systems on a whole
Euclidean flat". We assume the planar H of [ERH Thm. 4.2] is one (ERH §4.2 says its
evaluations make the plane a spectral space as in [EUC §2]). → Check the definition of
"ordinary" in [ATG §3] / [EUC §2].

**Q6 (open).** "Held together vs. separately": [ERH §2.4] gives the qualitative point. Is
there a quantitative statement (a lemma bounding H for summands at separate points)?
→ Search [ERH] Part II (§§6.x "Additive sharing and its normalization").

**Q10 (improved 2026-12-20; still open).** Prop. `prop:H-bounds` (contraction, unit
tensor, folding, routing, coincident legs), sharpened by Prop. `prop:sharp-bounds`
(code `atg_rl.tensor3`): exact splitting into components, soft folding with the first
inequality of ERH eq. (4.2) over optimised slice partitions, direct sums under
restriction, movement. Results of exp07 are recorded in the thesis. Proved ceiling:
every certified lower bound is ≤ κ = Σ_v c_v log r_v. So the remaining gap cannot be
closed from below without new tools (asymptotic subrank via tensor powers / combinatorial
degeneration, which go beyond the restriction rules; squaring with our tools gave nothing).
Open: whether different admissible functionals really differ on some T_f.

**Q18 (open; conjecture `conj:cut-ceiling`).** H(T) ≤ Σ_v c_v log r_v(T) for all tensors
with three placed legs? True with equality on codes, and strict on direct sums with
non-proportional rank vectors (Prop. `prop:direct-sum-cut`). If true, H/ln 2 is dominated
by the cut bound in Prop. `prop:network` for every game.

**Q11 (resolved 2026-12-20 → D6).** Bellman rank uses state-aggregation classes.

**Q12 (resolved 2026-12-20).** Definition checked against arXiv:1610.09512, Definitions 2
and 5 (text l.248, 255–259, 336–343 of `pdftotext` output) and PMLR 70:1704–1713 listing.
Matches the implementation; see thesis remark after Def. `def:bellman`.

**Q13 (resolved → D8, 2026-12-20).** User chose three agents on a triangle. Result:
thesis Prop. `prop:three-agent` (bounds; D_bb ≥ min_σ H/(W ln 2); zero-communication
equivalence; exact value for coset supports). Two agents plus an environment/coordinator
point remains possible later.

**Q14 (open).** Verify from Kushilevitz–Nisan (1997) the public-coin O(1) protocol for
equality cited in the remark after Prop. `prop:logrank-comm`, and the log-rank lower bound
attribution (Mehlhorn–Schmidt 1982).

**Q15 (resolved → D10, Prop. `prop:network`).** Point-to-point with distance-weighted cost:
H ≤ (ln 2) C and Σ c_v log2 r_v ≤ C for the induced selection; every ATG-certified lower
bound is dominated by the elementary cut bound. Open: adaptive schedules; whether
min_σ H ≤ (ln 2) C_p2p can be strict for non-code games in a way the cut bound misses.

**Q16 (resolved → D9: Q).** Field. Our ranks are over Q. ATG says the spectral systems exist over any field
([ATG] `main.tex` l.7018–7019). The parity tensor Σ e_a⊗e_b⊗e_{a⊕b} is equivalent to the unit
tensor ⟨2⟩ over Q but not over F_2, so values of non-code tensors and of codes under
Thm. A.1 may depend on the characteristic (the cut ranks |π_S C||π_{J∖S}C|/|C| do not).
Which field should the thesis fix? Q is used throughout so far.

**Q17 (open; Phase 4).** Greedy placement (D11) answers RQ4 negatively: it is exactly weak
IGM (thesis Prop. `prop:igm`) and is blind to the VDN/QMIX representability gaps. Placing
Q itself or exp(βQ) (options (b)/(c)) could see those gaps; not pursued unless the user asks.
Also open: multi-step tables (histories grow with t) and n > 3 agents (the zero-communication
equivalence for H is proved only for n ≤ 3).

## Lean

**Q7 (open).** Mechanize W for a general finite measure on the circle (integrals), and
W({x,y}) = |x−y| / W = perimeter/2 for half arc length. Current Lean covers discrete
(atomic) measures only.

## Later phases (record, do not start)

**Q8 (resolved: thesis Prop. `prop:rl-basic`(1), yes).** Does relabeling invariance of H (permuting basis coordinates is free) give
invariance of any placement of P(s′|s,a) under state relabeling? Expected yes; trivial.

**Q9 (resolved: Prop. `prop:rl-basic`(2)–(3); quotients can only lower H, strictly in general).** Bisimulation: is H monotone under state aggregation (a local map at the s′ leg)?
Local maps cannot increase H, so aggregation can only decrease it. The converse direction
needs structure.
