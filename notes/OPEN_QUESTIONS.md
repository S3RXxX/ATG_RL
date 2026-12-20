# Open questions

Format: **Qn (status)** question — what would settle it.

## Sources and access

**Q0 (blocked).** Eto's introduction (DOI 10.13140/RG.2.2.23921.52327) and the abc
companion, and their hexagonmath.org mirrors (2612.01637, 2612.01760), cannot be reached:
`doi.org`, `www.researchgate.net`, `hexagonmath.org` are refused by the environment's
network policy (2026-12-20). Their existence and content are unverified.
→ Either allow those hosts, or download the PDFs into `notes/papers/`.
Nothing in `atg_core.md` depends on them: all definitions so far come from `openai/math`.

**Q0b (blocked).** `cache.mathlib.org` (Mathlib's prebuilt binaries) is refused, so Mathlib
is built from source. Works, but slow (first build ≈ tens of minutes, and CI will be
slow too). → Allow the host, or accept the cost. CI uses `leanprover/lean-action`, which
does fetch the cache on GitHub's runners.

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

**Q5 (open).** Verify the planar rewriting of the Gaussian cut formula,
H = ½ ∫_{S¹}∫_ℝ log r(u,t) dt dμ(u) (μ half arc length), then implement it and test
against the shared-label values.

**Q6 (open).** "Held together vs. separately": [ERH §2.4] gives the qualitative point. Is
there a quantitative statement (a lemma bounding H for summands at separate points)?
→ Search [ERH] Part II (§§6.x "Additive sharing and its normalization").

## Lean

**Q7 (open).** Mechanize W for a general finite measure on the circle (integrals), and
W({x,y}) = |x−y| / W = perimeter/2 for half arc length. Current Lean covers discrete
(atomic) measures only.

## Later phases (record, do not start)

**Q8.** Does relabeling invariance of H (permuting basis coordinates is free) give
invariance of any placement of P(s′|s,a) under state relabeling? Expected yes; trivial.

**Q9.** Bisimulation: is H monotone under state aggregation (a local map at the s′ leg)?
Local maps cannot increase H, so aggregation can only decrease it. The converse direction
needs structure.
