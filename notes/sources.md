# Sources

Status legend: **read** = the cited passages were read in the primary source this
project; **located** = file found, not yet read in full; **unavailable** = could not be
reached from the work environment; **unverified** = cited from memory, not yet
checked against the publication.

All `openai/math` paths are relative to the repository root at commit
`25d68c071b4859f800ddbe07a3d51f37830104d2` (2026-12-19, "Merge pull request #10 from
openai/codex/update-12-19"). Line numbers refer to that commit. Section, theorem and
equation numbers refer to the compiled `paper.pdf`, which the `build/*.tex` sources match.

These manuscripts are **unrefereed preprints produced by an unnamed internal OpenAI
model** (`openai/math/README.md`: "best understood as a form of raw research data,
rather than polished academic papers"; "Some of the unformalized results could have
issues."). Treat every ATG statement as *claimed*.

## Primary sources (ATG)

| Key | Document | Status |
|---|---|---|
| **[ERH]** | OpenAI, *The extended Riemann hypothesis for Dedekind zeta functions*, OpenAI Math Release preprint, Dec 11 2026 edition. `preprints/The-extended-Riemann-hypothesis-for-Dedekind-zeta-functions-December-11-2026/` (`paper.pdf`, `build/main.tex`, 11 823 lines). Family 384. | **read**: §2.4 (tex l.729–958), §2.5 start (l.1087–1130), §2.7 first paragraph (l.1228–1235), §4.1–4.2 (l.2167–2341), §5.1–5.2 (l.2665–2800), Def. 5.3 remark and Ex. 5.4 (l.2925–2967), Thm. 5.5–5.6 (l.2969–3000), Lemma 6.1 statement (l.3109–3117). Rest **located**. |
| **[EUC]** | OpenAI, *Euclidean geometry in the asymptotic spectrum of tensors*, Nov 24 2026 edition. `preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/` (`build/*.tex`, split into files). Family 379. | **read**: abstract (`main.tex`), §1 to "Why a spectral point is needed" (`intro.tex` l.1–120), Prop. 5.2 statement (`ew.tex` l.40–58), §5 "Mean width on Euclidean flats" + Thm. 5.3 statement and start of proof (`ew.tex` l.140–200). Theorem numbers checked against `paper.pdf`. |
| **[ATG]** | OpenAI, *Arithmetic tensor geometry*, Dec 11 2026 edition. `preprints/Arithmetic-tensor-geometry-December-11-2026/` (`build/main.tex`, 8 156 lines). Family 382. This is the "foundations manuscript". | **read**: `README.md`; Thm. 1.1 statement (pdf p.2–3); App. A opening and Thm. A.1 (Gaussian cut formula) statement, incl. l.7038 (cosets) and l.7018–7019 (existence over any field). Rest **located**. |
| [ADE] | OpenAI, *Adelic comparison for tensors and Hodge filtrations*, Dec 11 2026 (cited by [ERH] as `[Arithmetic]`, e.g. "§A1" for geometric functionals). | **located** (abstract in `CONTENTS.md` l.9344). |
| [ABC] | OpenAI, *The abc conjecture*, Dec 11 2026. `preprints/The-abc-conjecture-December-11-2026/`. Family 383. | **located** (README only). Not needed for the non-arithmetic core so far. |
| [SAC] | OpenAI, *Simultaneous adelic comparison and arithmetic tensor geometry*, Dec 14 2026. | **located** (listed in `history.md` l.26). |
| Lean | `lean/docs/384.md` (scope of ERH formalization), `lean/OAI/LinearAlgebra/SpectralBooks/SpectralFlatLaw.lean` l.98–104 (flat diagonal law = mean width), `lean/OAI/LinearAlgebra/SpectralBooks/Width.lean` l.71 (`meanWidth`, Gaussian, normalized). Toolchain `leanprover/lean4:v4.34.1`. | **read** (those lines only). We have *not* checked that the Lean statements match the papers. |

## Secondary sources named in the kickoff brief

| Item | Status |
|---|---|
| **[ETO]** T. Eto (Université Claude Bernard Lyon 1, CNRS, …; per the PDF's address block), *Reading OpenAI's Proof of the Extended Riemann Hypothesis: An Introduction to Arithmetic Tensor Geometry*, Hexagon preprint hexagon:2612.01637v1, dated 2026-12-13 (page metadata). `https://hexagonmath.org/2612.01637v1`. Local copy `notes/papers/Eto-2612.01637-v1.pdf` (not committed). | **located and spot-checked** (2026-12-20): abstract, §1, the passage on dμ and W (pdf-text l.505–511), Lean remarks (l.96–102). Confirms: dμ = half arc length, W = half perimeter, W({x,y}) = \|x−y\|, unit triangle 3/2, and that Cauchy's normalization (perimeter/π) differs [ETO, citing ERH §4.2]. Confirms the brief: "We did not verify that the Lean proof follows the paper step by step". Secondary source: used only as a cross-check, never as the source of a definition. Note: [ETO] dates the OpenAI release 12 Dec 2026; the manuscripts are "December 11, 2026 edition". |
| T. Eto, *Reading OpenAI's Proof of the abc Conjecture: Arithmetic Tensor Geometry and the Interplay of Addition and Multiplication*, hexagon:2612.01760v1, 2026-12-14. Local copy `notes/papers/Eto-2612.01760-v1.pdf`. | **located** (metadata and abstract only). |
| DOI 10.13140/RG.2.2.23921.52327 | resolves (via doi.org) to `www.researchgate.net/doi/10.13140/RG.2.2.23921.52327`; ResearchGate answers 403 "Temporarily Unavailable" to automated access, so the DOI's target record was **not** checked. |
| L. Alpöge, announcement (Nov/Dec 2026) and "absolute shtukas". | Related work only. [ERH] bibliography cites `[Twe]`, an X post by Alpöge dated **December 7, 2026** (tex l.11813–11817). [ETO §1] says Alpöge released a formal proof (with Claude) of RH and GRH for Dirichlet L-functions "three weeks earlier" than 12 Dec, consistent with the brief's "Nov 2026". Primary source not read; **unverified**. |

## Classical sources cited by the primary sources

| Item | Where cited | Status |
|---|---|---|
| V. Strassen, *The asymptotic spectrum of tensors*, J. Reine Angew. Math. 384 (1988), 102–152. | [ERH] l.11809; [EUC] §1 | bibliographic data taken from [ERH]; paper itself not read |
| D. Bryant, P. F. Tupper, *Diversities and the geometry of hypergraphs*, DMTCS 16(2) (2014), 1–20, doi:10.46298/dmtcs.2080. | [ERH] §4.2 ("mean-width diversity", Ex. 10 and (3)) | data from [ERH]; not read |
| H. Zhou, *Asymptotic spectral geometry and the complexity of tensors*, arXiv:2611.38525v3 (2026). | [ERH] §4.2 | data from [ERH]; not read (arxiv.org not tried) |
| G. D. Forney, M. D. Trott (cut ranks of group codes) | [ATG] App. A | not read |

## RL / MARL literature (for `rl_measures.md`, `marl_measures.md`)

**Verified:**
- N. Jiang, A. Krishnamurthy, A. Agarwal, J. Langford, R. E. Schapire, *Contextual Decision
  Processes with low Bellman rank are PAC-Learnable*, Proc. 34th ICML, PMLR 70:1704–1713
  (2017) (listing checked on proceedings.mlr.press/v70); arXiv:1610.09512 (authors, title
  checked). **Read:** Defs. 1–5 (CDP, average Bellman error, Bellman rank), the tabular
  factorization (pdf text l.1595). Local copy not kept.
- P. Sunehag, G. Lever, A. Gruslys, W. M. Czarnecki, V. Zambaldi, M. Jaderberg, M. Lanctot,
  N. Sonnerat, J. Z. Leibo, K. Tuyls, T. Graepel, *Value-Decomposition Networks For
  Cooperative Multi-Agent Learning*, arXiv:1706.05296v1 (authors, title checked on the pdf).
  **Read:** Sec. 3, additive form Q ≈ Σ_i Q̃_i(h_i, a_i). AAMAS 2018 version not checked.
- T. Rashid, M. Samvelyan, C. Schroeder de Witt, G. Farquhar, J. Foerster, S. Whiteson,
  *QMIX*, Proc. 35th ICML, PMLR 80:4295–4304 (2018) (proceedings page checked);
  arXiv:1803.11485v2. **Read:** Sec. 4, eqs. (4) (argmax consistency) and (5)
  (∂Q_tot/∂Q_a ≥ 0); mixing weights from hypernetworks of the state s.
- K. Son, D. Kim, W. J. Kang, D. Hostallero, Y. Yi, *QTRAN*, Proc. 36th ICML, PMLR
  97:5887–5896 (2019) (proceedings page checked); arXiv:1905.05408v1. **Read:** Sec. 2.2,
  Def. 1 (IGM); Sec. 2.3 (additivity/monotonicity sufficient); Sec. 3.5, Table 1(a), the
  payoff matrix [[8,−12,−12],[−12,0,0],[−12,0,0]].
  Local pdf copies were used only in the session scratchpad.


All **unverified** (from memory; to be checked against the publications before any
citation enters `thesis/`):

- C. Jin, Q. Liu, S. Miryoosefi, *Bellman eluder dimension: new rich classes of RL problems, and sample-efficient algorithms*, NeurIPS 2021.
- W. Sun, N. Jiang, A. Krishnamurthy, A. Agarwal, J. Langford, *Model-based RL in contextual decision processes: PAC bounds and exponential improvements over model-free approaches*, COLT 2019. (witness rank)
- A. Agarwal, S. Kakade, A. Krishnamurthy, W. Sun, *FLAMBE: structural complexity and representation learning of low rank MDPs*, NeurIPS 2020.
- C. Jin, Z. Yang, Z. Wang, M. I. Jordan, *Provably efficient reinforcement learning with linear function approximation*, COLT 2020. (linear MDPs)
- D. S. Bernstein, R. Givan, N. Immerman, S. Zilberstein, *The complexity of decentralized control of Markov decision processes*, Math. Oper. Res. 27(4), 2002.
- C. Guestrin, D. Koller, R. Parr, *Multiagent planning with factored MDPs*, NeurIPS 2001. (coordination graphs)
- J. Wang et al., *QPLEX: duplex dueling multi-agent Q-learning*, ICLR 2021.
- A. C.-C. Yao, *Some complexity questions related to distributive computing*, STOC 1979.
- E. Kushilevitz, N. Nisan, *Communication Complexity*, Cambridge University Press, 1997.
- M. Braverman, A. Rao, *Information equals amortized communication*, FOCS 2011.

## Rule

Never cite blogs, social media or news as mathematical sources (CLAUDE.md, rule 3).
