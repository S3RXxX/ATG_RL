# ATG_RL: Arithmetic Tensor Geometry for RL and Multi-Agent Systems

Research repository for a thesis asking whether the *non-arithmetic core* of
"arithmetic tensor geometry" (ATG) gives a useful, formal way to measure the
information held and moved by RL objects (transition kernels, value functions,
policies, function approximators) and by the joint-action structure of multi-agent
systems.

## Status caveat

ATG comes from manuscripts released in December 2026 in
[`openai/math`](https://github.com/openai/math), produced by an unnamed internal
OpenAI model. They claim, among others, the extended Riemann hypothesis for Dedekind
zeta functions and the abc conjecture. They are **unrefereed preprints**; the repository
itself calls them "raw research data". This project treats every ATG statement as
**claimed**. See `notes/sources.md` for exactly what has been read and verified.

## Layout

| Path | Content |
|---|---|
| `notes/atg_core.md` | extracted definitions with citations and verification tags |
| `notes/sources.md` | source list and access status |
| `notes/OPEN_QUESTIONS.md`, `notes/DECISIONS.md` | uncertainty and modelling choices |
| `src/atg_rl/geometry.py` | hulls, support functions, width with pluggable measure, copy increment |
| `src/atg_rl/placed_tensor.py` | centered label tensors; H where the axioms fix it |
| `src/atg_rl/codes.py` | abelian codes, exact ranks, exact planar Gaussian cut formula |
| `src/atg_rl/tensor3.py` | sharp bounds on H for three placed legs (components, soft folding) |
| `src/atg_rl/rl/` | deterministic MDPs, bounds on H(T_f), aggregated Bellman rank |
| `src/atg_rl/marl/` | two/three-agent games, blackboard and network communication, VDN/QMIX/IGM |
| `experiments/` | exp01–exp07 (seeded scripts; results in `experiments/results/`) |
| `tests/` | pytest, incl. the known-answer toy case of the ERH manuscript (§2.7) |
| `thesis/` | LaTeX (amsthm) draft |
| `lean/` | Lean 4 + Mathlib: support-function, copy-increment and network-cost lemmas |

## Findings (summary; details in `thesis/`)

In every setting studied the ATG value reduces to a known rank/cut quantity weighted by
the geometry: weighted log flattening ranks on codes, log-rank for two agents, a
(never better than the cut bound) lower bound on three-agent communication, and exactly
the IGM condition for factored value functions.

## Quick start

```sh
uv sync && uv run pytest && uv run ruff check .
(cd thesis && latexmk -pdf main.tex)
(cd lean && lake exe cache get && lake build)
```
