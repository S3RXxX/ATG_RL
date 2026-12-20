# Working rules (from the kickoff brief, section 3)

1. **Formal first.** Every definition and claim goes into `thesis/` in LaTeX, labelled one
   of: Definition, Lemma, Proposition, Theorem, Conjecture, Remark. Nothing is called a
   theorem without a complete proof. ATG results we rely on but do not prove are labelled
   **Claimed Theorem** and cited.
2. **Mechanize key lemmas** in Lean 4 + Mathlib under `lean/` when feasible (mean-width
   properties, copy-cost monotonicity, subadditivity). Don't attempt the number-theoretic
   parts.
3. **Sources.** Every borrowed definition cites its primary source (paper + section, or
   `openai/math` file + line). Keep `notes/sources.md` up to date. Never cite blogs or news
   as mathematical sources.
4. **Experiments support, never replace, proofs.** Python computes the quantities on small
   examples to test conjectures and find counterexamples.
5. **Track uncertainty.** `notes/OPEN_QUESTIONS.md` holds unresolved points;
   `notes/DECISIONS.md` holds modelling choices with their rationale.
6. **Ask the user** before making a modelling choice that shapes the thesis: placement
   rules for legs, which RL measures to compare against, which MARL setting to use.
7. Small commits with clear messages. Tests must pass before a commit.

## Status caveat
ATG (`openai/math`, Nov–Dec 2026) consists of unrefereed, model-generated preprints.
Treat every ATG claim as *claimed*, never as established.

## Commands
- Python: `uv sync`, `uv run pytest`, `uv run ruff check .`, `uv run ruff format .`
- LaTeX: `cd thesis && latexmk -pdf main.tex`
- Lean: `cd lean && lake exe cache get && lake build` (the cache host may be blocked in
  cloud sessions; then `lake build` compiles the needed Mathlib files from source).

## Conventions (verified, see notes/atg_core.md)
- μ = half arc length on S¹, so W = perimeter/2 and W({x,y}) = |x−y|.
- Natural logs (as in the ERH manuscript); base 2 optional.
- H is evaluated only where the axioms force its value (shared labels); otherwise
  `NotDetermined` is raised. Never add a heuristic H silently.
