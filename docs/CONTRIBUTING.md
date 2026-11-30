# Team Workflow

## Ownership (from proposal)

| Member | Owns | Files |
|---|---|---|
| Bradley Burgess | Data pipeline, splits, TF-IDF baseline | `src/data.py`, TF-IDF part of `src/features.py`, `src/tune.py` (TF-IDF grid) |
| Yair Hojberg | Embedding model, learning-curve experiments | embedding part of `src/features.py`, `src/learning_curve.py` |
| Thavaisya Ananth | Evaluation code, figures, error analysis | `src/evaluate.py`, `src/error_analysis.py`, `results/figures/` |
| All | Report and presentation | `report/`, `presentation/` |

## Git

- `main` always runs. Work on a branch: `git checkout -b bradley/tfidf-baseline`
- Open a pull request; one teammate reviews before merge.
- Pull before you start: `git pull origin main`
- Never commit `.venv/`, cached embeddings, or large model files (already in `.gitignore`).

## Rules that protect the results

1. **All settings live in `config.yaml`.** No hard-coded seeds, C values or sample sizes in code.
2. **Test set is used once.** Only `evaluate.py --final` reads `test.csv`. Tune on dev.
3. **Same splits for every model.** Load the dev split and learning-curve subsamples from the shared seed list.
4. **Notebooks are scratch.** Every number in the report must be produced by a script in `src/` and saved to `results/`.
5. **Record what you ran.** Results files include the config values and seed used.

## Timeline

| Dates | Milestone |
|---|---|
| Oct 19–25 | Load data, dev split, majority + TF-IDF baselines; first experiment |
| Oct 26–Nov 8 | Embedding model; tune both on dev; learning-curve code |
| Nov 9–20 | Final test-set runs; figures and tables; error analysis |
| Nov 21–Dec 3 | Optional extension; write report and README; **submit Dec 3** |
| Dec 4–8 | Prepare and rehearse presentation (**Dec 8**) |
