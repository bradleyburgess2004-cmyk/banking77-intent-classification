# Data

## BANKING77

- **Source:** PolyAI — https://github.com/PolyAI-LDN/task-specific-datasets (also on Hugging Face as `PolyAI/banking77`)
- **Paper:** Casanueva et al. (2020), *Efficient Intent Detection with Dual Sentence Encoders*
- **License:** CC-BY-4.0 (attribution required — cite the paper in the report)

## Files in `raw/` (do not edit)

| File | Rows | Columns |
|---|---|---|
| `train.csv` | 10,003 | `text`, `category` |
| `test.csv` | 3,080 | `text`, `category` |
| `categories.json` | 77 | list of intent label strings |

- Train: 35–187 examples per intent (imbalanced). Test: exactly 40 per intent (balanced).
- No missing values. Labels are strings (e.g. `card_arrival`); map to integer ids via `categories.json` order.
- Verify integrity: `cd data/raw && sha256sum -c SHA256SUMS`

## `processed/` (generated, git-ignored)

- `dev_indices.json` — row indices of the stratified 10% dev split (seed from `config.yaml`). Commit this one file so all three of us use the same split.
- `embeddings_*.npy` — cached MiniLM embeddings so we only encode once.

## ⚠️ Test-set rule

`test.csv` is touched **once**, by `src/evaluate.py --final`, after all tuning is frozen. All development, tuning and learning-curve debugging uses the dev split.
