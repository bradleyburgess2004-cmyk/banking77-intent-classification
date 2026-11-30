# How Much Labeled Data Do You Need?
### Comparing Word Features and Sentence Embeddings for Customer-Service Intent Classification

**ISYE 3803 · Fall 2026 · Final Project**
Team: Bradley Burgess · Thavaisya Ananth · Yair Hojberg

> **Status:** All three models implemented and reproducible end-to-end via `bash scripts/run_all.sh`. Test-set results: majority 0.013 acc / 0.0003 macro-F1, TF-IDF+LR 0.894 / 0.894, embedding+LR 0.931 / 0.931. See [`docs/proposal.pdf`](docs/proposal.pdf) for the approved proposal.

---

## Research question

Do pretrained sentence embeddings improve intent classification over TF-IDF word/n-gram features, and how does the gap change as labeled training data shrinks?

## Models (identical splits, identical classifier)

| Model | Representation | Classifier |
|---|---|---|
| Trivial baseline | — (majority class) | — |
| Simple baseline | TF-IDF, word unigrams + bigrams | Multinomial logistic regression |
| Comparison model | `all-MiniLM-L6-v2` sentence embeddings (frozen) | Multinomial logistic regression |

Only the text representation changes, so performance differences can be attributed to it.

## Experiments

1. **Pipeline check:** TF-IDF + LR on full train set must clearly beat majority baseline on the dev set.
2. **Learning curve:** train both models on **5, 10, 25, 50, and all** examples per class, **5 random subsamples** each; report mean ± std of macro-F1 and accuracy.
3. **Error analysis:** 10 most-confused intent pairs with example queries; paraphrase failures (TF-IDF) vs. single-keyword confusions (embeddings, e.g. `card` vs. `virtual card`).

## Data

**BANKING77** (Casanueva et al., 2020), CC-BY-4.0 — included in [`data/raw/`](data/raw/). See [`data/README.md`](data/README.md).

| Split | Queries | Notes |
|---|---|---|
| Official train | 10,003 | 35–187 per class; we carve a stratified 10% **dev** set from this |
| Official test | 3,080 | exactly 40 per class; **used once, at the end** |

## Repository layout

```
├── config.yaml              # seeds, split sizes, hyperparameter grids (single source of truth)
├── requirements.txt
├── data/
│   ├── raw/                 # BANKING77 train.csv, test.csv, categories.json (+ SHA256SUMS)
│   └── processed/           # dev split + cached embeddings (generated, git-ignored)
├── src/
│   ├── data.py              # load data, stratified dev split, per-class subsampling   [Bradley]
│   ├── features.py          # TF-IDF and MiniLM embedding featurizers                  [Bradley / Yair]
│   ├── models.py            # majority baseline + logistic regression wrappers
│   ├── tune.py              # dev-set hyperparameter search                            [Bradley / Yair]
│   ├── learning_curve.py    # 5/10/25/50/all × 5 seeds experiment                      [Yair]
│   ├── evaluate.py          # metrics, final test-set evaluation                       [Thavaisya]
│   └── error_analysis.py    # confusion pairs, paraphrase / keyword failure cases      [Thavaisya]
├── scripts/
│   └── run_all.sh           # end-to-end reproduction entry point
├── notebooks/               # exploration only — final numbers must come from src/
├── results/
│   ├── figures/             # learning-curve plot, confusion figures
│   ├── tables/              # test-set results table, top-10 confused pairs
│   └── predictions/         # per-query predictions for error analysis
├── report/                  # final report (due Dec 3)
├── presentation/            # slides (Dec 8)
└── docs/
    ├── proposal.pdf
    └── CONTRIBUTING.md      # team workflow, rules for test-set use
```

## Setup

```bash
git clone <repo-url>
cd banking77-intent-classification
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
sha256sum -c data/raw/SHA256SUMS                         # verify data (run inside data/raw/)
```

No GPU or paid API is required. The MiniLM model (~90 MB) downloads automatically on first use.

## Reproducing results *(once implemented)*

```bash
bash scripts/run_all.sh
```

## Deliverables checklist

- [x] Reproducible code for all three models
- [x] Test-set results table (accuracy, macro-F1)
- [x] Learning-curve plot (macro-F1 vs. examples/class, error bars)
- [x] Top-10 confused intent pairs with example queries
- [x] README reproduces all results
- [ ] Report — **Dec 3**
- [ ] Presentation — **Dec 8** (equal speaking parts)

Optional (only if core is done): feed-forward NN on embeddings · TF-IDF + embedding concatenation · zero-shot LLM on a fixed 200-query test subset.

## Fallbacks

If `sentence-transformers` or the model download fails: averaged GloVe vectors or TruncatedSVD (LSA) on TF-IDF as the dense representation. If 77-class error analysis is unwieldy: restrict to card-related intents.

## References

- Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). *Efficient Intent Detection with Dual Sentence Encoders.* NLP4ConvAI. https://huggingface.co/datasets/PolyAI/banking77
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT.* EMNLP. https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12.
