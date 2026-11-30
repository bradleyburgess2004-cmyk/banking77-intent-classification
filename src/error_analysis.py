"""Error analysis.  Owner: Thavaisya

1. Top-10 most-confused intent pairs per model (symmetric off-diagonal counts),
   with 2-3 example queries each -> results/tables/confused_pairs_<model>.csv
2. Paraphrase failures: queries TF-IDF gets wrong but embeddings get right
   (low word overlap with training examples, e.g. "card hasn't shown up").
3. Keyword confusions: queries embeddings get wrong but TF-IDF gets right
   (e.g. card vs. virtual card, negation).
4. Confusion-matrix figure (optionally restricted to card-related intents).

Usage:  python -m src.error_analysis
"""


def top_confused_pairs(y_true, y_pred, labels, n: int = 10):
    raise NotImplementedError  # TODO


def disagreement_examples(pred_tfidf_csv: str, pred_emb_csv: str):
    raise NotImplementedError  # TODO


if __name__ == "__main__":
    raise NotImplementedError  # TODO
