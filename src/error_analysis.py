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
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.data import load_config


def top_confused_pairs(y_true, y_pred, labels, n: int = 10, texts=None):
    """Return the n most-confused unordered label pairs by symmetric
    off-diagonal confusion-matrix counts, each with 2-3 example queries.

    y_true, y_pred: sequences of label names (or ids), aligned with `texts`.
    labels: ordered list of label names defining the confusion-matrix axes.
    texts: optional sequence of query strings aligned with y_true/y_pred,
           used to pull example queries for each confused pair.

    Returns a list of dicts: {label_a, label_b, count, examples}.
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    n_labels = len(labels)

    # Only look at i < j so each unordered pair (a, b) is counted once.
    # cm[i, j] + cm[j, i] merges "a predicted as b" and "b predicted as a"
    # into a single symmetric confusion count for the pair.
    pairs = []
    for i in range(n_labels):
        for j in range(i + 1, n_labels):
            count = cm[i, j] + cm[j, i]
            if count > 0:
                pairs.append((labels[i], labels[j], count))

    pairs.sort(key=lambda p: p[2], reverse=True)
    top_pairs = pairs[:n]

    results = []
    y_true = list(y_true)
    y_pred = list(y_pred)
    for label_a, label_b, count in top_pairs:
        examples = []
        if texts is not None:
            texts = list(texts)
            for t, yt, yp in zip(texts, y_true, y_pred):
                # Set comparison so it matches the mix-up in either direction
                # (true=a/pred=b or true=b/pred=a), but yt != yp excludes
                # correct predictions where true and pred happen to both be
                # in {label_a, label_b} (i.e. yt == yp == one of them).
                if {yt, yp} == {label_a, label_b} and yt != yp:
                    examples.append(t)
                if len(examples) >= 3:
                    break
        results.append({
            "label_a": label_a,
            "label_b": label_b,
            "count": count,
            "examples": examples,
        })
    return results


def disagreement_examples(pred_tfidf_csv: str, pred_emb_csv: str):
    """Load <model>_test.csv prediction files (columns text, true, pred) and find:
    (a) paraphrase failures: tfidf wrong, embedding right
    (b) keyword confusions: embedding wrong, tfidf right

    Returns (paraphrase_failures_df, keyword_confusions_df), each with
    columns text, true, tfidf_pred, emb_pred.
    """
    tfidf_df = pd.read_csv(pred_tfidf_csv)
    emb_df = pd.read_csv(pred_emb_csv)

    # Join the two prediction files on the shared (text, true) key so each
    # row has both models' predictions side by side; suffixes disambiguate
    # the "pred" column that both CSVs have, then we rename to clearer names.
    merged = tfidf_df.merge(
        emb_df, on=["text", "true"], suffixes=("_tfidf", "_emb")
    )
    merged = merged.rename(columns={"pred_tfidf": "tfidf_pred", "pred_emb": "emb_pred"})

    tfidf_wrong = merged["tfidf_pred"] != merged["true"]
    emb_wrong = merged["emb_pred"] != merged["true"]
    emb_right = ~emb_wrong
    tfidf_right = ~tfidf_wrong

    paraphrase_failures = merged[tfidf_wrong & emb_right][
        ["text", "true", "tfidf_pred", "emb_pred"]
    ].reset_index(drop=True)
    keyword_confusions = merged[emb_wrong & tfidf_right][
        ["text", "true", "tfidf_pred", "emb_pred"]
    ].reset_index(drop=True)

    return paraphrase_failures, keyword_confusions


def _confusion_matrix_figure(y_true, y_pred, labels, out_path, title):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    # Scale figure size with the number of labels so the heatmap stays
    # readable whether it's a handful of card-related intents or all 77.
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.6), max(5, len(labels) * 0.5)))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels,
                cmap="Blues", ax=ax, cbar=False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    cfg = load_config()
    predictions_dir = cfg["paths"]["predictions"]
    tables_dir = cfg["paths"]["tables"]
    figures_dir = cfg["paths"]["figures"]
    n = cfg["evaluation"]["top_confused_pairs"]
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    model_names = ["majority", "tfidf", "embedding"]
    card_labels = None

    for model in model_names:
        pred_path = os.path.join(predictions_dir, f"{model}_test.csv")
        if not os.path.exists(pred_path):
            # test.csv predictions only exist after the held-out final eval
            # has been run on purpose (`evaluate --final`), so this script
            # can be run earlier without crashing -- it just skips the model.
            print(f"Skipping {model}: {pred_path} not found (run `python -m src.evaluate --final` first)")
            continue

        df = pd.read_csv(pred_path)
        labels = sorted(set(df["true"]) | set(df["pred"]))
        # Compute the card-related label subset once (from whichever model
        # is processed first) and reuse it for every model's figure, so all
        # confusion-matrix plots share the same axes for easy comparison.
        if card_labels is None:
            card_labels = sorted(l for l in labels if "card" in l)

        pairs = top_confused_pairs(df["true"], df["pred"], labels, n=n, texts=df["text"])
        pairs_df = pd.DataFrame(pairs)
        pairs_df.to_csv(os.path.join(tables_dir, f"confused_pairs_{model}.csv"), index=False)
        print(f"Wrote confused_pairs_{model}.csv ({len(pairs_df)} pairs)")

        # Restrict the plotted confusion matrix to card-related intents
        # (there are too many of the 77 labels to plot all of them
        # legibly); fall back to the full label set if none matched "card".
        fig_labels = card_labels if card_labels else labels
        fig_path = os.path.join(figures_dir, f"confusion_matrix_{model}.png")
        _confusion_matrix_figure(
            df["true"], df["pred"], fig_labels, fig_path,
            title=f"{model}: confusion matrix (card-related intents)",
        )
        print(f"Wrote {fig_path}")

    tfidf_csv = os.path.join(predictions_dir, "tfidf_test.csv")
    emb_csv = os.path.join(predictions_dir, "embedding_test.csv")
    # Only run the tfidf-vs-embedding comparison if both models' held-out
    # predictions are available to merge.
    if os.path.exists(tfidf_csv) and os.path.exists(emb_csv):
        paraphrase_failures, keyword_confusions = disagreement_examples(tfidf_csv, emb_csv)
        print(f"\nParaphrase failures (tfidf wrong, embedding right): {len(paraphrase_failures)}")
        print(paraphrase_failures.head(5).to_string(index=False))
        print(f"\nKeyword confusions (embedding wrong, tfidf right): {len(keyword_confusions)}")
        print(keyword_confusions.head(5).to_string(index=False))
    else:
        print("Skipping disagreement_examples: tfidf/embedding predictions not found")
