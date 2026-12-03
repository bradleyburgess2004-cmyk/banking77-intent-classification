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
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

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


def per_class_metrics(pred_tfidf_csv: str, pred_emb_csv: str) -> pd.DataFrame:
    """Per-class precision / recall / F1 for both models side by side
    (proposal Section 4), computed from the saved test predictions so the
    test set is not re-read. Sorted by embedding F1 gain over TF-IDF."""
    frames = []
    for name, path in [("tfidf", pred_tfidf_csv), ("emb", pred_emb_csv)]:
        df = pd.read_csv(path)
        rep = classification_report(df["true"], df["pred"], output_dict=True, zero_division=0)
        rows = {k: v for k, v in rep.items() if k not in ("accuracy", "macro avg", "weighted avg")}
        out = pd.DataFrame(rows).T[["precision", "recall", "f1-score"]]
        out.columns = [f"precision_{name}", f"recall_{name}", f"f1_{name}"]
        frames.append(out)
    merged = frames[0].join(frames[1])
    merged["f1_gain_emb"] = merged["f1_emb"] - merged["f1_tfidf"]
    merged.index.name = "intent"
    return merged.sort_values("f1_gain_emb", ascending=False)


_TOKEN = re.compile(r"[a-z0-9']+")
# Negation cues; note "n't" catches hasn't / didn't / can't etc.
_NEGATION = re.compile(r"n't|\bnot\b|\bnever\b|\bno\b|\bnon\b|cannot", re.IGNORECASE)


def _tokens(text: str) -> set:
    return set(_TOKEN.findall(text.lower()))


def word_overlap_with_true_class(texts, true_labels, train_csv: str):
    """For each test query, the highest word-level Jaccard similarity to any
    TRAINING query of its true intent. Low values = the query is phrased
    unlike anything the model saw for that intent (a paraphrase)."""
    train = pd.read_csv(train_csv)
    by_class = {}
    for text, cat in zip(train["text"], train["category"]):
        by_class.setdefault(cat, []).append(_tokens(text))
    scores = []
    for text, label in zip(texts, true_labels):
        q = _tokens(text)
        scores.append(max((len(q & t) / len(q | t) for t in by_class.get(label, []) if q | t), default=0.0))
    return scores


def error_type_summary(pred_tfidf_csv: str, pred_emb_csv: str, train_csv: str):
    """Error rate of each model by (a) word-overlap quartile with the true
    intent's training queries and (b) presence of a negation cue."""
    t = pd.read_csv(pred_tfidf_csv)
    e = pd.read_csv(pred_emb_csv)
    df = t.merge(e, on=["text", "true"], suffixes=("_tfidf", "_emb"))
    df["tfidf_wrong"] = df["pred_tfidf"] != df["true"]
    df["emb_wrong"] = df["pred_emb"] != df["true"]
    df["overlap"] = word_overlap_with_true_class(df["text"], df["true"], train_csv)
    df["overlap_quartile"] = pd.qcut(df["overlap"], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    df["has_negation"] = df["text"].str.contains(_NEGATION)

    def _summ(groupcol):
        g = df.groupby(groupcol, observed=True)
        return pd.DataFrame({
            "n": g.size(),
            "median_overlap": g["overlap"].median().round(3),
            "tfidf_error_pct": (g["tfidf_wrong"].mean() * 100).round(1),
            "emb_error_pct": (g["emb_wrong"].mean() * 100).round(1),
        })

    by_overlap = _summ("overlap_quartile")
    by_negation = _summ("has_negation")
    return by_overlap, by_negation


def combined_confused_pairs(pred_tfidf_csv: str, pred_emb_csv: str, n: int = 10) -> pd.DataFrame:
    """Union of each model's top-n confused pairs, with BOTH models' counts
    for every pair, so the two can be compared row by row."""
    counts = {}
    for name, path in [("tfidf", pred_tfidf_csv), ("emb", pred_emb_csv)]:
        df = pd.read_csv(path)
        wrong = df[df["true"] != df["pred"]]
        pairs = [tuple(sorted(p)) for p in zip(wrong["true"], wrong["pred"])]
        counts[name] = pd.Series(pairs, dtype=object).value_counts()
    top = set(counts["tfidf"].head(n).index) | set(counts["emb"].head(n).index)
    rows = [{"label_a": a, "label_b": b,
             "tfidf_count": int(counts["tfidf"].get((a, b), 0)),
             "emb_count": int(counts["emb"].get((a, b), 0))} for a, b in top]
    out = pd.DataFrame(rows)
    out["total"] = out["tfidf_count"] + out["emb_count"]
    return out.sort_values(["total", "tfidf_count"], ascending=False).reset_index(drop=True)


def model_agreement_summary(pred_tfidf_csv: str, pred_emb_csv: str, train_csv: str) -> pd.DataFrame:
    """How often the two models agree, plus median word overlap per group
    (cited in report Section 5.1 and 5.3)."""
    t = pd.read_csv(pred_tfidf_csv)
    e = pd.read_csv(pred_emb_csv)
    df = t.merge(e, on=["text", "true"], suffixes=("_tfidf", "_emb"))
    tw = df["pred_tfidf"] != df["true"]
    ew = df["pred_emb"] != df["true"]
    overlap = pd.Series(word_overlap_with_true_class(df["text"], df["true"], train_csv))
    groups = {
        "both_right": ~tw & ~ew,
        "tfidf_only_wrong": tw & ~ew,
        "emb_only_wrong": ew & ~tw,
        "both_wrong": tw & ew,
        "both_wrong_same_pred": tw & ew & (df["pred_tfidf"] == df["pred_emb"]),
    }
    return pd.DataFrame([
        {"group": g, "n": int(mask.sum()), "median_overlap": round(float(overlap[mask.values].median()), 3)}
        for g, mask in groups.items()
    ])


def plot_errors_by_overlap(by_overlap: pd.DataFrame, out_path: str):
    """Grouped bars: each model's error rate by word-overlap quartile."""
    from src.learning_curve import MODEL_COLORS

    labels = [str(i) for i in by_overlap.index]
    xs = range(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bt = ax.bar([x - w / 2 for x in xs], by_overlap["tfidf_error_pct"], w,
                label="tfidf", color=MODEL_COLORS["tfidf"])
    be = ax.bar([x + w / 2 for x in xs], by_overlap["emb_error_pct"], w,
                label="embedding", color=MODEL_COLORS["embedding"])
    for bars in (bt, be):
        for b in bars:
            ax.annotate(f"{b.get_height():.1f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_xlabel("word overlap with training queries of the true intent (quartile)")
    ax.set_ylabel("test error rate (%)")
    ax.set_title("Errors by word overlap: TF-IDF falls behind on unfamiliar wording")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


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

        # Save so the report can cite them (team rule: every number comes from results/).
        paraphrase_failures.to_csv(os.path.join(tables_dir, "tfidf_only_errors.csv"), index=False)
        keyword_confusions.to_csv(os.path.join(tables_dir, "embedding_only_errors.csv"), index=False)

        combined_confused_pairs(tfidf_csv, emb_csv, n=n).to_csv(
            os.path.join(tables_dir, "confused_pairs_combined.csv"), index=False)

        per_class = per_class_metrics(tfidf_csv, emb_csv)
        per_class.round(4).to_csv(os.path.join(tables_dir, "per_class_metrics.csv"))

        by_overlap, by_negation = error_type_summary(tfidf_csv, emb_csv, cfg["paths"]["train"])
        by_overlap.to_csv(os.path.join(tables_dir, "errors_by_word_overlap.csv"))
        plot_errors_by_overlap(by_overlap, os.path.join(figures_dir, "errors_by_word_overlap.png"))
        model_agreement_summary(tfidf_csv, emb_csv, cfg["paths"]["train"]).to_csv(
            os.path.join(tables_dir, "model_agreement_summary.csv"), index=False)
        by_negation.to_csv(os.path.join(tables_dir, "errors_by_negation.csv"))
        print("\nError rate by word overlap with true intent's training queries:")
        print(by_overlap.to_string())
        print("\nError rate by negation cue:")
        print(by_negation.to_string())
    else:
        print("Skipping disagreement_examples: tfidf/embedding predictions not found")
