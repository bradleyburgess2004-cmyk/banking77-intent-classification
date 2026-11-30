"""Metrics and final evaluation.  Owner: Thavaisya

--final is the ONLY code path that reads test.csv. Run it once, after tuning is frozen.
Outputs:
    results/tables/test_results.csv      (model, accuracy, macro_f1)
    results/predictions/<model>_test.csv (text, true, pred)

Usage:  python -m src.evaluate [--final]
"""
import argparse
import json
import os

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.data import load_banking77, load_config
from src.features import EmbeddingFeaturizer, TfidfFeaturizer
from src.models import build_pipeline, majority_baseline


def compute_metrics(y_true, y_pred) -> dict:
    """accuracy, macro-F1, per-class precision/recall."""
    # zero_division=0 avoids warnings/NaNs for labels with no predicted samples
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    metrics = dict(report)
    # fold accuracy/macro_f1 into the same dict so callers get one flat metrics object
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["macro_f1"] = f1_score(y_true, y_pred, average="macro")
    return metrics


def final_evaluation(cfg: dict):
    """Train all three models on full train (with tuned params), evaluate once on test."""
    train_df, test_df, label_names = load_banking77(cfg)
    processed_dir = cfg["paths"]["processed"]

    # best hyperparameters were already found during tuning and cached to disk;
    # reload them here instead of re-running the (expensive) search
    with open(os.path.join(processed_dir, "best_params_tfidf.json")) as f:
        tfidf_params = json.load(f)
    with open(os.path.join(processed_dir, "best_params_embedding.json")) as f:
        emb_params = json.load(f)

    models = {}

    majority = majority_baseline()
    majority.fit(train_df["text"], train_df["label"])
    models["majority"] = majority

    tfidf_featurizer = TfidfFeaturizer(
        ngram_range=tuple(tfidf_params["ngram_range"]), min_df=tfidf_params["min_df"]
    )
    tfidf_pipe = build_pipeline(tfidf_featurizer, tfidf_params["C"], cfg)
    tfidf_pipe.fit(train_df["text"], train_df["label"])
    models["tfidf"] = tfidf_pipe

    emb_cfg = cfg["embedding"]
    emb_featurizer = EmbeddingFeaturizer(
        model_name=emb_cfg["model_name"],
        batch_size=emb_cfg["batch_size"],
        normalize=emb_cfg["normalize"],
    )
    emb_pipe = build_pipeline(emb_featurizer, emb_params["C"], cfg)
    emb_pipe.fit(train_df["text"], train_df["label"])
    models["embedding"] = emb_pipe

    tables_dir = cfg["paths"]["tables"]
    predictions_dir = cfg["paths"]["predictions"]
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(predictions_dir, exist_ok=True)

    results_rows = []
    for name, model in models.items():
        preds = model.predict(test_df["text"])
        acc = accuracy_score(test_df["label"], preds)
        macro_f1 = f1_score(test_df["label"], preds, average="macro")
        results_rows.append({"model": name, "accuracy": acc, "macro_f1": macro_f1})

        # labels are stored as integer ids; map back to readable intent names for the CSV
        pred_df = pd.DataFrame({
            "text": test_df["text"],
            "true": test_df["label"].map(lambda i: label_names[i]),
            "pred": [label_names[p] for p in preds],
        })
        pred_df.to_csv(os.path.join(predictions_dir, f"{name}_test.csv"), index=False)

    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(os.path.join(tables_dir, "test_results.csv"), index=False)

    return results_df


def plot_test_accuracy_bar(results_csv: str, out_path: str):
    """Bar chart of final test-set accuracy ("% correct") per model, for the
    presentation -- simpler to read at a glance than the macro-F1 table."""
    import matplotlib.pyplot as plt

    from src.learning_curve import MODEL_COLORS

    df = pd.read_csv(results_csv)
    colors = [MODEL_COLORS.get(m, "#898781") for m in df["model"]]

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(df["model"], df["accuracy"], color=colors)
    # label each bar with its own percentage since a shared y-axis scale alone
    # is hard to read precisely when one bar (majority) is near zero
    for bar, acc in zip(bars, df["accuracy"]):
        ax.annotate(
            f"{acc:.1%}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4), textcoords="offset points", ha="center",
        )

    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")
    ax.set_ylabel("test-set accuracy (% correct)")
    ax.set_title("Final test-set accuracy by model")

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()

    # test.csv must stay untouched until tuning is fully frozen, so this flag is
    # required rather than defaulted to True -- it forces a conscious, one-time choice
    if not args.final:
        raise SystemExit(
            "Refusing to run without --final: this is the only code path allowed to "
            "touch test.csv, and it is a deliberate one-time action. "
            "Run `python -m src.evaluate --final` to proceed."
        )

    cfg = load_config()
    results = final_evaluation(cfg)
    print(results)

    tables_dir = cfg["paths"]["tables"]
    figures_dir = cfg["paths"]["figures"]
    bar_path = os.path.join(figures_dir, "test_accuracy_bar.png")
    plot_test_accuracy_bar(os.path.join(tables_dir, "test_results.csv"), bar_path)
    print(f"Wrote {bar_path}")
