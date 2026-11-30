"""Learning-curve experiment.  Owner: Yair

For k in {5, 10, 25, 50, all} and seed in {0..4}:
    subsample k examples/class from train (same subsample for both models),
    fit TF-IDF+LR and Embedding+LR with tuned params,
    score accuracy & macro-F1 on dev (development) or test (--final).
Save long-format CSV: model, k, seed, accuracy, macro_f1
-> results/tables/learning_curve.csv
Plot mean ± std macro-F1 vs k -> results/figures/learning_curve.png

Usage:  python -m src.learning_curve [--final]
"""
import argparse
import json
import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.data import load_banking77, load_config, make_dev_split, subsample_per_class
from src.features import TfidfFeaturizer, encode_and_cache
from src.models import build_pipeline


def run_learning_curve(cfg: dict, final: bool = False):
    """Sweep (k, seed), fit tfidf+LR and embedding+LR on the same subsample,
    score on dev (or test if final=True), append rows to
    results/tables/learning_curve.csv."""
    train_df, test_df, _ = load_banking77(cfg)
    fit_pool, dev_df = make_dev_split(train_df, cfg)
    # Default to the dev split so test.csv stays untouched during normal/tuning
    # runs; only evaluate on the held-out test set when --final is passed.
    eval_df = test_df if final else dev_df

    processed_dir = cfg["paths"]["processed"]
    with open(os.path.join(processed_dir, "best_params_tfidf.json")) as f:
        tfidf_params = json.load(f)
    with open(os.path.join(processed_dir, "best_params_embedding.json")) as f:
        emb_params = json.load(f)

    # Embed the full fit_pool once (encode_and_cache reuses the .npy on disk if it
    # already exists), then slice out each subsample's rows by position below
    # instead of re-encoding text for every (k, seed) pair.
    fit_emb = encode_and_cache(
        fit_pool["text"].tolist(), os.path.join(processed_dir, "emb_fit.npy"), cfg
    )
    # Use a separate cache file depending on whether we're evaluating on dev or
    # the held-out test set, so --final runs don't clobber the dev embeddings.
    eval_cache_name = "emb_test.npy" if final else "emb_dev.npy"
    eval_emb = encode_and_cache(
        eval_df["text"].tolist(), os.path.join(processed_dir, eval_cache_name), cfg
    )
    # Maps each fit_pool row's (non-contiguous) DataFrame index to its 0-based
    # row position in fit_emb, so subsample indices can be used to index the array.
    pos_lookup = pd.Series(range(len(fit_pool)), index=fit_pool.index)

    rows = []
    for k in cfg["learning_curve"]["examples_per_class"]:
        for seed in cfg["learning_curve"]["seeds"]:
            sub = subsample_per_class(fit_pool, k, seed)

            tfidf_feat = TfidfFeaturizer(
                ngram_range=tuple(tfidf_params["ngram_range"]),
                min_df=tfidf_params["min_df"],
            )
            tfidf_pipe = build_pipeline(tfidf_feat, tfidf_params["C"], cfg)
            tfidf_pipe.fit(sub["text"], sub["label"])
            tfidf_preds = tfidf_pipe.predict(eval_df["text"])
            rows.append({
                "model": "tfidf",
                "k": k,
                "seed": seed,
                "accuracy": accuracy_score(eval_df["label"], tfidf_preds),
                "macro_f1": f1_score(eval_df["label"], tfidf_preds, average="macro"),
            })

            # Translate the subsample's DataFrame indices into row positions so we
            # can pull the matching pre-computed embedding rows out of fit_emb.
            positions = pos_lookup.loc[sub.index].values
            emb_sub = fit_emb[positions]
            clf = LogisticRegression(
                C=emb_params["C"],
                max_iter=cfg["logistic_regression"]["max_iter"],
                solver=cfg["logistic_regression"]["solver"],
            )
            clf.fit(emb_sub, sub["label"])
            emb_preds = clf.predict(eval_emb)
            rows.append({
                "model": "embedding",
                "k": k,
                "seed": seed,
                "accuracy": accuracy_score(eval_df["label"], emb_preds),
                "macro_f1": f1_score(eval_df["label"], emb_preds, average="macro"),
            })

    results_df = pd.DataFrame(rows)
    tables_dir = cfg["paths"]["tables"]
    os.makedirs(tables_dir, exist_ok=True)
    results_df.to_csv(os.path.join(tables_dir, "learning_curve.csv"), index=False)
    return results_df


def _k_sort_key(k):
    # k is usually an int (examples per class) but can also be the string "all"
    # (use the whole fit pool); sort numeric k's in order, with "all" placed last.
    try:
        return (0, int(k))
    except ValueError:
        return (1, 0)


# Fixed per-model colors, shared across every figure in results/figures/ so the
# same model always reads as the same color in the report/slides. Majority gets a
# muted gray since it's a trivial reference line, not a model being compared.
MODEL_COLORS = {"embedding": "#2a78d6", "tfidf": "#eb6834", "majority": "#898781"}


def plot_learning_curve(results_csv: str, out_path: str, metric: str = "macro_f1"):
    """Load results_csv, plot mean +/- std of `metric` vs k, one line per model,
    save to out_path. metric is "macro_f1" (default) or "accuracy" -- the latter
    is the simpler "% correct" framing used for the team's presentation."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    df = pd.read_csv(results_csv)
    # Determine the correct x-axis order (numeric k's ascending, "all" last)
    # before converting k to strings, since string sort would put "10" before "5".
    k_order = sorted(df["k"].unique(), key=_k_sort_key)
    df["k"] = df["k"].astype(str)
    k_order = [str(k) for k in k_order]

    summary = (
        df.groupby(["model", "k"])[metric]
        .agg(["mean", "std"])
        .reset_index()
    )

    metric_label = "accuracy (% correct)" if metric == "accuracy" else "macro-F1"

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7, 5))
    for model_name, group in summary.groupby("model"):
        # Reindex to k_order so each model's line is plotted with k's in the
        # same (numeric-then-"all") order rather than groupby's default order.
        group = group.set_index("k").loc[k_order].reset_index()
        ax.errorbar(
            group["k"], group["mean"], yerr=group["std"].fillna(0),
            marker="o", capsize=3, label=model_name,
            color=MODEL_COLORS.get(model_name),
        )

    if metric == "accuracy":
        ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")

    ax.set_xlabel("examples per class (k)")
    ax.set_ylabel(metric_label)
    ax.set_title(f"Learning curve: {metric_label} vs training set size")
    ax.legend()
    fig.tight_layout()

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    run_learning_curve(cfg, final=args.final)

    tables_dir = cfg["paths"]["tables"]
    figures_dir = cfg["paths"]["figures"]
    results_csv = os.path.join(tables_dir, "learning_curve.csv")

    out_path = os.path.join(figures_dir, "learning_curve.png")
    plot_learning_curve(results_csv, out_path, metric="macro_f1")

    # simpler "% correct" version of the same plot, for presentation interpretability
    accuracy_out_path = os.path.join(figures_dir, "learning_curve_accuracy.png")
    plot_learning_curve(results_csv, accuracy_out_path, metric="accuracy")

    print(f"Wrote {results_csv}, {out_path}, and {accuracy_out_path}")
