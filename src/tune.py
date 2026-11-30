"""Hyperparameter tuning on the DEV set only (never test).

Grids come from config.yaml (tfidf.grid, embedding.grid).
Writes results/tables/tuning_<model>.csv and the chosen params.

Usage:  python -m src.tune --model tfidf|embedding
"""
import argparse
import itertools
import json
import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.data import load_banking77, load_config, make_dev_split
from src.features import EmbeddingFeaturizer, TfidfFeaturizer, encode_and_cache
from src.models import build_pipeline


def tune(model_name: str, cfg: dict) -> dict:
    """Grid search on train-minus-dev, score macro-F1 on dev, return best params."""
    # Only the train split is used here (test is discarded via `_`), and it is
    # further split into fit/dev so tuning never touches the held-out test set.
    train_df, _, _ = load_banking77(cfg)
    fit_df, dev_df = make_dev_split(train_df, cfg)
    grid = cfg[model_name]["grid"]

    rows = []
    if model_name == "tfidf":
        # Brute-force every combination of the three hyperparameters.
        for ngram_range, min_df, C in itertools.product(
            grid["ngram_range"], grid["min_df"], grid["C"]
        ):
            featurizer = TfidfFeaturizer(ngram_range=tuple(ngram_range), min_df=min_df)
            pipe = build_pipeline(featurizer, C, cfg)
            pipe.fit(fit_df["text"], fit_df["label"])
            preds = pipe.predict(dev_df["text"])
            macro_f1 = f1_score(dev_df["label"], preds, average="macro")
            acc = accuracy_score(dev_df["label"], preds)
            rows.append({
                # Stored as a string because ngram_range is a tuple, which isn't a
                # clean CSV cell; it gets eval()'d back into a tuple below.
                "ngram_range": str(tuple(ngram_range)),
                "min_df": min_df,
                "C": C,
                "accuracy": acc,
                "macro_f1": macro_f1,
            })

    elif model_name == "embedding":
        emb_cfg = cfg["embedding"]
        processed_dir = cfg["paths"]["processed"]
        fit_cache = os.path.join(processed_dir, "emb_fit.npy")
        dev_cache = os.path.join(processed_dir, "emb_dev.npy")
        # Embeddings are expensive to compute, so encode_and_cache() reuses a
        # cached .npy file on disk instead of re-encoding fit/dev text for every
        # value of C tried in the loop below.
        fit_emb = encode_and_cache(fit_df["text"].tolist(), fit_cache, cfg)
        dev_emb = encode_and_cache(dev_df["text"].tolist(), dev_cache, cfg)

        for C in grid["C"]:
            clf = LogisticRegression(
                C=C,
                max_iter=cfg["logistic_regression"]["max_iter"],
                solver=cfg["logistic_regression"]["solver"],
            )
            clf.fit(fit_emb, fit_df["label"])
            preds = clf.predict(dev_emb)
            macro_f1 = f1_score(dev_df["label"], preds, average="macro")
            acc = accuracy_score(dev_df["label"], preds)
            rows.append({"C": C, "accuracy": acc, "macro_f1": macro_f1})

    else:
        raise ValueError(f"unknown model_name: {model_name}")

    results_df = pd.DataFrame(rows)
    tables_dir = cfg["paths"]["tables"]
    os.makedirs(tables_dir, exist_ok=True)
    results_df.to_csv(os.path.join(tables_dir, f"tuning_{model_name}.csv"), index=False)

    # Pick the row with the highest dev macro-F1 as the winning hyperparameters.
    best_row = results_df.loc[results_df["macro_f1"].idxmax()]
    if model_name == "tfidf":
        best_params = {
            # Reverse the str(tuple(...)) done above when the row was built.
            "ngram_range": eval(best_row["ngram_range"]),
            "min_df": int(best_row["min_df"]),
            "C": float(best_row["C"]),
        }
    else:
        best_params = {"C": float(best_row["C"])}

    processed_dir = cfg["paths"]["processed"]
    os.makedirs(processed_dir, exist_ok=True)
    with open(os.path.join(processed_dir, f"best_params_{model_name}.json"), "w") as f:
        json.dump(best_params, f)

    return best_params


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["tfidf", "embedding"], required=True)
    args = parser.parse_args()

    cfg = load_config()
    best = tune(args.model, cfg)
    print(f"Best params for {args.model}: {best}")
