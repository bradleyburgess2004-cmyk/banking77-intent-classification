"""Data loading, dev split, and per-class subsampling.  Owner: Bradley

All randomness comes from seeds in config.yaml.
"""
import json
import os

import pandas as pd
import yaml


def load_config(path: str = "config.yaml") -> dict:
    """Read config.yaml into a dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def load_banking77(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Return (train_df, test_df, label_names) from data/raw/.

    Columns: text, category, label (int id in categories.json order).
    """
    with open(cfg["paths"]["categories"]) as f:
        label_names = json.load(f)
    # Position in categories.json is the int label id, so every teammate/model gets the same mapping.
    label_to_id = {name: i for i, name in enumerate(label_names)}

    train_df = pd.read_csv(cfg["paths"]["train"])
    test_df = pd.read_csv(cfg["paths"]["test"])
    train_df["label"] = train_df["category"].map(label_to_id)
    test_df["label"] = test_df["category"].map(label_to_id)

    return train_df, test_df, label_names


def make_dev_split(train_df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 10% dev split from official train. Save indices to
    data/processed/dev_indices.json so every teammate uses the same split."""
    processed_dir = cfg["paths"]["processed"]
    os.makedirs(processed_dir, exist_ok=True)
    indices_path = os.path.join(processed_dir, "dev_indices.json")

    seed = cfg["split"]["seed"]
    dev_fraction = cfg["split"]["dev_fraction"]

    # If a previous run already picked the dev rows, reuse those exact indices instead of
    # resampling, so the split stays identical across runs/teammates even if code changes.
    if os.path.exists(indices_path):
        with open(indices_path) as f:
            dev_indices = json.load(f)
        dev_mask = train_df.index.isin(dev_indices)
        dev_df = train_df[dev_mask]
        fit_df = train_df[~dev_mask]
        return fit_df, dev_df

    # Sample dev_fraction of each class separately (not a single random sample of the whole
    # df) so every class is represented in dev proportionally to its size in train.
    dev_parts = []
    for _, group in train_df.groupby("label"):
        n_dev = max(1, round(len(group) * dev_fraction))
        dev_parts.append(group.sample(n=n_dev, random_state=seed))
    dev_df = pd.concat(dev_parts).sort_index()
    fit_df = train_df.drop(dev_df.index)

    with open(indices_path, "w") as f:
        json.dump(dev_df.index.tolist(), f)

    return fit_df, dev_df


def subsample_per_class(df: pd.DataFrame, k: int | str, seed: int) -> pd.DataFrame:
    """Return k examples per class (or all rows if k == 'all').
    Classes with fewer than k rows keep all of their rows."""
    if k == "all":
        return df

    parts = []
    for _, group in df.groupby("label"):
        # Cap at the group size so small classes just contribute everything they have,
        # rather than sample() raising an error for requesting more rows than exist.
        n = min(k, len(group))
        parts.append(group.sample(n=n, random_state=seed))
    return pd.concat(parts).sort_index()


if __name__ == "__main__":
    cfg = load_config()
    train_df, test_df, label_names = load_banking77(cfg)
    fit_df, dev_df = make_dev_split(train_df, cfg)
    print(f"train={len(train_df)} fit={len(fit_df)} dev={len(dev_df)} test={len(test_df)} "
          f"classes={len(label_names)}")
