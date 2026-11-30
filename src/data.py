"""Data loading, dev split, and per-class subsampling.  Owner: Bradley

All randomness comes from seeds in config.yaml.
"""
import pandas as pd


def load_config(path: str = "config.yaml") -> dict:
    """Read config.yaml into a dict."""
    raise NotImplementedError  # TODO


def load_banking77(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Return (train_df, test_df, label_names) from data/raw/.

    Columns: text, category, label (int id in categories.json order).
    """
    raise NotImplementedError  # TODO


def make_dev_split(train_df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 10% dev split from official train. Save indices to
    data/processed/dev_indices.json so every teammate uses the same split."""
    raise NotImplementedError  # TODO


def subsample_per_class(df: pd.DataFrame, k: int | str, seed: int) -> pd.DataFrame:
    """Return k examples per class (or all rows if k == 'all').
    Classes with fewer than k rows keep all of their rows."""
    raise NotImplementedError  # TODO
