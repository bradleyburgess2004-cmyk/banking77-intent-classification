"""Hyperparameter tuning on the DEV set only (never test).

Grids come from config.yaml (tfidf.grid, embedding.grid).
Writes results/tables/tuning_<model>.csv and the chosen params.

Usage:  python -m src.tune --model tfidf|embedding
"""


def tune(model_name: str, cfg: dict) -> dict:
    """Grid search on train-minus-dev, score macro-F1 on dev, return best params."""
    raise NotImplementedError  # TODO


if __name__ == "__main__":
    raise NotImplementedError  # TODO: argparse --model
