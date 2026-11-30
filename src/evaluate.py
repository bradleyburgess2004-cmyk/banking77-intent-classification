"""Metrics and final evaluation.  Owner: Thavaisya

--final is the ONLY code path that reads test.csv. Run it once, after tuning is frozen.
Outputs:
    results/tables/test_results.csv      (model, accuracy, macro_f1)
    results/predictions/<model>_test.csv (text, true, pred)

Usage:  python -m src.evaluate [--final]
"""


def compute_metrics(y_true, y_pred) -> dict:
    """accuracy, macro-F1, per-class precision/recall."""
    raise NotImplementedError  # TODO


def final_evaluation(cfg: dict):
    """Train all three models on full train (with tuned params), evaluate once on test."""
    raise NotImplementedError  # TODO


if __name__ == "__main__":
    raise NotImplementedError  # TODO
