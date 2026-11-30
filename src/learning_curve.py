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


def run_learning_curve(cfg: dict, final: bool = False):
    raise NotImplementedError  # TODO


def plot_learning_curve(results_csv: str, out_path: str):
    raise NotImplementedError  # TODO


if __name__ == "__main__":
    raise NotImplementedError  # TODO
