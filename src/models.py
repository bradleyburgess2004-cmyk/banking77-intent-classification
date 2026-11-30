"""Model wrappers. The classifier is identical for TF-IDF and embeddings;
only the featurizer changes."""
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def majority_baseline():
    """sklearn DummyClassifier(strategy='most_frequent')."""
    return DummyClassifier(strategy="most_frequent")


class _FeaturizerAdapter(BaseEstimator, TransformerMixin):
    """Wraps a fit/transform-only featurizer so sklearn's Pipeline can use it."""

    def __init__(self, featurizer):
        self.featurizer = featurizer

    def fit(self, X, y=None):
        # y is unused: the featurizer (TF-IDF/embeddings) only needs the text,
        # but Pipeline.fit always calls step.fit(X, y), so the signature must accept it.
        self.featurizer.fit(X)
        return self

    def transform(self, X):
        return self.featurizer.transform(X)


def build_pipeline(featurizer, C: float, cfg: dict):
    """featurizer -> multinomial LogisticRegression(C=C, max_iter from cfg)."""
    clf = LogisticRegression(
        C=C,
        max_iter=cfg["logistic_regression"]["max_iter"],
        solver=cfg["logistic_regression"]["solver"],
    )
    return Pipeline([
        # _FeaturizerAdapter lets either TF-IDF or an embeddings featurizer sit in
        # the same Pipeline slot, so downstream code is identical regardless of
        # which one build_pipeline was given.
        ("featurizer", _FeaturizerAdapter(featurizer)),
        ("clf", clf),
    ])
