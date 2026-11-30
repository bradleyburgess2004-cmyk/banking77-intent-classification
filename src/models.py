"""Model wrappers. The classifier is identical for TF-IDF and embeddings;
only the featurizer changes."""


def majority_baseline():
    """sklearn DummyClassifier(strategy='most_frequent')."""
    raise NotImplementedError  # TODO


def build_pipeline(featurizer, C: float, cfg: dict):
    """featurizer -> multinomial LogisticRegression(C=C, max_iter from cfg)."""
    raise NotImplementedError  # TODO
