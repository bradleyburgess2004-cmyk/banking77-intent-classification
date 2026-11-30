"""Text representations.  Owners: Bradley (TF-IDF), Yair (embeddings)

Both featurizers expose fit / transform so models.py can treat them the same way.
"""
import numpy as np


class TfidfFeaturizer:
    """Word unigram+bigram TF-IDF (lowercased). Fit on training texts only."""

    def __init__(self, ngram_range=(1, 2), min_df=1):
        raise NotImplementedError  # TODO

    def fit(self, texts): ...
    def transform(self, texts): ...


class EmbeddingFeaturizer:
    """Frozen all-MiniLM-L6-v2 sentence embeddings (384-dim).

    fit() is a no-op. Cache embeddings to data/processed/ to avoid re-encoding.
    """

    def __init__(self, model_name: str, batch_size: int = 64, normalize: bool = True):
        raise NotImplementedError  # TODO

    def fit(self, texts): ...
    def transform(self, texts) -> np.ndarray: ...


def encode_and_cache(texts, cache_path: str, cfg: dict) -> np.ndarray:
    """Encode texts once and save/load a .npy cache."""
    raise NotImplementedError  # TODO


# Fallback dense representations (see proposal, Risks section)
def lsa_featurizer(n_components: int = 300):
    """TruncatedSVD on TF-IDF."""
    raise NotImplementedError  # TODO
