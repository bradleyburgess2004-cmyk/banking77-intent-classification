"""Text representations.  Owners: Bradley (TF-IDF), Yair (embeddings)

Both featurizers expose fit / transform so models.py can treat them the same way.
"""
import os

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline


class TfidfFeaturizer:
    """Word unigram+bigram TF-IDF (lowercased). Fit on training texts only."""

    def __init__(self, ngram_range=(1, 2), min_df=1):
        self.vectorizer = TfidfVectorizer(
            lowercase=True, ngram_range=ngram_range, min_df=min_df
        )

    def fit(self, texts):
        # Fit vocabulary/IDF weights on training texts only, so test-set words
        # never leak into the vectorizer's vocabulary.
        self.vectorizer.fit(texts)
        return self

    def transform(self, texts):
        return self.vectorizer.transform(texts)


class EmbeddingFeaturizer:
    """Frozen all-MiniLM-L6-v2 sentence embeddings (384-dim).

    fit() is a no-op. Cache embeddings to data/processed/ to avoid re-encoding.
    """

    def __init__(self, model_name: str, batch_size: int = 64, normalize: bool = True):
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self._model = None

    def _load_model(self):
        # Lazily load (and cache on the instance) since constructing a
        # SentenceTransformer is slow and only needed when transform() is called.
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, texts):
        # The embedding model is pretrained/frozen, so there's nothing to fit.
        return self

    def transform(self, texts) -> np.ndarray:
        model = self._load_model()
        embeddings = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.astype(np.float32)


def encode_and_cache(texts, cache_path: str, cfg: dict) -> np.ndarray:
    """Encode texts once and save/load a .npy cache."""
    # Short-circuit: if we've already encoded this exact text set before,
    # just load the saved array instead of re-running the (slow) model.
    if os.path.exists(cache_path):
        return np.load(cache_path)

    emb_cfg = cfg["embedding"]
    featurizer = EmbeddingFeaturizer(
        model_name=emb_cfg["model_name"],
        batch_size=emb_cfg["batch_size"],
        normalize=emb_cfg["normalize"],
    )
    embeddings = featurizer.transform(texts)

    cache_dir = os.path.dirname(cache_path)
    if cache_dir:
        # Guard against cache_path being a bare filename with no directory part.
        os.makedirs(cache_dir, exist_ok=True)
    np.save(cache_path, embeddings)

    return embeddings


# Fallback dense representations (see proposal, Risks section)
def lsa_featurizer(n_components: int = 300):
    """TruncatedSVD on TF-IDF."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1)),
        ("svd", TruncatedSVD(n_components=n_components, random_state=3803)),
    ])
