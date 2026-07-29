"""
Unsupervised domain prototypes for the MCQ dataset.

SBERT-encode prompts, cluster with KMeans, expose a SOFT membership
distribution over clusters (no hard label, no dimensionality reduction).
sentence_transformers is imported lazily so this module imports on CPU
machines without it installed (encoding runs on Kaggle).
"""

import json
import numpy as np
from sklearn.cluster import KMeans

DEFAULT_SBERT = 'all-MiniLM-L6-v2'
EMB_DIM = 384


def encode_prompts(prompts, model_name: str = DEFAULT_SBERT, batch_size: int = 64) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    embs = model.encode(
        list(prompts), batch_size=batch_size,
        show_progress_bar=False, normalize_embeddings=True,
    )
    return np.asarray(embs, dtype='float32')


class DomainModel:
    def __init__(self, n_domains: int = 6, random_state: int = 42, temperature: float = 1.0):
        self.n_domains = n_domains
        self.random_state = random_state
        self.temperature = temperature
        self.centroids = None  # (K, D)

    def fit_from_embeddings(self, embs: np.ndarray) -> 'DomainModel':
        km = KMeans(n_clusters=self.n_domains, random_state=self.random_state, n_init=10)
        km.fit(np.asarray(embs, dtype='float32'))
        self.centroids = km.cluster_centers_.astype('float32')
        return self

    def fit(self, prompts, encoder=encode_prompts) -> 'DomainModel':
        return self.fit_from_embeddings(encoder(prompts))

    def _distances(self, embs: np.ndarray) -> np.ndarray:
        embs = np.asarray(embs, dtype='float32')
        # (N, K) Euclidean distance to each centroid
        diff = embs[:, None, :] - self.centroids[None, :, :]
        return np.linalg.norm(diff, axis=2)

    def soft_membership(self, embs: np.ndarray) -> np.ndarray:
        d = self._distances(embs)
        logits = -d / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def top_domain(self, embs: np.ndarray) -> np.ndarray:
        return self.soft_membership(embs).argmax(axis=1).astype(int)

    def save(self, path: str) -> None:
        np.savez(path, centroids=self.centroids,
                 config=json.dumps({'n_domains': self.n_domains,
                                     'random_state': self.random_state,
                                     'temperature': self.temperature}))

    @classmethod
    def load(cls, path: str) -> 'DomainModel':
        data = np.load(path, allow_pickle=True)
        cfg = json.loads(str(data['config']))
        dm = cls(n_domains=cfg['n_domains'], random_state=cfg['random_state'],
                 temperature=cfg['temperature'])
        dm.centroids = data['centroids'].astype('float32')
        return dm
