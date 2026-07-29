import numpy as np
from src.domains import DomainModel


def _blobs():
    rng = np.random.default_rng(0)
    a = rng.normal(loc=[5, 0, 0], scale=0.1, size=(30, 3))
    b = rng.normal(loc=[0, 5, 0], scale=0.1, size=(30, 3))
    c = rng.normal(loc=[0, 0, 5], scale=0.1, size=(30, 3))
    return np.vstack([a, b, c]).astype('float32')


def test_fit_and_top_domain_recovers_clusters():
    embs = _blobs()
    dm = DomainModel(n_domains=3, random_state=0).fit_from_embeddings(embs)
    top = dm.top_domain(embs)
    # each 30-block should share one label
    assert len(set(top[:30])) == 1
    assert len(set(top[30:60])) == 1
    assert len(set(top[60:])) == 1
    assert len({top[0], top[30], top[60]}) == 3


def test_soft_membership_is_distribution():
    embs = _blobs()
    dm = DomainModel(n_domains=3, random_state=0).fit_from_embeddings(embs)
    soft = dm.soft_membership(embs)
    assert soft.shape == (90, 3)
    assert np.allclose(soft.sum(axis=1), 1.0, atol=1e-5)
    assert (soft >= 0).all()


def test_save_load_roundtrip(tmp_path):
    embs = _blobs()
    dm = DomainModel(n_domains=3, random_state=0).fit_from_embeddings(embs)
    p = str(tmp_path / "dm.npz")
    dm.save(p)
    dm2 = DomainModel.load(p)
    assert dm2.n_domains == 3
    assert np.allclose(dm.centroids, dm2.centroids)
    assert np.array_equal(dm.top_domain(embs), dm2.top_domain(embs))
