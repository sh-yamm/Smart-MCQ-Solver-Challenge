import numpy as np
from src.domains import DomainPools


def _setup():
    # 3 domains, 4 items each; embeddings clearly separated & normalised
    base = np.eye(3, dtype='float32')
    embs, domains = [], []
    rng = np.random.default_rng(1)
    for d in range(3):
        for _ in range(4):
            v = base[d] + rng.normal(scale=0.01, size=3).astype('float32')
            v /= np.linalg.norm(v)
            embs.append(v)
            domains.append(d)
    return np.array(embs, dtype='float32'), np.array(domains)


def test_retrieve_returns_same_domain_and_excludes_self():
    embs, domains = _setup()
    pools = DomainPools(embs, domains)
    got = pools.retrieve(embs[0], query_domain=0, k=2, exclude_idx=0)
    assert 0 not in got
    assert all(domains[i] == 0 for i in got)
    assert len(got) == 2


def test_retrieve_falls_back_to_global_when_pool_too_small():
    embs, domains = _setup()
    # domain 2 has 4 members; ask for k=10 -> must fall back to global
    pools = DomainPools(embs, domains)
    got = pools.retrieve(embs[8], query_domain=2, k=10, exclude_idx=8)
    assert 8 not in got
    assert len(got) == 10  # pulled from the full set of 11 others
