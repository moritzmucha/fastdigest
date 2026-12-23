import math
import pickle
from concurrent.futures import ThreadPoolExecutor

import pytest

from fastdigest import TDigest


@pytest.mark.parametrize("factor", [0.0, -1.0, math.nan, math.inf, 2.0])
def test_bad_factor_is_atomic(factor):
    d = TDigest.from_values([2, 4], [3, 5])
    d.update(7)
    before = d.copy()
    with pytest.raises(ValueError):
        d.rescale_weights(factor)
    assert d.to_bytes() == before.to_bytes()


def test_empty_and_identity():
    d = TDigest()
    d.rescale_weights(0.5)
    assert d.is_empty()
    d.update(5)
    d.rescale_weights(1.0)
    assert d.mass() == 1
    assert d.sum() == 5


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("n", [1, 37, 255, 256, 257])
def test_pending_and_next_flush(weighted, n):
    # Compare against a stream with the same cache boundaries. Flushing
    # early can change clustering, even with mathematically equal weights.
    d, ref = TDigest(9), TDigest(9)
    for i in range(n):
        x = i * 19 % 101
        w = 3.0 if weighted and i % 2 else 1.0
        d.update(x, w)
        ref.update(x, w * 0.25)
    d.rescale_weights(0.5)
    d.rescale_weights(0.5)
    assert d.mass() == ref.mass()
    assert d.n_values == n
    for i in range(310):
        d.update(i)
        ref.update(i)
    assert d.to_bytes() == ref.to_bytes()


def test_large_weights_and_roundtrip():
    d = TDigest.from_values(range(2048), 2.0**256, max_centroids=80)
    before = d.to_dict()
    factor = 2.0**-192
    d.rescale_weights(factor)
    for c in before["centroids"]:
        c["c"] *= factor
    before["mass"] *= factor
    before["sum"] *= factor
    assert before == d.to_dict()
    assert d.to_bytes() == pickle.loads(pickle.dumps(d)).to_bytes()
    assert TDigest.from_bytes(d.to_bytes()) == d
    assert (d + d).mass() == 2 * d.mass()


@pytest.mark.parametrize("pending", [True, False])
def test_underflow_is_atomic(pending):
    d = TDigest.from_values([2, 4], [3, 5])
    d.update(7, math.ulp(0.0))
    if not pending:
        d.sum()
    before = d.copy()
    with pytest.raises(ValueError):
        d.rescale_weights(0.25)
    assert before.to_bytes() == d.to_bytes()


def test_shared_digest():
    d = TDigest.from_values(range(2000), 2.0**128)
    d.update(-5)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(d.rescale_weights, [0.5] * 64))
    assert d.mass() == 2000 * 2.0**64
    assert d.n_values == 2001


def test_long_running_decay():
    # At .97, inverse weights overflow after about 23,300 updates without
    # a change of units. Keep the native mass large for rank interpolation.
    d = TDigest.from_values([100.0], max_centroids=100)
    scale = mass = 1.0
    total = 100.0
    beta = 0.97
    factor = 2.0**-192
    for i in range(50000):
        x = float(100 + (i % 31))
        scale *= beta
        if scale < 2.0**-256:
            d.rescale_weights(factor)
            scale /= factor
        d.batch_update([x], 1.0 / scale)
        mass = beta * mass + 1.0
        total = beta * total + x
        if i % 100 == 99:
            assert math.isclose(d.mass() * scale, mass, rel_tol=1e-12)
            assert math.isclose(d.sum() * scale, total, rel_tol=1e-12)
            # Repeated weighted means may round just beyond an endpoint.
            tol = 8 * math.ulp(130.0)
            assert 100 - tol <= d.quantile(0.99) <= 130 + tol
    assert d.n_values == 50001


def test_invalid_stored_total():
    d = TDigest.from_dict({"centroids": [{"m": 1, "c": 2}], "sum": math.inf})
    before = d.to_bytes()
    with pytest.raises(ValueError):
        d.rescale_weights(0.25)
    assert d.to_bytes() == before


def test_explicit_underflow_removal():
    d = TDigest.from_values([2, 4], [3, 5])
    d.update(7, math.ulp(0.0))
    with pytest.raises(ValueError):
        d.rescale_weights(0.25, drop_underflow=True)  # pending
    d.sum()  # flush
    d.rescale_weights(0.25, drop_underflow=True)
    assert d.centroids == [(2, 0.75), (4, 1.25)]
    assert d.mass() == 2
    assert d.sum() == 6.5
    assert (d.n_values, d.min(), d.max()) == (3, 2, 7)


def test_underflow_cannot_remove_all_centroids():
    d = TDigest.from_values([1, 2, 3], math.ulp(0.0))
    before = d.to_bytes()
    with pytest.raises(ValueError):
        d.rescale_weights(0.25, drop_underflow=True)
    assert before == d.to_bytes()


def test_pending_failure_preserves_mixed_buffer_and_merged_weights():
    d = TDigest.from_values([2, 4], [3, 5])
    d.update(1)
    d.update(3, math.ulp(0.0))
    before = d.copy()
    with pytest.raises(ValueError):
        d.rescale_weights(0.25, drop_underflow=True)
    d.update(6, 2.0)
    before.update(6, 2.0)
    assert d.to_bytes() == before.to_bytes()


def test_nonbinary_factor_preserves_pending_and_future_units():
    d = TDigest.from_values([2, 4], [3, 5])
    d.update(7)
    d.rescale_weights(0.97)
    d.batch_update([9], 2.0)
    assert d.mass() == pytest.approx(9 * 0.97 + 2.0)
    assert d.sum() == pytest.approx(33 * 0.97 + 18.0)
    assert d.n_values == 4
