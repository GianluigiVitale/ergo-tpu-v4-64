"""Byte / tensor sources: LocalFileSource, GcsSource over an in-memory fake (allowlist, retries, generation pin,
32-thread reads), IndexedTensorSource (group E, DESIGN §7.1)."""
from __future__ import annotations

import concurrent.futures as cf

import numpy as np
import pytest

from ergo_tpu.loader.source import (ALLOWED_GCS_PREFIX, GcsSource, IndexedTensorSource, LocalFileSource,
                                    SourceError, open_tensor_source, parse_gcs_url)
from tests.loader.fake_gcs import FakeClient, FakeStore

PREFIX = "models/Ergo-mxfp4/"


def test_local_source_reads(tiny_ckpt):
    d, _ = tiny_ckpt
    src = LocalFileSource(d)
    f = "model-00001-of-00005.safetensors"
    raw = (d / f).read_bytes()
    assert src.size(f) == len(raw)
    assert src.read(f, 0, 8) == raw[:8]
    assert src.read(f, 100, 1000) == raw[100:1100]
    assert src.read(f, 5, 0) == b""
    with pytest.raises(SourceError):
        src.read(f, len(raw) - 4, 8)                  # short read = truncated file
    for bad in ("../x", "/etc/passwd", "a/../../b", "C:/x"):
        with pytest.raises(SourceError):
            src.read(bad, 0, 1)


def test_local_source_threads(tiny_ckpt):
    d, _ = tiny_ckpt
    src = LocalFileSource(d)
    f = "model-00003-of-00005.safetensors"
    raw = (d / f).read_bytes()
    rng = np.random.default_rng(0)
    reqs = [(int(o), int(n)) for o, n in zip(rng.integers(0, len(raw) - 70000, 400), rng.integers(1, 65536, 400))]
    with cf.ThreadPoolExecutor(32) as ex:
        outs = list(ex.map(lambda r: src.read(f, *r), reqs))
    assert all(o == raw[a:a + n] for o, (a, n) in zip(outs, reqs))


def test_gcs_allowlist():
    assert parse_gcs_url(ALLOWED_GCS_PREFIX) == ("YOUR_BUCKET", PREFIX)
    for bad in ("gs://YOUR_BUCKET/", "gs://YOUR_BUCKET/models/other/", "gs://other-bucket/models/Ergo-mxfp4/",
                "gs://YOUR_BUCKET/models/Ergo-mxfp4-evil/", "s3://YOUR_BUCKET/models/Ergo-mxfp4/"):
        with pytest.raises(SourceError):
            GcsSource(bad, client=object())


def test_gcs_fake_retries_threads_generation(tiny_ckpt):
    d, _ = tiny_ckpt
    store = FakeStore(d, PREFIX, fail_every=7)
    src = GcsSource(ALLOWED_GCS_PREFIX, client=FakeClient(store), backoff_s=0.0)
    f = "model-00004-of-00005.safetensors"
    raw = (d / f).read_bytes()
    assert src.size(f) == len(raw)
    rng = np.random.default_rng(1)
    reqs = [(int(o), int(n)) for o, n in zip(rng.integers(0, len(raw) - 70000, 300), rng.integers(1, 65536, 300))]
    with cf.ThreadPoolExecutor(32) as ex:
        outs = list(ex.map(lambda r: src.read(f, *r), reqs))
    assert all(o == raw[a:a + n] for o, (a, n) in zip(outs, reqs))
    assert store.failures > 0 and src.stats["retries"] == store.failures
    assert store.max_active > 1                           # really concurrent
    assert store.meta_calls == 1                          # metadata fetched once, pinned
    assert store.buckets == {"YOUR_BUCKET"}
    # object replaced -> generation pin refuses (no silent mixing of versions), no retry storm
    store.fail_every = 0
    store.bump(PREFIX + f)
    calls = store.calls
    with pytest.raises(Exception, match="#1000"):
        src.read(f, 0, 8)
    assert store.calls == calls + 1
    with pytest.raises(SourceError):
        src.read(f, len(raw) - 2, 8)                      # beyond end
    with pytest.raises(SourceError):
        src.size("model-99999-of-00005.safetensors")      # missing object (no listing)


def test_gcs_retry_exhaustion_and_short_read(tiny_ckpt):
    d, _ = tiny_ckpt
    store = FakeStore(d, PREFIX, fail_every=1)
    src = GcsSource(ALLOWED_GCS_PREFIX, client=FakeClient(store), retries=2, backoff_s=0.0)
    f = "config.json"
    with pytest.raises(ConnectionError):
        src.read(f, 0, 4)
    assert store.failures == 3                            # 1 + 2 retries
    store2 = FakeStore(d, PREFIX, short_once=True)
    src2 = GcsSource(ALLOWED_GCS_PREFIX, client=FakeClient(store2), backoff_s=0.0)
    assert src2.read(f, 0, 16) == (d / f).read_bytes()[:16]   # short read retried
    assert src2.stats["retries"] == 1


def test_tensor_source(tiny_ckpt):
    d, state = tiny_ckpt
    ts = open_tensor_source(f"local:{d}")
    assert isinstance(ts, IndexedTensorSource)
    for name in ("tok_embeddings.weight", "output.weight", "layers.1.feed_forward.up_proj",
                 "layers.2.feed_forward.down_proj_scale", "layers.0.attention.q_norm.weight"):
        full = ts.get(name)
        assert full.dtype == state[name].dtype and np.array_equal(full.view(np.uint8), state[name].view(np.uint8))
    up = state["layers.1.feed_forward.up_proj"]
    assert np.array_equal(ts.get("layers.1.feed_forward.up_proj", (slice(3, 7),)), up[3:7])
    assert np.array_equal(ts.get("layers.1.feed_forward.up_proj", (5, slice(0, 10))), up[5, 0:10])
    assert np.array_equal(ts.get("layers.1.feed_forward.up_proj", (slice(2, 9, 3), slice(None), 4)), up[2:9:3, :, 4])
    assert ts.info("output.weight").dtype == "BF16"


def test_tensor_source_feeds_reference_oracle(tiny_ckpt):
    """A's stream oracle reads through loader TensorSource: same arrays as from the in-memory state."""
    from ergo_tpu.reference import naive
    d, st = tiny_ckpt
    a = naive.WeightAccess.from_source(open_tensor_source(str(d)))
    b = naive.WeightAccess.from_state(st)
    for n in ("output.weight", "layers.2.feed_forward.gate_kernel", "layers.1.post_ffn_residual.scale"):
        assert np.array_equal(np.asarray(a.np(n)), np.asarray(b.np(n)), equal_nan=False)
    np.testing.assert_array_equal(a.rows("layers.3.feed_forward.down_proj", 4, 9),
                                  b.rows("layers.3.feed_forward.down_proj", 4, 9))
