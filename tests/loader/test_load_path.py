"""Audit #6 load-path knobs (CPU, 32 devices): read_procs (reader processes), local_checks + check_window (host-local
device checksums, no per-leaf global program), host_threads (parallel host-side checks / crc32 / transforms /
bitsums). Every knob must give bitwise-identical weights and manifests, and every check must still fail closed: each
fail-closed test below has a must-FAIL mutant (the check disabled -> the corrupted load would pass)."""
from __future__ import annotations

import concurrent.futures as cf
import json

import jax
import numpy as np
import pytest

from ergo_tpu.loader import load as L
from ergo_tpu.loader import verify as vf
from ergo_tpu.loader.read_procs import ProcReadSource, worker_spec
from ergo_tpu.loader.source import ALLOWED_GCS_PREFIX, GcsSource, LocalFileSource, SourceError
from tests.loader.conftest import make_cfg, make_mesh
from tests.loader.fake_gcs import FakeClient, FakeStore
from tests.loader.test_verify_cache import _corrupt, _nan_bf16, _scale

PREFIX = "models/Ergo-mxfp4/"
FACTORY = "tests.loader.fake_gcs:proc_client"


def _bits(tree) -> dict:
    return {jax.tree_util.keystr(p): np.asarray(v).view(np.uint8).tobytes()
            for p, v in jax.tree_util.tree_flatten_with_path(tree)[0]}


@pytest.fixture(scope="module")
def base(tiny_ckpt):
    d, _ = tiny_ckpt
    cfg, mesh = make_cfg((8, 4)), make_mesh((8, 4))
    rep = {}
    w = L.load_weights(cfg, mesh, LocalFileSource(d), report=rep)
    return cfg, mesh, d, _bits(w), rep


# ------------------------------------------------------------------------------------------ read_procs
def test_read_procs_local_bitwise_identical(base, tmp_path):
    cfg, mesh, d, bits0, rep0 = base
    rep = {}
    w = L.load_weights(cfg, mesh, LocalFileSource(d), read_procs=3, threads=8, report=rep, manifest_dir=tmp_path)
    assert _bits(w) == bits0
    assert rep["read_bytes"] == rep0["read_bytes"] and rep["knobs"]["read_procs"] == 3
    procs = rep["source_stats"]["procs"]
    assert procs["bytes"] == rep["read_bytes"] and procs["reads"] > 0 and 1 <= procs["procs_started"] <= 3


def test_read_procs_gcs_fake_identical_with_retries(base):
    cfg, mesh, d, bits0, _ = base
    store = FakeStore(d, PREFIX)
    src = GcsSource(ALLOWED_GCS_PREFIX, client=FakeClient(store), backoff_s=0.0)
    rep = {}
    fac = {"factory": FACTORY, "factory_kwargs": {"root": str(d), "prefix": PREFIX, "fail_every": 2}}
    w = L.load_weights(cfg, mesh, src, read_procs=4, report=rep, read_procs_factory=fac)
    assert _bits(w) == bits0
    from ergo_tpu.loader.safetensors_index import read_index
    hdr = FakeStore(d, PREFIX)
    read_index(GcsSource(ALLOWED_GCS_PREFIX, client=FakeClient(hdr), backoff_s=0.0))
    assert store.calls == hdr.calls > 0           # the parent read only the index + headers; every block read ran
    assert rep["source_stats"]["procs"]["bytes"] == rep["read_bytes"]     # in a worker process
    assert rep["source_stats"]["procs"]["retries"] > 0      # transient failures retried inside the workers


def test_read_procs_generation_change_fails_closed(base):
    """The object changed after the parent pinned it -> the worker's pinned read fails -> the load fails."""
    cfg, mesh, d, _, _ = base
    src = GcsSource(ALLOWED_GCS_PREFIX, client=FakeClient(FakeStore(d, PREFIX)), backoff_s=0.0)
    fac = {"factory": FACTORY, "factory_kwargs": {"root": str(d), "prefix": PREFIX, "generation": 1001}}
    with pytest.raises(SourceError, match="#1000"):
        L.load_weights(make_cfg((8, 4), num_layers_override=1), mesh, src, read_procs=2, read_procs_factory=fac)


def test_read_procs_errors_fail_closed(tiny_ckpt):
    d, _ = tiny_ckpt
    f = "model-00001-of-00005.safetensors"
    raw = (d / f).read_bytes()
    with ProcReadSource(LocalFileSource(d), 2) as rs:
        assert bytes(rs.read(f, 100, 5000)) == raw[100:5100]
        with pytest.raises(SourceError, match="short read"):               # beyond EOF (truncated file)
            rs.read(f, len(raw) - 10, 100)
        assert bytes(rs.read(f, 0, 8)) == raw[:8]                         # pool still usable afterwards
        with pytest.raises(SourceError):
            rs.read("../etc/passwd", 0, 8)
        w = rs._idle.get()                                                 # a worker that dies mid-load
        w.kill()
        w.proc.wait(timeout=30)
        with pytest.raises(SourceError, match="died|closed|pipe|reader process"):
            w.call({"file": f, "offset": 0, "length": 8}, timeout_s=30)


class _FakeProc:
    def __init__(self, reply: bytes):
        import io
        self.stdin, self.stdout, self.pid = io.BytesIO(), io.BytesIO(reply), 0

    def poll(self):
        return None

    def kill(self):
        pass


def _fake_worker(reply: bytes):
    from ergo_tpu.loader.read_procs import _Worker
    w = _Worker.__new__(_Worker)
    w.proc, w.retries = _FakeProc(reply), 0
    return w


def test_worker_pipe_truncated_mid_payload_fails_closed():
    """The worker announced n bytes and the pipe ended early: never return a zero-padded buffer."""
    w = _fake_worker(b'{"ok": true, "n": 10, "retries": 0}\n' + b"abc")
    with pytest.raises(SourceError, match="closed its pipe after 3 of 10"):
        w.call({"file": "x", "offset": 0, "length": 10}, timeout_s=30)
    hdr, buf = _fake_worker(b'{"ok": true, "n": 3, "retries": 2}\n' + b"abc").call({}, timeout_s=30)
    assert bytes(buf) == b"abc" and hdr["retries"] == 2
    with pytest.raises(SourceError, match="reader process: OSError: boom"):
        _fake_worker(b'{"ok": false, "n": 0, "err": "OSError: boom"}\n').call({}, timeout_s=30)


def test_short_reply_length_fails_closed(tiny_ckpt, monkeypatch):
    """A worker reply whose length differs from the request (a protocol slip) is refused by the parent."""
    from ergo_tpu.loader import read_procs as RP
    d, _ = tiny_ckpt
    monkeypatch.setattr(RP._Worker, "call", lambda self, req, timeout_s: ({"ok": True}, bytearray(b"x" * 7)))
    with ProcReadSource(LocalFileSource(d), 1) as rs:
        with pytest.raises(SourceError, match="short read"):
            rs.read("config.json", 0, 8)


def test_read_procs_failures_never_strand_waiting_readers(tiny_ckpt):
    """1 process, 4 threads, every read fails: each failure drops its worker; the threads waiting for a worker must
    get a fresh one (and fail too), not block forever."""
    d, _ = tiny_ckpt
    with ProcReadSource(LocalFileSource(d), 1) as rs, cf.ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(rs.read, "no-such-file.safetensors", 0, 8) for _ in range(4)]
        for f in futs:
            with pytest.raises(SourceError):
                f.result(timeout=120)
        assert rs.stats["procs_started"] == 4 and bytes(rs.read("config.json", 0, 1)) == b"{"


def test_read_procs_hung_read_times_out(tiny_ckpt):
    d, _ = tiny_ckpt
    src = GcsSource(ALLOWED_GCS_PREFIX, client=FakeClient(FakeStore(d, PREFIX)), backoff_s=0.0)
    fac = {"factory": FACTORY, "factory_kwargs": {"root": str(d), "prefix": PREFIX, "latency_s": 60.0}}
    with ProcReadSource(src, 1, read_timeout_s=1.0, **fac) as rs:
        with pytest.raises(SourceError):
            rs.read("config.json", 0, 4)


def test_read_procs_workers_import_no_jax_and_exit_on_close(tiny_ckpt):
    d, _ = tiny_ckpt
    rs = ProcReadSource(LocalFileSource(d), 3)
    info = rs.ping()
    assert len(info) == 3 and not any(i["jax"] for i in info)            # a reader must never touch the TPU
    procs = [w.proc for w in rs._workers]
    rs.close()
    assert all(p.poll() is not None for p in procs)                       # no orphan readers
    with pytest.raises(SourceError, match="closed"):
        rs.read("config.json", 0, 4)


def test_worker_spec_refuses_unrecreatable_sources(tiny_ckpt):
    d, _ = tiny_ckpt
    assert worker_spec(LocalFileSource(d)) == {"kind": "local", "root": str(d)}
    with pytest.raises(SourceError, match="injected client"):
        worker_spec(GcsSource(ALLOWED_GCS_PREFIX, client=object()))
    assert worker_spec(GcsSource(ALLOWED_GCS_PREFIX))["kind"] == "gcs"   # production: the default client
    with pytest.raises(SourceError, match="unsupported"):
        worker_spec(object())
    for bad in (0, 65):
        with pytest.raises(SourceError):
            ProcReadSource(LocalFileSource(d), bad)


def test_read_procs_reads_only(base):
    cfg, mesh, d, _, rep0 = base
    rep = {}
    assert L.load_weights(cfg, mesh, LocalFileSource(d), reads_only=True, read_procs=2, report=rep) is None
    assert rep["read_bytes"] == rep0["read_bytes"] and rep["source_stats"]["procs"]["bytes"] == rep0["read_bytes"]


# ------------------------------------------------------------------------------------------ local checks
@pytest.mark.parametrize("window,ht", [(1, 0), (2, 0), (4, 8)])
def test_local_checks_identical_weights_and_check_count(base, window, ht):
    cfg, mesh, d, bits0, rep0 = base
    rep, rows = {}, []
    w = L.load_weights(cfg, mesh, LocalFileSource(d), local_checks=True, check_window=window, host_threads=ht,
                       report=rep, progress=rows.append)
    assert _bits(w) == bits0
    assert rep["device_checks"] == rep0["device_checks"] > 0           # same per-chip coverage as the global check
    assert all("check_s" in r and r["check_s"] >= 0 for r in rows) and rep["check_s"] >= 0
    assert rep["knobs"]["local_checks"] is True and rep["knobs"]["check_window"] == window


def test_local_checks_run_no_global_checksum_program(base, monkeypatch):
    """The point of local_checks: no global-mesh chip_bitsums program (cross-host launch + blocking fetch) per leaf."""
    cfg, mesh, d, _, _ = base

    def boom(*a, **k):
        raise AssertionError("global per-leaf checksum program used")
    monkeypatch.setattr(vf, "chip_bitsums", boom)
    L.load_weights(make_cfg((8, 4), num_layers_override=2), mesh, LocalFileSource(d), local_checks=True)
    with pytest.raises(AssertionError, match="global per-leaf"):           # control: the default path uses it
        L.load_weights(make_cfg((8, 4), num_layers_override=2), mesh, LocalFileSource(d))


def _corrupt_device_put_in_group(monkeypatch, group):
    """Mutant device: in `group`'s assemble step, the first device_put of a block > 1 KB flips one bit ON DEVICE
    only (the host array, and so the host bitsum, stays correct)."""
    real_put, real_asm = jax.device_put, L.assemble_group
    active, hit = [False], []

    def put(x, device=None, *a, **k):
        if active[0] and not hit and isinstance(x, np.ndarray) and x.nbytes > 1024:
            hit.append(device)
            y = np.array(x, copy=True)
            y.reshape(-1).view(np.uint8)[7] ^= 1
            return real_put(y, device, *a, **k)
        return real_put(x, device, *a, **k)

    def asm(cfg, mesh, layout, g, *a, **k):
        active[0] = g == group
        try:
            return real_asm(cfg, mesh, layout, g, *a, **k)
        finally:
            active[0] = False
    monkeypatch.setattr(jax, "device_put", put)
    monkeypatch.setattr(L, "assemble_group", asm)
    return hit


@pytest.mark.parametrize("window", [1, 4])
def test_local_checks_detect_corrupted_device_buffer(base, monkeypatch, window):
    """A corrupted on-device block of the LAST layer (window 4: resolved only in the final drain) must fail."""
    _, mesh, d, _, _ = base
    hit = _corrupt_device_put_in_group(monkeypatch, 3)
    with pytest.raises(L.LoadError, match="device checksum mismatch"):
        L.load_weights(make_cfg((8, 4)), mesh, LocalFileSource(d), local_checks=True, check_window=window)
    assert hit


def test_corrupted_device_buffer_mutant_is_silent_without_the_check(base, monkeypatch):
    """Must-FAIL mutant of the test above: with resolve_checks disabled the same corruption loads silently, so the
    test above fails on the mutant (the check, not something else, catches it)."""
    _, mesh, d, _, _ = base
    hit = _corrupt_device_put_in_group(monkeypatch, 3)
    monkeypatch.setattr(L, "resolve_checks", lambda pending, stats=None: None)
    L.load_weights(make_cfg((8, 4)), mesh, LocalFileSource(d), local_checks=True)
    assert hit


def test_local_checks_detect_misplaced_shard(base, monkeypatch):
    """Two chips' blocks swapped on device (misplacement): the per-chip comparison must fail."""
    cfg, mesh, d, _, _ = base
    real = jax.make_array_from_single_device_arrays
    done = []

    def swap(shape, sharding, arrays, *a, **k):
        if not done and len(arrays) >= 2 and not np.array_equal(np.asarray(arrays[0]), np.asarray(arrays[1])):
            done.append(1)
            arrays = [jax.device_put(arrays[1], arrays[0].devices().pop()),
                      jax.device_put(arrays[0], arrays[1].devices().pop())] + list(arrays[2:])
        return real(shape, sharding, arrays, *a, **k)
    monkeypatch.setattr(jax, "make_array_from_single_device_arrays", swap)
    with pytest.raises(L.LoadError, match="device checksum mismatch"):
        L.load_weights(make_cfg((8, 4), num_layers_override=2), mesh, LocalFileSource(d), local_checks=True)
    assert done


def test_resolve_checks_compares_every_entry():
    dev = jax.devices()[0]
    v = jax.device_put(np.array([5, 7, 9], np.uint32), dev)
    ok = [("a", [((0, 0), 5), ((0, 1), 7), ((0, 2), 9)], v), ("b", [((1, 0), 4)], np.array([4], np.uint32))]
    st = __import__("collections").Counter()
    L.resolve_checks(ok, st)
    assert st["device_checks"] == 4
    with pytest.raises(L.LoadError, match=r"a chip \(0, 2\): 9 != host 8"):          # the last chip is compared too
        L.resolve_checks([("a", [((0, 0), 5), ((0, 1), 7), ((0, 2), 8)], v)])
    with pytest.raises(L.LoadError, match="3 device values for 2 chips"):
        L.resolve_checks([("a", [((0, 0), 5), ((0, 1), 7)], v)])


def test_local_bitsums_one_program_per_shape_and_values(base):
    """local_bitsums == per-shard host bitsums, and it compiles once per (devices, shape, dtype), not per device."""
    cfg, mesh, d, _, _ = base
    w = L.load_weights(make_cfg((8, 4), num_layers_override=1), mesh, LocalFileSource(d))
    vf._LOCAL_PROGS.clear()
    for leaf in (w.embed, w.final_norm):
        shards = sorted(leaf.addressable_shards, key=lambda s: s.device.id)
        got = np.asarray(jax.device_get(vf.local_bitsums([s.data for s in shards]))).tolist()
        assert got == [vf.host_bitsum(np.asarray(s.data)) for s in shards]
    assert len(vf._LOCAL_PROGS) == 2


# ------------------------------------------------------------------------------------------ host_threads
def test_parallel_host_bitsum_identical_incl_wraparound():
    rng = np.random.default_rng(3)
    arrays = [rng.integers(0, 2**32, size=3_000_001, dtype=np.uint32),            # sum >> 2**32: wraps
              rng.integers(0, 256, size=5_000_003, dtype=np.uint8),
              rng.integers(0, 2**16, size=1_234_567, dtype=np.uint16).view(np.float16),
              np.zeros(0, np.uint8), np.full(10, 255, np.uint8)]
    with cf.ThreadPoolExecutor(8) as pool:
        for a in arrays:
            assert vf.host_bitsum(a, pool=pool, chunk_bytes=1 << 16) == vf.host_bitsum(a)
        assert vf.host_bitsums(arrays, pool, chunk_bytes=1 << 16) == [vf.host_bitsum(a) for a in arrays]
    assert vf.host_bitsum(arrays[0]) == int(arrays[0].astype(np.uint64).sum() % 2**32)


def test_host_threads_identical_manifest_and_weights(base, tmp_path):
    cfg, mesh, d, bits0, _ = base
    m0, m1 = tmp_path / "serial", tmp_path / "threads"
    L.load_weights(cfg, mesh, LocalFileSource(d), manifest_dir=m0)
    w = L.load_weights(cfg, mesh, LocalFileSource(d), manifest_dir=m1, host_threads=8, local_checks=True,
                       read_procs=2)
    assert _bits(w) == bits0
    a = json.loads((m0 / "load_manifest.rank0.json").read_text(encoding="utf-8"))
    b = json.loads((m1 / "load_manifest.rank0.json").read_text(encoding="utf-8"))
    assert a == b and len(a["blocks"]) > 0


@pytest.mark.parametrize("name,fn,err", [
    ("layers.2.attention.wqkv.weight", _nan_bf16, "non-finite"),
    ("layers.1.feed_forward.up_proj_scale", _scale(255), "scale"),
])
def test_host_threads_checks_still_fail_closed(tiny_ckpt, tmp_path, name, fn, err):
    d, _ = tiny_ckpt
    bad = _corrupt(d, tmp_path, name, fn)
    with pytest.raises(vf.VerifyError, match=err):
        L.load_weights(make_cfg((8, 4)), make_mesh((8, 4)), LocalFileSource(bad), host_threads=8,
                       local_checks=True, read_procs=2)


def test_host_threads_check_mutant_is_silent(tiny_ckpt, tmp_path, monkeypatch):
    """Must-FAIL mutant for the test above: check_block disabled -> the NaN tensor loads (the pooled path really
    routes through vf.check_block)."""
    d, _ = tiny_ckpt
    bad = _corrupt(d, tmp_path, "layers.2.attention.wqkv.weight", _nan_bf16)
    monkeypatch.setattr(vf, "check_block", lambda *a, **k: None)
    L.load_weights(make_cfg((8, 4)), make_mesh((8, 4)), LocalFileSource(bad), host_threads=8)


def test_verify_full_with_all_knobs(base):
    cfg, mesh, d, bits0, _ = base
    w = L.load_weights(make_cfg((8, 4)), mesh, LocalFileSource(d), verify="full", read_procs=2, local_checks=True,
                       check_window=2, host_threads=4)
    assert _bits(w) == bits0


# ------------------------------------------------------------------------------------------ knobs
def test_knob_validation():
    kw = L.load_kwargs({"read_procs": 16, "local_checks": True, "check_window": 2, "host_threads": 16})
    assert kw == {"read_procs": 16, "local_checks": True, "check_window": 2, "host_threads": 16}
    for bad in ({"read_procs": 0}, {"local_checks": 1}, {"check_window": 0}, {"host_threads": -2}):
        with pytest.raises(L.LoadError):
            L.load_kwargs(bad)


@pytest.mark.parametrize("kw,err", [({"check_window": 2}, "needs local_checks"),
                                    ({"check_window": 5, "local_checks": True}, "check_window"),
                                    ({"host_threads": 65}, "host_threads"),
                                    ({"read_procs": 16, "threads": 8}, "threads >= read_procs")])
def test_bad_knob_combinations_refused_before_reads(tiny_ckpt, kw, err):
    d, _ = tiny_ckpt

    class NoRead(LocalFileSource):
        def read(self, *a):
            raise AssertionError("read before knob validation")
    with pytest.raises(L.LoadError, match=err):
        L.load_weights(make_cfg((8, 4)), make_mesh((8, 4)), NoRead(d), **kw)


# ------------------------------------------------------------------------------------------ audit #6 review fixes
def test_local_checks_chip_set_mismatch_fails_closed(base, monkeypatch):
    """The leaf's on-device shards must sit on exactly the chips of the host blocks. A device reported at a position
    with no host block -> LoadError naming the chips (mutant `if False`: KeyError instead, so this test fails)."""
    cfg, mesh, d, _, _ = base
    real = vf.mesh_positions

    def shifted(m):
        pos = dict(real(m))
        pos[next(iter(pos))] = (99, 99)                       # one device "moved" off the host's chip set
        return pos
    monkeypatch.setattr(vf, "mesh_positions", shifted)
    with pytest.raises(L.LoadError, match=r"shards on chips .*\(99, 99\).* != host blocks"):
        L.load_weights(make_cfg((8, 4), num_layers_override=1), mesh, LocalFileSource(d), local_checks=True)


@pytest.mark.parametrize("window", [1, 2, 4])
def test_check_window_resolution_order_and_check_s_accounting(base, monkeypatch, window):
    """Window k: the checks of group i resolve before the progress row of group i+k-1 (window 1 = at the end of its
    own group, the HBM profile of the global checks), and the last group's row holds the final drain, so the per-row
    check_s add up to the report's check_s (load_breakdown sums rows)."""
    cfg, mesh, d, _, _ = base
    real, events, n = L.resolve_checks, [], [0]

    def rec(pending, stats=None):
        events.append(("resolve", n[0]))
        n[0] += 1
        return real(pending, stats)
    monkeypatch.setattr(L, "resolve_checks", rec)
    rep = {}
    L.load_weights(cfg, mesh, LocalFileSource(d), local_checks=True, check_window=window, report=rep,
                   progress=lambda row: events.append(("row", row["group"])))
    groups = list(L.build_layout(cfg).groups)
    want, nxt = [], 0
    for j, g in enumerate(groups):
        while nxt <= j and (j - nxt + 1 >= window or j == len(groups) - 1):
            want.append(("resolve", nxt))
            nxt += 1
        want.append(("row", g))
    assert events == want
    assert sum(r["check_s"] for r in rep["groups"]) == pytest.approx(rep["check_s"], rel=1e-9, abs=1e-12)


def test_host_threads_first_error_is_the_serial_one(tiny_ckpt, tmp_path):
    """Two corrupted tensors in ONE group: the pooled path must raise the same (first in block order) error as the
    serial path (mutant: pooled checks awaited in another order -> the other tensor's error)."""
    d, _ = tiny_ckpt
    bad = _corrupt(d, tmp_path / "a", "layers.2.attention.wqkv.weight", _nan_bf16)
    bad = _corrupt(bad, tmp_path / "b", "layers.2.feed_forward.shared_down_proj", _nan_bf16)
    msgs = []
    for ht in (0, 8):
        with pytest.raises(vf.VerifyError) as ei:
            L.load_weights(make_cfg((8, 4)), make_mesh((8, 4)), LocalFileSource(bad), host_threads=ht)
        msgs.append(str(ei.value))
    assert msgs[0] == msgs[1]
    assert "wqkv" in msgs[0] or "shared_down_proj" in msgs[0]


def test_pending_checks_hold_no_raw_buffers(base, monkeypatch):
    """check_window > 1 keeps only (target, host ints, a uint32 device vector) per leaf; the raw expert layers are
    deleted by repack right after its dispatch (as on the default path), and the deferred checks still match."""
    cfg, mesh, d, bits0, _ = base
    real_asm, seen, raws = L.assemble_group, [], []

    def asm(*a, **k):
        out = real_asm(*a, **k)
        if k.get("pending") is not None:
            seen.append(k["pending"])
        raws.extend(v for t, v in out.items() if ".raw_" in t)
        return out
    monkeypatch.setattr(L, "assemble_group", asm)
    w = L.load_weights(cfg, mesh, LocalFileSource(d), local_checks=True, check_window=4)
    assert _bits(w) == bits0 and raws and all(x.is_deleted() for x in raws)
    entries = [e for p in seen for e in p]
    assert entries and all(len(e) == 3 and isinstance(e[0], str) for e in entries)
    for _, want, vec in entries:
        assert vec.dtype == np.uint32 and tuple(vec.shape) == (len(want),)
        assert all(isinstance(h, int) for _, h in want)


def test_read_procs_dropped_worker_retries_still_counted(tiny_ckpt):
    """A worker that retried and then failed is dropped; its retries stay in source_stats.procs.retries."""
    d, _ = tiny_ckpt
    with ProcReadSource(LocalFileSource(d), 1) as rs:
        w = _fake_worker(b'{"ok": false, "n": 0, "err": "ConnectionError: gave up", "retries": 3}\n')
        rs._workers.append(w)
        rs._idle.put(w)
        with pytest.raises(SourceError, match="gave up"):
            rs.read("config.json", 0, 4)
        assert w not in rs._workers and rs.stats["retries"] == 3
        assert bytes(rs.read("config.json", 0, 1)) == b"{" and rs.stats["retries"] == 3     # a fresh worker


def test_read_procs_worker_exits_when_parent_pipe_closes_mid_read(tiny_ckpt, tmp_path):
    """The parent goes away (its end of the worker's stdin closes) while the worker is blocked inside a 120 s read:
    the worker must exit within seconds, not when the read returns (mutant: stdin checked only between requests)."""
    import threading
    import time
    d, _ = tiny_ckpt
    marker = tmp_path / "read-started"
    src = GcsSource(ALLOWED_GCS_PREFIX, client=FakeClient(FakeStore(d, PREFIX)), backoff_s=0.0)
    fac = {"factory": FACTORY, "factory_kwargs": {"root": str(d), "prefix": PREFIX, "latency_s": 120.0,
                                                  "started_file": str(marker)}}
    rs = ProcReadSource(src, 1, read_timeout_s=600.0, **fac)
    errs = []

    def reader():
        try:
            rs.read("config.json", 0, 4)
        except SourceError as e:
            errs.append(e)
    t = threading.Thread(target=reader, daemon=True)
    t.start()
    try:
        t_end = time.time() + 120
        while not marker.exists() and time.time() < t_end:
            time.sleep(0.05)
        assert marker.exists(), "worker never started its read"
        w = rs._workers[0]
        w.proc.stdin.close()                                   # what the OS does when the parent dies
        w.proc.wait(timeout=20)                                # raises TimeoutExpired on the mutant
        t.join(timeout=20)
        assert errs and not t.is_alive()                       # the parent side fails closed (EOF -> SourceError)
    finally:
        for x in list(rs._workers):
            x.kill()
        rs.close()
