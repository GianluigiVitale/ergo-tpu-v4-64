"""PLAN S1: scripts/check_draft_ckpt.py on a synthetic DSpark header (no GCS, no 6.5 GB file): the SPEC-DECODE §1
tensor list (62 BF16 tensors, 3,238,110,721 params) padded to the real 6,476,228,114 B file size, served through a
fake ranged fetch for a gs:// URL; mutants (61 tensors, an F32 tensor, a hole, an overlap, a truncated object, a wrong
bucket) must fail."""
from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
URL = "gs://YOUR_BUCKET/models/Ergo-dspark"


@pytest.fixture(scope="module")
def cd():
    spec = importlib.util.spec_from_file_location("ergo_check_draft", ROOT / "scripts" / "check_draft_ckpt.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ergo_check_draft"] = mod
    spec.loader.exec_module(mod)
    return mod


def draft_shapes() -> dict[str, list[int]]:
    s = {"fc.weight": [8192, 40960], "hidden_norm.weight": [8192], "norm.weight": [8192],
         "markov_w1": [262144, 256], "markov_w2": [262144, 256], "confidence_head.weight": [1, 8448],
         "confidence_head.bias": [1]}
    for i in range(5):
        p = f"layers.{i}."
        s.update({p + "q_proj.weight": [8192, 8192], p + "k_proj.weight": [1024, 8192],
                  p + "v_proj.weight": [1024, 8192], p + "o_proj.weight": [8192, 8192],
                  p + "q_norm.weight": [128], p + "k_norm.weight": [128],
                  p + "gate_proj.weight": [16384, 8192], p + "up_proj.weight": [16384, 8192],
                  p + "down_proj.weight": [8192, 16384], p + "input_layernorm.weight": [8192],
                  p + "post_attention_layernorm.weight": [8192]})
    return s


def make_header(shapes: dict, *, dtype="BF16", header_len: int | None = 6664, edit=None) -> bytes:
    """8-byte length + JSON header (space padded to `header_len`), offsets contiguous in name order."""
    import math
    hdr, off = {"__metadata__": {"format": "pt"}}, 0
    for name, shp in shapes.items():
        nb = math.prod(shp) * 2
        hdr[name] = {"dtype": dtype, "shape": shp, "data_offsets": [off, off + nb]}
        off += nb
    if edit:
        edit(hdr)
    raw = json.dumps(hdr, separators=(",", ":")).encode()
    if header_len is not None:
        assert len(raw) <= header_len, len(raw)
        raw += b" " * (header_len - len(raw))
    return struct.pack("<Q", len(raw)) + raw


def fake_io(blob: bytes, size: int | None):
    calls = []

    def fetch(url, offset, length):
        calls.append((url, offset, length))
        assert url == URL + "/model.safetensors"
        assert offset + length <= len(blob), "read beyond the header: the data section must never be fetched"
        return blob[offset:offset + length]
    return fetch, (lambda url: size), calls


def test_synthetic_draft_header_passes(cd, capsys):
    shapes = draft_shapes()
    assert len(shapes) == 62
    blob = make_header(shapes)
    fetch, size, calls = fake_io(blob, 6_476_228_114)
    rep = cd.check_source(URL, fetch=fetch, size=size)
    assert rep["ok"], rep["problems"]
    assert rep["n_tensors"] == 62 and rep["dtypes"] == {"BF16": 62} and rep["params"] == 3_238_110_721
    assert rep["implied_file_bytes"] == 6_476_228_114 and rep["header_bytes"] == 6664
    assert [c[1:] for c in calls] == [(0, 8), (8, 6664)]                  # two ranged reads, header only
    assert cd.main(["--source", URL, "--quiet"], fetch=fetch, size=size) == 0
    assert capsys.readouterr().out.strip().endswith("PASS")


@pytest.mark.parametrize("mutant", ["61_tensors", "f32", "hole", "overlap", "truncated_object", "bad_nbytes"])
def test_mutants_fail(cd, mutant):
    shapes = draft_shapes()
    size = 6_476_228_114
    kw: dict = {}
    if mutant == "61_tensors":
        shapes.pop("confidence_head.bias")
        kw["header_len"] = 6664 + 2                                       # keep the implied size: only the count fails
    elif mutant == "f32":
        kw["edit"] = lambda h: h["confidence_head.bias"].update(dtype="F32", data_offsets=[
            h["confidence_head.bias"]["data_offsets"][0], h["confidence_head.bias"]["data_offsets"][0] + 4])
    elif mutant == "hole":
        kw["edit"] = lambda h: h["norm.weight"].update(data_offsets=[x + 2 for x in h["norm.weight"]["data_offsets"]])
    elif mutant == "overlap":
        kw["edit"] = lambda h: h["norm.weight"].update(data_offsets=[x - 2 for x in h["norm.weight"]["data_offsets"]])
    elif mutant == "truncated_object":
        size -= 4096
    elif mutant == "bad_nbytes":
        kw["edit"] = lambda h: h["hidden_norm.weight"].update(shape=[8191])
    fetch, sz, _ = fake_io(make_header(shapes, **kw), size)
    rep = cd.check_source(URL, fetch=fetch, size=sz)
    assert not rep["ok"] and rep["problems"], mutant
    assert cd.main(["--source", URL, "--quiet"], fetch=fetch, size=sz) == 1


def test_bucket_guard_and_paths(cd, tmp_path):
    for bad in ("gs://YOUR_BUCKET/models/Ergo-mxfp4", "gs://other-bucket/models/Ergo-dspark",
                "gs://YOUR_BUCKET/models/Ergo-dspark-evil", "gs://YOUR_BUCKET/models/Ergo-dspark/../x"):
        with pytest.raises(cd.CheckError):
            cd.resolve(bad)
    assert cd.resolve(URL + "/") == URL + "/model.safetensors"
    assert cd.resolve(URL + "/model.safetensors") == URL + "/model.safetensors"
    assert cd.main(["--source", "gs://other-bucket/x"]) == 2


def test_local_file_and_header_errors(cd, tmp_path):
    shapes = {"a": [3, 4], "b": [5]}
    blob = make_header(shapes, header_len=None)
    (tmp_path / "model.safetensors").write_bytes(blob + b"\0" * (2 * 17))
    exp = {"tensors": 2, "params": 17, "file_bytes": len(blob) + 34}
    rep = cd.check_source(str(tmp_path), expect=exp)                     # local dir: real file size checked
    assert rep["ok"], rep["problems"]
    assert rep["object_bytes"] == len(blob) + 34
    (tmp_path / "model.safetensors").write_bytes(blob + b"\0" * 30)      # truncated data section
    assert not cd.check_source(str(tmp_path), expect=exp)["ok"]
    (tmp_path / "bad.safetensors").write_bytes(struct.pack("<Q", 10) + b"not json!!")
    with pytest.raises(cd.CheckError):
        cd.check_source(str(tmp_path / "bad.safetensors"))
    (tmp_path / "short.safetensors").write_bytes(struct.pack("<Q", 1000) + b"{}")
    with pytest.raises(cd.CheckError):
        cd.check_source(str(tmp_path / "short.safetensors"))


def test_gcloud_io_commands(cd, monkeypatch):
    monkeypatch.setattr(cd, "_gcloud", lambda: "gcloud")
    seen = []

    def runner(cmd, **kw):
        seen.append(cmd)
        out = "  6476228114  2026-12-03T10:00:00Z  gs://YOUR_BUCKET/models/Ergo-dspark/model.safetensors\n" \
              "TOTAL: 1 objects, 6476228114 bytes (6.03GiB)\n" if cmd[2] == "ls" else b"\x01" * 8
        return subprocess.CompletedProcess(cmd, 0, stdout=out)
    u = URL + "/model.safetensors"
    assert cd.gcloud_fetch(u, 8, 100, runner=runner) == b"\x01" * 8
    assert seen[-1] == ["gcloud", "storage", "cat", "-r", "8-107", u]
    assert cd.gcloud_size(u, runner=runner) == 6_476_228_114
    assert seen[-1] == ["gcloud", "storage", "ls", "-l", u]


def test_unknown_object_size_is_an_error_unless_no_size(cd):
    """review L10: a listing without a size column must not skip the object-size check silently."""
    blob = make_header(draft_shapes())
    fetch, size, _ = fake_io(blob, None)
    assert cd.main(["--source", URL, "--quiet"], fetch=fetch, size=size) == 2
    assert cd.main(["--source", URL, "--quiet", "--no-size"], fetch=fetch, size=size) == 0
