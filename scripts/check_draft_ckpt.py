"""PLAN S1 / SPEC-DECODE §1: check the staged DSpark draft checkpoint from its safetensors HEADER only (two ranged
reads: the 8-byte little-endian header length N, then the N-byte JSON header; the 6.5 GB data is never read).

Pass (all must hold, else exit 1):
  * exactly 62 tensors, all BF16; sum of elements == 3,238,110,721 (SPEC-DECODE §1: fc, hidden_norm, 5 Qwen3 layers,
    norm, markov_w1/w2, confidence head);
  * every data_offsets span == prod(shape) * itemsize; spans sorted are contiguous from 0 (no hole, no overlap:
    the safetensors format rule);
  * implied file size 8 + N + data == 6,476,228,114 B, and == the object's real size when the fetcher reports one
    (a truncated upload fails here).
Source: a local dir / file path, or gs://YOUR_BUCKET/models/Ergo-dspark[/model.safetensors] (bucket guard:
nothing else under gs:// is read; no listing). The fetch is pluggable: `check_source(src, fetch=f, size=s)` with
f(url, offset, length) -> bytes and s(url) -> int | None; the CLI default is a local file read, or for gs:// the
gcloud CLI (`gcloud storage cat -r a-b`, `gcloud storage ls -l` of the one object).

  python scripts/check_draft_ckpt.py --source gs://YOUR_BUCKET/models/Ergo-dspark [--json out.json]
  python scripts/check_draft_ckpt.py --source /dev/shm/ergo/stage-dspark          # before the upload
Prints the tensor list (name, shape) and the verdict. KP: DR#2 (sha256sum -c is the content check; this is the
header / size check), DR#30 (stage in /dev/shm, never the root disk).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

ALLOWED_GCS_PREFIX = "gs://YOUR_BUCKET/models/Ergo-dspark"
DEFAULT_FILE = "model.safetensors"
EXPECTED = {"tensors": 62, "dtype": "BF16", "params": 3_238_110_721, "file_bytes": 6_476_228_114}
MAX_HEADER_BYTES = 100 << 20
ITEMSIZE = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
            "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8}

Fetch = Callable[[str, int, int], bytes]
SizeFn = Callable[[str], "int | None"]


class CheckError(ValueError):
    """Unreadable / malformed header (as opposed to a well-formed header that fails the expectations)."""


# ------------------------------------------------------------------------------------------------ sources
def resolve(source: str, file: str = DEFAULT_FILE) -> str:
    """dir or file (local path or gs:// URL) -> the safetensors file location; gs:// is bucket-guarded."""
    s = os.fspath(source)
    if s.startswith("gs://"):
        if not (s == ALLOWED_GCS_PREFIX or s.startswith(ALLOWED_GCS_PREFIX + "/")) or ".." in s:
            raise CheckError(f"{s!r} is outside the allowed prefix {ALLOWED_GCS_PREFIX}")
        return s if s.endswith(".safetensors") else s.rstrip("/") + "/" + file
    p = Path(s)
    return str(p if p.suffix == ".safetensors" or p.is_file() else p / file)


def local_fetch(url: str, offset: int, length: int) -> bytes:
    with open(url, "rb") as f:
        f.seek(offset)
        return f.read(length)


def local_size(url: str) -> int | None:
    return os.path.getsize(url)


def _gcloud() -> str:
    exe = shutil.which("gcloud") or shutil.which("gcloud.cmd")
    if not exe:
        raise CheckError("gcloud CLI not found (pass a fetch function, or run where gcloud is installed)")
    return exe


def gcloud_fetch(url: str, offset: int, length: int, *, runner=subprocess.run) -> bytes:
    """`gcloud storage cat -r a-b URL` (inclusive range) -> bytes."""
    if length <= 0:
        return b""
    out = runner([_gcloud(), "storage", "cat", "-r", f"{offset}-{offset + length - 1}", url], capture_output=True,
                 check=True, timeout=300)
    return out.stdout


def gcloud_size(url: str, *, runner=subprocess.run) -> int | None:
    """`gcloud storage ls -l URL` of the one object -> its size (None when the output has no size column)."""
    out = runner([_gcloud(), "storage", "ls", "-l", url], capture_output=True, check=True, timeout=120, text=True)
    for line in out.stdout.splitlines():
        m = re.match(r"\s*(\d+)\s+\S+\s+gs://", line)
        if m:
            return int(m.group(1))
    return None


def default_io(url: str) -> tuple[Fetch, SizeFn]:
    return (gcloud_fetch, gcloud_size) if url.startswith("gs://") else (local_fetch, local_size)


# ------------------------------------------------------------------------------------------------ header
def read_header(url: str, fetch: Fetch) -> tuple[dict, int]:
    head = fetch(url, 0, 8)
    if len(head) != 8:
        raise CheckError(f"{url}: short read of the 8-byte header length ({len(head)} B)")
    (n,) = struct.unpack("<Q", head)
    if not 2 <= n <= MAX_HEADER_BYTES:
        raise CheckError(f"{url}: implausible header length {n}")
    raw = fetch(url, 8, n)
    if len(raw) != n:
        raise CheckError(f"{url}: short header read ({len(raw)} of {n} B)")
    try:
        hdr = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise CheckError(f"{url}: header is not JSON: {e}") from e
    if not isinstance(hdr, dict):
        raise CheckError(f"{url}: header is not a JSON object")
    return hdr, 8 + n


def check_header(hdr: dict, base: int, *, file_size: int | None = None, expect: dict | None = None) -> dict:
    """Pure verdict of a parsed header -> report {ok, problems, tensors, dtypes, params, implied_file_bytes, ...}."""
    exp = dict(EXPECTED, **(expect or {}))
    problems: list[str] = []
    tensors, spans = [], []
    for name, ent in hdr.items():
        if name == "__metadata__":
            continue
        if not isinstance(ent, dict):
            problems.append(f"{name}: entry is not an object")
            continue
        dt = ent.get("dtype")
        try:
            shape = [int(s) for s in ent["shape"]]
            b, e = (int(x) for x in ent["data_offsets"])
        except (KeyError, TypeError, ValueError):
            problems.append(f"{name}: missing / malformed shape or data_offsets")
            continue
        n = math.prod(shape)
        if dt not in ITEMSIZE:
            problems.append(f"{name}: unknown dtype {dt!r}")
        elif e - b != n * ITEMSIZE[dt] or b < 0:
            problems.append(f"{name}: data_offsets {b}..{e} != {n * ITEMSIZE[dt]} B for {dt}{shape}")
        tensors.append({"name": name, "dtype": dt, "shape": shape, "params": n})
        spans.append((b, e, name))
    spans.sort()
    pos = 0
    for b, e, name in spans:
        if b < pos:
            problems.append(f"{name}: overlaps the previous tensor (starts at {b} < {pos})")
        elif b > pos:
            problems.append(f"hole of {b - pos} B before {name}")
        pos = max(pos, e)
    data_bytes = pos
    implied = base + data_bytes
    dtypes = Counter(t["dtype"] for t in tensors)
    params = sum(t["params"] for t in tensors)
    if len(tensors) != exp["tensors"]:
        problems.append(f"{len(tensors)} tensors, expected {exp['tensors']}")
    if dtypes.get(exp["dtype"], 0) != len(tensors):
        problems.append(f"dtypes {dict(dtypes)}: expected all {exp['dtype']}")
    if params != exp["params"]:
        problems.append(f"{params:,} params, expected {exp['params']:,}")
    if exp.get("file_bytes") is not None and implied != exp["file_bytes"]:
        problems.append(f"implied file size {implied:,} B (8 + header + data), expected {exp['file_bytes']:,}")
    if file_size is not None and file_size != implied:
        problems.append(f"object size {file_size:,} B != implied {implied:,} B (truncated or padded upload)")
    return {"ok": not problems, "problems": problems, "n_tensors": len(tensors), "dtypes": dict(dtypes),
            "params": params, "header_bytes": base - 8, "data_bytes": data_bytes, "implied_file_bytes": implied,
            "object_bytes": file_size, "metadata": hdr.get("__metadata__"), "expected": exp,
            "tensors": sorted(tensors, key=lambda t: t["name"])}


def check_source(source: str, *, file: str = DEFAULT_FILE, fetch: Fetch | None = None, size: SizeFn | None = None,
                 expect: dict | None = None) -> dict:
    url = resolve(source, file)
    f0, s0 = default_io(url)
    fetch = fetch or f0
    size = size if size is not None else s0
    fsize = size(url) if size else None
    hdr, base = read_header(url, fetch)
    rep = check_header(hdr, base, file_size=fsize, expect=expect)
    rep["url"] = url
    return rep


def main(argv: list[str] | None = None, *, fetch: Fetch | None = None, size: SizeFn | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="local dir / file, or gs://YOUR_BUCKET/models/Ergo-dspark")
    ap.add_argument("--file", default=DEFAULT_FILE)
    ap.add_argument("--json", default=None, help="write the full report here")
    ap.add_argument("--no-size", action="store_true", help="do not ask the object size (header-implied check only)")
    ap.add_argument("--quiet", action="store_true", help="no tensor list")
    args = ap.parse_args(argv)
    try:
        rep = check_source(args.source, file=args.file, fetch=fetch, size=(lambda _u: None) if args.no_size else size)
    except (CheckError, OSError, subprocess.SubprocessError) as e:
        print(f"check_draft_ckpt: ERROR {e}", file=sys.stderr)
        return 2
    if not args.no_size and rep.get("object_bytes") is None:       # review L10: never skip the size check silently
        print("check_draft_ckpt: ERROR object size unknown (no size in the listing); --no-size to skip it "
              "explicitly", file=sys.stderr)
        return 2
    if not args.quiet:
        for t in rep["tensors"]:
            print(f"  {t['dtype']:5s} {str(t['shape']):>16s}  {t['name']}")
    print(f"{rep['url']}: {rep['n_tensors']} tensors {rep['dtypes']}, {rep['params']:,} params, header "
          f"{rep['header_bytes']:,} B, implied {rep['implied_file_bytes']:,} B, object {rep['object_bytes']}")
    for p in rep["problems"]:
        print(f"  PROBLEM: {p}")
    print("PASS" if rep["ok"] else "FAIL")
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
