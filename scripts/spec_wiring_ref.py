"""G-S0 off-pod half (SPEC-DECODE §8, docs/GATES.md v2.2 §9): the fp32 NumPy draft reference (ergo_tpu/spec/draft_ref.py,
vLLM's DSpark math) on the one-block dump of gate:spec_wiring_variants, with the REAL draft weights.

Input: <run_dir>/spec_wiring_dump.npz (target taps [n, n_taps*H] at positions 0..n-1, anchor at position n, the device
draft hidden [n_q, H], base logits U [n_q, V], drafts [K], the target embedding rows of the anchor and the mask token,
the lm_head rows of the top-32 ids of every U row + the drafts) and a LOCAL copy of the draft checkpoint
(config.json + model.safetensors). The target checkpoint is not needed.

Checks (fail closed): rel err (||dev - ref|| / ||ref||) of the draft hidden over all rows <= `spec_s0_hidden_rel`
(2e-2, contract); report-only: per-row rel err, U rel err on the dumped lm_head rows, the Markov drafts of the ref
chain fed the DEVICE U (== device drafts except near ties). Must-FAIL control: the same reference on the taps with
the tap blocks rotated by one (layer order wrong) must exceed the bar.

On a pod CPU host (MemAvailable >= 120 GB is NOT needed: the draft is ~1 GB; DONT-REPEAT #8 still applies if the
host also runs a worker):
  gcloud storage cp -r gs://YOUR_BUCKET/models/Ergo-dspark /dev/shm/ergo/draft-ref
  python scripts/spec_wiring_ref.py --run /dev/shm/ergo/runs/<run_id> --draft-dir /dev/shm/ergo/draft-ref/Ergo-dspark \
      [--out /dev/shm/ergo/runs/<run_id>/gate-spec_wiring_ref.json]
Exit code: 0 PASS, 1 FAIL, 2 INVALID.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DUMP = "spec_wiring_dump.npz"


def rel(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def reference(dump: dict, cfg_d, p: dict, *, taps=None) -> dict:
    """fp32 draft block + U (on the dumped lm_head rows) at the dumped anchor, from the dumped taps."""
    from ergo_tpu.spec import draft_ref as R
    n_q = int(dump["n_query"])
    var = R.Variant(block_causal=bool(dump["block_causal"]), embed_cast=str(dump["embed_cast"]),
                    n_query=None if n_q == cfg_d.block_size else n_q)
    t = np.asarray(dump["taps"] if taps is None else taps, np.float32)
    positions = np.asarray(dump["positions"], np.int64)
    ctx_k, ctx_v = R.context_from_taps(p, cfg_d, t, positions, var)
    ids = np.asarray([0] + [1] * (n_q - 1), np.int64)                 # rows of the dumped [anchor, mask] table
    embeds = R.embed_rows(np.asarray(dump["embed_rows"], np.float32), ids, var)
    pos = int(dump["pos"])
    h = R.block_hidden(p, cfg_d, embeds, pos + np.arange(n_q), ctx_k, ctx_v, positions, var)
    U_sel = (h @ np.asarray(dump["lm_rows"], np.float32).T).astype(np.float32)
    return {"hidden": h, "U_sel": U_sel}


def judge(dump: dict, cfg_d, p: dict, bar: float) -> dict:
    from ergo_tpu.spec import draft_ref as R
    ref = reference(dump, cfg_d, p)
    hd = np.asarray(dump["hidden"], np.float32)
    sel = np.asarray(dump["sel_ids"], np.int64)
    U = np.asarray(dump["U"], np.float32)
    e_h = rel(hd, ref["hidden"])
    rows = [rel(hd[i], ref["hidden"][i]) for i in range(hd.shape[0])]
    e_u = rel(U[:, sel], ref["U_sel"])
    K = int(dump["k"])
    d_ref, _, _ = R.markov_chain(p, U, int(dump["anchor"]), K)
    d_dev = np.asarray(dump["drafts"], np.int64)
    # must-FAIL control: tap blocks rotated by one (the draft reads the wrong layer for every tap)
    t = np.asarray(dump["taps"], np.float32)
    nt = len(cfg_d.target_layer_ids)
    blocks = np.split(t, nt, axis=1)
    rot = np.concatenate(blocks[1:] + blocks[:1], axis=1)
    e_c = rel(hd, reference(dump, cfg_d, p, taps=rot)["hidden"])
    return {"ok": e_h <= bar, "hidden_rel_err": e_h, "hidden_rel_err_by_row": rows, "U_sel_rel_err": e_u,
            "markov_drafts_on_device_U": d_ref.tolist(), "device_drafts": d_dev.tolist(),
            "markov_drafts_equal": bool((d_ref == d_dev).all()), "bar": bar,
            "n_compared": int(hd.shape[0]), "n_expected": int(dump["n_query"]),
            "control": {"ok": e_c <= bar, "kind": "tap blocks rotated by one", "hidden_rel_err": e_c}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, type=Path, help="run dir holding spec_wiring_dump.npz (or the npz)")
    ap.add_argument("--draft-dir", required=True, type=Path,
                    help="LOCAL draft checkpoint dir (config.json + model.safetensors), e.g. a copy of "
                         "gs://YOUR_BUCKET/models/Ergo-dspark/")
    ap.add_argument("--out", type=Path, default=None, help="result JSON (default <run>/gate-spec_wiring_ref.json)")
    a = ap.parse_args(argv)
    from ergo_tpu.runtime import gates as G
    from ergo_tpu.spec import draft_ref as R
    path = a.run if a.run.suffix == ".npz" else a.run / DUMP
    with np.load(path, allow_pickle=False) as z:
        dump = {k: z[k] for k in z.files}
    cfg_d, p = R.load_draft(a.draft_dir)
    vals, _ = G.contract_values(None)
    res = judge(dump, cfg_d, p, float(vals["spec_s0_hidden_rel"]))
    res.update(dump=str(path), draft_dir=str(a.draft_dir), meta=json.loads(str(dump.get("meta", "{}"))))
    sealed = G.seal(None, "spec_wiring_ref", res)
    out = a.out or (path.parent / "gate-spec_wiring_ref.json")
    out.write_text(json.dumps(sealed, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: sealed.get(k) for k in ("status", "hidden_rel_err", "U_sel_rel_err",
                                                 "markov_drafts_equal", "invalid_reasons")}, default=str))
    return {"PASS": 0, "FAIL": 1}.get(sealed["status"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
