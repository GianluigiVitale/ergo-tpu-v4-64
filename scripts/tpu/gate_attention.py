"""Attention kernel exactness gates (DESIGN §5.3). Owner: group D.

Gates (each prints one JSON line; the summary JSON goes to --out):
  (a) one-hot softmax: one key per slot/row with a score margin > 100 -> P is exactly one-hot -> the output must equal
      that v row bit-exactly (Pallas and XLA twin), decode and prefill;
  (b) random inputs: Pallas vs XLA twin, |d| <= ulps * 2^-8 * (|xla| + max|v|) (default ulps 2), for every production
      (bkv, bq) and lengths {0, 1, bkv-1, bkv, bkv+1, S_max} mixed across slots, lanes permuted (lanes != arange);
      prefill starts {0, 5, S-Cp}.
  (c) VMEM estimates of the production configs (configs.production_report) [E].
Optional --bench: microseconds per call of each variant (labelled [M] only when run on the TPU).

Usage on the pod (one chip is enough):  python scripts/tpu/gate_attention.py --out /dev/shm/ergo/runs/<id>/gate_attn.json
CPU smoke (interpret mode, small shapes):  python scripts/tpu/gate_attention.py --cpu-smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def _setup(cpu: bool) -> None:
    if cpu:
        os.environ["JAX_PLATFORMS"] = "cpu"
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _err_ratio(got, want, vmax, ulps):
    import numpy as np
    got = np.asarray(got, np.float32)
    want = np.asarray(want, np.float32)
    if not np.all(np.isfinite(got)):
        return float("inf")
    tol = ulps * (2.0 ** -8) * (np.abs(want) + vmax)
    return float((np.abs(got - want) / tol).max()) if got.size else 0.0


def run(*, cpu_smoke: bool, ulps: float = 2.0, seed: int = 0, bench: bool = False) -> dict:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from ergo_tpu.kernels.attention import configs, xla
    from ergo_tpu.kernels.attention.decode import decode_pairs, flash_decode_global
    from ergo_tpu.kernels.attention.prefill import flash_prefill_global

    interpret = cpu_smoke or jax.default_backend() == "cpu"
    if cpu_smoke:
        D, G, B, S = 128, 2, 4, 256
        dec_bkvs, pre_cfgs, cps = (64, 128), ((32, 64), (64, 128)), (32,)
    else:
        D, G, B, S = 128, 2, 16, 32768
        dec_bkvs, pre_cfgs, cps = (1024, 2048), ((128, 512),), (1024,)
    scale = D ** -0.5
    rng = np.random.default_rng(seed)

    def bf(x):
        return jnp.asarray(x, jnp.bfloat16)

    def f32(x):
        return np.asarray(jnp.asarray(x).astype(jnp.float32))

    results: list[dict] = []
    ok = True

    def record(rec):
        nonlocal ok
        ok &= bool(rec["pass"])
        results.append(rec)
        print(json.dumps(rec), flush=True)

    def timeit(fn, *a, n=20):
        fn(*a).block_until_ready()
        t0 = time.perf_counter()
        for _ in range(n):
            r = fn(*a)
        r.block_until_ready()
        return (time.perf_counter() - t0) / n * 1e6

    # ------------------------------------------------------------------------------------------- decode
    for bkv in dec_bkvs:
        lens = [0, 1, bkv - 1, bkv, bkv + 1, S]
        b = B
        lens_sets = [[lens[(i + sft) % len(lens)] for i in range(b)] for sft in (0, 2, 4)]
        k = rng.standard_normal((B, S, D)).astype(np.float32)
        v = rng.standard_normal((B, S, D)).astype(np.float32)
        kb, vb = bf(k), bf(v)
        vmax = float(np.abs(f32(vb)).max())
        dec_p = jax.jit(lambda q, k, v, l, n, bkv=bkv: flash_decode_global(q, k, v, l, n, scale=scale, bkv=bkv,
                                                                          interpret=interpret))
        dec_x = jax.jit(lambda q, k, v, l, n: xla.decode_global_xla(q, k, v, l, n, scale=scale))
        for li, lengths in enumerate(lens_sets):
            lanes = rng.permutation(B)[:b].astype(np.int32)
            if b > 1 and np.all(lanes == np.arange(b)):
                lanes = lanes[::-1].copy()
            q = bf(rng.standard_normal((b, G, D)))
            a = (q, kb, vb, jnp.asarray(lanes), jnp.asarray(lengths, jnp.int32))
            op, ox = f32(dec_p(*a)), f32(dec_x(*a))
            r = _err_ratio(op, ox, vmax, ulps)
            zero_ok = all(not op[i].any() for i in range(b) if lengths[i] == 0)
            n_pairs = int(decode_pairs(jnp.asarray(lengths, jnp.int32), bkv=bkv, s_max=S)[2])
            rec = {"gate": "decode_random", "bkv": bkv, "lengths": lengths, "lanes": lanes.tolist(),
                   "err_over_tol": r, "zeros_for_len0": zero_ok,
                   "n_pairs": n_pairs, "n_pairs_expected": sum(-(-x // bkv) for x in lengths),
                   "pass": r <= 1.0 and zero_ok and n_pairs == sum(-(-x // bkv) for x in lengths)}
            if bench and li == 0:
                rec["us_pallas"] = timeit(dec_p, *a)
                rec["us_xla"] = timeit(dec_x, *a)
            record(rec)
        # one-hot
        hot = [(0, bkv - 1, bkv, S - 1)[i % 4] for i in range(b)]
        k1 = rng.standard_normal((B, S, D)).astype(np.float32) * 0.05
        lanes = np.arange(B)[::-1][:b].astype(np.int32)
        for i in range(b):
            k1[lanes[i], hot[i], 0] = 40.0
        q1 = np.zeros((b, G, D), np.float32)
        q1[:, :, 0] = 64.0
        a = (bf(q1), bf(k1), vb, jnp.asarray(lanes), jnp.full((b,), S, jnp.int32))
        want = np.stack([f32(vb)[lanes[i], hot[i]] for i in range(b)])[:, None, :].repeat(G, 1)
        for name, fn in (("pallas", dec_p), ("xla", dec_x)):
            got = f32(fn(*a))
            record({"gate": "decode_one_hot", "impl": name, "bkv": bkv, "hot": hot,
                    "pass": bool(np.array_equal(got, want))})

    # ------------------------------------------------------------------------------------------- prefill
    for bq, bkv in pre_cfgs:
        k = bf(rng.standard_normal((S, D)))
        v = bf(rng.standard_normal((S, D)))
        vmax = float(np.abs(f32(v)).max())
        for cp in cps:
            pre_p = jax.jit(lambda q, k, v, s, bq=bq, bkv=bkv: flash_prefill_global(q, k, v, s, scale=scale, bq=bq,
                                                                                 bkv=bkv, interpret=interpret))
            pre_x = jax.jit(lambda q, k, v, s: xla.prefill_global_xla(q, k, v, s, scale=scale))
            for start in (0, 5, S - cp):
                q = bf(rng.standard_normal((cp, G, D)))
                a = (q, k, v, jnp.int32(start))
                r = _err_ratio(f32(pre_p(*a)), f32(pre_x(*a)), vmax, ulps)
                rec = {"gate": "prefill_random", "bq": bq, "bkv": bkv, "cp": cp, "start": start,
                       "err_over_tol": r, "pass": r <= 1.0}
                if bench and start == S - cp:
                    rec["us_pallas"] = timeit(pre_p, *a)
                    rec["us_xla"] = timeit(pre_x, *a)
                record(rec)
            # one-hot: key 3 dominates every row
            k1 = np.asarray(rng.standard_normal((S, D)), np.float32) * 0.05
            k1[3, 0] = 40.0
            q1 = np.zeros((cp, G, D), np.float32)
            q1[:, :, 0] = 64.0
            want = np.broadcast_to(f32(v)[3], (cp, G, D))
            for name, fn in (("pallas", pre_p), ("xla", pre_x)):
                got = f32(fn(bf(q1), bf(k1), v, jnp.int32(5)))
                record({"gate": "prefill_one_hot", "impl": name, "bq": bq, "bkv": bkv, "cp": cp,
                        "pass": bool(np.array_equal(got, want))})

    vmem = configs.production_report(head_dim=128, q_per_chip=2)
    record({"gate": "vmem_estimate [E]", "report": vmem, "pass": all(x["ok"] for x in vmem.values())})
    return {"pass": ok, "backend": jax.default_backend(), "interpret": interpret, "cpu_smoke": cpu_smoke,
            "jax": jax.__version__, "ulps": ulps, "results": results}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="CPU, interpret mode, small shapes")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--ulps", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench", action="store_true", help="time each variant (us/call)")
    args = ap.parse_args(argv)
    _setup(args.cpu_smoke)
    summary = run(cpu_smoke=args.cpu_smoke, ulps=args.ulps, seed=args.seed, bench=args.bench)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({"gate_attention": "PASS" if summary["pass"] else "FAIL", "n": len(summary["results"])}))
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
