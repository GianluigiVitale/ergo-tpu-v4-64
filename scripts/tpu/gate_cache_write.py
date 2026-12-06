"""Cache write gate: 64-step while_loop with donation under shard_map (DESIGN §5.3). Owner: group D.

Re-test of the prior GLM engine v4 defect (a fori_loop masked read-modify-write into a donated shard_map-resident cache dropped
sublane rows on v4): one prefill chunk per lane (ring_write_prefill + global_write_prefill), then a 64-iteration
`lax.while_loop` of ring_write_decode / global_write_decode at PERMUTED lanes with a rotating dead slot, inside
`shard_map` over the full mesh with the caches donated. Every chip writes values that depend on its chip index, so a
dropped/misplaced row on any chip is detected. The read-back is compared bit-exactly with a NumPy model.

Pod (all 8 hosts, as part of a worker gate run):  python scripts/tpu/gate_cache_write.py --out <json>
CPU smoke (32 fake devices, tiny shapes):          python scripts/tpu/gate_cache_write.py --cpu-smoke
Spec k-row writes (SPEC-DECODE §9 S3, DR#13):      --rows-per-lane R (R = K+1): every live lane writes R consecutive
  rows (pos .. pos+R-1, the verify block) per step and advances by a random 1..R (the accepted count), so the next
  step overwrites the unaccepted rows; rows at positions >= S are masked (as the verify's rows past S_max). R = 1 is
  the original single-row pattern, bit for bit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _setup(cpu: bool) -> None:
    if cpu:
        os.environ["JAX_PLATFORMS"] = "cpu"
        flag = "--xla_force_host_platform_device_count=32"
        if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
            os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + flag).strip()
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _mesh(mesh_shape):
    import jax
    import numpy as np
    from jax.sharding import Mesh

    from ergo_tpu.config import EXPERT, FEATURE
    if jax.default_backend() != "cpu":                       # F's coords-based mesh (BRIEF mapping) on the pod
        from ergo_tpu.config import Config, ModelConfig, RuntimeConfig
        from ergo_tpu.runtime.mesh import build_mesh
        return build_mesh(Config(ModelConfig(), RuntimeConfig(mesh_shape=tuple(mesh_shape))))
    devs = np.array(jax.devices()[: mesh_shape[0] * mesh_shape[1]]).reshape(mesh_shape)
    return Mesh(devs, (EXPERT, FEATURE))


def run(*, cpu_smoke: bool, steps: int = 64, mesh_shape=(8, 4), seed: int = 0, rows_per_lane: int = 1) -> dict:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    from ergo_tpu.cache import kv as K
    from ergo_tpu.config import CHIP

    if cpu_smoke:
        B, W, S, D, cp = 4, 16, 128, 32, 32
    else:
        B, W, S, D, cp = 16, 512, 32768, 128, 1024
    mesh = _mesh(mesh_shape)
    C = mesh.devices.size
    rng = np.random.default_rng(seed)
    b = B
    prompt = [(cp // 2 + 7 * i) % cp + 1 for i in range(B)]          # n_valid per lane (start 0)
    lanes_seq = np.stack([rng.permutation(B) for _ in range(steps)]).astype(np.int32)       # [steps, b]
    dead_seq = np.arange(steps) % b                                                          # slot dead at step t
    chunk = rng.standard_normal((B, cp, D)).astype(np.float32)
    k = int(rows_per_lane)
    if not 1 <= k <= W:
        raise ValueError(f"rows_per_lane {k} outside [1, W={W}]")
    toks = rng.standard_normal((steps, b * k, D)).astype(np.float32)
    adv = np.ones((steps, b), np.int64) if k == 1 else rng.integers(1, k + 1, (steps, b))
    pos_seq = np.zeros((steps, b, k), np.int64)                     # positions of every written row
    cur = np.asarray(prompt, np.int64).copy()
    for t in range(steps):
        for i in range(b):
            ln = lanes_seq[t, i]
            pos_seq[t, i] = cur[ln] + np.arange(k)
            cur[ln] += adv[t, i]

    sh = NamedSharding(mesh, P(CHIP, None, None, None))
    zeros = jax.jit(lambda: (jnp.zeros((C, B, W, D), jnp.bfloat16), jnp.zeros((C, B, S, D), jnp.bfloat16)),
                    out_shardings=(sh, sh))
    ring, glob = zeros()

    def body(ring, glob, chunk, toks, lanes_seq, dead_seq, prompt, pos_seq):
        c = jax.lax.axis_index(CHIP).astype(jnp.float32)
        ring, glob = ring[0], glob[0]
        for ln in range(B):                                          # prefill: one chunk per lane
            ch = (chunk[ln] + c).astype(jnp.bfloat16)
            ring = K.ring_write_prefill(ring, jnp.int32(ln), ch, jnp.int32(0), prompt[ln])
            glob = K.global_write_prefill(glob, jnp.int32(ln), ch, jnp.int32(0))

        def cond(st):
            return st[0] < steps

        def step(st):
            t, ring, glob = st
            lanes = jnp.repeat(lanes_seq[t], k)                     # lane-major rows [b*k] (k = 1: one per lane)
            pos = pos_seq[t].reshape(-1)
            mask = jnp.repeat(jnp.arange(b) != dead_seq[t], k) & (pos < S)
            new = (toks[t] + c).astype(jnp.bfloat16)
            ring = K.ring_write_decode(ring, new, lanes, pos, mask)
            glob = K.global_write_decode(glob, new, lanes, pos, mask)
            return t + 1, ring, glob

        _, ring, glob = jax.lax.while_loop(cond, step, (jnp.int32(0), ring, glob))
        return ring[None], glob[None]

    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P(CHIP), P(CHIP), P(), P(), P(), P(), P(), P()),
                              out_specs=(P(CHIP), P(CHIP)), check_vma=False), donate_argnums=(0, 1))
    ring, glob = f(ring, glob, jnp.asarray(chunk), jnp.asarray(toks), jnp.asarray(lanes_seq),
                   jnp.asarray(dead_seq, jnp.int32), jnp.asarray(prompt, jnp.int32), jnp.asarray(pos_seq, jnp.int32))

    def local_blocks(x):                                             # {chip: block} of this process (multi-host safe)
        return {sd.index[0].start: np.asarray(sd.data.astype(jnp.float32))[0] for sd in x.addressable_shards}

    ring_b, glob_b = local_blocks(ring), local_blocks(glob)

    def q(x):
        return np.asarray(jnp.asarray(x, jnp.bfloat16).astype(jnp.float32))

    # NumPy model (per chip: values + c, rounded to bf16 exactly as on device)
    bad_ring = bad_glob = 0
    for c in sorted(ring_b):
        r_ref = np.zeros((B, W, D), np.float32)
        g_ref = np.zeros((B, S, D), np.float32)
        ch = q(chunk + c)
        for ln in range(B):
            n = prompt[ln]
            for j in range(max(0, n - W), n):
                r_ref[ln, j % W] = ch[ln, j]
            g_ref[ln, :cp] = ch[ln]
        tk = q(toks + c)
        for t in range(steps):
            for i in range(b):
                if i == dead_seq[t]:
                    continue
                ln = lanes_seq[t, i]
                for r in range(k):
                    p = int(pos_seq[t, i, r])
                    if p >= S:
                        continue
                    r_ref[ln, p % W] = tk[t, i * k + r]
                    g_ref[ln, p] = tk[t, i * k + r]
        bad_ring += int((ring_b[c] != r_ref).any(-1).sum())
        bad_glob += int((glob_b[c] != g_ref).any(-1).sum())
    return {"pass": bad_ring == 0 and bad_glob == 0, "bad_ring_rows": bad_ring, "bad_global_rows": bad_glob,
            "chips": C, "chips_checked": len(ring_b), "steps": steps, "rows_per_lane": k, "shape": {"B": B, "W": W, "S": S, "D": D, "Cp": cp},
            "backend": jax.default_backend(), "jax": jax.__version__}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--mesh", type=str, default="8,4")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rows-per-lane", type=int, default=1,
                    help="k-row write pattern of the spec verify (R = K+1 rows per lane per step); 1 = original")
    args = ap.parse_args(argv)
    _setup(args.cpu_smoke)
    res = run(cpu_smoke=args.cpu_smoke, steps=args.steps, mesh_shape=tuple(int(x) for x in args.mesh.split(",")),
              rows_per_lane=args.rows_per_lane)
    print(json.dumps(res))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
