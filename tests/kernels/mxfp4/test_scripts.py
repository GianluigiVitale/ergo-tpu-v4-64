"""Group C: the L1 gate / bench scripts run on CPU in interpret mode (DESIGN §9.2 L1, MODULES C)."""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

from tests.kernels.mxfp4._util import ckpt_bytes


def _load(repo_root, name):
    path = repo_root / "scripts" / "tpu" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_c_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gate_cpu_smoke(repo_root, tmp_path):
    gate = _load(repo_root, "gate_mxfp4")
    out = tmp_path / "gate.json"
    assert gate.main(["--cpu-smoke", "--max-configs", "3", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["ok"] and len(rep["configs"]) == 6                       # 3 configs x zero_inactive {False, True}
    assert all(c["gates"]["identity"]["ok"] and c["gates"]["empty"]["ok"] for c in rep["configs"])
    assert sorted(c["zero_inactive"] for c in rep["configs"]) == [False] * 3 + [True] * 3
    for c in rep["configs"]:
        cov = c["gates"]["identity"]["coverage"]
        assert cov["covered_piece_wordrow_half"] == c["tk"] and cov["boundary_covered"]


def test_gate_identity_rows_cover_every_word_row_and_half(repo_root):
    """Review fix: the identity rows used to be only the first / last row of each tk/4 piece at the default decode
    m (offsets {0, tk/4-1} = word row 0 low half and word row tk/8-1 high half). Now every (piece, word row, half)
    of the tk tile is covered, plus the boundaries as extras."""
    gate = _load(repo_root, "gate_mxfp4")
    rng = np.random.default_rng(0)
    for k, tk, m in ((8192, 1024, 8), (8192, 1024, 32), (1024, 256, 8), (512, 512, 8)):
        sets, cov = gate.identity_row_sets(k, tk, m, 3, rng)
        assert cov["covered_piece_wordrow_half"] == tk and cov["boundary_covered"], (k, tk, m, cov)
        assert all(s.shape == (3, m) and len(np.unique(s)) == 3 * m and s.max() < k for s in sets)


def test_gate_identity_catches_a_permutation_inside_a_piece(repo_root, monkeypatch):
    """Fault injection: a kernel that swapped two interior rows of every piece (word rows 1 and 2, low halves)
    keeps the piece boundaries in place, so the old boundary-only identity rows passed it; the gate must fail."""
    gate = _load(repo_root, "gate_mxfp4")
    from ergo_tpu.kernels.mxfp4 import format as fmt
    real = fmt.dequant_np

    def swapped(d, s, *, tk):
        w = real(d, s, tk=tk).copy()
        for q0 in range(0, w.shape[1], tk // 4):
            w[:, [q0 + 2, q0 + 4]] = w[:, [q0 + 4, q0 + 2]]
        return w
    monkeypatch.setattr(fmt, "dequant_np", swapped)
    r = gate.gate_config(dict(m=8, k=512, n=256, tk=512, tn=128, grid_order="n_first", shared_lhs=False),
                         e_loc=4, interpret=True, seed=0, containers={}, zero_inactive=False)
    assert not r["gates"]["identity"]["ok"] and r["gates"]["identity"]["mismatches"] > 0


def test_gate_real_bytes_path_on_synthetic_shard(repo_root, tmp_path):
    """Same tensor names, dtypes and [E, out, in/2] layout as the real layer-1 shard (TINY sizes)."""
    from safetensors.numpy import save_file

    rng = np.random.default_rng(0)
    e, h, i = 8, 512, 512
    up_w, up_s = ckpt_bytes(rng, e, i, h)          # up_proj [E, I, H/2], scale [E, I, H/32]
    dn_w, dn_s = ckpt_bytes(rng, e, h, i)          # down_proj [E, H, I/2], scale [E, H, I/32]
    shard = tmp_path / "model-00003-of-00065.safetensors"
    save_file({"layers.1.feed_forward.up_proj": up_w, "layers.1.feed_forward.up_proj_scale": up_s,
               "layers.1.feed_forward.down_proj": dn_w, "layers.1.feed_forward.down_proj_scale": dn_s}, str(shard))
    gate = _load(repo_root, "gate_mxfp4")
    rb = gate.real_bytes_gate(str(shard), experts=[0, 5, 7], tk_up=512, mf=4, interpret=True)
    assert rb["ok"], rb
    assert set(rb["parts"]) == {f"{p}_f{f}" for p in ("up", "down") for f in range(4)}
    assert rb["parts"]["down_f0"]["tk"] == 128 and rb["parts"]["up_f0"]["tk"] == 512


def test_bench_cpu_smoke(repo_root, tmp_path):
    bench = _load(repo_root, "bench_mxfp4")
    out = tmp_path / "bench.json"
    assert bench.main(["--cpu-smoke", "--max-configs", "2", "--xla", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert len(rep["results"]) == 2 and all("us_median" in r["pallas"] for r in rep["results"])
    assert rep["zero_inactive"] == [False] and not any(r["zero_inactive"] for r in rep["results"])   # production
    assert rep["label"].startswith("cpu-interpret")
    assert "best" not in rep and "tiny" in rep["selection"]       # smoke tn=128 is not production: "error"


def test_aot_compile_kernels_script_lower_only_on_cpu(repo_root, tmp_path):
    """L1a script (AOT compile of every production pallas_call on one TPU host). On CPU it can only run the Mosaic
    MLIR emission and must say so (mode lower_only); all MXFP4 TILES and attention configs are enumerated."""
    aot = _load(repo_root, "aot_compile_kernels")
    from ergo_tpu.kernels.mxfp4.configs import TILES
    cases = aot.mxfp4_cases()
    assert {(c["m"], c["k"], c["n"]) for c in cases} == set(TILES)
    assert {c["kind"] for c in aot.attention_cases()} == {"attn_decode", "attn_prefill"}
    out = tmp_path / "aot.json"
    assert aot.main(["--out", str(out), "--max-cases", "2"]) == 0
    rep = json.loads(out.read_text())
    assert rep["mode"] == "lower_only" and rep["ok"] and rep["n"] == 2
    assert aot.main(["--only", "attn", "--max-cases", "2"]) == 0


def test_aot_compile_kernels_covers_the_qdq_kernel(repo_root, tmp_path):
    """Review fix (qdq-kernel): the handover sends the new mxfp8_qdq_rows kernel through aot_compile_kernels before an
    ALL8 A/B (DR#39), but the script had no qdq case and reported ok without compiling it. Every [T, H] the MoE can
    hand the kernel must be a case: decode Tp = round_up(b, 8), spec verify round_up(b * (K + 1), 8) for every lane
    count b <= batch_lanes and K <= SPEC_MAX_K, and every prefill chunk; each at the tile qdq_tiles picks."""
    aot = _load(repo_root, "aot_compile_kernels")
    from ergo_tpu.config import SPEC_MAX_K, Config, ModelConfig, RuntimeConfig
    from ergo_tpu.kernels.mxfp4.qdq import qdq_tiles
    cfg = Config(ModelConfig(), RuntimeConfig())
    rt, h = cfg.runtime, cfg.model.hidden_size
    cases = aot.qdq_cases()
    got = {(c["t"], c["h"]) for c in cases}
    up8 = lambda n: -(-n // 8) * 8                                          # noqa: E731
    need = {(up8(b), h) for b in range(1, rt.batch_lanes + 1)}
    need |= {(up8(b * (k + 1)), h) for b in range(1, rt.batch_lanes + 1) for k in range(1, SPEC_MAX_K + 1)}
    need |= {(cp, h) for cp in rt.prefill_chunks}
    assert need <= got, sorted(need - got)
    assert {8, 16, 24, 40, 80, 120, 1024} <= {t for t, _ in got} and h == 8192
    assert all((c["tm"], c["tn"]) == qdq_tiles(c["t"], c["h"]) and c["dtype"] == "bfloat16" for c in cases)
    out = tmp_path / "aot_qdq.json"
    assert aot.main(["--only", "qdq", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["mode"] == "lower_only" and rep["ok"] and rep["n"] == len(cases)
    assert {c["kind"] for c in rep["cases"]} == {"mxfp8_qdq"}


def test_bench_tile_selection_is_one_packing_tk(repo_root, monkeypatch):
    """Review fix: per-(shape, m) winners used to mix tk values (up m8/m16 -> tk 2048, m32 -> tk 1024; down tk 512
    next to tk_up 1024), which no container can be packed for. The joint choice gives one tk with
    tk_down = min(tk, I_f) and a TILES table that gated_tile accepts for every key."""
    from ergo_tpu.kernels.mxfp4 import configs
    bench = _load(repo_root, "bench_mxfp4")

    def row(shape, m, tk, tn, us, rule="production"):
        k, n = (8192, 1024) if shape.startswith("up") else (1024, 8192)
        return dict(shape=shape, k=k, n=n, tk=tk, tn=tn, grid_order="n_first", m=m, zero_inactive=False,
                    tile_rule=rule, pallas={"us_median": us})

    res = [row("up_8x4", 8, 2048, 512, 50.0), row("up_8x4", 16, 2048, 512, 60.0),
           row("up_8x4", 32, 2048, 512, 0.0, rule="untested: vmem"),          # tk 2048 not production at m=32
           row("up_8x4", 8, 1024, 512, 55.0), row("up_8x4", 16, 1024, 512, 66.0), row("up_8x4", 32, 1024, 512, 90.0),
           row("down_8x4", 8, 512, 512, 10.0), row("down_8x4", 16, 512, 512, 12.0), row("down_8x4", 32, 512, 512, 20.0),
           row("down_8x4", 8, 1024, 512, 11.0), row("down_8x4", 16, 1024, 1024, 13.0),
           row("down_8x4", 32, 1024, 512, 21.0)]
    old_best = {}
    for r in res:                                    # what the old per-key argmin reported
        if r["tile_rule"] == "production":
            key = f"{r['shape']}_m{r['m']}"
            if key not in old_best or r["pallas"]["us_median"] < old_best[key]["pallas"]["us_median"]:
                old_best[key] = r
    assert {old_best["up_8x4_m8"]["tk"], old_best["up_8x4_m32"]["tk"], old_best["down_8x4_m8"]["tk"]} == {2048, 1024, 512}
    sel = bench.select_tiles(res)["8x4"]
    assert sel["mxfp4_pack_tk"] == 1024 and sel["tk_down"] == 1024
    assert sel["candidates"][2048].startswith("infeasible") and sel["candidates"][1024] == 55 + 66 + 90 + 11 + 13 + 21
    tiles = {tuple(int(x) for x in k.split(",")): tuple(v) for k, v in sel["tiles"].items()}
    assert len(tiles) == 6 and tiles[(16, 1024, 8192)] == (1024, 1024, "n_first")
    monkeypatch.setattr(configs, "TILES", tiles)
    for (m, k, n), (tk, tn, go) in tiles.items():
        tk_container = sel["tk_up"] if k == 8192 else sel["tk_down"]
        assert configs.gated_tile(m, k, n, tk_container) == (tn, go)
    # m weights move the choice when both tk are feasible
    res2 = [r for r in res if r["m"] != 32]
    assert bench.select_tiles(res2)["8x4"]["mxfp4_pack_tk"] == 2048            # 50+60+11+13 < 55+66+11+13
    assert bench.select_tiles(res2, m_weights={8: 0.0, 16: 0.0})["8x4"]["mxfp4_pack_tk"] in (1024, 2048)


def test_gate_shard_k_of_n_equals_unsharded_and_merges(repo_root, tmp_path):
    """MX1: `--shard K/N` runs items i % N == K of the unsharded order; each sharded entry equals the unsharded one
    (containers seeded by (K, N, tk), inputs by the config index); `--merge` of the complete set == 3/3 PASS."""
    gate = _load(repo_root, "gate_mxfp4")
    common = ["--cpu-smoke", "--max-configs", "3", "--zero-inactive", "false"]
    full = tmp_path / "full.json"
    assert gate.main(common + ["--out", str(full)]) == 0
    ref = {c["index"]: c for c in json.loads(full.read_text())["configs"]}
    assert sorted(ref) == [0, 1, 2] and all("max_bound_ratio" in c["gates"]["random"] for c in ref.values())
    outs = []
    for k in (0, 1):
        o = tmp_path / f"shard{k}.json"
        assert gate.main(common + ["--shard", f"{k}/2", "--out", str(o)]) == 0
        rep = json.loads(o.read_text())
        assert rep["shard"] == {"k": k, "n": 2, "total_items": 3, "items": [0, 2] if k == 0 else [1]}
        for c in rep["configs"]:
            assert c == ref[c["index"]]                                            # bit-identical entries
        outs.append(str(o))
    merged = tmp_path / "merged.json"
    assert gate.main(["--merge", *outs, "--out", str(merged)]) == 0
    m = json.loads(merged.read_text())
    assert m["ok"] and m["passed"] == 3 and m["total_items"] == 3 and [c["index"] for c in m["configs"]] == [0, 1, 2]
    # incomplete / duplicated / unsharded inputs and a failing item all FAIL the merge
    assert gate.main(["--merge", outs[0], "--out", str(merged)]) == 1
    assert "missing [1]" in " ".join(json.loads(merged.read_text())["problems"])
    assert gate.main(["--merge", outs[0], outs[0], outs[1]]) == 1
    assert gate.main(["--merge", outs[0], outs[1], str(full)]) == 1
    bad = json.loads(open(outs[1]).read())
    bad["configs"][0]["ok"] = False
    (tmp_path / "bad1.json").write_text(json.dumps(bad))
    assert gate.main(["--merge", outs[0], str(tmp_path / "bad1.json"), "--out", str(merged)]) == 1
    assert json.loads(merged.read_text())["failed_items"] == [1]


def test_gate_shard_parsing_and_production_item_count(repo_root):
    gate = _load(repo_root, "gate_mxfp4")
    assert gate.parse_shard("3/5") == (3, 5) and gate.parse_shard(None) is None
    for bad in ("5/5", "-1/5", "1/0", "x", "1/2/3"):
        with pytest.raises(SystemExit):
            gate.parse_shard(bad)
    items = gate.work_items(gate.candidate_configs(False, False), (False, True))
    assert len(items) == 100 and [it[0] for it in items] == list(range(100))           # PLAN: 100 configs
    split = [[it[0] for it in items if it[0] % 5 == k] for k in range(5)]
    assert sorted(i for s in split for i in s) == list(range(100)) and {len(s) for s in split} == {20}
