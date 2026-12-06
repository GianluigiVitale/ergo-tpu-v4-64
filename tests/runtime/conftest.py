"""Shared fixtures for runtime tests: TINY config, (8,4) mesh from synthetic coords, stub weights and programs."""
from __future__ import annotations

import types

import pytest


def tiny_cfg(**overrides):
    from ergo_tpu.config import Config
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    rt = dict(TINY_RUNTIME)
    rt.update(overrides)
    return Config.load(TINY, **rt)


def fake_mesh(cfg):
    import jax
    from ergo_tpu.runtime.mesh import build_mesh
    from tests.fixtures.topology import synthetic_coords, synthetic_host
    return build_mesh(cfg, jax.devices()[: cfg.chips], coords_fn=lambda d: synthetic_coords(d.id),
                      host_fn=lambda d: synthetic_host(d.id))


def biased_stub(bias: dict[int, float]):
    """Stub model whose logits get `bias[id]` added (to force stop / ctrl2 tokens)."""
    import jax.numpy as jnp
    from jax import lax
    from ergo_tpu.config import CHIP
    from tests.runtime import stub_model as stub

    def final_logits(cfg, w, h):
        x = stub.final_logits(cfg, w, h)
        vc = x.shape[-1]
        gid = lax.axis_index(CHIP) * vc + jnp.arange(vc)
        add = jnp.zeros((vc,), jnp.float32)
        for i, v in bias.items():
            add = add + jnp.where(gid == i, jnp.float32(v), 0.0)
        return x + add[None, :]

    ns = types.SimpleNamespace(**{k: getattr(stub, k) for k in dir(stub) if not k.startswith("_")})
    ns.final_logits = final_logits
    return ns


def poisoned_stub(value, *, target="hidden", row=None):
    """Stub whose final hidden (decode output rows and the prefill last row) or logits get `value` in column 0 of
    every row (or of row `row` only), after the psum: the same value on all 32 chips, so replica agreement alone
    passes it (audit 2026-12-03 #3)."""
    import jax.numpy as jnp
    from tests.runtime import stub_model as stub

    def poison(x):
        r = jnp.arange(x.shape[0])[:, None]
        c = jnp.arange(x.shape[1])[None, :]
        hit = (c == 0) & ((r == row) if row is not None else True)
        return jnp.where(hit, jnp.float32(value), x)

    ns = types.SimpleNamespace(**{k: getattr(stub, k) for k in dir(stub) if not k.startswith("_")})
    if target == "hidden":
        def decoder_layers_decode(cfg, w, kv, h, lanes, pos, live, *, write=None):
            kv, h = stub.decoder_layers_decode(cfg, w, kv, h, lanes, pos, live, write=write)
            return kv, poison(h)
        ns.decoder_layers_decode = decoder_layers_decode
        ns.gather_row = lambda cfg, h_sh, r: poison(stub.gather_row(cfg, h_sh, r))
    else:
        ns.final_logits = lambda cfg, w, h: poison(stub.final_logits(cfg, w, h))
    return ns


@pytest.fixture(scope="session")
def cfg():
    return tiny_cfg()


@pytest.fixture(scope="session")
def mesh(cfg):
    return fake_mesh(cfg)


@pytest.fixture(scope="session")
def stub_weights(cfg, mesh):
    from tests.runtime import stub_model as stub
    return stub.make_weights(cfg, mesh, seed=0)


@pytest.fixture(scope="session")
def programs(cfg, mesh):
    from ergo_tpu.runtime.programs import build_programs
    from tests.runtime import stub_model as stub
    return build_programs(cfg, mesh, None, model=stub, kv=stub)
