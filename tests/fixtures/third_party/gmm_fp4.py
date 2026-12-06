# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified (2026): docstring edits only (source-project file layout, internal plan/phase names and model name generalized); code unchanged.
"""Grouped matmul with MXFP4 expert weights on TPU v4.

out[rows of group g] = lhs[rows of group g] @ W_g, where W_g [K, N] is an MXFP4
expert weight: an e2m1 code per element and a UE8M0 exponent per 32 rows of K
(per output column), W = e2m1(code) * 2^(S - 127).

Weights are re-laid at load time into int32 containers (`repack_mxfp4`), so a
VMEM tile decodes with shifts and masks only, then feeds a bf16 MXU matmul with
f32 accumulation. Rows are grouped by expert as in megablox `gmm` (sorted,
ragged, empty groups allowed); the group metadata is the megablox one.

Container formats (all share the API; `fmt` is fixed at repack time):

* ``fp4_bf16`` (default). 8 e2m1 values per int32. Each 16-bit
  half of the int32 becomes one bf16 directly: the 3-bit magnitude is
  re-encoded at load time ("slot", 0.5 <-> slot 0, zero <-> slot 1) so that
  bf16 bits = sign | (slot << 6) + ((S - 1) << 7) for every non-zero value,
  i.e. the UE8M0 scale is folded into the exponent field and no float op
  touches the weights; zero is masked with a carry-free SWAR test. The two
  halves of an int32 are K rows 2r and 2r+1 (pltpu.bitcast int32->bf16
  layout); per half, the slots of the 4 pieces sit at bits 3q..3q+2 and the
  signs at bits 12+q. Valid for UE8M0 exponents 2 <= S <= 252 (checked).
* ``fp4_swar``: the first kernel. 8 codes per int32, SWAR decode to signed
  bytes (2 * e2m1), widen to f32, multiply by 2^(S-128), cast to bf16.
* ``int8``: 4 int8 values (2 * e2m1, lossless) per int32,
  widen to f32, multiply by 2^(S-128), cast to bf16. Twice the HBM bytes.

Packing axis: ``"k"`` puts the pieces of one int32 along K inside a K tile of
`tk` rows (used for the up/gate projection, K = hidden); ``"n"`` puts them
along N inside an N tile of `tn` columns (used for the down projection, whose
K = 2304 is not a multiple of 512). The tile on the packing axis is fixed at
repack time; the scale layout also fixes `tk`.

Correctness gate: v4 Pallas returns wrong results for some 256-wide tiles
(repro scripts in the source project), so the packing tiles here are >= 512 and every
configuration must pass the bit-exact identity check in
the upstream gmm_fp4 test file.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tpu_inference.kernels.megablox.gmm import (_get_store_mask,
                                                _zero_uninitialized_memory,
                                                make_group_metadata)

FMT_FP4_BF16 = "fp4_bf16"
FMT_FP4_SWAR = "fp4_swar"
FMT_INT8 = "int8"
FORMATS = (FMT_FP4_BF16, FMT_FP4_SWAR, FMT_INT8)
GROUP = 32  # MXFP4 / UE8M0 block along K

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4,
                 -6], np.float32)

# Per format and axis: (K rows per int32 container row, N cols per container
# col, pieces per tile on the packing axis).
_LAYOUT = {
    (FMT_FP4_BF16, "k"): (8, 1, 4),
    (FMT_FP4_BF16, "n"): (2, 4, 4),
    (FMT_FP4_SWAR, "k"): (8, 1, 8),
    (FMT_FP4_SWAR, "n"): (1, 8, 8),
    (FMT_INT8, "k"): (4, 1, 4),
    (FMT_INT8, "n"): (1, 4, 4),
}


@dataclasses.dataclass(frozen=True)
class PackedExperts:
    """Expert weights in an int32 container layout (see module docstring).

    data:  int32 [E, K / rk, N / cn]
    scale: UE8M0 exponents packed 4 per int32 word, byte b of word w holding
           the scale of piece 4w + b (Mosaic handles 8-bit tiles slowly on
           v4, so the bytes are unpacked with shifts):
           [E, K/tk, P/4, tk/P/32, N] (axis "k") or
           [E, K/tk, tk/32, N/4] (axis "n", words laid out per N tile).
    """
    data: jax.Array
    scale: jax.Array
    fmt: str
    axis: str
    k: int
    n: int
    tk: int
    tn: int  # packing tile on N for axis "n"; 0 (free) for axis "k"


jax.tree_util.register_dataclass(PackedExperts,
                                 data_fields=["data", "scale"],
                                 meta_fields=["fmt", "axis", "k", "n", "tk",
                                              "tn"])


# ----------------------------------------------------------------------------
# Load time: checkpoint MXFP4 -> container layout (numpy, host side)
# ----------------------------------------------------------------------------
def unpack_checkpoint_mxfp4(weight, scale):
    """Checkpoint tensors -> (codes [E, K, N] uint8, S [E, K/32, N] uint8).

    weight: int8 [E, N, K/2] (torch Linear [out, in] layout, two e2m1 codes per
            byte, low nibble = even input index; reference inference
            convert.py). scale: float8_e8m0fnu or uint8 [E, N, K/32].
    """
    w = np.asarray(weight)
    if w.ndim == 2:
        w = w[None]
    w = w.view(np.uint8)
    s = np.asarray(scale)
    if s.ndim == 2:
        s = s[None]
    s = s.view(np.uint8)
    e, n, k2 = w.shape
    codes = np.empty((e, n, 2 * k2), np.uint8)
    codes[:, :, 0::2] = w & 15
    codes[:, :, 1::2] = w >> 4
    if s.shape != (e, n, 2 * k2 // GROUP):
        raise ValueError(f"scale shape {s.shape} does not match weight "
                         f"{w.shape}")
    return (np.ascontiguousarray(codes.transpose(0, 2, 1)),
            np.ascontiguousarray(s.transpose(0, 2, 1)))


def dequant_reference(codes, sexp):
    """f32 [E, K, N] = e2m1(code) * 2^(S-127) (exact in bf16 and f32)."""
    sc = np.exp2(sexp.astype(np.float32) - 127.0)
    return E2M1[codes] * np.repeat(sc, GROUP, axis=1)


def _or_shifted(parts):
    """parts: iterable of (uint8 array, shift) -> int32 container words."""
    out = None
    for v, sh in parts:
        t = v.astype(np.uint32) << np.uint32(sh)
        out = t if out is None else out | t
    return out.view(np.int32)


def _pack_bf16_fields(get):
    """fp4_bf16 word: per 16-bit half h, the 3-bit slot of piece q at bits
    3q..3q+2 and its sign at bit 12+q, so one shift (and mask) moves either
    field to where the bf16 decode needs it."""
    parts = []
    for q in range(4):
        for h in range(2):
            v = get(q, h)
            parts.append((v & 7, 3 * q + 16 * h))
            parts.append((v >> 3, 12 + q + 16 * h))
    return _or_shifted(parts)


def _recode_bf16(codes):
    # e2m1 magnitude 0 (zero) <-> 1 (0.5): slot 0 is then 0.5 * 2^(S-127) and
    # the bf16 bits (slot << 6) + ((S - 1) << 7) are linear in the slot.
    mag = codes & 7
    return (codes & 8) | np.where(mag < 2, mag ^ 1, mag).astype(np.uint8)


def repack_mxfp4(codes, sexp, *, fmt=FMT_FP4_BF16, axis="k", tk=None,
                 tn=None):
    """Re-lay MXFP4 experts into an int32 container layout.

    codes: uint8 [E, K, N] e2m1 codes; sexp: uint8 [E, K/32, N] UE8M0
    exponents (use `unpack_checkpoint_mxfp4` for checkpoint tensors).
    axis "k": tk = K tile (pieces along K), tn free at call time.
    axis "n": tn = N tile (pieces along N), tk = K tile of the scale layout.
    """
    if (fmt, axis) not in _LAYOUT:
        raise ValueError(f"unsupported fmt/axis {fmt}/{axis}")
    codes = np.asarray(codes, np.uint8)
    sexp = np.asarray(sexp, np.uint8)
    e, k, n = codes.shape
    if sexp.shape != (e, k // GROUP, n):
        raise ValueError(f"sexp shape {sexp.shape} != {(e, k // GROUP, n)}")
    smin, smax = int(sexp.min()), int(sexp.max())
    if smin < 2 or smax > 252:
        raise ValueError(f"UE8M0 exponents [{smin}, {smax}] outside the "
                         "supported [2, 252]")
    rk, cn, pieces = _LAYOUT[(fmt, axis)]
    tk = k if tk is None else tk
    if k % tk:
        raise ValueError(f"K={k} not divisible by tk={tk}")
    if axis == "k":
        if tk % (pieces * 128) or tk // pieces % GROUP:
            raise ValueError(f"axis k needs tk % {pieces * 128} == 0")
        tn = 0
    else:
        tn = n if tn is None else tn
        if n % tn or tn % (pieces * 128):
            raise ValueError(f"axis n needs tn | N and tn % {pieces * 128}"
                             " == 0")
        if tk % GROUP or tk % rk:
            raise ValueError(f"axis n needs tk % {GROUP} == 0")

    if fmt == FMT_INT8:
        vals = (2 * E2M1[codes]).astype(np.int8).view(np.uint8)
    elif fmt == FMT_FP4_BF16:
        vals = _recode_bf16(codes)
    else:
        vals = codes
    bits = 8 if fmt == FMT_INT8 else 4

    if fmt == FMT_FP4_BF16:
        if axis == "k":
            # K row = kt*tk + q*(tk/4) + 2r + h  ->  int32 (kt*tk/8 + r, n),
            # bits 4q + 16h
            v = vals.reshape(e, k // tk, 4, tk // 8, 2, n)
            data = _pack_bf16_fields(lambda q, h: v[:, :, q, :, h])
            data = data.reshape(e, k // 8, n)
        else:
            # (K row 2r + h, col nt*tn + q*C + c) -> int32 (r, nt*C + c)
            v = vals.reshape(e, k // 2, 2, n // tn, 4, tn // 4)
            data = _pack_bf16_fields(lambda q, h: v[:, :, h, :, q])
            data = data.reshape(e, k // 2, n // 4)
    elif axis == "k":
        # K row = kt*tk + j*(tk/P) + r -> int32 (kt*tk/P + r, n), bits b*j
        v = vals.reshape(e, k // tk, pieces, tk // pieces, n)
        data = _or_shifted((v[:, :, j], bits * j) for j in range(pieces))
        data = data.reshape(e, k // pieces, n)
    else:
        # col nt*tn + j*C + c -> int32 (k, nt*C + c), bits b*j
        v = vals.reshape(e, k, n // tn, pieces, tn // pieces)
        data = _or_shifted((v[:, :, :, j], bits * j) for j in range(pieces))
        data = data.reshape(e, k, n // pieces)

    if axis == "k":
        sv = sexp.reshape(e, k // tk, pieces // 4, 4, tk // pieces // GROUP,
                          n)
        scale = _or_shifted((sv[:, :, :, b], 8 * b) for b in range(4))
    else:
        sv = sexp.reshape(e, k // tk, tk // GROUP, n // tn, pieces // 4, 4,
                          tn // pieces)
        scale = _or_shifted((sv[:, :, :, :, :, b], 8 * b) for b in range(4))
        scale = scale.reshape(e, k // tk, tk // GROUP, n // 4)
    return PackedExperts(data=jnp.asarray(data), scale=jnp.asarray(scale),
                         fmt=fmt, axis=axis, k=k, n=n, tk=tk, tn=tn)


def repack_checkpoint(weight, scale, **kw):
    """Checkpoint (int8 [E, N, K/2], e8m0 [E, N, K/32]) -> PackedExperts."""
    return repack_mxfp4(*unpack_checkpoint_mxfp4(weight, scale), **kw)


# ----------------------------------------------------------------------------
# In-VMEM decode
# ----------------------------------------------------------------------------
def _c(v):
    return jnp.int32(v - (1 << 32) if v >= (1 << 31) else v)


def _srl(a, s):
    return lax.shift_right_logical(a, jnp.int32(s)) if s else a


def _shl(a, s):
    return lax.shift_left(a, jnp.int32(s)) if s else a


def _shift(a, n):
    return _shl(a, n) if n >= 0 else _srl(a, -n)


def _fp4_bf16_bits(c, q, base):
    """int32 container -> int32 holding two bf16 bit patterns (rows 2r, 2r+1).

    base = ((S - 1) << 7) in both halves. With u = slot << 6, every slot but
    1 decodes to u + base; slot 1 is zero. ~12 int32 ops per two weights, no
    carries across the halves ((7 << 6) + (251 << 7) < 2^15).
    """
    u = _shift(c, 6 - 3 * q) & _c(0x01C001C0)
    sign = _shift(c, 3 - q) & _c(0x80008000)
    # bit 15 of each half of t is set unless u == 64 (slot 1, zero)
    t = (u ^ _c(0x00400040)) + _c(0x7FC07FC0)
    m = t & _c(0x80008000)
    keep = m - _srl(m, 15)  # 0x7FFF in each non-zero half
    return ((u + base) & keep) | sign


def _swar_fp4_to_s8(c, h):
    """4 e2m1 codes (nibbles h, h+2, h+4, h+6) -> 4 signed bytes = 2*e2m1."""
    b = _srl(c, 4 * h) & _c(0x0F0F0F0F)
    mag = b & _c(0x07070707)
    ge4 = _srl((mag + _c(0x7C7C7C7C)) & _c(0x80808080), 7)
    ge4m = _shl(ge4, 8) - ge4
    extra = mag & _c(0x03030303) & ge4m
    is7 = _srl(mag + _c(0x01010101), 3) & _c(0x01010101)
    val = mag + extra + _shl(is7, 1)
    sg = _srl(b, 3) & _c(0x01010101)
    nz = _srl((val + _c(0x7F7F7F7F)) & _c(0x80808080), 7)
    sg = sg & nz
    sm = _shl(sg, 8) - sg
    return (val ^ sm) + sg


def _byte(v, i):
    return lax.shift_right_arithmetic(_shl(v, 24 - 8 * i), jnp.int32(24))


def _scale_f32_half(s):
    """UE8M0 exponent S (int32) -> f32 2^(S-128) (the s8 decode is 2 * e2m1)."""
    return lax.bitcast_convert_type(_shl(s - 1, 23), jnp.float32)


def _scale_byte(words, j):
    """Scale exponents of piece j from packed int32 words (int32, 0..255)."""
    return _srl(words, 8 * (j % 4)) & jnp.int32(255)


def _decode_piece(fmt, c, j, s, cache):
    """Decode piece j of container tile c with UE8M0 exponents s (G, cols),
    int32.

    Returns bf16 (32 * G, cols).
    """
    g, cols = s.shape
    if fmt == FMT_FP4_BF16:
        b = _shl(s - 1, 7)
        b = b | _shl(b, 16)
        b = jnp.broadcast_to(b[:, None, :], (g, GROUP // 2, cols))
        bits = _fp4_bf16_bits(c, j, b.reshape(g * GROUP // 2, cols))
        return pltpu.bitcast(bits, jnp.bfloat16)
    if fmt == FMT_FP4_SWAR:
        h, i = j % 2, j // 2
        if h not in cache:
            cache[h] = _swar_fp4_to_s8(c, h)
        w = _byte(cache[h], i)
    else:
        w = _byte(c, j)
    sf = _scale_f32_half(s)
    w = w.astype(jnp.float32).reshape(g, GROUP, cols) * sf[:, None, :]
    return w.reshape(g * GROUP, cols).astype(jnp.bfloat16)


def _tile_dot(fmt, axis, x, c_ref, s_ref, acc_ref, *, tk, tn):
    _, _, pieces = _LAYOUT[(fmt, axis)]
    c = c_ref[...]
    cache = {}
    if axis == "k":
        r = tk // pieces
        part = None
        for j in range(pieces):
            w = _decode_piece(fmt, c, j, _scale_byte(s_ref[j // 4], j),
                              cache)
            d = jnp.dot(x[:, j * r:(j + 1) * r], w,
                        preferred_element_type=jnp.float32)
            part = d if part is None else part + d
        acc_ref[...] += part
    else:
        cw = tn // pieces
        s = s_ref[...]
        for j in range(pieces):
            sj = _scale_byte(s[:, (j // 4) * cw:(j // 4 + 1) * cw], j)
            w = _decode_piece(fmt, c, j, sj, cache)
            acc_ref[:, j * cw:(j + 1) * cw] += jnp.dot(
                x, w, preferred_element_type=jnp.float32)


def _decode_tile(fmt, axis, c_ref, s_ref, w_ref, *, tk, tn):
    """Decode the whole (tk, tn) weight tile into the bf16 VMEM scratch w_ref."""
    _, _, pieces = _LAYOUT[(fmt, axis)]
    c = c_ref[...]
    cache = {}
    if axis == "k":
        r = tk // pieces
        for j in range(pieces):
            w_ref[j * r:(j + 1) * r, :] = _decode_piece(
                fmt, c, j, _scale_byte(s_ref[j // 4], j), cache)
    else:
        cw = tn // pieces
        s = s_ref[...]
        for j in range(pieces):
            sj = _scale_byte(s[:, (j // 4) * cw:(j // 4 + 1) * cw], j)
            w_ref[:, j * cw:(j + 1) * cw] = _decode_piece(fmt, c, j, sj, cache)


# ----------------------------------------------------------------------------
# Grouped matmul
# ----------------------------------------------------------------------------
def make_metadata(group_sizes, *, m, tm, num_local_groups, group_offset=None):
    """megablox group metadata for gmm_fp4, to compute once and share between
    the expert matmuls of a layer (gate/up and down use the same groups)."""
    start = (jnp.zeros((), jnp.int32) if group_offset is None else
             jnp.asarray(group_offset, jnp.int32).reshape(()))
    return make_group_metadata(group_sizes=group_sizes,
                               m=m,
                               tm=tm,
                               start_group=start,
                               num_nonzero_groups=num_local_groups,
                               visit_empty_groups=False)


@functools.partial(jax.jit,
                   static_argnames=["tm", "tn", "preferred_element_type",
                                    "zero_unused_rows", "vmem_limit_bytes",
                                    "dimension_semantics", "decode_cache",
                                    "interpret"])
def gmm_fp4(lhs: jax.Array,
            rhs: PackedExperts,
            group_sizes: jax.Array,
            *,
            tm: int = 128,
            tn: int | None = None,
            group_offset: jax.Array | None = None,
            preferred_element_type=jnp.bfloat16,
            zero_unused_rows: bool = False,
            vmem_limit_bytes: int | None = None,
            dimension_semantics: tuple[str, ...] = ("parallel", "arbitrary",
                                                    "arbitrary"),
            decode_cache: bool = False,
            metadata=None,
            interpret: bool = False) -> jax.Array:
    """lhs [M, K] bf16 (rows sorted by group) x packed experts -> [M, N].

    group_sizes: int32 [num_total_groups]; rhs holds groups
    [group_offset, group_offset + E). Rows outside the local groups are left
    unwritten unless zero_unused_rows (as megablox gmm when rhs is sharded).

    decode_cache (needs tk == K): decode each (group, n) weight tile once into
    a bf16 VMEM scratch and reuse it while consecutive m-tiles belong to the
    same group (unaligned ragged groups, or tm < rows per group). The decoded
    tile is K x tn bf16, so pick tn to fit VMEM. On v4 it measured slower
    than the default k-tiled path at every m (P1 bench), so it is off.

    metadata: optional `make_metadata(...)` result for the same group_sizes,
    m, tm and group_offset (skips recomputing it per call).
    """
    m, k = lhs.shape
    e = rhs.data.shape[0]
    if k != rhs.k:
        raise ValueError(f"lhs K={k} != rhs K={rhs.k}")
    if lhs.dtype != jnp.bfloat16:
        raise ValueError(f"lhs must be bf16, got {lhs.dtype}")
    if group_sizes.dtype != jnp.int32:
        raise ValueError("group_sizes must be int32")
    n, tk = rhs.n, rhs.tk
    if rhs.axis == "n":
        if tn is not None and tn != rhs.tn:
            raise ValueError(f"axis n: tn is fixed at repack ({rhs.tn})")
        tn = rhs.tn
    else:
        tn = n if tn is None else tn
        if n % tn or tn % 128:
            raise ValueError(f"tn={tn} must divide N={n} and be % 128")
    if m % tm:
        raise ValueError(f"M={m} must be a multiple of tm={tm}")
    rk, cn, pieces = _LAYOUT[(rhs.fmt, rhs.axis)]
    tiles_k, tiles_n = k // tk, n // tn
    num_total_groups = group_sizes.shape[0]
    if group_offset is None:
        group_offset = jnp.zeros((1,), jnp.int32)
    else:
        group_offset = jnp.asarray(group_offset, jnp.int32).reshape(1)

    if metadata is None:
        metadata = make_metadata(group_sizes, m=m, tm=tm, num_local_groups=e,
                                 group_offset=group_offset[0])
    group_metadata, num_active_tiles = metadata
    fmt, axis = rhs.fmt, rhs.axis

    if decode_cache and tiles_k != 1:
        raise ValueError("decode_cache needs tk == K (one K tile)")

    def kernel_cached(group_metadata, group_offset, x_ref, c_ref, s_ref,
                      out_ref, w_ref):
        del group_offset
        grid_id = pl.program_id(1)
        gids = group_metadata.group_ids
        prev = jnp.maximum(grid_id - 1, 0)

        @pl.when(jnp.logical_or(grid_id == 0, gids[grid_id] != gids[prev]))
        def _():
            _decode_tile(fmt, axis, c_ref, s_ref, w_ref, tk=tk, tn=tn)

        acc = jnp.dot(x_ref[...], w_ref[...],
                      preferred_element_type=jnp.float32)
        mask = _get_store_mask(grid_id=grid_id,
                               group_metadata=group_metadata,
                               tm=tm,
                               tn=tn)
        out_ref[...] = jax.lax.select(
            mask, acc, out_ref[...].astype(jnp.float32)).astype(out_ref.dtype)

    def kernel(group_metadata, group_offset, x_ref, c_ref, s_ref, out_ref,
               acc_ref):
        del group_offset
        grid_id = pl.program_id(1)
        k_i = pl.program_id(2)

        @pl.when(k_i == 0)
        def _():
            acc_ref[...] = jnp.zeros_like(acc_ref)

        _tile_dot(fmt, axis, x_ref[...], c_ref, s_ref, acc_ref, tk=tk, tn=tn)

        @pl.when(k_i == tiles_k - 1)
        def _():
            mask = _get_store_mask(grid_id=grid_id,
                                   group_metadata=group_metadata,
                                   tm=tm,
                                   tn=tn)
            out_ref[...] = jax.lax.select(
                mask, acc_ref[...],
                out_ref[...].astype(jnp.float32)).astype(out_ref.dtype)

    def x_map(n_i, grid_id, k_i, gm, go):
        return gm.m_tile_ids[grid_id], k_i

    def c_map(n_i, grid_id, k_i, gm, go):
        return gm.group_ids[grid_id] - go[0], k_i, n_i

    def s_map_k(n_i, grid_id, k_i, gm, go):
        return gm.group_ids[grid_id] - go[0], k_i, 0, 0, n_i

    def s_map_n(n_i, grid_id, k_i, gm, go):
        return gm.group_ids[grid_id] - go[0], k_i, 0, n_i

    def o_map(n_i, grid_id, k_i, gm, go):
        return gm.m_tile_ids[grid_id], n_i

    c_spec = pl.BlockSpec((None, tk // rk, tn // cn), c_map)
    if axis == "k":
        s_spec = pl.BlockSpec(
            (None, None, pieces // 4, tk // pieces // GROUP, tn), s_map_k)
    else:
        s_spec = pl.BlockSpec((None, None, tk // GROUP, tn // 4), s_map_n)

    w_bytes = (rhs.data.size + rhs.scale.size) * 4 // e
    cost = pl.CostEstimate(
        flops=2 * m * k * n,
        bytes_accessed=(lhs.size * 2 * tiles_n + w_bytes *
                        group_metadata.group_ids.size + m * n *
                        jnp.dtype(preferred_element_type).itemsize),
        transcendentals=0)
    params = dict(dimension_semantics=dimension_semantics)
    if vmem_limit_bytes is not None:
        params["vmem_limit_bytes"] = vmem_limit_bytes
    call = pl.pallas_call(
        kernel_cached if decode_cache else kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), preferred_element_type),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[pl.BlockSpec((tm, tk), x_map), c_spec, s_spec],
            out_specs=pl.BlockSpec((tm, tn), o_map),
            grid=(tiles_n, num_active_tiles, tiles_k),
            scratch_shapes=[pltpu.VMEM((tk, tn), jnp.bfloat16)
                            if decode_cache else pltpu.VMEM((tm, tn),
                                                            jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(**params),
        interpret=interpret,
        cost_estimate=cost,
        name=f"gmm_{fmt}_{axis}{'_dc' if decode_cache else ''}-g{e}-m{m}-k{k}-n{n}-tm{tm}-tk{tk}-tn{tn}",
    )
    out = call(group_metadata, group_offset, lhs, rhs.data, rhs.scale)
    if zero_unused_rows or e < num_total_groups:
        out = _zero_uninitialized_memory(out,
                                         start_group=group_offset[0],
                                         num_nonzero_groups=e,
                                         group_metadata=group_metadata)
    return out
