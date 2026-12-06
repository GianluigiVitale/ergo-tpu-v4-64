"""Static routed-expert placement per MoE layer (track expert-balance; RuntimeConfig.expert_placement). No JAX.

Problem (notes/audit/offline-xprof-load-2026-12-03.md, PB collectives-sharding-perf/009): the decode MoE combine psum
(C2) waits for the busiest expert row: 2.48 ms/step at b1 and 6.98 ms/step at b16 [M]. With the identity layout,
expert row e owns the contiguous experts [e*E_loc, (e+1)*E_loc). A placement re-assigns experts to physical slots so
that experts which are hot, or which fire together, sit on different rows.

Math-preserving by construction: the router (gate_kernel, router_bias, top-k, weights) and the expert output norm stay
in LOGICAL expert space; only the routed up/down weights are stored at physical slots (loader/layout.py selects the
source experts of each slot) and the ownership test maps each selected logical id to its slot
(moe._ownership: phys = phys_of[idx]). Every routed expert therefore runs the same kernel on the same bytes; on CPU the
decode route_psum path is bitwise unchanged (tests/model/test_expert_placement.py). The prefill (and decode
"scatter") combine sums each chip's owned routes before the cross-chip psum, so moving an expert to another ROW
re-associates an f32 sum of <= K terms: not bitwise across rows (bitwise for moves inside a row). Any placement run
needs the L3/L4 re-gate under the unchanged bars (DR#22).

File format (JSON; scripts/perf/mesh_sim.py perm.json and scripts/perf/make_placement.py both write it):
  {"schema": "ergo-expert-placement/v1" (optional), "num_experts": E, "experts_per_row": E_loc,
   "mesh": [ME, MF] (informational), "layers": {"<layer>": {"slot_expert": [E ints]}, ...}, ...metadata}
  slot_expert[s] = logical expert stored at physical slot s; slot s lives on expert row s // E_loc. A layer that is
  absent (or the identity) keeps the production layout. Relative paths resolve against the repo root (the staged
  code tree is identical on every host: launcher/stage.py sha check), so commit the file before a pod launch.

Hot-expert replication (track hot-expert-rep; schema v2, required as soon as one layer has "replicas"):
  "layers": {"<layer>": {"slot_expert": [E ints], "replicas": {"<expert>": [row, ...], ...}}},
  "replica_policy": "parallel" | "greedy" (default "parallel").
  replicas[e] lists the EXTRA expert rows holding another copy of logical expert e: the same packed MXFP4 bytes (the
  loader reads the same checkpoint ranges again; loader/load.py check_expert_copies compares every copy with its
  primary, sha256 where both are host-local, a device digest over all chips always). Every row of the layer gets
  X = max_r (copies on row r) extra slots, so the per-chip expert arrays grow from E_loc to E_loc + X slots:
  physical slot = row * (E_loc + X) + j, j < E_loc the base slots in slot_expert order, j >= E_loc the copies in file
  order; a row with fewer than X copies pads with an unrouted filler (its first base expert).
  Routing (moe.decode_slots; decode with the route_psum combine, which is bitwise for any owner row): per decode step
  ALL routes of a replicated expert go to ONE copy, chosen identically on every chip from the replicated router
  output: the copy whose row decodes the fewest distinct experts in this step (ties -> the primary, then file order).
  "parallel" (default): all replicated experts choose at once from the counts of the non-replicated experts, a fixed
  handful of vectorized ops per layer; "greedy": they choose in file order (make_placement writes hottest first) and
  each choice adds to its row's count (the design estimate's policy; a chain of ~4 tiny ops per copy and layer).
  Synthetic prior (placement_sim --synthetic, annealed, b16): rep8 -2.43 (greedy) vs -2.42 ms (parallel); rep16
  -3.48 vs -3.13 ms [E]. Both = placement_sim.replicate_counts(policy) exactly (tests). The whole expert moves: splitting one
  expert's tokens over two copies (e.g. by token parity) makes BOTH rows read the expert's weights, so under the
  simulator's cost model (A2: row time ~ distinct experts) it cannot lower the busiest row, and at b1 it never moves.
  Prefill, the decode "scatter" combine and every other path use the primary copy only (same slot bytes: bitwise),
  and Config.validate refuses replicas unless every decode program uses route_psum.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = "ergo-expert-placement/v1"
SCHEMA_V2 = "ergo-expert-placement/v2"           # v1 + per-layer "replicas" (hot-expert replication)
REPLICA_POLICIES = ("greedy", "parallel")
ROOT = Path(__file__).resolve().parents[1]


class PlacementError(ValueError):
    pass


@dataclass(frozen=True)
class Placement:
    path: str
    sha256: str
    num_experts: int
    experts_per_row: int
    slots: dict = field(default_factory=dict)      # layer -> np.int32 [E] slot_expert (identity layers dropped)
    phys: dict = field(default_factory=dict)       # layer -> np.int32 [E] physical slot of each logical expert
    # hot-expert replication (v2): layer -> X extra slots per row; layer -> ((expert, (extra rows...)), ...) in file
    # order; layer -> np.int32 [ME * (E_loc + X)] logical expert stored at each physical slot (loader)
    extra: dict = field(default_factory=dict)
    replicas: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)
    replica_policy: str = "parallel"

    def slot_expert(self, layer: int) -> np.ndarray | None:
        """Base permutation [E] (E_loc base slots per row), or None (identity layout without copies)."""
        return self.slots.get(int(layer))

    def phys_of(self, layer: int) -> np.ndarray | None:
        """Physical slot (E_loc + X numbering) of each logical expert's PRIMARY copy, or None (identity)."""
        return self.phys.get(int(layer))

    @property
    def rows(self) -> int:
        return self.num_experts // self.experts_per_row

    def extra_slots(self, layer: int) -> int:
        return int(self.extra.get(int(layer), 0))

    def slots_per_row(self, layer: int) -> int:
        return self.experts_per_row + self.extra_slots(layer)

    def slot_source(self, layer: int) -> np.ndarray | None:
        """Logical expert stored at each physical slot [rows * slots_per_row] (loader), or None (identity)."""
        x = int(layer)
        return self.source.get(x, self.slots.get(x))

    def copies(self, layer: int) -> tuple:
        """((expert, (phys slots...), (rows...)), ...) of the replicated experts of `layer`, primary copy first, in
        file (= routing priority) order; () without replicas."""
        x = int(layer)
        reps = self.replicas.get(x)
        if not reps:
            return ()
        spr, epr = self.slots_per_row(x), self.experts_per_row
        fill = [0] * self.rows
        extra_slot = {}
        for e, rows in reps:
            for r in rows:
                extra_slot[(e, r)] = r * spr + epr + fill[r]
                fill[r] += 1
        out = []
        for e, rows in reps:
            p = int(self.phys[x][e])
            out.append((int(e), (p,) + tuple(extra_slot[(e, r)] for r in rows), (p // spr,) + tuple(rows)))
        return tuple(out)

    def replicated_layers(self) -> list[int]:
        return sorted(x for x, r in self.replicas.items() if r)

    def summary(self) -> dict:
        return {"path": self.path, "sha256": self.sha256, "num_experts": self.num_experts,
                "experts_per_row": self.experts_per_row, "permuted_layers": sorted(self.slots),
                "replicated_layers": self.replicated_layers(),
                "replica_copies": int(sum(len(rr) for reps in self.replicas.values() for _, rr in reps)),
                "extra_slots": {str(x): int(v) for x, v in sorted(self.extra.items())},
                "replica_policy": self.replica_policy}


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _parse_replicas(raw, slot_expert, *, E: int, epr: int, rows: int, path: str, layer: int) -> tuple:
    """{"<expert>": [extra rows]} -> ((expert, (rows...)), ...) in file order (fail closed)."""
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise PlacementError(f"{path}: layer {layer} replicas must be an object {{expert: [rows]}}")
    row_of = np.empty(E, np.int64)
    row_of[np.asarray(slot_expert, np.int64)] = np.arange(E) // epr
    out = []
    for k, rr in raw.items():
        try:
            e = int(k)
        except ValueError:
            raise PlacementError(f"{path}: layer {layer} replica key {k!r} is not an expert id") from None
        if not 0 <= e < E:
            raise PlacementError(f"{path}: layer {layer} replica expert {e} outside range({E})")
        if (not isinstance(rr, list) or not rr
                or not all(isinstance(r, int) and not isinstance(r, bool) for r in rr)):
            raise PlacementError(f"{path}: layer {layer} expert {e}: replica rows must be a non-empty list of ints")
        if any(not 0 <= r < rows for r in rr):
            raise PlacementError(f"{path}: layer {layer} expert {e}: replica rows {rr} outside range({rows})")
        if len(set(rr)) != len(rr) or int(row_of[e]) in rr:
            raise PlacementError(f"{path}: layer {layer} expert {e}: replica rows {rr} repeat a row or the primary "
                                 f"row {int(row_of[e])} (a second copy on one row balances nothing)")
        out.append((e, tuple(int(r) for r in rr)))
    return tuple(out)


def parse_placement(d: dict, *, path: str = "<dict>", sha256: str = "") -> Placement:
    """Validate the JSON content (fail closed) -> Placement."""
    if not isinstance(d, dict):
        raise PlacementError(f"{path}: placement must be a JSON object")
    schema = d.get("schema", SCHEMA)
    if schema not in (SCHEMA, SCHEMA_V2):
        raise PlacementError(f"{path}: schema {schema!r} not in {(SCHEMA, SCHEMA_V2)!r}")
    try:
        E, epr = int(d["num_experts"]), int(d["experts_per_row"])
    except (KeyError, TypeError, ValueError) as e:
        raise PlacementError(f"{path}: num_experts / experts_per_row missing or not ints ({e})") from None
    if E < 1 or epr < 1 or E % epr:
        raise PlacementError(f"{path}: experts_per_row {epr} must divide num_experts {E}")
    layers = d.get("layers")
    if not isinstance(layers, dict):
        raise PlacementError(f"{path}: 'layers' must be an object {{layer: {{slot_expert: [...]}}}}")
    policy = d.get("replica_policy", "parallel")
    if policy not in REPLICA_POLICIES:
        raise PlacementError(f"{path}: replica_policy {policy!r} not in {REPLICA_POLICIES}")
    rows_n = E // epr
    slots, phys, extra, replicas, source = {}, {}, {}, {}, {}
    for key, ent in layers.items():
        try:
            layer = int(key)
        except ValueError:
            raise PlacementError(f"{path}: layer key {key!r} is not an int") from None
        se = ent.get("slot_expert") if isinstance(ent, dict) else None
        if se is None:
            raise PlacementError(f"{path}: layer {layer} has no slot_expert")
        a = np.asarray(se)
        if a.shape != (E,) or not np.issubdtype(a.dtype, np.integer):
            raise PlacementError(f"{path}: layer {layer} slot_expert must be {E} ints, got {a.dtype}{list(a.shape)}")
        if not np.array_equal(np.sort(a), np.arange(E)):
            raise PlacementError(f"{path}: layer {layer} slot_expert is not a permutation of range({E})")
        reps = _parse_replicas(ent.get("replicas"), a, E=E, epr=epr, rows=rows_n, path=path, layer=layer)
        if reps and schema != SCHEMA_V2:
            raise PlacementError(f"{path}: layer {layer} has replicas, so the file must declare schema "
                                 f"{SCHEMA_V2!r} (a v1 reader would load it without the copies)")
        if np.array_equal(a, np.arange(E)) and not reps:
            continue                                     # identity: production layout, no remap traced
        a = a.astype(np.int32)
        inv = np.empty(E, np.int32)
        if not reps:
            inv[a] = np.arange(E, dtype=np.int32)
            slots[layer], phys[layer] = a, inv
            continue
        x_l = int(np.bincount([r for _, rr in reps for r in rr], minlength=rows_n).max())
        spr = epr + x_l
        src = np.empty(rows_n * spr, np.int32)
        for r in range(rows_n):
            base = a[r * epr:(r + 1) * epr]
            src[r * spr:r * spr + epr] = base
            inv[base] = r * spr + np.arange(epr, dtype=np.int32)
            mine = [e for e, rr in reps for q in rr if q == r]
            src[r * spr + epr:(r + 1) * spr] = mine + [int(base[0])] * (x_l - len(mine))   # filler: never routed
        slots[layer], phys[layer], extra[layer], replicas[layer], source[layer] = a, inv, x_l, reps, src
    return Placement(path=path, sha256=sha256, num_experts=E, experts_per_row=epr, slots=slots, phys=phys,
                     extra=extra, replicas=replicas, source=source, replica_policy=policy)


_CACHE: dict = {}


def load_placement(path: str | Path) -> Placement:
    p = resolve_path(path)
    try:
        st = p.stat()
    except OSError as e:
        raise PlacementError(f"expert_placement {str(path)!r}: {e}") from None
    key = (str(p), st.st_mtime_ns, st.st_size)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    raw = p.read_bytes()
    try:
        d = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise PlacementError(f"expert_placement {str(path)!r}: not JSON ({e})") from None
    pl = parse_placement(d, path=str(path), sha256=hashlib.sha256(raw).hexdigest())
    _CACHE[key] = pl
    return pl


def placement_errors(cfg) -> list[str]:
    """Config.validate hook: [] when no placement is set or it fits the config; else the reasons (fail closed)."""
    path = cfg.runtime.expert_placement
    if not path:
        return []
    try:
        pl = load_placement(path)
    except PlacementError as e:
        return [str(e)]
    m = cfg.model
    errs = []
    if pl.num_experts != m.num_experts:
        errs.append(f"expert_placement: num_experts {pl.num_experts} != model {m.num_experts}")
    if pl.experts_per_row != cfg.experts_per_row:
        errs.append(f"expert_placement: experts_per_row {pl.experts_per_row} != mesh {cfg.runtime.mesh_shape} "
                    f"E_loc {cfg.experts_per_row} (a placement is made for one mesh)")
    bad = [x for x in pl.slots if not (0 <= x < m.num_hidden_layers and m.is_moe(x))]
    if bad:
        errs.append(f"expert_placement: layers {sorted(bad)} are not MoE layers of the model")
    rt = cfg.runtime
    if pl.replicated_layers() and (rt.moe_decode_combine != "route_psum" or rt.moe_decode_scatter_min_lanes > 0):
        errs.append("expert_placement: replicas need the route_psum decode combine in every decode program "
                    f"(moe_decode_combine {rt.moe_decode_combine!r}, moe_decode_scatter_min_lanes "
                    f"{rt.moe_decode_scatter_min_lanes}): the scatter combine loads the copies and never uses them")
    return errs


def get(cfg) -> Placement | None:
    path = cfg.runtime.expert_placement
    return load_placement(path) if path else None


def slot_expert(cfg, layer: int) -> np.ndarray | None:
    """Logical expert at each physical slot of `layer`, or None (production identity layout)."""
    pl = get(cfg)
    return None if pl is None else pl.slot_expert(layer)


def phys_of_expert(cfg, layer: int) -> np.ndarray | None:
    """Physical slot of each logical expert's primary copy of `layer` (int32 [E]), or None (identity: no remap)."""
    pl = get(cfg)
    return None if pl is None else pl.phys_of(layer)


def slots_per_row(cfg, layer: int) -> int:
    """Physical expert slots per expert row of `layer`: E_loc, + X with replicas."""
    pl = get(cfg)
    return cfg.experts_per_row if pl is None else pl.slots_per_row(layer)


def copies(cfg, layer: int) -> tuple:
    """Placement.copies(layer); () without a placement or replicas."""
    pl = get(cfg)
    return () if pl is None else pl.copies(layer)


def replica_policy(cfg) -> str:
    pl = get(cfg)
    return "parallel" if pl is None else pl.replica_policy


def expert_slot_bytes(cfg) -> int:
    """Per-chip HBM bytes of ONE routed-expert slot of one layer (MXFP4 up + down, data + scale; as hbm_report)."""
    H, i_f = cfg.model.hidden_size, cfg.inter_per_chip
    return (H // 8) * i_f * 4 + (H // 128) * i_f * 4 + (i_f // 8) * H * 4 + (i_f // 128) * H * 4


def replica_hbm_bytes(cfg) -> int:
    """Per-chip HBM of the replica slots (Config.hbm_report "expert_replicas"): X extra slots per loaded MoE layer."""
    pl = get(cfg)
    if pl is None or not pl.extra:
        return 0
    m = cfg.model
    n = sum(x for layer, x in pl.extra.items() if layer < cfg.num_layers and m.is_moe(layer))
    return int(n * expert_slot_bytes(cfg))


def identity_slots(num_experts: int) -> list[int]:
    return list(range(int(num_experts)))


def write_placement(path: str | Path, slots_by_layer: dict, *, num_experts: int, experts_per_row: int,
                    mesh=None, replicas_by_layer: dict | None = None, replica_policy: str = "parallel",
                    **meta) -> dict:
    """Write a placement file (validated by parse_placement before writing) -> the JSON dict. Without replicas the
    file is v1, as before; `replicas_by_layer` {layer: {expert: [extra rows]}} (insertion order = routing priority,
    hottest first) makes it v2 (a replicated layer absent from slots_by_layer keeps the identity base)."""
    reps = {int(k): v for k, v in (replicas_by_layer or {}).items() if v}
    layers = {int(k): {"slot_expert": [int(x) for x in v]} for k, v in slots_by_layer.items()}
    for k, rv in reps.items():
        layers.setdefault(k, {"slot_expert": list(range(int(num_experts)))})
        layers[k]["replicas"] = {str(int(e)): [int(r) for r in rr] for e, rr in rv.items()}
    sem = ("layers[<layer>].slot_expert[s] = logical expert stored at physical slot s; row = s // experts_per_row"
           + ("; replicas[e] = extra rows holding a copy of e (ergo_tpu/placement.py)" if reps else ""))
    d = {"schema": SCHEMA_V2 if reps else SCHEMA, "num_experts": int(num_experts),
         "experts_per_row": int(experts_per_row), "mesh": list(mesh) if mesh is not None else None,
         "semantics": sem, **({"replica_policy": replica_policy} if reps else {}), **meta,
         "layers": {str(k): v for k, v in sorted(layers.items())}}
    parse_placement(d, path=str(path))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, indent=None, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    return d


__all__ = ["SCHEMA", "SCHEMA_V2", "REPLICA_POLICIES", "Placement", "PlacementError", "parse_placement",
           "load_placement", "placement_errors", "get", "slot_expert", "phys_of_expert", "slots_per_row", "copies",
           "replica_policy", "expert_slot_bytes", "replica_hbm_bytes", "identity_slots", "write_placement",
           "resolve_path"]
