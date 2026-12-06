"""ErgoTokenizer over tokenizer.json (no BOS ever), control-string sanitizing, spm CONTROL+UNKNOWN special ids parsed
from tokenizer.model, incremental detokenizer (group G).

Encoding rules (MODULES G, vLLM `split_special_tokens` / `sanitize_control_tokens: true`):
- text never encodes to a *special* id: the strings ``<ctrl1>``, ``<eos>``, ... in user text become ordinary pieces
  (``tokenizers`` ``encode_special_tokens = True``). Non-special added tokens (SentencePiece USER_DEFINED pieces: runs
  of ``\\n``/``\\t``/spaces, ``<mask>``, ``<start_of_turn>``, ...) are still matched, exactly like SentencePiece does.
- no BOS / EOS is ever added.
- control ids are inserted directly by ``serving.chat`` (never produced by encoding a string).

`special_ids` = SentencePiece CONTROL + UNKNOWN pieces read from ``tokenizer.model`` with a minimal protobuf reader
(no ``sentencepiece`` dependency) and cross-checked against the ``special`` added tokens of ``tokenizer.json``.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from ergo_tpu.config import CTRL

# SentencePiece piece types (sentencepiece_model.proto, ModelProto.SentencePiece.Type).
SPM_NORMAL, SPM_UNKNOWN, SPM_CONTROL, SPM_USER_DEFINED, SPM_UNUSED, SPM_BYTE = 1, 2, 3, 4, 5, 6

CONTROL_PIECES = {
    "pad": "<pad>", "eos": "<eos>", "bos": "<bos>", "unk": "<unk>",
    "ctrl0": "<ctrl0>", "ctrl1": "<ctrl1>", "ctrl2": "<ctrl2>", "ctrl3": "<ctrl3>", "ctrl4": "<ctrl4>",
    "ctrl100": "<ctrl100>",
}


# ---------------------------------------------------------------------------------------------------------------
# minimal protobuf reader for sentencepiece ModelProto (only `repeated SentencePiece pieces = 1`)
# ---------------------------------------------------------------------------------------------------------------
def _varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = result = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7
        if shift > 63:
            raise ValueError("malformed varint in tokenizer.model")


def _skip(buf: bytes, i: int, wire: int) -> int:
    if wire == 0:
        return _varint(buf, i)[1]
    if wire == 1:
        return i + 8
    if wire == 2:
        n, i = _varint(buf, i)
        return i + n
    if wire == 5:
        return i + 4
    raise ValueError(f"unsupported protobuf wire type {wire} in tokenizer.model")


def read_spm_pieces(path) -> list[tuple[str, int]]:
    """-> [(piece, type)] in id order from a SentencePiece ``tokenizer.model`` (ModelProto)."""
    buf = Path(path).read_bytes()
    pieces: list[tuple[str, int]] = []
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        field, wire = key >> 3, key & 7
        if field == 1 and wire == 2:
            ln, i = _varint(buf, i)
            end = i + ln
            piece, ptype = "", SPM_NORMAL
            j = i
            while j < end:
                k, j = _varint(buf, j)
                f, w = k >> 3, k & 7
                if f == 1 and w == 2:
                    sl, j = _varint(buf, j)
                    piece = buf[j:j + sl].decode("utf-8")
                    j += sl
                elif f == 3 and w == 0:
                    ptype, j = _varint(buf, j)
                else:
                    j = _skip(buf, j, w)
            pieces.append((piece, ptype))
            i = end
        else:
            i = _skip(buf, i, wire)
    if not pieces:
        raise ValueError(f"no pieces found in {path}")
    return pieces


# ---------------------------------------------------------------------------------------------------------------
class ErgoTokenizer:
    """Thin wrapper over a ``tokenizers.Tokenizer`` with Ergo's encoding rules (see module docstring)."""

    def __init__(self, tk, *, spm_pieces: list[tuple[str, int]] | None = None) -> None:
        self._tk = tk
        # Never split out special added tokens from text (control strings in text -> ordinary pieces).
        self._tk.encode_special_tokens = True
        self.vocab_size = int(tk.get_vocab_size(with_added_tokens=True))
        added = tk.get_added_tokens_decoder()
        json_special = frozenset(int(i) for i, a in added.items() if a.special)
        if spm_pieces is not None:
            if len(spm_pieces) != self.vocab_size:
                raise ValueError(f"tokenizer.model has {len(spm_pieces)} pieces, tokenizer.json {self.vocab_size}")
            spm_special = frozenset(i for i, (_, t) in enumerate(spm_pieces) if t in (SPM_CONTROL, SPM_UNKNOWN))
            if spm_special != json_special:
                raise ValueError("spm CONTROL+UNKNOWN pieces differ from tokenizer.json special added tokens: "
                                 f"only spm {sorted(spm_special - json_special)[:16]}, "
                                 f"only json {sorted(json_special - spm_special)[:16]}")
            self._special = spm_special
            self.special_source = "tokenizer.model"
        else:
            self._special = json_special
            self.special_source = "tokenizer.json"
        self.control_ids: dict[str, int] = {}
        for name, piece in CONTROL_PIECES.items():
            tid = tk.token_to_id(piece)
            if tid is None or tid not in self._special:
                raise ValueError(f"tokenizer is missing special piece {piece}")
            self.control_ids[name] = int(tid)
        for name, tid in self.control_ids.items():
            if name in CTRL and CTRL[name] != tid:
                raise ValueError(f"control id mismatch for {name}: tokenizer {tid}, config.CTRL {CTRL[name]}")
        self.stop_ids = (self.control_ids["eos"], self.control_ids["ctrl100"])
        self._special_text = {i: tk.id_to_token(i) for i in self._special}
        # regex over special piece strings, longest first (used only by encode(..., allow_special=True))
        alts = sorted(self._special_text.values(), key=len, reverse=True)
        self._special_re = re.compile("|".join(re.escape(a) for a in alts))
        self._special_by_text = {v: k for k, v in self._special_text.items()}

    # ---- construction -------------------------------------------------------------------------------------------
    @classmethod
    def from_dir(cls, path) -> "ErgoTokenizer":
        from tokenizers import Tokenizer

        path = Path(path)
        tk = Tokenizer.from_file(str(path / "tokenizer.json"))
        spm = path / "tokenizer.model"
        pieces = read_spm_pieces(spm) if spm.exists() else None
        return cls(tk, spm_pieces=pieces)

    # ---- encode / decode ----------------------------------------------------------------------------------------
    def encode(self, text: str, *, allow_special: bool = False) -> list[int]:
        """Text -> ids, no BOS. Control strings in ``text`` stay ordinary text unless ``allow_special`` (raw
        prompts written by a trusted operator, e.g. ``/v1/completions`` with ``parse_special``)."""
        if not text:
            return []
        if not allow_special:
            return list(self._tk.encode(text, add_special_tokens=False).ids)
        out: list[int] = []
        pos = 0
        for m in self._special_re.finditer(text):
            if m.start() > pos:
                out += self._tk.encode(text[pos:m.start()], add_special_tokens=False).ids
            out.append(self._special_by_text[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out += self._tk.encode(text[pos:], add_special_tokens=False).ids
        return out

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> str:
        """Ids -> text. Special ids render as their piece text (``<ctrl1>``) unless ``skip_special``. Ids outside the
        tokenizer vocabulary (padded model vocab) are dropped."""
        ids = [int(i) for i in ids if 0 <= int(i) < self.vocab_size]
        if skip_special:
            ids = [i for i in ids if i not in self._special]
        return self._tk.decode(ids, skip_special_tokens=False)

    def id_to_piece(self, i: int) -> str | None:
        return self._tk.id_to_token(int(i))

    def piece_to_id(self, piece: str) -> int | None:
        return self._tk.token_to_id(piece)

    # ---- special ids --------------------------------------------------------------------------------------------
    @property
    def special_ids(self) -> frozenset[int]:
        return self._special

    def is_special(self, i: int) -> bool:
        return int(i) in self._special

    def sampler_special_mask(self, vocab_size: int):
        """np.ndarray[bool] [V]: special ids minus ctrl2 (strict thinking: the only special id sampleable while
        thinking). Ids >= the tokenizer vocabulary (padded model vocab) are masked too (LESSONS 21)."""
        mask = np.zeros(int(vocab_size), dtype=bool)
        ids = np.fromiter((i for i in self._special if i < vocab_size), dtype=np.int64)
        mask[ids] = True
        c2 = self.control_ids["ctrl2"]
        if c2 < vocab_size:
            mask[c2] = False
        if vocab_size > self.vocab_size:
            mask[self.vocab_size:] = True
        return mask


class DetokenizeStream:
    """Incremental detokenizer: ``push(ids)`` returns the newly completed text. Text is held back while the tail ends
    in an incomplete UTF-8 byte-fallback sequence (decodes to U+FFFD); ``flush()`` releases whatever remains.

    Uses the prefix/read-offset scheme (decode a short window and diff), so it is exact for any decoder."""

    def __init__(self, tokenizer: ErgoTokenizer, *, skip_special: bool = False) -> None:
        self._tok = tokenizer
        self._skip = skip_special
        self._ids: list[int] = []
        self._prefix = 0
        self._read = 0

    def push(self, ids: Sequence[int] | int) -> str:
        if isinstance(ids, (int, np.integer)):
            ids = [int(ids)]
        self._ids.extend(int(i) for i in ids)
        if self._read == len(self._ids):
            return ""
        prefix_text = self._tok.decode(self._ids[self._prefix:self._read], self._skip)
        new_text = self._tok.decode(self._ids[self._prefix:], self._skip)
        if len(new_text) > len(prefix_text) and not new_text.endswith("�"):
            delta = new_text[len(prefix_text):]
            self._prefix = self._read
            self._read = len(self._ids)
            return delta
        return ""

    def flush(self) -> str:
        if self._read == len(self._ids):
            return ""
        prefix_text = self._tok.decode(self._ids[self._prefix:self._read], self._skip)
        new_text = self._tok.decode(self._ids[self._prefix:], self._skip)
        self._prefix = self._read = len(self._ids)
        return new_text[len(prefix_text):]
