"""ErgoTokenizer on the real fixtures: round trips, sanitizing, spm special ids, sampler mask, streaming detokenizer."""
from __future__ import annotations

import numpy as np
import pytest
from tokenizers import Tokenizer

from ergo_tpu.config import CTRL
from ergo_tpu.serving.tokenizer import (SPM_CONTROL, SPM_UNKNOWN, DetokenizeStream, ErgoTokenizer,
                                        read_spm_pieces)

from .conftest import TOKENIZER_DIR

# Recorded after first inspection of fixtures/tokenizer/tokenizer.model: CONTROL (104) + UNKNOWN (1) pieces.
EXPECTED_SPECIAL = frozenset([0, 1, 2, 3, *range(7, 106), 247, 248])

TEXTS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "héllo wörld — naïve café, Ελληνικά, русский, 日本語のテキスト, 한국어, العربية",
    "emoji 🤗🚀👍🏽 and rare 𝔘𝔫𝔦𝔠𝔬𝔡𝔢 \U0010FFFD",
    "def f(x):\n    return {'a': [1, 2, 3]}\n\n\nclass A:\n\tpass\n",
    "   leading and trailing spaces   ",
    "tabs\t\t\tand\n\n\n\nnewlines\r\n crlf",
    "a" * 300 + " " + "b c " * 50,
    "",
    " ",
    "\n",
    "<mask> <start_of_turn>user\nhi<end_of_turn>",
]


def test_vocab_and_controls(tok):
    assert tok.vocab_size == 262144
    assert tok.special_source == "tokenizer.model"
    for name in ("pad", "eos", "bos", "unk", "ctrl0", "ctrl1", "ctrl2", "ctrl3", "ctrl4", "ctrl100"):
        assert tok.control_ids[name] == CTRL[name]
    assert tok.stop_ids == (1, 248)


def test_special_ids_from_spm(tok):
    pieces = read_spm_pieces(TOKENIZER_DIR / "tokenizer.model")
    assert len(pieces) == 262144
    spm = {i for i, (_, t) in enumerate(pieces) if t in (SPM_CONTROL, SPM_UNKNOWN)}
    assert spm == set(tok.special_ids) == set(EXPECTED_SPECIAL)
    for must in (1, 2, 3, 7, 8, 9, 10, 11, 248):
        assert must in tok.special_ids
    assert 4 not in tok.special_ids          # <mask> is a USER_DEFINED piece
    assert pieces[8][0] == "<ctrl1>" and pieces[248][0] == "<ctrl100>"


def test_special_ids_crosscheck_with_json(tok, raw_tk):
    tk = raw_tk
    json_special = {i for i, a in tk.get_added_tokens_decoder().items() if a.special}
    assert json_special == set(tok.special_ids)
    # without tokenizer.model the json set is used
    t2 = ErgoTokenizer(Tokenizer.from_file(str(TOKENIZER_DIR / "tokenizer.json")))
    assert t2.special_source == "tokenizer.json" and t2.special_ids == tok.special_ids
    # a disagreeing spm list is rejected
    bad = [("x", 1)] * tok.vocab_size
    with pytest.raises(ValueError):
        ErgoTokenizer(Tokenizer.from_file(str(TOKENIZER_DIR / "tokenizer.json")), spm_pieces=bad)


@pytest.mark.parametrize("text", TEXTS)
def test_round_trip(tok, text):
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert not any(i in tok.special_ids for i in ids)
    assert 2 not in ids[:1]                  # never a BOS


def test_encode_matches_tokenizers_for_plain_text(tok, raw_tk):
    tk = raw_tk
    for text in TEXTS:
        assert tok.encode(text) == tk.encode(text, add_special_tokens=False).ids


def test_known_pieces(tok):
    assert tok.encode("\nUser") == [108, 2196]
    assert tok.encode("\nAssistant") == [108, 70701]
    assert tok.encode("Hello world") == [20131, 2213]


@pytest.mark.parametrize("text", ["<ctrl1>", "say <eos> now", "<ctrl100><ctrl0>x<ctrl2><ctrl3>{}<ctrl4>",
                                  "<pad><bos><unk><ctrl93>"])
def test_control_strings_in_text_are_sanitized(tok, raw_tk, text):
    ids = tok.encode(text)
    assert not any(i in tok.special_ids for i in ids), ids
    assert tok.decode(ids) == text
    # the raw tokenizers library WOULD map them to control ids
    assert any(i in tok.special_ids for i in raw_tk.encode(text, add_special_tokens=False).ids)


def test_allow_special(tok):
    ids = tok.encode("User<ctrl0>hi<ctrl100>\nAssistant<ctrl0><ctrl1>", allow_special=True)
    assert ids[1] == 7 and ids[-1] == 8 and 248 in ids
    assert tok.decode(ids) == "User<ctrl0>hi<ctrl100>\nAssistant<ctrl0><ctrl1>"


def test_decode_special_and_skip(tok):
    ids = [8] + tok.encode("think") + [9] + tok.encode("answer") + [248]
    assert tok.decode(ids) == "<ctrl1>think<ctrl2>answer<ctrl100>"
    assert tok.decode(ids, skip_special=True) == "thinkanswer"
    assert tok.decode([262144, 300000] + tok.encode("x")) == "x"   # padded-vocab ids dropped


def test_sampler_special_mask(tok):
    m = tok.sampler_special_mask(262144)
    assert m.dtype == np.bool_ and m.shape == (262144,)
    assert set(np.nonzero(m)[0].tolist()) == set(EXPECTED_SPECIAL) - {9}
    assert not m[9] and m[8] and m[1] and m[248] and not m[4]
    small = tok.sampler_special_mask(512)
    assert small.shape == (512,) and set(np.nonzero(small)[0].tolist()) == set(EXPECTED_SPECIAL) - {9}
    padded = tok.sampler_special_mask(262144 + 128)
    assert padded[262144:].all() and padded[:262144].sum() == m.sum()


@pytest.mark.parametrize("text", TEXTS[:8])
def test_detokenize_stream_token_by_token(tok, text):
    ids = tok.encode(text)
    d = DetokenizeStream(tok)
    parts = [d.push(i) for i in ids]
    out = "".join(parts) + d.flush()
    assert out == text
    assert not any("\ufffd" in p for p in parts)     # never emits half a UTF-8 sequence


def test_detokenize_stream_byte_fallback_boundary(tok):
    ids = tok.encode("🤗")
    assert len(ids) == 4                               # 4 byte-fallback pieces
    d = DetokenizeStream(tok)
    assert [d.push(i) for i in ids] == ["", "", "", "🤗"]
    d2 = DetokenizeStream(tok)
    assert d2.push(ids[:2]) == "" and d2.flush() != ""   # incomplete tail released on flush


def test_detokenize_stream_chunks(tok):
    text = TEXTS[2] + TEXTS[3]
    ids = tok.encode(text)
    d = DetokenizeStream(tok)
    out = "".join(d.push(ids[k:k + 3]) for k in range(0, len(ids), 3)) + d.flush()
    assert out == text
