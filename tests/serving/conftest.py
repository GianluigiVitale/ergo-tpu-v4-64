"""Shared fixtures for group G tests: the real Ergo tokenizer from fixtures/tokenizer (loaded once)."""
from __future__ import annotations

from pathlib import Path

import pytest

TOKENIZER_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "tokenizer"


def _need(name: str) -> Path:
    """Public release: fixtures/tokenizer/ is gitignored; skip (not error) when a file is absent."""
    f = TOKENIZER_DIR / name
    if not f.is_file():
        pytest.skip(f"needs fixtures/tokenizer/{name} (gitignored; copy the tokenizer files from the model repo)")
    return f


@pytest.fixture(scope="session")
def tok():
    from ergo_tpu.serving.tokenizer import ErgoTokenizer
    _need("tokenizer.json")
    return ErgoTokenizer.from_dir(TOKENIZER_DIR)


@pytest.fixture(scope="session")
def template_src() -> str:
    return _need("chat_template.jinja").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def raw_tk():
    """The plain ``tokenizers`` object (no sanitizing), for comparisons."""
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(_need("tokenizer.json")))
