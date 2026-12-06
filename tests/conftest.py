"""Test configuration (group F): force the CPU backend with 32 fake devices BEFORE jax is imported anywhere,
and expose the Pallas `interpret` flag (always True on CPU)."""
from __future__ import annotations

import os

os.environ["JAX_PLATFORMS"] = "cpu"
_flag = "--xla_force_host_platform_device_count=32"
_xf = os.environ.get("XLA_FLAGS", "")
if "xla_force_host_platform_device_count" not in _xf:
    os.environ["XLA_FLAGS"] = (_xf + " " + _flag).strip()

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def interpret() -> bool:
    return True


@pytest.fixture(scope="session")
def repo_root():
    from pathlib import Path
    return Path(__file__).resolve().parents[1]


# Public release: fixtures/tokenizer/ (tokenizer.json, config.json, chat_template.jinja, ... from the HF model repo) is
# gitignored. Without it, a test that fails or errors because a file under fixtures/tokenizer is missing is reported
# as SKIPPED (with the reason) instead; with the files present nothing changes.
def _tokenizer_dir():
    from pathlib import Path
    return Path(__file__).resolve().parents[1] / "fixtures" / "tokenizer"


_HAVE_TOKENIZER = all((_tokenizer_dir() / f).is_file() for f in ("tokenizer.json", "config.json"))


# the error raised for a missing tokenizer file does not always name the path (the `tokenizers` loader says only
# "No such file or directory"): match the failure report, whose traceback shows the source lines that build it
_TOK_MARKERS = ("fixtures/tokenizer", '"fixtures" / "tokenizer"', "TOKENIZER_DIR", "REAL_CONFIG", "tokenizer.json",
               "chat_template.jinja")
_TOK_FIXTURES = {"tok", "template_src", "raw_tk"}       # tests/serving/conftest.py (they skip on their own too)


def _missing_tokenizer(item, call, rep) -> bool:
    if call.when == "setup" and _TOK_FIXTURES & set(getattr(item, "fixturenames", ())):
        return True
    try:                                       # own long repr with locals: independent of --tb
        text = str(call.excinfo.getrepr(style="long", showlocals=True))
    except Exception:
        text = ""
    text = (text + "\n" + str(rep.longrepr)).replace("\\", "/")
    return any(m in text for m in _TOK_MARKERS)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if not _HAVE_TOKENIZER and rep.failed and call.excinfo is not None and _missing_tokenizer(item, call, rep):
        rep.outcome = "skipped"
        rep.longrepr = (str(item.path), (item.location[1] or 0) + 1,
                        "Skipped: needs fixtures/tokenizer/ (gitignored; copy the tokenizer files from the model repo)")
