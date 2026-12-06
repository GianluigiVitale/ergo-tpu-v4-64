"""Host list: ssh aliases (your-tpu-w0..w7) or gcloud --worker=N (group F, DESIGN §8). Rank = worker number.

Specs:
  "ssh:your-tpu-w0,your-tpu-w1,..."     explicit aliases, rank = position
  "ssh:your-tpu-w{0..7}"              brace range shorthand
  "gcloud:<tpu>:<zone>[:<n>]"       `gcloud compute tpus tpu-vm ssh <tpu> --zone <zone> --worker=N` for N < n (default 8)

On Windows the Cloud SDK ships gcloud only as gcloud.cmd / gcloud.ps1, which CreateProcess cannot run, and running it
through cmd.exe would re-interpret the &&, |, > and % characters of the remote commands. `gcloud_argv()` therefore runs
the SDK's own entry point `<sdk>/lib/gcloud.py` with its Python (CLOUDSDK_PYTHON, else the bundled python) directly:
no shell in between.
"""
from __future__ import annotations

import dataclasses
import os
import re
import shutil
import sys
from pathlib import Path

DEFAULT_HOSTS = "ssh:" + ",".join(f"your-tpu-w{i}" for i in range(8))
SSH_OPTS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30")


@dataclasses.dataclass(frozen=True)
class Host:
    rank: int
    kind: str             # "ssh" | "gcloud"
    target: str           # alias, or "<tpu>:<zone>"


def _expand(item: str) -> list[str]:
    m = re.fullmatch(r"(.*)\{(\d+)\.\.(\d+)\}(.*)", item)
    if not m:
        return [item]
    pre, a, b, post = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    return [f"{pre}{i}{post}" for i in range(a, b + 1)]


def parse_hosts(spec: str | None = None) -> list[Host]:
    """"ssh:your-tpu-w0,...,your-tpu-w7" | "gcloud:YOUR_TPU_NAME:YOUR_ZONE"."""
    spec = spec or DEFAULT_HOSTS
    kind, _, rest = spec.partition(":")
    if kind == "ssh":
        names: list[str] = []
        for it in rest.split(","):
            it = it.strip()
            if it:
                names.extend(_expand(it))
        if not names:
            raise ValueError(f"no hosts in {spec!r}")
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate hosts in {spec!r}")
        for n in names:
            if not re.fullmatch(r"[A-Za-z0-9_.@\-]+", n):
                raise ValueError(f"bad ssh alias {n!r}")
        return [Host(i, "ssh", n) for i, n in enumerate(names)]
    if kind == "gcloud":
        parts = rest.split(":")
        if len(parts) not in (2, 3) or not all(parts[:2]):
            raise ValueError(f"gcloud spec must be gcloud:<tpu>:<zone>[:<workers>], got {spec!r}")
        n = int(parts[2]) if len(parts) == 3 else 8
        return [Host(i, "gcloud", f"{parts[0]}:{parts[1]}") for i in range(n)]
    raise ValueError(f"unknown host spec kind {kind!r} (ssh: or gcloud:)")


class GcloudNotFound(RuntimeError):
    pass


def gcloud_argv(*, platform: str | None = None, which=shutil.which, environ=None) -> list[str]:
    """argv prefix that runs gcloud without a shell: ["gcloud"] on POSIX; [python, <sdk>/lib/gcloud.py] on Windows."""
    platform = platform or sys.platform
    environ = os.environ if environ is None else environ
    if not platform.startswith("win"):
        return ["gcloud"]
    g = which("gcloud")
    if not g:
        raise GcloudNotFound("gcloud not found on PATH (install the Cloud SDK, or use --hosts ssh:...)")
    sdk = Path(g).resolve().parent.parent
    entry = sdk / "lib" / "gcloud.py"
    if not entry.is_file():
        raise GcloudNotFound(f"gcloud entry point {entry} not found (gcloud.cmd cannot be run without cmd.exe; "
                             "use --hosts ssh:...)")
    py = environ.get("CLOUDSDK_PYTHON")
    if not py:
        bundled = sdk / "platform" / "bundledpython" / "python.exe"
        py = str(bundled) if bundled.is_file() else (which("python") or which("python3"))
    if not py:
        raise GcloudNotFound("no Python for the Cloud SDK (set CLOUDSDK_PYTHON)")
    return [py, str(entry)]


def remote_command(host: Host, command: str) -> list[str]:
    """argv that runs the shell `command` on `host` (stdin is forwarded)."""
    if host.kind == "ssh":
        return ["ssh", *SSH_OPTS, host.target, command]
    if host.kind == "gcloud":
        tpu, zone = host.target.split(":", 1)
        return [*gcloud_argv(), "compute", "tpus", "tpu-vm", "ssh", tpu, "--zone", zone, f"--worker={host.rank}",
                "--command", command, "--", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30"]
    raise ValueError(host.kind)


def describe(hosts: list[Host]) -> str:
    return ", ".join(f"rank{h.rank}={h.target if h.kind == 'ssh' else h.target + '#' + str(h.rank)}" for h in hosts)


@dataclasses.dataclass
class RemoteResult:
    host: Host
    argv: list[str]
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def run_all(hosts: list[Host], command_for, *, input_for=None, timeout: float = 600.0, runner=None,
            max_workers: int = 8) -> list[RemoteResult]:
    """Fan out `command_for(host) -> shell command` over the hosts (ThreadPoolExecutor(8)). `input_for(host) -> bytes`
    feeds stdin. `runner(argv, input, timeout) -> (returncode, stdout, stderr)` is injectable (tests never ssh)."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    def default_runner(argv, data, tmo):
        p = subprocess.run(argv, input=data, capture_output=True, timeout=tmo)
        return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")

    run = runner or default_runner

    def one(h: Host) -> RemoteResult:
        argv = remote_command(h, command_for(h))
        data = input_for(h) if input_for is not None else None
        try:
            rc, out, err = run(argv, data, timeout)
        except Exception as e:  # timeout, missing ssh, ...
            rc, out, err = None, "", repr(e)
        return RemoteResult(h, argv, rc, out, err)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(one, hosts))
