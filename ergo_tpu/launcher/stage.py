"""git archive -> /dev/shm/ergo/src/<sha12> on every host, sha256-checked (group F, DESIGN §8).

The bundle is `git archive --format=tar <sha>` of a pinned commit (clean tree required unless `allow_dirty`; with
`allow_dirty` the tracked working-tree changes are archived through `git stash create`, untracked files are not).
It is piped over ssh stdin to every host, digest-checked there, extracted to `<root>/src/<sha12>/` with a `REV` file,
and `<root>/src/current` is pointed at it. Re-staging the same sha is a no-op on the host (REV matches).
"""
from __future__ import annotations

import hashlib
import io
import subprocess
import tarfile
from pathlib import Path

from ergo_tpu.launcher.hosts import RemoteResult, run_all

ROOT = "/dev/shm/ergo"


class StageError(RuntimeError):
    pass


def _git(args: list[str], repo: Path | None) -> bytes:
    p = subprocess.run(["git", *args], cwd=repo, capture_output=True)
    if p.returncode != 0:
        raise StageError(f"git {' '.join(args)} failed: {p.stderr.decode(errors='replace').strip()}")
    return p.stdout


def resolve_commit(commit: str = "HEAD", *, allow_dirty: bool = False, repo: Path | None = None) -> tuple[str, bool]:
    """-> (full sha to archive, dirty flag). Dirty = any tracked change or untracked file."""
    sha = _git(["rev-parse", "--verify", f"{commit}^{{commit}}"], repo).decode().strip()
    dirty = bool(_git(["status", "--porcelain", "--untracked-files=normal"], repo).strip())
    if dirty and not allow_dirty:
        raise StageError("working tree is dirty (tracked changes or untracked files); commit, or pass --allow-dirty")
    if dirty and commit == "HEAD":
        st = _git(["stash", "create"], repo).decode().strip()
        if st:
            sha = st
    return sha, dirty


def tree_blob_sha(sha: str, path: str, *, repo: Path | None = None) -> str | None:
    """git blob sha of `path` in the tree that gets archived (None when the file is not in it, e.g. untracked:
    `git stash create` does not carry untracked files)."""
    p = subprocess.run(["git", "rev-parse", "--verify", "-q", f"{sha}:{path}"], cwd=repo, capture_output=True)
    return p.stdout.decode().strip() or None if p.returncode == 0 else None


def archive(sha: str, *, repo: Path | None = None) -> bytes:
    return _git(["archive", "--format=tar", sha], repo)


def stage_command(sha: str, digest: str, *, root: str = ROOT) -> str:
    """Remote shell: read the tar from stdin, check sha256, extract to <root>/src/<sha12>, write REV, link current."""
    s12 = sha[:12]
    return (
        f"set -eu; R={root}; d=$R/src/{s12}; "
        f"mkdir -p $R/src $R/tmp; "
        f"if [ -f $d/REV ] && [ \"$(cat $d/REV)\" = {sha} ]; then cat > /dev/null; "
        f"else f=$R/tmp/src-{s12}.$$.tar; cat > $f; "
        f"echo \"{digest}  $f\" | sha256sum -c --quiet -; "
        f"rm -rf $d.partial; mkdir -p $d.partial; tar -xf $f -C $d.partial; echo {sha} > $d.partial/REV; "
        f"rm -rf $d; mv $d.partial $d; rm -f $f; fi; "
        f"ln -sfn {s12} $R/src/current; echo STAGED {s12} $(cat $d/REV)"
    )


def stage(hosts, commit: str, *, allow_dirty: bool = False, dry_run: bool = False, runner=None,
          repo: Path | None = None, root: str = ROOT, out=print) -> str:
    """Stage `commit` on all hosts; returns the full sha staged. Raises StageError if any host fails."""
    sha, dirty = resolve_commit(commit, allow_dirty=allow_dirty, repo=repo)
    tar = archive(sha, repo=repo)
    digest = hashlib.sha256(tar).hexdigest()
    cmd = stage_command(sha, digest, root=root)
    out(f"stage {sha[:12]} ({len(tar)} B, sha256 {digest[:16]}..., dirty={dirty}) -> {len(hosts)} hosts")
    if dry_run:
        from ergo_tpu.launcher.hosts import remote_command
        for h in hosts:
            out(f"  [rank {h.rank}] {' '.join(remote_command(h, cmd)[:-1])} '<stage command>' < bundle.tar")
        out(f"  stage command: {cmd}")
        return sha
    res: list[RemoteResult] = run_all(hosts, lambda h: cmd, input_for=lambda h: tar, runner=runner)
    bad = [r for r in res if not r.ok or f"STAGED {sha[:12]} {sha}" not in r.stdout]
    for r in res:
        out(f"  [rank {r.host.rank}] rc={r.returncode} {r.stdout.strip()[-120:]} {r.stderr.strip()[-200:]}")
    if bad:
        raise StageError(f"staging failed on ranks {[r.host.rank for r in bad]}")
    return sha


# ---------------------------------------------------------------------------------------------------------------------
# tokenizer (not in the git archive: fixtures/tokenizer is gitignored; only rank 0 loads it)

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
                   "config.json", "tokenizer.model")
TOKENIZER_REQUIRED = ("tokenizer.json", "tokenizer_config.json")


def tokenizer_bundle(local_dir: Path) -> tuple[bytes, str]:
    """Deterministic tar of the tokenizer files present in `local_dir` -> (bytes, sha256)."""
    d = Path(local_dir)
    missing = [f for f in TOKENIZER_REQUIRED if not (d / f).is_file()]
    if missing:
        raise StageError(f"tokenizer dir {d} lacks {missing}")
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for name in TOKENIZER_FILES:
            f = d / name
            if not f.is_file():
                continue
            data = f.read_bytes()
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            tf.addfile(ti, io.BytesIO(data))
    blob = bio.getvalue()
    return blob, hashlib.sha256(blob).hexdigest()


def tokenizer_stage_command(digest: str, *, root: str = ROOT) -> str:
    """Remote shell: tar on stdin -> <root>/tokenizer/<digest12>/ (sha256-checked, idempotent), link `current`."""
    d12 = digest[:12]
    return (
        f"set -eu; R={root}/tokenizer; d=$R/{d12}; mkdir -p $R {root}/tmp; "
        f"if [ -f $d/DIGEST ] && [ \"$(cat $d/DIGEST)\" = {digest} ] && [ -f $d/tokenizer.json ]; then cat > /dev/null; "
        f"else f={root}/tmp/tok-{d12}.$$.tar; cat > $f; "
        f"echo \"{digest}  $f\" | sha256sum -c --quiet -; "
        f"rm -rf $d.partial; mkdir -p $d.partial; tar -xf $f -C $d.partial; echo {digest} > $d.partial/DIGEST; "
        f"rm -rf $d; mv $d.partial $d; rm -f $f; fi; "
        f"ln -sfn {d12} $R/current; echo TOKENIZER_STAGED {d12}"
    )


def stage_tokenizer(hosts, local_dir: Path, *, ranks=(0,), dry_run: bool = False, runner=None, root: str = ROOT,
                    out=print) -> str:
    """Ship the tokenizer files to the hosts with rank in `ranks` (default rank 0 only). Returns the remote dir
    `<root>/tokenizer/<digest12>` (pin it in run.json; `current` may move on a later stage)."""
    blob, digest = tokenizer_bundle(local_dir)
    cmd = tokenizer_stage_command(digest, root=root)
    targets = [h for h in hosts if h.rank in set(ranks)]
    remote = f"{root}/tokenizer/{digest[:12]}"
    out(f"stage tokenizer {digest[:12]} ({len(blob)} B) -> ranks {[h.rank for h in targets]}: {remote}")
    if dry_run:
        out(f"  tokenizer stage command: {cmd}")
        return remote
    res: list[RemoteResult] = run_all(targets, lambda h: cmd, input_for=lambda h: blob, runner=runner)
    bad = [r for r in res if not r.ok or f"TOKENIZER_STAGED {digest[:12]}" not in r.stdout]
    if bad:
        raise StageError(f"tokenizer staging failed on ranks {[r.host.rank for r in bad]}: "
                         f"{[r.stderr.strip()[-200:] for r in bad]}")
    return remote
