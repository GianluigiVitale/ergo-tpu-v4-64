"""In-memory / directory-backed fake of the google-cloud-storage surface GcsSource uses (group E tests):
client.bucket(name) -> bucket.get_blob(name) / bucket.blob(name, generation=g) -> blob.download_as_bytes(start, end,
raw_download, checksum). Injected transient failures, generation bumps, and call accounting (no listing API exists,
so any accidental listing would raise AttributeError)."""
from __future__ import annotations

import threading
import time
from pathlib import Path


class NotFound(Exception):
    pass


class FakeBlob:
    def __init__(self, store, name, generation=None):
        self.store, self.name, self._gen = store, name, generation

    @property
    def size(self):
        return len(self.store.objects[self.name][1])

    @property
    def generation(self):
        return self.store.objects[self.name][0]

    @property
    def crc32c(self):
        return "fake=="

    def download_as_bytes(self, start=None, end=None, raw_download=False, checksum="md5"):
        st = self.store
        with st.lock:
            st.calls += 1
            st.active += 1
            st.max_active = max(st.max_active, st.active)
            fail = st.fail_every and st.calls % st.fail_every == 0
        try:
            if st.started_file:                           # tests: "a read is in progress" marker (reader processes)
                Path(st.started_file).write_text("1", encoding="utf-8")
            time.sleep(self.store.latency_s)              # network latency: lets the reader threads overlap
            if fail:
                with st.lock:
                    st.failures += 1
                raise ConnectionError("injected transient failure")
            if self.name not in st.objects:
                raise NotFound(self.name)
            gen, data = st.objects[self.name]
            if self._gen is not None and self._gen != gen:
                raise NotFound(f"{self.name}#{self._gen}")
            assert raw_download and start is not None and end is not None, "loader must do raw ranged reads"
            out = data[start:end + 1]
            if st.short_once and not st._shorted:
                st._shorted = True
                return out[:-1]
            return out
        finally:
            with st.lock:
                st.active -= 1


class FakeBucket:
    def __init__(self, store, name):
        self.store, self.name = store, name

    def get_blob(self, name):
        with self.store.lock:
            self.store.meta_calls += 1
        if name not in self.store.objects:
            return None
        return FakeBlob(self.store, name)

    def blob(self, name, generation=None):
        return FakeBlob(self.store, name, generation)


class FakeClient:
    def __init__(self, store):
        self.store = store

    def bucket(self, name):
        self.store.buckets.add(name)
        return FakeBucket(self.store, name)


class FakeStore:
    def __init__(self, root: Path, prefix: str, *, fail_every: int = 0, short_once: bool = False):
        self.objects: dict[str, tuple[int, bytes]] = {}
        for p in Path(root).iterdir():
            if p.is_file():
                self.objects[prefix + p.name] = (1000, p.read_bytes())
        self.lock = threading.Lock()
        self.calls = self.failures = self.meta_calls = self.active = self.max_active = 0
        self.fail_every = fail_every
        self.latency_s = 0.001
        self.started_file: str | None = None
        self.short_once, self._shorted = short_once, False
        self.buckets: set[str] = set()

    def bump(self, name: str) -> None:
        gen, data = self.objects[name]
        self.objects[name] = (gen + 1, data)


def proc_client(root: str, prefix: str, fail_every: int = 0, generation: int = 1000,
                latency_s: float = 0.001, started_file: str | None = None) -> FakeClient:
    """Client factory for a reader PROCESS (loader.read_procs): every worker builds its own store over `root`;
    `generation` != 1000 simulates an object replaced after the parent pinned it."""
    store = FakeStore(Path(root), prefix, fail_every=fail_every)
    store.latency_s = float(latency_s)
    store.started_file = started_file
    for k, (_, data) in list(store.objects.items()):
        store.objects[k] = (int(generation), data)
    return FakeClient(store)
