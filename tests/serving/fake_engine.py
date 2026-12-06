"""FakeEngine implementing runtime.engine_api.EngineClient with scripted token streams (group G tests; F's
integration test may reuse it)."""
from __future__ import annotations

import queue
import threading
import time
from typing import Callable, Iterator, Sequence

from ergo_tpu.runtime.engine_api import GenerationRequest, TokenEvent

STOP_IDS = (1, 248)


class FakeHandle:
    def __init__(self, engine: "FakeEngine", request: GenerationRequest, chunks: list[tuple[int, ...]],
                 delay: float, finish_reason: str | None, error: str | None) -> None:
        self.engine = engine
        self.request = request
        self.chunks = chunks
        self.delay = delay
        self.finish_reason = finish_reason
        self.error = error
        self.cancelled = threading.Event()
        self.finished = threading.Event()
        self.emitted: list[int] = []

    def cancel(self) -> None:
        self.cancelled.set()

    def events(self) -> Iterator[TokenEvent]:
        rid = self.request.request_id
        n_prompt = len(self.request.prompt_ids)
        try:
            for k, chunk in enumerate(self.chunks):
                if self.delay:
                    # wait, but wake immediately on cancel
                    self.cancelled.wait(self.delay)
                if self.cancelled.is_set():
                    yield TokenEvent(rid, (), True, "cancelled", n_prompt, len(self.emitted))
                    return
                chunk = tuple(chunk)
                stop_at = next((i for i, t in enumerate(chunk) if t in STOP_IDS), None)
                if stop_at is not None:
                    chunk = chunk[:stop_at + 1]
                if len(self.emitted) + len(chunk) >= self.request.max_new_tokens:
                    chunk = chunk[:self.request.max_new_tokens - len(self.emitted)]
                    self.emitted += chunk
                    reason = "stop" if (chunk and chunk[-1] in STOP_IDS) else "length"
                    yield TokenEvent(rid, chunk, True, reason, n_prompt, len(self.emitted))
                    return
                self.emitted += chunk
                if stop_at is not None:
                    yield TokenEvent(rid, chunk, True, "stop", n_prompt, len(self.emitted))
                    return
                last = k == len(self.chunks) - 1
                if last and self.finish_reason is not None:
                    yield TokenEvent(rid, chunk, True, self.finish_reason, n_prompt, len(self.emitted), self.error)
                    return
                yield TokenEvent(rid, chunk, False, None, n_prompt, len(self.emitted))
            yield TokenEvent(rid, (), True, self.finish_reason or "length", n_prompt, len(self.emitted), self.error)
        finally:
            self.finished.set()


class FakeEngine:
    """``script(request) -> list of token-id chunks`` (one TokenEvent per chunk). A chunk containing 1 or 248 ends
    the stream with finish_reason "stop" (stop token included), like the real engine."""

    def __init__(self, script: Callable[[GenerationRequest], Sequence[Sequence[int]]] | Sequence[Sequence[int]],
                 *, delay: float = 0.0, max_seq: int = 4096, queue_limit: int = 64,
                 finish_reason: str | None = None, error: str | None = None) -> None:
        self.script = script
        self.delay = delay
        self.max_seq = max_seq
        self.queue_limit = queue_limit
        self.finish_reason = finish_reason
        self.error = error
        self.requests: list[GenerationRequest] = []
        self.handles: list[FakeHandle] = []
        self._lock = threading.Lock()

    def submit(self, request: GenerationRequest) -> FakeHandle:
        with self._lock:
            busy = sum(1 for h in self.handles if not h.finished.is_set())
            if busy >= self.queue_limit:
                raise RuntimeError("queue full")
            chunks = self.script(request) if callable(self.script) else self.script
            h = FakeHandle(self, request, [tuple(c) for c in chunks], self.delay, self.finish_reason, self.error)
            self.requests.append(request)
            self.handles.append(h)
            return h

    def health(self) -> dict:
        busy = sum(1 for h in self.handles if not h.finished.is_set())
        return {"ready": True, "lanes_busy": busy}

    def model_info(self) -> dict:
        return {"id": "amazon-ergo", "max_seq": self.max_seq}

    def wait_all(self, timeout: float = 5.0) -> bool:
        end = time.time() + timeout
        for h in self.handles:
            if not h.finished.wait(max(0.0, end - time.time())):
                return False
        return True
