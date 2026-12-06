"""Engine API between the runtime (F) and the serving layer (G) (DESIGN §2.6, verbatim; imports no JAX)."""
from __future__ import annotations

import dataclasses
from typing import Iterator, Literal, Protocol

FinishReason = Literal["stop", "length", "cancelled", "error"]


@dataclasses.dataclass(frozen=True)
class GenerationRequest:
    request_id: str
    prompt_ids: tuple[int, ...]          # already rendered by serving.chat (no BOS)
    max_new_tokens: int
    temperature: float = 1.0             # 0.0 => greedy
    top_p: float = 0.99
    seed: int | None = None
    want_logprobs: bool = False
    # strict thinking is NOT a request field: the engine sets it from the prompt
    # (thinking = prompt_ids[-1] == CTRL["ctrl1"]), exactly as vLLM's strict-thinking logic.


@dataclasses.dataclass(frozen=True)
class TokenEvent:
    request_id: str
    token_ids: tuple[int, ...]           # new tokens since the previous event (stop token included when it occurs)
    finished: bool = False
    finish_reason: FinishReason | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None


class RequestHandle(Protocol):
    def events(self) -> Iterator[TokenEvent]: ...      # blocking iterator; ends after the finished event
    def cancel(self) -> None: ...


class EngineClient(Protocol):
    def submit(self, request: GenerationRequest) -> RequestHandle: ...   # thread-safe; raises if queue full
    def health(self) -> dict: ...                                        # {"ready": bool, "lanes_busy": int, ...}
    def model_info(self) -> dict: ...                                    # {"id": "amazon-ergo", "max_seq": ...}
