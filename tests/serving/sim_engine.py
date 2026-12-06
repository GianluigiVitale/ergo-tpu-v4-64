"""SimEngine: a faithful CPU stand-in of runtime.engine.Engine for serving-client tests (serve_smoke).

Implements EngineClient like the real engine: `batch_lanes` decode lanes fed FIFO from a queue (requests beyond the
lane count wait: conc32 > 16 lanes queues), one decode step advances every live lane by one token (an event per lane
per step), stop ids 1 / 248 end a request with "stop" (stop token included), max_new_tokens -> "length", cancel frees
the lane at the next step, health() = {ready, lanes_busy, lanes_total, queued}. Outputs are deterministic text built
from the prompt (greedy) or prompt + seed (sampling), encoded with the real Ergo tokenizer, in the real output
grammar: thinking prompt (ends with ctrl1) -> reasoning, ctrl2, answer, ctrl100; no-thinking chat (ends ctrl1 ctrl2)
-> answer, ctrl100; a `tools` prompt -> ctrl3 <json> ctrl4 tool call; raw completions -> long prose (length).

`mutant` injects the serving bugs the matrix must catch, while health() stays green:
  "permute"  lane-permuted outputs: with >= 2 live lanes each lane emits the next lane's token (solo runs correct)
  "garbage"  every token is the same id ("!")
  "zero"     every token is id 0 (the earlier-port 28/29-tokens-are-id-0 case)
  "nondet"   greedy ignores the prompt hash: a fresh random stream on every request
  "wrongfacts" fluent, deterministic but WRONG answers (Lisbon / 41 / Rome ...): DR#16 fluent-garbage case
  "temp0"    temperature / top_p / seed ignored: every request is greedy
  "badlanes" lanes >= lanes/2 emit a fixed, sane-looking but wrong text (a broken second shard); solo runs use lane 0
  "stuck"    requests are admitted to lanes but never produce a token (health green, lanes busy)
A correct engine answers the knowledge probes of serve_smoke (FACTS, Madrid, 42, city Paris).
"""
from __future__ import annotations

import queue
import random
import threading
import time
import zlib

from ergo_tpu.runtime.engine_api import GenerationRequest, TokenEvent

# prompt suffix -> (right answer, wrong answer) of the knowledge probes
FACTS = {"capital of Spain is": (" Madrid.", " Lisbon."), "capital of Japan is": (" Tokyo.", " Kyoto."),
         "symbol for gold is": (" Au.", " Ag."), "Solar System is": (" Jupiter.", " Saturn."),
         "written by William": (" Shakespeare.", " Wordsworth."), "Two plus two equals": (" four.", " five.")}

WORDS = ("the river valley farmers wheat barley grapes winter mountain snow trade coast library records harvest "
         "flood market bridge arches traffic school music choir harbour boats colours fog spring fair wool pottery "
         "honey tools lake temperature warming railway museum forest trails bakers oven bread castle tower sea "
         "children bay summer newspaper council observatory sky vineyard factory drought wells musicians square "
         "hospital nurses doctors clinics province people town village city").split()


class SimHandle:
    def __init__(self, request: GenerationRequest, plan: list[int]) -> None:
        self.request, self.plan = request, plan
        self.q: queue.Queue = queue.Queue()
        self.cancelled = threading.Event()
        self.pos = 0

    def events(self):
        while True:
            ev = self.q.get()
            yield ev
            if ev.finished:
                return

    def cancel(self) -> None:
        self.cancelled.set()


class SimEngine:
    def __init__(self, tok, *, lanes: int = 16, max_seq: int = 4096, step_s: float = 0.005,
                 mutant: str | None = None, max_queue: int = 256) -> None:
        self.tok, self.B, self.max_seq, self.step_s, self.mutant = tok, lanes, max_seq, step_s, mutant
        self.max_queue = max_queue
        self.lanes: list[SimHandle | None] = [None] * lanes
        self._queue: list[SimHandle] = []
        self._cv = threading.Condition()
        self._stop = False
        self.requests: list[GenerationRequest] = []
        self.max_live = 0
        self.max_queued = 0          # engine-side queue depth seen by the scheduler (conc32 > lanes queues)
        self._th = threading.Thread(target=self._loop, daemon=True)
        c = tok.control_ids
        self.C1, self.C2, self.C3, self.C4, self.C100 = c["ctrl1"], c["ctrl2"], c["ctrl3"], c["ctrl4"], c["ctrl100"]

    def start(self) -> "SimEngine":
        self._th.start()
        return self

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._th.join(5)

    # ---- outputs
    def _words(self, rng: random.Random, n: int) -> str:
        return " " + " ".join(rng.choice(WORDS) for _ in range(n)) + "."

    def _plan(self, r: GenerationRequest) -> list[int]:
        if self.mutant == "garbage":
            return self.tok.encode("!") * (r.max_new_tokens + 1)
        if self.mutant == "zero":
            return [0] * (r.max_new_tokens + 1)
        ids = list(r.prompt_ids)
        h = zlib.crc32(",".join(map(str, ids)).encode())
        if r.temperature > 0 and self.mutant != "temp0":
            h ^= (r.seed if r.seed is not None else random.getrandbits(32)) * 2654435761 & 0xFFFFFFFF
        if self.mutant == "nondet":
            h = random.getrandbits(32)
        rng = random.Random(h)
        text = self.tok.decode(ids)
        enc = self.tok.encode
        thinking = ids[-1] == self.C1
        chat = thinking or ids[-2:] == [self.C1, self.C2]
        wrong = self.mutant == "wrongfacts"
        if not chat:
            for suffix, (right, bad) in FACTS.items():
                if text.rstrip().endswith(suffix):
                    return enc((bad if wrong else right) + self._words(rng, r.max_new_tokens + 8))
            return enc(self._words(rng, r.max_new_tokens + 8))            # raw completion: prose, ends by length
        out = enc("The user asks a question;" + self._words(rng, 6)) + [self.C2] if thinking else []
        if "get_weather" in text:
            city = "Rome" if wrong else "Paris"
            return out + [self.C3] + enc('{"name":"get_weather","arguments":{"city":"%s"}}' % city) + [
                self.C4, self.C100]
        return out + enc(f"The answer is {41 if wrong else 42}," + self._words(rng, 5)) + [self.C100]

    def _bad_lane_plan(self, h: SimHandle) -> list[int]:
        rng = random.Random(zlib.crc32(b"bad" + str(h.request.request_id).encode()))
        return self.tok.encode(" Unrelated:" + self._words(rng, h.request.max_new_tokens + 8))

    # ---- EngineClient
    def submit(self, request: GenerationRequest) -> SimHandle:
        n = len(request.prompt_ids)
        if n < 1 or n >= self.max_seq:
            raise ValueError(f"prompt of {n} tokens does not fit max_seq {self.max_seq}")
        h = SimHandle(request, self._plan(request))
        with self._cv:
            if len(self._queue) >= self.max_queue:
                raise RuntimeError("queue full")
            self._queue.append(h)
            # in flight beyond the lane count = queued (counted at submit too: the scheduler may drain the queue
            # between two of its own samples on a loaded CPU)
            self.max_queued = max(self.max_queued,
                                  len(self._queue) + sum(x is not None for x in self.lanes) - self.B)
            self.requests.append(request)
            self._cv.notify_all()
        return h

    def health(self) -> dict:
        with self._cv:
            busy = sum(h is not None for h in self.lanes)
            return {"ready": True, "lanes_busy": busy, "lanes_total": self.B, "queued": len(self._queue)}

    def model_info(self) -> dict:
        return {"id": "amazon-ergo", "max_seq": self.max_seq, "batch_lanes": self.B, "vocab_size": self.tok.vocab_size}

    # ---- scheduler
    def _loop(self) -> None:
        while True:
            with self._cv:
                if self._stop:
                    return
                self.max_queued = max(self.max_queued, len(self._queue) - sum(x is None for x in self.lanes))
                for k in range(self.B):
                    if self.lanes[k] is None and self._queue:
                        self.lanes[k] = self._queue.pop(0)
                        if self.mutant == "badlanes" and k >= self.B // 2:
                            self.lanes[k].plan = self._bad_lane_plan(self.lanes[k])
                live = [k for k in range(self.B) if self.lanes[k] is not None]
                if not live:
                    self._cv.wait(0.05)
                    continue
                self.max_live = max(self.max_live, len(live))
                step = []
                for j, k in enumerate(live):
                    h = self.lanes[k]
                    if self.mutant == "permute" and len(live) > 1:
                        src = self.lanes[live[(j + 1) % len(live)]]
                        plan = src.plan if h.pos < len(src.plan) else h.plan
                    else:
                        plan = h.plan
                    step.append((k, h, plan))
            for k, h, plan in step:
                r = h.request
                n_prompt = len(r.prompt_ids)
                if h.cancelled.is_set():
                    h.q.put(TokenEvent(r.request_id, (), True, "cancelled", n_prompt, h.pos))
                    self._free(k)
                    continue
                if self.mutant == "stuck":
                    continue
                t = plan[h.pos] if h.pos < len(plan) else h.plan[-1]
                h.pos += 1
                if t in (1, self.C100):
                    h.q.put(TokenEvent(r.request_id, (t,), True, "stop", n_prompt, h.pos))
                    self._free(k)
                elif h.pos >= r.max_new_tokens or n_prompt + h.pos >= self.max_seq:
                    h.q.put(TokenEvent(r.request_id, (t,), True, "length", n_prompt, h.pos))
                    self._free(k)
                else:
                    h.q.put(TokenEvent(r.request_id, (t,), False, None, n_prompt, h.pos))
            time.sleep(self.step_s)

    def _free(self, k: int) -> None:
        with self._cv:
            self.lanes[k] = None
