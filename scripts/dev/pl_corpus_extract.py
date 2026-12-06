"""Collect existing TARGET greedy outputs (prompt ids + generated ids) for the prompt-lookup replay.

Read-only. Run on a pod host that holds the run dirs (stdlib only, any python3):
    nice -n 19 python3 pl_corpus_extract.py /dev/shm/ergo/runs /tmp/pl_corpus_todo.json

Sources: every <run>/oracle_todo.json item of kind "greedy_check" (decode_parity / bucket_oracle / ...), which holds
the prompt ids the engine was fed and the greedy ids it emitted (oracle-judged). Identical (prompt, gen) pairs are
merged (n_seen counts the copies). Output: a JSON list of {src, prompt, gen, n_seen}.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys


def main(runs_root: str, out_path: str) -> None:
    out: dict[str, dict] = {}
    for f in sorted(glob.glob(os.path.join(runs_root, "*", "oracle_todo.json"))):
        try:
            d = json.load(open(f))
        except (OSError, ValueError):
            continue
        run = os.path.basename(os.path.dirname(f))
        for it in d.get("items", []):
            if it.get("kind") != "greedy_check" or not it.get("prompt") or not it.get("gen"):
                continue
            h = hashlib.sha1(json.dumps([it["prompt"], it["gen"]]).encode()).hexdigest()[:16]
            rec = out.setdefault(h, {"src": f"{run}:{it.get('gate')}", "prompt": it["prompt"], "gen": it["gen"],
                                     "n_seen": 0})
            rec["n_seen"] += 1
    json.dump(list(out.values()), open(out_path, "w"))
    shapes = sorted({(len(v["prompt"]), len(v["gen"])) for v in out.values()})
    print(f"{len(out)} distinct (prompt, gen) pairs; (prompt_len, gen_len) = {shapes}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
