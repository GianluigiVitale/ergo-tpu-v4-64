# Prompt-lookup (n-gram) drafting replay, 2026-12-05

Asked for by docs/analysis/single-chat-ceiling-2026-12-05.md row 7 ("offline replay to estimate L"). No pod time and no model
run. Labels: [M] measured on the pod earlier, [R] exact replay of recorded target greedy ids (deterministic),
[S] stochastic model / Monte Carlo, [E] estimate.

## CORPUS CAVEAT: synthetic gate prompts, NOT real user chats
- 18 distinct chat prompts (decode_parity / bucket_oracle greedy_check items of every oracle_todo.json under
  w0:/dev/shm/ergo/runs, 52 distinct (prompt, gen) pairs: numeric variants give near-duplicate replies) + 7 distinct
  raw-completion extractive-QA prompts from the serve-smoke divergence records (scratch/l5/l5-div-gate.json,
  scratch/lc3q/lc3q-div-gate.json; want_ids and got_ids, cut at the -1 stop mark).
- Every reply is SHORT: 64 tokens max (chat), 5-32 (QA). Prompts 34-2104 tokens. Canonical set (one reply per
  prompt) = 25 sequences, 1361 generated tokens; all variants = 69 sequences, 3739 tokens.
- Chat prompts are "summarize / review / checklist / which claims" questions over project notes (9-doc corpus), plus
  two short science questions. Thinking mode (reply starts in the thinking channel) = only 2 prompts (128 tokens).
  "code-like" = 3 markdown answers with inline code spans; there is NO code-editing, quoting or multi-turn sample,
  i.e. none of the text types where prompt lookup is known to shine. The spec_speed / spec_greedy gate JSONs keep
  no token ids (only prompt_lens), so the 2K thinking-on spec prompts could not be replayed.
- The numbers below therefore bound prompt lookup on THIS kind of text only; they say nothing about real chats.

## Method (scripts/dev/prompt_lookup_replay.py; corpus by scripts/dev/pl_corpus_extract.py)
- Greedy target output does not depend on the drafter, so a draft is replayed exactly [R]: accepted = common prefix
  of draft and the recorded continuation; a round commits accepted + 1.
- n-gram draft: the K tokens after the most recent earlier occurrence of the longest suffix (length nmin..nmax) of
  prompt + generated-so-far; stops at the end of the known context. "exact n" = nmin = nmax = n; "fb" = nmin 1.
  No match: a plain step. Draft cost 0 ms (host side) [E].
- DSpark model [S]: P(A >= i) = [0.760, 0.557, 0.436, 0.352, 0.280] [M] (cumulative; 1 + sum = 3.385 = the
  measured L), i.i.d. per round, independent of context; round 33.76 ms [M]. 400 seeds per sequence.
- Hybrid [S]: n-gram (nmax 4) if the longest match has length >= m, else a DSpark round. Assumes DSpark keeps its
  measured acceptance after n-gram rounds and its catch-up fits in its round cost [E].
- Hindsight hybrid [S]: n-gram only in rounds where its committed tokens / ms beat DSpark's mean rate (needs the
  future; an upper bound for any match-length gate).
- Cost: verify of r rows, b1 18.55 / b2 22.55 / b5 28.16 / b6 30.44 / b8 32.76 / b16 46.34 ms [M]. "bucket" = r
  rounded up to the next measured r (main numbers); "interp" = linear in between [E] (in result.json).
- End effect: replies stop at 64 tokens, so DSpark's simulated L here is 3.28, not 3.38, and its tok/s 97.0, not the
  measured 3.38 / 33.76 ms = 100.1 tok/s. Compare arms against the simulated DSpark row, not against 100.1.

## Results (canonical set; all-variants set within ~1 tok/s; full grids: results/2026-12-05-prompt-lookup/)
Plain decode = 53.9 tok/s [M-derived]. tok/s = bucket cost model [E from M costs]. any = rounds with >= 1 accepted
draft token / all rounds; "|d" = the same among rounds that had a draft.

| category | seqs/tok | DSpark sim L, tok/s | n-gram n3 K4: L, any, tok/s | best n-gram (n,K): L, tok/s | best hybrid (m,K): L, tok/s | hindsight hybrid: L, tok/s |
|---|---|---|---|---|---|---|
| all | 25/1361 | 3.28, 97.0 | 1.09, 0.04, 57.0 | n2 K4: 1.14, 57.4 | m4 K7: 3.29, 97.8 | 3.42, 101.5 |
| thinking | 2/128 | 3.29, 97.6 | 1.03, 0.01, 55.2 | n3 K4: 1.03, 55.2 | m3 K4: 3.29, 98.0 | 3.33, 98.8 |
| answer | 16/1009 | 3.29, 97.5 | 1.06, 0.02, 55.9 | n3 K4: 1.06, 55.9 | m4 K4: 3.26, 97.4 | 3.39, 100.4 |
| raw QA (extractive) | 7/224 | 3.20, 94.9 | 1.29, 0.13, 64.4 | n2 K4: 1.47, 68.9 | m4 K7: 3.33, 99.2 | 3.65, 108.7 |
| short prompt (<256) | 7/337 | 3.26, 96.6 | 1.11, 0.04, 58.4 | n2 K4: 1.15, 58.7 | m4 K7: 3.40, 101.0 | 3.47, 103.1 |
| long prompt | 18/1024 | 3.28, 97.2 | 1.09, 0.04, 56.6 | n2 K4: 1.14, 56.9 | m4 K4: 3.23, 96.8 | 3.40, 101.0 |
| prose | 22/1169 | 3.27, 96.9 | 1.08, 0.03, 56.7 | n2 K4: 1.13, 57.2 | m4 K4: 3.26, 97.5 | 3.40, 100.9 |
| code-like | 3/192 | 3.29, 97.5 | 1.16, 0.05, 58.9 | n4 K6: 1.14, 59.4 | m4 K7: 3.37, 100.1 | 3.55, 105.5 |

- Pure n-gram [R]: a 3-gram match exists in only 2-16% of rounds (all 6%), any-accept 1-13% of rounds (best configs:
  44-62% of drafted rounds); L 1.03-1.47. Best overall 57.4 tok/s = +6% over plain, -41% vs DSpark. Grid (all, L / any): n1 K3-10
  1.20-1.24 / 0.10-0.11; n2 1.13-1.16 / 0.05-0.07; n3 1.09-1.10 / 0.03-0.04; n4 1.06-1.07 / 0.02-0.03. K >= 8 costs
  the b16 verify in the bucket model and loses (n1 K8: 38 tok/s, slower than plain).
- Hybrid [S]: m = 1 is harmful (77 tok/s: 1-token matches replace good DSpark rounds), m = 2 ~95, m = 3-4 ~97-98:
  at best +1% over simulated DSpark (best-of-32 pick, MC noise ~0.2 tok/s), i.e. no measurable gain on chat text.
  Only raw extractive QA (+4.5%) and short prompts (+4.5%, the QA items and a thinking reply that restates the
  question) move.
- Hindsight upper bound [S]: +4.6% on all (101.5 vs 97.0), +3% answer, +12-15% raw QA, +8% code-like (3 seqs). Even
  a perfect gate cannot buy more than ~5% on this chat corpus.

## Conclusion
On synthetic gate prompts with 64-token replies, prompt lookup is not worth building as a standalone drafter
(57 vs 97 tok/s) and adds <= 1% (practical gate) / <= 5% (hindsight) as a DSpark fallback. The text types where it
can win (extractive QA here: hindsight +15%, but an adversarial re-run found those items were run-on text, so not a
real win; code edits, quoting, long multi-turn - absent) need a replay on real
chat logs before any decision; the scripts take any (prompt ids, greedy ids) list (format: pl_corpus_extract.py).

## Reproduce
  ssh w0: python3 pl_corpus_extract.py /dev/shm/ergo/runs /tmp/pl_corpus_todo.json   (read-only, a few s)
  w4 (nice 19, venv): prompt_lookup_replay.py --todo pl_corpus_todo.json --div l5-div-gate.json lc3q-div-gate.json
    --tokenizer <fixtures/tokenizer> --out result.json --seeds 400   (3.5 min, 1 core; copy removed afterwards)
  Corpus copy: pl_corpus_todo.json (not published; sha256 prefix ef8fe41bb55e04c9).
  Test: tests/test_prompt_lookup_replay.py (5 pass).
