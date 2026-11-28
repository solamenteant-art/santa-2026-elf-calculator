#!/usr/bin/env python3
"""Simulated-annealing repair for Santa 2026 programs (math audit item 3,
second refinement; dossier 06 section 4.6).

Same tear-out-and-rebuild machinery as repair.py — a random contiguous
window of the value chain is torn out and its exports rebuilt from the
surviving anchors by the constructive builder — with ONE change: the
acceptance rule. Plain repair is greedy twice over:

  1. repair.attempt_repair refuses to even GENERATE a rebuild whose
     segment is not strictly shorter than the window it replaces
     (`if len(sub) >= size: return None`), and
  2. repair.repair_program only moves the working chain to a candidate
     whose finished program is strictly shorter than the best so far.

So the greedy search can never cross a valley: a rebuild that is
temporarily worse — but changes the value set so a later rebuild can
win big — is unreachable. This module removes both gates:

  * attempt_repair_sa re-implements the tear-out with the segment-length
    rejection relaxed to a slack cap (the rebuild may be up to `slack`
    values LONGER than the window). It reuses repair.py's helpers
    (_exports, _anchors, trace_chain, emit) unchanged; attempt_repair
    itself cannot be reused because the rejection lives inside it.
  * repair_program_sa keeps a WORKING chain separate from the BEST
    program. A validated candidate whose finished length is worse than
    the working length by delta is accepted as the new working state
    with probability exp(-delta / T) under a cooling schedule. The best
    program seen is tracked independently and is the only thing
    returned, so the pass can never return worse than its input:
    SA explores, the bank never regresses.

Energy and scale. The energy is the finished program length (post-emit,
post-DCE, replay-validated) — the scored quantity. Programs run ~50-600
instructions; one window rebuild touches a 5-40 value segment, so the
deltas that matter are small integers: a near-miss rebuild typically
lands within a few instructions of the working length, and deltas
beyond ~+12 mean the rebuild went somewhere unrelated. The schedule is
built for that scale:

  T starts at 2.5:  P(accept +1) = 0.67, P(+3) = 0.30, P(+5) = 0.14,
                    P(+8) = 0.04, P(+12) = 0.008 — small uphill steps
                    are routine early, big ones are rare.
  T cools geometrically with elapsed time to 0.08:
                    P(+1) = 4e-6 — the tail of the run is plain greedy
                    repair, polishing whatever basin the walk found.
  Hard cap: delta > 16 is rejected at any temperature. At T = 2.5 such
  a step would have probability < 0.002 anyway; the cap exists so a
  pathological rebuild can never drag the working chain far from the
  region the remaining budget can polish.

Correctness discipline is identical to repair.py: validator.replay is
the only judge. A candidate must replay-validate after emit AND after
DCE before its length is even read; invalid candidates are discarded,
never accepted, at any temperature.

Window choice, anchors, exports and the builder call are deliberately
identical to repair.py (uniform random windows, solve_puzzle order
"asc") so that acceptance is the ONLY changed variable versus the
greedy rounds whose gains are flattening (6274 -> 3336 -> 1735 ->
1420 over rounds 6-9). Published support for the direction: Bahig,
Hazber & Bahig 2024 report SA on addition sequences beating the
constructive suboptimal algorithms (math audit section 1.3).
"""

import math
import random
import sys
import time

sys.path.insert(0, ".")
from baseline import solve_puzzle  # noqa: E402
from repair import _anchors, _exports, emit, trace_chain  # noqa: E402
from validator import replay  # noqa: E402

# Schedule defaults (see module docstring for the derivation).
T0 = 2.5
T_END = 0.08
MAX_UP = 16  # hard cap on an accepted uphill delta, any temperature


def _slack(size):
    """How much longer than the torn-out window a rebuild segment may
    be and still be offered as a candidate. Scales mildly with window
    size, capped so a single move cannot bloat the chain."""
    return max(2, min(8, size // 4))


def attempt_repair_sa(puzzle, chain, rng):
    """One random window tear-out/rebuild, SA variant: the rebuilt
    segment may be up to _slack(size) values longer than the window
    (repair.attempt_repair rejects anything not strictly shorter).
    Returns a new chain or None."""
    m = len(chain)
    if m < 12:
        return None
    targets = set(puzzle["targets"])
    size = rng.randint(5, min(40, m - 1))
    i = rng.randint(0, m - size)
    j = i + size
    exports = _exports(chain, i, j, targets)
    if not exports:
        return chain[:i] + chain[j:]  # pure dead segment: free win
    anchors = _anchors(puzzle, chain, i, j)
    if not anchors:
        return None
    synth = {
        "starts": anchors,
        "targets": exports,
        "value_limit": puzzle["value_limit"],
        "registers": puzzle["registers"],
    }
    try:
        prog = solve_puzzle(synth, order="asc")
    except Exception:
        return None
    ok, _, _ = replay(synth, prog)
    if not ok:
        return None
    sub = trace_chain(synth, prog)
    if sub is None:
        return None
    produced = {c[0] for c in sub}
    if not set(exports) <= produced:
        return None
    if len(sub) > size + _slack(size):
        return None  # safety cap only; worse-but-close is the point
    return chain[:i] + sub + chain[j:]


def repair_program_sa(puzzle, prog, seconds=30.0, seed=0,
                      max_attempts=100000, t0=T0, t_end=T_END,
                      max_up=MAX_UP):
    """Annealed window repair. Explores from a working chain with
    temperature acceptance; returns the best VALID program seen
    (never worse than the input program)."""
    from optimizer import eliminate_dead

    rng = random.Random(seed)
    chain = trace_chain(puzzle, prog)
    if chain is None:
        return prog
    best_prog = prog
    best_len = len(prog)
    cur_prog = prog
    cur_len = len(prog)
    cur_chain = chain
    start = time.time()
    attempts = 0
    while attempts < max_attempts:
        elapsed = time.time() - start
        if elapsed >= seconds:
            break
        attempts += 1
        # Geometric cooling in elapsed fraction of the budget.
        frac = min(1.0, elapsed / seconds) if seconds > 0 else 1.0
        temp = t0 * (t_end / t0) ** frac
        cand_chain = attempt_repair_sa(puzzle, cur_chain, rng)
        if cand_chain is None:
            continue
        cand = emit(puzzle, cand_chain)
        if cand is None:
            continue
        ok, _, n = replay(puzzle, cand)
        if not ok:
            continue
        cand = eliminate_dead(puzzle, cand)
        ok, _, n = replay(puzzle, cand)
        if not ok:
            continue
        if n < best_len:
            best_prog, best_len = cand, n
        delta = n - cur_len
        if delta <= 0:
            accept = True
        elif delta > max_up:
            accept = False
        else:
            accept = rng.random() < math.exp(-delta / temp)
        if accept:
            cur_prog, cur_len = cand, n
            cur_chain = trace_chain(puzzle, cand) or cur_chain
    return best_prog
