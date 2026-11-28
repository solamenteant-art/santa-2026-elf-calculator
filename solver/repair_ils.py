#!/usr/bin/env python3
"""Plateau walking + ILS kicks on the repair machinery — Santa 2026
(BREAKTHROUGH PROTOTYPE #7; synthesis candidate #7, Stream A
transfer #4).

repair_sa accepts improving moves and temperature-scheduled uphill
moves, but an EQUAL-length rebuild is accepted only when it also
happens to be the working state's descent direction — in practice
repair_sa treats delta == 0 as a plain accept (delta <= 0), yet it
has no notion of walking a plateau deliberately, and once the walk
stalls at a local optimum it can only wait for temperature luck.
The public LNS line (Stream A section 2, item 4) adds two explicit
mechanisms on top of annealing, with a measured 2.5x over plain
plateau walking in their A/B:

  (a) PLATEAU MOVES — equal-length rewrites accepted with
      probability 0.3, deliberately walking the plateau: the value
      set changes at constant cost, so later tear-outs see different
      windows, different exports and different anchors.
  (b) ILS KICKS — after 200 stagnant moves, perturb the incumbent:
      tear out a window around high-fanout helper values and
      rebuild allowing +2 growth, accept the perturbation, then
      re-descend. Best-ever is always retained and is the only
      thing returned, so the pass can never regress the bank.

Everything else is inherited unchanged from repair_sa /
repair.py: same window tear-out (attempt_repair_sa, slack cap and
all), same emit (Belady allocator in repair.emit), same DCE, same
energy (finished program length, replay-validated only), same SA
temperature schedule for uphill moves (T0=2.5 -> 0.08 geometric,
hard cap +16) so the slice comparison against repair_sa isolates
the two new mechanisms.

ANCESTRY MEASUREMENT (the point of the prototype): every accepted
move since the last best-improvement is tagged ('I' improving,
'P' plateau, 'U' uphill, 'K' kick). When a new best is set, the
tags are inspected: an improvement whose tag segment contains a
'P' has plateau ancestry. The pass reports, per puzzle, how many
best-improvements carried plateau / kick / uphill ancestry vs
clean descents — a plateau walk that never precedes an improvement
is decoration, and the record says which happened.
"""

import math
import random
import sys
import time

sys.path.insert(0, ".")
from baseline import solve_puzzle  # noqa: E402
from repair import _anchors, _exports, emit, trace_chain  # noqa: E402
from repair_sa import T0, T_END, MAX_UP, _slack, attempt_repair_sa  # noqa: E402
from validator import replay  # noqa: E402

PLATEAU_P = 0.3        # source recipe: equal rewrites accepted w.p. 0.3
STAGNANT_KICK = 200    # source recipe: kick after 200 stagnant moves
KICK_GROWTH = 2        # source recipe: kick rebuild allows +2 growth
KICK_FALLBACK = 8      # if no kick lands within +2, take least-bad <= +8
KICK_TRIES = 25        # bounded effort per kick event


def _fanout(chain):
    """value -> number of later chain entries consuming it."""
    fan = {}
    for _, _, va, vb in chain:
        fan[va] = fan.get(va, 0) + 1
        fan[vb] = fan.get(vb, 0) + 1
    return fan


def _finish(puzzle, chain):
    """chain -> (program, length) after emit + DCE, replay-judged,
    or (None, None). Identical discipline to repair_sa."""
    from optimizer import eliminate_dead

    cand = emit(puzzle, chain)
    if cand is None:
        return None, None
    ok, _, n = replay(puzzle, cand)
    if not ok:
        return None, None
    cand = eliminate_dead(puzzle, cand)
    ok, _, n = replay(puzzle, cand)
    if not ok:
        return None, None
    return cand, n


def attempt_kick(puzzle, chain, rng):
    """One ILS kick: tear out a window built around 1-3 high-fanout
    helper values and rebuild its exports with extra slack
    (_slack + KICK_GROWTH). Returns a new chain or None. The window
    is deliberately NOT uniform-random (that is the ordinary move);
    it is centred on the helpers the rest of the chain leans on."""
    m = len(chain)
    if m < 12:
        return None
    targets = set(puzzle["targets"])
    fan = _fanout(chain)
    helpers = [(fan.get(c[0], 0), idx, c[0]) for idx, c in enumerate(chain)
               if fan.get(c[0], 0) >= 2 and c[0] not in targets]
    if not helpers:
        helpers = [(fan.get(c[0], 0), idx, c[0])
                   for idx, c in enumerate(chain)]
    helpers.sort(reverse=True)
    pool = helpers[: max(3, len(helpers) // 3)]
    k = rng.randint(1, min(3, len(pool)))
    chosen = rng.sample(pool, k)
    idxs = sorted(idx for _, idx, _ in chosen)
    lo = max(0, idxs[0] - rng.randint(0, 6))
    hi = min(m, idxs[-1] + 1 + rng.randint(0, 6))
    if hi - lo < 5:  # widen tiny windows to a rebuildable size
        hi = min(m, lo + 5)
    if hi - lo > 45:  # keep the kick a perturbation, not a rewrite
        hi = lo + 45
    i, j = lo, hi
    size = j - i
    exports = _exports(chain, i, j, targets)
    if not exports:
        return chain[:i] + chain[j:]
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
    if not set(exports) <= {c[0] for c in sub}:
        return None
    if len(sub) > size + _slack(size) + KICK_GROWTH:
        return None
    return chain[:i] + sub + chain[j:]


def repair_program_ils(puzzle, prog, seconds=20.0, seed=0,
                       max_attempts=1000000, t0=T0, t_end=T_END,
                       max_up=MAX_UP, plateau_p=PLATEAU_P,
                       stagnant_kick=STAGNANT_KICK):
    """Plateau-walking ILS repair. Returns (best_prog, stats) where
    best_prog is the best VALID program seen (never worse than the
    input) and stats carries the acceptance/ancestry accounting."""
    rng = random.Random(seed)
    chain = trace_chain(puzzle, prog)
    stats = {
        "attempts": 0, "candidates": 0,
        "improving_accepted": 0, "plateau_offered": 0,
        "plateau_accepted": 0, "uphill_accepted": 0,
        "kicks_fired": 0, "kicks_accepted": 0, "kicks_failed": 0,
        "best_improvements": 0,
        "imp_plateau_ancestry": 0, "imp_kick_ancestry": 0,
        "imp_uphill_ancestry": 0, "imp_clean": 0,
    }
    if chain is None:
        return prog, stats
    best_prog = prog
    best_len = len(prog)
    cur_prog = prog
    cur_len = len(prog)
    cur_chain = chain
    cur_values = [c[0] for c in chain]
    tags = []            # accepted-move tags since last best improvement
    stagnant = 0         # valid candidates since last best improvement
    start = time.time()

    def note_best(cand, n):
        nonlocal best_prog, best_len, stagnant
        best_prog, best_len = cand, n
        stats["best_improvements"] += 1
        if "P" in tags:
            stats["imp_plateau_ancestry"] += 1
        if "K" in tags:
            stats["imp_kick_ancestry"] += 1
        if "U" in tags:
            stats["imp_uphill_ancestry"] += 1
        if not tags:
            stats["imp_clean"] += 1
        tags.clear()
        stagnant = 0

    while stats["attempts"] < max_attempts:
        elapsed = time.time() - start
        if elapsed >= seconds:
            break
        # ---- ILS kick when the walk has stalled ----
        if stagnant >= stagnant_kick:
            stats["kicks_fired"] += 1
            kicked = False
            fallback = None  # (n, prog, chain) least-bad within KICK_FALLBACK
            for _ in range(KICK_TRIES):
                if time.time() - start >= seconds:
                    break
                stats["attempts"] += 1
                kchain = attempt_kick(puzzle, cur_chain, rng)
                if kchain is None:
                    continue
                cand, n = _finish(puzzle, kchain)
                if cand is None:
                    continue
                stats["candidates"] += 1
                if n <= cur_len + KICK_GROWTH:
                    fallback = (n, cand, trace_chain(puzzle, cand) or kchain)
                    break
                if n <= cur_len + KICK_FALLBACK and (
                        fallback is None or n < fallback[0]):
                    fallback = (n, cand, trace_chain(puzzle, cand) or kchain)
            if fallback is not None:
                n, cand, new_chain = fallback
                cur_prog, cur_len = cand, n
                cur_chain = new_chain
                cur_values = [c[0] for c in new_chain]
                tags.append("K")
                stagnant = 0
                kicked = True
                stats["kicks_accepted"] += 1
                if n < best_len:
                    note_best(cand, n)
            if not kicked:
                stats["kicks_failed"] += 1
                stagnant = stagnant_kick // 2  # retry after 100 more
            continue
        # ---- ordinary SA-family move ----
        stats["attempts"] += 1
        frac = min(1.0, elapsed / seconds) if seconds > 0 else 1.0
        temp = t0 * (t_end / t0) ** frac
        cand_chain = attempt_repair_sa(puzzle, cur_chain, rng)
        if cand_chain is None:
            continue
        cand, n = _finish(puzzle, cand_chain)
        if cand is None:
            continue
        stats["candidates"] += 1
        stagnant += 1
        delta = n - cur_len
        if delta < 0:
            accept, tag = True, "I"
            stats["improving_accepted"] += 1
        elif delta == 0:
            new_values = [c[0] for c in cand_chain]
            if new_values == cur_values:
                continue  # identical structure: not a plateau step
            stats["plateau_offered"] += 1
            accept = rng.random() < plateau_p
            tag = "P"
            if accept:
                stats["plateau_accepted"] += 1
        elif delta > max_up:
            accept, tag = False, None
        else:
            accept = rng.random() < math.exp(-delta / temp)
            tag = "U"
            if accept:
                stats["uphill_accepted"] += 1
        if not accept:
            continue
        cur_prog, cur_len = cand, n
        cur_chain = trace_chain(puzzle, cand) or cur_chain
        cur_values = [c[0] for c in cur_chain]
        if tag:
            tags.append(tag)
        if n < best_len:
            note_best(cand, n)
    return best_prog, stats
