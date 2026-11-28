#!/usr/bin/env python3
"""LNS cone repair + DAG CONE KICKS (rework test R4;
ref/prototype-rework-queue.md item R4, ref/prototype7-ils-slicetest.md
is the parent prototype).

WHAT R4 TESTS. Prototype #7's ILS kicks perturbed program TEXT —
the space repair_sa already walks — and earned no seat (ILS -10
vs SA control -9, noise). The diagnosis filed with the rework:
the kick never touched the structure SA can't reach. R4 aims the
kick at the DAG, inside LNS: the base loop is lns_cone.lns_repair's
move machinery, unchanged in distribution and acceptance (a move
is a cone tear-out + bounded re-derivation under the LEVEL RULE,
accepted iff the DAG strictly shrinks; the emitted length is the
arbiter). Added on top:

THE KICK. When the descent stalls — no strictly-shrinking move
accepted for STALL_SECS of wall time — the search takes a
structural jump it would never accept as a move:

  1. Pick a LARGE cone (ancestor cone, cap 24..64 — the normal
     moves use 8..56) around a target or a random DAG value.
  2. Tear it out and re-derive its required outputs with the
     same bounded ConeRepairer, but with the dictionary
     DIVERSIFIED (dictionary dropout: each non-precious dict
     entry of level >= 1 is dropped with probability
     DROPOUT_P, forcing the recursive search onto different
     fragments — same available set, same repairer, same state
     would otherwise deterministically reproduce the incumbent
     cone, which is no kick at all).
  3. Accept the result as the new current state iff the
     replacement's EXCLUSIVE cost — len(union) vs the nodes
     actually removed (cone minus the kept sub-cones of
     unsolved outputs), i.e. delta = len(union) - removed —
     is <= SLACK (+2, per the filed design), the merged graph
     is acyclic (dag_levels assertion, as in lns_cone), and the
     new DAG differs structurally from the current one
     (a no-op re-derivation is not a kick). Per D2-3's
     screening law the slack is judged on exclusive content,
     never on the cone's ancestor cost.
  4. Emit + judge the kicked DAG too: a +2 DAG can occasionally
     emit shorter (liveness luck), and the emitted length is
     the only score that counts.

WANDER BOUND (ILS restart-from-best). If a kick is followed by
another full stall with no accepted shrinking move in between
AND the current DAG is larger than the DAG that produced the
best emitted program, the state first REVERTS to that
best-emitting DAG snapshot, and the kick is taken from there.
Kicks are also capped (MAX_KICKS per puzzle). The returned
program is still never worse than the bank: best-program
tracking is identical to lns_cone's.

Everything else — cone choice distribution for normal moves,
the level rule, emission policy (emit_judge: DFS order + dyn,
Belady fallback, rebuild fallback, DCE, validator.replay as the
only oracle) — is imported from lns_cone / emitter2 unchanged.
No existing module is modified. validator.py is never modified.
"""

import random
import sys
import time

sys.path.insert(0, ".")
from emitter2 import dag_levels, derivs_from_program  # noqa: E402
from lns_cone import ConeRepairer, ancestor_cone, build_dict_from, \
    consumers_map, dfs_peak, emit_judge, full_cone  # noqa: E402
from validator import replay  # noqa: E402

STALL_SECS = 6.0     # wall time without an accepted shrinking move
SLACK = 2            # filed design: re-derivation may cost +2
MAX_KICKS = 8        # per puzzle
DROPOUT_P = 0.20     # dictionary dropout for kick re-derivations
KICK_CAP_LO = 24     # kick cone caps (normal moves: 8..56)
KICK_CAP_HI = 64
RETRY_GAP = 2.0      # min seconds between kick interventions


def _tear_and_repair(puzzle, derivs, cone, cons, starts, deadline,
                     rng=None, kick=False):
    """One cone tear-out + bounded re-derivation (lns_cone's move
    body). Returns (new_derivs, removed, union_size) or None if
    nothing was re-derived. With kick=True the dictionary is
    diversified by dropout before the repairer is built."""
    targets = set(puzzle["targets"])
    required = set()
    for v in cone:
        if v in targets:
            required.add(v)
        elif any(c not in cone for c in cons.get(v, ())):
            required.add(v)
    surviving = {v: d for v, d in derivs.items() if v not in cone}
    available = set(puzzle["starts"]) | set(surviving)
    levels = dag_levels(derivs, set(puzzle["starts"]))
    dcost, dderiv = build_dict_from(available, puzzle["value_limit"],
                                    precious=cone | required)
    if kick and rng is not None:
        # dictionary dropout: drop non-precious level>=1 entries
        # so the repairer's fragments differ from the incumbent's
        precious = cone | required
        for v in list(dderiv):
            if v not in precious and rng.random() < DROPOUT_P:
                del dderiv[v]
                dcost.pop(v, None)
    repairer = ConeRepairer(puzzle, available, dcost, dderiv,
                            deadline, levels)
    union, unsolved = repairer.solve_partial(required)
    if not union:
        return None
    keep = set()
    for v in unsolved:
        if v in cone:
            keep |= full_cone({k: derivs[k] for k in cone}, v)
    new_derivs = dict(surviving)
    for v in keep:
        new_derivs[v] = derivs[v]
    new_derivs.update(union)
    removed = len(cone) - len(keep)
    return new_derivs, removed, len(union)


def lns_kick_repair(puzzle, bank_program, seconds=60.0, seed=0,
                    stall_secs=STALL_SECS, slack=SLACK,
                    max_kicks=MAX_KICKS):
    """Cone-repair LNS with DAG cone kicks on one puzzle.
    Returns (best_program, stats) with the same contract as
    lns_cone.lns_repair: best_program is replay-valid and
    strictly shorter than bank_program, or None. stats adds
    kicks_attempted / kicks_accepted / stalls / kick_deltas /
    reverts to the lns_cone fields."""
    rng = random.Random(seed)
    starts = set(puzzle["starts"])
    targets = list(puzzle["targets"])
    bank_n = len(bank_program)
    stats = {"bank": bank_n, "dag0": None, "dag_final": None,
             "attempts": 0, "accepted": 0, "emit_wins": 0,
             "peak0": None, "peak_best": None, "best": bank_n,
             "wall": 0.0, "kicks_attempted": 0, "kicks_accepted": 0,
             "stalls": 0, "kick_deltas": [], "reverts": 0}
    derivs = derivs_from_program(puzzle, bank_program)
    if derivs is None:
        return None, stats
    stats["dag0"] = len(derivs)
    stats["peak0"] = dfs_peak(puzzle, derivs)
    best_prog, best_n = None, bank_n
    best_peak = None
    best_state = dict(derivs)      # DAG that produced best_n
    t0 = time.time()
    deadline = t0 + seconds
    last_progress = t0             # last accepted shrinking move
    last_kick = None               # time of last accepted kick
    next_kick_ok = t0              # earliest next intervention
    while time.time() < deadline:
        now = time.time()
        # ---------------- the kick ----------------
        if stats["kicks_accepted"] < max_kicks \
                and now - last_progress >= stall_secs \
                and now >= next_kick_ok \
                and deadline - now > 4.0:
            stats["stalls"] += 1
            # wander bound: a kick that led nowhere (no shrinking
            # move since) and left the DAG worse than the
            # best-emitting one -> revert before kicking again
            if last_kick is not None and last_progress < last_kick \
                    and len(derivs) > len(best_state):
                derivs = dict(best_state)
                stats["reverts"] += 1
            stats["kicks_attempted"] += 1
            cons = consumers_map(derivs)
            if rng.random() < 0.5:
                t = rng.choice([t for t in targets if t in derivs]
                               or [None])
                root = t if t is not None else rng.choice(
                    sorted(derivs))
            else:
                root = rng.choice(sorted(derivs))
            cone = ancestor_cone(derivs, root,
                                 rng.randint(KICK_CAP_LO,
                                             KICK_CAP_HI))
            kicked = None
            if cone and 8 <= len(cone) < len(derivs):
                kicked = _tear_and_repair(
                    puzzle, derivs, cone, cons, starts, deadline,
                    rng=rng, kick=True)
            if kicked is not None:
                new_derivs, removed, _u = kicked
                delta = len(new_derivs) - len(derivs)
                if delta <= slack and new_derivs != derivs \
                        and dag_levels(new_derivs, starts) \
                        is not None:
                    derivs = new_derivs
                    last_kick = time.time()
                    stats["kicks_accepted"] += 1
                    stats["kick_deltas"].append(delta)
                    prog, n = emit_judge(puzzle, derivs)
                    if prog is not None and n < best_n:
                        best_prog, best_n = prog, n
                        best_peak = dfs_peak(puzzle, derivs)
                        best_state = dict(derivs)
                        stats["emit_wins"] += 1
                    next_kick_ok = time.time() + RETRY_GAP
                else:
                    next_kick_ok = now + RETRY_GAP
            else:
                next_kick_ok = now + RETRY_GAP
            continue
        # ---------------- normal LNS move (as lns_cone) --------
        cons = consumers_map(derivs)
        if rng.random() < 0.45:
            if rng.random() < 0.5:
                t = max(t for t in targets if t in derivs)
            else:
                t = rng.choice(targets)
            if t in starts or t not in derivs:
                continue
            cone = full_cone(derivs, t)
            if len(cone) > 64:
                root = rng.choice(sorted(cone))
                cone = ancestor_cone(derivs, root,
                                     rng.randint(12, 56))
        else:
            root = rng.choice(sorted(derivs))
            cone = ancestor_cone(derivs, root, rng.randint(8, 48))
        if not cone or len(cone) >= len(derivs):
            continue
        stats["attempts"] += 1
        res = _tear_and_repair(puzzle, derivs, cone, cons, starts,
                               deadline)
        if res is None:
            continue
        new_derivs, _removed, _u = res
        if len(new_derivs) >= len(derivs):
            continue
        if dag_levels(new_derivs, starts) is None:
            continue  # level rule should prevent this; assertion
        stats["accepted"] += 1
        derivs = new_derivs
        last_progress = time.time()
        prog, n = emit_judge(puzzle, derivs)
        if prog is not None and n < best_n:
            best_prog, best_n = prog, n
            best_peak = dfs_peak(puzzle, derivs)
            best_state = dict(derivs)
            stats["emit_wins"] += 1
    stats["dag_final"] = len(derivs)
    stats["best"] = best_n
    stats["peak_best"] = best_peak
    stats["wall"] = round(time.time() - t0, 1)
    if best_prog is not None:
        ok, _e, n = replay(puzzle, best_prog)
        if ok and n == best_n and n < bank_n:
            return best_prog, stats
    return None, stats
