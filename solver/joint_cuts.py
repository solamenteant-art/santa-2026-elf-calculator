#!/usr/bin/env python3
"""Position-preserving JOINT HELPER CUTS for Santa 2026
(breakthrough prototype #8; ref/BREAKTHROUGH-SYNTHESIS.md
candidate 8, Stream A transfer #5).

WHAT THIS IS. A local pass over the incumbent's VALUE-DAG.
Where repair.py tears out a contiguous window of the emitted
chain and lns_cone.py tears out a whole ancestor cone, a joint
cut tears out a tiny SET of helper values — a pair or a triple
mined for co-occurrence (helpers feeding the same consumers, a
helper together with its main consumer, siblings sharing an
operand) — and re-derives exactly those values JOINTLY from the
surviving DAG. The rest of the DAG is untouched, entry for entry.

Why joint: one-at-a-time rebuilds hold the other helpers fixed,
so a pair whose cheap derivations SHARE an intermediate neither
can use alone is a local optimum for every single-value pass.
The joint re-derivation runs one shared dictionary + one shared
memoised fragment search (lns_cone.ConeRepairer) over the whole
cut set, so an intermediate built for one member is free for
the others; and when a member's new derivation stops using its
old operands, orphaned subtrees die in the reachability prune —
a second win channel no window rebuild prices in.

POSITION / LEVEL DISCIPLINE. Re-derivation is governed by
lns_cone's LEVEL RULE: every incumbent value keys by its
incumbent DAG level (longest path from the starts); a
re-derivation of an incumbent value v may only use operands
keyed strictly below level(v); new intermediates key by
1 + max(operand keys). A re-derived member therefore re-enters
the DAG at exactly its incumbent level — its position — and the
merged graph is acyclic by construction (dag_levels() is still
run as an acceptance assertion). "Live values pinned" in the
source recipe is, in DAG terms, the surviving graph itself:
every value outside the cut keeps its derivation verbatim.

Acceptance: a cut is accepted into the working DAG iff all cut
members are re-derived and the pruned DAG is STRICTLY smaller.
Emission is lns_cone.emit_judge (DFS order + dyn eviction,
Belady / emit_rebuild fallbacks, DCE), judged ONLY by
validator.replay; the pass returns a program only when it is
replay-valid and strictly shorter than the bank program.

validator.py is never modified.
"""

import random
import sys
import time

sys.path.insert(0, ".")
from emitter2 import dag_levels, derivs_from_program  # noqa: E402
from lns_cone import ConeRepairer, build_dict_from, \
    consumers_map, emit_judge, full_cone  # noqa: E402

MAX_ATTEMPTS = 300         # distinct cut sets tried per puzzle
PAIR_SHARE = 0.7           # fraction of attempts spent on pairs


# ------------------------------------------------------------------
# Candidate mining
# ------------------------------------------------------------------

def mine_cuts(derivs, targets, rng, max_pairs=80, max_triples=40):
    """Rank candidate cut sets by co-occurrence. Returns
    (pairs, triples): lists of (frozenset S, shared_consumers)
    where shared_consumers counts consumers shared by at least
    two members of S. A pair qualifies if it shares a consumer,
    one consumes the other, or they share an operand; triples
    extend the best pairs with the helper sharing the most
    consumers with the pair."""
    cons = consumers_map(derivs)
    targets = set(targets)
    helpers = [v for v in derivs if cons.get(v)]
    cone_sz = {}

    def csz(v):
        if v not in cone_sz:
            cone_sz[v] = len(full_cone(derivs, v))
        return cone_sz[v]

    scored = []
    for i, u in enumerate(helpers):
        cu = cons[u]
        ou = {derivs[u][1], derivs[u][2]}
        for v in helpers[i + 1:]:
            shared = len(cu & cons[v])
            direct = 1 if (v in cu or u in cons[v]) else 0
            sib = 1 if (ou & {derivs[v][1], derivs[v][2]}) else 0
            if not (shared or direct or sib):
                continue
            # orphan potential: operands consumed ONLY by this
            # helper die if the joint fragment reroutes it
            excl = sum(1 for w in ou if cons.get(w) == {u}) \
                + sum(1 for w in {derivs[v][1], derivs[v][2]}
                      if cons.get(w) == {v})
            score = 3 * shared + 2 * direct + sib + excl
            # moderate cones preferred: penalise very large ones
            big = max(csz(u), csz(v))
            if big > 120:
                score -= 1
            scored.append((score, shared, frozenset((u, v))))
    scored.sort(key=lambda t: (-t[0], -t[1]))
    pairs = [(s, sh) for _sc, sh, s in scored[:max_pairs]]

    triples = []
    seen = set()
    for S, _sh in pairs[:12]:
        union_cons = set()
        for v in S:
            union_cons |= cons[v]
        best = None
        for w in helpers:
            if w in S:
                continue
            sh = sum(1 for v in S if cons[w] & cons[v])
            shared = len(cons[w] & union_cons)
            if not (sh or shared):
                continue
            key = (sh, shared, -csz(w))
            if best is None or key > best[0]:
                best = (key, w, shared)
        if best is not None:
            T = frozenset(set(S) | {best[1]})
            if T not in seen:
                seen.add(T)
                triples.append((T, best[2]))
    triples = triples[:max_triples]
    rng.shuffle(pairs)
    pairs.sort(key=lambda t: -t[1])  # stable: keeps shuffle within ties
    return pairs, triples


def prune_dead(derivs, targets, starts):
    """Keep only DAG nodes reachable from the targets."""
    keep = set()
    stack = [t for t in targets if t in derivs]
    while stack:
        v = stack.pop()
        if v in keep or v not in derivs:
            continue
        keep.add(v)
        stack.append(derivs[v][1])
        stack.append(derivs[v][2])
    return {v: derivs[v] for v in keep}


# ------------------------------------------------------------------
# The pass
# ------------------------------------------------------------------

def joint_cuts(puzzle, bank_program, seconds=60.0, seed=0):
    """Run joint helper cuts on one puzzle. Returns
    (best_program, stats); best_program is replay-valid and
    strictly shorter than bank_program, or None."""
    rng = random.Random(seed)
    starts = set(puzzle["starts"])
    targets = list(puzzle["targets"])
    bank_n = len(bank_program)
    stats = {"bank": bank_n, "dag0": None, "dag_final": None,
             "att_pair": 0, "att_triple": 0,
             "acc_pair": 0, "acc_triple": 0,
             "att_shared": [], "acc_shared": [],
             "best": bank_n, "best_kind": None, "wall": 0.0}
    derivs = derivs_from_program(puzzle, bank_program)
    if derivs is None:
        return None, stats
    stats["dag0"] = len(derivs)
    best_prog, best_n = None, bank_n
    deadline = time.time() + seconds
    t0 = time.time()
    attempts = 0
    tried = set()
    queue = []
    while attempts < MAX_ATTEMPTS and time.time() < deadline:
        if not queue:
            # (re-)mine from the CURRENT working DAG; after an
            # accept the co-occurrence structure has changed
            pairs, triples = mine_cuts(derivs, targets, rng)
            fresh = []
            pi = ti = 0
            while pi < len(pairs) or ti < len(triples):
                take_pair = ti >= len(triples) or (
                    pi < len(pairs)
                    and (len(fresh) == 0
                         or queue_pair_frac(fresh) < PAIR_SHARE))
                if take_pair:
                    fresh.append(("pair",) + pairs[pi])
                    pi += 1
                else:
                    fresh.append(("triple",) + triples[ti])
                    ti += 1
            queue = [q for q in fresh if q[1] not in tried]
            if not queue:
                break
        kind, S, shared = queue.pop(0)
        tried.add(S)
        if not S <= set(derivs):
            continue  # a member was pruned by an earlier accept
        attempts += 1
        stats["att_" + kind] += 1
        stats["att_shared"].append(shared)
        levels = dag_levels(derivs, starts)
        if levels is None:
            break
        surviving = {v: d for v, d in derivs.items() if v not in S}
        available = starts | set(surviving)
        dcost, dderiv = build_dict_from(
            available, puzzle["value_limit"], precious=set(S))
        repairer = ConeRepairer(puzzle, available, dcost, dderiv,
                                deadline, levels)
        union, unsolved = repairer.solve_partial(sorted(S))
        if unsolved or not union:
            continue
        new_derivs = dict(surviving)
        new_derivs.update(union)
        new_derivs = prune_dead(new_derivs, targets, starts)
        if len(new_derivs) >= len(derivs):
            continue
        if dag_levels(new_derivs, starts) is None:
            continue  # level rule should prevent this; assertion
        stats["acc_" + kind] += 1
        stats["acc_shared"].append(shared)
        derivs = new_derivs
        queue = []  # force a re-mine against the new DAG
        prog, n = emit_judge(puzzle, derivs)
        if prog is not None and n < best_n:
            best_prog, best_n = prog, n
            stats["best_kind"] = kind
    stats["dag_final"] = len(derivs)
    stats["best"] = best_n
    stats["wall"] = round(time.time() - t0, 1)
    if best_prog is not None:
        from validator import replay
        ok, _e, n = replay(puzzle, best_prog)
        if ok and n == best_n and n < bank_n:
            return best_prog, stats
    return None, stats


def queue_pair_frac(queue):
    if not queue:
        return 0.0
    return sum(1 for q in queue if q[0] == "pair") / len(queue)
