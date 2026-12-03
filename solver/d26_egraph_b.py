#!/usr/bin/env python3
"""D2-6 Round B engine — PRICE-BEFORE-INSERT witness search.

The D2-6 spike (ref/drawer2-d26-egraph-spike.md) found its Round B
wins (derivations of a pool value through ONE new intermediate
witness h) with an insert-first search inside saturate(): witnesses
entered the graph before any pricing existed, B1 alone exhausted
the 50,000-node budget on every puzzle, and of 5,708 priced Round B
equalities 5,702 priced at +1. The scoped full build
(ref/d26-rounda-pass-build.md) therefore files Round B ONLY in
price-before-insert form:

  * candidates are generated from the INCUMBENT side — values whose
    exclusive cone is >= 1 (the wins lived at cone >= 2) — by
    inverting each op around (result, pool operand) pairs and by
    self-pairs h op h, solving for the witness h;
  * a candidate exists only if h is derivable in one step from pool
    pairs (h in the Round A stash). The stash is a transient index:
    NOTHING is inserted into any graph to build it;
  * every candidate is priced EXACTLY (d26_egraph.Pricer — the
    D2-3 exclusive-cone law via ancestor bitsets, cross-checked)
    BEFORE any insertion; only priced delta <= -1 candidates are
    ever applied to a working DAG;
  * bounded lookahead: candidates sharing one witness can be
    re-priced jointly against a DAG where that single witness is
    present (its marginal cost drops to 0), one level deep.

This module adds the three ingredients the spike code does not
expose (build report, "Round B: NOT included"): (1) the stash as a
standalone product of the Round A enumeration, (2) incumbent-side
candidate generation, (3) an exclusive-cone primitive — exact
freed-set sizes from dominators over the derivation DAG.

d26_egraph.py is imported read-only and never modified; the Pricer,
verify_equality, needed_set, canon and prove_apply used here are
the spike's own. validator.py is never modified.
"""

import sys
import time
from math import isqrt

sys.path.insert(0, ".")
from d26_egraph import canon, needed_set, prove_apply  # noqa: E402
from emitter2 import dag_levels  # noqa: E402

OPS = ["+", "-", "*", "/"]


def build_stash(puzzle, derivs, wall_budget=120.0):
    """Round A enumeration WITHOUT insertion: every ordered pool
    pair x every op, legality proved from point intervals. Results
    landing outside the pool go to the transient stash (value ->
    canonical one-step derivation); results landing on a pool value
    are counted (they are Round A's equalities, not needed here).

    Returns (stash, stats). Mirrors d26_egraph.saturate's Round A
    loop semantics exactly; the only difference is that no EGraph
    is built and nothing is inserted anywhere."""
    t0 = time.time()
    starts = set(puzzle["starts"])
    limit = puzzle["value_limit"]
    pool = sorted(set(derivs) | starts)
    poolset = set(pool)
    stash = {}
    pair_results = 0
    round_a_landings = 0
    complete = True
    for x in pool:
        ix = (x, x)
        for y in pool:
            iy = (y, y)
            for op in OPS:
                r = prove_apply(op, ix, iy, limit)
                if r is None:
                    continue
                pair_results += 1
                v = r[0]
                if v in poolset:
                    if v in derivs:
                        round_a_landings += 1
                elif v not in stash:
                    stash[v] = canon(op, x, y)
        if time.time() - t0 > wall_budget:
            complete = False
            break
    stats = {
        "pool_values": len(pool),
        "pair_results_legal": pair_results,
        "round_a_landings": round_a_landings,
        "stash_size": len(stash),
        "stash_complete": complete,
        "stash_wall_s": round(time.time() - t0, 2),
    }
    return stash, stats


def exclusive_cones(puzzle, derivs):
    """Exact exclusive-cone (freed-set) sizes for every needed
    non-start value: excl[v] = number of needed values u != v such
    that EVERY consumer chain from u up to a target passes through
    v — exactly the values a replacement of v's derivation can
    free (before re-needing by the new derivation's operands,
    which the Pricer accounts exactly).

    Computed with dominators over the reversed derivation graph H
    (ROOT -> targets; w -> its operands). H is a DAG whose edges
    strictly decrease emitter2.dag_levels, so the dominator
    equations resolve in ONE pass in decreasing-level order:
    when a node is processed, all its H-predecessors (its
    consumers, plus ROOT for targets) already hold final sets."""
    starts = set(puzzle["starts"])
    need0 = needed_set(derivs, puzzle["targets"], starts)
    nodes = sorted(need0)
    idx = {v: i for i, v in enumerate(nodes)}
    root_bit = 1 << len(nodes)
    levels = dag_levels(derivs, starts)
    # H-predecessors of u = consumers of u within need0 (+ ROOT if
    # u is itself a target).
    preds = {v: set() for v in nodes}
    for w in nodes:
        _op, a, b = derivs[w]
        for u in (a, b):
            if u in idx:
                preds[u].add(w)
    targets = {t for t in puzzle["targets"] if t in idx}
    dom = {}
    for v in sorted(nodes, key=lambda u: -levels[u]):
        inter = None
        for p in preds[v]:
            inter = dom[p] if inter is None else inter & dom[p]
        if v in targets:
            inter = root_bit if inter is None else inter & root_bit
        dom[v] = (inter if inter is not None else 0) | (1 << idx[v])
    excl = {v: 0 for v in nodes}
    for u in nodes:
        d = dom[u]
        d &= ~(1 << idx[u])       # u itself is not freed by u
        d &= ~root_bit
        while d:
            lsb = d & -d
            excl[nodes[lsb.bit_length() - 1]] += 1
            d ^= lsb
    return excl, need0


def generate_candidates(puzzle, derivs, stash, excl, need0,
                        min_cone=1):
    """Incumbent-side Round B candidate generation. For every
    needed value v with excl[v] >= min_cone, solve for a witness
    h (one new intermediate, derivable in one step from pool
    pairs, i.e. h in stash) such that v = h op z, z op h, or
    h op h for a pool operand z. Returns (candidates, stats);
    each candidate is in d26_egraph.Pricer input form:
    {"v", "enode", "round": "B", "witness": (h, stash[h])}.
    Nothing is priced and nothing is inserted here."""
    starts = set(puzzle["starts"])
    limit = puzzle["value_limit"]
    pool = sorted(set(derivs) | starts)
    cands = []
    seen = set()  # (v, enode) dedupe (B1 vs B2 z == h, etc.)

    def offer(v, op, h, z, side, self_pair=False):
        if h < 1 or h == v or h not in stash:
            return
        if h == z and not self_pair:
            return  # B2 with h == z is a pool-only step (Round A)
        eh = stash[h]
        if eh[1] == v or eh[2] == v:
            return  # witness cone passes through v: cyclic
        args = (h, z) if side == "L" else (z, h)
        if prove_apply(op, (args[0], args[0]), (args[1], args[1]),
                       limit) is None:
            return
        e = canon(op, h, z) if side == "L" else canon(op, z, h)
        if (v, e) in seen:
            return
        seen.add((v, e))
        cands.append({"v": v, "enode": e, "round": "B",
                      "witness": (h, eh)})

    n_qualifying = 0
    for v in sorted(need0):
        if v not in derivs or excl.get(v, 0) < min_cone:
            continue
        n_qualifying += 1
        # B1: self-pairs h op h = v.
        if v % 2 == 0:
            offer(v, "+", v // 2, v // 2, "L", self_pair=True)
        h = isqrt(v)
        if h * h == v:
            offer(v, "*", h, h, "L", self_pair=True)
        if v == 1 and stash:
            # h / h = 1 for any h; offer the smallest stash witness
            offer(v, "/", min(stash), min(stash), "L",
                  self_pair=True)
        # B2: invert each op around (result v, pool operand z).
        for z in pool:
            if z == v:
                continue
            if v > z:
                offer(v, "+", v - z, z, "L")        # h + z
            if v + z <= limit:
                offer(v, "-", v + z, z, "L")        # h - z
            if z > v:
                offer(v, "-", z - v, z, "R")        # z - h
            if z != 0 and v % z == 0:
                offer(v, "*", v // z, z, "L")       # h * z
            if v * z <= limit:
                offer(v, "/", v * z, z, "L")        # h / z
            if v != 0 and z % v == 0:
                offer(v, "/", z // v, z, "R")       # z / h
    stats = {
        "qualifying_values": n_qualifying,
        "candidates_generated": len(cands),
        "distinct_witnesses": len({c["witness"][0] for c in cands}),
    }
    return cands, stats
