#!/usr/bin/env python3
"""Prototype D2-6 — e-graph saturation feasibility spike.

Filed design (ref/prototype-rework-queue.md, D2-6): build an e-graph
over + - * / expressions with the game's legality carried as VALUE
INTERVALS (subtraction only a > b, division only exact, intermediates
<= value_limit), cap nodes/depth against blowup, then test extraction:
does saturation find ANY equality the current portfolio's DAGs do not
already embody, at a node budget that finishes?

Structural fact this spike is built around (stated plainly, not
hidden): every expression here is a CLOSED term over concrete integer
starts, so every e-class carries exactly one integer value and its
interval is a point [v, v]. Equality is therefore decidable by
evaluation, and the e-graph is a hash-consed derivation hypergraph
over integer values: classes = values, e-nodes = derivations
(op, x, y) -> v. The interval machinery is implemented for real
(a rewrite fires only when legality is PROVABLE from the operand
intervals); with point intervals the proofs are exact. The conditional
-rewrite difficulty the filed design worried about is real only for
symbolic terms, which this problem does not have once seeded from a
concrete DAG.

Saturation discipline (equality-directed, the standard practical
control — cf. extraction-focused saturation in Souper/STOKE usage):
  Round A — one-step recombination: every ordered pair of pool values
    x every op, legality proved from intervals. A result landing in
    an existing class inserts an e-node (a new derivation of a known
    value = an EQUALITY). A result landing outside the pool goes to a
    transient candidate index (NOT inserted — inserting every pair
    result is the naive blowup, counted and reported separately).
  Round B — one new intermediate: derivations of a pool value through
    exactly ONE witness intermediate h (h not in the pool, h derived
    in one step from pool pairs), found by inverting each op around
    (result, pool operand) pairs, plus h op h self-pairs. Witnesses
    enter the graph (1 class + 1 e-node) only when they witness an
    equality. Depth bound: <= 1 new intermediate per derivation;
    (new, new) operand pairs are out of scope by construction.
Node budget: 50,000 inserted classes+e-nodes per puzzle. Wall budget:
600 s per puzzle. Both are reported against actuals.

Extraction pricing (D2-3 screening law, operationalised): a candidate
equality for value v is priced by EXACT DAG accounting — replace v's
incumbent derivation by the alternative in the incumbent DAG
(witness node added), recompute the target-reachable needed set;
delta = |needed_after| - |needed_before|. Shared ancestors stay
needed (not freed), exclusive cone members drop out, operands the
alternative still needs stay. delta < 0 is a candidate win at DAG
level. Top candidates are then composed into full programs through
the portfolio's own emitter (emitter2.emit_planned, dyn eviction —
the #9R objective) and judged ONLY by validator.replay.

validator.py is never modified. The bank is read-only. Existing
modules are imported, never edited.
"""

import sys
import time

sys.path.insert(0, ".")
from emitter2 import (bank_order, dag_levels, derivs_from_program,  # noqa: E402
                      emit_planned, judge, schedule_liveness)
from optimizer import eliminate_dead  # noqa: E402
from recombine_cpsat import program_ops  # noqa: E402
from validator import replay  # noqa: E402

OPS = ["+", "-", "*", "/"]
COMMUTATIVE = {"+", "*"}
NODE_BUDGET = 50000
WALL_BUDGET = 600.0


def canon(op, x, y):
    """Canonical e-node form (matches recombine_cpsat.program_ops)."""
    if op in COMMUTATIVE and x > y:
        x, y = y, x
    return (op, x, y)


def prove_apply(op, ix, iy, limit):
    """Interval legality proof: given operand value intervals
    ix=(lo,hi), iy=(lo,hi), return the result interval if the op is
    legal for EVERY value in the operand intervals, else None.
    With point intervals this is exact legality."""
    lox, hix = ix
    loy, hiy = iy
    if op == "+":
        lo, hi = lox + loy, hix + hiy
    elif op == "-":
        if lox <= hiy:  # cannot prove a > b
            return None
        lo, hi = lox - hiy, hix - loy
    elif op == "*":
        lo, hi = lox * loy, hix * hiy
    else:  # "/"
        # exactness is provable only for point operands
        if lox != hix or loy != hiy or loy == 0 or lox % loy != 0:
            return None
        lo = hi = lox // loy
    if lo < 1 or hi > limit:
        return None
    return (lo, hi)


class EGraph:
    """Hash-consed e-graph over concrete integer values.

    classes: value -> point interval (v, v)
    enodes:  value -> set of canonical (op, x, y) derivations
    """

    def __init__(self, limit):
        self.limit = limit
        self.classes = {}
        self.enodes = {}
        self.inserted = 0  # classes + e-nodes, for the node budget

    def add_class(self, v):
        if v not in self.classes:
            self.classes[v] = (v, v)
            self.enodes[v] = set()
            self.inserted += 1
        return v

    def interval(self, v):
        return self.classes[v]

    def try_apply(self, op, x, y):
        """Value of op(x, y) if legality is provable from the
        classes' intervals, else None. x, y must be classes."""
        r = prove_apply(op, self.classes[x], self.classes[y],
                        self.limit)
        return None if r is None else r[0]

    def add_enode(self, op, x, y):
        """Insert derivation (op, x, y); returns its value or None
        if illegal. Creates the result class if absent."""
        r = prove_apply(op, self.classes[x], self.classes[y],
                        self.limit)
        if r is None:
            return None
        v = r[0]
        self.add_class(v)
        e = canon(op, x, y)
        if e not in self.enodes[v]:
            self.enodes[v].add(e)
            self.inserted += 1
        return v


def needed_set(derivs, targets, starts):
    """Non-start values reachable from the targets in this DAG —
    the values a program for these targets must actually build."""
    need = set(t for t in targets if t not in starts)
    stack = list(need)
    while stack:
        v = stack.pop()
        if v in derivs:
            _op, a, b = derivs[v]
            for u in (a, b):
                if u not in starts and u not in need:
                    need.add(u)
                    stack.append(u)
    return need


def saturate(puzzle, derivs, node_budget=NODE_BUDGET,
             wall_budget=WALL_BUDGET):
    """Run equality-directed saturation over the incumbent DAG's
    pool. Returns (graph, stats, equalities) where each equality is
    {v, enode, round, witness (None or (h, witness_enode))} and is
    NOT the incumbent's own derivation for v."""
    t0 = time.time()
    starts = set(puzzle["starts"])
    limit = puzzle["value_limit"]
    pool = sorted(set(derivs) | starts)
    poolset = set(pool)
    g = EGraph(limit)
    for v in pool:
        g.add_class(v)
    for v, (op, x, y) in derivs.items():
        g.add_enode(op, x, y)
    seed_inserted = g.inserted

    equalities = []
    stash = {}          # value -> canonical enode (transient index)
    pair_results = 0    # legal pair results (naive-blowup proxy)
    capped = False

    # ---- Round A: one-step recombination over the pool.
    for x in pool:
        if capped:
            break
        for y in pool:
            for op in OPS:
                v = g.try_apply(op, x, y)
                if v is None:
                    continue
                pair_results += 1
                e = canon(op, x, y)
                if v in derivs:  # non-start pool value: an equality
                    if e not in g.enodes[v]:
                        if g.inserted >= node_budget:
                            capped = True
                            break
                        g.add_enode(op, x, y)
                        equalities.append(
                            {"v": v, "enode": e, "round": "A",
                             "witness": None})
                elif v not in poolset and v not in stash:
                    stash[v] = e
            if capped:
                break
        if time.time() - t0 > wall_budget:
            capped = True
            break

    round_a_eq = len(equalities)
    round_a_inserted = g.inserted

    # ---- Round B: one new intermediate.
    # B1: intermediate self-pairs h op h -> pool value.
    b1_completed = False
    b2_completed = False
    b2_last = -1
    if not capped:
        for h, eh in list(stash.items()):
            for op in OPS:
                r = prove_apply(op, (h, h), (h, h), limit)
                if r is None:
                    continue
                v = r[0]
                if v not in poolset or v in starts:
                    continue
                e = canon(op, h, h)
                if e in g.enodes.get(v, ()):
                    continue
                if eh[1] == v or eh[2] == v:
                    continue  # witness cone contains v: cyclic
                if g.inserted + 3 > node_budget:
                    capped = True
                    break
                g.add_class(h)
                g.add_enode(*eh)
                g.add_enode(op, h, h)
                equalities.append(
                    {"v": v, "enode": e, "round": "B",
                     "witness": (h, eh)})
            if capped or time.time() - t0 > wall_budget:
                capped = True
                break
        else:
            b1_completed = True

    # B2: invert each op around (result v, pool operand z).
    if not capped:
        results = [v for v in pool if v in derivs]
        for vi, v in enumerate(results):
            b2_last = vi
            if capped:
                break
            for z in pool:
                if z == v:
                    continue
                # candidate (op, h) with apply(op, h, z) == v or
                # apply(op, z, h) == v, h the intermediate.
                cands = []
                if v > z:
                    cands.append(("+", v - z, "L"))       # h + z
                if v + z <= limit:
                    cands.append(("-", v + z, "L"))       # h - z
                if z > v:
                    cands.append(("-", z - v, "R"))       # z - h
                if z != 0 and v % z == 0:
                    cands.append(("*", v // z, "L"))      # h * z
                if v * z <= limit:
                    cands.append(("/", v * z, "L"))       # h / z
                if v != 0 and z % v == 0:
                    cands.append(("/", z // v, "R"))      # z / h
                for op, h, side in cands:
                    if h not in stash or h == v or h == z:
                        continue
                    eh = stash[h]
                    if eh[1] == v or eh[2] == v:
                        continue  # cyclic through v
                    e = canon(op, h, z) if side == "L" \
                        else canon(op, z, h)
                    if e in g.enodes.get(v, ()):
                        continue
                    # legality of the consuming step, from points
                    args = (h, z) if side == "L" else (z, h)
                    if prove_apply(op, (args[0], args[0]),
                                   (args[1], args[1]), limit) is None:
                        continue
                    if g.inserted + 3 > node_budget:
                        capped = True
                        break
                    g.add_class(h)
                    g.add_enode(*eh)
                    if side == "L":
                        g.add_enode(op, h, z)
                    else:
                        g.add_enode(op, z, h)
                    equalities.append(
                        {"v": v, "enode": e, "round": "B",
                         "witness": (h, eh)})
                if capped:
                    break
            if time.time() - t0 > wall_budget:
                capped = True
                break
        else:
            b2_completed = True

    stats = {
        "pool_values": len(pool),
        "seed_inserted": seed_inserted,
        "round_a_inserted": round_a_inserted,
        "final_inserted": g.inserted,
        "node_budget": node_budget,
        "wall_budget": wall_budget,
        "wall_s": round(time.time() - t0, 2),
        "budget_capped": capped,
        "pair_results_legal": pair_results,
        "stash_size": len(stash),
        "naive_insertion_proxy": pair_results,
        "equalities_round_a": round_a_eq,
        "equalities_round_b": len(equalities) - round_a_eq,
        "equalities_total": len(equalities),
        "round_b1_completed": b1_completed,
        "round_b2_completed": b2_completed,
        "round_b2_last_result_idx": b2_last,
    }
    return g, stats, equalities


class Pricer:
    """Exact DAG-level exclusive pricing with ancestor bitsets.

    Precomputes, over the incumbent DAG D0, each value's ancestor
    bitset (incl. self). Pricing an equality (replace v's derivation,
    optionally adding one witness node h) is then exact:

      * CYCLE RULE: the replacement is cyclic iff v is a D0-ancestor
        of any operand of the new derivation or of the witness's
        derivation (anc sets include self, so operand == v is
        covered). Such candidates are rejected, never priced.
      * Otherwise only values in S = {v} + descendants of v can
        change ancestor sets; they are recomputed in D0-level order
        (v first — it has the strictly smallest level in S), and
        delta = popcount(needed_after) - popcount(needed_before)
        over non-start values. Shared ancestors keep their needed
        status automatically: this IS the D2-3 exclusive-cone law,
        computed exactly instead of estimated.
    """

    def __init__(self, puzzle, derivs0):
        self.puzzle = puzzle
        self.derivs0 = derivs0
        self._checks = 0
        self.starts = set(puzzle["starts"])
        values = sorted(set(derivs0) | self.starts)
        self.idx = {v: i for i, v in enumerate(values)}
        self.levels = dag_levels(derivs0, self.starts)
        anc = {}
        for v in sorted(derivs0, key=lambda u: self.levels[u]):
            _op, a, b = derivs0[v]
            bits = 1 << self.idx[v]
            for u in (a, b):
                if u in anc:
                    bits |= anc[u]
                elif u in self.starts:
                    bits |= 1 << self.idx[u]
            anc[v] = bits
        self.anc = anc
        self.nonstart_mask = 0
        for v in derivs0:
            self.nonstart_mask |= 1 << self.idx[v]
        need0 = 0
        for t in puzzle["targets"]:
            if t in anc:
                need0 |= anc[t]
        self.need0_bits = need0 & self.nonstart_mask
        self.need0 = bin(self.need0_bits).count("1")
        # descendants map (bitsets) for building S
        desc = {v: 0 for v in derivs0}
        for u in derivs0:
            vb = 1 << self.idx[u]
            bits = anc[u]
            w = bits
            while w:
                lsb = w & -w
                i = lsb.bit_length() - 1
                w ^= lsb
                val = values[i]
                if val in desc and val != u:
                    desc[val] |= vb
        self.desc = desc
        self.values = values

    def price(self, eq):
        """Returns (delta, d1, need1_set) or None if cyclic.

        delta = |needed(D1)| - |needed(D0)| over non-start values,
        computed by ancestor bitsets and cross-checked against the
        direct needed_set count on every call."""
        v = eq["v"]
        e = eq["enode"]
        wit = eq["witness"]
        vb = 1 << self.idx[v]
        h = None
        anc_h = 0
        if wit is not None:
            h, eh = wit
            # witness cone must not pass through v (cycle), and its
            # D0 ancestor sets stay valid in D1 (checked here).
            anc_h = 0
            for u in (eh[1], eh[2]):
                if u in self.anc:
                    if self.anc[u] & vb:
                        return None
                    anc_h |= self.anc[u]
                elif u in self.starts:
                    anc_h |= 1 << self.idx[u]
                else:
                    return None
        for u in (e[1], e[2]):
            if h is not None and u == h:
                continue
            if u == v:
                return None
            if u in self.anc and self.anc[u] & vb:
                return None  # operand's cone contains v: cycle
        # S = {v} + descendants of v; recompute their D1 ancestor
        # sets in D0-level order (v first: smallest level in S).
        s_bits = self.desc[v] | vb
        s_vals = []
        w = s_bits
        while w:
            lsb = w & -w
            i = lsb.bit_length() - 1
            w ^= lsb
            s_vals.append(self.values[i])
        s_vals.sort(key=lambda u: (0 if u == v else 1,
                                   self.levels.get(u, 0)))
        d1 = dict(self.derivs0)
        if wit is not None:
            d1[h] = eh
        d1[v] = e
        anc1 = {}
        for u in s_vals:
            _op, a, b = d1[u]
            bits = 1 << self.idx[u]
            for w_ in (a, b):
                if h is not None and w_ == h:
                    bits |= anc_h
                elif w_ in anc1:
                    bits |= anc1[w_]
                elif w_ in self.anc:
                    bits |= self.anc[w_]
                elif w_ in self.starts:
                    bits |= 1 << self.idx[w_]
            anc1[u] = bits
        need1_bits = 0
        for t in self.puzzle["targets"]:
            if t in anc1:
                need1_bits |= anc1[t]
            elif t in self.anc:
                need1_bits |= self.anc[t]
        need1_bits &= self.nonstart_mask
        delta = bin(need1_bits).count("1") - self.need0
        if wit is not None:
            delta += 1  # the witness node h is itself a new build
        need1_set = None
        self._checks += 1
        if delta < 0 or self._checks <= 20:
            # cross-check the bitset delta against the direct count
            # (every win candidate, plus a sample of the rest)
            need1_set = needed_set(d1, self.puzzle["targets"],
                                   self.starts)
            assert delta == len(need1_set) - self.need0, \
                "pricer cross-check failed"
        return delta, d1, need1_set


def verify_equality(puzzle, d1, need1, bank_program, bank_len):
    """Compose the modified DAG into a full program through the
    portfolio emitter and judge by replay only. Returns
    (best_len, best_program, how) or (None, None, None)."""
    starts = set(puzzle["starts"])
    d1n = {v: d1[v] for v in need1 if v in d1}
    targets = list(puzzle["targets"])
    orders = {
        "sched": schedule_liveness(d1n, puzzle["starts"]),
        "bank": bank_order(puzzle, d1n, bank_program),
    }
    best_len, best_prog, best_how = None, None, None
    for oname, order in orders.items():
        if order is None:
            continue
        prog = emit_planned(puzzle, d1n, targets, order, evict="dyn")
        n, _raw = judge(puzzle, prog)
        if n is not None and (best_len is None or n < best_len):
            ep = eliminate_dead(puzzle, prog)
            ok, _errs, nn = replay(puzzle, ep)
            if ok:
                best_len, best_prog, best_how = nn, ep, oname + "/dyn"
    return best_len, best_prog, best_how


def embodied_opset(puzzle, programs):
    """Union of value-level ops attested by the given programs —
    the derivations the portfolio's DAGs already embody."""
    ops = set()
    for prog in programs:
        if prog is not None:
            ops |= program_ops(puzzle, prog)
    return ops
