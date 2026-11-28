#!/usr/bin/env python3
"""Backward dictionary search constructor for Santa 2026 (breakthrough
prototype #2; ref/BREAKTHROUGH-SYNTHESIS.md candidate 2).

WHAT THIS IS. Every other constructor in the solver is FORWARD:
Bos-Coster reduces the largest target by inserting smaller
intermediates, the baseline builds each target bottom-up. This one
works BACKWARD from the targets over INVERSE operations, seeded by a
forward dictionary — the architecture of the best public notebooks
(Tony Li / konbu17) and the missing half of our stack:

- Forward DICTIONARY: every value reachable from the starts within a
  small op budget (BFS by exact instruction cost, budget <= 4), each
  with its cheapest derivation. An explicit small-integer ladder
  (1..64 by a binary addition chain on top of 1 = s/s) is seeded with
  honest costs, because the pure BFS prices rung k at ~2k-1 and the
  ladder is shared infrastructure every big target draws on.
- Backward DECOMPOSITION, greedy with an estimated-cost ranking (the
  Tony Li beam shape, depth-1 greedy instead of a beam): to build v,
  rank the inverse-operation moves by a cheap factorisation-free
  estimate of the children (exact for starts/committed/dictionary,
  else the binary-method bound), build the top few, and keep the
  fragment that is actually shortest:
    v = a * b        -> factor pairs of v (Pollard-rho divisors)
    v = q * a +/- r  -> signed quotient/remainder against ANCHOR
                        values (dictionary/committed values of cost
                        <= 3, plus starts); recurse on q and r
    v = a + r        -> the q == 1 case of the above
  The binary method is also an explicit decomposition candidate, so
  decompose() always terminates with a valid fragment. Overshoot
  moves that recurse on LARGER values (v = (v+b) - b, v = (v*b)/b)
  are deliberately NOT in the move set: an exhaustive version of
  this search blew up exactly there (see the prototype report);
  they are a noted scope cut, not an oversight.
- Sharing: targets are processed largest-first; anything already
  committed to the puzzle's shared DAG costs 0 for later targets,
  and est() knows it. A decomposition's true cost is the size of the
  union of new DAG nodes, so sharing inside one tree is exact too.
- The union DAG is emitted through boscoster.emit_unpinned (DFS
  order first, sorted order as fallback), DCE'd, and judged ONLY by
  validator.replay.

Returns None when emission exceeds the 48-register liveness budget
in both orders, or the result cannot beat max_len. (Decomposition
itself cannot fail: the binary fallback always produces a fragment.)
"""

import sys
import time

sys.path.insert(0, ".")
from baseline import divisors  # noqa: E402  (Pollard-rho factorisation)
from boscoster import dfs_chain, emit_unpinned  # noqa: E402
from optimizer import eliminate_dead  # noqa: E402
from validator import replay  # noqa: E402

INF = float("inf")
ANCHOR_MAX = 1 << 22        # anchors must be <= this (quotient stays big)
ANCHOR_COST = 3             # anchors must cost <= this in the dictionary
DICT_LEVEL_CAP = 25000      # values kept per BFS cost level
LADDER_MAX = 64
EST_DEPTH = 8               # recursion depth of the cost estimate
EST_ANCHORS = 24            # anchors the estimate looks at (cheapest)


def _apply(op, a, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b if a > b else None
    if op == "*":
        return a * b
    if b and a % b == 0:
        return a // b
    return None


def _ladder(limit, first_start):
    """Derivations + costs for 1..LADDER_MAX via a binary addition
    chain on top of 1 = s/s. Returns (cost, deriv) dicts covering the
    ladder values only; costs are honest instruction counts."""
    cost = {1: 1}
    deriv = {1: ("/", first_start, first_start)}
    n = LADDER_MAX
    bits = bin(n)[3:]
    cur = 1
    for bit in bits:
        nxt = cur * 2
        if nxt not in deriv:
            deriv[nxt] = ("+", cur, cur)
            cost[nxt] = cost[cur] + 1
        cur = nxt
        if bit == "1":
            nxt = cur + 1
            if nxt not in deriv:
                deriv[nxt] = ("+", cur, 1)
                cost[nxt] = cost[cur] + 1
            cur = nxt
    for k in range(2, LADDER_MAX + 1):
        if k in deriv:
            continue
        best = None
        for j in range(1, k):
            if j in deriv and (k - j) in deriv:
                c = cost[j] + cost[k - j] + 1
                if best is None or c < best[0]:
                    best = (c, ("+", j, k - j))
        if best is not None:
            cost[k], deriv[k] = best
    return {k: c for k, c in cost.items() if k <= limit}, \
        {k: d for k, d in deriv.items() if k <= limit}


def build_dictionary(puzzle, max_cost=4):
    """Forward BFS by exact cost from the starts, plus the seeded
    ladder. Returns (cost, deriv): value -> cheapest instruction
    count / (op, a, b) derivation with operands of strictly smaller
    total cost (so fragments expand acyclically)."""
    starts = list(puzzle["starts"])
    limit = puzzle["value_limit"]
    targets = set(puzzle["targets"])
    cost = {s: 0 for s in starts}
    deriv = {}
    lcost, lderiv = _ladder(limit, starts[0])
    for v, c in lcost.items():
        if v not in cost or c < cost[v]:
            cost[v] = c
            deriv[v] = lderiv[v]
    by_cost = {}
    for v, c in cost.items():
        by_cost.setdefault(c, []).append(v)
    for level in range(1, max_cost + 1):
        cand = {}
        for ci in range(level):
            cj = level - 1 - ci
            if cj < ci:
                continue
            A = by_cost.get(ci, [])
            B = by_cost.get(cj, [])
            if not A or not B:
                continue
            for ii, a in enumerate(A):
                for jj, b in enumerate(B):
                    if ci == cj and jj < ii:
                        continue
                    for op in ("+", "*"):
                        r = _apply(op, a, b)
                        if r is not None and 1 <= r <= limit \
                                and r not in cost and r not in cand:
                            cand[r] = (op, a, b)
                    for op, x, y in (("-", a, b), ("-", b, a),
                                     ("/", a, b), ("/", b, a)):
                        r = _apply(op, x, y)
                        if r is not None and 1 <= r <= limit \
                                and r not in cost and r not in cand:
                            cand[r] = (op, x, y)
        if not cand:
            break
        keep = sorted(cand)
        if len(keep) > DICT_LEVEL_CAP:
            precious = [v for v in keep if v in targets]
            keep = sorted(set(keep[:DICT_LEVEL_CAP]) | set(precious))
        for v in keep:
            cost[v] = level
            deriv[v] = cand[v]
        by_cost[level] = keep
    return cost, deriv


def _binary_fragment(v):
    """Fragment building v from 1 by the binary method (derivations
    for every prefix value; 1 itself is the caller's dictionary
    business — the fragment includes it via the ladder deriv)."""
    frag = {}
    prefixes = [1]
    cur = 1
    for bit in bin(v)[3:]:
        cur *= 2
        prefixes.append(cur)
        if bit == "1":
            cur += 1
            prefixes.append(cur)
    prev = 1
    for x in prefixes[1:]:
        if x == prev * 2:
            frag[x] = ("+", prev, prev)
        else:
            frag[x] = ("+", prev, 1)
        prev = x
    return frag


class _Solver:
    def __init__(self, puzzle, dict_cost, dict_deriv, deadline):
        self.starts = set(puzzle["starts"])
        self.limit = puzzle["value_limit"]
        self.dict_cost = dict_cost
        self.dict_deriv = dict_deriv
        self.committed = {}          # value -> (op, a, b), the shared DAG
        self.deadline = deadline
        self.anchors_cached = []
        self.anchors_ranked = []     # [(anchor, cheap(anchor))]
        self.decomp_memo = {}        # per-target decompose() cache
        self.cheap_memo = {}         # per-target cheap() cache
        self.calls = 0               # decompose() calls this target

    # -- dictionary fragment: all dict nodes needed for v, minus
    #    starts and committed nodes.
    def dict_fragment(self, v):
        frag = {}
        stack = [v]
        while stack:
            x = stack.pop()
            if x in self.starts or x in self.committed or x in frag:
                continue
            d = self.dict_deriv.get(x)
            if d is None:
                return None
            frag[x] = d
            stack.append(d[1])
            stack.append(d[2])
        return frag

    def anchors(self):
        anch = set()
        for v, c in self.dict_cost.items():
            if c <= ANCHOR_COST and 2 <= v <= ANCHOR_MAX:
                anch.add(v)
        for v in self.committed:
            if 2 <= v <= ANCHOR_MAX:
                anch.add(v)
        anch |= {s for s in self.starts if 2 <= s <= ANCHOR_MAX}
        return sorted(anch, key=lambda v: (self.dict_cost.get(v, 99), v))[:384]

    def _bin_est(self, v):
        return 1 + (v.bit_length() - 1) + (v.bit_count() - 1)

    def cheap(self, v):
        """Factorisation-free ranking estimate of v's marginal cost:
        exact for starts/committed (0) and dictionary values, else
        the binary-method bound. Used ONLY to rank candidate moves;
        the true fragment length arbitrates among the finalists.
        Memoised per target — the QR ranking loop calls this ~2,300
        times per node over heavily repeating remainders/quotients,
        and unmemoised it was the profile's #1 hot spot by far."""
        if v in self.starts or v in self.committed:
            return 0
        c = self.cheap_memo.get(v)
        if c is not None:
            return c
        c = self.dict_cost.get(v)
        if c is None:
            c = self._bin_est(v)
        self.cheap_memo[v] = c
        return c

    def decompose(self, v, stack):
        """Greedy backward decomposition of v. Returns a fragment
        (value -> derivation) of NEW nodes including v, or {} when v
        is already available. Always succeeds (binary fallback).
        Results are memoised per target: a fragment computed under
        any stack is a self-contained valid decomposition of v, and
        `committed` does not change during one target's search, so
        reuse is sound. Without the memo, candidate evaluation is a
        branching tree (~10 candidates x depth) and times out."""
        if v in self.starts or v in self.committed:
            return {}
        if v in self.decomp_memo:
            return self.decomp_memo[v]
        if v in self.dict_cost:
            frag = self.dict_fragment(v)
            if frag is not None:
                self.decomp_memo[v] = frag
                return frag
        if v in stack:
            frag = self.dict_fragment(1) or {}
            frag = dict(frag)
            frag.update(_binary_fragment(v))
            return frag
        self.calls += 1
        if (self.calls & 511) == 0 and self.deadline is not None \
                and time.time() > self.deadline:
            # per-puzzle budget exhausted: binary fallback keeps the
            # result valid (just longer) instead of failing the target
            frag = self.dict_fragment(1) or {}
            frag = dict(frag)
            frag.update(_binary_fragment(v))
            return frag
        stack = stack | {v}
        best = None  # (estimated total, fragment)

        def consider(frag):
            nonlocal best
            if frag is None:
                return
            if best is None or len(frag) < len(best):
                best = frag

        # binary fallback (always available, honestly priced)
        bf = self.dict_fragment(1) or {}
        merged = dict(bf)
        merged.update(_binary_fragment(v))
        best = merged

        # factor moves (one factorisation of v itself per node;
        # baseline.divisors caches it)
        if v >= 4:
            try:
                divs = divisors(v)
            except Exception:
                divs = []
            scored = []
            for d in divs:
                if d < 2 or d * d > v:
                    continue
                e = v // d
                scored.append((self.cheap(d) + self.cheap(e), d, e))
            scored.sort()
            for _s, d, e in scored[:3]:
                fa = self.decompose(d, stack)
                fb = self.decompose(e, stack)
                merged = dict(fa)
                merged.update(fb)
                merged[v] = ("*", d, e)
                consider(merged)

        # quotient/remainder moves against anchors, ranked by the
        # factorisation-free estimate; true fragment length decides
        cand = []
        for a, ca in self.anchors_ranked:
            if a >= v:
                continue
            q, r = divmod(v, a)
            if q >= 2 and r:
                cand.append((self.cheap(q) + self.cheap(r) + ca,
                             a, q, r, 1))
            q2 = q + 1
            r2 = q2 * a - v
            if q >= 2 and 0 < r2 < a and q2 * a <= self.limit:
                cand.append((self.cheap(q2) + self.cheap(r2) + ca,
                             a, q2, r2, -1))
            if q == 1 and r:
                cand.append((self.cheap(r) + ca, a, 1, r, 0))
        cand.sort()
        for _s, a, q, r, sign in cand[:3]:
            fa = self.decompose(a, stack)
            fr = self.decompose(r, stack)
            if sign == 0:
                merged = dict(fa)
                merged.update(fr)
                merged[v] = ("+", a, r)
                consider(merged)
                continue
            fq = self.decompose(q, stack)
            prod = q * a
            merged = dict(fq)
            merged.update(fa)
            merged.update(fr)
            if prod not in self.committed and prod not in self.starts \
                    and prod not in merged:
                merged[prod] = ("*", q, a)
            merged[v] = ("+" if sign > 0 else "-", prod, r)
            consider(merged)
        self.decomp_memo[v] = best
        return best


def emit_rebuild(puzzle, derivs, targets, cap=4096):
    """Chain -> program via a 48-register Belady allocator WITH
    rebuild-on-demand (the Tony Li / konbu17 allocator shape):
    starts are pinned (they have no derivation), any other value
    evicted before a later use is simply re-emitted from its
    derivation, charged honestly in the program length. Needed
    because a shared backward DAG's liveness (~63 on scored_0001)
    exceeds 48 — emit_unpinned fails outright there. Returns None
    if the program would exceed `cap` instructions or an eviction
    finds every register protected/pinned."""
    nreg = puzzle["registers"]
    starts = list(puzzle["starts"])
    if len(starts) > nreg:
        return None
    order = [v for v, _op, _a, _b in dfs_chain(derivs, targets)]
    uses = {}
    for idx, (val, op, va, vb) in enumerate(
            [(v, *derivs[v]) for v in order]):
        uses.setdefault(va, []).append(idx)
        uses.setdefault(vb, []).append(idx)
    reg_of = {}
    regs = [None] * nreg
    for i, v in enumerate(starts):
        regs[i] = v
        reg_of[v] = i
    free = list(range(len(starts), nreg))
    pinned = set(starts)
    prog = []
    pos = [0]  # current top-level chain index (for Belady next-use)

    def next_use(v):
        for u in uses.get(v, []):
            if u >= pos[0]:
                return u
        return 1 << 62

    def alloc(protect):
        if free:
            return free.pop()
        cand, far = None, -1
        for v, r in reg_of.items():
            if v in pinned or v in protect:
                continue
            nu = next_use(v)
            if nu > far:
                far, cand = nu, v
        if cand is None:
            return None
        dest = reg_of.pop(cand)
        regs[dest] = None
        return dest

    def ensure(v, protect):
        if v in reg_of:
            return reg_of[v]
        if v not in derivs:
            return None
        return emit_node(v, protect)

    def emit_node(v, protect):
        op, a, b = derivs[v]
        ra = ensure(a, protect | {b})
        if ra is None:
            return None
        rb = ensure(b, protect | {a})
        if rb is None:
            return None
        dest = alloc(protect | {a, b})
        if dest is None:
            return None
        prog.append([op, reg_of[a], reg_of[b], dest])
        if len(prog) > cap:
            return None
        regs[dest] = v
        reg_of[v] = dest
        return dest

    for idx, v in enumerate(order):
        pos[0] = idx
        if v in reg_of:
            continue
        if emit_node(v, set()) is None:
            return None
    return prog


def build_backward(puzzle, max_len=None, dict_budget=4, seconds=None,
                   node_budget=None):
    """Backward dictionary construction for one puzzle. Returns a
    replay-valid program or None (see module docstring).
    node_budget is accepted for CLI compatibility with the other
    passes; the greedy constructor does not use it."""
    starts = list(puzzle["starts"])
    targets = sorted(set(puzzle["targets"]))
    if not starts:
        return None
    t_end = time.time() + seconds if seconds else None
    dict_cost, dict_deriv = build_dictionary(puzzle, max_cost=dict_budget)
    solver = _Solver(puzzle, dict_cost, dict_deriv, t_end)
    for t in sorted(targets, reverse=True):
        if t in solver.starts or t in solver.committed:
            continue
        solver.anchors_cached = solver.anchors()
        solver.cheap_memo = {}
        solver.anchors_ranked = [(a, solver.cheap(a))
                                 for a in solver.anchors_cached]
        solver.decomp_memo = {}
        solver.calls = 0
        frag = solver.decompose(t, frozenset())
        if frag:
            solver.committed.update(frag)
        if max_len is not None and len(solver.committed) >= max_len:
            return None
        # note: no deadline abort here — decompose() degrades to the
        # binary fallback past the deadline, so the puzzle still
        # returns a valid program instead of failing outright
    derivs = dict(solver.committed)
    if not derivs:
        return None
    prog = emit_unpinned(puzzle, dfs_chain(derivs, targets))
    if prog is None:
        chain = [(v, op, a, b) for v, (op, a, b) in sorted(derivs.items())]
        prog = emit_unpinned(puzzle, chain)
    if prog is None:
        prog = emit_rebuild(puzzle, derivs, targets)
    if prog is None:
        return None
    prog = eliminate_dead(puzzle, prog)
    ok, _, n = replay(puzzle, prog)
    if not ok:
        return None
    if max_len is not None and n >= max_len:
        return None
    return prog


if __name__ == "__main__":
    import csv
    import json

    puzzles = {}
    order = []
    for row in csv.DictReader(open("../data/puzzles.csv")):
        puzzles[row["id"]] = {
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "value_limit": int(row["value_limit"]),
            "registers": int(row["registers"]),
        }
        order.append(row["id"])
    lo = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    hi = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    for pid in order[lo:hi]:
        p = puzzles[pid]
        t0 = time.time()
        prog = build_backward(p, seconds=60)
        dt = time.time() - t0
        if prog is None:
            print(f"{pid}: FAILED {dt:.2f}s")
        else:
            ok, errs, n = replay(p, prog)
            print(f"{pid}: len={n} valid={ok} {dt:.2f}s {errs[:1]}")
