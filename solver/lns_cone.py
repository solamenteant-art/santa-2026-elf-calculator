#!/usr/bin/env python3
"""LNS cone repair for Santa 2026 (breakthrough prototype #4;
ref/BREAKTHROUGH-SYNTHESIS.md candidate 4, Stream A transfer #1).

WHAT THIS IS. A large-neighbourhood search over the incumbent's
VALUE-DAG (not over emitted programs). One move:

  1. Pick a connected sub-DAG ("cone"): the ancestor cone of a
     target, or of a random DAG value, truncated to a size cap.
  2. Tear it out. The values the rest of the DAG still needs from
     the cone (targets inside it + values consumed outside it) are
     the cone's required outputs R; everything else — starts plus
     the surviving DAG — is the available set A, already paid for.
  3. Re-derive R from A with a bounded exact-ish search:
       - a forward dictionary seeded at A (sum-cost levels <= 3,
         capped per level) = hash inversion to depth <= 3;
       - recursive inverse moves on top of it (factor pairs,
         sum/difference splits against the pool, signed
         quotient/remainder against anchors — the depth-5
         near-miss product move T = q*a +/- r, and exact-division
         steps), memoised per repair, ranked by the same
         factorisation-free estimate backward_dict uses, with the
         true fragment size arbitrating. Effective depth <= 5.
  4. Accept iff the rebuilt DAG is STRICTLY smaller. The state
     is the DAG; the score that counts is the emitted program.

THE ACYCLICITY DISCIPLINE (the prototype's main engineering
lesson, kept on record). Re-deriving cone outputs from the
surviving DAG is a minefield: a surviving value s whose
incumbent derivation routes through the cone is produced BY the
cone's outputs, so a re-derivation that uses s as a free leaf
can close a cycle (required r -> leaf s -> r). Two blunt fixes
were tried and measured first: pre-banning every "tainted" leaf
(sound, but on heavily shared DAGs it taints ~everything —
46/46 surviving values on scored_0005 — and no repair fits);
and solve-then-ban-one-leaf-on-the-cycle retries (the union
re-forms cycles through other leaves faster than bans bite —
295 bans, 0 accepted moves). The mechanism that works is a
LEVEL RULE: every incumbent value carries its incumbent DAG
level (longest path from the starts). A re-derivation of an
incumbent value v may only use operands whose key is strictly
below level(v) — free leaves key by their incumbent level, new
intermediates key by 1 + max(operand keys). Every merged-graph
edge then strictly increases its key (surviving edges by the
incumbent's own levels, union edges by the rule), so the merged
graph is acyclic BY CONSTRUCTION; dag_levels() is still run as
an acceptance assertion. The rule is local where taint was
global: a high leaf is banned only for producing low values,
which is exactly where it would have closed a cycle. A stack
guard inside the fragment search (fragments referencing
recursion-stack values are rejected and recomputed) covers the
independent memoisation hazard.

Emission adopts prototype #6's surviving policy: emit_planned
with the incumbent's DFS order and the "dyn" eviction policy
(true-rebuild-cost / distance-to-next-use), Belady as fallback,
then DCE, judged ONLY by validator.replay. A repair is banked
only when the final emitted program is replay-valid AND strictly
shorter than the bank program.

Why DAGs and not programs: prototype #3/#6 showed selection is
strong and emission tax is structural (peak liveness 54-65 vs 48
registers), so a repair that also LOWERS PEAK LIVENESS is worth
real points even at equal DAG size — the pass therefore tracks
peak liveness of the incumbent DAG vs the winning DAG. (Moves
are still accepted on DAG size alone; liveness is reported, and
the emitted length is the final arbiter.)

validator.py is never modified.
"""

import random
import sys
import time

sys.path.insert(0, ".")
from baseline import divisors  # noqa: E402  (Pollard-rho, cached)
from boscoster import dfs_chain  # noqa: E402
from emitter2 import dag_levels, derivs_from_program, \
    emit_planned, peak_liveness  # noqa: E402
from backward_dict import emit_rebuild  # noqa: E402
from optimizer import eliminate_dead  # noqa: E402
from validator import replay  # noqa: E402

INF = float("inf")
DICT_CAPS = {1: 30000, 2: 25000, 3: 25000}
VISIT_BUDGET = 600000     # pair visits per dictionary level
ANCHOR_MAX = 1 << 22
POOL_CAP = 700            # split/anchor pool: A + dict level <= 2
HARD_DEPTH = 2            # recursive (non-dict) levels above dict
CALL_CHECK = 255          # deadline check cadence (search calls)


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


# ------------------------------------------------------------------
# DAG helpers
# ------------------------------------------------------------------

def consumers_map(derivs):
    cons = {}
    for v, (_op, a, b) in derivs.items():
        cons.setdefault(a, set()).add(v)
        cons.setdefault(b, set()).add(v)
    return cons


def ancestor_cone(derivs, root, cap):
    """Ancestor cone of `root` (root included), grown BFS from the
    root over operands so truncation keeps the nodes CLOSEST to
    the root — the torn region stays connected and contains root."""
    cone = {root}
    frontier = [root]
    while frontier and len(cone) < cap:
        nxt = []
        for v in frontier:
            d = derivs.get(v)
            if d is None:
                continue
            for u in (d[1], d[2]):
                if u in derivs and u not in cone:
                    cone.add(u)
                    nxt.append(u)
                    if len(cone) >= cap:
                        break
            if len(cone) >= cap:
                break
        frontier = nxt
    return cone


def full_cone(derivs, root):
    cone = set()
    stack = [root]
    while stack:
        v = stack.pop()
        if v in cone or v not in derivs:
            continue
        cone.add(v)
        stack.append(derivs[v][1])
        stack.append(derivs[v][2])
    return cone


# ------------------------------------------------------------------
# Forward dictionary seeded at an arbitrary available set A
# ------------------------------------------------------------------

def build_dict_from(available, limit, precious, max_level=3):
    """BFS by sum-cost from `available` (cost 0). Returns
    (cost, deriv): value -> level / (op, a, b) for values NOT in
    `available`. Levels are capped (DICT_CAPS); `precious` values
    (the torn cone + required outputs) are always kept, mirroring
    backward_dict.build_dictionary's target protection.

    Two scope cuts vs the textbook BFS, forced by |A| ~ 300 (the
    backward_dict dictionary seeds from <= 7 starts; this one
    seeds from a whole surviving DAG): pair visits per level are
    budgeted (VISIT_BUDGET, with early exit once the level cap is
    filled), and at level 3 the (L1 x L1) pair class is skipped —
    only A-extended chains (A x L2) are built. The recursive
    fragment search supplies the cross terms."""
    cost = {v: 0 for v in available}
    deriv = {}
    by_cost = {0: sorted(available)}
    for level in range(1, max_level + 1):
        cand = {}
        cap = DICT_CAPS.get(level, 25000)
        visits = [0]

        def full():
            return len(cand) >= cap or visits[0] > VISIT_BUDGET

        for ci in range(level):
            cj = level - 1 - ci
            if cj < ci:
                continue
            if level == 3 and ci == 1:
                continue  # scope cut: no L1 x L1 at level 3
            A = by_cost.get(ci, [])
            B = by_cost.get(cj, [])
            if not A or not B:
                continue
            for ii, a in enumerate(A):
                for jj, b in enumerate(B):
                    if ci == cj and jj < ii:
                        continue
                    visits[0] += 1
                    if (visits[0] & 4095) == 0 and full():
                        break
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
                if full():
                    break
            if full():
                break
        if not cand:
            break
        keep = sorted(cand)
        if len(keep) > cap:
            keep = sorted(set(keep[:cap])
                          | {v for v in keep if v in precious})
        for v in keep:
            cost[v] = level
            deriv[v] = cand[v]
        by_cost[level] = keep
    return cost, deriv


# ------------------------------------------------------------------
# Bounded re-derivation of the cone's required outputs
# ------------------------------------------------------------------

class ConeRepairer:
    """Re-derives required outputs from the available set under
    the LEVEL RULE (see module docstring). `levels` maps every
    incumbent value (starts included, at 0) to its incumbent DAG
    level; values absent from it are new intermediates and key
    by 1 + max(operand keys). fragment() returns (frag, key):
    frag is a value -> deriv dict of NEW nodes, key is v's
    merged-graph key (levels[v] for incumbent v)."""

    def __init__(self, puzzle, available, dict_cost, dict_deriv,
                 deadline, levels):
        self.limit = puzzle["value_limit"]
        self.available = set(available)
        self.dict_cost = dict_cost
        self.dict_deriv = dict_deriv
        self.deadline = deadline
        self.levels = levels
        self.memo = {}          # value -> (fragment, key)
        self.calls = 0
        pool = list(self.available)
        pool += [v for v, c in dict_cost.items()
                 if c <= 2 and v not in self.available]
        pool.sort(key=lambda v: (dict_cost.get(v, 0), v))
        self.pool = pool[:POOL_CAP]
        self.anchors = [v for v in self.pool
                        if 2 <= v <= ANCHOR_MAX]

    # -- fragment of a dictionary value: its dict derivation tree,
    #    restricted to nodes not already available.
    def dict_fragment(self, v):
        frag = {}
        stack = [v]
        while stack:
            x = stack.pop()
            if x in self.available or x in frag:
                continue
            d = self.dict_deriv.get(x)
            if d is None:
                return None
            frag[x] = d
            stack.append(d[1])
            stack.append(d[2])
        return frag

    def _key(self, u, frag, memo):
        """Merged-graph key of u within a candidate fragment, or
        None if the fragment violates the level rule. Free leaves
        key by incumbent level; an incumbent node must have both
        operand keys strictly below its own level; a new
        intermediate keys by 1 + max(operand keys)."""
        if u in self.available:
            return self.levels[u]
        if u in memo:
            return memo[u]
        op, a, b = frag[u]
        ka = self._key(a, frag, memo)
        if ka is None:
            return None
        kb = ka if a == b else self._key(b, frag, memo)
        if kb is None:
            return None
        if u in self.levels:
            if ka < self.levels[u] and kb < self.levels[u]:
                memo[u] = self.levels[u]
            else:
                return None
        else:
            memo[u] = 1 + max(ka, kb)
        return memo[u]

    def est(self, v):
        """Ranking estimate only (backward_dict.cheap's shape):
        0 if available, dict level if known, else binary bound."""
        if v in self.available:
            return 0
        c = self.dict_cost.get(v)
        if c is not None:
            return c
        return 1 + (v.bit_length() - 1) + (v.bit_count() - 1)

    def fragment(self, v, depth, stack=frozenset()):
        """Best (fragment, key) producing v, or None. Memoised,
        with a stack guard: a fragment built while v's ancestors
        are on the stack must not reference ANY stack value as a
        node — a memoised or dictionary fragment that does is
        rejected and the value is recomputed under the guard."""
        if v in self.available:
            return {}, self.levels[v]
        if v in stack:
            return None
        self.calls += 1
        if (self.calls & CALL_CHECK) == 0 \
                and time.time() > self.deadline:
            return None
        m = self.memo.get(v)
        if m is not None and not (set(m[0]) & stack):
            return m
        if v in self.dict_deriv:
            frag = self.dict_fragment(v)
            if frag is not None and not (set(frag) & stack):
                key = self._key(v, frag, {})
                if key is not None:
                    res = (frag, key)
                    self.memo[v] = res
                    return res
        if depth <= 0:
            return None
        stack = stack | {v}
        limit = self.levels.get(v)  # None for new intermediates
        best = [None]

        def consider(frag, key):
            if best[0] is None or (len(frag), key) < \
                    (len(best[0][0]), best[0][1]):
                best[0] = (frag, key)

        def build(children, node):
            """children: list of (frag, key). Assemble v's fragment
            under the level rule."""
            effs = [k for _f, k in children]
            if limit is not None and any(k >= limit for k in effs):
                return
            merged = {}
            for f, _k in children:
                merged.update(f)
            merged[v] = node
            key = limit if limit is not None \
                else 1 + max(effs, default=0)
            consider(merged, key)

        # --- factor move: v = d * e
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
                scored.append((self.est(d) + self.est(e), d, e))
            scored.sort()
            for _s, d, e in scored[:3]:
                fa = self.fragment(d, depth - 1, stack)
                if fa is None:
                    continue
                fb = self.fragment(e, depth - 1, stack)
                if fb is None:
                    continue
                build([fa, fb], ("*", d, e))

        # --- hash splits against the pool: v = x + y, v = x - y,
        #     v = y - x. One side from the pool, the other solved
        #     recursively (both-in-pool is the pure hash inversion).
        cands = []
        for x in self.pool:
            if x == v:
                continue
            y = v - x
            if y >= 1:
                cands.append((self.est(x) + self.est(y), "+", x, y))
            y = v + x
            if y <= self.limit:
                cands.append((self.est(x) + self.est(y), "-", y, x))
            if x > v:
                y = x - v
                cands.append((self.est(x) + self.est(y), "-", x, y))
        cands.sort()
        seen = set()
        for _s, op, a, b in cands[:4]:
            if (op, a, b) in seen:
                continue
            seen.add((op, a, b))
            fa = self.fragment(a, depth - 1, stack)
            if fa is None:
                continue
            fb = self.fragment(b, depth - 1, stack)
            if fb is None:
                continue
            build([fa, fb], (op, a, b))

        # --- near-miss product move (depth 5): v = q * a +/- r
        cand = []
        for a in self.anchors:
            if a >= v:
                continue
            q, r = divmod(v, a)
            if q >= 2 and r:
                cand.append((self.est(q) + self.est(r), a, q, r, 1))
            q2 = q + 1
            r2 = q2 * a - v
            if q >= 2 and 0 < r2 < a and q2 * a <= self.limit:
                cand.append((self.est(q2) + self.est(r2),
                             a, q2, r2, -1))
            if q == 1 and r:
                cand.append((self.est(r), a, 1, r, 0))
        cand.sort()
        for _s, a, q, r, sign in cand[:3]:
            fa = self.fragment(a, depth - 1, stack)
            if fa is None:
                continue
            fr = self.fragment(r, depth - 1, stack)
            if fr is None:
                continue
            if sign == 0:
                build([fa, fr], ("+", a, r))
                continue
            fq = self.fragment(q, depth - 1, stack)
            if fq is None:
                continue
            prod = q * a
            children = [fq, fa, fr]
            merged = {}
            for f, _k in children:
                merged.update(f)
            effs = [k for _f, k in children]
            if prod in self.available:
                effs.append(self.levels[prod])
            elif prod in merged:
                pk = self._key(prod, merged, {})
                if pk is None:
                    continue
                effs.append(pk)
            else:
                # the prod node itself must obey the level rule
                if prod in self.levels:
                    if not (fq[1] < self.levels[prod]
                            and fa[1] < self.levels[prod]):
                        continue
                    merged[prod] = ("*", q, a)
                    effs.append(self.levels[prod])
                else:
                    merged[prod] = ("*", q, a)
                    effs.append(1 + max(fq[1], fa[1]))
            if limit is not None and any(k >= limit for k in effs):
                continue
            merged[v] = ("+" if sign > 0 else "-", prod, r)
            key = limit if limit is not None \
                else 1 + max(effs, default=0)
            consider(merged, key)

        # --- exact-division step: v = (v*y) / y for cheap y
        for y in self.pool:
            if y < 2 or y > 4096:
                continue
            x = v * y
            if x > self.limit or x in stack:
                continue
            fx = self.fragment(x, depth - 1, stack)
            if fx is None:
                continue
            fy = self.fragment(y, depth - 1, stack)
            if fy is None:
                continue
            build([fx, fy], ("/", x, y))
            break  # one division candidate is enough

        if best[0] is not None:
            self.memo[v] = best[0]
        return best[0]

    def solve_partial(self, required):
        """Union fragment for the required outputs the bounded
        search CAN re-derive; the rest are reported unsolved so
        the caller can keep their cone nodes (partial repair).
        Largest outputs first (the backward_dict sharing order)."""
        union = {}
        unsolved = []
        for v in sorted(required, reverse=True):
            if v in self.available or v in union:
                continue
            res = self.fragment(v, HARD_DEPTH)
            if res is None:
                unsolved.append(v)
                continue
            union.update(res[0])
        return union, unsolved


# ------------------------------------------------------------------
# Emission (prototype #6's surviving policy: DFS order + dyn)
# ------------------------------------------------------------------

def emit_judge(puzzle, derivs):
    """Emit a DAG and judge it. Returns (program, n) with n the
    replay-valid DCE length, or (None, None)."""
    targets = list(puzzle["targets"])
    order = [v for v, _o, _a, _b in dfs_chain(derivs, targets)]
    prog = emit_planned(puzzle, derivs, targets, order, evict="dyn")
    if prog is None:
        prog = emit_planned(puzzle, derivs, targets, order,
                            evict="belady")
    if prog is None:
        prog = emit_rebuild(puzzle, derivs, targets)
    if prog is None:
        return None, None
    prog = eliminate_dead(puzzle, prog)
    ok, _errs, n = replay(puzzle, prog)
    if not ok:
        return None, None
    return prog, n


def dfs_peak(puzzle, derivs):
    targets = list(puzzle["targets"])
    order = [v for v, _o, _a, _b in dfs_chain(derivs, targets)]
    return peak_liveness(order, derivs, puzzle["starts"])


# ------------------------------------------------------------------
# The LNS itself
# ------------------------------------------------------------------

def lns_repair(puzzle, bank_program, seconds=60.0, seed=0):
    """Run cone-repair LNS on one puzzle. Returns (best_program,
    stats): best_program is replay-valid and strictly shorter
    than bank_program, or None. stats carries the diagnostics the
    prototype record needs."""
    rng = random.Random(seed)
    starts = set(puzzle["starts"])
    targets = list(puzzle["targets"])
    bank_n = len(bank_program)
    stats = {"bank": bank_n, "dag0": None, "dag_final": None,
             "attempts": 0, "accepted": 0, "emit_wins": 0,
             "peak0": None, "peak_best": None,
             "best": bank_n, "wall": 0.0}
    derivs = derivs_from_program(puzzle, bank_program)
    if derivs is None:
        return None, stats
    stats["dag0"] = len(derivs)
    stats["peak0"] = dfs_peak(puzzle, derivs)
    best_prog, best_n = None, bank_n
    best_peak = None
    deadline = time.time() + seconds
    t0 = time.time()
    while time.time() < deadline:
        cons = consumers_map(derivs)
        levels = dag_levels(derivs, starts)
        # --- choose a cone (target cones aimed at the largest
        #     targets half the time: that is where the mass is)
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
        # --- required outputs: targets in the cone + cone values
        #     consumed outside it
        required = set()
        for v in cone:
            if v in targets:
                required.add(v)
            elif any(c not in cone for c in cons.get(v, ())):
                required.add(v)
        surviving = {v: d for v, d in derivs.items()
                     if v not in cone}
        available = starts | set(surviving)
        # --- bounded re-derivation under the level rule
        dcost, dderiv = build_dict_from(
            available, puzzle["value_limit"],
            precious=cone | required)
        repairer = ConeRepairer(puzzle, available, dcost, dderiv,
                                deadline, levels)
        union, unsolved = repairer.solve_partial(required)
        if not union:
            continue
        keep = set()
        for v in unsolved:
            if v in cone:
                keep |= full_cone({k: derivs[k] for k in cone}, v)
        new_derivs = dict(surviving)
        for v in keep:
            new_derivs[v] = derivs[v]
        new_derivs.update(union)
        if len(new_derivs) >= len(derivs):
            continue
        if dag_levels(new_derivs, starts) is None:
            continue  # level rule should prevent this; assertion
        stats["accepted"] += 1
        derivs = new_derivs
        # --- emit + judge; the emitted length is the arbiter
        prog, n = emit_judge(puzzle, derivs)
        if prog is not None and n < best_n:
            best_prog, best_n = prog, n
            best_peak = dfs_peak(puzzle, derivs)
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
