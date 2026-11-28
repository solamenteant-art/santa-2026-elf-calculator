#!/usr/bin/env python3
"""Factor-pair re-solve — slice test (Drawer-2 / Stream-D lead).

Source of the method (one paragraph, the ONLY source used — no
external code, dataset, or discussion content was opened):
Chih-Kai Wang, Kaggle #santa-2026 Discord, 22 Nov 2026, as logged
in ref/breakthrough-hunt-streamD-discord.md: "Re-solve single
targets by factoring T+-b and T*b, looking up both factors in a
hash of values reachable in <=2 ops." Implemented in-house from
that description; every detail the description leaves silent is a
design choice stated below and in ref/factorpair-slicetest.md.

DESIGN
  Pool P0: every value the incumbent program computes (its DAG
  values) plus the starts. Hash H: values reachable in <=2 ops
  FROM THE POOL, legality enforced (subtraction a>b, division
  exact, 1 <= v <= value_limit):
    cost 0 — pool values.
    cost 1 — one legal op over two pool values; enumerated in
             full, one witness derivation stored per value.
    cost 2 — answered ON DEMAND per queried value, with witness:
             multiplicative form is EXACT (factor the value; both
             factors in H<=1); additive / subtractive / divisive
             forms are searched with one operand restricted to
             the pool (v = op(g, p), g in H1, p in P0). The one
             uncovered family is additive/subtractive/divisive
             witnesses combining two non-pool H1 values; disclosed
             in the report.
  Perturbation set B(T): the 48 smallest pool values plus the
  operands of T's incumbent derivation, capped at 64. (The poster
  stresses b-choice; ours is: small pool values — cheap, resident,
  and they keep T+-b in range — plus T's own derivation partners.)
  Candidate forms for target T, perturbation b (b in B(T)):
    (a) U = T-b  (T > b):      T = (f1*f2) + b
    (b) U = T+b  (U <= limit): T = (f1*f2) - b
    (c) U = T*b  (U <= limit): T = (f1*f2) / b
    with f1*f2 = U a full factorisation of U (Miller-Rabin +
    Pollard rho; both factors looked up in H), PLUS:
    (d) additive splits of the perturbed forms: U = f1 + f2 with
        f1 in P0 and f2 in H priced at cost <= 1 by direct hash
        membership (the per-(T,b,form) scan cannot afford the
        on-demand cost-2 lookup; cost-2 summands are a disclosed
        miss of this route only), giving T = (f1+f2) +- b
        (resp. / b); and the degenerate direct case U itself in H
        (T = U +- b with U's hash derivation, cost 2 priced).
    The unperturbed split of T itself (b = 0) is NOT searched:
    that is the existing dictionary machinery's ground.
  Legality of every intermediate (U <= limit, subtraction
  positive, division exact) is checked at generation; the final
  word is always validator.replay on the composed program.

PRICING (three tiers; the campaign's sharing law binds)
  L1 screen (the naive poster-style estimate): gadget price =
    cost_H(f1) + cost_H(f2) + 2 (the multiply and the adjust op);
    compared against excl1(T) = the size of T's EXCLUSIVE cone in
    the incumbent DAG including T's own node (ancestors of T that
    no other target needs). Screen predicts a win iff price <
    excl1(T). (Direct/additive forms priced analogously:
    cost_H(U) + 1, resp. cost_H(f2) + 2.)
  L2 exact DAG delta: substitute the gadget into the incumbent
    DAG (new witness nodes added, T's derivation replaced, all
    other derivations kept) and count needed non-start values
    (reachable from the targets) before vs after. Exact.
  L3 composed truth: emit the substituted DAG through emitter2
    (dyn eviction, dfs + bank orders, the #9R scoring path),
    DCE, validator.replay. Only L3 decides wins.
  Compose cap: per target, L2-price every candidate whose screen
  price <= excl1(T) + 1; compose at most 6 — the 3 best by L2,
  plus up to 3 further screen-predicted wins by L2. After all
  targets are priced independently against the incumbent,
  winning substitutions are also composed JOINTLY (decreasing
  independent gain, acyclicity re-checked per application).

Slice: indices 0-23 of data/puzzles.csv; incumbent
submissions/programs_best_dce.jsonl (read-only). Winners (full
programs, replay-valid, strictly shorter than bank) go to
submissions/prototype_factorpair_slice.jsonl. The bank is never
written; validator.py is never modified. Run from solver/:
  python3 factorpair.py
Resumable: per-puzzle rows in
../scratch_factorpair/runlog.jsonl are skipped on re-run.
Generation is bounded: 600 s of candidate generation per puzzle
(the partial set is then priced, flagged in the runlog), and per
(T, b, form) at most 128 factor pairs may spend an on-demand
cost-2 lookup (pairs with both factors in H<=1 are uncapped).
These bounds were added after scored_0022's divisor-rich
generation ran past 11 minutes in the first pass; the 21 puzzles
completed before the bound landed were generated unbounded.
"""

import json
import math
import random
import sys
import time

sys.path.insert(0, ".")
sys.setrecursionlimit(1000000)

from boscoster import dfs_chain  # noqa: E402,F401  (kept for parity)
from emitter2 import dag_levels, derivs_from_program, emit_planned, judge  # noqa: E402
from optimizer import eliminate_dead  # noqa: E402,F401
from recombine_cpsat import _apply  # noqa: E402,F401
from rework9r import bank_positions, emit_score  # noqa: E402
from validator import load_puzzles, replay  # noqa: E402

BANK_PATH = "../submissions/programs_best_dce.jsonl"
OUT_PATH = "../submissions/prototype_factorpair_slice.jsonl"
RUNLOG_PATH = "../scratch_factorpair/runlog.jsonl"
SLICE = list(range(0, 24))
B_CAP = 64
B_SMALL = 48
GEN_BUDGET = 600.0  # seconds of candidate generation per puzzle;
# on expiry the partial candidate set is priced as-is (runlog flag)


# ------------------------------------------------------------------
# Integer factorisation (Miller-Rabin + Pollard-Brent rho)
# ------------------------------------------------------------------

def _small_primes(limit=1000):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = b"\x00" * len(sieve[i * i::i])
    return [i for i, v in enumerate(sieve) if v]


_SMALL_PRIMES = _small_primes()
_MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _MR_BASES:
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


_RHO_RNG = random.Random(20261128)


def _rho(n):
    """One Pollard-Brent attempt; returns a nontrivial factor or n."""
    if n % 2 == 0:
        return 2
    y = _RHO_RNG.randrange(1, n)
    c = _RHO_RNG.randrange(1, n)
    m = 128
    g = 1
    r = 1
    q = 1
    it = 0
    while g == 1:
        x = y
        for _ in range(r):
            y = (y * y + c) % n
        k = 0
        while k < r and g == 1:
            ys = y
            for _ in range(min(m, r - k)):
                y = (y * y + c) % n
                q = q * abs(x - y) % n
            g = math.gcd(q, n)
            k += m
            it += 1
            if it > 20000:  # ~2.5M modular steps: give up, treat as atom
                return n
        r *= 2
    if g == n:
        g = 1
        while g == 1:
            ys = (ys * ys + c) % n
            g = math.gcd(abs(x - ys), n)
    return g if g != n else n


def factorize(n):
    """Full prime factorisation {prime: exp} for n >= 1 (n <= ~1e18
    in every use here). If rho ever fails to split a composite
    cofactor it is kept as a single atom (divisor enumeration then
    misses pairs splitting that atom — a disclosed, capped risk)."""
    fac = {}
    if n <= 1:
        return fac
    for p in _SMALL_PRIMES:
        if p * p > n:
            break
        while n % p == 0:
            fac[p] = fac.get(p, 0) + 1
            n //= p
        if n == 1:
            return fac
    stack = [n]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            fac[m] = fac.get(m, 0) + 1
            continue
        d = _rho(m)
        if d == m or d == 1:
            fac[m] = fac.get(m, 0) + 1  # atom fallback
            continue
        stack.append(d)
        stack.append(m // d)
    return fac


def divisors_of(fac, cap=50000):
    """All divisors from a factorisation; (list, capped_flag)."""
    divs = [1]
    capped = False
    for p, e in fac.items():
        cur = []
        pw = 1
        for _ in range(e + 1):
            for d in divs:
                cur.append(d * pw)
            pw *= p
        divs = cur
        if len(divs) > cap:
            capped = True
            divs = divs[:cap]
            break
    return divs, capped


# ------------------------------------------------------------------
# The <=2-op hash over the pool
# ------------------------------------------------------------------

class ReachHash:
    """H<=1 enumerated in full; H2 answered on demand (see module
    docstring for the exact coverage). All values 1..limit."""

    def __init__(self, pool, limit):
        self.limit = limit
        self.pool = set(pool)
        self.pool_list = sorted(self.pool)
        self.h1 = {}  # value -> (op, x, y) over pool values
        self._build_h1()
        self.h2_cache = {}  # value -> (op, x, y) over pool|H1, or None

    def _legal(self, op, x, y):
        if op == "+":
            v = x + y
        elif op == "-":
            if not x > y:
                return None
            v = x - y
        elif op == "*":
            if x > self.limit // y:
                return None
            v = x * y
        else:
            if x % y:
                return None
            v = x // y
        return v if 1 <= v <= self.limit else None

    def _build_h1(self):
        pool = self.pool_list
        h1 = self.h1
        for x in pool:
            for y in pool:
                for op in ("+", "-", "*", "/"):
                    v = self._legal(op, x, y)
                    if v is not None and v not in self.pool \
                            and v not in h1:
                        h1[v] = (op, x, y)

    def cost(self, v):
        """0, 1, 2 or None — op-cost of v from the pool."""
        if v in self.pool:
            return 0
        if v in self.h1:
            return 1
        if self._witness2(v) is not None:
            return 2
        return None

    def cost_cheap(self, v):
        """0 or 1 by direct membership; None when v is not in
        H<=1 (it may still be cost 2 — that needs the on-demand
        lookup, which callers budget explicitly)."""
        if v in self.pool:
            return 0
        if v in self.h1:
            return 1
        return None

    def witness(self, v):
        """(op, x, y) deriving v in one op from pool|H1 values,
        for v not in the pool; None if unreachable in <=2 ops."""
        if v in self.h1:
            return self.h1[v]
        return self._witness2(v)

    def _witness2(self, v):
        if v in self.h2_cache:
            return self.h2_cache[v]
        wit = self._find_witness2(v)
        self.h2_cache[v] = wit
        return wit

    def _find_witness2(self, v):
        pool, h1, limit = self.pool, self.h1, self.limit
        # multiplicative: factor v; both factors in H<=1, at least
        # one of them genuinely cost-1 (else v would be in H1).
        fac = factorize(v)
        divs, _capped = divisors_of(fac)
        for d in divs:
            if d == 1 or d == v:
                continue
            e = v // d
            if d in h1 and (e in pool or e in h1):
                return ("*", d, e)
            if e in h1 and d in pool:
                return ("*", e, d)
        # additive / subtractive / divisive with one pool operand.
        for p in self.pool_list:
            if v - p in h1:
                return ("+", v - p, p)
            if v + p <= limit and v + p in h1:
                return ("-", v + p, p)
            if p > v and p - v in h1:
                return ("-", p, p - v)
            if v * p <= limit and v * p in h1:
                return ("/", v * p, p)
            if p % v == 0 and p // v in h1:
                return ("/", p, p // v)
        return None

    def expand(self, v):
        """New DAG nodes {value: (op, x, y)} needed to derive v
        (v not in pool), expanding H1 witnesses of H2 operands.
        Returns (nodes, leaves) — leaves are the pool values the
        expansion bottoms out on."""
        nodes = {}

        def add(val):
            if val in self.pool or val in nodes:
                return
            wit = self.witness(val)
            if wit is None:
                raise KeyError(val)
            op, x, y = wit
            add(x)
            add(y)
            nodes[val] = (op, x, y)

        add(v)
        leaves = set()
        for _op, x, y in nodes.values():
            for u in (x, y):
                if u in self.pool:
                    leaves.add(u)
        return nodes, leaves


# ------------------------------------------------------------------
# DAG accounting (exact, sharing-law honest)
# ------------------------------------------------------------------

def ancestor_sets(derivs, starts):
    """value -> set of transitive operands incl. self (starts map
    to themselves)."""
    anc = {s: {s} for s in starts}
    memo = {}

    def get(v, stack):
        if v in anc:
            return anc[v]
        if v in memo:
            return memo[v]
        if v in stack or v not in derivs:
            return {v}
        _op, a, b = derivs[v]
        s = {v} | get(a, stack | {v}) | get(b, stack | {v})
        memo[v] = s
        return s

    for v in derivs:
        get(v, frozenset())
    anc.update(memo)
    return anc


def exclusive_cones(derivs, starts, targets):
    """excl1(T) per target: non-start ancestors of T (incl. T)
    needed by no other target."""
    anc = ancestor_sets(derivs, starts)
    count = {}
    for t in targets:
        for v in anc.get(t, {t}):
            count[v] = count.get(v, 0) + 1
    starts = set(starts)
    return {t: sum(1 for v in anc.get(t, {t})
                   if v not in starts and count[v] == 1)
            for t in targets}, anc


def needed_count(derivs, starts, targets):
    """Non-start values reachable from the targets; None if the
    DAG is incomplete or cyclic."""
    if dag_levels(derivs, set(starts)) is None:
        return None
    seen = set()
    stack = list(targets)
    starts = set(starts)
    while stack:
        v = stack.pop()
        if v in seen or v in starts:
            continue
        if v not in derivs:
            return None
        seen.add(v)
        _op, a, b = derivs[v]
        stack.append(a)
        stack.append(b)
    return len(seen)


# ------------------------------------------------------------------
# Candidate generation
# ------------------------------------------------------------------

def gen_candidates(puzzle, derivs0, anc, excl, reach, targets,
                   deadline=None):
    """All legal factor-pair candidates per target. A candidate:
    {T, form, kind, b, U, f1, f2, new_nodes, t_deriv, screen,
    screen_win}. Returns (candidates, truncated_flag): when the
    generation deadline passes, generation stops early and the
    partial candidate set is returned (disclosed in the runlog).
    Factor-pair evaluation is budgeted per (T, b, form): pairs
    whose factors are both in H<=1 are always priced; pairs
    needing an on-demand cost-2 lookup are capped."""
    starts = set(puzzle["starts"])
    limit = puzzle["value_limit"]
    pool_sorted = reach.pool_list
    out = {}
    truncated = [False]

    def cycle_ok(T, leaves):
        for leaf in leaves:
            if T in anc.get(leaf, {leaf}):
                return False
        return True

    def add_candidate(T, form, kind, b, U, f1, f2, nodes, leaves,
                      t_deriv, screen):
        leaves = set(leaves) | {b}
        if U in reach.pool:
            leaves.add(U)
        if not cycle_ok(T, leaves):
            return
        sig = (t_deriv, tuple(sorted(nodes.items())))
        lst = out.setdefault(T, [])
        if any(c["_sig"] == sig for c in lst):
            return
        lst.append({"T": T, "form": form, "kind": kind, "b": b,
                    "U": U, "f1": f1, "f2": f2, "new_nodes": nodes,
                    "t_deriv": t_deriv, "screen": screen,
                    "screen_win": screen < excl[T], "_sig": sig})

    for T in targets:
        if T in starts or T not in derivs0:
            continue
        bset = set(pool_sorted[:B_SMALL])
        _op, oa, ob = derivs0[T]
        bset.add(oa)
        bset.add(ob)
        blist = sorted(bset)[:B_CAP]
        for b in blist:
            if deadline is not None and time.time() > deadline:
                truncated[0] = True
                return out, truncated[0]
            forms = []
            if T > b:
                forms.append(("a", T - b, "+"))
            if T + b <= limit:
                forms.append(("b", T + b, "-"))
            if T * b <= limit:
                forms.append(("c", T * b, "/"))
            for form, U, final_op in forms:
                if U == T:
                    continue  # degenerate (form c with b == 1)
                # direct: U itself reachable in <=2 ops
                cu = reach.cost(U)
                if cu is not None:
                    if U in reach.pool:
                        nodes, leaves = {}, {U}
                    else:
                        nodes, leaves = reach.expand(U)
                    add_candidate(T, form, "direct", b, U, None,
                                  None, nodes, leaves,
                                  (final_op, U, b), cu + 1)
                if U in reach.pool:
                    continue  # factor/additive routes add nothing
                # factor pairs of U (budgeted: pairs with both
                # factors in H<=1 are always priced; pairs needing
                # on-demand cost-2 lookups are capped per triple)
                fac = factorize(U)
                divs, _capped = divisors_of(fac)
                seen_pairs = set()
                cost2_budget = [128]
                for f1 in divs:
                    if f1 == 1 or f1 * f1 > U:
                        continue
                    f2 = U // f1
                    if f2 * f1 != U or (f1, f2) in seen_pairs:
                        continue
                    seen_pairs.add((f1, f2))
                    k1 = reach.cost_cheap(f1)
                    k2 = reach.cost_cheap(f2)
                    if k1 is not None and k2 is not None:
                        c1, c2 = k1, k2
                    elif cost2_budget[0] > 0:
                        cost2_budget[0] -= 1
                        c1 = reach.cost(f1)
                        if c1 is None:
                            continue
                        c2 = reach.cost(f2)
                        if c2 is None:
                            continue
                    else:
                        continue
                    try:
                        nodes, leaves = {}, set()
                        for f in (f1, f2):
                            if f not in reach.pool:
                                n2, l2 = reach.expand(f)
                                nodes.update(n2)
                                leaves |= l2
                    except KeyError:
                        continue
                    if U in nodes:
                        continue  # witness collision; reject
                    nodes[U] = ("*", f1, f2)
                    leaves |= {f1, f2} & reach.pool
                    add_candidate(T, form, "factor", b, U, f1, f2,
                                  nodes, leaves, (final_op, U, b),
                                  c1 + c2 + 2)
                # additive splits of U: f1 in pool, f2 in H.
                # f2 is priced by direct membership only (cost
                # <= 1): this scan runs per (T, b, form), and the
                # on-demand cost-2 lookup is too slow to run inside
                # it. Cost-2 summands are the disclosed miss here;
                # the direct and factor routes price cost 2 fully.
                for f1 in pool_sorted:
                    if f1 >= U:
                        break
                    f2 = U - f1
                    if f2 in reach.pool:
                        c2 = 0
                    elif f2 in reach.h1:
                        c2 = 1
                    else:
                        continue
                    if f2 in reach.pool:
                        nodes, leaves = {}, {f1, f2}
                    else:
                        try:
                            nodes, leaves = reach.expand(f2)
                        except KeyError:
                            continue
                        leaves.add(f1)
                    if U in nodes:
                        continue
                    nodes[U] = ("+", f1, f2)
                    add_candidate(T, form, "addsplit", b, U, f1, f2,
                                  nodes, leaves, (final_op, U, b),
                                  c2 + 2)
    return out, truncated[0]


# ------------------------------------------------------------------
# Per-puzzle test
# ------------------------------------------------------------------

def process_puzzle(pid, puzzle, bank_prog):
    t0 = time.time()
    bank_n = len(bank_prog)
    targets = list(puzzle["targets"])
    starts = set(puzzle["starts"])
    row = {"id": pid, "bank": bank_n, "targets": len(targets)}
    derivs0 = derivs_from_program(puzzle, bank_prog)
    if derivs0 is None:
        row["error"] = "dag recovery failed"
        row["wall"] = round(time.time() - t0, 1)
        return row, None
    base_needed = needed_count(derivs0, starts, targets)
    row["dag_nodes"] = base_needed
    excl, anc = exclusive_cones(derivs0, starts, targets)
    pool = set(derivs0) | starts
    reach = ReachHash(pool, puzzle["value_limit"])
    row["pool"] = len(pool)
    row["h1"] = len(reach.h1)
    cands, gen_trunc = gen_candidates(
        puzzle, derivs0, anc, excl, reach, targets,
        deadline=t0 + GEN_BUDGET)
    row["gen_truncated"] = gen_trunc
    row["gen_wall"] = round(time.time() - t0, 1)
    n_gen = sum(len(v) for v in cands.values())
    n_screen_win = sum(1 for v in cands.values() for c in v
                       if c["screen_win"])
    row["candidates"] = n_gen
    row["screen_wins"] = n_screen_win

    bpos = bank_positions(puzzle, bank_prog)
    n_l2 = 0
    n_composed = 0
    screen_fp = 0  # composed, screen said win, L3 did not deliver
    screen_fn = 0  # composed, screen said no-win, L3 delivered
    wins = {}      # T -> (gain, new_nodes, t_deriv, cand)
    best_n, best_prog = bank_n, None
    per_target = {}

    for T, lst in sorted(cands.items()):
        priced = []
        for c in lst:
            if c["screen"] > excl[T] + 1:
                continue
            d1 = dict(derivs0)
            d1.update(c["new_nodes"])
            d1[T] = c["t_deriv"]
            nc = needed_count(d1, starts, targets)
            if nc is None:
                continue
            c["l2"] = nc - base_needed
            priced.append(c)
        n_l2 += len(priced)
        priced.sort(key=lambda c: (c["l2"], c["screen"]))
        compose = priced[:3]
        extra = [c for c in priced[3:] if c["screen_win"]][:3]
        compose += extra
        t_best = None
        for c in compose:
            d1 = dict(derivs0)
            d1.update(c["new_nodes"])
            d1[T] = c["t_deriv"]
            n, prog = emit_score(puzzle, d1, targets, bpos)
            n_composed += 1
            c["l3"] = n
            delivered = n is not None and n < bank_n
            if c["screen_win"] and not delivered:
                screen_fp += 1
            if not c["screen_win"] and delivered:
                screen_fn += 1
            if delivered and (t_best is None or n < t_best[0]):
                t_best = (n, c)
        if t_best is not None:
            n, c = t_best
            wins[T] = (bank_n - n, c["new_nodes"], c["t_deriv"], c)
            if n < best_n:
                best_n = n
                d1 = dict(derivs0)
                d1.update(c["new_nodes"])
                d1[T] = c["t_deriv"]
                _n, best_prog = emit_score(puzzle, d1, targets,
                                           bpos)
        per_target[str(T)] = {
            "excl": excl[T], "gen": len(lst), "l2": len(priced),
            "composed": len(compose),
            "best_l3": t_best[0] if t_best else None}
    row["l2_priced"] = n_l2
    row["composed"] = n_composed
    row["screen_false_pos"] = screen_fp
    row["screen_false_neg"] = screen_fn
    row["per_target"] = per_target

    # Joint composition of the independent wins.
    if len(wins) > 1:
        dj = dict(derivs0)
        for T, (_g, nodes, t_deriv, _c) in sorted(
                wins.items(), key=lambda kv: -kv[1][0]):
            trial = dict(dj)
            trial.update(nodes)
            trial[T] = t_deriv
            if dag_levels(trial, starts) is None:
                continue
            n, prog = emit_score(puzzle, trial, targets, bpos)
            if n is not None and n < best_n:
                dj = trial
                best_n, best_prog = n, prog
        row["joint_n"] = best_n
    row["best"] = best_n
    row["wall"] = round(time.time() - t0, 1)
    if best_prog is not None and best_n < bank_n:
        ok, errs, nn = replay(puzzle, best_prog)
        assert ok and nn == best_n, (pid, errs[:2], nn, best_n)
        return row, {"id": pid, "n": best_n, "src": "factorpair",
                     "program": best_prog}
    return row, None


# ------------------------------------------------------------------
# Slice driver (resumable, rework9r pattern)
# ------------------------------------------------------------------

def load_bank(path):
    d = {}
    for line in open(path):
        line = line.strip()
        if line:
            r = json.loads(line)
            d[r["id"]] = r["program"]
    return d


def main():
    puzzles = load_puzzles("../data/puzzles.csv")
    order_ids = list(puzzles)
    bank = load_bank(BANK_PATH)
    done = {}
    try:
        for line in open(RUNLOG_PATH):
            line = line.strip()
            if line:
                r = json.loads(line)
                done[r["id"]] = r
    except FileNotFoundError:
        pass
    out = open(OUT_PATH, "a")
    log = open(RUNLOG_PATH, "a")
    for idx in SLICE:
        pid = order_ids[idx]
        if pid in done:
            print(f"skip {pid} (done)", flush=True)
            continue
        row, win = process_puzzle(pid, puzzles[pid], bank[pid])
        if win is not None:
            out.write(json.dumps(win) + "\n")
            out.flush()
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps({k: row[k] for k in
                          ("id", "bank", "best", "candidates",
                           "screen_wins", "composed",
                           "screen_false_pos", "wall")
                          if k in row}), flush=True)
    out.close()
    log.close()


if __name__ == "__main__":
    main()
