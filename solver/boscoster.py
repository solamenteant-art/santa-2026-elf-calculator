#!/usr/bin/env python3
"""TRUE Bos-Coster whole-set construction for Santa 2026 (math audit
item 2 / gap item 2; dossier 06 section 4.4).

WHAT THIS IS. Bos & Coster, "Addition Chain Heuristics," CRYPTO '89:
a TOP-DOWN, WHOLE-SET reduction. Start from the protosequence
(leader values + all targets). Repeatedly attack the LARGEST
unexplained element m: find a way to write m from smaller elements
plus one or a few new intermediates, insert those intermediates into
the protosequence, record m's derivation, and continue until every
element is explained. Intermediates are therefore chosen by looking
at the largest unbuilt values first, where most of the instruction
mass is, and every inserted value is shared infrastructure for the
whole set, not a by-product of one target's greedy build.

WHAT THIS IS NOT. Our baseline's strategy (5), `Builder.base_option`,
was labelled "Bos-Coster style" in earlier code comments; the math
audit (ref/math-audit-20261118.md, Item 0) established that it is
mechanically one level of the Bergeron continued-fraction step
(n = q*b +/- r around an available base b, q and r estimated
independently, bottom-up per target). The two methods make sharing
decisions in opposite directions. This module implements the actual
Bos-Coster framework; the baseline's step stays what it always was.

SANTA ADAPTATION (documented choices where the classical literature
leaves the move open, or where Santa's op set forces a decision):

- Leader set: the classical protosequence starts from {1, 2}. Santa
  starts from the puzzle's own seeds, so the leader is
  starts + {1, 2}: 1 is derived as s/s for any start s (one division,
  always legal), 2 as 1+1. Leader values need no further explanation
  and are available to every derivation.
- Op set: the classical heuristics are addition-only. Santa allows
  {+, -, *, /}, so two Santa-native heuristics join the classical
  three (Approximation, Halving, Delta Largest — the three addchain
  implements):
  * ONE-STEP: if m is one instruction from two values already in the
    protosequence (any op), take it; it costs no insertions.
  * DIVISION: the original paper's second heuristic, which addchain
    deliberately does NOT implement ("disparities in the literature
    about their precise definition"). Our reading, stated plainly:
    if some element d of the current sequence divides m, insert the
    quotient q and write m = q * d; if d nearly divides m with a
    small remainder r, insert q, r and the product q*d, and write
    m = q*d + r. This is the multiplicative form of the same
    top-down reduction. The overshoot form m = (q+1)*d - r' is
    deliberately EXCLUDED: it inserts a value larger than m, which
    breaks the classical invariant below (the baseline already owns
    overshoot as a per-target move).
- THE INVARIANT: every inserted value is strictly smaller than the m
  being attacked, and every derivation's operands are leader values
  or strictly smaller values. Consequences: the protosequence maximum
  strictly decreases each iteration (termination), and the final
  derivation set, sorted ascending, is a valid topological order —
  which is what repair.emit consumes.
- Heuristic choice: variant 0 ("scored") evaluates every applicable
  heuristic and keeps the candidate with the lowest estimated
  completion cost (sum of binary-method estimates of the inserted
  values; Halving's doubling run is priced exactly: estimate(k) + u
  unit doublings). Variant 1 ("first") takes the first applicable
  heuristic in the order [one-step, division, halving, approximation,
  delta-largest], mirroring addchain's UseFirst composition (its
  ensemble runs UseFirst(Halving, DeltaLargest) and
  UseFirst(Halving, Approximation)) with the two Santa-native
  heuristics prepended.

Output: a program emitted through emit_unpinned below (a 48-register
Belady allocator in the style of repair.emit, minus its pinning of
targets live to the end — see that function's docstring), DCE'd, and
judged ONLY by validator.replay. Returns None when construction
fails or cannot beat max_len.
"""

import random
import sys

sys.path.insert(0, ".")
from optimizer import eliminate_dead  # noqa: E402
from validator import replay  # noqa: E402


def emit_unpinned(puzzle, chain):
    """Chain -> program via a 48-register Belady allocator, WITHOUT
    pinning targets live to the end of the program.

    repair.emit pins every target value to a use at position
    len(chain); that is safe for repair chains (which come from real
    48-register programs) but needlessly strict for from-scratch
    whole-set chains: a target only has to be PRODUCED once
    (validator semantics), after which its register is free unless a
    later derivation reads it. Here a value's uses are exactly its
    operand uses in the chain. Same allocator discipline otherwise:
    evict the value whose next use is farthest away, current operands
    protected. Returns None if an operand was evicted before its use
    (chain needs more than 48 simultaneously live values in this
    order). One instruction per chain entry either way, so this
    changes feasibility, never length."""
    nreg = puzzle["registers"]
    starts = list(puzzle["starts"])
    if len(starts) > nreg:
        return None
    uses = {}
    for idx, (_, _, va, vb) in enumerate(chain):
        uses.setdefault(va, []).append(idx)
        uses.setdefault(vb, []).append(idx)
    reg_of = {}
    regs = [None] * nreg
    for i, v in enumerate(starts):
        regs[i] = v
        reg_of[v] = i
    free = list(range(len(starts), nreg))
    prog = []

    def next_use(v, after):
        for u in uses.get(v, []):
            if u > after:
                return u
        return 1 << 62

    for idx, (val, op, va, vb) in enumerate(chain):
        if va not in reg_of or vb not in reg_of:
            return None
        if val in reg_of:
            continue
        if free:
            dest = free.pop()
        else:
            cand = None
            far = -1
            for v, r in reg_of.items():
                if v == va or v == vb:
                    continue
                nu = next_use(v, idx)
                if nu > far:
                    far, cand = nu, v
            if cand is None:
                return None
            dest = reg_of.pop(cand)
            regs[dest] = None
        prog.append([op, reg_of[va], reg_of[vb], dest])
        regs[dest] = val
        reg_of[val] = dest
    return prog


def dfs_chain(derivs, targets):
    """Derivation set -> chain in DFS post-order from the targets.
    A topological order with typically far fewer simultaneously live
    values than sorted order (each target's sub-derivation completes
    before the next begins), and it pre-prunes derivations that no
    target actually reaches. Used as the emit fallback when sorted
    order exceeds the 48-register liveness budget."""
    order = []
    seen = set()
    for t in sorted(targets):
        stack = [(t, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if node in seen or node not in derivs:
                continue
            seen.add(node)
            stack.append((node, True))
            _, a, b = derivs[node]
            stack.append((a, False))
            stack.append((b, False))
    return [(v, op, a, b) for v, (op, a, b) in
            ((v, derivs[v]) for v in order)]


def _est1(v):
    """Binary-method estimate of the cost of building v from 1:
    bit_length + popcount. A rough proxy, used only to rank
    candidate insertions against each other."""
    return v.bit_length() + bin(v).count("1")


# ---------------- heuristics ---------------------------------------------
# Each returns (insertions, derivation, cost) or None.
#   insertions: values < m to add to the protosequence
#   derivation: (op, a, b) with a op b == m, operands leader or < m
#   cost: estimated extra chain length to explain the insertions

def _h_one_step(m, fset, fsorted):
    """m in one instruction from two protosequence values."""
    for x in fsorted:
        y = m - x
        if y > 0 and y in fset:
            return [], ("+", x, y), 0
        if x > 1 and m % x == 0:
            y = m // x
            if y in fset:
                return [], ("*", x, y), 0
        y = x - m
        if y > 0 and y in fset:
            return [], ("-", x, y), 0
        z = m + x
        if z in fset:
            return [], ("-", z, x), 0
        if m > 1 and x % m == 0:
            y = x // m
            if y in fset:
                return [], ("/", x, y), 0
        y = m * x
        if y in fset:
            return [], ("/", y, x), 0
    return None


def _h_division(m, fset, fsorted):
    """Bos-Coster's Division heuristic, Santa reading (see module
    docstring): exact divisor d in the sequence -> insert q = m/d,
    m = q*d; near divisor -> insert q, r, q*d with m = q*d + r."""
    best = None
    for d in fsorted:
        if d < 2 or d >= m:
            continue
        if m % d == 0:
            q = m // d
            if q < 2:
                continue
            ins = [] if q in fset else [q]
            cost = 0 if not ins else _est1(q)
            cand = (ins, ("*", q, d), cost)
            if best is None or cost < best[2]:
                best = cand
        else:
            q, r = divmod(m, d)
            if q < 2 or r == 0:
                continue
            qd = q * d
            ins = [v for v in (q, r, qd) if v not in fset]
            cost = sum(_est1(v) for v in ins)
            cand = (ins, ("+", qd, r), cost)
            if best is None or cost < best[2]:
                best = cand
    return best


def _h_approximation(m, fset, smaller):
    """Classical Approximation: a, b in the sequence with a + b close
    to m from below; insert a + delta (delta = m - (a+b)), then
    m = (a + delta) + b. O(n^2) scan (n is tiny); addchain's is the
    equivalent O(n) two-pointer."""
    best = None  # (delta, insert, b)
    n = len(smaller)
    for i in range(n):
        a = smaller[i]
        if a + a > m:
            break
        for j in range(i, n):
            b = smaller[j]
            s = a + b
            if s > m:
                break
            delta = m - s
            if best is None or delta < best[0]:
                best = (delta, a + delta, b)
    if best is None:
        return None
    _, insert, b = best
    if insert in fset:
        return [], ("+", insert, b), 0
    return [insert], ("+", insert, b), _est1(insert)


def _h_halving(m, fset, fsorted):
    """Classical Halving: if m is at least twice the largest remaining
    element, reduce m to k = floor(m / 2^u) by a doubling run
    (addchain's formulation)."""
    if not fsorted:
        return None
    nxt = fsorted[-1]
    if nxt < 1 or m < 2 * nxt:
        return None
    ratio = m // nxt
    if ratio.bit_length() < 2:
        return None
    u = ratio.bit_length() - 1
    k = m >> u
    if k < 1:
        return None
    shifts = [k << e for e in range(u + 1)]
    top = shifts[u]
    d = m - top
    ins = [v for v in shifts if v not in fset and v != m]
    if d > 0 and d not in fset:
        ins.append(d)
    if d > 0:
        deriv = ("+", top, d)
    else:
        deriv = ("+", shifts[u - 1], shifts[u - 1])
    cost = (0 if k in fset else _est1(k)) + u
    if d > 0 and d not in fset:
        cost += _est1(d)
    return ins, deriv, cost


def _h_delta_largest(m, fset, smaller):
    """addchain's Delta Largest: insert m - max(remaining), then
    m = delta + max(remaining). Always applicable when a smaller
    element exists; the guaranteed-progress fallback."""
    if not smaller:
        return None
    nxt = smaller[-1]
    delta = m - nxt
    if delta <= 0:
        return None
    if delta in fset:
        return [], ("+", delta, nxt), 0
    return [delta], ("+", delta, nxt), _est1(delta)


_HEURISTICS = ("one_step", "division", "halving", "approximation",
               "delta_largest")
_FIRST_ORDER = ("one_step", "division", "halving", "approximation",
                "delta_largest")
ALL_HEURISTICS = _HEURISTICS


def _candidates(m, fset, fsorted, smaller, enabled=None):
    """Applicable heuristics for m. `enabled` (a set of names from
    _HEURISTICS) restricts which heuristics are computed at all;
    None means all five, the historical behaviour."""
    out = {}
    if enabled is None or "one_step" in enabled:
        c = _h_one_step(m, fset, fsorted)
        if c is not None:
            out["one_step"] = c
    if enabled is None or "division" in enabled:
        c = _h_division(m, fset, fsorted)
        if c is not None:
            out["division"] = c
    if enabled is None or "halving" in enabled:
        c = _h_halving(m, fset, fsorted)
        if c is not None:
            out["halving"] = c
    if enabled is None or "approximation" in enabled:
        c = _h_approximation(m, fset, smaller)
        if c is not None:
            out["approximation"] = c
    if enabled is None or "delta_largest" in enabled:
        c = _h_delta_largest(m, fset, smaller)
        if c is not None:
            out["delta_largest"] = c
    return out


def build_boscoster(puzzle, max_len=None, variant=0, heuristics=None,
                    seed=None):
    """Bos-Coster whole-set construction for one puzzle.

    Returns a replay-valid program (list of [op, a, b, dest]) or
    None. If max_len is given, returns None unless the finished
    program is strictly shorter than max_len.

    Diversity controls (added for the wholeset-variants panel; the
    defaults reproduce the original behaviour exactly):
    - heuristics: an iterable of names from _HEURISTICS restricting
      the heuristic subset used at every pop (None = all five).
      Note delta_largest is the guaranteed-progress fallback;
      subsets without it may fail (return None) on some puzzles.
    - seed: variant 0 only. When given, an RNG seeded with `seed`
      adds a U[0,1) jitter to each candidate's integer cost before
      comparison, so heuristics whose estimated costs are EQUAL are
      ordered by the jitter instead of the fixed _HEURISTICS order
      (strictly cheaper candidates still always win: costs are
      integers, the jitter is < 1). Deterministic per (puzzle,
      heuristics, seed): the candidate dict is built in a fixed
      order and the RNG draws follow the deterministic pop sequence.
      seed=None keeps the canonical fixed tie-break."""
    starts = list(puzzle["starts"])
    targets = set(puzzle["targets"])
    limit = puzzle["value_limit"]
    if not starts:
        return None
    enabled = None
    if heuristics is not None:
        enabled = frozenset(heuristics)
        unknown = enabled - frozenset(_HEURISTICS)
        if unknown:
            raise ValueError(f"unknown heuristics: {sorted(unknown)}")
        if not enabled:
            return None
    rng = random.Random(seed) if seed is not None else None

    leader = set(starts)
    derivs = {}
    if 1 not in leader and limit >= 1:
        derivs[1] = ("/", starts[0], starts[0])
        leader.add(1)
    if 2 not in leader and limit >= 2:
        derivs[2] = ("+", 1, 1)
        leader.add(2)

    proto = leader | targets
    # Termination backstop: each pop explains one value; insertions are
    # strictly smaller, so the pop count is bounded by the number of
    # distinct values ever inserted. The cap only guards pathology.
    pops_left = 20000
    while proto - leader:
        if pops_left <= 0:
            return None
        pops_left -= 1
        if max_len is not None and len(derivs) >= max_len:
            return None
        m = max(proto - leader)
        rest = proto - {m}
        fset = rest
        fsorted = sorted(rest)
        smaller = [v for v in fsorted if v < m]
        cands = _candidates(m, fset, fsorted, smaller, enabled)
        if not cands:
            return None
        if variant == 1:
            pick = None
            for name in _FIRST_ORDER:
                if name in cands:
                    pick = cands[name]
                    break
        elif rng is not None:
            pick = min(
                cands.items(),
                key=lambda kv: (kv[1][2] + rng.random(), len(kv[1][0]),
                                _HEURISTICS.index(kv[0])))[1]
        else:
            pick = min(
                cands.items(),
                key=lambda kv: (kv[1][2], len(kv[1][0]),
                                _HEURISTICS.index(kv[0])))[1]
        insertions, deriv, _cost = pick
        derivs[m] = deriv
        proto = rest
        for v in insertions:
            if v != m and v not in proto and v not in derivs:
                proto.add(v)

    chain = [(v, op, a, b) for v, (op, a, b) in sorted(derivs.items())]
    if not chain:
        return None
    prog = emit_unpinned(puzzle, chain)
    if prog is None:
        prog = emit_unpinned(puzzle, dfs_chain(derivs, targets))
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
    import time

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
    hi = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    for pid in order[lo:hi]:
        p = puzzles[pid]
        t0 = time.time()
        prog = build_boscoster(p)
        dt = time.time() - t0
        if prog is None:
            print(f"{pid}: FAILED {dt:.2f}s")
        else:
            ok, errs, n = replay(p, prog)
            print(f"{pid}: len={n} valid={ok} {dt:.2f}s {errs[:1]}")
