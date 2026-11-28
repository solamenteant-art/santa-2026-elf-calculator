#!/usr/bin/env python3
"""Backward dictionary v2 + PRELOADED POWER DICTIONARY (Drawer 2,
test D2-2) — variant of solver/backward_dict2.py that changes NO
existing file's behaviour: it builds the standard dictionary, then
augments it with every power value 2^k, 3^k, 5^k and 2^a*3^b up to
the puzzle's value_limit, each priced at its TRUE derivation cost
under the dictionary's own accounting (the seeded ladder's rule:
cost = cost[a] + cost[b] + 1 for a one-op derivation (op, a, b),
found by relaxation over the augmented dictionary — powers may be
built from other powers). A preload entry replaces an existing
dictionary entry only when it is strictly cheaper, so on paper the
augmented dictionary dominates the standard one; whether that
helps or hurts the SEARCH (the public claim under test says it
hurts) is what the slice test measures, in length and in wall time.

build_backward2_preload() runs backward_dict2.build_backward2 with
backward_dict2.build_dictionary temporarily swapped for the
augmenting wrapper (restored afterwards, even on error).
"""

import sys

sys.path.insert(0, ".")
import backward_dict2  # noqa: E402
from backward_dict import build_dictionary as _build_dictionary_std  # noqa: E402


def power_values(limit):
    """All 2^k, 3^k, 5^k and 2^a*3^b (a, b >= 1) with value <= limit,
    plus the pure powers (already covered by the 2^a*3^b family only
    for base 2/3 mixes; pure 5^k and 3^k/2^k are added explicitly)."""
    vals = set()
    p = 2
    while p <= limit:
        vals.add(p)
        p *= 2
    p = 3
    while p <= limit:
        vals.add(p)
        p *= 3
    p = 5
    while p <= limit:
        vals.add(p)
        p *= 5
    a = 2
    while a <= limit:
        b = 3
        while a * b <= limit:
            vals.add(a * b)
            b *= 3
        a *= 2
    return sorted(vals)


def _apply(op, x, y):
    if op == "+":
        return x + y
    if op == "-":
        return x - y if x > y else None
    if op == "*":
        return x * y
    if op == "/":
        return x // y if y and x % y == 0 else None
    return None


def _best_one_op(v, cost, limit):
    """Cheapest one-op derivation of v from values already in `cost`,
    priced cost[a] + cost[b] + 1 (the ladder's accounting). Structured
    candidate set: factor pairs (x), complement pairs against small
    or dictionary-resident partners (+), overshoot pairs (-), and
    multiple pairs (/). Returns (price, (op, a, b)) or None."""
    best = None

    def consider(op, a, b):
        nonlocal best
        if a not in cost or b not in cost:
            return
        if _apply(op, a, b) != v:
            return
        price = cost[a] + cost[b] + 1
        if best is None or price < best[0]:
            best = (price, (op, a, b))

    # multiplication: factor pairs. Every v here is 2/3/5-smooth by
    # construction, so enumerate its smooth divisors from the
    # exponent ranges instead of trial-dividing up to sqrt(v).
    exps = []
    w = v
    for prime in (2, 3, 5):
        e = 0
        while w % prime == 0:
            w //= prime
            e += 1
        exps.append(e)
    if w == 1:
        from itertools import product as _product
        for ea, eb, ec in _product(*(range(e + 1) for e in exps)):
            d = (2 ** ea) * (3 ** eb) * (5 ** ec)
            if 2 <= d * d <= v * 1 and d <= v // 2:
                consider("*", d, v // d)
    # addition: v = a + (v - a) for resident a; doubling included
    if v // 2 * 2 == v:
        consider("+", v // 2, v // 2)
    for a in (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 27, 32, 64):
        if a < v:
            consider("+", a, v - a)
            consider("+", v - a, a)
    # subtraction: v = (v + b) - b for resident small b
    for b in (1, 2, 3, 4, 5, 6, 8, 9, 16, 27, 32, 64):
        consider("-", v + b, b)
    # division: v = (v * b) / b for resident small b, within limit
    for b in (2, 3, 4, 5, 6, 8, 9, 10, 16, 32):
        if v * b <= limit:
            consider("/", v * b, b)
    return best


def build_dictionary_preload(puzzle, max_cost=4):
    """Standard dictionary + preloaded powers at true derivation
    cost. Returns (cost, deriv, stats) — the third element is
    variant-only bookkeeping for the slice record."""
    cost, deriv = _build_dictionary_std(puzzle, max_cost=max_cost)
    cost = dict(cost)
    deriv = dict(deriv)
    limit = puzzle["value_limit"]
    starts = set(puzzle["starts"])
    missing = [v for v in power_values(limit) if v not in starts]
    added = improved = 0
    # relaxation: powers can be built from other powers, so iterate
    # until a full pass prices nothing new
    for _round in range(64):
        progress = False
        for v in missing:
            got = _best_one_op(v, cost, limit)
            if got is None:
                continue
            price, d = got
            if v not in cost:
                cost[v] = price
                deriv[v] = d
                added += 1
                progress = True
            elif price < cost[v]:
                cost[v] = price
                deriv[v] = d
                improved += 1
                progress = True
        if not progress:
            break
    unpriced = sum(1 for v in missing if v not in cost)
    stats = {"powers_total": len(missing), "powers_added": added,
             "powers_improved": improved, "powers_unpriced": unpriced}
    return cost, deriv, stats


def _build_dictionary_augmented(puzzle, max_cost=4):
    cost, deriv, _stats = build_dictionary_preload(puzzle,
                                                   max_cost=max_cost)
    return cost, deriv


def build_backward2_preload(puzzle, max_len=None, dict_budget=4,
                            seconds=None,
                            beam_width=backward_dict2.BEAM_WIDTH):
    """build_backward2 with the dictionary preloaded with powers.
    The swap is scoped to this call and always restored."""
    original = backward_dict2.build_dictionary
    backward_dict2.build_dictionary = _build_dictionary_augmented
    try:
        return backward_dict2.build_backward2(
            puzzle, max_len=max_len, dict_budget=dict_budget,
            seconds=seconds, beam_width=beam_width)
    finally:
        backward_dict2.build_dictionary = original


if __name__ == "__main__":
    import csv
    import json
    import time

    from validator import replay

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
        _c, _d, stats = build_dictionary_preload(p)
        t0 = time.time()
        prog = build_backward2_preload(p, seconds=90)
        dt = time.time() - t0
        if prog is None:
            print(f"{pid}: FAILED {dt:.2f}s powers={stats}")
        else:
            ok, errs, n = replay(p, prog)
            print(f"{pid}: len={n} valid={ok} {dt:.2f}s powers={stats} "
                  f"{errs[:1]}")
