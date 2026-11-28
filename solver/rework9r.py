#!/usr/bin/env python3
"""Prototype #9R — the Recompute-Tax Attack (shared-helper retention).

Design of record: ref/prototype9r-rework-design.md (Nov 27, 2026).
Antonio's ruling reworked prototype #9 (first-target/common-start)
after the Nov 22 measurement refuted the separable first-target pool
and tonight's census refuted the common-start form. What survived:
"shared construction is where the money is." Measured on the current
bank, the shared-construction waste is RECOMPUTATION — instructions
that re-derive a value the program already produced and lost to
register pressure (bank-wide 3,520 instructions, 1.69%; the top 12
puzzles carry 537 recomputes over 4,511 instructions).

Every other search in the portfolio scores a candidate DAG by NODE
COUNT. Prototype #6 proved node count and emitted length diverge
exactly here (DAGs with intrinsic peak liveness 54-65 against 48
registers pay rebuilds no emission order can avoid). #9R's one
distinct move: the objective is TRUE EMITTED LENGTH under the
cost-aware emitter (emitter2, dyn eviction — rebuilds charged), and
the search may invent new derivations, including ones with slightly
more nodes that hold their helpers resident and pay no rebuild tax.

Arms (per the design, fixed in advance):
  Arm A (control) — recover each incumbent's value DAG (first
    attestation) and re-emit it through emitter2/dyn over a small
    order set. Runs on BOTH strata. Expected ~0 to -15 on H.
  Arm B (#9R) — simulated annealing over the value DAG of each
    Stratum H puzzle, scored by emitted length (emitter2/dyn):
      * re-derive a value via an alternative expression over the
        current pool (proposals weighted toward the incumbent's
        most-recomputed values);
      * insert a NEW helper value and re-derive an existing value
        through it (invents basis values CP-SAT cannot);
      * drop a non-target helper, re-deriving its consumers
        without it.
    Budget 300 s/puzzle, one thread. Every candidate program that
    is counted is judged ONLY by validator.replay (via
    emitter2.judge: DCE + replay). validator.py is never modified.
    The bank is never written.

Slice (fixed by the design — do not change):
  Stratum H (heavy): the 12 highest-recompute bank puzzles.
  Stratum C (control): 12 length-matched puzzles with zero
    recomputes. Arm A only.
Win rule: Arm B beats the bank on Stratum H by >= 2% of stratum
length (>= 90 instructions), replay-validated, earns the full
heavy-class run. Any verified decrease at all is a decrease
(Antonio's bar) and is written out; below 2% is reported honestly
as below the full-run bar.

Usage (from solver/):
  python3 rework9r.py [armB_seconds_per_puzzle]
Outputs: ../submissions/prototype9r_slice.jsonl (Arm B wins only),
         ../ref/prototype9r-runlog.jsonl (per-puzzle rows).
"""

import json
import math
import random
import sys
import time

sys.path.insert(0, ".")
sys.setrecursionlimit(1000000)

from boscoster import dfs_chain          # noqa: E402
from emitter2 import (bank_order, dag_levels, derivs_from_program,  # noqa: E402
                      emit_planned, judge, schedule_age,
                      schedule_liveness)
from optimizer import eliminate_dead     # noqa: E402
from recombine_cpsat import _apply       # noqa: E402
from validator import load_puzzles, replay  # noqa: E402

STRATUM_H = ["scored_0405", "scored_0982", "scored_0051", "scored_0808",
             "scored_0036", "scored_0258", "scored_0728", "scored_0183",
             "scored_0729", "scored_0932", "scored_0218", "scored_0264"]
STRATUM_C = ["scored_0020", "scored_0031", "scored_0058", "scored_0087",
             "scored_0094", "scored_0129", "scored_0146", "scored_0159",
             "scored_0163", "scored_0165", "scored_0167", "scored_0168"]
OPS = ["+", "-", "*", "/"]


# ------------------------------------------------------------------
# Census
# ------------------------------------------------------------------

def count_recomputes(puzzle, program):
    """Instructions whose result value was already produced by an
    earlier instruction of the same program (the recompute tax)."""
    regs = [None] * puzzle["registers"]
    for i, v in enumerate(puzzle["starts"]):
        regs[i] = v
    produced = set()
    rec = 0
    for op, a, b, dest in program:
        v = _apply(op, regs[a], regs[b])
        if v in produced:
            rec += 1
        produced.add(v)
        regs[dest] = v
    return rec


def recompute_counts_by_value(puzzle, program):
    """Per-value production counts (values produced 2+ times are
    the recomputed helpers Arm B's proposals are seeded from)."""
    regs = [None] * puzzle["registers"]
    for i, v in enumerate(puzzle["starts"]):
        regs[i] = v
    counts = {}
    for op, a, b, dest in program:
        v = _apply(op, regs[a], regs[b])
        counts[v] = counts.get(v, 0) + 1
        regs[dest] = v
    return counts


# ------------------------------------------------------------------
# Emission scoring (the #9R objective)
# ------------------------------------------------------------------

def emit_score(puzzle, derivs, targets, bank_pos=None,
               orders=("dfs", "bank")):
    """True emitted length of a DAG: emit through emitter2/dyn
    (rebuilds charged), DCE, replay. Returns (dce_len, program)
    for the best of the requested orders, or (None, None). The
    dyn emission is the expensive step (~0.1 s); Arm B's inner
    loop scores with orders=("dfs",) and re-scores its final best
    over both orders (disclosed in the slice report)."""
    best_n, best_prog = None, None
    cand_orders = []
    if "dfs" in orders:
        cand_orders.append(
            [v for v, _o, _a, _b in dfs_chain(derivs, targets)])
    if "bank" in orders and bank_pos is not None:
        cand_orders.append(sorted(
            derivs, key=lambda v: (bank_pos.get(v, 1 << 60), v)))
    for order in cand_orders:
        prog = emit_planned(puzzle, derivs, targets, order,
                            evict="dyn")
        n, _raw = judge(puzzle, prog)
        if n is not None and (best_n is None or n < best_n):
            best_n = n
            best_prog = eliminate_dead(puzzle, prog)
    return best_n, best_prog


def bank_positions(puzzle, bank_program):
    """First-production position of every value in the bank
    program (for the bank emission order)."""
    regs = [None] * puzzle["registers"]
    for i, v in enumerate(puzzle["starts"]):
        regs[i] = v
    pos = {}
    for step, (op, a, b, dest) in enumerate(bank_program):
        v = _apply(op, regs[a], regs[b])
        pos.setdefault(v, step)
        regs[dest] = v
    return pos


# ------------------------------------------------------------------
# Arm A — control: re-emit the incumbent DAG through emitter2/dyn
# ------------------------------------------------------------------

def arm_a(puzzle, bank_program):
    derivs = derivs_from_program(puzzle, bank_program)
    if derivs is None:
        return None, None
    targets = list(puzzle["targets"])
    starts = list(puzzle["starts"])
    orders = {
        "dfs": [v for v, _o, _a, _b in dfs_chain(derivs, targets)],
        "bank": bank_order(puzzle, derivs, bank_program),
        "sched": schedule_liveness(derivs, starts),
        "age": schedule_age(derivs, starts),
    }
    best_n, best_prog = None, None
    for order in orders.values():
        if order is None:
            continue
        prog = emit_planned(puzzle, derivs, targets, order,
                            evict="dyn")
        n, _raw = judge(puzzle, prog)
        if n is not None and (best_n is None or n < best_n):
            best_n = n
            best_prog = eliminate_dead(puzzle, prog)
    return best_n, best_prog


# ------------------------------------------------------------------
# Arm B — SA over the value DAG, scored by emitted length
# ------------------------------------------------------------------

def depends_on(derivs, x, v):
    """True if value x transitively depends on v (so deriving v
    from x would close a cycle)."""
    stack = [x]
    seen = set()
    while stack:
        u = stack.pop()
        if u == v:
            return True
        if u in seen:
            continue
        seen.add(u)
        if u in derivs:
            _op, a, b = derivs[u]
            stack.append(a)
            stack.append(b)
    return False


def alternative_derivations(v, pool, limit):
    """All (op, x, y) over the pool with _apply(op, x, y) == v and
    a legal operation (subtraction positive, division exact)."""
    out = []
    for x in pool:
        y = v - x
        if y in pool:
            out.append(("+", x, y))
        if x > v:
            y = x - v
            if y in pool:
                out.append(("-", x, y))
        if x and v % x == 0:
            y = v // x
            if y in pool:
                out.append(("*", x, y))
    for y in pool:
        if y > 1 and v * y <= limit:
            x = v * y
            if x in pool:
                out.append(("/", x, y))
        x = v + y
        if x in pool:
            out.append(("-", x, y))
    return out


def arm_b(puzzle, bank_program, seconds, rng):
    """Anneal the incumbent's value DAG under the emitted-length
    objective. Returns (best_len, best_program, stats)."""
    targets = list(puzzle["targets"])
    target_set = set(targets)
    starts = set(puzzle["starts"])
    limit = puzzle["value_limit"]
    derivs0 = derivs_from_program(puzzle, bank_program)
    if derivs0 is None:
        return None, None, {"error": "dag recovery failed"}
    bpos = bank_positions(puzzle, bank_program)
    counts = recompute_counts_by_value(puzzle, bank_program)
    hot = sorted((v for v, c in counts.items() if c >= 2),
                 key=lambda v: -counts[v])
    hot_set = set(hot)

    cur = dict(derivs0)
    # SA exploration is scored under the dfs order only (one dyn
    # emission per candidate); the final best is re-scored over
    # both orders below, and that full score is what is reported.
    cur_n, _ = emit_score(puzzle, cur, targets, bpos,
                          orders=("dfs",))
    if cur_n is None:
        return None, None, {"error": "incumbent DAG does not emit"}
    start_n = emit_score(puzzle, derivs0, targets, bpos)[0]
    best = dict(cur)
    best_n = cur_n

    t0 = time.time()
    t_end = t0 + seconds
    iters = 0
    accepted = 0

    while time.time() < t_end:
        frac = 1.0 - (time.time() - t0) / seconds
        temp = 0.05 + 1.45 * frac * frac
        iters += 1
        move = rng.random()
        cand = dict(cur)
        ok_move = False
        if move < 0.60:
            # Re-derive one value via an alternative expression.
            if hot_set and rng.random() < 0.5:
                cand_hot = [v for v in hot if v in cand]
                v = rng.choice(cand_hot) if cand_hot \
                    else rng.choice(list(cand))
            else:
                v = rng.choice(list(cand))
            pool_set = starts | set(cand)
            alts = [d for d in alternative_derivations(v, pool_set,
                                                       limit)
                    if d != cand[v]
                    and not depends_on(cand, d[1], v)
                    and not depends_on(cand, d[2], v)]
            if alts:
                cand[v] = rng.choice(alts)
                ok_move = True
        elif move < 0.85:
            # Insert a new helper w, re-derive an existing value
            # through it.
            pool = list(starts | set(cand))
            pool_set = set(pool)
            x = rng.choice(pool)
            y = rng.choice(pool)
            op = rng.choice(OPS)
            if op == "-" and not x > y:
                x, y = y, x
                if not x > y:
                    continue
            if op == "/" and (y == 0 or x % y):
                continue
            w = _apply(op, x, y)
            if w in pool_set or not (1 <= w <= limit):
                continue
            placed = False
            zs = list(pool_set)
            rng.shuffle(zs)
            for z in zs[:40]:
                for op2 in OPS:
                    for args in ((w, z), (z, w)):
                        if op2 == "-" and not args[0] > args[1]:
                            continue
                        if op2 == "/" and (args[1] == 0
                                           or args[0] % args[1]):
                            continue
                        v = _apply(op2, args[0], args[1])
                        if v in cand and v != w:
                            if depends_on(cand, x, v) \
                                    or depends_on(cand, y, v) \
                                    or depends_on(cand, z, v):
                                continue
                            cand[w] = (op, x, y)
                            cand[v] = (op2, args[0], args[1])
                            placed = True
                            break
                    if placed:
                        break
                if placed:
                    break
            ok_move = placed
        else:
            # Drop a non-target helper; re-derive its consumers
            # without it.
            droppable = [v for v in cand if v not in target_set]
            if droppable:
                u = rng.choice(droppable)
                consumers = [c for c, (_o, a, b) in cand.items()
                             if a == u or b == u]
                pool_set = (starts | set(cand)) - {u}
                trial = dict(cand)
                del trial[u]
                feasible = True
                for c in consumers:
                    alts = [d for d in
                            alternative_derivations(c, pool_set,
                                                     limit)
                            if (d[1] in trial or d[1] in starts)
                            and (d[2] in trial or d[2] in starts)
                            and not depends_on(trial, d[1], c)
                            and not depends_on(trial, d[2], c)]
                    if not alts:
                        feasible = False
                        break
                    trial[c] = rng.choice(alts)
                if feasible:
                    cand = trial
                    ok_move = True
        if not ok_move:
            continue
        # Full validity: acyclic + every value derivable + all
        # targets covered.
        levels = dag_levels(cand, starts)
        if levels is None:
            continue
        if any(t not in starts and t not in levels
               for t in target_set):
            continue
        n, _prog = emit_score(puzzle, cand, targets, bpos,
                              orders=("dfs",))
        if n is None:
            continue
        delta = n - cur_n
        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            cur, cur_n = cand, n
            accepted += 1
            if n < best_n:
                best, best_n = dict(cand), n
    # Final: re-score the best DAG over both emission orders; the
    # reported length is that full emitted score.
    best_n, best_prog = emit_score(puzzle, best, targets, bpos)
    stats = {"iters": iters, "accepted": accepted,
             "start_len": start_n,
             "wall": round(time.time() - t0, 1)}
    return best_n, best_prog, stats


# ------------------------------------------------------------------
# Slice driver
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
    arm_b_secs = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
    puzzles = load_puzzles("../data/puzzles.csv")
    bank = load_bank("../submissions/programs_best_dce.jsonl")
    rng = random.Random(90210)
    # Resumable: rows already in the runlog (from an interrupted
    # run) are skipped, their numbers folded into the totals, and
    # both outputs are appended to rather than truncated.
    done = {}
    try:
        for line in open("../ref/prototype9r-runlog.jsonl"):
            line = line.strip()
            if line:
                r = json.loads(line)
                done[r["id"]] = r
    except FileNotFoundError:
        pass
    out = open("../submissions/prototype9r_slice.jsonl", "a")
    log = open("../ref/prototype9r-runlog.jsonl", "a")
    totals = {"H_bank": 0, "H_armA": 0, "H_armB": 0,
              "C_bank": 0, "C_armA": 0,
              "H_rec_before": 0, "H_rec_after": 0}
    for r in done.values():
        s = r["stratum"]
        totals[f"{s}_bank"] += r["bank"]
        totals[f"{s}_armA"] += r["armA"] if r["armA"] else r["bank"]
        if s == "H":
            totals["H_armB"] += r["armB"] if r["armB"] else r["bank"]
            totals["H_rec_before"] += r["rec_before"]
            totals["H_rec_after"] += r.get("rec_after",
                                           r["rec_before"])
    for stratum, ids, run_b in (("H", STRATUM_H, True),
                                ("C", STRATUM_C, False)):
        for pid in ids:
            if pid in done:
                continue
            p = puzzles[pid]
            bank_prog = bank[pid]
            bank_n = len(bank_prog)
            rec_before = count_recomputes(p, bank_prog)
            row = {"id": pid, "stratum": stratum, "bank": bank_n,
                   "rec_before": rec_before}
            t0 = time.time()
            a_n, _a_prog = arm_a(p, bank_prog)
            row["armA"] = a_n
            row["armA_wall"] = round(time.time() - t0, 1)
            totals[f"{stratum}_bank"] += bank_n
            totals[f"{stratum}_armA"] += a_n if a_n else bank_n
            if stratum == "H":
                totals["H_rec_before"] += rec_before
            if run_b:
                t0 = time.time()
                b_n, b_prog, stats = arm_b(p, bank_prog,
                                           arm_b_secs, rng)
                row["armB"] = b_n
                row["armB_stats"] = stats
                row["armB_wall"] = round(time.time() - t0, 1)
                totals["H_armB"] += b_n if b_n else bank_n
                if b_prog is not None and b_n is not None \
                        and b_n < bank_n:
                    ok, errs, nn = replay(p, b_prog)
                    assert ok and nn == b_n, (pid, errs, nn, b_n)
                    rec_after = count_recomputes(p, b_prog)
                    row["rec_after"] = rec_after
                    totals["H_rec_after"] += rec_after
                    out.write(json.dumps(
                        {"id": pid, "n": b_n, "src": "rework9r",
                         "program": b_prog}) + "\n")
                    out.flush()
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
    out.close()
    log.close()
    print("TOTALS " + json.dumps(totals), flush=True)
    h_delta = totals["H_bank"] - totals["H_armB"]
    print(f"H: bank {totals['H_bank']} -> ArmB {totals['H_armB']} "
          f"(delta {-h_delta:+d}); win rule needs delta >= "
          f"{math.ceil(0.02 * totals['H_bank'])}", flush=True)


if __name__ == "__main__":
    main()
