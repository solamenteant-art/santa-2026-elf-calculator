#!/usr/bin/env python3
"""Batch factor-pair pass over a programs JSONL (fleet wrapper).

Factor-pair re-solve (ref/factorpair-slicetest.md, WIN — seat as a
repair-move family): re-solve single targets by factoring the
perturbed forms T+-b and T*b, looking up both factors in a hash of
values reachable in <=2 ops from the incumbent's pool. On the
standard slice it banked 12 programs, -35 total, and every changed
derivation carried the method's shapes. This wrapper seats the
machinery from solver/factorpair.py (imported read-only) in the
fleet rotation with the standard pass shape: identical CLI, record
format and resumability to repair_sa_pass.py / rework9r_pass.py.
Records are (id, n, src, program) with src="factorpair", so
merge_shards.py consumes the output unchanged. The best program
kept is never worse than the incumbent.

PRODUCTION FORM (the slice test's measured constraints, binding):
the <=2-op hash screen is a RECALL instrument, not a price — it
predicted wins on 20.4% of ~474k slice candidates and 59% of
everything it sent to composition failed to deliver. So this pass
never spends emission budget on screen evidence: candidates are
generated, priced on the EXACT L2 DAG delta (needed non-start
values before vs after substitution), and only L2-negative
candidates are composed (emitter2/dyn + DCE + replay, via
rework9r.emit_score). Substitutions are applied one per target —
the best L2-negative candidate that still delivers — and every
candidate is RE-PRICED against the evolving DAG before it is
composed, because an earlier application can consume its cone.
Joint-combination search is deliberately absent: on the slice,
joint composition added 0 beyond the best single substitution on
every puzzle; wins are single-target events.

Generation is deadline-bounded (the unbounded first slice run hit
an >11 min generation on scored_0022): candidate generation gets
at most 60% of the per-puzzle budget, L2 pricing runs to 85%,
composition uses the remainder; the module's per-(T, b, form) cap
of 128 on-demand cost-2 lookups is carried in unchanged. On a
phase deadline the partial work is used as-is and the puzzle is
flagged in its telemetry line.

The search is deterministic given the incumbent (the seed_base
argument is accepted for CLI uniformity and unused); only the
wall-clock phase deadlines can make a borderline puzzle's result
vary between runs under a tight budget.

Per-puzzle fault tolerance: any exception inside the improvement
search for one puzzle is caught, the incumbent is recorded for
that puzzle, and the pass continues — one bad puzzle never kills
a fleet block. Resumable by id: ids already in the out file are
skipped.

Usage (from solver/):
  factorpair_pass.py [in.jsonl] [out.jsonl] [start] [end]
                     [secs_per_puzzle] [seed_base]
secs_per_puzzle defaults to 150 (total per-puzzle wall budget
across generation, pricing and composition).
"""

import csv
import json
import sys
import time

sys.path.insert(0, ".")
sys.setrecursionlimit(1000000)
from emitter2 import derivs_from_program  # noqa: E402
from factorpair import (ReachHash, exclusive_cones,  # noqa: E402
                        gen_candidates, needed_count)
from rework9r import bank_positions, emit_score  # noqa: E402
from validator import replay  # noqa: E402

GEN_FRACTION = 0.60    # of secs: candidate generation deadline
PRICE_FRACTION = 0.85  # of secs: L2 pricing deadline
COMPOSE_CAP = 3        # compositions tried per target

in_path = sys.argv[1] if len(sys.argv) > 1 else "../submissions/programs_best_dce.jsonl"
out_path = sys.argv[2] if len(sys.argv) > 2 else "../submissions/programs_factorpair.jsonl"
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 150.0
seed_base = int(sys.argv[6]) if len(sys.argv) > 6 else 81500000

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

try:
    incumbent = {}
    for line in open(in_path):
        r = json.loads(line)
        incumbent[r["id"]] = r
except FileNotFoundError:
    print(f"factorpair pass: input file not found: {in_path}",
          file=sys.stderr)
    sys.exit(2)

done = set()
try:
    for line in open(out_path):
        done.add(json.loads(line)["id"])
except FileNotFoundError:
    pass


def improve(puzzle, prog, budget):
    """One puzzle's production factor-pair search. Returns
    (best_prog, stats) with best_prog never worse than prog."""
    t0 = time.time()
    deadline = t0 + budget
    stats = {"gen": 0, "gen_trunc": False, "l2_priced": 0,
             "l2neg": 0, "composed": 0, "applied": 0}
    targets = list(puzzle["targets"])
    starts = set(puzzle["starts"])
    bank_n = len(prog)
    derivs0 = derivs_from_program(puzzle, prog)
    if derivs0 is None:
        stats["error"] = "dag recovery failed"
        return prog, stats
    base_needed = needed_count(derivs0, starts, targets)
    if base_needed is None:
        stats["error"] = "incumbent dag incomplete/cyclic"
        return prog, stats
    excl, anc = exclusive_cones(derivs0, starts, targets)
    pool = set(derivs0) | starts
    reach = ReachHash(pool, puzzle["value_limit"])

    # --- generation (deadline-bounded; partial set priced as-is)
    cands, truncated = gen_candidates(
        puzzle, derivs0, anc, excl, reach, targets,
        deadline=t0 + GEN_FRACTION * budget)
    stats["gen"] = sum(len(v) for v in cands.values())
    stats["gen_trunc"] = truncated

    # --- L2 exact pricing against the incumbent; keep only the
    # L2-negative candidates (the production gate: the screen
    # alone never earns a composition).
    price_deadline = t0 + PRICE_FRACTION * budget
    per_target = {}
    priced_count = 0
    for T, lst in cands.items():
        neg = []
        for c in lst:
            if c["screen"] > excl[T] + 1:
                continue
            if priced_count % 256 == 0 \
                    and time.time() > price_deadline:
                stats["price_trunc"] = True
                break
            d1 = dict(derivs0)
            d1.update(c["new_nodes"])
            d1[T] = c["t_deriv"]
            nc = needed_count(d1, starts, targets)
            priced_count += 1
            if nc is None:
                continue
            delta = nc - base_needed
            if delta < 0:
                neg.append((delta, c["screen"], c))
        if neg:
            neg.sort(key=lambda x: (x[0], x[1]))
            per_target[T] = neg
    stats["l2_priced"] = priced_count
    stats["l2neg"] = sum(len(v) for v in per_target.values())
    if not per_target:
        return prog, stats

    # --- sequential application: one substitution per target,
    # best L2 first; every candidate re-priced exactly against
    # the evolving DAG before any emission budget is spent on it.
    bpos = bank_positions(puzzle, prog)
    cur_derivs, cur_needed = derivs0, base_needed
    cur_n, cur_prog = bank_n, prog
    for T in sorted(per_target, key=lambda t: per_target[t][0][0]):
        if time.time() > deadline:
            stats["apply_trunc"] = True
            break
        composed = 0
        for _delta, _screen, c in per_target[T]:
            if composed >= COMPOSE_CAP or time.time() > deadline:
                break
            d1 = dict(cur_derivs)
            d1.update(c["new_nodes"])
            d1[T] = c["t_deriv"]
            nc = needed_count(d1, starts, targets)
            if nc is None or nc - cur_needed >= 0:
                continue  # cone consumed or cyclic: no emission
            n, new_prog = emit_score(puzzle, d1, targets, bpos)
            composed += 1
            stats["composed"] += 1
            if n is not None and n < cur_n:
                cur_derivs, cur_needed = d1, nc
                cur_n, cur_prog = n, new_prog
                stats["applied"] += 1
                break  # one substitution per target
    return cur_prog, stats


out = open(out_path, "a")
total_in = total_out = 0
for idx, pid in enumerate(order):
    if idx < start or idx >= end or pid in done or pid not in incumbent:
        continue
    p = puzzles[pid]
    prog = incumbent[pid]["program"]
    best, best_n = prog, len(prog)
    note = ""
    t0 = time.time()
    try:
        cand_prog, stats = improve(p, prog, secs)
        if cand_prog is not None and len(cand_prog) < best_n:
            best, best_n = cand_prog, len(cand_prog)
        note = (f"gen={stats.get('gen')} "
                f"l2neg={stats.get('l2neg')} "
                f"applied={stats.get('applied')}")
        if stats.get("gen_trunc"):
            note += " gen-trunc"
        if stats.get("price_trunc"):
            note += " price-trunc"
        if stats.get("apply_trunc"):
            note += " apply-trunc"
        if "error" in stats:
            note = f"improve: {stats['error']}"
    except Exception as e:  # one puzzle must never kill the pass
        note = f"exception: {type(e).__name__}: {e}"
    ok, _, n = replay(p, best)
    if not ok or n > len(prog):
        best, n = prog, len(prog)
    total_in += len(prog)
    total_out += n
    out.write(json.dumps({"id": pid, "n": n, "src": "factorpair",
                          "program": best}) + "\n")
    out.flush()
    print(f"{idx + 1}/1000 {pid} in={len(prog)} best={n} "
          f"saved={len(prog) - n} {note} {time.time() - t0:.1f}s",
          flush=True)
print(f"factorpair pass done: in={total_in} out={total_out} "
      f"saved={total_in - total_out}")
