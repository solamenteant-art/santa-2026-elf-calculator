#!/usr/bin/env python3
"""Batch D2-6 Round A pass over a programs JSONL (fleet wrapper).

D2-6 (ref/drawer2-d26-egraph-spike.md, VERDICT YES, scoped) showed
that e-graph Round A — one-step recombination over the incumbent
DAG's pool, equality-directed — finishes exhaustively at ~2.4k
inserted nodes per puzzle and finds rare alternative derivations
that price at delta <= -1 under EXACT exclusive-cost DAG accounting
(the D2-3 screening law). This wrapper seats that machinery in the
fleet rotation with the standard pass shape: identical CLI, record
format and resumability to repair_sa_pass.py / rework9r_pass.py.
Records are (id, n, src, program) with src="d26_rounda", so
merge_shards.py consumes the output unchanged. The best program
kept is never worse than the incumbent.

Per puzzle: saturate the incumbent DAG (d26_egraph.saturate),
price every Round A equality that is not the incumbent's own
derivation with the spike's exact Pricer, collect delta <= -1 wins,
then apply wins JOINTLY where they stay independent: candidates are
re-priced exactly against the evolving DAG (fresh Pricer per step),
applied tentatively, and kept only when the composed program
replay-verifies strictly shorter (d26_egraph.verify_equality,
judged only by validator.replay). The answer is the shortest
verified program among the joint composition, the best single-win
composition, and the incumbent.

Round B is NOT included: the scoped full-build files it only in
price-before-insert form (candidates generated from values whose
exclusive cone >= 2, priced before any insertion), and the spike
code does not expose that form — saturate() keeps its candidate
stash internal, its B1/B2 generation is inline and insert-first,
and no exclusive-cone primitive exists in the spike code (the
Pricer prices whole replacements; it exposes no per-value cone
sizes). Building that generator would be a second engine, so this
pass ships Round A only (see ref/d26-rounda-pass-build.md).
saturate()'s internal Round B prefix is computed and discarded;
its cost is bounded by the same node/wall budgets.

Per-puzzle fault tolerance: any exception for one puzzle is caught,
the incumbent is recorded for that puzzle, and the pass continues —
one bad puzzle never kills a fleet block. Resumable by id: ids
already in the out file are skipped.

Usage (from solver/):
  d26_rounda_pass.py [in.jsonl] [out.jsonl] [start] [end]
                     [secs] [seed_base]
secs defaults to 120 and is the per-puzzle wall budget for the
search phases (saturation + pricing + composition attempts).
seed_base is accepted for CLI uniformity with the other fleet
passes; the method is deterministic and does not use it.
"""

import csv
import json
import sys
import time

sys.path.insert(0, ".")
sys.setrecursionlimit(1000000)
from d26_egraph import Pricer, canon, needed_set, saturate, \
    verify_equality  # noqa: E402
from emitter2 import derivs_from_program  # noqa: E402
from validator import replay  # noqa: E402

NODE_BUDGET = 50000   # the spike's stated budget; Round A finishes ~2.4k
VERIFY_TOP = 5        # single-win compositions attempted per puzzle

in_path = sys.argv[1] if len(sys.argv) > 1 else "../submissions/programs_best_dce.jsonl"
out_path = sys.argv[2] if len(sys.argv) > 2 else "../submissions/programs_d26_rounda.jsonl"
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 120.0
seed_base = int(sys.argv[6]) if len(sys.argv) > 6 else 71500000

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
    print(f"d26_rounda pass: input file not found: {in_path}",
          file=sys.stderr)
    sys.exit(2)

done = set()
try:
    for line in open(out_path):
        done.add(json.loads(line)["id"])
except FileNotFoundError:
    pass


def search_puzzle(p, prog, t0):
    """Round A search for one puzzle. Returns (best_prog, note).
    best_prog is a replay-verified program strictly shorter than
    prog, or prog itself when nothing verified shorter was found.
    Raises on internal failure; the caller records the incumbent."""
    bank_len = len(prog)
    derivs0 = derivs_from_program(p, prog)
    if derivs0 is None:
        return prog, "derivs_from_program cycle; incumbent kept"
    _g, stats, equalities = saturate(p, derivs0,
                                     node_budget=NODE_BUDGET,
                                     wall_budget=secs)
    pricer = Pricer(p, derivs0)
    inc_canon = {v: canon(*d) for v, d in derivs0.items()}

    # Price every Round A equality that is not the incumbent's own
    # derivation; collect exact delta <= -1 wins.
    wins = []  # (delta, v, enode, d1)
    n_priced = 0
    for eq in equalities:
        if eq["round"] != "A":
            continue  # Round B: not seated in this pass (see docstring)
        v, e = eq["v"], eq["enode"]
        if e == inc_canon[v]:
            continue
        priced = pricer.price(eq)
        if priced is None:
            continue  # cyclic replacement, rejected unpriced-or-priced
        delta, d1, _need1 = priced
        n_priced += 1
        if delta <= -1:
            wins.append((delta, v, e, d1))
    wins.sort(key=lambda w: (w[0], w[1], w[2]))
    note = (f"nodes={stats['final_inserted']} "
            f"eqA={stats['equalities_round_a']} priced={n_priced} "
            f"wins={len(wins)}")
    if not wins:
        return prog, note + " no-win"

    starts = set(p["starts"])
    targets = list(p["targets"])

    # Phase 1: each top win composed on its own (the spike's method).
    best_prog, best_len = prog, bank_len
    for _delta, _v, _e, d1 in wins[:VERIFY_TOP]:
        if time.time() - t0 > secs:
            note += " budget-stop"
            break
        need1 = needed_set(d1, targets, starts)
        n, cand, _how = verify_equality(p, d1, need1, prog, bank_len)
        if n is not None and n < best_len:
            best_len, best_prog = n, cand

    # Phase 2: joint application. Re-price each candidate against
    # the evolving DAG; apply tentatively; keep only when the
    # composed program verifies strictly shorter than the running
    # joint best; otherwise revert that one substitution.
    cur = dict(derivs0)
    joint_prog, joint_len = prog, bank_len
    applied = 0
    for _delta, v, e, _d1 in wins:
        if time.time() - t0 > secs:
            note += " budget-stop-joint"
            break
        trial_pricer = Pricer(p, cur)
        priced = trial_pricer.price(
            {"v": v, "enode": e, "round": "A", "witness": None})
        if priced is None:
            continue  # became cyclic against the evolved DAG
        delta2, _td1, _n = priced
        if delta2 > -1:
            continue  # no longer independent: its cone was consumed
        prev = cur[v]
        cur[v] = e
        need = needed_set(cur, targets, starts)
        n, cand, _how = verify_equality(p, cur, need, prog, bank_len)
        if n is not None and n < joint_len:
            joint_len, joint_prog = n, cand
            applied += 1
        else:
            cur[v] = prev  # composition failed or not shorter: revert
    note += f" applied_jointly={applied}"
    if joint_len < best_len:
        best_len, best_prog = joint_len, joint_prog
    return best_prog, note


out = open(out_path, "a")
total_in = total_out = 0
for idx, pid in enumerate(order):
    if idx < start or idx >= end or pid in done or pid not in incumbent:
        continue
    p = puzzles[pid]
    prog = incumbent[pid]["program"]
    best = prog
    note = ""
    t0 = time.time()
    try:
        best, note = search_puzzle(p, prog, t0)
    except Exception as e:  # one puzzle must never kill the pass
        best, note = prog, f"exception: {type(e).__name__}: {e}"
    ok, _, n = replay(p, best)
    if not ok or n > len(prog):
        best, n = prog, len(prog)
    total_in += len(prog)
    total_out += n
    out.write(json.dumps({"id": pid, "n": n, "src": "d26_rounda",
                          "program": best}) + "\n")
    out.flush()
    print(f"{idx + 1}/1000 {pid} in={len(prog)} best={n} "
          f"saved={len(prog) - n} {note} {time.time() - t0:.1f}s",
          flush=True)
print(f"d26_rounda pass done: in={total_in} out={total_out} "
      f"saved={total_in - total_out}")
