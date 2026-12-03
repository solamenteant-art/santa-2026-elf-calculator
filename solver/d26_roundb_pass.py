#!/usr/bin/env python3
"""Batch D2-6 Round B pass over a programs JSONL (fleet wrapper).

Round B in PRICE-BEFORE-INSERT form, as scoped by the D2-6 spike
(ref/drawer2-d26-egraph-spike.md §5) and the Round A build report
(ref/d26-rounda-pass-build.md): derivations of a pool value through
exactly ONE new intermediate witness h, where candidates are
generated from the incumbent side (values whose exclusive cone is
>= 1), priced EXACTLY (d26_egraph.Pricer, the D2-3 exclusive-cone
law) before any insertion, and only priced delta <= -1 candidates
are ever applied. The spike's insert-first form is NOT used: it
spent a 50,000-node budget inserting witnesses that priced at +1
(5,702 of 5,708). Engine: solver/d26_egraph_b.py (stash without
insertion, dominator exclusive cones, incumbent-side generation).

Standard fleet pass shape — identical CLI, record format and
resumability to d26_rounda_pass.py / repair_sa_pass.py. Records are
(id, n, src, program) with src="d26_roundb", so merge_shards.py
consumes the output unchanged. The recorded program is never worse
than the incumbent (final replay guard).

Per puzzle: build the stash (Round A enumeration, no insertion) ->
exclusive cones -> generate witness candidates -> price all
against the incumbent DAG -> compose top wins singly -> apply
wins jointly with exact re-pricing against the evolving DAG
(tentative application + composition gate, as Round A) -> bounded
lookahead: leftover candidates sharing one witness are re-priced
against a DAG holding that single witness (marginal witness cost
0), one level deep, and applied as a group only when their exact
joint price is negative and the composition verifies shorter.

Per-puzzle fault tolerance and resumability mirror Round A.
seed_base is accepted for CLI uniformity; the method is
deterministic and does not use it. secs is the per-puzzle wall
budget for all search phases.

Usage (from solver/):
  d26_roundb_pass.py [in.jsonl] [out.jsonl] [start] [end]
                     [secs] [seed_base]
"""

import csv
import json
import sys
import time

sys.path.insert(0, ".")
sys.setrecursionlimit(1000000)
from d26_egraph import Pricer, needed_set, verify_equality  # noqa: E402
from d26_egraph_b import build_stash, exclusive_cones, \
    generate_candidates  # noqa: E402
from emitter2 import derivs_from_program  # noqa: E402
from validator import replay  # noqa: E402

VERIFY_TOP = 5        # single-win compositions attempted per puzzle

in_path = sys.argv[1] if len(sys.argv) > 1 else "../submissions/programs_best_dce.jsonl"
out_path = sys.argv[2] if len(sys.argv) > 2 else "../submissions/programs_d26_roundb.jsonl"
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
    print(f"d26_roundb pass: input file not found: {in_path}",
          file=sys.stderr)
    sys.exit(2)

done = set()
try:
    for line in open(out_path):
        done.add(json.loads(line)["id"])
except FileNotFoundError:
    pass


def reprice(p, cur, cand):
    """Exact price of a Round B candidate against an arbitrary
    working DAG. If the witness is already in the DAG its marginal
    cost is 0 and the candidate prices as a plain replacement;
    otherwise the Pricer adds the witness node itself.

    Returns None when the candidate must be skipped: its value is
    no longer needed in this DAG (an earlier joint application
    orphaned it — the Pricer's unconditional +1 witness charge
    assumes the replacement makes the witness reachable, which a
    dead value violates; its internal cross-check fires on
    exactly that case), or the Pricer's cross-check rejects the
    price for any other reason. A refused price is never trusted
    in either direction."""
    if cand["v"] not in needed_set(cur, p["targets"],
                                    set(p["starts"])):
        return None
    h, _eh = cand["witness"]
    pricer = Pricer(p, cur)
    try:
        if h in cur:
            return pricer.price(
                {"v": cand["v"], "enode": cand["enode"],
                 "round": "B", "witness": None})
        return pricer.price(cand)
    except AssertionError:
        return None


def apply_to(cur, cand):
    """New DAG dict with the candidate applied (witness inserted
    if absent). Pure: the input dict is not mutated."""
    h, eh = cand["witness"]
    trial = dict(cur)
    if h not in trial:
        trial[h] = eh
    trial[cand["v"]] = cand["enode"]
    return trial


def search_puzzle(p, prog, t0):
    """Round B price-before-insert search for one puzzle. Returns
    (best_prog, note); best_prog is replay-verified strictly
    shorter than prog, or prog itself. Raises on internal failure;
    the caller records the incumbent."""
    bank_len = len(prog)
    derivs0 = derivs_from_program(p, prog)
    if derivs0 is None:
        return prog, "derivs_from_program cycle; incumbent kept"
    starts = set(p["starts"])
    targets = list(p["targets"])

    def remaining():
        return secs - (time.time() - t0)

    stash, sstats = build_stash(p, derivs0,
                                wall_budget=max(10.0, remaining()))
    excl, need0 = exclusive_cones(p, derivs0)
    cands, gstats = generate_candidates(p, derivs0, stash, excl,
                                        need0, min_cone=1)
    note = (f"stash={sstats['stash_size']} "
            f"complete={sstats['stash_complete']} "
            f"cands={gstats['candidates_generated']} "
            f"wit={gstats['distinct_witnesses']}")

    # Price EVERY candidate against the incumbent DAG before any
    # insertion. delta <= -1 collects as wins.
    pricer = Pricer(p, derivs0)
    wins = []             # (delta, cand, d1)
    single_delta = {}     # (v, enode) -> delta or None (cyclic)
    n_priced = 0
    for i, cand in enumerate(cands):
        if i % 256 == 255 and remaining() <= 0:
            note += " budget-stop-pricing"
            break
        priced = pricer.price(cand)
        if priced is None:
            single_delta[(cand["v"], cand["enode"])] = None
            continue
        delta, d1, _n = priced
        n_priced += 1
        single_delta[(cand["v"], cand["enode"])] = delta
        if delta <= -1:
            wins.append((delta, cand, d1))
    wins.sort(key=lambda w: (w[0], w[1]["v"], w[1]["enode"]))
    note += f" priced={n_priced} wins={len(wins)}"
    if not wins and remaining() <= 0:
        return prog, note + " no-win"

    # Phase 1: each top win composed on its own (the spike's
    # method), judged only by replay via verify_equality.
    best_prog, best_len = prog, bank_len
    for _delta, _cand, d1 in wins[:VERIFY_TOP]:
        if remaining() <= 0:
            note += " budget-stop"
            break
        need1 = needed_set(d1, targets, starts)
        n, cand_prog, _how = verify_equality(p, d1, need1, prog,
                                             bank_len)
        if n is not None and n < best_len:
            best_len, best_prog = n, cand_prog

    # Phase 2: joint application of the single wins. Re-price each
    # against the evolving DAG; apply tentatively; keep only when
    # the composed program verifies strictly shorter than the
    # running joint best; otherwise revert that one substitution.
    cur = dict(derivs0)
    joint_prog, joint_len = prog, bank_len
    applied = 0
    applied_keys = set()
    for _delta, cand, _d1 in wins:
        if remaining() <= 0:
            note += " budget-stop-joint"
            break
        priced = reprice(p, cur, cand)
        if priced is None:
            continue  # became cyclic against the evolved DAG
        if priced[0] > -1:
            continue  # no longer independent: cone consumed
        trial = apply_to(cur, cand)
        need = needed_set(trial, targets, starts)
        n, cand_prog, _how = verify_equality(p, trial, need, prog,
                                             bank_len)
        if n is not None and n < joint_len:
            joint_len, joint_prog = n, cand_prog
            cur = trial
            applied += 1
            applied_keys.add((cand["v"], cand["enode"]))
    note += f" applied_jointly={applied}"

    # Phase 2b: bounded lookahead — witness-sharing groups. A
    # candidate that priced >= 0 alone can win once its witness is
    # paid for by a sibling. Groups of >= 2 unapplied candidates
    # sharing one witness are re-priced exactly, one member at a
    # time, against a DAG holding that single witness; the group
    # is applied only if the chosen members each price <= -1 in
    # sequence and the joint composition verifies shorter.
    groups = {}
    for cand in cands:
        key = (cand["v"], cand["enode"])
        if key in applied_keys:
            continue
        d0 = single_delta.get(key, 0)
        if d0 is not None and d0 <= -1:
            continue  # was a win; Phase 2 owned it
        groups.setdefault(cand["witness"][0], []).append(cand)
    groups_applied = 0
    for h, members in sorted(groups.items()):
        if remaining() <= 0:
            note += " budget-stop-groups"
            break
        if len(members) < 2 or h in cur:
            continue
        _h, eh = members[0]["witness"]
        trial = dict(cur)
        trial[h] = eh
        chosen = 0
        for cand in sorted(members,
                           key=lambda c: (c["v"], c["enode"])):
            if remaining() <= 0:
                break
            priced = reprice(p, trial, cand)
            if priced is None or priced[0] > -1:
                continue
            trial = apply_to(trial, cand)
            chosen += 1
        if not chosen:
            continue
        need = needed_set(trial, targets, starts)
        n, cand_prog, _how = verify_equality(p, trial, need, prog,
                                             bank_len)
        if n is not None and n < joint_len:
            joint_len, joint_prog = n, cand_prog
            cur = trial
            groups_applied += 1
            applied += chosen
    note += f" groups={groups_applied}"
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
    out.write(json.dumps({"id": pid, "n": n, "src": "d26_roundb",
                          "program": best}) + "\n")
    out.flush()
    print(f"{idx + 1}/1000 {pid} in={len(prog)} best={n} "
          f"saved={len(prog) - n} {note} {time.time() - t0:.1f}s",
          flush=True)
print(f"d26_roundb pass done: in={total_in} out={total_out} "
      f"saved={total_in - total_out}")
