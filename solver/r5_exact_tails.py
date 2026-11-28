#!/usr/bin/env python3
"""R5 — EXACT endgame tails (rework of prototype #10's measured negative).

Queue source: ref/prototype-rework-queue.md R5. #10 showed full-program
exact IDA* is hopeless (decidable envelope ~depth 12 vs bank programs of
30-370 steps). R5 applies the same exact search ONLY to endgame tails:
cut the incumbent near the end, snapshot the register state, and search
for the provably shortest completion of the remaining targets.

Method
------
- Cut points per puzzle: target-based cuts (cut just after the
  (m-R)-th target production, R = 1..4) and length-based cuts (last
  k instructions, k in {6, 10, 14}), deduplicated. Up to 5 cuts are
  searched per puzzle, cheapest first (trivial k<=2 cuts always run;
  the rest by ascending slack = k - R, then ascending k). Cuts with
  k > 16 are analysed but not searched (outside the exact envelope).
- Tail sub-problem: starts = distinct values in registers at the cut
  (in register order), targets = targets never produced during the
  prefix (validator semantics), same value_limit. Solved with
  exact_bb._Search (imported read-only; exact_bb.py is NOT modified)
  at budget = incumbent tail length k, i.e. searching for length < k.
- Soundness of the certificate: the value-set model is a SUPERSET of
  real-machine tails (any real tail maps to a value-set path no longer
  than itself: drop recompute steps; operands of each first production
  were produced earlier and stay in the set). So if the IDA* exhausts
  every depth < k, NO real tail shorter than k exists from this cut
  state, whatever the register pressure. Register limits constrain
  only the EMISSION of a found path, never the negative certificate.
  (This is why R5 does not apply exact_search's fresh-register refusal
  to the search itself.)
- Emission of a found path: exact liveness allocation on the real
  register file at the cut. A register may be clobbered once its value
  is dead (never used again as an operand in the remaining path; cut
  values need no other preservation — remaining targets are by
  construction absent from the cut state, and already-produced targets
  already count). For straight-line code this greedy dead-value
  allocation succeeds iff the path's peak live count fits 48
  registers. The COMPOSED program (incumbent prefix + emitted tail)
  is then replay-validated on the original puzzle; only a valid,
  strictly shorter composed program counts as a win.
- Verdict classes per cut: (a) improved — a shorter tail was found,
  emitted and replay-validated; (b) proven optimal at this cut — the
  search exhausted depths < k (status certified, or certified_lb >= k);
  (c) undecided within budget — timeout (partial certified_lb kept),
  or a value-set path was found but not register-emittable.

Durability: every cut result is appended (and flushed) to
scratch_r5/results.jsonl as it completes; re-running the driver skips
(puzzle, cut) pairs already recorded. Winners are rewritten to
submissions/prototype_r5_slice.jsonl after every puzzle from the
recorded wins. The bank file is read at driver start (lengths recorded
per puzzle) and NEVER written.
"""

import csv
import json
import os
import sys
import time

BASE = "/home/hatch/workspace/kaggle-santa-2026"
sys.path.insert(0, f"{BASE}/solver")

from validator import replay, load_puzzles  # noqa: E402
from exact_bb import _Search  # noqa: E402  (read-only use; module untouched)

SCRATCH = f"{BASE}/scratch_r5"
RESULTS_PATH = f"{SCRATCH}/results.jsonl"
WINNERS_PATH = f"{BASE}/submissions/prototype_r5_slice.jsonl"

PER_CUT_BUDGET = 120.0      # seconds per cut search (matches #10's cap)
PER_PUZZLE_CAP = 480.0      # seconds of searching per puzzle
GLOBAL_CAP = 7800.0         # stop starting new cuts after ~2h10m
MAX_TAIL = 16               # cuts with k above this are analysed only
MAX_SEARCHED_CUTS = 5       # per puzzle, trivial cuts included
LENGTH_CUTS = (6, 10, 14)
TARGET_CUTS = (1, 2, 3, 4)


def simulate_prefix(puzzle, program, cut):
    """Register state + produced set after the first `cut` instructions.
    (Same pattern as drawer2_d21_test.simulate_prefix.)"""
    regs = [None] * 48
    for i, v in enumerate(puzzle["starts"]):
        regs[i] = v
    produced = set(puzzle["starts"])
    for ins in program[:cut]:
        op, a, b, dest = ins
        va, vb = regs[a], regs[b]
        if op == "+":
            r = va + vb
        elif op == "-":
            r = va - vb
        elif op == "*":
            r = va * vb
        else:
            r = va // vb
        regs[dest] = r
        produced.add(r)
    return regs, produced


def production_steps(puzzle, program):
    """First-production step (1-based) for each target not in starts."""
    tset = set(puzzle["targets"])
    produced = set(puzzle["starts"])
    first = {}
    regs = [None] * 48
    for i, v in enumerate(puzzle["starts"]):
        regs[i] = v
    for pc, (op, a, b, dest) in enumerate(program):
        va, vb = regs[a], regs[b]
        if op == "+":
            r = va + vb
        elif op == "-":
            r = va - vb
        elif op == "*":
            r = va * vb
        else:
            r = va // vb
        regs[dest] = r
        if r in tset and r not in produced:
            first[r] = pc + 1
        produced.add(r)
    return first


def candidate_cuts(puzzle, program):
    """All candidate cuts with their (k, R, slack, D) shape, deduped."""
    L = len(program)
    first = production_steps(puzzle, program)
    prod_steps = sorted(first.values())
    m = len(prod_steps)
    cuts = {}

    def add(cut, kind):
        if cut < 1 or cut >= L:
            return
        regs, produced = simulate_prefix(puzzle, program, cut)
        remaining = [t for t in puzzle["targets"] if t not in produced]
        starts = []
        seen = set()
        for v in regs:
            if v is not None and v not in seen:
                seen.add(v)
                starts.append(v)
        k = L - cut
        cuts[cut] = {"cut": cut, "kind": kind, "k": k,
                     "R": len(remaining), "slack": k - len(remaining),
                     "D": len(starts), "remaining": remaining,
                     "starts": starts, "regs": regs}

    for R in TARGET_CUTS:
        if m - R < 0:
            continue
        cut = prod_steps[m - R - 1] if m - R >= 1 else 0
        add(cut, f"R{R}")
    for k in LENGTH_CUTS:
        add(L - k, f"k{k}")
    return cuts


def select_cuts(cuts):
    """Split candidates into (to_search, analysed_only), cheapest first."""
    ordered = sorted(cuts.values(), key=lambda c: (c["slack"], c["k"]))
    search, rest = [], []
    for c in ordered:
        if c["k"] > MAX_TAIL:
            rest.append((c, f"not-searched: k={c['k']} > {MAX_TAIL} envelope"))
        elif len(search) < MAX_SEARCHED_CUTS:
            search.append(c)
        else:
            rest.append((c, "not-searched: cut budget"))
    return search, rest


def emit_tail(cut_regs, path):
    """Liveness-allocate a value-level path onto the real register file.

    cut_regs: register contents at the cut (values or None).
    path: list of (op, x, y, r) value steps from exact_bb._Search.
    Returns a register program (list of [op, a, b, dest]) or None if the
    path's peak live count exceeds 48 registers."""
    reg_of = {}
    free = []
    for i, v in enumerate(cut_regs):
        if v is None or v in reg_of:
            free.append(i)
        else:
            reg_of[v] = i
    # last step index at which each value is used as an operand
    last_use = {}
    for i, (_op, x, y, _r) in enumerate(path):
        last_use[x] = i
        last_use[y] = i
    for v in reg_of:
        last_use.setdefault(v, -1)  # cut value never used: dead at once
    prog = []
    for i, (op, x, y, r) in enumerate(path):
        if x not in reg_of or y not in reg_of:
            return None
        ra, rb = reg_of[x], reg_of[y]
        # choose a destination register whose current value is dead:
        # free registers first, then registers holding values whose
        # last use is <= i (operands of this very step included: they
        # are read before dest is written).
        dest = None
        if free:
            dest = free.pop()
        else:
            for v, rv in list(reg_of.items()):
                if last_use.get(v, -1) <= i:
                    dest = rv
                    del reg_of[v]
                    break
        if dest is None:
            return None
        # if dest currently holds x or y (dying at this step), their
        # register mapping is consumed by this instruction.
        for v in (x, y):
            if reg_of.get(v) == dest:
                del reg_of[v]
        prog.append([op, ra, rb, dest])
        reg_of[r] = dest
        last_use.setdefault(r, i)
    return prog


def run_cut(puzzle, bank_prog, c, budget):
    """Run one cut. Returns a result dict (may carry a winning program)."""
    L = len(bank_prog)
    cut, k = c["cut"], c["k"]
    res = {"cut": cut, "kind": c["kind"], "k": k, "R": c["R"],
           "slack": c["slack"], "D": c["D"], "bank_len": L,
           "tail_incumbent": k, "tail_exact": None, "certified_lb": None,
           "nodes": None, "seconds": 0.0, "class": None, "status": "",
           "composed_len": None, "note": ""}
    prefix = bank_prog[:cut]
    if not c["remaining"]:
        # prefix alone produces every target: dead suffix in incumbent
        ok, errs, n = replay(puzzle, prefix)
        res.update(seconds=0.0, status="prefix-complete" if ok else "prefix-invalid",
                   tail_exact=0 if ok else None,
                   composed_len=n if ok else None,
                   **{"class": "a" if ok and n < L else "c"},
                   note="prefix alone valid; incumbent suffix is dead" if ok
                   else f"prefix replay failed: {errs[:1]}")
        if ok:
            res["program"] = prefix
        return res
    sub = {"starts": c["starts"], "targets": c["remaining"],
           "value_limit": puzzle["value_limit"], "registers": 48}
    t0 = time.monotonic()
    try:
        s = _Search(sub, k, t0 + budget)
        out = s.run()
    except Exception as e:  # search blew up: record, don't crash the run
        res.update(seconds=time.monotonic() - t0,
                   status=f"search-exception: {type(e).__name__}: {e}",
                   **{"class": "c"})
        return res
    res["seconds"] = time.monotonic() - t0
    res["nodes"] = out["nodes"]
    res["certified_lb"] = out["completed_depth"] + 1
    res["status"] = out["status"]
    if out["status"] == "found":
        path = out["path"]
        res["tail_exact"] = len(path)
        tail_prog = emit_tail(c["regs"], path)
        if tail_prog is None:
            res.update(**{"class": "c"},
                       note="value-set path found but not register-emittable "
                            "from this cut (peak live > 48)")
            return res
        composed = prefix + tail_prog
        ok, errs, n = replay(puzzle, composed)
        if ok and n < L:
            res.update(composed_len=n, **{"class": "a"}, program=composed)
        elif ok:
            res.update(composed_len=n, **{"class": "c"},
                       note="composed valid but not shorter (unexpected)")
        else:
            res.update(**{"class": "c"},
                       note=f"composed replay failed: {errs[:1]}")
        return res
    if out["status"] == "certified" or res["certified_lb"] >= k:
        res.update(**{"class": "b"}, tail_exact=k,
                   note="no tail shorter than the incumbent's exists "
                        "from this cut state (value-set exhaustion)")
        return res
    # timeout (or partial): undecided, partial lower bound kept
    res.update(**{"class": "c"},
               note=f"undecided; certified tail lower bound "
                    f"{res['certified_lb']} of {k}")
    return res


def load_done():
    done = {}
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    done[(r["id"], r["cut"])] = r
    return done


def write_winners(done, bank_lens):
    wins = {}
    for r in done.values():
        if r.get("class") == "a" and r.get("program"):
            pid = r["id"]
            cur = wins.get(pid)
            if cur is None or r["composed_len"] < cur["composed_len"]:
                wins[pid] = r
    with open(WINNERS_PATH, "w") as f:
        for pid in sorted(wins):
            f.write(json.dumps({"id": pid,
                                "program": wins[pid]["program"]}) + "\n")
    return wins


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    puzzles = load_puzzles(f"{BASE}/data/puzzles.csv")
    order = []
    with open(f"{BASE}/data/puzzles.csv") as f:
        for row in csv.DictReader(f):
            order.append(row["id"])
    bank = {}
    with open(f"{BASE}/submissions/programs_best_dce.jsonl") as f:
        for line in f:
            r = json.loads(line)
            bank[r["id"]] = r["program"]
    bank_total = sum(len(p) for p in bank.values())
    print(f"bank at driver start: total={bank_total} puzzles={len(bank)}",
          flush=True)

    done = load_done()
    t_start = time.monotonic()
    with open(RESULTS_PATH, "a") as rf:
        for idx in range(24):
            pid = order[idx]
            if only and pid != only:
                continue
            puzzle = puzzles[pid]
            prog = bank[pid]
            cuts = candidate_cuts(puzzle, prog)
            search, rest = select_cuts(cuts)
            for c, why in rest:
                key = (pid, c["cut"])
                if key in done:
                    continue
                rec = {"id": pid, "idx": idx, "cut": c["cut"],
                       "kind": c["kind"], "k": c["k"], "R": c["R"],
                       "slack": c["slack"], "D": c["D"],
                       "bank_len": len(prog), "tail_incumbent": c["k"],
                       "tail_exact": None, "certified_lb": None,
                       "nodes": None, "seconds": 0.0, "class": "skip",
                       "status": why, "composed_len": None, "note": why}
                rf.write(json.dumps(rec) + "\n")
                rf.flush()
                done[key] = rec
            spent = 0.0
            for c in search:
                key = (pid, c["cut"])
                if key in done:
                    spent += done[key].get("seconds") or 0.0
                    continue
                if spent >= PER_PUZZLE_CAP:
                    rec = {"id": pid, "idx": idx, "cut": c["cut"],
                           "kind": c["kind"], "k": c["k"], "R": c["R"],
                           "slack": c["slack"], "D": c["D"],
                           "bank_len": len(prog), "tail_incumbent": c["k"],
                           "tail_exact": None, "certified_lb": None,
                           "nodes": None, "seconds": 0.0, "class": "skip",
                           "status": "not-run: per-puzzle cap",
                           "composed_len": None,
                           "note": "not-run: per-puzzle cap"}
                    rf.write(json.dumps(rec) + "\n")
                    rf.flush()
                    done[key] = rec
                    continue
                if time.monotonic() - t_start > GLOBAL_CAP:
                    print("GLOBAL CAP reached; stopping (resumable)",
                          flush=True)
                    write_winners(done, bank)
                    return
                budget = min(PER_CUT_BUDGET, PER_PUZZLE_CAP - spent)
                print(f"START {pid} cut={c['cut']} k={c['k']} R={c['R']} "
                      f"slack={c['slack']} D={c['D']} budget={budget:.0f}s",
                      flush=True)
                r = run_cut(puzzle, prog, c, budget)
                r["id"] = pid
                r["idx"] = idx
                spent += r["seconds"]
                rf.write(json.dumps(r) + "\n")
                rf.flush()
                done[key] = r
                print(f"{pid} cut={c['cut']}: class={r['class']} "
                      f"status={r['status']} tail_exact={r['tail_exact']} "
                      f"lb={r['certified_lb']} nodes={r['nodes']} "
                      f"{r['seconds']:.1f}s {r['note']}", flush=True)
            wins = write_winners(done, bank)
            print(f"after {pid}: winners={len(wins)} "
                  f"saved={sum(len(bank[p]) - len(w["program"]) for p, w in wins.items())}",
                  flush=True)
    wins = write_winners(done, bank)
    total = time.monotonic() - t_start
    print(f"DONE total={total:.1f}s winners={len(wins)} "
          f"saved={sum(len(bank[p]) - len(w["program"]) for p, w in wins.items())}",
          flush=True)


if __name__ == "__main__":
    main()
