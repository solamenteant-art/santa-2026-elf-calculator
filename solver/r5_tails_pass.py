#!/usr/bin/env python3
"""Batch R5 exact-tail finisher pass over a programs JSONL.

R5 verdict (ref/prototype-rework-queue.md): exact B&B tails earn
a FINISHER / VERIFIER seat — run slack <= 2 cuts as a near-free
post-pass on constructions and #9R output. THE SLACK LAW measured
on the slice: decidability is governed by slack (k - R, tail
length minus remaining targets), not registers — slack <= 2:
10/10 decided (slack <= 1 closes at the root bound); slack 3:
1/9; slack >= 4: 0/55. So this pass searches ONLY cuts with
slack <= 2 and tail length k <= 12, cheapest first (ascending
slack, then k — the r5_exact_tails selection order), reusing
r5_exact_tails.candidate_cuts / run_cut unchanged (imported
read-only; that module is not modified). A win is a composed
prefix + exact tail that replay-validates strictly shorter than
the incumbent; run_cut only returns such a program as class "a".

Puzzles with no slack <= 2, k <= 12 cut are skipped fast (the
cut census is arithmetic on the incumbent — no search runs).
Identical CLI shape, record format and resumability to the other
fleet passes: records are (id, n, src, program) with
src="r5_tails" (the incumbent itself when no shorter tail was
found), so merge_shards.py consumes the output unchanged.
Per-puzzle exceptions are caught and recorded as the incumbent
so one bad puzzle never kills a fleet block.

Usage: r5_tails_pass.py [in.jsonl] [out.jsonl] [start] [end] [secs] [seed_base]
secs is the PER-CUT search budget (default 120, R5's filed cap);
at most MAX_CUTS cuts are searched per puzzle, so the worst-case
per-puzzle cost is MAX_CUTS * secs. seed_base is accepted for CLI
compatibility; the exact search is deterministic.
"""

import csv
import json
import sys
import time

sys.path.insert(0, ".")
from r5_exact_tails import candidate_cuts, run_cut  # noqa: E402
from validator import replay  # noqa: E402

MAX_SLACK = 2    # the slack law: only slack <= 2 decides reliably
MAX_K = 12       # filed slice design: cuts at bank_length - k, k <= 12
MAX_CUTS = 3     # searched cuts per puzzle, cheapest first

in_path = sys.argv[1] if len(sys.argv) > 1 else "../submissions/programs_best_dce.jsonl"
out_path = sys.argv[2] if len(sys.argv) > 2 else "../submissions/programs_r5_tails.jsonl"
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 120.0
seed_base = int(sys.argv[6]) if len(sys.argv) > 6 else 61500000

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
    print(f"r5_tails pass: input file not found: {in_path}",
          file=sys.stderr)
    sys.exit(2)

done = set()
try:
    for line in open(out_path):
        done.add(json.loads(line)["id"])
except FileNotFoundError:
    pass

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
        cuts = candidate_cuts(p, prog)
        eligible = sorted(
            (c for c in cuts.values()
             if c["slack"] <= MAX_SLACK and c["k"] <= MAX_K),
            key=lambda c: (c["slack"], c["k"]))
        searched = 0
        verdicts = []
        for c in eligible[:MAX_CUTS]:
            if len(best) < len(prog):
                break  # already improved; finisher stops at a win
            r = run_cut(p, best, c, secs)
            searched += 1
            verdicts.append(f"k{c['k']}/s{c['slack']}:{r['class']}")
            if r.get("class") == "a" and r.get("program") \
                    and len(r["program"]) < best_n:
                best, best_n = r["program"], len(r["program"])
        note = (f"cuts={len(cuts)} eligible={len(eligible)} "
                f"searched={searched} {' '.join(verdicts)}")
    except Exception as e:  # one puzzle must never kill the pass
        note = f"exception: {type(e).__name__}: {e}"
    ok, _, n = replay(p, best)
    if not ok or n > len(prog):
        best, n = prog, len(prog)
    total_in += len(prog)
    total_out += n
    out.write(json.dumps({"id": pid, "n": n, "src": "r5_tails",
                          "program": best}) + "\n")
    out.flush()
    print(f"{idx + 1}/1000 {pid} in={len(prog)} best={n} "
          f"saved={len(prog) - n} {note} {time.time() - t0:.1f}s",
          flush=True)
print(f"r5_tails pass done: in={total_in} out={total_out} "
      f"saved={total_in - total_out}")
