#!/usr/bin/env python3
"""Batch #9R Arm B pass over a programs JSONL (fleet wrapper).

#9R (ref/prototype9r-slicetest.md, WIN — the largest prototype win
of the campaign) anneals the incumbent's value DAG under the TRUE
EMITTED LENGTH objective (emitter2/dyn, rebuilds charged) instead
of node count. This wrapper seats that machinery in the fleet
rotation with the standard pass shape: identical CLI, record
format and resumability to repair_sa_pass.py / lns_cone_pass.py.
Records are (id, n, src, program) with src="rework9r", so
merge_shards.py consumes the output unchanged. The best program
kept is never worse than the incumbent.

Per-puzzle fault tolerance: any exception inside arm_b for one
puzzle is caught, the incumbent is recorded for that puzzle, and
the pass continues — one bad puzzle never kills a fleet block.
Resumable by id: ids already in the out file are skipped.

Usage (from solver/):
  rework9r_pass.py [in.jsonl] [out.jsonl] [start] [end]
                   [secs_per_puzzle] [seed_base]
secs_per_puzzle defaults to 150 (the slice ran at 300; the fleet
default halves it — Antonio's "apply everything" seating choice,
recorded in ref/fleet-wrappers-build.md).
"""

import csv
import json
import random
import sys
import time

sys.path.insert(0, ".")
sys.setrecursionlimit(1000000)
from rework9r import arm_b  # noqa: E402
from validator import replay  # noqa: E402

in_path = sys.argv[1] if len(sys.argv) > 1 else "../submissions/programs_best_dce.jsonl"
out_path = sys.argv[2] if len(sys.argv) > 2 else "../submissions/programs_rework9r.jsonl"
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 150.0
seed_base = int(sys.argv[6]) if len(sys.argv) > 6 else 31500000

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
    print(f"rework9r pass: input file not found: {in_path}",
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
        cand_n, cand_prog, stats = arm_b(
            p, prog, secs, random.Random(seed_base + idx))
        if cand_prog is not None and cand_n is not None \
                and cand_n < best_n:
            best, best_n = cand_prog, cand_n
        note = (f"iters={stats.get('iters')} "
                f"acc={stats.get('accepted')}")
        if "error" in stats:
            note = f"arm_b: {stats['error']}"
    except Exception as e:  # one puzzle must never kill the pass
        note = f"exception: {type(e).__name__}: {e}"
    ok, _, n = replay(p, best)
    if not ok or n > len(prog):
        best, n = prog, len(prog)
    total_in += len(prog)
    total_out += n
    out.write(json.dumps({"id": pid, "n": n, "src": "rework9r",
                          "program": best}) + "\n")
    out.flush()
    print(f"{idx + 1}/1000 {pid} in={len(prog)} best={n} "
          f"saved={len(prog) - n} {note} {time.time() - t0:.1f}s",
          flush=True)
print(f"rework9r pass done: in={total_in} out={total_out} "
      f"saved={total_in - total_out}")
