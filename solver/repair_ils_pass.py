#!/usr/bin/env python3
"""Batch plateau-walking ILS repair over a programs JSONL.

Identical CLI shape and resumability to repair_sa_pass.py: for each
puzzle in [start, end), run repair_ils.repair_program_ils on the
incumbent with a per-puzzle seconds budget, replay-validate, and
append (id, n, src, program, stats) with the best valid program
found (never worse than the incumbent). Records carry src=
"repair_ils" so merge_shards.py consumes the output unchanged; the
extra "stats" field carries the acceptance/ancestry accounting and
is ignored by the merge. Resumable by id.
Usage: repair_ils_pass.py [in.jsonl] [out.jsonl] [start] [end] [secs] [seed_base]
"""

import csv
import json
import sys
import time

sys.path.insert(0, ".")
from repair_ils import repair_program_ils  # noqa: E402
from validator import replay  # noqa: E402

in_path = sys.argv[1] if len(sys.argv) > 1 else "../submissions/programs_best_dce.jsonl"
out_path = sys.argv[2] if len(sys.argv) > 2 else "../submissions/programs_ils_slice.jsonl"
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 20.0
seed_base = int(sys.argv[6]) if len(sys.argv) > 6 else 21500000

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

incumbent = {}
for line in open(in_path):
    r = json.loads(line)
    incumbent[r["id"]] = r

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
    t0 = time.time()
    best, stats = repair_program_ils(p, prog, seconds=secs,
                                     seed=seed_base + idx)
    ok, _, n = replay(p, best)
    if not ok or n > len(prog):
        best, n = prog, len(prog)
    total_in += len(prog)
    total_out += n
    out.write(json.dumps({"id": pid, "n": n, "src": "repair_ils",
                          "program": best, "stats": stats}) + "\n")
    out.flush()
    print(f"{idx + 1}/1000 {pid} in={len(prog)} best={n} "
          f"saved={len(prog) - n} {time.time() - t0:.1f}s "
          f"plat={stats['plateau_accepted']}/{stats['plateau_offered']} "
          f"kicks={stats['kicks_accepted']}/{stats['kicks_fired']} "
          f"impP={stats['imp_plateau_ancestry']}", flush=True)
print(f"ils pass done: in={total_in} out={total_out} "
      f"saved={total_in - total_out}")
