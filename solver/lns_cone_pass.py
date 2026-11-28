#!/usr/bin/env python3
"""Batch LNS cone-repair pass over a programs JSONL (prototype #4).

Identical CLI shape and resumability to backward_dict_pass.py: for
each puzzle in [start, end), run lns_cone.lns_repair on the
incumbent program and keep the best VALID program found (never
worse than the incumbent). Records are (id, n, src, program) with
src="lns_cone", so merge_shards.py consumes the output unchanged.
Resumable by id. Per-puzzle diagnostics (DAG sizes, attempts,
accepted moves, peak liveness) are printed per puzzle for the
prototype record.

Usage: lns_cone_pass.py [in.jsonl] [out.jsonl] [start] [end] [secs] [seed_base]
"""

import csv
import json
import sys
import time

sys.path.insert(0, ".")
from lns_cone import lns_repair  # noqa: E402
from validator import replay  # noqa: E402

in_path = sys.argv[1] if len(sys.argv) > 1 else "../submissions/programs_best_dce.jsonl"
out_path = sys.argv[2] if len(sys.argv) > 2 else "../submissions/programs_lns_slice.jsonl"
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 60.0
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
    best, best_n = prog, len(prog)
    t0 = time.time()
    cand, stats = lns_repair(p, prog, seconds=secs,
                             seed=seed_base + idx)
    if cand is not None and len(cand) < best_n:
        best, best_n = cand, len(cand)
    ok, _, n = replay(p, best)
    if not ok or n > len(prog):
        best, n = prog, len(prog)
    total_in += len(prog)
    total_out += n
    out.write(json.dumps({"id": pid, "n": n, "src": "lns_cone",
                          "program": best}) + "\n")
    out.flush()
    print(f"{idx + 1}/1000 {pid} in={len(prog)} best={n} "
          f"saved={len(prog) - n} dag={stats['dag0']}->{stats['dag_final']} "
          f"att={stats['attempts']} acc={stats['accepted']} "
          f"peak={stats['peak0']}->{stats['peak_best']} "
          f"{time.time() - t0:.1f}s", flush=True)
print(f"lns_cone pass done: in={total_in} out={total_out} "
      f"saved={total_in - total_out}")
