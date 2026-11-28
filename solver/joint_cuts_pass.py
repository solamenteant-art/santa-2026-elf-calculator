#!/usr/bin/env python3
"""Batch joint-helper-cuts pass over a programs JSONL
(prototype #8). Identical CLI shape and resumability to
lns_cone_pass.py: for each puzzle in [start, end), run
joint_cuts.joint_cuts on the incumbent program and keep the best
VALID program found (never worse than the incumbent). Records
are (id, n, src, program) with src="joint_cuts", so
merge_shards.py consumes the output unchanged. Resumable by id.
Per-puzzle diagnostics (attempts/accepts split by pair vs
triple, co-occurrence stats) are printed per puzzle for the
prototype record.

Usage: joint_cuts_pass.py [in.jsonl] [out.jsonl] [start] [end] [secs] [seed_base]
"""

import csv
import json
import sys
import time

sys.path.insert(0, ".")
from joint_cuts import joint_cuts  # noqa: E402
from validator import replay  # noqa: E402

in_path = sys.argv[1] if len(sys.argv) > 1 else "../submissions/programs_best_dce.jsonl"
out_path = sys.argv[2] if len(sys.argv) > 2 else "../submissions/programs_jointcuts_slice.jsonl"
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 60.0
seed_base = int(sys.argv[6]) if len(sys.argv) > 6 else 22500000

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
    cand, stats = joint_cuts(p, prog, seconds=secs,
                             seed=seed_base + idx)
    if cand is not None and len(cand) < best_n:
        best, best_n = cand, len(cand)
    ok, _, n = replay(p, best)
    if not ok or n > len(prog):
        best, n = prog, len(prog)
    total_in += len(prog)
    total_out += n
    rec = {"id": pid, "n": n, "src": "joint_cuts", "program": best,
           "stats": {k: stats[k] for k in (
               "att_pair", "att_triple", "acc_pair", "acc_triple",
               "att_shared", "acc_shared", "best_kind",
               "dag0", "dag_final")}}
    out.write(json.dumps(rec) + "\n")
    out.flush()
    print(f"{idx + 1}/1000 {pid} in={len(prog)} best={n} "
          f"saved={len(prog) - n} kind={stats['best_kind']} "
          f"attP={stats['att_pair']} attT={stats['att_triple']} "
          f"accP={stats['acc_pair']} accT={stats['acc_triple']} "
          f"dag={stats['dag0']}->{stats['dag_final']} "
          f"{time.time() - t0:.1f}s", flush=True)
print(f"joint_cuts pass done: in={total_in} out={total_out} "
      f"saved={total_in - total_out}")
