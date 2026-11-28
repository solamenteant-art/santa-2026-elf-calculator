#!/usr/bin/env python3
"""Batch LNS + DAG cone-kick pass over a programs JSONL (R4).

R4 verdict (ref/prototype-rework-queue.md): cone kicks earn a
CONDITIONAL seat as a PAIRED variant of lns_cone — run alongside
plain LNS, merge takes the per-puzzle minimum (never-negative),
NOT a replacement. This wrapper is lns_cone_pass.py with the
search swapped for lns_kick.lns_kick_repair: identical CLI shape,
record format and resumability. Records are (id, n, src, program)
with src="lns_kick", so merge_shards.py consumes the output
unchanged. The best program kept is never worse than the
incumbent. Per-puzzle exceptions are caught and recorded as the
incumbent so one bad puzzle never kills a fleet block.

Usage: lns_kick_pass.py [in.jsonl] [out.jsonl] [start] [end] [secs] [seed_base]
"""

import csv
import json
import sys
import time

sys.path.insert(0, ".")
from lns_kick import lns_kick_repair  # noqa: E402
from validator import replay  # noqa: E402

in_path = sys.argv[1] if len(sys.argv) > 1 else "../submissions/programs_best_dce.jsonl"
out_path = sys.argv[2] if len(sys.argv) > 2 else "../submissions/programs_lns_kick.jsonl"
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 60.0
seed_base = int(sys.argv[6]) if len(sys.argv) > 6 else 41500000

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
    print(f"lns_kick pass: input file not found: {in_path}",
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
        cand, stats = lns_kick_repair(p, prog, seconds=secs,
                                      seed=seed_base + idx)
        if cand is not None and len(cand) < best_n:
            best, best_n = cand, len(cand)
        note = (f"dag={stats['dag0']}->{stats['dag_final']} "
                f"att={stats['attempts']} acc={stats['accepted']} "
                f"kicks={stats['kicks_accepted']}/"
                f"{stats['kicks_attempted']} "
                f"stalls={stats['stalls']} rev={stats['reverts']}")
    except Exception as e:  # one puzzle must never kill the pass
        note = f"exception: {type(e).__name__}: {e}"
    ok, _, n = replay(p, best)
    if not ok or n > len(prog):
        best, n = prog, len(prog)
    total_in += len(prog)
    total_out += n
    out.write(json.dumps({"id": pid, "n": n, "src": "lns_kick",
                          "program": best}) + "\n")
    out.flush()
    print(f"{idx + 1}/1000 {pid} in={len(prog)} best={n} "
          f"saved={len(prog) - n} {note} {time.time() - t0:.1f}s",
          flush=True)
print(f"lns_kick pass done: in={total_in} out={total_out} "
      f"saved={total_in - total_out}")
