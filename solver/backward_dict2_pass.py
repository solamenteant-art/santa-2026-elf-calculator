#!/usr/bin/env python3
"""Batch backward-dictionary v2 construction pass over a programs
JSONL. Identical CLI shape and resumability to backward_dict_pass.py:
for each puzzle in [start, end), run backward_dict2.build_backward2
from scratch (starts only) and keep the best VALID program found
(never worse than the incumbent). Records are (id, n, src, program)
with src="backward_dict2", so merge_shards.py consumes the output
unchanged. Resumable by id.
Usage: backward_dict2_pass.py [in.jsonl] [out.jsonl] [start] [end] [secs] [seed_base]
(seed_base is accepted for CLI compatibility; the constructor is
deterministic and does not use it.)
"""

import csv
import json
import sys
import time

sys.path.insert(0, ".")
from backward_dict2 import build_backward2  # noqa: E402
from validator import replay  # noqa: E402

in_path = sys.argv[1] if len(sys.argv) > 1 else "../submissions/programs_best_dce.jsonl"
out_path = sys.argv[2] if len(sys.argv) > 2 else "../submissions/programs_backward_dict2.jsonl"
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 90.0
seed_base = int(sys.argv[6]) if len(sys.argv) > 6 else 14500000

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
    cand = build_backward2(p, max_len=best_n, seconds=secs)
    if cand is not None and len(cand) < best_n:
        best, best_n = cand, len(cand)
    ok, _, n = replay(p, best)
    if not ok or n > len(prog):
        best, n = prog, len(prog)
    total_in += len(prog)
    total_out += n
    out.write(json.dumps({"id": pid, "n": n, "src": "backward_dict2",
                          "program": best}) + "\n")
    out.flush()
    print(f"{idx + 1}/1000 {pid} in={len(prog)} best={n} "
          f"saved={len(prog) - n} {time.time() - t0:.1f}s", flush=True)
print(f"backward_dict2 pass done: in={total_in} out={total_out} "
      f"saved={total_in - total_out}")
