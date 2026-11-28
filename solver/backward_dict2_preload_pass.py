#!/usr/bin/env python3
"""Batch backward-dictionary v2 + PRELOAD construction pass over
a programs JSONL (Drawer 2, test D2-2).

D2-2 verdict (ref/prototype-rework-queue.md): the preloaded power
dictionary (2^k, 3^k, 5^k, 2^a*3^b at true derivation cost) beat
the standard constructor on length AND wall time on the slice,
with honest regressions on some puzzles — so it joins the
portfolio as an ADDITIONAL producer alongside backward_dict2,
never a replacement (the merge makes running both safe).

Identical CLI shape and resumability to backward_dict2_pass.py:
for each puzzle in [start, end), run
backward_dict2_preload.build_backward2_preload from scratch
(starts only, puzzle data from ../data/puzzles.csv) and keep the
best VALID program found (never worse than the incumbent).
Records are (id, n, src, program) with
src="backward_dict2_preload", so merge_shards.py consumes the
output unchanged. Resumable by id. Per-puzzle exceptions are
caught and recorded as the incumbent so one bad puzzle never
kills a fleet block.

Usage: backward_dict2_preload_pass.py [in.jsonl] [out.jsonl] [start] [end] [secs] [seed_base]
(seed_base is accepted for CLI compatibility; the constructor is
deterministic and does not use it.)
"""

import csv
import json
import sys
import time

sys.path.insert(0, ".")
from backward_dict2_preload import build_backward2_preload  # noqa: E402
from validator import replay  # noqa: E402

in_path = sys.argv[1] if len(sys.argv) > 1 else "../submissions/programs_best_dce.jsonl"
out_path = sys.argv[2] if len(sys.argv) > 2 else "../submissions/programs_backward_dict2_preload.jsonl"
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 90.0
seed_base = int(sys.argv[6]) if len(sys.argv) > 6 else 51500000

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
    print(f"backward_dict2_preload pass: input file not found: "
          f"{in_path}", file=sys.stderr)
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
        cand = build_backward2_preload(p, max_len=best_n, seconds=secs)
        if cand is not None and len(cand) < best_n:
            best, best_n = cand, len(cand)
    except Exception as e:  # one puzzle must never kill the pass
        note = f"exception: {type(e).__name__}: {e}"
    ok, _, n = replay(p, best)
    if not ok or n > len(prog):
        best, n = prog, len(prog)
    total_in += len(prog)
    total_out += n
    out.write(json.dumps({"id": pid, "n": n,
                          "src": "backward_dict2_preload",
                          "program": best}) + "\n")
    out.flush()
    print(f"{idx + 1}/1000 {pid} in={len(prog)} best={n} "
          f"saved={len(prog) - n} {note} {time.time() - t0:.1f}s",
          flush=True)
print(f"backward_dict2_preload pass done: in={total_in} "
      f"out={total_out} saved={total_in - total_out}")
