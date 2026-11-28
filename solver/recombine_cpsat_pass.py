#!/usr/bin/env python3
"""Batch CP-SAT recombination pass (prototype #3).

Identical CLI shape and resumability to backward_dict_pass.py: for
each puzzle in [start, end), gather the diverse variant programs for
that puzzle from the variant files below, run recombine_cpsat.
recombine with the bank program as solver hint, and keep the best
VALID program found (never worse than the bank incumbent). Records
are (id, n, src, program); a record carries src="cpsat_recombine"
only when the recombined program is the one kept — an unbeaten
incumbent is written through unchanged — so merge_shards.py consumes
the output unchanged. Resumable by id.

Usage: recombine_cpsat_pass.py [out.jsonl] [start] [end] [secs]
Variant files are fixed (bank first = incumbent + hint):
  ../submissions/programs_best_dce.jsonl      (bank)
  ../submissions/programs_backward_dict.jsonl
  ../submissions/programs_panel2_oracle.jsonl
  ../submissions/programs_sa1_vm.jsonl        (partial coverage)
"""

import csv
import json
import sys
import time

sys.path.insert(0, ".")
from recombine_cpsat import recombine  # noqa: E402
from validator import replay  # noqa: E402

VARIANT_PATHS = [
    "../submissions/programs_best_dce.jsonl",
    "../submissions/programs_backward_dict.jsonl",
    "../submissions/programs_panel2_oracle.jsonl",
    "../submissions/programs_sa1_vm.jsonl",
]

out_path = sys.argv[1] if len(sys.argv) > 1 else "../submissions/programs_cpsat_slice.jsonl"
start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
end = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
secs = float(sys.argv[4]) if len(sys.argv) > 4 else 30.0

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

variants = []
for path in VARIANT_PATHS:
    d = {}
    try:
        for line in open(path):
            line = line.strip()
            if line:
                r = json.loads(line)
                d[r["id"]] = r["program"]
    except FileNotFoundError:
        print(f"WARN variant file missing: {path}", flush=True)
    variants.append(d)
bank = variants[0]

done = set()
try:
    for line in open(out_path):
        done.add(json.loads(line)["id"])
except FileNotFoundError:
    pass

out = open(out_path, "a")
total_in = total_out = 0
for idx, pid in enumerate(order):
    if idx < start or idx >= end or pid in done or pid not in bank:
        continue
    p = puzzles[pid]
    prog = bank[pid]
    best, best_n, src = prog, len(prog), None
    t0 = time.time()
    progs = [d[pid] for d in variants if pid in d]
    cand, info = recombine(p, progs, hint_program=prog, seconds=secs)
    if cand is not None and len(cand) < best_n:
        best, best_n, src = cand, len(cand), "cpsat_recombine"
    ok, _, n = replay(p, best)
    if not ok or n > len(prog):
        best, n, src = prog, len(prog), None
    total_in += len(prog)
    total_out += n
    rec = {"id": pid, "n": n, "program": best}
    if src:
        rec["src"] = src
    out.write(json.dumps(rec) + "\n")
    out.flush()
    print(f"{idx + 1}/1000 {pid} in={len(prog)} best={n} "
          f"saved={len(prog) - n} ops={info.get('ops')} "
          f"sel={info.get('selected')} emit={info.get('emitted')} "
          f"status={info.get('status')} {time.time() - t0:.1f}s", flush=True)
print(f"cpsat_recombine pass done: in={total_in} out={total_out} "
      f"saved={total_in - total_out}")
