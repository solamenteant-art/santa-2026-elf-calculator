#!/usr/bin/env python3
"""Merge shard outputs over an incumbent programs file, shortest-valid-per-id.

Usage: merge_shards.py <incumbent.jsonl> <out.jsonl> <shard1.jsonl> [shard2.jsonl ...]

For every shard record whose claimed length beats the incumbent's for that id,
the program is replay-validated against the puzzle; only valid programs replace.
Prints a summary: records considered, improved, saved, new total.
"""
import csv
import json
import sys

sys.path.insert(0, ".")
from validator import replay  # noqa: E402


def load_puzzles(path="../data/puzzles.csv"):
    puzzles = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            puzzles[row["id"]] = {
                "starts": json.loads(row["starting_values"]),
                "targets": json.loads(row["targets"]),
                "value_limit": int(row["value_limit"]),
                "registers": int(row["registers"]),
            }
    return puzzles


def main():
    inc_path, out_path, shard_paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    puzzles = load_puzzles()

    best = {}
    with open(inc_path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                best[r["id"]] = r
    total_before = sum(len(r["program"]) for r in best.values())

    considered = improved = saved = rejected = 0
    for sp in shard_paths:
        with open(sp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                pid, prog = r["id"], r["program"]
                cur = best.get(pid)
                if cur is not None and len(prog) >= len(cur["program"]):
                    continue
                considered += 1
                ok, errors, length = replay(puzzles[pid], prog)
                if not ok or length != len(prog):
                    rejected += 1
                    print(f"REJECT {pid}: ok={ok} errors={errors[:2]} len={length} vs {len(prog)}")
                    continue
                saved += (len(cur["program"]) - len(prog)) if cur else 0
                best[pid] = {"id": pid, "n": len(prog), "src": r.get("src", "shard"), "program": prog}
                improved += 1

    with open(out_path, "w") as f:
        for pid in sorted(best):
            f.write(json.dumps(best[pid]) + "\n")
    total_after = sum(len(r["program"]) for r in best.values())
    print(f"incumbent_total={total_before} new_total={total_after} "
          f"considered={considered} improved={improved} saved={saved} rejected={rejected} "
          f"puzzles={len(best)}")


if __name__ == "__main__":
    main()
