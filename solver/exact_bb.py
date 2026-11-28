#!/usr/bin/env python3
"""Prototype #10 — EXACT branch-and-bound / IDA* search for short programs.

Queue item 10 from ref/BREAKTHROUGH-SYNTHESIS.md: "Exact ILP/MaxSAT/B&B for
small sub-problems + lower bounds (Abbas-Gustafsson ILP; Vos MaxSAT +
Thurber-Clift bounds; Thurber F/G + Clift crouton dual pruning for
endgames <= 15-25 steps)."

This module implements the B&B member of that family: an IDA* search over
VALUE SETS for a single puzzle. Given a puzzle and a step budget B it
either

  * returns a valid program of length < B producing every target
    (status "found"), or
  * exhausts every depth up to B-1 and thereby CERTIFIES that no program
    of length < B exists — if B is the incumbent bank length, the bank
    program is then proven optimal (status "certified"), or
  * runs out of its time budget (status "timeout"); the result then still
    reports the largest depth d whose iteration completed exhaustively,
    which certifies the lower bound "no program of length <= d exists".

Search formulation
------------------
State = frozenset of values produced so far (starts included). A step
picks two values x, y in the state (x == y allowed) and adds one new
value via + - * / under the exact competition rules (subtraction only
when it stays positive, division only when exact, every result in
1..value_limit). A value already in the state is never re-added (a
repeated value can never help: it is already available as an operand).
The goal is reached when every target is in the state; targets that are
starting values are covered at depth 0.

Register exactness: the value-set abstraction assumes every produced
value stays available forever. That is exactly realisable on the
48-register machine whenever a path never holds more than 48 distinct
values; a path of length L holds at most len(set(starts)) + L distinct
values, so the search REFUSES budgets where len(set(starts)) + B - 1
could exceed 48 (status "refused") rather than risk an unemittable
"win". Emission assigns each new value the next fresh register, which
validator.replay then verifies end-to-end.

Admissible lower bounds h(state) — never overestimate, or the
certificate is void:

  1. Count bound: one step produces at most one new value, so at least
     (#uncovered targets) further steps are necessary.
  2. Growth bound (Thurber-style max-value argument): let M be the
     largest value in the state and W_0 = M, W_{j+1} = min(limit,
     W_j^2) (with W = 1 doubling to 2). After j further steps no value
     larger than W_j can exist, because +,-,*,/ on operands <= W_{j-1}
     yield at most W_{j-1}^2 (for W >= 2; + gives 2W <= W^2). Hence an
     uncovered target t > M needs at least the smallest j with
     W_j >= t steps. h takes the max over both bounds (and over the
     largest uncovered target for bound 2).

Pruning (all exactness-preserving):
  * f = g + h > depth limit cuts the branch (IDA* threshold).
  * Per-iteration transposition table: a state already EXPANDED at a
    smaller-or-equal g in this iteration is not expanded again (the
    earlier expansion had at least as much remaining depth).
  * Endgame rule: when remaining steps == #uncovered targets, every
    remaining step must produce a distinct uncovered target, so only
    target-producing moves are generated.

Move ordering (affects speed only, never the verdict): uncovered
targets first, then larger results before smaller ones.

Nothing in this module writes anywhere; the slice driver decides what
to persist. validator.py is imported read-only and used by the driver
to replay-verify every emitted program before it counts as a win.
"""

import sys
import time

sys.path.insert(0, ".")
from validator import replay  # noqa: E402  (verification by the driver)

NREG = 48


class _Search:
    def __init__(self, puzzle, budget, deadline):
        self.starts = list(puzzle["starts"])
        self.targets = sorted(set(puzzle["targets"]))
        self.target_set = set(self.targets)
        self.limit = puzzle["value_limit"]
        self.budget = budget          # search for length < budget
        self.deadline = deadline      # time.monotonic() timestamp
        self.nodes = 0
        self.timed_out = False
        self.path = []                # list of (op, x, y, result)
        self.completed_depth = -1     # largest depth exhaustively closed

    # -- admissible lower bound -------------------------------------------
    def h(self, state, uncovered):
        if not uncovered:
            return 0
        lb = len(uncovered)
        t = uncovered[-1]  # targets sorted ascending -> largest uncovered
        m = max(state)
        if t > m:
            w = m
            j = 0
            while w < t:
                nw = 2 if w == 1 else min(self.limit, w * w)
                if nw <= w:
                    break  # cannot grow further (limit-capped); bound moot
                w = nw
                j += 1
            if j > lb:
                lb = j
        return lb

    # -- move generation ----------------------------------------------------
    def moves(self, state, uncovered_set, only_targets):
        vals = sorted(state)
        out = {}
        lim = self.limit
        for i, x in enumerate(vals):
            for y in vals[i:]:
                r = x + y
                if r <= lim and r not in state:
                    out.setdefault(r, ("+", x, y))
                r = x * y
                if r <= lim and r not in state:
                    out.setdefault(r, ("*", x, y))
                if x > y:
                    r = x - y
                    if r not in state:
                        out.setdefault(r, ("-", x, y))
                elif y > x:
                    r = y - x
                    if r not in state:
                        out.setdefault(r, ("-", y, x))
                if x % y == 0:
                    r = x // y
                    if r not in state:
                        out.setdefault(r, ("/", x, y))
                if y % x == 0:
                    r = y // x
                    if r not in state:
                        out.setdefault(r, ("/", y, x))
        if only_targets:
            out = {r: mv for r, mv in out.items() if r in uncovered_set}
        # order: uncovered targets first (ascending), then larger values
        def key(item):
            r = item[0]
            return (0, r) if r in uncovered_set else (1, -r)
        return [(r, mv) for r, mv in sorted(out.items(), key=key)]

    # -- IDA* depth-limited DFS ---------------------------------------------
    def dfs(self, state, g, bound, table):
        self.nodes += 1
        if self.nodes & 1023 == 0 and time.monotonic() > self.deadline:
            self.timed_out = True
            return None, None
        uncovered = [t for t in self.targets if t not in state]
        if not uncovered:
            return list(self.path), None
        f = g + self.h(state, uncovered)
        if f > bound:
            return None, f
        prev = table.get(state)
        if prev is not None and prev <= g:
            return None, None
        table[state] = g
        uncovered_set = set(uncovered)
        remaining = bound - g
        only_targets = remaining == len(uncovered)
        min_next = None
        for r, (op, x, y) in self.moves(state, uncovered_set, only_targets):
            self.path.append((op, x, y, r))
            found, nxt = self.dfs(state | {r}, g + 1, bound, table)
            if self.timed_out:
                return None, None
            if found is not None:
                return found, None
            self.path.pop()
            if nxt is not None and (min_next is None or nxt < min_next):
                min_next = nxt
        if only_targets and min_next is None:
            # This node's move generation was BOUND-LIMITED (the endgame
            # filter removed every non-target move): dead-ending here
            # proves nothing about deeper bounds. The iteration must
            # deepen past this node, so report bound + 1 as the next
            # threshold. (Without this, a filtered dead end masquerades
            # as full-tree exhaustion and voids the certificate.)
            min_next = bound + 1
        return None, min_next

    def run(self):
        start_state = frozenset(self.starts)
        uncovered0 = [t for t in self.targets if t not in start_state]
        if not uncovered0:
            return {"status": "found", "path": [], "nodes": 0,
                    "completed_depth": -1}
        bound = self.h(start_state, uncovered0)
        self.completed_depth = bound - 1
        max_depth = self.budget - 1
        while bound <= max_depth:
            table = {}
            found, nxt = self.dfs(start_state, 0, bound, table)
            if self.timed_out:
                return {"status": "timeout", "path": None,
                        "nodes": self.nodes,
                        "completed_depth": self.completed_depth}
            if found is not None:
                return {"status": "found", "path": found,
                        "nodes": self.nodes,
                        "completed_depth": self.completed_depth}
            self.completed_depth = bound
            if nxt is None:
                # No f-cut anywhere and no bound-limited node forced a
                # deeper threshold: the ENTIRE tree was explored and
                # every path dead-ended, so no solution exists at any
                # depth up to the budget cap.
                self.completed_depth = max_depth
                break
            bound = nxt
        return {"status": "certified", "path": None, "nodes": self.nodes,
                "completed_depth": self.completed_depth}


def emit_program(puzzle, path):
    """Turn a value-level path into a register program. Starts occupy
    registers 0..k-1 (validator semantics); each new value takes the next
    fresh register. Returns None if registers would overflow."""
    reg_of = {}
    nxt = 0
    for v in puzzle["starts"]:
        if v not in reg_of:
            reg_of[v] = nxt
            nxt += 1
    prog = []
    for op, x, y, r in path:
        if nxt >= NREG:
            return None
        prog.append([op, reg_of[x], reg_of[y], nxt])
        reg_of[r] = nxt
        nxt += 1
    return prog


def exact_search(puzzle, budget, time_limit_s=120.0):
    """Search for a program of length < budget for one puzzle.

    Returns a dict:
      status: "found" | "certified" | "timeout" | "refused"
      program: register program (only for "found"; NOT yet replayed —
               the caller MUST verify with validator.replay)
      length: len(program) for "found"
      nodes: search nodes visited
      certified_lb: proven lower bound on the optimal length, i.e. no
                    program of length <= certified_lb - 1 exists... in
                    plain terms: optimal length >= certified_lb. For
                    "certified" this equals budget (nothing shorter than
                    the budget exists); for "timeout" it is
                    completed_depth + 1.
    """
    if len(set(puzzle["starts"])) + budget - 1 > NREG:
        return {"status": "refused", "program": None, "nodes": 0,
                "certified_lb": None,
                "reason": "value-set abstraction could exceed 48 registers"}
    deadline = time.monotonic() + time_limit_s
    s = _Search(puzzle, budget, deadline)
    res = s.run()
    out = {"status": res["status"], "program": None,
           "nodes": res["nodes"],
           "certified_lb": res["completed_depth"] + 1}
    if res["status"] == "found":
        prog = emit_program(puzzle, res["path"])
        if prog is None:
            out["status"] = "refused"
            out["reason"] = "emission exceeded 48 registers"
        else:
            out["program"] = prog
            out["length"] = len(prog)
    return out


if __name__ == "__main__":
    # Tiny self-check on the validator's worked example:
    # starts [3], targets [1,2,5,8], limit 9 -> optimum is 4.
    ex = {"starts": [3], "targets": [1, 2, 5, 8], "value_limit": 9,
          "registers": 48}
    r = exact_search(ex, budget=4, time_limit_s=30)
    print("budget 4 (looking for <4):", r["status"],
          "certified_lb:", r["certified_lb"])
    assert r["status"] == "certified" and r["certified_lb"] == 4
    r = exact_search(ex, budget=5, time_limit_s=30)
    print("budget 5 (looking for <5):", r["status"], "len:",
          r.get("length"))
    assert r["status"] == "found" and r["length"] == 4
    ok, errs, n = replay(ex, r["program"])
    print("replay of found program:", ok, errs, n)
    assert ok and n == 4
    print("exact_bb self-test passed")
