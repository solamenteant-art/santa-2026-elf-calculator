#!/usr/bin/env python3
"""Prototype #3 — CP-SAT recombination over merged program graphs.

BREAKTHROUGH-SYNTHESIS.md candidate #3 (Stream A transfer #2). Take the
diverse program variants we already have for one puzzle (bank incumbent,
backward-dictionary, diversity panel, SA shards), build the UNION
value-DAG — every intermediate value any variant produces and every
operation (op, x, y) -> v attested by any variant — then let CP-SAT
select a minimum-size subset of operations that still produces every
target, with FREE ordering: each value gets a level variable, starts
are level 0, and a selected op forces its result's level strictly
above its operands' levels. Fixed-order selection is known to find
nothing (synthesis, public negatives); the free-order level
formulation is the entire point.

The selected op set is a DAG (levels strictly increase along edges, so
it is acyclic by construction). It is emitted to a register program
with backward_dict.emit_rebuild (Belady allocator, starts pinned,
rebuild-on-demand for evicted values, rebuilds charged honestly),
DCE'd with optimizer.eliminate_dead, and judged ONLY by
validator.replay. Emission can cost more than the selected op count
(register pressure); both numbers are reported by the caller.

Model (per puzzle):
  values V  = starts + every value produced by any variant op
  ops O     = distinct (op, x, y, v) across variants (commutative ops
              canonicalised), pruned to ancestors of the targets
  x[o] in {0,1};  need[v] in {0,1} for non-start v
  sum_{o -> v} x[o] == 1            for target v (not a start)
  sum_{o -> v} x[o] == need[v]      for other non-start v
  x[o] <= need[v]                   for op o consuming non-start v
  L[v] in [0, |O|], L[start] = 0
  L[v] >= L[x] + 1 - |O| (1 - x[o]) for each op o = (x, y) -> v (both
                                    operands)
  minimise sum x[o]
The bank variant's own op set is supplied as a solver hint (a known
feasible selection), so a completed solve never returns worse than
the incumbent's op count before emission overhead.
"""

import sys

sys.path.insert(0, ".")
from backward_dict import emit_rebuild  # noqa: E402
from optimizer import eliminate_dead  # noqa: E402
from validator import replay  # noqa: E402

try:
    from ortools.sat.python import cp_model
    HAVE_ORTOOLS = True
except ImportError:  # pragma: no cover
    HAVE_ORTOOLS = False

COMMUTATIVE = {"+", "*"}
MAX_OPS = 6000  # tractability guard; slice puzzles run ~1-1.5k ops


def _apply(op, a, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    return a // b


def program_ops(puzzle, program):
    """Simulate a (valid) program, returning the set of value-level
    operations (op, x, y, v) it attests. Register indices are erased;
    only values matter for recombination."""
    regs = [None] * puzzle["registers"]
    for i, v in enumerate(puzzle["starts"]):
        regs[i] = v
    ops = set()
    for op, a, b, dest in program:
        va, vb = regs[a], regs[b]
        v = _apply(op, va, vb)
        x, y = (va, vb) if op not in COMMUTATIVE or va <= vb else (vb, va)
        ops.add((op, x, y, v))
        regs[dest] = v
    return ops


def build_union(puzzle, variant_programs):
    """Union op set over all variants, pruned to target ancestors.
    Returns (ops list, stats dict)."""
    union = set()
    per_variant = []
    for prog in variant_programs:
        o = program_ops(puzzle, prog)
        per_variant.append(len(o))
        union |= o
    starts = set(puzzle["starts"])
    # Ancestor closure: a value can only matter if it is a target or
    # feeds (through some candidate op) a value that matters.
    needed = set(t for t in puzzle["targets"] if t not in starts)
    changed = True
    while changed:
        changed = False
        for _op, x, y, v in union:
            if v in needed:
                for u in (x, y):
                    if u not in starts and u not in needed:
                        needed.add(u)
                        changed = True
    ops = [o for o in union
           if o[3] in needed and (o[1] in needed or o[1] in starts)
           and (o[2] in needed or o[2] in starts)]
    values = needed | starts
    stats = {"variant_ops": per_variant, "union_ops_raw": len(union),
             "ops": len(ops), "values": len(values)}
    return ops, stats


def recombine(puzzle, variant_programs, hint_program=None, seconds=30.0):
    """Run CP-SAT recombination for one puzzle.

    variant_programs: list of programs (parsed JSON lists) for the
    same puzzle. hint_program: a feasible variant (normally the bank
    incumbent) whose op set seeds the solver hint.
    Returns (program_or_None, info dict). The returned program is
    replay-validated; info carries selected/emitted lengths, solver
    status, wall time and union stats either way."""
    if not HAVE_ORTOOLS:
        raise RuntimeError("ortools not available")
    import time
    t0 = time.time()
    ops, stats = build_union(puzzle, variant_programs)
    info = dict(stats)
    info.update({"status": None, "selected": None, "emitted": None})
    if len(ops) > MAX_OPS:
        info["status"] = "SKIPPED_OPS_CAP"
        info["wall"] = time.time() - t0
        return None, info
    starts = set(puzzle["starts"])
    targets = [t for t in puzzle["targets"] if t not in starts]
    by_result = {}
    consumers = {}
    for i, (_op, x, y, _v) in enumerate(ops):
        by_result.setdefault(_v, []).append(i)
        for u in (x, y):
            if u not in starts:
                consumers.setdefault(u, []).append(i)

    model = cp_model.CpModel()
    xs = [model.new_bool_var(f"x{i}") for i in range(len(ops))]
    need = {}
    for v in by_result:
        need[v] = model.new_bool_var(f"need_{v}")
    big_m = len(ops)
    level = {}
    for v in set(starts) | set(by_result) | set(consumers):
        level[v] = model.new_int_var(0, big_m, f"L_{v}")
    for s in starts:
        model.add(level[s] == 0)
    for v, idxs in by_result.items():
        s = sum(xs[i] for i in idxs)
        if v in targets:
            model.add(s == 1)
        else:
            model.add(s == need[v])
    for v, idxs in consumers.items():
        if v in need:
            for i in idxs:
                model.add(xs[i] <= need[v])
    for i, (_op, x, y, v) in enumerate(ops):
        for u in (x, y):
            model.add(level[v] >= level[u] + 1 - big_m * (1 - xs[i]))
    model.minimize(sum(xs))

    if hint_program is not None:
        hint_ops = program_ops(puzzle, hint_program)
        hint_set = set(hint_ops)
        for i, o in enumerate(ops):
            model.add_hint(xs[i], 1 if o in hint_set else 0)
        # Levels from the hint program's production order.
        regs = [None] * puzzle["registers"]
        for j, v in enumerate(puzzle["starts"]):
            regs[j] = v
        produced_at = {}
        for step, (op, a, b, dest) in enumerate(hint_program):
            v = _apply(op, regs[a], regs[b])
            produced_at.setdefault(v, step + 1)
            regs[dest] = v
        for v, lv in level.items():
            if v in produced_at:
                model.add_hint(lv, produced_at[v])
        for v, nv in need.items():
            model.add_hint(nv, 1 if v in produced_at else 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(seconds)
    try:
        solver.parameters.num_search_workers = 1
    except Exception:
        solver.parameters.num_workers = 1
    status = solver.solve(model)
    info["status"] = solver.status_name(status)
    info["wall"] = time.time() - t0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, info
    chosen = [ops[i] for i in range(len(ops)) if solver.value(xs[i])]
    info["selected"] = len(chosen)
    derivs = {v: (op, x, y) for (op, x, y, v) in chosen}
    prog = emit_rebuild(puzzle, derivs, list(puzzle["targets"]))
    if prog is None:
        info["status"] += "+EMIT_FAIL"
        return None, info
    prog = eliminate_dead(puzzle, prog)
    ok, _errs, n = replay(puzzle, prog)
    info["emitted"] = n if ok else None
    if not ok:
        info["status"] += "+REPLAY_FAIL"
        return None, info
    return prog, info
