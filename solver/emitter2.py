#!/usr/bin/env python3
"""Prototype #6 — register decoupling / emission.

BREAKTHROUGH-SYNTHESIS.md candidate #6, promoted by prototype #3's
diagnostic (ref/prototype3-cpsat-slicetest.md): CP-SAT recombination
found -122 instructions at the pure DAG level on the 0-23 slice, but
emission through the incumbent rebuild-on-demand Belady allocator
(backward_dict.emit_rebuild, DFS order) ate 106 of them. Selection
is not the bottleneck; register emission is. This prototype attacks
emission only — the DAGs are taken as given — over a grid of
emission ORDERS x EVICTION policies:

  Orders (the top-level order handed to the allocator):
    dfs    — the incumbent's dfs_chain order (control).
    level  — (A) the CP-SAT solver's own level order.
    sched  — (B) greedy list schedule minimising live-set growth.
    age    — (B) greedy list schedule consuming the oldest live
             values first (chain-finishing, DFS-like).
    bank   — (B) first-production order of the bank's own program
             (a repair/SA-polished emission of overlapping material).
  Eviction policies (when all 48 registers are full):
    belady — the incumbent's farthest-next-use.
    cost   — minimise subtree_size / (distance to next use + 1):
             cheap-to-rebuild, far-from-use values go first.
    dyn    — minimise TRUE rebuild cost / (distance + 1), the true
             cost being the number of the victim's ancestors not
             currently resident, measured at eviction time.

Emission core (emit_planned) is a faithful parameterisation of
backward_dict.emit_rebuild: starts pinned, rebuild-on-demand for
evicted values with rebuilds charged honestly, 4096 cap. Only the
top-level order and the victim choice differ, so comparisons
against the incumbent emitter are clean (the grid's dfs/belady
column reproduces emit_rebuild exactly — verified in the run).
Every emitted program is DCE'd (optimizer.eliminate_dead) and
judged ONLY by validator.replay. validator.py is never modified.

Slice driver (main): indices [start, end) of the scored order.
Per puzzle it re-runs the CP-SAT selection of prototype #3 (same
union of the same four variant families, same model, bank hint) to
recover the selected DAG and the solver's level assignment, and
also recovers the backward_dict DAG from its program record. Each
DAG is emitted over the grid; the best valid new emission per
puzzle is written (only when it beats the bank) to
../submissions/programs_emitter2_slice.jsonl with src="emitter2".
The bank is never written.
"""

import json
import sys
import time

sys.path.insert(0, ".")
from backward_dict import emit_rebuild  # noqa: E402  (incumbent)
from boscoster import dfs_chain  # noqa: E402
from optimizer import eliminate_dead  # noqa: E402
from recombine_cpsat import _apply, build_union, program_ops  # noqa: E402
from validator import replay  # noqa: E402

try:
    from ortools.sat.python import cp_model
    HAVE_ORTOOLS = True
except ImportError:  # pragma: no cover
    HAVE_ORTOOLS = False


# ------------------------------------------------------------------
# DAG recovery
# ------------------------------------------------------------------

def derivs_from_program(puzzle, program):
    """Recover a value DAG (value -> (op, a, b)) from an emitted
    program: simulate at the value level and keep the FIRST
    attestation of each value. Returns None if the recovered graph
    has a cycle (cannot happen for a genuine DAG emission, but the
    check keeps the experiment honest)."""
    regs = [None] * puzzle["registers"]
    for i, v in enumerate(puzzle["starts"]):
        regs[i] = v
    derivs = {}
    for op, a, b, dest in program:
        va, vb = regs[a], regs[b]
        v = _apply(op, va, vb)
        if v not in derivs and v not in puzzle["starts"]:
            derivs[v] = (op, va, vb)
        regs[dest] = v
    if dag_levels(derivs, set(puzzle["starts"])) is None:
        return None
    return derivs


def dag_levels(derivs, starts):
    """Longest-path depth of every DAG value (starts = 0). Returns
    None on a cycle."""
    level = {s: 0 for s in starts}
    remaining = dict(derivs)
    while remaining:
        progressed = False
        for v in list(remaining):
            _op, a, b = remaining[v]
            if a in level and b in level:
                level[v] = max(level[a], level[b]) + 1
                del remaining[v]
                progressed = True
        if not progressed:
            return None
    return level


def cpsat_select(puzzle, variant_programs, hint_program=None,
                 seconds=20.0):
    """Prototype #3's CP-SAT model, replicated to expose what
    recombine() keeps internal: the selected DAG and the solver's
    own level assignment. Returns (derivs, levels, info) or
    (None, None, info)."""
    if not HAVE_ORTOOLS:
        raise RuntimeError("ortools not available")
    t0 = time.time()
    ops, stats = build_union(puzzle, variant_programs)
    info = dict(stats)
    info.update({"status": None, "selected": None})
    if len(ops) > 6000:
        info["status"] = "SKIPPED_OPS_CAP"
        info["wall"] = time.time() - t0
        return None, None, info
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
        hint_set = set(program_ops(puzzle, hint_program))
        for i, o in enumerate(ops):
            model.add_hint(xs[i], 1 if o in hint_set else 0)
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
        return None, None, info
    chosen = [ops[i] for i in range(len(ops)) if solver.value(xs[i])]
    info["selected"] = len(chosen)
    derivs = {v: (op, x, y) for (op, x, y, v) in chosen}
    levels = {v: solver.value(lv) for v, lv in level.items()}
    return derivs, levels, info


# ------------------------------------------------------------------
# Scheduling (attack B's virtual-register plans)
# ------------------------------------------------------------------

def _consumers(derivs):
    cons = {v: set() for v in derivs}
    for v, (_op, a, b) in derivs.items():
        for u in (a, b):
            if u in cons:
                cons[u].add(v)
    return cons


def _heights(derivs, cons):
    height = {}

    def height_of(v, stack):
        if v in height:
            return height[v]
        if v in stack:
            return 0
        cs = cons[v]
        h = 0 if not cs else 1 + max(
            height_of(c, stack | {v}) for c in cs)
        height[v] = h
        return h

    for v in derivs:
        height_of(v, frozenset())
    return height


def _list_schedule(derivs, starts, keyfn):
    """Generic greedy list schedule: repeatedly pick the ready op
    (all operands starts or scheduled) minimising keyfn(state, v).
    Returns the order or None."""
    cons = _consumers(derivs)
    height = _heights(derivs, cons)
    remaining = {v: len(cons[v]) for v in derivs}
    unsched_ops = {}
    for v, (_op, a, b) in derivs.items():
        unsched_ops[v] = len({a, b} & set(derivs))
    state = {"cons": cons, "height": height, "remaining": remaining,
             "produced_at": {}, "step": 0}
    ready = [v for v in derivs if unsched_ops[v] == 0]
    order = []
    while ready:
        best = None
        for v in ready:
            key = keyfn(state, v)
            if best is None or key < best[0]:
                best = (key, v)
        v = best[1]
        ready.remove(v)
        order.append(v)
        state["produced_at"][v] = state["step"]
        state["step"] += 1
        for u in set(derivs[v][1:]):
            if u in remaining:
                remaining[u] -= 1
        for c in cons[v]:
            unsched_ops[c] -= 1
            if unsched_ops[c] == 0:
                ready.append(c)
    if len(order) != len(derivs):
        return None
    return order


def schedule_liveness(derivs, starts):
    """Greedy list schedule minimising live-set growth: pick the
    ready op minimising (1 - deaths, -deaths, -height), where
    deaths counts operands whose last consumer this op is."""
    def keyfn(state, v):
        _op, a, b = derivs[v]
        deaths = sum(1 for u in {a, b}
                     if u in state["remaining"]
                     and state["remaining"][u] == 1)
        return (1 - deaths, -deaths, -state["height"][v], v)
    return _list_schedule(derivs, starts, keyfn)


def schedule_age(derivs, starts):
    """Greedy list schedule consuming the OLDEST live values first:
    pick the ready op whose oldest operand was produced earliest
    (starts count as produced at step -1); ties break toward more
    deaths, then greater height. Chain-finishing, DFS-like, but
    computed as a flat schedule."""
    def keyfn(state, v):
        _op, a, b = derivs[v]
        oldest = min(state["produced_at"].get(u, -1) for u in (a, b))
        deaths = sum(1 for u in {a, b}
                     if u in state["remaining"]
                     and state["remaining"][u] == 1)
        return (oldest, -deaths, -state["height"][v], v)
    return _list_schedule(derivs, starts, keyfn)


def bank_order(puzzle, derivs, bank_program):
    """Order DAG values by their first production position in the
    bank program (a repair/SA-polished emission of overlapping
    material). Values the bank never produces sort after their
    latest operand, by DAG depth. The allocator does not require
    a topological top-level order (operands are pulled on demand),
    so bank positions are used raw."""
    regs = [None] * puzzle["registers"]
    for i, v in enumerate(puzzle["starts"]):
        regs[i] = v
    pos = {}
    for step, (op, a, b, dest) in enumerate(bank_program):
        v = _apply(op, regs[a], regs[b])
        pos.setdefault(v, step)
        regs[dest] = v
    depth = dag_levels(derivs, set(puzzle["starts"]))
    big = len(bank_program) + 1

    def key(v):
        if v in pos:
            return (pos[v], 0, v)
        _op, a, b = derivs[v]
        base = max(pos.get(a, big), pos.get(b, big))
        return (base, depth[v], v)

    return sorted(derivs, key=key)


def peak_liveness(order, derivs, starts):
    """Peak simultaneously-live values (starts included) executing
    the DAG in `order` with a perfect allocator: a value dies right
    after its last consumer in the order; a consumerless value (a
    target produced for its own sake) dies immediately."""
    last_use = {}
    for i, v in enumerate(order):
        _op, a, b = derivs[v]
        for u in (a, b):
            last_use[u] = i
    live = set(starts)
    peak = len(live)
    for i, v in enumerate(order):
        live.add(v)
        peak = max(peak, len(live))
        _op, a, b = derivs[v]
        for u in (a, b):
            if last_use.get(u) == i and u not in starts:
                live.discard(u)
        if v not in last_use and v not in starts:
            live.discard(v)
    return peak


def subtree_sizes(derivs, starts):
    """Ancestor count (incl. self) per DAG value — an upper bound
    on rebuild cost, used by the static cost-aware allocator."""
    starts = set(starts)
    memo = {}

    def size(v, stack):
        if v in starts:
            return 0
        if v in memo:
            return memo[v]
        if v in stack or v not in derivs:
            return 1
        _op, a, b = derivs[v]
        sa = size(a, stack | {v})
        sb = sa if a == b else size(b, stack | {v})
        s = 1 + sa + sb
        memo[v] = s
        return s

    return {v: size(v, frozenset()) for v in derivs}


# ------------------------------------------------------------------
# Emission (parameterised replica of backward_dict.emit_rebuild)
# ------------------------------------------------------------------

def emit_planned(puzzle, derivs, targets, order, evict="belady",
                 cap=4096):
    """emit_rebuild with a caller-supplied top-level order and an
    eviction policy ("belady" / "cost" / "dyn" — see module
    docstring). Starts pinned; evicted values rebuilt on demand,
    charged honestly. Returns None on cap overflow or allocator
    deadlock, like the incumbent."""
    nreg = puzzle["registers"]
    starts = list(puzzle["starts"])
    if len(starts) > nreg:
        return None
    uses = {}
    for idx, v in enumerate(order):
        _op, a, b = derivs[v]
        uses.setdefault(a, []).append(idx)
        uses.setdefault(b, []).append(idx)
    sub = subtree_sizes(derivs, set(starts)) \
        if evict == "cost" else None
    reg_of = {}
    regs = [None] * nreg
    for i, v in enumerate(starts):
        regs[i] = v
        reg_of[v] = i
    free = list(range(len(starts), nreg))
    pinned = set(starts)
    prog = []
    pos = [0]

    def next_use(v):
        for u in uses.get(v, []):
            if u >= pos[0]:
                return u
        return 1 << 62

    def rebuild_cost(v):
        """True rebuild cost of v right now: DAG ancestors of v
        (incl. v) that are not resident and not starts."""
        seen = set()
        stack = [v]
        while stack:
            x = stack.pop()
            if x in seen or x in pinned:
                continue
            seen.add(x)
            if x in derivs:
                _op, a, b = derivs[x]
                stack.append(a)
                stack.append(b)
        return sum(1 for x in seen if x not in reg_of)

    def alloc(protect):
        if free:
            return free.pop()
        cand, cand_key = None, None
        for v, r in reg_of.items():
            if v in pinned or v in protect:
                continue
            nu = next_use(v)
            if evict == "belady":
                key = nu
                better = cand_key is None or key > cand_key
            else:
                if nu >= (1 << 62):
                    # never used again: strictly first out — its
                    # key must beat even a zero-rebuild-cost value
                    # that IS used again (the dyn policy's raw cost
                    # can be 0; the first grid run had this ordering
                    # inverted and scored catastrophically — fixed
                    # and re-measured, see the prototype record)
                    key = (-1.0, 0)
                elif evict == "cost":
                    key = (sub.get(v, 1) / (nu - pos[0] + 1), -nu)
                else:  # dyn
                    key = (rebuild_cost(v) / (nu - pos[0] + 1), -nu)
                better = cand_key is None or key < cand_key
            if better:
                cand_key, cand = key, v
        if cand is None:
            return None
        dest = reg_of.pop(cand)
        regs[dest] = None
        return dest

    def ensure(v, protect):
        if v in reg_of:
            return reg_of[v]
        if v not in derivs:
            return None
        return emit_node(v, protect)

    def emit_node(v, protect):
        op, a, b = derivs[v]
        ra = ensure(a, protect | {b})
        if ra is None:
            return None
        rb = ensure(b, protect | {a})
        if rb is None:
            return None
        dest = alloc(protect | {a, b})
        if dest is None:
            return None
        prog.append([op, reg_of[a], reg_of[b], dest])
        if len(prog) > cap:
            return None
        regs[dest] = v
        reg_of[v] = dest
        return dest

    for idx, v in enumerate(order):
        pos[0] = idx
        if v in reg_of:
            continue
        if emit_node(v, set()) is None:
            return None
    return prog


def judge(puzzle, prog):
    """DCE + replay; returns (valid length or None, raw length).
    Raw length minus the DAG size is the rebuild count."""
    if prog is None:
        return None, None
    raw = len(prog)
    prog = eliminate_dead(puzzle, prog)
    ok, _errs, n = replay(puzzle, prog)
    return (n if ok else None), raw


# ------------------------------------------------------------------
# Slice driver — the grid
# ------------------------------------------------------------------

def load_jsonl(path):
    d = {}
    try:
        for line in open(path):
            line = line.strip()
            if line:
                r = json.loads(line)
                d[r["id"]] = r["program"]
    except FileNotFoundError:
        pass
    return d


def emit_grid(puzzle, derivs, orders, policies, targets):
    """Run the order x policy grid over one DAG. Returns
    {(order_name, policy): (dce_len, raw_len)} and keeps the best
    program per (order, policy) out — programs are re-emitted by
    the caller when one wins (emitters are deterministic)."""
    results = {}
    for oname, order in orders.items():
        if order is None:
            continue
        for pol in policies:
            prog = emit_planned(puzzle, derivs, targets, order,
                                evict=pol)
            results[(oname, pol)] = judge(puzzle, prog)
    return results


if __name__ == "__main__":
    import csv
    import json

    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    secs = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
    out_path = "../submissions/programs_emitter2_slice.jsonl"

    puzzles = {}
    order_ids = []
    for row in csv.DictReader(open("../data/puzzles.csv")):
        puzzles[row["id"]] = {
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "value_limit": int(row["value_limit"]),
            "registers": int(row["registers"]),
        }
        order_ids.append(row["id"])

    bank = load_jsonl("../submissions/programs_best_dce.jsonl")
    variant_paths = [
        "../submissions/programs_best_dce.jsonl",
        "../submissions/programs_backward_dict.jsonl",
        "../submissions/programs_panel2_oracle.jsonl",
        "../submissions/programs_sa1_vm.jsonl",
    ]
    variants = [load_jsonl(p) for p in variant_paths]
    backward = variants[1]
    policies = ["belady", "cost", "dyn"]
    order_names = ["dfs", "level", "sched", "age", "bank"]

    out = open(out_path, "w")
    totals = {}
    wins = []
    for idx in range(start, end):
        pid = order_ids[idx]
        p = puzzles[pid]
        t0 = time.time()
        bank_prog = bank[pid]
        bank_n = len(bank_prog)
        targets = list(p["targets"])
        row = {"id": pid, "bank": bank_n}
        progs = [d[pid] for d in variants if pid in d]
        best_prog, best_n, best_how = None, bank_n, None

        sources = []
        derivs_cp, levels_cp, info = cpsat_select(
            p, progs, hint_program=bank_prog, seconds=secs)
        if derivs_cp is not None:
            row["sel"] = len(derivs_cp)
            row["cp_status"] = info["status"]
            orders_cp = {
                "dfs": [v for v, _o, _a, _b in
                        dfs_chain(derivs_cp, targets)],
                "level": sorted(derivs_cp,
                                key=lambda v: (levels_cp[v], v)),
                "sched": schedule_liveness(derivs_cp, p["starts"]),
                "age": schedule_age(derivs_cp, p["starts"]),
                "bank": bank_order(p, derivs_cp, bank_prog),
            }
            row["peaks"] = {
                k: (peak_liveness(o, derivs_cp, p["starts"])
                    if o else None)
                for k, o in orders_cp.items()}
            cur = judge(p, emit_rebuild(p, derivs_cp, targets))
            row["cur_cp"] = cur
            totals.setdefault("cur_cp", []).append(cur[0])
            sources.append(("cp", derivs_cp, orders_cp))
        else:
            row["cp_status"] = info.get("status")

        if pid in backward:
            derivs_bw = derivs_from_program(p, backward[pid])
            if derivs_bw is not None:
                row["bw_nodes"] = len(derivs_bw)
                orders_bw = {
                    "dfs": [v for v, _o, _a, _b in
                            dfs_chain(derivs_bw, targets)],
                    "level": None,
                    "sched": schedule_liveness(derivs_bw,
                                               p["starts"]),
                    "age": schedule_age(derivs_bw, p["starts"]),
                    "bank": bank_order(p, derivs_bw, bank_prog),
                }
                cur_bw = judge(p, emit_rebuild(p, derivs_bw, targets))
                row["cur_bw"] = cur_bw
                totals.setdefault("cur_bw", []).append(cur_bw[0])
                sources.append(("bw", derivs_bw, orders_bw))

        for tag, derivs, orders in sources:
            grid = emit_grid(p, derivs, orders, policies, targets)
            for (oname, pol), (n, raw) in sorted(grid.items()):
                key = f"{tag}_{oname}_{pol}"
                row[key] = n
                totals.setdefault(key, []).append(n)
                if n is not None and n < best_n:
                    ep = eliminate_dead(p, emit_planned(
                        p, derivs, targets, orders[oname],
                        evict=pol))
                    ok, _e, nn = replay(p, ep)
                    if ok and nn < best_n:
                        best_prog, best_n = ep, nn
                        best_how = key
        row["best"] = best_n
        row["best_how"] = best_how
        row["wall"] = round(time.time() - t0, 1)
        if best_prog is not None and best_n < bank_n:
            out.write(json.dumps(
                {"id": pid, "n": best_n, "src": "emitter2",
                 "program": best_prog}) + "\n")
            out.flush()
            wins.append((pid, bank_n, best_n, best_how))
        print(json.dumps(row), flush=True)
    out.close()
    print("WINS " + json.dumps(wins), flush=True)
    print("TOTALS " + json.dumps(
        {k: (sum(x for x in v if x is not None), len(v))
         for k, v in sorted(totals.items())}), flush=True)
