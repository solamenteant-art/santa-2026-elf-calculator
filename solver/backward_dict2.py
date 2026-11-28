#!/usr/bin/env python3
"""Backward dictionary search v2 for Santa 2026 — upgrade of
prototype #2 (solver/backward_dict.py), per the two scope cuts named
in ref/prototype2-backward-slicetest.md:

1. FACTOR-AND-SCALE moves in the candidate set. v1 decomposed v
   only by factoring v itself or by quotient/remainder against
   CHEAP anchors (dictionary cost <= 3, value <= 2^22). v2 adds, for
   every goal v, candidates ranked and arbitrated exactly like
   v1's families (top few by the cheap() estimate, then TRUE
   union-fragment length decides):
   - scale-and-adjust: v = k * u +/- r with u a committed/start/
     cheap-dictionary base of ANY size in the multiplicative window
     (v/256, v), k >= 2, prod = k*u <= value_limit, 0 < r < u —
     the large existing value is the multiplicand and the small
     multiplier is what gets built, the mirror image of v1's QR
     move (which builds the large quotient against a small anchor).
     The exact case u | v is the factor family's business (a free
     committed divisor already ranks first there by cheap()).
   - the overshoot identity v = (v*b) / b for small cheap b,
     gated on cheapness: generated only when w = v*b is already
     available (committed/dictionary) or w's best factor pair
     prices below v's own estimate net of the division. v1
     excluded this family outright after an exhaustive draft blew
     up on it; here it is one arbitrated candidate family among
     several. Cycle safety: a w-fragment that itself contains v
     (reachable only via the recursion stack's binary fallback)
     is rejected, a scale/QR candidate whose intermediate prod
     is an ancestor on the recursion stack is rejected, and the
     finished per-target DAG passes a longest-path acyclicity
     check before anything is committed (macro-only fragment as
     the substitute), with validator.replay as the final arbiter.

2. BEAM RANKING over partial decomposition states. v1 commits the
   greedy-best decomposition of each target and never looks back:
   a decomposition that is +2 worse for target 1 but builds a hub
   value that saves 10 across targets 2-5 is invisible to it. v2
   keeps a beam (width 8) of committed-prefix states — partial
   decompositions of the puzzle — over the FIRST 3 targets (the
   infrastructure-building splits), branching each into its top-3
   DISTINCT decompositions (themselves produced by the true-cost
   recursive arbitration above, generalised to keep the K best
   distinct fragments per value), scored by |committed| + sum of
   cheap() over the remaining targets under that state's
   committed set (committed values price at 0, so a state holding
   useful hubs scores its remaining targets cheaper). The best
   state is then completed greedily and the smaller DAG wins.

   COST DISCIPLINE (measured, see the record): the extended
   search costs ~40x v1 per decomposition entry (topk combines,
   the new families' scans), and a per-state memo makes a wide
   beam over all targets unaffordable at 90 s/puzzle. So the
   beam is gated: it runs only when the two-tier greedy build
   (decompose_topk attempts under a strict per-target entry/time
   sub-budget over a v1-decompose floor — an expired attempt is
   discarded, never landed) finished with no expiry and >= 40%
   of the budget left. On the hardest puzzles v2 is therefore
   v1 + per-target topk wins; the beam is a bounded bonus where
   the budget affords it, exactly like the move families.

Two earlier v2 designs were built and measured on scored_0003 /
0008 / 0014 before this one, and rejected on numbers (kept in the
prototype record): a goal-level beam priced by cheap() never
expanded (its f-score sits AT the macro floor, since cheap() IS
roughly the binary-method cost the floor pays), and the same beam
priced by a one-level-lookahead estimate both slowed ~10x and
scored worse (an underestimate makes incomplete states look
artificially completable, so the beam wanders). The design above
keeps true-cost arbitration where v1 proved it works — inside a
value's decomposition — and puts the beam where the sharing
actually lives: across targets.

Everything else is v1's architecture, reused: the same forward
dictionary (BFS budget <= 4 + seeded 1..64 ladder), targets
largest-first, DCE at the end. Emission judges EVERY emitter
(emitter2 dfs+dyn, emit_unpinned DFS, emit_unpinned sorted,
emit_rebuild) and keeps the shortest replay-valid program —
first-success order is unsafe because emit_planned returns
rebuild-stormed programs instead of failing (measured: 1,234
instructions emitted for a ~180-node DAG on the smoke test).

Returns None under the same conditions as v1 (emission failure in
every emitter, or the result cannot beat max_len).
"""

import bisect
import sys
import time

sys.path.insert(0, ".")
from backward_dict import _binary_fragment, build_dictionary, emit_rebuild  # noqa: E402
from baseline import divisors  # noqa: E402
from boscoster import dfs_chain, emit_unpinned  # noqa: E402
from optimizer import eliminate_dead  # noqa: E402
from validator import replay  # noqa: E402

try:
    from emitter2 import emit_planned
except Exception:  # ortools chain unavailable: v1 emitters still work
    emit_planned = None

ANCHOR_MAX = 1 << 22        # v1 QR anchors must be <= this
ANCHOR_COST = 3             # v1 QR anchors must cost <= this
SCALE_DICT_COST = 3         # dictionary scale bases must cost <= this
SCALE_DICT_CAP = 2000       # cap on dictionary-derived scale bases
TOPK = 3                    # distinct decompositions kept per value
BEAM_WIDTH = 8


def _levels(derivs, starts):
    """Longest-path levels or None on a cycle (acyclicity backstop
    applied to every fragment before it is committed)."""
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


class _Solver2:
    """v1's _Solver generalised: decompose_topk keeps the K best
    DISTINCT fragments per value (true union length arbitrates),
    the candidate set gains the scale-and-adjust and overshoot
    families, and `committed` is the beam state's prefix (read
    only during a decomposition)."""

    def __init__(self, puzzle, dict_cost, dict_deriv, committed,
                 deadline):
        self.starts = set(puzzle["starts"])
        self.limit = puzzle["value_limit"]
        self.dict_cost = dict_cost
        self.dict_deriv = dict_deriv
        self.committed = committed
        self.deadline = deadline
        self.decomp_memo = {}        # per-target topk cache
        self.cheap_memo = {}         # per-target cheap() cache
        self.calls = 0
        self.call_cap = 60000
        self.expired = deadline is not None and time.time() > deadline
        self.anchors_ranked = []
        self.scale_bases_by_value = []
        self.overshoot_bs = []
        self._refresh_pools()

    # -- pools --------------------------------------------------------

    def _refresh_pools(self):
        anch = set()
        for v, c in self.dict_cost.items():
            if c <= ANCHOR_COST and 2 <= v <= ANCHOR_MAX:
                anch.add(v)
        for v in self.committed:
            if 2 <= v <= ANCHOR_MAX:
                anch.add(v)
        anch |= {s for s in self.starts if 2 <= s <= ANCHOR_MAX}
        self.anchors_ranked = [(a, self.cheap(a)) for a in
                               sorted(anch, key=lambda v:
                                      (self.dict_cost.get(v, 99), v))[:384]]
        bases = {}
        for v in self.committed:
            if v >= 2:
                bases[v] = 0
        for s in self.starts:
            if s >= 2:
                bases[s] = 0
        dict_bases = [(c, v) for v, c in self.dict_cost.items()
                      if c <= SCALE_DICT_COST and v >= 2]
        dict_bases.sort()
        for c, v in dict_bases[:SCALE_DICT_CAP]:
            bases.setdefault(v, c)
        self.scale_bases_by_value = sorted(bases.items())
        self._scale_vals = [u for u, _c in self.scale_bases_by_value]
        bs = {v for v, c in self.dict_cost.items()
              if c <= 2 and 2 <= v <= 64}
        bs |= {s for s in self.starts if 2 <= s <= 64}
        self.overshoot_bs = sorted(bs)

    # -- v1 helpers (same semantics) ----------------------------------

    def dict_fragment(self, v):
        frag = {}
        stack = [v]
        while stack:
            x = stack.pop()
            if x in self.starts or x in self.committed or x in frag:
                continue
            d = self.dict_deriv.get(x)
            if d is None:
                return None
            frag[x] = d
            stack.append(d[1])
            stack.append(d[2])
        return frag

    def macro_fragment(self, v):
        if v in self.dict_cost:
            frag = self.dict_fragment(v)
            if frag is not None:
                return frag
        frag = self.dict_fragment(1) or {}
        frag = dict(frag)
        frag.update(_binary_fragment(v))
        return frag

    def _bin_est(self, v):
        return 1 + (v.bit_length() - 1) + (v.bit_count() - 1)

    def cheap(self, v):
        if v in self.starts or v in self.committed:
            return 0
        c = self.cheap_memo.get(v)
        if c is not None:
            return c
        c = self.dict_cost.get(v)
        if c is None:
            c = self._bin_est(v)
        self.cheap_memo[v] = c
        return c

    # -- topk decomposition -------------------------------------------

    @staticmethod
    def _keep_topk(cands, K):
        """cands: list of fragment dicts. Keep the K shortest with
        distinct node sets."""
        cands.sort(key=len)
        out = []
        seen = set()
        for f in cands:
            key = frozenset(f)
            if key in seen:
                continue
            seen.add(key)
            out.append(f)
            if len(out) >= K:
                break
        return out

    def _combine(self, child_frag_lists, extra, K):
        """Union fragments drawn from each child's topk list (small
        index simplex i+j+... <= 2 to bound combinations), plus the
        `extra` nodes, and keep the K best distinct unions."""
        lists = [lst for lst in child_frag_lists if lst]
        if len(lists) != len(child_frag_lists):
            return []
        combos = []

        cap = 2 if len(lists) <= 2 else 1

        def rec(i, idx_sum, acc):
            if i == len(lists):
                merged = {}
                for f in acc:
                    merged.update(f)
                merged.update(extra)
                combos.append(merged)
                return
            for j, f in enumerate(lists[i]):
                if idx_sum + j <= cap:
                    rec(i + 1, idx_sum + j, acc + [f])

        rec(0, 0, [])
        return self._keep_topk(combos, K)

    def decompose_topk(self, v, stack, K=TOPK, up_used=False):
        """Up to K distinct fragments (value -> derivation) of NEW
        nodes building v, shortest first. Always non-empty (binary
        fallback). Memoised per target: a fragment computed under
        any stack is a self-contained valid decomposition of v,
        and `committed` does not change during one target's search
        (same argument as v1). up_used records that an overshoot
        already occurs on this recursion path: at most ONE upward
        jump per path. Every other family strictly decreases the
        goal value, so one jump makes every path a decreasing
        chain, a jump, then a decreasing chain — termination is
        structural. Without the rule, overshoot and scale-and-
        adjust ratchet (w -> r just under w -> r*b fresh, ...) and
        the recursion never returns; measured as a hang on
        scored_0014, of all puzzles. The memo ignores up_used:
        fragments are valid decompositions regardless of the path
        that found them."""
        if v in self.starts or v in self.committed:
            return [{}]
        if v in self.decomp_memo:
            return self.decomp_memo[v]
        if v in self.dict_cost:
            frag = self.dict_fragment(v)
            if frag is not None:
                self.decomp_memo[v] = [frag]
                return [frag]
        if v in stack:
            return [self.macro_fragment(v)]
        if self.expired:
            return [self.macro_fragment(v)]
        self.calls += 1
        if (self.calls & 63) == 0 and (
                self.calls > self.call_cap or (self.deadline is not None
                                       and time.time() > self.deadline)):
            # budget exhausted (clock or this solver's entry cap):
            # latch expired so every later entry short-circuits —
            # checking only 1-in-64 entries lets the other 63 keep
            # launching full subtrees and the deadline never bites
            # (measured: a 90 s budget overrun past 200 s).
            self.expired = True
            return [self.macro_fragment(v)]
        stack = stack | {v}
        cands = [self.macro_fragment(v)]

        # factor moves (v1 family)
        if v >= 4:
            try:
                divs = divisors(v)
            except Exception:
                divs = []
            scored = []
            for d in divs:
                if d < 2 or d * d > v:
                    continue
                e = v // d
                scored.append((self.cheap(d) + self.cheap(e), d, e))
            scored.sort()
            for _s, d, e in scored[:3]:
                fa = self.decompose_topk(d, stack, K, up_used)
                fb = fa if e == d else self.decompose_topk(e, stack, K, up_used)
                cands.extend(self._combine([fa, fb],
                                           {v: ("*", d, e)}, K))

        # quotient/remainder moves against anchors (v1 family)
        cand = []
        for a, ca in self.anchors_ranked:
            if a >= v:
                continue
            q, r = divmod(v, a)
            if q >= 2 and r:
                # remainder prefilter: a QR move whose remainder
                # costs > 14 and whose quotient is not already free
                # essentially never wins; skip its second cheap()
                cr = self.cheap(r)
                if cr <= 14 or q in self.committed or q in self.starts:
                    cand.append((self.cheap(q) + cr + ca, a, q, r, 1))
            q2 = q + 1
            r2 = q2 * a - v
            if q >= 2 and 0 < r2 < a and q2 * a <= self.limit:
                cand.append((self.cheap(q2) + self.cheap(r2) + ca,
                             a, q2, r2, -1))
            if q == 1 and r:
                cand.append((self.cheap(r) + ca, a, 1, r, 0))
        cand.sort()
        for _s, a, q, r, sign in cand[:3]:
            fa = self.decompose_topk(a, stack, K, up_used)
            fr = self.decompose_topk(r, stack, K, up_used)
            if sign == 0:
                cands.extend(self._combine([fa, fr],
                                           {v: ("+", a, r)}, K))
                continue
            prod = q * a
            if prod in stack:
                continue
            fq = self.decompose_topk(q, stack, K, up_used)
            extra = {}
            if prod not in self.committed and prod not in self.starts:
                extra[prod] = ("*", q, a)
            extra[v] = ("+" if sign > 0 else "-", prod, r)
            cands.extend(self._combine([fq, fa, fr], extra, K))

        # factor-and-scale moves (NEW): scale-and-adjust against a
        # base u of any size in the window (v/256, v)
        sc = []
        vals = self._scale_vals
        lo = bisect.bisect_right(vals, v // 256)
        hi = bisect.bisect_left(vals, v)
        for u, cu in self.scale_bases_by_value[lo:hi]:
            k0 = v // u
            # arithmetic prefilter: the nearer of the two scale
            # products must land within u/8 of v, else the remainder
            # costs about as much as the base saves and the move
            # cannot win — decided on arithmetic alone, no cheap()
            # calls (the unfiltered scan was the profile's largest
            # cheap() consumer)
            r0 = v - k0 * u
            if min(r0, u - r0) >= max(2, u >> 3):
                continue
            for k in (k0, k0 + 1):
                if k < 2:
                    continue
                prod = k * u
                if prod > self.limit or prod in stack:
                    continue
                r = abs(v - prod)
                if 0 < r < u:
                    sc.append((self.cheap(k) + self.cheap(r) + cu,
                               u, k, prod, r if prod < v else -r))
        sc.sort()
        for _s, u, k, prod, r in sc[:3]:
            fu = self.decompose_topk(u, stack, K, up_used)
            fk = self.decompose_topk(k, stack, K, up_used)
            fr = self.decompose_topk(abs(r), stack, K, up_used)
            extra = {}
            if prod not in self.committed and prod not in self.starts:
                extra[prod] = ("*", k, u)
            extra[v] = ("+" if r > 0 else "-", prod, abs(r))
            cands.extend(self._combine([fu, fk, fr], extra, K))

        # overshoot identity (NEW): v = (v*b) / b, cheapness-gated
        # and limited to one upward jump per recursion path. The
        # availability gate is a set lookup and scans every b; the
        # factor-pair gate costs a Pollard-rho factorisation of w
        # per b, so it is evaluated only for the first few b's, and
        # at most 2 overshoot candidates are built per node (the
        # first build of this family multiplied the explored value
        # space ~40x and hung the search — see the record).
        if not up_used:
            cv = self.cheap(v)
            gated = []
            for bi, b in enumerate(self.overshoot_bs):
                w = v * b
                if w > self.limit:
                    continue
                cb = self.cheap(b)
                if w in self.committed or w in self.starts \
                        or w in self.dict_cost:
                    gated.append((self.cheap(w) + cb + 1, b, w))
                    continue
                if bi >= 3:
                    continue
                try:
                    wdivs = divisors(w)
                except Exception:
                    continue
                best_pair = None
                for d in wdivs:
                    if d < 2 or d * d > w:
                        continue
                    s = self.cheap(d) + self.cheap(w // d)
                    if best_pair is None or s < best_pair:
                        best_pair = s
                if best_pair is not None and best_pair + cb + 1 < cv:
                    gated.append((best_pair + cb + 1, b, w))
            gated.sort()
            for _g, b, w in gated[:2]:
                fw_list = self.decompose_topk(w, stack, K, True)
                fb = self.decompose_topk(b, stack, K, True)
                ok_fw = [f for f in fw_list
                         if v not in f or v in self.starts
                         or v in self.committed]
                if not ok_fw:
                    continue
                cands.extend(self._combine([ok_fw, fb],
                                           {v: ("/", w, b)}, K))

        out = self._keep_topk(cands, K)
        self.decomp_memo[v] = out
        return out


def _est_remaining(dict_cost, committed, starts, remaining):
    """Sum of cheap() over the remaining targets under a beam
    state's committed set (committed/starts price 0, dictionary
    cost if present, else the binary-method bound)."""
    memo = {}

    def cheap(v):
        if v in starts or v in committed:
            return 0
        c = memo.get(v)
        if c is None:
            c = dict_cost.get(v)
            if c is None:
                c = 1 + (v.bit_length() - 1) + (v.bit_count() - 1)
            memo[v] = c
        return c

    return sum(cheap(t) for t in remaining)


def _greedy_dag(puzzle, dict_cost, dict_deriv, committed, targets,
                t_end, starts_set):
    """Two-tier greedy completion from a committed prefix.
    Per target: tier 1 is decompose_topk under a strict sub-budget
    (entry cap + a time slice); if that expires, the fragment is
    DISCARDED and tier 2 — v1's own decompose against the same
    committed set — supplies the fragment, so no target ever lands
    worse than deadline-degraded v1 for lack of trying, and the
    extended search is a bounded bonus, never a liability.
    Returns (committed, any_expiry)."""
    import backward_dict as _b1
    committed = dict(committed)
    any_expiry = False
    n = len(targets)
    for ti, t in enumerate(targets):
        if t in starts_set or t in committed:
            continue
        frag = None
        if t_end is not None:
            remaining = t_end - time.time()
            slice_secs = min(6.0, max(0.0, remaining) / max(1, n - ti)
                             * 1.5)
        else:
            slice_secs = 6.0
        if slice_secs > 0.05:
            sub_end = time.time() + slice_secs
            if t_end is not None:
                sub_end = min(sub_end, t_end)
            s2 = _Solver2(puzzle, dict_cost, dict_deriv, committed,
                          sub_end)
            s2.call_cap = 4000
            frags = s2.decompose_topk(t, frozenset(), TOPK)
            if not s2.expired:
                frag = frags[0]
            else:
                any_expiry = True
        if frag is None:
            s1 = _b1._Solver(puzzle, dict_cost, dict_deriv, t_end)
            s1.committed = committed
            s1.anchors_cached = s1.anchors()
            s1.cheap_memo = {}
            s1.anchors_ranked = [(a, s1.cheap(a))
                                 for a in s1.anchors_cached]
            s1.decomp_memo = {}
            s1.calls = 0
            frag = s1.decompose(t, frozenset())
            if t_end is not None and time.time() > t_end:
                any_expiry = True
        if frag:
            trial = dict(committed)
            trial.update(frag)
            if _levels(trial, starts_set) is None:
                s2m = _Solver2(puzzle, dict_cost, dict_deriv,
                               committed, t_end)
                frag = s2m.macro_fragment(t)
                trial = dict(committed)
                trial.update(frag)
            committed = trial
    return committed, any_expiry


def build_backward2(puzzle, max_len=None, dict_budget=4, seconds=None,
                    beam_width=BEAM_WIDTH):
    """Backward dictionary construction v2 for one puzzle.

    Flow: (1) a two-tier greedy build (decompose_topk attempts
    bounded per target over a v1 floor — see _greedy_dag);
    (2) ONLY if that finished with no expiry and >= 40% of the
    budget remains, a beam over the first 3 targets (the
    infrastructure-building splits): width beam_width, branching
    into the top-TOPK distinct decompositions, states scored by
    |committed| + estimated remaining; the best state is completed
    with the same two-tier greedy and the smaller DAG wins.
    Returns a replay-valid program or None (see module docstring).
    """
    starts = list(puzzle["starts"])
    starts_set = set(starts)
    targets = sorted(set(puzzle["targets"]), reverse=True)
    if not starts:
        return None
    t_end = time.time() + seconds if seconds else None
    dict_cost, dict_deriv = build_dictionary(puzzle, max_cost=dict_budget)
    todo = [t for t in targets if t not in starts_set]
    if not todo:
        return None
    derivs, any_expiry = _greedy_dag(puzzle, dict_cost, dict_deriv,
                                     {}, todo, t_end, starts_set)
    if max_len is not None and len(derivs) >= max_len:
        return None
    if not any_expiry and t_end is not None \
            and time.time() < t_end - 0.40 * seconds and len(todo) > 3:
        # beam over the first 3 targets
        beam_targets = todo[:3]
        rest = todo[3:]
        states = [dict()]
        for bt in beam_targets:
            new_states = []
            for st in states:
                if bt in st:
                    new_states.append(st)
                    continue
                sub_end = min(t_end, time.time()
                              + max(1.0, (t_end - time.time()) / 6.0))
                solver = _Solver2(puzzle, dict_cost, dict_deriv, st,
                                  sub_end)
                solver.call_cap = 4000
                frags = solver.decompose_topk(bt, frozenset(), TOPK)
                for f in frags:
                    trial = dict(st)
                    trial.update(f)
                    if _levels(trial, starts_set) is None:
                        trial = dict(st)
                        trial.update(solver.macro_fragment(bt))
                    new_states.append(trial)
            by_keys = {}
            for s in new_states:
                by_keys.setdefault(frozenset(s), s)
            scored = [(len(s) + _est_remaining(
                dict_cost, s, starts_set,
                [x for x in beam_targets if x not in s] + rest), s)
                for s in by_keys.values()]
            scored.sort(key=lambda x: x[0])
            states = [s for _sc, s in scored[:beam_width]]
        best_state = states[0]
        beam_derivs, _e = _greedy_dag(puzzle, dict_cost, dict_deriv,
                                      best_state, rest, t_end,
                                      starts_set)
        # the beam state's prefix must survive completion intact:
        merged = dict(best_state)
        merged.update(beam_derivs)
        if len(merged) < len(derivs):
            derivs = merged
    if not derivs:
        return None
    # Judge EVERY emitter and keep the shortest valid program:
    # emit_planned (dfs+dyn) returns a program whenever the cap
    # allows, including rebuild-stormed ones far worse than the
    # unpinned/rebuild emissions of the same DAG — first-success
    # fallback order (v1's shape) is only safe because emit_unpinned
    # fails outright instead of returning junk. (Measured on the
    # smoke test: dfs+dyn emitted 1,234 where the DAG had ~180
    # nodes; best-of judging is the fix.)
    targets_asc = sorted(set(puzzle["targets"]))
    cands = []
    if emit_planned is not None:
        order = [v for v, _op, _a, _b in dfs_chain(derivs, targets_asc)]
        cands.append(emit_planned(puzzle, derivs, targets_asc, order,
                                  evict="dyn"))
    cands.append(emit_unpinned(puzzle, dfs_chain(derivs, targets_asc)))
    chain = [(v, op, a, b) for v, (op, a, b) in sorted(derivs.items())]
    cands.append(emit_unpinned(puzzle, chain))
    cands.append(emit_rebuild(puzzle, derivs, targets_asc))
    best = None
    for cand in cands:
        if cand is None:
            continue
        cand = eliminate_dead(puzzle, cand)
        ok, _, n = replay(puzzle, cand)
        if ok and (best is None or n < len(best)):
            best = cand
    if best is None:
        return None
    if max_len is not None and len(best) >= max_len:
        return None
    return best


if __name__ == "__main__":
    import csv
    import json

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
    lo = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    hi = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    for pid in order[lo:hi]:
        p = puzzles[pid]
        t0 = time.time()
        prog = build_backward2(p, seconds=90)
        dt = time.time() - t0
        if prog is None:
            print(f"{pid}: FAILED {dt:.2f}s")
        else:
            ok, errs, n = replay(p, prog)
            print(f"{pid}: len={n} valid={ok} {dt:.2f}s {errs[:1]}")
