#!/usr/bin/env python3
"""D2-5: baseline.Builder with its greedy priority function parameterized.

The baseline constructor's strategy choice is driven by ESTIMATES:
build() races {double, factor, pred, over, base} on estimated cost,
and base_cost() recursively estimates sub-builds as
min(binary-method, doubling, factor-split). Those estimates are the
priority function. This module exposes their genuine knobs as a
weight vector WITHOUT changing baseline.py (subclass overrides only):

  w_bits : coefficient on bit_length in the binary-method estimate
  w_pop  : coefficient on popcount   in the binary-method estimate
  w_dbl  : multiplier on the doubling candidate inside base_cost
  w_fact : multiplier on the factor-split candidate inside base_cost
  w_pred : multiplier on the predecessor option (2 + bc(v-1)) in build
  w_over : multiplier on the overshoot  option (2 + bc(v+1)) in build
  w_base : multiplier on the base-decomposition option in build

All weights default to 1.0, which reproduces baseline.Builder's
decisions exactly (verified: identical programs on probe puzzles).
base_option() is inherited: it calls self.base_cost, so its internal
sub-estimates are the weighted ones; w_base then applies as the
strategy-level bias in build()/est(), the same place the other
strategy biases live.
"""

import random
import sys

sys.path.insert(0, ".")
import baseline  # noqa: E402
from baseline import Builder, _SMALL, _SMALL_N, divisors, is_prime  # noqa: E402

KNOBS = ("w_bits", "w_pop", "w_dbl", "w_fact", "w_pred", "w_over",
         "w_base")
DEFAULT_WEIGHTS = {k: 1.0 for k in KNOBS}
BOUNDS = {
    "w_bits": (0.3, 3.0),
    "w_pop": (0.05, 3.0),
    "w_dbl": (0.5, 2.0),
    "w_fact": (0.5, 2.0),
    "w_pred": (0.5, 2.0),
    "w_over": (0.5, 2.0),
    "w_base": (0.5, 2.0),
}
_EPS = 1e-9


class WeightedBuilder(Builder):
    def __init__(self, starts, targets, limit, weights=None, order="asc"):
        super().__init__(starts, targets, limit, order=order)
        w = dict(DEFAULT_WEIGHTS)
        if weights:
            w.update(weights)
        self.w = w

    # -- weighted estimate machinery -------------------------------------
    def _binary_est(self, v):
        return (self.w["w_bits"] * v.bit_length()
                + self.w["w_pop"] * bin(v).count("1"))

    def base_cost(self, v, depth=0):
        if v in self.reg:
            return 0
        if v == 1:
            return 1
        if v <= _SMALL_N:
            return _SMALL[v] + (0 if self.have(1) else 1)
        if depth > 70:
            return self._binary_est(v)
        if v in self._bc_memo:
            return self._bc_memo[v]
        best = self._binary_est(v)
        if v % 2 == 0:
            c = self.w["w_dbl"] * (1 + self.base_cost(v // 2, depth + 1))
            if c < best:
                best = c
        if not is_prime(v):
            for d in divisors(v):
                if 1 < d < v and d <= v // d:
                    c = self.w["w_fact"] * (
                        1 + self.base_cost(d, depth + 1)
                        + self.base_cost(v // d, depth + 1))
                    if c < best:
                        best = c
        self._bc_memo[v] = best
        return best

    def est(self, v):
        if v in self.reg:
            return 0
        if v == 1:
            return 1
        best = self.base_cost(v)
        if v - 1 >= 1:
            best = min(best, self.w["w_pred"] * (2 + self.base_cost(v - 1)))
        if v + 1 <= self.limit:
            best = min(best, self.w["w_over"] * (2 + self.base_cost(v + 1)))
        bo = self.base_option(v)
        if bo is not None:
            best = min(best, self.w["w_base"] * bo[0])
        return best

    # -- weighted strategy race (mirrors Builder.build's structure) ------
    def build(self, v):
        if self.have(v):
            return
        if len(self.prog) > 3900:
            raise RuntimeError("instruction budget exceeded")
        if v == 1:
            self.ensure_one()
            return
        if v in self._stack:
            raise baseline.CycleError(v)
        if self.one_step(v):
            return
        options = []
        bc = self.base_cost(v)
        if bc < 10 ** 9:
            if v % 2 == 0 and abs(
                    self.w["w_dbl"] * (1 + self.base_cost(v // 2))
                    - bc) < _EPS:
                options.append((bc, "double", (v // 2,)))
            else:
                for d in divisors(v):
                    if 1 < d < v and d <= v // d and abs(
                            self.w["w_fact"] * (
                                1 + self.base_cost(d)
                                + self.base_cost(v // d)) - bc) < _EPS:
                        options.append((bc, "factor", (d, v // d)))
                        break
        if v - 1 >= 1:
            options.append((self.w["w_pred"] * (2 + self.base_cost(v - 1)),
                            "pred", (v - 1,)))
        if v + 1 <= self.limit:
            options.append((self.w["w_over"] * (2 + self.base_cost(v + 1)),
                            "over", (v + 1,)))
        bo = self.base_option(v)
        if bo is not None:
            options.append((self.w["w_base"] * bo[0], "base", bo[1]))
        if not options:  # all estimates inf: strictly-decreasing fallback
            if v % 2 == 0:
                options.append((0, "double", (v // 2,)))
            elif v - 1 >= 2:
                options.append((0, "pred", (v - 1,)))
            else:
                options.append((0, "over", (v + 1,)))
        options.sort(key=lambda t: t[0])
        self._stack.add(v)
        try:
            last_err = None
            for _, kind, args in options:
                try:
                    self._execute(kind, args)
                    return
                except baseline.CycleError as e:
                    last_err = e
                    continue
            raise RuntimeError(
                f"all strategies cycled for {v}") from last_err
        finally:
            self._stack.discard(v)


def solve_weighted(p, weights=None, order="asc"):
    """Mirror of baseline.solve_puzzle with a weight vector: same
    per-puzzle Pollard-rho seeding, so default weights reproduce
    solve_puzzle exactly."""
    random.seed(hash((tuple(p["starts"]), tuple(p["targets"]), order))
                & 0xFFFFFFFF)
    b = WeightedBuilder(p["starts"], p["targets"], p["value_limit"],
                        weights=weights, order=order)
    return b.solve()
