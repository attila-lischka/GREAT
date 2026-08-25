"""Adaptive Large Neighborhood Search (ALNS) for the asymmetric, energy-based EVRP.

This module provides an ALNS metaheuristic that serves as an additional (traditional,
non-learning) baseline for the EVRP setting of the GREAT paper. In contrast to the
HGS baseline -- which solves the CVRP relaxation first and only afterwards inserts
charging stops greedily (i.e. routing and charging decisions are *decoupled*) -- the
ALNS implemented here optimises routing and charging decisions **jointly**: charger
visits are first-class decision variables that the destroy/repair operators add,
move and delete, and every acceptance decision is made on the true energy objective
*after* charging has been accounted for.

Problem conventions (identical to ``benchmarking_EVRP.py``)
----------------------------------------------------------
* Node ``0`` is the depot, nodes ``1..num_chargers`` are charging stations and nodes
  ``num_chargers+1 .. n-1`` are customers.
* ``energy`` is the raw ``n x n`` energy matrix in kWh. It is asymmetric and may
  contain negative entries (regenerative braking on downhill edges).
* ``dn = energy / battery_size`` gives edge costs in units of state of charge (SoC).
* The SoC starts at ``1.0``, is **reset to 1.0 only at charger visits** (never at the
  depot), is clipped at ``1.0`` (energy recuperated on a full battery is lost) and
  must never drop below ``0.0``.
* The vehicle load is **reset only at depot visits** and must never exceed the
  vehicle capacity. Chargers have zero demand.
* A solution is a single "giant tour" ``[0, ..., 0]`` that contains every customer
  exactly once and each charger zero or more times. Depot visits may be repeated,
  which implicitly splits the tour into capacity segments. Note that capacity
  segments (delimited by depot visits) and battery legs (delimited by charger
  visits) are two *different, non-aligned* partitions of the same giant tour.

The forward simulation in :meth:`EVRPInstance.evaluate` mirrors the arithmetic of
``validate_EVRP_tour`` / ``calculate_path_dist`` in ``benchmarking_EVRP.py``
operation-by-operation, so any tour that ALNS reports as feasible also passes the
assertions of the benchmarking script and is scored with exactly the same objective.

Typical use::

    from alns import call_ALNS
    tour = call_ALNS(energy, demands, battery_size, vehicle_capacity=50,
                     chargers=5, time_limit=10.0, seed=1234)
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Tolerance used only for comparisons that must *not* accept a violation.
EPS = 1e-9

INF = float("inf")

# Finite sentinel for "infeasible insertion". A finite value (instead of inf)
# keeps the regret arithmetic well defined and makes near-unplaceable customers
# come out with a very large -- but not NaN -- regret.
BIG = 1e9


# --------------------------------------------------------------------------- #
#  Configuration
# --------------------------------------------------------------------------- #
@dataclass
class ALNSConfig:
    """All tunable parameters of the ALNS.

    The defaults are the standard values from the ALNS literature
    (Ropke & Pisinger, 2006); every one of them can be overridden, either by
    passing an ``ALNSConfig`` instance or as a keyword argument to
    :func:`solve_evrp_alns` / :func:`call_ALNS`.
    """

    # ---- stopping criterion (wall clock, in seconds) ---------------------- #
    time_limit: float = 10.0
    # Optional additional iteration cap (0 = no cap). Because wall-clock
    # stopping makes the iteration count jitter, runs with the same seed are
    # only reproducible up to that jitter. For a bit-exact reproducible run set
    # `max_iterations` and `cooling_schedule="iteration"`.
    max_iterations: int = 0

    # ---- destruction degree ---------------------------------------------- #
    # number of customers removed per iteration: uniform in
    # [destroy_frac_min, destroy_frac_max] * n_customers
    destroy_frac_min: float = 0.10
    destroy_frac_max: float = 0.30
    # length of the removed string for the segment ("string") removal operator
    segment_frac_min: float = 0.05
    segment_frac_max: float = 0.25

    # ---- randomised rank selection (y**p rule) --------------------------- #
    p_worst: float = 3.0
    p_shaw: float = 6.0

    # ---- Shaw / related removal relatedness weights ---------------------- #
    shaw_w_energy: float = 0.7
    shaw_w_demand: float = 0.3

    # ---- repair ----------------------------------------------------------- #
    regret_k: int = 2

    # ---- charger handling ------------------------------------------------- #
    # probability of picking a random (rather than the cheapest) charger when a
    # charging stop has to be inserted -- this is what turns charger placement
    # into a *searched* decision instead of a purely greedy patch
    charger_random_prob: float = 0.15
    charger_random_top: int = 3
    # require that a charger is always still reachable after the next move
    # (same safeguard as ``add_charging_lookahead``); superfluous chargers are
    # stripped again by the redundant-stop cleanup
    charger_lookahead: bool = True
    # fraction of existing charger visits removed by the random charger destroy
    charger_removal_frac: float = 0.5

    # ---- adaptive operator weights --------------------------------------- #
    rho: float = 0.1  # reaction factor
    segment_length: int = 100  # iterations per weight-update segment
    sigma1: float = 33.0  # new global best
    sigma2: float = 9.0  # better than current
    sigma3: float = 13.0  # accepted but worse
    min_weight: float = 1e-3

    # ---- simulated annealing --------------------------------------------- #
    # start temperature: a solution that is `start_temp_control` worse than the
    # initial one is accepted with probability 0.5
    start_temp_control: float = 0.05
    end_temp_factor: float = 1e-3  # T_end = end_temp_factor * T_0
    # "time": anneal proportionally to the elapsed fraction of the time budget
    # (recommended, adapts automatically to any time limit)
    # "iteration": classical geometric cooling with `cooling_rate` per iteration
    cooling_schedule: str = "time"
    cooling_rate: float = 0.9995

    # ---- cleanup / local search ------------------------------------------ #
    cleanup_every: int = 1  # redundant depot/charger removal every k iterations
    local_search_on_new_best: bool = True
    ls_min_iter_gap: int = 25  # throttle: at most one LS run per k iterations
    ls_max_passes: int = 2
    ls_max_segment_len: int = 30
    use_or_opt: bool = True
    or_opt_max_chain: int = 3
    or_opt_candidates: int = 10

    # ---- compatibility ---------------------------------------------------- #
    # Guarantee that the reported tour also passes the *floating point* load
    # assertion of ``validate_EVRP_tour`` (see EVRPInstance.float_capacity_ok).
    # Applied once to the final solution only.
    strict_float_capacity: bool = True
    # Tolerance used for that check. It MUST match the tolerance used by
    # ``validate_EVRP_tour`` in benchmarking_EVRP.py: a stricter value here
    # would make ALNS "repair" tours that the validator happily accepts, which
    # costs an extra depot visit (~1% energy) for nothing. Use 0.0 only if the
    # validator is left at the original ``assert current_load <= 1``.
    float_capacity_tol: float = 1e-9

    # ---- misc ------------------------------------------------------------- #
    verbose: bool = False
    check_solutions: bool = False  # expensive structural asserts (debugging)


# --------------------------------------------------------------------------- #
#  Instance
# --------------------------------------------------------------------------- #
class EVRPInstance:
    """Holds one EVRP instance and all evaluation logic."""

    def __init__(
        self,
        energy: np.ndarray,
        demands: Sequence[float],
        battery_size: float,
        vehicle_capacity: float,
        num_chargers: int = 5,
        shaw_w_energy: float = 0.7,
        shaw_w_demand: float = 0.3,
    ) -> None:
        energy = np.asarray(energy, dtype=np.float64)
        assert energy.ndim == 2 and energy.shape[0] == energy.shape[1]

        self.n = int(energy.shape[0])
        self.num_chargers = int(num_chargers)
        self.battery_size = float(battery_size)
        self.vehicle_capacity = float(vehicle_capacity)

        # SoC-normalised edge costs; `dn` (nested lists) is used in the tight
        # simulation loops because Python list indexing is markedly faster than
        # numpy scalar indexing, `dn_np` is used for the vectorised insertion
        # cost matrices.
        self.dn_np = energy / self.battery_size
        self.dn: List[List[float]] = self.dn_np.tolist()

        # Normalised demands, computed exactly like in ``benchmarking_EVRP.py``
        # so that the capacity check here and there agree bit for bit.
        self.demands_raw = np.asarray(demands, dtype=np.float64)
        self.dem_np = self.demands_raw / self.vehicle_capacity
        self.dem: List[float] = self.dem_np.tolist()

        # Capacity feasibility is decided in *exact integer* arithmetic whenever
        # the data allows it. Accumulating `demand / capacity` in floating point
        # is order dependent: a segment that is exactly full can come out as
        # 1.0000000000000002 and would then be wrongly called infeasible (this
        # happens for ~12% of exactly-full segments in the [1, 9] demand
        # setting). Integer arithmetic is both exact and order independent.
        self.integral_capacity = bool(
            np.all(np.abs(self.demands_raw - np.round(self.demands_raw)) < 1e-9)
            and abs(self.vehicle_capacity - round(self.vehicle_capacity)) < 1e-9
        )
        self.dem_int_np = np.round(self.demands_raw).astype(np.int64)
        self.dem_int: List[int] = self.dem_int_np.tolist()
        self.capacity_int = int(round(self.vehicle_capacity))

        # Unified accessors used by all capacity checks in the search.
        if self.integral_capacity:
            self.cap_dem = self.dem_int
            self.cap_dem_np = self.dem_int_np
            self.cap_limit = self.capacity_int
        else:
            self.cap_dem = self.dem
            self.cap_dem_np = self.dem_np
            self.cap_limit = 1.0

        self.chargers: List[int] = list(range(1, self.num_chargers + 1))
        self.charger_set = set(self.chargers)
        self.customers: List[int] = list(range(self.num_chargers + 1, self.n))
        self.customer_set = set(self.customers)
        self.n_customers = len(self.customers)

        self._build_relatedness(shaw_w_energy, shaw_w_demand)

    # ------------------------------------------------------------------ #
    def _build_relatedness(self, w_energy: float, w_demand: float) -> None:
        """Pre-compute the Shaw relatedness matrix (low value == related)."""
        sym = 0.5 * (self.dn_np + self.dn_np.T)  # symmetrised directed cost
        lo, hi = float(sym.min()), float(sym.max())
        span = hi - lo if hi > lo else 1.0
        energy_term = (sym - lo) / span

        dem = self.dem_np
        dem_diff = np.abs(dem[:, None] - dem[None, :])
        dem_span = float(dem_diff.max())
        if dem_span <= 0.0:
            dem_span = 1.0
        demand_term = dem_diff / dem_span

        self.relatedness = w_energy * energy_term + w_demand * demand_term

    # ------------------------------------------------------------------ #
    #  Evaluation
    # ------------------------------------------------------------------ #
    def evaluate(self, tour: Sequence[int]) -> Optional[float]:
        """Return the SoC cost of `tour`, or ``None`` if it is infeasible.

        Mirrors ``validate_EVRP_tour`` / ``calculate_path_dist``: the SoC is
        reset at chargers only, clipped at 1.0, and must stay >= 0; the load is
        reset at depot visits only and must stay <= 1.
        """
        dn = self.dn
        charger_set = self.charger_set
        if self.integral_capacity:
            dem = self.dem_int
            cap = self.capacity_int
        else:
            dem = self.dem
            cap = 1.0

        soc = 1.0
        load = 0
        cost = 0.0
        prev = tour[0]
        for cur in tour[1:]:
            old = soc
            soc -= dn[prev][cur]
            if soc < 0.0:
                return None  # battery depleted
            if soc > 1.0:
                soc = 1.0  # regenerated energy above full charge is lost
            cost += old - soc
            if cur == 0:
                load = 0
            else:
                load += dem[cur]
                if load > cap:
                    return None  # vehicle capacity exceeded
            if cur in charger_set:
                soc = 1.0
            prev = cur
        return cost

    def energy_kwh(self, tour: Sequence[int]) -> Optional[float]:
        """Objective value in kWh (as reported by ``validate_EVRP_tour``)."""
        cost = self.evaluate(tour)
        return None if cost is None else cost * self.battery_size

    def float_capacity_ok(self, tour: Sequence[int], tol: float = 1e-9) -> bool:
        """Replicate the *floating point* load check of ``validate_EVRP_tour``.

        The benchmarking script accumulates ``demand / vehicle_capacity`` in
        float and asserts ``current_load <= 1``. For an exactly-full vehicle
        this can round up to 1.0000000000000002 and trip the assertion even
        though the load is exactly at capacity. ALNS searches with exact integer
        capacities and only uses this check to make sure the tour it finally
        reports also survives the unpatched benchmarking script.
        """
        dem = self.dem
        load = 0.0
        for node in tour[1:]:
            if node == 0:
                load = 0.0
            else:
                load += dem[node]
                if load > 1.0 + tol:
                    return False
        return True

    def is_structurally_valid(self, tour: Sequence[int]) -> bool:
        if len(tour) < 2 or tour[0] != 0 or tour[-1] != 0:
            return False
        seen = [x for x in tour if x in self.customer_set]
        return len(seen) == self.n_customers and len(set(seen)) == self.n_customers


# --------------------------------------------------------------------------- #
#  Small tour utilities
# --------------------------------------------------------------------------- #
def collapse_depots(tour: List[int]) -> List[int]:
    """Collapse runs of consecutive depot visits into a single one."""
    out: List[int] = []
    prev_zero = False
    for x in tour:
        if x == 0:
            if not prev_zero:
                out.append(0)
            prev_zero = True
        else:
            out.append(x)
            prev_zero = False
    return out


def _segment_info(tour: Sequence[int], dem: Sequence) -> Tuple[List[int], List]:
    """Capacity-segment id of every position and the load of every segment."""
    seg_of_pos = [0] * len(tour)
    zero = type(dem[0])(0)
    loads = [zero]
    seg = 0
    for idx, node in enumerate(tour):
        if node == 0 and idx > 0:
            seg += 1
            loads.append(zero)
        seg_of_pos[idx] = seg
        if node != 0:
            loads[seg] += dem[node]
    return seg_of_pos, loads


def _suffix_loads(
    tour: Sequence[int], dem: Sequence, seg_of_pos: Sequence[int]
) -> List:
    """``suffix[i]`` = demand of positions ``i+1 .. end of the segment of i``.

    Needed to check the capacity feasibility of inserting a *new* depot visit,
    which splits the current capacity segment in two.
    """
    m = len(tour)
    zero = type(dem[0])(0)
    suffix = [zero] * m
    running = zero
    for i in range(m - 1, -1, -1):
        suffix[i] = running
        node = tour[i]
        if node == 0:
            running = zero
        else:
            running += dem[node]
    return suffix


@dataclass
class _InsertionState:
    """Incremental bookkeeping for one repair (customer insertion) pass.

    Rebuilding the full ``gaps x candidates`` cost matrix after every single
    insertion is the dominant cost of a naive implementation. Inserting a node
    only splits one gap into two and changes the load of one capacity segment,
    so the matrix can be maintained in ``O(m + k)`` per insertion instead.
    """

    tour: List[int]
    cand: np.ndarray  # candidate customer ids, one per column
    raw: np.ndarray  # (gaps x candidates) marginal insertion cost
    edge_ok: np.ndarray  # (gaps x candidates) single-edge reachability
    gap_seg: np.ndarray  # capacity-segment id of every gap
    seg_loads: List[float]  # current load of every capacity segment
    dem_cand: np.ndarray  # normalised demand of every candidate


# --------------------------------------------------------------------------- #
#  ALNS
# --------------------------------------------------------------------------- #
class ALNS:
    """Adaptive Large Neighborhood Search for the EVRP."""

    def __init__(
        self,
        instance: EVRPInstance,
        config: Optional[ALNSConfig] = None,
        seed: int = 1234,
        initial_tour: Optional[Sequence[int]] = None,
    ) -> None:
        self.inst = instance
        self.cfg = config if config is not None else ALNSConfig()
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        # Optional warm start (e.g. an HGS solution). It may be a pure
        # customer/depot tour without any charging stops -- the charging plan is
        # derived by repair_battery, exactly as for a solution built from
        # scratch. If the tour turns out to be unusable, ALNS silently falls
        # back to its own construction heuristic.
        self.initial_tour = initial_tour

        cfg = self.cfg
        nc = max(1, instance.n_customers)
        self.q_min = max(1, int(round(cfg.destroy_frac_min * nc)))
        self.q_max = max(self.q_min, int(round(cfg.destroy_frac_max * nc)))
        self.seg_min = max(1, int(round(cfg.segment_frac_min * nc)))
        self.seg_max = max(self.seg_min, int(round(cfg.segment_frac_max * nc)))

        # ---- operator pools --------------------------------------------- #
        self.customer_destroy = [
            ("random_removal", self._destroy_random),
            ("worst_removal", self._destroy_worst),
            ("shaw_removal", self._destroy_shaw),
            ("segment_removal", self._destroy_segment),
        ]
        self.charger_destroy = [
            ("no_charger_destroy", self._charger_destroy_none),
            ("random_charger_removal", self._charger_destroy_random),
            ("all_charger_removal", self._charger_destroy_all),
        ]
        self.repair = [
            ("greedy_insertion", self._repair_greedy_global),
            ("regret_insertion", self._repair_regret),
            ("random_order_insertion", self._repair_random_order),
        ]

        self.w_cd = [1.0] * len(self.customer_destroy)
        self.w_chd = [1.0] * len(self.charger_destroy)
        self.w_rep = [1.0] * len(self.repair)
        self._reset_scores()

        self.stats: Dict[str, float] = {
            "iterations": 0,
            "repair_failures": 0,
            "accepted": 0,
            "new_bests": 0,
        }

    # ------------------------------------------------------------------ #
    #  Adaptive weights
    # ------------------------------------------------------------------ #
    def _reset_scores(self) -> None:
        self.s_cd = [0.0] * len(self.customer_destroy)
        self.s_chd = [0.0] * len(self.charger_destroy)
        self.s_rep = [0.0] * len(self.repair)
        self.u_cd = [0] * len(self.customer_destroy)
        self.u_chd = [0] * len(self.charger_destroy)
        self.u_rep = [0] * len(self.repair)

    def _roulette(self, weights: Sequence[float]) -> int:
        total = sum(weights)
        if total <= 0.0:
            return self.rng.randrange(len(weights))
        r = self.rng.random() * total
        acc = 0.0
        for i, w in enumerate(weights):
            acc += w
            if r <= acc:
                return i
        return len(weights) - 1

    def _update_weights(self) -> None:
        rho = self.cfg.rho
        for weights, scores, usages in (
            (self.w_cd, self.s_cd, self.u_cd),
            (self.w_chd, self.s_chd, self.u_chd),
            (self.w_rep, self.s_rep, self.u_rep),
        ):
            for i in range(len(weights)):
                if usages[i] > 0:
                    weights[i] = max(
                        self.cfg.min_weight,
                        (1.0 - rho) * weights[i] + rho * scores[i] / usages[i],
                    )
        self._reset_scores()

    # ------------------------------------------------------------------ #
    #  Initial solution (built from scratch -- no external solver)
    # ------------------------------------------------------------------ #
    def initial_solution(self) -> Optional[List[int]]:
        """Return the starting solution, from a warm start if one was given."""
        if self.initial_tour is not None:
            prepared = self._prepare_given_tour(self.initial_tour)
            if prepared is not None:
                self.stats["used_given_initial_tour"] = 1.0
                return prepared
            # unusable warm start -> fall back to building one from scratch
            self.stats["used_given_initial_tour"] = 0.0
        return self._construct_initial_solution()

    def _prepare_given_tour(self, tour: Sequence[int]) -> Optional[List[int]]:
        """Turn an externally supplied tour into a feasible ALNS start solution.

        The tour is expected to contain every customer exactly once; charging
        stops may be present but are not required. If the tour is already
        feasible (e.g. an HGS solution that charging stops have already been
        inserted into) its charging plan is kept exactly as it is, so that the
        starting solution is bit-for-bit the solution that was handed in.
        Otherwise a charging plan is derived. Any tour that cannot be made
        feasible is rejected by returning ``None``.
        """
        inst = self.inst
        try:
            work = [int(x) for x in tour]
        except (TypeError, ValueError):
            return None
        if not work:
            return None
        if work[0] != 0:
            work = [0] + work
        if work[-1] != 0:
            work = work + [0]
        work = collapse_depots(work)

        counts: Dict[int, int] = {}
        for node in work:
            if node < 0 or node >= inst.n:
                return None
            counts[node] = counts.get(node, 0) + 1
        for cust in inst.customers:
            if counts.get(cust, 0) != 1:
                return None
        if not inst.is_structurally_valid(work):
            return None

        if inst.evaluate(work) is not None:
            # already feasible -> keep the given charging plan untouched
            repaired = work
        else:
            repaired = self.repair_battery(work)
            if repaired is None:
                return None
        cleaned, cost = self.cleanup(repaired)
        if cost is None:
            return None
        return cleaned

    def _construct_initial_solution(self) -> Optional[List[int]]:
        """Capacity-feasible nearest-neighbour construction + charger repair."""
        inst = self.inst
        dn = inst.dn
        dem = inst.cap_dem
        cap = inst.cap_limit

        unvisited = set(inst.customers)
        tour = [0]
        load = type(dem[0])(0)
        current = 0
        while unvisited:
            best_node, best_cost = None, INF
            for c in unvisited:
                if load + dem[c] > cap:
                    continue
                d = dn[current][c]
                if d < best_cost:
                    best_node, best_cost = c, d
            if best_node is None:
                # nothing fits any more -> return to the depot, reset load
                if current == 0:
                    return None  # a single customer does not fit at all
                tour.append(0)
                load = type(dem[0])(0)
                current = 0
                continue
            tour.append(best_node)
            load += dem[best_node]
            current = best_node
            unvisited.discard(best_node)
        tour.append(0)

        tour = self.repair_battery(tour)
        if tour is None:
            return None
        tour, _ = self.cleanup(tour)
        return tour

    # ------------------------------------------------------------------ #
    #  Destroy operators -- customers
    # ------------------------------------------------------------------ #
    def _customer_positions(self, tour: Sequence[int]) -> List[int]:
        cs = self.inst.customer_set
        return [i for i, x in enumerate(tour) if x in cs]

    @staticmethod
    def _remove_nodes(tour: Sequence[int], to_remove: set) -> List[int]:
        return collapse_depots([x for x in tour if x not in to_remove])

    def _draw_q(self) -> int:
        return self.rng.randint(self.q_min, self.q_max)

    def _destroy_random(self, tour: List[int]) -> Tuple[List[int], List[int]]:
        pos = self._customer_positions(tour)
        q = min(self._draw_q(), len(pos))
        chosen = self.rng.sample(pos, q) if q > 0 else []
        removed = [tour[i] for i in chosen]
        return self._remove_nodes(tour, set(removed)), removed

    def _destroy_worst(self, tour: List[int]) -> Tuple[List[int], List[int]]:
        """Remove customers with the largest (randomised-rank) removal gain."""
        dn = self.inst.dn
        cs = self.inst.customer_set
        p = self.cfg.p_worst
        q = min(self._draw_q(), len(self._customer_positions(tour)))
        removed: List[int] = []
        work = list(tour)
        for _ in range(q):
            gains: List[Tuple[float, int]] = []
            for i, node in enumerate(work):
                if node not in cs:
                    continue
                a, b = work[i - 1], work[i + 1]
                gains.append((dn[a][node] + dn[node][b] - dn[a][b], node))
            if not gains:
                break
            gains.sort(key=lambda t: -t[0])
            idx = int(len(gains) * (self.rng.random() ** p))
            idx = min(idx, len(gains) - 1)
            node = gains[idx][1]
            removed.append(node)
            work = [x for x in work if x != node]
        return collapse_depots(work), removed

    def _destroy_shaw(self, tour: List[int]) -> Tuple[List[int], List[int]]:
        """Remove a cluster of mutually related customers."""
        rel = self.inst.relatedness
        cs = self.inst.customer_set
        p = self.cfg.p_shaw
        present = [x for x in tour if x in cs]
        q = min(self._draw_q(), len(present))
        if q == 0:
            return list(tour), []
        remaining = set(present)
        seed_node = self.rng.choice(present)
        removed = [seed_node]
        remaining.discard(seed_node)
        while len(removed) < q and remaining:
            ref = self.rng.choice(removed)
            cand = np.fromiter(remaining, dtype=np.int64, count=len(remaining))
            order = cand[np.argsort(rel[ref, cand], kind="stable")]
            idx = int(len(order) * (self.rng.random() ** p))
            idx = min(idx, len(order) - 1)
            node = int(order[idx])
            removed.append(node)
            remaining.discard(node)
        return self._remove_nodes(tour, set(removed)), removed

    def _destroy_segment(self, tour: List[int]) -> Tuple[List[int], List[int]]:
        """Remove a connected string of customers as they appear in the tour.

        Depot and charger visits inside the window stay in place; only the
        customer nodes of the window are pulled out. This empties a whole local
        stretch of the current visiting order and therefore lets the repair
        phase genuinely re-sequence it (which scattered random removal cannot).
        """
        pos = self._customer_positions(tour)
        if not pos:
            return list(tour), []
        length = min(self.rng.randint(self.seg_min, self.seg_max), len(pos))
        start = self.rng.randrange(len(pos))
        idxs = [pos[(start + k) % len(pos)] for k in range(length)]
        removed = [tour[i] for i in idxs]
        return self._remove_nodes(tour, set(removed)), removed

    # ------------------------------------------------------------------ #
    #  Destroy operators -- chargers
    # ------------------------------------------------------------------ #
    def _charger_destroy_none(self, tour: List[int]) -> List[int]:
        return tour

    def _charger_destroy_random(self, tour: List[int]) -> List[int]:
        cset = self.inst.charger_set
        pos = [i for i, x in enumerate(tour) if x in cset]
        if not pos:
            return tour
        k = max(1, int(round(self.cfg.charger_removal_frac * len(pos))))
        k = self.rng.randint(1, min(k, len(pos)))
        drop = set(self.rng.sample(pos, k))
        return collapse_depots([x for i, x in enumerate(tour) if i not in drop])

    def _charger_destroy_all(self, tour: List[int]) -> List[int]:
        """Strip every charging stop and let the repair rebuild the plan."""
        cset = self.inst.charger_set
        return collapse_depots([x for x in tour if x not in cset])

    # ------------------------------------------------------------------ #
    #  Repair -- customers
    # ------------------------------------------------------------------ #
    def _build_insertion_state(
        self, tour: Sequence[int], pending: Sequence[int]
    ) -> "_InsertionState":
        """Set up the incremental insertion-cost bookkeeping for one repair."""
        dn_np = self.inst.dn_np
        dem = self.inst.cap_dem

        tour = list(tour)
        cand = np.asarray(sorted(pending), dtype=np.int64)

        A = np.asarray(tour[:-1], dtype=np.int64)
        B = np.asarray(tour[1:], dtype=np.int64)
        d1 = dn_np[np.ix_(A, cand)]  # tour[i] -> candidate
        d2 = dn_np[np.ix_(cand, B)].T  # candidate -> tour[i+1]
        raw = d1 + d2 - dn_np[A, B][:, None]
        edge_ok = (d1 <= 1.0) & (d2 <= 1.0)

        seg_of_pos, seg_loads = _segment_info(tour, dem)
        gap_seg = np.asarray(seg_of_pos[:-1], dtype=np.int64)

        return _InsertionState(
            tour=tour,
            cand=cand,
            raw=raw,
            edge_ok=edge_ok,
            gap_seg=gap_seg,
            seg_loads=list(seg_loads),
            dem_cand=self.inst.cap_dem_np[cand].copy(),
        )

    def _state_masked(self, st: "_InsertionState") -> np.ndarray:
        """Insertion costs with infeasible (gap, candidate) pairs set to BIG.

        Only the capacity constraint and a sound single-edge reachability
        filter are applied here; battery feasibility of the whole tour is
        restored afterwards by :meth:`repair_battery`, which is what keeps this
        step cheap enough to run thousands of times per second.
        """
        seg_loads = np.asarray(st.seg_loads)
        gap_load = seg_loads[st.gap_seg]
        cap_ok = gap_load[:, None] + st.dem_cand[None, :] <= self.inst.cap_limit
        return np.where(cap_ok & st.edge_ok, st.raw, BIG)

    def _state_insert(self, st: "_InsertionState", gap: int, col: int) -> int:
        """Insert candidate `col` into `gap` and update the state in O(m + k).

        Only the split gap produces new rows and only one capacity segment
        changes its load, so there is no need to rebuild the whole cost matrix
        after every single insertion.
        """
        dn_np = self.inst.dn_np
        node = int(st.cand[col])

        a = st.tour[gap]
        b = st.tour[gap + 1]
        seg = int(st.gap_seg[gap])

        st.tour.insert(gap + 1, node)
        st.seg_loads[seg] += self.inst.cap_dem[node]

        # drop the inserted candidate from the candidate set
        keep = np.ones(len(st.cand), dtype=bool)
        keep[col] = False
        st.cand = st.cand[keep]
        st.dem_cand = st.dem_cand[keep]
        raw = st.raw[:, keep]
        edge_ok = st.edge_ok[:, keep]

        if len(st.cand) == 0:
            st.raw = raw[:0]
            st.edge_ok = edge_ok[:0]
            st.gap_seg = np.concatenate([st.gap_seg[: gap + 1], st.gap_seg[gap:]])
            return node

        # two new rows replace the old row `gap`: (a, node) and (node, b)
        def _row(x: int, y: int):
            e1 = dn_np[x, st.cand]
            e2 = dn_np[st.cand, y]
            return e1 + e2 - dn_np[x, y], (e1 <= 1.0) & (e2 <= 1.0)

        r1, o1 = _row(a, node)
        r2, o2 = _row(node, b)
        st.raw = np.vstack([raw[:gap], r1[None, :], r2[None, :], raw[gap + 1 :]])
        st.edge_ok = np.vstack(
            [edge_ok[:gap], o1[None, :], o2[None, :], edge_ok[gap + 1 :]]
        )
        st.gap_seg = np.concatenate([st.gap_seg[: gap + 1], st.gap_seg[gap:]])
        return node

    def _best_new_depot_insertion(
        self, tour: List[int], node: int
    ) -> Optional[List[int]]:
        """Cheapest way to insert `node` together with a *new* depot visit.

        Used when a customer has no capacity-feasible position in the existing
        segments; this is what lets the number of depot returns grow again after
        a segment removal. Both orders are tried:

        * ``[0, node]`` -- opens a new segment, feasible if the *suffix* of the
          current segment plus `node` fits;
        * ``[node, 0]`` -- closes the current segment after `node`, feasible if
          the *prefix* of the current segment plus `node` fits.
        """
        dn = self.inst.dn
        dem = self.inst.cap_dem
        cap = self.inst.cap_limit
        seg_of_pos, seg_loads = _segment_info(tour, dem)
        suffix = _suffix_loads(tour, dem, seg_of_pos)

        best, best_delta = None, INF
        for i in range(len(tour) - 1):
            a, b = tour[i], tour[i + 1]
            base = dn[a][b]
            d_nb, d_an = dn[node][b], dn[a][node]
            # variant 1: a -> 0 -> node -> b
            if dem[node] + suffix[i] <= cap:
                d_a0, d_0n = dn[a][0], dn[0][node]
                if d_a0 <= 1.0 and d_0n <= 1.0 and d_nb <= 1.0:
                    delta = d_a0 + d_0n + d_nb - base
                    if delta < best_delta:
                        best, best_delta = (i, [0, node]), delta
            # variant 2: a -> node -> 0 -> b
            prefix = seg_loads[seg_of_pos[i]] - suffix[i]
            if dem[node] + prefix <= cap:
                d_n0, d_0b = dn[node][0], dn[0][b]
                if d_an <= 1.0 and d_n0 <= 1.0 and d_0b <= 1.0:
                    delta = d_an + d_n0 + d_0b - base
                    if delta < best_delta:
                        best, best_delta = (i, [node, 0]), delta
        if best is None:
            # last resort: give the customer a dedicated capacity segment
            # ``a -> 0 -> node -> 0 -> b``. This is always capacity feasible, so
            # a repair can only fail if the depot cannot reach the customer (and
            # back) on a full battery -- in which case no solution exists at all.
            for i in range(len(tour) - 1):
                a, b = tour[i], tour[i + 1]
                if (
                    dn[a][0] <= 1.0
                    and dn[0][node] <= 1.0
                    and dn[node][0] <= 1.0
                    and dn[0][b] <= 1.0
                ):
                    delta = dn[a][0] + dn[0][node] + dn[node][0] + dn[0][b] - dn[a][b]
                    if delta < best_delta:
                        best, best_delta = (i, [0, node, 0]), delta
        if best is None:
            return None
        pos, block = best
        return tour[: pos + 1] + block + tour[pos + 1 :]

    def _repair_greedy_global(
        self, tour: List[int], removed: List[int]
    ) -> Optional[List[int]]:
        """Repeatedly insert the globally cheapest (customer, position) pair."""
        if not removed:
            return list(tour)
        st = self._build_insertion_state(tour, removed)
        while len(st.cand) > 0:
            masked = self._state_masked(st)
            flat = int(np.argmin(masked))
            gap, col = np.unravel_index(flat, masked.shape)
            if masked[gap, col] >= BIG:
                # nothing fits anywhere -> open a new capacity segment
                node = int(st.cand[0])
                nxt = self._best_new_depot_insertion(st.tour, node)
                if nxt is None:
                    return None
                pending = [int(x) for x in st.cand if int(x) != node]
                if not pending:
                    return nxt
                st = self._build_insertion_state(nxt, pending)
                continue
            self._state_insert(st, int(gap), int(col))
        return st.tour

    def _repair_regret(
        self, tour: List[int], removed: List[int]
    ) -> Optional[List[int]]:
        """Regret-k insertion: serve the customer with the largest regret first."""
        if not removed:
            return list(tour)
        k = max(2, int(self.cfg.regret_k))
        st = self._build_insertion_state(tour, removed)
        while len(st.cand) > 0:
            masked = self._state_masked(st)
            m, n_cand = masked.shape
            best_per_col = masked.min(axis=0)
            if best_per_col.min() >= BIG:
                node = int(st.cand[0])
                nxt = self._best_new_depot_insertion(st.tour, node)
                if nxt is None:
                    return None
                pending = [int(x) for x in st.cand if int(x) != node]
                if not pending:
                    return nxt
                st = self._build_insertion_state(nxt, pending)
                continue

            kk = min(k, m)
            if kk > 1:
                part = np.partition(masked, kk - 1, axis=0)[:kk]
                part.sort(axis=0)
                # BIG entries make near-unplaceable customers highly urgent,
                # which is exactly the behaviour regret insertion should have
                regret = (part[1:kk] - part[0]).sum(axis=0)
            else:
                regret = np.zeros(n_cand)
            # a customer that cannot be placed at all gets absolute priority
            regret = np.where(best_per_col >= BIG, INF, regret)

            col = int(np.argmax(regret))
            if best_per_col[col] >= BIG:
                node = int(st.cand[col])
                nxt = self._best_new_depot_insertion(st.tour, node)
                if nxt is None:
                    return None
                pending = [int(x) for x in st.cand if int(x) != node]
                if not pending:
                    return nxt
                st = self._build_insertion_state(nxt, pending)
                continue
            gap = int(np.argmin(masked[:, col]))
            self._state_insert(st, gap, col)
        return st.tour

    def _repair_random_order(
        self, tour: List[int], removed: List[int]
    ) -> Optional[List[int]]:
        """Insert customers in random order, each at its cheapest position."""
        if not removed:
            return list(tour)
        pending = list(removed)
        self.rng.shuffle(pending)
        dn_np = self.inst.dn_np
        dem = self.inst.cap_dem
        cap = self.inst.cap_limit
        work = list(tour)
        for node in pending:
            A = np.asarray(work[:-1], dtype=np.int64)
            B = np.asarray(work[1:], dtype=np.int64)
            d1 = dn_np[A, node]
            d2 = dn_np[node, B]
            delta = d1 + d2 - dn_np[A, B]
            seg_of_pos, seg_loads = _segment_info(work, dem)
            gap_load = np.asarray([seg_loads[s] for s in seg_of_pos[:-1]])
            ok = (gap_load + dem[node] <= cap) & (d1 <= 1.0) & (d2 <= 1.0)
            masked = np.where(ok, delta, BIG)
            gap = int(np.argmin(masked))
            if masked[gap] >= BIG:
                nxt = self._best_new_depot_insertion(work, node)
                if nxt is None:
                    return None
                work = nxt
            else:
                work = work[: gap + 1] + [node] + work[gap + 1 :]
        return work

    # ------------------------------------------------------------------ #
    #  Repair -- battery (charger insertion)
    # ------------------------------------------------------------------ #
    def repair_battery(self, tour: Sequence[int]) -> Optional[List[int]]:
        """Insert charging stops until the tour is battery feasible.

        Generalises ``add_charging_lookahead``: instead of always taking the
        nearest charger, the cheapest *insertion* (detour) is chosen, and with
        probability ``charger_random_prob`` a random one among the best
        ``charger_random_top`` candidates is taken instead. Over many ALNS
        iterations this -- together with the charger destroy operators and the
        SA acceptance -- makes the charging plan a searched decision rather
        than a deterministic patch.
        """
        inst = self.inst
        cfg = self.cfg
        dn = inst.dn
        chargers = inst.chargers
        charger_set = inst.charger_set

        n = len(tour)
        out = [tour[0]]
        soc = 1.0
        for idx in range(1, n):
            nxt = tour[idx]
            cur = out[-1]
            is_last = idx == n - 1
            e = dn[cur][nxt]

            need = False
            if soc < e:
                need = True
            elif cfg.charger_lookahead and not is_last and nxt not in charger_set:
                soc_after = soc - e
                if soc_after > 1.0:
                    soc_after = 1.0
                if not any(soc_after >= dn[nxt][c] for c in chargers):
                    need = True

            if need:
                if cur in charger_set:
                    # already at a charger with a full battery: nothing helps
                    if soc < e:
                        return None
                else:
                    cands: List[Tuple[float, int]] = []
                    for c in chargers:
                        if soc < dn[cur][c]:
                            continue
                        if dn[c][nxt] > 1.0:
                            continue
                        cands.append((dn[cur][c] + dn[c][nxt] - e, c))
                    if not cands:
                        return None
                    cands.sort()
                    if len(cands) > 1 and self.rng.random() < cfg.charger_random_prob:
                        top = min(len(cands), max(1, cfg.charger_random_top))
                        pick = cands[self.rng.randrange(top)][1]
                    else:
                        pick = cands[0][1]
                    soc -= dn[cur][pick]
                    if soc < 0.0:
                        return None
                    out.append(pick)
                    soc = 1.0
                    cur = pick
                    e = dn[cur][nxt]
                    if soc < e:
                        return None

            soc -= e
            if soc < 0.0:
                return None
            if soc > 1.0:
                soc = 1.0
            out.append(nxt)
            if nxt in charger_set:
                soc = 1.0
        return out

    # ------------------------------------------------------------------ #
    #  Cleanup: remove redundant depot / charger stops
    # ------------------------------------------------------------------ #
    def cleanup(self, tour: List[int]) -> Tuple[List[int], Optional[float]]:
        """Drop depot/charger visits that are not needed and not beneficial.

        Mirrors phase 1 of ``post_process_EVRP_tour``: a stop is removed only if
        the reduced tour stays feasible **and** is not more expensive. Because
        the triangle inequality does not hold for energy costs, some redundant
        stops are actually beneficial -- those are kept (``<=`` comparison).
        This is also the step that removes the slack introduced by the
        conservative look-ahead in :meth:`repair_battery`.
        """
        work = collapse_depots(tour)
        cost = self.inst.evaluate(work)
        if cost is None:
            return work, None

        charger_set = self.inst.charger_set
        # single pass (no restart) to keep the per-iteration cost low
        idx = 1
        while idx < len(work) - 1:
            node = work[idx]
            if node != 0 and node not in charger_set:
                idx += 1
                continue
            cand = work[:idx] + work[idx + 1 :]
            c2 = self.inst.evaluate(cand)
            if c2 is not None and c2 <= cost:
                work = collapse_depots(cand)
                cost = self.inst.evaluate(work)
                if cost is None:  # should not happen, be safe
                    return work, None
                continue  # do not advance: position now holds the next node
            idx += 1
        return work, cost

    def enforce_float_capacity(self, tour: List[int]) -> Optional[List[int]]:
        """Make the final tour survive the float load check of the benchmark.

        Applied once, to the returned solution only, so it never biases or slows
        down the search. Wherever the float accumulation of
        ``validate_EVRP_tour`` would exceed 1, an extra depot visit is inserted
        (which resets the load and is therefore always capacity feasible); the
        battery plan is then repaired again. In practice this triggers only for
        exactly-full vehicles in the [1, 9] demand setting.
        """
        inst = self.inst
        dem = inst.dem
        tol = self.cfg.float_capacity_tol
        guard = 0
        while guard < 100:
            guard += 1
            load = 0.0
            split_at = None
            for i in range(1, len(tour)):
                node = tour[i]
                if node == 0:
                    load = 0.0
                    continue
                load += dem[node]
                if load > 1.0 + tol:
                    split_at = i
                    break
            if split_at is None:
                break
            tour = tour[:split_at] + [0] + tour[split_at:]
        repaired = self.repair_battery(tour)
        if repaired is None:
            return None
        return repaired

    # ------------------------------------------------------------------ #
    #  Local search (intensification on new global bests)
    # ------------------------------------------------------------------ #
    def _two_opt_between_stops(
        self, tour: List[int], cost: float
    ) -> Tuple[List[int], float]:
        """2-opt inside every customer stretch between two consecutive stops.

        Reversing a segment strictly between two stops leaves all stop
        positions untouched, so the pre-computed stop indices stay valid.
        """
        cfg = self.cfg
        charger_set = self.inst.charger_set
        stops = [i for i, x in enumerate(tour) if x == 0 or x in charger_set]
        for si in range(len(stops) - 1):
            a, b = stops[si], stops[si + 1]
            if b - a < 4 or b - a > cfg.ls_max_segment_len:
                continue
            improved = True
            while improved:
                improved = False
                for i in range(a + 1, b - 1):
                    for j in range(i + 1, b):
                        cand = tour[:i] + tour[i : j + 1][::-1] + tour[j + 1 :]
                        c2 = self.inst.evaluate(cand)
                        if c2 is not None and c2 < cost - 1e-12:
                            tour, cost = cand, c2
                            improved = True
                            break
                    if improved:
                        break
        return tour, cost

    def _or_opt(self, tour: List[int], cost: float) -> Tuple[List[int], float]:
        """Relocate chains of 1..`or_opt_max_chain` customers.

        Only the cheapest ``or_opt_candidates`` target gaps (by marginal cost)
        are evaluated exactly, which keeps this affordable. Relocate moves tend
        to pay off more than pure 2-opt on asymmetric cost structures.
        """
        cfg = self.cfg
        dn = self.inst.dn
        cs = self.inst.customer_set
        improved_any = True
        while improved_any:
            improved_any = False
            pos = [i for i, x in enumerate(tour) if x in cs]
            for start_idx in range(len(pos)):
                for chain_len in range(1, cfg.or_opt_max_chain + 1):
                    if start_idx + chain_len > len(pos):
                        break
                    idxs = pos[start_idx : start_idx + chain_len]
                    # only contiguous stretches of customers
                    if idxs[-1] - idxs[0] != chain_len - 1:
                        break
                    i0, i1 = idxs[0], idxs[-1]
                    chain = tour[i0 : i1 + 1]
                    rest = tour[:i0] + tour[i1 + 1 :]
                    head, tail = chain[0], chain[-1]
                    scored = []
                    for g in range(len(rest) - 1):
                        a, b = rest[g], rest[g + 1]
                        delta = dn[a][head] + dn[tail][b] - dn[a][b]
                        scored.append((delta, g))
                    scored.sort()
                    for _, g in scored[: cfg.or_opt_candidates]:
                        cand = rest[: g + 1] + chain + rest[g + 1 :]
                        if cand == tour:
                            continue
                        c2 = self.inst.evaluate(cand)
                        if c2 is not None and c2 < cost - 1e-12:
                            tour, cost = cand, c2
                            improved_any = True
                            break
                    if improved_any:
                        break
                if improved_any:
                    break
        return tour, cost

    def local_search(self, tour: List[int], cost: float) -> Tuple[List[int], float]:
        cfg = self.cfg
        for _ in range(max(1, cfg.ls_max_passes)):
            before = cost
            tour, cost = self._two_opt_between_stops(tour, cost)
            if cfg.use_or_opt:
                tour, cost = self._or_opt(tour, cost)
            tour, c2 = self.cleanup(tour)
            if c2 is not None:
                cost = c2
            if cost >= before - 1e-12:
                break
        return tour, cost

    # ------------------------------------------------------------------ #
    #  Main loop
    # ------------------------------------------------------------------ #
    def solve(self) -> Tuple[Optional[List[int]], Optional[float], Dict[str, float]]:
        cfg = self.cfg
        inst = self.inst
        start = time.time()

        current = self.initial_solution()
        if current is None:
            return None, None, dict(self.stats)
        current_cost = inst.evaluate(current)
        if current_cost is None:
            return None, None, dict(self.stats)

        self.stats["initial_cost_kwh"] = current_cost * inst.battery_size

        # Keep the starting solution as an anchor so that the search can never
        # report something worse than what it was given. This matters for a warm
        # start: the returned solution is then guaranteed to be at least as good
        # as the (already feasible) solution handed in, e.g. an HGS baseline.
        anchor: Optional[List[int]] = list(current)
        anchor_cost: Optional[float] = current_cost
        if cfg.strict_float_capacity and not inst.float_capacity_ok(
            anchor, cfg.float_capacity_tol
        ):
            # the anchor has to survive the benchmark validator as well
            fixed = self.enforce_float_capacity(anchor)
            fixed_cost = inst.evaluate(fixed) if fixed is not None else None
            if fixed is None or fixed_cost is None:
                anchor, anchor_cost = None, None
            else:
                anchor, anchor_cost = fixed, fixed_cost

        best, best_cost = list(current), current_cost
        if cfg.local_search_on_new_best:
            best, best_cost = self.local_search(best, best_cost)
            current, current_cost = list(best), best_cost
        self.stats["initial_cost_kwh_ls"] = best_cost * inst.battery_size

        # ---- simulated annealing temperature schedule ------------------- #
        t0 = 1.0
        if best_cost > 0:
            t0 = -(cfg.start_temp_control * best_cost) / math.log(0.5)
        t_end = max(cfg.end_temp_factor * t0, 1e-12)
        temp = t0

        it = 0
        last_ls_it = -(10**9)
        while True:
            elapsed = time.time() - start
            if elapsed >= cfg.time_limit:
                break
            if cfg.max_iterations and it >= cfg.max_iterations:
                break
            it += 1

            # ---- temperature ------------------------------------------- #
            if cfg.cooling_schedule == "time":
                frac = min(1.0, elapsed / max(cfg.time_limit, 1e-9))
                temp = t0 * ((t_end / t0) ** frac)
            else:
                temp = max(t_end, temp * cfg.cooling_rate)

            # ---- operator selection ------------------------------------ #
            i_cd = self._roulette(self.w_cd)
            i_chd = self._roulette(self.w_chd)
            i_rep = self._roulette(self.w_rep)
            self.u_cd[i_cd] += 1
            self.u_chd[i_chd] += 1
            self.u_rep[i_rep] += 1

            # ---- destroy ----------------------------------------------- #
            partial, removed = self.customer_destroy[i_cd][1](list(current))
            partial = self.charger_destroy[i_chd][1](partial)

            # ---- repair ------------------------------------------------ #
            cand = self.repair[i_rep][1](partial, removed)
            if cand is not None:
                cand = self.repair_battery(cand)
            if cand is None:
                self.stats["repair_failures"] += 1
                continue

            if it % max(1, cfg.cleanup_every) == 0:
                cand, cand_cost = self.cleanup(cand)
            else:
                cand_cost = inst.evaluate(cand)
            if cand_cost is None:
                self.stats["repair_failures"] += 1
                continue

            if cfg.check_solutions:
                assert inst.is_structurally_valid(cand), "invalid tour produced"

            # ---- acceptance (simulated annealing) ---------------------- #
            score = 0.0
            if cand_cost < best_cost - 1e-12:
                if (
                    cfg.local_search_on_new_best
                    and it - last_ls_it >= cfg.ls_min_iter_gap
                ):
                    cand, cand_cost = self.local_search(cand, cand_cost)
                    last_ls_it = it
                current, current_cost = cand, cand_cost
                if cand_cost < best_cost - 1e-12:
                    best, best_cost = list(cand), cand_cost
                    self.stats["new_bests"] += 1
                score = cfg.sigma1
                self.stats["accepted"] += 1
            elif cand_cost < current_cost - 1e-12:
                current, current_cost = cand, cand_cost
                score = cfg.sigma2
                self.stats["accepted"] += 1
            else:
                delta = cand_cost - current_cost
                if temp > 0 and self.rng.random() < math.exp(-delta / temp):
                    current, current_cost = cand, cand_cost
                    score = cfg.sigma3
                    self.stats["accepted"] += 1

            self.s_cd[i_cd] += score
            self.s_chd[i_chd] += score
            self.s_rep[i_rep] += score

            if it % max(1, cfg.segment_length) == 0:
                self._update_weights()

        # ---- final intensification on the best solution found ---------- #
        if cfg.local_search_on_new_best:
            best, best_cost = self.local_search(best, best_cost)
        best, c = self.cleanup(best)
        if c is not None:
            best_cost = c

        # ---- guarantee compatibility with the benchmarking validator ---- #
        if cfg.strict_float_capacity and not inst.float_capacity_ok(
            best, cfg.float_capacity_tol
        ):
            fixed = self.enforce_float_capacity(best)
            if fixed is not None:
                fixed_cost = inst.evaluate(fixed)
                if fixed_cost is not None:
                    best, best_cost = fixed, fixed_cost
                    self.stats["float_capacity_splits"] = 1.0

        # ---- never return a solution worse than the starting one -------- #
        if (
            anchor is not None
            and anchor_cost is not None
            and best_cost > anchor_cost + 1e-12
        ):
            best, best_cost = anchor, anchor_cost
            self.stats["reverted_to_initial"] = 1.0

        self.stats["iterations"] = it
        self.stats["runtime"] = time.time() - start
        self.stats["best_cost_kwh"] = best_cost * inst.battery_size
        if cfg.verbose:
            print(
                f"[ALNS] it={it} best={self.stats['best_cost_kwh']:.3f} kWh "
                f"(init {self.stats['initial_cost_kwh']:.3f}) "
                f"fails={int(self.stats['repair_failures'])} "
                f"time={self.stats['runtime']:.2f}s"
            )
        return best, best_cost, dict(self.stats)


# --------------------------------------------------------------------------- #
#  Convenience entry points
# --------------------------------------------------------------------------- #
def solve_evrp_alns(
    energy: np.ndarray,
    demands: Sequence[float],
    battery_size: float,
    vehicle_capacity: float = 50.0,
    num_chargers: int = 5,
    time_limit: float = 10.0,
    seed: int = 1234,
    initial_tour: Optional[Sequence[int]] = None,
    config: Optional[ALNSConfig] = None,
    **overrides,
) -> Tuple[Optional[List[int]], Optional[float], Dict[str, float]]:
    """Solve one EVRP instance with ALNS.

    Returns ``(tour, energy_kwh, stats)``. ``tour`` includes the depot at both
    ends and all charging stops, i.e. it can be handed directly to
    ``validate_EVRP_tour``.

    If ``initial_tour`` is given (e.g. an HGS solution), it is used as the
    starting solution instead of the built-in construction heuristic. It does
    not need to contain charging stops. ``stats["used_given_initial_tour"]``
    reports whether the warm start was actually usable.
    """
    cfg = config if config is not None else ALNSConfig()
    cfg = ALNSConfig(**{**cfg.__dict__, **overrides, "time_limit": time_limit})

    inst = EVRPInstance(
        energy=energy,
        demands=demands,
        battery_size=battery_size,
        vehicle_capacity=vehicle_capacity,
        num_chargers=num_chargers,
        shaw_w_energy=cfg.shaw_w_energy,
        shaw_w_demand=cfg.shaw_w_demand,
    )
    solver = ALNS(inst, cfg, seed=seed, initial_tour=initial_tour)
    tour, cost, stats = solver.solve()
    kwh = None if cost is None else cost * inst.battery_size
    return tour, kwh, stats


def call_ALNS(
    dists: np.ndarray,
    demands: Sequence[float],
    battery_size: float,
    vehicle_capacity: float = 50.0,
    chargers: int = 5,
    time_limit: float = 10.0,
    seed: int = 1234,
    initial_tour: Optional[Sequence[int]] = None,
    **overrides,
) -> List[int]:
    """Thin wrapper mirroring ``call_HGS`` in ``benchmarking_EVRP.py``.

    Returns only the tour so that the result can be cached with
    ``save_tours`` / ``load_tours`` exactly like the HGS tours. Pass
    ``initial_tour`` to warm start the search from an existing solution.
    """
    tour, _, _ = solve_evrp_alns(
        energy=dists,
        demands=demands,
        battery_size=battery_size,
        vehicle_capacity=vehicle_capacity,
        num_chargers=chargers,
        time_limit=time_limit,
        seed=seed,
        initial_tour=initial_tour,
        **overrides,
    )
    if tour is None:
        raise RuntimeError("ALNS could not construct a feasible EVRP solution")
    return [int(x) for x in tour]


# --------------------------------------------------------------------------- #
#  Self test on a synthetic, asymmetric, elevation-based instance
# --------------------------------------------------------------------------- #
def _synthetic_instance(n_customers=100, n_chargers=5, seed=0, demand_offset=0):
    rng = np.random.default_rng(seed)
    n = 1 + n_chargers + n_customers
    coords = rng.random((n, 2))
    height = rng.random(n) * 0.35  # "elevation"
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    # asymmetric, possibly negative energy: distance term + elevation term
    energy = 1.6 * d + 3.0 * (height[:, None] - height[None, :]).T
    np.fill_diagonal(energy, 0.0)
    demands = np.zeros(n)
    demands[n_chargers + 1 :] = rng.integers(
        1 + demand_offset, 10 + demand_offset, size=n_customers
    )
    return energy, demands


def _validate_like_benchmark(
    energy, demands, battery_size, tour, vehicle_capacity, chargers=5, capacity_tol=1e-9
):
    """Re-implementation of ``validate_EVRP_tour`` used to cross-check tours.

    ``capacity_tol`` mirrors the tolerance in ``benchmarking_EVRP.py`` and must
    match ``ALNSConfig.float_capacity_tol``; pass 0.0 to reproduce the original,
    untoleranced ``assert current_load <= 1``.
    """
    current_load, current_SoC = 0.0, 1.0
    SoC_consumed = 0.0
    charger_visits = 0
    dn = energy / battery_size
    dem = np.asarray(demands) / vehicle_capacity
    assert tour[0] == 0 and tour[-1] == 0
    assert set(range(1 + chargers, len(energy))).issubset(set(tour))
    for i in range(1, len(tour)):
        cur, last = tour[i], tour[i - 1]
        current_load += dem[cur]
        if cur == 0:
            current_load = 0.0
        assert current_load <= 1 + capacity_tol, f"capacity violated at {i}"
        old = current_SoC
        current_SoC -= dn[last, cur]
        assert current_SoC >= 0, f"battery violated at {i}"
        if current_SoC > 1:
            current_SoC = 1
        SoC_consumed += old - current_SoC
        if cur in set(range(1, chargers + 1)):
            current_SoC = 1
            charger_visits += 1
    return SoC_consumed * battery_size, charger_visits


if __name__ == "__main__":
    print("ALNS self-test on synthetic asymmetric EVRP instances\n" + "-" * 60)
    for battery, off in [(15, 20), (20, 10), (40, 0)]:
        energy, demands = _synthetic_instance(seed=1, demand_offset=off)
        t_start = time.time()
        tour, kwh, stats = solve_evrp_alns(
            energy,
            demands,
            battery_size=battery,
            vehicle_capacity=50,
            num_chargers=5,
            time_limit=5.0,
            seed=1234,
            verbose=True,
            check_solutions=True,
        )
        chk, n_charge = _validate_like_benchmark(
            energy, demands, battery, tour, 50, chargers=5
        )
        print(
            f"  battery={battery:>2} kWh demand_offset={off:>2} | "
            f"ALNS {kwh:8.3f} kWh | validate {chk:8.3f} kWh | "
            f"chargers used {n_charge:>3} | depots {tour.count(0):>2} | "
            f"iters {int(stats['iterations']):>5} | {time.time()-t_start:.1f}s"
        )
        assert abs(chk - kwh) < 1e-6, "objective mismatch with benchmark validator"
    print("-" * 60 + "\nall checks passed")
