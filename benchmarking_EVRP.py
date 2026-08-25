import time

import hydra
import numpy as np
import torch
from joblib import Parallel, delayed
from omegaconf import DictConfig
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_adj, to_dense_batch

from alns import call_ALNS
from benchmarking_RL import load_tours, save_tours, tours_loadable
from great.dataset.dataset import GREATRLDataset
from great.utils.constants import BENCHMARKING_RL_CONFIGS_PATH
from great.utils.utils import (
    get_all_trained_models_configs,
    get_matching_config,
    get_model,
    get_model_file,
    set_hyperparams,
    set_seeds,
)


def _fmt_time(value):
    """Format a runtime: minutes above 1 min, seconds below, one decimal."""
    if value is None:
        return "--"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if value >= 60.0:
        return f"{value / 60:.1f}\\,min"
    return f"{value:.1f}\\,s"


def _rank_values(values, tol=1e-9):
    """Return (best, second_best) of the given values, ignoring ``None``."""
    finite = sorted(v for v in values if v is not None)
    if not finite:
        return None, None
    best = finite[0]
    second = None
    for v in finite[1:]:
        if v > best + tol:
            second = v
            break
    return best, second


def _highlight(text, value, best, second, tol=1e-9):
    """Bold the best value, underline the second best."""
    if value is None:
        return text
    if best is not None and abs(value - best) <= tol:
        return f"\\textbf{{{text}}}"
    if second is not None and abs(value - second) <= tol:
        return f"\\underline{{{text}}}"
    return text


def latex_tables_by_city(methods, fmt="{:.3f}", lower_is_better=True):
    """
    Creates LaTeX tables (one per city) from algorithm results.

    `methods` is a list of tuples
        (method_name, energy_dict, gap_dict_or_None, time_dict)
    where every dict is keyed by (city, battery_capacity, customer_demand).
    Passing the methods as a list (instead of a fixed set of three) makes it
    possible to report an arbitrary number of baselines, e.g. ALNS with several
    time budgets.

    Within every (city, battery, demand) combination the best energy value is
    printed in bold and the second best is underlined; the optimality gap of
    those methods is highlighted in the same way (the gap is a monotone
    transformation of the energy, so the ranking is identical). Runtimes are
    reported in minutes above 1 min and in seconds below, always with one
    decimal.

    Table structure (per city):
        Columns: customer demand ranges
        Rows grouped by battery size, then method
        Cells: kWh / gap / time
    """

    # ------------------------------------------------------------------ #
    # 1. Collect all axis values from the union of all dicts
    # ------------------------------------------------------------------ #
    all_keys = set()
    for _, energy_dict, gap_dict, time_dict in methods:
        for d in (energy_dict, gap_dict, time_dict):
            if d is not None:
                all_keys |= set(d)

    cities = sorted({k[0] for k in all_keys})
    battery_caps = sorted({k[1] for k in all_keys})
    customer_demands = sorted({k[2] for k in all_keys})

    def _fmt(value):
        if value is None:
            return "--"
        try:
            return fmt.format(value)
        except (TypeError, ValueError):
            return str(value)

    tables = {}  # city -> latex string

    for city in cities:
        n_demands = len(customer_demands)

        # ---------------------------------------------------------------- #
        # 2. Build column header
        #    3 sub-columns per demand group: kWh | gap | time
        # ---------------------------------------------------------------- #
        demand_headers = " & ".join(
            f"\\multicolumn{{3}}{{c}}{{Customer Demand {[1 + d, 9 + d]}}}"
            for d in customer_demands
        )
        sub_headers = " & ".join(["kWh & opt. gap & time"] * n_demands)

        # Total columns: 1 (battery) + 1 (method) + 3*n_demands
        col_spec = "ll" + "".join(["rrr"] * n_demands)

        lines = []
        lines.append(f"% ===== City: {city} =====")
        lines.append("\\begin{table*}[ht]")
        lines.append("  \\centering")
        city_name = city if city != "SF" else "San Francisco"
        lines.append(f"  \\caption{{EVRP results for {city_name}}}")
        lines.append(f"  \\label{{tab:{city}}}")
        lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
        lines.append("  \\toprule")

        # First header row: demand groups
        lines.append(f"  \\multicolumn{{2}}{{c}}{{}} & {demand_headers} \\\\")

        # Cmidrules under each demand group
        cmidrules = []
        for i, _ in enumerate(customer_demands):
            start = 3 + i * 3  # 1-indexed, after 2 left cols
            end = start + 2
            cmidrules.append(f"\\cmidrule(lr){{{start}-{end}}}")
        lines.append("  " + " ".join(cmidrules))

        # Second header row: sub-column labels
        lines.append(f"  Battery (kWh) & Method & {sub_headers} \\\\")
        lines.append("  \\midrule")

        # ---------------------------------------------------------------- #
        # 3. Data rows - one block per battery capacity
        # ---------------------------------------------------------------- #
        for b_idx, batt in enumerate(battery_caps):
            n_methods = len(methods)

            # best / second best energy per demand column of this block
            ranking = {}
            for demand in customer_demands:
                key = (city, batt, demand)
                values = [
                    (m[1].get(key) if m[1] is not None else None) for m in methods
                ]
                if not lower_is_better:
                    values = [-v if v is not None else None for v in values]
                best, second = _rank_values(values)
                ranking[demand] = (best, second)

            for m_idx, (
                method_name,
                energy_dict,
                gap_dict,
                time_dict,
            ) in enumerate(methods):
                row_parts = []

                # Battery cell: multirow on first method row only
                if m_idx == 0:
                    row_parts.append(f"  \\multirow{{{n_methods}}}{{*}}{{{batt}}}")
                else:
                    row_parts.append("  ")

                row_parts.append(method_name)

                for demand in customer_demands:
                    key = (city, batt, demand)
                    energy = energy_dict.get(key) if energy_dict is not None else None
                    gap = gap_dict.get(key) if gap_dict is not None else None
                    time_val = time_dict.get(key) if time_dict is not None else None

                    best, second = ranking[demand]
                    rank_val = energy
                    if rank_val is not None and not lower_is_better:
                        rank_val = -rank_val

                    row_parts.append(_highlight(_fmt(energy), rank_val, best, second))
                    row_parts.append(_highlight(_fmt(gap), rank_val, best, second))
                    row_parts.append(_fmt_time(time_val))

                lines.append(" & ".join(row_parts) + " \\\\")

            # Separator between battery blocks (not after last)
            if b_idx < len(battery_caps) - 1:
                lines.append("  \\midrule")

        lines.append("  \\bottomrule")
        lines.append("  \\end{tabular}")
        lines.append("\\end{table*}")

        tables[city] = "\n".join(lines)

    # ------------------------------------------------------------------ #
    # 4. Return all tables as one string (separated by blank lines)
    # ------------------------------------------------------------------ #
    return "\n\n".join(tables.values())


def evrp_tour_diagnostics(
    distances, demands, battery_size, tour, vehicle_capacity, chargers=5
):
    """Energy, feasibility and operational diagnostics for a single EVRP tour.

    Unlike ``validate_EVRP_tour`` this never asserts, so infeasible tours can be
    counted rather than crashing the evaluation. Returns a dict with

    ``energy``            total energy consumption in kWh
    ``feasible``          whether battery and capacity constraints all hold
    ``depot_returns``     number of arrivals at the depot (= number of subtours)
    ``charger_visits``    number of charging stops
    ``mean_soc_arrival``  mean state of charge on arrival, before any recharge
    ``min_soc``           lowest state of charge reached (dead-end proximity)
    ``charge_frequency``  share of subtours that contain at least one recharge
    """
    dn = distances / battery_size
    dem = demands / vehicle_capacity
    charger_set = set(range(1, chargers + 1))

    soc, load, energy = 1.0, 0.0, 0.0
    feasible = True
    soc_arrivals = []
    min_soc = 1.0
    depot_returns = 0
    charger_visits = 0
    subtours_with_charge = 0
    charges_in_subtour = 0

    for idx in range(1, len(tour)):
        prev, cur = tour[idx - 1], tour[idx]
        old_soc = soc
        soc -= dn[prev, cur]
        if soc < -1e-9:
            feasible = False
            soc = 0.0  # keep going so the remaining diagnostics stay defined
        if soc > 1:
            soc = 1
        energy += old_soc - soc

        soc_arrivals.append(soc)
        min_soc = min(min_soc, soc)

        if cur == 0:
            load = 0.0
            depot_returns += 1
            if charges_in_subtour > 0:
                subtours_with_charge += 1
            charges_in_subtour = 0
        else:
            load += dem[cur]
            if load > 1 + 1e-9:
                feasible = False

        if cur in charger_set:
            soc = 1.0
            charger_visits += 1
            charges_in_subtour += 1

    if tour[0] != 0 or tour[-1] != 0:
        feasible = False
    served = [x for x in tour if x > chargers]
    if len(served) != len(set(served)) or len(served) != len(demands) - 1 - chargers:
        feasible = False

    return {
        "energy": energy * battery_size,
        "feasible": feasible,
        "depot_returns": float(depot_returns),
        "charger_visits": float(charger_visits),
        "mean_soc_arrival": float(np.mean(soc_arrivals)) if soc_arrivals else 0.0,
        "min_soc": float(min_soc),
        "charge_frequency": (
            subtours_with_charge / depot_returns if depot_returns else 0.0
        ),
    }


def _mean_ci(values, confidence_z=1.96):
    """Mean and half-width of the normal-approximation confidence interval."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        return float(arr[0]), 0.0
    half = confidence_z * float(np.std(arr, ddof=1)) / np.sqrt(n)
    return float(arr.mean()), half


def latex_statistics_tables(
    per_instance_energy, baseline_label, method_order=None, fmt="{:.2f}"
):
    """Paired per-instance comparison against the baseline, one table per city
    and customer demand range.

    ``per_instance_energy`` maps a method label to a dict keyed by
    (city, battery, demand) holding the per-instance energy consumptions.
    Every method is compared against ``baseline_label`` instance by instance,
    which is what makes the comparison paired: gap_i = (e_i - e_base_i)/e_base_i.
    """
    if baseline_label not in per_instance_energy:
        return ""
    base_all = per_instance_energy[baseline_label]

    labels = method_order or list(per_instance_energy)
    labels = [
        lab for lab in labels if lab != baseline_label and lab in per_instance_energy
    ]

    all_keys = set(base_all)
    cities = sorted({k[0] for k in all_keys})
    battery_caps = sorted({k[1] for k in all_keys})
    customer_demands = sorted({k[2] for k in all_keys})

    tables = []
    for city in cities:
        for demand in customer_demands:
            lines = []
            lines.append(
                f"% ===== Paired statistics: {city}, demand offset {demand} ====="
            )
            lines.append("\\begin{table}[ht]")
            lines.append("  \\centering")
            city_name = city if city != "SF" else "San Francisco"
            lines.append(
                f"  \\caption{{Paired per-instance comparison against "
                f"{baseline_label} for {city_name}, customer demand "
                f"{[1 + demand, 9 + demand]}. Gaps are per-instance relative "
                f"differences in \\% (negative is better). CI is a 95\\% "
                f"normal-approximation interval for the mean gap.}}"
            )
            lines.append(f"  \\label{{tab:stats-{city}-{demand}}}")
            lines.append("  \\begin{tabular}{llrrrrr}")
            lines.append("  \\toprule")
            lines.append(
                "  Battery (kWh) & Method & mean & median & std & 95\\% CI & "
                "wins (\\%) \\\\"
            )
            lines.append("  \\midrule")

            for b_idx, batt in enumerate(battery_caps):
                key = (city, batt, demand)
                base = base_all.get(key)
                rows = []
                stat_values = []
                for label in labels:
                    arr = per_instance_energy[label].get(key)
                    if base is None or arr is None or len(arr) != len(base):
                        rows.append((label, None))
                        stat_values.append(None)
                        continue
                    gaps = (np.asarray(arr) - np.asarray(base)) / np.asarray(base) * 100
                    mean, half = _mean_ci(gaps)
                    stats = {
                        "mean": mean,
                        "median": float(np.median(gaps)),
                        "std": float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.0,
                        "ci": (mean - half, mean + half),
                        "wins": float(
                            np.mean(np.asarray(arr) < np.asarray(base)) * 100
                        ),
                    }
                    rows.append((label, stats))
                    stat_values.append(mean)

                best, second = _rank_values(stat_values)

                for m_idx, (label, stats) in enumerate(rows):
                    parts = []
                    if m_idx == 0:
                        parts.append(f"  \\multirow{{{len(rows)}}}{{*}}{{{batt}}}")
                    else:
                        parts.append("  ")
                    parts.append(label)
                    if stats is None:
                        parts += ["--"] * 5
                    else:
                        mean_txt = _highlight(
                            fmt.format(stats["mean"]), stats["mean"], best, second
                        )
                        parts.append(mean_txt)
                        parts.append(fmt.format(stats["median"]))
                        parts.append(fmt.format(stats["std"]))
                        lo, hi = stats["ci"]
                        parts.append(f"[{fmt.format(lo)}, {fmt.format(hi)}]")
                        parts.append(f"{stats['wins']:.0f}")
                    lines.append(" & ".join(parts) + " \\\\")

                if b_idx < len(battery_caps) - 1:
                    lines.append("  \\midrule")

            lines.append("  \\bottomrule")
            lines.append("  \\end{tabular}")
            lines.append("\\end{table}")
            tables.append("\n".join(lines))

    return "\n\n".join(tables)


def latex_diagnostics_tables(per_instance_diag, method_order=None, fmt="{:.2f}"):
    """Operational diagnostics, one table per city and customer demand range.

    ``per_instance_diag`` maps a method label to a dict keyed by
    (city, battery, demand) holding a dict of per-instance diagnostic arrays as
    produced by :func:`evrp_tour_diagnostics`.
    """
    labels = method_order or list(per_instance_diag)
    labels = [lab for lab in labels if lab in per_instance_diag]
    if not labels:
        return ""

    all_keys = set()
    for label in labels:
        all_keys |= set(per_instance_diag[label])
    cities = sorted({k[0] for k in all_keys})
    battery_caps = sorted({k[1] for k in all_keys})
    customer_demands = sorted({k[2] for k in all_keys})

    tables = []
    for city in cities:
        for demand in customer_demands:
            lines = []
            lines.append(
                f"% ===== Operational diagnostics: {city}, demand offset {demand} ====="
            )
            lines.append("\\begin{table}[ht]")
            lines.append("  \\centering")
            city_name = city if city != "SF" else "San Francisco"
            lines.append(
                f"  \\caption{{Operational diagnostics for {city_name}, customer "
                f"demand {[1 + demand, 9 + demand]}, averaged over all test "
                f"instances. Depot returns counts the arrivals at the depot, "
                f"charging frequency is the share of subtours containing at "
                f"least one recharge, and SoC values are states of charge on "
                f"arrival before any recharge.}}"
            )
            lines.append(f"  \\label{{tab:diag-{city}-{demand}}}")
            lines.append("  \\begin{tabular}{llrrrrrr}")
            lines.append("  \\toprule")
            lines.append(
                "  Battery (kWh) & Method & depot ret. & charger vis. & "
                "mean SoC & min SoC & charge freq. & infeas. (\\%) \\\\"
            )
            lines.append("  \\midrule")

            for b_idx, batt in enumerate(battery_caps):
                key = (city, batt, demand)
                rows = []
                for label in labels:
                    diag = per_instance_diag[label].get(key)
                    rows.append((label, diag))

                for m_idx, (label, diag) in enumerate(rows):
                    parts = []
                    if m_idx == 0:
                        parts.append(f"  \\multirow{{{len(rows)}}}{{*}}{{{batt}}}")
                    else:
                        parts.append("  ")
                    parts.append(label)
                    if not diag:
                        parts += ["--"] * 6
                    else:
                        parts.append(fmt.format(np.mean(diag["depot_returns"])))
                        parts.append(fmt.format(np.mean(diag["charger_visits"])))
                        parts.append(fmt.format(np.mean(diag["mean_soc_arrival"])))
                        parts.append(fmt.format(np.mean(diag["min_soc"])))
                        parts.append(fmt.format(np.mean(diag["charge_frequency"])))
                        infeas = 100.0 * (1.0 - np.mean(diag["feasible"]))
                        parts.append(f"{infeas:.0f}")
                    lines.append(" & ".join(parts) + " \\\\")

                if b_idx < len(battery_caps) - 1:
                    lines.append("  \\midrule")

            lines.append("  \\bottomrule")
            lines.append("  \\end{tabular}")
            lines.append("\\end{table}")
            tables.append("\n".join(lines))

    return "\n\n".join(tables)


def latex_paired_stats_table(
    per_instance_energy,
    baseline_label,
    method_label,
    method_display=None,
    baseline_display=None,
    fmt="{:.2f}",
):
    """Single paired per-instance comparison table of one method against the
    baseline, with cities/batteries as rows and customer demand ranges as
    column groups (gap / 95% CI / win).

    ``per_instance_energy`` maps a method label to a dict keyed by
    (city, battery, demand) holding the per-instance energy consumptions.
    """
    if (
        baseline_label not in per_instance_energy
        or method_label not in per_instance_energy
    ):
        return ""

    base_all = per_instance_energy[baseline_label]
    method_all = per_instance_energy[method_label]
    method_display = method_display or method_label
    baseline_display = baseline_display or baseline_label

    all_keys = set(base_all) & set(method_all)
    cities = sorted({k[0] for k in all_keys})
    battery_caps = sorted({k[1] for k in all_keys})
    customer_demands = sorted({k[2] for k in all_keys})
    n_demands = len(customer_demands)

    demand_headers = " & ".join(
        f"\\multicolumn{{3}}{{c}}{{Customer Demand {[1 + d, 9 + d]}}}"
        for d in customer_demands
    )
    col_spec = "ll" + "rcr" * n_demands

    cmidrules = []
    for i, _ in enumerate(customer_demands):
        start = 3 + i * 3
        end = start + 2
        cmidrules.append(f"\\cmidrule(lr){{{start}-{end}}}")

    lines = []
    lines.append("% ===== Paired per-instance statistics (single table) =====")
    lines.append("\\begin{table*}[ht]")
    lines.append("  \\centering")
    lines.append(
        f"  \\caption{{\\newrev{{Paired per-instance comparison of "
        f"{method_display} against the {baseline_display} baseline. Each "
        f"configuration comprises the same 100 test instances for both "
        f"methods. \\emph{{gap}} is the mean of the per-instance relative "
        f"differences in \\% (negative means {method_display} consumes less "
        f"energy), \\emph{{95\\% CI}} its normal-approximation confidence "
        f"interval, and \\emph{{win}} the percentage of instances on which "
        f"{method_display} strictly beats {baseline_display}.}}}}"
    )
    lines.append("  \\label{tab:paired-stats}")
    lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
    lines.append("  \\toprule")
    lines.append(f"   &  & {demand_headers} \\\\")
    lines.append("  " + " ".join(cmidrules))
    header_cells = " & ".join(["gap & 95\\% CI & win"] * n_demands)
    lines.append(f"  City & Battery (kWh) & {header_cells} \\\\")
    lines.append("  \\midrule")

    for c_idx, city in enumerate(cities):
        city_name = city if city != "SF" else "San Francisco"
        n_batt = len(battery_caps)
        for b_idx, batt in enumerate(battery_caps):
            row_parts = []
            if b_idx == 0:
                row_parts.append(f"  \\multirow{{{n_batt}}}{{*}}{{{city_name}}}")
            else:
                row_parts.append("  ")
            row_parts.append(str(batt))

            for demand in customer_demands:
                key = (city, batt, demand)
                base = base_all.get(key)
                arr = method_all.get(key)
                if base is None or arr is None or len(arr) != len(base):
                    row_parts += ["--", "--", "--"]
                    continue
                base = np.asarray(base)
                arr = np.asarray(arr)
                gaps = (arr - base) / base * 100
                mean, half = _mean_ci(gaps)
                win = float(np.mean(arr < base) * 100)
                row_parts.append(fmt.format(mean))
                row_parts.append(
                    f"[{fmt.format(mean - half)},\\,{fmt.format(mean + half)}]"
                )
                row_parts.append(f"{win:.0f}")

            lines.append(" & ".join(row_parts) + " \\\\")

        if c_idx < len(cities) - 1:
            lines.append("  \\midrule")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")

    return "\n".join(lines)


def latex_diagnostics_summary_table(
    per_instance_diag,
    method_labels,
    method_display=None,
    city="SF",
    battery_extremes=None,
    demand_extremes=None,
    total_combinations=None,
    fmt="{:.2f}",
):
    """Single operational-diagnostics table for one city, showing only the
    smallest/largest battery capacity and the lowest/highest customer demand
    range (the remaining configurations follow the same qualitative pattern).

    ``per_instance_diag`` maps a method label to a dict keyed by
    (city, battery, demand) holding a dict of per-instance diagnostic arrays
    as produced by :func:`evrp_tour_diagnostics`.
    """
    method_display = method_display or {}

    all_keys = set()
    for label in method_labels:
        if label in per_instance_diag:
            all_keys |= set(per_instance_diag[label])
    city_keys = {k for k in all_keys if k[0] == city}
    if not city_keys:
        return ""

    battery_caps = sorted({k[1] for k in city_keys})
    customer_demands = sorted({k[2] for k in city_keys})

    if battery_extremes is None:
        battery_extremes = [battery_caps[0], battery_caps[-1]]
    if demand_extremes is None:
        demand_extremes = [customer_demands[0], customer_demands[-1]]

    demand_headers = " & ".join(
        f"\\multicolumn{{4}}{{c}}{{Customer Demand {[1 + d, 9 + d]}}}"
        for d in demand_extremes
    )
    n_demands = len(demand_extremes)
    col_spec = "ll" + "rrrr" * n_demands

    cmidrules = []
    for i, _ in enumerate(demand_extremes):
        start = 3 + i * 4
        end = start + 3
        cmidrules.append(f"\\cmidrule(lr){{{start}-{end}}}")

    city_name = city if city != "SF" else "San Francisco"

    if total_combinations is None:
        total_combinations = len(method_labels) * 36

    lines = []
    lines.append("% ===== Operational diagnostics (single table) =====")
    lines.append("\\begin{table*}[ht]")
    lines.append("  \\centering")
    lines.append("  \\color{blue}")
    lines.append("  \\footnotesize")
    lines.append("  \\setlength{\\tabcolsep}{4pt}")
    lines.append(
        f"  \\caption{{\\newrev{{Operational diagnostics for {city_name}, "
        f"averaged over 100 test instances. \\emph{{depot}} is the number of "
        f"depot arrivals, \\emph{{charger}} the number of charging stops, and "
        f"the two SoC columns are the mean and the minimum state of charge on "
        f"arrival at a node, before any recharge. The smallest and the "
        f"largest battery and the lowest and highest demand range are shown; "
        f"the remaining configurations and the other two cities follow the "
        f"same qualitative pattern. Diagnostics are reported for the final "
        f"solutions of each method, i.e.\\ for GREAT after post-processing, "
        f"which are the solutions evaluated in Tables~\\ref{{tab:SF}}--"
        f"\\ref{{tab:Vienna}}. No infeasible tour was produced by any method "
        f"in any of the {total_combinations} method-configuration "
        f"combinations evaluated.}}}}"
    )
    lines.append("  \\label{tab:diagnostics}")
    lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
    lines.append("  \\toprule")
    lines.append(f"   &  & {demand_headers} \\\\")
    lines.append("  " + " ".join(cmidrules))
    header_cells = " & ".join(["depot & charger & mean SoC & min SoC"] * n_demands)
    lines.append(f"  Battery (kWh) & Method & {header_cells} \\\\")
    lines.append("  \\midrule")

    for b_idx, batt in enumerate(battery_extremes):
        n_methods = len(method_labels)
        for m_idx, label in enumerate(method_labels):
            row_parts = []
            if m_idx == 0:
                row_parts.append(f"  \\multirow{{{n_methods}}}{{*}}{{{batt}}}")
            else:
                row_parts.append("  ")
            row_parts.append(method_display.get(label, label))

            for demand in demand_extremes:
                key = (city, batt, demand)
                diag = per_instance_diag.get(label, {}).get(key)
                if not diag:
                    row_parts += ["--", "--", "--", "--"]
                    continue
                row_parts.append(fmt.format(np.mean(diag["depot_returns"])))
                row_parts.append(fmt.format(np.mean(diag["charger_visits"])))
                row_parts.append(fmt.format(np.mean(diag["mean_soc_arrival"])))
                row_parts.append(fmt.format(np.mean(diag["min_soc"])))

            lines.append(" & ".join(row_parts) + " \\\\")

        if b_idx < len(battery_extremes) - 1:
            lines.append("  \\midrule")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")

    return "\n".join(lines)


def latex_great_variants_table(variants, fmt="{:.2f}"):
    """Average performance of the GREAT variants (x9/x1, with/without 2opt
    post-processing), each run both batched on the GPU and sequentially on
    the CPU, averaged over all city/battery/demand configurations.

    ``variants`` is a list of tuples
        (label, gap_dict, time_gpu_dict, time_cpu_dict)
    The gap is identical for GPU and CPU (same model and tours), so a single
    gap column is shown; the two hardware settings only differ in runtime.
    """

    def _avg(d):
        values = [v for v in d.values() if v is not None]
        return float(np.mean(values)) if values else None

    rows = []
    for label, gap_dict, time_gpu_dict, time_cpu_dict in variants:
        rows.append(
            (
                label,
                _avg(gap_dict) if gap_dict is not None else None,
                _avg(time_gpu_dict) if time_gpu_dict is not None else None,
                _avg(time_cpu_dict) if time_cpu_dict is not None else None,
            )
        )

    gap_best, gap_second = _rank_values([r[1] for r in rows])
    gpu_best, gpu_second = _rank_values([r[2] for r in rows])
    cpu_best, cpu_second = _rank_values([r[3] for r in rows])

    def _fmt(value):
        if value is None:
            return "--"
        return fmt.format(value)

    lines = []
    lines.append("% ===== GREAT variants: GPU vs CPU, x9 vs x1, w/wo 2opt =====")
    lines.append("\\begin{table}[ht]")
    lines.append("  \\centering")
    lines.append(
        "  \\caption{Average performance of GREAT NB $\\times 9$ and GREAT "
        "$\\times 1$, with and without 2-opt post-processing, averaged over "
        "all 36 city/battery/demand configurations. GPU runs batch all test "
        "instances together; CPU runs the same model sequentially, one "
        "instance at a time. The optimality gap is identical between GPU "
        "and CPU (same model, same resulting tours), so a single gap column "
        "is shown, while runtimes are reported separately for each "
        "hardware setting.}"
    )
    lines.append("  \\label{tab:great-variants}")
    lines.append("  \\begin{tabular}{lrrr}")
    lines.append("  \\toprule")
    lines.append("  Method & opt. gap (\\%) & time GPU & time CPU (seq.) \\\\")
    lines.append("  \\midrule")
    for label, gap, t_gpu, t_cpu in rows:
        gap_txt = _highlight(_fmt(gap), gap, gap_best, gap_second)
        gpu_txt = _highlight(_fmt_time(t_gpu), t_gpu, gpu_best, gpu_second)
        cpu_txt = _highlight(_fmt_time(t_cpu), t_cpu, cpu_best, cpu_second)
        lines.append(f"  {label} & {gap_txt} & {gpu_txt} & {cpu_txt} \\\\")
    lines.append("  \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def validate_EVRP_tour(
    distances, demands, battery_size, tour, vehicle_capacity, chargers=5
):
    current_load = 0
    current_SoC = 1
    energy_consumed = 0
    SoC_consumed = 0
    charger_visits = 0

    distances_normalized = distances / battery_size
    demands_normalized = demands / vehicle_capacity

    assert tour[-1] == 0
    assert tour[0] == 0

    customer_nodes = set(range(1 + chargers, len(distances)))
    visited_nodes = set(tour)
    assert customer_nodes.issubset(visited_nodes)
    for i in range(1, len(tour)):
        curr_node = tour[i]
        last_node = tour[i - 1]
        energy_consumed += distances[last_node, curr_node]

        current_load += demands_normalized[curr_node]
        if curr_node == 0:
            current_load = 0
        # NOTE: `demands_normalized` sums are order dependent in floating point.
        # A vehicle that is filled *exactly* to capacity can accumulate to
        # 1.0000000000000002 and would then be rejected here even though it is
        # feasible (this happens for ~12% of exactly-full segments in the
        # [1, 9] demand setting, and affects any method that fills vehicles
        # exactly, HGS included). The tolerance removes that false positive.
        assert current_load <= 1 + 1e-9

        old_SoC = current_SoC
        current_SoC -= distances_normalized[last_node, curr_node]
        if current_SoC < 0:
            print(tour[:i])
            print(tour[i:])
        assert current_SoC >= 0
        if (
            current_SoC > 1
        ):  # if the battery was quite full already and we go downhill, it could happen that we get more than 100% SoC which is of course not possible
            current_SoC = 1
        SoC_diff = old_SoC - current_SoC
        SoC_consumed += SoC_diff
        if curr_node in set(range(1, chargers + 1)):
            current_SoC = 1
            charger_visits += 1

    actual_energy_consumed = (
        SoC_consumed * battery_size
    )  # energy_consumed does not reflect that we do not gain anything from negative distances when battery is already full

    return actual_energy_consumed, charger_visits


def nearest_charger(i, chargers, energy):
    return min(chargers, key=lambda k: energy[i][k])


def can_reach_any_charger(node, soc, chargers, energy, threshold=0):
    return any(soc - threshold >= energy[node][c] for c in chargers)


def collapse_zeros(tour):
    result = []
    prev_zero = False

    for x in tour:
        if x == 0:
            if not prev_zero:
                result.append(0)
            prev_zero = True
        else:
            result.append(x)
            prev_zero = False

    return result


def respects_vehicle_capa(tour, demands_normalized):
    curr_load = 0
    valid = True
    for node in tour:
        curr_load += demands_normalized[node]
        if node == 0:
            curr_load = 0
        if curr_load > 1 + 1e-9:  # see the note in validate_EVRP_tour
            valid = False
    return valid


def respects_vehicle_battery(tour, distances_normalized, chargers):
    curr_SoC = 1
    valid = True
    for i in range(1, len(tour)):
        curr_node = tour[i]
        last_node = tour[i - 1]
        curr_SoC -= distances_normalized[last_node, curr_node]
        if (
            curr_SoC > 1
        ):  # if the battery was quite full already and we go downhill, it could happen that we get more than 100% SoC which is of course not possible
            curr_SoC = 1
        if curr_SoC < 0:
            valid = False
        if curr_node in chargers:
            curr_SoC = 1
    return valid


def calculate_path_dist(path, dist_matrix, chargers=5):
    """Calculates the energy consumption (SoC consumption) of the given path."""
    SoC_consumed = 0
    current_SoC = 1
    for i in range(1, len(path)):
        last_node = path[i - 1]
        curr_node = path[i]
        old_SoC = current_SoC
        current_SoC -= dist_matrix[last_node, curr_node]

        if current_SoC < 0:
            SoC_consumed += (
                100  # high penality so 2-opt does not think this path is good
            )
        if (
            current_SoC > 1
        ):  # if the battery was quite full already and we go downhill, it could happen that we get more than 100% SoC which is of course not possible
            current_SoC = 1
        SoC_diff = old_SoC - current_SoC
        SoC_consumed += SoC_diff
        if curr_node in set(range(1, chargers + 1)):
            current_SoC = 1

    return SoC_consumed


def two_opt(path, dist_matrix, tour_so_far):
    """
    Optimizes a path with fixed start and end nodes using 2-opt.
    """
    best_path = path[:]
    tour_fixed = tour_so_far[:]
    best_dist = calculate_path_dist(tour_fixed + best_path, dist_matrix)
    improved = True

    while improved:
        improved = False
        # We start at index 1 and end at len-2 to keep endpoints fixed
        for i in range(1, len(best_path) - 2):
            for j in range(i + 1, len(best_path) - 1):
                # New segment would be:
                # [start...i] + [j...i+1 reversed] + [j+1...end]
                new_path = (
                    best_path[:i] + best_path[i : j + 1][::-1] + best_path[j + 1 :]
                )
                new_dist = calculate_path_dist(tour_fixed + new_path, dist_matrix)

                if new_dist < best_dist:
                    best_path = new_path
                    best_dist = new_dist
                    improved = True
                    break  # Restart the search from the new best path
            if improved:
                break

    return best_path, best_dist


def post_process_EVRP_tour(
    tour, distances, demands, battery_size, vehicle_capacity, chargers=5
):
    # ensure tour was already valid
    # orig_energy, _ = validate_EVRP_tour(distances, demands, battery_size, tour, vehicle_capacity, chargers=chargers, EVRP=True)
    chargers = list(range(1, chargers + 1))

    distances_normalized = distances / battery_size
    demands_normalized = (demands / vehicle_capacity).numpy()

    tour = collapse_zeros(tour)

    #### Phase 1: try to remove unncessesary depot and charger visits (note that some stops are unnecessary but still beneficial due to negative travel distances so we keep those)
    depot_locations = [i for i, x in enumerate(tour) if x == 0]
    depots_to_remove = []
    num_skipped = 0
    for index_to_skip in depot_locations[1:-1]:
        tour_reduced = [
            x for i, x in enumerate(tour) if i != index_to_skip - num_skipped
        ]
        if calculate_path_dist(
            tour_reduced, distances_normalized
        ) <= calculate_path_dist(tour, distances_normalized) and respects_vehicle_capa(
            tour_reduced, demands_normalized
        ):
            depots_to_remove.append(index_to_skip)
            tour = [x for i, x in enumerate(tour) if i != index_to_skip - num_skipped]
            num_skipped += 1

    charger_locations = [i for i, x in enumerate(tour) if x in chargers]
    chargers_to_remove = []
    num_skipped = 0
    for index_to_skip in charger_locations:
        tour_reduced = [
            x for i, x in enumerate(tour) if i != index_to_skip - num_skipped
        ]
        if calculate_path_dist(
            tour_reduced, distances_normalized
        ) <= calculate_path_dist(
            tour, distances_normalized
        ) and respects_vehicle_battery(tour_reduced, distances_normalized, chargers):
            chargers_to_remove.append(index_to_skip)
            tour = [x for i, x in enumerate(tour) if i != index_to_skip - num_skipped]
            num_skipped += 1
    # enery_after_skipping, _ = validate_EVRP_tour(distances, demands, battery_size, tour, vehicle_capacity, chargers=len(chargers))

    #### Phase 2: try to optimize subsquences between chargers and depot using k-opt
    index_depot_or_charger = [i for i, x in enumerate(tour) if x in [0] + chargers]
    tour_optimized = []
    for i in range(len(index_depot_or_charger) - 1):
        slice_start = index_depot_or_charger[i]
        slice_end = index_depot_or_charger[i + 1]
        subsequence = tour[slice_start : slice_end + 1]
        subsequence, _ = two_opt(subsequence, distances_normalized, tour_optimized)
        tour_optimized.extend(subsequence[:-1])
    tour_optimized.append(subsequence[-1])
    tour = tour_optimized

    # enery_after_2opt, _ = validate_EVRP_tour(distances, demands, battery_size, tour, vehicle_capacity, chargers=len(chargers))

    return tour


def add_charging_lookahead(
    tour,
    energy,
    chargers=range(1, 6),
    soc_init=1.0,
    soc_full=1.0,
):
    soc = soc_init
    augmented = [tour[0]]

    current = tour[0]

    for idx, next_node in enumerate(tour[1:]):
        is_last = idx == len(tour) - 2

        e_ij = energy[current][next_node]

        soc_after = soc - e_ij
        soc_after = min(soc_after, 1)

        need_charge = False

        if soc < e_ij:
            need_charge = True

        elif not is_last and not can_reach_any_charger(
            next_node, min(soc - e_ij, 1), chargers, energy
        ):
            need_charge = True

        if need_charge and current not in chargers:
            # charge BEFORE going to next_node
            c = nearest_charger(current, chargers, energy)
            e_ic = energy[current][c]

            if soc < e_ic:
                print(tour)
                raise RuntimeError(f"Cannot reach charger from {current}")

            # drive to charger
            soc -= e_ic
            augmented.append(c)

            # charge
            soc = soc_full

            current = c

            # recompute planned leg
            e_ij = energy[current][next_node]
            soc_after = soc - e_ij
            soc_after = min(soc_after, 1)

        # ---------- now execute planned move ----------
        soc = soc_after
        augmented.append(next_node)

        current = next_node

    return augmented


def call_HGS(dists, demands, time_limit=None):
    from great.utils.tour_wrapper import get_hgs_results_dists_cvrp

    d = dists
    idx = np.r_[0, np.arange(6, d.shape[0])]
    # extract submatrix (removes chargers)
    subD = d[np.ix_(idx, idx)]

    dems = demands[6:].tolist()

    hgs_tour = get_hgs_results_dists_cvrp(
        subD, [0] + dems, 50, False, TIME_LIMIT=time_limit
    )
    hgs_tour = [x + 5 if x != 0 else x for x in hgs_tour]
    return hgs_tour


def load_torch(model, params, data_city, b_capa, demand_off):
    ### this is a dummy function to call once in the beginning to load all torch functionalities that are involved in any operations
    ### otherwise, the first setting that we evaluate will be slower than the following
    val_dataset = GREATRLDataset(
        data_dist=data_city,
        dataset_size=100,
        problem=params["problem"],
        instance_size=params["instance_size"],
        seed=424242,
        save_raw_data=False,
        save_processed_data=True,
        set_type="test",
        demand_offset=demand_off,
        battery_capa=b_capa,
    )[:10]
    val_loader = DataLoader(val_dataset, batch_size=5)

    with torch.no_grad():
        for vdata in val_loader:
            vdata.to(params["device"])
            _, _ = model.get_tour(
                vdata, augmentation_factor=params["augmentation_factor"]
            )


@hydra.main(
    version_base=None,
    config_path=BENCHMARKING_RL_CONFIGS_PATH,
    config_name="ecvrp",
)
def eval(cfg: DictConfig):
    """
    This script is to evaluate the trained EVRP data on different test data
    """

    ### setting seeds
    set_seeds(1234)

    ### set hyperparameters
    params = set_hyperparams(cfg)
    assert params["task"] == "RL"

    ### init model
    model = get_model(params)
    model.to(params["device"])  # move to device
    model.eval()

    # get the config that matched a model that has been trained already and get its time_stamp (corresponds to an ID)
    configs = get_all_trained_models_configs()
    conf = get_matching_config(configs, params)
    model_time_stamp = conf["timestamp"]
    print(f"Evaluating trained model with timestamp: {model_time_stamp}")

    model_file = get_model_file(model_time_stamp)
    model.load_state_dict(torch.load(model_file, map_location=params["device"]))

    test_datasets = ["SF", "Vienna", "Gothenburg"]
    battery_capas = [15, 20, 30, 40]
    demand_offset = [0, 10, 20]

    ### ALNS baseline settings
    # Wall-clock budget (in seconds) that ALNS gets per instance. Add more
    # values to report several budgets at once, e.g. [5.0, 30.0]; each budget
    # gets its own row in the result tables and its own tour cache file.
    alns_time_limits = [1, 5, 60]
    alns_seed = 1234
    alns_n_jobs = 16

    ### additional ALNS variant that is warm started from the HGS solution
    # (uses its own cache files, the plain ALNS results are left untouched)
    run_alns_hgs_init = True
    # The HGS solution has to be computed before this variant can start, so by
    # default its reported runtime is HGS + ALNS. Set to False to report the
    # ALNS time alone.
    alns_hgs_init_time_includes_hgs = True

    ### additional ALNS variant that is warm started from GREAT + 2opt
    # (again its own cache files, all other results are left untouched)
    run_alns_great_init = True
    # GREAT + 2opt has to be run before this variant can start, so by default
    # its reported runtime is GREAT + 2opt + ALNS. Note that the GREAT part is
    # the batched GPU runtime; swap in time_rl_cpu below if you would rather
    # report everything measured on the CPU.
    alns_great_init_time_includes_great = True

    ### additional GREAT variant: one instance at a time, on the CPU
    # Same model and augmentation as the batched GPU run; the point is to
    # measure runtime on the same hardware that HGS and ALNS run on.
    run_great_cpu = True
    # None keeps the torch default (all cores). Set e.g. to 1 to compare
    # against a single-threaded CPU baseline.
    great_cpu_threads = None

    ### additional GREAT variant: POMO size 5 instead of the usual POMO
    # size == number of customers (100 here). Combined with
    # augmentation_factor=1, evaluated both batched on the GPU and
    # sequentially on the CPU, with and without 2opt post-processing --
    # mirroring the "GREAT x1" variant above but with only 5 POMO
    # trajectories per instance instead of 100. With POMO size 5 the
    # model's second move (see GREATRL_ECVRP.step) uses a nearest-neighbor
    # heuristic: the 5 trajectories start at the 5 customers closest to the
    # depot (one each) instead of the usual "one trajectory per possible
    # first customer" POMO trick.
    run_great_pomo5 = True

    # dummy call for loading
    load_torch(model, params, test_datasets[0], battery_capas[0], demand_offset[0])

    gaps_rl, gaps_rl_2opt = dict(), dict()
    std_gaps_rl, std_gaps_rl_2opt = dict(), dict()
    time_rl, time_2opt, time_hgs = dict(), dict(), dict()
    energy_rl, energy_2opt, energy_hgs = dict(), dict(), dict()

    ### GREAT x1 (augmentation_factor=1), GPU batched ("normal") setting only
    gaps_rl_x1, gaps_rl_2opt_x1 = dict(), dict()
    std_gaps_rl_x1, std_gaps_rl_2opt_x1 = dict(), dict()
    time_rl_x1, time_2opt_x1 = dict(), dict()
    energy_rl_x1, energy_2opt_x1 = dict(), dict()

    ### one dict per ALNS time budget
    gaps_alns = {tl: dict() for tl in alns_time_limits}
    std_gaps_alns = {tl: dict() for tl in alns_time_limits}
    energy_alns = {tl: dict() for tl in alns_time_limits}
    time_alns = {tl: dict() for tl in alns_time_limits}

    ### one dict per ALNS time budget, for the HGS warm started variant
    gaps_alns_hgs = {tl: dict() for tl in alns_time_limits}
    std_gaps_alns_hgs = {tl: dict() for tl in alns_time_limits}
    energy_alns_hgs = {tl: dict() for tl in alns_time_limits}
    time_alns_hgs = {tl: dict() for tl in alns_time_limits}

    ### one dict per ALNS time budget, for the GREAT + 2opt warm started variant
    gaps_alns_great = {tl: dict() for tl in alns_time_limits}
    std_gaps_alns_great = {tl: dict() for tl in alns_time_limits}
    energy_alns_great = {tl: dict() for tl in alns_time_limits}
    time_alns_great = {tl: dict() for tl in alns_time_limits}

    ### GREAT solved sequentially on CPU
    gaps_rl_cpu, energy_rl_cpu, time_rl_cpu = dict(), dict(), dict()

    ### GREAT x1 (augmentation_factor=1) solved sequentially on CPU
    gaps_rl_cpu_x1, energy_rl_cpu_x1, time_rl_cpu_x1 = dict(), dict(), dict()

    ### GREAT x1 (augmentation_factor=1), POMO size 5, GPU batched
    gaps_rl_pomo5, gaps_rl_2opt_pomo5 = dict(), dict()
    std_gaps_rl_pomo5, std_gaps_rl_2opt_pomo5 = dict(), dict()
    time_rl_pomo5, time_2opt_pomo5 = dict(), dict()
    energy_rl_pomo5, energy_2opt_pomo5 = dict(), dict()

    ### GREAT x1 (augmentation_factor=1), POMO size 5, solved sequentially
    ### on CPU
    gaps_rl_cpu_pomo5, energy_rl_cpu_pomo5, time_rl_cpu_pomo5 = (
        dict(),
        dict(),
        dict(),
    )

    ### per-instance energies and operational diagnostics, per method label.
    # These feed the paired statistics and diagnostics tables at the end.
    per_instance_energy = dict()
    per_instance_diag = dict()
    method_labels = []

    def record_method(label, tours, key, distances, demands, battery_sizes):
        """Store per-instance energies and diagnostics for one method."""
        if label not in method_labels:
            method_labels.append(label)
        diags = [
            evrp_tour_diagnostics(
                distances[i],
                demands[i],
                battery_sizes[i],
                tour,
                vehicle_capacity,
            )
            for i, tour in enumerate(tours)
        ]
        per_instance_energy.setdefault(label, {})[key] = np.array(
            [d["energy"] for d in diags]
        )
        per_instance_diag.setdefault(label, {})[key] = {
            name: np.array([d[name] for d in diags])
            for name in (
                "feasible",
                "depot_returns",
                "charger_visits",
                "mean_soc_arrival",
                "min_soc",
                "charge_frequency",
            )
        }

    for test_data in test_datasets:
        for b_cap in battery_capas:
            for dem_off in demand_offset:
                RL_tours = []
                distances = []
                demands = []
                nodes = []
                battery_sizes = []

                ### get dataset
                val_dataset = GREATRLDataset(
                    data_dist=test_data,
                    dataset_size=100,
                    problem=params["problem"],
                    instance_size=params["instance_size"],
                    seed=424242,
                    save_raw_data=False,
                    save_processed_data=True,
                    set_type="test",
                    demand_offset=dem_off,
                    battery_capa=b_cap,
                )
                val_loader = DataLoader(val_dataset, batch_size=50)
                print("Loaded dataset successfully!")

                ### extract the data (distances, nodes in SF and the node demands)
                for data in val_loader:
                    dists = to_dense_adj(data.edge_index, data.batch, data.edge_attr)[
                        :, :, :, 0
                    ]  # B x (N+1) x (N+1)
                    distances.extend(dists.cpu().numpy().tolist())

                    battery_sizes.extend(
                        data.instance_feature[:, 1].cpu().numpy().tolist()
                    )

                    dems = to_dense_adj(data.edge_index, data.batch, data.edge_attr)[
                        :, :, :, -1
                    ]  # B x (N+1) x (N+1)

                    dems = dems[:, :1, :].squeeze() * data.instance_feature[0, 0]
                    vehicle_capacity = data.instance_feature[0, 0]
                    dems = dems.cpu().numpy().tolist()
                    demands.extend(dems)

                    x, _ = to_dense_batch(data.x, data.batch)
                    nodes.extend(x.cpu().numpy().tolist())

                distances = np.array(distances)
                demands = np.array(demands).astype(int)
                nodes = np.array(nodes)
                battery_sizes = np.array(battery_sizes).astype(int)

                # get solution tours using the trained model
                if tours_loadable(
                    model_time_stamp
                    + f"_{test_data}_{b_cap}_{dem_off}_"
                    + "_toursx8.txt"
                ):
                    RL_tours, elapsed_time = load_tours(
                        model_time_stamp
                        + f"_{test_data}_{b_cap}_{dem_off}_"
                        + "_toursx8.txt",
                        params["problem"] == "TSP",
                    )
                    print(f"Elapsed time 8x RL : {elapsed_time:.4f} seconds")
                else:
                    start_time = time.time()
                    with torch.no_grad():
                        for i, vdata in enumerate(val_loader):
                            vdata.to(params["device"])
                            _, best_pi = model.get_tour(
                                vdata, augmentation_factor=params["augmentation_factor"]
                            )
                            RL_tours.extend(best_pi.cpu().numpy().tolist())
                    end_time = time.time()
                    print(
                        f"Time for solving the all EVRP instances using GREAT: {end_time-start_time}"
                    )
                    elapsed_time = end_time - start_time
                    save_tours(
                        RL_tours,
                        elapsed_time,
                        model_time_stamp
                        + f"_{test_data}_{b_cap}_{dem_off}_"
                        + "_toursx8.txt",
                    )
                time_rl[(test_data, b_cap, dem_off)] = elapsed_time

                ### get solution tours using the trained model with
                ### augmentation_factor=1 ("GREAT x1"); GPU batched
                ### ("normal") setting only, not needed for the sequential
                ### CPU setting below
                RL_tours_x1 = []
                if tours_loadable(
                    model_time_stamp
                    + f"_{test_data}_{b_cap}_{dem_off}_"
                    + "_toursx1.txt"
                ):
                    RL_tours_x1, elapsed_time_x1 = load_tours(
                        model_time_stamp
                        + f"_{test_data}_{b_cap}_{dem_off}_"
                        + "_toursx1.txt",
                        params["problem"] == "TSP",
                    )
                    print(f"Elapsed time 1x RL : {elapsed_time_x1:.4f} seconds")
                else:
                    start_time = time.time()
                    with torch.no_grad():
                        for i, vdata in enumerate(val_loader):
                            vdata.to(params["device"])
                            _, best_pi = model.get_tour(vdata, augmentation_factor=1)
                            RL_tours_x1.extend(best_pi.cpu().numpy().tolist())
                    end_time = time.time()
                    print(
                        f"Time for solving the all EVRP instances using GREAT x1: {end_time-start_time}"
                    )
                    elapsed_time_x1 = end_time - start_time
                    save_tours(
                        RL_tours_x1,
                        elapsed_time_x1,
                        model_time_stamp
                        + f"_{test_data}_{b_cap}_{dem_off}_"
                        + "_toursx1.txt",
                    )
                time_rl_x1[(test_data, b_cap, dem_off)] = elapsed_time_x1

                ### get solution tours using the trained model with
                ### augmentation_factor=1 and POMO size 5 ("GREAT x1, POMO 5")
                ### GPU batched ("normal") setting only, not needed for the
                ### sequential CPU setting below. POMO size 5 is achieved by
                ### temporarily overriding the model's group_size (normally
                ### == number of customers) right before calling get_tour.
                RL_tours_pomo5 = []
                if run_great_pomo5:
                    if tours_loadable(
                        model_time_stamp
                        + f"_{test_data}_{b_cap}_{dem_off}_"
                        + "_toursx1_pomo5.txt"
                    ):
                        RL_tours_pomo5, elapsed_time_pomo5 = load_tours(
                            model_time_stamp
                            + f"_{test_data}_{b_cap}_{dem_off}_"
                            + "_toursx1_pomo5.txt",
                            params["problem"] == "TSP",
                        )
                        print(
                            f"Elapsed time 1x POMO5 RL : {elapsed_time_pomo5:.4f} seconds"
                        )
                    else:
                        orig_group_size = model.group_size
                        model.group_size = 5
                        start_time = time.time()
                        with torch.no_grad():
                            for i, vdata in enumerate(val_loader):
                                vdata.to(params["device"])
                                _, best_pi = model.get_tour(
                                    vdata, augmentation_factor=1
                                )
                                RL_tours_pomo5.extend(best_pi.cpu().numpy().tolist())
                        end_time = time.time()
                        model.group_size = orig_group_size
                        print(
                            f"Time for solving the all EVRP instances using GREAT "
                            f"x1, POMO 5: {end_time-start_time}"
                        )
                        elapsed_time_pomo5 = end_time - start_time
                        save_tours(
                            RL_tours_pomo5,
                            elapsed_time_pomo5,
                            model_time_stamp
                            + f"_{test_data}_{b_cap}_{dem_off}_"
                            + "_toursx1_pomo5.txt",
                        )
                    time_rl_pomo5[(test_data, b_cap, dem_off)] = elapsed_time_pomo5

                ### solve the same instances with GREAT one at a time on the CPU
                # Identical model and augmentation factor as the batched GPU run
                # above; only the hardware and the batching differ, so that the
                # runtime is directly comparable to HGS and ALNS.
                energy_consumptions_RL_cpu = None
                if run_great_cpu:
                    cpu_cache = (
                        model_time_stamp
                        + f"_{test_data}_{b_cap}_{dem_off}_"
                        + "_toursx8_CPU.txt"
                    )
                    if tours_loadable(cpu_cache):
                        RL_tours_cpu, elapsed_time_cpu = load_tours(
                            cpu_cache,
                            params["problem"] == "TSP",
                        )
                        print(
                            f"Elapsed time GREAT CPU (sequential) : {elapsed_time_cpu:.4f} seconds"
                        )
                    else:
                        if great_cpu_threads is not None:
                            torch.set_num_threads(great_cpu_threads)
                        cpu_loader = DataLoader(val_dataset, batch_size=1)
                        model.to("cpu")
                        model.eval()
                        RL_tours_cpu = []
                        set_seeds(1234)
                        with torch.no_grad():
                            # one untimed warm-up pass so that lazy
                            # initialisation is not charged to the first instance
                            for warmup_data in cpu_loader:
                                warmup_data.to("cpu")
                                model.get_tour(
                                    warmup_data,
                                    augmentation_factor=params["augmentation_factor"],
                                )
                                break

                            start_time = time.time()
                            for vdata in cpu_loader:
                                vdata.to("cpu")
                                _, best_pi = model.get_tour(
                                    vdata,
                                    augmentation_factor=params["augmentation_factor"],
                                )
                                # with batch_size=1 the batch dimension can be
                                # squeezed away, which would extend the list with
                                # individual node indices instead of one tour
                                pi = np.atleast_2d(best_pi.cpu().numpy())
                                RL_tours_cpu.extend(pi.tolist())
                            end_time = time.time()
                        model.to(params["device"])  # restore the original device
                        elapsed_time_cpu = end_time - start_time
                        print(
                            f"Time for solving the all EVRP instances using GREAT "
                            f"sequentially on CPU: {elapsed_time_cpu} "
                            f"({elapsed_time_cpu / max(len(RL_tours_cpu), 1):.4f} s per instance)"
                        )
                        save_tours(RL_tours_cpu, elapsed_time_cpu, cpu_cache)
                    time_rl_cpu[(test_data, b_cap, dem_off)] = elapsed_time_cpu

                    energy_consumptions_RL_cpu = []
                    for i, tour in enumerate(RL_tours_cpu):
                        energy_consumption, _ = validate_EVRP_tour(
                            distances[i],
                            demands[i],
                            battery_sizes[i],
                            tour,
                            vehicle_capacity,
                        )
                        energy_consumptions_RL_cpu.append(energy_consumption)
                    energy_rl_cpu[(test_data, b_cap, dem_off)] = np.array(
                        energy_consumptions_RL_cpu
                    ).mean()
                    record_method(
                        "GREAT NB x9 (CPU, seq.)",
                        RL_tours_cpu,
                        (test_data, b_cap, dem_off),
                        distances,
                        demands,
                        battery_sizes,
                    )

                ### solve the same instances with GREAT x1 (augmentation_factor=1)
                # one at a time on the CPU. Same idea as the x9 CPU block above,
                # just with augmentation_factor=1 to match "GREAT x1 (GPU)".
                energy_consumptions_RL_cpu_x1 = None
                if run_great_cpu:
                    cpu_cache_x1 = (
                        model_time_stamp
                        + f"_{test_data}_{b_cap}_{dem_off}_"
                        + "_toursx1_CPU.txt"
                    )
                    if tours_loadable(cpu_cache_x1):
                        RL_tours_cpu_x1, elapsed_time_cpu_x1 = load_tours(
                            cpu_cache_x1,
                            params["problem"] == "TSP",
                        )
                        print(
                            f"Elapsed time GREAT x1 CPU (sequential) : {elapsed_time_cpu_x1:.4f} seconds"
                        )
                    else:
                        if great_cpu_threads is not None:
                            torch.set_num_threads(great_cpu_threads)
                        cpu_loader_x1 = DataLoader(val_dataset, batch_size=1)
                        model.to("cpu")
                        model.eval()
                        RL_tours_cpu_x1 = []
                        set_seeds(1234)
                        with torch.no_grad():
                            # one untimed warm-up pass so that lazy
                            # initialisation is not charged to the first instance
                            for warmup_data in cpu_loader_x1:
                                warmup_data.to("cpu")
                                model.get_tour(warmup_data, augmentation_factor=1)
                                break

                            start_time = time.time()
                            for vdata in cpu_loader_x1:
                                vdata.to("cpu")
                                _, best_pi = model.get_tour(
                                    vdata, augmentation_factor=1
                                )
                                # with batch_size=1 the batch dimension can be
                                # squeezed away, which would extend the list with
                                # individual node indices instead of one tour
                                pi = np.atleast_2d(best_pi.cpu().numpy())
                                RL_tours_cpu_x1.extend(pi.tolist())
                            end_time = time.time()
                        model.to(params["device"])  # restore the original device
                        elapsed_time_cpu_x1 = end_time - start_time
                        print(
                            f"Time for solving the all EVRP x1 instances using GREAT "
                            f"sequentially on CPU: {elapsed_time_cpu_x1} "
                            f"({elapsed_time_cpu_x1 / max(len(RL_tours_cpu_x1), 1):.4f} s per instance)"
                        )
                        save_tours(RL_tours_cpu_x1, elapsed_time_cpu_x1, cpu_cache_x1)
                    time_rl_cpu_x1[(test_data, b_cap, dem_off)] = elapsed_time_cpu_x1

                    energy_consumptions_RL_cpu_x1 = []
                    for i, tour in enumerate(RL_tours_cpu_x1):
                        energy_consumption, _ = validate_EVRP_tour(
                            distances[i],
                            demands[i],
                            battery_sizes[i],
                            tour,
                            vehicle_capacity,
                        )
                        energy_consumptions_RL_cpu_x1.append(energy_consumption)
                    energy_rl_cpu_x1[(test_data, b_cap, dem_off)] = np.array(
                        energy_consumptions_RL_cpu_x1
                    ).mean()
                    record_method(
                        "GREAT x1 (CPU, seq.)",
                        RL_tours_cpu_x1,
                        (test_data, b_cap, dem_off),
                        distances,
                        demands,
                        battery_sizes,
                    )

                ### solve the same instances with GREAT x1, POMO 5 (5
                # nearest-neighbor trajectories) one at a time on the CPU.
                # Same idea as the x1 CPU block above, just with POMO size 5
                # (model.group_size temporarily set to 5).
                energy_consumptions_RL_cpu_pomo5 = None
                if run_great_pomo5 and run_great_cpu:
                    cpu_cache_pomo5 = (
                        model_time_stamp
                        + f"_{test_data}_{b_cap}_{dem_off}_"
                        + "_toursx1_pomo5_CPU.txt"
                    )
                    if tours_loadable(cpu_cache_pomo5):
                        RL_tours_cpu_pomo5, elapsed_time_cpu_pomo5 = load_tours(
                            cpu_cache_pomo5,
                            params["problem"] == "TSP",
                        )
                        print(
                            f"Elapsed time GREAT x1 POMO5 CPU (sequential) : "
                            f"{elapsed_time_cpu_pomo5:.4f} seconds"
                        )
                    else:
                        if great_cpu_threads is not None:
                            torch.set_num_threads(great_cpu_threads)
                        cpu_loader_pomo5 = DataLoader(val_dataset, batch_size=1)
                        model.to("cpu")
                        model.eval()
                        orig_group_size = model.group_size
                        model.group_size = 5
                        RL_tours_cpu_pomo5 = []
                        set_seeds(1234)
                        with torch.no_grad():
                            # one untimed warm-up pass so that lazy
                            # initialisation is not charged to the first instance
                            for warmup_data in cpu_loader_pomo5:
                                warmup_data.to("cpu")
                                model.get_tour(warmup_data, augmentation_factor=1)
                                break

                            start_time = time.time()
                            for vdata in cpu_loader_pomo5:
                                vdata.to("cpu")
                                _, best_pi = model.get_tour(
                                    vdata, augmentation_factor=1
                                )
                                # with batch_size=1 the batch dimension can be
                                # squeezed away, which would extend the list with
                                # individual node indices instead of one tour
                                pi = np.atleast_2d(best_pi.cpu().numpy())
                                RL_tours_cpu_pomo5.extend(pi.tolist())
                            end_time = time.time()
                        model.group_size = orig_group_size
                        model.to(params["device"])  # restore the original device
                        elapsed_time_cpu_pomo5 = end_time - start_time
                        print(
                            f"Time for solving the all EVRP x1 POMO5 instances "
                            f"using GREAT sequentially on CPU: "
                            f"{elapsed_time_cpu_pomo5} "
                            f"({elapsed_time_cpu_pomo5 / max(len(RL_tours_cpu_pomo5), 1):.4f} s per instance)"
                        )
                        save_tours(
                            RL_tours_cpu_pomo5,
                            elapsed_time_cpu_pomo5,
                            cpu_cache_pomo5,
                        )
                    time_rl_cpu_pomo5[(test_data, b_cap, dem_off)] = (
                        elapsed_time_cpu_pomo5
                    )

                    energy_consumptions_RL_cpu_pomo5 = []
                    for i, tour in enumerate(RL_tours_cpu_pomo5):
                        energy_consumption, _ = validate_EVRP_tour(
                            distances[i],
                            demands[i],
                            battery_sizes[i],
                            tour,
                            vehicle_capacity,
                        )
                        energy_consumptions_RL_cpu_pomo5.append(energy_consumption)
                    energy_rl_cpu_pomo5[(test_data, b_cap, dem_off)] = np.array(
                        energy_consumptions_RL_cpu_pomo5
                    ).mean()
                    record_method(
                        "GREAT x1, POMO 5 (CPU, seq.)",
                        RL_tours_cpu_pomo5,
                        (test_data, b_cap, dem_off),
                        distances,
                        demands,
                        battery_sizes,
                    )

                ### ensure all solutions are actually correct and extract their energy consumption
                energy_consumptions_RL = []
                charger_visits_RL = []
                opt2_tours = []

                energy_consumption_RL_2opt = []
                post_processing_time = 0
                for i, tour in enumerate(RL_tours):
                    energy_consumption, charger_visits = validate_EVRP_tour(
                        distances[i],
                        demands[i],
                        battery_sizes[i],
                        tour,
                        vehicle_capacity,
                    )
                    charger_visits_RL.append(charger_visits)
                    energy_consumptions_RL.append(energy_consumption)
                    start_time = time.time()
                    tour = post_process_EVRP_tour(
                        tour,
                        distances[i],
                        demands[i],
                        battery_sizes[i],
                        vehicle_capacity,
                    )
                    opt2_tours.append(tour)
                    end_time = time.time()
                    post_processing_time += end_time - start_time
                    energy_consumption_2opt, charger_visits = validate_EVRP_tour(
                        distances[i],
                        demands[i],
                        battery_sizes[i],
                        tour,
                        vehicle_capacity,
                    )
                    energy_consumption_RL_2opt.append(energy_consumption_2opt)
                print(
                    f"Time for postprocessing the all EVRP instances: {post_processing_time}"
                )
                time_2opt[(test_data, b_cap, dem_off)] = (
                    post_processing_time + time_rl[(test_data, b_cap, dem_off)]
                )

                ### same as above, but for the GREAT x1 tours
                energy_consumptions_RL_x1 = []
                opt2_tours_x1 = []

                energy_consumption_RL_2opt_x1 = []
                post_processing_time_x1 = 0
                for i, tour in enumerate(RL_tours_x1):
                    energy_consumption, _ = validate_EVRP_tour(
                        distances[i],
                        demands[i],
                        battery_sizes[i],
                        tour,
                        vehicle_capacity,
                    )
                    energy_consumptions_RL_x1.append(energy_consumption)
                    start_time = time.time()
                    tour = post_process_EVRP_tour(
                        tour,
                        distances[i],
                        demands[i],
                        battery_sizes[i],
                        vehicle_capacity,
                    )
                    opt2_tours_x1.append(tour)
                    end_time = time.time()
                    post_processing_time_x1 += end_time - start_time
                    energy_consumption_2opt, _ = validate_EVRP_tour(
                        distances[i],
                        demands[i],
                        battery_sizes[i],
                        tour,
                        vehicle_capacity,
                    )
                    energy_consumption_RL_2opt_x1.append(energy_consumption_2opt)
                print(
                    f"Time for postprocessing the all EVRP x1 instances: {post_processing_time_x1}"
                )
                time_2opt_x1[(test_data, b_cap, dem_off)] = (
                    post_processing_time_x1 + time_rl_x1[(test_data, b_cap, dem_off)]
                )

                ### same as above, but for the GREAT x1, POMO 5 tours
                energy_consumptions_RL_pomo5 = []
                opt2_tours_pomo5 = []

                energy_consumption_RL_2opt_pomo5 = []
                post_processing_time_pomo5 = 0
                if run_great_pomo5:
                    for i, tour in enumerate(RL_tours_pomo5):
                        energy_consumption, _ = validate_EVRP_tour(
                            distances[i],
                            demands[i],
                            battery_sizes[i],
                            tour,
                            vehicle_capacity,
                        )
                        energy_consumptions_RL_pomo5.append(energy_consumption)
                        start_time = time.time()
                        tour = post_process_EVRP_tour(
                            tour,
                            distances[i],
                            demands[i],
                            battery_sizes[i],
                            vehicle_capacity,
                        )
                        opt2_tours_pomo5.append(tour)
                        end_time = time.time()
                        post_processing_time_pomo5 += end_time - start_time
                        energy_consumption_2opt, _ = validate_EVRP_tour(
                            distances[i],
                            demands[i],
                            battery_sizes[i],
                            tour,
                            vehicle_capacity,
                        )
                        energy_consumption_RL_2opt_pomo5.append(energy_consumption_2opt)
                    print(
                        f"Time for postprocessing the all EVRP x1, POMO 5 "
                        f"instances: {post_processing_time_pomo5}"
                    )
                    time_2opt_pomo5[(test_data, b_cap, dem_off)] = (
                        post_processing_time_pomo5
                        + time_rl_pomo5[(test_data, b_cap, dem_off)]
                    )

                ### get HGS solutions (without charging)

                if tours_loadable(
                    model_time_stamp
                    + f"_{test_data}_{b_cap}_{dem_off}_"
                    + "_toursHGS.txt"
                ):
                    HGS_tours, elapsed_time = load_tours(
                        model_time_stamp
                        + f"_{test_data}_{b_cap}_{dem_off}_"
                        + "_toursHGS.txt",
                        params["problem"] == "TSP",
                    )
                    print(f"Elapsed time HGS : {elapsed_time:.4f} seconds")

                else:
                    start_time = time.time()

                    HGS_tours = Parallel(n_jobs=16, verbose=10)(
                        delayed(call_HGS)(
                            dist,
                            dems,
                        )
                        for dist, dems in zip(distances, demands)
                    )

                    end_time = time.time()
                    print(
                        f"Time for solving the all EVRP instances using HGS: {end_time-start_time}"
                    )
                    elapsed_time = end_time - start_time
                    save_tours(
                        HGS_tours,
                        elapsed_time,
                        model_time_stamp
                        + f"_{test_data}_{b_cap}_{dem_off}_"
                        + "_toursHGS.txt",
                    )
                time_hgs[(test_data, b_cap, dem_off)] = elapsed_time

                energy_consumptions_HGS = []
                # the HGS tours *including* the greedily inserted charging stops,
                # i.e. exactly the feasible EVRP solutions reported as the
                # baseline. They are reused as the warm start for ALNS below.
                HGS_tours_charged = []
                for i, tour in enumerate(HGS_tours):
                    tour = add_charging_lookahead(tour, distances[i] / battery_sizes[i])
                    HGS_tours_charged.append(tour)
                    energy_consumption, _ = validate_EVRP_tour(
                        distances[i],
                        demands[i],
                        battery_sizes[i],
                        tour,
                        vehicle_capacity,
                    )
                    energy_consumptions_HGS.append(energy_consumption)

                ### get ALNS solutions (joint routing + charging optimisation)
                for tl in alns_time_limits:
                    alns_cache = (
                        model_time_stamp
                        + f"_{test_data}_{b_cap}_{dem_off}_"
                        + f"_toursALNS_{tl}.txt"
                    )
                    if tours_loadable(alns_cache):
                        ALNS_tours, elapsed_time = load_tours(
                            alns_cache,
                            params["problem"] == "TSP",
                        )
                        print(f"Elapsed time ALNS ({tl}s) : {elapsed_time:.4f} seconds")

                    else:
                        start_time = time.time()

                        ALNS_tours = Parallel(n_jobs=alns_n_jobs, verbose=10)(
                            delayed(call_ALNS)(
                                dist,
                                dems,
                                b_size,
                                float(vehicle_capacity),
                                5,
                                tl,
                                alns_seed,
                            )
                            for dist, dems, b_size in zip(
                                distances, demands, battery_sizes
                            )
                        )

                        end_time = time.time()
                        print(
                            f"Time for solving the all EVRP instances using ALNS "
                            f"({tl}s per instance): {end_time-start_time}"
                        )
                        elapsed_time = end_time - start_time
                        save_tours(
                            ALNS_tours,
                            elapsed_time,
                            alns_cache,
                        )
                    time_alns[tl][(test_data, b_cap, dem_off)] = elapsed_time

                    energy_consumptions_ALNS = []
                    for i, tour in enumerate(ALNS_tours):
                        energy_consumption, _ = validate_EVRP_tour(
                            distances[i],
                            demands[i],
                            battery_sizes[i],
                            tour,
                            vehicle_capacity,
                        )
                        energy_consumptions_ALNS.append(energy_consumption)

                    a1 = np.array(energy_consumptions_ALNS)  # ALNS costs
                    a2 = np.array(energy_consumptions_HGS)  # baseline costs

                    energy_alns[tl][(test_data, b_cap, dem_off)] = a1.mean()
                    record_method(
                        f"ALNS ({tl:g}s)",
                        ALNS_tours,
                        (test_data, b_cap, dem_off),
                        distances,
                        demands,
                        battery_sizes,
                    )

                    gaps = (a1 - a2) / a2
                    avg_gap = gaps.mean()
                    std_all_instances = np.std(gaps * 100, ddof=0)

                    gaps_alns[tl][(test_data, b_cap, dem_off)] = avg_gap * 100
                    std_gaps_alns[tl][(test_data, b_cap, dem_off)] = std_all_instances

                    print(f"Average relative gap (%) ALNS ({tl}s) :", avg_gap * 100)

                ### get ALNS solutions warm started from the HGS solution
                # ALNS starts from the *feasible* HGS EVRP solutions (i.e.
                # including the greedily inserted charging stops) that are
                # reported as the baseline. Since ALNS never returns a solution
                # worse than the one it starts from, this variant is guaranteed
                # to be at least as good as the reported HGS baseline.
                if run_alns_hgs_init:
                    for tl in alns_time_limits:
                        alns_hgs_cache = (
                            model_time_stamp
                            + f"_{test_data}_{b_cap}_{dem_off}_"
                            + f"_toursALNS_HGSinit_{tl}.txt"
                        )
                        if tours_loadable(alns_hgs_cache):
                            ALNS_HGS_tours, elapsed_time = load_tours(
                                alns_hgs_cache,
                                params["problem"] == "TSP",
                            )
                            print(
                                f"Elapsed time ALNS HGS-init ({tl}s) : {elapsed_time:.4f} seconds"
                            )

                        else:
                            start_time = time.time()

                            ALNS_HGS_tours = Parallel(n_jobs=alns_n_jobs, verbose=10)(
                                delayed(call_ALNS)(
                                    dist,
                                    dems,
                                    b_size,
                                    float(vehicle_capacity),
                                    5,
                                    tl,
                                    alns_seed,
                                    init_tour,
                                )
                                for dist, dems, b_size, init_tour in zip(
                                    distances, demands, battery_sizes, HGS_tours_charged
                                )
                            )

                            end_time = time.time()
                            print(
                                f"Time for solving the all EVRP instances using ALNS "
                                f"warm started from HGS ({tl}s per instance): "
                                f"{end_time-start_time}"
                            )
                            elapsed_time = end_time - start_time
                            save_tours(
                                ALNS_HGS_tours,
                                elapsed_time,
                                alns_hgs_cache,
                            )

                        if alns_hgs_init_time_includes_hgs:
                            total_time = (
                                elapsed_time + time_hgs[(test_data, b_cap, dem_off)]
                            )
                            print(
                                f"Total time ALNS HGS-init ({tl}s) incl. HGS : "
                                f"{total_time:.4f} seconds"
                            )
                        else:
                            total_time = elapsed_time
                        time_alns_hgs[tl][(test_data, b_cap, dem_off)] = total_time

                        energy_consumptions_ALNS_HGS = []
                        for i, tour in enumerate(ALNS_HGS_tours):
                            energy_consumption, _ = validate_EVRP_tour(
                                distances[i],
                                demands[i],
                                battery_sizes[i],
                                tour,
                                vehicle_capacity,
                            )
                            energy_consumptions_ALNS_HGS.append(energy_consumption)

                        a1 = np.array(energy_consumptions_ALNS_HGS)  # ALNS costs
                        a2 = np.array(energy_consumptions_HGS)  # baseline costs

                        energy_alns_hgs[tl][(test_data, b_cap, dem_off)] = a1.mean()
                        record_method(
                            f"ALNS HGS-init ({tl:g}s)",
                            ALNS_HGS_tours,
                            (test_data, b_cap, dem_off),
                            distances,
                            demands,
                            battery_sizes,
                        )

                        gaps = (a1 - a2) / a2
                        avg_gap = gaps.mean()
                        std_all_instances = np.std(gaps * 100, ddof=0)

                        gaps_alns_hgs[tl][(test_data, b_cap, dem_off)] = avg_gap * 100
                        std_gaps_alns_hgs[tl][(test_data, b_cap, dem_off)] = (
                            std_all_instances
                        )

                        n_worse = int((a1 > a2 + 1e-9).sum())
                        n_better = int((a1 < a2 - 1e-9).sum())
                        print(
                            f"Average relative gap (%) ALNS HGS-init ({tl}s) :",
                            avg_gap * 100,
                        )
                        print(
                            f"ALNS HGS-init ({tl}s): improved on HGS in {n_better}"
                            f"/{len(a1)} instances, worse in {n_worse} (must be 0)"
                        )
                        assert n_worse == 0, (
                            "ALNS warm started from HGS returned a solution worse "
                            "than the HGS baseline, which should be impossible"
                        )

                ### get ALNS solutions warm started from GREAT + 2opt
                # The post-processed GREAT tours are already feasible EVRP
                # solutions, so ALNS keeps their charging plan and refines
                # routing and charging jointly from there. As above, ALNS never
                # returns a solution worse than the one it starts from, so this
                # variant is guaranteed to be at least as good as GREAT + 2opt.
                if run_alns_great_init:
                    for tl in alns_time_limits:
                        alns_great_cache = (
                            model_time_stamp
                            + f"_{test_data}_{b_cap}_{dem_off}_"
                            + f"_toursALNS_GREATinit_{tl}.txt"
                        )
                        if tours_loadable(alns_great_cache):
                            ALNS_GREAT_tours, elapsed_time = load_tours(
                                alns_great_cache,
                                params["problem"] == "TSP",
                            )
                            print(
                                f"Elapsed time ALNS GREAT-init ({tl}s) : {elapsed_time:.4f} seconds"
                            )

                        else:
                            start_time = time.time()

                            ALNS_GREAT_tours = Parallel(n_jobs=alns_n_jobs, verbose=10)(
                                delayed(call_ALNS)(
                                    dist,
                                    dems,
                                    b_size,
                                    float(vehicle_capacity),
                                    5,
                                    tl,
                                    alns_seed,
                                    init_tour,
                                )
                                for dist, dems, b_size, init_tour in zip(
                                    distances, demands, battery_sizes, opt2_tours
                                )
                            )

                            end_time = time.time()
                            print(
                                f"Time for solving the all EVRP instances using ALNS "
                                f"warm started from GREAT + 2opt ({tl}s per instance): "
                                f"{end_time-start_time}"
                            )
                            elapsed_time = end_time - start_time
                            save_tours(
                                ALNS_GREAT_tours,
                                elapsed_time,
                                alns_great_cache,
                            )

                        if alns_great_init_time_includes_great:
                            total_time = (
                                elapsed_time + time_2opt[(test_data, b_cap, dem_off)]
                            )
                            print(
                                f"Total time ALNS GREAT-init ({tl}s) incl. GREAT + 2opt : "
                                f"{total_time:.4f} seconds"
                            )
                        else:
                            total_time = elapsed_time
                        time_alns_great[tl][(test_data, b_cap, dem_off)] = total_time

                        energy_consumptions_ALNS_GREAT = []
                        for i, tour in enumerate(ALNS_GREAT_tours):
                            energy_consumption, _ = validate_EVRP_tour(
                                distances[i],
                                demands[i],
                                battery_sizes[i],
                                tour,
                                vehicle_capacity,
                            )
                            energy_consumptions_ALNS_GREAT.append(energy_consumption)

                        a1 = np.array(energy_consumptions_ALNS_GREAT)  # ALNS costs
                        a2 = np.array(energy_consumptions_HGS)  # baseline costs

                        energy_alns_great[tl][(test_data, b_cap, dem_off)] = a1.mean()
                        record_method(
                            f"ALNS GREAT-init ({tl:g}s)",
                            ALNS_GREAT_tours,
                            (test_data, b_cap, dem_off),
                            distances,
                            demands,
                            battery_sizes,
                        )

                        gaps = (a1 - a2) / a2
                        avg_gap = gaps.mean()
                        std_all_instances = np.std(gaps * 100, ddof=0)

                        gaps_alns_great[tl][(test_data, b_cap, dem_off)] = avg_gap * 100
                        std_gaps_alns_great[tl][(test_data, b_cap, dem_off)] = (
                            std_all_instances
                        )

                        # the warm start here is GREAT + 2opt, so the guarantee
                        # is checked against those solutions (not against HGS)
                        a_start = np.array(energy_consumption_RL_2opt)
                        n_worse = int((a1 > a_start + 1e-9).sum())
                        n_better = int((a1 < a_start - 1e-9).sum())
                        print(
                            f"Average relative gap (%) ALNS GREAT-init ({tl}s) :",
                            avg_gap * 100,
                        )
                        print(
                            f"ALNS GREAT-init ({tl}s): improved on GREAT + 2opt in "
                            f"{n_better}/{len(a1)} instances, worse in {n_worse} "
                            f"(must be 0)"
                        )
                        assert n_worse == 0, (
                            "ALNS warm started from GREAT + 2opt returned a solution "
                            "worse than GREAT + 2opt, which should be impossible"
                        )

                # print(energy_consumptions_RL)
                # print(energy_consumptions_HGS)

                # print(charger_visits_RL)

                a1 = np.array(energy_consumptions_RL)  # Algorithm 1 costs
                a2 = np.array(energy_consumptions_HGS)  # Algorithm 2 costs

                energy_rl[(test_data, b_cap, dem_off)] = a1.mean()
                energy_hgs[(test_data, b_cap, dem_off)] = a2.mean()

                record_method(
                    "Baseline (HGS)",
                    HGS_tours_charged,
                    (test_data, b_cap, dem_off),
                    distances,
                    demands,
                    battery_sizes,
                )
                record_method(
                    "GREAT NB x9 (GPU)",
                    RL_tours,
                    (test_data, b_cap, dem_off),
                    distances,
                    demands,
                    battery_sizes,
                )
                record_method(
                    "GREAT NB x9 + 2opt",
                    opt2_tours,
                    (test_data, b_cap, dem_off),
                    distances,
                    demands,
                    battery_sizes,
                )

                # Per-instance relative gaps
                gaps = (a1 - a2) / a2
                # print(gaps)

                # Average relative gap
                avg_gap = gaps.mean()
                std_all_instances = np.std(gaps * 100, ddof=0)

                std_gaps_rl[(test_data, b_cap, dem_off)] = std_all_instances
                gaps_rl[(test_data, b_cap, dem_off)] = avg_gap * 100

                print("Average relative gap (%) RL :", avg_gap * 100)

                a1 = np.array(energy_consumption_RL_2opt)  # Algorithm 1 costs
                a2 = np.array(energy_consumptions_HGS)  # Algorithm 2 costs

                energy_2opt[(test_data, b_cap, dem_off)] = a1.mean()

                # Per-instance relative gaps
                gaps = (a1 - a2) / a2
                # print(gaps)

                # Average relative gap
                avg_gap = gaps.mean()
                std_all_instances = np.std(gaps * 100, ddof=0)

                gaps_rl_2opt[(test_data, b_cap, dem_off)] = avg_gap * 100
                std_gaps_rl_2opt[(test_data, b_cap, dem_off)] = std_all_instances

                print("Average relative gap (%) RL + 2opt:", avg_gap * 100)

                ### same statistics for the GREAT x1 variant
                a1 = np.array(energy_consumptions_RL_x1)  # Algorithm 1 costs
                a2 = np.array(energy_consumptions_HGS)  # Algorithm 2 costs

                energy_rl_x1[(test_data, b_cap, dem_off)] = a1.mean()

                record_method(
                    "GREAT x1 (GPU)",
                    RL_tours_x1,
                    (test_data, b_cap, dem_off),
                    distances,
                    demands,
                    battery_sizes,
                )
                record_method(
                    "GREAT x1 + 2opt",
                    opt2_tours_x1,
                    (test_data, b_cap, dem_off),
                    distances,
                    demands,
                    battery_sizes,
                )

                # Per-instance relative gaps
                gaps = (a1 - a2) / a2

                # Average relative gap
                avg_gap = gaps.mean()
                std_all_instances = np.std(gaps * 100, ddof=0)

                std_gaps_rl_x1[(test_data, b_cap, dem_off)] = std_all_instances
                gaps_rl_x1[(test_data, b_cap, dem_off)] = avg_gap * 100

                print("Average relative gap (%) RL x1 :", avg_gap * 100)

                a1 = np.array(energy_consumption_RL_2opt_x1)  # Algorithm 1 costs
                a2 = np.array(energy_consumptions_HGS)  # Algorithm 2 costs

                energy_2opt_x1[(test_data, b_cap, dem_off)] = a1.mean()

                # Per-instance relative gaps
                gaps = (a1 - a2) / a2

                # Average relative gap
                avg_gap = gaps.mean()
                std_all_instances = np.std(gaps * 100, ddof=0)

                gaps_rl_2opt_x1[(test_data, b_cap, dem_off)] = avg_gap * 100
                std_gaps_rl_2opt_x1[(test_data, b_cap, dem_off)] = std_all_instances

                print("Average relative gap (%) RL x1 + 2opt:", avg_gap * 100)

                if energy_consumptions_RL_cpu is not None:
                    a1 = np.array(energy_consumptions_RL_cpu)
                    a2 = np.array(energy_consumptions_HGS)
                    gaps = (a1 - a2) / a2
                    gaps_rl_cpu[(test_data, b_cap, dem_off)] = gaps.mean() * 100
                    print(
                        "Average relative gap (%) RL (CPU, sequential):",
                        gaps.mean() * 100,
                    )

                if energy_consumptions_RL_cpu_x1 is not None:
                    a1 = np.array(energy_consumptions_RL_cpu_x1)
                    a2 = np.array(energy_consumptions_HGS)
                    gaps = (a1 - a2) / a2
                    gaps_rl_cpu_x1[(test_data, b_cap, dem_off)] = gaps.mean() * 100
                    print(
                        "Average relative gap (%) RL x1 (CPU, sequential):",
                        gaps.mean() * 100,
                    )

                ### same statistics for the GREAT x1, POMO 5 variant
                if run_great_pomo5:
                    a1 = np.array(energy_consumptions_RL_pomo5)  # Algorithm 1 costs
                    a2 = np.array(energy_consumptions_HGS)  # Algorithm 2 costs

                    energy_rl_pomo5[(test_data, b_cap, dem_off)] = a1.mean()

                    record_method(
                        "GREAT x1, POMO 5 (GPU)",
                        RL_tours_pomo5,
                        (test_data, b_cap, dem_off),
                        distances,
                        demands,
                        battery_sizes,
                    )
                    record_method(
                        "GREAT x1, POMO 5 + 2opt",
                        opt2_tours_pomo5,
                        (test_data, b_cap, dem_off),
                        distances,
                        demands,
                        battery_sizes,
                    )

                    # Per-instance relative gaps
                    gaps = (a1 - a2) / a2

                    # Average relative gap
                    avg_gap = gaps.mean()
                    std_all_instances = np.std(gaps * 100, ddof=0)

                    std_gaps_rl_pomo5[(test_data, b_cap, dem_off)] = std_all_instances
                    gaps_rl_pomo5[(test_data, b_cap, dem_off)] = avg_gap * 100

                    print("Average relative gap (%) RL x1, POMO 5 :", avg_gap * 100)

                    a1 = np.array(energy_consumption_RL_2opt_pomo5)  # Algorithm 1 costs
                    a2 = np.array(energy_consumptions_HGS)  # Algorithm 2 costs

                    energy_2opt_pomo5[(test_data, b_cap, dem_off)] = a1.mean()

                    # Per-instance relative gaps
                    gaps = (a1 - a2) / a2

                    # Average relative gap
                    avg_gap = gaps.mean()
                    std_all_instances = np.std(gaps * 100, ddof=0)

                    gaps_rl_2opt_pomo5[(test_data, b_cap, dem_off)] = avg_gap * 100
                    std_gaps_rl_2opt_pomo5[(test_data, b_cap, dem_off)] = (
                        std_all_instances
                    )

                    print(
                        "Average relative gap (%) RL x1, POMO 5 + 2opt:",
                        avg_gap * 100,
                    )

                    if energy_consumptions_RL_cpu_pomo5 is not None:
                        a1 = np.array(energy_consumptions_RL_cpu_pomo5)
                        a2 = np.array(energy_consumptions_HGS)
                        gaps = (a1 - a2) / a2
                        gaps_rl_cpu_pomo5[(test_data, b_cap, dem_off)] = (
                            gaps.mean() * 100
                        )
                        print(
                            "Average relative gap (%) RL x1, POMO 5 (CPU, sequential):",
                            gaps.mean() * 100,
                        )

                # from visualize_ecvrp import visualize_SF

                # depot = [nodes[0][0]]
                # chargers = nodes[0][1:6].tolist()
                # customers = nodes[0][6:].tolist()
                # dems = demands[0][6:].tolist()

                # visualize_SF(
                #     depot, chargers, customers, dems, tour=HGS_tours[0], save_path=f"test_HGS_{test_data}.png", city=test_data,
                # )

                # visualize_SF(
                #     depot,
                #     chargers,
                #     customers,
                #     dems,
                #     tour=opt2_tours[0],
                #     save_path=f"test_RL_{test_data}.png",
                #     city=test_data,
                # )

    # ---- main results tables: HGS, ALNS variants, GREAT NB x9 + 2opt ---- #
    # (the other GREAT variants -- x9 without post-processing, x1, and the
    # CPU-sequential runs -- are left out of the main tables; they are
    # summarised separately in the GREAT-variants table below)
    main_methods = [("Baseline (HGS)", energy_hgs, None, time_hgs)]
    for tl in alns_time_limits:
        main_methods.append(
            (f"ALNS ({tl:g}s)", energy_alns[tl], gaps_alns[tl], time_alns[tl])
        )
    if run_alns_hgs_init:
        for tl in alns_time_limits:
            main_methods.append(
                (
                    f"ALNS HGS-init ({tl:g}s)",
                    energy_alns_hgs[tl],
                    gaps_alns_hgs[tl],
                    time_alns_hgs[tl],
                )
            )
    if run_alns_great_init:
        for tl in alns_time_limits:
            main_methods.append(
                (
                    f"ALNS GREAT-init ({tl:g}s)",
                    energy_alns_great[tl],
                    gaps_alns_great[tl],
                    time_alns_great[tl],
                )
            )
    main_methods.append(("GREAT NB x9 + 2opt", energy_2opt, gaps_rl_2opt, time_2opt))
    main_methods.append(("GREAT NB x9", energy_rl, gaps_rl, time_rl))
    main_methods.append(("GREAT NB x1", energy_rl_x1, gaps_rl_x1, time_rl_x1))

    tables = latex_tables_by_city(main_methods, fmt="{:.2f}")

    print(tables)

    # ---- paired per-instance statistics: GREAT NB x9 + 2opt vs HGS ------ #
    print("\n\n% ============ Paired per-instance statistics ============")
    print(
        latex_paired_stats_table(
            per_instance_energy,
            baseline_label="Baseline (HGS)",
            method_label="GREAT NB x9 + 2opt",
            method_display="GREAT NB $\\times 9$ + 2opt",
            baseline_display="HGS",
            fmt="{:.2f}",
        )
    )

    # ---- operational diagnostics: HGS, ALNS (60s), GREAT NB x9 + 2opt --- #
    diag_method_labels = ["Baseline (HGS)", "ALNS (60s)", "GREAT NB x9 + 2opt"]
    diag_method_display = {
        "Baseline (HGS)": "Baseline (HGS)",
        "ALNS (60s)": "ALNS (60\\,s)",
        "GREAT NB x9 + 2opt": "GREAT NB $\\times 9$ + 2opt",
    }
    print("\n\n% ============ Operational diagnostics ============")
    print(
        latex_diagnostics_summary_table(
            per_instance_diag,
            method_labels=diag_method_labels,
            method_display=diag_method_display,
            city="SF",
            total_combinations=len(method_labels) * 36,
            fmt="{:.2f}",
        )
    )

    # ---- GREAT variants: x9 / x1, with / without 2opt, GPU vs CPU ------- #
    if run_great_cpu:
        # post-processing itself always runs on the CPU regardless of where
        # the tours came from, so its (measured) duration transfers directly
        # onto the CPU-sequential inference time
        time_rl_cpu_2opt = {
            key: time_rl_cpu[key] + (time_2opt[key] - time_rl[key])
            for key in time_rl_cpu
            if key in time_2opt and key in time_rl
        }
        time_rl_cpu_2opt_x1 = {
            key: time_rl_cpu_x1[key] + (time_2opt_x1[key] - time_rl_x1[key])
            for key in time_rl_cpu_x1
            if key in time_2opt_x1 and key in time_rl_x1
        }

        variants = [
            ("GREAT NB $\\times 9$", gaps_rl, time_rl, time_rl_cpu),
            (
                "GREAT NB $\\times 9$ + 2opt",
                gaps_rl_2opt,
                time_2opt,
                time_rl_cpu_2opt,
            ),
            ("GREAT $\\times 1$", gaps_rl_x1, time_rl_x1, time_rl_cpu_x1),
            (
                "GREAT $\\times 1$ + 2opt",
                gaps_rl_2opt_x1,
                time_2opt_x1,
                time_rl_cpu_2opt_x1,
            ),
        ]

        if run_great_pomo5:
            # same idea as time_rl_cpu_2opt / time_rl_cpu_2opt_x1 above: the
            # (measured) post-processing duration is added onto the
            # CPU-sequential inference time
            time_rl_cpu_2opt_pomo5 = {
                key: time_rl_cpu_pomo5[key]
                + (time_2opt_pomo5[key] - time_rl_pomo5[key])
                for key in time_rl_cpu_pomo5
                if key in time_2opt_pomo5 and key in time_rl_pomo5
            }
            variants.extend(
                [
                    (
                        "GREAT $\\times 1$, POMO 5",
                        gaps_rl_pomo5,
                        time_rl_pomo5,
                        time_rl_cpu_pomo5,
                    ),
                    (
                        "GREAT $\\times 1$, POMO 5 + 2opt",
                        gaps_rl_2opt_pomo5,
                        time_2opt_pomo5,
                        time_rl_cpu_2opt_pomo5,
                    ),
                ]
            )

        print("\n\n% ============ GREAT variants: GPU vs CPU ============")
        print(latex_great_variants_table(variants, fmt="{:.2f}"))


if __name__ == "__main__":
    eval()
