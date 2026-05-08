import time

import hydra
import numpy as np
import torch
from joblib import Parallel, delayed
from omegaconf import DictConfig
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_adj, to_dense_batch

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


def latex_tables_by_city(
    alg1,
    alg2,
    time_alg1,
    time_alg2,
    time_baseline,
    energy_alg1,
    energy_alg2,
    energy_baseline,
    fmt="{:.3f}",
):
    """
    Creates LaTeX tables (one per city) from algorithm results.

    Keys are tuples: (city, battery_capacity, customer_demand)

    Table structure (per city):
        Columns: customer demand ranges
        Rows grouped by battery size, then method (Baseline, ALG1, ALG2)
        Cells: kWh / gap / time
    """

    # ------------------------------------------------------------------ #
    # 1. Collect all axis values from the union of all dicts
    # ------------------------------------------------------------------ #
    all_keys = (
        set(alg1)
        | set(alg2)
        | set(time_alg1)
        | set(time_alg2)
        | set(time_baseline)
        | set(energy_alg1)
        | set(energy_alg2)
        | set(energy_baseline)
    )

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

    def _fmt_time(value, use_minutes=False):
        """Format a time value rounded to 1 decimal with its unit.

        Args:
            value: time in seconds
            use_minutes: if True, convert seconds to minutes and label as 'min';
                         otherwise keep as seconds and label as 's'
        """
        if value is None:
            return "--"
        try:
            if use_minutes:
                return f"{value / 60:.1f}\\,min"
            else:
                return f"{value:.1f}\\,s"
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
        # 3. Data rows – one block per battery capacity
        # ---------------------------------------------------------------- #
        for b_idx, batt in enumerate(battery_caps):
            methods = [
                ("Baseline (HGS)", energy_baseline, None, time_baseline, True),
                ("GREAT NB x9", energy_alg1, alg1, time_alg1, False),
                ("GREAT NB x9 + 2opt", energy_alg2, alg2, time_alg2, False),
            ]

            n_methods = len(methods)

            for m_idx, (
                method_name,
                energy_dict,
                gap_dict,
                time_dict,
                use_minutes,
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
                    energy = energy_dict.get(key)
                    gap = gap_dict.get(key) if gap_dict is not None else None
                    time = time_dict.get(key)

                    row_parts.append(_fmt(energy))
                    row_parts.append(_fmt(gap))
                    row_parts.append(_fmt_time(time, use_minutes=use_minutes))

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
        assert current_load <= 1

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
        if curr_load > 1:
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

    # dummy call for loading
    load_torch(model, params, test_datasets[0], battery_capas[0], demand_offset[0])

    gaps_rl, gaps_rl_2opt = dict(), dict()
    std_gaps_rl, std_gaps_rl_2opt = dict(), dict()
    time_rl, time_2opt, time_hgs = dict(), dict(), dict()
    energy_rl, energy_2opt, energy_hgs = dict(), dict(), dict()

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

                ### ensure all solutions are actually correct and extract their energy consumption
                energy_consumptions_RL = []
                charger_visits_RL = []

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
                for i, tour in enumerate(HGS_tours):
                    tour = add_charging_lookahead(tour, distances[i] / battery_sizes[i])
                    energy_consumption, _ = validate_EVRP_tour(
                        distances[i],
                        demands[i],
                        battery_sizes[i],
                        tour,
                        vehicle_capacity,
                    )
                    energy_consumptions_HGS.append(energy_consumption)
                # print(energy_consumptions_RL)
                # print(energy_consumptions_HGS)

                # print(charger_visits_RL)

                a1 = np.array(energy_consumptions_RL)  # Algorithm 1 costs
                a2 = np.array(energy_consumptions_HGS)  # Algorithm 2 costs

                energy_rl[(test_data, b_cap, dem_off)] = a1.mean()
                energy_hgs[(test_data, b_cap, dem_off)] = a2.mean()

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

                # from visualize_ecvrp import visualize_SF

                # depot = [nodes[0][0]]
                # chargers = nodes[0][1:6].tolist()
                # customers = nodes[0][6:].tolist()
                # dems = demands[0][6:].tolist()

                # visualize_SF(
                #     depot, chargers, customers, dems, tour=HGS_tours[0], save_path=f"test_HGS_{test_data}.png", city=test_data,
                # )

                # visualize_SF(
                #     depot, chargers, customers, dems, tour=RL_tours[0], save_path=f"test_RL_{test_data}.png", city=test_data,
                # )

    tables = latex_tables_by_city(
        gaps_rl,
        gaps_rl_2opt,
        time_rl,
        time_2opt,
        time_hgs,
        energy_rl,
        energy_2opt,
        energy_hgs,
        fmt="{:.2f}",
    )

    print(tables)


if __name__ == "__main__":
    eval()
