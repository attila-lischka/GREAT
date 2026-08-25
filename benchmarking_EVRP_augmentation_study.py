"""Ablation study: does *training-time* augmentation help?

This script compares two GREAT models on the EVRP test instances:

    * the default model, trained **with** augmentation, and
    * the otherwise identical model trained **without** augmentation.

Both are evaluated in exactly the same way: with augmentation factor 1 (no
augmentation at inference time) and 8, each time with and without the 2-opt
post-processing. That gives 8 method variants in total:

    Aug-train x1 / x1 + 2opt / x8 / x8 + 2opt
    No-aug-train x1 / x1 + 2opt / x8 / x8 + 2opt

There is deliberately no HGS baseline, no ALNS and no sequential CPU run here:
the question is only whether augmenting during training improves solution
quality, and in particular whether it improves *generalization* to settings the
models have not been trained on.

Tour caches follow the exact same naming scheme as ``benchmarking_EVRP.py``
(``{timestamp}_{city}_{battery}_{demand}__toursx{factor}.txt``), so results that
have already been computed there are reused, and newly computed ones are
written back in the same format.

Helper functions (tour validation, post-processing and diagnostics) are
imported from ``benchmarking_EVRP`` so that the two scripts cannot drift
apart.
"""

import copy
import time

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_adj

from benchmarking_EVRP import (
    _mean_ci,
    evrp_tour_diagnostics,
    load_torch,
    post_process_EVRP_tour,
)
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

# --------------------------------------------------------------------------- #
# Experiment configuration
# --------------------------------------------------------------------------- #

TEST_DATASETS = ["SF", "Vienna", "Gothenburg"]

BATTERY_CAPAS = [15, 20, 30, 40]

DEMAND_OFFSETS = [0, 10, 20]

# Augmentation factors used at *inference* time for both models.
EVAL_AUG_FACTORS = [1, 8]

# Augmentation factor that identifies the augmentation-*trained* model in the
# stored model configs. ``None`` takes the value from the hydra config.
TRAIN_AUG_FACTOR = None
# Augmentation factor that identifies the non-augmented model.
NO_TRAIN_AUG_FACTOR = 1

# Reference method for the gap columns of the main tables. All other methods
# are reported relative to this one.
BASELINE_LABEL = "Aug-train x8 + 2opt"

DATASET_SIZE = 100
BATCH_SIZE = 50

# Persist the per-instance energies so the analysis can be redone without
# re-running the models.
SAVE_RAW_RESULTS = True
RAW_RESULTS_FILE = "augmentation_study_energies.npz"
# Also write all LaTeX tables to a file (in addition to printing them).
TABLES_FILE = "augmentation_study_tables.tex"


def method_label(trained_with_aug, aug_factor, post_processed):
    """Consistent, table-friendly label for one of the 8 method variants."""
    model_part = "Aug-train" if trained_with_aug else "No-aug-train"
    label = f"{model_part} x{aug_factor}"
    if post_processed:
        label += " + 2opt"
    return label


def method_labels_in_order():
    labels = []
    for trained_with_aug in (True, False):
        for aug_factor in EVAL_AUG_FACTORS:
            for post_processed in (False, True):
                labels.append(
                    method_label(trained_with_aug, aug_factor, post_processed)
                )
    return labels


def augmentation_pairs():
    """(setting label, aug-trained label, non-aug-trained label) triples.

    Every pair compares the two models under an *identical* evaluation setting,
    which is what isolates the effect of training-time augmentation.
    """
    pairs = []
    for aug_factor in EVAL_AUG_FACTORS:
        for post_processed in (False, True):
            setting = f"x{aug_factor}" + (" + 2opt" if post_processed else "")
            pairs.append(
                (
                    setting,
                    method_label(True, aug_factor, post_processed),
                    method_label(False, aug_factor, post_processed),
                )
            )
    return pairs


# --------------------------------------------------------------------------- #
# Tour generation / caching
# --------------------------------------------------------------------------- #


def get_or_run_tours(
    model,
    timestamp,
    city,
    b_cap,
    dem_off,
    aug_factor,
    val_loader,
    device,
    is_tsp,
    description,
):
    """Load cached tours for this (model, setting), otherwise compute them.

    The cache file name is identical to the scheme used in
    ``benchmarking_EVRP.py`` so that both scripts share their results.
    """
    cache = timestamp + f"_{city}_{b_cap}_{dem_off}_" + f"_toursx{aug_factor}.txt"

    if tours_loadable(cache):
        tours, elapsed_time = load_tours(cache, is_tsp)
        print(
            f"Loaded cached tours [{description}, x{aug_factor}] : "
            f"{elapsed_time:.4f} seconds"
        )
        return tours, elapsed_time

    tours = []
    start_time = time.time()
    with torch.no_grad():
        for vdata in val_loader:
            vdata.to(device)
            _, best_pi = model.get_tour(vdata, augmentation_factor=aug_factor)
            tours.extend(best_pi.cpu().numpy().tolist())
    elapsed_time = time.time() - start_time
    print(
        f"Time for solving all EVRP instances [{description}, x{aug_factor}]: "
        f"{elapsed_time}"
    )
    save_tours(tours, elapsed_time, cache)
    return tours, elapsed_time


def postprocess_tours(tours, distances, demands, battery_sizes, vehicle_capacity):
    """Apply the 2-opt / redundant-stop-removal post-processing to all tours."""
    processed = []
    total_time = 0.0
    for i, tour in enumerate(tours):
        start_time = time.time()
        processed.append(
            post_process_EVRP_tour(
                tour,
                distances[i],
                demands[i],
                battery_sizes[i],
                vehicle_capacity,
            )
        )
        total_time += time.time() - start_time
    return processed, total_time


# --------------------------------------------------------------------------- #
# LaTeX tables specific to the augmentation ablation
# --------------------------------------------------------------------------- #


def _paired_gaps(per_instance_energy, aug_label, non_aug_label, key):
    """Per-instance relative gap of the non-aug model w.r.t. the aug model.

    Positive values mean the model trained *without* augmentation consumes more
    energy, i.e. training-time augmentation helped.
    """
    base = per_instance_energy.get(aug_label, {}).get(key)
    arr = per_instance_energy.get(non_aug_label, {}).get(key)
    if base is None or arr is None or len(arr) != len(base):
        return None
    base = np.asarray(base, dtype=float)
    arr = np.asarray(arr, dtype=float)
    return (arr - base) / base * 100.0


def _fmt_significant(mean, half, fmt="{:.2f}"):
    """Format a mean gap, bold if its 95% CI excludes zero."""
    text = fmt.format(mean)
    if half is not None and np.isfinite(half) and abs(mean) > half:
        return f"\\textbf{{{text}}}"
    return text


def latex_augmentation_summary_table(
    per_instance_energy,
    pairs,
    fmt="{:.2f}",
):
    """Single combined table summarizing the effect of training-time
    augmentation, pooled by battery capacity, city and customer demand range.

    Only the plain (non-2opt-post-processed) inference settings are shown, one
    column per inference augmentation factor. Every cell pools all instances
    of the remaining two axes and reports the mean paired relative gap
    (bold if its 95% CI excludes zero); positive values mean training-time
    augmentation helped.
    """
    # keep only the plain x{factor} settings (drop the "+ 2opt" variants)
    plain_pairs = [(s, a, n) for (s, a, n) in pairs if "2opt" not in s]
    if not plain_pairs:
        return ""

    all_keys = set()
    for _, aug_label, non_aug_label in plain_pairs:
        for lab in (aug_label, non_aug_label):
            all_keys |= set(per_instance_energy.get(lab, {}))
    if not all_keys:
        return ""

    def pooled_cells(key_index, row_value):
        cells = []
        for _, aug_label, non_aug_label in plain_pairs:
            pooled = []
            for key in sorted(k for k in all_keys if k[key_index] == row_value):
                gaps = _paired_gaps(per_instance_energy, aug_label, non_aug_label, key)
                if gaps is not None:
                    pooled.append(gaps)
            if not pooled:
                cells.append("--")
                continue
            pooled = np.concatenate(pooled)
            mean, half = _mean_ci(pooled)
            cells.append(_fmt_significant(mean, half, fmt))
        return cells

    battery_caps = sorted({k[1] for k in all_keys})
    demand_offsets = sorted({k[2] for k in all_keys})
    present_cities = {k[0] for k in all_keys}
    city_order = [c for c in ("SF", "Gothenburg", "Vienna") if c in present_cities]
    city_order += sorted(present_cities - set(city_order))

    def city_label(city):
        if city == "SF":
            return "San Francisco (training city)"
        return f"{city} (unseen)"

    def demand_label(offset):
        return f"$\\{{{1 + offset},\\ldots,{9 + offset}\\}}$"

    n_cols = len(plain_pairs)
    col_spec = "l" + "r" * n_cols
    header_factors = " & ".join(f"$\\times {s[1:]}$" for s, _, _ in plain_pairs)

    lines = []
    lines.append("% ===== Effect of training-time scaling augmentation (summary) =====")
    lines.append("\\begin{table}[ht]")
    lines.append("  \\centering")
    lines.append(
        "  \\caption{Effect of \\emph{training-time} scaling augmentation on "
        "EVRP performance. Each entry is the mean per-instance relative "
        "difference (\\%) between the model trained \\emph{without} "
        "augmentation and the model trained \\emph{with} augmentation, "
        "evaluated under identical inference settings, so that "
        "\\emph{positive} values would indicate that training-time "
        "augmentation helped. Bold marks means whose 95\\% confidence "
        "interval excludes zero. Each block pools over the remaining two "
        "factors; every cell aggregates 100 test instances per "
        "configuration.}"
    )
    lines.append("  \\label{tab:aug-effect}")
    lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
    lines.append("  \\toprule")
    lines.append(f"   & \\multicolumn{{{n_cols}}}{{c}}{{Inference augmentation}} \\\\")
    lines.append(f"  \\cmidrule(lr){{2-{1 + n_cols}}}")
    lines.append(f"  Grouping & {header_factors} \\\\")
    lines.append("  \\midrule")

    lines.append(
        f"  \\multicolumn{{{1 + n_cols}}}{{l}}{{\\emph{{By battery capacity "
        f"(kWh)}}}} \\\\"
    )
    for batt in battery_caps:
        cells = pooled_cells(1, batt)
        lines.append(f"  {batt} & " + " & ".join(cells) + " \\\\")
    lines.append("  \\midrule")

    lines.append(f"  \\multicolumn{{{1 + n_cols}}}{{l}}{{\\emph{{By city}}}} \\\\")
    for city in city_order:
        cells = pooled_cells(0, city)
        lines.append(f"  {city_label(city)} & " + " & ".join(cells) + " \\\\")
    lines.append("  \\midrule")

    lines.append(
        f"  \\multicolumn{{{1 + n_cols}}}{{l}}{{\\emph{{By customer demand "
        f"range}}}} \\\\"
    )
    for offset in demand_offsets:
        cells = pooled_cells(2, offset)
        lines.append(f"  {demand_label(offset)} & " + " & ".join(cells) + " \\\\")

    lines.append("  \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append("\\end{table}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


@hydra.main(
    version_base=None,
    config_path=BENCHMARKING_RL_CONFIGS_PATH,
    config_name="ecvrp",
)
def main(cfg: DictConfig):
    set_seeds(1234)

    params = set_hyperparams(cfg)
    assert params["task"] == "RL"

    configs = get_all_trained_models_configs()

    ### ---- model trained *with* augmentation ---------------------------- #
    aug_params = copy.deepcopy(params)
    if TRAIN_AUG_FACTOR is not None:
        aug_params["augmentation_factor"] = TRAIN_AUG_FACTOR
    assert aug_params["augmentation_factor"] != NO_TRAIN_AUG_FACTOR, (
        "The augmentation factor of the hydra config equals the one used to "
        "identify the non-augmented model, so the two models cannot be told "
        "apart. Set TRAIN_AUG_FACTOR at the top of this script."
    )

    conf_aug = get_matching_config(configs, aug_params)
    timestamp_aug = conf_aug["timestamp"]
    model_aug = get_model(aug_params)
    model_aug.to(aug_params["device"])
    model_aug.eval()
    model_aug.load_state_dict(
        torch.load(get_model_file(timestamp_aug), map_location=aug_params["device"])
    )
    print(f"Model trained WITH augmentation, timestamp: {timestamp_aug}")

    ### ---- model trained *without* augmentation ------------------------- #
    non_aug_params = copy.deepcopy(params)
    non_aug_params["augmentation_factor"] = NO_TRAIN_AUG_FACTOR

    conf_non_aug = get_matching_config(configs, non_aug_params)
    timestamp_non_aug = conf_non_aug["timestamp"]
    model_non_aug = get_model(non_aug_params)
    model_non_aug.to(non_aug_params["device"])
    model_non_aug.eval()
    model_non_aug.load_state_dict(
        torch.load(
            get_model_file(timestamp_non_aug), map_location=non_aug_params["device"]
        )
    )
    print(f"Model trained WITHOUT augmentation, timestamp: {timestamp_non_aug}")

    models = [
        (True, model_aug, timestamp_aug, aug_params, "aug-train"),
        (False, model_non_aug, timestamp_non_aug, non_aug_params, "no-aug-train"),
    ]

    # dummy call so that lazy torch initialisation is not charged to the first
    # timed setting
    load_torch(
        model_aug, aug_params, TEST_DATASETS[0], BATTERY_CAPAS[0], DEMAND_OFFSETS[0]
    )
    load_torch(
        model_non_aug,
        non_aug_params,
        TEST_DATASETS[0],
        BATTERY_CAPAS[0],
        DEMAND_OFFSETS[0],
    )

    ### ---- result containers, one dict per method variant --------------- #
    labels = method_labels_in_order()
    energy = {label: dict() for label in labels}
    gaps = {label: dict() for label in labels}
    std_gaps = {label: dict() for label in labels}
    runtime = {label: dict() for label in labels}

    per_instance_energy = {label: dict() for label in labels}
    per_instance_diag = {label: dict() for label in labels}

    def record_method(label, tours, key, distances, demands, battery_sizes, veh_capa):
        """Store per-instance energies and diagnostics for one method."""
        diags = [
            evrp_tour_diagnostics(
                distances[i],
                demands[i],
                battery_sizes[i],
                tour,
                veh_capa,
            )
            for i, tour in enumerate(tours)
        ]
        energies = np.array([d["energy"] for d in diags])
        per_instance_energy[label][key] = energies
        per_instance_diag[label][key] = {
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
        n_infeasible = int(
            (~per_instance_diag[label][key]["feasible"].astype(bool)).sum()
        )
        if n_infeasible:
            # Not fatal: an infeasible tour is counted rather than asserted
            # away, so it still shows up in the diagnostics.
            print(
                f"WARNING: {label} produced {n_infeasible} infeasible tours for {key}"
            )
        return energies

    ### ---- evaluation loop ---------------------------------------------- #
    for test_data in TEST_DATASETS:
        for b_cap in BATTERY_CAPAS:
            for dem_off in DEMAND_OFFSETS:
                key = (test_data, b_cap, dem_off)
                print(
                    f"\n=== {test_data}, battery {b_cap} kWh, demand offset {dem_off} ==="
                )

                val_dataset = GREATRLDataset(
                    data_dist=test_data,
                    dataset_size=DATASET_SIZE,
                    problem=params["problem"],
                    instance_size=params["instance_size"],
                    seed=424242,
                    save_raw_data=False,
                    save_processed_data=True,
                    set_type="test",
                    demand_offset=dem_off,
                    battery_capa=b_cap,
                )
                val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
                print("Loaded dataset successfully!")

                ### extract distances, demands and battery sizes
                distances, demands, battery_sizes = [], [], []
                for data in val_loader:
                    dists = to_dense_adj(data.edge_index, data.batch, data.edge_attr)[
                        :, :, :, 0
                    ]
                    distances.extend(dists.cpu().numpy().tolist())

                    battery_sizes.extend(
                        data.instance_feature[:, 1].cpu().numpy().tolist()
                    )

                    dems = to_dense_adj(data.edge_index, data.batch, data.edge_attr)[
                        :, :, :, -1
                    ]
                    dems = dems[:, :1, :].squeeze() * data.instance_feature[0, 0]
                    vehicle_capacity = data.instance_feature[0, 0]
                    demands.extend(dems.cpu().numpy().tolist())

                distances = np.array(distances)
                demands = np.array(demands).astype(int)
                battery_sizes = np.array(battery_sizes).astype(int)

                ### both models, both inference augmentation factors
                for trained_with_aug, model, timestamp, m_params, desc in models:
                    for aug_factor in EVAL_AUG_FACTORS:
                        tours, elapsed_time = get_or_run_tours(
                            model,
                            timestamp,
                            test_data,
                            b_cap,
                            dem_off,
                            aug_factor,
                            val_loader,
                            m_params["device"],
                            params["problem"] == "TSP",
                            desc,
                        )

                        raw_label = method_label(trained_with_aug, aug_factor, False)
                        runtime[raw_label][key] = elapsed_time
                        raw_energies = record_method(
                            raw_label,
                            tours,
                            key,
                            distances,
                            demands,
                            battery_sizes,
                            vehicle_capacity,
                        )
                        energy[raw_label][key] = raw_energies.mean()

                        opt_tours, post_time = postprocess_tours(
                            tours, distances, demands, battery_sizes, vehicle_capacity
                        )
                        print(
                            f"Time for postprocessing [{desc}, x{aug_factor}]: "
                            f"{post_time}"
                        )

                        opt_label = method_label(trained_with_aug, aug_factor, True)
                        runtime[opt_label][key] = elapsed_time + post_time
                        opt_energies = record_method(
                            opt_label,
                            opt_tours,
                            key,
                            distances,
                            demands,
                            battery_sizes,
                            vehicle_capacity,
                        )
                        energy[opt_label][key] = opt_energies.mean()

                ### gaps of every method w.r.t. the reference method
                base = per_instance_energy[BASELINE_LABEL][key]
                for label in labels:
                    arr = per_instance_energy[label][key]
                    rel = (arr - base) / base * 100.0
                    gaps[label][key] = float(rel.mean())
                    std_gaps[label][key] = float(np.std(rel, ddof=0))
                    print(f"Average relative gap (%) {label}: {rel.mean()}")

    ### ---- optionally persist the raw per-instance energies ------------- #
    if SAVE_RAW_RESULTS:
        flat = {
            f"{label}|{k[0]}|{k[1]}|{k[2]}": arr
            for label, per_key in per_instance_energy.items()
            for k, arr in per_key.items()
        }
        np.savez_compressed(RAW_RESULTS_FILE, **flat)
        print(f"\nSaved per-instance energies to {RAW_RESULTS_FILE}")

    ### ---- table ---------------------------------------------------------- #
    pairs = augmentation_pairs()

    output = []
    output.append(
        "% ============ Effect of training-time scaling augmentation " "============"
    )
    output.append(
        latex_augmentation_summary_table(
            per_instance_energy,
            pairs,
            fmt="{:.2f}",
        )
    )

    tables = "\n".join(output)
    print(tables)

    if TABLES_FILE:
        with open(TABLES_FILE, "w") as f:
            f.write(tables + "\n")
        print(f"\n% Tables written to {TABLES_FILE}")


if __name__ == "__main__":
    main()
