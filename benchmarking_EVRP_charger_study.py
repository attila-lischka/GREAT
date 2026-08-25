#!/usr/bin/env python3
"""
EVRP charger-placement sensitivity study on San Francisco
=========================================================

Reviewer 2 objects that sampling charging stations by population density is not
realistic ("Real charger locations are not simply population-density samples").
This script answers that directly: it re-runs the San Francisco EVRP benchmark
with charging stations taken from the *actual* OpenStreetMap charging
infrastructure, and varies how many of them exist.

Design (paired)
---------------
For every (battery capacity, demand range) combination we sample ONE set of 100
instances, each consisting of a depot and 100 customers drawn exactly as in
``GREATRLDataset.generate_data_ECVRP`` (population-weighted, from the test-node
split).  Each of those customer sets is then solved FOUR times, once per charger
condition:

    OSM3    3 real charging stations   (random subset, per instance)
    OSM5    5 real charging stations   (random subset, per instance)
    OSM10  10 real charging stations   (random subset, per instance)
    POP5    5 population-sampled nodes (the setting used in the main paper)

Because the customers are identical across conditions, differences are caused by
the chargers alone and per-instance paired statistics are meaningful.  POP5 is
the reference: OSM5 vs POP5 isolates *placement* at a fixed count, and
OSM3/5/10 isolates *count* at fixed (real) placement.

Note that GREAT is trained with five chargers.  The 3- and 10-charger runs are
therefore zero-shot: ``num_chargers`` only drives env masking and the POMO start
offset, no learned weight depends on it.

Data reuse
----------
Nothing is recomputed.  We load the saved SF graph (``OUTPUT_GRAPH_PATH``) and
the saved all-pairs energy matrix (``TRAVEL_DISTANCES``) and merely slice
different rows/columns out of it.  The only new data is the list of OSM charging
stations, which is fetched once and cached to JSON.

Usage
-----
    python benchmarking_EVRP_charger_study.py                # full run
    python benchmarking_EVRP_charger_study.py --dry-run      # build instances only
    python benchmarking_EVRP_charger_study.py --methods great hgs
    python benchmarking_EVRP_charger_study.py --charger-node-pool all

Place next to ``benchmarking_EVRP.py`` in the repository root.
"""

import argparse
import json
import os
import time
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from joblib import Parallel, delayed
from torch_geometric.loader import DataLoader

from alns import call_ALNS
from benchmarking_EVRP import (
    _fmt_time,
    calculate_path_dist,
    collapse_zeros,
    respects_vehicle_battery,
    respects_vehicle_capa,
    validate_EVRP_tour,
)
from great.dataset.data_object import get_asymmetric_data_object
from great.utils.constants import (
    BENCHMARKING_RL_CONFIGS_PATH,
    NODE_FREQUENCY,
    NODE_INDEX_REVERSED,
    OUTPUT_GRAPH_PATH,
    TESTING_NODES,
    TRAVEL_DISTANCES,
)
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

NUM_INSTANCES = 100
INSTANCE_SIZE = 100  # customers
VEHICLE_CAPACITY = 50.0  # CAPACITIES[100] in the dataset code
BATTERY_CAPACITIES = [15, 40]  # kWh
DEMAND_OFFSETS = [0, 20]  # -> demands [1,9] and [21,29]
CHARGER_CONDITIONS = [  # (label, count, source)
    ("OSM3", 3, "osm"),
    ("OSM5", 5, "osm"),
    ("OSM10", 10, "osm"),
    ("POP5", 5, "population"),
]

SEED = 424242  # same test seed as the main benchmark
DEFAULT_CONFIG = "ecvrp"  # same default as benchmarking_EVRP.py
AUGMENTATION_FACTOR = 8  # fallback if the config omits it
GREAT_BATCH_SIZE = 50
N_JOBS = 16  # parallel CPU workers, as in the main script

ALNS_BUDGETS = [1.0, 5.0, 60.0]  # seconds per instance
HGS_TIME_LIMIT = None  # None -> HGS default, as in the main script

CHARGER_CACHE = os.path.join(
    os.path.dirname(os.path.abspath(TRAVEL_DISTANCES)), "sf_osm_chargers.json"
)

ALL_METHODS = [
    "great",  # GREAT NB x9, GPU inference
    "great_2opt",  # + 2-opt post-processing (CPU)
    "hgs",  # two-stage baseline (CPU)
    "alns",  # standalone ALNS at each budget (CPU)
    "alns_hgs",  # ALNS warm started from HGS (CPU)
    "alns_great",  # ALNS warm started from GREAT + 2opt (CPU)
]

# Which methods each mode runs. The study is designed to be split over two
# machines: the GPU box decodes GREAT and writes its tours to TOUR_CACHE_DIR,
# the CPU box runs everything else and picks those tours up for the 2-opt
# post-processing and the GREAT-warm-started ALNS.
GPU_METHODS = ["great"]
CPU_METHODS = ["hgs", "alns", "alns_hgs", "great_2opt", "alns_great"]

TOUR_CACHE_DIR = os.path.join(os.getcwd(), "charger_study_tours")

# --- smoke test -------------------------------------------------------------
# A miniature end-to-end run for a laptop. It exercises every code path of the
# real study (charger fetch, snapping, instance construction, all solvers, the
# GREAT tour hand-off, feasibility validation, table generation) but with three
# instances, one battery, one demand range and a 1 s ALNS budget, so it finishes
# in minutes. Crucially the instance size stays at 100 customers, so the tensors
# and the model input are exactly those of the real run.
SMOKE_NUM_INSTANCES = 3
SMOKE_BATTERIES = [15]
SMOKE_DEMANDS = [0]
SMOKE_ALNS_BUDGETS = [1.0]
SMOKE_TOUR_CACHE_DIR = os.path.join(os.getcwd(), "charger_study_tours_smoke")

# Instances are materialised once and then reused by every run. This is what
# makes the GPU and the CPU stage provably comparable: they do not regenerate
# anything from seeds, they read the same arrays off disk. It also means the
# CPU machine needs neither osmnx, nor the road graph, nor the full energy
# matrix -- only this directory.
INSTANCE_DIR = os.path.join(os.getcwd(), "charger_study_instances")
SMOKE_INSTANCE_DIR = os.path.join(os.getcwd(), "charger_study_instances_smoke")


# --------------------------------------------------------------------------- #
# 1. Real charging stations
# --------------------------------------------------------------------------- #


def fetch_osm_chargers(cache_path: str = CHARGER_CACHE) -> List[Tuple[float, float]]:
    """Return [(lat, lon)] of OSM charging stations in San Francisco.

    Fetched once via osmnx, then cached so that later runs are offline and
    reproducible.  Delete the cache file to refresh.
    """
    if os.path.isfile(cache_path):
        with open(cache_path) as f:
            payload = json.load(f)
        print(
            f"Loaded {len(payload['chargers'])} cached OSM chargers "
            f"(fetched {payload.get('fetched_on', 'unknown date')})"
        )
        return [tuple(c) for c in payload["chargers"]]

    import osmnx as ox

    print("Fetching charging stations from OpenStreetMap ...")
    gdf = ox.features_from_place(
        "San Francisco, California, USA", tags={"amenity": "charging_station"}
    )
    # Points are used directly; polygons (parking structures with chargers) are
    # reduced to their centroid.
    coords = []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        pt = geom if geom.geom_type == "Point" else geom.centroid
        coords.append((float(pt.y), float(pt.x)))

    coords = sorted(set(coords))
    with open(cache_path, "w") as f:
        json.dump(
            {"fetched_on": time.strftime("%Y-%m-%d"), "chargers": coords}, f, indent=2
        )
    print(f"Fetched and cached {len(coords)} charging stations")
    return coords


def snap_chargers_to_nodes(
    charger_coords: Sequence[Tuple[float, float]],
    graph,
    nodes_map: Dict[int, int],
    energy: np.ndarray,
    allowed_nodes: Optional[Sequence[int]] = None,
    max_unreachable_frac: float = 0.0,
    unhealthy_frac: float = 0.02,
) -> List[int]:
    """Map each charging station to a graph node id.

    ``allowed_nodes`` restricts the snap targets (e.g. to the test split).  We
    report the displacement introduced by snapping so that the distortion is
    visible rather than silent.  Nodes that are unreachable in the saved energy
    matrix (all-zero row or column, which the dataset sampler also rejects) are
    dropped.
    """
    node_ids = list(graph.nodes)
    if allowed_nodes is not None:
        allowed = set(allowed_nodes)
        node_ids = [n for n in node_ids if n in allowed]
    if not node_ids:
        raise RuntimeError("No candidate nodes available for snapping chargers")

    lats = np.array([float(graph.nodes[n]["y"]) for n in node_ids])
    lons = np.array([float(graph.nodes[n]["x"]) for n in node_ids])

    snapped, displacements = [], []
    for lat, lon in charger_coords:
        # Equirectangular approximation is ample at city scale.
        dlat = (lats - lat) * 111_320.0
        dlon = (lons - lon) * 111_320.0 * np.cos(np.radians(lat))
        d = np.hypot(dlat, dlon)
        j = int(np.argmin(d))
        snapped.append(node_ids[j])
        displacements.append(float(d[j]))

    # Deduplicate: several stations may snap to the same intersection.
    seen, unique, unique_disp = set(), [], []
    for n, disp in zip(snapped, displacements):
        if n not in seen:
            seen.add(n)
            unique.append(n)
            unique_disp.append(disp)

    # Drop poorly connected nodes.
    #
    # Care is needed here. The saved energy matrix stores unreachable pairs as
    # 0.0, and the SF node set itself contains a handful of faulty nodes that
    # are unreachable from most of the network -- ``generate_sf_matrix`` deals
    # with them by blacklisting them when they turn up in a sample. Counting
    # zero entries of a candidate station against the *raw* pool therefore
    # charges every station for those faulty nodes and rejects all of them.
    # We first identify the healthy part of the pool and judge the stations
    # against that.
    pool = [
        n
        for n in (allowed_nodes if allowed_nodes is not None else node_ids)
        if n in nodes_map
    ]
    pool_idx = np.array([nodes_map[n] for n in pool])
    m = len(pool_idx)

    # zero counts within the pool, computed in chunks to bound memory
    zeros_out = np.zeros(m, dtype=np.int64)
    zeros_in = np.zeros(m, dtype=np.int64)
    for a in range(0, m, 512):
        block = energy[np.ix_(pool_idx[a : a + 512], pool_idx)] == 0
        zeros_out[a : a + 512] = block.sum(axis=1)
        zeros_in += block.sum(axis=0)
    zeros_out -= 1  # discount the diagonal
    zeros_in -= 1

    frac = np.maximum(zeros_out, zeros_in) / max(m - 1, 1)
    healthy_mask = frac <= unhealthy_frac
    healthy_idx = pool_idx[healthy_mask]
    n_faulty = int((~healthy_mask).sum())
    print(
        f"  pool: {m} nodes, of which {n_faulty} are faulty "
        f"(>{unhealthy_frac:.1%} unreachable) and are excluded from the test"
    )

    usable, rejected = [], []
    for n in unique:
        if n not in nodes_map:
            rejected.append((n, "not in the energy matrix"))
            continue
        idx = nodes_map[n]
        self_in_pool = int(idx in set(healthy_idx.tolist()))
        out_zero = int(np.sum(energy[idx, healthy_idx] == 0)) - self_in_pool
        in_zero = int(np.sum(energy[healthy_idx, idx] == 0)) - self_in_pool
        worst = max(out_zero, in_zero) / max(len(healthy_idx), 1)
        if worst > max_unreachable_frac:
            rejected.append(
                (
                    n,
                    f"{out_zero} unreachable out / {in_zero} in "
                    f"({worst:.2%} of healthy nodes)",
                )
            )
            continue
        usable.append(n)

    if rejected:
        print(f"  rejected {len(rejected)} station node(s) for poor connectivity:")
        for n, why in rejected[:5]:
            print(f"    node {n}: {why}")
        if len(rejected) > 5:
            print(f"    ... and {len(rejected) - 5} more")

    disp = np.array(unique_disp)
    print(
        f"Snapped {len(charger_coords)} OSM stations -> {len(unique)} distinct nodes "
        f"-> {len(usable)} usable (reachable).\n"
        f"  snap displacement: median {np.median(disp):.0f} m, "
        f"90th pct {np.percentile(disp, 90):.0f} m, max {disp.max():.0f} m"
    )
    return usable


# --------------------------------------------------------------------------- #
# 2. Paired instance construction
# --------------------------------------------------------------------------- #


def load_sf_assets():
    """Load the saved graph, energy matrix, node index and sampling weights."""
    import osmnx as ox

    print("Loading saved SF assets ...")
    graph = ox.load_graphml(OUTPUT_GRAPH_PATH)
    energy = np.load(TRAVEL_DISTANCES)["arr_0"]

    with open(NODE_INDEX_REVERSED) as f:
        nodes_map = {int(k): v for k, v in json.load(f).items()}
    with open(NODE_FREQUENCY) as f:
        node_freq = {int(k): v for k, v in json.load(f).items()}
    with open(TESTING_NODES) as f:
        test_nodes = [int(line.strip()) for line in f if line.strip()]

    print(
        f"  graph: {len(graph.nodes)} nodes | energy matrix: {energy.shape} "
        f"| test split: {len(test_nodes)} nodes"
    )
    return graph, energy, nodes_map, node_freq, test_nodes


def sample_customer_sets(
    test_nodes: Sequence[int],
    node_freq: Dict[int, int],
    exclude: Sequence[int],
    rng: np.random.Generator,
    energy: np.ndarray,
    nodes_map: Dict[int, int],
    charger_nodes: Sequence[int],
) -> List[np.ndarray]:
    """Sample NUM_INSTANCES sets of (depot + INSTANCE_SIZE customers).

    Population-weighted, and following ``generate_sf_matrix`` in rejecting a
    sample whose *submatrix* contains an all-zero row or column: some nodes of
    the SF matrix are unreachable from parts of the network and unreachable
    pairs are stored as 0.0, which would otherwise appear to the solvers as free
    travel. As in the dataset code, an offending node has its sampling
    probability set to zero and the sample is redrawn, and that exclusion
    persists across the remaining instances.

    The check is applied to the matrix *including* the charging stations, since
    that is the matrix the solvers actually see.
    """
    excluded = set(exclude)
    pool = np.array([n for n in test_nodes if n in node_freq and n not in excluded])
    weights = np.array([node_freq[n] for n in pool], dtype=float)
    probs = weights / weights.sum()

    charger_idx = [nodes_map[int(c)] for c in charger_nodes]
    n_charge = len(charger_idx)
    sets, resamples = [], 0

    for _ in range(NUM_INSTANCES):
        while True:
            sample = rng.choice(pool, size=1 + INSTANCE_SIZE, replace=False, p=probs)
            idx = (
                [nodes_map[int(sample[0])]]
                + charger_idx
                + [nodes_map[int(n)] for n in sample[1:]]
            )
            sub = energy[np.ix_(idx, idx)]

            zero_rows = np.where(np.all(sub == 0, axis=1))[0].tolist()
            zero_cols = np.where(np.all(sub == 0, axis=0))[0].tolist()
            faulty = set(zero_rows + zero_cols)
            if not faulty:
                sets.append(sample)
                break

            # a charger cannot be resampled: it is fixed infrastructure
            charger_faults = [i for i in faulty if 1 <= i <= n_charge]
            if charger_faults:
                raise SystemExit(
                    f"Charging station at position {charger_faults} has no reachable "
                    f"connection within a sampled instance. Re-run with a stricter "
                    f"max_unreachable in snap_chargers_to_nodes, or drop that station."
                )

            for i in faulty:
                node = sample[0] if i == 0 else sample[i - n_charge]
                j = np.where(pool == node)[0]
                if len(j):
                    probs[j[0]] = 0.0
            probs = probs / probs.sum()
            resamples += 1

    if resamples:
        print(
            f"    {resamples} resample(s) triggered by all-zero rows/columns "
            f"(nodes blacklisted, as in generate_sf_matrix)"
        )
    return sets


def sample_population_chargers(
    customer_set: np.ndarray,
    k: int,
    pool_n: np.ndarray,
    weights: np.ndarray,
    energy: np.ndarray,
    nodes_map: Dict[int, int],
    rng: np.random.Generator,
    max_attempts: int = 200,
) -> np.ndarray:
    """Draw k population-weighted charger nodes that yield a valid submatrix.

    The OSM stations are pre-filtered once for connectivity, but the
    population-sampled chargers of the POP condition are drawn per instance and
    can land on one of the faulty SF nodes. We therefore apply the same
    all-zero row/column test as ``generate_sf_matrix`` and redraw, so that this
    condition is subject to exactly the validity guarantee the main pipeline
    gives its own instances.
    """
    depot_idx = nodes_map[int(customer_set[0])]
    cust_idx = [nodes_map[int(n)] for n in customer_set[1:]]
    avail = ~np.isin(pool_n, customer_set)

    for _ in range(max_attempts):
        pr = weights * avail
        chargers = rng.choice(pool_n, size=k, replace=False, p=pr / pr.sum())
        idx = [depot_idx] + [nodes_map[int(c)] for c in chargers] + cust_idx
        sub = energy[np.ix_(idx, idx)]

        zero = set(
            np.where(np.all(sub == 0, axis=1))[0].tolist()
            + np.where(np.all(sub == 0, axis=0))[0].tolist()
        )
        bad_chargers = [i - 1 for i in zero if 1 <= i <= k]
        if not zero:
            return chargers
        if not bad_chargers:
            # a customer is at fault, which sample_customer_sets should already
            # have excluded; nothing this function can fix
            raise RuntimeError(
                "customer node produced an all-zero row/column while sampling "
                "population chargers; the customer set was not validated"
            )
        for i in bad_chargers:  # blacklist and redraw
            j = np.where(pool_n == chargers[i])[0]
            if len(j):
                avail[j[0]] = False

    raise SystemExit(
        f"Could not draw {k} valid population-sampled chargers in "
        f"{max_attempts} attempts."
    )


def materialise(
    customer_sets: List[np.ndarray],
    charger_nodes_per_instance: List[np.ndarray],
    energy: np.ndarray,
    nodes_map: Dict[int, int],
    battery: int,
    demand_offset: int,
    rng: np.random.Generator,
):
    """Assemble the raw arrays for one (battery, demand, charger) condition.

    Node order follows the dataset convention: index 0 depot, 1..k chargers,
    k+1.. customers.  Demands are drawn once per customer set by the caller's
    rng so that they are identical across charger conditions.
    """
    n_charge = len(charger_nodes_per_instance[0])
    if n_charge < 1:
        raise ValueError("materialise() called with zero charging stations")
    size = 1 + n_charge + INSTANCE_SIZE

    edge_distances = np.zeros((len(customer_sets), size, size))
    node_features = np.zeros((len(customer_sets), size, 4))
    instance_features = np.zeros((len(customer_sets), 2))
    chosen_nodes = []

    # node-type one-hot, identical for every instance
    type_block = np.zeros((size, 3))
    type_block[0, 0] = 1  # depot
    type_block[1 : 1 + n_charge, 1] = 1  # chargers
    type_block[1 + n_charge :, 2] = 1  # customers

    for i, (cust_set, charger_nodes) in enumerate(
        zip(customer_sets, charger_nodes_per_instance)
    ):
        depot, customers = cust_set[0], cust_set[1:]
        ordered = np.concatenate(([depot], charger_nodes, customers))
        idx = [nodes_map[int(n)] for n in ordered]
        edge_distances[i] = energy[np.ix_(idx, idx)]

        demands = rng.integers(1, 10, size=INSTANCE_SIZE) + demand_offset
        dem_col = np.concatenate(
            ([-1.0], np.zeros(n_charge), demands / VEHICLE_CAPACITY)
        )
        node_features[i] = np.concatenate([type_block, dem_col[:, None]], axis=-1)
        instance_features[i] = (VEHICLE_CAPACITY, battery * 0.6)
        chosen_nodes.append(ordered.astype(np.int64))

    return (
        edge_distances,
        node_features,
        instance_features,
        np.array(chosen_nodes),
        n_charge,
    )


# --------------------------------------------------------------------------- #
# 2a. Materialised instance set
# --------------------------------------------------------------------------- #


def _instance_path(battery: int, dem_off: int, label: str) -> str:
    return os.path.join(INSTANCE_DIR, f"inst_b{battery}_d{dem_off}_{label}.npz")


def prepare_instances(
    energy, nodes_map, node_freq, test_nodes, osm_nodes, charger_pool_mode: str
) -> None:
    """Generate every instance once and write it to INSTANCE_DIR.

    Customer sets are drawn once per (battery, demand) and shared by all charger
    conditions; demands are drawn from a separately seeded generator so they are
    identical across conditions. After this function has run, no downstream
    stage samples anything.
    """
    os.makedirs(INSTANCE_DIR, exist_ok=True)
    n_osm = len(osm_nodes)
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_instances": NUM_INSTANCES,
        "instance_size": INSTANCE_SIZE,
        "vehicle_capacity": VEHICLE_CAPACITY,
        "seed": SEED,
        "charger_node_pool": charger_pool_mode,
        "usable_osm_stations": n_osm,
        "osm_charger_nodes": [int(n) for n in osm_nodes],
        "conditions": {},
    }

    for battery in BATTERY_CAPACITIES:
        for dem_off in DEMAND_OFFSETS:
            rng = np.random.default_rng(SEED + 1000 * battery + dem_off)
            # Validate against the largest charger set, so the customer draw is
            # clean for every condition that reuses it.
            widest = max(
                (min(c[1], n_osm) if c[2] == "osm" else c[1])
                for c in CHARGER_CONDITIONS
            )
            customer_sets = sample_customer_sets(
                test_nodes,
                node_freq,
                exclude=osm_nodes,
                rng=rng,
                energy=energy,
                nodes_map=nodes_map,
                charger_nodes=osm_nodes[:widest],
            )

            for label, count, source in CHARGER_CONDITIONS:
                k = min(count, n_osm) if source == "osm" else count
                if k < 1:
                    raise SystemExit(
                        f"Condition {label} would have {k} chargers. An EVRP "
                        f"instance needs at least one charging station."
                    )
                c_rng = np.random.default_rng(
                    SEED + zlib.crc32(label.encode()) % 10_000
                )

                if source == "osm":
                    charger_sets = [
                        c_rng.choice(osm_nodes, size=k, replace=False)
                        for _ in range(NUM_INSTANCES)
                    ]
                else:
                    # population-sampled chargers, as in the main experiments,
                    # validated against the same zero row/column test
                    excluded = set(osm_nodes)
                    pool_n = np.array(
                        [n for n in test_nodes if n in node_freq and n not in excluded]
                    )
                    w = np.array([node_freq[n] for n in pool_n], float)
                    charger_sets = [
                        sample_population_chargers(
                            cs, k, pool_n, w, energy, nodes_map, c_rng
                        )
                        for cs in customer_sets
                    ]

                d_rng = np.random.default_rng(SEED + 7 * battery + dem_off)
                dists, node_feats, inst_feats, nodes, n_charge = materialise(
                    customer_sets,
                    charger_sets,
                    energy,
                    nodes_map,
                    battery,
                    dem_off,
                    d_rng,
                )
                demands = (node_feats[:, :, -1] * VEHICLE_CAPACITY).round().astype(int)

                # Nothing below should ever fire, but a silent zero row would
                # hand the solvers a free edge, so we check rather than trust.
                off = ~np.eye(dists.shape[1], dtype=bool)
                n_free = int((dists[:, off] == 0).sum())
                for i in range(len(dists)):
                    if np.any(np.all(dists[i] == 0, axis=1)) or np.any(
                        np.all(dists[i] == 0, axis=0)
                    ):
                        raise RuntimeError(
                            f"instance {i} of b{battery}/d{dem_off}/{label} has an "
                            f"all-zero row or column"
                        )
                if n_free:
                    # generate_sf_matrix rejects only *all*-zero rows/columns, so
                    # isolated unreachable pairs also occur in the instances of
                    # the main experiments. Reported for transparency.
                    print(
                        f"    note: {n_free} isolated off-diagonal zero entries "
                        f"(unreachable pairs), as tolerated by the main pipeline"
                    )

                path = _instance_path(battery, dem_off, label)
                np.savez_compressed(
                    path,
                    dists=dists,
                    node_features=node_feats,
                    instance_features=inst_feats,
                    nodes=nodes,
                    n_charge=np.array([n_charge]),
                )
                fp = _fingerprint(dists, demands)
                manifest["conditions"][f"b{battery}_d{dem_off}_{label}"] = {
                    "n_charge": int(n_charge),
                    "fingerprint": fp,
                    "file": os.path.basename(path),
                }
                print(
                    f"  wrote {os.path.basename(path)}  "
                    f"({n_charge} chargers, fingerprint {fp})"
                )

    with open(os.path.join(INSTANCE_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    total = sum(
        os.path.getsize(os.path.join(INSTANCE_DIR, f)) for f in os.listdir(INSTANCE_DIR)
    )
    print(
        f"\nInstance set written to {INSTANCE_DIR} ({total / 1e6:.0f} MB). "
        f"Copy this directory to every machine that runs the study."
    )


def load_instances(battery: int, dem_off: int, label: str):
    """Load one materialised condition and rebuild the PyG Data objects.

    The Data objects are derived deterministically from the stored arrays, so
    nothing is sampled here either.
    """
    path = _instance_path(battery, dem_off, label)
    if not os.path.isfile(path):
        raise SystemExit(
            f"Missing instance file {path}.\n"
            f"Run  python {os.path.basename(__file__)} --mode prepare  on a machine "
            f"that has the SF graph and energy matrix, then copy "
            f"{os.path.basename(INSTANCE_DIR)}/ across."
        )
    z = np.load(path)
    dists = z["dists"]
    node_feats = z["node_features"]
    inst_feats = z["instance_features"]
    nodes = z["nodes"]
    n_charge = int(z["n_charge"][0])
    demands = (node_feats[:, :, -1] * VEHICLE_CAPACITY).round().astype(int)

    # verify against the manifest, so a half-copied directory is caught
    man_path = os.path.join(INSTANCE_DIR, "manifest.json")
    if os.path.isfile(man_path):
        with open(man_path) as f:
            man = json.load(f)
        entry = man.get("conditions", {}).get(f"b{battery}_d{dem_off}_{label}")
        if entry and entry["fingerprint"] != _fingerprint(dists, demands):
            raise RuntimeError(
                f"{os.path.basename(path)} does not match its manifest fingerprint; "
                f"the instance set is corrupt or partially copied."
            )

    if n_charge < 1:
        raise SystemExit(
            f"{os.path.basename(path)} holds instances with zero charging "
            f"stations. Delete {INSTANCE_DIR} and re-prepare."
        )

    data_list = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(get_asymmetric_data_object)(d, nf, inf, cn)
        for d, nf, inf, cn in zip(dists, node_feats, inst_feats, nodes)
    )
    return data_list, dists, demands, n_charge


# --------------------------------------------------------------------------- #
# 2b. Tour cache (hand-off between the GPU and the CPU run)
# --------------------------------------------------------------------------- #


def _fingerprint(dists: np.ndarray, demands: np.ndarray) -> str:
    """Stable digest of the instances, so a stale cache cannot go unnoticed."""
    h = zlib.crc32(np.ascontiguousarray(np.round(dists, 6)).tobytes())
    h = zlib.crc32(np.ascontiguousarray(demands).tobytes(), h)
    return f"{h:08x}"


def _tour_path(battery: int, dem_off: int, label: str) -> str:
    return os.path.join(TOUR_CACHE_DIR, f"great_b{battery}_d{dem_off}_{label}.json")


def save_great_tours(tours, battery, dem_off, label, dists, demands, secs):
    os.makedirs(TOUR_CACHE_DIR, exist_ok=True)
    path = _tour_path(battery, dem_off, label)
    with open(path, "w") as f:
        json.dump(
            {
                "fingerprint": _fingerprint(dists, demands),
                "seconds": secs,
                "tours": [[int(x) for x in t] for t in tours],
            },
            f,
        )
    print(f"   saved GREAT tours -> {os.path.basename(path)}")


def load_great_tours(battery, dem_off, label, dists, demands):
    """Return (tours, seconds) or (None, None) if unavailable or stale."""
    path = _tour_path(battery, dem_off, label)
    if not os.path.isfile(path):
        return None, None
    with open(path) as f:
        payload = json.load(f)
    expected = _fingerprint(dists, demands)
    if payload.get("fingerprint") != expected:
        raise RuntimeError(
            f"Cached GREAT tours in {path} were produced for different instances "
            f"(fingerprint {payload.get('fingerprint')} != {expected}). The GPU and "
            f"CPU runs must use the same seeds and the same charger node pool; "
            f"delete the cache and re-run the GPU stage if you changed either."
        )
    return payload["tours"], payload["seconds"]


# --------------------------------------------------------------------------- #
# 2c. Model loading (mirrors benchmarking_EVRP.py)
# --------------------------------------------------------------------------- #


def load_config(config_name: str, overrides: Optional[Sequence[str]] = None) -> dict:
    """Compose a hydra config and turn it into the usual ``params`` dict.

    ``benchmarking_EVRP.py`` reads its config through the ``@hydra.main``
    decorator. This script has its own command line, so we compose the same
    config programmatically instead; the resulting ``params`` are identical.
    Pass hydra-style overrides with ``--override key=value``.
    """
    config_dir = os.path.abspath(BENCHMARKING_RL_CONFIGS_PATH)
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=config_name, overrides=list(overrides or []))
    params = set_hyperparams(cfg)
    assert params["task"] == "RL", f"expected an RL config, got task={params['task']}"
    return params


def load_model(config_name: str, device, overrides: Optional[Sequence[str]] = None):
    """Find the trained model whose config matches, and load its weights.

    This follows ``benchmarking_EVRP.py`` step for step: build the model from
    the config, search the trained-model configs for a match, and load the
    checkpoint belonging to that timestamp.
    """
    set_seeds(1234)
    params = load_config(config_name, overrides)
    params["device"] = device

    model = get_model(params)
    model.to(device)
    model.eval()

    configs = get_all_trained_models_configs()
    try:
        conf = get_matching_config(configs, params)
    except AssertionError as exc:
        # get_matching_config asserts that exactly one trained config matches
        raise SystemExit(
            f"Could not uniquely match config '{config_name}' against the trained "
            f"models ({exc}). Either no model was trained with this config, or "
            f"several were. Check BENCHMARKING_RL_CONFIGS_PATH and the trained "
            f"model directory, or select another config with --config."
        ) from exc
    timestamp = conf["timestamp"]
    print(f"Matched trained model with timestamp: {timestamp}")

    model.load_state_dict(torch.load(get_model_file(timestamp), map_location=device))
    print(
        f"Loaded model {timestamp} onto {device} "
        f"(augmentation factor {params.get('augmentation_factor', AUGMENTATION_FACTOR)})"
    )
    return model, params, timestamp


# --------------------------------------------------------------------------- #
# 2d. Post-processing, charger-count aware
# --------------------------------------------------------------------------- #


def post_process_EVRP_tour_k(
    tour, distances, demands, battery_size, vehicle_capacity, chargers: int
):
    """``post_process_EVRP_tour`` with the charger count threaded through.

    The version in ``benchmarking_EVRP.py`` calls ``calculate_path_dist`` and
    ``two_opt`` without forwarding its ``chargers`` argument, so both fall back
    to the module default of five. That is harmless in the main experiments,
    which always use exactly five charging stations, but it is wrong here: with
    ten chargers, nodes 6..10 are charging stations that the cost model would
    not credit with a recharge. The comparison that decides whether a charging
    stop may be deleted is then evaluated under the wrong energy model, and
    stops that the tour genuinely needs get removed, producing an infeasible
    solution. Everything else follows the original step for step.
    """
    charger_nodes = list(range(1, chargers + 1))
    original = list(tour)

    distances_normalized = distances / battery_size
    demands_normalized = (demands / vehicle_capacity).numpy()

    tour = collapse_zeros(tour)

    # Phase 1: drop depot visits that are neither necessary nor beneficial
    depot_locations = [i for i, x in enumerate(tour) if x == 0]
    num_skipped = 0
    for index_to_skip in depot_locations[1:-1]:
        reduced = [x for i, x in enumerate(tour) if i != index_to_skip - num_skipped]
        if (
            calculate_path_dist(reduced, distances_normalized, chargers=chargers)
            <= calculate_path_dist(tour, distances_normalized, chargers=chargers)
            and respects_vehicle_capa(reduced, demands_normalized)
            and respects_vehicle_battery(reduced, distances_normalized, charger_nodes)
        ):
            tour = reduced
            num_skipped += 1

    # Phase 1b: drop charging stops that are neither necessary nor beneficial
    charger_locations = [i for i, x in enumerate(tour) if x in charger_nodes]
    num_skipped = 0
    for index_to_skip in charger_locations:
        reduced = [x for i, x in enumerate(tour) if i != index_to_skip - num_skipped]
        if calculate_path_dist(
            reduced, distances_normalized, chargers=chargers
        ) <= calculate_path_dist(
            tour, distances_normalized, chargers=chargers
        ) and respects_vehicle_battery(reduced, distances_normalized, charger_nodes):
            tour = reduced
            num_skipped += 1

    # Phase 2: 2-opt within each stretch between two consecutive stops.
    # two_opt() also calls calculate_path_dist without forwarding the charger
    # count, so it is reimplemented here for the same reason.
    def two_opt_k(path, D, prefix):
        best = path[:]
        best_d = calculate_path_dist(prefix + best, D, chargers=chargers)
        improved = True
        while improved:
            improved = False
            for i in range(1, len(best) - 2):
                for j in range(i + 1, len(best) - 1):
                    cand = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                    d = calculate_path_dist(prefix + cand, D, chargers=chargers)
                    if d < best_d:
                        best, best_d, improved = cand, d, True
                        break
                if improved:
                    break
        return best

    stops = [i for i, x in enumerate(tour) if x in [0] + charger_nodes]
    optimized = []
    sub = tour
    for i in range(len(stops) - 1):
        sub = tour[stops[i] : stops[i + 1] + 1]
        sub = two_opt_k(sub, distances_normalized, optimized)
        optimized.extend(sub[:-1])
    optimized.append(sub[-1])

    # Post-processing is an optimisation, never a risk: if it somehow returns a
    # battery-infeasible tour, keep the input, which the decoder's masking
    # already guarantees to be feasible.
    if not respects_vehicle_battery(optimized, distances_normalized, charger_nodes):
        return original
    return optimized


# --------------------------------------------------------------------------- #
# 3. Solvers (charger-count aware)
# --------------------------------------------------------------------------- #


def call_HGS_k(
    dists: np.ndarray, demands: np.ndarray, n_charge: int, time_limit=None
) -> List[int]:
    """``call_HGS`` from benchmarking_EVRP.py, generalised to k chargers.

    The original hardcodes the five-charger layout; here the offset follows
    ``n_charge`` so the same routine works for 3, 5 and 10.
    """
    from great.utils.tour_wrapper import get_hgs_results_dists_cvrp

    keep = np.r_[0, np.arange(1 + n_charge, dists.shape[0])]
    subD = dists[np.ix_(keep, keep)]
    dems = demands[1 + n_charge :].tolist()

    hgs_tour = get_hgs_results_dists_cvrp(
        subD, [0] + dems, 50, False, TIME_LIMIT=time_limit
    )
    # map CVRP indices back into the full node ordering
    return [x + n_charge if x != 0 else x for x in hgs_tour]


def add_charging(tour, dists, battery_scaled, n_charge):
    """Greedy charger insertion, exactly as used for the HGS baseline.

    ``add_charging_lookahead`` expects the energy matrix already normalised by
    the battery size and the chargers as an index *range*, so the k-charger
    layout is passed as ``range(1, 1 + k)``.
    """
    from benchmarking_EVRP import add_charging_lookahead

    return add_charging_lookahead(
        tour, dists / battery_scaled, chargers=range(1, 1 + n_charge)
    )


def solve_all(
    method: str,
    data_list,
    dists,
    demands,
    battery,
    n_charge,
    model,
    params,
    budget=None,
    warm_start=None,
):
    """Run one method over all instances; return (tours, wall_clock_seconds)."""
    start = time.time()

    if method in ("great", "great_2opt"):
        loader = DataLoader(data_list, batch_size=GREAT_BATCH_SIZE)
        tours = []
        model.num_chargers = n_charge  # zero-shot for k != 5
        aug = params.get("augmentation_factor", AUGMENTATION_FACTOR)
        with torch.no_grad():
            for vdata in loader:
                vdata.to(params["device"])
                _, best_pi = model.get_tour(vdata, augmentation_factor=aug)
                tours.extend(best_pi.cpu().numpy().tolist())
        if method == "great_2opt":
            # float64, not the int64 default: see the note in evaluate()
            tours = [
                post_process_EVRP_tour_k(
                    t,
                    dists[i],
                    torch.tensor(demands[i], dtype=torch.float64),
                    battery * 0.6,
                    VEHICLE_CAPACITY,
                    chargers=n_charge,
                )
                for i, t in enumerate(tours)
            ]

    elif method == "hgs":
        cvrp = Parallel(n_jobs=N_JOBS, verbose=0)(
            delayed(call_HGS_k)(dists[i], demands[i], n_charge, HGS_TIME_LIMIT)
            for i in range(len(data_list))
        )
        tours = [
            add_charging(t, dists[i], battery * 0.6, n_charge)
            for i, t in enumerate(cvrp)
        ]

    elif method.startswith("alns"):
        init = warm_start if warm_start is not None else [None] * len(data_list)
        tours = Parallel(n_jobs=N_JOBS, verbose=0)(
            delayed(call_ALNS)(
                dists[i],
                demands[i],
                battery * 0.6,
                vehicle_capacity=VEHICLE_CAPACITY,
                chargers=n_charge,
                time_limit=budget,
                seed=1234,
                initial_tour=init[i],
            )
            for i in range(len(data_list))
        )

    else:
        raise ValueError(f"Unknown method {method}")

    return tours, time.time() - start


def evaluate(tours, dists, demands, battery, n_charge) -> np.ndarray:
    """Per-instance energy consumption of the given tours.

    ``validate_EVRP_tour`` returns ``(actual_energy_consumed, charger_visits)``.
    It does *not* return a feasibility flag: infeasibility is signalled by the
    assertions inside it (load over capacity, SoC below zero, an unvisited
    customer, a tour not starting and ending at the depot), which raise. A tour
    with zero charger visits is perfectly feasible and in fact common with a
    large battery and low demands, so it must not be treated as a failure.
    """
    energies, no_charge = [], 0
    for i, tour in enumerate(tours):
        # dtype matters here: torch promotes int64 / python-float only to
        # float32 (its default floating dtype), not float64. float32's
        # machine epsilon (~1.2e-7) is ~100x larger than the 1e-9 tolerance
        # validate_EVRP_tour uses for a load that sums to exactly capacity,
        # so an int64 tensor makes that assertion fail on ~5% of genuinely
        # feasible, exactly-full loads. Casting to float64 first keeps the
        # accumulation error far below the tolerance, matching the precision
        # validate_EVRP_tour was written against.
        try:
            e, charger_visits = validate_EVRP_tour(
                dists[i],
                torch.tensor(demands[i], dtype=torch.float64),
                battery * 0.6,
                tour,
                VEHICLE_CAPACITY,
                chargers=n_charge,
            )
        except AssertionError as exc:
            raise RuntimeError(
                f"Infeasible tour for instance {i} "
                f"(battery {battery} kWh, {n_charge} chargers): "
                f"validate_EVRP_tour assertion failed"
            ) from exc
        if charger_visits == 0:
            no_charge += 1
        energies.append(float(e))

    if no_charge:
        print(
            f"    {no_charge}/{len(tours)} tours needed no charging stop "
            f"(expected with a large battery and low demands)"
        )
    return np.array(energies)


# --------------------------------------------------------------------------- #
# 4. Reporting
# --------------------------------------------------------------------------- #


def paired_stats(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float, float]:
    """Mean per-instance relative gap of ``a`` w.r.t. ``b``, its 95% CI, win %."""
    g = (a - b) / b * 100.0
    mean = float(g.mean())
    se = float(g.std(ddof=1) / np.sqrt(len(g)))
    return mean, mean - 1.96 * se, mean + 1.96 * se, float((a < b).mean() * 100.0)


def latex_table(results, n_osm_chargers: int) -> str:
    """One table: rows = method, column groups = charger condition."""
    conditions = [c[0] for c in CHARGER_CONDITIONS]
    methods = sorted({m for (_, _, _, m) in results})

    lines = [
        r"\begin{table*}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Charger sensitivity on San Francisco. Charging stations are the "
        rf"real OpenStreetMap locations ({n_osm_chargers} usable stations); OSM$k$ "
        r"draws $k$ of them per instance, POP5 is the population-density sampling of "
        r"the main experiments. All conditions share the same 100 customer sets per "
        r"configuration, so differences are due to the chargers alone. Energy in kWh, "
        r"lower is better.}",
        r"\label{tab:charger-sensitivity}",
        r"\begin{tabular}{ll" + "r" * len(conditions) + "}",
        r"\toprule",
        r"Battery (kWh) & Method & " + " & ".join(conditions) + r" \\",
        r"\midrule",
    ]

    for battery in BATTERY_CAPACITIES:
        for dem in DEMAND_OFFSETS:
            lines.append(
                rf"\multicolumn{{{2 + len(conditions)}}}{{l}}{{\emph{{Battery "
                rf"{battery}\,kWh, demand $\{{{dem + 1},\ldots,{dem + 9}\}}$}}}} \\"
            )
            for method in methods:
                cells = []
                for cond in conditions:
                    key = (battery, dem, cond, method)
                    cells.append(
                        f"{np.mean(results[key]):.2f}" if key in results else "--"
                    )
                lines.append(rf"  & {method} & " + " & ".join(cells) + r" \\")
            lines.append(r"\midrule")

    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 5. Main
# --------------------------------------------------------------------------- #


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["smoke", "prepare", "auto", "gpu", "cpu", "all"],
        default="auto",
        help="auto: run the GPU methods if a CUDA device is visible, otherwise "
        "the CPU methods. gpu: GREAT only. cpu: HGS/ALNS (plus the 2-opt "
        "post-processing and the GREAT-warm-started ALNS if cached GREAT "
        "tours are found). all: everything in one process. smoke: tiny "
        "end-to-end self-test on CPU, run this first. prepare: only "
        "generate and save the instance set.",
    )
    ap.add_argument(
        "--methods",
        nargs="+",
        default=None,
        choices=ALL_METHODS,
        help="explicit method list; overrides --mode",
    )
    ap.add_argument(
        "--charger-node-pool",
        choices=["test", "all"],
        default="test",
        help="snap OSM stations to the nearest test-split node "
        "(keeps the train/test node split intact) or to the "
        "nearest node of the whole graph (true locations)",
    )
    ap.add_argument(
        "--charger-max-unreachable-frac",
        type=float,
        default=0.0,
        metavar="F",
        help="a charging station is kept only if at most this "
        "fraction of healthy pool nodes is unreachable from or "
        "to it (default 0.0, i.e. fully connected)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="build instances and report charger statistics only",
    )
    ap.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=f"hydra config name under BENCHMARKING_RL_CONFIGS_PATH, "
        f"as in benchmarking_EVRP.py (default: {DEFAULT_CONFIG})",
    )
    ap.add_argument(
        "--override",
        nargs="*",
        default=None,
        metavar="KEY=VALUE",
        help="hydra-style config overrides, e.g. " "--override augmentation_factor=8",
    )
    args = ap.parse_args()

    # ---- resolve mode -> device and method list -------------------------
    global NUM_INSTANCES, BATTERY_CAPACITIES, DEMAND_OFFSETS
    global ALNS_BUDGETS, TOUR_CACHE_DIR, INSTANCE_DIR

    cuda_available = torch.cuda.is_available()
    mode = args.mode

    checks = []  # (description, ok) collected during a smoke run
    smoke = mode == "smoke"
    if smoke:
        NUM_INSTANCES = SMOKE_NUM_INSTANCES
        BATTERY_CAPACITIES = list(SMOKE_BATTERIES)
        DEMAND_OFFSETS = list(SMOKE_DEMANDS)
        ALNS_BUDGETS = list(SMOKE_ALNS_BUDGETS)
        TOUR_CACHE_DIR = SMOKE_TOUR_CACHE_DIR
        INSTANCE_DIR = SMOKE_INSTANCE_DIR
        print("=" * 70)
        print(
            "SMOKE TEST: %d instances, battery %s, demand offset %s, ALNS %ss"
            % (NUM_INSTANCES, BATTERY_CAPACITIES, DEMAND_OFFSETS, ALNS_BUDGETS)
        )
        print("Everything runs on CPU. Nothing is written to the real tour cache.")
        print("=" * 70)
    if mode == "auto":
        mode = "gpu" if cuda_available else "cpu"
        print(
            f"Auto-detected: CUDA {'available' if cuda_available else 'not available'} "
            f"-> running in '{mode}' mode"
        )
    if mode == "gpu" and not cuda_available:
        raise SystemExit("--mode gpu requested but torch.cuda.is_available() is False.")

    prepare_only = mode == "prepare"
    if prepare_only:
        methods = []
    elif args.methods is not None:
        methods = list(args.methods)
    elif smoke:
        methods = list(ALL_METHODS)  # exercise every path
    elif mode == "gpu":
        methods = list(GPU_METHODS)
    elif mode == "cpu":
        methods = list(CPU_METHODS)
    else:
        methods = list(ALL_METHODS)

    device = (
        torch.device("cpu")
        if (smoke or prepare_only)
        else torch.device(
            "cuda" if (mode in ("gpu", "all") and cuda_available) else "cpu"
        )
    )
    print(f"Mode '{mode}' | device {device} | methods: {', '.join(methods)}")
    if mode == "cpu":
        print(
            f"GREAT is not decoded in this mode; cached tours are read from "
            f"{TOUR_CACHE_DIR} when present."
        )

    # The SF assets are needed only to *build* the instance set. Once
    # charger_study_instances/ exists, later stages run without osmnx, without
    # the road graph and without the full energy matrix.
    manifest_path = os.path.join(INSTANCE_DIR, "manifest.json")
    need_prepare = prepare_only or smoke or not os.path.isfile(manifest_path)

    if not need_prepare:
        with open(manifest_path) as f:
            man = json.load(f)
        print(
            f"Using existing instance set in {INSTANCE_DIR}\n"
            f"  created {man['created']} | {man['num_instances']} instances "
            f"| charger pool '{man['charger_node_pool']}' "
            f"| {man['usable_osm_stations']} usable OSM stations"
        )
        if man["num_instances"] != NUM_INSTANCES:
            raise SystemExit(
                f"Instance set holds {man['num_instances']} instances but this run "
                f"expects {NUM_INSTANCES}. Delete {INSTANCE_DIR} and re-prepare."
            )
        run_study(methods, mode, device, args, smoke, checks=[])
        return

    if os.path.isfile(manifest_path):
        print(
            f"!! {INSTANCE_DIR} already holds an instance set; it will be "
            f"regenerated and overwritten. The seeds are fixed, so the result "
            f"is identical unless the charger pool or the OSM cache changed."
        )

    graph, energy, nodes_map, node_freq, test_nodes = load_sf_assets()
    if smoke:
        checks.append(
            (
                "saved SF graph and energy matrix load",
                energy.ndim == 2 and energy.shape[0] == energy.shape[1],
            )
        )
        checks.append(("test-node split non-empty", len(test_nodes) > 0))

    charger_coords = fetch_osm_chargers()
    pool = test_nodes if args.charger_node_pool == "test" else None
    osm_nodes = snap_chargers_to_nodes(
        charger_coords,
        graph,
        nodes_map,
        energy,
        allowed_nodes=pool,
        max_unreachable_frac=args.charger_max_unreachable_frac,
    )
    n_osm = len(osm_nodes)
    print(f"\nUsable real charging stations: {n_osm}")

    min_needed = min(c[1] for c in CHARGER_CONDITIONS if c[2] == "osm")
    if n_osm < min_needed:
        raise SystemExit(
            f"Only {n_osm} usable charging stations, but the smallest OSM "
            f"condition needs {min_needed}.\n"
            f"Nothing downstream can work with this: an instance with zero "
            f"chargers is not an EVRP and the model's charger reduction fails.\n"
            f"Try, in order:\n"
            f"  * --charger-node-pool all      (snap to any graph node, not "
            f"only the test split)\n"
            f"  * --charger-max-unreachable-frac 0.01   (tolerate a few "
            f"unreachable pairs per station)\n"
            f"  * delete the OSM cache and refetch, in case the download was "
            f"incomplete"
        )
    if smoke:
        checks.append(("OSM charging stations fetched", len(charger_coords) > 0))
        checks.append((f"at least 10 usable stations (have {n_osm})", n_osm >= 10))

    max_needed = max(c[1] for c in CHARGER_CONDITIONS if c[2] == "osm")
    effective = {
        label: (min(count, n_osm) if source == "osm" else count)
        for label, count, source in CHARGER_CONDITIONS
    }
    print(
        "Effective charger counts per condition: "
        + ", ".join(f"{k}={v}" for k, v in effective.items())
    )
    if n_osm < max_needed:
        print(
            f"!! Only {n_osm} usable stations, fewer than the largest requested "
            f"condition ({max_needed}). Conditions above {n_osm} fall back to all "
            f"{n_osm} stations; report this number in the paper."
        )
        osm_counts = [v for li, v in effective.items() if li.startswith("OSM")]
        if len(set(osm_counts)) < len(osm_counts):
            print(
                "!! Two OSM conditions now have the same number of chargers and "
                "are therefore duplicates. Edit CHARGER_CONDITIONS before running "
                "the full study."
            )

    if args.dry_run:
        print("\nDry run: stopping before instance construction.")
        return

    # ---- materialise the instance set -----------------------------------
    print(f"\nGenerating instance set in {INSTANCE_DIR} ...")
    prepare_instances(
        energy, nodes_map, node_freq, test_nodes, osm_nodes, args.charger_node_pool
    )
    if smoke:
        checks.append(
            (
                "instance set written",
                os.path.isfile(os.path.join(INSTANCE_DIR, "manifest.json")),
            )
        )
    if prepare_only:
        print("\nPrepare finished. Now run the study with --mode gpu / --mode cpu.")
        return

    run_study(methods, mode, device, args, smoke, checks)

    return


def run_study(methods, mode, device, args, smoke, checks):
    """Solve every materialised condition with the requested methods."""
    # ---- model -----------------------------------------------------------
    model = params = None
    if "great" in methods:
        model, params, _ = load_model(args.config, device, args.override)

    results: Dict[Tuple, np.ndarray] = {}

    for battery in BATTERY_CAPACITIES:
        for dem_off in DEMAND_OFFSETS:
            print(
                f"\n{'=' * 70}\nBattery {battery} kWh | demand offset {dem_off}\n"
                f"{'=' * 70}"
            )

            for label, _count, _source in CHARGER_CONDITIONS:
                # Nothing is sampled here: the arrays come straight off disk,
                # which is what guarantees the GPU and CPU stages see byte
                # identical instances.
                data_list, dists, demands, n_charge = load_instances(
                    battery, dem_off, label
                )
                print(
                    f"\n-- {label}: {n_charge} chargers, "
                    f"{len(data_list)} instances, matrix {dists.shape[1]}x{dists.shape[2]}"
                )

                if smoke:
                    exp = 1 + n_charge + INSTANCE_SIZE
                    checks.append(
                        (
                            f"{label}: matrix is {exp}x{exp}",
                            dists.shape[1] == exp and dists.shape[2] == exp,
                        )
                    )
                    checks.append(
                        (
                            f"{label}: energies are non-trivial",
                            bool(np.abs(dists).sum() > 0),
                        )
                    )
                    checks.append(
                        (
                            f"{label}: negative (regenerative) edges present",
                            bool((dists < 0).any()),
                        )
                    )
                    # depot carries the -1 marker (normalised), which the
                    # x capacity recovery turns into -VEHICLE_CAPACITY, and
                    # chargers carry 0 -- matching generate_data_ECVRP.
                    checks.append(
                        (f"{label}: depot demand marker negative", demands[0][0] < 0)
                    )
                    checks.append(
                        (
                            f"{label}: chargers carry zero demand",
                            bool((demands[0][1 : 1 + n_charge] == 0).all()),
                        )
                    )
                    cust = demands[:, 1 + n_charge :]
                    checks.append(
                        (
                            f"{label}: customer demands in [{dem_off + 1}, {dem_off + 9}]",
                            bool(
                                cust.min() >= dem_off + 1 and cust.max() <= dem_off + 9
                            ),
                        )
                    )

                great_tours = hgs_tours = great_raw = None

                # In CPU mode the GREAT tours come from the GPU run. They are
                # also needed by great_2opt and by the GREAT-warm-started ALNS.
                if "great" not in methods and (
                    {"great_2opt", "alns_great"} & set(methods)
                ):
                    cached, cached_secs = load_great_tours(
                        battery, dem_off, label, dists, demands
                    )
                    if cached is None:
                        print(
                            "   no cached GREAT tours: skipping great_2opt "
                            "and alns_great for this condition"
                        )
                    else:
                        great_raw = cached
                        e = evaluate(great_raw, dists, demands, battery, n_charge)
                        results[(battery, dem_off, label, "great")] = e
                        print(
                            f"   {'great (cached)':<20} {e.mean():8.2f} kWh   "
                            f"{_fmt_time(cached_secs)}"
                        )

                for method in methods:
                    budgets = ALNS_BUDGETS if method.startswith("alns") else [None]
                    for budget in budgets:
                        warm = None
                        if method == "alns_hgs":
                            warm = hgs_tours
                        elif method == "alns_great":
                            warm = great_tours
                        if method == "great_2opt" and "great" not in methods:
                            if great_raw is None:
                                print("   skip great_2opt: no GREAT tours")
                                continue
                            t0 = time.time()
                            # float64, not the int64 default: see the note
                            # in evaluate()
                            tours = [
                                post_process_EVRP_tour_k(
                                    t,
                                    dists[i],
                                    torch.tensor(demands[i], dtype=torch.float64),
                                    battery * 0.6,
                                    VEHICLE_CAPACITY,
                                    chargers=n_charge,
                                )
                                for i, t in enumerate(great_raw)
                            ]
                            secs = time.time() - t0
                            e = evaluate(tours, dists, demands, battery, n_charge)
                            great_tours = tours
                            results[(battery, dem_off, label, "great_2opt")] = e
                            print(
                                f"   {'great_2opt':<20} {e.mean():8.2f} kWh   "
                                f"{_fmt_time(secs)}"
                            )
                            continue

                        if method.startswith("alns_") and warm is None:
                            print(f"   skip {method}: warm start not available")
                            continue

                        tours, secs = solve_all(
                            method,
                            data_list,
                            dists,
                            demands,
                            battery,
                            n_charge,
                            model,
                            params,
                            budget=budget,
                            warm_start=warm,
                        )
                        e = evaluate(tours, dists, demands, battery, n_charge)

                        if method == "great":
                            save_great_tours(
                                tours, battery, dem_off, label, dists, demands, secs
                            )
                        elif method == "great_2opt":
                            great_tours = tours
                        elif method == "hgs":
                            hgs_tours = tours

                        name = method if budget is None else f"{method}({budget:g}s)"
                        results[(battery, dem_off, label, name)] = e
                        print(f"   {name:<20} {e.mean():8.2f} kWh   {_fmt_time(secs)}")

    # ---- smoke: verify the GPU -> CPU tour hand-off ----------------------
    if smoke:
        b, d = BATTERY_CAPACITIES[0], DEMAND_OFFSETS[0]
        label0 = CHARGER_CONDITIONS[0][0]
        path = _tour_path(b, d, label0)
        checks.append(("GREAT tours written for the CPU run", os.path.isfile(path)))
        if os.path.isfile(path):
            # The instances themselves now come off disk, so the two stages
            # cannot diverge by construction. What this still checks is that
            # the tour cache belongs to *this* instance set: copying a stale
            # charger_study_tours/ from an earlier prepare would otherwise pair
            # GREAT tours with different instances.
            #
            # Only a fingerprint mismatch is a test failure; a coding error
            # here should surface as a traceback, not as a silent FAIL.
            try:
                _, dd, dem, _ = load_instances(b, d, label0)
                cached, _ = load_great_tours(b, d, label0, dd, dem)
                ok = cached is not None and len(cached) == NUM_INSTANCES
                checks.append(
                    ("cached tours match the saved instances (fingerprint)", ok)
                )
            except RuntimeError as exc:  # raised on fingerprint mismatch
                print(f"   tour cache does not match the instance set: {exc}")
                checks.append(
                    ("cached tours match the saved instances (fingerprint)", False)
                )

        checks.append(("every method produced feasible tours", len(results) > 0))

    # ---- reporting -------------------------------------------------------
    print(
        "\n"
        + "=" * 70
        + "\nPaired comparison: OSM5 vs POP5 (placement effect)\n"
        + "=" * 70
    )
    for battery in BATTERY_CAPACITIES:
        for dem_off in DEMAND_OFFSETS:
            for method in sorted({m for (_, _, _, m) in results}):
                a = results.get((battery, dem_off, "OSM5", method))
                b = results.get((battery, dem_off, "POP5", method))
                if a is None or b is None:
                    continue
                mean, lo, hi, win = paired_stats(a, b)
                print(
                    f"  b={battery:<3} dem={dem_off:<3} {method:<20} "
                    f"gap {mean:+6.2f}%  CI [{lo:+.2f}, {hi:+.2f}]  win {win:5.1f}%"
                )

    # the usable-station count lives in the manifest, so the table caption is
    # correct no matter which stage produced the numbers
    n_osm_reported = "?"
    man_path = os.path.join(INSTANCE_DIR, "manifest.json")
    if os.path.isfile(man_path):
        with open(man_path) as f:
            n_osm_reported = json.load(f).get("usable_osm_stations", "?")
    print("\n\n" + latex_table(results, n_osm_reported))

    out = os.path.join(os.getcwd(), f"charger_study_results_{mode}.npz")
    np.savez_compressed(
        out,
        **{f"{b}_{d}_{c}_{m}": v for (b, d, c, m), v in results.items()},
    )
    print(f"\nPer-instance energies saved to {out}")

    if smoke:
        print("\n" + "=" * 70)
        print("SMOKE TEST SUMMARY")
        print("=" * 70)
        for desc, ok in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {desc}")
        failed = [d for d, ok in checks if not ok]
        print("=" * 70)
        if failed:
            print(f"{len(failed)} check(s) FAILED. Fix these before the cluster run.")
            raise SystemExit(1)
        script = os.path.basename(__file__)
        real_cache = os.path.basename(TOUR_CACHE_DIR).replace("_smoke", "")
        smoke_cache = os.path.basename(TOUR_CACHE_DIR)
        print("All checks passed. Next:")
        print(f"  1) cluster (GPU):  python {script}          # auto -> gpu")
        print(f"  2) copy {real_cache}/ to the CPU machine")
        print(f"  3) CPU machine:    python {script}          # auto -> cpu")
        print(
            f"\nSmoke artefacts ({smoke_cache}/ and "
            f"charger_study_results_smoke.npz) can be deleted."
        )


if __name__ == "__main__":
    main()
