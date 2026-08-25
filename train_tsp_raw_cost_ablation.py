#!/usr/bin/env python3
"""
GREAT edge-feature ablation for TSP: raw cost matrix only
=========================================================

Trains (or reuses) a GREAT model whose only edge input is the raw cost entry
c_ij, i.e. WITHOUT the four engineered comparison features of Section 5.3:

    4. c_ij vs. the cheapest cost from any k to j
    5. c_ij vs. the average cost from any k to j
    6. c_ij vs. the cheapest cost from i to any k
    7. c_ij vs. the average cost from i to any k

and then benchmarks it side by side with the published GREAT models (all five
channels) and the published MatNet model, finally emitting a LaTeX table.

Why TSP is the right place for this test
----------------------------------------
MatNet's encoder consumes exactly one scalar per node pair: in
`great/models/matnet.py`, `MixedScore_MultiHeadAttention` stacks
`[dot_product_score, cost_mat_score]` and mixes them with `mix1_weight` of shape
`(head_num, 2, ms_hidden_dim)`. Multi-channel edge input would require changing
that architecture, not its configuration. For CVRP and OP, MatNet still receives
the node-level demands/prizes -- `MatNet_Encoder.forward` writes them into
`col_emb[:, :, -1]` -- so GREAT's extra channels there are partly problem
definition rather than feature engineering. On TSP there is no such ambiguity:
the four extra channels are purely hand-crafted, so `--feature-mode cost` puts
GREAT and MatNet on *identical* information and isolates the encoder.

Everything else -- data generation, REINFORCE loss with POMO rollouts, decoder,
Adam(1e-4, wd 1e-6), the 400 epochs x 25,000 instances / 40-dataset schedule,
scaling augmentation, seeds -- is taken unchanged from the repository.

What this script does, in order
-------------------------------
1. Ablation model: if a checkpoint already exists in the output directory, it is
   loaded and training is SKIPPED. Otherwise the model is trained and saved.
   (Override with --force-retrain.)
2. Reference models: two, and only two, are put next to the ablation model --
   MatNet (the external baseline this ablation is meant to be comparable with)
   and the published GREAT of the SAME variant with all five channels. Both are
   located automatically by scanning the `training_*.txt` configs under
   `final_models/`, which is the same information `benchmarking_RL.py` matches
   on. The other GREAT variant is deliberately excluded: it was never retrained
   on cost-only input, so a row for it would vary the encoder variant and the
   feature set at the same time.
3. Evaluation: every model is decoded on the standard 10,000-instance test set
   (seed 424242) at augmentation 1/8/32 -> the x1/x9/x33 columns of Table 6.
   Tours already cached in `final_models/configs/<timestamp>_toursx<f>.txt` are
   reused verbatim instead of being recomputed, and newly decoded tours are
   written back in the same format for the next run.
4. A LaTeX table (booktabs) is written to the output directory and printed.

Where to put this file
----------------------
The root of the GREAT repository, next to `train.py`, so that `import great...`
resolves.

Usage
-----
The whole study (trains the raw-cost model only if it does not exist yet, then
evaluates it together with the full-feature GREAT of the same variant and
MatNet, then writes the table):

    python train_tsp_raw_cost_ablation.py

Evaluation only, never training (aborts if the checkpoint is missing):

    python train_tsp_raw_cost_ablation.py --no-train

Point at a specific ablation checkpoint:

    python train_tsp_raw_cost_ablation.py --ablation-ckpt path/to/model.ckpt

Regenerate the table from the JSON of a previous run, without touching the GPU:

    python train_tsp_raw_cost_ablation.py --table-only

Quick end-to-end pipeline check:

    python train_tsp_raw_cost_ablation.py --smoke-test

Cost
----
Training mirrors the paper's budget: ~60 h on a single A40 for TSP100. Decoding
the ablation model on 10,000 instances at x1+x9+x33 takes on the order of an
hour; the reference models cost nothing when their tours are cached.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from datetime import datetime

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_adj
from tqdm import tqdm

from great.dataset.dataset import GREATRLDataset, TestDataset
from great.models.tsp_model import GREATRL_TSP
from great.utils.constants import BENCHMARKING_RL_CONFIGS_PATH, TEST_DATA_LOAD_PATH
from great.utils.utils import get_all_trained_models_configs, get_model_file, set_seeds

# ---------------------------------------------------------------------------
# Edge-feature layout for TSP
# ---------------------------------------------------------------------------
# `great/dataset/data_object.py::get_asymmetric_data_object` (and `get_data_object`
# for EUC) builds the per-edge vector as [raw cost] + get_augmented_edge_features_asy(),
# giving 5 columns for TSP:
#
#     column 0    : raw cost c_ij                      <- the only thing MatNet sees
#     columns 1-4 : the four engineered comparisons    <- ablated by --feature-mode cost
#
N_EDGE_COLUMNS_TSP = 5
FEATURE_MODES = {"cost": [0], "full": [0, 1, 2, 3, 4]}

# Human-readable description of the encoder input, used in the LaTeX table.
INPUT_DESCRIPTION = {
    "cost": r"$c_{ij}$ only",
    "full": r"$c_{ij}$ + 4 engineered",
    "matnet": r"$c_{ij}$ only",
}


class EdgeFeatureSubset:
    """PyG transform: keep only a subset of the edge-attribute columns.

    Applied lazily in `Dataset.__getitem__`, so the instances themselves are
    generated exactly as in the paper and only the *model input* is restricted --
    the ablation cannot leak through a different data-generation path.

    Column 0 stays first, because the models and the RL environment read the cost
    matrix as `edge_attr[..., 0]`.
    """

    def __init__(self, keep_cols):
        self.keep_cols = list(keep_cols)
        assert self.keep_cols[0] == 0, "column 0 (the raw cost) must be kept"
        self.identity = self.keep_cols == list(range(N_EDGE_COLUMNS_TSP))
        self._index = torch.tensor(self.keep_cols, dtype=torch.long)

    def __call__(self, data):
        if self.identity:
            return data
        edge_attr = data.edge_attr
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(1)
        if edge_attr.size(1) == len(self.keep_cols):
            return data  # already reduced (some PyG versions hand out cached objects)
        if edge_attr.size(1) != N_EDGE_COLUMNS_TSP:
            raise RuntimeError(
                f"Expected {N_EDGE_COLUMNS_TSP} edge-attribute columns for TSP, "
                f"found {edge_attr.size(1)}. The layout produced by "
                f"get_asymmetric_data_object() must have changed."
            )
        # index_select allocates a fresh tensor, so the in-place rescaling the
        # model applies during augmentation cannot touch the stored dataset.
        data.edge_attr = edge_attr.index_select(1, self._index).contiguous()
        return data

    def __repr__(self):
        return f"EdgeFeatureSubset(keep={self.keep_cols})"


# ---------------------------------------------------------------------------
# Model / data
# ---------------------------------------------------------------------------
def build_model(args, initial_dim, nodeless, matnet=False):
    """Same as great/utils/utils.py::get_model for TSP, but with a configurable
    initial_dim instead of the hard-coded 5."""
    return GREATRL_TSP(
        initial_dim=initial_dim,
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        num_layers=args.num_layers,
        num_nodes=args.instance_size,
        group_size=args.instance_size,
        final_node_layer=args.final_node_layer,
        nodeless=nodeless,
        # matches set_hyperparams: TMAT/XASY/MIX are asymmetric, EUC is not
        asymmetric=args.distribution in ("TMAT", "XASY", "MIX"),
        matnet=matnet,
        pointerformer=False,
    )


def make_train_dataset(args, transform, dataset_size, seed, set_type):
    return GREATRLDataset(
        transform=transform,
        data_dist=args.distribution,
        dataset_size=dataset_size,
        problem="TSP",
        instance_size=args.instance_size,
        seed=seed,
        set_type=set_type,
        save_raw_data=False,
        save_processed_data=False,
    )


def make_test_dataset(args):
    """The benchmark test set of benchmarking_RL.py, without a transform.

    Identical arguments (in particular seed=424242 and dataset_size), so the
    cached `.pt` under `great/dataset/data/processed/` is shared with that script
    and the instance ORDER matches the stored tour files. The transform is
    attached later, per model, via `dataset.transform = ...`.
    """
    if args.distribution == "EUC":
        return TestDataset()
    return GREATRLDataset(
        data_dist=args.distribution,
        dataset_size=args.eval_size,
        problem="TSP",
        instance_size=args.instance_size,
        seed=424242,
        save_raw_data=True,
        save_processed_data=True,
    )


# ---------------------------------------------------------------------------
# Locating the published reference models
# ---------------------------------------------------------------------------
def find_reference_model(args, nodeless, matnet):
    """Find a shipped checkpoint by the config keys benchmarking_RL.py matches on.

    Returns (timestamp, checkpoint_path) or None. Rather than requiring every
    config key to agree (as `get_matching_config` does), we filter on the keys
    that actually identify the experiment, which keeps the script working if
    unrelated bookkeeping fields differ.
    """
    wanted = {
        "problem": "TSP",
        "task": "RL",
        "data_distribution": args.distribution,
        "instance_size": args.instance_size,
        "nodeless": nodeless,
        "matnet": matnet,
        "pointerformer": False,
    }
    matches = [
        conf
        for conf in get_all_trained_models_configs()
        if all(conf.get(k) == v for k, v in wanted.items())
    ]
    if not matches:
        return None
    if len(matches) > 1:
        stamps = [c["timestamp"] for c in matches]
        print(f"  ! several checkpoints match {wanted}: {stamps} -- using {stamps[0]}")
    timestamp = matches[0]["timestamp"]
    try:
        return timestamp, get_model_file(timestamp)
    except AssertionError as e:
        print(f"  ! could not resolve a checkpoint for {timestamp}: {e}")
        return None


# ---------------------------------------------------------------------------
# Cached tours (same on-disk format as benchmarking_RL.py)
# ---------------------------------------------------------------------------
def tour_file_path(timestamp, aug_factor):
    return os.path.join(
        BENCHMARKING_RL_CONFIGS_PATH, f"{timestamp}_toursx{aug_factor}.txt"
    )


def load_cached_tours(timestamp, aug_factor):
    """Return (tours, elapsed_seconds) or None. Mirrors benchmarking_RL.load_tours."""
    path = tour_file_path(timestamp, aug_factor)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r") as f:
            lines = f.readlines()
        elapsed = float(lines[-1].split()[-1])
        tours = [
            [int(x) for x in line.split(",")] for line in lines[:-1] if line.strip()
        ]
    except (ValueError, IndexError) as e:
        print(f"  ! could not parse {os.path.basename(path)} ({e}) -- recomputing")
        return None
    return tours, elapsed


def save_tours(tours, elapsed, timestamp, aug_factor):
    """Mirrors benchmarking_RL.save_tours so the files are interchangeable."""
    os.makedirs(BENCHMARKING_RL_CONFIGS_PATH, exist_ok=True)
    with open(tour_file_path(timestamp, aug_factor), "w") as f:
        for tour in tours:
            f.write(",".join(map(str, tour)) + "\n")
        f.write(f"Elapsed time {elapsed}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def load_gurobi_tours(distribution, instance_size):
    path = os.path.join(
        TEST_DATA_LOAD_PATH, f"{distribution}_{instance_size}_solution.txt"
    )
    if not os.path.isfile(path):
        return None
    with open(path, "r") as f:
        return [[int(x) for x in line.split()] for line in f if line.strip()]


def tour_length(dist_matrix, tour):
    total = 0.0
    for i in range(len(tour) - 1):
        total += dist_matrix[tour[i]][tour[i + 1]]
    total += dist_matrix[tour[-1]][tour[0]]
    return total


def collect_cost_matrices(dataset, batch_size):
    """Dense cost matrices of the test set, in dataset order."""
    dataset.transform = None
    loader = DataLoader(dataset, batch_size=batch_size)
    dists = []
    for data in loader:
        d = to_dense_adj(data.edge_index, data.batch, data.edge_attr)
        d = d[:, :, :, 0] if data.edge_attr.dim() == 2 else d
        dists.append(d.cpu().numpy())
    return np.vstack(dists)


@torch.no_grad()
def decode_tours(model, dataset, transform, device, batch_size, aug_factor):
    """Decode the whole test set at one augmentation factor."""
    dataset.transform = transform
    loader = DataLoader(dataset, batch_size=batch_size)
    model.eval()
    tours = []
    start = time.time()
    for data in loader:
        data.to(device)
        _, best_pi = model.get_tour(data, augmentation_factor=aug_factor)
        arr = best_pi.cpu().numpy()
        tours.extend(arr.reshape(-1, arr.shape[-1]).tolist())
    return tours, time.time() - start


def score_tours(tours, dists, ref_lengths, instance_size, aug_factor, source, elapsed):
    lengths = []
    for i, tour in enumerate(tours):
        assert set(tour) == set(
            range(instance_size)
        ), f"invalid TSP tour at instance {i}"
        lengths.append(tour_length(dists[i], tour))
    mean_len = float(np.mean(lengths))

    entry = {
        "augmentation_factor": aug_factor,
        "reported_as": f"x{aug_factor + 1 if aug_factor > 1 else 1}",
        "mean_tour_length": mean_len,
        "n_instances": len(lengths),
        "seconds": elapsed,
        "tours_from": source,
    }
    if ref_lengths is not None:
        mean_ref = float(np.mean(ref_lengths))
        entry["mean_gurobi_length"] = mean_ref
        # same definition as benchmarking_RL.py: ratio of the means
        entry["gap_percent"] = (mean_len / mean_ref - 1) * 100
        entry["mean_per_instance_gap_percent"] = float(
            np.mean([(m / r - 1) * 100 for m, r in zip(lengths, ref_lengths)])
        )
    return entry


def evaluate_model(
    label,
    model,
    timestamp,
    transform,
    dataset,
    dists,
    ref_lengths,
    device,
    args,
    allow_cache=True,
):
    """Evaluate one model at every requested augmentation factor."""
    print(f"\n[{label}]  (timestamp {timestamp})")
    results = {}
    for f in args.eval_aug:
        cached = load_cached_tours(timestamp, f) if allow_cache else None
        if cached is not None and len(cached[0]) == len(dists):
            tours, elapsed = cached
            source = "cache"
        else:
            if cached is not None:
                print(
                    f"  cached tours for x{f} cover {len(cached[0])} instances but the "
                    f"test set has {len(dists)} -- recomputing"
                )
            if model is None:
                print(f"  aug {f:>2}: no checkpoint and no cached tours -- skipped")
                continue
            tours, elapsed = decode_tours(
                model, dataset, transform, device, args.eval_batch_size, f
            )
            source = "decoded"
            if args.save_tours:
                save_tours(tours, elapsed, timestamp, f)

        entry = score_tours(
            tours, dists, ref_lengths, args.instance_size, f, source, elapsed
        )
        results[f"x{f}"] = entry

        msg = (
            f"  aug {f:>2} ({entry['reported_as']:>3}): "
            f"mean length {entry['mean_tour_length']:.4f}"
        )
        if "gap_percent" in entry:
            msg += f" | gap {entry['gap_percent']:.2f}%"
        msg += f" | {elapsed:.1f}s ({source})"
        print(msg)
    return results


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, device, augmentation_factor):
    model.train(True)
    running, n_batches = 0.0, 0
    for data in tqdm(loader, leave=False, desc="train"):
        data.to(device)
        optimizer.zero_grad()
        loss = model(data, augmentation_factor=augmentation_factor)
        loss.backward()
        optimizer.step()
        running += loss.item()
        n_batches += 1
    return running / max(n_batches, 1)


@torch.no_grad()
def validate(model, loader, device, args):
    """Mean tour length over the validation set.

    train.py accumulates `length * batch_size`; dividing by the (constant) number
    of validation instances is a monotone rescaling, so model selection is
    unchanged while the logged number becomes an interpretable mean tour length.
    """
    model.eval()
    total, total_instances = 0.0, 0.0
    for vdata in loader:
        vdata.to(device)
        length, _ = model.get_tour(vdata, augmentation_factor=args.augmentation_factor)
        n = vdata.num_nodes / args.instance_size
        total += length * n
        total_instances += n
    return total / total_instances


def train_ablation_model(model, args, transform, device, out_dir, run_id):
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    print("Generating validation set...")
    val_dataset = make_train_dataset(args, transform, 1000, seed=9999, set_type="val")
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    best_val, best_epoch = float("inf"), -1
    val_history = []
    epochs_per_dataset = args.epochs // args.num_datasets
    dataset_seed = 0
    train_dataset = None
    best_ckpt = os.path.join(out_dir, f"model_{run_id}_best.ckpt")

    t0 = time.time()
    for epoch in range(args.epochs):
        if epoch % epochs_per_dataset == 0:
            print(f"[epoch {epoch}] generating training set #{dataset_seed}")
            train_dataset = make_train_dataset(
                args, transform, args.dataset_size, seed=dataset_seed, set_type="train"
            )
            dataset_seed += 1
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size)

        train_loss = train_one_epoch(
            model, train_loader, optimizer, device, args.augmentation_factor
        )
        val_length = validate(model, val_loader, device, args)
        val_history.append(val_length)

        improved = val_length < best_val
        if improved:
            best_val, best_epoch = val_length, epoch
            torch.save(model.state_dict(), best_ckpt)

        print(
            f"epoch {epoch + 1:>3}/{args.epochs} | RL loss {train_loss: .4f} | "
            f"val tour length {val_length:.4f}{'  <-- best' if improved else ''} | "
            f"{(time.time() - t0) / 60:.1f} min elapsed"
        )

    torch.save(model.state_dict(), os.path.join(out_dir, f"model_{run_id}_final.ckpt"))

    info = dict(vars(args))
    info.update(
        {
            "run_id": run_id,
            "problem": "TSP",
            "task": "RL",
            "kept_edge_columns": transform.keep_cols,
            "initial_dim": len(transform.keep_cols),
            "num_parameters": sum(p.numel() for p in model.parameters()),
            "best_epoch": best_epoch,
            "best_val_tour_length": best_val,
            "val_history": val_history,
            "training_minutes": (time.time() - t0) / 60,
            "best_checkpoint": best_ckpt,
        }
    )
    with open(os.path.join(out_dir, f"training_{run_id}.txt"), "w") as f:
        for k, v in info.items():
            f.write(f"{k} >>> {v}\n\n")
    with open(os.path.join(out_dir, f"training_{run_id}.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)

    print(f"\nBest epoch {best_epoch} (val tour length {best_val:.4f}) -> {best_ckpt}")
    return best_ckpt


def find_existing_ablation_ckpt(out_dir):
    """Most recently modified `model_*_best.ckpt` in the output directory."""
    candidates = sorted(
        glob.glob(os.path.join(out_dir, "model_*_best.ckpt")),
        key=os.path.getmtime,
        reverse=True,
    )
    if not candidates:
        candidates = sorted(
            glob.glob(os.path.join(out_dir, "model_*_final.ckpt")),
            key=os.path.getmtime,
            reverse=True,
        )
    return candidates[0] if candidates else None


def timestamp_from_ckpt(path, fallback):
    """`model_<timestamp>_best.ckpt` -> `<timestamp>`; used to name tour files."""
    name = os.path.basename(path)
    if name.startswith("model_") and name.endswith(".ckpt"):
        stem = name[len("model_") : -len(".ckpt")]
        if "_" in stem:
            return stem.rsplit("_", 1)[0]
    return fallback


# ---------------------------------------------------------------------------
# LaTeX table
# ---------------------------------------------------------------------------
def format_gap(entry, decimals=2):
    if entry is None or "gap_percent" not in entry:
        return "--"
    return f"{entry['gap_percent']:.{decimals}f}"


def build_latex_table(rows, distribution, instance_size, eval_size, eval_aug):
    """Emit a booktabs table summarising the ablation.

    `rows` is a list of dicts with keys: label, input_desc, initial_dim, results.
    Bold marks the best (smallest) gap in each column.
    """
    aug = list(eval_aug)
    headers = [f"$\\times${f + 1 if f > 1 else 1}" for f in aug]

    best = {}
    for f in aug:
        vals = [
            r["results"].get(f"x{f}", {}).get("gap_percent")
            for r in rows
            if r["results"].get(f"x{f}", {}).get("gap_percent") is not None
        ]
        best[f] = min(vals) if vals else None

    n_fmt = f"{eval_size:,}".replace(",", r"{,}")
    lines = [
        r"% Requires \usepackage{booktabs}",
        "% Generated by train_tsp_raw_cost_ablation.py -- "
        f"{distribution}{instance_size}, {eval_size} test instances",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Encoder ablation on "
        + f"{distribution}{instance_size}"
        + r". All models are trained in the identical RL pipeline and differ only in "
        r"the encoder and in the edge features it receives. We report optimality "
        r"gaps (\%) w.r.t.\ Gurobi over " + n_fmt + r" test instances; lower is "
        r"better. ``$c_{ij}$ only'' denotes the raw cost matrix, which is the only "
        r"edge input MatNet's mixed-score attention can consume. The last row is "
        r"GREAT restricted to exactly this input, so the comparison against MatNet "
        r"isolates the encoder architecture from the engineered edge features.}",
        r"\label{tab:encoder_ablation_" + distribution.lower() + "}",
        r"\begin{tabular}{ll c " + "r" * len(aug) + "}",
        r"\toprule",
        r"Model & Edge input & $d_{\mathrm{in}}$ & " + " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        cells = []
        for f in aug:
            entry = row["results"].get(f"x{f}")
            text = format_gap(entry)
            if (
                entry is not None
                and best[f] is not None
                and "gap_percent" in entry
                and abs(entry["gap_percent"] - best[f]) < 1e-9
            ):
                text = r"\textbf{" + text + "}"
            cells.append(text)
        lines.append(
            f"{row['label']} & {row['input_desc']} & {row['initial_dim']} & "
            + " & ".join(cells)
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="GREAT edge-feature ablation on TSP (raw cost matrix only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--feature-mode",
        choices=["cost", "full"],
        default="cost",
        help="Edge input of the ABLATION model. 'cost' = raw cost matrix only "
        "(MatNet-comparable); 'full' = repository default.",
    )
    p.add_argument("--variant", choices=["NB", "NF"], default="NB")
    p.add_argument(
        "--distribution", choices=["TMAT", "EUC", "XASY", "MIX"], default="TMAT"
    )
    p.add_argument("--instance-size", type=int, default=100)
    # architecture (paper defaults)
    p.add_argument("--num-layers", type=int, default=5)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--final-node-layer", action="store_true", default=False)
    # optimisation (paper defaults)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--dataset-size", type=int, default=25000)
    p.add_argument("--num-datasets", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--augmentation-factor", type=int, default=8)
    p.add_argument("--seed", type=int, default=1234)
    # checkpoint handling
    p.add_argument(
        "--ablation-ckpt",
        type=str,
        default=None,
        help="Explicit path to the trained ablation checkpoint. By default the "
        "output directory is searched and training is skipped if one is found.",
    )
    p.add_argument(
        "--force-retrain",
        action="store_true",
        help="Train even if a checkpoint already exists.",
    )
    p.add_argument(
        "--no-train",
        action="store_true",
        help="Never train; abort if no ablation checkpoint can be found.",
    )
    # evaluation
    p.add_argument("--eval-size", type=int, default=10000)
    p.add_argument("--eval-batch-size", type=int, default=100)
    p.add_argument(
        "--eval-aug",
        type=int,
        nargs="+",
        default=[1, 8, 32],
        help="Augmentation factors at inference (reported as x1/x9/x33).",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore stored tour files and re-decode every model.",
    )
    p.add_argument(
        "--no-save-tours",
        dest="save_tours",
        action="store_false",
        default=True,
        help="Do not write newly decoded tours to final_models/configs.",
    )
    p.add_argument(
        "--skip-references",
        action="store_true",
        help="Evaluate only the ablation model, not the full-feature GREAT or MatNet.",
    )
    p.add_argument(
        "--table-only",
        action="store_true",
        help="Rebuild the LaTeX table from the newest results JSON; no evaluation.",
    )
    # misc
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Tiny run (20 nodes, 2 epochs, 200 instances) to verify the pipeline "
        "end to end. Not a scientific result.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    if args.smoke_test:
        args.instance_size = 20
        args.epochs = 2
        args.num_datasets = 2
        args.dataset_size = 200
        args.batch_size = 20
        args.eval_size = 100
        args.eval_batch_size = 50
        args.eval_aug = [1]
        args.save_tours = False
        print("[smoke test] tiny configuration -- results are meaningless\n")

    assert (
        args.epochs % args.num_datasets == 0
    ), "--epochs must be divisible by --num-datasets"

    tag = f"TSP_{args.distribution}_{args.variant}_{args.feature_mode}"
    out_dir = args.out_dir or os.path.join("ablation_models", tag)
    os.makedirs(out_dir, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + str(os.getpid())

    # ---- table only --------------------------------------------------------
    if args.table_only:
        jsons = sorted(
            glob.glob(os.path.join(out_dir, "results_*.json")),
            key=os.path.getmtime,
            reverse=True,
        )
        if not jsons:
            raise SystemExit(
                f"No results_*.json in {out_dir}; run the evaluation first."
            )
        with open(jsons[0]) as f:
            payload = json.load(f)
        table = build_latex_table(
            payload["rows"],
            payload["distribution"],
            payload["instance_size"],
            payload["eval_size"],
            payload["eval_aug"],
        )
        print(table)
        tex_path = os.path.join(out_dir, f"table_{run_id}.tex")
        with open(tex_path, "w") as f:
            f.write(table + "\n")
        print(f"\nWrote {tex_path}  (rebuilt from {os.path.basename(jsons[0])})")
        return

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    set_seeds(args.seed)

    keep_cols = FEATURE_MODES[args.feature_mode]
    ablation_transform = EdgeFeatureSubset(keep_cols)
    full_transform = EdgeFeatureSubset(FEATURE_MODES["full"])  # identity
    initial_dim = len(keep_cols)

    print("=" * 74)
    print("GREAT edge-feature ablation -- TSP")
    print("=" * 74)
    print(f"  distribution      : {args.distribution}{args.instance_size}")
    print(
        f"  ablation model    : GREAT {args.variant}, feature mode '{args.feature_mode}'"
    )
    print(
        f"  edge columns kept : {keep_cols}  ->  initial_dim = {initial_dim} "
        f"(repository default: {N_EDGE_COLUMNS_TSP})"
    )
    print(f"  device            : {device}")
    print(f"  output directory  : {out_dir}")
    print("=" * 74)

    # ---- 1. ablation model: reuse an existing checkpoint if there is one ----
    ablation_model = build_model(args, initial_dim, nodeless=(args.variant == "NF")).to(
        device
    )
    n_params = sum(p.numel() for p in ablation_model.parameters())
    print(f"  trainable params  : {n_params:,}")

    ckpt = args.ablation_ckpt or find_existing_ablation_ckpt(out_dir)
    if ckpt and not args.force_retrain:
        if not os.path.isfile(ckpt):
            raise SystemExit(f"Checkpoint not found: {ckpt}")
        print(f"\nFound a trained ablation model -> {ckpt}")
        print("Skipping training and going straight to evaluation.")
        ablation_model.load_state_dict(torch.load(ckpt, map_location=device))
        ablation_timestamp = timestamp_from_ckpt(ckpt, run_id)
    elif args.no_train:
        raise SystemExit(
            f"--no-train was given but no checkpoint was found in {out_dir}. "
            f"Pass --ablation-ckpt, or drop --no-train to train one."
        )
    else:
        if ckpt:
            print(f"\n--force-retrain: ignoring the existing {ckpt}")
        else:
            print("\nNo trained ablation model found -- training from scratch.")
        ckpt = train_ablation_model(
            ablation_model, args, ablation_transform, device, out_dir, run_id
        )
        ablation_model.load_state_dict(torch.load(ckpt, map_location=device))
        ablation_timestamp = run_id

    # ---- 2. the test set, its cost matrices and the Gurobi reference --------
    print("\nPreparing the benchmark test set...")
    set_seeds(1234)  # as in benchmarking_RL.py
    test_dataset = make_test_dataset(args)
    dists = collect_cost_matrices(test_dataset, args.eval_batch_size)
    print(f"  {len(dists)} instances of size {dists.shape[1]}")

    gurobi_tours = load_gurobi_tours(args.distribution, args.instance_size)
    ref_lengths = None
    if gurobi_tours is None:
        print(
            f"  ! no Gurobi reference for {args.distribution}{args.instance_size}; "
            f"absolute tour lengths only, gaps will show as '--'"
        )
    else:
        gurobi_tours = gurobi_tours[: len(dists)]
        ref_lengths = [tour_length(dists[i], t) for i, t in enumerate(gurobi_tours)]
        print(f"  mean Gurobi tour length: {np.mean(ref_lengths):.4f}")

    # ---- 3. evaluate everything -------------------------------------------
    rows = []

    ablation_results = evaluate_model(
        label=f"GREAT {args.variant} ({args.feature_mode} features, ablation)",
        model=ablation_model,
        timestamp=ablation_timestamp,
        transform=ablation_transform,
        dataset=test_dataset,
        dists=dists,
        ref_lengths=ref_lengths,
        device=device,
        args=args,
        allow_cache=not args.no_cache,
    )
    rows.append(
        {
            "label": f"GREAT {args.variant} (ablation)",
            "input_desc": INPUT_DESCRIPTION[args.feature_mode],
            "initial_dim": initial_dim,
            "timestamp": ablation_timestamp,
            "checkpoint": ckpt,
            "results": ablation_results,
        }
    )

    if not args.skip_references:
        # Only two references belong in the table: MatNet (the external baseline
        # this ablation is meant to be comparable with) and the published GREAT
        # of the SAME variant with all five channels. The other GREAT variant is
        # deliberately left out -- it was never retrained on cost-only input, so
        # putting it next to the ablation row would compare two things at once.
        references = [
            ("MatNet", dict(nodeless=True, matnet=True), "matnet"),
            (
                f"GREAT {args.variant}",
                dict(nodeless=(args.variant == "NF"), matnet=False),
                "full",
            ),
        ]
        for label, flags, input_key in references:
            found = find_reference_model(args, **flags)
            if found is None:
                print(
                    f"\n[{label}] no shipped checkpoint found for "
                    f"{args.distribution}{args.instance_size} -- skipped"
                )
                continue
            timestamp, ref_ckpt = found

            # Build the model lazily: if every requested augmentation factor is
            # already cached, the weights never have to be loaded at all.
            need_decode = args.no_cache or any(
                load_cached_tours(timestamp, f) is None for f in args.eval_aug
            )
            ref_model = None
            if need_decode:
                ref_model = build_model(
                    args,
                    N_EDGE_COLUMNS_TSP,
                    nodeless=flags["nodeless"],
                    matnet=flags["matnet"],
                ).to(device)
                ref_model.load_state_dict(torch.load(ref_ckpt, map_location=device))

            ref_results = evaluate_model(
                label=label,
                model=ref_model,
                timestamp=timestamp,
                transform=full_transform,
                dataset=test_dataset,
                dists=dists,
                ref_lengths=ref_lengths,
                device=device,
                args=args,
                allow_cache=not args.no_cache,
            )
            # MatNet's encoder only ever reads column 0, whatever it is handed.
            rows.append(
                {
                    "label": label,
                    "input_desc": INPUT_DESCRIPTION[input_key],
                    "initial_dim": 1 if flags["matnet"] else N_EDGE_COLUMNS_TSP,
                    "timestamp": timestamp,
                    "checkpoint": ref_ckpt,
                    "results": ref_results,
                }
            )

    # order the table: MatNet, then full-feature GREAT, then the ablation row
    order = {"MatNet": 0, f"GREAT {args.variant}": 1}
    rows.sort(key=lambda r: order.get(r["label"], 99))

    # ---- 4. persist + LaTeX ------------------------------------------------
    payload = {
        "run_id": run_id,
        "distribution": args.distribution,
        "instance_size": args.instance_size,
        "eval_size": len(dists),
        "eval_aug": args.eval_aug,
        "ablation_feature_mode": args.feature_mode,
        "ablation_variant": args.variant,
        "rows": rows,
    }
    json_path = os.path.join(out_dir, f"results_{run_id}.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    table = build_latex_table(
        rows, args.distribution, args.instance_size, len(dists), args.eval_aug
    )
    tex_path = os.path.join(out_dir, f"table_{run_id}.tex")
    with open(tex_path, "w") as f:
        f.write(table + "\n")

    print("\n" + "=" * 74)
    print("LaTeX table")
    print("=" * 74)
    print(table)
    print("=" * 74)
    print(f"Results JSON : {json_path}")
    print(f"LaTeX table  : {tex_path}")
    if args.distribution == "TMAT" and args.instance_size == 100:
        print(
            "\nSanity check -- published TMAT100 gaps (Table 6):\n"
            "  MatNet     x1 7.54   x9 5.28   x33 4.40\n"
            "  GREAT NB   x1 1.53   x9 1.07   x33 1.03\n"
            "  GREAT NF   x1 3.73   x9 2.75   x33 2.59   (not in the table)\n"
            "The reference rows above should reproduce these. If they do not, the "
            "test set or the checkpoint matching is off, and the ablation row "
            "cannot be trusted either."
        )


if __name__ == "__main__":
    main()
