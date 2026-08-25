"""
benchmark_gpu_limits.py

For the GREAT repo, find the largest graph size (number of nodes) that fits on
a single GPU for
  (a) one RL training step  (forward + backward + optimizer.step, as in
      `train_loop` in train.py), and
  (b) one RL inference step (`model.get_tour`, as used in benchmarking_RL.py),
across a set of batch sizes, data distributions and encoder architectures.

Supported encoder variants (--variants):
  matnet           MatNet encoder            (config_files/*_matnet.yaml)
  great_nodeless   GREAT, node-less          (config_files/*_NF.yaml)
  great_nodebased  GREAT, node-based         (config_files/*_NB.yaml)
  pointerformer    Pointerformer RevMHA      (EUC only)

Supported distributions (--distributions): EUC, TMAT.

Each (variant, distribution, batch_size, num_nodes, mode) trial runs in its own
subprocess, so a CUDA OOM or a hard crash in one trial cannot corrupt the CUDA
context or kill the sweep, and GPU memory is always fully reclaimed in between.

Example -- all four architectures your paper compares, on both distributions,
over your node grid:

    python benchmark_gpu_limits.py \
        --variants matnet great_nodeless pointerformer \
        --distributions EUC TMAT \
        --batch-sizes 1 10 50 \
        --start-nodes 100 --step-nodes 100 --max-nodes 1000 \
        --no-refine

Results are written incrementally to a timestamped folder under
`benchmark_results/`: a row-per-trial CSV plus a summary JSON giving the
largest feasible node count per (variant, distribution, batch_size, mode).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Optional

# marker the worker prints so the parent can find the machine-readable result
# among any stdout noise from the repo code (tqdm bars, joblib logging, ...).
RESULT_MARKER = "RESULT_JSON::"

# Architecture presets.
#   matnet / pointerformer           -> which encoder to build
#   nodeless / final_node_layer      -> GREAT encoder options
#   requires_coords                  -> encoder reads data.x, so EUC only
#   node_cap_is_hidden_dim           -> architectural cap: num_nodes <= hidden_dim
VARIANT_PRESETS = {
    # config_files/*_matnet.yaml (also hydra's default in train.py)
    "matnet": dict(
        matnet=True,
        pointerformer=False,
        pomo=False,
        nodeless=True,
        final_node_layer=False,
        requires_coords=False,
        node_cap_is_hidden_dim=True,
    ),
    # config_files/*_NF.yaml -- GREAT, node-less
    "great_nodeless": dict(
        matnet=False,
        pointerformer=False,
        pomo=False,
        nodeless=True,
        final_node_layer=False,
        requires_coords=False,
        node_cap_is_hidden_dim=False,
    ),
    # config_files/*_NB.yaml -- GREAT, node-based
    "great_nodebased": dict(
        matnet=False,
        pointerformer=False,
        pomo=False,
        nodeless=False,
        final_node_layer=False,
        requires_coords=False,
        node_cap_is_hidden_dim=False,
    ),
    # Pointerformer RevMHA encoder -- asserted EUC-only in utils.set_hyperparams
    "pointerformer": dict(
        matnet=False,
        pointerformer=True,
        pomo=False,
        nodeless=True,
        final_node_layer=False,
        requires_coords=True,
        node_cap_is_hidden_dim=False,
    ),
}

DISTRIBUTIONS = ["EUC", "TMAT"]

# Distributions that are asymmetric, mirroring utils.set_hyperparams.
ASYMMETRIC_DISTRIBUTIONS = {"TMAT", "MIX", "XASY", "ASY"}


def preflight(
    variant: str, distribution: str, num_nodes: int, hidden_dim: int
) -> Optional[str]:
    """Return a reason string if this configuration is architecturally
    impossible (as opposed to merely too big for the GPU), else None.

    Catching these up front matters: e.g. MatNet's out-of-bounds one-hot
    scatter triggers a device-side assert that surfaces later as a cryptic
    `CUBLAS_STATUS_NOT_INITIALIZED`, which is easy to mistake for a genuine
    memory limit.
    """
    preset = VARIANT_PRESETS[variant]

    if preset["requires_coords"] and distribution != "EUC":
        return (
            f"{variant} encodes node coordinates (data.x), which only exist for "
            f"EUC instances; distribution={distribution} is a distance matrix "
            f"with no coordinates."
        )

    if preset["node_cap_is_hidden_dim"] and num_nodes > hidden_dim:
        return (
            f"MatNet sets one_hot_seed_cnt=num_nodes ({num_nodes}) but scatters "
            f"into an axis of size embedding_dim=hidden_dim ({hidden_dim}); "
            f"requires num_nodes <= hidden_dim. Raise --hidden-dim to probe "
            f"larger graphs (note: that is a different-sized model)."
        )

    return None


# --------------------------------------------------------------------------- #
# Worker: runs ONE trial in its own process.
# --------------------------------------------------------------------------- #
def _run_worker(args: argparse.Namespace) -> None:
    """Builds a batch at the requested size, builds the model, and runs either
    a training or an inference step `--num-steps` times. Always prints one
    RESULT_JSON:: line and exits 0, so the parent can read a structured result
    for success, OOM and ordinary errors alike; only a true crash (segfault,
    CUDA driver crash, OOM-kill, timeout) looks different to the parent.
    """
    import torch
    from torch_geometric.loader import DataLoader

    from great.dataset.dataset import GREATRLDataset
    from great.utils.utils import get_model, set_seeds

    result = dict(
        variant=args.variant,
        distribution=args.distribution,
        batch_size=args.batch_size,
        num_nodes=args.num_nodes,
        mode=args.mode,
        status="error",
        message="",
        peak_mem_gb=None,
        total_mem_gb=None,
        data_gen_s=None,
        compute_s=None,
        total_params=None,
        trainable_params=None,
        encoder_params=None,
        decoder_params=None,
    )

    try:
        if not torch.cuda.is_available():
            result["message"] = "CUDA is not available in this worker process."
            print(RESULT_MARKER + json.dumps(result))
            return

        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        result["total_mem_gb"] = torch.cuda.get_device_properties(
            device
        ).total_memory / (1024**3)

        set_seeds(1234)

        preset = VARIANT_PRESETS[args.variant]
        asymmetric = args.distribution in ASYMMETRIC_DISTRIBUTIONS

        params = dict(
            num_layers=args.num_layers,
            hidden_dim=args.hidden_dim,
            heads=args.heads,
            instance_size=args.num_nodes,
            problem="TSP",
            task="RL",
            lr=args.lr,
            data_distribution=args.distribution,
            final_node_layer=preset["final_node_layer"],
            nodeless=preset["nodeless"],
            augmentation_factor=args.augmentation_factor,
            matnet=preset["matnet"],
            pointerformer=preset["pointerformer"],
            asymmetric=asymmetric,
            attention_type="gating",
        )

        # ---- build one batch of instances (CPU side) ----
        t0 = time.time()
        dataset = GREATRLDataset(
            data_dist=args.distribution,
            problem="TSP",
            dataset_size=args.batch_size,
            instance_size=args.num_nodes,
            seed=args.seed,
            save_raw_data=False,
            save_processed_data=False,
            set_type="train",
        )
        loader = DataLoader(dataset, batch_size=args.batch_size)
        batch = next(iter(loader))
        t1 = time.time()
        result["data_gen_s"] = t1 - t0

        torch.cuda.reset_peak_memory_stats(device)

        # ---- build model ----
        model = get_model(params)

        model = model.to(device)

        # Count parameters here -- after the encoder swap and before the
        # train/infer loop -- so the count is still reported for trials that
        # later OOM. (None only if model construction itself failed.)
        result["total_params"] = int(sum(p.numel() for p in model.parameters()))
        result["trainable_params"] = int(
            sum(p.numel() for p in model.parameters() if p.requires_grad)
        )
        if hasattr(model, "encoder"):
            result["encoder_params"] = int(
                sum(p.numel() for p in model.encoder.parameters())
            )
        if hasattr(model, "decoder"):
            result["decoder_params"] = int(
                sum(p.numel() for p in model.decoder.parameters())
            )

        if args.mode == "train":
            model.train(True)
            optimizer = torch.optim.Adam(
                model.parameters(), lr=params["lr"], weight_decay=1e-6
            )
            for _ in range(args.num_steps):
                data = batch.clone().to(device)
                optimizer.zero_grad()
                loss = model(data, augmentation_factor=params["augmentation_factor"])
                loss.backward()
                optimizer.step()
            torch.cuda.synchronize(device)
        elif args.mode == "infer":
            model.eval()
            with torch.no_grad():
                for _ in range(args.num_steps):
                    data = batch.clone().to(device)
                    _reward, _tour = model.get_tour(
                        data, augmentation_factor=params["augmentation_factor"]
                    )
            torch.cuda.synchronize(device)
        else:
            raise ValueError(f"Unknown mode {args.mode}")

        result["compute_s"] = time.time() - t1
        result["peak_mem_gb"] = torch.cuda.max_memory_allocated(device) / (1024**3)
        result["status"] = "ok"
        result["message"] = "ok"

    except Exception as exc:  # noqa: BLE001 - report everything
        msg = f"{type(exc).__name__}: {exc}"
        lower = msg.lower()
        if "out of memory" in lower:
            result["status"] = "oom"
        elif "cublas_status_not_initialized" in lower or "device-side assert" in lower:
            # Usually a poisoned CUDA context from an earlier async fault
            # (e.g. an out-of-bounds index), NOT a memory limit.
            result["status"] = "cuda_fault"
        else:
            result["status"] = "error"
        result["message"] = msg[:500]
        traceback.print_exc()
        try:
            import torch as _torch

            if _torch.cuda.is_available():
                result["peak_mem_gb"] = _torch.cuda.max_memory_allocated(
                    _torch.device(f"cuda:{args.gpu}")
                ) / (1024**3)
        except Exception:  # noqa: BLE001
            pass

    print(RESULT_MARKER + json.dumps(result))


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
@dataclass
class TrialResult:
    variant: str
    distribution: str
    batch_size: int
    num_nodes: int
    mode: str
    status: str  # ok | oom | cuda_fault | error | timeout | crash | unsupported
    message: str
    peak_mem_gb: Optional[float]
    total_mem_gb: Optional[float]
    data_gen_s: Optional[float]
    compute_s: Optional[float]
    wall_s: float
    total_params: Optional[int] = None
    trainable_params: Optional[int] = None
    encoder_params: Optional[int] = None
    decoder_params: Optional[int] = None


def run_trial(
    script_path: str,
    variant: str,
    distribution: str,
    batch_size: int,
    num_nodes: int,
    mode: str,
    gpu: int,
    augmentation_factor: int,
    num_steps: int,
    lr: float,
    hidden_dim: int,
    num_layers: int,
    heads: int,
    seed: int,
    timeout: float,
) -> TrialResult:
    # architectural impossibilities never reach the GPU
    reason = preflight(variant, distribution, num_nodes, hidden_dim)
    if reason is not None:
        return TrialResult(
            variant,
            distribution,
            batch_size,
            num_nodes,
            mode,
            status="unsupported",
            message=reason,
            peak_mem_gb=None,
            total_mem_gb=None,
            data_gen_s=None,
            compute_s=None,
            wall_s=0.0,
        )

    cmd = [
        sys.executable,
        script_path,
        "--worker",
        "--variant",
        variant,
        "--distribution",
        distribution,
        "--batch-size",
        str(batch_size),
        "--num-nodes",
        str(num_nodes),
        "--mode",
        mode,
        "--gpu",
        str(gpu),
        "--augmentation-factor",
        str(augmentation_factor),
        "--num-steps",
        str(num_steps),
        "--lr",
        str(lr),
        "--hidden-dim",
        str(hidden_dim),
        "--num-layers",
        str(num_layers),
        "--heads",
        str(heads),
        "--seed",
        str(seed),
    ]

    start = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=os.path.dirname(os.path.abspath(script_path)) or ".",
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return TrialResult(
            variant,
            distribution,
            batch_size,
            num_nodes,
            mode,
            status="timeout",
            message=f"trial exceeded {timeout:.0f}s timeout",
            peak_mem_gb=None,
            total_mem_gb=None,
            data_gen_s=None,
            compute_s=None,
            wall_s=time.time() - start,
        )

    wall = time.time() - start

    result_line = None
    for line in proc.stdout.splitlines():
        if line.startswith(RESULT_MARKER):
            result_line = line[len(RESULT_MARKER) :]

    if result_line is None:
        tail_err = "\n".join(proc.stderr.splitlines()[-15:])
        return TrialResult(
            variant,
            distribution,
            batch_size,
            num_nodes,
            mode,
            status="crash",
            message=f"no result from worker (returncode={proc.returncode}); "
            f"stderr tail: {tail_err}"[:800],
            peak_mem_gb=None,
            total_mem_gb=None,
            data_gen_s=None,
            compute_s=None,
            wall_s=wall,
        )

    p = json.loads(result_line)
    return TrialResult(
        variant=p["variant"],
        distribution=p["distribution"],
        batch_size=p["batch_size"],
        num_nodes=p["num_nodes"],
        mode=p["mode"],
        status=p["status"],
        message=p["message"],
        peak_mem_gb=p["peak_mem_gb"],
        total_mem_gb=p["total_mem_gb"],
        data_gen_s=p["data_gen_s"],
        compute_s=p["compute_s"],
        wall_s=wall,
        total_params=p.get("total_params"),
        trainable_params=p.get("trainable_params"),
        encoder_params=p.get("encoder_params"),
        decoder_params=p.get("decoder_params"),
    )


def log_trial(trial: TrialResult, csv_writer, csv_file, tag: str = "sweep") -> None:
    row = asdict(trial)
    row["phase"] = tag
    csv_writer.writerow(row)
    csv_file.flush()
    mem = f"{trial.peak_mem_gb:.2f}GB" if trial.peak_mem_gb is not None else "n/a"
    print(
        f"[{tag:7s}] {trial.variant:<15s} {trial.distribution:<4s} "
        f"bs={trial.batch_size:<3d} nodes={trial.num_nodes:<5d} "
        f"{trial.mode:<5s} -> {trial.status:<11s} "
        f"(peak {mem}, wall {trial.wall_s:.1f}s) {trial.message[:110]}"
    )


def refine_boundary(
    script_path: str,
    variant: str,
    distribution: str,
    batch_size: int,
    mode: str,
    last_success: int,
    first_failure: int,
    tolerance: int,
    common_kwargs: dict,
    csv_writer,
    csv_file,
) -> tuple[int, int]:
    """Binary-search between last known-good and first known-bad to pin the
    boundary to within `tolerance` nodes. Returns (largest_ok, smallest_fail)."""
    lo, hi = last_success, first_failure
    while hi - lo > tolerance:
        mid = (lo + hi) // 2
        if mid == lo:
            break
        trial = run_trial(
            script_path, variant, distribution, batch_size, mid, mode, **common_kwargs
        )
        log_trial(trial, csv_writer, csv_file, tag="refine")
        if trial.status == "ok":
            lo = mid
        else:
            hi = mid
    return lo, hi


def summarize_params(per_node: dict) -> dict:
    """Collapse per-node-size parameter counts into summary fields.

    Returns the counts plus `params_constant_across_sizes`, which should be
    True for every architecture here (none of them size parameters by node
    count). If it ever comes back False, the per-size breakdown is included
    so the discrepancy is visible rather than silently averaged away.
    """
    if not per_node:
        return dict(
            total_params=None,
            trainable_params=None,
            encoder_params=None,
            decoder_params=None,
            params_constant_across_sizes=None,
        )

    totals = {v["total_params"] for v in per_node.values()}
    constant = len(totals) == 1
    ref = per_node[sorted(per_node)[0]]

    out = dict(
        total_params=ref["total_params"],
        trainable_params=ref["trainable_params"],
        encoder_params=ref["encoder_params"],
        decoder_params=ref["decoder_params"],
        params_constant_across_sizes=constant,
    )
    if not constant:
        out["params_by_num_nodes"] = {str(k): v for k, v in sorted(per_node.items())}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)

    # shared by driver and worker
    parser.add_argument(
        "--variant",
        choices=list(VARIANT_PRESETS),
        default="matnet",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--distribution", choices=DISTRIBUTIONS, default="EUC", help=argparse.SUPPRESS
    )
    parser.add_argument("--batch-size", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--num-nodes", type=int, default=100, help=argparse.SUPPRESS)
    parser.add_argument(
        "--mode", choices=["train", "infer"], default="train", help=argparse.SUPPRESS
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--augmentation-factor", type=int, default=8)
    parser.add_argument(
        "--num-steps",
        type=int,
        default=2,
        help="Train/infer iterations per trial (>1 catches OOMs that only "
        "appear once optimizer state exists and the allocator fragments).",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=5)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)

    # driver only
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(VARIANT_PRESETS),
        default=["matnet", "great_nodeless"],
        help="Architectures to sweep (one full sweep each).",
    )
    parser.add_argument(
        "--distributions",
        nargs="+",
        choices=DISTRIBUTIONS,
        default=["EUC"],
        help="Data distributions to sweep.",
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 10, 50])
    parser.add_argument("--start-nodes", type=int, default=100)
    parser.add_argument("--step-nodes", type=int, default=100)
    parser.add_argument("--max-nodes", type=int, default=1000)
    parser.add_argument(
        "--modes", nargs="+", choices=["train", "infer"], default=["train", "infer"]
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=900.0,
        help="Per-trial subprocess timeout in seconds.",
    )
    parser.add_argument(
        "--refine",
        dest="refine",
        action="store_true",
        default=False,
        help="After the grid sweep, binary-search the exact success/failure "
        "boundary. Probes OFF-GRID node counts. Default: off.",
    )
    parser.add_argument("--no-refine", dest="refine", action="store_false")
    parser.add_argument(
        "--refine-tolerance",
        type=int,
        default=10,
        help="Stop refining once the bracket is this narrow.",
    )
    parser.add_argument("--results-dir", type=str, default="benchmark_results")

    args = parser.parse_args()

    if args.worker:
        _run_worker(args)
        return

    # ----------------------- driver ----------------------- #
    script_path = os.path.abspath(__file__)
    out_dir = os.path.join(args.results_dir, datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "trials.csv")
    summary_path = os.path.join(out_dir, "summary.json")

    print("Problem: TSP | task: RL")
    print(f"Variants:      {args.variants}")
    print(f"Distributions: {args.distributions}")
    print(f"Batch sizes:   {args.batch_sizes} | modes: {args.modes}")
    print(
        f"Node grid:     {args.start_nodes}..{args.max_nodes} step {args.step_nodes}"
        f" | refine: {'on' if args.refine else 'off'}"
    )
    print(
        f"Model:         hidden_dim={args.hidden_dim} layers={args.num_layers} "
        f"heads={args.heads} aug={args.augmentation_factor}"
    )
    print(f"Results ->     {out_dir}\n")

    fieldnames = [
        "variant",
        "distribution",
        "batch_size",
        "num_nodes",
        "mode",
        "status",
        "message",
        "peak_mem_gb",
        "total_mem_gb",
        "data_gen_s",
        "compute_s",
        "wall_s",
        "total_params",
        "trainable_params",
        "encoder_params",
        "decoder_params",
        "phase",
    ]

    common_kwargs = dict(
        gpu=args.gpu,
        augmentation_factor=args.augmentation_factor,
        num_steps=args.num_steps,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        heads=args.heads,
        seed=args.seed,
        timeout=args.timeout,
    )

    summary = {}
    # (variant, distribution) -> {num_nodes: {total, trainable, encoder, decoder}}
    # Parameter counts should not depend on num_nodes for any of these
    # architectures, but we record per node size and verify rather than assume.
    param_counts: dict = {}

    def record_params(trial: TrialResult) -> None:
        if trial.total_params is None:
            return
        key = (trial.variant, trial.distribution)
        param_counts.setdefault(key, {})[trial.num_nodes] = dict(
            total_params=trial.total_params,
            trainable_params=trial.trainable_params,
            encoder_params=trial.encoder_params,
            decoder_params=trial.decoder_params,
        )

    with open(csv_path, "w", newline="") as csv_file:
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()

        try:
            for variant in args.variants:
                for distribution in args.distributions:
                    # skip whole (variant, distribution) combos that can't work
                    skip = preflight(
                        variant, distribution, args.start_nodes, args.hidden_dim
                    )
                    if skip is not None and VARIANT_PRESETS[variant]["requires_coords"]:
                        print(f"[skip   ] {variant} + {distribution}: {skip}")
                        for bs in args.batch_sizes:
                            for mode in args.modes:
                                summary[f"{variant}|{distribution}|bs={bs}|{mode}"] = (
                                    dict(
                                        variant=variant,
                                        distribution=distribution,
                                        batch_size=bs,
                                        mode=mode,
                                        largest_feasible_num_nodes=None,
                                        smallest_failing_num_nodes=None,
                                        limit_type="unsupported",
                                        note=skip,
                                    )
                                )
                        continue

                    for batch_size in args.batch_sizes:
                        lanes = {
                            m: dict(
                                active=True,
                                last_success=None,
                                first_failure=None,
                                fail_status=None,
                                fail_msg="",
                            )
                            for m in args.modes
                        }
                        num_nodes = args.start_nodes

                        while num_nodes <= args.max_nodes and any(
                            la["active"] for la in lanes.values()
                        ):
                            for mode, lane in lanes.items():
                                if not lane["active"]:
                                    continue
                                trial = run_trial(
                                    script_path,
                                    variant,
                                    distribution,
                                    batch_size,
                                    num_nodes,
                                    mode,
                                    **common_kwargs,
                                )
                                log_trial(trial, csv_writer, csv_file)
                                record_params(trial)
                                if trial.status == "ok":
                                    lane["last_success"] = num_nodes
                                else:
                                    lane["first_failure"] = num_nodes
                                    lane["fail_status"] = trial.status
                                    lane["fail_msg"] = trial.message
                                    lane["active"] = False
                            num_nodes += args.step_nodes

                        for mode, lane in lanes.items():
                            best = lane["last_success"]
                            worst = lane["first_failure"]
                            if args.refine and best is not None and worst is not None:
                                best, worst = refine_boundary(
                                    script_path,
                                    variant,
                                    distribution,
                                    batch_size,
                                    mode,
                                    best,
                                    worst,
                                    args.refine_tolerance,
                                    common_kwargs,
                                    csv_writer,
                                    csv_file,
                                )

                            fs = lane["fail_status"]
                            if fs is None:
                                limit_type = "no_failure_up_to_max_nodes"
                            elif fs == "oom":
                                limit_type = "gpu_memory"
                            elif fs == "unsupported":
                                limit_type = "architectural"
                            elif fs in ("cuda_fault", "error", "crash"):
                                limit_type = f"non_memory_failure ({fs})"
                            else:
                                limit_type = fs

                            summary[
                                f"{variant}|{distribution}|bs={batch_size}|{mode}"
                            ] = dict(
                                variant=variant,
                                distribution=distribution,
                                batch_size=batch_size,
                                mode=mode,
                                largest_feasible_num_nodes=best,
                                smallest_failing_num_nodes=worst,
                                limit_type=limit_type,
                                note=lane["fail_msg"][:300],
                                **summarize_params(
                                    param_counts.get((variant, distribution), {})
                                ),
                            )

        except KeyboardInterrupt:
            print("\nInterrupted - saving partial results...")

    with open(summary_path, "w") as f:
        json.dump(
            dict(
                problem="TSP",
                task="RL",
                variants=args.variants,
                distributions=args.distributions,
                hidden_dim=args.hidden_dim,
                num_layers=args.num_layers,
                heads=args.heads,
                augmentation_factor=args.augmentation_factor,
                num_steps=args.num_steps,
                start_nodes=args.start_nodes,
                step_nodes=args.step_nodes,
                max_nodes=args.max_nodes,
                refine=args.refine,
                models={
                    f"{variant}|{distribution}": summarize_params(per_node)
                    for (variant, distribution), per_node in sorted(
                        param_counts.items()
                    )
                },
                results=summary,
            ),
            f,
            indent=2,
        )

    print("\n=== Model sizes ===")
    for (variant, distribution), per_node in sorted(param_counts.items()):
        p = summarize_params(per_node)
        warn = "" if p["params_constant_across_sizes"] else "  [VARIES BY SIZE!]"
        print(
            f"  {variant}|{distribution}: {p['total_params']:,} params "
            f"(encoder {p['encoder_params']:,}, decoder {p['decoder_params']:,})"
            f"{warn}"
        )

    print("\n=== Summary (largest feasible node count) ===")
    for key, val in summary.items():
        print(
            f"  {key}: {val['largest_feasible_num_nodes']} nodes "
            f"(first failure {val['smallest_failing_num_nodes']}, "
            f"limit: {val['limit_type']})"
        )
    print(f"\nTrial log:    {csv_path}")
    print(f"Summary JSON: {summary_path}")


if __name__ == "__main__":
    main()
